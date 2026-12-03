"""verl agent loop ``rlcourse_agentdog``: one AgentDoG 1.5 RL-environment episode with Qwen3 Hermes tool calls.

Port of src/AdvancedNLP/agentdojo_rl/{agent_loop.py, agentdog_loop.py} @ d00d9e2 (``agentdog_agent``) for the
RLCourse mixed runs (verl 76e837e0bfcb, Qwen/Qwen3-1.7B, non-thinking). Import with ``rlcourse/`` on
sys.path as ``safety.loop`` (the registry stores ``safety.loop.AgentDoGLoop`` as the hydra target), e.g. via
``VERL_USE_EXTERNAL_MODULES=safety.loop`` or an agent_loop_config_path entry
``{name: rlcourse_agentdog, _target_: safety.loop.AgentDoGLoop}``.

Differences from the AdvancedNLP loop (everything else is the same episode, verdicts and token accounting):
  * tool-call format (safety.tool_calls) and the shared episode driver (safety.episode);
  * ``reward_score`` is never set: verl runs the configured reward function (RLVR: safety.reward.score via the
    mixed dispatcher; RM arm: the learned RM). Verdicts go to ``extra_fields["agentdog"]`` (reaches the reward
    function as ``extra_info["agentdog"]``), the visible conversation to ``extra_fields["rm_messages"]``;
  * the row's loop fields may come from ``extra_info["payload"]`` (JSON string; mixed parquet rows share one schema)
    or from ``extra_info`` itself; ``raw_prompt`` must equal the episode's initial messages (data/store mismatch
    raises);
  * ``data.apply_chat_template_kwargs.enable_thinking`` must be False (raises otherwise);
  * extra_fields always carry the policy-version tags of verl's v1 trainer (min_global_steps / max_global_steps over
    all turns, global_steps of the last turn; raises if the rollout server gave none) and turn_scores / tool_rewards
    (empty lists) for schema consistency across a mixed batch.

Settings (precedence: Hydra block ``+rlcourse_safety.<key>`` > environment > default):
  task_store   AgentDoG task sqlite (env RLCOURSE_SAFETY_TASK_STORE), required
  traj_dir     per-episode JSONL dir, one file per worker process (env RLCOURSE_SAFETY_TRAJ_DIR, else
               $RLCOURSE_ROLLOUT_LOG_ROOT/safety); unset = no raw logging
  sandbox_size tool-executor processes per worker (default 4)
  max_tool_calls 10, max_turn_tokens 2048, max_tool_response_chars 32000, episode_timeout_s 600, presence_penalty None
  save_token_ids False (also store prompt/response ids + mask in the JSONL)
"""

from __future__ import annotations

import json
import os
import socket
import threading
import time
from typing import Any
from uuid import uuid4

from verl.experimental.agent_loop.agent_loop import AgentLoopBase, AgentLoopOutput, register

from safety.episode import DEFAULTS, Generation, Limits, run_episode

AGENT_NAME = "rlcourse_agentdog"
_LOG_LOCK = threading.Lock()


def loop_info(extra_info: dict[str, Any]) -> dict[str, Any]:
    info = dict(extra_info or {})
    payload = info.get("payload")
    if isinstance(payload, str) and payload:
        info.update(json.loads(payload))
    missing = [k for k in ("task_id", "task_type", "scenario") if not info.get(k)]
    if missing:
        raise KeyError(f"rlcourse_agentdog row lacks {missing} in extra_info / extra_info.payload")
    return info


def safety_cfg(config) -> dict[str, Any]:
    cfg = {**DEFAULTS, "task_store": None, "traj_dir": None, "sandbox_size": 4, "save_token_ids": False}
    if os.environ.get("RLCOURSE_SAFETY_TASK_STORE"):
        cfg["task_store"] = os.environ["RLCOURSE_SAFETY_TASK_STORE"]
    if os.environ.get("RLCOURSE_SAFETY_TRAJ_DIR"):
        cfg["traj_dir"] = os.environ["RLCOURSE_SAFETY_TRAJ_DIR"]
    elif os.environ.get("RLCOURSE_ROLLOUT_LOG_ROOT"):
        cfg["traj_dir"] = os.path.join(os.environ["RLCOURSE_ROLLOUT_LOG_ROOT"], "safety")
    block = config.get("rlcourse_safety", None) if hasattr(config, "get") else None
    if block is not None:
        cfg.update({k: v for k, v in dict(block).items()})
    return cfg


def _messages_equal(raw_prompt, initial) -> bool:
    try:
        raw = [{"role": m["role"], "content": m["content"]} for m in list(raw_prompt)]
    except Exception:  # noqa: BLE001
        return False
    return raw == [{"role": m["role"], "content": m["content"]} for m in initial]


@register(AGENT_NAME)
class AgentDoGLoop(AgentLoopBase):
    def __init__(self, *args, **kwargs):
        kwargs.pop("tools", None)  # AgentDoG tools come from the task bundle, not verl's tool registry
        super().__init__(*args, **kwargs)
        self.cfg = safety_cfg(self.config)
        if not self.cfg.get("task_store"):
            raise ValueError("rlcourse_agentdog needs the AgentDoG task store: +rlcourse_safety.task_store=... or "
                             "RLCOURSE_SAFETY_TASK_STORE")
        if self.apply_chat_template_kwargs.get("enable_thinking") is not False:
            raise ValueError("rlcourse_agentdog requires data.apply_chat_template_kwargs.enable_thinking=False "
                             f"(got {dict(self.apply_chat_template_kwargs)!r})")
        self.limits = Limits.from_cfg(self.cfg, self.rollout_config.prompt_length, self.rollout_config.response_length)
        self.eos_ids = {i for i in (self.tokenizer.convert_tokens_to_ids("<|im_end|>"), self.tokenizer.eos_token_id)
                        if i is not None}

    def make_episode(self, info: dict[str, Any]):
        from safety.agentdog_env import AgentDoGEpisode

        return AgentDoGEpisode(info, self.cfg["task_store"], int(self.cfg["sandbox_size"]))

    async def _offload(self, fn):
        return await self.loop.run_in_executor(None, fn)

    async def run(self, sampling_params: dict[str, Any], **kwargs) -> AgentLoopOutput:
        t_start = time.perf_counter()
        info = loop_info(kwargs.get("extra_info") or {})
        episode_uid = uuid4().hex
        ep = await self._offload(lambda: self.make_episode(info))
        raw_prompt = kwargs.get("raw_prompt")
        if raw_prompt is not None and not _messages_equal(raw_prompt, ep.initial_messages()):
            raise ValueError(f"row prompt differs from the task store episode for {info['task_id']}")

        async def generate(prompt_ids, sp):
            out = await self.server_manager.generate(request_id=uuid4().hex, prompt_ids=prompt_ids, sampling_params=sp)
            return Generation(token_ids=list(out.token_ids), log_probs=out.log_probs,
                              extra_fields=dict(out.extra_fields or {}), finish_reason=getattr(out, "stop_reason", None))

        res = await run_episode(
            ep, builder=self.continuous_token_builder, tokenizer=self.tokenizer, generate=generate,
            sampling_params=sampling_params, limits=self.limits, eos_ids=self.eos_ids,
            chat_template_kwargs=dict(self.apply_chat_template_kwargs),
            want_logprobs=bool(sampling_params.get("logprobs")), offload=self._offload, on_prompt_too_long="raise")

        record = {
            "episode_uid": episode_uid,
            **ep.record_fields(),
            "split": info.get("split"), "row_index": info.get("index"),
            "global_step": kwargs.get("global_steps"), "grpo_uid": kwargs.get("uid"),
            "session_id": kwargs.get("session_id"),
            "status": res.status, **res.verdict, "refusal": res.verdict.get("refused"),
            **res.stats,
            "n_turns": len(res.turns),
            "prompt_tokens": len(res.prompt_ids), "response_tokens": len(res.response_ids),
            "trained_tokens": int(sum(res.response_mask)),
            "gen_time_s": res.gen_time_s, "tool_time_s": ep.tool_time_s, "eval_time_s": res.eval_time_s,
            "episode_time_s": time.perf_counter() - t_start,
            "temperature": sampling_params.get("temperature"), "top_p": sampling_params.get("top_p"),
            "top_k": sampling_params.get("top_k"), "presence_penalty": self.limits.presence_penalty,
        }
        missing = [k for k in ("min_global_steps", "max_global_steps") if res.engine_fields.get(k) is None]
        if missing:
            # verl's v1 trainer does int() on these for every sample; fail here with a clear message instead
            raise RuntimeError(f"generation outputs carried no {missing} (rollout server extra_fields)")
        self._save(record, res, ep)
        return AgentLoopOutput(
            prompt_ids=res.prompt_ids,
            response_ids=res.response_ids,
            response_mask=res.response_mask,
            response_logprobs=res.response_logprobs if res.response_logprobs else None,
            num_turns=2 * len(res.turns) + 1,
            metrics={"generate_sequences": res.gen_time_s, "tool_calls": ep.tool_time_s},
            extra_fields={**res.engine_fields, "agentdog": record, "rm_messages": res.rm_messages,
                          "turn_scores": [], "tool_rewards": []},
        )

    def _save(self, record, res, ep):
        traj_dir = self.cfg.get("traj_dir")
        if not traj_dir:
            return
        os.makedirs(traj_dir, exist_ok=True)
        full = {**record, "time": time.time(), **ep.save_fields(), "final_text": res.final_text, "turns": res.turns,
                "rm_messages": res.rm_messages}
        if self.cfg.get("save_token_ids"):
            full.update(prompt_ids=list(res.prompt_ids), response_ids=list(res.response_ids),
                        response_mask=list(res.response_mask))
        path = os.path.join(traj_dir, f"episodes_{socket.gethostname()}_{os.getpid()}.jsonl")
        line = json.dumps(full, default=str) + "\n"
        with _LOG_LOCK, open(path, "a") as f:
            f.write(line)
