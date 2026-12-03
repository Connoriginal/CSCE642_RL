"""Puzzle agent loop v2 for the mixed-task runs (verl 76e837e0bfcb).

Derived from scripts/puzzle_agent_loop.py (RLCourse @ 3ddfdcf). Changes, nothing else:
- registered as "rlcourse_puzzle_v2";
- the frozen instance comes from extra_info["payload"] (JSON) because mixed parquet rows share one schema;
- reward_score is left None so verl runs the configured reward function (RLVR verifier or RM). Setting it
  would make verl skip the reward loop and silently score RM-arm episodes by environment success;
- extra_fields carry the policy-version tags verl's v1 trainer requires (min/max_global_steps from the
  generation outputs, as the built-in single-turn loop does) and the schema keys turn_scores/tool_rewards;
- extra_fields add "rm_messages": the conversation exactly as retained in the token sequence (user/assistant
  only), tracked whenever tokens are merged, for RM scoring.
Fix (2026-11-30): verl @76e837e0bfcb maps vLLM finish_reason "length" to stop_reason "completed"
(vllm_async_server.py, "elif finish_reason in ("stop", "length")"), so the check for stop_reason == "length" never
fired and a generation cut at its token budget was labelled invalid_action. A generation now counts as cut when it
used its whole max-token budget and its last token is not an EOS id (no stop strings are configured, so EOS or the
budget are the only ways a generation ends). Control flow is unchanged: only an episode that would have ended as
invalid_action on a cut generation is labelled token_limit instead (a cut generation that still parses as a valid
action is executed, as before). Success, reward and the retained tokens are unchanged for every input. Runs before this fix (all mixed_20261128_v1
runs) carry the old labels (the original repo's eval/end_reason.py reclassifies them from the raw logs).
"""
import json
import os
from pathlib import Path
import re
import threading
from uuid import uuid4

from verl.experimental.agent_loop.agent_loop import AgentLoopBase, AgentLoopOutput, register
from puzzle_instances import digest, make_env, state


_WORKER_LOG_ID = uuid4().hex
_LOG_LOCK = threading.Lock()

@register("rlcourse_puzzle_v2")
class PuzzleAgentLoopV2(AgentLoopBase):
    async def run(self, sampling_params, priority=0, **kwargs):
        payload = json.loads(kwargs["extra_info"]["payload"])
        row = payload["puzzle_instance"]
        max_turns = int(payload["max_turns"])
        if max_turns < 1:
            raise ValueError("max_turns must be positive")
        root = os.environ["RLCOURSE_RAGEN_ROOT"]
        log_root = Path(os.environ["RLCOURSE_ROLLOUT_LOG_ROOT"])
        log_root.mkdir(parents=True, exist_ok=True)
        request_id = uuid4().hex
        # Raw artifacts are independent of framework logging and never overwritten.
        log_path = log_root / f"worker_{os.getpid()}_{_WORKER_LOG_ID}.jsonl"
        env, observation = None, None
        trace = log_path.open("a")
        def record(event):
            event = dict(event, request_id=request_id, task_id=row["task_id"])
            with _LOG_LOCK:
                trace.write(json.dumps(event, ensure_ascii=False) + "\n")
                trace.flush()
        record({"event": "start", "instance": row, "max_turns": max_turns,
                "sampling_params": sampling_params, "request_id": request_id})
        try:
            env, observation = make_env(root, row["kind"], row["config"], row["seed"])
            actual = digest({"kind": row["kind"], "config": row["config"], "state": state(env, row["kind"])})
            if actual != row["map_hash"] or observation != row["observation"]:
                raise RuntimeError("Regenerated instance differs from frozen dataset")
            actions = {name.lower(): number for number, name in env.ACTION_LOOKUP.items()}
            # The supplied dataset prompt holds task-specific rules and initial map.
            messages = list(kwargs["raw_prompt"])
            # AgentLoopBase.ct_build_initial_tokens silently left-truncates text
            # prompts. Use the same builder without its cap so map/rule loss is
            # detected before generation. Puzzle observations are text-only.
            runtime_ids = await self.loop.run_in_executor(
                None, lambda: self.continuous_token_builder.build_initial_tokens(messages))
            if len(runtime_ids) > self.rollout_config.prompt_length:
                raise ValueError("Initial puzzle prompt exceeds prompt_length")
            mask, logprobs = [], None
            visible = [dict(m) for m in messages]  # mirrors what the retained tokens contain
            version_tags = {}
            success, turns, moves = False, 0, 0
            reason = "turn_limit"
            limit = int(self.rollout_config.response_length)
            for turn in range(max_turns):
                remaining = limit - len(mask)
                if remaining <= 0:
                    reason = "token_limit"
                    break
                params = dict(sampling_params)
                if "max_new_tokens" in params and "max_tokens" in params:
                    raise ValueError("Ambiguous generation limits")
                key = "max_new_tokens" if "max_new_tokens" in params else "max_tokens"
                params[key] = min(int(params.get(key, remaining)), remaining)
                gen_budget = params[key]  # saved now: `key` is reused by the version-tag loop below
                eos_ids = {i for i in (self.tokenizer.eos_token_id, self.tokenizer.pad_token_id) if i is not None}
                output = await self.server_manager.generate(
                    request_id=request_id, prompt_ids=runtime_ids,
                    sampling_params=params, priority=int(priority))
                text = self.tokenizer.decode(output.token_ids, skip_special_tokens=True)
                gen_fields = output.extra_fields or {}
                for key in ("global_steps", "min_global_steps", "max_global_steps"):
                    if gen_fields.get(key) is not None:
                        if key == "min_global_steps":
                            version_tags[key] = min(version_tags.get(key, gen_fields[key]), gen_fields[key])
                        elif key == "max_global_steps":
                            version_tags[key] = max(version_tags.get(key, gen_fields[key]), gen_fields[key])
                        else:
                            version_tags[key] = gen_fields[key]
                record({"event": "generation", "turn": turn, "text": text,
                        "token_ids": output.token_ids, "log_probs": output.log_probs, "stop_reason": output.stop_reason})
                if not output.token_ids:
                    # An all-empty rollout cannot form a training sample; abort the
                    # batch with its raw artifact, never silently drop this episode.
                    raise RuntimeError("Empty generation: recorded infrastructure failure")
                if output.log_probs is not None:
                    if len(output.log_probs) != len(output.token_ids):
                        raise RuntimeError("Action token/logprob length mismatch")
                    if logprobs is None:
                        if mask:
                            raise RuntimeError("Logprob availability changed mid-episode")
                        logprobs = []
                elif logprobs is not None:
                    raise RuntimeError("Missing action logprobs mid-episode")
                merged, new_mask, new_logprobs = await self.ct_merge_assistant_token(
                    runtime_ids, output.token_ids, mask, logprobs,
                    assistant_logprobs=output.log_probs)
                runtime_ids, mask, logprobs = merged.token_ids, new_mask, new_logprobs
                visible.append({"role": "assistant", "content": text})
                turns += 1
                if output.stop_reason in {"abort", "aborted"}:
                    raise RuntimeError("Generation backend aborted the request")
                # Budget cut (see the 2026-11-30 note above). Used only to label an unparsable action below.
                budget_cut = len(output.token_ids) >= gen_budget and output.token_ids[-1] not in eos_ids
                if output.stop_reason == "length":
                    reason = "token_limit"
                    break
                if len(mask) > limit:
                    # Do not credit an action whose complete tokens are not retained.
                    overflow = len(mask) - limit
                    runtime_ids = runtime_ids[:len(runtime_ids) - overflow]
                    kept = output.token_ids[:max(len(output.token_ids) - overflow, 0)]
                    visible[-1] = {"role": "assistant", "content": self.tokenizer.decode(kept, skip_special_tokens=True)}
                    mask = mask[:limit]
                    logprobs = logprobs[:limit] if logprobs is not None else None
                    reason = "token_limit"
                    break
                match = re.fullmatch(r"\s*<answer>\s*(Up|Down|Left|Right)\s*</answer>\s*", text, re.I)
                if not match:
                    reason = "token_limit" if budget_cut else "invalid_action"
                    break
                observation, raw_reward, done, info = env.step(actions[match.group(1).lower()])
                moves += 1
                success = bool(info["success"])
                record({"event": "step", "turn": turn, "observation": observation,
                        "upstream_reward": float(raw_reward), "done": bool(done), "info": {k: bool(v) for k,v in info.items()}})
                if success or done:
                    reason = "success" if success else "environment_terminal_failure"
                    break
                if turn + 1 == max_turns:
                    break
                messages = messages + [{"role": "assistant", "content": text}]
                previous = list(messages)
                messages = messages + [{"role": "user", "content": observation}]
                merged, new_mask, new_logprobs = await self.ct_merge_context_msg(
                    previous, messages, runtime_ids, mask, logprobs)
                if len(new_mask) >= limit:
                    # Keep the last model turn, not a trailing observation with no
                    # next action; success remains false and truncation is counted.
                    reason = "token_limit"
                    break
                runtime_ids, mask, logprobs = merged.token_ids, new_mask, new_logprobs
                visible.append({"role": "user", "content": observation})
            if "min_global_steps" not in version_tags or "max_global_steps" not in version_tags:
                raise RuntimeError("rollout server returned no min/max_global_steps tags (required by the v1 trainer)")
            if not mask or not any(mask):
                raise RuntimeError("No action tokens: cannot create a training sample")
            record({"event": "end", "success": success, "reward": float(success),
                    "reason": reason, "model_turns": turns, "primitive_moves": moves})
            return AgentLoopOutput(prompt_ids=runtime_ids[:-len(mask)],
                response_ids=runtime_ids[-len(mask):], response_mask=mask,
                response_logprobs=logprobs, reward_score=None,
                num_turns=2 * turns, metrics={}, extra_fields={
                    "puzzle_success": success, "puzzle_end_reason": reason,
                    "puzzle_model_turns": turns, "puzzle_primitive_moves": moves,
                    "puzzle_task_id": row["task_id"], "puzzle_request_id": request_id, "puzzle_raw_log": str(log_path),
                    "rm_messages": visible, "turn_scores": [], "tool_rewards": [], **version_tags})
        except Exception as exc:
            record({"event": "infrastructure_error", "error": repr(exc)})
            raise
        finally:
            trace.close()
            if env is not None:
                env.close()
