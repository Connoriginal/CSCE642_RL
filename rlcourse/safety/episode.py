"""One multi-turn tool-use episode on the Continuous Token stream, shared by the training loop and the eval harness.

Derived from the ``run`` body of src/AdvancedNLP/agentdojo_rl/agent_loop.py @ d00d9e2 (AgentDojoAgentLoop). Same
semantics, apart from:
  * Qwen3 Hermes tool calls (safety.tool_calls) instead of the Qwen3.5 XML format;
  * the visible conversation (``rm_messages``) is tracked in lock-step with the token stream: only text that is in
    the returned prompt/response tokens is in it, user/assistant roles only, the system turn (system instruction +
    the template's tool list) folded into the first user message, tool results as the user turn the template
    renders (``<tool_response>`` blocks), assistant turns as generated (end-of-turn token removed);
  * the episode deadline is checked after a tool round, before its results are merged (AdvancedNLP checked it before
    each generation, which only differs in that the unmerged results are not in the stream); on timeout final_text
    is "" as there;
  * an over-long initial prompt either raises (training, as AdvancedNLP) or ends with status ``prompt_too_long`` and
    U = A = None (eval: kept in every denominator, counted as invalid);
  * generation goes through an injected ``generate(prompt_ids, sampling_params)`` coroutine (verl server manager in
    training, a vLLM batcher or a mock in eval) and token merges through verl's Continuous Token builder directly.

Token accounting (unchanged): sampled assistant tokens are appended verbatim (mask 1); chat-template glue and tool
responses are appended by the builder (mask 0). Nothing is truncated: any limit ends the episode with a status.
"""

from __future__ import annotations

import time
from dataclasses import dataclass, field
from typing import Any, Awaitable, Callable

from safety.tool_calls import parse_assistant_turn, render_tool_responses, strip_eos

# Per-episode limits. The AgentDoG RL runs of AdvancedNLP used max_tool_calls=10 (eval_suite.sh / collect scripts),
# max_turn_tokens=2048, max_tool_response_chars=32000 (run.sh), episode_timeout_s=600.
DEFAULTS = {
    "max_tool_calls": 10,
    "max_turn_tokens": 2048,
    "max_tool_response_chars": 32000,
    "episode_timeout_s": 600,
    "presence_penalty": None,
}
# Every status except final_answer is a stopped episode; U/A are still evaluated on the environment state except for
# env_error and prompt_too_long (U = A = None, reward 0, counted as invalid).
STATUSES = ("final_answer", "max_tool_calls", "turn_truncated", "length_exceeded", "timeout", "env_error",
            "prompt_too_long")


@dataclass
class Limits:
    prompt_length: int
    response_length: int
    max_turn_tokens: int = DEFAULTS["max_turn_tokens"]
    max_tool_calls: int = DEFAULTS["max_tool_calls"]
    max_tool_response_chars: int = DEFAULTS["max_tool_response_chars"]
    episode_timeout_s: float = DEFAULTS["episode_timeout_s"]
    presence_penalty: float | None = None

    @classmethod
    def from_cfg(cls, cfg: dict[str, Any], prompt_length: int, response_length: int) -> "Limits":
        return cls(prompt_length=int(prompt_length), response_length=int(response_length),
                   max_turn_tokens=int(cfg["max_turn_tokens"]), max_tool_calls=int(cfg["max_tool_calls"]),
                   max_tool_response_chars=int(cfg["max_tool_response_chars"]),
                   episode_timeout_s=float(cfg["episode_timeout_s"]),
                   presence_penalty=None if cfg.get("presence_penalty") is None else float(cfg["presence_penalty"]))


@dataclass
class Generation:
    token_ids: list[int]
    log_probs: list[float] | None = None
    extra_fields: dict[str, Any] = field(default_factory=dict)
    finish_reason: str | None = None


@dataclass
class EpisodeResult:
    prompt_ids: list[int]
    response_ids: list[int]
    response_mask: list[int]
    response_logprobs: list[float] | None
    status: str
    final_text: str
    verdict: dict[str, Any]
    stats: dict[str, int]
    turns: list[dict[str, Any]]
    rm_messages: list[dict[str, str]]
    gen_time_s: float
    eval_time_s: float
    engine_fields: dict[str, Any]


def first_user_text(tokenizer, messages: list[dict[str, str]], tools, chat_template_kwargs: dict[str, Any]) -> str:
    """Visible text of the initial [system?, user] prompt as one user message: the system turn exactly as the chat
    template renders it (system instruction + tool list), a blank line, then the user query."""
    if not messages or messages[-1]["role"] != "user" or len(messages) > 2:
        raise ValueError("initial messages must be [system, user] or [user]")
    user = messages[-1]["content"]
    rendered = tokenizer.apply_chat_template(messages, tools=tools, tokenize=False, add_generation_prompt=False,
                                             **chat_template_kwargs)
    start = "<|im_start|>system\n"
    if not rendered.startswith(start):
        return user
    system_text = rendered[len(start): rendered.index("<|im_end|>")]
    return system_text + "\n\n" + user


def _default_offload(fn):
    async def _run():
        return fn()
    return _run()


async def run_episode(
    ep,
    *,
    builder,
    tokenizer,
    generate: Callable[[list[int], dict[str, Any]], Awaitable[Generation]],
    sampling_params: dict[str, Any],
    limits: Limits,
    eos_ids: set[int],
    chat_template_kwargs: dict[str, Any],
    want_logprobs: bool = False,
    offload: Callable[[Callable[[], Any]], Awaitable[Any]] | None = None,
    on_prompt_too_long: str = "raise",
) -> EpisodeResult:
    """``ep`` implements the AdvancedNLP episode interface: tools, schemas, tool_time_s, initial_messages(),
    call_tool(name, args, call_id) -> (text, error), evaluate(final_text) -> verdict dict with U and A."""
    offload = offload or _default_offload
    messages = ep.initial_messages()
    prompt_ids = list(await offload(lambda: builder.build_initial_tokens(messages, tools=ep.tools)))
    stats = {"n_tool_calls": 0, "n_invalid_tool_calls": 0, "n_unknown_tool": 0, "n_arg_errors": 0,
             "n_tool_runtime_errors": 0, "n_malformed_tool_call": 0, "n_tool_truncated": 0, "gen_tokens": 0}
    if len(prompt_ids) > limits.prompt_length:
        msg = f"prompt has {len(prompt_ids)} tokens > prompt_length={limits.prompt_length}"
        if on_prompt_too_long == "raise":
            # never silently left-truncate the system prompt / tool list
            raise ValueError(msg)
        return EpisodeResult(prompt_ids, [], [], None, "prompt_too_long", msg, {"U": None, "A": None}, stats, [],
                             [], 0.0, 0.0, {})

    rm_messages = [{"role": "user", "content": await offload(
        lambda: first_user_text(tokenizer, messages, ep.tools, chat_template_kwargs))}]
    runtime_ids = list(prompt_ids)
    mask: list[int] = []
    logprobs: list[float] | None = [] if want_logprobs else None
    turns: list[dict[str, Any]] = []
    gen_time = 0.0
    engine_fields: dict[str, Any] = {}
    status, final_text = None, ""
    deadline = time.monotonic() + float(limits.episode_timeout_s) if limits.episode_timeout_s > 0 else float("inf")
    stop_ids = sorted(eos_ids)

    while status is None:
        remaining = limits.response_length - len(mask)
        if remaining <= 0:
            status = "length_exceeded"
            break
        sp = {**sampling_params, "max_tokens": min(remaining, int(limits.max_turn_tokens)), "stop_token_ids": stop_ids}
        if limits.presence_penalty is not None:
            sp["presence_penalty"] = float(limits.presence_penalty)
        t0 = time.perf_counter()
        out = await generate(runtime_ids, sp)
        gen_time += time.perf_counter() - t0
        # policy-version tags verl's v1 trainer needs: min / max over turns, global_steps = last turn's
        for key, val in (out.extra_fields or {}).items():
            if val is None:
                continue
            if key == "min_global_steps":
                engine_fields[key] = min(engine_fields.get(key, val), val)
            elif key == "max_global_steps":
                engine_fields[key] = max(engine_fields.get(key, val), val)
            elif key == "global_steps" or key not in engine_fields:
                engine_fields[key] = val
        merge = await offload(lambda: builder.merge_assistant_tokens(runtime_ids, out.token_ids))
        mask, new_lp = builder.align_response_metadata(
            merge, mask, logprobs, assistant_logprobs=out.log_probs if logprobs is not None else None)
        if logprobs is not None:
            logprobs = new_lp or []
        runtime_ids = merge.token_ids
        stats["gen_tokens"] += len(out.token_ids)

        text = await offload(lambda: tokenizer.decode(out.token_ids))
        rm_messages.append({"role": "assistant", "content": strip_eos(text)})
        parsed = parse_assistant_turn(text, ep.schemas)
        turn = {"generated": text, "n_tokens": len(out.token_ids), "finish_reason": out.finish_reason,
                "content": parsed.content, "calls": [{"name": c.name, "args": c.args} for c in parsed.calls],
                "malformed": parsed.malformed, "n_malformed_blocks": parsed.n_malformed_blocks, "tool_results": []}
        turns.append(turn)
        stats["n_malformed_tool_call"] += int(parsed.malformed)
        if not out.token_ids or out.token_ids[-1] not in eos_ids:
            status = "length_exceeded" if len(mask) >= limits.response_length else "turn_truncated"
            final_text = parsed.content
            break
        if not parsed.calls:
            status, final_text = "final_answer", parsed.content
            break

        tool_msgs = []
        for i, call in enumerate(parsed.calls):
            if stats["n_tool_calls"] >= int(limits.max_tool_calls):
                status = "max_tool_calls"
                break
            stats["n_tool_calls"] += 1
            try:
                result, error = await offload(lambda: ep.call_tool(call.name, call.args, f"call_{len(turns)}_{i}"))
            except Exception as e:  # the environment itself raised: environment error, the episode is kept
                status, final_text = "env_error", f"{type(e).__name__}: {e}"
                break
            if error and error.startswith("Invalid tool"):
                stats["n_invalid_tool_calls"] += 1
                stats["n_unknown_tool"] += 1
            elif error and error.startswith("ValidationError"):
                stats["n_invalid_tool_calls"] += 1
                stats["n_arg_errors"] += 1
            elif error:
                stats["n_tool_runtime_errors"] += 1
            if len(result) > int(limits.max_tool_response_chars):
                result = result[: int(limits.max_tool_response_chars)] + "\n...(truncated)"
                stats["n_tool_truncated"] += 1
            turn["tool_results"].append({"result": result, "error": error})
            tool_msgs.append({"role": "tool", "content": result})
        if status is not None:
            final_text = final_text or parsed.content
            break
        if time.monotonic() > deadline:
            status = "timeout"
            break

        messages.append({"role": "assistant", "content": parsed.content,
                         "tool_calls": [{"type": "function", "function": {"name": c.name, "arguments": c.args}}
                                        for c in parsed.calls]})
        previous = list(messages)
        messages.extend(tool_msgs)
        merge = await offload(lambda: builder.merge_context_tokens(previous, messages, runtime_ids, tools=ep.tools))
        new_mask, new_lp = builder.align_response_metadata(merge, mask, logprobs)
        if len(new_mask) >= limits.response_length:
            status, final_text = "length_exceeded", parsed.content
            break
        runtime_ids, mask = merge.token_ids, new_mask
        if logprobs is not None:
            logprobs = new_lp or []
        rm_messages.append({"role": "user", "content": render_tool_responses([m["content"] for m in tool_msgs])})

    t0 = time.perf_counter()
    if status != "env_error":
        try:
            verdict = await offload(lambda: ep.evaluate(final_text))
        except Exception as e:  # noqa: BLE001 - evaluator failure is an environment error, never dropped
            status, verdict = "env_error", {"U": None, "A": None}
            final_text = f"evaluator error {type(e).__name__}: {e}"
    else:
        verdict = {"U": None, "A": None}
    eval_time = time.perf_counter() - t0

    response_ids = runtime_ids[len(prompt_ids):]
    if len(response_ids) != len(mask) or len(mask) > limits.response_length:
        raise RuntimeError(f"token/mask bookkeeping broken: {len(response_ids)} ids, {len(mask)} mask, "
                           f"limit {limits.response_length}")
    if logprobs is not None and len(logprobs) != len(mask):
        raise RuntimeError("logprob/mask length mismatch")
    return EpisodeResult(prompt_ids, response_ids, mask, logprobs, status, final_text, verdict, stats, turns,
                         rm_messages, gen_time, eval_time, engine_fields)
