"""Reward functions for the mixed-task runs (verl 76e837e0bfcb, NaiveRewardManager contract).

compute_score_rlvr: verifiable reward, dispatched by data_source to the task verifier.
compute_score_rm:   frozen Skywork-Reward-V2 raw score via the verl reward router (/classify); the verifier
                    result is computed only as a logged metric ("acc") and never enters the reward.
compute_score_opd:  OPD runs with distillation.use_task_rewards=false; same verifier metrics as RLVR, logged only.
                    (With use_task_rewards=true, i.e. the joint OPD + task runs, this score is the GRPO task reward.)
Open-ended rows (data_source rlcourse_openended, added 2026-11-30) have no verifier: compute_score_rlvr refuses
them; compute_score_opd and compute_score_rm log score/acc 0 and invalid 0 for them (a placeholder, not a measure;
for RM the score is the RM score as for every task).

Every function returns the same keys {"score", "acc", "invalid"} for every task, because verl gathers
reward_extra_info per key across a mixed batch. Failures are never turned into silent zeros: unknown
data sources and malformed rows raise; an episode that ended in an environment error is scored 0 with
invalid=1 by the task verifier (kept in the denominator) as in the AgentDoG semantics.
"""
from __future__ import annotations

import asyncio
import json
import math
import os
import sys
from pathlib import Path

_HERE = Path(__file__).resolve().parent
for _p in (_HERE, _HERE.parent / "lib"):  # repo lib/: task_reward, puzzle_instances, agent_post_training
    if str(_p) not in sys.path:
        sys.path.insert(0, str(_p))

import task_reward  # noqa: E402  reviewed DAPO scalar verifier (lib/task_reward.py)

PUZZLE_SOURCES = {"rlcourse_frozen_lake", "rlcourse_sokoban"}
NO_VERIFIER_SOURCES = {"rlcourse_openended"}
KEYS = ("score", "acc", "invalid")


def _norm(result: dict, invalid: float = 0.0) -> dict:
    score = float(result["score"])
    if not math.isfinite(score):
        raise ValueError(f"non-finite score {score}")
    acc = float(result.get("acc", score))
    return {"score": score, "acc": acc, "invalid": float(result.get("invalid", invalid))}


def verify(data_source, solution_str, ground_truth, extra_info) -> dict:
    """Task verifier dispatch. Returns normalized {score, acc, invalid}."""
    extra_info = extra_info or {}
    if "payload" in extra_info:
        # Mixed rows carry the task's original extra_info as JSON; loop outputs (tool_extra_fields) win.
        extra_info = {**json.loads(extra_info["payload"]), **extra_info}
    if data_source == "rlcourse_dapo_math":
        return _norm(task_reward.compute_score(data_source, solution_str, ground_truth, extra_info))
    if data_source == "rlcourse_science_mcq":
        from science.reward import score
        return _norm(score(solution_str, ground_truth, extra_info))
    if data_source == "rlcourse_ifeval":
        from instruct.reward import score
        return _norm(score(solution_str, ground_truth, extra_info))
    if data_source == "rlcourse_agentdog":
        from safety.reward import score
        return _norm(score(solution_str, ground_truth, extra_info))
    if data_source in PUZZLE_SOURCES:
        if "puzzle_success" not in extra_info:
            raise KeyError("puzzle_success missing: row was not run through rlcourse_puzzle_v2")
        ok = float(bool(extra_info["puzzle_success"]))
        return {"score": ok, "acc": ok, "invalid": 0.0}
    raise ValueError(f"unsupported data_source {data_source!r}")


def compute_score_rlvr(data_source, solution_str, ground_truth, extra_info=None, **kwargs):
    return verify(data_source, solution_str, ground_truth, extra_info)


PUZZLE_FORMAT_BONUS = 0.1
PUZZLE_WELL_FORMED_ENDS = {"turn_limit", "environment_terminal_failure"}


def compute_score_rlvr_fmt(data_source, solution_str, ground_truth, extra_info=None, **kwargs):
    """RLVR plus a minimal format reward on the puzzles only (base-student run, added 2026-12-01).

    Rule fixed before the base RLVR run: tasks on which the untrained base student got zero dev reward (Sokoban and
    FrozenLake) get PUZZLE_FORMAT_BONUS for a failed episode whose every action was well-formed (it ended by the turn
    limit or a terminal environment state, not by an invalid action or the token limit). Success stays 1.0; acc stays
    the success indicator. All other tasks: identical to compute_score_rlvr."""
    r = verify(data_source, solution_str, ground_truth, extra_info)
    if data_source in PUZZLE_SOURCES and r["acc"] == 0.0:
        info = extra_info or {}
        if info.get("puzzle_end_reason") in PUZZLE_WELL_FORMED_ENDS:
            r = dict(r, score=PUZZLE_FORMAT_BONUS)
    return r


def logged_metrics(data_source, solution_str, ground_truth, extra_info) -> dict:
    """Verifier metrics for logging; a 0 placeholder for tasks without a verifier (never used as an RLVR reward)."""
    if data_source in NO_VERIFIER_SOURCES:
        return {"score": 0.0, "acc": 0.0, "invalid": 0.0}
    return verify(data_source, solution_str, ground_truth, extra_info)


def compute_score_opd(data_source, solution_str, ground_truth, extra_info=None, **kwargs):
    # Logged only when distillation.distillation_loss.use_task_rewards=false; the GRPO reward when it is true.
    return logged_metrics(data_source, solution_str, ground_truth, extra_info)


# ---------------------------------------------------------------- learned RM

def rm_messages(solution_str, extra_info) -> list[dict]:
    """Conversation to score: multi-turn transcript from the agent loop, else prompt + response."""
    if extra_info.get("rm_messages") is not None:
        msgs = [dict(m) for m in extra_info["rm_messages"]]
        if not msgs or msgs[-1]["role"] != "assistant":
            raise ValueError("rm_messages must end with an assistant turn")
    else:
        msgs = [dict(m) for m in json.loads(extra_info["prompt_json"])] + [
            {"role": "assistant", "content": solution_str}]
    for m in msgs:
        if m["role"] not in ("user", "assistant"):
            # Skywork RM contract used here: no system messages (folded into the first user turn upstream).
            raise ValueError(f"unexpected role {m['role']!r} for RM scoring")
        if not isinstance(m["content"], str):
            raise TypeError("RM message content must be text")
    return msgs


def render_rm_prompt(messages, rm_tokenizer) -> str:
    text = rm_tokenizer.apply_chat_template(messages, add_generation_prompt=False, tokenize=False)
    # Same BOS handling as verl RewardLoopWorker._preprocess_reward_inputs.
    if rm_tokenizer.bos_token is not None and text.startswith(rm_tokenizer.bos_token):
        text = text[len(rm_tokenizer.bos_token):]
    return text


def _parse_classify(out) -> float:
    rows = out.get("data") if isinstance(out, dict) else None
    if not isinstance(rows, list) or len(rows) != 1:
        raise ValueError("RM response must contain exactly one item")
    probs = rows[0].get("probs") if isinstance(rows[0], dict) else None
    if (not isinstance(probs, list) or len(probs) != 1 or isinstance(probs[0], bool)
            or not isinstance(probs[0], (int, float)) or not math.isfinite(probs[0])):
        raise ValueError("RM response must contain one finite raw scalar")
    return float(probs[0])


async def _classify(address, payload, timeout_s, retries):
    import aiohttp
    last = None
    for attempt in range(retries):
        try:
            timeout = aiohttp.ClientTimeout(total=timeout_s)
            async with aiohttp.ClientSession(timeout=timeout) as session:
                async with session.post(f"http://{address}/classify", json=payload) as resp:
                    if 400 <= resp.status < 500:
                        raise RuntimeError(f"RM client error HTTP {resp.status}: {await resp.text()}")
                    resp.raise_for_status()
                    return await resp.json()
        except RuntimeError:
            raise
        except Exception as exc:  # transient server/connection errors: bounded retry, then fail loudly
            last = exc
            await asyncio.sleep(min(2 ** attempt, 30))
    raise RuntimeError(f"RM request failed after {retries} attempts: {last!r}")


async def compute_score_rm(data_source, solution_str, ground_truth, extra_info=None,
                           reward_router_address=None, reward_model_tokenizer=None, **kwargs):
    if reward_router_address is None or reward_model_tokenizer is None:
        raise RuntimeError("RM arm requires reward.reward_model.enable=true (router address/tokenizer missing)")
    extra_info = extra_info or {}
    prompt = render_rm_prompt(rm_messages(solution_str, extra_info), reward_model_tokenizer)
    n_tokens = len(reward_model_tokenizer.encode(prompt, add_special_tokens=False))
    limit = int(os.environ["RLCOURSE_RM_MAX_LEN"])
    if n_tokens > limit:
        raise ValueError(f"RM input {n_tokens} tokens exceeds {limit}; refusing silent truncation")
    payload = {"model": os.environ["RLCOURSE_RM_MODEL_PATH"], "input": prompt, "use_activation": False}
    out = await _classify(reward_router_address, payload,
                          float(os.environ.get("RLCOURSE_RM_REQUEST_TIMEOUT", "300")), 8)
    raw = _parse_classify(out)
    logged = logged_metrics(data_source, solution_str, ground_truth, extra_info)
    return {"score": raw, "acc": logged["acc"], "invalid": logged["invalid"]}
