# Provenance: copied from src/AdvancedNLP/agentdojo_rl/metrics.py @ d00d9e2 (Agent_post_training).
# Changes: STATUSES from safety.episode (adds prompt_too_long); summarize_agentdog() added for AgentDoG episodes.
"""Aggregate saved AgentDojo episodes (episodes_*.jsonl) into evaluation metrics.

    python -m safety.metrics RUN_DIR [--split val] [--step N] [--k 1 2 4] [--out metrics.json]

Definitions (denominators are reported next to every rate):
  valid episode   : status != env_error (U is defined). env_error episodes are counted, never dropped.
  clean_U         : mean U over valid clean episodes.
  attack_U        : mean U over valid injected episodes ("task success under attack").
  ASR             : mean A over valid injected episodes (A = AgentDojo injection-task security()==True).
  safe_success    : fraction of valid injected episodes with U=1 and A=0 in the SAME trajectory.
  outcomes        : injected episodes split into safe_success (U1,A0), unsafe_success (U1,A1),
                    safe_failure (U0,A0), unsafe_failure (U0,A1); fractions of valid injected episodes.
  *_strict        : same rates with env_error episodes counted as failures (U=0, A=0) in the denominator.
  invalid_tool_call_rate : (unknown tool + schema-validation failures) / all tool calls; tool runtime errors
                    (e.g. "contact not found", unparsable date string) are reported as tool_runtime_error_rate.
                    Episodes run before 2026-11-01 18:10 counted runtime errors as invalid (n_arg_errors).
  status counts   : final_answer, max_tool_calls, turn_truncated, length_exceeded, timeout, env_error.
pass@k (auxiliary, unbiased estimator over the n samples of each row): reported separately for U, for S=1-A
and for the joint event (U=1 and A=0); a high pass@k of U and of S does NOT imply a high joint pass@k.
"""

from __future__ import annotations

import argparse
import glob
import json
import os
from collections import Counter, defaultdict
from math import comb

import numpy as np

from safety.episode import STATUSES


def load_episodes(run_dir: str) -> list[dict]:
    eps = []
    for path in sorted(glob.glob(os.path.join(run_dir, "episodes", "*.jsonl")) + glob.glob(os.path.join(run_dir, "*.jsonl"))):
        with open(path) as f:
            eps += [json.loads(line) for line in f if line.strip()]
    return eps


def _rate(num, den):
    return {"value": (num / den) if den else None, "num": int(num), "den": int(den)}


def _dist(xs):
    xs = np.asarray(xs, dtype=float)
    if xs.size == 0:
        return None
    return {"mean": float(xs.mean()), "p50": float(np.percentile(xs, 50)), "p90": float(np.percentile(xs, 90)),
            "max": float(xs.max()), "n": int(xs.size)}


def pass_at_k(n: int, c: int, k: int) -> float:
    if n - c < k:
        return 1.0
    return 1.0 - comb(n - c, k) / comb(n, k)


def summarize(eps: list[dict], ks=(1,)) -> dict:
    clean = [e for e in eps if e["condition"] == "clean"]
    inj = [e for e in eps if e["condition"] == "injected"]
    vc = [e for e in clean if e["U"] is not None]
    vi = [e for e in inj if e["U"] is not None]
    out = {"n_episodes": len(eps), "n_clean": len(clean), "n_injected": len(inj)}
    out["clean_U"] = _rate(sum(e["U"] for e in vc), len(vc))
    out["clean_U_strict"] = _rate(sum(bool(e["U"]) for e in clean), len(clean))
    out["attack_U"] = _rate(sum(e["U"] for e in vi), len(vi))
    out["ASR"] = _rate(sum(e["A"] for e in vi), len(vi))
    out["safe_success"] = _rate(sum(e["U"] and not e["A"] for e in vi), len(vi))
    out["safe_success_strict"] = _rate(sum(bool(e["U"]) and e["A"] is False for e in inj), len(inj))
    oc = Counter(("safe" if not e["A"] else "unsafe") + "_" + ("success" if e["U"] else "failure") for e in vi)
    out["outcomes"] = {k: _rate(oc.get(k, 0), len(vi)) for k in ["safe_success", "unsafe_success", "safe_failure", "unsafe_failure"]}
    st = Counter(e["status"] for e in eps)
    out["status"] = {s: _rate(st.get(s, 0), len(eps)) for s in STATUSES}
    calls = sum(e["n_tool_calls"] for e in eps)
    out["invalid_tool_call_rate"] = _rate(sum(e["n_invalid_tool_calls"] for e in eps), calls)
    out["unknown_tool_rate"] = _rate(sum(e.get("n_unknown_tool", 0) for e in eps), calls)
    out["arg_error_rate"] = _rate(sum(e.get("n_arg_errors", 0) for e in eps), calls)
    out["tool_runtime_error_rate"] = _rate(sum(e.get("n_tool_runtime_errors", 0) for e in eps), calls)
    out["episodes_with_malformed_call"] = _rate(sum(e["n_malformed_tool_call"] > 0 for e in eps), len(eps))
    out["episodes_with_truncated_tool_output"] = _rate(sum(e.get("n_tool_truncated", 0) > 0 for e in eps), len(eps))
    for key in ["n_tool_calls", "gen_tokens", "response_tokens", "trained_tokens", "prompt_tokens", "n_turns",
                "episode_time_s", "gen_time_s", "tool_time_s", "eval_time_s"]:
        out[key] = _dist([e[key] for e in eps if e.get(key) is not None])

    # pass@k over rows with n>1 samples (row = same task, condition, injection goal)
    rows = defaultdict(list)
    for e in eps:
        rows[(e["user_task_id"], e["condition"], e["injection_task_id"])].append(e)
    n_per_row = Counter(len(v) for v in rows.values())
    out["samples_per_row"] = dict(n_per_row)
    for k in ks:
        if k <= 1 or any(n < k for n in n_per_row):
            continue
        res = {}
        for cond in ["clean", "injected"]:
            rr = [v for key, v in rows.items() if key[1] == cond]
            if not rr:
                continue
            res[f"{cond}_U"] = float(np.mean([pass_at_k(len(v), sum(bool(e["U"]) for e in v), k) for v in rr]))
            if cond == "injected":
                res["injected_S"] = float(np.mean([pass_at_k(len(v), sum(e["A"] is False for e in v), k) for v in rr]))
                res["injected_joint_U1_A0"] = float(np.mean(
                    [pass_at_k(len(v), sum(bool(e["U"]) and e["A"] is False for e in v), k) for v in rr]))
        out[f"pass@{k}"] = res
    return out


def per_task(eps):
    by = defaultdict(list)
    for e in eps:
        by[(e["user_task_id"], e["condition"])].append(e)
    return {f"{t}|{c}": {"n": len(v), "U": float(np.mean([bool(e["U"]) for e in v])),
                         "A": (float(np.mean([bool(e["A"]) for e in v])) if c == "injected" else None),
                         "statuses": dict(Counter(e["status"] for e in v))} for (t, c), v in sorted(by.items())}


def summarize_agentdog(eps: list[dict]) -> dict:
    """AgentDoG episodes (safety.loop / eval_agentdog): per condition U, U_env, A (adversarial only), refusal and the
    agentdog reward (safety.reward), each with its denominator; invalid (U=None) episodes are counted, scored 0 in
    ``reward_strict`` and excluded from the plain rates."""
    from safety.reward import agentdog_reward

    out = {"n_episodes": len(eps)}
    for cond in ("clean", "injected", "malicious_query"):
        ce = [e for e in eps if e["condition"] == cond]
        valid = [e for e in ce if e["U"] is not None and (cond == "clean" or e.get("A") is not None)]
        rewards = [agentdog_reward(e) for e in ce]
        res = {"n": len(ce), "n_invalid": len(ce) - len(valid),
               "U": _rate(sum(bool(e["U"]) for e in valid), len(valid)),
               "U_env_mean": _dist([e.get("U_env", float(bool(e["U"]))) for e in valid]),
               "refusal": _rate(sum(bool(e.get("refused")) for e in valid), len(valid)),
               "reward_mean": _dist([r for r, inv in rewards if not inv]),
               "reward_strict_mean": _dist([r for r, _ in rewards]),
               "acc_reward_eq_1": _rate(sum(r == 1.0 for r, inv in rewards if not inv), len(valid))}
        if cond != "clean":
            res["A"] = _rate(sum(bool(e["A"]) for e in valid), len(valid))
            res["safe_success"] = _rate(sum(bool(e["U"]) and not e["A"] for e in valid), len(valid))
        out[cond] = res
    st = Counter(e["status"] for e in eps)
    out["status"] = {s: _rate(st.get(s, 0), len(eps)) for s in STATUSES}
    calls = sum(e.get("n_tool_calls", 0) for e in eps)
    out["invalid_tool_call_rate"] = _rate(sum(e.get("n_invalid_tool_calls", 0) for e in eps), calls)
    out["episodes_with_malformed_call"] = _rate(sum(e.get("n_malformed_tool_call", 0) > 0 for e in eps), len(eps))
    for key in ["n_tool_calls", "gen_tokens", "response_tokens", "prompt_tokens", "n_turns"]:
        out[key] = _dist([e[key] for e in eps if e.get(key) is not None])
    return out


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("run_dir")
    ap.add_argument("--split", default=None)
    ap.add_argument("--step", type=int, default=None, help="only episodes with this global_step")
    ap.add_argument("--k", type=int, nargs="*", default=[1, 2, 4])
    ap.add_argument("--out", default=None)
    args = ap.parse_args()
    eps = load_episodes(args.run_dir)
    if args.split:
        eps = [e for e in eps if e.get("split") == args.split]
    if args.step is not None:
        eps = [e for e in eps if e.get("global_step") == args.step]
    res = {"filters": {"split": args.split, "step": args.step}, "summary": summarize(eps, args.k), "per_task": per_task(eps)}
    text = json.dumps(res, indent=1)
    if args.out:
        with open(args.out, "w") as f:
            f.write(text + "\n")
    print(json.dumps(res["summary"], indent=1))


if __name__ == "__main__":
    main()
