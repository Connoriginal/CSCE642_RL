"""AgentDoG 1.5 rollout evaluation (dev monitoring; AgentDoG has no test split) of a merged HF model.

    python -m safety.eval_agentdog --model <merged HF dir> --out <new run dir> \
        [--data $ARTIFACT_ROOT/mixed_20261128_v1/safety/dev.parquet] [--task-store <agentdog_rl_tasks.sqlite>]

Same episode, verdicts and reward as training (safety.loop / safety.reward), greedy. Needs the tool sandbox
(safety.agentdog_sandbox; seccomp by default). Writes episodes.jsonl, metrics.json
(safety.metrics.summarize_agentdog: per condition U, U_env, A, refusal, reward with denominators), run_meta.json.
Limits default to the AdvancedNLP AgentDoG runs (prompt 4096, response 16384, 10 tool calls); compare with training\nvalidation only if the mixed run uses the same rollout.response_length.
"""

from __future__ import annotations

import os
import argparse
import asyncio
import json
import time

DEV = os.path.join(os.environ.get("RLC_EXP", "<unset $RLC_EXP>"), "safety/dev.parquet")
STORE = os.path.join(os.environ.get("RLC_AGENTDOG_DATA", "<unset $RLC_AGENTDOG_DATA>"), "agentdog_rl_tasks.sqlite")


def main(argv=None, mock_policy=None):
    from safety.eval_agentdojo import common_args, setup

    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    common_args(ap, prompt_length=4096, response_length=16384, max_tool_calls=10)
    ap.add_argument("--data", default=DEV)
    ap.add_argument("--task-store", default=STORE)
    ap.add_argument("--sandbox-size", type=int, default=8)
    args = ap.parse_args(argv)

    import pandas as pd

    from safety.agentdog_env import AgentDoGEpisode
    from safety.eval_runner import file_sha256, run_all, run_meta
    from safety.loop import loop_info
    from safety.metrics import summarize_agentdog
    from safety.reward import agentdog_reward

    df = pd.read_parquet(args.data)
    rows = [loop_info(dict(ei)) for ei in df["extra_info"]]
    n_all = len(rows)
    if args.limit:
        rows = rows[: args.limit]
    out, model, tok_dir, tokenizer, limits, batcher, builder = setup(args, mock_policy)
    meta = run_meta(vars(args), model, tok_dir)
    meta.update(benchmark="agentdog", data=args.data, data_sha256=file_sha256(args.data),
                task_store_sha256=file_sha256(args.task_store), n_rows=len(rows), n_rows_file=n_all,
                limits=vars(limits), sampling={"temperature": 0.0})
    (out / "run_meta.json").write_text(json.dumps(meta, indent=1, default=str) + "\n")

    def record_fields(row, ep):
        base = {"benchmark": "agentdog", "row_index": row.get("index"), "split": row.get("split"),
                "task_id": row["task_id"], "task_type": row["task_type"], "scenario": row["scenario"],
                "condition": row["condition"], "domain": row.get("domain"), "family": row.get("family")}
        return base

    def finish(rec):
        rec["refusal"] = rec.get("refused")
        rec["reward"], rec["invalid"] = agentdog_reward(rec)
        return rec

    t0 = time.time()
    eps = asyncio.run(run_all(rows, lambda r: AgentDoGEpisode(r, args.task_store, args.sandbox_size), record_fields,
                              batcher=batcher, builder=builder, tokenizer=tokenizer, limits=limits,
                              sampling_params={"temperature": 0.0}, out_path=out / "episodes.jsonl",
                              max_concurrency=args.max_concurrency))
    eps = [finish(e) for e in eps]
    metrics = {"benchmark": "agentdog", "data": args.data, "complete": len(rows) == n_all, "n_rows": len(rows),
               "wall_time_s": time.time() - t0, "summary": summarize_agentdog(eps)}
    (out / "metrics.json").write_text(json.dumps(metrics, indent=1) + "\n")
    print(json.dumps(metrics["summary"], indent=1)[:3000])
    return metrics


if __name__ == "__main__":
    main()
