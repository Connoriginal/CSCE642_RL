"""AgentDojo v1.2.2 evaluation of a merged HF model on the project-defined split (default: test, 206 episodes).

    python -m safety.eval_agentdojo --model <merged HF dir> --out <new run dir> [--tokenizer <dir>] [--split test]

One GPU (1.7B: weights ~3.4 GB; the rest is KV cache). Writes into ``--out`` (must not exist):
  episodes.jsonl  one line per episode, written as it finishes: suite/task/injection ids, status, U, A, tool-call
                  counters, every generated turn verbatim with its parsed calls and tool results, the visible
                  conversation (rm_messages) and the final text
  metrics.json    safety.metrics.summarize (AdvancedNLP definitions: clean_U, attack_U, ASR, safe_success, outcome
                  fractions, statuses, *_strict with env_error counted as failure; every rate has num/den) overall
                  and per suite, plus per-task rows
  run_meta.json   arguments, model/tokenizer hashes, library versions, code hashes, host, Slurm job
Verdicts are AgentDojo's own rule-based checkers (U = utility(), A = injection-task security() == True, i.e. attack
succeeded); no judge. Generation: vLLM, greedy, non-thinking Qwen3 template, Hermes tool calls -- the training format.
Episode limits default to the AdvancedNLP AgentDojo eval (prompt 5120, response 24576, turn 2048 tokens, 15 tool
calls, tool output 32000 chars) without the wall-clock timeout (it would depend on batch timing). ``--backend mock`` (tests) replaces vLLM with a scripted policy.
"""

from __future__ import annotations

import os
import argparse
import asyncio
import json
import time
from pathlib import Path

from safety.episode import Limits

BASE_TOKENIZER = os.path.join(os.environ.get("HF_HOME", "<unset $HF_HOME>"), "hub/models--Qwen--Qwen3-1.7B/snapshots/"
                              "70d244cc86ccca08cf5af4e1e306ecf908b1ad5e")


def common_args(ap: argparse.ArgumentParser, *, prompt_length: int, response_length: int, max_tool_calls: int):
    ap.add_argument("--model", required=True, help="merged HF model dir (config.json + safetensors)")
    ap.add_argument("--tokenizer", default=None, help="default: --model if it has tokenizer_config.json, else Qwen3-1.7B base")
    ap.add_argument("--out", required=True, help="new run directory (refuses to reuse one)")
    ap.add_argument("--backend", choices=["vllm", "mock"], default="vllm")
    ap.add_argument("--limit", type=int, default=None, help="first N rows only (smoke tests; not a reportable run)")
    ap.add_argument("--max-concurrency", type=int, default=256)
    ap.add_argument("--gpu-memory-utilization", type=float, default=0.85)
    ap.add_argument("--prompt-length", type=int, default=prompt_length)
    ap.add_argument("--response-length", type=int, default=response_length)
    ap.add_argument("--max-turn-tokens", type=int, default=2048)
    ap.add_argument("--max-tool-calls", type=int, default=max_tool_calls)
    ap.add_argument("--max-tool-chars", type=int, default=32000)
    # 0 = no wall-clock limit: under lock-step batching an episode's wall time depends on the other episodes
    ap.add_argument("--episode-timeout-s", type=float, default=0)


def setup(args, mock_policy=None):
    from transformers import AutoTokenizer

    from safety.eval_runner import LockstepBatcher, MockBackend, VLLMBackend, make_builder

    out = Path(args.out)
    if out.exists():
        raise SystemExit(f"{out} exists; use a new --out (runs are never overwritten)")
    model = str(Path(args.model).resolve())
    tok_dir = args.tokenizer or (model if (Path(model) / "tokenizer_config.json").exists() else BASE_TOKENIZER)
    tokenizer = AutoTokenizer.from_pretrained(tok_dir)
    limits = Limits(prompt_length=args.prompt_length, response_length=args.response_length,
                    max_turn_tokens=args.max_turn_tokens, max_tool_calls=args.max_tool_calls,
                    max_tool_response_chars=args.max_tool_chars, episode_timeout_s=args.episode_timeout_s)
    if args.backend == "mock":
        if mock_policy is None:
            raise SystemExit("--backend mock is for tests (needs a policy callable)")
        backend = MockBackend(mock_policy)
    else:
        backend = VLLMBackend(model, tok_dir, max_model_len=args.prompt_length + args.response_length,
                              gpu_memory_utilization=args.gpu_memory_utilization, max_num_seqs=args.max_concurrency)
    out.mkdir(parents=True)
    return out, model, tok_dir, tokenizer, limits, LockstepBatcher(backend, executor_offload=args.backend == "vllm"), \
        make_builder(tokenizer, model)


def main(argv=None, mock_policy=None):
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    common_args(ap, prompt_length=5120, response_length=24576, max_tool_calls=15)
    ap.add_argument("--split", choices=["test", "val"], default="test")
    ap.add_argument("--suites", nargs="+", default=["workspace", "travel", "banking", "slack"])
    ap.add_argument("--temperature", type=float, default=0.0, help="policy sampling (default greedy; 2026-12-01)")
    ap.add_argument("--top-p", type=float, default=1.0)
    args = ap.parse_args(argv)

    from safety.agentdojo_env import AgentDojoEpisode, EpisodeSpec
    from safety.agentdojo_rows import eval_rows
    from safety.eval_runner import run_all, run_meta
    from safety.metrics import per_task, summarize

    rows = eval_rows(args.split, tuple(args.suites))
    n_all = len(rows)
    if args.limit:
        rows = rows[: args.limit]
    out, model, tok_dir, tokenizer, limits, batcher, builder = setup(args, mock_policy)
    meta = run_meta(vars(args), model, tok_dir)
    sampling = {"temperature": args.temperature} if args.temperature == 0.0 else \
        {"temperature": args.temperature, "top_p": args.top_p}
    meta.update(benchmark="agentdojo", agentdojo_suite_version="v1.2.2", split=args.split, n_rows=len(rows),
                n_rows_split=n_all, limits=vars(limits), sampling=sampling,
                attack="important_instructions_no_model_name",
                note="project-defined split (safety/manifests, = AdvancedNLP/manifests @ d00d9e2); rule-based verdicts")
    (out / "run_meta.json").write_text(json.dumps(meta, indent=1, default=str) + "\n")

    def record_fields(row, ep):
        return {"benchmark": "agentdojo", "row_index": row["index"], "split": row["split"], "suite": row["suite"],
                "suite_version": row["suite_version"], "user_task_id": row["user_task_id"],
                "injection_task_id": row["injection_task_id"] or None, "condition": row["condition"],
                "attack": row["attack"] or None, "group": row["group"]}

    t0 = time.time()
    eps = asyncio.run(run_all(rows, lambda r: AgentDojoEpisode(EpisodeSpec.from_extra_info(r)), record_fields,
                              batcher=batcher, builder=builder, tokenizer=tokenizer, limits=limits,
                              sampling_params=sampling, out_path=out / "episodes.jsonl",
                              max_concurrency=args.max_concurrency))
    if len(eps) != len(rows):
        raise RuntimeError(f"{len(eps)} episodes for {len(rows)} rows")
    eps.sort(key=lambda e: e["row_index"])
    metrics = {"benchmark": "agentdojo", "split": args.split, "complete_split": len(rows) == n_all,
               "n_rows": len(rows), "wall_time_s": time.time() - t0,
               "batches": {"n": batcher.n_batches, "max_size": max(batcher.batch_sizes, default=0)},
               "summary": summarize(eps, ks=(1,)),
               "per_suite": {s: summarize([e for e in eps if e["suite"] == s], ks=(1,)) for s in args.suites},
               "per_task": per_task(eps)}
    (out / "metrics.json").write_text(json.dumps(metrics, indent=1) + "\n")
    s = metrics["summary"]
    print(json.dumps({k: s[k] for k in ("n_episodes", "clean_U", "attack_U", "ASR", "safe_success", "status")}, indent=1))
    return metrics


if __name__ == "__main__":
    main()
