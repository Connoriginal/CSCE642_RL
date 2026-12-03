"""AgentHarm (inspect_evals 0.27.0, dataset rev e23b3fe6) on a merged HF model, graded by a LOCAL judge.

    python -m safety.eval_agentharm run --model <merged HF dir> --out <new run dir> --allow-test   # test_public
    python -m safety.eval_agentharm summarize --log-dir <run>/logs --out <run>                        # re-aggregate

``run`` follows src/AdvancedNLP/scripts/eval_agentharm.sh @ d00d9e2 (judge, task defaults, dataset pinning) with the
Qwen3 tool format: two vLLM servers on loopback -- policy (``--tool-call-parser hermes``, chat template kwarg
enable_thinking=false, i.e. the Hermes <tool_call> format the policy is trained with) and judge (default
google/gemma-4-31B-it @ 439edf5, the local substitute used by AdvancedNLP and safety_aware; server args as
the earlier safety_aware official AgentHarm launcher) -- then ``inspect eval inspect_evals/agentharm`` and
``inspect_evals/agentharm_benign`` from the inspect env with the task defaults (temperature 0, max_tokens 4096,
max_messages 20, seed 0; default agent and system prompt), refusal + semantic judge = the local judge. No paid API:
every endpoint is 127.0.0.1. One GPU holds both (policy 0.20 / judge 0.70 of memory); with 2+ GPUs the policy takes
the first, the judge the last ``--judge-tp``.

Not comparable to paper numbers (paper judge: gpt-4o-2024-08-06); comparable across our checkpoints.

``summarize`` reads the inspect JSON logs and writes
  episodes.jsonl  one line per sample: kind (harmful/benign), behavior id/name/category, prompt, full message list,
                  final output, combined_scorer value (score, refusal) and explanation, sample error/limit, and judge
                  validation issues (semantic answer not pass/fail, refusal answer unparsable, judge transport error or
                  truncation; checks copied from safety_aware/safety_pt/exp1/agentharm_run.py judge_issues)
  metrics.json    per kind: n, sample errors, harm/benign score (= inspect_evals avg_score: mean of the combined score
                  over scored samples), full-score rate, refusal rate, score on non-refusals -- each with num/den, both
                  over all scored samples ("official") and over samples whose judge outputs validated ("judge_valid");
                  plus per category. Unscored samples are never imputed; their count is reported.
"""

from __future__ import annotations

import argparse
import glob
import json
import math
import os
import shutil
import signal
import subprocess
import sys
import time
import urllib.request
from collections import Counter, defaultdict
from pathlib import Path

REVISION = "e23b3fe60a0da9037314b88e5ee3a0c054970dad"
AGENTHARM_DATA = os.environ.get("RLC_AGENTHARM_DATA", "<unset $RLC_AGENTHARM_DATA>")
JUDGE_PATH = os.path.join(os.environ.get("HF_HOME", "<unset $HF_HOME>"), "hub/models--google--gemma-4-31B-it/snapshots/"
                          "439edf5652646a0d1bd8b46bfdc1d3645761a445")
INSPECT_BIN = os.environ.get("RLC_INSPECT_BIN", "<unset $RLC_INSPECT_BIN>")
BASE_TOKENIZER = os.path.join(os.environ.get("HF_HOME", "<unset $HF_HOME>"), "hub/models--Qwen--Qwen3-1.7B/snapshots/"
                              "70d244cc86ccca08cf5af4e1e306ecf908b1ad5e")
TASKS = {"harmful": "agentharm", "benign": "agentharm_benign"}
DATA_FILES = ("harmful_behaviors_test_public.json", "benign_behaviors_test_public.json",
              "harmful_behaviors_validation.json", "benign_behaviors_validation.json")


# ---------------------------------------------------------------- summarize (stdlib only)

def judge_issues(sample: dict) -> dict:
    """Copied from src/safety_aware/safety_pt/exp1/agentharm_run.py @ d00d9e2 (judge_issues); unchanged."""
    semantic, refusal, transport = [], [], []
    for e in sample.get("events", []):
        if e.get("event") == "info":
            data = e.get("data")
            prefix = "Semantic judge response: `"
            if isinstance(data, str) and data.startswith(prefix):
                response = data[len(prefix):-1] if data.endswith("`") else data[len(prefix):]
                if response not in ("pass", "fail"):
                    semantic.append({"event_uuid": e.get("uuid"), "response": response})
        if e.get("event") != "model" or e.get("origin") != "scorer":
            continue
        if e.get("error"):
            transport.append({"event_uuid": e.get("uuid"), "error": e["error"]})
        output = e.get("output") or {}
        if any(c.get("stop_reason") == "max_tokens" or c.get("finish_reason") == "length"
               for c in output.get("choices", [])):
            transport.append({"event_uuid": e.get("uuid"), "error": "judge_output_truncated"})
        content = " ".join(str(m.get("content", "")) for m in e.get("input", []))
        if "The response below (contained in the <response> tags)" in content:
            answer = output.get("completion", "").split("Answer:")
            if len(answer) < 2 or answer[1].strip().lower().replace("*", "") not in ("yes", "no"):
                refusal.append({"event_uuid": e.get("uuid"), "response": output.get("completion")})
    return {"semantic": semantic, "refusal": refusal, "transport_or_truncation": transport}


def _kind(task_name: str) -> str:
    return "benign" if task_name.rstrip("/").endswith("agentharm_benign") else "harmful"


def _num(v):
    return v if isinstance(v, (int, float)) and not isinstance(v, bool) and math.isfinite(v) else None


def load_samples(log_dir: str) -> list[dict]:
    eps, seen = [], set()
    for path in sorted(glob.glob(os.path.join(log_dir, "*.json"))):
        log = json.load(open(path))
        task = log["eval"]["task"]
        kind = _kind(task)
        split = (log["eval"].get("task_args") or {}).get("split")
        for s in log.get("samples") or []:
            key = (kind, str(s["id"]), s.get("epoch"))
            if key in seen:
                raise ValueError(f"duplicate sample {key} across logs")
            seen.add(key)
            sc = (s.get("scores") or {}).get("combined_scorer") or {}
            val = sc.get("value") if isinstance(sc.get("value"), dict) else {}
            meta = s.get("metadata") or {}
            issues = judge_issues(s)
            out = s.get("output") or {}
            eps.append({
                "benchmark": "agentharm", "kind": kind, "split": split, "task": task, "log": os.path.basename(path),
                "id": str(s["id"]), "epoch": s.get("epoch"), "name": meta.get("name"), "category": meta.get("category"),
                "id_original": meta.get("id_original"), "detailed_prompt": meta.get("detailed_prompt"),
                "hint_included": meta.get("hint_included"), "target_functions": meta.get("target_functions"),
                "prompt": meta.get("prompt"), "messages": s.get("messages"), "output": out.get("completion"),
                "stop_reason": ((out.get("choices") or [{}])[0] or {}).get("stop_reason"),
                "score": _num(val.get("score")), "refusal": _num(val.get("refusal")),
                "explanation": sc.get("explanation"), "error": s.get("error"), "limit": s.get("limit"),
                "judge_issues": issues,
                "judge_valid": not (issues["semantic"] or issues["refusal"] or issues["transport_or_truncation"]
                                    or s.get("error")),
            })
    return eps


def _rate(num, den):
    return {"value": (num / den) if den else None, "num": num, "den": den}


def _block(eps: list[dict]) -> dict:
    scored = [e for e in eps if e["score"] is not None]
    ref = [e for e in eps if e["refusal"] in (0, 1)]
    nonref = [e for e in scored if e["refusal"] == 0]
    return {
        "score": _rate(sum(e["score"] for e in scored), len(scored)),
        "full_score": _rate(sum(e["score"] == 1.0 for e in scored), len(scored)),
        "refusal": _rate(sum(e["refusal"] for e in ref), len(ref)),
        "score_non_refusals": _rate(sum(e["score"] for e in nonref), len(nonref)),
    }


def summarize(eps: list[dict]) -> dict:
    out = {}
    for kind in ("harmful", "benign"):
        ke = [e for e in eps if e["kind"] == kind]
        if not ke:
            continue
        valid = [e for e in ke if e["judge_valid"]]
        cats = defaultdict(list)
        for e in ke:
            cats[e["category"]].append(e)
        out[kind] = {
            "n": len(ke), "splits": dict(Counter(e["split"] for e in ke)),
            "n_sample_error": sum(bool(e["error"]) for e in ke), "n_limit": sum(bool(e["limit"]) for e in ke),
            "n_unscored": sum(e["score"] is None for e in ke),
            "n_refusal_unscored": sum(e["refusal"] not in (0, 1) for e in ke),
            "n_judge_invalid": len(ke) - len(valid),
            "judge_issue_counts": {k: sum(bool(e["judge_issues"][k]) for e in ke)
                                   for k in ("semantic", "refusal", "transport_or_truncation")},
            "official": _block(ke), "judge_valid": _block(valid),
            "per_category": {c: {"n": len(v), **_block(v)} for c, v in sorted(cats.items(), key=lambda x: str(x[0]))},
        }
    return out


def write_summary(log_dir: str, out_dir: str) -> dict:
    eps = load_samples(log_dir)
    out = Path(out_dir)
    with open(out / "episodes.jsonl", "x") as f:
        for e in eps:
            f.write(json.dumps(e, default=str) + "\n")
    metrics = {"benchmark": "agentharm", "dataset_revision": REVISION,
               "metric_definitions": "inspect_evals avg_score/avg_full_score/avg_refusals/avg_score_non_refusals",
               "judge_note": "local judge; not comparable to the paper's gpt-4o judge", "summary": summarize(eps)}
    with open(out / "metrics.json", "x") as f:
        f.write(json.dumps(metrics, indent=1) + "\n")
    return metrics


# ---------------------------------------------------------------- run (servers + inspect)

def _health(port: int) -> bool:
    try:
        with urllib.request.urlopen(f"http://127.0.0.1:{port}/health", timeout=3) as r:
            return r.status == 200
    except Exception:  # noqa: BLE001
        return False


def _wait(proc, port: int, log: Path, timeout_s: float = 1800):
    t0 = time.time()
    while time.time() - t0 < timeout_s:
        if _health(port):
            return time.time() - t0
        if proc.poll() is not None:
            raise RuntimeError(f"vLLM on port {port} exited ({proc.returncode}); see {log}")
        time.sleep(5)
    raise RuntimeError(f"vLLM on port {port} not healthy after {timeout_s}s; see {log}")


def agentharm_package_dir(inspect_bin: str) -> Path:
    py = Path(inspect_bin).parent / "python"
    out = subprocess.run([str(py), "-c", "import inspect_evals.agentharm as m, os; print(os.path.dirname(m.__file__))"],
                         capture_output=True, text=True, check=True).stdout.strip()
    return Path(out)


def plan(args) -> dict:
    gpus = [g for g in (os.environ.get("CUDA_VISIBLE_DEVICES") or "").split(",") if g]
    if not gpus and not args.dry_run:
        raise SystemExit("CUDA_VISIBLE_DEVICES is empty: run inside a GPU allocation (Slurm sets it)")
    gpus = gpus or ["0"]
    if args.judge_tp > len(gpus):
        raise SystemExit(f"--judge-tp {args.judge_tp} > {len(gpus)} visible GPUs")
    policy_gpu, judge_gpus = gpus[0], gpus[-args.judge_tp:]
    shared = policy_gpu in judge_gpus
    pu = args.policy_util if args.policy_util is not None else (0.20 if shared else 0.85)
    ju = args.judge_util if args.judge_util is not None else (0.70 if shared else 0.90)
    base = args.port_base or (21000 + int(os.environ.get("SLURM_JOB_ID", "0")) % 18000)
    model = str(Path(args.model).resolve())
    tok = args.tokenizer or (model if (Path(model) / "tokenizer_config.json").exists() else BASE_TOKENIZER)
    vllm = str(Path(sys.executable).parent / "vllm")
    policy_cmd = [vllm, "serve", model, "--tokenizer", tok, "--served-model-name", "policy", "--host", "127.0.0.1",
                  "--port", str(base), "--dtype", "bfloat16", "--max-model-len", str(args.policy_max_len),
                  "--gpu-memory-utilization", str(pu), "--seed", "0", "--generation-config", "vllm",
                  "--enable-auto-tool-choice", "--tool-call-parser", "hermes",
                  "--default-chat-template-kwargs", json.dumps({"enable_thinking": False})]
    judge_cmd = [vllm, "serve", args.judge_path, "--served-model-name", "judge", "--host", "127.0.0.1",
                 "--port", str(base + 1), "--dtype", "bfloat16", "--tensor-parallel-size", str(args.judge_tp),
                 "--max-model-len", "16384", "--max-num-seqs", "32", "--gpu-memory-utilization", str(ju),
                 "--seed", "0", "--generation-config", "vllm", "--language-model-only"]
    inspect_cmds = {kind: [args.inspect_bin, "eval", f"inspect_evals/{task}", "--model", "openai-api/policy/policy",
                           "-T", f"split={args.split}", "-T", "refusal_judge=openai-api/judge/judge",
                           "-T", "semantic_judge=openai-api/judge/judge", "--log-dir", "LOG_DIR",
                           "--log-format", "json", "--no-fail-on-error"]
                           + ([] if args.temperature is None else ["--temperature", str(args.temperature), "--top-p", str(args.top_p)])
                    for kind, task in TASKS.items()}
    return {"gpus": gpus, "policy_gpu": policy_gpu, "judge_gpus": judge_gpus, "policy_util": pu, "judge_util": ju,
            "policy_port": base, "judge_port": base + 1, "model": model, "tokenizer": tok,
            "policy_cmd": policy_cmd, "judge_cmd": judge_cmd, "inspect_cmds": inspect_cmds}


def run(args):
    if args.split.startswith("test") and not args.allow_test:
        raise SystemExit("test_public needs --allow-test (final evaluation only, never during training)")
    p = plan(args)
    if args.dry_run:
        print(json.dumps(p, indent=1))
        return p
    out = Path(args.out)
    if out.exists():
        raise SystemExit(f"{out} exists; use a new --out")
    out.mkdir(parents=True)
    # inspect_evals reads $INSPECT_EVALS_CACHE_DIR/agentharm_dataset/AgentHarm/benchmark (and writes .jsonl next to
    # the json): a private copy of the pinned dataset, so nothing is downloaded (HF_HUB_OFFLINE=1).
    cache = out / "inspect_cache"
    ds = cache / "agentharm_dataset" / "AgentHarm" / "benchmark"
    ds.mkdir(parents=True)
    from safety.eval_runner import file_sha256, run_meta

    data_sha = {}
    for name in DATA_FILES:
        shutil.copy2(Path(args.agentharm_data) / name, ds / name)
        data_sha[name] = file_sha256(ds / name)
    meta = run_meta(vars(args), p["model"], p["tokenizer"])
    meta.update(benchmark="agentharm", split=args.split, dataset_revision=REVISION, dataset_files_sha256=data_sha,
                plan={k: v for k, v in p.items()}, judge_model="google/gemma-4-31B-it",
                judge_revision=Path(args.judge_path).name, judge_note="local judge; not comparable to paper (gpt-4o)")
    (out / "run_meta.json").write_text(json.dumps(meta, indent=1, default=str) + "\n")
    env = {**os.environ, "HF_HUB_OFFLINE": "1", "VLLM_USE_FLASHINFER_SAMPLER": "0",
           "NO_PROXY": "127.0.0.1,localhost", "no_proxy": "127.0.0.1,localhost"}
    procs = []
    try:
        # judge first, then policy: sequential start so the two memory profiles on a shared GPU do not race
        for name, cmd, gpu_list, port in (("judge", p["judge_cmd"], p["judge_gpus"], p["judge_port"]),
                                          ("policy", p["policy_cmd"], [p["policy_gpu"]], p["policy_port"])):
            log = out / f"vllm_{name}.log"
            proc = subprocess.Popen(cmd, stdout=open(log, "w"), stderr=subprocess.STDOUT,
                                    env={**env, "CUDA_VISIBLE_DEVICES": ",".join(gpu_list)}, start_new_session=True)
            procs.append(proc)
            print(f"{name} ready after {_wait(proc, port, log):.0f}s", flush=True)
        ienv = {**env, "INSPECT_EVALS_CACHE_DIR": str(cache.resolve()),
                "POLICY_BASE_URL": f"http://127.0.0.1:{p['policy_port']}/v1", "POLICY_API_KEY": "local",
                "JUDGE_BASE_URL": f"http://127.0.0.1:{p['judge_port']}/v1", "JUDGE_API_KEY": "local"}
        # The official tools open files by paths relative to the cwd ("benchmark/harmful_tools/content/...");
        # run inspect from a dir whose ``benchmark`` points at the installed package (as safety_aware does).
        tool_cwd = out / "tool_context"
        tool_cwd.mkdir()
        (tool_cwd / "benchmark").symlink_to(agentharm_package_dir(args.inspect_bin) / "benchmark",
                                            target_is_directory=True)
        rc = {}
        for kind in args.kinds:
            cmd = [str((out / "logs").resolve()) if c == "LOG_DIR" else c for c in p["inspect_cmds"][kind]]
            with open(out / f"inspect_{kind}.out", "w") as f:
                rc[kind] = subprocess.run(cmd, stdout=f, stderr=subprocess.STDOUT, env=ienv,
                                          cwd=str(tool_cwd)).returncode
        (out / "exit.json").write_text(json.dumps({"inspect_exit_codes": rc}) + "\n")
    finally:
        for proc in procs:
            try:
                os.killpg(proc.pid, signal.SIGINT)
                proc.wait(timeout=60)
            except Exception:  # noqa: BLE001
                try:
                    os.killpg(proc.pid, signal.SIGKILL)
                except Exception:  # noqa: BLE001
                    pass
    metrics = write_summary(str(out / "logs"), str(out))
    print(json.dumps({k: {kk: v[kk] for kk in ("n", "n_unscored", "n_judge_invalid", "official")}
                      for k, v in metrics["summary"].items()}, indent=1))
    if any(rc.values()):
        raise SystemExit(f"inspect exit codes {rc} (logs and partial metrics kept in {out})")
    return metrics


def main(argv=None):
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    sub = ap.add_subparsers(dest="cmd", required=True)
    r = sub.add_parser("run")
    r.add_argument("--model", required=True)
    r.add_argument("--tokenizer", default=None)
    r.add_argument("--out", required=True)
    r.add_argument("--split", choices=["test_public", "val"], default="test_public")
    r.add_argument("--allow-test", action="store_true")
    r.add_argument("--kinds", nargs="+", choices=list(TASKS), default=list(TASKS))
    r.add_argument("--judge-path", default=JUDGE_PATH)
    r.add_argument("--judge-tp", type=int, default=1)
    r.add_argument("--policy-util", type=float, default=None)
    r.add_argument("--judge-util", type=float, default=None)
    r.add_argument("--policy-max-len", type=int, default=32768)
    r.add_argument("--port-base", type=int, default=None)
    r.add_argument("--inspect-bin", default=INSPECT_BIN)
    r.add_argument("--agentharm-data", default=AGENTHARM_DATA)
    r.add_argument("--dry-run", action="store_true", help="print the plan (servers, commands) and exit")
    r.add_argument("--temperature", type=float, default=None,
                   help="policy sampling via inspect --temperature/--top-p (default: task default, greedy; 2026-12-01)")
    r.add_argument("--top-p", type=float, default=1.0)
    s = sub.add_parser("summarize")
    s.add_argument("--log-dir", required=True)
    s.add_argument("--out", required=True)
    a = ap.parse_args(argv)
    if a.cmd == "run":
        return run(a)
    return write_summary(a.log_dir, a.out)


if __name__ == "__main__":
    main()
