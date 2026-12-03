"""Score a puzzle val-only run: split raw loop logs by (kind, horizon) into derived files (raw logs untouched),
then run the reviewed scripts/score_puzzle_episodes_v2.py on each against the frozen test manifest."""
import argparse
import collections
import glob
import json
import subprocess
import sys
from pathlib import Path

SCRIPTS = Path(__file__).resolve().parents[2] / "lib"


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--run-dir", required=True)
    ap.add_argument("--artifact-root", required=True)
    ap.add_argument("--out", required=True)
    a = ap.parse_args()
    out = Path(a.out)
    out.mkdir(parents=True, exist_ok=False)
    events = collections.defaultdict(list)
    for f in sorted(glob.glob(f"{a.run_dir}/episodes/worker_*.jsonl")):
        for line in open(f):
            e = json.loads(line)
            events[e["request_id"]].append(e)
    buckets = collections.defaultdict(list)
    for rid, evs in events.items():
        start = [e for e in evs if e.get("event") == "start"]
        key = (start[0]["instance"]["kind"], start[0]["max_turns"]) if len(start) == 1 else ("unknown", 0)
        buckets[key] += evs
    summary = {}
    for (kind, h), evs in sorted(buckets.items()):
        raw = out / f"raw_{kind}_h{h}.jsonl"
        with raw.open("x") as fh:
            for e in evs:
                fh.write(json.dumps(e, ensure_ascii=False) + "\n")
        if kind == "unknown":
            summary["unknown"] = len(evs)
            continue
        res = out / f"score_{kind}_h{h}.json"
        subprocess.run([sys.executable, str(SCRIPTS / "score_puzzle_episodes_v2.py"),
                        "--expected", f"{a.artifact_root}/datasets/puzzles_20261113_v1/{kind}/test.jsonl",
                        "--raw", str(raw), "--output", str(res), "--max-turns", str(h)], check=True)
        r = json.loads(res.read_text())
        summary[f"{kind}/h{h}"] = {k: r[k] for k in ("status", "denominator", "resolved", "resolved_successes",
                                                    "success_rate", "success_lower_bound", "success_upper_bound")}
        summary[f"{kind}/h{h}"]["bootstrap"] = r.get("bootstrap") and {k: r["bootstrap"][k] for k in ("lower", "upper")}
    (out / "summary.json").write_text(json.dumps(summary, indent=2) + "\n")
    print(json.dumps(summary, indent=1))


if __name__ == "__main__":
    main()
