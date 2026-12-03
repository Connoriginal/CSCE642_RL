"""IFBench final evaluation (allenai/IFBench_test, 300 prompts, 58 OOD constraints).

Prompts: allenai/IFBench_test @ ed7c12452594 (data/train-00000-of-00001.parquet, read with
pyarrow to_pylist). Verified identical (key, prompt, instruction_id_list, kwargs incl. float
values) to `ifbench/data/IFBench_test.jsonl` bundled in the official package at the pinned commit.
The repo-root data/IFBench_test.jsonl differs only in trailing whitespace of 2 prompts.

Scoring: official allenai/IFBench @ 488918665d53 code path — the `ifbench` package (installed at
that commit in the if_deps_v1 overlay) for the instruction registry and the vendored repo-root
evaluation_lib.py for `test_instruction_following_strict` / `_loose`, called in the same order as
the official run_eval.py (strict first; strict drops None kwargs in place, loose reuses them).
Metrics: prompt-level and instruction-level strict/loose accuracy (+ tier0/tier1), as in the
official print_report. The paper's headline number is prompt-level LOOSE accuracy.
Denominator = all 300 prompts. A missing/null response follows the official empty_output path
(all instructions False); an empty string fails every instruction in both modes (official code).
Determinism: `random` seeded per item, langdetect globally (if_eval_common.make_deterministic);
the official code is unseeded.

Usage:
  python eval_ifbench.py build --out <dir>/ifbench_prompts.jsonl
  python eval_ifbench.py score --generations gens.jsonl --out <new_dir> [--strip-think]
"""
import os
import argparse
import copy
import json
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))
import rlcourse_if_deps as deps  # noqa: E402

deps.ensure(check_nltk=True)
import pyarrow.parquet as pq  # noqa: E402

import if_eval_common as common  # noqa: E402
import vendor_ifbench_evaluation_lib as evaluation_lib  # noqa: E402

BENCHMARK = "ifbench"
REPO, REVISION = "allenai/IFBench_test", "ed7c12452594b7028b15807b86d3938150b663ae"
SOURCE_FILE = (Path(os.environ.get("HF_HOME", "<unset $HF_HOME>"), "hub/datasets--allenai--IFBench_test/snapshots")
               / REVISION / "data/train-00000-of-00001.parquet")
N_PROMPTS = 300
CODE = {"repo": "allenai/IFBench", "commit": "488918665d53f867fa908a293769ec6e71e74aec",
        "registry": "ifbench package (overlay)", "evaluation_lib": "vendor_ifbench_evaluation_lib.py"}


def load_items(path=SOURCE_FILE):
    items = []
    for x in pq.read_table(path).to_pylist():
        items.append({"id": f"ifbench_{x['key']}", "key": x["key"], "prompt": x["prompt"],
                      "instruction_id_list": list(x["instruction_id_list"]), "kwargs": x["kwargs"]})
    assert len({it["id"] for it in items}) == len(items)
    return items


def score_items(items, responses):
    """responses: id -> str (absent id = no response). Returns {"strict": [...], "loose": [...]}."""
    out = {"strict": [], "loose": []}
    for it in items:
        common.make_deterministic(BENCHMARK, it["key"])
        p2r = {it["prompt"]: responses[it["id"]]} if responses.get(it["id"]) is not None else {}
        inp = evaluation_lib.InputExample(key=it["key"], instruction_id_list=list(it["instruction_id_list"]),
                                          prompt=it["prompt"], kwargs=copy.deepcopy(it["kwargs"]))
        out["strict"].append(evaluation_lib.test_instruction_following_strict(inp, p2r))
        common.make_deterministic(BENCHMARK, it["key"])  # same draw for strict and loose
        out["loose"].append(evaluation_lib.test_instruction_following_loose(inp, p2r))
    return out


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    sub = ap.add_subparsers(dest="cmd", required=True)
    b = sub.add_parser("build")
    b.add_argument("--out", required=True)
    sc = sub.add_parser("score")
    sc.add_argument("--generations", required=True)
    sc.add_argument("--out", required=True, help="new directory for results_{strict,loose}_s<sample_index>.jsonl + summary.json")
    sc.add_argument("--strip-think", action="store_true",
                    help="score only text after the last </think> (default off: raw response)")
    args = ap.parse_args()
    items = load_items()
    assert len(items) == N_PROMPTS, len(items)
    source = {"repo": REPO, "revision": REVISION, "file": str(SOURCE_FILE),
              "sha256": common.sha256_file(SOURCE_FILE)}
    if args.cmd == "build":
        info = common.write_prompts(args.out, items, BENCHMARK, {"source_revision": REVISION})
        print(json.dumps({"prompts": info, "source": source}, indent=2))
        return
    summary = common.score_cli(args, items, score_items, BENCHMARK, {
        "source": source, "scorer_code": CODE, "missing_or_unusable_rule": "missing/status!=ok/null -> official empty_output (all instructions False); stays in denominator",
        "overlay_pins": deps.OVERLAY_PINS,
    })
    print(json.dumps({k: summary[k] for k in (*common.METRICS, "truncated_as_fail", "n_samples", "n_prompts")}, indent=2))


if __name__ == "__main__":
    main()
