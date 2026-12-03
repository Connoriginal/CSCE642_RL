"""IFEval final evaluation (google/IFEval, 541 prompts) with the official metrics.

Prompts: google/IFEval @ 966cd89545d6 `ifeval_input_data.jsonl` (the HF copy). Known difference
from the google-research repo's data/input_data.jsonl @ e6890f85: key 2785's prompt says "at least
one placeholder" on HF but "at least 3 placeholders" in the repo (fixed upstream 2024-06-11,
commit 26d8ccda); kwargs (num_placeholders=3) are identical, so the official check is the same.

Scoring: the vendored official google-research evaluation_lib
(`test_instruction_following_strict` / `_loose`) and instructions registry, called once per item
with a one-entry {prompt: response} map. Metrics are exactly the official report:
prompt-level strict/loose and instruction-level strict/loose accuracy (+ tier0/tier1 breakdown).
Denominator = all 541 prompts / 834 instructions. A missing or null response is scored as ""
(the official scorer would raise KeyError instead); "" fails every instruction in both modes,
as in the official code. Determinism: `random` is seeded per item and langdetect globally
(if_eval_common.make_deterministic); the official code is unseeded and its random fallback is hit
by keys 1122 and 1129 (non-letter "letter" kwarg), so those two can differ run-to-run upstream.
See if_eval_common.py for the generation I/O contract.

Usage:
  python eval_ifeval.py build --out <dir>/ifeval_prompts.jsonl
  python eval_ifeval.py score --generations gens.jsonl --out <new_dir> [--strip-think]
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
import if_eval_common as common  # noqa: E402
from vendor_google_ifeval import evaluation_lib  # noqa: E402

BENCHMARK = "ifeval"
REPO, REVISION = "google/IFEval", "966cd89545d6b6acfd7638bc708b98261ca58e84"
SOURCE_FILE = (Path(os.environ.get("HF_HOME", "<unset $HF_HOME>"), "hub/datasets--google--IFEval/snapshots")
               / REVISION / "ifeval_input_data.jsonl")
N_PROMPTS = 541
CODE = {"repo": "google-research/google-research", "commit": "e6890f85757dd84e27ca6df2dd30651dafad28e0",
        "path": "instruction_following_eval", "vendored_as": "vendor_google_ifeval"}


def load_items(path=SOURCE_FILE):
    items = []
    with open(path, encoding="utf-8") as f:
        for line in f:
            if line.strip():
                x = json.loads(line)
                items.append({"id": f"ifeval_{x['key']}", "key": x["key"], "prompt": x["prompt"],
                              "instruction_id_list": x["instruction_id_list"], "kwargs": x["kwargs"]})
    assert len({it["id"] for it in items}) == len(items)
    return items


def score_items(items, responses):
    """responses: id -> str. Returns {"strict": [OutputExample], "loose": [...]} in item order."""
    out = {"strict": [], "loose": []}
    for it in items:
        resp = responses.get(it["id"]) or ""
        for mode, fn in (("strict", evaluation_lib.test_instruction_following_strict),
                         ("loose", evaluation_lib.test_instruction_following_loose)):
            common.make_deterministic(BENCHMARK, it["key"])  # same draw for strict and loose
            inp = evaluation_lib.InputExample(key=it["key"], instruction_id_list=list(it["instruction_id_list"]),
                                              prompt=it["prompt"], kwargs=copy.deepcopy(it["kwargs"]))
            out[mode].append(fn(inp, {it["prompt"]: resp}))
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
        "source": source, "scorer_code": CODE, "missing_or_unusable_rule": "missing/status!=ok/null scored as empty string; stays in denominator; fails all instructions",
        "overlay_pins": deps.OVERLAY_PINS,
    })
    print(json.dumps({k: summary[k] for k in (*common.METRICS, "truncated_as_fail", "n_samples", "n_prompts")}, indent=2))


if __name__ == "__main__":
    main()
