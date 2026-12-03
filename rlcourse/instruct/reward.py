"""RLVR verifier for the RLCourse instruction-following (IF) track.

Ground truth format: the `ground_truth` string of allenai/RLVR-IFeval @ 47c03c73621c, a JSON
object {"func_name": <checker>, <arg>: value-or-null, ...}. This format was built for
open-instruct's `IFEvalVerifierOld` ("ifeval_old"), which dispatches to
`IF_FUNCTIONS_MAP[func_name](answer, **non_null_args)`. The checkers are vendored unmodified in
vendor_open_instruct_if_functions.py (provenance in its header); none are re-implemented here.

Score definition (strict, binary):
  answer = open-instruct `remove_thinking_section(prediction)`: drop "<|assistant|>", keep the
           text after the last "</think>", drop "<answer>"/"</answer>", strip.
  score  = 1.0 iff answer is non-empty AND every constraint in ground_truth is satisfied, else 0.0.
  acc    = score.
  Each RLVR-IFeval row carries exactly one constraint; a JSON list of constraint objects is also
  accepted and then all of them must hold.

Deviations from open-instruct, both conservative (they can only lower the score):
  * Empty/whitespace-only answers score 0. open-instruct would give 1 to e.g. an empty answer for
    "all lowercase" or "no commas"; the official IFEval scorer (evaluation_lib) also fails empty
    responses, so this keeps the training reward aligned with evaluation and blocks a trivial hack.
  * A checker exception (e.g. langdetect on symbol-only text) scores 0 and is reported in
    `error` (also `invalid`=1), instead of propagating. Malformed ground truth (bad JSON, unknown func_name) raises:
    that is a data bug, never a zero reward.

Entry points: `score(solution_str, ground_truth, extra_info=None)` and the verl custom-reward
signature `compute_score(data_source, solution_str, ground_truth, extra_info=None, **kwargs)`.
"""
import json
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))
import rlcourse_if_deps as deps  # noqa: E402

deps.ensure(check_nltk=True)  # fail loudly in Ray workers instead of scoring NLTK constraints 0
import vendor_open_instruct_if_functions as if_functions  # noqa: E402

DATA_SOURCE = "rlcourse_ifeval"
IF_FUNCTIONS_MAP = if_functions.IF_FUNCTIONS_MAP


def remove_thinking_section(prediction: str) -> str:
    """Copy of open-instruct ground_truth_utils.remove_thinking_section (selected_input=False path),
    open-instruct @ 0b0306a99060955cd8226db739b431d5615421c9."""
    prediction = prediction.replace("<|assistant|>", "").strip()
    prediction = prediction.split("</think>")[-1]
    prediction = prediction.replace("<answer>", "").replace("</answer>", "")
    return prediction.strip()


def parse_ground_truth(ground_truth):
    """Return a list of constraint dicts; raise on malformed input."""
    gt = json.loads(ground_truth) if isinstance(ground_truth, str) else ground_truth
    constraints = gt if isinstance(gt, list) else [gt]
    if not constraints:
        raise ValueError("ground_truth has no constraints")
    out = []
    for c in constraints:
        if not isinstance(c, dict) or "func_name" not in c:
            raise ValueError(f"constraint missing func_name: {c!r}")
        if c["func_name"] not in IF_FUNCTIONS_MAP:
            raise ValueError(f"unknown func_name: {c['func_name']!r}")
        out.append(dict(c))
    return out


def check_constraint(answer: str, constraint: dict) -> bool:
    """IFEvalVerifierOld semantics: call the checker with the non-null arguments."""
    c = dict(constraint)
    func = IF_FUNCTIONS_MAP[c.pop("func_name")]
    kwargs = {k: v for k, v in c.items() if v is not None}
    return bool(func(answer, **kwargs))


def score(solution_str, ground_truth, extra_info=None) -> dict:
    constraints = parse_ground_truth(ground_truth)
    if not isinstance(solution_str, str):
        raise TypeError("solution_str must be a string")
    answer = remove_thinking_section(solution_str)
    followed, error = [], ""
    for c in constraints:
        if not answer:
            followed.append(False)
            continue
        try:
            followed.append(check_constraint(answer, c))
        except Exception as exc:  # checker crash on this answer -> not followed, reported
            followed.append(False)
            error = f"{c['func_name']}: {type(exc).__name__}: {exc}"[:300]
    ok = bool(answer) and all(followed)
    return {
        "score": float(ok),
        "acc": float(ok),
        "n_constraints": float(len(constraints)),
        "frac_followed": float(sum(followed)) / len(constraints),
        "empty_answer": float(not answer),
        "checker_error": float(bool(error)),
        "invalid": float(bool(error)),  # mixed-reward contract: checker crash = invalid, not a silent 0
        "error": error,
    }


def compute_score(data_source, solution_str, ground_truth, extra_info=None, **kwargs):
    if data_source != DATA_SOURCE:
        raise ValueError(f"Unsupported data_source for IF verifier: {data_source}")
    return score(solution_str, ground_truth, extra_info)
