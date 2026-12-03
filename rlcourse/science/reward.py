"""Rule verifier for the RLCourse science MCQ task (data_source='rlcourse_science_mcq').

Generalizes the reviewed science branch of lib/task_reward.py from fixed A-D to
the letters A..(num_options): the final-answer region (after the last </think>, if any)
must contain a last \\boxed{...} whose content, after strip(), equals the gold letter.
Like the GPQA-Diamond scorer (scripts/score_local_v2.py), no case folding or stripping
of punctuation/\\text{} wrappers is done: \\boxed{b}, \\boxed{B.} and \\boxed{\\text{B}} are wrong.

The pinned verl source must be importable (the boxed helpers live in verl).
"""
from pathlib import Path
import re
import sys

sys.path.insert(0, str(Path(__file__).resolve().parents[2] / 'lib'))  # repo lib/ (agent_post_training)
from agent_post_training.rewards.math_reward import final_answer_region, last_boxed_only_string, remove_boxed  # noqa: E402

DATA_SOURCE = 'rlcourse_science_mcq'
LETTERS = 'ABCDEFGHIJ'


def allowed_letters(extra_info):
    if not isinstance(extra_info, dict) or 'num_options' not in extra_info:
        raise ValueError('extra_info.num_options is required to define the allowed letters')
    n = int(extra_info['num_options'])
    if not 2 <= n <= len(LETTERS):
        raise ValueError('num_options must be in 2..10, got ' + str(n))
    return LETTERS[:n]


def score(solution_str, ground_truth, extra_info, require_think_close=False):
    letters = allowed_letters(extra_info)
    if not isinstance(ground_truth, str):
        raise TypeError('Ground truth must be a string')
    gold = ground_truth.strip()
    if len(gold) != 1 or gold not in letters:
        raise ValueError('Ground truth must be one letter in ' + letters)
    region = final_answer_region(solution_str, require_think_close)
    # Restrict the reused parser to the last marker: its spaced-box branch
    # otherwise prefers an earlier \boxed value over a later braced answer.
    start = max(region.rfind('\\boxed'), region.rfind('\\fbox')) if region is not None else -1
    boxed = last_boxed_only_string(region[start:]) if start >= 0 else None
    correct = False
    if boxed:
        try:
            answer = remove_boxed(boxed).strip()
        except AssertionError:
            answer = None
        correct = answer is not None and answer in letters and answer == gold
    return dict(score=float(correct), acc=float(correct), answer_found=float(boxed is not None))


def compute_score(data_source, solution_str, ground_truth, extra_info=None, require_think_close=False, **kwargs):
    """verl custom_reward_function entry point."""
    if data_source != DATA_SOURCE:
        raise ValueError('Unsupported data source for science MCQ verifier: ' + str(data_source))
    return score(solution_str, ground_truth, extra_info, require_think_close=require_think_close)
