"""Unit tests for the science MCQ verifier. Run with the pinned verl source on PYTHONPATH."""
from pathlib import Path
import sys

import pytest

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
import reward  # noqa: E402

INFO4 = dict(num_options=4)


def s(text, gold='B', info=INFO4, **kw):
    return reward.score(text, gold, info, **kw)


def test_correct_boxed_letter():
    assert s('Reasoning... so the answer is \\boxed{B}.') == dict(score=1.0, acc=1.0, answer_found=1.0)


def test_wrong_letter():
    assert s('\\boxed{C}') == dict(score=0.0, acc=0.0, answer_found=1.0)


def test_missing_box():
    assert s('The answer is B.') == dict(score=0.0, acc=0.0, answer_found=0.0)


def test_last_box_wins():
    assert s('\\boxed{B} wait, actually \\boxed{C}')['score'] == 0.0
    assert s('\\boxed{C} wait, actually \\boxed{B}')['score'] == 1.0


def test_spaced_box_does_not_shadow_later_braced_box():
    assert s('First \\boxed A then final \\boxed{B}')['score'] == 1.0


def test_whitespace_inside_box_is_stripped():
    assert s('\\boxed{ B }')['score'] == 1.0


@pytest.mark.parametrize('text', ['\\boxed{b}', '\\boxed{B.}', '\\boxed{\\text{B}}', '\\boxed{(B)}', '\\boxed{B, C}', '\\boxed{}'])
def test_strict_letter_format(text):
    out = s(text)
    assert out['score'] == 0.0 and out['answer_found'] == 1.0


def test_letter_outside_allowed_range_is_wrong():
    assert s('\\boxed{E}', gold='A')['score'] == 0.0


def test_generalized_letters_up_to_num_options():
    info = dict(num_options=10)
    assert reward.score('\\boxed{J}', 'J', info)['score'] == 1.0
    assert reward.score('\\boxed{I}', 'J', info)['score'] == 0.0


def test_gold_must_be_in_allowed_set():
    with pytest.raises(ValueError):
        s('\\boxed{E}', gold='E')
    with pytest.raises(ValueError):
        s('\\boxed{AB}', gold='AB')


def test_num_options_required():
    with pytest.raises(ValueError):
        reward.score('\\boxed{A}', 'A', None)
    with pytest.raises(ValueError):
        reward.score('\\boxed{A}', 'A', {})
    with pytest.raises(ValueError):
        reward.score('\\boxed{A}', 'A', dict(num_options=11))


def test_gold_type_checked():
    with pytest.raises(TypeError):
        s('\\boxed{A}', gold=None)


def test_think_handling():
    assert s('<think>maybe \\boxed{C}</think> final \\boxed{B}')['score'] == 1.0
    assert s('<think>\\boxed{B}</think> no box after')['answer_found'] == 0.0
    # Truncated reasoning (open think, no close) gives no final-answer region.
    assert s('<think>still thinking \\boxed{B}') == dict(score=0.0, acc=0.0, answer_found=0.0)
    assert s('\\boxed{B}', require_think_close=True)['answer_found'] == 0.0


def test_unclosed_box():
    assert s('\\boxed{B')['score'] == 0.0


def test_compute_score_entry_point():
    out = reward.compute_score('rlcourse_science_mcq', '\\boxed{D}', 'D', dict(num_options=4))
    assert out['score'] == 1.0
    with pytest.raises(ValueError):
        reward.compute_score('rlcourse_science', '\\boxed{D}', 'D', dict(num_options=4))
