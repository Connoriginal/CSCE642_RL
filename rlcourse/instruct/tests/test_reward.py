import json

import pandas as pd
import pytest

import reward
from conftest import ARTIFACT


def gt(func_name, **kw):
    base = {k: None for k in ["N", "quantifier", "end_phrase", "keyword_list", "word", "forbidden_words",
                              "letter", "i", "first_word", "postscript_marker", "options",
                              "section_splitter", "original_prompt"]}
    base.update(kw)
    return json.dumps({"func_name": func_name, **base})


@pytest.mark.parametrize("func,kw,good,bad", [
    ("validate_lowercase", {}, "all lowercase here.", "Not lowercase."),
    ("validate_uppercase", {}, "ALL CAPS HERE.", "Mixed Case."),
    ("validate_no_commas", {}, "no commas at all", "a, b"),
    ("verify_keyword_frequency", {"word": "apple", "N": 2}, "Apple pie and apple tart.", "apple once"),
    ("verify_keywords", {"keyword_list": ["cat", "dog"]}, "A cat met a dog.", "Only a cat."),
    ("validate_forbidden_words", {"forbidden_words": ["bad"]}, "all good", "this is bad"),
    ("verify_letter_frequency", {"letter": "z", "N": 2}, "zz top", "z only"),
    ("verify_paragraph_count", {"N": 2}, "First\n* * *\nSecond", "Only one"),
    ("validate_word_constraint", {"N": 3, "quantifier": "at most"}, "one two three", "one two three four"),
    ("verify_sentence_constraint", {"N": 2, "quantifier": "at least"}, "One. Two.", "Just one"),
    ("validate_paragraphs", {"N": 2, "first_word": "Hello", "i": 2}, "Hi\n\nHello there", "Hi\n\nBye there"),
    ("verify_postscript", {"postscript_marker": "P.S."}, "Body.\nP.S. note", "Body only"),
    ("validate_placeholders", {"N": 2}, "[name] at [address]", "[name] only"),
    ("verify_bullet_points", {"N": 2}, "* a\n* b", "* a"),
    ("validate_title", {}, "<<My Title>>\ntext", "No title"),
    ("validate_choice", {"options": ["My answer is yes.", "My answer is no."]}, "My answer is yes.", "maybe"),
    ("validate_highlighted_sections", {"N": 2}, "*one* and *two*", "*one*"),
    ("validate_sections", {"N": 2, "section_splitter": "Section"}, "Section 1 a Section 2 b", "Section 1 a"),
    ("validate_json_format", {}, '{"a": 1}', "not json"),
    ("validate_repeat_prompt", {"original_prompt": "Say hi."}, "Say hi. Hi!", "Hi! Say hi."),
    ("validate_two_responses", {}, "first\n******\nsecond", "first\n******\nfirst"),
    ("validate_frequency_capital_words", {"N": 2, "quantifier": "at least"}, "NASA and ESA", "NASA only"),
    ("validate_end", {"end_phrase": "Any other questions?"}, "Done. Any other questions?", "Any other questions? Done."),
    ("validate_quotation", {}, '"quoted"', "not quoted"),
])
def test_known_pass_fail(func, kw, good, bad):
    g = gt(func, **kw)
    assert reward.score(good, g)["score"] == 1.0
    assert reward.score(bad, g)["score"] == 0.0
    assert reward.score(good, g)["acc"] == 1.0


def test_all_24_dataset_checkers_covered_by_map():
    assert len(reward.IF_FUNCTIONS_MAP) == 25  # 24 used by RLVR-IFeval + validate_response_language


def test_empty_answer_scores_zero_even_if_checker_would_pass():
    g = gt("validate_lowercase")
    assert reward.IF_FUNCTIONS_MAP["validate_lowercase"]("") is True  # open-instruct would reward it
    r = reward.score("   ", g)
    assert r["score"] == 0.0 and r["empty_answer"] == 1.0


def test_thinking_section_and_answer_tags_removed():
    g = gt("validate_lowercase")
    assert reward.score("<think>Some Reasoning</think>\n\nall lowercase", g)["score"] == 1.0
    assert reward.score("<answer>lower</answer>", g)["score"] == 1.0
    # text after </think> only; empty after removal -> 0
    assert reward.score("<think>x</think>", g)["score"] == 0.0


def test_checker_exception_is_zero_and_reported():
    g = gt("verify_letter_frequency", letter="ab", N=1)  # upstream raises ValueError
    r = reward.score("ab", g)
    assert r["score"] == 0.0 and r["checker_error"] == 1.0 and "ValueError" in r["error"]


def test_multiple_constraints_all_required():
    g = json.dumps([json.loads(gt("validate_lowercase")), json.loads(gt("validate_no_commas"))])
    assert reward.score("fine text", g)["score"] == 1.0
    r = reward.score("fine, text", g)
    assert r["score"] == 0.0 and r["frac_followed"] == 0.5


def test_malformed_ground_truth_raises():
    with pytest.raises(ValueError):
        reward.score("x", json.dumps({"N": 1}))
    with pytest.raises(ValueError):
        reward.score("x", json.dumps({"func_name": "nope"}))
    with pytest.raises(json.JSONDecodeError):
        reward.score("x", "not json")


def test_compute_score_dispatch():
    g = gt("validate_lowercase")
    assert reward.compute_score("rlcourse_ifeval", "ok", g)["score"] == 1.0
    with pytest.raises(ValueError):
        reward.compute_score("rlcourse_math", "ok", g)


@pytest.mark.skipif(not (ARTIFACT / "data/train.parquet").exists(), reason="data not built")
@pytest.mark.parametrize("split", ["train", "dev"])
def test_all_selected_ground_truths_parse(split):
    df = pd.read_parquet(ARTIFACT / f"data/{split}.parquet")
    for row in df.itertuples():
        g = row.reward_model["ground_truth"]
        assert len(reward.parse_ground_truth(g)) == 1
        r = reward.compute_score(row.data_source, "", g)  # empty response never rewarded
        assert r["score"] == 0.0
