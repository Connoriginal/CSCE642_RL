import json

import pandas as pd
import pytest

import build_data
from conftest import ARTIFACT

DATA = ARTIFACT / "data"


def test_base_instruction_strips_constraint_anywhere():
    t = "Answer with at least / around / at most {N} words"
    assert build_data.base_instruction("Answer with around 36 words Write CSS.", t) == "Write CSS."
    t2 = "In your response, the word {word} should appear {N} times."
    c = "What is X? In your response, the word cat should appear 3 times."
    assert build_data.base_instruction(c, t2) == "What is X?"
    with pytest.raises(ValueError):
        build_data.base_instruction("unrelated", t2)


def test_trailing_placeholder_removed_completely():
    # Regression: a lazy ".+?" for a trailing placeholder left the marker/options text in the base.
    t = "At the end of your response, please explicitly add a postscript starting with {postscript marker}"
    c = "At the end of your response, please explicitly add a postscript starting with Before I forget: Can you help?"
    assert build_data.base_instruction(c, t, {"postscript_marker": "Before I forget:"}) == "Can you help?"
    t2 = "From Answer with one of the following options: {options}"
    c2 = "From Answer with one of the following options: yes/no/maybe Q: Translate it?"
    assert build_data.base_instruction(c2, t2, {"options": "yes/no/maybe"}) == "Q: Translate it?"
    with pytest.raises(ValueError):
        build_data.base_instruction(c, t)  # gt required for a trailing placeholder


def test_ngram_rule_detects_shared_13_tokens():
    test = "alpha beta gamma delta epsilon zeta eta theta iota kappa lambda mu nu xi"
    grams = build_data.ngrams(build_data.tokens(test))
    hit = "Prefix ALPHA beta gamma delta epsilon zeta eta theta iota kappa lambda mu nu."
    miss = "alpha beta gamma delta epsilon zeta eta theta iota kappa lambda mu"  # 12 tokens
    assert build_data.ngrams(build_data.tokens(hit)) & grams
    assert not build_data.ngrams(build_data.tokens(miss)) & grams


@pytest.mark.skipif(not (DATA / "manifest.json").exists(), reason="data not built")
def test_built_data_contract():
    m = json.loads((DATA / "manifest.json").read_text())
    assert m["source"]["revision"] == build_data.SOURCE_REVISION
    tr, dv = pd.read_parquet(DATA / "train.parquet"), pd.read_parquet(DATA / "dev.parquet")
    assert len(tr) == 833 and len(dv) == 50
    assert m["counts"]["train"] == 833 and m["counts"]["dev"] == 50
    for df, split in ((tr, "train"), (dv, "dev")):
        assert set(df.columns) == {"data_source", "prompt", "ability", "reward_model", "extra_info", "agent_name"}
        assert (df.data_source == "rlcourse_ifeval").all() and (df.ability == "instruct").all()
        assert (df.agent_name == "single_turn_agent").all()
        for r in df.itertuples():
            assert len(r.prompt) == 1 and r.prompt[0]["role"] == "user"
            assert r.reward_model["style"] == "rule"
            assert r.extra_info["split"] == split and r.extra_info["task"] == "instruct"
            assert r.extra_info["index"] == r.extra_info["source_id"]
        ids = (DATA / f"{split}_ids.txt").read_text().split()
        assert ids == [e["source_id"] for e in df.extra_info]
        assert build_data.sha256_file(DATA / f"{split}.parquet") == m["files_sha256"][f"{split}.parquet"]
    tid = {e["source_id"] for e in tr.extra_info}
    did = {e["source_id"] for e in dv.extra_info}
    assert len(tid) == 833 and len(did) == 50 and not tid & did


@pytest.mark.skipif(not (DATA / "manifest.json").exists(), reason="data not built")
def test_no_test_prompt_overlap_in_built_data():
    tests = build_data.load_test_prompts()
    norm = {build_data.normalize(p) for ps in tests.values() for p in ps}
    grams = set()
    for ps in tests.values():
        for p in ps:
            grams |= build_data.ngrams(build_data.tokens(p))
    src = pd.read_parquet(build_data.source_paths()["train"])
    for split in ("train", "dev"):
        df = pd.read_parquet(DATA / f"{split}.parquet")
        for r in df.itertuples():
            content = r.prompt[0]["content"]
            row = int(r.extra_info["source_id"].split("_r")[1])
            gt = json.loads(src.ground_truth.iloc[row])
            assert r.extra_info["func_name"] not in build_data.DEFAULT_EXCLUDE_FUNCS
            base = build_data.base_instruction(content, src.constraint.iloc[row], gt)
            assert src.messages.iloc[row][0]["content"] == content
            assert build_data.normalize(content) not in norm
            assert not build_data.ngrams(build_data.tokens(base)) & grams
