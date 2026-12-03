import json

import pytest

import eval_ifbench
import eval_ifeval
import if_eval_common as common
from conftest import EXTERNAL


@pytest.fixture(scope="module")
def ifeval_items():
    items = eval_ifeval.load_items()
    assert len(items) == 541 and sum(len(i["instruction_id_list"]) for i in items) == 834
    return items


@pytest.fixture(scope="module")
def ifbench_items():
    items = eval_ifbench.load_items()
    assert len(items) == 300
    return items


def by_key(items, key):
    return [i for i in items if i["key"] == key]


def test_ifeval_hand_made_strict_vs_loose(ifeval_items):
    # key 1000: no commas + >=3 highlighted sections + >=300 words.
    it = by_key(ifeval_items, 1000)
    assert it[0]["instruction_id_list"] == ["punctuation:no_comma", "detectable_format:number_highlighted_sections",
                                            "length_constraints:number_words"]
    body = "*Part one* *Part two* *Part three* " + " ".join(["word"] * 300)
    good = eval_ifeval.score_items(it, {it[0]["id"]: body})
    assert good["strict"][0].follow_instruction_list == [True, True, True]
    # A chatty first line with a comma breaks strict; loose drops the first line and passes.
    chatty = "Sure, here it is.\n" + body
    out = eval_ifeval.score_items(it, {it[0]["id"]: chatty})
    assert out["strict"][0].follow_instruction_list == [False, True, True]
    assert out["loose"][0].follow_instruction_list == [True, True, True]
    short = "*a* *b* *c* too short"
    out = eval_ifeval.score_items(it, {it[0]["id"]: short})
    assert out["strict"][0].follow_instruction_list == [True, True, False]


def test_ifeval_missing_and_empty_stay_in_denominator(ifeval_items):
    out = eval_ifeval.score_items(ifeval_items, {ifeval_items[0]["id"]: ""})
    for mode in ("strict", "loose"):
        rep = common.report(out[mode])
        assert rep["prompt_total"] == 541 and rep["instruction_total"] == 834
        assert rep["prompt_correct"] == 0 and rep["instruction_correct"] == 0


def test_ifbench_hand_made(ifbench_items):
    it = by_key(ifbench_items, "0")
    assert it[0]["instruction_id_list"] == ["count:keywords_multiple"]
    good = ("kaleidoscope nebula nebula whisper whisper whisper " + "labyrinth " * 5 + "paradox " * 7).strip()
    out = eval_ifbench.score_items(it, {it[0]["id"]: good})
    assert out["strict"][0].follow_all_instructions and out["loose"][0].follow_all_instructions
    bad = good.replace("kaleidoscope ", "")
    out = eval_ifbench.score_items(it, {it[0]["id"]: bad})
    assert not out["strict"][0].follow_all_instructions and not out["loose"][0].follow_all_instructions


def test_ifbench_missing_null_empty(ifbench_items):
    out = eval_ifbench.score_items(ifbench_items, {ifbench_items[0]["id"]: None, ifbench_items[1]["id"]: ""})
    for mode in ("strict", "loose"):
        rep = common.report(out[mode])
        assert rep["prompt_total"] == 300 and rep["prompt_correct"] == 0


def test_ifbench_items_match_official_bundled_data(ifbench_items):
    import ifbench

    official = [json.loads(l) for l in open(ifbench.data_path(), encoding="utf-8")]
    assert [(o["key"], o["prompt"], o["instruction_id_list"], o["kwargs"]) for o in official] == \
        [(i["key"], i["prompt"], i["instruction_id_list"], i["kwargs"]) for i in ifbench_items]


def test_scoring_is_deterministic(ifeval_items):
    it = by_key(ifeval_items, 1122)  # letter "#" -> official code draws a random letter
    resp = {it[0]["id"]: "lowercase text with some letters"}
    a = eval_ifeval.score_items(it, resp)["strict"][0].follow_instruction_list
    for _ in range(5):
        assert eval_ifeval.score_items(it, resp)["strict"][0].follow_instruction_list == a


def test_read_generations_rejects_bad_ids(tmp_path):
    p = tmp_path / "g.jsonl"
    p.write_text(json.dumps({"id": "x", "sample_index": 0, "status": "ok", "response": "a"}) + "\n")
    with pytest.raises(ValueError):
        common.read_generations(p, {"y"})
    p.write_text((json.dumps({"id": "y", "sample_index": 0, "status": "ok", "response": "a"}) + "\n") * 2)
    with pytest.raises(ValueError):
        common.read_generations(p, {"y"})


@pytest.mark.parametrize("mod", [eval_ifeval, eval_ifbench])
def test_score_cli_gen_vllm_contract(tmp_path, mod):
    """gen_vllm.py rows: status != ok and missing rows fail; truncated rows reported both ways."""
    import argparse

    items = mod.load_items()
    it0 = items[0]
    # pick a response that passes item 0 under official strict scoring
    good = {eval_ifeval: "*Part one* *Part two* *Part three* " + " ".join(["word"] * 300),
            eval_ifbench: "kaleidoscope nebula nebula whisper whisper whisper " + "labyrinth " * 5 + "paradox " * 7}[mod]
    assert mod.score_items([it0], {it0["id"]: good})["strict"][0].follow_all_instructions
    rows = [
        {"id": it0["id"], "sample_index": 0, "status": "ok", "response": good, "truncated": True, "finish_reason": "length"},
        {"id": items[1]["id"], "sample_index": 0, "status": "input_too_long", "prompt_tokens": 9999},
        {"id": it0["id"], "sample_index": 1, "status": "ok", "response": good, "truncated": False, "finish_reason": "stop"},
    ]
    g = tmp_path / "generations.jsonl"
    g.write_text("".join(json.dumps(r) + "\n" for r in rows))
    args = argparse.Namespace(generations=str(g), out=str(tmp_path / "out"), strip_think=False)
    s = common.score_cli(args, items, mod.score_items, mod.BENCHMARK, {})
    n = len(items)
    assert s["n_samples"] == 2 and s["n_prompts"] == n
    p0 = s["per_sample"][0]
    assert p0["prompt_level_strict_acc"] == 1 / n  # truncated text scored as given
    assert p0["truncated_as_fail"]["prompt_level_strict_acc"] == 0.0
    assert p0["response_stats"] == {"truncated": 1, "status_input_too_long": 1, "missing": n - 2}
    assert s["per_sample"][1]["prompt_level_strict_acc"] == 1 / n
    assert (tmp_path / "out/results_strict_s1.jsonl").exists()


def test_prompts_file_contract(tmp_path):
    items = eval_ifeval.load_items()[:2]
    common.write_prompts(tmp_path / "p.jsonl", items, "ifeval", {"source_revision": "r"})
    rows = [json.loads(l) for l in open(tmp_path / "p.jsonl")]
    assert set(rows[0]) == {"id", "prompt", "ground_truth", "extra_info"}
    assert rows[0]["ground_truth"] == "" and rows[0]["prompt"][0]["role"] == "user"
    assert rows[0]["extra_info"]["instruction_id_list"] == items[0]["instruction_id_list"]


GPT4 = EXTERNAL / "gr_src/instruction_following_eval/data/input_response_data_gpt4_20231107_145030.jsonl"


@pytest.mark.skipif(not GPT4.exists(), reason="google-research clone absent")
def test_ifeval_matches_official_reference_numbers(ifeval_items):
    """GPT-4 reference responses shipped with the official repo. Official evaluation_main on the HF
    prompts gave strict prompt 0.768946 / inst 0.835731 (2026-11-28 run). Loose differs from that
    run only on key 1129 (random letter fallback, unseeded upstream)."""
    p2id = {i["prompt"]: i["id"] for i in ifeval_items}
    resp = {p2id[json.loads(l)["prompt"]]: json.loads(l)["response"] for l in open(GPT4, encoding="utf-8")}
    out = eval_ifeval.score_items(ifeval_items, resp)
    s = common.report(out["strict"])
    assert s["prompt_correct"] == 416 and s["instruction_correct"] == 697
    assert abs(s["prompt_level"] - 0.7689463955637708) < 1e-12


SAMPLE = EXTERNAL / "ifbench_src/data/sample_output.jsonl"


@pytest.mark.skipif(not SAMPLE.exists(), reason="IFBench clone absent")
def test_ifbench_matches_official_reference_numbers(ifbench_items):
    """Official run_eval on sample_output.jsonl (2026-11-28): strict 0.273333/0.290698,
    loose 0.306667/0.334302 (prompt/instruction). Item-level results matched 300/300."""
    p2id = {i["prompt"].strip(): i["id"] for i in ifbench_items}
    resp = {p2id[json.loads(l)["prompt"].strip()]: json.loads(l)["response"] for l in open(SAMPLE, encoding="utf-8")}
    out = eval_ifbench.score_items(ifbench_items, resp)
    s, l = common.report(out["strict"]), common.report(out["loose"])
    assert abs(s["prompt_level"] - 0.2733333333333333) < 1e-12
    assert abs(s["instruction_level"] - 0.29069767441860467) < 1e-12
    assert abs(l["prompt_level"] - 0.30666666666666664) < 1e-12
    assert abs(l["instruction_level"] - 0.33430232558139533) < 1e-12
