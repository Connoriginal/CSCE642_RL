"""Tests for the science MCQ builder: parsing, permutation, prompt format and built artifacts.

Artifact checks run only when the built output directory exists.
"""
import os
import json
from pathlib import Path
import sys

import pytest

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
import build_dataset as b  # noqa: E402
import reward  # noqa: E402

OUT = Path(os.environ.get("RLC_EXP", "<unset $RLC_EXP>"), 'science')


def row(inp, gold='B'):
    return dict(input=inp, output='<think>reasoning \\boxed{X}</think>\nFinal \\boxed{' + gold + '}')


BASE = 'Which particle is a lepton?  \nA: proton\nB: electron\nC: neutron\nD: pion'


def test_parse_valid_row():
    item, reason = b.parse_source_row(row(BASE))
    assert reason is None
    assert item == dict(stem='Which particle is a lepton?', options=['proton', 'electron', 'neutron', 'pion'], source_gold='B')


@pytest.mark.parametrize('inp,reason', [
    ('Q?\nA: a\nB: b\nC: c', 'option_count_differs_from_declared_4'),
    ('Q?\nA: a\nB: b\nC: c\nD: d\nE: e', 'option_count_differs_from_declared_4'),
    ('Q?\nA: a\nC: b\nB: c\nD: d', 'nonstandard_option_markers'),
    ('Q?\nA: a\nB: b\nC: c\nD: d\n\n(Note: extra)', 'multiline_option_or_trailing_text'),
    ('Q?\nA: a\nB: a\nC: c\nD: d', 'duplicate_options'),
    ('As shown in the figure, which?\nA: a\nB: b\nC: c\nD: d', 'external_visual_reference'),
    ('Q?\nA: a\nB: b\nC: c\nD: Both A and B', 'option_cross_reference'),
    ('Q?\nA: a\nB: b\nC: c\nD: None of the above', 'option_cross_reference'),
    ('A: a\nB: b\nC: c\nD: d', 'empty_stem'),
])
def test_parse_rejections(inp, reason):
    assert b.parse_source_row(row(inp)) == (None, reason)


def test_roman_statement_options_are_allowed():
    inp = 'Which are true?\nI. x\nII. y\nA: I only\nB: II only\nC: I and II\nD: Neither statement'
    item, reason = b.parse_source_row(row(inp))
    assert reason is None and item['options'][2] == 'I and II'


def test_gold_label_rules():
    assert b.parse_source_row(dict(input=BASE, output='no think \\boxed{B}'))[1] == 'source_solution_missing_think_close'
    assert b.parse_source_row(dict(input=BASE, output='<think></think> B'))[1] == 'source_solution_missing_boxed'
    assert b.parse_source_row(dict(input=BASE, output='<think></think>\\boxed{E}'))[1] == 'source_gold_not_single_valid_letter'
    assert b.parse_source_row(dict(input=BASE, output='<think></think>\\boxed{A} or \\boxed{B}'))[1] == 'source_solution_conflicting_boxed'


def test_permutation_preserves_gold_option_and_is_deterministic():
    item, _ = b.parse_source_row(row(BASE))
    options, gold, seed = b.permute(item)
    assert sorted(options) == sorted(item['options'])
    assert options[b.LETTERS.index(gold)] == 'electron'
    assert b.permute(item) == (options, gold, seed)


def test_prompt_matches_gpqa_eval_layout():
    parsed = b.parse_gpqa_eval(b.GPQA_EVAL)
    assert len(parsed) == 198
    first = json.loads(b.GPQA_EVAL.open().readline())
    assert b.render_prompt(parsed[0]['question'], parsed[0]['options']) == first['prompt'][0]['content']


def test_decontam_index_flags_gpqa_items():
    parsed = b.parse_gpqa_eval(b.GPQA_EVAL)
    index = b.GpqaIndex(parsed)
    kinds, ids = index.match(parsed[5]['question'], ['x', 'y', 'z', 'w'])
    assert 'exact_question' in kinds and parsed[5]['id'] in ids
    assert index.match('What is the boiling point of water at sea level?', ['100 C', '0 C', '50 C', '373 C']) == ([], [])


@pytest.mark.skipif(not (OUT / 'manifest.json').exists(), reason='built artifacts not present')
def test_built_artifacts():
    import pyarrow.parquet as pq
    m = json.loads((OUT / 'manifest.json').read_text())
    for name, h in m['output_hashes'].items():
        assert b.filehash(OUT / name) == h
    rows = {s: pq.read_table(OUT / (s + '.parquet')).to_pylist() for s in ['train', 'dev']}
    assert len(rows['train']) == 834 and len(rows['dev']) == 50
    ids = {s: [r['extra_info']['index'] for r in rs] for s, rs in rows.items()}
    assert not set(ids['train']) & set(ids['dev'])
    assert ids['train'] == json.loads((OUT / 'train_ids.json').read_text())
    gpqa_questions = {b.norm(e['question']) for e in b.parse_gpqa_eval(b.GPQA_EVAL)}
    for split, rs in rows.items():
        for r in rs:
            assert r['data_source'] == 'rlcourse_science_mcq' and r['ability'] == 'science'
            assert r['agent_name'] == 'single_turn_agent' and r['reward_model']['style'] == 'rule'
            assert r['extra_info']['split'] == split and r['extra_info']['task'] == 'science'
            content = r['prompt'][0]['content']
            assert content.endswith('\n\n' + b.INSTRUCTION)
            gold = r['reward_model']['ground_truth']
            assert reward.score('\\boxed{' + gold + '}', gold, r['extra_info'])['score'] == 1.0
            stem = content.split('\n\nA. ')[0]
            assert b.norm(stem) not in gpqa_questions
    assert m['counts']['input_rows'] == m['counts']['eligible'] + m['counts']['excluded']
