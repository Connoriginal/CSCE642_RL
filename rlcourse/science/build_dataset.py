"""Build the verifiable science MCQ train/dev sets for the RLCourse mixed-task runs.

Source: nvidia/OpenScience, split OS-Q3-235B-4 (4-option science MCQs, cc-by-4.0).
Questions were written by Qwen3-235B-A22B; the reference letter is the DeepSeek-R1
majority-vote answer stored as the final \\boxed{} of the released consensus solution.
Labels are therefore model-generated, not human-verified (see manifest limitations).
Released solutions are used only to read the label; they never enter prompts.

Each row is normalized to the exact GPQA-Diamond prompt layout used by
scripts/build_science_prompts.py (stem, blank line, "A. ..." option lines, blank line,
boxed-letter instruction). Options are re-permuted with the same per-question seed
scheme as the GPQA-Diamond eval (sha256('42:'+stem)) because the source gold letters
are heavily skewed toward B/C; items whose options refer to other options are
excluded so the permutation never changes an option's meaning.

Every source row is either eligible or recorded in excluded.jsonl with a reason.
Decontamination against GPQA-Diamond: exact normalized question match, or any shared
13-token contiguous sequence (tokenizer of build_math_dataset_v3) between the
candidate stem/options/full item and the GPQA question/options/full item.

Run with the pinned verl source on PYTHONPATH (the boxed helpers come from verl):
  PYTHONPATH=<verl-76e837e0bfcb> python build_dataset.py --out <dir>
"""
import os
import argparse
from collections import Counter, defaultdict
import hashlib
import json
from pathlib import Path
import platform
import random
import re
import sys

import pyarrow as pa
import pyarrow.parquet as pq

HERE = Path(__file__).resolve()
LIB = HERE.parents[2] / 'lib'  # repo lib/: dataset helpers and agent_post_training
sys.path.insert(0, str(LIB))
from build_math_dataset_v3 import digest, filehash, grams, tokens  # noqa: E402
from build_science_prompts import MISSING_VISUAL  # noqa: E402
from agent_post_training.rewards.math_reward import last_boxed_only_string, remove_boxed  # noqa: E402

SOURCE_REPO = 'nvidia/OpenScience'
SOURCE_REVISION = '7bd0437e4756f761768fe7e5cebeaa75480a4fd6'
SOURCE_FILE = 'OS-Q3-235B-4.jsonl'
SOURCE_LFS_SHA256 = '9d3c0a6073325e9b1e9018a573c331419bbf5fac3a23621143491a277ded11e0'
DECLARED_OPTIONS = 4  # the "-4" split is declared four-choice on the dataset card
GPQA_EVAL = Path(os.environ.get("RLC_ROOT", "<unset $RLC_ROOT>"), 'datasets/science_prompts_20261113_v1/splits/science/eval.jsonl')
GPQA_EVAL_SHA256 = 'c6e154be04c7f41b836648da7b46f8d8a167b46b9c6803ce74ea277fa51fc9db'
GPQA_SOURCE = dict(repo='Idavidrein/gpqa', revision='83022cefff930aea54f654c0b282e74b9eeda5c6', file='gpqa_diamond.csv')
LETTERS = 'ABCDEFGHIJ'
INSTRUCTION = 'Return your final answer as a single option letter inside \\boxed{}.'
DATA_SOURCE = 'rlcourse_science_mcq'
SEED = 42
N_DEV = 50
N_TRAIN = 834

OPTION_MARKER = re.compile(r'(?m)^[ \t]*([A-Z]):[ \t]*')
# Options that point at other options or at the option list would change meaning
# under permutation ("Both A and B", "All of the above", "Option C", ...).
CROSS_REFERENCE = re.compile(
    r'\b(?:all|none|both|neither|any|each)\s+of\s+the\s+(?:above|following|preceding|previous|other|options|choices|answers|statements\s+above)\b'
    r'|\b(?:options?|choices?|answers?)\s*\(?[A-J]\)?(?![A-Za-z])'
    r'|(?<![A-Za-z0-9_\\])[A-D]\s*(?:,|and|or|&|\+)\s*[A-D](?![A-Za-z0-9_])'
    r'|\b(?:above|below)\s+(?:options?|choices?|answers?|statements?)\b'
    r'|^\s*(?:above|none|all)\s*$',
    re.I)
SINGLE_LETTER = re.compile(r'[A-J]')


def norm(text):
    return ' '.join(tokens(text))


def clean_stem(text):
    # Drop markdown hard-break trailing spaces; keep the stem content verbatim otherwise.
    return '\n'.join(line.rstrip() for line in text.strip().split('\n')).strip()


def parse_source_row(row):
    """Return (item, None) or (None, reason) for one raw OpenScience row."""
    inp, out = row.get('input'), row.get('output')
    if not isinstance(inp, str) or not inp.strip():
        return None, 'missing_input'
    if not isinstance(out, str) or not out.strip():
        return None, 'missing_output'
    markers = list(OPTION_MARKER.finditer(inp))
    seq = ''.join(m.group(1) for m in markers)
    if len(seq) < 2 or seq != LETTERS[:len(seq)]:
        return None, 'nonstandard_option_markers'
    if len(seq) != DECLARED_OPTIONS:
        return None, 'option_count_differs_from_declared_4'
    stem = clean_stem(inp[:markers[0].start()])
    if not stem:
        return None, 'empty_stem'
    options = []
    for i, m in enumerate(markers):
        end = markers[i + 1].start() if i + 1 < len(markers) else len(inp)
        options.append(inp[m.end():end].strip())
    if any(not o for o in options):
        return None, 'empty_option'
    if any('\n' in o for o in options):
        return None, 'multiline_option_or_trailing_text'
    if len({norm(o) for o in options}) != len(options):
        return None, 'duplicate_options'
    if MISSING_VISUAL.search(stem) or any(MISSING_VISUAL.search(o) for o in options):
        return None, 'external_visual_reference'
    if any(CROSS_REFERENCE.search(o) for o in options):
        return None, 'option_cross_reference'
    if '</think>' not in out:
        return None, 'source_solution_missing_think_close'
    tail = out.rsplit('</think>', 1)[1]
    boxed = last_boxed_only_string(tail)
    if boxed is None:
        return None, 'source_solution_missing_boxed'
    try:
        gold = remove_boxed(boxed).strip()
    except AssertionError:
        return None, 'source_solution_unparsable_boxed'
    if not SINGLE_LETTER.fullmatch(gold) or gold not in LETTERS[:len(options)]:
        return None, 'source_gold_not_single_valid_letter'
    others = {b.strip() for b in re.findall(r'\\boxed\{([^{}]*)\}', tail)}
    if others - {gold}:
        return None, 'source_solution_conflicting_boxed'
    return dict(stem=stem, options=options, source_gold=gold), None


def permute(item):
    """Same fixed per-question permutation scheme as the GPQA-Diamond eval builder."""
    seed = int(digest('42:' + item['stem'])[:16], 16)
    pairs = [(o, LETTERS[i] == item['source_gold']) for i, o in enumerate(item['options'])]
    random.Random(seed).shuffle(pairs)
    options = [o for o, _ in pairs]
    gold = LETTERS[next(i for i, (_, g) in enumerate(pairs) if g)]
    return options, gold, seed


def render_prompt(stem, options):
    return stem + '\n\n' + '\n'.join(LETTERS[i] + '. ' + o for i, o in enumerate(options)) + '\n\n' + INSTRUCTION


def parse_gpqa_eval(path):
    """Recover question and options from the frozen GPQA-Diamond eval rows (verified by re-rendering)."""
    rows = [json.loads(line) for line in path.open() if line.strip()]
    assert len(rows) == 198
    parsed = []
    for r in rows:
        q = r['extra_info']['question']
        content = r['prompt'][0]['content']
        prefix, suffix = q + '\n\n', '\n\n' + INSTRUCTION
        assert content.startswith(prefix) and content.endswith(suffix), r['id']
        body = content[len(prefix):-len(suffix)]
        assert body.startswith('A. ')
        options, rest = [], body[3:]
        for letter in 'BCD':
            sep = '\n' + letter + '. '
            assert rest.count(sep) == 1, (r['id'], letter)
            head, rest = rest.split(sep)
            options.append(head)
        options.append(rest)
        assert render_prompt(q, options) == content, r['id']
        parsed.append(dict(id=r['id'], question=q, options=options))
    return parsed


class GpqaIndex:
    def __init__(self, items):
        self.exact = defaultdict(set)
        self.grams = defaultdict(set)
        for e in items:
            self.exact[norm(e['question'])].add(e['id'])
            for text in [e['question'], *e['options'], e['question'] + '\n' + '\n'.join(e['options'])]:
                for g in grams(text):
                    self.grams[g].add(e['id'])

    def match(self, stem, options):
        kinds, ids = [], set()
        hit = self.exact.get(norm(stem))
        if hit:
            kinds.append('exact_question'); ids |= hit
        for kind, texts in [('13gram_stem', [stem]), ('13gram_option', options),
                            ('13gram_full_item', [stem + '\n' + '\n'.join(options)])]:
            found = set()
            for t in texts:
                for g in grams(t):
                    found |= self.grams.get(g, set())
            if found:
                kinds.append(kind); ids |= found
        return kinds, sorted(ids)


def stable_id(stem, options):
    return 'osq3_4:' + digest(norm(stem) + '\x1f' + '\x1f'.join(norm(o) for o in options))[:16]


def write_json(path, value):
    with path.open('x') as f:
        json.dump(value, f, indent=2, ensure_ascii=False)


def token_lengths(rows, tokenizer_dir):
    try:
        from transformers import AutoTokenizer
        tok = AutoTokenizer.from_pretrained(tokenizer_dir)
    except Exception as exc:  # recorded, not hidden
        return dict(status='unavailable', error=repr(exc))
    # Render to text first: with transformers 5, tokenize=True returns a BatchEncoding
    # whose len() counts keys, not tokens (the bug that invalidated the first audit).
    lens = sorted(len(tok(tok.apply_chat_template(r['prompt'], tokenize=False, add_generation_prompt=True,
                                                  enable_thinking=False), add_special_tokens=False)['input_ids'])
                  for r in rows)
    pick = lambda p: lens[min(len(lens) - 1, int(p * (len(lens) - 1)))]
    return dict(status='ok', tokenizer=str(tokenizer_dir), chat_template_enable_thinking=False,
                min=lens[0], p50=pick(0.5), p95=pick(0.95), max=lens[-1])


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--source-file', required=True, type=Path)
    ap.add_argument('--gpqa-eval', default=GPQA_EVAL, type=Path)
    ap.add_argument('--out', required=True, type=Path)
    ap.add_argument('--tokenizer-dir', type=Path, default=None,
                    help='Local Qwen3-1.7B snapshot used only to report prompt token lengths.')
    args = ap.parse_args()

    source_sha = filehash(args.source_file)
    assert source_sha == SOURCE_LFS_SHA256, 'Source file does not match the pinned LFS sha256'
    gpqa_sha = filehash(args.gpqa_eval)
    assert gpqa_sha == GPQA_EVAL_SHA256, 'GPQA-Diamond eval file changed'
    args.out.mkdir(parents=True, exist_ok=False)

    index = GpqaIndex(parse_gpqa_eval(args.gpqa_eval))
    counts = Counter()
    decontam = Counter()
    excluded = []
    candidates = []
    with args.source_file.open() as f:
        for line_no, line in enumerate(f):
            counts['input_rows'] += 1
            source_id = SOURCE_FILE + ':L' + str(line_no)
            try:
                row = json.loads(line)
            except json.JSONDecodeError:
                excluded.append(dict(source_id=source_id, reason='invalid_json'))
                continue
            item, reason = parse_source_row(row)
            if reason:
                excluded.append(dict(source_id=source_id, reason=reason))
                continue
            kinds, ids = index.match(item['stem'], item['options'])
            if kinds:
                for k in kinds:
                    decontam[k] += 1
                excluded.append(dict(source_id=source_id, reason='gpqa_diamond_overlap', kinds=kinds, gpqa_ids=ids))
                continue
            item['source_id'] = source_id
            item['id'] = stable_id(item['stem'], item['options'])
            candidates.append(item)

    # Dedupe by normalized stem so no question text can appear twice (or across dev/train).
    by_stem = defaultdict(list)
    for item in candidates:
        by_stem[norm(item['stem'])].append(item)
    eligible = {}
    for group in by_stem.values():
        group.sort(key=lambda x: int(x['source_id'].rsplit(':L', 1)[1]))
        keep = group[0]
        signature = lambda x: (frozenset(norm(o) for o in x['options']), norm(x['options'][LETTERS.index(x['source_gold'])]))
        if len({signature(x) for x in group}) > 1:
            for x in group:
                excluded.append(dict(source_id=x['source_id'], reason='duplicate_stem_conflicting_options_or_label',
                                     group=[y['source_id'] for y in group]))
            continue
        for x in group[1:]:
            excluded.append(dict(source_id=x['source_id'], reason='duplicate_stem', kept=keep['source_id']))
        assert keep['id'] not in eligible, 'stable id collision'
        eligible[keep['id']] = keep

    reasons = Counter(e['reason'] for e in excluded)
    assert counts['input_rows'] == len(eligible) + len(excluded), 'row accounting mismatch'

    ids = sorted(eligible)
    random.Random(SEED).shuffle(ids)
    assert len(ids) >= N_DEV + N_TRAIN, 'insufficient eligible items'
    splits = dict(dev=ids[:N_DEV], train=ids[N_DEV:N_DEV + N_TRAIN])

    split_rows, split_stats = {}, {}
    for split, chosen in splits.items():
        rows = []
        for k in chosen:
            it = eligible[k]
            options, gold, seed = permute(it)
            rows.append(dict(
                data_source=DATA_SOURCE,
                prompt=[dict(role='user', content=render_prompt(it['stem'], options))],
                ability='science',
                reward_model=dict(style='rule', ground_truth=gold),
                extra_info=dict(index=k, split=split, task='science', source_id=it['source_id'],
                                num_options=len(options), source_gold_letter=it['source_gold'],
                                permutation_seed=str(seed)),
                agent_name='single_turn_agent'))
        split_rows[split] = rows
        pq.write_table(pa.Table.from_pylist(rows), args.out / (split + '.parquet'))
        write_json(args.out / (split + '_ids.json'), chosen)
        split_stats[split] = dict(
            count=len(rows),
            gold_letter_distribution=dict(sorted(Counter(r['reward_model']['ground_truth'] for r in rows).items())),
            source_gold_letter_distribution=dict(sorted(Counter(r['extra_info']['source_gold_letter'] for r in rows).items())),
            option_count_distribution=dict(Counter(r['extra_info']['num_options'] for r in rows)),
            prompt_chars_max=max(len(r['prompt'][0]['content']) for r in rows))
    assert not set(splits['dev']) & set(splits['train'])

    with (args.out / 'excluded.jsonl').open('x') as f:
        for e in excluded:
            f.write(json.dumps(e, ensure_ascii=False) + '\n')
    write_json(args.out / 'eligible_ids.json', sorted(eligible))

    import datasets as hf_datasets
    import pyarrow
    manifest = dict(
        task='science', data_source=DATA_SOURCE, status='ready',
        source=dict(repo=SOURCE_REPO, revision=SOURCE_REVISION, file=SOURCE_FILE, sha256=source_sha,
                    license='cc-by-4.0 (dataset card; card notes Qwen license terms for models distributed after training on its Qwen-generated data)',
                    question_generator='Qwen/Qwen3-235B-A22B (synthetic)',
                    label_method='DeepSeek-R1 majority vote (model-generated; not human-verified); label read from last \\boxed{} after </think> in the released consensus solution',
                    gpqa_relation='Card: decontaminated against MMLU, MMLU-Pro and GPQA test sets (lm-sys LLM decontaminator). NeMo-Skills recipe generates questions from topic/subtopic/difficulty with hand-written few-shot format examples; no GPQA seeds documented.'),
        test_set=dict(name='GPQA-Diamond', path=str(args.gpqa_eval), sha256=gpqa_sha, source=GPQA_SOURCE, count=198, unchanged=True),
        prompt_format=dict(layout='stem + "\\n\\n" + "\\n".join("<L>. <option>") + "\\n\\n" + instruction (identical to GPQA-Diamond eval rows)',
                           instruction=INSTRUCTION, letters='A..D (num_options=4 for every row)'),
        option_permutation='Options re-permuted per question with random.Random(int(sha256("42:"+stem)[:16],16)), the GPQA-Diamond eval scheme; source gold letters are skewed (see source_gold_letter_distribution).',
        filters=['valid JSON', 'non-empty input/output', 'option markers exactly "A:".."D:" at line starts (split declared 4-choice)',
                 'non-empty stem and options', 'single-line options (excludes trailing notes)', 'normalized-distinct options',
                 'no figure/diagram/table reference (MISSING_VISUAL from build_science_prompts.py)',
                 'no option cross-references (needed for valid permutation)',
                 'source solution has </think> and a last \\boxed{} that is one letter within A..D, no conflicting boxed letters',
                 'GPQA-Diamond decontamination', 'dedupe by normalized stem (identical content keeps lowest source line; conflicting content excludes the whole group)'],
        counts=dict(input_rows=counts['input_rows'], eligible=len(eligible), excluded=len(excluded),
                    exclusion_reasons=dict(reasons.most_common())),
        decontamination=dict(method='normalized token sequence (build_math_dataset_v3.tokens); exclude on exact normalized GPQA question match or any shared 13-token contiguous sequence among {stem, each option, full item} vs {question, each option, full item}',
                             excluded_rows=reasons.get('gpqa_diamond_overlap', 0), by_kind=dict(decontam)),
        eligible_source_gold_letter_distribution=dict(sorted(Counter(x['source_gold'] for x in eligible.values()).items())),
        selection=dict(seed=SEED, procedure='sorted(eligible stable ids) -> random.Random(42).shuffle -> first 50 dev, next 834 train',
                       stable_id='osq3_4:' + 'sha256(normalized stem + options in source order)[:16]'),
        domain=dict(available=False, note='Source rows carry no topic/domain field; not inferred.'),
        splits=split_stats,
        prompt_token_lengths={s: token_lengths(r, args.tokenizer_dir) for s, r in split_rows.items()} if args.tokenizer_dir else None,
        limitations=[
            'Gold letters are model-generated (DeepSeek-R1 majority vote), not human-verified; some labels may be wrong.',
            'Questions are synthetic (Qwen3-235B-A22B); difficulty and style differ from expert-written GPQA.',
            'Lexical decontamination (exact + 13-gram) does not rule out semantic overlap; the source card reports its own LLM-based GPQA decontamination.',
            'No domain metadata, so discipline balance is unknown and not stratified.',
            'Unused eligible items are listed in eligible_ids.json but not exported as a split.'],
        versions=dict(python=platform.python_version(), datasets=hf_datasets.__version__, pyarrow=pyarrow.__version__),
        script_sha256=filehash(__file__),
        helper_sha256={p.name: filehash(p) for p in [LIB / 'build_math_dataset_v3.py', LIB / 'build_science_prompts.py',
                                                     LIB / 'agent_post_training/rewards/math_reward.py']})
    manifest['output_hashes'] = {p.name: filehash(p) for p in sorted(args.out.iterdir())}
    write_json(args.out / 'manifest.json', manifest)
    print(json.dumps(dict(counts=manifest['counts'], decontamination=manifest['decontamination'],
                          splits=split_stats, tokens=manifest['prompt_token_lengths']), indent=2))


if __name__ == '__main__':
    main()
