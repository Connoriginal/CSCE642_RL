"""Freeze shared DAPO train/dev splits; CPU-only, no model-based selection."""
import argparse
from difflib import SequenceMatcher
from collections import Counter, defaultdict
import hashlib
import json
from pathlib import Path
import platform
import random
import re
import time
import pyarrow as pa
import pyarrow.parquet as pq

PREFIX = 'Solve the following math problem step by step. The last line of your response should be of the form Answer: $Answer (without quotes) where $Answer is the answer to the problem.\n\n'
SUFFIX = '\n\nRemember to put your answer on its own line after "Answer:".'

def digest(s):
    return hashlib.sha256(s.encode()).hexdigest()

def filehash(path):
    h = hashlib.sha256()
    with open(path, 'rb') as f:
        for block in iter(lambda: f.read(1024 * 1024), b''):
            h.update(block)
    return h.hexdigest()

def tokens(s):
    return re.findall(r'\w+|[^\w\s]', s.casefold())

def grams(s):
    t = tokens(s)
    return {tuple(t[i:i+13]) for i in range(max(0, len(t)-12))}

def write_json(path, value):
    with path.open('x') as f:
        json.dump(value, f, indent=2, ensure_ascii=False)

def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--assets', required=True)
    ap.add_argument('--aime', required=True)
    ap.add_argument('--out', required=True)
    args = ap.parse_args()
    out = Path(args.out)
    out.mkdir(parents=True, exist_ok=False)
    start = time.monotonic()
    assets = json.loads(Path(args.assets).read_text())
    paths = {a['id']: Path(a['snapshot']) for a in assets}
    source = paths['BytedTsinghua-SIA/DAPO-Math-17k'] / 'data/dapo-math-17k.parquet'
    math = paths['HuggingFaceH4/MATH-500'] / 'test.jsonl'
    tests = [('math500', str(i), x['problem']) for i, x in enumerate(map(json.loads, math.read_text().splitlines()))]
    aime = pq.read_table(args.aime).to_pylist()
    assert len(aime) == 30 and all(x['year'] == '2024' for x in aime)
    tests += [('aime2024', str(x['id']), x['problem']) for x in aime]
    assert len(tests) == 530
    eval_grams = defaultdict(set)
    eval_exact = defaultdict(set)
    for name, idx, problem in tests:
        eid = name + ':' + idx
        eval_exact[' '.join(tokens(problem))].add(eid)
        for gram in grams(problem):
            eval_grams[gram].add(eid)
    groups = {}
    raw = 0
    for batch in pq.ParquetFile(source).iter_batches(batch_size=4096, columns=['prompt', 'reward_model']):
        for row in batch.to_pylist():
            pos = raw
            raw += 1
            prompt = row['prompt']
            assert len(prompt) == 1 and prompt[0]['role'] == 'user'
            text = prompt[0]['content']
            answer = row['reward_model']['ground_truth'].strip()
            assert text and answer
            key = digest(' '.join(text.split()))
            g = groups.setdefault(key, dict(text=text, first_row=pos, rows=0, variants=set(), answers=set()))
            g['rows'] += 1
            g['variants'].add(digest(text))
            g['answers'].add(answer)
    excluded = []
    pool = {}
    for key, g in sorted(groups.items()):
        reasons = []
        if len(g['answers']) > 1:
            reasons.append('conflicting_answers')
        if len(g['variants']) > 1:
            reasons.append('whitespace_variants_conservatively_excluded')
        text = g['text']
        if not (text.startswith(PREFIX) and text.endswith(SUFFIX)):
            reasons.append('unknown_prompt_wrapper')
            problem = text
        else:
            problem = text[len(PREFIX):-len(SUFFIX)]
        overlap = set(eval_exact.get(' '.join(tokens(problem)), ()))
        for gram in grams(problem):
            overlap.update(eval_grams.get(gram, ()))
        if overlap:
            reasons.append('evaluation_lexical_overlap')
        if reasons:
            excluded.append(dict(id=key, reasons=reasons, eval_matches=sorted(overlap), answers=sorted(g['answers']), first_raw_row=g['first_row'], raw_rows=g['rows'], variants=sorted(g['variants'])))
        else:
            g['problem'] = problem
            pool[key] = g
    # Group highly similar problems before splitting, using Jaccard >=0.9 and
    # case-sensitive character similarity >=0.95. This is not semantic proof.
    parent = {k:k for k in pool}
    def root(k):
        while parent[k] != k:
            parent[k] = parent[parent[k]]
            k = parent[k]
        return k
    def union(a,b):
        a,b = root(a),root(b)
        if a != b:
            parent[max(a,b)] = min(a,b)
    index = defaultdict(list)
    exact = {}
    sizes = {}
    for k,g in pool.items():
        ts = ' '.join(g['problem'].split())
        if ts in exact:
            union(k, exact[ts])
        exact[ts] = k
        gs = grams(g['problem'])
        sizes[k] = len(gs)
        hits = Counter(other for gram in gs for other in index[gram])
        for other, n in hits.items():
            if n / (len(gs) + sizes[other] - n) >= 0.9:
                if SequenceMatcher(None, pool[other]['problem'], g['problem'], autojunk=False).ratio() >= 0.95:
                    union(k,other)
        for gram in gs:
            index[gram].append(k)
    components = defaultdict(list)
    for k in pool:
        components[root(k)].append(k)
    conflict_components = {k:v for k,v in components.items() if len({a for m in v for a in pool[m]['answers']}) > 1}
    write_json(out / 'conflicting_components.json', {k:dict(members=v, answers=sorted({a for m in v for a in pool[m]['answers']})) for k,v in conflict_components.items()})
    for component, members in conflict_components.items():
        for key in members:
            g = pool.pop(key)
            excluded.append(dict(id=key, reasons=['heuristic_component_answer_conflict'], eval_matches=[], answers=sorted(g['answers']), first_raw_row=g['first_row'], raw_rows=g['rows'], variants=sorted(g['variants']), component=component))
        del components[component]
    # One representative per connected component prevents near duplicates both
    # within and across splits. SHA ordering fixes representatives independently of labels.
    write_json(out / 'near_components.json', {k:dict(members=v, answers=sorted({a for m in v for a in pool[m]['answers']})) for k,v in components.items() if len(v)>1})
    representatives = sorted(min(v) for v in components.values())
    random.Random(42).shuffle(representatives)
    assert len(representatives) >= 5500
    selected = {'dev': representatives[:500], 'train': representatives[500:5500], 'unused': representatives[5500:]}
    for split, ids in selected.items():
        records = []
        for key in ids:
            g = pool[key]
            records.append(dict(data_source='rlcourse_dapo_math', prompt=[dict(role='user', content='Solve the following math problem step by step. Put your final answer inside \\boxed{}.\n\n'+g['problem'])], ability='math', reward_model=dict(style='rule', ground_truth=next(iter(g['answers']))), extra_info=dict(index=key, split=split, first_raw_row=g['first_row'], raw_rows=g['rows'], source_group=root(key))))
        pq.write_table(pa.Table.from_pylist(records), out / (split + '.parquet'))
        write_json(out / (split + '_ids.json'), ids)
    write_json(out / 'excluded.json', excluded)
    write_json(out / 'groups.json', {k:dict(first_raw_row=g['first_row'],raw_rows=g['rows'],variants=sorted(g['variants']),answers=sorted(g['answers']),component=root(k) if k in pool else None) for k,g in groups.items()})
    counts = Counter(reason for e in excluded for reason in e['reasons'])
    report = dict(raw_rows=raw, unique_whitespace_groups=len(groups), excluded_groups=len(excluded), exclusion_reason_counts=dict(counts), eligible_after_all_exclusions=len(pool), excluded_conflicting_components=len(conflict_components), near_duplicate_components=len(components), removed_heuristic_group_variants=len(pool)-len(components), train=5000, dev=500, unused=len(selected['unused']), eval_counts={'MATH-500':500,'AIME2024':30}, seed=42, sampling='Uniform without replacement over one SHA-ordered representative per near-duplicate component; dev first, train second.', prompt_format='Original problem text preserved; known DAPO Answer wrapper replaced with boxed final-answer instruction for every method.', overlap_rule='Case-folded word/punctuation tokens: exact match or any contiguous 13-token match with either evaluation set excludes the entire whitespace group. Exclude entire heuristic groups with differing stripped labels. Heuristic groups: >=90% Jaccard of 13-token shingles AND >=95% case-sensitive character SequenceMatcher ratio, or identical whitespace-collapsed case-sensitive text; transitive components, one representative each.', limitations=['Lexical filtering may overexclude and cannot prove absence of semantic contamination or common unknown source ancestry.', 'No difficulty labels inferred from prompt length; no model performance or evaluation labels used for selection.', 'AIME upstream split is named train; its 2024 rows are used ONLY as final evaluation in this project.', 'SFT solutions are not provided; these are RL/OPD prompts and verifier labels.'], sources=[dict(id=a['id'],sha=a['sha']) for a in assets if a['kind']=='dataset']+[dict(id='HuggingFaceH4/aime_2024',sha='2fe88a2f1091d5048c0f36abc874fb997b3dd99a')], input_hashes={str(p):filehash(p) for p in [source,math,Path(args.aime)]}, script_sha256=filehash(__file__), python=platform.python_version(), pyarrow=pa.__version__, elapsed_seconds=time.monotonic()-start)
    report['output_hashes'] = {p.name:filehash(p) for p in sorted(out.iterdir())}
    write_json(out / 'manifest.json', report)
    print(json.dumps(report, indent=2), flush=True)

if __name__ == '__main__':
    main()
