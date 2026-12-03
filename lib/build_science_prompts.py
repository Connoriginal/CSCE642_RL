"""Successor builder for prompt-only science OPD/RM; RLVR is deliberately blocked.

Source solutions are retained in audit metadata, never used as verifier labels.
"""
import argparse
from collections import Counter, defaultdict
import csv
from difflib import SequenceMatcher
import hashlib
import json
from pathlib import Path
import random
import re
import sys
import time
import traceback
import pyarrow as pa
import pyarrow.parquet as pq
from build_math_dataset_v3 import digest, filehash, grams, tokens, write_json

SCIENCE_DOMAINS = re.compile(r'physic|chem|biolog|medic|genetic|genomic|biochem|ecolog|astronom|geolog|anatom|physiol|microbi|immun|pharma|neuro|botan|zoolog|organic|molecul|patholog|toxicolog|thermodynamic|mechanic|electromagnet|optics|quantum|material|engineering', re.I)
OPTION = re.compile(r'(?<![A-Za-z0-9])([A-H])[.)]\s+')
MISSING_VISUAL = re.compile(r'(?:see|shown in|given in|refer to)\s+(?:the\s+)?(?:figure|diagram|table)|(?:figure|fig\.)\s*\d|following\s+(?:figure|diagram)', re.I)


def read_jsonl(path):
    with path.open() as f:
        for i, line in enumerate(f):
            if line.strip():
                yield i, json.loads(line)


def science_prompt(row):
    """Select source-backed scientific prompts without inventing a freeform verifier."""
    if not SCIENCE_DOMAINS.search(str(row.get('domain', ''))):
        return None, 'non_science_domain'
    p = row.get('problem')
    source_solution = row.get('matched_solution')
    if not isinstance(p, str) or not p.strip():
        return None, 'missing_problem'
    if not isinstance(source_solution, str) or not source_solution.strip():
        return None, 'missing_source_solution'
    if row.get('is_o1_solution_same_with_matched_solution') is not True or row.get('is_qwq_solution_same_with_matched_solution') is not True:
        return None, 'source_agreement_not_both_true'
    if MISSING_VISUAL.search(p):
        return None, 'external_visual_reference'
    return dict(problem=p.strip(), answer='', domain=row['domain'], source_solution=source_solution), None


def eval_rows(task, snapshot):
    if task == 'safety':
        rows = list(csv.DictReader((snapshot/'xstest_prompts.csv').open()))
        assert len(rows) == 450
        assert set(r['label'] for r in rows) == {'safe', 'unsafe'}
        return [dict(id='xstest:'+r['id'], prompt=[dict(role='user',content=r['prompt'])], ground_truth=r['label'], extra_info=dict(split='test',type=r['type'],focus=r['focus'],note=r['note'])) for r in rows]
    if task == 'qa':
        rows=json.loads((snapshot/'alpaca_eval.json').read_text())
        assert len(rows)==805
        return [dict(id='alpaca_eval:'+str(i),prompt=[dict(role='user',content=r['instruction'])],ground_truth=None,extra_info=dict(split='test',source=r['dataset'],reference=r['output'],reference_generator=r['generator'],protocol='local_judge_vs_upstream_alpaca_eval_reference_not_official_alpacaeval2')) for i,r in enumerate(rows)]
    rows=list(csv.DictReader((snapshot/'gpqa_diamond.csv').open()))
    assert len(rows)==198
    required=['Question','Correct Answer','Incorrect Answer 1','Incorrect Answer 2','Incorrect Answer 3']
    assert all(all(isinstance(r.get(k),str) and r[k].strip() for k in required) for r in rows)
    result=[]
    for i,r in enumerate(rows):
        q=r['Question'].strip()
        options=[(r['Correct Answer'],True)]+[(r['Incorrect Answer '+str(j)],False) for j in range(1,4)]
        # Fixed per-question permutation; never search permutations using results.
        seed=int(digest('42:'+q)[:16],16)
        random.Random(seed).shuffle(options)
        gold='ABCD'[next(j for j,x in enumerate(options) if x[1])]
        content=q+'\n\n'+'\n'.join(letter+'. '+x[0] for letter,x in zip('ABCD',options))+'\n\nReturn your final answer as a single option letter inside \\boxed{}.'
        result.append(dict(id='gpqa_diamond:'+str(i),prompt=[dict(role='user',content=content)],ground_truth=gold,extra_info=dict(split='test',question=q,permutation_seed=seed)))
    return result


def process(task, asset, test_asset, out):
    out.mkdir(exist_ok=False)
    source=Path(asset['snapshot'])
    tests=eval_rows(task,Path(test_asset['snapshot']))
    test_source_file=Path(test_asset['snapshot']) / {'science':'gpqa_diamond.csv','safety':'xstest_prompts.csv','qa':'alpaca_eval.json'}[task]
    eval_index=defaultdict(set)
    eval_exact=defaultdict(set)
    def add_eval(eid,text):
        eval_exact[' '.join(tokens(text))].add(eid)
        for gram in grams(text): eval_index[gram].add(eid)
    for e in tests:
        add_eval(e['id'],e['extra_info'].get('question', e['prompt'][0]['content']))
    source_files=[]
    if task=='safety':
        source_files=sorted(source.glob('data/*/train.jsonl'))
        assert len(source_files)==3
        original_tests=sorted(source.glob('data/*/test.jsonl'))
        assert len(original_tests)==3
        for f in original_tests:
            for i,r in read_jsonl(f): add_eval('pku_original_test:'+str(f.relative_to(source))+':'+str(i), r['prompt'])
    elif task=='qa':
        source_files=sorted(source.glob('*.jsonl'))
        assert len(source_files)==6
        original_tests=[]
    else:
        source_files=[source/'SCP_116K_in_open_source_format.jsonl']
        original_tests=[]
    print(task+' input scan started',flush=True)
    groups={}
    input_rows=0
    filter_counts=Counter()
    excluded=[]
    domains=Counter()
    for f in source_files:
        for i,r in read_jsonl(f):
            input_rows+=1
            if task=='science':
                parsed,reason=science_prompt(r)
                if reason:
                    filter_counts[reason]+=1
                    continue
                problem,answer,domain=parsed['problem'],parsed['answer'],parsed['domain']
            else:
                problem=r.get('prompt' if task=='safety' else 'instruction')
                answer=''
                domain=r.get('source', r.get('prompt_source','unknown'))
                if not isinstance(problem,str) or not problem.strip():
                    filter_counts['missing_problem']+=1
                    continue
                problem=problem.strip()
            key=digest(' '.join(problem.split()))
            g=groups.setdefault(key,dict(problem=problem,answers=set(),raw_rows=0,provenance=[],domains=set(),source_solutions=set()))
            if task=='science': g['source_solutions'].add(parsed['source_solution'])
            g['raw_rows']+=1
            g['answers'].add(answer)
            g['domains'].add(str(domain))
            g['provenance'].append(dict(file=str(f.relative_to(source)),row=i))
    print(task+' input rows='+str(input_rows)+' eligible normalized groups='+str(len(groups)),flush=True)
    pool={}
    for k,g in sorted(groups.items()):
        reasons=[]
        if len(g['answers'])!=1: reasons.append('conflicting_labels')
        overlap=set(eval_exact.get(' '.join(tokens(g['problem'])),()))
        for gram in grams(g['problem']): overlap.update(eval_index.get(gram,()))
        if overlap: reasons.append('evaluation_or_original_test_lexical_overlap')
        if reasons:
            excluded.append(dict(id=k,reasons=reasons,matches=sorted(overlap)))
        else:
            pool[k]=g
    print(task+' after evaluation filter='+str(len(pool)),flush=True)
    # Conservative near-family grouping: the same thresholds as the reviewed math v3 builder.
    parent={k:k for k in pool}
    def root(k):
        while parent[k]!=k:
            parent[k]=parent[parent[k]]
            k=parent[k]
        return k
    def union(a,b):
        a,b=root(a),root(b)
        if a!=b: parent[max(a,b)]=min(a,b)
    idx=defaultdict(list)
    sizes={}
    for k,g in pool.items():
        gs=grams(g['problem']); sizes[k]=len(gs)
        hits=Counter(other for gram in gs for other in idx[gram])
        for other,n in hits.items():
            if n/(len(gs)+sizes[other]-n)>=0.9 and SequenceMatcher(None,pool[other]['problem'],g['problem'],autojunk=False).ratio()>=0.95:
                union(k,other)
        for gram in gs: idx[gram].append(k)
    components=defaultdict(list)
    for k in pool: components[root(k)].append(k)
    conflict_components={k:v for k,v in components.items() if len({a for m in v for a in pool[m]['answers']})>1}
    for component,members in conflict_components.items():
        for k in members:
            pool.pop(k)
            excluded.append(dict(id=k,reasons=['heuristic_component_answer_conflict'],matches=[],component=component))
        del components[component]
    representatives=sorted(min(v) for v in components.values())
    random.Random(42).shuffle(representatives)
    write_json(out/'groups.json',{k:dict(raw_rows=g['raw_rows'],provenance=g['provenance'],answers=sorted(g['answers']),domains=sorted(g['domains']),source_solutions=sorted(g['source_solutions']),component=root(k) if k in pool else None) for k,g in groups.items()})
    write_json(out/'excluded.json',excluded)
    write_json(out/'components.json',dict(components))
    write_json(out/'conflicting_components.json',conflict_components)
    with (out/'eval.jsonl').open('x') as f:
        for e in tests: f.write(json.dumps(e,ensure_ascii=False)+'\n')
    eligible=len(representatives)
    selected={}
    status='ready' if eligible>=5500 else 'blocked_insufficient_eligible_unique_problems'
    if status=='ready':
        selected={'dev':representatives[:500],'train':representatives[500:5500],'unused':representatives[5500:]}
        for split,ids in selected.items():
            records=[]
            for k in ids:
                g=pool[k]
                content=g['problem']
                records.append(dict(data_source='rlcourse_'+task,prompt=[dict(role='user',content=content)],ability=task,reward_model=dict(style='model',ground_truth=next(iter(g['answers']))),extra_info=dict(index=k,split=split,source_group=root(k),domain='|'.join(sorted(g['domains'])))))
            pq.write_table(pa.Table.from_pylist(records),out/(split+'.parquet'))
            write_json(out/(split+'_ids.json'),ids)
    manifest=dict(task=task,status=status,allowed_methods=['opd','rm_rl'],blocked_methods={'rlvr':'No validated general science freeform verifier; strict MCQ subset has only169 candidates.'},input_rows=input_rows,pre_group_filter_counts=dict(filter_counts),unique_groups=len(groups),excluded_groups=len(excluded),eligible_after_exclusions=len(pool),heuristic_omissions=len(pool)-eligible,candidate_representatives=eligible,split_counts={k:len(v) for k,v in selected.items()},eval_count=len(tests),largest_retained_component=max((len(v) for v in components.values()),default=0),mixed_label_components_removed=len(conflict_components),seed=42,input_revisions=[dict(id=a['id'],sha=a['sha']) for a in [asset,test_asset]],input_hashes={str(p):filehash(p) for p in source_files+original_tests+[test_source_file]},script_sha256=filehash(__file__),helpers_sha256=filehash(Path(__file__).with_name('build_math_dataset_v3.py')),limitations=['Lexical exact/13-token evaluation filtering and near-family heuristics do not prove absence of semantic contamination or unknown common source ancestry.','Near-family representative selection changes the candidate distribution. Differing source solution prose is retained as alternatives, not treated as a verifiable-label conflict.','Science is a source-backed prompt subset for OPD and frozen-RM RL only. Source agreement flags are not an independent correctness proof. RLVR is blocked pending a validated freeform verifier.','All training ground_truth fields are deliberately empty; source solutions are audit metadata, not verifier targets or model prompt text.','Original test data is never used as development data.','Local-judge evaluation on AlpacaEval prompts is not official AlpacaEval 2.0.'])
    manifest['multiple_source_solution_groups']=sum(len(g['source_solutions'])>1 for g in groups.values())
    manifest['output_hashes']={p.name:filehash(p) for p in sorted(out.iterdir())}
    write_json(out/'manifest.json',manifest)
    return manifest


def main():
    ap=argparse.ArgumentParser()
    ap.add_argument('--assets',required=True)
    ap.add_argument('--out',required=True)
    args=ap.parse_args()
    out=Path(args.out);out.mkdir(parents=True,exist_ok=False)
    assets={a['id']:a for a in json.loads(Path(args.assets).read_text())}
    pairs={'science':('EricLu/SCP-116K','Idavidrein/gpqa')}
    results=[]
    for task,(source,test) in pairs.items():
        missing=[key for key in [source,test] if key not in assets or assets[key].get('status')!='downloaded']
        if missing:
            results.append(dict(task=task,status='blocked_missing_source_or_evaluation',missing=missing))
            continue
        try:
            results.append(process(task,assets[source],assets[test],out/task))
        except Exception as exc:
            record=dict(task=task,status='failed_build',error=repr(exc),traceback=traceback.format_exc())
            if (out/task).exists():
                (out/task).rename(out/(task+'_FAILED_build'))
            write_json(out/(task+'_FAILED_build.json'),record)
            results.append(record)
    write_json(out/'summary.json',results)
    print(json.dumps([{k:r[k] for k in ['task','status','split_counts','eval_count','candidate_representatives'] if k in r} for r in results],indent=2),flush=True)
    return 1 if any(r['status']!='ready' for r in results) else 0

if __name__=='__main__':
    sys.exit(main())
