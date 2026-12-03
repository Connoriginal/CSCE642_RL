"""Convert frozen RAGEN states to verl inputs without changing states or split IDs."""
import argparse,json
from pathlib import Path
import pyarrow as pa
import pyarrow.parquet as pq
from eval_common import filehash,write_json,read_rows
from puzzle_instances import load_classes

def main():
 p=argparse.ArgumentParser();p.add_argument('--input',required=True);p.add_argument('--out',required=True);p.add_argument('--ragen-root',required=True);a=p.parse_args()
 src=Path(a.input);out=Path(a.out);out.mkdir(exist_ok=False)
 original=json.loads((src/'manifest.json').read_text());kind=original['kind']
 _,config_class=load_classes(a.ragen_root,kind)
 legend=config_class().grid_vocab
 rules=('Reach G without falling into O. Movement is slippery; the intended direction succeeds with probability 0.8.' if kind=='frozen_lake' else 'Push every box onto a target. You can push a box but cannot pull it. Walls cannot be crossed.')
 instruction=rules+'\nSymbols: '+', '.join(k+'='+v for k,v in legend.items())+'.\nEach turn output exactly one action: <answer>Up</answer>, <answer>Down</answer>, <answer>Left</answer>, or <answer>Right</answer>. No additional text.\n\n'
 groups={};counts={}
 for split,expected in [('train',5000),('dev',500),('test',500)]:
  path=src/(split+'.jsonl');assert filehash(path)==original['files'][path.name]
  rows=read_rows(path);assert len(rows)==expected
  assert all(r['split']==split and r['kind']==kind and r['solvability']['solvable'] for r in rows)
  ids=[r['task_id'] for r in rows];groups[split]={r['source_group'] for r in rows};assert len(set(ids))==len(groups[split])==expected
  records=[dict(data_source='rlcourse_'+kind,agent_name='rlcourse_puzzle',ability=kind,prompt=[dict(role='user',content=instruction+r['observation'])],reward_model=dict(style='rule',ground_truth=''),extra_info=dict(index=r['task_id'],split=split,source_group=r['source_group'],max_turns=20,puzzle_instance=r)) for r in rows]
  pq.write_table(pa.Table.from_pylist(records),out/(split+'.parquet'));write_json(out/(split+'_ids.json'),ids);counts[split]=len(rows)
  if split=='test':
   for horizon in [10,20,40]:
    variants=[dict(r,extra_info=dict(r['extra_info'],max_turns=horizon)) for r in records]
    pq.write_table(pa.Table.from_pylist(variants),out/('test_horizon'+str(horizon)+'.parquet'))
 assert not groups['train']&groups['dev'] and not groups['train']&groups['test'] and not groups['dev']&groups['test']
 write_json(out/'manifest.json',dict(task=kind,counts=counts,allowed_methods=['rlvr','opd'],source_manifest_sha256=filehash(src/'manifest.json'),script_sha256=filehash(__file__),source_revision=original['ragen_revision'],split_rule='Frozen source D4 groups, shuffled seed42 before assigning splits; unchanged by conversion',train_turn_budget=20,test_horizons=[10,20,40],output_hashes={p.name:filehash(p) for p in out.iterdir()}))
 print(kind,counts,flush=True)
if __name__=='__main__':main()
