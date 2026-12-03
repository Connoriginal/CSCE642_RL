"""Prepare original math test splits without using answers in model prompts."""
import argparse,json
from pathlib import Path
import pyarrow.parquet as pq
from eval_common import filehash,write_json

def main():
 p=argparse.ArgumentParser();p.add_argument('--assets',required=True);p.add_argument('--aime',required=True);p.add_argument('--out',required=True);a=p.parse_args()
 out=Path(a.out);out.mkdir(exist_ok=False)
 assets={x['id']:x for x in json.loads(Path(a.assets).read_text())};source=Path(assets['HuggingFaceH4/MATH-500']['snapshot'])/'test.jsonl'
 datasets={'math500': [json.loads(s) for s in source.open() if s.strip()], 'aime2024':pq.read_table(a.aime).to_pylist()}
 assert len(datasets['math500'])==500 and len(datasets['aime2024'])==30
 for name,rows in datasets.items():
  with (out/(name+'.jsonl')).open('x') as f:
   for i,r in enumerate(rows):
    entry=dict(id=name+':'+str(i),prompt=[dict(role='user',content='Solve the following math problem step by step. Put your final answer inside \\boxed{}.\n\n'+r['problem'])],ground_truth=r['answer'],extra_info=dict(split='test',source=name))
    f.write(json.dumps(entry,ensure_ascii=False)+'\n')
 write_json(out/'manifest.json',dict(counts={k:len(v) for k,v in datasets.items()},source_hashes={str(p):filehash(p) for p in [source,Path(a.aime)]},script_sha256=filehash(__file__),output_hashes={p.name:filehash(p) for p in out.iterdir()},note='Final test only; no checkpoint or hyperparameter selection. AIME upstream train is final test in this project.'))
if __name__=='__main__':main()
