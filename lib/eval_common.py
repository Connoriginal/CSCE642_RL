"""File/provenance helpers for local evaluation; no model or reward implementation."""
import hashlib
import importlib.metadata
import json
from pathlib import Path
import platform


def filehash(path):
    h=hashlib.sha256()
    with Path(path).open('rb') as f:
        for b in iter(lambda:f.read(1024*1024),b''): h.update(b)
    return h.hexdigest()


def write_json(path,obj):
    with Path(path).open('x') as f: json.dump(obj,f,indent=2,ensure_ascii=False)


def read_rows(path):
    with Path(path).open() as f: return [json.loads(line) for line in f if line.strip()]


def eval_rows(path):
    rows=read_rows(path)
    assert rows and len({str(r['id']) for r in rows})==len(rows), 'Evaluation IDs must be unique and nonempty.'
    for r in rows:
        assert isinstance(r['id'],str) and r['id']
        assert isinstance(r['prompt'],list) and r['prompt']
        assert all(m.get('role') in {'system','user','assistant'} and isinstance(m.get('content'),str) for m in r['prompt'])
        assert 'ground_truth' in r and isinstance(r.get('extra_info',{}),dict)
    return rows


def versions():
    result={'python':platform.python_version()}
    for name in ['torch','transformers','tokenizers','math-verify','verl','numpy']:
        try: result[name]=importlib.metadata.version(name)
        except importlib.metadata.PackageNotFoundError: result[name]=None
    return result


def row_seed(seed,identifier,sample):
    return int(hashlib.sha256((str(seed)+':'+identifier+':'+str(sample)).encode()).hexdigest()[:8],16)
