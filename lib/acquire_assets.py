"""Download revision-pinned public assets and retain every acquisition outcome."""
import argparse
from concurrent.futures import ThreadPoolExecutor
import json
from pathlib import Path
import time
from huggingface_hub import snapshot_download

p = argparse.ArgumentParser()
p.add_argument('--manifest', required=True)
p.add_argument('--cache', required=True)
p.add_argument('--output', required=True)
a = p.parse_args()
out = Path(a.output)
out.mkdir(parents=True, exist_ok=False)
items = json.loads(Path(a.manifest).read_text())

def acquire(item):
    record = dict(item)
    start = time.monotonic()
    try:
        record['snapshot'] = snapshot_download(repo_id=item['id'],
            repo_type=item['kind'], revision=item['sha'], cache_dir=a.cache,
            max_workers=3, allow_patterns=item.get('allow_patterns'))
        record['status'] = 'downloaded'
    except Exception as exc:
        record['status'] = 'failed'
        record['error'] = repr(exc)
    record['elapsed_seconds'] = time.monotonic() - start
    name = item['id'].replace('/', '--') + '.json'
    with (out / name).open('x') as f:
        json.dump(record, f, indent=2)
    print(item['id'], record['status'], flush=True)
    return record

with ThreadPoolExecutor(max_workers=3) as pool:
    records = list(pool.map(acquire, items))
with (out / 'summary.json').open('x') as f:
    json.dump(records, f, indent=2)
raise SystemExit(1 if any(r['status'] == 'failed' for r in records) else 0)
