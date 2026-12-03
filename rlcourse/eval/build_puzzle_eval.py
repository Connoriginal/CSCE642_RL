"""Frozen puzzle TEST rows (FrozenLake/Sokoban x horizon 10/20/40, 500 maps each) in the mixed row schema,
for a verl val-only run with the same rlcourse_puzzle_v2 loop as training. Reads only the frozen test files."""
import argparse
import hashlib
import json
from pathlib import Path

import pyarrow as pa
import pyarrow.parquet as pq

from build_mixed import select, sha


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--artifact-root", required=True)
    ap.add_argument("--out", required=True)
    a = ap.parse_args()
    root, out = Path(a.artifact_root), Path(a.out)
    out.mkdir(parents=True, exist_ok=False)
    rows, man = [], {"files": {}}
    for kind in ("frozen_lake", "sokoban"):
        for h in (10, 20, 40):
            p = root / f"datasets/puzzles_20261113_v1/converted/{kind}/test_horizon{h}.parquet"
            sel, _ = select(p, 500, "test", kind, "rlcourse_puzzle_v2")
            for r in sel:
                pay = json.loads(r["extra_info"]["payload"])
                assert pay["max_turns"] == h and pay["split"] == "test"
                r["extra_info"]["index"] = f"h{h}:{r['extra_info']['index']}"
            rows += sel
            man["files"][f"{kind}/h{h}"] = {"path": str(p), "sha256": sha(p), "rows": len(sel)}
    pq.write_table(pa.Table.from_pylist(rows), out / "test.parquet")
    man["rows"] = len(rows)
    man["sha256"] = sha(out / "test.parquet")
    man["builder_sha256"] = sha(__file__)
    (out / "manifest.json").write_text(json.dumps(man, indent=2) + "\n")
    print(man["rows"], man["sha256"])


if __name__ == "__main__":
    main()
