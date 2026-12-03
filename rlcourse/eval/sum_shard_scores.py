"""Accuracy over a test scored in shards (score_local_v2.py run once per shard; shards made with items[i::4]).
Counts every sample in the denominator: unresolved or truncated samples count as wrong, as in the unsharded scores.
    python sum_shard_scores.py <bench> <scores dir> [<scores dir> ...]      e.g. math500 .../shards/scores_math500_shard*
"""
import json
import sys
from pathlib import Path

bench, dirs = sys.argv[1], sys.argv[2:]
correct = total = 0
for d in dirs:
    counts = json.loads((Path(d) / "summary.json").read_text())["strata"][bench]["status_counts"]
    correct += counts.get("correct", 0)
    total += sum(counts.values())
print(json.dumps({"bench": bench, "shards": len(dirs), "correct": correct, "samples": total,
                  "accuracy": correct / total}))
