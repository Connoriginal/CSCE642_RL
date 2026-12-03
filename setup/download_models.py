"""Download the pinned models and HF datasets used by the experiments into $HF_HOME (login node, network).
    python setup/download_models.py [--only student teacher_8b ...]
Model revisions come from config/models.json; dataset revisions are the ones the builders check."""
import argparse
import json
from pathlib import Path

from huggingface_hub import hf_hub_download, snapshot_download

REPO = Path(__file__).resolve().parents[1]
DATASETS = [  # (repo, revision, files or None for the whole snapshot)
    ("nvidia/OpenScience", "7bd0437e4756f761768fe7e5cebeaa75480a4fd6", ["OS-Q3-235B-4.jsonl"]),
    ("allenai/RLVR-IFeval", "47c03c73621c4aab2b824b7818681117d662770e", None),
    ("google/IFEval", "966cd89545d6b6acfd7638bc708b98261ca58e84", ["ifeval_input_data.jsonl"]),
    ("allenai/IFBench_test", "ed7c12452594b7028b15807b86d3938150b663ae", ["data/train-00000-of-00001.parquet"]),
]


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--only", nargs="*", help="model keys from config/models.json (default: all HF models)")
    ap.add_argument("--no-datasets", action="store_true")
    a = ap.parse_args()
    models = {k: v for k, v in json.loads((REPO / "config/models.json").read_text()).items()
              if not k.startswith("_") and "hf" in v}
    for key, m in models.items():
        if a.only and key not in a.only:
            continue
        print(key, snapshot_download(m["hf"], revision=m["revision"], max_workers=8), flush=True)
    if not a.no_datasets and not a.only:
        for rid, rev, files in DATASETS:
            if files is None:
                print(rid, snapshot_download(rid, revision=rev, repo_type="dataset"), flush=True)
            for f in files or []:
                print(rid, hf_hub_download(rid, f, revision=rev, repo_type="dataset"), flush=True)


if __name__ == "__main__":
    main()
