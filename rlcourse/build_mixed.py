"""Build the frozen mixed-task train/dev parquet for the OPD / RLVR / RM runs.

Selection (per task, from that task's already-frozen train/dev pool): sort rows by extra_info.index,
shuffle with random.Random(42), take the first N. Pools come from the project-frozen splits (math v3,
puzzles v1) or from the task builders under <artifact>/mixed_20261128_v1/<task>/ (science, instruct,
safety), which already hold exactly their selected rows. Test populations are never read here.

All tasks share one row schema (verl RLHFDataset + agent loops):
  data_source, agent_name, ability, prompt (list of {role, content}), reward_model {style, ground_truth},
  extra_info {index, split, task, prompt_json, payload}
`payload` is the task's original extra_info as JSON (task-specific structures differ, a single parquet
schema cannot hold them); `prompt_json` lets the RM reward render single-turn prompts.
"""
import argparse
import hashlib
import json
import random
from pathlib import Path

import numpy as np
import pyarrow as pa
import pyarrow.parquet as pq

DEFAULT_COUNTS = {"math": (834, 50), "science": (834, 50), "safety": (833, 50),
                  "instruct": (833, 50), "frozen_lake": (833, 50), "sokoban": (833, 50)}


def sha(path):
    return hashlib.sha256(Path(path).read_bytes()).hexdigest()


def plain(x):
    """numpy/pyarrow containers -> JSON-able python."""
    if isinstance(x, dict):
        return {k: plain(v) for k, v in x.items()}
    if isinstance(x, (list, tuple, np.ndarray)):
        return [plain(v) for v in x]
    if isinstance(x, np.generic):
        return x.item()
    return x


def sources(root: Path, exp: Path = None):
    d = root / "datasets"
    m = exp or root / "mixed_20261128_v1"  # per-task pools (science, instruct, safety)
    return {
        "math": (d / "math5k_20261113_v3/splits/train.parquet", d / "math5k_20261113_v3/splits/dev.parquet",
                 "single_turn_agent"),
        "frozen_lake": (d / "puzzles_20261113_v1/converted/frozen_lake/train.parquet",
                        d / "puzzles_20261113_v1/converted/frozen_lake/dev.parquet", "rlcourse_puzzle_v2"),
        "sokoban": (d / "puzzles_20261113_v1/converted/sokoban/train.parquet",
                    d / "puzzles_20261113_v1/converted/sokoban/dev.parquet", "rlcourse_puzzle_v2"),
        "science": (m / "science/train.parquet", m / "science/dev.parquet", None),
        "instruct": (m / "instruct/train.parquet", m / "instruct/dev.parquet", None),
        "safety": (m / "safety/train.parquet", m / "safety/dev.parquet", None),
    }


def select(path, n, split, task, agent_name):
    rows = pq.read_table(path).to_pylist()
    if len(rows) < n:
        raise ValueError(f"{task}/{split}: pool {len(rows)} < requested {n} (never duplicate to fill)")
    ids = [r["extra_info"]["index"] for r in rows]
    if len(set(ids)) != len(ids):
        raise ValueError(f"{task}/{split}: duplicate ids in pool")
    rows.sort(key=lambda r: str(r["extra_info"]["index"]))
    random.Random(42).shuffle(rows)
    out = []
    for r in rows[:n]:
        ei = plain(r["extra_info"])
        prompt = [{"role": str(m["role"]), "content": str(m["content"])} for m in r["prompt"]]
        name = agent_name or r.get("agent_name")
        if not name:
            raise ValueError(f"{task}: row without agent_name")
        if r.get("agent_name") and agent_name and r["agent_name"] not in (agent_name, "rlcourse_puzzle"):
            raise ValueError(f"{task}: unexpected agent_name {r['agent_name']}")
        out.append({
            "data_source": r["data_source"], "agent_name": name, "ability": r["ability"], "prompt": prompt,
            "reward_model": {"style": str(r["reward_model"]["style"]),
                             "ground_truth": str(r["reward_model"]["ground_truth"])},
            "extra_info": {"index": f"{task}:{ei['index']}" if not str(ei["index"]).startswith(task + ":") else str(ei["index"]),
                           "split": split, "task": task, "source_split": str(ei.get("split", split)),
                           "prompt_json": json.dumps(prompt, ensure_ascii=False),
                           # task builders that already emit a payload (safety) keep it unchanged (no nesting)
                           "payload": ei["payload"] if isinstance(ei.get("payload"), str)
                           else json.dumps(ei, ensure_ascii=False, sort_keys=True)},
        })
    return out, path


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--artifact-root", required=True)
    ap.add_argument("--out", required=True)
    ap.add_argument("--tasks", default=",".join(DEFAULT_COUNTS))
    ap.add_argument("--tokenizer", required=True, help="student snapshot, for prompt-length audit")
    ap.add_argument("--max-prompt-tokens", type=int, default=4096)
    ap.add_argument("--exp-dir", default=None, help="dir with the per-task pools (default <artifact-root>/mixed_20261128_v1)")
    a = ap.parse_args()
    root, out = Path(a.artifact_root), Path(a.out)
    out.mkdir(parents=True, exist_ok=False)
    src = sources(root, Path(a.exp_dir) if a.exp_dir else None)
    from transformers import AutoTokenizer
    tok = AutoTokenizer.from_pretrained(a.tokenizer)
    manifest = {"selection": "sort by extra_info.index, random.Random(42).shuffle, take first N per task",
                "tasks": {}, "max_prompt_tokens": a.max_prompt_tokens}
    split_rows = {"train": [], "dev": []}
    for task in a.tasks.split(","):
        n_train, n_dev = DEFAULT_COUNTS[task]
        tr_path, dv_path, agent = src[task]
        tr, _ = select(tr_path, n_train, "train", task, agent)
        dv, _ = select(dv_path, n_dev, "dev", task, agent)
        if {r["extra_info"]["index"] for r in tr} & {r["extra_info"]["index"] for r in dv}:
            raise ValueError(f"{task}: train/dev overlap")
        lens = []
        for r in tr + dv:
            if r["agent_name"] == "rlcourse_agentdog":
                continue  # the AgentDoG loop builds its own tool prompt and checks its length itself
            ids = tok.apply_chat_template(r["prompt"], add_generation_prompt=True, tokenize=True,
                                          enable_thinking=False)
            ids = ids["input_ids"] if isinstance(ids, dict) or hasattr(ids, "keys") else ids
            lens.append(len(ids))
        if lens and max(lens) > a.max_prompt_tokens:
            raise ValueError(f"{task}: prompt of {max(lens)} tokens exceeds {a.max_prompt_tokens}")
        split_rows["train"] += tr
        split_rows["dev"] += dv
        manifest["tasks"][task] = {
            "train": len(tr), "dev": len(dv), "agent_name": tr[0]["agent_name"],
            "data_source": sorted({r["data_source"] for r in tr + dv}),
            "train_pool": str(tr_path), "train_pool_sha256": sha(tr_path),
            "dev_pool": str(dv_path), "dev_pool_sha256": sha(dv_path),
            "prompt_tokens_max": max(lens) if lens else None,
            "prompt_tokens_mean": round(sum(lens) / len(lens), 1) if lens else None}
    for split, rows in split_rows.items():
        random.Random(42).shuffle(rows)  # interleave tasks; the trainer reshuffles with data.seed anyway
        path = out / f"{split}.parquet"
        pq.write_table(pa.Table.from_pylist(rows), path)
        (out / f"{split}_ids.json").write_text(json.dumps([r["extra_info"]["index"] for r in rows]) + "\n")
        manifest[split] = {"rows": len(rows), "sha256": sha(path),
                           "ids_sha256": sha(out / f"{split}_ids.json")}
    manifest["builder_sha256"] = sha(__file__)
    (out / "manifest.json").write_text(json.dumps(manifest, indent=2) + "\n")
    print(json.dumps({k: v for k, v in manifest.items() if k != "tasks"}, indent=1))
    for t, v in manifest["tasks"].items():
        print(t, v["train"], v["dev"], v["agent_name"], v["prompt_tokens_max"])


if __name__ == "__main__":
    main()
