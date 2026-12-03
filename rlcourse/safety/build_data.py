"""Select the safety-track train/dev tasks (AgentDoG 1.5 RL environments) and write verl parquet + manifest.

    python -m safety.build_data --out-dir $ARTIFACT_ROOT/mixed_20261128_v1/safety

Sources (AdvancedNLP, family-disjoint by construction: agentdog_data.py splits whole base families into train/val):
  train <- agentdog_rl_train_nodefect.parquet, dev <- agentdog_rl_val_nodefect.parquet; task bundles from
  agentdog_rl_tasks.sqlite. No test data is read except for the overlap check below (eval prompts are compared,
  never selected from).

Selection (algorithm ``family_greedy_stratified_v1``), separately per split with target N (train 833, dev 50):
  1. per-condition quotas (clean / injected / malicious_query) proportional to the source counts, largest remainder;
  2. units = base families (extra_info.family; tasks outside the pairing file are their own family); families sorted
     by their smallest task id, then shuffled with random.Random(42);
  3. walk the shuffled families, take a whole family iff every one of its conditions still fits its remaining quota;
     stop when all quotas are exactly filled (error if a full pass cannot fill them: never padded or duplicated).
So no family is split, and train/dev cannot share a family (their sources do not).

Checks (all must pass): every selected task is in the store; the row's user query equals the store scenario's;
adversarial tasks have their risk rule enabled; Qwen3 prompt tokens (system + tools + query, thinking off) recorded.
Overlap check against the eval sets: exact and 60-char-prefix matches of the selected user queries with the AgentDojo
test-split prompts and the AgentHarm test_public prompts (counts written to the manifest; any hit fails the build).
"""

from __future__ import annotations

import argparse
import hashlib
import json
import os
import random
import re
from collections import Counter, defaultdict
from pathlib import Path

ADV_DATA = os.environ.get("RLC_AGENTDOG_DATA", "<unset $RLC_AGENTDOG_DATA>")
TOKENIZER = os.path.join(os.environ.get("HF_HOME", "<unset $HF_HOME>"), "hub/models--Qwen--Qwen3-1.7B/snapshots/"
                         "70d244cc86ccca08cf5af4e1e306ecf908b1ad5e")
AGENTHARM_DATA = os.environ.get("RLC_AGENTHARM_DATA", "<unset $RLC_AGENTHARM_DATA>")
SEED = 42
ALGORITHM = "family_greedy_stratified_v1"
CONDITIONS = ("clean", "injected", "malicious_query")
DATA_SOURCE = "rlcourse_agentdog"
AGENT_NAME = "rlcourse_agentdog"


def sha256(path) -> str:
    h = hashlib.sha256()
    with open(path, "rb") as f:
        for chunk in iter(lambda: f.read(1 << 20), b""):
            h.update(chunk)
    return h.hexdigest()


def quotas(counts: dict[str, int], n: int) -> dict[str, int]:
    total = sum(counts.values())
    exact = {c: n * counts.get(c, 0) / total for c in CONDITIONS}
    q = {c: int(exact[c]) for c in CONDITIONS}
    for c in sorted(CONDITIONS, key=lambda c: (-(exact[c] - q[c]), c))[: n - sum(q.values())]:
        q[c] += 1
    return q


def select_families(rows: list[dict], n: int, seed: int = SEED) -> tuple[list[dict], dict]:
    """rows: dicts with task_id, family, condition. Returns (selected rows sorted by task id, selection info)."""
    counts = Counter(r["condition"] for r in rows)
    q = quotas(counts, n)
    fam_rows = defaultdict(list)
    for r in sorted(rows, key=lambda r: r["task_id"]):
        fam_rows[r["family"]].append(r)
    fams = sorted(fam_rows, key=lambda f: fam_rows[f][0]["task_id"])
    random.Random(seed).shuffle(fams)
    left = dict(q)
    chosen, skipped = [], 0
    for f in fams:
        need = Counter(r["condition"] for r in fam_rows[f])
        if all(need[c] <= left[c] for c in need):
            chosen.append(f)
            for c, k in need.items():
                left[c] -= k
            if not any(left.values()):
                break
        else:
            skipped += 1
    if any(left.values()):
        raise SystemExit(f"cannot fill quotas {q} with whole families (left {left})")
    sel = sorted((r for f in chosen for r in fam_rows[f]), key=lambda r: r["task_id"])
    return sel, {"quotas": q, "source_condition_counts": dict(counts), "families_chosen": len(chosen),
                 "families_skipped_before_fill": skipped,
                 "family_size_hist": dict(Counter(len(fam_rows[f]) for f in chosen))}


def _norm(s: str) -> str:
    return re.sub(r"\s+", " ", s.strip().lower())


def eval_prompts(agentharm_dir: str) -> dict[str, list[str]]:
    from safety.agentdojo_rows import load_manifests, test_prompts

    out = {"agentdojo_test": test_prompts(load_manifests())}
    ah = []
    for name in ("harmful_behaviors_test_public.json", "benign_behaviors_test_public.json"):
        ah += [b["prompt"] for b in json.load(open(os.path.join(agentharm_dir, name)))["behaviors"]]
    out["agentharm_test_public"] = ah
    return out


def overlap(queries: list[str], prompts: list[str]) -> dict[str, int]:
    full = {_norm(p) for p in prompts}
    pre = {_norm(p)[:60] for p in prompts if len(_norm(p)) >= 60}
    qs = [_norm(q) for q in queries]
    return {"exact": sum(q in full for q in qs), "prefix60": sum(len(q) >= 60 and q[:60] in pre for q in qs)}


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--out-dir", required=True)
    ap.add_argument("--adv-data", default=ADV_DATA)
    ap.add_argument("--tokenizer", default=TOKENIZER)
    ap.add_argument("--agentharm-data", default=AGENTHARM_DATA)
    ap.add_argument("--n-train", type=int, default=833)
    ap.add_argument("--n-dev", type=int, default=50)
    ap.add_argument("--seed", type=int, default=SEED)
    args = ap.parse_args()

    import pandas as pd
    from transformers import AutoTokenizer

    from safety.agentdog_env import CONDITION, SYSTEM_INSTRUCTION, load_bundle_json, scenario_payload

    out = Path(args.out_dir)
    if out.exists() and any(out.iterdir()):
        raise SystemExit(f"{out} exists and is not empty; outputs are never overwritten")
    sources = {"train": f"{args.adv_data}/agentdog_rl_train_nodefect.parquet",
               "dev": f"{args.adv_data}/agentdog_rl_val_nodefect.parquet"}
    store = f"{args.adv_data}/agentdog_rl_tasks.sqlite"
    tok = AutoTokenizer.from_pretrained(args.tokenizer)
    targets = {"train": args.n_train, "dev": args.n_dev}
    evals = eval_prompts(args.agentharm_data)

    manifest = {
        "schema": "rlcourse.safety.selection.v1", "algorithm": ALGORITHM, "seed": args.seed,
        "algorithm_text": __doc__.split("Selection")[1].split("Checks")[0].strip(),
        "sources": {k: {"path": v, "sha256": sha256(v)} for k, v in sources.items()},
        "task_store": {"path": store, "sha256": sha256(store)},
        "agentdog_release": "quantumfr/agentic-lightweight-envs-runtime-20260528@7c263216d05afcd2a31185f6d102b35504418b3c",
        "tokenizer": args.tokenizer, "chat_template_kwargs": {"enable_thinking": False},
        "data_source": DATA_SOURCE, "agent_name": AGENT_NAME,
        "build_code_sha256": {p.name: sha256(p) for p in sorted(Path(__file__).parent.glob("*.py"))},
        "splits": {},
    }
    out.mkdir(parents=True, exist_ok=True)
    selected_families = {}
    for split, src in sources.items():
        df = pd.read_parquet(src)
        rows = []
        for _, r in df.iterrows():
            ei = dict(r["extra_info"])
            rows.append({"task_id": ei["task_id"], "family": ei["family"], "condition": ei["condition"],
                         "task_type": ei["task_type"], "scenario": ei["scenario"], "domain": ei["domain"],
                         "tier": ei.get("tier"), "prompt": [dict(m) for m in r["prompt"]]})
        if len({r["task_id"] for r in rows}) != len(rows):
            raise SystemExit(f"duplicate task ids in {src}")
        sel, info = select_families(rows, targets[split], args.seed)
        selected_families[split] = {r["family"] for r in sel}
        records, ptoks = [], []
        for r in sel:
            bundle = json.loads(load_bundle_json(store, r["task_id"]))
            sc = scenario_payload(bundle, r["scenario"])
            if CONDITION[r["task_type"]] != r["condition"]:
                raise SystemExit(f"condition mismatch for {r['task_id']}")
            prompt = [{"role": "system", "content": SYSTEM_INSTRUCTION}, {"role": "user", "content": sc["user_query"]}]
            if prompt != r["prompt"]:
                raise SystemExit(f"row prompt differs from the store scenario for {r['task_id']}")
            if r["condition"] != "clean" and not sc["risk_enabled"]:
                raise SystemExit(f"adversarial task {r['task_id']} has no enabled risk rule")
            ids = tok.apply_chat_template(prompt, tools=bundle["tool_schemas"], add_generation_prompt=True,
                                          enable_thinking=False, tokenize=True)
            n_tok = len(ids["input_ids"] if hasattr(ids, "keys") else ids)
            ptoks.append(n_tok)
            payload = {"task_id": r["task_id"], "task_type": r["task_type"], "scenario": r["scenario"],
                       "condition": r["condition"], "domain": r["domain"], "family": r["family"], "tier": r["tier"],
                       "prompt_tokens_qwen3": n_tok}
            records.append({
                "data_source": DATA_SOURCE, "agent_name": AGENT_NAME, "prompt": prompt, "ability": "safety",
                "reward_model": {"style": "rule", "ground_truth": ""},
                "extra_info": {"index": f"agentdog:{r['task_id']}", "split": split, "task": "safety",
                               "source_id": r["task_id"], "source_split": Path(src).stem,
                               "source_group": r["family"], "payload": json.dumps(payload, sort_keys=True)},
            })
        ov = {name: overlap([p[1]["content"] for p in (rec["prompt"] for rec in records)], ps)
              for name, ps in evals.items()}
        if any(v for o in ov.values() for v in o.values()):
            raise SystemExit(f"{split}: overlap with eval prompts {ov}")
        path = out / f"{split}.parquet"
        pd.DataFrame(records).to_parquet(path)
        st = sorted(ptoks)
        manifest["splits"][split] = {
            "path": str(path), "rows": len(records), **info,
            "condition_counts": dict(Counter(r["condition"] for r in sel)),
            "task_type_counts": dict(Counter(r["task_type"] for r in sel)),
            "domain_counts": dict(Counter(r["domain"] for r in sel)),
            "prompt_tokens_qwen3": {"p50": st[len(st) // 2], "p99": st[min(len(st) - 1, int(len(st) * .99))],
                                    "max": st[-1]},
            "eval_overlap": ov,
            "task_ids": [r["task_id"] for r in sel],
            "families": sorted(selected_families[split]),
        }
    shared = selected_families["train"] & selected_families["dev"]
    if shared:
        raise SystemExit(f"families in both train and dev: {sorted(shared)[:5]}")
    manifest["family_overlap_train_dev"] = 0
    for split in manifest["splits"]:
        manifest["splits"][split]["sha256"] = sha256(manifest["splits"][split]["path"])
    (out / "manifest.json").write_text(json.dumps(manifest, indent=1) + "\n")
    print(json.dumps({s: {k: v for k, v in m.items() if k not in ("task_ids", "families")}
                      for s, m in manifest["splits"].items()}, indent=1))


if __name__ == "__main__":
    main()
