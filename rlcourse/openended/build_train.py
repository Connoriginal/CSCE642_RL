"""Build the open-ended (no verifier) train/dev parquet for the OPD vs learned-RM runs.

Pools: UltraFeedback-binarized prompts (HuggingFaceH4/ultrafeedback_binarized, pinned revision): train_gen -> train,
test_gen -> dev (the original split meaning is kept). Only the user prompt is used; the stored responses are not.
Filters, in order, each counted in the manifest:
  1. empty prompt
  2. duplicate prompt within the pool (normalised text; first by prompt_id kept)
  3. overlap with an evaluation prompt: Arena-Hard-Auto v2.0 (750) and AlpacaEval 2.0 (805). A prompt is removed
     if its normalised text equals an eval prompt, or it shares any 13-word n-gram with one (for shorter prompts
     only the exact match applies)
  4. student chat-template prompt longer than --max-prompt-tokens (no truncation)
Selection as in build_mixed.py: sort by prompt_id, random.Random(42).shuffle, take the first N.
Rows follow the mixed schema (data_source rlcourse_openended, single_turn_agent, empty ground truth).
"""
import argparse
import hashlib
import json
import random
import re
from pathlib import Path

import pyarrow as pa
import pyarrow.parquet as pq

NGRAM = 13


def sha(path):
    return hashlib.sha256(Path(path).read_bytes()).hexdigest()


def norm(t):
    return " ".join(re.sub(r"[^\w\s]", " ", t.lower()).split())


def grams(t):
    w = norm(t).split()
    return {" ".join(w[i:i + NGRAM]) for i in range(len(w) - NGRAM + 1)}


def load_eval(arena, alpaca):
    texts = []
    for l in open(arena):
        texts.append(json.loads(l)["prompt"])
    for l in open(alpaca):
        r = json.loads(l)
        p = r["prompt"]  # list of {role, content} (openended/build_alpacaeval.py); single user turn
        if not (isinstance(p, list) and len(p) == 1 and p[0]["role"] == "user"):
            raise ValueError(f"unexpected AlpacaEval prompt format in {r.get('id')}")
        texts.append(p[0]["content"])
    exact = {norm(t) for t in texts}
    g = set()
    for t in texts:
        g |= grams(t)
    return exact, g, len(texts)


def pool(path, exact, egrams, tok, max_tokens, counts):
    rows = sorted(pq.read_table(path, columns=["prompt", "prompt_id"]).to_pylist(), key=lambda r: r["prompt_id"])
    counts["pool"] = len(rows)
    seen, out = set(), []
    for r in rows:
        p = (r["prompt"] or "").strip()
        if not p:
            counts["empty"] += 1
            continue
        n = norm(p)
        if n in seen:
            counts["duplicate"] += 1
            continue
        seen.add(n)
        if n in exact or (grams(p) & egrams):
            counts["eval_overlap"] += 1
            continue
        out.append({"prompt_id": r["prompt_id"], "prompt": p})
    return out


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--ultrafeedback", required=True, help="dir with data/{train,test}_gen-00000-of-00001.parquet")
    ap.add_argument("--arena-hard", required=True, help="arena-hard-v2.0 question.jsonl")
    ap.add_argument("--alpacaeval", required=True, help="alpacaeval prompts jsonl used for testing")
    ap.add_argument("--tokenizer", required=True)
    ap.add_argument("--n-train", type=int, default=5000)
    ap.add_argument("--n-dev", type=int, default=50)
    ap.add_argument("--max-prompt-tokens", type=int, default=4096)
    ap.add_argument("--out", required=True)
    a = ap.parse_args()
    out = Path(a.out)
    out.mkdir(parents=True, exist_ok=False)
    from transformers import AutoTokenizer
    tok = AutoTokenizer.from_pretrained(a.tokenizer)
    exact, egrams, n_eval = load_eval(a.arena_hard, a.alpacaeval)
    manifest = {"eval_prompts_checked": n_eval, "ngram": NGRAM, "max_prompt_tokens": a.max_prompt_tokens,
                "selection": "sort by prompt_id, random.Random(42).shuffle, first N after filters", "splits": {}}
    sel = {}
    for split, fname, n in (("train", "train_gen", a.n_train), ("dev", "test_gen", a.n_dev)):
        path = Path(a.ultrafeedback) / f"data/{fname}-00000-of-00001.parquet"
        counts = {"empty": 0, "duplicate": 0, "eval_overlap": 0, "too_long": 0}
        rows = pool(path, exact, egrams, tok, a.max_prompt_tokens, counts)
        random.Random(42).shuffle(rows)
        picked, lens = [], []
        for r in rows:
            if len(picked) == n:
                break
            msgs = [{"role": "user", "content": r["prompt"]}]
            ids = tok.apply_chat_template(msgs, add_generation_prompt=True, tokenize=True, enable_thinking=False)
            ids = ids["input_ids"] if hasattr(ids, "keys") else ids
            if len(ids) > a.max_prompt_tokens:
                counts["too_long"] += 1
                continue
            lens.append(len(ids))
            picked.append({
                "data_source": "rlcourse_openended", "agent_name": "single_turn_agent", "ability": "chat",
                "prompt": msgs, "reward_model": {"style": "model", "ground_truth": ""},
                "extra_info": {"index": f"openended:{r['prompt_id']}", "split": split, "task": "openended",
                               "source_split": fname, "prompt_json": json.dumps(msgs, ensure_ascii=False),
                               "payload": json.dumps({"prompt_id": r["prompt_id"]})}})
        if len(picked) < n:
            raise ValueError(f"{split}: only {len(picked)} prompts after filters, {n} requested")
        sel[split] = picked
        counts["eligible_after_overlap"] = len(rows)
        manifest["splits"][split] = {"source": str(path), "source_sha256": sha(path), "counts": counts,
                                     "rows": len(picked), "prompt_tokens_max": max(lens),
                                     "prompt_tokens_mean": round(sum(lens) / len(lens), 1)}
    if {r["extra_info"]["index"] for r in sel["train"]} & {r["extra_info"]["index"] for r in sel["dev"]}:
        raise ValueError("train/dev overlap by prompt_id")
    if {norm(r["prompt"][0]["content"]) for r in sel["train"]} & {norm(r["prompt"][0]["content"]) for r in sel["dev"]}:
        raise ValueError("train/dev overlap by text")
    for split, rows in sel.items():
        p = out / f"{split}.parquet"
        pq.write_table(pa.Table.from_pylist(rows), p)
        manifest["splits"][split]["sha256"] = sha(p)
    manifest["builder_sha256"] = sha(__file__)
    (out / "manifest.json").write_text(json.dumps(manifest, indent=2) + "\n")
    print(json.dumps(manifest, indent=1))


if __name__ == "__main__":
    main()
