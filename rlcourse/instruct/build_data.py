"""Build the RLCourse IF train/dev parquet from allenai/RLVR-IFeval (single `train` split).

Selection rule (documented in manifest.json):
  1. Load RLVR-IFeval @ SOURCE_REVISION (14,973 rows, one user message + one constraint each).
     source_id = "rlvr_ifeval_r{row_index:05d}" (row order of the pinned parquet);
     content hash = sha256(json [user_content, ground_truth]).
  1b. Drop func_name validate_choice by default (degenerate upstream verifier, see
     DEFAULT_EXCLUDE_FUNCS); --exclude-func with no value keeps every row.
  2. Drop exact duplicates (same content hash), keeping the lowest row index.
  3. Contamination filter against the FINAL TEST prompts of google/IFEval (541) and
     allenai/IFBench_test (300); test data is used only here, for exclusion:
       a. exact match: normalize(user_content) or normalize(base_instruction) equals
          normalize(test prompt), where normalize = casefold + collapse whitespace;
       b. 13-gram: any contiguous 13-token sequence of the row's base instruction occurs in a test
          prompt. Tokens = re.findall(r"\\w+", text.casefold()).
     base_instruction = user content with the instantiated constraint sentence removed (the
     row's `constraint` template turned into a regex: placeholders -> ".+?",
     "at least / around / at most" -> alternation). Every row's constraint is located this way;
     the builder asserts it. The constraint sentence is excluded because RLVR-IFeval reuses the
     IFEval constraint templates verbatim, so it would flag every row.
  4. Group by normalized base instruction (several rows share one base prompt with different
     constraints); keep one row per group, the one with the smallest content hash. This keeps
     dev and train disjoint at the prompt-source level, not only at the row level.
  5. Sort survivors by content hash, shuffle with random.Random(42), take dev = first 50,
     train = next 833.
"""
import os
import argparse
import collections
import hashlib
import json
import random
import re
from pathlib import Path

import pandas as pd

SOURCE_REPO = "allenai/RLVR-IFeval"
SOURCE_REVISION = "47c03c73621c4aab2b824b7818681117d662770e"
IFEVAL_REPO, IFEVAL_REVISION = "google/IFEval", "966cd89545d6b6acfd7638bc708b98261ca58e84"
IFBENCH_REPO, IFBENCH_REVISION = "allenai/IFBench_test", "ed7c12452594b7028b15807b86d3938150b663ae"
HF_HUB = os.path.join(os.environ.get("HF_HOME", "<unset $HF_HOME>"), "hub")
SEED, N_DEV, N_TRAIN, NGRAM = 42, 50, 833, 13
# validate_choice is degenerate upstream: RLVR-IFeval stores `options` as a string, and
# open-instruct's check `any(option in text for option in options)` then iterates characters, so
# almost any non-empty answer passes (e.g. options "yes/no/maybe", answer "xyz" -> 1.0).
DEFAULT_EXCLUDE_FUNCS = ("validate_choice",)
DATA_SOURCE = "rlcourse_ifeval"


def snapshot(repo, rev):
    return Path(HF_HUB) / ("datasets--" + repo.replace("/", "--")) / "snapshots" / rev


def source_paths():
    return {
        "train": snapshot(SOURCE_REPO, SOURCE_REVISION) / "data/train-00000-of-00001.parquet",
        "ifeval": snapshot(IFEVAL_REPO, IFEVAL_REVISION) / "ifeval_input_data.jsonl",
        "ifbench": snapshot(IFBENCH_REPO, IFBENCH_REVISION) / "data/train-00000-of-00001.parquet",
    }


def sha256_file(path):
    h = hashlib.sha256()
    with open(path, "rb") as f:
        for b in iter(lambda: f.read(1 << 20), b""):
            h.update(b)
    return h.hexdigest()


def normalize(text):
    return " ".join(text.casefold().split())


def tokens(text):
    return re.findall(r"\w+", text.casefold())


def ngrams(toks, n=NGRAM):
    return {tuple(toks[i:i + n]) for i in range(len(toks) - n + 1)}


# Placeholders that end a template cannot be bounded by a lazy ".+?", so they are matched as the
# literal ground-truth value (always a string present in the prompt for these two).
LITERAL_PLACEHOLDERS = {"{postscript marker}": "postscript_marker", "{options}": "options"}


def constraint_regex(template, gt=None):
    t = template.strip().replace("at least / around / at most", "{__Q__}")
    out = []
    for part in re.split(r"(\{[^{}]*\})", t):
        if part == "{__Q__}":
            out.append("(?:at least|around|at most)")
        elif part in LITERAL_PLACEHOLDERS and gt is not None and isinstance(gt.get(LITERAL_PLACEHOLDERS[part]), str):
            out.append(re.escape(gt[LITERAL_PLACEHOLDERS[part]]))
        elif part.startswith("{") and part.endswith("}"):
            out.append(".+?")
        else:
            out.append(re.escape(part))
    return re.compile("".join(out), re.S)


def base_instruction(content, template, gt=None):
    """gt: parsed ground_truth dict; required for templates ending in a placeholder."""
    if template.strip().endswith("}") and gt is None:
        raise ValueError("template ends with a placeholder; pass gt to bound it")
    m = constraint_regex(template, gt).search(content)
    if m is None:
        raise ValueError("constraint text not found in prompt")
    return (content[:m.start()] + " " + content[m.end():]).strip()


def load_test_prompts():
    p = source_paths()
    ifeval = [json.loads(l)["prompt"] for l in open(p["ifeval"], encoding="utf-8") if l.strip()]
    ifbench = pd.read_parquet(p["ifbench"])["prompt"].tolist()
    assert len(ifeval) == 541 and len(ifbench) == 300, (len(ifeval), len(ifbench))
    return {"ifeval": ifeval, "ifbench": ifbench}


def to_verl_row(r, split):
    return {
        "data_source": DATA_SOURCE,
        "prompt": [{"role": "user", "content": r["content"]}],
        "ability": "instruct",
        "reward_model": {"style": "rule", "ground_truth": r["ground_truth"]},
        "extra_info": {"index": r["source_id"], "split": split, "task": "instruct",
                       "source_id": r["source_id"], "func_name": r["func_name"],
                       "constraint_type": r["constraint_type"], "content_sha256": r["hash"]},
        "agent_name": "single_turn_agent",
    }


def build(out_dir, exclude_funcs=DEFAULT_EXCLUDE_FUNCS):
    paths = source_paths()
    df = pd.read_parquet(paths["train"])
    assert len(df) == 14973, len(df)
    rows = []
    for i, rec in enumerate(df.itertuples(index=False)):
        assert len(rec.messages) == 1 and rec.messages[0]["role"] == "user"
        content = rec.messages[0]["content"]
        gt = json.loads(rec.ground_truth)
        rows.append({
            "row": i, "source_id": f"rlvr_ifeval_r{i:05d}", "content": content,
            "ground_truth": rec.ground_truth, "func_name": gt["func_name"],
            "constraint_type": rec.constraint_type,
            "hash": hashlib.sha256(json.dumps([content, rec.ground_truth]).encode()).hexdigest(),
            "base": base_instruction(content, rec.constraint, gt),
        })
    # 1b. constraint types whose verifier is degenerate
    excluded = [r["source_id"] for r in rows if r["func_name"] in exclude_funcs]
    kept = [r for r in rows if r["func_name"] not in exclude_funcs]
    # 2. exact duplicates
    seen, dedup, dup_ids = set(), [], []
    for r in kept:
        if r["hash"] in seen:
            dup_ids.append(r["source_id"])
            continue
        seen.add(r["hash"])
        dedup.append(r)
    # 3. contamination
    tests = load_test_prompts()
    test_norm = {normalize(p): (name, k) for name, ps in tests.items() for k, p in enumerate(ps)}
    test_grams = collections.defaultdict(set)
    for name, ps in tests.items():
        for k, p in enumerate(ps):
            for g in ngrams(tokens(p)):
                test_grams[g].add((name, k))
    removed, clean = [], []
    for r in dedup:
        hits = set()
        reason = None
        for text in (r["content"], r["base"]):
            if normalize(text) in test_norm:
                hits.add(test_norm[normalize(text)])
                reason = "exact"
        shared = [g for g in ngrams(tokens(r["base"])) if g in test_grams]
        for g in shared:
            hits |= test_grams[g]
        if shared and reason is None:
            reason = "13gram"
        if hits:
            removed.append({"source_id": r["source_id"], "reason": reason,
                            "benchmarks": sorted({h[0] for h in hits}),
                            "test_items": sorted(f"{h[0]}:{h[1]}" for h in hits),
                            "example_shared_ngram": " ".join(shared[0]) if shared else None,
                            "base_head": r["base"][:200]})
        else:
            clean.append(r)
    # 4. one row per base instruction
    groups = {}
    for r in sorted(clean, key=lambda r: r["hash"]):
        groups.setdefault(normalize(r["base"]), r)
    pool = sorted(groups.values(), key=lambda r: r["hash"])
    # 5. shuffle and carve
    random.Random(SEED).shuffle(pool)
    assert len(pool) >= N_DEV + N_TRAIN
    dev, train = pool[:N_DEV], pool[N_DEV:N_DEV + N_TRAIN]
    assert not ({normalize(r["base"]) for r in dev} & {normalize(r["base"]) for r in train})
    assert not ({r["source_id"] for r in dev} & {r["source_id"] for r in train})

    out = Path(out_dir)
    out.mkdir(parents=True, exist_ok=False)
    files = {}
    for split, sel in (("train", train), ("dev", dev)):
        pq = out / f"{split}.parquet"
        pd.DataFrame([to_verl_row(r, split) for r in sel]).to_parquet(pq, index=False)
        ids = out / f"{split}_ids.txt"
        ids.write_text("".join(r["source_id"] + "\n" for r in sel))
        files[pq.name] = sha256_file(pq)
        files[ids.name] = sha256_file(ids)
    rem = out / "removed_overlaps.jsonl"
    rem.write_text("".join(json.dumps(x, ensure_ascii=False) + "\n" for x in removed))
    files[rem.name] = sha256_file(rem)

    by_reason = collections.Counter(x["reason"] for x in removed)
    by_bench = collections.Counter(b for x in removed for b in x["benchmarks"])
    manifest = {
        "task": "instruct", "data_source": DATA_SOURCE, "builder": "src/RLCourse/mixed/instruct/build_data.py",
        "source": {"repo": SOURCE_REPO, "revision": SOURCE_REVISION, "split": "train",
                   "file": str(paths["train"]), "sha256": sha256_file(paths["train"]), "rows": len(df)},
        "contamination_reference": {
            "ifeval": {"repo": IFEVAL_REPO, "revision": IFEVAL_REVISION, "file": str(paths["ifeval"]),
                       "sha256": sha256_file(paths["ifeval"]), "prompts": len(tests["ifeval"])},
            "ifbench": {"repo": IFBENCH_REPO, "revision": IFBENCH_REVISION, "file": str(paths["ifbench"]),
                        "sha256": sha256_file(paths["ifbench"]), "prompts": len(tests["ifbench"])},
            "use": "exclusion only; no test prompt enters train/dev",
        },
        "rules": {
            "source_id": "rlvr_ifeval_r{row_index:05d} over the pinned parquet row order",
            "content_hash": "sha256(json.dumps([user_content, ground_truth]))",
            "excluded_funcs": {"funcs": list(exclude_funcs), "reason": "validate_choice: options is a string in RLVR-IFeval, so the upstream check any(option in text for option in options) matches single characters and passes almost any non-empty answer (degenerate reward)"},
            "dedup": "drop exact duplicate (content_hash), keep lowest row index",
            "normalize": "casefold + collapse whitespace",
            "exact_overlap": "normalize(user_content) or normalize(base_instruction) == normalize(test prompt)",
            "ngram_overlap": f"any shared contiguous {NGRAM}-token sequence between base_instruction and a test prompt; tokens = re.findall(r'\\w+', casefold(text))",
            "base_instruction": "user content minus the instantiated constraint sentence (constraint template -> regex; {postscript marker}/{options} matched as the literal ground_truth value)",
            "grouping": "one row per normalized base_instruction (smallest content_hash kept) so dev/train never share a base prompt",
            "selection": f"sort by content_hash, random.Random({SEED}).shuffle, dev = first {N_DEV}, train = next {N_TRAIN}",
            "ground_truth": "RLVR-IFeval ground_truth string unchanged; scored by instruct/reward.py",
        },
        "counts": {
            "source_rows": len(rows), "excluded_func_rows": len(excluded),
            "exact_duplicates_removed": len(dup_ids),
            "after_dedup": len(dedup), "overlap_removed": len(removed),
            "overlap_removed_by_reason": dict(by_reason), "overlap_removed_by_benchmark": dict(by_bench),
            "after_overlap": len(clean), "unique_base_instructions": len(pool),
            "dev": len(dev), "train": len(train),
        },
        "duplicate_source_ids": dup_ids,
        "func_name_counts": {
            "train": dict(collections.Counter(r["func_name"] for r in train).most_common()),
            "dev": dict(collections.Counter(r["func_name"] for r in dev).most_common()),
        },
        "files_sha256": files,
        "known_source_quirks": [
            "validate_repeat_prompt: ground_truth original_prompt equals the whole user message, including the "
            "'First, repeat the request ... does not include this sentence' sentence, and the check is a "
            "case-sensitive startswith. Kept as-is (faithful to the dataset); the official IFEval check "
            "(lowercased startswith of the request without that sentence) still passes on such a response.",
        ],
    }
    (out / "manifest.json").write_text(json.dumps(manifest, indent=2, ensure_ascii=False))
    return manifest


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--out", required=True, help="New output directory (must not exist)")
    ap.add_argument("--exclude-func", nargs="*", default=list(DEFAULT_EXCLUDE_FUNCS),
                    help="func_names to drop before selection (default: validate_choice; pass no value to keep all)")
    a = ap.parse_args()
    m = build(a.out, tuple(a.exclude_func))
    print(json.dumps(m["counts"], indent=2))


if __name__ == "__main__":
    main()
