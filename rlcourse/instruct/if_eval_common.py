"""Shared I/O, generation contract and reporting for the IFEval / IFBench scorers (no checker logic).

Generation contract
-------------------
Prompts file (written by `<scorer> build`), one JSON object per line:
  {"id": "ifeval_1000", "prompt": [{"role": "user", "content": <prompt>}], "ground_truth": "",
   "extra_info": {"benchmark", "key", "split": "test", "instruction_id_list", "kwargs", "source_revision"}}
  Single user turn, no system message. ground_truth is "" on purpose: the scorer reloads the
  pinned benchmark file and never trusts constraints copied into the prompts file.
  Policy runs use the Qwen3 chat template with enable_thinking=False (mixed/eval/gen_vllm.py default).
Generations file (mixed/eval/gen_vllm.py), one JSON object per line:
  {"id", "sample_index", "status", "response", "truncated", "finish_reason", ...}
  At most one row per (id, sample_index); unknown ids or duplicates are an error.
  Denominator is always every benchmark prompt, per sample_index. A missing row, status != "ok"
  (e.g. "input_too_long", "error"), a null response, or an empty response fails every instruction.
  Truncated responses (truncated=true or finish_reason=="length"):
    * headline metrics score the text as given (official IFEval/IFBench have no truncation rule);
    * summary["truncated_as_fail"] repeats the four metrics with truncated responses failed
      (project protocol in gen_vllm.py). Both are always reported, with the truncation count.
"""
import collections
import hashlib
import json
from pathlib import Path


def sha256_file(path):
    h = hashlib.sha256()
    with open(path, "rb") as f:
        for b in iter(lambda: f.read(1 << 20), b""):
            h.update(b)
    return h.hexdigest()


def write_prompts(path, items, benchmark, source_meta):
    """items: list of dicts with id, key, prompt, instruction_id_list, kwargs."""
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("x", encoding="utf-8") as f:
        for it in items:
            f.write(json.dumps({
                "id": it["id"], "prompt": [{"role": "user", "content": it["prompt"]}], "ground_truth": "",
                "extra_info": {"benchmark": benchmark, "key": it["key"], "split": "test",
                               "instruction_id_list": it["instruction_id_list"], "kwargs": it["kwargs"],
                               **source_meta},
            }, ensure_ascii=False) + "\n")
    return {"path": str(path), "sha256": sha256_file(path), "rows": len(items)}


def read_generations(path, valid_ids):
    """Return {sample_index: {id: row}}."""
    by_sample = collections.defaultdict(dict)
    with open(path, encoding="utf-8") as f:
        for line in f:
            if not line.strip():
                continue
            r = json.loads(line)
            rid, si = str(r["id"]), int(r.get("sample_index", 0))
            if rid not in valid_ids:
                raise ValueError(f"unknown id in generations: {rid}")
            if rid in by_sample[si]:
                raise ValueError(f"duplicate (id, sample_index) in generations: {rid}, {si}")
            resp = r.get("response")
            if resp is not None and not isinstance(resp, str):
                raise TypeError(f"response for {rid} is not a string")
            by_sample[si][rid] = r
    if not by_sample:
        raise ValueError("generations file is empty")
    return dict(sorted(by_sample.items()))


def is_truncated(row):
    return bool(row.get("truncated")) or row.get("finish_reason") == "length"


def usable_response(row, strip_think_flag=False, truncated_as_fail=False):
    """None when the row cannot be scored (missing, status != ok, null, truncated in fail mode)."""
    if row is None or row.get("status", "ok") != "ok" or row.get("response") is None:
        return None
    if truncated_as_fail and is_truncated(row):
        return None
    r = row["response"]
    return strip_think(r) if strip_think_flag else r


def report(outputs):
    """Same aggregation as the official print_report (prompt-, instruction-, tier0-, tier1-level)."""
    p_tot = p_ok = i_tot = i_ok = 0
    t0_tot, t0_ok = collections.Counter(), collections.Counter()
    t1_tot, t1_ok = collections.Counter(), collections.Counter()
    for o in outputs:
        p_tot += 1
        p_ok += int(all(o.follow_instruction_list))
        i_tot += len(o.instruction_id_list)
        i_ok += sum(o.follow_instruction_list)
        for iid, ok in zip(o.instruction_id_list, o.follow_instruction_list):
            t0_tot[iid.split(":")[0]] += 1
            t0_ok[iid.split(":")[0]] += int(ok)
            t1_tot[iid] += 1
            t1_ok[iid] += int(ok)
    return {
        "prompt_level": p_ok / p_tot, "instruction_level": i_ok / i_tot,
        "prompt_correct": p_ok, "prompt_total": p_tot,
        "instruction_correct": i_ok, "instruction_total": i_tot,
        "tier0": {k: t0_ok[k] / t0_tot[k] for k in sorted(t0_tot)},
        "tier1": {k: t1_ok[k] / t1_tot[k] for k in sorted(t1_tot)},
    }


def strip_think(text):
    """Optional: keep only the text after the last </think> (for thinking-mode generations)."""
    return text.split("</think>")[-1].strip() if "</think>" in text else text


def response_stats(items, gens):
    c = collections.Counter()
    for it in items:
        g = gens.get(it["id"])
        if g is None:
            c["missing"] += 1
            continue
        status = g.get("status", "ok")
        if status != "ok":
            c[f"status_{status}"] += 1
            continue
        resp = g.get("response")
        if resp is None:
            c["null_response"] += 1
        elif not resp.strip():
            c["empty_response"] += 1
        elif "<think>" in resp or "</think>" in resp:
            c["contains_think_tag"] += 1
        if is_truncated(g):
            c["truncated"] += 1
    return dict(c)


METRICS = ("prompt_level_strict_acc", "inst_level_strict_acc", "prompt_level_loose_acc", "inst_level_loose_acc")


def metrics(outputs):
    s, l = report(outputs["strict"]), report(outputs["loose"])
    return {"prompt_level_strict_acc": s["prompt_level"], "inst_level_strict_acc": s["instruction_level"],
            "prompt_level_loose_acc": l["prompt_level"], "inst_level_loose_acc": l["instruction_level"],
            "n_prompts": s["prompt_total"], "n_instructions": s["instruction_total"], "strict": s, "loose": l}


def score_cli(args, items, score_items, benchmark, extra):
    """Score every sample_index of a generations file; write results + summary.json under args.out."""
    gens = read_generations(args.generations, {it["id"] for it in items})
    out = Path(args.out)
    out.mkdir(parents=True, exist_ok=False)
    per_sample = {}
    for si, rows in gens.items():
        outputs = score_items(items, {it["id"]: usable_response(rows.get(it["id"]), args.strip_think)
                                      for it in items})
        fail_trunc = score_items(items, {it["id"]: usable_response(rows.get(it["id"]), args.strip_think, True)
                                         for it in items})
        m = metrics(outputs)
        m["truncated_as_fail"] = {k: v for k, v in metrics(fail_trunc).items() if k in METRICS}
        m["response_stats"] = response_stats(items, rows)
        per_sample[si] = m
        write_results(out, items, outputs, si)
    n = len(per_sample)
    summary = {"benchmark": benchmark, "n_samples": n,
               **{k: sum(m[k] for m in per_sample.values()) / n for k in METRICS},
               "truncated_as_fail": {k: sum(m["truncated_as_fail"][k] for m in per_sample.values()) / n
                                     for k in METRICS},
               "n_prompts": len(items), "metric_note": "headline = mean over sample_index of per-sample metrics",
               "per_sample": per_sample, "strip_think": args.strip_think,
               "generations": {"path": str(Path(args.generations).resolve()),
                               "sha256": sha256_file(args.generations)}, **extra}
    with (out / "summary.json").open("x", encoding="utf-8") as f:
        json.dump(summary, f, indent=2, ensure_ascii=False)
    return summary


def write_results(out, items, outputs_by_mode, sample_index):
    for mode, outputs in outputs_by_mode.items():
        with (Path(out) / f"results_{mode}_s{sample_index}.jsonl").open("x", encoding="utf-8") as f:
            for it, o in zip(items, outputs):
                f.write(json.dumps({
                    "id": it["id"], "key": it["key"], "sample_index": sample_index,
                    "instruction_id_list": o.instruction_id_list,
                    "follow_instruction_list": o.follow_instruction_list,
                    "follow_all_instructions": o.follow_all_instructions,
                    "response": o.response,
                }, ensure_ascii=False) + "\n")


def make_deterministic(benchmark, key):
    """Pin the two RNGs the official checkers consult, per item.

    Official IFEval/IFBench code is not seeded: build_description() falls back to
    random.choice/randint when a kwarg is invalid (e.g. IFEval keys 1122/1129 give letter "#"/"!",
    so LetterFrequencyChecker picks a random letter), and langdetect samples internally. Seeding
    `random` per item and langdetect globally makes scores reproducible; it does not change any
    checker's logic. Valid kwargs never reach the random fallback.
    """
    import random

    import langdetect

    langdetect.DetectorFactory.seed = 0
    random.seed(f"{benchmark}:{key}")
