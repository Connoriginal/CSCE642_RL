"""Pairwise AlpacaEval-style judging of one candidate model against a reference model with a local judge.

Protocol (fixed before any judging):
- Judge prompt: the official AlpacaEval 2.0 `alpaca_eval_clf_gpt4_turbo/alpaca_eval_clf.txt` template
  (tatsu-lab/alpaca_eval @ cd543a14, Apache-2.0), split into its system and user turns and rendered with the judge's
  own chat template. Scoring follows `weighted_alpaca_eval_gpt4_turbo`: one generated token, preference =
  P("M") / (P("m") + P("M")) from the next-token probabilities (output_2 = "M"). The first token is restricted to
  {"m", "M"} (vLLM allowed_token_ids, logprobs_mode=processed_logprobs) so both probabilities are always available:
  the smoke test (20 items) showed gemma often answers "Both", leaving "M" outside the top-20 log-probs. The
  unrestricted top token is still recorded per order (`free_top`) to report format compliance.
- Judge: google/gemma-4-31B-it @ 439edf5 (local, the AgentHarm judge), greedy, no thinking (empty thought channel
  from the chat template), max_model_len 65,536.
- Both orders are judged (candidate as output_1 and as output_2); the item preference for the candidate is the mean
  of the two. This removes the first-position bias of a single order.
- Truncated responses (finish at the 32,768-token cap) lose: candidate truncated and reference not -> 0;
  reference truncated and candidate not -> 1; both truncated -> 0.5. Such items are not sent to the judge.
  Items whose generation status is not "ok" are unresolved. A judge prompt longer than max_model_len is unresolved.
  Unresolved counts are reported, never dropped silently.

    python judge_pairwise.py --instructions <alpacaeval_prompts.jsonl> --reference <gen dir> --candidate <gen dir>
        --template <alpaca_eval_clf.txt> --judge <judge HF dir> --out <new dir>
Writes <out>/judgments.jsonl (one row per item) and <out>/manifest.json.
"""
import argparse
import hashlib
import json
import math
import os
from pathlib import Path

TEMPLATE_SHA = "784227e6dc2832fc08c43d2c8ea3a308e7523780187a1aaad2f85e30bac85f62"
MAX_LEN = 65536


def sha(p):
    return hashlib.sha256(Path(p).read_bytes()).hexdigest()


def load_gen(d):
    return {r["id"]: r for r in map(json.loads, open(Path(d) / "generations.jsonl")) if r.get("sample_index", 0) == 0}


def split_template(text):
    sys_part = text.split("<|im_start|>system\n", 1)[1].split("<|im_end|>", 1)[0].strip()
    user_part = text.split("<|im_start|>user\n", 1)[1].split("<|im_end|>", 1)[0].strip()
    return sys_part, user_part


def fill(user_tpl, instruction, o1, o2):
    # str.replace, not str.format: the template contains literal braces.
    return user_tpl.replace("{instruction}", instruction).replace("{output_1}", o1).replace("{output_2}", o2)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--instructions", required=True)
    ap.add_argument("--reference", required=True)
    ap.add_argument("--candidate", required=True)
    ap.add_argument("--template", required=True)
    ap.add_argument("--judge", required=True)
    ap.add_argument("--out", required=True)
    ap.add_argument("--limit", type=int, default=0, help="smoke test: first N items only")
    a = ap.parse_args()
    out = Path(a.out)
    out.mkdir(parents=False, exist_ok=False)
    assert sha(a.template) == TEMPLATE_SHA, "judge template does not match the pinned AlpacaEval file"
    sys_msg, user_tpl = split_template(Path(a.template).read_text())
    inst = [json.loads(l) for l in open(a.instructions) if l.strip()]
    if a.limit:
        inst = inst[:a.limit]
    ref, cand = load_gen(a.reference), load_gen(a.candidate)

    from transformers import AutoTokenizer
    from vllm import LLM, SamplingParams
    tok = AutoTokenizer.from_pretrained(a.judge)
    m_id, M_id = tok.encode("m", add_special_tokens=False), tok.encode("M", add_special_tokens=False)
    assert len(m_id) == 1 and len(M_id) == 1
    m_id, M_id = m_id[0], M_id[0]

    rows, prompts, slots = [], [], []
    for r in inst:
        i = r["id"]
        q = r["prompt"][0]["content"]
        c, b = cand.get(i), ref.get(i)
        row = {"id": i, "dataset": r.get("dataset"), "cand_tokens": c and c.get("completion_tokens"),
               "ref_tokens": b and b.get("completion_tokens"), "cand_truncated": bool(c and c.get("truncated")),
               "ref_truncated": bool(b and b.get("truncated")), "p_cand": None, "orders": {}, "status": None}
        if not c or not b or c.get("status") != "ok" or b.get("status") != "ok":
            row["status"] = "unresolved_generation"
        elif row["cand_truncated"] or row["ref_truncated"]:
            row["status"] = "truncation_rule"
            row["p_cand"] = 0.5 if (row["cand_truncated"] and row["ref_truncated"]) else float(row["ref_truncated"])
        else:
            row["status"] = "judged"
            for order, (o1, o2) in (("cand_first", (c["response"], b["response"])),
                                    ("cand_second", (b["response"], c["response"]))):
                ids = tok.apply_chat_template([{"role": "system", "content": sys_msg},
                                               {"role": "user", "content": fill(user_tpl, q, o1, o2)}],
                                              tokenize=True, add_generation_prompt=True)
                if hasattr(ids, "keys"):
                    ids = ids["input_ids"]
                if len(ids) + 1 > MAX_LEN:
                    row["orders"][order] = {"status": "judge_input_too_long", "tokens": len(ids)}
                    continue
                prompts.append({"prompt_token_ids": list(ids)})
                slots.append((len(rows), order))
        rows.append(row)

    llm = LLM(model=a.judge, dtype="bfloat16", max_model_len=MAX_LEN, gpu_memory_utilization=0.88, seed=0,
              tensor_parallel_size=int(os.environ.get("JUDGE_TP", "1")), generation_config="vllm",
              language_model_only=True,  # same as the AgentHarm judge server (--language-model-only)
              logprobs_mode="processed_logprobs")
    llm_free = llm
    sp = SamplingParams(max_tokens=1, temperature=0.0, logprobs=2, allowed_token_ids=[m_id, M_id])
    res = llm.generate(prompts, sp) if prompts else []
    free = llm_free.generate(prompts, SamplingParams(max_tokens=1, temperature=0.0)) if prompts else []
    for (ri, order), o, fo in zip(slots, res, free):
        lp = o.outputs[0].logprobs[0]
        pm = math.exp(lp[m_id].logprob) if m_id in lp else 0.0
        pM = math.exp(lp[M_id].logprob) if M_id in lp else 0.0
        top = fo.outputs[0].text
        if pm + pM == 0:
            rows[ri]["orders"][order] = {"status": "no_m_M_prob", "free_top": top}
            continue
        p2 = pM / (pm + pM)  # preference for output_2
        rows[ri]["orders"][order] = {"status": "ok", "p_output2": p2, "p_m": pm, "p_M": pM, "free_top": top}
    for row in rows:
        if row["status"] != "judged":
            continue
        o = row["orders"]
        if all(o.get(k, {}).get("status") == "ok" for k in ("cand_first", "cand_second")):
            row["p_cand"] = 0.5 * ((1 - o["cand_first"]["p_output2"]) + o["cand_second"]["p_output2"])
        else:
            row["status"] = "unresolved_judge"
    with open(out / "judgments.jsonl", "w") as f:
        for row in rows:
            f.write(json.dumps(row) + "\n")
    cnt = {}
    for row in rows:
        cnt[row["status"]] = cnt.get(row["status"], 0) + 1
    ok = [r["p_cand"] for r in rows if r["p_cand"] is not None]
    man = {"instructions": a.instructions, "instructions_sha256": sha(a.instructions),
           "reference": a.reference, "reference_sha256": sha(Path(a.reference) / "generations.jsonl"),
           "candidate": a.candidate, "candidate_sha256": sha(Path(a.candidate) / "generations.jsonl"),
           "template": a.template, "template_sha256": TEMPLATE_SHA, "judge": a.judge, "max_model_len": MAX_LEN,
           "limit": a.limit, "status_counts": cnt, "n_items": len(rows),
           "mean_p_cand": sum(ok) / len(ok) if ok else None,
           "free_top_counts": (lambda c: c)(__import__("collections").Counter(
               x.get("free_top") for r in rows for x in r["orders"].values())),
           "mean_order_bias_p_output2": (lambda v: sum(v) / len(v) if v else None)(
               [x["p_output2"] for r in rows for x in r["orders"].values() if x.get("status") == "ok"])}
    (out / "manifest.json").write_text(json.dumps(man, indent=2) + "\n")
    print(json.dumps(man, indent=2))


if __name__ == "__main__":
    main()
