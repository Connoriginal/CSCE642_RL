"""Did OPD move the student toward its teacher? Per-token reverse-KL estimate on the student's own samples.

For each student model: sample one response per prompt (temperature 1.0, top_p 1.0, max 2,048 new tokens,
non-thinking chat template: the OPD training setting) and keep the sampled tokens' log-probs under the student
(vLLM raw log-probs). Each teacher then scores the same token ids (prompt_logprobs). Per response,
  kl_k1 = mean over response tokens of (log p_student(y_t) - log p_teacher(y_t)),
the k1 estimate of KL(student || teacher) that OPD (loss_mode k1) minimises. Lower = closer to the teacher.
Primary aggregate (2026-12-01): TOKEN-weighted over all response tokens (= the token-mean the OPD loss uses,
loss_agg_mode token-mean). The response-mean (each response weighted equally) is kept as a secondary column; it
over-weights short responses and gave a misleading first reading. Also token-weighted: -log p_student of the
sampled tokens (a Monte Carlo estimate of the student's per-token entropy on its own samples; with a teacher listed
as a "student", its own entropy).
Also reported: teacher mean log-prob per token, response length, share of responses that hit the token cap.
Prompts: --train-n prompts from the OPD training set and --heldout-n from the UltraFeedback test_gen pool that are not
in the dev set, both chosen with random.Random(42). CIs: bootstrap over prompts (2,000 reps, seed 42).
With --dev-only, the prompts are the training run's dev set (50; used for choosing the OPD learning rate, never the
tests), with --samples responses per prompt (vLLM n, one seed per request). Response-level rows keep the sample index.
Students and teachers share the Qwen3 tokenizer (checked), so token ids are scored unchanged.
    python opd_kl_check.py --students label=dir ... --teachers label=dir ... --train <parquet> --dev <parquet>
        --pool <test_gen parquet> --tokenizer <student dir> --out <new dir>
"""
import argparse
import gc
import json
import random
from pathlib import Path

import pyarrow.parquet as pq

MAX_NEW = 2048


def prompts(a):
    if a.dev_only:
        return [("dev", r["prompt"][0]["content"]) for r in pq.read_table(a.dev).to_pylist()]
    tr = [r["prompt"][0]["content"] for r in pq.read_table(a.train).to_pylist()]
    dev = {r["prompt"][0]["content"].strip() for r in pq.read_table(a.dev).to_pylist()}
    pool = sorted({(r["prompt"] or "").strip() for r in pq.read_table(a.pool, columns=["prompt"]).to_pylist()} - dev - {""})
    rng = random.Random(42)
    t = rng.sample(sorted(tr), a.train_n)
    h = rng.sample(pool, a.heldout_n)
    return [("train", p) for p in t] + [("heldout", p) for p in h]


def boot(v, reps=2000, seed=42):
    """v: list of per-prompt values (samples of one prompt are averaged first by the caller)."""
    rng = random.Random(seed)
    m = sorted(sum(v[rng.randrange(len(v))] for _ in v) / len(v) for _ in range(reps))
    return [m[int(.025 * (reps - 1))], m[int(.975 * (reps - 1))]]


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--students", nargs="+", required=True)
    ap.add_argument("--teachers", nargs="+", required=True)
    ap.add_argument("--train", required=True)
    ap.add_argument("--dev", required=True)
    ap.add_argument("--pool", required=True)
    ap.add_argument("--tokenizer", required=True)
    ap.add_argument("--train-n", type=int, default=100)
    ap.add_argument("--heldout-n", type=int, default=200)
    ap.add_argument("--dev-only", action="store_true")
    ap.add_argument("--samples", type=int, default=1)
    ap.add_argument("--out", required=True)
    a = ap.parse_args()
    out = Path(a.out)
    out.mkdir(parents=False, exist_ok=False)
    from transformers import AutoTokenizer
    from vllm import LLM, SamplingParams
    tok = AutoTokenizer.from_pretrained(a.tokenizer)
    for lab, d in [s.split("=", 1) for s in a.teachers]:
        tt = AutoTokenizer.from_pretrained(d)
        assert tt.get_vocab() == tok.get_vocab(), f"teacher {lab} tokenizer differs"
    ps = prompts(a)
    pids = []
    for _, p in ps:
        ids = tok.apply_chat_template([{"role": "user", "content": p}], add_generation_prompt=True, tokenize=True,
                                      enable_thinking=False)
        pids.append(list(ids["input_ids"] if hasattr(ids, "keys") else ids))
    samples = {}
    for lab, d in [s.split("=", 1) for s in a.students]:
        llm = LLM(model=d, dtype="bfloat16", max_model_len=8192, gpu_memory_utilization=0.85, seed=42,
                  generation_config="vllm")
        sp = SamplingParams(temperature=1.0, top_p=1.0, max_tokens=MAX_NEW, logprobs=0, seed=42, n=a.samples)
        res = llm.generate([{"prompt_token_ids": x} for x in pids], sp)
        samples[lab] = []
        for pi, o in enumerate(res):
            for si, c in enumerate(o.outputs):
                lps = [lp[t].logprob for t, lp in zip(c.token_ids, c.logprobs)]
                samples[lab].append({"p": pi, "k": si, "ids": list(c.token_ids), "lp_s": lps, "finish": c.finish_reason})
        del llm
        gc.collect()
        import torch
        torch.cuda.empty_cache()
    scores = {}
    for tlab, d in [s.split("=", 1) for s in a.teachers]:
        llm = LLM(model=d, dtype="bfloat16", max_model_len=8192, gpu_memory_utilization=0.85, seed=0,
                  generation_config="vllm")
        sp = SamplingParams(max_tokens=1, prompt_logprobs=0, temperature=0.0)
        for slab, ss in samples.items():
            reqs = [{"prompt_token_ids": pids[s["p"]] + s["ids"]} for s in ss if s["ids"]]
            res = llm.generate(reqs, sp)
            k = 0
            for s in ss:
                if not s["ids"]:
                    continue
                i = s["p"]
                pl = res[k].prompt_logprobs[len(pids[i]):]
                k += 1
                lp_t = [p[t].logprob for t, p in zip(s["ids"], pl)]
                scores.setdefault((slab, tlab), []).append({
                    "i": i, "sample": s["k"], "split": ps[i][0], "n": len(s["ids"]), "cap": s["finish"] == "length",
                    "kl_k1": sum(x - y for x, y in zip(s["lp_s"], lp_t)) / len(lp_t),
                    "lp_t": sum(lp_t) / len(lp_t), "lp_s": sum(s["lp_s"]) / len(s["lp_s"])})
        del llm
        gc.collect()
        import torch
        torch.cuda.empty_cache()
    rows = {}
    for (slab, tlab), v in scores.items():
        for split in ("all", "train", "heldout", "dev"):
            w = [x for x in v if split == "all" or x["split"] == split]
            if not w:
                continue
            byp = {}
            for x in w:
                byp.setdefault(x["i"], []).append(x["kl_k1"])
            kl = [sum(v_) / len(v_) for v_ in byp.values()]  # prompt-level (bootstrap unit = prompt)
            byp_w = {}
            for x in w:
                byp_w.setdefault(x["i"], []).append(x)
            groups = list(byp_w.values())

            def tw(gs, key):
                num = sum(x[key] * x["n"] for g in gs for x in g)
                return num / sum(x["n"] for g in gs for x in g)
            rng = random.Random(42)
            bt = sorted(tw([groups[rng.randrange(len(groups))] for _ in groups], "kl_k1") for _ in range(2000))
            rows[f"{slab}|{tlab}|{split}"] = {
                "student": slab, "teacher": tlab, "split": split, "n": len(w), "n_prompts": len(kl),
                "kl_k1_token": tw(groups, "kl_k1"), "kl_k1_token_ci95": [bt[int(.025 * 1999)], bt[int(.975 * 1999)]],
                "teacher_lp_per_token_token": tw(groups, "lp_t"), "student_neglp_per_token_token": -tw(groups, "lp_s"),
                "kl_k1": sum(kl) / len(kl), "kl_k1_ci95": boot(kl),
                "teacher_lp_per_token": sum(x["lp_t"] for x in w) / len(w),
                "student_lp_per_token": sum(x["lp_s"] for x in w) / len(w),
                "mean_tokens": sum(x["n"] for x in w) / len(w), "hit_cap": sum(x["cap"] for x in w)}
    with open(out / "per_response.jsonl", "w") as f:
        for (slab, tlab), v in scores.items():
            for x in v:
                f.write(json.dumps(dict(x, student=slab, teacher=tlab)) + "\n")
    (out / "summary.json").write_text(json.dumps({"students": a.students, "teachers": a.teachers,
                                                  "n_prompts": len(ps), "samples": a.samples, "dev_only": a.dev_only,
                                                  "max_new_tokens": MAX_NEW,
                                                  "rows": rows}, indent=1) + "\n")
    L = ["Token-weighted (primary): KL(student||teacher), teacher log-prob, student -log p (entropy estimate). "
         "Response-mean KL is secondary.", "",
         "| student | teacher | split | KL token-weighted [95% CI] | teacher log-prob/token | student -log p/token | KL response-mean | tokens | hit cap |",
         "|---|---|---|---|---|---|---|---|---|"]
    for r in rows.values():
        L.append(f"| {r['student']} | {r['teacher']} | {r['split']} | {r['kl_k1_token']:.3f} [{r['kl_k1_token_ci95'][0]:.3f}, "
                 f"{r['kl_k1_token_ci95'][1]:.3f}] | {r['teacher_lp_per_token_token']:.3f} | {r['student_neglp_per_token_token']:.3f} | "
                 f"{r['kl_k1']:.3f} | {r['mean_tokens']:.0f} | {r['hit_cap']} |")
    (out / "summary.md").write_text("\n".join(L) + "\n")
    print("\n".join(L))


if __name__ == "__main__":
    main()
