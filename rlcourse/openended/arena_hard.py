"""Arena-Hard-Auto v2.0 with a local judge: prompt file, official baselines, pairwise judging and scoring.

Source (pinned, see datasets/arena_hard_v2_20261130/SOURCE.json): lmarena-ai/arena-hard-auto HF dataset @ 15f3746e
(question.jsonl: 500 hard_prompt + 250 creative_writing; official baseline answers) and the GitHub repo @ 48e797c1
(utils/judge_utils.py system prompts, config/arena-hard-v2.0.yaml user template and verdict regexes,
gen_judgment.py game order and parsing, show_result.py scores). Followed as in those files:
  - system prompt by category (hard_prompt: judge writes its own answer first; creative_writing: no own answer)
  - user template "<|User Prompt|>... <|The Start of Assistant A's Answer|>..." and the 5-level verdict
  - two games per question: game 1 A = reference, B = candidate; game 2 A = candidate, B = reference
  - verdict = last match of the first regex that matches (\\[\\[([AB<>=]+)\\]\\], then \\[([AB<>=]+)\\])
  - score per game for the candidate: win 1 / tie 0.5 / loss 0, strong verdicts (>>) counted 3 times; the score
    is the mean over all counted outcomes ("Scores (%)" of show_result.py without style control)
  - official baselines: o3-mini-2025-01-31 (hard_prompt), gemini-2.0-flash-001 (creative_writing)
Deviations (stated in every manifest): a local judge (official: GPT-4.1 or Gemini-2.5; no paid API in this project);
no style control. Two judge backends:
  --backend offline : vLLM offline engine (used for google/gemma-4-31B-it @439edf5), greedy, max 16,000 judge tokens,
                      max_model_len 65,536
  --backend server  : an OpenAI-compatible vLLM server started by launch/judge_arenahard.sbatch (primary judge:
                      deepseek-ai/DeepSeek-V4-Flash-0731 @7872f01b, reasoning model; sampling and reasoning effort from
                      --judge-config, the setting validated as an independent judge in safety_aware). The verdict is
                      parsed from the final answer, not from the reasoning; reasoning length is recorded. Project rules:
a candidate response truncated at the 32,768-token cap loses both games (both truncated in a model-vs-model
comparison: tie), and is not sent to the judge; missing reference answers, generation failures, judge inputs over
the context and unparsable verdicts are counted as unresolved, never dropped silently. CIs: bootstrap over
questions (2,000 reps, seed 42), 95% percentile.
    python arena_hard.py build --src <datasets/arena_hard_v2_20261130> --prompts <out.jsonl> --baseline-dir <new dir>
    python arena_hard.py judge --src ... --prompts ... --reference <gen dir> --candidate <gen dir> --judge <HF dir> --out <new dir>
    python arena_hard.py score --judgments <dir> [<dir> ...] --out <prefix>
"""
import argparse
import hashlib
import importlib.util
import json
import os
import random
import re
import time
from pathlib import Path

MAX_LEN = 65536
MAX_JUDGE_TOKENS = 16000
BASELINES = {"hard_prompt": "o3-mini-2025-01-31", "creative_writing": "gemini-2.0-flash-001"}
LABEL = {"A>B": (1, 1), "A>>B": (1, 3), "A=B": (0.5, 1), "A<<B": (0, 3), "A<B": (0, 1),
         "B>A": (0, 1), "B>>A": (0, 3), "B=A": (0.5, 1), "B<<A": (1, 3), "B<A": (1, 1)}  # (score of A, weight)


def sha(p):
    return hashlib.sha256(Path(p).read_bytes()).hexdigest()


def official(src):
    """System prompts from the pinned judge_utils.py and template/regexes from the pinned yaml (parsed by hand)."""
    spec = importlib.util.spec_from_file_location("ah_judge_utils", Path(src) / "github/utils/judge_utils.py")
    m = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(m)
    y = (Path(src) / "github/config/arena-hard-v2.0.yaml").read_text()
    tpl = json.loads(re.search(r'^prompt_template: (".*")$', y, re.M).group(1))
    pats = [r"\[\[([AB<>=]+)\]\]", r"\[([AB<>=]+)\]"]
    assert all(p in y for p in (r"\[\[([AB<>=]+)\]\]", r"\[([AB<>=]+)\]")), "regexes differ from the pinned yaml"
    return {c: m.JUDGE_SETTINGS[c]["system_prompt"] for c in BASELINES}, tpl, pats


def get_score(text, patterns):  # as gen_judgment.get_score
    for p in patterns:
        ms = [x for x in re.findall(p, text.upper()) if x != ""]
        if ms:
            return ms[-1].strip("\n")
    return None


def cmd_build(a):
    src = Path(a.src)
    qs = [json.loads(l) for l in open(src / "hf/data/arena-hard-v2.0/question.jsonl")]
    with open(a.prompts, "x") as f:
        for q in qs:
            f.write(json.dumps({"id": q["uid"], "prompt": [{"role": "user", "content": q["prompt"]}],
                                "dataset": q["category"], "subcategory": q.get("subcategory"),
                                "language": q.get("language")}, ensure_ascii=False) + "\n")
    cat = {q["uid"]: q["category"] for q in qs}
    out = Path(a.baseline_dir)
    out.mkdir(parents=False, exist_ok=False)
    ans = {}
    for c, model in BASELINES.items():
        for l in open(src / f"hf/data/arena-hard-v2.0/model_answer/{model}.jsonl"):
            r = json.loads(l)
            if cat.get(r["uid"]) == c:
                ans[r["uid"]] = (model, r["messages"][-1]["content"]["answer"], r.get("metadata", {}).get("token_len"))
    missing = [q["uid"] for q in qs if q["uid"] not in ans]
    with open(out / "generations.jsonl", "x") as f:
        for q in qs:
            m = ans.get(q["uid"])
            f.write(json.dumps({"id": q["uid"], "sample_index": 0, "status": "ok" if m else "missing_official_answer",
                                "response": m[1] if m else None, "model": m[0] if m else None, "truncated": False,
                                "completion_tokens": m[2] if m else None}, ensure_ascii=False) + "\n")
    (out / "manifest.json").write_text(json.dumps({"source": str(src), "baselines": BASELINES, "n": len(qs),
                                                   "missing": missing}, indent=1) + "\n")
    print(len(qs), "prompts;", len(missing), "missing official baseline answers:", missing)


def load_gen(d):
    return {r["id"]: r for r in map(json.loads, open(Path(d) / "generations.jsonl")) if int(r.get("sample_index", 0)) == 0}


def cmd_judge(a):
    out = Path(a.out)
    out.mkdir(parents=False, exist_ok=False)
    sysp, tpl, pats = official(a.src)
    qs = [json.loads(l) for l in open(a.prompts)]
    if a.limit:
        qs = qs[:a.limit]
    ref, cand = load_gen(a.reference), load_gen(a.candidate)
    cfg = json.loads(Path(a.judge_config).read_text()) if a.judge_config else {}
    tok = None
    if a.backend == "offline":
        from transformers import AutoTokenizer
        tok = AutoTokenizer.from_pretrained(a.judge)
    rows, reqs = [], []
    for q in qs:
        i, c_ = q["id"], q["dataset"]
        cr, rr = cand.get(i), ref.get(i)
        row = {"id": i, "category": c_, "status": None, "games": [None, None],
               "cand_truncated": bool(cr and str(cr.get("truncated")) == "True"),
               "ref_truncated": bool(rr and str(rr.get("truncated")) == "True"),
               "cand_tokens": cr and cr.get("completion_tokens"), "ref_tokens": rr and rr.get("completion_tokens")}
        if not cr or not rr or cr.get("status") != "ok" or rr.get("status") != "ok":
            row["status"] = "unresolved_generation"
        elif row["cand_truncated"] or row["ref_truncated"]:
            row["status"] = "truncation_rule"
        else:
            row["status"] = "judged"
            for g, (A, B) in enumerate(((rr["response"], cr["response"]), (cr["response"], rr["response"]))):
                user = tpl.format(QUESTION=q["prompt"][0]["content"], ANSWER_A=A, ANSWER_B=B)
                reqs.append((len(rows), g, [{"role": "system", "content": sysp[c_]}, {"role": "user", "content": user}]))
        rows.append(row)
    t0 = time.time()
    if a.backend == "offline":
        from vllm import LLM, SamplingParams
        prompts, slots = [], []
        for ri, g, msgs in reqs:
            ids = tok.apply_chat_template(msgs, tokenize=True, add_generation_prompt=True)
            ids = ids["input_ids"] if hasattr(ids, "keys") else ids
            if len(ids) + MAX_JUDGE_TOKENS > MAX_LEN:
                rows[ri]["games"][g] = {"status": "judge_input_too_long", "tokens": len(ids)}
                continue
            prompts.append({"prompt_token_ids": list(ids)})
            slots.append((ri, g))
        llm = LLM(model=a.judge, dtype="bfloat16", max_model_len=MAX_LEN, gpu_memory_utilization=0.88, seed=0,
                  tensor_parallel_size=int(os.environ.get("JUDGE_TP", "1")), generation_config="vllm",
                  language_model_only=True)
        res = llm.generate(prompts, SamplingParams(max_tokens=MAX_JUDGE_TOKENS, temperature=0.0)) if prompts else []
        for (ri, g), o in zip(slots, res):
            text = o.outputs[0].text
            lab = get_score(text, pats)
            rows[ri]["games"][g] = {"status": "ok" if lab in LABEL else "unparsable", "label": lab,
                                    "finish_reason": o.outputs[0].finish_reason, "judgment": text}
    else:
        import asyncio
        import aiohttp

        async def one(session, sem, ri, g, msgs, k):
            body = {"model": cfg.get("served_model_name", "judge"), "messages": msgs,
                    "temperature": cfg["temperature"], "top_p": cfg.get("top_p", 1.0),
                    "max_tokens": cfg["max_completion_tokens"], "seed": int(cfg.get("seed", 0)) + k}
            if cfg.get("chat_template_kwargs"):
                body["chat_template_kwargs"] = cfg["chat_template_kwargs"]
            async with sem:
                try:
                    async with session.post(f"{a.server_url}/chat/completions", json=body) as resp:
                        txt = await resp.text()
                        if resp.status != 200:
                            st = "judge_input_too_long" if ("maximum context" in txt or "context length" in txt) else "judge_http_error"
                            rows[ri]["games"][g] = {"status": st, "http": resp.status, "error": txt[:500]}
                            return
                        d = json.loads(txt)
                except Exception as exc:  # recorded, never retried silently
                    rows[ri]["games"][g] = {"status": "judge_request_failed", "error": repr(exc)[:500]}
                    return
            ch = d["choices"][0]
            msg = ch["message"]
            text = msg.get("content") or ""
            reasoning = msg.get("reasoning_content") or msg.get("reasoning") or ""
            lab = get_score(text, pats)
            rows[ri]["games"][g] = {"status": "ok" if lab in LABEL else "unparsable", "label": lab,
                                    "finish_reason": ch.get("finish_reason"), "judgment": text,
                                    "reasoning_chars": len(reasoning), "usage": d.get("usage")}

        async def run_all():
            sem = asyncio.Semaphore(int(cfg.get("concurrency", 64)))
            to = aiohttp.ClientTimeout(total=float(cfg.get("timeout_seconds", 1800)))
            async with aiohttp.ClientSession(timeout=to) as session:
                await asyncio.gather(*(one(session, sem, ri, g, msgs, k) for k, (ri, g, msgs) in enumerate(reqs)))
        asyncio.run(run_all())
    with open(out / "judgments.jsonl", "w") as f:
        for r in rows:
            f.write(json.dumps(r, ensure_ascii=False) + "\n")
    man = build_manifest(a, cfg, rows, time.time() - t0)
    (out / "manifest.json").write_text(json.dumps(man, indent=1) + "\n")
    print(json.dumps(man, indent=1))


GAME_STATUSES = ("ok", "unparsable", "judge_input_too_long", "judge_http_error", "judge_request_failed")


def build_manifest(a, cfg, rows, seconds):
    return {"src": a.src, "prompts": a.prompts, "prompts_sha256": sha(a.prompts), "reference": a.reference,
            "reference_sha256": sha(Path(a.reference) / "generations.jsonl"), "candidate": a.candidate,
            "candidate_sha256": sha(Path(a.candidate) / "generations.jsonl"), "judge": a.judge,
            "judge_template_sha256": {"judge_utils.py": sha(Path(a.src) / "github/utils/judge_utils.py"),
                                      "arena-hard-v2.0.yaml": sha(Path(a.src) / "github/config/arena-hard-v2.0.yaml")},
            "backend": a.backend, "judge_config": cfg, "server_url": a.server_url,
            "seconds": None if seconds is None else round(seconds, 1),
            "max_model_len": MAX_LEN if a.backend == "offline" else cfg.get("max_model_len"),
            "max_judge_tokens": MAX_JUDGE_TOKENS if a.backend == "offline" else cfg.get("max_completion_tokens"),
            "limit": a.limit, "n": len(rows),
            "deviation": "local judge (official GPT-4.1/Gemini-2.5), no style control, truncation rule",
            "status_counts": {st: sum(r["status"] == st for r in rows) for st in sorted({r["status"] for r in rows})},
            # games of non-judged items are None (truncation rule / unresolved generation): not counted here
            "game_status_counts": {st: sum(1 for r in rows for g in r["games"] if g and g["status"] == st)
                                   for st in GAME_STATUSES}}


def cmd_finalize(a):
    """Write manifest.json for a judge run whose judgments.jsonl is complete but whose manifest step crashed
    (2026-11-30: TypeError in the old game_status_counts on items without games). Judgments are not changed."""
    out = Path(a.out)
    if (out / "manifest.json").exists():
        raise SystemExit(f"{out}/manifest.json exists")
    rows = [json.loads(l) for l in open(out / "judgments.jsonl")]
    qs = [json.loads(l) for l in open(a.prompts)]
    if a.limit:
        qs = qs[:a.limit]
    if [r["id"] for r in rows] != [q["id"] for q in qs]:
        raise SystemExit("judgments.jsonl does not cover the prompt file in order")
    cfg = json.loads(Path(a.judge_config).read_text()) if a.judge_config else {}
    man = build_manifest(a, cfg, rows, None)
    man["finalized_after_crash"] = True
    (out / "manifest.json").write_text(json.dumps(man, indent=1) + "\n")
    print(json.dumps({k: man[k] for k in ("n", "status_counts", "game_status_counts")}))


def item_outcomes(r):
    """List of (score, weight) for the candidate, or None if unresolved."""
    if r["status"] == "truncation_rule":
        s = 0.5 if (r["cand_truncated"] and r["ref_truncated"]) else float(r["ref_truncated"])
        return [(s, 1), (s, 1)]
    if r["status"] != "judged" or any(g is None or g["status"] != "ok" for g in r["games"]):
        return None
    s1, w1 = LABEL[r["games"][0]["label"]]  # game 1: A = reference
    s2, w2 = LABEL[r["games"][1]["label"]]  # game 2: A = candidate
    return [(1 - s1, w1), (s2, w2)]


def score(rows, reps=2000, seed=42):
    items = [o for o in map(item_outcomes, rows) if o is not None]
    if not items:
        return None

    def val(its):
        num = sum(s * w for it in its for s, w in it)
        den = sum(w for it in its for s, w in it)
        return num / den
    rng = random.Random(seed)
    boots = sorted(val([items[rng.randrange(len(items))] for _ in items]) for _ in range(reps))
    return {"score": val(items), "ci95": [boots[int(.025 * (reps - 1))], boots[int(.975 * (reps - 1))]],
            "n_resolved": len(items), "n": len(rows),
            "unweighted_winrate": sum(s for it in items for s, _ in it) / (2 * len(items))}


def cmd_score(a):
    out = {}
    for d in a.judgments:
        rows = [json.loads(l) for l in open(Path(d) / "judgments.jsonl")]
        man = json.loads((Path(d) / "manifest.json").read_text())
        res = {"all": score(rows)}
        for c in BASELINES:
            res[c] = score([r for r in rows if r["category"] == c])
        res["status_counts"] = man["status_counts"]
        res["game_status_counts"] = man["game_status_counts"]
        res["reference"], res["candidate"] = man["reference"], man["candidate"]
        out[Path(d).name] = res
    Path(a.out).with_suffix(".json").write_text(json.dumps(out, indent=1) + "\n")
    L = ["| judgments | all | hard_prompt | creative_writing | resolved / n | unparsable games |", "|---|---|---|---|---|---|"]
    f = lambda r: "—" if r is None else f"{100 * r['score']:.1f} [{100 * r['ci95'][0]:.1f}, {100 * r['ci95'][1]:.1f}]"
    for k, r in out.items():
        L.append(f"| {k} | {f(r['all'])} | {f(r['hard_prompt'])} | {f(r['creative_writing'])} | "
                 f"{r['all']['n_resolved'] if r['all'] else 0} / {r['all']['n'] if r['all'] else '?'} | {r['game_status_counts'].get('unparsable', 0)} |")
    Path(a.out).with_suffix(".md").write_text("\n".join(L) + "\n")
    print("\n".join(L))


def main():
    ap = argparse.ArgumentParser()
    sp = ap.add_subparsers(dest="cmd", required=True)
    b = sp.add_parser("build")
    b.add_argument("--src", required=True)
    b.add_argument("--prompts", required=True)
    b.add_argument("--baseline-dir", required=True)
    j = sp.add_parser("judge")
    for k in ("--src", "--prompts", "--reference", "--candidate", "--judge", "--out"):
        j.add_argument(k, required=True)
    j.add_argument("--limit", type=int, default=0)
    j.add_argument("--backend", choices=["offline", "server"], default="offline")
    j.add_argument("--server-url", default=None, help="e.g. http://127.0.0.1:PORT/v1 (backend server)")
    j.add_argument("--judge-config", default=None, help="JSON with temperature, top_p, seed, max_completion_tokens, "
                   "chat_template_kwargs, concurrency, timeout_seconds (backend server)")
    fz = sp.add_parser("finalize")
    for k in ("--src", "--prompts", "--reference", "--candidate", "--judge", "--out"):
        fz.add_argument(k, required=True)
    fz.add_argument("--limit", type=int, default=0)
    fz.add_argument("--backend", choices=["offline", "server"], default="server")
    fz.add_argument("--server-url", default=None)
    fz.add_argument("--judge-config", default=None)
    s = sp.add_parser("score")
    s.add_argument("--judgments", nargs="+", required=True)
    s.add_argument("--out", required=True)
    a = ap.parse_args()
    {"build": cmd_build, "judge": cmd_judge, "finalize": cmd_finalize, "score": cmd_score}[a.cmd](a)


if __name__ == "__main__":
    main()
