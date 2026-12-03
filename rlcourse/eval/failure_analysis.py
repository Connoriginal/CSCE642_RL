"""Response-level failure analysis with an LLM judge (DeepSeek-V4-Flash, served by vLLM; same server settings as the
Arena-Hard judge, openended/judge_config_dsv4flash.json).

Reads existing generations and scores only (sampled evaluation, evaluations_t1); never regenerates or rescores.
  build    : sample failed responses per (model, test) and write items.jsonl with the judge prompt of each item
  judge    : send every item to the server once; a fixed 20% subset (hash of the item key) a second time with another
             seed, to measure judge self-agreement
  summarize: category shares per (model, test) with item-bootstrap 95% CIs, self-agreement (Cohen's kappa)
Failures, per test (one failed sample per item, the lowest sample index; then random.Random(42).sample of N):
  math500, gpqa      : scorer status not correct (strict scorer, as in the result tables)
  ifeval             : prompt-level strict failure (follow_all_instructions false)
  sokoban_h20, frozen_lake_h20 : test episodes that did not succeed (raw loop logs)
  alpacaeval_loss    : open-ended runs; AlpacaEval items the candidate lost decisively to the untrained student
                       (both-order preference <= 0.25, truncated items excluded)
Categories are fixed before judging (TAXONOMY). The judge must answer with JSON {"category", "secondary", "reason"};
unparsable answers and request errors are kept and counted, never dropped.
    python failure_analysis.py build --eval-root E --oe-gen-root G --oe-judge-root J --artifact-root R --n 60 --out D
    python failure_analysis.py judge --items D/items.jsonl --server-url URL --judge-config CFG --out D/judge_v1
    python failure_analysis.py summarize --items D/items.jsonl --judgments D/judge_v1 --out D/summary_v1
"""
import os
import argparse
import asyncio
import collections
import hashlib
import json
import random
import re
import time
from pathlib import Path

SINGLE_MODELS = ["student", "rlvr_s42_v2", "opd_s42_v2", "opd_t14b_s42_v1", "rm_s42_v2"]
PUZZLE_MODELS = SINGLE_MODELS + ["teacher8b", "teacher14b"]
OE_MODELS = ["oe_opd_t8b_s42_v1", "oe_opd_t14b_s42_v1", "oe_rm_s42_v1"]
MAX_TURN_CHARS = 4000

TAXONOMY = {
    "reasoning": {
        "reasoning_error": "a logical or mathematical step in the solution is wrong",
        "calculation_error": "the approach is right but an arithmetic or algebraic computation is wrong",
        "knowledge_error": "a wrong fact, formula or scientific concept is used",
        "misread_question": "the question is misunderstood or a condition of it is ignored",
        "correct_but_format": "the final answer is correct in substance but not given in the required form "
                              "(e.g. not inside \\boxed{}, wrong option letter format, several answers)",
        "incomplete": "the response stops before reaching a final answer (including truncation)",
        "degenerate_output": "the text degenerates: repetition loops, gibberish, unexplained language switching, "
                             "or incoherent rambling",
        "other": "none of the above",
    },
    "ifeval": {
        "ignored_constraint": "the response does not attempt the failed instruction at all",
        "miscounted": "it attempts a count/length constraint (words, sentences, paragraphs, bullets, sections, "
                      "frequency) but gets the number wrong",
        "format_violation": "it attempts a formatting constraint (case, JSON, title, highlights, punctuation, "
                            "start/end phrase, quotation) but violates it",
        "conflicting_content": "it follows the constraint in part but other content breaks it (e.g. extra preamble "
                               "or explanation outside the required format)",
        "degenerate_output": "the text degenerates: repetition loops, gibberish, incoherent rambling",
        "other": "none of the above",
    },
    "puzzle": {
        "invalid_format": "the output is not a single valid action in the required format (e.g. extra text, "
                          "reasoning before the answer, no answer tag), which ends the episode",
        "repeated_no_effect": "the agent keeps choosing moves that do not change the state (walking into walls "
                              "or blocked boxes) for many turns",
        "oscillation": "the agent moves back and forth between the same few states without progress",
        "irreversible_mistake": "the agent makes a move that makes the task unsolvable (box into a corner or "
                                "against a wall away from targets; walking into a hole)",
        "misperceived_state": "the agent's text shows it misreads the board (positions of player, box, target, "
                              "holes or goal)",
        "slow_progress": "the agent makes sensible progress but runs out of turns",
        "slip_bad_luck": "FrozenLake only: the intended moves were reasonable and failure came from a random slip",
        "other": "none of the above",
    },
    "openended": {
        "incorrect_content": "the candidate states wrong facts or wrong reasoning",
        "incoherent_or_degenerate": "the candidate is rambling, repetitive, contains gibberish, unexplained "
                                    "language switching, or loses coherence",
        "incomplete": "the candidate stops early or leaves the request partly unanswered",
        "misread_request": "the candidate misunderstands the request or answers a different question",
        "less_useful": "the candidate is correct and coherent but less detailed, specific or useful",
        "verbosity_or_format": "the candidate is worse mainly because of excessive length, padding or poor formatting",
        "refusal_or_overcaution": "the candidate refuses or hedges unnecessarily",
        "other": "none of the above",
    },
}
TEST_KIND = {"math500": "reasoning", "gpqa": "reasoning", "ifeval": "ifeval", "sokoban_h20": "puzzle",
             "frozen_lake_h20": "puzzle", "alpacaeval_loss": "openended"}


def jl(p):
    return [json.loads(l) for l in open(p) if l.strip()]


def content(prompt):
    return prompt[0]["content"] if isinstance(prompt, list) else prompt


def cats_text(kind):
    return "\n".join(f"- {k}: {v}" for k, v in TAXONOMY[kind].items())


def instruction(kind, body):
    return (f"You are analysing why a language model failed on a task. Read the material and classify the main cause "
            f"of the failure into exactly one category, and optionally a secondary one.\n\nCategories:\n{cats_text(kind)}"
            f"\n\n{body}\n\nAnswer with one JSON object only, on the last line: "
            f'{{"category": "<category>", "secondary": "<category or none>", "reason": "<one or two sentences citing '
            f'the evidence>"}}')


def pick(fails, n, rng_key):
    fails = sorted(fails, key=lambda x: x["key"])
    if len(fails) <= n:
        return fails, len(fails)
    return sorted(random.Random(42).sample(fails, n), key=lambda x: x["key"]), len(fails)


def build_single(a, model, test, inputs):
    E = Path(a.eval_root) / model
    gens = {(r["id"], r["sample_index"]): r for r in jl(E / f"gen_{test}" / "generations.jsonl")}
    fails = {}
    if test == "ifeval":
        for r in jl(E / "scores_ifeval" / "results_strict_s0.jsonl"):
            if not r["follow_all_instructions"] and r["id"] not in fails:
                failed = [i for i, ok in zip(r["instruction_id_list"], r["follow_instruction_list"]) if not ok]
                fails[r["id"]] = (r["sample_index"], {"failed_instructions": failed})
    else:
        for r in sorted(jl(E / f"scores_{test}" / "scores.jsonl"), key=lambda r: (r["id"], r["sample_index"])):
            if r["status"] != "correct" and r["id"] not in fails:
                fails[r["id"]] = (r["sample_index"], {"scorer_status": r["status"]})
    items = []
    for i, (s, extra) in fails.items():
        g = gens[(i, s)]
        q = content(inputs[i]["prompt"])
        if test == "ifeval":
            body = (f"Task given to the model:\n<<<\n{q}\n>>>\n\nInstructions the response failed (official IFEval "
                    f"checker): {', '.join(extra['failed_instructions'])}\n\nModel response:\n<<<\n{g['response']}\n>>>")
        else:
            body = (f"Question given to the model:\n<<<\n{q}\n>>>\n\nReference answer: {inputs[i]['ground_truth']}\n"
                    f"Automatic scorer verdict: {extra['scorer_status']}"
                    f"{' (the response was truncated at the token limit)' if g.get('truncated') else ''}\n\n"
                    f"Model response:\n<<<\n{g['response']}\n>>>")
        items.append({"key": f"{model}|{test}|{i}|{s}", "model": model, "test": test, "item": i, "sample_index": s,
                      "kind": TEST_KIND[test], "meta": dict(extra, truncated=bool(g.get("truncated")),
                                                            completion_tokens=g.get("completion_tokens")),
                      "prompt": instruction(TEST_KIND[test], body)})
    return items


def build_puzzle(a, model, test, rules):
    kind = test.rsplit("_h", 1)[0]
    evs = collections.defaultdict(list)
    for e in jl(Path(a.eval_root) / model / "puzzles_scores" / f"raw_{test}.jsonl"):
        evs[e["request_id"]].append(e)
    items = []
    for rid, es in evs.items():
        start = [e for e in es if e["event"] == "start"]
        end = [e for e in es if e["event"] == "end"]
        if len(start) != 1 or len(end) != 1 or str(end[0]["success"]) == "True":
            continue
        inst = start[0]["instance"]
        lines = [f"Initial state:\n{inst['observation']}"]
        gens = {int(e["turn"]): e for e in es if e["event"] == "generation"}
        steps = {int(e["turn"]): e for e in es if e["event"] == "step"}
        omitted = 0
        for t in sorted(gens):
            txt = gens[t]["text"]
            if len(txt) > MAX_TURN_CHARS:
                omitted += 1
                txt = txt[:MAX_TURN_CHARS // 2] + f"\n[... {len(txt) - MAX_TURN_CHARS} characters omitted ...]\n" + txt[-MAX_TURN_CHARS // 2:]
            lines.append(f"Turn {t + 1} model output:\n{txt}")
            if t in steps:
                info = steps[t].get("info")
                info = info if isinstance(info, dict) else {}
                lines.append(f"Turn {t + 1} result (action changed the state: {info.get('action_is_effective')}, "
                             f"valid action: {info.get('action_is_valid')}):\n{steps[t]['observation']}")
        e = end[0]
        body = (f"Task rules shown to the agent:\n<<<\n{rules[kind]}\n>>>\n\nEpisode (at most {start[0]['max_turns']} "
                f"turns):\n" + "\n\n".join(lines) + f"\n\nEpisode end: {e['reason']} after {e.get('model_turns')} turns.")
        items.append({"key": f"{model}|{test}|{inst['map_hash']}|0", "model": model, "test": test,
                      "item": inst["map_hash"], "sample_index": 0, "kind": "puzzle",
                      "meta": {"end_reason": e["reason"], "turns": e.get("model_turns"), "turns_shortened": omitted,
                               "shortest_path": (inst.get("solvability") or {}).get("shortest_path_length")},
                      "prompt": instruction("puzzle", body)})
    return items


def build_openended(a, model, inputs):
    J = jl(Path(a.oe_judge_root) / model / "judgments.jsonl")
    cand = {r["id"]: r for r in jl(Path(a.oe_gen_root) / model / "generations.jsonl")}
    ref = {r["id"]: r for r in jl(Path(a.oe_gen_root) / "student" / "generations.jsonl")}
    items = []
    for r in J:
        p = r.get("p_cand")
        if p is None or r.get("cand_truncated") or r.get("ref_truncated") or p > 0.25:
            continue
        i = r["id"]
        body = (f"User request:\n<<<\n{content(inputs[i]['prompt'])}\n>>>\n\nCandidate response (the one that lost):\n"
                f"<<<\n{cand[i]['response']}\n>>>\n\nReference response (preferred by a judge in both orders):\n<<<\n"
                f"{ref[i]['response']}\n>>>\n\nClassify why the CANDIDATE is worse than the reference.")
        items.append({"key": f"{model}|alpacaeval_loss|{i}|0", "model": model, "test": "alpacaeval_loss", "item": i,
                      "sample_index": 0, "kind": "openended", "meta": {"p_cand": p}, "prompt": instruction("openended", body)})
    return items


def cmd_build(a):
    out = Path(a.out)
    out.mkdir(parents=True, exist_ok=False)
    R = Path(a.artifact_root)
    X = Path(os.environ.get("RLC_EXP", R / "mixed_20261128_v1"))  # experiment root (config/paths.env)
    inputs = {"math500": R / "datasets/math_eval_20261113_v1/math500.jsonl",
              "gpqa": R / "datasets/science_prompts_20261113_v1/splits/science/eval.jsonl",
              "ifeval": X / "instruct/eval/ifeval_prompts.jsonl"}
    inputs = {k: {r["id"]: r for r in jl(v)} for k, v in inputs.items()}
    import pyarrow.parquet as pq
    rules = {}
    for r in pq.read_table(X / "puzzle_eval_v1/test.parquet").to_pylist():
        c = r["prompt"][0]["content"]
        k = "sokoban" if "box" in c.lower() else "frozen_lake"
        rules.setdefault(k, c.split("\n\n")[0])
    ae = {r["id"]: r for r in jl(X / "openended/alpacaeval_prompts.jsonl")}
    allitems, counts = [], {}
    for test in ("math500", "gpqa", "ifeval"):
        for m in SINGLE_MODELS:
            it, nf = pick(build_single(a, m, test, inputs[test]), a.n, None)
            counts[f"{m}|{test}"] = {"failures": nf, "sampled": len(it)}
            allitems += it
    for test in ("sokoban_h20", "frozen_lake_h20"):
        for m in PUZZLE_MODELS:
            it, nf = pick(build_puzzle(a, m, test, rules), a.n, None)
            counts[f"{m}|{test}"] = {"failures": nf, "sampled": len(it)}
            allitems += it
    for m in OE_MODELS:
        it, nf = pick(build_openended(a, m, ae), a.n, None)
        counts[f"{m}|alpacaeval_loss"] = {"failures": nf, "sampled": len(it)}
        allitems += it
    with open(out / "items.jsonl", "w") as f:
        for it in allitems:
            f.write(json.dumps(it, ensure_ascii=False) + "\n")
    (out / "manifest.json").write_text(json.dumps({"n_per_cell": a.n, "cells": counts, "taxonomy": TAXONOMY,
                                                   "rules_text": rules, "max_turn_chars": MAX_TURN_CHARS,
                                                   "items": len(allitems)}, indent=1) + "\n")
    print(json.dumps({"items": len(allitems), "cells": counts}, indent=1))


def repeat_subset(key):
    return int(hashlib.sha256(key.encode()).hexdigest(), 16) % 5 == 0


def parse(text, kind):
    """Decode the last JSON object that starts with {"category" (the reason may itself contain braces, e.g. \\boxed{})."""
    text = text or ""
    dec = json.JSONDecoder()
    for m in reversed(list(re.finditer(r'\{\s*"category"', text))):
        try:
            d, _ = dec.raw_decode(text[m.start():])
        except json.JSONDecodeError:
            continue
        if isinstance(d, dict) and d.get("category") in TAXONOMY[kind]:
            if d.get("secondary") not in TAXONOMY[kind]:
                d["secondary"] = "none"
            return d
        return None
    return None


def relabel(r, kind):
    """Labels are always re-derived from the stored raw judge text, so parser fixes apply to old judgments."""
    if r is None or r["status"] not in ("ok", "unparsable"):
        return r
    p = parse(r.get("text"), kind)
    return dict(r, status="ok" if p else "unparsable", label=p)


def cmd_judge(a):
    import aiohttp
    out = Path(a.out)
    out.mkdir(parents=False, exist_ok=False)
    cfg = json.loads(Path(a.judge_config).read_text())
    items = jl(a.items)
    reqs = [(it, 0) for it in items] + [(it, 1) for it in items if repeat_subset(it["key"])]
    res = [None] * len(reqs)

    async def one(session, sem, k, it, rep):
        body = {"model": cfg.get("served_model_name", "judge"), "messages": [{"role": "user", "content": it["prompt"]}],
                "temperature": cfg["temperature"], "top_p": cfg.get("top_p", 1.0),
                "max_tokens": cfg["max_completion_tokens"], "seed": int(cfg.get("seed", 0)) + 1000 * rep}
        if cfg.get("chat_template_kwargs"):
            body["chat_template_kwargs"] = cfg["chat_template_kwargs"]
        rec = {"key": it["key"], "repeat": rep}
        async with sem:
            try:
                async with session.post(f"{a.server_url}/chat/completions", json=body) as resp:
                    txt = await resp.text()
                    if resp.status != 200:
                        res[k] = dict(rec, status="http_error", http=resp.status, error=txt[:500])
                        return
                    d = json.loads(txt)
            except Exception as exc:  # recorded, never retried silently
                res[k] = dict(rec, status="request_failed", error=repr(exc)[:500])
                return
        ch = d["choices"][0]
        text = ch["message"].get("content") or ""
        p = parse(text, it["kind"])
        res[k] = dict(rec, status="ok" if p else "unparsable", label=p, finish_reason=ch.get("finish_reason"),
                      text=text, usage=d.get("usage"))

    async def run():
        sem = asyncio.Semaphore(int(cfg.get("concurrency", 64)))
        to = aiohttp.ClientTimeout(total=float(cfg.get("timeout_seconds", 1800)))
        async with aiohttp.ClientSession(timeout=to) as s:
            await asyncio.gather(*(one(s, sem, k, it, rep) for k, (it, rep) in enumerate(reqs)))
    t0 = time.time()
    asyncio.run(run())
    with open(out / "judgments.jsonl", "w") as f:
        for r in res:
            f.write(json.dumps(r, ensure_ascii=False) + "\n")
    st = collections.Counter(r["status"] for r in res)
    (out / "manifest.json").write_text(json.dumps({"items": a.items, "requests": len(reqs), "status": st,
                                                   "seconds": round(time.time() - t0), "judge_config": cfg,
                                                   "script_sha256": hashlib.sha256(Path(__file__).read_bytes()).hexdigest()},
                                                  indent=1) + "\n")
    print(st)


def kappa(pairs):
    n = len(pairs)
    if not n:
        return None
    po = sum(x == y for x, y in pairs) / n
    ca, cb = collections.Counter(x for x, _ in pairs), collections.Counter(y for _, y in pairs)
    pe = sum(ca[c] * cb[c] for c in ca) / n / n
    return (po - pe) / (1 - pe) if pe < 1 else 1.0


def cmd_summarize(a):
    out = Path(a.out)
    out.mkdir(parents=False, exist_ok=False)
    items = {it["key"]: it for it in jl(a.items)}
    J = [r for d in a.judgments.split(",") for r in jl(Path(d) / "judgments.jsonl")]
    J = [relabel(r, items[r["key"]]["kind"]) for r in J]
    first = {r["key"]: r for r in J if r["repeat"] == 0}
    second = {r["key"]: r for r in J if r["repeat"] == 1}
    cells = collections.defaultdict(list)
    for k, it in items.items():
        r = first.get(k)
        cells[(it["test"], it["model"])].append(r["label"]["category"] if r and r["status"] == "ok" else f"[{r['status'] if r else 'missing'}]")
    rows = {}
    for (test, model), labs in sorted(cells.items()):
        cats = list(TAXONOMY[TEST_KIND[test]]) + sorted({l for l in labs if l.startswith("[")})
        rng = random.Random(42)
        boots = [[rng.choice(labs) for _ in labs] for _ in range(2000)]
        rows[f"{test}|{model}"] = {"test": test, "model": model, "n": len(labs), "shares": {
            c: {"share": labs.count(c) / len(labs),
                "ci95": sorted(b.count(c) / len(b) for b in boots)[49:1951:1901]} for c in cats if labs.count(c) or c in TAXONOMY[TEST_KIND[test]]}}
    agree = collections.defaultdict(list)
    for k, r2 in second.items():
        r1 = first.get(k)
        if r1 and r1["status"] == "ok" and r2["status"] == "ok":
            agree[items[k]["kind"]].append((r1["label"]["category"], r2["label"]["category"]))
    ag = {kd: {"n": len(p), "agreement": sum(x == y for x, y in p) / len(p), "kappa": kappa(p)} for kd, p in agree.items()}
    (out / "summary.json").write_text(json.dumps({"rows": rows, "self_agreement": ag,
                                                  "status": collections.Counter(r["status"] for r in J)}, indent=1) + "\n")
    L = ["Share of sampled failures per main category (first judgment); [status] = judge failure, counted.", ""]
    for test in TEST_KIND:
        rs = [r for r in rows.values() if r["test"] == test]
        if not rs:
            continue
        cats = list(TAXONOMY[TEST_KIND[test]])
        L += [f"### {test}", "| model | n | " + " | ".join(cats) + " |", "|---|---|" + "---|" * len(cats)]
        for r in rs:
            L.append(f"| {r['model']} | {r['n']} | " + " | ".join(f"{100 * r['shares'].get(c, {'share': 0})['share']:.0f}" for c in cats) + " |")
        L.append("")
    L.append("Self-agreement (20% repeated with another seed): " + json.dumps(ag))
    (out / "summary.md").write_text("\n".join(L) + "\n")
    print("\n".join(L))


def main():
    ap = argparse.ArgumentParser()
    sp = ap.add_subparsers(dest="cmd", required=True)
    b = sp.add_parser("build")
    for k in ("--eval-root", "--oe-gen-root", "--oe-judge-root", "--artifact-root", "--out"):
        b.add_argument(k, required=True)
    b.add_argument("--n", type=int, default=60)
    j = sp.add_parser("judge")
    for k in ("--items", "--server-url", "--judge-config", "--out"):
        j.add_argument(k, required=True)
    s = sp.add_parser("summarize")
    for k in ("--items", "--judgments", "--out"):
        s.add_argument(k, required=True)
    a = ap.parse_args()
    {"build": cmd_build, "judge": cmd_judge, "summarize": cmd_summarize}[a.cmd](a)


if __name__ == "__main__":
    main()
