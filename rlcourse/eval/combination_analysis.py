"""How do joint (OPD + task reward) and sequential (RLVR -> OPD) combinations differ from RLVR and OPD alone?

Reads only existing test scores, generations and training-time generation logs (no regeneration, no rescoring).
Item vectors come from collect_results.items(), so every test uses the same primary scorer as the result tables.
  1. transitions : per test, items RLVR solves that each model keeps / loses, items it newly solves
  2. similarity  : agreement and Cohen's kappa of item-level correctness between every pair of models. For each combined
                   model vs RLVR and vs OPD alone with the same teacher: kappa / kappa_max (kappa is capped by the gap
                   between two models' solve rates, so raw kappa favours the model with the closer solve rate) and the
                   share of the combined model's solved items that the other model also solves. "closer" uses
                   kappa / kappa_max; differences below 0.05 are reported as "tie" (no uncertainty is estimated)
  3. outputs     : single-turn tests: mean completion tokens, truncation rate, finish reasons; GPQA strict vs
                   lenient gap (answer-format failures)
  4. training    : per training step, mean task score by task from <run>/train_generations/<step>.jsonl (the task
                   verifier's score, logged for every method; for OPD it is not the training signal). Task from the
                   ground-truth field (int = math, A-D = science, JSON = instruction following) or, when empty, the
                   prompt text (FrozenLake / Sokoban / AgentDoG); unmatched rows are counted as "unknown".
  5. sokoban loops: from the raw Sokoban H=20 test episodes (puzzles_scores/raw_sokoban_h20.jsonl), the share of moves
                   that leave the board unchanged (pushing into a wall or a blocked box) and the episodes with >= 5
                   such moves in a row ("stuck"), overall and among failures. Sokoban is deterministic, so an
                   unchanged observation means the move had no effect.
Binary tests only for 1-2 (puzzles, math, GPQA, IFEval, IFBench, AgentDojo); AgentHarm scores are continuous.
    python combination_analysis.py --artifact-root R --models label=eval_dir ... --runs label=run_dir ...
        --pairs combined=reference_opd ... --out <prefix>
The first --models entry is the reference (RLVR).
"""
import argparse
import collections
import json
import re
from pathlib import Path

from collect_results import items, load_jsonl

BINARY = ["sokoban_h20", "sokoban_h40", "frozen_lake_h20", "frozen_lake_h40", "math500", "aime2024", "gpqa",
          "gpqa_lenient", "ifeval", "ifbench", "agentdojo_clean_U", "agentdojo_ASR"]
SINGLE = ["math500", "aime2024", "gpqa", "ifeval", "ifbench"]


def task_of(rec):
    g = rec.get("gts") or ""
    if g:
        if re.fullmatch(r"-?\d+", g.strip()):
            return "math"
        if re.fullmatch(r"[A-D]", g.strip()):
            return "science"
        if g.lstrip().startswith("{"):
            return "instruct"
        return "unknown"
    t = rec.get("input") or ""
    if "Reach G without falling into O" in t:
        return "frozen_lake"
    if "Push every box onto a target" in t:
        return "sokoban"
    if "You are solving a task in an external environment" in t:
        return "agentdog"
    return "unknown"


def kappa(a, b):
    n = len(a)
    if n == 0:
        return None, None
    po = sum(x == y for x, y in zip(a, b)) / n
    pa, pb = sum(a) / n, sum(b) / n
    pe = pa * pb + (1 - pa) * (1 - pb)
    return po, (None if pe == 1 else (po - pe) / (1 - pe))


def kappa_norm(a, b):
    """kappa / kappa_max, where kappa_max is the largest kappa possible given both marginals."""
    n = len(a)
    _, k = kappa(a, b)
    if k is None:
        return None
    pa, pb = sum(a) / n, sum(b) / n
    pe = pa * pb + (1 - pa) * (1 - pb)
    kmax = (1 - abs(pa - pb) - pe) / (1 - pe)
    return None if kmax <= 0 else k / kmax


def overlap(a, b):
    """share of a's solved items that b also solves"""
    s = sum(a)
    return None if s == 0 else sum(1 for x, y in zip(a, b) if x and y) / s


def paired_vec(d1, d2):
    ids = sorted((i for i in d1 if i in d2 and d1[i] is not None and d2[i] is not None), key=str)
    return [int(d1[i] > 0.5) for i in ids], [int(d2[i] > 0.5) for i in ids]


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--artifact-root", required=True)
    ap.add_argument("--models", nargs="+", required=True)
    ap.add_argument("--runs", nargs="*", default=[])
    ap.add_argument("--pairs", nargs="*", default=[], help="combined=opd_alone label pairs for the closer-to test")
    ap.add_argument("--out", required=True)
    a = ap.parse_args()
    art = Path(a.artifact_root)
    models = [m.split("=", 1) for m in a.models]
    labs = [l for l, _ in models]
    ref = labs[0]
    data = {l: items(Path(d), art) for l, d in models}
    out = {"models": dict(models), "reference": ref}

    # 1. transitions vs the reference
    tr = {}
    for b in BINARY:
        if b not in data[ref]:
            continue
        tr[b] = {}
        for l in labs[1:]:
            if b not in data[l]:
                continue
            x, y = paired_vec(data[ref][b], data[l][b])
            c = collections.Counter(zip(x, y))
            solved = c[(1, 1)] + c[(1, 0)]
            tr[b][l] = {"n": len(x), "ref_solved": solved, "kept": c[(1, 1)], "lost": c[(1, 0)], "gained": c[(0, 1)],
                        "neither": c[(0, 0)], "lost_share_of_ref_solved": c[(1, 0)] / solved if solved else None}
    out["transitions"] = tr

    # 2. similarity of item-level correctness
    sim = {}
    for b in BINARY:
        sim[b] = {}
        for i, l1 in enumerate(labs):
            for l2 in labs[i + 1:]:
                if b in data[l1] and b in data[l2]:
                    x, y = paired_vec(data[l1][b], data[l2][b])
                    po, k = kappa(x, y)
                    sim[b][f"{l1}|{l2}"] = {"n": len(x), "agreement": po, "kappa": k}
    out["similarity"] = sim
    closer = {}
    for p in a.pairs:
        comb, opd = p.split("=", 1)
        closer[comb] = {}
        for b in BINARY:
            if all(b in data[l] for l in (comb, opd, ref)):
                cr, rr = paired_vec(data[comb][b], data[ref][b])
                co, oo = paired_vec(data[comb][b], data[opd][b])
                n_ref, n_opd = kappa_norm(cr, rr), kappa_norm(co, oo)
                closer[comb][b] = {"kappa_vs_ref": kappa(cr, rr)[1], "kappa_vs_opd": kappa(co, oo)[1],
                                   "kappa_norm_vs_ref": n_ref, "kappa_norm_vs_opd": n_opd,
                                   "overlap_with_ref": overlap(cr, rr), "overlap_with_opd": overlap(co, oo),
                                   "n_solved": sum(cr), "closer_to": None if n_ref is None or n_opd is None else
                                   ("tie" if abs(n_ref - n_opd) < 0.05 else (ref if n_ref > n_opd else opd))}
    out["closer"] = closer

    # 3. outputs of single-turn tests
    outs = {}
    for l, d in models:
        outs[l] = {}
        for b in SINGLE:
            f = Path(d) / f"gen_{b}/generations.jsonl"
            if not f.exists():
                continue
            g = load_jsonl(f)
            ok = [r for r in g if r.get("status") == "ok"]
            toks = [int(r["completion_tokens"]) for r in ok if r.get("completion_tokens") not in (None, "")]
            outs[l][b] = {"n": len(g), "not_ok": len(g) - len(ok),
                          "mean_completion_tokens": sum(toks) / len(toks) if toks else None,
                          "truncated": sum(str(r.get("truncated")) == "True" for r in g),
                          "finish_reasons": dict(collections.Counter(str(r.get("finish_reason")) for r in g))}
        gs, gl = data[l].get("gpqa"), data[l].get("gpqa_lenient")
        if gs and gl:
            x, y = paired_vec(gs, gl)
            outs[l]["gpqa_format_gap"] = {"lenient_only": sum(1 for s, t in zip(x, y) if t and not s),
                                          "strict_only": sum(1 for s, t in zip(x, y) if s and not t), "n": len(x)}
    out["outputs"] = outs

    # 4. training curves: mean task score by task, in 10-step bins
    curves = {}
    for r_ in a.runs:
        l, d = r_.split("=", 1)
        acc = collections.defaultdict(lambda: collections.defaultdict(list))
        unknown = 0
        files = sorted(Path(d, "train_generations").glob("*.jsonl"), key=lambda p: int(p.stem))
        for f in files:
            step = int(f.stem)
            for rec in load_jsonl(f):
                t = task_of(rec)
                unknown += t == "unknown"
                acc[t][(step - 1) // 10].append(float(rec["score"]))
        curves[l] = {"steps": len(files), "unknown_rows": unknown,
                     "by_task": {t: {str(k * 10 + 1) + "-" + str(k * 10 + 10): sum(v) / len(v) for k, v in sorted(bins.items())}
                                 for t, bins in acc.items()}}
    out["training"] = curves

    # 5. Sokoban no-op loops
    loops = {}
    for l, d in models:
        f = Path(d) / "puzzles_scores/raw_sokoban_h20.jsonl"
        if not f.exists():
            continue
        eps = collections.defaultdict(lambda: {"obs": []})
        for rec in load_jsonl(f):
            e = eps[rec["request_id"]]
            if rec["event"] == "start":
                e["obs"].append(rec["instance"]["observation"])
            elif rec["event"] == "step":
                e["obs"].append(rec["observation"])
            elif rec["event"] == "end":
                e["success"] = str(rec["success"]) == "True"
        moves = noop = stuck = fails = fails_stuck = 0
        for e in eps.values():
            o = e["obs"]
            run = best = 0
            for i in range(len(o) - 1):
                same = o[i + 1] == o[i]
                noop += same
                run = run + 1 if same else 0
                best = max(best, run)
            moves += len(o) - 1
            stuck += best >= 5
            if not e.get("success"):
                fails += 1
                fails_stuck += best >= 5
        loops[l] = {"episodes": len(eps), "moves": moves, "noop_share": noop / moves if moves else None,
                    "stuck_episodes": stuck, "failures": fails, "failures_stuck": fails_stuck}
    out["sokoban_loops"] = loops

    Path(a.out).with_suffix(".json").write_text(json.dumps(out, indent=1) + "\n")
    L = [f"Reference: {ref}. Binary tests; unresolved items dropped pairwise.", "",
         "## 1. Items the reference solves: kept / lost (share of its solved) / newly gained", "",
         "| test | " + " | ".join(labs[1:]) + " |", "|---|" + "---|" * (len(labs) - 1)]
    for b, row in tr.items():
        cells = []
        for l in labs[1:]:
            r = row.get(l)
            cells.append("—" if not r else f"{r['kept']} / {r['lost']} ({(r['lost_share_of_ref_solved'] or 0):.0%}) / +{r['gained']}")
        L.append(f"| {b} (ref solves {next(iter(row.values()))['ref_solved'] if row else '?'}) | " + " | ".join(cells) + " |")
    L += ["", "## 2. Closer to RLVR or to OPD alone (Cohen's kappa of item correctness)", "",
          "| combined | test | solved | kappa vs " + ref + " / OPD | kappa/kmax vs " + ref + " / OPD | share of its solved also solved by "
          + ref + " / OPD | closer (kappa/kmax) |", "|---|---|---|---|---|---|---|"]
    f2 = lambda v: "NA" if v is None else f"{v:.2f}"
    for comb, row in closer.items():
        for b, r in row.items():
            L.append(f"| {comb} | {b} | {r['n_solved']} | {f2(r['kappa_vs_ref'])} / {f2(r['kappa_vs_opd'])} | "
                     f"{f2(r['kappa_norm_vs_ref'])} / {f2(r['kappa_norm_vs_opd'])} | "
                     f"{f2(r['overlap_with_ref'])} / {f2(r['overlap_with_opd'])} | {r['closer_to']} |")
    L += ["", "## 3. Single-turn outputs: mean completion tokens / truncated", "",
          "| model | " + " | ".join(SINGLE) + " | GPQA lenient-only / strict-only |", "|---|" + "---|" * (len(SINGLE) + 1)]
    for l in labs:
        o = outs[l]
        cells = [("—" if b not in o else f"{o[b]['mean_completion_tokens']:.0f} / {o[b]['truncated']}") for b in SINGLE]
        gap = o.get("gpqa_format_gap")
        cells.append("—" if not gap else f"{gap['lenient_only']} / {gap['strict_only']}")
        L.append(f"| {l} | " + " | ".join(cells) + " |")
    L += ["", "## 4. Training: mean task score by task, steps 1-10 / mean of steps 1-50 / mean of steps 201-250",
          "(verifier score for every method; all runs see the same prompts at the same step, so compare runs at the same steps)", ""]
    for l, c in curves.items():
        L.append(f"- {l} ({c['steps']} steps, unknown rows {c['unknown_rows']}): " + "; ".join(
            f"{t} " + " / ".join(f"{v:.2f}" for v in (list(bins.values())[0], sum(list(bins.values())[:5]) / 5, sum(list(bins.values())[-5:]) / 5))
            for t, bins in sorted(c["by_task"].items())))
    L += ["", "## 5. Sokoban H=20 test: moves with no effect, and episodes stuck (>= 5 no-effect moves in a row)", "",
          "| model | no-effect share of moves | stuck episodes | stuck among failures |", "|---|---|---|---|"]
    for l, r in loops.items():
        share = "—" if r['noop_share'] is None else f"{r['noop_share']:.2f}"  # None: the model made no valid move
        L.append(f"| {l} | {share} | {r['stuck_episodes']}/{r['episodes']} | {r['failures_stuck']}/{r['failures']} |")
    Path(a.out).with_suffix(".md").write_text("\n".join(L) + "\n")
    print("\n".join(L))


if __name__ == "__main__":
    main()
