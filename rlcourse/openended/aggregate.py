"""Aggregate AlpacaEval judgments (judge_pairwise.py outputs) into win rates vs the student.

  win rate  = mean item preference for the candidate (both orders averaged, truncation rule applied), x100
  95% CI    = item bootstrap (2000 reps, seed 42)
  length-adjusted win rate (secondary, NOT the official AlpacaEval LC GLM): least squares fit
      p = a + b * tanh(d / sd(d)),  d = candidate tokens - student tokens, over judged items;
      reported value = a (preference at equal length), CI by item bootstrap.
  decisive  = judged items with |p - 0.5| > 0.25 (the judge prefers one side in both orders)
    python aggregate.py --judge-root <judge dir> --models k ... --out <prefix>
"""
import argparse
import json
import math
import random
from pathlib import Path


def ols_intercept(xs, ys):
    n = len(xs)
    mx, my = sum(xs) / n, sum(ys) / n
    sxx = sum((x - mx) ** 2 for x in xs)
    b = sum((x - mx) * (y - my) for x, y in zip(xs, ys)) / sxx if sxx else 0.0
    return my - b * mx, b


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--judge-root", required=True)
    ap.add_argument("--models", nargs="+", required=True)
    ap.add_argument("--out", required=True)
    ap.add_argument("--ref-label", default="student", help="name of the reference model in the table header")
    a = ap.parse_args()
    res = {}
    for k in a.models:
        rows = [json.loads(l) for l in open(Path(a.judge_root) / k / "judgments.jsonl")]
        p = [r["p_cand"] for r in rows if r["p_cand"] is not None]
        J = [r for r in rows if r["status"] == "judged" and r["p_cand"] is not None]
        d = [r["cand_tokens"] - r["ref_tokens"] for r in J]
        sd = (sum(x * x for x in d) / len(d) - (sum(d) / len(d)) ** 2) ** 0.5
        xs = [math.tanh(x / sd) for x in d]
        ys = [r["p_cand"] for r in J]
        rng = random.Random(42)
        bw, bl = [], []
        for _ in range(2000):
            bw.append(sum(p[rng.randrange(len(p))] for _ in p) / len(p))
            idx = [rng.randrange(len(J)) for _ in J]
            bl.append(ols_intercept([xs[i] for i in idx], [ys[i] for i in idx])[0])
        ci = lambda v: [sorted(v)[50] * 100, sorted(v)[1949] * 100]
        a0, b0 = ols_intercept(xs, ys)
        res[k] = {"n": len(rows), "resolved": len(p), "status": {s: sum(r["status"] == s for r in rows) for s in
                                                               {r["status"] for r in rows}},
                  "win_rate": 100 * sum(p) / len(p), "win_rate_ci95": ci(bw),
                  "length_adjusted": 100 * a0, "length_adjusted_ci95": ci(bl), "length_slope": b0,
                  "decisive": sum(abs(y - .5) > .25 for y in ys), "judged": len(J),
                  "mean_tokens": sum(r["cand_tokens"] or 0 for r in rows) / len(rows),
                  "mean_ref_tokens": sum(r["ref_tokens"] or 0 for r in rows) / len(rows),
                  "cand_truncated": sum(r["cand_truncated"] for r in rows)}
    Path(a.out).with_suffix(".json").write_text(json.dumps(res, indent=2) + "\n")
    lines = [f"| model | win rate vs {a.ref_label} | length-adjusted (secondary) | decisive / judged | mean tokens | truncated |",
             "|---|---|---|---|---|---|"]
    for k, r in res.items():
        lines.append(f"| {k} | {r['win_rate']:.1f} [{r['win_rate_ci95'][0]:.1f}, {r['win_rate_ci95'][1]:.1f}] | "
                     f"{r['length_adjusted']:.1f} [{r['length_adjusted_ci95'][0]:.1f}, {r['length_adjusted_ci95'][1]:.1f}] | "
                     f"{r['decisive']} / {r['judged']} | {r['mean_tokens']:.0f} | {r['cand_truncated']} |")
    Path(a.out).with_suffix(".md").write_text("\n".join(lines) + "\n")
    print("\n".join(lines))


if __name__ == "__main__":
    main()
