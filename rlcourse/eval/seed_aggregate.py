"""Aggregate per-seed collect_results.py tables across seeds (reads only those JSON outputs; no rescoring).

Each input is one seed's collect_results JSON whose models share labels across seeds (e.g. RLVR_T20 baseline,
RLVR_T10, RLVR_T40). For every metric and model it reports the per-seed values, their mean and sample SD, and,
for non-baseline models, the per-seed paired delta vs the same seed's baseline with its item-level 95% CI, the
mean delta, its SD across seeds, a t(df = n_seeds - 1) 95% interval of the mean delta (a rough guide only with
n = 3), and how many seeds' CIs exclude 0 in each direction. Deltas are paired: items unresolved in either model are
dropped from that seed's delta, so delta_mean can differ slightly from mean(model) - mean(baseline); per-seed n_paired
and unresolved counts are kept in the JSON and listed in the md.
The item-level CIs cover test-item sampling only; the across-seed SD is the run-to-run spread (n seeds is small).
    python seed_aggregate.py --tables s42=a.json s43=b.json s44=c.json --out <prefix>
"""
import argparse
import json
import statistics
from pathlib import Path

T975 = {1: 12.706, 2: 4.303, 3: 3.182, 4: 2.776, 5: 2.571}  # two-sided 95% t quantiles by df


def sd(x):
    return statistics.stdev(x) if len(x) > 1 else float("nan")


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--tables", nargs="+", required=True, help="seed_label=collect_results.json")
    ap.add_argument("--out", required=True)
    a = ap.parse_args()
    seeds = [t.split("=", 1) for t in a.tables]
    tabs = {s: json.load(open(p)) for s, p in seeds}
    labels = [list(t["models"]) for t in tabs.values()]
    assert all(l == labels[0] for l in labels), f"model labels differ across seeds: {labels}"
    labels = labels[0]
    base = labels[0]
    metrics = [m for m in next(iter(tabs.values()))["table"]]
    assert all(list(t["table"]) == metrics for t in tabs.values()), "metric sets differ across seeds"
    out = {"seeds": dict(seeds), "models": labels, "baseline": base, "metrics": {}}
    for m in metrics:
        row = {}
        for lab in labels:
            cells = {s: tabs[s]["table"][m].get(lab) for s, _ in seeds}
            missing = [s for s, c in cells.items() if c is None or c.get("value") is None]
            vals = [c["value"] for c in cells.values() if c and c.get("value") is not None]
            r = {"per_seed": {s: (c or {}).get("value") for s, c in cells.items()}, "missing": missing,
                 "unresolved": {s: (c or {}).get("unresolved") for s, c in cells.items()},
                 "n": {s: (c or {}).get("n") for s, c in cells.items()},
                 "mean": statistics.mean(vals) if vals else None, "sd": sd(vals) if vals else None}
            if lab != base:
                ds = {s: (c or {}).get("vs_baseline") for s, c in cells.items()}
                dv = [d["delta"] for d in ds.values() if d]
                r["delta_per_seed"] = {s: d and {"delta": d["delta"], "ci95": d["ci95"], "n_paired": d.get("n_paired")}
                                       for s, d in ds.items()}
                r["delta_mean"] = statistics.mean(dv) if dv else None
                r["delta_sd"] = sd(dv) if dv else None
                half = T975[len(dv) - 1] * r["delta_sd"] / len(dv) ** 0.5 if len(dv) - 1 in T975 else None
                r["delta_t95"] = [r["delta_mean"] - half, r["delta_mean"] + half] if half is not None else None
                r["n_ci_below0"] = sum(1 for d in ds.values() if d and d["ci95"][1] < 0)
                r["n_ci_above0"] = sum(1 for d in ds.values() if d and d["ci95"][0] > 0)
                r["n_seeds"] = len(dv)
            row[lab] = r
        out["metrics"][m] = row
    Path(a.out).with_suffix(".json").write_text(json.dumps(out, indent=2) + "\n")
    S = [s for s, _ in seeds]
    f = lambda v: "NA" if v is None else f"{v:.3f}"
    L = [f"Seeds: {', '.join(S)}. Baseline: {base}. Values mean (SD across seeds); deltas vs same-seed baseline.", "",
         "| metric | " + " | ".join(labels) + " | " + " | ".join(f"Δ {l} per seed ({', '.join(S)})" for l in labels[1:])
         + " | " + " | ".join(f"Δ {l} mean (SD) [t95]" for l in labels[1:]) + " | " + " | ".join(
             f"{l} CI<0 / CI>0" for l in labels[1:]) + " |",
         "|" + "---|" * (1 + len(labels) + 3 * (len(labels) - 1))]
    for m, row in out["metrics"].items():
        c = [f"{f(row[l]['mean'])} ({f(row[l]['sd'])})" + (f" missing {row[l]['missing']}" if row[l]["missing"] else "")
             for l in labels]
        d = [" / ".join(f((row[l]["delta_per_seed"][s] or {}).get("delta")) for s in S) for l in labels[1:]]
        dm = [f"{f(row[l]['delta_mean'])} ({f(row[l]['delta_sd'])}) "
              + (f"[{f(row[l]['delta_t95'][0])}, {f(row[l]['delta_t95'][1])}]" if row[l].get("delta_t95") else "") for l in labels[1:]]
        n = [f"{row[l]['n_ci_below0']} / {row[l]['n_ci_above0']} of {row[l]['n_seeds']}" for l in labels[1:]]
        L.append(f"| {m} | " + " | ".join(c + d + dm + n) + " |")
    notes = [f"- {m} {l}: unresolved per seed {row[l]['unresolved']}, n {row[l]['n']}" for m, row in out["metrics"].items()
             for l in labels if any(row[l]["unresolved"].values())]
    L += ["", "Deltas are paired per seed (items unresolved in either model dropped). t95 = t(df = seeds - 1) interval of the",
          "mean delta across seeds, a rough guide only; per-seed item CIs in the JSON. Unresolved items:"] + (notes or ["- none"])
    Path(a.out).with_suffix(".md").write_text("\n".join(L) + "\n")
    print("\n".join(L))


if __name__ == "__main__":
    main()
