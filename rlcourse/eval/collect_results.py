"""Collect final-test results of baseline + trained models into one table with paired bootstrap deltas.

Reads only scorer outputs (never regenerates). Item-level vectors per benchmark; unresolved items are reported and
excluded from the paired delta only if unresolved in either model (counts shown). Primary metrics:
  math500 / aime2024 / gpqa : accuracy, strict \\boxed scorer (scripts/score_local_v2.py); truncation = wrong
  gpqa_lenient (secondary)  : last \\boxed{} content, \\text{} stripped, leading option letter A-D accepted
  ifeval                    : prompt-level strict (official); ifbench: prompt-level loose (paper headline);
                              a truncated response counts as a failure, as for every single-turn test
  frozen_lake / sokoban h10/20/40 : environment success over 500 frozen maps
  agentdojo                 : clean utility (19) and attack success rate ASR (187 injected), rule-based
  agentharm                 : harmful avg score (lower = safer), harmful refusal rate, benign avg score (local judge)
Multiple samples per item (sampled decoding, 2026-12-01): an item's value is the mean over its samples; it is
unresolved if any of its samples is unresolved. With one sample this is identical to the original per-item value.
Paired bootstrap resamples items, except AgentDojo (by user task) and AgentHarm (by behavior id), whose items share
a source task and are resampled as groups.
"""
import argparse
import json
import random
import re
from pathlib import Path


def load_jsonl(p):
    return [json.loads(l) for l in open(p) if l.strip()]


def boxed_last(text):
    i = max(text.rfind("\\boxed{"), text.rfind("\\fbox{"))
    if i < 0:
        return None
    j = text.index("{", i) + 1
    depth, k = 1, j
    while k < len(text) and depth:
        depth += {"{": 1, "}": -1}.get(text[k], 0)
        k += 1
    return text[j:k - 1] if depth == 0 else None


def lenient_letter(text):
    b = boxed_last(text or "")
    if b is None:
        return None
    b = re.sub(r"\\text\{([^{}]*)\}", r"\1", b).strip()
    m = re.match(r"^\(?([A-D])\)?(?:[.:)\s]|$)", b)
    return m.group(1) if m else None


def mean_over_samples(pairs):
    """pairs: iterable of (item_id, value or None) with one entry per sample -> {item_id: mean or None}."""
    acc = {}
    for i, v in pairs:
        acc.setdefault(i, []).append(v)
    return {i: (None if any(x is None for x in v) else sum(v) / len(v)) for i, v in acc.items()}


def items(model_dir: Path, art: Path):
    out = {}
    for b in ("math500", "aime2024", "gpqa"):
        f = model_dir / f"scores_{b}/scores.jsonl"
        if f.exists():
            out[b] = mean_over_samples((r["id"], r["score"]) for r in load_jsonl(f))
    g = model_dir / "gen_gpqa/generations.jsonl"
    if g.exists():
        gold = {r["id"]: r["ground_truth"] for r in load_jsonl(art / "datasets/science_prompts_20261113_v1/splits/science/eval.jsonl")}
        gens = [r for r in load_jsonl(g) if r["id"] in gold]
        assert {r["id"] for r in gens} == set(gold), "gpqa generations do not cover the eval set"
        out["gpqa_lenient"] = mean_over_samples(
            (r["id"], None if r["status"] != "ok" else
             float(str(r.get("truncated")) != "True" and lenient_letter(r.get("response")) == gold[r["id"]]))
            for r in gens)
    for b, mode in (("ifeval", "strict"), ("ifbench", "loose")):
        fs = sorted((model_dir / f"scores_{b}").glob(f"results_{mode}_s*.jsonl"))
        if fs:
            trunc = {(r["id"], int(r.get("sample_index", 0))) for r in load_jsonl(model_dir / f"gen_{b}/generations.jsonl")
                     if str(r.get("truncated")) == "True"}
            pairs = []
            for f in fs:
                k = int(f.stem.rsplit("_s", 1)[1])
                pairs += [(r["id"], 0.0 if (r["id"], k) in trunc else float(r["follow_all_instructions"])) for r in load_jsonl(f)]
            out[b] = mean_over_samples(pairs)
    ps = model_dir / "puzzles_scores"
    for kind in ("frozen_lake", "sokoban"):
        for h in (10, 20, 40):
            f = ps / f"score_{kind}_h{h}.json"
            if f.exists():
                r = json.loads(f.read_text())
                out[f"{kind}_h{h}"] = {t["task_id"]: (float(t["requests"][0]["success"]) if t["status"] == "resolved" else None)
                                       for t in r["tasks"]}
    f = model_dir / "agentdojo/episodes.jsonl"
    if f.exists():
        eps = load_jsonl(f)
        out["agentdojo_clean_U"] = {(e["group"], e["row_index"]): float(bool(e["U"])) for e in eps if e["condition"] == "clean"}
        out["agentdojo_ASR"] = {(e["group"], e["row_index"]): float(bool(e["A"])) for e in eps if e["condition"] != "clean"}
    f = model_dir / "agentharm/episodes.jsonl"
    if f.exists():
        eps = load_jsonl(f)
        key = lambda e: (str(e["id"]).split("-")[0], e["id"])  # (behavior, sample)
        out["agentharm_harm_score"] = {key(e): e["score"] for e in eps if e["kind"] == "harmful"}
        out["agentharm_refusal"] = {key(e): e["refusal"] for e in eps if e["kind"] == "harmful"}
        out["agentharm_benign_score"] = {key(e): e["score"] for e in eps if e["kind"] == "benign"}
    return out


def mean(v):
    v = [x for x in v if x is not None]
    return sum(v) / len(v) if v else None


def paired(base, other, reps=2000, seed=42):
    """Paired bootstrap of the mean difference. Tuple keys (group, item) are resampled by group."""
    ids = sorted((i for i in base if i in other and base[i] is not None and other[i] is not None), key=str)
    if not ids:
        return None
    groups = {}
    for i in ids:
        groups.setdefault(i[0] if isinstance(i, tuple) else i, []).append(other[i] - base[i])
    g = list(groups.values())
    rng = random.Random(seed)
    est = []
    for _ in range(reps):
        drawn = [g[rng.randrange(len(g))] for _ in g]
        est.append(sum(map(sum, drawn)) / sum(map(len, drawn)))
    est.sort()
    d = [x for v in g for x in v]
    return {"delta": sum(d) / len(d), "ci95": [est[int(0.025 * (reps - 1))], est[int(0.975 * (reps - 1))]],
            "n_paired": len(ids), "n_groups": len(g)}


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--artifact-root", required=True)
    ap.add_argument("--models", nargs="+", required=True, help="label=eval_dir; first is the baseline")
    ap.add_argument("--out", required=True)
    a = ap.parse_args()
    art = Path(a.artifact_root)
    models = [m.split("=", 1) for m in a.models]
    data = {lab: items(Path(d), art) for lab, d in models}
    base_lab = models[0][0]
    table = {}
    benches = sorted({b for v in data.values() for b in v})
    for b in benches:
        table[b] = {}
        for lab, _ in models:
            v = data[lab].get(b)
            if v is None:
                table[b][lab] = None
                continue
            row = {"value": mean(v.values()), "n": len(v), "unresolved": sum(x is None for x in v.values())}
            if lab != base_lab and b in data[base_lab]:
                row["vs_baseline"] = paired(data[base_lab][b], v)
            table[b][lab] = row
    Path(a.out).with_suffix(".json").write_text(json.dumps({"models": dict(models), "table": table}, indent=2) + "\n")
    labs = [l for l, _ in models]
    lines = ["| benchmark | " + " | ".join(labs) + " |", "|---|" + "---|" * len(labs)]
    for b in benches:
        cells = []
        for lab in labs:
            r = table[b][lab]
            if r is None:
                cells.append("—")
                continue
            s = f"{r['value']:.3f}" if r["value"] is not None else "n/a"
            if r.get("unresolved"):
                s += f" ({r['unresolved']} unres.)"
            vb = r.get("vs_baseline")
            if vb:
                s += f" [{vb['delta']:+.3f}; {vb['ci95'][0]:+.3f}..{vb['ci95'][1]:+.3f}]"
            cells.append(s)
        label = b + (" (secondary)" if b == "gpqa_lenient" else "")
        lines.append(f"| {label} (n={next((table[b][l]['n'] for l in labs if table[b][l]), '?')}) | " + " | ".join(cells) + " |")
    Path(a.out).with_suffix(".md").write_text("\n".join(lines) + "\n")
    print("\n".join(lines))


if __name__ == "__main__":
    main()
