"""Report figures for final_v4. Every number is read from the evaluation / training files (no hard-coded results).

Usage: launch/make_figures.sh <out_dir>   ($RLC_PLOT_PY make_figures.py <out_dir>; reads $RLC_EXP)
Colors: dataviz reference categorical palette (light), fixed per method across all figures; neutral grays for the
untrained student and the teachers; failure categories use grays plus one highlight (repeated no-effect moves).
"""
import os
import collections
import json
import sys
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402

X = Path(os.environ["RLC_EXP"])  # experiment root (config/paths.env)
EV, RUNS = X / "evaluations_t1", X / "runs"
FAIL = X / "reports/failure_analysis/summary_v1/summary.json"
OUT = Path(sys.argv[1])
OUT.mkdir(parents=True, exist_ok=True)

INK, INK2, GRID = "#191919", "#666666", "#e6e6e6"
C = {  # method -> color (fixed across figures)
    "Student": "#9a9a9a", "RLVR": "#257de0", "RLHF": "#00b894", "OPD-8B": "#f2a600", "OPD-14B": "#f47230",
    "OPD-14B→RLVR": "#6a4ce2", "RLVR→OPD-14B": "#ee7fac", "Joint-14B": "#008a17", "Teacher": "#4d4d4d"}

plt.rcParams.update({
    "font.family": "serif", "font.serif": ["STIXGeneral", "DejaVu Serif"], "mathtext.fontset": "stix",
    "font.size": 8, "axes.titlesize": 8, "axes.labelsize": 8, "xtick.labelsize": 7, "ytick.labelsize": 7,
    "legend.fontsize": 7, "axes.edgecolor": INK2, "axes.labelcolor": INK, "xtick.color": INK2, "ytick.color": INK2,
    "axes.spines.top": False, "axes.spines.right": False, "axes.linewidth": 0.6, "lines.linewidth": 1.6,
    "pdf.fonttype": 42, "savefig.bbox": "tight", "savefig.pad_inches": 0.02})


def puzzle(model, kind, h):
    d = json.load(open(EV / model / "puzzles_scores/summary.json"))
    return 100 * d[f"{kind}/h{h}"]["success_rate"]


def save(fig, name):
    fig.savefig(OUT / f"{name}.pdf")
    fig.savefig(OUT / f"{name}.png", dpi=200)
    plt.close(fig)


# ---------------------------------------------------------------- Figure: puzzle success by method and start
POST = [("Student", "student"), ("RLVR", "rlvr_s42_v2"), ("RLHF", "rm_s42_v2"), ("OPD-8B", "opd_s42_v2"),
        ("OPD-14B", "opd_t14b_s42_v1"), ("RLVR→OPD-14B", "rlvr2opd_t14b_s42_v1"), ("Joint-14B", "opdtask_l01_t14b_s42_v1")]
BASE = [("Student", "base_student"), ("RLVR", "base_rlvr_fmt_s42_v1"), ("RLHF", "base_rm_s42_v1"),
        ("OPD-8B", "base_opd_t8b_s42_v1"), ("OPD-14B", "base_opd_t14b_s42_v1"),
        ("OPD-14B→RLVR", "base_opd_t14b2rlvr_s42_v1"), ("Joint-14B", "base_joint_l01_t14b_s42_v1")]
record = {}
fig, axes = plt.subplots(1, 2, figsize=(6.9, 2.75), sharey=True)
rows = [("Post-trained start", POST), ("Base start", BASE)]
labels, colors, ypos, y = [], [], [], 0
for gi, (_, grp) in enumerate(rows):
    for lab, m in grp:
        labels.append((lab, m)); ypos.append(y); y += 1
    y += 0.8
for ax, (kind, title) in zip(axes, [("sokoban", "Sokoban ($H{=}20$)"), ("frozen_lake", "FrozenLake ($H{=}20$)")]):
    for (lab, m), yy in zip(labels, ypos):
        v = puzzle(m, kind, 20)
        record[f"{kind}|{m}"] = v
        ax.barh(yy, v, height=0.72, color=C[lab], edgecolor="white", linewidth=0.8, zorder=3)
        ax.text(v + 0.6, yy, f"{v:.1f}", va="center", ha="left", fontsize=6.5, color=INK, zorder=4,
                bbox=dict(boxstyle="square,pad=0.08", fc="white", ec="none"))
    t14 = puzzle("teacher14b", kind, 20)
    record[f"{kind}|teacher14b"] = t14
    ax.axvline(t14, color=C["Teacher"], ls=(0, (3, 2)), lw=0.9, zorder=2)
    ax.text(t14, -1.15, f"14B teacher {t14:.1f}", ha="center", va="bottom", fontsize=6.5, color=INK2)
    ax.set_title(title, color=INK, pad=12)
    ax.set_xlim(0, 36)
    ax.set_xlabel("Test success (%)")
    ax.xaxis.grid(True, color=GRID, lw=0.6)
    ax.set_axisbelow(True)
axes[0].set_yticks(ypos, [lab for lab, _ in labels])
axes[0].invert_yaxis()
for (title, grp), y0 in zip(rows, [ypos[0], ypos[len(POST)]]):
    axes[0].text(-0.62, y0 - 0.75, title, transform=axes[0].get_yaxis_transform(), ha="left", va="bottom",
                 fontsize=7, color=INK, fontweight="bold")
axes[0].tick_params(axis="y", length=0)
fig.tight_layout(w_pad=1.0)
save(fig, "fig_puzzles")

# ---------------------------------------------------------------- Figure: failure types (puzzles)
fail = json.load(open(FAIL))["rows"]
FM = [("Student", "student"), ("Teacher 8B", "teacher8b"), ("Teacher 14B", "teacher14b"), ("RLVR", "rlvr_s42_v2"),
      ("RLHF", "rm_s42_v2"), ("OPD-8B", "opd_s42_v2"), ("OPD-14B", "opd_t14b_s42_v1")]
CATS = [("repeated_no_effect", "Repeated no-effect moves", "#ec4647"), ("oscillation", "Oscillation", "#c9c9c9"),
        ("irreversible_mistake", "Irreversible mistake", "#8f8f8f"), ("invalid_format", "Invalid action format", "#4d4d4d")]
fig, axes = plt.subplots(1, 2, figsize=(6.9, 1.9), sharey=True)
for ax, (test, title) in zip(axes, [("sokoban_h20", "Sokoban ($H{=}20$)"), ("frozen_lake_h20", "FrozenLake ($H{=}20$)")]):
    for i, (lab, m) in enumerate(FM):
        sh = fail[f"{test}|{m}"]["shares"]
        left = 0
        for key, name, col in CATS:
            v = 100 * sh[key]["share"]
            record[f"fail|{test}|{m}|{key}"] = v
            ax.barh(i, v, left=left, height=0.7, color=col, edgecolor="white", linewidth=0.8,
                    label=name if (ax is axes[0] and i == 0) else None)
            if key == "repeated_no_effect" and v >= 8:
                ax.text(left + v / 2, i, f"{v:.0f}", ha="center", va="center", fontsize=6.5, color="white")
            left += v
        rest = 100 - left
        ax.barh(i, rest, left=left, height=0.7, color="#efefef", edgecolor="white", linewidth=0.8,
                label="Other" if (ax is axes[0] and i == 0) else None)
    ax.set_title(title, color=INK)
    ax.set_xlim(0, 100)
    ax.set_xlabel("Share of sampled failed episodes (%)")
axes[0].set_yticks(range(len(FM)), [lab for lab, _ in FM])
axes[0].invert_yaxis()
axes[0].tick_params(axis="y", length=0)
fig.legend(loc="lower center", ncol=5, frameon=False, bbox_to_anchor=(0.5, -0.12))
fig.tight_layout(w_pad=1.0)
save(fig, "fig_failure")


# ---------------------------------------------------------------- Figure: training puzzle success (coverage)
def train_curve(run, kind, field="success", window=25):
    tag = "Push every box" if kind == "sokoban" else "Reach G without"
    per = []
    for s in range(1, 251):
        v = []
        for line in open(RUNS / run / "train_generations" / f"{s}.jsonl"):
            r = json.loads(line)
            if tag in r["input"]:
                v.append(float(r["score"] >= 1.0) if field == "success" else r["score"])
        per.append(v)
    xs, ys = [], []
    for b in range(0, 250, window):
        vals = [x for v in per[b:b + window] for x in v]
        xs.append(b + window)
        ys.append(100 * sum(vals) / len(vals) if field == "success" else sum(vals) / len(vals))
    return xs, ys


TR = [("RLVR (post-trained start)", "rlvr_s42_v2", C["RLVR"], "-"),
      ("RLVR (base start; 0 throughout)", "base/base_rlvr_fmt_s42_v1", C["RLVR"], (0, (2, 1.5))),
      ("OPD-14B→RLVR (base start)", "base/base_opd_t14b2rlvr_s42_v1", C["OPD-14B→RLVR"], "-"),
      ("Joint-14B (base start)", "base/base_joint_l01_t14b_s42_v1", C["Joint-14B"], "-"),
      ("OPD-8B→RLVR (base start; 0 throughout)", "base/base_opd_t8b2rlvr_s42_v1", C["OPD-8B"], (0, (2, 1.5)))]
fig, axes = plt.subplots(1, 2, figsize=(6.9, 2.0), sharey=True)
for ax, (kind, title) in zip(axes, [("sokoban", "Sokoban"), ("frozen_lake", "FrozenLake")]):
    for lab, run, col, ls in TR:
        xs, ys = train_curve(run, kind)
        record[f"train|{kind}|{run}"] = ys
        ax.plot(xs, ys, color=col, ls=ls, label=lab if ax is axes[0] else None)
    ax.set_title(f"{title}: success of training episodes", color=INK)
    ax.set_xlabel("Update")
    ax.set_xlim(0, 252)
    ax.yaxis.grid(True, color=GRID, lw=0.6)
    ax.set_axisbelow(True)
axes[0].set_ylabel("Success (%, 25-update mean)")
fig.legend(loc="lower center", ncol=3, frameon=False, bbox_to_anchor=(0.5, -0.2))
fig.tight_layout(w_pad=1.0)
save(fig, "fig_training")

# ---------------------------------------------------------------- Figure: RLHF reward vs test success
fig, ax = plt.subplots(figsize=(3.3, 2.0))
for lab, run, ls, m in [("Post-trained start", "rm_s42_v2", "-", "rm_s42_v2"),
                        ("Base start", "base/base_rm_s42_v1", (0, (2, 1.5)), "base_rm_s42_v1")]:
    xs, ys = train_curve(run, "sokoban", field="score")
    record[f"rmscore|{run}"] = ys
    te = puzzle(m, "sokoban", 20)
    ax.plot(xs, ys, color=C["RLHF"], ls=ls)
    dy = 1.3 if m == "rm_s42_v2" else -2.0
    ax.text(xs[-1] + 4, ys[-1] + dy, f"{lab}\ntest success {te:.1f}%", va="center", ha="left", fontsize=6.5, color=INK)
ax.set_xlim(0, 330)
ax.set_xticks([0, 50, 100, 150, 200, 250])
ax.set_xlabel("Update")
ax.set_ylabel("Reward-model score")
ax.yaxis.grid(True, color=GRID, lw=0.6)
ax.set_axisbelow(True)
save(fig, "fig_rlhf")

# ---------------------------------------------------------------- Figure: Sokoban success vs horizon
HZ = [("RLVR", "rlvr_s42_v2", C["RLVR"], "-"), ("RLHF", "rm_s42_v2", C["RLHF"], "-"),
      ("OPD-14B", "opd_t14b_s42_v1", C["OPD-14B"], "-"), ("OPD-8B", "opd_s42_v2", C["OPD-8B"], "-"),
      ("Teacher 14B", "teacher14b", C["Teacher"], (0, (3, 2))), ("Teacher 8B", "teacher8b", C["Teacher"], (0, (1, 1.5))),
      ("OPD-14B→RLVR (base)", "base_opd_t14b2rlvr_s42_v1", C["OPD-14B→RLVR"], "-")]
fig, ax = plt.subplots(figsize=(3.3, 2.2))
ends = []
for lab, m, col, ls in HZ:
    ys = [puzzle(m, "sokoban", h) for h in (10, 20, 40)]
    record[f"horizon|{m}"] = ys
    ax.plot([10, 20, 40], ys, color=col, ls=ls, marker="o", ms=3.5, mec="white", mew=0.6)
    ends.append([ys[-1], lab])
ends.sort()
for i in range(1, len(ends)):  # keep end labels at least 1.5 points apart
    ends[i][0] = max(ends[i][0], ends[i - 1][0] + 1.5)
for y, lab in ends:
    ax.text(41.5, y, lab, va="center", ha="left", fontsize=6.5, color=INK)
ax.set_xticks([10, 20, 40])
ax.set_xlim(8, 58)
ax.set_xlabel("Maximum turns at test time ($H$)")
ax.set_ylabel("Sokoban test success (%)")
ax.yaxis.grid(True, color=GRID, lw=0.6)
ax.set_axisbelow(True)
save(fig, "fig_horizon")

# ---------------------------------------------------------------- Figure: entropy during open-ended training
import re  # noqa: E402

# Teachers' entropy estimate: mean -log p per token of their own samples (split "all"), from the OPD check
# (launch/opd_kl_check.sbatch with the teachers as students) in reports/opd_kl/opd_entropy_check_v1.
_ENT = json.loads((X / "reports/opd_kl/opd_entropy_check_v1/summary.json").read_text())["rows"]
TEACHER_H = {"Teacher 8B": _ENT["teacher8b_self|t8b|all"]["student_neglp_per_token_token"],
             "Teacher 14B": _ENT["teacher14b_self|t14b|all"]["student_neglp_per_token_token"]}
ER = [("OPD-8B", "oe_opd_t8b_s42_v1", C["OPD-8B"], "-"), ("OPD-14B", "oe_opd_t14b_s42_v1", C["OPD-14B"], "-"),
      ("OPD-8B, 5× rate", "oe_opd_t8b_lr5e-6_s42_v1", C["OPD-8B"], (0, (2, 1.5))),
      ("OPD-14B, 5× rate", "oe_opd_t14b_lr5e-6_s42_v1", C["OPD-14B"], (0, (2, 1.5))),
      ("RLHF", "oe_rm_s42_v1", C["RLHF"], "-")]
fig, ax = plt.subplots(figsize=(3.3, 2.3))
for lab, run, col, ls in ER:
    pts = {}
    for line in open(RUNS / run / "train.log"):
        mm = re.search(r"step:(\d+) .*?actor/entropy:([-\d.e]+)", line)
        if mm:
            pts[int(mm.group(1))] = float(mm.group(2))
    st = sorted(pts)
    w = 10
    ys = [sum(pts[j] for j in st[max(0, i - w + 1):i + 1]) / len(st[max(0, i - w + 1):i + 1]) for i in range(len(st))]
    record[f"entropy|{run}"] = [st[-1], ys[-1]]
    ax.plot(st, ys, color=col, ls=ls, lw=1.4, label=lab)
for lab, v in TEACHER_H.items():
    ax.axhline(v, color=C["Teacher"], ls=(0, (3, 2)), lw=0.8)
    ax.text(253, v, lab, fontsize=6.5, ha="left", va="center", color=INK2)
ax.set_xlim(0, 250)
ax.set_xlabel("Update")
ax.set_ylabel("Student entropy (nats/token)")
ax.yaxis.grid(True, color=GRID, lw=0.6)
ax.set_axisbelow(True)
ax.legend(frameon=False, ncol=3, loc="upper center", bbox_to_anchor=(0.5, -0.25), handlelength=2.2)
save(fig, "fig_entropy")

json.dump(record, open(OUT / "figures_data.json", "w"), indent=1)
print("wrote", sorted(p.name for p in OUT.iterdir()))
