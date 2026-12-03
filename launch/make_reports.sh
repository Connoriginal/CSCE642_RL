#!/bin/bash
# Rebuild the result reports behind the report's tables from scored evaluations and judgments (CPU, minutes).
#   launch/make_reports.sh [OUT_DIR]     (default $RLC_EXP/reports_repro; refuses to overwrite an existing report)
# Inputs: $RLC_EXP/evaluations_t1/<model> (scored, launch/score_eval.sh), $RLC_EXP/evaluations/<run> (greedy, seeds),
# $RLC_EXP/openended/judge_t1 (AlpacaEval) and judge_arenahard_ds_t1 (Arena-Hard).
#   t1_main_v1            Table 1 / appendix main table: student, teachers, RLVR, OPD-8B/14B, RLHF (vs student)
#   t1_vs_rlvr_v1         paired differences vs RLVR, incl. combinations (daggers in the combination tables)
#   t1_combination_analysis_v1   combinations: transitions, similarity, output length, stuck Sokoban episodes
#   t1_combination_base_v1       the same analysis for the base-start models (stuck Sokoban counts in Table 2)
#   t1_main_base_v1       base-start models (vs base student)
#   t1_alpacaeval_v1      AlpacaEval win rates vs the student
#   t1_arenahard_v1, t1_arenahard_base_v1   Arena-Hard win rates vs the student
#   rlvr_3seeds_greedy_v1 RLVR seeds 42/43/44, greedy evaluation (Limitations)
set -euo pipefail
source "$RLC_REPO/launch/common.sh"
OUT=${1:-$RLC_EXP/reports_repro}
E=$RLC_EXP/evaluations_t1; O=$RLC_EXP/openended
mkdir -p "$OUT"
export PYTHONPATH=$RLC_CODE:$RLC_LIB PYTHONHASHSEED=0
new() { for f in "$@"; do test ! -e "$f" || { echo "$f exists; refusing to overwrite" >&2; exit 1; }; done; }
m() { local s=""; for x in "$@"; do s+=" ${x%%=*}=$E/${x#*=}"; done; echo $s; }

COLLECT="$RLC_PY $RLC_CODE/eval/collect_results.py --artifact-root $RLC_ROOT"
COMBO="$RLC_PY $RLC_CODE/eval/combination_analysis.py --artifact-root $RLC_ROOT"

new $OUT/t1_main_v1.json
$COLLECT --models $(m student=student Teacher8B=teacher8b Teacher14B=teacher14b RLVR=rlvr_s42_v2 OPD8B=opd_s42_v2 \
  OPD14B=opd_t14b_s42_v1 RM=rm_s42_v2) --out $OUT/t1_main_v1.md 2> $OUT/t1_main_v1.err

new $OUT/t1_vs_rlvr_v1.json
$COLLECT --models $(m RLVR=rlvr_s42_v2 OPD8B=opd_s42_v2 OPD14B=opd_t14b_s42_v1 RM=rm_s42_v2 J8=opdtask_l01_t8b_s42_v1 \
  J14=opdtask_l01_t14b_s42_v1 S8=rlvr2opd_t8b_s42_v1 S14=rlvr2opd_t14b_s42_v1) --out $OUT/t1_vs_rlvr_v1.md

new $OUT/t1_combination_analysis_v1.json
$COMBO --models $(m RLVR=rlvr_s42_v2 OPD8B=opd_s42_v2 OPD14B=opd_t14b_s42_v1 J8=opdtask_l01_t8b_s42_v1 \
  J14=opdtask_l01_t14b_s42_v1 S8=rlvr2opd_t8b_s42_v1 S14=rlvr2opd_t14b_s42_v1 RM=rm_s42_v2 Teacher8B=teacher8b \
  Teacher14B=teacher14b student=student) --pairs J8=OPD8B J14=OPD14B S8=OPD8B S14=OPD14B \
  --out $OUT/t1_combination_analysis_v1.md 2> $OUT/t1_combination_analysis_v1.err

new $OUT/t1_main_base_v1.json
$COLLECT --models $(m base_student=base_student RLVR=base_rlvr_fmt_s42_v1 RM=base_rm_s42_v1 OPD8B=base_opd_t8b_s42_v1 \
  OPD14B=base_opd_t14b_s42_v1 OPD14B_RLVR=base_opd_t14b2rlvr_s42_v1 OPD8B_RLVR=base_opd_t8b2rlvr_s42_v1 \
  J14=base_joint_l01_t14b_s42_v1) --out $OUT/t1_main_base_v1.md 2> $OUT/t1_main_base_v1.err

new $OUT/t1_combination_base_v1.json
$COMBO --models $(m OPD14B_RLVR=base_opd_t14b2rlvr_s42_v1 OPD14B=base_opd_t14b_s42_v1 J14=base_joint_l01_t14b_s42_v1 \
  base_student=base_student) --pairs J14=OPD14B --out $OUT/t1_combination_base_v1.md 2> $OUT/t1_combination_base_v1.err

new $OUT/t1_alpacaeval_v1.json
$RLC_PY $RLC_CODE/openended/aggregate.py --judge-root $O/judge_t1 --models teacher8b teacher14b rlvr_s42_v2 opd_s42_v2 \
  opd_t14b_s42_v1 rm_s42_v2 oe_opd_t8b_s42_v1 oe_opd_t14b_s42_v1 oe_rm_s42_v1 oe_opd_t8b_lr5e-6_s42_v1 \
  oe_opd_t14b_lr5e-6_s42_v1 --out $OUT/t1_alpacaeval_v1.md

J=$O/judge_arenahard_ds_t1
new $OUT/t1_arenahard_v1.json
$RLC_PY $RLC_CODE/openended/arena_hard.py score --out $OUT/t1_arenahard_v1.md --judgments \
  $(for x in oe_opd_t14b_lr5e-6_s42_v1_vs_student oe_opd_t14b_lr5e-6_vs_oe_rm oe_opd_t14b_s42_v1_vs_student \
    oe_opd_t14b_vs_oe_rm oe_opd_t8b_lr5e-6_s42_v1_vs_student oe_opd_t8b_lr5e-6_vs_oe_rm oe_opd_t8b_s42_v1_vs_student \
    oe_opd_t8b_vs_oe_rm oe_rm_s42_v1_vs_student opd_s42_v2_vs_student opd_t14b_s42_v1_vs_student \
    opdtask_l01_t14b_s42_v1_vs_student opdtask_l01_t8b_s42_v1_vs_student rlvr2opd_t14b_s42_v1_vs_student \
    rlvr2opd_t8b_s42_v1_vs_student rlvr_s42_v2_vs_student rm_s42_v2_vs_student teacher14b_vs_student \
    teacher8b_vs_student; do echo $J/$x; done)

new $OUT/t1_arenahard_base_v1.json
$RLC_PY $RLC_CODE/openended/arena_hard.py score --out $OUT/t1_arenahard_base_v1.md --judgments \
  $(for x in base_student base_rlvr_fmt_s42_v1 base_rm_s42_v1 base_opd_t8b_s42_v1 base_opd_t14b_s42_v1 \
    base_opd_t14b2rlvr_s42_v1 base_opd_t8b2rlvr_s42_v1 base_joint_l01_t14b_s42_v1; do echo $J/${x}_vs_student; done)

new $OUT/rlvr_3seeds_greedy_v1.json
G=$RLC_EXP/evaluations
$COLLECT --models s42=$G/rlvr_s42_v2 s43=$G/rlvr_h20_s43_v1 s44=$G/rlvr_h20_s44_v1 --out $OUT/rlvr_3seeds_greedy_v1.md \
  2> $OUT/rlvr_3seeds_greedy_v1.err
echo "reports in $OUT"
