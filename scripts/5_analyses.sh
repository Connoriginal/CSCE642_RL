#!/bin/bash
# Step 5, after step 4 finished: the failure analysis (Figure fig_failure; 60 failed items per model and test, judged
# by DeepSeek-V4-Flash in 4 shards of 2 GPUs, ~15 min each) and the OPD reverse-KL / entropy checks on open-ended
# prompts (Section 4.1, fig_entropy; 1 GPU, ~10 min each). Outputs use the report's names under $RLC_EXP/reports and
# are never overwritten.
#   scripts/5_analyses.sh
set -euo pipefail
source "$(dirname "$0")/common.sh"
rlc_wait_check "rlcs_|rlcj_|rlcf_" "scoring, judge or analysis"
F=$RLC_EXP/reports/failure_analysis; K=$RLC_EXP/reports/opd_kl; X=$RLC_EXP
mkdir -p "$F" "$K"
if [ -e "$F/items_v1/shard3.jsonl" ]; then echo "$F/items_v1 exists; failure items not rebuilt"
elif [ -e "$F/items_v1" ]; then echo "$F/items_v1 is incomplete (failed build?); rename it to items_v1_FAILED_<reason>" >&2; exit 1
else
  PYTHONPATH=$RLC_CODE:$RLC_LIB "$RLC_PY" "$RLC_CODE/eval/failure_analysis.py" build --artifact-root "$RLC_ROOT" \
    --eval-root "$X/evaluations_t1" --oe-gen-root "$X/openended/gen_t1" --oe-judge-root "$X/openended/judge_t1" --out "$F/items_v1"
  "$RLC_PY" -c 'import sys; L=open(sys.argv[1]).readlines(); [open(f"{sys.argv[2]}/shard{i}.jsonl","w").writelines(L[i::4]) for i in range(4)]' \
    "$F/items_v1/items.jsonl" "$F/items_v1"
fi
for i in 0 1 2 3; do
  [ -e "$F/judge_v1_shard$i" ] && { echo "failure shard $i exists, skipped"; continue; }
  j=$(ITEMS=$F/items_v1/shard$i.jsonl OUT=$F/judge_v1_shard$i SUMMARY=$F/summary_v1_shard$i sbatch --parsable \
    $(rlc_gres 2) --time=02:00:00 --job-name=rlcf_failure_$i --output=$F/judge_v1_shard$i.slurm-%j.out --export=ALL \
    "$L/failure_analysis.sbatch"); echo "failure shard $i $j"
done
if [ -e "$K/opd_kl_check_v1" ]; then echo "opd_kl_check_v1 exists, skipped"
else j=$(OUT=$K/opd_kl_check_v1 sbatch --parsable $(rlc_gres 1) --time=02:00:00 --job-name=rlcf_opd_kl --output=$K/opd_kl_check_v1.slurm-%j.out \
  --export=ALL "$L/opd_kl_check.sbatch"); echo "opd_kl_check_v1 $j"; fi
if [ -e "$K/opd_entropy_check_v1" ]; then echo "opd_entropy_check_v1 exists, skipped"
else j=$(OUT=$K/opd_entropy_check_v1 STUDENTS="student=$(rlc_model student) oe_opd_t8b=$X/exports/oe_opd_t8b_s42_v1 \
oe_opd_t14b=$X/exports/oe_opd_t14b_s42_v1 oe_rm=$X/exports/oe_rm_s42_v1 teacher8b_self=$(rlc_model teacher_8b) \
teacher14b_self=$(rlc_model teacher_14b)" sbatch --parsable $(rlc_gres 1) --time=02:00:00 --job-name=rlcf_opd_entropy \
  --output=$K/opd_entropy_check_v1.slurm-%j.out --export=ALL "$L/opd_kl_check.sbatch"); echo "opd_entropy_check_v1 $j"; fi
echo "next: scripts/6_reports.sh after these jobs (rlcf_*) have finished"
