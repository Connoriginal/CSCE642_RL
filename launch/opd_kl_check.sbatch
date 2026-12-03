#!/bin/bash -l
#SBATCH --no-requeue
#SBATCH --nodes=1
#SBATCH --ntasks=1
#SBATCH --cpus-per-task=14
#SBATCH --mem=160G
# OPD check on open-ended prompts (rlcourse/eval/opd_kl_check.py): reverse KL of each student to each teacher on the
# student's own samples, and student entropy (report: KL 0.525 -> 0.450, entropy 0.424 -> 0.68-0.79).
#   OUT=<new dir> [STUDENTS="label=dir ..."] [TEACHERS="label=dir ..."] \
#     sbatch $(rlc_gres 1) --time=HH:MM:SS --job-name=<n> --output=<OUT>.slurm-%j.out --export=ALL launch/opd_kl_check.sbatch
set -euo pipefail
: "${OUT:?}"
source "$RLC_REPO/launch/common.sh"
test ! -e "$OUT" || { echo "$OUT exists; refusing to overwrite" >&2; exit 1; }
mkdir -p "$(dirname "$OUT")"
rlc_require_idle_gpus
rlc_gpu_env
X=$RLC_EXP; ST=$(rlc_model student)
STUDENTS=${STUDENTS:-"student=$ST oe_opd_t8b=$X/exports/oe_opd_t8b_s42_v1 oe_opd_t14b=$X/exports/oe_opd_t14b_s42_v1 oe_rm=$X/exports/oe_rm_s42_v1 mixed_opd_t8b=$X/exports/opd_s42_v2 mixed_opd_t14b=$X/exports/opd_t14b_s42_v1"}
TEACHERS=${TEACHERS:-"t8b=$(rlc_model teacher_8b) t14b=$(rlc_model teacher_14b)"}
echo "host=$(hostname) job=$SLURM_JOB_ID $(rlc_code_version) start=$(date -Is)"
echo "students: $STUDENTS"; echo "teachers: $TEACHERS"
"$RLC_PY" "$RLC_CODE/eval/opd_kl_check.py" --tokenizer "$ST" --students $STUDENTS --teachers $TEACHERS \
  --train $X/data_openended_v1/train.parquet --dev $X/data_openended_v1/dev.parquet \
  --pool $RLC_ROOT/datasets/ultrafeedback_binarized_20261130/data/test_gen-00000-of-00001.parquet --out "$OUT"
echo "end=$(date -Is)"
