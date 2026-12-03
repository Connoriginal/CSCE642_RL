#!/bin/bash -l
#SBATCH --no-requeue
#SBATCH --nodes=1
#SBATCH --ntasks=1
#SBATCH --cpus-per-task=14
#SBATCH --mem=160G
# Pairwise AlpacaEval judging of one candidate vs a reference with the local gemma-4-31B-it judge
# (rlcourse/openended/judge_pairwise.py, official alpaca_eval_clf template, both orders).
#   CAND=<gen dir> REF=<gen dir> OUT=<new dir> [LIMIT=N] \
#     sbatch $(rlc_gres 1) --time=HH:MM:SS --job-name=<n> --output=<OUT>.slurm-%j.out --export=ALL launch/judge_alpacaeval.sbatch
set -euo pipefail
: "${CAND:?}" "${REF:?}" "${OUT:?}"
source "$RLC_REPO/launch/common.sh"
O=$RLC_EXP/openended
test ! -e "$OUT" || { echo "$OUT exists; refusing to overwrite" >&2; exit 1; }
mkdir -p "$(dirname "$OUT")"
rlc_require_idle_gpus
rlc_gpu_env
echo "host=$(hostname) job=$SLURM_JOB_ID gpu=$CUDA_VISIBLE_DEVICES cand=$CAND ref=$REF $(rlc_code_version) start=$(date -Is)"
"$RLC_PY" "$RLC_CODE/openended/judge_pairwise.py" --instructions $O/alpacaeval_prompts.jsonl \
  --reference "$REF" --candidate "$CAND" --template "${RLC_ALPACAEVAL_RAW:?}/alpaca_eval_clf.txt" --judge "$(rlc_model judge_gemma)" \
  --out "$OUT" --limit ${LIMIT:-0}
echo "end=$(date -Is)"
