#!/bin/bash -l
#SBATCH --no-requeue
#SBATCH --nodes=1
#SBATCH --ntasks=1
#SBATCH --cpus-per-task=14
#SBATCH --mem=120G
# Test generation for one single-turn benchmark with one model (rlcourse/eval/gen_vllm.py; non-thinking, 32K cap).
# TEMPERATURE (default 1.0 = training rollouts, as in the report; 0 = greedy), TOP_P (default 1.0),
# SAMPLES per prompt (default 1).
#   MODEL=<HF dir> MODEL_ID=<label> REVISION=<rev or export id> INPUT=<eval jsonl> OUT=<new dir> \
#     sbatch $(rlc_gres 1) --time=HH:MM:SS --job-name=<name> --output=<OUT>.slurm-%j.out --export=ALL launch/gen_single.sbatch
set -euo pipefail
: "${MODEL:?}" "${MODEL_ID:?}" "${REVISION:?}" "${INPUT:?}" "${OUT:?}"
source "$RLC_REPO/launch/common.sh"
test ! -e "$OUT" || { echo "$OUT exists; refusing to overwrite" >&2; exit 1; }
rlc_require_idle_gpus
rlc_gpu_env
echo "host=$(hostname) job=$SLURM_JOB_ID gpu=$CUDA_VISIBLE_DEVICES model=$MODEL input=$INPUT $(rlc_code_version) start=$(date -Is)"
"$RLC_PY" "$RLC_CODE/eval/gen_vllm.py" --input "$INPUT" --model "$MODEL" --model-id "$MODEL_ID" \
  --revision "$REVISION" --out "$OUT" --max-input-tokens 4096 --max-new-tokens ${MAX_NEW_TOKENS:-32768} --no-thinking \
  --temperature ${TEMPERATURE:-1.0} --top-p ${TOP_P:-1.0} --samples ${SAMPLES:-1}
echo "end=$(date -Is)"
