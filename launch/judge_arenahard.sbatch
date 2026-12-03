#!/bin/bash -l
#SBATCH --no-requeue
#SBATCH --nodes=1
#SBATCH --ntasks=1
#SBATCH --cpus-per-task=28
#SBATCH --mem=240G
# Arena-Hard-Auto v2.0 judging with DeepSeek-V4-Flash-0731 served by vLLM (TP 2; settings in
# rlcourse/openended/judge_config_dsv4flash.json) and rlcourse/openended/arena_hard.py (--backend server).
# PAIRS is a file with one "CAND_GEN_DIR REF_GEN_DIR OUT_DIR" per line, judged one after another.
#   PAIRS=<file> [LIMIT=N] sbatch $(rlc_gres 2) --time=HH:MM:SS --job-name=<n> --output=<log>.slurm-%j.out --export=ALL launch/judge_arenahard.sbatch
set -euo pipefail
: "${PAIRS:?}"
source "$RLC_REPO/launch/common.sh"
CFG=$RLC_CODE/openended/judge_config_dsv4flash.json
while read -r C_ R_ O_; do [ -z "$C_" ] && continue; test ! -e "$O_" && test ! -e "$O_.log" || { echo "$O_ (or its log) exists; refusing to overwrite" >&2; exit 1; }; mkdir -p "$(dirname "$O_")"; done < "$PAIRS"
rlc_require_idle_gpus
rlc_gpu_env
echo "host=$(hostname) job=$SLURM_JOB_ID gpus=$CUDA_VISIBLE_DEVICES $(rlc_code_version) start=$(date -Is)"
rlc_start_judge_server "$(rlc_model judge_deepseek)" "$CFG" "$(dirname "$PAIRS")/vllm_judge_${SLURM_JOB_ID}.log"
while read -r C_ R_ O_; do
  [ -z "$C_" ] && continue
  echo "judge $C_ vs $R_ -> $O_ $(date -Is)"
  "$RLC_PY" "$RLC_CODE/openended/arena_hard.py" judge --backend server --server-url "$JUDGE_URL" --judge-config "$CFG" \
    --src "$RLC_ROOT/datasets/arena_hard_v2_20261130" --prompts "$RLC_EXP/openended/arenahard_v2_prompts.jsonl" \
    --reference "$R_" --candidate "$C_" --judge "$(rlc_model judge_deepseek)" --out "$O_" --limit ${LIMIT:-0} \
    > "$O_.log" 2>&1 && rc=0 || rc=$?
  echo "done $O_ rc=$rc $(date -Is)"   # a failed pair is logged and the next pair still runs
done < "$PAIRS"
echo "end=$(date -Is)"
