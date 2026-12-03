#!/bin/bash -l
#SBATCH --no-requeue
#SBATCH --nodes=1
#SBATCH --ntasks=1
#SBATCH --cpus-per-task=28
#SBATCH --mem=240G
# Response-level failure analysis (rlcourse/eval/failure_analysis.py judge + summarize) with DeepSeek-V4-Flash-0731
# served by vLLM (TP 2), same server settings as the Arena-Hard judge. Build ITEMS first (CPU; 60 failures per
# model x test, 20% repeated for judge self-agreement), split them into 4 shards (one job each), then summarize all
# shards together:
#   $RLC_PY rlcourse/eval/failure_analysis.py build --artifact-root $RLC_ROOT --eval-root $RLC_EXP/evaluations_t1 \
#     --oe-gen-root $RLC_EXP/openended/gen_t1 --oe-judge-root $RLC_EXP/openended/judge_t1 --out <items dir>
#   $RLC_PY -c 'import sys; L=open(sys.argv[1]).readlines(); [open(f"{sys.argv[2]}/shard{i}.jsonl","w").writelines(L[i::4]) for i in range(4)]' <items dir>/items.jsonl <items dir>
#   ITEMS=<items dir>/shard<i>.jsonl OUT=<judge dir i> SUMMARY=<summary dir i> sbatch ... launch/failure_analysis.sbatch
#   $RLC_PY rlcourse/eval/failure_analysis.py summarize --items <items dir>/items.jsonl \
#     --judgments <judge dir 0>,<judge dir 1>,<judge dir 2>,<judge dir 3> --out <summary dir>   (used by Figure 2)
#   ITEMS=<items.jsonl> OUT=<new judge dir> SUMMARY=<new summary dir> \
#     sbatch $(rlc_gres 2) --time=HH:MM:SS --output=<log> --export=ALL launch/failure_analysis.sbatch
set -euo pipefail
: "${ITEMS:?}" "${OUT:?}" "${SUMMARY:?}"
source "$RLC_REPO/launch/common.sh"
test ! -e "$OUT"; test ! -e "$SUMMARY"
mkdir -p "$(dirname "$OUT")" "$(dirname "$SUMMARY")"
CFG=$RLC_CODE/openended/judge_config_dsv4flash.json
rlc_require_idle_gpus
rlc_gpu_env
echo "host=$(hostname) job=$SLURM_JOB_ID gpus=$CUDA_VISIBLE_DEVICES $(rlc_code_version) start=$(date -Is)"
rlc_start_judge_server "$(rlc_model judge_deepseek)" "$CFG" "$(dirname "$OUT")/vllm_judge_${SLURM_JOB_ID}.log"
"$RLC_PY" "$RLC_CODE/eval/failure_analysis.py" judge --items "$ITEMS" --server-url "$JUDGE_URL" --judge-config "$CFG" --out "$OUT"
"$RLC_PY" "$RLC_CODE/eval/failure_analysis.py" summarize --items "$ITEMS" --judgments "$OUT" --out "$SUMMARY"
echo "end=$(date -Is)"
