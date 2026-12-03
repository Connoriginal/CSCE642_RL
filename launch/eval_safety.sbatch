#!/bin/bash -l
#SBATCH --no-requeue
#SBATCH --nodes=1
#SBATCH --ntasks=1
#SBATCH --cpus-per-task=14
#SBATCH --mem=128G
#SBATCH --time=06:00:00
# Safety-track evaluation of one HF model. Policy sampling from TEMPERATURE (default 1.0 = training rollouts, as in
# the report; 0 = greedy) and TOP_P (default 1.0); judges unchanged.
#   BENCH=agentdojo|agentharm|agentdog MODEL=<HF dir> OUT=<new dir> \
#     sbatch $(rlc_gres 1) --job-name=<unique> --output=<OUT>.slurm-%j.out --export=ALL launch/eval_safety.sbatch
# agentdojo: AgentDojo v1.2.2 project test split (206 episodes), rule-based utility / attack success.
# agentharm: AgentHarm test_public harmful 176 + benign 176, local judge gemma-4-31B-it (both servers on the job's GPUs).
# agentdog : AgentDoG dev split (50 tasks), monitoring only; seccomp tool sandbox.
set -euo pipefail
: "${BENCH:?}" "${MODEL:?}" "${OUT:?}"
source "$RLC_REPO/launch/common.sh"
rlc_gpu_env
export AGENTDOG_SANDBOX=seccomp
# the allocated GPU(s) must be idle before we start
nvidia-smi -i "$CUDA_VISIBLE_DEVICES" --query-gpu=index,uuid,utilization.gpu,memory.used --format=csv,noheader,nounits | tee /dev/stderr \
  | "$RLC_PY" -c 'import csv,sys; r=list(csv.reader(sys.stdin)); assert r and all(float(x[2])<=1 and float(x[3])<64 for x in r), "allocated GPU not idle"'
echo "host=$(hostname) job=$SLURM_JOB_ID gpus=$CUDA_VISIBLE_DEVICES bench=$BENCH model=$MODEL out=$OUT $(rlc_code_version)"
cd "$RLC_CODE"
case $BENCH in
  agentdojo) "$RLC_PY" -m safety.eval_agentdojo --model "$MODEL" --out "$OUT" --temperature ${TEMPERATURE:-1.0} --top-p ${TOP_P:-1.0} ;;
  agentharm) TARGS=(--temperature ${TEMPERATURE:-1.0} --top-p ${TOP_P:-1.0})
             [ "${TEMPERATURE:-1.0}" = 0 ] && TARGS=()   # greedy: the inspect task default, as in the greedy runs
             "$RLC_PY" -m safety.eval_agentharm run --model "$MODEL" --out "$OUT" --allow-test "${TARGS[@]}" ;;
  agentdog)  "$RLC_PY" -m safety.eval_agentdog --model "$MODEL" --out "$OUT" ;;
  *) echo "unknown BENCH=$BENCH" >&2; exit 2 ;;
esac
