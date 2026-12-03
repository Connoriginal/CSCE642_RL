#!/bin/bash -l
#SBATCH --no-requeue
#SBATCH --nodes=1
#SBATCH --ntasks=1
#SBATCH --cpus-per-task=56
#SBATCH --mem=480G
# One verl run (training, or a val-only puzzle evaluation) on the allocated GPUs (4 for training). Use launch/submit_train.sh for the
# report runs; it writes the overrides from config/runs.json and submits this script.
#   RUN_DIR=<new dir> OVERRIDES=<overrides.json> METHOD=<rlvr|opd|rm|puzzle_eval> \
#     sbatch $(rlc_gres 4) --time=HH:MM:SS --job-name=<name> --output=<RUN_DIR>.slurm-%j.out --export=ALL launch/train.sbatch
# Hydra writes outputs/<date>/ into the job's working directory: submit with --chdir outside the repo.
# Watchdog: verl's trainer drops an agent-loop group that raised ("Error in _run_prompt") and keeps training on a
# smaller batch, which silently removes rows; the run is aborted instead (resume_mode=auto resumes after a fix).
set -euo pipefail
: "${RUN_DIR:?}" "${OVERRIDES:?}" "${METHOD:?}"
source "$RLC_REPO/launch/common.sh"
rlc_check_verl
test ! -e "$RUN_DIR" || { echo "$RUN_DIR exists; refusing to overwrite" >&2; exit 1; }
rlc_require_idle_gpus

mkdir -p "$RUN_DIR"
cp "$OVERRIDES" "$RUN_DIR/overrides.json"
rlc_gpu_env
export RAY_TMPDIR=/tmp/ray_${USER}_${SLURM_JOB_ID}
export PYTHONHASHSEED=0 PYTHONDONTWRITEBYTECODE=1 PYTHONUNBUFFERED=1
export VERL_USE_EXTERNAL_PLUGINS=none VERL_USE_EXTERNAL_MODULES=rlc_mixed_loops
export PYTHONPATH=$PYTHONPATH:$RLC_OVERLAY_DIR/puzzle_deps_v3:$RLC_OVERLAY_DIR/if_deps_v1
[ -f "$RLC_OVERLAY_DIR/if_deps_v1/NLTK_DATA_PATH" ] && export NLTK_DATA=$(cat "$RLC_OVERLAY_DIR/if_deps_v1/NLTK_DATA_PATH")
export RLCOURSE_RAGEN_ROOT=$RLC_RAGEN_DIR RLCOURSE_ROLLOUT_LOG_ROOT=$RUN_DIR/episodes
export RLCOURSE_SAFETY_TASK_STORE=$RLC_AGENTDOG_DATA/agentdog_rl_tasks.sqlite AGENTDOG_SANDBOX=seccomp
export RLCOURSE_RM_MAX_LEN=8192 RLCOURSE_RM_MODEL_PATH=$(rlc_model reward_model)
export WANDB_MODE=offline WANDB_DIR=$RUN_DIR WANDB_PROJECT=RLCourse

{ echo "host=$(hostname) job=$SLURM_JOB_ID gpus=$CUDA_VISIBLE_DEVICES method=$METHOD start=$(date -Is)"
  rlc_code_version; git -C "$RLC_REPO" status --short -- rlcourse lib
  sha256sum "$RLC_CODE"/*.py "$RLC_CODE"/*/*.py "$RLC_LIB"/task_reward.py "$RLC_LIB"/puzzle_instances.py 2>/dev/null
  nvidia-smi --query-gpu=index,name,driver_version,memory.total --format=csv
} > "$RUN_DIR/provenance.txt"
"$RLC_PY" -m pip freeze > "$RUN_DIR/pip_freeze.txt" 2>/dev/null || true

mapfile -t ARGS < <("$RLC_PY" -c 'import json,sys; print("\n".join(json.load(open(sys.argv[1]))))' "$OVERRIDES")
set +e
"$RLC_PY" -m verl.trainer.main_ppo "${ARGS[@]}" > "$RUN_DIR/train.log" 2>&1 &
MAIN=$!
while kill -0 $MAIN 2>/dev/null; do
  if grep -q "Error in _run_prompt" "$RUN_DIR/train.log"; then
    echo "WATCHDOG $(date -Is): failed agent-loop group in train.log; aborting run" | tee -a "$RUN_DIR/provenance.txt"
    touch "$RUN_DIR/ABORTED_failed_agent_loop_group"
    kill -INT $MAIN; sleep 90; kill -KILL $MAIN 2>/dev/null
    break
  fi
  sleep 30
done
wait $MAIN
rc=$?
[ -e "$RUN_DIR/ABORTED_failed_agent_loop_group" ] && rc=3
set -e
echo "exit=$rc end=$(date -Is)" | tee -a "$RUN_DIR/provenance.txt"
exit $rc
