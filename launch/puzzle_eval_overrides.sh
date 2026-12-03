#!/bin/bash
# Overrides for a verl val-only run of the frozen puzzle tests with the training loop (rlcourse_puzzle_v2), 1 GPU.
#   launch/puzzle_eval_overrides.sh <model_dir> <run_dir> <out_json> [temperature]
# Greedy without a 4th argument; with T > 0 validation samples with temperature T, top_p 1.0, one sample per map
# (the report uses T = 1.0). Eval response budget 4096 for all horizons and models (horizon 40 needs more than the
# 2048 training budget).
set -euo pipefail
source "$RLC_REPO/launch/common.sh"
PYTHONPATH=$RLC_VERL_DIR VERL_USE_EXTERNAL_PLUGINS=none "$RLC_PY" "$RLC_CODE/mixed_config.py" --method rlvr \
  --data-dir "$RLC_EXP/data_v1" --run-dir "$2" --student "$1" \
  --teacher "$(rlc_model teacher_8b)" --rm "$(rlc_model reward_model)" \
  --extra "data.val_files=\"$RLC_EXP/puzzle_eval_v1/test.parquet\"" data.val_max_samples=-1 \
  trainer.val_only=true trainer.val_before_train=true trainer.n_gpus_per_node=1 trainer.save_freq=-1 \
  data.max_response_length=4096 actor_rollout_ref.rollout.response_length=4096 actor_rollout_ref.rollout.max_model_len=8193 \
  actor_rollout_ref.rollout.gpu_memory_utilization=0.7 \
  ${4:+actor_rollout_ref.rollout.val_kwargs.do_sample=true actor_rollout_ref.rollout.val_kwargs.temperature=$4 actor_rollout_ref.rollout.val_kwargs.top_p=1.0 actor_rollout_ref.rollout.val_kwargs.n=1} \
  --out "$3" --validate-with "$RLC_VERL_DIR"
