#!/bin/bash
# Submit one report run from config/runs.json: write its overrides, train on 4 GPUs (launch/train.sbatch), then export
# the step-250 checkpoint to $RLC_EXP/exports/<run> (launch/export_hf.sbatch).
#   launch/submit_train.sh <run_name> [--after <job id>] [--time HH:MM:SS]
# A run that starts from another run's export (init "export:<run>") needs that export first: pass the export job id
# of the earlier run with --after. Job ids are appended to $RLC_EXP/<dir>/submit.log.
set -euo pipefail
source "$RLC_REPO/launch/common.sh"
NAME=$1; shift
AFTER=""; TIME=08:00:00
while [ $# -gt 0 ]; do case $1 in --after) AFTER=$2; shift 2;; --time) TIME=$2; shift 2;; *) echo "unknown $1" >&2; exit 2;; esac; done
RUN=$("$RLC_PY" "$RLC_CODE/run_config.py" "$NAME" --print-dir)
test ! -e "$RUN" || { echo "$RUN exists; refusing to overwrite" >&2; exit 1; }
OV=$RUN.overrides.json
mkdir -p "$(dirname "$RUN")"
PYTHONPATH=$RLC_VERL_DIR "$RLC_PY" "$RLC_CODE/run_config.py" "$NAME" --out "$OV" --validate
METHOD=$("$RLC_PY" -c 'import json,sys; print(json.load(open(sys.argv[1]))[sys.argv[2]]["method"])' "$RLC_REPO/config/runs.json" "$NAME")
DEP=${AFTER:+--dependency=afterok:$AFTER --kill-on-invalid-dep=yes}
TJ=$(RUN_DIR=$RUN OVERRIDES=$OV METHOD=$METHOD sbatch --parsable $DEP $RLC_SBATCH_EXCLUDE $(rlc_gres 4) --time=$TIME \
  --chdir="$(dirname "$RUN")" --job-name=rlc_$NAME --output=$RUN.slurm-%j.out --export=ALL "$RLC_REPO/launch/train.sbatch")
mkdir -p "$RLC_EXP/exports"
EJ=$(RUN_DIR=$RUN STEP=250 OUT=$RLC_EXP/exports/$NAME sbatch --parsable --dependency=afterok:$TJ --kill-on-invalid-dep=yes \
  --time=01:00:00 --job-name=rlc_export_$NAME --output=$RLC_EXP/exports/$NAME.slurm-%j.out --export=ALL \
  "$RLC_REPO/launch/export_hf.sbatch")
echo "$NAME train $TJ export $EJ $(date -Is)" | tee -a "$(dirname "$RUN")/submit.log"
