#!/bin/bash
# Step 2: submit the training runs of config/runs.json (default: all 22) to Slurm. Each run trains on 4 GPUs (under
# 1 hour) and is then exported (step 250) to $RLC_EXP/exports/<run>. A run that starts from another run's export
# waits for that export job (Slurm dependency) when both are submitted together; otherwise the export must exist.
# Runs that were already submitted (run directory or overrides file exists) are skipped.
#   scripts/2_train.sh                 all runs
#   scripts/2_train.sh <run> [...]     selected runs
# Job ids: $RLC_EXP/runs/submit.log and $RLC_EXP/runs/base/submit.log.
set -euo pipefail
source "$(dirname "$0")/common.sh"
declare -A INIT EXPORT_JOB
ORDER=()
RUNS_TXT=$(rlc_runs)
while read -r name init; do INIT[$name]=$init; ORDER+=("$name"); done <<< "$RUNS_TXT"
if [ $# -gt 0 ]; then SEL=("$@"); else SEL=("${ORDER[@]}"); fi
for n in "${SEL[@]}"; do [ -n "${INIT[$n]:-}" ] || { echo "unknown run $n" >&2; exit 2; }; done
submit() {
  local name=$1 init=${INIT[$1]} after=() line rd
  rd=$("$RLC_PY" "$RLC_CODE/run_config.py" "$name" --print-dir)
  if [ -e "$rd" ] || [ -e "$rd.overrides.json" ]; then echo "$name: already submitted ($rd), skipped"; return; fi
  if [[ $init == export:* ]]; then
    local src=${init#export:}
    if [ -n "${EXPORT_JOB[$src]:-}" ]; then after=(--after "${EXPORT_JOB[$src]}")
    elif [ ! -e "$RLC_EXP/exports/$src.export.json" ]; then
      echo "$name starts from $src's export, which is neither finished nor submitted here" >&2; exit 1; fi
  fi
  line=$("$L/submit_train.sh" "$name" "${after[@]}" | tail -1)
  echo "$line"
  EXPORT_JOB[$name]=$(awk '{print $5}' <<< "$line")
}
for n in "${SEL[@]}"; do [[ ${INIT[$n]} == export:* ]] || submit "$n"; done   # from the student or base first
for n in "${SEL[@]}"; do if [[ ${INIT[$n]} == export:* ]]; then submit "$n"; fi; done
echo "done (${#SEL[@]} runs); next: scripts/3_eval.sh after the export jobs (rlc_export_*) have finished"
