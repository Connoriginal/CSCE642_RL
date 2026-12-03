#!/bin/bash -l
#SBATCH --no-requeue
#SBATCH --nodes=1
#SBATCH --ntasks=1
#SBATCH --cpus-per-task=8
#SBATCH --mem=64G
# Merge the final FSDP actor checkpoint of a run into an HF directory (CPU only) and record file hashes.
#   RUN_DIR=<run dir> STEP=250 OUT=<new export dir> sbatch --time=01:00:00 --export=ALL launch/export_hf.sbatch
set -euo pipefail
: "${RUN_DIR:?}" "${STEP:?}" "${OUT:?}"
source "$RLC_REPO/launch/common.sh"
CK=$RUN_DIR/checkpoints/global_step_$STEP/actor
test "$(cat $RUN_DIR/checkpoints/latest_checkpointed_iteration.txt)" = "$STEP"
test -d "$CK"; test ! -e "$OUT"
CUDA_VISIBLE_DEVICES= PYTHONPATH=$RLC_VERL_DIR VERL_USE_EXTERNAL_PLUGINS=none "$RLC_PY" -m verl.model_merger merge \
  --backend fsdp --local_dir "$CK" --target_dir "$OUT"
"$RLC_PY" - "$RUN_DIR" "$STEP" "$OUT" <<'PYEOF'
import hashlib, json, sys, pathlib
run, step, out = sys.argv[1], int(sys.argv[2]), pathlib.Path(sys.argv[3])
h = lambda p: hashlib.sha256(p.read_bytes()).hexdigest()
rec = {"run_dir": run, "step": step, "checkpoint": f"{run}/checkpoints/global_step_{step}/actor",
       "files": {p.name: h(p) for p in sorted(out.iterdir()) if p.is_file()}}
(out.parent / (out.name + ".export.json")).write_text(json.dumps(rec, indent=2) + "\n")
print(json.dumps(rec, indent=1))
PYEOF
