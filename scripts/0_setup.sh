#!/bin/bash
# Step 0 (login node, network; once per machine): external code, pip overlays, models and HF datasets, AlpacaEval raw
# files, and the base student. Steps whose output already exists are skipped. Needs config/paths.env and the
# Python environments of README.md "Setup" (RLC_PY, RLC_INSPECT_BIN, RLC_PLOT_PY).
#   scripts/0_setup.sh
# Disk: about 200 GB in $HF_HOME (student, teachers, reward model, two judges), a few GB under $RLC_ROOT.
set -euo pipefail
source "$(dirname "$0")/common.sh"
cd "$RLC_REPO"
setup/fetch_external.sh
if [ -e "$RLC_OVERLAY_DIR/if_deps_v1" ] && [ -e "$RLC_OVERLAY_DIR/puzzle_deps_v3" ]; then echo "overlays exist; skipped"
else setup/install_overlays.sh; fi
"$RLC_PY" setup/download_models.py
if [ -e "$RLC_ALPACAEVAL_RAW/alpaca_eval.json" ] && [ -e "$RLC_ALPACAEVAL_RAW/alpaca_eval_clf.txt" ]; then
  echo "AlpacaEval raw files exist; skipped"
elif [[ $RLC_ALPACAEVAL_RAW/ == "$RLC_EXP"/* ]]; then
  echo "RLC_ALPACAEVAL_RAW is inside RLC_EXP, which step 1 must create itself; put it elsewhere" >&2; exit 1
else setup/fetch_alpacaeval.sh; fi
if [ -e "$(rlc_model base)" ]; then echo "base student exists; skipped"; else launch/prepare_base_model.sh; fi
rlc_check_verl && echo "setup done; the frozen upstream datasets must also be in $RLC_ROOT/datasets (README.md, Setup 5)"
