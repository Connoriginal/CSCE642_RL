#!/bin/bash
# Step 1 (CPU, minutes): build every training and test input into $RLC_EXP (must not exist yet).
#   scripts/1_build_data.sh
set -euo pipefail
source "$(dirname "$0")/common.sh"
"$L/build_data.sh" "$RLC_EXP"
