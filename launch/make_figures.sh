#!/bin/bash
# Report figures (PDF + PNG) and figures_data.json (every plotted number) from the run and evaluation artifacts.
#   launch/make_figures.sh <out dir>
set -euo pipefail
source "$RLC_REPO/launch/common.sh"
: "${RLC_PLOT_PY:?set RLC_PLOT_PY (python with matplotlib) in config/paths.env}"
mkdir -p "$1"
"$RLC_PLOT_PY" "$RLC_REPO/report/make_figures.py" "$1"
