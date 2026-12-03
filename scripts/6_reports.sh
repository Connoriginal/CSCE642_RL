#!/bin/bash
# Step 6 (CPU, minutes), after step 5 finished: merge the failure-analysis shards, then write the result reports
# behind the report's tables and all figures.
#   scripts/6_reports.sh [reports dir] [figures dir]   (defaults $RLC_EXP/reports_repro, $RLC_EXP/figures_repro)
set -euo pipefail
source "$(dirname "$0")/common.sh"
rlc_wait_check rlcf_ "analysis"
FIG=${2:-$RLC_EXP/figures_repro}
test ! -e "$FIG" || { echo "$FIG exists; refusing to overwrite" >&2; exit 1; }
F=$RLC_EXP/reports/failure_analysis
if [ -e "$F/summary_v1" ]; then echo "$F/summary_v1 exists; not rebuilt"
else PYTHONPATH=$RLC_CODE:$RLC_LIB "$RLC_PY" "$RLC_CODE/eval/failure_analysis.py" summarize --items "$F/items_v1/items.jsonl" \
  --judgments "$F/judge_v1_shard0,$F/judge_v1_shard1,$F/judge_v1_shard2,$F/judge_v1_shard3" --out "$F/summary_v1"; fi
"$L/make_reports.sh" "${1:-$RLC_EXP/reports_repro}"
"$L/make_figures.sh" "$FIG"
echo "reports in ${1:-$RLC_EXP/reports_repro}, figures in $FIG"
