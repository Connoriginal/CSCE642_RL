#!/bin/bash
# Step 3: submit the test generations (launch/submit_eval.sh) for every model of the report, after step 2 finished.
# Default: sampled evaluation (report protocol) of the student, both teachers, the base student and every run except
# the RLVR seeds 43/44, then greedy evaluation of the three RLVR seeds (Limitations). Models whose evaluation
# directory exists are skipped; runs whose export is missing are skipped with a message.
#   scripts/3_eval.sh                  everything
#   scripts/3_eval.sh <name> [...]     selected models (student, teacher8b, teacher14b, base_student, <run>);
#                                      GREEDY=1 for greedy decoding
# Each model is 10 jobs of 1 GPU (2 for AgentHarm and puzzles of the teachers), mostly 1-3 hours. The base OPD
# students (and base OPD-8B->RLVR) rarely stop generating, so their single-turn jobs get 24 hours instead of 8.
set -euo pipefail
source "$(dirname "$0")/common.sh"
rlc_wait_check rlc_ "training/export"
eval_one() {  # name greedy(0|1)
  local name=$1 g=$2 dir id rev big="" time=08:00:00 e
  if [ "$g" = 1 ]; then e=$RLC_EXP/evaluations/$name; else e=$RLC_EXP/evaluations_t1/$name; fi
  [ -e "$e" ] && { echo "$name: $e exists, skipped"; return; }
  if [ "$g" != 1 ]; then local od
    for od in "$RLC_EXP/openended/gen_t1/$name" "$RLC_EXP/openended/gen_arenahard_t1/$name"; do
      [ -e "$od" ] && { echo "$name: $od exists (rename it to *_FAILED_<reason> to rerun), skipped"; return; }
    done
  fi
  if [ -n "${FIXED_MODEL[$name]:-}" ]; then
    dir=$(rlc_model "${FIXED_MODEL[$name]}"); read -r id rev < <(rlc_model_label "${FIXED_MODEL[$name]}")
    big=${FIXED_BIG[$name]:-}
  else
    dir=$RLC_EXP/exports/$name; id=rlcourse/$name; rev=export:$name:step250
    [ -e "$dir.export.json" ] || { echo "$name: no export at $dir, skipped"; return; }
  fi
  case $name in base_opd_t8b_s42_v1|base_opd_t14b_s42_v1|base_opd_t8b2rlvr_s42_v1) time=24:00:00;; esac
  echo "== $name (greedy=$g)"
  GREEDY=$g TIME=$time "$L/submit_eval.sh" "$name" "$dir" "$id" "$rev" $big
}
if [ $# -gt 0 ]; then
  for n in "$@"; do eval_one "$n" "${GREEDY:-0}"; done
else
  for n in student teacher8b teacher14b base_student; do eval_one $n 0; done
  RUNS_TXT=$(rlc_runs)
  while read -r n _; do [[ " $SEED_RUNS " == *" $n "* ]] || eval_one "$n" 0 < /dev/null; done <<< "$RUNS_TXT"
  for n in $GREEDY_MODELS; do eval_one "$n" 1; done
fi
echo "next: scripts/4_score_judge.sh after the evaluation jobs (rlce_*) have finished"
