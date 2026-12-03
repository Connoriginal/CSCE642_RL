#!/bin/bash
# Score the tests of one or more evaluated models (CPU only; run on a compute node for many models):
# MATH-500, AIME 2024, GPQA (lib/score_local_v2.py), IFEval and IFBench (rlcourse/instruct/eval_*.py score) and the
# puzzles (rlcourse/eval/score_puzzles.py). Outputs go next to the generations: <eval dir>/scores_<bench>,
# <eval dir>/puzzles_scores. A benchmark that is already scored or attempted (its output or log exists), or whose
# generations are missing, is skipped and reported. AgentDojo and AgentHarm write their own metrics during evaluation.
#   launch/score_eval.sh <eval dir> [<eval dir> ...]        e.g. $RLC_EXP/evaluations_t1/rlvr_s42_v2
#   BENCHES="math500 gpqa" launch/score_eval.sh <eval dir>   (subset)
set -uo pipefail
source "$RLC_REPO/launch/common.sh"
export PYTHONPATH=$RLC_VERL_DIR:$RLC_LIB VERL_USE_EXTERNAL_PLUGINS=none PYTHONHASHSEED=0 CUDA_VISIBLE_DEVICES=
D=$RLC_ROOT/datasets
score_one() {
  local E=$1 b=$2 rc
  if [ $b = puzzles ]; then
    [ -d $E/puzzles/episodes ] || { echo "$E $b: no episodes, skipped"; return; }
    [ -e $E/puzzles_scores ] || [ -e $E/puzzles_scores.log ] && { echo "$E $b: already scored or attempted, skipped"; return; }
    "$RLC_PY" "$RLC_CODE/eval/score_puzzles.py" --run-dir $E/puzzles --artifact-root "$RLC_ROOT" --out $E/puzzles_scores \
      > $E/puzzles_scores.log 2>&1; rc=$?
  else
    [ -s $E/gen_$b/generations.jsonl ] || { echo "$E $b: no generations, skipped"; return; }
    [ -e $E/scores_$b ] || [ -e $E/scores_$b.log ] && { echo "$E $b: already scored or attempted, skipped"; return; }
    case $b in
      math500|aime2024) "$RLC_PY" "$RLC_LIB/score_local_v2.py" --task math --input $D/math_eval_20261113_v1/$b.jsonl \
          --generations $E/gen_$b --repo "$RLC_REPO" --out $E/scores_$b --verifier-timeout 120 > $E/scores_$b.log 2>&1 ;;
      gpqa) "$RLC_PY" "$RLC_LIB/score_local_v2.py" --task science --input $D/science_prompts_20261113_v1/splits/science/eval.jsonl \
          --generations $E/gen_gpqa --repo "$RLC_REPO" --out $E/scores_gpqa > $E/scores_gpqa.log 2>&1 ;;
      ifeval|ifbench) (cd "$RLC_CODE/instruct" && PYTHONPATH=$PYTHONPATH:$RLC_CODE/instruct "$RLC_PY" eval_$b.py score \
          --generations $E/gen_$b/generations.jsonl --out $E/scores_$b > $E/scores_$b.log 2>&1) ;;
      *) echo "unknown bench $b"; return ;;
    esac; rc=$?
  fi
  echo "$E $b rc=$rc"
}
for E in "$@"; do
  ( for b in ${BENCHES:-math500 aime2024 gpqa ifeval ifbench puzzles}; do score_one "${E%/}" $b; done ) &
done
wait
