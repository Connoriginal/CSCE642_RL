#!/bin/bash
# Step 4, after step 3 finished: score the tests (one CPU job), judge AlpacaEval (gemma-4-31B, 1 GPU, ~15 min per
# model) and Arena-Hard (DeepSeek-V4-Flash, 2 GPUs, ~1 hour per pair, 3 pairs per job). Outputs that exist are
# skipped, so the script can be rerun to fill in what is missing.
#   scripts/4_score_judge.sh
set -euo pipefail
source "$(dirname "$0")/common.sh"
rlc_wait_check "rlce_|rlcs_|rlcj_" "evaluation, scoring or judge"
O=$RLC_EXP/openended; TAG=$(date +%Y%m%d_%H%M%S)
# Scoring: all sampled evaluations and the greedy RLVR seeds (already-scored tests are skipped by score_eval.sh)
DIRS=()
while read -r d; do if [ -d "$d/gen_math500" ]; then DIRS+=("$d"); fi; done < <(rlc_live_dirs "$RLC_EXP/evaluations_t1")
for n in $GREEDY_MODELS; do if [ -d "$RLC_EXP/evaluations/$n" ]; then DIRS+=("$RLC_EXP/evaluations/$n"); fi; done
if [ ${#DIRS[@]} = 0 ]; then echo "no evaluations to score"
else j=$(sbatch --parsable --time=04:00:00 --cpus-per-task=32 --mem=128G --job-name=rlcs_score \
  --output="$RLC_EXP/evaluations_t1/score_$TAG.slurm-%j.out" --export=ALL --wrap "$L/score_eval.sh ${DIRS[*]}")
  echo "scoring $j (${#DIRS[@]} evaluation dirs; tests already scored or attempted are skipped)"; fi
# AlpacaEval: each model vs the post-trained student, both orders
mkdir -p "$O/judge_t1"
for m in $ALPACA_MODELS; do
  out=$O/judge_t1/$m
  [ -e "$out" ] && { echo "alpacaeval $m: exists, skipped"; continue; }
  [ -s "$O/gen_t1/$m/generations.jsonl" ] && [ -s "$O/gen_t1/student/generations.jsonl" ] \
    || { echo "alpacaeval $m: no generations (or no student reference), skipped"; continue; }
  j=$(CAND=$O/gen_t1/$m REF=$O/gen_t1/student OUT=$out sbatch --parsable $(rlc_gres 1) --time=04:00:00 --job-name=rlcj_alpaca_$m \
    --output=$out.slurm-%j.out --export=ALL "$L/judge_alpacaeval.sbatch"); echo "alpacaeval $m $j"
done
# Arena-Hard: every evaluated model vs the post-trained student, and the open-ended OPD runs vs open-ended RLHF
J=$O/judge_arenahard_ds_t1; G=$O/gen_arenahard_t1
mkdir -p "$J"
PAIRS=()
while read -r d; do m=$(basename "$d"); [ "$m" = student ] || PAIRS+=("$G/$m $G/student $J/${m}_vs_student"); done \
  < <(rlc_live_dirs "$G")
for t in t8b t14b; do for v in "" _lr5e-6; do
  PAIRS+=("$G/oe_opd_${t}${v}_s42_v1 $G/oe_rm_s42_v1 $J/oe_opd_${t}${v}_vs_oe_rm"); done; done
TODO=()
for p in "${PAIRS[@]}"; do
  read -r c r o <<< "$p"
  if [ -e "$o" ] || [ -e "$o.log" ]; then echo "arenahard $(basename "$o"): exists, skipped"
  elif [ ! -s "$c/generations.jsonl" ] || [ ! -s "$r/generations.jsonl" ]; then echo "arenahard $(basename "$o"): no generations, skipped"
  else TODO+=("$p"); fi
done
for ((i = 0; i < ${#TODO[@]}; i += 3)); do
  f=$J/pairs_${TAG}_$((i / 3)).txt
  printf '%s\n' "${TODO[@]:i:3}" > "$f"
  j=$(PAIRS=$f sbatch --parsable $(rlc_gres 2) --time=06:00:00 --job-name=rlcj_arenahard_$((i / 3)) --output="${f%.txt}.slurm-%j.out" \
    --export=ALL "$L/judge_arenahard.sbatch"); echo "arenahard $f $j"
done
echo "next: scripts/5_analyses.sh after the scoring and judge jobs (rlcs_*, rlcj_*) have finished"
