#!/bin/bash
# Submit every test for one model. Default = the report protocol: sampled decoding (temperature 1.0, top_p 1.0, as in
# training rollouts) into $RLC_EXP/evaluations_t1/<name>, $RLC_EXP/openended/gen_t1/<name> and gen_arenahard_t1/<name>.
# Samples per prompt: AIME 16, MATH-500 4, GPQA 4; IFEval, IFBench, AlpacaEval, Arena-Hard, puzzles, AgentDojo,
# AgentHarm 1. GREEDY=1: greedy decoding (temperature 0, one sample) into $RLC_EXP/evaluations/<name>, without the
# open-ended tests (used for the RLVR seed comparison in the Limitations).
#   launch/submit_eval.sh <name> <model dir> <model_id> <revision> [big] [--after <job id>]
#   ("big": 2 GPUs for AgentHarm and puzzles, for the 14B teacher; TIME=HH:MM:SS overrides the 8 h limit of the
#   single-turn jobs, e.g. for base OPD students that rarely stop generating)
# Examples: submit_eval.sh rlvr_s42_v2 $RLC_EXP/exports/rlvr_s42_v2 rlcourse/rlvr_s42_v2 export:rlvr_s42_v2:step250
#           submit_eval.sh student $HF_HOME/hub/models--Qwen--Qwen3-1.7B/snapshots/70d244cc86ccca08cf5af4e1e306ecf908b1ad5e Qwen/Qwen3-1.7B 70d244cc86ccca08cf5af4e1e306ecf908b1ad5e
set -euo pipefail
source "$RLC_REPO/launch/common.sh"
NAME=$1; MODEL=$2; MID=$3; REV=$4; shift 4
BIG=""; AFTER=""
while [ $# -gt 0 ]; do case $1 in big) BIG=1; shift;; --after) AFTER=$2; shift 2;; *) echo "unknown $1" >&2; exit 2;; esac; done
D=${AFTER:+--dependency=afterok:$AFTER --kill-on-invalid-dep=yes}
O=$RLC_EXP/openended; L=$RLC_REPO/launch
if [ "${GREEDY:-0}" = 1 ]; then T=0; E=$RLC_EXP/evaluations/$NAME; declare -A NS=([math500]=1 [aime2024]=1 [gpqa]=1 [ifeval]=1 [ifbench]=1)
else T=1.0; E=$RLC_EXP/evaluations_t1/$NAME; declare -A NS=([math500]=4 [aime2024]=16 [gpqa]=4 [ifeval]=1 [ifbench]=1); fi
test ! -e "$E" || { echo "$E exists; refusing to overwrite" >&2; exit 1; }
if [ "${GREEDY:-0}" != 1 ]; then for od in $O/gen_t1/$NAME $O/gen_arenahard_t1/$NAME; do
  test ! -e $od || { echo "$od exists; refusing to overwrite" >&2; exit 1; }; done; fi
mkdir -p "$E"
declare -A IN=([math500]=$RLC_ROOT/datasets/math_eval_20261113_v1/math500.jsonl [aime2024]=$RLC_ROOT/datasets/math_eval_20261113_v1/aime2024.jsonl
  [gpqa]=$RLC_ROOT/datasets/science_prompts_20261113_v1/splits/science/eval.jsonl [ifeval]=$RLC_EXP/instruct/eval/ifeval_prompts.jsonl
  [ifbench]=$RLC_EXP/instruct/eval/ifbench_prompts.jsonl)
for b in math500 aime2024 gpqa ifeval ifbench; do
  j=$(MODEL=$MODEL MODEL_ID=$MID REVISION=$REV INPUT=${IN[$b]} OUT=$E/gen_$b TEMPERATURE=$T TOP_P=1.0 SAMPLES=${NS[$b]} \
    sbatch --parsable $D $RLC_SBATCH_EXCLUDE $(rlc_gres 1) --time=${TIME:-08:00:00} --job-name=rlce_${NAME}_$b --output=$E/gen_$b.slurm-%j.out \
    --export=ALL $L/gen_single.sbatch); echo "$b $j"
done
if [ "${GREEDY:-0}" != 1 ]; then
  mkdir -p $O/gen_t1 $O/gen_arenahard_t1
  for b in alpacaeval arenahard; do
    inp=$O/alpacaeval_prompts.jsonl; od=$O/gen_t1/$NAME
    [ $b = arenahard ] && { inp=$O/arenahard_v2_prompts.jsonl; od=$O/gen_arenahard_t1/$NAME; }
    j=$(MODEL=$MODEL MODEL_ID=$MID REVISION=$REV INPUT=$inp OUT=$od TEMPERATURE=$T TOP_P=1.0 SAMPLES=1 \
      sbatch --parsable $D $RLC_SBATCH_EXCLUDE $(rlc_gres 1) --time=${TIME:-08:00:00} --job-name=rlce_${NAME}_$b --output=$od.slurm-%j.out \
      --export=ALL $L/gen_single.sbatch); echo "$b $j"
  done
fi
G=($(rlc_gres 1)); [ -n "$BIG" ] && G=($(rlc_gres 2) --cpus-per-task=28 --mem=240G)
for b in agentdojo agentharm; do
  GG=($(rlc_gres 1)); [ $b = agentharm ] && GG=("${G[@]}")
  j=$(BENCH=$b MODEL=$MODEL OUT=$E/$b TEMPERATURE=$T TOP_P=1.0 sbatch --parsable $D $RLC_SBATCH_EXCLUDE "${GG[@]}" \
    --job-name=rlce_${NAME}_$b --output=$E/$b.slurm-%j.out --export=ALL $L/eval_safety.sbatch); echo "$b $j"
done
if [ "${GREEDY:-0}" = 1 ]; then $L/puzzle_eval_overrides.sh "$MODEL" $E/puzzles $E/puzzles.overrides.json >/dev/null
else $L/puzzle_eval_overrides.sh "$MODEL" $E/puzzles $E/puzzles.overrides.json 1.0 >/dev/null
  grep -q '"actor_rollout_ref.rollout.val_kwargs.temperature=1.0"' $E/puzzles.overrides.json; fi
PG=($(rlc_gres 1) --cpus-per-task=14 --mem=120G)
if [ -n "$BIG" ]; then sed -i 's/"trainer.n_gpus_per_node=1"/"trainer.n_gpus_per_node=2"/' $E/puzzles.overrides.json; PG=($(rlc_gres 2) --cpus-per-task=28 --mem=240G); fi
j=$(RUN_DIR=$E/puzzles OVERRIDES=$E/puzzles.overrides.json METHOD=puzzle_eval sbatch --parsable $D $RLC_SBATCH_EXCLUDE "${PG[@]}" \
  --time=06:00:00 --chdir=$E --job-name=rlce_${NAME}_puzzles --output=$E/puzzles.slurm-%j.out --export=ALL $L/train.sbatch); echo "puzzles $j"
