#!/bin/bash
# Build every training and test input of the experiments into a NEW experiment directory (CPU, minutes).
#   launch/build_data.sh <new experiment dir>        (the report used $RLC_ROOT/mixed_20261128_v1 = $RLC_EXP)
# Inputs: the frozen upstream datasets under $RLC_ROOT/datasets (math, GPQA, puzzles, UltraFeedback, Arena-Hard;
# builders in lib/, see README.md "Setup"), HF snapshots in $HF_HOME (OpenScience, RLVR-IFeval, IFEval, IFBench,
# the student tokenizer), the AgentDoG/AgentHarm data ($RLC_AGENTDOG_DATA, $RLC_AGENTHARM_DATA) and the AlpacaEval
# raw files in $RLC_ALPACAEVAL_RAW (setup/fetch_alpacaeval.sh), copied to <exp>/openended/raw.
# Every builder refuses to overwrite and writes a manifest with input hashes.
set -euo pipefail
source "$RLC_REPO/launch/common.sh"
E=${1:?usage: build_data.sh <new experiment dir>}
test ! -e "$E" || { echo "$E exists; refusing to overwrite" >&2; exit 1; }
mkdir -p "$E/openended/raw" "$E/openended/gen"
export PYTHONPATH=$RLC_CODE:$RLC_LIB:$RLC_VERL_DIR PYTHONHASHSEED=0 HF_HUB_OFFLINE=1
TOK=$(rlc_model student)
H=$HF_HOME/hub
set -x
# Science (nvidia/OpenScience OS-Q3-235B-4 @7bd0437e, 4-option MCQ; GPQA-Diamond overlap removed)
"$RLC_PY" "$RLC_CODE/science/build_dataset.py" \
  --source-file "$H/datasets--nvidia--OpenScience/snapshots/7bd0437e4756f761768fe7e5cebeaa75480a4fd6/OS-Q3-235B-4.jsonl" \
  --out "$E/science" --tokenizer-dir "$TOK"
# Instruction following (allenai/RLVR-IFeval @47c03c73) and the IFEval / IFBench test prompts
(cd "$RLC_CODE/instruct" && "$RLC_PY" build_data.py --out "$E/instruct/data")
ln -s data/train.parquet "$E/instruct/train.parquet"; ln -s data/dev.parquet "$E/instruct/dev.parquet"
(cd "$RLC_CODE/instruct" && "$RLC_PY" eval_ifeval.py build --out "$E/instruct/eval/ifeval_prompts.jsonl" \
  && "$RLC_PY" eval_ifbench.py build --out "$E/instruct/eval/ifbench_prompts.jsonl")
# Safety agent (AgentDoG RL environments, AdvancedNLP split)
(cd "$RLC_CODE" && "$RLC_PY" -m safety.build_data --out-dir "$E/safety")
# Mixed training set: 5,000 train / 300 dev over six tasks (math and puzzles from $RLC_ROOT/datasets)
"$RLC_PY" "$RLC_CODE/build_mixed.py" --artifact-root "$RLC_ROOT" --exp-dir "$E" --out "$E/data_v1" --tokenizer "$TOK"
# Puzzle tests: 500 unseen maps per puzzle at horizons 10/20/40
"$RLC_PY" "$RLC_CODE/eval/build_puzzle_eval.py" --artifact-root "$RLC_ROOT" --out "$E/puzzle_eval_v1"
# Open-ended tests (AlpacaEval 2.0, Arena-Hard-Auto v2.0) and training prompts (UltraFeedback, test overlap removed)
cp "${RLC_ALPACAEVAL_RAW:?set it in config/paths.env}/alpaca_eval.json" "$RLC_ALPACAEVAL_RAW/alpaca_eval_clf.txt" "$E/openended/raw/"
"$RLC_PY" "$RLC_CODE/openended/build_alpacaeval.py" --raw "$E/openended/raw/alpaca_eval.json" --out "$E/openended/alpacaeval_prompts.jsonl"
"$RLC_PY" "$RLC_CODE/openended/arena_hard.py" build --src "$RLC_ROOT/datasets/arena_hard_v2_20261130" \
  --prompts "$E/openended/arenahard_v2_prompts.jsonl" --baseline-dir "$E/openended/gen/arenahard_official_baseline"
"$RLC_PY" "$RLC_CODE/openended/build_train.py" --ultrafeedback "$RLC_ROOT/datasets/ultrafeedback_binarized_20261130" \
  --arena-hard "$RLC_ROOT/datasets/arena_hard_v2_20261130/hf/data/arena-hard-v2.0/question.jsonl" \
  --alpacaeval "$E/openended/alpacaeval_prompts.jsonl" --tokenizer "$TOK" --out "$E/data_openended_v1"
set +x
echo "built $E"
