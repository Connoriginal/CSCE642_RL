#!/bin/bash
# AlpacaEval 2.0 raw files (network): the 805 instructions (HF dataset tatsu-lab/alpaca_eval @2edc6fad) and the
# official judge template alpaca_eval_clf_gpt4_turbo/alpaca_eval_clf.txt (GitHub @cd543a14), checked by SHA-256.
#   setup/fetch_alpacaeval.sh        -> $RLC_ALPACAEVAL_RAW/{alpaca_eval.json, alpaca_eval_clf.txt}
set -euo pipefail
: "${RLC_ALPACAEVAL_RAW:?source config/paths.env first}" "${RLC_PY:?}"
mkdir -p "$RLC_ALPACAEVAL_RAW"
"$RLC_PY" - "$RLC_ALPACAEVAL_RAW" <<'PY'
import shutil, sys
from huggingface_hub import hf_hub_download
p = hf_hub_download("tatsu-lab/alpaca_eval", "alpaca_eval.json", repo_type="dataset",
                    revision="2edc6fad8be6b14ea7230aabfd08188da6b8b814")
shutil.copy(p, f"{sys.argv[1]}/alpaca_eval.json")
PY
curl -sfL -o "$RLC_ALPACAEVAL_RAW/alpaca_eval_clf.txt" \
  https://raw.githubusercontent.com/tatsu-lab/alpaca_eval/cd543a14/src/alpaca_eval/evaluators_configs/alpaca_eval_clf_gpt4_turbo/alpaca_eval_clf.txt
cd "$RLC_ALPACAEVAL_RAW" && sha256sum -c - <<'SUMS'
d92b92c51e8f1962a21193abe74e6f727c2bc8286035f4041505ff38a7c3ae51  alpaca_eval.json
784227e6dc2832fc08c43d2c8ea3a308e7523780187a1aaad2f85e30bac85f62  alpaca_eval_clf.txt
SUMS
