#!/bin/bash
# Pip overlays used on PYTHONPATH by the training/eval jobs (installed --no-deps into $RLC_OVERLAY_DIR, so the
# conda env stays untouched). Versions as recorded for the report runs.
set -euo pipefail
: "${RLC_OVERLAY_DIR:?source config/paths.env first}" "${RLC_PY:?}"
IF=$RLC_OVERLAY_DIR/if_deps_v1; PZ=$RLC_OVERLAY_DIR/puzzle_deps_v3
test ! -e "$IF" || { echo "$IF exists" >&2; exit 1; }
test ! -e "$PZ" || { echo "$PZ exists" >&2; exit 1; }
# Instruction-following checkers (versions follow allenai/IFBench uv.lock @488918665d53) + NLTK data
"$RLC_PY" -m pip install --no-deps --target "$IF" langdetect==1.0.9 nltk==3.9.2 immutabledict==4.2.2 emoji==2.15.0 \
  syllapy==0.8.0 joblib==1.5.3 'ifbench @ git+https://github.com/allenai/IFBench.git@488918665d53f867fa908a293769ec6e71e74aec'
PYTHONPATH=$IF "$RLC_PY" -c "import nltk; [nltk.download(r, download_dir='$IF/nltk_data') for r in ('punkt','punkt_tab','stopwords','averaged_perceptron_tagger_eng')]"
echo "$IF/nltk_data" > "$IF/NLTK_DATA_PATH"
# FrozenLake / Sokoban environments (RAGEN); all 12,000 frozen maps reproduce with these versions
"$RLC_PY" -m pip install --no-deps --target "$PZ" gym==0.26.2 gymnasium==1.4.0 gym-sokoban==0.0.6 matplotlib==3.11.2 \
  cloudpickle==3.1.3 contourpy==1.4.0 cycler==0.12.1 farama-notifications==0.0.6 fonttools==4.69.1 gym-notices==0.1.0 \
  imageio==2.38.2 kiwisolver==1.5.1 pyparsing==3.3.3
