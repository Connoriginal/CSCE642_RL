#!/bin/bash
# Build the base student $RLC_ROOT/models/qwen3_1p7b_base_instcfg_v1: Qwen3-1.7B-Base weights with the post-trained
# Qwen3-1.7B's config, generation config and tokenizer (chat template, stop tokens), so that the two starting points
# differ only in their weights. Base and post-trained config.json differ only in eos_token_id and
# max_position_embeddings. CPU, seconds; needs both snapshots in $HF_HOME (setup/download_models.py).
#   launch/prepare_base_model.sh
set -euo pipefail
source "$RLC_REPO/launch/common.sh"
OUT=$(rlc_model base); W=$(rlc_model base_weights); C=$(rlc_model student)
test ! -e "$OUT" || { echo "$OUT exists; refusing to overwrite" >&2; exit 1; }
mkdir -p "$OUT"
cp -L "$W/model.safetensors" "$OUT/"
for f in config.json generation_config.json tokenizer_config.json tokenizer.json vocab.json merges.txt; do cp -L "$C/$f" "$OUT/"; done
cat > "$OUT/PROVENANCE.md" <<MD
# Qwen3-1.7B-Base weights with the post-trained Qwen3-1.7B's non-weight files
- model.safetensors: $W (copied unchanged)
- config.json, generation_config.json, tokenizer files: $C
- Built $(date -Is) by launch/prepare_base_model.sh
MD
(cd "$OUT" && sha256sum model.safetensors config.json generation_config.json tokenizer_config.json tokenizer.json vocab.json merges.txt > SHA256SUMS)
cat "$OUT/SHA256SUMS"
