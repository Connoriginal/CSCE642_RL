#!/bin/bash
# Clone the pinned external code into $RLC_ROOT/external (login node, network). verl is used unmodified; the training
# launcher refuses to run if the checkout is not exactly at this commit and clean.
set -euo pipefail
: "${RLC_VERL_DIR:?source config/paths.env first}" "${RLC_RAGEN_DIR:?}"
clone() {  # url commit dir
  test ! -e "$3" || { echo "$3 exists; skipped"; return; }
  git clone "$1" "$3" && git -C "$3" checkout --detach "$2"
}
clone https://github.com/volcengine/verl.git 76e837e0bfcb18b380a66c0ba56ef9f0ac840f09 "$RLC_VERL_DIR"
clone https://github.com/mll-lab-nu/RAGEN.git 9d021fc782a4a9e8e047f13c1cd706b32f16d8f2 "$RLC_RAGEN_DIR"
# Sources used only by the parity tests of the vendored IFEval / IFBench / open-instruct checkers
# (rlcourse/instruct/tests): google-research @215d34f3, allenai/IFBench @48891866, allenai/open-instruct @0b0306a9.
# Clone them under $RLC_ROOT/external/{gr_src,ifbench_src,open_instruct_src} to run those tests.
