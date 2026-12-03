# Sourced by scripts/*.sh, never run: loads config/paths.env (unless the calling shell already did) and the launcher helpers, and defines the model lists
# of the report.
SCRIPTS_DIR=$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)
if [ -z "${RLC_REPO:-}" ]; then   # not sourced yet by the calling shell
  test -f "$SCRIPTS_DIR/../config/paths.env" || { echo "config/paths.env missing: copy config/paths.env.example and fill it in" >&2; exit 1; }
  source "$SCRIPTS_DIR/../config/paths.env"
fi
source "$RLC_REPO/launch/common.sh"
L=$RLC_REPO/launch

# Training runs in config/runs.json order ("name init" per line).
rlc_runs() {
  "$RLC_PY" -c 'import json,sys
for k, v in json.load(open(sys.argv[1])).items():
    if not k.startswith("_"): print(k, v["init"])' "$RLC_REPO/config/runs.json"
}

# RLVR seeds 43/44 are evaluated greedily only (Limitations); every other run gets the full sampled evaluation.
SEED_RUNS="rlvr_h20_s43_v1 rlvr_h20_s44_v1"
GREEDY_MODELS="rlvr_s42_v2 $SEED_RUNS"
# Models judged on AlpacaEval against the post-trained student (the base-start models were not).
ALPACA_MODELS="teacher8b teacher14b rlvr_s42_v2 opd_s42_v2 opd_t14b_s42_v1 rm_s42_v2 opdtask_l01_t8b_s42_v1
  opdtask_l01_t14b_s42_v1 rlvr2opd_t8b_s42_v1 rlvr2opd_t14b_s42_v1 oe_opd_t8b_s42_v1 oe_opd_t14b_s42_v1 oe_rm_s42_v1
  oe_opd_t8b_lr5e-6_s42_v1 oe_opd_t14b_lr5e-6_s42_v1"

# Evaluated models that are not training runs: key in config/models.json, and "big" for 2-GPU AgentHarm/puzzles.
declare -A FIXED_MODEL=([student]=student [teacher8b]=teacher_8b [teacher14b]=teacher_14b [base_student]=base)
declare -A FIXED_BIG=([teacher8b]=big [teacher14b]=big)

# "<model_id> <revision>" recorded in evaluation manifests for a config/models.json key.
rlc_model_label() {
  "$RLC_PY" -c 'import json,sys
m = json.load(open(sys.argv[1]))[sys.argv[2]]
print(m.get("eval_id", m.get("hf")), m.get("eval_revision", m.get("revision")))' "$RLC_REPO/config/models.json" "$1"
}

# Refuse while jobs of an earlier step (or of this step, so a rerun does not submit twice) are still queued or running.
# Fails closed when squeue does not answer. FORCE=1 skips the check.
rlc_wait_check() {  # job-name prefixes as an extended regex (e.g. "rlce_|rlcj_"), description
  [ "${FORCE:-0}" = 1 ] && return 0
  local q n
  q=$(squeue -h -u "$USER" -o %j) || { echo "squeue failed, cannot check for running $2 jobs (FORCE=1 skips the check)" >&2; exit 1; }
  n=$(grep -cE "^($1)" <<< "$q" || true)
  [ "$n" = 0 ] || { echo "$n $2 job(s) still in the queue (squeue -u $USER); wait for them or set FORCE=1" >&2; exit 1; }
}

# Directories under $1 that are not renamed failures (*_FAILED_*).
rlc_live_dirs() { local d; for d in "$1"/*/; do case $d in *_FAILED_*) ;; *) [ -d "$d" ] && echo "${d%/}";; esac; done; }
