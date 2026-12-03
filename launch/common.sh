# Shared helpers for the launchers. Sourced, never run. Every variable comes from config/paths.env, which the
# submitting shell must have sourced (sbatch passes the environment on with --export=ALL).
: "${RLC_REPO:?source config/paths.env first}" "${RLC_ROOT:?}" "${RLC_EXP:?}" "${RLC_PY:?}" "${RLC_VERL_DIR:?}" "${HF_HOME:?}"

RLC_CODE=$RLC_REPO/rlcourse
RLC_LIB=$RLC_REPO/lib
VERL_COMMIT=76e837e0bfcb18b380a66c0ba56ef9f0ac840f09

# Path of a pinned model from config/models.json (HF snapshot or $RLC_ROOT-relative directory).
rlc_model() {
  "$RLC_PY" -c 'import json,os,sys
m=json.load(open(sys.argv[1]))[sys.argv[2]]
if "local" in m: print(os.path.join(os.environ["RLC_ROOT"], m["local"]))
else: print(os.path.join(os.environ["HF_HOME"], "hub", "models--" + m["hf"].replace("/", "--"), "snapshots", m["revision"]))' \
    "$RLC_REPO/config/models.json" "$1"
}

# --gres option for N GPUs (the launchers carry no GPU type; RLC_GPU_TYPE in config/paths.env picks one).
rlc_gres() { echo "--gres=gpu:${RLC_GPU_TYPE:+$RLC_GPU_TYPE:}$1"; }

# Refuse to start unless every allocated GPU is idle in two samples 30 s apart.
rlc_require_idle_gpus() {
  : "${CUDA_VISIBLE_DEVICES:?no GPU allocated}"
  local i
  for i in 1 2; do
    nvidia-smi -i "$CUDA_VISIBLE_DEVICES" --query-gpu=index,utilization.gpu,memory.used --format=csv,noheader,nounits \
      | tee /dev/stderr | awk -F, '{ if ($2+0 > 1 || $3+0 >= 1024) { print "allocated GPU not idle" > "/dev/stderr"; exit 1 } }'
    [ $i = 1 ] && sleep 30
  done
  return 0
}

# Runtime environment for GPU jobs: offline HF, caches, verl on the path, no flashinfer sampler JIT (needs nvcc).
rlc_gpu_env() {
  export PATH=$(dirname "$RLC_PY"):$PATH
  export HF_HUB_OFFLINE=1 TRANSFORMERS_OFFLINE=1 VLLM_USE_FLASHINFER_SAMPLER=0
  export PYTHONPATH=$RLC_CODE:$RLC_LIB:$RLC_VERL_DIR
  unset ROCR_VISIBLE_DEVICES HIP_VISIBLE_DEVICES   # verl fails when both GPU selectors are set
}

rlc_check_verl() {
  test "$(git -C "$RLC_VERL_DIR" rev-parse HEAD)" = "$VERL_COMMIT" || { echo "verl is not at $VERL_COMMIT" >&2; return 1; }
  test -z "$(git -C "$RLC_VERL_DIR" status --porcelain)" || { echo "verl checkout is modified" >&2; return 1; }
}

rlc_code_version() {
  echo "code_commit=$(git -C "$RLC_REPO" rev-parse HEAD 2>/dev/null || echo none) dirty=$(git -C "$RLC_REPO" status --porcelain 2>/dev/null | wc -l)"
}

# Start a vLLM judge server from a judge config (rlcourse/openended/judge_config_*.json) on a job-specific port.
# Sets JUDGE_URL; the server is stopped when the job exits.
rlc_start_judge_server() {
  local judge=$1 cfg=$2 log=$3
  test -f "$judge/config.json"
  if [ -n "${RLC_CUDA_HOME:-}" ]; then   # DeepGEMM (DeepSeek-V4 kernels) JIT needs CUDA_HOME and a writable cache
    export CUDA_HOME=$RLC_CUDA_HOME DG_JIT_CACHE_DIR=$XDG_CACHE_HOME/deep_gemm
    mkdir -p "$DG_JIT_CACHE_DIR"
  fi
  local port=$((23000 + SLURM_JOB_ID % 16000)) extra maxlen maxseq tp
  mapfile -t extra < <("$RLC_PY" -c 'import json,sys; [print(x) for x in json.load(open(sys.argv[1]))["server_args"]]' "$cfg")
  read -r maxlen maxseq tp < <("$RLC_PY" -c 'import json,sys; c=json.load(open(sys.argv[1])); print(c["max_model_len"], c["server_max_num_seqs"], c["server_tensor_parallel_size"])' "$cfg")
  vllm serve "$judge" --served-model-name judge --host 127.0.0.1 --port $port --dtype bfloat16 --tensor-parallel-size $tp \
    --distributed-executor-backend mp --max-model-len $maxlen --max-num-seqs $maxseq --gpu-memory-utilization .90 \
    --seed 0 --generation-config vllm "${extra[@]}" > "$log" 2>&1 &
  RLC_JUDGE_PID=$!
  trap 'kill "$RLC_JUDGE_PID" 2>/dev/null || true; wait "$RLC_JUDGE_PID" 2>/dev/null || true' EXIT
  local i
  for i in $(seq 1 360); do
    curl --noproxy '*' -sf "http://127.0.0.1:$port/health" >/dev/null && break
    kill -0 "$RLC_JUDGE_PID" 2>/dev/null || { tail -50 "$log"; return 1; }
    sleep 5
  done
  curl --noproxy '*' -sf "http://127.0.0.1:$port/health" >/dev/null
  JUDGE_URL=http://127.0.0.1:$port/v1
  echo "judge server ready $(date -Is)"
}
