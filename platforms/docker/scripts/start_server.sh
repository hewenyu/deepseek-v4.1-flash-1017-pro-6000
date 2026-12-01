#!/usr/bin/env bash
# ==============================================================================
# Docker-Native 4x RTX PRO 6000 Blackwell (sm_120) SGLang Server Launcher
#
# Works on Lium.io, RunPod, Vast.ai, and bare-metal Docker hosts.
#
# Key features baked in from INC-05..INC-16:
#   - Real container cgroup memory.max preflight (INC-14)
#   - Pinned CUDA 13.0 nvcc + cu13/lib64 + runtime libcuda.so stub (INC-08, INC-13)
#   - Standalone SM120 patches: flash_mla_sm120 + sitecustomize (INC-07, INC-09, INC-16)
#   - Lightweight 3-shard DSpark draft symlink dir (00044/45/46, 7.4 GiB) (INC-15)
#   - Cross-NUMA PCIe safe NCCL defaults (NCCL_P2P_DISABLE=1 + --disable-custom-all-reduce)
#   - Unified 3-protocol API on single PORT (OpenAI Chat, Responses, Anthropic Messages)
#
# Environment variables:
#   MODEL_DIR              (default: /workspace/models/DeepSeek-V4.1-Flash-1017)
#   CACHE_DIR              (default: /workspace/cache — mount persistent volume to reuse JIT!)
#   STATE_DIR              (default: /workspace/state)
#   AUTO_DOWNLOAD          (default: 0; set 1 to auto-download weights if missing)
#   HOST / PORT            (default: 0.0.0.0 / 8000)
#   SERVED_MODEL_NAME      (default: deepseek-v4.1-flash)
#   ENABLE_API_KEY         (default: 1; generates random key if API_KEY unset)
#   API_KEY                (optional explicit Bearer / x-api-key secret)
#   MEMORY_FRACTION        (default: 0.85)
#   CONTEXT_LENGTH         (default: 409600)
#   CHUNKED_PREFILL_SIZE   (default: 2048)
#   MAX_RUNNING_REQUESTS   (default: 8)
#   MAX_TOTAL_TOKENS       (optional, e.g. 4200000)
#   NCCL_P2P_DISABLE       (default: 1 — safe for 4x PCIe cross-NUMA SYS nodes; set 0 on single-root)
#   EXTRA_SGLANG_ARGS      (optional extra CLI flags appended to launch_server)
# ==============================================================================
set -euo pipefail

# Ensure SGLang venv & CUDA paths are active even under non-login SSH (e.g. `lium exec`)
[ -f /etc/profile.d/dsv41_runtime.sh ] && source /etc/profile.d/dsv41_runtime.sh
export PATH="/opt/sglang/bin:/usr/local/cuda/bin:${PATH}"

PYTHON_BIN="${PYTHON_BIN:-$(command -v python3)}"
ADAPTER_DIR="${ADAPTER_DIR:-/opt/dsv41-adapter}"
MODEL_DIR="${MODEL_DIR:-/workspace/models/DeepSeek-V4.1-Flash-1017}"
CACHE_DIR="${CACHE_DIR:-/workspace/cache}"
STATE_DIR="${STATE_DIR:-/workspace/state}"
AUTO_DOWNLOAD="${AUTO_DOWNLOAD:-0}"

HOST="${HOST:-0.0.0.0}"
PORT="${PORT:-8000}"
SERVED_MODEL_NAME="${SERVED_MODEL_NAME:-deepseek-v4.1-flash}"
ENABLE_API_KEY="${ENABLE_API_KEY:-1}"
API_KEY_FILE="${API_KEY_FILE:-${STATE_DIR}/api-key}"
MEMORY_FRACTION="${MEMORY_FRACTION:-0.85}"
CONTEXT_LENGTH="${CONTEXT_LENGTH:-409600}"
CHUNKED_PREFILL_SIZE="${CHUNKED_PREFILL_SIZE:-2048}"
MAX_RUNNING_REQUESTS="${MAX_RUNNING_REQUESTS:-8}"
MAX_TOTAL_TOKENS="${MAX_TOTAL_TOKENS:-}"
NCCL_P2P_DISABLE="${NCCL_P2P_DISABLE:-1}"
NCCL_IB_DISABLE="${NCCL_IB_DISABLE:-1}"
EXTRA_SGLANG_ARGS="${EXTRA_SGLANG_ARGS:-}"

mkdir -p \
  "${CACHE_DIR}/tmp" \
  "${CACHE_DIR}/hf_home/hub" \
  "${CACHE_DIR}/triton_cache" \
  "${CACHE_DIR}/torch_extensions" \
  "${CACHE_DIR}/flashinfer_cache" \
  "${CACHE_DIR}/deepgemm_cache" \
  "${CACHE_DIR}/dspark-draft" \
  "${STATE_DIR}"

export TMPDIR="${CACHE_DIR}/tmp"
export HF_HOME="${HF_HOME:-${CACHE_DIR}/hf_home}"
export HUGGINGFACE_HUB_CACHE="${HUGGINGFACE_HUB_CACHE:-${HF_HOME}/hub}"
export TRITON_CACHE_DIR="${TRITON_CACHE_DIR:-${CACHE_DIR}/triton_cache}"
export TORCH_EXTENSIONS_DIR="${TORCH_EXTENSIONS_DIR:-${CACHE_DIR}/torch_extensions}"
export FLASHINFER_WORKSPACE_BASE="${FLASHINFER_WORKSPACE_BASE:-${CACHE_DIR}/flashinfer_cache}"
export DG_JIT_CACHE_DIR="${DG_JIT_CACHE_DIR:-${CACHE_DIR}/deepgemm_cache}"
export TORCH_CUDA_ARCH_LIST="${TORCH_CUDA_ARCH_LIST:-12.0}"
export PYTHONPATH="${ADAPTER_DIR}${PYTHONPATH:+:${PYTHONPATH}}"
export DSV41_SM120_PATCH=1
export DSV41_ALLOW_UNLOCKED_RAM=1
export SGLANG_ENABLE_DSV41_ENGRAM_HOST_TABLE="${SGLANG_ENABLE_DSV41_ENGRAM_HOST_TABLE:-1}"
export SGLANG_DISABLE_CUDNN_CHECK=1
export PYTORCH_ALLOC_CONF="${PYTORCH_ALLOC_CONF:-expandable_segments:True}"
export NCCL_P2P_DISABLE="${NCCL_P2P_DISABLE}"
export NCCL_IB_DISABLE="${NCCL_IB_DISABLE}"
export NCCL_ASYNC_ERROR_HANDLING=1
export NCCL_DEBUG="${NCCL_DEBUG:-WARN}"

echo "============================================================"
echo "[1/4] Hardware, Cgroup Memory & Driver Preflight"
echo "============================================================"
nvidia-smi --query-gpu=index,name,memory.total,compute_cap,driver_version --format=csv
GPU_COUNT=$(nvidia-smi --query-gpu=name --format=csv,noheader | wc -l | tr -d ' ')
if [ "${GPU_COUNT}" -lt 4 ]; then
  echo "[ERROR] Detected ${GPU_COUNT} GPUs; expected 4x RTX PRO 6000 (TP=4 / EP=4)." >&2
  exit 1
fi

HOST_MEM_GIB=$(awk '/MemTotal:/ {printf "%.1f", $2/1024/1024}' /proc/meminfo)
CGROUP_LIMIT_BYTES=""
CGROUP_CURR_BYTES=""
if [ -r /sys/fs/cgroup/memory.max ]; then
  CGROUP_LIMIT_BYTES=$(cat /sys/fs/cgroup/memory.max)
  CGROUP_CURR_BYTES=$(cat /sys/fs/cgroup/memory.current 2>/dev/null || echo "")
elif [ -r /sys/fs/cgroup/memory/memory.limit_in_bytes ]; then
  CGROUP_LIMIT_BYTES=$(cat /sys/fs/cgroup/memory/memory.limit_in_bytes)
  CGROUP_CURR_BYTES=$(cat /sys/fs/cgroup/memory/memory.usage_in_bytes 2>/dev/null || echo "")
fi

if [ -n "${CGROUP_LIMIT_BYTES}" ] && [ "${CGROUP_LIMIT_BYTES}" != "max" ] && [ "${CGROUP_LIMIT_BYTES}" -lt 9000000000000000 ] 2>/dev/null; then
  CGROUP_LIMIT_GIB=$(awk "BEGIN {printf \"%.1f\", ${CGROUP_LIMIT_BYTES}/1073741824}")
  CGROUP_CURR_GIB=$(awk "BEGIN {printf \"%.1f\", ${CGROUP_CURR_BYTES:-0}/1073741824}")
  echo "Memory: Host=${HOST_MEM_GIB} GiB | Container cgroup limit=${CGROUP_LIMIT_GIB} GiB (used=${CGROUP_CURR_GIB} GiB)"
  if awk "BEGIN {exit !(${CGROUP_LIMIT_GIB} < 250)}"; then
    echo "[WARN] Effective cgroup memory limit (${CGROUP_LIMIT_GIB} GiB) is < 250 GiB; Host-RAM Engram (~189 GiB) may OOM!" >&2
  fi
else
  echo "Memory: Host=${HOST_MEM_GIB} GiB | Container cgroup limit=unlimited"
fi

SHM_GB=$(df -k /dev/shm | awk 'NR==2 {printf "%.1f", $2/1024/1024}')
echo "/dev/shm: ${SHM_GB} GiB | ulimit -l: $(ulimit -l) | nvcc: $(nvcc --version | tail -n 1)"

echo "============================================================"
echo "[2/4] Model Weights & DSpark 3-Shard Draft Preparation"
echo "============================================================"
if [ ! -f "${MODEL_DIR}/model.safetensors.index.json" ]; then
  if [ "${AUTO_DOWNLOAD}" = "1" ]; then
    echo "[INFO] Model not found at ${MODEL_DIR}; AUTO_DOWNLOAD=1 triggering download ..."
    MODEL_DIR="${MODEL_DIR}" WORK_DIR="${CACHE_DIR}" bash /opt/dsv41/docker/download_model.sh
  else
    echo "[ERROR] Model not found at ${MODEL_DIR}." >&2
    echo "        Mount your weights to ${MODEL_DIR}, run 'download' first, or set AUTO_DOWNLOAD=1." >&2
    exit 1
  fi
fi

# INC-15: Build lightweight 3-shard symlink dir (mtp.* shards only, ~7.4 GiB)
DSPARK_DRAFT_DIR="${CACHE_DIR}/dspark-draft"
"${PYTHON_BIN}" - "${MODEL_DIR}" "${DSPARK_DRAFT_DIR}" <<'PYEOF'
import json, os, pathlib, sys

src = pathlib.Path(sys.argv[1])
dst = pathlib.Path(sys.argv[2])
dst.mkdir(parents=True, exist_ok=True)

idx = json.loads((src / "model.safetensors.index.json").read_text(encoding="utf-8"))
wmap = idx.get("weight_map", {})
mtp_map = {k: v for k, v in wmap.items() if k.startswith("mtp.")}
mtp_shards = sorted(set(mtp_map.values()))
if not mtp_shards:
    sys.exit(0)

for item in dst.iterdir():
    if item.is_symlink() or item.is_file():
        item.unlink()

for item in src.iterdir():
    name = item.name
    if name == "model.safetensors.index.json":
        continue
    if name.endswith(".safetensors") and name not in mtp_shards:
        continue
    os.symlink(item, dst / name)

(dst / "model.safetensors.index.json").write_text(
    json.dumps({"metadata": idx.get("metadata", {}), "weight_map": mtp_map}, indent=2),
    encoding="utf-8",
)
print(f"[DSPARK] Prepared 3-shard draft symlink dir {dst}: {mtp_shards} ({len(mtp_map)} tensors)")
PYEOF

echo "============================================================"
echo "[3/4] API Key & SGLang CLI Capability Detection"
echo "============================================================"
if [ "${ENABLE_API_KEY}" = "1" ]; then
  if [ -z "${API_KEY:-}" ]; then
    if [ -s "${API_KEY_FILE}" ]; then
      API_KEY="$(tr -d '[:space:]' < "${API_KEY_FILE}")"
    else
      API_KEY="$("${PYTHON_BIN}" -c "import secrets; print('sk-dsv41-' + secrets.token_urlsafe(32))")"
      umask 077
      printf '%s\n' "${API_KEY}" > "${API_KEY_FILE}"
      chmod 600 "${API_KEY_FILE}"
      echo "[INFO] Generated API key at ${API_KEY_FILE} (chmod 600)."
    fi
  fi
  echo "[INFO] API key enforcement enabled (key length=${#API_KEY})."
fi

HELP_TEXT=$("${PYTHON_BIN}" -m sglang.launch_server --help 2>&1 || true)
has_flag() {
  # INC-10: Use here-string to avoid SIGPIPE(141) under set -o pipefail
  grep -q -- "$1" <<< "${HELP_TEXT}"
}

ARGS=(
  --model-path "${MODEL_DIR}"
  --served-model-name "${SERVED_MODEL_NAME}"
  --trust-remote-code
  --load-format safetensors
  --tp 4
  --ep-size 4
  --attention-backend dsv4
  --moe-runner-backend flashinfer_mxfp4
  --mem-fraction-static "${MEMORY_FRACTION}"
  --chunked-prefill-size "${CHUNKED_PREFILL_SIZE}"
  --context-length "${CONTEXT_LENGTH}"
  --max-running-requests "${MAX_RUNNING_REQUESTS}"
  --min-free-slots-delay 1
  --random-seed 0
  --speculative-algorithm DSPARK
  --speculative-dspark-block-size 5
  --host "${HOST}"
  --port "${PORT}"
)

if [ -f "${DSPARK_DRAFT_DIR}/model.safetensors.index.json" ] && has_flag "--speculative-draft-model-path"; then
  ARGS+=(--speculative-draft-model-path "${DSPARK_DRAFT_DIR}")
fi

if has_flag "--cuda-graph-max-bs-decode"; then
  ARGS+=(--cuda-graph-max-bs-decode "${MAX_RUNNING_REQUESTS}")
elif has_flag "--cuda-graph-max-bs"; then
  ARGS+=(--cuda-graph-max-bs "${MAX_RUNNING_REQUESTS}")
fi

has_flag "--enable-decoder-swa-bounded-replay" && ARGS+=(--enable-decoder-swa-bounded-replay)
has_flag "--enable-response-store" && ARGS+=(--enable-response-store)
has_flag "--tool-call-parser" && ARGS+=(--tool-call-parser deepseekv41)
if has_flag "--reasoning-parser"; then
  if grep -q "deepseek-v41" <<< "${HELP_TEXT}"; then
    ARGS+=(--reasoning-parser deepseek-v41)
  else
    ARGS+=(--reasoning-parser deepseek-r1)
  fi
fi

if [ "${NCCL_P2P_DISABLE}" = "1" ] && has_flag "--disable-custom-all-reduce"; then
  ARGS+=(--disable-custom-all-reduce)
fi

if has_flag "--engram-config"; then
  ARGS+=(--engram-config '{"placement": "cpu"}')
fi

[ -n "${MAX_TOTAL_TOKENS}" ] && ARGS+=(--max-total-tokens "${MAX_TOTAL_TOKENS}")
[ -n "${API_KEY:-}" ] && ARGS+=(--api-key "${API_KEY}")

if [ -n "${EXTRA_SGLANG_ARGS}" ]; then
  # shellcheck disable=SC2206
  EXTRA_ARR=(${EXTRA_SGLANG_ARGS})
  ARGS+=("${EXTRA_ARR[@]}")
fi

echo "============================================================"
echo "[4/4] Launching SGLang 3-Protocol Server on ${HOST}:${PORT}"
echo "      Endpoints: /v1/chat/completions | /v1/responses | /v1/messages"
echo "============================================================"
exec "${PYTHON_BIN}" -m sglang.launch_server "${ARGS[@]}"
