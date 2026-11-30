#!/usr/bin/env bash
# ==============================================================================
# Stage 2 - Step 3: 启动 4 x RTX PRO 6000 Blackwell (sm_120) SGLang 服务
# - 固定模型路径: /root/autodl-fs/models/DeepSeek-V4.1-Flash-1017
# - TP=4 / EP=4，默认监听 0.0.0.0:6008（对接 AutoDL 自定义服务，可通过 PORT= 覆盖）
# - Host RAM 强制存放 Engram 表（优先 SGLang 原生 CPU Engram；mlock 受限自动降级）
# - 严禁启用 B200 (sm_100) 专属算子（如 --enable-nvidia-megakernel）
# - 保留 SM120 / 视觉多模态 / DSpark block=5 投机解码与三协议 API + API_KEY 鉴权
# - 默认启用双 NUMA PCIe 安全通信（NCCL_P2P_DISABLE=1）+ AutoFS 189 GiB Engram 顺序预热
# ==============================================================================
set -euo pipefail

if [ -f /etc/profile.d/dsv41.sh ]; then
  source /etc/profile.d/dsv41.sh
elif [ -f /root/autodl-tmp/env_stage2.sh ]; then
  source /root/autodl-tmp/env_stage2.sh
fi

if [ -z "${VENV_DIR:-}" ]; then
  if [ -x /opt/dsv41-venv/bin/python ]; then
    VENV_DIR="/opt/dsv41-venv"
  else
    VENV_DIR="/root/autodl-tmp/venv"
  fi
fi
if [ -z "${ADAPTER_DIR:-}" ]; then
  if [ -d /opt/dsv41-adapter ]; then
    ADAPTER_DIR="/opt/dsv41-adapter"
  else
    ADAPTER_DIR="/root/autodl-tmp/dsv41-adapter"
  fi
fi
MODEL_DIR="${MODEL_DIR:-/root/autodl-fs/models/DeepSeek-V4.1-Flash-1017}"
LOG_DIR="${LOG_DIR:-/root/autodl-tmp/logs}"
STATE_DIR="${STATE_DIR:-/root/autodl-tmp/state}"
API_KEY_FILE="${API_KEY_FILE:-${STATE_DIR}/api-key}"
ENABLE_API_KEY="${ENABLE_API_KEY:-1}"
LOG_FILE="${LOG_DIR}/sglang_server.log"

# 确保新开机（从自定义镜像启动）时 /root/autodl-tmp 下的运行时缓存目录均存在
mkdir -p \
  /root/autodl-tmp/tmp \
  /root/autodl-tmp/hf_home/hub \
  /root/autodl-tmp/cache \
  /root/autodl-tmp/triton_cache \
  /root/autodl-tmp/torch_extensions \
  /root/autodl-tmp/flashinfer_cache \
  /root/autodl-tmp/deepgemm_cache \
  "${LOG_DIR}" "${STATE_DIR}"

HOST="${HOST:-0.0.0.0}"
PORT="${PORT:-6008}"
SERVED_MODEL_NAME="${SERVED_MODEL_NAME:-deepseek-v4.1-flash}"
MEMORY_FRACTION="${MEMORY_FRACTION:-0.85}"
CHUNKED_PREFILL_SIZE="${CHUNKED_PREFILL_SIZE:-2048}"
CONTEXT_LENGTH="${CONTEXT_LENGTH:-409600}"
MAX_RUNNING_REQUESTS="${MAX_RUNNING_REQUESTS:-8}"
MAX_TOTAL_TOKENS="${MAX_TOTAL_TOKENS:-}" # 可选，例如 4200000
STARTUP_TIMEOUT_SEC="${STARTUP_TIMEOUT_SEC:-7200}"
NCCL_HANG_TIMEOUT_SEC="${NCCL_HANG_TIMEOUT_SEC:-600}"
PREWARM_ENGRAM="${PREWARM_ENGRAM:-1}"

# 优先使用 venv 内置 CUDA 13 toolkit（deep_gemm 在 SM120 上要求 nvcc >= 12.9，而 AutoDL 镜像默认 /usr/local/cuda 为 12.8）
CU13_HOME=$(echo "${VENV_DIR}"/lib/python*/site-packages/nvidia/cu13 | awk '{print $1}')
if [ -x "${CU13_HOME}/bin/nvcc" ]; then
  export CUDA_HOME="${CU13_HOME}"
  export CUDA_PATH="${CU13_HOME}"
  export PATH="${CU13_HOME}/bin:${PATH}"
  export LD_LIBRARY_PATH="${CU13_HOME}/lib:${LD_LIBRARY_PATH:-}"
fi

# 启用 SM120 PagedIndexerMetadata 补丁
export PYTHONPATH="${ADAPTER_DIR}${PYTHONPATH:+:${PYTHONPATH}}"
export DSV41_SM120_PATCH=1
# 默认关闭网络代理，避免干扰本机回环 / NCCL
unset http_proxy https_proxy all_proxy HTTP_PROXY HTTPS_PROXY ALL_PROXY || true

mkdir -p "${LOG_DIR}" "${STATE_DIR}"

# 自动生成或读取强随机 API Key（0600 权限保存在 /root/autodl-tmp/state/api-key，绝不入库）
if [ "${ENABLE_API_KEY}" = "1" ]; then
  if [ -n "${API_KEY:-}" ]; then
    umask 077
    printf '%s\n' "${API_KEY}" > "${API_KEY_FILE}"
    chmod 600 "${API_KEY_FILE}"
  elif [ -s "${API_KEY_FILE}" ]; then
    API_KEY="$(tr -d '[:space:]' < "${API_KEY_FILE}")"
  else
    umask 077
    API_KEY="sk-ds41-$("${VENV_DIR}/bin/python" -c 'import secrets; print(secrets.token_urlsafe(32))')"
    printf '%s\n' "${API_KEY}" > "${API_KEY_FILE}"
    chmod 600 "${API_KEY_FILE}"
  fi
  echo "[AUTH] API Key 已就绪（已安全持久化至 ${API_KEY_FILE}，权限 0600）"
fi

if [ ! -x "${VENV_DIR}/bin/python" ]; then
  echo "[ERROR] 未找到虚拟环境 ${VENV_DIR}，请先执行 01_setup_venv.sh" >&2
  exit 1
fi
if [ ! -f "${MODEL_DIR}/model.safetensors.index.json" ]; then
  echo "[ERROR] 未找到模型权重索引: ${MODEL_DIR}/model.safetensors.index.json" >&2
  exit 1
fi

echo "============================================================"
echo "启动前硬件与内存检查"
echo "============================================================"
nvidia-smi --query-gpu=index,name,memory.used,memory.total --format=csv
free -h
ULIMIT_L=$(ulimit -l)
echo "ulimit -l = ${ULIMIT_L}"

# 检查真实容器内存配额（优先 cgroup v2/v1 memory.max，避免误信宿主机 /proc/meminfo 1TiB 导致 page cache 顶满触发 direct-reclaim 抖动）
HOST_MEM_TOTAL_GIB=$(awk '/MemTotal:/ {printf "%.1f", $2/1024/1024}' /proc/meminfo)
HOST_MEM_AVAIL_GIB=$(awk '/MemAvailable:/ {printf "%.1f", $2/1024/1024}' /proc/meminfo)
EFFECTIVE_MEM_LIMIT_GIB="${HOST_MEM_TOTAL_GIB}"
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
  if awk "BEGIN {exit !(${CGROUP_LIMIT_GIB} < ${HOST_MEM_TOTAL_GIB})}"; then
    EFFECTIVE_MEM_LIMIT_GIB="${CGROUP_LIMIT_GIB}"
  fi
  echo "内存配额检查: 宿主机 MemTotal=${HOST_MEM_TOTAL_GIB} GiB (Avail ${HOST_MEM_AVAIL_GIB} GiB) | 容器 cgroup 真实上限=${CGROUP_LIMIT_GIB} GiB (当前已用 ${CGROUP_CURR_GIB} GiB)"
  # 若重启前残留模型分片 Page Cache 占用了 > 40% 的 cgroup 限额，先清理以防 194 GiB Engram + 新加载分片瞬间撞墙
  if awk "BEGIN {exit !(${CGROUP_CURR_GIB} > ${EFFECTIVE_MEM_LIMIT_GIB} * 0.40)}"; then
    echo "[PRECLEAN] 容器 cgroup 当前已用 ${CGROUP_CURR_GIB}/${EFFECTIVE_MEM_LIMIT_GIB} GiB，先释放模型分片陈旧 Page Cache (POSIX_FADV_DONTNEED)..."
    "${VENV_DIR}/bin/python" - "${MODEL_DIR}" <<'PYEOF' || true
import glob, os, sys
for p in sorted(glob.glob(os.path.join(sys.argv[1], "model-*.safetensors"))):
    try:
        fd = os.open(p, os.O_RDONLY)
        os.posix_fadvise(fd, 0, 0, os.POSIX_FADV_DONTNEED)
        os.close(fd)
    except OSError:
        pass
PYEOF
  fi
else
  echo "内存配额检查: 宿主机 MemTotal=${HOST_MEM_TOTAL_GIB} GiB (Avail ${HOST_MEM_AVAIL_GIB} GiB) | 容器 cgroup=无限制"
fi
export DSV41_EFFECTIVE_MEM_LIMIT_GIB="${EFFECTIVE_MEM_LIMIT_GIB}"
if awk "BEGIN {exit !(${EFFECTIVE_MEM_LIMIT_GIB} < 250)}"; then
  echo "[WARN] 真实内存上限 ${EFFECTIVE_MEM_LIMIT_GIB} GiB 低于建议值 (250+ GiB)，但按规范仍优先尝试主机 RAM 卸载 Engram。"
fi

# 检查 mlock 权限
ALLOW_UNLOCKED_RAM=0
if [ "${ULIMIT_L}" != "unlimited" ]; then
  if [ "${ULIMIT_L}" -lt 250000000 ] 2>/dev/null; then
    echo "[WARN] 容器 ulimit -l=${ULIMIT_L} KiB 受限，无法锁页 189 GiB Engram；已开启普通主机内存降级保护。"
    ALLOW_UNLOCKED_RAM=1
  fi
fi
export DSV41_ALLOW_UNLOCKED_RAM="${ALLOW_UNLOCKED_RAM}"

# 自动探测已装 SGLang 的参数能力
HELP_TEXT=$("${VENV_DIR}/bin/python" -m sglang.launch_server --help 2>&1 || true)

has_flag() {
  # 使用 here-string 避免 set -o pipefail 下 echo | grep -q 提前关闭管道触发 SIGPIPE(141) 误判
  grep -q -- "$1" <<< "${HELP_TEXT}"
}

# INC-15: 为 DSpark 投机头生成仅包含 mtp.* 分片 (model-00044/45/46, ~7.4 GiB) 的轻软链目录，
# 避免 SGLang 加载 DSpark 时把全部 48 个分片 (475 GiB) 重新扫描一遍。
DSPARK_DRAFT_DIR="${DSPARK_DRAFT_DIR:-/root/autodl-tmp/dspark-draft}"
prepare_dspark_draft_dir() {
  "${VENV_DIR}/bin/python" - "${MODEL_DIR}" "${DSPARK_DRAFT_DIR}" <<'PYEOF'
import json, os, pathlib, sys

src = pathlib.Path(sys.argv[1])
dst = pathlib.Path(sys.argv[2])
dst.mkdir(parents=True, exist_ok=True)

idx_path = src / "model.safetensors.index.json"
idx = json.loads(idx_path.read_text(encoding="utf-8"))
wmap = idx.get("weight_map", {})
mtp_map = {k: v for k, v in wmap.items() if k.startswith("mtp.")}
mtp_shards = sorted(set(mtp_map.values()))
if not mtp_shards:
    sys.exit(0)

# 清理旧软链
for item in dst.iterdir():
    if item.is_symlink() or item.is_file():
        item.unlink()

# 软链所有非权重元数据文件 + 仅 mtp.* 涉及的分片
for item in src.iterdir():
    name = item.name
    if name == "model.safetensors.index.json":
        continue
    if name.endswith(".safetensors") and name not in mtp_shards:
        continue
    os.symlink(item, dst / name)

filtered_idx = {
    "metadata": idx.get("metadata", {}),
    "weight_map": mtp_map,
}
(dst / "model.safetensors.index.json").write_text(
    json.dumps(filtered_idx, indent=2), encoding="utf-8"
)
print(f"[DSPARK] 已构建轻量 DSpark 软链目录 {dst}（仅 {len(mtp_shards)} 个分片: {mtp_shards}，{len(mtp_map)} 个 mtp 权重）")
PYEOF
}

# 构建基础 SGLang 启动参数（严格保留 SM120 / 视觉 / DSpark，不启用任何 sm_100 B200 算子）
build_base_args() {
  local -n _arr=$1
  _arr=(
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
    _arr+=(--speculative-draft-model-path "${DSPARK_DRAFT_DIR}")
  fi

  if has_flag "--cuda-graph-max-bs-decode"; then
    _arr+=(--cuda-graph-max-bs-decode "${MAX_RUNNING_REQUESTS}")
  elif has_flag "--cuda-graph-max-bs"; then
    _arr+=(--cuda-graph-max-bs "${MAX_RUNNING_REQUESTS}")
  fi

  if has_flag "--enable-decoder-swa-bounded-replay"; then
    _arr+=(--enable-decoder-swa-bounded-replay)
  fi

  if has_flag "--enable-response-store"; then
    _arr+=(--enable-response-store)
  fi

  if has_flag "--tool-call-parser"; then
    _arr+=(--tool-call-parser deepseekv41)
  fi

  if has_flag "--reasoning-parser"; then
    if grep -q "deepseek-v41" <<< "${HELP_TEXT}"; then
      _arr+=(--reasoning-parser deepseek-v41)
    elif grep -q "deepseek-r1" <<< "${HELP_TEXT}"; then
      _arr+=(--reasoning-parser deepseek-r1)
    else
      _arr+=(--reasoning-parser deepseek-v41)
    fi
  fi

  if [ -n "${MAX_TOTAL_TOKENS}" ]; then
    _arr+=(--max-total-tokens "${MAX_TOTAL_TOKENS}")
  fi

  if [ -n "${API_KEY:-}" ]; then
    _arr+=(--api-key "${API_KEY}")
  fi
}

# 确定 Engram 主机 RAM 卸载模式
# 模式可选:
#   native_json : --engram-config '{"placement": "cpu"}'
#   native_env  : SGLANG_ENABLE_DSV41_ENGRAM_HOST_TABLE=1
#   sybil_ram   : DSV41_USE_SYBIL_ENGRAM=1 OFFLOAD_MODE=ram (支持 DSV41_ALLOW_UNLOCKED_RAM=1)
detect_engram_mode() {
  if [ -n "${FORCE_ENGRAM_MODE:-}" ]; then
    echo "${FORCE_ENGRAM_MODE}"
    return
  fi
  if has_flag "--engram-config"; then
    echo "native_json"
  elif "${VENV_DIR}/bin/python" -c "from sglang.srt.environ import envs; assert hasattr(envs, 'SGLANG_ENABLE_DSV41_ENGRAM_HOST_TABLE')" 2>/dev/null; then
    echo "native_env"
  else
    echo "sybil_ram"
  fi
}

ENGRAM_MODE=$(detect_engram_mode)
echo "选定 Engram 主机 RAM 卸载模式: ${ENGRAM_MODE}"
prepare_dspark_draft_dir

SERVER_PID=""
WARMER_PID=""
cleanup() {
  if [ -n "${WARMER_PID}" ] && kill -0 "${WARMER_PID}" 2>/dev/null; then
    kill -TERM "${WARMER_PID}" 2>/dev/null || true
    wait "${WARMER_PID}" 2>/dev/null || true
  fi
  if [ -n "${SERVER_PID}" ] && kill -0 "${SERVER_PID}" 2>/dev/null; then
    echo "[INFO] 正在停止 SGLang 服务进程组 (PID=${SERVER_PID})..."
    kill -TERM -- "-${SERVER_PID}" 2>/dev/null || kill -TERM "${SERVER_PID}" 2>/dev/null || true
    wait "${SERVER_PID}" 2>/dev/null || true
  fi
}
trap cleanup INT TERM

start_engram_prewarm() {
  if [ "${PREWARM_ENGRAM}" != "1" ]; then
    return
  fi
  if [ -n "${WARMER_PID}" ] && kill -0 "${WARMER_PID}" 2>/dev/null; then
    return
  fi
  echo "[PREWARM] 后台启动感知 cgroup 真实内存上限 (${DSV41_EFFECTIVE_MEM_LIMIT_GIB} GiB) 的滑动窗口顺序预热器，规避 AutoFS 4KB mmap 抖动与 cgroup direct-reclaim..."
  "${VENV_DIR}/bin/python" -u - "${MODEL_DIR}" "${DSV41_EFFECTIVE_MEM_LIMIT_GIB}" > "${LOG_DIR}/engram_prewarm.log" 2>&1 <<'PYEOF' &
import concurrent.futures, glob, os, re, sys, time

model_dir = sys.argv[1]
eff_limit_gib = float(sys.argv[2])
high_water_gib = max(eff_limit_gib - 75.0, eff_limit_gib * 0.80)
files = sorted(glob.glob(os.path.join(model_dir, "model-*.safetensors")))

def current_mem_gib():
    for p in ("/sys/fs/cgroup/memory.current", "/sys/fs/cgroup/memory/memory.usage_in_bytes"):
        if os.path.exists(p):
            try:
                return int(open(p).read().strip()) / 1073741824.0
            except OSError:
                pass
    # 无 cgroup 限额时按宿主机 MemTotal - MemAvailable 估算
    info = {}
    for line in open("/proc/meminfo"):
        k, v = line.split(":", 1)
        info[k] = int(v.strip().split()[0]) / 1048576.0
    return info.get("MemTotal", 0.0) - info.get("MemAvailable", 0.0)

def sglang_open_shards():
    indices = set()
    for pid in os.listdir("/proc"):
        if not pid.isdigit():
            continue
        try:
            cmd = open(f"/proc/{pid}/cmdline", "rb").read()
            if b"sglang::scheduler" not in cmd:
                continue
            for line in open(f"/proc/{pid}/maps"):
                m = re.search(r"model-(\d+)-of-\d+\.safetensors", line)
                if m:
                    indices.add(int(m.group(1)))
        except OSError:
            pass
    return indices

def drop_shard(path):
    try:
        fd = os.open(path, os.O_RDONLY)
        os.posix_fadvise(fd, 0, 0, os.POSIX_FADV_DONTNEED)
        os.close(fd)
    except OSError:
        pass

def warm_file(path):
    sz = os.path.getsize(path)
    t0 = time.monotonic()
    n_threads = 8 if sz > 20 * 1073741824 else 4
    step = sz // n_threads
    def _slice(s, e):
        fd = os.open(path, os.O_RDONLY)
        try:
            pos = s
            chunk = 16 * 1024 * 1024
            while pos < e:
                buf = os.pread(fd, min(chunk, e - pos), pos)
                if not buf:
                    break
                pos += len(buf)
        finally:
            os.close(fd)
    with concurrent.futures.ThreadPoolExecutor(n_threads) as ex:
        futs = [ex.submit(_slice, i * step, sz if i == n_threads - 1 else (i + 1) * step) for i in range(n_threads)]
        for fut in futs:
            fut.result()
    dt = max(time.monotonic() - t0, 1e-6)
    print(f"[WARMED] {os.path.basename(path)} ({sz/1073741824:.1f} GiB) in {dt:.1f}s ({sz/dt/1048576:.1f} MiB/s) | mem={current_mem_gib():.1f}/{eff_limit_gib:.1f} GiB", flush=True)

# 等待 SGLang 完成 194 GiB 共享 Engram 分配并进入权重加载阶段后再启动滑动窗口预热
for _ in range(180):
    if sglang_open_shards():
        break
    time.sleep(2)

dropped = set()
total = len(files)
for idx, path in enumerate(files, start=1):
    open_set = sglang_open_shards()
    # 跳过 SGLang 已经读完的旧分片，避免浪费 AutoFS 带宽
    if open_set and idx < total - 1 and idx < min(open_set):
        continue
    # 保证容器内存不逼近 cgroup 上限，避免 direct-reclaim 抖动
    while current_mem_gib() > high_water_gib:
        open_set = sglang_open_shards()
        if not open_set:
            break
        evict_upto = max(min(open_set), idx - 2)
        for old_idx in range(1, min(evict_upto, total - 1)):
            if old_idx not in dropped and old_idx not in open_set:
                drop_shard(files[old_idx - 1])
                dropped.add(old_idx)
        if current_mem_gib() <= high_water_gib:
            break
        time.sleep(5)
    # 预热最后两个 94 GiB Engram 分片前，等 47/48 被打开后统一释放前 46 片缓存（哪怕残留 1~2 片 mmap 也一并 DONTNEED 干净页面）
    if idx == total - 1:
        while True:
            open_set = sglang_open_shards()
            if (total - 1) in open_set or total in open_set or (open_set and max(open_set) >= total - 1):
                for old_idx in range(1, total - 1):
                    drop_shard(files[old_idx - 1])
                    dropped.add(old_idx)
                break
            for old_idx in range(1, total - 1):
                if old_idx not in open_set and old_idx not in dropped:
                    drop_shard(files[old_idx - 1])
                    dropped.add(old_idx)
            time.sleep(5)
        # 8 路并发同时预热 47 + 48 两块 Engram 分片
        def _warm_pair(pair):
            def _slice(p, s, e):
                fd = os.open(p, os.O_RDONLY)
                try:
                    pos = s
                    while pos < e:
                        b = os.pread(fd, min(16*1024*1024, e - pos), pos)
                        if not b:
                            break
                        pos += len(b)
                finally:
                    os.close(fd)
            t0 = time.monotonic()
            with concurrent.futures.ThreadPoolExecutor(8) as ex:
                futs = []
                for p in pair:
                    sz = os.path.getsize(p)
                    step = sz // 4
                    for i in range(4):
                        futs.append(ex.submit(_slice, p, i * step, sz if i == 3 else (i + 1) * step))
                for fut in futs:
                    fut.result()
            print(f"[WARMED] Engram 47+48 (189 GiB) in {time.monotonic()-t0:.1f}s | mem={current_mem_gib():.1f}/{eff_limit_gib:.1f} GiB", flush=True)
        _warm_pair(files[total - 2 :])
        break
    warm_file(path)

print("[ALL WARMED] Sliding-window prewarm complete.", flush=True)
PYEOF
  WARMER_PID=$!
}

launch_attempt() {
  local mode="$1"
  local nccl_p2p_disable="$2"
  local attempt_log="${LOG_DIR}/sglang_attempt_${mode}_p2p${nccl_p2p_disable}_$(date +%Y%m%d_%H%M%S).log"

  local args=()
  build_base_args args

  # 重置 Engram 相关环境变量
  unset SGLANG_ENABLE_DSV41_ENGRAM_HOST_TABLE DSV41_USE_SYBIL_ENGRAM DSV41_SOURCE OFFLOAD_MODE || true

  case "${mode}" in
    native_json)
      args+=(--engram-config '{"placement": "cpu"}')
      ;;
    native_env)
      export SGLANG_ENABLE_DSV41_ENGRAM_HOST_TABLE=1
      ;;
    sybil_ram)
      export DSV41_USE_SYBIL_ENGRAM=1
      export DSV41_SOURCE="${MODEL_DIR}"
      export OFFLOAD_MODE=ram
      export DSV41_ALLOW_UNLOCKED_RAM=1
      ;;
    *)
      echo "[ERROR] 未知 Engram 模式: ${mode}" >&2
      return 2
      ;;
  esac

  if [ "${nccl_p2p_disable}" = "1" ]; then
    export NCCL_P2P_DISABLE=1
    export NCCL_IB_DISABLE=1
    if has_flag "--disable-custom-all-reduce"; then
      args+=(--disable-custom-all-reduce)
    fi
    echo "[WARN] 本次启动已启用 PCIe 容错: NCCL_P2P_DISABLE=1 NCCL_IB_DISABLE=1 --disable-custom-all-reduce"
  else
    unset NCCL_P2P_DISABLE || true
  fi

  echo "============================================================"
  echo "[LAUNCH] mode=${mode} | NCCL_P2P_DISABLE=${nccl_p2p_disable}"
  echo "[LOG]    ${attempt_log} (同步软链 -> ${LOG_FILE})"
  echo "[CMD]    ${VENV_DIR}/bin/python -m sglang.launch_server ${args[*]//${API_KEY:-__NOKEY__}/[REDACTED]}"
  echo "============================================================"

  ln -sf "${attempt_log}" "${LOG_FILE}"

  # 并发启动 AutoFS 189 GiB Engram 分片顺序预热，与前 46 个分片加载重叠执行
  start_engram_prewarm

  # 使用 setsid 启动独立进程组，便于挂死时干净回收全部 4 卡子进程
  setsid "${VENV_DIR}/bin/python" -u -m sglang.launch_server "${args[@]}" \
    > >(tee -a "${attempt_log}") 2>&1 &
  SERVER_PID=$!

  local start_ts=$(date +%s)
  local nccl_checked=0

  while true; do
    # 1. 检查进程是否已退出
    if ! kill -0 "${SERVER_PID}" 2>/dev/null; then
      wait "${SERVER_PID}" || true
      echo "[ERROR] SGLang 进程提前退出！检查日志原因..."
      if grep -Eqi "mlock|memlock|cannot allocate memory|cudaHostAlloc|pin_memory|Resource temporarily unavailable" "${attempt_log}"; then
        return 10  # mlock / pinned RAM 受限，可降级到 sybil_ram (unlocked)
      fi
      if grep -Eqi "NCCL|nccl|P2P|cudaErrorPeerAccess|watchdog|ProcessGroupNCCL|Broken pipe" "${attempt_log}"; then
        return 11  # NCCL / PCIe P2P 故障，可重试 NCCL_P2P_DISABLE=1
      fi
      return 1
    fi

    # 2. 检查 /health 是否就绪
    if curl -fsS --max-time 3 "http://127.0.0.1:${PORT}/health" >/dev/null 2>&1; then
      echo "============================================================"
      echo "[READY] SGLang 服务已就绪: http://${HOST}:${PORT}"
      echo "        Engram 模式: ${mode} | NCCL_P2P_DISABLE=${nccl_p2p_disable}"
      echo "        日志文件: ${attempt_log}"
      echo "============================================================"
      return 0
    fi

    local now_ts=$(date +%s)
    local elapsed=$((now_ts - start_ts))

    # 3. 监测 PCIe 4 卡 NCCL 初始化是否挂死：
    #    如果超过 NCCL_HANG_TIMEOUT_SEC 且日志里出现 NCCL/init_distributed 却尚未开始加载权重
    if [ "${nccl_p2p_disable}" = "0" ] && [ "${elapsed}" -ge "${NCCL_HANG_TIMEOUT_SEC}" ] && [ "${nccl_checked}" = "0" ]; then
      if ! grep -Eqi "Load weight begin|Multi-thread loading shards|Loading safetensors|Load weight end|Capture cuda graph|The server is fired up" "${attempt_log}"; then
        echo "[WARN] 启动已超过 ${NCCL_HANG_TIMEOUT_SEC}s 仍未进入权重加载阶段，疑似 4 卡 PCIe NCCL 初始化挂死，将自动切换 NCCL_P2P_DISABLE=1 重试！"
        cleanup
        return 11
      fi
      nccl_checked=1
    fi

    # 4. 总超时保护
    if [ "${elapsed}" -ge "${STARTUP_TIMEOUT_SEC}" ]; then
      echo "[ERROR] 服务启动超过 ${STARTUP_TIMEOUT_SEC}s 仍未就绪，停止当前尝试。"
      cleanup
      if [ "${nccl_p2p_disable}" = "0" ]; then
        return 11
      fi
      return 1
    fi

    sleep 5
  done
}

# 主启动与容错重试循环（4×PCIe 双 NUMA 节点默认 NCCL_P2P_DISABLE=1）
P2P_DISABLE="${NCCL_P2P_DISABLE:-1}"
CUR_MODE="${ENGRAM_MODE}"

for attempt in 1 2 3; do
  set +e
  launch_attempt "${CUR_MODE}" "${P2P_DISABLE}"
  rc=$?
  set -e

  if [ "${rc}" -eq 0 ]; then
    # 保持前台跟随（便于 tmux 托管）
    wait "${SERVER_PID}"
    exit $?
  elif [ "${rc}" -eq 10 ] && [ "${CUR_MODE}" != "sybil_ram" ]; then
    echo "[FALLBACK] 检测到 mlock/锁页内存限制，自动降级至普通主机内存模式 (sybil_ram + DSV41_ALLOW_UNLOCKED_RAM=1) 重试..."
    CUR_MODE="sybil_ram"
  elif [ "${rc}" -eq 11 ] && [ "${P2P_DISABLE}" = "0" ]; then
    echo "[FALLBACK] 检测到 4 卡 PCIe NCCL 异常或挂死，自动追加 NCCL_P2P_DISABLE=1 重试..."
    P2P_DISABLE="1"
  else
    echo "[FATAL] 启动失败 (rc=${rc})，请查看日志: ${LOG_FILE}" >&2
    exit "${rc}"
  fi
done

echo "[FATAL] 多次容错重试仍未成功，请检查日志: ${LOG_FILE}" >&2
exit 1
