#!/usr/bin/env bash
# ==============================================================================
# Stage 2 - Step 1 & 2: AutoDL 无 Docker 环境构建与 SM120 补丁还原（独立自包含版）
# 目标硬件: 4 x NVIDIA RTX PRO 6000 Blackwell (96GB, sm_120, PCIe Gen 5)
#          440 GB~1 TiB RAM / 驱动 580.95.05 (CUDA 13.0)
# 默认策略:
#   - 虚拟环境与适配器固化到系统盘 /opt/dsv41-venv (~11GB) 与 /opt/dsv41-adapter，
#     可直接用于 AutoDL「保存自定义镜像」，下次新开机器零等待即起即用；
#   - 所有下载缓存、JIT 编译缓存、临时文件与日志严格锁在 /root/autodl-tmp (50GB SSD)，
#     安装完自动清空 pip/uv 缓存；
#   - 全部 SM120 补丁直接来自本仓库 patches/ 目录，不依赖上游 submodule 运行时文件。
# ==============================================================================
set -euo pipefail

export PATH="/root/miniconda3/bin:/opt/conda/bin:/usr/local/cuda/bin:/usr/local/sbin:/usr/local/bin:/usr/sbin:/usr/bin:/sbin:/bin:${PATH}"

SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
REPO_ROOT="$(cd "${SCRIPT_DIR}/../../.." && pwd)"
PATCH_DIR="${PATCH_DIR:-${REPO_ROOT}/patches}"
MODEL_DIR="${MODEL_DIR:-/root/autodl-fs/models/DeepSeek-V4.1-Flash-1017}"
VENV_DIR="${VENV_DIR:-/opt/dsv41-venv}"
ADAPTER_DIR="${ADAPTER_DIR:-/opt/dsv41-adapter}"
SGLANG_VERSION="${SGLANG_VERSION:-}" # 可选：如需锁定具体版本如 "0.5.23"
DOMESTIC_PYPI_INDEX="${DOMESTIC_PYPI_INDEX:-https://mirrors.aliyun.com/pypi/simple}"

echo "============================================================"
echo "[1/6] 硬件、磁盘与权限体检"
echo "============================================================"
nvidia-smi --query-gpu=index,name,memory.total,compute_cap,driver_version --format=csv
GPU_COUNT=$(nvidia-smi --query-gpu=name --format=csv,noheader | wc -l | tr -d ' ')
if [ "${GPU_COUNT}" -lt 4 ]; then
  echo "[ERROR] 检测到 GPU 数量为 ${GPU_COUNT}，预期 4 张 RTX PRO 6000。" >&2
  exit 1
fi

free -h
# INC-14: 容器环境下 free -h / /proc/meminfo 显示的是宿主机总内存，必须同时校验 cgroup v2/v1 真实内存配额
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
  echo "真实可用内存体检: 宿主机 MemTotal=${HOST_MEM_GIB} GiB | 容器 cgroup 限额=${CGROUP_LIMIT_GIB} GiB (当前已用 ${CGROUP_CURR_GIB} GiB)"
  if awk "BEGIN {exit !(${CGROUP_LIMIT_GIB} < 250)}"; then
    echo "[ERROR] 容器真实 cgroup 内存限额仅 ${CGROUP_LIMIT_GIB} GiB (< 250 GiB)，不足以承载 194 GiB 共享 Engram 主机内存！" >&2
    exit 1
  fi
else
  echo "真实可用内存体检: 宿主机 MemTotal=${HOST_MEM_GIB} GiB | 容器 cgroup 限额=无限制 (unlimited)"
fi
df -h / /root/autodl-tmp /root/autodl-fs /dev/shm

SHM_KB=$(df -k /dev/shm | awk 'NR==2 {print $2}')
SHM_GB=$((SHM_KB / 1024 / 1024))
echo "/dev/shm 总大小: ${SHM_GB} GiB"
if [ "${SHM_GB}" -lt 16 ]; then
  echo "[WARN] /dev/shm (${SHM_GB} GiB) 小于 16 GiB，多卡 NCCL SHM 可能受限！"
fi

ULIMIT_L=$(ulimit -l)
echo "ulimit -l = ${ULIMIT_L}"

if [ ! -f "${MODEL_DIR}/model.safetensors.index.json" ]; then
  echo "[ERROR] 未找到模型索引文件: ${MODEL_DIR}/model.safetensors.index.json" >&2
  exit 1
fi
if [ ! -d "${PATCH_DIR}/adapter" ] || [ ! -f "${PATCH_DIR}/patch_flash_mla_sm120.py" ]; then
  echo "[ERROR] 未找到本仓库独立补丁目录: ${PATCH_DIR}" >&2
  exit 1
fi
echo "模型目录就绪: ${MODEL_DIR}"
echo "补丁目录就绪: ${PATCH_DIR}"

echo "============================================================"
echo "[2/6] 锁定全部缓存与编译目录至 /root/autodl-tmp"
echo "============================================================"
mkdir -p \
  /root/autodl-tmp/tmp \
  /root/autodl-tmp/hf_home/hub \
  /root/autodl-tmp/pip_cache \
  /root/autodl-tmp/uv_cache \
  /root/autodl-tmp/cache \
  /root/autodl-tmp/triton_cache \
  /root/autodl-tmp/torch_extensions \
  /root/autodl-tmp/flashinfer_cache \
  /root/autodl-tmp/deepgemm_cache \
  /root/autodl-tmp/logs \
  /root/autodl-tmp/state

export TMPDIR=/root/autodl-tmp/tmp
export TEMP=/root/autodl-tmp/tmp
export TMP=/root/autodl-tmp/tmp
export HF_HOME=/root/autodl-tmp/hf_home
export HUGGINGFACE_HUB_CACHE=/root/autodl-tmp/hf_home/hub
export PIP_CACHE_DIR=/root/autodl-tmp/pip_cache
export UV_CACHE_DIR=/root/autodl-tmp/uv_cache
export XDG_CACHE_HOME=/root/autodl-tmp/cache
export TRITON_CACHE_DIR=/root/autodl-tmp/triton_cache
export TORCH_EXTENSIONS_DIR=/root/autodl-tmp/torch_extensions
export FLASHINFER_WORKSPACE_BASE=/root/autodl-tmp/flashinfer_cache
export DG_JIT_CACHE_DIR=/root/autodl-tmp/deepgemm_cache
export TORCH_CUDA_ARCH_LIST="12.0"

echo "============================================================"
echo "[3/6] 创建 ${VENV_DIR} 并安装 SGLang + CUDA 13 + SM120 依赖"
echo "============================================================"
PYTHON_BIN=$(command -v python3)
echo "基础 Python: ${PYTHON_BIN} ($(${PYTHON_BIN} --version))"

for tool in g++ tmux; do
  if ! command -v "${tool}" >/dev/null 2>&1; then
    echo "[INFO] 安装基础工具 ${tool} ..."
    DEBIAN_FRONTEND=noninteractive apt-get update -qq
    DEBIAN_FRONTEND=noninteractive apt-get install -y -qq --no-install-recommends g++ build-essential tmux
    apt-get clean && rm -rf /var/lib/apt/lists/*
    break
  fi
done
g++ --version | head -n 1

if [ ! -x "${VENV_DIR}/bin/python" ]; then
  if [ "${ISOLATED_VENV:-0}" = "1" ]; then
    "${PYTHON_BIN}" -m venv "${VENV_DIR}"
  else
    "${PYTHON_BIN}" -m venv --system-site-packages "${VENV_DIR}"
  fi
fi

# 关闭代理安装 uv 与 SGLang；关键：uv 不读 /etc/pip.conf，必须显式传 --index-url
unset http_proxy https_proxy all_proxy HTTP_PROXY HTTPS_PROXY ALL_PROXY || true
"${VENV_DIR}/bin/pip" install --upgrade pip uv

export UV_CONCURRENT_DOWNLOADS="${UV_CONCURRENT_DOWNLOADS:-8}"
PKG="sglang[all]${SGLANG_VERSION:+==${SGLANG_VERSION}}"

USED_PROXY=0
echo "[INFO] 正在通过国内镜像 (${DOMESTIC_PYPI_INDEX}) 安装 ${PKG} ..."
if ! "${VENV_DIR}/bin/uv" pip install --python "${VENV_DIR}/bin/python" \
    --index-url "${DOMESTIC_PYPI_INDEX}" \
    --prerelease=allow \
    "${PKG}" \
    pillow requests huggingface_hub; then
  echo "[WARN] 国内镜像安装失败，切换 AutoDL network_turbo + PyPI 官方源重试..."
  USED_PROXY=1
  set +u
  [ -f /etc/network_turbo ] && source /etc/network_turbo
  set -u
  UV_CONCURRENT_DOWNLOADS=4 "${VENV_DIR}/bin/uv" pip install --python "${VENV_DIR}/bin/python" \
    --index-url https://pypi.org/simple \
    --extra-index-url https://download.pytorch.org/whl/cu128 \
    --index-strategy unsafe-best-match \
    --prerelease=allow \
    "${PKG}" \
    pillow requests huggingface_hub
fi

if ! "${VENV_DIR}/bin/python" -c "import deep_gemm" 2>/dev/null; then
  echo "[INFO] 补充安装 sgl-deep-gemm..."
  IDX="${DOMESTIC_PYPI_INDEX}"
  [ "${USED_PROXY}" = "1" ] && IDX="https://pypi.org/simple"
  "${VENV_DIR}/bin/uv" pip install --python "${VENV_DIR}/bin/python" --index-url "${IDX}" --prerelease=allow sgl-deep-gemm || true
fi

# INC-13: 强制对齐 venv 内 nvidia/cu13 的 nvcc 与 cuda-runtime/宿主机驱动版本 (13.0.*)，
# 避免 unpinned nvcc 13.5 触发 CCCL "CUDA compiler and CUDA toolkit headers are incompatible" 报错；
# 同时补齐 FlashInfer/Ninja 链接所需的 lib64 -> lib、无版本号 .so 与 stubs/libcuda.so 软链。
echo "[INFO] 对齐 CUDA 13.0 nvcc/crt/nvvm/nvjitlink 并补齐 cu13/lib64 链接软链..."
(
  unset http_proxy https_proxy all_proxy HTTP_PROXY HTTPS_PROXY ALL_PROXY || true
  "${VENV_DIR}/bin/uv" pip install --python "${VENV_DIR}/bin/python" \
    --index-url "${DOMESTIC_PYPI_INDEX}" \
    'nvidia-cuda-nvcc==13.0.*' 'nvidia-cuda-crt==13.0.*' 'nvidia-nvvm==13.0.*' 'nvidia-nvjitlink==13.0.*'
)

# 持久化 /etc/profile.d/dsv41.sh（随 AutoDL 自定义镜像保留，优先使用 venv 内置 CUDA 13.0 nvcc >= 12.9）
CU13_HOME=$(echo "${VENV_DIR}"/lib/python*/site-packages/nvidia/cu13 | awk '{print $1}')
if [ -d "${CU13_HOME}/lib" ]; then
  ln -sfn lib "${CU13_HOME}/lib64"
  for f in "${CU13_HOME}/lib"/*.so.*; do
    [ -e "$f" ] || continue
    base=$(basename "$f")
    unver="${base%%.so.*}.so"
    if [ ! -e "${CU13_HOME}/lib/${unver}" ]; then
      ln -sfn "${base}" "${CU13_HOME}/lib/${unver}"
    fi
  done
  mkdir -p "${CU13_HOME}/lib/stubs"
  if [ ! -e "${CU13_HOME}/lib/stubs/libcuda.so" ]; then
    HOST_LIBCUDA=$(ldconfig -p | awk '/libcuda\.so\.1 / {print $NF; exit}')
    if [ -n "${HOST_LIBCUDA}" ]; then
      ln -sfn "${HOST_LIBCUDA}" "${CU13_HOME}/lib/stubs/libcuda.so"
    elif [ -e /usr/local/cuda/lib64/stubs/libcuda.so ]; then
      ln -sfn /usr/local/cuda/lib64/stubs/libcuda.so "${CU13_HOME}/lib/stubs/libcuda.so"
    fi
  fi
fi
cat <<EOF > /etc/profile.d/dsv41.sh
export VENV_DIR=${VENV_DIR}
export ADAPTER_DIR=${ADAPTER_DIR}
if [ -x "${CU13_HOME}/bin/nvcc" ]; then
  export CUDA_HOME="${CU13_HOME}"
  export CUDA_PATH="${CU13_HOME}"
  export PATH="${CU13_HOME}/bin:${VENV_DIR}/bin:/root/miniconda3/bin:/opt/conda/bin:/usr/local/cuda/bin:\$PATH"
  export LD_LIBRARY_PATH="${CU13_HOME}/lib:\${LD_LIBRARY_PATH:-}"
else
  export PATH="${VENV_DIR}/bin:/root/miniconda3/bin:/opt/conda/bin:/usr/local/cuda/bin:\$PATH"
fi
export TMPDIR=/root/autodl-tmp/tmp
export TEMP=/root/autodl-tmp/tmp
export TMP=/root/autodl-tmp/tmp
export HF_HOME=/root/autodl-tmp/hf_home
export HUGGINGFACE_HUB_CACHE=/root/autodl-tmp/hf_home/hub
export PIP_CACHE_DIR=/root/autodl-tmp/pip_cache
export UV_CACHE_DIR=/root/autodl-tmp/uv_cache
export XDG_CACHE_HOME=/root/autodl-tmp/cache
export TRITON_CACHE_DIR=/root/autodl-tmp/triton_cache
export TORCH_EXTENSIONS_DIR=/root/autodl-tmp/torch_extensions
export FLASHINFER_WORKSPACE_BASE=/root/autodl-tmp/flashinfer_cache
export DG_JIT_CACHE_DIR=/root/autodl-tmp/deepgemm_cache
export TORCH_CUDA_ARCH_LIST="12.0"
EOF
chmod 644 /etc/profile.d/dsv41.sh
cp -f /etc/profile.d/dsv41.sh /root/autodl-tmp/env_stage2.sh
source /etc/profile.d/dsv41.sh

echo "============================================================"
echo "[4/6] 应用本仓库独立 SM120 补丁并编译适配器"
echo "============================================================"
SGLANG_PKG_DIR=$("${VENV_DIR}/bin/python" -c "import sglang, pathlib; print(pathlib.Path(sglang.__file__).resolve().parent)")
TARGET_MLA="${SGLANG_PKG_DIR}/kernels/ops/attention/flash_mla_sm120.py"
"${VENV_DIR}/bin/python" "${PATCH_DIR}/patch_flash_mla_sm120.py" "${TARGET_MLA}"

mkdir -p "${ADAPTER_DIR}"
cp -f "${PATCH_DIR}/adapter/row_store.cpp" "${ADAPTER_DIR}/row_store.cpp"
cp -f "${PATCH_DIR}/adapter/engram_backend.py" "${ADAPTER_DIR}/engram_backend.py"
cp -f "${PATCH_DIR}/adapter/sitecustomize.py" "${ADAPTER_DIR}/sitecustomize.py"

echo "[BUILD] 编译 ${ADAPTER_DIR}/librow_store.so ..."
g++ -O2 -Wall -Wextra -Werror -std=c++17 -shared -fPIC -pthread \
  "${ADAPTER_DIR}/row_store.cpp" -o "${ADAPTER_DIR}/librow_store.so"

# 验证全部核心导入、SM120 补丁、memfd_create polyfill、deep_gemm 与 FlashInfer FP4 JIT
PYTHONPATH="${ADAPTER_DIR}" DSV41_SM120_PATCH=1 "${VENV_DIR}/bin/python" - <<'PYEOF'
import os, deep_gemm, flashinfer, sglang, torch, triton
from flashinfer.quantization.fp4_quantization import block_scale_interleave
from sglang.kernels.ops.attention import flash_mla_sm120
from sglang.srt.layers.attention.dsv4 import metadata as dsv4_meta

fd = os.memfd_create("dsv41_setup_check", 0)
os.close(fd)
assert hasattr(flash_mla_sm120, "flashinfer_dsv4_decode_supports_num_heads")
assert getattr(dsv4_meta.PagedIndexerMetadata, "_dsv41_sm120_patched", False)
deep_gemm.set_pdl(True)
x = torch.randint(0, 255, (128, 32), dtype=torch.uint8, device="cuda:0")
y = block_scale_interleave(x)
assert y.numel() == 4096
print(f"[PASS] sglang={sglang.__version__} torch={torch.__version__} triton={triton.__version__} flashinfer={flashinfer.__version__}")
print("[PASS] memfd_create + flash_mla_sm120 + PagedIndexerMetadata SM120 + deep_gemm + FlashInfer FP4 JIT 全部验证通过！")
PYEOF

echo "============================================================"
echo "[5/6] 清理 pip / uv 下载缓存，释放 /root/autodl-tmp 空间"
echo "============================================================"
rm -rf /root/autodl-tmp/pip_cache/* /root/autodl-tmp/uv_cache/* /root/autodl-tmp/tmp/*

echo "============================================================"
echo "[6/6] 安装后磁盘与能力验收"
echo "============================================================"
df -h / /root/autodl-tmp /root/autodl-fs /dev/shm
du -sh "${VENV_DIR}" "${ADAPTER_DIR}"

ROOT_PCT=$(df -P / | awk 'NR==2 {gsub("%",""); print $5}')
TMP_AVAIL_GB=$(df -BG /root/autodl-tmp | awk 'NR==2 {gsub("G",""); print $4}')
echo "系统盘 / 使用率: ${ROOT_PCT}% (要求 < 80%)"
echo "/root/autodl-tmp 可用空间: ${TMP_AVAIL_GB}G (要求 >= 10G)"
if [ "${ROOT_PCT}" -ge 80 ]; then
  echo "[ERROR] 系统盘 / 使用率已达 ${ROOT_PCT}% (>= 80%)，请立即排查！" >&2
  exit 1
fi
echo "[DONE] 阶段二环境构建与系统盘固化完成！下一步可执行: bash ${SCRIPT_DIR}/02_start_server.sh"
