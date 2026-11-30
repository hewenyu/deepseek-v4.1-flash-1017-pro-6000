#!/usr/bin/env bash
# ==============================================================================
# Stage 2 - Step 1 & 2: AutoDL 无 Docker 环境构建与 SM120 补丁还原
# 目标硬件: 4 x NVIDIA RTX PRO 6000 Blackwell (96GB, sm_120, PCIe Gen 5)
#          88 vCPU / 440 GB RAM / PyTorch 2.8.0 / Python 3.12 / CUDA 12.8
# 磁盘规范:
#   /                (30GB)  : 严禁写入 venv、缓存、模型（使用率必须 < 80%）
#   /root/autodl-fs  (600GB) : 仅放模型与代码，严禁创建 venv 或零碎缓存
#   /root/autodl-tmp (50GB)  : 存放 venv、编译缓存、日志，安装后清理 pip/uv 缓存留 >=10GB
# ==============================================================================
set -euo pipefail

export PATH="/root/miniconda3/bin:/opt/conda/bin:/usr/local/cuda/bin:/usr/local/sbin:/usr/local/bin:/usr/sbin:/usr/bin:/sbin:/bin:${PATH}"

SYBIL_REPO="${SYBIL_REPO:-/root/autodl-fs/sybil-ds41}"
MODEL_DIR="${MODEL_DIR:-/root/autodl-fs/models/DeepSeek-V4.1-Flash-1017}"
VENV_DIR="${VENV_DIR:-/root/autodl-tmp/venv}"
ADAPTER_DIR="${ADAPTER_DIR:-/root/autodl-tmp/dsv41-adapter}"
SGLANG_VERSION="${SGLANG_VERSION:-}" # 可选：如需锁定具体版本，如 "0.5.23" 或 git ref

echo "============================================================"
echo "[1/6] 硬件、磁盘与权限体检"
echo "============================================================"
echo "--- GPU 体检 ---"
nvidia-smi --query-gpu=index,name,memory.total,compute_cap,driver_version --format=csv
GPU_COUNT=$(nvidia-smi --query-gpu=name --format=csv,noheader | wc -l | tr -d ' ')
if [ "${GPU_COUNT}" -lt 4 ]; then
  echo "[ERROR] 检测到 GPU 数量为 ${GPU_COUNT}，预期 4 张 RTX PRO 6000。" >&2
  exit 1
fi

echo "--- 内存与 /dev/shm 体检 ---"
free -h
df -h / /root/autodl-tmp /root/autodl-fs /dev/shm

SHM_KB=$(df -k /dev/shm | awk 'NR==2 {print $2}')
SHM_GB=$((SHM_KB / 1024 / 1024))
echo "/dev/shm 总大小: ${SHM_GB} GiB"
if [ "${SHM_GB}" -lt 16 ]; then
  echo "[WARN] /dev/shm (${SHM_GB} GiB) 小于 16 GiB，多卡 NCCL SHM 可能受限！"
fi

echo "--- memlock (ulimit -l) 体检 ---"
ULIMIT_L=$(ulimit -l)
echo "ulimit -l = ${ULIMIT_L}"
if [ "${ULIMIT_L}" != "unlimited" ]; then
  echo "[WARN] 当前容器 ulimit -l 受限 (${ULIMIT_L} KiB)，阶段二启动将自动允许非 mlock 普通主机内存降级。"
fi

echo "--- 模型目录校验 ---"
if [ ! -f "${MODEL_DIR}/model.safetensors.index.json" ]; then
  echo "[ERROR] 未找到模型索引文件: ${MODEL_DIR}/model.safetensors.index.json" >&2
  exit 1
fi
echo "模型目录就绪: ${MODEL_DIR}"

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

cat <<'EOF' > /root/autodl-tmp/env_stage2.sh
export PATH="/root/autodl-tmp/venv/bin:/root/miniconda3/bin:/opt/conda/bin:/usr/local/cuda/bin:$PATH"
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
source /root/autodl-tmp/env_stage2.sh

if ! grep -q "autodl-tmp/env_stage2.sh" /root/.bashrc 2>/dev/null; then
  echo '[ -f /root/autodl-tmp/env_stage2.sh ] && source /root/autodl-tmp/env_stage2.sh' >> /root/.bashrc
fi

echo "============================================================"
echo "[3/6] 创建 /root/autodl-tmp/venv 并安装 SGLang + SM120 依赖"
echo "============================================================"
# 检查系统基础 Python 与编译器
PYTHON_BIN=$(command -v python3)
echo "基础 Python: ${PYTHON_BIN} ($(${PYTHON_BIN} --version))"
command -v g++ >/dev/null 2>&1 || {
  echo "[INFO] 安装 g++ ..."
  DEBIAN_FRONTEND=noninteractive apt-get update -qq
  DEBIAN_FRONTEND=noninteractive apt-get install -y -qq --no-install-recommends g++ build-essential
  apt-get clean && rm -rf /var/lib/apt/lists/*
}
g++ --version | head -n 1

if [ ! -x "${VENV_DIR}/bin/python" ]; then
  # 优先复用 AutoDL 预装 PyTorch 2.8.0+cu128 以节省 /root/autodl-tmp 空间；
  # 若需完全隔离，可设置 ISOLATED_VENV=1
  if [ "${ISOLATED_VENV:-0}" = "1" ]; then
    "${PYTHON_BIN}" -m venv "${VENV_DIR}"
  else
    "${PYTHON_BIN}" -m venv --system-site-packages "${VENV_DIR}"
  fi
fi

# 安装 uv 到 venv 中（关闭代理以走国内快源）
unset http_proxy https_proxy all_proxy HTTP_PROXY HTTPS_PROXY ALL_PROXY || true
"${VENV_DIR}/bin/pip" install --upgrade pip uv

# 检查当前 torch / CUDA 版本
"${VENV_DIR}/bin/python" -c "
import torch
print('Preinstalled torch:', torch.__version__, 'CUDA:', torch.version.cuda, 'available:', torch.cuda.is_available())
" || true

# 安装 SGLang（支持 DeepSeek-V4.1-Flash / dsv4 / DSPARK / flashinfer_mxfp4）
# 注: 若国内镜像缺少最新 prerelease wheel，自动开启 network_turbo 回退官方源
install_sglang() {
  local pkg="sglang[all]"
  if [ -n "${SGLANG_VERSION}" ]; then
    pkg="sglang[all]==${SGLANG_VERSION}"
  fi
  echo "[INFO] 正在安装 ${pkg} 及 SM120 所需核心算子包..."
  "${VENV_DIR}/bin/uv" pip install --python "${VENV_DIR}/bin/python" \
    --prerelease=allow \
    "${pkg}" \
    pillow requests huggingface_hub
}

if ! install_sglang; then
  echo "[WARN] 默认 pip 源安装失败，切换 AutoDL 学术加速 + PyPI 官方源重试..."
  set +u
  [ -f /etc/network_turbo ] && source /etc/network_turbo
  set -u
  "${VENV_DIR}/bin/uv" pip install --python "${VENV_DIR}/bin/python" \
    --index-url https://pypi.org/simple \
    --extra-index-url https://download.pytorch.org/whl/cu128 \
    --prerelease=allow \
    "sglang[all]${SGLANG_VERSION:+==${SGLANG_VERSION}}" \
    pillow requests huggingface_hub
fi

# 确认 sgl-deep-gemm 与 flashinfer 已就位（SM120 DeepSeek-V4.1 关键依赖）
"${VENV_DIR}/bin/python" -c "
for mod in ('sglang', 'torch', 'triton', 'flashinfer'):
    try:
        m = __import__(mod)
        print(f'[OK] {mod}:', getattr(m, '__version__', 'loaded'))
    except Exception as e:
        print(f'[WARN] {mod}: {e}')
"

if ! "${VENV_DIR}/bin/python" -c "import deep_gemm" 2>/dev/null; then
  echo "[INFO] 尝试补充安装 sgl-deep-gemm..."
  "${VENV_DIR}/bin/uv" pip install --python "${VENV_DIR}/bin/python" --prerelease=allow sgl-deep-gemm || \
    echo "[WARN] sgl-deep-gemm 未能从 PyPI 安装，若 sglang 内置/预装已包含则可忽略。"
fi

echo "============================================================"
echo "[4/6] 还原 sybil-ds41 Dockerfile 中的 SM120 补丁（无 Docker 版）"
echo "============================================================"
# 4.1 补丁 1: runtime/flash_mla_sm120.py (修复 V4.1 ratio-1/2 prefill 64-token page-split 与独立 extra scratch buffer)
SGLANG_PKG_DIR=$("${VENV_DIR}/bin/python" -c "import sglang, pathlib; print(pathlib.Path(sglang.__file__).resolve().parent)")
TARGET_MLA="${SGLANG_PKG_DIR}/kernels/ops/attention/flash_mla_sm120.py"
SRC_MLA="${SYBIL_REPO}/runtime/flash_mla_sm120.py"

if [ -f "${SRC_MLA}" ]; then
  mkdir -p "$(dirname "${TARGET_MLA}")"
  if [ -f "${TARGET_MLA}" ]; then
    [ -f "${TARGET_MLA}.orig" ] || cp -p "${TARGET_MLA}" "${TARGET_MLA}.orig"
    if grep -q 'buffer_tag="extra"' "${TARGET_MLA}"; then
      echo "[OK] 上游 SGLang 已包含 flash_mla_sm120 extra scratch buffer 修复，保留原文件。"
    else
      echo "[PATCH] 应用 sybil-ds41/runtime/flash_mla_sm120.py -> ${TARGET_MLA}"
      cp -f "${SRC_MLA}" "${TARGET_MLA}"
    fi
  else
    echo "[PATCH] 安装 sybil-ds41/runtime/flash_mla_sm120.py -> ${TARGET_MLA}"
    cp -f "${SRC_MLA}" "${TARGET_MLA}"
  fi
  "${VENV_DIR}/bin/python" -c "import sglang.kernels.ops.attention.flash_mla_sm120 as m; print('[OK] flash_mla_sm120 import OK:', m.__file__)"
else
  echo "[WARN] 未找到 ${SRC_MLA}，跳过 flash_mla_sm120.py 补丁。"
fi

# 4.2 补丁 2: 构建适配 AutoDL venv & mlock 降级的 adapter（放在本地 SSD /root/autodl-tmp/dsv41-adapter）
mkdir -p "${ADAPTER_DIR}"
cp -f "${SYBIL_REPO}/adapter/row_store.cpp" "${ADAPTER_DIR}/row_store.cpp"
cp -f "${SYBIL_REPO}/adapter/engram_backend.py" "${ADAPTER_DIR}/engram_backend.py"

# 对 row_store.cpp 做无侵入增强：当 DSV41_ALLOW_UNLOCKED_RAM=1 时，mlock 失败降级为警告而非 std::abort()
"${VENV_DIR}/bin/python" - "${ADAPTER_DIR}/row_store.cpp" <<'PYEOF'
import sys, pathlib
p = pathlib.Path(sys.argv[1])
src = p.read_text()
old = 'if (mlock(s->resident,s->resident_size)) fail("RAM mode requires memlock capability and sufficient RAM");'
new = '''if (mlock(s->resident,s->resident_size)) {
      const char *allow_unlocked = std::getenv("DSV41_ALLOW_UNLOCKED_RAM");
      if (allow_unlocked && std::strcmp(allow_unlocked, "1") == 0) {
        std::fprintf(stderr, "[WARN] mlock failed (errno=%d), continuing with unlocked host RAM (MAP_SHARED|MAP_POPULATE)\\n", errno);
      } else {
        fail("RAM mode requires memlock capability and sufficient RAM");
      }
    }'''
if old in src:
    p.write_text(src.replace(old, new, 1))
    print("[PATCH] row_store.cpp 已添加 DSV41_ALLOW_UNLOCKED_RAM=1 降级保护")
else:
    print("[INFO] row_store.cpp 未匹配到原 mlock 行，跳过补丁")
PYEOF

# 对 engram_backend.py 做 venv 路径增强：补充搜索 $VIRTUAL_ENV 和 /usr/local/cuda*/lib64 下的 libcudart.so
"${VENV_DIR}/bin/python" - "${ADAPTER_DIR}/engram_backend.py" <<'PYEOF'
import sys, pathlib
p = pathlib.Path(sys.argv[1])
src = p.read_text()
needle = "_paths += glob.glob('/usr/local/lib/python*/site-packages/nvidia/cuda_runtime/lib/libcudart.so*')"
add = needle + """
_paths += glob.glob('/usr/local/cuda*/lib64/libcudart.so*')
_venv = os.environ.get('VIRTUAL_ENV', '')
if _venv:
    _paths += glob.glob(_venv + '/lib/python*/site-packages/nvidia/cuda_runtime/lib/libcudart.so*')
_paths += glob.glob('/root/miniconda3/lib/python*/site-packages/nvidia/cuda_runtime/lib/libcudart.so*')"""
if needle in src and "_venv = os.environ.get" not in src:
    p.write_text(src.replace(needle, add, 1))
    print("[PATCH] engram_backend.py 已补充 venv/conda/cuda lib64 的 libcudart.so 检索路径")
PYEOF

echo "[BUILD] 编译 ${ADAPTER_DIR}/librow_store.so ..."
g++ -O2 -Wall -Wextra -Werror -std=c++17 -shared -fPIC -pthread \
  "${ADAPTER_DIR}/row_store.cpp" -o "${ADAPTER_DIR}/librow_store.so"

# 4.3 补丁 3: 编写增强版 sitecustomize.py
# - 默认启用 SM120 PagedIndexerMetadata (force_deep_gemm_metadata=True) 补丁，不依赖是否启用 sybil engram
# - 仅当 DSV41_USE_SYBIL_ENGRAM=1 且 DSV41_SOURCE 已设置时，才接管 EngramEmbedding（留作备用降级方案）
cat <<'PYEOF' > "${ADAPTER_DIR}/sitecustomize.py"
"""SM120 PagedIndexerMetadata patch + optional sybil Engram adapter hook."""
import importlib.abc
import importlib.machinery
import os
import sys


class DSV41Loader(importlib.abc.Loader):
    def __init__(self, original):
        self.original = original

    def create_module(self, spec):
        return self.original.create_module(spec)

    def exec_module(self, module):
        self.original.exec_module(module)
        if module.__name__ == "sglang.srt.layers.engram":
            if os.environ.get("DSV41_USE_SYBIL_ENGRAM") == "1" and os.environ.get("DSV41_SOURCE"):
                from engram_backend import install
                install(module)
        elif module.__name__ == "sglang.srt.layers.attention.dsv4.metadata":
            cls = getattr(module, "PagedIndexerMetadata", None)
            if cls is not None and not getattr(cls, "_dsv41_sm120_patched", False):
                original = cls.__post_init__

                def post_init(self):
                    if getattr(module, "_IS_SM120", False) and getattr(self, "compress_ratio", None) in (1, 2):
                        self.force_deep_gemm_metadata = True
                    original(self)

                cls.__post_init__ = post_init
                cls._dsv41_sm120_patched = True


class DSV41Finder(importlib.abc.MetaPathFinder):
    def find_spec(self, fullname, path=None, target=None):
        targets = {"sglang.srt.layers.attention.dsv4.metadata"}
        if os.environ.get("DSV41_USE_SYBIL_ENGRAM") == "1" and os.environ.get("DSV41_SOURCE"):
            targets.add("sglang.srt.layers.engram")
        if fullname not in targets:
            return None
        spec = importlib.machinery.PathFinder.find_spec(fullname, path)
        if spec is not None:
            spec.loader = DSV41Loader(spec.loader)
        return spec


if os.environ.get("DSV41_SM120_PATCH", "1") == "1":
    sys.meta_path.insert(0, DSV41Finder())
PYEOF

echo "============================================================"
echo "[5/6] 清理 pip / uv 下载缓存，释放 /root/autodl-tmp 空间"
echo "============================================================"
rm -rf /root/autodl-tmp/pip_cache/* /root/autodl-tmp/uv_cache/* /root/autodl-tmp/tmp/*

echo "============================================================"
echo "[6/6] 安装后磁盘与能力验收"
echo "============================================================"
df -h / /root/autodl-tmp /root/autodl-fs /dev/shm

ROOT_PCT=$(df -P / | awk 'NR==2 {gsub("%",""); print $5}')
TMP_AVAIL_GB=$(df -BG /root/autodl-tmp | awk 'NR==2 {gsub("G",""); print $4}')
echo "系统盘 / 使用率: ${ROOT_PCT}% (要求 < 80%)"
echo "/root/autodl-tmp 可用空间: ${TMP_AVAIL_GB}G (要求 >= 10G)"

if [ "${ROOT_PCT}" -ge 80 ]; then
  echo "[ERROR] 系统盘 / 使用率已达 ${ROOT_PCT}% (>= 80%)，请立即排查！" >&2
  exit 1
fi
if [ "${TMP_AVAIL_GB}" -lt 10 ]; then
  echo "[WARN] /root/autodl-tmp 可用空间仅 ${TMP_AVAIL_GB}G (< 10G)，建议清理不必要的缓存。"
fi

echo "--- 检查 sglang.launch_server 关键参数支持 ---"
"${VENV_DIR}/bin/python" -m sglang.launch_server --help 2>&1 | grep -E "engram-config|speculative-dspark|enable-decoder-swa-bounded-replay|moe-runner-backend|attention-backend|tool-call-parser|reasoning-parser" || true

echo "[DONE] 阶段二环境构建完成！下一步可执行: bash ${SYBIL_REPO}/autodl-scripts/02_start_server.sh"
