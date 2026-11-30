# ==============================================================================
# Thin Production Overlay on Official lmsysorg/sglang (CUDA 13.0 / SM120)
# for DeepSeek-V4.1-Flash-1017 on 4x NVIDIA RTX PRO 6000 Blackwell
#
# Why FROM lmsysorg/sglang:v0.5.23-cu130?
#   - Pre-matched PyTorch + CUDA 13.0 nvcc/headers + FlashInfer + DeepGEMM
#   - Only adds a tiny (~20 MB) overlay layer with our standalone SM120/Engram
#     patches, 3-shard DSpark launcher, hf-xet downloader, and verify suite
#   - Many GPU cloud hosts (RunPod / Lium) already cache base sglang layers
#
# Build from repository root:
#   docker build -f platforms/docker/Dockerfile -t dsv41-pro6000:latest .
# ==============================================================================
ARG SGLANG_IMAGE=lmsysorg/sglang:v0.5.23-cu130
FROM ${SGLANG_IMAGE}

ARG ADAPTER_DIR=/opt/dsv41-adapter

LABEL org.opencontainers.image.title="deepseek-v4.1-flash-1017-pro-6000" \
      org.opencontainers.image.description="Official SGLang cu130 + standalone SM120/Engram patches & 3-protocol launcher for DeepSeek-V4.1-Flash-1017 on 4x RTX PRO 6000 Blackwell" \
      org.opencontainers.image.source="https://github.com/hewenyu/deepseek-v4.1-flash-1017-pro-6000" \
      org.opencontainers.image.licenses="MIT"

ENV DEBIAN_FRONTEND=noninteractive \
    PYTHONUNBUFFERED=1 \
    ADAPTER_DIR=${ADAPTER_DIR} \
    PYTHONPATH=${ADAPTER_DIR} \
    TORCH_CUDA_ARCH_LIST=12.0 \
    DSV41_SM120_PATCH=1 \
    DSV41_ALLOW_UNLOCKED_RAM=1 \
    SGLANG_ENABLE_DSV41_ENGRAM_HOST_TABLE=1 \
    HF_XET_HIGH_PERFORMANCE=1

# 1. Add lightweight downloader/ops utilities + hf-xet (high-speed HF transfers)
RUN apt-get update -qq && \
    apt-get install -y -qq --no-install-recommends aria2 tmux && \
    apt-get clean && \
    rm -rf /var/lib/apt/lists/* && \
    pip install --no-cache-dir -U "huggingface_hub[cli]" hf-xet

# 2. Copy standalone SM120 patches, shared verification scripts, and Docker entrypoint
WORKDIR /opt/dsv41
COPY patches /opt/dsv41/patches
COPY scripts /opt/dsv41/scripts
COPY platforms/docker/scripts /opt/dsv41/docker

# 3. Apply surgical SM120 patch to SGLang's flash_mla_sm120.py & build librow_store.so
RUN chmod +x /opt/dsv41/scripts/*.sh /opt/dsv41/docker/*.sh && \
    SGLANG_PKG_DIR=$(python3 -c "import importlib.util, pathlib; print(pathlib.Path(importlib.util.find_spec('sglang').origin).resolve().parent)") && \
    python3 /opt/dsv41/patches/patch_flash_mla_sm120.py \
      "${SGLANG_PKG_DIR}/kernels/ops/attention/flash_mla_sm120.py" && \
    mkdir -p "${ADAPTER_DIR}" && \
    cp -f /opt/dsv41/patches/adapter/row_store.cpp \
          /opt/dsv41/patches/adapter/engram_backend.py \
          /opt/dsv41/patches/adapter/sitecustomize.py \
          "${ADAPTER_DIR}/" && \
    g++ -O2 -Wall -Wextra -Werror -std=c++17 -shared -fPIC -pthread \
      "${ADAPTER_DIR}/row_store.cpp" -o "${ADAPTER_DIR}/librow_store.so"

# 4. Build-time CPU-safe verification (nvcc, SM120 patches, sitecustomize, hf_xet)
RUN nvcc --version && \
    test -f "${ADAPTER_DIR}/librow_store.so" && \
    python3 - <<'PYEOF'
import importlib.metadata, importlib.util, os, pathlib, sys
import hf_xet

fd = os.memfd_create("dsv41_docker_build_check", 0)
os.close(fd)

assert any(type(f).__name__ == "DSV41Finder" for f in sys.meta_path), "sitecustomize DSV41Finder not loaded!"

sgl_root = pathlib.Path(importlib.util.find_spec("sglang").origin).resolve().parent
mla_src = (sgl_root / "kernels/ops/attention/flash_mla_sm120.py").read_text(encoding="utf-8")
assert "flashinfer_dsv4_decode_supports_num_heads" in mla_src, "INC-07 regression!"
assert 'buffer_tag="extra"' in mla_src, "SM120 flash_mla_sm120 patch missing!"

for dist_name in ("sglang", "torch", "flashinfer-python", "hf-xet"):
    try:
        print(f"  {dist_name} == {importlib.metadata.version(dist_name)}")
    except importlib.metadata.PackageNotFoundError:
        print(f"  {dist_name} (editable/bundled)")
print(f"[BUILD VERIFY PASS] hf_xet={hf_xet.__version__} sglang_root={sgl_root}")
PYEOF

WORKDIR /workspace
EXPOSE 8000

ENTRYPOINT ["/opt/dsv41/docker/entrypoint.sh"]
CMD ["serve"]
