# ==============================================================================
# Thin Production Overlay on Official lmsysorg/sglang (CUDA 13.0 / SM120)
# for DeepSeek-V4.1-Flash-1017 on 4x NVIDIA RTX PRO 6000 Blackwell
#
# Ready out-of-the-box for Lium.io, RunPod, Vast.ai, and standard Docker:
#   - Official lmsysorg/sglang:v0.5.23-cu130 (matched PyTorch, CUDA 13.0 nvcc,
#     FlashInfer, DeepGEMM, huggingface-hub, hf-xet)
#   - Standalone SM120/Engram patches & compiled librow_store.so
#   - Built-in openssh-server (Port 22) + persistent pod mode (CMD ["pod"])
#   - CI workflow flattens the built image to 1 single layer via streaming
#     `docker export | docker import` so Lium.io nodes skip boot-time repackaging.
#
# Build from repository root:
#   docker build -f platforms/docker/Dockerfile -t dsv41-pro6000:latest .
# ==============================================================================
ARG SGLANG_IMAGE=lmsysorg/sglang:v0.5.23-cu130
FROM ${SGLANG_IMAGE}

ARG ADAPTER_DIR=/opt/dsv41-adapter

LABEL org.opencontainers.image.title="deepseek-v4.1-flash-1017-pro-6000" \
      org.opencontainers.image.description="Official SGLang cu130 + standalone SM120/Engram patches, SSH pod support & 3-protocol launcher for DeepSeek-V4.1-Flash-1017 on 4x RTX PRO 6000 Blackwell" \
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

# 1. Add lightweight downloader/ops utilities + openssh-server for Lium.io / RunPod SSH pods
RUN apt-get update -qq && \
    apt-get install -y -qq --no-install-recommends aria2 tmux openssh-server && \
    apt-get clean && \
    rm -rf /var/lib/apt/lists/* && \
    mkdir -p /var/run/sshd /root/.ssh /workspace && \
    chmod 700 /root/.ssh && \
    sed -i 's/^#*PermitRootLogin.*/PermitRootLogin yes/' /etc/ssh/sshd_config && \
    sed -i 's/^#*PubkeyAuthentication.*/PubkeyAuthentication yes/' /etc/ssh/sshd_config && \
    sed -i 's/^#*PasswordAuthentication.*/PasswordAuthentication no/' /etc/ssh/sshd_config && \
    grep -q '^PermitRootLogin ' /etc/ssh/sshd_config || echo 'PermitRootLogin yes' >> /etc/ssh/sshd_config && \
    grep -q '^PubkeyAuthentication ' /etc/ssh/sshd_config || echo 'PubkeyAuthentication yes' >> /etc/ssh/sshd_config

# 2. Copy standalone SM120 patches, shared verification scripts, and Docker entrypoint
WORKDIR /opt/dsv41
COPY patches /opt/dsv41/patches
COPY scripts /opt/dsv41/scripts
COPY platforms/docker/scripts /opt/dsv41/docker

# 3. Apply surgical SM120 patch to SGLang's flash_mla_sm120.py, build librow_store.so & clean caches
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
      "${ADAPTER_DIR}/row_store.cpp" -o "${ADAPTER_DIR}/librow_store.so" && \
    printf '%s\n' \
      'export PATH="/root/.cargo/bin:/opt/sglang/bin:/usr/local/nvidia/bin:/usr/local/cuda/bin:${PATH}"' \
      'export CUDA_HOME=/usr/local/cuda' \
      'export VIRTUAL_ENV=/opt/sglang' \
      'export ADAPTER_DIR=/opt/dsv41-adapter' \
      'export PYTHONPATH="/opt/dsv41-adapter${PYTHONPATH:+:${PYTHONPATH}}"' \
      'export TORCH_CUDA_ARCH_LIST=12.0' \
      'export DSV41_SM120_PATCH=1' \
      'export DSV41_ALLOW_UNLOCKED_RAM=1' \
      'export SGLANG_ENABLE_DSV41_ENGRAM_HOST_TABLE=1' \
      'export HF_XET_HIGH_PERFORMANCE=1' \
      > /etc/profile.d/dsv41.sh && \
    chmod 644 /etc/profile.d/dsv41.sh && \
    rm -rf /root/.cache /tmp/* /var/tmp/*

# 4. Build-time CPU-safe verification (nvcc, sshd, SM120 patches, sitecustomize, hf_xet)
RUN nvcc --version && \
    command -v sshd && \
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

for dist_name in ("sglang", "torch", "flashinfer-python", "huggingface-hub", "hf-xet"):
    try:
        print(f"  {dist_name} == {importlib.metadata.version(dist_name)}")
    except importlib.metadata.PackageNotFoundError:
        print(f"  {dist_name} (editable/bundled)")
print(f"[BUILD VERIFY PASS] hf_xet={importlib.metadata.version('hf-xet')} sglang_root={sgl_root}")
PYEOF

WORKDIR /workspace
EXPOSE 22 8000

ENTRYPOINT ["/opt/dsv41/docker/entrypoint.sh"]
CMD ["pod"]
