#!/usr/bin/env bash
# ==============================================================================
# Container Entrypoint for DeepSeek-V4.1-Flash-1017 (4x RTX PRO 6000 sm_120)
#
# Modes:
#   pod           (default) Start SSHD (Port 22) for Lium.io / RunPod pods.
#                           If AUTO_SERVE=1, also launches SGLang server;
#                           otherwise sleeps forever so you can SSH & manage via tmux.
#   serve                   Start SSHD (if key/root available) + launch SGLang server
#   download                Download pinned model weights (hf_xet -> aria2 fallback)
#   verify                  Run 3-protocol API, vision & speed verification
#   verify-model            Verify local model shards (set VERIFY_HASH=1 for SHA256)
#   benchmark               Run multi-concurrency benchmark (C=1, 2, 4, 8)
#   tunnel                  Start Cloudflare Tunnel HTTPS proxy
#   <any command>           Executes command directly inside prepared environment
# ==============================================================================
set -euo pipefail

export PYTHONPATH="${ADAPTER_DIR:-/opt/dsv41-adapter}${PYTHONPATH:+:${PYTHONPATH}}"
export DSV41_SM120_PATCH="${DSV41_SM120_PATCH:-1}"
export DSV41_ALLOW_UNLOCKED_RAM="${DSV41_ALLOW_UNLOCKED_RAM:-1}"

start_sshd_if_available() {
  if ! command -v sshd >/dev/null 2>&1; then
    return 0
  fi
  mkdir -p /var/run/sshd /root/.ssh
  chmod 700 /root/.ssh

  # Inject SSH public key from Lium.io / RunPod / Vast.ai environment variables
  local pubkey="${PUBLIC_KEY:-${SSH_PUBLIC_KEY:-${AUTHORIZED_KEYS:-}}}"
  if [ -n "${pubkey}" ]; then
    touch /root/.ssh/authorized_keys
    chmod 600 /root/.ssh/authorized_keys
    if ! grep -Fqx "${pubkey}" /root/.ssh/authorized_keys 2>/dev/null; then
      printf '%s\n' "${pubkey}" >> /root/.ssh/authorized_keys
    fi
  fi

  # Ensure host keys exist
  ssh-keygen -A >/dev/null 2>&1 || true

  # Export selected runtime env vars for interactive SSH shells (non-secret vars only)
  cat <<EOF > /etc/profile.d/dsv41_runtime.sh
export PATH="${PATH}"
export ADAPTER_DIR="${ADAPTER_DIR:-/opt/dsv41-adapter}"
export PYTHONPATH="${PYTHONPATH}"
export TORCH_CUDA_ARCH_LIST="${TORCH_CUDA_ARCH_LIST:-12.0}"
export DSV41_SM120_PATCH=1
export DSV41_ALLOW_UNLOCKED_RAM=1
export SGLANG_ENABLE_DSV41_ENGRAM_HOST_TABLE="${SGLANG_ENABLE_DSV41_ENGRAM_HOST_TABLE:-1}"
export HF_XET_HIGH_PERFORMANCE="${HF_XET_HIGH_PERFORMANCE:-1}"
EOF
  chmod 644 /etc/profile.d/dsv41_runtime.sh

  if ! pgrep -x sshd >/dev/null 2>&1; then
    /usr/sbin/sshd || echo "[WARN] Could not start sshd (non-root container?)" >&2
  fi
}

CMD="${1:-pod}"
case "${CMD}" in
  pod)
    shift || true
    start_sshd_if_available
    if [ "${AUTO_SERVE:-0}" = "1" ]; then
      exec /opt/dsv41/docker/start_server.sh "$@"
    fi
    echo "============================================================"
    echo "DeepSeek-V4.1-Flash-1017 Pod Ready (SSH listening on :22)"
    echo "Next steps over SSH (inside tmux):"
    echo "  1) Download weights: /opt/dsv41/docker/download_model.sh"
    echo "  2) Start 3-protocol server: /opt/dsv41/docker/start_server.sh"
    echo "  3) Verify API: /opt/dsv41/scripts/verify_api.sh"
    echo "============================================================"
    exec sleep infinity
    ;;
  serve)
    shift || true
    start_sshd_if_available
    exec /opt/dsv41/docker/start_server.sh "$@"
    ;;
  download)
    shift || true
    exec /opt/dsv41/docker/download_model.sh "$@"
    ;;
  verify)
    shift || true
    exec /opt/dsv41/scripts/verify_api.sh "$@"
    ;;
  verify-model)
    shift || true
    exec /opt/dsv41/scripts/verify_model.sh "$@"
    ;;
  benchmark)
    shift || true
    exec /opt/dsv41/scripts/benchmark.sh "$@"
    ;;
  tunnel)
    shift || true
    exec /opt/dsv41/scripts/start_cf_tunnel.sh "$@"
    ;;
  *)
    exec "$@"
    ;;
esac
