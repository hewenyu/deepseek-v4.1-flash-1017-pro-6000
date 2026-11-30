#!/usr/bin/env bash
# ==============================================================================
# Platform-Agnostic Cloudflare Tunnel Helper
#
# Environment variables:
#   LOCAL_URL       (default: http://127.0.0.1:8000)
#   CF_TUNNEL_TOKEN (optional; named tunnel token. Omit for Quick Tunnel)
#   CF_PROTOCOL     (default: http2)
#   WORK_DIR        (default: /tmp/dsv41-cf)
# ==============================================================================
set -euo pipefail

WORK_DIR="${WORK_DIR:-/tmp/dsv41-cf}"
BIN_DIR="${WORK_DIR}/bin"
LOG_DIR="${WORK_DIR}/logs"
CF_BIN="${CF_BIN:-$(command -v cloudflared || echo "${BIN_DIR}/cloudflared")}"
CF_LOG="${LOG_DIR}/cloudflared.log"
LOCAL_URL="${LOCAL_URL:-http://127.0.0.1:8000}"
CF_PROTOCOL="${CF_PROTOCOL:-http2}"
CF_TUNNEL_TOKEN="${CF_TUNNEL_TOKEN:-}"

mkdir -p "${BIN_DIR}" "${LOG_DIR}"

if [ ! -x "${CF_BIN}" ]; then
  ARCH="$(uname -m)"
  case "${ARCH}" in
    x86_64|amd64) CF_ARCH="amd64" ;;
    aarch64|arm64) CF_ARCH="arm64" ;;
    *) echo "[FAIL] Unsupported arch: ${ARCH}" >&2; exit 1 ;;
  esac
  echo "[INFO] Downloading cloudflared-linux-${CF_ARCH} to ${CF_BIN} ..."
  curl -fsSL --retry 3 \
    "https://github.com/cloudflare/cloudflared/releases/latest/download/cloudflared-linux-${CF_ARCH}" \
    -o "${CF_BIN}.tmp"
  chmod +x "${CF_BIN}.tmp"
  mv -f "${CF_BIN}.tmp" "${CF_BIN}"
fi

"${CF_BIN}" --version
unset http_proxy https_proxy all_proxy HTTP_PROXY HTTPS_PROXY ALL_PROXY || true

echo "[INFO] Starting cloudflared (protocol=${CF_PROTOCOL}) -> ${LOCAL_URL}"
if [ -n "${CF_TUNNEL_TOKEN}" ]; then
  exec "${CF_BIN}" tunnel --no-autoupdate --protocol "${CF_PROTOCOL}" run --token "${CF_TUNNEL_TOKEN}" 2>&1 | tee -a "${CF_LOG}"
else
  exec "${CF_BIN}" tunnel --no-autoupdate --protocol "${CF_PROTOCOL}" --url "${LOCAL_URL}" 2>&1 | tee -a "${CF_LOG}"
fi
