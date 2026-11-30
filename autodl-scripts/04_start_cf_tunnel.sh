#!/usr/bin/env bash
# ==============================================================================
# Stage 2 - Step 5: 启动 Cloudflare Tunnel 暴露本机 127.0.0.1:8000 服务
# - 二进制安装在 /root/autodl-tmp/bin/cloudflared（不占系统盘 /）
# - 默认使用 --protocol http2（国内主机比 QUIC/UDP 稳定得多）
# - 若提供 CF_TUNNEL_TOKEN，运行固定命名隧道；否则启动免登录 Quick Tunnel (*.trycloudflare.com)
# ==============================================================================
set -euo pipefail

BIN_DIR="/root/autodl-tmp/bin"
LOG_DIR="/root/autodl-tmp/logs"
STATE_DIR="/root/autodl-tmp/state"
CF_BIN="${BIN_DIR}/cloudflared"
CF_LOG="${LOG_DIR}/cloudflared.log"
CF_URL_FILE="${STATE_DIR}/cf-tunnel-url"
LOCAL_URL="${LOCAL_URL:-http://127.0.0.1:8000}"
CF_PROTOCOL="${CF_PROTOCOL:-http2}"
CF_TUNNEL_TOKEN="${CF_TUNNEL_TOKEN:-}"

mkdir -p "${BIN_DIR}" "${LOG_DIR}" "${STATE_DIR}"

if [ ! -x "${CF_BIN}" ]; then
  echo "[INFO] 正在下载 cloudflared-linux-amd64 至 ${CF_BIN} ..."
  (
    set +u
    [ -f /etc/network_turbo ] && source /etc/network_turbo >/dev/null 2>&1
    set -u
    curl -fsSL --retry 3 \
      "https://github.com/cloudflare/cloudflared/releases/latest/download/cloudflared-linux-amd64" \
      -o "${CF_BIN}.tmp"
  )
  chmod +x "${CF_BIN}.tmp"
  mv -f "${CF_BIN}.tmp" "${CF_BIN}"
fi

"${CF_BIN}" --version

# 清理代理变量，让 cloudflared 直连 Cloudflare Edge（http2 TCP 443）
unset http_proxy https_proxy all_proxy HTTP_PROXY HTTPS_PROXY ALL_PROXY || true

echo "[INFO] 启动 cloudflared (protocol=${CF_PROTOCOL}) -> ${LOCAL_URL}"
if [ -n "${CF_TUNNEL_TOKEN}" ]; then
  exec "${CF_BIN}" tunnel --no-autoupdate --protocol "${CF_PROTOCOL}" run --token "${CF_TUNNEL_TOKEN}" 2>&1 | tee -a "${CF_LOG}"
else
  rm -f "${CF_URL_FILE}"
  # 边跑边抓取 *.trycloudflare.com 地址写入 ${CF_URL_FILE}
  exec "${CF_BIN}" tunnel --no-autoupdate --protocol "${CF_PROTOCOL}" --url "${LOCAL_URL}" 2>&1 | tee -a "${CF_LOG}"
fi
