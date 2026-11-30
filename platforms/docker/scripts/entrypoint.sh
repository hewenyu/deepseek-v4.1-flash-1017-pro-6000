#!/usr/bin/env bash
# ==============================================================================
# Container Entrypoint for DeepSeek-V4.1-Flash-1017 (4x RTX PRO 6000 sm_120)
#
# Modes:
#   serve         (default) Launch 4-GPU TP4/EP4 SGLang server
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

CMD="${1:-serve}"
case "${CMD}" in
  serve)
    shift || true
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
