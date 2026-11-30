# Docker Deployment (Lium.io / RunPod / Generic GPU Hosts)

Pre-built slim Docker image published to GitHub Container Registry (**GHCR**):

```text
ghcr.io/hewenyu/deepseek-v4.1-flash-1017-pro-6000:latest
```

Built as a **thin (~20 MB) overlay** on top of the official **`lmsysorg/sglang:v0.5.23-cu130`** image—preserving pre-matched PyTorch, CUDA 13.0 `nvcc`/headers, FlashInfer, and DeepGEMM while baking in our standalone SM120/Engram patches ([`patches/`](../../patches/)), 3-shard DSpark launcher, `hf-xet` (`HF_XET_HIGH_PERFORMANCE=1`) downloader, and 3-protocol verification suite. Because it layers directly over official `lmsysorg/sglang`, GPU cloud hosts (RunPod / Lium.io) that already cache base SGLang layers only pull our tiny top layer.

---

## Hardware & Cloud Selection Checklist

- **GPUs**: `4 × NVIDIA RTX PRO 6000 Blackwell` (96 GB × 4 = 384 GB VRAM, `sm_120`), host driver `580+` (CUDA 13.0).
- **Host RAM (Effective cgroup quota)**: `>= 384–512 GiB` (for ~189 GiB shared Host-RAM Engram tables + shard loading headroom).
- **Local NVMe / Persistent Volume**: `>= 600 GB` free (`475.26 GiB` model + JIT caches).
- **Network (for fast download)**: `>= 2.5–10 Gbps` (at 10 Gbps with `HF_XET_HIGH_PERFORMANCE=1`, 475 GiB downloads in ~8–12 minutes).
- **Shared Memory**: Pass `--shm-size=64g` (or `--ipc=host`) on Docker hosts.

---

## Quick Start

### 1. Download Weights (Fast `hf_xet` Mode)

```bash
docker run --rm \
  -v /workspace:/workspace \
  -e HF_TOKEN="hf_your_read_token" \
  -e HF_XET_HIGH_PERFORMANCE=1 \
  ghcr.io/hewenyu/deepseek-v4.1-flash-1017-pro-6000:latest download
```

> **Tip**: On RunPod, run this step on a cheap CPU/single-GPU Pod attached to a 600 GB Network Volume, then attach the same volume to your 4× RTX PRO 6000 Pod for instant startup.

### 2. Launch 3-Protocol Server (OpenAI Chat + Responses + Anthropic Messages)

```bash
docker run -d --name dsv41 \
  --gpus all \
  --shm-size=64g \
  -p 8000:8000 \
  -v /workspace:/workspace \
  -e API_KEY="sk-your-strong-secret-key" \
  -e MODEL_DIR="/workspace/models/DeepSeek-V4.1-Flash-1017" \
  -e CACHE_DIR="/workspace/cache" \
  ghcr.io/hewenyu/deepseek-v4.1-flash-1017-pro-6000:latest serve
```

> **One-step auto-download + serve**: Add `-e AUTO_DOWNLOAD=1 -e HF_TOKEN="hf_..."` to download automatically if `MODEL_DIR` is empty.
> **Persist JIT caches**: Mounting `/workspace/cache` persists `flashinfer_cache`, `deepgemm_cache`, and `triton_cache` across restarts so `sm_120` kernels compile only once!

### 3. Verify API & Run Concurrency Benchmark

```bash
# 3-protocol + vision + 401 auth + single-stream tok/s gate
docker exec -e BASE_URL=http://127.0.0.1:8000 -e API_KEY="sk-your-strong-secret-key" \
  dsv41 /opt/dsv41/scripts/verify_api.sh

# Multi-concurrency benchmark (C=1, 2, 4, 8)
docker exec -e BASE_URL=http://127.0.0.1:8000 -e API_KEY="sk-your-strong-secret-key" \
  dsv41 /opt/dsv41/scripts/benchmark.sh
```

### 4. (Optional) Expose HTTPS via Cloudflare Tunnel (Lium.io / Firewalled Hosts)

```bash
docker exec -d -e LOCAL_URL=http://127.0.0.1:8000 -e CF_TUNNEL_TOKEN="your-cf-token" \
  dsv41 /opt/dsv41/scripts/start_cf_tunnel.sh
```

---

## Key Environment Variables

| Variable | Default | Description |
|---|---|---|
| `MODEL_DIR` | `/workspace/models/DeepSeek-V4.1-Flash-1017` | Path to pinned model weights |
| `CACHE_DIR` | `/workspace/cache` | Persistent dir for JIT (`flashinfer`/`deepgemm`/`triton`), HF cache, and DSpark draft symlinks |
| `AUTO_DOWNLOAD` | `0` | Set `1` to auto-download weights before serving if missing |
| `DOWNLOAD_MODE` | `auto` | `auto` (`hf_xet` with `aria2` fallback), `hf_xet`, or `aria2` |
| `PORT` | `8000` | Single port serving `/v1/chat/completions`, `/v1/responses`, `/v1/messages` |
| `API_KEY` | *(auto-generated)* | API key for Bearer / `x-api-key` auth (saved `0600` to `STATE_DIR/api-key` if omitted) |
| `MEMORY_FRACTION` | `0.85` | SGLang `--mem-fraction-static` |
| `CONTEXT_LENGTH` | `409600` | SGLang `--context-length` |
| `NCCL_P2P_DISABLE` | `1` | Safe default for cross-NUMA dual-root PCIe nodes; set `0` if single-root PCIe P2P works |
| `EXTRA_SGLANG_ARGS` | *(empty)* | Extra CLI flags appended verbatim to `sglang.launch_server` |

---

## Local Build

```bash
docker build -f platforms/docker/Dockerfile -t dsv41-pro6000:latest .
```
