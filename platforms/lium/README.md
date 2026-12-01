# Lium.io Deployment Guide (Verified)

> **Status: Verified (2026-12-01)** — End-to-end deployment, 7-dimension benchmark, and 3-protocol + vision acceptance verified on a Lium.io `4 × NVIDIA RTX PRO 6000 Blackwell Server Edition` node (`566 GB RAM` / `509 GiB` cgroup limit, `1.4 TB` NVMe, `3.08 Gbps` down, `$6.80/h` Spot).
>
> Full 7-dimension benchmark report: **[`BENCHMARK.md`](BENCHMARK.md)**

---

## 1. Node Selection Checklist

Before renting a `4×RTXPRO6000` node via `lium ls --gpu RTXPRO6000 -c 4`, verify these hard thresholds:

| Requirement | Minimum | Verified Reference Node |
|---|---|---|
| **GPUs** | `4 × RTX PRO 6000 Blackwell` (96 GB × 4) | `4 × RTX PRO 6000 Server Edition` (600W TDP, single-NUMA `PHB`) |
| **Host RAM / cgroup** | `>= 384–440 GiB` effective cgroup quota | `566 GiB` host / `509.0 GiB` cgroup v2 `memory.max` |
| **Free Disk** | `>= 600 GB` local NVMe | `1.2 TB` free NVMe (`/workspace`) |
| **Download Bandwidth** | `>= 1.5–3.0 Gbps` | `3.08 Gbps` down / `1.57 Gbps` up (`475.26 GiB` in ~52 min) |
| **Max CUDA Driver** | `>= 13.0` | `13.1` (driver `595.91.07`) |
| **Tier** | `Secure` for long-running services; `Spot` for short testing | `Spot` (`$6.80/h` / `$1.70/GPU·h`) |

---

## 2. One-Command Pod Launch (`lium` CLI)

```bash
# 1. Initialize Lium CLI & SSH key once
lium init

# 2. List available 4x RTX PRO 6000 nodes
lium ls --gpu RTXPRO6000 -c 4

# 3. Launch pod with our pre-built GHCR image (SSH :22 + Unified API :8000)
lium up <NODE_ID_OR_HUID> \
  --name dsv41-pro6000 \
  --image ghcr.io/hewenyu/deepseek-v4.1-flash-1017-pro-6000:latest \
  --internal-ports 22,8000 \
  --no-backup \
  --no-ssh \
  --verify-gpus \
  --timeout 900 \
  -y \
  --json
```

> **Important**: Always pass `--no-backup` so Lium does not attempt to back up the 475 GiB model volume.

---

## 3. High-Speed Weight Download (`hf_xet`)

Save a free read-only HuggingFace token (`chmod 600`) inside the pod (outside Git) and run inside `tmux`:

```bash
lium exec dsv41-pro6000 -- '
mkdir -p /workspace/state /workspace/logs
tmux new-session -d -s dl "source /etc/profile.d/dsv41_runtime.sh && export HF_TOKEN=\"<YOUR_HF_TOKEN>\" && export HF_XET_HIGH_PERFORMANCE=1 && /opt/dsv41/docker/download_model.sh 2>&1 | tee /workspace/logs/download.log"
'
```

- Verified sustained throughput: `140–311 MiB/s` (`1.2–2.6 Gbps`), completing all `83` files (`48` shards, `475.26 GiB`) in **~52 minutes**.
- If a download session is interrupted and restarted, clear any leftover `.cache/huggingface/download/*.incomplete` temp files once `83/83` finishes before running `verify_model.sh`.

---

## 4. Launch 4-GPU SGLang 3-Protocol Server

```bash
lium exec dsv41-pro6000 -- '
mkdir -p /workspace/logs /workspace/state
tmux new-session -d -s srv "source /etc/profile.d/dsv41_runtime.sh && export PATH=/opt/sglang/bin:/usr/local/cuda/bin:\$PATH && PORT=8000 ENABLE_API_KEY=1 NCCL_P2P_DISABLE=1 /opt/dsv41/docker/start_server.sh 2>&1 | tee /workspace/logs/sglang_server.log"
'
```

- **Cold boot timing on NVMe**: `48/48` shards load in **34 seconds**, and full startup to `/health 200` (including `189 GiB` Host-RAM Engram + first-run `sm_120` FlashInfer/DeepGEMM JIT + CUDA graph capture) takes **~10 minutes**.
- **Page-cache hygiene tip (`INC-14`)**: Right after downloading 475 GiB, container page cache can sit near `memory.max`. Once `48/48` shards finish loading, dropping stale page cache on shards `00001..00043` via `POSIX_FADV_DONTNEED` immediately frees `~120 GiB` of cgroup headroom for the `189 GiB` Engram table.
- **API Key**: Auto-generated with `chmod 600` at `/workspace/state/api-key` (never commit to Git).
- **Public access**: Lium maps container port `8000` to an external port shown in `lium describe dsv41-pro6000`. For HTTPS, optionally run `/opt/dsv41/scripts/start_cf_tunnel.sh`.

---

## 5. Verification, Benchmark & Teardown

```bash
# 1. 3-protocol + vision + 401 auth + single-stream speed acceptance gate
lium exec dsv41-pro6000 -- 'BASE_URL=http://127.0.0.1:8000 API_KEY_FILE=/workspace/state/api-key bash /opt/dsv41/scripts/verify_api.sh'

# 2. Multi-concurrency benchmark (C=1, 2, 4, 8)
lium exec dsv41-pro6000 -- 'BASE_URL=http://127.0.0.1:8000 API_KEY_FILE=/workspace/state/api-key bash /opt/dsv41/scripts/benchmark.sh'

# 3. Terminate pod immediately when finished to stop per-second billing
lium rm dsv41-pro6000 -y
```
