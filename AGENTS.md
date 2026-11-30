# AGENTS.md — DeepSeek-V4.1-Flash-1017 AutoDL Deployment Contract

This file is the canonical operating specification for AI coding agents (Codex, Claude Code, Antigravity, etc.) deploying or maintaining `deepseek-ai/DeepSeek-V4.1-Flash-1017` on AutoDL. Read this before running any command on a remote AutoDL instance.

---

## 1. Non-Negotiable Hard Constraints

1. **No Docker**: AutoDL standard containers have no host Docker daemon. **NEVER** run `docker build`, `docker run`, or `docker compose`. Reproduce all container steps natively in `/root/autodl-tmp/venv`.
2. **Pinned Model Identity**:
   - Repo: `deepseek-ai/DeepSeek-V4.1-Flash-1017`
   - Commit revision: `1bae0e1088993b9b82de08f59de5be5a34e42170`
   - Size & count: **83 files**, **48 `.safetensors` shards**, **475.26 GiB** (~510 GB).
   - Target path: `/root/autodl-fs/models/DeepSeek-V4.1-Flash-1017`
3. **Three-Disk Isolation (Prevent Disk Exhaustion)**:
   - `/` (**30 GB** overlay): **NEVER** write models, venvs, pip/uv/HF/Triton/DeepGEMM caches here. Usage MUST remain `< 80%`.
   - `/root/autodl-fs` (**600 GB** AutoFS shared storage, **~196K inodes**): **ONLY** store model weights, git repos, and deployment scripts. **NEVER** create Python venvs or unpack thousands of small files here.
   - `/root/autodl-tmp` (**50 GB** local SSD): Store all venvs (`/root/autodl-tmp/dl-venv`, `/root/autodl-tmp/venv`), compiled adapters (`/root/autodl-tmp/dsv41-adapter`), caches (`TMPDIR`, `HF_HOME`, `PIP_CACHE_DIR`, `UV_CACHE_DIR`, `TRITON_CACHE_DIR`, `TORCH_EXTENSIONS_DIR`, `FLASHINFER_WORKSPACE_BASE`, `DG_JIT_CACHE_DIR`), and logs. Clean `pip_cache`/`uv_cache` after installation and keep `>= 10 GB` free.
4. **Target GPU Hardware (Stage 2)**:
   - `4 × NVIDIA RTX PRO 6000 Blackwell` (96 GB GDDR7 × 4 = 384 GB VRAM, compute capability **`sm_120`**, PCIe Gen 5, no NVLink).
   - `88 vCPU / 440 GB RAM`, host driver `580.95.05` (CUDA 13.0), image `PyTorch 2.8.0 / Python 3.12 (ubuntu22.04) / CUDA 12.8`.
5. **Architecture & Memory Policy**:
   - **Host-RAM Engram offload is mandatory** (440 GB RAM fits the ~189 GiB FP8 Engram tables; do NOT use the 128 GB host's NVMe offload path).
   - **NEVER** enable B200/`sm_100`-only flags (e.g., `--enable-nvidia-megakernel`).
   - **Graceful `mlock` degradation**: AutoDL containers may restrict `ulimit -l`; never abort startup on `mlock` EPERM/ENOMEM.
   - **PCIe NCCL fallback**: If 4-GPU PCIe initialization hangs or errors, retry with `NCCL_P2P_DISABLE=1 NCCL_IB_DISABLE=1`.
6. **Secrets Hygiene**: Never commit SSH passwords, API keys, `HF_TOKEN`, or host credentials to Git. Use `~/.ssh/config` aliases (e.g., `autodl-cpu`, `autodl-gpu`) with key-based auth.

---

## 2. Repository Map

| Path | Role |
|---|---|
| [`README.md`](README.md) | Concise repository landing page & doc/script index |
| [`AGENTS.md`](AGENTS.md) / [`CLAUDE.md`](CLAUDE.md) | Agent operating rules & invariants (this file) |
| [`docs/README.md`](docs/README.md) | Documentation directory index & reading order |
| [`docs/ARCHITECTURE.md`](docs/ARCHITECTURE.md) | Hardware contract, 3-disk isolation, 440 GB RAM Engram & `sm_120` patch design |
| [`docs/STAGE1-DOWNLOAD.md`](docs/STAGE1-DOWNLOAD.md) | Stage 1 SOP: CPU download, monitoring & acceptance gate |
| [`docs/STAGE2-DEPLOY.md`](docs/STAGE2-DEPLOY.md) | Stage 2 SOP: 4×RTX PRO 6000 venv build, serving & API/vision/speed verification |
| [`docs/TROUBLESHOOTING.md`](docs/TROUBLESHOOTING.md) | Verified failure modes, empirical speed benchmarks, and root-cause fixes |
| [`deepseek-v4.1-flash-4x-rtx-pro-6000/`](deepseek-v4.1-flash-4x-rtx-pro-6000/) | Upstream reference submodule (`sybil-solutions/deepseek-v4.1-flash-4x-rtx-pro-6000`) |
| [`autodl-scripts/00_download_model.sh`](autodl-scripts/00_download_model.sh) | Stage 1 resumable download (`HF LFS + network_turbo + aria2c -j 1 -x 8 -s 8`) |
| [`autodl-scripts/00_verify_model.sh`](autodl-scripts/00_verify_model.sh) | Stage 1 integrity & disk gate (supports `VERIFY_HASH=1` full SHA256 check) |
| [`autodl-scripts/01_setup_venv.sh`](autodl-scripts/01_setup_venv.sh) | Stage 2 hardware preflight, venv build, and no-Docker `sm_120` patches |
| [`autodl-scripts/02_start_server.sh`](autodl-scripts/02_start_server.sh) | Stage 2 TP4/EP4 SGLang launcher with Engram/`mlock`/NCCL auto-fallback |
| [`autodl-scripts/03_verify_api.sh`](autodl-scripts/03_verify_api.sh) | Stage 2 `/v1/models`, text, native vision, single-stream tok/s & telemetry check |

---

## 3. Known Anti-Patterns (DO NOT REPEAT)

See [`docs/TROUBLESHOOTING.md`](docs/TROUBLESHOOTING.md) for full evidence. Summary of traps to avoid:

| Trap | Why It Fails on AutoDL | Mandatory Alternative |
|---|---|---|
| Assuming `python3` is in SSH `PATH` | Non-login SSH skips `/root/.bashrc`; conda lives in `/root/miniconda3/bin` | Always prepend `/root/miniconda3/bin:/opt/conda/bin` to `PATH` |
| Running `huggingface-cli` or `pip install huggingface_hub[hf_transfer]` | `huggingface_hub >= 2.x` removed `huggingface-cli` and `hf-transfer` extra; legacy `<1.0` `hf_transfer` stalls (~28 KB/12s) | Use `aria2c` driven by `HfApi().list_repo_tree(...)` manifest |
| Using `hf download` with `hf_xet` (no `HF_TOKEN`) over `network_turbo` | `cas-server.xethub.hf.co` returns `401 Unauthorized` across AutoDL's load-balanced proxy pool; `HF_XET_HIGH_PERFORMANCE=1` triggers `Connection reset by peer` | Set `HF_HUB_DISABLE_XET=1` and fetch standard HF LFS `resolve/<rev>/...` URLs via `aria2c --all-proxy=$https_proxy` |
| Direct download from `hf-mirror.com` or `modelscope.cn` (no proxy) on CPU node | `hf-mirror` ≈ 0.5 MB/s; AutoDL CPU nodes hard-cap public WAN at **100 Mbps (`11 MiB/s`)** regardless of connection count | Route HF LFS through AutoDL intranet proxy `/etc/network_turbo` (`48–54 MiB/s`, peaks `83 MiB/s`) |
| Multi-file 64-connection `aria2c` on `/root/autodl-fs` | Causes random write fragmentation on `AutoFS` and sparse placeholders | Use `-j 1 -x 8 -s 8 --file-allocation=none` (single file sequential write) |
| Using `sybil-ds41/adapter/sitecustomize.py` unmodified without `DSV41_SOURCE` | Disables the `sm_120` `PagedIndexerMetadata` patch if `DSV41_SOURCE` is unset | Use `01_setup_venv.sh`'s decoupled `sitecustomize.py` (`DSV41_SM120_PATCH=1`) |
| Using `sybil-ds41/adapter/row_store.cpp` unmodified in `OFFLOAD_MODE=ram` | Calls `std::abort()` on `mlock` failure when container `ulimit -l` is capped | Use `01_setup_venv.sh`'s patched copy with `DSV41_ALLOW_UNLOCKED_RAM=1` |
| Mixing proxy + domestic mirror (`network_turbo` + `hf-mirror.com` / pip mirror) | AutoDL proxy slows domestic mirrors and breaks domestic routing | Always `unset http_proxy https_proxy all_proxy HTTP_PROXY HTTPS_PROXY ALL_PROXY` before accessing domestic mirrors |

---

## 4. Two-Stage Execution Protocol & Acceptance Gates

### Stage 1: CPU / No-GPU Instance (Download & Script Prep)
1. **Preflight**: Run `df -h / /root/autodl-tmp /root/autodl-fs` and confirm `/root/autodl-fs` has `>= 550 GB` free. Abort if not mounted or insufficient.
2. **Cache Isolation**: Create `/root/autodl-tmp/{tmp,hf_home,pip_cache,uv_cache,cache,logs}` and lock env vars in `/root/autodl-tmp/env_cache.sh`. Do **NOT** install GPU packages on the CPU machine.
3. **Clone & Sync Scripts**: Clone `sybil-solutions/deepseek-v4.1-flash-4x-rtx-pro-6000` to `/root/autodl-fs/sybil-ds41` and copy `autodl-scripts/*.sh` to `/root/autodl-fs/sybil-ds41/autodl-scripts/`.
4. **Download in `tmux`**:
   ```bash
   tmux new-session -d -s ds41-dl \
     'bash /root/autodl-fs/sybil-ds41/autodl-scripts/00_download_model.sh 2>&1 | tee -a /root/autodl-tmp/logs/download_hf_aria2.log'
   ```
5. **Stage 1 Acceptance Gate** (must all pass before releasing CPU instance):
   - `bash /root/autodl-fs/sybil-ds41/autodl-scripts/00_verify_model.sh` exits `0`
   - Directory size ≈ `475.26 GiB`
   - Zero `*.incomplete` and zero `*.aria2` files under `/root/autodl-fs/models/DeepSeek-V4.1-Flash-1017`
   - `48/48` `.safetensors` files match `model.safetensors.index.json`
   - `/` usage `< 80%`
   - Recommended before shutdown: `VERIFY_HASH=1` (with `network_turbo` active) for full 83-file SHA256/Git-blob verification.

### Stage 2: 4 × RTX PRO 6000 GPU Instance (Build, Serve & Verify)
1. **Preflight & Build**:
   ```bash
   bash /root/autodl-fs/sybil-ds41/autodl-scripts/01_setup_venv.sh
   ```
   Verify: 4 × 96 GB RTX PRO 6000 visible, `/dev/shm >= 16 GiB`, `flash_mla_sm120` imports cleanly, `librow_store.so` compiled, `/` `< 80%`, `/root/autodl-tmp` `>= 10 GB` free.
2. **Launch Server** (in `tmux`):
   ```bash
   tmux new-session -d -s ds41-srv \
     'bash /root/autodl-fs/sybil-ds41/autodl-scripts/02_start_server.sh'
   ```
   Verify `/health` returns 200 on `0.0.0.0:8000` with host-RAM Engram offload and DSpark block 5 active.
3. **Stage 2 Acceptance Gate**:
   ```bash
   bash /root/autodl-fs/sybil-ds41/autodl-scripts/03_verify_api.sh
   ```
   Must pass: `/v1/models`, arithmetic chat (`19 + 23 = 42`), native single-image vision test, single-concurrency decode throughput (`tok/s`) & TTFT, plus 4-GPU VRAM and host RAM report.

---

## 5. Keeping Documentation Accurate

Whenever you discover a new failure mode, kernel incompatibility, SGLang CLI change, or performance finding during Stage 1 or Stage 2:
1. Update the affected script under `autodl-scripts/` and sync it to `/root/autodl-fs/sybil-ds41/autodl-scripts/`.
2. Append the structured incident record (Symptom / Root Cause / Fix / Verification) to [`docs/TROUBLESHOOTING.md`](docs/TROUBLESHOOTING.md).
3. Update Section 3 of `AGENTS.md` if it represents a recurring trap for future agents.
