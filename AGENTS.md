# AGENTS.md — DeepSeek-V4.1-Flash-1017 AutoDL Deployment Contract

This file is the canonical operating specification for AI coding agents (Codex, Claude Code, Antigravity, etc.) deploying or maintaining `deepseek-ai/DeepSeek-V4.1-Flash-1017` on AutoDL. Read this before running any command on a remote AutoDL instance.

---

## 1. Non-Negotiable Hard Constraints

1. **No Docker**: AutoDL standard containers have no host Docker daemon. **NEVER** run `docker build`, `docker run`, or `docker compose`. Reproduce all container steps natively in `/opt/dsv41-venv` (system disk, baked into AutoDL Custom Image).
2. **100% Standalone Repository**: All deployment scripts (`autodl-scripts/`) and runtime patches (`patches/`) are owned directly in this repository. Do **NOT** depend at runtime on the upstream reference submodule (`deepseek-v4.1-flash-4x-rtx-pro-6000/`).
3. **Pinned Model Identity**:
   - Repo: `deepseek-ai/DeepSeek-V4.1-Flash-1017`
   - Commit revision: `1bae0e1088993b9b82de08f59de5be5a34e42170`
   - Size & count: **83 files**, **48 `.safetensors` shards**, **475.26 GiB** (~510 GB).
   - Target path: `/root/autodl-fs/models/DeepSeek-V4.1-Flash-1017`
4. **Three-Disk Isolation (Custom-Image-Safe Layout)**:
   - `/` (**30 GB** overlay — **persisted in AutoDL "保存镜像"**): Store ONLY static runtime artifacts: `/opt/dsv41-venv` (~11 GiB), `/opt/dsv41-adapter` (~44 KiB), and `/etc/profile.d/dsv41.sh`. **NEVER** write models, pip/uv/HF/Triton/FlashInfer/DeepGEMM caches, or logs here. Usage MUST remain `< 80%` (typically ~35% after baking).
   - `/root/autodl-fs` (**600 GB** AutoFS shared storage, **~196K inodes**): **ONLY** store model weights, git repos, and deployment scripts/patches (`/root/autodl-fs/ds41-deploy`). **NEVER** create Python venvs or unpack thousands of small files here.
   - `/root/autodl-tmp` (**50 GB** local NVMe SSD — **ephemeral per instance**): Store all volatile caches (`TMPDIR`, `HF_HOME`, `PIP_CACHE_DIR`, `UV_CACHE_DIR`, `TRITON_CACHE_DIR`, `TORCH_EXTENSIONS_DIR`, `FLASHINFER_WORKSPACE_BASE`, `DG_JIT_CACHE_DIR`), `state/api-key` (`chmod 600`), and server logs. Clean `pip_cache`/`uv_cache` after installation and keep `>= 10 GB` free.
5. **Target GPU Hardware (Stage 2)**:
   - `4 × NVIDIA RTX PRO 6000 Blackwell` (96 GB GDDR7 × 4 = 384 GB VRAM, compute capability **`sm_120`**, PCIe Gen 5, no NVLink; dual-NUMA topology: GPU0–1 on NUMA 0, GPU2–3 on NUMA 1).
   - `>= 88 vCPU / >= 440 GB RAM` (verified on `208 vCPU / 1.0 TiB RAM`, `ulimit -l = unlimited`), host driver `580.95.05` (CUDA 13.0), base image `PyTorch 2.8.0 / Python 3.12 (ubuntu22.04) / CUDA 12.8`.
6. **Architecture, Memory & Serving Policy**:
   - **Host-RAM Engram offload is mandatory**: Enable `SGLANG_ENABLE_DSV41_ENGRAM_HOST_TABLE=1` (fits ~189 GiB FP8 Engram tables in host RAM; do NOT use the 128 GB host's NVMe offload path).
   - **CUDA 13.x Toolkit inside Venv**: AutoDL's base image ships CUDA 12.8, while `deep_gemm` requires `nvcc >= 12.9`. Always point `CUDA_HOME` / `CUDA_PATH` / `PATH` / `LD_LIBRARY_PATH` to `/opt/dsv41-venv/lib/python3.12/site-packages/nvidia/cu13` (`nvcc 13.5`).
   - **NEVER** enable B200/`sm_100`-only flags (e.g., `--enable-nvidia-megakernel`).
   - **Graceful `mlock` degradation**: AutoDL containers may restrict `ulimit -l`; never abort startup on `mlock` EPERM/ENOMEM (`DSV41_ALLOW_UNLOCKED_RAM=1`).
   - **PCIe Cross-NUMA NCCL Policy**: On 4×PCIe dual-NUMA machines, set `NCCL_P2P_DISABLE=1 NCCL_IB_DISABLE=1` and pass `--disable-custom-all-reduce` so 4-rank collectives never hang or error.
   - **Port & 3-Protocol API**: Default port is **`6008`** (matches AutoDL Custom Service forwarding). Expose all 3 native SGLang `0.5.23` protocols simultaneously: OpenAI Chat Completions (`/v1/chat/completions`), OpenAI Responses (`/v1/responses`, requires `--enable-response-store`), and Anthropic Messages (`/v1/messages`), protected by `--api-key`.
7. **Secrets Hygiene**: **NEVER** commit SSH passwords, API keys, `HF_TOKEN`, or user-specific AutoDL Custom Service URLs to Git. Store runtime secrets in `/root/autodl-tmp/state/api-key` (`chmod 600`) and use `~/.ssh/config` aliases (`autodl-cpu`, `autodl-gpu`) with key-based auth.

---

## 2. Repository Map

| Path | Role |
|---|---|
| [`README.md`](README.md) | Concise repository landing page & doc/script index |
| [`AGENTS.md`](AGENTS.md) / [`CLAUDE.md`](CLAUDE.md) | Agent operating rules & invariants (this file) |
| [`docs/README.md`](docs/README.md) | Documentation directory index & reading order |
| [`docs/ARCHITECTURE.md`](docs/ARCHITECTURE.md) | Hardware contract, 3-disk isolation, Custom Image layout, Host-RAM Engram & `sm_120` patch design |
| [`docs/STAGE1-DOWNLOAD.md`](docs/STAGE1-DOWNLOAD.md) | Stage 1 SOP: CPU download, monitoring & acceptance gate |
| [`docs/STAGE2-DEPLOY.md`](docs/STAGE2-DEPLOY.md) | Stage 2 SOP: 4×RTX PRO 6000 venv build, Custom Image baking, serving & 3-protocol/vision/speed verification |
| [`docs/TROUBLESHOOTING.md`](docs/TROUBLESHOOTING.md) | Verified failure modes (`INC-01`–`INC-12`), empirical speed benchmarks, and root-cause fixes |
| [`patches/patch_flash_mla_sm120.py`](patches/patch_flash_mla_sm120.py) | Surgical 3-hunk SM120 patcher for SGLang `0.5.23+` `flash_mla_sm120.py` |
| [`patches/adapter/sitecustomize.py`](patches/adapter/sitecustomize.py) | Runtime bootstrap: `os.memfd_create` syscall-319 polyfill + decoupled `DSV41_SM120_PATCH=1` + optional Engram offload |
| [`patches/adapter/row_store.cpp`](patches/adapter/row_store.cpp) | C++ Engram row store with graceful `mlock` fallback (`DSV41_ALLOW_UNLOCKED_RAM=1`) |
| [`patches/adapter/engram_backend.py`](patches/adapter/engram_backend.py) | Python ctypes bridge for `librow_store.so` with venv `libcudart.so` lookup |
| [`autodl-scripts/00_download_model.sh`](autodl-scripts/00_download_model.sh) | Stage 1 resumable download (`HF LFS + network_turbo + aria2c -j 1 -x 8 -s 8`) |
| [`autodl-scripts/00_verify_model.sh`](autodl-scripts/00_verify_model.sh) | Stage 1 integrity & disk gate (supports `VERIFY_HASH=1` full SHA256 check) |
| [`autodl-scripts/01_setup_venv.sh`](autodl-scripts/01_setup_venv.sh) | Stage 2 preflight, `/opt/dsv41-venv` build, `/opt/dsv41-adapter` compile, and SM120 patch verification |
| [`autodl-scripts/02_start_server.sh`](autodl-scripts/02_start_server.sh) | Stage 2 TP4/EP4 SGLang launcher (`PORT=6008`, 3 protocols, `API_KEY`, Engram/`mlock`/NCCL handling) |
| [`autodl-scripts/03_verify_api.sh`](autodl-scripts/03_verify_api.sh) | Stage 2 auth (`401`), `/v1/models`, Chat/Responses/Anthropic Messages, native vision, tok/s & telemetry gate |
| [`autodl-scripts/04_start_cf_tunnel.sh`](autodl-scripts/04_start_cf_tunnel.sh) | Optional Cloudflare Tunnel helper (not required when using AutoDL Custom Service) |
| [`deepseek-v4.1-flash-4x-rtx-pro-6000/`](deepseek-v4.1-flash-4x-rtx-pro-6000/) | Upstream reference submodule only (not used at runtime) |

---

## 3. Known Anti-Patterns (DO NOT REPEAT)

See [`docs/TROUBLESHOOTING.md`](docs/TROUBLESHOOTING.md) (`INC-01`–`INC-12`) for full evidence. Summary of traps to avoid:

| ID | Trap | Why It Fails on AutoDL | Mandatory Alternative |
|---|---|---|---|
| `INC-01` | Assuming `python3` is in SSH `PATH` | Non-login SSH skips `/root/.bashrc`; conda lives in `/root/miniconda3/bin` | Always prepend `/root/miniconda3/bin:/opt/conda/bin` to `PATH` and source `/etc/profile.d/dsv41.sh` |
| `INC-02` | Running `huggingface-cli` or `huggingface_hub[hf_transfer]` | `huggingface_hub >= 2.x` removed `huggingface-cli` and `hf-transfer`; legacy `<1.0` stalls (~28 KB/12s) | Use `aria2c` driven by `HfApi().list_repo_tree(...)` manifest |
| `INC-03` | Using `hf download` with `hf_xet` (no `HF_TOKEN`) over `network_turbo` | `cas-server.xethub.hf.co` returns `401 Unauthorized` across AutoDL's proxy pool; `HF_XET_HIGH_PERFORMANCE=1` resets connections | Set `HF_HUB_DISABLE_XET=1` and fetch HF LFS `resolve/<rev>/...` via `aria2c --all-proxy=$https_proxy` |
| `INC-04` | Direct download from `hf-mirror.com` / `modelscope.cn` or 64-conn `aria2c` on AutoFS | CPU nodes hard-cap public WAN at **100 Mbps (`11 MiB/s`)**; 64-conn fragments AutoFS | Route HF LFS through `/etc/network_turbo` with `aria2c -j 1 -x 8 -s 8 --file-allocation=none` (`48–54 MiB/s`, peak `94 MiB/s`) |
| `INC-05` | Using upstream `sybil-ds41/adapter/` unmodified | Couples SM120 patch to `DSV41_SOURCE`; `row_store.cpp` aborts on `mlock` failure; misses venv `libcudart.so` | Use this repo's standalone [`patches/adapter/`](patches/adapter/) (`DSV41_SM120_PATCH=1`, `DSV41_ALLOW_UNLOCKED_RAM=1`) |
| `INC-06` | Running `uv pip install` without explicit domestic index | `uv` ignores `/etc/pip.conf` (`mirrors.aliyun.com`) and hangs trying direct `pypi.org` without proxy | Pass `--index-url https://mirrors.aliyun.com/pypi/simple` (and unset proxies for domestic PyPI; enable `/etc/network_turbo` only for PyTorch/FlashInfer/SGLang foreign wheel indexes) |
| `INC-07` | Blindly overwriting `flash_mla_sm120.py` with upstream file | Breaks `sglang 0.5.23+` by deleting `flashinfer_dsv4_decode_supports_num_heads` | Run [`patches/patch_flash_mla_sm120.py`](patches/patch_flash_mla_sm120.py) (surgical 3-hunk patch) |
| `INC-08` | Leaving `CUDA_HOME=/usr/local/cuda` (12.8) when running `deep_gemm` | `deep_gemm` raises `NVCC version must be at least 12.9` | Point `CUDA_HOME`/`CUDA_PATH`/`PATH`/`LD_LIBRARY_PATH` to `/opt/dsv41-venv/lib/python3.12/site-packages/nvidia/cu13` (`nvcc 13.0.88`) |
| `INC-09` | Running `SGLANG_ENABLE_DSV41_ENGRAM_HOST_TABLE=1` on AutoDL Conda Python 3.12 without `memfd_create` patch | Conda Python 3.12 lacks `os.memfd_create`, crashing `sglang/srt/layers/engram.py` with `AttributeError` | Load [`patches/adapter/sitecustomize.py`](patches/adapter/sitecustomize.py) which polyfills `os.memfd_create` via `libc.syscall(319, ...)` |
| `INC-10` | Using `echo "$HELP_TEXT" \| grep -q` under `set -euo pipefail` | `grep -q` exits early and triggers `SIGPIPE (141)` on `echo`, causing `has_flag` to silently return false | Always use here-strings: `grep -q -- "$1" <<< "${HELP_TEXT}"` |
| `INC-11` | Killing SGLang during slow cold AutoFS Engram loading or running without `NCCL_P2P_DISABLE=1` | 4 ranks doing 4 KB `mmap` faults on uncached 189 GiB AutoFS shards thrash to ~1–3 MB/s per rank; cross-NUMA PCIe P2P can hang | Check `/proc/<pid>/io` (`rchar`) and `majflt` before assuming a hang; pre-warm `model-00047/00048` sequentially with multi-stream 16 MiB `pread` (~92–176 MB/s into page cache); keep `NCCL_P2P_DISABLE=1 NCCL_IB_DISABLE=1 --disable-custom-all-reduce` and `STARTUP_TIMEOUT_SEC >= 5400` |
| `INC-12` | Running `pkill -f "sglang.launch_server"` inside `ssh ... "..."` | `pkill -f` matches its own SSH wrapper command line and kills the SSH call with exit 143 | Always bracket the first character: `pkill -f '[s]glang.launch_server'` |
| `INC-13` | Leaving `nvidia-cuda-nvcc` unpinned (`13.5.37`) or omitting `cu13/lib64` & unversioned `.so` symlinks | FlashInfer `fp4_quantization_120f` JIT fails with CCCL header mismatch (`nvcc 13.5` vs `CUDART_VERSION 13000`) and then `ld: cannot find -lcudart` | Pin `nvidia-cuda-nvcc/crt/nvvm/nvjitlink==13.0.*` (`13.0.88`), symlink `cu13/lib64 -> lib`, create unversioned `*.so -> *.so.*` and `stubs/libcuda.so` symlinks (`01_setup_venv.sh` enforces & tests `block_scale_interleave`) |
| `INC-14` | Trusting `free -h` / `/proc/meminfo` (host 1 TiB) instead of container cgroup `memory.max` (440 GiB) | Pre-warming 189 GiB (`47/48`) + 194 GiB `Shmem` pegs container at `438/440 GiB`, causing kernel direct-reclaim thrashing (10 min/shard) | **Always check `/sys/fs/cgroup/memory.max` + `memory.current` upfront in ANY environment**; evict stale shard page cache via `POSIX_FADV_DONTNEED` before launch and use `02_start_server.sh`'s cgroup-aware sliding-window pre-warmer (`< limit - 75 GiB`) |
| `INC-15` | Launching `--speculative-algorithm DSPARK` without `--speculative-draft-model-path` | SGLang re-scans all 48 shards (22+ min on AutoFS) even though DSpark only keeps `mtp.*` from 3 shards (`00044/45/46`, `7.4 GiB`) | `02_start_server.sh` auto-builds `/root/autodl-tmp/dspark-draft` symlinking only `mtp.*` shards + filtered index and passes `--speculative-draft-model-path` |
| `INC-16` | Running SGLang `0.5.23` `v41_indexer` unpatched on `sm_120` | `is_sm100_or_newer()` is `True` on `sm_120` while `DEEPGEMM_PAGED_SPARSE_MQA_LOGITS` is `False` (`sm100_sparse_mqa_logits.cuh` is SM100-only), crashing with `RuntimeError` | [`patches/adapter/sitecustomize.py`](patches/adapter/sitecustomize.py) patches `v41_indexer.make_candidate_indexer` to return `(DenseBlocksBackend, DenseBlocksBackend)` on `sm_120` with SM120 DeepGEMM prefill enabled |

---

## 4. Two-Stage Execution Protocol & Acceptance Gates

### Stage 1: CPU / No-GPU Instance (Download & Integrity Gate)
1. **Preflight**: Confirm `/root/autodl-fs` has `>= 550 GB` free.
2. **Download in `tmux`**:
   ```bash
   tmux new-session -d -s ds41-dl \
     'bash /root/autodl-fs/ds41-deploy/autodl-scripts/00_download_model.sh 2>&1 | tee -a /root/autodl-tmp/logs/download_hf_aria2.log'
   ```
3. **Stage 1 Acceptance Gate** (must all pass before releasing CPU instance):
   - `bash /root/autodl-fs/ds41-deploy/autodl-scripts/00_verify_model.sh` exits `0`
   - Directory size = `475.26 GiB`, zero `*.incomplete` / `*.aria2`, `48/48` shards matching `model.safetensors.index.json`, `/` `< 80%`.

### Stage 2: 4 × RTX PRO 6000 GPU Instance (Build, Bake Custom Image, Serve & Verify)
1. **Preflight & Build** (skip if booting from an already-baked AutoDL Custom Image with `/opt/dsv41-venv`):
   ```bash
   bash /root/autodl-fs/ds41-deploy/autodl-scripts/01_setup_venv.sh
   ```
   Verify: 4 × 96 GB RTX PRO 6000 visible, `/opt/dsv41-venv` & `/opt/dsv41-adapter` healthy, `os.memfd_create` polyfill & `flash_mla_sm120` & `deep_gemm` pass self-check, `/` `< 80%` (~35%), `/root/autodl-tmp` `>= 10 GB` free.
2. **Launch Server** (in `tmux`, default `PORT=6008` for AutoDL Custom Service):
   ```bash
   tmux new-session -d -s ds41-srv \
     'bash /root/autodl-fs/ds41-deploy/autodl-scripts/02_start_server.sh'
   ```
   Verify `/health` returns `200` on `127.0.0.1:6008` with Host-RAM Engram offload, DSpark block 5, `--enable-response-store`, `deepseekv41` tool/reasoning parsers, and `--api-key`.
3. **Stage 2 Acceptance Gate**:
   ```bash
   BASE_URL=http://127.0.0.1:6008 bash /root/autodl-fs/ds41-deploy/autodl-scripts/03_verify_api.sh
   ```
   Must pass: unauthenticated `401`, `/v1/models`, OpenAI `/v1/chat/completions` (`19 + 23 = 42`), OpenAI `/v1/responses` (`42`), Anthropic `/v1/messages` (`42`), native single-image vision test, single-concurrency decode throughput (`tok/s`) & TTFT, plus 4-GPU VRAM, host RAM, and disk report.

---

## 5. Keeping Documentation Accurate

Whenever you discover a new failure mode, kernel incompatibility, SGLang CLI change, or performance finding:
1. Update the affected script under `autodl-scripts/` or patch under `patches/` and sync to `/root/autodl-fs/ds41-deploy/` on AutoDL.
2. Append the structured incident record (Symptom / Root Cause / Fix / Verification) to [`docs/TROUBLESHOOTING.md`](docs/TROUBLESHOOTING.md).
3. Update Section 3 of `AGENTS.md` (and `CLAUDE.md` if high-impact) so future agents avoid the trap immediately.
