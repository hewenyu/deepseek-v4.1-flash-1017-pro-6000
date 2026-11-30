# AGENTS.md — DeepSeek-V4.1-Flash-1017 Multi-Platform Deployment Contract

This file is the single source of truth for AI coding agents (Codex, Claude Code, Antigravity, etc.) maintaining or deploying `deepseek-ai/DeepSeek-V4.1-Flash-1017` across GPU cloud platforms. Read this before running commands or editing deployment scripts.

---

## 1. Global Hard Constraints (All Platforms)

1. **100% Standalone Core**: All runtime patches (`patches/`) and shared verification scripts (`scripts/`) are owned directly in this repository. Do **NOT** depend at runtime on the upstream reference submodule (`deepseek-v4.1-flash-4x-rtx-pro-6000/`).
2. **Per-Platform Isolation**:
   - Platform-specific files (Dockerfiles, downloaders, launchers, cloud SOPs) MUST live under `platforms/<platform>/`.
   - Shared `sm_120`/Engram patches stay in `patches/`; shared model/API/benchmark/tunnel checks stay in `scripts/`.
   - **AutoDL (`platforms/autodl/`, Archived)** has no host Docker daemon—NEVER run Docker commands on AutoDL. **Docker-capable platforms** (e.g., `platforms/lium/`, `platforms/runpod/`, `platforms/docker/`) SHOULD use slim custom Docker images (`Dockerfile` referencing root `patches/` and `scripts/`).
3. **Pinned Model Identity**:
   - Repo: `deepseek-ai/DeepSeek-V4.1-Flash-1017`
   - Commit revision: `1bae0e1088993b9b82de08f59de5be5a34e42170`
   - Size & count: **83 files**, **48 `.safetensors` shards**, **475.26 GiB** (~510 GB).
4. **Target GPU Hardware (`4 × RTX PRO 6000 Blackwell`)**:
   - `4 × NVIDIA RTX PRO 6000 Blackwell` (96 GB GDDR7 × 4 = 384 GB VRAM, compute capability **`sm_120`**, PCIe Gen 5, no NVLink).
   - Host RAM: `>= 384–440 GiB` **effective container cgroup quota** (always verify `/sys/fs/cgroup/memory.max` + `memory.current`, never trust `free -h` / `/proc/meminfo` alone in containers — `INC-14`).
   - Host NVIDIA driver supporting CUDA 13.0 (`580+`).
5. **SM120 Architecture, Memory & Serving Invariants**:
   - **Host-RAM Engram offload**: Enable `SGLANG_ENABLE_DSV41_ENGRAM_HOST_TABLE=1` when effective RAM `>= 384 GiB` (~189 GiB FP8 Engram tables in shared host RAM).
   - **CUDA 13.0 Toolkit Pin (`nvcc 13.0.88`)**: `deep_gemm` requires `nvcc >= 12.9`, while `torch+cu130` / FlashInfer CCCL headers fail against unpinned `nvcc 13.5` (`INC-08`, `INC-13`). Pin `nvidia-cuda-nvcc/crt/nvvm/nvjitlink==13.0.*` (or use a CUDA `13.0.x` container image) and ensure `cu13/lib64 -> lib` + unversioned `libcudart.so` + `stubs/libcuda.so` symlinks exist when using Python wheel CUDA packages.
   - **Surgical SM120 Patches**:
     - Apply [`patches/patch_flash_mla_sm120.py`](patches/patch_flash_mla_sm120.py) to `sglang 0.5.23+` `flash_mla_sm120.py` (NEVER blindly overwrite it with older upstream copies — `INC-07`).
     - Keep [`patches/adapter/sitecustomize.py`](patches/adapter/sitecustomize.py) on `PYTHONPATH` with `DSV41_SM120_PATCH=1` (`os.memfd_create` syscall-319 polyfill, `PagedIndexerMetadata` split-128, and `v41_indexer.make_candidate_indexer` `DenseBlocksBackend` fallback — `INC-09`, `INC-16`).
   - **NEVER enable B200/`sm_100`-only flags** (e.g., `--enable-nvidia-megakernel`).
   - **Graceful `mlock` degradation**: Set `DSV41_ALLOW_UNLOCKED_RAM=1` so restricted `ulimit -l` containers never abort startup.
   - **DSpark 3-Shard Draft Dir (`INC-15`)**: When enabling `--speculative-algorithm DSPARK`, always build a lightweight symlink directory containing ONLY metadata + the 3 `mtp.*` shards (`00044/45/46`, `7.4 GiB`) + filtered `model.safetensors.index.json`, and pass `--speculative-draft-model-path`.
   - **Cross-NUMA PCIe NCCL Policy**: On 4×PCIe dual-NUMA (`SYS`) nodes, set `NCCL_P2P_DISABLE=1 NCCL_IB_DISABLE=1` and pass `--disable-custom-all-reduce`.
   - **3-Protocol Unified API**: Expose OpenAI Chat Completions (`/v1/chat/completions`), OpenAI Responses (`/v1/responses`, requires `--enable-response-store`), and Anthropic Messages (`/v1/messages`) on a single port, protected by `--api-key`, with `--tool-call-parser deepseekv41` and `--reasoning-parser deepseek-v41`.
6. **Secrets Hygiene**: **NEVER** commit SSH passwords, API keys, `HF_TOKEN`, Cloudflare Tunnel tokens, or private platform URLs to Git. Store runtime secrets with `chmod 600` outside the repo.

---

## 2. Repository Map

| Path | Scope | Role |
|---|---|---|
| [`README.md`](README.md) | Shared | Open-source repository landing page & quick start |
| [`AGENTS.md`](AGENTS.md) / [`CLAUDE.md`](CLAUDE.md) | Shared | Agent operating contract (`CLAUDE.md` delegates directly to `AGENTS.md`) |
| [`patches/patch_flash_mla_sm120.py`](patches/patch_flash_mla_sm120.py) | Shared | Surgical 3-hunk SM120 patcher for SGLang `0.5.23+` `flash_mla_sm120.py` |
| [`patches/adapter/sitecustomize.py`](patches/adapter/sitecustomize.py) | Shared | `os.memfd_create` polyfill + `DSV41_SM120_PATCH=1` (`PagedIndexer` & `v41_indexer`) + optional Engram offload |
| [`patches/adapter/row_store.cpp`](patches/adapter/row_store.cpp) | Shared | C++ Engram row store with graceful `mlock` fallback (`DSV41_ALLOW_UNLOCKED_RAM=1`) |
| [`patches/adapter/engram_backend.py`](patches/adapter/engram_backend.py) | Shared | Python ctypes bridge for `librow_store.so` with venv/CUDA `libcudart.so` lookup |
| [`scripts/verify_model.sh`](scripts/verify_model.sh) | Shared | Platform-agnostic model shard count, size & optional `VERIFY_HASH=1` SHA256 gate |
| [`scripts/verify_api.sh`](scripts/verify_api.sh) | Shared | Platform-agnostic `401` auth, `/v1/models`, 3-protocol API, vision & tok/s gate |
| [`scripts/benchmark.sh`](scripts/benchmark.sh) | Shared | Platform-agnostic multi-concurrency (`C=1,2,4,8`) streaming benchmark |
| [`scripts/start_cf_tunnel.sh`](scripts/start_cf_tunnel.sh) | Shared | Platform-agnostic Cloudflare Tunnel HTTPS exposure helper |
| [`platforms/README.md`](platforms/README.md) | Multi-Platform | Platform support matrix & directory conventions for adding new providers |
| [`platforms/autodl/`](platforms/autodl/README.md) | AutoDL (Archived) | Archived no-Docker AutoDL scripts (`scripts/`) and SOP/incident docs (`docs/`, `INC-01`–`INC-16`) |
| [`deepseek-v4.1-flash-4x-rtx-pro-6000/`](deepseek-v4.1-flash-4x-rtx-pro-6000/) | Reference | Upstream reference submodule only (not used at runtime) |

---

## 3. Known Anti-Patterns (DO NOT REPEAT)

Full root-cause incident records live in [`platforms/autodl/docs/TROUBLESHOOTING.md`](platforms/autodl/docs/TROUBLESHOOTING.md).

### A. Universal (`sm_120` / SGLang `0.5.23+` / Linux Containers)

| ID | Trap | Mandatory Alternative |
|---|---|---|
| `INC-05` | Using upstream `sybil-ds41/adapter/` unmodified | Use this repo's standalone [`patches/adapter/`](patches/adapter/) (`DSV41_SM120_PATCH=1`, `DSV41_ALLOW_UNLOCKED_RAM=1`) |
| `INC-07` | Overwriting `flash_mla_sm120.py` verbatim with older upstream copy | Apply [`patches/patch_flash_mla_sm120.py`](patches/patch_flash_mla_sm120.py) (preserves `flashinfer_dsv4_decode_supports_num_heads`) |
| `INC-08` | Running `deep_gemm` with `nvcc < 12.9` | Point `CUDA_HOME`/`PATH`/`LD_LIBRARY_PATH` to CUDA 13.0 toolchain (`nvcc 13.0.88`) |
| `INC-09` | Conda/older-glibc Python 3.12 lacking `os.memfd_create` | Keep [`patches/adapter/sitecustomize.py`](patches/adapter/sitecustomize.py) on `PYTHONPATH` (`syscall(319)` polyfill) |
| `INC-10` | `echo "$HELP_TEXT" \| grep -q` under `set -euo pipefail` (`SIGPIPE 141`) | Always use here-strings: `grep -q -- "$1" <<< "${HELP_TEXT}"` |
| `INC-12` | `pkill -f "sglang.launch_server"` inside `ssh ... "..."` (self-kills) | Bracket first char: `pkill -f '[s]glang.launch_server'` |
| `INC-13` | Unpinned `nvidia-cuda-nvcc` (`13.5`) or missing `cu13/lib64` & `libcudart.so` | Pin `nvidia-cuda-nvcc/crt/nvvm/nvjitlink==13.0.*`, symlink `cu13/lib64 -> lib`, unversioned `*.so`, and `stubs/libcuda.so` |
| `INC-14` | Trusting `free -h` / `/proc/meminfo` instead of container cgroup `memory.max` | Always inspect `/sys/fs/cgroup/memory.max` + `memory.current` upfront; avoid saturating cgroup page cache during shard load |
| `INC-15` | Launching `--speculative-algorithm DSPARK` without `--speculative-draft-model-path` | Build a 3-shard (`00044/45/46`, `7.4 GiB`) symlink draft dir + filtered index and pass `--speculative-draft-model-path` |
| `INC-16` | Running SGLang `0.5.23` `v41_indexer` unpatched on `sm_120` | [`patches/adapter/sitecustomize.py`](patches/adapter/sitecustomize.py) patches `make_candidate_indexer` to return `(DenseBlocksBackend, DenseBlocksBackend)` on `sm_120` |

### B. AutoDL-Specific Traps (Archived — Applies Only to `platforms/autodl/`)

- **`INC-01`**: Non-login SSH skips `/root/.bashrc`; prepend `/root/miniconda3/bin:/opt/conda/bin` and source `/etc/profile.d/dsv41.sh`.
- **`INC-02` / `INC-03` / `INC-04`**: AutoDL `network_turbo` breaks `hf_xet` (`401`) and CPU WAN is capped at `100 Mbps`; use `HF_HUB_DISABLE_XET=1` + `aria2c -j 1 -x 8 -s 8` through `network_turbo`. *(Note: On direct overseas clouds like Lium.io / RunPod with a free `HF_TOKEN`, `HF_XET_HIGH_PERFORMANCE=1` is preferred and can saturate 10 Gbps links.)*
- **`INC-06`**: `uv` ignores `/etc/pip.conf`; pass `--index-url https://mirrors.aliyun.com/pypi/simple` on domestic China hosts.
- **`INC-11`**: Cold 4 KB `mmap` loading of 189 GiB Engram shards over AutoFS is slow; check `/proc/<pid>/io` & `majflt` before assuming a hang, and use cgroup-aware sliding-window pre-warming.
- **Three-Disk Rule (AutoDL only)**: Keep `/` (`30 GB`) `< 80%` (static venv/adapter only for Custom Image), `/root/autodl-fs` (`600 GB`, ~196K inodes) for models/repos only (no venvs), and `/root/autodl-tmp` (`50 GB`) for volatile caches/logs (`>= 10 GB` free).

---

## 4. Adding or Deploying a New Platform

When building a new deployment under `platforms/<name>/` (e.g., `platforms/lium/`, `platforms/runpod/`):

1. Create `platforms/<name>/README.md` (hardware/RAM/bandwidth requirements, quick start, cost/storage notes) plus `Dockerfile` and/or `scripts/`.
2. Reuse root [`patches/`](patches/) directly (never duplicate patch code) and validate with the shared acceptance gates:
   - **Model Gate**: `MODEL_DIR=<path> bash scripts/verify_model.sh` exits `0` (`475.26 GiB`, `48/48` shards, zero `*.incomplete`/`*.aria2`).
   - **Serving Gate**: `BASE_URL=http://127.0.0.1:<port> API_KEY=<key> bash scripts/verify_api.sh` exits `0` (`401` auth check, `/v1/models`, Chat/Responses/Anthropic Messages `42`, native vision, tok/s & telemetry).
   - **Concurrency Benchmark (optional)**: `BASE_URL=http://127.0.0.1:<port> API_KEY=<key> bash scripts/benchmark.sh`.
3. Update [`platforms/README.md`](platforms/README.md) and root [`README.md`](README.md) status tables.

---

## 5. Keeping Documentation Accurate

Whenever you discover a new failure mode, SGLang CLI change, or platform quirk:
1. Update the relevant patch in `patches/` or platform script in `platforms/<platform>/`.
2. Record the incident (Symptom / Root Cause / Resolution / Verification) in the platform's troubleshooting doc (or [`platforms/autodl/docs/TROUBLESHOOTING.md`](platforms/autodl/docs/TROUBLESHOOTING.md) for shared/AutoDL issues).
3. Update Section 3 of `AGENTS.md` if the trap affects future deployments.
