# CLAUDE.md

Read and follow [`AGENTS.md`](AGENTS.md) as the single source of truth for this repository before executing any command.

## Critical Reminders for Claude Code

1. **No Docker & 100% Standalone**: AutoDL containers have no Docker daemon; never run `docker build` / `docker run` / `docker compose`. All scripts (`autodl-scripts/`) and SM120/Engram patches (`patches/`) live directly in this repo—do not depend on the upstream submodule at runtime.
2. **Three-Disk Rule (AutoDL Custom Image Ready)**:
   - `/` (30 GB, persisted in AutoDL "保存镜像"): ONLY static `/opt/dsv41-venv` (~11 GiB), `/opt/dsv41-adapter`, and `/etc/profile.d/dsv41.sh`; keep `< 80%` (~35% after baking). No models, caches, or logs.
   - `/root/autodl-fs` (600 GB AutoFS): models, repos, scripts/patches only; **no venvs**.
   - `/root/autodl-tmp` (50 GB NVMe): volatile JIT/HF/pip/uv caches, `state/api-key` (`chmod 600`), and logs; keep `>= 10 GB` free.
3. **Model Download (Stage 1)**: Do NOT use `hf_xet` (`401 Unauthorized` over `network_turbo`) or public-WAN direct mirrors (capped at 11 MiB/s on CPU nodes). Use [`autodl-scripts/00_download_model.sh`](autodl-scripts/00_download_model.sh) (`HF LFS + network_turbo + aria2c -j 1 -x 8 -s 8`).
4. **Stage 2 SM120, CUDA 13.5, Conda `memfd_create` & AutoFS Cold-Load Traps**:
   - **Never overwrite `flash_mla_sm120.py`** with the old upstream copy on `sglang 0.5.23+`; always use [`patches/patch_flash_mla_sm120.py`](patches/patch_flash_mla_sm120.py).
   - **Always pin CUDA 13.0 (`nvcc 13.0.88`) & `cu13/lib64` symlinks**: Set `CUDA_HOME=/opt/dsv41-venv/lib/python3.12/site-packages/nvidia/cu13`, pin `nvidia-cuda-nvcc/crt/nvvm/nvjitlink==13.0.*` (unpinned `13.5` breaks FlashInfer CCCL headers against `CUDART_VERSION=13000` & host driver `580.95.05`), and symlink `cu13/lib64 -> lib` + unversioned `libcudart.so` + `stubs/libcuda.so` (`INC-08`, `INC-13`).
   - **Always keep [`patches/adapter/sitecustomize.py`](patches/adapter/sitecustomize.py)** on `PYTHONPATH`: AutoDL Conda Python 3.12 lacks `os.memfd_create` (polyfilled via `syscall(319)`), and `DSV41_SM120_PATCH=1` patches both `PagedIndexerMetadata` (split-128) and `v41_indexer.make_candidate_indexer` (`DenseBlocksBackend` fallback when `sm100_sparse_mqa_logits` is absent on `sm_120`, `INC-16`).
   - **Always pass `--speculative-draft-model-path`** (`INC-15`): `02_start_server.sh` auto-creates a 3-shard symlink dir (`/root/autodl-tmp/dspark-draft` for `00044/45/46`) so DSpark loads in seconds instead of re-scanning all 48 shards on AutoFS.
   - **Host-RAM Engram & Dual-NUMA PCIe**: Use `SGLANG_ENABLE_DSV41_ENGRAM_HOST_TABLE=1`, `NCCL_P2P_DISABLE=1 NCCL_IB_DISABLE=1 --disable-custom-all-reduce`, and never enable B200/`sm_100`-only flags (`--enable-nvidia-megakernel`).
   - **Always check real container cgroup memory quota (`INC-14`)**: Never trust `free -h` / `/proc/meminfo` alone in containerized environments (host may show 1 TiB while `/sys/fs/cgroup/memory.max` caps the container at 440 GiB!). `01_setup_venv.sh` & `02_start_server.sh` inspect cgroup v2/v1 limits upfront, clear stale page cache via `POSIX_FADV_DONTNEED`, and run a cgroup-aware sliding-window pre-warmer (`< limit - 75 GiB`) so 194 GiB `Shmem` + shard loading never trigger direct-reclaim thrashing.
   - **Cold AutoFS 189 GiB Engram Load**: Never kill SGLang if `/proc/<pid>/io` `rchar` or `majflt` is advancing; rely on the cgroup-aware sliding-window pre-warmer (`02_start_server.sh`) which evicts completed `01..46` shards before warming `47/48`.
   - **3-Protocol API on Port `6008`**: Serve `/v1/chat/completions`, `/v1/responses` (`--enable-response-store`), and `/v1/messages` with `--api-key` for AutoDL Custom Service (`:8443` → `127.0.0.1:6008`). Never commit API keys or private AutoDL URLs to Git.
5. **Troubleshooting Ledger**: Always check [`docs/TROUBLESHOOTING.md`](docs/TROUBLESHOOTING.md) (`INC-01`–`INC-12`) first when diagnosing issues, and record every new finding there.
