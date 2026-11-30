# Troubleshooting & Empirical Benchmark Ledger

This document records verified issues, empirical throughput measurements, and root-cause fixes encountered when deploying `deepseek-ai/DeepSeek-V4.1-Flash-1017` (`rev 1bae0e1088993b9b82de08f59de5be5a34e42170`) on AutoDL across Stage 1 (CPU download) and Stage 2 (4 × RTX PRO 6000 Blackwell `sm_120`).

---

## 1. Stage 1 Download Benchmarks (AutoDL West-C CPU Instance)

Measured on the same AutoDL CPU instance writing to `/root/autodl-fs` (`AutoFS`, 600 GB) against `deepseek-ai/DeepSeek-V4.1-Flash-1017`:

| Method | Proxy State | Observed Throughput | Stability / Issues | Verdict |
|---|---|---:|---|---|
| `curl` 1-stream to `hf-mirror.com` | Unset (direct) | `~0.5 MB/s` (timed out on 16 MB) | Severe throttling | Reject |
| `huggingface_hub<1.0` + `hf_transfer` | `network_turbo` OR `hf-mirror` | `28 KB / 12s` | Stalled immediately | Reject |
| `huggingface_hub 2.5.0` + `hf_xet` (`--max-workers 4`, `HF_XET_HIGH_PERFORMANCE=1`) | `network_turbo` | `~24 MB/s` avg (burst `69 MB/s`) | Frequent `Connection reset by peer` & `CAS Client Error` | Unstable |
| `huggingface_hub 2.5.0` + `hf_xet` (`--max-workers 2`, default perf) | `network_turbo` | `0 B / 8 min` | Repeated `401 Unauthorized` from `cas-server.xethub.hf.co` | Broken without `HF_TOKEN` |
| `ModelScope` + `aria2c` (`-j 4 -x 16 -s 16`, 64 conn) | Unset (direct) | Hard-capped at `11 MiB/s` | Hits AutoDL CPU 100 Mbps public-WAN cap; random writes on `AutoFS`; ETA ~11–12h | Slow fallback only |
| **HF LFS `resolve/<rev>` + `aria2c` (`-j 1 -x 8 -s 8`, `--file-allocation=none`)** | **`network_turbo` (`--all-proxy`)** | **`48–54 MiB/s` sustained (peaks `94 MiB/s`)** | **Zero 401s, zero disconnects, sequential single-file write on `AutoFS`, 475.26 GiB completed in ~3h** | **Selected Default** |

---

## 2. Stage 1 Incident Records

### INC-01: `python3: command not found` over Non-Login SSH
- **Symptom**: Running remote one-liners via `ssh autodl-cpu "python3 ..."` fails with `python3: command not found`.
- **Root Cause**: AutoDL installs Python 3.12 via Miniconda at `/root/miniconda3/bin`, which is only added to `PATH` inside interactive `/root/.bashrc`.
- **Resolution**: Prepend `/root/miniconda3/bin:/opt/conda/bin` to `PATH` at the top of every script and persist `/root/autodl-tmp/env_cache.sh` (Stage 1) / `/etc/profile.d/dsv41.sh` (Stage 2).
- **Verification**: `ssh autodl-cpu 'source /root/autodl-tmp/env_cache.sh && python3 --version'` returns `Python 3.12.3`.

---

### INC-02: `huggingface_hub 2.5.0` Removed `huggingface-cli` and `hf-transfer` Extra
- **Symptom**: `pip install "huggingface_hub[hf_transfer]"` prints `WARNING: huggingface-hub 2.5.0 does not provide the extra 'hf-transfer'`, and `huggingface-cli` does not exist (replaced by `hf`).
- **Root Cause**: `huggingface_hub >= 1.0/2.x` migrated fast transfers from `hf_transfer` to `hf_xet` and consolidated CLI subcommands under `hf`.
- **Secondary Risk**: `hf_xet` defaults to a 10 GiB chunk cache under `$HF_HOME/xet`. If `$HF_HOME` is not redirected to `/root/autodl-tmp`, it can quickly fill AutoDL's 30 GB `/` disk.
- **Resolution**:
  - Export `HF_HOME=/root/autodl-tmp/hf_home`, `HF_XET_CACHE=/root/autodl-tmp/hf_home/xet`, and `HF_HUB_DISABLE_XET=1`.
  - Use `HfApi().list_repo_tree(repo, revision=rev, recursive=True)` to obtain exact file sizes and LFS SHA256s (`model_info().siblings` in `huggingface_hub 2.5.0` may leave `size=None`).

---

### INC-03: `hf_xet` Returns `401 Unauthorized` over AutoDL `network_turbo`
- **Symptom**:
  ```text
  RuntimeError: Task error: File reconstruction error: CAS Client Error: Request error:
  HTTP status client error (401 Unauthorized), domain: https://cas-server.xethub.hf.co/v2/reconstructions/...
  ```
- **Root Cause**: Unauthenticated Xet read tokens issued by `huggingface.co` are bound to client IP / short session lifetimes and fail validation behind AutoDL's shared/load-balanced `network_turbo` proxy (`172.20.0.113:12798`).
- **Resolution**: Bypass `xethub.hf.co` entirely (`HF_HUB_DISABLE_XET=1`) and download standard LFS URLs `https://huggingface.co/deepseek-ai/DeepSeek-V4.1-Flash-1017/resolve/1bae0e1088993b9b82de08f59de5be5a34e42170/<file>` through `aria2c --all-proxy=$https_proxy`. These redirect cleanly to 1-hour AWS CloudFront signed URLs (`us.aws.cdn.hf.co/xet-bridge-us/...`).
- **Verification**: Full 83-file / 475.26 GiB download completed with zero errors and passed `00_verify_model.sh`.

---

### INC-04: Public-WAN 100 Mbps Bandwidth Wall on AutoDL CPU Nodes
- **Symptom**: Direct download from `modelscope.cn` (no proxy, verified 83/83 SHA256 identical to HF `1bae0e10`) plateaued at exactly `11 MiB/s` even with 4 concurrent files × 16 connections (64 TCP streams).
- **Root Cause**: AutoDL CPU/no-GPU instances enforce a ~100 Mbps ingress cap on direct public internet traffic, whereas `/etc/network_turbo` (`172.20.0.113:12798`) traverses AutoDL's internal high-bandwidth proxy tunnel.
- **Resolution**: Use `network_turbo` + HF LFS (`aria2c -j 1 -x 8 -s 8`), achieving `48–54 MiB/s` sustained (`4.5×` faster) while keeping `AutoFS` writes strictly sequential.

---

### INC-05: Upstream `sybil-ds41` Docker-Only & 128 GB Host Assumptions
Four incompatibilities between upstream [`deepseek-v4.1-flash-4x-rtx-pro-6000`](../../../deepseek-v4.1-flash-4x-rtx-pro-6000/) and AutoDL's no-Docker high-RAM container were resolved in our standalone [`patches/`](../../../patches/) directory:
1. **Coupled `sitecustomize.py` Guard**: Upstream only activates when `DSV41_SOURCE` is set. Our [`patches/adapter/sitecustomize.py`](../../../patches/adapter/sitecustomize.py) decouples `DSV41_SM120_PATCH=1` (always on) from `DSV41_USE_SYBIL_ENGRAM=1` (optional fallback).
2. **Hard `mlock` Abort in `row_store.cpp`**: Our [`patches/adapter/row_store.cpp`](../../../patches/adapter/row_store.cpp) degrades `mlock` failure to a warning when `DSV41_ALLOW_UNLOCKED_RAM=1`.
3. **Hardcoded `libcudart.so` Paths**: Our [`patches/adapter/engram_backend.py`](../../../patches/adapter/engram_backend.py) searches `CUDA_HOME`, `VIRTUAL_ENV`, `/opt/dsv41-venv`, `/root/miniconda3`, and `/usr/local/cuda*/lib64`.
4. **SM120 Sparse Prefill Buffer Overwrite**: See `INC-07`.

---

## 3. Stage 2 Incident Records (4 × RTX PRO 6000 Blackwell / `sm_120`)

### INC-06: `uv pip install` Ignores `/etc/pip.conf` and Hangs on AutoDL
- **Symptom**: After `unset http_proxy https_proxy ...`, `uv pip install sglang[all]` hangs for 10+ minutes with almost zero bytes downloaded to `uv_cache`.
- **Root Cause**: AutoDL configures `http://mirrors.aliyun.com/pypi/simple` in `/etc/pip.conf`, which `pip` reads, but **`uv` ignores `/etc/pip.conf`** and attempts direct unproxied connections to `https://pypi.org/simple`.
- **Resolution**: Always pass `--index-url https://mirrors.aliyun.com/pypi/simple` explicitly to `uv pip install` (with fallback to `source /etc/network_turbo` + `--index-url https://pypi.org/simple`).
- **Verification**: Resolved 248 packages in 22.5s and installed `sglang 0.5.23`, `torch 2.14.1+cu130`, `sglang-kernel 0.4.10`, `sgl-deep-gemm 0.2.3.post2`, `flashinfer 0.7.2` cleanly. Total venv size after cleaning `uv_cache`: **11 GiB** (fits cleanly at `/opt/dsv41-venv` on AutoDL's 30 GB `/` disk for saving custom images).

---

### INC-07: Blindly Overwriting `flash_mla_sm120.py` Breaks `sglang 0.5.23`
- **Symptom**: `sglang 0.5.23` ships a newer `flash_mla_sm120.py` (753 lines) containing two new symbols (`_flashinfer_dsv4_decode_capabilities`, `flashinfer_dsv4_decode_supports_num_heads`) that do NOT exist in `sybil-ds41/runtime/flash_mla_sm120.py` (730 lines), while still missing the `buffer_tag="extra"` prefill fix.
- **Root Cause**: Upstream `sybil-ds41` targeted an earlier SGLang snapshot.
- **Resolution**: Never copy `sybil-ds41/runtime/flash_mla_sm120.py` verbatim. Always apply our surgical, idempotent 3-hunk patcher [`patches/patch_flash_mla_sm120.py`](../../../patches/patch_flash_mla_sm120.py) on top of SGLang's original file.
- **Verification**: `flashinfer_dsv4_decode_supports_num_heads` preserved AND `buffer_tag="extra"` active.

---

### INC-08: `deep_gemm` Fails with `NVCC version must be at least 12.9` on AutoDL CUDA 12.8 Image
- **Symptom**:
  ```text
  RuntimeError: Assertion error (/deepgemm/third-party/deep_jit/include/deep_jit/backend/cuda/backend.hpp:72):
  major > 12 or (major == 12 and minor >= 9): NVCC version must be at least 12.9
  ```
- **Root Cause**: AutoDL's `PyTorch 2.8.0 / CUDA 12.8` base image ships `/usr/local/cuda/bin/nvcc` (`12.8.93`), while `sgl-deep-gemm` requires `nvcc >= 12.9` for Blackwell `sm_120`. However, `sglang 0.5.23` already installs `nvidia-cuda-nvcc==13.5.37` and `cuda-toolkit==13.0.3.0` inside `$VENV_DIR/lib/python3.12/site-packages/nvidia/cu13`.
- **Resolution**: Export `CUDA_HOME`, `CUDA_PATH`, `PATH`, and `LD_LIBRARY_PATH` pointing to `$VENV_DIR/lib/python3.12/site-packages/nvidia/cu13` BEFORE `/usr/local/cuda` (automated in `/etc/profile.d/dsv41.sh` and `02_start_server.sh`).
- **Verification**: `nvcc --version` reports `13.5.37` and `python -c "import deep_gemm; deep_gemm.set_pdl(True)"` passes cleanly.

---

### INC-09: AutoDL Conda Python 3.12 Missing `os.memfd_create` Breaks Native Shared Engram Host Table
- **Symptom**:
  ```text
  File ".../sglang/srt/layers/engram.py", line 737, in _open_shared_fd
    fd = os.memfd_create(name, 0)
  AttributeError: module 'os' has no attribute 'memfd_create'
  ```
- **Root Cause**: AutoDL's Miniconda Python 3.12 binary was built against an older glibc sysroot that omitted `os.memfd_create`, even though the host kernel (`Linux 5.15+`) natively supports `SYS_memfd_create` (syscall `319` on `x86_64`, `279` on `aarch64`).
- **Resolution**: Polyfill `os.memfd_create` via `ctypes.CDLL("libc.so.6", use_errno=True).syscall(319, ...)` inside [`patches/adapter/sitecustomize.py`](../../../patches/adapter/sitecustomize.py).
- **Verification**: `os.memfd_create("dsv41_smoke", 0)` returns a valid fd; SGLang allocates and pins the 194 GiB shared host-RAM Engram table (`cudaHostRegister`) across all 4 TP ranks cleanly.

---

### INC-10: Bash `set -o pipefail` + `echo "$HELP_TEXT" | grep -q` Drops CLI Flags via `SIGPIPE`
- **Symptom**: Under `set -euo pipefail`, `echo "${HELP_TEXT}" | grep -q -- "--tool-call-parser"` returns exit code `141` (`SIGPIPE`) when `grep -q` exits early on SGLang's large `--help` output, causing `02_start_server.sh` to silently omit `--tool-call-parser deepseekv41`, `--reasoning-parser deepseek-v41`, `--enable-response-store`, `--cuda-graph-max-bs-decode`, and `--disable-custom-all-reduce`.
- **Resolution**: Replace `echo "${HELP_TEXT}" | grep -q` with here-string `grep -q -- "$1" <<< "${HELP_TEXT}"` in `02_start_server.sh`.
- **Verification**: Launch command includes all optional flags cleanly.

---

### INC-11: Apparent "Hang" After `48/48` Shards Is Async 189 GiB Engram Copy over `AutoFS`
- **Symptom**: SGLang prints `Multi-thread loading shards: 100% Completed | 48/48` and `Finished streaming dequant fp8 wo_a`, then prints **nothing** for 15–35 minutes while all 4 GPUs sit at `75,731 MiB` and `0%` GPU util.
- **Root Cause**:
  1. `deepseek_v4.py` submits async `ThreadPoolExecutor` futures to copy the two 94 GiB Engram shards (`model-00047` + `model-00048` = 189 GiB) into the pinned shared `memfd` (`param.data[rows].copy_(loaded_weight[rows])`), then awaits `concurrent.futures.as_completed(futures)`.
  2. `safetensors` uses 4 KB `mmap` page faults over `AutoFS`. Four TP ranks concurrently page-faulting 4 separate regions of 94 GiB files over network storage thrashes `AutoFS` down to ~1–3 MB/s per rank (`majflt` in `/proc/<pid>/stat` climbs slowly, `wchan` shows `wait_on_page_bit_common`).
  3. By contrast, an 8-stream sequential 16 MiB `os.pread()` page-cache pre-warmer saturates `AutoFS` at **~92 MB/s** (and reads already-cached pages at **8.8 GB/s**), accelerating all 4 SGLang ranks simultaneously through the unified Linux page cache.
- **Resolution & Operational Rules**:
  - **NEVER kill SGLang** solely because logs pause after `Finished streaming dequant fp8 wo_a`! First check `majflt` growth in `/proc/<tp_pid>/stat` (if `majflt` is increasing, it is actively copying Engram weights).
  - Keep `STARTUP_TIMEOUT_SEC >= 5400` (90 min) for cold `AutoFS` starts, and ensure the NCCL hang watchdog regex matches `Load weight begin|Multi-thread loading shards`.
  - When cold-booting on a fresh host with `>= 440 GB` RAM, run a parallel sequential `pread` pre-warmer on `model-00047` & `model-00048` (can run concurrently with SGLang startup) to saturate `AutoFS` bandwidth (~92 MB/s -> ~30 min cold; subsequent restarts on the same machine load from RAM page cache in ~2–3 min!).
  - On 4-GPU cross-NUMA PCIe nodes (`nvidia-smi topo -m` showing `SYS` between GPU0-1 and GPU2-3), launch with `NCCL_P2P_DISABLE=1 NCCL_IB_DISABLE=1 --disable-custom-all-reduce` to avoid cross-NUMA P2P hangs.

---

### INC-12: `pkill -f` Self-Termination over SSH
- **Symptom**: `ssh autodl-gpu "pkill -f 'sglang.launch_server'"` exits with code `255` immediately without running subsequent commands.
- **Root Cause**: `pkill -f` matches its own `bash -c` command line!
- **Resolution**: Always bracket the first character, e.g. `pkill -f '[s]glang\.launch_server'`.

---

### INC-13: FlashInfer `fp4_quantization_120f` JIT Fails on Unpinned `nvcc 13.5` and Missing `cu13/lib64` / `libcudart.so`
- **Symptom** (two sequential Ninja failures right after `48/48` shards load during `postprocess_weights` -> `mxfp4_flashinfer_cutlass_moe.py:173` -> `block_scale_interleave`):
  1. `cuda_toolkit.h:41:8: error: #error "CUDA compiler and CUDA toolkit headers are incompatible, please check your include paths"`
  2. `/usr/bin/ld: cannot find -lcudart: No such file or directory` when linking with `-L.../nvidia/cu13/lib64 -L.../nvidia/cu13/lib64/stubs -lcudart -lcuda`.
- **Root Cause**:
  1. `torch==2.14.1+cu130` and AutoDL's host driver (`580.95.05`) are **CUDA 13.0** (`nvidia-cuda-runtime==13.0.96`, `CUDART_VERSION=13000`), while an unpinned `nvidia-cuda-nvcc` pulls **13.5.37** (`nvidia-cuda-crt`/`nvvm`/`nvjitlink` `13.5.37`). FlashInfer's CCCL header rejects the 13.5 vs 13.0 mismatch.
  2. Python's `nvidia/cu13` wheel places `.so` files in `nvidia/cu13/lib/` (not `lib64/`) and ships only SONAME-versioned files (`libcudart.so.13`), omitting unversioned `libcudart.so` and `lib64/stubs/libcuda.so` expected by Ninja/FlashInfer.
- **Resolution** (baked into `01_setup_venv.sh`):
  1. Pin `'nvidia-cuda-nvcc==13.0.*' 'nvidia-cuda-crt==13.0.*' 'nvidia-nvvm==13.0.*' 'nvidia-nvjitlink==13.0.*'` (resolves to `13.0.88`, matching `CUDART_VERSION=13000`, `deep_gemm >= 12.9`, and host driver `580.95.05`).
  2. Symlink `nvidia/cu13/lib64 -> lib`, create unversioned `*.so -> *.so.*` symlinks inside `nvidia/cu13/lib/`, and link `nvidia/cu13/lib/stubs/libcuda.so -> /usr/lib/x86_64-linux-gnu/libcuda.so.1`.
- **Verification**: Standalone `block_scale_interleave(torch.randint(0, 255, (128, 32), dtype=torch.uint8, device="cuda:0"))` JIT-compiles `fp4_quantization_120f.so` and returns `torch.Size([4096]) torch.uint8 cuda:0` cleanly.

---

### INC-14: Container cgroup `memory.max` (440 GiB) vs Host `/proc/meminfo` (1.0 TiB) Triggers Severe Direct-Reclaim Thrashing
- **Symptom**: `free -h` and `/proc/meminfo` report `1.0 TiB` RAM with `766 GiB` available, yet after pre-warming 189 GiB (`model-00047/00048`) and launching SGLang (194 GiB pinned `Shmem`), shard loading collapses from ~12 s/shard to **> 10 min/shard** (`1/48` stuck for 11 minutes, `AutoFS` 1 MB read latency 500–1900 ms).
- **Root Cause**:
  1. Inside Linux containers (AutoDL, Kubernetes, Docker, Slurm), `free -h` and `/proc/meminfo` report the **host's** total RAM (`1.0 TiB`), NOT the container's real cgroup memory quota!
  2. Reading `/sys/fs/cgroup/memory.max` revealed the container's actual quota is **`440.0 GiB`** (`472,446,402,560` bytes), and `memory.current` was pegged at **`438.0 / 440.0 GiB`** (`workingset_refault_file = 21M`, `pgscan = 118M`, `pgsteal = 87M`).
  3. Because `194 GiB` (`Shmem` Engram) + `~189 GiB` (pre-warmed `47/48` `active_file`) + `~40 GiB` (Python RSS) consumed `~423 GiB` of the `440 GiB` cgroup budget, every 4 KB `mmap` fault on shards `00001..00046` forced synchronous kernel cgroup direct-reclaim thrashing.
- **Resolution (Mandatory Preflight in ANY Environment)**:
  1. **Always check container cgroup memory limits upfront** (`/sys/fs/cgroup/memory.max` + `memory.current` on cgroup v2, or `/sys/fs/cgroup/memory/memory.limit_in_bytes` on cgroup v1) alongside `/proc/meminfo` — baked into both `01_setup_venv.sh` and `02_start_server.sh`.
  2. Before launching SGLang, if stale shard Page Cache pushes `memory.current > 40%` of the real cgroup limit, release stale caches via `os.posix_fadvise(fd, 0, 0, os.POSIX_FADV_DONTNEED)`.
  3. Never blindly pre-warm `47/48` (`189 GiB`) *before* shards `01..46` finish on a 440 GiB container. Use the **cgroup-aware sliding-window pre-warmer** in `02_start_server.sh` that keeps `memory.current < limit - 75 GiB`, drops completed shards via `POSIX_FADV_DONTNEED`, and warms `47/48` only after `01..46` are evicted.
- **Verification**: Calling `POSIX_FADV_DONTNEED` on shards `15..48` dropped `cgroup memory.current` from `389 GiB` -> `210 GiB`; shard loading immediately jumped from 1 shard / 11 min to **3–4 seconds per shard** (`3/48 -> 8/48` in 18s), and sliding-window pre-warming sustained `92–172 MiB/s` while keeping cgroup usage steady at ~`220–360 / 440 GiB`.

---

### INC-15: DSpark Draft Loader Re-Scans All 48 Shards (22+ Min on AutoFS) Despite Only Using `mtp.*` in 3 Shards
- **Symptom**: After the main 40-layer model finishes (`Load weight end`), SGLang initializes `DeepseekV4ForCausalLMDSpark` and runs a second `Multi-thread loading shards: 0/48` pass. On `AutoFS`, `safetensors.safe_open().get_tensor(k)` touches the first 4 KB page of all `~2,326` tensors per shard sequentially, stalling each cold shard for up to ~11 minutes even though `DeepseekV4ForCausalLMDSpark._remap_dspark_weight_name()` immediately discards every non-`mtp.*` tensor (`if not name.startswith("mtp."): return None`).
- **Root Cause**: Without `--speculative-draft-model-path`, SGLang passes the entire 48-shard main checkpoint directory (`475.26 GiB`) to the draft model's `buffered_multi_thread_safetensors_weights_iterator`. In reality, all `mtp.*` weights live exclusively inside **3 small shards** (`model-00044`, `model-00045`, `model-00046`, total `~7.4 GiB`).
- **Resolution** (automated in `02_start_server.sh`):
  - Before launching SGLang, `prepare_dspark_draft_dir()` builds a lightweight symlink directory `/root/autodl-tmp/dspark-draft` containing symlinks to metadata files (`config.json`, `tokenizer*`, `*.py`) + ONLY the `mtp.*` shards (`00044/45/46`) + a filtered `model.safetensors.index.json`, and passes `--speculative-draft-model-path /root/autodl-tmp/dspark-draft`.
- **Verification**: Cuts DSpark draft loading from 48 shards (~22 min on AutoFS) down to **3 shards (`7.4 GiB`, seconds)**.

---

### INC-16: SGLang `0.5.23` `v41_indexer.make_candidate_indexer` Crashes on SM120 (`DEEPGEMM_PAGED_SPARSE_MQA_LOGITS = False`)
- **Symptom**: Immediately after both main and DSpark weights finish loading, during `init_all_attention_backends` -> `create_deepseek_v4_attn_backend` -> `v41_indexer.make_candidate_indexer`:
  ```text
  RuntimeError: the candidate indexer needs DeepGEMM's paged sparse MQA logits
  (sgl-deep-gemm >= 0.2.0 with SGLANG_ENABLE_JIT_DEEPGEMM on)
  ```
- **Root Cause**:
  1. `sgl-deep-gemm==0.2.3.post2` ships SM120 dense FP4 MQA kernels (`sm120_fp4_mqa_logits.cuh`, `sm120_fp4_paged_mqa_logits.cuh`), but `sm100_sparse_mqa_logits.cuh` (`fp8_fp4_paged_sparse_mqa_logits`) is **SM100/B200-only**. Therefore `deep_gemm_wrapper/configurer.py` sets `DEEPGEMM_BLACKWELL = get_platform().is_sm100` -> `DEEPGEMM_PAGED_SPARSE_MQA_LOGITS = False` on `sm_120`.
  2. However, `v41_indexer/__init__.py` gates `DenseBlocksBackend` on `if not is_sm100_or_newer()` (which returns `True` on `sm_120` because capability `12 >= 10`), falling straight into the `if not DEEPGEMM_PAGED_SPARSE_MQA_LOGITS: raise RuntimeError(...)` check instead of returning `(dense_blocks, dense_blocks)`.
- **Resolution**: Patch `sglang.srt.layers.attention.dsv4.v41_indexer.make_candidate_indexer` inside [`patches/adapter/sitecustomize.py`](../../../patches/adapter/sitecustomize.py) (under `DSV41_SM120_PATCH=1`) so that when `get_platform().is_sm120 and not DEEPGEMM_PAGED_SPARSE_MQA_LOGITS`, it returns `(dense_blocks, dense_blocks)` (keeping native SM120 DeepGEMM prefill `sm120_fp4_mqa_logits.cuh` enabled via `use_deep_gemm_prefill=True`).
- **Verification**: Standalone smoke check confirms `make_candidate_indexer` returns `(DenseBlocksBackend, DenseBlocksBackend)` with `use_dg_prefill=True` on RTX PRO 6000 (`sm_120`).
