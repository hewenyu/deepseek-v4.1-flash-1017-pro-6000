# Troubleshooting & Empirical Benchmark Ledger

This document records verified issues, empirical throughput measurements, and root-cause fixes encountered when deploying `deepseek-ai/DeepSeek-V4.1-Flash-1017` (`rev 1bae0e1088993b9b82de08f59de5be5a34e42170`) on AutoDL.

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
| **HF LFS `resolve/<rev>` + `aria2c` (`-j 1 -x 8 -s 8`, `--file-allocation=none`)** | **`network_turbo` (`--all-proxy`)** | **`48–54 MiB/s` sustained (peaks `83 MiB/s`)** | **Zero 401s, zero disconnects, sequential single-file write on `AutoFS`, ETA ~2–2.5h** | **Selected Default** |

---

## 2. Incident Records

### INC-01: `python3: command not found` over Non-Login SSH
- **Symptom**: Running remote one-liners via `ssh autodl-cpu "python3 ..."` fails with `python3: command not found`.
- **Root Cause**: AutoDL installs Python 3.12 via Miniconda at `/root/miniconda3/bin`, which is only added to `PATH` inside interactive `/root/.bashrc`.
- **Resolution**: Prepend `/root/miniconda3/bin:/opt/conda/bin` to `PATH` at the top of every script and persist `/root/autodl-tmp/env_cache.sh`.
- **Verification**: `ssh autodl-cpu 'source /root/autodl-tmp/env_cache.sh && python3 --version'` returns `Python 3.12.3`.

---

### INC-02: `huggingface_hub 2.5.0` Removed `huggingface-cli` and `hf-transfer` Extra
- **Symptom**: `pip install "huggingface_hub[hf_transfer]"` prints `WARNING: huggingface-hub 2.5.0 does not provide the extra 'hf-transfer'`, and `/root/autodl-tmp/dl-venv/bin/huggingface-cli` does not exist (replaced by `hf`).
- **Root Cause**: `huggingface_hub >= 1.0/2.x` migrated fast transfers from `hf_transfer` to `hf_xet`, and consolidated CLI subcommands under `hf`.
- **Secondary Risk**: `hf_xet` defaults to a 10 GiB chunk cache under `$HF_HOME/xet`. If `$HF_HOME` is not redirected to `/root/autodl-tmp`, it can quickly fill AutoDL's 30 GB `/` disk.
- **Resolution**:
  - Export `HF_HOME=/root/autodl-tmp/hf_home`, `HF_XET_CACHE=/root/autodl-tmp/hf_home/xet`, and `HF_HUB_DISABLE_XET=1`.
  - Use `HfApi().list_repo_tree(repo, revision=rev, recursive=True)` to obtain exact file sizes and LFS SHA256s (note: `model_info().siblings` in `huggingface_hub 2.5.0` may leave `size=None` unless `list_repo_tree` is used).

---

### INC-03: `hf_xet` Returns `401 Unauthorized` over AutoDL `network_turbo`
- **Symptom**:
  ```text
  RuntimeError: Task error: File reconstruction error: CAS Client Error: Request error:
  HTTP status client error (401 Unauthorized), domain: https://cas-server.xethub.hf.co/v2/reconstructions/...
  ```
- **Root Cause**: Unauthenticated Xet read tokens issued by `huggingface.co` are tightly bound to client IP / short session lifetimes and fail validation behind AutoDL's shared/load-balanced `network_turbo` proxy (`172.20.0.113:12798`).
- **Resolution**: Bypass `xethub.hf.co` entirely (`HF_HUB_DISABLE_XET=1`) and download standard LFS URLs `https://huggingface.co/deepseek-ai/DeepSeek-V4.1-Flash-1017/resolve/1bae0e1088993b9b82de08f59de5be5a34e42170/<file>` through `aria2c --all-proxy=$https_proxy`. These redirect cleanly to 1-hour AWS CloudFront signed URLs (`us.aws.cdn.hf.co/xet-bridge-us/...`).
- **Handling Signed URL Expiry**: If a large Engram shard (~95 GiB) ever exceeds the 1-hour redirect TTL, `00_download_model.sh`'s outer retry loop re-invokes `aria2c --continue=true`, fetching a fresh signed URL and resuming from the exact byte offset.

---

### INC-04: Public-WAN 100 Mbps Bandwidth Wall on AutoDL CPU Nodes
- **Symptom**: Direct download from `modelscope.cn` (no proxy, verified 83/83 SHA256 identical to HF `1bae0e10`) plateaued at exactly `11 MiB/s` even with 4 concurrent files × 16 connections (64 TCP streams).
- **Root Cause**: AutoDL CPU/no-GPU instances enforce a ~100 Mbps ingress cap on direct public internet traffic, whereas `/etc/network_turbo` (`172.20.0.113:12798`) traverses AutoDL's internal high-bandwidth proxy tunnel.
- **Resolution**: Use `network_turbo` + HF LFS (`aria2c -j 1 -x 8 -s 8`), achieving `48–54 MiB/s` sustained (`4.5×` faster) while keeping `AutoFS` writes strictly sequential.

---

### INC-05: `sybil-ds41` Docker-Only & 128 GB Host Assumptions (Stage 2 Pre-Mitigated)
Four incompatibilities between upstream [`deepseek-v4.1-flash-4x-rtx-pro-6000`](../deepseek-v4.1-flash-4x-rtx-pro-6000/) and AutoDL's no-Docker 440 GB RAM container were identified during code review and fixed in [`01_setup_venv.sh`](../autodl-scripts/01_setup_venv.sh) and [`02_start_server.sh`](../autodl-scripts/02_start_server.sh):

1. **Coupled `sitecustomize.py` Guard**: Upstream `adapter/sitecustomize.py` only registers its `MetaPathFinder` when `DSV41_SOURCE` is set. Using native SGLang CPU Engram without `DSV41_SOURCE` would silently disable the `sm_120` `PagedIndexerMetadata` patch (`force_deep_gemm_metadata = True` for `compress_ratio in (1, 2)`).
   - *Fix*: Decoupled into `DSV41_SM120_PATCH=1` (always on) vs `DSV41_USE_SYBIL_ENGRAM=1` (optional fallback).
2. **Hard `mlock` Abort in `row_store.cpp`**: Upstream `row_store.cpp` calls `std::abort()` when `mlock()` fails in `OFFLOAD_MODE=ram`. AutoDL containers often cap `ulimit -l` below 189 GiB.
   - *Fix*: Patched copy in `/root/autodl-tmp/dsv41-adapter/row_store.cpp` degrades `mlock` failure to a stderr warning when `DSV41_ALLOW_UNLOCKED_RAM=1`.
3. **Hardcoded `libcudart.so` Paths in `engram_backend.py`**: Upstream only globs `/usr/local/cuda*/targets/...` and `/usr/local/lib/python*`, missing virtual environments at `/root/autodl-tmp/venv`.
   - *Fix*: Added `$VIRTUAL_ENV/lib/python*/site-packages/nvidia/cuda_runtime/lib/libcudart.so*`, `/root/miniconda3/...`, and `/usr/local/cuda*/lib64/libcudart.so*`.
4. **SM120 Sparse Prefill Buffer Overwrite**: Upstream SGLang `flash_mla_sm120.py` can overwrite SWA scratch buffers when splitting V4.1 ratio-1/2 extra sources into 64-token pages.
   - *Fix*: `01_setup_venv.sh` backs up the installed `flash_mla_sm120.py` to `.orig` and applies `sybil-ds41/runtime/flash_mla_sm120.py` if `buffer_tag="extra"` is absent.
