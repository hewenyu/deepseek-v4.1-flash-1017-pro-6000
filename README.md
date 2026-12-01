# DeepSeek-V4.1-Flash-1017 on 4× RTX PRO 6000 Blackwell

Production-ready, multi-platform deployment toolkit, standalone `sm_120` runtime patches, and verification suite for serving native **`deepseek-ai/DeepSeek-V4.1-Flash-1017`** (`475.26 GiB`: MXFP4 MoE + MXFP8 dense + FP8 Engram) on **4 × NVIDIA RTX PRO 6000 Blackwell (96 GB × 4 = 384 GB VRAM, `sm_120`)** with **SGLang `0.5.23+`**.

> **Multi-Platform Architecture**: Core SM120/Engram patches ([`patches/`](patches/)) and verification/benchmark tooling ([`scripts/`](scripts/)) live at the repository root and are shared across all GPU clouds. Platform-specific setups are isolated under [`platforms/`](platforms/README.md) (AutoDL has been archived under [`platforms/autodl/`](platforms/autodl/README.md)).

---

## Highlights

- **100% Standalone SM120 Patches**: Idempotent 3-hunk `flash_mla_sm120.py` patcher, `v41_indexer` `DenseBlocksBackend` fallback for `sm_120` (`INC-16`), `os.memfd_create` syscall-319 polyfill, and graceful `mlock` degradation—zero runtime dependency on the upstream reference submodule.
- **Host-RAM Engram Offload**: Offloads ~189 GiB FP8 Engram tables to shared host RAM (`SGLANG_ENABLE_DSV41_ENGRAM_HOST_TABLE=1`), with container cgroup `memory.max` awareness (`INC-14`) so 4×96 GB VRAM holds active weights and long KV cache comfortably.
- **Fast DSpark Speculative Decoding**: Builds a lightweight 3-shard (`00044/45/46`, `7.4 GiB`) symlink directory for `--speculative-draft-model-path` so DSpark block-5 loads in seconds instead of re-scanning all 48 shards (`INC-15`).
- **3-Protocol Unified API**: Exposes OpenAI Chat Completions (`/v1/chat/completions`), OpenAI Responses (`/v1/responses`), and Anthropic Messages (`/v1/messages`, Claude Code compatible) on a single port with API-key authentication and native vision support.
- **End-to-End Acceptance & Benchmark Suite**: Platform-agnostic scripts for SHA256 shard verification, 3-protocol + vision + `401` auth checks, and multi-concurrency (`C=1, 2, 4, 8`) throughput benchmarking.

---

## Model & Hardware Baseline

| Component | Specification |
|---|---|
| **Model** | [`deepseek-ai/DeepSeek-V4.1-Flash-1017`](https://huggingface.co/deepseek-ai/DeepSeek-V4.1-Flash-1017) |
| **Pinned Revision** | `1bae0e1088993b9b82de08f59de5be5a34e42170` (83 files / 48 `.safetensors` shards / **475.26 GiB**) |
| **Target GPUs** | `4 × NVIDIA RTX PRO 6000 Blackwell` (96 GB GDDR7 × 4 = 384 GB VRAM, compute capability **`sm_120`**, PCIe Gen 5) |
| **Host RAM** | `>= 384–440 GiB` **actual container cgroup quota** (for ~189 GiB shared Host-RAM Engram + shard loading headroom) |
| **Storage** | `>= 550–600 GB` available disk (local NVMe strongly recommended for fast cold load) |
| **Inference Stack** | SGLang `0.5.23+` · PyTorch `2.14.1+cu130` · `nvcc 13.0.88` (pinned `13.0.*`) · `sgl-deep-gemm 0.2.3.post2` · `flashinfer 0.7.2` |

---

## Supported Platforms

| Platform | Path | Status | Deployment Model |
|---|---|---|---|
| **Lium.io** | [`platforms/lium/`](platforms/lium/README.md) | **Verified** | One-command `lium` CLI + pre-built single-layer GHCR image + `hf_xet` ([7-Dim Benchmark Report](platforms/lium/BENCHMARK.md)) |
| **Docker (RunPod / Generic)** | [`platforms/docker/`](platforms/docker/README.md) | **Active** | Pre-built single-layer GHCR image (`ghcr.io/hewenyu/deepseek-v4.1-flash-1017-pro-6000:latest`) on official `lmsysorg/sglang:v0.5.23-cu130` + SSH Pod & 3-protocol launcher |
| **AutoDL** | [`platforms/autodl/`](platforms/autodl/README.md) | **Archived** (Verified) | No-Docker 2-stage deployment (`/opt/dsv41-venv` custom image + AutoFS shared disk + port `6008`) |

See [`platforms/README.md`](platforms/README.md) for the platform matrix and directory conventions when adding provider-specific automation.

---

## Measured Performance Highlights (Lium.io · 4× RTX PRO 6000 Blackwell)

Full **13-dimension** evaluation & cost analysis: **[`platforms/lium/BENCHMARK.md`](platforms/lium/BENCHMARK.md)**

| Metric | Verified Result |
|---|---|
| **Single-Stream Decode (`C=1`)** | **`109.4 tok/s`** (prose, `0.11s` TTFT) · **`206–245 tok/s`** (math/code/4K output, DSpark `accept_len` up to `5.22`) |
| **Aggregate Throughput (`C=8` / `C=16`)** | **`494–562 tok/s`** short-prompt batch · **`482.5 tok/s`** under `C=8` concurrent `40.9K` shared-prefix agents |
| **Near-Limit Long Context (`368K`)** | **`3/3` (100%) 5%/50%/95% multi-needle recall at `368,040` tokens** · `11.4K tok/s` prefill & `178.4 tok/s` decode |
| **RadixAttention Cache Hit Rate** | **`98.7%–99.6%`** hit rate across OpenAI/Anthropic/multi-turn/C=8 (`2.74M` KV pool) · **`33.5×` TTFT speedup** |
| **Tool Loops, SSE & Multimodal (EN+ZH)** | **`4/4`** 2-turn tool loops & SSE streaming · **`5/5`** English + Chinese Vision OCR/charts in `0.16–0.25 s` |
| **Unit Economics (`$6.80/h` Spot)** | **`$3.36–$3.88 / 1M output tokens`** at `C=8` batch · **`$8.59 / 1M`** single-stream code/math |

---

## Repository Structure

```text
.
├── README.md                              # Project overview (this file)
├── AGENTS.md                              # Canonical operating contract for AI coding agents
├── CLAUDE.md                              # Claude Code entrypoint (points to AGENTS.md)
├── LICENSE / NOTICE                       # MIT License & upstream attribution notice
├── .github/workflows/docker-publish.yml   # GitHub Actions CI: builds & pushes GHCR image
├── patches/                               # [Shared] SM120 / SGLang 0.5.23+ / Engram runtime patches
│   ├── patch_flash_mla_sm120.py           #   Surgical 3-hunk SM120 sparse MLA prefill patcher
│   └── adapter/
│       ├── sitecustomize.py               #   os.memfd_create polyfill + SM120 PagedIndexer & v41_indexer patches
│       ├── row_store.cpp                  #   C++ Engram row store with graceful mlock fallback
│       └── engram_backend.py              #   Python ctypes bridge with venv libcudart.so discovery
├── scripts/                               # [Shared] Platform-agnostic verification & utility scripts
│   ├── verify_model.sh                    #   Shard count, size, and optional full SHA256 check
│   ├── verify_api.sh                      #   Auth (401), 3-protocol API, native vision & tok/s gate
│   ├── benchmark.sh                       #   Multi-concurrency streaming benchmark (C=1, 2, 4, 8)
│   └── start_cf_tunnel.sh                 #   Optional Cloudflare Tunnel HTTPS exposure helper
├── platforms/                             # [Per-Platform] Isolated deployment solutions
│   ├── README.md                          #   Platform matrix & extension guide
│   ├── lium/                              #   [Verified] Lium.io SOP & 7-dimension benchmark report
│   │   ├── README.md
│   │   └── BENCHMARK.md
│   ├── docker/                            #   [Active] Official SGLang cu130 overlay Dockerfile + launcher (GHCR)
│   │   ├── Dockerfile
│   │   ├── README.md
│   │   └── scripts/                       #   entrypoint.sh, download_model.sh (hf_xet/aria2), start_server.sh
│   └── autodl/                            #   [Archived] AutoDL no-Docker scripts, SOPs & INC-01~16 ledger
│       ├── README.md
│       ├── scripts/
│       └── docs/
└── deepseek-v4.1-flash-4x-rtx-pro-6000/   # Upstream reference git submodule (unused at runtime)
```

---

## Quick Verification Commands (Platform-Agnostic)

Once your model is downloaded and SGLang is serving on any platform:

```bash
# 1. Verify downloaded weights (set VERIFY_HASH=1 for full SHA256/Git-blob verification)
MODEL_DIR=/path/to/DeepSeek-V4.1-Flash-1017 VERIFY_HASH=0 bash scripts/verify_model.sh

# 2. Run 3-protocol API, vision, auth (401), and single-stream speed acceptance gate
BASE_URL=http://127.0.0.1:8000 API_KEY="your-api-key" bash scripts/verify_api.sh

# 3. Run multi-concurrency benchmark (C=1, 2, 4, 8)
BASE_URL=http://127.0.0.1:8000 API_KEY="your-api-key" CONCURRENCIES="1 2 4 8" bash scripts/benchmark.sh

# 4. (Optional) Expose a local server over HTTPS via Cloudflare Tunnel
LOCAL_URL=http://127.0.0.1:8000 bash scripts/start_cf_tunnel.sh
```

---

## Troubleshooting & Empirical Lessons

All 16 verified production incidents (`INC-01` through `INC-16`, including CUDA `13.0.*` `nvcc` pinning, FlashInfer `cu13/lib64` symlinks, container cgroup `memory.max` vs `/proc/meminfo`, 3-shard DSpark draft loading, and `sm_120` `v41_indexer` `DenseBlocksBackend` fallback) are documented in [`platforms/autodl/docs/TROUBLESHOOTING.md`](platforms/autodl/docs/TROUBLESHOOTING.md) and summarized in [`AGENTS.md`](AGENTS.md).

---

## AI Coding Agents

AI agents working in this repository (Codex, Claude Code, Antigravity, etc.) should read [`AGENTS.md`](AGENTS.md) first (see also [`CLAUDE.md`](CLAUDE.md)).

---

## Acknowledgements

- Model weights: [`deepseek-ai/DeepSeek-V4.1-Flash-1017`](https://huggingface.co/deepseek-ai/DeepSeek-V4.1-Flash-1017)
- Inference engine: [SGLang](https://github.com/sgl-project/sglang)
- Upstream SM120 / RTX PRO 6000 reference: [`sybil-solutions/deepseek-v4.1-flash-4x-rtx-pro-6000`](https://github.com/sybil-solutions/deepseek-v4.1-flash-4x-rtx-pro-6000) (included as a read-only reference submodule)
