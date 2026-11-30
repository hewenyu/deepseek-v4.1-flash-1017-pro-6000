# DeepSeek-V4.1-Flash-1017 AutoDL Deployment

在 **AutoDL 无 Docker 容器环境** 下分两阶段部署官方原生满血版 `deepseek-ai/DeepSeek-V4.1-Flash-1017`（MXFP4 MoE + MXFP8 稠密 + 原生 FP8 Engram，475.26 GiB）到 **4 × NVIDIA RTX PRO 6000 Blackwell (`sm_120`, >= 440 GB RAM)** 的**100% 自包含**脚本、补丁与标准化文档仓库（支持直接固化至系统盘做成 AutoDL 自定义镜像，以及 AutoDL 自定义服务暴露三协议 API）。

| 项目 | 配置 |
|---|---|
| **模型与版本** | `deepseek-ai/DeepSeek-V4.1-Flash-1017` @ `1bae0e1088993b9b82de08f59de5be5a34e42170`（83 文件 / 48 分片 / 475.26 GiB） |
| **目标硬件** | 4 × RTX PRO 6000 Blackwell（384 GB VRAM，`sm_120`，PCIe Gen 5）+ >= 88 vCPU / >= 440 GB RAM（实测 208 vCPU / 1 TiB RAM） |
| **运行环境** | SGLang `0.5.23` + PyTorch `2.14.1+cu130` + `nvcc 13.0.88`（固化在 `/opt/dsv41-venv`，系统盘占比 ~35%，可直接保存 AutoDL 镜像） |
| **API 协议** | 同端口 `6008` 原生支持 OpenAI Chat (`/v1/chat/completions`)、OpenAI Responses (`/v1/responses`)、Anthropic Messages (`/v1/messages`) + `API_KEY` 鉴权 |
| **上游参考** | [`deepseek-v4.1-flash-4x-rtx-pro-6000/`](deepseek-v4.1-flash-4x-rtx-pro-6000/)（仅作参考 Git Submodule，运行时零依赖） |

---

## 文档导航

全部架构说明、操作手册与实测踩坑台账均归档于 **[`docs/`](docs/README.md)** 目录：

- **[`docs/README.md`](docs/README.md)** — 文档总索引与阅读顺序
- **[`docs/ARCHITECTURE.md`](docs/ARCHITECTURE.md)** — 硬件基线、三盘隔离与自定义镜像布局、Host-RAM Engram 与 `sm_120` 补丁设计
- **[`docs/STAGE1-DOWNLOAD.md`](docs/STAGE1-DOWNLOAD.md)** — 阶段一 SOP（CPU 无卡机下载、监控与验收门禁）
- **[`docs/STAGE2-DEPLOY.md`](docs/STAGE2-DEPLOY.md)** — 阶段二 SOP（4 卡 `/opt/dsv41-venv` 构建、保存镜像、SGLang 6008 起服与三协议/视觉/测速验收）
- **[`docs/TROUBLESHOOTING.md`](docs/TROUBLESHOOTING.md)** — AutoDL 实测基准与标准化故障台账（`INC-01` ~ `INC-14`）

> **AI 编程助手入口**：Codex / Antigravity 请直接阅读 [`AGENTS.md`](AGENTS.md)；Claude Code 请阅读 [`CLAUDE.md`](CLAUDE.md)。

---

## 核心代码与脚本目录

### 运行时补丁（[`patches/`](patches/)）
- [`patches/patch_flash_mla_sm120.py`](patches/patch_flash_mla_sm120.py) — 适配 SGLang `0.5.23+` 的精准三处 `flash_mla_sm120.py` SM120 补丁
- [`patches/adapter/sitecustomize.py`](patches/adapter/sitecustomize.py) — 启动注入：Conda Python 3.12 `os.memfd_create` syscall 319 polyfill + 解耦版 `DSV41_SM120_PATCH=1`
- [`patches/adapter/row_store.cpp`](patches/adapter/row_store.cpp) — 支持 `DSV41_ALLOW_UNLOCKED_RAM=1` `mlock` 柔性降级的 C++ Engram 行存储
- [`patches/adapter/engram_backend.py`](patches/adapter/engram_backend.py) — 自动查找 venv `libcudart.so` 的 Engram 后端封装

### 部署脚本（[`autodl-scripts/`](autodl-scripts/)）
- [`00_download_model.sh`](autodl-scripts/00_download_model.sh) — 阶段一断点续传下载（HF 标准 LFS + `network_turbo` + `aria2c -j 1 -x 8 -s 8`）
- [`00_verify_model.sh`](autodl-scripts/00_verify_model.sh) — 阶段一完整性与磁盘验收（支持 `VERIFY_HASH=1` 全量 SHA256）
- [`01_setup_venv.sh`](autodl-scripts/01_setup_venv.sh) — 阶段二体检、`/opt/dsv41-venv` 构建、`cu13` 环境固化与无 Docker 版 `sm_120` 补丁安装
- [`02_start_server.sh`](autodl-scripts/02_start_server.sh) — 阶段二 TP4/EP4 起服（端口 `6008`、三协议 + `API_KEY`、主机 RAM Engram + 跨 NUMA PCIe NCCL 配置）
- [`03_verify_api.sh`](autodl-scripts/03_verify_api.sh) — 阶段二鉴权 `401`、`/v1/models`、三协议文本、视觉多模态、单并发 tok/s 与硬件体检
- [`04_start_cf_tunnel.sh`](autodl-scripts/04_start_cf_tunnel.sh) — 可选 Cloudflare Tunnel 暴露脚本（使用 AutoDL 自定义服务时无需运行）
