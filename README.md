# DeepSeek-V4.1-Flash-1017 AutoDL Deployment

在 **AutoDL 无 Docker 容器环境** 下分两阶段部署官方原生满血版 `deepseek-ai/DeepSeek-V4.1-Flash-1017`（MXFP4 MoE + MXFP8 稠密 + 原生 FP8 Engram，475.26 GiB）到 **4 × NVIDIA RTX PRO 6000 Blackwell (`sm_120`, 440 GB RAM)** 的脚本与标准化文档仓库。

| 项目 | 配置 |
|---|---|
| **模型与版本** | `deepseek-ai/DeepSeek-V4.1-Flash-1017` @ `1bae0e1088993b9b82de08f59de5be5a34e42170`（83 文件 / 48 分片 / 475.26 GiB） |
| **目标硬件** | 4 × RTX PRO 6000 Blackwell（384 GB VRAM，`sm_120`，PCIe Gen 5）+ 88 vCPU / 440 GB RAM |
| **上游参考** | [`deepseek-v4.1-flash-4x-rtx-pro-6000/`](deepseek-v4.1-flash-4x-rtx-pro-6000/)（Git Submodule） |

---

## 文档导航

全部架构说明、操作手册与踩坑台账均归档于 **[`docs/`](docs/README.md)** 目录：

- **[`docs/README.md`](docs/README.md)** — 文档总索引与阅读顺序
- **[`docs/ARCHITECTURE.md`](docs/ARCHITECTURE.md)** — 硬件基线、三盘隔离架构、440 GB RAM Engram 与 `sm_120` 补丁设计
- **[`docs/STAGE1-DOWNLOAD.md`](docs/STAGE1-DOWNLOAD.md)** — 阶段一 SOP（CPU 无卡机下载、监控与验收门禁）
- **[`docs/STAGE2-DEPLOY.md`](docs/STAGE2-DEPLOY.md)** — 阶段二 SOP（4 卡环境还原、SGLang 起服与 API/视觉/测速验收）
- **[`docs/TROUBLESHOOTING.md`](docs/TROUBLESHOOTING.md)** — AutoDL 实测下载对比与标准化故障台账（`INC-01` ~ `INC-05`）

> **AI 编程助手入口**：Codex / Antigravity 请直接阅读 [`AGENTS.md`](AGENTS.md)；Claude Code 请阅读 [`CLAUDE.md`](CLAUDE.md)。

---

## 脚本目录（[`autodl-scripts/`](autodl-scripts/)）

- [`00_download_model.sh`](autodl-scripts/00_download_model.sh) — 阶段一断点续传下载（HF 标准 LFS + `network_turbo` + `aria2c -j 1 -x 8 -s 8`）
- [`00_verify_model.sh`](autodl-scripts/00_verify_model.sh) — 阶段一完整性与磁盘验收（支持 `VERIFY_HASH=1` 全量 SHA256）
- [`01_setup_venv.sh`](autodl-scripts/01_setup_venv.sh) — 阶段二体检、`/root/autodl-tmp/venv` 构建与无 Docker 版 `sm_120` 补丁还原
- [`02_start_server.sh`](autodl-scripts/02_start_server.sh) — 阶段二 TP4/EP4 起服（主机 RAM Engram + `mlock` 降级 + NCCL 容错）
- [`03_verify_api.sh`](autodl-scripts/03_verify_api.sh) — 阶段二 `/v1/models`、文本、视觉多模态、单并发 tok/s 与硬件体检
