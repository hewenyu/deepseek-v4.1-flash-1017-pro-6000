# AutoDL Platform Deployment (Archived)

> **Status: Archived** — 本目录归档了 `deepseek-ai/DeepSeek-V4.1-Flash-1017` 在 **AutoDL 无 Docker 容器环境** 下经完整实测验证的两阶段部署方案（含全部脚本、SOP 文档与 `INC-01`–`INC-16` 排障台账）。
>
> 后续新增的海外 / Docker 原生平台（如 Lium.io、RunPod 等）将作为独立目录维护在 [`platforms/`](../README.md) 下，共享仓库根目录的 [`patches/`](../../patches/) 与 [`scripts/`](../../scripts/)。

---

## 环境特点

- **无宿主机 Docker**：静态运行环境固化至 `/opt/dsv41-venv`（~11 GiB）与 `/opt/dsv41-adapter`，可直接保存为 AutoDL 自定义镜像。
- **三盘隔离**：`/`（30 GB 系统盘）、`/root/autodl-fs`（600 GB AutoFS 共享盘）、`/root/autodl-tmp`（50 GB 本地 NVMe 临时盘）。
- **两阶段流水线**：Stage 1（CPU 无卡机经 `network_turbo` + `aria2c` 下载 475.26 GiB 权重）→ Stage 2（4 × RTX PRO 6000 96 GB + 440 GiB cgroup RAM 起服，端口 `6008` 对接 AutoDL 自定义服务）。

---

## 目录索引

### 文档 ([`docs/`](docs/README.md))
- [`docs/README.md`](docs/README.md) — AutoDL 文档总览与阅读顺序
- [`docs/ARCHITECTURE.md`](docs/ARCHITECTURE.md) — 硬件基线、三盘隔离、Host-RAM Engram 与无 Docker 补丁架构
- [`docs/STAGE1-DOWNLOAD.md`](docs/STAGE1-DOWNLOAD.md) — 阶段一 SOP（CPU 无卡机断点续传下载与 SHA256 验收）
- [`docs/STAGE2-DEPLOY.md`](docs/STAGE2-DEPLOY.md) — 阶段二 SOP（venv 构建、保存镜像、6008 起服与全协议验收）
- [`docs/TROUBLESHOOTING.md`](docs/TROUBLESHOOTING.md) — 实测基准与完整故障台账（`INC-01` ~ `INC-16`）

### 脚本 ([`scripts/`](scripts/))
- [`scripts/00_download_model.sh`](scripts/00_download_model.sh) — 阶段一断点续传下载（HF LFS + `network_turbo` + `aria2c`）
- [`scripts/00_verify_model.sh`](scripts/00_verify_model.sh) — 阶段一完整性与磁盘验收（支持 `VERIFY_HASH=1`）
- [`scripts/01_setup_venv.sh`](scripts/01_setup_venv.sh) — 阶段二体检、`/opt/dsv41-venv` 构建与 SM120 补丁安装
- [`scripts/02_start_server.sh`](scripts/02_start_server.sh) — 阶段二 TP4/EP4 起服（含 cgroup 滑动预热与 3-shard DSpark 轻量目录）
- [`scripts/03_verify_api.sh`](scripts/03_verify_api.sh) — 鉴权 `401`、三协议文本、视觉多模态、单并发 tok/s 与硬件体检
- [`scripts/04_start_cf_tunnel.sh`](scripts/04_start_cf_tunnel.sh) — 可选 Cloudflare Tunnel 暴露脚本
- [`scripts/05_benchmark.sh`](scripts/05_benchmark.sh) — 多并发压测脚本（`C=1, 2, 4, 8`）
