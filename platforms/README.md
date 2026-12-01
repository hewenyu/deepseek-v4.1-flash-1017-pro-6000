# Platform Deployment Matrix

本目录按**目标算力平台**隔离各自的部署脚本、镜像配置与操作手册。不同平台共享仓库根目录的 [`patches/`](../patches/)（SM120 / SGLang `0.5.23+` / Engram 补丁）与 [`scripts/`](../scripts/)（跨平台通用模型校验、三协议 API 验收、并发压测与 Tunnel 工具）。

---

## 已支持 / 规划平台

| 平台 | 目录 | 状态 | 容器能力 | 典型部署形态 |
|---|---|---|---|---|
| **Lium.io** | [`lium/`](lium/README.md) | **Verified**（7 维全量实测通过） | 原生 Docker / DinD | `lium` CLI 一键部署单层 GHCR 镜像 + `hf_xet` 拉权重 + [完整评测报表](lium/BENCHMARK.md) |
| **Docker (通用 / RunPod / 裸机)** | [`docker/`](docker/README.md) | **Active**（GHCR 自动构建） | 原生 Docker / DinD | 基于官方 `lmsysorg/sglang:v0.5.23-cu130` 单层拍平镜像（`ghcr.io`）+ SSH Pod 模式 + 3 协议统一入口 |
| **AutoDL** | [`autodl/`](autodl/README.md) | Archived（已实测跑通） | 无 Docker | 两阶段脚本 + `/opt/dsv41-venv` 自定义镜像 + AutoFS 共享盘 |
| **RunPod（平台专属调优）** | `runpod/`（待按需新增） | Ready via `docker/` | 原生 Docker / FlashBoot | 直接拉取 `ghcr.io` 镜像 + 600 GB Network Volume |

---

## 新增平台目录规范

每接入一个新平台（如 `platforms/<platform>/`），请遵循统一结构，保持平台间零耦合：

```text
platforms/<platform>/
├── README.md          # 平台硬件选型门槛、快速启动步骤与已知注意点
├── Dockerfile         # (Docker 平台) 引用根目录 patches/ 与 scripts/ 的构建文件
├── scripts/           # 平台专属下载、环境初始化与起服脚本
└── docs/              # (可选) 平台专属 SOP 与排障记录
```

### 跨平台强制共享约定

1. **复用 [`patches/`](../patches/)**：不要在平台目录内复制 `patch_flash_mla_sm120.py` 或 `adapter/` 代码。
2. **复用 [`scripts/`](../scripts/)**：模型完整性校验（`verify_model.sh`）、全协议 API 验收（`verify_api.sh`）与多并发压测（`benchmark.sh`）统一通过环境变量参数化调用。
3. **凭据零入库**：严禁提交任何 API Key、SSH 密码、`HF_TOKEN`、云端隧道 Token 或私有公网地址。
