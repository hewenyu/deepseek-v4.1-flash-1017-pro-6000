# DeepSeek-V4.1-Flash-1017 AutoDL Two-Stage Deployment (No-Docker)

面向 **AutoDL 标准容器环境（无宿主机 Docker 权限）** 的官方原生满血版 `deepseek-ai/DeepSeek-V4.1-Flash-1017` 两阶段生产部署仓库，兼容人类运维与 AI 编程助手（Claude Code / Codex / Antigravity）直接接管复用。

> **AI Agent 必读**：执行任何远程操作前请先阅读 [`AGENTS.md`](AGENTS.md)（Claude Code 入口：[`CLAUDE.md`](CLAUDE.md)）与故障/测速台账 [`docs/TROUBLESHOOTING.md`](docs/TROUBLESHOOTING.md)。

---

## 1. 部署规格与锁定版本

| 项目 | 锁定配置 |
|---|---|
| **参考上游（Submodule）** | [`deepseek-v4.1-flash-4x-rtx-pro-6000`](deepseek-v4.1-flash-4x-rtx-pro-6000/)（`sybil-solutions/deepseek-v4.1-flash-4x-rtx-pro-6000`） |
| **目标模型** | `deepseek-ai/DeepSeek-V4.1-Flash-1017`（MXFP4 MoE + MXFP8 稠密 + 原生 FP8 Engram） |
| **锁定 Revision** | `1bae0e1088993b9b82de08f59de5be5a34e42170`（83 文件 / 48 个 `.safetensors` / **475.26 GiB**） |
| **阶段二目标硬件** | 4 × NVIDIA RTX PRO 6000 Blackwell（96 GB × 4 = 384 GB VRAM，`sm_120`，PCIe Gen 5，无 NVLink） |
| **主机资源与镜像** | 88 核 / **440 GB RAM**，驱动 `580.95.05`（CUDA 13.0），镜像 `PyTorch 2.8.0 / Python 3.12 / CUDA 12.8` |
| **Engram 卸载策略** | **强制走主机 RAM**（优先 SGLang 原生 `--engram-config '{"placement": "cpu"}'` / `SGLANG_ENABLE_DSV41_ENGRAM_HOST_TABLE=1`；`ulimit -l` 受限时自动降级普通主机内存） |

---

## 2. 三盘严格分工（防爆盘硬约束）

| 挂载点 | 容量 | 用途 | 禁止事项与红线 |
|---|---:|---|---|
| `/` | 30 GB | 系统盘 | 严禁放模型、venv、pip/uv/HF/Triton/DeepGEMM 缓存；使用率必须 `< 80%` |
| `/root/autodl-fs` | 600 GB | 跨实例共享盘（`AutoFS`，~196K inodes） | 仅放 475 GiB 权重、仓库与脚本；严禁建 venv 或解压大量零碎小文件 |
| `/root/autodl-tmp` | 50 GB | 本地 SSD | 放下载/推理 venv、编译缓存、日志与临时文件；装完清缓存保持 `>= 10 GB` 可用 |

---

## 3. 仓库结构

```text
.
├── AGENTS.md                           # AI Agent 规范契约（Codex / Antigravity / 通用）
├── CLAUDE.md                           # Claude Code 入口与红线摘要
├── README.md                           # 本文件：架构、SOP 与目录索引
├── docs/
│   └── TROUBLESHOOTING.md              # 实测下载对比与已验证踩坑/根因台账
├── autodl-scripts/                     # 两阶段无 Docker 自动化脚本（同步至 /root/autodl-fs/sybil-ds41/autodl-scripts/）
│   ├── 00_download_model.sh            # 阶段一：HF 标准 LFS + network_turbo + aria2c 顺序 8 连接断点续传
│   ├── 00_verify_model.sh              # 阶段一：体量、零残留、分片索引一致性与可选全量 SHA256 验收
│   ├── 01_setup_venv.sh                # 阶段二：硬件/权限体检、/root/autodl-tmp/venv 构建与全部 sm_120 补丁还原
│   ├── 02_start_server.sh              # 阶段二：TP4/EP4 SGLang 起服（主机 RAM Engram + mlock 降级 + NCCL P2P 容错）
│   └── 03_verify_api.sh                # 阶段二：/v1/models、对话、原生视觉、单并发 tok/s 与显存/内存体检
└── deepseek-v4.1-flash-4x-rtx-pro-6000/ # 上游参考 Git Submodule
```

---

## 4. 两阶段标准操作流程（SOP）

### 阶段一：CPU / 无卡机下载模型与准备脚本

```bash
# 1. 磁盘体检（要求 /root/autodl-fs 可用 >= 550 GB）
df -h / /root/autodl-tmp /root/autodl-fs

# 2. 克隆上游仓库至共享盘（需开启学术加速）
source /etc/network_turbo
git clone https://github.com/sybil-solutions/deepseek-v4.1-flash-4x-rtx-pro-6000 /root/autodl-fs/sybil-ds41

# 3. 同步本仓库 autodl-scripts/*.sh 至 /root/autodl-fs/sybil-ds41/autodl-scripts/ 后，在 tmux 后台下载
tmux new-session -d -s ds41-dl \
  'bash /root/autodl-fs/sybil-ds41/autodl-scripts/00_download_model.sh 2>&1 | tee -a /root/autodl-tmp/logs/download_hf_aria2.log'

# 4. 验收（下载完成会自动触发；关机前建议执行一次全量 SHA256 校验）
source /etc/network_turbo
VERIFY_HASH=1 bash /root/autodl-fs/sybil-ds41/autodl-scripts/00_verify_model.sh
```

**阶段一验收门禁**：
- 目录总大小约 `475.26 GiB`，零 `*.incomplete` / `*.aria2` 残留；
- `48/48` 个 `.safetensors` 与 `model.safetensors.index.json` 一致；
- `/` 使用率 `< 80%`，未在 CPU 机安装 GPU 依赖。

---

### 阶段二：4 × RTX PRO 6000 有卡机还原环境与起服

```bash
# 1. 硬件/权限体检 + /root/autodl-tmp/venv 构建 + 无 Docker 版 sm_120 补丁还原 + 清理缓存
bash /root/autodl-fs/sybil-ds41/autodl-scripts/01_setup_venv.sh

# 2. 在 tmux 中启动 4 卡 SGLang 服务（监听 0.0.0.0:8000）
tmux new-session -d -s ds41-srv \
  'bash /root/autodl-fs/sybil-ds41/autodl-scripts/02_start_server.sh'

# 3. 全链路 API、原生视觉多模态与单并发测速验收
bash /root/autodl-fs/sybil-ds41/autodl-scripts/03_verify_api.sh
```

**阶段二验收门禁**：
- `nvidia-smi` 确认 4 × 96 GB RTX PRO 6000 在线，`/dev/shm >= 16 GiB`；
- `/v1/models`、普通对话算术（`19 + 23 = 42`）、原生单图视觉测试全部通过；
- 输出单并发解码速度（`tok/s`）、TTFT、4 卡显存占用与 440 GB 主机内存占用；
- `/` `< 80%` 且 `/root/autodl-tmp` 可用 `>= 10 GB`。

---

## 5. 关键避坑速览

详细测速数据、报错栈与修复验证见 [`docs/TROUBLESHOOTING.md`](docs/TROUBLESHOOTING.md)：

1. **下载提速与绕坑**：AutoDL 无卡机公网直连被锁 `100 Mbps`（`11 MiB/s`），且无 `HF_TOKEN` 下 `hf_xet` 经 `network_turbo` 会返回 `401 Unauthorized`；`00_download_model.sh` 采用 **HF 标准 LFS 链接 + `network_turbo` 代理 + `aria2c -j 1 -x 8 -s 8`**，实测稳态 **`48–54 MiB/s`（峰值 `83 MiB/s`）** 且对 `AutoFS` 顺序写入友好。
2. **SM120 补丁完整性**：`01_setup_venv.sh` 自动将 `flash_mla_sm120.py`（`buffer_tag="extra"`）与解耦后的 `sitecustomize.py`（`PagedIndexerMetadata.force_deep_gemm_metadata = True`）落地到本地 SSD，并严禁启用 B200（`sm_100`）专属算子。
3. **440 GB RAM & 容器权限容错**：`02_start_server.sh` 自动适配 SGLang 版本选择主机 RAM Engram 配置；若 `ulimit -l` 禁止 189 GiB `mlock` 自动降级为普通主机内存；若 4 卡 PCIe NCCL 初始化挂死自动追加 `NCCL_P2P_DISABLE=1` 重试并留存日志。
