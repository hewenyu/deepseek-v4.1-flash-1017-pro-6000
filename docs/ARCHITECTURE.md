# 架构设计与环境契约

本文档定义 `deepseek-ai/DeepSeek-V4.1-Flash-1017` 在 AutoDL 无 Docker 容器环境下的硬件基线、磁盘隔离规范、内存卸载策略与 `sm_120` 补丁架构。

---

## 1. 模型与硬件基线

| 维度 | 锁定规格 |
|---|---|
| **模型仓库** | `deepseek-ai/DeepSeek-V4.1-Flash-1017` |
| **锁定 Revision** | `1bae0e1088993b9b82de08f59de5be5a34e42170` |
| **权重精度与规模** | MXFP4 MoE + MXFP8 稠密权重 + 原生 FP8 Engram（共 83 文件 / 48 个 `.safetensors` / **475.26 GiB**） |
| **上游参考（Submodule）** | [`deepseek-v4.1-flash-4x-rtx-pro-6000`](../deepseek-v4.1-flash-4x-rtx-pro-6000/)（`sybil-solutions/deepseek-v4.1-flash-4x-rtx-pro-6000`） |
| **阶段二 GPU** | `4 × NVIDIA RTX PRO 6000 Blackwell`（96 GB GDDR7 × 4 = 384 GB VRAM，计算能力 **`sm_120`**，PCIe Gen 5，无 NVLink） |
| **阶段二主机** | `88 vCPU / 440 GB RAM`，宿主机驱动 `580.95.05`（CUDA 13.0），容器镜像 `PyTorch 2.8.0 / Python 3.12 (ubuntu22.04) / CUDA 12.8` |
| **运行约束** | AutoDL 标准容器**无宿主机 Docker 权限**，严禁 `docker build` / `docker run` / `docker compose` |

---

## 2. 三盘严格分工（防爆盘架构）

```mermaid
flowchart LR
    subgraph Disk1["/ (30 GB Overlay 系统盘)"]
        OS["OS & 基础工具<br/>红线: 使用率始终 < 80%"]
    end
    subgraph Disk2["/root/autodl-fs (600 GB AutoFS 共享盘, ~196K inodes)"]
        Model["models/DeepSeek-V4.1-Flash-1017<br/>(475.26 GiB, 83 files)"]
        Repo["sybil-ds41/ & autodl-scripts/<br/>(跨实例持久共享)"]
    end
    subgraph Disk3["/root/autodl-tmp (50 GB 本地 SSD)"]
        Venv["dl-venv & venv<br/>(Python 虚拟环境)"]
        Adapter["dsv41-adapter/<br/>(librow_store.so + sitecustomize.py)"]
        Cache["tmp / hf_home / triton / flashinfer / deepgemm / logs<br/>红线: 安装后清 pip/uv 缓存, 留 >= 10 GB"]
    end
```

| 挂载点 | 容量 | 允许存放 | 严禁事项 |
|---|---:|---|---|
| `/` | 30 GB | 系统默认环境、少量 apt 基础工具（`tmux`/`aria2`/`g++`） | 严禁写入模型、venv、pip/uv/HF/Triton/DeepGEMM 缓存 |
| `/root/autodl-fs` | 600 GB | 模型权重、克隆仓库、跨机脚本 | 严禁创建 Python venv 或解压海量零碎文件（防 196K inode 耗尽与网络盘 IO 瓶颈） |
| `/root/autodl-tmp` | 50 GB | 虚拟环境、编译产物、运行与编译缓存、日志 | 安装完成后必须清理 `pip_cache`/`uv_cache`，维持 `>= 10 GB` 余量 |

---

## 3. 上游 `sybil-ds41` 到 AutoDL 440 GB RAM 无 Docker 的架构改造

上游仓库 [`deepseek-v4.1-flash-4x-rtx-pro-6000`](../deepseek-v4.1-flash-4x-rtx-pro-6000/) 面向「Docker + 128 GB 主机内存 + 本地 NVMe 卸载」，直接照搬到 AutoDL 440 GB RAM 容器会触发 4 个结构性冲突，本仓库已在 [`01_setup_venv.sh`](../autodl-scripts/01_setup_venv.sh) 与 [`02_start_server.sh`](../autodl-scripts/02_start_server.sh) 中系统性解决：

### 3.1 Engram 卸载策略（强制主机 RAM）
两层原生 FP8 Engram 表（Layer 1 & 14）合计约 **189 GiB**：
1. **优先路径（SGLang 原生主机 RAM）**：
   - 自动探测已装 SGLang 能力：支持 `--engram-config` 时传递 `--engram-config '{"placement": "cpu"}'`；旧版支持环境变量时设置 `SGLANG_ENABLE_DSV41_ENGRAM_HOST_TABLE=1`。
2. **容器 `ulimit -l` 锁页受限兜底**：
   - AutoDL 容器通常限制 `ulimit -l`，若原生模式因 `mlock`/锁页配额报错，自动降级至已打补丁的本地 SSD 版 `librow_store.so`（`OFFLOAD_MODE=ram` + `DSV41_ALLOW_UNLOCKED_RAM=1`），将 `mlock` 失败降级为警告并继续使用普通主机内存（`MAP_SHARED | MAP_POPULATE`），绝不因 `mlock` 权限中断启动。

### 3.2 `sm_120` 核心补丁（无 Docker 还原）
1. **Sparse MLA Prefill 页切分补丁**（`runtime/flash_mla_sm120.py`）：
   - 修复 DeepSeek-V4.1 ratio-1/2 sparse prefill 在 `sm_120` 上将 256/128-token 页切分为 64-token 页时，`extra` 源使用独立缓冲（`buffer_tag="extra"`）避免覆盖 SWA scratch buffer。
   - `01_setup_venv.sh` 自动备份 SGLang 原文件为 `.orig`，仅在缺失 `buffer_tag="extra"` 时覆盖。
2. **DeepGEMM FP4 Indexer Planner 补丁（已解耦）**：
   - 上游 `adapter/sitecustomize.py` 仅在设置 `DSV41_SOURCE` 时才注册 hook，导致切原生 Engram 时丢失 `PagedIndexerMetadata` 补丁。
   - 本仓库在 `/root/autodl-tmp/dsv41-adapter/sitecustomize.py` 中将其解耦：`DSV41_SM120_PATCH=1` 默认独立生效，强制 `_IS_SM120 and compress_ratio in (1, 2)` 时设置 `force_deep_gemm_metadata = True`。
3. **禁用 B200（`sm_100`）专属特性**：
   - 严禁启用 `--enable-nvidia-megakernel` 等仅限 `sm_100` 的算子；完整保留 DSpark block 5、`--enable-decoder-swa-bounded-replay`、`--chunked-prefill-size 2048`、`--min-free-slots-delay 1`、视觉输入与工具/推理 parser。
4. **4 卡 PCIe Gen 5 通信容错**：
   - 无 NVLink 环境下若 4 卡 NCCL P2P 初始化报错或超时挂死，`02_start_server.sh` 自动回收进程组并追加 `NCCL_P2P_DISABLE=1 NCCL_IB_DISABLE=1` 重试，同时保留每次尝试的完整日志。
