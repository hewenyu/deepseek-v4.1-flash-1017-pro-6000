# DeepSeek-V4.1-Flash-1017 AutoDL 两阶段无 Docker 自部署

面向 **AutoDL 容器环境（无宿主机 Docker 权限）** 的官方原生满血版 `deepseek-ai/DeepSeek-V4.1-Flash-1017`（MXFP4 MoE + MXFP8 稠密权重 + 原生 FP8 Engram，共 83 文件 / 475.26 GiB）两阶段部署方案与实战避坑记录。

- **参考仓库（Git Submodule）**：[`deepseek-v4.1-flash-4x-rtx-pro-6000`](deepseek-v4.1-flash-4x-rtx-pro-6000/)（上游：`sybil-solutions/deepseek-v4.1-flash-4x-rtx-pro-6000`）
- **锁定模型与版本**：
  - Model ID：`deepseek-ai/DeepSeek-V4.1-Flash-1017`
  - Commit Revision：`1bae0e1088993b9b82de08f59de5be5a34e42170`（48 个 `.safetensors` 分片，约 475.26 GiB / 510 GB）

---

## 一、 目标硬件与三盘分工约束

### 1. 阶段二目标 GPU 实例规格
- **GPU**：4 × NVIDIA RTX PRO 6000 Blackwell（96 GB × 4 = 384 GB 显存，架构 `sm_120`，无 NVLink，PCIe Gen 5）
- **CPU / 内存**：88 核 / 440 GB RAM（内存充裕，**强制走主机 RAM 卸载 ~189 GiB Engram 表**，不走 128 GB 机的 NVMe 卸载分支）
- **驱动与基础镜像**：驱动 580.95.05（CUDA 13.0），镜像 `PyTorch 2.8.0 / Python 3.12 (ubuntu22.04) / CUDA 12.8`

### 2. 三块磁盘严格分工（防爆盘）
| 挂载点 | 容量 | 角色与红线 |
|---|---:|---|
| `/` | 30 GB | 系统盘：**严禁**写入模型、venv、pip/uv/HF/Triton 编译缓存，使用率必须始终 `< 80%` |
| `/root/autodl-fs` | 600 GB | 跨实例共享盘（`AutoFS`，~196K inodes）：**仅存放** 475 GiB 模型权重、仓库与脚本；**严禁**创建 venv 或解压大量零碎小文件 |
| `/root/autodl-tmp` | 50 GB | 本地 SSD：存放下载轻量 venv、阶段二推理 venv、编译与运行缓存、日志；安装后清理 pip/uv 缓存，保持 `>= 10 GB` 余量 |

---

## 二、 脚本清单（[`autodl-scripts/`](autodl-scripts/)）

| 脚本 | 阶段 | 作用 |
|---|---|---|
| [`00_download_model.sh`](autodl-scripts/00_download_model.sh) | 阶段一（CPU 无卡机） | 走 AutoDL `network_turbo` + `aria2c` 顺序 8 连接直拉 HF 锁定 revision 的标准 LFS 链接，支持自动跳过已完成分片与断线重连续传，下完自动验收 |
| [`00_verify_model.sh`](autodl-scripts/00_verify_model.sh) | 阶段一验收 | 校验目录大小（~475.26 GiB）、零 `.incomplete`/`.aria2` 残留、48 个 `.safetensors` 与 `model.safetensors.index.json` 一致、`/` `< 80%`（支持 `VERIFY_HASH=1` 全量 SHA256 校验） |
| [`01_setup_venv.sh`](autodl-scripts/01_setup_venv.sh) | 阶段二（4×RTX PRO 6000） | 硬件/权限体检（4 卡、`/dev/shm >= 16G`、`ulimit -l`），在 `/root/autodl-tmp/venv` 还原 SGLang 及全部 `sm_120` 补丁，编译适配版 `librow_store.so`，清理缓存并校验余量 |
| [`02_start_server.sh`](autodl-scripts/02_start_server.sh) | 阶段二起服 | 启动 TP4/EP4 SGLang 服务（`0.0.0.0:8000`），优先原生主机 RAM 卸载 Engram，遇 `ulimit -l` 受限自动降级普通主机内存，遇 4 卡 PCIe NCCL 挂死自动 `NCCL_P2P_DISABLE=1` 重试 |
| [`03_verify_api.sh`](autodl-scripts/03_verify_api.sh) | 阶段二验收 | 校验 `/v1/models`、普通对话算术、原生单图视觉多模态、单并发流式解码速度（tok/s）与 4 卡显存 / 主机内存 / 磁盘汇总 |

---

## 三、 快速执行流程

### 阶段一：CPU / 无卡机下载模型与脚本同步
```bash
# 1. 克隆仓库到共享盘（先 source /etc/network_turbo）
source /etc/network_turbo
git clone https://github.com/sybil-solutions/deepseek-v4.1-flash-4x-rtx-pro-6000 /root/autodl-fs/sybil-ds41

# 2. 放入 tmux 后台断点续传下载（全部缓存锁定在 /root/autodl-tmp）
tmux new-session -d -s ds41-dl \
  'bash /root/autodl-fs/sybil-ds41/autodl-scripts/00_download_model.sh 2>&1 | tee -a /root/autodl-tmp/logs/download_hf_aria2.log'

# 3. 验收（下载完成后脚本会自动调用，也可手动执行全量 SHA256 校验）
VERIFY_HASH=1 bash /root/autodl-fs/sybil-ds41/autodl-scripts/00_verify_model.sh
```

### 阶段二：4 × RTX PRO 6000 有卡机环境还原与起服
```bash
# 1. 构建 /root/autodl-tmp/venv 并还原无 Docker 版 SM120 补丁
bash /root/autodl-fs/sybil-ds41/autodl-scripts/01_setup_venv.sh

# 2. 启动 4 卡 SGLang 服务（建议放在 tmux 会话内）
tmux new-session -d -s ds41-srv \
  'bash /root/autodl-fs/sybil-ds41/autodl-scripts/02_start_server.sh'

# 3. API、视觉多模态与单并发测速验收
bash /root/autodl-fs/sybil-ds41/autodl-scripts/03_verify_api.sh
```

---

## 四、 实战踩坑与根因记录（阶段一已验证 & 阶段二已预防）

### 1. AutoDL 非交互式 SSH 默认 `PATH` 不含 Conda / Python
- **现象**：通过 `ssh <host> "python3 --version"` 执行时报错 `python3: command not found`。
- **原因**：AutoDL 容器的 Python 3.12 位于 `/root/miniconda3/bin`，仅在登录/交互式 shell 读取 `/root/.bashrc` 时加入 `PATH`。
- **解决**：所有脚本顶部显式 `export PATH="/root/miniconda3/bin:/opt/conda/bin:..."`，并写入 `/root/autodl-tmp/env_cache.sh`。

### 2. `huggingface_hub >= 2.x` 移除 `huggingface-cli` 与 `hf-transfer` extra
- **现象**：安装最新 `huggingface_hub`（`2.5.0`）时提示 `does not provide the extra 'hf-transfer'`，且 CLI 命令变为 `hf`；旧版 `huggingface_hub<1.0 + hf_transfer` 在当前节点实测仅 28 KB / 12s。
- **原因**：新版默认转向 Rust `hf_xet`；但 `hf_xet` 默认会在 `$HF_HOME/xet` 落盘最高 10 GiB 块缓存，必须显式指向 `/root/autodl-tmp/hf_home/xet` 并限制 `HF_XET_CHUNK_CACHE_SIZE_BYTES`。

### 3. 无 `HF_TOKEN` 下 `hf_xet` 在 AutoDL `network_turbo` 上触发 `401 Unauthorized` 与代理断连
- **现象**：
  - 开启 `HF_XET_HIGH_PERFORMANCE=1` + `--max-workers 4` 时，高频触发 `Connection reset by peer` / `CAS Client Error`。
  - 降为 `--max-workers 2` 后，`cas-server.xethub.hf.co/v2/reconstructions/...` 仍连续返回 **`401 Unauthorized`**，导致连续 8 分钟零进度。
- **原因**：匿名公开 Xet CAS 读令牌与出口 IP / 短期会话强绑定，经过 AutoDL 负载均衡的 `network_turbo` 代理池时极易鉴权失效。

### 4. AutoDL 无卡机公网直连存在 100 Mbps 带宽墙（`hf-mirror` 与 ModelScope 实测）
- **实测对比（同一台 AutoDL 西北 C 无卡实例）**：
  - `hf-mirror.com`（关闭代理）：单流仅 **~0.5 MB/s**，16 MB 探测超时。
  - `ModelScope`（`deepseek-ai/DeepSeek-V4.1-Flash-1017`，已核对与 HF `1bae0e10` 全量 83 文件一致，关闭代理直连）：单流 `9.34 MB/s`，即使开 `aria2c` 4×16=64 线程，总速率依然被容器公网出口硬限制在 **`11 MiB/s`（≈ 100 Mbps）**，下完 475 GiB 需 ~11–12 小时，且 64 路随机并发写对 `AutoFS` 网络盘不友好。
  - **最终胜出方案（`HF 标准 LFS resolve URL` + `network_turbo` 代理 + `aria2c` 单文件顺序 8 连接）**：
    - `network_turbo`（`172.20.0.113:12798`）走 AutoDL 内网加速通道，不受公网 100 Mbps 限速；
    - 直拉 `https://huggingface.co/.../resolve/1bae0e1088993b9b82de08f59de5be5a34e42170/<file>` 重定向到 AWS CloudFront 1 小时签名直链，完全绕开 `xethub.hf.co 401`；
    - 使用 `aria2c -j 1 -x 8 -s 8 --file-allocation=none` 单文件顺序写入 `AutoFS`（无预分配卡顿、低并发不打爆代理），实测稳态 **`48–54 MiB/s`（峰值 `83 MiB/s`）**，零报错，总耗时约 **2–2.5 小时**。

### 5. `sybil-ds41` 仓库在 AutoDL 无 Docker + 440 GB RAM 场景下的关键改造（已内置于阶段二脚本）
1. **SM120 `flash_mla_sm120.py` 补丁**：`01_setup_venv.sh` 自动备份并检查已装 SGLang 的 `kernels/ops/attention/flash_mla_sm120.py`，若缺失 `buffer_tag="extra"`（修复 V4.1 ratio-1/2 sparse prefill 64-token 切页覆盖 SWA 缓冲），则应用参考仓库补丁。
2. **`sitecustomize.py` 解耦**：原仓库 `adapter/sitecustomize.py` 仅在设置 `DSV41_SOURCE` 时才注册 `MetaPathFinder`，导致不用其 NVMe adapter 时会连带丢失 `PagedIndexerMetadata` 的 SM120 补丁（`force_deep_gemm_metadata = True`）。阶段二脚本已将其独立为默认生效（`DSV41_SM120_PATCH=1`）。
3. **440 GB RAM Engram 与 `ulimit -l` 锁页权限降级**：
   - 阶段二默认优先走 SGLang 原生主机内存卸载（自动检测 `--engram-config '{"placement": "cpu"}'` 或旧版 `SGLANG_ENABLE_DSV41_ENGRAM_HOST_TABLE=1`）。
   - 原仓库 `adapter/row_store.cpp` 在 `OFFLOAD_MODE=ram` 下 `mlock` 失败会直接 `std::abort()`，且 `engram_backend.py` 未搜索虚拟环境目录的 `libcudart.so`。`01_setup_venv.sh` 已为副本打上 `DSV41_ALLOW_UNLOCKED_RAM=1` 降级补丁与 `$VIRTUAL_ENV` / `lib64` 库路径检索，作为容器 `ulimit -l` 受限时的自动兜底。
4. **SM120 与 PCIe 4 卡容错**：严格禁止启用 B200（`sm_100`）专属算子（如 `--enable-nvidia-megakernel`）；保留 DSpark block 5、`--enable-decoder-swa-bounded-replay`、`--chunked-prefill-size 2048`、`--min-free-slots-delay 1` 及原生视觉支持；若 4 卡 PCIe NCCL 初始化挂死或报错，自动追加 `NCCL_P2P_DISABLE=1` 重试并留存日志。
