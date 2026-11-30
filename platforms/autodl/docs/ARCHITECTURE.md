# 架构设计与环境契约

本文档定义 `deepseek-ai/DeepSeek-V4.1-Flash-1017` 在 AutoDL 无 Docker 容器环境下的硬件基线、磁盘与自定义镜像架构、三协议 API 暴露方式、440 GB~1 TiB RAM Engram 卸载策略以及本仓库独立维护的 `sm_120` 补丁设计。

---

## 1. 模型与硬件基线

| 维度 | 锁定规格 |
|---|---|
| **模型仓库** | `deepseek-ai/DeepSeek-V4.1-Flash-1017` |
| **锁定 Revision** | `1bae0e1088993b9b82de08f59de5be5a34e42170` |
| **权重精度与规模** | MXFP4 MoE + MXFP8 稠密权重 + 原生 FP8 Engram（共 83 文件 / 48 个 `.safetensors` / **475.26 GiB**） |
| **本仓库独立补丁** | [`patches/`](../../../patches/)（完全自包含，运行时**不依赖**上游 submodule） |
| **上游参考（Submodule）** | [`deepseek-v4.1-flash-4x-rtx-pro-6000`](../../../deepseek-v4.1-flash-4x-rtx-pro-6000/)（仅作对照参考） |
| **阶段二 GPU** | `4 × NVIDIA RTX PRO 6000 Blackwell`（96 GB GDDR7 × 4 = 384 GB VRAM，计算能力 **`sm_120`**，PCIe Gen 5 x16，无 NVLink；双 NUMA 节点间为 `SYS` 拓扑） |
| **阶段二主机** | `88~208 vCPU / 440 GB~1 TiB RAM`，驱动 `580.95.05`（CUDA 13.0），基础镜像 `PyTorch 2.8.0 / Python 3.12 / CUDA 12.8` |
| **实测推理栈** | `sglang 0.5.23` + `torch 2.14.1+cu130` + `sglang-kernel 0.4.10` + `sgl-deep-gemm 0.2.3.post2` + `flashinfer 0.7.2` + venv 内置 `nvcc 13.5.37` |
| **运行约束** | AutoDL 标准容器**无宿主机 Docker 权限**，严禁 `docker build` / `docker run` / `docker compose` |

---

## 2. 三盘分工与 AutoDL 自定义镜像固化架构

AutoDL 平台的「保存自定义镜像」**仅保存 30 GB 系统盘 `/`**，不保存 `/root/autodl-tmp`，而 `/root/autodl-fs` 跨实例持久挂载。因此阶段二采用「**静态环境固化在系统盘 `/opt`，动态缓存与日志锁在 `/root/autodl-tmp`**」的架构：

```mermaid
flowchart LR
    subgraph Disk1["/ (30 GB 系统盘 · 随 AutoDL 自定义镜像持久化)"]
        Venv["/opt/dsv41-venv (~11 GiB, 仅占 35%)<br/>sglang 0.5.23 + torch cu130 + nvcc 13.5"]
        Adapter["/opt/dsv41-adapter (44 KiB)<br/>librow_store.so + sitecustomize.py"]
        Profile["/etc/profile.d/dsv41.sh<br/>自动配置 CUDA_HOME=cu13 与 PATH"]
    end
    subgraph Disk2["/root/autodl-fs (600 GB AutoFS 共享盘, ~196K inodes)"]
        Model["models/DeepSeek-V4.1-Flash-1017<br/>(475.26 GiB, 83 files)"]
        Scripts["本仓库脚本与补丁 (跨实例共享)"]
    end
    subgraph Disk3["/root/autodl-tmp (50 GB 本地 SSD · 每次开机空盘)"]
        Cache["tmp / hf_home / triton / flashinfer / deepgemm<br/>安装完清 pip/uv 缓存，留 >= 10 GB"]
        Runtime["logs/ & state/api-key (0600)"]
    end
```

| 挂载点 | 容量 | 允许存放 | 红线 |
|---|---:|---|---|
| `/` | 30 GB | `/opt/dsv41-venv`（~11 GiB）、`/opt/dsv41-adapter`、`/etc/profile.d/dsv41.sh`、`tmux`/`g++` | 严禁放模型、pip/uv/HF/Triton/DeepGEMM 缓存；使用率 `< 80%`（实测固化后仅 **35% / 剩余 20 GB**） |
| `/root/autodl-fs` | 600 GB | 475.26 GiB 模型权重、部署脚本与补丁 | 严禁建 venv 或解压海量小文件（防 196K inode 耗尽） |
| `/root/autodl-tmp` | 50 GB | 下载缓存、运行时 JIT 缓存、临时目录、日志与 `state/api-key` | 安装后清理 `pip_cache`/`uv_cache`，保持 `>= 10 GB` 余量 |

---

## 3. 本仓库独立补丁（`patches/`）与 SM120 / AutoDL 适配设计

本仓库在 [`patches/`](../../../patches/) 中完整维护了全部 AutoDL 无 Docker 适配代码，运行时无需依赖上游仓库：

1. **SM120 Sparse MLA 增量补丁（[`patches/patch_flash_mla_sm120.py`](../../../patches/patch_flash_mla_sm120.py)）**：
   - 在 `sglang 0.5.23` 原生 `flash_mla_sm120.py` 之上做幂等 3 处精准补丁，**完整保留** `0.5.23` 新增的 `flashinfer_dsv4_decode_supports_num_heads`，同时叠加 V4.1 ratio-1/2 prefill 64-token 切页的独立 `buffer_tag="extra"` 缓存修复（避免覆盖 SWA 缓冲）。
2. **解耦版 `sitecustomize.py` + `os.memfd_create` Polyfill（[`patches/adapter/sitecustomize.py`](../../../patches/adapter/sitecustomize.py)）**：
   - **AutoDL Conda Python 3.12 兼容修复**：通过 `libc.syscall(SYS_memfd_create=319)` 为缺少 `os.memfd_create` 的 AutoDL Conda Python 透明补齐接口，使 SGLang 原生共享主机内存 Engram 表（`_HostTable._open_shared_fd`）正常分配 194 GiB 共享锁页内存；
   - **SM120 `PagedIndexerMetadata` 补丁解耦**：默认 `DSV41_SM120_PATCH=1` 独立生效，强制 `_IS_SM120 and compress_ratio in (1, 2)` 设置 `force_deep_gemm_metadata = True`，不再绑定 `DSV41_SOURCE`。
3. **CUDA 13.5 `nvcc` 自动切换**：
   - `sgl-deep-gemm` 在 `sm_120` 上强制要求 `nvcc >= 12.9`；`/etc/profile.d/dsv41.sh` 与 `02_start_server.sh` 自动将 `CUDA_HOME` / `PATH` 优先指向 `/opt/dsv41-venv/lib/python3.12/site-packages/nvidia/cu13`（`nvcc 13.5.37`），无需重装宿主机 CUDA。
4. **Engram 卸载与 `mlock` 降级兜底**：
   - 优先使用 SGLang 原生主机 RAM 卸载（`SGLANG_ENABLE_DSV41_ENGRAM_HOST_TABLE=1` 或 `--engram-config '{"placement": "cpu"}'`），4 卡通过 `memfd` 共享同一份 ~189 GiB 物理内存并经 `cudaHostRegister` 零拷贝访问；
   - 若未来遇到 `ulimit -l` 受限的容器，自动降级至 [`patches/adapter/row_store.cpp`](../../../patches/adapter/row_store.cpp)（`DSV41_ALLOW_UNLOCKED_RAM=1`）+ [`patches/adapter/engram_backend.py`](../../../patches/adapter/engram_backend.py)（支持 `/opt/dsv41-venv` 的 `libcudart.so` 检索），绝不因 `mlock` 权限中断启动。
5. **严禁 B200 (`sm_100`) 算子 & 跨 NUMA PCIe 容错**：
   - 严禁 `--enable-nvidia-megakernel`；保留 DSpark block 5、`--enable-decoder-swa-bounded-replay`、`--chunked-prefill-size 2048`、`--min-free-slots-delay 1`、原生视觉（`triton_attn`）、`--tool-call-parser deepseekv41`、`--reasoning-parser deepseek-v41`。
   - 4 卡跨 NUMA（`SYS`）无 NVLink 拓扑下使用 `NCCL_P2P_DISABLE=1 NCCL_IB_DISABLE=1 --disable-custom-all-reduce` 避免跨 NUMA P2P 挂死。

---

## 4. 三协议统一 API 与 AutoDL 自定义服务暴露

SGLang `0.5.23` 在**单一端口（推荐 `0.0.0.0:6008` 对接 AutoDL 自定义服务 HTTPS，无需 CF Tunnel）** 同时原生暴露三套协议，统一由强随机 `--api-key`（`0600` 存放在 `/root/autodl-tmp/state/api-key`）保护：

| 协议格式 | 端点 | 鉴权头 | 额外开关 |
|---|---|---|---|
| **OpenAI Chat Completions** | `POST /v1/chat/completions`, `GET /v1/models` | `Authorization: Bearer <API_KEY>` | 默认开启 |
| **OpenAI Responses API** | `POST /v1/responses` | `Authorization: Bearer <API_KEY>` | `--enable-response-store`（支持有状态上下文） |
| **Anthropic Messages API** | `POST /v1/messages`, `POST /v1/messages/count_tokens` | `x-api-key: <API_KEY>` 或 `Authorization: Bearer <API_KEY>` | 默认开启（原生兼容 Claude Code） |
