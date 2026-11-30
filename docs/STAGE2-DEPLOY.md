# 阶段二 SOP：4 × RTX PRO 6000 环境构建、起服与验收

阶段二在目标 **4 × NVIDIA RTX PRO 6000 Blackwell（96 GB × 4，440 GB RAM，同大区挂载 `/root/autodl-fs`）** 实例上执行，全程无 Docker。

---

## 1. 环境构建与 `sm_120` 补丁还原

执行 [`01_setup_venv.sh`](../autodl-scripts/01_setup_venv.sh)：

```bash
bash /root/autodl-fs/sybil-ds41/autodl-scripts/01_setup_venv.sh
```

脚本自动完成以下 6 步：
1. **硬件与权限体检**：核验 4 张 96 GB RTX PRO 6000 在线、`/dev/shm >= 16 GiB`、`free -h`、以及 `ulimit -l` 锁页权限。
2. **缓存锁定**：生成并持久化 `/root/autodl-tmp/env_stage2.sh`，将 `TMPDIR`、`HF_HOME`、`PIP_CACHE_DIR`、`UV_CACHE_DIR`、`TRITON_CACHE_DIR`、`TORCH_EXTENSIONS_DIR`、`FLASHINFER_WORKSPACE_BASE`、`DG_JIT_CACHE_DIR` 全部锁在 `/root/autodl-tmp`。
3. **无 Docker 虚拟环境构建**：在 `/root/autodl-tmp/venv` 创建 Python 3.12 环境（默认 `--system-site-packages` 复用镜像 PyTorch 2.8.0+cu128 节省 SSD 空间；如需完全隔离可设 `ISOLATED_VENV=1`），使用 `uv` 安装 `sglang[all]`、`sgl-deep-gemm`、`flashinfer` 等依赖（国内源缺失 prerelease 时自动切 `network_turbo` 回退 PyPI）。
4. **还原全部 `sm_120` 补丁**：
   - 备份并按需覆盖 `sglang/kernels/ops/attention/flash_mla_sm120.py`（`buffer_tag="extra"`）；
   - 在 `/root/autodl-tmp/dsv41-adapter/` 编译带 `DSV41_ALLOW_UNLOCKED_RAM=1` 降级保护的 `librow_store.so`；
   - 增强 `engram_backend.py` 的 `libcudart.so` 搜索路径（支持 `$VIRTUAL_ENV`、`miniconda3` 与 `/usr/local/cuda*/lib64`）；
   - 写入解耦版 `sitecustomize.py`（默认独立启用 `DSV41_SM120_PATCH=1`）。
5. **缓存清理**：清空 `/root/autodl-tmp/pip_cache`、`/root/autodl-tmp/uv_cache`、`/root/autodl-tmp/tmp`。
6. **磁盘验收**：强制校验 `/` `< 80%`，检查 `/root/autodl-tmp` 余量 `>= 10 GB` 并打印 `sglang.launch_server` 关键参数支持情况。

---

## 2. 启动 4 卡 SGLang 服务

建议放入 `tmux` 会话执行 [`02_start_server.sh`](../autodl-scripts/02_start_server.sh)：

```bash
tmux new-session -d -s ds41-srv \
  'bash /root/autodl-fs/sybil-ds41/autodl-scripts/02_start_server.sh'

# 实时跟踪启动与权重加载日志
tail -f /root/autodl-tmp/logs/sglang_server.log
```

### 默认关键参数与可调环境变量

| 环境变量 | 默认值 | 说明 |
|---|---|---|
| `HOST` / `PORT` | `0.0.0.0` / `8000` | 服务监听地址与端口 |
| `MEMORY_FRACTION` | `0.85` | 静态显存比例（如需高并发 4M KV 可调至 `0.95` 并设 `MAX_TOTAL_TOKENS=4200000`） |
| `CONTEXT_LENGTH` | `409600` | 上下文长度（支持 400k–1048576） |
| `CHUNKED_PREFILL_SIZE` | `2048` | Prefill 切片大小（4096 曾在 399k 触发异常，建议保持 `2048`） |
| `MAX_RUNNING_REQUESTS` | `8` | 最大并发请求数（同步控制 decode CUDA graph max bs） |
| `FORCE_ENGRAM_MODE` | 自动探测 | 可显式指定 `native_json` / `native_env` / `sybil_ram` |
| `API_KEY` | 空（不鉴权） | 可选 OpenAI API Bearer Key |

### 内置自动容错策略
- **Engram 主机 RAM 自动选择**：按 `native_json`（`--engram-config '{"placement": "cpu"}'`）→ `native_env`（`SGLANG_ENABLE_DSV41_ENGRAM_HOST_TABLE=1`）→ `sybil_ram` 顺序自动匹配已装 SGLang。
- **`mlock` 受限降级**：若启动日志命中 `mlock` / `memlock` / `cudaHostAlloc` 权限或配额报错，自动切换 `sybil_ram` + `DSV41_ALLOW_UNLOCKED_RAM=1` 使用普通主机内存重启。
- **PCIe 4 卡 NCCL 挂死容错**：若检测到 NCCL/P2P 报错或超过 `NCCL_HANG_TIMEOUT_SEC`（默认 420s）仍未进入权重加载，自动清理 4 卡进程组并追加 `NCCL_P2P_DISABLE=1 NCCL_IB_DISABLE=1` 重试，每次尝试独立留存日志。

---

## 3. 服务与性能验收

待 `/health` 返回 200 后，执行 [`03_verify_api.sh`](../autodl-scripts/03_verify_api.sh)：

```bash
bash /root/autodl-fs/sybil-ds41/autodl-scripts/03_verify_api.sh
```

### 阶段二验收门禁
- [ ] `GET /v1/models` 返回 `deepseek-v4.1-flash`
- [ ] 普通对话精确算术校验通过（`19 + 23 = 42`）
- [ ] 原生视觉多模态单图测试通过（正确识别左侧红圆、右侧蓝方，并打印 `image_tokens`）
- [ ] 单并发流式解码测速完成，输出 **TTFT（s）** 与 **解码速度（tok/s）**
- [ ] 输出 4 卡 `nvidia-smi` 显存占用、440 GB 主机内存（含 `Mlocked` / `MemAvailable`）与磁盘健康报告
- [ ] `/` `< 80%`，`/root/autodl-tmp` 可用 `>= 10 GB`
