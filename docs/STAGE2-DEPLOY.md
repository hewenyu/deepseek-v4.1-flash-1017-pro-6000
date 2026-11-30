# 阶段二 SOP：4 × RTX PRO 6000 环境构建、起服与全协议验收

阶段二在目标 **4 × NVIDIA RTX PRO 6000 Blackwell（96 GB × 4，440 GB~1 TiB RAM，同大区挂载 `/root/autodl-fs`）** 实例上执行，全程无 Docker，且支持固化至系统盘以便直接保存 AutoDL 自定义镜像。

---

## 1. 首次构建与系统盘固化（保存自定义镜像后可跳过此步）

将本仓库（含 [`autodl-scripts/`](../autodl-scripts/) 与 [`patches/`](../patches/)）同步至 `/root/autodl-fs/ds41-deploy`（或 `/root/autodl-fs/sybil-ds41`），执行 [`01_setup_venv.sh`](../autodl-scripts/01_setup_venv.sh)：

```bash
bash /root/autodl-fs/ds41-deploy/autodl-scripts/01_setup_venv.sh
```

脚本自动完成以下 6 步（**不依赖上游 submodule**）：
1. **硬件与权限体检**：核验 4 × 96 GB RTX PRO 6000、`/dev/shm >= 16 GiB`（实测 220 GiB）、主机可用内存与 `ulimit -l`。
2. **动态缓存锁定**：将 `TMPDIR`、`HF_HOME`、`PIP_CACHE_DIR`、`UV_CACHE_DIR`、`TRITON_CACHE_DIR`、`TORCH_EXTENSIONS_DIR`、`FLASHINFER_WORKSPACE_BASE`、`DG_JIT_CACHE_DIR` 全部锁在 `/root/autodl-tmp`。
3. **构建固化环境 `/opt/dsv41-venv`**：
   - 使用 `uv` 显式指定 `--index-url https://mirrors.aliyun.com/pypi/simple`（避开 `INC-06`：`uv` 不读 `/etc/pip.conf`）安装 `sglang[all]`（`0.5.23`）、`torch 2.14.1+cu130`、`sglang-kernel`、`sgl-deep-gemm`、`flashinfer` 等；
   - 生成 `/etc/profile.d/dsv41.sh`，自动将 `CUDA_HOME` 指向 venv 内置 `nvidia/cu13`（`nvcc 13.5.37`，避开 `INC-08`：`deep_gemm` 要求 `nvcc >= 12.9`）。
4. **应用本仓库独立 SM120 补丁**：
   - 运行 [`patches/patch_flash_mla_sm120.py`](../patches/patch_flash_mla_sm120.py) 增量修补 `flash_mla_sm120.py`（避开 `INC-07`）；
   - 复制 [`patches/adapter/`](../patches/adapter/) 至 `/opt/dsv41-adapter`（含 `os.memfd_create` polyfill 避开 `INC-09`、`DSV41_SM120_PATCH=1`、`DSV41_ALLOW_UNLOCKED_RAM=1`）并编译 `librow_store.so`。
5. **清空下载缓存**：删除 `/root/autodl-tmp/pip_cache` 与 `uv_cache`。
6. **体积与能力验收**：验证 `/` 仅占约 **35%（~11 GB / 30 GB）**，所有核心模块与 `deep_gemm.set_pdl(True)` 校验通过。

> **保存 AutoDL 自定义镜像**：验收通过后，在 AutoDL 控制台点击「保存镜像」即可把 `/opt/dsv41-venv`、`/opt/dsv41-adapter`、`/etc/profile.d/dsv41.sh`、`tmux`、`g++` 永久固化进镜像，下次新开 4 卡机器**跳过第 1 步直接执行第 2 步起服**！

---

## 2. 启动 4 卡 SGLang 服务（对接 AutoDL 自定义服务端口 `6008`）

建议在 `tmux` 会话中启动 [`02_start_server.sh`](../autodl-scripts/02_start_server.sh)（对于跨 NUMA `SYS` 拓扑的 4 卡 PCIe 节点，推荐直接带 `NCCL_P2P_DISABLE=1`）：

```bash
tmux new-session -d -s ds41-srv \
  'PORT=6008 ENABLE_API_KEY=1 NCCL_P2P_DISABLE=1 bash /root/autodl-fs/ds41-deploy/autodl-scripts/02_start_server.sh 2>&1 | tee -a /root/autodl-tmp/logs/launcher_6008.log'

# 实时查看日志
tail -f /root/autodl-tmp/logs/sglang_server.log
```

### ⚠️ 重要提示：首次冷启动 `AutoFS` 加载 189 GiB Engram 表耗时说明（避坑 `INC-11`）
- 当日志打印 `Multi-thread loading shards: 100% Completed | 48/48` 及 `Finished streaming dequant fp8 wo_a` 后，**日志会静默 15–35 分钟**，4 卡显存停在 `~75.7 GiB`、GPU 利用率 `0%`。
- **这不是卡死！** 后台异步线程正在把 `model-00047` + `model-00048`（两个 94 GiB Engram 表，合计 189 GiB）通过 `AutoFS` 拷贝进共享锁页主机内存。
- **加速建议**：在首次冷启动期间，可另开终端执行一次 8 路 16 MiB 顺序 `pread` 将 `model-00047` 与 `model-00048` 预热进主机内存页缓存（可将 `AutoFS` 拉满至 `~92 MB/s`，大幅加速 4 卡异步拷贝，且后续同机重启热加载仅需 ~2 分钟）：
  ```bash
  /opt/dsv41-venv/bin/python -u -c "
  import concurrent.futures, os
  files = [
      '/root/autodl-fs/models/DeepSeek-V4.1-Flash-1017/model-00047-of-00048.safetensors',
      '/root/autodl-fs/models/DeepSeek-V4.1-Flash-1017/model-00048-of-00048.safetensors',
  ]
  def warm(p, s, e):
      fd = os.open(p, os.O_RDONLY)
      try:
          pos = s
          while pos < e:
              b = os.pread(fd, min(16<<20, e-pos), pos)
              if not b: break
              pos += len(b)
      finally: os.close(fd)
  with concurrent.futures.ThreadPoolExecutor(8) as ex:
      fs = [ex.submit(warm, f, (os.path.getsize(f)//4)*i, os.path.getsize(f) if i==3 else (os.path.getsize(f)//4)*(i+1)) for f in files for i in range(4)]
      for x in fs: x.result()
  print('Prewarm done!')
  "
  ```

### 可调环境变量速查

| 环境变量 | 默认值 | 说明 |
|---|---|---|
| `HOST` / `PORT` | `0.0.0.0` / `8000` | 对接 AutoDL 自定义服务时设为 `PORT=6008`（或控制台对应端口） |
| `ENABLE_API_KEY` | `1` | 自动生成强随机 Key 保存至 `/root/autodl-tmp/state/api-key`（`0600` 权限，绝不入库） |
| `NCCL_P2P_DISABLE` | `0`（自动容错重试 `1`） | 跨 NUMA `SYS` 4 卡 PCIe 节点推荐启动时直接设为 `1`（联动开启 `--disable-custom-all-reduce`） |
| `MEMORY_FRACTION` | `0.85` | 静态显存比例（需 4M KV 时可调 `0.95` + `MAX_TOTAL_TOKENS=4200000`） |
| `CONTEXT_LENGTH` | `409600` | 上下文长度（支持 `400000`–`1048576`） |
| `CHUNKED_PREFILL_SIZE` | `2048` | Prefill 切片大小（建议保持 `2048`） |
| `STARTUP_TIMEOUT_SEC` | `5400` | 冷启动超时上限（默认 90 分钟，覆盖 `AutoFS` 475 GiB 冷读与首次 JIT） |

---

## 3. 全协议 API 与性能验收

待 `http://127.0.0.1:6008/health` 返回 200 后，执行 [`03_verify_api.sh`](../autodl-scripts/03_verify_api.sh)：

```bash
BASE_URL=http://127.0.0.1:6008 bash /root/autodl-fs/ds41-deploy/autodl-scripts/03_verify_api.sh
```

### 阶段二验收门禁
- [ ] `[0/6]` 未携带 `API_KEY` 请求 `/v1/models` 返回 `401`（鉴权生效）
- [ ] `[1/6]` `GET /v1/models` 返回 `deepseek-v4.1-flash`
- [ ] `[2/6]` **OpenAI Chat Completions** (`POST /v1/chat/completions`) 算术 `19 + 23 = 42` 通过
- [ ] `[3/6]` **OpenAI Responses API** (`POST /v1/responses`) 算术校验与 `output` 结构通过
- [ ] `[4/6]` **Anthropic Messages API** (`POST /v1/messages`, `anthropic-version: 2023-06-01`, `x-api-key`) 算术校验与 `content` 块通过
- [ ] `[5/6]` 原生视觉多模态单图测试通过（识别左侧红圆、右侧蓝方）
- [ ] `[6/6]` 单并发流式解码测速输出 **TTFT (s)** 与 **tok/s**，并打印 4 卡显存、主机内存与三盘健康
- [ ] 公网 AutoDL 自定义服务 HTTPS 入口鉴权与连通性实测通过
