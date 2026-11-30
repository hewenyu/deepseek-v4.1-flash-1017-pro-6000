# 阶段一 SOP：CPU / 无卡机下载模型与脚本同步

阶段一在低成本 CPU / 无卡 AutoDL 实例上完成 475.26 GiB 原生权重下载、完整性验收与阶段二脚本同步，**严禁在 CPU 机安装任何 GPU 依赖**。

---

## 1. 前置体检（必须通过才可继续）

```bash
df -h / /root/autodl-tmp /root/autodl-fs
df -ih /root/autodl-fs
```

- **门禁条件**：`/root/autodl-fs` 已挂载且可用空间 `>= 550 GB`；`/` 使用率 `< 80%`。任一不满足立即停止。

---

## 2. 缓存隔离与基础环境准备

AutoDL 非登录 SSH 默认不包含 `/root/miniconda3/bin`，先统一锁定 `PATH` 与所有临时/缓存路径至 `/root/autodl-tmp`：

```bash
export PATH="/root/miniconda3/bin:/opt/conda/bin:$PATH"
mkdir -p /root/autodl-tmp/{tmp,hf_home/hub,pip_cache,uv_cache,cache,logs}

cat <<'EOF' > /root/autodl-tmp/env_cache.sh
export PATH="/root/miniconda3/bin:/opt/conda/bin:$PATH"
export TMPDIR=/root/autodl-tmp/tmp
export TEMP=/root/autodl-tmp/tmp
export TMP=/root/autodl-tmp/tmp
export HF_HOME=/root/autodl-tmp/hf_home
export HUGGINGFACE_HUB_CACHE=/root/autodl-tmp/hf_home/hub
export PIP_CACHE_DIR=/root/autodl-tmp/pip_cache
export UV_CACHE_DIR=/root/autodl-tmp/uv_cache
export XDG_CACHE_HOME=/root/autodl-tmp/cache
EOF
source /root/autodl-tmp/env_cache.sh
grep -q "autodl-tmp/env_cache.sh" /root/.bashrc || \
  echo '[ -f /root/autodl-tmp/env_cache.sh ] && source /root/autodl-tmp/env_cache.sh' >> /root/.bashrc
```

安装轻量下载工具（仅 `tmux`、`aria2` 与隔离的 `/root/autodl-tmp/dl-venv` 内的 `huggingface_hub`）：

```bash
# 关闭代理走国内源，装完清理 apt 缓存
unset http_proxy https_proxy all_proxy HTTP_PROXY HTTPS_PROXY ALL_PROXY
DEBIAN_FRONTEND=noninteractive apt-get update -qq && \
  DEBIAN_FRONTEND=noninteractive apt-get install -y -qq --no-install-recommends tmux aria2 && \
  apt-get clean && rm -rf /var/lib/apt/lists/*

python3 -m venv /root/autodl-tmp/dl-venv
/root/autodl-tmp/dl-venv/bin/pip install --upgrade -q pip huggingface_hub
rm -rf /root/autodl-tmp/pip_cache/*
```

---

## 3. 克隆参考仓库并同步部署脚本

```bash
source /etc/network_turbo
git clone https://github.com/sybil-solutions/deepseek-v4.1-flash-4x-rtx-pro-6000 /root/autodl-fs/sybil-ds41
mkdir -p /root/autodl-fs/sybil-ds41/autodl-scripts
```

将本仓库 [`autodl-scripts/`](../autodl-scripts/) 下的 5 个脚本同步至 `/root/autodl-fs/sybil-ds41/autodl-scripts/` 并赋予可执行权限（例如本地通过 `scp autodl-scripts/*.sh autodl-cpu:/root/autodl-fs/sybil-ds41/autodl-scripts/`）。

---

## 4. 启动后台断点续传下载

[`00_download_model.sh`](../autodl-scripts/00_download_model.sh) 默认采用已实测最优的 **`HF 标准 LFS + AutoDL network_turbo + aria2c -j 1 -x 8 -s 8`** 方案（绕开 `hf_xet` 401 与公网 100 Mbps 带宽墙，顺序写 `AutoFS`，稳态 `48–54 MiB/s`，约 2–2.5 小时完成；详见 [`TROUBLESHOOTING.md`](TROUBLESHOOTING.md)）：

```bash
tmux new-session -d -s ds41-dl \
  'bash /root/autodl-fs/sybil-ds41/autodl-scripts/00_download_model.sh 2>&1 | tee -a /root/autodl-tmp/logs/download_hf_aria2.log'
```

### 常用进度监控命令

```bash
# 1. 进入 tmux 实时视图（Ctrl+B 再按 D 退出）
tmux attach -t ds41-dl

# 2. 查看已完整落盘的分片数（不含正在写入的 .aria2 文件）与总大小
/root/miniconda3/bin/python3 - <<'PYEOF'
import pathlib
d = pathlib.Path('/root/autodl-fs/models/DeepSeek-V4.1-Flash-1017')
done = [p for p in d.glob('*.safetensors') if not pathlib.Path(str(p)+'.aria2').exists()]
inprog = [p.name for p in d.glob('*.safetensors') if pathlib.Path(str(p)+'.aria2').exists()]
print(f'Completed: {len(done)}/48 ({sum(p.stat().st_size for p in done)/1073741824:.2f} GiB) | Active: {inprog}')
PYEOF

# 3. 巡检三盘健康状态
df -h / /root/autodl-tmp /root/autodl-fs
```

---

## 5. 阶段一验收门禁（释放 CPU 实例前必须全部通过）

下载完成后 `00_download_model.sh` 会自动运行 [`00_verify_model.sh`](../autodl-scripts/00_verify_model.sh)。释放实例前强烈建议补跑一次全量 SHA256/Git-blob 校验：

```bash
source /etc/network_turbo
VERIFY_HASH=1 bash /root/autodl-fs/sybil-ds41/autodl-scripts/00_verify_model.sh
```

验收清单：
- [ ] 脚本退出码为 `0`
- [ ] 模型目录大小约 **`475.26 GiB`**
- [ ] 零 `*.incomplete` 与零 `*.aria2` 残留文件
- [ ] `48 / 48` 个 `.safetensors` 分片与 `model.safetensors.index.json` 完全一致
- [ ] 全量 `83 / 83` 文件大小与 SHA256/Git-blob 校验通过（`VERIFY_HASH=1`）
- [ ] 系统盘 `/` 使用率 `< 80%`
- [ ] `/root/autodl-fs/sybil-ds41/autodl-scripts/` 内阶段二脚本已就绪
