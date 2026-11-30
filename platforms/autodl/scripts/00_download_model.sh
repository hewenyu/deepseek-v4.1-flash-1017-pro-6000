#!/usr/bin/env bash
# ==============================================================================
# Stage 1 - Step 4: 后台断点续传下载 DeepSeek-V4.1-Flash-1017 (pinned revision)
# - 精确模型: deepseek-ai/DeepSeek-V4.1-Flash-1017
# - 精确版本: 1bae0e1088993b9b82de08f59de5be5a34e42170
# - 下载路径: /root/autodl-fs/models/DeepSeek-V4.1-Flash-1017
# - 所有临时与缓存路径锁定在 /root/autodl-tmp，绝不污染 30GB 系统盘 /
# - 默认模式 (SOURCE_MODE=hf_aria2):
#     通过 AutoDL network_turbo 代理直拉 HF pinned revision 的标准 LFS 链接，
#     彻底绕开无 Token 下 xethub.hf.co 401 Unauthorized 问题；
#     使用 aria2c 单文件顺序下载 (-j 1 -x 8 -s 8)，对 AutoFS 温和、低并发不打爆代理，
#     自动跳过已完整文件、任意中断自动刷新签名 URL 断点续传；
#     完成后自动执行 00_verify_model.sh（含可选 SHA256 校验）。
# ==============================================================================
set -euo pipefail

[ -f /root/autodl-tmp/env_cache.sh ] && source /root/autodl-tmp/env_cache.sh

export PATH="/root/autodl-tmp/dl-venv/bin:/root/miniconda3/bin:/usr/local/sbin:/usr/local/bin:/usr/sbin:/usr/bin:/sbin:/bin:${PATH}"
export TMPDIR=/root/autodl-tmp/tmp
export TEMP=/root/autodl-tmp/tmp
export TMP=/root/autodl-tmp/tmp
export HF_HOME=/root/autodl-tmp/hf_home
export HUGGINGFACE_HUB_CACHE=/root/autodl-tmp/hf_home/hub
export HF_XET_CACHE=/root/autodl-tmp/hf_home/xet
export HF_HUB_DISABLE_XET=1
export PIP_CACHE_DIR=/root/autodl-tmp/pip_cache
export UV_CACHE_DIR=/root/autodl-tmp/uv_cache
export XDG_CACHE_HOME=/root/autodl-tmp/cache

REPO="deepseek-ai/DeepSeek-V4.1-Flash-1017"
REVISION="1bae0e1088993b9b82de08f59de5be5a34e42170"
LOCAL_DIR="${MODEL_DIR:-/root/autodl-fs/models/DeepSeek-V4.1-Flash-1017}"
SOURCE_MODE="${SOURCE_MODE:-hf_aria2}"
ARIA2_JOBS="${ARIA2_JOBS:-1}"
ARIA2_SPLITS="${ARIA2_SPLITS:-8}"
MAX_ROUNDS="${MAX_ROUNDS:-200}"
PY_BIN="/root/autodl-tmp/dl-venv/bin/python"
[ -x "${PY_BIN}" ] || PY_BIN="$(command -v python3)"
SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
VERIFY_SCRIPT="${VERIFY_SCRIPT:-${SCRIPT_DIR}/00_verify_model.sh}"

mkdir -p "${LOCAL_DIR}" /root/autodl-tmp/logs /root/autodl-tmp/tmp

build_hf_manifest_and_queue() {
  local manifest_json="/root/autodl-tmp/tmp/hf_tree_${REVISION}.json"
  local aria_list="/root/autodl-tmp/tmp/aria2_hf_urls.txt"

  if [ ! -s "${manifest_json}" ]; then
    echo "[INFO] $(date '+%F %T') 拉取 HF revision ${REVISION} 精确文件树 (含大小与 SHA256)..."
    "${PY_BIN}" - "${REPO}" "${REVISION}" "${manifest_json}" <<'PYEOF'
import json, sys
from huggingface_hub import HfApi
from huggingface_hub.hf_api import RepoFile

repo, rev, out_path = sys.argv[1], sys.argv[2], sys.argv[3]
api = HfApi()
entries = []
for item in api.list_repo_tree(repo, revision=rev, recursive=True):
    if isinstance(item, RepoFile):
        entries.append({
            "path": item.path,
            "size": item.size,
            "blob_id": item.blob_id,
            "sha256": item.lfs.sha256 if item.lfs else None,
        })
with open(out_path, "w") as f:
    json.dump({"repo": repo, "revision": rev, "files": entries}, f, indent=2)
print(f"[INFO] 已获取 HF 文件清单: {len(entries)} 个文件, 总计 {sum(e['size'] for e in entries)/1073741824:.2f} GiB")
PYEOF
  fi

  "${PY_BIN}" - "${manifest_json}" "${LOCAL_DIR}" "${aria_list}" <<'PYEOF'
import json, pathlib, sys, urllib.parse

meta = json.load(open(sys.argv[1]))
local_dir = pathlib.Path(sys.argv[2])
aria_list = pathlib.Path(sys.argv[3])
repo, rev = meta["repo"], meta["revision"]

done_cnt = 0
done_bytes = 0
todo_cnt = 0
todo_bytes = 0
lines = []

# 按文件名排序，小文件优先，大文件顺序下载
for f in sorted(meta["files"], key=lambda x: (x["size"], x["path"])):
    rel = f["path"]
    size = f["size"]
    dest = local_dir / rel
    ctrl = pathlib.Path(str(dest) + ".aria2")
    if dest.exists() and not ctrl.exists() and dest.stat().st_size == size:
        done_cnt += 1
        done_bytes += size
        continue
    # 若存在大小不符且无 .aria2 的残缺文件，直接删除重下
    if dest.exists() and not ctrl.exists() and dest.stat().st_size != size:
        dest.unlink()
    dest.parent.mkdir(parents=True, exist_ok=True)
    enc = urllib.parse.quote(rel, safe="/")
    url = f"https://huggingface.co/{repo}/resolve/{rev}/{enc}"
    lines.append(f"{url}\n  dir={dest.parent}\n  out={dest.name}\n")
    todo_cnt += 1
    todo_bytes += size

aria_list.write_text("".join(lines))
print(f"[INFO] 已完整跳过: {done_cnt}/{len(meta['files'])} 个 ({done_bytes/1073741824:.2f} GiB)")
print(f"[INFO] 本轮待下载: {todo_cnt} 个 ({todo_bytes/1073741824:.2f} GiB)")
PYEOF
}

run_hf_aria2() {
  unset HF_ENDPOINT || true
  set +u
  source /etc/network_turbo
  set -u

  # 清理旧版 hf_xet 未完成缓存碎片
  rm -rf "${LOCAL_DIR}/.cache/huggingface/download" 2>/dev/null || true

  build_hf_manifest_and_queue

  local aria_list="/root/autodl-tmp/tmp/aria2_hf_urls.txt"
  if [ ! -s "${aria_list}" ]; then
    echo "[INFO] 所有文件均已完整存在，无需继续下载！"
    return 0
  fi

  local proxy_args=()
  if [ -n "${https_proxy:-}" ]; then
    proxy_args+=(--all-proxy="${https_proxy}")
  elif [ -n "${http_proxy:-}" ]; then
    proxy_args+=(--all-proxy="${http_proxy}")
  fi

  echo "[INFO] $(date '+%F %T') 启动 aria2c + network_turbo 顺序拉取 HF LFS (并发文件=${ARIA2_JOBS}, 单文件连接=${ARIA2_SPLITS})..."
  aria2c \
    "${proxy_args[@]}" \
    -i "${aria_list}" \
    --continue=true \
    --max-concurrent-downloads="${ARIA2_JOBS}" \
    --max-connection-per-server="${ARIA2_SPLITS}" \
    --split="${ARIA2_SPLITS}" \
    --min-split-size=16M \
    --file-allocation=none \
    --auto-file-renaming=false \
    --allow-overwrite=true \
    --retry-wait=5 \
    --max-tries=10 \
    --max-file-not-found=3 \
    --timeout=30 \
    --connect-timeout=15 \
    --summary-interval=20 \
    --console-log-level=notice \
    --header="User-Agent: huggingface_hub/2.5.0"
}

echo "[INFO] $(date '+%F %T') 启动下载 ${REPO} @ ${REVISION} (SOURCE_MODE=${SOURCE_MODE})"

SUCCESS=0
for round in $(seq 1 "${MAX_ROUNDS}"); do
  echo "============================================================"
  echo "[ROUND ${round}/${MAX_ROUNDS}] $(date '+%F %T') mode=${SOURCE_MODE}"
  echo "============================================================"
  if run_hf_aria2; then
    SUCCESS=1
    break
  else
    echo "[WARN] $(date '+%F %T') 第 ${round} 轮发生连接波动/签名过期，5 秒后自动刷新 URL 断点续传..."
    sleep 5
  fi
done

if [ "${SUCCESS}" -ne 1 ]; then
  echo "[ERROR] $(date '+%F %T') 经过 ${MAX_ROUNDS} 轮重试仍未完成，请检查网络后重跑。" >&2
  exit 1
fi

echo "[INFO] $(date '+%F %T') 全部文件下载完成，清理临时缓存并执行完整性验收..."
rm -rf "${HF_XET_CACHE:?}"/* /root/autodl-tmp/tmp/aria2_hf_urls.txt "${LOCAL_DIR}/.cache" || true

if [ -x "${VERIFY_SCRIPT}" ]; then
  bash "${VERIFY_SCRIPT}"
fi

echo "[DONE] $(date '+%F %T') DeepSeek-V4.1-Flash-1017 下载与完整性验收全部通过！"
