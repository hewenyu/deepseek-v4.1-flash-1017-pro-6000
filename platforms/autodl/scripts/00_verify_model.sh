#!/usr/bin/env bash
# ==============================================================================
# Stage 1 - Step 5: 模型权重完整性验收脚本
# 校验项:
#   1. 目录总大小（约 475 GiB / 510 GB）
#   2. 无 .incomplete 残留文件
#   3. .safetensors 实际文件数与 model.safetensors.index.json 一致
#   4. 系统盘 / 使用率 < 80%
#   5. 可选开启 VERIFY_HASH=1 进行全量文件大小与 SHA256/Git-blob 校验（对标 boot.py）
# ==============================================================================
set -euo pipefail

MODEL_DIR="${MODEL_DIR:-/root/autodl-fs/models/DeepSeek-V4.1-Flash-1017}"
REPO="deepseek-ai/DeepSeek-V4.1-Flash-1017"
REVISION="1bae0e1088993b9b82de08f59de5be5a34e42170"
VERIFY_HASH="${VERIFY_HASH:-0}"

PYTHON_BIN="/root/autodl-tmp/dl-venv/bin/python"
[ -x "${PYTHON_BIN}" ] || PYTHON_BIN="$(command -v python3 || echo /root/miniconda3/bin/python3)"

echo "============================================================"
echo "DeepSeek-V4.1-Flash-1017 完整性验收"
echo "目录: ${MODEL_DIR}"
echo "============================================================"

if [ ! -d "${MODEL_DIR}" ]; then
  echo "[FAIL] 模型目录不存在: ${MODEL_DIR}" >&2
  exit 1
fi

echo "--- [1/4] 目录总大小 ---"
du -sh "${MODEL_DIR}"
TOTAL_BYTES=$(du -sb "${MODEL_DIR}" | awk '{print $1}')
TOTAL_GIB=$(awk "BEGIN {printf \"%.2f\", ${TOTAL_BYTES}/1073741824}")
echo "精确大小: ${TOTAL_GIB} GiB (目标约 475 GiB)"

echo "--- [2/4] 检查 .incomplete / .aria2 残留文件 ---"
INCOMPLETE_FILES=$(find "${MODEL_DIR}" \( -name '*.incomplete' -o -name '*.aria2' \) 2>/dev/null || true)
if [ -n "${INCOMPLETE_FILES}" ]; then
  echo "[FAIL] 发现未完成的 .incomplete / .aria2 残留文件:" >&2
  echo "${INCOMPLETE_FILES}" >&2
  exit 1
else
  echo "[PASS] 无 .incomplete / .aria2 残留文件"
fi

echo "--- [3/4] 校验 .safetensors 数量与 model.safetensors.index.json ---"
"${PYTHON_BIN}" - "${MODEL_DIR}" "${REPO}" "${REVISION}" "${VERIFY_HASH}" <<'PYEOF'
import concurrent.futures
import hashlib
import json
import os
import pathlib
import sys
import urllib.request

model_dir = pathlib.Path(sys.argv[1])
repo, revision, verify_hash = sys.argv[2], sys.argv[3], sys.argv[4] == "1"

index_path = model_dir / "model.safetensors.index.json"
assert index_path.exists(), f"缺少索引文件: {index_path}"

index = json.loads(index_path.read_text())
weight_map = index["weight_map"]
expected_shards = sorted(set(weight_map.values()))
actual_shards = sorted(p.name for p in model_dir.glob("*.safetensors"))

print(f"索引声明分片数: {len(expected_shards)}")
print(f"实际存在分片数: {len(actual_shards)}")

missing = sorted(set(expected_shards) - set(actual_shards))
extra = sorted(set(actual_shards) - set(expected_shards))
assert not missing, f"缺失 safetensors 分片 ({len(missing)}): {missing[:10]}"
if extra:
    print(f"[WARN] 存在额外 safetensors 文件: {extra}")

empty_shards = [s for s in expected_shards if (model_dir / s).stat().st_size == 0]
assert not empty_shards, f"存在 0 字节分片: {empty_shards}"

# 检查核心配置文件是否存在
required_meta = ["config.json", "tokenizer.json", "tokenizer_config.json", "model.safetensors.index.json"]
for name in required_meta:
    p = model_dir / name
    assert p.exists() and p.stat().st_size > 0, f"缺少或损坏核心文件: {name}"

print("[PASS] .safetensors 分片数量及核心配置文件校验一致！")

if verify_hash:
    print("--- [可选] 正在拉取 HuggingFace revision 元数据并执行全量大小 + SHA256 校验 ---")
    endpoint = os.environ.get("HF_ENDPOINT", "https://huggingface.co").rstrip("/")
    url = f"{endpoint}/api/models/{repo}/revision/{revision}?blobs=true"
    with urllib.request.urlopen(url, timeout=60) as resp:
        meta = json.load(resp)
    assert meta["sha"] == revision, f"revision mismatch: {meta['sha']} != {revision}"

    def check_entry(entry):
        name = entry["rfilename"]
        path = model_dir / name
        assert path.exists(), f"缺失文件: {name}"
        size = path.stat().st_size
        assert size == entry["size"], f"大小不匹配 {name}: {size} != {entry['size']}"
        expected = entry["lfs"]["sha256"] if entry.get("lfs") else entry["blobId"]
        h = hashlib.sha256() if entry.get("lfs") else hashlib.sha1()
        if not entry.get("lfs"):
            h.update(f"blob {size}\0".encode())
        with path.open("rb") as f:
            while chunk := f.read(8 * 1024 * 1024):
                h.update(chunk)
        assert h.hexdigest() == expected, f"哈希不匹配 {name}: {h.hexdigest()} != {expected}"
        return name

    with concurrent.futures.ThreadPoolExecutor(4) as pool:
        checked = list(pool.map(check_entry, meta["siblings"]))
    print(f"[PASS] 全量 {len(checked)} 个文件大小与 SHA256/Git-blob 校验全部通过！")
PYEOF

echo "--- [4/4] 系统盘与共享盘使用率检查 ---"
df -h / /root/autodl-tmp /root/autodl-fs
ROOT_PCT=$(df -P / | awk 'NR==2 {gsub("%",""); print $5}')
echo "系统盘 / 使用率: ${ROOT_PCT}% (要求 < 80%)"
if [ "${ROOT_PCT}" -ge 80 ]; then
  echo "[FAIL] 系统盘使用率 >= 80%！" >&2
  exit 1
fi
echo "[PASS] 阶段一模型完整性与磁盘健康验收全部通过！"
