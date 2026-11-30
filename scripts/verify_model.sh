#!/usr/bin/env bash
# ==============================================================================
# Platform-Agnostic Model Integrity Verifier for DeepSeek-V4.1-Flash-1017
#
# Environment variables:
#   MODEL_DIR    (required or default: ./models/DeepSeek-V4.1-Flash-1017)
#   VERIFY_HASH  (optional, default: 0; set 1 for full SHA256/Git-blob check)
#   HF_ENDPOINT  (optional, default: https://huggingface.co)
#   HF_TOKEN     (optional, Bearer token for HuggingFace API)
#   PYTHON_BIN   (optional, auto-detected)
# ==============================================================================
set -euo pipefail

MODEL_DIR="${MODEL_DIR:-${1:-./models/DeepSeek-V4.1-Flash-1017}}"
REPO="${REPO:-deepseek-ai/DeepSeek-V4.1-Flash-1017}"
REVISION="${REVISION:-1bae0e1088993b9b82de08f59de5be5a34e42170}"
VERIFY_HASH="${VERIFY_HASH:-0}"

if [ -z "${PYTHON_BIN:-}" ]; then
  PYTHON_BIN="$(command -v python3 || command -v python || true)"
fi
if [ -z "${PYTHON_BIN}" ] || [ ! -x "${PYTHON_BIN}" ]; then
  echo "[FAIL] python3 not found in PATH" >&2
  exit 1
fi

echo "============================================================"
echo "DeepSeek-V4.1-Flash-1017 Model Integrity Verification"
echo "Directory : ${MODEL_DIR}"
echo "Revision  : ${REVISION}"
echo "Hash Check: ${VERIFY_HASH}"
echo "============================================================"

if [ ! -d "${MODEL_DIR}" ]; then
  echo "[FAIL] Model directory does not exist: ${MODEL_DIR}" >&2
  exit 1
fi

echo "--- [1/3] Directory size ---"
du -sh "${MODEL_DIR}"
TOTAL_BYTES=$(du -sb "${MODEL_DIR}" 2>/dev/null | awk '{print $1}' || "${PYTHON_BIN}" -c "import pathlib, sys; print(sum(p.stat().st_size for p in pathlib.Path(sys.argv[1]).rglob('*') if p.is_file()))" "${MODEL_DIR}")
TOTAL_GIB=$(awk "BEGIN {printf \"%.2f\", ${TOTAL_BYTES}/1073741824}")
echo "Exact size: ${TOTAL_GIB} GiB (expected ~475.26 GiB)"

echo "--- [2/3] Incomplete / temporary file check ---"
INCOMPLETE_FILES=$(find "${MODEL_DIR}" \( -name '*.incomplete' -o -name '*.aria2' -o -name '*.tmp' \) 2>/dev/null || true)
if [ -n "${INCOMPLETE_FILES}" ]; then
  echo "[FAIL] Found incomplete/temporary files:" >&2
  echo "${INCOMPLETE_FILES}" >&2
  exit 1
fi
echo "[PASS] No .incomplete / .aria2 / .tmp files"

echo "--- [3/3] Safetensors shard & metadata verification ---"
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
assert index_path.exists(), f"Missing index file: {index_path}"

index = json.loads(index_path.read_text(encoding="utf-8"))
expected_shards = sorted(set(index["weight_map"].values()))
actual_shards = sorted(p.name for p in model_dir.glob("*.safetensors"))

print(f"Expected shards: {len(expected_shards)}")
print(f"Actual shards  : {len(actual_shards)}")

missing = sorted(set(expected_shards) - set(actual_shards))
extra = sorted(set(actual_shards) - set(expected_shards))
assert not missing, f"Missing safetensors shards ({len(missing)}): {missing[:10]}"
if extra:
    print(f"[WARN] Extra safetensors files present: {extra}")

empty_shards = [s for s in expected_shards if (model_dir / s).stat().st_size == 0]
assert not empty_shards, f"Zero-byte shards detected: {empty_shards}"

for name in ("config.json", "tokenizer.json", "tokenizer_config.json", "model.safetensors.index.json"):
    p = model_dir / name
    assert p.exists() and p.stat().st_size > 0, f"Missing or empty core file: {name}"

print("[PASS] Safetensors shard count and core metadata match!")

if verify_hash:
    print("--- [Optional] Fetching HuggingFace revision metadata for full SHA256/Git-blob check ---")
    endpoint = os.environ.get("HF_ENDPOINT", "https://huggingface.co").rstrip("/")
    url = f"{endpoint}/api/models/{repo}/revision/{revision}?blobs=true"
    headers = {}
    token = os.environ.get("HF_TOKEN") or os.environ.get("HUGGING_FACE_HUB_TOKEN")
    if token:
        headers["Authorization"] = f"Bearer {token}"
    req = urllib.request.Request(url, headers=headers)
    with urllib.request.urlopen(req, timeout=60) as resp:
        meta = json.load(resp)
    assert meta["sha"] == revision, f"Revision mismatch: {meta['sha']} != {revision}"

    def check_entry(entry):
        name = entry["rfilename"]
        path = model_dir / name
        assert path.exists(), f"Missing file: {name}"
        size = path.stat().st_size
        assert size == entry["size"], f"Size mismatch {name}: {size} != {entry['size']}"
        expected = entry["lfs"]["sha256"] if entry.get("lfs") else entry["blobId"]
        h = hashlib.sha256() if entry.get("lfs") else hashlib.sha1()
        if not entry.get("lfs"):
            h.update(f"blob {size}\0".encode())
        with path.open("rb") as f:
            while chunk := f.read(8 * 1024 * 1024):
                h.update(chunk)
        assert h.hexdigest() == expected, f"Hash mismatch {name}: {h.hexdigest()} != {expected}"
        return name

    with concurrent.futures.ThreadPoolExecutor(4) as pool:
        checked = list(pool.map(check_entry, meta["siblings"]))
    print(f"[PASS] Full size + SHA256/Git-blob verification passed for all {len(checked)} files!")
PYEOF

echo "[PASS] Model integrity verification passed!"
