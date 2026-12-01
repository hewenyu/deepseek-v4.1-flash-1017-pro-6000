#!/usr/bin/env bash
# ==============================================================================
# High-Speed Model Downloader for Overseas GPU Clouds (Lium.io / RunPod / Docker)
#
# - Pinned Repo    : deepseek-ai/DeepSeek-V4.1-Flash-1017
# - Pinned Revision: 1bae0e1088993b9b82de08f59de5be5a34e42170 (475.26 GiB, 48 shards)
# - Primary Engine : hf_xet with HF_XET_HIGH_PERFORMANCE=1 (saturates 2.5-10 Gbps)
# - Fallback Engine: aria2c multi-stream LFS download (resumable, --file-allocation=falloc)
#
# Environment variables:
#   MODEL_DIR      (default: /workspace/models/DeepSeek-V4.1-Flash-1017)
#   HF_HOME        (default: /workspace/cache/hf_home)
#   HF_TOKEN       (recommended free read token to avoid anonymous rate limits)
#   DOWNLOAD_MODE  (default: auto -> tries hf_xet, falls back to aria2; or force hf_xet / aria2)
#   ARIA2_JOBS     (default: 4)
#   ARIA2_SPLITS   (default: 16)
#   VERIFY_HASH    (default: 0; set 1 for full SHA256 verification after download)
# ==============================================================================
set -euo pipefail

# Ensure SGLang venv & CUDA paths are active even under non-login SSH (e.g. `lium exec`)
[ -f /etc/profile.d/dsv41_runtime.sh ] && source /etc/profile.d/dsv41_runtime.sh
export PATH="/opt/sglang/bin:/usr/local/cuda/bin:${PATH}"

REPO="${REPO:-deepseek-ai/DeepSeek-V4.1-Flash-1017}"
REVISION="${REVISION:-1bae0e1088993b9b82de08f59de5be5a34e42170}"
MODEL_DIR="${MODEL_DIR:-/workspace/models/DeepSeek-V4.1-Flash-1017}"
WORK_DIR="${WORK_DIR:-/workspace/cache}"
DOWNLOAD_MODE="${DOWNLOAD_MODE:-auto}"
ARIA2_JOBS="${ARIA2_JOBS:-4}"
ARIA2_SPLITS="${ARIA2_SPLITS:-16}"
MAX_ROUNDS="${MAX_ROUNDS:-50}"
VERIFY_HASH="${VERIFY_HASH:-0}"

export HF_HOME="${HF_HOME:-${WORK_DIR}/hf_home}"
export HUGGINGFACE_HUB_CACHE="${HUGGINGFACE_HUB_CACHE:-${HF_HOME}/hub}"
export HF_XET_CACHE="${HF_XET_CACHE:-${HF_HOME}/xet}"
export HF_XET_HIGH_PERFORMANCE="${HF_XET_HIGH_PERFORMANCE:-1}"

PY_BIN="${PYTHON_BIN:-$(command -v python3)}"
HF_CLI="$(command -v hf || command -v huggingface-cli || true)"

mkdir -p "${MODEL_DIR}" "${HF_HOME}" "${WORK_DIR}/tmp"

echo "============================================================"
echo "DeepSeek-V4.1-Flash-1017 High-Speed Downloader"
echo "Repo      : ${REPO} @ ${REVISION}"
echo "Target Dir: ${MODEL_DIR}"
echo "Mode      : ${DOWNLOAD_MODE} | HF_XET_HIGH_PERFORMANCE=${HF_XET_HIGH_PERFORMANCE}"
echo "============================================================"
df -h "${MODEL_DIR}"

run_hf_xet() {
  echo "[INFO] Starting hf_xet high-performance download ..."
  if [ -n "${HF_CLI}" ] && [ -x "${HF_CLI}" ]; then
    "${HF_CLI}" download "${REPO}" \
      --revision "${REVISION}" \
      --local-dir "${MODEL_DIR}"
  else
    "${PY_BIN}" - "${REPO}" "${REVISION}" "${MODEL_DIR}" <<'PYEOF'
import sys
from huggingface_hub import snapshot_download
snapshot_download(
    repo_id=sys.argv[1],
    revision=sys.argv[2],
    local_dir=sys.argv[3],
    max_workers=16,
)
PYEOF
  fi
}

run_aria2() {
  local manifest_json="${WORK_DIR}/tmp/hf_tree_${REVISION}.json"
  local aria_list="${WORK_DIR}/tmp/aria2_urls.txt"
  local endpoint="${HF_ENDPOINT:-https://huggingface.co}"
  endpoint="${endpoint%/}"

  echo "[INFO] Fetching pinned file manifest for aria2c fallback ..."
  "${PY_BIN}" - "${REPO}" "${REVISION}" "${manifest_json}" <<'PYEOF'
import json, os, sys
from huggingface_hub import HfApi
from huggingface_hub.hf_api import RepoFile

repo, rev, out_path = sys.argv[1], sys.argv[2], sys.argv[3]
api = HfApi(token=os.environ.get("HF_TOKEN") or None)
entries = []
for item in api.list_repo_tree(repo, revision=rev, recursive=True):
    if isinstance(item, RepoFile):
        entries.append({
            "path": item.path,
            "size": item.size,
            "sha256": item.lfs.sha256 if item.lfs else None,
        })
with open(out_path, "w", encoding="utf-8") as f:
    json.dump({"repo": repo, "revision": rev, "files": entries}, f, indent=2)
print(f"[INFO] Manifest: {len(entries)} files, {sum(e['size'] for e in entries)/1073741824:.2f} GiB")
PYEOF

  local round=1
  while [ "${round}" -le "${MAX_ROUNDS}" ]; do
    local remaining
    remaining=$("${PY_BIN}" - "${manifest_json}" "${MODEL_DIR}" "${aria_list}" "${endpoint}" <<'PYEOF'
import json, pathlib, sys, urllib.parse

meta = json.load(open(sys.argv[1], encoding="utf-8"))
local_dir = pathlib.Path(sys.argv[2])
aria_list = pathlib.Path(sys.argv[3])
endpoint = sys.argv[4]
repo, rev = meta["repo"], meta["revision"]

todo = 0
lines = []
for f in sorted(meta["files"], key=lambda x: (x["size"], x["path"])):
    rel, size = f["path"], f["size"]
    dest = local_dir / rel
    ctrl = pathlib.Path(str(dest) + ".aria2")
    if dest.exists() and not ctrl.exists() and dest.stat().st_size == size:
        continue
    if dest.exists() and not ctrl.exists() and dest.stat().st_size != size:
        dest.unlink()
    dest.parent.mkdir(parents=True, exist_ok=True)
    enc = urllib.parse.quote(rel, safe="/")
    lines.append(f"{endpoint}/{repo}/resolve/{rev}/{enc}")
    lines.append(f"  dir={dest.parent}")
    lines.append(f"  out={dest.name}")
    todo += 1

aria_list.write_text("\n".join(lines) + ("\n" if lines else ""), encoding="utf-8")
print(todo)
PYEOF
)
    if [ "${remaining}" = "0" ]; then
      echo "[INFO] All files downloaded via aria2c!"
      return 0
    fi
    echo "[INFO] aria2c round ${round}/${MAX_ROUNDS}: ${remaining} files remaining (j=${ARIA2_JOBS}, s=${ARIA2_SPLITS})..."
    local hdr_args=()
    if [ -n "${HF_TOKEN:-}" ]; then
      hdr_args+=(--header="Authorization: Bearer ${HF_TOKEN}")
    fi
    aria2c \
      --input-file="${aria_list}" \
      --continue=true \
      --auto-file-renaming=false \
      --allow-overwrite=true \
      --file-allocation=falloc \
      --max-concurrent-downloads="${ARIA2_JOBS}" \
      --max-connection-per-server="${ARIA2_SPLITS}" \
      --split="${ARIA2_SPLITS}" \
      --min-split-size=16M \
      --retry-wait=5 \
      --max-tries=5 \
      --timeout=60 \
      --connect-timeout=30 \
      --summary-interval=30 \
      --console-log-level=notice \
      "${hdr_args[@]}" || true
    round=$((round + 1))
  done
  echo "[FAIL] aria2c did not finish within ${MAX_ROUNDS} rounds." >&2
  return 1
}

case "${DOWNLOAD_MODE}" in
  hf_xet)
    run_hf_xet
    ;;
  aria2)
    run_aria2
    ;;
  auto)
    if ! run_hf_xet; then
      echo "[WARN] hf_xet download failed; falling back to aria2c multi-stream LFS ..."
      run_aria2
    fi
    ;;
  *)
    echo "[FAIL] Unknown DOWNLOAD_MODE: ${DOWNLOAD_MODE} (expected: auto | hf_xet | aria2)" >&2
    exit 1
    ;;
esac

echo "[INFO] Running model integrity verification ..."
MODEL_DIR="${MODEL_DIR}" VERIFY_HASH="${VERIFY_HASH}" bash /opt/dsv41/scripts/verify_model.sh
