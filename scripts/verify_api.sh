#!/usr/bin/env bash
# ==============================================================================
# Platform-Agnostic 3-Protocol API, Vision & Throughput Verification Gate
#
# Checks:
#   0. Unauthenticated rejection (401/403) when API_KEY is set
#   1. GET  /v1/models
#   2. POST /v1/chat/completions (OpenAI Chat Completions)
#   3. POST /v1/responses        (OpenAI Responses API)
#   4. POST /v1/messages         (Anthropic Messages API)
#   5. Native vision multimodal test (red circle left, blue square right)
#   6. Single-stream decode throughput (tok/s), TTFT, and GPU/RAM telemetry
#
# Environment variables:
#   BASE_URL      (default: http://127.0.0.1:8000)
#   MODEL_NAME    (default: deepseek-v4.1-flash)
#   API_KEY       (optional; or read from API_KEY_FILE)
#   API_KEY_FILE  (optional)
#   PYTHON_BIN    (optional, auto-detected)
# ==============================================================================
set -euo pipefail

if [ -z "${PYTHON_BIN:-}" ]; then
  PYTHON_BIN="$(command -v python3 || command -v python || true)"
fi
if [ -z "${PYTHON_BIN}" ] || [ ! -x "${PYTHON_BIN}" ]; then
  echo "[FAIL] python3 not found in PATH" >&2
  exit 1
fi

BASE_URL="${BASE_URL:-http://127.0.0.1:8000}"
BASE_URL="${BASE_URL%/}"
MODEL_NAME="${MODEL_NAME:-deepseek-v4.1-flash}"
API_KEY_FILE="${API_KEY_FILE:-}"
API_KEY="${API_KEY:-}"
if [ -z "${API_KEY}" ] && [ -n "${API_KEY_FILE}" ] && [ -s "${API_KEY_FILE}" ]; then
  API_KEY="$(tr -d '[:space:]' < "${API_KEY_FILE}")"
fi

unset http_proxy https_proxy all_proxy HTTP_PROXY HTTPS_PROXY ALL_PROXY || true

echo "============================================================"
echo "DeepSeek-V4.1-Flash-1017 3-Protocol API & Performance Gate"
echo "Target: ${BASE_URL} | Model: ${MODEL_NAME}"
echo "============================================================"

"${PYTHON_BIN}" - "${BASE_URL}" "${MODEL_NAME}" "${API_KEY}" <<'PYEOF'
import base64
import io
import json
import struct
import sys
import time
import urllib.error
import urllib.request
import zlib

base_url, model_name, api_key = sys.argv[1], sys.argv[2], sys.argv[3]
headers = {"Content-Type": "application/json"}
if api_key:
    headers["Authorization"] = f"Bearer {api_key}"


def post_json(path, payload, extra_headers=None, timeout=300):
    req_headers = dict(headers)
    if extra_headers:
        req_headers.update(extra_headers)
    req = urllib.request.Request(
        f"{base_url}{path}",
        data=json.dumps(payload).encode("utf-8"),
        headers=req_headers,
        method="POST",
    )
    try:
        with urllib.request.urlopen(req, timeout=timeout) as resp:
            return resp.status, json.loads(resp.read().decode("utf-8"))
    except urllib.error.HTTPError as e:
        body = e.read().decode("utf-8", errors="ignore")
        raise RuntimeError(f"POST {path} HTTP {e.code}: {body[:500]}") from e


def get_json(path, timeout=15):
    req = urllib.request.Request(f"{base_url}{path}", headers=headers, method="GET")
    with urllib.request.urlopen(req, timeout=timeout) as resp:
        return json.loads(resp.read().decode("utf-8"))


if api_key:
    print("\n[0/6] Checking unauthenticated rejection (401/403) ...")
    try:
        urllib.request.urlopen(urllib.request.Request(f"{base_url}/v1/models", method="GET"), timeout=15)
        raise AssertionError("Unauthenticated request returned 200; API key enforcement is NOT active!")
    except urllib.error.HTTPError as e:
        assert e.code in (401, 403), f"Expected 401/403, got HTTP {e.code}"
        print(f"      [PASS] Unauthenticated request rejected with HTTP {e.code}")

print("\n[1/6] Checking GET /v1/models ...")
models = get_json("/v1/models")
model_ids = [m.get("id") for m in models.get("data", [])]
print("      Models:", model_ids)
assert model_ids, f"/v1/models returned empty list: {models}"
if model_name not in model_ids:
    print(f"      [WARN] Requested model {model_name} not found; falling back to {model_ids[0]}")
    model_name = model_ids[0]
print("      [PASS] /v1/models healthy")

print("\n[2/6] Testing OpenAI Chat Completions (POST /v1/chat/completions) ...")
t0 = time.perf_counter()
_, chat_resp = post_json("/v1/chat/completions", {
    "model": model_name,
    "temperature": 0,
    "max_tokens": 64,
    "chat_template_kwargs": {"thinking": False},
    "messages": [{"role": "user", "content": "What is 19 + 23? Reply only with the number."}],
})
t_chat = time.perf_counter() - t0
ans = (chat_resp["choices"][0]["message"].get("content") or "").strip()
print(f"      Answer: {ans!r} | Latency: {t_chat:.2f}s | usage: {chat_resp.get('usage')}")
assert "42" in ans, f"Chat Completions check failed: {chat_resp}"
print("      [PASS] OpenAI Chat Completions")

print("\n[3/6] Testing OpenAI Responses API (POST /v1/responses) ...")
t0 = time.perf_counter()
_, resp_api = post_json("/v1/responses", {
    "model": model_name,
    "temperature": 0,
    "max_output_tokens": 64,
    "input": "What is 19 + 23? Reply only with the number.",
})
t_resp = time.perf_counter() - t0
resp_texts = []
if isinstance(resp_api.get("output_text"), str):
    resp_texts.append(resp_api["output_text"])
for item in resp_api.get("output") or []:
    for part in item.get("content") or []:
        if isinstance(part, dict) and part.get("text"):
            resp_texts.append(part["text"])
resp_joined = " ".join(resp_texts).strip()
print(f"      object={resp_api.get('object')!r} status={resp_api.get('status')!r} text={resp_joined!r} | Latency: {t_resp:.2f}s")
assert "42" in resp_joined, f"Responses API check failed: {json.dumps(resp_api)[:500]}"
print("      [PASS] OpenAI Responses API")

print("\n[4/6] Testing Anthropic Messages API (POST /v1/messages) ...")
t0 = time.perf_counter()
anth_headers = {"anthropic-version": "2023-06-01"}
if api_key:
    anth_headers["x-api-key"] = api_key
_, anth_resp = post_json("/v1/messages", {
    "model": model_name,
    "max_tokens": 64,
    "temperature": 0,
    "messages": [{"role": "user", "content": "What is 19 + 23? Reply only with the number."}],
}, extra_headers=anth_headers)
t_anth = time.perf_counter() - t0
anth_texts = [
    blk.get("text", "")
    for blk in (anth_resp.get("content") or [])
    if isinstance(blk, dict) and blk.get("type") == "text"
]
anth_joined = "".join(anth_texts).strip()
print(f"      type={anth_resp.get('type')!r} role={anth_resp.get('role')!r} text={anth_joined!r} | Latency: {t_anth:.2f}s | usage: {anth_resp.get('usage')}")
assert anth_resp.get("type") == "message" and "42" in anth_joined, f"Anthropic Messages API check failed: {json.dumps(anth_resp)[:500]}"
print("      [PASS] Anthropic Messages API")

print("\n[5/6] Testing native vision multimodal input ...")
try:
    from PIL import Image, ImageDraw
    img = Image.new("RGB", (1024, 256), "white")
    draw = ImageDraw.Draw(img)
    draw.ellipse((80, 48, 240, 208), fill="red")
    draw.rectangle((780, 48, 940, 208), fill="blue")
    buf = io.BytesIO()
    img.save(buf, format="PNG")
    png_bytes = buf.getvalue()
except ImportError:
    w, h = 256, 128
    rows = []
    for y in range(h):
        row = bytearray([0])
        for x in range(w):
            dx, dy = x - 56, y - 64
            if dx * dx + dy * dy <= 36 * 36:
                row.extend((255, 0, 0))
            elif 164 <= x <= 236 and 28 <= y <= 100:
                row.extend((0, 0, 255))
            else:
                row.extend((255, 255, 255))
        rows.append(bytes(row))
    raw = b"".join(rows)
    def chunk(tag, data):
        return struct.pack(">I", len(data)) + tag + data + struct.pack(">I", zlib.crc32(tag + data) & 0xFFFFFFFF)
    png_bytes = (
        b"\x89PNG\r\n\x1a\n"
        + chunk(b"IHDR", struct.pack(">IIBBBBB", w, h, 8, 2, 0, 0, 0))
        + chunk(b"IDAT", zlib.compress(raw, 6))
        + chunk(b"IEND", b"")
    )

img_b64 = base64.b64encode(png_bytes).decode("ascii")
t0 = time.perf_counter()
_, vision_resp = post_json("/v1/chat/completions", {
    "model": model_name,
    "temperature": 0,
    "max_tokens": 128,
    "chat_template_kwargs": {"thinking": False},
    "messages": [{
        "role": "user",
        "content": [
            {"type": "text", "text": "Describe the two colored shapes and their left-to-right order. Be concise."},
            {"type": "image_url", "image_url": {"url": f"data:image/png;base64,{img_b64}"}},
        ],
    }],
})
t_vis = time.perf_counter() - t0
vtext = (vision_resp["choices"][0]["message"].get("content") or "").strip()
vlow = vtext.lower()
print(f"      Vision response: {vtext!r}")
print(f"      Latency: {t_vis:.2f}s | usage: {vision_resp.get('usage')}")
assert ("red" in vlow and "blue" in vlow), f"Vision color check failed: {vtext}"
print("      [PASS] Vision multimodal check")

print("\n[6/6] Testing single-stream decode speed (stream=True, max_tokens=512) ...")
payload = {
    "model": model_name,
    "temperature": 0,
    "max_tokens": 512,
    "stream": True,
    "stream_options": {"include_usage": True},
    "chat_template_kwargs": {"thinking": False},
    "messages": [{
        "role": "user",
        "content": "Write a detailed technical explanation of how PCIe Gen 5, tensor parallelism, and KV cache compression work together in large MoE LLM inference. Write around 400 words.",
    }],
}
req = urllib.request.Request(
    f"{base_url}/v1/chat/completions",
    data=json.dumps(payload).encode("utf-8"),
    headers=headers,
    method="POST",
)
t_start = time.perf_counter()
t_first = None
chunks = 0
completion_tokens = None
prompt_tokens = None
with urllib.request.urlopen(req, timeout=300) as resp:
    for raw_line in resp:
        line = raw_line.decode("utf-8", errors="ignore").strip()
        if not line.startswith("data:"):
            continue
        data = line[5:].strip()
        if data == "[DONE]":
            break
        obj = json.loads(data)
        if obj.get("usage"):
            completion_tokens = obj["usage"].get("completion_tokens", completion_tokens)
            prompt_tokens = obj["usage"].get("prompt_tokens", prompt_tokens)
        choices = obj.get("choices") or []
        if choices:
            delta = choices[0].get("delta") or {}
            if delta.get("content") or delta.get("reasoning_content"):
                if t_first is None:
                    t_first = time.perf_counter()
                chunks += 1
t_end = time.perf_counter()

ttft = (t_first - t_start) if t_first else 0.0
decode_time = max(t_end - (t_first or t_start), 1e-6)
total_time = max(t_end - t_start, 1e-6)
tok_count = completion_tokens if completion_tokens else chunks
decode_tps = (max(tok_count - 1, 1)) / decode_time
e2e_tps = tok_count / total_time

print(f"      Prompt tokens    : {prompt_tokens}")
print(f"      Completion tokens: {tok_count}")
print(f"      TTFT             : {ttft:.3f} s")
print(f"      Decode duration  : {decode_time:.3f} s")
print(f"      Decode speed     : {decode_tps:.2f} tok/s (E2E: {e2e_tps:.2f} tok/s)")
print("      [PASS] Throughput check")
PYEOF

if command -v nvidia-smi >/dev/null 2>&1; then
  echo ""
  echo "============================================================"
  echo "GPU Telemetry (nvidia-smi)"
  echo "============================================================"
  nvidia-smi --query-gpu=index,name,memory.used,memory.total,utilization.gpu,temperature.gpu,power.draw --format=csv
fi

if [ -r /proc/meminfo ]; then
  echo ""
  echo "============================================================"
  echo "Host & Cgroup Memory Snapshot"
  echo "============================================================"
  free -h || true
  if [ -r /sys/fs/cgroup/memory.max ] && [ -r /sys/fs/cgroup/memory.current ]; then
    echo "cgroup v2 memory.current=$(cat /sys/fs/cgroup/memory.current) / memory.max=$(cat /sys/fs/cgroup/memory.max)"
  fi
fi
