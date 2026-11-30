#!/usr/bin/env bash
# ==============================================================================
# Stage 2 - Step 4: DeepSeek-V4.1-Flash-1017 服务验收脚本
# 校验项:
#   1. /v1/models 连通性
#   2. 普通对话与基础算术正确性
#   3. 视觉多模态输入（原生单图红圆/蓝方测试）
#   4. 单并发流式解码速度 (tok/s) 与 TTFT
#   5. 4 卡显存占用、主机内存占用、磁盘余量汇总
# ==============================================================================
set -euo pipefail

if [ -f /root/autodl-tmp/env_stage2.sh ]; then
  source /root/autodl-tmp/env_stage2.sh
fi

VENV_DIR="${VENV_DIR:-/root/autodl-tmp/venv}"
PYTHON_BIN="${VENV_DIR}/bin/python"
[ -x "${PYTHON_BIN}" ] || PYTHON_BIN="$(command -v python3)"

BASE_URL="${BASE_URL:-http://127.0.0.1:8000}"
MODEL_NAME="${MODEL_NAME:-deepseek-v4.1-flash}"
API_KEY="${API_KEY:-}"

unset http_proxy https_proxy all_proxy HTTP_PROXY HTTPS_PROXY ALL_PROXY || true

echo "============================================================"
echo "DeepSeek-V4.1-Flash-1017 API 与性能验收"
echo "Target: ${BASE_URL} | Model: ${MODEL_NAME}"
echo "============================================================"

"${PYTHON_BIN}" - "${BASE_URL}" "${MODEL_NAME}" "${API_KEY}" <<'PYEOF'
import base64
import io
import json
import sys
import time
import urllib.request
import zlib
import struct

base_url, model_name, api_key = sys.argv[1], sys.argv[2], sys.argv[3]
headers = {"Content-Type": "application/json"}
if api_key:
    headers["Authorization"] = f"Bearer {api_key}"


def post_json(path, payload, timeout=300):
    req = urllib.request.Request(
        f"{base_url}{path}",
        data=json.dumps(payload).encode("utf-8"),
        headers=headers,
        method="POST",
    )
    with urllib.request.urlopen(req, timeout=timeout) as resp:
        return json.loads(resp.read().decode("utf-8"))


def get_json(path, timeout=15):
    req = urllib.request.Request(f"{base_url}{path}", headers=headers, method="GET")
    with urllib.request.urlopen(req, timeout=timeout) as resp:
        return json.loads(resp.read().decode("utf-8"))


# 1. /v1/models
print("\n[1/4] 检查 /v1/models ...")
models = get_json("/v1/models")
model_ids = [m.get("id") for m in models.get("data", [])]
print("      返回模型列表:", model_ids)
assert model_ids, f"/v1/models 返回为空: {models}"
if model_name not in model_ids:
    print(f"      [WARN] 预期模型名 {model_name} 不在列表中，改用 {model_ids[0]}")
    model_name = model_ids[0]
print("      [PASS] /v1/models 连通正常")

# 2. 普通对话 & 精确算术校验
print("\n[2/4] 普通对话测试 (19 + 23 = 42) ...")
t0 = time.perf_counter()
chat_resp = post_json("/v1/chat/completions", {
    "model": model_name,
    "temperature": 0,
    "max_tokens": 64,
    "chat_template_kwargs": {"thinking": False},
    "messages": [{"role": "user", "content": "What is 19 + 23? Reply only with the number."}],
})
t_chat = time.perf_counter() - t0
ans = (chat_resp["choices"][0]["message"].get("content") or "").strip()
print(f"      回答: {ans!r} | 耗时: {t_chat:.2f}s | usage: {chat_resp.get('usage')}")
assert "42" in ans, f"普通对话算术校验失败: {chat_resp}"
print("      [PASS] 普通对话正常")

# 3. 视觉多模态测试 (左侧红圆 + 右侧蓝方)
print("\n[3/4] 视觉多模态输入测试 ...")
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
    # 纯标准库回退生成 256x128 左红右蓝 PNG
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
vision_resp = post_json("/v1/chat/completions", {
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
print(f"      视觉回答: {vtext!r}")
print(f"      耗时: {t_vis:.2f}s | usage: {vision_resp.get('usage')}")
assert ("red" in vlow and "blue" in vlow), f"视觉颜色识别未通过: {vtext}"
print("      [PASS] 视觉多模态测试通过")

# 4. 单并发流式解码测速 (生成 512 tokens)
print("\n[4/4] 单并发解码速度测试 (stream=True, max_tokens=512) ...")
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
print(f"      单并发解码速度    : {decode_tps:.2f} tok/s (端到端: {e2e_tps:.2f} tok/s)")
print("      [PASS] 单并发测速完成")
PYEOF

echo ""
echo "============================================================"
echo "4 卡显存占用 (nvidia-smi)"
echo "============================================================"
nvidia-smi --query-gpu=index,name,memory.used,memory.total,utilization.gpu,temperature.gpu,power.draw --format=csv

echo ""
echo "============================================================"
echo "主机内存与锁页内存占用"
echo "============================================================"
free -h
grep -E "MemTotal|MemAvailable|Active:|Mlocked:|SwapTotal|SwapFree" /proc/meminfo

echo ""
echo "============================================================"
echo "磁盘使用率检查"
echo "============================================================"
df -h / /root/autodl-tmp /root/autodl-fs /dev/shm
