#!/usr/bin/env bash
# ==============================================================================
# Platform-Agnostic Multi-Concurrency Benchmark for DeepSeek-V4.1-Flash-1017
#
# Environment variables:
#   BASE_URL       (default: http://127.0.0.1:8000)
#   MODEL_NAME     (default: deepseek-v4.1-flash)
#   API_KEY        (optional; or read from API_KEY_FILE)
#   API_KEY_FILE   (optional)
#   CONCURRENCIES  (default: "1 2 4 8")
#   MAX_TOKENS     (default: 512)
#   REPORT_JSON    (default: /tmp/dsv41_benchmark_report.json)
#   PYTHON_BIN     (optional, auto-detected)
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

CONCURRENCIES="${CONCURRENCIES:-1 2 4 8}"
MAX_TOKENS="${MAX_TOKENS:-512}"
REPORT_JSON="${REPORT_JSON:-/tmp/dsv41_benchmark_report.json}"

unset http_proxy https_proxy all_proxy HTTP_PROXY HTTPS_PROXY ALL_PROXY || true

echo "============================================================"
echo "DeepSeek-V4.1-Flash-1017 Concurrency Benchmark (C=${CONCURRENCIES}, max_tokens=${MAX_TOKENS})"
echo "Target: ${BASE_URL} | Model: ${MODEL_NAME}"
echo "============================================================"

"${PYTHON_BIN}" - "${BASE_URL}" "${MODEL_NAME}" "${API_KEY}" "${CONCURRENCIES}" "${MAX_TOKENS}" "${REPORT_JSON}" <<'PYEOF'
import concurrent.futures
import json
import statistics
import subprocess
import sys
import time
import urllib.request

base_url = sys.argv[1].rstrip("/")
model = sys.argv[2]
api_key = sys.argv[3]
concurrencies = [int(x) for x in sys.argv[4].split()]
max_tokens = int(sys.argv[5])
report_json = sys.argv[6]

headers = {"Content-Type": "application/json"}
if api_key:
    headers["Authorization"] = f"Bearer {api_key}"


def make_prompt(req_id: int, concurrency: int) -> str:
    filler = " ".join(
        f"item_{req_id}_{concurrency}_{i}: distributed inference systems balance prefill bandwidth and decode latency."
        for i in range(45)
    )
    return (
        f"[Request #{req_id} / C={concurrency} / ts={time.time():.6f}]\n"
        f"Context notes: {filler}\n\n"
        "Write a detailed, well-structured technical explanation of PCIe Gen 5 tensor parallelism, "
        "MoE expert routing, KV cache compression, and speculative decoding. "
        "Write continuously in clear paragraphs until you reach the length limit."
    )


def run_one(req_id: int, concurrency: int):
    payload = {
        "model": model,
        "messages": [{"role": "user", "content": make_prompt(req_id, concurrency)}],
        "max_tokens": max_tokens,
        "temperature": 0.0,
        "stream": True,
        "stream_options": {"include_usage": True},
        "chat_template_kwargs": {"thinking": False},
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
    prompt_tokens = None
    completion_tokens = None
    try:
        with urllib.request.urlopen(req, timeout=300) as resp:
            for raw in resp:
                line = raw.decode("utf-8", errors="ignore").strip()
                if not line.startswith("data:"):
                    continue
                data_s = line[5:].strip()
                if data_s == "[DONE]":
                    break
                obj = json.loads(data_s)
                usage = obj.get("usage")
                if usage:
                    prompt_tokens = usage.get("prompt_tokens", prompt_tokens)
                    completion_tokens = usage.get("completion_tokens", completion_tokens)
                choices = obj.get("choices") or []
                if choices:
                    delta = choices[0].get("delta") or {}
                    text = (delta.get("content") or "") + (delta.get("reasoning_content") or "")
                    if text:
                        if t_first is None:
                            t_first = time.perf_counter()
                        chunks += 1
        t_end = time.perf_counter()
        if t_first is None:
            return {"ok": False, "error": "no tokens received"}
        ttft = t_first - t_start
        decode_s = max(t_end - t_first, 1e-6)
        total_s = max(t_end - t_start, 1e-6)
        out_tok = completion_tokens if completion_tokens else chunks
        return {
            "ok": True,
            "t_start": t_start,
            "t_first": t_first,
            "t_end": t_end,
            "ttft_s": ttft,
            "decode_s": decode_s,
            "total_s": total_s,
            "prompt_tokens": prompt_tokens or 0,
            "completion_tokens": out_tok,
            "decode_tok_s": out_tok / decode_s,
            "e2e_tok_s": out_tok / total_s,
        }
    except Exception as e:
        return {"ok": False, "error": str(e)}


print("[WARMUP] Sending 1 warmup request ...", flush=True)
w = run_one(0, 0)
if not w.get("ok"):
    print(f"[FATAL] Warmup failed: {w}", file=sys.stderr)
    sys.exit(1)
print(f"[WARMUP OK] prompt={w['prompt_tokens']} tok, out={w['completion_tokens']} tok, TTFT={w['ttft_s']:.2f}s, decode={w['decode_tok_s']:.1f} tok/s", flush=True)

results = []
print("\n| Concurrency (C) | Success | Avg Input Tok | Avg Output Tok | TTFT (Med / P95) | Per-Stream Decode (Med) | Aggregate Throughput | Wave Wall (s) |")
print("|---:|---:|---:|---:|---:|---:|---:|---:|")

for c in concurrencies:
    t_wave0 = time.perf_counter()
    with concurrent.futures.ThreadPoolExecutor(max_workers=c) as ex:
        futs = [ex.submit(run_one, i + 1, c) for i in range(c)]
        items = [f.result() for f in futs]
    t_wave1 = time.perf_counter()

    ok_items = [x for x in items if x.get("ok")]
    if not ok_items:
        print(f"| {c} | 0/{c} | - | - | FAILED | - | - | {t_wave1 - t_wave0:.2f} |")
        results.append({"concurrency": c, "ok": 0, "total": c, "errors": [x.get("error") for x in items]})
        continue

    ttfts = sorted(x["ttft_s"] for x in ok_items)
    ttft_med = statistics.median(ttfts)
    ttft_p95 = ttfts[min(len(ttfts) - 1, int(round(0.95 * (len(ttfts) - 1))))]
    per_req_med = statistics.median(x["decode_tok_s"] for x in ok_items)
    avg_in = statistics.mean(x["prompt_tokens"] for x in ok_items)
    avg_out = statistics.mean(x["completion_tokens"] for x in ok_items)
    sum_out = sum(x["completion_tokens"] for x in ok_items)
    wave_s = max(t_wave1 - t_wave0, 1e-6)
    first_tok_min = min(x["t_first"] for x in ok_items)
    end_max = max(x["t_end"] for x in ok_items)
    agg_decode_tok_s = sum_out / max(end_max - first_tok_min, 1e-6)
    agg_e2e_tok_s = sum_out / wave_s

    print(
        f"| {c} | {len(ok_items)}/{c} | {avg_in:.0f} | {avg_out:.0f} | "
        f"{ttft_med:.2f}s / {ttft_p95:.2f}s | {per_req_med:.1f} tok/s | "
        f"{agg_decode_tok_s:.1f} tok/s (E2E {agg_e2e_tok_s:.1f}) | {wave_s:.2f}s |",
        flush=True,
    )
    results.append({
        "concurrency": c,
        "ok": len(ok_items),
        "total": c,
        "avg_prompt_tokens": round(avg_in, 1),
        "avg_completion_tokens": round(avg_out, 1),
        "ttft_median_s": round(ttft_med, 3),
        "ttft_p95_s": round(ttft_p95, 3),
        "per_stream_decode_median_tok_s": round(per_req_med, 2),
        "aggregate_decode_tok_s": round(agg_decode_tok_s, 2),
        "aggregate_e2e_tok_s": round(agg_e2e_tok_s, 2),
        "wave_wall_s": round(wave_s, 2),
    })

gpu_csv = ""
try:
    gpu_csv = subprocess.check_output(
        ["nvidia-smi", "--query-gpu=index,name,memory.used,memory.total,utilization.gpu,power.draw", "--format=csv,noheader"],
        text=True,
    ).strip()
except Exception:
    pass

cg_cur = None
cg_max = None
try:
    cg_cur = round(int(open("/sys/fs/cgroup/memory.current").read().strip()) / 1073741824, 2)
    raw_max = open("/sys/fs/cgroup/memory.max").read().strip()
    cg_max = None if raw_max == "max" else round(int(raw_max) / 1073741824, 2)
except Exception:
    pass

summary = {
    "target": base_url,
    "model": model,
    "max_tokens": max_tokens,
    "results": results,
    "cgroup_mem_gib": {"current": cg_cur, "max": cg_max},
    "gpus": gpu_csv.splitlines() if gpu_csv else [],
}
try:
    with open(report_json, "w", encoding="utf-8") as f:
        json.dump(summary, f, indent=2, ensure_ascii=False)
    print(f"\n[SAVED] Benchmark JSON written to {report_json}")
except Exception as e:
    print(f"\n[WARN] Could not save JSON report: {e}")

if gpu_csv:
    print("\n=== GPU Snapshot ===")
    print(gpu_csv)
if cg_cur is not None:
    print(f"Container cgroup memory: {cg_cur} GiB / {cg_max if cg_max is not None else 'unlimited'} GiB")
PYEOF
