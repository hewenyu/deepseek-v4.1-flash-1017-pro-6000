# DeepSeek-V4.1-Flash-1017 Comprehensive Benchmark Report (Lium.io · 4× RTX PRO 6000 Blackwell)

Complete **13-dimension** production evaluation of native full-precision **`deepseek-ai/DeepSeek-V4.1-Flash-1017`** (`475.26 GiB`: MXFP4 MoE + MXFP8 dense + FP8 Host-RAM Engram) served with **SGLang `0.5.23`** + standalone **`sm_120` patches** + **DSpark block-5 speculative decoding** on **Lium.io**.

---

## 1. Test Environment & Baseline

| Item | Verified Specification |
|---|---|
| **Test Date** | `2026-12-01` |
| **Platform / Region** | Lium.io · New York, United States (`Spot`, `$6.80/h` / `$1.70/GPU·h`) |
| **GPUs** | `4 × NVIDIA RTX PRO 6000 Blackwell Server Edition` (96 GB GDDR7 × 4 = 384 GB VRAM, `sm_120`, 600W TDP) |
| **Interconnect / Topology** | PCIe Gen 5, Single-NUMA `PHB` across all 4 GPUs (`NCCL_P2P_DISABLE=1`, `--disable-custom-all-reduce`) |
| **CPU / Host RAM / Cgroup** | `59 vCPU` AMD EPYC 9335 (Zen 5 Turin) · `566 GiB` Host RAM · `509.0 GiB` cgroup v2 `memory.max` · `169 GiB` `/dev/shm` |
| **Storage / Network** | `1.4 TB` NVMe-backed disk (`1.2 TB` free) · `3.08 Gbps` down / `1.57 Gbps` up |
| **Software Stack** | `ghcr.io/hewenyu/deepseek-v4.1-flash-1017-pro-6000:latest` (`sglang 0.5.23`, `torch 2.14.1+cu130`, `nvcc 13.0.88`, `flashinfer 0.7.2`, driver `595.91.07`) |
| **Serving Config** | `TP=4 / EP=4`, `--attention-backend dsv4`, `--moe-runner-backend flashinfer_mxfp4`, `--speculative-algorithm DSPARK` (block 5, 3-shard draft dir), `--context-length 409600`, `--max-running-requests 8`, `--mem-fraction-static 0.85`, Host-RAM Engram (`189 GiB` shared `memfd`) |

### Deployment & Cold-Start Timings

| Phase | Measured Duration | Notes |
|---|---:|---|
| **475.26 GiB Model Download (`hf_xet`)** | **~52 min** | Sustained `140–311 MiB/s` (`1.2–2.6 Gbps`), `83/83` files, `48/48` shards |
| **48-Shard Weight Load (NVMe)** | **34 s** | `1.41 shards/s` (vs 35–45 min on network AutoFS) |
| **Full Cold Startup to `/health 200`** | **~10 min** | Includes `189 GiB` Engram copy + first-run `sm_120` JIT + CUDA Graph capture |
| **Steady-State Resource Usage** | `86.2–88.7 GiB` VRAM/GPU · `403.9 / 509.0 GiB` cgroup RAM | `189 GiB` shared Engram in RAM; GPU temp `39–56°C`, power `223–277 W/GPU` |

---

## 2. Executive Scorecard (All 13 Dimensions)

| # | Dimension | Result | Headline Metric |
|---:|---|:---:|---|
| **1** | **Long-Context Scaling & NIAH (`1.8K → 227.6K`)** | **5 / 5 PASS** | **`100%` exact recall up to `227.6K` tokens**; stable `~11.9–12.6K tok/s` prefill & `88–99 tok/s` decode |
| **2** | **RadixAttention Prefix Cache (`18K–52.7K`, Multi-Turn)** | **PASS** | **`98.69%–99.64%`** real server cache hit rate (`2.74M` KV pool); TTFT **`4.20 s → 0.125 s` (`33.54×`)** |
| **3** | **Short-Prompt Concurrency & Queueing (`C = 1..16`)** | **100% Success** | `C=1`: **`109.4 tok/s`** (`0.11s` TTFT) · `C=8`: **`494–562 tok/s`** · `C=16` (2× queue): `16/16` zero errors |
| **4** | **Reasoning (`thinking=True/False`) & DSpark** | **6 / 6 PASS** | **`206–245 tok/s`** single-stream on math/code (DSpark `accept_len` up to **`5.22`** / `84%` accept rate) |
| **5** | **Tool Calling & Strict JSON Schema (OpenAI + Anthropic)** | **4 / 4 PASS** | Single tool, parallel 2-tool, strict JSON schema, Anthropic `tool_use` all `0.24–0.42 s` |
| **6** | **Multimodal Vision (Spatial, EN OCR, Multi-Image, Chart)** | **4 / 4 PASS** | `100%` exact accuracy across all 4 English visual reasoning tasks in **`0.16–0.25 s`** |
| **7** | **3-Protocol Parity & Auth Security** | **PASS** | OpenAI Chat, stateful Responses (`previous_response_id`), Anthropic Messages + `count_tokens`, `401` auth |
| **8** | **Near-Limit `368K` Context + 3-Needle (5%/50%/95%)** | **3 / 3 PASS** | **`368,040` tokens** (`90%` of 409.6K): **`11,418 tok/s`** prefill, **`178.4 tok/s`** decode, **3/3 recall** |
| **9** | **Uncached Long-Context Concurrency (`38.5K × C=4, 8`)** | **100% Success** | `308.2K` simultaneous uncached tokens (`C=8`): `8/8` PASS, `81–85 tok/s` agg decode (prefill-bound) |
| **10** | **Long-Output Stability (`4,096` tokens, Think & Code)** | **PASS** | **`221.5 tok/s`** (`uniq8 = 96.55%`, zero loop) non-thinking; **`198.3 tok/s`** thinking (20.6s for 4K) |
| **11** | **Full Multi-Turn Tool Loops + Responses/Anthropic SSE** | **4 / 4 PASS** | OpenAI & Anthropic 2-turn `tool_result` loops PASS; Responses (`0.084s`) & Anthropic (`0.075s`) SSE PASS |
| **12** | **Chinese Reasoning, Chinese Code & Chinese Vision OCR** | **3 / 3 PASS** | ZH math (`205.3 tok/s`), ZH code (`205.8 tok/s`), ZH invoice OCR (`0.221s`, 100% exact characters) |
| **13** | **Concurrent Shared-Prefix Agents (`40.9K × C=8`)** | **8 / 8 PASS** | **`99.45%`** concurrent cache hit (`325.6K` cached), **`0.583s`** TTFT P50 (**`24×`** vs uncached), **`482.5 tok/s`** |

---

## 3. Detailed Multi-Dimensional Results

### Dimension 1 — Long-Context Scaling & Needle-in-a-Haystack (NIAH)

Unique random telemetry logs (zero prefix-cache reuse, `cached_tokens=0`) with a random 6-digit passkey embedded at **50% document depth** (`max_tokens=200`, `thinking=False`):

| Prompt Tokens | TTFT (s) | Prefill Speed (tok/s) | Decode Speed (tok/s) | TPOT (ms/tok) | NIAH Recall (50% depth) |
|---:|---:|---:|---:|---:|:---:|
| **1,812** | `0.165 s` | `10,992.8` | `98.90` | `10.11 ms` | **PASS** (`ALPHA-248716`) |
| **14,260** | `1.136 s` | `12,553.1` | `98.88` | `10.11 ms` | **PASS** (`ALPHA-361300`) |
| **56,916** | `4.543 s` | `12,528.0` | `92.69` | `10.79 ms` | **PASS** (`ALPHA-256123`) |
| **113,812** | `9.238 s` | `12,320.5` | `87.72` | `11.40 ms` | **PASS** (`ALPHA-344961`) |
| **227,604** | `19.097 s` | `11,918.1` | `97.26` | `10.28 ms` | **PASS** (`ALPHA-302543`) |
| *(> 409,600)* | *(HTTP 400)* | — | — | — | Expected guard (`max_model_len=409600`) |

> **Key Takeaway**: Sparse MLA (`dsv4` + our `sm_120` `DenseBlocksBackend` + `flash_mla_sm120` patch) maintains **near-linear prefill (~12,000 tok/s)** and **flat ~90–99 tok/s decode** all the way out to **227.6K tokens** with **100% NIAH accuracy**.

---

### Dimension 2 — RadixAttention Prefix Cache Hit Rate & KV Pool Capacity

- **KV Cache Pool Capacity (`fp8_e4m3`)**: `max_total_num_tokens = 2,739,712` (~**2.74M tokens** across 4 GPUs at `--mem-fraction-static 0.85`).
- **Page Alignment**: RadixAttention caches on **256-token page boundaries** (`40,704 = 159 × 256`, `40,960 = 160 × 256`, `52,480 = 205 × 256`).

#### 2A. 52.7K Shared System Prompt (Cold Miss vs Warm Hit)

| Pass | Prompt Tokens | Server `#cached-token` | Real Cache Hit Rate | KV Pool Usage (`full` / `swa`) | TTFT (s) | Effective Prefill Speed | Speedup |
|---|---:|---:|---:|:---:|---:|---:|---:|
| **Cold (Miss)** | `52,717` | `0` | `0.00%` | `2% / 2%` | `4.199 s` | `12,555.4 tok/s` | `1.00×` |
| **Warm (Hit)** | `52,716` | **`52,480`** | **`99.55%`** | `2% / 2%` | **`0.125 s`** | **`421,170.8 tok/s`** | **`33.54×`** |

#### 2B. 5-Turn Agent Multi-Turn Conversation (`~41K` Shared Repo Context)

| Turn | Prompt Tokens | Server `#cached-token` | Real Cache Hit Rate | New Prefill Tokens | End-to-End Wall (s) |
|---:|---:|---:|---:|---:|---:|
| **Turn 1 (Cold)** | `41,016` | `0` | `0.00%` | `41,016` | `3.387 s` |
| **Turn 2 (Warm)** | `41,033` | **`40,704`** | **`99.20%`** | `329` | **`0.143 s`** (`23.7×` faster) |
| **Turn 3 (Warm)** | `41,054` | **`40,704`** | **`99.15%`** | `350` | **`0.380 s`** *(41 out tok)* |
| **Turn 4 (Warm)** | `41,109` | **`40,960`** | **`99.64%`** | `149` | **`0.137 s`** (`24.7×` faster) |
| **Turn 5 (Warm)** | `41,127` | **`40,960`** | **`99.59%`** | `167` | **`0.428 s`** *(48 out tok)* |

- **Turns 2–5 Cumulative Cache Hit Rate**: **`99.39%`** (`163,328 / 164,323` tokens served from RadixAttention cache; `79.54%` across all 5 turns including cold Turn 1).

#### 2C. Anthropic Messages API (`18.4K` System Prompt + `cache_control: ephemeral`)

| Run | Input Tokens | Server `#cached-token` | Real Cache Hit Rate | End-to-End Wall (s) | Speedup |
|---|---:|---:|---:|---:|---:|
| **Run 1 (Cold)** | `18,417` | `0` | `0.00%` | `1.517 s` | `1.00×` |
| **Run 2 (Warm)** | `18,417` | **`18,176`** | **`98.69%`** | **`0.115 s`** | **`13.19×`** |

> **Observability Note (SGLang `0.5.23`)**: Even when RadixAttention hits `98.7%–99.6%` server-side (verified via SGLang `Prefill batch, #cached-token` logs and `13×–33.5×` latency drops), SGLang `0.5.23`'s OpenAI/Anthropic `usage` payload currently reports `cached_tokens: 0` on `dsv4` attention. Always inspect SGLang server logs (`#cached-token`) or TTFT speedup when auditing real KV cache hit rates.

---

### Dimension 3 — Concurrency Scaling & Overload Queueing (`C = 1, 2, 4, 8, 16`)

Unique ~923-token prompts per request (no prefix cache cheating), `max_tokens=512`, `thinking=False`, `--max-running-requests 8`:

| Concurrency (C) | Success | TTFT P50 | TTFT P95 | TTFT Max | Per-Stream Decode (Med) | TPOT (ms) | Aggregate Decode Throughput | Aggregate E2E Throughput | Wave Wall |
|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| **1** | `1/1` | `0.135 s` | `0.135 s` | `0.135 s` | **`109.37 tok/s`** | `9.14 ms` | `109.59 tok/s` | `106.48 tok/s` | `4.81 s` |
| **2** | `2/2` | `0.195 s` | `0.228 s` | `0.228 s` | **`104.36 tok/s`** | `9.60 ms` | `199.97 tok/s` | `193.79 tok/s` | `5.28 s` |
| **4** | `4/4` | `0.561 s` | `0.618 s` | `0.618 s` | **`81.25 tok/s`** | `12.32 ms` | `309.03 tok/s` | `288.87 tok/s` | `7.09 s` |
| **8** | `8/8` | `0.609 s` | `0.838 s` | `0.838 s` | **`66.69 tok/s`** | `15.00 ms` | **`493.76 tok/s`** *(peak `561.9`)* | `481.86 tok/s` | `8.50 s` |
| **16** *(2× queue)* | `16/16` | `4.381 s` | `9.379 s` | `9.554 s` | **`64.99 tok/s`** | `15.39 ms` | **`494.89 tok/s`** | **`486.61 tok/s`** | `16.83 s` |

> **Key Takeaway**: Clean throughput scaling up to **`~500–562 tok/s`** at `C=8` while keeping single-stream responsiveness above **`65 tok/s`** (`15 ms/tok`). Under `2×` overload (`C=16`), all `16/16` requests complete cleanly with zero OOM or timeout and sustained **`495 tok/s`** throughput.

---

### Dimension 4 — Reasoning Mode (`thinking=True` vs `False`) & DSpark Speculative Efficiency

| Task | Mode | Accuracy | `reasoning_content` Separated | Reasoning / Content Chars | Output Tokens | TTFT | Decode Speed |
|---|---|---:|:---:|---:|---:|---:|---:|
| **Combinatorics Math** (`3 or 5, not 15 < 1000` → `400`) | `thinking=False` | **PASS** | No (`0`) | `0 / 1,209` | `382` | `0.072 s` | **`206.56 tok/s`** |
| **Combinatorics Math** | `thinking=True` | **PASS** | **Yes** | `637 / 244` | `296` | `0.093 s` | **`211.13 tok/s`** |
| **Cognitive Logic** (Bat & Ball → `5¢`) | `thinking=False` | **PASS** | No (`0`) | `0 / 328` | `124` | `0.084 s` | **`215.87 tok/s`** |
| **Cognitive Logic** | `thinking=True` | **PASS** | **Yes** | `166 / 1` | `52` | `0.089 s` | **`172.89 tok/s`** |
| **Algorithm Code** (`longest_palindromic_substring`) | `thinking=False` | **PASS** | No (`0`) | `0 / 401` | `136` | `0.086 s` | **`244.66 tok/s`** |
| **Algorithm Code** | `thinking=True` | **PASS** | **Yes** | `755 / 524` | `404` | `0.090 s` | **`225.05 tok/s`** |

#### DSpark Speculative Decoding Telemetry (SGLang Server Logs)
- **Open-ended prose (`C=8` batch)**: `accept_len = 2.18–2.50` (`accept_rate = 0.24–0.30`), batch throughput **`522–562 tok/s`** (`cuda_graph=True`).
- **Structured math / code (`C=1`)**: `accept_len = 4.20–5.22` (`accept_rate = 0.64–0.84` out of block-5!), driving **`200–247 tok/s`** single-stream generation!

---

### Dimension 5 — Tool Calling & Structured Output (`--tool-call-parser deepseekv41`)

| Test Case | Protocol | Status | Latency | Verified Output |
|---|---|:---:|---:|---|
| **Single Tool Call** (`get_weather`) | OpenAI `/v1/chat/completions` | **PASS** | `0.377 s` | `get_weather({"city": "Tokyo", "unit": "celsius"})` |
| **Parallel Multi-Tool Call** (`get_weather` + `get_stock_price`) | OpenAI `/v1/chat/completions` | **PASS** | `0.416 s` | Both `get_weather` and `get_stock_price` emitted in 1 turn |
| **Strict JSON Schema** (`response_format: json_schema`) | OpenAI `/v1/chat/completions` | **PASS** | `0.310 s` | `{"gpu": "NVIDIA RTX PRO 6000 Blackwell", "vram_gb": 96, "sm": "sm_120"}` |
| **Anthropic `tool_use` Block** | Anthropic `/v1/messages` | **PASS** | `0.241 s` | `{"type": "tool_use", "name": "get_weather", "input": {"city": "Paris"}}` |

---

### Dimension 6 — Multimodal Vision Suite (`triton_attn`)

| Visual Task | Result | Latency | Image Tokens | Model Answer |
|---|:---:|---:|---:|---|
| **3-Shape Spatial Ordering** | **PASS** | `0.157 s` | `194` | *"Red circle, green triangle, blue square."* |
| **Invoice OCR Extraction** | **PASS** | `0.196 s` | `191` | *"The order number is #94821 and the total is $375.50."* |
| **Multi-Image Comparison (2 images)** | **PASS** | `0.245 s` | `368` | *"Image 1 is a red square, and Image 2 is a blue circle."* |
| **Bar Chart Height & Color Reading** | **PASS** | `0.156 s` | `189` | *"Bar B is the tallest, and it is orange."* |

---

### Dimension 7 — 3-Protocol Parity & Auth Security

| Check | Endpoint | Result | Latency | Notes |
|---|---|:---:|---:|---|
| **Unauthenticated Rejection** | `GET /v1/models` (local & public port) | **PASS** | — | Strict `HTTP 401` without API key |
| **OpenAI Chat Completions** | `POST /v1/chat/completions` | **PASS** | `0.12 s` | Arithmetic `19 + 23 = 42` |
| **OpenAI Responses (Stateful Multi-Turn)** | `POST /v1/responses` (`previous_response_id`) | **PASS** | `0.11 s` / `0.11 s` | Recalled secret city `"Reykjavik"` across turns via `--enable-response-store` |
| **Anthropic Messages** | `POST /v1/messages` | **PASS** | `0.12 s` | `type="message"`, `x-api-key` + `anthropic-version: 2023-06-01` |
| **Anthropic Token Counting** | `POST /v1/messages/count_tokens` | **PASS** | `0.001 s` | Returned exact `input_tokens: 13` |

---

### Dimension 8 — Near-Limit `368K` Context + Multi-Needle (5% / 50% / 95% Depth)

Single uncached prompt at **90% of `max_model_len=409,600`** with three distinct passkeys placed at document start (5%), middle (50%), and end (95%):

| Prompt Tokens | TTFT (s) | Prefill Speed | Decode Speed | TPOT | 5% (START) | 50% (MIDDLE) | 95% (END) | Overall Recall |
|---:|---:|---:|---:|---:|:---:|:---:|:---:|:---:|
| **`368,040`** | `32.23 s` | **`11,417.7 tok/s`** | **`178.41 tok/s`** | `5.61 ms` | **PASS** (`HEAD-194827`) | **PASS** (`MID-583920`) | **PASS** (`TAIL-907412`) | **`3 / 3` (100%)** |

---

### Dimension 9 & Dimension 13 — Long-Context Concurrency: Uncached vs Shared-Prefix Agents (`~38.5K–40.9K × C=4 / C=8`)

Direct side-by-side comparison of **unique uncached long prompts** (worst case: every concurrent request has a completely different ~38.5K document) vs **shared-prefix concurrent agents** (typical Claude Code / coding-agent case: 8 concurrent agents sharing a ~40.9K repository prefix):

| Workload | Concurrency | Avg Input Tok | Server Cache Hit Rate | KV Pool (`full`/`swa`) | TTFT P50 / P95 | Per-Stream Decode | Aggregate Decode | Wave Wall |
|---|---:|---:|---:|:---:|---:|---:|---:|---:|
| **Uncached Long (`38.5K` unique)** | `C=4` (`154K` total) | `38,525` | `0.00%` | `6% / 9%` | `7.75 s / 12.19 s` | `36.30 tok/s` | `85.28 tok/s` | `15.18 s` |
| **Uncached Long (`38.5K` unique)** | `C=8` (`308K` total) | `38,525` | `0.00%` | `11% / 18%` | `13.84 s / 24.28 s` | `18.05 tok/s` | `81.02 tok/s` | `28.44 s` |
| **Shared Repo Prefix (`40.9K` warm)** | **`C=8`** (`327K` total) | `40,913` | **`99.45%`** (`325,632` cached) | **`2% / 9%`** | **`0.583 s / 0.587 s`** | **`66.87 tok/s`** | **`482.54 tok/s`** | **`4.79 s`** |

> **Key Takeaway**: Under `C=8` concurrent 40K-token agents, RadixAttention deduplicates the shared prefix in KV memory (`full token usage = 2%` instead of `11%+`), cutting TTFT P95 by **`41.4×`** (`24.28 s → 0.587 s`) and multiplying aggregate decode throughput by **`6.0×`** (`81.0 → 482.5 tok/s`)!

---

### Dimension 10 — Long-Output Generation Stability (`max_tokens=4096`)

| Mode | Output Tokens | TTFT | Decode Duration | Sustained Decode Speed | TPOT | Unique 8-gram Ratio | Notes |
|---|---:|---:|---:|---:|---:|---:|---|
| **`thinking=False` (Python Async Library)** | `4,096` | `0.082 s` | `18.49 s` | **`221.47 tok/s`** | `4.51 ms` | **`96.55%`** | Zero repetition loop across 4K tokens |
| **`thinking=True` (Full Architecture + Code)** | `4,096` | `0.098 s` | `20.65 s` | **`198.31 tok/s`** | `5.04 ms` | — | `17,044` reasoning chars; set `max_tokens >= 8192` for large multi-module `thinking=True` prompts |

---

### Dimension 11 — Complete Multi-Turn Tool Loops & 3-Protocol Streaming SSE

| Test Case | Protocol | Result | Latency / TTFT | Verified Behavior |
|---|---|:---:|---:|---|
| **OpenAI 2-Turn Tool Loop** | `/v1/chat/completions` | **PASS** | Turn 1 `0.263 s` · Turn 2 `0.583 s` | Emitted `get_weather("Tokyo")`, consumed `tool_result` (`19°C heavy rain`), advised umbrella |
| **Anthropic 2-Turn Tool Loop** | `/v1/messages` | **PASS** | Turn 1 `0.260 s` · Turn 2 `0.178 s` | Emitted `tool_use("Paris")`, consumed `tool_result` (`24°C clear sky`), answered accurately |
| **OpenAI Responses Streaming SSE** | `/v1/responses` (`stream=true`) | **PASS** | TTFT **`0.084 s`** (`11` events) | Streamed `response.output_text.delta` cleanly (`"1, 2, 3, 4, 5"`) |
| **Anthropic Messages Streaming SSE** | `/v1/messages` (`stream=true`) | **PASS** | TTFT **`0.075 s`** (`8` events) | Streamed `content_block_delta` cleanly (`"1, 2, 3, 4, 5"`) |

---

### Dimension 12 — Chinese Native Reasoning, Code & Vision OCR

| Task | Result | TTFT / Latency | Decode Speed | Verified Output |
|---|:---:|---:|---:|---|
| **中文工程数学思考题 (`thinking=True`)** | **PASS** | TTFT `0.088 s` | **`205.27 tok/s`** | 中文 `reasoning_content` (`335` chars) + 精确答案 `8` 天 |
| **中文注释 `ThreadSafeLRUCache` + 复杂度分析** | **PASS** | TTFT `0.092 s` | **`205.80 tok/s`** | 完整 `O(1)` 线程安全实现与中文注释（`768` tok） |
| **中文发票视觉 OCR (`wqy-zenhei` 渲染图)** | **PASS** | Latency **`0.221 s`** | — | 精确识别：`"订单编号：CN-88620；实付金额：¥1,280.00；支付状态：已支付。"` |

---

## 4. Unit Economics (`$6.80/h` on Lium.io `4× RTX PRO 6000`)

Calculated directly from measured sustained output throughput (`$6.80 / 3600 = $0.001889/s`):

| Operating Regime | Sustained Output Throughput | Effective Cost per 1M Output Tokens |
|---|---:|---:|
| **Single Stream — Prose (`C=1`)** | `109.4 tok/s` | **`$17.27 / 1M tok`** |
| **Single Stream — Code / Math (`C=1`, DSpark `accept_len ~4.5`)** | `~220 tok/s` | **`$8.59 / 1M tok`** |
| **Medium Batch (`C=4`)** | `309–329 tok/s` | **`$5.75–$6.11 / 1M tok`** |
| **Saturated Batch (`C=8`, E2E / Peak)** | `487–562 tok/s` | **`$3.36–$3.88 / 1M tok`** |
