# High-Performance LLM Serving Engine

A bounded, single-machine AI serving system for local Qwen inference. It owns request admission, token budgets, queue scheduling, cancellation, exact-response reuse, streaming, and measurements. The llama.cpp backend owns actual model execution and continuous batching. This is not a replacement GPU kernel, distributed cluster or production multi-tenant service.

## Measured highlights

- **80/80** successful requests in a sustained local HTTP test (4 arrivals/s; p95 2.64 s).
- **8 to 1** backend calls for eight identical in-flight requests; 4.63x faster batch completion with identical outputs in three paired trials.
- **5.34 s** automatic recovery after the idle inference child was stopped; active-stream failure coverage is simulated.
- **39 automated tests** passed, including admission, deadlines, coalescing, restart limits, and API contracts.

These are scoped measurements on a single RTX 2050 laptop, not production-scale or universal speedup claims. See the detailed results and limitations below.

## Architecture
Client -> FastAPI admission -> bounded scheduler (FIFO, shortest with aging, or adaptive) -> supervised llama.cpp slots -> SSE response. Identical opt-in requests can share a single generation; independent client deadlines and cancellation are preserved. The dashboard shows queue depth, completed/rejected requests, latency and time to first token. Model tokenization verifies context budgets. Cache only activates when the caller opts in; it is an exact deterministic request cache, not semantic caching or an implementation of KV caching.

## Run (Windows, Python 3.12)
Existing local runtime default is D:\AI-Scientist-Runtime. It must contain llama\llama-server.exe from llama.cpp Vulkan b6327 and qwen2.5-1.5b-instruct-q4_k_m.gguf. Set LLM_SERVING_RUNTIME to an alternate directory. Local checkpoint SHA-256 is verified on startup. No weights or credentials are redistributed. Requires NVIDIA/Vulkan and 1–2 model slots; model memory is hardware-dependent.

    py -3.12 -m pip install -r requirements.txt
    py -3.12 -m unittest discover -v
    py -3.12 -m uvicorn app:app --host 127.0.0.1 --port 8510 --no-access-log

Open http://127.0.0.1:8510. Keep on loopback only. The backend authenticates requests with an ephemeral local key. This is a single-user trusted local workspace, not an authenticated service for internet users. Do not use with private multi-tenant traffic. Cache is off by default, bounded in size and time, and cleared on process shutdown.

## Benchmark
    py -3.12 benchmark.py --repeats 3

Compare direct requests, FIFO and shortest-estimated-job policies on the same backend, hardware, inputs, generation settings and slot count. A second scenario evaluates exact repeated requests with cache on/off. The output reports actual request and generated/delivered token throughput, latency, time to first token, outcome counts and cache matches. Synthetic cases are not a production scale or quality claim.

## Sources
- llama.cpp: https://github.com/ggml-org/llama.cpp/releases/tag/b6327
- Qwen2.5-1.5B-Instruct GGUF: https://huggingface.co/Qwen/Qwen2.5-1.5B-Instruct-GGUF
- Design inspiration: https://openai.com/careers/software-engineer-model-runtime-san-francisco/

All inference runs locally. No paid APIs are used. Retain benchmark results, including negative results, and do not claim a speedup without evidence.


## Verified results (RTX 2050, 4 GB VRAM, December 28, 2026)

First mixed workload (8 unique requests, three trials per configuration; times are medians across trials):

| Mode | Batch wall | Median request latency | p95 latency | Delivered tokens/s |
|---|---:|---:|---:|---:|
| Direct inference (8 requests) | 3.94s | 2.36s | 3.94s | 89.4 |
| FIFO / 1 active | 6.78s | 4.02s | 6.77s | 51.9 |
| Shortest / 1 active | 6.75s | 4.00s | 6.75s | 52.1 |
| Shortest / 2 active | 4.44s | 1.14s | 4.44s | 79.3 |

Shortest-2 reduced median request latency by 51.7% versus direct, but batch wall time increased by 12.7% and throughput fell. Exact repeat experiment: cache-on 0.563 s vs cache-off 4.938 s (about 8.77x batch speedup; seven of eight cache hits; identical outputs across both conditions in all three paired trials). This only applies to repeated deterministic prompts, not arbitrary requests.

Second mixed workload (12 distinct requests, three trials, FIFO and shortest at the same two active slots):

| Mode | Batch wall | Median short-request latency | p95 latency | Delivered tokens/s |
|---|---:|---:|---:|---:|
| 12-request direct | 5.77s | 3.12s | 5.75s | 89.3 |
| 12-request FIFO / 2 active | 5.67s | 3.05s | 5.67s | 90.8 |
| 12-request shortest / 2 active | 6.17s | 1.15s | 6.17s | 83.4 |

All 36 requests completed per configuration. The alternative workload is a second development workload, not a random sample from a real production service. Choose policy based on latency vs throughput objectives; measure again for a new hardware/workload combination.

Live gateway validation: 20 simultaneous requests against a deliberately constrained four-job queue; 6 succeeded, 14 received explicit HTTP 429. Oversized context was rejected, streaming and exact-cache output were verified, a request timed out and a subsequent request completed. This demonstrates controlled admission, not 20 simultaneous generations. Backend GPU sample ~1307 MiB during run, not peak or guaranteed memory use.

Artifacts: BENCHMARK_SUMMARY.json, DEVELOPMENT_BENCHMARK_RESULTS.json, SECOND_WORKLOAD_RESULTS.json, LIVE_VALIDATION.json. Reproduce via benchmark.py, second_workload.py, verify_live.py. 19 automated tests passed with existing dependencies. Runtime model pinned to verified local SHA-256; no new model downloads or paid APIs. Source-only installation on a fresh machine is not independently verified.

Startup: use launch.ps1, or install the pinned requirements into an existing suitable Python environment first. Choose LLM_CONCURRENCY=1 or 2 and LLM_POLICY=fifo or shortest. Stop the launcher using Ctrl+C before starting another GPU-intensive project; the managed backend is closed on graceful shutdown.

## V2 advanced serving controls and reliability

Adaptive admission: a declared, inspectable heuristic serializes short pairs when estimated token cost <=64 and backlog <3; runs up to the configured two slots for larger requests/backlogs. GPU memory >=90% conservatively reduces new admission to one slot, without canceling in-flight work. GPU-pressure branch was unit-tested, not artificially induced with real memory exhaustion. Static FIFO and shortest policies remain selectable. Adaptive is the demonstration default; benchmark both before deployment. It was not uniformly faster.

In-flight request coalescing: identical opt-in deterministic requests share a single backend generation, with individual stream queues, deadlines and cancellation. Late joiners replay buffered prefix once. The last subscriber cancels the generation. Exact cache and coalescing are both opt-in, single trusted local workspace only; per-group and total-client subscriber bounds prevent unbounded fanout. No response or prompt content is exposed in metrics. Backend-completed tokens and delivered tokens are counted separately; incomplete generations may consume compute but are not counted as completed generated tokens.

Process supervisor: monitors owned inference process exit, reports unavailable during restoration, reinitializes the checksum-verified model, and limits restart attempts to three within 120 seconds. It never automatically replays partially streamed requests; errors are explicit and clients can resubmit. This supervises process exit, not every possible alive-but-unhealthy/hung backend. Actual idle-child exit recovery tested; active-stream failure and no-replay were verified with an isolated simulated backend. An earlier active GPU process-fault test was interrupted by a laptop disconnect/restart; no recovered result was claimed and it was not repeated.

### V2 controlled comparison

| Workload / policy | Trial median wall (s) | Median p95 (s) | Successful / offered | Backend calls per trial |
|---|---:|---:|---:|---:|
| short pairs / shortest | 7.383 | 0.274 | 48/48 | 24 |
| short pairs / adaptive | 7.578 | 0.430 | 48/48 | 24 |
| mixed saturated / shortest | 8.929 | 5.226 | 54/80 | 27 |
| mixed saturated / adaptive | 8.516 | 4.867 | 54/80 | 27 |
| Identical burst / coalescing off | 3.406 | 3.406 | 24/24 | 8 |
| Identical burst / coalescing on | 0.735 | 0.735 | 24/24 | 1 |

Short pairs: static shortest had the lower p95 (0.274 s versus 0.430 s). Saturated mixed traffic: adaptive had a modest lower median batch wall (8.516 s versus 8.930 s) and median p95 (4.867 s versus 5.226 s), but both served 54/80 total arrivals and rejected the rest under the same queue bound. Median latency was worse for adaptive in that mixed test. No tuning on the results and no universal performance claim.

Identical eight-request burst: persistent cache disabled, coalescing reduced eight backend calls to one per trial (87.5% fewer calls), median batch wall 3.406 s to 0.735 s (4.63x); outputs matched exactly in all three paired trials. This gain applies only to compatible identical requests, not general traffic.

Live loopback: four identical client requests shared one backend call, identical response verified. 80 arrivals at 4/s all succeeded, wall 22.16s, p95 HTTP latency 2.64s, maximum sampled GPU memory 1322 MiB (not true peak). Queue bound respected. An idle inference child was stopped intentionally and the service recovered in 5.34s, then completed a new request. No arbitrary processes were touched. Separately, v1 overload burst returned 14 HTTP 429 of 20. No claim of 80 users generating simultaneously.

Reproduce:

    py -3.12 -B -m unittest discover -v
    py -3.12 -B v2_benchmark.py
    py -3.12 -B verify_advanced_live.py

The live test owns and stops its idle inference child only. Stop other GPU workloads first. Select LLM_POLICY=fifo, shortest or adaptive; LLM_DEDUPLICATE=0 disables in-flight coalescing for comparison; persistent exact cache remains opt-in. See ADVANCED_BENCHMARK_RESULTS.json, ADVANCED_LIVE_VALIDATION.json and ADVANCED_SUMMARY.json. V1 result files and ignored source backup are retained. 39 automated tests verified using existing dependencies; no paid API or model download.
