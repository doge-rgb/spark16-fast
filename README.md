# spark16-fast

**English** | [简体中文](README.zh-CN.md)

`spark16-fast` runs Kimi K3.1 Pro (`2.78T` MoE, `104B` active parameters) with DSpark on 16 NVIDIA DGX Spark nodes. The default Zero-CUDA Direct-Blackwell backend serves Chat Completions, Messages and Responses over HTTP/SSE without Python, PyTorch, NCCL or CUDA runtime libraries.

## 16-Spark Zero-CUDA Direct E2E Benchmark (2027-01-02)

At **1,031,168 tokens**, `spark16-fast` retrieved all three needles and computed the exact sum and difference on both requests. Cold time to first token (TTFT) was **26 min 20.2 s**. Changing the question reused `99.992%` of the prompt and reduced TTFT to **530.9 ms**. Decode throughput reached `16.63 tok/s` cold and `16.36 tok/s` warm.

The same 16 GB10 processes ran every suite with `128 GiB` of unified memory per node, 64 ConnectX-7 RoCEv2 rails and a `2,200 MHz` GPC cap. The launch selected `--dense-mxfp8 --max-slots 32` with no tuning overrides. See the [qualification log and build digests](docs/direct-qualification.md) and [SGLang baselines](docs/roofline-and-targets.md#2-measured-sglang-baselines-on-spark16-ordered-newest-first).

Bold marks the better result when both systems have measurements. Latency ratios divide SGLang time by `spark16-fast` time. Throughput ratios divide `spark16-fast` E2E throughput by SGLang E2E throughput unless marked Decode. A dash means no comparable measurement.

### 1. Single-stream TTFT and throughput (`C=1`)

Quality rows list completion tokens in `spark16-fast` / SGLang order. The default effort was `max`, and the final tool turn reused the cached prefix.

Each of the three decode cases used `1,024` tokens on `spark16-fast` and `3,072` on SGLang with speculative decoding. The `spark16-fast` decode tests started immediately after the `max` and `high` quality suites, with VRMs at `78–79 °C`.

| Single-stream workload | Metric | spark16-fast (MXFP8) | SGLang (BF16) | vs. SGLang |
| --- | --- | ---: | ---: | ---: |
| `python_codegen` (`high`, 2,712 / 4,384 tok) | TTFT, ms | **522.4** | 825.7 | 1.58× |
| `python_codegen` (`high`, 2,712 / 4,384 tok) | E2E (Decode), tok/s | **64.30** (**65.25**) | 37.31 (37.60) | 1.72× |
| `python_codegen` (`max`, 5,055 / 4,384 tok) | TTFT, ms | **518.7** | 825.7 | 1.59× |
| `python_codegen` (`max`, 5,055 / 4,384 tok) | E2E (Decode), tok/s | **58.35** (**58.77**) | 37.31 (37.60) | 1.56× |
| `math_reasoning` (`max`, 2,956 / 3,851 tok) | TTFT, ms | **441.3** | 719.7 | 1.63× |
| `math_reasoning` (`max`, 2,956 / 3,851 tok) | E2E (Decode), tok/s | **52.84** (**53.32**) | 32.76 (33.00) | 1.61× |
| `chinese_qa` (`max`, 8,192 / 7,307 tok) | TTFT, ms | **378.7** | 586.0 | 1.55× |
| `chinese_qa` (`max`, 8,192 / 7,307 tok) | E2E (Decode), tok/s | **29.34** (**29.38**) | 16.14 (16.16) | 1.82× |
| `multi_turn_tools` round 1 (`max`, 214 / 210 tok) | TTFT, ms | **664.0** | 1,104.6 | 1.66× |
| `multi_turn_tools` round 1 (`max`, 214 / 210 tok) | E2E (Decode), tok/s | **44.45** (**52.54**) | 23.42 (26.59) | 1.90× |
| `multi_turn_tools` final (`max`, 118 / 182 tok) | TTFT, ms | **275.1** | 492.7 | 1.79× |
| `multi_turn_tools` final (`max`, 118 / 182 tok) | E2E (Decode), tok/s | **41.72** (**45.82**) | 23.78 (26.13) | 1.75× |
| Mean `W=1, T=0` | E2E (Decode), tok/s | 21.65 (**21.84**) | — (12.50) | 1.75× (Decode) |
| `long_code_1k` (`W=24, T=0`) | TTFT, ms | 461.5 | **418.8** | 0.91× |
| `long_code_1k` (`W=24, T=0`) | E2E (Decode), tok/s | **35.00** (**35.52**) | 25.48 (25.56) | 1.37× |
| `deep_math_proof` (`W=24, T=0`) | TTFT, ms | **481.7** | 499.5 | 1.04× |
| `deep_math_proof` (`W=24, T=0`) | E2E (Decode), tok/s | **48.42** (**49.50**) | 32.60 (32.76) | 1.49× |
| `structured_json_spec` (`W=24, T=0`) | TTFT, ms | 477.7 | **407.8** | 0.85× |
| `structured_json_spec` (`W=24, T=0`) | E2E (Decode), tok/s | **36.02** (**36.60**) | 26.06 (26.14) | 1.38× |
| Mean `W=24, T=0` | TTFT, ms | 473.7 | **442.0** | 0.93× |
| Mean `W=24, T=0` | E2E (Decode), tok/s | **39.81** (**40.54**) | 28.05 (28.15) | 1.42× |
| Mean `W=24, T=1.0, top_p=0.95` | E2E (Decode), tok/s | 35.92 (36.51) | — | — |

The checkpoint stores all `896` routed experts (`top_k=16`, about `2.67T` parameters) in `MXFP4` and the shared layers (about `111B` parameters) in `BF16`. SGLang and `--bf16-dense` retain the shared weights in `BF16`, while `--dense-mxfp8` converts non-head shared projections to block-32 `MXFP8` in memory at startup and keeps the target LM-head in lossless `BF16`.

### 2. Concurrent streams (512 tokens per stream)

At `C=1`, `spark16-fast` reached `39.30 tok/s` in Decode. SGLang measurements stopped at `C=8`, so the `C=16` and `C=32` throughput ratios use the SGLang result of `49.89 tok/s` at `C=8`.

| Streams | Metric | spark16-fast (MXFP8) | SGLang (BF16) | vs. SGLang |
| --- | --- | ---: | ---: | ---: |
| `C=1` | Batch E2E, tok/s | **38.03** | 23.38 (short) / 28.05 (long) | 1.36×–1.63× |
| `C=1` | Median TTFT, ms | 460.4 | **416.4** | 0.90× |
| `C=4` | Batch E2E, tok/s | **69.48** | 45.95 | 1.51× |
| `C=4` | Median TTFT, ms | **1,058.4** | 1,498.4 | 1.42× |
| `C=8` | Batch E2E, tok/s | **87.99** | 49.89 | 1.76× |
| `C=8` | Median TTFT, ms | 1,609.8 | **1,543.2** | 0.96× |
| `C=16` | Batch E2E, tok/s | 122.95 | — | 2.46× (`C=8`) |
| `C=16` | Median TTFT, ms | 2,538.8 | — | — |
| `C=32` | Batch E2E, tok/s | 153.00 | — | 3.07× (`C=8`) |
| `C=32` | Median TTFT, ms | 3,106.4 | — | — |

### 3. Long-context TTFT, startup and system footprint

Warm requests changed the question and left 80 uncached tokens. Context lengths and cache counts refer to `spark16-fast`. The unpaced SGLang run stopped at `112,640` tokens when the VRM reached `85.5 °C`. The peak VRM temperature for `spark16-fast` was `77.7 °C` across both `1M` requests.

| Context and system metrics | spark16-fast (MXFP8) | SGLang (BF16) | vs. SGLang |
| --- | ---: | ---: | ---: |
| `8K` cold TTFT, ms (tok/s), `8,192` tok | **11,010.3** (**744.0**) | 13,554.0 (604.3) | 1.23× |
| `8K` warm TTFT, ms (`8,112 / 8,192` cached) | **373.3** | 537.0 | 1.44× |
| `32K` cold TTFT, ms (tok/s), `32,768` tok | **38,028.0** (**861.7**) | 50,552.0 (648.2) | 1.33× |
| `32K` warm TTFT, ms (`32,688 / 32,768` cached) | **380.4** | 547.0 | 1.44× |
| `65K` cold TTFT, ms (tok/s), `65,536` tok | **78,309.3** (**836.9**) | 99,161.9 (660.9) | 1.27× |
| `65K` warm TTFT, ms (`65,456 / 65,536` cached) | **391.2** | 527.0 | 1.35× |
| `1M` cold TTFT, ms (tok/s), `1,031,168` tok | 1,580,156.1 (652.6) | Thermal trip | — |
| `1M` warm TTFT, ms (`1,031,088 / 1,031,168` cached) | 530.9 | — | — |
| Cold startup to ready, s | **44.5** | 210–300 | 4.72×–6.74× |
| Minimum `MemAvailable` per node, GiB | **10.48** | 5.10 | +5.38 GiB |
| Highest concurrency tested | **32** | 8 | 4.00× |
| Peak VRM at `C=32`, °C | 81.6 | — | — |
| `libs16_fast.so`, MiB | 6.28 | — | — |

TTFT runs from HTTP dispatch to the first nonempty streamed token, including reasoning. E2E divides completion tokens by full request time. Decode uses `(completion_tokens - 1) / (t_last - t_first)`. Batch E2E divides total completion tokens by elapsed batch time.

---

## Roofline Analysis

At the `2,200 MHz` cap, the 16 GB10 nodes sustain `3.92 TB/s` of LPDDR5X bandwidth. The model assumes `3.42 PFLOPS` for MXFP8×MXFP4 or MXFP8×MXFP8, `1.71 PFLOPS` for BF16 and `1.6 Tb/s` of cross-island bandwidth per direction. Each token requires `208.71 GFLOPs` of active matrix operations plus DSA indexing across 24 sparse MLA layers. At `M=1` the busier island reads about `5.83 GB` per node.

![16-Node DGX Spark GB10 Roofline Analysis and Scaling Curves](docs/roofline-analysis.svg)

| Workload | Estimated roofline | Measured | Share of roofline | What limits performance |
| --- | --- | --- | ---: | --- |
| Greedy `C=1, W=1` | 33–37 tok/s | 21.84 Decode / 21.65 E2E tok/s | 59%–66% | Weight reads, expert imbalance and collective latency across 371 segments |
| Greedy `C=1, W=24` | 75–110 tok/s | 40.54 Decode / 39.81 E2E tok/s | 37%–54% | Verification costs and 3.535 emitted tokens per step |
| Batch `C=1 / 4 / 8 / 16` | — | 38.03 / 69.48 / 87.99 / 122.95 tok/s | — | Per-slot tree limits and verification work |
| Batch `C=32` | 320–470 tok/s | 153.00 tok/s, 3,106.4 ms median TTFT | 33%–48% | Two nodes per tree and VRM pacing at 81.6 °C |
| `32K` cold | 4,000–6,500 tok/s | 38.03 s, 861.7 tok/s | 13%–22% | RS16 reduce-scatter, staged routed-down gather and FFN work |
| `1M` cold (1,031,168 tokens) | 2,800–4,300 tok/s with VRM pacing | 26.34 min (1,580.2 s), 652.6 tok/s | 15%–23% | Fixed cost per chunk, DSA scoring and MLA owner traffic |
| `32K` warm (+80 tokens) | 180–250 ms | 380.4 ms | 47%–66% | Prefix restoration and suffix prefill |
| Minimum free UMA per node | 128 GiB installed | 10.48–10.67 GiB available | — | The 1,049,600-token KV pool stays allocated |

Single-stream percentages use Decode. At `1M`, the measured cold-to-warm TTFT ratio was `2,976.2×`. See [Roofline & Baselines](docs/roofline-and-targets.md) for the hardware model.

### Remaining Roofline Headroom

1. Reduce the fixed cost of RS16 reduce-scatter and feed-forward network (FFN) operations per prefill chunk.
2. Increase multi-block draft acceptance to `E[τ] > 3.55` tokens per step while preserving greedy and seeded output parity.
3. Overlap computation and communication on MLA owner nodes above `65K`, where the visible context exceeds the single-packet dictionary.

---

## Key Design Highlights

1. **Direct execution.** CUDA `13.0.88` compiles `340` functions offline. The `6.28 MiB` engine packages `337` `sm_121a` kernel entries with zero stack bytes or spills. The runtime drives OpenRM/UVM through `ioctl`, user-mode `GPFIFO`, QMD v5.0 and an MMIO doorbell. It supports OpenRM `580.196.07` and `620.73.04`. Before and after the run, `/proc/<pid>/maps` showed no CUDA libraries in any of the same 16 processes.
2. **Weight layout.** Each eight-node island reshuffles its source packs from `EP=8 / MoE-TP=2` to `EP=2 / MoE-TP=8` in place. Sharded MLA `Q-A` saves `0.50 GiB` per node. The engine reads `Kimi-K3.1-Pro-DERISKED-v2` (`85018f0b8b8724ae033e283a58e4562b7b6e2584`) and `Kimi-K3.1-Pro-DSpark` (`50f5a10c9385fb9a225c534dda8f7a1f5ae87110`) read-only.
3. **Speculative decoding.** DSpark uses sparse MLA layers `{75, 79, 83, 87, 91}`, conditional confidence and prefix-closed tree selection. All six greedy and seeded `W=1` and `W=24` pairs had matching SHA-256 digests.
4. **Transport and serving.** The engine uses `libibverbs` for RoCEv2 collectives, shards KV across each island and isolates prefix snapshots by `cache_salt`. The C++20 server supports `10 s` SSE heartbeats, authenticated `GET /v1/requests` and `POST /v1/cancel`. Cancelling an active `195,177`-token prefill took `19 ms`.

---

## Zero-CUDA Direct-Blackwell Architecture

```mermaid
flowchart LR
  HTTP["s16-serve C++20 HTTP/SSE (Chat, Messages, Responses)"] --> RUN["libs16_fast.so Runner (6.28 MiB, 0 CUDA libs)"]
  RUN --> CUBIN["337 Offline sm_121a Kernel Entries (ACQBULK -> PREEXIT, 0 spills)"]
  RUN --> RM["OpenRM / UVM ioctl (580.196.07 & 620.73.04 ABI)"]
  RM --> MEM["RM 0x3e Cached Weights/KV + RM 0x71 Pinned RDMA Slab"]
  CUBIN --> FIFO["4,096-Entry User GPFIFO + QMD v5.0 Graph"]
  FIFO --> BELL["Host-Stepped GPPut + User-Mode MMIO Doorbell"]
  BELL <-->|"371 decode segments/pass, 0 GPU spin"| RDMA["64-Port 200GbE libibverbs RoCEv2 (14 KiB AR16)"]
  BELL --> GPU["GB10 sm_121a Tensor Cores & 273 GB/s LPDDR5X"]
```

| Execution Layer | Zero-CUDA Direct (`BACKEND=direct`, default) | CUDA Reference (`BACKEND=cuda`) | SGLang Container Baseline |
| --- | --- | --- | --- |
| Runtime GPU / Python Stack | Zero `libcuda` / `libcudart` / Python (`ioctl` on `/dev/nvidiactl`, `/dev/nvidia0`, `/dev/nvidia-uvm`) | `libcuda.so.1` + static `libcudart` (`0` Python) | Python + PyTorch + FlashInfer + Triton + CUDA |
| Kernel Packaging & Submission | `337` offline `sm_121a` entries -> `QMD v5.0` (`ACQBULK -> PREEXIT`) + `4,096`-slot `GPFIFO` | `.nv_fatbin` + `cudaGraphLaunch` (`WholePassGraph`) | Python runner + split CUDA Graphs + JIT caches |
| MoE & Attention Sharding | Online `EP=2 / MoE-TP=8` (`448` experts/island, `I=384`) + sharded MLA `Q-A` (`EP=1/TP=16` opt-in) | Same engine code (`build/cuda-ref/`) | Static `EP=8 / MoE-TP=2` + replicated `Q-A` |
| GPU <-> RDMA Collective Handoff | `QMD RELEASE0` ready word + host-stepped `GPPut` & user-mode MMIO doorbell (`0` GPU spin-wait) | `WholePassGraph` + GPU doorbell kernels | Python / custom Verbs / NCCL stream barriers |
| Unified Memory Mapping (`GB10`) | `RM 0x3e` cached weights/KV + coherent `RM 0x71` (`gpuCachingType=0`) RDMA slab (`>= 10.48 GiB` free) | `cudaMalloc` + `cudaHostAlloc` pinned slab | PyTorch caching allocator (`5.10 GiB` min free) |

---

## Deployment Architecture

![16-Node DGX Spark Dual-Island 200GbE Deployment Architecture](docs/deployment-architecture.svg)

- **Dual-island 200GbE fabric.** The 16 nodes provide `2 TiB` of unified memory and 32 physical ports with 64 RoCEv2 rails. Each island connects eight nodes through port `P0` to its own `CRS804-4DDQ` switch. Eight QSFP56 cables pair the nodes across islands through `P1`, providing `1.6 Tb/s` per direction without a switch uplink.
- **Direct LAN access.** The cluster launcher binds Rank 0 to `0.0.0.0:8199` with API key authentication. Clients use the head node’s LAN address. Ranks 1–15 expose no HTTP ports and receive commands over wired RDMA. Use `--loopback-only` for head-local access.
- **Model switching.** Each node stores read-only checkpoints on local NVMe. The deployment checks `fleet.lock` for an idle cluster before switching between 16-node deployments (Kimi K3.1 Pro on Direct or SGLang, GLM-5.4, DeepSeek V4.1 Flash and MAGI-2 482B) and eight-node `TP=8` groups (NemoChonk-Flash-422B).

---

## Quick Start

```bash
# 1. Run host unit tests & roofline simulator (macOS or Linux ARM64, no GPU needed)
make test-all
python3 -m sim.s16sim.cli hindcast

# 2. Build & audit Zero-CUDA Direct (default -> build/) and CUDA reference (build/cuda-ref/) on GB10 (CUDA 13.0+)
make -j8 BACKEND=direct gpu audit && make BACKEND=direct check-direct
make -j8 BACKEND=cuda gpu

# 3. Launch 16-Spark cluster (defaults: EP=2/MoE-TP=8 online shuffle, sharded MLA Q-A, BF16 LM-head)
# Export S16_KEY from a secure source first. Use HTTP only on a trusted LAN.
./scripts/cluster_start.sh --backend direct --config scripts/cluster16.conf.example --apply-gpc-cap --dense-mxfp8   # Online MXFP8 shared projections
./scripts/cluster_start.sh --backend direct --config scripts/cluster16.conf.example --apply-gpc-cap --bf16-dense    # Original BF16 shared layers

# 4. Stop cleanly
./scripts/cluster_stop.sh --config scripts/cluster16.conf.example
```

You can select backend, precision, and layout via `S16_BACKEND=direct|cuda`, `S16_DENSE_PRECISION=mxfp8|bf16`, `S16_MOE_EP1_TP16=0|1`, `S16_MLA_QA_SHARD=1|0`, and `S16_LMHEAD_BF16=1|0`.

| Client | Base URL | Endpoint / Protocol |
| --- | --- | --- |
| Claude Code | `http://<rank-0-host>:8199` | Anthropic `/v1/messages` & `/v1/messages/count_tokens` |
| Orca / OpenCode / OpenAI SDK | `http://<rank-0-host>:8199/v1` | OpenAI `/v1/chat/completions` & `/v1/models` |
| Codex | `http://<rank-0-host>:8199/v1` | OpenAI `/v1/responses` (`wire_api = "responses"`) |

---

## Documentation

[Direct Blackwell Backend](docs/direct-blackwell.md) · [16-Node Qualification Log](docs/direct-qualification.md) · [Roofline & Baselines](docs/roofline-and-targets.md) · [Architecture](docs/architecture.md) · [Kimi K3.1 Math](docs/kimi-k31-math.md) · [RoCEv2 Collectives](docs/k2k8-roce-collectives.md) · [Speculative Decoding](docs/speculative-tree-dspark.md) · [Operations Guide](docs/running-spark16.md) · [Qualification Guide](docs/parity-and-qualification.md) · [Ops Notes](docs/proven-ops-lessons.md)
