# spark16-fast

**English** | [简体中文](README.zh-CN.md)

Run **Kimi K3.1 Pro (2.78T-A104B MoE, 1M context)** + **DSpark** natively across **16 NVIDIA DGX Sparks** without Python, PyTorch, NCCL, SGLang, or the CUDA runtime.

`spark16-fast` defaults to **Zero-CUDA Direct-Blackwell** (`BACKEND=direct`), driving `sm_121a` directly through OpenRM/UVM (`ioctl`), user-mode `GPFIFO`, `QMD v5.0`, and an MMIO doorbell—with zero `libcuda.so.1`, `libcudart`, `libcublas`, or `libnvrtc` loaded at runtime (`16/16` live serving processes verified via `/proc/<pid>/maps`; CUDA `13.0.88` is used offline at build time only, while `BACKEND=cuda` remains available side-by-side). Combined with a 64-port 200GbE ConnectX-7 RoCEv2 transport (`EP=2 / MoE-TP=8`, sharded MLA `Q-A`), exact conditional-confidence `DSpark` tree verification (`W=1 == W=24` bit-exact for both greedy and seeded stochastic sampling), and a built-in C++20 HTTP/SSE server, it reads original model safetensors read-only, fits a `1,049,600`-token sharded KV pool inside `128 GiB` unified memory per node (`>= 10.52 GiB` free), and serves three native agent protocols (`/v1/chat/completions`, `/v1/messages`, `/v1/responses`).

---

## 16-Spark Zero-CUDA Direct E2E Benchmark (2027-01-01)

Measured on the same 16 NVIDIA DGX Spark (`GB10`, `128 GiB` UMA) nodes over dual-port 200GbE ConnectX-7 RoCEv2 under the same `2,200 MHz` transient GPU clock cap, reading the identical `Kimi-K3.1-Pro-DERISKED-v2` (`85018f0b8b8724ae033e283a58e4562b7b6e2584`) and `Kimi-K3.1-Pro-DSpark` (`50f5a10c9385fb9a225c534dda8f7a1f5ae87110`) weights (`1,049,600`-token KV pool, `EP=2 / MoE-TP=8` online intra-island expert shuffle, sharded MLA `Q-A`, lossless `BF16` LM-head, client-side streaming HTTP/SSE). Full qualification log and digests: [16-Node Qualification Log](docs/direct-qualification.md) · [Direct Backend Architecture](docs/direct-blackwell.md).

### 1. Single-Stream (`C=1`) TTFT and E2E / Decode Speed

| Single-Stream Workload | Metric | Zero-CUDA Direct (`2027-01-01`, MXFP8) | Zero-CUDA Direct (`2026-12-30`, Phase 3c) | SGLang (`BF16`) | `2027-01-01` vs Phase 3c / SGLang |
| --- | --- | ---: | ---: | ---: | ---: |
| `python_codegen` (`high` thinking, `2,712` / `2,399` / `4,384` tok) | TTFT, ms | **524.1** | 772.7 | 825.7 | **1.47×** / **1.58×** |
| `python_codegen` (`high` thinking, `2,712` / `2,399` / `4,384` tok) | E2E (Decode), tok/s | **64.74** (**65.71**) | 48.02 (48.90) | 37.31 (37.60) | **1.35×** / **1.74×** |
| `python_codegen` (`max` default, `5,055` / `3,341` / `4,384` tok) | TTFT, ms | **525.1** | 588.2 | 825.7 | **1.12×** / **1.57×** |
| `python_codegen` (`max` default, `5,055` / `3,341` / `4,384` tok) | E2E (Decode), tok/s | **58.45** (**58.87**) | 39.34 (39.67) | 37.31 (37.60) | **1.49×** / **1.57×** |
| `math_reasoning` (`max` default, `2,956` / `2,417` / `3,851` tok) | TTFT, ms | 483.2 | **473.0** | 719.7 | 0.98× / **1.49×** |
| `math_reasoning` (`max` default, `2,956` / `2,417` / `3,851` tok) | E2E (Decode), tok/s | **52.89** (**53.41**) | 33.90 (34.18) | 32.76 (33.00) | **1.56×** / **1.61×** |
| `chinese_qa` (`max` default, `8,192` / `8,192` / `7,307` tok) | TTFT, ms | **379.0** | 428.8 | 586.0 | **1.13×** / **1.55×** |
| `chinese_qa` (`max` default, `8,192` / `8,192` / `7,307` tok) | E2E (Decode), tok/s | **29.45** (**29.48**) | 16.62 (16.63) | 16.14 (16.16) | **1.77×** / **1.82×** |
| `multi_turn_tools` Round 1 (`214` / `214` / `210` tok) | TTFT, ms | **659.4** | 688.9 | 1,104.6 | **1.04×** / **1.68×** |
| `multi_turn_tools` Round 1 (`214` / `214` / `210` tok) | E2E (Decode), tok/s | **44.75** (**52.91**) | 21.60 (24.08) | 23.42 (26.59) | **2.07×** / **1.91×** |
| `multi_turn_tools` Final Turn (`118` / `184` / `182` tok, cached) | TTFT, ms | **264.8** | 335.6 | 492.7 | **1.27×** / **1.86×** |
| `multi_turn_tools` Final Turn (`118` / `184` / `182` tok, cached) | E2E (Decode), tok/s | **41.80** (**45.73**) | 23.21 (24.57) | 23.78 (26.13) | **1.80×** / **1.76×** |
| Non-speculative baseline (`W=1`, `T=0`, `1,024` tok) | E2E (Decode), tok/s | **22.07** (**22.27**) | 15.78 (15.88) | not measured (12.50) | **1.40×** / **1.78×** *(Decode)* |
| `long_code_1k` (`1,024` / `1,024` / `3,072` tok, `T=0`) | TTFT, ms | 435.2 | 469.2 | **418.8** | **1.08×** / 0.96× |
| `long_code_1k` (`1,024` / `1,024` / `3,072` tok, `T=0`) | E2E (Decode), tok/s | **37.06** (**37.62**) | 26.63 (26.94) | 25.48 (25.56) | **1.39×** / **1.45×** |
| `deep_math_proof` (`1,024` / `1,024` / `3,072` tok, `T=0`) | TTFT, ms | **448.5** | 549.5 | 499.5 | **1.23×** / **1.11×** |
| `deep_math_proof` (`1,024` / `1,024` / `3,072` tok, `T=0`) | E2E (Decode), tok/s | **52.01** (**53.17**) | 35.04 (35.68) | 32.60 (32.76) | **1.48×** / **1.60×** |
| `structured_json_spec` (`1,024` / `1,024` / `3,072` tok, `T=0`) | TTFT, ms | 435.4 | 479.7 | **407.8** | **1.10×** / 0.94× |
| `structured_json_spec` (`1,024` / `1,024` / `3,072` tok, `T=0`) | E2E (Decode), tok/s | **37.78** (**38.36**) | 22.93 (23.15) | 26.06 (26.14) | **1.65×** / **1.45×** |
| **3-Case Long-Thinking Mean** (`W=24`, `T=0`, `1,024` tok) | Mean TTFT, ms | **439.7** | 499.5 | 442.0 | **1.14×** / **1.01×** |
| **3-Case Long-Thinking Mean** (`W=24`, `T=0`, `1,024` tok) | Mean E2E (Decode), tok/s | **42.28** (**43.05**) | 28.20 (28.59) | 28.05 (28.15) | **1.50×** / **1.51×** |
| **3-Case Stochastic Mean** (`W=24`, `T=1.0, top_p=0.95`) | Mean E2E (Decode), tok/s | **37.76** (**38.39**) | 24.22 (24.51) | not supported *(greedy only)* | **1.56×** *(6/6 `W=1 == W=24`)* |

**Two-part weight layout**: In the original Kimi K3.1 Pro (`2.78T` MoE) checkpoint, all `896` routed experts (`top_k = 16`, `~2.67T`) are stored natively in 4-bit `MXFP4`, while the shared layers (`~111B`: attention, shared experts, target LM-head, and the 5-layer `DSpark` drafter) are stored in 16-bit `BF16` (`FP8` KV cache). `SGLang (BF16)` and `--bf16-dense` keep those shared layers in original `BF16`, whereas `--dense-mxfp8` (default in the 16-node ops launcher) converts the non-head shared projections in GPU memory at startup to block-32 `MXFP8` while keeping the target LM-head in lossless `BF16` and leaving disk weights untouched.

### 2. Multi-Stream (`C=1 / 4 / 8 / 16 / 32`) Median TTFT and Batch E2E Speed

| Concurrent Workload (`512` tok/stream) | Metric | Zero-CUDA Direct (`2027-01-01`, MXFP8) | Zero-CUDA Direct (`2026-12-30`, Phase 3c) | SGLang (`BF16`) | `2027-01-01` vs Phase 3c / SGLang |
| --- | --- | ---: | ---: | ---: | ---: |
| `C=1` (1 stream) | Batch E2E, tok/s | **35.40** | 27.61 | 23.38 *(short)* / 28.05 *(long)* | **1.28×** / **1.26× – 1.51×** |
| `C=1` (1 stream) | Median TTFT, ms | 439.1 | 544.0 | **416.4** | **1.24×** / 0.95× |
| `C=4` (4 concurrent streams) | Batch E2E, tok/s | **65.86** | 50.85 | 45.95 | **1.30×** / **1.43×** |
| `C=4` (4 concurrent streams) | Median TTFT, ms | **801.4** | 897.1 | 1,498.4 | **1.12×** / **1.87×** |
| `C=8` (8 concurrent streams) | Batch E2E, tok/s | **84.30** | 65.65 | 49.89 | **1.28×** / **1.69×** |
| `C=8` (8 concurrent streams) | Median TTFT, ms | **1,299.8** | 1,627.2 | 1,543.2 | **1.25×** / **1.19×** |
| `C=16` (16 concurrent streams) | Batch E2E, tok/s | **119.41** | 95.80 | not measured *(OOM >8)* | **1.25×** / **2.39×** *(vs SGLang C=8)* |
| `C=16` (16 concurrent streams) | Median TTFT, ms | **2,468.8** | 2,950.2 | not measured *(OOM >8)* | **1.20×** / — |
| `C=32` (32 concurrent streams) | Batch E2E, tok/s | **153.60** | 130.85 | not measured *(OOM >8)* | **1.17×** / **3.08×** *(vs SGLang C=8)* |
| `C=32` (32 concurrent streams) | Median TTFT, ms | **4,362.9** | 5,428.8 | not measured *(OOM >8)* | **1.24×** / — |

### 3. Long-Context TTFT, Cold Startup & System Footprint

| Long-Context / System Metric | Zero-CUDA Direct (`2027-01-01`, MXFP8) | Zero-CUDA Direct (`2026-12-30`, Phase 3c) | SGLang (`BF16`) | `2027-01-01` vs Phase 3c / SGLang |
| --- | ---: | ---: | ---: | ---: |
| `8K` Cold Prefill TTFT, ms (effective prefill tok/s) | **10,442.0** (**784.5**) | 12,249.8 (668.7) | 13,554.0 (604.3) | **1.17×** / **1.30×** |
| `8K` Changed-Question TTFT (`8,112 / 8,192` tok cached), ms | **389.7** *(56.61 E2E / 59.63 Dec)* | 422.7 | 537.0 | **1.08×** / **1.38×** |
| `32K` Cold Prefill TTFT, ms (effective prefill tok/s) | **38,466.5** (**851.9**) | 49,618.7 (660.4) | 50,552.0 (648.2) | **1.29×** / **1.31×** |
| `32K` Changed-Question TTFT (`32,688 / 32,768` tok cached), ms | **373.7** *(51.66 E2E / 54.21 Dec)* | 404.0 | 547.0 | **1.08×** / **1.46×** |
| Cold Startup to `/health` 200 (all 16 nodes), s | 44.6 *(includes EP2/TP8 shuffle)* | **34.2** | 210 – 300 | 0.77× / **4.7× – 6.7×** |
| Min Free Unified Memory per Node (`1M` KV pool), GiB | **10.52 – 10.57** | 9.42 – 10.55 | 5.10 | **+1.10 GiB** / **+5.42 GiB** |
| Max Concurrent Request Slots (`128 GiB` per node) | **64** | **64** | 8 | 1.00× / **8.0× capacity** |
| Peak Board Power-Stage Temperature under Load, °C | 76.2 – 80.2 | **73.8 – 77.7** | 85.5 *(trips @ 112K)* | — / **5.3 – 9.3 °C cooler** |
| 16-Node AllReduce (`14 KiB` BF16), µs | **20.52** | **20.52** | 44.34 *(NCCL ~320)* | 1.00× / **2.16×** *(15.6× vs NCCL)* |
| Runtime Engine Library (`0` CUDA / Python libs) | `6.02 MiB` (`327` `sm_121a` cubins) | **5.49 MiB** (`284` cubins) | ~18 GiB container | — / **>3,000× lighter** |
| Quality (`max` & `high`), Speculative Parity & Retrieval | **4/4 · 6/6 SHA-256 · 4/4 needles** | 3/4 `max` (`4/4` `high`) · 6/6 · 4/4 | Greedy only · 1 API | **Lossless greedy & seeded** |

> **Metric Definitions**: **TTFT** measures client wall time from HTTP dispatch to the first non-empty streamed token (including reasoning deltas). **E2E** divides `completion_tokens` by full request wall time (including TTFT), while **Decode** in parentheses measures `(completion_tokens - 1) / (t_last - t_first)`. **Batch E2E** divides total completion tokens across all concurrent streams by total batch wall time. `BF16` mode (`--bf16-dense`) was not re-measured on the `2027-01-01` build (`2026-12-30` reference numbers remain archived in [docs/direct-qualification.md](docs/direct-qualification.md)).

---

## Key Design Highlights

1. **Zero-CUDA Direct-Blackwell Runtime (`OpenRM/UVM + GPFIFO + QMD v5.0 + MMIO Doorbell`)**
   Offline-compiles `327` `sm_121a` kernel entries (`nvcc --cudart none --cubin`, `0` stack bytes, `0` register spills, audited for `ACQBULK -> PREEXIT` prologues) into a `6.02 MiB` shared engine library with runtime ABI dispatch across OpenRM `580.196.07` (`368 B` GPFIFO) and `620.73.04` (`376 B` GPFIFO). Whole-pass command graphs advance across `371` collective boundaries per decode step via host-stepped `GPPut` + user-mode MMIO doorbells with zero GPU host-semaphore spin-polling.
2. **Online Intra-Island `EP=2 / MoE-TP=8` Shuffle & Bandwidth-Optimal `sm_121a` Kernels**
   At startup, each 8-node switch island redistributes the `EP=8 / MoE-TP=2` source packs in-place over 200GbE into `EP=2 / MoE-TP=8` (`448` experts/island, `I_loc = 384`, zero extra memory), eliminating intra-island expert stragglers (`W=1` jumps `15.88 -> 22.27 tok/s`) with opt-in `EP=1 / MoE-TP=16` (`S16_MOE_EP1_TP16=1`) also supported. Dedicated singleton (`m = 1`) MoE `W13`/`W2 (K=384)` paths, compact tiny-M CSR compaction, coalesced 128-byte MXFP8 loads with two-deep `ld_global_u4_pol` prefetch, and sharded MLA `Q-A` (`S16_MLA_QA_SHARD=1`, freeing `0.50 GiB`/node) drive sustained LPDDR5X utilization across `C=1..32` (`851.9 tok/s` `32K` cold prefill via `SP=16` at `>= 64` rows and dual microbatching).
3. **Aligned 5-Layer `DSpark` Tap Geometry, Conditional Confidence & Exact Renewal-Rate Tree DP**
   Taps the exact 0-indexed Sparse-MLA hidden states (`{75, 79, 83, 87, 91}`), uses true conditional per-position confidence with exact prefix-closed renewal-rate trie DP and tiled 8-CTA Markov top-2 scoring, and combines `DSpark` blocks with lexical suffix extensions up to `W=24`—boosting greedy acceptance from `25%` to `40%` (`3.55 – 3.68 tok/step`) while preserving `6/6` SHA-256 bit-exact `W=1 == W=24` parity for both greedy (`T=0`) and seeded stochastic (`T=1.0, top_p=0.95`, Gumbel-coupled) decoding.
4. **Direct 64-NIC RoCEv2 Collectives, 1M Sharded KV Pool & Three Native Agent APIs**
   Drives all four 200GbE ConnectX-7 ports per Spark via `libibverbs` with arrival-driven L1 prefetching, canonical ARMv8.2 NEON BF16 reductions, and `20.52 µs` 16-node AllReduce. Shards the `1,049,600`-token KV pool across each 8-node island with admission-time page reservations, sub-page Radix snapshots isolated by `cache_salt` (`373.7 ms` `32K` warm TTFT), and native OpenAI Chat, OpenAI Responses, and Anthropic Messages servers (`10/10` native engine, gateway, and CLI tool checks passed).

---

## Zero-CUDA Direct-Blackwell Architecture

```mermaid
flowchart LR
  HTTP["s16-serve C++20 HTTP/SSE (Chat, Messages, Responses)"] --> RUN["libs16_fast.so Runner (6.02 MiB, 0 CUDA libs)"]
  RUN --> CUBIN["327 Offline sm_121a Kernels (ACQBULK -> PREEXIT, 0 spills)"]
  RUN --> RM["OpenRM / UVM ioctl (580.196.07 & 620.73.04 ABI)"]
  RM --> MEM["RM 0x3e Cached Weights/KV + RM 0x71 Pinned RDMA Slab"]
  CUBIN --> FIFO["4,096-Entry User GPFIFO + QMD v5.0 Graph"]
  FIFO --> BELL["Host-Stepped GPPut + User-Mode MMIO Doorbell"]
  BELL <-->|"371 decode segments/pass, 0 GPU spin"| RDMA["64-Port 200GbE libibverbs RoCEv2 (20.52 us AR16)"]
  BELL --> GPU["GB10 sm_121a Tensor Cores & 273 GB/s LPDDR5X"]
```

| Execution Layer | Zero-CUDA Direct (`BACKEND=direct`, default) | CUDA Reference (`BACKEND=cuda`) | SGLang Container Baseline |
| --- | --- | --- | --- |
| Runtime GPU / Python Stack | **Zero `libcuda` / `libcudart` / Python** (`ioctl` on `/dev/nvidiactl`, `/dev/nvidia0`, `/dev/nvidia-uvm`) | `libcuda.so.1` + static `libcudart` (`0` Python) | Python + PyTorch + FlashInfer + Triton + CUDA |
| Kernel Packaging & Submission | `327` offline `sm_121a` cubins -> `QMD v5.0` (`ACQBULK -> PREEXIT`) + `4,096`-slot `GPFIFO` | `.nv_fatbin` + `cudaGraphLaunch` (`WholePassGraph`) | Python runner + split CUDA Graphs + JIT caches |
| MoE & Attention Sharding | Online **`EP=2 / MoE-TP=8`** (`448` experts/island, `I=384`) + sharded MLA `Q-A` (`EP=1/TP=16` opt-in) | Same engine code (`build/cuda-ref/`) | Static `EP=8 / MoE-TP=2` + replicated `Q-A` |
| GPU <-> RDMA Collective Handoff | `QMD RELEASE0` ready word + **host-stepped `GPPut` & user-mode MMIO doorbell** (`0` GPU spin-wait) | `WholePassGraph` + GPU doorbell kernels | Python / custom Verbs / NCCL stream barriers |
| Unified Memory Mapping (`GB10`) | `RM 0x3e` cached weights/KV + coherent `RM 0x71` (`gpuCachingType=0`) RDMA slab (`>= 10.52 GiB` free) | `cudaMalloc` + `cudaHostAlloc` pinned slab | PyTorch caching allocator (`5.10 GiB` min free) |

---

## Deployment Architecture

![16-Node DGX Spark Dual-Island 200GbE Deployment Architecture](docs/deployment-architecture.svg)

- **Dual-island 200GbE fabric with zero inter-switch bottleneck (`2 TiB` unified memory, `32` ports / `64` RoCEv2 HCAs)**: Eight DGX Spark (`GB10`, `128 GiB` UMA) nodes in Island A (`spark-00 .. spark-07`) connect port `P0` (`2 × 100GbE` dual-rail) to Switch A (`CRS804-4DDQ`), and eight nodes in Island B (`spark-08 .. spark-15`) connect `P0` to Switch B. The two switches have **no uplink between them**; every node's second 200GbE port (`P1`) connects 1-to-1 across islands over eight direct QSFP56 DAC cables (`1.6 Tb/s` bi-directional cross-island bandwidth).
- **Single-head loopback control plane (`Rank 0` + 15 headless workers)**: Only **Rank 0 (`spark-07`)** listens on `127.0.0.1` (`:8199` for native `s16-serve`, `:8000` for container engines); worker ranks `1..15` expose zero HTTP ports and receive step commands over a 2-hop wired RDMA ring (`spark-07 → Island A + direct peer spark-11 → Island B`). The control workstation forwards local `:18199` / `:18016` over SSH into Rank 0 and fronts coding agents (`Claude Code`, `Orca`, `Codex`, `OpenCode`) through a local `127.0.0.1:18017` gateway + web-search MCP with zero model weights stored on the workstation.
- **Multi-model local NVMe coexistence & idle-checked switching**: Multiple 1M-context checkpoints live side-by-side read-only on each node's local NVMe under a single `fleet.lock` idle check—spanning full 16-node engines (`spark16-fast` Zero-CUDA Direct **Kimi K3.1 Pro**, SGLang **Kimi K3.1 Pro**, **GLM-5.4**, **DeepSeek V4.1 Flash**, and **MAGI-2 482B** video DiT) plus 8-node `TP=8` sub-rings (**NemoChonk-Flash-422B**).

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
./scripts/cluster_start.sh --backend direct --config scripts/cluster16.conf.example --apply-gpc-cap --dense-mxfp8   # Online MXFP8 shared projections
./scripts/cluster_start.sh --backend direct --config scripts/cluster16.conf.example --apply-gpc-cap --bf16-dense    # Original BF16 shared layers

# 4. Stop cleanly
./scripts/cluster_stop.sh --config scripts/cluster16.conf.example
```

You can select backend, precision, and layout via `S16_BACKEND=direct|cuda`, `S16_DENSE_PRECISION=mxfp8|bf16`, `S16_MOE_EP1_TP16=0|1`, `S16_MLA_QA_SHARD=1|0`, and `S16_LMHEAD_BF16=1|0`.

| Client | Base URL | Endpoint / Protocol |
| --- | --- | --- |
| Claude Code | `http://127.0.0.1:8199` | Anthropic `/v1/messages` & `/v1/messages/count_tokens` |
| Orca / OpenCode / OpenAI SDK | `http://127.0.0.1:8199/v1` | OpenAI `/v1/chat/completions` & `/v1/models` |
| Codex | `http://127.0.0.1:8199/v1` | OpenAI `/v1/responses` (`wire_api = "responses"`) |

---

## Documentation

[Direct Blackwell Backend](docs/direct-blackwell.md) · [16-Node Qualification Log](docs/direct-qualification.md) · [Roofline & Baselines](docs/roofline-and-targets.md) · [Architecture](docs/architecture.md) · [Kimi K3.1 Math](docs/kimi-k31-math.md) · [RoCEv2 Collectives](docs/k2k8-roce-collectives.md) · [Speculative Decoding](docs/speculative-tree-dspark.md) · [Operations Guide](docs/running-spark16.md) · [Qualification Guide](docs/parity-and-qualification.md) · [Ops Notes](docs/proven-ops-lessons.md)
