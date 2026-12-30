# spark16-fast

**English** | [简体中文](README.zh-CN.md)

Run **Kimi K3.1 Pro (2.78T-A104B MoE, 1M context)** + **DSpark** natively across **16 NVIDIA DGX Sparks** without Python, PyTorch, NCCL, SGLang, or the CUDA runtime.

`spark16-fast` defaults to **Zero-CUDA Direct-Blackwell** (`BACKEND=direct`), driving `sm_121a` directly through OpenRM/UVM (`ioctl`), user-mode `GPFIFO`, `QMD v5.0`, and an MMIO doorbell—with zero `libcuda.so.1`, `libcudart`, `libcublas`, or `libnvrtc` loaded at runtime (`16/16` live serving processes verified via `/proc/<pid>/maps`, using the CUDA `13.0.88` toolkit offline at build time only; `BACKEND=cuda` remains available side-by-side). Combined with a 64-port 200GbE ConnectX-7 RoCEv2 transport and a built-in C++20 HTTP/SSE server, it reads the original model safetensors read-only, shards the 1M-token KV pool across the 16 nodes so up to **64 concurrent requests** fit inside `128 GiB` unified memory per node, and serves three native agent protocols (`/v1/chat/completions`, `/v1/messages`, `/v1/responses`).

---

## 16-Spark Zero-CUDA Direct E2E Benchmark (2026-12-30)

Measured on the same 16 NVIDIA DGX Spark (`GB10`, `128 GiB` UMA) nodes over dual-port 200GbE ConnectX-7 RoCEv2 under the same `2,200 MHz` GPU clock cap, reading the identical `Kimi-K3.1-Pro-DERISKED-v2` (`85018f0b8b8724ae033e283a58e4562b7b6e2584`) and `Kimi-K3.1-Pro-DSpark` (`50f5a10c9385fb9a225c534dda8f7a1f5ae87110`) weights (`1,049,600`-token KV pool, `EP=8 / MoE-TP=2`, offline compiler CUDA `13.0.88`, OpenRM drivers `580.196.07` on 15 nodes + `620.73.04` on 1 node, client-side streaming HTTP). Full qualification receipts and method notes: [Direct Backend Architecture](docs/direct-blackwell.md) · [16-Node Qualification Log](docs/direct-qualification.md).

- **Where Zero-CUDA Direct reaches `1.6× – 51.4×` speedup**:
  - **Long-context & multi-turn prefix reuse TTFT**: Sub-page Radix prefix snapshots reuse `32,688 / 32,768` tokens on `32K` changed-question requests, cutting TTFT to **`404.0 ms`** vs `20,766.7 ms` on the `2026-12-27` CUDA build (**`51.4×` faster**) and `547.0 ms` on SGLang (**`1.35×` faster**). On multi-turn agent tool calls (`multi_turn_tools` final turn, `782 / 827` prompt tokens cached), TTFT drops to **`335.6 ms`** (`291.5 ms` at `high` thinking) vs `1,515.8 ms` on CUDA (**`4.52× – 5.20×` faster**) and `492.7 ms` on SGLang (**`1.47× – 1.69×` faster**).
  - **Cold `8K / 32K` prefill & single-stream quality TTFT**: `4,800`-row `SP=16` sequence-parallel prefill (`>= 96` rows) plus 256-row compact island MLA KV broadcast raises `8K / 32K` cold prefill to **`668.7 / 660.4 tok/s`** (**`1.65×` faster than CUDA** `404.8 / 401.1 tok/s`, and ahead of SGLang `604.3 / 648.2 tok/s`), while cutting uncached `quality` TTFT (`428.8 – 688.9 ms`) by **`1.54× – 1.77×` vs CUDA** and **`1.37× – 1.60×` vs SGLang**.
  - **Multi-stream (`C=4..32`) throughput & burst TTFT**: Sliding HTTP burst coalescing packs concurrent arrivals into a single prefill pass per burst, reaching **`51.32 tok/s` (`BF16`) / `50.85 tok/s` (`MXFP8`) at `C=4`** (`897.1 ms` median TTFT, **`1.74× / 1.67×` faster TTFT** than CUDA / SGLang), **`68.59 tok/s` (`BF16`) / `65.65 tok/s` (`MXFP8`) at `C=8`** (**`1.37×` vs SGLang**), **`95.80 tok/s` at `C=16`**, and **`130.85 tok/s` at `C=32`** (**`2.62×` SGLang's `49.89 tok/s` `C=8` OOM ceiling**, with **`1.74× – 1.86×` faster median TTFT** than CUDA across `C=4..32`).
- **Why single-stream (`C=1`) E2E (`16.6 – 48.0 tok/s`) does not reach `2×` SGLang**:
  - Unlike single-Spark `35B-A3B` models (`~1.9 GB` active weights), Kimi K3.1 Pro activates **`~104B` parameters per token** (`8` of `384` routed `MXFP4` experts + `~111B` shared layers across `93` layers, streaming **`~3.4 – 4.2 GB` per step per node**). On GB10's **`273 GB/s` LPDDR5X** unified memory bus (`~215 – 230 GB/s` sustained), a non-speculative forward pass (`W=1`) is physically DRAM-bandwidth-bound at **`~55 – 63 ms` (`15.78 tok/s` E2E Direct `MXFP8` / `13.71 tok/s` Direct `BF16` vs `12.50 tok/s` SGLang Decode)**. With 1-block `DSpark` tree verification (`W=24`, `3.9 ms` draft), single-stream E2E spans **`0.88× – 1.29×` vs SGLang** (`28.20` vs `28.05 tok/s` on the 3-case long-thinking mean, `39.34 tok/s` at default `max` thinking and **`48.02 tok/s`** at matched `high` thinking on `python_codegen` vs `37.31 tok/s` on SGLang). Direct's coherent system-aperture doorbell barrier (`gpuCachingType = 0` on integrated GB10) adds `~3–5 ms/step` relative to the `2026-12-27` CUDA Graph build on raw `C=1` decode while eliminating `9.8 MiB` of CUDA runtime binaries and delivering large prefill, prefix-cache, and multi-stream gains.

### 1. Single-Stream (`C=1`) TTFT and E2E / Decode Speed

| Single-Stream Workload | Metric | Zero-CUDA Direct (MXFP8) | Zero-CUDA Direct (BF16) | CUDA Ref (MXFP8, 2026-12-27) | SGLang (BF16) | Direct MXFP8 vs CUDA / SGLang |
| --- | --- | ---: | ---: | ---: | ---: | ---: |
| `python_codegen` (`3,341` / `3,226` / `4,384` tok) | TTFT, ms | **588.2** | not measured | 1,039.1 | 825.7 | **1.77×** / **1.40×** |
| `python_codegen` (`3,341` / `3,226` / `4,384` tok) | E2E (Decode), tok/s | 39.34 (39.67) | not measured | **43.09** (**43.74**) | 37.31 (37.60) | 0.91× / **1.05×** |
| `math_reasoning` (`2,417` / `3,873` / `3,851` tok) | TTFT, ms | **473.0** | not measured | 729.5 | 719.7 | **1.54×** / **1.52×** |
| `math_reasoning` (`2,417` / `3,873` / `3,851` tok) | E2E (Decode), tok/s | 33.90 (34.18) | not measured | **37.34** (**37.63**) | 32.76 (33.00) | 0.91× / **1.03×** |
| `chinese_qa` (`8,192` / `8,192` / `7,307` tok) | TTFT, ms | **428.8** | not measured | 760.6 | 586.0 | **1.77×** / **1.37×** |
| `chinese_qa` (`8,192` / `8,192` / `7,307` tok) | E2E (Decode), tok/s | 16.62 (16.63) | not measured | **20.20** (**20.23**) | 16.14 (16.16) | 0.82× / **1.03×** |
| `multi_turn_tools` Round 1 (`214` / `214` / `210` tok) | TTFT, ms | **688.9** | not measured | 1,068.1 | 1,104.6 | **1.55×** / **1.60×** |
| `multi_turn_tools` Round 1 (`214` / `214` / `210` tok) | E2E (Decode), tok/s | 21.60 (24.08) | not measured | **25.65** (**29.71**) | 23.42 (26.59) | 0.84× / 0.92× |
| `multi_turn_tools` Final Turn (`184` / `117` / `182` tok) | TTFT, ms | **335.6** | not measured | 1,515.8 | 492.7 | **4.52×** / **1.47×** |
| `multi_turn_tools` Final Turn (`184` / `117` / `182` tok) | E2E (Decode), tok/s | 23.21 (24.57) | not measured | 21.51 (**30.31**) | **23.78** (26.13) | **1.08×** / 0.98× |
| Non-speculative baseline (`W=1`, `T=0`, 1 tok/step) | E2E (Decode), tok/s | 15.78 (15.88) | 13.71 (13.79) | **18.80** (**19.01**) | not measured (12.50) | 0.84× / **1.27×** *(Decode)* |
| `long_code_1k` (`1,024` / `3,072` tok, `T=0`) | TTFT, ms | 469.2 | 500.4 | 636.9 | **418.8** | **1.36×** / 0.89× |
| `long_code_1k` (`1,024` / `3,072` tok, `T=0`) | E2E (Decode), tok/s | **26.63** (**26.94**) | 21.37 (21.57) | 22.56 (22.86) | 25.48 (25.56) | **1.18×** / **1.05×** |
| `deep_math_proof` (`1,024` / `3,072` tok, `T=0`) | TTFT, ms | 549.5 | 519.2 | 677.0 | **499.5** | **1.23×** / 0.91× |
| `deep_math_proof` (`1,024` / `3,072` tok, `T=0`) | E2E (Decode), tok/s | 35.04 (35.68) | 33.13 (33.67) | **38.20** (**39.15**) | 32.60 (32.76) | 0.92× / **1.07×** |
| `structured_json_spec` (`1,024` / `3,072` tok, `T=0`) | TTFT, ms | 479.7 | 494.6 | 746.0 | **407.8** | **1.56×** / 0.85× |
| `structured_json_spec` (`1,024` / `3,072` tok, `T=0`) | E2E (Decode), tok/s | 22.93 (23.15) | 22.50 (22.73) | 24.82 (25.25) | **26.06** (**26.14**) | 0.92× / 0.88× |
| **3-Case Long-Thinking Mean** (`T=0`) | Mean TTFT, ms | 499.5 | 504.8 | 686.6 | **442.0** | **1.37×** / 0.88× |
| **3-Case Long-Thinking Mean** (`T=0`) | Mean E2E (Decode), tok/s | 28.20 (28.59) | 25.67 (25.99) | **28.53** (**29.09**) | 28.05 (28.15) | 0.99× / **1.01×** |
| **3-Case Stochastic Mean** (`T=1.0, top_p=0.95`) | Mean E2E (Decode), tok/s | 24.22 (24.51) | 24.45 (24.76) | **28.43** (**28.96**) | not supported *(greedy only)* | **Bit-exact `W=1 == W=24`** |

**Two-part MoE weight layout**: In the original Kimi K3.1 Pro (`2.78T` MoE) checkpoint, the 384 routed experts (`~2.67T`) are stored natively in 4-bit `MXFP4`, while the shared layers (`~111B`: attention, shared experts, and the `DSpark` drafter) are stored in 16-bit `BF16` (`FP8` KV cache). `SGLang (BF16)` and `Zero-CUDA Direct (BF16)` run those original target weights without lossy conversion (quantizing only proposal-only `DSpark` draft projections), whereas `MXFP8` mode converts the `111B` `BF16` shared projections in GPU memory at startup into 8-bit block-32 `MXFP8` while leaving disk files untouched.

**Thinking budget note**: Table 1 reports `spark16-fast` quality tasks with zero request overrides (`max` thinking, `8,192`-token cap), where `W=24` passes `3/4` gates (`chinese_qa` spends `8,170` tokens inside `<think>` before hitting `8,192`, while `W=1` finishes naturally at `8,102` tokens and passes `4/4`). At `reasoning_effort = "high"` (matching SGLang's `high`-thinking setup and the desktop gateway default), `Zero-CUDA Direct (MXFP8)` passes **`4/4`** cleanly—reaching **`48.02 tok/s` E2E (`48.90` Decode, `772.7 ms` TTFT, `1.29×` vs SGLang)** on `python_codegen`, **`16.76 tok/s` (`453.2 ms` TTFT, `5,930` tokens)** on `chinese_qa`, and **`291.5 ms` TTFT (`5.20× / 1.69×` faster)** on `multi_turn_tools` final turn.

### 2. Multi-Stream (`C=1 / 4 / 8 / 16 / 32`) Median TTFT and Batch E2E Speed

| Concurrent Workload (`512` tok/stream) | Metric | Zero-CUDA Direct (MXFP8) | Zero-CUDA Direct (BF16) | CUDA Ref (MXFP8, 2026-12-27) | SGLang (BF16) | Direct MXFP8 vs CUDA / SGLang |
| --- | --- | ---: | ---: | ---: | ---: | ---: |
| `C=1` (1 stream) | Batch E2E, tok/s | 27.61 | 25.14 | **30.20** | 23.38 *(short)* / 28.05 *(long)* | 0.91× / 0.98× – **1.18×** |
| `C=1` (1 stream) | Median TTFT, ms | 544.0 | 551.8 | 641.7 | **416.4** | **1.18×** / 0.77× |
| `C=4` (4 concurrent streams) | Batch E2E, tok/s | 50.85 | **51.32** | 49.26 | 45.95 | **1.03×** / **1.11×** *(BF16 **1.12×**)* |
| `C=4` (4 concurrent streams) | Median TTFT, ms | **897.1** | 1,031.1 | 1,556.8 | 1,498.4 | **1.74×** / **1.67×** |
| `C=8` (8 concurrent streams) | Batch E2E, tok/s | 65.65 | **68.59** | 60.07 | 49.89 | **1.09×** / **1.32×** *(BF16 **1.37×**)* |
| `C=8` (8 concurrent streams) | Median TTFT, ms | 1,627.2 | 1,757.0 | 2,772.8 | **1,543.2** | **1.70×** / 0.95× |
| `C=16` (16 concurrent streams) | Batch E2E, tok/s | **95.80** | 95.30 | 87.36 | not measured *(OOM >8)* | **1.10×** / **1.92×** *(vs SGLang C=8)* |
| `C=16` (16 concurrent streams) | Median TTFT, ms | **2,950.2** | 3,217.2 | 5,202.9 | not measured *(OOM >8)* | **1.76×** / — |
| `C=32` (32 concurrent streams) | Batch E2E, tok/s | **130.85** | not measured | 117.95 | not measured *(OOM >8)* | **1.11×** / **2.62×** *(vs SGLang C=8)* |
| `C=32` (32 concurrent streams) | Median TTFT, ms | **5,428.8** | not measured | 10,100.2 | not measured *(OOM >8)* | **1.86×** / — |

### 3. Long-Context TTFT, Cold Startup & System Footprint

| Long-Context / System Metric | Zero-CUDA Direct (MXFP8) | Zero-CUDA Direct (BF16) | CUDA Ref (MXFP8, 2026-12-27) | SGLang (BF16) | Direct MXFP8 vs CUDA / SGLang |
| --- | ---: | ---: | ---: | ---: | ---: |
| `8K` Cold Prefill TTFT, ms (effective prefill tok/s) | **12,249.8** (**668.7**) | not measured | 20,235.4 (404.8) | 13,554.0 (604.3) | **1.65×** / **1.11×** |
| `8K` Changed-Question TTFT (`8,112 / 8,192` tok cached), ms | 422.7 | not measured | **372.5** | 537.0 | 0.88× / **1.27×** |
| `32K` Cold Prefill TTFT, ms (effective prefill tok/s) | **49,618.7** (**660.4**) | not measured | 81,691.5 (401.1) | 50,552.0 (648.2) | **1.65×** / **1.02×** |
| `32K` Changed-Question TTFT (`32,688 / 32,768` tok cached), ms | **404.0** | not measured | 20,766.7 | 547.0 | **51.40×** / **1.35×** |
| Cold Startup to `/health` 200 (all 16 nodes), s | 34.2 | 34.2 | **31.0** | 210 – 300 | 0.91× / **6.1× – 8.8×** |
| Min Free Unified Memory per Node (`1M` KV pool), GiB | 9.42 – 10.55 | **9.46 – 10.69** | 8.87 – 10.18 | 5.10 | **+0.55 GiB** / **+4.3 – 5.6 GiB** |
| Max Concurrent Request Slots (`128 GiB` per node) | **64** | **64** | **64** | 8 | 1.00× / **8.0× capacity** |
| Peak Board Power-Stage Temperature under Load, °C | **73.8 – 77.7** | 73.6 – 78.1 | 74.8 – 78.4 | 85.5 *(trips @ 112K)* | **0.7 °C cooler** / **8 – 12 °C cooler** |
| 16-Node AllReduce (`14 KiB` BF16), µs | **20.52** | **20.52** | **20.52** | 44.34 *(NCCL ~320)* | 1.00× / **2.16×** *(15.6× vs NCCL)* |
| Runtime Footprint & Native Protocols | **5.49 MiB (`0` CUDA libs, 3 APIs)** | **5.49 MiB** | 15.3 MiB (3 APIs) | ~18 GiB container (1 API) | **2.79×** / **>3,300× lighter** |
| Speculative Parity (`W=1 == W=24`) & Agent Tool Gate | **6/6 SHA-256 · 15/15 tools** | **6/6 SHA-256** | 6/6 (`W=8`) · 15/15 | Greedy only · 1 API | **Lossless greedy & seeded** |

> **Metric Definitions**: **TTFT** measures client wall time from HTTP request dispatch to the first non-empty streamed token (including reasoning deltas). **E2E** divides `completion_tokens` by full request wall time (including TTFT/prefill), while **Decode** in parentheses measures `(completion_tokens - 1) / (t_last - t_first)` after the first token. **Batch E2E** divides total completion tokens across all concurrent streams by total batch wall time.

---

## Key Design Highlights

1. **Zero-CUDA Direct-Blackwell Runtime (`OpenRM/UVM + GPFIFO + QMD v5.0 + MMIO Doorbell`)**
   Offline-compiles `284` `sm_121a` kernels (`nvcc --cudart none --cubin`, `0` stack / `0` register spills, audited for `ACQBULK -> PREEXIT` programmatic dependent launch prologues) into a standalone `5.49 MiB` shared image with runtime ABI dispatch across OpenRM `580.196.07` (`368 B` GPFIFO) and `620.73.04` (`376 B` GPFIFO). Pre-recorded multi-segment command graphs advance across 419 collective boundaries per pass via host-stepped `GPPut` + user-mode MMIO doorbells (`2.38 µs` replay, zero GPU host-semaphore spin-polling).
2. **Direct 64-NIC RoCEv2 Collectives (`20.52 µs` 16-Node AllReduce)**
   Talks directly to all four 200GbE ConnectX-7 ports per Spark via `libibverbs` (two switch rails inside each 8-node island plus two direct cross-island DAC links), replacing 16-hop NCCL rings (`~320 µs`) with 2-hop and 3-hop topology-aware collectives, `SP=16` sequence-parallel prefill (`>= 96` rows), and 256-row compact island MLA KV broadcast.
3. **1-Block `DSpark` + Lexical Tree Verification & Dual-Backend Coexistence**
   Combines a 16-way sharded five-layer `DSpark` block (`3.9 ms` draft), prompt lookup, and a parameterized suffix automaton up to `W=24` tree nodes (`W=6` at `C=4`, `W=4` at `C >= 8`), verified bit-for-bit against `W=1` across both greedy (`T=0`) and seeded stochastic (`T=1.0, top_p=0.95`) sampling. One codebase builds both `BACKEND=direct` (`build/`) and `BACKEND=cuda` (`build/cuda-ref/`), with `--dense-mxfp8` and `--bf16-dense` selectable at startup.
4. **1M Sharded KV Pool, Sub-Page Radix Snapshots & Three Native Agent APIs**
   Shards MLA KV pages across each 8-node switch island (`5.20 KB/tok` per node) with delta-log KDA recurrent state replay, sub-page Radix prefix snapshots isolated by `cache_salt`, and sliding HTTP burst coalescing. `s16-serve` natively implements OpenAI Chat Completions, OpenAI Responses, and Anthropic Messages—covering streaming parallel tool calls, mid-conversation `system` turns, and JSON Schema grammar constraints (`15/15` live agent verification).

---

## Zero-CUDA Direct-Blackwell Architecture

```mermaid
flowchart LR
  HTTP["s16-serve C++20 HTTP/SSE (Chat, Messages, Responses)"] --> RUN["libs16_fast.so Runner (5.49 MiB, 0 CUDA libs)"]
  RUN --> CUBIN["284 Offline sm_121a Kernels (ACQBULK -> PREEXIT, 0 spills)"]
  RUN --> RM["OpenRM / UVM ioctl (580.196.07 & 620.73.04 ABI)"]
  RM --> MEM["RM 0x3e Cached Weights/KV + RM 0x71 Pinned RDMA Slab"]
  CUBIN --> FIFO["4,096-Entry User GPFIFO + QMD v5.0 Graph"]
  FIFO --> BELL["Host-Stepped GPPut + User-Mode MMIO Doorbell"]
  BELL <-->|"419 segments/pass, 0 GPU spin"| RDMA["64-Port 200GbE libibverbs RoCEv2 (20.52 us AR16)"]
  BELL --> GPU["GB10 sm_121a Tensor Cores & 273 GB/s LPDDR5X"]
```

| Execution Layer | Zero-CUDA Direct (`BACKEND=direct`, default) | CUDA Reference (`BACKEND=cuda`) | SGLang Container Baseline |
| --- | --- | --- | --- |
| Runtime GPU / Python Stack | **Zero `libcuda` / `libcudart` / Python** (`ioctl` on `/dev/nvidiactl`, `/dev/nvidia0`, `/dev/nvidia-uvm`) | `libcuda.so.1` + static `libcudart` (`0` Python) | Python + PyTorch + FlashInfer + Triton + CUDA |
| Kernel Packaging & Submission | `284` offline `sm_121a` cubins -> `QMD v5.0` (`ACQBULK -> PREEXIT`) + `4,096`-slot `GPFIFO` | `.nv_fatbin` + `cudaGraphLaunch` (`WholePassGraph`) | Python runner + split CUDA Graphs + JIT caches |
| GPU <-> RDMA Collective Handoff | `QMD RELEASE0` ready word + **host-stepped `GPPut` & user-mode MMIO doorbell** (`0` GPU spin-wait) | `WholePassGraph` + GPU doorbell kernels polling host `cpu_done_seq` | Python / custom Verbs / NCCL stream barriers |
| Unified Memory Mapping (`GB10`) | `RM 0x3e` device-cached weights/KV (`2 MiB` elastic slabs) + coherent `RM 0x71` (`gpuCachingType=0`) RDMA slab | `cudaMalloc` + `cudaHostAlloc` pinned collective slab | PyTorch caching allocator (`5.10 GiB` min free) |
| Driver ABI & Deployed Bundle | Runtime dispatch across OpenRM `580.196.07` (`368 B`) & `620.73.04` (`376 B`) · **`5.49 MiB`** | Driver `libcuda.so.1` · `15.3 MiB` (`build/cuda-ref/`) | Container image · `~18 GiB` |

---

## Deployment Architecture

![16-Node DGX Spark Dual-Island 200GbE Deployment Architecture](docs/deployment-architecture.svg)

- **Dual-island 200GbE fabric with zero inter-switch bottleneck (`2 TiB` unified memory, `32` ports / `64` RoCEv2 HCAs)**: Eight DGX Spark (`GB10`, `128 GiB` UMA) nodes in Island A (`spark-00 .. spark-07`) connect port `P0` (`2 × 100GbE` dual-rail) to Switch A (`CRS804-4DDQ`), and eight nodes in Island B (`spark-08 .. spark-15`) connect `P0` to Switch B. The two switches have **no uplink between them**; instead, every node's second 200GbE port (`P1`) connects 1-to-1 across islands over eight direct QSFP56 DAC cables (`1.6 Tb/s` bi-directional cross-island bandwidth).
- **Single-head loopback control plane (`Rank 0` + 15 headless workers)**: Only **Rank 0 (`spark-07`)** listens on `127.0.0.1` (`:8199` for native `s16-serve`, `:8000` for container engines); worker ranks `1..15` expose zero HTTP ports and receive step commands over a 2-hop wired RDMA ring (`spark-07 → Island A + direct peer spark-11 → Island B`). The control workstation (`macOS` / `Linux`) forwards local `:18199` / `:18016` over SSH into Rank 0 and fronts all coding agents (`Claude Code`, `Orca`, `Codex`, `OpenCode`) through a local `127.0.0.1:18017` gateway + web-search MCP with zero model weights stored on the workstation.
- **Multi-model local NVMe coexistence & idle-checked switching**: Multiple 1M-context checkpoints live side-by-side read-only on each node's local NVMe and share the cluster under a single `fleet.lock` idle check—spanning full 16-node `TP=16` engines (`spark16-fast` Zero-CUDA Direct **Kimi K3.1 Pro**, plus SGLang **Kimi K3.1 Pro**, **GLM-5.4**, and **DeepSeek V4.1 Flash**) as well as 8-node `TP=8` sub-rings (**NemoChonk-Flash-422B** on modified vLLM + `MTP-3`, `7.60M`-token `fp8_ds_mla` KV pool across the eight highlighted nodes).

---

## Quick Start

```bash
# 1. Run host unit tests & roofline simulator (macOS or Linux ARM64, no GPU needed)
make test-all
python3 -m sim.s16sim.cli hindcast

# 2. Build & audit Zero-CUDA Direct (default -> build/) and CUDA reference (build/cuda-ref/) on GB10 (CUDA 13.0+)
make -j8 BACKEND=direct gpu audit && make BACKEND=direct check-direct
make -j8 BACKEND=cuda gpu

# 3. Launch 16-Spark cluster (Rank 0 listens on 127.0.0.1:8199; Ranks 1..15 open zero HTTP ports)
./scripts/cluster_start.sh --backend direct --config scripts/cluster16.conf.example --apply-gpc-cap --dense-mxfp8   # Online MXFP8 shared layers
./scripts/cluster_start.sh --backend direct --config scripts/cluster16.conf.example --apply-gpc-cap --bf16-dense    # Original BF16 shared layers

# 4. Stop cleanly
./scripts/cluster_stop.sh --config scripts/cluster16.conf.example
```

You can also select the backend and shared-layer precision via `S16_BACKEND=direct|cuda` and `S16_DENSE_PRECISION=mxfp8|bf16`.

| Client | Base URL | Endpoint / Protocol |
| --- | --- | --- |
| Claude Code | `http://127.0.0.1:8199` | Anthropic `/v1/messages` & `/v1/messages/count_tokens` |
| Orca / OpenCode / OpenAI SDK | `http://127.0.0.1:8199/v1` | OpenAI `/v1/chat/completions` & `/v1/models` |
| Codex | `http://127.0.0.1:8199/v1` | OpenAI `/v1/responses` (`wire_api = "responses"`) |

---

## Documentation

[Direct Blackwell Backend](docs/direct-blackwell.md) · [16-Node Qualification Log](docs/direct-qualification.md) · [Roofline & Baselines](docs/roofline-and-targets.md) · [Architecture](docs/architecture.md) · [Kimi K3.1 Math](docs/kimi-k31-math.md) · [RoCEv2 Collectives](docs/k2k8-roce-collectives.md) · [Speculative Decoding](docs/speculative-tree-dspark.md) · [Operations Guide](docs/running-spark16.md) · [Qualification Guide](docs/parity-and-qualification.md) · [Ops Notes](docs/proven-ops-lessons.md)
