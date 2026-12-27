# spark16-fast

**English** | [简体中文](README.zh-CN.md)

Run **Kimi K3.1 Pro (2.78T MoE, 1M context)** + **DSpark** natively across **16 NVIDIA DGX Sparks** without Python, PyTorch, NCCL, or SGLang.

`spark16-fast` is a standalone C++20 and CUDA (`sm_121a`) inference engine with a direct 64-port 200GbE ConnectX-7 RoCEv2 transport and a built-in HTTP/SSE server (`15.3 MiB` total). It opens the original model safetensors read-only, shards the 1M-token KV cache across the 16 nodes so up to **64 concurrent requests** fit inside `128 GiB` unified memory per node, and exposes three native agent endpoints (`/v1/chat/completions`, `/v1/messages`, `/v1/responses`).

---

## 16-Spark E2E Benchmark vs. SGLang

Measured on the same 16 NVIDIA DGX Spark (`GB10`) nodes over dual-port 200GbE ConnectX-7 RoCEv2 under the same `2,200 MHz` GPU clock cap, reading the identical `Kimi-K3.1-Pro-DERISKED-v2` (`85018f0b8b8724ae033e283a58e4562b7b6e2584`) and `Kimi-K3.1-Pro-DSpark` (`50f5a10c9385fb9a225c534dda8f7a1f5ae87110`) weights (`1,049,600`-token KV pool, CUDA `13.0.88`, drivers `580.196.07` / `620.73.04`, client-side streaming HTTP):

- **Single-stream (`C=1`) E2E speed & TTFT**: Single-stream E2E speed does **not** reach `2×` SGLang—across all official single-stream tasks it ranges from **`0.89×` to `1.25×`**. It leads on `chinese_qa` (**`20.20` vs `16.14 tok/s`, `1.25×`**), `deep_math_proof` (**`38.20` vs `32.60 tok/s`, `1.17×`**), `python_codegen` (**`43.09` vs `37.31 tok/s`, `1.15×`**), and `math_reasoning` (**`37.34` vs `32.76 tok/s`, `1.14×`**), ties on the 3-case long-thinking mean (**`28.53` vs `28.05 tok/s`, `1.02×`**), and trails SGLang on `long_code_1k` (`22.56` vs **`25.48 tok/s`**, `0.89×`), `structured_json_spec` (`24.82` vs **`26.06 tok/s`**, `0.95×`), `multi_turn_tools` final turn (`21.51` vs **`23.78 tok/s`**, `0.90×`), and uncached short-prompt TTFT (`637–1,039 ms` vs **`408–826 ms`**). With speculative decoding off (`W=1`), raw single-token speed is **`18.80 tok/s` E2E (`19.01` Decode)** in `MXFP8` and **`16.20 tok/s` Decode** in `BF16` vs `12.50 tok/s` on SGLang (**`1.52× / 1.30×`**).
- **Multi-stream (`C=4..32`) batch E2E throughput**: Concurrent batch E2E reaches **`49.26 tok/s` at `C=4`** (`1.07×` vs `45.95`) and **`60.07 tok/s` at `C=8`** (`1.20×` vs `49.89`, although median TTFT is higher at `2,772.8 ms` vs **`1,543.2 ms`**), then scales to **`87.36 tok/s` (`MXFP8`) / `103.20 tok/s` (`BF16`) at `C=16`** and **`117.95 tok/s` at `C=32`** (**`2.36×`** SGLang's `C=8` ceiling; SGLang runs out of memory beyond `C=8`).
- **Long-context TTFT, cold startup & memory headroom**: Cold-starting all 16 nodes to `/health` 200 takes **`31.0 s`** vs `210–300 s` (**`6.8×–9.7×` faster**) while keeping **`8.87–10.18 GiB`** of free unified memory per node (`5.10 GiB` on SGLang) and running `7–11 °C` cooler. At `8K`, changed-question prefix-cache TTFT is **`372.5 ms`** vs `537.0 ms` (**`1.44×` faster**), whereas uncached `8K / 32K` cold prefill (`404.8 / 401.1 tok/s` vs **`604.3 / 648.2 tok/s`**) and `32K` changed-question warm TTFT (`20,766.7 ms` from a `24K` snapshot hit + `8K` tail re-prefill vs **`547.0 ms`**) trail SGLang.

### 1. Single-Stream (`C=1`) TTFT and E2E / Decode Speed

| Single-Stream Workload | Metric | spark16-fast (MXFP8) | spark16-fast (BF16) | SGLang (BF16) | Ratio (MXFP8 / SGLang) |
| --- | --- | ---: | ---: | ---: | ---: |
| `python_codegen` (`3,226` / `4,384` tok) | TTFT, ms | 1,039.1 | not measured | **825.7** | 0.79× |
| `python_codegen` (`3,226` / `4,384` tok) | E2E (Decode), tok/s | **43.09** (**43.74**) | not measured | 37.31 (37.60) | **1.15×** |
| `math_reasoning` (`3,873` / `3,851` tok) | TTFT, ms | 729.5 | not measured | **719.7** | 0.99× |
| `math_reasoning` (`3,873` / `3,851` tok) | E2E (Decode), tok/s | **37.34** (**37.63**) | not measured | 32.76 (33.00) | **1.14×** |
| `chinese_qa` (`8,192` / `7,307` tok) | TTFT, ms | 760.6 | not measured | **586.0** | 0.77× |
| `chinese_qa` (`8,192` / `7,307` tok) | E2E (Decode), tok/s | **20.20** (**20.23**) | not measured | 16.14 (16.16) | **1.25×** |
| `multi_turn_tools` Round 1 (`214` / `210` tok) | TTFT, ms | **1,068.1** | not measured | 1,104.6 | **1.03×** |
| `multi_turn_tools` Round 1 (`214` / `210` tok) | E2E (Decode), tok/s | **25.65** (**29.71**) | not measured | 23.42 (26.59) | **1.10×** |
| `multi_turn_tools` Final Turn (`117` / `182` tok) | TTFT, ms | 1,515.8 | not measured | **492.7** | 0.33× |
| `multi_turn_tools` Final Turn (`117` / `182` tok) | E2E (Decode), tok/s | 21.51 (30.31) | not measured | **23.78** (26.13) | 0.90× |
| Non-speculative baseline (`W=1`, `T=0`, 1 tok/step) | E2E (Decode), tok/s | **18.80** (**19.01**) | not measured (16.20) | not measured (12.50) | **1.52×** *(1.30× BF16)* |
| `long_code_1k` (`1,024` / `3,072` tok, `W=8, T=0`) | TTFT, ms | 636.9 | not measured | **418.8** | 0.66× |
| `long_code_1k` (`1,024` / `3,072` tok, `W=8, T=0`) | E2E (Decode), tok/s | 22.56 (22.86) | not measured | **25.48** (**25.56**) | 0.89× |
| `deep_math_proof` (`1,024` / `3,072` tok, `W=8, T=0`) | TTFT, ms | 677.0 | not measured | **499.5** | 0.74× |
| `deep_math_proof` (`1,024` / `3,072` tok, `W=8, T=0`) | E2E (Decode), tok/s | **38.20** (**39.15**) | not measured | 32.60 (32.76) | **1.17×** |
| `structured_json_spec` (`1,024` / `3,072` tok, `W=8, T=0`) | TTFT, ms | 746.0 | not measured | **407.8** | 0.55× |
| `structured_json_spec` (`1,024` / `3,072` tok, `W=8, T=0`) | E2E (Decode), tok/s | 24.82 (25.25) | not measured | **26.06** (**26.14**) | 0.95× |
| **3-Case Long-Thinking Mean** (`W=8, T=0`) | Mean TTFT, ms | 686.6 | not measured | **442.0** | 0.64× |
| **3-Case Long-Thinking Mean** (`W=8, T=0`) | Mean E2E (Decode), tok/s | **28.53** (**29.09**) | not measured | 28.05 (28.15) | **1.02×** |
| **3-Case Stochastic Mean** (`W=8, T=1.0, top_p=0.95`) | Mean E2E (Decode), tok/s | **28.43** (**28.96**) | not measured | not supported *(greedy only)* | **Bit-exact `W=1 == W=8`** |

**Two-part MoE weight layout**: In the original Kimi K3.1 Pro (`2.78T` MoE) checkpoint, the 384 routed experts (`~2.67T`) are stored natively in 4-bit `MXFP4`, while the shared layers (`~111B`: attention, shared experts, and the `DSpark` drafter) are stored in 16-bit `BF16` (`FP8` KV cache). `SGLang (BF16)` and `spark16-fast (BF16)` run those original weights without lossy conversion, whereas `spark16-fast (MXFP8)` converts the `111B` `BF16` shared and drafter weights in GPU memory at startup into 8-bit block-32 `MXFP8` (lossy online quantization; disk files stay untouched).

### 2. Multi-Stream (`C=1 / 4 / 8 / 16 / 32`) Median TTFT and Batch E2E Speed

| Concurrent Workload (`512` tok/stream) | Metric | spark16-fast (MXFP8) | spark16-fast (BF16) | SGLang (BF16) | Ratio (MXFP8 / SGLang) |
| --- | --- | ---: | ---: | ---: | ---: |
| `C=1` (1 stream) | Batch E2E, tok/s | **30.20** | not measured | 23.38 *(short)* / 28.05 *(long)* | **1.08× – 1.29×** |
| `C=1` (1 stream) | Median TTFT, ms | 641.7 | not measured | **416.4** | 0.65× |
| `C=4` (4 concurrent streams) | Batch E2E, tok/s | **49.26** | not measured | 45.95 | **1.07×** |
| `C=4` (4 concurrent streams) | Median TTFT, ms | 1,556.8 | not measured | **1,498.4** | 0.96× |
| `C=8` (8 concurrent streams) | Batch E2E, tok/s | **60.07** | not measured | 49.89 | **1.20×** |
| `C=8` (8 concurrent streams) | Median TTFT, ms | 2,772.8 | not measured | **1,543.2** | 0.56× |
| `C=16` (16 concurrent streams) | Batch E2E, tok/s | 87.36 | **103.20** *(short batch)* | not measured *(OOM >8)* | **1.75× – 2.07×** *(vs SGLang C=8)* |
| `C=16` (16 concurrent streams) | Median TTFT, ms | **5,202.9** | not measured | not measured *(OOM >8)* | — |
| `C=32` (32 concurrent streams) | Batch E2E, tok/s | **117.95** | not measured | not measured *(OOM >8)* | **2.36×** *(vs SGLang C=8)* |
| `C=32` (32 concurrent streams) | Median TTFT, ms | **10,100.2** | not measured | not measured *(OOM >8)* | — |

### 3. Long-Context TTFT, Cold Startup & System Footprint

| Long-Context / System Metric | spark16-fast (MXFP8) | spark16-fast (BF16) | SGLang (BF16) | Comparison |
| --- | ---: | ---: | ---: | ---: |
| `8K` Cold Prefill TTFT, ms (effective prefill tok/s) | 20,235.4 (404.8) | not measured | **13,554.0** (**604.3**) | 0.67× |
| `8K` Changed-Question TTFT (`8,128/8,196` tok cached), ms | **372.5** | not measured | 537.0 | **1.44× faster** |
| `32K` Cold Prefill TTFT, ms (effective prefill tok/s) | 81,691.5 (401.1) | not measured | **50,552.0** (**648.2**) | 0.62× |
| `32K` Changed-Question TTFT (`24,576/32,768` tok cached), ms | 20,766.7 | not measured | **547.0** | 0.03× *(`8K` tail re-prefilled)* |
| Cold Startup to `/health` 200 (all 16 nodes), s | **31.0** | 31.6 | 210 – 300 | **6.6× – 9.7× faster** |
| Min Free Unified Memory per Node (`1M` KV pool), GiB | **8.87 – 10.18** | 8.84 | 5.10 | **+3.8 – 5.1 GiB** |
| Max Concurrent Request Slots (`128 GiB` per node) | **64** | **64** | 8 | **8.0× capacity** |
| Peak Board Power-Stage Temperature under Load, °C | **74.8 – 78.4** | 76.7 | 85.5 *(trips @ 112K)* | **7 – 11 °C cooler** |
| 16-Node AllReduce (`14 KiB` BF16), µs | **20.52** | **20.52** | 44.34 *(NCCL ~320)* | **2.16×** *(15.6× vs NCCL)* |
| Runtime Footprint & Native Protocols | **15.3 MiB (`0` Python, 3 APIs)** | **15.3 MiB** | ~18 GiB container (1 API) | **>1,100× lighter** |

> **Metric Definitions**: **TTFT** measures client wall time from HTTP request dispatch to the first non-empty streamed token. **E2E** divides `completion_tokens` by full request wall time (including TTFT/prefill), while **Decode** in parentheses measures `(completion_tokens - 1) / (t_last - t_first)` after the first token. **Batch E2E** divides total completion tokens across all concurrent streams by total batch wall time.

---

## Key Design Highlights

1. **Direct 64-NIC RoCEv2 Collectives (`20.52 µs` 16-Node AllReduce)**
   Talks directly to all four 200GbE ConnectX-7 ports per Spark via `libibverbs` (two switch rails inside each 8-node island plus two direct cross-island DAC links), replacing 16-hop NCCL rings (`~320 µs`) with 2-hop and 3-hop topology-aware collectives and zero packet drops.
2. **Startup Precision Switch (`BF16` vs. `MXFP8` Shared Layers)**
   Runs the original `BF16` shared layers + `MXFP4` routed experts losslessly out of the box, or quantizes the `BF16` shared and `DSpark` projections in place at startup into block-32 `MXFP8` (`E4M3 + UE8M0`, keeping `BF16` routers and target `lm_head`, zero extra permanent memory, `4/4` quality-gate verified) to run on `sm_121a` FP8 Tensor Cores.
3. **Bit-Exact Speculative Tree Verification (`T=0` Greedy & `T=1.0` Stochastic)**
   Combines the 16-way sharded 5-layer `DSpark` drafter with prompt n-gram and suffix-automaton lookahead inside pre-warmed whole-pass CUDA Graphs. Outputs match `W=1` bit-for-bit (identical SHA-256) under both greedy and seeded `temperature=1.0, top_p=0.95` sampling.
4. **1M Sharded KV Pool, Prefix Caching & Three Native Agent APIs**
   Shards MLA KV pages across each 8-node switch island (`5.20 KB/tok` per node) with delta-log KDA recurrent state updates and `cache_salt`-isolated radix prefix snapshots. `s16-serve` speaks OpenAI Chat Completions, OpenAI Responses, and Anthropic Messages natively—including streaming parallel tool calls, mid-conversation `system` turns, and JSON Schema grammar constraints.

---

## Deployment Architecture

![16-Node DGX Spark Dual-Island 200GbE Deployment Architecture](docs/deployment-architecture.svg)

- **Dual-island 200GbE fabric with zero inter-switch bottleneck (`2 TiB` unified memory, `32` ports / `64` RoCEv2 HCAs)**: Eight DGX Spark (`GB10`, `128 GiB` UMA) nodes in Island A (`spark-00 .. spark-07`) connect port `P0` (`2 × 100GbE` dual-rail) to Switch A (`CRS804-4DDQ`), and eight nodes in Island B (`spark-08 .. spark-15`) connect `P0` to Switch B. The two switches have **no uplink between them**; instead, every node's second 200GbE port (`P1`) connects 1-to-1 across islands over eight direct QSFP56 DAC cables (`1.6 Tb/s` bi-directional cross-island bandwidth).
- **Single-head loopback control plane (`Rank 0` + 15 headless workers)**: Only **Rank 0 (`spark-07`)** listens on `127.0.0.1` (`:8199` for native `s16-serve`, `:8000` for container engines); worker ranks `1..15` expose zero HTTP ports and receive step commands over a 2-hop wired RDMA ring (`spark-07 → Island A + direct peer spark-11 → Island B`). The control workstation (`macOS` / `Linux`) forwards local `:18199` / `:18016` over SSH into Rank 0 and fronts all coding agents (`Claude Code`, `Orca`, `Codex`, `OpenCode`) through a local `127.0.0.1:18017` gateway + web-search MCP with zero model weights stored on the workstation.
- **Multi-model local NVMe coexistence & idle-checked switching**: Multiple 1M-context checkpoints live side-by-side read-only on each node's local NVMe and share the cluster under a single `fleet.lock` idle check—spanning full 16-node `TP=16` engines (`spark16-fast` native **Kimi K3.1 Pro**, plus SGLang **Kimi K3.1 Pro**, **GLM-5.4**, and **DeepSeek V4.1 Flash**) as well as 8-node `TP=8` sub-rings (**NemoChonk-Flash-422B** on modified vLLM + `MTP-3`, `7.60M`-token `fp8_ds_mla` KV pool across the eight highlighted nodes).

---

## Quick Start

```bash
# 1. Run host unit tests & roofline simulator (macOS or Linux ARM64, no GPU needed)
make test-all
python3 -m sim.s16sim.cli hindcast

# 2. Build sm_121a CUDA kernels & server on GB10 (CUDA 13.0+)
./scripts/bringup_sm121_kernels.sh && make build/s16-serve

# 3. Launch 16-Spark cluster (Rank 0 listens on 127.0.0.1:8199; Ranks 1..15 open zero HTTP ports)
./scripts/cluster_start.sh --config scripts/cluster16.conf.example --apply-gpc-cap --dense-mxfp8   # Online MXFP8 shared layers
./scripts/cluster_start.sh --config scripts/cluster16.conf.example --apply-gpc-cap --bf16-dense    # Original lossless BF16 (default)

# 4. Stop cleanly
./scripts/cluster_stop.sh --config scripts/cluster16.conf.example
```

You can also select the startup precision via `S16_DENSE_PRECISION=mxfp8` or `S16_DENSE_PRECISION=bf16`.

| Client | Base URL | Endpoint / Protocol |
| --- | --- | --- |
| Claude Code | `http://127.0.0.1:8199` | Anthropic `/v1/messages` & `/v1/messages/count_tokens` |
| OpenCode / OpenAI SDK | `http://127.0.0.1:8199/v1` | OpenAI `/v1/chat/completions` & `/v1/models` |
| Codex | `http://127.0.0.1:8199/v1` | OpenAI `/v1/responses` (`wire_api = "responses"`) |

---

## Documentation

[Roofline & Benchmark Details](docs/roofline-and-targets.md) · [Architecture](docs/architecture.md) · [Kimi K3.1 Math](docs/kimi-k31-math.md) · [RoCEv2 Collectives](docs/k2k8-roce-collectives.md) · [Speculative Decoding](docs/speculative-tree-dspark.md) · [Operations Guide](docs/running-spark16.md) · [Qualification Guide](docs/parity-and-qualification.md) · [Ops Notes](docs/proven-ops-lessons.md)
