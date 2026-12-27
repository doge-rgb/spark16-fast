# spark16-fast

**English** | [简体中文](README.zh-CN.md)

Run **Kimi K3.1 Pro (2.78T parameters, 1M context)** + **DSpark** across **16 NVIDIA DGX Sparks** without Python, PyTorch, NCCL, or SGLang.

`spark16-fast` is a standalone C++20 and CUDA (`sm_121a`) inference engine paired with a direct 200GbE ConnectX-7 RoCEv2 transport and a built-in HTTP/SSE server (`15.3 MiB` total). It opens the original model weights read-only, shards the 1M-token KV cache across the 16 nodes so up to **64 concurrent requests** fit inside `128 GiB` unified memory per node, and supports both lossless `BF16` dense projections (`--bf16-dense`) and block-scaled `MXFP8` dense projections on Blackwell Tensor Cores (`--dense-mxfp8`).

---

## 16-Spark Benchmark vs. SGLang

Measured on the same 16 NVIDIA DGX Spark (`GB10`) nodes over dual-port 200GbE ConnectX-7 RoCEv2 at the same `2,200 MHz` GPU clock cap, reading the identical `Kimi-K3.1-Pro-DERISKED-v2` (`85018f0b8b8724ae033e283a58e4562b7b6e2584`) and `Kimi-K3.1-Pro-DSpark` (`50f5a10c9385fb9a225c534dda8f7a1f5ae87110`) weights (`1,049,600`-token KV pool, CUDA `13.0.88`, drivers `580.196.07` / `620.73.04`, streaming HTTP):

- **Single-stream (`C=1`) generation speed**: Code and math tasks reach **`43.74–47.84 tok/s` decode** (**`51.09 tok/s`** visible output) with `--dense-mxfp8` vs `33.00–37.60 tok/s` on SGLang (`28.15 tok/s` long-generation average, **`1.16×–1.70×` faster**). With speculative decoding turned off (`W=1`), raw step speed reaches **`19.01 tok/s`** (`--dense-mxfp8`) and **`16.20 tok/s`** (lossless `--bf16-dense`) vs `12.50 tok/s` on SGLang (**`1.52× / 1.30×` faster**).
- **Multi-stream (`C=4..32`) batch throughput**: 4-way and 8-way concurrent throughput reach **`49.26–51.13 tok/s`** and **`60.07–70.50 tok/s`** vs `45.95` and `49.89 tok/s` on SGLang (**`1.11×` and `1.41×` faster**), and continue scaling to **`105.34 tok/s` at `C=16`** and **`132.14 tok/s` at `C=32`** (**`2.65×`** SGLang's 8-stream ceiling; SGLang runs out of memory beyond `C=8`).
- **Prefix reuse, cold startup & memory headroom**: Asking a new question on a cached `8K` document returns the first token in **`372.5 ms`** vs `537.0 ms` on SGLang (**`1.44×` faster**). Cold-starting all 16 nodes to `/health` 200 takes **`31.0 s`** vs `210–300 s` (**`6.8×–9.7×` faster**) while keeping **`8.87–10.18 GiB`** of free unified memory per node (vs `5.10 GiB`). The only trailing metric is uncached cold long-prompt prefill (`404.8 / 401.1 tok/s` at `8K / 32K` vs `604.3 / 648.2 tok/s` on SGLang).

### 1. Single-Stream (`C=1`) Decode Speed

| Single-Stream Workload | Metric | spark16-fast (MXFP8) | spark16-fast (BF16) | SGLang | Speedup (MXFP8 / BF16) |
| --- | --- | ---: | ---: | ---: | ---: |
| Non-speculative baseline (`W=1`, 1 tok/step) | Decode, tok/s | **19.01** | 16.20 | 12.50 | **1.52× / 1.30×** |
| Python code generation (`512` tok, `W=8`) | Decode, tok/s | **47.84** | 32.25 | 28.15 | **1.70× / 1.15×** |
| Math induction derivation (`512` tok, `W=8`) | Decode, tok/s | **47.83** | — | 28.15 | **1.70×** / — |
| Python stdlib module + unit tests (`3,226` tok) | Decode (Visible), tok/s | **43.74** (**51.09**) | — | 37.60 (46.78) | **1.16×** / — |
| Combinatorics math reasoning (`3,873` tok) | Decode (Visible), tok/s | **37.63** (**46.73**) | — | 33.00 (43.30) | **1.14×** / — |
| 2-round tool calling (`read` → `verify`) | Decode, tok/s | **30.31** | — | 26.59 | **1.14×** / — |
| Chinese architecture Q&A (`8,192` tok) | Decode (Visible), tok/s | **20.23** (**23.05**) | — | 16.16 (18.54) | **1.25×** / — |
| Long thinking average (3 prompts × `1,024` tok, `T=0`) | Mean (Peak), tok/s | **29.09** (**39.15**) | — | 28.15 | **1.03× (1.39× peak)** |
| Stochastic sampling (3 prompts × `1,024` tok, `T=1.0, top_p=0.95`) | Mean (Peak), tok/s | **28.96** (**37.78**) | — | — *(greedy only)* | **Bit-exact `W=1 == W=8`** |

### 2. Multi-Stream (`C=4 / 8 / 16 / 32`) Batch Throughput

| Concurrent Workload | Metric | spark16-fast (MXFP8) | spark16-fast (BF16) | SGLang | Speedup |
| --- | --- | ---: | ---: | ---: | ---: |
| `C=4` (4 concurrent streams) | Batch E2E, tok/s | **49.26 – 51.13** | — | 45.95 | **1.07× – 1.11×** |
| `C=8` (8 concurrent streams) | Batch E2E, tok/s | **60.07 – 70.50** | — | 49.89 | **1.20× – 1.41×** |
| `C=16` (16 concurrent streams) | Batch E2E, tok/s | **87.36 – 105.34** | 103.20 | — *(OOM >8)* | **2.11×** *(vs SGLang C=8)* |
| `C=32` (32 concurrent streams) | Batch E2E, tok/s | **117.95 – 132.14** | — | — *(OOM >8)* | **2.65×** *(vs SGLang C=8)* |

### 3. Long-Context TTFT, Cold Startup & System Footprint

| Long-Context / System Metric | spark16-fast (MXFP8) | spark16-fast (BF16) | SGLang | Comparison |
| --- | ---: | ---: | ---: | ---: |
| `8K` Changed-Question TTFT (prefix cache hit), ms | **372.5** | — | 537.0 | **1.44× faster** |
| `8K` Cold Prefill TTFT, ms (effective prefill tok/s) | 20,235 (404.8) | — | **13,554** (**604.3**) | 0.67× |
| `32K` Cold Prefill TTFT, ms (effective prefill tok/s) | 81,692 (401.1) | — | **50,552** (**648.2**) | 0.62× |
| Cold Startup to `/health` 200 (all 16 nodes), s | **31.0** | 31.6 | 210 – 300 | **6.8× – 9.7× faster** |
| Free Unified Memory per Node (`1M` KV pool loaded), GiB | **8.87 – 10.18** | 8.84 | 5.10 | **+3.8 – 5.1 GiB** |
| Max Concurrent Request Slots (`128 GiB` per node) | **64** | **64** | 8 | **8.0× capacity** |
| Peak Board Power-Stage Temperature under Load, °C | **74.8 – 78.4** | 76.7 | 85.5 *(trips @ 112K)* | **7 – 11 °C cooler** |
| 16-Node AllReduce (`14 KiB` BF16), µs | **20.52** | **20.52** | 44.34 *(NCCL ~320)* | **2.16×** *(15.6× vs NCCL)* |
| Runtime Footprint | **15.3 MiB (`0` Python)** | **15.3 MiB** | ~18 GiB container | **>1,100× lighter** |

> **Metric Definitions**: **TTFT** measures client wall time from HTTP request dispatch to the first non-empty streamed token. **Decode** measures `(completion_tokens - 1) / (t_last - t_first)`, and **Visible** measures output speed after `</think>`. **Batch E2E** divides total completion tokens across all concurrent streams by total batch wall time.

---

## Key Design Highlights

1. **Direct 64-NIC RoCEv2 Collectives (`20.52 µs` 16-Node AllReduce)**
   Talks directly to all four 200GbE ConnectX-7 ports per Spark via `libibverbs` (two switch rails inside each 8-node island plus two direct cross-island DAC links), replacing 16-hop NCCL rings (`~320 µs`) with 2-hop and 3-hop topology-aware collectives and zero packet drops.
2. **One-Flag Dense Precision Switch (`--bf16-dense` vs. `--dense-mxfp8`)**
   Runs lossless `BF16` dense + `MXFP4` routed weights out of the box, or quantizes dense and drafter projections in place at startup to block-32 `MXFP8` (`E4M3 + UE8M0`, zero extra permanent memory, `4/4` quality-gate verified) to run at `214 TFLOPS` on `sm_121a` Tensor Cores.
3. **Bit-Exact Speculative Tree Verification (`T=0` Greedy & `T=1.0` Stochastic)**
   Combines the 16-way sharded 5-layer `DSpark` drafter with prompt n-gram and suffix-automaton lookahead in pre-warmed whole-pass CUDA Graphs. Outputs match `W=1` bit-for-bit (identical SHA-256) under both greedy and seeded `temperature=1.0, top_p=0.95` sampling.
4. **1M Sharded KV Pool, Prefix Caching & Three Native Agent APIs**
   Shards MLA KV pages across each 8-node switch island (`5.20 KB/tok` per node) with delta-log KDA recurrent state updates and `cache_salt`-isolated radix prefix snapshots. `s16-serve` speaks OpenAI Chat Completions, OpenAI Responses, and Anthropic Messages natively—including streaming parallel tool calls, mid-conversation `system` turns, and JSON Schema grammar constraints.

---

## Quick Start

```bash
# 1. Run host unit tests & roofline simulator (macOS or Linux ARM64, no GPU needed)
make test-all
python3 -m sim.s16sim.cli hindcast

# 2. Build sm_121a CUDA kernels & server on GB10 (CUDA 13.0+)
./scripts/bringup_sm121_kernels.sh && make build/s16-serve

# 3. Launch 16-Spark cluster (Rank 0 listens on 127.0.0.1:8199; Ranks 1..15 open zero HTTP ports)
./scripts/cluster_start.sh --config scripts/cluster16.conf.example --apply-gpc-cap --dense-mxfp8   # Fast MXFP8 dense
./scripts/cluster_start.sh --config scripts/cluster16.conf.example --apply-gpc-cap --bf16-dense    # Lossless BF16 dense (default)

# 4. Stop cleanly
./scripts/cluster_stop.sh --config scripts/cluster16.conf.example
```

You can also select the dense precision via `S16_DENSE_PRECISION=mxfp8` or `S16_DENSE_PRECISION=bf16`.

| Client | Base URL | Endpoint / Protocol |
| --- | --- | --- |
| Claude Code | `http://127.0.0.1:8199` | Anthropic `/v1/messages` & `/v1/messages/count_tokens` |
| OpenCode / OpenAI SDK | `http://127.0.0.1:8199/v1` | OpenAI `/v1/chat/completions` & `/v1/models` |
| Codex | `http://127.0.0.1:8199/v1` | OpenAI `/v1/responses` (`wire_api = "responses"`) |

---

## Documentation

[Roofline & Benchmark Details](docs/roofline-and-targets.md) · [Architecture](docs/architecture.md) · [Kimi K3.1 Math](docs/kimi-k31-math.md) · [RoCEv2 Collectives](docs/k2k8-roce-collectives.md) · [Speculative Decoding](docs/speculative-tree-dspark.md) · [Operations Guide](docs/running-spark16.md) · [Qualification Guide](docs/parity-and-qualification.md) · [Ops Notes](docs/proven-ops-lessons.md)
