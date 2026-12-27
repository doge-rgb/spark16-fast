# spark16-fast

Native C++20 / CUDA `sm_121a` / `libibverbs` RoCEv2 inference engine for **Kimi K3.1 Pro (2.78T, 1M context)** + **DSpark** across 16 NVIDIA DGX Spark (`GB10`) nodes — zero Python runtime, zero PyTorch, zero SGLang.

**English** · [中文说明](README.zh-CN.md) · [Roofline & Architecture](docs/roofline-and-targets.md)

---

### 1. 16-Spark Measured Comparison (`Kimi-K3.1-Pro-DERISKED-v2` + `DSpark`)

Matched 16-node `GB10` (`sm_121a`, `2,200 MHz` GPC cap, dual-port 200GbE ConnectX-7 $K_2 \square K_8$ RoCEv2, CUDA `13.0.88`, drivers `580.196.07` / `620.73.04`) streaming HTTP measurements on identical target (`85018f0b8b8724ae033e283a58e4562b7b6e2584`) and `DSpark` draft (`50f5a10c9385fb9a225c534dda8f7a1f5ae87110`) weights (`EP=8, MoE-TP=2`, `1,049,600`-token `OwnerCache` KV pool; `--dense-mxfp8` `4/4` quality-verified with matched `--bf16-dense` A/B noted) ([details](docs/roofline-and-targets.md)):

| Dimension / Workload | `spark16-fast` | SGLang (`R6v5` / `R6v4` / `R6v2` / `R3`) | `spark16-fast` vs. SGLang |
| :--- | ---: | ---: | ---: |
| Cold-start readiness (`1.45 TiB` weights, 16 nodes), s | **31.0 – 31.6** | 210 – 300 | **6.6× – 9.7× faster** |
| Runtime image / host dependency footprint | **15.3 MiB (`0` Python)** | ~18 GiB container | **>1,100× lighter** |
| Min free UMA headroom (`1M` KV pool loaded), GiB | **8.87 – 10.18** | 5.10 | **+3.77 – 5.08 GiB (2.0×)** |
| Max concurrent request slots (`128 GiB` UMA) | **64** | 8 *(KDA state OOM >8)* | **8.0× capacity** |
| 16-node `AR16` collective (`14 KiB` BF16), µs | **20.52** *(p99 26.26)* | 44.34 *(NCCL ~320)* | **2.16×** *(15.6× vs NCCL)* |
| 1-hop `PAIR_AG16` / `OwnerCache` gather, µs | **8.36 / 13.46** | 13.87 / ~28.0 | **1.66× / 2.08×** |
| Narrow-`M` `TP=16` GEMM / `MXFP8 × MXFP4` MoE, GB/s | **196–257 / 236–242** | 140–184 / 215–240 | **1.25–1.40× / 1.05×** |
| Peak VRM `acpitz` under sustained load, °C | **74.8 – 78.4** *(`0` trips)* | 85.5 *(trips @ 112K tok)* | **−7.1 to −10.7 °C safer** |
| `C=1` non-speculative decode (`W=1`), tok/s | **19.01** *(BF16: **16.20**)* | 12.50 | **1.52×** *(BF16: **1.30×**)* |
| `C=1` code / math speculative decode (`W=8`), tok/s | **43.74 – 47.84** *(vis **51.09**; BF16: **32.25**)* | 33.00 – 37.60 *(R6v4 mean: 28.15)* | **1.16× – 1.70×** |
| `C=1` 4-gate quality (`math` / `code` / `tools` / `zh`), tok/s | **37.63 / 43.74 / 30.31 / 20.23** | 33.00 / 37.60 / 26.59 / 16.16 | **1.14× / 1.16× / 1.14× / 1.25×** |
| `C=1` `1,024`-tok greedy / stochastic (`T=1.0, p=0.95`), tok/s | **29.09 (39.15 max) / 28.96 (37.78 max)** | 28.15 / — *(greedy-only)* | **1.03–1.39× + stochastic `W=8`** |
| `C=4` / `C=8` matched-concurrency decode, tok/s | **49.26 – 51.13 / 60.07 – 70.50** | 45.95 / 49.89 | **1.07–1.11× / 1.20–1.41×** |
| `C=16` / `C=32` high-concurrency decode, tok/s | **87.36 – 105.34 / 117.95 – 132.14** | — *(max C=8: 49.89)* | **2.11× – 2.65× vs. C=8 peak** |
| `8K` warm changed-question prefix-reuse TTFT, ms | **372.5** | 537.0 | **1.44× faster** |
| `8K` / `32K` cold prefill (`EP=8, MoE-TP=2`), tok/s | 404.8 / 401.1 | **604.3 / 648.2** | 0.67× / 0.62× |
| Speculative output determinism (`T=0` & `T=1.0`) | **Bit-exact SHA-256 (`W=1 == W=8`)** | Greedy-only `DSpark8` | **Stochastic lossless parity** |
| Native HTTP/SSE APIs (`Chat`, `Messages`, `Responses`) | **3 native C++20 APIs** | 1 (`/v1/chat/completions`) | **Direct Claude / Codex** |

### 2. Core Capabilities

- **Zero-framework C++20 + `sm_121a` PTX runtime:** Direct `O_RDONLY` loading of `part16` SafeTensors or `.s16p` (`S16PACK1`) packs into device memory with `0` writes to model storage, one-flag dense precision toggle (`--bf16-dense` lossless default vs. `--dense-mxfp8` `214 TFLOPS` block-32 `E4M3+UE8M0` in-place quantization), `OwnerCache` (`5.20 KB/tok/rank` MLA+DSA KV), FP32 Delta-Log KDA tree state commit, and `HybridRadixPrefixCache` (`cache_salt` tenant isolation).
- **Lossless `Tree-DSpark` + `SAM` + `PLD` speculation:** 16-way sharded 5-layer Qwen3-SWA drafter + 4-lane `VanillaMarkov(512)` with adaptive survival bucket pruning (`WholePassGraph` `{1, 4, 6, 8, 10, 12}`), yielding bit-identical SHA-256 outputs across widths for both greedy (`T=0`) and seeded stochastic (`T=1.0, top_p=0.95`) sampling.
- **Native 3-API Agent & Tool-Calling server (`s16-serve`):** Built-in OpenAI `/v1/chat/completions`, OpenAI `/v1/responses`, and Anthropic `/v1/messages` (+ `/v1/messages/count_tokens`), `FlatMergeMap` `tiktoken.model` BPE, parallel streaming XTML tool calls, mid-conversation `role: "system"` & `tool_reference` replay, and `</think>`-deferred `163,584`-token JSON Schema PDA grammar.

### 3. Quick Start

```bash
# Host unit tests & silicon-calibrated roofline simulator (macOS / Linux ARM64, no GPU required)
make test-all
python3 -m sim.s16sim.cli hindcast

# Build native sm_121a engine & server on GB10 (CUDA 13.0+)
./scripts/bringup_sm121_kernels.sh && make build/s16-serve

# Launch 16-Spark cluster — lossless BF16 dense (default) or block-32 MXFP8 dense (--dense-mxfp8)
./scripts/cluster_start.sh --config scripts/cluster16.conf.example --apply-gpc-cap --bf16-dense
./scripts/cluster_start.sh --config scripts/cluster16.conf.example --apply-gpc-cap --dense-mxfp8

# Stop cleanly
./scripts/cluster_stop.sh --config scripts/cluster16.conf.example
```

### 4. Documentation

[Roofline & Target Decomposition](docs/roofline-and-targets.md) · [Architecture](docs/architecture.md) · [Kimi K3.1 Math](docs/kimi-k31-math.md) · [$K_2 \square K_8$ RoCEv2 Collectives](docs/k2k8-roce-collectives.md) · [Speculative Tree-DSpark](docs/speculative-tree-dspark.md) · [Operations Runbook](docs/running-spark16.md) · [Qualification Guide](docs/parity-and-qualification.md) · [Ops Lessons](docs/proven-ops-lessons.md)
