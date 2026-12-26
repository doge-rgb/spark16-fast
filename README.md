# spark16-fast

Native C++20 / CUDA `sm_121a` / `libibverbs` RoCEv2 inference engine for **Kimi K3.1 Pro (2.78T, 1M context)** + **DSpark** across 16 NVIDIA DGX Spark (`GB10`) nodes — zero Python runtime, zero PyTorch, zero SGLang.

**English** · [中文说明](README.zh-CN.md) · [Roofline & Architecture](docs/roofline-and-targets.md)

---

### 1. 16-Spark Measured Comparison (`Kimi-K3.1-Pro-DERISKED-v2` + `DSpark`)

Matched 16-node `GB10` (`sm_121a`, `2,200 MHz` GPC cap, dual-port 200GbE ConnectX-7 $K_2 \square K_8$ RoCEv2, CUDA `13.0.88`, drivers `580.196.07` / `620.73.04`) streaming HTTP measurements on identical lossless `BF16` dense + `MXFP4` routed target (`85018f0b8b8724ae033e283a58e4562b7b6e2584`) and `DSpark` draft (`50f5a10c9385fb9a225c534dda8f7a1f5ae87110`) weights (`EP=8, MoE-TP=2`, `1,049,600`-token `OwnerCache` KV pool) ([details](docs/roofline-and-targets.md)):

| Dimension / Workload | `spark16-fast` | SGLang (`R6v5` / `R6v4`) | `spark16-fast` vs. SGLang |
| :--- | ---: | ---: | ---: |
| Cold-start readiness (`1.45 TiB` weights, 16 nodes), s | **31.1** | 210 – 300 | **6.8× – 9.6× faster** |
| Runtime image / host dependency footprint | **15.5 MiB (`0` Python)** | ~18 GiB container | **>1,100× lighter** |
| Min free UMA headroom (`1M` KV pool loaded), GiB | **11.22** | 5.10 | **+6.12 GiB (2.20×)** |
| Max concurrent request slots (`128 GiB` UMA) | **64** | 8 *(KDA state OOM >8)* | **8.0× capacity** |
| 16-node `AR16` collective (`14 KiB` BF16), µs | **20.52** *(p99 26.26)* | 44.34 *(NCCL ~320)* | **2.16×** *(15.6× vs NCCL)* |
| 1-hop `PAIR_AG16` / `OwnerCache` gather, µs | **8.36 / 13.46** | 13.87 / ~28.0 | **1.66× / 2.08×** |
| Narrow-`M` `TP=16` BF16 projection cold DRAM, GB/s | **196.1 – 257.2** | 140.0 – 184.0 *(cuBLAS)* | **1.25× – 1.40×** |
| Grouped `MXFP8 × MXFP4` MoE cold DRAM, GB/s | **236.3 – 242.3** | 215.0 – 240.2 *(CUTLASS)* | **1.01× – 1.10×** |
| Peak VRM `acpitz` under sustained load, °C | **79.8** *(closed-loop hold)* | 85.5 *(trips @ 112K tok)* | **−5.7 °C safer** |
| `C=1` short decode (`W=1` / `W=4` tree), tok/s | 10.04 / 17.87 | **12.50 / 28.15** | 0.80× / 0.63× |
| `C=1` `3,072`-tok sustained (`W=1` / `W=4`, VRM-paced), tok/s | 6.51 / 10.64 | **12.50 / 28.15** | 0.52× / 0.38× |
| `C=4` / `C=8` aggregate decode, tok/s | 19.88 / 21.83 | **45.95 / 49.89** | 0.43× / 0.44× |
| `C=16` / `C=32` aggregate decode, tok/s | **29.51 / 42.28** | — *(max C=8)* | **4.0× concurrency** |
| `8K` / `32K` / `65K` warm prefix-reuse TTFT, ms | 650 / 694 / 787 | **537 / 547 / 527** | 0.83× / 0.79× / 0.67× |
| `8K` / `32K` / `65K` cold prefill, tok/s | 319.0 / 199.4 / 158.5 | **604.3 / 648.2 / 660.9** | 0.53× / 0.31× / 0.24× |
| Speculative output determinism (`T=0` & `T=1.0`) | **Bit-exact (`W=1 == W=4`)** | Greedy-only `DSpark8` | **Stochastic parity** |
| Native HTTP/SSE APIs (`Chat`, `Messages`, `Responses`) | **3 native C++20 APIs** | 1 (`/v1/chat/completions`) | **Direct Claude / Codex** |

*End-to-end throughput note:* Standalone `sm_121a` kernels (`196–257 GB/s`, `0` register spills across `112` instantiations) and 64-HCA `ibverbs` collectives (`20.52 µs`) outperform SGLang's micro-layer baselines; end-to-end step time is currently bounded by `395` host-staged CPU-proxy collective syncs per forward pass and `79.5 °C` VRM thermal pacing.

### 2. Core Capabilities

- **Zero-framework C++20 + `sm_121a` PTX runtime:** Direct `O_RDONLY` loading of `part16` SafeTensors or `.s16p` (`S16PACK1`) packs into device memory with `0` writes to model storage, `OwnerCache` (`5.20 KB/tok/rank` MLA+DSA KV), FP32 Delta-Log KDA tree state commit, and `HybridRadixPrefixCache` (`cache_salt` tenant isolation).
- **Lossless `Tree-DSpark` + `SAM` + `PLD` speculation:** 16-way sharded 5-layer Qwen3-SWA drafter + `VanillaMarkov(512)` verified in one batched `[M, D]` 93-layer pass, yielding bit-identical SHA-256 outputs across widths for both greedy (`T=0`) and seeded stochastic (`T=1.0, top_p=0.95`) sampling.
- **Native 3-API Agent & Tool-Calling server (`s16-serve`):** Built-in OpenAI `/v1/chat/completions`, OpenAI `/v1/responses`, and Anthropic `/v1/messages` (+ `/v1/messages/count_tokens`), `FlatMergeMap` `tiktoken.model` BPE, parallel streaming XTML tool calls, mid-conversation `role: "system"` & `tool_reference` replay, and `</think>`-deferred `163,584`-token JSON Schema PDA grammar.

### 3. Quick Start

```bash
# Host unit tests & silicon-calibrated roofline simulator (macOS / Linux ARM64, no GPU required)
make test-all
python3 -m sim.s16sim.cli hindcast

# Build native sm_121a engine & server on GB10 (CUDA 13.0+)
./scripts/bringup_sm121_kernels.sh && make build/s16-serve

# Launch 16-Spark cluster (Rank 0 listens on 127.0.0.1:8199; Ranks 1..15 open zero HTTP ports)
./scripts/cluster_start.sh --config scripts/cluster16.conf.example --apply-gpc-cap

# Stop cleanly
./scripts/cluster_stop.sh --config scripts/cluster16.conf.example
```

### 4. Documentation

[Roofline & Target Decomposition](docs/roofline-and-targets.md) · [Architecture](docs/architecture.md) · [Kimi K3.1 Math](docs/kimi-k31-math.md) · [$K_2 \square K_8$ RoCEv2 Collectives](docs/k2k8-roce-collectives.md) · [Speculative Tree-DSpark](docs/speculative-tree-dspark.md) · [Operations Runbook](docs/running-spark16.md) · [Qualification Guide](docs/parity-and-qualification.md) · [Ops Lessons](docs/proven-ops-lessons.md)
