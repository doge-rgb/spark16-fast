# spark16-fast

Native C++20 / CUDA `sm_121a` / `libibverbs` RoCEv2 inference engine for **Kimi K3.1 Pro (2.78T, 1M context)** + **DSpark** across 16 NVIDIA DGX Spark (`GB10`) nodes — zero Python runtime, zero PyTorch, zero SGLang.

原生 C++20 / CUDA `sm_121a` / `libibverbs` RoCEv2 16 机 DGX Spark（`GB10`）推理引擎，直接加载 **Kimi K3.1 Pro（2.78T，1M 上下文）** 与 **DSpark** 原始无损权重——零 Python 运行时、零 PyTorch、零容器依赖。

[English](#1-16-spark-measured-comparison-kimi-k31-pro-derisked-v2--dspark) · [中文说明](#中文说明) · [Roofline & Architecture](docs/roofline-and-targets.md)

---

### 1. 16-Spark Measured Comparison (`Kimi-K3.1-Pro-DERISKED-v2` + `DSpark`)

Matched 16-node `GB10` (`sm_121a`, `2,200 MHz` GPC cap, dual-port 200GbE ConnectX-7 $K_2 \square K_8$ RoCEv2, CUDA `13.0.88`, drivers `580.196.07` / `620.73.04`) streaming HTTP measurements on identical lossless `BF16` dense + `MXFP4` routed target (`85018f0b8b8724ae033e283a58e4562b7b6e2584`) and `DSpark` draft (`50f5a10c9385fb9a225c534dda8f7a1f5ae87110`) weights (`EP=8, MoE-TP=2`, `1,049,600`-token `OwnerCache` KV pool) ([roofline & details](docs/roofline-and-targets.md)):

| Dimension / Workload | `spark16-fast` | SGLang (`R6v5` / `R6v4`) | Ratio / Delta |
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
| `C=1` short decode (`W=1` / `W=4` tree), tok/s | **10.04 / 17.87** | 12.50 / 28.15 | 0.80× / 0.63× |
| `C=1` `3,072`-tok sustained (`W=1` / `W=4`, VRM-paced), tok/s | **6.51 / 10.64** | 12.50 / 28.15 | 0.52× / 0.38× |
| `C=4` / `C=8` aggregate decode, tok/s | **19.88 / 21.83** | 45.95 / 49.89 | 0.43× / 0.44× |
| `C=16` / `C=32` aggregate decode, tok/s | **29.51 / 42.28** | — *(max C=8)* | **4.0× concurrency** |
| `8K` / `32K` / `65K` warm prefix-reuse TTFT, ms | **650 / 694 / 787** | 537 / 547 / 527 | 0.83× / 0.79× / 0.67× |
| `8K` / `32K` / `65K` cold prefill, tok/s | **319.0 / 199.4 / 158.5** | 604.3 / 648.2 / 660.9 | 0.53× / 0.31× / 0.24× |
| Lossless speculative determinism (`T=0` & `T=1.0`) | **Bit-exact (`W=1 == W=4`)** | Greedy-only `DSpark8` | **Full stochastic parity** |
| Native HTTP/SSE APIs (`Chat`, `Messages`, `Responses`) | **3 native C++20 APIs** | 1 (`/v1/chat/completions`) | **Direct Claude Code / Codex** |

> **Current bottleneck note:** Individual `sm_121a` kernels (`196–257 GB/s`, `0` spills across `112` instantiations) and 64-HCA `ibverbs` collectives (`20.52 µs`) already exceed SGLang's micro-layer ceilings; end-to-end step time is currently bounded by `395` host-staged CPU-proxy collective syncs per forward pass and `79.5 °C` VRM thermal holds.

### 2. Core Capabilities

- **Zero-framework C++20 + `sm_121a` PTX runtime:** Direct `O_RDONLY` loading of `part16` SafeTensors or `.s16p` (`S16PACK1`) packs into device allocations with `0` writes to model storage, `OwnerCache` (`5.20 KB/tok/rank` MLA+DSA KV), FP32 Delta-Log KDA tree state commit, and `HybridRadixPrefixCache` (`cache_salt` tenant isolation).
- **Lossless `Tree-DSpark` + `SAM` + `PLD` speculation:** 16-way sharded 5-layer Qwen3-SWA drafter + `VanillaMarkov(512)` verified in a single batched `[M, D]` 93-layer pass, producing bit-identical SHA-256 outputs across widths for both greedy (`T=0`) and seeded stochastic (`T=1.0, top_p=0.95`) sampling.
- **Native 3-API Agent & Tool-Calling server (`s16-serve`):** Built-in OpenAI `/v1/chat/completions`, OpenAI `/v1/responses`, and Anthropic `/v1/messages` (+ `/v1/messages/count_tokens`), `FlatMergeMap` `tiktoken.model` BPE, parallel streaming XTML tool calls, mid-conversation `role: "system"` & `tool_reference` replay, and `</think>`-deferred `163,584`-token JSON Schema PDA grammar.

### 3. Quick Start

```bash
# Host unit tests & silicon-calibrated roofline simulator (macOS / Linux ARM64, no GPU required)
make test-all
python3 -m sim.s16sim.cli hindcast

# Build native sm_121a engine & server on GB10 (CUDA 13.0+)
/usr/local/cuda-13.0/bin/nvcc --version
./scripts/bringup_sm121_kernels.sh && make build/s16-serve

# Launch 16-Spark cluster (Rank 0 listens on 127.0.0.1:8199; Ranks 1..15 open zero HTTP ports)
./scripts/cluster_start.sh --config scripts/cluster16.conf.example --apply-gpc-cap

# Stop cleanly
./scripts/cluster_stop.sh --config scripts/cluster16.conf.example
```

---

## 中文说明

### 1. 16 机 DGX Spark 实测多维对比（`Kimi-K3.1-Pro-DERISKED-v2` + `DSpark`）

在同一套 16 台 `GB10`（`sm_121a`，`2,200 MHz` 锁频，双口 200GbE ConnectX-7 $K_2 \square K_8$ RoCEv2，CUDA `13.0.88`，驱动 `580.196.07` / `620.73.04`）与同一份无损 `BF16` 稠密 + `MXFP4` 路由专家权重（`EP=8, MoE-TP=2`，`1,049,600` token `OwnerCache` KV 池）下的 HTTP 流式实测对比（[详细推导与架构文档](docs/roofline-and-targets.md)）：

| 对比维度 / 负载 | `spark16-fast` | SGLang (`R6v5` / `R6v4`) | 倍率 / 差异 |
| :--- | ---: | ---: | ---: |
| 16 机全量冷启动就绪耗时（`1.45 TiB` 权重）, s | **31.1** | 210 – 300 | **快 6.8× – 9.6×** |
| 运行时体积与宿主依赖 | **15.5 MiB（零 Python）** | ~18 GiB 容器镜像 | **轻量 >1,100×** |
| 1M KV 池常驻后最低节点剩余 UMA 内存, GiB | **11.22** | 5.10 | **+6.12 GiB (2.20×)** |
| 单集群最大并发槽位数（`128 GiB` UMA） | **64** | 8 *(>8 触发 KDA 状态 OOM)* | **8.0× 并发容量** |
| 16 机 `AR16` 全归约延迟（`14 KiB` BF16）, µs | **20.52** *(p99 26.26)* | 44.34 *(NCCL ~320)* | **快 2.16×** *(较 NCCL 快 15.6×)* |
| 交换机内 1 跳 `PAIR_AG16` / `OwnerCache`, µs | **8.36 / 13.46** | 13.87 / ~28.0 | **快 1.66× / 2.08×** |
| 窄 `M` `TP=16` BF16 投影冷存实测带宽, GB/s | **196.1 – 257.2** | 140.0 – 184.0 *(cuBLAS)* | **1.25× – 1.40×** |
| 分组 `MXFP8 × MXFP4` MoE 冷存实测带宽, GB/s | **236.3 – 242.3** | 215.0 – 240.2 *(CUTLASS)* | **1.01× – 1.10×** |
| 持续满载 VRM `acpitz` 峰值温度, °C | **79.8** *(闭环温控保持)* | 85.5 *(112K 触发过热保护)* | **低 5.7 °C** |
| `C=1` 短序列解码（`W=1` / `W=4` 投机树）, tok/s | **10.04 / 17.87** | 12.50 / 28.15 | 0.80× / 0.63× |
| `C=1` `3,072`-tok 长序列持续解码（含温控）, tok/s | **6.51 / 10.64** | 12.50 / 28.15 | 0.52× / 0.38× |
| `C=4` / `C=8` 聚合解码吞吐, tok/s | **19.88 / 21.83** | 45.95 / 49.89 | 0.43× / 0.44× |
| `C=16` / `C=32` 聚合解码吞吐, tok/s | **29.51 / 42.28** | — *(上限 C=8)* | **4.0× 并发规模** |
| `8K` / `32K` / `65K` 前缀缓存复用首字延迟 TTFT, ms | **650 / 694 / 787** | 537 / 547 / 527 | 0.83× / 0.79× / 0.67× |
| `8K` / `32K` / `65K` 冷启动预填充速度, tok/s | **319.0 / 199.4 / 158.5** | 604.3 / 648.2 / 660.9 | 0.53× / 0.31× / 0.24× |
| 投机解码输出一致性（`T=0` 贪婪 & `T=1.0` 随机） | **SHA-256 逐位一致 (`W=1 == W=4`)** | 仅支持贪婪 `DSpark8` | **随机采样严格无损** |
| 原生 HTTP/SSE 协议（`Chat` / `Messages` / `Responses`） | **3 套原生 C++20 接口** | 1 套 (`/v1/chat/completions`) | **原生直连 Claude Code / Codex** |

> **当前端到端速度说明：** 单算子冷存带宽（`196–257 GB/s`，`112` 个内核 `0` 寄存器溢出）与 64-HCA RDMA 集合通信（`20.52 µs`）均已显著快于 SGLang；当前端到端 `tok/s` 主要受每步 `395` 次 CPU-Proxy 主机侧集合同步开销及 `79.5 °C` 闭环温控节流限制。

### 2. 核心特性

- **纯原生 C++20 + `sm_121a` PTX 引擎：** `O_RDONLY` 只读直载 `part16` SafeTensors 或 `.s16p` 权重包（零磁盘改动），`OwnerCache` 分片 MLA+DSA KV（每节点仅 `5.20 KB/tok`），69 层 FP32 KDA Delta-Log 树状态提交，以及支持 `cache_salt` 租户隔离的 KV+KDA 联合基数树前缀缓存。
- **数学严格无损的 `Tree-DSpark` + `SAM` + `PLD` 投机树：** 16 路分片 5 层 Qwen3-SWA 草稿模型 + `VanillaMarkov(512)`，93 层目标模型单次 `[M, D]` 批量验证，在贪婪与随机采样下均与 `W=1` 逐位一致。
- **原生三协议 Agent 工具调用服务（`s16-serve`）：** 内置 `/v1/chat/completions`、`/v1/messages`（含 `count_tokens`）与 `/v1/responses`，支持 45+ 复杂工具、单轮并行多工具流式增量输出、对话中段 `role: "system"` 与 `tool_reference` 回放，以及 `</think>` 后延迟激活的 `163,584` 全词表 JSON Schema 状态机强约束。

---

## Documentation / 文档索引

- [Roofline & Target Decomposition](docs/roofline-and-targets.md) · [Architecture](docs/architecture.md) · [Kimi K3.1 Math](docs/kimi-k31-math.md) · [$K_2 \square K_8$ RoCEv2 Collectives](docs/k2k8-roce-collectives.md) · [Speculative Tree-DSpark](docs/speculative-tree-dspark.md) · [Operations Runbook](docs/running-spark16.md) · [Qualification Guide](docs/parity-and-qualification.md) · [Ops Lessons](docs/proven-ops-lessons.md)
