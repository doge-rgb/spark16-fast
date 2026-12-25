# `spark16-fast` — Native 16-Spark `sm_121a` CUDA & $K_2 \square K_8$ RoCEv2 Engine for Kimi K3.1 Pro

`spark16-fast` is a zero-bloat, bare-metal C++20, NVIDIA GB10 Blackwell (`sm_121a`) CUDA/PTX 9.1–9.2, and 4-HCA ConnectX-7 lockless `libibverbs` distributed inference engine engineered specifically for **`Blackfrost-Research/Kimi-K3.1-Pro-DERISKED-v2`** (`2.780T` total / `104.35B` active parameters) and its official speculative drafter **`Inferact/Kimi-K3.1-Pro-DSpark`** across a **16-node NVIDIA DGX Spark (`spark-00 .. spark-15`)** cluster (`2,048 GiB` aggregate LPDDR5x UMA, `3.92 TB/s` sustained memory bandwidth, `3.424 PFLOPS` native `MXFP8 × MXFP4`, and `3.2 Tb/s` bidirectional $K_2 \square K_8$ RoCEv2 bisection).

> [!IMPORTANT]
> **Measurement Boundary, Hindcast Calibration & Component Verification Status:**
> - **Live 16-Spark Cluster Benchmark Status:** **`not measured (cluster powered off for cooling)`**.
> - **Simulator Output Classification:** All `spark16-fast` throughput, step-time, and thermal figures are **`model prediction (hindcast-checked vs SGLang R3/R6v4; uncalibrated end-to-end on spark16-fast)`**, computed via [`sim/s16sim/`](sim/s16sim/cli.py) (`python3 -m sim.s16sim.cli hindcast` reproduces measured SGLang `R3` `79.96 ms`, `R6v4` `126.33 ms`, and `R6v2` `16.50 TB` RDMA / `660.87 tok/s` within `< 4.5%`).
> - **Component Verification Split While Cluster Is Powered Off:**
>   - `include/`, `src/cpu_ref/`, `src/pack/`, `pack/`, `src/rdma/` (`SimulatedK2K8Fabric`), `src/engine/`, `front/` (`s16-serve`), `sim/`, `scripts/`: **`host-compiled & unit/E2E tested on ARM64`** (including ASan/UBSan/TSan and live 16-rank simulated HTTP/SSE E2E).
>   - `kernels/*.cu`, `src/cuda_runtime/*.cu` (`sm_121a` CUDA/PTX), and `#ifdef S16_HAS_IBVERBS` ConnectX-7 hardware QPs: **`host C++ syntax-checked & lane-emulated; nvcc sm_121a cubin uncompiled / not verified on hardware (cluster powered off)`** — gated at power-on by [`scripts/bringup_sm121_kernels.sh`](scripts/bringup_sm121_kernels.sh).

---

## Checkpoint Provenance & Mandatory Lossless Precision Policy

| Artifact / Runtime Layer | Exact Immutable Identifier / Digest | Key Physical & Numerical Properties |
| :--- | :--- | :--- |
| **Target Model Checkpoint** | `Blackfrost-Research/Kimi-K3.1-Pro-DERISKED-v2` @ `85018f0b8b8724ae033e283a58e4562b7b6e2584` | `2,780,095,495,552` total params (`104,352,612,352` active/tok = `208.71 GFLOPs/tok`); `1,454.068 GiB` across 96 SafeTensors shards (`497,340` tensors) |
| **Companion Draft Checkpoint** | `Inferact/Kimi-K3.1-Pro-DSpark` @ `50f5a10c9385fb9a225c534dda8f7a1f5ae87110` | `65` BF16 tensors (`4.70 GB` / `4.38 GiB`): 5-tap `AttnResidual` fusion + 5 Qwen3-SWA-2048 GQA layers + BF16 `VanillaMarkov(512)` + `confidence_head` |
| **Measured SGLang Baseline Image** | `lmsysorg/sglang:spark@sha256:7627fd3644f0fd606d3ca62fd294fe5f1501fa10ed3f33f3f6090264e4b10676` | Ubuntu 24.04 ARM64 `7.0.0-1027-nvidia`, NVIDIA open driver `580.196.07`, ConnectX-7 FW `28.50.1002`, `rdma-core 50.0` |
| **Default Execution Precision** | **Lossless `BF16` Dense + `MXFP4` Routed** *(mandatory default)* | `DERISKED-v2` modified **exclusively `1,048` BF16 matrices** (`120` clean DWM across `L24..L83` + `928` orthogonalized BF16 SFT) and **`0` MXFP4 bytes**. `--dense-mxfp8` is strictly opt-in lossy and gated on 4/4 quality verification. |

---

## System Architecture Overview

```mermaid
flowchart TD
    Client["OpenAI / Anthropic HTTP & SSE Clients (127.0.0.1:8199)"]
    R0Front["Rank 0 (spark-07): s16-serve C++20 Frontend (XTML + FlatMergeMap BPE + Think-LRU + JSON Grammar)"]
    R0Eng["Rank 0 Engine Driver: dlopen(libs16_fast.so / libs16_cpu.dylib) ABI v1"]
    CtrlRing["2-Hop 100%-Wired RDMA Control Ring (R0 -> Island-A + R3 Relay -> Island-B, ~2-4 us)"]
    Workers["Ranks 1..15 (spark-06..spark-00): s16-serve --worker (Zero Open HTTP Ports)"]
    DataPlane["K_2 □ K_8 4-HCA Dual-Rail 200GbE ConnectX-7 Data Plane (3-Slot Coherent HOST_NUMA Direct-MR)"]
    Kernels["GB10 sm_121a 24-Bucket CUDA Graph (mxf8f6f4 m16n8k32 + OwnerCache 5.2KB/tok + Delta-Log KDA + Tree-DSpark)"]

    Client --> R0Front
    R0Front --> R0Eng
    R0Eng --> CtrlRing
    CtrlRing --> Workers
    R0Eng <--> DataPlane
    Workers <--> DataPlane
    DataPlane --> Kernels
```

### Eight Architectural Pillars

1. **8-Lane $K_2 \square K_8$ Canonical Topology & 4-HCA Dual-Rail Striping:** Maps ranks `0..15` across two uplink-free `CRS804-4DDQ` 8×200GbE switch islands bridged by 8 dedicated 1:1 200GbE QSFP56 DAC cables (`3.2 Tb/s` bidirectional bisection), resolving non-uniform `P1=Switch, P0=Direct` cabling on `spark-06, 08, 09, 10` and driving both PCIe Gen5 x4 root complexes (`23.5 GB/s` @ `1.43 µs`).
2. **Coherent `HOST_NUMA` Direct-MR + Lockless Thread-Domain CPU Proxy:** Eliminates the GB10 GPU-initiated NIC MMIO doorbell hard-reset hazard while maintaining **100% CUDA-Graph-capturable** multi-node collectives via `__threadfence_system()` + lockless `ibv_alloc_td` / `ibv_create_qp_ex` chained `[RDMA_WRITE(payload), RDMA_WRITE(INLINE 8B seq)]` + `__ldcv` L1-bypass loads.
3. **Native `sm_121a` Warp-Level Block-Scaled Tensor Cores (`<= 99 KiB` SMEM, Zero `tcgen05`/TMEM):** Executes `mma.sync.aligned.kind::mxf8f6f4.block_scale.scale_vec::1X.m16n8k32` (`214.00 TFLOPS/node`) with offline `SfAtom32x4` scale swizzling, lossless Hybrid 1b/2b UE8M0 scale streams, `L2::evict_first`/`evict_last` residency partitioning (`1,524.4 GB/s` L2-hot on `cudaMalloc`), and Programmatic Dependent Launch (`griddepcontrol`).
4. **Intra-Switch 8-Way `OwnerCache` + Replicated NoPE DSA `index_k` (`5,200 B/tok/GPU`):** Fits a **`1,049,600`-token (`1M`)** KV pool in **`5.083 GiB/GPU`** (saving `13.40 GiB/GPU` vs unsharded `18,912 B/tok`) with 1-hop intra-switch `OWNER_GATHER`/`OWNER_SCATTER` and **zero cross-island traffic**.
5. **Delta-Log Replay KDA Tree Commit (`C = 1..256` Without Branch OOM):** Avoids materializing `W = 32` speculative branch copies of 69-layer FP32 `ssm_state` (`828 MiB/slot` $\implies$ OOM at `C >= 16..24`), recording compact rank-1 `(k_hat, v, g, beta)` deltas (`~3.25 MiB/slot`) and replaying only the `tau` accepted root-to-leaf path nodes (`< 0.2 ms`).
6. **Zero-Sync Graphed `Tree-DSpark` (`W <= 32`) + Multi-Lane Speculation:** Captures target tree verification, 16-way sharded 5-layer Qwen3-SWA `DSpark`, native **BF16** `VanillaMarkov(512)`, `[1, 7680]` `confidence_head`, Baker `SkeletonSAM`, and 4-gram `PromptLookup` under `TreeCostV2` renewal-rate optimization, eliminating SGLang's `+46.37 ms/step` Python/split-graph tax.
7. **Sequence-Parallel `SP = 16 + EP = 16` Cold Prefill & Closed-Loop VRM Pacing:** Shrinks `65K` cold prefill network traffic **`268×`** (from SGLang `R6v2`'s measured `16.50 TB` down to `61.5–61.6 GB`) while locking GPC clocks to `2,200 MHz` and pacing chunks via `ThermalPaceState` (`acpitz <= 81.5 °C`, `4.0 °C` below the `85.5 °C` hardware trip that crashed unpaced `R6v4` at `112.6K` tokens).
8. **Zero-Dependency C++20 `s16-serve` Frontend:** Implements exact Kimi K3.1 Pro XTML framing (`163586..163589`), `MarkedText` anti-injection BPE provenance, SHA-256 Turn-2+ `<think>` LRU re-attachment, `</think>`-deferred JSON Schema grammar masking, and OpenAI (`/v1/chat/completions`, `/v1/responses`) + Anthropic (`/v1/messages`) streaming SSE.

---

## Performance Targets vs. Measured SGLang Baselines

### 1. Analytical Target Summary (Anchored to `R6v5` / `R6v4` / `R6v2` / `R3`)

All `spark16-fast` live cluster rows are **`not measured (cluster powered off for cooling)`** and represent **`model prediction (hindcast-checked vs SGLang R3/R6v4; uncalibrated end-to-end on spark16-fast)`**. See [`docs/roofline-and-targets.md`](docs/roofline-and-targets.md) for the complete byte/FLOP derivations.

| Workload & Measurement Regime | Best Measured 16-Node SGLang (`R6v5`/`R6v4`/`R6v2`/`R3`) | `spark16-fast` **Default Lossless** (`BF16` Dense + `MXFP4` Routed) **[Target — `not measured`]** | Lossless Speedup vs. Best SGLang | Opt-In Lossy `--dense-mxfp8` *(Requires 4/4 Quality Gate)* **[Target — `not measured`]** |
| :--- | :--- | :--- | :--- | :--- |
| **`C=1` Non-Spec Decode (`M=1`)** | **`12.50 tok/s`** (`79.96 ms`, `R3`) | **`~25.5 – 27.0 tok/s`** (`~38.0 ms` DRAM floor) | **`~2.05× – 2.16×`** (LPDDR5x physics ceiling) | `~42 – 46 tok/s` (`~22–24 ms`) |
| **`C=1` Speculative Decode (`Tree-DSpark`)** | **`28.15 tok/s`** (`126.33 ms`, `R6v4`; `33.0–37.6` code/math `R6v5`) | **`85 – 135 tok/s`** (`W=16..24`, `s16sim`: `115.7 tok/s`) | **`~3.0× – 4.8×`** vs `R6v4` | `125 – 175 tok/s` (`~4.4× – 6.2×`) |
| **`C=8` Matched-Concurrency Decode** | **`49.89 tok/s`** (`C=8` measured peak, `R6v4`) | **`165 – 235 tok/s`** (`W=12`, `s16sim`: `220.1 tok/s`, `<=131K` tok/slot KV) | **`~3.3× – 4.7×`** (matched `C=8`) | `240 – 330 tok/s` (`~4.8× – 6.6×`) |
| **`C=16..32` Medium-Batch Decode** | SGLang `C>=16` **`not measured`** (`49.89` @ `C=8`, `R6v4`) | **`250 – 520 tok/s`** (`M=128..256`, `<=32.8K` tok/slot @ `C=32`) | **`~5.0× – 10.4×`** vs `R6v4` peak | `380 – 720 tok/s` (`~7.6× – 14.4×`) |
| **`C=64..256` High-Batch Ridge Decode** | SGLang `C>=16` **`not measured`** (`49.89` @ `C=8`; naive KDA branches OOM `C>=16..24`) | **`2,400 – 3,350+ tok/s`** (`M=1024..2048`, Delta-Log KDA; **`<=4,100` mean KV tok/slot @ `C=256`**) | **`~48× – 67×`** vs `R6v4` peak | **`3,500 – 5,200+ tok/s`** (**`~70× – 104×`** vs `R6v4` peak) |
| **`65K` Cold `SP=16 + EP=16` Prefill** | **`660.87 tok/s`** (`99.164 s`, **`16.50 TB` RDMA**, `R6v2`) | **`6,000 – 6,800 tok/s`** (`~9.6–10.9 s`, **`61.5 GB` RDMA**) | **`~9.1× – 10.3×`** (**`268×` less RDMA**) | `8,500 – 10,000 tok/s` (`~12.9× – 15.1×`) |
| **`65K` Warm Suffix TTFT (`>=1` new tok)** | **`527 ms`** (`0.527 s`, `R6v2`) | **`~40 – 50 ms`** (COW KV + BF16 KDA snap + 1 target pass) | **`~10.5× – 13.2×`** vs `R6v2` | `~28 – 36 ms` (`~14.6× – 18.8×`) |
| **`65K` Exact `T=0` Output Replay** | — | **`< 5 ms`** (`response-cache / non-comparable`, isolated `cache_salt` only) | *Excluded from inference multipliers* | `< 5 ms` (`response-cache / non-comparable`) |
| **`1M` (`1,048K`) VRM-Paced Cold Prefill** | **`failed` @ `112,640` tok** (`R6v4` VRM `85.5 °C`); `R6v5` **`not measured`** | **`~230 – 290 s` (`3.8 – 4.8 min`)** (`acpitz <= 81.5 °C`, `s16sim`: `266.1 s`) | **Thermally safe completion vs. `failed`** | `~180 – 225 s` (`3.0 – 3.8 min`) |

> [!WARNING]
> **Multi-Tenant Prefix-Cache Isolation:** `HybridRadixPrefixCache` hashes 64-token blocks with `(namespace_id, cache_salt_hash, tokens)`. Multi-tenant deployments **must** supply a distinct per-tenant `cache_salt` (or pass `--no-prefix-cache` / `S16_REQ_FLAG_NO_PREFIX_CACHE`) to prevent cross-tenant prefix-existence timing side channels. Furthermore, `< 5 ms` exact output replay applies only to deterministic `temperature = 0` requests within the same `cache_salt` and is never counted as an inference forward-pass speedup.

### 2. Speculative Acceptance Sensitivity (`E[tau] = 3.514 .. 8.0`, Default Lossless BF16)

Because speculative decode throughput scales linearly with expected accepted tokens per step $\mathbb{E}[\tau]$, `s16sim` models throughput across the conservative `R6v5` measured linear-chain baseline ($\mathbb{E}[\tau] = 3.514$) through tree-expanded `Tree-DSpark` regimes (`not measured` on live cluster):

| Regime (Default Lossless BF16 Dense) | Step Time (`s16sim`) | `E[tau] = 3.514` *(Measured `R6v5` Linear)* | `E[tau] = 4.5` | `E[tau] = 5.5` | `E[tau] = 6.5` | `E[tau] = 8.0` | Anchor Baseline (`R6v4`) |
| :--- | ---: | ---: | ---: | ---: | ---: | ---: | :--- |
| **`C=1` Single-Stream (`W=20`)** | `65.1 ms` | `54.0 tok/s` (`1.92×`) | `69.1 tok/s` (`2.45×`) | `84.5 tok/s` (`3.00×`) | `99.8 tok/s` (`3.55×`) | `122.9 tok/s` (`4.36×`) | `28.15 tok/s` (`C=1`) |
| **`C=8` Matched-Concurrency (`W=12`)** | `203.5 ms` | `138.1 tok/s` (`2.77×`) | `176.9 tok/s` (`3.55×`) | `216.2 tok/s` (`4.33×`) | `255.5 tok/s` (`5.12×`) | `314.5 tok/s` (`6.30×`) | `49.89 tok/s` (`C=8`) |
| **`C=256` Ridge-Batch (`W=8`, `<=4.1K` ctx/slot)** | `530.2 ms` | `1,696.7 tok/s` (`34.0×`) | `2,172.8 tok/s` (`43.6×`) | `2,655.6 tok/s` (`53.2×`) | `3,138.4 tok/s` (`62.9×`) | `3,862.7 tok/s` (`77.4×`) | `49.89 tok/s` (`C=8` peak; `C>=16` `not measured`) |

### 3. Measured SGLang Baselines on Spark16 (Ordered Newest-First)

| Test Date | Profile & Parallelism | Workload & Measurement Boundary | TTFT / Prefill Throughput | Decode Throughput (`tok/s`) | Status |
| :--- | :--- | :--- | :--- | :--- | :--- |
| **2026-12-26** | **`R6v5` Current Best + VRM Pacing** (`TP=16, EP=8, MoE-TP=2, PP=1`, 8-lane custom Verbs, `OwnerCache`, CUTLASS `Situ`, `b12x` KDA, BF16 Greedy `DSpark8`, `c2048`, `2200 MHz` + `25 ms/chunk` pause) | `1,049,600`-token pool startup + 4-case quality gate (`max_tokens=1024`, HTTP client wall) | `1,049,600`-token pool allocated (`5.10–6.37 GiB` `MemAvailable`); 1M cold **`not measured`** (powered off for cooling) | `python_codegen`: **`37.60`** (`46.78` vis)<br>`math_reasoning`: **`33.00`** (`43.30` vis)<br>`multi_turn_tools`: **`26.59`**<br>`chinese_qa`: **`16.16`** (`18.54` vis) | **`PASS`** (`4/4` quality, mean `accept_len = 3.514`); 1M cold **`not measured`** |
| **2026-12-26** | **`R6v4` Current Best (Unpaced Prefill)** (`TP=16, EP=8, MoE-TP=2`, same kernel stack without VRM pacing) | `C=1` 3-case `3,072`-tok decode (`thinking=high`); `C=1, 4, 8` HTTP concurrency (`C>=16` `not measured`); `1,032,192`-tok near-1M cold prefill | Short TTFT: `416.4 ms` (`C=1`), `1,498.4 ms` (`C=4`), `1,543.2 ms` (`C=8`); near-1M cold **`failed`** @ `112,640` tok (`190 s`) on VRM `acpitz = 85.5 °C` cutoff | **`C=1` long mean: `28.15 tok/s`** (`126.33 ms/step`)<br>`C=1` short: `23.38 tok/s`<br>`C=4` agg: `45.95 tok/s`<br>**`C=8` agg: `49.89 tok/s`** | Decode **`PASS`**; near-1M unpaced **`failed`** (VRM trip) |
| **2026-12-25** | **`R6v2` / `R4` Context Scaling** (`TP=16, EP=8, MoE-TP=2`, 8-lane Verbs + `OwnerCache` + CUTLASS `Situ` + BF16 Greedy `DSpark8`, `c2048`) | Cold (`cache_salt`) vs Warm Radix KV HTTP client-wall TTFT & `256–512`-tok decode (`thinking=True`) | **`8K`**: Cold `13.554 s` (`604.26 tok/s`), Warm `0.537 s`<br>**`32K`**: Cold `50.552 s` (`648.16 tok/s`), Warm `0.547 s`<br>**`65K`**: Cold **`99.164 s` (`660.87 tok/s`, `16.50 TB` RDMA)**, Warm **`0.527 s` (`527 ms`)** | `8K`: `31.28` cold / `32.89` warm<br>`32K`: `32.41` cold<br>`65K`: `25.94` cold / `30.68` warm | **`PASS`** (exact needle match on all rungs) |
| **2026-12-24** | **`R3` No-Spec Target Baseline** (`TP=16, EP=8, MoE-TP=2`, 8-lane Verbs + CUTLASS `Situ` + `OwnerCache`, speculative OFF) | `C=1` single-stream autoregressive decode (`M=1` token/step) | Short TTFT: `~420 ms` | **`12.50 tok/s`** (**`79.96 ms/step` measured**) | **`PASS`** (isolates non-spec target forward cost) |
| **2026-12-17** | *[Historical]* `Config C` / `D4` 7-Link `TP=16, EP=2` (NCCL RoCE + Marlin + Triton DSA + `DSpark8`, `thinking=False`) | `65,792` & `1,045,504` cold HTTP prefill + short decode | `65K` cold: `150.809 s` (`436.3 tok/s`)<br>`1M` cold: `2,481.641 s` (`41.4 min`, `421.3 tok/s`) | Short (`thinking=False`): `24.35–28.26 tok/s`; `65K` whole-req: `2.08 tok/s` | `65K` `PASS`; `1M` **`partial`** (wrong needle under `thinking=False`) |
| **2026-12-06** | *[Historical]* Initial 15-Node `PP=15, TP=1` (Marlin + Triton DSA + `DSpark8`, 3 cross-island links) | `C=1` & `C=2` HTTP decode + `32K` warm context | `32K` warm TTFT: `2.39–2.78 s` | `C=1`: `2.68–4.60 tok/s`; `C=2` agg: `6.13 tok/s` | `PASS` (superseded initial multi-node baseline) |

---

## Repository Layout

| Path | Description |
| :--- | :--- |
| [`include/`](include/s16_fast.h) | Frozen C11/C++20 ABI & protocol headers: [`s16_config.h`](include/s16_config.h), [`s16_types.hpp`](include/s16_types.hpp), [`s16_pack.h`](include/s16_pack.h), [`s16_topo.hpp`](include/s16_topo.hpp), [`s16_ctrl_wire.hpp`](include/s16_ctrl_wire.hpp), [`s16_rdma.hpp`](include/s16_rdma.hpp), [`s16_kv_state.hpp`](include/s16_kv_state.hpp), [`s16_cpu_ref.hpp`](include/s16_cpu_ref.hpp), [`s16_fast.h`](include/s16_fast.h) |
| `src/` & `kernels/` | Bit-exact CPU oracle (`src/cpu_ref/`), `.s16p` `O_DIRECT` SHA-256 loader (`src/pack/`), $K_2 \square K_8$ `ibverbs` & out-of-order simulated fabric (`src/rdma/`), 16-rank lockstep engine (`src/engine/`), and `sm_121a` CUDA/PTX kernels (`kernels/`, `src/cuda_runtime/`) |
| `front/` | `s16-serve`: zero-external-dependency C++20 HTTP/1.1 + SSE server, `FlatMergeMap` `tiktoken.model` BPE, K3.1 XTML encoder/parser, `<think>` SHA-256 LRU, and `</think>`-deferred JSON Schema grammar |
| `pack/` & `tools/` | Offline Python SafeTensors $\to$ `.s16p` (`S16PACK1`) packers, `sm_121a` static kernel auditor, and layer-by-layer SGLang parity harness |
| [`sim/s16sim/`](sim/s16sim/cli.py) | Pure stdlib Python 3 silicon-calibrated 16-Spark UMA, collective, roofline, and VRM `acpitz` RC thermal simulator |
| [`scripts/`](scripts/cluster16.conf.example) | [`cluster16.conf.example`](scripts/cluster16.conf.example), Step-1 `sm_121a` cubin & parity gate [`bringup_sm121_kernels.sh`](scripts/bringup_sm121_kernels.sh), fail-closed [`fleet_preflight.py`](scripts/fleet_preflight.py), [`cluster_start.sh`](scripts/cluster_start.sh), [`cluster_stop.sh`](scripts/cluster_stop.sh), [`pack_and_distribute.sh`](scripts/pack_and_distribute.sh), and [`qualify_spark16.py`](scripts/qualify_spark16.py) |
| [`docs/`](docs/architecture.md) | Complete engineering specifications, roofline derivations, mathematical proofs, collective schedules, and operator runbooks |
| [`tests/`](tests/test_sim_and_docs.py) | Host-runnable C++20 (ASan/UBSan/TSan) and Python verification suites |

---

## Quickstart

### 1. Local Host Build, Unit Tests & Silicon Simulator (macOS / Linux, Zero GPU Required)

```bash
# Compile C11/C++20 ABI locks, CPU reference oracle, 16-rank simulated fabric, frontend & simulator tests
make test-all

# Run the silicon-calibrated 16-Spark simulator + SGLang R3/R6v4/R6v2 hindcast check
python3 -m sim.s16sim.cli hindcast
python3 -m sim.s16sim.cli summary
python3 -m sim.s16sim.cli uma --slots 256 --tree-width 32
python3 -m sim.s16sim.cli decode --slots 8 --tree-width 12
python3 -m sim.s16sim.cli prefill --tokens 65534
python3 -m sim.s16sim.cli thermal --tokens 1048576

# Run offline sm_121a bring-up, fail-closed preflight & qualification dry-runs
./scripts/bringup_sm121_kernels.sh --dry-run
python3 scripts/fleet_preflight.py --config scripts/cluster16.conf.example --offline-selftest
./scripts/cluster_start.sh --config scripts/cluster16.conf.example --dry-run
python3 scripts/qualify_spark16.py --offline-selftest
```

### 2. 16-Spark GB10 (`sm_121a`) Bring-Up, Pack & Launch (When Cluster Powered On)

```bash
# Step 1 (Mandatory Power-On Gate): Compile sm_121a cubin, audit ptxas (0 spills, <=99 KiB SMEM),
# and verify per-kernel GPU-vs-s16::cpu_ref numerical parity on a GB10 node
./scripts/bringup_sm121_kernels.sh && make build/s16-serve

# Offline shard & pre-swizzle DERISKED-v2 + DSpark into 16 rank .s16p packs (enforces spark-00 root guard)
./scripts/pack_and_distribute.sh \
  --config scripts/cluster16.conf.example \
  --model-dir /srv/models/Kimi-K3.1-Pro-DERISKED-v2 \
  --dspark-dir /srv/models/Kimi-K3.1-Pro-DSpark \
  --out-dir /srv/models/kimi-k31-s16p

# Lock 2,200 MHz GPC clock cap, run fail-closed 64-HCA preflight, and launch 16-rank cluster
# (Rank 0 spark-07 binds 127.0.0.1:8199; Workers 1..15 open zero HTTP ports)
./scripts/cluster_start.sh --config scripts/cluster16.conf.example --apply-gpc-cap

# Run 4/4 DERISKED-v2 quality gate, 1M needle-in-a-haystack, C=1..256 sweep & VRM thermal audit
python3 scripts/qualify_spark16.py --endpoint http://127.0.0.1:8199 --suite all
```

---

## Documentation Index

- **[First-Principles Roofline & Target Decomposition](docs/roofline-and-targets.md)** — GB10 silicon ceilings, newest-first SGLang baseline ledger, UMA byte tables, and 5-regime speedup derivations.
- **[Proven Operational & Kernel Lessons Ledger](docs/proven-ops-lessons.md)** — Empirically verified wins, banned anti-patterns, and mandatory runtime guardrails.
- **[System & `sm_121a` Runtime Architecture](docs/architecture.md)** — Process topology, C ABI v1, `HOST_NUMA` Direct-MR ring, 24-bucket CUDA Graphs, elastic 2 MiB VMM KV, and `.s16p` loader.
- **[Kimi K3.1 Pro (`DERISKED-v2`) Mathematical Specification](docs/kimi-k31-math.md)** — 93-layer hybrid schedule, `AttnResidual`, `SiTU(4,25)`, 69-layer KDA recurrent/chunkwise WY & Delta-Log commit, Strict-NoPE Sparse-MLA + DSA, Latent MXFP4 MoE, XTML, and `MoonViT3d`.
- **[$K_2 \square K_8$ ConnectX-7 RoCEv2 Fabric & Collectives](docs/k2k8-roce-collectives.md)** — Dual-PCIe Gen5 x4 4-HCA wiring, canonical rank order, non-uniform port table, lockless `ibv_td` verbs, 2-hop/3-hop `AR16`, 7-phase $K_8$ XOR schedule, `EP=16`, and 1-hop `OwnerCache`.
- **[`Tree-DSpark` Speculative Decoding & Lossless Verification](docs/speculative-tree-dspark.md)** — 16-way sharded 5-layer Qwen3-SWA drafter, BF16 `VanillaMarkov(512)` + `confidence_head`, `TreeCostV2` hurdle, `SkeletonSAM`/`PLD`, lossless tree verifiers, and `E[tau]` sensitivity.
- **[Cluster Operations & Deployment Runbook](docs/running-spark16.md)** — Build targets, `spark-00` root disk guard, `fleet_preflight.py` checks, VRM `acpitz <= 81.5 °C` closed-loop pacing, multi-tenant `cache_salt` security, and clean teardown.
- **[Parity Harness & Power-On Qualification Guide](docs/parity-and-qualification.md)** — Offline macOS sanitizer gates, 0-ULP distributed parity checks, outcome taxonomy (`PASS`/`partial`/`failed`/`unsafe`/`not measured`), and live 16-node qualification procedures.
