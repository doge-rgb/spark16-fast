# First-Principles Roofline & Target Decomposition (`spark16-fast`)

## 2026-12-26 live measurements (updated 2026-12-30)

The qualification runs used CUDA 13.0.88 (`sm_121a`, `0` stack / `0` register spills across all compiled kernel instantiations), drivers `580.196.07` on 15 nodes and `620.73.04` on `spark-04`, and a `2,200 MHz` GPC clock cap with `81.5 °C` VRM pacing. The checkpoint identifiers below apply to every live row (`O_RDONLY` `EP=8, MoE-TP=2` `OwnerCache` mode, `1,049,600`-token KV pool, `1,048,576` max context).

- **2026-12-30 Zero-CUDA Direct-Blackwell (`BACKEND=direct`) Qualification (`OpenRM/UVM + GPFIFO + QMD v5.0 + MMIO doorbell`, full receipts in [direct-qualification.md](direct-qualification.md))**:
  - **Zero-CUDA Runtime & Cold-Start Headroom**: `16/16` live serving processes verified free of `libcuda.so.1`, `libcudart`, `libcublas`, and `libnvrtc` in `/proc/<pid>/maps` (`5.49 MiB` bundle vs `15.3 MiB` CUDA build); 16-node cold startup to `/health` 200 completed in **`34.2 s`** (both `--dense-mxfp8` and `--bf16-dense`, including 14 pre-captured `WholePassGraph` shapes and `4,800`-row `SP=16` scratch + `mla_qa_repl`), preserving **`9.42–10.69 GiB`** `MemAvailable` and **`73.6–78.1 °C`** max board VRM temperature.
  - **Long-Context Prefill & Sub-Page Radix Snapshots**: `4,800`-row `SP=16` (`rows >= 96`) + compact island MLA KV broadcast (`rows >= 256`) lifted `8K / 32K` cold prefill to **`668.7 / 660.4 tok/s`** (**`12,249.8 / 49,618.7 ms`**, **`1.65×` faster than `r9` CUDA** `404.8 / 401.1 tok/s` and ahead of SGLang `R6v2` `604.3 / 648.2 tok/s`); sub-page Radix prefix snapshots cut `32K` changed-question warm TTFT (`32,688 / 32,768` reused) to **`404.0 ms`** (**`51.4×` faster than `r9` `20,766.7 ms`**, **`1.35×` faster than SGLang `547.0 ms`**) and `8K` warm TTFT (`8,112 / 8,192` reused) to **`422.7 ms`** (`4/4` 3-needle exact match).
  - **Multi-Stream Coalescing & Scaling (`C=1..32`, `512` tok/stream)**: Sliding HTTP burst coalescing merged every `C=4..32` burst into `1` prefill pass, reaching **`50.85 tok/s` (`MXFP8`, `897.1 ms` median TTFT) / `51.32 tok/s` (`BF16`) at `C=4`**, **`65.65 tok/s` (`MXFP8`) / `68.59 tok/s` (`BF16`) at `C=8`**, **`95.80 tok/s` (`MXFP8`, `2,950.2 ms` TTFT) / `95.30 tok/s` (`BF16`) at `C=16`**, and **`130.85 tok/s` (`5,428.8 ms` TTFT) at `C=32`** (**`2.62×` SGLang's `C=8` `49.89 tok/s` OOM ceiling**, and **`1.70×–1.86×` faster median TTFT** than `r9` CUDA across `C=4..32`).
  - **Single-Stream `C=1`, Parity & Agent Verification**: `6/6` `W=1 == W=24` SHA-256 bit-exact parity passed in both `--dense-mxfp8` (`28.20 tok/s` E2E / `28.59` Decode greedy mean, `24.22 tok/s` seeded stochastic mean, `15.78 tok/s` `W=1`) and `--bf16-dense` (`25.67 tok/s` greedy mean, `24.45 tok/s` stochastic mean, `13.71 tok/s` `W=1`), alongside `15/15` live agent tool checks; uncached `quality` TTFT dropped to **`428.8–688.9 ms`** (**`335.6 ms`** on `multi_turn_tools` final turn at `max` effort, **`291.5 ms`** at `high` effort where all `4/4` gates pass cleanly and `python_codegen` reaches **`48.02 tok/s` E2E / `48.90` Decode**).

- **2026-12-27 Wave-8 `--dense-mxfp8` vs. `--bf16-dense` Matched A/B Qualification (`r9-mxfp8` vs. `r9-bf16`)**:
  - **Cold-Start & Fabric Stability**: 16-node cold-start readiness completed in **`31.0 s`** (`--dense-mxfp8`, incl. in-place `6.35 GB/rank` target + `DSpark` block-32 `E4M3+UE8M0` quantization and `13` pre-warmed `WholePassGraph` executables) and **`31.6 s`** (`--bf16-dense`), preserving **`8.87–10.18 GiB`** `MemAvailable`, **`74.8–78.4 °C`** max board VRM temperature (`0` thermal trips), and **`0`** 64-HCA hardware retransmit/sequence-error counter deltas (`packet_seq_err = 0`, `roce_adp_retrans = 0`).
  - **Matched `--bf16-dense` vs. `--dense-mxfp8` Decode A/B**:
    - **`C=1` `W=1` (no-spec)**: `--bf16-dense` measured **`15.82–16.20 tok/s` (`61.7–63.2 ms/step`, `1.30×` vs. SGLang `R3` `12.50 tok/s`)**; `--dense-mxfp8` cut step time by `~10.8 ms` to **`19.01–19.13 tok/s` (`52.16–52.48 ms/step`, `1.52×` vs. `R3`)**.
    - **`C=1` `W=8` (`Tree-DSpark` + adaptive survival bucket pruning)**: `--bf16-dense` reached **`32.25 tok/s` (`104.03 ms/step`, `1.15×` vs. `R6v4` `28.15 tok/s`)**; `--dense-mxfp8` reached **`43.74–47.84 tok/s`** on code/math (`100.77 ms/step`, `E[tau] = 4.83`, visible **`51.09 tok/s`**, **`1.16×–1.70×` vs. SGLang**) and **`29.09 tok/s` (`39.15` max) greedy / `28.96 tok/s` (`37.78` max) stochastic (`T=1.0, top_p=0.95`)** across the 3-case `1,024`-token long-thinking suite with **`6/6` bit-exact SHA-256 parity (`W=1 == W=8`)**.
    - **4-Gate `DERISKED-v2` Quality under `--dense-mxfp8`**: **`4/4 PASS`**, beating SGLang `R6v5` on every case — `python_codegen` **`43.74 tok/s`** (vis **`51.09`** vs. `R6v5` `37.60`/`46.78`), `math_reasoning` **`37.63 tok/s`** (vis **`46.73`** vs. `33.00`/`43.30`), `multi_turn_tools` **`30.31 tok/s`** (vs. `26.59`), and `chinese_qa` **`20.23 tok/s`** (`8,192` tok, vis **`23.05`** vs. `16.16`/`18.54`).
    - **Concurrency & Warm TTFT**: Auto-scaled concurrency measured **`49.26–51.13 tok/s` (`C=4`) $\to$ `60.07–70.50 tok/s` (`C=8`, `1.20×–1.41×` vs. `R6v4` `49.89`) $\to$ `87.36–105.34 tok/s` (`C=16`, BF16 `103.20`) $\to$ `117.95–132.14 tok/s` (`C=32`, `2.36×–2.65×` vs. SGLang `C=8` ceiling)**; `8K` exact 3-needle changed-question warm TTFT dropped to **`372.5 ms`** (**`1.44×` faster than `R6v2` `537 ms`**; `8K`/`32K` cold prefill in `EP=8, MoE-TP=2` replicated-token mode measured `404.8`/`401.1 tok/s`).
- **Micro-Collectives & Cold-DRAM `sm_121a` Kernels (`9bb9317`)**: 16-node 64-HCA `14 KiB` `AR16` measured **`20.52 µs`** (`p99 = 26.26 µs`), `112 KiB` `AR16` **`43.76 µs`**, `PAIR_AG16` **`8.36 µs`**, `OwnerCache` **`13.46 µs`**; cold-DRAM (`256–982 MiB` rotating slabs) narrow-`M` `TP=16` BF16 projections hit **`196.1–257.2 GB/s`** and grouped `MXFP8 × MXFP4` MoE hit **`236.3–242.3 GB/s`**.
- **Earlier Lossless BF16 Qualification (`08eb7ac` / `ea144a8`, `2026-12-26` `r8`, pre-Tegra-cpuidle & board-VRM sensor fix)**:
  - **4-Gate Quality & 14-Case 3-Protocol Agent Tool-Calling**: **`4/4 PASS`** and **`14/14 PASS`** across `/v1/chat/completions`, `/v1/messages` (+ `count_tokens`), `/v1/responses`, 45-tool SSE, parallel tool SSE, `</think>`-deferred JSON Schema PDA, 6-round error recovery, and mid-conversation `role:"system"` + `tool_reference`.
  - **`8K / 32K / 65K` 3-Needle Cold & Warm TTFT (`r8`)**: **`6/6 PASS`** — `8K` Cold `25.68 s` (`319.0 tok/s`) / Warm `0.650 s`; `32K` Cold `164.30 s` (`199.4 tok/s`, survived `426` physical DAC carrier micro-flaps with `0` engine RDMA faults) / Warm `0.694 s` (`32,640` reused); `65K` Cold `413.53 s` (`158.5 tok/s`, `28.16 TB` HCA) / Warm `0.787 s` (`65,408` reused).

The 93-layer target executes one WholePassGraph forward per verify tree (`419` collectives per short pass after replicating `f_a_proj` and `mla_q_a_proj`, down from `443`, with `shared_experts` overlapped across `PairGather` and `ReduceBF16(3584)`).

## Measurement Boundary, Baseline Anchoring & Default Precision Policy

1. **Strict Separation of Measured vs. Inferred vs. Theoretical Target:**
   - **Target Model Checkpoint:** `Blackfrost-Research/Kimi-K3.1-Pro-DERISKED-v2` @ `85018f0b8b8724ae033e283a58e4562b7b6e2584` (`2,780,095,495,552` total params; `104,352,612,352` active GEMM params/tok = `208.71 GFLOPs/tok`; `1,561,217,377,280 B` = `1,454.068 GiB` across 96 SafeTensors shards).
   - **Companion Draft Checkpoint:** `Inferact/Kimi-K3.1-Pro-DSpark` @ `50f5a10c9385fb9a225c534dda8f7a1f5ae87110` (`62` BF16 tensors, `4.96 GB` / `4.62 GiB`).
   - **Baseline Container:** `lmsysorg/sglang:spark@sha256:7627fd3644f0fd606d3ca62fd294fe5f1501fa10ed3f33f3f6090264e4b10676`.
   - **Outcome Semantics:** `PASS`, `partial`, `failed`, `unsafe`, and `not measured` are distinct states and never conflated.
2. **Primary Baseline Anchor (`R6v4` / `R6v5`, Newest Tested):**
   - All headline speedup multipliers in `spark16-fast` are anchored directly against the best measured 16-node SGLang profiles **`R6v4` / `R6v5`** (`2026-12-26`) and **`R6v2` / `R3`** (`2026-12-24..25`). Earlier `Config C` (`2026-12-17`) and 15-node `PP=15` (`2026-12-06`) results appear strictly as historical context rows.
3. **Lossless BF16 Dense + MXFP4 Routed Is the Mandatory Default:**
   - `DERISKED-v2` modified **exclusively BF16 matrices** (`1,048` BF16 tensors: `120` clean DWM across `L24..L83` + `928` orthogonalized BF16 SFT matrices; **`0` MXFP4 weight or UE8M0 scale bytes were altered**).
   - Therefore, **Lossless `BF16` Dense + `MXFP4` Routed** is the strict default execution mode. **`--dense-mxfp8` (`E4M3 + block-32 UE8M0` on dense projections) is an explicit opt-in lossy mode** that must pass full `DERISKED-v2` quality gating before use.

---

## 1. Measured GB10 (`sm_121a`) & ConnectX-7 Silicon Ceilings

Measured directly on `spark-00..spark-15` (Ubuntu 24.04 ARM64 `7.0.0-1027-nvidia`, driver `580.196.07`, ConnectX-7 FW `28.50.1002`, `rdma-core 50.0`) at the production `2,200 MHz` GPC clock cap:

| Subsystem & Metric | 1× GB10 Node (Measured) | 16× GB10 Aggregate (`spark16`) | Measurement Condition / PTX Instruction |
| :--- | ---: | ---: | :--- |
| **`MXFP8 × MXFP4 -> FP32` Tensor Core** | **`214.00 TFLOPS`** | **`3,424.0 TFLOPS` (`3.424 PFLOPS`)** | `mma.sync.aligned.kind::mxf8f6f4.block_scale.scale_vec::1X.m16n8k32` @ `2.20 GHz` |
| **`MXFP8 × MXFP8 -> FP32` Tensor Core** | **`213.68 TFLOPS`** | **`3,418.9 TFLOPS` (`3.419 PFLOPS`)** | `mma.sync.aligned.kind::mxf8f6f4.block_scale.scale_vec::1X.m16n8k32` @ `2.20 GHz` |
| **`BF16 × BF16 -> FP32` Tensor Core** | **`107.06 TFLOPS`** | **`1,713.0 TFLOPS` (`1.713 PFLOPS`)** | `mma.sync.aligned.m16n8k16.row.col.f32.bf16.bf16.f32` @ `2.20 GHz` |
| **LPDDR5x UMA Bandwidth (Sustained)** | **`235.0 – 248.0 GB/s`** | **`3.760 – 3.968 TB/s`** | `240.2 GB/s` live MXFP4 MoE decode; `248.0 GB/s` cold `cudaMalloc` (`273.0 GB/s` = `4.368 TB/s` theoretical peak) |
| **24 MiB L2 Cache Bandwidth (`cudaMalloc`)** | **`1,524.4 GB/s`** | **`24.39 TB/s`** | `12 MiB` L2-hot (`1,374.6 GB/s` via wait-warp `prefetch.global.L2`; `438.6 GB/s` on `cudaHostRegister`) |
| **Inference UMA budget** | **`107.89–108.62 GiB`** | **`1.69–1.70 TiB`** | `117.89–118.62 GiB` clean `MemAvailable` less the `10 GiB` runtime reserve per node |
| **1-Hop RoCEv2 RDMA Write (`16 B` / `4 MiB`)** | **`1.43 µs` / `23.5 GB/s`** | **`1.6 Tb/s` unidir / `3.2 Tb/s` bidir** bisection | Dual-rail (`rocep1s0f* + roceP2p1s0f*`), `IBV_MTU_1024`, `gid_index=3`, `traffic_class=0` (`13.6 GB/s` single-rail) |
| **Intra-Switch Sibling `PAIR_LOCAL` (`pos ^ 1`)** | **`13.87 µs` (`4 KiB`)** | `8` concurrent sibling pairs | `15.74 µs` @ `24 KiB`, `25.43 µs` @ `128 KiB` (GPU stage + CPU proxy + RDMA + `__ldcv`) |
| **16-Rank 8-Lane Verbs `AR16`** | **`44.34 µs` (`10 KiB`)** | `49.32 µs` (`60 KiB`), `86.50 µs` (`320 KiB`) | 3-hop `SCATTER->PAIR->COLLECT`; `4.964 ms` @ `40 MiB` (`7.2×` faster than `~320 µs` 16-hop NCCL ring) |

**Arithmetic Intensity Ridge Points (at `245 GB/s` sustained UMA bandwidth):**
- **BF16 Dense GEMM (`2 B/param`, `107.06 TFLOPS`):** `437.0 FLOP/B` $\implies$ **`M_ridge = 437` active tokens**.
- **MXFP8 × MXFP4 MoE GEMM (`~0.531 B/param` incl. UE8M0 scale, `214.00 TFLOPS`):** `873.5–910.6 FLOP/B` $\implies$ **`M_ridge ≈ 455–464` tokens per active expert**.

---

## 2. Measured SGLang Baselines on Spark16 (Ordered Newest-First)

| Test Date | Profile & Parallelism | Workload & Measurement Boundary | TTFT / Prefill Throughput | Decode Throughput (`tok/s`) | Status |
| :--- | :--- | :--- | :--- | :--- | :--- |
| **2026-12-26** | **`R6v5` Current Best + VRM Pacing** (`TP=16, EP=8, MoE-TP=2, PP=1`, 8-lane custom Verbs, `OwnerCache`, CUTLASS `Situ`, `b12x` KDA, BF16 Greedy `DSpark8`, `c2048`, `2200 MHz` cap + `25 ms/chunk` prefill pause) | `1,049,600`-token pool startup + 4-case quality gate (`max_tokens=1024`, HTTP client wall time) | `1,049,600`-token pool allocated (`5.10–6.37 GiB` `MemAvailable`); full 1M cold prefill **`not measured`** (cluster powered off for cooling) | `python_codegen`: **`37.60` committed** (`46.78` vis)<br>`math_reasoning`: **`33.00`** (`43.30` vis)<br>`multi_turn_tools`: **`26.59`**<br>`chinese_qa`: **`16.16`** (`18.54` vis) | **`PASS`** (`4/4` quality, mean `accept_len = 3.514`); 1M cold **`not measured`** |
| **2026-12-26** | **`R6v4` Current Best (Unpaced Prefill)** (`TP=16, EP=8, MoE-TP=2`, same kernel stack as `R6v5` without VRM pacing) | `C=1` 3-case `3,072`-tok decode (`thinking=high`); `C=1, 4, 8` HTTP concurrency; `1,032,192`-tok near-1M cold prefill | Short TTFT: `416.4 ms` (`C=1`), `1,498.4 ms` (`C=4`), `1,543.2 ms` (`C=8`); near-1M cold **`failed`** at `112,640` tok (`190 s`) on VRM `acpitz = 85.5 °C` cutoff | **`C=1` long mean: `28.15 tok/s`** (**`126.33 ms/step`**)<br>`C=1` short: `23.38 tok/s`<br>`C=4` agg: `45.95 tok/s`<br>**`C=8` agg: `49.89 tok/s`** (`7.86`/stream) | Decode **`PASS`**; near-1M unpaced **`failed`** (VRM trip) |
| **2026-12-25** | **`R6v2` / `R4` Context Scaling** (`TP=16, EP=8, MoE-TP=2`, 8-lane Verbs + `OwnerCache` + CUTLASS `Situ` + BF16 Greedy `DSpark8`, `c2048`) | Cold (`cache_salt`) vs Warm Radix KV HTTP client-wall TTFT & `256–512`-tok decode (`thinking=True`) | **`8K`**: Cold **`13.554 s` (`604.26 tok/s`)**, Warm **`0.537 s`**<br>**`32K`**: Cold **`50.552 s` (`648.16 tok/s`)**, Warm **`0.547 s`**<br>**`65K` (`65,534`)**: Cold **`99.164 s` (`660.87 tok/s`**, **`16.50 TB` measured switch RDMA**), Warm **`0.527 s` (`527 ms`, `124,247 tok/s`)** | `8K`: `31.28` cold / `32.89` warm<br>`32K`: `32.41` cold<br>`65K`: `25.94` cold / `30.68` warm | **`PASS`** (exact needle match on all rungs) |
| **2026-12-24** | **`R3` No-Spec Target Baseline** (`TP=16, EP=8, MoE-TP=2`, 8-lane Verbs + CUTLASS `Situ` + `OwnerCache`, **speculative OFF**) | `C=1` single-stream autoregressive decode (`M=1` token/step) | Short TTFT: `~420 ms` | **`12.50 tok/s`** (**`79.96 ms/step` measured**) | **`PASS`** (isolates non-spec target forward cost) |
| **2026-12-17** | *[Historical]* `Config C` / `D4` 7-Link `TP=16, EP=2` (NCCL RoCE + Marlin + Triton DSA + `DSpark8`, `thinking=False`) | `65,792` & `1,045,504` cold HTTP prefill + short decode | `65K` cold: `150.809 s` (`436.3 tok/s`)<br>`1M` cold: `2,481.641 s` (`41.4 min`, `421.3 tok/s`) | Short (`thinking=False`): `24.35–28.26 tok/s`; `65K` whole-req: `2.08 tok/s` | `65K` `PASS`; `1M` **`partial`** (wrong needle under `thinking=False`) |
| **2026-12-06** | *[Historical]* Initial 15-Node `PP=15, TP=1` (Marlin + Triton DSA + `DSpark8`, 3 cross-island links) | `C=1` & `C=2` HTTP decode + `32K` warm context | `32K` warm TTFT: `2.39–2.78 s` | `C=1`: `2.68–4.60 tok/s`; `C=2` agg: `6.13 tok/s` | `PASS` (superseded initial multi-node baseline) |

### Measured vs. Inferred Bottleneck Attribution in `R3` / `R6v4` / `R6v2`
- **Directly Measured Quantities:**
  - Non-speculative `M=1` step latency (`R3`): **`79.96 ms/step`** (`12.50 tok/s`).
  - `DSpark8` `M=8` verify+draft step latency (`R6v4`): **`126.33 ms/step`** (`28.15 tok/s` at mean `accept_len = 3.514`) $\implies$ **`+46.37 ms/step` measured speculative execution delta** across Python scheduler handoffs, split CUDA Graphs, and 7 sequential Markov steps.
  - `65K` (`65,534`-token) cold prefill (`R6v2`): **`99.164 s` (`660.87 tok/s`, `3,068.6 ms` per `2,048`-token chunk)** and **`16.50 TB` measured switch RDMA counter delta** (`251.8 MB` of network traffic per input token because all 16 GPUs redundantly processed all `2,048` chunk tokens!).
- **Inferred Sub-Step Attribution (`R3` `79.96 ms` Breakdown):**
  - Pure per-GPU DRAM weight floor at `M=1` (`6.97 GB` BF16 dense + `1.61 GB * eta_imb` MXFP4 routed @ `245 GB/s`): **`~36.0 – 37.3 ms`**.
  - `442` serialized collective barriers/step (`93` attn `AR16` + `92` MoE `AR16` + `209` `AG16` + `48` `OwnerCache` ops): **inferred `~10 – 20 ms` pure RDMA wire/proxy flight + `~15 – 25 ms` PyTorch stream / split-graph launch & unoverlapped barrier tail gap**.

---

## 3. Per-Node UMA Memory Budget & Bytes-Read-Per-Step Physics

### 3.1 Memory per node

The allocator checks Linux `MemAvailable` against the requested bytes and a 10 GiB reserve. The rows below are estimates for capacity planning. The arithmetic partition of a checkpoint omits replicated tensors, transient workspaces, alignment and the runtime.

| Allocation | GiB per node | Basis |
| --- | ---: | --- |
| Target | 90.88 | 1,454.068 GiB divided by 16 |
| Draft | 0.29 | 4,959,959,810 bytes divided by 16 |
| OwnerCache and DSA keys | 1.27 | 262,144 tokens at 5,200 bytes per token |
| KDA state and replay | 2.585 | 64 slots at 26.785 MiB plus 16 rows at 955,512 bytes each per slot |
| KDA snapshots | 1.674 | 64 lossless snapshots of FP32 recurrent state and BF16 convolution history |
| DSpark context | 0.324 | 64 active rings and 64 snapshot rings, plus pending fusion inputs |

At TP=16 each snapshot holds 28,085,760 bytes of KDA state and, with DSpark enabled, a 2,648,320-byte draft ring. The simulator counts `0.158 GiB` of raw ring data for 64 snapshots. The live budget allows about `0.162 GiB` for those rings.

With the full 1,049,600-token KV pool mapped, rank 0 measured `10.34 GiB` of `MemAvailable`. Doubling the snapshot pool would cost about `1.835 GiB` per node, leaving roughly `8.50 GiB` on rank 0. The 64-snapshot cap keeps the measured configuration above the `10 GiB` floor. Dyadic thinning preserves the exact turn tip and spreads checkpoints at 8K intervals through 512K tokens and 16K intervals through 1M on a single growing prefix.

The 1,049,600-token pool in the roofline model would require 5.08 GiB for KV and DSA keys alone. The runtime grows activation buffers with the number of active rows. The simulated memory total cannot guarantee safe startup or the peak footprint of a long prefill.

### 3.2 Per-Node DRAM Bytes Read Per Target Forward Step (`@ 245 GB/s` Sustained UMA)

| Tensor / State Component Read per Node | `M = 1` (`C=1` No-Spec) | `W = 24` (`C=1` Tree-DSpark) | `M = 1,024..2,048` (`C = 128..256` High-Batch) | DRAM Time Floor `@ 245 GB/s` |
| :--- | ---: | ---: | ---: | :--- |
| **BF16 Dense / Shared / Attn / Router / LM Head** *(default lossless)* | **`6.967 GB`** *(unpruned `T>0`)* / `6.858 GB` *(`T=0` pruned)* | **`6.967 GB`** | **`6.967 GB`** *(read once!)* | **`28.44 ms`** *(opt-in `--dense-mxfp8`: `3.592 GB` -> `14.66 ms`)* |
| **MXFP4 Routed Experts (`56` local/layer @ `EP=16`, `17.547 MB` each)** | `1.614 GB × η_imb` (`~1.94 GB` @ `η_imb=1.2`) | `~8.88 GB × η_imb` (`~10.2 GB`, `~5.5` uniq/GPU) | **`90.35 GB`** *(saturates all `56 × 92` local experts!)* | `7.9 ms` (`M=1`) / `41.6 ms` (`W=24`) / **`368.8 ms`** (`M>=1024`) |
| **16-Way Sharded `DSpark` 5-Layer Drafter** | `0 GB` | **`0.294 GB`** | **`0.294 GB`** | `1.20 ms` |
| **`OwnerCache` Sparse-MLA (`TopK <= 2,048` × `3` layers × `656 B`)** | `<= 4.03 MB` | `<= 4.03 MB` (shared prefix) | `C × 4.03 MB` (`0.52–1.03 GB`) | `0.02 ms` (`C=1`) / `2.1–4.2 ms` (`C=128..256`) |
| **DSA Replicated `index_k` (`24 × 132 B × L_ctx`)** | `25.9 MB` (`8K`) / `207.6 MB` (`65K`) | `25.9 MB` (`8K`) / `207.6 MB` (`65K`) | `2.0–6.6 GB` (across `C` slots) | `0.11 ms` (`8K`) / `0.85 ms` (`65K`) |
| **69-Layer KDA State Read+Write + Rank-1 Delta Log** | `56.2 MB` | `~60.0 MB` (delta-log replay) | `C × 60.0 MB` (`7.7–15.4 GB`) | `0.23 ms` (`C=1`) / `31–63 ms` (`C=128..256`) |

#### `T = 0` Cauchy-Schwarz `lm_head` Pruning Scope vs. Default `T = 1.0, top_p = 0.95` 16-Way Sharded `sm_121a` GPU Verification
- **Scope of 2-Stage 4-Bit Cauchy-Schwarz `> 99%` Vocab Pruning:** Certified Q4 upper-bound pruning (`36.7 MB` Q4 + `< 1%` BF16 refinement, saving `109 MB/GPU` = `0.44 ms/step`) applies **strictly to `T == 0` (`kGreedy`) and narrow `top_k <= 64`**.
- **Unpruned `lm_head` & Why Full-Vocab `PAIR_AG16` to Host CPU Is Forbidden at `T > 0`:** Under Kimi K3.1 Pro's default **`T = 1.0, top_p = 0.95`**, `lm_head` streams all **`10,240` local vocab rows** (`146.8 MB/GPU` BF16 $\to$ **`+0.60 ms/step`** @ `245 GB/s`, already included in `6.967 GB`). Naively AllGathering full-vocab logits to host CPU for verification (`256 × 16 × 163,840 = 6.71 × 10^8` FP32 logits = **`2.68 GB`** at `M = 4,096`, or `1.34 GB` at `M = 2,048`) plus host CPU softmax/`top_p` sorting would add **`> 300 ms/step`**.
- **Vocabulary-parallel verification.** The 16 shards each hold 10,240 output rows. Greedy verification gathers target winners across the batch. Stochastic verification uses distributed radix selection over score and token ID for top-k and top-p. Older simulator costs predate this implementation and require separate calibration.

---

## 4. Analytical Decomposition across the Five Target Regimes

> [!IMPORTANT]
> All targets below are derived strictly from the byte/FLOP tables above and anchored against **`R6v4` / `R6v5` / `R6v2` / `R3`**.

### Metric 1: `C = 1` Single-Stream Decode Floor & `Tree-DSpark` Ceiling (vs. `R3` `12.50` & `R6v4` `28.15 tok/s`)
- **Lossless Non-Speculative (`M = 1`) Physical Ceiling:**
  - Streaming `6.967 GB` BF16 dense (`28.44 ms`) + `~1.94 GB` imbalanced MXFP4 routed (`7.92 ms`) + `~1.8–2.5 ms` exposed 2-hop `AR16` tail (`93 × ~24 µs` partially overlapped with `AttnResidual` & wait-warp L2 prefetch) yields **`~38.2 ms/step` (`~26.2 tok/s`)** — an honest **`~2.1×` lossless ceiling over `R3` (`79.96 ms`, `12.50 tok/s`)**. Any higher non-speculative BF16 `C=1` claim would violate GB10 LPDDR5x bandwidth physics.
- **Lossless `Tree-DSpark` (`W = 16..24` Verify Tree) Target (`not measured`):**
  - Capturing target tree verify + 16-way sharded 5-layer `DSpark` + BF16 `VanillaMarkov(512)` + `[1, 7680]` `confidence_head` tree builder in **one zero-sync C++/CUDA Graph** eliminates SGLang's `+46.37 ms` Python/split-graph draft tax and collapses `442` barriers to `185` overlapped `K_2 \square K_8` collectives:
  - Step time at `W = 16..24`: **`~64 – 76 ms/step`** (vs `R6v4` `126.33 ms` at `W=8`). With expected tree acceptance $\mathbb{E}[\tau_{\text{tree}}] \approx 6.5\text{–}9.0$ tokens/step:
    - **Default Lossless BF16-Dense Target:** **`85 – 135 committed tok/s` (`~3.0× – 4.8×` vs `R6v4` `28.15 tok/s`)**.
    - *Opt-In Lossy `--dense-mxfp8` (pending quality gate):* `~52–60 ms/step` $\implies$ `125 – 175 tok/s` (`~4.4× – 6.2×` vs `R6v4`).

### Metric 2: Concurrent Batched + Speculative Decode — Matched `C = 8` (`~2.9× – 4.6×`) to Ridge-Point Saturation (`C = 64..256`, `<= 4K` Ctx/Slot)
- **Matched-Concurrency `C = 8` Comparison (Direct Apples-to-Apples vs. `R6v4` `C = 8` `49.89 tok/s`):**
  - At `C = 8` (`W = 8..12` verify tree/slot $\implies M = 64..96$ active tokens/step), each step streams `6.97 GB` BF16 dense (`28.44 ms`) + `~26–32` unique local experts/GPU (`45.6–56.1 GB` -> `186–229 ms`) + `~9 ms` exposed tail = `~224–266 ms/step`.
  - Across `E[tau] = 3.514 .. 6.5` accepted tokens/slot (`28.1..52.0` committed tokens/step), **default lossless BF16-dense targets `~125 – 230 committed tok/s` at `C = 8` (`~2.5× – 4.6×` matched-concurrency speedup over `R6v4` `C = 8` `49.89 tok/s`)**.
- **Medium Concurrency (`C = 16..32`, `M = 128..256`; SGLang `C >= 16`: `not measured`):**
  - Note: Historical SGLang `R6v4` concurrency testing stopped at `C = 8` (`49.89 tok/s`); **SGLang at `C >= 16` is `not measured`**.
  - Amortizes `6.97 GB` BF16 dense + `~61–78 GB` active local experts across `16..32` streams (`T_step ≈ 290–365 ms`, up to `<= 32K..65K` mean tokens/slot inside the `1.05M` KV pool), yielding **`250 – 520 committed tok/s` lossless**.
- **High-Concurrency Ridge Saturation (`C = 64 .. 256`, `M = 512 .. 2,048`; Workload Bound: `<= 4,100` Mean Tokens/Slot at `C = 256`):**
  - **KV Capacity Bound:** Because the `1,049,600`-token `OwnerCache` KV pool (`5.08 GiB/node`) is shared across all active slots, `C = 64` supports **`<= 16,400` mean tokens/slot** and `C = 256` supports **`<= 4,100` (`~4K`) mean tokens/slot** (high-QPS short/medium-context serving; `65K..1M` long-context requests run at `C = 1..16`).
  - Enabled directly by **Delta-Log Replay KDA Tree Commit** (`7.52 GiB/node` for `C = 256` slots instead of `207 GiB` branch OOM):
  - At `C = 128..256` slots (`W = 8` verify nodes/slot $\implies M = 1,024..2,048$ active tokens/step), batch size crosses GB10's **`437..910 FLOP/B` arithmetic intensity ridge**: **100% of all `896` routed experts (`90.35 GB/node`) + `6.97 GB/node` BF16 dense weights = `97.32 GB/node` max** are streamed **once** (`397.2 ms` weight DRAM floor) while `768` Blackwell SMs execute `213.7–427.4 TFLOPs` of batched Tensor-Core GEMMs (`~310–380 ms` overlapped with `EP=16` AllToAll).
  - Committing `256` slots $\times$ `3.514..6.5` mean accepted tokens (`900 .. 1,664` committed tokens per `~440–480 ms` step):
    - **Default Lossless BF16-Dense Target (`C = 128..256`, `<= 4K` ctx/slot, `not measured`):** **`1,950 – 3,600+ committed tok/s` (`~39× – 72×` vs. `R6v4`'s peak measured `49.89 tok/s` @ `C = 8`; SGLang `C >= 16` `not measured`)**.
    - *Opt-In Lossy `--dense-mxfp8` / `M = 2,048..3,072` (`not measured`):* **`3,000 – 5,200+ tok/s` (`~60× – 104×` vs. `R6v4`'s peak measured `49.89 tok/s`)**.

### Metric 3: `65K .. 1M` Cold `SP = 16 + EP = 16` Prefill (`~9× – 15×` vs. `R6v2` `660.87 tok/s`, `268×` Less RDMA)
- Partitioning prefill chunks 16-way across sequence positions (`SP = 16`) and routing `3584`-D latent tokens via 2-hop $K_2 \square K_8$ `EP = 16` MXFP8 Dispatch (`3,712 B`) + BF16 Combine (`7,168 B`) shrinks network volume from SGLang `R6v2`'s measured **`251.8 MB/token` (`16.50 TB` @ `65K`)** down to **`0.938 MB/token/node` (`61.5 GB` @ `65K` = `268×` less switch/direct RDMA!)**.
- At 65%–72% Tensor-Core MFU with dual-microbatch A/B compute-communication ping-pong (`~90–100 µs/tok` BF16 dense + `~40–44 µs/tok` MXFP8×MXFP4 routed + `~25–28 µs/tok` NoPE DSA Top-2048 & KDA chunk-64 at `65K`):
  - **Default Lossless BF16-Dense `65K` Cold Target (`not measured`):** **`6,000 – 6,800 tok/s` (`~9.6 – 10.9 s` TTFT = `~9.1× – 10.3×` vs `R6v2` `99.164 s`)** *(up to `~9,000–10,000 tok/s` = `~13.6×–15.1×` with opt-in `--dense-mxfp8`)*.

### Metric 4: `65K` Warm Unified Radix KV + KDA-Snapshot TTFT (vs. `R6v2` `527 ms`)
- **Inference Warm Prefix Hit (`>= 1` Uncached Suffix Token — Primary Comparable Metric):**
  - A warm hit attaches `1,024` COW `OwnerCache` pages (`< 20 µs`) and restores a lossless `26.785 MiB` KDA snapshot plus a `2.526 MiB` DSpark ring when drafting. Computing next-token logits still requires **at least one full 93-layer target forward pass (`~38–48 ms`)** over the uncached suffix.
  - **Lossless Suffix-Forward Warm TTFT Target (`not measured`):** **`~40 – 50 ms` (`~10.5× – 13.2×` faster than `R6v2` `527 ms`, and `~2,000×` faster than `99.16 s` cold)**.
- **Multi-Tenant Isolation & Exact Response-Cache Note (`response-cache / non-comparable`):**
  - All `HybridRadixPrefixCache` entries are strictly partitioned by `cache_salt_hash` (and disableable per-request via `S16_REQ_FLAG_NO_PREFIX_CACHE` / `--no-prefix-cache`) to prevent cross-tenant prefix timing side channels.
  - A `< 5 ms` TTFT occurs **only** on a 100% identical prompt + cached first-token response hit at `temperature = 0` within the same isolated `cache_salt_hash`; this is classified strictly as **`response-cache / non-comparable`** and is **never** included in inference speedup multipliers.

### Metric 5: VRM-Safe `1M` (`1,048,576`-Token) Paced Cold Prefill (Completion vs. `R6v4` `failed @ 112K`)
- `R6v4` **`failed`** at `112,640` tokens (`190 s`) when compact-chassis motherboard VRM sensor `acpitz` tripped `85.5 °C` hardware cutoff.
- Locking GPC clocks to `2,200 MHz` and enforcing closed-loop cluster-max `acpitz` pacing via `ThermalPaceState` (`0 ms` pause `< 78.0 °C`; proportional duty pause `78.0..81.5 °C`; hard cooldown hold `>= 81.5 °C`) targets thermally safe **`1M` cold completion in `~230 – 290 s` (`3.8 – 4.8 min`) lossless BF16-dense** (`not measured`), replacing a hard thermal crash with bounded `>= 4.0 °C` VRM headroom.

---

## 5. Speculative Acceptance Sensitivity & Master Target Summary

### 5.1 Speculative Acceptance Sensitivity Table (Default Lossless `BF16` Dense + `MXFP4`, `not measured`)

Because decode throughput scales linearly with mean accepted tokens/step $\mathbb{E}[\tau]$, the table below separates the **already-proven linear-chain acceptance floor (`E[tau] = 3.514` measured on `R6v5` `DSpark8`)** from projected `Tree-DSpark + SAM + PLD` (`W <= 24..32`) tree acceptance regimes:

| Concurrency & Context Envelope | Est. Step Time (`ms`) | **`E[tau] = 3.514`** *(Measured `R6v5` Linear Floor)* | **`E[tau] = 4.5`** *(Conservative Tree)* | **`E[tau] = 5.5`** *(Nominal Tree)* | **`E[tau] = 6.5`** *(Code / Math Tree)* | Measured SGLang Baseline |
| :--- | ---: | ---: | ---: | ---: | ---: | :--- |
| **`C = 1`** (`W = 16`, `<= 1.05M` ctx) | `~64 ms` | **`54.9 tok/s`** (`1.95×`) | **`70.3 tok/s`** (`2.50×`) | **`85.9 tok/s`** (`3.05×`) | **`101.6 tok/s`** (`3.61×`) | **`28.15 tok/s`** (`R6v4` `C=1`) |
| **`C = 1`** (`W = 24`, `<= 1.05M` ctx) | `~71 ms` | `49.5 tok/s` *(pruned by `TreeCostV2`)* | **`63.4 tok/s`** | **`77.5 tok/s`** | **`91.5 – 127 tok/s`** (`E[tau]=6.5..9.0`) | **`28.15 tok/s`** (`R6v4` `C=1`) |
| **`C = 8` Matched** (`W = 8`, `<= 131K` ctx/slot) | `~228 ms` | **`123.3 tok/s`** (`2.47×`) | **`157.9 tok/s`** (`3.16×`) | **`193.0 tok/s`** (`3.87×`) | **`228.1 tok/s`** (`4.57×`) | **`49.89 tok/s`** (`R6v4` `C=8`) |
| **`C = 32`** (`W = 8`, `<= 32.8K` ctx/slot) | `~360 ms` | **`312.4 tok/s`** | **`400.0 tok/s`** | **`488.9 tok/s`** | **`577.8 tok/s`** | *SGLang `C>=16`: `not measured`* |
| **`C = 256` Ridge** (`W = 8`, **`<= 4.1K` ctx/slot**) | `~460 ms` | **`1,956 tok/s`** (`39.2×` vs `R6v4` peak) | **`2,504 tok/s`** (`50.2×`) | **`3,061 tok/s`** (`61.4×`) | **`3,617 tok/s`** (`72.5×`) | *SGLang `C>=16`: `not measured`* (`R6v4` peak: `49.89`) |

### 5.2 Master Roofline & Target Summary (Anchored to `R6v4` / `R6v5` / `R6v2` / `R3`)

| Workload & Metric | Best Measured 16-Node SGLang (`R6v5`/`R6v4`/`R6v2`/`R3`) | `spark16-fast` **Default Lossless** (`BF16` Dense + `MXFP4` Routed) **[Target — `not measured`]** | Lossless Speedup vs. Best Measured SGLang | Opt-In Lossy `--dense-mxfp8` *(Requires Quality Gate)* **[Target — `not measured`]** |
| :--- | :--- | :--- | :--- | :--- |
| **`C=1` Non-Spec Decode (`M=1`)** | **`12.50 tok/s`** (`79.96 ms`, `R3`) | **`~25.5 – 27.0 tok/s`** (`~37–39 ms` DRAM floor) | **`~2.05× – 2.16×`** vs `R3` (physics ceiling) | `~42 – 46 tok/s` (`~22–24 ms`) |
| **`C=1` Speculative Decode (`Tree-DSpark`)** | **`28.15 tok/s`** (`126.33 ms`, `R6v4`; `33.0–37.6` code/math `R6v5`) | **`70 – 130 tok/s`** (`55 tok/s` @ `E[tau]=3.514` floor) | **`~2.5× – 4.6×`** (`1.95×` @ linear `3.514` floor) | `110 – 175 tok/s` (`~3.9× – 6.2×`) |
| **`C=8` Matched-Concurrency Decode** | **`49.89 tok/s`** (`C=8`, `R6v4`) | **`123 – 228 tok/s`** (`M=64..96`, `<=131K` ctx/slot) | **`~2.5× – 4.6×`** matched-`C=8` vs `R6v4` | `175 – 310 tok/s` (`~3.5× – 6.2×`) |
| **`C=16..32` Medium-Batch Decode** | *SGLang `C>=16`: **`not measured`*** (`R6v4` peak: `49.89`) | **`250 – 578 tok/s`** (`M=128..256`, `<=32K` ctx/slot) | `~5.0× – 11.6×` vs `R6v4` peak | `380 – 750 tok/s` |
| **`C=64..256` High-Batch Ridge (`<=4K` ctx/slot)** | *SGLang `C>=16`: **`not measured`*** (`R6v4` peak: `49.89`) | **`1,956 – 3,617 tok/s`** (`M=1024..2048`, Delta-Log KDA) | **`~39× – 72×`** vs `R6v4` peak (`50×+` @ `E[tau]>=4.5`) | **`3,000 – 5,200+ tok/s`** (**`~60× – 104×`** vs `R6v4` peak) |
| **`65K` Cold `SP=16 + EP=16` Prefill** | **`660.87 tok/s`** (`99.16 s`, `16.50 TB` RDMA, `R6v2`) | **`6,000 – 6,800 tok/s`** (`~9.6–10.9 s`, `61.5 GB` RDMA) | **`~9.1× – 10.3×`** (**`268×` less RDMA**) | `8,500 – 10,000 tok/s` (`~12.9× – 15.1×`) |
| **`65K` Warm Suffix TTFT (`>=1` new tok)** | **`527 ms`** (`0.527 s`, `R6v2`) | **`~40 – 50 ms`** (1 target forward + KDA snap)* | **`~10.5× – 13.2×`** vs `R6v2` warm | `~28 – 36 ms` (`~14.6× – 18.8×`) |
| **`1M` (`1,048K`) VRM-Paced Cold Prefill** | **`failed` @ `112.6K`** (`R6v4` VRM `85.5 °C`); `R6v5` **`not measured`** | **`~230 – 290 s` (`3.8 – 4.8 min`)** (`acpitz <= 81.5 °C`) | **Thermally safe completion vs. `failed`** | `~180 – 225 s` (`3.0 – 3.8 min`) |

*\*Note: `< 5 ms` 100%-identical prompt+output replay (`temperature=0`, isolated `cache_salt_hash`) is `response-cache / non-comparable` and excluded from inference multipliers.*
