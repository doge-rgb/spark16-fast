# `spark16-fast` — Native 16-Spark `sm_121a` CUDA & $K_2 \square K_8$ RoCEv2 Engine for Kimi K3.1 Pro

`spark16-fast` runs the 93-layer Kimi K3.1 Pro model across 16 GB10 systems (`spark-00` through `spark-15`) using C++20, CUDA and ConnectX-7 RoCEv2. It loads the target as eight expert partitions with two tensor-parallel halves each. It can verify speculative trees from DSpark, a suffix automaton and prompt lookup.

## 2026-12-26 live measurements (updated 2026-12-27)

CUDA 13.0.88 compiled the `sm_121a` binaries (`0` bytes stack frame, `0` register spill loads/stores across all `112` compiled kernel instantiations), alongside the **host-compiled & unit/E2E tested on ARM64** CPU reference engine and HTTP server. Drivers were `580.196.07` on 15 nodes and `620.73.04` on `spark-04`. Each node used a `2,200 MHz` GPC clock cap with `79.5–81.5 °C` fleet VRM thermal pacing. Checkpoint revisions match the provenance table below (`Blackfrost-Research/Kimi-K3.1-Pro-DERISKED-v2` @ `85018f0b8b8724ae033e283a58e4562b7b6e2584` + `Inferact/Kimi-K3.1-Pro-DSpark` @ `50f5a10c9385fb9a225c534dda8f7a1f5ae87110`, opened strictly `O_RDONLY` in `EP=8, MoE-TP=2` `OwnerCache` mode).

| Date | Suite & Profile (`ea144a8` / `08eb7ac`) | Workload & Measurement Boundary | Measured Result | Fleet Telemetry & Hygiene | Verdict |
| :--- | :--- | :--- | :--- | :--- | :--- |
| **2026-12-27** | **16-Node RoCEv2 Micro-Collectives & `sm_121a` Kernels** (`9bb9317`) | Standalone 64-HCA / 256-QP `IbverbsK2K8Fabric` (`14 KiB` / `112 KiB`) & rotating cold-DRAM (`256–982 MiB` >> `24 MiB` L2) kernel benchmarks | **`14 KiB` `AR16`: `20.52 µs`** (`p99 = 26.26 µs`)<br>`112 KiB` `AR16`: `43.76 µs`<br>`PAIR_AG16`: **`8.36 µs`**; `OwnerCache`: **`13.46 µs`**<br>Narrow-`M` `TP=16` BF16: **`196.1–257.2 GB/s`**<br>Grouped `MXFP8 × MXFP4` MoE: **`236.3–242.3 GB/s`** | `0` ULP collective mismatch (`10,457.43 MiB` TX == RX); `0` spills across `112` kernels | **`PASS`** |
| **2026-12-27** | **Native Agent Tool-Calling & 3-Protocol Live Qualification** (`ea144a8`, `1,049,600`-tok pool, `1,048,576` max context) | 14-case live 93-layer suite across `/v1/chat/completions`, `/v1/messages` (+ `count_tokens`), `/v1/responses`, 45-tool SSE, parallel tool SSE, `</think>`-deferred JSON Schema PDA, 6-round error recovery, mid-turn `role:"system"` + `tool_reference`, and live Claude Code `2.1.358` & Orca public-web MCP round-trips | **`14 / 14` cases passed (`100%`)**<br>5-call / 6-round tool chains + `is_error` recovery **`PASS`**<br>45-tool & parallel streaming SSE (`0` XTML tag leaks) **`PASS`**<br>Live web search + HTTPS page read (`search_fail = 0`) **`PASS`** | `16/16` ranks online, `0` RDMA faults, `11.22 GiB` min `MemAvailable`, `80.0 °C` max VRM | **`PASS` (`14/14`)** |
| **2026-12-27** | **4-Gate End-to-End Quality Qualification** (`08eb7ac`, `r8`, `W=4`, `T=0`, default thinking) | Client-side streaming SSE (`max_tokens=8192`): `math_reasoning`, `python_codegen` (sandboxed AST + tests), `chinese_qa`, `multi_turn_tools` | **`4 / 4` gates passed (`100%`)**<br>`math_reasoning`: `3,481` tok (`9.66 tok/s`)<br>`python_codegen`: `3,367` tok (`9.30 tok/s`)<br>`chinese_qa`: `6,171` tok (`931` vis, `5.16 tok/s`)<br>`multi_turn_tools`: `2` tool round-trips **`PASS`** | `31.6 s` cold-boot readiness, `0` RDMA faults, `79.8 °C` peak VRM, `14.0 GiB` min `MemAvailable`, `99.9997%` ConnectX-7 share | **`PASS` (`4/4`)** |
| **2026-12-27** | **Long-Context 3-Needle Cold & Warm TTFT (`8K / 32K / 65K`)** (`08eb7ac`, `r8`) | Client-wall `first_packet_ms` (`stream=true`), cold (`cache_salt`) vs warm `HybridRadixPrefixCache` (paged `OwnerCache` MLA KV + FP32 KDA state snapshots), 3-needle exact verification | **`8K`**: Cold `25.68 s` (`319.0 tok/s`), **Warm `0.650 s`**<br>**`32K`**: Cold `164.30 s` (`199.4 tok/s`*), **Warm `0.694 s`** (`32,640` reused)<br>**`65K`**: Cold `413.53 s` (`158.5 tok/s`, `28.16 TB` HCA), **Warm `0.787 s`** (`65,408` reused) | **`6 / 6` needle checks `PASS`**; `0` engine RDMA faults (*`32K` cold survived `426` physical DAC carrier micro-flaps via `268 ms` RC QP retry; `65K` warm peaked `81.9 °C`) | **`PASS` (`6/6` needles)** |
| **2026-12-27** | **Lossless `W=1` vs `W=4` `3,072`-Token Decode & `C=1..32` Concurrency** (`08eb7ac`, `r8` & `r5`) | `C=1`: `3 × 3,072` greedy (`T=0, seed=42`) + `3 × 3,072` stochastic (`T=1.0, top_p=0.95, seed=42`) at `W=1` and `W=4`; `C=1..32` (`1,024` tok/client, `W=4`, `r8`); short `128`-tok `C=1` (`r5`) | **Bit-exact SHA-256 digest match across `W=1` & `W=4` on `6/6` (`3` greedy + `3` stochastic) `3,072`-tok runs**<br>`C=1` short (`128` tok): `10.04 tok/s` (`W=1`) $\to$ **`17.87 tok/s` (`W=4`, `+78%`)**<br>`C=1` `3,072`-tok sustained (incl. VRM holds): `6.51` (`W=1`*) $\to$ **`10.64 tok/s` (`W=4` `T=0`, `2.39 tok/step`, `+63%`)**, `10.02 tok/s` (`W=4` `T=1`)<br>**Concurrency (`r8`)**: `9.68` (`C=1`) $\to$ `19.88` (`C=4`) $\to$ `21.83` (`C=8`) $\to$ `29.51` (`C=16`) $\to$ **`42.28 tok/s` (`C=32`)** (`C=64` `r5` short: `31.02 tok/s`; `C=64` `r8` long `partial` / stopped early) | `0` engine RDMA faults; `12.7–15.3 GiB` min `MemAvailable`; host-staged CPU-proxy collectives (`395` collectives/pass) + VRM thermal holds (`79.5 °C`) currently bound end-to-end step rate below SGLang `R6v4` | **`PASS`** (`C=64` long `partial`) |


---

## Checkpoint Provenance & Mandatory Lossless Precision Policy

| Artifact / Runtime Layer | Exact Immutable Identifier / Digest | Key Physical & Numerical Properties |
| :--- | :--- | :--- |
| **Target Model Checkpoint** | `Blackfrost-Research/Kimi-K3.1-Pro-DERISKED-v2` @ `85018f0b8b8724ae033e283a58e4562b7b6e2584` | `2,780,095,495,552` total params (`104,352,612,352` active/tok = `208.71 GFLOPs/tok`); `1,454.068 GiB` across 96 SafeTensors shards (`497,340` tensors) |
| **Companion Draft Checkpoint** | `Inferact/Kimi-K3.1-Pro-DSpark` @ `50f5a10c9385fb9a225c534dda8f7a1f5ae87110` | `62` BF16 tensors (`4.96 GB` / `4.62 GiB`): 5-tap `AttnResidual` fusion + 5 Qwen3-SWA-2048 GQA layers + BF16 `VanillaMarkov(512)` + `confidence_head` |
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

### Runtime design

- The 16 ranks form two eight-node switch islands with eight direct cross-island links. Each rank stripes transfers over two rails. A CPU proxy posts RDMA writes from registered coherent memory. Host-side synchronization and staging still contribute to step time.
- A single target forward handles a prefill chunk or the concatenated rows of active trees. Small matrices use narrow BF16 and Tensor Core kernels. Larger dense products use cuBLAS when available. Grouped MXFP8 × MXFP4 work is restricted to local experts with routed tokens. The 3,584-wide latent reduction precedes routed normalization.
- Three MLA layers per rank own the compressed KV cache. All ranks hold DSA keys. Together these require 5,200 bytes per token per rank. The tested 262,144-token pool uses about 1.27 GiB per rank before page metadata.
- KDA performs a batched causal convolution and a register-resident recurrence during prefill. Verification stores FP32 update data for each tree row and replays the accepted ancestry. At a 16-node cap the log uses 14.58 MiB per slot, in addition to the committed state.
- DSpark uses the target's block-prefix states after layers 76, 80, 84, 88 and 92. A 2,048-token sliding window, Markov proposals, the suffix automaton and prompt lookup feed the speculative tree. Set `max_spec_tree_nodes` to 1 to disable drafting per request. The server can return generated token IDs on a non-streaming request with `return_token_ids`.
- Segmented CUDA graphs cover eligible short single-slot verifies. The scheduler checks the hottest rank before prefill and every 16 decode steps. It holds at 81.5 °C until the temperature falls to 79.5 °C and enforces an 8 GiB allocation floor.


---

## Performance Targets vs. Measured SGLang Baselines

### 1. Analytical Target Summary (Anchored to `R6v5` / `R6v4` / `R6v2` / `R3`)

The following target rows represent **`model prediction (hindcast-checked vs SGLang R3/R6v4; uncalibrated end-to-end on spark16-fast)`**. See [`docs/roofline-and-targets.md`](docs/roofline-and-targets.md) for the complete byte/FLOP derivations.

| Workload & Measurement Regime | Best Measured 16-Node SGLang (`R6v5`/`R6v4`/`R6v2`/`R3`) | `spark16-fast` **Default Lossless** (`BF16` Dense + `MXFP4` Routed) **[Target — `not measured`]** | Lossless Speedup vs. Best SGLang | Opt-In Lossy `--dense-mxfp8` *(Requires 4/4 Quality Gate)* **[Target — `not measured`]** |
| :--- | :--- | :--- | :--- | :--- |
| **`C=1` Non-Spec Decode (`M=1`)** | **`12.50 tok/s`** (`79.96 ms`, `R3`) | **`~25.5 – 27.0 tok/s`** (`~38.0 ms` DRAM floor) | **`~2.05× – 2.16×`** (LPDDR5x physics ceiling) | `~42 – 46 tok/s` (`~22–24 ms`) |
| **`C=1` Speculative Decode (`Tree-DSpark`)** | **`28.15 tok/s`** (`126.33 ms`, `R6v4`; `33.0–37.6` code/math `R6v5`) | **`85 – 135 tok/s`** (`W=16..24`, `s16sim`: `114.9 tok/s`) | **`~3.0× – 4.8×`** vs `R6v4` | `125 – 175 tok/s` (`~4.4× – 6.2×`) |
| **`C=8` Matched-Concurrency Decode** | **`49.89 tok/s`** (`C=8` measured peak, `R6v4`) | **`165 – 235 tok/s`** (`W=12`, `s16sim`: `219.6 tok/s`, `<=131K` tok/slot KV) | **`~3.3× – 4.7×`** (matched `C=8`) | `240 – 330 tok/s` (`~4.8× – 6.6×`) |
| **`C=16..32` Medium-Batch Decode** | SGLang `C>=16` **`not measured`** (`49.89` @ `C=8`, `R6v4`) | **`250 – 520 tok/s`** (`M=128..256`, `<=32.8K` tok/slot @ `C=32`) | **`~5.0× – 10.4×`** vs `R6v4` peak | `380 – 720 tok/s` (`~7.6× – 14.4×`) |
| **`C=64..256` High-Batch Ridge Decode** | SGLang `C>=16` **`not measured`** (`49.89` @ `C=8`; naive KDA branches OOM `C>=16..24`) | **`2,400 – 3,350+ tok/s`** (`M=1024..2048`, Delta-Log KDA; **`<=4,100` mean KV tok/slot @ `C=256`**) | **`~48× – 67×`** vs `R6v4` peak | **`3,500 – 5,200+ tok/s`** (**`~70× – 104×`** vs `R6v4` peak) |
| **`65K` Cold `SP=16 + EP=16` Prefill** | **`660.87 tok/s`** (`99.164 s`, **`16.50 TB` RDMA**, `R6v2`) | **`6,000 – 6,800 tok/s`** (`~9.6–10.9 s`, **`61.5 GB` RDMA**) | **`~9.1× – 10.3×`** (**`268×` less RDMA**) | `8,500 – 10,000 tok/s` (`~12.9× – 15.1×`) |
| **`65K` Warm Suffix TTFT (`>=1` new tok)** | **`527 ms`** (`0.527 s`, `R6v2`) | **`~40 – 50 ms`** (COW KV + KDA snapshot + 1 target pass) | **`~10.5× – 13.2×`** vs `R6v2` | `~28 – 36 ms` (`~14.6× – 18.8×`) |
| **`65K` Exact `T=0` Output Replay** | — | **`< 5 ms`** (`response-cache / non-comparable`, isolated `cache_salt` only) | *Excluded from inference multipliers* | `< 5 ms` (`response-cache / non-comparable`) |
| **`1M` (`1,048K`) VRM-Paced Cold Prefill** | **`failed` @ `112,640` tok** (`R6v4` VRM `85.5 °C`); `R6v5` **`not measured`** | **`~230 – 290 s` (`3.8 – 4.8 min`)** (`acpitz <= 81.5 °C`, `s16sim`: `266.1 s`) | **Thermally safe completion vs. `failed`** | `~180 – 225 s` (`3.0 – 3.8 min`) |

> [!WARNING]
> **Multi-Tenant Prefix-Cache Isolation:** `HybridRadixPrefixCache` hashes 64-token blocks with `(namespace_id, cache_salt_hash, tokens)`. Multi-tenant deployments **must** supply a distinct per-tenant `cache_salt` (or pass `--no-prefix-cache` / `S16_REQ_FLAG_NO_PREFIX_CACHE`) to prevent cross-tenant prefix-existence timing side channels. Furthermore, `< 5 ms` exact output replay applies only to deterministic `temperature = 0` requests within the same `cache_salt` and is never counted as an inference forward-pass speedup.

### 2. Speculative Acceptance Sensitivity (`E[tau] = 3.514 .. 8.0`, Default Lossless BF16)

Because speculative decode throughput scales linearly with expected accepted tokens per step $\mathbb{E}[\tau]$, `s16sim` models throughput across the conservative `R6v5` measured linear-chain baseline ($\mathbb{E}[\tau] = 3.514$) through tree-expanded `Tree-DSpark` regimes (`not measured` on live cluster):

| Regime (Default Lossless BF16 Dense) | Step Time (`s16sim`) | `E[tau] = 3.514` *(Measured `R6v5` Linear)* | `E[tau] = 4.5` | `E[tau] = 5.5` | `E[tau] = 6.5` | `E[tau] = 8.0` | Anchor Baseline (`R6v4`) |
| :--- | ---: | ---: | ---: | ---: | ---: | ---: | :--- |
| **`C=1` Single-Stream (`W=20`)** | `66.1 ms` | `53.1 tok/s` (`1.89×`) | `68.1 tok/s` (`2.42×`) | `83.2 tok/s` (`2.96×`) | `98.3 tok/s` (`3.49×`) | `121.0 tok/s` (`4.30×`) | `28.15 tok/s` (`C=1`) |
| **`C=8` Matched-Concurrency (`W=12`)** | `204.0 ms` | `137.8 tok/s` (`2.76×`) | `176.5 tok/s` (`3.54×`) | `215.7 tok/s` (`4.32×`) | `254.9 tok/s` (`5.11×`) | `313.7 tok/s` (`6.29×`) | `49.89 tok/s` (`C=8`) |
| **`C=256` Ridge-Batch (`W=8`, `<=4.1K` ctx/slot)** | `531.9 ms` | `1,691.4 tok/s` (`33.9×`) | `2,165.9 tok/s` (`43.4×`) | `2,647.3 tok/s` (`53.1×`) | `3,128.6 tok/s` (`62.7×`) | `3,850.6 tok/s` (`77.2×`) | `49.89 tok/s` (`C=8` peak; `C>=16` `not measured`) |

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
