# System & `sm_121a` Runtime Architecture (`spark16-fast`)

**2026-12-26 · Live qualification is underway** on 16 NVIDIA GB10 Spark nodes (`spark-00` through `spark-15`). The CUDA 13.0.88 `sm_121a` build passed the binary audit and GPU parity tests, including a real-weight layer 1 check at `M=1, 8, 24` on rank 0. [Qualification criteria](parity-and-qualification.md) distinguish that check from 93-layer SGLang parity, end-to-end quality and [matched serving measurements](roofline-and-targets.md).

The live `part16` profile uses 16-way tensor parallelism for attention, eight expert groups and two ranks per expert. Each rank holds 112 half-experts with an intermediate width of 1,536. `C` denotes active slots, `W` counts tree nodes including the anchor, and `M` counts active rows in a forward pass. A prefill batch contains consecutive positions from one slot. A verification batch can contain trees of different widths across slots.

---

## Bounded-pool serving options

Default eight-way ownership distributes the MLA pages. The optional `--replicate-mla` mode stores all 24 layers per rank, computes the same sparse attention on six local heads and bypasses query gathering and context scattering. For a 131,072-token pool, the extra 21 layers cost 1.68 GiB per rank. Both modes use the same page mapping, causal tree mask, copy-on-write and accepted-path commit.

When a latent down-projection shard ends on a 32-element boundary, the producer rounds to BF16 and encodes the same MXFP8 blocks before exchanging them. Each 224-element shard sends 224 E4M3 values and seven UE8M0 scale bytes. The receiver restores both planes in row order. Router logits retain FP32 precision. Unaligned shards and the separate sequence-parallel path retain the BF16 gather.

## 1. Two-Layer Process Architecture & Layout-Locked C ABI (`v1`)

Every node in the 16-node cluster runs the same self-contained C++20 binary `build/s16-serve`, which dynamically loads the engine shared library (`libs16_fast.so` on GB10 Linux ARM64 or `libs16_cpu.{dylib,so}` on macOS/Linux host CPUs) via `dlopen(..., RTLD_NOW | RTLD_NODELETE)` across the layout-locked C11 ABI defined in [`../include/s16_fast.h`](../include/s16_fast.h) (`S16_ABI_VERSION = 1`).

```mermaid
flowchart LR
    subgraph Rank0["Rank 0 Coordinator (spark-07, Island A Slot 7)"]
        HTTP["HTTP/1.1 & SSE Pool (127.0.0.1:8199 default)"]
        XTML["XTML Wire Parser + FlatMergeMap BPE + SHA-256 Think LRU"]
        Pace["PaceHub Smooth SSE Token Pacer"]
        Drv["Lockstep Engine Driver Thread (s16_engine_step)"]
        HTTP --> XTML --> Drv --> Pace --> HTTP
    end

    subgraph Workers["Worker Ranks 1..15 (spark-06 .. spark-00)"]
        WLoop["s16-serve --worker (Zero Open HTTP Ports)"]
        WPoll["poll_ctrl_cmd() on Wired RDMA Control Ring"]
        WStep["Lockstep Layer & Collective Execution"]
        WLoop --> WPoll --> WStep
    end

    Drv -->|"2-Hop Wired RDMA Control Ring (S16M / S16B)"| WPoll
    Drv <-->|"4-HCA Dual-Rail 200GbE Direct-MR Data Plane"| WStep
```

### 1.1 Symmetric Lockstep Replica Invariant
- **Rank 0 (`spark-07`)** schedules requests, distributes Philox4x32 seeds and coordinates pacing. It serves HTTP and SSE on `127.0.0.1:8199` by default. External binding requires `--allow-remote-bind`.
- **Workers on ranks `1..15`** launch with `--worker` and expose no HTTP ports. The wired fabric carries collective payloads. Measure management traffic separately from the four HCA counters on each node.
- **Rank agreement** depends on each rank applying the same step header and payload. Ranks independently assign slots and 64-token KV pages using `LowestFreeBitmap` in [the KV state manager](../include/s16_kv_state.hpp). The ABI supports up to 256 slots. The qualification profile budgets 64.
- **Segmented CUDA Graphs** require an eligible exact row bucket of at most 32 rows, slot 0 only, a short context, no vision rows and no probes. The runtime also supports uncaptured execution for prefill, long contexts and multi-slot verification.

### 1.2 Compile-Time C ABI Layout Locks
The public [C header](../include/s16_fast.h) checks the size and alignment of each ABI structure at compile time in C11 and C++20.

| Struct Name | Exact Size | Alignment | Responsibility |
| :--- | ---: | ---: | :--- |
| `s16_init_cfg_t` | `128 B` | `8 B` | Rank/world geometry, `ep_size`, checkpoint paths, UMA floor (`>= 8 GiB`), `2200 MHz` cap, `81.5 °C` VRM hold |
| `s16_engine_info_t` | `128 B` | `8 B` | `S16_CAP_*` bitmask, `startup_digest`, `pack_digest`, `cache_namespace_id`, `model_id[48]` |
| `s16_submit_opts_t` | `80 B` | `8 B` | `request_id`, `cache_salt_hash`, `seed`, `temperature`, `thinking_effort`, `verify_mode`, stop IDs |
| `s16_step_token_t` | `40 B` | `8 B` | Emitted token ID, `S16_TOK_FLAG_IS_SPECIAL` provenance, `IN_THINK`, `draft_tree_size`, `accepted_in_step` |
| `s16_metrics_t` | `128 B` | `8 B` | Step/token/cache counters, RDMA TX/RX bytes, UMA free/used bytes, `max_vrm_acpitz_c`, `rdma_fault_code` |
| `s16_image_ref_t` | `64 B` | `8 B` | Content SHA-256, spatial `(W, H)`, temporal frames `1..4`, `<\|media_pad\|>` offset/count for `MoonViT3d` |
| `s16_parity_probe_t` | `64 B` | `8 B` | Layer/token/state inspection hook (`L2` norm, `max_abs_val`, `attn_res_nvb`, `state_fnv1a64`) |

---

## 2. Fail-Closed 4-Phase Startup & Wired Control Protocol

The [control protocol](../include/s16_ctrl_wire.hpp) checks that the ranks agree on topology, model layout and runtime configuration before serving requests.

1. **Bootstrap.** Lower ranks dial higher ranks across the configured wired interfaces, using port `29500 + rank` and a 180-second retry window.
2. **Queue pairs.** Each rank uses four ConnectX-7 RoCEv2 HCAs, two per rail type. Verify active ports, the selected RoCEv2 GID and `IBV_MTU_1024` before moving reliable connected queue pairs to `RTS`.
3. **Memory registration.** Ranks exchange 32-byte `DirectSlabMrInfo` records containing virtual base addresses, switch and direct remote keys, and the coherent slab layout checksum.
4. **Agreement.** The 64-byte `StartupAgreement` records include the ABI and protocol revisions, parallelism, feature flags, MTU and digests. The minimum available memory across ranks governs admission with an `8 GiB` floor.

### Two-hop wired RDMA control ring
- **Two-hop tree.** Rank 0 (`spark-07`) sends commands to seven switch peers and its direct partner, rank 3 (`spark-11`). That partner relays commands to the other seven peers. The ring has 64 frames of 320 KiB each.
- **Prefill bursts.** Long prompts fragment across up to eight `CompactPrefillBurstHeader` frames with four payload bytes per token.
- **Coalesced truncation.** A 24-byte `CoalescedTruncateItem` carries the accepted path, KV extent and KDA replay flags. These records can travel with the next forward or draft command.

---

## 3. GB10 (`sm_121a`) Silicon, UMA Memory & CPU Affinity Architecture

### 3.1 CPU affinity

The default `Gb10CpuAffinity` layout assigns the switch and direct proxy threads to Cortex-X925 CPUs 5 and 15. It reserves CPU 6 for the lockstep driver and CPU 4 for thermal work. Verify active thread placement separately when profiling host overhead.

### 3.2 UMA planning estimates

These figures describe an example configuration with 64 slots, a 16-node tree limit and 64 snapshot slots. Buffer sizes exclude allocator alignment. Actual memory use also depends on replicated tensors, mapped KV pages, activation workspace and collective payload limits. Check `MemAvailable` on each rank and maintain at least `8 GiB` throughout each workload.

| Memory pool | Per-node estimate | Backing API | Basis |
| :--- | ---: | :--- | :--- |
| Target and draft weights | `90.87 + 0.29 GiB` | Device allocations | The [simulator](../sim/s16sim/uma_budget.py) assumes evenly sharded checkpoints. Replicated tensors can change the actual footprint. |
| Direct-MR ring and scratch | `0.80 GiB` | `cuMemCreate(HOST_NUMA)` and device allocations | Planning allowance with a 2 MiB collective payload. The coherent region is registered across four protection domains. |
| Eight-way `OwnerCache` | `5.08 GiB` at 1,049,600 tokens | Device VMM or fallback allocation | Three owned MLA layers and all 24 DSA key arrays per rank, with a planning allowance for metadata. |
| Draft state | `0.322 GiB` | Device allocation | BF16 sliding-window K/V rings per slot and snapshot, plus pending rank-local fusion inputs. |
| **69-Layer KDA + Delta Log** | `2.585 GiB` (`C=64, W=16`) | `cudaMalloc` | Calculated from `26.785 MiB/slot` committed state and `955,512 B` per reserved verification row. |
| **Radix KDA snapshots** | `1.674 GiB` (64 snapshots) | `cudaMalloc` | Each `26.785 MiB` snapshot stores FP32 recurrent and BF16 convolution state at a 64-token `HybridRadixPrefixCache` boundary. |

### 3.3 Collective synchronization

The [GPU runner](../src/cuda_runtime/s16_gpu_model_runner.cu) submits the active row count to the fabric. The synchronous collective wrappers wait for the producing CUDA stream before handing off buffers. Additional gathers, routing reductions and cache exchanges depend on the operator and checkpoint layout. Count calls and transferred bytes at the fabric boundary for each mode.

The following diagram describes the device-signaled proxy design. Its sequence counters are separate from host-side synchronization in the synchronous wrappers.

> [!CAUTION]
> Let the CPU proxy issue ConnectX-7 MMIO doorbells. GPU kernels must never write UAR doorbells directly on this platform.

```mermaid
sequenceDiagram
    participant GPU_TX as "Local GPU Stream (Captured CUDA Graph)"
    participant Proxy as "Pinned Cortex-X925 Proxy (ibv_td + ibv_qp_ex)"
    participant NIC as "Remote ConnectX-7 -> Remote HOST_NUMA"
    participant GPU_RX as "Remote GPU Consumer Kernel"

    GPU_TX->>GPU_TX: "Write payload into HOST_NUMA tx_slot[seq % 3]"
    GPU_TX->>Proxy: "__threadfence_system() + st.release.sys.global.u64(gpu_ready_seq, seq)"
    Proxy->>NIC: "Single doorbell: WR#1 RDMA_WRITE(payload) + WR#2 RDMA_WRITE(INLINE 8B seq)"
    NIC->>GPU_RX: "PCIe posted-write ordered: payload visible before peer_rx_flag == seq"
    GPU_RX->>GPU_RX: "Leader warp polls ld.acquire.sys.global.u64 (5.0s globaltimer fault latch)"
    GPU_RX->>GPU_RX: "Helper warps prefetch next-layer weights"
    GPU_RX->>GPU_RX: "Unpack via __ldcv (L1 bypass) + canonical 0-ULP FP32 tree sum + PDL launch"
```

### 3.4 `sm_121a` Kernel Design Rules (`48` SMs, `<= 101,376 B` SMEM)
1. **Instruction set.** Compile for `compute_121a` and `sm_121a`. The kernels use warp-level `m16n8k32` block-scaled MXFP8 × MXFP4 and `m16n8k16` BF16 operations. The audit rejects `tcgen05` and `TMEM` instructions.
2. **Resources.** Keep shared memory at or below `101,376 B` per block and inspect compiler output for register spills.
3. **Vocabulary projection.** Rank `r` owns rows `[10240*r, 10240*(r+1))` of the 163,840-token vocabulary. The diagnostic path can also evaluate a certified argmax bound. Measure actual projection cost and survivors for the workload.

### 3.5 Batched layer execution

- **KDA** processes each row’s four causal convolution taps using the slot’s committed history and the row’s ancestors. Linear prefill keeps one FP32 state row per warp in registers across all prompt positions. Tree verification reads the packed row and slot metadata. On a fork the warp replays the new parent’s path. The selected root-to-leaf path commits FP32 recurrent operands and BF16 convolution inputs. The `B_T=64` WY implementation serves as a comparison path.
- **Sparse MLA and DSA** use the same row metadata to select visible positions. Short contexts can bypass index selection. Longer contexts score candidate keys and select the top 2,048 with a full-width radix cutoff.
- **Latent MoE** routes 16 experts per row and combines the 3,584-dimensional routed contributions before normalization and up-projection. The shared experts have a separate CUDA stream. The `SP=16, EP=16` prefill branch requires unsplit experts and is ineligible for this `EP=8, MoE-TP=2` layout.
- **Attention residuals** move each completed block into the frozen bank and clear its running prefix. DSpark captures the prefix at target layers 76, 80, 84, 88 and 92 before any reset. See [operator equations](kimi-k31-math.md).

---

## 4. Request Slot Lifecycle & Co-Snapshotted `HybridRadixPrefixCache`

```mermaid
stateDiagram-v2
    [*] --> FREE
    FREE --> QUEUED: "s16_engine_submit / s16_engine_submit_multimodal"
    QUEUED --> RADIX_RESUME: "HybridRadixPrefixCache hit (MLA COW pages + KDA snapshot)"
    QUEUED --> PREFILL: "Cold prompt with chunked prefill"
    RADIX_RESUME --> ACTIVE_DECODE: ">=1 uncached suffix token forward"
    PREFILL --> ACTIVE_DECODE: "All chunks prefilled"
    ACTIVE_DECODE --> ACTIVE_DECODE: "Draft, verify packed rows, commit accepted path"
    ACTIVE_DECODE --> PARKED_RADIX: "Eligible 64-token boundary with matched KV and KDA"
    ACTIVE_DECODE --> CANCELLED: "s16_engine_cancel (retains completed 64-tok checkpoints)"
    PARKED_RADIX --> FREE: "LRU leaf eviction releases BOTH MLA & KDA COW refs"
    CANCELLED --> FREE
```

### Critical Hybrid Prefix-Cache Invariants ([`../include/s16_kv_state.hpp`](../include/s16_kv_state.hpp))
- **Matched state.** A cache hit needs valid MLA pages and the corresponding recurrent and convolution state at the same token boundary. The GPU stores FP32 recurrent state and BF16 convolution history without requantization. When drafting is enabled, restore the corresponding DSpark ring as well. `HybridRadixPrefixCache::match_longest_valid_prefix()` leaves at least one uncached suffix token to compute fresh logits.
- **Tenant isolation.** Cache lookups incorporate `namespace_id` and `cache_salt_hash`. Use a unique `cache_salt` per tenant or disable prefix sharing with `--no-prefix-cache`.

---

## 5. Read-only checkpoint binding

The [part16 loader](../src/pack/part16_safetensors_loader.cpp) reads the target and the separate 62-tensor DSpark checkpoint without modifying the source files. For global expert `e` and rank `r`, ownership requires `e / 112 == r / 2` with integer division. The rank stores half `r % 2`. Each rank selects six valid KDA heads, including from padded `A_log` tensors. See [the runbook](running-spark16.md) for paths, versions and launch arguments.

The optional offline [`.s16p` format](../include/s16_pack.h) uses a 128-byte `S16PackHeader` and 256-byte tensor entries with offsets and digests. The live `part16` profile loads its existing shards directly.
