# System & `sm_121a` Runtime Architecture (`spark16-fast`)

This document specifies the end-to-end software, memory, kernel, and control-plane architecture of `spark16-fast` across 16 NVIDIA DGX Spark GB10 nodes (`spark-00 .. spark-15`). Live 16-Spark cluster benchmarks for `spark16-fast` are currently **`not measured (cluster powered off for cooling)`**; see [`roofline-and-targets.md`](roofline-and-targets.md) and [`proven-ops-lessons.md`](proven-ops-lessons.md) for measured silicon ceilings and historical guardrails.

---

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
- **Rank 0 (`spark-07`):** Sole HTTP/SSE ingress (`127.0.0.1:8199` default; external bind requires explicit `--allow-remote-bind`), request scheduler, Philox4x32 seed distributor, and `ThermalPaceState` coordinator.
- **Worker Ranks `1..15`:** Launch with `--worker`, open **zero HTTP ports**, and execute deterministic lockstep transitions driven exclusively over the **100% wired 200GbE ConnectX-7 fabric** (zero management-LAN or Wi-Fi traffic).
- **Zero-Traffic State Agreement:** Because all 16 ranks execute identical state transitions from each 24-byte `StepCmdHeader` (`"S16M"`), every rank independently computes identical:
  1. Active request slot tables (`0 .. max_slots - 1`, up to `S16_MAX_SLOTS = 256`).
  2. Physical 64-token KV page IDs via `LowestFreeBitmap::allocate_lowest()` ([`../include/s16_kv_state.hpp`](../include/s16_kv_state.hpp)) without broadcasting page lists over RoCEv2.
  3. Canonical 24-bucket CUDA Graph row bucket `M in {1, 2, 3, 4, 5, 6, 7, 8, 10, 12, 14, 16, 20, 24, 28, 32, 40, 48, 56, 64, 80, 96, 128, 192}`.

### 1.2 Compile-Time C ABI Layout Locks
All seven FFI structs in [`../include/s16_fast.h`](../include/s16_fast.h) enforce compile-time `static_assert` / `_Static_assert` byte sizes and 8-byte alignments across C11 and C++20:

| Struct Name | Exact Size | Alignment | Responsibility |
| :--- | ---: | ---: | :--- |
| `s16_init_cfg_t` | `128 B` | `8 B` | Rank/world geometry, `ep_size`, `.s16p` paths, UMA floor (`>= 6 GiB`), `2200 MHz` cap, `81.5 °C` VRM hold |
| `s16_engine_info_t` | `128 B` | `8 B` | `S16_CAP_*` bitmask, `startup_digest`, `pack_digest`, `cache_namespace_id`, `model_id[48]` |
| `s16_submit_opts_t` | `80 B` | `8 B` | `request_id`, `cache_salt_hash`, `seed`, `temperature`, `thinking_effort`, `verify_mode`, stop IDs |
| `s16_step_token_t` | `40 B` | `8 B` | Emitted token ID, `S16_TOK_FLAG_IS_SPECIAL` provenance, `IN_THINK`, `draft_tree_size`, `accepted_in_step` |
| `s16_metrics_t` | `128 B` | `8 B` | Step/token/cache counters, RDMA TX/RX bytes, UMA free/used bytes, `max_vrm_acpitz_c`, `rdma_fault_code` |
| `s16_image_ref_t` | `64 B` | `8 B` | Content SHA-256, spatial `(W, H)`, temporal frames `1..4`, `<\|media_pad\|>` offset/count for `MoonViT3d` |
| `s16_parity_probe_t` | `64 B` | `8 B` | Layer/token/state inspection hook (`L2` norm, `max_abs_val`, `attn_res_nvb`, `state_fnv1a64`) |

---

## 2. Fail-Closed 4-Phase Startup & Wired Control Protocol

Defined in [`../include/s16_ctrl_wire.hpp`](../include/s16_ctrl_wire.hpp), cluster initialization aborts before serving a single token if any rank disagrees on hardware, topology, or weight digests:

1. **Phase 1 — Skew-Tolerant Wired TCP Bootstrap (`29500 + rank`):** Lower ranks dial higher ranks across the wired `198.18.*` switch/direct interfaces with a 180-second retry window so SSH launch skew never causes spurious failures.
2. **Phase 2 — 4-HCA Lockless Thread-Domain QP Bringup:** Every node opens all 4 ConnectX-7 RoCEv2 HCAs (`sw_r0, sw_r1, dr_r0, dr_r1`), verifies `IBV_PORT_ACTIVE` @ `200000Mb/s` and `gid_attrs/types/3 == "RoCE v2"`, and transitions RC QPs to `RTS` (`IBV_MTU_1024`, `hop_limit = 1`, `traffic_class = 0`, `timeout = 10`).
3. **Phase 3 — 32-Byte `DirectSlabMrInfo` Exchange:** Ranks exchange virtual base addresses, `rkey_sw[2]`, `rkey_dr[2]`, and `DirectSlabLayout::checksum_fnv1a32()` for the 3-slot coherent `HOST_NUMA` Direct-MR slab.
4. **Phase 4 — 64-Byte `StartupAgreement` Verification & `agree_cluster_min_avail_ram()`:** Every rank compares `protocol_rev`, `abi_version`, `world_size`, `ep_size`, `active_ibv_mtu`, `flags` (including lossless BF16 vs opt-in `kStartupFlagMxfp8Dense`), `pack_digest`, `model_cfg_digest`, `runtime_env_digest`, and `topo_digest` (`0x2921d416edba08a4` for canonical Spark16), then takes the cluster-wide `min(MemAvailable)` vote to verify the `>= 4.5–8.0 GiB` UMA safety floor.

### 2-Hop Wired RDMA Control Ring & `CoalescedTruncate`
- **2-Hop Tree (`~2–4 µs`):** Rank 0 (`spark-07`, Island A `pos=7`) writes inline `"S16M"` commands (`<= 256 B` via ConnectX-7 BlueFlame MMIO) to its 7 Island-A switch peers and its 1:1 cross-island direct partner Rank 3 (`spark-11`, Island B `pos=7`), which relays to the 7 Island-B switch peers (`RdmaCtrlRingConfig`: `64 × 320 KiB = 20 MiB` ring, 48-credit window reset free on every data-plane collective via `note_collective_sync()`).
- **Multi-Frame Prefill Bursts (`"S16B"`):** Long prompts fragment across up to `8` `CompactPrefillBurstHeader` frames (`4 B/tok`), avoiding kernel TCP socket stalls even on 128K+ prompt submissions.
- **Coalesced Truncate (`CoalescedTruncateItem`, `24 B`):** Step `t`'s KV page truncation, winning speculative leaf `accepted_path_mask`, and Delta-Log KDA replay flags piggyback onto step `t+1`'s forward/draft header (`kStepFlagCoalescedTrunc`), eliminating a separate control wakeup per decode step.

---

## 3. GB10 (`sm_121a`) Silicon, UMA Memory & CPU Affinity Architecture

### 3.1 Interleaved 20-Core Grace ARMv9.2-A Thread Pinning (`Gb10CpuAffinity`)
GB10 organizes 20 ARMv9.2-A cores into two interleaved 10-core clusters (`Cortex-A725` @ `2.8 GHz` on logical CPUs `0..4, 10..14`; `Cortex-X925` @ `3.9 GHz` on logical CPUs `5..9, 15..19`):
- **CPU `5` (`Cortex-X925`):** Switch-port (`sw_r0, sw_r1`) lockless `ibv_td` RDMA proxy thread.
- **CPU `15` (`Cortex-X925`):** Cross-island direct-port (`dr_r0, dr_r1`) lockless `ibv_td` RDMA proxy thread.
- **CPU `6` (`Cortex-X925`):** Rank-0 lockstep engine driver / control worker.
- **CPUs `7..8` (`Cortex-X925`):** `O_DIRECT` / `io_uring` `.s16p` weight loader workers (`16` parallel SHA-256 verifier threads during cold boot).
- **CPU `4` (`Cortex-A725`):** Thermal telemetry & adaptive idle-nap monitor (`50 ms` hot spin $\to$ `50 µs` light nap $\to$ `1,000 µs` deep nap after `2.0 s` idle).

### 3.2 GB10 UMA Allocator Matrix (Avoiding the `3.5×` Tegra SMMU Uncached L2 Trap)

| Memory Pool | Per-Node Footprint | Mandatory Backing API | Measured GPU BW & Architectural Rationale |
| :--- | ---: | :--- | :--- |
| **Target Model Weights** | `90.88 GiB` | `cudaMalloc` / `cuMemCreate(DEVICE)` | **`1,524.4 GB/s` L2-hot / `248.0 GB/s` cold DRAM**. Streamed via `O_DIRECT` `64 MiB` double-buffers so Linux Page Cache is never polluted (`mmap`/`cudaHostRegister` throttles L2 to `295–438.6 GB/s`!). |
| **16-Way Sharded `DSpark`** | `0.28 GiB` | `cudaMalloc` | Full 24 MiB L2 retention (`L2::evict_last` on `confidence_head` & `fc` tiles). |
| **3-Slot Direct-MR RDMA Ring** | `<= 0.13 GiB` (`0.80 GiB` w/ scratch) | `cuMemCreate(HOST_NUMA)` + `cuMemSetAccess(HOST+DEV)` | Single coherent VA (`host_ptr == dev_ptr`) registered across all 4 `ibv_pd` domains (`LOCAL_WRITE \| REMOTE_WRITE`); read on GPU via L1-bypassing `__ldcv`. |
| **8-Way `OwnerCache` KV Pool** | `5.08 GiB` (`1,049,600` tok) | Elastic 2 MiB `cuMemCreate(DEVICE)` VMM | Constant virtual base (`cuMemAddressReserve`) prevents 24-bucket CUDA Graph invalidation as physical 2 MiB slabs map/unmap. |
| **69-Layer KDA + Delta Log** | `1.88 – 7.52 GiB` (`C=64..256`) | `cudaMalloc` | `26.785 MiB/slot` committed (`FP32 ssm_state` + `BF16 conv_state`) + `~3.25 MiB/slot` rank-1 verify delta log. |
| **BF16 Radix KDA Snapshots** | `4.00 – 8.00 GiB` (`295..590` snaps) | `cudaMalloc` | `13.85 MiB/snapshot/node` co-snapshotted at 64-token `HybridRadixPrefixCache` boundaries. |

### 3.3 CUDA-Graph-Capturable `HOST_NUMA` GPU–CPU-Proxy–NIC Synchronization

> [!CAUTION]
> **Silicon Hard-Reset Hazard:** GPU kernels on GB10 must **never** write ConnectX-7 MMIO UAR doorbells directly inside captured CUDA Graphs. Direct GPU UAR writes trigger Tegra PCIe/SMMU credit deadlocks and hard node power resets.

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
    GPU_RX->>GPU_RX: "Helper warps issue prefetch.global.L2 on next layer weights (1,375 GB/s)"
    GPU_RX->>GPU_RX: "Unpack via __ldcv (L1 bypass) + canonical 0-ULP FP32 tree sum + PDL launch"
```

### 3.4 `sm_121a` Kernel Design Rules (`48` SMs, `<= 101,376 B` SMEM)
1. **Strict `sm_121a` ISA Targeting:** Compiled with `-gencode arch=compute_121a,code=sm_121a -Xptxas=-v,--warn-on-spills`. Uses warp-level `mma.sync.aligned.kind::mxf8f6f4.block_scale.scale_vec::1X.m16n8k32.row.col.f32.e4m3.e2m1.f32.ue8m0` and `m16n8k16.row.col.f32.bf16.bf16.f32`. Zero datacenter `sm_100a` `tcgen05` or `TMEM` instructions exist.
2. **Hard `99.0 KiB` (`101,376 B`) Shared-Memory Limit:** Every kernel shared-memory allocation enforces `static_assert(sizeof(SmemStorage) <= 101376)`. Persistent grids quantize to multiples of `48` SMs (`48, 96, 144, 192` CTAs).
3. **L2 Residency Partitioning & 2-Stage Certified LM Head:** Streamed MXFP4 routed experts (`17.55 MB` each) load with `L2::evict_first`, while router gates, norms, shared experts, and `DSpark` heads use `L2::evict_last`. Vocabulary projection (`V = 163,840`, `10,240` rows/rank) uses a 2-stage 4-bit Cauchy-Schwarz upper-bound filter pruning `>99%` of rows with **0-ULP exact** argmax/Gumbel fidelity.

---

## 4. Request Slot Lifecycle & Co-Snapshotted `HybridRadixPrefixCache`

```mermaid
stateDiagram-v2
    [*] --> FREE
    FREE --> QUEUED: "s16_engine_submit / s16_engine_submit_multimodal"
    QUEUED --> RADIX_RESUME: "HybridRadixPrefixCache hit (MLA COW pages + KDA snapshot)"
    QUEUED --> PREFILL_SP16: "Cold prompt (SP=16 + EP=16 chunked + ThermalPaceState)"
    RADIX_RESUME --> ACTIVE_DECODE: ">=1 uncached suffix token forward"
    PREFILL_SP16 --> ACTIVE_DECODE: "All chunks prefilled"
    ACTIVE_DECODE --> ACTIVE_DECODE: "Tree-DSpark draft -> W<=32 verify -> Delta-Log KDA replay"
    ACTIVE_DECODE --> PARKED_RADIX: "EOS / max_tokens (co-snapshots OwnerCache + BF16 KDA)"
    ACTIVE_DECODE --> CANCELLED: "s16_engine_cancel (retains completed 64-tok checkpoints)"
    PARKED_RADIX --> FREE: "LRU leaf eviction releases BOTH MLA & KDA COW refs"
    CANCELLED --> FREE
```

### Critical Hybrid Prefix-Cache Invariants ([`../include/s16_kv_state.hpp`](../include/s16_kv_state.hpp))
- **No Orphan MLA Reuse:** Because Kimi K3.1 Pro interleaves **69 recurrent KDA layers** with **24 Sparse-MLA + DSA layers**, resuming cached MLA KV pages without restoring the exact 69-layer FP32 `ssm_state` + BF16 `conv_state` at that token boundary corrupts all downstream representations. `HybridRadixPrefixCache::match_longest_valid_prefix()` **only** matches 64-token block nodes holding **both** valid COW `OwnerCache` page IDs and a valid `kda_snapshot_id`, and always leaves `>= 1` uncached suffix token so the target pass emits fresh next-token logits.
- **Multi-Tenant Isolation Requirement:** Cache lookups incorporate `(namespace_id, cache_salt_hash)`. Multi-tenant deployments **must** isolate tenants via per-tenant `cache_salt` or `S16_REQ_FLAG_NO_PREFIX_CACHE` (`--no-prefix-cache`).

---

## 5. `.s16p` (`S16PACK1`) Immutable Pre-Sharded Weight Format

Defined in [`../include/s16_pack.h`](../include/s16_pack.h), offline conversion (`pack/pack_kimi_k31.py`, `pack/pack_dspark.py`) pre-shards all `497,340` target tensors and `65` `DSpark` tensors into per-rank files (`rank00.s16p .. rank15.s16p`):
- **`128`-byte `S16PackHeader` (`"S16PACK1"`):** Encodes `(world_size, rank, ep_size, ep_rank, moe_tp_size, moe_tp_rank)`, master checkpoint SHA-256, and cross-rank `layout_digest`.
- **`256`-byte `S16TensorEntry` Directory:** Stores per-tensor local/global shapes, `s16_dtype_t` (including `S16_DTYPE_UE8M0_SFATOM` `SfAtom32x4` pre-swizzled scales and `S16_DTYPE_SCALE_HYBRID` lossless 1b/2b scale streams), 256-byte TMA-aligned file offsets, and 32-byte per-tensor SHA-256 digests.
- **64 KiB `O_DIRECT` Data Slab:** Loaded at `~13.0 GB/s/node` (`~208 GB/s` cluster aggregate) through double-buffered `64 MiB` `O_DIRECT` windows directly into `cudaMalloc` with 16-core parallel SHA-256 verification (`~7–9 s` cold boot per rank, zero Linux Page Cache bloat, and zero temporary staging on `spark-00:/`).
