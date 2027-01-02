# System & `sm_121a` Runtime Architecture (`spark16-fast`)

The [Direct backend](direct-blackwell.md) is the default on GB10. A separate CUDA build runs the same model and transport for comparison.

The [Phase 3c Direct MXFP8 run](direct-qualification.md#phase-3c-qualification-on-2026-12-30) passed 6/6 decode width comparisons, 4/4 retrieval checks and 15/15 agent checks. Default `max` quality remained **3/4** after restoring the wide MoE threshold to 33. A [separate width-1 run](direct-qualification.md#width-1-diagnostic-at-max-effort) passed **4/4** at the same effort. Both Chinese QA requests used 128 prefill rows. The default run produced 15 Chinese characters and width 1 produced 665. The service retains its width cap of 24.

The live `part16` profile uses 16-way tensor parallelism for attention, eight expert groups and two ranks per expert. Each rank holds 112 half-experts with an intermediate width of 1,536. `C` denotes active slots, `W` counts tree nodes including the anchor, and `M` counts active rows in a forward pass. A packed prefill batch contains a contiguous span per slot. A verification batch can contain trees of different widths across slots.

---

## Bounded-pool serving options

Default eight-way ownership distributes the MLA pages. The optional `--replicate-mla` mode stores all 24 layers per rank, computes the same sparse attention on six local heads and bypasses query gathering and context scattering. For a 131,072-token pool, the extra 21 layers cost 1.68 GiB per rank. Both modes use the same page mapping, causal tree mask, copy-on-write and accepted-path commit.

When a latent down-projection shard ends on a 32-element boundary, the producer rounds to BF16 and encodes the same MXFP8 blocks before exchanging them. Each 224-element shard sends 224 E4M3 values and seven UE8M0 scale bytes. The receiver restores both planes in row order. Router logits retain FP32 precision. Unaligned shards retain the BF16 gather.

### OwnerCache and prefill attention

Decode and short prefills can use a [local replica](direct-blackwell.md#decode-parity)
when it covers every span. Otherwise the default K3.1 path gathers absorbed
BF16 queries and scatters BF16 contexts within each island. The owner kernel
reads and writes these types directly. The softmax and split merge use FP32.

At 256 or more prefill rows, automatic MLA uses one broadcast per layer
when the visible bound fits the dictionary and mapping scratch is available.
Each rank computes its six local heads. For distributed prefill scoring,
[automatic DSA](wave10-pass-a.md#launch-controls) requests eight ways
through a score stride of 49,152 without a replica and 16 ways otherwise.
The owner assigns one compact ID per referenced physical slot
and [broadcasts the entries and remapped rows](k2k8-roce-collectives.md)
within the island. It preserves key order, duplicates and masks in each
row. Every rank uses the same BF16 rounding points as the owner path.

The temporary replica reuses the shared expert output buffer before the
feed-forward stage. Its capacity is the smaller of 65,535 entries and the
number of 656-byte entries that fit in that buffer. If the sum of visible
lengths exceeds capacity, automatic MLA switches to owner gather/scatter.
Explicit `S16_MLA_LONG_MODE=broadcast` allows tiled broadcasts for unsplit
attention, budgeting 2,048 distinct keys per query. A configuration with
too little projection scratch for a physical slot map uses the owner path.

### Sequence-parallel prefill

At 64 or more packed prefill rows, the production GPU path uses 16-way sequence parallelism with EP1/TP16, EP2/TP8, EP8/TP2 and EP16/TP1. The scheduler counts real tokens. The reduction planes round the row count up to the next multiple of 16 and zero any extra rows. Those rows have no slot, page address, recurrence, snapshot or output. Rank `r` owns a contiguous range starting at `r × ceil(M / 16)` within each attention batch. A rank with no real rows still participates in every exchange. [Hybrid prefill](direct-blackwell.md) pipelines two batches through attention and routed down, then combines their rows for a single expert pass.

1. After attention projection each rank reduces its portion of the 7,168-channel output. It updates its residual history, normalizes and runs the replicated BF16 router locally. The MXFP8 gather sends 7,392 bytes for each hidden row and 96 bytes for the top-16 IDs and FP32 weights. Every rank builds its local expert work list from these selections.
2. After expert combination, the ranks reduce-scatter the 3,584-channel latent output. They normalize locally, then gather 3,696 bytes per MXFP8 row for the up-projection.
3. The shared and routed projection sum uses the same 7,168-channel reduce-scatter as attention. The next layer processes its local residual and gathers the normalized rows. The final layer retains the draft tap for each prompt row and normalizes only the logit-producing ends of the completed spans.

Unpacked projections and BF16 mode have a BF16 exchange path. Draft tap payloads retain BF16 precision. The GPU keeps the expert lists and projection workspaces. The CPU drives the [registered transport and canonical reductions](k2k8-roce-collectives.md).

The 16-node launcher requests 4,800 prefill rows by default for both Direct and CUDA. An explicit `--prefill-chunk` takes precedence. The activation allocator reserves MLA query replicas before negotiating the largest safe prefill chunk across ranks. It leaves 512 MiB above the configured free-memory floor for graphs and DSA scratch. Attention, expert intermediates and output scratch reuse a region at disjoint times. Residual history and inputs shared with another stream live outside that region.

## 1. Two-Layer Process Architecture & Layout-Locked C ABI (`v1`)

Every node in the 16-node cluster runs the same self-contained C++20 binary `build/s16-serve`, which dynamically loads the engine shared library (`libs16_fast.so` on GB10 Linux ARM64 or `libs16_cpu.{dylib,so}` on macOS/Linux host CPUs) via `dlopen(..., RTLD_NOW | RTLD_NODELETE)` across the layout-locked C11 ABI defined in [`../include/s16_fast.h`](../include/s16_fast.h) (`S16_ABI_VERSION = 1`).

```mermaid
flowchart LR
    subgraph Rank0["Rank 0 Coordinator (spark-07, Island A Slot 7)"]
        HTTP["HTTP/1.1 & SSE Pool (0.0.0.0:8199 via launcher)"]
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
- **Rank 0 (`spark-07`)** schedules requests, distributes Philox4x32 seeds and coordinates pacing. The cluster launcher serves authenticated HTTP and SSE on `0.0.0.0:8199` by default. It passes `--allow-remote-bind` to the binary, which otherwise defaults to loopback.
- **Workers on ranks `1..15`** launch with `--worker` and expose no HTTP ports. The wired fabric carries collective payloads. Measure management traffic separately from the four HCA counters on each node.
- **Rank agreement** depends on each rank applying the same step header and payload. Ranks independently assign slots and 64-token KV pages using `LowestFreeBitmap` in [the KV state manager](../include/s16_kv_state.hpp). The ABI supports up to 256 slots. The measured Direct configuration reserves 32 slots.
- **Captured commands** support exact row counts up to 256 for decode and multi-slot verification with OwnerCache. Shape keys include span count, attention stride and replica use. Device buffers receive current positions and parents before replay. Contiguous prefills, vision and layer probes use eager execution. Smaller segment captures also require slot zero, a short context and an eligible bucket.

### 1.2 Compile-Time C ABI Layout Locks
The public [C header](../include/s16_fast.h) checks the size and alignment of each ABI structure at compile time in C11 and C++20.

| Struct Name | Exact Size | Alignment | Responsibility |
| :--- | ---: | ---: | :--- |
| `s16_init_cfg_t` | `128 B` | `8 B` | Rank/world geometry, `ep_size`, checkpoint paths, UMA floor (`> 10 GiB`), `2200 MHz` cap, `81.5 °C` VRM hold |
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
4. **Agreement.** The 64-byte `StartupAgreement` records include the ABI and protocol revisions, parallelism, feature flags, MTU and digests. The minimum available memory across ranks governs admission with a `10 GiB` floor.

### Two-stage expert shuffle

Protocol revision 11 checks the source pack coordinates, both shuffle
stages, target head precision, probe mode, DSpark layout and Markov W1
replication. The startup digest includes the effective UMA allocation floor
and the canonical [distributed settings](wave10-pass-a.md#launch-controls).
For eligible K3.1 EP8/TP2 inputs the default GPU layout is EP2/TP8 with
sharded Q-A and a BF16 target head, including under `--dense-mxfp8`.
Set `S16_MOE_EP1_TP16=1` for the experimental second stage or
`S16_MOE_EP2_TP8=0` to retain the input layout. An
explicit EP16 request takes precedence.

1. Each rank [validates the source layout](../include/s16_ep2_shuffle.hpp)
   and joins a group of four by island and source TP index. Three XOR
   rounds on the switch exchange 384-channel quarters in EP order. Island
   A holds IDs 0–111 and 560–895. Island B holds IDs 112–559.
2. In the optional second stage, the two DAC partners split their local 448 experts in
   half along the intermediate axis. A retains the low 192 channels and B
   retains the high 192. Each sends the other half using the fabric's
   direct route, including relay routing for a bypassed cable. The receiver
   places the peer's ranges in global ID order. All ranks hold IDs 0–895.

Both stages reuse one 588 MiB coherent plane before allocating KV and
activation storage. W13 scale rows are reindexed across the 192-row split.
W2 uses six scale bytes per row, so all four weight and scale planes keep
their original sizes. The checkpoint stays read-only.

Check the effective EP and TP sizes in `/health`. TP partitioning changes
partial-output rounding. Compare greedy and stochastic W=1 and W=N hashes
within each layout and precision.

### Optional EP16 conversion

With an EP8/TP2 SafeTensors directory, `--ep-size 16` requests an in-memory conversion
after agreement and before allocation of inference state. The agreement
includes the request and the source layout. Each pair of adjacent ranks
exchanges half of each packed expert plane on its switch. The even rank
keeps the first 56 experts and the odd rank keeps the last 56. Both now
have two intermediate-width slices per expert.

[The permutation](../include/s16_ep16_repack.hpp) interleaves the W13 and
W2 slices and their scale tiles using one reusable 588 MiB coherent
buffer and 113 KiB of scratch. All ranks check each copy and permutation.
The server reports EP16/TP1 only after successful conversion. The original
packs stay read-only. For `.s16p` files, select the layout already in the header.

### Two-hop wired RDMA control ring
- **Two-hop tree.** Rank 0 (`spark-07`) sends commands to seven switch peers and its direct partner, rank 3 (`spark-11`). That partner relays commands to the other seven peers. The ring has 64 frames of 320 KiB each.
- **Admission.** The scheduler reserves pages for the prompt and the longest possible verification before the final bonus token. Every tree fits the remaining generation budget. Finishing or successfully resetting a cancelled slot releases the reservation. Radix-only pages can be evicted. Before prefill, insufficient KV pages return `S16_ERR_KV_FULL`. Exhausting the slot count returns `S16_ERR_SLOT_FULL`.
- **Vision.** A control command fits at most 16 × 327,560 = 5,240,960 payload bytes. Rank 0 counts image descriptors, prepared pixels and pending truncations before reserving a slot or committing any paths. All ranks vote on encoding before prefill starts. A failed broadcast after local commit latches a fatal fault.
- **Prefill and Radix bursts.** Packed prefill sends each slot's new tokens. A Radix resume sends the full prompt so every worker can verify and restore the same prefix. Protocol revision 7 counts committed tokens in a PARK command, including the final partial page. Up to 16 frames fit a million 32-bit token IDs and pending truncations within the 48-credit window.
- **Coalesced truncation.** A 24-byte `CoalescedTruncateItem` carries the accepted path, KV extent and KDA replay flags. These records can travel with the next forward or draft command.

---

## 3. GB10 (`sm_121a`) Silicon, UMA Memory & CPU Affinity Architecture

### 3.1 CPU affinity

On a 20-core GB10 the engine runs on CPU 9. The switch and direct proxies default to CPUs 8 and 15 respectively. The six default reduction helpers use Cortex-X925 CPUs 19, 18, 17, 16, 5 and 7. A seventh helper shares CPU 15 with the direct proxy and an eighth shares CPU 6 with the control worker. Verify active thread placement separately when profiling host overhead.

### 3.2 UMA planning estimates

These figures describe an example configuration with 64 slots, a 16-node tree limit and 64 snapshot slots. Buffer sizes exclude allocator alignment. Actual memory use also depends on replicated tensors, mapped KV pages, activation workspace and collective payload limits. Check `MemAvailable` on each rank and maintain more than `10 GiB` throughout each workload.

| Memory pool | Per-node estimate | Backing API | Basis |
| :--- | ---: | :--- | :--- |
| Target and draft weights | `90.87 + 0.29 GiB` | Device allocations | The [simulator](../sim/s16sim/uma_budget.py) assumes evenly sharded checkpoints. Replicated tensors can change the actual footprint. |
| Direct-MR ring and scratch | `0.80 GiB` | `cuMemCreate(HOST_NUMA)` and device allocations | Planning allowance with a 2 MiB collective payload. The coherent region is registered across four protection domains. |
| Eight-way `OwnerCache` | `5.08 GiB` at 1,049,600 tokens | Device VMM or fallback allocation | Three owned MLA layers and all 24 DSA key arrays per rank, with a planning allowance for metadata. |
| Draft state | `0.324 GiB` | Device allocation | 64 active and 64 snapshot rings of 2,648,320 bytes each, plus pending rank-local fusion inputs. |
| **69-Layer KDA + Delta Log** | `2.585 GiB` (`C=64, W=16`) | `cudaMalloc` | Full-width estimate at `26.785 MiB/slot` and `955,512 B` per verification row. The production runner caps the shared log at 256 rows. |
| **Radix KDA snapshots** | `1.674 GiB` (64 snapshots) | Device allocation | Each `26.785 MiB` snapshot stores FP32 recurrent and BF16 convolution state at an exact token boundary. |

With all 1,049,600 KV tokens mapped and 64 lossless snapshots, rank 0 had
`10.34 GiB` of `MemAvailable`. That leaves `0.34 GiB` above the UMA floor
and `0.215 GiB` above the `10.125 GiB` check in `prewarm_whole_pass_graphs`.

### 3.3 Collective synchronization

The [GPU runner](../src/cuda_runtime/s16_gpu_model_runner.cu) signals each
collective after producing its input. The CPU drives the ConnectX-7 work queues.
It waits for the required remote flags and completes the canonical FP32
reduction before acknowledging the result. The command processor can run
independent shared-expert work during either MoE exchange. GPU kernels never
write the NIC doorbells.

```mermaid
sequenceDiagram
    participant GPU as "Direct compute queue"
    participant CPU as "Rank transport thread"
    participant Peer as "Peer ranks over RoCE"
    GPU->>CPU: QMD RELEASE0 publishes ready sequence
    par Independent work
        GPU->>GPU: Shared projection when available
    and Collective
        CPU->>Peer: RDMA write payload and flag
        Peer->>CPU: Peer contributions and flags
        CPU->>CPU: Reduce or assemble shards
    end
    CPU->>GPU: Advance GPPut one entry and ring the GPU doorbell
    opt Independent work was launched
        GPU->>GPU: Wait for the shared projection to complete
    end
    GPU->>GPU: Launch the next segment
```

For a three-hop BF16 reduction, ranks can use disjoint registered input and
output regions within the coherent slab. Each rank sends its own reduced shard
to the corresponding offset in every receiver's output. Slot flags and credits
still order reuse. All peers agree on layout before the first forward pass.
The CUDA reference retains its device-side synchronization kernels.

### 3.4 `sm_121a` Kernel Design Rules (`48` SMs, `<= 101,376 B` SMEM)
1. **Instruction set.** Compile for `compute_121a` and `sm_121a`. The kernels use warp-level `m16n8k32` block-scaled MXFP8 × MXFP4 and `m16n8k16` BF16 operations. The audit rejects `tcgen05` and `TMEM` instructions.
2. **Resources.** Keep shared memory at or below `101,376 B` per block and inspect compiler output for register spills.
3. **Vocabulary projection.** Rank `r` owns rows `[10240*r, 10240*(r+1))` of the 163,840-token vocabulary. The diagnostic path can also evaluate a certified argmax bound. Measure actual projection cost and survivors for the workload.

### 3.5 Batched layer execution

- **Dense projections** use native Tensor Cores in both backends. In MXFP8 mode, attention residual normalization writes the BF16 router input and its block-32 E4M3 copy together. Other projections can pack a BF16 activation once before dispatch. Each row has one UE8M0 scale per 32 channels, with scale rows padded to four bytes. Two-stage shared-memory tiles use up to 128 × 128 × 64 for MXFP8 and 64 × 128 × 64 for BF16. Thin MXFP8 projections split K across warps for batches of up to 32 rows. The split depends only on the matrix widths.
- **Output placement** uses up to six contiguous column ranges. Each range selects its own destination and BF16 or FP32 precision. On Direct, the shared MoE projection can run while the CPU exchanges shards. The next segment waits for this projection before the routed up-projection adds its FP32 result and rounds once to BF16. CUDA waits on the separate shared stream before adding the two FP32 results.
- **KDA** uses a register scan for short or packed prefill. One grid dimension selects the slot span, including its checkpoint rows. A long single-slot slice with a whole number of 64-token pages can prepare WY factors for the full sequence in parallel. The scan carries FP32 state across four 16-row factors per page. Unaligned checkpoint boundaries use the register scan. Tree verification replays the parent path on a fork and commits only the accepted path.
- **Sparse MLA and DSA** use the same row metadata to select visible positions. Short contexts can bypass index selection. Longer contexts score candidate keys and select the top 2,048 with a full-width radix cutoff.
- **Latent MoE** routes each row to 16 experts. A warp ballot on the top-k IDs selects local contributions during the ordered combine. For aligned weights in batches of at least 64 rows the [GPU queues](../kernels/s16_latent_moe_mxfp4_sm121.cu) assign each expert with at least 33 rows to the wide tile and the remaining experts to the narrow tile. The 3,584-dimensional reduction completes before normalization and up-projection.
- **Attention residuals** move each completed block into the frozen bank and clear its running prefix. DSpark captures the prefix at target layers 75, 79, 83, 87 and 91 before any reset. See [operator equations](kimi-k31-math.md).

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
    ACTIVE_DECODE --> PARKED_RADIX: "Save the committed prefix on a cacheable turn"
    ACTIVE_DECODE --> CANCELLED: "s16_engine_cancel retains completed checkpoints"
    PARKED_RADIX --> FREE: "Release slot, retain cache references until eviction"
    CANCELLED --> FREE
```

When idle with spare slots, the HTTP driver allows 2 ms from the first
ready short text request for another socket to arrive. This covers the gap
between successive client connections. In a burst, the driver
waits for pending parsers and 2.5 ms of quiet after the latest accept or
first byte on a reused connection. It stops waiting as soon as the batch
fills or 22 ms have elapsed since the first submission. During decode the
driver waits only for active parsers, for up to 1.5 ms. A single-slot
engine skips both waits. The `s16_prefill_waits_total` metric counts batches
that entered a timed wait, including solo requests that waited for peers.

The scheduler packs up to 32 eligible tails within the configured chunk and
thermal limits, with separate positions, KDA spans, sampling parameters and
output rows. Each live stream needs its own HTTP worker. The cluster launcher
starts eight more workers than slots. Generation handlers leave at least four
workers available for other endpoints, including probes and cancellation.

Each prefill slice can store up to three checkpoints. The scheduler gives
the next absolute 8,192-token boundary priority over the common XTML
header, editable suffixes and paragraph breaks. It reserves all IDs for
the slice before the forward pass, so it limits suffix reservations to
the space left by earlier grid checkpoints. A completed turn also parks
the exact committed length, which excludes the unevaluated anchor.
Pending draft projections are flushed before saving its DSpark ring.

Each GPU reserves one snapshot per KV page, with a minimum of 16 and a
maximum of 64. When allocating a snapshot, the cache protects the full KV
page shared with the extending slot. It evicts unpinned leaves first, then
the least recently used unpinned internal snapshot. Once the slot extends
past the shared tip, the old tip's snapshot can also be recycled without
dropping its KV page. KV page allocation still evicts leaves in LRU order.

At equal recency, dyadic thinning removes checkpoints off the 8,192-token
grid first, then odd multiples of 8,192, then odd multiples of 16,384 and
so on. All ranks use the node index to break remaining ties and recycle
the same snapshot IDs. A single growing prefix retains the exact turn tip
and every 8K checkpoint through 512K tokens. Beyond 512K it retains the tip
and every 16K checkpoint across the full prefix up to 1,048,576 tokens.
At 512K and 1M the tip itself is the 64th grid checkpoint. Branches and
in-flight reservations share the same pool, so further thinning favors
the 32K and 64K grids across the prefix.

### Critical Hybrid Prefix-Cache Invariants ([`../include/s16_kv_state.hpp`](../include/s16_kv_state.hpp))
- **Partial pages.** A partial terminal and a full page may share the same physical storage. Each terminal compares only its own token IDs. On a hit, the slot shares complete pages and copies the tail's MLA and DSA entries to a private page before writing the suffix. If eviction has already given the slot exclusive ownership, it can reuse the page.
- **Matched state.** A cache hit needs valid MLA pages and the corresponding recurrent and convolution state at the same token boundary. The GPU stores FP32 recurrent state and BF16 convolution history without requantization. When drafting is enabled, restore the corresponding DSpark ring as well. `HybridRadixPrefixCache::match_longest_valid_prefix()` leaves at least one uncached suffix token to compute fresh logits.
- **Tenant isolation.** Cache lookups incorporate `namespace_id` and `cache_salt_hash`. Use a unique `cache_salt` per tenant or disable prefix sharing with `--no-prefix-cache`.

---

## 5. Read-only checkpoint binding

The [part16 loader](../src/pack/part16_safetensors_loader.cpp) reads the target and the separate 62-tensor DSpark checkpoint without modifying the source files. For global expert `e` and rank `r`, ownership requires `e / 112 == r / 2` with integer division. The rank stores half `r % 2`. Each rank selects six valid KDA heads, including from padded `A_log` tensors. See [the runbook](running-spark16.md) for paths, versions and launch arguments.

The optional offline [`.s16p` format](../include/s16_pack.h) uses a 128-byte `S16PackHeader` and 256-byte tensor entries with offsets and digests. The live `part16` profile loads its existing shards directly.
