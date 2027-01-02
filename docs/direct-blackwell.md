# Direct Blackwell backend

The default GPU build targets Linux AArch64, device 0 and GB10 stepping
`0x1b0/0x0b/0xa1`. It checks the OpenRM major version and required classes
before creating the compute channel. Unsupported hardware, an unknown driver
major or an unavailable low VA range causes initialization to fail.

## Build and verification

Use a CUDA 13 toolkit for the offline compiler, a C++20 compiler, Python 3.10+
and the development headers for libibverbs.

```sh
make -j8 BACKEND=direct gpu audit
make -j8 BACKEND=cuda gpu
make BACKEND=direct check-direct
```

`gpu` builds the server and its matching `libs16_fast.so`. Direct outputs go
to `build/` and the reference outputs go to `build/cuda-ref/`. The deployment
target `lib-cuda` remains an alias of `lib-fast` for the selected backend.

`make audit` checks the image digest, image presence in the production library
and smoke test, imported symbols, toolkit library names and transitive shared
library dependencies. It inspects each packed kernel for the sm_121a ACQBULK
wait followed by PREEXIT, allowing only constant-bank loads before the wait.
It runs without submitting work to a GPU.

`make test_direct` builds the smoke test. `make check-direct` runs it on the
local GPU with at least four HCAs. It checks MR registration, 16 GPU-to-CPU
and CPU-to-GPU overwrites of the same 1 MiB data planes, a CPU
weight-upload alias, asynchronous staging, elastic remapping, dependent grids,
512 collective boundaries, empty segments, overlap, ring wrap, abort and
`/proc/self/maps`. After startup, inspect the server and every worker's
`/proc/<pid>/maps` separately. A static audit or a smoke test cannot establish
which libraries were loaded into a serving process.

### Decode parity

Above 2,048 visible tokens, the DSA selector can run on a peer when the
batch has at least eight rows and the row count times the bucketed score
stride exceeds 393,216 during decode. Up to 24 rows at a stride of 16,384
fit in one local score tile, avoiding an index gather per MLA layer.
Prefill still splits at 131,072 scores. Each peer stores
its own copy of the index keys, including keys created before the first
long query. With replicated Q-A, the owner's 1,504-column front projection
includes KV-A and selects two K partitions. Selecting four partitions
from the peer's 928 physical columns would change the FP32 order and
could change a rounded key or gate and thus the top-2,048 cutoff.

All ranks use the owner's K order for the shared index projections.
With replication enabled every peer also projects KV-A and its local
gate using the owner schedule. With replication off a peer keeps its
original separate gate reduction. The long scorer and the radix selector both
walk the same ancestor path. Siblings occupy KV storage but have no
position in the score array. Packed decode also keeps the eight owner
attention splits above 32 rows, with a batch-wide stride between ways.

On 16-rank K3.1 MXFP8 runs the two island owners broadcast packed KV-A,
scales and layer norm into the other ranks' existing weight slabs. Each
rank keeps its three authoritative layers and mirrors the first 512
physical pages of the other 21 layers. The default pool uses
21 × 32,768 × 656 = 451,411,968 bytes, rounded to 432 MiB by Direct. A
640 MiB headroom vote and a second allocation vote must both succeed.
The second vote follows prefill workspace provisioning.

Decode and contiguous prefills below 256 rows check every span's active
pages, including the new writes, and the committed prefix of each page.
Copying or accepting data from outside the mirror invalidates the
affected entries until rewritten. A covered batch runs six BF16 heads
per rank, skipping 24 query gathers and 24 result scatters. Each rank
scores short batches locally. Split replica scoring uses `PairGather`.
The eight-way path reorders the selected indices by island position.
Eligible replica prefills default to 16 ways in logical rank order.
Local prefill follows the owner's prefill reduction order. Larger prefills
and uncovered batches use [OwnerCache](architecture.md#ownercache-and-prefill-attention)
and refresh in-range writes.

With replicated KDA F-A and a packed MXFP8 F-B matrix of rank 128,
the convolution CTA quantizes one F-A row and performs four K32 MMA
steps per output channel. It rounds to BF16 before applying the gate.
Layer probes retain the separate projection.

At startup, the MXFP8 packer permutes each full K64 section of a weight
row in place. Lane `t` in a quad reads words `t, t+4, t+8, t+12` as a single
16-byte vector. A trailing K32 retains its original order. Prefill stages
those same vectors with `cp.async`. The activation and scale layouts stay
unchanged. At decode each octet loads two 128-byte rows and prefetches
the next pair before the current MMA. Four lane exchanges recover the
prepacked fragments, preserving the row offsets of fused slices.

The target LM head defaults to BF16 even with `--dense-mxfp8`. DSpark can
use a separate MXFP8 proposal head. With `S16_LMHEAD_BF16=0` and
`--dense-mxfp8`, the target and draft share a packed 10,240 × 7,168 head
with 75,694,080 weight and scale bytes per rank. This changes target
precision and can change tokens. Probe mode preserves the original weights.

The default Q-A shard uses 96 physical columns and selects
the same two K partitions as the 1,536-column projection. Ranks gather
192 bytes per row while projecting the independent MLA front. RMSNorm
uses the replicated path's eight consecutive BF16 values per thread.

The first applicable row selects the decode layout. Each split processes
four consecutive K32 blocks per iteration. FP32 partials are added in
split order. Packed batches above 32 rows repeat the 32-row tile.

| Projection width and reduction length | Column warps at M ≤ 16 | Column warps at M > 16 | K partitions |
| --- | ---: | ---: | ---: |
| N ≤ 512 and K ≥ 2,048 | 1 | 1 | 8 |
| N ≤ 1,024 and K ≥ 512 | 1 | 2 | 4 |
| K ≥ 1,024 | 2 | 4 | 2 |
| Remaining shapes | 4 | 4 | 1 |

Each warp reuses its register-resident weights across one or two 16-row
fragments. Shared activation buffers are private to each split. Eight-way
splits alternate K64 halves to keep the total, including FP32 partials,
within 40,960 bytes per CTA. Fused activation producers retain the BF16
rounding before computing block scales. The scale stride rounds up to
four bytes with `0x7f` padding.

For up to 16 tokens, a bit per token identifies each expert's rows.
The CSR builder compacts active experts in local ID order and scatters
rows in token order. Each expert fits one M tile. The automatic EP2 path
reads singleton activations directly and prefetches two weight stripes
ahead. At M=1 the persistent grids have at most 120 W13 and 280 W2 CTAs.

Above 16 tokens, the CSR builder orders active experts by descending row
count, breaking ties by local ID. It records the length of
the prefix with at least 33 rows and clears independent W13 and W2 tickets
for the wide prefix and narrow tail. The automatic policy runs only the
narrow queue below 64 batch rows. Both queues write the original
token and top-k slot. The final combine adds contributions in ascending
expert order.

For experimental EP1/TP16, each of the 16 active experts at M=1 has six W13 tiles.
W2 loads three aligned 16-bit scale pairs from each 96-byte weight row's
separate scale plane. Each warp accumulates two N8 panels through six
K32 steps in ascending order. Singleton decode reads activations directly.
Larger tiles alternate shared activation buffers without a split-K sum.

For EP2/TP8, W13 quantizes each 32-column group within one CTA. W2
assigns each output to one warp for all three 128-channel atoms. Each
warp accumulates in ascending K order across all
[tile sizes](kimi-k31-math.md#moe-tile-selection-on-gb10). For batches of
up to 16 rows, two adjacent eight-column panels share one activation
fragment. The narrow queue uses one panel per warp in larger batches.
The wide queue pairs panels 64 columns apart for 128 columns per CTA.
It prefetches both weight vectors and copies the next four activation
blocks into alternate shared memory while computing the current four.
Each 12-byte activation scale row uses three aligned 32-bit loads.

Prepared EP8/TP2 decode batches of up to 16 rows retain paired W13
CTAs. Each writes 16 FP32 SiTU values per row into W2 scratch. The last
arrival quantizes both halves with one block-32 scale. The CSR counters
hold the arrival bits.

Finite BF16 queries have zero BF16 conversion residual. The owner and
local prefill paths keep both terms of the scaled probability and use
50 MMA instructions per 16-key step. The owner uses 45,312 bytes of
shared memory per CTA and local prefill uses 39,424. The owner's register
allocation still limits residency to one CTA per SM.

`make BACKEND=direct test-direct-gpu-parity` exercises the projections,
page-crossing fork, grouped experts and owner merge on the device. For
the production `chinese_qa` comparison, hold the weights, prompt, prefill
slices, prefix reuse, seed and sampling configuration fixed. Compare the
generated token IDs at widths 1 and 24 through termination. Record the
first unequal position as well as the final SHA-256. The local regression
tests do not establish which token first differed in the archived run.

## Compiler and ABI

[direct_host.py](../scripts/direct_host.py) generates a device-only source with
a dependency wait before global memory accesses, followed by the early-launch
trigger. It also generates ordinary C++ callers retaining the typed kernel
signatures. The CUDA reference compiles the unmodified sources. The shared
runner source contains three CUDA doorbell kernels. Direct omits their C++
stubs and SASS from the packaged image. The audit rejects any remaining
`s16_gpu_doorbell_*` entry.

[direct_image.py](../scripts/direct_image.py) reads `sm_121a` cubins generated
with `nvcc --cudart none --cubin`. It checks the supported ELF sections,
relocations, register counts, static shared memory and zero-stack requirement.
Parameter offsets come from `.nv.info`. C++ validates the number, width and
pointer category of arguments for each specialization. The image and catalog
are linked into the host library. The CUDA-compatible names in
[s16_direct.hpp](../include/s16_direct.hpp) refer to local C++ implementations.

Two layout differences affect submission and cleanup.

| OpenRM major | GPFIFO allocation size | `hUserdMemory` byte offset | `UVM_FREE` layout |
| --- | ---: | ---: | --- |
| 580 | 368 B | 32 | 24 B, base + length + status |
| 620 | 376 B | 36 | 16 B, base + status |

The [580 channel declaration](https://github.com/NVIDIA/open-gpu-kernel-modules/blob/580.196.07/src/common/sdk/nvidia/inc/alloc/alloc_channel.h)
omits the additional VA handle present in the 620 layout. Using the wrong
offset can leave GPPut disconnected even when allocation succeeded.
[abi.hpp](../include/direct_abi/abi.hpp) asserts sizes and offsets at compile
time and [device.hpp](../src/direct/device.hpp) dispatches by driver major.

## Memory and ordering

- The RM client owns the device, subdevice, VA space, channel group, GPFIFO,
  compute object and user-mode MMIO mapping. The FIFO has 4,096 entries.
  PCAS and dependent QMD pointers stay below 1 TiB. CPU reservations use
  `MAP_FIXED_NOREPLACE`. Elastic OwnerCache slabs retain the reservation while
  physical backing grows and shrinks in 2 MiB units.
- Large weights, KV, recurrent state and activations use GPU-cacheable RM
  `0x3e`. Weight upload workers write disjoint slices of a temporary alias.
  The loader joins workers before the host barrier and unmap. Subsequent
  transfers use ordered copy kernels. Short H2D transfers copy borrowed
  buffers into staging banks whose lifetime follows the issuing QMD batch.
- RM `0x71` pins host pages at matching CPU and GPU addresses. The service
  defaults to `Kind::Pin` with `gpuCachingType=0`. The collective slab can
  be registered with each RDMA protection domain. Only the CPU issues NIC
  doorbells. The GPU-ready and CPU-done words occupy a separate pinned page.
- [queue.hpp](../src/direct/queue.hpp) waits for the executable's previous
  ticket, patches the ready and acknowledgement sequence numbers and
  publishes the whole pass with one GPPut update and one MMIO doorbell.
  A producer's QMD `RELEASE0` publishes the ready sequence. Empty segments
  use a GPFIFO release. Each following segment begins with a low-word
  semaphore acquire. The CPU releases it with a store after the collective.
  The runner rebases both words before the sequence would wrap.
- If the producer chains to independent work, the next entry waits on the
  tail's private completion word before launching its root. Otherwise the
  ready signal already covers all work in that segment. A failed
  pre-submitted collective leaves the acquire blocked, disables the channel
  group and requires an engine restart. Generic graphs and stepped whole
  passes publish one entry per acknowledgement and can retire a failed
  prefix without running its consumers. Queue retirement uses a separate
  64-bit sequence.

## Collective memory qualification

`Kind::Coherent` is an experimental RM `0x71` mapping. It requests
`UvmGpuCachingTypeForceCached=2`. The [OpenRM 580 PTE test](https://github.com/NVIDIA/open-gpu-kernel-modules/blob/580.196.07/kernel-open/nvidia-uvm/uvm_get_rm_ptes_test.c#L46-L69)
expects a noncoherent system aperture for this combination on integrated
GPUs. On both 580.196.07 and 620.73.04 the first GPU write failed the CPU
readback check even with a QMD system-scope release. An isolated 620.73.04
test also observed stale data in both directions with `st.global.wt` and
`ld.global.cv`. These failures stop the probe before NIC qualification of
the cached mapping. Keep the default mapping for serving. Scratch,
descriptors, command buffers, doorbells and borrowed pages always retain
the default cache policy.

Use the following command to reproduce the experimental failure on one
GPU. It tests the default mapping first.

```sh
S16_DIRECT_FORCE_CACHED=1 ./build/test_direct
```

The cluster startup check for this experiment requires all 16 ranks to
agree on the mapping, then validates the CPU and registered AR16 paths
before serving. A failed check aborts startup. The [probe](../include/s16_direct_coherency.hpp)
primes the GPU cache with the previous RX contents. After the GPU publishes
TX, the host runs the collective and acknowledges completion. The GPU reads
RX again before the CPU compares every output element. Seven of eight RX
slices come from peer NIC writes on the registered three-hop path.

For a dedicated 16-rank run, build `test_direct` on the build host, stop
the service using the same fabric endpoints, then run the cluster ops
script from its directory. Point `S16_SRC_ROOT` at the matching build
host source tree. Use `S16_SMOKE_DIRECT=cached` to test the experimental
mapping. Omitting the variable runs the CPU-only transport smoke test.

```sh
S16_SRC_ROOT=/var/tmp/spark16-fast-build S16_SMOKE_DIRECT=pin ./rdma_smoke.sh
```

In Direct mode the script also checks a 28 MiB all-reduce, 14 and 28 MiB
reduce-scatters and two versions of a 2,048-row MXFP8 hidden-state gather.
The staged and registered gather timings exclude the preceding reduce-scatter.
Each rank checks every gathered byte before contributing to the next round.

## Sequence-parallel prefill exchanges

For SP16, the first sixteenth of the registered RX plane holds the local
BF16 reduce-scatter result. The remaining space can receive a compressed
hidden gather or a destination-specific latent exchange. The local CPU
copies its own and its direct partner's shards into place. Each switch peer writes its two shards into
their final rank positions, one per rail. The host waits for both flags
from every peer before acknowledging the GPU. BF16 and oversized gathers
keep the staged path.

After latent normalization each source sends 224 MXFP8 values, seven
scales and one padding byte per local row to each destination. The five
BF16 DSpark tap planes stay local until the final layer. A single staged
all-to-all then delivers each rank's 2,240 columns of the concatenated FC
input. A shard can cross a tap boundary. Both exchanges return rows in
source order. The tap packer restores prompt order before the GEMM.

The GPU finishes reading each gather before publishing the next
reduce-scatter input. A rank must receive that input from all seven switch
peers before it can send another gather into their RX planes. The direct
partner exchanges data through private ring slots. Keep this ordering when
reusing the registered destination. Ordinary back-to-back gathers lack the
intervening synchronization.

Direct splits a single text span of at least 1,024 SP16 rows into A
and B unless probes are enabled or a rank disables the split. A ends at
`(rows / 2) & ~63`. For 4,800 rows the lengths are 2,368 and 2,432.
For 3,395 rows they are 1,664 and 1,731. A needs no wire padding.
Both halves share the original activation, residual and collective
allocations. The final tap exchange returns A and B together per rank,
and the sample comes from B.

In the default hybrid mode, the CPU reduces B's attention output while
the GPU prepares A's FFN input. The GPU prepares B's input during A's
hidden gather. On MoE layers the GPU also runs each half's routed down
and shared gate/up projections, overlapping B's hidden gather and A's
latent gather. The host drains only B's latent gather before the full
expert pass. On dense layers it drains B's hidden gather instead.

The two gather results have separate source strides. The GPU unpacks
them in prompt order alongside the shared activations and router choices.
The full output projection writes each strip directly to the residual
bank's `[A_rank, B_rank]` row order. Only the end of B needs padding.
If the receive plane doubles as gather staging, the runner preserves
the output in projection scratch until both halves have consumed it.

Mode 2 pipelines both attention and FFN in two halves through each layer.
Mode 0 keeps both stages together in one batch. With profiling enabled,
`split_rows` reports the size of A, `dual_mb` reports the effective mode
and `replica` identifies local MLA. Use elapsed time to compare modes
because fabric transfers can overlap compute. The FFN interval includes
the host's work on the second attention reduction.

For hybrid and unsplit prefills the GPU can write consecutive column strips of
the hidden projection into the existing TX plane. Strip `s+1` is submitted
before the CPU waits on strip `s` and runs its reduce-scatter. Each strip
keeps rank-major rows, the unsliced reduction order and zero padding at
the end of the batch. The GPU assembles the RX strips in projection
scratch before AttnRes. Routed DSA uses an all-to-all to send each
query slice to both islands in eight-way mode or to a single logical
rank in 16-way mode.

Eligible single-span KDA prefills run WY on complete 64-row chunks and
resume the linear recurrence on the remainder. An interior snapshot off
a 16-row boundary selects the full linear path for both halves. Each
half uses local snapshot positions and preserves the original IDs.
The first three rows of B read the convolution history written by A.

## Verification graphs and lexical drafts

With graphs and OwnerCache enabled and no visual input or layer probes,
the runner captures exact row counts through 256 for decode and tree
verification. The 96-entry LRU preserves odd widths. Its KDA capacity rounds
the largest verification span up to 1, 4, 8, 16, 24 or 32 steps. The
device reads exact counts and parents from the current metadata. A span
of two to four nodes therefore stages 6,304 bytes. All contiguous prefills
run eagerly so short prompts and warm suffixes avoid one-use graph
instantiation and cache eviction. An unavailable or failed verification
capture falls back to the eager path.

The runner allocates split-K partials in its state slab before either
capture mode starts. The allocation survives the capture thread and every
graph that uses it. Growing DSA score storage evicts affected long-context
graphs first. A recoverable segment capture error retries eagerly.

The cache key distinguishes local and owner MLA. Target and DSpark graphs
share a 320 MiB budget for rounded QMD and command buffer allocations.
Direct discards fallback segments first, then evicts the least recently
used target, draft block, Markov or chain graph. A failed capture can
retry on a later step. Startup warms short-context widths 1 through 16, 18, 20, 22, 24,
28, 32 and 40, plus widths 1, 8, 12, 16 and 24 with a 16,384-token score stride,
subject to model limits and UMA headroom. From 22 rows, startup targets
eight active slots where available. A balanced eight-slot batch can reuse
the larger KDA tile captured for ragged trees. New whole-pass graphs must leave at least
10 GiB plus 64 MiB of headroom. Unseen or evicted shapes can
still trigger capture. The `[direct-state]` profile reports the replica, extra
draft ring storage and total startup graph charges per rank.

For one active slot, a seven-token primary draft can continue at offsets
7 and 14 if the tree allows at least 15 and 22 nodes respectively. The
driver checks prefix survival and the final token's probability and
conditional confidence. Each [extension](speculative-tree-dspark.md#reservations-and-admission)
must improve predicted tokens per millisecond including draft cost.
The driver distributes the selected offset to all ranks. The existing
21-row proposal suffix already includes the third block's 8,960 bytes
per K3.1 slot and per snapshot on each rank.

Each slot can skip DSpark independently when an exact literal suffix
of at least six tokens has initial confidence of at least 0.92, covers
the draft depth and fits the pending tap buffer. With
`S16_PER_SLOT_LEXICAL_BYPASS=0` every active slot must qualify before
the batch skips drafting. Each fresh copy is capped
at seven proposed tokens plus the root. Only slots that committed at
least five outputs on their immediately preceding lexical step can grow
to 24 rows. A neural step resets that history. A full eight-row hit leaves
room for a 24-row hit in the 32-entry pending tap buffer.

## Dependent launch boundaries

Inside a captured segment, adjacent
`S16_LAUNCH_KERNEL` launches can use PDL when the successor has exactly one
parent, its immediate predecessor, and that predecessor has one child.
The builder assigns up to 2,047 latch IDs per graph (`0x40..0x83e`). Further
edges retain ordinary QMD dependencies. Eager batches, runtime copy and
memset operations, raw launch syntax, forks and joins use the ordinary path.

No PDL edge crosses a signal or an acquire. A signal followed by independent
work retains an ordinary dependent QMD link. The first grid after an acquire
starts from a fresh PCAS. Dependent links use `CWD_MEMBAR_TYPE=3`, and
the ready signal uses `RELEASE_MEMBAR_TYPE=1`. The first grid invalidates all
caches selected by the builder. Every segment root invalidates shader and
texture data. Interior grids reuse immutable constants. Only PDL consumers
with an assigned latch can defer shader and texture invalidation to latch
acquisition. All other grids invalidate both data caches at launch.

On a PDL link the predecessor enables programmatic pre-exit and arrives at a
latch on completion. The successor waits on the same latch with shader and
texture data invalidation. The offline compiler inserts `griddepcontrol.wait`
and then `griddepcontrol.launch_dependents` before the kernel body, including
before early returns. This overlaps successor scheduling with producer
execution while keeping dependent global memory reads behind completion.

## Diagnostics

| Environment | Effect |
| --- | --- |
| `S16_MLA_REPLICA_TOKENS` | Default 32,768, rounded down to 64-token pages and capped at 512 pages. Set 0 for OwnerCache alone |
| `S16_MOE_EP1_TP16` | Default 0 stops at EP2/TP8. Set 1 for the experimental DAC shuffle to EP1/TP16 |
| `S16_LMHEAD_BF16` | Default 1 keeps the target head BF16. Set 0 with `--dense-mxfp8` to share the packed head with DSpark |
| `S16_MOE_EP2_TP8` | Default 1 on eligible EP8/TP2 packs. Set 0 on all ranks to keep the original layout |
| `S16_PREFILL_DUAL_MB` | Default 1 pipelines attention and FFN input through routed down, then runs one full expert pass. Set 0 for unsplit or 2 to split the entire layer |
| `S16_SP16_MIN_ROWS` | Default 64. Rank zero broadcasts the decision. Valid thresholds are 1–512 |
| `S16_PREFILL_RS_SLICES` | For hybrid and unsplit passes, default 4 from 512 rows. Set 2 to halve the slice count or 0 or 1 to disable |
| `S16_REDUCE_POOL_THREADS` | GB10 defaults to 6 Cortex-X925 helpers for bulk work. Set 0–8. Jobs below 32,768 elements use at most 3 helpers |
| `S16_AR16_TWOHOP_MAX_BYTES` | Default 7168 selects two hops up to 7 KiB. Set 0 to force three hops |
| `S16_DIRECT_STEPPED=1` | Publish one whole-pass segment at a time and allow prefix retirement after abort |
| `S16_REDUCE_POOL_MIN_ELEMS` | Set a common threshold for all reductions. Full reductions default to 4,096 elements |
| `S16_REDUCE_SUBTREE8_MIN_ELEMS` | Override the eight-way threshold. Default 4,096 elements |
| `S16_REDUCE_FINAL2_MIN_ELEMS` | Override the final two-way threshold. Default 4,096 elements |
| `S16_MLA_QA_SHARD` | Default 1 shards Q-A. Set 0 on all 16 ranks to replicate it. Ranks reject mismatches at startup |
| `S16_DSPARK_GUMBEL_DRAFT` | Default 1 couples stochastic draft proposals to the target Philox stream. Set 0 for greedy proposals |
| `S16_DSPARK_CONF_MODE` | Default `cond`. Other modes are `raw_conf`, `raw_q` and `legacy_cum` |
| `S16_DSPARK_MAX_BLOCKS` | Default 3. Set 1 to disable extensions or 2 to allow only the first gated extension |
| `S16_PROFILE=1` | Log forward and fabric timings on rank 0 and sample graph submission every 128 replays |
| `S16_PROFILE_ALL_RANKS=1` | With profiling enabled, log forward and fabric timings on every rank |
| `S16_DIRECT_TRACE=1` | Log submission, graph size, PDL edge count and sequence numbers |
| `S16_DISABLE_PDL=1` | Keep ordinary dependencies for every edge |
| `S16_DIRECT_FORCE_CACHED=1` | Probe cached collective data. Known to fail the coherence check on both tested driver versions |
| `S16_DIRECT_RETAIN_L1=0` | Restore ordinary shader and texture data invalidation inside captured segments |
| `S16_DIRECT_FULL_INVALIDATE=1` | Restore all ordinary graph invalidations, overriding `S16_DIRECT_RETAIN_L1` |
| `S16_DIRECT_SYNC=1` | Submit and synchronize eager kernels individually. Collective graph replay stays asynchronous so the calling thread can acknowledge RDMA work. |

In a `[direct-profile]` line, `retire_us` covers dispatching queued eager
work, waiting for the **previous** use of this executable and reserving FIFO
space. `patch_us` covers sequence and ticket payload updates. `submit_us`
covers FIFO writes, barriers and MMIO. Their sum is `host_us`, the CPU time
inside replay. The measurement ends immediately after ringing the first
doorbell. It excludes later doorbells, the CPU's collective loop and the
current graph's GPU completion.

Use `rank=` and the starting collective sequence `seq=` to match `[forward]` and
`[fabric]` lines across ranks. Whole-graph forwards report disjoint host
intervals. `gpu_wait_us` covers waiting for the GPU to publish ready signals,
`coll_us` covers collective calls, `ack_us` covers acknowledgements and
segment advances, and `finish_us` covers final graph completion. The per-op
fabric times and layer timings overlap these intervals. Avoid adding them
to the boundary totals.
