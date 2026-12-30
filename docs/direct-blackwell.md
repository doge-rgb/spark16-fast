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
  ticket, patches its sequence numbers and fills the reserved GPFIFO slots.
  Replay advances GPPut by one entry and rings the MMIO doorbell. A producer's
  QMD `RELEASE0` publishes the ready sequence. Empty segments use a GPFIFO
  release. After observing that sequence and completing the collective, the
  CPU calls `advance_segment` to publish exactly one more entry and ring the
  doorbell again. No GPU command polls the CPU acknowledgement word.
- If the producer chains to independent work, the next entry waits on the
  tail's private completion word before launching its root. Otherwise the
  ready signal already covers all work in that segment. During abort, the
  queue replaces the next unpublished entry with a completion command that
  retires the replay after the current producer or tail finishes. Later
  segments never run. Queue retirement uses a separate 64-bit sequence.
  Final and eager signals allow the host to rebase immediately.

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
S16_SRC_ROOT=/var/tmp/spark16-fast-build S16_SMOKE_DIRECT=pin \
    S16_DIRECT_RETAIN_L1=1 ./rdma_smoke.sh
```

In Direct mode the script also checks a 28 MiB all-reduce, 14 and 28 MiB
reduce-scatters and two versions of a 2,048-row MXFP8 hidden-state gather.
The staged and registered gather timings exclude the preceding reduce-scatter.
Each rank checks every gathered byte before contributing to the next round.

## Registered prefill gather

For SP16, the first sixteenth of the registered RX plane holds the local
BF16 reduce-scatter result. The remaining space can receive a compressed
hidden or latent gather. The local CPU copies its own and its direct
partner's shards into place. Each switch peer writes its two shards into
their final rank positions, one per rail. The host waits for both flags
from every peer before acknowledging the GPU. BF16, tap-bearing and
oversized packets keep the staged path.

The GPU finishes reading each gather before publishing the next
reduce-scatter input. A rank must receive that input from all seven switch
peers before it can send another gather into their RX planes. The direct
partner exchanges data through private ring slots. Keep this ordering when
reusing the registered destination. Ordinary back-to-back gathers lack the
intervening synchronization.

## Dependent launch boundaries

With graphs and OwnerCache enabled and no visual input or layer probes,
the runner captures exact row counts through 256 for verification and 255
for prefill. Large prefill uses exact span lengths for packet sizing, which
are absent from the graph cache key. An unavailable or failed
capture falls back to the eager path. Inside a captured segment, adjacent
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
texture data. Interior grids reuse immutable constants. The optional
`S16_DIRECT_RETAIN_L1` experiment also suppresses the two ordinary data
invalidations on those interior grids. Latch invalidation remains enabled.

On a PDL link the predecessor enables programmatic pre-exit and arrives at a
latch on completion. The successor waits on the same latch with shader and
texture data invalidation. The offline compiler inserts `griddepcontrol.wait`
and then `griddepcontrol.launch_dependents` before the kernel body, including
before early returns. This overlaps successor scheduling with producer
execution while keeping dependent global memory reads behind completion.

## Diagnostics

| Environment | Effect |
| --- | --- |
| `S16_PROFILE=1` | Sample the CPU time spent retiring prior work, patching payloads and submitting a graph every 128 replays |
| `S16_DIRECT_TRACE=1` | Log submission, graph size, PDL edge count and sequence numbers |
| `S16_DISABLE_PDL=1` | Keep ordinary dependencies for every edge |
| `S16_DIRECT_FORCE_CACHED=1` | Probe cached collective data. Known to fail the coherence check on both tested driver versions |
| `S16_DIRECT_RETAIN_L1=1` | Skip ordinary shader and texture data invalidation inside captured segments |
| `S16_DIRECT_FULL_INVALIDATE=1` | Restore all ordinary graph invalidations, overriding `S16_DIRECT_RETAIN_L1` |
| `S16_DIRECT_SYNC=1` | Submit and synchronize eager kernels individually. Collective graph replay stays asynchronous so the calling thread can acknowledge RDMA work. |

In a `[direct-profile]` line, `retire_us` covers dispatching queued eager
work, waiting for the **previous** use of this executable and reserving FIFO
space. `patch_us` covers sequence and ticket payload updates. `submit_us`
covers FIFO writes, barriers and MMIO. Their sum is `host_us`, the CPU time
inside replay. The measurement ends immediately after ringing the first
doorbell. It excludes later doorbells, the CPU's collective loop and the
current graph's GPU completion.
