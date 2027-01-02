# Wave 10 Pass A

The reference is Wave 9B (`d268681`). The controls below reflect Wave 10.5. All ranks use startup protocol 11 and vote on the same 21-word `RuntimeModes` layout. OwnerCache still has eight ways.

## Launch controls

| Setting | Default | Accepted values |
| --- | --- | --- |
| `S16_DSA_WAYS` | `auto` | `auto`, `8`, `16` |
| `S16_DSA_SCORER` | `q8` | `legacy`, `q8` |
| `S16_DSA_K_PAGES` | `16` | `8`, `16`, `32` |
| `S16_DSA_TOPK_MODE` | `radix11` | `legacy`, `radix11` |
| `S16_DSA_SCORE_ROWS` | `auto` | `auto`, `8`, `16`, `32` |
| `S16_MLA_LONG_MODE` | `auto` | `auto`, `broadcast`, `owner` |
| `S16_MLA_REPLICA_TOKENS` | `32768` | Decimal integer 0–32768 |
| `S16_MOE_EP2_TP8` | `1` | `0`, `1` |
| `S16_MOE_TILE_POLICY` | `auto` | `auto`, `narrow`, `wide` |
| `S16_PREFILL_DUAL_MB` | `1` (Direct) | `0`, `1`, `2` |
| `S16_PREFILL_RS_SLICES` | `4` (Direct) | `0`, `1`, `2`, `4` |
| `S16_REG_ROUTED_GATHER` | `0` | `0`, `1` |
| `S16_MOE_W13_PREFETCH` | `1` | `0`, `1` |
| `S16_MOE_W13_TILE` | `32` | `32`, `64` |
| `S16_RS16_REGISTERED_SHARD_ELEMS` | `163840` | `163840`, `262144` |
| `S16_RS16_SWITCH_WAVE` | `auto` | `auto`, `2`, `4` |
| `S16_KDA_ANCESTOR_MASKS` | `1` | `0`, `1` |
| `S16_SP16_MIN_ROWS` | `64` | 1–512 |
| `S16_PROFILE`, `S16_PROFILE_ALL_RANKS` | `0` | `0`, `1` |
| `--prefill-chunk` | 4800 | 1–8192 |

All 16 ranks must agree on the distributed settings above. Startup rejects malformed or conflicting values, including replica limits that round to the same page count. A zero limit disables MLA replicas. If any rank lacks UMA headroom, the resource vote disables replicas across the cluster. The scheduler and GPU runner freeze the SP16 threshold at engine creation. Leave `S16_PROFILE` unset or set it to `0` to suppress profiling.

For distributed prefill scoring, `auto` requests eight ways and an island-local `OwnerGather` through a score stride of 49,152 when the batch has no MLA replica. Above that stride or with an active replica it requests 16 ways and `PairGather`. Even eight-way replica scoring needs `PairGather`. Explicit widths still respect the row count and wire capacity. Sixteen-way DSA uses logical rank order and padded collectives even for empty slices.

The DSA threshold uses the score stride. For batches of up to 256 rows the runner rounds that stride up to a power of two, capped by the model context limit. MLA uses the exact visible bound for each attention batch, so the two decisions can cross over at different lengths.

Q8 and radix11 target contiguous prefill. Larger score tiles use the inactive tail of the MoE workspace. The requested row count is a ceiling. Small batches stay within the existing score allocation. Decode and tree verification retain the legacy scorer and selector.

In automatic MLA mode, covered prefills below 256 rows can use the local replica. For eligible prefills of at least 256 rows, the owner broadcasts a single packet per layer when the visible bound fits the dictionary (at most 65,535 entries). Above capacity, the owner uses BF16 `OwnerGather` and `OwnerScatter`. Explicit `broadcast` permits tiled broadcasts when the reduction is unsplit and scratch space suffices. Explicit `owner` keeps long prefills on the owner path. Owner mode tiles both BF16 directions to the common wire capacity and retains the original reduction order.

Contiguous prefills run eagerly even for short prompts and warm suffixes. This keeps one-use captures out of the 96-entry whole-pass graph cache for decode and tree verification. Registered gathers check the full padded hidden region and both routed slices. Mixed or staged RS16 inputs keep the original collective schedule.

With `S16_PROFILE=1`, rank zero reports `[long_prefill]` stage times, packet count, payload bytes and summed unique-key bounds. `[rs16_bf16]` reports per-call tile, wave, byte and CPU timing counters. Set `S16_PROFILE_ALL_RANKS=1` for every rank. Profiling adds stream fences at stage boundaries. Measure throughput with profiling off.

## File map

| Area | Files and changes |
| --- | --- |
| Runner | `src/cuda_runtime/s16_gpu_model_runner.cu`, `include/s16_decode_limits.hpp`, `include/s16_boundary_profile.hpp`, `include/s16_gpu_startup.hpp` implement routing, scratch reuse, MLA tiling, gather layout, timing and workspace votes. Omitting four immutable Q4 certificate tensors with probes off saves 39,075,840 bytes per production rank. DSpark and nucleus verification retain their scratch. |
| Launch and agreement | `include/s16_runtime_modes.hpp`, `include/s16_ctrl_wire.hpp`, `src/engine/lockstep_cluster.cpp`, `scripts/cluster_start.sh` validate and forward options, hash the canonical settings and reject disagreements. |
| GPU and emulation | `kernels/s16_sparse_mla_dsa_sm121.cu`, `kernels/s16_latent_moe_mxfp4_sm121.cu`, `kernels/s16_kda_sm121.cu`, `include/s16_kernels.cuh`, `src/cuda_host/cuda_tile_emul.cpp` implement Q8, 11/11/10 radix selection, owner MLA, W13 lookahead and N64 panels, and in-place KDA ancestry masks. |
| Fabric | `include/s16_rdma.hpp`, `include/s16_roce_td_verbs.hpp`, `src/rdma/collectives_k2k8.cpp`, `include/s16_topo.hpp` provide bounded registered RS16 and profiling. Six default helpers avoid CPUs 15 and 6. The existing pool override remains available. |
| Build and audit | `Makefile`, `mk/cuda.mk`, `mk/direct.rules`, `mk/rdma.mk`, `scripts/direct_image.py`, `scripts/direct_audit.py`, `tools/audit_sm121_kernels.py` track dependencies, require Direct entries and resource limits, and audit conditional launch bounds. |
| Regression tests | `tests/dsa_radix_cases.hpp`, `tests/test_cuda_host_launchers.cpp`, `tests/test_cuda_sm121_gpu_parity.cu`, `tests/test_collectives_16.cpp`, `tests/test_rdma_k2k8.cpp`, `tests/test_engine_16rank.cpp`, `tests/test_sim_and_docs.py`, `tests/test_direct_tools.py` cover bit patterns, sparse pages, tails, 1M-key selection, wire layout, placement, votes, launcher overrides and image validation. |

## Original Pass A verification

Serial macOS arm64 checks used `BACKEND=direct`. The synthetic mini-golden harness reported maximum and mean absolute logit errors of zero, cosine 1.0 and top-1 token 618 on 8 layers and 140 tokens.

| Command | Result |
| --- | --- |
| `make BACKEND=direct audit-sm121` | PASS, exit 0. 11 files, 129 kernel definitions, 18/18 PTX primitives, 6/6 negative tests. |
| `make BACKEND=direct check-cuda-device-syntax` | PASS, exit 0. Nine host syntax checks and the Direct GPU parity test translation unit. |
| `make BACKEND=direct test-all` | PASS, exit 0. 7 ABI, 7 Direct tools, 7 CPU reference, 5 pack, 21 CUDA host, 11 RDMA, 24 collective, 16 speculative tree, 17 engine, 9 front-end, 9 HTTP/SSE and 12 simulator/documentation tests. Sharded verification, EP16 repacking, grammar and synthetic parity checks also passed. |
| `make BACKEND=direct test-asan` | PASS, exit 0. No AddressSanitizer or UndefinedBehaviorSanitizer diagnostics. |
| `make BACKEND=direct test-tsan` | PASS, exit 0. No ThreadSanitizer reports, including the 17 engine and 24 collective suites. |
| `git diff --check` | PASS, exit 0. No output. |

The six checks took 32 min 33 s in sequence. Isolated LLVM PTX probes reported 32,768 bytes of shared memory for Q8, 33,792 for W13 and 24,656 for the largest radix stage. W13 leaves 1,024 bytes for the Direct reservation within 34 KiB. These host probes used stand-ins for CUDA intrinsics and checked syntax and shared memory only. Register spills require verification with `ptxas`. Both Direct and CUDA builds treat spill warnings as errors.

## GB10 qualification

The cluster was offline during the original host checks. For Wave 10.5, run `make BACKEND=direct audit` on GB10 to verify assembled resource limits, zero stack and spills, and the absence of CUDA library dependencies in the built artifacts. Run `make BACKEND=direct test-direct-gpu-parity` for bitwise hardware comparisons, then qualify the 16-rank fabric and measure long-context performance.
