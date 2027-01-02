# Wave 10 Silicon Qualification & A/B Test Plan (16× GB10)

> [!IMPORTANT]
> **Qualified on 16× GB10 on `2027-01-02`.** Wave 10.6 ran with the compiled tuning defaults and no environment overrides. The same 16 processes retrieved all three needles at `1,031,168` tokens. TTFT was `1,580,156.1 ms` cold and `530.9 ms` with a changed question. See the [qualification results and build digests](direct-qualification.md).
>
> **Enabled by default.** Contiguous prefills run eagerly. Eligible distributed prefills use adaptive 8/16-way DSA, Q8 scoring, radix11 Top-2048 and automatic MLA broadcast or owner gather/scatter. W13 prefetch uses 32-column tiles. Decode uses KDA ancestor masks, exact row counts, per-slot lexical bypass and tree limits of `24/12/4/3/2`. The planner charges drafting once. Fair prefill scheduling and `10 s` SSE heartbeats are enabled.
>
> **Opt-in settings.** Registered routed-down gather, 64-column W13, `262,144`-element RS16 shards, fixed DSA or MLA modes, larger decode budgets, EP1/TP16 and legacy system message folding remain optional. The default `163,840`-element RS16 shard had zero retransmits in the A/B test. The larger shard overflowed the switch buffer.

The runbook below preserves the original Wave 10 experiments and promotion criteria. Use the original build to replay A0. The [current launcher settings](running-spark16.md#5-wave-106-launch-defaults) differ from that baseline. The qualification explicitly selected `--dense-mxfp8 --max-slots 32`.

---

## 0. Pre-Build Sync & Mandatory GB10 Zero-Spill Gate (BLOCKING)

Before enabling any Wave 10 runtime knob, ensure **all new untracked files** (`include/s16_runtime_modes.hpp`, `tests/dsa_radix_cases.hpp`, `docs/wave10-pass-a.md`, `docs/wave10-pass-b.md`, `docs/wave10-test-plan.md`) are synced alongside all modified files to the GB10 build host and all 16 nodes. Do **not** deploy a `git diff`-only patch that omits untracked headers.

Run the blocking offline build & zero-spill audit on GB10 (`CUDA 13.0.88`, `sm_121a`, `-Xptxas=-v,--warn-on-spills,--warning-as-error`):

```bash
# 1. Clean build Zero-CUDA Direct backend + image pack + static/dynamic audit
make clean BACKEND=direct
make -j8 BACKEND=direct gpu audit 2>&1 | tee /tmp/wave10_direct_build.log

# 2. Fail-closed ptxas log audit (must report 0 stack frame, 0 spill stores, 0 spill loads, SMEM <= limit)
./scripts/bringup_sm121_kernels.sh --audit-ptxas-log /tmp/wave10_direct_build.log

# 3. Direct runtime smoke test (OpenRM/UVM ioctl + GPFIFO + QMD v5.0 + MMIO doorbell)
make BACKEND=direct check-direct

# 4. Silicon bitwise GPU parity suite (Q8 scorer, 11/11/10 radix11 @ 1M, W13 prefetch/N64 w/ Auto+csr_prepared, KDA masks)
make BACKEND=direct test-direct-gpu-parity
```

### Gate 0 Pass / Stop Criteria
- **PASS**: `make BACKEND=direct audit` exits `0`; `scripts/direct_image.py` validates all Wave 10 entries (`s16_dsa_mqa_relu_scores_q8_m16n8k32_kernel`, all 6 `s16_dsa_topk2048_radix11_*` kernels, `s16_moe_lpt_wide_w13_prefetch_kernel`, `s16_moe_lpt_wide_w13_n64_kernel<false|true>`) with **0 stack bytes and 0 spills**; `check-direct` PASS; `test-direct-gpu-parity` 100% bitwise PASS.
- **High-watch register risk**: Inspect `ptxas` register counts for `s16_moe_lpt_wide_w13_n64_kernel<true>` (64 FP32 accumulators + dual B prefetch) and `s16_dsa_mqa_relu_scores_q8_m16n8k32_kernel`. **If either spills or exceeds stack=0, STOP immediately and narrow its register footprint before cluster launch.**
- **Optional CUDA reference build check**: `make -j8 BACKEND=cuda gpu` (also enforces `-Xptxas=--warning-as-error`).
- **Baseline sanity check**: Launch 16 nodes with **all Wave 10 flags at defaults** (`Protocol 11` 20-control startup consensus across all 16 ranks) and verify `/health` 200, `16/16` Zero-CUDA `/proc/<pid>/maps` (`0` `libcuda`/`libcudart`/`libcublas`/`libnvrtc`), and `min_avail >= 10.5 GiB` (automatically gains **`+37.27 MiB/rank`** from skipping unused Q4 certified LM-head weights when parity probes are off).

---

## 1. Phase A — Long-Context `O(L)` DSA & MLA Isolated A/B (`32K -> 1M`)

**Goal**: Measure the exact `O(L)` curve (`32K`, `64K`, `128K`, `256K`, `512K`, `1M`) and isolate each long-context stage with `S16_PROFILE=1` (diagnostic runs only; always measure final throughput with `S16_PROFILE` unset or `0`!).

| Run ID | Runtime Overrides (`cluster_start.sh` env) | What It Isolates | Decision Criterion |
| --- | --- | --- | --- |
| A0 | *(all Wave 10 defaults)* | Wave 9B baseline (`d268681` equivalent) on `32K / 64K / 128K / 256K` | Anchor `t(L)` and `[long_prefill]` stage breakdown (`dsa_pack_score_topk_us`, `dsa_index_exchange_us`, `mla_packets`, `mla_broadcast_bytes`, `mla_broadcast_us`, `mla_owner_us`) |
| A1 | `S16_DSA_WAYS=16` | 16-way logical-rank DSA sharding (`AllToAll` + `PairGather`) vs 8-way island sharding | Keep if `dsa_pack_score_topk_us + dsa_index_exchange_us` drops monotonically at `>= 32K` with bit-identical `phys_topk` |
| A2 | `S16_DSA_SCORER=q8` × `S16_DSA_K_PAGES=8\|16\|32` | Q8 register-resident K-strip scorer (up to `8×` fewer `index_k` loads per full strip) + L2 strip sizing | Select the best `K_PAGES` (`8`, `16` or `32`) and verify bitwise score/index parity against legacy |
| A3 | `S16_DSA_TOPK_MODE=radix11` × `S16_DSA_SCORE_ROWS=auto\|8\|16\|32` | Parallel 11/11/10 exact radix Top-2048 + reclaimed MoE-tail scratch (`0` extra UMA) | Verify exact tie-breaking & chronological indices vs legacy; pick best `SCORE_ROWS` |
| A4 | A1 + A2 + A3 combined | Combined DSA stack (`16-way` + `q8` + `radix11`) across `32K -> 512K` | Confirm cumulative `O(L)` DSA speedup (`target: 4×–8×` faster DSA at `>= 128K`) |
| A5 | `S16_MLA_LONG_MODE=owner` *(vs `auto` / `broadcast`)* | Compare BF16 owner gather/scatter with tiled `OwnerBroadcast` above the single-packet limit of `min(65,535, scratch_entries)` | Compare `mla_owner_us` and `mla_broadcast_us` at `64K`, `128K`, `256K`, `512K`. Verify `auto` selects the owner above capacity. |
| A6 | Best A4 + A5 (`S16_PROFILE` unset) | Clean unprofiled `32K` cold, `128K` cold, `256K` cold, and full `1M` (`1,031K`) cold prefill (VRM-paced `<= 81.5 °C`) | Compare full `1M` wall time vs extrapolated `~75 min` baseline (`target: 10–18 min`, `0` VRM trips, exact 3-needle recall) |

---

## 2. Phase B — `O(1)` Prefill Base A/B (`8K` & `32K` Cold)

**Goal**: Attack the `~4.35 s/chunk` constant prefill base (`RS16` BF16 reduce-scatter, routed-down `PairGather`, MoE `W13`, dual-microbatch scheduling) on `8K` and `32K` cold prompts before locking the `1M` config.

| Run ID | Runtime Overrides | What It Isolates | Decision Criterion |
| --- | --- | --- | --- |
| B0 | Best Phase A config (`S16_PROFILE=1` diagnostic, then unset) | Baseline `[rs16_bf16]` & `[fabric]` breakdown (`stage_us`, `switch_us`, `subtree_*_us`, `dac_*_us`, `combine_us`, `credit_us`) | Identify whether switch wire or CPU NEON combine dominates `RS16` |
| B1 | `S16_REG_ROUTED_GATHER=1` | Registered routed-down `PairGather` directly inside unused `15/16` RX plane (skips host staging memcpy) | Promote if `32K` cold improves with `0` parity diff and `0` RDMA faults |
| B2 | `S16_MOE_W13_PREFETCH=1` (at `TILE=32`) | Wide MoE `W13` B-fragment lookahead prefetch | Promote if FFN chunk time drops |
| B3 | `S16_MOE_W13_TILE=64` × `PREFETCH=0\|1` | Wide MoE `W13` N64 (2× activation reuse across 2×N32 panels, `33,792 B` SMEM) | Compare occupancy (1 CTA/SM vs 2 CTAs/SM) vs SMEM/DRAM savings on `4,800`-row prefill; promote winner of `{32/0, 32/1, 64/0, 64/1}` |
| B4 | `S16_RS16_REGISTERED_SHARD_ELEMS=262144` × `S16_RS16_SWITCH_WAVE=auto\|2\|4` | Larger registered `RS16` tile (`1 MiB` vs `640 KiB`, `25%` fewer tiles per strip for 4,800 rows and four strips) + switch wave pacing | Check `[rs16_bf16]` `total_us` and zero HCA retransmits (`roce_adp_retrans = 0`, `packet_seq_err = 0`) |
| B5 | `S16_PREFILL_DUAL_MB=1\|2\|0` × `S16_PREFILL_RS_SLICES=4\|2\|1` × `--prefill-chunk 4096\|4800\|6144` | Optimal microbatch overlap, RS slice granularity, and chunk size under `>= 10 GiB` UMA floor | Promote fastest stable combo on `32K` cold (`target: 16–23 s`, `>= 1,400–2,000 tok/s`) and re-run `1M` cold |

---

## 3. Phase C — Warm Prefix TTFT & Agent Prefix Cache A/B (`8K` / `32K` / `64K`)

**Goal**: Cut `32K` changed-question warm TTFT from `373.7 ms` toward `220–280 ms` and verify mid-conversation system-message cache preservation.

| Run ID | Runtime Overrides | Workload | Decision Criterion |
| --- | --- | --- | --- |
| C1 | `S16_SP16_MIN_ROWS=64\|128\|256\|512` | Warm suffix lengths `32`, `80`, `128`, `192`, `256` on `8K` & `32K` cached prefixes (`32,688 / 32,768` reused) | Recall Phase 3c showed `SP16=64` beat `SP16=256` at `M=106..149`; confirm exact crossover on `EP=2/TP=8` + Wave 10 `RS16` and pick empirical winner |
| C2 | `S16_MLA_LONG_MODE=auto` vs `owner` vs `broadcast` (`S16_MLA_REPLICA_TOKENS=32768\|0`) | Warm suffix `80..256` on `32K` & `64K` (tests `use_mla_replica` vs `owner` vs `broadcast`) | Verify `auto` (replica `< 256` rows) remains fastest on `<= 32K` and check `64K` warm behavior |
| C3 | `S16_SYSTEM_MESSAGE_POLICY=chronological` (default) vs `fold` (legacy) | Multi-turn Claude Code / OpenAI Chat / Responses trace with mid-conversation system updates & tool calls | Confirm `prefix_cache_hit_tokens` rises on Turn 2+ without breaking tool-call/result adjacency or response quality |

---

## 4. Phase D — Single-Stream (`C=1`) Decode A/B (`W=1` & `W=24`)

**Goal**: Push `C=1` `W=1` above `22.27 tok/s` and `W=24` 3-case mean above `42.28 E2E / 43.05 Dec` (and `python_codegen` above `64.74 E2E`).

| Run ID | Runtime Overrides | What It Isolates | Decision Criterion |
| --- | --- | --- | --- |
| D1 | Default affinity (`6` helpers avoiding CPUs `15` & `6`) vs `S16_REDUCE_POOL_THREADS=7\|4\|3\|0` | Isolates Wave 10 CPU affinity fix (removing Direct proxy CPU `15` & ctrl worker CPU `6` contention) | Measure `W=1` (`ms/step` mean + `p99`) and `W=24` 3-case mean; check whether `4` or `6` helpers wins |
| D2 | `S16_KDA_ANCESTOR_MASKS=1` vs `0` | Precomputed KDA tree ancestor bitmasks in `s16_kda_delta_log_tree_verify_kernel` | Verify bit-exact `W=1 == W=24` SHA-256 and measure KDA verify `ms` delta at `W=8..24` |
| D3 | `S16_AR16_TWOHOP_MAX_BYTES=0\|7168\|14336` | 2-hop vs 3-hop `AR16` crossover for `14 KiB` (`M=1`) and `M=2..24` | Promote lowest `W=1` + `W=24` step latency with `0` HCA errors |
| D4 | `S16_MOE_EP1_TP16=1` vs `0` (`EP=2 / MoE-TP=8`) | Full 16-way TP expert sharding (`0` cross-island expert stragglers vs `I_loc=192` granularity) | Compare `W=1`, `W=24` 3-case mean, `C=8/32`, and cold startup time; keep `EP=2/TP=8` unless `EP=1/TP=16` cleanly wins |

---

## 5. Phase E — Concurrent Decode (`C=4 / 8 / 16 / 32`) & Scheduler A/B

**Goal**: Break the `C=32` `153.60 tok/s` ceiling toward `220–300+ tok/s` and eliminate mixed-workload drafting & head-of-line stalls.

| Run ID | Runtime Overrides (Rank 0 only) | Workload | Decision Criterion |
| --- | --- | --- | --- |
| E1 | `S16_DECODE_EXACT_ROWS=1` vs `0` | `C=4, 8, 16, 32` (`512` tok/stream) | Verify exact non-multiple-of-8 width selection beats `cap & ~7` truncation without graph thrashing |
| E2 | `S16_DECODE_BUDGET_8=64\|80`, `S16_DECODE_BUDGET_16=96\|128`, `S16_DECODE_BUDGET_32=192\|256`, `S16_DECODE_SLOT_CAP=8\|12` | `C=8, 16, 32` (`512` tok/stream) | Measure batch E2E `tok/s`, median TTFT, `p95` E2E and step latency (`M=128..256`). Record verification time separately from `draft_ms` for any future `TreeCostV2::kCurve` samples above `M=128`. |
| E3 | `S16_PER_SLOT_LEXICAL_BYPASS=1` vs `0` | Mixed `C=8` batch (4 high-repetition code-edit streams + 4 novel reasoning streams) | Confirm covered streams skip neural drafting while novel streams still draft; verify bit-exact `W=1 == W=24` greedy + seeded parity |
| E4 | `S16_PREFILL_FAIR_SCHED=1` vs `0` | Concurrent `1` long `128K` cold prefill + `4` short `2K` interactive requests arriving mid-prefill | Confirm short tails complete TTFT in `< 2` chunks without starving the `128K` waiter (`prefill_wait_steps` aging kicks in after 2 batches) |

---

## 6. Phase F — Production Resilience Live Verification

Execute all 4 operational resilience checks against the live 16-node cluster:

1. **10s SSE Keepalive Heartbeat (`S16_SSE_PING_SECONDS=10`)**:
   - Dispatch a `64K`+ cold streaming request on `/v1/messages`, `/v1/chat/completions`, and `/v1/responses` (`stream: true`).
   - Verify Anthropic streams emit `event: ping` / `data: {"type":"ping"}` every ~10s during prefill and silent XTML tool buffering, and OpenAI streams emit `: ping` comments without incrementing Responses `sequence_number` or corrupting JSON/usage.
2. **Online Request Listing & Clean Cancel (`GET /v1/requests` + `POST /v1/cancel`)**:
   - Verify unauthenticated calls return HTTP `401`, and configured `S16_ADMIN_KEY` (or `S16_KEY`) succeeds via both `Authorization: Bearer` and `x-api-key`.
   - Start a `256K`+ (or `1M`) cold prefill, inspect its `request_id` via `GET /v1/requests` (confirm metadata only, zero prompt/output leakage), then issue `POST /v1/cancel` (`{"request_id": "req_<id>"}`).
   - **Pass criterion** for an isolated request is HTTP `202 Accepted` and termination within one prefill chunk (`~2–6 s`). Check `/metrics?format=json` for `active_slots` returning to `0`. `kv_used_pages` reflects retained prefix-cache checkpoint pages and returns to `0` with `--no-prefix-cache`. Verify the same 16 processes serve the next request immediately.
   - Test a queued cancellation while another chunk is executing. The waiting client should receive `503 request_cancelled` within `200 ms`. For active requests verify the same HTTP error before response headers and a `request_cancelled` SSE error followed by stream closure after headers.
3. **Distinct `S16_ERR_KV_FULL` vs `S16_ERR_SLOT_FULL` 503 Responses**:
   - Submit an oversized prompt+`max_tokens` request exceeding remaining KV pages -> confirm HTTP `503` with `kv_pool_full` (engine status `12`), distinct from slot exhaustion (`slots_full` / `overloaded_error`, status `9`).
4. **Protocol 11 Fail-Closed 20-Control Consensus Check**:
   - Protocol 11 carries `RuntimeModes` in 21 `uint32_t` words (20 voted controls + `valid`). Set a conflicting or malformed override on one worker (e.g., `S16_MOE_TILE_POLICY=narrow`, `S16_MLA_REPLICA_TOKENS=abc`, or `S16_PREFILL_DUAL_MB=9`) and confirm all ranks reject startup cleanly.

---

## 7. Final Promotion Gate (Before Publishing New Defaults or Pushing to Public GitHub)

Only promote winning Wave 10 flags to default and publish new benchmark numbers after **every** gate below passes on a single uninterrupted 16-node launch (`S16_PROFILE` unset):

1. **Zero-CUDA `/proc/<pid>/maps` Audit (Pre & Post)**: `16/16` PASS on identical PIDs, `0` `libcuda`/`libcudart`/`libcublas`/`libnvrtc` mappings, single audited `libs16_fast.so` SHA-256.
2. **Bit-Exact Speculative Parity (`qualify_spark16.py --suite width --ep-size 2 --width 24`)**: **`6/6` SHA-256 exact match** (`W=1 == W=24` for greedy `T=0` and seeded `T=1.0, top_p=0.95`, PLUS `W=1` vs `d268681` baseline).
3. **Quality Gate (`DERISKED-v2`)**: **`4/4` PASS** at default `max` effort AND **`4/4` PASS** at matched `high` effort.
4. **Context Retrieval**: **`4/4` PASS** 3-needle exact match on `8K` & `32K` (cold + warm), plus **`1M` cold retrieval PASS** (`0` VRM trips, `max_vrm <= 81.5 °C`).
5. **Concurrency & Agent Tools**: Full `C=1 / 4 / 8 / 16 / 32` sweep + native engine/gateway/CLI tool suite PASS.
6. **Hardware Health**: `min_avail >= 10.0 GiB` across all 16 nodes, `0` ConnectX-7 hardware retransmit/sequence errors (`roce_adp_retrans = 0`, `packet_seq_err = 0`), `0` RDMA faults.
7. **Post-Qualification Update**: Record exact receipts in [docs/direct-qualification.md](direct-qualification.md), update [README.md](../README.md) and [README.zh-CN.md](../README.zh-CN.md) with the newly measured numbers (replacing `not measured` entries), run `make BACKEND=direct test-all`, and only then commit and push to `origin/main`.
