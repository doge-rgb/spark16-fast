# Building and running spark16-fast on 16 GB10 nodes

See the [Direct runtime notes](direct-blackwell.md) for supported hardware, [qualification criteria](parity-and-qualification.md) for acceptance checks and [current measurements](direct-qualification.md) for results.

The serving profile reads the existing `part16` and draft checkpoints directly. Keep all model directories read-only. Put build products, logs, temporary files and benchmark receipts in separate locations. Use a bounded launcher and preserve unrelated services, containers and clock policies.

## 1. Build and audit

### Host checks

Run these on macOS or Linux from the repository root. The host suite uses CPU reference operators and a simulated fabric.

```bash
make test-all
python3 tests/test_sim_and_docs.py
```

For additional instrumentation, `make test-asan` and `make test-tsan` run sanitizer builds.

### GB10 build

Build one matching server and library on a GB10 host with the CUDA 13 toolkit and libibverbs development headers. Distribute that pair to every rank. The default Direct backend packs offline `sm_121a` code. The CUDA reference build and GPU operator parity program live under `build/cuda-ref`.

```bash
export PATH="/usr/local/cuda/bin:$PATH"
nvcc --version
make BACKEND=direct audit
make BACKEND=direct check-direct
make BACKEND=cuda gpu s16-parity-harness s16-pack-local build/cuda-ref/test_cuda_sm121_gpu_parity
python3 tools/audit_sm121_kernels.py --selftest --binary build/cuda-ref/libs16_fast.so
```

Inspect `ptxas` output for zero spills. Preserve the `101,376 B` per-block shared-memory limit. Use `__float_as_uint` and `__uint_as_float` on the device behind `__CUDA_ARCH__` when reinterpreting floating-point bits. CUDA 13.0.88 can silently miscompile a device-side `std::bit_cast`.

## 2. Read-only checkpoint layout

| Input | Revision | Deployment layout |
| :--- | :--- | :--- |
| `Blackfrost-Research/Kimi-K3.1-Pro-DERISKED-v2` | `85018f0b8b8724ae033e283a58e4562b7b6e2584` | `part16` target, with `dense-nNN.safetensors`, `exp-nNN-rRR.safetensors`, `config.json` and `tiktoken.model` |
| `Inferact/Kimi-K3.1-Pro-DSpark` | `50f5a10c9385fb9a225c534dda8f7a1f5ae87110` | Draft directory with `model.safetensors` and `config.json` |

```bash
TARGET=/srv/models/Kimi-K3.1-Pro-DERISKED-v2-part16
DRAFT=/srv/models/Kimi-K3.1-Pro-DSpark
./build/cuda-ref/test_cuda_sm121_gpu_parity --real-part16 "$TARGET"
```

Run the GPU test on a build host with sufficient free memory. It exercises the rank 0 shard using seeded activations. Serving this layout needs no on-disk conversion, repacking or cache files in the checkpoint tree. The public `.s16p` tooling supports a separate offline format.

## 3. Preflight

The [example topology](../scripts/cluster16.conf.example) uses logical hosts and documentation addresses. The commands below exercise the public preflight and packed-shard launch plan offline. Keep the actual topology configuration outside this repository.

```bash
python3 scripts/fleet_preflight.py --config scripts/cluster16.conf.example --offline-selftest
./scripts/cluster_start.sh --config scripts/cluster16.conf.example --backend direct --ep-size 8 --max-tree-nodes 24 --dense-mxfp8 --dry-run
```

Before deploying the read-only profile, check all 16 nodes.

| Check | Required evidence |
| :--- | :--- |
| Memory | Record `MemAvailable` on every rank. Budget the new allocations and maintain more than `10 GiB` per node throughout loading and serving. The public preflight’s clean-host check alone cannot establish runtime headroom. |
| Fabric | Verify 64 active ConnectX-7 HCAs, 200 GbE links, RoCEv2 GIDs, Ethernet MTU 1500 and `IBV_MTU_1024`. Confirm the switch and direct rail mapping for each rank. |
| Clock | Request the matched `2,200 MHz` cap. Sample actual SM clocks under load and report the observed range. Preserve existing cap services. |
| Thermal | Check `acpitz < 80 °C` before loading. Track the hottest rank during each workload and respect the `81.5 °C` hold threshold. |
| Files | Stage the same audited binary and library over the wired fabric. Verify input revisions, tokenizer availability and free space outside the checkpoint tree. |
| Isolation | Confirm the job owns its process IDs and HTTP port. Never stop unrelated workloads to satisfy a preflight check. |

## 4. Launch and verify the read-only profile

Start workers on ranks `1..15` and the coordinator on rank 0 through the deployment’s lifecycle scripts. The equivalent per-rank arguments below illustrate the `C=32`, `W<=24` profile. Set `RANK`, `CONFIG` and `BIN_DIR` for the local process. Export a single-line API key as `S16_KEY` on the launcher host before a real launch. The script sends it to rank 0 over SSH standard input. By default, rank 0 listens on `0.0.0.0:8199`. Connect directly to `http://<rank-0-host>:8199/v1` with the key as a bearer token. HTTP is unencrypted, so restrict access to trusted clients on the LAN. Use `--loopback-only` for local access.

For live qualification, set `S16_ENDPOINT=http://<rank-0-host>:8199` and export `S16_KEY` on the client. `scripts/qualify_spark16.py` also accepts `--endpoint`. Without either address override it assumes execution on Rank 0 itself.

```bash
args=(
  --lib "$BIN_DIR/libs16_fast.so" --cluster-conf "$CONFIG"
  --rank "$RANK" --world-size 16 --ep-size 8 --moe-tp-size 2
  --pack "$TARGET" --dspark-pack "$DRAFT" --tokenizer "$TARGET/tiktoken.model"
  --max-slots 32 --max-tree-nodes 24 --prefill-chunk 4800
  --gpc-clock-mhz 2200 --vrm-pace-c 81.5
)
if [[ "$RANK" == 0 ]]; then
  args+=(--host 0.0.0.0 --allow-remote-bind --port 8199 --http-threads 40 --api-key-env S16_KEY)
else
  args+=(--worker)
fi
"$BIN_DIR/s16-serve" "${args[@]}"
```

Both `pack_and_distribute.sh` and `cluster_start.sh` default to EP8/TP2
input shards. The launcher starts `max_slots + 8` HTTP worker threads
(40 for 32 slots). Generation requests reserve a worker after the headers
are parsed and before the body is read. Four workers remain outside the
generation limit. Headers and body share a 60-second read deadline.
Cancellation returns HTTP 503 with `request_cancelled` before response
headers or an SSE error with the same code on an open stream.

With the
[default in-memory conversion](architecture.md#two-stage-expert-shuffle),
look for `[moe] ep2_tp8 shuffle complete` and verify `ep_size=2` and
`moe_tp_size=8` in `/health`. Set `S16_MOE_EP1_TP16=1` for experimental EP1/TP16 or
`S16_MOE_EP2_TP8=0` for EP8/TP2. Q-A sharding defaults to 1. Use
`S16_MLA_QA_SHARD=0` to replicate Q-A. With `--dense-mxfp8` the target
head stays BF16 unless `S16_LMHEAD_BF16=0`. Protocol 11 encodes `RuntimeModes`
in 21 `uint32_t` words (20 voted controls + `valid`). All ranks must agree
and report valid settings. Restart the cluster after changes.

When the KV pool exceeds the DSA top-k limit, each production rank reserves
16 MiB for decode and fallback prefill scoring before the readiness vote.
The allocation reserve is at least 10 GiB. The runtime threshold is 2 GiB
below the reserve (8 GiB by default). Three consecutive fresh readings at
or below that threshold on any rank stop the cluster. A failed memory read
marks telemetry stale. Qualification still requires more than 10 GiB.

Admission reserves KV pages for the prompt and the bounded generation
window. Insufficient capacity returns HTTP 503. The C API accepts prepared
RGB8 HWC or normalized FP32 CHW images. HTTP clients can send encoded
images for the frontend to prepare. Image metadata, prepared pixels and
pending tree truncations must fit in one 5,240,960-byte control command.
An oversized submission returns HTTP 400 and leaves the pending trees intact.

`/health` returns HTTP 503 on an RDMA fault, fatal engine step or poisoned
Direct queue. Check `rdma_fault_code` and `engine_fault_code` before restarting.
The qualification runner checks `/metrics?format=json` after each concurrency
rung. It requires more than 10 GiB of available memory on every rank, a peak
VRM reading at or below 81.5 °C, and complete sensor data at most 15 seconds
old. Refreshing the HTTP metrics cache does not reset `sensor_age_ms`.

Direct shares a 320 MiB pinned-memory budget across graph caches. With the
default 10 GiB allocation floor, whole-pass capture requires more than
8 GiB plus 16 MiB available before recording and checks the actual graph
size before instantiation. If the precheck fails, decoding continues eagerly.
Startup and ordinary allocations retain the 10 GiB minimum.

By default each GPU stores three of the 24 MLA layers and exchanges absorbed queries and contexts with its switch-local owner. On bounded workloads, `--replicate-mla` on **all** ranks keeps the 24 layers local and runs attention on each rank’s six heads. This removes 48 transfers. Each additional token in the page pool costs 21 × 656 = 13,776 extra bytes per rank, or 1.68 GiB at `--kv-pool-tokens 131072`. Leave replication off for large pools unless the measured memory budget covers the extra pages and peak activation workspace with more than 10 GiB still available. The startup check includes the ownership setting.

`--max-tree-nodes` sets a capacity limit. Record actual tree sizes and accepted path lengths. Use `--max-tree-nodes 1` for a dedicated non-speculative configuration. Size the KV pool for the workload and measured memory headroom. The [architecture guide](architecture.md) gives per-slot and per-tree memory costs.

- Confirm all 16 ranks are healthy and report zero RDMA faults. Check the authenticated endpoint from a LAN client, including after a restart.
- Record first-token latency, generated token counts, cache hits, clock and temperature samples, memory minima and interface counter deltas. Keep credentials, prompts and model output out of receipts.
- Give each tenant a distinct `cache_salt` or disable prefix sharing with `--no-prefix-cache`. Unsalted requests share the radix prefix cache. Use unique tool call IDs within each session.
- At shutdown, signal only the tracked coordinator and workers for this deployment. Check that the processes have exited, then repeat the start and health checks. Leave unrelated processes and persistent system settings unchanged.

## 5. Wave 10.6 launch defaults

Set [distributed controls](wave10-pass-a.md#launch-controls) on the launcher so all 16 ranks agree at startup. Contiguous prefills run eagerly, including short prompts and warm suffixes. Decode and speculative verification can reuse whole-pass graphs through 256 rows.

| All ranks | Default | Behavior |
| --- | --- | --- |
| `S16_DSA_WAYS` | `auto` | For distributed prefill, request 8 ways through a score stride of 49,152 without a replica. Request 16 above that stride or with an active MLA replica. Override with `8` or `16`. |
| `S16_DSA_SCORER` | `q8` | Use the Q8 prefill scorer. Set `legacy` for the original scorer. |
| `S16_DSA_TOPK_MODE` | `radix11` | Use 11/11/10 radix selection for prefill Top-2048. Set `legacy` for byte-wise selection. |
| `S16_MLA_LONG_MODE` | `auto` | For eligible prefills of at least 256 rows, broadcast if the visible bound fits one packet. Capacity is `min(65,535, scratch_entries)`, where `scratch_entries` is the number of KV entries that fit in the available workspace. Above capacity use owner gather/scatter. Override with `owner` or `broadcast`. |
| `S16_MLA_REPLICA_TOKENS` | `32768` | Covered short prefills and decode can use a local mirror if memory permits. Set `0` to disable it. |
| `S16_MOE_W13_PREFETCH` | `1` | Prefetch W13 weights. Set `0` to disable. |
| `S16_MOE_W13_TILE` | `32` | Keep the 32-column panel. |
| `S16_KDA_ANCESTOR_MASKS` | `1` | Precompute ancestry masks during tree staging. Set `0` to disable. |
| `S16_REG_ROUTED_GATHER` | `0` | Stage routed-down gathers. |
| `S16_RS16_REGISTERED_SHARD_ELEMS` | `163840` | Bound the registered reduce-scatter shard in elements. |
| `S16_RS16_SWITCH_WAVE` | `auto` | Let the runtime select the switch wave. |

[Rank 0 settings](wave10-pass-b.md#rank-0-settings) apply to the scheduler and HTTP service. Tree caps count the root. The batch budgets and `--max-tree-nodes` remain ceilings.

| Rank 0 only | Default | Behavior |
| --- | --- | --- |
| `S16_DECODE_SLOT_CAP` | `auto` | Allow 24 nodes for one active slot, 12 for 2–3, 4 for 4–8, 3 for 9–16 and 2 for 17 or more. Values 1–24 override only the tiers from four slots onward. The launcher rejects `0` and invalid overrides. Direct engine initialization treats them as `auto`. |
| `S16_DECODE_EXACT_ROWS` | `1` | Consider every feasible verification width. Set `0` to restore multiple-of-eight selection above 32 rows. |
| `S16_DECODE_BUDGET_8` | `40` | Batch rows at 5–8 active slots. |
| `S16_DECODE_BUDGET_16` | `64` | Batch rows at 9–16 active slots. |
| `S16_DECODE_BUDGET_32` | `128` | Batch rows at 17–32 active slots. |
| `S16_PER_SLOT_LEXICAL_BYPASS` | `1` | Skip neural drafting independently for covered slots. Set `0` to require coverage of all slots. |
| `S16_PREFILL_FAIR_SCHED` | `1` | Favor short tails and age waiting requests. Set `0` for slot order. |
| `S16_SSE_PING_SECONDS` | `10` | Send heartbeats on idle streams. Set `0` to disable. |
| `S16_LOOP_GUARD` | `1` | Detect repeated tool calls, results and status text. Set `0` to disable. |
| `S16_ALLOW_EMPTY_THINK` | `0` | Set `1` to allow an immediate close of the thinking channel. By default, medium, high and max effort block the first close token when at least three output tokens are available and another legal token has a finite score. |
| `S16_TOOL_RESULT_LRU_MB` | `64` | Keep up to 4,096 plain tool results of at most 2 MiB each in memory. Set a total budget of 0–64 MiB. Zero disables storage and restoration. |
| `S16_PRESERVE_CLEARED_TOOL_RESULTS` | `1` | Set this or `CIS_PRESERVE_CLEARED_TOOL_RESULTS` to `0`, `false`, `no` or `off` (case insensitive) to disable storage and restoration. Either switch can disable the cache. |
| `S16_SYSTEM_MESSAGE_POLICY` | `chronological` | Keep later system updates in place or immediately after the tool exchange they interrupt. Set `fold` to move ordinary updates to the start. The launcher checks `S16_SYSTEM_MESSAGES` when the policy is unset and rejects empty or unknown values. A direct `s16-serve` launch also checks the alias when the policy is empty. |

When a client sends `[Old tool result content cleared]`, the server looks up
the original text and error flag by tool call ID and session before encoding
or counting tokens. A nonempty `cache_salt` takes priority. Otherwise the
server uses `metadata.user_id` or, if that is empty, a hash of the leading
system messages and first user prompt. Clients with identical openings can
share this fallback scope. Supply distinct salts for tenant isolation.

The cache accepts plain strings and single text blocks and skips multimodal
requests. A miss leaves the marker intact. For contexts larger than 32,768
tokens, the server also skips results that would leave less than 32,768
tokens of estimated headroom. It estimates one token per three text bytes
and charges each restoration against the same request budget. Smaller
contexts use the full configured limit. If the encoded prompt still reaches
the model limit after a restore, `/v1/messages` and `/v1/messages/count_tokens`
retry with the original markers. Check `tool_result_lru_hits_total`,
`tool_result_lru_stores_total` and `tool_result_lru_entries` at
`/metrics?format=json` or with the `s16_` prefix at `/metrics`.

Use `"no_prefix_cache": true` or `"cache_control": "no-cache"` in the request
body to skip both reading and writing tool results and prefix snapshots for
that request.

### Repeated tool calls and status updates

The loop guard checks generation requests to `/v1/messages`,
`/v1/chat/completions` and `/v1/responses`. Token counting and requests
with prefix caching disabled bypass the guard. A new user message starts a
fresh history. A successful file edit or a different successful Bash command
resets the tool counts. The server matches calls by name and canonical
arguments, then compares the returned text and error flags in call order.

| Tier | Any one of these conditions triggers the tier | Minimum presence / frequency penalties |
| --- | --- | --- |
| L1 | 2 identical call/result pairs, 3 identical calls, or 2 consecutive identical status updates | 0.45 / 0.35 |
| L2 | 3 identical call/result pairs, 4 identical calls, or 3 consecutive identical status updates | 0.60 / 0.45 |

Only the highest matching tier applies. Status text must be at least 48 bytes
after trimming. Each distinct ordinary token in the last 512 prompt tokens
counts once toward the penalties. The guard adds a notice only if the final
message is a tool result. L2 also changes automatic tool choice to `none`
for this generation. Explicit required or named tool choices stay in force.
Check `loop_guard_l1_total` and `loop_guard_l2_total` at `/metrics?format=json`
or use the `s16_` prefix at `/metrics`.

The reasoning cache holds 16,384 keys, enough for 8,192 assistant turns with
two keys each. `think_lru_stores_total` counts inserted or changed keys.
