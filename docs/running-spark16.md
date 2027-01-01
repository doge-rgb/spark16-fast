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
  args+=(--host 0.0.0.0 --allow-remote-bind --port 8199 --http-threads 34 --api-key-env S16_KEY)
else
  args+=(--worker)
fi
"$BIN_DIR/s16-serve" "${args[@]}"
```

Both `pack_and_distribute.sh` and `cluster_start.sh` default to EP8/TP2
input shards. The launcher assigns two more HTTP threads than active slots
so health checks can run at capacity. With the
[default in-memory conversion](architecture.md#two-stage-expert-shuffle),
look for `[moe] ep2_tp8 shuffle complete` and verify `ep_size=2` and
`moe_tp_size=8` in `/health`. Set `S16_MOE_EP1_TP16=1` for experimental EP1/TP16 or
`S16_MOE_EP2_TP8=0` for EP8/TP2. Q-A sharding defaults to 1. Use
`S16_MLA_QA_SHARD=0` to replicate Q-A. With `--dense-mxfp8` the target
head stays BF16 unless `S16_LMHEAD_BF16=0`. Run protocol revision 10 and
the same settings on all ranks. Restart the cluster after changes.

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

By default each GPU stores three of the 24 MLA layers and exchanges absorbed queries and contexts with its switch-local owner. On bounded workloads, `--replicate-mla` on **all** ranks keeps the 24 layers local and runs attention on each rank’s six heads. This removes 48 transfers. Each additional token in the page pool costs 21 × 656 = 13,776 extra bytes per rank, or 1.68 GiB at `--kv-pool-tokens 131072`. Leave replication off for large pools unless the measured memory budget covers the extra pages and peak activation workspace with more than 10 GiB still available. The startup check includes the ownership setting.

`--max-tree-nodes` sets a capacity limit. Record actual tree sizes and accepted path lengths. Use `--max-tree-nodes 1` for a dedicated non-speculative configuration. Size the KV pool for the workload and measured memory headroom. The [architecture guide](architecture.md) gives per-slot and per-tree memory costs.

- Confirm all 16 ranks are healthy and report zero RDMA faults. Check the authenticated endpoint from a LAN client, including after a restart.
- Record first-token latency, generated token counts, cache hits, clock and temperature samples, memory minima and interface counter deltas. Keep credentials, prompts and model output out of receipts.
- Isolate tenants with a per-tenant `cache_salt` or disable prefix sharing with `--no-prefix-cache`.
- At shutdown, signal only the tracked coordinator and workers for this deployment. Check that the processes have exited, then repeat the start and health checks. Leave unrelated processes and persistent system settings unchanged.
