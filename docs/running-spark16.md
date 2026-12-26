# Building and running spark16-fast on 16 GB10 nodes

**2026-12-26 · Live qualification is underway.** The CUDA 13.0.88 `sm_121a` build passed the binary audit and GPU parity tests, including rank 0’s layer 1 with real weights at `M=1, 8, 24`. See [qualification criteria](parity-and-qualification.md) for the separate 93-layer, quality and performance checks.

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

Build once on the rank 0 GB10 host (`spark-07`) with driver `580.196.07`. Pin both `nvcc` and the CUDA binary tools to the 13.0 installation, even when a different driver or toolkit is installed on another rank. The compiler version must report `V13.0.88`. The Makefile targets `compute_121a` and `sm_121a` and links `libibverbs` when the development headers are present. No `libnuma` development package is required.

```bash
export PATH="/usr/local/cuda-13.0/bin:$PATH"
export NVCC=/usr/local/cuda-13.0/bin/nvcc
"$NVCC" --version
make lib-cuda build/s16-serve s16-parity-harness s16-pack-local build/test_cuda_sm121_gpu_parity
python3 tools/audit_sm121_kernels.py --selftest --binary build/libs16_fast.so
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
./build/test_cuda_sm121_gpu_parity --real-part16 "$TARGET"
```

Run the GPU test on a build host with sufficient free memory. It exercises the rank 0 shard using seeded activations. Serving this layout needs no on-disk conversion, repacking or cache files in the checkpoint tree. The public `.s16p` tooling supports a separate offline format.

## 3. Preflight

The [example topology](../scripts/cluster16.conf.example) uses logical hosts and documentation addresses. The commands below exercise the public preflight and packed-shard launch plan offline. Keep the actual topology configuration outside this repository.

```bash
python3 scripts/fleet_preflight.py --config scripts/cluster16.conf.example --offline-selftest
./scripts/cluster_start.sh --config scripts/cluster16.conf.example --ep-size 8 --max-tree-nodes 16 --dry-run
```

Before deploying the read-only profile, check all 16 nodes.

| Check | Required evidence |
| :--- | :--- |
| Memory | Record `MemAvailable` on every rank. Budget the new allocations and maintain at least `8 GiB` per node throughout loading and serving. The public preflight’s clean-host check alone cannot establish runtime headroom. |
| Fabric | Verify 64 active ConnectX-7 HCAs, 200 GbE links, RoCEv2 GIDs, Ethernet MTU 1500 and `IBV_MTU_1024`. Confirm the switch and direct rail mapping for each rank. |
| Clock | Request the matched `2,200 MHz` cap. Sample actual SM clocks under load and report the observed range. Preserve existing cap services. |
| Thermal | Check `acpitz < 80 °C` before loading. Track the hottest rank during each workload and respect the `81.5 °C` hold threshold. |
| Files | Stage the same audited binary and library over the wired fabric. Verify input revisions, tokenizer availability and free space outside the checkpoint tree. |
| Isolation | Confirm the job owns its process IDs and loopback port. Never stop unrelated workloads to satisfy a preflight check. |

## 4. Launch and verify the read-only profile

Start workers on ranks `1..15` and the coordinator on rank 0 through the deployment’s lifecycle scripts. The equivalent per-rank arguments below illustrate the `C=64`, `W<=16` profile. Set `RANK`, `CONFIG` and `BIN_DIR` for the local process. Supply the coordinator’s credential at runtime through the named environment variable.

```bash
args=(
  --lib "$BIN_DIR/libs16_fast.so" --cluster-conf "$CONFIG"
  --rank "$RANK" --world-size 16 --ep-size 8 --moe-tp-size 2
  --pack "$TARGET" --dspark-pack "$DRAFT" --tokenizer "$TARGET/tiktoken.model"
  --max-slots 64 --max-tree-nodes 16 --prefill-chunk 2048
  --gpc-clock-mhz 2200 --vrm-pace-c 81.5
)
if [[ "$RANK" == 0 ]]; then
  args+=(--host 127.0.0.1 --port 8199 --api-key-env S16_ENDPOINT_KEY)
else
  args+=(--worker)
fi
"$BIN_DIR/s16-serve" "${args[@]}"
```

By default each GPU stores three of the 24 MLA layers and exchanges absorbed queries and contexts with its switch-local owner. On bounded workloads, `--replicate-mla` on **all** ranks keeps the 24 layers local and runs attention on each rank’s six heads. This removes 48 transfers. Each additional token in the page pool costs 21 × 656 = 13,776 extra bytes per rank, or 1.68 GiB at `--kv-pool-tokens 131072`. Leave replication off for large pools unless the measured memory budget covers the extra pages and peak activation workspace with at least 8 GiB still available. The startup check includes the ownership setting.

`--max-tree-nodes` sets a capacity limit. Record actual tree sizes and accepted path lengths. Use `--max-tree-nodes 1` for a dedicated non-speculative configuration. Size the KV pool for the workload and measured memory headroom. The [architecture guide](architecture.md) gives per-slot and per-tree memory costs.

- Confirm all 16 ranks are healthy and report zero RDMA faults. Check the authenticated loopback endpoint through the local tunnel, including after a restart.
- Record first-token latency, generated token counts, cache hits, clock and temperature samples, memory minima and interface counter deltas. Keep credentials, prompts and model output out of receipts.
- Isolate tenants with a per-tenant `cache_salt` or disable prefix sharing with `--no-prefix-cache`. Keep HTTP bound to loopback.
- At shutdown, signal only the tracked coordinator and workers for this deployment. Check that the processes and tunnel have exited, then repeat the start and health checks. Leave unrelated processes and persistent system settings unchanged.
