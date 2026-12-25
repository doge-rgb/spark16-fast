# Cluster Operations & Deployment Runbook (`spark16-fast`)

This runbook covers building, packing `.s16p` weight shards, running the fail-closed pre-launch audit, starting/stopping the 16-Spark cluster (`spark-00 .. spark-15`), and enforcing UMA, storage, and VRM thermal guardrails.

> [!IMPORTANT]
> **Zero-Daemon Operational Policy:** Per [`proven-ops-lessons.md`](proven-ops-lessons.md), `spark16-fast` installs **zero** persistent background daemons, systemd timers, page-cache drop loops, OOM killers, swap mutators, or route reconcilers. Every operational script in [`../scripts/`](../scripts/cluster16.conf.example) is a clean, bounded one-shot lifecycle or audit command.

---

## 1. Host & GB10 (`sm_121a`) Build Targets

### 1.1 macOS / Linux Host CPU Build (Zero GPU or NIC Hardware Required)
```bash
# Verify C11 compatibility, ABI struct sizes, CPU reference oracle, 16-rank simulated fabric & docs
make test-all

# Run AddressSanitizer/UBSan and ThreadSanitizer (16-rank out-of-order RDMA race checks)
make test-asan
make test-tsan

# Build host CPU reference shared library (build/libs16_cpu.{dylib,so}) & s16-serve HTTP binary
make lib-cpu build/s16-serve
```

### 1.2 Ubuntu 24.04 ARM64 GB10 (`sm_121a`) Power-On Bring-Up & Production Build
While the cluster is powered off for cooling, `.cu` `sm_121a` kernels are host C++ syntax-checked and lane-emulated (`nvcc sm_121a cubin uncompiled / not verified on hardware (cluster powered off)`). On power-on (kernel `7.0.0-1027-nvidia`, NVIDIA open driver `580.196.07` / `595.91.07`, CUDA `13.0.88+`, ConnectX-7 FW `28.50.1002`, `rdma-core 50.0`), run [`../scripts/bringup_sm121_kernels.sh`](../scripts/bringup_sm121_kernels.sh) first to compile `libs16_fast.so`, enforce `0` register spills and `<= 101,376 B` (`99.0 KiB`) SMEM via `ptxas -v`, audit SASS with `cuobjdump`, and pass per-kernel GPU-vs-`s16::cpu_ref` parity:
```bash
# Dry-run check on macOS/CI
./scripts/bringup_sm121_kernels.sh --dry-run

# Live GB10 power-on cubin compile, ptxas/SASS audit & per-kernel parity gate
./scripts/bringup_sm121_kernels.sh
make build/s16-serve
```

---

## 2. Offline `.s16p` Weight Packing & `spark-00` Root Disk Guard

Convert `Blackfrost-Research/Kimi-K3.1-Pro-DERISKED-v2` (`85018f0b8b8724ae033e283a58e4562b7b6e2584`) and `Inferact/Kimi-K3.1-Pro-DSpark` (`50f5a10c9385fb9a225c534dda8f7a1f5ae87110`) into 16 pre-sharded, `SfAtom32x4`-swizzled `.s16p` packs (`~90.88 GiB` target + `0.28 GiB` drafter per rank):

```bash
# Preview the 16-node packing plan and root-filesystem free-space guards without SSH
./scripts/pack_and_distribute.sh --config scripts/cluster16.conf.example --dry-run

# Execute packing directly onto /srv/models NVMe across spark-00..spark-15
./scripts/pack_and_distribute.sh \
  --config scripts/cluster16.conf.example \
  --model-dir /srv/models/Kimi-K3.1-Pro-DERISKED-v2 \
  --dspark-dir /srv/models/Kimi-K3.1-Pro-DSpark \
  --out-dir /srv/models/kimi-k31-s16p \
  --ep-size 16
```

> [!CAUTION]
> **`spark-00` `24.4 GiB` Root Filesystem Guardrail (`S16_SPARK00_FREE_ROOT_GUARD_BYTES = 16 GiB`):** `spark-00` (Rank 15) has `~24.4 GiB` free on `/` because pre-staged artifacts reside on its NVMe. [`../scripts/pack_and_distribute.sh`](../scripts/pack_and_distribute.sh) rejects `/tmp`, `/var/tmp`, or `/` output paths, sets `TMPDIR` inside `/srv/models`, and aborts if `df -Pk /` reports `< 16 GiB` free.

---

## 3. One-Shot Fail-Closed Preflight Audit (`fleet_preflight.py`)

Before launching `s16-serve`, [`../scripts/fleet_preflight.py`](../scripts/fleet_preflight.py) audits all 16 nodes in parallel and fails closed if any check deviates:

```bash
# Offline macOS/CI verification (tests 16/16 healthy nodes + 10 injected fault rejections)
python3 scripts/fleet_preflight.py --config scripts/cluster16.conf.example --offline-selftest

# Live 16-node cluster audit over SSH
python3 scripts/fleet_preflight.py --config scripts/cluster16.conf.example
```

| Preflight Check | Mandatory Threshold | Failure Prevented |
| :--- | :--- | :--- |
| **Kernel & KHO Carveout** | `7.0.0-1027+` or `kho=off` (`MemTotal >= 121.0 GiB`) | Prevents `7.0.0-1019` KHO `7–9 GiB` silent RAM reservation |
| **Pre-Launch `MemAvailable`** | **`>= 110.0 GiB`** on all 16 nodes | Preserves `>= 4.5–8.0 GiB` OS/UMA safety floor at `1.05M` KV + `C=256` |
| **`vm.watermark_boost_factor`** | **`0`** | Prevents spurious Linux `kswapd` reclaim stalls on unified memory |
| **64/64 ConnectX-7 HCAs** | `4: ACTIVE`, **`200000Mb/s Full`**, `carrier=1` | Blocks degraded 7-lane bridge (`9.38×` hotspot, `-27.8%` `AR16`) |
| **RoCEv2 GID & Port Mapping** | `gid_attrs/types/3 == "RoCE v2"`, exact `198.18.*` CIDR | Catches misrouted `P1=Switch, P0=Direct` on `spark-06, 08, 09, 10` |
| **Bridge & QP MTU** | Ethernet MTU **`1500`** (`IBV_MTU_1024`) | Prevents silent `> 1500 B` jumbo-frame drops on `CRS804` bridges |
| **GB10 GPC Clock Cap** | **`2,200 MHz`** (`nvidia-smi -lgc 2200,2200`) | Eliminates multi-rank straggler jitter & VRM $I^2 R$ power spikes |
| **Pre-Launch VRM `acpitz`** | **`< 80.0 °C`** | Guarantees thermal margin below `81.5 °C` hold & `85.5 °C` trip |
| **Root Disk Free Space** | **`>= 16.0 GiB`** on `/` | Protects `spark-00` root partition from exhaustion |

---

## 4. Cluster Launch, VRM Pacing, Security & Clean Shutdown

### 4.1 Starting the 16-Node Cluster (`cluster_start.sh`)
[`../scripts/cluster_start.sh`](../scripts/cluster_start.sh) executes `fleet_preflight.py`, starts Workers `1..15` (`--worker`, zero HTTP ports), and starts Coordinator Rank 0 (`spark-07`) bound strictly to `127.0.0.1:8199`:

```bash
# Dry-run verification (runs preflight offline-selftest and prints all 16 launch commands)
./scripts/cluster_start.sh --config scripts/cluster16.conf.example --dry-run

# Production launch (Default Lossless BF16 Dense + MXFP4 Routed, C=64 slots, W=24 Tree-DSpark)
./scripts/cluster_start.sh \
  --config scripts/cluster16.conf.example \
  --pack-dir /srv/models/kimi-k31-s16p \
  --max-slots 64 \
  --max-tree-nodes 24 \
  --apply-gpc-cap

# High-batch ridge configuration (C=256 slots, <= 4,100 mean KV tokens/slot in 1.05M KV pool)
./scripts/cluster_start.sh --config scripts/cluster16.conf.example --max-slots 256 --max-tree-nodes 8
```

*(Note: `--dense-mxfp8` is OFF by default. Enabling `--dense-mxfp8` prints an explicit lossy-mode warning and must pass [`../scripts/qualify_spark16.py`](../scripts/qualify_spark16.py) `--suite quality4` before serving traffic.)*

### 4.2 Closed-Loop VRM `acpitz` Thermal Pacing (`ThermalPaceState`)
During long `SP=16 + EP=16` cold prefills (`65K .. 1M` tokens), Rank 0 aggregates cluster-worst motherboard VRM `acpitz` telemetry every chunk over the wired RDMA control ring (`CMD_THERMAL_PACE_SYNC`):
- **`< 78.0 °C` (`kNominal`):** `0 ms` pause, full `4,096`-token chunks.
- **`78.0 .. 81.5 °C` (`kProportionalPace`):** Linear `10 .. 40 ms` inter-chunk pause, `2,048 / 1,024`-token chunks.
- **`>= 81.5 °C` (`kCooldownHold`):** Holds prefill chunks (`100 ms` steps) until `acpitz <= 79.5 °C` hysteresis resume (`>= 4.0 °C` below the `85.5 °C` hardware cutoff).
- **`>= 84.5 °C` (`kEmergencyAbort`):** Immediately aborts prefill with `S16_ERR_THERMAL_TRIP`.

### 4.3 Multi-Tenant Prefix-Cache Isolation & Localhost Binding
- **Localhost Default:** Rank 0 binds `127.0.0.1:8199`. Expose via an authenticated local tunnel or reverse proxy rather than `--allow-remote-bind` on untrusted networks.
- **Tenant Isolation:** When serving multiple tenants on one engine, pass a cryptographic per-tenant `cache_salt` on every request (or disable prefix sharing via `S16_REQ_FLAG_NO_PREFIX_CACHE` / `--no-prefix-cache`) so tenants never share or probe `HybridRadixPrefixCache` blocks.

### 4.4 Clean Teardown (`cluster_stop.sh`)
```bash
./scripts/cluster_stop.sh --config scripts/cluster16.conf.example
```
Signals Rank 0 (`spark-07`) with `SIGTERM` first so it broadcasts `CMD_SHUTDOWN` over the 2-hop wired RDMA ring, allowing all 16 ranks to destroy Verbs objects in strict reverse dependency order (`qp -> mr -> cq -> parent_pd -> td -> base_pd -> ctx`) without `mlx5` `EBUSY` leaks.
