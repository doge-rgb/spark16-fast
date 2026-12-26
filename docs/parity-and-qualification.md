# Parity Verification & Power-On Qualification Guide (`spark16-fast`)

This document defines the offline host verification matrix, the strict benchmark status taxonomy, and the power-on 16-Spark hardware qualification protocol for `spark16-fast`.

---

## 1. Strict Outcome & Status Semantics

Per repository rules and [`roofline-and-targets.md`](roofline-and-targets.md), outcome tags are mutually exclusive and never conflated:

| Status Tag | Exact Definition & Qualification Criteria |
| :--- | :--- |
| **`PASS`** | HTTP 200, non-empty XTML `<think>` reasoning trace (when `thinking=True`), exact expected answer/needle match, `0` RDMA fault latches, `MemAvailable >= 4.5 GiB`, and `max_vrm_acpitz_c <= 81.5 °C`. |
| **`partial`** | Request completed (HTTP 200) without crash, but failed an accuracy or cache invariant (e.g., wrong needle retrieved at 1M under `thinking=False` as in historical `Config C`, or `0` `cached_tokens` on warm Radix hit). |
| **`failed`** | Hard error, process abort, timeout, RDMA fault latch, VRM `85.5 °C` cutoff (as in unpaced `R6v4` @ `112,640` tok), or Turn-2+ empty `<think>` reasoning collapse. |
| **`unsafe`** | Workload completed, but violated an operational safety margin (`max_vrm_acpitz_c > 81.5 °C` hold threshold or `MemAvailable < 4.5 GiB` UMA safety floor). |
| **`not measured`** | Not yet executed on live 16-Spark hardware. **All live 16-Spark cluster performance numbers for `spark16-fast` (and SGLang concurrency `C >= 16` / `R6v5` 1M cold prefill) are currently `not measured (cluster powered off for cooling)`, and all `s16sim` targets for `spark16-fast` are labeled `model prediction (hindcast-checked vs SGLang R3/R6v4; uncalibrated end-to-end on spark16-fast)`.** |

### 1.1 Current Component-Level Verification Split (Cluster Powered Off)

| Subsystem / Files | Current Offline Verification Status | Hardware Power-On Gate |
| :--- | :--- | :--- |
| **Frozen C11/C++20 Headers & ABI v1** (`include/s16_*.{h,hpp}`) | **`host-compiled & unit/E2E tested on ARM64`** (`check-c-headers`, `test_headers_abi` + ASan/TSan) | Covered offline |
| **CPU Reference Oracle & `.s16p` Loader/Packer** (`src/cpu_ref/`, `src/pack/`, `pack/`) | **`host-compiled & unit/E2E tested on ARM64`** (`test_cpu_ref`, `test_pack` + ASan/UBSan) | [`../scripts/pack_and_distribute.sh`](../scripts/pack_and_distribute.sh) SHA-256 verify |
| **16-Rank `SimulatedK2K8Fabric` & Lockstep Engine** (`src/rdma/`, `src/engine/`) | **`host-compiled & unit/E2E tested on ARM64`** (16-thread out-of-order QP TSan + 1-rank vs 16-rank logit & Delta-Log KDA parity) | Stage 2–4 live 16-rank `IbverbsK2K8Fabric` parity |
| **`s16-serve` HTTP/SSE, XTML, BPE & JSON Grammar** (`front/`) | **`host-compiled & unit/E2E tested on ARM64`** (`test_xtml_tokenizer`, live TCP `dlopen(libs16_cpu)` 16-rank `test_http_e2e`) | Stage 3–5 HTTP qualification |
| **`s16sim` Simulator & Operational Scripts** (`sim/`, `scripts/`) | **`host-compiled & unit/E2E tested on ARM64`** (`make test-sim`, SGLang `R3`/`R6v4`/`R6v2` hindcast `< 4.5%` error, `--offline-selftest`) | Stage 5 measured vs predicted calibration |
| **GB10 `sm_121a` CUDA/PTX Kernels** (`kernels/*.cu`, `src/cuda_runtime/*.cu`) | **`host C++ syntax-checked & lane-emulated; nvcc sm_121a cubin uncompiled / not verified on hardware (cluster powered off)`** | **Stage 0:** [`../scripts/bringup_sm121_kernels.sh`](../scripts/bringup_sm121_kernels.sh) |
| **Linux `rdma-core 50.0` ConnectX-7 Hardware QPs** (`#ifdef S16_HAS_IBVERBS` in `src/rdma/`) | **`host C++ syntax-checked & lane-emulated; nvcc sm_121a cubin uncompiled / not verified on hardware (cluster powered off)`** | **Stage 1:** [`../scripts/fleet_preflight.py`](../scripts/fleet_preflight.py) & QP handshake |

### 1.2 `s16sim` SGLang Hindcast Calibration Check (`python3 -m sim.s16sim.cli hindcast`)

Before projecting `spark16-fast` targets, `s16sim` hindcasts measured 16-node SGLang Spark16 baselines using the identical GB10 DRAM (`245 GB/s`), Tensor Core (`107.06` / `214.00 TFLOPS`), and $K_2 \square K_8$ Verbs collective formulas configured with SGLang's 442 serialized barriers/step, split CUDA Graphs, and 16-way redundant `c2048` prefill:

| SGLang Profile | Measured Workload on Spark16 | Measured Receipt | `s16sim` Hindcast | Relative Error |
| :--- | :--- | ---: | ---: | ---: |
| **`R3` (`2026-12-24`)** | `C=1` non-speculative `M=1` target step latency | **`79.96 ms/step`** | `80.10 ms/step` | `0.18%` |
| **`R6v4` (`2026-12-26`)** | `C=1` `DSpark8` `M=8` verify + 7-step split-graph draft | **`126.33 ms/step`** | `130.66 ms/step` | `3.43%` |
| **`R6v4` (`2026-12-26`)** | `C=1` `DSpark8` decode throughput (`accept_len = 3.514`) | **`28.15 tok/s`** | `26.89 tok/s` | `4.46%` |
| **`R6v2` (`2026-12-25`)** | `65K` (`65,534`-tok) replicated-`TP=16` cold switch RDMA | **`16.50 TB`** | `16.41 TB` | `0.53%` |
| **`R6v2` (`2026-12-25`)** | `65K` (`65,534`-tok) replicated-`TP=16` cold prefill speed | **`660.87 tok/s`** | `669.56 tok/s` | `1.31%` |

---

## 2. Offline Host Verification Matrix (macOS & Linux CI, Zero GPU/NIC Needed)

Every subsystem in `spark16-fast` is verified deterministically offline before power-on:

| Test Target / Command | Scope & Invariants Verified |
| :--- | :--- |
| `make check-c-headers test-abi` | Pure C11 header syntax + exact byte-size/alignment `static_assert` locks across all ABI v1, `.s16p`, wire, ring, and KV structs. |
| `tests/test_cpu_ref.cpp` | 0-ULP MXFP8×MXFP4 `m16n8k32` dot/GEMM, `SfAtom32x4` swizzle, Hybrid 1b/2b scales, `AttnResidual` mix-before-snapshot, `SiTU(4,25)`, KDA recurrent vs `chunk_kda` WY (`< 1e-4`), Strict-NoPE DSA + Sparse-MLA, unbiased `noaux_tc` Top-16 MoE, `DSpark`, and `MoonViT3d`. |
| `tests/test_pack.cpp` | `.s16p` (`S16PACK1`) 64 KiB `O_DIRECT` alignment, 16-thread SHA-256 verification, `spark-00` root disk guard, and SafeTensors packer roundtrip. |
| `tests/test_rdma_k2k8.cpp` & `tests/test_collectives_16.cpp` | 16-rank × 4-HCA (`256` QP channels) out-of-order multi-QP `SimulatedK2K8Fabric` under **TSan (`-fsanitize=thread`)**, 0-ULP `AR16`/`RS16`/`PAIR_AG16`, 7-phase $K_8$ XOR schedule, `0` cross-island `OwnerCache` bytes, and rail-drop timeout latch. |
| `tests/test_engine_16rank.cpp` & `tests/test_spec_tree.cpp` | **`run_1rank_vs_16rank_parity_check`**: 16 concurrent rank threads match 1-rank golden CPU oracle logit-by-logit; **Delta-Log Replay KDA** matches in-flight tree verify state bit-for-bit; `Tree-DSpark + SAM + PLD` greedy sequence matches `W=1`; `HybridRadixPrefixCache` co-restores MLA KV + BF16 KDA state identically to cold prefill. |
| `python3 tools/audit_sm121_kernels.py` & `tests/test_cuda_host_launchers.cpp` | Static SASS/PTX & host-emulated tile audit: `0` `tcgen05`/`TMEM`, every `__shared__` struct `<= 101,376 B` (`99 KiB`), `0` GPU NIC MMIO doorbells, exact `m16n8k32` lane/scale mapping. |
| `tests/test_xtml_tokenizer.cpp` & `tests/test_http_e2e.cpp` | Exact K3.1 XTML grammar (`163586..163589`), `MarkedText` anti-injection BPE, Turn-2+ SHA-256 `<think>` LRU, `</think>`-deferred JSON Schema grammar, and live TCP HTTP/SSE $\to$ `dlopen(libs16_cpu)` 16-rank E2E streaming. |
| `python3 tests/test_sim_and_docs.py` (`make test-sim`) | `s16sim` physics invariants, `fleet_preflight.py --offline-selftest`, `qualify_spark16.py --offline-selftest`, `cluster_start.sh --dry-run`, Markdown link/anchor integrity across `README.md` & `docs/*.md`, `not measured` compliance, and zero private IPs/hostnames/secrets. |

---

## 3. Power-On 16-Spark Qualification Protocol

Once the 16-Spark cluster (`spark-00 .. spark-15`) is powered back on after cooling, execute the five-stage qualification sequence below in order. Only after all five stages achieve `PASS` should `not measured` target rows be updated with measured receipts naming the exact model revision, binary commit, profile, workload, and measurement boundary.

```mermaid
flowchart TD
    S0["Stage 0: bringup_sm121_kernels.sh (nvcc sm_121a cubin compile, ptxas 0-spill & <=99 KiB SMEM audit, GPU-vs-cpu_ref parity)"]
    S1["Stage 1: fleet_preflight.py (64/64 HCAs 200GbE RoCEv2, MemAvailable >= 110 GiB, 2200 MHz, acpitz < 80 C)"]
    S2["Stage 2: tools/verify_sglang_parity.py (Layer-by-Layer L0..L92 & Final Logit Parity vs DERISKED-v2 Golden)"]
    S3["Stage 3: qualify_spark16.py --suite quality4 (4/4 DERISKED-v2 Quality Gate + Turn-2+ Think LRU)"]
    S4["Stage 4: qualify_spark16.py --suite needle1m (8K, 32K, 65K, 256K, 1,048,576 Cold & Warm Radix+KDA Needle)"]
    S5["Stage 5: qualify_spark16.py --suite sweep & thermal (C=1..256 Sweep, Matched C=8 vs R6v4, 61.5 GB RDMA, acpitz <= 81.5 C)"]

    S0 --> S1 --> S2 --> S3 --> S4 --> S5
```

### Stage-by-Stage Acceptance Thresholds

0. **Stage 0 — Native `sm_121a` Cubin Compilation, `ptxas` Audit & Per-Kernel Parity ([`../scripts/bringup_sm121_kernels.sh`](../scripts/bringup_sm121_kernels.sh)):**
   ```bash
   ./scripts/bringup_sm121_kernels.sh
   ```
   Compiles `build/libs16_fast.so` with `nvcc -gencode arch=compute_121a,code=sm_121a -Xptxas=-v,--warn-on-spills`, fails closed on any register spill (`0` spill stores/loads, `0` stack frame), any kernel exceeding `101,376 B` (`99.0 KiB`) SMEM or `255` registers, or any `tcgen05`/`tmem` SASS instruction, and verifies GPU-vs-`s16::cpu_ref` parity across every kernel family before multi-node launch.
1. **Stage 1 — Hardware & Fabric Preflight:**
   ```bash
   python3 scripts/fleet_preflight.py --config scripts/cluster16.conf.example --json
   ```
   Must report `passed: true` across all 16 ranks (`0..15`) and `topo_fnv1a64: "0x2921d416edba08a4"`.
2. **Stage 2 — Layer-by-Layer Real-Weight Numerical Parity (`s16-parity-harness` & `verify_sglang_parity.py`):**
   ```bash
   ./build/s16-parity-harness --dlopen build/libs16_fast.so --pack /srv/models/kimi-k31-s16p/rank00.s16p --dump-dir /tmp/s16_cand_dump
   python3 tools/verify_sglang_parity.py --cand-dir /tmp/s16_cand_dump --ref-dir /srv/models/sglang_ref_dump
   ```
   - **Synthetic Harness Selftest vs. Real-Weight Qualification:** Offline `python3 tools/verify_sglang_parity.py --selftest` uses **synthetic data solely to validate the comparison harness and fail-closed diff machinery**; it is never treated as real-weight checkpoint qualification.
   - **Pre-Committed Real-Weight Power-On Pass Thresholds (Locked Before Cluster Boot):** Compares `layer_XX_attn.bin`, `layer_XX_ffn.bin`, and `final_logits.bin` across `L0..L92` (including back-to-back MLA layers `L91` & `L92`) against golden `DERISKED-v2` reference dumps under default lossless `BF16` Dense + `MXFP4` Routed precision, enforcing all four locked thresholds:
     1. Per-layer hidden activations (`L0..L92`): **`cosine_sim >= 0.9990`**
     2. Final output logits (`final_logits.bin`): **`cosine_sim >= 0.9995`**
     3. Maximum absolute logit difference (lossless BF16 + MXFP4): **`max_abs_logit_diff <= 0.15`**
     4. Greedy token-level top-1 agreement across the 4-case qualification suite: **`top1_agreement >= 99.0%`** (`0.990`).
3. **Stage 3 — `4/4` `DERISKED-v2` Quality Gate:**
   ```bash
   python3 scripts/qualify_spark16.py --endpoint http://127.0.0.1:8199 --suite quality4
   ```
   Must pass `4/4` (`python_codegen`, `math_reasoning`, `multi_turn_tools` with non-empty Turn-2+ `reasoning_content`, and `chinese_qa`). Mandatory for default lossless BF16 and required as a hard gate before enabling opt-in `--dense-mxfp8`.
4. **Stage 4 — `8K .. 1M` Cold & Warm Needle-in-a-Haystack + Switch RDMA Audit:**
   ```bash
   python3 scripts/qualify_spark16.py --endpoint http://127.0.0.1:8199 --suite needle1m
   ```
   Must achieve exact passkey retrieval (`PASS`, zero `partial` mismatches) on both cold (`cache_salt`) and warm (`cached_tokens > 0`) phases across `8K, 32K, 65K, 256K, 1,048,576` tokens, with `65K` cold `/metrics` `rdma_bytes_tx_total` within `<= 75 GB/node` (confirming the `~268×` reduction vs SGLang `R6v2` `16.50 TB`).
5. **Stage 5 — Matched `C=8` & `C=1..256` Concurrency Sweep + VRM Thermal Audit:**
   ```bash
   python3 scripts/qualify_spark16.py --endpoint http://127.0.0.1:8199 --suite sweep
   python3 scripts/qualify_spark16.py --endpoint http://127.0.0.1:8199 --suite thermal
   ```
   Records matched-concurrency `C=1, 4, 8` speedups against `R6v4` (`28.15`, `45.95`, `49.89 tok/s`), high-batch `C=64..256` ridge throughput (`<= 4,100` tok/slot KV budget at `C=256`), `uma_available_bytes >= 4.5 GiB`, `max_vrm_acpitz_c <= 81.5 °C`, and `rdma_fault_code == 0`.
