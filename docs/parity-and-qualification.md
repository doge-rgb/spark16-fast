# Parity verification and 16-Spark qualification

**2026-12-26 · Live qualification is underway** on `spark-00` through `spark-15`. The `sm_121a` build with CUDA 13.0.88 passed the binary audit and GPU parity tests. The real-weight check passed at `M=1, 8, 24` for rank 0's layer 1. It uses seeded BF16 activations and reads `dense-n01.safetensors` and `exp-n01-r00.safetensors` from the `part16` checkpoint. KDA, latent MoE, routed up-projection and shared-expert outputs each met the `0.9995` cosine threshold against `s16::cpu_ref`.

This check covers a single rank and layer. The 93-layer comparison against SGLang, the four end-to-end quality cases and matched serving benchmarks each need their own results. See [the benchmark ledger](roofline-and-targets.md) for workload boundaries and [the build instructions](running-spark16.md) for the pinned toolchain and model revisions.

---

## 1. Strict Outcome & Status Semantics

Use one outcome per workload. Record the code revision, checkpoint revisions, precision, tree limit, actual batch sizes, cache state and measurement interval. Keep only aggregate diagnostics and exclude credentials, prompts, responses and token sequences.

| Outcome | Interpretation |
| :--- | :--- |
| **`PASS`** | The specific test met its acceptance criteria. For serving this includes HTTP 200, expected visible results, completed reasoning when enabled, zero RDMA faults, `MemAvailable > 10 GiB` on each node and peak `acpitz <= 81.5 °C`. |
| **`partial`** | A completed request missed an accuracy or cache requirement, such as a missing needle or zero cached tokens on a warm run. |
| **`failed`** | An error, timeout, RDMA fault or invalid output prevented qualification. A length-limited response with zero visible tokens fails the quality gate. |
| **`unsafe`** | A memory or temperature limit was violated. Stop the run and record the observed minimum headroom and peak temperature. |
| **`not measured`** | No result exists for this workload and configuration. The simulator label is `model prediction (hindcast-checked vs SGLang R3/R6v4; uncalibrated end-to-end on spark16-fast)`. |

### 1.1 Component evidence

| Component | Evidence | Scope |
| :--- | :--- | :--- |
| C ABI, CPU oracle, packer, simulated fabric and HTTP frontend | `host-compiled & unit/E2E tested on ARM64` | See the host matrix below for synthetic and loopback coverage. |
| GB10 kernels and runtime | CUDA 13.0.88 `sm_121a` audit and GPU parity passed | Includes the rank-local layer 1 check above. Repeat after rebuilding. |
| ConnectX-7 fabric | The initial 16-rank run reported zero RDMA faults | Check all four HCAs on each node and compare counter deltas for every new workload. |
| `s16sim` | Historical SGLang comparison below | Estimates guide capacity planning. Benchmark the live engine separately. |

### 1.2 `s16sim` SGLang Hindcast Calibration Check (`python3 -m sim.s16sim.cli hindcast`)

The simulator reconstructs historical SGLang runs using the same GB10 bandwidth and compute assumptions as its predictions. It models 442 serialized barriers per step, split CUDA Graphs and replicated 2,048-token prefill chunks for SGLang.

| SGLang Profile | Measured Workload on Spark16 | Measured Receipt | `s16sim` Hindcast | Relative Error |
| :--- | :--- | ---: | ---: | ---: |
| **`R6v4` (`2026-12-26`)** | `C=1` `DSpark8` `M=8` verify + 7-step split-graph draft | **`126.33 ms/step`** | `130.66 ms/step` | `3.43%` |
| **`R6v4` (`2026-12-26`)** | `C=1` `DSpark8` decode throughput (`accept_len = 3.514`) | **`28.15 tok/s`** | `26.89 tok/s` | `4.46%` |
| **`R6v2` (`2026-12-25`)** | `65K` (`65,534`-tok) replicated-`TP=16` cold switch RDMA | **`16.50 TB`** | `16.41 TB` | `0.53%` |
| **`R6v2` (`2026-12-25`)** | `65K` (`65,534`-tok) replicated-`TP=16` cold prefill speed | **`660.87 tok/s`** | `669.56 tok/s` | `1.31%` |
| **`R3` (`2026-12-24`)** | `C=1` non-speculative `M=1` target step latency | **`79.96 ms/step`** | `80.10 ms/step` | `0.18%` |

---

## 2. Offline Host Verification Matrix (macOS & Linux CI, Zero GPU/NIC Needed)

Run `make test-all` on the host. The offline tests cover the following invariants.

| Test Target / Command | Scope & Invariants Verified |
| :--- | :--- |
| `make check-c-headers test-abi` | Pure C11 header syntax + exact byte-size/alignment `static_assert` locks across all ABI v1, `.s16p`, wire, ring, and KV structs. |
| `tests/test_cpu_ref.cpp` | 0-ULP MXFP8×MXFP4 `m16n8k32` dot/GEMM, `SfAtom32x4` swizzle, Hybrid 1b/2b scales, `AttnResidual` mix-before-snapshot, `SiTU(4,25)`, KDA recurrent vs `chunk_kda` WY (`< 1e-4`), Strict-NoPE DSA + Sparse-MLA, unbiased `noaux_tc` Top-16 MoE, `DSpark`, and `MoonViT3d`. |
| `tests/test_pack.cpp` | `.s16p` (`S16PACK1`) 64 KiB `O_DIRECT` alignment, 16-thread SHA-256 verification, `spark-00` root disk guard, and SafeTensors packer roundtrip. |
| `tests/test_rdma_k2k8.cpp` & `tests/test_collectives_16.cpp` | 16-rank × 4-HCA (`256` QP channels) out-of-order multi-QP `SimulatedK2K8Fabric` under **TSan (`-fsanitize=thread`)**, 0-ULP `AR16`/`RS16`/`PAIR_AG16`, 7-phase $K_8$ XOR schedule, `0` cross-island `OwnerCache` bytes, and rail-drop timeout latch. |
| `tests/test_engine_16rank.cpp` and `tests/test_spec_tree.cpp` | Compare 16 simulated ranks with a single CPU oracle. Check in-flight KDA state against replay, greedy verification against `W=1` and matched KV and KDA snapshot restoration. |
| `python3 tools/audit_sm121_kernels.py` and `tests/test_cuda_host_launchers.cpp` | Check PTX, shared memory, NIC access restrictions and tile layouts. The `--binary` option adds inspection of the compiled library. |
| `tests/test_xtml_tokenizer.cpp` & `tests/test_http_e2e.cpp` | Exact K3.1 XTML grammar (`163586..163589`), `MarkedText` anti-injection BPE, Turn-2+ SHA-256 `<think>` LRU, `</think>`-deferred JSON Schema grammar, and live TCP HTTP/SSE $\to$ `dlopen(libs16_cpu)` 16-rank E2E streaming. |
| `python3 tests/test_sim_and_docs.py` (`make test-sim`) | `s16sim` physics invariants, `fleet_preflight.py --offline-selftest`, `qualify_spark16.py --offline-selftest`, `cluster_start.sh --dry-run`, Markdown link/anchor integrity across `README.md` & `docs/*.md`, `not measured` compliance, and zero private IPs/hostnames/secrets. |

---

## 3. Live 16-Spark qualification protocol

Track completion of each stage separately. The public scripts include synthetic tests and extended workloads. The matched live profile uses the read-only `part16` checkpoint with EP8/TP2 input shards and a requested clock cap of `2,200 MHz`. Verify effective EP2/TP8 in `/health`, a BF16 target LM head and unanimous `S16_MLA_QA_SHARD=1`. Sample actual SM clocks during the workload.

```mermaid
flowchart TD
    S0["Stage 0 · Native binary audit and GPU parity"]
    S1["Stage 1 · Preflight, 64 HCAs and 16 healthy ranks"]
    S2["Stage 2 · All 93 layers and final logits against SGLang"]
    S3["Stage 3 · Four quality cases"]
    S4["Stage 4 · Cold and warm three-needle retrieval"]
    S5["Stage 5 · Single-stream and concurrent throughput"]
    S0 --> S1 --> S2 --> S3 --> S4 --> S5
```

### Stage-by-stage acceptance thresholds

0. **Native build and parity.** Follow [the GB10 runbook](running-spark16.md). Keep the compiler spill report, the static and binary audit results and the GPU comparison outcome. The `--real-part16` flag adds the rank-local test to the GPU test binary.
1. **Hardware and fabric.** Verify the rank mapping, active RoCEv2 links, clock cap, available memory and thermal headroom. The public [preflight script](../scripts/fleet_preflight.py) accepts the example configuration for `--offline-selftest`. Live checks require the actual deployment configuration.
2. **Real-weight numerical parity.** Collect matched per-layer dumps from the candidate and an independent SGLang or PyTorch reference using the same tokens, positions, weights, precision and cache state. Store temporary diagnostics outside the checkpoint tree and repository. Compare the two directories with the [parity checker](../tools/verify_sglang_parity.py).

   ```bash
   python3 tools/verify_sglang_parity.py --cand-dir "$CANDIDATE_DIR" --ref-dir "$REFERENCE_DIR"
   ```

   - The offline `python3 tools/verify_sglang_parity.py --selftest` uses synthetic data solely to validate the comparison harness and its handling of mismatches.
   - Compare `layer_XX_attn.bin`, `layer_XX_ffn.bin` and `final_logits.bin` for the BF16 dense and MXFP4 routed profile. Include consecutive MLA layers 91 and 92. The following four thresholds apply together.
     1. Every layer’s hidden activations must meet `cosine_sim >= 0.9990`.
     2. Final logits must meet `cosine_sim >= 0.9995`.
     3. The maximum absolute logit error must meet `max_abs_logit_diff <= 0.15`.
     4. Greedy top-1 agreement across the four cases must reach `99.0%`.
3. **Quality.** Require `4/4` on `math_reasoning`, `python_codegen`, `chinese_qa` and `multi_turn_tools`. Check that reasoning closes, that a visible answer or tool call is emitted and that the second turn preserves reasoning and tool context. Record finish reasons and distinct reasoning and visible token counts.
4. **Retrieval and prefill.** For `8K`, `32K` and `65K`, use a fresh cache namespace for the cold request and a matching prefix for the warm request. Require all three needles and a verified warm cache hit. Report client TTFT, actual prompt and cached token counts, and counter deltas across the 64 HCAs and management interfaces separately. The public [qualification script](../scripts/qualify_spark16.py) includes a separate single-needle test extending to 1M tokens.
5. **Width parity.** On an idle Direct cluster run `python3 scripts/qualify_spark16.py --suite width --ep-size 2 --width 24 --json`. Repeat with experimental EP1 and retained EP8 after restarting in each layout. Each run compares SHA-256 of token IDs, finish reason and assistant message within that layout for three prompts in greedy and seeded modes. The gate verifies that the draft counter increases only for the wider run. The requested width is a cap, and the planner can use fewer nodes.
6. **Matched throughput.** At `C=1`, compare `W=1` with tree verification using both greedy decoding with seed 42 and sampling with `temperature=1.0` and `top_p=0.95`. Sweep `C=1, 4, 8, 16, 32, 64`. Report achieved concurrency, accepted tokens per step, step latency, generated tokens per second and the measurement boundary. Compare like workloads only. Record clock samples, peak VRM temperature, minimum available memory and RDMA fault counts for each run.
