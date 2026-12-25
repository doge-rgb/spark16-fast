# `Tree-DSpark` Speculative Decoding, Multi-Lane Drafting & Lossless Verification

This document details the speculative drafting, `TreeCostV2` renewal-rate tree planning, Delta-Log Replay KDA state commit, and 0-ULP lossless verification architecture for **`Inferact/Kimi-K3.1-Pro-DSpark`** (`50f5a10c9385fb9a225c534dda8f7a1f5ae87110`, `65` BF16 tensors, `4.70 GB` / `4.38 GiB`). All live 16-Spark cluster speedups for `spark16-fast` are currently **`not measured (cluster powered off for cooling)`**.

---

## 1. Companion `DSpark` Architecture & Why Stock SGLang Paid `+46.37 ms/step`

Kimi K3.1 Pro contains zero internal MTP heads (`num_nextn_predict_layers = 0`). Instead, `Inferact/Kimi-K3.1-Pro-DSpark` provides a block-parallel semi-autoregressive + rank-512 Markov chain companion drafter:

```mermaid
flowchart LR
    Taps["5 Target AttnResidual Taps [76, 80, 84, 88, 92] (35,840-D)"]
    FC["16-Way Sharded fc [7168, 35840] + RMSNorm(7168)"]
    Block["Single-Pass 7-Token Block [anchor, 6x MASK(163839)] -> 5 Qwen3-SWA-2048 GQA Layers"]
    Markov["BF16 lm_head + VanillaMarkov(512) + 80B Inline BlueFlame Top-k Gather"]
    Conf["confidence_head [1, 7680] + TreeCostV2 + SAM/PLD -> W<=32 Verify Tree"]

    Taps --> FC --> Block --> Markov --> Conf
```

### Five SGLang Bottlenecks Eliminated in `spark16-fast`
1. **Zero-Sync Single-Graph Capture (`+46.37 ms` Python/Split-Graph Tax Eliminated):** In SGLang `R3` (`79.96 ms/step` non-spec) $\to$ `R6v4` (`126.33 ms/step` `DSpark8`), verifying 8 tokens added `+46.37 ms` of Python scheduler handoffs, split CUDA Graphs, and 7 separate Markov kernel launches. `spark16-fast` captures target tree verify + 5-layer `DSpark` + Markov rollout inside one zero-sync C++20/CUDA execution loop (`~1.20 ms` `0.294 GB` sharded drafter weight read @ `245 GB/s`).
2. **16-Way Sharded `fc.weight` + `80 B` Inline BlueFlame Top-$k$ Gather:** Shards `fc [7168, 35840]` (`513.8 MB` total $\to$ `32.1 MB/GPU`) and vocab projections 16-way, exchanging compact `80 B` top-$k$ `(logit, token_id)` pairs via ConnectX-7 BlueFlame `IBV_SEND_INLINE` (`256×` less RDMA than `2.62 MB` full-vocab gathers).
3. **Mandatory Native BF16 `lm_head` & `VanillaMarkov(512)` Heads:** Quantizing `DSpark` heads to FP8 perturbs step-1 argmax ties and cascades down steps `2..7` of the Markov recurrence:
   $$\hat{y}_1 = \arg\max L_{\text{base}}[0], \qquad L_{s}(\cdot \mid \hat{y}_s) = L_{\text{base}}[s] + \left(W_{\text{m1}}[\hat{y}_s]\right) W_{\text{m2}}^\top \quad (s = 1 \dots 6)$$
   collapsing mean accepted length from **`3.514` down to `1.9`**. `spark16-fast` keeps `DSpark` heads strictly in native **BF16**.
4. **Unlocking `confidence_head` (`[1, 7680]`) for `W <= 32` Tree Expansion:** Stock SGLang ignored the trained `confidence_head.proj` (`[h_draft(7168) | markov_w1(512)]`) and verified a fixed `W = 8` chain (`< 2%` of GB10's `M_ridge = 437` BF16 Tensor-Core ridge!). Expanding high-confidence top-$k$ Markov forks up to `W = 16..24` at `C = 1` reads dense weights **once** while increasing expected accepted tokens per step.
5. **Delta-Log Replay KDA Tree Commit (`C = 1..256` Without `828 MiB/slot` OOM):** Covered in §3 below.

---

## 2. Multi-Lane Zero-RoCE Auxiliary Drafters & `TreeCostV2` Renewal Planner

Alongside `DSpark`, Rank 0 maintains two zero-network CPU/L2 fast draft lanes synchronized deterministically via `WireTreeCmd` (`552 B`, [`../include/s16_ctrl_wire.hpp`](../include/s16_ctrl_wire.hpp)):
- **`SkeletonSAM` (Online Baker Parameterized Suffix Automaton):** Renames identifier tokens by previous-occurrence distance so structural code/JSON templates match even when variable names change (`< 0.06 ms` on Cortex-X925).
- **`PromptLookup` (`640 KiB` Allocation-Free 4-Gram Hash Ring):** Zero-allocation $n$-gram lookahead (`< 0.01 ms`) ideal for citations, tool arguments, and multi-turn edits.

### `TreeCostV2` Dinkelbach Renewal-Rate Admission Rule
Given online EWMA step wall-clock latency $T(W)$ across canonical graph buckets, the marginal throughput hurdle is:
$$\lambda^* = \frac{\Delta T}{\Delta W} \cdot \frac{\mathbb{E}[\tau]}{\mathbb{E}[T]}$$
A candidate child node $u$ with parent survival probability $S(p(u))$ and calibrated `confidence_head` score $c(u) = \sigma(w_{\text{conf}}^\top [h_u \,\|\, W_{\text{m1}}[\hat{y}_{p(u)}]] + b_{\text{conf}})$ is admitted into the `W <= 32` verify tree **if and only if** $S(p(u)) \cdot c(u) > \lambda^*$ (weighted by predicted MoE expert union growth $\Delta U(W)$ so sibling tokens reusing already-routed experts are prioritized).

---

## 3. Lossless 0-ULP Single-Pass Tree Verifiers & Delta-Log KDA Commit

All `W <= 32` topological tree nodes execute in **one target forward pass** (`parent_idx` causal tree mask in NoPE Sparse-MLA/DSA and non-mutating parent-pointer traversal in 69-layer KDA):

1. **Four Lossless `SpecVerifyMode` Samplers ([`../include/s16_cpu_ref.hpp`](../include/s16_cpu_ref.hpp)):**
   - `kGreedy` (`temperature = 0`): Exact longest matching root-to-leaf walk (`draft_tok == argmax(p_node)`) + 1 free bonus argmax token from the winning leaf (`0-ULP` token-identical to `W = 1` autoregressive decode).
   - `kSharedGumbel`: Deterministic Philox4x32 Gumbel-Max noise shared across proposal $q$ and target $p$.
   - `kBlockVerify`: Sun et al. sequence-level joint block rejection sampling.
   - `kOtFork`: Exact multi-branch Optimal-Transport residual mass coupling achieving $1 - \text{TV}(p, q_{\text{mix}})$.
2. **`</think>`-Deferred JSON Schema Masking:** When `response_format: {type: "json_schema"}` is active, vocabulary bitmasks remain unarmed on tree nodes inside `<|open|>think...<|close|>think<|sep|>` and arm strictly on nodes following `<|open|>response<|sep|>`.
3. **Delta-Log Replay KDA Commit (`KdaDeltaLogSlotManager`):**
   - Materializing `W = 32` copies of 69-layer FP32 `ssm_state` (`25.875 MiB/slot`) costs `828 MiB/slot` and triggers UMA OOM at `C >= 16..24` (`308.3 GiB/node` total at `C = 256`!).
   - Instead, verify kernels write compact rank-1 deltas $(\hat{k}_i, v_i, g_i, \beta_i)$ (`0.608 MiB/node`, `~3.25 MiB/slot` pooled), and `CoalescedTruncateItem::accepted_path_mask` replays **only** the $\tau \in [1, 32]$ accepted path nodes onto `committed_ssm` and 3-token `conv_state` in `< 0.2 ms`, keeping `C = 256` slots inside **`108.54 GiB/node`** (`9.35 GiB` `MemAvailable` remaining).

---

## 4. Speculative Acceptance Sensitivity Table (`E[tau] = 3.514 .. 8.0`)

Computed via `python3 -m sim.s16sim.cli decode` (**Default Lossless `BF16` Dense + `MXFP4` Routed**; methodology: **`model prediction (hindcast-checked vs SGLang R3/R6v4; uncalibrated end-to-end on spark16-fast)`**; live cluster status: **`not measured (cluster powered off for cooling)`**). Notice that $\mathbb{E}[\tau] = 3.514$ anchors directly to SGLang `R6v5`'s measured BF16 linear-chain acceptance with **zero** tree-gain optimism:

| Concurrency & Tree Regime | Step Time (`s16sim`) | `E[tau] = 3.514` *(Measured `R6v5` Linear)* | `E[tau] = 4.5` | `E[tau] = 5.5` | `E[tau] = 6.5` | `E[tau] = 8.0` | Measured SGLang `R6v4` Anchor |
| :--- | ---: | ---: | ---: | ---: | ---: | ---: | :--- |
| **`C=1` Single-Stream (`W=20`)** | `65.10 ms` | `54.0 tok/s` (`1.92×`) | `69.1 tok/s` (`2.45×`) | `84.5 tok/s` (`3.00×`) | `99.8 tok/s` (`3.55×`) | `122.9 tok/s` (`4.36×`) | `28.15 tok/s` (`C=1` long mean) |
| **`C=8` Matched-Concurrency (`W=12`)** | `203.50 ms` | `138.1 tok/s` (`2.77×`) | `176.9 tok/s` (`3.55×`) | `216.2 tok/s` (`4.33×`) | `255.5 tok/s` (`5.12×`) | `314.5 tok/s` (`6.30×`) | `49.89 tok/s` (`C=8` measured peak) |
| **`C=256` Ridge-Saturated (`W=8`, `<=4.1K` ctx/slot)** | `530.22 ms` | `1,696.7 tok/s` (`34.0×`) | `2,172.8 tok/s` (`43.6×`) | `2,655.6 tok/s` (`53.2×`) | `3,138.4 tok/s` (`62.9×`) | `3,862.7 tok/s` (`77.4×`) | `49.89 tok/s` (`C=8` peak; `C>=16` `not measured`) |
