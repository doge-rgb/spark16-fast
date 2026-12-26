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

1. **Four Mathematically Lossless `SpecVerifyMode` Samplers on Deterministic Candidate Trees ([`../include/s16_cpu_ref.hpp`](../include/s16_cpu_ref.hpp)):**
   Because `assemble_speculative_tree` selects candidate children $(c_1, \dots, c_B)$ **deterministically** (highest renewal-rate survival branches rather than stochastic draws $c \sim q$), dividing by heuristic `draft_prob` $q_c < 1$ would bias output probabilities toward draft candidates. Every `spark16-fast` verifier guarantees **0-bias exactness** ($P(Y = x) \equiv p_{\text{target}}(x)$ for every token and multi-token joint sequence):
   - `kGreedy` (`temperature == 0` or `top_k == 1`): Exact longest matching root-to-leaf walk (`draft_tok == argmax(p_node)`, lowest token-ID tie-break) + 1 free bonus argmax token from the winning leaf (`0-ULP` token-identical to `W = 1` autoregressive decode).
   - `kSharedGumbel` (**default whenever `temperature > 0` and `top_k != 1`**): At the current tree node $u$, draws $y^* \sim p_{\text{target}}(\cdot \mid u)$ via deterministic Philox4x32 step+depth Gumbel-Max noise; if a child $c_j$ matches `token_id == y*`, accepts $c_j$ and advances to $c_j$, else stops and emits `bonus_token_id = y*` (zero dependence on heuristic `draft_prob`, 100% exact for arbitrary deterministic trees).
   - `kBlockVerify` & `kOtFork`: **Exact Deterministic Point-Mass Sequential Residual Telescoping** over node $u$'s distinct children $(c_1, \dots, c_B)$, testing child $c_k$ with $\alpha_k = \min\!\left(1, p(c_k) / \text{rem}_{k-1}\right)$ ($\text{rem}_0 = 1$, $\text{rem}_k = \text{rem}_{k-1} - p(c_k)$ on rejection with $c_k$ zeroed out) and drawing `bonus_token_id` from $p(x) / \text{rem}_B$ ($x \notin \{c_1, \dots, c_B\}$) if all $B$ children reject. Telescoping yields $P(Y = c_k) = \text{rem}_{k-1} \cdot (p(c_k)/\text{rem}_{k-1}) = p(c_k)$ and $P(Y = x) = \text{rem}_B \cdot (p(x)/\text{rem}_B) = p(x)$ — **0-bias, information-theoretically maximal acceptance probability $\sum_{j=1}^B p(c_j)$**.
2. **Causal Ancestor-Aware `presence_penalty`, `frequency_penalty`, `top_k`, `top_p` & Kimi K3.1 Pro HTTP Defaults:**
   - Omitted HTTP JSON sampling parameters in `/v1/chat/completions`, `/v1/responses`, and `/v1/messages` align with Kimi K3.1 Pro `generation_config.json` & `ops/kimi/deploy.sh`: **`temperature = 1.0`**, **`top_p = 0.95`**, and automatic promotion of `verify_mode = 0` (`kGreedy`) $\to$ **`kSharedGumbel`** whenever `temperature > 0` and `top_k != 1` (explicit `"temperature": 0` runs greedy; out-of-range parameters return HTTP `400 Bad Request`).
   - Before calling `verify_speculative_tree_ref`, `prepare_penalized_filtered_tree_logits` (`src/engine/scheduler_slots.cpp`) forms every tree node $u$'s exact causal generated-token count vector $\text{count}_u[v]$ by adding the in-flight draft tokens along $\text{root} \to u$ (`anc[1 .. depth(u)]`) to the slot's committed generated-token histogram (`anc[0]` is the already-emitted anchor), subtracts $\text{frequency\_penalty} \cdot \text{count}_u[v] + \mathbb{I}[\text{count}_u[v] > 0]\cdot\text{presence\_penalty}$, applies overflow-safe temperature scaling, and applies exact `top_k` and `top_p` nucleus masking to $-\infty$ (guaranteeing $W > 1$ multi-token joint distributions match $W = 1$ sequential sampling identically).
   - **16-Way Vocab-Sharded `sm_121a` GPU Execution (`+0.4 .. 1.8 ms/step` vs. `> 300 ms/step` Host `PAIR_AG16`):** While 2-stage 4-bit Cauchy-Schwarz pruning applies strictly to `T == 0` / `top_k <= 64`, default `T = 1.0, top_p = 0.95` streams all `10,240` local BF16 `lm_head` rows (`146.8 MB/GPU` = `+0.60 ms/step`) and runs fused ancestor-penalty + grammar + `/T` + distributed `top_p` dual-pivot threshold (`64 B/row` `AR16`) + Philox `kSharedGumbel`/Point-Mass Tree Verification directly on `sm_121a`, returning only `32 B/slot` `TreeVerifyOutcome` to host and avoiding a `2.68 GB` (`256 × 16 × 163,840`) full-vocab `PAIR_AG16`.
3. **Per-Tree-Node `</think>`-Deferred JSON Schema Pushdown Automaton & Fail-Closed Guard:**
   - When `response_format: {type: "json_schema"}` is active, `EngineDeferredGrammarState` (`src/engine/json_grammar_engine.cpp`) propagates the XTML + RFC-8259 JSON Schema pushdown state along every `root -> u` ancestor edge: remaining unarmed inside `<|open|>think...<|close|>think<|sep|>`, arming strictly upon `<|open|>response<|sep|>` (including mid-tree transitions at depth $d \ge 1$), advancing byte-level JSON Schema constraints per ancestor token, and **failing closed** to `<|end_of_msg|>` (`eos_token_id`) on any dead or unreachable branch rather than ever unmasking disallowed tokens.
4. **Delta-Log Replay KDA Commit (`KdaDeltaLogSlotManager`):**
   - Materializing `W = 32` copies of 69-layer FP32 `ssm_state` (`25.875 MiB/slot`) costs `828 MiB/slot` and triggers UMA OOM at `C >= 16..24` (`308.3 GiB/node` total at `C = 256`!).
   - Instead, verify kernels write compact rank-1 deltas $(\hat{k}_i, v_i, g_i, \beta_i)$ (`0.608 MiB/node`, `~3.25 MiB/slot` pooled), and `CoalescedTruncateItem::accepted_path_mask` replays **only** the $\tau \in [1, 32]$ accepted path nodes onto `committed_ssm` and 3-token `conv_state` in `< 0.2 ms`, keeping `C = 256` slots inside **`108.54 GiB/node`** (`9.35 GiB` `MemAvailable` remaining).

---

## 4. Speculative Acceptance Sensitivity Table (`E[tau] = 3.514 .. 8.0`)

Computed via `python3 -m sim.s16sim.cli decode` (**Default Lossless `BF16` Dense + `MXFP4` Routed**; methodology: **`model prediction (hindcast-checked vs SGLang R3/R6v4; uncalibrated end-to-end on spark16-fast)`**; live cluster status: **`not measured (cluster powered off for cooling)`**). Notice that $\mathbb{E}[\tau] = 3.514$ anchors directly to SGLang `R6v5`'s measured BF16 linear-chain acceptance with **zero** tree-gain optimism:

| Concurrency & Tree Regime | Step Time (`s16sim`) | `E[tau] = 3.514` *(Measured `R6v5` Linear)* | `E[tau] = 4.5` | `E[tau] = 5.5` | `E[tau] = 6.5` | `E[tau] = 8.0` | Measured SGLang `R6v4` Anchor |
| :--- | ---: | ---: | ---: | ---: | ---: | ---: | :--- |
| **`C=1` Single-Stream (`W=20`)** | `66.12 ms` | `53.1 tok/s` (`1.89×`) | `68.1 tok/s` (`2.42×`) | `83.2 tok/s` (`2.96×`) | `98.3 tok/s` (`3.49×`) | `121.0 tok/s` (`4.30×`) | `28.15 tok/s` (`C=1` long mean) |
| **`C=8` Matched-Concurrency (`W=12`)** | `203.99 ms` | `137.8 tok/s` (`2.76×`) | `176.5 tok/s` (`3.54×`) | `215.7 tok/s` (`4.32×`) | `254.9 tok/s` (`5.11×`) | `313.7 tok/s` (`6.29×`) | `49.89 tok/s` (`C=8` measured peak) |
| **`C=256` Ridge-Saturated (`W=8`, `<=4.1K` ctx/slot)** | `531.87 ms` | `1,691.4 tok/s` (`33.9×`) | `2,165.9 tok/s` (`43.4×`) | `2,647.3 tok/s` (`53.1×`) | `3,128.6 tok/s` (`62.7×`) | `3,850.6 tok/s` (`77.2×`) | `49.89 tok/s` (`C=8` peak; `C>=16` `not measured`) |
