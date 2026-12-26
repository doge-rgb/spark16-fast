# `Tree-DSpark` Speculative Decoding, Multi-Lane Drafting & Lossless Verification

The drafter uses `Inferact/Kimi-K3.1-Pro-DSpark` at `50f5a10c9385fb9a225c534dda8f7a1f5ae87110` (62 tensors). The target shares its embedding and vocabulary projection with the drafter. See [the measurement report](roofline-and-targets.md) for benchmark conditions.

## 1. Draft inputs, sliding window and transitions

```mermaid
flowchart LR
    Taps["Target prefixes after layers 76, 80, 84, 88, 92"]
    FC["Sharded fc and hidden_norm"]
    KV["Five per-layer KV rings, 2048 positions"]
    Block["Anchor plus up to six mask tokens"]
    Markov["Shared lm_head and rank-512 Markov head"]
    Conf["Confidence head, SAM and PLD"]
    Taps --> FC --> KV --> Block --> Markov --> Conf
```

The checkpoint selects the `prefix` auxiliary hidden stream. Each tap captures the running AttnResidual prefix after folding the layer's FFN output, before scoring the next consumer's residual mixture and before any block reset. Layer 92 uses the same rule at the final output norm. Each rank keeps its own 2,240 columns of the concatenated 35,840-dimensional row for the next draft.

The GPU projects the sharded inputs through `fc` and sums the contributions across ranks. Each layer projects its context K and V from the same `hidden_norm` result. Prefill projects context in batches. Verification commits only the accepted path and combines its next projection reduction with the anchor and mask embedding lookup. One GPU draft command carries a compact descriptor per active slot with the anchor position, token ID and proposal depth. The five layers process the concatenated draft rows together. At each Markov depth a single batch covers all active main and alternate branches. A per-request tree cap of one bypasses drafting. The CPU simulator uses a single context row and transmits its taps.

Each of the five layers uses six local query heads and one local KV head, RMS normalization of Q and K, and NeoX half-rotation RoPE with $\theta=10{,}000$. The causal attention window includes up to 2,048 positions ending at the current draft row. The seven speculative KV entries are stored separately so rejected proposals cannot overwrite committed context when the ring wraps. Prefix checkpoints preserve all five rings. If a request finishes with unprojected accepted rows, the engine reuses the last complete prefill checkpoint. A limited output buffer can temporarily force one-node verification. Up to 32 accepted rows per slot wait for the next draft. After a longer interruption, the drafter reads only its newest contiguous suffix. Target verification retains the full sequence.

With `sample_from_anchor`, row zero predicts from the anchor token $y_0$. Each draft step $s=0,\ldots,6$ uses the previous token's Markov embedding in both the transition and confidence score.

$$
L_s = L_{\rm base}[s] + W_{\rm m1}[y_s] W_{\rm m2}^{\top}, \qquad
y_{s+1} = \arg\max_v L_s[v]
$$

Each vocabulary shard reports two candidates in a 16-byte packet. The tree planner uses the global top two to construct a main chain and alternate branches. Target verification controls which tokens are emitted.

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

## 3. Single-pass tree verification and KDA commit

All `W <= 32` topological tree nodes execute in **one target forward pass** (`parent_idx` causal tree mask in NoPE Sparse-MLA/DSA and non-mutating parent-pointer traversal in 69-layer KDA):

1. **Four Mathematically Lossless `SpecVerifyMode` Samplers on Deterministic Candidate Trees ([`../include/s16_cpu_ref.hpp`](../include/s16_cpu_ref.hpp)):**
   The planner selects a deterministic set of candidate children. Draft scores guide planning only. The verifier samples the target distribution on each visited prefix. These rules assume identical target logits. Numerical changes in projections, state updates or reduction order can alter tokens, so comparisons across tree widths are a separate test.
   - `kGreedy` follows the longest path matching the target argmax, breaking ties by lowest token ID. It emits a bonus token when it reaches a leaf or the target winner has no matching child.
   - `kSharedGumbel` is the default for positive temperature and `top_k != 1`. Philox uses the request seed, absolute token position and global token ID. Accepted draft tokens can change the number of tree launches without changing the random draw for the next position. An explicit seed of zero is valid.
   - `kBlockVerify` & `kOtFork`: **Exact Deterministic Point-Mass Sequential Residual Telescoping** over node $u$'s distinct children $(c_1, \dots, c_B)$, testing child $c_k$ with $\alpha_k = \min\!\left(1, p(c_k) / \text{rem}_{k-1}\right)$ ($\text{rem}_0 = 1$, $\text{rem}_k = \text{rem}_{k-1} - p(c_k)$ on rejection with $c_k$ zeroed out) and drawing `bonus_token_id` from $p(x) / \text{rem}_B$ ($x \notin \{c_1, \dots, c_B\}$) if all $B$ children reject. Telescoping yields $P(Y = c_k) = \text{rem}_{k-1} \cdot (p(c_k)/\text{rem}_{k-1}) = p(c_k)$ and $P(Y = x) = \text{rem}_B \cdot (p(x)/\text{rem}_B) = p(x)$ — **0-bias, information-theoretically maximal acceptance probability $\sum_{j=1}^B p(c_j)$**.
2. **Causal Ancestor-Aware `presence_penalty`, `frequency_penalty`, `top_k`, `top_p` & Kimi K3.1 Pro HTTP Defaults:**
   - Omitted HTTP JSON sampling parameters in `/v1/chat/completions`, `/v1/responses`, and `/v1/messages` align with Kimi K3.1 Pro `generation_config.json` & `ops/kimi/deploy.sh`: **`temperature = 1.0`**, **`top_p = 0.95`**, and automatic promotion of `verify_mode = 0` (`kGreedy`) $\to$ **`kSharedGumbel`** whenever `temperature > 0` and `top_k != 1` (explicit `"temperature": 0` runs greedy; out-of-range parameters return HTTP `400 Bad Request`).
   - Before calling `verify_speculative_tree_ref`, `prepare_penalized_filtered_tree_logits` (`src/engine/scheduler_slots.cpp`) forms every tree node $u$'s exact causal generated-token count vector $\text{count}_u[v]$ by adding the in-flight draft tokens along $\text{root} \to u$ (`anc[1 .. depth(u)]`) to the slot's committed generated-token histogram (`anc[0]` is the already-emitted anchor), subtracts $\text{frequency\_penalty} \cdot \text{count}_u[v] + \mathbb{I}[\text{count}_u[v] > 0]\cdot\text{presence\_penalty}$, applies overflow-safe temperature scaling, and applies exact `top_k` and `top_p` nucleus masking to $-\infty$ (guaranteeing $W > 1$ multi-token joint distributions match $W = 1$ sequential sampling identically).
   - The GPU verifier orders eligible logits by score and then global token ID. Distributed radix selection exchanges 128-bin histograms across the 16 vocabulary shards. It applies top-k before the nucleus cutoff and accumulates mass in double precision. A threshold and last eligible ID define the kept set, including ties. Shared Gumbel skips residual and child-probability exchanges.
3. **Per-Tree-Node `</think>`-Deferred JSON Schema Pushdown Automaton & Fail-Closed Guard:**
   - When `response_format: {type: "json_schema"}` is active, `EngineDeferredGrammarState` (`src/engine/json_grammar_engine.cpp`) propagates the XTML + RFC-8259 JSON Schema pushdown state along every `root -> u` ancestor edge: remaining unarmed inside `<|open|>think...<|close|>think<|sep|>`, arming strictly upon `<|open|>response<|sep|>` (including mid-tree transitions at depth $d \ge 1$), advancing byte-level JSON Schema constraints per ancestor token, and **failing closed** to `<|end_of_msg|>` (`eos_token_id`) on any dead or unreachable branch rather than ever unmasking disallowed tokens.
4. **Delta-Log Replay KDA Commit (`KdaDeltaLogSlotManager`):**
   - Each verification row records FP32 $k,v,g,\beta$ and the BF16 raw convolution inputs across all 69 KDA layers, totaling 955,512 bytes per rank. `CoalescedTruncateItem::accepted_path_mask` selects the accepted rows to replay on the committed SSM and convolution state. At `C = 64` and `W = 16`, the committed state and logs occupy 2.585289 GiB per rank, excluding snapshots.

---

## 4. Speculative Acceptance Sensitivity Table (`E[tau] = 3.514 .. 8.0`)

The following table contains simulator projections from `python3 -m sim.s16sim.cli decode`. The first acceptance column holds mean accepted length at SGLang R6v5's measured linear-chain value of 3.514. Higher values are hypothetical sensitivity cases.

| Concurrency & Tree Regime | Step Time (`s16sim`) | `E[tau] = 3.514` *(Measured `R6v5` Linear)* | `E[tau] = 4.5` | `E[tau] = 5.5` | `E[tau] = 6.5` | `E[tau] = 8.0` | Measured SGLang `R6v4` Anchor |
| :--- | ---: | ---: | ---: | ---: | ---: | ---: | :--- |
| **`C=1` Single-Stream (`W=20`)** | `66.12 ms` | `53.1 tok/s` (`1.89×`) | `68.1 tok/s` (`2.42×`) | `83.2 tok/s` (`2.96×`) | `98.3 tok/s` (`3.49×`) | `121.0 tok/s` (`4.30×`) | `28.15 tok/s` (`C=1` long mean) |
| **`C=8` Matched-Concurrency (`W=12`)** | `203.99 ms` | `137.8 tok/s` (`2.76×`) | `176.5 tok/s` (`3.54×`) | `215.7 tok/s` (`4.32×`) | `254.9 tok/s` (`5.11×`) | `313.7 tok/s` (`6.29×`) | `49.89 tok/s` (`C=8` measured peak) |
| **`C=256` Ridge-Saturated (`W=8`, `<=4.1K` ctx/slot)** | `531.87 ms` | `1,691.4 tok/s` (`33.9×`) | `2,165.9 tok/s` (`43.4×`) | `2,647.3 tok/s` (`53.1×`) | `3,128.6 tok/s` (`62.7×`) | `3,850.6 tok/s` (`77.2×`) | `49.89 tok/s` (`C=8` peak; `C>=16` `not measured`) |
