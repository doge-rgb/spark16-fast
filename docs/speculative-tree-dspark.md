# `Tree-DSpark` Speculative Decoding, Multi-Lane Drafting & Lossless Verification

The drafter uses `Inferact/Kimi-K3.1-Pro-DSpark` at `50f5a10c9385fb9a225c534dda8f7a1f5ae87110` (62 tensors). The target shares its embedding and vocabulary projection with the drafter. See [the measurement report](roofline-and-targets.md) for benchmark conditions.

## 1. Draft inputs, sliding window and transitions

```mermaid
flowchart LR
    Taps["Target prefixes after layers 75, 79, 83, 87, 91"]
    FC["Sharded fc and hidden_norm"]
    KV["Five per-layer KV rings, 2048 positions"]
    Block["Anchor plus up to six mask tokens"]
    Markov["Shared lm_head and rank-512 Markov head"]
    Conf["Confidence head, SAM and PLD"]
    Taps --> FC --> KV --> Block --> Markov --> Conf
```

The checkpoint selects the `prefix` auxiliary hidden stream. Each tap captures the running AttnResidual prefix after folding the layer's FFN output, before scoring the next consumer's residual mixture and before any block reset. The checkpoint counts embeddings as hidden state zero, so hidden state 84 is the output of zero-based layer 83. Tap 2 captures that complete block before layer 84 clears its prefix. The last tap comes from layer 91, leaving the final norm after layer 92 without a tap. Each rank keeps its own 2,240 columns of the concatenated 35,840-dimensional row for the next draft.

The GPU projects the sharded inputs through `fc` and sums the contributions across ranks. When every rank can allocate the packed weights, one projection produces K and V for all five layers from the same `hidden_norm` result. A single scatter updates the rings. If any allocation fails, every rank retains the per-layer projections. Prefill projects context in batches. Verification commits only the accepted path and combines its next projection reduction with the anchor and mask embedding lookup. One GPU draft command carries a compact descriptor per active slot with the anchor position, token ID and proposal depth. The five layers process the concatenated draft rows together. At each Markov depth a single batch covers all active main and alternate branches. A per-request tree cap of one bypasses drafting. The CPU simulator uses a single context row and transmits its taps.

Each of the five layers uses six local query heads and one local KV head, RMS normalization of Q and K, and NeoX half-rotation RoPE with $\theta=10{,}000$. The causal attention window includes up to 2,048 positions ending at the current draft row. Twenty-one speculative KV entries sit beyond each circular buffer so rejected proposals cannot overwrite committed context when the ring wraps. Prefix checkpoints preserve all five rings. When parking a completed request, the engine flushes pending projections before saving the matching ring. The final unevaluated token stays outside that prefix. A limited output buffer can temporarily force one-node verification. Up to 32 accepted rows per slot wait for the next draft. After a longer interruption, the drafter reads only its newest contiguous suffix. Target verification retains the full sequence.

The tap fusion matrix and Markov W2 stay in BF16. For a single active request the scheduler can submit up to three neural blocks per step. Rank 0 can extend the primary branch from committed history using prompt lookup or a literal suffix match. These extensions require no extra distributed draft command. Only the target verifier can extend the committed prefix.

With `sample_from_anchor`, row zero predicts from the anchor token $y_0$. Each draft step $s=0,\ldots,6$ uses the previous token's Markov embedding in both the transition and confidence score.

$$
L_s = L_{\rm base}[s] + W_{\rm m1}[y_s] W_{\rm m2}^{\top}, \qquad
y_{s+1} = \arg\max_v L_s[v]
$$

This argmax applies to greedy proposals. For shared Gumbel verification at `T > 1e-6`, rank 0 sends the request temperature, top-p, seed and stream ID in the 48-byte draft descriptor. Each shard ranks candidates by `logit + T * gumbel` using the verifier's Philox key, absolute prefix position and global token ID. For `top_p < 1`, only logits within 4.5 of the exact shard maximum compete. Set `S16_DSPARK_GUMBEL_DRAFT=0` to restore greedy proposals. Both modes leave the target draw unchanged.

Eight CTAs per transition combine the raw logits and publish tile maxima. Eight ranking CTAs use the common shard maximum for both the Gumbel cutoff and the unperturbed softmax. Each tile preserves one original warp’s FP32 summation order. A single CTA merges the eight sums in order, breaks score ties by lower token ID and evaluates the confidence head.

Each GPU vocabulary shard reports the two IDs, their ranking scores and raw logits, the raw maximum, an exponential sum and a confidence value in a 36-byte packet. The planner computes probabilities from the original softmax across all shards, including the tail. When W1 is replicated and active slots have the same depth, a single captured command runs all Markov rounds. Each round gathers these packets, merges the top two on the GPU and writes the next transition array. The CPU reads the completed history after the last round. Ragged depths and sharded W1 retain per-round synchronization. Only target sampling can commit a candidate.

---

## 2. Local proposals and tree planning

Rank 0 proposes additional tokens from committed history and sends the merged tree in a [552-byte `WireTreeCmd`](../include/s16_ctrl_wire.hpp).

- **`SkeletonSAM`** encodes identifiers by distance to the previous occurrence, allowing code and JSON structures to match after a rename.
- **`PromptLookup`** indexes 3-, 6- and 12-token suffixes in addition to the four-token lookup. It verifies hash hits against the token history, can carry one token substitution into the continuation and can extend the primary neural branch without changing committed history.

### Reservations and admission

The server defaults to 24 nodes for a single request, including the root. Each request can further limit the tree through its own cap and remaining generation budget. The scheduler also respects the caller's output capacity. A single request in the thinking channel with at least 64 prompt tokens verifies only the anchor on its first decode step.

The confidence head estimates the conditional acceptance probability at each position. The default `S16_DSPARK_CONF_MODE=cond` blends 45% proposal probability with 55% confidence, clamping confidence and the result to [0.02, 0.99]. Diagnostic modes `raw_conf` and `raw_q` isolate each input. `legacy_cum` uses the old adjacent-confidence ratio for comparison. A Markov runner-up uses its own proposal mass at the fork. Literal suffixes use their own copy scores and decay.

With one active request, rank 0 can extend a seven-token primary path twice. `S16_DSPARK_MAX_BLOCKS` defaults to 3. Set it to 1 or 2 to cap the number of blocks. The second block requires room for 15 nodes, the third for 22. Both require a final-token probability of at least 0.45, final conditional confidence of at least 0.50 and prefix survival of at least 0.25.

An extension must strictly increase expected tokens per millisecond. The planner multiplies the conditional steps along the completed path, then uses the latest seven steps to forecast the next block. The current rate includes elapsed draft time. The extension adds verification time and the estimated cost of another rollout (initially 6 ms). A lexical extension of six or more tokens takes priority over another neural block. Shorter copies can compete with a neural extension.

The planner merges identical prefixes into one trie, retaining the strongest estimate for each edge. At each fork it scales competing probabilities proportionally if their sum exceeds one. Multiplying each conditional probability by the parent’s absolute survival gives the incremental expected tokens for that row.

For a single request, the tree dynamic program merges child lists in descending order of absolute survival. A parent always has at least as much probability as its children. This makes every ranked prefix an optimal closed subtree for its size. The planner evaluates every width through the cap, dividing one guaranteed token plus the selected gains by verification time plus elapsed draft time. Ties favor smaller trees, then shallower nodes and lower token IDs.

[`TreeCostV2`](../include/s16_spec_planner.hpp) interpolates the GB10 EP2/TP8 verification times below. Above 128 rows it extends the last segment at 95/64 ms per additional row. Each verification batch updates the base time and slope using a clipped timing residual. Verification timing excludes prefill and drafting. Both `batch_survival_hurdle` and the batch width search add measured draft time once when computing the expected rate.

| Packed rows | 1 | 4 | 8 | 10 | 12 | 16 | 24 | 32 | 64 | 128 |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| Verification prior (ms) | 44.0 | 60.0 | 82.0 | 91.0 | 99.0 | 114.0 | 146.0 | 175.0 | 255.0 | 350.0 |

With `S16_DECODE_SLOT_CAP=auto`, each slot can propose up to 12 nodes at two or three active requests, four at 4–8, three at 9–16 and two at 17 or more. An explicit cap of 1–24 applies from four active requests onward. The scheduler reserves one root per slot. The [default batch caps](wave10-pass-b.md#rank-0-settings) are 24 rows for one or two requests, 32 for three or four, 40 for five through eight, 64 for nine through sixteen and 128 for seventeen through thirty-two.

For multiple requests the scheduler merges the proposals by absolute path survival and scans every prefix. At each eligible width it divides expected emissions by predicted verification time plus measured draft time. The highest rate wins, with ties going to the shorter batch. By default every feasible width is eligible. Setting `S16_DECODE_EXACT_ROWS=0` restores multiple-of-eight selection above 32 rows while preserving mandatory roots. Each graph processes real rows only.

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
   - The GPU verifier orders eligible logits by score and then global token ID. Distributed radix selection exchanges 128-bin histograms across the 16 vocabulary shards. It applies top-k before the nucleus cutoff and accumulates mass in double precision. A threshold and last eligible ID define the kept set, including ties. Each tile holds up to 128 rows of complete trees. Each tree retains its grammar, penalties, temperature, top-k, top-p and Philox coordinates. Shared Gumbel with top-p alone uses nine gathers per tile at production vocabulary size, one for maxima, seven for radix digits and one for winners. Top-k before top-p adds a second radix pass. Residual verification also reduces child masses. Unrestricted stochastic sampling gathers the global eligible maximum and then the winners. Subtracting the penalized maximum before dividing by temperature preserves Philox tie breaking at tiny positive temperatures. Returned logprobs use the raw target logits before masking, penalties, scaling or filtering.
3. **Per-Tree-Node `</think>`-Deferred JSON Schema Pushdown Automaton & Fail-Closed Guard:**
   - When `response_format: {type: "json_schema"}` is active, `EngineDeferredGrammarState` (`src/engine/json_grammar_engine.cpp`) propagates the XTML + RFC-8259 JSON Schema pushdown state along every `root -> u` ancestor edge: remaining unarmed inside `<|open|>think...<|close|>think<|sep|>`, arming strictly upon `<|open|>response<|sep|>` (including mid-tree transitions at depth $d \ge 1$), advancing byte-level JSON Schema constraints per ancestor token, and **failing closed** to `<|end_of_msg|>` (`eos_token_id`) on any dead or unreachable branch rather than ever unmasking disallowed tokens.
4. **Delta-Log Replay KDA Commit (`KdaDeltaLogSlotManager`):**
   - Each verification row records FP32 $k,v,g,\beta$ and the BF16 raw convolution inputs across all 69 KDA layers, totaling 955,512 bytes per rank. `CoalescedTruncateItem::accepted_path_mask` selects the accepted rows to replay on the committed SSM and convolution state. At `C = 64` and `W = 16`, the committed state and logs occupy 2.585289 GiB per rank, excluding snapshots.

---

## 4. Speculative Acceptance Sensitivity Table (`E[tau] = 3.514 .. 8.0`)

The following table contains simulator projections from `python3 -m sim.s16sim.cli decode`. The hypothetical widths at `C=8` and `C=256` exceed the serving caps above. See [live measurements](direct-qualification.md) for the current implementation. The first acceptance column holds mean accepted length at SGLang R6v5's measured linear-chain value of 3.514. Higher values are hypothetical sensitivity cases.

| Concurrency & Tree Regime | Step Time (`s16sim`) | `E[tau] = 3.514` *(Measured `R6v5` Linear)* | `E[tau] = 4.5` | `E[tau] = 5.5` | `E[tau] = 6.5` | `E[tau] = 8.0` | Measured SGLang `R6v4` Anchor |
| :--- | ---: | ---: | ---: | ---: | ---: | ---: | :--- |
| **`C=1` Single-Stream (`W=20`)** | `66.12 ms` | `53.1 tok/s` (`1.89×`) | `68.1 tok/s` (`2.42×`) | `83.2 tok/s` (`2.96×`) | `98.3 tok/s` (`3.49×`) | `121.0 tok/s` (`4.30×`) | `28.15 tok/s` (`C=1` long mean) |
| **`C=8` Matched-Concurrency (`W=12`)** | `203.99 ms` | `137.8 tok/s` (`2.76×`) | `176.5 tok/s` (`3.54×`) | `215.7 tok/s` (`4.32×`) | `254.9 tok/s` (`5.11×`) | `313.7 tok/s` (`6.29×`) | `49.89 tok/s` (`C=8` measured peak) |
| **`C=256` Ridge-Saturated (`W=8`, `<=4.1K` ctx/slot)** | `531.87 ms` | `1,691.4 tok/s` (`33.9×`) | `2,165.9 tok/s` (`43.4×`) | `2,647.3 tok/s` (`53.1×`) | `3,128.6 tok/s` (`62.7×`) | `3,850.6 tok/s` (`77.2×`) | `49.89 tok/s` (`C=8` peak; `C>=16` `not measured`) |
