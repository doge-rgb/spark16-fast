# Direct backend qualification on 16 GB10 nodes

## Wave 10.6 (wave10-20270102) qualification on 2027-01-02

This was the first full-depth `1M` qualification on 16 GB10 nodes. Both requests at `1,031,168` tokens returned the exact arithmetic results for all three needles. Cold TTFT was `1,580,156.1 ms` and changing the question reduced TTFT to `530.9 ms`. The same 16 processes served the entire run with zero restarts, including both quality suites, decode, concurrency and retrieval.

The tables compare Wave 10.6 with Wave 9B (`2027-01-01`, `d268681`) and the [historical SGLang BF16 profiles](roofline-and-targets.md#2-measured-sglang-baselines-on-spark16-ordered-newest-first). Ratios divide baseline latency by current latency or current E2E throughput by baseline E2E throughput, except where marked Decode. A dash means no comparable measurement. Bold identifies the best value for each metric independently.

### Build, launch and process audit

Both checkpoints were opened read-only (`O_RDONLY`).

- `Blackfrost-Research/Kimi-K3.1-Pro-DERISKED-v2@85018f0b8b8724ae033e283a58e4562b7b6e2584`
- `Inferact/Kimi-K3.1-Pro-DSpark@50f5a10c9385fb9a225c534dda8f7a1f5ae87110`

CUDA `13.0.88` compiled `340` device functions offline for `sm_121a` with `-Xptxas=-v,--warn-on-spills,--warning-as-error`. The Direct image packaged `337` kernel entries. The audit recorded `0` stack frame bytes, `0` spill stores and `0` spill loads.

| Artifact | Bytes | MiB | SHA-256 |
| --- | ---: | ---: | --- |
| `libs16_fast.so` | 6,582,640 | 6.28 | `35c1808702236995c8da20de41da28fc43bc4fce6021a6bfddf9182e03efb102` |
| `s16-serve` | 12,016,536 | 11.46 | `6b41a3556f517527cee036160585ff259b514f2222906cf635897e7676486173` |

The launch used the following settings with zero environment overrides. Profiling stayed off for the qualification.

```text
--backend direct --dense-mxfp8 --max-slots 32 --max-model-len 1048576 --kv-pool-tokens 1049600 --max-tree-nodes 24 --vrm-pace-c 81.5
```

All `64/64` ConnectX-7 200GbE RoCEv2 rails were active on GID 3. With a transient `2,200 MHz` GPC cap, all 16 ranks were ready after `44.5 s` from cold startup. The engine used `EP=2 / MoE-TP=8`, sharded MLA `Q-A`, block-32 MXFP8 shared projections and a lossless BF16 target LM-head.

**Zero-CUDA audit.** Before the first suite and again after the full run, including the `1M` cold and warm requests, `16/16` ranks passed the `/proc/<pid>/maps` check on identical PIDs. Both checks verified `libibverbs` and `libmlx5` and found zero mappings of `libcuda`, `libcudart`, `libcublas`, `libnvrtc` or `libnvidia`. The two OpenRM versions were `580.196.07` and `620.73.04`.

### Stage profiles and default selection

The [isolated A/B tests](wave10-test-plan.md) measured individual stages separately from the uninterrupted run. The following choices are in the [Wave 10.6 defaults](running-spark16.md#5-wave-106-launch-defaults).

- **DSA scoring** was `6.87×` faster at `129K`. Eligible distributed prefills use Q8 scoring and radix11 Top-2048. Automatic sharding requests eight ways through a score stride of `49,152` without an active MLA replica and 16 ways above it or with a replica. Contiguous prefills run eagerly.
- **MLA transport** was `3.65×` faster above `65K` when `Auto` switched from broadcast to BF16 owner gather/scatter. Eligible prefills of at least 256 rows use broadcast only if the visible bound fits one packet, up to `min(65,535, scratch_entries)` KV entries.
- **RS16 and FFN.** The `163,840`-element registered shard recorded zero retransmits. The `262,144`-element shard overflowed the switch buffer. The smaller shard and W13 prefetch at `N=32` are defaults. Larger shards, registered routed-down gather and W13 at `N=64` remain opt-in.
- **Decode and scheduling.** For `1 / 2–3 / 4–8 / 9–16 / 17+` active slots, `gb10_tree_cap` limits each tree to `24 / 12 / 4 / 3 / 2` nodes including the root. `TreeCostV2` estimates verification at `255 ms` for 64 rows and `350 ms` for 128 rows. The scheduler adds drafting time once. KDA ancestor masks, exact row counts, per-slot lexical bypass and fair prefill scheduling are enabled.

The separate `128K` diagnostic (`130,072` tokens) recovered `3/3` needles. Cold TTFT fell from `239,276.7 ms` (`543.6 tok/s`, pre-Wave-10 baseline) to `167,106.0 ms` (`778.4 tok/s`), a `72.2 s` reduction or `1.43×` speedup.

### Single-stream quality

Default `max` and matched `high` each passed `4/4` cases. The two tool turns form one case. Token counts are Direct / SGLang. Both Direct builds produced the same token counts, and the final tool turn reused the prefix. The SGLang column uses one historical result per workload for both effort levels.

TTFT measures client time to the first nonempty streamed token, including reasoning. E2E divides completion tokens by total request time. Decode divides `completion_tokens - 1` by the time from first to last token.

| Quality case | Metric | Zero-CUDA Direct (2027-01-02, MXFP8) | Zero-CUDA Direct (2027-01-01, MXFP8) | SGLang (BF16) | 2027-01-02 vs 2027-01-01 / SGLang |
| --- | --- | ---: | ---: | ---: | ---: |
| `python_codegen` (`max`, 5,055 / 4,384 tok) | TTFT, ms | **518.7** | 525.1 | 825.7 | 1.01× / 1.59× |
| `python_codegen` (`max`, 5,055 / 4,384 tok) | E2E (Decode), tok/s | 58.35 (58.77) | **58.45** (**58.87**) | 37.31 (37.60) | 0.998× / 1.56× |
| `math_reasoning` (`max`, 2,956 / 3,851 tok) | TTFT, ms | **441.3** | 483.2 | 719.7 | 1.09× / 1.63× |
| `math_reasoning` (`max`, 2,956 / 3,851 tok) | E2E (Decode), tok/s | 52.84 (53.32) | **52.89** (**53.41**) | 32.76 (33.00) | 0.999× / 1.61× |
| `chinese_qa` (`max`, 8,192 / 7,307 tok) | TTFT, ms | **378.7** | 379.0 | 586.0 | 1.001× / 1.55× |
| `chinese_qa` (`max`, 8,192 / 7,307 tok) | E2E (Decode), tok/s | 29.34 (29.38) | **29.45** (**29.48**) | 16.14 (16.16) | 0.996× / 1.82× |
| `multi_turn_tools` round 1 (`max`, 214 / 210 tok) | TTFT, ms | 664.0 | **659.4** | 1,104.6 | 0.993× / 1.66× |
| `multi_turn_tools` round 1 (`max`, 214 / 210 tok) | E2E (Decode), tok/s | 44.45 (52.54) | **44.75** (**52.91**) | 23.42 (26.59) | 0.993× / 1.90× |
| `multi_turn_tools` final (`max`, 118 / 182 tok) | TTFT, ms | 275.1 | **264.8** | 492.7 | 0.96× / 1.79× |
| `multi_turn_tools` final (`max`, 118 / 182 tok) | E2E (Decode), tok/s | 41.72 (**45.82**) | **41.80** (45.73) | 23.78 (26.13) | 0.998× / 1.75× |
| `python_codegen` (`high`, 2,712 / 4,384 tok) | TTFT, ms | **522.4** | 524.1 | 825.7 | 1.003× / 1.58× |
| `python_codegen` (`high`, 2,712 / 4,384 tok) | E2E (Decode), tok/s | 64.30 (65.25) | **64.74** (**65.71**) | 37.31 (37.60) | 0.993× / 1.72× |
| `math_reasoning` (`high`, 2,057 / 3,851 tok) | TTFT, ms | **440.9** | 492.0 | 719.7 | 1.12× / 1.63× |
| `math_reasoning` (`high`, 2,057 / 3,851 tok) | E2E (Decode), tok/s | **53.18** (**53.89**) | 52.95 (53.73) | 32.76 (33.00) | 1.004× / 1.62× |
| `chinese_qa` (`high`, 6,474 / 7,307 tok) | TTFT, ms | 397.0 | **378.5** | 586.0 | 0.95× / 1.48× |
| `chinese_qa` (`high`, 6,474 / 7,307 tok) | E2E (Decode), tok/s | 29.68 (29.74) | **29.72** (**29.77**) | 16.14 (16.16) | 0.999× / 1.84× |
| `multi_turn_tools` round 1 (`high`, 214 / 210 tok) | TTFT, ms | 681.2 | **672.3** | 1,104.6 | 0.99× / 1.62× |
| `multi_turn_tools` round 1 (`high`, 214 / 210 tok) | E2E (Decode), tok/s | **44.50** (**52.82**) | 44.43 (52.64) | 23.42 (26.59) | 1.002× / 1.90× |
| `multi_turn_tools` final (`high`, 171 / 182 tok) | TTFT, ms | 286.2 | **277.4** | 492.7 | 0.97× / 1.72× |
| `multi_turn_tools` final (`high`, 171 / 182 tok) | E2E (Decode), tok/s | 40.43 (43.11) | **40.66** (**43.28**) | 23.78 (26.13) | 0.994× / 1.70× |

### Single-stream decode and SHA-256 parity

Each Direct case generated `1,024` tokens. The suite immediately followed `max` and `high` quality with VRMs at `78–79 °C` (about `78.5 °C`). Wave 9B started decode with cold VRMs. Greedy `W=24` averaged `39.81` versus `42.28 tok/s` E2E under those different starting conditions. SGLang's greedy speculative cases used `3,072` tokens, and the non-speculative baseline reported Decode only.

| Direct width and sampling | Metric | Zero-CUDA Direct (2027-01-02, MXFP8) | Zero-CUDA Direct (2027-01-01, MXFP8) | SGLang (BF16) | 2027-01-02 vs 2027-01-01 / SGLang |
| --- | --- | ---: | ---: | ---: | ---: |
| Mean `W=1, T=0` | TTFT, ms | 455.3 | **446.6** | — | 0.98× / — |
| Mean `W=1, T=0` | E2E (Decode), tok/s | 21.65 (21.84) | **22.07** (**22.27**) | — (12.50) | 0.98× / 1.75× (Decode) |
| Mean `W=24, T=0` | TTFT, ms | 473.7 | **439.7** | 442.0 | 0.93× / 0.93× |
| Mean `W=24, T=0` | E2E (Decode), tok/s | 39.81 (40.54) | **42.28** (**43.05**) | 28.05 (28.15) | 0.94× / 1.42× |
| Mean `W=1, T=1.0, top_p=0.95` | TTFT, ms | **469.5** | 506.2 | — | 1.08× / — |
| Mean `W=1, T=1.0, top_p=0.95` | E2E (Decode), tok/s | 21.26 (21.45) | **21.91** (**22.12**) | — | 0.97× / — |
| Mean `W=24, T=1.0, top_p=0.95` | TTFT, ms | 468.4 | **462.6** | — | 0.99× / — |
| Mean `W=24, T=1.0, top_p=0.95` | E2E (Decode), tok/s | 35.92 (36.51) | **37.76** (**38.39**) | — | 0.95× / — |

The following greedy timings are from Wave 10.6. Each pair of rates gives E2E (Decode) in tok/s.

| Case | W=1 TTFT, ms | W=24 TTFT, ms | W=1 E2E (Decode) | W=24 E2E (Decode) |
| --- | ---: | ---: | ---: | ---: |
| `long_code_1k` | **453.5** | 461.5 | 21.97 (22.17) | **35.00** (**35.52**) |
| `deep_math_proof` | **453.8** | 481.7 | 21.54 (21.72) | **48.42** (**49.50**) |
| `structured_json_spec` | **458.6** | 477.7 | 21.44 (21.62) | **36.02** (**36.60**) |

At `W=24`, greedy decoding emitted `3.535 tok/step` and seeded sampling emitted `3.094 tok/step`. SHA-256 matched bit for bit in `6/6` width comparisons (`W=1 == W=24`), including `3/3` greedy (`T=0`) and `3/3` seeded (`T=1.0, top_p=0.95`). All `12/12` outputs also matched `d268681` across the four width and sampling combinations.

A separate unprofiled `C=1` probe with cold VRMs and `384` tokens measured `22.95–23.01 tok/s` at `W=1` (`43.46 ms/step`) and `45.83–53.79 tok/s` Decode at `W=24`.

### Concurrency at 512 tokens per stream

Batch E2E divides all completion tokens by elapsed batch time. At `C=1`, Decode reached `39.30 tok/s`. SGLang measurements stopped at `C=8`, so the `C=16` and `C=32` throughput ratios use its `49.89 tok/s` result at `C=8`.

| Streams | Metric | Zero-CUDA Direct (2027-01-02, MXFP8) | Zero-CUDA Direct (2027-01-01, MXFP8) | SGLang (BF16) | 2027-01-02 vs 2027-01-01 / SGLang |
| --- | --- | ---: | ---: | ---: | ---: |
| `C=1` | Batch E2E, tok/s | **38.03** | 35.40 | 23.38 (short) / 28.05 (long) | 1.07× / 1.36×–1.63× |
| `C=1` | Median TTFT, ms | 460.4 | 439.1 | **416.4** | 0.95× / 0.90× |
| `C=4` | Batch E2E, tok/s | **69.48** | 65.86 | 45.95 | 1.05× / 1.51× |
| `C=4` | Median TTFT, ms | 1,058.4 | **801.4** | 1,498.4 | 0.76× / 1.42× |
| `C=8` | Batch E2E, tok/s | **87.99** | 84.30 | 49.89 | 1.04× / 1.76× |
| `C=8` | Median TTFT, ms | 1,609.8 | **1,299.8** | 1,543.2 | 0.81× / 0.96× |
| `C=16` | Batch E2E, tok/s | **122.95** | 119.41 | — | 1.03× / 2.46× (`C=8`) |
| `C=16` | Median TTFT, ms | 2,538.8 | **2,468.8** | — | 0.97× / — |
| `C=32` | Batch E2E, tok/s | 153.00 | **153.60** | — | 0.996× / 3.07× (`C=8`) |
| `C=32` | Median TTFT, ms | **3,106.4** | 4,362.9 | — | 1.40× / — |

At `C=32` the VRM reached the pacing hold at `81.6 °C`. Median TTFT fell by `1,256.5 ms` (`1.40×`), while throughput fell by `0.60 tok/s` relative to Wave 9B.

In a separate `256`-token sweep starting with cool VRMs, the tiered caps and verification-only cost estimate reached `93.23 / 124.92 / 163.25 tok/s` batch E2E at `C=8 / 16 / 32`. Steady-state throughput after TTFT reached `187.5 tok/s` at `C=32`.

### Cold and changed-question retrieval through 1M

Both requests at each depth returned the exact three-needle sum and difference (`2/2` per depth, `8/8` total). Each changed question left 80 uncached tokens. Context lengths and cache counts refer to Direct. Wave 9B did not measure `65K` or `1M`.

| Context and metric | Zero-CUDA Direct (2027-01-02, MXFP8) | Zero-CUDA Direct (2027-01-01, MXFP8) | SGLang (BF16) | 2027-01-02 vs 2027-01-01 / SGLang |
| --- | ---: | ---: | ---: | ---: |
| `8K` cold TTFT, ms (tok/s), `8,192` tok | 11,010.3 (744.0) | **10,442.0** (**784.5**) | 13,554.0 (604.3) | 0.95× / 1.23× |
| `8K` warm TTFT, ms (`8,112 / 8,192` cached) | **373.3** | 389.7 | 537.0 | 1.04× / 1.44× |
| `32K` cold TTFT, ms (tok/s), `32,768` tok | **38,028.0** (**861.7**) | 38,466.5 (851.9) | 50,552.0 (648.2) | 1.01× / 1.33× |
| `32K` warm TTFT, ms (`32,688 / 32,768` cached) | 380.4 | **373.7** | 547.0 | 0.98× / 1.44× |
| `65K` cold TTFT, ms (tok/s), `65,536` tok | **78,309.3** (**836.9**) | — | 99,161.9 (660.9) | — / 1.27× |
| `65K` warm TTFT, ms (`65,456 / 65,536` cached) | **391.2** | — | 527.0 | — / 1.35× |
| `1M` cold TTFT, ms (tok/s), `1,031,168` tok | **1,580,156.1** (**652.6**) | — | Thermal trip | — / — |
| `1M` warm TTFT, ms (`1,031,088 / 1,031,168` cached) | **530.9** | — | — | — / — |

The reported cold-to-warm speedups were `29.49×` at `8K`, `99.97×` at `32K`, `200.2×` at `65K` and `2,976.2×` at `1M`. The unpaced SGLang run hit the `85.5 °C` thermal cutoff at `112,640` tokens, before it could reach `128K` or `1M`.

#### Full-depth 1M timing and hardware telemetry

- **Cold.** TTFT was `26 min 20.2 s` at `652.6 tok/s`. The `2.85×` comparison uses the pre-Wave-10 extrapolation of `~75 min` (`~227 tok/s`) for the old `O(L)` trajectory. That estimate was never a full-depth timing.
- **Warm.** Reusing `1,031,088 / 1,031,168` tokens (`99.992%`) gave `530.9 ms` TTFT. The reported effective rate of `1,942,199 tok/s` counts the entire prompt, including cached tokens.
- **Decode at depth.** The cold request generated `475` tokens at `16.63 tok/s` Decode. The warm request generated `712` tokens at `16.36 tok/s` Decode and `15.98 tok/s` E2E.
- **Thermals.** Peak VRM temperature was `77.7 °C` across the cluster and `75.0 °C` on the compact chassis, leaving `7.8–10.5 °C` below the `85.5 °C` cutoff. Peak GPU temperature was `79.0 °C`. There were zero thermal trips.
- **Memory and fabric.** Minimum host `MemAvailable` was `10.48–10.49 GiB` during the two `1M` requests and `10.63–10.67 GiB` across `8K–65K` and `C=1–32`. ConnectX-7 carried `99.99998%` of traffic over RDMA during the `1M` run, with zero link carrier changes.

### Native APIs, gateway, MCP and live cancellation

The native engine, gateway and MCP checks passed `10/10` across `/v1/chat/completions`, `/v1/messages`, `/v1/responses`, the loopback gateway on port `18017` and MCP stdio search/read. The full harness recorded `10/15` with five host GUI profile checks skipped to preserve the active local profile.

SSE keepalives arrived every `10 s` during `32K`, `128K` and `1M` prefills. `GET /v1/requests` returned HTTP `401` without authentication and `200` with either Bearer or `x-api-key` authentication. The listing exposed no prompt content. `POST /v1/cancel` returned HTTP `202` and drained an active `195,177`-token prefill in `19 ms`. The same 16 PIDs continued serving without a restart.

## Wave 9B (`opt20270101`) qualification on 2027-01-01

**All four default `max`-effort quality gates (`4/4`), all four matched `high`-effort quality gates (`4/4`), all `6/6` `W=1 == W=24` SHA-256 parity checks (greedy and seeded stochastic), all `4/4` 3-needle context retrieval checks (`8K` and `32K`), all `10/10` native engine/gateway/CLI tool checks, and both pre-run and post-run `16/16` Zero-CUDA `/proc/<pid>/maps` audits passed on the exact same 16 PIDs with zero restarts or forbidden library mappings.**

Compared against Phase 3c (`2026-12-30`), single-stream `W=1` rose `+40%` (`15.78 -> 22.07 tok/s` E2E / `22.27` Decode), `W=24` 1,024-token greedy mean jumped `+50%` (`28.20 -> 42.28 tok/s` E2E / `43.05` Decode, peaking at `52.01 E2E / 53.17 Decode` on `deep_math_proof`), `python_codegen` reached **`58.45 tok/s` E2E** at default `max` effort and **`64.74 tok/s` E2E (`65.71` Decode)** at matched `high` effort (`1.74×` vs SGLang `37.31 tok/s`), `W=24` seeded stochastic mean jumped `+56%` (`24.22 -> 37.76 tok/s` E2E), `C=32` reached **`153.60 tok/s`** (`3.08×` SGLang's `C=8` OOM ceiling), `32K` cold prefill accelerated `+29%` (`49,619 -> 38,467 ms`, `851.9 tok/s`), and minimum host `MemAvailable` improved `+1.10 GiB` to **`10.52 – 10.57 GiB`**.

### Configuration & Build Audit (`opt20270101`)

- **Model checkpoints**: `Blackfrost-Research/Kimi-K3.1-Pro-DERISKED-v2@85018f0b8b8724ae033e283a58e4562b7b6e2584` (`896` routed `MXFP4` experts, `top_k = 16`, `93` layers = `69` KDA + `24` Sparse-MLA) + `Inferact/Kimi-K3.1-Pro-DSpark@50f5a10c9385fb9a225c534dda8f7a1f5ae87110` (`5` layers, `block_size = 7`, `markov_rank = 512`), read-only (`O_RDONLY`).
- **Locked defaults**: `BACKEND=direct`, `--dense-mxfp8` (in-memory block-32 `MXFP8` non-head shared projections, lossless `BF16` target LM-head via `S16_LMHEAD_BF16=1`), online intra-island `EP=2 / MoE-TP=8` (`448` experts/island, `I_loc = 384`, `S16_MOE_EP1_TP16=0`), sharded MLA `Q-A` (`S16_MLA_QA_SHARD=1`), `SP=16` prefill (`>= 64` rows) + hybrid dual-microbatch (`S16_PREFILL_DUAL_MB=1`), DSpark taps `{75, 79, 83, 87, 91}` with conditional confidence + exact prefix-closed renewal-rate trie DP + calibrated `TreeCostV2::kCurve`, `2,200 MHz` transient GPC cap, `81.5 °C` VRM pacing, `S16_PROFILE` unset (clean production timing).
- **Offline `sm_121a` build & zero-spill audit** (CUDA `13.0.88`, `-Xptxas=-v,--warn-on-spills,--warning-as-error`):
  - `327` packaged `sm_121a` entries (`329` compiled device functions: `0` bytes stack frame, `0` spill stores, `0` spill loads, `0` compiler warnings).
  - `build/libs16_fast.so`: `6,317,640` bytes (`6.02 MiB`), SHA-256 `65f33c5f6b456bf2cfc31e1e68f83126695e343fdc5e4a5aa0e103ba3e883f4d`.
  - `build/s16-serve`: `11,628,464` bytes, SHA-256 `ba7fe5a925f020f6671462534ec2184ab3cabe5d23d169aa459be9c80828f956`.
  - `build/test_direct`: SHA-256 `4bdc25d3bee95629e2106fff3db50aa5fe06656ee789a9c75c531fc293b3b184` (PASS); `build/test_collectives_16` (PASS); `build/test_direct_gpu_parity` (100% PASS on GB10 silicon).
  - Cold startup to `/health` 200 across all 16 ranks (including intra-island `EP=2 / MoE-TP=8` shuffle): **`44.6 s`** (`ep_size=2, moe_tp_size=8, backend=direct`).
  - Pre-run (`direct-maps-opt20270101-pre.json`) & post-run (`direct-maps-opt20270101-post.json`) `/proc/<pid>/maps` audit: **`16/16` PASS**, `0` forbidden CUDA/NVIDIA library mappings, single `libs16_fast.so` SHA-256 across all 16 nodes, **identical `16/16` PIDs** pre vs post.

### Quality Gates (`4/4` Default `max` & `4/4` Matched `high`)

| Gate or Turn | Default `max` Tokens (`reas/vis`) | Default `max` TTFT ms | Default `max` E2E (Dec) tok/s | Matched `high` Tokens | Matched `high` TTFT ms | Matched `high` E2E (Dec) tok/s |
| --- | ---: | ---: | ---: | ---: | ---: | ---: |
| `math_reasoning` | `2,956` (`2,470/486`, `stop`) | **`483.2`** | `52.89` (`53.41`) | `2,057` (`stop`) | `492.0` | **`52.95`** (**`53.73`**) |
| `python_codegen` | `5,055` (`3,359/1,696`, `stop`) | `525.1` | `58.45` (`58.87`) | `2,712` (`stop`) | **`524.1`** | **`64.74`** (**`65.71`**) |
| `chinese_qa` | `8,192` (`7,754/438`, `299` chars) | `379.0` | `29.45` (`29.48`) | `6,474` (`stop`) | **`378.5`** | **`29.72`** (**`29.77`**) |
| `multi_turn_tools` Round 1 | `214` (`79/135`, 2 calls) | **`659.4`** | **`44.75`** (**`52.91`**) | `214` | `672.3` | `44.43` (`52.64`) |
| `multi_turn_tools` Final Turn | `118` (`24/94`, `781/826` cached) | **`264.8`** | **`41.80`** (**`45.73`**) | `171` (`776/821` cached) | `277.4` | `40.66` (`43.28`) |

- Peak telemetry: `max_vrm = 77.2 °C` (`max`) / `78.9 °C` (`high`), `min_avail = 10.54 GiB` (`max`) / `10.52 GiB` (`high`).

### Single-Stream 1,024-Token Decode & `W=1 == W=24` Parity (`6/6` Bit-Exact)

| Mode (`1,024` tok/case) | Mean TTFT ms | Mean E2E tok/s | Max E2E tok/s | Mean Decode tok/s | Max Decode tok/s | Emitted/step (`acc_rate`) | `W=1 == W=24` SHA-256 |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| `W=1` greedy (`T=0`) | `446.6` | `22.07` | `22.11` | `22.27` | `22.30` | `1.000` (`—`) | baseline |
| `W=24` greedy (`T=0`) | `439.7` | `42.28` | `52.01` | `43.05` | `53.17` | `3.551` (`39.9%`) | `3/3` bit-exact |
| `W=1` seeded (`T=1.0, p=0.95`) | `506.2` | `21.91` | `21.92` | `22.12` | `22.16` | `1.000` (`—`) | baseline |
| `W=24` seeded (`T=1.0, p=0.95`) | `462.6` | `37.76` | `45.64` | `38.39` | `46.53` | `3.131` (`35.4%`) | `3/3` bit-exact |

- Per-case `W=24` greedy (`1,024` tok): `long_code_1k = 37.06 E2E / 37.62 Dec (435.2 ms TTFT)`, `deep_math_proof = 52.01 E2E / 53.17 Dec (448.5 ms TTFT)`, `structured_json_spec = 37.78 E2E / 38.36 Dec (435.4 ms TTFT)`.
- Peak telemetry: `max_vrm = 77.0 °C`, `min_avail = 10.54 GiB`.

### Multi-Stream Concurrency (`512` tok/stream, 61 Streams) & Long-Context 3-Needle Retrieval (`4/4`)

| Concurrency (`512` tok/stream) | Total Tokens | Batch E2E tok/s | Median TTFT ms | `p95` E2E s | Max VRM °C | Min Avail GiB | ConnectX Share |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| `C=1` | `512` | `35.40` | `439.1` | `14.46` | `76.3` | `10.57` | `99.99983%` |
| `C=4` | `2,048` | `65.86` | `801.4` | `31.09` | `77.1` | `10.55` | `99.99989%` |
| `C=8` | `4,096` | `84.30` | `1,299.8` | `48.59` | `79.1` | `10.54` | `99.99993%` |
| `C=16` | `8,192` | `119.41` | `2,468.8` | `68.19` | `79.5` | `10.55` | `99.99995%` |
| `C=32` | `16,384` | `153.60` | `4,362.9` | `105.42` | `80.2` | `10.55` | `99.99996%` |

| Context Tier (`1,024`-tok cap) | Cold TTFT ms (prefill tok/s) | Warm TTFT ms (speedup) | Warm Cached | Warm E2E (Dec) tok/s | 3-Needle Verdicts | Max VRM / Min Avail |
| --- | ---: | ---: | ---: | ---: | ---: | ---: |
| `8K` (`8,192` tok) | `10,442.0` (`784.5`) | `389.7` (`26.79×`) | `8,112 / 8,192` | `56.61` (`59.63`) | 2/2 PASS | `78.9 °C` / `10.56 GiB` |
| `32K` (`32,768` tok) | `38,466.5` (`851.9`) | `373.7` (`102.93×`) | `32,688 / 32,768` | `51.66` (`54.21`) | 2/2 PASS | `76.2 °C` / `10.55 GiB` |

### Agent Tools Suite Boundary (`bench-tools-opt20270101.json`)

- **Native engine, loopback gateway, and Claude Code CLI checks (`10/10` PASS)**: `chat_auto`, `chat_required_45_sse` (45 tools + reasoning), `chat_parallel_sse`, `chat_deferred_schema` (JSON Schema grammar), `chat_none`, `chat_named_nested`, `responses_stream_and_replay`, `messages_chain_and_count` (6-round chain + error recovery + `/v1/messages/count_tokens`), `gateway_chain_and_count`, and `claude_code_read`.
- **External desktop GUI & upstream search checks (`0/5` — external environment)**: `apps_before` / `apps_after` failed solely because the macOS Claude Desktop GUI app was not open during the headless qualification run (`pgrep -x Claude`), and the three live web-search checks (`claude_code_web`, `orca_sdk_web`, `claude_desktop_stdio_web`) failed solely because the external Bing RSS search endpoint returned unrelated `weak_match` links containing zero `python.org` URLs at test time (`desktop_web.py` confirmed zero gateway errors).

### `opt20270101` Receipts

Recorded in the private ops results directory (`bench-quality-opt20270101.json`, `bench-quality-opt20270101-high.json`, `bench-decode-opt20270101.json`, `bench-concurrency-opt20270101.json`, `bench-context-opt20270101.json`, `bench-tools-opt20270101.json`, `direct-maps-opt20270101-pre.json`, `direct-maps-opt20270101-post.json`). Matched `BF16`-dense mode (`--bf16-dense`) and full-depth `1,048,576`-token cold retrieval were `not measured` on this build.

## Phase 3c qualification on 2026-12-30

**Restoring the wide MoE threshold to 33 pairs per active local expert
left default `max` quality at 3/4.** Math, Python and multi-turn tools
passed. Chinese QA returned the same 15 Chinese characters as Phase 3b.
A [separate width-1 run](#width-1-diagnostic-at-max-effort) passed
**4/4** at the same effort with 665 Chinese characters. Decode parity
passed 6/6, retrieval 4/4 and agent checks 15/15. The same 16 ranks
passed both Zero-CUDA audits.

The Mac client repeated the [Phase 3b setup](#scope-and-method) and
suite order on the 16-rank Direct service. Kimi K3.1 Pro
(`85018f0b8b87`) used MXFP8 dense projections, MXFP4 experts, EP8/TP2
and DSpark (`50f5a10c9385`).
All rates count completion tokens over end-to-end wall time. TTFT
measures the first nonempty streaming delta, including reasoning.

### Chinese QA at default effort

`bench.py quality` recorded no request overrides. The verdict comes
from the four gates in the receipt. The command itself exited zero.
Chinese QA reused 74 of 199 prompt tokens. The 125 remaining tokens
plus three engine rows ran in 414.79 ms on rank zero, with 698
collective calls, reduce-scatter and no KV broadcast.

| Default run | Reasoning tokens | Visible tokens | Chinese characters | Quality |
|---|---:|---:|---:|---:|
| Phase 3c | 8,170 | 22 | 15 | 3/4 |
| Phase 3b | 8,170 | 22 | 15 | 3/4 |
| Phase 2 | 7,406 | 786 | 518 | 4/4 |

All three answers reached the 8,192-token limit. The gate requires
at least 120 Chinese characters and a relevant technical term. The
reasoning, visible and combined SHA-256 digests matched Phase 3 and
Phase 3b exactly. All three differed from Phase 2. Math, Python and
both measured tool turns matched both earlier runs.

Each rank's [MoE selector](architecture.md#35-batched-layer-execution)
counts pairs assigned to its local experts. The change affects eligible
passes with a local mean of at least 16 and less than 33. The trace
records packed rows, so it cannot establish which ranks met this
condition. In both builders' synthetic 128-row
tests the local count was 249 pairs across 28 active experts. Forced
narrow, forced wide and automatic output matched bit for bit on that
fixture.

| Gate or turn | Tokens | Reasoning | Reused | tok/s | TTFT ms | Phase 3b ms |
|---|---:|---:|---:|---:|---:|---:|
| Math | 2417 | 1999 | 0 | 33.90 | 472.96 | 472.86 |
| Python | 3341 | 2078 | 74 | 39.34 | 588.19 | 644.35 |
| Chinese QA | 8192 | 8170 | 74 | 16.62 | 428.81 | 499.80 |
| Tool first | 214 | 79 | 0 | 21.60 | 688.89 | 672.44 |
| Tool final | 184 | 24 | 782 | 23.21 | 335.56 | 385.11 |

### Width 1 diagnostic at max effort

On the same 16 processes, `bench.py quality --quality-width 1` passed
**4/4**. The only request override was `max_spec_tree_nodes=1`.
Both runs used the default `max` effort, temperature zero, seed 42 and
the same 8,192-token limit for Chinese QA. The service retained its
width cap of 24.

| Chinese QA | Default width | Width 1 |
|---|---:|---:|
| Prompt / reused tokens | 199 / 74 | 199 / 74 |
| Prefill rows | 128 | 128 |
| Forward ms | 414.790 | 406.993 |
| Client TTFT ms | 428.81 | 420.78 |
| Completion tokens | 8,192 | 8,102 |
| Reasoning / visible tokens | 8,170 / 22 | 7,070 / 1,032 |
| Chinese characters | 15 | 665 |
| Finish reason | `length` | `stop` |

The default run used 4–24 rows across 62 sampled Chinese QA decode
steps. All 127 samples at width 1 used one row and recorded zero draft
time. The width-1 answer differed from both the default and Phase 2
in all three digests. The six shorter parity comparisons below do not
extend to this prompt. The traces do not identify the first divergent
token or the operation that changed it.

### Decode, concurrency and retrieval

All **6/6** W=1 and W=24 pairs matched in completion length, finish
reason and all three text digests. Each width also matched its Phase 2
and Phase 3b outputs. The three cases ran for 1,024 tokens each at
temperature zero and with seeded sampling (temperature 1, top-p 0.95,
seed 42). The table shows three-case means.

| Sampling | Width | Phase 3c tok/s | Phase 3c TTFT ms | Phase 3b tok/s | Phase 3b TTFT ms |
|---|---:|---:|---:|---:|---:|
| Greedy | 1 | 15.78 | 485.63 | 15.70 | 488.83 |
| Greedy | 24 | 28.20 | 499.45 | 28.24 | 513.12 |
| Seeded | 1 | 15.66 | 488.36 | 15.61 | 510.08 |
| Seeded | 24 | 24.22 | 501.66 | 24.28 | 533.80 |

All **61 streams** completed 512 tokens each at temperature zero. The
rank-zero trace and server counters agreed on one prefill pass per
level. Rates cover the entire burst and TTFT is the median across
streams. Each level ran once.

| C | Rows | Phase 3c tok/s | Phase 3c TTFT ms | Phase 3b tok/s | Phase 3b TTFT ms |
|---|---:|---:|---:|---:|---:|
| 1 | 126 | 27.61 | 543.96 | 29.50 | 608.92 |
| 4 | 495 | 50.85 | 897.06 | 52.40 | 895.08 |
| 8 | 996 | 65.65 | 1,627.22 | 69.38 | 1,560.62 |
| 16 | 1992 | 95.80 | 2,950.22 | 95.21 | 2,968.18 |
| 32 | 3984 | 130.85 | 5,428.81 | 132.01 | 5,435.51 |

All **4/4** retrieval requests found all three needles with a 1,024-token
output limit. Both cold prompts started with zero cached tokens.
Changing the question left 80 uncached prompt tokens plus three engine
rows in each warm request.

| Context | Cold TTFT ms | Warm TTFT ms | Warm cached | Cold / warm tokens | Needles |
|---|---:|---:|---:|---:|---:|
| 8K | 12,249.84 | 422.71 | 8112 | 366 / 533 | 3/3 each |
| 32K | 49,618.74 | 404.00 | 32688 | 406 / 499 | 3/3 each |

The separate `verify_agent_tools.py` run passed **15/15** in one
invocation.

### Build and deployment

The 120 build inputs matched on the Mac and both builders. The only
change from Phase 3b was `kMoeWideMinRowsPerExpert` in
[`s16_kernels.cuh`](../include/s16_kernels.cuh). The 96-row SP=16
threshold and the 256-row compact MLA broadcast threshold stayed in
place. The 16-node launcher now defaults to 4,800 rows for Direct and
2,048 for CUDA. The Mac service inherits these defaults.

Mac `make BUILD_DIR=build/phase3c test-all`, 11 ops tests and six
launcher argument checks passed. Both builds passed the 284-entry SM121a audit,
`check-direct` with 512 stepped handoffs, full GB10 GPU parity and
a separate MoE repeat.

| OpenRM build | Engine SHA-256 |
|---|---|
| 580.196.07 | `39a697f1432b67f260570463fdb5653c12a5e98e645df113103353efed60f8c3` |
| 620.73.04 | `313fe3e5ce3d7da584cb210da9a7da469c855670c5d9fa9d82c68fa23cb86146` |

All 16 ranks ran the audited 580 build, including the rank on 620.
Startup provisioned the full 4,800 rows with MLA query replication
and no chunk override. The rank-zero trace showed reduce-scatter and
owner gather/scatter for all 29 prefills from 96 to 255 rows. All 25
prefills at or above 256 rows used compact KV broadcast.

Before and after the five suites, the same **16/16** processes passed
the Zero-CUDA audit. Each mapped engine matched the device, inode and
SHA-256 of the deployed file. All `/proc/<pid>/maps` checks found
verbs and mlx5 and no forbidden CUDA or NVIDIA libraries.

Across 64 HCAs, the same direct pair seen in Phase 3b recorded two
out-of-sequence events, two packet sequence errors and 30 adaptive
retransmissions. There were no exhausted retries, buffer errors,
interface errors or drops during the five suites. These interval
counters cannot identify a triggering request.

The width-1 diagnostic passed both mapping audits on the same processes.
All ten monitored counters stayed flat on all 64 HCAs during that run.
The final health check found 16 ranks, 64 active rails, no pending
requests, active slots or RDMA faults, and a ready Mac gateway.

### Archived Phase 3c README figures

The original comparison also reported these Direct rates. The greedy cases used `W=24` and `1,024` completion tokens each.

| 2026-12-30 workload | TTFT, ms | E2E, tok/s | Decode, tok/s |
| --- | ---: | ---: | ---: |
| `python_codegen` (`high`, 2,399 tokens) | 772.7 | 48.02 | 48.90 |
| `python_codegen` (`max`) | 588.2 | 39.34 | 39.67 |
| `math_reasoning` (`max`) | 473.0 | 33.90 | 34.18 |
| `chinese_qa` (`max`) | 428.8 | 16.62 | 16.63 |
| `multi_turn_tools` round 1 | 688.9 | 21.60 | 24.08 |
| `multi_turn_tools` final | 335.6 | 23.21 | 24.57 |
| `long_code_1k` | 469.2 | 26.63 | 26.94 |
| `deep_math_proof` | 549.5 | 35.04 | 35.68 |
| `structured_json_spec` | 479.7 | 22.93 | 23.15 |

Mean Decode was `15.88 tok/s` for greedy `W=1`, `28.59 tok/s` for greedy `W=24` and `24.51 tok/s` for seeded `W=24`. Cold startup took `34.2 s`. The `5.49 MiB` engine packaged `284` entries. The reported ranges were `9.42–10.55 GiB` for minimum available memory and `73.8–77.7 °C` for peak VRM temperature.

### Phase 3c receipts

The private ops index `direct-index-20261230-p3c.json` records 21
receipts and the final health check. Its SHA-256 is
`0cbf993577617dd68bdc4ead42e8af3ae09504b43fe35a9efc0892474dfe200c`.

- `20261230-p3c-mx` covers the five suites, launch arguments, process
  maps, counters, rank-zero profile and review. The default verdict is
  in `bench-quality-20261230-p3c-mx.json`.
- `20261230-p3c-w1` covers the separate diagnostic, maps, counters and
  cumulative profile. The width-1 verdict is in
  `bench-quality-20261230-p3c-w1.json`.
- `direct-build-20261230-p3c.json` and `direct-checks-20261230-p3c.json`
  cover both builders and Mac checks. `direct-maps-20261230-p3c-original.json`
  covers the outgoing Phase 3b deployment.

## Phase 3b qualification on 2026-12-30

**Restoring SP=16 at 96 rows reduced mean forward time at all 15
matched sizes in the 96–255 row range. Default `max` quality remained
at 3/4.**
The 128-row Chinese QA prefill recovered its Phase 2 latency, but the
answer matched Phase 3 exactly. Mean decode TTFT fell 1.9%, from
521.18 to 511.46 ms. Width parity passed 6/6, retrieval 4/4 and agent
checks 15/15. The same 16 processes passed both Zero-CUDA audits.

### Scope and method

Only the scheduler and GPU runner thresholds for sequence-parallel
prefill changed. Both count real packed rows. The compact MLA KV
broadcast still starts at 256 rows. The build retains stepped GPPut
doorbells, BF16 OwnerCache without expansion, wide MoE at 16 pairs per
active expert, sliding HTTP burst coalescing and one-block DSpark with
BF16 Markov weights and a width cap of six at C=4.

The [Phase 3 setup](#setup-and-timing) was unchanged, including Kimi
K3.1 Pro (`85018f0b8b87`), DSpark (`50f5a10c9385`), Direct MXFP8 dense
projections, MXFP4 experts, EP8/TP2, 32 slots, 4,800 prefill rows and
replicated MLA query projections. The Mac client ran concurrency,
context, default quality, decode and agent verification in that order.
TTFT measures time to the first nonempty streaming delta, including
reasoning. Rates count completion tokens over end-to-end wall time.

### Default quality

`bench.py quality` recorded **3/4** with no request overrides. Math,
Python and multi-turn tools passed. Chinese QA reused 74 of 199 prompt
tokens, leaving 125 prompt tokens plus three engine rows. Its 128-row
forward used 698 collective calls with reduce-scatter and no broadcast.
The forward fell from 444.17 to 412.645 ms. Client TTFT for this one
request rose from 458.01 to 499.80 ms.

The answer reached the 8,192-token limit with 8,170 reasoning tokens
and 22 visible tokens. It contained 15 Chinese characters, below the
120-character minimum. Phase 2 had 7,406 reasoning tokens, 786 visible
tokens and 518 Chinese characters. The reasoning, visible and combined
SHA-256 digests all matched Phase 3 for Chinese QA. The other four
measured turns matched both phases. Restoring SP=16 alone did not
recover the Phase 2 answer. The quality command exited zero, so the
verdict above uses the recorded gate results.

| Gate or turn | Tokens | Reasoning | Reused | tok/s | TTFT ms | Phase 3 ms |
|---|---:|---:|---:|---:|---:|---:|
| Math | 2417 | 1999 | 0 | 33.74 | 472.86 | 511.64 |
| Python | 3341 | 2078 | 74 | 39.27 | 644.35 | 648.45 |
| Chinese QA | 8192 | 8170 | 74 | 16.63 | 499.80 | 458.01 |
| Tool first | 214 | 79 | 0 | 21.56 | 672.44 | 734.53 |
| Tool final | 184 | 24 | 782 | 23.28 | 385.11 | 291.91 |

An unchanged default repeat after the other suites also scored **3/4**.
Chinese QA ran the same 128 rows in 406.414 ms with 420.32 ms client
TTFT. Its three digests and token counts matched the first run.
The first tool turn's combined digest changed on repeat, while its
reasoning and visible digests matched. The tool gate passed both times.
The separate `verify_agent_tools.py` suite passed **15/15** in one
invocation.

### Matched short prefills

These are mean forward times on rank zero for packed prefill sizes
from 96 to 149 rows present in all three MXFP8 runs. Parentheses give
sample counts. Changes use unrounded timings. The measurements exclude
client overhead, streaming and decode forwards of the same size.

| Packed rows | Phase 3b ms (n) | Phase 3 ms (n) | Phase 2 ms (n) | Change vs Phase 3 ms |
|---|---:|---:|---:|---:|
| 106 | 391.52 (1) | 410.15 (1) | 395.48 (1) | -18.63 |
| 126 | 517.92 (1) | 540.50 (1) | 534.98 (1) | -22.58 |
| 128 | 412.645 (1) | 444.17 (1) | 412.82 (1) | -31.52 |
| 139 | 460.12 (1) | 495.04 (1) | 467.69 (1) | -34.92 |
| 141 | 458.93 (8) | 495.08 (8) | 463.00 (8) | -36.15 |
| 145 | 467.24 (1) | 487.61 (1) | 466.50 (1) | -20.38 |
| 148 | 452.87 (1) | 502.14 (1) | 464.60 (1) | -49.26 |
| 149 | 481.34 (4) | 516.99 (4) | 486.47 (4) | -35.65 |

In the full run all 29 prefills from 96 through 255 rows used
reduce-scatter and BF16 owner gather/scatter, with 698–699 collective
calls per captured forward and no KV broadcast. All 25 prefills at
256 rows or more used broadcast. The seven full 4,800-row chunks
averaged 1,479.77 ms in MLA, including 87.05 ms in broadcast.

The eight sizes above improved by 18.63–49.26 ms versus Phase 3.
The 120-row sample had no Phase 3 match, and the Phase 3 run's 119-row
sample had no Phase 3b match. At the seven other shared sizes (170,
171, 172, 191, 217, 226 and 227 rows), mean forward times fell by
40.26–69.87 ms. These comparisons match row counts across the full
runs. They do not control for differences in the agent requests.

### Width parity and time to first token

All **6/6** W=1 versus W=24 pairs matched in completion count, finish
reason and SHA-256 digests of reasoning, visible and combined text.
Each request produced 1,024 tokens. Greedy used temperature zero.
Seeded sampling used temperature 1, top-p 0.95 and seed 42.
The rates and TTFTs average the same three cases as Phase 3.

Across 12 requests, **8 had lower TTFT**. The four 149-row requests
improved from 532.08 to 496.79 ms on average. The eight 141-row
requests averaged 518.79 ms, up from 515.73 ms despite faster engine
forwards. These single runs do not establish a consistent client
latency gain for every shape.

| Sampling | Width | Phase 3b tok/s | Phase 3b TTFT ms | Phase 3 tok/s | Phase 3 TTFT ms |
|---|---:|---:|---:|---:|---:|
| Greedy | 1 | 15.70 | 488.83 | 15.75 | 523.20 |
| Greedy | 24 | 28.24 | 513.12 | 28.16 | 530.06 |
| Seeded | 1 | 15.61 | 510.08 | 15.64 | 514.19 |
| Seeded | 24 | 24.28 | 533.80 | 24.23 | 517.26 |

### Concurrent requests and context

All 61 greedy streams completed 512 tokens each. The rank-zero trace
and prefill counters agreed on one prefill pass per level. Each rate
covers the whole group and TTFT is the median across its streams.
Only C=1 fell in the changed row range. Each level ran once.

| C | Rows | Phase 3b tok/s | Phase 3b TTFT ms | Phase 3 tok/s | Phase 3 TTFT ms |
|---|---:|---:|---:|---:|---:|
| 1 | 126 | 29.50 | 608.92 | 20.46 | 552.16 |
| 4 | 495 | 52.40 | 895.08 | 51.26 | 856.69 |
| 8 | 996 | 69.38 | 1,560.62 | 67.95 | 1,574.84 |
| 16 | 1992 | 95.21 | 2,968.18 | 93.08 | 3,020.40 |
| 32 | 3984 | 132.01 | 5,435.51 | 131.23 | 5,451.40 |

All four three-needle checks passed with a 1,024-token output limit.
The cold requests had no cache hits. Changing the question left 80
uncached prompt tokens and three engine rows in each warm request.

| Context | Cold TTFT ms | Warm TTFT ms | Warm cached | Cold / warm output tokens | Needles |
|---|---:|---:|---:|---:|---:|
| 8K | 12,254.94 | 411.38 | 8112 | 376 / 573 | 3/3 each |
| 32K | 49,466.85 | 399.65 | 32688 | 434 / 541 | 3/3 each |

### Builds and deployment

All 120 build inputs matched on the Mac and both builders. Relative to
the Phase 3 manifest only the two runtime files and two tests changed.
Mac `make BUILD_DIR=build/phase3b test-all` passed. The offline test
checks the scheduler and both gates in the generated Direct runner.
Both builders passed `audit` for 284 SM121a entries,
`check-direct` including 512 stepped handoffs, the full GPU parity suite
and the MoE repeat. SP router parity now includes 128, 255 and 256 rows.
All eight six-head groups in the 256-row MLA packet test matched the
owner result bit for bit.

| OpenRM build | Engine SHA-256 |
|---|---|
| 580.196.07 | `54ebe989be46304b5a266dd32ace1054ae1ed6556cf9a2890a0a0b2b7bf014f8` |
| 620.73.04 | `8450f2f880632abc19cf4ebe2d05e3e18bf24703e412c2e08586df92c09e9f34` |

All 16 ranks ran the audited 580 build, including the rank on 620.
Before and after the five suites, the audit matched each mapped engine
to the on-disk device and inode and verified its SHA-256. All 16 PIDs
stayed the same. Each `/proc/<pid>/maps` contained verbs and mlx5 and
no forbidden CUDA or NVIDIA libraries.

Across 64 HCAs, the same direct pair as in Phase 3 recorded three
out-of-sequence events, three packet sequence errors and 42 adaptive
retransmissions during the full run. Switch counters stayed flat.
There were no exhausted retries, buffer errors, interface errors or
drops. These interval counters cannot identify a triggering request.

The quality repeat passed both mapping audits on the same 16 processes.
All ten monitored counters stayed flat on all 64 HCAs during the repeat.
The final check found all 64 rails active, the Direct MXFP8 service
healthy with zero pending requests, active slots or RDMA faults, and
the Mac gateway ready.

### Phase 3b receipts

The private ops index `direct-index-20261230-p3b.json` records 21
receipts and the final health check. Its SHA-256 is
`46a7edad64991769a1def54dbac140f362d097f45653dc5da0bc061bc86d1240`.

- `20261230-p3b-mx` covers the five benchmark receipts, before/after
  maps, pre/post counters, rank-zero profile and review.
- `20261230-p3b-repeat` covers the default quality repeat, maps,
  counters, cumulative profile and review. The tables above use only
  the first run.
- `direct-build-20261230-p3b.json` and `direct-checks-20261230-p3b.json`
  record the builds and Mac tests. `direct-maps-20261230-p3b-original.json`
  covers the outgoing Phase 3 processes before deployment.

## Phase 3 qualification on 2026-12-30

**The default MXFP8 run passed 3/4 quality gates, 6/6 width comparisons,
4/4 retrieval checks, 15/15 agent checks and both 16-rank Zero-CUDA
audits.** Chinese QA also missed the gate on an unchanged repeat and
with prefix caching disabled. A separate run with `high` reasoning
effort passed 4/4. The default remains `max`.

All four multi-stream bursts reached the engine in one prefill pass.
C=32 reached 131.23 tok/s at 5.45 s median TTFT. Cold TTFT fell about
12% at both context lengths. Short prefills and one-row decode were
slower than Phase 2. Both RDMA smoke tests passed with zero counter
changes, but one direct link recorded retransmissions during inference.

### Setup and timing

The 16-rank Direct server used the [documented checkpoints](running-spark16.md)
for Kimi K3.1 Pro (`85018f0b8b87`) and DSpark (`50f5a10c9385`).
The engine used EP8/TP2, MXFP4 experts, 32 slots,
a 1,048,576-token context limit and a 1,049,600-token KV pool. Each launch
provisioned all 4,800 requested prefill rows. Both dense modes used the same executable,
profiling, pinned mappings, `S16_DIRECT_RETAIN_L1=1`, a 2,200 MHz GPC cap
and the same SSH tunnel for this historical measurement. The current launcher
uses direct LAN access. The MXFP8 suite ran concurrency, context, quality,
decode and the agent verifier in that order. A separate BF16-dense launch
ran concurrency and decode. The comparison changes dense precision and
restarts the service. It does not isolate the effect of any one patch.

All throughputs below count completion tokens over end-to-end wall time.
TTFT measures the first nonempty streaming delta, including reasoning.
Each concurrency level ran once with greedy decoding and 512 tokens
per stream. The throughput covers the whole group and TTFT is the
median across streams. Each batch row count comes from rank zero
and is checked against the server's prefill-token counter.

### Concurrent requests

| C | MXFP8 rows | tok/s | TTFT ms | Phase 2 tok/s | Phase 2 ms | BF16 rows | BF16 tok/s | BF16 ms |
|---|---:|---:|---:|---:|---:|---:|---:|---:|
| 1 | 126 | 20.46 | 552.16 | 22.40 | 543.38 | 126 | 25.14 | 551.80 |
| 4 | 495 | 51.26 | 856.69 | 45.91 | 977.26 | 495 | 51.32 | 1,031.14 |
| 8 | 996 | 67.95 | 1,574.84 | 66.70 | 2,040.45 | 996 | 68.59 | 1,756.97 |
| 16 | 1992 | 93.08 | 3,020.40 | 94.76 | 3,571.86 | 1992 | 95.30 | 3,217.23 |
| 32 | 3984 | 131.23 | 5,451.40 | 131.53 | 6,299.18 | — | — | — |

The matched BF16-dense check stopped at C=16. All 29 streams
finished, with one prefill pass at each level. BF16-dense had
slightly higher throughput at all three multi-stream levels and
higher median TTFT. Different dense precision can change the
generation, so identical token limits do not imply identical work.

The idle HTTP driver now waits up to 2 ms after the first short text
request becomes ready. For a burst it waits for outstanding parsers
and 2.5 ms of quiet after the last arrival, capped at 22 ms from the
first request. A single-slot server skips the wait. With active
decodes, only the existing 1.5 ms parser wait applies.

All 61 MXFP8 streams finished. All four multi-stream levels fit a
single pass. Phase 2 took two passes at C=8, 16 and 32. Median TTFT
fell at all four multi-stream levels, by 22.8% at C=8 and 13.5%
at C=32. Throughput improved at C=4 and C=8 and declined slightly
at C=16 and C=32. The C=32 result is below 240 tok/s and above
2,500 ms. One burst per level cannot establish a 100% coalescing
probability under other arrival patterns.

### Context retrieval

Each request tested three needles with a 1,024-token output limit.
Both questions at both lengths passed. The warm requests changed the
question and ran the final 80 prompt tokens plus three engine rows.
The 8K cold pass used 4,800 + 3,395 rows. At 32K six full chunks
preceded the final 3,971 rows.

| Length | Cached | Rows | Output | TTFT ms | Phase 2 ms | tok/s | 3 needles |
|---|---:|---:|---:|---:|---:|---:|---:|
| 8K cold | 0 | 8195 | 376 | 12,250.38 | 13,885.61 | 16.52 | Pass |
| 8K warm | 8112 | 83 | 511 | 397.18 | 397.09 | 30.71 | Pass |
| 32K cold | 0 | 32771 | 309 | 49,543.92 | 56,052.51 | 5.00 | Pass |
| 32K warm | 32688 | 83 | 504 | 406.84 | 418.09 | 29.77 | Pass |

### Deterministic quality and tools

The initial MXFP8 run passed **3/4** gates. Math, Python and both tool
turns matched Phase 2's combined text digests. Chinese QA reached the
8,192-token limit with 8,170 reasoning tokens and only 22 visible
tokens. It produced 15 Chinese characters. The check requires at least
120 and a relevant technical term. In Phase 2 it produced 518 characters
at the same limit. The benchmark returned exit code zero despite
the missed gate. The table uses the recorded verdict and metrics.

| Gate or turn | Tokens | Reasoning | Reused | tok/s | TTFT ms | Phase 2 tok/s | Phase 2 ms |
|---|---:|---:|---:|---:|---:|---:|---:|
| math_reasoning | 2417 | 1999 | 0 | 33.96 | 511.64 | 33.25 | 564.54 |
| python_codegen | 3341 | 2078 | 74 | 39.31 | 648.45 | 39.21 | 631.66 |
| chinese_qa | 8192 | 8170 | 74 | 16.62 | 458.01 | 16.83 | 422.29 |
| Tool first | 214 | 79 | 0 | 21.29 | 734.53 | 20.90 | 724.95 |
| Tool final | 184 | 24 | 782 | 23.26 | 291.91 | 22.83 | 292.87 |

Repeating the same default `bench.py quality` command after the other
suites, on the same processes, again yielded **3/4**. The Chinese
request reused 74 of 199 prompt tokens both times, the same hit as
Phase 2. Both Chinese outputs matched in all three digests. The
128-row prefill ran below the threshold for the compact KV broadcast.
The traces do not isolate the cause of the different generation from
Phase 2.

A separate MXFP8 launch with `--no-prefix-cache` also scored **3/4**.
Chinese QA ran 202 rows and matched all three original Phase 3 digests.
Turning off prefix reuse did not recover the missed gate.

The separate `verify_agent_tools.py` run passed **15/15** in one
invocation. Its agent checks are independent of the technical QA gate.

On the restored MXFP8 service, `bench.py quality --quality-effort high`
passed **4/4**. This request override changes the K3.1 prompt from its
default `max` effort. Chinese QA stopped naturally after 5,930 tokens,
including 5,104 reasoning tokens and 826 visible tokens with 576 Chinese
characters. The service default and the verifier are unchanged. The
following three controls are separate from the original suite.

| Control | Gate or turn | Tokens | Reasoning | Reused | tok/s | TTFT ms |
|---|---:|---:|---:|---:|---:|---:|
| Default repeat | math_reasoning | 2417 | 1999 | 0 | 33.89 | 583.10 |
| Default repeat | python_codegen | 3341 | 2078 | 74 | 39.33 | 646.90 |
| Default repeat | chinese_qa | 8192 | 8170 | 74 | 16.60 | 512.88 |
| Default repeat | Tool first | 214 | 79 | 0 | 21.56 | 666.15 |
| Default repeat | Tool final | 184 | 24 | 782 | 23.27 | 289.57 |
| Cache off | math_reasoning | 2417 | 1999 | 0 | 33.82 | 580.12 |
| Cache off | python_codegen | 3341 | 2078 | 0 | 39.23 | 722.06 |
| Cache off | chinese_qa | 8192 | 8170 | 0 | 16.62 | 626.92 |
| Cache off | Tool first | 214 | 79 | 0 | 21.37 | 671.74 |
| Cache off | Tool final | 194 | 24 | 0 | 19.42 | 1,468.13 |
| High effort | math_reasoning | 2523 | 1866 | 0 | 32.44 | 586.56 |
| High effort | python_codegen | 2399 | 1356 | 75 | 48.02 | 772.65 |
| High effort | chinese_qa | 5930 | 5104 | 75 | 16.76 | 453.17 |
| High effort | Tool first | 214 | 79 | 0 | 22.13 | 686.15 |
| High effort | Tool final | 188 | 24 | 782 | 21.70 | 291.54 |

### Width parity and decode

Each case used a 1,024-token limit at W=1 and W=24. Greedy used
temperature zero. Seeded sampling used temperature 1, top-p 0.95
and seed 42. The comparison checks completion counts, finish reasons
and separate SHA-256 digests for reasoning, visible and combined
text. It compares widths within one dense mode. The first table
reports arithmetic means of the three end-to-end rates in tok/s.
The second gives individual rates and TTFT in ms.

| Mode | Greedy W1 | Greedy W24 | Seeded W1 | Seeded W24 |
|---|---:|---:|---:|---:|
| Phase 2 | 15.86 | 27.90 | 15.74 | 23.77 |
| MXFP8 | 15.75 | 28.16 | 15.64 | 24.23 |
| BF16 | 13.71 | 25.67 | 13.64 | 24.45 |

| Mode | Case | W1 tok/s | W1 ms | W24 tok/s | W24 ms | Output |
|---|---:|---:|---:|---:|---:|---:|
| MXFP8 greedy | long_code_1k | 15.75 | 519.19 | 26.66 | 542.44 | 1024 |
| MXFP8 greedy | deep_math_proof | 15.73 | 529.46 | 34.96 | 534.65 | 1024 |
| MXFP8 greedy | structured_json_spec | 15.76 | 520.94 | 22.87 | 513.09 | 1024 |
| MXFP8 seeded | long_code_1k | 15.66 | 499.47 | 19.70 | 511.46 | 1024 |
| MXFP8 seeded | deep_math_proof | 15.61 | 532.05 | 31.65 | 532.15 | 1024 |
| MXFP8 seeded | structured_json_spec | 15.64 | 511.05 | 21.35 | 508.17 | 1024 |
| BF16 greedy | long_code_1k | 13.71 | 501.39 | 21.37 | 500.45 | 1024 |
| BF16 greedy | deep_math_proof | 13.69 | 546.75 | 33.13 | 519.25 | 1024 |
| BF16 greedy | structured_json_spec | 13.72 | 498.69 | 22.50 | 494.60 | 1024 |
| BF16 seeded | long_code_1k | 13.65 | 493.82 | 20.46 | 504.31 | 1024 |
| BF16 seeded | deep_math_proof | 13.62 | 518.41 | 32.04 | 534.52 | 1024 |
| BF16 seeded | structured_json_spec | 13.64 | 536.07 | 20.85 | 569.68 | 1024 |

Both modes passed **6/6** comparisons. Every request produced 1,024
completion tokens. For dense BF16, W=24 greedy averaged 3.091 emitted
tokens per step, counting prefill. Its 991 post-prefill steps averaged
123.94 ms, including streaming.

### Speculative decoding

Serving now requests one neural draft block. It keeps BF16 Markov W2
and fusion weights and permits lexical extensions through width 24.
The caps are 24 for one stream, 6 for two to four, and 4 from five
through 32. The single-stream admission threshold is bounded at
0.24–0.26. The initial cost model assumes 50 ms at one row, 6 ms
per additional row through eight and 2.6 ms thereafter. It adapts
the base using observed verification times with an EWMA weight of
0.15. The initial 50 ms is an estimate.

For MXFP8 greedy W=24, 897 post-prefill steps averaged 123.62 ms,
down from 127.60 ms in Phase 2. This estimate subtracts each TTFT and
one prefill step per request and includes streaming. Counting all 900
steps, emissions fell from 3.491 to 3.413 tokens per step. The small
gain in end-to-end throughput leaves a large gap to 58 tok/s. The
rank-zero trace sampled eight single-stream steps at 24 rows, with
3.25 emitted tokens per step. This sample spans multiple workloads.

### What the profiles measure

For captured graphs the host fills the ring once, publishes the first
entry and advances GPPut with a new MMIO doorbell after each collective.
The 419-handoff path no longer polls a host acknowledgement semaphore
in the GPU pushbuffers. Queue ticket ordering, independent GPU tails
and final completion still have synchronization. Aborting retires only
the submitted prefix. The sampled forward times below cover whole
forwards, including collectives. They cannot assign a microsecond cost
to the former semaphore polls.

The table gives rank-zero means with sample counts in parentheses.
Decode samples include only non-prefill forwards with 419 collective
calls. They exclude longer DSA runs with 443 calls. The prefill
comparison uses row counts common to both MXFP8 runs from 96 to 149.
The profiler samples decode and records every prefill. These are
measurements of the integrated builds under different request mixes.

| Rows | Phase 2 ms (n) | MXFP8 ms (n) | BF16 ms (n) |
|---|---:|---:|---:|
| 1 decode | 62.55 (49) | 63.31 (48) | 72.45 (49) |
| 6 decode | 97.12 (8) | 98.48 (10) | 100.35 (9) |
| 8 decode | 108.51 (18) | 111.86 (13) | 115.30 (3) |
| 24 decode | 182.10 (2) | 192.85 (6) | 199.23 (2) |
| 106 prefill | 395.48 (1) | 410.15 (1) | — |
| 119 prefill | 399.60 (1) | 413.13 (1) | — |
| 126 prefill | 534.98 (1) | 540.50 (1) | 537.74 (1) |
| 128 prefill | 412.82 (1) | 444.17 (1) | — |
| 139 prefill | 467.69 (1) | 495.04 (1) | — |
| 141 prefill | 463.00 (8) | 495.08 (8) | 489.70 (8) |
| 145 prefill | 466.50 (1) | 487.61 (1) | — |
| 148 prefill | 464.60 (1) | 502.14 (1) | — |
| 149 prefill | 486.47 (4) | 516.99 (4) | 508.29 (4) |

The host-stepped path did not deliver the predicted 10 ms gain at
M=1 or M=8. Raising the SP=16 threshold to 256 removed reduce-scatter
from all 19 short MXFP8 prefills in this range. Each still used a
whole-pass graph, with 420–421 calls compared with 698–699 before.
The previous build also captured these sizes. Despite fewer calls,
the matched sizes were slower, including 444.17 ms at 128 rows
versus 412.82 ms. A non-prefill forward of the same size is a
different workload and cannot establish the cost of SP alone.

### Parallel prefill attention

For standard prefills at 256 rows or more, each island owner packs
the distinct referenced 656-byte KV entries and one 2,048-element
uint16 index row per query. The island broadcasts the packet in a
ring. Each GPU computes its own six heads, using one 16-head MMA tile.
The local kernel preserves key order, BF16 rounding and the unsplit
reduction order. The busiest GPU now processes one 16-head tile
per query instead of three, which limits the available speedup.

Long-context DSA still distributes selection and gathers indices at
the owner. The large-prefill path avoids the query gather and context
scatter. The packet includes about 18.75 MiB of indices alone at
4,800 rows. If the visible prefixes could exceed the available scratch
or the 65,535-entry dictionary, the sender bounds the distinct count
by tiling the queries. Other model geometries or insufficient map space can
fall back to owner attention. The 8K and 32K tests do not qualify
throughput on a million-token prefix.

These are rank-zero means in milliseconds over the seven full context
chunks in each run. The collective timers include waits for other
ranks and overlap the layer timers. Pair measures pair gathers. Gather and
Scatter refer to island-owner operations.

| Mode | n | Total | KDA | FFN | MLA | Fabric | RS | Pair | Gather | Scatter | Broadcast |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| Phase 2 | 7 | 8,115.32 | 1,576.75 | 3,967.67 | 2,507.50 | 5,094.79 | 2,378.12 | 1,107.47 | 391.09 | 1,172.61 | 0.00 |
| MXFP8 | 7 | 7,175.10 | 1,595.41 | 4,033.32 | 1,479.76 | 3,747.72 | 2,431.58 | 1,118.56 | 61.64 | 0.00 | 88.06 |

Average MLA time fell 41.0%, from 2.51 s to 1.48 s, versus a projected
0.35 s. The new broadcast averaged 88 ms, index gather averaged 62 ms
and output scatter was zero. The full pass fell from 8.12 to 7.18 s.
The remaining work includes DSA, local attention, reductions, KDA and
the feed-forward network. Neither 5.5 s at 8K nor 22 s at 32K was met.

### Active-expert bandwidth estimate

The active-expert estimate still uses the separately instrumented
Phase 2 run `direct-active-20261230-p2-opt.json`. At 141–149 rows,
the busiest rank averaged 60.45–62.62 active experts per MoE layer.
One read of the three local 3,584 × 1,536 FP4 matrices per expert,
including one uncompressed scale byte per 32 weights, costs
48.79–50.54 GB over 92 layers. At an assumed 273 GB/s that traffic
alone takes 179–185 ms. This is a bandwidth estimate. Phase 3 did
not measure these counts again or measure actual LPDDR5X bandwidth.

### Hardware and build checks

Both Direct builds passed the dependency audit for 284 SM121a entries,
`check-direct` and the GPU parity suite. The queue test exercised 512
handoffs, overlap, empty segments, ring wrap, early abort and replay.
The CUDA reference built separately with `make BACKEND=cuda gpu` and
passed the GPU tests. All 120 source, test and build inputs matched
between the Mac and both build machines. The fleet used the 580 build.

| Build | Engine SHA-256 |
|---|---|
| OpenRM 580.196.07 | `432cbc8a7b543ffcaabeb1aa35f5d0a32d97c07a13ecd32ce1015d44934ae824` |
| OpenRM 620.73.04 | `054cdedfcca9644c10432f0c6408622e0aea042d49c2a8d12ec8eac73a748bdc` |
| CUDA reference | `aafc9405bebdcf27167e1dc00037f12cb818348ef3880963a9bf6e124490706b` |

During development a standalone check used the old coherence probe, which
failed to advance the stepped queue. The integrated probe uses the same
acknowledgement as inference. The first combined build also failed the
offline image checks when the modified MLA kernel spilled registers.
Keeping the original scale load for the larger tiles resolved that failure
on both toolchains. The zero-stack and dependency checks are unchanged.

In all three GPU builds, the BF16 input and output test compared against
the expanded FP32 owner path with the same BF16 rounding points. The
256-row case used 2,533 distinct slots in a 2,560-entry pool. It checked
the packet size and compared all eight local six-head results bit for bit
with the 48-head output. The test includes empty, single-key, partial
and full rows. Phase 2 already sent BF16 queries and contexts in this
configuration. Phase 3 removes the owner's separate expansion and packing
passes. There is no further factor of two to claim for decode wire bytes.

Both pinned `rdma_smoke.sh` runs passed on 16 ranks and 64 HCAs, with
16 GPU/CPU rounds and 16 GPU/registered AR16 rounds per rank. Each run
recorded zero deltas in all ten monitored counters on every HCA. The first
overlapped CUDA compilation. The second ran with the compiler idle. These
rank medians include the standalone transport work only.

| Registered primitive unless indicated | Idle ms | During compile ms | Phase 2 ms |
|---|---:|---:|---:|
| BF16 AR16, 28 MiB | 6.315 | 6.367 | 5.890 |
| BF16 RS16, 14 MiB | 1.359 | 1.358 | 1.378 |
| BF16 RS16, 28 MiB | 3.109 | 3.152 | 2.955 |
| Staged pair gather | 1.461 | 1.467 | 1.375 |
| Registered pair gather | 1.255 | 1.249 | 1.228 |

The existing full-tile wave size was already two. The change puts each
of the two partners on its own switch rail for XOR phases 1–6. Phase 7
uses both rails. Both 28 MiB reductions were slower in this comparison.
The direct hop retains three FP32 subtrees because the physical islands
do not partition the balanced rank-order reduction into two subtrees.
Combining each island into one FP32 sum would change rounding.

The wide MoE dispatch threshold fell from 33 to 16 pairs per active
local expert. The 580 sweep used 24 calls per mode with the same synthetic
routing. At 512 rows it measured 2.043 / 1.645 / 1.641 ms for narrow,
wide and automatic selection. At 2,048 rows it measured 6.072 / 4.002 /
3.969 ms. At 141 rows the fixture had 274 local pairs across 28 active
experts, below the new 16-pair threshold. The three times were 1.071 /
1.049 / 1.054 ms. Each rank makes its own decision from its actual CSR.

On the Mac, `make test-all`, `make test-asan` (address and undefined
behavior) and `make test-tsan` ran serially with `BUILD_DIR=build/phase3`.
All three returned zero. Both sanitizer targets passed 11 speculative
tree, six 16-rank engine, eight HTTP, seven transport and 13 collective
suites. The logs contain no sanitizer diagnostics.

### Process and network audits

The same 16 PIDs passed the `/proc/<pid>/maps` check before and after the full
MXFP8 suite. Every engine digest matched the 580 build. No process
mapped a forbidden CUDA or NVIDIA library. An interim snapshot after
the first two quality cases showed zero changes since the start of
the run, including concurrency and context.

The full MXFP8 interval ended with **one out-of-sequence event, one
packet sequence error and 35 adaptive retransmissions**. All changes
occurred on the four direct HCAs at the ends of one cross-island
pair. The affected pair and the per-HCA deltas match Phase 2. Switch
HCAs stayed flat. There were no buffer errors, exhausted transport
retries, carrier errors, drops or other interface errors. These
counters span workloads and do not identify the triggering operation.
The two zero-delta smoke runs do not establish zero retransmissions
throughout inference.

The quality repeat passed both maps checks. The same direct pair
registered one more out-of-sequence event and one packet sequence
error in the opposite direction, plus seven adaptive retransmissions.

The BF16-dense run passed the maps checks on the same 16 PIDs within
that run. It recorded 32 adaptive retransmissions, eight per HCA
on that same direct pair. All nine other monitored counters and all
switch counters were unchanged.

The cache-disabled launch passed both maps audits. Its counters
increased by one out-of-sequence event, one packet sequence error and
35 adaptive retransmissions on the same direct pair. The last MXFP8
launch restored prefix caching. During its high-effort quality run
and second **15/15** agent check, all ten counters stayed flat on all
64 HCAs. The same 16 processes passed both maps audits. The final
health check reported a 16-rank Direct service with no active slots
or pending requests.

### Phase 3 receipts

The private ops results directory contains 48 receipts indexed by
`direct-index-20261230-p3.json`. The index has SHA-256
`d7d1d46956e3bac5868a031f88e5f7f1a8dadd3e59d3a656cd8a4c5fd3cf31ba`.
It records checksums and per-run verdicts, including the misses.

| Tag | Scope |
|---|---|
| `20261230-p3-mx` | Full MXFP8 run with default reasoning effort |
| `20261230-p3-repeat` | Default quality repeat on the same processes |
| `20261230-p3-bf16` | Matched BF16-dense concurrency and decode |
| `20261230-p3-nocache` | MXFP8 quality without prefix caching |
| `20261230-p3-final` | Restored MXFP8, high-effort quality and agent checks |

Each tag has `bench-<suite>-<tag>.json`, a `direct-review` summary,
a `direct-profile` trace, before/after `direct-maps` and pre/post
`direct-counters` snapshots. The repeat trace includes the earlier
run on the same PIDs. Only the original trace contributes to the
MXFP8 profile tables. Build and test receipts are
`direct-build-20261230-p3-b.json` and `direct-checks-20261230-p3.json`.
The smoke counter tags are `20261230-p3-smoke` and `20261230-p3-idle`.
No prompts, responses or machine addresses are included here.

## Phase 2 qualification on 2026-12-30

**The functional checks passed. The simultaneous performance and network requirements remain open.**
The same 16 Direct processes passed the library mapping audit before and
after all five suites. The run passed **4/4** deterministic quality gates,
**6/6** width comparisons, **4/4** exact retrieval checks and **15/15**
agent checks in one verifier invocation. No CUDA or NVIDIA libraries
appeared in the serving processes. The greedy mean fell from 28.94 to
**27.90 tok/s**. All four multi-stream rates improved over Phase 1.
The largest batch reached **131.53 tok/s** against a target of 240.

The MXFP8 run used EP8/TP2, MXFP4 experts, a 1,048,576-token context
limit, a 1,049,600-token KV pool, 32 slots, profiling and a maximum tree
width of 24. The width caps at C=4/8/16/32 were 8/4/4/4. A single request
could use a second seven-token neural proposal. The draft fusion and
Markov W2 weights stayed in BF16. The three decode cases used 1,024
completion tokens each. Widths 1 and 24 matched in token counts, finish
reasons and SHA-256 digests of reasoning, visible and combined text at
both greedy and seeded sampling (T=1, top-p 0.95, seed 42). The greedy
run emitted 3.491 tokens per step, up from 3.452. That did not offset
the additional time per step.

Rates below are **end-to-end completion tok/s**. TTFT is in **ms** and
measures the first nonempty streaming delta, including reasoning. Batch
latencies are medians. Ratios above one indicate faster performance.
The historical r9 and SGLang measurements, the Phase 1 `direct6` values
and the differing output limits are listed below. Phase 2 requires 2×
on each quality case against both historical rates. The table uses this
phase's absolute thresholds for concurrency and latency.

| Metric | Phase 2 | vs r9 | vs SGLang | vs direct6 | Target |
|---|---:|---:|---:|---:|---:|
| Three-case greedy | 27.90 | 0.98× | 0.99× | 0.96× | 58 |
| Three-case seeded | 23.77 | 0.84× | — | 0.97× | — |
| Width 1 greedy | 15.86 | 0.84× | — | 1.00× | — |
| long_code_1k | 26.36 | 1.17× | 1.03× | 0.97× | — |
| long_code_1k TTFT | 470.40 | 1.35× | 0.89× | 1.11× | 200 |
| deep_math_proof | 34.58 | 0.91× | 1.06× | 0.95× | — |
| deep_math_proof TTFT | 612.60 | 1.10× | 0.81× | 0.90× | 200 |
| structured_json_spec | 22.75 | 0.92× | 0.87× | 0.99× | — |
| structured_json_spec TTFT | 490.63 | 1.52× | 0.83× | 1.06× | 200 |
| math_reasoning | 33.25 | 0.89× | 1.01× | 0.95× | 2× |
| math_reasoning TTFT | 564.54 | 1.29× | 1.27× | 0.98× | 200 |
| python_codegen | 39.21 | 0.91× | 1.05× | 0.98× | 2× |
| python_codegen TTFT | 631.66 | 1.65× | 1.31× | 1.41× | 200 |
| chinese_qa | 16.83 | 0.83× | 1.04× | 0.97× | 2× |
| chinese_qa TTFT | 422.29 | 1.80× | 1.39× | 1.60× | 200 |
| Tool first | 20.90 | 0.81× | 0.89× | 0.99× | 2× |
| Tool first TTFT | 724.95 | 1.47× | 1.52× | 1.31× | 200 |
| Tool final | 22.83 | 1.06× | 0.96× | 1.07× | 2× |
| Tool final TTFT | 292.87 | 5.18× | 1.68× | 2.71× | 160 |
| C=1 throughput | 22.40 | 0.74× | — | 0.95× | — |
| C=1 TTFT | 543.38 | 1.18× | 0.77× | 1.01× | 200 |
| C=4 throughput | 45.91 | 0.93× | 1.00× | 1.07× | 100 |
| C=4 TTFT | 977.26 | 1.59× | 1.53× | 1.16× | 450 |
| C=8 throughput | 66.70 | 1.11× | 1.34× | 1.20× | 125 |
| C=8 TTFT | 2,040.45 | 1.36× | 0.76× | 1.28× | 700 |
| C=16 throughput | 94.76 | 1.08× | — | 1.14× | 180 |
| C=16 TTFT | 3,571.86 | 1.46× | — | 1.24× | 1500 |
| C=32 throughput | 131.53 | 1.11× | — | 1.09× | 240 |
| C=32 TTFT | 6,299.18 | 1.60× | — | 0.75× | 2500 |
| 8K cold TTFT | 13,885.61 | 1.46× | 0.98× | 1.33× | 5500 |
| 8K warm TTFT | 397.09 | 0.94× | 1.35× | 1.32× | 180 |
| 32K cold TTFT | 56,052.51 | 1.46× | 0.90× | 1.33× | 22000 |
| 32K warm TTFT | 418.09 | 49.67× | 1.31× | 1.43× | 220 |

### What changed in live requests

The service requested 8,192 prefill rows. The rank with the least available
memory reduced the common limit to **4,800**. All ranks kept the MLA query
replicas. Short verification graphs reported 419 steps. Graphs with long
visible contexts also perform DSA selection and can use 443 steps.
The 8K prompt ran in 4,800 and 3,395 rows. The 32K prompt used six full
chunks followed by 3,971 rows. The 8K cold time fell from 18.47 s to
13.89 s. The 32K cold time fell from 74.82 s to 56.05 s.

Both lengths passed all three needles cold and after the question changed.
The warm hits covered **8,112** and **32,688** tokens. Each left 80 prompt
tokens and three additional engine rows. The earlier run used 131 rows.
Counting both question variants with the live tokenizer showed that at
least 78 rows must run again, including the changed text and template
suffix. Reusing through all but 20 rows would cross the first mismatch.
The final tool turn reused 782 of 827 prompt tokens and ran 48 rows.
That cut TTFT from 792.41 to 292.87 ms, above the 160 ms requirement.

The deterministic suite passed all four gates. Math and Python matched
the earlier combined output digests. Chinese QA produced 518 Chinese
characters and reached the 8,192-token completion limit, with 7,406
reasoning tokens. Chinese QA and both measured tool turns had different
combined digests from `direct6`. The Python and Chinese requests each
reused 74 tokens. These comparisons include changes to prefix reuse,
draft precision, batching and computation order.

All streams completed 512 tokens. The driver added no timed coalescing
wait at C=1. At C=4 one 495-row pass covered all four prompts. At C=8,
C=16 and C=32 the rank-zero trace recorded 246 + 750, 616 + 1,376 and
120 + 3,864 rows respectively. The second C=32 pass alone took 5.85 s.
Its 3.56 s in collective calls overlaps other timers and includes time
waiting for other ranks. C=32 throughput rose from 120.56 to 131.53 tok/s
while median TTFT rose from 4,724.69 to 6,299.18 ms.

### Measured limits and follow-up experiments

Across the three greedy requests, the post-first-token interval totaled
111.90 s over 877 steps, or 127.60 ms/step. In Phase 1 it totaled
108.40 s over 887 steps, or 122.20 ms/step. The calculation subtracts
one prefill step and the measured TTFT per request. It includes HTTP
streaming. At the measured 3.50 tokens per decode step, even 58 tok/s
**excluding** prefill would require about 60 ms/step on the aggregate
workload. The extra accepted tokens did not compensate for the longer steps.

The seven full 4,800-row chunks averaged 8.12 s per pass on rank zero.
The feed-forward stage averaged 3.97 s, KDA 1.58 s and MLA 2.51 s.
Collective calls accounted for 5.09 s **within** the layer timings,
including 2.38 s of reduce-scatter and 1.11 s of pair gather.
The 8K cold target is 5.5 s for the entire request.

The final operator timing test places the work counters in a 64 KiB
device allocation to match the cache policy of the production activation
slab. The original eight-byte test allocation incurred uncached atomics.
This test-only correction left all engine digests unchanged. On the
580 build, forced narrow and wide queued paths averaged 1.066 and
1.102 ms at 141 rows, 2.037 and 1.610 ms at 512 rows, and 6.192 and
3.982 ms at 2,048 rows. Each point used 24 calls on identical synthetic
routing. At 512 rows the automatic policy still selected the slower
narrow tile. Its 33-pair threshold is conservative. Real routing density
differs from this fixture.

A separate instrumented build (`20261230-p2-opt`, SHA-256
`d0af53d3a80149c3aeb39588aa4644511259a11b564f9d2a6cf880f624a1b4da`)
tested BF16 owner attention inputs and outputs, two fused activation
quantizers, a longer conditional HTTP wait within the same 1.5 ms limit,
and another checkpoint after short paragraph headings. It matched all
six 128-token width comparisons. Both 8K three-needle checks passed at
13,682.08 ms cold and 382.53 ms warm, with an 8,117-token hit and 78
remaining rows. Even the revised wait split all four multi-stream
batches. This experiment did not run full quality or tool verification
and is excluded from the source changes and performance table.

The instrumented build also counted active experts on each rank. For the
141–149 row prompts the busiest rank averaged 60.45–62.62 local experts
per MoE layer. Each local expert uses three 3,584 × 1,536 FP4 matrices
and a one-byte scale per 32 weights. One read of those weights across
92 layers totals 48.79–50.54 GB, or 179–185 ms at an assumed 273 GB/s,
before dense weights, attention, activation traffic and communication.
This estimate uses uncompressed scale storage and assumes a single read
from memory. It does not measure elapsed time or establish a hardware limit. The counts are in `direct-active-20261230-p2-opt.json`.

### Runtime and transport checks

The two independent Direct builds passed the dependency audit for 277
SM121a entries, queue and copy tests, and GPU operator parity on both
driver versions. The GPU tests exercised both expert layouts, checked
narrow and wide outputs bit for bit, and verified sequence-parallel
routing at 96, 97, 121, 141, 513 and 2,048 rows. The separate CUDA
reference passed its GPU suite. The server used the first Direct image
on every rank.

| Build | Engine SHA-256 |
|---|---|
| Direct on OpenRM 580.196.07 | `9d5bba8e4a98843669936ee14cab90d6473d7b106420e41bd79ece03b47028b2` |
| Direct on OpenRM 620.73.04 | `27777b461bb0282aa4ce5fdb3b63306251d66c23529d8d0b42b4cd1d832b590c` |
| CUDA reference | `18e76f8e8527bee738c17573417489f0c9f394c1f698546d1a64098e7395770a` |

**Forced caching failed.** Both drivers returned stale data on the first
GPU-to-CPU transfer with `gpuCachingType=2`. The CPU read `0000` where the
kernel wrote `c21c`. The first local round failed before the NIC leg could
qualify. Independently testing the reverse path with write-through stores
and cache-volatile loads on 620.73.04 also failed. The service uses the
verified pinned mapping. It keeps separate uncached control storage and
enables `S16_DIRECT_RETAIN_L1=1` inside graph segments. The [Direct memory
notes](direct-blackwell.md) describe the failure check and ordering rules.

The pinned smoke test exercised 16 GPU/CPU rounds and 16 GPU/registered
all-reduce rounds per rank with repeated writes to the same 1 MiB region.
All 16 ranks and 64 HCAs passed. The ten monitored error, retransmit and
drop counters stayed flat throughout the smoke test.

| Live primitive | Rank median |
|---|---:|
| Registered BF16 AR16, 28 MiB | 5.890 ms |
| Registered BF16 RS16, 14 MiB | 1.378 ms |
| Registered BF16 RS16, 28 MiB | 2.955 ms |
| Staged pair gather, 128 × 7,488 bytes per rank | 1.375 ms |
| Registered pair gather, same shape | 1.228 ms |

The AR16 median improved 1.27× over the earlier 7.49 ms. RS16 reads
discontiguous input slices in place and waits for final-tile credits
before allowing reuse. The [wire accounting](k2k8-roce-collectives.md)
includes all three FP32 subtrees on the direct link. The operator
measurements exclude the rest of the model.

On the Mac, `make test-all` passed, including 11 speculative-tree,
six engine and seven HTTP suites. The seven transport and eleven collective
suites passed under ASan/UBSan and TSan. The serial run followed a
concurrent run that missed a timing-sensitive fault injection check.
The assertion and timeout are unchanged.

### Short BF16 check

The BF16 run used an earlier Phase 2 build,
`82d70d29faf300b8074d333f7cf33e6411e65bc651e9926007a226daa8bd7451`,
with 4,800 prefill rows. Both live mapping audits passed on all ranks.
All six width checks matched at 128 tokens per case. Greedy end-to-end
throughput averaged 13.28 tok/s at width 1 and 24.82 at width 24. The
seeded means were 12.15 and 24.68. The concurrency check used just 64
tokens per stream, so it is excluded from the 512-token comparison.
An earlier attempt stopped at the memory guard during compilation.

| BF16 streams | Batch tok/s | Median TTFT ms |
|---|---:|---:|
| 1 | 20.28 | 569.12 |
| 4 | 41.03 | 1,310.93 |
| 8 | 61.93 | 2,264.70 |
| 16 | 89.11 | 3,869.30 |

### Private receipts and network limits

The ops results directory holds `bench-{quality,decode,concurrency,context,tools}-20261230-p2-mx1.json`,
`direct-maps-20261230-p2-mx1-{before,after}.json`,
`direct-counters-20261230-p2-mx1-{pre,post}.json` and
`direct-profile-20261230-p2-mx1.json`. The review manifest
`direct-review-20261230-p2-mx1.json` contains the SHA-256 of each receipt,
the per-case comparisons and separate performance verdicts. Its SHA-256
is `b40aa28846b525f765352726372b841219628d346a1b5e86012c86a202e1cb67`.
The initial and repeated build reports are `direct-build-20261230-p2-d.json`
and `direct-build-20261230-p2-r.json`. The host and transport checks are
in `direct-checks-20261230-p2.json`. The short BF16 receipts use the tag
`20261230-p2-bf16b`. Raw prompts, responses and host addresses stay out
of this repository.

During the full run the two endpoints of one direct link recorded one
out-of-sequence event, one packet sequence error and 35 adaptive
retransmissions in total. All monitored switch counters stayed flat.
There were no carrier errors, interface drops or exhausted transport
retries. The before/after counters cover the full interval and do not
identify which request caused the events. The zero-error requirement
remains unmet.

A separate C=4 run (`20261230-p2-cap6`) used the same binary, prompts
and 512-token budget with a per-request width limit of six. It reached
50.20 tok/s versus 45.91 at eight, with median TTFT of 993.7 ms versus
977.3 ms. Both mapping audits passed and the 64-HCA counters stayed flat.
This single-setting repeat is excluded from the full-run table.

### Restored service and review files

The restored service runs the full-suite MXFP8 binary. It requests
4,800 rows directly and keeps MLA replication enabled. In the short
repeat (`20261230-p2-final`), all six 128-token width comparisons passed,
as did the 15 agent checks in a single invocation. The startup minimum
was 9.43 GiB of available memory. Both mapping audits passed on the same
16 processes. All monitored HCA error deltas were zero during this repeat.
These short checks do not replace the full qualification results.

The restored engine and the isolated experiment agreed on all 12 short
decode outputs, including both widths and temperatures. Greedy end-to-end
throughput at width 24 averaged 26.55 tok/s for the restored engine and
26.27 for the experiment. The experiment did not show a consistent
advantage on 64-token batches.

The private index `direct-index-20261230-p2.json` records the SHA-256
digests of 47 receipts, the run boundaries and the source patch.
Its own SHA-256 is
`65266a7ca8b5e0b79856b493b05d57670cde8718a6f66dd04b0687f89ec3d5ba`.
The 35-file source and test patch `zero_cuda_phase2_vs_direct6.patch`
applies to the preserved Phase 1 build source. Applying it to a copy
reproduced the current source files byte for byte. It excludes documentation
and private operations scripts.

## Phase 1 archive

**Phase 1 review on 2026-12-30** — The performance gates remain open.
The Phase 1 EP8/TP2 run passed 4/4 quality checks, 15/15 agent checks,
all six width comparisons and all four retrieval checks. The same 16
processes passed the mapping audit before and after the tests. The
three-case end-to-end mean was **28.94 tok/s** against a 58 tok/s target.
At 32 streams the batch reached **120.56 tok/s** against 260 tok/s.
The largest gain was **34.85×** for 32K warm TTFT against r9. At 596 ms
it still missed the 220 ms target and took longer than SGLang's 547 ms.

The historical comparison uses the 20261227-r9 MXFP8 release. All rates include
prompt processing unless marked decode-only. TTFT measures the first nonempty
streaming delta, including reasoning. The [historical SGLang results](../README.md)
use the same measurement boundaries.

### Runtime checks

[Build and audit instructions](direct-blackwell.md) cover the offline compiler,
linked libraries, OpenRM resources and hardware smoke test. A live check also
matches the rank lock to its process and executable, checks the mapped engine
device and inode and compares the SHA-256 of that file against the audited build. It requires both verbs and mlx5. It rejects
CUDA driver, runtime, BLAS, NVRTC and NVIDIA library mappings. Raw maps,
addresses, benchmark inputs and model output stay outside this repository.

Both OpenRM 580.196.07 and 620.73.04 passed the static audit and the live
queue and copy smoke test. The image contains 273 entries. The smoke test
uses a copy kernel and exercises 512 release/acquire steps, overlap, empty
segments, replay, ring wrap, abort and coherent registration on four HCAs.
The separate GPU operator tests passed on GB10, including both expert layouts.
The CUDA reference also served a 32-token request from its separate build
directory. Both health and metrics reported CUDA during that check.

The 2,048-row configuration passed all 15 agent checks in one invocation.
The suite covers Chat Completions, Responses, Messages, tool chaining,
Claude Code, the Orca SDK, Claude Desktop and checks of managed applications.
The script tests API compatibility for other clients. It does not launch
standalone Codex or OpenCode processes. Earlier attempts had intermittent
failures on file reading or web tools. The managed search adapter retries
weak or missing results using the same provider. The verifier was unchanged.

### Layout and precision checks

Each configuration ran on 16 ranks with a 1M context limit, 32 slots and
a width limit of 24. The 512-token tests completed all streams. Each
configuration passed the live library check. The EP16 run used an earlier
build, before the owner copy and switch pacing changes. Both the chunk size
and layout changed relative to the first full run. These results do not
isolate the effect of expert layout.

| Target | Layout | Chunk | C=1 tok/s | C=1 TTFT ms | C=4 tok/s | C=4 TTFT ms | 8K cold / warm ms |
|---|---|---:|---:|---:|---:|---:|---:|
| MXFP8 | EP16/TP1 | 4,096 | 19.07 | 540.82 | 39.36 | 1,112.41 | 18,246 / 562 |
| BF16 | EP8/TP2 | 2,048 | 26.59 | 580.89 | 42.43 | 1,047.82 | not measured |

EP16 passed both 8K three-needle checks with a warm hit of 8,064 tokens.
Its engine digest was `21a879d100475bdb3111c40770fb02182a1e4f0ef63abc550c3f0a4cf7cc31cb`.
The BF16 run used `643038b0a5687a0895a55204775b31a83ca5fdc5e4cb6137a60f4b21b8105a2a`.
Each mode uses MXFP4 expert weights and MXFP8 proposal projections. The
full quality and width comparisons below apply to the stated MXFP8 run only.

#### Transport tests

All 16 ranks and 64 HCAs passed the live transport test. In an isolated
BF16 all-reduce with 7,168 columns, grouping XOR phases within a 512 KiB
budget reduced the 64-row time from 268 to 170 µs and the 126-row time
from 467 to 403 µs. At 2,048 rows, a full tile still uses one peer per
phase. The final registered-plane measurement was 7.49 ms compared with
8.73 ms for staging. These are microbenchmarks of host-accessible buffers.
Inference also incurs GPU work and waits for other ranks.

### MXFP8 comparison

The **2,048** and **4,096** columns use the same engine, SHA-256
`096acfe6a28e6f966c175872ae30107551535ede36093b705b5dd3e05dbb46e8`.
They differ in the maximum number of prefill rows. Both used EP8/TP2,
32 slots, a 1M context limit, a tree cap of 24 and profiling. The
2,048-row run replicated the MLA query projection across all ranks in
24 layers, confirmed at startup. The 4,096-row run used the sharded path.
A short verification graph required 419 collective steps with replication
and 443 with sharding.

The **2,048-row run** passed math, Python execution, Chinese QA and
multi-turn tools. The Chinese answer contained 513 Chinese characters
and reached the 8,192-token limit including reasoning. The three cases
each matched width 1 with a cap of 24 at both temperatures. The greedy
mean was 3.452 tokens per step. The seeded mean was 2.879. Both 8K and
32K passed all three needles cold and after changing the question.
The warm hits covered 8,064 and 32,640 tokens respectively. Both receipts report
128 uncached prompt tokens. The engine logged one 131-row prefill pass
for each warm request. No 1M-token inference
benchmark was run. The 1M control-message test used a simulated transport.

The 4,096-row run passed exact three-needle retrieval at both lengths,
cold and warm. It passed all six width comparisons. It failed Chinese QA
after spending the full 8,192-token budget in reasoning, giving **3/4**
quality gates. Its agent check was **14/15**, with missing Orca search
calls. It is excluded from qualification. The measured difference between
the two layouts does not establish the cause of the changed completions.

The **Earlier** column uses engine SHA-256
`ac98aa4fae638c4ce4c54d372bd86cb46232a7095cc4949b3f476226c8f74f7f`.
Both live audits, before and after inference, passed on all 16 ranks.
The run used EP8 with two ranks per expert, 2,048-row chunks, 32 slots,
a 1M context limit, width up to 24 and profiling enabled. It predates
the additional HTTP queue check, graph eviction fix and optional EP16 conversion.

**Earlier output checks.** The deterministic quality suite passed 4/4. Both cold and
changed-question prompts passed exact three-needle retrieval at both lengths.
All three cases with a tree cap of 24 matched width 1 for greedy and seeded sampling
(`temperature=1`, `top_p=0.95`, seed 42). We compared completion counts,
finish reasons and SHA-256 digests of reasoning, visible text and combined output.
This compares two widths of the same target. Changing dense precision can
change the output.

**Reading the table.** Rates are end-to-end completion tokens per second.
TTFT is in milliseconds. Both ratio columns compare the latest 2,048-row configuration to the indicated baseline. Ratios above one indicate faster performance.
A dash marks a missing comparison or a row without an individual threshold.
The three-case test uses 1,024 tokens per case. Concurrent streams generate
512 tokens each. Historical SGLang used 3,072 tokens for its three-case
comparison and could serve up to eight streams. SGLang numbers come from the historical deployment. The retrieval harness allowed 1,024 output tokens to
check the complete answer. The older runs used different answer limits.

| Metric | r9 | SGLang | Earlier | 4,096 | 2,048 | vs r9 | vs SGLang | Target |
|---|---:|---:|---:|---:|---:|---:|---:|---:|
| Three-case greedy | 28.53 | 28.05 | 23.93 | 27.82 | 28.94 | 1.01× | 1.03× | 58 |
| Three-case seeded | 28.43 | — | 20.39 | 25.54 | 24.60 | 0.87× | — | — |
| Width 1 greedy | 18.80 | — | 15.21 | 16.40 | 15.92 | 0.85× | — | — |
| long_code_1k | 22.56 | 25.48 | 22.56 | 24.69 | 27.26 | 1.21× | 1.07× | — |
| deep_math_proof | 38.20 | 32.60 | 30.13 | 34.33 | 36.48 | 0.95× | 1.12× | — |
| structured_json_spec | 24.82 | 26.06 | 19.10 | 24.44 | 23.08 | 0.93× | 0.89× | — |
| math_reasoning | 37.34 | 32.76 | 28.91 | 33.64 | 34.80 | 0.93× | 1.06× | 75 |
| python_codegen | 43.09 | 37.31 | 33.53 | 39.27 | 39.90 | 0.93× | 1.07× | 86 |
| chinese_qa | 20.20 | 16.14 | 14.36 | 17.83 | 17.27 | 0.85× | 1.07× | 42 |
| Tool first | 25.65 | 23.42 | 17.68 | 20.87 | 21.00 | 0.82× | 0.90× | 52 |
| Tool final | 21.51 | 23.78 | 17.87 | 20.03 | 21.41 | 1.00× | 0.90× | 52 |
| C=1 throughput | 30.20 | — | 23.46 | 28.78 | 23.54 | 0.78× | — | — |
| C=4 throughput | 49.26 | 45.95 | 39.64 | 46.99 | 43.05 | 0.87× | 0.94× | 105 |
| C=8 throughput | 60.07 | 49.89 | 50.03 | 56.86 | 55.46 | 0.92× | 1.11× | 135 |
| C=16 throughput | 87.36 | — | 69.53 | 83.63 | 83.42 | 0.95× | — | 195 |
| C=32 throughput | 117.95 | — | 102.89 | 120.41 | 120.56 | 1.02× | — | 260 |
| long_code_1k TTFT | 636.89 | 418.80 | 634.60 | 550.04 | 523.49 | 1.22× | 0.80× | 200 |
| deep_math_proof TTFT | 676.97 | 499.50 | 634.04 | 553.93 | 553.75 | 1.22× | 0.90× | 200 |
| structured_json_spec TTFT | 746.00 | 407.80 | 638.47 | 520.80 | 519.24 | 1.44× | 0.79× | 200 |
| math_reasoning TTFT | 729.46 | 719.70 | 633.64 | 522.75 | 555.99 | 1.31× | 1.29× | 200 |
| python_codegen TTFT | 1,039.06 | 825.70 | 1,042.13 | 918.67 | 889.19 | 1.17× | 0.93× | 200 |
| chinese_qa TTFT | 760.56 | 586.00 | 786.71 | 665.68 | 675.55 | 1.13× | 0.87× | 200 |
| Tool first TTFT | 1,068.12 | 1,104.60 | 1,177.45 | 1,046.50 | 948.40 | 1.13× | 1.16× | 200 |
| Tool final TTFT | 1,515.75 | 492.70 | 937.14 | 810.22 | 792.41 | 1.91× | 0.62× | 220 |
| C=1 TTFT | 641.66 | 416.40 | 693.65 | 521.94 | 547.93 | 1.17× | 0.76× | 200 |
| C=4 TTFT | 1,556.77 | 1,498.40 | 1,769.99 | 1,335.81 | 1,137.88 | 1.37× | 1.32× | 350 |
| C=8 TTFT | 2,772.77 | 1,543.20 | 3,081.23 | 2,591.95 | 2,619.55 | 1.06× | 0.59× | 600 |
| C=16 TTFT | 5,202.85 | — | 5,596.39 | 4,463.85 | 4,442.34 | 1.17× | — | 1200 |
| C=32 TTFT | 10,100.19 | — | 6,083.97 | 8,282.83 | 4,724.69 | 2.14× | — | 2400 |
| 8K cold TTFT | 20,235.40 | 13,554.00 | 22,643.88 | 18,189.35 | 18,465.79 | 1.10× | 0.73× | 5500 |
| 8K warm TTFT | 372.50 | 537.00 | 616.25 | 512.24 | 523.32 | 0.71× | 1.03× | 180 |
| 32K cold TTFT | 81,691.51 | 50,552.00 | 91,892.45 | 71,764.61 | 74,815.35 | 1.09× | 0.68× | 22000 |
| 32K warm TTFT | 20,766.74 | 547.00 | 622.60 | 538.53 | 595.90 | 34.85× | 0.92× | 220 |

#### Profile and checkpoint behavior

The **2,048-row run** averaged 4.62 seconds per full chunk across 22
rank-zero samples. Of this, 3.05 seconds elapsed in host collective calls,
including 1.65 seconds in all-reduce. Four chunks at the measured
all-reduce time alone would take 6.61 seconds. The 8K target is 5.5 seconds
including compute and sampling. Reducing the number or duration of serialized
collectives is necessary for that target at these observed rates.

In 28 sampled eight-row single-stream steps, the draft averaged 5.19 ms
and target verification 110.58 ms. The sampled one-row forward pass
averaged 62.64 ms. Owner attention scatter averaged 5.57 ms at eight
rows, down from 19.13 ms in the earlier run. The latest run logged
471 graph captures across all workloads, compared with 5,942 in the
earlier profile. The workload order differed between runs.

The 4,096-row run averaged 8.94 seconds per full chunk across ten samples.
Collective calls took 6.01 seconds, including 3.18 seconds for all-reduce.
Two such chunks already consume more time in all-reduce than the entire
5.5-second 8K TTFT target. The 8-row verification samples averaged 108.9 ms
for verification and 4.0 ms for the draft. For 16-row samples the owner
scatter time fell from 21.2 ms to 6.9 ms. These are observed times, including
waits for other ranks. They do not establish a hardware limit.

##### Earlier profile

The 8K warm request reused 8,064 tokens. The 32K request reused 32,640.
The latter was much faster than the previous 24,576-token hit, but missed
the 220 ms threshold. The earlier 271-kernel run passed the same retrieval
checks with 21,009 / 537 ms cold / warm at 8K and 77,910 / 562 ms at 32K.

A representative 2,048-row cold chunk took 5.73 seconds. About 4.12 seconds
elapsed in host collective calls, including time waiting for other ranks.
The all-reduce portion alone took 2.47 seconds. These timers overlap layer
timings. The measured command submission time excludes both GPU execution
and the collective loop. The profile also showed repeated capture of small
shapes after large batches. Replacing eviction by ascending row count with
least-recently-used eviction addresses that specific behavior.

### Development runs

The first Direct MXFP8 build used a 16-node tree cap per request. All 16 ranks
passed the process map check. This build predates the final chunked KDA and
ring-buffer changes. The following measurements describe that build only.

| Quality case | r9 tok/s | Direct tok/s | r9 TTFT ms | Direct TTFT ms | Direct result |
|---|---:|---:|---:|---:|---|
| Math | 37.34 | 31.10 | 729.46 | 621.29 | Passed |
| Python | 43.09 | 37.38 | 1039.06 | 916.07 | Failed source checks |
| Chinese QA | 20.20 | 50.54 | 760.56 | 685.08 | No visible answer within 8192 tokens |
| Tool call, first | 25.65 | 19.26 | 1068.12 | 1005.30 | Passed |
| Tool call, final | 21.51 | 19.77 | 1515.75 | 944.22 | Passed |

A rate measured on a failed task does not qualify for a speedup claim.
The 32-token concurrency smoke test is also excluded from the 512-token comparison.
