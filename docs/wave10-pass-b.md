# Wave 10 Pass B

Pass B builds on [Pass A](wave10-pass-a.md) at `d268681`. The settings below reflect Wave 10.6. Rank 0 reads the scheduler settings when it creates the engine. Workers follow the transmitted draft, tree and prefill descriptors. The C ABI remains version 1.

## Rank 0 settings

| Setting | Default | Effect |
| --- | --- | --- |
| `S16_DECODE_EXACT_ROWS` | `1` | Evaluate every feasible width. Set `0` to restore multiple-of-eight selection above 32 rows. |
| `S16_DECODE_BUDGET_8` | `40` | 8–256 rows at 5–8 active slots. |
| `S16_DECODE_BUDGET_16` | `64` | 16–256 rows at 9–16 active slots. |
| `S16_DECODE_BUDGET_32` | `128` | 32–256 rows at 17–32 active slots. |
| `S16_DECODE_SLOT_CAP` | `auto` | Use the tiered limits below or set a uniform cap of 1–24 nodes at four or more active slots. |
| `S16_PER_SLOT_LEXICAL_BYPASS` | `1` | Skip neural drafting for each strong literal match that covers the requested depth and fits the 32-row pending ring. Set `0` to require coverage of all slots. |
| `S16_PREFILL_FAIR_SCHED` | `1` | Rotate ties, prefer tails within one configured chunk and prioritize the oldest waiter after two missed batches. Set `0` to restore slot order. |
| `S16_SYSTEM_MESSAGE_POLICY` | `chronological` | Merge only leading ordinary system messages. Updates interrupting a tool exchange follow its contiguous results. Set `fold` to move all ordinary system messages to the start. |
| `S16_SSE_PING_SECONDS` | `10` | 0–300 seconds of idle time between heartbeats. Zero disables them. |
| `S16_LOOP_GUARD` | `1` | Detect repeated tool calls, results and status text. Set `0` to disable. |
| `S16_ALLOW_EMPTY_THINK` | `0` | Set `1` to allow the first generated token to close the thinking channel at any effort level. |
| `S16_TOOL_RESULT_LRU_MB` | `64` | Set the memory budget for restoring cleared tool results to 0–64 MiB. Zero disables restoration and storage. |
| `S16_ADMIN_KEY` | unset | Overrides the API key for request inspection and cancellation. The launcher sends credentials to Rank 0 over SSH standard input. |

Leave `S16_DECODE_SLOT_CAP` unset or use `auto` for these limits, including the root. The launcher rejects invalid values such as `0` and `25`. When the engine starts directly, zero and invalid values keep the automatic tiers.

| Active slots | 1 | 2–3 | 4–8 | 9–16 | 17 or more |
| --- | ---: | ---: | ---: | ---: | ---: |
| Nodes per tree | 24 | 12 | 4 | 3 | 2 |

The planner applies the cap before neural drafting. Wave 10.6 restores the [`TreeCostV2` verification prior](speculative-tree-dspark.md#reservations-and-admission) of 255 ms at 64 rows and 350 ms at 128 rows. Admission adds the measured draft time separately. Including drafting in the prior counted it twice and pruned too many proposals at 73–85% acceptance.

The focused 16-node GB10 comparison used the same automatic caps for both runs. Full Wave 10.6 promotion qualification remains pending.

| Active slots | 8 | 16 | 32 |
| --- | ---: | ---: | ---: |
| Aggregate decode with verification prior (tok/s) | 93.23 | 124.92 | 163.25 |
| Aggregate decode with drafting included in prior (tok/s) | 86.96 | 116.00 | 159.76 |

Decode budgets are ceilings. Every selected slot keeps its root, and the output buffer, decode pool, request limits, remaining tokens and available prefixes bound the batch. The physical limit stays at 256 rows. The 128-row nucleus tiles, compact residual storage and absolute-position Philox draws are unchanged.

## HTTP behavior

- `GET /v1/requests` returns a `requests` array with IDs, state, endpoint, elapsed milliseconds, prompt token count and streaming flag. Both management endpoints accept Bearer or `x-api-key` credentials. With no configured key they return 403.
- `POST /v1/cancel` accepts `{"request_id":"req_123"}`, `{"request_id":123}` or `{"all":true}`. An accepted cancellation returns 202. Repeats remain idempotent while cancelling. A retired ID returns 404. The driver handles cancellations across queue swaps and admission, and latches distributed reset faults.
- Queued and active cancellations return HTTP 503 with `request_cancelled` before response headers. Once streaming starts, the server sends an SSE error carrying `request_cancelled` and closes the stream.
- All three generation APIs return 503 for insufficient KV capacity (`kv_pool_full`, engine status 12) or exhausted slots (`slots_full` for OpenAI, `overloaded_error` for Anthropic). Peak reservation still covers the prompt and the longest possible verification. The final bonus token never enters KV.
- OpenAI streams send idle comments and Anthropic streams send typed pings. The idle interval starts at the last write, so heartbeats continue while XTML buffers incoming tokens. They leave usage and Responses sequence numbers unchanged.
- The launcher starts eight extra HTTP workers. Generation requests reserve a worker as soon as the server parses the headers, leaving at least four workers outside the generation limit. When that limit is reached the server returns HTTP 503 and closes the connection before reading the body.
- Headers and body share a 60-second read deadline. Each send has a 15-second deadline. Admission waiters check for cancellations and disconnects every 200 ms and can release queued requests during a long prefill.

## Files

| Area | Pass B files |
| --- | --- |
| Planner, engine and ABI | `include/s16_decode_scheduler.hpp`, `include/s16_spec_planner.hpp`, `include/s16_fast.h`, `src/engine/scheduler_slots.cpp`, `src/engine/engine_c_api.cpp` |
| HTTP and launch | `front/include/s16_http_server.hpp`, `front/include/s16_pace_hub.hpp`, `front/src/http_server.cpp`, `front/src/pace_hub.cpp`, `front/src/main.cpp`, `scripts/cluster_start.sh` |
| Regression tests | `tests/test_spec_tree.cpp`, `tests/test_engine_16rank.cpp`, `tests/test_headers_abi.cpp`, `tests/test_http_e2e.cpp`, `tests/test_sim_and_docs.py` |
| Documentation | `docs/architecture.md`, `docs/running-spark16.md`, `docs/wave10-pass-b.md` |

## Original Pass B verification on macOS arm64

The checks ran serially. The synthetic mini-golden comparison on eight layers and 140 prompt tokens reported zero maximum and mean absolute logit error, cosine similarity 1.0 and matching top-1 token 618. The 16-rank tests use the host simulator. Hardware parity, fabric behavior and performance remain for the GB10 qualification.

| Command | Result |
| --- | --- |
| `make BACKEND=direct audit-sm121` | PASS (exit 0). 11 files, 129 kernel definitions, 18/18 PTX primitives and 6/6 negative self-tests. |
| `make BACKEND=direct check-cuda-device-syntax` | PASS (exit 0). Nine CUDA host syntax checks and the Direct GPU parity translation unit. |
| `make BACKEND=direct test-all` | PASS (exit 0). 7 ABI, 7 Direct tools, 7 CPU reference, 5 pack, 21 CUDA host, 11 RDMA, 24 collective, 17 speculative tree, 20 engine, 9 frontend, 16 HTTP/SSE and 13 simulator/documentation tests. Sharded verification, EP16 repacking and grammar checks passed. |
| `make BACKEND=direct test-asan` | PASS (exit 0). No AddressSanitizer or UndefinedBehaviorSanitizer diagnostics. |
| `make BACKEND=direct test-tsan` | PASS (exit 0). No ThreadSanitizer reports across the engine, HTTP, transport and other instrumented suites. |
| `git diff --check` | PASS (exit 0). No output. |

The commands took 1 s, 8 s, 4 min 34 s, 10 min 13 s, 23 min 13 s and under 1 s respectively. The exhaustive host oracle selected 33 rows for the eight-slot counterexample where the original Pass B default selected 32. Mixed lexical and neural batches matched width-one seeded output. The HTTP tests exercised 64 simultaneous streams, cancellation during submit and grammar binding, disconnected admission waiters and an unread 8 MiB SSE frame.
