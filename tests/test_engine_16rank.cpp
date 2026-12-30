#include <dlfcn.h>
#include <sys/stat.h>
#include <unistd.h>

#include <algorithm>
#include <cmath>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <string>
#include <thread>
#include <vector>

#include "s16_cpu_ref.hpp"
#include "s16_fast.h"
#include "s16_gpu_engine.cuh"
#include "s16_pack_loader.hpp"
#include "s16_rdma.hpp"
#include "s16_spec_planner.hpp"

namespace {

int g_tests_run = 0;

#define S16_CHECK(cond)                                                                      \
    do {                                                                                     \
        if (!(cond)) {                                                                       \
            std::fprintf(stderr, "[FAIL] %s:%d: assertion failed: %s\n", __FILE__, __LINE__, \
                         #cond);                                                             \
            std::exit(1);                                                                    \
        }                                                                                    \
    } while (0)

#define S16_RUN_TEST(fn)                                  \
    do {                                                  \
        ++g_tests_run;                                    \
        fn();                                             \
        std::printf("  [PASS] %-50s\n", #fn);             \
    } while (0)

/* ============================================================================
 * 1. 1-Rank Golden CPU Oracle vs 16-Rank K_2 □ K_8 Parity (EP=16, SP=16+EP=16, EP=8xTP=2)
 * ============================================================================ */

void test_1rank_vs_16rank_oracle_parity() {
    /* A. micro_16rank(): 16-token SP=16 + EP=16 prefill (exercises all 8 OwnerCache slots, KDA,
     *    back-to-back MLA+DSA, L0 Dense SiTU, Latent MXFP4 MoE ep16_dispatch/combine, AttnRes) */
    const S16ModelConfig micro = S16ModelConfig::micro_16rank();
    int32_t prompt16[16];
    for (int i = 0; i < 16; ++i) prompt16[i] = 10 + i * 3;

    const auto rep_micro_sp16 =
        s16::cpu_ref::run_1rank_vs_16rank_parity_check(micro, prompt16, 16u, 42ULL);
    std::printf("    micro_16rank SP=16+EP=16 (16 tok): max_diff=%.6f mean_diff=%.6f top1_match=%d rdma=%zu B\n",
                rep_micro_sp16.max_abs_logit_diff, rep_micro_sp16.mean_abs_logit_diff,
                rep_micro_sp16.top1_token_exact_match ? 1 : 0, rep_micro_sp16.total_rdma_bytes);
    S16_CHECK(rep_micro_sp16.passed);
    S16_CHECK(rep_micro_sp16.top1_token_exact_match);
    S16_CHECK(rep_micro_sp16.total_rdma_bytes > 0u);

    /* B. mini_golden(): 7-token non-multiple-of-16 forward + 16-token SP=16+EP=16 forward */
    const S16ModelConfig mini = S16ModelConfig::mini_golden();
    const int32_t prompt7[7] = {12, 45, 78, 103, 211, 309, 412};
    const auto rep_mini =
        s16::cpu_ref::run_1rank_vs_16rank_parity_check(mini, prompt7, 7u, 99ULL);
    std::printf("    mini_golden TP=16+EP=16 (7 tok) : max_diff=%.6f mean_diff=%.6f top1_match=%d rdma=%zu B\n",
                rep_mini.max_abs_logit_diff, rep_mini.mean_abs_logit_diff,
                rep_mini.top1_token_exact_match ? 1 : 0, rep_mini.total_rdma_bytes);
    S16_CHECK(rep_mini.passed);
    S16_CHECK(rep_mini.top1_token_exact_match);

    /* C. Verify 16-Rank EP=8 x MoE-TP=2 (intra-switch pos^1 PAIR_LOCAL) matches 1-Rank & EP=16! */
    std::vector<s16::engine::StepForwardResult> reference;
    auto run_c_api_greedy = [&](uint32_t world_sz, uint32_t ep_sz, uint32_t moe_tp_sz) -> std::vector<int32_t> {
        s16_init_cfg_t cfg{};
        cfg.abi_version    = S16_ABI_VERSION;
        cfg.struct_size    = sizeof(cfg);
        cfg.rank           = 0u;
        cfg.world_size     = world_sz;
        cfg.ep_size        = ep_sz;
        cfg.moe_tp_size    = moe_tp_sz;
        cfg.max_slots      = 8u;
        cfg.kv_pool_tokens = 512u;
        cfg.max_tree_nodes = 1u; /* non-spec M=1 baseline */
        cfg.init_flags     = S16_INIT_FLAG_CPU_BACKEND | S16_INIT_FLAG_MICRO_16RANK |
                             ((world_sz > 1u) ? S16_INIT_FLAG_SIM_FABRIC : 0u);

        s16_engine_t* eng = nullptr;
        S16_CHECK(s16_engine_create(&cfg, &eng) == S16_OK && eng != nullptr);
        eng->record_probes = true;

        const int32_t p[6] = {15, 29, 43, 57, 71, 85};
        s16_submit_opts_t opts{};
        opts.request_id     = 1001ULL;
        opts.max_new_tokens = 5u;
        opts.temperature    = 0.0f;
        opts.req_flags      = S16_REQ_FLAG_IGNORE_EOS;
        S16_CHECK(s16_engine_submit(eng, p, 6u, &opts) == S16_OK);

        std::vector<int32_t> out;
        size_t step = 0u;
        while (out.size() < 5u) {
            s16_step_token_t step_toks[16]{};
            uint32_t n = 0u;
            S16_CHECK(s16_engine_step(eng, step_toks, 16u, &n) == S16_OK);
            // A single BF16 midpoint can change a later decode token.
            // Check each sublayer before the error propagates through the cache.
            const auto& fwd = eng->last_fwd;
            S16_CHECK(fwd.probe_attn_out.size() == micro.num_hidden_layers);
            if (world_sz == 1u) {
                reference.push_back(fwd);
            } else {
                S16_CHECK(step < reference.size());
                S16_CHECK(fwd.probe_attnres_mix == reference[step].probe_attnres_mix);
                S16_CHECK(fwd.probe_attn_out == reference[step].probe_attn_out);
                S16_CHECK(fwd.probe_ffn_out == reference[step].probe_ffn_out);
            }
            ++step;
            for (uint32_t i = 0u; i < n; ++i) out.push_back(step_toks[i].token_id);
        }
        S16_CHECK(step == reference.size());
        s16_engine_destroy(eng);
        return out;
    };

    const auto seq_1rank    = run_c_api_greedy(1u,  1u,  1u);
    const auto seq_16_ep16  = run_c_api_greedy(16u, 16u, 1u);
    const auto seq_16_ep8tp2= run_c_api_greedy(16u, 8u,  2u);
    S16_CHECK(seq_1rank == seq_16_ep16);
    S16_CHECK(seq_1rank == seq_16_ep8tp2);
}

/* ============================================================================
 * 2. Explicit 16-Thread Lockstep + Speculative Tree Parity + 0-ULP Delta-Log Replay Audit
 * ============================================================================ */

void test_16thread_spec_tree_and_delta_log_kda_exactness() {
    /* Spawn ALL 16 ranks explicitly on 16 threads sharing an external SimulatedK2K8Hub! */
    auto hub = s16::create_simulated_k2k8_hub(16u);
    std::vector<s16_engine_t*> engines(16u, nullptr);

    auto make_cfg = [&](uint32_t rank, uint32_t max_tree) {
        s16_init_cfg_t c{};
        c.abi_version         = S16_ABI_VERSION;
        c.struct_size         = sizeof(c);
        c.rank                = rank;
        c.world_size          = 16u;
        c.ep_size             = 16u;
        c.moe_tp_size         = 1u;
        c.max_slots           = 16u;
        c.kv_pool_tokens      = 1024u;
        c.max_tree_nodes      = max_tree;
        c.external_fabric_hub = &hub;
        c.init_flags          = S16_INIT_FLAG_SIM_FABRIC | S16_INIT_FLAG_CPU_BACKEND |
                                S16_INIT_FLAG_MICRO_16RANK | S16_INIT_FLAG_DSPARK |
                                ((rank > 0u) ? S16_INIT_FLAG_WORKER : 0u);
        return c;
    };

    std::vector<std::thread> create_threads;
    for (uint32_t r = 0u; r < 16u; ++r) {
        create_threads.emplace_back([&, r]() {
            const s16_init_cfg_t c = make_cfg(r, 16u);
            S16_CHECK(s16_engine_create(&c, &engines[r]) == S16_OK && engines[r] != nullptr);
        });
    }
    for (auto& th : create_threads) th.join();

    /* Start worker loops on ranks 1..15 */
    std::vector<std::thread> worker_loops;
    for (uint32_t r = 1u; r < 16u; ++r) {
        worker_loops.emplace_back([eng = engines[r]]() {
            while (!eng->shutdown_done.load()) {
                uint32_t dummy = 0u;
                if (s16_engine_step(eng, nullptr, 0u, &dummy) != S16_OK) break;
            }
        });
    }

    /* Prompt with repeated ngram structure so SAM/PLD + DSpark exercise multi-branch tree verification */
    const int32_t prompt[16] = {20, 21, 22, 23, 24, 25, 20, 21, 22, 23, 24, 25, 20, 21, 22, 23};

    s16_submit_opts_t opts{};
    opts.request_id     = 2001ULL;
    opts.max_new_tokens = 12u;
    opts.temperature    = 0.0f;
    opts.req_flags      = S16_REQ_FLAG_IGNORE_EOS | S16_REQ_FLAG_SPEC_TREE;
    S16_CHECK(s16_engine_submit(engines[0], prompt, 16u, &opts) == S16_OK);

    std::vector<int32_t> spec_tokens;
    bool audited_delta_log_0ulp = false;
    uint32_t verified_slots = 0u;

    while (spec_tokens.size() < 12u) {
        s16_step_token_t out[32]{};
        uint32_t n = 0u;
        S16_CHECK(s16_engine_step(engines[0], out, 32u, &n) == S16_OK);
        if (n && !(out[0].token_flags & S16_TOK_FLAG_PREFILL_DONE)) ++verified_slots;
        if (n && (out[0].token_flags & S16_TOK_FLAG_PREFILL_DONE)) {
            uint32_t invalid_count = 1u;
            S16_CHECK(s16_engine_step(engines[0], nullptr, 1u, &invalid_count) == S16_ERR_INVALID_ARG);
            S16_CHECK(invalid_count == 0u && engines[0]->slots[0].generated_tokens == 1u);
        }

        /* Audit Delta-Log Replay KDA Tree Commit vs Verify-Stage In-Flight Leaf State!
         * Before flushing pending_truncates, engines[0]->pending_truncates[0] holds accepted_tree_leaf,
         * and token_pos == -2 on S16_PROBE_KDA_SSM_STATE reads the verify-stage in-flight leaf state! */
        if (!audited_delta_log_0ulp && !engines[0]->pending_truncates.empty() &&
            spec_tokens.size() + n < 12u) {
            const int16_t leaf = engines[0]->pending_truncates.back().item.accepted_tree_leaf;
            const auto& dl = engines[0]->kv_kda.slot_inflight_deltas[0];
            if (leaf >= 0 && static_cast<size_t>(leaf) < dl.verify_inflight_ssm.size()) {
                /* Copy verify-stage in-flight FP32 ssm_state BEFORE commit */
                const std::vector<float> expected_inflight_ssm =
                    dl.verify_inflight_ssm[static_cast<size_t>(leaf)];

                /* Flush CoalescedTruncate -> triggers Delta-Log Replay KDA Tree Commit across all 16 ranks! */
                S16_CHECK(s16_engine_idle_tick(engines[0], 100u) == S16_OK);

                std::vector<float> committed_ssm(expected_inflight_ssm.size(), -1.0f);
                s16_parity_probe_t probe{};
                probe.slot          = 0;
                probe.layer_idx     = 0;
                probe.token_pos     = 0;
                probe.probe_kind    = S16_PROBE_KDA_SSM_STATE;
                probe.out_f32_buf   = committed_ssm.data();
                probe.out_buf_elems = committed_ssm.size();
                S16_CHECK(s16_engine_parity_probe(engines[0], &probe) == S16_OK);

                /* 0-ULP bit-for-bit equality between verify-stage leaf state and Delta-Log Replay committed state! */
                S16_CHECK(committed_ssm == expected_inflight_ssm);
                audited_delta_log_0ulp = true;
            }
        }

        for (uint32_t i = 0u; i < n; ++i) {
            spec_tokens.push_back(out[i].token_id);
        }
    }
    S16_CHECK(audited_delta_log_0ulp);
    S16_CHECK(spec_tokens.size() == 12u);

    s16_metrics_t spec_metrics{};
    S16_CHECK(s16_engine_metrics(engines[0], &spec_metrics) == S16_OK);
    S16_CHECK(spec_metrics.draft_tokens_total > 0ULL);
    S16_CHECK(verified_slots > 0u);
    S16_CHECK(std::fabs(spec_metrics.mean_accept_len - 11.0f / verified_slots) < 1e-6f);

    /* Compare against W=1 non-speculative greedy run on the exact same 16-rank cluster! */
    s16_submit_opts_t nonspec_opts{};
    nonspec_opts.request_id          = 2002ULL;
    nonspec_opts.max_new_tokens      = 12u;
    nonspec_opts.temperature         = 0.0f;
    nonspec_opts.max_spec_tree_nodes = 1u; /* force M=1 non-spec */
    nonspec_opts.req_flags           = S16_REQ_FLAG_IGNORE_EOS | S16_REQ_FLAG_NO_PREFIX_CACHE;
    S16_CHECK(s16_engine_submit(engines[0], prompt, 16u, &nonspec_opts) == S16_OK);

    std::vector<int32_t> nonspec_tokens;
    while (nonspec_tokens.size() < 12u) {
        s16_step_token_t out[16]{};
        uint32_t n = 0u;
        S16_CHECK(s16_engine_step(engines[0], out, 16u, &n) == S16_OK);
        for (uint32_t i = 0u; i < n; ++i) nonspec_tokens.push_back(out[i].token_id);
    }

    /* Lossless invariant: W=16 Tree-DSpark + SAM + PLD greedy sequence MUST equal W=1 non-spec 100%! */
    S16_CHECK(spec_tokens == nonspec_tokens);
    verified_slots += 11u; // W=1 verifies every token after the prefill output.
    uint32_t decoded = 22u;

    // Interleave one-node and multi-node requests, then temporarily
    // restrict every slot to a single emitted token before resuming.
    const uint32_t widths[] = {1u, 2u, 8u, 4u};
    std::vector<std::vector<int32_t>> batch_tokens(4u);
    for (uint32_t i = 0u; i < 4u; ++i) {
        auto batch_opts = nonspec_opts;
        batch_opts.request_id = 2010u + i;
        batch_opts.max_new_tokens = 4u + i;
        batch_opts.max_spec_tree_nodes = widths[i];
        S16_CHECK(s16_engine_submit(engines[0], prompt, 16u, &batch_opts) == S16_OK);
    }
    uint32_t produced = 0u;
    for (uint32_t iter = 0u; produced < 22u && iter < 30u; ++iter) {
        s16_step_token_t out[32]{};
        uint32_t n = 0u;
        const uint32_t budget = (iter == 1u || iter == 2u) ? 4u : 32u;
        const uint64_t before = engines[0]->tree_cost.observations();
        const uint64_t accepted = engines[0]->metrics.accepted_tokens_total;
        S16_CHECK(s16_engine_step(engines[0], out, budget, &n) == S16_OK);
        S16_CHECK(n <= budget);
        S16_CHECK(engines[0]->tree_cost.observations() == before + (iter ? 1u : 0u));
        if (!iter) {
            S16_CHECK(n == 4u);
            S16_CHECK(engines[0]->last_fwd.prefill_spans.size() == 4u);
            for (uint32_t j = 0; j < n; ++j) {
                S16_CHECK((out[j].token_flags & S16_TOK_FLAG_PREFILL_DONE) != 0u);
                S16_CHECK(out[j].request_id == 2010u + j);
            }
        }
        uint32_t accepted_in_batch = 0u;
        bool seen[4]{};
        for (uint32_t j = 0; j < n; ++j) {
            const size_t i = out[j].request_id - 2010u;
            S16_CHECK(i < 4u && out[j].draft_tree_size <= widths[i]);
            if (!(out[j].token_flags & S16_TOK_FLAG_PREFILL_DONE)) {
                ++decoded;
                if (!seen[i]) ++verified_slots;
                seen[i] = true;
            }
            if (budget == 4u || widths[i] == 1u) S16_CHECK(out[j].draft_tree_size == 1u);
            const auto reported = std::count_if(out, out + n, [&](const s16_step_token_t& other) {
                return other.request_id == out[j].request_id;
            });
            S16_CHECK(out[j].accepted_in_step == reported);
            if (out[j].token_flags & S16_TOK_FLAG_SPEC_ACCEPTED) ++accepted_in_batch;
            S16_CHECK(out[j].seq_pos == static_cast<int32_t>(16u + batch_tokens[i].size()));
            batch_tokens[i].push_back(out[j].token_id);
        }
        S16_CHECK(engines[0]->metrics.accepted_tokens_total == accepted + accepted_in_batch);
        S16_CHECK(std::fabs(engines[0]->metrics.mean_accept_len -
                            static_cast<float>(decoded) / verified_slots) < 1e-6f);
        produced += n;
    }
    S16_CHECK(produced == 22u);
    for (size_t i = 0; i < batch_tokens.size(); ++i) {
        S16_CHECK(batch_tokens[i].size() == 4u + i);
        S16_CHECK(std::equal(batch_tokens[i].begin(), batch_tokens[i].end(), nonspec_tokens.begin()));
    }

    // Same seeded target sample for W=1 and a speculative sibling, even
    // when one batch advances more than one token in a single step.
    for (uint32_t i = 0; i < 2; ++i) {
        auto sample = nonspec_opts;
        sample.request_id = 2050u + i;
        sample.max_new_tokens = 12u;
        sample.max_spec_tree_nodes = i ? 8u : 1u;
        sample.temperature = 1.0f;
        sample.top_p = 0.95f;
        sample.seed = 42u;
        S16_CHECK(s16_engine_submit(engines[0], prompt, 16u, &sample) == S16_OK);
    }
    std::vector<int32_t> draws[2];
    for (unsigned it = 0; it < 16 && draws[0].size() + draws[1].size() < 24u; ++it) {
        s16_step_token_t out[16]{};
        uint32_t n = 0;
        S16_CHECK(s16_engine_step(engines[0], out, 16u, &n) == S16_OK);
        for (uint32_t j = 0; j < n; ++j) {
            const auto i = out[j].request_id - 2050u;
            S16_CHECK(i < 2u);
            draws[i].push_back(out[j].token_id);
        }
    }
    S16_CHECK(draws[0].size() == 12u && draws[0] == draws[1]);

    /* Flush final truncate & shut down Rank 0 -> broadcasts CMD_SHUTDOWN to workers 1..15 */
    S16_CHECK(s16_engine_idle_tick(engines[0], 100u) == S16_OK);
    for (uint32_t r = 1u; r < 16u; ++r) {
        engines[r]->shutdown_done.store(true);
    }
    s16_engine_destroy(engines[0]);
    for (auto& th : worker_loops) th.join();
    for (uint32_t r = 1u; r < 16u; ++r) {
        s16_engine_destroy(engines[r]);
    }
}

/* ============================================================================
 * 3. Co-Snapshotting HybridRadixPrefixCache (OwnerCache Pages + KDA State) & dlopen ABI
 * ============================================================================ */

void test_hybrid_radix_kda_snapshot_parity_and_dlopen() {
    s16_init_cfg_t cfg{};
    cfg.abi_version          = S16_ABI_VERSION;
    cfg.struct_size          = sizeof(cfg);
    cfg.rank                 = 0u;
    cfg.world_size           = 16u;
    cfg.ep_size              = 16u;
    cfg.moe_tp_size          = 1u;
    cfg.max_slots            = 16u;
    cfg.kv_pool_tokens       = 2048u;
    cfg.max_tree_nodes       = 8u;
    cfg.prefill_chunk_tokens = 64u; /* Slices at 64-tok page boundaries & co-snapshots KDA state! */
    cfg.init_flags           = S16_INIT_FLAG_SIM_FABRIC | S16_INIT_FLAG_CPU_BACKEND |
                               S16_INIT_FLAG_MICRO_16RANK | S16_INIT_FLAG_VRM_PACE;

    s16_engine_t* eng = nullptr;
    S16_CHECK(s16_engine_create(&cfg, &eng) == S16_OK && eng != nullptr);

    s16_engine_info_t info{};
    S16_CHECK(s16_engine_info(eng, &info) == S16_OK);
    S16_CHECK(info.world_size == 16u);
    S16_CHECK((info.capabilities & S16_CAP_OWNER_CACHE_8) != 0ULL);
    S16_CHECK((info.capabilities & S16_CAP_DELTA_LOG_KDA) != 0ULL);
    S16_CHECK((info.capabilities & S16_CAP_RADIX_KDA_SNAP) != 0ULL);

    /* 140-token prompt: blocks 0..63 and 64..127 get co-snapshotted (MLA/DSA pages + KDA recurrent state!) */
    std::vector<int32_t> prompt_a(140), prompt_b(140);
    for (size_t i = 0u; i < 140u; ++i) {
        const int32_t t = static_cast<int32_t>((i * 7u + 11u) % 400u);
        prompt_a[i] = t;
        prompt_b[i] = (i < 128u) ? t : static_cast<int32_t>((i * 13u + 5u) % 400u);
    }

    /* Request 1: Populates Radix + KDA snapshot cache under tenant salt 0xCAFEULL */
    s16_submit_opts_t opts_a{};
    opts_a.request_id      = 3001ULL;
    opts_a.cache_salt_hash = 0xCAFEULL;
    opts_a.max_new_tokens  = 4u;
    opts_a.temperature     = 0.0f;
    opts_a.req_flags       = S16_REQ_FLAG_IGNORE_EOS;
    S16_CHECK(s16_engine_submit(eng, prompt_a.data(), 140u, &opts_a) == S16_OK);

    uint32_t got_a = 0u;
    while (got_a < 4u) {
        s16_step_token_t out[8]{};
        uint32_t n = 0u;
        S16_CHECK(s16_engine_step(eng, out, 8u, &n) == S16_OK);
        got_a += n;
    }

    /* Request 2: Warm Radix + KDA resume on prompt_b (shares 128-token prefix, differs on last 12 tokens!) */
    s16_submit_opts_t opts_b_warm{};
    opts_b_warm.request_id      = 3002ULL;
    opts_b_warm.cache_salt_hash = 0xCAFEULL;
    opts_b_warm.max_new_tokens  = 6u;
    opts_b_warm.temperature     = 0.0f;
    opts_b_warm.req_flags       = S16_REQ_FLAG_IGNORE_EOS;
    S16_CHECK(s16_engine_submit(eng, prompt_b.data(), 140u, &opts_b_warm) == S16_OK);

    std::vector<int32_t> warm_tokens;
    uint32_t reported_cached = 0u;
    while (warm_tokens.size() < 6u) {
        s16_step_token_t out[8]{};
        uint32_t n = 0u;
        S16_CHECK(s16_engine_step(eng, out, 8u, &n) == S16_OK);
        for (uint32_t i = 0u; i < n; ++i) {
            reported_cached = out[i].cached_prefix_tokens;
            warm_tokens.push_back(out[i].token_id);
        }
    }
    S16_CHECK(reported_cached == 128u);

    /* Request 3: Cold run on prompt_b (`S16_REQ_FLAG_NO_PREFIX_CACHE`) -> MUST match warm_tokens 100%! */
    s16_submit_opts_t opts_b_cold{};
    opts_b_cold.request_id      = 3003ULL;
    opts_b_cold.cache_salt_hash = 0xCAFEULL;
    opts_b_cold.max_new_tokens  = 6u;
    opts_b_cold.temperature     = 0.0f;
    opts_b_cold.req_flags       = S16_REQ_FLAG_IGNORE_EOS | S16_REQ_FLAG_NO_PREFIX_CACHE;
    S16_CHECK(s16_engine_submit(eng, prompt_b.data(), 140u, &opts_b_cold) == S16_OK);

    std::vector<int32_t> cold_tokens;
    while (cold_tokens.size() < 6u) {
        s16_step_token_t out[8]{};
        uint32_t n = 0u;
        S16_CHECK(s16_engine_step(eng, out, 8u, &n) == S16_OK);
        for (uint32_t i = 0u; i < n; ++i) cold_tokens.push_back(out[i].token_id);
    }
    S16_CHECK(warm_tokens == cold_tokens);

    /* Request 3B (Regression #45-2): 129-token prompt (128 cached + 1 single suffix prefill token!)
     * Verifies 1-token prefill chunk commits BOTH KDA state and slot_seq_lens identically to cold 129-tok prefill! */
    std::vector<int32_t> prompt_129(129);
    for (size_t i = 0u; i < 128u; ++i) prompt_129[i] = prompt_a[i];
    prompt_129[128] = 333;

    s16_submit_opts_t opts_129_warm{};
    opts_129_warm.request_id      = 3012ULL;
    opts_129_warm.cache_salt_hash = 0xCAFEULL;
    opts_129_warm.max_new_tokens  = 6u;
    opts_129_warm.temperature     = 0.0f;
    opts_129_warm.req_flags       = S16_REQ_FLAG_IGNORE_EOS;
    S16_CHECK(s16_engine_submit(eng, prompt_129.data(), 129u, &opts_129_warm) == S16_OK);

    std::vector<int32_t> warm_129;
    uint32_t cached_129 = 0u;
    while (warm_129.size() < 6u) {
        s16_step_token_t out[8]{};
        uint32_t n = 0u;
        S16_CHECK(s16_engine_step(eng, out, 8u, &n) == S16_OK);
        for (uint32_t i = 0u; i < n; ++i) {
            cached_129 = out[i].cached_prefix_tokens;
            warm_129.push_back(out[i].token_id);
        }
    }
    S16_CHECK(cached_129 == 128u);

    s16_submit_opts_t opts_129_cold = opts_129_warm;
    opts_129_cold.request_id = 3013ULL;
    opts_129_cold.req_flags  = S16_REQ_FLAG_IGNORE_EOS | S16_REQ_FLAG_NO_PREFIX_CACHE;
    S16_CHECK(s16_engine_submit(eng, prompt_129.data(), 129u, &opts_129_cold) == S16_OK);

    std::vector<int32_t> cold_129;
    while (cold_129.size() < 6u) {
        s16_step_token_t out[8]{};
        uint32_t n = 0u;
        S16_CHECK(s16_engine_step(eng, out, 8u, &n) == S16_OK);
        for (uint32_t i = 0u; i < n; ++i) cold_129.push_back(out[i].token_id);
    }
    S16_CHECK(warm_129 == cold_129);

    /* Request 3C: Single-token cold prompt (prompt_len == 1) */
    const int32_t prompt_1[1] = {77};
    s16_submit_opts_t opts_1{};
    opts_1.request_id     = 3014ULL;
    opts_1.max_new_tokens = 4u;
    opts_1.temperature    = 0.0f;
    opts_1.req_flags      = S16_REQ_FLAG_IGNORE_EOS | S16_REQ_FLAG_NO_PREFIX_CACHE;
    S16_CHECK(s16_engine_submit(eng, prompt_1, 1u, &opts_1) == S16_OK);
    std::vector<int32_t> out_1;
    while (out_1.size() < 4u) {
        s16_step_token_t out[8]{};
        uint32_t n = 0u;
        S16_CHECK(s16_engine_step(eng, out, 8u, &n) == S16_OK);
        for (uint32_t i = 0u; i < n; ++i) out_1.push_back(out[i].token_id);
    }
    S16_CHECK(out_1.size() == 4u);

    /* Multimodal MoonViT3d submission + </think>-deferred JSON grammar + pace deadline test */
    S16_CHECK(s16_engine_set_pace_deadline_us(eng, 250000ULL) == S16_OK);
    std::vector<uint8_t> fake_rgb(3u * 8u * 8u, 180u);
    s16_image_ref_t img{};
    img.pixels_or_bytes      = fake_rgb.data();
    img.byte_len             = fake_rgb.size();
    img.width                = 8u;
    img.height               = 8u;
    img.temporal_frames      = 1u;
    img.media_token_offset   = 1u;
    img.num_media_pad_tokens = 1u;
    img.pixel_format         = 0u;

    const int32_t mm_prompt[4] = {10, 493 /* micro_16rank <|media_pad|> */, 11, 12};
    s16_submit_opts_t mm_opts{};
    mm_opts.request_id     = 3004ULL;
    mm_opts.max_new_tokens = 2u;
    mm_opts.req_flags      = S16_REQ_FLAG_IGNORE_EOS | S16_REQ_FLAG_THINKING_ON | S16_REQ_FLAG_GRAMMAR_ACTIVE;
    S16_CHECK(s16_engine_submit_multimodal(eng, mm_prompt, 4u, &img, 1u, &mm_opts) == S16_OK);
    const char schema[] = "{\"type\":\"object\"}";
    S16_CHECK(s16_engine_set_request_grammar(eng, 3004ULL, schema, sizeof(schema) - 1u) == S16_OK);

    uint32_t mm_got = 0u;
    while (mm_got < 2u) {
        s16_step_token_t out[8]{};
        uint32_t n = 0u;
        S16_CHECK(s16_engine_step(eng, out, 8u, &n) == S16_OK);
        for (uint32_t i = 0u; i < n; ++i) {
            S16_CHECK((out[i].token_flags & S16_TOK_FLAG_IN_THINK) != 0u);
        }
        mm_got += n;
    }

    s16_engine_destroy(eng);

    /* Verify dlopen + s16_bind_api_table dynamic symbol binding on libs16_cpu */
#if defined(__APPLE__)
    const char* lib_path = "build/libs16_cpu.dylib";
#else
    const char* lib_path = "build/libs16_cpu.so";
#endif
    void* dlh = ::dlopen(lib_path, RTLD_NOW | RTLD_LOCAL);
    if (dlh != nullptr) {
        s16_api_table_t api{};
        S16_CHECK(s16_bind_api_table(dlh, ::dlsym, &api) == S16_OK);
        S16_CHECK(api.abi_version() == S16_ABI_VERSION);
        S16_CHECK(api.parity_probe != nullptr);
        ::dlclose(dlh);
    }
}

void test_ragged_prefill_and_salted_snapshots() {
    s16_init_cfg_t cfg{};
    cfg.abi_version = S16_ABI_VERSION;
    cfg.struct_size = sizeof(cfg);
    cfg.world_size = cfg.ep_size = 16u;
    cfg.moe_tp_size = 1u;
    cfg.max_slots = 4u;
    cfg.max_tree_nodes = 24u;
    cfg.prefill_chunk_tokens = 1024u;
    cfg.kv_pool_tokens = 2048u;
    cfg.init_flags = S16_INIT_FLAG_SIM_FABRIC | S16_INIT_FLAG_CPU_BACKEND |
                     S16_INIT_FLAG_MICRO_16RANK | S16_INIT_FLAG_DSPARK;
    s16_engine_t* eng = nullptr;
    S16_CHECK(s16_engine_create(&cfg, &eng) == S16_OK && eng);
    std::vector<int32_t> prompt(538u);
    for (size_t i = 0; i < prompt.size(); ++i) prompt[i] = static_cast<int32_t>((i * 7u + 3u) % 400u);
    prompt[355] = eng->model_cfg.xtml_open_token_id;
    auto submit = [&](uint32_t id, uint32_t len, uint64_t salt, bool cache = true) {
        s16_submit_opts_t opts{};
        opts.request_id = id;
        opts.cache_salt_hash = salt;
        opts.max_new_tokens = 1u;
        opts.req_flags = S16_REQ_FLAG_IGNORE_EOS | (cache ? 0u : S16_REQ_FLAG_NO_PREFIX_CACHE);
        S16_CHECK(s16_engine_submit(eng, prompt.data(), len, &opts) == S16_OK);
    };
    s16_step_token_t out[4]{};
    auto step = [&](uint32_t budget, uint32_t expected) {
        uint32_t n = 0u;
        const auto before = eng->metrics.steps_total;
        S16_CHECK(s16_engine_step(eng, out, budget, &n) == S16_OK);
        S16_CHECK(n == expected && eng->metrics.steps_total == before + 1u);
        for (uint32_t i = 0; i < n; ++i) {
            S16_CHECK(out[i].token_flags & S16_TOK_FLAG_PREFILL_DONE);
            S16_CHECK(out[i].token_flags & S16_TOK_FLAG_FINISHED_LENGTH);
        }
    };

    // The third slot must remain queued when only two outputs fit.
    submit(1u, 140u, 91u);
    submit(2u, 75u, 92u);
    submit(3u, 129u, 93u);
    step(2u, 2u);
    S16_CHECK(out[0].request_id == 1u && out[1].request_id == 2u);
    S16_CHECK(eng->last_fwd.prefill_spans[0].snap_rows[0] == 128u);
    S16_CHECK(eng->last_fwd.prefill_spans[1].snap_rows[0] == 64u);
    step(4u, 1u);
    S16_CHECK(out[0].request_id == 3u && !out[0].cached_prefix_tokens);

    prompt[138] = 271;
    submit(4u, 140u, 91u);
    submit(5u, 75u, 92u);
    submit(6u, 129u, 93u);
    submit(7u, 140u, 94u);
    step(4u, 4u);
    const uint32_t expected[] = {128u, 64u, 128u, 0u};
    for (uint32_t i = 0; i < 4; ++i) S16_CHECK(out[i].cached_prefix_tokens == expected[i]);
    S16_CHECK(out[0].token_id == out[3].token_id);
    for (uint32_t i = 0; i < 3; ++i) {
        const int32_t warm = out[i].token_id;
        const uint32_t len = out[i].prompt_tokens;
        submit(10u + i, len, 0u, false);
        step(1u, 1u);
        S16_CHECK(!out[0].cached_prefix_tokens && out[0].token_id == warm);
    }

    submit(20u, 538u, 95u);
    step(1u, 1u);
    const auto span = eng->last_fwd.prefill_spans.front();
    S16_CHECK(span.snap_rows[0] == 355u && span.snap_rows[1] == 448u && span.snap_rows[2] == 512u);
    prompt[490] = 319;
    submit(21u, 538u, 95u);
    step(1u, 1u);
    S16_CHECK(out[0].cached_prefix_tokens == 448u);
    prompt[362] = 212;
    submit(22u, 538u, 95u);
    step(1u, 1u);
    S16_CHECK(out[0].cached_prefix_tokens == 355u);

    // Without a structural marker an unaligned final 128-token question
    // can reach a third page. Reuse its preceding checkpoint.
    prompt[355] = 72;
    submit(23u, 538u, 96u);
    step(1u, 1u);
    prompt[410] = 88;
    submit(24u, 538u, 96u);
    step(1u, 1u);
    S16_CHECK(out[0].cached_prefix_tokens == 400u);

    // A completed 83-token turn parks a 19-token partial page. Two
    // continuations must receive independent, byte-identical copies and
    // leave the parked page untouched when their suffixes diverge.
    submit(25u, 83u, 97u);
    step(1u, 1u);
    submit(26u, 101u, 97u);
    prompt[83] = 242;
    submit(27u, 101u, 97u);
    const auto& kv = eng->kv_kda;
    const auto& a = kv.slot_page_tables[0];
    const auto& b = kv.slot_page_tables[1];
    S16_CHECK(a.size() == 2u && b.size() == 2u && a[0] == b[0] && a[1] != b[1]);
    S16_CHECK(kv.kv_vmm.ref_count(a[1]) == 1u && kv.kv_vmm.ref_count(b[1]) == 1u);
    const size_t stride = eng->model_cfg.num_mla_layers * s16::kKvPageTokens;
    S16_CHECK(!std::memcmp(kv.dsa_pages.data() + a[1] * stride, kv.dsa_pages.data() + b[1] * stride,
                           stride * sizeof(s16::DsaIndexKTokenEntry)));
    S16_CHECK(kv.slot_kda_ssm[0] == kv.slot_kda_ssm[1] && kv.slot_kda_conv[0] == kv.slot_kda_conv[1]);
    step(2u, 2u);
    S16_CHECK(out[0].cached_prefix_tokens == 83u && out[1].cached_prefix_tokens == 83u);
    const auto warm_b = out[1].token_id;
    submit(28u, 101u, 97u, false);
    step(1u, 1u);
    S16_CHECK(out[0].token_id == warm_b && !out[0].cached_prefix_tokens);
    prompt[83] = 187;
    submit(29u, 101u, 97u);
    submit(30u, 101u, 97u, false);
    step(2u, 2u);
    S16_CHECK(out[0].cached_prefix_tokens == 83u && !out[1].cached_prefix_tokens);
    S16_CHECK(out[0].token_id == out[1].token_id);
    s16_engine_destroy(eng);
}

/* ============================================================================
 * 4. Real 16-Rank `.s16p` Shard Loading (`EP=16` & `EP=8 x MoE-TP=2`, Stacked w13,
 *    SfAtom32x4, Hybrid 1b/2b, DSpark & MoonViT3d) vs 1-Rank `CpuRefModelRunner`
 * ============================================================================ */

void test_s16p_16rank_pack_path_and_moonvit_parity() {
    const S16ModelConfig mcfg = S16ModelConfig::micro_16rank();

    char base_dir[128]{};
    std::snprintf(base_dir, sizeof(base_dir), "/tmp/s16_eng16_pack_%d", static_cast<int>(::getpid()));
    (void)::mkdir(base_dir, 0755);
    const std::string dir_1r    = std::string(base_dir) + "/w1";
    const std::string dir_ep16  = std::string(base_dir) + "/ep16";
    const std::string dir_ep8tp2= std::string(base_dir) + "/ep8tp2";

    /* Write 1-rank unsharded .s16p + 16-rank EP=16 .s16p + 16-rank EP=8xTP=2 .s16p
     * ALL with stack_w13=true, swizzle_sfatom=true, hybrid_scales=true, DSpark & Vision! */
    s16::pack::SyntheticPackOptions p1{};
    p1.world_size     = 1u;
    p1.ep_size        = 1u;
    p1.moe_tp_size    = 1u;
    p1.seed           = 20261226ULL;
    p1.stack_w13      = true;
    p1.swizzle_sfatom = true;
    p1.hybrid_scales  = true;
    p1.include_dspark = true;
    p1.include_vision = true;

    std::vector<std::string> paths_1r, paths_ep16, paths_ep8tp2;
    std::string err;
    S16_CHECK(s16::pack::write_synthetic_s16p_shards(mcfg, dir_1r, "k31", p1, &paths_1r, &err));

    s16::pack::SyntheticPackOptions p16 = p1;
    p16.world_size  = 16u;
    p16.ep_size     = 16u;
    p16.moe_tp_size = 1u;
    S16_CHECK(s16::pack::write_synthetic_s16p_shards(mcfg, dir_ep16, "k31", p16, &paths_ep16, &err));

    s16::pack::SyntheticPackOptions p8x2 = p1;
    p8x2.world_size  = 16u;
    p8x2.ep_size     = 8u;
    p8x2.moe_tp_size = 2u;
    S16_CHECK(s16::pack::write_synthetic_s16p_shards(mcfg, dir_ep8tp2, "k31", p8x2, &paths_ep8tp2, &err));

    /* Fail-closed guard: passing rank03.s16p to rank 0 must return S16_ERR_PACK_CORRUPT */
    {
        s16_init_cfg_t bad_cfg{};
        bad_cfg.abi_version   = S16_ABI_VERSION;
        bad_cfg.struct_size   = sizeof(bad_cfg);
        bad_cfg.rank          = 0u;
        bad_cfg.world_size    = 16u;
        bad_cfg.ep_size       = 16u;
        bad_cfg.moe_tp_size   = 1u;
        bad_cfg.pack_path     = paths_ep16[3].c_str();
        bad_cfg.init_flags    = S16_INIT_FLAG_CPU_BACKEND | S16_INIT_FLAG_MICRO_16RANK;
        auto bad_hub          = s16::create_simulated_k2k8_hub(16u);
        bad_cfg.external_fabric_hub = &bad_hub;
        s16_engine_t* bad_eng = nullptr;
        S16_CHECK(s16_engine_create(&bad_cfg, &bad_eng) == S16_ERR_PACK_CORRUPT && bad_eng == nullptr);
    }

    /* 1-Rank Golden Oracle (`CpuRefModelRunner`) loaded directly from paths_1r[0] */
    s16::pack::PackVmmLoader ref_loader;
    S16_CHECK(ref_loader.load_file(paths_1r[0].c_str(), {}, &err) == S16_OK);
    s16::cpu_ref::CpuRefModelRunner ref_runner;
    S16_CHECK(ref_runner.init(mcfg, &ref_loader, nullptr, nullptr, &err));

    const int32_t text_prompt[16] = {11, 22, 33, 44, 55, 66, 77, 88, 11, 22, 33, 44, 55, 66, 77, 88};
    std::vector<int32_t> ref_text_gen;
    {
        std::vector<float> logits;
        S16_CHECK(ref_runner.forward_tokens(text_prompt, 16u, true, logits, nullptr, 0u, &err));
        const uint32_t V = mcfg.vocab_size;
        const float* last_row = logits.data() + 15u * V;
        int32_t next_tok = static_cast<int32_t>(std::max_element(last_row, last_row + V) - last_row);
        ref_text_gen.push_back(next_tok);
        for (uint32_t step = 1u; step < 7u; ++step) {
            S16_CHECK(ref_runner.forward_tokens(&next_tok, 1u, false, logits, nullptr, 0u, &err));
            next_tok = static_cast<int32_t>(std::max_element(logits.begin(), logits.end()) - logits.begin());
            ref_text_gen.push_back(next_tok);
        }
    }

    /* Multimodal 1-Rank Golden Oracle (`MoonViT3d` + `PatchMergerMLPV2` on 8x8 normalized CHW image) */
    std::vector<float> norm_rgb_chw(3u * 8u * 8u);
    for (size_t i = 0u; i < norm_rgb_chw.size(); ++i) {
        norm_rgb_chw[i] = 0.65f * std::cos(static_cast<float>(i) * 0.19f);
    }
    const int32_t mm_prompt[4] = {14, mcfg.media_placeholder_token_id /* 493 */, 27, 39};
    std::vector<int32_t> ref_mm_gen;
    {
        ref_runner.reset_state(512u);
        std::vector<s16::bf16_t> vis_emb;
        S16_CHECK(ref_runner.encode_vision(norm_rgb_chw.data(), 1u, 8u, 8u, vis_emb));
        S16_CHECK(vis_emb.size() == mcfg.hidden_size); /* (8/4)/2 x (8/4)/2 = 1 merged token */

        std::vector<float> logits;
        S16_CHECK(ref_runner.forward_tokens(mm_prompt, 4u, true, logits, vis_emb.data(), 1u, &err));
        const uint32_t V = mcfg.vocab_size;
        const float* last_row = logits.data() + 3u * V;
        int32_t next_tok = static_cast<int32_t>(std::max_element(last_row, last_row + V) - last_row);
        ref_mm_gen.push_back(next_tok);
        for (uint32_t step = 1u; step < 4u; ++step) {
            S16_CHECK(ref_runner.forward_tokens(&next_tok, 1u, false, logits, nullptr, 0u, &err));
            next_tok = static_cast<int32_t>(std::max_element(logits.begin(), logits.end()) - logits.begin());
            ref_mm_gen.push_back(next_tok);
        }
    }

    /* Run 16-Rank .s16p Engine for BOTH EP=16 (with DSpark speculative tree!) AND EP=8 x MoE-TP=2 */
    auto run_16rank_from_s16p = [&](const std::string& rank0_s16p,
                                    uint32_t ep_sz,
                                    uint32_t moe_tp_sz,
                                    uint32_t max_tree,
                                    std::vector<int32_t>& out_text,
                                    std::vector<int32_t>& out_mm) {
        s16_init_cfg_t ic{};
        ic.abi_version    = S16_ABI_VERSION;
        ic.struct_size    = sizeof(ic);
        ic.rank           = 0u;
        ic.world_size     = 16u;
        ic.ep_size        = ep_sz;
        ic.moe_tp_size    = moe_tp_sz;
        ic.max_slots      = 8u;
        ic.kv_pool_tokens = 512u;
        ic.max_tree_nodes = max_tree;
        ic.pack_path      = rank0_s16p.c_str();
        ic.init_flags     = S16_INIT_FLAG_SIM_FABRIC | S16_INIT_FLAG_CPU_BACKEND |
                            S16_INIT_FLAG_MICRO_16RANK | S16_INIT_FLAG_DSPARK | S16_INIT_FLAG_VISION;

        s16_engine_t* eng = nullptr;
        S16_CHECK(s16_engine_create(&ic, &eng) == S16_OK && eng != nullptr);

        s16_submit_opts_t topts{};
        topts.request_id     = 4001ULL;
        topts.max_new_tokens = 7u;
        topts.temperature    = 0.0f;
        topts.req_flags      = S16_REQ_FLAG_IGNORE_EOS | S16_REQ_FLAG_SPEC_TREE;
        S16_CHECK(s16_engine_submit(eng, text_prompt, 16u, &topts) == S16_OK);

        out_text.clear();
        while (out_text.size() < 7u) {
            s16_step_token_t st[16]{};
            uint32_t n = 0u;
            S16_CHECK(s16_engine_step(eng, st, 16u, &n) == S16_OK);
            for (uint32_t i = 0u; i < n; ++i) out_text.push_back(st[i].token_id);
        }

        s16_image_ref_t img{};
        img.pixels_or_bytes      = reinterpret_cast<const uint8_t*>(norm_rgb_chw.data());
        img.byte_len             = norm_rgb_chw.size() * sizeof(float);
        img.width                = 8u;
        img.height               = 8u;
        img.temporal_frames      = 1u;
        img.media_token_offset   = 1u;
        img.num_media_pad_tokens = 1u;
        img.pixel_format         = 1u; /* pre-normalized float CHW_T */

        s16_submit_opts_t mopts{};
        mopts.request_id     = 4002ULL;
        mopts.max_new_tokens = 4u;
        mopts.temperature    = 0.0f;
        mopts.req_flags      = S16_REQ_FLAG_IGNORE_EOS | S16_REQ_FLAG_NO_PREFIX_CACHE;
        S16_CHECK(s16_engine_submit_multimodal(eng, mm_prompt, 4u, &img, 1u, &mopts) == S16_OK);

        out_mm.clear();
        while (out_mm.size() < 4u) {
            s16_step_token_t st[16]{};
            uint32_t n = 0u;
            S16_CHECK(s16_engine_step(eng, st, 16u, &n) == S16_OK);
            for (uint32_t i = 0u; i < n; ++i) out_mm.push_back(st[i].token_id);
        }

        s16_engine_destroy(eng);
    };

    std::vector<int32_t> ep16_text, ep16_mm, ep8tp2_text, ep8tp2_mm;
    run_16rank_from_s16p(paths_ep16[0],   16u, 1u, 12u, ep16_text,   ep16_mm);
    run_16rank_from_s16p(paths_ep8tp2[0], 8u,  2u, 12u, ep8tp2_text, ep8tp2_mm);

    S16_CHECK(ep16_text   == ref_text_gen);
    S16_CHECK(ep8tp2_text == ref_text_gen);
    S16_CHECK(ep16_mm     == ref_mm_gen);
    S16_CHECK(ep8tp2_mm   == ref_mm_gen);

    /* Clean up temporary .s16p shards */
    for (const auto& p : paths_1r)     (void)::unlink(p.c_str());
    for (const auto& p : paths_ep16)   (void)::unlink(p.c_str());
    for (const auto& p : paths_ep8tp2) (void)::unlink(p.c_str());
    (void)::rmdir(dir_1r.c_str());
    (void)::rmdir(dir_ep16.c_str());
    (void)::rmdir(dir_ep8tp2.c_str());
    (void)::rmdir(base_dir);
}

void test_verify_metadata_wire() {
    using namespace s16;
    using Meta = gpu_engine::GpuVerifyTreeSamplingMeta;
    constexpr uint32_t vocab = S16_K31_VOCAB_SIZE;
    constexpr uint32_t words = (vocab + 31u) / 32u;
    constexpr size_t budget = RdmaCtrlRingConfig::kSlotBytes - 8192u;
    static_assert(16u * words * sizeof(uint32_t) > budget);

    StartupAgreement current{};
    current.protocol_rev = kStartupProtocolRev;
    current.max_slots = 1;
    auto old = current;
    old.protocol_rev = 4;
    S16_CHECK(!verify_startup_agreement(current, old, 1));

    // Three slots, including a non-grammar slot. Masks cover dense free
    // text, sparse control tags, dead branches, raw data and previous-row
    // exceptions across an unarmed node. A new tree resets the reference.
    constexpr uint32_t ntrees = 3;
    WireTreeCmd trees[ntrees]{};
    Meta meta[ntrees];
    for (uint32_t t = 0; t < ntrees; ++t) {
        trees[t].num_nodes = t == 0 ? 32 : 16;
        auto& m = meta[t];
        m.top_k = 3 + t;
        m.return_logprobs = t % 2;
        m.frequency_penalty = 0.25f;
        m.presence_penalty = -0.5f;
        m.sparse_gen_counts = {{1, 3}, {int32_t(vocab - 1), 2}};
        if (t == 1) continue;
        m.has_grammar = 1;
        m.node_grammar_armed.assign(trees[t].num_nodes, 1);
        m.node_grammar_any_allowed.assign(trees[t].num_nodes, 1);
        m.global_grammar_bits.assign(size_t(trees[t].num_nodes) * words, UINT32_MAX);
        auto row = [&](unsigned u) { return m.global_grammar_bits.data() + size_t(u) * words; };
        for (uint32_t i = 0; i < words; ++i) row(0)[i] = 0x9e3779b9u * (i + 1);
        m.node_grammar_armed[1] = 0;
        std::copy_n(row(0), words, row(2));
        row(2)[words - 1] ^= 0xffu;
        std::copy_n(row(2), words, row(3));
        std::fill_n(row(4), words, 0u);
        m.node_grammar_any_allowed[4] = 0;
        for (unsigned u = 5; u < trees[t].num_nodes; ++u) {
            if (u % 2) std::fill_n(row(u), words, 0u);
            row(u)[u] = 1u << (u % 32);
        }
    }
    // Use a nonaligned prefix to model a coalesced truncate frame.
    std::vector<uint8_t> bytes(7, 0u);
    S16_CHECK(engine::serialize_gpu_verify_metas(trees, meta, ntrees, vocab, bytes, budget));
    S16_CHECK(bytes.size() < 3u * words * sizeof(uint32_t));
    std::vector<Meta> decoded;
    auto decode = [&](size_t cap) {
        size_t pos = 7;
        return engine::deserialize_gpu_verify_metas(bytes.data(), cap, pos, trees, ntrees, vocab, decoded);
    };
    S16_CHECK(decode(bytes.size()));
    for (unsigned t = 0; t < ntrees; ++t) {
        const auto& a = meta[t];
        const auto& b = decoded[t];
        S16_CHECK(a.top_k == b.top_k && a.has_grammar == b.has_grammar);
        S16_CHECK(a.return_logprobs == b.return_logprobs);
        S16_CHECK(a.frequency_penalty == b.frequency_penalty && a.presence_penalty == b.presence_penalty);
        S16_CHECK(a.sparse_gen_counts == b.sparse_gen_counts);
        S16_CHECK(a.node_grammar_armed == b.node_grammar_armed);
        S16_CHECK(a.node_grammar_any_allowed == b.node_grammar_any_allowed);
        S16_CHECK(a.global_grammar_bits == b.global_grammar_bits);
    }
    S16_CHECK(!decode(bytes.size() - 1));
    bytes.push_back(0);
    S16_CHECK(!decode(bytes.size()));

    // Distinct incompressible masks must fall back at the slot boundary.
    auto& big = meta[0];
    for (size_t i = 0; i < big.global_grammar_bits.size(); ++i) {
        big.global_grammar_bits[i] = static_cast<uint32_t>(i + 1u);
    }
    bytes.clear();
    S16_CHECK(!engine::serialize_gpu_verify_metas(trees, meta, 1, vocab, bytes, budget));

    // Reject corrupt sparse records: previous at row zero, index past
    // the end and duplicate index. The final two exceptions cost 12 B.
    trees[0].num_nodes = 1;
    std::fill_n(big.global_grammar_bits.data(), words, 0u);
    big.global_grammar_bits[1] = 1u;
    big.global_grammar_bits[words - 1u] = 8u;
    bytes.assign(7, 0u);
    S16_CHECK(engine::serialize_gpu_verify_metas(trees, meta, 1, vocab, bytes, budget));
    auto single = [&]() {
        size_t pos = 7;
        return engine::deserialize_gpu_verify_metas(bytes.data(), bytes.size(), pos, trees, 1, vocab, decoded);
    };
    S16_CHECK(single());
    for (const uint16_t invalid : {uint16_t(1), static_cast<uint16_t>(words)}) {
        std::memcpy(bytes.data() + bytes.size() - 6u, &invalid, sizeof(invalid));
        S16_CHECK(!single());
    }
    const uint16_t previous = 0x8000u;
    bytes.resize(bytes.size() - 12u);
    std::memcpy(bytes.data() + bytes.size() - 2u, &previous, sizeof(previous));
    S16_CHECK(!single());
}

} // namespace

int main() {
    std::printf("=== spark16-fast Phase 2B 16-Rank Lockstep Engine Verification ===\n");
    S16_RUN_TEST(test_verify_metadata_wire);
    S16_RUN_TEST(test_1rank_vs_16rank_oracle_parity);
    S16_RUN_TEST(test_16thread_spec_tree_and_delta_log_kda_exactness);
    S16_RUN_TEST(test_hybrid_radix_kda_snapshot_parity_and_dlopen);
    S16_RUN_TEST(test_ragged_prefill_and_salted_snapshots);
    S16_RUN_TEST(test_s16p_16rank_pack_path_and_moonvit_parity);
    std::printf("=== ALL %d 16-RANK ENGINE SUITES PASSED 100%% ===\n", g_tests_run);
    return 0;
}
