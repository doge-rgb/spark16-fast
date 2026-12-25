#include <cmath>
#include <condition_variable>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <mutex>
#include <thread>
#include <vector>

#include "s16_cpu_ref.hpp"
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
        std::printf("  [PASS] %-46s\n", #fn);             \
    } while (0)

void test_canonical_buckets_and_tree_cost_v2() {
    using namespace s16;

    S16_CHECK(select_canonical_graph_bucket(1u) == 1u);
    S16_CHECK(select_canonical_graph_bucket(8u) == 8u);
    S16_CHECK(select_canonical_graph_bucket(9u) == 10u);
    S16_CHECK(select_canonical_graph_bucket(17u) == 20u);
    S16_CHECK(select_canonical_graph_bucket(24u) == 24u);
    S16_CHECK(select_canonical_graph_bucket(130u) == 192u);

    TreeCostV2 tc;
    tc.reset_defaults(38.2f, 1.35f);
    for (int i = 0; i < 16; ++i) {
        tc.observe_step(16u, 5u, 58.0f);
    }
    S16_CHECK(tc.observations() == 16ULL);
    const float r = tc.renewal_rate_tok_per_ms();
    S16_CHECK(r > 0.05f && r < 0.15f);

    /* High survival candidate must be admitted; near-zero survival tail must be pruned */
    S16_CHECK(tc.should_admit_candidate(0.85f, 4u, 24u, 1u));
    S16_CHECK(!tc.should_admit_candidate(0.005f, 16u, 24u, 1u));
    S16_CHECK(!tc.should_admit_candidate(0.99f, 24u, 24u, 1u));
}

void test_baker_skeleton_sam_and_4gram_pld() {
    using namespace s16;

    /* Structural code pattern:
     *   [10 ('def'), 200 (fnA), 11 ('('), 201 (argX), 12 ('):'), 13 ('return'), 201 (argX), 14 ('+1')]
     * Followed later by renamed identifiers:
     *   [10 ('def'), 350 (fnB), 11 ('('), 351 (argY), 12 ('):')]
     * Baker prev-occurrence skeleton SAM matches the structural template and predicts [13, ...]! */
    SkeletonSamIndex sam;
    const int32_t history[] = {
        5, 6, 10, 200, 11, 201, 12, 13, 201, 14, 15, 7, 8
    };
    sam.extend_span(history, sizeof(history) / sizeof(history[0]));

    const int32_t query_tail[] = {10, 350, 11, 351, 12};
    int32_t drafted[6]{};
    float   confs[6]{};
    uint32_t matched_len = 0u;
    const uint32_t n_sam = sam.propose_continuation(query_tail, 5u, 4u, drafted, confs, &matched_len);
    S16_CHECK(n_sam >= 3u);
    S16_CHECK(matched_len >= 4u);
    S16_CHECK(drafted[0] == 13); /* 'return' predicted despite renamed fnB/argY! */

    /* Allocation-free 4-gram PromptLookup */
    PromptLookup4Gram pld;
    const int32_t ptoks[] = {40, 41, 42, 99, 100, 101, 102, 50, 51};
    pld.ingest_tokens(ptoks, sizeof(ptoks) / sizeof(ptoks[0]));

    int32_t p_out[4]{};
    float   p_conf[4]{};
    const uint32_t n_pld = pld.propose_chain(40, 41, 42, 4u, p_out, p_conf);
    S16_CHECK(n_pld == 4u);
    S16_CHECK(p_out[0] == 99 && p_out[1] == 100 && p_out[2] == 101 && p_out[3] == 102);
    S16_CHECK(p_conf[0] > p_conf[3]);
}

void test_dspark_1rank_vs_16rank_rollout_and_tree_verify() {
    using namespace s16;

    const S16ModelConfig cfg = S16ModelConfig::micro_16rank();
    const S16ClusterTopology topo = S16ClusterTopology::default_spark16();
    const uint32_t V = cfg.vocab_size;

    std::vector<bf16_t> taps(cfg.dspark_fusion_in_dim());
    for (size_t i = 0u; i < taps.size(); ++i) {
        taps[i] = bf16_t::from_float(0.15f * std::sin(static_cast<float>(i) * 0.13f));
    }

    /* 1-Rank unsharded DSpark rollout */
    engine::ShardedModelWeights w1;
    w1.init_from_seed(cfg, 0u, 1u, 1u, 1u, 777ULL);
    uint64_t seq1 = 1ULL;
    std::vector<DraftCandidateBranch> branches_1rank;
    DSparkTreePlanner::run_dspark_sharded_rollout(
        cfg, w1.dspark, w1.lm_head_vocab_shard.data(),
        0u, 1u, nullptr, seq1,
        25, 16, taps.data(), 5u, branches_1rank);
    S16_CHECK(branches_1rank.size() >= 2u);
    S16_CHECK(branches_1rank[0].tokens.size() == 5u);

    /* 16-Rank sharded DSpark rollout over SimulatedK2K8Fabric */
    auto hub = create_simulated_k2k8_hub(16u);
    std::vector<std::vector<DraftCandidateBranch>> branches_16(16u);
    std::vector<std::thread> threads;
    threads.reserve(16u);

    std::mutex              bar_mu;
    std::condition_variable bar_cv;
    uint32_t                init_ready   = 0u;
    uint32_t                rollout_done = 0u;

    for (uint32_t r = 0u; r < 16u; ++r) {
        threads.emplace_back([&, r]() {
            engine::ShardedModelWeights wr;
            wr.init_from_seed(cfg, r, 16u, 16u, 1u, 777ULL);

            const DirectSlabLayout layout = DirectSlabLayout::compute(16u, 262144u);
            void* slab = nullptr;
            S16_CHECK(::posix_memalign(&slab, 4096u, layout.total_slab_bytes) == 0 && slab != nullptr);
            std::memset(slab, 0, layout.total_slab_bytes);

            auto fab = create_simulated_k2k8_fabric(hub);
            S16_CHECK(fab && fab->init(topo, r, slab, layout));

            {
                std::unique_lock<std::mutex> lk(bar_mu);
                ++init_ready;
                if (init_ready == 16u) {
                    bar_cv.notify_all();
                } else {
                    bar_cv.wait(lk, [&]() { return init_ready == 16u; });
                }
            }

            uint64_t seqr = 1ULL;
            DSparkTreePlanner::run_dspark_sharded_rollout(
                cfg, wr.dspark, wr.lm_head_vocab_shard.data(),
                r, 16u, fab.get(), seqr,
                25, 16, taps.data(), 5u, branches_16[r]);

            {
                std::unique_lock<std::mutex> lk(bar_mu);
                ++rollout_done;
                if (rollout_done == 16u) {
                    bar_cv.notify_all();
                } else {
                    bar_cv.wait(lk, [&]() { return rollout_done == 16u; });
                }
            }

            fab->shutdown();
            std::free(slab);
        });
    }
    for (auto& th : threads) th.join();

    /* All 16 ranks must agree identically, and match 1-rank greedy Markov branch! */
    for (uint32_t r = 1u; r < 16u; ++r) {
        S16_CHECK(branches_16[r].size() == branches_16[0].size());
        S16_CHECK(branches_16[r][0].tokens == branches_16[0][0].tokens);
    }
    S16_CHECK(branches_16[0][0].tokens == branches_1rank[0].tokens);

    /* Assemble multi-branch WireTreeCmd & verify lossless Greedy / SharedGumbel / BlockVerify */
    DraftCandidateBranch sam_branch{};
    sam_branch.tokens      = {branches_16[0][0].tokens[0], 42, 43, 44};
    sam_branch.probs       = {0.85f, 0.88f, 0.80f, 0.72f};
    sam_branch.confidences = {0.85f, 0.88f, 0.80f, 0.72f};
    branches_16[0].push_back(sam_branch);

    TreeCostV2 tc;
    const WireTreeCmd tree = DSparkTreePlanner::assemble_speculative_tree(
        0, 16, 25, 16u, 1u, SpecVerifyMode::kGreedy,
        0.0f, 1.0f, 12345ULL, 1ULL, false, tc, branches_16[0]);

    S16_CHECK(tree.validate_topology());
    S16_CHECK(tree.num_nodes > 4u && tree.num_nodes <= 16u);

    /* Construct target logits favoring the SAM fork [node0 -> tok0 -> 42 -> 43 -> bonus 77] */
    std::vector<float> target_logits(static_cast<size_t>(tree.num_nodes) * V, -2.0f);
    /* Find node indices along [25 (root 0) -> tok0 -> 42 -> 43] */
    int32_t n_tok0 = -1, n_42 = -1, n_43 = -1;
    for (uint16_t i = 1u; i < tree.num_nodes; ++i) {
        if (tree.nodes[i].parent_idx == 0 && tree.nodes[i].token_id == branches_16[0][0].tokens[0]) {
            n_tok0 = i;
        }
    }
    S16_CHECK(n_tok0 > 0);
    for (uint16_t i = 1u; i < tree.num_nodes; ++i) {
        if (tree.nodes[i].parent_idx == n_tok0 && tree.nodes[i].token_id == 42) n_42 = i;
    }
    S16_CHECK(n_42 > 0);
    for (uint16_t i = 1u; i < tree.num_nodes; ++i) {
        if (tree.nodes[i].parent_idx == n_42 && tree.nodes[i].token_id == 43) n_43 = i;
    }
    S16_CHECK(n_43 > 0);

    target_logits[0u * V + static_cast<size_t>(tree.nodes[n_tok0].token_id)] = 12.0f;
    target_logits[static_cast<size_t>(n_tok0) * V + 42u] = 12.0f;
    target_logits[static_cast<size_t>(n_42)   * V + 43u] = 12.0f;
    target_logits[static_cast<size_t>(n_43)   * V + 77u] = 12.0f; /* bonus token 77! */

    const auto out_greedy = cpu_ref::verify_speculative_tree_ref(tree, target_logits.data(), V);
    S16_CHECK(out_greedy.accepted_leaf_idx == static_cast<uint16_t>(n_43));
    S16_CHECK(out_greedy.bonus_token_id == 77);

    /* Stochastic Shared-Gumbel & Sun BlockVerify must also accept validly within bounds */
    WireTreeCmd tree_gumbel = tree;
    tree_gumbel.verify_mode = static_cast<uint8_t>(SpecVerifyMode::kSharedGumbel);
    tree_gumbel.temperature = 0.7f;
    const auto out_gumbel = cpu_ref::verify_speculative_tree_ref(tree_gumbel, target_logits.data(), V);
    S16_CHECK(out_gumbel.accepted_leaf_idx < tree.num_nodes);
    S16_CHECK(out_gumbel.bonus_token_id >= 0 && static_cast<uint32_t>(out_gumbel.bonus_token_id) < V);

    WireTreeCmd tree_bv = tree;
    tree_bv.verify_mode = static_cast<uint8_t>(SpecVerifyMode::kBlockVerify);
    tree_bv.temperature = 0.7f;
    const auto out_bv = cpu_ref::verify_speculative_tree_ref(tree_bv, target_logits.data(), V);
    S16_CHECK(out_bv.accepted_leaf_idx < tree.num_nodes);
    S16_CHECK(out_bv.bonus_token_id >= 0 && static_cast<uint32_t>(out_bv.bonus_token_id) < V);
}

} // namespace

int main() {
    std::printf("=== spark16-fast Phase 2B Speculative Tree & DSpark Suite ===\n");
    S16_RUN_TEST(test_canonical_buckets_and_tree_cost_v2);
    S16_RUN_TEST(test_baker_skeleton_sam_and_4gram_pld);
    S16_RUN_TEST(test_dspark_1rank_vs_16rank_rollout_and_tree_verify);
    std::printf("=== ALL %d SPECULATIVE TREE SUITES PASSED 100%% ===\n", g_tests_run);
    return 0;
}
