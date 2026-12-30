#include <algorithm>
#include <array>
#include <cmath>
#include <condition_variable>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <limits>
#include <mutex>
#include <set>
#include <string>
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
    S16_CHECK(select_canonical_graph_bucket(130u) == 160u);

    TreeCostV2 tc;
    S16_CHECK(tc.predicted_step_ms(1u) == 50.0f);
    S16_CHECK(std::fabs(tc.predicted_step_ms(8u) - 92.0f) < 1e-4f);
    S16_CHECK(std::fabs(tc.marginal_node_cost_ms(6u) - 6.0f) < 1e-4f);
    S16_CHECK(std::fabs(tc.marginal_node_cost_ms(4u, 4u) - 2.6f) < 1e-4f);
    for (const uint32_t rows : {1u, 4u, 8u, 24u, 128u}) {
        tc.observe_step(rows, rows, tc.predicted_step_ms(rows));
        S16_CHECK(std::fabs(tc.predicted_step_ms(1u) - 50.0f) < 1e-4f);
        const float hurdle = tc.admission_survival_hurdle(5u, 1u);
        S16_CHECK(hurdle >= 0.24f && hurdle <= 0.26f);
    }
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

void test_dspark_ragged_batches() {
    using namespace s16;
    for (uint32_t n : {1u, 4u, 8u, 16u, 32u, 64u}) {
        std::vector<WireDsparkDraft> drafts;
        std::vector<uint32_t> labels;
        std::vector<std::vector<DraftCandidateBranch>> branches(n);
        for (uint32_t i = 0; i < n; ++i) {
            const uint32_t slot = (i * 13u + 5u) % 64u;
            const uint32_t depth = 1u + i % 7u;
            drafts.push_back({slot, static_cast<int32_t>(31u + i), static_cast<int32_t>(100u + i), depth});
            for (uint32_t j = 0; j < depth; ++j) labels.push_back(slot * 16u + j);
        }
        auto predict = [](uint32_t label, int32_t previous) {
            const int32_t token = static_cast<int32_t>((label + 3u * static_cast<uint32_t>(previous)) % 983u);
            return DsparkCandidates{token, token + 1, 0.7f, 0.2f, 0.8f};
        };
        uint32_t depth_calls = 0u;
        auto evaluate = [&](const DsparkTransition* input, uint32_t rows, DsparkCandidates* output) {
            uint32_t expected = 0;
            for (const auto& d : drafts) {
                if (d.depth > depth_calls) expected += depth_calls && depth_calls < 3u ? 2u : 1u;
            }
            S16_CHECK(rows == expected);
            for (uint32_t r = 0; r < rows; ++r) {
                S16_CHECK(input[r].row < labels.size());
                const uint32_t label = labels[input[r].row];
                S16_CHECK(label % 16u == depth_calls);
                output[r] = predict(label, input[r].previous);
            }
            ++depth_calls;
            return true;
        };
        S16_CHECK(dspark_batch_rollout(drafts.data(), n, branches.data(), evaluate));
        S16_CHECK(depth_calls == std::min(7u, n));
        for (uint32_t i = 0; i < n; ++i) {
            const auto& d = drafts[i];
            S16_CHECK(branches[i].size() == (d.depth == 1u ? 2u : 3u));
            for (uint32_t fork = 0; fork < branches[i].size(); ++fork) {
                const auto& b = branches[i][fork];
                const uint32_t length = fork == 0u ? d.depth : std::min(d.depth, fork == 1u ? 3u : 2u);
                S16_CHECK(b.tokens.size() == length && b.probs.size() == length && b.confidences.size() == length);
                int32_t prev = d.anchor_token;
                for (uint32_t j = 0; j < length; ++j) {
                    const auto p = predict(d.slot * 16u + j, prev);
                    const bool use_second = (fork == 1u && j == 0u) || (fork == 2u && j == 1u);
                    prev = use_second ? p.second : p.first;
                    S16_CHECK(b.tokens[j] == prev);
                    S16_CHECK(b.probs[j] == (use_second ? p.p1 : p.p0));
                    const float scale = fork == 1u ? 0.65f : (fork == 2u && j == 1u ? 0.7f : 1.0f);
                    S16_CHECK(b.confidences[j] == p.confidence * scale);
                }
            }
        }
        drafts[0].depth = 0u;
        S16_CHECK(!dspark_batch_rollout(drafts.data(), n, branches.data(), evaluate));
        drafts[0].depth = S16_DSPARK_BLOCK_SIZE + 1u;
        S16_CHECK(!dspark_batch_rollout(drafts.data(), n, branches.data(), evaluate));
    }
}

void test_multiorder_suffix_and_single_stream_reservation() {
    using namespace s16;
    PromptLookup4Gram index;
    std::vector<int32_t> hist;
    for (int32_t i = 0; i < 36; ++i) hist.push_back(300 + i);
    // Shorter, more recent matches must not shadow the 12-token suffix.
    hist.insert(hist.end(), {309, 310, 311, 41, 309, 310, 311, 43});
    index.ingest_tokens(hist.data(), hist.size());
    int32_t tokens[24]{};
    float conf[24]{};
    S16_CHECK(index.propose_suffix(hist.data(), 12u, 24u, tokens, conf) == 24u);
    S16_CHECK(tokens[0] == 312 && tokens[23] == 335 && conf[0] >= 0.93f);
    S16_CHECK(index.propose_suffix(hist.data() + 6u, 6u, 24u, tokens, conf) == 24u);
    S16_CHECK(tokens[0] == 312);
    index.reset();
    const int32_t prefix[] = {4, 5, 6, 200, 8, 9, 10, 200, 21};
    const int32_t edited[] = {4, 5, 6, 420, 8, 9, 10};
    index.ingest_tokens(prefix, std::size(prefix));
    S16_CHECK(index.propose_suffix(edited, std::size(edited), 24u, tokens, conf) == 2u);
    S16_CHECK(tokens[0] == 420 && tokens[1] == 21 && conf[0] < 0.93f);
    S16_CHECK(index.propose_suffix(prefix, 7u, 24u, tokens, conf) == 2u && tokens[0] == 200);

    DraftCandidateBranch neural, copy;
    neural.source = DraftCandidateBranch::Source::kDSpark;
    copy.source = DraftCandidateBranch::Source::kSam;
    for (int32_t i = 0; i < 23; ++i) {
        if (i < 7) neural.tokens.push_back(20 + i);
        copy.tokens.push_back(20 + i);
    }
    neural.probs.assign(7u, 0.96f);
    neural.confidences = neural.probs;
    copy.probs.assign(23u, 0.94f);
    copy.confidences = copy.probs;
    for (uint32_t w : {1u, 8u, 16u, 24u}) {
        const auto tree = DSparkTreePlanner::assemble_speculative_tree(
            0, 80, 19, w, 1u, SpecVerifyMode::kGreedy, 0.0f, 1.0f, 42u, 1u, false,
            TreeCostV2{}, {neural, copy});
        S16_CHECK(tree.validate_topology() && tree.num_nodes == w);
        S16_CHECK(tree.nodes[w - 1u].depth == w - 1u);
    }
    // A full primary block ends exactly on a capture boundary, so the
    // optional bucket fill cannot obscure the admission decision.
    auto with_fork = [&](float prob, DraftCandidateBranch::Source source) {
        DraftCandidateBranch alt;
        alt.source = source;
        alt.tokens = {59};
        alt.probs = alt.confidences = {prob};
        return DSparkTreePlanner::assemble_speculative_tree(
            0, 80, 19, 24u, 1u, SpecVerifyMode::kGreedy, 0.0f, 1.0f, 42u, 1u, false,
            TreeCostV2{}, {neural, alt});
    };
    S16_CHECK(with_fork(0.23f, DraftCandidateBranch::Source::kDSpark).num_nodes == 8u);
    S16_CHECK(with_fork(0.27f, DraftCandidateBranch::Source::kDSpark).num_nodes == 9u);
    S16_CHECK(with_fork(0.23f, DraftCandidateBranch::Source::kPromptLookup).num_nodes == 9u);
}

void test_w24_matches_absolute_position_samples() {
    using namespace s16;
    constexpr uint32_t V = 41u;
    constexpr uint32_t W = 24u;
    constexpr uint64_t seed = 42u;
    constexpr int32_t base = 32760;
    for (const auto mode : {SpecVerifyMode::kGreedy, SpecVerifyMode::kSharedGumbel}) {
        const float temperature = mode == SpecVerifyMode::kGreedy ? 0.0f : 1.0f;
        std::array<float, V * W> logits{};
        std::array<int32_t, W> samples{};
        DraftCandidateBranch copy;
        copy.source = DraftCandidateBranch::Source::kSam;
        for (uint32_t i = 0; i < W; ++i) {
            auto* row = logits.data() + V * i;
            for (uint32_t v = 0; v < V; ++v)
                row[v] = static_cast<float>((17u * v + 19u * i) % V) / 7.0f;
            auto single = DSparkTreePlanner::assemble_speculative_tree(
                0, base + i, i ? samples[i - 1u] : 4, 1u, 1u, mode, temperature, 0.95f,
                seed, 1u, false, TreeCostV2{}, {});
            samples[i] = cpu_ref::verify_speculative_tree_ref(single, row, V).bonus_token_id;
            if (i + 1u < W) copy.tokens.push_back(samples[i]);
        }
        copy.probs.assign(W - 1u, 0.95f);
        copy.confidences = copy.probs;
        const auto tree = DSparkTreePlanner::assemble_speculative_tree(
            0, base, 4, W, 1u, mode, temperature, 0.95f, seed, 1u, false, TreeCostV2{}, {copy});
        S16_CHECK(tree.validate_topology() && tree.num_nodes == W);
        const auto result = cpu_ref::verify_speculative_tree_ref(tree, logits.data(), V);
        S16_CHECK(result.accepted_leaf_idx == W - 1u && result.bonus_token_id == samples.back());
        for (uint32_t u = 1; u < W; ++u) S16_CHECK(tree.nodes[u].token_id == samples[u - 1u]);
    }
}

void test_dspark_proposal_continuation() {
    using namespace s16;
    static_assert(gb10_tree_cap(1u) == 24u && gb10_tree_cap(2u) == 6u && gb10_tree_cap(4u) == 6u);
    static_assert(gb10_tree_cap(5u) == 4u && gb10_tree_cap(8u) == 4u &&
                  gb10_tree_cap(16u) == 4u && gb10_tree_cap(32u) == 4u);
    constexpr uint32_t B = S16_DSPARK_BLOCK_SIZE, V = 64u;
    const WireDsparkDraft first{3u, 2046, 10, B};
    WireDsparkDraft next{};
    auto rollout = [](const WireDsparkDraft& draft, std::vector<DraftCandidateBranch>& paths) {
        uint32_t step = 0u;
        return dspark_batch_rollout(&draft, 1u, &paths,
            [&](const DsparkTransition* transitions, uint32_t n, DsparkCandidates* scores) {
                S16_CHECK(n == (draft.proposal_offset ? 1u : std::min(step + 1u, 4u)));
                S16_CHECK(transitions[0].row == step &&
                          transitions[0].previous == draft.anchor_token + static_cast<int32_t>(step));
                ++step;
                for (uint32_t i = 0; i < n; ++i) {
                    const auto& t = transitions[i];
                    const float p = t.row ? 0.995f : 0.7f;
                    scores[i] = {t.previous + 1, t.previous + 9, p, 1.0f - p, 0.97f};
                }
                return true;
            }, true, V);
    };
    std::vector<DraftCandidateBranch> a, b;
    S16_CHECK(rollout(first, a) && a.size() >= 4u && a.front().tokens.size() == B);
    const auto fork = a[1].tokens;
    S16_CHECK(!plan_dspark_continuation(first, a.front(), 15u, next));
    auto weak = a.front();
    weak.confidences.back() = 0.31f;
    S16_CHECK(!plan_dspark_continuation(first, weak, 24u, next));
    weak = a.front();
    weak.probs.back() = 0.44f;
    S16_CHECK(!plan_dspark_continuation(first, weak, 24u, next));
    for (uint32_t i = 1u; i <= 6u; ++i) {
        auto& p = a.front();
        p.tokens.push_back(42);
        p.probs.push_back(0.9f);
        p.confidences.push_back(0.6f);
        S16_CHECK(plan_dspark_continuation(first, p, 16u, next) == (i < 6u));
    }
    S16_CHECK(next.slot == first.slot && next.anchor_pos == 2053 && next.anchor_token == 17 &&
              next.proposal_offset == B && next.depth == B);
    std::vector<DraftCandidateBranch> full;
    auto fresh = next;
    fresh.proposal_offset = 0u;
    S16_CHECK(rollout(fresh, full) && full.size() > 1u);
    S16_CHECK(rollout(next, b) && b.size() == 1u);
    S16_CHECK(b.front().tokens == full.front().tokens && b.front().probs == full.front().probs &&
              b.front().confidences == full.front().confidences);
    S16_CHECK(join_dspark_continuation(a.front(), b.front()));
    S16_CHECK(a[1].tokens == fork && a.front().tokens.size() == 2u * B &&
              a.front().confidences[B] == 0.97f * 0.97f);
    S16_CHECK(!plan_dspark_continuation(next, a.front(), 24u, next));
    const auto tree = DSparkTreePlanner::assemble_speculative_tree(
        first.slot, first.anchor_pos, first.anchor_token, 24u, 1u, SpecVerifyMode::kGreedy,
        0.0f, 1.0f, 0u, 1u, false, TreeCostV2{}, a);
    S16_CHECK(tree.validate_topology() && tree.num_nodes >= 2u * B + 1u);
    std::vector<float> logits(tree.num_nodes * V, 0.0f);
    for (uint32_t i = 0; i < tree.num_nodes; ++i)
        logits[i * V + tree.nodes[i].token_id + 1] = 1.0f;
    auto result = cpu_ref::verify_speculative_tree_ref(tree, logits.data(), V);
    S16_CHECK(tree.nodes[result.accepted_leaf_idx].depth == 14u && result.bonus_token_id == 25);
    // Force a rejection at the block boundary. The target always wins.
    for (uint32_t i = 0; i < tree.num_nodes; ++i)
        if (tree.nodes[i].depth == B) logits[i * V + 55u] = 2.0f;
    result = cpu_ref::verify_speculative_tree_ref(tree, logits.data(), V);
    S16_CHECK(tree.nodes[result.accepted_leaf_idx].depth == B && result.bonus_token_id == 55);

    // Each block passes the primary reservation hurdle on its own. The joint
    // probability falls below it in block two, yet 16 rows can hold both.
    auto primary = full.front();
    primary.probs.assign(B, 0.75f);
    primary.confidences.assign(B, 0.75f);
    S16_CHECK(plan_dspark_continuation(first, primary, 16u, next));
    auto second = primary;
    for (auto& token : second.tokens) token += B;
    S16_CHECK(join_dspark_continuation(primary, second));
    const auto narrow = DSparkTreePlanner::assemble_speculative_tree(
        first.slot, first.anchor_pos, first.anchor_token, 16u, 1u, SpecVerifyMode::kSharedGumbel,
        0.8f, 0.95f, 7u, 1u, true, TreeCostV2{}, {primary});
    S16_CHECK(narrow.validate_topology() && narrow.num_nodes == 2u * B + 1u);
    S16_CHECK(narrow.nodes[2u * B].depth == 2u * B);
}

void test_uniform_markov_lane_replay() {
    using namespace s16;
    // Exercise a missing runner-up, fresh forks and later replacements.
    const WireDsparkDraft drafts[] = {{2u, 4, 33, 7u}, {0u, 11, 61, 7u}};
    std::vector<DraftCandidateBranch> branches[2];
    DsparkRolloutState states[2]{};
    int32_t previous[2][4] = {{33}, {61}};
    uint32_t step = 0u;
    auto evaluate = [&](const DsparkTransition* in, uint32_t n, DsparkCandidates* scores) {
        const uint32_t width = dspark_rows_per_slot(step);
        S16_CHECK(n == 2u * width);
        for (uint32_t i = 0; i < 2u; ++i) {
            auto* group = scores + i * width;
            for (uint32_t f = 0; f < width; ++f) {
                const auto& x = in[i * width + f];
                S16_CHECK(x.row == 7u * i + step && x.previous == previous[i][f]);
                group[f] = {x.previous + 1, x.previous + 10,
                            f ? 0.07f : 0.65f, step || i ? 0.3f : 0.0f, 0.8f};
            }
            const auto fresh = states[i].advance(group, width - 1u, step, 6u, 512u);
            previous[i][0] = group[0].first;
            for (uint32_t f = 0; f + 1u < dspark_rows_per_slot(step + 1u); ++f) {
                previous[i][f + 1u] = fresh == f ? group[0].second :
                    (states[i].lanes[f].branch ? group[f + 1u].first : group[0].first);
            }
        }
        ++step;
        return true;
    };
    S16_CHECK(dspark_batch_rollout(drafts, 2u, branches, evaluate, true, 512u));
    S16_CHECK(step == 7u && branches[0].size() > 3u && branches[1].size() > 3u);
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
        cfg, w1.dspark, w1.embed_vocab_shard.data(), w1.lm_head_vocab_shard.data(),
        0u, 1u, nullptr, seq1,
        25, 16, taps.data(), 5u, branches_1rank);
    S16_CHECK(branches_1rank.size() >= 2u);
    S16_CHECK(branches_1rank[0].tokens.size() == 5u);

    // Zero the LM head so row zero can only select a nonzero token via
    // the Markov transition from the anchor. Change only the anchor ID.
    {
        auto forced = w1.dspark;
        const auto zero = bf16_t::from_float(0.0f);
        const uint32_t rank = cfg.dspark_markov_rank;
        std::fill(forced.markov_w1_vocab.begin(), forced.markov_w1_vocab.end(), zero);
        std::fill(forced.markov_w2_vocab.begin(), forced.markov_w2_vocab.end(), zero);
        std::vector<bf16_t> blank_head(w1.lm_head_vocab_shard.size(), zero);
        for (uint32_t i = 0u; i < 2u; ++i) {
            forced.markov_w1_vocab[(25u + i) * rank + i] = bf16_t::from_float(2.0f);
            forced.markov_w2_vocab[(39u + i) * rank + i] = bf16_t::from_float(4.0f);
        }
        for (int32_t i = 0; i < 2; ++i) {
            std::vector<DraftCandidateBranch> branches;
            DSparkTreePlanner::run_dspark_sharded_rollout(
                cfg, forced, w1.embed_vocab_shard.data(), blank_head.data(), 0u, 1u, nullptr, seq1,
                25 + i, 16, taps.data(), 1u, branches);
            S16_CHECK(!branches.empty() && branches[0].tokens[0] == 39 + i);
        }
    }

    // A layer-free projection isolates the two shared embedding rows.
    {
        auto probe = cfg;
        probe.dspark_num_layers = 0u;
        auto shard = w1.dspark;
        const auto zero = bf16_t::from_float(0.0f);
        const auto one = bf16_t::from_float(1.0f);
        std::fill(shard.markov_w2_vocab.begin(), shard.markov_w2_vocab.end(), zero);
        std::fill(shard.final_norm.begin(), shard.final_norm.end(), one);
        std::vector<bf16_t> emb(w1.embed_vocab_shard.size(), zero);
        std::vector<bf16_t> head(w1.lm_head_vocab_shard.size(), zero);
        emb[25u * cfg.hidden_size] = one;
        emb[static_cast<size_t>(cfg.pad_token_id) * cfg.hidden_size + 1u] = one;
        head[51u * cfg.hidden_size] = one;
        head[52u * cfg.hidden_size + 1u] = one;
        std::vector<DraftCandidateBranch> branches;
        DSparkTreePlanner::run_dspark_sharded_rollout(
            probe, shard, emb.data(), head.data(), 0u, 1u, nullptr, seq1,
            25, 16, taps.data(), 3u, branches);
        const std::vector<int32_t> expected{51, 52, 52};
        S16_CHECK(!branches.empty() && branches.front().tokens == expected);
    }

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
                cfg, wr.dspark, wr.embed_vocab_shard.data(), wr.lm_head_vocab_shard.data(),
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

/* ============================================================================
 * Phase 3 Suite 4: Monte Carlo Pearson Chi^2 Equivalence Proof
 *   W = 8 Multi-Branch Speculative Tree vs W = 1 Sequential Non-Speculative
 *   WITH temperature > 0, top_k, top_p, presence_penalty & frequency_penalty!
 * ============================================================================ */

void compute_exact_penalized_filtered_probs(
    const float* raw_logits,
    const uint32_t* counts,
    uint32_t V,
    float temperature,
    int32_t top_k,
    float top_p,
    float presence_penalty,
    float frequency_penalty,
    std::vector<double>& out_probs)
{
    using namespace s16;
    WireTreeCmd single{};
    single.slot        = 0;
    single.base_pos    = 10;
    single.num_nodes   = 1u;
    single.verify_mode = static_cast<uint8_t>(SpecVerifyMode::kSharedGumbel);
    single.nodes[0]    = {0, -1, 0u, 1.0f, 1.0f};

    std::vector<float> transformed(raw_logits, raw_logits + V);
    WireTreeCmd verify_cmd{};
    engine::prepare_penalized_filtered_tree_logits(
        single, counts, V, temperature, top_k, top_p,
        presence_penalty, frequency_penalty, nullptr,
        transformed.data(), verify_cmd);

    out_probs.assign(V, 0.0);
    double max_l = -std::numeric_limits<double>::infinity();
    for (uint32_t v = 0u; v < V; ++v) {
        if (std::isfinite(transformed[v]) && static_cast<double>(transformed[v]) > max_l) {
            max_l = static_cast<double>(transformed[v]);
        }
    }
    double sum_e = 0.0;
    for (uint32_t v = 0u; v < V; ++v) {
        if (std::isfinite(transformed[v])) {
            out_probs[v] = std::exp(static_cast<double>(transformed[v]) - max_l);
            sum_e += out_probs[v];
        }
    }
    for (uint32_t v = 0u; v < V; ++v) {
        out_probs[v] = (sum_e > 0.0) ? (out_probs[v] / sum_e) : 0.0;
    }
}

/* Wilson-Hilferty upper-tail p-value approximation for Pearson Chi^2(df) */
inline double chi2_wilson_hilferty_pvalue(double chi2, double df) noexcept {
    if (df <= 0.0 || chi2 <= 0.0) return 1.0;
    const double h = 2.0 / (9.0 * df);
    const double z = (std::cbrt(chi2 / df) - (1.0 - h)) / std::sqrt(h);
    return 0.5 * std::erfc(z / std::sqrt(2.0));
}

void test_stochastic_penalties_topk_topp_tree_vs_w1_chi2() {
    using namespace s16;

    constexpr uint32_t V = 10u;
    constexpr float    kTemp  = 0.85f;
    constexpr int32_t  kTopK  = 6;
    constexpr float    kTopP  = 0.90f;
    constexpr float    kPres  = 0.95f;
    constexpr float    kFreq  = 1.15f;

#if defined(__SANITIZE_THREAD__) || defined(__SANITIZE_ADDRESS__)
#define S16_IS_SANITIZED 1
#elif defined(__has_feature)
#if __has_feature(thread_sanitizer) || __has_feature(address_sanitizer)
#define S16_IS_SANITIZED 1
#endif
#endif

    uint32_t num_trials = 250000u;
    if (const char* env_n = std::getenv("S16_CHI2_TRIALS"); env_n && env_n[0] != '\0') {
        const unsigned long parsed = std::strtoul(env_n, nullptr, 10);
        if (parsed >= 10000ul) num_trials = static_cast<uint32_t>(parsed);
    }

    /* Prior committed generated counts: token 1 seen twice, token 4 seen once */
    const std::array<uint32_t, V> base_counts = {0u, 2u, 0u, 0u, 1u, 0u, 0u, 0u, 0u, 0u};

    /* Skewed raw step-1 logits & distinct conditional step-2 logits L2(v | y1) */
    const std::array<float, V> raw_step1 = {
        2.10f, 3.60f, 1.75f, 1.40f, 2.55f, 0.90f, 0.30f, -0.25f, 1.15f, -0.80f
    };
    std::array<std::array<float, V>, V> raw_step2{};
    for (uint32_t y1 = 0u; y1 < V; ++y1) {
        for (uint32_t v = 0u; v < V; ++v) {
            raw_step2[y1][v] =
                1.6f * std::cos(0.73f * static_cast<float>(v) + 0.51f * static_cast<float>(y1)) +
                ((v == y1) ? 1.85f : 0.0f) + /* High self-repeat logit tests ancestor penalty! */
                0.25f * static_cast<float>((v * 3u + y1) % 5u);
        }
    }
    const std::array<float, V> raw_step3 = {
        1.5f, 1.1f, 2.0f, 0.8f, 1.4f, 0.5f, -0.3f, 0.9f, 0.2f, -0.6f
    };

    /* 1. Verify automatic verify_mode promotion (kGreedy -> kSharedGumbel when T > 0 && top_k != 1)
     *    and greedy demotion when T == 0 or top_k == 1! */
    {
        WireTreeCmd t0{};
        t0.num_nodes   = 1u;
        t0.verify_mode = static_cast<uint8_t>(SpecVerifyMode::kGreedy);
        t0.nodes[0]    = {0, -1, 0u, 1.0f, 1.0f};
        std::array<float, V> tmp = raw_step1;
        WireTreeCmd out_v{};
        engine::prepare_penalized_filtered_tree_logits(
            t0, base_counts.data(), V, kTemp, kTopK, kTopP, kPres, kFreq, nullptr, tmp.data(), out_v);
        S16_CHECK(out_v.verify_mode == static_cast<uint8_t>(SpecVerifyMode::kSharedGumbel));
        S16_CHECK(out_v.temperature == 1.0f && out_v.top_p == 1.0f);

        tmp = raw_step1;
        engine::prepare_penalized_filtered_tree_logits(
            t0, base_counts.data(), V, kTemp, /*top_k=*/1, kTopP, kPres, kFreq, nullptr, tmp.data(), out_v);
        S16_CHECK(out_v.verify_mode == static_cast<uint8_t>(SpecVerifyMode::kGreedy));
    }

    /* 2. Exact analytical 2-token joint distribution P_exact(y1, y2) = p1(y1) * p2(y2 | y1) */
    std::vector<double> p1;
    compute_exact_penalized_filtered_probs(
        raw_step1.data(), base_counts.data(), V, kTemp, kTopK, kTopP, kPres, kFreq, p1);

    std::array<std::vector<double>, V> p2_cond{};
    std::array<double, V * V> p_joint{};
    for (uint32_t y1 = 0u; y1 < V; ++y1) {
        std::array<uint32_t, V> c_after_y1 = base_counts;
        ++c_after_y1[y1];
        compute_exact_penalized_filtered_probs(
            raw_step2[y1].data(), c_after_y1.data(), V, kTemp, kTopK, kTopP, kPres, kFreq, p2_cond[y1]);
        for (uint32_t y2 = 0u; y2 < V; ++y2) {
            p_joint[y1 * V + y2] = p1[y1] * p2_cond[y1][y2];
        }
    }

    /* 3. Roll out W = 1 Sequential Non-Speculative baseline (num_trials 2-token sequences) */
    std::array<uint64_t, V * V> w1_joint_counts{};
    for (uint32_t trial = 0u; trial < num_trials; ++trial) {
        const uint64_t seed = 0x9E3779B97F4A7C15ULL ^ (static_cast<uint64_t>(trial) * 0xBF58476D1CE4E5B9ULL);

        /* Step 1 (W = 1) */
        WireTreeCmd s1{};
        s1.slot        = 0;
        s1.base_pos    = 16;
        s1.num_nodes   = 1u;
        s1.verify_mode = 0u; /* Exercises automatic kGreedy -> kSharedGumbel upgrade! */
        s1.philox_seed = seed;
        s1.philox_step = 1ULL;
        s1.nodes[0]    = {7, -1, 0u, 1.0f, 1.0f};

        std::array<float, V> l1 = raw_step1;
        WireTreeCmd v1{};
        engine::prepare_penalized_filtered_tree_logits(
            s1, base_counts.data(), V, kTemp, kTopK, kTopP, kPres, kFreq, nullptr, l1.data(), v1);
        const int32_t y1 = cpu_ref::verify_speculative_tree_ref(v1, l1.data(), V).bonus_token_id;
        S16_CHECK(y1 >= 0 && static_cast<uint32_t>(y1) < V);

        /* Step 2 (W = 1) with updated committed counts */
        std::array<uint32_t, V> counts1 = base_counts;
        ++counts1[static_cast<size_t>(y1)];

        WireTreeCmd s2 = s1;
        s2.base_pos    = 17;
        s2.philox_step = 2ULL;
        s2.nodes[0]    = {y1, -1, 0u, 1.0f, 1.0f};

        std::array<float, V> l2 = raw_step2[static_cast<size_t>(y1)];
        WireTreeCmd v2{};
        engine::prepare_penalized_filtered_tree_logits(
            s2, counts1.data(), V, kTemp, kTopK, kTopP, kPres, kFreq, nullptr, l2.data(), v2);
        const int32_t y2 = cpu_ref::verify_speculative_tree_ref(v2, l2.data(), V).bonus_token_id;
        S16_CHECK(y2 >= 0 && static_cast<uint32_t>(y2) < V);

        ++w1_joint_counts[static_cast<size_t>(y1) * V + static_cast<size_t>(y2)];
    }

    /* 4. Roll out W = 8 Multi-Branch Deterministic Tree with Adversarial draft_prob
     *    for kSharedGumbel, kBlockVerify, and kOtFork! */
    auto build_w8_tree = [](int32_t anchor_tok, int32_t base_pos, SpecVerifyMode mode,
                            uint64_t seed, uint64_t step) -> WireTreeCmd {
        WireTreeCmd tr{};
        tr.slot        = 0;
        tr.base_pos    = base_pos;
        tr.num_nodes   = 8u;
        tr.verify_mode = static_cast<uint8_t>(mode);
        tr.philox_seed = seed;
        tr.philox_step = step;
        /* Node 0: root anchor
         * Nodes 1..4: depth-1 children (0, 2, 4, 8) with deliberately adversarial draft_prob!
         * Nodes 5..7: depth-2 grandchildren including repeated self-transition (0->0, 2->2, 4->0) */
        tr.nodes[0] = {anchor_tok, -1, 0u, 1.00f, 1.00f};
        tr.nodes[1] = {0,           0, 1u, 0.04f, 0.04f}; /* high-p token given tiny draft_prob */
        tr.nodes[2] = {2,           0, 1u, 0.96f, 0.96f}; /* medium-p token given huge draft_prob */
        tr.nodes[3] = {4,           0, 1u, 0.05f, 0.05f};
        tr.nodes[4] = {6,           0, 1u, 0.97f, 0.97f}; /* masked-out token given 0.97 draft_prob! */
        tr.nodes[5] = {0,           1, 2u, 0.95f, 0.91f}; /* self-repeat 0 -> 0 */
        tr.nodes[6] = {2,           2, 2u, 0.06f, 0.05f}; /* self-repeat 2 -> 2 */
        tr.nodes[7] = {0,           3, 2u, 0.90f, 0.04f}; /* 4 -> 0 */
        return tr;
    };

    const SpecVerifyMode modes[3] = {
        SpecVerifyMode::kSharedGumbel,
        SpecVerifyMode::kBlockVerify,
        SpecVerifyMode::kOtFork
    };
    const char* mode_names[3] = {"kSharedGumbel", "kBlockVerify", "kOtFork"};
    /* Completely disjoint 64-bit base seeds & Weyl strides per mode so RNG streams never overlap! */
    static constexpr uint64_t kModeBaseSeeds[3] = {
        0xD1B54A32D192ED03ULL,
        0x8CB92BA72F3D8DD7ULL,
        0x4F1BBCDCABF53E61ULL
    };
    static constexpr uint64_t kModeStrides[3] = {
        0x94D049BB133111EBULL,
        0xBF58476D1CE4E5B9ULL,
        0x9E3779B97F4A7C15ULL
    };

    for (int mi = 0; mi < 3; ++mi) {
        std::array<uint64_t, V * V> tree_joint_counts{};
        uint64_t total_step1_emitted = 0ULL;

        for (uint32_t trial = 0u; trial < num_trials; ++trial) {
            const uint64_t seed =
                kModeBaseSeeds[mi] ^ (static_cast<uint64_t>(trial + 1u) * kModeStrides[mi]);

            const WireTreeCmd tr1 = build_w8_tree(7, 16, modes[mi], seed, 1ULL);
            S16_CHECK(tr1.validate_topology());

            std::array<float, 8u * V> logits1{};
            std::memcpy(logits1.data() + 0u * V, raw_step1.data(), V * sizeof(float));
            for (uint16_t u = 1u; u <= 4u; ++u) {
                const uint32_t c_tok = static_cast<uint32_t>(tr1.nodes[u].token_id);
                std::memcpy(logits1.data() + u * V, raw_step2[c_tok].data(), V * sizeof(float));
            }
            for (uint16_t u = 5u; u < 8u; ++u) {
                std::memcpy(logits1.data() + u * V, raw_step3.data(), V * sizeof(float));
            }

            WireTreeCmd vcmd1{};
            engine::prepare_penalized_filtered_tree_logits(
                tr1, base_counts.data(), V, kTemp, kTopK, kTopP, kPres, kFreq,
                nullptr, logits1.data(), vcmd1);
            const auto out1 = cpu_ref::verify_speculative_tree_ref(vcmd1, logits1.data(), V);

            uint16_t path1[kMaxWireTreeNodes]{};
            const uint32_t tau1 = tr1.extract_root_to_leaf_path(out1.accepted_leaf_idx, path1);
            total_step1_emitted += tau1;

            int32_t y1 = -1;
            int32_t y2 = -1;
            if (tau1 >= 3u) {
                /* Both depth-1 and depth-2 accepted in single pass! */
                y1 = tr1.nodes[path1[1]].token_id;
                y2 = tr1.nodes[path1[2]].token_id;
            } else if (tau1 == 2u) {
                /* Depth-1 accepted + bonus token is y2! */
                y1 = tr1.nodes[path1[1]].token_id;
                y2 = out1.bonus_token_id;
            } else {
                /* All depth-1 children rejected: y1 = bonus_token_id, run step 2 for y2 */
                y1 = out1.bonus_token_id;
                std::array<uint32_t, V> counts1 = base_counts;
                ++counts1[static_cast<size_t>(y1)];

                const WireTreeCmd tr2 = build_w8_tree(y1, 17, modes[mi], seed, 2ULL);
                std::array<float, 8u * V> logits2{};
                std::memcpy(logits2.data() + 0u * V,
                            raw_step2[static_cast<size_t>(y1)].data(), V * sizeof(float));
                for (uint16_t u = 1u; u < 8u; ++u) {
                    std::memcpy(logits2.data() + u * V, raw_step3.data(), V * sizeof(float));
                }
                WireTreeCmd vcmd2{};
                engine::prepare_penalized_filtered_tree_logits(
                    tr2, counts1.data(), V, kTemp, kTopK, kTopP, kPres, kFreq,
                    nullptr, logits2.data(), vcmd2);
                const auto out2 = cpu_ref::verify_speculative_tree_ref(vcmd2, logits2.data(), V);
                uint16_t path2[kMaxWireTreeNodes]{};
                const uint32_t tau2 = tr2.extract_root_to_leaf_path(out2.accepted_leaf_idx, path2);
                y2 = (tau2 >= 2u) ? tr2.nodes[path2[1]].token_id : out2.bonus_token_id;
            }

            S16_CHECK(y1 >= 0 && static_cast<uint32_t>(y1) < V);
            S16_CHECK(y2 >= 0 && static_cast<uint32_t>(y2) < V);
            ++tree_joint_counts[static_cast<size_t>(y1) * V + static_cast<size_t>(y2)];
        }

        double chi2_vs_exact = 0.0;
        double chi2_vs_w1    = 0.0;
        uint32_t active_cells = 0u;
        double max_prob_err  = 0.0;

        for (size_t cell = 0u; cell < V * V; ++cell) {
            const double p_ex = p_joint[cell];
            if (p_ex <= 0.0) {
                /* Strict top_k + top_p support check: zero masked-out tokens may EVER be sampled! */
                S16_CHECK(tree_joint_counts[cell] == 0ULL);
                S16_CHECK(w1_joint_counts[cell] == 0ULL);
                continue;
            }
            const double exp_cnt = static_cast<double>(num_trials) * p_ex;
            const double emp_p   = static_cast<double>(tree_joint_counts[cell]) / static_cast<double>(num_trials);
            max_prob_err = std::max(max_prob_err, std::fabs(emp_p - p_ex));

            if (exp_cnt >= 5.0) {
                const double diff = static_cast<double>(tree_joint_counts[cell]) - exp_cnt;
                chi2_vs_exact += (diff * diff) / exp_cnt;

                const double sum_obs =
                    static_cast<double>(tree_joint_counts[cell] + w1_joint_counts[cell]);
                if (sum_obs > 0.0) {
                    const double d12 =
                        static_cast<double>(tree_joint_counts[cell]) -
                        static_cast<double>(w1_joint_counts[cell]);
                    chi2_vs_w1 += (d12 * d12) / sum_obs;
                }
                ++active_cells;
            }
        }

        S16_CHECK(active_cells >= 12u);
        const double df        = static_cast<double>(active_cells - 1u);
        const double red_exact = chi2_vs_exact / df;
        const double red_w1    = chi2_vs_w1 / df;
        const double p_exact   = chi2_wilson_hilferty_pvalue(chi2_vs_exact, df);
        const double p_w1      = chi2_wilson_hilferty_pvalue(chi2_vs_w1, df);
        const double mean_tau1 =
            static_cast<double>(total_step1_emitted) / static_cast<double>(num_trials);

        std::printf(
            "    [CHI2 W=8 vs W=1] %-13s trials=%u df=%.0f E[tau1]=%.4f "
            "chi2_ex/df=%.3f(p=%.4f) chi2_w1/df=%.3f(p=%.4f) max_err=%.5f\n",
            mode_names[mi], num_trials, df, mean_tau1,
            red_exact, p_exact, red_w1, p_w1, max_prob_err);

        S16_CHECK(mean_tau1 > 1.45);
        S16_CHECK(p_exact > 0.001);
        S16_CHECK(p_w1 > 0.001);
        S16_CHECK(max_prob_err < 0.0045);
    }
}

/* ============================================================================
 * Phase 3 Suite 5: Per-Tree-Node `</think>`-Deferred JSON Schema Progression,
 *   Dead-State Fail-Closed Guard, & Multi-Seed Live 16-Rank W=8 Speculative JSON!
 * ============================================================================ */

void test_per_node_deferred_json_schema_spec_tree_and_fail_closed() {
    using namespace s16;

    const S16ModelConfig cfg = S16ModelConfig::micro_16rank();
    const uint32_t V = cfg.vocab_size;
    engine::EngineVocabTable vocab;
    vocab.init_synthetic_for_model(cfg);

    auto find_tok = [&](std::string_view piece) -> int32_t {
        for (uint32_t t = 0u; t < vocab.base_bpe_vocab(); ++t) {
            if (vocab.is_valid_ordinary_token(static_cast<int32_t>(t)) &&
                vocab.token_bytes(static_cast<int32_t>(t)) == piece) {
                return static_cast<int32_t>(t);
            }
        }
        return -1;
    };

    /* 1. Dead-State Fail-Closed Guard (#52-2): empty allowed mask MUST mask all tokens except EOS! */
    {
        WireTreeCmd single{};
        single.num_nodes   = 1u;
        single.verify_mode = static_cast<uint8_t>(SpecVerifyMode::kSharedGumbel);
        single.nodes[0]    = {10, -1, 0u, 1.0f, 1.0f};

        std::vector<uint8_t> dead_mask(V, 0u);
        std::vector<float> logits(V, 3.0f);
        WireTreeCmd vcmd{};
        engine::prepare_penalized_filtered_tree_logits(
            single, nullptr, V, 1.0f, -1, 1.0f, 0.0f, 0.0f,
            dead_mask.data(), logits.data(), vcmd, &cfg, &vocab, nullptr);

        for (uint32_t v = 0u; v < V; ++v) {
            if (static_cast<int32_t>(v) == cfg.eos_token_id) {
                S16_CHECK(std::isfinite(logits[v]));
            } else {
                S16_CHECK(!std::isfinite(logits[v]) && logits[v] < 0.0f);
            }
        }
        const auto out = cpu_ref::verify_speculative_tree_ref(vcmd, logits.data(), V);
        S16_CHECK(out.bonus_token_id == cfg.eos_token_id);
    }

    /* 2. Mid-Tree `</think> -> <|open|>response<|sep|>` Transition & Depth >= 1 Schema Progression (#52-1) */
    const std::string schema_str = R"({
        "type": "object",
        "properties": {
            "mode": {"type": "string", "enum": ["fast", "safe"]},
            "n": {"type": "integer", "minimum": 2, "maximum": 7}
        },
        "required": ["mode", "n"],
        "additionalProperties": false
    })";
    std::string err;
    auto compiled = engine::EngineJsonSchemaGrammar::compile_utf8(schema_str, &err);
    S16_CHECK(compiled != nullptr && compiled->valid());

    {
        const int32_t tok_think    = find_tok("think");
        const int32_t tok_response = find_tok("response");
        const int32_t tok_lbrace   = find_tok("{");
        const int32_t tok_quote    = find_tok("\"");
        const int32_t tok_bad_x    = find_tok("x");
        S16_CHECK(tok_think >= 0 && tok_response >= 0 && tok_lbrace >= 0 &&
                  tok_quote >= 0 && tok_bad_x >= 0);

        /* Root starts dormant inside <think>; path 0->1->2->3->4->5 exits </think> and opens response! */
        auto root_gstate = engine::EngineDeferredGrammarState::make(compiled, /*thinking_enabled=*/true);
        S16_CHECK(root_gstate.phase == engine::EngineDeferredGrammarState::Phase::kDormantInThink);

        WireTreeCmd tr{};
        tr.slot        = 0;
        tr.base_pos    = 20;
        tr.num_nodes   = 9u;
        tr.verify_mode = static_cast<uint8_t>(SpecVerifyMode::kSharedGumbel);
        tr.philox_seed = 42ULL;
        tr.philox_step = 1ULL;
        tr.nodes[0] = {65,                       -1, 0u, 1.0f, 1.0f};
        tr.nodes[1] = {cfg.xtml_close_token_id,   0, 1u, 0.9f, 0.9f};
        tr.nodes[2] = {tok_think,                 1, 2u, 0.9f, 0.8f};
        tr.nodes[3] = {cfg.xtml_sep_token_id,     2, 3u, 0.9f, 0.7f};
        tr.nodes[4] = {cfg.xtml_open_token_id,    3, 4u, 0.9f, 0.6f};
        tr.nodes[5] = {tok_response,              4, 5u, 0.9f, 0.5f};
        tr.nodes[6] = {cfg.xtml_sep_token_id,     5, 6u, 0.9f, 0.4f}; /* ARMS JSON Schema at depth 6! */
        tr.nodes[7] = {tok_lbrace,                6, 7u, 0.9f, 0.3f}; /* Valid '{' at depth 7 */
        tr.nodes[8] = {tok_bad_x,                 6, 7u, 0.9f, 0.3f}; /* Invalid 'x' sibling -> DEAD! */
        S16_CHECK(tr.validate_topology());

        std::vector<float> logits(9u * V, 1.0f);
        /* Give high raw logits to invalid 'x' at node 6 and unquoted 'x' at node 7 to prove masking blocks them! */
        logits[6u * V + static_cast<size_t>(tok_bad_x)] = 50.0f;
        logits[7u * V + static_cast<size_t>(tok_bad_x)] = 50.0f;

        WireTreeCmd vcmd{};
        engine::prepare_penalized_filtered_tree_logits(
            tr, nullptr, V, 1.0f, -1, 1.0f, 0.0f, 0.0f,
            nullptr, logits.data(), vcmd, &cfg, &vocab, &root_gstate);

        /* At node 6 (armed after <|open|>response<|sep|>): '{' is finite, 'x' is -inf! */
        S16_CHECK(std::isfinite(logits[6u * V + static_cast<size_t>(tok_lbrace)]));
        S16_CHECK(!std::isfinite(logits[6u * V + static_cast<size_t>(tok_bad_x)]));
        /* At node 7 (after '{'): '"' is finite (key start), unquoted 'x' and '}' (missing required) are -inf! */
        S16_CHECK(std::isfinite(logits[7u * V + static_cast<size_t>(tok_quote)]));
        S16_CHECK(!std::isfinite(logits[7u * V + static_cast<size_t>(tok_bad_x)]));
        S16_CHECK(!std::isfinite(logits[7u * V + static_cast<size_t>(find_tok("}"))]));
        /* At node 8 (unreachable dead branch after 'x'): failed closed strictly to EOS! */
        S16_CHECK(std::isfinite(logits[8u * V + static_cast<size_t>(cfg.eos_token_id)]));
        S16_CHECK(!std::isfinite(logits[8u * V + static_cast<size_t>(tok_quote)]));
    }

    /* 3. Live 16-Rank Engine (`W = 8` Tree-DSpark + SAM + PLD, `temperature = 1.0`) Across 12 Seeds (#52-3) */
    s16_init_cfg_t ic{};
    ic.abi_version    = S16_ABI_VERSION;
    ic.struct_size    = sizeof(ic);
    ic.rank           = 0u;
    ic.world_size     = 16u;
    ic.ep_size        = 16u;
    ic.moe_tp_size    = 1u;
    ic.max_slots      = 8u;
    ic.kv_pool_tokens = 1024u;
    ic.max_tree_nodes = 8u;
    ic.init_flags     = S16_INIT_FLAG_SIM_FABRIC | S16_INIT_FLAG_CPU_BACKEND |
                        S16_INIT_FLAG_MICRO_16RANK | S16_INIT_FLAG_DSPARK;

    s16_engine_t* eng = nullptr;
    S16_CHECK(s16_engine_create(&ic, &eng) == S16_OK && eng != nullptr);

    const int32_t prompt[6] = {
        cfg.bos_token_id, 20, 35,
        cfg.xtml_open_token_id, find_tok("response"), cfg.xtml_sep_token_id
    };

#if defined(S16_IS_SANITIZED)
    constexpr uint32_t kNumSchemaSeeds = 4u;
#else
    constexpr uint32_t kNumSchemaSeeds = 12u;
#endif
    std::set<std::string> distinct_jsons;
    for (uint32_t s = 0u; s < kNumSchemaSeeds; ++s) {
        s16_submit_opts_t opts{};
        opts.request_id     = 9100ULL + s;
        opts.seed           = 7001ULL + s * 137ULL;
        opts.max_new_tokens = 64u;
        opts.temperature    = 1.0f;
        opts.top_p          = 0.95f;
        opts.req_flags      = S16_REQ_FLAG_SPEC_TREE | S16_REQ_FLAG_GRAMMAR_ACTIVE |
                              ((s == 0u) ? S16_REQ_FLAG_NO_PREFIX_CACHE : 0u);
        S16_CHECK(s16_engine_submit(eng, prompt, 6u, &opts) == S16_OK);
        S16_CHECK(s16_engine_set_request_grammar(
                      eng, opts.request_id, schema_str.data(),
                      static_cast<uint32_t>(schema_str.size())) == S16_OK);

        std::string json_out;
        bool in_close_tag = false;
        bool finished     = false;
        while (!finished) {
            s16_step_token_t out[16]{};
            uint32_t n = 0u;
            S16_CHECK(s16_engine_step(eng, out, 16u, &n) == S16_OK);
            for (uint32_t i = 0u; i < n; ++i) {
                if (out[i].token_id == cfg.xtml_close_token_id) {
                    in_close_tag = true;
                } else if (!in_close_tag &&
                           vocab.is_valid_ordinary_token(out[i].token_id)) {
                    json_out.append(vocab.token_bytes(out[i].token_id));
                }
                if ((out[i].token_flags &
                     (S16_TOK_FLAG_FINISHED_EOS | S16_TOK_FLAG_FINISHED_LENGTH |
                      S16_TOK_FLAG_FINISHED_STOP)) != 0u) {
                    finished = true;
                }
            }
        }

        std::string val_err;
        if (!compiled->validate_document(json_out, &val_err)) {
            std::fprintf(stderr, "Schema validation failed on seed %u: '%s' (%s)\n",
                         s, json_out.c_str(), val_err.c_str());
        }
        S16_CHECK(compiled->validate_document(json_out, &val_err));
        distinct_jsons.insert(json_out);
    }
    S16_CHECK(distinct_jsons.size() >= 2u);
    s16_engine_destroy(eng);
}

void test_xtml_tool_policy() {
    using namespace s16;
    using State = engine::EngineDeferredGrammarState;
    const auto cfg = S16ModelConfig::micro_16rank();
    engine::EngineVocabTable vocab;
    vocab.init_synthetic_for_model(cfg);
    auto init = [&](std::string mode, bool parallel, bool thinking) {
        std::string envelope = "{\"s16_tool_choice\":\"" + mode +
           "\",\"name\":\"edit\",\"parallel_tool_calls\":" + (parallel ? "true" : "false") +
           R"(,"tools":[{"function":{"name":"ping","parameters":{}}},
              {"function":{"name":"edit","parameters":{"type":"object","required":["code","opts"],
              "properties":{"opts":{"type":"object","required":["x"],"additionalProperties":false,
              "properties":{"x":{"oneOf":[{"type":"integer"},{"type":"boolean"}]}}},
              "code":{"type":"string"},"mode":{"enum":["a","b"]}}}}}]})";
        auto plan = engine::EngineJsonSchemaGrammar::compile_utf8(envelope);
        S16_CHECK(plan);
        return State::make(plan, thinking);
    };
    auto allowed = [&](const State& s, int32_t id) {
        std::vector<uint8_t> mask;
        S16_CHECK(s.compute_allowed_mask(cfg, vocab, mask));
        return mask.at(id) != 0;
    };
    auto token = [&](State& s, int32_t id) {
        S16_CHECK(allowed(s, id));
        S16_CHECK(s.advance_token(cfg, vocab, id));
    };
    auto text = [&](State& s, std::string_view v) {
        for (unsigned char c : v) token(s, c);
    };
    const auto open = cfg.xtml_open_token_id, close = cfg.xtml_close_token_id;
    auto tag = [&](State& s, int32_t begin, std::string_view hdr) {
        token(s, begin);
        text(s, hdr);
        token(s, cfg.xtml_sep_token_id);
    };
    auto none = init("none", true, false);
    text(none, "ok");
    tag(none, close, "response");
    S16_CHECK(!allowed(none, open));
    token(none, cfg.eos_token_id);
    auto automatic = init("auto", true, false);
    tag(automatic, close, "response");
    S16_CHECK(allowed(automatic, open) && allowed(automatic, close));
    auto single = init("required", false, false);
    tag(single, close, "response");
    S16_CHECK(!allowed(single, close) && !allowed(single, cfg.eos_token_id));
    tag(single, open, "tools");
    S16_CHECK(!allowed(single, close));
    tag(single, open, R"(call tool="ping" index="1")");
    tag(single, close, "call");
    S16_CHECK(!allowed(single, open));
    tag(single, close, "tools");
    token(single, cfg.eos_token_id);

    auto named = init("named", true, true);
    text(named, "arbitrary { text");
    S16_CHECK(named.phase == State::Phase::kDormantInThink);
    tag(named, close, "think");
    S16_CHECK(named.phase == State::Phase::kAwaitingResponseOpen);
    tag(named, open, "response");
    text(named, "preamble");
    tag(named, close, "response");
    tag(named, open, "tools");
    token(named, open);
    text(named, "call tool=\"");
    S16_CHECK(!allowed(named, 'p'));
    text(named, R"(edit" index="1")");
    token(named, cfg.xtml_sep_token_id);
    S16_CHECK(!allowed(named, close));
    tag(named, open, R"(argument key="mode" type="string")");
    S16_CHECK(!allowed(named, 'z'));
    auto sibling = named.clone();
    text(sibling, "a");
    text(named, "b");
    tag(named, close, "argument");
    tag(named, open, R"(argument key="code" type="string")");
    text(named, "x=\"中\"\n");
    tag(named, close, "argument");
    S16_CHECK(!allowed(named, close));
    tag(named, open, R"(argument key="opts" type="object")");
    S16_CHECK(!allowed(named, '['));
    text(named, "{\"x\":");
    S16_CHECK(!allowed(named, close) && !allowed(named, '"'));
    text(named, "true}");
    tag(named, close, "argument");
    tag(named, close, "call");
    S16_CHECK(allowed(named, open) && allowed(named, close));
    auto multi = named.clone();
    tag(multi, open, R"(call tool="edit" index="2")");
    S16_CHECK(!allowed(multi, close));
    tag(named, close, "tools");
    tag(named, close, "message");
    token(named, cfg.eos_token_id);
    S16_CHECK(named.phase == State::Phase::kCompletedResponse);

    auto constrained = engine::EngineJsonSchemaGrammar::compile_utf8(
        R"({"s16_tool_choice":"required","tools":[{"function":{"name":"limit",
           "parameters":{"type":"object","required":["a"],"maxProperties":1,
           "properties":{"a":{"anyOf":[{"type":"string"},{"type":"null"}]},"b":{}}}}},
           {"function":{"name":"dict","parameters":{"type":"object","minProperties":2,
           "properties":{"k":{"type":"string"}},"additionalProperties":true}}}]})");
    S16_CHECK(constrained);
    auto limit = State::make(constrained, false);
    tag(limit, close, "response");
    tag(limit, open, "tools");
    tag(limit, open, R"(call tool="limit" index="1")");
    token(limit, open);
    text(limit, "argument key=\"");
    S16_CHECK(!allowed(limit, 'b'));
    text(limit, R"(a" type="string")");
    token(limit, cfg.xtml_sep_token_id);
    text(limit, "nullable \"value\"\n");
    tag(limit, close, "argument");
    S16_CHECK(!allowed(limit, open));
    tag(limit, close, "call");
    tag(limit, open, R"(call tool="dict" index="2")");
    tag(limit, open, R"(json type="object")");
    text(limit, R"({"k":"a\"b")");
    S16_CHECK(!allowed(limit, '}'));
    text(limit, R"(,"more":["x\\y"]})");
    tag(limit, close, "json");
    tag(limit, close, "call");
    tag(limit, close, "tools");
    token(limit, cfg.eos_token_id);
}

} // namespace

int main() {
    std::printf("=== spark16-fast Phase 3 Speculative Tree, Chi^2 & JSON Grammar Suite ===\n");
    S16_RUN_TEST(test_xtml_tool_policy);
    S16_RUN_TEST(test_canonical_buckets_and_tree_cost_v2);
    S16_RUN_TEST(test_baker_skeleton_sam_and_4gram_pld);
    S16_RUN_TEST(test_dspark_ragged_batches);
    S16_RUN_TEST(test_uniform_markov_lane_replay);
    S16_RUN_TEST(test_dspark_proposal_continuation);
    S16_RUN_TEST(test_multiorder_suffix_and_single_stream_reservation);
    S16_RUN_TEST(test_w24_matches_absolute_position_samples);
    S16_RUN_TEST(test_dspark_1rank_vs_16rank_rollout_and_tree_verify);
    S16_RUN_TEST(test_stochastic_penalties_topk_topp_tree_vs_w1_chi2);
    S16_RUN_TEST(test_per_node_deferred_json_schema_spec_tree_and_fail_closed);
    std::printf("=== ALL %d SPECULATIVE TREE SUITES PASSED 100%% ===\n", g_tests_run);
    return 0;
}
