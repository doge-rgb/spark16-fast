#ifndef S16_SPEC_PLANNER_HPP_
#define S16_SPEC_PLANNER_HPP_

#include <algorithm>
#include <array>
#include <cmath>
#include <cstddef>
#include <cstdint>
#include <memory>
#include <string>
#include <string_view>
#include <unordered_map>
#include <vector>

#include "s16_config.h"
#include "s16_ctrl_wire.hpp"
#include "s16_fast.h"
#include "s16_kv_state.hpp"
#include "s16_rdma.hpp"
#include "s16_topo.hpp"
#include "s16_types.hpp"

namespace s16 {

/* ============================================================================
 * 1. Closed-Loop Renewal-Rate Speculative Tree Optimizer (`TreeCostV2`)
 *
 * Maximizes steady-state committed throughput:
 *     R(T_tree) = E[accepted_tokens(T_tree)] / E[verify_ms(|T_tree|)]
 * via Dinkelbach's marginal survival hurdle:
 *     lambda* = R_ewma,  admit node u iff  S(u) >= marginal_cost_ms(|T|+1) * lambda*
 * where S(u) = prod_{a in ancestors(u)} q_calibrated(a) is cumulative survival
 * probability. A shared base covers both the narrow and batched slopes.
 * ============================================================================ */

inline constexpr size_t kNumGraphBuckets = 26u;
inline constexpr std::array<uint32_t, kNumGraphBuckets> kCanonicalGraphBuckets = {
    1u, 2u, 3u, 4u, 5u, 6u, 7u, 8u, 10u, 12u, 14u, 16u,
    20u, 24u, 28u, 32u, 40u, 48u, 56u, 64u, 80u, 96u, 128u, 160u, 192u, 256u
};

constexpr uint32_t select_canonical_graph_bucket(uint32_t needed_rows) noexcept {
    for (uint32_t b : kCanonicalGraphBuckets) {
        if (b >= needed_rows) return b;
    }
    return ((needed_rows + 63u) / 64u) * 64u;
}

class TreeCostV2 {
public:
    TreeCostV2() noexcept { reset_defaults(); }

    void reset_defaults(float base_m1_ms = 50.0f, float slope_per_node_ms = 2.6f) noexcept {
        base_m1_ms_        = std::max(0.01f, base_m1_ms);
        slope_per_node_ms_ = std::max(0.0f, slope_per_node_ms);
        ewma_step_ms_      = predicted_step_ms(8u);
        ewma_accepted_     = 3.5f;
        observations_      = 0ULL;
    }

    void observe_step(uint32_t total_verify_rows, uint32_t accepted_tokens, float verify_ms) noexcept {
        if (!total_verify_rows || !accepted_tokens || !std::isfinite(verify_ms) || verify_ms <= 0.0f) return;
        constexpr float kAlpha = 0.15f;

        // Keep the relative row costs and solve T = b + x * row_cost_ms(b) for b.
        const float x = weighted_rows(total_verify_rows);
        const float base = std::max(verify_ms - x * slope_per_node_ms_,
                                    verify_ms / (1.0f + x * kMaxSlopeFraction));
        // Limit a single capture spike to a 15% change in the shared base,
        // including on the first observation. Filter the same sample for R.
        const float sample = std::clamp(base, 0.5f * base_m1_ms_, 2.0f * base_m1_ms_);
        base_m1_ms_    += kAlpha * (sample - base_m1_ms_);
        ewma_step_ms_  += kAlpha * (sample + x * row_cost_ms(sample) - ewma_step_ms_);
        ewma_accepted_ += kAlpha * (static_cast<float>(accepted_tokens) - ewma_accepted_);
        ++observations_;
    }

    float predicted_step_ms(uint32_t verify_rows) const noexcept {
        return base_m1_ms_ + weighted_rows(verify_rows) * row_cost_ms(base_m1_ms_);
    }

    float marginal_node_cost_ms(uint32_t current_tree_nodes, uint32_t active_slots = 1u) const noexcept {
        const uint32_t slots = std::max(active_slots, 1u);
        const uint32_t rows = std::max(current_tree_nodes, 1u) * slots;
        return (weighted_rows(rows + slots) - weighted_rows(rows)) * row_cost_ms(base_m1_ms_) / slots;
    }

    /* Renewal rate lambda* = E[accepted] / E[step_ms] (tokens per millisecond) */
    float renewal_rate_tok_per_ms() const noexcept {
        return (ewma_step_ms_ > 1e-4f) ? (ewma_accepted_ / ewma_step_ms_) : 0.05f;
    }

    /* Minimum cumulative survival probability S(u) required to admit node u */
    float admission_survival_hurdle(uint32_t current_tree_nodes, uint32_t active_slots = 1u) const noexcept {
        const float h = marginal_node_cost_ms(current_tree_nodes, active_slots) * renewal_rate_tok_per_ms();
        // A single request can follow a much larger aggregate batch.
        return active_slots <= 1u ? std::clamp(h, 0.24f, 0.26f) : std::clamp(h, 0.05f, 0.92f);
    }

    bool should_admit_candidate(
        float cumulative_survival_prob,
        uint32_t current_tree_nodes,
        uint32_t max_tree_cap,
        uint32_t active_slots = 1u) const noexcept
    {
        if (current_tree_nodes >= max_tree_cap || current_tree_nodes >= kMaxWireTreeNodes) {
            return false;
        }
        return cumulative_survival_prob >= admission_survival_hurdle(current_tree_nodes, active_slots);
    }

    uint64_t observations() const noexcept { return observations_; }

private:
    // GB10 prior: the first seven extra rows cost about 6 ms each.
    // More rows share active experts, with a 2.6 ms marginal batch cost.
    static float weighted_rows(uint32_t rows) noexcept {
        const uint32_t extra = std::max(rows, 1u) - 1u;
        const uint32_t narrow = std::min(extra, 7u);
        return static_cast<float>(narrow) * (6.0f / 2.6f) + static_cast<float>(extra - narrow);
    }

    static constexpr float kMaxSlopeFraction = 0.052f;
    float row_cost_ms(float base) const noexcept {
        return std::min(slope_per_node_ms_, kMaxSlopeFraction * base);
    }

    float    base_m1_ms_;
    float    slope_per_node_ms_;
    float    ewma_step_ms_;
    float    ewma_accepted_;
    uint64_t observations_;
};

/* ============================================================================
 * 2. Bounded 4-gram and 3-gram prompt lookup
 *    Index the first continuation position and verify the full key on every hit.
 * ============================================================================ */

// Bulk initialization can skip the exact prefix that repeated streaming
// compactions would discard. A full index compacts on the *next* token.
constexpr size_t compacted_prefix_tokens(size_t n, size_t capacity, size_t keep) noexcept {
    const size_t stride = capacity - keep;
    return n <= capacity ? 0u : ((n - keep - 1u) / stride) * stride;
}

class PromptLookup4Gram {
public:
    static constexpr uint32_t kHashBuckets = 4096u; /* Power of 2 */
    static constexpr uint32_t kHistoryCap  = 16384u;

    PromptLookup4Gram() { reset(); }

    void reset() {
        history_.clear();
        table_pos_.fill(-1);
        for (auto& table : suffixes_) table.fill({});
    }

    void ingest_tokens(const int32_t* toks, size_t n) {
        const size_t start = history_.empty() ? compacted_prefix_tokens(n, kHistoryCap, kHistoryCap / 2u) : 0u;
        for (size_t i = start; i < n; ++i) {
            ingest_one(toks[i]);
        }
    }

    void ingest_one(int32_t tok) {
        if (history_.size() >= kHistoryCap) {
            /* Compact latest half to stay bounded */
            const size_t keep = kHistoryCap / 2u;
            history_.erase(history_.begin(), history_.end() - static_cast<ptrdiff_t>(keep));
            table_pos_.fill(-1);
            for (auto& table : suffixes_) table.fill({});
            for (size_t i = 3u; i < history_.size(); ++i) index_continuation(i);
        }
        history_.push_back(tok);
        if (history_.size() >= 4u) index_continuation(history_.size() - 1u);
    }

    /* Proposes up to `max_draft` continuation tokens matching trailing 3-gram of context */
    uint32_t propose_chain(
        int32_t prev2,
        int32_t prev1,
        int32_t anchor,
        uint32_t max_draft,
        int32_t* out_tokens,
        float* out_confidences) const noexcept
    {
        const int32_t context[] = {prev2, prev1, anchor};
        return lookup_chain(context, 3u, suffixes_[0][hash3(prev2, prev1, anchor)][0],
                            std::min(6u, max_draft), out_tokens, out_confidences, 0.74f, 0.84f);
    }

    uint32_t propose_exact_4gram_only(
        int32_t prev3, int32_t prev2, int32_t prev1, int32_t anchor,
        uint32_t max_draft, int32_t* out_tokens, float* out_conf) const noexcept
    {
        const int32_t context[] = {prev3, prev2, prev1, anchor};
        return lookup_chain(context, 4u, table_pos_[hash4(prev3, prev2, prev1, anchor)],
                            std::min(8u, max_draft), out_tokens, out_conf, 0.86f, 0.88f);
    }

    uint32_t propose_chain_4gram(
        int32_t prev3, int32_t prev2, int32_t prev1, int32_t anchor,
        uint32_t max_draft, int32_t* out_tokens, float* out_conf) const noexcept
    {
        const uint32_t n = propose_exact_4gram_only(prev3, prev2, prev1, anchor, max_draft, out_tokens, out_conf);
        return n ? n : propose_chain(prev2, prev1, anchor, max_draft, out_tokens, out_conf);
    }

    // Read-only lookup at the anchor or after a hypothetical draft.
    // A single identifier substitution is allowed behind an exact trigram.
    uint32_t propose_suffix(const int32_t* context, size_t len, uint32_t max_draft,
                            int32_t* tokens, float* confidence) const noexcept;

private:
    static constexpr uint32_t kOrders[] = {3u, 6u, 12u};
    static uint32_t suffix_bucket(const int32_t* end, uint32_t order) noexcept {
        uint32_t h = hash3(end[-3], end[-2], end[-1]);
        for (uint32_t i = 4u; i <= order; ++i)
            h = (h ^ static_cast<uint32_t>(end[-static_cast<int>(i)])) * 16777619u;
        return h & (kHashBuckets - 1u);
    }

    void index_continuation(size_t i) noexcept {
        const auto* end = history_.data() + i;
        for (size_t j = 0; j < std::size(kOrders) && i >= kOrders[j]; ++j) {
            auto& hits = suffixes_[j][suffix_bucket(end, kOrders[j])];
            hits = {static_cast<uint16_t>(i), hits[0]};
        }
        if (i >= 4u) table_pos_[hash4(end[-4], end[-3], end[-2], end[-1])] = static_cast<int32_t>(i);
    }

    uint32_t lookup_chain(const int32_t* context, size_t len, int32_t hit, uint32_t max_draft,
                          int32_t* out_tokens, float* out_confidences,
                          float conf, float decay) const noexcept
    {
        if (hit < static_cast<int32_t>(len) || static_cast<size_t>(hit) >= history_.size()) return 0u;
        size_t cur = static_cast<size_t>(hit);
        if (!std::equal(context, context + len, history_.data() + cur - len)) return 0u;
        uint32_t emitted = 0u;
        while (emitted < max_draft && cur < history_.size()) {
            out_tokens[emitted]      = history_[cur];
            out_confidences[emitted] = conf;
            conf *= decay;
            ++emitted;
            ++cur;
        }
        return emitted;
    }

    static constexpr uint32_t hash3(int32_t a, int32_t b, int32_t c) noexcept {
        uint64_t x = static_cast<uint32_t>(a) * 0x9E3779B185EBCA87ULL;
        x ^= static_cast<uint32_t>(b) * 0xC2B2AE3D27D4EB4FULL;
        x ^= static_cast<uint32_t>(c) * 0x165667B19E3779F9ULL;
        x ^= (x >> 31u);
        return static_cast<uint32_t>(x) & (kHashBuckets - 1u);
    }

    static constexpr uint32_t hash4(int32_t a, int32_t b, int32_t c, int32_t d) noexcept {
        const uint64_t x = static_cast<uint32_t>(a) * 0x85EBCA77C2B2AE63ULL;
        return hash3(b, c, d) ^ (static_cast<uint32_t>(x ^ (x >> 32u)) & (kHashBuckets - 1u));
    }

    std::vector<int32_t>               history_;
    std::array<int32_t, kHashBuckets>  table_pos_{};
    static_assert(kHistoryCap <= UINT16_MAX);
    std::array<std::array<uint16_t, 2>, kHashBuckets> suffixes_[3]{};
};

/* ============================================================================
 * 3. Online Baker Parameterized Suffix Automaton (`SkeletonSamIndex`)
 *    Matches the longest structural suffix locally.
 * ============================================================================ */

class SkeletonSamIndex {
public:
    SkeletonSamIndex() { reset(); }

    void reset();
    void extend_token(int32_t token_id);
    void extend_span(const int32_t* tokens, size_t count);

    /* Finds the longest matching suffix within 24 tokens and emits up to
     * `max_draft` continuation tokens. A two-token hit must be literal and
     * contain at least one non-trivial BPE token. */
    uint32_t propose_continuation(
        const int32_t* tail_tokens,
        size_t tail_len,
        uint32_t max_draft,
        int32_t* out_tokens,
        float* out_confidences,
        uint32_t* out_matched_suffix_len = nullptr,
        uint32_t min_match_len = 2u,
        bool* out_is_exact = nullptr) const;

    size_t num_states() const noexcept { return states_.size(); }
    size_t sequence_len() const noexcept { return seq_.size(); }

private:
    static constexpr size_t kHistoryCap = 32768u;
    static constexpr size_t kHistoryKeep = 8192u;
    static constexpr size_t kPairBuckets = 4096u;

    static constexpr size_t pair_bucket(int32_t a, int32_t b) noexcept {
        const uint32_t h = static_cast<uint32_t>(a) * 0x9E3779B1u ^ static_cast<uint32_t>(b) * 0x85EBCA77u;
        return (h ^ (h >> 16u)) & (kPairBuckets - 1u);
    }

    struct SamState {
        int32_t len     = 0;
        int32_t link    = -1;
        int32_t end_pos = -1; /* 0-indexed position of most recent occurrence */
        // The root can have thousands of outgoing edges on long prompts.
        // Keep the same compact representation and search it by token.
        using Edge = std::pair<int32_t, int32_t>;
        std::vector<Edge> next;

        static bool before(const Edge& edge, int32_t tok) noexcept { return edge.first < tok; }
        int32_t find_next(int32_t tok) const noexcept {
            const auto it = std::lower_bound(next.begin(), next.end(), tok, before);
            return it != next.end() && it->first == tok ? it->second : -1;
        }
        void set_next(int32_t tok, int32_t dst) {
            const auto it = std::lower_bound(next.begin(), next.end(), tok, before);
            if (it != next.end() && it->first == tok) it->second = dst;
            else next.emplace(it, tok, dst);
        }
    };

    /* Baker (1993) prev-occurrence skeleton key: structural tokens (<128 or >=163584)
     * map literally; identifier tokens map to capped backward distance `i - last_seen[tok]` */
    int32_t skeleton_encode(int32_t tok, int32_t pos) const noexcept;

    int32_t                              last_state_ = 0;
    std::vector<SamState>                states_;
    std::vector<int32_t>                 seq_;
    std::unordered_map<int32_t, int32_t> last_occ_;
    // Index a literal pair only once it has a continuation. Zero means no hit.
    std::array<uint16_t, kPairBuckets>   pair_pos_{};
};

/* ============================================================================
 * 4. 16-Way Sharded Companion DSpark Weights & Multi-Source Tree Builder
 *
 * Implements Inferact/Kimi-K3.1-Pro-DSpark:
 *   - Concatenates 5 AttnResidual prefixes (`[76, 80, 84, 88, 92]` -> `[5*H]`)
 *   - 16-way column-sharded `fc [H, 5*H / W]` + AR16 + `hidden_norm`
 *   - 5 Qwen3-SWA-2048 GQA layers (`block_size = 7`: `[anchor, 6 x MASK(pad_id)]`,
 *     `q_norm`, `k_norm`, RoPE `theta = 10000`, target context KV + draft QKV)
 *   - Native BF16 `lm_head` + `VanillaMarkov(rank=512)` top-k branching
 *   - `[1, H + markov_rank]` `confidence_head` dynamic score calibration
 *   - Merges DSpark Markov branches + SkeletonSAM + PromptLookup4Gram into a
 *     topologically sorted `WireTreeCmd` (`1 <= W <= 32`) gated by `TreeCostV2`!
 * ============================================================================ */

struct DSparkLayerShard {
    std::vector<bf16_t> input_layernorm;         /* [H] replicated */
    std::vector<bf16_t> q_proj;                  /* [(Q_heads/W) * head_dim, H] */
    std::vector<bf16_t> k_proj;                  /* [(KV_heads/W) * head_dim, H] */
    std::vector<bf16_t> v_proj;                  /* [(KV_heads/W) * head_dim, H] */
    std::vector<bf16_t> q_norm;                  /* [head_dim] replicated */
    std::vector<bf16_t> k_norm;                  /* [head_dim] replicated */
    std::vector<bf16_t> o_proj;                  /* [H, (Q_heads/W) * head_dim] */
    std::vector<bf16_t> post_attention_layernorm;/* [H] replicated */
    std::vector<bf16_t> gate_proj;               /* [I_dspark / W, H] */
    std::vector<bf16_t> up_proj;                 /* [I_dspark / W, H] */
    std::vector<bf16_t> down_proj;               /* [H, I_dspark / W] */
};

struct DSparkWeightShard {
    std::vector<bf16_t>           fc_col_shard;      /* [H, (5 * H) / W] */
    std::vector<bf16_t>           hidden_norm;       /* [H] */
    std::vector<DSparkLayerShard> layers;            /* [dspark_num_layers = 5] */
    std::vector<bf16_t>           final_norm;        /* [H] */
    std::vector<bf16_t>           markov_w1_vocab;   /* [V / W, markov_rank] */
    std::vector<bf16_t>           markov_w2_vocab;   /* [V / W, markov_rank] */
    std::vector<bf16_t>           conf_proj_weight;  /* [1, H + markov_rank] */
    bf16_t                        conf_proj_bias{0}; /* [1] */
};

struct DraftCandidateBranch {
    enum class Source : uint8_t { kUnspecified, kDSpark, kSam, kPromptLookup, kStructuralSam };
    std::vector<int32_t> tokens;
    std::vector<float>   probs;
    // DSpark scores are cumulative through each token (scaled on forks).
    // SAM and PromptLookup supply per-step confidence instead.
    std::vector<float>   confidences;
    Source               source = Source::kUnspecified;
    bool                 chained = false;
};

// Two to eight active requests fit the narrow 32-row verify path. Larger
// batches reach at most 64 rows at C=16 and 128 rows at C=32.
inline constexpr uint32_t gb10_tree_cap(uint32_t active_slots) noexcept {
    return active_slots == 1u ? 24u : active_slots <= 4u ? 6u : 4u;
}

// Offline continuation experiments only. Serving issues one draft command.
inline bool plan_dspark_continuation(const WireDsparkDraft& first, const DraftCandidateBranch& primary,
                                     uint32_t tree_cap, WireDsparkDraft& next) noexcept {
    constexpr uint32_t B = S16_DSPARK_BLOCK_SIZE;
    if (tree_cap < 16u || first.proposal_offset || first.depth != B || first.anchor_pos < 0 ||
        static_cast<uint32_t>(first.anchor_pos) > INT32_MAX - 2u * B ||
        primary.source != DraftCandidateBranch::Source::kDSpark || primary.chained ||
        primary.tokens.size() < B || primary.tokens.size() >= B + 6u ||
        primary.probs.size() != primary.tokens.size() || primary.confidences.size() != primary.tokens.size() ||
        !(primary.confidences[B - 1u] >= 0.32f && primary.probs[B - 1u] >= 0.45f)) return false;
    next = {first.slot, first.anchor_pos + static_cast<int32_t>(B), primary.tokens[B - 1u], B, B};
    return true;
}

// Keep block-one forks intact. Confidence is cumulative within a block,
// so block two must first survive the entire primary path to its anchor.
inline bool join_dspark_continuation(DraftCandidateBranch& primary, const DraftCandidateBranch& next) {
    constexpr uint32_t B = S16_DSPARK_BLOCK_SIZE;
    if (primary.chained || primary.tokens.size() < B || primary.probs.size() < B ||
        primary.confidences.size() < B || next.source != DraftCandidateBranch::Source::kDSpark ||
        next.tokens.size() != B || next.probs.size() != B || next.confidences.size() != B) return false;
    const float survival = primary.confidences[B - 1u];
    primary.tokens.resize(B);
    primary.probs.resize(B);
    primary.confidences.resize(B);
    primary.tokens.insert(primary.tokens.end(), next.tokens.begin(), next.tokens.end());
    primary.probs.insert(primary.probs.end(), next.probs.begin(), next.probs.end());
    for (const float conf : next.confidences) primary.confidences.push_back(survival * conf);
    primary.chained = true;
    return true;
}

struct DsparkTransition {
    uint32_t row;
    int32_t previous;
};

struct DsparkCandidates {
    int32_t first, second;
    float p0, p1, confidence;
};

inline constexpr uint32_t kDsparkMaxTransitionsPerSlot = 4u;
inline constexpr uint32_t kDsparkMinLeafDepth = 6u;
inline constexpr uint32_t kDsparkMaxLeafExtension = kMaxWireTreeNodes - 1u - kDsparkMinLeafDepth;

// The GPU has scratch for sum(depth) transitions, even for mixed depths.
// Preserve the compact mixed-depth layout for generic host callbacks. The
// CPU engine submits one descriptor at a time and uses the full plan too.
#if defined(__CUDACC__) || defined(S16_HOST_CUDA_SYNTAX_CHECK)
static constexpr bool kDsparkExpandRagged = true;
#else
static constexpr bool kDsparkExpandRagged = false;
#endif

// Shared with the fixed-shape Markov graph. A missing runner-up uses a
// duplicate primary transition, so scores never affect the launch sizes.
inline constexpr uint32_t dspark_rows_per_slot(uint32_t step, bool primary_only = false) noexcept {
    return primary_only ? 1u : std::min(step + 1u, kDsparkMaxTransitionsPerSlot);
}

// The captured GPU rollout and host tree materializer must make exactly
// the same lane choices from a score packet, including replacement ties.
struct DsparkRolloutState {
    static constexpr uint32_t kLanes = kDsparkMaxTransitionsPerSlot - 1u;
    struct Lane {
        uint32_t branch = 0u; // An unused lane follows the primary transition.
        float survival = 0.0f;
        float initial_p1 = 0.0f;
        float conf_scale = 1.0f;
    };
    Lane lanes[kLanes]{};
    uint32_t branch_count = 1u;
    float primary_survival = 1.0f;

    // Advance existing side paths before replacing the weakest lane.
    // Return the new lane index or kLanes if no fork was admitted.
    S16_HOST_DEVICE uint32_t advance(const DsparkCandidates* scores, uint32_t side_rows,
                                     uint32_t step, uint32_t fork_steps, uint32_t vocab) noexcept {
        const auto& cur = scores[0];
        for (uint32_t f = 0; f < side_rows; ++f)
            if (lanes[f].branch) lanes[f].survival *= scores[f + 1u].p0;
        const float survival = primary_survival * cur.p1;
        primary_survival *= cur.p0;
        if (step >= fork_steps || static_cast<uint32_t>(cur.second) >= vocab ||
            cur.second == cur.first || !(cur.p1 > 0.0f && cur.p1 <= 1.0f)) return kLanes;
        uint32_t f = step;
        if (step >= kLanes) {
            f = 0u;
            for (uint32_t j = 1u; j < kLanes; ++j)
                if (lanes[j].survival < lanes[f].survival) f = j;
        }
        auto& lane = lanes[f];
        if (!lane.branch || lane.initial_p1 < 0.08f || lane.survival < 0.45f * survival) {
            lane = {branch_count++, survival, cur.p1, step ? 1.0f : 0.65f};
            return f;
        }
        return kLanes;
    }
};

template <typename Evaluate>
static bool dspark_batch_rollout(const WireDsparkDraft* drafts, uint32_t count,
                                 std::vector<DraftCandidateBranch>* branches, Evaluate&& evaluate,
                                 bool expand_ragged, uint32_t vocab_size)
{
    if (!drafts || !branches || !count || count > S16_MAX_SLOTS) return false;
    const auto valid = [vocab_size](int32_t tok) {
        return tok >= 0 && static_cast<uint32_t>(tok) < vocab_size;
    };
    uint32_t max_depth = 0u;
    uint32_t min_depth = S16_DSPARK_BLOCK_SIZE;
    for (uint32_t i = 0; i < count; ++i) {
        if (!drafts[i].depth || drafts[i].depth > S16_DSPARK_BLOCK_SIZE ||
            !valid(drafts[i].anchor_token)) return false;
        max_depth = std::max(max_depth, drafts[i].depth);
        min_depth = std::min(min_depth, drafts[i].depth);
    }

    // Only the first block contributes forks. A continuation supplies just
    // its primary path to join_dspark_continuation on the driver.
    const bool primary_only = count == 1u && drafts[0].proposal_offset != 0u;
    std::vector<DsparkRolloutState> slots(count);
    const bool full = expand_ragged || min_depth == max_depth;
    const uint32_t fork_steps = primary_only ? 0u : (full ? S16_DSPARK_BLOCK_SIZE - 1u : 2u);
    // Reserve candidate storage once for all rounds.
    for (uint32_t i = 0; i < count; ++i) {
        const uint32_t depth = drafts[i].depth;
        branches[i].resize(1u + std::min(depth, fork_steps));
        for (size_t j = 0u; j < branches[i].size(); ++j) {
            auto& b = branches[i][j];
            b.source = DraftCandidateBranch::Source::kDSpark;
            b.chained = false;
            b.tokens.clear();
            b.probs.clear();
            b.confidences.clear();
            const uint32_t capacity = depth + (j == 0u && depth >= kDsparkMinLeafDepth ? kDsparkMaxLeafExtension : 0u);
            b.tokens.reserve(capacity);
            b.probs.reserve(capacity);
            b.confidences.reserve(capacity);
        }
    }
    std::vector<DsparkTransition> active;
    active.reserve(kDsparkMaxTransitionsPerSlot * count);
    std::vector<DsparkCandidates> scores(kDsparkMaxTransitionsPerSlot * count);
    auto append = [](DraftCandidateBranch& b, int32_t token, float prob, float conf) {
        b.tokens.push_back(token);
        b.probs.push_back(prob);
        b.confidences.push_back(conf);
    };
    for (uint32_t step = 0; step < max_depth; ++step) {
        // Legacy mixed-depth host callbacks only advance the first fork twice.
        const uint32_t side_rows = full ? dspark_rows_per_slot(step, primary_only) - 1u
                                        : (step == 1u || step == 2u ? 1u : 0u);
        active.clear();
        uint32_t offset = 0u;
        for (uint32_t i = 0; i < count; ++i) {
            // Each live slot uses at most step + 1 <= depth rows, so even
            // a ragged batch fits the GPU transition buffer of sum(depth).
            if (step < drafts[i].depth) {
                const auto& b = branches[i];
                active.push_back({offset + step, step ? b[0].tokens.back() : drafts[i].anchor_token});
                for (uint32_t f = 0; f < side_rows; ++f) {
                    active.push_back({offset + step, b[slots[i].lanes[f].branch].tokens.back()});
                }
            }
            offset += drafts[i].depth;
        }
        if (!evaluate(active.data(), static_cast<uint32_t>(active.size()), scores.data())) return false;
        uint32_t t = 0u;
        for (uint32_t i = 0; i < count; ++i) {
            if (step >= drafts[i].depth) continue;
            auto& b = branches[i];
            auto& slot = slots[i];
            const auto& cur = scores[t++];
            if (!valid(cur.first)) return false;
            for (uint32_t f = 0; f < side_rows; ++f) {
                auto& lane = slot.lanes[f];
                const auto& alt = scores[t++];
                if (!lane.branch) continue;
                if (!valid(alt.first)) return false;
                append(b[lane.branch], alt.first, alt.p0, alt.confidence * lane.conf_scale);
            }

            const auto* group = scores.data() + t - side_rows - 1u;
            const auto fresh = slot.advance(group, side_rows, step, fork_steps, vocab_size);
            if (fresh < DsparkRolloutState::kLanes) {
                auto& fork = b[slot.lanes[fresh].branch];
                fork = b[0];
                append(fork, cur.second, cur.p1, cur.confidence * (step ? 0.70f : 0.65f));
            }
            append(b[0], cur.first, cur.p0, cur.confidence);
        }
    }
    for (uint32_t i = 0; i < count; ++i) branches[i].resize(slots[i].branch_count);
    return true;
}

template <typename Evaluate>
static bool dspark_batch_rollout(const WireDsparkDraft* drafts, uint32_t count,
                                 std::vector<DraftCandidateBranch>* branches, Evaluate&& evaluate,
                                 bool expand_ragged = kDsparkExpandRagged)
{
    return dspark_batch_rollout(drafts, count, branches, evaluate, expand_ragged, S16_K31_VOCAB_SIZE);
}

class S16Fabric;

class DSparkTreePlanner {
public:
    static void init_synthetic_shard(
        const S16ModelConfig& cfg,
        uint32_t rank,
        uint32_t world_size,
        uint64_t seed,
        DSparkWeightShard& out_shard);

    /* Runs 16-way sharded 5-layer Qwen3-SWA-2048 block forward + BF16 VanillaMarkov
     * top-2 branching + confidence_head evaluation across `fabric` (or 1-rank local if fabric==nullptr) */
    static void run_dspark_sharded_rollout(
        const S16ModelConfig& cfg,
        const DSparkWeightShard& shard,
        const bf16_t* embed_vocab_shard,   /* [V / W, H] shared with target model */
        const bf16_t* lm_head_vocab_shard, /* [V / W, H] shared with target model! */
        uint32_t rank,
        uint32_t world_size,
        S16Fabric* fabric,
        uint64_t& inout_rdma_seq,
        int32_t anchor_token_id,
        int32_t anchor_pos,
        const bf16_t* tap_prefixes_5xH,    /* [5 * H] concatenated AttnResidual prefixes */
        uint32_t max_depth,
        std::vector<DraftCandidateBranch>& out_branches);

    /* The primary DSpark branch, when present, comes first. Reserve its prefix
     * and eligible exact copies. TreeCostV2 prices unreserved neural paths.
     * Single-slot lexical copies retain separate admission thresholds. */
    static WireTreeCmd assemble_speculative_tree(
        int32_t slot,
        int32_t anchor_pos,
        int32_t anchor_token_id,
        uint32_t max_tree_nodes,
        uint32_t active_slots,
        SpecVerifyMode verify_mode,
        float temperature,
        float top_p,
        uint64_t philox_seed,
        uint64_t philox_step,
        bool grammar_armed,
        const TreeCostV2& cost_model,
        const std::vector<DraftCandidateBranch>& candidates);
};

/* ============================================================================
 * 5. Internal Distributed Lockstep Engine Interfaces (src/engine/ TUs)
 * ============================================================================ */

namespace engine {

struct ExpertMxfp4Weights {
    /* w1, w3: [I_shard, H_lat / 2] packed, [I_shard, H_lat / 32] UE8M0
     * w2    : [H_lat, K_w2_shard / 2] packed, [H_lat, K_w2_shard / 32] UE8M0 */
    std::vector<mxfp4_e2m1x2_t> w1_packed;
    std::vector<ue8m0_t>        w1_scale;
    std::vector<mxfp4_e2m1x2_t> w3_packed;
    std::vector<ue8m0_t>        w3_scale;
    std::vector<mxfp4_e2m1x2_t> w2_packed;
    std::vector<ue8m0_t>        w2_scale;
};

struct LayerWeightShard {
    /* Replicated 1D Norms & AttnResidual scorers [H] */
    std::vector<bf16_t> input_layernorm;
    std::vector<bf16_t> post_attention_layernorm;
    std::vector<bf16_t> self_attn_res_norm;
    std::vector<bf16_t> self_attn_res_proj;
    std::vector<bf16_t> mlp_res_norm;
    std::vector<bf16_t> mlp_res_proj;

    /* Shared attention gate & output proj: g_proj [P_loc, H], o_proj [H, P_loc] */
    std::vector<bf16_t> attn_g_proj;
    std::vector<bf16_t> attn_o_proj;

    /* KDA Linear Delta Attention (populated on KDA layers) */
    std::vector<bf16_t> kda_q_proj;    /* [P_loc, H] */
    std::vector<bf16_t> kda_k_proj;    /* [P_loc, H] */
    std::vector<bf16_t> kda_v_proj;    /* [P_loc, H] */
    std::vector<float>  kda_q_conv1d;  /* [P_loc, 4] FP32 */
    std::vector<float>  kda_k_conv1d;  /* [P_loc, 4] FP32 */
    std::vector<float>  kda_v_conv1d;  /* [P_loc, 4] FP32 */
    std::vector<bf16_t> kda_f_a_proj;  /* [R_f / W, H] */
    std::vector<bf16_t> kda_f_b_proj;  /* [P_loc, R_f] */
    std::vector<bf16_t> kda_b_proj;    /* [H_kda_loc, H] */
    std::vector<float>  kda_a_log;     /* [H_kda_loc] FP32 */
    std::vector<float>  kda_dt_bias;   /* [P_loc] FP32 */
    std::vector<bf16_t> kda_o_norm;    /* [D_kda] BF16 */
    std::vector<float>  kda_o_norm_f32;/* [D_kda] exact FP32 (used when .s16p stores F32) */

    /* Sparse-MLA + Strict-NoPE DSA Indexer (populated on MLA layers) */
    std::vector<bf16_t> mla_q_a_proj;          /* [R_q / W, H] */
    std::vector<bf16_t> mla_q_a_layernorm;     /* [R_q] */
    std::vector<bf16_t> mla_q_b_proj;          /* [H_mla_loc * D_qk, R_q] */
    std::vector<bf16_t> mla_kv_a_proj;         /* [R_kv + D_pe, H] */
    std::vector<bf16_t> mla_kv_a_layernorm;    /* [R_kv] */
    std::vector<bf16_t> mla_kv_b_proj;         /* [H_mla_loc * (D_nope + D_v), R_kv] */
    std::vector<bf16_t> dsa_wq_b;              /* [H_idx_loc * D_idx, R_q] */
    std::vector<bf16_t> dsa_wk;                /* [D_idx, H] */
    std::vector<bf16_t> dsa_weights_proj;      /* [H_idx_loc, H] */
    std::vector<float>  dsa_k_norm_weight;     /* [D_idx] FP32 */
    std::vector<float>  dsa_k_norm_bias;       /* [D_idx] FP32 */

    /* Layer 0 Dense SiTU MLP (populated when layer < first_k_dense_replace) */
    std::vector<bf16_t> dense_gate_proj;       /* [I_dense / W, H] */
    std::vector<bf16_t> dense_up_proj;         /* [I_dense / W, H] */
    std::vector<bf16_t> dense_down_proj;       /* [H, I_dense / W] */

    /* Layers 1..92 Latent MoE */
    std::vector<bf16_t> moe_gate_weight;       /* [E, H] replicated for deterministic routing */
    std::vector<float>  moe_e_score_corr_bias; /* [E] FP32 */
    std::vector<bf16_t> moe_routed_down_proj;  /* [H_lat / W, H] TP_ROW shard */
    std::vector<bf16_t> moe_routed_norm;       /* [H_lat] RMSNorm(3584) AFTER combine! */
    std::vector<bf16_t> moe_routed_up_proj;    /* [H, H_lat / W] TP_COL shard */
    std::vector<bf16_t> moe_shared_gate_proj;  /* [I_sh / W, H] */
    std::vector<bf16_t> moe_shared_up_proj;    /* [I_sh / W, H] */
    std::vector<bf16_t> moe_shared_down_proj;  /* [H, I_sh / W] */
    uint32_t            local_expert_begin = 0u;
    uint32_t            local_expert_count = 0u;
    std::vector<ExpertMxfp4Weights> local_experts;
};

/* 2-Stage 4-Bit Cauchy-Schwarz Certified LM Head Data */
struct CertifiedLmHeadCache {
    uint32_t                    vocab_local = 0u;
    uint32_t                    hidden_size = 0u;
    uint32_t                    k_blocks    = 0u;
    std::vector<mxfp4_e2m1x2_t> q4_packed;   /* [V_loc, H / 2] */
    std::vector<ue8m0_t>        q4_scales;   /* [V_loc, H / 32] */
    std::vector<float>          residual_l2; /* [V_loc]: exact ||w - dequant(q4)||_2 */
};

struct VisionWeightStore {
    std::vector<bf16_t> patch_embed_proj; /* [vt_H, 3 * patch * patch] */
    std::vector<bf16_t> patch_embed_pos;  /* [pos_H * pos_W, vt_H] */
    std::vector<bf16_t> final_layernorm;  /* [vt_H] */
    struct Block {
        std::vector<bf16_t> norm0;
        std::vector<bf16_t> norm1;
        std::vector<bf16_t> wqkv; /* [3 * qkv_H, vt_H] */
        std::vector<bf16_t> wo;   /* [vt_H, qkv_H] */
        std::vector<bf16_t> fc0;  /* [vt_I, vt_H] */
        std::vector<bf16_t> fc1;  /* [vt_H, vt_I] */
    };
    std::vector<Block>  blocks;
    std::vector<bf16_t> mm_proj_0;    /* [mm_H, vt_H * merge^2] */
    std::vector<bf16_t> mm_proj_2;    /* [H, mm_H] */
    std::vector<bf16_t> mm_post_norm; /* [H] */
};

struct ShardedModelWeights {
    uint32_t                      rank        = 0u;
    uint32_t                      world_size  = 1u;
    uint32_t                      ep_size     = 1u;
    uint32_t                      moe_tp_size = 1u;
    uint64_t                      pack_digest = 0ULL;

    std::vector<bf16_t>           embed_vocab_shard; /* [V / W, H] */
    std::vector<LayerWeightShard> layers;
    std::vector<bf16_t>           output_attn_res_norm; /* [H] */
    std::vector<bf16_t>           output_attn_res_proj; /* [H] */
    std::vector<bf16_t>           final_norm;           /* [H] */
    std::vector<bf16_t>           lm_head_vocab_shard;  /* [V / W, H] */
    CertifiedLmHeadCache          certified_lm_head;
    DSparkWeightShard             dspark;
    VisionWeightStore             vision;

    void init_from_seed(
        const S16ModelConfig& cfg,
        uint32_t my_rank,
        uint32_t world_sz,
        uint32_t ep_sz,
        uint32_t moe_tp_sz,
        uint64_t seed);

    bool load_from_s16p_file(
        const char* path,
        const S16ModelConfig& cfg,
        uint32_t my_rank,
        uint32_t world_sz,
        uint32_t ep_sz,
        uint32_t moe_tp_sz,
        std::string* out_err = nullptr,
        const char* optional_dspark_path = nullptr);

    void build_certified_lm_head(const S16ModelConfig& cfg);
};

/* Backing RAM/VMM store for OwnerCache MLA+DSA pages & KDA Delta-Log + Radix Snapshots */
struct DistributedKvKdaStore {
    OwnerCacheVmmPool      kv_vmm;
    KdaDeltaLogSlotManager kda_delta_mgr;
    KdaSnapshotPool        kda_snap_pool;
    HybridRadixPrefixCache radix_cache;

    /* Physical page arrays: owned MLA [num_pages, owned_mla_layers, 64] + DSA [num_pages, num_mla, 64] */
    uint32_t                         owned_mla_count = 0u;
    std::array<int32_t, 64>          mla_ord_to_owned_slot{};
    std::vector<MlaFp8TokenEntry>    mla_pages;
    std::vector<DsaIndexKTokenEntry> dsa_pages;

    /* Per-slot page table [max_slots][block_idx] -> physical_page_id & logical seq len */
    std::vector<std::vector<uint32_t>> slot_page_tables;
    std::vector<uint32_t>              slot_seq_lens;

    /* Per-slot committed KDA FP32 ssm_state & 3-tok BF16 conv_state */
    std::vector<std::vector<float>>  slot_kda_ssm;   /* [slot][L_kda * H_loc * D * D] */
    std::vector<std::vector<bf16_t>> slot_kda_conv;  /* [slot][L_kda * 3 * 3 * H_loc * D] */

    /* Exact FP32 verify-stage Delta Log per active verify tree slot for 0-ULP replay! */
    struct InFlightTreeDelta {
        uint16_t            num_nodes = 0u;
        std::vector<float>  k_hat;    /* [L_kda, H_loc, W, D] */
        std::vector<float>  v_conv;   /* [L_kda, H_loc, W, D] */
        std::vector<float>  g_log;    /* [L_kda, H_loc, W, D] */
        std::vector<float>  beta;     /* [L_kda, H_loc, W] */
        std::vector<bf16_t> raw_qkv;  /* [L_kda, H_loc, W, 3, D] */
        /* Verify-stage in-flight leaf states [W][L_kda * H_loc * D * D] for 0-ULP audit probe */
        std::vector<std::vector<float>> verify_inflight_ssm;
    };
    std::vector<InFlightTreeDelta> slot_inflight_deltas;

    /* Backing storage for KdaSnapshotPool IDs (supports lossless FP32 or BF16-compressed) */
    struct SavedKdaSnapshot {
        bool                compressed_bf16 = false;
        std::vector<float>  ssm_f32;
        std::vector<bf16_t> ssm_bf16;
        std::vector<bf16_t> conv_bf16;
    };
    std::vector<SavedKdaSnapshot> saved_kda_snapshots;

    /* Per-slot optional multimodal visual embeddings [slot][visual_tok_idx * H] */
    std::vector<std::vector<bf16_t>> slot_visual_embeds;
    std::vector<uint32_t>            slot_visual_cursor;

    void init(
        const S16ModelConfig& cfg,
        const S16ClusterTopology& topo,
        uint32_t my_rank,
        uint32_t world_size,
        uint32_t max_slots,
        uint32_t kv_pool_tokens,
        bool compress_radix_kda_bf16 = false);

    void reset_slot(uint32_t slot);
    bool ensure_slot_pages_for_pos(uint32_t slot, uint32_t max_pos);
    void commit_tree_truncation(const S16ModelConfig& cfg, uint32_t tp_size, const CoalescedTruncateItem& item, const WireTreeCmd* tree_cmd);
    uint32_t capture_kda_snapshot(uint32_t slot, bool compress_bf16 = false);
    bool restore_kda_snapshot(uint32_t slot, uint32_t snap_id);
};

/* Per-step forward activations & parity probe recording */
struct StepForwardResult {
    // Shared prefill plan for the host reference and the device runner.
    std::vector<PrefillSpan> prefill_spans;
    bool                prefill_sample = false;
    std::vector<float>  full_logits_f32;       /* [M, vocab_size] */
    std::vector<int32_t> certified_argmax_ids; /* [M] via 2-stage Cauchy-Schwarz certified filter */
    uint64_t            certified_pruned_rows  = 0ULL;
    uint64_t            certified_total_rows   = 0ULL;
    std::vector<bf16_t> dspark_row_taps;       /* [M, num_taps * H] per-row taps for accepted tree leaf selection */
    std::vector<bf16_t> dspark_last_row_taps;  /* [num_taps * H] taps for final row M - 1 */
    /* Optional probe buffers for s16_engine_parity_probe */
    std::vector<std::vector<float>> probe_attn_out;
    std::vector<std::vector<float>> probe_ffn_out;
    std::vector<std::vector<float>> probe_attnres_mix;
    std::vector<uint32_t>           probe_attnres_nvb;
};

bool execute_distributed_forward(
    const S16ModelConfig& cfg,
    const S16ClusterTopology& topo,
    const ShardedModelWeights& weights,
    DistributedKvKdaStore& state,
    S16Fabric* fabric,
    uint64_t& inout_rdma_seq,
    const WireRowMeta* rows,
    uint32_t num_rows,
    bool sp16_ep16_prefill_mode,
    bool need_full_logits,
    bool record_layer_probes,
    StepForwardResult& out_result,
    bool is_prefill_step = false);

void encode_multimodal_images_into_slot(
    const S16ModelConfig& cfg,
    const ShardedModelWeights& weights,
    DistributedKvKdaStore& state,
    uint32_t slot,
    const void* image_refs_raw, /* const s16_image_ref_t* */
    uint32_t num_images);

enum class SlotLifecycle : uint8_t {
    kFree       = 0u,
    kPrefilling = 1u,
    kDecoding   = 2u
};

/* Deterministic token-ID <-> byte piece lookup table for engine-side JSON Schema & XTML tracking
 * (matches `s16::front::TiktokenTokenizer::build_synthetic` 1:1 and supports `<pack_dir>/tiktoken.model`). */
class EngineVocabTable {
public:
    void init_synthetic_for_model(const S16ModelConfig& cfg, uint32_t active_merges = 2048u);
    void init_for_model(const S16ModelConfig& cfg, const char* optional_pack_path = nullptr);

    uint32_t vocab_size() const noexcept { return vocab_size_; }
    uint32_t base_bpe_vocab() const noexcept { return base_bpe_vocab_; }

    bool is_valid_ordinary_token(int32_t token_id) const noexcept {
        return token_id >= 0 &&
               static_cast<uint32_t>(token_id) < base_bpe_vocab_ &&
               static_cast<uint32_t>(token_id) < token_defined_.size() &&
               token_defined_[static_cast<size_t>(token_id)] != 0u;
    }

    std::string_view token_bytes(int32_t token_id) const noexcept {
        if (token_id < 0 || static_cast<uint32_t>(token_id) >= id_to_bytes_.size()) {
            return {};
        }
        return id_to_bytes_[static_cast<size_t>(token_id)];
    }

private:
    void register_specials(const S16ModelConfig& cfg);

    uint32_t                 vocab_size_     = 0u;
    uint32_t                 base_bpe_vocab_ = 0u;
    std::vector<std::string> id_to_bytes_{};
    std::vector<uint8_t>     token_defined_{};
};

/* Compiled RFC-8259 JSON Schema pushdown automaton for per-tree-node constrained verification */
class EngineJsonSchemaGrammar {
public:
    struct PdaState;
    struct Impl;

    explicit EngineJsonSchemaGrammar(std::shared_ptr<Impl> impl) noexcept;

    static std::shared_ptr<const EngineJsonSchemaGrammar> compile_utf8(
        std::string_view schema_utf8,
        std::string* out_err = nullptr);

    bool valid() const noexcept;
    std::shared_ptr<PdaState> initial_state() const;
    std::shared_ptr<PdaState> clone_state(const PdaState& s) const;

    bool can_accept_byte(const PdaState& s, uint8_t b, bool cap_gen_ws = false) const;
    bool can_accept_bytes(const PdaState& s, std::string_view bytes, bool cap_gen_ws = false) const;
    bool advance_bytes(PdaState& inout_state, std::string_view bytes, bool cap_gen_ws = false) const;
    bool is_complete(const PdaState& s) const;
    bool validate_document(std::string_view json_doc, std::string* out_err = nullptr) const;

private:
    std::shared_ptr<Impl> impl_;
    int32_t root_ = -1;  // field grammars share the function schema tree
};

/* `</think>`-Deferred XTML + JSON Schema grammar state propagated along `root -> node` paths! */
struct EngineDeferredGrammarState {
    enum class Phase : uint8_t {
        kDormantInThink       = 0u, /* Inside <|open|>think ... <|close|>think<|sep|> */
        kAwaitingResponseOpen = 1u, /* Between <|close|>think<|sep|> and <|open|>response<|sep|> */
        kActiveInResponse     = 2u, /* Strictly inside <|open|>response<|sep|> ... */
        kCompletedResponse    = 3u, /* JSON Schema complete & <|close|>response<|sep|> seen */
        kDead                 = 4u  /* Unreachable / violated branch -> fails closed to EOS */
    };
    enum class TagHdrState : uint8_t {
        kNone    = 0u,
        kInOpen  = 1u,
        kInClose = 2u
    };

    Phase                                              phase     = Phase::kActiveInResponse;
    TagHdrState                                        hdr_state = TagHdrState::kNone;
    std::string                                        hdr_buf{};
    std::shared_ptr<const EngineJsonSchemaGrammar>     grammar{};
    std::shared_ptr<EngineJsonSchemaGrammar::PdaState> pda_state{};

    static EngineDeferredGrammarState make(
        std::shared_ptr<const EngineJsonSchemaGrammar> compiled,
        bool thinking_enabled);

    EngineDeferredGrammarState clone() const;

    bool advance_token(
        const S16ModelConfig& cfg,
        const EngineVocabTable& vocab,
        int32_t token_id);

    uint32_t compute_allowed_mask(
        const S16ModelConfig& cfg,
        const EngineVocabTable& vocab,
        std::vector<uint8_t>& out_allowed) const;
};

struct RequestSlotState {
    SlotLifecycle              lifecycle            = SlotLifecycle::kFree;
    uint64_t                   request_id           = 0ULL;
    uint32_t                   slot_idx             = 0u;
    uint32_t                   prompt_len           = 0u;
    uint32_t                   cached_prefix_tokens = 0u;
    uint32_t                   prefill_cursor       = 0u;
    uint32_t                   generated_tokens     = 0u;
    uint64_t                   step_counter         = 0ULL;
    bool                       in_think_channel     = false;
    bool                       saw_xtml_open        = false;
    bool                       saw_xtml_close       = false;
    std::string                xtml_close_hdr_buf{};
    bool                       has_grammar          = false;
    bool                       grammar_armed        = false;
    std::string                grammar_schema;
    std::vector<uint8_t>       grammar_allowed_vocab; /* Optional static mask fallback */
    EngineDeferredGrammarState grammar_state{};       /* Exact per-node JSON Schema + XTML state */
    std::vector<int32_t>       tokens;                /* prompt + committed generated tokens */
    std::vector<uint32_t>      generated_tok_counts;  /* [vocab_size] committed output histogram */
    std::vector<bf16_t>        last_dspark_taps;      /* [5 * H] */
    SkeletonSamIndex           sam_index;
    PromptLookup4Gram          prompt_lookup;
    uint64_t                   submit_opts_req_id   = 0ULL;
    uint64_t                   cache_salt_hash      = 0ULL;
    uint64_t                   rng_seed             = 1ULL;
    uint32_t                   max_new_tokens       = 64u;
    float                      temperature          = 0.0f;
    float                      top_p                = 1.0f;
    int32_t                    top_k                = -1;
    float                      presence_penalty     = 0.0f;
    float                      frequency_penalty    = 0.0f;
    uint32_t                   req_flags            = 0u;
    uint8_t                    verify_mode          = 0u;
    uint32_t                   max_spec_tree_nodes  = 0u;
    uint8_t                    num_stop_tokens      = 0u;
    int32_t                    stop_token_ids[4]{};
};

struct PendingTruncateBundle {
    CoalescedTruncateItem item{};
    bool                  has_tree = false;
    WireTreeCmd           tree{};
};

} // namespace engine
} // namespace s16

#include <atomic>
#include <mutex>
#include <thread>

struct s16_engine_s {
    mutable std::mutex                     api_mu;
    s16_init_cfg_t                         init_cfg{};
    S16ModelConfig                         model_cfg{};
    s16::S16ClusterTopology                topo{};
    s16::StartupAgreement                  startup_agree{};
    uint64_t                               startup_digest = 0ULL;
    bool                                   is_worker      = false;
    std::atomic<bool>                      shutdown_done{false};

    s16::DirectSlabLayout                  slab_layout{};
    void*                                  coherent_slab  = nullptr;
    std::unique_ptr<s16::S16Fabric>        fabric;
    std::shared_ptr<s16::SimulatedK2K8Hub> owned_sim_hub;
    std::vector<s16_engine_s*>             owned_workers;
    std::vector<std::thread>               owned_worker_threads;

    uint64_t                               rdma_seq = 1ULL;
    uint64_t                               ctrl_seq = 1ULL;

    s16::engine::ShardedModelWeights       weights;
    s16::engine::DistributedKvKdaStore     kv_kda;
    s16::engine::EngineVocabTable          vocab_table;
    s16::TreeCostV2                        tree_cost;
    s16::ThermalPaceState                  thermal_state{};
    s16_status_t                           thermal_status = S16_OK;
    uint32_t                               decode_steps_since_thermal = 0u;
    uint64_t                               pace_deadline_us = 0ULL;

    std::vector<s16::engine::RequestSlotState>      slots;
    std::vector<s16::engine::PendingTruncateBundle> pending_truncates;

    s16::engine::StepForwardResult         last_fwd;
    int32_t                                last_active_slot = 0;
    bool                                   record_probes    = false;

    s16_metrics_t                          metrics{};
    uint64_t                               verified_slot_steps_total = 0;
    uint64_t                               decode_tokens_total = 0;
};

namespace s16::engine {

s16_status_t cluster_init_and_handshake(s16_engine_s* eng, std::string* out_err = nullptr);
s16_status_t cluster_wait_thermal_ready(s16_engine_s* eng);
void         cluster_shutdown(s16_engine_s* eng) noexcept;

bool cluster_bcast_reset_slot(s16_engine_s* eng, uint32_t slot);
bool cluster_bcast_park_radix(s16_engine_s* eng, uint32_t slot, uint64_t salt, const int32_t* toks, uint32_t num_tokens);
bool cluster_bcast_resume_radix(s16_engine_s* eng, uint32_t slot, uint64_t salt, const int32_t* toks, uint32_t prompt_len, uint32_t& out_matched_tokens);
bool cluster_bcast_vision_encode(s16_engine_s* eng, uint32_t slot, const s16_image_ref_t* imgs, uint32_t num_imgs);
bool cluster_bcast_prefill_batch(s16_engine_s* eng, const std::vector<WirePrefillSlice>& slices,
                                 bool sp16, bool sample, bool sharded);
bool cluster_bcast_dspark_draft(s16_engine_s* eng, const WireDsparkDraft* drafts, uint32_t count,
                                 std::vector<DraftCandidateBranch>* branches);
bool cluster_bcast_tree_verify(s16_engine_s* eng, const WireTreeCmd* trees, uint32_t num_trees, bool need_full_logits);
bool cluster_flush_pending_truncates(s16_engine_s* eng);
bool cluster_worker_step_once(s16_engine_s* eng);

s16_status_t scheduler_submit_request(
    s16_engine_s* eng,
    const int32_t* token_ids,
    uint32_t num_tokens,
    const s16_image_ref_t* images,
    uint32_t num_images,
    const s16_submit_opts_t* opts);

s16_status_t scheduler_cancel_request(s16_engine_s* eng, uint64_t request_id);
s16_status_t scheduler_set_grammar(s16_engine_s* eng, uint64_t request_id, const char* schema_utf8, uint32_t schema_len);
s16_status_t scheduler_driver_step(s16_engine_s* eng, s16_step_token_t* out_tokens, uint32_t max_out, uint32_t* out_count);
s16_status_t scheduler_idle_tick(s16_engine_s* eng, uint32_t budget_us);
void         scheduler_refresh_metrics(s16_engine_s* eng) noexcept;

/* Losslessly transforms target verify logits `[tree_cmd.num_nodes, vocab_size]` in-place
 * across all speculative tree nodes `u = 0 .. W-1` (and identically for `W = 1`):
 *   1. Propagates `EngineDeferredGrammarState` along `root -> u` ancestor edges (including
 *      mid-tree `</think> -> <|open|>response<|sep|>` arming & dead-state fail-closed EOS),
 *      or applies optional `static_grammar_allowed_mask` (failing closed to EOS if all zero);
 *   2. Forms node `u`'s exact causal generated-token counts `count_u[v]` (`base_generated_counts`
 *      plus deduplicated in-flight draft tokens along `anc[1 .. path_len - 1]`) and subtracts
 *      `frequency_penalty * count_u[v] + (count_u[v] > 0 ? presence_penalty : 0.0f)`;
 *   3. Upgrades `verify_mode == kGreedy` -> `SpecVerifyMode::kSharedGumbel` when `temperature > 0`
 *      and `top_k != 1` (while `temperature <= 0` or `top_k == 1` uses `kGreedy`);
 *   4. Divides shifted logits by `temperature`, applies exact `top_k` (`k > 0`) and `top_p`
 *      (`0 < top_p < 1`) nucleus masking to `-inf` (preserving `>= 1` finite token), and emits
 *      `out_verify_cmd` with `temperature = 1.0f, top_p = 1.0f` for `verify_speculative_tree_ref`. */
void prepare_penalized_filtered_tree_logits(
    const WireTreeCmd& tree_cmd,
    const uint32_t* base_generated_counts,
    uint32_t vocab_size,
    float temperature,
    int32_t top_k,
    float top_p,
    float presence_penalty,
    float frequency_penalty,
    const uint8_t* static_grammar_allowed_mask,
    float* inout_tree_logits_f32,
    WireTreeCmd& out_verify_cmd,
    const S16ModelConfig* grammar_cfg = nullptr,
    const EngineVocabTable* grammar_vocab = nullptr,
    const EngineDeferredGrammarState* base_grammar_state = nullptr);

} // namespace s16::engine

#endif /* S16_SPEC_PLANNER_HPP_ */

