#include "s16_spec_planner.hpp"

#include <algorithm>
#include <cmath>
#include <cstring>
#include <queue>

#include "s16_cpu_ref.hpp"
#include "s16_rdma.hpp"

namespace s16 {

namespace {

constexpr float sam_initial_confidence(uint32_t matched) noexcept {
    const float boost = matched >= 5u ? 0.04f : 0.0f;
    return std::min(0.94f, 0.55f + 0.06f * static_cast<float>(matched) + boost);
}

inline uint64_t splitmix64(uint64_t x) noexcept {
    x += 0x9E3779B97F4A7C15ULL;
    x = (x ^ (x >> 30u)) * 0xBF58476D1CE4E5B9ULL;
    x = (x ^ (x >> 27u)) * 0x94D049BB133111EBULL;
    return x ^ (x >> 31u);
}

inline bf16_t seeded_bf16(uint64_t seed, uint64_t tag, size_t r, size_t c, float scale) noexcept {
    const uint64_t h = splitmix64(seed ^ (tag * 0x9E3779B97F4A7C15ULL) ^
                                  (static_cast<uint64_t>(r) * 1315423911ULL + static_cast<uint64_t>(c)));
    const float u = (static_cast<float>(h & 0xFFFFu) / 32767.5f) - 1.0f;
    return bf16_t::from_float(u * scale);
}

inline void apply_rope_1d_inplace(
    float* vec,
    uint32_t num_heads,
    uint32_t head_dim,
    int32_t pos,
    float theta) noexcept
{
    const uint32_t half = head_dim / 2u;
    for (uint32_t i = 0u; i < half; ++i) {
        const float freq =
            1.0f / std::pow(theta, static_cast<float>(2u * i) / static_cast<float>(head_dim));
        const float ang = static_cast<float>(pos) * freq;
        const float cs  = std::cos(ang);
        const float sn  = std::sin(ang);
        for (uint32_t h = 0u; h < num_heads; ++h) {
            float* hd = vec + static_cast<size_t>(h) * head_dim;
            const float x0 = hd[i];
            const float x1 = hd[i + half];
            hd[i]        = x0 * cs - x1 * sn;
            hd[i + half] = x0 * sn + x1 * cs;
        }
    }
}

inline void local_rmsnorm_f32_inplace(
    float* x,
    const bf16_t* w,
    uint32_t dim,
    float eps = 1e-5f) noexcept
{
    double ss = 0.0;
    for (uint32_t i = 0u; i < dim; ++i) {
        ss += static_cast<double>(x[i]) * static_cast<double>(x[i]);
    }
    const float inv = static_cast<float>(1.0 / std::sqrt(ss / static_cast<double>(dim) + eps));
    for (uint32_t i = 0u; i < dim; ++i) {
        x[i] = (x[i] * inv) * w[i].to_float();
    }
}

inline void matvec_bf16_f32(
    const bf16_t* w_row_major, /* [N, K] */
    const float* x,            /* [K] */
    float* y,                  /* [N] */
    uint32_t N,
    uint32_t K) noexcept
{
    for (uint32_t n = 0u; n < N; ++n) {
        const bf16_t* row = w_row_major + static_cast<size_t>(n) * K;
        float acc = 0.0f;
        for (uint32_t k = 0u; k < K; ++k) {
            acc += row[k].to_float() * x[k];
        }
        y[n] = acc;
    }
}

inline void reduce_all_f32(
    S16Fabric* fabric,
    uint32_t world_size,
    uint64_t& inout_seq,
    std::vector<float>& buf)
{
    if (!fabric || world_size <= 1u) return;
    std::vector<float> out(buf.size(), 0.0f);
    fabric->ar16_f32(inout_seq++, buf.data(), out.data(), buf.size());
    buf.swap(out);
}

struct Top2Pair {
    int32_t id0   = 0;
    float   val0  = -std::numeric_limits<float>::infinity();
    int32_t id1   = 0;
    float   val1  = -std::numeric_limits<float>::infinity();
};

inline void update_top2(Top2Pair& t, int32_t id, float val) noexcept {
    if (val > t.val0 || (val == t.val0 && id < t.id0)) {
        t.id1  = t.id0;
        t.val1 = t.val0;
        t.id0  = id;
        t.val0 = val;
    } else if (val > t.val1 || (val == t.val1 && id < t.id1)) {
        t.id1  = id;
        t.val1 = val;
    }
}

} // namespace

/* ============================================================================
 * Online Baker Parameterized Suffix Automaton (`SkeletonSamIndex`)
 * ============================================================================ */

uint32_t PromptLookup4Gram::propose_suffix(
    const int32_t* context, size_t len, uint32_t max_draft,
    int32_t* tokens, float* confidence) const noexcept
{
    if (!context || !tokens || !confidence || !max_draft || len < 3u) return 0u;
    const int32_t* tail = context + len;
    size_t best = 0u, score = 0u;
    int32_t replace = -1, with = -1;
    for (size_t j = 0; j < std::size(kOrders) && len >= kOrders[j]; ++j) {
        for (size_t hit : suffixes_[j][suffix_bucket(tail, kOrders[j])]) {
            if (hit < kOrders[j] || hit >= history_.size()) continue;
            const size_t limit = std::min<size_t>({hit, len, 24u});
            size_t exact = 0u;
            while (exact < limit && history_[hit - 1u - exact] == context[len - 1u - exact]) ++exact;
            if (exact < kOrders[j]) continue; // verify even after a hash collision
            size_t rank = exact;
            int32_t from = -1, to = -1;
            if (exact + 4u <= limit) {
                const int32_t src = history_[hit - 1u - exact], dst = context[len - 1u - exact];
                size_t k = exact + 1u;
                while (k < limit && history_[hit - 1u - k] == context[len - 1u - k]) ++k;
                if (k >= exact + 4u && src >= 128 && src < S16_TOK_BOS &&
                    dst >= 128 && dst < S16_TOK_BOS) {
                    rank = k - 3u;
                    from = src;
                    to = dst;
                }
            }
            if (rank > score || (rank == score && hit > best)) {
                score = rank;
                best = hit;
                replace = from;
                with = to;
            }
        }
    }
    if (!best) return 0u;
    const bool edited = replace >= 0;
    const bool strong = !edited && score >= 6u;
    float conf = edited ? 0.82f : (score >= 12u ? 0.97f : (strong ? 0.94f : 0.76f));
    const size_t n = std::min<size_t>({max_draft, history_.size() - best, strong ? 31u : 8u});
    for (size_t i = 0; i < n; ++i) {
        const auto token = history_[best + i];
        tokens[i] = edited && token == replace ? with : token;
        confidence[i] = conf;
        conf *= strong ? 0.97f : 0.86f;
    }
    return static_cast<uint32_t>(n);
}

void SkeletonSamIndex::reset() {
    states_.clear();
    SamState root{};
    root.len     = 0;
    root.link    = -1;
    root.end_pos = -1;
    states_.push_back(root);
    last_state_ = 0;
    seq_.clear();
    last_occ_.clear();
    pair_pos_.fill(0u);
}

int32_t SkeletonSamIndex::skeleton_encode(int32_t tok, int32_t pos) const noexcept {
    /* Control/punctuation tokens keep literal identity; identifier tokens use capped prev-distance */
    if (tok < 128 || tok >= S16_TOK_BOS) {
        return tok;
    }
    const auto it = last_occ_.find(tok);
    if (it == last_occ_.end()) {
        return -1; /* fresh identifier marker */
    }
    const int32_t dist = pos - it->second;
    return (dist <= 64) ? (-100 - dist) : tok;
}

void SkeletonSamIndex::extend_token(int32_t token_id) {
    if (seq_.size() >= kHistoryCap) {
        const std::vector<int32_t> tail(seq_.end() - kHistoryKeep, seq_.end());
        reset();
        for (int32_t t : tail) extend_token(t);
    }
    const int32_t pos  = static_cast<int32_t>(seq_.size());
    const int32_t skel = skeleton_encode(token_id, pos);
    if (pos >= 2) {
        pair_pos_[pair_bucket(seq_[pos - 2], seq_[pos - 1])] = static_cast<uint16_t>(pos);
    }
    seq_.push_back(token_id);
    last_occ_[token_id] = pos;

    const int32_t cur = static_cast<int32_t>(states_.size());
    SamState st{};
    st.len     = states_[static_cast<size_t>(last_state_)].len + 1;
    st.end_pos = pos;
    states_.push_back(st);

    int32_t p = last_state_;
    while (p >= 0 && states_[static_cast<size_t>(p)].find_next(skel) < 0) {
        states_[static_cast<size_t>(p)].set_next(skel, cur);
        p = states_[static_cast<size_t>(p)].link;
    }

    if (p < 0) {
        states_[static_cast<size_t>(cur)].link = 0;
    } else {
        const int32_t q = states_[static_cast<size_t>(p)].find_next(skel);
        if (states_[static_cast<size_t>(p)].len + 1 == states_[static_cast<size_t>(q)].len) {
            states_[static_cast<size_t>(cur)].link = q;
        } else {
            const int32_t clone = static_cast<int32_t>(states_.size());
            SamState cl = states_[static_cast<size_t>(q)];
            cl.len = states_[static_cast<size_t>(p)].len + 1;
            states_.push_back(std::move(cl));
            while (p >= 0 && states_[static_cast<size_t>(p)].find_next(skel) == q) {
                states_[static_cast<size_t>(p)].set_next(skel, clone);
                p = states_[static_cast<size_t>(p)].link;
            }
            states_[static_cast<size_t>(q)].link   = clone;
            states_[static_cast<size_t>(cur)].link = clone;
        }
    }

    // Preserve earlier occurrence endpoints for continuation lookup.
    last_state_ = cur;
}

void SkeletonSamIndex::extend_span(const int32_t* tokens, size_t count) {
    const size_t start = seq_.empty() ? compacted_prefix_tokens(count, kHistoryCap, kHistoryKeep) : 0u;
    for (size_t i = start; i < count; ++i) {
        extend_token(tokens[i]);
    }
}

uint32_t SkeletonSamIndex::propose_continuation(
    const int32_t* tail_tokens,
    size_t tail_len,
    uint32_t max_draft,
    int32_t* out_tokens,
    float* out_confidences,
    uint32_t* out_matched_suffix_len,
    uint32_t min_match_len,
    bool* out_is_exact) const
{
    if (out_matched_suffix_len) *out_matched_suffix_len = 0u;
    if (out_is_exact) *out_is_exact = false;
    constexpr size_t kWindow = 24u;
    const size_t win = std::min(tail_len, kWindow);
    if (!tail_tokens || win == 0u || win < min_match_len || max_draft == 0u || seq_.size() < 3u) {
        return 0u;
    }

    // The bounded window fits on the stack and all local distances fit
    // within the Baker encoder's 64-token cutoff.
    const int32_t* sub = tail_tokens + (tail_len - win);
    std::array<int32_t, kWindow> skel_q{};
    for (size_t i = 0u; i < win; ++i) {
        const int32_t t = sub[i];
        skel_q[i] = t;
        if (t < 128 || t >= S16_TOK_BOS) continue;
        skel_q[i] = -1;
        for (size_t dist = 1u; dist <= i; ++dist) {
            if (sub[i - dist] == t) {
                skel_q[i] = -100 - static_cast<int32_t>(dist);
                break;
            }
        }
    }

    // A repeated BPE token can have a different Baker distance on its second
    // occurrence. Recover literal repeats independently of the skeleton.
    int32_t best_end_pos = -1;
    uint32_t best_len    = 0u;
    const bool bpe_pair = win >= 2u && (sub[win - 2u] >= 256 || sub[win - 1u] >= 256);
    if (bpe_pair) {
        const size_t pos = pair_pos_[pair_bucket(sub[win - 2u], sub[win - 1u])];
        size_t len = 0u;
        while (len < pos && len < win && seq_[pos - len - 1u] == sub[win - len - 1u]) ++len;
        if (len >= 2u && len >= min_match_len) {
            best_end_pos = static_cast<int32_t>(pos - 1u);
            best_len = static_cast<uint32_t>(len);
        }
    }

    // Only a longer skeleton match can improve on an exact repeat.
    for (size_t start = 0u; start + min_match_len <= win && win - start > best_len; ++start) {
        int32_t st = 0;
        bool ok = true;
        for (size_t i = start; i < win; ++i) {
            const int32_t nx = states_[static_cast<size_t>(st)].find_next(skel_q[i]);
            if (nx < 0) {
                ok = false;
                break;
            }
            st = nx;
        }
        if (ok && st > 0) {
            const int32_t ep = states_[static_cast<size_t>(st)].end_pos;
            if (ep >= 0 && static_cast<size_t>(ep + 1) < seq_.size()) {
                best_end_pos = ep;
                best_len     = static_cast<uint32_t>(win - start);
                break;
            }
        }
    }

    if (best_end_pos < 0) {
        return 0u;
    }
    uint32_t emitted = 0u;
    size_t cur = static_cast<size_t>(best_end_pos + 1);
    // A Baker match can rename identifiers. Only a literal repeat warrants
    // the slower decay across the entire continuation.
    const bool exact = std::equal(sub + win - best_len, sub + win, seq_.data() + cur - best_len);
    if (best_len == 2u && (!exact || !bpe_pair)) return 0u;
    if (out_matched_suffix_len) *out_matched_suffix_len = best_len;
    if (out_is_exact) *out_is_exact = exact;
    const float decay = best_len < 5u ? 0.85f : (exact ? 0.97f : 0.90f);
    // A long structural match alone can score 0.94. Keep it below the burst threshold.
    float conf = std::min(sam_initial_confidence(best_len), exact ? 0.94f : 0.92f);
    while (emitted < max_draft && cur < seq_.size()) {
        out_tokens[emitted]      = seq_[cur];
        out_confidences[emitted] = conf;
        conf *= decay;
        ++emitted;
        ++cur;
    }
    return emitted;
}

/* ============================================================================
 * 16-Way Sharded Companion DSpark Rollout & Tree Planner
 * ============================================================================ */

void DSparkTreePlanner::init_synthetic_shard(
    const S16ModelConfig& cfg,
    uint32_t rank,
    uint32_t world_size,
    uint64_t seed,
    DSparkWeightShard& out)
{
    const uint32_t W      = (world_size > 0u) ? world_size : 1u;
    const uint32_t H      = cfg.dspark_hidden_size;
    const uint32_t F_all  = cfg.dspark_fusion_in_dim();
    const uint32_t F_loc  = F_all / W;
    const uint32_t F_off  = rank * F_loc;
    const uint32_t QH_loc = cfg.dspark_num_q_heads / W;
    const uint32_t KV_loc = cfg.dspark_num_kv_heads / W;
    const uint32_t HD     = cfg.dspark_head_dim;
    const uint32_t Q_loc  = QH_loc * HD;
    const uint32_t K_loc  = KV_loc * HD;
    const uint32_t I_loc  = cfg.dspark_intermediate_size / W;
    const uint32_t V_loc  = cfg.vocab_size / W;
    const uint32_t V_off  = rank * V_loc;
    const uint32_t MR     = cfg.dspark_markov_rank;
    const float sc_h      = 1.0f / std::sqrt(static_cast<float>(H));

    out.fc_col_shard.resize(static_cast<size_t>(H) * F_loc);
    for (uint32_t r = 0u; r < H; ++r) {
        for (uint32_t c = 0u; c < F_loc; ++c) {
            out.fc_col_shard[static_cast<size_t>(r) * F_loc + c] =
                seeded_bf16(seed, 0xD501ULL, r, F_off + c, 1.0f / std::sqrt(static_cast<float>(F_all)));
        }
    }
    out.hidden_norm.assign(H, bf16_t::from_float(1.0f));
    out.final_norm.assign(H, bf16_t::from_float(1.0f));

    out.layers.resize(cfg.dspark_num_layers);
    for (uint32_t l = 0u; l < cfg.dspark_num_layers; ++l) {
        auto& ly = out.layers[l];
        const uint64_t ltag = 0xD510ULL + l * 32ULL;
        ly.input_layernorm.assign(H, bf16_t::from_float(1.0f));
        ly.post_attention_layernorm.assign(H, bf16_t::from_float(1.0f));
        ly.q_norm.assign(HD, bf16_t::from_float(1.0f));
        ly.k_norm.assign(HD, bf16_t::from_float(1.0f));

        ly.q_proj.resize(static_cast<size_t>(Q_loc) * H);
        for (uint32_t r = 0u; r < Q_loc; ++r) {
            for (uint32_t c = 0u; c < H; ++c) {
                ly.q_proj[static_cast<size_t>(r) * H + c] =
                    seeded_bf16(seed, ltag + 1u, rank * Q_loc + r, c, sc_h);
            }
        }
        ly.k_proj.resize(static_cast<size_t>(K_loc) * H);
        ly.v_proj.resize(static_cast<size_t>(K_loc) * H);
        for (uint32_t r = 0u; r < K_loc; ++r) {
            for (uint32_t c = 0u; c < H; ++c) {
                ly.k_proj[static_cast<size_t>(r) * H + c] =
                    seeded_bf16(seed, ltag + 2u, rank * K_loc + r, c, sc_h);
                ly.v_proj[static_cast<size_t>(r) * H + c] =
                    seeded_bf16(seed, ltag + 3u, rank * K_loc + r, c, sc_h);
            }
        }
        ly.o_proj.resize(static_cast<size_t>(H) * Q_loc);
        for (uint32_t r = 0u; r < H; ++r) {
            for (uint32_t c = 0u; c < Q_loc; ++c) {
                ly.o_proj[static_cast<size_t>(r) * Q_loc + c] =
                    seeded_bf16(seed, ltag + 4u, r, rank * Q_loc + c, sc_h);
            }
        }
        ly.gate_proj.resize(static_cast<size_t>(I_loc) * H);
        ly.up_proj.resize(static_cast<size_t>(I_loc) * H);
        for (uint32_t r = 0u; r < I_loc; ++r) {
            for (uint32_t c = 0u; c < H; ++c) {
                ly.gate_proj[static_cast<size_t>(r) * H + c] =
                    seeded_bf16(seed, ltag + 5u, rank * I_loc + r, c, sc_h);
                ly.up_proj[static_cast<size_t>(r) * H + c] =
                    seeded_bf16(seed, ltag + 6u, rank * I_loc + r, c, sc_h);
            }
        }
        ly.down_proj.resize(static_cast<size_t>(H) * I_loc);
        for (uint32_t r = 0u; r < H; ++r) {
            for (uint32_t c = 0u; c < I_loc; ++c) {
                ly.down_proj[static_cast<size_t>(r) * I_loc + c] =
                    seeded_bf16(seed, ltag + 7u, r, rank * I_loc + c, sc_h);
            }
        }
    }

    out.markov_w1_vocab.resize(static_cast<size_t>(V_loc) * MR);
    out.markov_w2_vocab.resize(static_cast<size_t>(V_loc) * MR);
    const float sc_m = 0.25f / std::sqrt(static_cast<float>(MR));
    for (uint32_t v = 0u; v < V_loc; ++v) {
        for (uint32_t m = 0u; m < MR; ++m) {
            out.markov_w1_vocab[static_cast<size_t>(v) * MR + m] =
                seeded_bf16(seed, 0xD580ULL, V_off + v, m, sc_m);
            out.markov_w2_vocab[static_cast<size_t>(v) * MR + m] =
                seeded_bf16(seed, 0xD581ULL, V_off + v, m, sc_m);
        }
    }

    const uint32_t C_dim = cfg.dspark_conf_in_dim();
    out.conf_proj_weight.resize(C_dim);
    for (uint32_t i = 0u; i < C_dim; ++i) {
        out.conf_proj_weight[i] = seeded_bf16(seed, 0xD590ULL, 0u, i, 0.05f);
    }
    out.conf_proj_bias = bf16_t::from_float(1.15f); /* positive prior -> sigmoid ~ 0.76 */
}

void DSparkTreePlanner::run_dspark_sharded_rollout(
    const S16ModelConfig& cfg,
    const DSparkWeightShard& shard,
    const bf16_t* embed_vocab_shard,
    const bf16_t* lm_head_vocab_shard,
    uint32_t rank,
    uint32_t world_size,
    S16Fabric* fabric,
    uint64_t& inout_rdma_seq,
    int32_t anchor_token_id,
    int32_t anchor_pos,
    const bf16_t* tap_prefixes_5xH,
    uint32_t max_depth,
    std::vector<DraftCandidateBranch>& out_branches)
{
    out_branches.clear();
    if (!cfg.has_dspark || max_depth == 0u || !tap_prefixes_5xH || !embed_vocab_shard ||
        !lm_head_vocab_shard || cfg.hidden_size != cfg.dspark_hidden_size) {
        return;
    }

    const uint32_t W      = (world_size > 0u) ? world_size : 1u;
    const uint32_t H      = cfg.dspark_hidden_size;
    const uint32_t B      = std::min<uint32_t>(max_depth, cfg.dspark_block_size);
    const uint32_t F_loc  = cfg.dspark_fusion_in_dim() / W;
    const uint32_t F_off  = rank * F_loc;
    const uint32_t QH_loc = cfg.dspark_num_q_heads / W;
    const uint32_t KV_loc = cfg.dspark_num_kv_heads / W;
    const uint32_t HD     = cfg.dspark_head_dim;
    const uint32_t Q_loc  = QH_loc * HD;
    const uint32_t K_loc  = KV_loc * HD;
    const uint32_t I_loc  = cfg.dspark_intermediate_size / W;
    const uint32_t V_loc  = cfg.vocab_size / W;
    const uint32_t V_off  = rank * V_loc;
    const uint32_t MR     = cfg.dspark_markov_rank;

    /* 1. 16-way column-sharded fc fusion: c_target = RMSNorm(fc * f_target) */
    std::vector<float> f_slice(F_loc);
    for (uint32_t i = 0u; i < F_loc; ++i) {
        f_slice[i] = tap_prefixes_5xH[F_off + i].to_float();
    }
    // Fold both vocabulary lookups into the FC reduction. Only the
    // rank owning a token contributes to the corresponding embedding.
    std::vector<float> c_target(3u * H, 0.0f);
    matvec_bf16_f32(shard.fc_col_shard.data(), f_slice.data(), c_target.data(), H, F_loc);
    for (uint32_t t = 0u; t < 2u; ++t) {
        const uint32_t token = static_cast<uint32_t>(t == 0u ? anchor_token_id : cfg.pad_token_id);
        if (token < V_off || token >= V_off + V_loc) continue;
        const bf16_t* emb = embed_vocab_shard + static_cast<size_t>(token - V_off) * H;
        for (uint32_t d = 0u; d < H; ++d) c_target[(1u + t) * H + d] = emb[d].to_float();
    }
    reduce_all_f32(fabric, W, inout_rdma_seq, c_target);
    local_rmsnorm_f32_inplace(c_target.data(), shard.hidden_norm.data(), H, cfg.rms_norm_eps);

    // The fused target row supplies context KV. Draft QKV starts from
    // the shared anchor and mask embeddings.
    std::vector<float> h_block(static_cast<size_t>(B) * H);
    for (uint32_t s = 0u; s < B; ++s)
        std::copy_n(c_target.data() + (s == 0u ? H : 2u * H), H, h_block.data() + static_cast<size_t>(s) * H);

    /* 3. 5-Layer Qwen3-SWA-2048 Causal GQA Block Forward (concatenating target context KV at pos 0) */
    const uint32_t gqa_group = (KV_loc > 0u) ? (QH_loc / KV_loc) : 1u;
    const float attn_scale   = 1.0f / std::sqrt(static_cast<float>(HD));

    for (uint32_t l = 0u; l < cfg.dspark_num_layers; ++l) {
        const auto& ly = shard.layers[l];
        /* Context slot 0 + B draft positions = B + 1 KV slots */
        std::vector<float> k_all(static_cast<size_t>(B + 1u) * K_loc, 0.0f);
        std::vector<float> v_all(static_cast<size_t>(B + 1u) * K_loc, 0.0f);
        std::vector<float> q_all(static_cast<size_t>(B) * Q_loc, 0.0f);

        /* Project target context KV at slot 0 */
        matvec_bf16_f32(ly.k_proj.data(), c_target.data(), k_all.data(), K_loc, H);
        matvec_bf16_f32(ly.v_proj.data(), c_target.data(), v_all.data(), K_loc, H);
        for (uint32_t kh = 0u; kh < KV_loc; ++kh) {
            local_rmsnorm_f32_inplace(k_all.data() + kh * HD, ly.k_norm.data(), HD, cfg.rms_norm_eps);
        }
        apply_rope_1d_inplace(k_all.data(), KV_loc, HD, std::max<int32_t>(0, anchor_pos - 1), cfg.dspark_rope_theta);

        for (uint32_t s = 0u; s < B; ++s) {
            std::vector<float> h_norm(h_block.data() + static_cast<size_t>(s) * H,
                                      h_block.data() + static_cast<size_t>(s + 1u) * H);
            local_rmsnorm_f32_inplace(h_norm.data(), ly.input_layernorm.data(), H, cfg.rms_norm_eps);

            float* q_s = q_all.data() + static_cast<size_t>(s) * Q_loc;
            float* k_s = k_all.data() + static_cast<size_t>(s + 1u) * K_loc;
            float* v_s = v_all.data() + static_cast<size_t>(s + 1u) * K_loc;

            matvec_bf16_f32(ly.q_proj.data(), h_norm.data(), q_s, Q_loc, H);
            matvec_bf16_f32(ly.k_proj.data(), h_norm.data(), k_s, K_loc, H);
            matvec_bf16_f32(ly.v_proj.data(), h_norm.data(), v_s, K_loc, H);

            for (uint32_t qh = 0u; qh < QH_loc; ++qh) {
                local_rmsnorm_f32_inplace(q_s + qh * HD, ly.q_norm.data(), HD, cfg.rms_norm_eps);
            }
            for (uint32_t kh = 0u; kh < KV_loc; ++kh) {
                local_rmsnorm_f32_inplace(k_s + kh * HD, ly.k_norm.data(), HD, cfg.rms_norm_eps);
            }
            apply_rope_1d_inplace(q_s, QH_loc, HD, anchor_pos + static_cast<int32_t>(s), cfg.dspark_rope_theta);
            apply_rope_1d_inplace(k_s, KV_loc, HD, anchor_pos + static_cast<int32_t>(s), cfg.dspark_rope_theta);
        }

        /* Causal SWA GQA readout + o_proj + AR16 */
        std::vector<float> attn_out_block(static_cast<size_t>(B) * H, 0.0f);
        for (uint32_t s = 0u; s < B; ++s) {
            std::vector<float> ctx_q(Q_loc, 0.0f);
            const float* q_s = q_all.data() + static_cast<size_t>(s) * Q_loc;
            for (uint32_t qh = 0u; qh < QH_loc; ++qh) {
                const uint32_t kh = qh / std::max<uint32_t>(1u, gqa_group);
                const float* q_vec = q_s + qh * HD;
                float scores[16]{};
                float max_sc = -std::numeric_limits<float>::infinity();
                for (uint32_t t = 0u; t <= s + 1u; ++t) {
                    const float* k_vec = k_all.data() + static_cast<size_t>(t) * K_loc + kh * HD;
                    float dot = 0.0f;
                    for (uint32_t d = 0u; d < HD; ++d) dot += q_vec[d] * k_vec[d];
                    scores[t] = dot * attn_scale;
                    if (scores[t] > max_sc) max_sc = scores[t];
                }
                float denom = 0.0f;
                for (uint32_t t = 0u; t <= s + 1u; ++t) {
                    scores[t] = std::exp(scores[t] - max_sc);
                    denom += scores[t];
                }
                float* o_vec = ctx_q.data() + qh * HD;
                for (uint32_t t = 0u; t <= s + 1u; ++t) {
                    const float alpha = scores[t] / denom;
                    const float* v_vec = v_all.data() + static_cast<size_t>(t) * K_loc + kh * HD;
                    for (uint32_t d = 0u; d < HD; ++d) o_vec[d] += alpha * v_vec[d];
                }
            }
            matvec_bf16_f32(ly.o_proj.data(), ctx_q.data(),
                            attn_out_block.data() + static_cast<size_t>(s) * H, H, Q_loc);
        }
        reduce_all_f32(fabric, W, inout_rdma_seq, attn_out_block);
        for (size_t i = 0u; i < h_block.size(); ++i) h_block[i] += attn_out_block[i];

        /* SwiGLU MLP + AR16 */
        std::vector<float> mlp_out_block(static_cast<size_t>(B) * H, 0.0f);
        std::vector<float> gate_v(I_loc), up_v(I_loc), act_v(I_loc);
        for (uint32_t s = 0u; s < B; ++s) {
            std::vector<float> h_norm(h_block.data() + static_cast<size_t>(s) * H,
                                      h_block.data() + static_cast<size_t>(s + 1u) * H);
            local_rmsnorm_f32_inplace(h_norm.data(), ly.post_attention_layernorm.data(), H, cfg.rms_norm_eps);
            matvec_bf16_f32(ly.gate_proj.data(), h_norm.data(), gate_v.data(), I_loc, H);
            matvec_bf16_f32(ly.up_proj.data(),   h_norm.data(), up_v.data(),   I_loc, H);
            for (uint32_t i = 0u; i < I_loc; ++i) {
                const float g = gate_v[i];
                act_v[i] = (g / (1.0f + std::exp(-g))) * up_v[i]; /* Qwen3 SiLU*Up */
            }
            matvec_bf16_f32(ly.down_proj.data(), act_v.data(),
                            mlp_out_block.data() + static_cast<size_t>(s) * H, H, I_loc);
        }
        reduce_all_f32(fabric, W, inout_rdma_seq, mlp_out_block);
        for (size_t i = 0u; i < h_block.size(); ++i) h_block[i] += mlp_out_block[i];
    }

    /* Final norm + base vocab-parallel BF16 logits L_base[s, v_loc] */
    std::vector<float> base_logits(static_cast<size_t>(B) * V_loc, 0.0f);
    for (uint32_t s = 0u; s < B; ++s) {
        local_rmsnorm_f32_inplace(
            h_block.data() + static_cast<size_t>(s) * H,
            shard.final_norm.data(),
            H,
            cfg.rms_norm_eps);
        matvec_bf16_f32(
            lm_head_vocab_shard,
            h_block.data() + static_cast<size_t>(s) * H,
            base_logits.data() + static_cast<size_t>(s) * V_loc,
            V_loc,
            H);
    }

    // Share the GPU rollout plan. Pack all active transitions at a depth
    // into one W1 reduction, one top-2 gather and one softmax reduction.
    static_assert(sizeof(Top2Pair) == 16);
    const bool distributed = fabric && W > 1u;
    const uint32_t ranks = distributed ? W : 1u;
    const uint32_t capacity = std::min(B, kDsparkMaxTransitionsPerSlot);
    std::vector<float> local_w1(capacity * MR), w1(capacity * MR);
    std::vector<float> logits(static_cast<size_t>(capacity) * V_loc);
    std::vector<Top2Pair> local_top(capacity), all_top(capacity * ranks);
    std::vector<float> local_sum(capacity), total_sum(capacity);
    auto evaluate = [&](const DsparkTransition* active, uint32_t n, DsparkCandidates* scores) {
        if (n > capacity) return false;
        std::fill_n(local_w1.data(), n * MR, 0.0f);
        for (uint32_t t = 0; t < n; ++t) {
            const uint32_t tok = static_cast<uint32_t>(active[t].previous);
            if (tok < V_off || tok >= V_off + V_loc) continue;
            const bf16_t* row = shard.markov_w1_vocab.data() + static_cast<size_t>(tok - V_off) * MR;
            for (uint32_t m = 0; m < MR; ++m) local_w1[t * MR + m] = row[m].to_float();
        }
        if (distributed && !fabric->ar16_f32(inout_rdma_seq++, local_w1.data(), w1.data(), n * MR))
            return false;

        for (uint32_t t = 0; t < n; ++t) {
            const float* mvec = (distributed ? w1 : local_w1).data() + t * MR;
            const float* base = base_logits.data() + static_cast<size_t>(active[t].row) * V_loc;
            float* row = logits.data() + static_cast<size_t>(t) * V_loc;
            matvec_bf16_f32(shard.markov_w2_vocab.data(), mvec, row, V_loc, MR);
            local_top[t] = Top2Pair{};
            for (uint32_t v = 0; v < V_loc; ++v) {
                row[v] += base[v];
                update_top2(local_top[t], static_cast<int32_t>(V_off + v), row[v]);
            }

            const float* h = h_block.data() + static_cast<size_t>(active[t].row) * H;
            float logit = shard.conf_proj_bias.to_float();
            for (uint32_t i = 0; i < H; ++i) logit += h[i] * shard.conf_proj_weight[i].to_float();
            for (uint32_t m = 0; m < MR; ++m) logit += mvec[m] * shard.conf_proj_weight[H + m].to_float();
            scores[t].confidence = 1.0f / (1.0f + std::exp(-logit));
        }
        if (distributed && !fabric->pair_ag16(
                inout_rdma_seq++, local_top.data(), n * sizeof(Top2Pair), all_top.data()))
            return false;

        for (uint32_t t = 0; t < n; ++t) {
            Top2Pair best{};
            for (uint32_t r = 0; r < ranks; ++r) {
                const auto& pair = distributed ? all_top[r * n + t] : local_top[t];
                update_top2(best, pair.id0, pair.val0);
                update_top2(best, pair.id1, pair.val1);
            }
            scores[t].first = best.id0;
            scores[t].second = best.id1;
            scores[t].p1 = std::exp(best.val1 - best.val0);
            const float* row = logits.data() + static_cast<size_t>(t) * V_loc;
            double sum = 0.0;
            for (uint32_t v = 0; v < V_loc; ++v) sum += std::exp(static_cast<double>(row[v] - best.val0));
            local_sum[t] = static_cast<float>(sum);
        }
        if (distributed && !fabric->ar16_f32(inout_rdma_seq++, local_sum.data(), total_sum.data(), n))
            return false;
        for (uint32_t t = 0; t < n; ++t) {
            const float z = std::max(1.0f, distributed ? total_sum[t] : local_sum[t]);
            scores[t].p0 = 1.0f / z;
            scores[t].p1 /= z;
        }
        return true;
    };
    const WireDsparkDraft draft{0u, anchor_pos, anchor_token_id, B};
    if (!dspark_batch_rollout(&draft, 1u, &out_branches, evaluate, true, cfg.vocab_size)) {
        out_branches.clear();
    }
}

WireTreeCmd DSparkTreePlanner::assemble_speculative_tree(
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
    const std::vector<DraftCandidateBranch>& candidates)
{
    WireTreeCmd cmd{};
    cmd.slot          = slot;
    cmd.base_pos      = anchor_pos;
    cmd.num_nodes     = 1u;
    cmd.verify_mode   = static_cast<uint8_t>(verify_mode);
    cmd.grammar_armed = grammar_armed ? 1u : 0u;
    cmd.temperature   = temperature;
    cmd.top_p         = top_p;
    cmd.reserved_zero = 0u;
    cmd.philox_seed   = philox_seed;
    cmd.philox_step   = philox_step;

    /* Node 0 is always the accepted anchor token */
    cmd.nodes[0].token_id   = anchor_token_id;
    cmd.nodes[0].parent_idx = -1;
    cmd.nodes[0].depth      = 0u;
    cmd.nodes[0].draft_prob = 1.0f;
    cmd.nodes[0].confidence = 1.0f;

    if (max_tree_nodes <= 1u || candidates.empty()) {
        return cmd;
    }

    using Source = DraftCandidateBranch::Source;
    const auto is_lexical = [](const DraftCandidateBranch& br) {
        if (br.source != Source::kUnspecified) return br.source != Source::kDSpark;
        // Preserve the convention for callers supplying prebuilt, untagged branches.
        return !br.confidences.empty() && br.probs == br.confidences &&
               br.confidences.front() >= sam_initial_confidence(2u);
    };
    const auto& b0 = candidates.front();
    const bool single = active_slots == 1u;
    const bool has_dspark = !is_lexical(b0);
    const bool tagged_dspark = b0.source == Source::kDSpark;
    const bool adaptive = single && tagged_dspark;
    const uint32_t cap = std::min(max_tree_nodes, kMaxWireTreeNodes);
    const size_t neural_depth = (b0.chained ? 2u : 1u) * S16_DSPARK_BLOCK_SIZE;

    const auto confidence_at = [](const DraftCandidateBranch& br, size_t d) {
        return d < br.confidences.size() ? std::clamp(br.confidences[d], 0.05f, 1.0f) : 0.75f;
    };
    const auto prev_confidence = [](const DraftCandidateBranch& br, size_t d) {
        return d && d - 1u < br.confidences.size()
            ? std::clamp(br.confidences[d - 1u], 0.12f, 1.0f) : 1.0f;
    };
    // The head predicts cumulative acceptance. Use the same conditional
    // contribution for primary reservation and for every shared prefix.
    const auto primary_step_survival = [&](const DraftCandidateBranch& br, size_t d, float q, float conf) {
        const float cond_conf = d ? std::clamp(conf / prev_confidence(br, d), 0.10f, 0.98f) : conf;
        return std::clamp(0.45f * q + 0.55f * cond_conf, 0.02f, 0.99f);
    };

    // Reserve the primary DSpark prefix without inflating the survival of its forks.
    size_t reserved_depth = 0u;
    if (has_dspark) {
        const size_t limit = std::min<size_t>({cap - 1u, b0.tokens.size(), b0.probs.size()});
        const size_t block = std::min(neural_depth, limit);
        if (adaptive) {
            float b0_surv = 1.0f;
            for (size_t d = 0u; d < block; ++d) {
                // Only a fully reserved first block reaches this boundary.
                // Price the continuation conditional on reaching its anchor.
                // The heap still compares forks by absolute path survival.
                if (b0.chained && d == S16_DSPARK_BLOCK_SIZE) b0_surv = 1.0f;
                const float q = std::clamp(b0.probs[d], 0.01f, 1.0f);
                b0_surv *= primary_step_survival(b0, d, q, confidence_at(b0, d));
                if (!(d < 3u ? q >= 0.05f : q >= 0.18f && b0_surv >= 0.24f)) break;
                ++reserved_depth;
            }
        } else if (tagged_dspark) {
            const size_t prefix = active_slots >= 16u ? 2u : (active_slots >= 8u ? 3u : 4u);
            while (reserved_depth < std::min(prefix, block) && b0.probs[reserved_depth] >= 0.25f)
                ++reserved_depth;
        } else {
            while (reserved_depth < block && b0.probs[reserved_depth] >= 0.03f) ++reserved_depth;
        }
        if (reserved_depth == neural_depth) {
            const size_t extended_limit = std::min<size_t>(cap - (adaptive ? 1u : 2u), limit);
            while (reserved_depth < extended_limit && b0.probs[reserved_depth] >= 0.55f) ++reserved_depth;
        }
    }

    // Reserve the strongest literal continuation even for a single
    // stream. Shared DSpark edges only consume their wire row once.
    size_t repeat_branch = candidates.size(), repeat_depth = 0u;
    for (size_t i = 0u; i < candidates.size(); ++i) {
        const auto& b = candidates[i];
        if (!is_lexical(b) || b.source == Source::kStructuralSam ||
            b.confidences.empty() || b.confidences.front() < 0.93f) continue;
        const size_t limit = std::min<size_t>({cap - 1u, b.tokens.size(),
                                               b.probs.size(), b.confidences.size()});
        size_t depth = 0u;
        while (depth < limit && b.probs[depth] >= 0.28f && b.confidences[depth] >= 0.30f) ++depth;
        size_t shared = 0u;
        while (shared < std::min(depth, reserved_depth) && b.tokens[shared] == b0.tokens[shared]) ++shared;
        const size_t usable = std::min<size_t>(cap - 1u - reserved_depth + shared, depth);
        if (depth >= 5u && usable > repeat_depth) {
            repeat_branch = i;
            repeat_depth = usable;
        }
    }

    struct PendingEdge {
        float    survival;
        bool     reserved;
        uint16_t parent_node_idx;
        uint16_t depth;
        int32_t  token_id;
        float    draft_prob;
        float    confidence;
        size_t   branch_idx;
        size_t   step_idx;

        bool operator<(const PendingEdge& o) const noexcept {
            if (reserved != o.reserved) return !reserved;
            if (survival != o.survival) return survival < o.survival; /* max-heap */
            if (depth != o.depth) return depth > o.depth;             /* shallower first */
            return token_id > o.token_id;                             /* deterministic tie-break */
        }
    };

    std::priority_queue<PendingEdge> pq, fallback;
    auto push_step = [&](size_t b_idx, size_t s_idx, uint16_t parent_node, float parent_surv) {
        const auto& br = candidates[b_idx];
        if (s_idx >= br.tokens.size()) return;
        const float q    = (s_idx < br.probs.size()) ? std::clamp(br.probs[s_idx], 0.01f, 1.0f) : 0.75f;
        const float conf = confidence_at(br, s_idx);
        if (!std::isfinite(q) || !std::isfinite(conf)) return;
        float step_surv;
        if (is_lexical(br)) {
            step_surv = std::clamp(conf, 0.02f, 0.99f);
            const bool strong = br.source != Source::kStructuralSam && !br.confidences.empty() &&
                                br.confidences.front() >= 0.74f;
            if (single && strong && s_idx && s_idx < br.confidences.size()) {
                // Once a literal copy has started its tokens are correlated.
                // Charge the decay once per step, bounded by initial confidence.
                const float decay = conf / std::max(0.05f, br.confidences[s_idx - 1u]);
                step_surv = std::min(br.confidences.front(), decay);
            }
        } else {
            const bool primary_parent = b_idx == 0u ||
                (s_idx < b0.tokens.size() &&
                 std::equal(br.tokens.begin(), br.tokens.begin() + s_idx, b0.tokens.begin()));
            if (primary_parent && br.tokens[s_idx] == b0.tokens[s_idx]) {
                step_surv = primary_step_survival(br, s_idx, q, conf);
            } else if (primary_parent && q <= 0.50f) {
                // Only the first differing token is a runner-up. Rank it by
                // its share of top-2 mass, limiting the lift on diffuse rows.
                // Its parent already accounts for the full greedy prefix.
                if (single && s_idx < b0.probs.size()) {
                    step_surv = q / std::clamp(b0.probs[s_idx] + q, 0.67f, 1.0f);
                } else {
                    step_surv = q * (0.80f + 0.20f * conf);
                }
            } else {
                const float cond_conf = std::clamp(conf / prev_confidence(br, s_idx), 0.10f, 0.95f);
                step_surv = std::clamp(0.50f * q + 0.50f * cond_conf, 0.02f, 0.99f);
            }
        }
        PendingEdge e{};
        e.survival        = parent_surv * step_surv;
        e.reserved        = (b_idx == 0u && s_idx < reserved_depth) ||
                            (b_idx == repeat_branch && s_idx < repeat_depth);
        e.parent_node_idx = parent_node;
        e.depth           = static_cast<uint16_t>(cmd.nodes[parent_node].depth + 1u);
        e.token_id        = br.tokens[s_idx];
        e.draft_prob      = q;
        e.confidence      = conf;
        e.branch_idx      = b_idx;
        e.step_idx        = s_idx;
        pq.push(e);
    };

    for (size_t b = 0u; b < candidates.size(); ++b) {
        push_step(b, 0u, 0u, 1.0f);
    }

    bool filling = false;
    uint32_t goal = cap;
    while (cmd.num_nodes < goal) {
        if (pq.empty()) {
            if (filling || fallback.empty() || cmd.num_nodes <= 1u) break;
            // Freeze the next pre-warmed width before reconsidering rejected
            // edges. Their children still go through the same prefix merge.
            const uint32_t bucket = std::max(4u, (cmd.num_nodes + 1u) & ~1u);
            goal = std::min(bucket, cap);
            if (cmd.num_nodes >= goal) break;
            pq.swap(fallback);
            filling = true;
        }
        const PendingEdge top = pq.top();
        pq.pop();

        /* Check if an identical child (parent_node_idx, token_id) was already admitted */
        int32_t existing_idx = -1;
        bool has_sibling = false;
        for (uint16_t i = 1u; i < cmd.num_nodes; ++i) {
            if (cmd.nodes[i].parent_idx != static_cast<int16_t>(top.parent_node_idx)) continue;
            if (cmd.nodes[i].token_id == top.token_id) {
                existing_idx = static_cast<int32_t>(i);
                break;
            }
            has_sibling = true;
        }
        if (existing_idx >= 0) {
            // Share the wire node but retain each proposal's own path estimate.
            push_step(top.branch_idx, top.step_idx + 1u,
                      static_cast<uint16_t>(existing_idx), top.survival);
            continue;
        }

        // Charge the runner-up probability only at divergence. Once a fork
        // has its own path, its cumulative survival prices each continuation.
        if (!top.reserved) {
            // A leaf copy beyond the reserved prefix can fill an unused
            // bucket row, but must never displace a qualifying fork.
            const bool leaf_copy = has_dspark && top.branch_idx == 0u && top.step_idx >= neural_depth;
            if (filling) {
                if (top.draft_prob < 0.03f) continue;
            } else if (adaptive) {
                const float hurdle = is_lexical(candidates[top.branch_idx])
                    ? (has_sibling ? 0.20f : 0.22f)
                    : cost_model.admission_survival_hurdle(cmd.num_nodes, active_slots);
                const bool admit = (!has_sibling || top.draft_prob >= 0.14f) && top.survival >= hurdle;
                if (!admit || leaf_copy) {
                    if (top.draft_prob >= 0.03f) fallback.push(top);
                    continue;
                }
            } else if (leaf_copy) {
                continue;
            } else if (single) {
                if (has_sibling ? top.draft_prob < 0.10f : top.survival < 0.08f) continue;
            } else if (!cost_model.should_admit_candidate(top.survival, cmd.num_nodes, cap, active_slots)) {
                continue;
            }
        }

        const uint16_t my_idx = cmd.num_nodes++;
        cmd.nodes[my_idx].token_id   = top.token_id;
        cmd.nodes[my_idx].parent_idx = static_cast<int16_t>(top.parent_node_idx);
        cmd.nodes[my_idx].depth      = top.depth;
        cmd.nodes[my_idx].draft_prob = top.draft_prob;
        cmd.nodes[my_idx].confidence = top.confidence;

        push_step(top.branch_idx, top.step_idx + 1u, my_idx, top.survival);
    }

    /* Normalize sibling draft_prob sums <= 1.0 at multi-branch fork parents for lossless OT/BlockVerify */
    for (uint16_t p = 0u; p < cmd.num_nodes; ++p) {
        double sum_q = 0.0;
        uint32_t child_cnt = 0u;
        for (uint16_t c = p + 1u; c < cmd.num_nodes; ++c) {
            if (cmd.nodes[c].parent_idx == static_cast<int16_t>(p)) {
                sum_q += cmd.nodes[c].draft_prob;
                ++child_cnt;
            }
        }
        if (child_cnt > 1u && sum_q > 1.0) {
            const float inv = static_cast<float>(0.9999 / sum_q);
            for (uint16_t c = p + 1u; c < cmd.num_nodes; ++c) {
                if (cmd.nodes[c].parent_idx == static_cast<int16_t>(p)) {
                    cmd.nodes[c].draft_prob *= inv;
                }
            }
        }
    }

    return cmd;
}

} // namespace s16
