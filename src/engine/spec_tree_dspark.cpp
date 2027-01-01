#include "s16_spec_planner.hpp"

#include <algorithm>
#include <cmath>
#include <cstring>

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
    int32_t* tokens, float* confidence, bool* strong_exact) const noexcept
{
    if (strong_exact) *strong_exact = false;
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
    if (strong_exact) *strong_exact = strong;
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
    std::vector<DraftCandidateBranch>& out_branches,
    uint32_t proposal_offset, const WireDsparkDraft* sampling)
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
    // into one W1 reduction and one top-2 gather with softmax statistics.
    const WireDsparkDraft draft = sampling ? *sampling :
        WireDsparkDraft{0u, anchor_pos, anchor_token_id, B, proposal_offset};
    const bool distributed = fabric && W > 1u;
    const uint32_t ranks = distributed ? W : 1u;
    const uint32_t capacity = std::min(B, kDsparkMaxTransitionsPerSlot);
    std::vector<float> local_w1(capacity * MR), w1(capacity * MR);
    std::vector<float> logits(static_cast<size_t>(capacity) * V_loc);
    std::vector<DsparkInlineTop2Pkt> local_top(capacity), all_top(capacity * ranks);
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
            float mx = -INFINITY;
            for (uint32_t v = 0; v < V_loc; ++v) {
                row[v] += base[v];
                mx = std::max(mx, row[v]);
            }
            Top2Pair best{};
            const auto pos = static_cast<uint64_t>(anchor_pos) + active[t].row;
            double sum = 0.0;
            for (uint32_t v = 0; v < V_loc; ++v) {
                const float scored = dspark_rank_logit(draft, pos, V_off + v, row[v], mx);
                update_top2(best, static_cast<int32_t>(V_off + v), scored);
                sum += std::exp(static_cast<double>(row[v] - mx));
            }

            const float* h = h_block.data() + static_cast<size_t>(active[t].row) * H;
            float logit = shard.conf_proj_bias.to_float();
            for (uint32_t i = 0; i < H; ++i) logit += h[i] * shard.conf_proj_weight[i].to_float();
            for (uint32_t m = 0; m < MR; ++m) logit += mvec[m] * shard.conf_proj_weight[H + m].to_float();
            local_top[t] = {best.id0, best.id1, best.val0, best.val1,
                std::isfinite(best.val0) ? row[best.id0 - V_off] : -INFINITY,
                std::isfinite(best.val1) ? row[best.id1 - V_off] : -INFINITY,
                mx, static_cast<float>(sum), 1.0f / (1.0f + std::exp(-logit))};
        }
        if (distributed && !fabric->pair_ag16(
                inout_rdma_seq++, local_top.data(), n * sizeof(DsparkInlineTop2Pkt), all_top.data()))
            return false;
        const auto* packets = distributed ? all_top.data() : local_top.data();
        for (uint32_t t = 0; t < n; ++t)
            if (!dspark_merge_markov(packets, n, t, ranks, scores[t])) return false;
        return true;
    };
    if (!dspark_batch_rollout(&draft, 1u, &out_branches, evaluate, true, cfg.vocab_size)) {
        out_branches.clear();
    }
}

bool plan_dspark_continuation(const WireDsparkDraft& first, const DraftCandidateBranch& primary,
                              uint32_t tree_cap, WireDsparkDraft& next, uint32_t active_slots,
                              uint32_t max_blocks, const TreeCostV2& cost, float draft_ms) noexcept {
    constexpr uint32_t B = S16_DSPARK_BLOCK_SIZE;
    const uint32_t depth = primary.chained ? 2u * B : B;
    if (active_slots != 1u || max_blocks <= depth / B || tree_cap < 1u + depth + B ||
        first.proposal_offset || first.depth != B || first.anchor_pos < 0 ||
        static_cast<uint32_t>(first.anchor_pos) > INT32_MAX - depth - B ||
        primary.source != DraftCandidateBranch::Source::kDSpark || primary.tokens.size() < depth ||
        primary.lexical_start_idx < depth || primary.tokens.size() >= depth + 6u ||
        primary.probs.size() != primary.tokens.size() ||
        primary.confidences.size() != primary.tokens.size()) return false;

    const float q_last = primary.probs[depth - 1u];
    const float conf_last = primary.confidences[depth - 1u];
    if (q_last < 0.45f || conf_last < 0.50f) return false;

    // Forecast the next seven conditional survivals from the latest
    // complete block. Credit them only after reaching its final token.
    const auto mode = dspark_conf_mode();
    double survival = 1.0, expected = 1.0, conditional = 1.0, next_yield = 0.0;
    for (uint32_t d = 0u; d < depth; ++d) {
        const float q = primary.probs[d], conf = primary.confidences[d];
        if (!(q >= 0.0f && q <= 1.0f && conf >= 0.0f && conf <= 1.0f) || primary.tokens[d] < 0)
            return false;
        const float step = dspark_primary_step(q, conf, d ? primary.confidences[d - 1u] : 1.0f, !d, mode);
        survival *= step;
        expected += survival;
        if (d >= depth - B) {
            conditional *= step;
            next_yield += conditional;
        }
    }
    if (survival < 0.25) return false;
    // Compare the marginal yield to the current rate. Charge a full
    // rollout even when the added verification rows are cheap. Ties stop.
    const double current_ms = cost.predicted_step_ms(1u + depth);
    const double extra_ms = cost.predicted_step_ms(1u + depth + B) - current_ms
                          + cost.predicted_continuation_ms();
    if (!(survival * next_yield * (current_ms + std::max(0.0f, draft_ms)) > expected * extra_ms))
        return false;

    next = first;
    next.anchor_pos += static_cast<int32_t>(depth);
    next.anchor_token = primary.tokens[depth - 1u];
    next.proposal_offset = depth;
    return true;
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
    const std::vector<DraftCandidateBranch>& candidates,
    float* node_survival, float draft_ms)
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

    if (node_survival) node_survival[0] = 1.0f;
    if (max_tree_nodes <= 1u || candidates.empty()) {
        return cmd;
    }

    using Source = DraftCandidateBranch::Source;
    const bool shared_budget = active_slots > 1u && node_survival;
    const uint32_t cap = std::min(max_tree_nodes, kMaxWireTreeNodes);
    const auto mode = dspark_conf_mode();

    // Index zero doubles as the root and the end of each child list.
    // Keep trie indices separate from wire indices until the winning width
    // is known. In particular, branches beyond the cap still compete for mass.
    struct Node {
        WireTreeNode wire;
        uint32_t parent, child = 0u, sibling = 0u;
        double probability; // conditional on insertion, absolute after normalization
        uint32_t next = 0u;
        int16_t wire_index = 0;
        float reported = 1.0f;
    };
    std::vector<Node> trie;
    size_t capacity = 1u;
    for (const auto& br : candidates) capacity += std::min<size_t>(br.tokens.size(), cap - 1u);
    trie.reserve(capacity);
    trie.push_back({cmd.nodes[0], 0u, 0u, 0u, 1.0});
    for (const auto& br : candidates) {
        const bool copy = br.source == Source::kSam || br.source == Source::kPromptLookup ||
                          br.source == Source::kStructuralSam;
        const size_t lexical = copy ? 0u : br.lexical_start_idx;
        const bool strong = br.source != Source::kStructuralSam && lexical < br.confidences.size() &&
                            br.confidences[lexical] >= 0.74f;
        uint32_t parent = 0u;
        for (size_t d = 0u; d < br.tokens.size() && d + 1u < cap; ++d) {
            const int32_t token = br.tokens[d];
            const float q = d < br.probs.size() ? br.probs[d] : 0.75f;
            const float conf = d < br.confidences.size() ? br.confidences[d] : 0.75f;
            if (token < 0 || !(q >= 0.0f && q <= 1.0f && conf >= 0.0f && conf <= 1.0f)) break;

            float step;
            if (d >= lexical) {
                // Only compare adjacent copy scores within the same literal run.
                step = strong && d > lexical && d < br.confidences.size()
                     ? std::min(0.99f, conf / std::max(0.05f, br.confidences[d - 1u]))
                     : std::clamp(conf, 0.02f, 0.99f);
            } else if (d == br.runner_up_idx) {
                // The head at this fork describes the primary token. The
                // runner-up has its own softmax mass, then fresh head scores.
                step = q;
            } else {
                const float prev = d && d <= br.confidences.size() ? br.confidences[d - 1u] : 1.0f;
                step = dspark_primary_step(q, conf, prev, !d, mode);
            }

            uint32_t u = trie[parent].child;
            while (u && trie[u].wire.token_id != token) u = trie[u].sibling;
            if (!u) {
                u = static_cast<uint32_t>(trie.size());
                trie.push_back({{token, -1, static_cast<uint16_t>(d + 1u), q, conf},
                                parent, 0u, trie[parent].child, step});
                trie[parent].child = u;
            } else if (step > trie[u].probability ||
                       (step == trie[u].probability && q > trie[u].wire.draft_prob)) {
                // A duplicate edge is one event. Keep the strongest estimate
                // and propagate it to ALL descendants of the merged prefix.
                trie[u].probability = step;
                trie[u].wire.draft_prob = q;
                trie[u].wire.confidence = conf;
            }
            parent = u;
        }
    }

    // Parents precede children. Normalize modeled acceptance and wire q
    // independently over the complete set of distinct siblings, before pruning.
    // Round down at the FP32 interface so rounding cannot create extra mass.
    const auto bounded_float = [](double p) {
        const float x = static_cast<float>(p);
        return x > p ? std::nextafter(x, 0.0f) : x;
    };
    for (auto& parent : trie) {
        double mass = 0.0, sum_q = 0.0;
        for (uint32_t u = parent.child; u; u = trie[u].sibling) {
            mass += trie[u].probability;
            sum_q += trie[u].wire.draft_prob;
        }
        const double scale = 1.0 / std::max(1.0, mass);
        for (uint32_t u = parent.child; u; u = trie[u].sibling) {
            auto& node = trie[u];
            const double step = node.probability * scale;
            node.probability = parent.probability * step;
            if (node_survival) node.reported = bounded_float(parent.reported * step);
            if (sum_q > 1.0) node.wire.draft_prob = bounded_float(node.wire.draft_prob / sum_q);
        }
    }

    // Exact tree DP. F_u(k) is the best gain for k nodes rooted at u.
    // F_u(1) = P(u). Since P(child) <= P(u), the remaining marginal gains
    // are the sorted merge of the children's non-increasing gain lists.
    // Thus every prefix realizes F_u(k), without a quadratic knapsack table.
    // Merge bottom-up in place, using next to retain the maximizing nodes.
    const auto better = [&](uint32_t a, uint32_t b) {
        const auto& x = trie[a];
        const auto& y = trie[b];
        if (x.probability != y.probability) return x.probability > y.probability;
        if (x.wire.depth != y.wire.depth) return x.wire.depth < y.wire.depth;
        if (x.wire.token_id != y.wire.token_id) return x.wire.token_id < y.wire.token_id;
        return a < b;
    };
    for (uint32_t u = static_cast<uint32_t>(trie.size()) - 1u; u; --u) {
        auto* tail = &trie[trie[u].parent].next;
        uint32_t a = *tail, b = u;
        for (uint32_t k = 1u; k < cap && a && b; ++k) {
            auto& winner = better(a, b) ? a : b;
            *tail = winner;
            tail = &trie[winner].next;
            winner = *tail;
        }
        *tail = a && b ? 0u : (a ? a : b); // both nonempty only at the cap
    }

    uint32_t keep = cap;
    if (!shared_budget) {
        const double draft = std::max(0.0f, draft_ms);
        double expected = 1.0;
        double best = expected / (cost_model.predicted_step_ms(1u) + draft);
        keep = 1u;
        uint32_t size = 1u;
        for (uint32_t u = trie[0].next; u && size < cap; u = trie[u].next) {
            expected += trie[u].probability;
            const double rate = expected / (cost_model.predicted_step_ms(++size) + draft);
            if (rate > best) {
                best = rate;
                keep = size;
            }
        }
    }
    for (uint32_t u = trie[0].next; u && cmd.num_nodes < keep; u = trie[u].next) {
        auto& node = trie[u];
        node.wire_index = static_cast<int16_t>(cmd.num_nodes);
        node.wire.parent_idx = trie[node.parent].wire_index;
        if (node_survival) node_survival[cmd.num_nodes] = node.reported;
        cmd.nodes[cmd.num_nodes++] = node.wire;
    }
    return cmd;
}

} // namespace s16
