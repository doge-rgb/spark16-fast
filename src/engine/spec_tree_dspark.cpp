#include "s16_spec_planner.hpp"

#include <algorithm>
#include <cmath>
#include <cstring>
#include <queue>

#include "s16_cpu_ref.hpp"
#include "s16_rdma.hpp"

namespace s16 {

namespace {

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
    if (seq_.size() >= 32768u) {
        const std::vector<int32_t> tail(seq_.end() - 8192, seq_.end());
        reset();
        for (int32_t t : tail) extend_token(t);
    }
    const int32_t pos  = static_cast<int32_t>(seq_.size());
    const int32_t skel = skeleton_encode(token_id, pos);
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
            states_.push_back(cl);
            while (p >= 0 && states_[static_cast<size_t>(p)].find_next(skel) == q) {
                states_[static_cast<size_t>(p)].set_next(skel, clone);
                p = states_[static_cast<size_t>(p)].link;
            }
            states_[static_cast<size_t>(q)].link   = clone;
            states_[static_cast<size_t>(cur)].link = clone;
        }
    }

    /* Propagate most recent occurrence end_pos up suffix links for continuation lookup */
    int32_t u = states_[static_cast<size_t>(cur)].link;
    while (u > 0 && states_[static_cast<size_t>(u)].end_pos < pos - 1) {
        break; /* older occurrences preserved so we don't point to the very end of seq_! */
    }
    last_state_ = cur;
}

void SkeletonSamIndex::extend_span(const int32_t* tokens, size_t count) {
    for (size_t i = 0u; i < count; ++i) {
        extend_token(tokens[i]);
    }
}

uint32_t SkeletonSamIndex::propose_continuation(
    const int32_t* tail_tokens,
    size_t tail_len,
    uint32_t max_draft,
    int32_t* out_tokens,
    float* out_confidences,
    uint32_t* out_matched_suffix_len) const
{
    if (out_matched_suffix_len) *out_matched_suffix_len = 0u;
    if (!tail_tokens || tail_len == 0u || max_draft == 0u || seq_.size() < 4u) {
        return 0u;
    }

    /* Build local Baker skeleton sequence on the query tail */
    const size_t win = std::min<size_t>(tail_len, 16u);
    const int32_t* sub = tail_tokens + (tail_len - win);
    std::unordered_map<int32_t, int32_t> loc_occ;
    std::vector<int32_t> skel_q(win);
    for (size_t i = 0u; i < win; ++i) {
        const int32_t t = sub[i];
        if (t < 128 || t >= S16_TOK_BOS) {
            skel_q[i] = t;
        } else {
            const auto it = loc_occ.find(t);
            if (it == loc_occ.end()) {
                skel_q[i] = -1;
            } else {
                const int32_t d = static_cast<int32_t>(i) - it->second;
                skel_q[i] = (d <= 64) ? (-100 - d) : t;
            }
            loc_occ[t] = static_cast<int32_t>(i);
        }
    }

    /* Try longest suffix s .. win-1 that transitions to a state with end_pos + 1 < seq_.size() */
    int32_t best_end_pos = -1;
    uint32_t best_len    = 0u;
    for (size_t start = 0u; start + 2u <= win; ++start) {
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

    if (best_end_pos < 0 || best_len < 2u) {
        return 0u;
    }
    if (out_matched_suffix_len) *out_matched_suffix_len = best_len;

    uint32_t emitted = 0u;
    size_t cur = static_cast<size_t>(best_end_pos + 1);
    float conf = std::min<float>(0.90f, 0.55f + 0.06f * static_cast<float>(best_len));
    while (emitted < max_draft && cur < seq_.size()) {
        out_tokens[emitted]      = seq_[cur];
        out_confidences[emitted] = conf;
        conf *= 0.85f;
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

    /* 4. BF16 VanillaMarkov(512) + confidence_head [1, H + MR] Y-Tree Rollout:
     *    Uses tiny inline top-2 (id, logit) gather across ranks (32B BlueFlame inline vs 2.6MB!) */
    auto gather_global_top2 = [&](const float* local_logits_v, Top2Pair& out_global, float& out_p0, float& out_p1) {
        Top2Pair loc{};
        double local_exp_sum = 0.0;
        float loc_max = -std::numeric_limits<float>::infinity();
        for (uint32_t v = 0u; v < V_loc; ++v) {
            const float lv = local_logits_v[v];
            if (lv > loc_max) loc_max = lv;
            update_top2(loc, static_cast<int32_t>(V_off + v), lv);
        }

        struct InlineTop2Packet {
            int32_t id0;
            float   val0;
            int32_t id1;
            float   val1;
        };
        static_assert(sizeof(InlineTop2Packet) == 16);

        InlineTop2Packet my_pkt{loc.id0, loc.val0, loc.id1, loc.val1};
        std::vector<InlineTop2Packet> all_pkts(W, my_pkt);
        if (fabric && W > 1u) {
            fabric->pair_ag16(inout_rdma_seq++, &my_pkt, sizeof(InlineTop2Packet), all_pkts.data());
        }
        out_global = Top2Pair{};
        for (uint32_t r = 0u; r < W; ++r) {
            update_top2(out_global, all_pkts[r].id0, all_pkts[r].val0);
            update_top2(out_global, all_pkts[r].id1, all_pkts[r].val1);
        }

        /* Exact global softmax normalization for q(y_top0) and q(y_top1) */
        for (uint32_t v = 0u; v < V_loc; ++v) {
            local_exp_sum += std::exp(static_cast<double>(local_logits_v[v] - out_global.val0));
        }
        std::vector<float> sum_vec = {static_cast<float>(local_exp_sum)};
        reduce_all_f32(fabric, W, inout_rdma_seq, sum_vec);
        const float z = std::max<float>(1.0f, sum_vec[0]);
        out_p0 = 1.0f / z;
        out_p1 = std::exp(out_global.val1 - out_global.val0) / z;
    };

    auto lookup_markov_w1 = [&](int32_t prev_tok, std::vector<float>& out_mvec) {
        out_mvec.assign(MR, 0.0f);
        if (prev_tok >= static_cast<int32_t>(V_off) &&
            prev_tok < static_cast<int32_t>(V_off + V_loc)) {
            const size_t loc_v = static_cast<size_t>(prev_tok - static_cast<int32_t>(V_off));
            const bf16_t* row = shard.markov_w1_vocab.data() + loc_v * MR;
            for (uint32_t m = 0u; m < MR; ++m) out_mvec[m] = row[m].to_float();
        }
        reduce_all_f32(fabric, W, inout_rdma_seq, out_mvec);
    };

    auto eval_confidence = [&](uint32_t step_s, const std::vector<float>& mvec) -> float {
        const float* h_s = h_block.data() + static_cast<size_t>(step_s) * H;
        float logit = shard.conf_proj_bias.to_float();
        for (uint32_t i = 0u; i < H; ++i) {
            logit += h_s[i] * shard.conf_proj_weight[i].to_float();
        }
        for (uint32_t m = 0u; m < MR; ++m) {
            logit += mvec[m] * shard.conf_proj_weight[H + m].to_float();
        }
        return 1.0f / (1.0f + std::exp(-logit));
    };

    // sample_from_anchor selects the first draft row. The transition
    // and confidence head both use the anchor embedding on that row.
    std::vector<float> mvec(MR), combined_logits(V_loc);
    auto transition = [&](uint32_t s, int32_t prev_tok) {
        lookup_markov_w1(prev_tok, mvec);
        const float* base_s = base_logits.data() + static_cast<size_t>(s) * V_loc;
        for (uint32_t v = 0u; v < V_loc; ++v) {
            const bf16_t* w2_row = shard.markov_w2_vocab.data() + static_cast<size_t>(v) * MR;
            float m_dot = 0.0f;
            for (uint32_t m = 0u; m < MR; ++m) m_dot += mvec[m] * w2_row[m].to_float();
            combined_logits[v] = base_s[v] + m_dot;
        }
    };
    Top2Pair root_top2{};
    float root_p0 = 0.7f, root_p1 = 0.15f;
    transition(0u, anchor_token_id);
    gather_global_top2(combined_logits.data(), root_top2, root_p0, root_p1);
    const float conf0 = eval_confidence(0u, mvec);

    /* Primary greedy Markov chain (Branch 0) + Secondary Step-0 fork Markov chain (Branch 1)
     * + Step-1 fork Markov chain (Branch 2) -> rich Y-tree candidates! */
    DraftCandidateBranch br_main{};
    br_main.tokens.push_back(root_top2.id0);
    br_main.probs.push_back(root_p0);
    br_main.confidences.push_back(conf0);

    DraftCandidateBranch br_alt0{};
    br_alt0.tokens.push_back(root_top2.id1);
    br_alt0.probs.push_back(root_p1);
    br_alt0.confidences.push_back(conf0 * 0.65f);

    DraftCandidateBranch br_alt1{};
    bool has_alt1 = false;

    int32_t cur_main = root_top2.id0;

    for (uint32_t s = 1u; s < B; ++s) {
        transition(s, cur_main);
        Top2Pair step_top2{};
        float p0 = 0.0f, p1 = 0.0f;
        gather_global_top2(combined_logits.data(), step_top2, p0, p1);
        const float conf_s = eval_confidence(s, mvec);

        if (s == 1u) {
            br_alt1.tokens      = {root_top2.id0, step_top2.id1};
            br_alt1.probs       = {root_p0, p1};
            br_alt1.confidences = {conf0, conf_s * 0.70f};
            has_alt1 = true;
        }
        br_main.tokens.push_back(step_top2.id0);
        br_main.probs.push_back(p0);
        br_main.confidences.push_back(conf_s);
        cur_main = step_top2.id0;
    }

    /* Extend alt0 by 2 Markov steps so fork 0 has meaningful depth */
    int32_t cur_alt = root_top2.id1;
    for (uint32_t s = 1u; s < std::min<uint32_t>(B, 3u); ++s) {
        transition(s, cur_alt);
        Top2Pair step_top2{};
        float p0 = 0.0f, p1 = 0.0f;
        gather_global_top2(combined_logits.data(), step_top2, p0, p1);
        const float conf_s = eval_confidence(s, mvec) * 0.65f;
        br_alt0.tokens.push_back(step_top2.id0);
        br_alt0.probs.push_back(p0);
        br_alt0.confidences.push_back(conf_s);
        cur_alt = step_top2.id0;
    }

    out_branches.push_back(std::move(br_main));
    out_branches.push_back(std::move(br_alt0));
    if (has_alt1) {
        out_branches.push_back(std::move(br_alt1));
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

    const uint32_t cap = std::clamp<uint32_t>(max_tree_nodes, 1u, kMaxWireTreeNodes);
    if (cap == 1u || candidates.empty()) {
        return cmd;
    }

    /* Priority queue best-first expansion sorted by cumulative survival probability S(u)
     * Guarantees topological parent_idx < child_idx ordering AND deduplicates shared prefixes! */
    struct PendingEdge {
        float    survival;
        uint16_t parent_node_idx;
        uint16_t depth;
        int32_t  token_id;
        float    draft_prob;
        float    confidence;
        size_t   branch_idx;
        size_t   step_idx;

        bool operator<(const PendingEdge& o) const noexcept {
            if (survival != o.survival) return survival < o.survival; /* max-heap */
            if (depth != o.depth) return depth > o.depth;             /* shallower first */
            return token_id > o.token_id;                             /* deterministic tie-break */
        }
    };

    std::priority_queue<PendingEdge> pq;
    auto push_step = [&](size_t b_idx, size_t s_idx, uint16_t parent_node, float parent_surv) {
        const auto& br = candidates[b_idx];
        if (s_idx >= br.tokens.size()) return;
        const float q    = (s_idx < br.probs.size()) ? std::clamp(br.probs[s_idx], 0.01f, 1.0f) : 0.75f;
        const float conf = (s_idx < br.confidences.size()) ? std::clamp(br.confidences[s_idx], 0.05f, 1.0f) : 0.75f;
        /* Calibrated survival blends proposal mass q and learned confidence_head score */
        const float step_surv = std::clamp(0.45f * q + 0.55f * conf, 0.02f, 0.99f);
        PendingEdge e{};
        e.survival        = parent_surv * step_surv;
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

    while (!pq.empty() && cmd.num_nodes < cap) {
        const PendingEdge top = pq.top();
        pq.pop();

        /* Check if an identical child (parent_node_idx, token_id) was already admitted */
        int32_t existing_idx = -1;
        for (uint16_t i = 1u; i < cmd.num_nodes; ++i) {
            if (cmd.nodes[i].parent_idx == static_cast<int16_t>(top.parent_node_idx) &&
                cmd.nodes[i].token_id == top.token_id) {
                existing_idx = static_cast<int32_t>(i);
                break;
            }
        }
        if (existing_idx >= 0) {
            const float merged_surv =
                std::max(top.survival, cmd.nodes[existing_idx].confidence * 0.9f);
            push_step(top.branch_idx, top.step_idx + 1u,
                      static_cast<uint16_t>(existing_idx), merged_surv);
            continue;
        }

        /* Always admit at least 1 draft candidate if cap >= 2; thereafter enforce TreeCostV2 hurdle */
        if (cmd.num_nodes >= 2u &&
            !cost_model.should_admit_candidate(top.survival, cmd.num_nodes, cap, active_slots)) {
            continue;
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
        float sum_q = 0.0f;
        uint32_t child_cnt = 0u;
        for (uint16_t c = p + 1u; c < cmd.num_nodes; ++c) {
            if (cmd.nodes[c].parent_idx == static_cast<int16_t>(p)) {
                sum_q += cmd.nodes[c].draft_prob;
                ++child_cnt;
            }
        }
        if (child_cnt > 1u && sum_q > 1.0f) {
            const float inv = 0.9999f / sum_q;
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
