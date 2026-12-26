#include "s16_pack_loader.hpp"

#include <algorithm>
#include <array>
#include <cmath>
#include <cstddef>
#include <cstdint>
#include <cstring>
#include <limits>
#include <string>
#include <utility>
#include <vector>

namespace s16::cpu_ref {

/* ============================================================================
 * 7. Lossless Single-Pass Speculative Tree Verifiers & Companion DSpark Ref
 * ============================================================================ */

namespace {

constexpr uint32_t kPhiloxDomainGumbel   = 0x53313647u; /* "S16G" */
constexpr uint32_t kPhiloxDomainUniform  = 0x42565531u; /* "BVU1" */
constexpr uint32_t kPhiloxDomainBlockU   = 0x424C4B55u; /* "BLKU" */
constexpr uint32_t kPhiloxDomainResidual = 0x42565231u; /* "BVR1" */

inline uint64_t splitmix64_mix(uint64_t x) noexcept {
    x += 0x9E3779B97F4A7C15ULL;
    x = (x ^ (x >> 30u)) * 0xBF58476D1CE4E5B9ULL;
    x = (x ^ (x >> 27u)) * 0x94D049BB133111EBULL;
    return x ^ (x >> 31u);
}

inline uint64_t derive_philox_step_seed(uint64_t philox_seed, uint64_t philox_step) noexcept {
    return splitmix64_mix(philox_seed) ^
           splitmix64_mix(philox_step ^ 0xD1B54A32D192ED03ULL);
}

/* Exact 10-round Philox4x32-10 returning strictly open (0, 1) FP64 uniform */
inline double philox4x32_uniform_f64(
    uint64_t seed,
    uint64_t pos,
    uint32_t id,
    uint32_t domain) noexcept
{
    uint32_t k0 = static_cast<uint32_t>(seed);
    uint32_t k1 = static_cast<uint32_t>(seed >> 32u);
    uint32_t c0 = id;
    uint32_t c1 = static_cast<uint32_t>(pos);
    uint32_t c2 = static_cast<uint32_t>(pos >> 32u);
    uint32_t c3 = domain;

    for (int r = 0; r < 10; ++r) {
        const uint64_t p0  = static_cast<uint64_t>(0xD2511F53u) * c0;
        const uint64_t p1  = static_cast<uint64_t>(0xCD9E8D57u) * c2;
        const uint32_t hi0 = static_cast<uint32_t>(p0 >> 32u);
        const uint32_t lo0 = static_cast<uint32_t>(p0);
        const uint32_t hi1 = static_cast<uint32_t>(p1 >> 32u);
        const uint32_t lo1 = static_cast<uint32_t>(p1);
        c0 = hi1 ^ c1 ^ k0;
        c1 = lo1;
        c2 = hi0 ^ c3 ^ k1;
        c3 = lo0;
        k0 += 0x9E3779B9u;
        k1 += 0xBB67AE85u;
    }
    const uint64_t bits52 =
        ((static_cast<uint64_t>(c0) << 20u) ^ (c1 & 0xFFFFFu)) & ((1ULL << 52u) - 1ULL);
    return (static_cast<double>(bits52) + 0.5) * (1.0 / 4503599627370496.0);
}

inline int32_t argmax_f32_row(const float* logits, uint32_t V) noexcept {
    int32_t best_id = 0;
    float best_v    = -std::numeric_limits<float>::infinity();
    for (uint32_t v = 0u; v < V; ++v) {
        if (logits[v] > best_v) {
            best_v  = logits[v];
            best_id = static_cast<int32_t>(v);
        }
    }
    return best_id;
}

inline double build_target_prob_dist(
    const float* logits,
    uint32_t V,
    float temperature,
    float top_p,
    double* out_probs,
    uint32_t* order_scratch) noexcept
{
    const double inv_t = 1.0 / static_cast<double>(temperature);
    double max_l = -std::numeric_limits<double>::infinity();
    for (uint32_t v = 0u; v < V; ++v) {
        if (std::isfinite(logits[v])) {
            const double sv = static_cast<double>(logits[v]) * inv_t;
            if (sv > max_l) max_l = sv;
        }
    }
    if (!std::isfinite(max_l)) {
        std::fill(out_probs, out_probs + V, 0.0);
        out_probs[0] = 1.0;
        return 1.0;
    }

    double sum_e = 0.0;
    for (uint32_t v = 0u; v < V; ++v) {
        if (std::isfinite(logits[v])) {
            const double ev = std::exp(static_cast<double>(logits[v]) * inv_t - max_l);
            out_probs[v] = ev;
            sum_e += ev;
        } else {
            out_probs[v] = 0.0;
        }
    }
    if (!(sum_e > 0.0)) {
        std::fill(out_probs, out_probs + V, 0.0);
        out_probs[0] = 1.0;
        return 1.0;
    }

    const double inv_s = 1.0 / sum_e;
    double norm_sum = 0.0;
    for (uint32_t v = 0u; v < V; ++v) {
        out_probs[v] *= inv_s;
        norm_sum += out_probs[v];
    }

    if (top_p > 0.0f && top_p < 1.0f) {
        for (uint32_t v = 0u; v < V; ++v) order_scratch[v] = v;
        std::sort(order_scratch, order_scratch + V, [&](uint32_t a, uint32_t b) {
            if (out_probs[a] != out_probs[b]) return out_probs[a] > out_probs[b];
            return a < b;
        });
        double cum = 0.0;
        uint32_t keep = 0u;
        for (; keep < V; ++keep) {
            cum += out_probs[order_scratch[keep]];
            if (cum >= static_cast<double>(top_p)) {
                ++keep;
                break;
            }
        }
        if (keep == 0u) keep = 1u;
        for (uint32_t i = keep; i < V; ++i) {
            out_probs[order_scratch[i]] = 0.0;
        }
        double kept_sum = 0.0;
        for (uint32_t i = 0u; i < keep; ++i) kept_sum += out_probs[order_scratch[i]];
        norm_sum = 0.0;
        if (kept_sum > 0.0) {
            const double inv_kept = 1.0 / kept_sum;
            for (uint32_t i = 0u; i < keep; ++i) {
                out_probs[order_scratch[i]] *= inv_kept;
                norm_sum += out_probs[order_scratch[i]];
            }
        } else {
            out_probs[order_scratch[0]] = 1.0;
            norm_sum = 1.0;
        }
    }
    return norm_sum;
}

/* Exact Gumbel-Max / Exponential-Race categorical sampler:
 * argmax_{v: p_v > 0} [ln(p_v) - ln(-ln(U_v))] == argmax_{v: p_v > 0} [p_v / (-ln(U_v))] */
inline int32_t sample_gumbel_max_dist(
    const double* probs,
    uint32_t V,
    uint64_t seed,
    uint64_t pos,
    uint32_t domain) noexcept
{
    int32_t best_v = 0;
    double best_sc = -1.0;
    for (uint32_t v = 0u; v < V; ++v) {
        const double pv = probs[v];
        if (pv <= 0.0) continue;
        const double u  = philox4x32_uniform_f64(seed, pos, v, domain);
        const double sc = pv / (-std::log(u));
        if (sc > best_sc) {
            best_sc = sc;
            best_v  = static_cast<int32_t>(v);
        }
    }
    return best_v;
}

} // namespace

TreeVerifyOutcome verify_speculative_tree_ref(
    const WireTreeCmd& tree_cmd,
    const float* target_logits_f32,
    uint32_t vocab_size) noexcept
{
    TreeVerifyOutcome out{};
    if (!target_logits_f32 || vocab_size == 0u || !tree_cmd.validate_topology()) {
        return out;
    }

    const uint16_t W    = tree_cmd.num_nodes;
    const auto mode     = static_cast<SpecVerifyMode>(tree_cmd.verify_mode);
    const bool is_greedy =
        (mode == SpecVerifyMode::kGreedy) ||
        !std::isfinite(tree_cmd.temperature) ||
        (tree_cmd.temperature <= 0.0f);

    uint16_t cur_node  = 0u;
    int32_t  bonus_tok = 0;

    /* Fast zero-malloc stack scratch for V <= 64, single allocation fallback for V > 64 */
    constexpr uint32_t kStackVocab = 64u;
    double   probs_stk[kStackVocab]{};
    double   resid_stk[kStackVocab]{};
    uint32_t order_stk[kStackVocab]{};
    std::vector<double>   probs_heap;
    std::vector<double>   resid_heap;
    std::vector<uint32_t> order_heap;
    if (!is_greedy && vocab_size > kStackVocab) {
        probs_heap.resize(vocab_size);
        order_heap.resize(vocab_size);
        if (mode != SpecVerifyMode::kSharedGumbel) {
            resid_heap.resize(vocab_size);
        }
    }
    double*   probs    = (vocab_size <= kStackVocab) ? probs_stk : probs_heap.data();
    double*   residual = (vocab_size <= kStackVocab) ? resid_stk : resid_heap.data();
    uint32_t* order    = (vocab_size <= kStackVocab) ? order_stk : order_heap.data();

    if (is_greedy) {
        while (true) {
            const float* row   = target_logits_f32 + static_cast<size_t>(cur_node) * vocab_size;
            const int32_t win  = argmax_f32_row(row, vocab_size);
            int32_t matched_ch = -1;
            for (uint16_t c = static_cast<uint16_t>(cur_node + 1u); c < W; ++c) {
                if (tree_cmd.nodes[c].parent_idx == static_cast<int16_t>(cur_node) &&
                    tree_cmd.nodes[c].token_id == win) {
                    matched_ch = static_cast<int32_t>(c);
                    break;
                }
            }
            if (matched_ch >= 0) {
                cur_node = static_cast<uint16_t>(matched_ch);
            } else {
                bonus_tok = win;
                break;
            }
        }
    } else if (mode == SpecVerifyMode::kSharedGumbel) {
        /* Lossless Target Gumbel-Max Coupling on Deterministic Candidate Trees:
         * Draw y* ~ p_target(. | prefix) independently at each depth d via Philox4x32-10;
         * advance to matching child c_j if token_id == y*, else stop with bonus_token_id = y*.
         * Zero dependence on heuristic draft_prob -> 0-bias exact marginal & joint distribution! */
        const uint64_t step_seed =
            derive_philox_step_seed(tree_cmd.philox_seed, tree_cmd.philox_step);
        while (true) {
            const float* row = target_logits_f32 + static_cast<size_t>(cur_node) * vocab_size;
            (void)build_target_prob_dist(
                row, vocab_size, tree_cmd.temperature, tree_cmd.top_p, probs, order);
            const uint64_t seq_pos =
                static_cast<uint64_t>(tree_cmd.base_pos) + tree_cmd.nodes[cur_node].depth;
            const int32_t win =
                sample_gumbel_max_dist(probs, vocab_size, step_seed, seq_pos, kPhiloxDomainGumbel);

            int32_t matched_ch = -1;
            for (uint16_t c = static_cast<uint16_t>(cur_node + 1u); c < W; ++c) {
                if (tree_cmd.nodes[c].parent_idx == static_cast<int16_t>(cur_node) &&
                    tree_cmd.nodes[c].token_id == win) {
                    matched_ch = static_cast<int32_t>(c);
                    break;
                }
            }
            if (matched_ch >= 0) {
                cur_node = static_cast<uint16_t>(matched_ch);
            } else {
                bonus_tok = win;
                break;
            }
        }
    } else {
        /* Exact Deterministic Point-Mass Sequential Residual Telescoping (kBlockVerify & kOtFork):
         * For distinct candidate children (c_1, ..., c_B) at cur_node:
         *   rem_0 = 1, alpha_k = min(1, p(c_k) / rem_{k-1});
         *   on rejection: rem_k = rem_{k-1} - p(c_k) and c_k is zeroed out of residual.
         * Telescopes identically to P(Y = c_k) = rem_{k-1} * (p(c_k) / rem_{k-1}) = p(c_k)
         * and P(Y = x) = rem_B * (p(x) / rem_B) = p(x) for x not in {c_1, ..., c_B},
         * achieving 0-bias lossless output and maximal acceptance sum_{k=1}^B p(c_k)! */
        const uint64_t step_seed =
            derive_philox_step_seed(tree_cmd.philox_seed, tree_cmd.philox_step);
        const uint32_t child_domain =
            (mode == SpecVerifyMode::kBlockVerify) ? kPhiloxDomainBlockU : kPhiloxDomainUniform;

        /* For kBlockVerify, prioritize deeper speculative subtrees first (permutation-invariant!) */
        uint16_t subtree_sz[kMaxWireTreeNodes]{};
        if (mode == SpecVerifyMode::kBlockVerify) {
            for (int i = static_cast<int>(W) - 1; i >= 0; --i) {
                subtree_sz[i] = static_cast<uint16_t>(subtree_sz[i] + 1u);
                const int16_t p = tree_cmd.nodes[i].parent_idx;
                if (p >= 0 && static_cast<uint16_t>(p) < W) {
                    subtree_sz[p] = static_cast<uint16_t>(subtree_sz[p] + subtree_sz[i]);
                }
            }
        }

        while (true) {
            const float* row = target_logits_f32 + static_cast<size_t>(cur_node) * vocab_size;
            const double total_mass = build_target_prob_dist(
                row, vocab_size, tree_cmd.temperature, tree_cmd.top_p, probs, order);
            const uint64_t seq_pos =
                static_cast<uint64_t>(tree_cmd.base_pos) + tree_cmd.nodes[cur_node].depth;

            uint16_t children[kMaxWireTreeNodes]{};
            uint32_t num_children = 0u;
            for (uint16_t c = static_cast<uint16_t>(cur_node + 1u); c < W; ++c) {
                if (tree_cmd.nodes[c].parent_idx == static_cast<int16_t>(cur_node)) {
                    children[num_children++] = c;
                }
            }

            if (num_children == 0u) {
                bonus_tok = sample_gumbel_max_dist(
                    probs, vocab_size, step_seed, seq_pos, kPhiloxDomainResidual);
                break;
            }

            if (mode == SpecVerifyMode::kBlockVerify && num_children > 1u) {
                std::sort(children, children + num_children, [&](uint16_t a, uint16_t b) {
                    if (subtree_sz[a] != subtree_sz[b]) return subtree_sz[a] > subtree_sz[b];
                    return a < b;
                });
            }

            double   rem            = total_mass;
            int32_t  accepted_child = -1;
            int32_t  last_pos_child = -1;
            int32_t  tested_toks[kMaxWireTreeNodes]{};
            uint32_t n_tested       = 0u;

            for (uint32_t j = 0u; j < num_children; ++j) {
                const uint16_t c  = children[j];
                const int32_t tok = tree_cmd.nodes[c].token_id;
                if (tok < 0 || static_cast<uint32_t>(tok) >= vocab_size) {
                    continue;
                }

                /* Deduplicate any repeated sibling token_id so mass is never tested twice */
                bool already_tested = false;
                for (uint32_t k = 0u; k < n_tested; ++k) {
                    if (tested_toks[k] == tok) {
                        already_tested = true;
                        break;
                    }
                }
                if (already_tested) continue;

                const double p_c = probs[static_cast<size_t>(tok)];
                tested_toks[n_tested++] = tok;
                if (p_c <= 0.0) {
                    continue;
                }
                last_pos_child = static_cast<int32_t>(c);
                if (rem <= 0.0) {
                    accepted_child = static_cast<int32_t>(c);
                    break;
                }

                const double alpha  = std::clamp(p_c / rem, 0.0, 1.0);
                const double u_draw = philox4x32_uniform_f64(
                    step_seed, seq_pos, static_cast<uint32_t>(c), child_domain);

                if (u_draw < alpha) {
                    accepted_child = static_cast<int32_t>(c);
                    break;
                }

                rem = std::max(0.0, rem - p_c);
            }

            if (accepted_child >= 0) {
                cur_node = static_cast<uint16_t>(accepted_child);
                continue;
            }

            /* All distinct candidate children rejected: sample bonus_token_id from remaining
             * non-child distribution p(x) / rem_B for x not in {c_1, ..., c_B} */
            std::memcpy(residual, probs, vocab_size * sizeof(double));
            for (uint32_t k = 0u; k < n_tested; ++k) {
                residual[static_cast<size_t>(tested_toks[k])] = 0.0;
            }
            double rem_exact = 0.0;
            for (uint32_t v = 0u; v < vocab_size; ++v) {
                rem_exact += residual[v];
            }

            if (rem_exact <= 1e-7) {
                /* Handle rem_B <= 1e-7: if non-child tokens truly have 0 mass (children covered
                 * 100% of support up to FP64 rounding), absorb rounding tail into last_pos_child;
                 * otherwise renormalize the small remaining non-child mass cleanly. */
                if (rem_exact <= 1e-300) {
                    if (last_pos_child >= 0) {
                        cur_node = static_cast<uint16_t>(last_pos_child);
                        continue;
                    }
                    bonus_tok = sample_gumbel_max_dist(
                        probs, vocab_size, step_seed, seq_pos, kPhiloxDomainResidual);
                    break;
                }
            }

            const double inv_rem = 1.0 / rem_exact;
            for (uint32_t v = 0u; v < vocab_size; ++v) {
                residual[v] *= inv_rem;
            }
            bonus_tok = sample_gumbel_max_dist(
                residual, vocab_size, step_seed, seq_pos, kPhiloxDomainResidual);
            break;
        }
    }

    uint16_t path[kMaxWireTreeNodes]{};
    const uint32_t tau = tree_cmd.extract_root_to_leaf_path(cur_node, path);
    out.accepted_leaf_idx  = cur_node;
    out.committed_count    = tau;
    out.accepted_path_mask = 0u;
    for (uint32_t s = 0u; s < tau; ++s) {
        out.accepted_path_mask |= (1u << path[s]);
        out.committed_tokens[s] = tree_cmd.nodes[path[s]].token_id;
    }
    out.bonus_token_id = bonus_tok;
    return out;
}

/* ============================================================================
 * 7B. Companion DSpark 5-Layer Qwen3-SWA-2048 GQA + BF16 VanillaMarkov + Conf
 * ============================================================================ */

namespace {

inline void apply_neox_rope_f32(
    float* vec,
    uint32_t num_heads,
    uint32_t head_dim,
    int32_t pos,
    float theta) noexcept
{
    const uint32_t half = head_dim / 2u;
    for (uint32_t d = 0u; d < half; ++d) {
        const float freq  = 1.0f / std::pow(theta, static_cast<float>(2u * d) / static_cast<float>(head_dim));
        const float angle = static_cast<float>(pos) * freq;
        const float c     = std::cos(angle);
        const float s     = std::sin(angle);
        for (uint32_t h = 0u; h < num_heads; ++h) {
            float* vh      = vec + static_cast<size_t>(h) * head_dim;
            const float x0 = vh[d];
            const float x1 = vh[d + half];
            vh[d]          = x0 * c - x1 * s;
            vh[d + half]   = x1 * c + x0 * s;
        }
    }
}

} // namespace

void dspark_draft_block_ref(
    const S16ModelConfig& cfg,
    const DSparkWeightsView& dspark_w,
    const bf16_t* shared_embed_tokens,
    const bf16_t* shared_lm_head,
    int32_t anchor_token_id,
    int32_t anchor_pos,
    const bf16_t* target_taps_5xH,
    uint32_t gamma_steps,
    DSparkDraftOutput& out_draft)
{
    out_draft.draft_tokens.clear();
    out_draft.draft_probs.clear();
    out_draft.confidences.clear();
    out_draft.step0_logits.clear();

    if (!cfg.has_dspark || !shared_embed_tokens || !shared_lm_head || !target_taps_5xH ||
        !dspark_w.fc_weight || !dspark_w.hidden_norm || !dspark_w.final_norm ||
        !dspark_w.markov_w1 || !dspark_w.markov_w2 || gamma_steps == 0u) {
        return;
    }

    const uint32_t H       = cfg.dspark_hidden_size;
    const uint32_t F_in    = cfg.dspark_fusion_in_dim();
    const uint32_t B       = std::min<uint32_t>(gamma_steps, cfg.dspark_block_size);
    const uint32_t V       = cfg.vocab_size;
    const uint32_t QH      = cfg.dspark_num_q_heads;
    const uint32_t KVH     = cfg.dspark_num_kv_heads;
    const uint32_t HD      = cfg.dspark_head_dim;
    const uint32_t Q_dim   = QH * HD;
    const uint32_t KV_dim  = KVH * HD;
    const uint32_t I_dsp   = cfg.dspark_intermediate_size;
    const uint32_t MR      = cfg.dspark_markov_rank;
    const uint32_t gqa_grp = (KVH > 0u) ? (QH / KVH) : 1u;

    /* 1. Target tap fusion: c_target = RMSNorm(target_taps_5xH * fc^T) */
    std::vector<float> c_target_f32(H);
    gemm_bf16_f32(target_taps_5xH, dspark_w.fc_weight, c_target_f32.data(), 1u, H, F_in);
    std::vector<bf16_t> c_target_bf16(H);
    for (uint32_t i = 0u; i < H; ++i) c_target_bf16[i] = bf16_t::from_float(c_target_f32[i]);
    rmsnorm_bf16(c_target_bf16.data(), dspark_w.hidden_norm, c_target_bf16.data(), 1u, H, cfg.rms_norm_eps);

    /* 2. Build 7-token semi-AR block [anchor_token_id, (B-1) x MASK(pad_token_id)] */
    std::vector<bf16_t> h_cur(static_cast<size_t>(B) * H);
    for (uint32_t s = 0u; s < B; ++s) {
        int32_t tok = (s == 0u) ? anchor_token_id : cfg.pad_token_id;
        if (tok < 0 || static_cast<uint32_t>(tok) >= V) tok = 0;
        const bf16_t* emb = shared_embed_tokens + static_cast<size_t>(tok) * H;
        std::memcpy(h_cur.data() + static_cast<size_t>(s) * H, emb, H * sizeof(bf16_t));
    }

    /* 3. 5-Layer Qwen3-SWA-2048 Causal GQA (concatenating projected target context KV + draft QKV) */
    const float attn_scale = 1.0f / std::sqrt(static_cast<float>(HD));
    std::vector<bf16_t> h_norm(static_cast<size_t>(B) * H);

    for (uint32_t l = 0u; l < cfg.dspark_num_layers && l < dspark_w.layers.size(); ++l) {
        const auto& ly = dspark_w.layers[l];
        rmsnorm_bf16(h_cur.data(), ly.input_layernorm, h_norm.data(), B, H, cfg.rms_norm_eps);

        /* Project target context KV (1 token at anchor_pos - 1) + draft block Q, K, V (B tokens) */
        const uint32_t kv_len = 1u + B;
        std::vector<bf16_t> kv_src(static_cast<size_t>(kv_len) * H);
        std::memcpy(kv_src.data(), c_target_bf16.data(), H * sizeof(bf16_t));
        std::memcpy(kv_src.data() + H, h_norm.data(), static_cast<size_t>(B) * H * sizeof(bf16_t));

        std::vector<float> q_f32(static_cast<size_t>(B) * Q_dim);
        std::vector<float> k_f32(static_cast<size_t>(kv_len) * KV_dim);
        std::vector<float> v_f32(static_cast<size_t>(kv_len) * KV_dim);

        gemm_bf16_f32(h_norm.data(), ly.q_proj, q_f32.data(), B, Q_dim, H);
        gemm_bf16_f32(kv_src.data(), ly.k_proj, k_f32.data(), kv_len, KV_dim, H);
        gemm_bf16_f32(kv_src.data(), ly.v_proj, v_f32.data(), kv_len, KV_dim, H);

        /* Apply Qwen3 per-head q_norm & k_norm + RoPE (theta = 10000) */
        rmsnorm_f32(q_f32.data(), ly.q_norm, q_f32.data(), B * QH, HD, cfg.rms_norm_eps);
        rmsnorm_f32(k_f32.data(), ly.k_norm, k_f32.data(), kv_len * KVH, HD, cfg.rms_norm_eps);

        const int32_t ctx_pos = std::max<int32_t>(0, anchor_pos - 1);
        apply_neox_rope_f32(k_f32.data(), KVH, HD, ctx_pos, cfg.dspark_rope_theta);
        for (uint32_t s = 0u; s < B; ++s) {
            const int32_t p = std::max<int32_t>(0, anchor_pos) + static_cast<int32_t>(s);
            apply_neox_rope_f32(q_f32.data() + static_cast<size_t>(s) * Q_dim, QH, HD, p, cfg.dspark_rope_theta);
            apply_neox_rope_f32(k_f32.data() + static_cast<size_t>(1u + s) * KV_dim, KVH, HD, p, cfg.dspark_rope_theta);
        }

        /* Causal Sliding-Window (SWA-2048) GQA over [c_target_kv (idx 0), draft_kv (idx 1..B)] */
        std::vector<bf16_t> attn_cat_bf16(static_cast<size_t>(B) * Q_dim);
        for (uint32_t s = 0u; s < B; ++s) {
            const uint32_t max_j = 1u + s; /* causal: attends to context (0) + draft 0..s */
            const uint32_t min_j =
                (max_j + 1u > cfg.dspark_sliding_window) ? (max_j + 1u - cfg.dspark_sliding_window) : 0u;

            for (uint32_t qh = 0u; qh < QH; ++qh) {
                const uint32_t kvh = qh / gqa_grp;
                const float* qv    = q_f32.data() + (static_cast<size_t>(s) * QH + qh) * HD;

                float scores[64]{};
                float max_sc = -std::numeric_limits<float>::infinity();
                for (uint32_t j = min_j; j <= max_j; ++j) {
                    const float* kj = k_f32.data() + (static_cast<size_t>(j) * KVH + kvh) * HD;
                    float dot = 0.0f;
                    for (uint32_t d = 0u; d < HD; ++d) dot += qv[d] * kj[d];
                    scores[j] = dot * attn_scale;
                    if (scores[j] > max_sc) max_sc = scores[j];
                }
                float sum_e = 0.0f;
                for (uint32_t j = min_j; j <= max_j; ++j) {
                    scores[j] = std::exp(scores[j] - max_sc);
                    sum_e += scores[j];
                }
                const float inv_e = 1.0f / sum_e;

                bf16_t* o_dst = attn_cat_bf16.data() + (static_cast<size_t>(s) * QH + qh) * HD;
                for (uint32_t d = 0u; d < HD; ++d) {
                    float acc = 0.0f;
                    for (uint32_t j = min_j; j <= max_j; ++j) {
                        const float* vj = v_f32.data() + (static_cast<size_t>(j) * KVH + kvh) * HD;
                        acc += (scores[j] * inv_e) * vj[d];
                    }
                    o_dst[d] = bf16_t::from_float(acc);
                }
            }
        }

        std::vector<float> o_proj_f32(static_cast<size_t>(B) * H);
        gemm_bf16_f32(attn_cat_bf16.data(), ly.o_proj, o_proj_f32.data(), B, H, Q_dim);
        for (size_t i = 0u; i < h_cur.size(); ++i) {
            h_cur[i] = bf16_t::from_float(h_cur[i].to_float() + bf16_t::from_float(o_proj_f32[i]).to_float());
        }

        /* Qwen3 SwiGLU MLP: down_proj(SiLU(gate_proj(x)) * up_proj(x)) */
        rmsnorm_bf16(h_cur.data(), ly.post_attn_ln, h_norm.data(), B, H, cfg.rms_norm_eps);
        const size_t bi = static_cast<size_t>(B) * I_dsp;
        std::vector<float> g_f32(bi), u_f32(bi);
        gemm_bf16_f32(h_norm.data(), ly.gate_proj, g_f32.data(), B, I_dsp, H);
        gemm_bf16_f32(h_norm.data(), ly.up_proj, u_f32.data(), B, I_dsp, H);

        std::vector<bf16_t> swiglu_bf16(bi);
        for (size_t i = 0u; i < bi; ++i) {
            const float g   = g_f32[i];
            const float sig = 1.0f / (1.0f + std::exp(-g));
            swiglu_bf16[i]  = bf16_t::from_float((g * sig) * u_f32[i]);
        }
        std::vector<float> mlp_f32(static_cast<size_t>(B) * H);
        gemm_bf16_f32(swiglu_bf16.data(), ly.down_proj, mlp_f32.data(), B, H, I_dsp);
        for (size_t i = 0u; i < h_cur.size(); ++i) {
            h_cur[i] = bf16_t::from_float(h_cur[i].to_float() + bf16_t::from_float(mlp_f32[i]).to_float());
        }
    }

    /* 4. Final Draft RMSNorm -> BF16 lm_head base logits [B, V] */
    std::vector<bf16_t> h_draft(static_cast<size_t>(B) * H);
    rmsnorm_bf16(h_cur.data(), dspark_w.final_norm, h_draft.data(), B, H, cfg.rms_norm_eps);

    std::vector<float> base_logits(static_cast<size_t>(B) * V);
    gemm_bf16_f32(h_draft.data(), shared_lm_head, base_logits.data(), B, V, H);

    /* 5. Sequential VanillaMarkov(rank=MR) decoding + [1, H + MR] confidence_head */
    out_draft.draft_tokens.resize(B);
    out_draft.draft_probs.resize(B);
    out_draft.confidences.resize(B);

    int32_t prev_tok = std::clamp<int32_t>(anchor_token_id, 0, static_cast<int32_t>(V - 1u));
    std::vector<float> step_logits(V);
    std::vector<float> markov_bias(V);

    for (uint32_t s = 0u; s < B; ++s) {
        const float* base_row = base_logits.data() + static_cast<size_t>(s) * V;
        const bf16_t* m1_prev = dspark_w.markov_w1 + static_cast<size_t>(prev_tok) * MR;

        gemm_bf16_f32(m1_prev, dspark_w.markov_w2, markov_bias.data(), 1u, V, MR);
        for (uint32_t v = 0u; v < V; ++v) {
            step_logits[v] = base_row[v] + markov_bias[v];
        }
        if (s == 0u) out_draft.step0_logits = step_logits;

        const int32_t next_tok = argmax_f32_row(step_logits.data(), V);
        const float max_l      = step_logits[static_cast<size_t>(next_tok)];
        double sum_e           = 0.0;
        for (uint32_t v = 0u; v < V; ++v) {
            sum_e += std::exp(static_cast<double>(step_logits[v] - max_l));
        }
        const float win_prob = static_cast<float>(1.0 / std::max(1.0, sum_e));

        /* Confidence head over [h_draft[s] (H) | markov_w1[prev_tok] (MR)] */
        float conf = win_prob;
        if (dspark_w.conf_proj_weight) {
            const bf16_t* hd = h_draft.data() + static_cast<size_t>(s) * H;
            float raw_c = dspark_w.conf_proj_bias ? dspark_w.conf_proj_bias[0].to_float() : 0.0f;
            for (uint32_t i = 0u; i < H; ++i) {
                raw_c += hd[i].to_float() * dspark_w.conf_proj_weight[i].to_float();
            }
            for (uint32_t m = 0u; m < MR; ++m) {
                raw_c += m1_prev[m].to_float() * dspark_w.conf_proj_weight[H + m].to_float();
            }
            conf = 1.0f / (1.0f + std::exp(-raw_c));
        }

        out_draft.draft_tokens[s] = next_tok;
        out_draft.draft_probs[s]  = win_prob;
        out_draft.confidences[s]  = conf;
        prev_tok                  = next_tok;
    }
}

/* ============================================================================
 * 8. MoonViT3d + PatchMergerMLPV2 Vision Encoder Reference
 * ============================================================================ */

namespace {

inline float gelu_tanh_f32(float x) noexcept {
    constexpr float kSqrt2OverPi = 0.7978845608028654f;
    const float inner = kSqrt2OverPi * (x + 0.044715f * x * x * x);
    return 0.5f * x * (1.0f + std::tanh(inner));
}

inline float gelu_exact_f32(float x) noexcept {
    constexpr float kInvSqrt2 = 0.7071067811865475f;
    return 0.5f * x * (1.0f + std::erf(x * kInvSqrt2));
}

/* PyTorch F.interpolate(mode="bicubic", align_corners=False) cubic Catmull-Rom kernel (a = -0.75) */
inline void bicubic_weights_f32(float t, float out_w[4]) noexcept {
    constexpr float a = -0.75f;
    const float d0 = 1.0f + t;
    const float d1 = t;
    const float d2 = 1.0f - t;
    const float d3 = 2.0f - t;
    out_w[0] = ((a * d0 - 5.0f * a) * d0 + 8.0f * a) * d0 - 4.0f * a;
    out_w[1] = ((a + 2.0f) * d1 - (a + 3.0f)) * d1 * d1 + 1.0f;
    out_w[2] = ((a + 2.0f) * d2 - (a + 3.0f)) * d2 * d2 + 1.0f;
    out_w[3] = ((a * d3 - 5.0f * a) * d3 + 8.0f * a) * d3 - 4.0f * a;
}

void interpolate_2d_pos_emb_bicubic(
    const bf16_t* pos_emb_hwc, /* [src_H, src_W, D] */
    uint32_t src_H,
    uint32_t src_W,
    uint32_t dst_H,
    uint32_t dst_W,
    uint32_t D,
    std::vector<float>& out_hw_d)
{
    out_hw_d.assign(static_cast<size_t>(dst_H) * dst_W * D, 0.0f);
    if (src_H == dst_H && src_W == dst_W) {
        for (size_t i = 0u; i < out_hw_d.size(); ++i) {
            out_hw_d[i] = pos_emb_hwc[i].to_float();
        }
        return;
    }

    const float scale_y = static_cast<float>(src_H) / static_cast<float>(dst_H);
    const float scale_x = static_cast<float>(src_W) / static_cast<float>(dst_W);

    for (uint32_t dy = 0u; dy < dst_H; ++dy) {
        const float fy  = (static_cast<float>(dy) + 0.5f) * scale_y - 0.5f;
        const int   iy  = static_cast<int>(std::floor(fy));
        const float ty  = fy - static_cast<float>(iy);
        float wy[4]{};
        bicubic_weights_f32(ty, wy);

        for (uint32_t dx = 0u; dx < dst_W; ++dx) {
            const float fx  = (static_cast<float>(dx) + 0.5f) * scale_x - 0.5f;
            const int   ix  = static_cast<int>(std::floor(fx));
            const float tx  = fx - static_cast<float>(ix);
            float wx[4]{};
            bicubic_weights_f32(tx, wx);

            float* dst = out_hw_d.data() + (static_cast<size_t>(dy) * dst_W + dx) * D;
            for (int ky = 0; ky < 4; ++ky) {
                const int sy = std::clamp(iy - 1 + ky, 0, static_cast<int>(src_H) - 1);
                for (int kx = 0; kx < 4; ++kx) {
                    const int sx = std::clamp(ix - 1 + kx, 0, static_cast<int>(src_W) - 1);
                    const float w = wy[ky] * wx[kx];
                    const bf16_t* src =
                        pos_emb_hwc + (static_cast<size_t>(sy) * src_W + static_cast<size_t>(sx)) * D;
                    for (uint32_t d = 0u; d < D; ++d) {
                        dst[d] += w * src[d].to_float();
                    }
                }
            }
        }
    }
}

/* Rope2DPosEmbRepeated (kimi_k3_vl.py):
 *   dim_range = [0, 4, 8, ..., head_dim - 4], freqs[m] = 1 / (theta ** (4*m / head_dim)).
 *   Interleaves x_cis[m] on complex pair 2*m (dims 4*m, 4*m+1) and
 *               y_cis[m] on complex pair 2*m+1 (dims 4*m+2, 4*m+3). */
void apply_moonvit_2d_rope_f32(
    float* q_tok, /* [num_heads, head_dim] */
    float* k_tok, /* [num_heads, head_dim] */
    uint32_t num_heads,
    uint32_t head_dim,
    uint32_t y_pos,
    uint32_t x_pos,
    float theta_base) noexcept
{
    const uint32_t quarter = head_dim / 4u;
    for (uint32_t m = 0u; m < quarter; ++m) {
        const float freq = 1.0f / std::pow(theta_base, static_cast<float>(4u * m) / static_cast<float>(head_dim));
        const float ax   = static_cast<float>(x_pos) * freq;
        const float ay   = static_cast<float>(y_pos) * freq;
        const float cx   = std::cos(ax), sx = std::sin(ax);
        const float cy   = std::cos(ay), sy = std::sin(ay);

        for (uint32_t h = 0u; h < num_heads; ++h) {
            float* qh = q_tok + static_cast<size_t>(h) * head_dim + 4u * m;
            float* kh = k_tok + static_cast<size_t>(h) * head_dim + 4u * m;

            const float qx_re = qh[0], qx_im = qh[1];
            const float qy_re = qh[2], qy_im = qh[3];
            qh[0] = qx_re * cx - qx_im * sx;
            qh[1] = qx_re * sx + qx_im * cx;
            qh[2] = qy_re * cy - qy_im * sy;
            qh[3] = qy_re * sy + qy_im * cy;

            const float kx_re = kh[0], kx_im = kh[1];
            const float ky_re = kh[2], ky_im = kh[3];
            kh[0] = kx_re * cx - kx_im * sx;
            kh[1] = kx_re * sx + kx_im * cx;
            kh[2] = ky_re * cy - ky_im * sy;
            kh[3] = ky_re * sy + ky_im * cy;
        }
    }
}

} // namespace

void moonvit3d_encode_image_ref(
    const float* rgb_norm_chw_t,
    uint32_t temporal_frames,
    uint32_t height_px,
    uint32_t width_px,
    const void* vision_weights_view,
    bf16_t* out_visual_embeds_bf16,
    const S16ModelConfig& cfg) noexcept
{
#if defined(__clang__)
#pragma clang fp contract(off)
#endif
    if (!rgb_norm_chw_t || !vision_weights_view || !out_visual_embeds_bf16 || !cfg.has_vision) {
        return;
    }
    const auto* vw = static_cast<const VisionWeightsView*>(vision_weights_view);
    if (!vw->patch_proj || !vw->patch_pos_emb || !vw->final_layernorm ||
        !vw->mm_proj_0 || !vw->mm_proj_2 || !vw->mm_post_norm) {
        return;
    }

    const uint32_t P      = cfg.vt_patch_size;
    const uint32_t MK     = cfg.mm_merge_kernel;
    if (P == 0u || MK == 0u || temporal_frames == 0u) return;
    const uint32_t H_p    = height_px / P;
    const uint32_t W_p    = width_px / P;
    if (H_p < MK || W_p < MK || (H_p % MK) != 0u || (W_p % MK) != 0u) return;

    const uint32_t T_f    = std::min<uint32_t>(temporal_frames, cfg.vt_pos_time);
    const uint32_t D_vt   = cfg.vt_hidden_size;
    const uint32_t I_vt   = cfg.vt_intermediate_size;
    const uint32_t Nh_vt  = cfg.vt_num_attention_heads;
    const uint32_t QKV_vt = cfg.vt_qkv_hidden_size; /* Expanded 1536 != 1024 on K3.1 Pro! */
    const uint32_t HD_vt  = QKV_vt / Nh_vt;
    const uint32_t C_in   = cfg.vt_in_channels;
    const uint32_t N_pat  = T_f * H_p * W_p;

    /* 1. Conv2d(3, D_vt, kernel=P, stride=P, bias=False) + Learnable2DInterpPosEmbDividedFixed */
    std::vector<float> pos_2d;
    interpolate_2d_pos_emb_bicubic(
        vw->patch_pos_emb, cfg.vt_pos_height, cfg.vt_pos_width, H_p, W_p, D_vt, pos_2d);

    /* Fixed 1D sin-cos temporal embedding (added iff T_f > 1, matching Learnable2DInterpPosEmbDividedFixed) */
    std::vector<float> time_emb(static_cast<size_t>(T_f) * D_vt, 0.0f);
    if (T_f > 1u) {
        const uint32_t half_d = D_vt / 2u;
        for (uint32_t t = 0u; t < T_f; ++t) {
            float* te = time_emb.data() + static_cast<size_t>(t) * D_vt;
            for (uint32_t k = 0u; k < half_d; ++k) {
                const float omega = 1.0f / std::pow(10000.0f, static_cast<float>(k) / static_cast<float>(half_d));
                const float ang   = static_cast<float>(t) * omega;
                te[k]             = std::sin(ang);
                te[half_d + k]    = std::cos(ang);
            }
        }
    }

    std::vector<bf16_t> h_vit(static_cast<size_t>(N_pat) * D_vt);
    const size_t patch_elems = static_cast<size_t>(C_in) * P * P;

    for (uint32_t t = 0u; t < T_f; ++t) {
        const float* frame = rgb_norm_chw_t + static_cast<size_t>(t) * C_in * height_px * width_px;
        const float* te    = time_emb.data() + static_cast<size_t>(t) * D_vt;

        for (uint32_t py = 0u; py < H_p; ++py) {
            for (uint32_t px = 0u; px < W_p; ++px) {
                const size_t tok_idx = (static_cast<size_t>(t) * H_p + py) * W_p + px;
                const float* p2d     = pos_2d.data() + (static_cast<size_t>(py) * W_p + px) * D_vt;
                bf16_t* dst          = h_vit.data() + tok_idx * D_vt;

                for (uint32_t oc = 0u; oc < D_vt; ++oc) {
                    const bf16_t* w_oc = vw->patch_proj + static_cast<size_t>(oc) * patch_elems;
                    float conv_sum     = 0.0f;
                    for (uint32_t c = 0u; c < C_in; ++c) {
                        for (uint32_t ky = 0u; ky < P; ++ky) {
                            const float* img_row =
                                frame + (static_cast<size_t>(c) * height_px + (py * P + ky)) * width_px + px * P;
                            const bf16_t* w_row = w_oc + (static_cast<size_t>(c) * P + ky) * P;
                            for (uint32_t kx = 0u; kx < P; ++kx) {
                                conv_sum += img_row[kx] * w_row[kx].to_float();
                            }
                        }
                    }
                    const float pos_val = bf16_t::from_float(p2d[oc]).to_float() + te[oc];
                    dst[oc] = bf16_t::from_float(bf16_t::from_float(conv_sum).to_float() + pos_val);
                }
            }
        }
    }

    /* 2. 27-Layer MoonViT3d Encoder (expanded QKV [3*QKV_vt, D_vt], 2D axial RoPE, GELU-tanh MLP) */
    const float attn_scale = 1.0f / std::sqrt(static_cast<float>(HD_vt));
    std::vector<bf16_t> h_norm(static_cast<size_t>(N_pat) * D_vt);
    std::vector<float> qkv_f32(static_cast<size_t>(N_pat) * 3u * QKV_vt);
    std::vector<float> q_all(static_cast<size_t>(N_pat) * QKV_vt);
    std::vector<float> k_all(static_cast<size_t>(N_pat) * QKV_vt);
    std::vector<float> v_all(static_cast<size_t>(N_pat) * QKV_vt);

    for (uint32_t b = 0u; b < cfg.vt_num_hidden_layers && b < vw->blocks.size(); ++b) {
        const auto& blk = vw->blocks[b];
        rmsnorm_bf16(h_vit.data(), blk.norm0, h_norm.data(), N_pat, D_vt, cfg.vt_norm_eps);
        gemm_bf16_f32(h_norm.data(), blk.wqkv, qkv_f32.data(), N_pat, 3u * QKV_vt, D_vt);

        /* Unbind [N_pat, 3, Nh_vt, HD_vt] -> q, k, v [N_pat, Nh_vt, HD_vt] + 2D complex RoPE */
        for (uint32_t idx = 0u; idx < N_pat; ++idx) {
            const float* src = qkv_f32.data() + static_cast<size_t>(idx) * 3u * QKV_vt;
            float* qt        = q_all.data() + static_cast<size_t>(idx) * QKV_vt;
            float* kt        = k_all.data() + static_cast<size_t>(idx) * QKV_vt;
            float* vt        = v_all.data() + static_cast<size_t>(idx) * QKV_vt;
            std::memcpy(qt, src + 0u * QKV_vt, QKV_vt * sizeof(float));
            std::memcpy(kt, src + 1u * QKV_vt, QKV_vt * sizeof(float));
            std::memcpy(vt, src + 2u * QKV_vt, QKV_vt * sizeof(float));

            const uint32_t spatial = idx % (H_p * W_p);
            const uint32_t py      = spatial / W_p;
            const uint32_t px      = spatial % W_p;
            apply_moonvit_2d_rope_f32(qt, kt, Nh_vt, HD_vt, py, px, cfg.vt_rope_theta);
        }

        /* Full bidirectional ViT attention across all N_pat tokens */
        std::vector<bf16_t> attn_out_bf16(static_cast<size_t>(N_pat) * QKV_vt);
        std::vector<float> scores(N_pat);

        for (uint32_t h = 0u; h < Nh_vt; ++h) {
            for (uint32_t i = 0u; i < N_pat; ++i) {
                const float* qi = q_all.data() + (static_cast<size_t>(i) * Nh_vt + h) * HD_vt;
                float max_s     = -std::numeric_limits<float>::infinity();
                for (uint32_t j = 0u; j < N_pat; ++j) {
                    const float* kj = k_all.data() + (static_cast<size_t>(j) * Nh_vt + h) * HD_vt;
                    float dot = 0.0f;
                    for (uint32_t d = 0u; d < HD_vt; ++d) dot += qi[d] * kj[d];
                    scores[j] = dot * attn_scale;
                    if (scores[j] > max_s) max_s = scores[j];
                }
                float sum_e = 0.0f;
                for (uint32_t j = 0u; j < N_pat; ++j) {
                    scores[j] = std::exp(scores[j] - max_s);
                    sum_e += scores[j];
                }
                const float inv_e = 1.0f / sum_e;

                bf16_t* o_ih = attn_out_bf16.data() + (static_cast<size_t>(i) * Nh_vt + h) * HD_vt;
                for (uint32_t d = 0u; d < HD_vt; ++d) {
                    float acc = 0.0f;
                    for (uint32_t j = 0u; j < N_pat; ++j) {
                        const float* vj = v_all.data() + (static_cast<size_t>(j) * Nh_vt + h) * HD_vt;
                        acc += (scores[j] * inv_e) * vj[d];
                    }
                    o_ih[d] = bf16_t::from_float(acc);
                }
            }
        }

        std::vector<float> wo_f32(static_cast<size_t>(N_pat) * D_vt);
        gemm_bf16_f32(attn_out_bf16.data(), blk.wo, wo_f32.data(), N_pat, D_vt, QKV_vt);
        for (size_t i = 0u; i < h_vit.size(); ++i) {
            h_vit[i] = bf16_t::from_float(h_vit[i].to_float() + bf16_t::from_float(wo_f32[i]).to_float());
        }

        /* ViT MLP: fc1(gelu_pytorch_tanh(fc0(norm1(x)))) */
        rmsnorm_bf16(h_vit.data(), blk.norm1, h_norm.data(), N_pat, D_vt, cfg.vt_norm_eps);
        std::vector<float> fc0_f32(static_cast<size_t>(N_pat) * I_vt);
        gemm_bf16_f32(h_norm.data(), blk.fc0, fc0_f32.data(), N_pat, I_vt, D_vt);
        std::vector<bf16_t> fc0_act(fc0_f32.size());
        for (size_t i = 0u; i < fc0_f32.size(); ++i) {
            fc0_act[i] = bf16_t::from_float(gelu_tanh_f32(fc0_f32[i]));
        }
        std::vector<float> fc1_f32(static_cast<size_t>(N_pat) * D_vt);
        gemm_bf16_f32(fc0_act.data(), blk.fc1, fc1_f32.data(), N_pat, D_vt, I_vt);
        for (size_t i = 0u; i < h_vit.size(); ++i) {
            h_vit[i] = bf16_t::from_float(h_vit[i].to_float() + bf16_t::from_float(fc1_f32[i]).to_float());
        }
    }

    rmsnorm_bf16(h_vit.data(), vw->final_layernorm, h_vit.data(), N_pat, D_vt, cfg.vt_norm_eps);

    /* 3. tpool_patch_merger (sd2_tpool: temporal mean over T_f + 2x2 spatial concat -> 4 * D_vt) */
    const uint32_t H_m      = H_p / MK;
    const uint32_t W_m      = W_p / MK;
    const uint32_t N_merged = H_m * W_m;
    const uint32_t D_merged = D_vt * MK * MK;
    const float    inv_tf   = 1.0f / static_cast<float>(T_f);

    std::vector<bf16_t> merged_bf16(static_cast<size_t>(N_merged) * D_merged);
    for (uint32_t my = 0u; my < H_m; ++my) {
        for (uint32_t mx = 0u; mx < W_m; ++mx) {
            bf16_t* dst_m = merged_bf16.data() + (static_cast<size_t>(my) * W_m + mx) * D_merged;
            for (uint32_t ky = 0u; ky < MK; ++ky) {
                for (uint32_t kx = 0u; kx < MK; ++kx) {
                    bf16_t* sub = dst_m + (static_cast<size_t>(ky) * MK + kx) * D_vt;
                    for (uint32_t d = 0u; d < D_vt; ++d) {
                        float t_acc = 0.0f;
                        for (uint32_t t = 0u; t < T_f; ++t) {
                            const size_t src_tok =
                                (static_cast<size_t>(t) * H_p + (my * MK + ky)) * W_p + (mx * MK + kx);
                            t_acc += h_vit[src_tok * D_vt + d].to_float();
                        }
                        sub[d] = bf16_t::from_float(t_acc * inv_tf);
                    }
                }
            }
        }
    }

    /* 4. PatchMergerMLPV2: post_norm(proj.2(GELU(proj.0(merged)))) -> [N_merged, cfg.hidden_size] */
    const uint32_t D_mm_mid = cfg.mm_merged_in_dim();
    std::vector<float> p0_f32(static_cast<size_t>(N_merged) * D_mm_mid);
    gemm_bf16_f32(merged_bf16.data(), vw->mm_proj_0, p0_f32.data(), N_merged, D_mm_mid, D_merged);

    std::vector<bf16_t> p0_gelu(p0_f32.size());
    for (size_t i = 0u; i < p0_f32.size(); ++i) {
        p0_gelu[i] = bf16_t::from_float(gelu_exact_f32(p0_f32[i]));
    }

    std::vector<float> p2_f32(static_cast<size_t>(N_merged) * cfg.hidden_size);
    gemm_bf16_f32(p0_gelu.data(), vw->mm_proj_2, p2_f32.data(), N_merged, cfg.hidden_size, D_mm_mid);

    std::vector<bf16_t> p2_bf16(p2_f32.size());
    for (size_t i = 0u; i < p2_f32.size(); ++i) {
        p2_bf16[i] = bf16_t::from_float(p2_f32[i]);
    }
    rmsnorm_bf16(
        p2_bf16.data(), vw->mm_post_norm, out_visual_embeds_bf16,
        N_merged, cfg.hidden_size, cfg.mm_norm_eps);
}

/* ============================================================================
 * 9. Full Unsharded 1-Rank Golden Oracle Model Runner (`CpuRefModelRunner`)
 * ============================================================================ */

bool CpuRefModelRunner::init(
    const S16ModelConfig& cfg,
    const pack::PackVmmLoader* main_pack,
    const pack::PackVmmLoader* optional_dspark_pack,
    const pack::PackVmmLoader* optional_vision_pack,
    std::string* out_err)
{
    initialized_ = false;
    if (!main_pack || !main_pack->is_loaded()) {
        if (out_err) *out_err = "CpuRefModelRunner::init: main_pack is null or unloaded";
        return false;
    }
    if (!cfg.validate(1u)) {
        /* Note: validate(16) configurations also divide cleanly by 1! */
        if (cfg.num_hidden_layers == 0u || cfg.hidden_size == 0u || cfg.vocab_size == 0u) {
            if (out_err) *out_err = "CpuRefModelRunner::init: invalid S16ModelConfig";
            return false;
        }
    }
    cfg_ = cfg;

    auto req_bf16 = [&](s16_k31_tensor_pattern_t pat, int32_t l = -1, int32_t e = -1) -> const bf16_t* {
        const std::string nm = pack::k31_tensor_name(pat, l, e);
        const bf16_t* p = main_pack->tensor_bf16(nm);
        if (!p && out_err && out_err->empty()) {
            *out_err = "Missing BF16 tensor: " + nm;
        }
        return p;
    };
    auto req_f32 = [&](s16_k31_tensor_pattern_t pat, int32_t l = -1, int32_t e = -1) -> const float* {
        const std::string nm = pack::k31_tensor_name(pat, l, e);
        const float* p = main_pack->tensor_f32(nm);
        if (!p && out_err && out_err->empty()) {
            *out_err = "Missing F32 tensor: " + nm;
        }
        return p;
    };
    auto decode_f32_or_bf16 = [&](s16_k31_tensor_pattern_t pat, int32_t l, uint32_t len, std::vector<float>& dst) -> bool {
        const std::string nm = pack::k31_tensor_name(pat, l, -1);
        const auto* ent = main_pack->find_entry(nm);
        if (!ent) {
            if (out_err && out_err->empty()) *out_err = "Missing tensor: " + nm;
            return false;
        }
        dst.resize(len);
        if (ent->dtype == S16_DTYPE_F32) {
            const auto* p = static_cast<const float*>(main_pack->tensor_ptr(*ent));
            std::memcpy(dst.data(), p, len * sizeof(float));
            return true;
        }
        if (ent->dtype == S16_DTYPE_BF16) {
            const auto* p = static_cast<const bf16_t*>(main_pack->tensor_ptr(*ent));
            for (uint32_t i = 0u; i < len; ++i) dst[i] = p[i].to_float();
            return true;
        }
        return false;
    };

    if (out_err) out_err->clear();
    embed_tokens_ = req_bf16(S16_PAT_EMBED_TOKENS);
    out_res_norm_ = req_bf16(S16_PAT_OUTPUT_ATTN_RES_NORM);
    out_res_proj_ = req_bf16(S16_PAT_OUTPUT_ATTN_RES_PROJ);
    final_norm_   = req_bf16(S16_PAT_FINAL_NORM);
    lm_head_      = req_bf16(S16_PAT_LM_HEAD);
    if (!embed_tokens_ || !out_res_norm_ || !out_res_proj_ || !final_norm_ || !lm_head_) {
        return false;
    }

    cert_lm_head_.build(lm_head_, cfg_.vocab_size, cfg_.hidden_size);

    layers_.clear();
    layers_.resize(cfg_.num_hidden_layers);
    const uint32_t I_moe    = cfg_.moe_intermediate_size;
    const uint32_t H_lat    = cfg_.routed_expert_hidden_size;
    const uint32_t w1_pk_row = H_lat / 2u;
    const uint32_t w1_sc_row = H_lat / 32u;
    const uint32_t w2_sc_row = I_moe / 32u;

    for (uint32_t l = 0u; l < cfg_.num_hidden_layers; ++l) {
        auto& lw      = layers_[l];
        const int32_t li = static_cast<int32_t>(l);
        lw.input_ln      = req_bf16(S16_PAT_LAYER_INPUT_LAYERNORM, li);
        lw.post_attn_ln  = req_bf16(S16_PAT_LAYER_POST_ATTN_LAYERNORM, li);
        lw.self_res_norm = req_bf16(S16_PAT_LAYER_SELF_ATTN_RES_NORM, li);
        lw.self_res_proj = req_bf16(S16_PAT_LAYER_SELF_ATTN_RES_PROJ, li);
        lw.mlp_res_norm  = req_bf16(S16_PAT_LAYER_MLP_RES_NORM, li);
        lw.mlp_res_proj  = req_bf16(S16_PAT_LAYER_MLP_RES_PROJ, li);
        if (!lw.input_ln || !lw.post_attn_ln || !lw.self_res_norm ||
            !lw.self_res_proj || !lw.mlp_res_norm || !lw.mlp_res_proj) {
            return false;
        }

        if (cfg_.is_kda_layer(l)) {
            lw.kda.q_proj   = req_bf16(S16_PAT_KDA_Q_PROJ, li);
            lw.kda.k_proj   = req_bf16(S16_PAT_KDA_K_PROJ, li);
            lw.kda.v_proj   = req_bf16(S16_PAT_KDA_V_PROJ, li);
            lw.kda.q_conv1d = req_f32(S16_PAT_KDA_Q_CONV1D, li);
            lw.kda.k_conv1d = req_f32(S16_PAT_KDA_K_CONV1D, li);
            lw.kda.v_conv1d = req_f32(S16_PAT_KDA_V_CONV1D, li);
            lw.kda.f_a_proj = req_bf16(S16_PAT_KDA_F_A_PROJ, li);
            lw.kda.f_b_proj = req_bf16(S16_PAT_KDA_F_B_PROJ, li);
            lw.kda.b_proj   = req_bf16(S16_PAT_KDA_B_PROJ, li);
            lw.kda.a_log    = req_f32(S16_PAT_KDA_A_LOG, li);
            lw.kda.dt_bias  = req_f32(S16_PAT_KDA_DT_BIAS, li);
            lw.kda.g_proj   = req_bf16(S16_PAT_ATTN_G_PROJ, li);
            lw.kda.o_proj   = req_bf16(S16_PAT_ATTN_O_PROJ, li);
            if (!decode_f32_or_bf16(S16_PAT_KDA_O_NORM, li, cfg_.kda_head_dim, lw.kda_o_norm_f32_decoded)) {
                return false;
            }
            lw.kda.o_norm_f32 = lw.kda_o_norm_f32_decoded.data();
            if (!lw.kda.q_proj || !lw.kda.k_proj || !lw.kda.v_proj ||
                !lw.kda.q_conv1d || !lw.kda.k_conv1d || !lw.kda.v_conv1d ||
                !lw.kda.f_a_proj || !lw.kda.f_b_proj || !lw.kda.b_proj ||
                !lw.kda.a_log || !lw.kda.dt_bias || !lw.kda.g_proj || !lw.kda.o_proj) {
                return false;
            }
        } else {
            lw.mla_q_a_proj  = req_bf16(S16_PAT_MLA_Q_A_PROJ, li);
            lw.mla_q_a_ln    = req_bf16(S16_PAT_MLA_Q_A_LAYERNORM, li);
            lw.mla_q_b_proj  = req_bf16(S16_PAT_MLA_Q_B_PROJ, li);
            lw.mla_kv_a_proj = req_bf16(S16_PAT_MLA_KV_A_PROJ_WITH_MQA, li);
            lw.mla_kv_a_ln   = req_bf16(S16_PAT_MLA_KV_A_LAYERNORM, li);
            lw.mla_kv_b_proj = req_bf16(S16_PAT_MLA_KV_B_PROJ, li);
            lw.mla_g_proj    = req_bf16(S16_PAT_ATTN_G_PROJ, li);
            lw.mla_o_proj    = req_bf16(S16_PAT_ATTN_O_PROJ, li);
            lw.dsa_wq_b      = req_bf16(S16_PAT_DSA_WQ_B, li);
            lw.dsa_wk        = req_bf16(S16_PAT_DSA_WK, li);
            lw.dsa_w_proj    = req_bf16(S16_PAT_DSA_WEIGHTS_PROJ, li);
            if (!decode_f32_or_bf16(S16_PAT_DSA_K_NORM_WEIGHT, li, cfg_.dsa_index_head_dim, lw.dsa_k_norm_gamma) ||
                !decode_f32_or_bf16(S16_PAT_DSA_K_NORM_BIAS, li, cfg_.dsa_index_head_dim, lw.dsa_k_norm_beta)) {
                return false;
            }
            if (!lw.mla_q_a_proj || !lw.mla_q_a_ln || !lw.mla_q_b_proj ||
                !lw.mla_kv_a_proj || !lw.mla_kv_a_ln || !lw.mla_kv_b_proj ||
                !lw.mla_g_proj || !lw.mla_o_proj || !lw.dsa_wq_b || !lw.dsa_wk || !lw.dsa_w_proj) {
                return false;
            }
        }

        if (cfg_.is_dense_mlp_layer(l)) {
            lw.dense_gate = req_bf16(S16_PAT_DENSE_MLP_GATE_PROJ, li);
            lw.dense_up   = req_bf16(S16_PAT_DENSE_MLP_UP_PROJ, li);
            lw.dense_down = req_bf16(S16_PAT_DENSE_MLP_DOWN_PROJ, li);
            if (!lw.dense_gate || !lw.dense_up || !lw.dense_down) return false;
        } else {
            lw.moe_gate_w    = req_bf16(S16_PAT_MOE_GATE_WEIGHT, li);
            lw.moe_corr_bias = req_f32(S16_PAT_MOE_E_SCORE_CORRECTION_BIAS, li);
            lw.moe_down_proj = req_bf16(S16_PAT_MOE_ROUTED_DOWN_PROJ, li);
            lw.moe_norm_w    = req_bf16(S16_PAT_MOE_ROUTED_NORM, li);
            lw.moe_up_proj   = req_bf16(S16_PAT_MOE_ROUTED_UP_PROJ, li);
            lw.moe_sh_gate   = req_bf16(S16_PAT_MOE_SHARED_GATE_PROJ, li);
            lw.moe_sh_up     = req_bf16(S16_PAT_MOE_SHARED_UP_PROJ, li);
            lw.moe_sh_down   = req_bf16(S16_PAT_MOE_SHARED_DOWN_PROJ, li);
            if (!lw.moe_gate_w || !lw.moe_corr_bias || !lw.moe_down_proj ||
                !lw.moe_norm_w || !lw.moe_up_proj || !lw.moe_sh_gate ||
                !lw.moe_sh_up || !lw.moe_sh_down) {
                return false;
            }

            lw.experts.resize(cfg_.num_experts);
            lw.unstacked_w1_bufs.resize(cfg_.num_experts);
            lw.unstacked_w3_bufs.resize(cfg_.num_experts);
            lw.decoded_w1_scales.resize(cfg_.num_experts);
            lw.decoded_w3_scales.resize(cfg_.num_experts);
            lw.decoded_w2_scales.resize(cfg_.num_experts);

            for (uint32_t e = 0u; e < cfg_.num_experts; ++e) {
                const int32_t ei = static_cast<int32_t>(e);
                auto& ev         = lw.experts[e];

                /* Support BOTH split w1/w3 AND stacked w13 [2*I_moe, H_lat/2] packs seamlessly! */
                const std::string w1_nm  = pack::k31_tensor_name(S16_PAT_MOE_EXPERT_W1_PACKED, li, ei);
                const std::string w13_nm = pack::k31_stacked_w13_name(li, ei, false);
                if (const auto* w1_pk = main_pack->tensor_mxfp4(w1_nm)) {
                    const auto* w3_pk = main_pack->tensor_mxfp4(
                        pack::k31_tensor_name(S16_PAT_MOE_EXPERT_W3_PACKED, li, ei));
                    const auto* s1_ent = main_pack->find_entry(
                        pack::k31_tensor_name(S16_PAT_MOE_EXPERT_W1_SCALE, li, ei));
                    const auto* s3_ent = main_pack->find_entry(
                        pack::k31_tensor_name(S16_PAT_MOE_EXPERT_W3_SCALE, li, ei));
                    if (!w3_pk || !s1_ent || !s3_ent) {
                        if (out_err) *out_err = "Missing split w1/w3 tensor on L" + std::to_string(l);
                        return false;
                    }
                    if (!main_pack->decode_scales_row_major(*s1_ent, I_moe, w1_sc_row, lw.decoded_w1_scales[e]) ||
                        !main_pack->decode_scales_row_major(*s3_ent, I_moe, w1_sc_row, lw.decoded_w3_scales[e])) {
                        if (out_err) *out_err = "Failed decoding w1/w3 scales on L" + std::to_string(l);
                        return false;
                    }
                    ev.w1_packed = w1_pk;
                    ev.w3_packed = w3_pk;
                } else if (const auto* w13_pk = main_pack->tensor_mxfp4(w13_nm)) {
                    const auto* s13_ent = main_pack->find_entry(pack::k31_stacked_w13_name(li, ei, true));
                    if (!s13_ent) {
                        if (out_err) *out_err = "Missing stacked w13 scale on L" + std::to_string(l);
                        return false;
                    }
                    const size_t half_pk = static_cast<size_t>(I_moe) * w1_pk_row;
                    lw.unstacked_w1_bufs[e].assign(w13_pk, w13_pk + half_pk);
                    lw.unstacked_w3_bufs[e].assign(w13_pk + half_pk, w13_pk + 2u * half_pk);

                    std::vector<ue8m0_t> s13_all;
                    if (!main_pack->decode_scales_row_major(*s13_ent, 2u * I_moe, w1_sc_row, s13_all)) {
                        if (out_err) *out_err = "Failed decoding stacked w13 scale on L" + std::to_string(l);
                        return false;
                    }
                    const size_t half_sc = static_cast<size_t>(I_moe) * w1_sc_row;
                    lw.decoded_w1_scales[e].assign(s13_all.begin(), s13_all.begin() + half_sc);
                    lw.decoded_w3_scales[e].assign(s13_all.begin() + half_sc, s13_all.end());
                    ev.w1_packed = lw.unstacked_w1_bufs[e].data();
                    ev.w3_packed = lw.unstacked_w3_bufs[e].data();
                } else {
                    if (out_err) *out_err = "Missing expert w1 or w13 packed weight on L" + std::to_string(l);
                    return false;
                }
                ev.w1_scales = lw.decoded_w1_scales[e].data();
                ev.w3_scales = lw.decoded_w3_scales[e].data();

                const auto* w2_pk = main_pack->tensor_mxfp4(
                    pack::k31_tensor_name(S16_PAT_MOE_EXPERT_W2_PACKED, li, ei));
                const auto* s2_ent = main_pack->find_entry(
                    pack::k31_tensor_name(S16_PAT_MOE_EXPERT_W2_SCALE, li, ei));
                if (!w2_pk || !s2_ent ||
                    !main_pack->decode_scales_row_major(*s2_ent, H_lat, w2_sc_row, lw.decoded_w2_scales[e])) {
                    if (out_err) *out_err = "Missing/invalid expert w2 on L" + std::to_string(l);
                    return false;
                }
                ev.w2_packed = w2_pk;
                ev.w2_scales = lw.decoded_w2_scales[e].data();
            }
        }
    }

    /* Optional companion DSpark & Vision views (from dedicated packs or embedded in main_pack) */
    has_dspark_view_ = false;
    if (cfg_.has_dspark) {
        const pack::PackVmmLoader* dp = optional_dspark_pack ? optional_dspark_pack : main_pack;
        std::string derr;
        if (bind_dspark_weights(*dp, cfg_, dspark_view_, true, &derr) ||
            bind_dspark_weights(*dp, cfg_, dspark_view_, false, &derr)) {
            has_dspark_view_ = true;
        }
    }
    has_vision_view_ = false;
    if (cfg_.has_vision) {
        const pack::PackVmmLoader* vp = optional_vision_pack ? optional_vision_pack : main_pack;
        std::string verr;
        if (bind_vision_weights(*vp, cfg_, vision_view_, &verr)) {
            has_vision_view_ = true;
        }
    }

    reset_state(std::min<uint32_t>(cfg_.max_position_embeddings, 4096u));
    initialized_ = true;
    return true;
}

void CpuRefModelRunner::reset_state(uint32_t max_seq_cap) {
    seq_len_      = 0u;
    max_seq_cap_  = std::max<uint32_t>(max_seq_cap, 256u);

    const size_t ssm_elems =
        static_cast<size_t>(cfg_.kda_num_heads) * cfg_.kda_head_dim * cfg_.kda_head_dim;
    const size_t conv_elems = 3u * 3u * static_cast<size_t>(cfg_.kda_proj_dim());
    kda_ssm_.assign(cfg_.num_kda_layers, std::vector<float>(ssm_elems, 0.0f));
    kda_conv_hist_.assign(cfg_.num_kda_layers, std::vector<bf16_t>(conv_elems, bf16_t{0u}));

    // Construct each layer in place, without copying a full temporary KV table.
    mla_kv_.resize(cfg_.num_mla_layers);
    dsa_index_k_.resize(cfg_.num_mla_layers);
    for (uint32_t l = 0; l < cfg_.num_mla_layers; ++l) {
        mla_kv_[l].clear();
        mla_kv_[l].resize(max_seq_cap_);
        dsa_index_k_[l].clear();
        dsa_index_k_[l].resize(max_seq_cap_);
    }

    last_step_tokens_ = 0u;
    last_logits_.clear();
    probe_attn_out_.assign(cfg_.num_hidden_layers, {});
    probe_ffn_out_.assign(cfg_.num_hidden_layers, {});
    probe_attnres_m_.assign(cfg_.num_hidden_layers + 1u, {});
    probe_nvb_.assign(cfg_.num_hidden_layers + 1u, 0u);
    probe_dsa_topk_.assign(cfg_.num_hidden_layers, {});
    latest_taps_5xH_.assign(cfg_.dspark_fusion_in_dim(), bf16_t{0u});
}

bool CpuRefModelRunner::forward_tokens(
    const int32_t* token_ids,
    uint32_t num_tokens,
    bool use_chunkwise_wy_kda,
    std::vector<float>& out_logits_f32,
    const bf16_t* media_visual_embeds,
    uint32_t num_media_embeds,
    std::string* out_err)
{
    if (!initialized_ || !token_ids || num_tokens == 0u) {
        if (out_err) *out_err = "CpuRefModelRunner::forward_tokens: invalid args or uninitialized";
        return false;
    }
    if (seq_len_ + num_tokens > max_seq_cap_) {
        max_seq_cap_ = std::max<uint32_t>(seq_len_ + num_tokens + 256u, max_seq_cap_ * 2u);
        for (auto& v : mla_kv_) v.resize(max_seq_cap_);
        for (auto& v : dsa_index_k_) v.resize(max_seq_cap_);
    }

    const uint32_t H  = cfg_.hidden_size;
    const uint32_t V  = cfg_.vocab_size;
    const uint32_t NB = cfg_.attn_res_num_blocks;

    /* 1. Token embedding lookup (+ optional multimodal <|media_pad|> scatter) */
    std::vector<bf16_t> x_embed(static_cast<size_t>(num_tokens) * H);
    uint32_t media_cursor = 0u;
    for (uint32_t t = 0u; t < num_tokens; ++t) {
        const int32_t tid = token_ids[t];
        bf16_t* dst = x_embed.data() + static_cast<size_t>(t) * H;
        if (media_visual_embeds && tid == cfg_.media_placeholder_token_id &&
            media_cursor < num_media_embeds) {
            std::memcpy(
                dst,
                media_visual_embeds + static_cast<size_t>(media_cursor) * H,
                H * sizeof(bf16_t));
            ++media_cursor;
        } else {
            const uint32_t safe_id =
                (tid >= 0 && static_cast<uint32_t>(tid) < V) ? static_cast<uint32_t>(tid) : 0u;
            std::memcpy(dst, embed_tokens_ + static_cast<size_t>(safe_id) * H, H * sizeof(bf16_t));
        }
    }

    std::vector<int32_t> abs_pos(num_tokens);
    for (uint32_t t = 0u; t < num_tokens; ++t) {
        abs_pos[t] = static_cast<int32_t>(seq_len_ + t);
    }
    const uint32_t total_kv_len = seq_len_ + num_tokens;

    /* 2. AttnResidual stream buffers */
    std::vector<bf16_t> prefix_p(static_cast<size_t>(num_tokens) * H);
    std::vector<bf16_t> bank(static_cast<size_t>(num_tokens) * NB * H, bf16_t{0u});
    std::vector<bf16_t> h_in(static_cast<size_t>(num_tokens) * H);
    std::vector<bf16_t> mix_m(static_cast<size_t>(num_tokens) * H);
    std::vector<bf16_t> attn_out(static_cast<size_t>(num_tokens) * H);
    std::vector<bf16_t> ffn_out(static_cast<size_t>(num_tokens) * H);
    uint32_t nvb = 0u;

    /* 3. Layer 0..L-1 execution */
    for (uint32_t l = 0u; l < cfg_.num_hidden_layers; ++l) {
        const auto& lw = layers_[l];
        if (l == 0u) {
            attn_residual_init_l0_bf16(
                x_embed.data(), lw.input_ln,
                prefix_p.data(), bank.data(), nvb, h_in.data(),
                num_tokens, H, NB, cfg_.rms_norm_eps);
            probe_attnres_m_[0] = x_embed;
            probe_nvb_[0]       = nvb;
        } else {
            const bool write_snap = cfg_.writes_attn_res_bank_pre_attn(l);
            attn_residual_aggregate_bf16(
                ffn_out.data(), prefix_p.data(), bank.data(), nvb,
                write_snap,
                lw.self_res_norm, lw.self_res_proj, lw.input_ln,
                mix_m.data(), h_in.data(),
                num_tokens, H, NB, cfg_.rms_norm_eps);
            probe_attnres_m_[l] = mix_m;
            probe_nvb_[l]       = nvb;

            /* Speculators exports tap the folded layer output, before mixing. */
            const int32_t tap_idx = cfg_.dspark_tap_index(l - 1u);
            if (tap_idx >= 0 && static_cast<uint32_t>(tap_idx) < cfg_.dspark_num_taps) {
                std::memcpy(
                    latest_taps_5xH_.data() + static_cast<size_t>(tap_idx) * H,
                    write_snap ? bank.data() + (static_cast<size_t>(num_tokens - 1u) * NB + nvb - 1u) * H
                               : prefix_p.data() + static_cast<size_t>(num_tokens - 1u) * H,
                    H * sizeof(bf16_t));
            }
        }

        /* Attention sublayer: KDA vs Sparse-MLA + Strict-NoPE DSA */
        if (cfg_.is_kda_layer(l)) {
            const uint32_t k_ord = static_cast<uint32_t>(cfg_.kda_ordinal(l));
            kda_layer_forward_ref(
                h_in.data(), lw.kda,
                nullptr, use_chunkwise_wy_kda, true,
                kda_ssm_[k_ord].data(), kda_conv_hist_[k_ord].data(),
                attn_out.data(), num_tokens, cfg_);
        } else {
            const uint32_t m_ord = static_cast<uint32_t>(cfg_.mla_ordinal(l));
            /* Precompute c_q_normed for DSA indexer */
            std::vector<float> cq_f32(static_cast<size_t>(num_tokens) * cfg_.q_lora_rank);
            gemm_bf16_f32(h_in.data(), lw.mla_q_a_proj, cq_f32.data(), num_tokens, cfg_.q_lora_rank, H);
            std::vector<bf16_t> cq_bf16(cq_f32.size());
            for (size_t i = 0u; i < cq_f32.size(); ++i) cq_bf16[i] = bf16_t::from_float(cq_f32[i]);
            rmsnorm_bf16(
                cq_bf16.data(), lw.mla_q_a_ln, cq_bf16.data(),
                num_tokens, cfg_.q_lora_rank, cfg_.rms_norm_eps);

            std::vector<int32_t> topk(static_cast<size_t>(num_tokens) * cfg_.dsa_index_topk, -1);
            dsa_indexer_nope_topk_ref(
                h_in.data(), cq_bf16.data(),
                lw.dsa_wq_b, lw.dsa_wk, lw.dsa_w_proj,
                lw.dsa_k_norm_gamma.data(), lw.dsa_k_norm_beta.data(),
                dsa_index_k_[m_ord].data(), abs_pos.data(), topk.data(),
                num_tokens, total_kv_len, cfg_);
            probe_dsa_topk_[l] = topk;

            sparse_mla_nope_forward_ref(
                h_in.data(),
                lw.mla_q_a_proj, lw.mla_q_a_ln, lw.mla_q_b_proj,
                lw.mla_kv_a_proj, lw.mla_kv_a_ln, lw.mla_kv_b_proj,
                lw.mla_g_proj, lw.mla_o_proj,
                mla_kv_[m_ord].data(), topk.data(), abs_pos.data(),
                attn_out.data(), num_tokens, cfg_);
        }
        probe_attn_out_[l] = attn_out;

        /* Pre-FFN AttnResidual aggregation (never writes bank snapshot!) */
        attn_residual_aggregate_bf16(
            attn_out.data(), prefix_p.data(), bank.data(), nvb,
            false,
            lw.mlp_res_norm, lw.mlp_res_proj, lw.post_attn_ln,
            nullptr, h_in.data(),
            num_tokens, H, NB, cfg_.rms_norm_eps);

        /* FFN sublayer: L0 Dense SiTU MLP vs L1..L92 Latent MoE */
        if (cfg_.is_dense_mlp_layer(l)) {
            dense_situ_mlp_forward_ref(
                h_in.data(), lw.dense_gate, lw.dense_up, lw.dense_down,
                ffn_out.data(), num_tokens, H, cfg_.intermediate_size,
                cfg_.situ_beta, cfg_.situ_linear_beta);
        } else {
            latent_moe_forward_ref(
                h_in.data(),
                lw.moe_gate_w, lw.moe_corr_bias,
                lw.moe_down_proj, lw.moe_norm_w, lw.moe_up_proj,
                lw.experts.data(),
                lw.moe_sh_gate, lw.moe_sh_up, lw.moe_sh_down,
                ffn_out.data(), num_tokens, cfg_);
        }
        probe_ffn_out_[l] = ffn_out;
    }

    /* 4. Final output AttnResidual + final RMSNorm + LM Head */
    attn_residual_aggregate_bf16(
        ffn_out.data(), prefix_p.data(), bank.data(), nvb,
        false,
        out_res_norm_, out_res_proj_, final_norm_,
        mix_m.data(), h_in.data(),
        num_tokens, H, NB, cfg_.rms_norm_eps);

    probe_attnres_m_[cfg_.num_hidden_layers] = mix_m;
    probe_nvb_[cfg_.num_hidden_layers]       = nvb;

    /* The final layer also contributes its prefix before output aggregation. */
    const int32_t final_tap = cfg_.dspark_tap_index(cfg_.num_hidden_layers - 1u);
    if (final_tap >= 0 && static_cast<uint32_t>(final_tap) < cfg_.dspark_num_taps) {
        std::memcpy(
            latest_taps_5xH_.data() + static_cast<size_t>(final_tap) * H,
            prefix_p.data() + static_cast<size_t>(num_tokens - 1u) * H,
            H * sizeof(bf16_t));
    }

    out_logits_f32.resize(static_cast<size_t>(num_tokens) * V);
    gemm_bf16_f32(h_in.data(), lm_head_, out_logits_f32.data(), num_tokens, V, H);

    last_step_tokens_ = num_tokens;
    last_logits_      = out_logits_f32;
    seq_len_          += num_tokens;
    return true;
}

bool CpuRefModelRunner::forward_and_verify_tree(
    const WireTreeCmd& tree_cmd,
    TreeVerifyOutcome& out_outcome,
    std::vector<float>* out_all_tree_logits,
    std::string* out_err)
{
    if (!initialized_ || !tree_cmd.validate_topology()) {
        if (out_err) *out_err = "CpuRefModelRunner::forward_and_verify_tree: invalid tree topology";
        return false;
    }

    const uint16_t W  = tree_cmd.num_nodes;
    const uint32_t H  = cfg_.hidden_size;
    const uint32_t V  = cfg_.vocab_size;
    const uint32_t NB = cfg_.attn_res_num_blocks;
    const uint32_t Nh_kda = cfg_.kda_num_heads;
    const uint32_t D_kda  = cfg_.kda_head_dim;
    const uint32_t P_kda  = Nh_kda * D_kda;

    if (seq_len_ + W + 32u > max_seq_cap_) {
        max_seq_cap_ = std::max<uint32_t>(seq_len_ + W + 256u, max_seq_cap_ * 2u);
        for (auto& v : mla_kv_) v.resize(max_seq_cap_);
        for (auto& v : dsa_index_k_) v.resize(max_seq_cap_);
    }

    std::vector<int16_t> parents(W);
    std::vector<bf16_t> x_embed(static_cast<size_t>(W) * H);
    for (uint16_t i = 0u; i < W; ++i) {
        parents[i] = tree_cmd.nodes[i].parent_idx;
        const int32_t tid = tree_cmd.nodes[i].token_id;
        const uint32_t safe_id =
            (tid >= 0 && static_cast<uint32_t>(tid) < V) ? static_cast<uint32_t>(tid) : 0u;
        std::memcpy(
            x_embed.data() + static_cast<size_t>(i) * H,
            embed_tokens_ + static_cast<size_t>(safe_id) * H,
            H * sizeof(bf16_t));
    }

    /* Per-KDA-layer rank-1 delta logs for 0-ULP Delta-Log Replay Tree Commit */
    std::vector<std::vector<float>>  log_k_hat(cfg_.num_kda_layers);
    std::vector<std::vector<float>>  log_v(cfg_.num_kda_layers);
    std::vector<std::vector<float>>  log_g(cfg_.num_kda_layers);
    std::vector<std::vector<float>>  log_beta(cfg_.num_kda_layers);
    std::vector<std::vector<bf16_t>> log_raw_qkv(cfg_.num_kda_layers);

    /* Per-MLA-layer per-tree-node KV & DSA entries for branch-isolated commit */
    std::vector<std::vector<MlaFp8TokenEntry>>    tree_mla_entries(cfg_.num_mla_layers, std::vector<MlaFp8TokenEntry>(W));
    std::vector<std::vector<DsaIndexKTokenEntry>> tree_dsa_entries(cfg_.num_mla_layers, std::vector<DsaIndexKTokenEntry>(W));

    std::vector<bf16_t> prefix_p(static_cast<size_t>(W) * H);
    std::vector<bf16_t> bank(static_cast<size_t>(W) * NB * H, bf16_t{0u});
    std::vector<bf16_t> h_in(static_cast<size_t>(W) * H);
    std::vector<bf16_t> mix_m(static_cast<size_t>(W) * H);
    std::vector<bf16_t> attn_out(static_cast<size_t>(W) * H);
    std::vector<bf16_t> ffn_out(static_cast<size_t>(W) * H);
    std::vector<bf16_t> all_taps_W(static_cast<size_t>(W) * cfg_.dspark_fusion_in_dim(), bf16_t{0u});
    uint32_t nvb = 0u;

    for (uint32_t l = 0u; l < cfg_.num_hidden_layers; ++l) {
        const auto& lw = layers_[l];
        if (l == 0u) {
            attn_residual_init_l0_bf16(
                x_embed.data(), lw.input_ln,
                prefix_p.data(), bank.data(), nvb, h_in.data(),
                W, H, NB, cfg_.rms_norm_eps);
        } else {
            const bool write_snap = cfg_.writes_attn_res_bank_pre_attn(l);
            attn_residual_aggregate_bf16(
                ffn_out.data(), prefix_p.data(), bank.data(), nvb,
                write_snap,
                lw.self_res_norm, lw.self_res_proj, lw.input_ln,
                mix_m.data(), h_in.data(),
                W, H, NB, cfg_.rms_norm_eps);

            const int32_t tap_idx = cfg_.dspark_tap_index(l - 1u);
            if (tap_idx >= 0 && static_cast<uint32_t>(tap_idx) < cfg_.dspark_num_taps) {
                for (uint16_t i = 0u; i < W; ++i) {
                    std::memcpy(
                        all_taps_W.data() + (static_cast<size_t>(i) * cfg_.dspark_num_taps + static_cast<size_t>(tap_idx)) * H,
                        write_snap ? bank.data() + (static_cast<size_t>(i) * NB + nvb - 1u) * H
                                   : prefix_p.data() + static_cast<size_t>(i) * H,
                        H * sizeof(bf16_t));
                }
            }
        }

        if (cfg_.is_kda_layer(l)) {
            const uint32_t k_ord = static_cast<uint32_t>(cfg_.kda_ordinal(l));
            log_k_hat[k_ord].resize(static_cast<size_t>(W) * P_kda);
            log_v[k_ord].resize(static_cast<size_t>(W) * P_kda);
            log_g[k_ord].resize(static_cast<size_t>(W) * P_kda);
            log_beta[k_ord].resize(static_cast<size_t>(W) * Nh_kda);
            log_raw_qkv[k_ord].resize(static_cast<size_t>(W) * 3u * P_kda);

            kda_layer_forward_ref(
                h_in.data(), lw.kda,
                parents.data(), false, false, /* committed_ssm NOT mutated during tree verify! */
                kda_ssm_[k_ord].data(), kda_conv_hist_[k_ord].data(),
                attn_out.data(), W, cfg_,
                log_k_hat[k_ord].data(), log_v[k_ord].data(),
                log_g[k_ord].data(), log_beta[k_ord].data(),
                log_raw_qkv[k_ord].data());
        } else {
            const uint32_t m_ord = static_cast<uint32_t>(cfg_.mla_ordinal(l));
            /* Branch-isolated causal ancestor evaluation per tree node */
            for (uint16_t i = 0u; i < W; ++i) {
                uint16_t anc_path[kMaxWireTreeNodes]{};
                const uint32_t anc_len = tree_cmd.extract_root_to_leaf_path(i, anc_path);
                for (uint32_t s = 0u; s + 1u < anc_len; ++s) {
                    mla_kv_[m_ord][seq_len_ + s]      = tree_mla_entries[m_ord][anc_path[s]];
                    dsa_index_k_[m_ord][seq_len_ + s] = tree_dsa_entries[m_ord][anc_path[s]];
                }
                const int32_t node_pos       = static_cast<int32_t>(seq_len_ + anc_len - 1u);
                const uint32_t node_kv_total = static_cast<uint32_t>(node_pos + 1);
                const bf16_t* hi             = h_in.data() + static_cast<size_t>(i) * H;

                std::vector<float> cq_f32(cfg_.q_lora_rank);
                gemm_bf16_f32(hi, lw.mla_q_a_proj, cq_f32.data(), 1u, cfg_.q_lora_rank, H);
                std::vector<bf16_t> cq_bf16(cfg_.q_lora_rank);
                for (uint32_t r = 0u; r < cfg_.q_lora_rank; ++r) cq_bf16[r] = bf16_t::from_float(cq_f32[r]);
                rmsnorm_bf16(cq_bf16.data(), lw.mla_q_a_ln, cq_bf16.data(), 1u, cfg_.q_lora_rank, cfg_.rms_norm_eps);

                std::vector<int32_t> topk(cfg_.dsa_index_topk, -1);
                dsa_indexer_nope_topk_ref(
                    hi, cq_bf16.data(),
                    lw.dsa_wq_b, lw.dsa_wk, lw.dsa_w_proj,
                    lw.dsa_k_norm_gamma.data(), lw.dsa_k_norm_beta.data(),
                    dsa_index_k_[m_ord].data(), &node_pos, topk.data(),
                    1u, node_kv_total, cfg_);

                sparse_mla_nope_forward_ref(
                    hi,
                    lw.mla_q_a_proj, lw.mla_q_a_ln, lw.mla_q_b_proj,
                    lw.mla_kv_a_proj, lw.mla_kv_a_ln, lw.mla_kv_b_proj,
                    lw.mla_g_proj, lw.mla_o_proj,
                    mla_kv_[m_ord].data(), topk.data(), &node_pos,
                    attn_out.data() + static_cast<size_t>(i) * H,
                    1u, cfg_);

                tree_mla_entries[m_ord][i] = mla_kv_[m_ord][static_cast<size_t>(node_pos)];
                tree_dsa_entries[m_ord][i] = dsa_index_k_[m_ord][static_cast<size_t>(node_pos)];
            }
        }

        attn_residual_aggregate_bf16(
            attn_out.data(), prefix_p.data(), bank.data(), nvb,
            false,
            lw.mlp_res_norm, lw.mlp_res_proj, lw.post_attn_ln,
            nullptr, h_in.data(),
            W, H, NB, cfg_.rms_norm_eps);

        if (cfg_.is_dense_mlp_layer(l)) {
            dense_situ_mlp_forward_ref(
                h_in.data(), lw.dense_gate, lw.dense_up, lw.dense_down,
                ffn_out.data(), W, H, cfg_.intermediate_size,
                cfg_.situ_beta, cfg_.situ_linear_beta);
        } else {
            latent_moe_forward_ref(
                h_in.data(),
                lw.moe_gate_w, lw.moe_corr_bias,
                lw.moe_down_proj, lw.moe_norm_w, lw.moe_up_proj,
                lw.experts.data(),
                lw.moe_sh_gate, lw.moe_sh_up, lw.moe_sh_down,
                ffn_out.data(), W, cfg_);
        }
    }

    attn_residual_aggregate_bf16(
        ffn_out.data(), prefix_p.data(), bank.data(), nvb,
        false,
        out_res_norm_, out_res_proj_, final_norm_,
        mix_m.data(), h_in.data(),
        W, H, NB, cfg_.rms_norm_eps);

    const int32_t final_tap = cfg_.dspark_tap_index(cfg_.num_hidden_layers - 1u);
    if (final_tap >= 0 && static_cast<uint32_t>(final_tap) < cfg_.dspark_num_taps) {
        for (uint16_t i = 0u; i < W; ++i) {
            std::memcpy(
                all_taps_W.data() + (static_cast<size_t>(i) * cfg_.dspark_num_taps + static_cast<size_t>(final_tap)) * H,
                prefix_p.data() + static_cast<size_t>(i) * H,
                H * sizeof(bf16_t));
        }
    }

    std::vector<float> tree_logits(static_cast<size_t>(W) * V);
    gemm_bf16_f32(h_in.data(), lm_head_, tree_logits.data(), W, V, H);
    if (out_all_tree_logits) *out_all_tree_logits = tree_logits;

    /* Verify speculative tree & commit ONLY the tau accepted root-to-leaf path nodes! */
    out_outcome = verify_speculative_tree_ref(tree_cmd, tree_logits.data(), V);
    uint16_t acc_path[kMaxWireTreeNodes]{};
    const uint32_t tau = tree_cmd.extract_root_to_leaf_path(out_outcome.accepted_leaf_idx, acc_path);

    /* 1. Delta-Log Replay KDA Tree Commit across all KDA layers & heads */
    std::vector<float>  head_k(static_cast<size_t>(W) * D_kda);
    std::vector<float>  head_v(static_cast<size_t>(W) * D_kda);
    std::vector<float>  head_g(static_cast<size_t>(W) * D_kda);
    std::vector<float>  head_beta(W);
    std::vector<bf16_t> head_raw_qkv(static_cast<size_t>(W) * 3u * D_kda);
    std::vector<bf16_t> head_conv_hist(3u * 3u * D_kda);

    for (uint32_t k_ord = 0u; k_ord < cfg_.num_kda_layers; ++k_ord) {
        for (uint32_t h = 0u; h < Nh_kda; ++h) {
            for (uint16_t i = 0u; i < W; ++i) {
                const size_t ih = static_cast<size_t>(i) * Nh_kda + h;
                std::memcpy(head_k.data() + static_cast<size_t>(i) * D_kda, log_k_hat[k_ord].data() + ih * D_kda, D_kda * sizeof(float));
                std::memcpy(head_v.data() + static_cast<size_t>(i) * D_kda, log_v[k_ord].data() + ih * D_kda, D_kda * sizeof(float));
                std::memcpy(head_g.data() + static_cast<size_t>(i) * D_kda, log_g[k_ord].data() + ih * D_kda, D_kda * sizeof(float));
                head_beta[i] = log_beta[k_ord][ih];
                for (uint32_t ch = 0u; ch < 3u; ++ch) {
                    std::memcpy(
                        head_raw_qkv.data() + (static_cast<size_t>(i) * 3u + ch) * D_kda,
                        log_raw_qkv[k_ord].data() + (static_cast<size_t>(i) * 3u + ch) * P_kda + static_cast<size_t>(h) * D_kda,
                        D_kda * sizeof(bf16_t));
                }
            }
            for (uint32_t ch = 0u; ch < 3u; ++ch) {
                for (uint32_t step_h = 0u; step_h < 3u; ++step_h) {
                    std::memcpy(
                        head_conv_hist.data() + (ch * 3u + step_h) * D_kda,
                        kda_conv_hist_[k_ord].data() + (ch * 3u + step_h) * P_kda + static_cast<size_t>(h) * D_kda,
                        D_kda * sizeof(bf16_t));
                }
            }

            KdaDeltaLogSlotManager::replay_accepted_path_single_head(
                kda_ssm_[k_ord].data() + static_cast<size_t>(h) * D_kda * D_kda,
                head_conv_hist.data(),
                D_kda, 3u,
                acc_path, tau,
                head_k.data(), head_v.data(), head_g.data(), head_beta.data(),
                head_raw_qkv.data());

            for (uint32_t ch = 0u; ch < 3u; ++ch) {
                for (uint32_t step_h = 0u; step_h < 3u; ++step_h) {
                    std::memcpy(
                        kda_conv_hist_[k_ord].data() + (ch * 3u + step_h) * P_kda + static_cast<size_t>(h) * D_kda,
                        head_conv_hist.data() + (ch * 3u + step_h) * D_kda,
                        D_kda * sizeof(bf16_t));
                }
            }
        }
    }

    /* 2. Commit accepted path MLA & DSA KV entries + capture accepted leaf's DSpark taps */
    for (uint32_t m_ord = 0u; m_ord < cfg_.num_mla_layers; ++m_ord) {
        for (uint32_t s = 0u; s < tau; ++s) {
            mla_kv_[m_ord][seq_len_ + s]      = tree_mla_entries[m_ord][acc_path[s]];
            dsa_index_k_[m_ord][seq_len_ + s] = tree_dsa_entries[m_ord][acc_path[s]];
        }
    }

    if (cfg_.has_dspark && cfg_.dspark_fusion_in_dim() > 0u) {
        std::memcpy(
            latest_taps_5xH_.data(),
            all_taps_W.data() + static_cast<size_t>(out_outcome.accepted_leaf_idx) * cfg_.dspark_fusion_in_dim(),
            cfg_.dspark_fusion_in_dim() * sizeof(bf16_t));
    }

    last_step_tokens_ = 1u;
    last_logits_.assign(
        tree_logits.data() + static_cast<size_t>(out_outcome.accepted_leaf_idx) * V,
        tree_logits.data() + static_cast<size_t>(out_outcome.accepted_leaf_idx + 1u) * V);
    seq_len_ += tau;
    return true;
}

s16_status_t CpuRefModelRunner::query_parity_probe(s16_parity_probe_t& p) const {
    if (!initialized_) return S16_ERR_INVALID_ARG;

    auto finalize_stats = [&](const float* src, size_t count, uint32_t nvb_val) {
        double sq = 0.0;
        float mx  = 0.0f;
        uint64_t fnv = 14695981039346656037ULL;
        for (size_t i = 0u; i < count; ++i) {
            const float v = src[i];
            sq += static_cast<double>(v) * static_cast<double>(v);
            const float av = std::fabs(v);
            if (av > mx) mx = av;
            uint32_t bits = 0u;
            std::memcpy(&bits, &v, sizeof(uint32_t));
            for (unsigned b = 0u; b < 4u; ++b) {
                fnv ^= static_cast<uint64_t>((bits >> (b * 8u)) & 0xFFu);
                fnv *= 1099511628211ULL;
            }
        }
        p.l2_norm       = std::sqrt(sq);
        p.max_abs_val   = mx;
        p.attn_res_nvb  = nvb_val;
        p.state_fnv1a64 = fnv;
        const size_t n_copy = (p.out_f32_buf && p.out_buf_elems > 0u)
                                  ? std::min<size_t>(count, static_cast<size_t>(p.out_buf_elems))
                                  : 0u;
        if (n_copy > 0u) {
            std::memcpy(p.out_f32_buf, src, n_copy * sizeof(float));
        }
        p.written_elems = n_copy;
    };

    const uint32_t tok_idx =
        (p.token_pos >= 0 && static_cast<uint32_t>(p.token_pos) < last_step_tokens_)
            ? static_cast<uint32_t>(p.token_pos)
            : (last_step_tokens_ > 0u ? last_step_tokens_ - 1u : 0u);

    if (p.probe_kind == S16_PROBE_FINAL_LOGITS) {
        if (last_logits_.empty()) return S16_ERR_NOT_FOUND;
        const float* row = last_logits_.data() + static_cast<size_t>(tok_idx) * cfg_.vocab_size;
        finalize_stats(row, cfg_.vocab_size, probe_nvb_.back());
        return S16_OK;
    }

    if (p.layer_idx < 0 || static_cast<uint32_t>(p.layer_idx) >= cfg_.num_hidden_layers) {
        return S16_ERR_INVALID_ARG;
    }
    const uint32_t l = static_cast<uint32_t>(p.layer_idx);
    const uint32_t H = cfg_.hidden_size;

    if (p.probe_kind == S16_PROBE_LAYER_ATTN_OUT || p.probe_kind == S16_PROBE_LAYER_FFN_OUT ||
        p.probe_kind == S16_PROBE_ATTNRES_MIXTURE) {
        const auto& vec_bf16 =
            (p.probe_kind == S16_PROBE_LAYER_ATTN_OUT) ? probe_attn_out_[l]
          : (p.probe_kind == S16_PROBE_LAYER_FFN_OUT)  ? probe_ffn_out_[l]
                                                       : probe_attnres_m_[l];
        if (vec_bf16.empty()) return S16_ERR_NOT_FOUND;
        std::vector<float> tmp(H);
        const bf16_t* src = vec_bf16.data() + static_cast<size_t>(tok_idx) * H;
        for (uint32_t i = 0u; i < H; ++i) tmp[i] = src[i].to_float();
        finalize_stats(tmp.data(), H, probe_nvb_[l]);
        return S16_OK;
    }

    if (p.probe_kind == S16_PROBE_KDA_SSM_STATE) {
        if (!cfg_.is_kda_layer(l)) return S16_ERR_INVALID_ARG;
        const uint32_t k_ord = static_cast<uint32_t>(cfg_.kda_ordinal(l));
        finalize_stats(kda_ssm_[k_ord].data(), kda_ssm_[k_ord].size(), probe_nvb_[l]);
        return S16_OK;
    }

    if (p.probe_kind == S16_PROBE_DSA_TOPK_INDICES) {
        if (!cfg_.is_mla_layer(l) || probe_dsa_topk_[l].empty()) return S16_ERR_NOT_FOUND;
        const uint32_t K = cfg_.dsa_index_topk;
        std::vector<float> tmp(K);
        const int32_t* src = probe_dsa_topk_[l].data() + static_cast<size_t>(tok_idx) * K;
        for (uint32_t i = 0u; i < K; ++i) tmp[i] = static_cast<float>(src[i]);
        finalize_stats(tmp.data(), K, probe_nvb_[l]);
        return S16_OK;
    }

    return S16_ERR_INVALID_ARG;
}

bool CpuRefModelRunner::draft_with_dspark(
    int32_t anchor_token_id,
    uint32_t gamma_steps,
    DSparkDraftOutput& out_draft) const
{
    if (!initialized_ || !has_dspark_view_ || latest_taps_5xH_.empty()) return false;
    dspark_draft_block_ref(
        cfg_, dspark_view_, embed_tokens_, lm_head_,
        anchor_token_id, static_cast<int32_t>(seq_len_),
        latest_taps_5xH_.data(), gamma_steps, out_draft);
    return !out_draft.draft_tokens.empty();
}

bool CpuRefModelRunner::encode_vision(
    const float* rgb_norm_chw_t,
    uint32_t temporal_frames,
    uint32_t height_px,
    uint32_t width_px,
    std::vector<bf16_t>& out_visual_embeds) const
{
    if (!initialized_ || !has_vision_view_ || !rgb_norm_chw_t) return false;
    const uint32_t P  = cfg_.vt_patch_size;
    const uint32_t MK = cfg_.mm_merge_kernel;
    if (P == 0u || MK == 0u) return false;
    const uint32_t H_m = (height_px / P) / MK;
    const uint32_t W_m = (width_px / P) / MK;
    const uint32_t N_m = H_m * W_m;
    if (N_m == 0u) return false;
    out_visual_embeds.resize(static_cast<size_t>(N_m) * cfg_.hidden_size);
    moonvit3d_encode_image_ref(
        rgb_norm_chw_t, temporal_frames, height_px, width_px,
        &vision_view_, out_visual_embeds.data(), cfg_);
    return true;
}

} // namespace s16::cpu_ref
