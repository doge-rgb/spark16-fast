#include "s16_spec_planner.hpp"

#include <algorithm>
#include <array>
#include <cmath>
#include <cstring>
#include <limits>
#include <numeric>

#include "s16_cpu_ref.hpp"
#include "s16_fast.h"
#include "s16_gpu_engine.cuh"
#include "s16_pack.h"
#include "s16_pack_loader.hpp"
#include "s16_rdma.hpp"

namespace s16::engine {

namespace {

inline uint64_t splitmix64(uint64_t x) noexcept {
    x += 0x9E3779B97F4A7C15ULL;
    x = (x ^ (x >> 30u)) * 0xBF58476D1CE4E5B9ULL;
    x = (x ^ (x >> 27u)) * 0x94D049BB133111EBULL;
    return x ^ (x >> 31u);
}

inline float seeded_f32(
    uint64_t seed,
    uint32_t pat_id,
    int32_t layer_idx,
    int32_t expert_idx,
    size_t global_r,
    size_t global_c,
    float scale) noexcept
{
    uint64_t k = seed ^ (static_cast<uint64_t>(pat_id + 1u) * 0x9E3779B97F4A7C15ULL);
    k ^= static_cast<uint64_t>(static_cast<uint32_t>(layer_idx + 17)) * 0xBF58476D1CE4E5B9ULL;
    k ^= static_cast<uint64_t>(static_cast<uint32_t>(expert_idx + 31)) * 0x94D049BB133111EBULL;
    k ^= static_cast<uint64_t>(global_r) * 1315423911ULL + static_cast<uint64_t>(global_c) * 2654435761ULL;
    const uint64_t h = splitmix64(k);
    const float u = (static_cast<float>(h & 0xFFFFu) / 32767.5f) - 1.0f;
    return u * scale;
}

inline bf16_t seeded_bf16(
    uint64_t seed,
    uint32_t pat_id,
    int32_t layer_idx,
    int32_t expert_idx,
    size_t global_r,
    size_t global_c,
    float scale) noexcept
{
    return bf16_t::from_float(seeded_f32(seed, pat_id, layer_idx, expert_idx, global_r, global_c, scale));
}

inline void quantize_mla_token(
    const float* c_kv_normed, /* [R_kv] */
    const float* k_pe,        /* [D_pe] */
    uint32_t kv_lora_rank,
    uint32_t qk_rope_dim,
    MlaFp8TokenEntry& out) noexcept
{
    std::memset(&out, 0, sizeof(out));
    const uint32_t blocks = (kv_lora_rank + 127u) / 128u;
    for (uint32_t b = 0u; b < blocks && b < 4u; ++b) {
        const uint32_t base = b * 128u;
        const uint32_t cnt  = std::min<uint32_t>(128u, kv_lora_rank - base);
        float amax = 0.0f;
        for (uint32_t i = 0u; i < cnt; ++i) {
            const float a = std::fabs(c_kv_normed[base + i]);
            if (a > amax) amax = a;
        }
        const float scale = (amax > 0.0f) ? (amax / fp8_e4m3_t::kMaxFinite) : 1.0f;
        const float inv   = 1.0f / scale;
        out.c_kv_scales[b] = scale;
        for (uint32_t i = 0u; i < cnt; ++i) {
            out.c_kv[base + i] = fp8_e4m3_t::from_float_sat(c_kv_normed[base + i] * inv);
        }
    }
    for (uint32_t i = 0u; i < qk_rope_dim && i < S16_K31_QK_ROPE_HEAD_DIM; ++i) {
        out.k_pe[i] = bf16_t::from_float(k_pe[i]);
    }
}

inline void dequantize_mla_token(
    const MlaFp8TokenEntry& in,
    uint32_t kv_lora_rank,
    uint32_t qk_rope_dim,
    float* out_c_kv,
    float* out_k_pe) noexcept
{
    for (uint32_t i = 0u; i < kv_lora_rank; ++i) {
        const float sc = in.c_kv_scales[i / 128u];
        out_c_kv[i] = in.c_kv[i].to_float() * sc;
    }
    for (uint32_t i = 0u; i < qk_rope_dim; ++i) {
        out_k_pe[i] = in.k_pe[i].to_float();
    }
}

inline void quantize_dsa_index_k(
    const float* k_idx_normed,
    uint32_t idx_dim,
    DsaIndexKTokenEntry& out) noexcept
{
    std::memset(&out, 0, sizeof(out));
    float amax = 0.0f;
    for (uint32_t i = 0u; i < idx_dim; ++i) {
        const float a = std::fabs(k_idx_normed[i]);
        if (a > amax) amax = a;
    }
    const float scale = (amax > 0.0f) ? (amax / fp8_e4m3_t::kMaxFinite) : 1.0f;
    const float inv   = 1.0f / scale;
    out.k_idx_scale = scale;
    for (uint32_t i = 0u; i < idx_dim; ++i) {
        out.k_idx[i] = fp8_e4m3_t::from_float_sat(k_idx_normed[i] * inv);
    }
}

} // namespace

/* ============================================================================
 * 1. ShardedModelWeights: Deterministic Seeded Init & .s16p Loader
 * ============================================================================ */

void ShardedModelWeights::build_certified_lm_head(const S16ModelConfig& cfg) {
    const uint32_t H     = cfg.hidden_size;
    const uint32_t V_loc = static_cast<uint32_t>(lm_head_vocab_shard.size() / H);
    const uint32_t KB    = H / 32u;

    certified_lm_head.vocab_local = V_loc;
    certified_lm_head.hidden_size = H;
    certified_lm_head.k_blocks    = KB;
    certified_lm_head.q4_packed.resize(static_cast<size_t>(V_loc) * (H / 2u));
    certified_lm_head.q4_scales.resize(static_cast<size_t>(V_loc) * KB);
    certified_lm_head.residual_l2.resize(V_loc, 0.0f);

    float blk_in[32]{};
    float blk_deq[32]{};
    for (uint32_t v = 0u; v < V_loc; ++v) {
        const bf16_t* row = lm_head_vocab_shard.data() + static_cast<size_t>(v) * H;
        double res_sq = 0.0;
        for (uint32_t b = 0u; b < KB; ++b) {
            for (uint32_t i = 0u; i < 32u; ++i) {
                blk_in[i] = row[b * 32u + i].to_float();
            }
            mxfp4_e2m1x2_t* pk = certified_lm_head.q4_packed.data() +
                                 static_cast<size_t>(v) * (H / 2u) + static_cast<size_t>(b) * 16u;
            ue8m0_t& sc = certified_lm_head.q4_scales[static_cast<size_t>(v) * KB + b];
            quantize_mxfp4_block32(blk_in, pk, sc);
            dequantize_mxfp4_block32(pk, sc, blk_deq);
            for (uint32_t i = 0u; i < 32u; ++i) {
                const double diff = static_cast<double>(blk_in[i]) - static_cast<double>(blk_deq[i]);
                res_sq += diff * diff;
            }
        }
        /* Multiply by (1 + 1e-4) safety factor so FP32 rounding never underestimates upper bound */
        certified_lm_head.residual_l2[v] = static_cast<float>(std::sqrt(res_sq) * 1.0001);
    }
}

void ShardedModelWeights::init_from_seed(
    const S16ModelConfig& cfg,
    uint32_t my_rank,
    uint32_t world_sz,
    uint32_t ep_sz,
    uint32_t moe_tp_sz,
    uint64_t seed)
{
    rank        = my_rank;
    world_size  = (world_sz > 0u) ? world_sz : 1u;
    ep_size     = (ep_sz > 0u) ? ep_sz : world_size;
    moe_tp_size = (moe_tp_sz > 0u) ? moe_tp_sz : 1u;
    pack_digest = splitmix64(seed ^ (static_cast<uint64_t>(cfg.num_hidden_layers) << 16u) ^ cfg.vocab_size);

    const uint32_t W     = world_size;
    const uint32_t H     = cfg.hidden_size;
    const uint32_t V_loc = cfg.vocab_size / W;
    const uint32_t V_off = my_rank * V_loc;
    const float sc_h     = 0.6f / std::sqrt(static_cast<float>(H));

    auto fill_mat = [&](std::vector<bf16_t>& dst, uint32_t pat, int32_t L,
                        size_t r_off, size_t rows, size_t c_off, size_t cols, float sc) {
        dst.resize(rows * cols);
        for (size_t r = 0u; r < rows; ++r) {
            for (size_t c = 0u; c < cols; ++c) {
                dst[r * cols + c] = seeded_bf16(seed, pat, L, -1, r_off + r, c_off + c, sc);
            }
        }
    };
    auto fill_norm = [&](std::vector<bf16_t>& dst, uint32_t pat, int32_t L, size_t dim) {
        dst.resize(dim);
        for (size_t i = 0u; i < dim; ++i) {
            const float delta = seeded_f32(seed, pat, L, -1, 0u, i, 0.1f);
            dst[i] = bf16_t::from_float(1.0f + delta);
        }
    };

    fill_mat(embed_vocab_shard, S16_PAT_EMBED_TOKENS, -1, V_off, V_loc, 0u, H, 0.15f);
    fill_norm(output_attn_res_norm, S16_PAT_OUTPUT_ATTN_RES_NORM, -1, H);
    fill_mat(output_attn_res_proj, S16_PAT_OUTPUT_ATTN_RES_PROJ, -1, 0u, 1u, 0u, H, sc_h);
    fill_norm(final_norm, S16_PAT_FINAL_NORM, -1, H);
    fill_mat(lm_head_vocab_shard, S16_PAT_LM_HEAD, -1, V_off, V_loc, 0u, H, sc_h);

    layers.resize(cfg.num_hidden_layers);
    for (uint32_t l = 0u; l < cfg.num_hidden_layers; ++l) {
        auto& ly = layers[l];
        const int32_t L = static_cast<int32_t>(l);
        fill_norm(ly.input_layernorm, S16_PAT_LAYER_INPUT_LAYERNORM, L, H);
        fill_norm(ly.post_attention_layernorm, S16_PAT_LAYER_POST_ATTN_LAYERNORM, L, H);
        fill_norm(ly.self_attn_res_norm, S16_PAT_LAYER_SELF_ATTN_RES_NORM, L, H);
        fill_mat(ly.self_attn_res_proj, S16_PAT_LAYER_SELF_ATTN_RES_PROJ, L, 0u, 1u, 0u, H, sc_h);
        fill_norm(ly.mlp_res_norm, S16_PAT_LAYER_MLP_RES_NORM, L, H);
        fill_mat(ly.mlp_res_proj, S16_PAT_LAYER_MLP_RES_PROJ, L, 0u, 1u, 0u, H, sc_h);

        if (cfg.is_kda_layer(l)) {
            const uint32_t H_loc = cfg.kda_num_heads / W;
            const uint32_t D_kda = cfg.kda_head_dim;
            const uint32_t P_loc = H_loc * D_kda;
            const uint32_t P_off = my_rank * P_loc;
            const uint32_t Rf    = cfg.kda_forget_rank;
            const uint32_t Rf_loc = Rf / W;

            fill_mat(ly.attn_g_proj, S16_PAT_ATTN_G_PROJ, L, P_off, P_loc, 0u, H, sc_h);
            fill_mat(ly.attn_o_proj, S16_PAT_ATTN_O_PROJ, L, 0u, H, P_off, P_loc,
                     0.5f / std::sqrt(static_cast<float>(cfg.kda_proj_dim())));
            fill_mat(ly.kda_q_proj, S16_PAT_KDA_Q_PROJ, L, P_off, P_loc, 0u, H, sc_h);
            fill_mat(ly.kda_k_proj, S16_PAT_KDA_K_PROJ, L, P_off, P_loc, 0u, H, sc_h);
            fill_mat(ly.kda_v_proj, S16_PAT_KDA_V_PROJ, L, P_off, P_loc, 0u, H, sc_h);

            const uint32_t K_conv = cfg.kda_short_conv_kernel;
            ly.kda_q_conv1d.resize(static_cast<size_t>(P_loc) * K_conv);
            ly.kda_k_conv1d.resize(static_cast<size_t>(P_loc) * K_conv);
            ly.kda_v_conv1d.resize(static_cast<size_t>(P_loc) * K_conv);
            for (uint32_t p = 0u; p < P_loc; ++p) {
                for (uint32_t m = 0u; m < K_conv; ++m) {
                    const float base = (m + 1u == K_conv) ? 0.65f : 0.12f;
                    ly.kda_q_conv1d[p * K_conv + m] =
                        base + seeded_f32(seed, S16_PAT_KDA_Q_CONV1D, L, -1, P_off + p, m, 0.05f);
                    ly.kda_k_conv1d[p * K_conv + m] =
                        base + seeded_f32(seed, S16_PAT_KDA_K_CONV1D, L, -1, P_off + p, m, 0.05f);
                    ly.kda_v_conv1d[p * K_conv + m] =
                        base + seeded_f32(seed, S16_PAT_KDA_V_CONV1D, L, -1, P_off + p, m, 0.05f);
                }
            }
            fill_mat(ly.kda_f_a_proj, S16_PAT_KDA_F_A_PROJ, L, my_rank * Rf_loc, Rf_loc, 0u, H, sc_h);
            fill_mat(ly.kda_f_b_proj, S16_PAT_KDA_F_B_PROJ, L, P_off, P_loc, 0u, Rf,
                     0.5f / std::sqrt(static_cast<float>(Rf)));
            fill_mat(ly.kda_b_proj, S16_PAT_KDA_B_PROJ, L, my_rank * H_loc, H_loc, 0u, H, sc_h);

            ly.kda_a_log.resize(H_loc);
            for (uint32_t h = 0u; h < H_loc; ++h) {
                ly.kda_a_log[h] = -1.2f + seeded_f32(seed, S16_PAT_KDA_A_LOG, L, -1, my_rank * H_loc + h, 0u, 0.2f);
            }
            ly.kda_dt_bias.resize(P_loc);
            for (uint32_t p = 0u; p < P_loc; ++p) {
                ly.kda_dt_bias[p] = -0.5f + seeded_f32(seed, S16_PAT_KDA_DT_BIAS, L, -1, P_off + p, 0u, 0.1f);
            }
            fill_norm(ly.kda_o_norm, S16_PAT_KDA_O_NORM, L, D_kda);
        } else {
            /* Sparse-MLA + Strict-NoPE DSA Indexer */
            const uint32_t H_loc    = cfg.mla_num_heads / W;
            const uint32_t D_qk     = cfg.mla_qk_head_dim();
            const uint32_t D_kv_b   = cfg.qk_nope_head_dim + cfg.v_head_dim;
            const uint32_t O_loc    = H_loc * cfg.v_head_dim;
            const uint32_t O_off    = my_rank * O_loc;
            const uint32_t Rq       = cfg.q_lora_rank;
            const uint32_t Rq_loc   = Rq / W;
            const uint32_t Rkv      = cfg.kv_lora_rank;
            const uint32_t Hidx_loc = cfg.dsa_index_num_heads / W;
            const uint32_t Didx     = cfg.dsa_index_head_dim;

            fill_mat(ly.attn_g_proj, S16_PAT_ATTN_G_PROJ, L, O_off, O_loc, 0u, H, sc_h);
            fill_mat(ly.attn_o_proj, S16_PAT_ATTN_O_PROJ, L, 0u, H, O_off, O_loc,
                     0.5f / std::sqrt(static_cast<float>(cfg.mla_o_dim())));

            fill_mat(ly.mla_q_a_proj, S16_PAT_MLA_Q_A_PROJ, L, my_rank * Rq_loc, Rq_loc, 0u, H, sc_h);
            fill_norm(ly.mla_q_a_layernorm, S16_PAT_MLA_Q_A_LAYERNORM, L, Rq);
            fill_mat(ly.mla_q_b_proj, S16_PAT_MLA_Q_B_PROJ, L,
                     my_rank * (H_loc * D_qk), H_loc * D_qk, 0u, Rq,
                     0.6f / std::sqrt(static_cast<float>(Rq)));
            fill_mat(ly.mla_kv_a_proj, S16_PAT_MLA_KV_A_PROJ_WITH_MQA, L,
                     0u, cfg.mla_kv_a_dim(), 0u, H, sc_h);
            fill_norm(ly.mla_kv_a_layernorm, S16_PAT_MLA_KV_A_LAYERNORM, L, Rkv);
            fill_mat(ly.mla_kv_b_proj, S16_PAT_MLA_KV_B_PROJ, L,
                     my_rank * (H_loc * D_kv_b), H_loc * D_kv_b, 0u, Rkv,
                     0.6f / std::sqrt(static_cast<float>(Rkv)));

            fill_mat(ly.dsa_wq_b, S16_PAT_DSA_WQ_B, L,
                     my_rank * (Hidx_loc * Didx), Hidx_loc * Didx, 0u, Rq,
                     0.6f / std::sqrt(static_cast<float>(Rq)));
            fill_mat(ly.dsa_wk, S16_PAT_DSA_WK, L, 0u, Didx, 0u, H, sc_h);
            fill_mat(ly.dsa_weights_proj, S16_PAT_DSA_WEIGHTS_PROJ, L,
                     my_rank * Hidx_loc, Hidx_loc, 0u, H, sc_h);

            ly.dsa_k_norm_weight.assign(Didx, 1.0f);
            ly.dsa_k_norm_bias.assign(Didx, 0.0f);
        }

        if (cfg.is_dense_mlp_layer(l)) {
            const uint32_t I_loc = cfg.intermediate_size / W;
            const uint32_t I_off = my_rank * I_loc;
            fill_mat(ly.dense_gate_proj, S16_PAT_DENSE_MLP_GATE_PROJ, L, I_off, I_loc, 0u, H, sc_h);
            fill_mat(ly.dense_up_proj,   S16_PAT_DENSE_MLP_UP_PROJ,   L, I_off, I_loc, 0u, H, sc_h);
            fill_mat(ly.dense_down_proj, S16_PAT_DENSE_MLP_DOWN_PROJ, L, 0u, H, I_off, I_loc,
                     0.5f / std::sqrt(static_cast<float>(cfg.intermediate_size)));
        } else {
            const uint32_t E        = cfg.num_experts;
            const uint32_t H_lat    = cfg.routed_expert_hidden_size;
            const uint32_t Hlat_loc = H_lat / W;
            const uint32_t Hlat_off = my_rank * Hlat_loc;
            const uint32_t I_moe    = cfg.moe_intermediate_size;
            const uint32_t I_sh     = cfg.shared_intermediate_size;
            const uint32_t Ish_loc  = I_sh / W;
            const uint32_t Ish_off  = my_rank * Ish_loc;

            fill_mat(ly.moe_gate_weight, S16_PAT_MOE_GATE_WEIGHT, L, 0u, E, 0u, H, sc_h);
            ly.moe_e_score_corr_bias.resize(E);
            for (uint32_t e = 0u; e < E; ++e) {
                ly.moe_e_score_corr_bias[e] =
                    seeded_f32(seed, S16_PAT_MOE_E_SCORE_CORRECTION_BIAS, L, -1, e, 0u, 0.03f);
            }
            /* TP_ROW [H_lat / W, H] (+ PAIR_AG16) & TP_COL [H, H_lat / W] (+ AR16), matching .s16p */
            fill_mat(ly.moe_routed_down_proj, S16_PAT_MOE_ROUTED_DOWN_PROJ, L, Hlat_off, Hlat_loc, 0u, H, sc_h);
            fill_norm(ly.moe_routed_norm, S16_PAT_MOE_ROUTED_NORM, L, H_lat);
            fill_mat(ly.moe_routed_up_proj, S16_PAT_MOE_ROUTED_UP_PROJ, L, 0u, H, Hlat_off, Hlat_loc,
                     0.5f / std::sqrt(static_cast<float>(H_lat)));

            fill_mat(ly.moe_shared_gate_proj, S16_PAT_MOE_SHARED_GATE_PROJ, L, Ish_off, Ish_loc, 0u, H, sc_h);
            fill_mat(ly.moe_shared_up_proj,   S16_PAT_MOE_SHARED_UP_PROJ,   L, Ish_off, Ish_loc, 0u, H, sc_h);
            fill_mat(ly.moe_shared_down_proj, S16_PAT_MOE_SHARED_DOWN_PROJ, L, 0u, H, Ish_off, Ish_loc,
                     0.5f / std::sqrt(static_cast<float>(I_sh)));

            /* EP=16 whole-expert (ep_size=W, moe_tp_size=1) OR EP=8 x MoE-TP=2 ({2g, 2g+1} == intra-switch pos^1 sibling pair!) */
            const uint32_t ep_rank    = my_rank / moe_tp_size;
            const uint32_t moe_tp_idx = my_rank % moe_tp_size;
            const uint32_t E_per_ep   = E / ep_size;
            const uint32_t I_exp_loc  = I_moe / moe_tp_size;
            const uint32_t I_exp_off  = moe_tp_idx * I_exp_loc;

            ly.local_expert_begin = ep_rank * E_per_ep;
            ly.local_expert_count = E_per_ep;
            ly.local_experts.resize(E_per_ep);

            const float sc_w13 = 0.6f / std::sqrt(static_cast<float>(H_lat));
            const float sc_w2  = 0.5f / std::sqrt(static_cast<float>(I_moe));
            float blk32[32]{};

            for (uint32_t le = 0u; le < E_per_ep; ++le) {
                const int32_t ge = static_cast<int32_t>(ly.local_expert_begin + le);
                auto& ex = ly.local_experts[le];

                const uint32_t kb_13 = H_lat / 32u;
                ex.w1_packed.resize(static_cast<size_t>(I_exp_loc) * (H_lat / 2u));
                ex.w1_scale.resize(static_cast<size_t>(I_exp_loc) * kb_13);
                ex.w3_packed.resize(static_cast<size_t>(I_exp_loc) * (H_lat / 2u));
                ex.w3_scale.resize(static_cast<size_t>(I_exp_loc) * kb_13);

                for (uint32_t r = 0u; r < I_exp_loc; ++r) {
                    const size_t gr = I_exp_off + r;
                    for (uint32_t b = 0u; b < kb_13; ++b) {
                        for (uint32_t i = 0u; i < 32u; ++i) {
                            blk32[i] = seeded_f32(seed, S16_PAT_MOE_EXPERT_W1_PACKED, L, ge, gr, b * 32u + i, sc_w13);
                        }
                        quantize_mxfp4_block32(
                            blk32,
                            ex.w1_packed.data() + static_cast<size_t>(r) * (H_lat / 2u) + b * 16u,
                            ex.w1_scale[static_cast<size_t>(r) * kb_13 + b]);

                        for (uint32_t i = 0u; i < 32u; ++i) {
                            blk32[i] = seeded_f32(seed, S16_PAT_MOE_EXPERT_W3_PACKED, L, ge, gr, b * 32u + i, sc_w13);
                        }
                        quantize_mxfp4_block32(
                            blk32,
                            ex.w3_packed.data() + static_cast<size_t>(r) * (H_lat / 2u) + b * 16u,
                            ex.w3_scale[static_cast<size_t>(r) * kb_13 + b]);
                    }
                }

                const uint32_t kb_2 = I_exp_loc / 32u;
                ex.w2_packed.resize(static_cast<size_t>(H_lat) * (I_exp_loc / 2u));
                ex.w2_scale.resize(static_cast<size_t>(H_lat) * kb_2);
                for (uint32_t r = 0u; r < H_lat; ++r) {
                    for (uint32_t b = 0u; b < kb_2; ++b) {
                        const size_t gc_base = I_exp_off + b * 32u;
                        for (uint32_t i = 0u; i < 32u; ++i) {
                            blk32[i] = seeded_f32(seed, S16_PAT_MOE_EXPERT_W2_PACKED, L, ge, r, gc_base + i, sc_w2);
                        }
                        quantize_mxfp4_block32(
                            blk32,
                            ex.w2_packed.data() + static_cast<size_t>(r) * (I_exp_loc / 2u) + b * 16u,
                            ex.w2_scale[static_cast<size_t>(r) * kb_2 + b]);
                    }
                }
            }
        }
    }

    build_certified_lm_head(cfg);
    if (cfg.has_dspark) {
        DSparkTreePlanner::init_synthetic_shard(cfg, my_rank, W, seed, dspark);
    }
    if (cfg.has_vision) {
        const uint32_t vH = cfg.vt_hidden_size;
        const uint32_t vI = cfg.vt_intermediate_size;
        const uint32_t qH = cfg.vt_qkv_hidden_size;
        const uint32_t pDim = cfg.vt_in_channels * cfg.vt_patch_size * cfg.vt_patch_size;
        const float vsc = 0.5f / std::sqrt(static_cast<float>(vH));
        fill_mat(vision.patch_embed_proj, S16_PAT_VIT_PATCH_EMBED_PROJ, -1, 0u, vH, 0u, pDim, 0.1f);
        fill_mat(vision.patch_embed_pos, S16_PAT_VIT_PATCH_EMBED_POS_EMB, -1,
                 0u, static_cast<size_t>(cfg.vt_pos_height) * cfg.vt_pos_width, 0u, vH, 0.05f);
        fill_norm(vision.final_layernorm, S16_PAT_VIT_FINAL_LAYERNORM, -1, vH);
        vision.blocks.resize(cfg.vt_num_hidden_layers);
        for (uint32_t b = 0u; b < cfg.vt_num_hidden_layers; ++b) {
            auto& blk = vision.blocks[b];
            const int32_t B = static_cast<int32_t>(b);
            fill_norm(blk.norm0, S16_PAT_VIT_BLOCK_NORM0, B, vH);
            fill_norm(blk.norm1, S16_PAT_VIT_BLOCK_NORM1, B, vH);
            fill_mat(blk.wqkv, S16_PAT_VIT_BLOCK_WQKV, B, 0u, 3u * qH, 0u, vH, vsc);
            fill_mat(blk.wo,   S16_PAT_VIT_BLOCK_WO,   B, 0u, vH, 0u, qH, vsc);
            fill_mat(blk.fc0,  S16_PAT_VIT_BLOCK_MLP_FC0, B, 0u, vI, 0u, vH, vsc);
            fill_mat(blk.fc1,  S16_PAT_VIT_BLOCK_MLP_FC1, B, 0u, vH, 0u, vI, 0.5f / std::sqrt(static_cast<float>(vI)));
        }
        fill_mat(vision.mm_proj_0, S16_PAT_MM_PROJ_0_WEIGHT, -1, 0u, cfg.mm_merged_in_dim(), 0u, cfg.mm_merged_in_dim(), vsc);
        fill_mat(vision.mm_proj_2, S16_PAT_MM_PROJ_2_WEIGHT, -1, 0u, H, 0u, cfg.mm_merged_in_dim(), sc_h);
        fill_norm(vision.mm_post_norm, S16_PAT_MM_POST_NORM_WEIGHT, -1, H);
    }
}

bool ShardedModelWeights::load_from_s16p_file(
    const char* path,
    const S16ModelConfig& cfg,
    uint32_t my_rank,
    uint32_t world_sz,
    uint32_t ep_sz,
    uint32_t moe_tp_sz,
    std::string* out_err,
    const char* optional_dspark_path)
{
    if (!path || path[0] == '\0') {
        if (out_err) *out_err = "null or empty .s16p path";
        return false;
    }
    if (world_sz == 0u || my_rank >= world_sz || ep_sz == 0u || moe_tp_sz == 0u ||
        (ep_sz * moe_tp_sz) != world_sz) {
        if (out_err) *out_err = "invalid rank / world_size / ep_size / moe_tp_size";
        return false;
    }
    if (!cfg.validate(world_sz)) {
        if (out_err) *out_err = "S16ModelConfig incompatible with world_size";
        return false;
    }

    pack::PackVmmLoader loader;
    if (pack::load_pack_or_safetensors_auto(
            path, nullptr, cfg, my_rank, world_sz, ep_sz, moe_tp_sz,
            loader, nullptr, {}, out_err) != S16_OK ||
        !loader.is_loaded()) {
        return false;
    }

    const S16PackHeader& hdr = loader.header();
    const uint32_t expected_ep_rank     = my_rank / moe_tp_sz;
    const uint32_t expected_moe_tp_rank = my_rank % moe_tp_sz;
    if (hdr.world_size != world_sz || hdr.rank != my_rank ||
        hdr.ep_size != ep_sz || hdr.moe_tp_size != moe_tp_sz ||
        hdr.ep_rank != expected_ep_rank || hdr.moe_tp_rank != expected_moe_tp_rank) {
        if (out_err) *out_err = "S16PackHeader rank/world/ep/moe_tp topology mismatch";
        return false;
    }
    if (hdr.num_layers != cfg.num_hidden_layers ||
        hdr.hidden_size != cfg.hidden_size ||
        hdr.num_experts != cfg.num_experts) {
        if (out_err) *out_err = "S16PackHeader model geometry mismatch vs S16ModelConfig";
        return false;
    }

    rank        = my_rank;
    world_size  = world_sz;
    ep_size     = ep_sz;
    moe_tp_size = moe_tp_sz;
    pack_digest = pack::compute_pack_startup_digest(hdr);

    /* Fail-closed loading helpers: NO random init_from_seed fallback! */
    auto load_bf16_exact = [&](const pack::PackVmmLoader& ld,
                               const std::string& nm,
                               size_t elems,
                               std::vector<bf16_t>& dst) -> bool {
        const S16TensorEntry* ent = ld.find_entry(nm);
        if (!ent || ent->dtype != S16_DTYPE_BF16 || ent->nbytes != elems * sizeof(bf16_t)) {
            if (out_err) *out_err = "missing or mismatched BF16 tensor: " + nm;
            return false;
        }
        dst.resize(elems);
        if (elems > 0u) {
            std::memcpy(dst.data(), ld.tensor_ptr(*ent), elems * sizeof(bf16_t));
        }
        return true;
    };

    auto load_f32_or_bf16 = [&](const pack::PackVmmLoader& ld,
                                const std::string& nm,
                                size_t elems,
                                std::vector<float>& dst) -> bool {
        const S16TensorEntry* ent = ld.find_entry(nm);
        if (!ent) {
            if (out_err) *out_err = "missing F32/BF16 tensor: " + nm;
            return false;
        }
        dst.resize(elems);
        if (ent->dtype == S16_DTYPE_F32 && ent->nbytes == elems * sizeof(float)) {
            if (elems > 0u) std::memcpy(dst.data(), ld.tensor_ptr(*ent), elems * sizeof(float));
            return true;
        }
        if (ent->dtype == S16_DTYPE_BF16 && ent->nbytes == elems * sizeof(bf16_t)) {
            const auto* src = static_cast<const bf16_t*>(ld.tensor_ptr(*ent));
            for (size_t i = 0u; i < elems; ++i) dst[i] = src[i].to_float();
            return true;
        }
        if (out_err) *out_err = "dtype/size mismatch on F32/BF16 tensor: " + nm;
        return false;
    };

    const uint32_t W     = world_sz;
    const uint32_t H     = cfg.hidden_size;
    const uint32_t V_loc = cfg.vocab_size / W;

    /* 1. Global Embed, Output AttnResidual, Final Norm & LM Head */
    if (!load_bf16_exact(loader, pack::k31_tensor_name(S16_PAT_EMBED_TOKENS), static_cast<size_t>(V_loc) * H, embed_vocab_shard) ||
        !load_bf16_exact(loader, pack::k31_tensor_name(S16_PAT_OUTPUT_ATTN_RES_NORM), H, output_attn_res_norm) ||
        !load_bf16_exact(loader, pack::k31_tensor_name(S16_PAT_OUTPUT_ATTN_RES_PROJ), H, output_attn_res_proj) ||
        !load_bf16_exact(loader, pack::k31_tensor_name(S16_PAT_FINAL_NORM), H, final_norm) ||
        !load_bf16_exact(loader, pack::k31_tensor_name(S16_PAT_LM_HEAD), static_cast<size_t>(V_loc) * H, lm_head_vocab_shard)) {
        return false;
    }

    /* 2. All Decoder Layers (KDA, Sparse-MLA+DSA, L0 Dense SiTU, L1..92 Latent MoE + MXFP4 Scales) */
    layers.assign(cfg.num_hidden_layers, LayerWeightShard{});
    for (uint32_t l = 0u; l < cfg.num_hidden_layers; ++l) {
        auto& ly        = layers[l];
        const int32_t L = static_cast<int32_t>(l);

        if (!load_bf16_exact(loader, pack::k31_tensor_name(S16_PAT_LAYER_INPUT_LAYERNORM, L), H, ly.input_layernorm) ||
            !load_bf16_exact(loader, pack::k31_tensor_name(S16_PAT_LAYER_POST_ATTN_LAYERNORM, L), H, ly.post_attention_layernorm) ||
            !load_bf16_exact(loader, pack::k31_tensor_name(S16_PAT_LAYER_SELF_ATTN_RES_NORM, L), H, ly.self_attn_res_norm) ||
            !load_bf16_exact(loader, pack::k31_tensor_name(S16_PAT_LAYER_SELF_ATTN_RES_PROJ, L), H, ly.self_attn_res_proj) ||
            !load_bf16_exact(loader, pack::k31_tensor_name(S16_PAT_LAYER_MLP_RES_NORM, L), H, ly.mlp_res_norm) ||
            !load_bf16_exact(loader, pack::k31_tensor_name(S16_PAT_LAYER_MLP_RES_PROJ, L), H, ly.mlp_res_proj)) {
            return false;
        }

        if (cfg.is_kda_layer(l)) {
            const uint32_t H_loc  = cfg.kda_num_heads / W;
            const uint32_t D_kda  = cfg.kda_head_dim;
            const uint32_t P_loc  = H_loc * D_kda;
            const uint32_t Rf     = cfg.kda_forget_rank;
            const auto* fa = loader.find_entry(pack::k31_tensor_name(S16_PAT_KDA_F_A_PROJ, L));
            const uint32_t Rf_loc = fa && fa->nbytes == static_cast<size_t>(Rf) * H * sizeof(bf16_t)
                                        ? Rf : Rf / W;
            const uint32_t K_conv = cfg.kda_short_conv_kernel;

            if (!load_bf16_exact(loader, pack::k31_tensor_name(S16_PAT_ATTN_G_PROJ, L), static_cast<size_t>(P_loc) * H, ly.attn_g_proj) ||
                !load_bf16_exact(loader, pack::k31_tensor_name(S16_PAT_ATTN_O_PROJ, L), static_cast<size_t>(H) * P_loc, ly.attn_o_proj) ||
                !load_bf16_exact(loader, pack::k31_tensor_name(S16_PAT_KDA_Q_PROJ, L), static_cast<size_t>(P_loc) * H, ly.kda_q_proj) ||
                !load_bf16_exact(loader, pack::k31_tensor_name(S16_PAT_KDA_K_PROJ, L), static_cast<size_t>(P_loc) * H, ly.kda_k_proj) ||
                !load_bf16_exact(loader, pack::k31_tensor_name(S16_PAT_KDA_V_PROJ, L), static_cast<size_t>(P_loc) * H, ly.kda_v_proj) ||
                !load_f32_or_bf16(loader, pack::k31_tensor_name(S16_PAT_KDA_Q_CONV1D, L), static_cast<size_t>(P_loc) * K_conv, ly.kda_q_conv1d) ||
                !load_f32_or_bf16(loader, pack::k31_tensor_name(S16_PAT_KDA_K_CONV1D, L), static_cast<size_t>(P_loc) * K_conv, ly.kda_k_conv1d) ||
                !load_f32_or_bf16(loader, pack::k31_tensor_name(S16_PAT_KDA_V_CONV1D, L), static_cast<size_t>(P_loc) * K_conv, ly.kda_v_conv1d) ||
                !load_bf16_exact(loader, pack::k31_tensor_name(S16_PAT_KDA_F_A_PROJ, L), static_cast<size_t>(Rf_loc) * H, ly.kda_f_a_proj) ||
                !load_bf16_exact(loader, pack::k31_tensor_name(S16_PAT_KDA_F_B_PROJ, L), static_cast<size_t>(P_loc) * Rf, ly.kda_f_b_proj) ||
                !load_bf16_exact(loader, pack::k31_tensor_name(S16_PAT_KDA_B_PROJ, L), static_cast<size_t>(H_loc) * H, ly.kda_b_proj) ||
                !load_f32_or_bf16(loader, pack::k31_tensor_name(S16_PAT_KDA_A_LOG, L), H_loc, ly.kda_a_log) ||
                !load_f32_or_bf16(loader, pack::k31_tensor_name(S16_PAT_KDA_DT_BIAS, L), P_loc, ly.kda_dt_bias) ||
                !load_f32_or_bf16(loader, pack::k31_tensor_name(S16_PAT_KDA_O_NORM, L), D_kda, ly.kda_o_norm_f32)) {
                return false;
            }
            ly.kda_o_norm.resize(D_kda);
            for (uint32_t d = 0u; d < D_kda; ++d) {
                ly.kda_o_norm[d] = bf16_t::from_float(ly.kda_o_norm_f32[d]);
            }
        } else {
            const uint32_t H_loc    = cfg.mla_num_heads / W;
            const uint32_t D_qk     = cfg.mla_qk_head_dim();
            const uint32_t D_kv_b   = cfg.qk_nope_head_dim + cfg.v_head_dim;
            const uint32_t O_loc    = H_loc * cfg.v_head_dim;
            const uint32_t Rq       = cfg.q_lora_rank;
            const uint32_t Rq_loc   = Rq / W;
            const uint32_t Rkv      = cfg.kv_lora_rank;
            const uint32_t Hidx     = cfg.dsa_index_num_heads;
            const uint32_t Hidx_loc = Hidx / W;
            const uint32_t Didx     = cfg.dsa_index_head_dim;

            if (!load_bf16_exact(loader, pack::k31_tensor_name(S16_PAT_ATTN_G_PROJ, L), static_cast<size_t>(O_loc) * H, ly.attn_g_proj) ||
                !load_bf16_exact(loader, pack::k31_tensor_name(S16_PAT_ATTN_O_PROJ, L), static_cast<size_t>(H) * O_loc, ly.attn_o_proj) ||
                !load_bf16_exact(loader, pack::k31_tensor_name(S16_PAT_MLA_Q_A_PROJ, L), static_cast<size_t>(Rq_loc) * H, ly.mla_q_a_proj) ||
                !load_bf16_exact(loader, pack::k31_tensor_name(S16_PAT_MLA_Q_A_LAYERNORM, L), Rq, ly.mla_q_a_layernorm) ||
                !load_bf16_exact(loader, pack::k31_tensor_name(S16_PAT_MLA_Q_B_PROJ, L), static_cast<size_t>(H_loc) * D_qk * Rq, ly.mla_q_b_proj) ||
                !load_bf16_exact(loader, pack::k31_tensor_name(S16_PAT_MLA_KV_A_PROJ_WITH_MQA, L), static_cast<size_t>(cfg.mla_kv_a_dim()) * H, ly.mla_kv_a_proj) ||
                !load_bf16_exact(loader, pack::k31_tensor_name(S16_PAT_MLA_KV_A_LAYERNORM, L), Rkv, ly.mla_kv_a_layernorm) ||
                !load_bf16_exact(loader, pack::k31_tensor_name(S16_PAT_MLA_KV_B_PROJ, L), static_cast<size_t>(H_loc) * D_kv_b * Rkv, ly.mla_kv_b_proj) ||
                !load_bf16_exact(loader, pack::k31_tensor_name(S16_PAT_DSA_WQ_B, L), static_cast<size_t>(Hidx_loc) * Didx * Rq, ly.dsa_wq_b) ||
                !load_bf16_exact(loader, pack::k31_tensor_name(S16_PAT_DSA_WK, L), static_cast<size_t>(Didx) * H, ly.dsa_wk) ||
                !load_f32_or_bf16(loader, pack::k31_tensor_name(S16_PAT_DSA_K_NORM_WEIGHT, L), Didx, ly.dsa_k_norm_weight) ||
                !load_f32_or_bf16(loader, pack::k31_tensor_name(S16_PAT_DSA_K_NORM_BIAS, L), Didx, ly.dsa_k_norm_bias)) {
                return false;
            }

            /* dsa_weights_proj is packed REPLICATED [H_idx, H] in .s16p (or pre-sliced [H_idx/W, H]); slice local rows */
            const std::string wp_nm = pack::k31_tensor_name(S16_PAT_DSA_WEIGHTS_PROJ, L);
            const S16TensorEntry* wp_ent = loader.find_entry(wp_nm);
            if (!wp_ent || wp_ent->dtype != S16_DTYPE_BF16) {
                if (out_err) *out_err = "missing BF16 dsa_weights_proj: " + wp_nm;
                return false;
            }
            const auto* wp_ptr = static_cast<const bf16_t*>(loader.tensor_ptr(*wp_ent));
            const size_t loc_elems = static_cast<size_t>(Hidx_loc) * H;
            if (wp_ent->nbytes == static_cast<size_t>(Hidx) * H * sizeof(bf16_t)) {
                ly.dsa_weights_proj.assign(
                    wp_ptr + static_cast<size_t>(my_rank) * loc_elems,
                    wp_ptr + static_cast<size_t>(my_rank + 1u) * loc_elems);
            } else if (wp_ent->nbytes == loc_elems * sizeof(bf16_t)) {
                ly.dsa_weights_proj.assign(wp_ptr, wp_ptr + loc_elems);
            } else {
                if (out_err) *out_err = "unexpected shape on dsa_weights_proj: " + wp_nm;
                return false;
            }
        }

        if (cfg.is_dense_mlp_layer(l)) {
            const uint32_t I_loc = cfg.intermediate_size / W;
            if (!load_bf16_exact(loader, pack::k31_tensor_name(S16_PAT_DENSE_MLP_GATE_PROJ, L), static_cast<size_t>(I_loc) * H, ly.dense_gate_proj) ||
                !load_bf16_exact(loader, pack::k31_tensor_name(S16_PAT_DENSE_MLP_UP_PROJ, L), static_cast<size_t>(I_loc) * H, ly.dense_up_proj) ||
                !load_bf16_exact(loader, pack::k31_tensor_name(S16_PAT_DENSE_MLP_DOWN_PROJ, L), static_cast<size_t>(H) * I_loc, ly.dense_down_proj)) {
                return false;
            }
        } else {
            const uint32_t E         = cfg.num_experts;
            const uint32_t H_lat     = cfg.routed_expert_hidden_size;
            const uint32_t Hlat_loc  = H_lat / W;
            const uint32_t I_moe     = cfg.moe_intermediate_size;
            const uint32_t Ish_loc   = cfg.shared_intermediate_size / W;
            const uint32_t E_per_ep  = E / ep_sz;
            const uint32_t I_exp_loc = I_moe / moe_tp_sz;
            const uint32_t kb_13     = H_lat / 32u;
            const uint32_t kb_2      = I_exp_loc / 32u;

            if (!load_bf16_exact(loader, pack::k31_tensor_name(S16_PAT_MOE_GATE_WEIGHT, L), static_cast<size_t>(E) * H, ly.moe_gate_weight) ||
                !load_f32_or_bf16(loader, pack::k31_tensor_name(S16_PAT_MOE_E_SCORE_CORRECTION_BIAS, L), E, ly.moe_e_score_corr_bias) ||
                !load_bf16_exact(loader, pack::k31_tensor_name(S16_PAT_MOE_ROUTED_DOWN_PROJ, L), static_cast<size_t>(Hlat_loc) * H, ly.moe_routed_down_proj) ||
                !load_bf16_exact(loader, pack::k31_tensor_name(S16_PAT_MOE_ROUTED_NORM, L), H_lat, ly.moe_routed_norm) ||
                !load_bf16_exact(loader, pack::k31_tensor_name(S16_PAT_MOE_ROUTED_UP_PROJ, L), static_cast<size_t>(H) * Hlat_loc, ly.moe_routed_up_proj) ||
                !load_bf16_exact(loader, pack::k31_tensor_name(S16_PAT_MOE_SHARED_GATE_PROJ, L), static_cast<size_t>(Ish_loc) * H, ly.moe_shared_gate_proj) ||
                !load_bf16_exact(loader, pack::k31_tensor_name(S16_PAT_MOE_SHARED_UP_PROJ, L), static_cast<size_t>(Ish_loc) * H, ly.moe_shared_up_proj) ||
                !load_bf16_exact(loader, pack::k31_tensor_name(S16_PAT_MOE_SHARED_DOWN_PROJ, L), static_cast<size_t>(H) * Ish_loc, ly.moe_shared_down_proj)) {
                return false;
            }

            ly.local_expert_begin = expected_ep_rank * E_per_ep;
            ly.local_expert_count = E_per_ep;
            ly.local_experts.resize(E_per_ep);

            const size_t w13_half_pk = static_cast<size_t>(I_exp_loc) * (H_lat / 2u);
            const size_t w13_half_sc = static_cast<size_t>(I_exp_loc) * kb_13;
            const size_t w2_pk_elems = static_cast<size_t>(H_lat) * (I_exp_loc / 2u);

            for (uint32_t le = 0u; le < E_per_ep; ++le) {
                const int32_t ge = static_cast<int32_t>(ly.local_expert_begin + le);
                auto& ex         = ly.local_experts[le];

                const std::string w1_nm  = pack::k31_tensor_name(S16_PAT_MOE_EXPERT_W1_PACKED, L, ge);
                const std::string w13_nm = pack::k31_stacked_w13_name(L, ge, false);

                if (const S16TensorEntry* w1_ent = loader.find_entry(w1_nm)) {
                    const S16TensorEntry* w3_ent =
                        loader.find_entry(pack::k31_tensor_name(S16_PAT_MOE_EXPERT_W3_PACKED, L, ge));
                    const S16TensorEntry* s1_ent =
                        loader.find_entry(pack::k31_tensor_name(S16_PAT_MOE_EXPERT_W1_SCALE, L, ge));
                    const S16TensorEntry* s3_ent =
                        loader.find_entry(pack::k31_tensor_name(S16_PAT_MOE_EXPERT_W3_SCALE, L, ge));
                    if (!w3_ent || !s1_ent || !s3_ent ||
                        w1_ent->dtype != S16_DTYPE_MXFP4_E2M1X2 || w3_ent->dtype != S16_DTYPE_MXFP4_E2M1X2 ||
                        w1_ent->nbytes != w13_half_pk || w3_ent->nbytes != w13_half_pk) {
                        if (out_err) *out_err = "invalid split w1/w3 expert tensor on L" + std::to_string(l);
                        return false;
                    }
                    const auto* p1 = static_cast<const mxfp4_e2m1x2_t*>(loader.tensor_ptr(*w1_ent));
                    const auto* p3 = static_cast<const mxfp4_e2m1x2_t*>(loader.tensor_ptr(*w3_ent));
                    ex.w1_packed.assign(p1, p1 + w13_half_pk);
                    ex.w3_packed.assign(p3, p3 + w13_half_pk);
                    if (!loader.decode_scales_row_major(*s1_ent, I_exp_loc, kb_13, ex.w1_scale) ||
                        !loader.decode_scales_row_major(*s3_ent, I_exp_loc, kb_13, ex.w3_scale)) {
                        if (out_err) *out_err = "failed decoding split w1/w3 scales on L" + std::to_string(l);
                        return false;
                    }
                } else if (const S16TensorEntry* w13_ent = loader.find_entry(w13_nm)) {
                    const S16TensorEntry* s13_ent = loader.find_entry(pack::k31_stacked_w13_name(L, ge, true));
                    if (!s13_ent || w13_ent->dtype != S16_DTYPE_MXFP4_E2M1X2 ||
                        w13_ent->nbytes != 2u * w13_half_pk) {
                        if (out_err) *out_err = "invalid stacked w13 expert tensor on L" + std::to_string(l);
                        return false;
                    }
                    const auto* p13 = static_cast<const mxfp4_e2m1x2_t*>(loader.tensor_ptr(*w13_ent));
                    ex.w1_packed.assign(p13, p13 + w13_half_pk);
                    ex.w3_packed.assign(p13 + w13_half_pk, p13 + 2u * w13_half_pk);

                    std::vector<ue8m0_t> s13_all;
                    if (!loader.decode_scales_row_major(*s13_ent, 2ULL * I_exp_loc, kb_13, s13_all) ||
                        s13_all.size() != 2u * w13_half_sc) {
                        if (out_err) *out_err = "failed decoding stacked w13 scales on L" + std::to_string(l);
                        return false;
                    }
                    ex.w1_scale.assign(s13_all.begin(), s13_all.begin() + static_cast<ptrdiff_t>(w13_half_sc));
                    ex.w3_scale.assign(s13_all.begin() + static_cast<ptrdiff_t>(w13_half_sc), s13_all.end());
                } else {
                    if (out_err) *out_err = "missing routed expert w1 or w13 on L" + std::to_string(l);
                    return false;
                }

                const S16TensorEntry* w2_ent =
                    loader.find_entry(pack::k31_tensor_name(S16_PAT_MOE_EXPERT_W2_PACKED, L, ge));
                const S16TensorEntry* s2_ent =
                    loader.find_entry(pack::k31_tensor_name(S16_PAT_MOE_EXPERT_W2_SCALE, L, ge));
                if (!w2_ent || !s2_ent || w2_ent->dtype != S16_DTYPE_MXFP4_E2M1X2 ||
                    w2_ent->nbytes != w2_pk_elems) {
                    if (out_err) *out_err = "missing or invalid expert w2 on L" + std::to_string(l);
                    return false;
                }
                const auto* p2 = static_cast<const mxfp4_e2m1x2_t*>(loader.tensor_ptr(*w2_ent));
                ex.w2_packed.assign(p2, p2 + w2_pk_elems);
                if (!loader.decode_scales_row_major(*s2_ent, H_lat, kb_2, ex.w2_scale)) {
                    if (out_err) *out_err = "failed decoding expert w2 scale on L" + std::to_string(l);
                    return false;
                }
            }
        }
    }

    /* 3. Companion DSpark Weights (dedicated optional_dspark_path OR embedded in main .s16p) */
    dspark = DSparkWeightShard{};
    if (cfg.has_dspark != 0u) {
        pack::PackVmmLoader dedicated_dsp_loader;
        const pack::PackVmmLoader* dsp_src = nullptr;
        bool dsp_prefixed = true;

        if (optional_dspark_path && optional_dspark_path[0] != '\0') {
            const s16_status_t dst = pack::is_safetensors_path(optional_dspark_path)
                ? pack::load_dspark_safetensors_into_pack_loader(
                      optional_dspark_path, cfg, my_rank, world_sz, dedicated_dsp_loader, {}, out_err)
                : dedicated_dsp_loader.load_file(optional_dspark_path, {}, out_err);
            if (dst != S16_OK) {
                return false;
            }
            pack_digest = pack::include_companion_digest(pack_digest, dedicated_dsp_loader.header());
            dsp_src = &dedicated_dsp_loader;
            dsp_prefixed =
                (dsp_src->find_entry(pack::dspark_tensor_name(S16_DSPARK_PAT_FC_WEIGHT, -1, true)) != nullptr);
        } else if ((hdr.flags & S16_PACK_FLAG_HAS_DSPARK) != 0u ||
                   loader.find_entry(pack::dspark_tensor_name(S16_DSPARK_PAT_FC_WEIGHT, -1, true)) != nullptr) {
            dsp_src      = &loader;
            dsp_prefixed = true;
        } else if (loader.find_entry(pack::dspark_tensor_name(S16_DSPARK_PAT_FC_WEIGHT, -1, false)) != nullptr) {
            dsp_src      = &loader;
            dsp_prefixed = false;
        }

        if (dsp_src != nullptr) {
            bool replicated_w1 = false;
            if (!dsp_src->validate_dspark_layout(cfg, my_rank, world_sz, dsp_prefixed, replicated_w1, out_err))
                return false;
            const uint32_t H_d   = cfg.dspark_hidden_size;
            const uint32_t F_loc = cfg.dspark_fusion_in_dim() / W;
            const uint32_t Q_loc = (cfg.dspark_num_q_heads / W) * cfg.dspark_head_dim;
            const uint32_t K_loc = (cfg.dspark_num_kv_heads / W) * cfg.dspark_head_dim;
            const uint32_t HD    = cfg.dspark_head_dim;
            const uint32_t I_loc = cfg.dspark_intermediate_size / W;
            const uint32_t MR    = cfg.dspark_markov_rank;
            const uint32_t C_in  = cfg.dspark_conf_in_dim();

            std::vector<bf16_t> bias_vec;
            if (!load_bf16_exact(*dsp_src, pack::dspark_tensor_name(S16_DSPARK_PAT_FC_WEIGHT, -1, dsp_prefixed), static_cast<size_t>(H_d) * F_loc, dspark.fc_col_shard) ||
                !load_bf16_exact(*dsp_src, pack::dspark_tensor_name(S16_DSPARK_PAT_HIDDEN_NORM_WEIGHT, -1, dsp_prefixed), H_d, dspark.hidden_norm) ||
                !load_bf16_exact(*dsp_src, pack::dspark_tensor_name(S16_DSPARK_PAT_FINAL_NORM_WEIGHT, -1, dsp_prefixed), H_d, dspark.final_norm) ||
                !load_bf16_exact(*dsp_src, pack::dspark_tensor_name(S16_DSPARK_PAT_MARKOV_W1_WEIGHT, -1, dsp_prefixed), static_cast<size_t>(V_loc) * MR, dspark.markov_w1_vocab) ||
                !load_bf16_exact(*dsp_src, pack::dspark_tensor_name(S16_DSPARK_PAT_MARKOV_W2_WEIGHT, -1, dsp_prefixed), static_cast<size_t>(V_loc) * MR, dspark.markov_w2_vocab) ||
                !load_bf16_exact(*dsp_src, pack::dspark_tensor_name(S16_DSPARK_PAT_CONFIDENCE_PROJ_WEIGHT, -1, dsp_prefixed), C_in, dspark.conf_proj_weight) ||
                !load_bf16_exact(*dsp_src, pack::dspark_tensor_name(S16_DSPARK_PAT_CONFIDENCE_PROJ_BIAS, -1, dsp_prefixed), 1u, bias_vec)) {
                return false;
            }
            dspark.conf_proj_bias = bias_vec[0];
            dspark.layers.resize(cfg.dspark_num_layers);
            for (uint32_t d = 0u; d < cfg.dspark_num_layers; ++d) {
                const int32_t di = static_cast<int32_t>(d);
                auto& dl         = dspark.layers[d];
                if (!load_bf16_exact(*dsp_src, pack::dspark_tensor_name(S16_DSPARK_PAT_LAYER_INPUT_LAYERNORM, di, dsp_prefixed), H_d, dl.input_layernorm) ||
                    !load_bf16_exact(*dsp_src, pack::dspark_tensor_name(S16_DSPARK_PAT_LAYER_Q_PROJ, di, dsp_prefixed), static_cast<size_t>(Q_loc) * H_d, dl.q_proj) ||
                    !load_bf16_exact(*dsp_src, pack::dspark_tensor_name(S16_DSPARK_PAT_LAYER_K_PROJ, di, dsp_prefixed), static_cast<size_t>(K_loc) * H_d, dl.k_proj) ||
                    !load_bf16_exact(*dsp_src, pack::dspark_tensor_name(S16_DSPARK_PAT_LAYER_V_PROJ, di, dsp_prefixed), static_cast<size_t>(K_loc) * H_d, dl.v_proj) ||
                    !load_bf16_exact(*dsp_src, pack::dspark_tensor_name(S16_DSPARK_PAT_LAYER_Q_NORM, di, dsp_prefixed), HD, dl.q_norm) ||
                    !load_bf16_exact(*dsp_src, pack::dspark_tensor_name(S16_DSPARK_PAT_LAYER_K_NORM, di, dsp_prefixed), HD, dl.k_norm) ||
                    !load_bf16_exact(*dsp_src, pack::dspark_tensor_name(S16_DSPARK_PAT_LAYER_O_PROJ, di, dsp_prefixed), static_cast<size_t>(H_d) * Q_loc, dl.o_proj) ||
                    !load_bf16_exact(*dsp_src, pack::dspark_tensor_name(S16_DSPARK_PAT_LAYER_POST_ATTN_LAYERNORM, di, dsp_prefixed), H_d, dl.post_attention_layernorm) ||
                    !load_bf16_exact(*dsp_src, pack::dspark_tensor_name(S16_DSPARK_PAT_LAYER_MLP_GATE_PROJ, di, dsp_prefixed), static_cast<size_t>(I_loc) * H_d, dl.gate_proj) ||
                    !load_bf16_exact(*dsp_src, pack::dspark_tensor_name(S16_DSPARK_PAT_LAYER_MLP_UP_PROJ, di, dsp_prefixed), static_cast<size_t>(I_loc) * H_d, dl.up_proj) ||
                    !load_bf16_exact(*dsp_src, pack::dspark_tensor_name(S16_DSPARK_PAT_LAYER_MLP_DOWN_PROJ, di, dsp_prefixed), static_cast<size_t>(H_d) * I_loc, dl.down_proj)) {
                    return false;
                }
            }
        }
    }

    /* 4. Multimodal MoonViT3d + PatchMergerMLPV2 Weights */
    vision = VisionWeightStore{};
    if (cfg.has_vision != 0u &&
        ((hdr.flags & S16_PACK_FLAG_HAS_VISION) != 0u ||
         loader.find_entry(pack::k31_tensor_name(S16_PAT_VIT_PATCH_EMBED_PROJ)) != nullptr)) {
        const uint32_t vH   = cfg.vt_hidden_size;
        const uint32_t vI   = cfg.vt_intermediate_size;
        const uint32_t qH   = cfg.vt_qkv_hidden_size;
        const uint32_t pDim = cfg.vt_in_channels * cfg.vt_patch_size * cfg.vt_patch_size;
        const uint32_t pHW  = cfg.vt_pos_height * cfg.vt_pos_width;
        const uint32_t dMM  = cfg.mm_merged_in_dim();

        if (!load_bf16_exact(loader, pack::k31_tensor_name(S16_PAT_VIT_PATCH_EMBED_PROJ), static_cast<size_t>(vH) * pDim, vision.patch_embed_proj) ||
            !load_bf16_exact(loader, pack::k31_tensor_name(S16_PAT_VIT_PATCH_EMBED_POS_EMB), static_cast<size_t>(pHW) * vH, vision.patch_embed_pos) ||
            !load_bf16_exact(loader, pack::k31_tensor_name(S16_PAT_VIT_FINAL_LAYERNORM), vH, vision.final_layernorm) ||
            !load_bf16_exact(loader, pack::k31_tensor_name(S16_PAT_MM_PROJ_0_WEIGHT), static_cast<size_t>(dMM) * dMM, vision.mm_proj_0) ||
            !load_bf16_exact(loader, pack::k31_tensor_name(S16_PAT_MM_PROJ_2_WEIGHT), static_cast<size_t>(H) * dMM, vision.mm_proj_2) ||
            !load_bf16_exact(loader, pack::k31_tensor_name(S16_PAT_MM_POST_NORM_WEIGHT), H, vision.mm_post_norm)) {
            return false;
        }
        vision.blocks.resize(cfg.vt_num_hidden_layers);
        for (uint32_t b = 0u; b < cfg.vt_num_hidden_layers; ++b) {
            const int32_t B = static_cast<int32_t>(b);
            auto& blk       = vision.blocks[b];
            if (!load_bf16_exact(loader, pack::k31_tensor_name(S16_PAT_VIT_BLOCK_NORM0, B), vH, blk.norm0) ||
                !load_bf16_exact(loader, pack::k31_tensor_name(S16_PAT_VIT_BLOCK_NORM1, B), vH, blk.norm1) ||
                !load_bf16_exact(loader, pack::k31_tensor_name(S16_PAT_VIT_BLOCK_WQKV, B), static_cast<size_t>(3u * qH) * vH, blk.wqkv) ||
                !load_bf16_exact(loader, pack::k31_tensor_name(S16_PAT_VIT_BLOCK_WO, B), static_cast<size_t>(vH) * qH, blk.wo) ||
                !load_bf16_exact(loader, pack::k31_tensor_name(S16_PAT_VIT_BLOCK_MLP_FC0, B), static_cast<size_t>(vI) * vH, blk.fc0) ||
                !load_bf16_exact(loader, pack::k31_tensor_name(S16_PAT_VIT_BLOCK_MLP_FC1, B), static_cast<size_t>(vH) * vI, blk.fc1)) {
                return false;
            }
        }
    }

    build_certified_lm_head(cfg);
    return true;
}

/* ============================================================================
 * 2. DistributedKvKdaStore: OwnerCache COW Pages + Delta-Log Replay KDA + Radix
 * ============================================================================ */

void DistributedKvKdaStore::init(
    const S16ModelConfig& cfg,
    const S16ClusterTopology& topo,
    uint32_t my_rank,
    uint32_t world_size,
    uint32_t max_slots,
    uint32_t kv_pool_tokens,
    bool compress_radix_kda_bf16)
{
    const uint32_t owner_ways = (world_size == 16u) ? 8u : 1u;
    const OwnerCacheGeometry kv_geom = OwnerCacheGeometry::from_config(cfg, owner_ways);
    kv_vmm.init(kv_geom, kv_pool_tokens);

    const KdaStateGeometry kda_geom = KdaStateGeometry::from_config(cfg, world_size);
    const uint32_t clamped_slots = std::clamp<uint32_t>(max_slots, 1u, S16_MAX_SLOTS);
    kda_delta_mgr.init(kda_geom, clamped_slots, std::max<uint32_t>(2048u, clamped_slots * 8u));

    const uint32_t max_snaps = std::max<uint32_t>(64u, kv_vmm.max_pages());
    kda_snap_pool.init(max_snaps, compress_radix_kda_bf16);
    radix_cache.init(&kv_vmm, &kda_snap_pool, 0x533136ULL);

    mla_ord_to_owned_slot.fill(-1);
    owned_mla_count = 0u;
    for (uint32_t ord = 0u; ord < cfg.num_mla_layers; ++ord) {
        const bool owns = (world_size < 16u) || topo.is_mla_owner(my_rank, ord);
        if (owns) {
            mla_ord_to_owned_slot[ord] = static_cast<int32_t>(owned_mla_count++);
        }
    }

    const size_t total_pages = kv_vmm.max_pages();
    mla_pages.assign(total_pages * std::max<uint32_t>(1u, owned_mla_count) * kKvPageTokens, MlaFp8TokenEntry{});
    dsa_pages.assign(total_pages * std::max<uint32_t>(1u, cfg.num_mla_layers) * kKvPageTokens, DsaIndexKTokenEntry{});

    slot_page_tables.assign(clamped_slots, {});
    slot_seq_lens.assign(clamped_slots, 0u);
    slot_kda_ssm.assign(clamped_slots,
                        std::vector<float>(kda_geom.ssm_state_elems_per_slot, 0.0f));
    slot_kda_conv.assign(clamped_slots,
                         std::vector<bf16_t>(kda_geom.conv_state_elems_per_slot, bf16_t::from_float(0.0f)));
    slot_inflight_deltas.assign(clamped_slots, InFlightTreeDelta{});
    saved_kda_snapshots.assign(max_snaps, SavedKdaSnapshot{});
    slot_visual_embeds.assign(clamped_slots, {});
    slot_visual_cursor.assign(clamped_slots, 0u);
}

void DistributedKvKdaStore::reset_slot(uint32_t slot) {
    if (slot >= slot_page_tables.size()) return;
    for (uint32_t pid : slot_page_tables[slot]) {
        if (pid != kInvalidPageId) {
            kv_vmm.release_page(pid);
        }
    }
    slot_page_tables[slot].clear();
    slot_seq_lens[slot] = 0u;
    std::fill(slot_kda_ssm[slot].begin(), slot_kda_ssm[slot].end(), 0.0f);
    std::fill(slot_kda_conv[slot].begin(), slot_kda_conv[slot].end(), bf16_t::from_float(0.0f));
    slot_inflight_deltas[slot].num_nodes = 0u;
    slot_visual_embeds[slot].clear();
    slot_visual_cursor[slot] = 0u;
}

bool DistributedKvKdaStore::ensure_slot_pages_for_pos(uint32_t slot, uint32_t max_pos) {
    int32_t cow_src = -1;
    int32_t cow_dst = -1;
    return gpu_engine::ensure_slot_pages_for_pos_ex(*this, slot, max_pos, cow_src, cow_dst);
}

} // namespace s16::engine

namespace s16::gpu_engine {

void init_kv_kda_metadata_only_for_gpu(
    engine::DistributedKvKdaStore& store,
    const S16ModelConfig& cfg,
    const S16ClusterTopology& topo,
    uint32_t my_rank,
    uint32_t world_size,
    uint32_t max_slots,
    uint32_t kv_pool_tokens)
{
    const uint32_t owner_ways = (world_size == 16u) ? 8u : 1u;
    const OwnerCacheGeometry kv_geom = OwnerCacheGeometry::from_config(cfg, owner_ways);
    store.kv_vmm.init(kv_geom, kv_pool_tokens);

    const KdaStateGeometry kda_geom = KdaStateGeometry::from_config(cfg, world_size);
    const uint32_t clamped_slots = std::clamp<uint32_t>(max_slots, 1u, S16_MAX_SLOTS);
    store.kda_delta_mgr.init(kda_geom, clamped_slots, std::max<uint32_t>(2048u, clamped_slots * 8u));

    const uint32_t max_snaps = KdaSnapshotPool::gpu_capacity(store.kv_vmm.max_pages());
    store.kda_snap_pool.init(max_snaps, false);
    store.radix_cache.init(&store.kv_vmm, &store.kda_snap_pool, 0x533136ULL);

    store.mla_ord_to_owned_slot.fill(-1);
    store.owned_mla_count = 0u;
    for (uint32_t ord = 0u; ord < cfg.num_mla_layers; ++ord) {
        const bool owns = (world_size < 16u) || topo.is_mla_owner(my_rank, ord);
        if (owns) {
            store.mla_ord_to_owned_slot[ord] = static_cast<int32_t>(store.owned_mla_count++);
        }
    }

    /* Omit multi-GiB host mla_pages / dsa_pages / slot_kda_ssm arrays when GPU runner owns device VMM! */
    store.mla_pages.clear();
    store.dsa_pages.clear();
    store.slot_page_tables.assign(clamped_slots, {});
    store.slot_seq_lens.assign(clamped_slots, 0u);
    store.slot_kda_ssm.assign(clamped_slots, {});
    store.slot_kda_conv.assign(clamped_slots, {});
    store.slot_inflight_deltas.assign(clamped_slots, engine::DistributedKvKdaStore::InFlightTreeDelta{});
    store.saved_kda_snapshots.clear();
    store.slot_visual_embeds.assign(clamped_slots, {});
    store.slot_visual_cursor.assign(clamped_slots, 0u);
}

bool ensure_slot_pages_for_pos_ex(
    engine::DistributedKvKdaStore& store,
    uint32_t slot,
    uint32_t max_pos,
    int32_t& out_cow_src_pid,
    int32_t& out_cow_dst_pid)
{
    out_cow_src_pid = -1;
    out_cow_dst_pid = -1;
    if (slot >= store.slot_page_tables.size()) return false;

    const uint32_t needed_blocks = (max_pos / kKvPageTokens) + 1u;
    if (needed_blocks > store.kv_vmm.max_pages()) return false;
    auto& pt = store.slot_page_tables[slot];
    while (pt.size() < needed_blocks) {
        uint32_t pid = store.kv_vmm.alloc_page();
        while (pid == kInvalidPageId && store.radix_cache.evict_lru_leaves(1u))
            pid = store.kv_vmm.alloc_page();
        if (pid == kInvalidPageId) return false;
        pt.push_back(pid);
    }

    const uint32_t last_blk = max_pos / kKvPageTokens;
    bool copied = false;
    const uint32_t old_pid = pt[last_blk];
    uint32_t writable_pid = store.kv_vmm.ensure_writable_cow(old_pid, copied);
    // A full and several partial checkpoints can all hold the same page.
    // Evict until we can allocate or until the slot owns it exclusively.
    while (writable_pid == kInvalidPageId && store.radix_cache.evict_lru_leaves(1u))
        writable_pid = store.kv_vmm.ensure_writable_cow(old_pid, copied);
    if (writable_pid == kInvalidPageId) return false;
    if (copied) {
        out_cow_src_pid = static_cast<int32_t>(old_pid);
        out_cow_dst_pid = static_cast<int32_t>(writable_pid);
        if (!store.mla_pages.empty() && store.owned_mla_count > 0u) {
            const size_t mla_stride = static_cast<size_t>(store.owned_mla_count) * kKvPageTokens;
            std::memcpy(store.mla_pages.data() + static_cast<size_t>(writable_pid) * mla_stride,
                        store.mla_pages.data() + static_cast<size_t>(old_pid) * mla_stride,
                        mla_stride * sizeof(MlaFp8TokenEntry));
        }
        const uint32_t num_mla = store.kv_vmm.geometry().num_mla_layers;
        if (!store.dsa_pages.empty() && num_mla > 0u) {
            const size_t dsa_stride = static_cast<size_t>(num_mla) * kKvPageTokens;
            std::memcpy(store.dsa_pages.data() + static_cast<size_t>(writable_pid) * dsa_stride,
                        store.dsa_pages.data() + static_cast<size_t>(old_pid) * dsa_stride,
                        dsa_stride * sizeof(DsaIndexKTokenEntry));
        }
        pt[last_blk] = writable_pid;
    }
    return true;
}

} // namespace s16::gpu_engine

namespace s16::engine {

void DistributedKvKdaStore::commit_tree_truncation(
    const S16ModelConfig& cfg,
    uint32_t tp_size,
    const CoalescedTruncateItem& item,
    const WireTreeCmd* tree_cmd)
{
    const uint32_t slot = static_cast<uint32_t>(item.slot);
    if (slot >= slot_page_tables.size()) return;

    const auto& delta = slot_inflight_deltas[slot];
    if ((item.flags & kTruncFlagReplayDeltaLog) != 0u && delta.num_nodes > 0u) {
        uint16_t path[kMaxWireTreeNodes]{};
        uint32_t tau = 0u;
        if (tree_cmd && item.accepted_tree_leaf >= 0) {
            tau = tree_cmd->extract_root_to_leaf_path(
                static_cast<uint16_t>(item.accepted_tree_leaf), path);
        } else {
            for (uint16_t b = 0u; b < delta.num_nodes && b < 32u; ++b) {
                if ((item.accepted_path_mask & (1u << b)) != 0u) {
                    path[tau++] = b;
                }
            }
        }

        const uint32_t H_loc = cfg.kda_num_heads / std::max<uint32_t>(1u, tp_size);
        const uint32_t D     = cfg.kda_head_dim;
        const uint32_t W_n   = delta.num_nodes;
        const uint32_t CH    = 3u;

        /* Replay ONLY the `tau` accepted root-to-leaf path nodes in-place onto committed KDA state! */
        for (uint32_t ko = 0u; ko < cfg.num_kda_layers; ++ko) {
            for (uint32_t h = 0u; h < H_loc; ++h) {
                const size_t lh = static_cast<size_t>(ko) * H_loc + h;
                float* ssm_ptr  = slot_kda_ssm[slot].data() + lh * D * D;
                bf16_t* conv_ptr= slot_kda_conv[slot].data() + lh * 3u * CH * D;

                KdaDeltaLogSlotManager::replay_accepted_path_single_head(
                    ssm_ptr,
                    conv_ptr,
                    D,
                    CH,
                    path,
                    tau,
                    delta.k_hat.data()   + lh * W_n * D,
                    delta.v_conv.data()  + lh * W_n * D,
                    delta.g_log.data()   + lh * W_n * D,
                    delta.beta.data()    + lh * W_n,
                    delta.raw_qkv.data() + lh * W_n * 3u * D);
            }
        }

        /* Compact accepted MLA/DSA KV entries from verify batch offsets [base_pos + path[step]]
         * into contiguous logical positions [base_pos + step]! */
        if (tree_cmd && tau > 1u) {
            const uint32_t base_pos = static_cast<uint32_t>(tree_cmd->base_pos);
            for (uint32_t step = 1u; step < tau; ++step) {
                const uint32_t src_pos = base_pos + path[step];
                const uint32_t dst_pos = base_pos + step;
                if (src_pos == dst_pos) continue;
                (void)ensure_slot_pages_for_pos(slot, dst_pos);

                const uint32_t src_pid = slot_page_tables[slot][src_pos / kKvPageTokens];
                const uint32_t dst_pid = slot_page_tables[slot][dst_pos / kKvPageTokens];
                const uint32_t src_off = src_pos % kKvPageTokens;
                const uint32_t dst_off = dst_pos % kKvPageTokens;

                for (uint32_t ow = 0u; ow < owned_mla_count; ++ow) {
                    mla_pages[(static_cast<size_t>(dst_pid) * owned_mla_count + ow) * kKvPageTokens + dst_off] =
                        mla_pages[(static_cast<size_t>(src_pid) * owned_mla_count + ow) * kKvPageTokens + src_off];
                }
                for (uint32_t mo = 0u; mo < cfg.num_mla_layers; ++mo) {
                    dsa_pages[(static_cast<size_t>(dst_pid) * cfg.num_mla_layers + mo) * kKvPageTokens + dst_off] =
                        dsa_pages[(static_cast<size_t>(src_pid) * cfg.num_mla_layers + mo) * kKvPageTokens + src_off];
                }
            }
        }
    }

    const uint32_t new_len = static_cast<uint32_t>(std::max<int32_t>(0, item.new_seq_len));
    slot_seq_lens[slot] = new_len;
    const uint32_t keep_pages = (new_len == 0u) ? 0u : ((new_len + kKvPageTokens - 1u) / kKvPageTokens);
    auto& pt = slot_page_tables[slot];
    while (pt.size() > keep_pages) {
        kv_vmm.release_page(pt.back());
        pt.pop_back();
    }
}

uint32_t DistributedKvKdaStore::capture_kda_snapshot(uint32_t slot, bool compress_bf16) {
    if (slot >= slot_kda_ssm.size()) return kInvalidKdaSnapshotId;
    uint32_t sid = kda_snap_pool.alloc_snapshot();
    while (sid == kInvalidKdaSnapshotId && radix_cache.evict_lru_leaves(1u))
        sid = kda_snap_pool.alloc_snapshot();
    if (sid == kInvalidKdaSnapshotId) return kInvalidKdaSnapshotId;
    auto& dst = saved_kda_snapshots[sid];
    dst.compressed_bf16 = compress_bf16;
    dst.conv_bf16       = slot_kda_conv[slot];
    if (compress_bf16) {
        dst.ssm_f32.clear();
        dst.ssm_bf16.resize(slot_kda_ssm[slot].size());
        KdaSnapshotPool::pack_ssm_f32_to_bf16(
            slot_kda_ssm[slot].data(), dst.ssm_bf16.data(), slot_kda_ssm[slot].size());
    } else {
        dst.ssm_bf16.clear();
        dst.ssm_f32 = slot_kda_ssm[slot];
    }
    return sid;
}

bool DistributedKvKdaStore::restore_kda_snapshot(uint32_t slot, uint32_t snap_id) {
    if (slot >= slot_kda_ssm.size() || snap_id >= saved_kda_snapshots.size()) return false;
    const auto& src = saved_kda_snapshots[snap_id];
    if (src.conv_bf16.size() != slot_kda_conv[slot].size()) return false;
    slot_kda_conv[slot] = src.conv_bf16;
    if (src.compressed_bf16) {
        if (src.ssm_bf16.size() != slot_kda_ssm[slot].size()) return false;
        KdaSnapshotPool::unpack_ssm_bf16_to_f32(
            src.ssm_bf16.data(), slot_kda_ssm[slot].data(), slot_kda_ssm[slot].size());
    } else {
        if (src.ssm_f32.size() != slot_kda_ssm[slot].size()) return false;
        slot_kda_ssm[slot] = src.ssm_f32;
    }
    return true;
}

/* ============================================================================
 * 3. Multimodal Image Encoding (`MoonViT3d` + `PatchMergerMLPV2`)
 * ============================================================================ */

bool encode_multimodal_images_into_slot(
    const S16ModelConfig& cfg,
    const ShardedModelWeights& weights,
    DistributedKvKdaStore& state,
    uint32_t slot,
    const void* image_refs_raw,
    uint32_t num_images)
{
    if (slot >= state.slot_visual_embeds.size() || !image_refs_raw || num_images == 0u || !cfg.has_vision) {
        return false;
    }
    const auto* imgs = static_cast<const s16_image_ref_t*>(image_refs_raw);
    auto& dst_embeds = state.slot_visual_embeds[slot];
    dst_embeds.clear();
    state.slot_visual_cursor[slot] = 0u;

    if (weights.vision.patch_embed_proj.empty() ||
        weights.vision.patch_embed_pos.empty() ||
        weights.vision.final_layernorm.empty() ||
        weights.vision.mm_proj_0.empty() ||
        weights.vision.mm_proj_2.empty() ||
        weights.vision.mm_post_norm.empty()) {
        return false;
    }

    cpu_ref::VisionWeightsView vw{};
    vw.patch_proj      = weights.vision.patch_embed_proj.data();
    vw.patch_pos_emb   = weights.vision.patch_embed_pos.data();
    vw.final_layernorm = weights.vision.final_layernorm.data();
    vw.mm_proj_0       = weights.vision.mm_proj_0.data();
    vw.mm_proj_2       = weights.vision.mm_proj_2.data();
    vw.mm_post_norm    = weights.vision.mm_post_norm.data();
    vw.blocks.resize(weights.vision.blocks.size());
    for (size_t b = 0u; b < weights.vision.blocks.size(); ++b) {
        vw.blocks[b].norm0 = weights.vision.blocks[b].norm0.data();
        vw.blocks[b].norm1 = weights.vision.blocks[b].norm1.data();
        vw.blocks[b].wqkv  = weights.vision.blocks[b].wqkv.data();
        vw.blocks[b].wo    = weights.vision.blocks[b].wo.data();
        vw.blocks[b].fc0   = weights.vision.blocks[b].fc0.data();
        vw.blocks[b].fc1   = weights.vision.blocks[b].fc1.data();
    }

    const uint32_t H   = cfg.hidden_size;
    const uint32_t P   = cfg.vt_patch_size;
    const uint32_t MRG = cfg.mm_merge_kernel;

    for (uint32_t im = 0u; im < num_images; ++im) {
        const auto& ref = imgs[im];
        const uint32_t tf = std::clamp<uint32_t>(ref.temporal_frames > 0u ? ref.temporal_frames : 1u, 1u, cfg.vt_pos_time);
        const uint32_t hp = std::max<uint32_t>(P * MRG, (ref.height / (P * MRG)) * (P * MRG));
        const uint32_t wp = std::max<uint32_t>(P * MRG, (ref.width  / (P * MRG)) * (P * MRG));
        const uint32_t merged_tokens = (hp / (P * MRG)) * (wp / (P * MRG));

        std::vector<float> rgb_chw_t(static_cast<size_t>(tf) * 3u * hp * wp, 0.0f);
        if (ref.pixels_or_bytes && ref.byte_len > 0u) {
            if (ref.pixel_format == 1u && ref.byte_len >= rgb_chw_t.size() * sizeof(float)) {
                std::memcpy(rgb_chw_t.data(), ref.pixels_or_bytes, rgb_chw_t.size() * sizeof(float));
            } else {
                /* Convert RGB8 HWC -> normalized CHW float [-1, +1] */
                for (uint32_t t = 0u; t < tf; ++t) {
                    for (uint32_t y = 0u; y < hp; ++y) {
                        for (uint32_t x = 0u; x < wp; ++x) {
                            const size_t hwc_base = ((static_cast<size_t>(t) * hp + y) * wp + x) * 3u;
                            for (uint32_t c = 0u; c < 3u; ++c) {
                                const uint8_t px = ref.pixels_or_bytes[(hwc_base + c) % ref.byte_len];
                                rgb_chw_t[((static_cast<size_t>(t) * 3u + c) * hp + y) * wp + x] =
                                    (static_cast<float>(px) / 127.5f) - 1.0f;
                            }
                        }
                    }
                }
            }
        }

        /* Full 27-layer MoonViT3d (Conv2d + bicubic 2D/temporal pos emb + 2D RoPE MHA + PatchMergerMLPV2) */
        std::vector<bf16_t> mm_out_bf16(static_cast<size_t>(merged_tokens) * H);
        cpu_ref::moonvit3d_encode_image_ref(
            rgb_chw_t.data(), tf, hp, wp, &vw, mm_out_bf16.data(), cfg);
        dst_embeds.insert(dst_embeds.end(), mm_out_bf16.begin(), mm_out_bf16.end());
    }
    return true;
}

/* ============================================================================
 * 4. Full W-Rank Distributed Forward Execution (KDA + OwnerCache MLA + Latent MoE)
 * ============================================================================ */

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
    bool is_prefill_step)
{
#if defined(__clang__)
    // Match the scalar MLA and MoE oracles at BF16 rounding boundaries.
#pragma clang fp contract(off)
#endif
    if (!rows || num_rows == 0u) return false;

    const uint32_t W = weights.world_size;
    const uint32_t R = weights.rank;
    const uint32_t H = cfg.hidden_size;
    const uint32_t V = cfg.vocab_size;
    const uint32_t V_loc = V / W;
    const uint32_t V_off = R * V_loc;

    auto ar_f32 = [&](std::vector<float>& vec) {
        if (fabric && W > 1u) {
            std::vector<float> tmp(vec.size(), 0.0f);
            fabric->ar16_f32(inout_rdma_seq++, vec.data(), tmp.data(), vec.size());
            vec.swap(tmp);
        }
    };
    auto ag_bytes = [&](const void* loc, size_t loc_bytes, void* all_out) {
        if (fabric && W > 1u) {
            fabric->pair_ag16(inout_rdma_seq++, loc, loc_bytes, all_out);
        } else {
            std::memcpy(all_out, loc, loc_bytes);
        }
    };

    /* Ensure KV pages are allocated for every batch row */
    for (uint32_t r = 0u; r < num_rows; ++r) {
        const uint32_t sl  = static_cast<uint32_t>(rows[r].slot);
        const uint32_t pos = static_cast<uint32_t>(rows[r].pos);
        if (!state.ensure_slot_pages_for_pos(sl, pos)) {
            return false;
        }
    }

    // Prefill is linear within each slot. Tree verification can also
    // contain a single row, so its mode cannot be inferred from row count.
    const bool is_contiguous_prefill = is_prefill_step;
    std::array<const PrefillSpan*, S16_MAX_SLOTS> spans{};
    if (is_prefill_step) {
        for (const auto& span : out_result.prefill_spans) {
            if (span.slot >= spans.size()) return false;
            spans[span.slot] = &span;
        }
    }

    /* 1. Vocab-Parallel Embedding Lookup + Multimodal <|media_pad|> Scatter */
    std::vector<float> x_embed_f32(static_cast<size_t>(num_rows) * H, 0.0f);
    for (uint32_t r = 0u; r < num_rows; ++r) {
        const int32_t tok = rows[r].token_id;
        if (tok >= static_cast<int32_t>(V_off) && tok < static_cast<int32_t>(V_off + V_loc)) {
            const bf16_t* erow =
                weights.embed_vocab_shard.data() + static_cast<size_t>(tok - static_cast<int32_t>(V_off)) * H;
            float* dst = x_embed_f32.data() + static_cast<size_t>(r) * H;
            for (uint32_t d = 0u; d < H; ++d) dst[d] = erow[d].to_float();
        }
    }
    ar_f32(x_embed_f32);

    std::vector<bf16_t> x_embed(static_cast<size_t>(num_rows) * H);
    for (uint32_t r = 0u; r < num_rows; ++r) {
        const uint32_t sl = static_cast<uint32_t>(rows[r].slot);
        bf16_t* dst = x_embed.data() + static_cast<size_t>(r) * H;
        if (rows[r].token_id == cfg.media_placeholder_token_id &&
            sl < state.slot_visual_embeds.size()) {
            const size_t cur = state.slot_visual_cursor[sl];
            const auto& vem  = state.slot_visual_embeds[sl];
            if ((cur + 1u) * H <= vem.size()) {
                std::memcpy(dst, vem.data() + cur * H, H * sizeof(bf16_t));
                ++state.slot_visual_cursor[sl];
                continue;
            }
        }
        const float* src = x_embed_f32.data() + static_cast<size_t>(r) * H;
        for (uint32_t d = 0u; d < H; ++d) dst[d] = bf16_t::from_float(src[d]);
    }

    /* 2. AttnResidual Stream State: p [M, H], bank [M, NB, H], nvb */
    const uint32_t NB = cfg.attn_res_num_blocks;
    std::vector<bf16_t> running_p(static_cast<size_t>(num_rows) * H);
    std::vector<bf16_t> res_bank(static_cast<size_t>(num_rows) * NB * H, bf16_t::from_float(0.0f));
    std::vector<bf16_t> h_in(static_cast<size_t>(num_rows) * H);
    std::vector<bf16_t> sublayer_out(static_cast<size_t>(num_rows) * H);
    std::vector<bf16_t> mix_scratch(static_cast<size_t>(num_rows) * H);
    uint32_t nvb = 0u;

    const size_t tap_dim = static_cast<size_t>(cfg.dspark_num_taps) * H;
    out_result.dspark_row_taps.assign(static_cast<size_t>(num_rows) * tap_dim, bf16_t::from_float(0.0f));
    out_result.dspark_last_row_taps.assign(tap_dim, bf16_t::from_float(0.0f));
    if (record_layer_probes) {
        out_result.probe_attn_out.assign(cfg.num_hidden_layers, {});
        out_result.probe_ffn_out.assign(cfg.num_hidden_layers, {});
        out_result.probe_attnres_mix.assign(cfg.num_hidden_layers, {});
        out_result.probe_attnres_nvb.assign(cfg.num_hidden_layers, 0u);
    }

    /* Reset in-flight KDA delta logs for slots participating in non-prefill tree/decode verify */
    if (!is_contiguous_prefill) {
        const uint32_t H_kda_loc = cfg.kda_num_heads / W;
        const uint32_t D_kda     = cfg.kda_head_dim;
        /* Count tree nodes per slot */
        std::unordered_map<uint32_t, uint16_t> slot_node_counts;
        for (uint32_t r = 0u; r < num_rows; ++r) {
            ++slot_node_counts[static_cast<uint32_t>(rows[r].slot)];
        }
        for (const auto& kv : slot_node_counts) {
            const uint32_t sl = kv.first;
            const uint16_t wn = kv.second;
            auto& dl = state.slot_inflight_deltas[sl];
            dl.num_nodes = wn;
            const size_t lh_total = static_cast<size_t>(cfg.num_kda_layers) * H_kda_loc;
            dl.k_hat.assign(lh_total * wn * D_kda, 0.0f);
            dl.v_conv.assign(lh_total * wn * D_kda, 0.0f);
            dl.g_log.assign(lh_total * wn * D_kda, 0.0f);
            dl.beta.assign(lh_total * wn, 0.0f);
            dl.raw_qkv.assign(lh_total * wn * 3u * D_kda, bf16_t::from_float(0.0f));
            if (record_layer_probes) {
                dl.verify_inflight_ssm.assign(
                    wn, std::vector<float>(lh_total * D_kda * D_kda, 0.0f));
            } else {
                dl.verify_inflight_ssm.clear();
            }
        }
    }

    /* 3. Execute All `num_hidden_layers` (93 Layers on Kimi K3.1 Pro) */
    for (uint32_t l = 0u; l < cfg.num_hidden_layers; ++l) {
        const auto& ly = weights.layers[l];

        /* 3A. Pre-Attention AttnResidual Aggregation (+ Post-Mix Bank Snapshot & DSpark Tap for L-1!) */
        if (l == 0u) {
            cpu_ref::attn_residual_init_l0_bf16(
                x_embed.data(), ly.input_layernorm.data(),
                running_p.data(), res_bank.data(), nvb,
                h_in.data(), num_rows, H, NB, cfg.rms_norm_eps);
            std::memcpy(mix_scratch.data(), x_embed.data(), x_embed.size() * sizeof(bf16_t));
        } else {
            const int32_t prev_tap = cfg.dspark_tap_index(l - 1u);
            cpu_ref::attn_residual_aggregate_bf16(
                sublayer_out.data(), running_p.data(), res_bank.data(), nvb,
                cfg.writes_attn_res_bank_pre_attn(l),
                ly.self_attn_res_norm.data(), ly.self_attn_res_proj.data(),
                ly.input_layernorm.data(),
                mix_scratch.data(), h_in.data(),
                num_rows, H, NB, cfg.rms_norm_eps);
            if (prev_tap >= 0 && static_cast<uint32_t>(prev_tap) < cfg.dspark_num_taps) {
                // A boundary has moved the folded prefix into the last bank slot.
                auto prefix = [&](uint32_t row) {
                    return cfg.writes_attn_res_bank_pre_attn(l)
                        ? res_bank.data() + (static_cast<size_t>(row) * NB + nvb - 1u) * H
                        : running_p.data() + static_cast<size_t>(row) * H;
                };
                for (uint32_t r = 0u; r < num_rows; ++r) {
                    std::memcpy(
                        out_result.dspark_row_taps.data() +
                            static_cast<size_t>(r) * tap_dim + static_cast<size_t>(prev_tap) * H,
                        prefix(r),
                        H * sizeof(bf16_t));
                }
                std::memcpy(
                    out_result.dspark_last_row_taps.data() + static_cast<size_t>(prev_tap) * H,
                    prefix(num_rows - 1u),
                    H * sizeof(bf16_t));
            }
        }
        if (record_layer_probes) {
            out_result.probe_attnres_nvb[l] = nvb;
            out_result.probe_attnres_mix[l].resize(mix_scratch.size());
            for (size_t i = 0u; i < mix_scratch.size(); ++i) {
                out_result.probe_attnres_mix[l][i] = mix_scratch[i].to_float();
            }
        }

        /* 3B. Attention Sublayer: KDA (69 layers) vs Sparse-MLA + Strict-NoPE DSA (24 layers) */
        if (cfg.is_kda_layer(l)) {
            const uint32_t ko    = static_cast<uint32_t>(cfg.kda_ordinal(l));
            const uint32_t H_loc = cfg.kda_num_heads / W;
            const uint32_t D_kda = cfg.kda_head_dim;
            const uint32_t P_loc = H_loc * D_kda;
            const uint32_t Rf    = cfg.kda_forget_rank;
            const uint32_t Rf_loc = ly.kda_f_a_proj.size() == static_cast<size_t>(Rf) * H ? Rf : Rf / W;

            std::vector<float> q_raw_f(static_cast<size_t>(num_rows) * P_loc);
            std::vector<float> k_raw_f(static_cast<size_t>(num_rows) * P_loc);
            std::vector<float> v_raw_f(static_cast<size_t>(num_rows) * P_loc);
            std::vector<float> g_out_f(static_cast<size_t>(num_rows) * P_loc);
            std::vector<float> b_raw_f(static_cast<size_t>(num_rows) * H_loc);
            std::vector<float> fa_loc(static_cast<size_t>(num_rows) * Rf_loc);

            cpu_ref::gemm_bf16_f32(h_in.data(), ly.kda_q_proj.data(), q_raw_f.data(), num_rows, P_loc, H);
            cpu_ref::gemm_bf16_f32(h_in.data(), ly.kda_k_proj.data(), k_raw_f.data(), num_rows, P_loc, H);
            cpu_ref::gemm_bf16_f32(h_in.data(), ly.kda_v_proj.data(), v_raw_f.data(), num_rows, P_loc, H);
            cpu_ref::gemm_bf16_f32(h_in.data(), ly.attn_g_proj.data(), g_out_f.data(), num_rows, P_loc, H);
            cpu_ref::gemm_bf16_f32(h_in.data(), ly.kda_b_proj.data(),  b_raw_f.data(), num_rows, H_loc, H);
            cpu_ref::gemm_bf16_f32(h_in.data(), ly.kda_f_a_proj.data(), fa_loc.data(), num_rows, Rf_loc, H);

            /* Gather rank-128 forget bottleneck f_a across all W ranks via 2-hop PAIR_AG16! */
            std::vector<bf16_t> fa_loc_bf16(fa_loc.size());
            for (size_t i = 0u; i < fa_loc.size(); ++i) fa_loc_bf16[i] = bf16_t::from_float(fa_loc[i]);
            std::vector<bf16_t> fa_full_bf16(static_cast<size_t>(num_rows) * Rf);
            if (Rf_loc != Rf) {
                /* Gather [W, num_rows, Rf_loc] and transpose to [num_rows, Rf] */
                std::vector<bf16_t> gathered(static_cast<size_t>(W) * num_rows * Rf_loc);
                ag_bytes(fa_loc_bf16.data(), fa_loc_bf16.size() * sizeof(bf16_t), gathered.data());
                for (uint32_t rk = 0u; rk < W; ++rk) {
                    for (uint32_t row = 0u; row < num_rows; ++row) {
                        std::memcpy(
                            fa_full_bf16.data() + static_cast<size_t>(row) * Rf + static_cast<size_t>(rk) * Rf_loc,
                            gathered.data() + (static_cast<size_t>(rk) * num_rows + row) * Rf_loc,
                            Rf_loc * sizeof(bf16_t));
                    }
                }
            } else {
                fa_full_bf16.swap(fa_loc_bf16);
            }

            std::vector<float> a_raw_f(static_cast<size_t>(num_rows) * P_loc);
            cpu_ref::gemm_bf16_f32(fa_full_bf16.data(), ly.kda_f_b_proj.data(), a_raw_f.data(), num_rows, P_loc, Rf);

            // Match the BF16 inputs to the device forget, beta, and output gates.
            for (auto* proj : {&a_raw_f, &b_raw_f, &g_out_f}) {
                for (float& x : *proj) x = bf16_t::from_float(x).to_float();
            }

            std::vector<bf16_t> q_raw_b(q_raw_f.size()), k_raw_b(k_raw_f.size()), v_raw_b(v_raw_f.size());
            for (size_t i = 0u; i < q_raw_f.size(); ++i) {
                q_raw_b[i] = bf16_t::from_float(q_raw_f[i]);
                k_raw_b[i] = bf16_t::from_float(k_raw_f[i]);
                v_raw_b[i] = bf16_t::from_float(v_raw_f[i]);
            }

            /* Process KDA recurrence per participating slot (chunkwise WY prefill or tree verify!) */
            std::vector<float> kda_attn_out(static_cast<size_t>(num_rows) * P_loc, 0.0f);

            uint32_t row_begin = 0u;
            while (row_begin < num_rows) {
                const uint32_t sl = static_cast<uint32_t>(rows[row_begin].slot);
                uint32_t row_end = row_begin + 1u;
                while (row_end < num_rows && static_cast<uint32_t>(rows[row_end].slot) == sl) {
                    ++row_end;
                }
                const uint32_t sl_rows = row_end - row_begin;

                std::vector<int16_t> local_parents(sl_rows);
                for (uint32_t i = 0u; i < sl_rows; ++i) {
                    if (is_contiguous_prefill) {
                        local_parents[i] = (i == 0u) ? static_cast<int16_t>(-1) : static_cast<int16_t>(i - 1u);
                    } else {
                        const int32_t pr = rows[row_begin + i].parent_row;
                        local_parents[i] = (pr < 0) ? static_cast<int16_t>(-1)
                                                    : static_cast<int16_t>(pr - static_cast<int32_t>(row_begin));
                    }
                }

                /* Gather slot's 3-token BF16 conv history [3, P_loc] for q, k, v */
                std::vector<bf16_t> q_hist(3u * P_loc), k_hist(3u * P_loc), v_hist(3u * P_loc);
                for (uint32_t h = 0u; h < H_loc; ++h) {
                    const size_t lh = static_cast<size_t>(ko) * H_loc + h;
                    const bf16_t* base = state.slot_kda_conv[sl].data() + lh * 9u * D_kda;
                    for (uint32_t t = 0u; t < 3u; ++t) {
                        std::memcpy(q_hist.data() + t * P_loc + h * D_kda, base + (0u * 3u + t) * D_kda, D_kda * sizeof(bf16_t));
                        std::memcpy(k_hist.data() + t * P_loc + h * D_kda, base + (1u * 3u + t) * D_kda, D_kda * sizeof(bf16_t));
                        std::memcpy(v_hist.data() + t * P_loc + h * D_kda, base + (2u * 3u + t) * D_kda, D_kda * sizeof(bf16_t));
                    }
                }

                std::vector<float> q_conv(static_cast<size_t>(sl_rows) * P_loc);
                std::vector<float> k_conv(static_cast<size_t>(sl_rows) * P_loc);
                std::vector<float> v_conv(static_cast<size_t>(sl_rows) * P_loc);

                cpu_ref::kda_short_conv1d_silu_step(
                    q_raw_b.data() + static_cast<size_t>(row_begin) * P_loc,
                    local_parents.data(), ly.kda_q_conv1d.data(), q_hist.data(),
                    q_conv.data(), sl_rows, P_loc);
                cpu_ref::kda_short_conv1d_silu_step(
                    k_raw_b.data() + static_cast<size_t>(row_begin) * P_loc,
                    local_parents.data(), ly.kda_k_conv1d.data(), k_hist.data(),
                    k_conv.data(), sl_rows, P_loc);
                cpu_ref::kda_short_conv1d_silu_step(
                    v_raw_b.data() + static_cast<size_t>(row_begin) * P_loc,
                    local_parents.data(), ly.kda_v_conv1d.data(), v_hist.data(),
                    v_conv.data(), sl_rows, P_loc);

                std::vector<float> q_hat(q_conv.size()), k_hat(k_conv.size());
                cpu_ref::l2_norm_heads_f32(q_conv.data(), q_hat.data(), sl_rows, H_loc, D_kda, cfg.kda_l2_norm_eps);
                cpu_ref::l2_norm_heads_f32(k_conv.data(), k_hat.data(), sl_rows, H_loc, D_kda, cfg.kda_l2_norm_eps);

                std::vector<float> g_log(q_conv.size()), beta(static_cast<size_t>(sl_rows) * H_loc);
                cpu_ref::kda_safe_gate_f32(
                    a_raw_f.data() + static_cast<size_t>(row_begin) * P_loc,
                    ly.kda_a_log.data(), ly.kda_dt_bias.data(),
                    b_raw_f.data() + static_cast<size_t>(row_begin) * H_loc,
                    g_log.data(), beta.data(),
                    sl_rows, H_loc, D_kda, cfg.kda_gate_lower_bound);

                float* ssm_layer =
                    state.slot_kda_ssm[sl].data() + static_cast<size_t>(ko) * H_loc * D_kda * D_kda;

                if (is_contiguous_prefill) {
                    // The model executes once. Save the recurrent state of
                    // this layer at the requested page boundaries in transit.
                    const auto* span = spans[sl];
                    uint32_t start = 0u;
                    for (uint32_t j = 0u; start < sl_rows; ++j) {
                        const bool snap = span && j < 3u && span->snap_rows[j];
                        const uint32_t stop = snap ? span->snap_rows[j] : sl_rows;
                        if (stop <= start || stop > sl_rows) return false;
                        const size_t off = static_cast<size_t>(start) * P_loc;
                        cpu_ref::kda_chunkwise_wy_prefill_f32(
                            q_hat.data() + off, k_hat.data() + off, v_conv.data() + off,
                            g_log.data() + off, beta.data() + static_cast<size_t>(start) * H_loc,
                            ssm_layer, kda_attn_out.data() + static_cast<size_t>(row_begin) * P_loc + off,
                            stop - start, H_loc, D_kda);
                        if (snap) {
                            auto& dst = state.saved_kda_snapshots[span->snap_ids[j]];
                            const size_t stride = static_cast<size_t>(P_loc) * D_kda;
                            std::copy_n(ssm_layer, stride, dst.ssm_f32.data() + ko * stride);
                        }
                        start = stop;
                    }

                    uint32_t checkpoint = 0u;
                    /* Commit trailing 3 raw tokens into slot's conv_state directly */
                    for (uint32_t step = 0u; step < sl_rows; ++step) {
                        for (uint32_t h = 0u; h < H_loc; ++h) {
                            const size_t lh = static_cast<size_t>(ko) * H_loc + h;
                            bf16_t* cbase = state.slot_kda_conv[sl].data() + lh * 9u * D_kda;
                            const bf16_t* srcs[3] = {
                                q_raw_b.data() + static_cast<size_t>(row_begin + step) * P_loc + h * D_kda,
                                k_raw_b.data() + static_cast<size_t>(row_begin + step) * P_loc + h * D_kda,
                                v_raw_b.data() + static_cast<size_t>(row_begin + step) * P_loc + h * D_kda
                            };
                            for (uint32_t ch = 0u; ch < 3u; ++ch) {
                                bf16_t* hist = cbase + ch * 3u * D_kda;
                                std::memmove(hist, hist + D_kda, 2u * D_kda * sizeof(bf16_t));
                                std::memcpy(hist + 2u * D_kda, srcs[ch], D_kda * sizeof(bf16_t));
                            }
                        }
                        if (span && checkpoint < 3u && span->snap_rows[checkpoint] == step + 1u) {
                            auto& dst = state.saved_kda_snapshots[span->snap_ids[checkpoint++]];
                            const size_t stride = 9u * P_loc;
                            std::copy_n(state.slot_kda_conv[sl].data() + ko * stride, stride,
                                        dst.conv_bf16.data() + ko * stride);
                        }
                    }
                    state.slot_seq_lens[sl] = static_cast<uint32_t>(rows[row_end - 1u].pos + 1);
                } else {
                    /* Speculative Tree / Decode Verify: non-mutating tree forward + exact FP32 Delta-Log capture! */
                    cpu_ref::kda_recurrent_tree_forward_f32(
                        q_hat.data(), k_hat.data(), v_conv.data(), g_log.data(), beta.data(),
                        local_parents.data(), ssm_layer,
                        kda_attn_out.data() + static_cast<size_t>(row_begin) * P_loc,
                        sl_rows, H_loc, D_kda);

                    auto& dl = state.slot_inflight_deltas[sl];
                    for (uint32_t h = 0u; h < H_loc; ++h) {
                        const size_t lh = static_cast<size_t>(ko) * H_loc + h;
                        for (uint32_t n = 0u; n < sl_rows; ++n) {
                            std::memcpy(dl.k_hat.data()  + (lh * sl_rows + n) * D_kda,
                                        k_hat.data()     + (static_cast<size_t>(n) * H_loc + h) * D_kda,
                                        D_kda * sizeof(float));
                            std::memcpy(dl.v_conv.data() + (lh * sl_rows + n) * D_kda,
                                        v_conv.data()    + (static_cast<size_t>(n) * H_loc + h) * D_kda,
                                        D_kda * sizeof(float));
                            std::memcpy(dl.g_log.data()  + (lh * sl_rows + n) * D_kda,
                                        g_log.data()     + (static_cast<size_t>(n) * H_loc + h) * D_kda,
                                        D_kda * sizeof(float));
                            dl.beta[lh * sl_rows + n] = beta[static_cast<size_t>(n) * H_loc + h];

                            bf16_t* rq = dl.raw_qkv.data() + ((lh * sl_rows + n) * 3u) * D_kda;
                            std::memcpy(rq + 0u * D_kda,
                                        q_raw_b.data() + static_cast<size_t>(row_begin + n) * P_loc + h * D_kda,
                                        D_kda * sizeof(bf16_t));
                            std::memcpy(rq + 1u * D_kda,
                                        k_raw_b.data() + static_cast<size_t>(row_begin + n) * P_loc + h * D_kda,
                                        D_kda * sizeof(bf16_t));
                            std::memcpy(rq + 2u * D_kda,
                                        v_raw_b.data() + static_cast<size_t>(row_begin + n) * P_loc + h * D_kda,
                                        D_kda * sizeof(bf16_t));

                            if (record_layer_probes && n < dl.verify_inflight_ssm.size()) {
                                const float* p_ssm =
                                    (local_parents[n] < 0)
                                        ? (ssm_layer + static_cast<size_t>(h) * D_kda * D_kda)
                                        : (dl.verify_inflight_ssm[static_cast<size_t>(local_parents[n])].data() +
                                           lh * D_kda * D_kda);
                                kda_apply_rank1_step_f32(
                                    p_ssm,
                                    dl.verify_inflight_ssm[n].data() + lh * D_kda * D_kda,
                                    dl.k_hat.data()  + (lh * sl_rows + n) * D_kda,
                                    dl.v_conv.data() + (lh * sl_rows + n) * D_kda,
                                    dl.g_log.data()  + (lh * sl_rows + n) * D_kda,
                                    dl.beta[lh * sl_rows + n],
                                    D_kda);
                            }
                        }
                    }
                }
                row_begin = row_end;
            }

            /* Per-Head FusedRMSNormGated (`o_norm * sigmoid(g_proj)`) -> column-sharded `o_proj` + AR16 */
            std::vector<bf16_t> o_gated_bf16(static_cast<size_t>(num_rows) * P_loc);
            const float inv_dkda = 1.0f / static_cast<float>(D_kda);
            for (uint32_t r = 0u; r < num_rows; ++r) {
                for (uint32_t h = 0u; h < H_loc; ++h) {
                    const float* oh = kda_attn_out.data() + (static_cast<size_t>(r) * H_loc + h) * D_kda;
                    const float* gh = g_out_f.data()      + (static_cast<size_t>(r) * H_loc + h) * D_kda;
                    bf16_t* dst     = o_gated_bf16.data() + (static_cast<size_t>(r) * H_loc + h) * D_kda;
                    float ss = 0.0f;
                    for (uint32_t d = 0u; d < D_kda; ++d) {
                        ss += oh[d] * oh[d];
                    }
                    const float inv = 1.0f / std::sqrt(ss * inv_dkda + cfg.rms_norm_eps);
                    for (uint32_t d = 0u; d < D_kda; ++d) {
                        const float nw = (d < ly.kda_o_norm_f32.size())
                                             ? ly.kda_o_norm_f32[d]
                                             : ly.kda_o_norm[d].to_float();
                        const float sig = 1.0f / (1.0f + std::exp(-gh[d]));
                        dst[d] = bf16_t::from_float((oh[d] * inv) * nw * sig);
                    }
                }
            }

            std::vector<float> o_partial(static_cast<size_t>(num_rows) * H, 0.0f);
            cpu_ref::tp_output_projection_f32(o_gated_bf16.data(), ly.attn_o_proj.data(), o_partial.data(),
                                              num_rows, H, P_loc, W > 1u);
            ar_f32(o_partial);
            for (size_t i = 0u; i < o_partial.size(); ++i) {
                sublayer_out[i] = bf16_t::from_float(o_partial[i]);
            }
        } else {
            /* 3C. Sparse-MLA + Strict-NoPE DSA Indexer + 8-Way Intra-Switch OwnerCache */
            const uint32_t mo       = static_cast<uint32_t>(cfg.mla_ordinal(l));
            const uint32_t H_loc    = cfg.mla_num_heads / W;
            const uint32_t D_nope   = cfg.qk_nope_head_dim;
            const uint32_t D_pe     = cfg.qk_rope_head_dim;
            const uint32_t D_qk     = D_nope + D_pe;
            const uint32_t D_v      = cfg.v_head_dim;
            const uint32_t O_loc    = H_loc * D_v;
            const uint32_t Rq       = cfg.q_lora_rank;
            const uint32_t Rq_loc   = Rq / W;
            const uint32_t Rkv      = cfg.kv_lora_rank;
            const uint32_t D_abs    = Rkv + D_pe;
            const uint32_t Hidx_loc = cfg.dsa_index_num_heads / W;
            const uint32_t Didx     = cfg.dsa_index_head_dim;

            /* 1. Sharded q_a_proj [Rq/W, H] -> PAIR_AG16 -> RMSNorm_1536 */
            std::vector<float> cq_loc_f(static_cast<size_t>(num_rows) * Rq_loc);
            cpu_ref::gemm_bf16_f32(h_in.data(), ly.mla_q_a_proj.data(), cq_loc_f.data(), num_rows, Rq_loc, H);
            std::vector<bf16_t> cq_loc_b(cq_loc_f.size());
            for (size_t i = 0u; i < cq_loc_f.size(); ++i) cq_loc_b[i] = bf16_t::from_float(cq_loc_f[i]);

            std::vector<bf16_t> cq_raw_b(static_cast<size_t>(num_rows) * Rq);
            if (W > 1u) {
                std::vector<bf16_t> gathered(static_cast<size_t>(W) * num_rows * Rq_loc);
                ag_bytes(cq_loc_b.data(), cq_loc_b.size() * sizeof(bf16_t), gathered.data());
                for (uint32_t rk = 0u; rk < W; ++rk) {
                    for (uint32_t row = 0u; row < num_rows; ++row) {
                        std::memcpy(
                            cq_raw_b.data() + static_cast<size_t>(row) * Rq + static_cast<size_t>(rk) * Rq_loc,
                            gathered.data() + (static_cast<size_t>(rk) * num_rows + row) * Rq_loc,
                            Rq_loc * sizeof(bf16_t));
                    }
                }
            } else {
                cq_raw_b.swap(cq_loc_b);
            }
            std::vector<bf16_t> cq_norm(static_cast<size_t>(num_rows) * Rq);
            cpu_ref::rmsnorm_bf16(cq_raw_b.data(), ly.mla_q_a_layernorm.data(), cq_norm.data(), num_rows, Rq, cfg.rms_norm_eps);

            /* 2. Write KV entries:
             *    - Replicated DSA `index_k` (132B) written on ALL ranks!
             *    - Sparse-MLA `fp8_ds_mla` (656B) written ONLY on OwnerCache owner rank (pos == mo % 8)! */
            std::vector<float> k_idx_raw(static_cast<size_t>(num_rows) * Didx);
            cpu_ref::gemm_bf16_f32(h_in.data(), ly.dsa_wk.data(), k_idx_raw.data(), num_rows, Didx, H);
            std::vector<float> k_idx_ln(k_idx_raw.size());
            cpu_ref::layernorm_f32(
                k_idx_raw.data(), ly.dsa_k_norm_weight.data(), ly.dsa_k_norm_bias.data(),
                k_idx_ln.data(), num_rows, Didx, cfg.dsa_layernorm_eps);

            for (uint32_t r = 0u; r < num_rows; ++r) {
                const uint32_t sl  = static_cast<uint32_t>(rows[r].slot);
                const uint32_t pos = static_cast<uint32_t>(rows[r].pos);
                const uint32_t pid = state.slot_page_tables[sl][pos / kKvPageTokens];
                const uint32_t off = pos % kKvPageTokens;
                quantize_dsa_index_k(
                    k_idx_ln.data() + static_cast<size_t>(r) * Didx,
                    Didx,
                    state.dsa_pages[(static_cast<size_t>(pid) * cfg.num_mla_layers + mo) * kKvPageTokens + off]);
            }

            const int32_t owned_slot = state.mla_ord_to_owned_slot[mo];
            if (owned_slot >= 0) {
                std::vector<float> kva_f(static_cast<size_t>(num_rows) * (Rkv + D_pe));
                cpu_ref::gemm_bf16_f32(h_in.data(), ly.mla_kv_a_proj.data(), kva_f.data(), num_rows, Rkv + D_pe, H);
                for (uint32_t r = 0u; r < num_rows; ++r) {
                    const float* raw_row = kva_f.data() + static_cast<size_t>(r) * (Rkv + D_pe);
                    std::vector<float> ckv_nf(Rkv);
                    cpu_ref::rmsnorm_f32(
                        raw_row, ly.mla_kv_a_layernorm.data(), ckv_nf.data(), 1u, Rkv, cfg.rms_norm_eps);

                    const uint32_t sl  = static_cast<uint32_t>(rows[r].slot);
                    const uint32_t pos = static_cast<uint32_t>(rows[r].pos);
                    const uint32_t pid = state.slot_page_tables[sl][pos / kKvPageTokens];
                    const uint32_t off = pos % kKvPageTokens;
                    quantize_mla_token(
                        ckv_nf.data(), raw_row + Rkv, Rkv, D_pe,
                        state.mla_pages[(static_cast<size_t>(pid) * state.owned_mla_count +
                                         static_cast<size_t>(owned_slot)) * kKvPageTokens + off]);
                }
            }

            /* 3. Build causal / tree-ancestral visible KV position list per query row & run NoPE DSA TopK */
            std::vector<std::vector<uint32_t>> selected_positions(num_rows);
            std::vector<float> q_idx_f(static_cast<size_t>(num_rows) * Hidx_loc * Didx);
            std::vector<float> w_idx_f(static_cast<size_t>(num_rows) * Hidx_loc);
            cpu_ref::gemm_bf16_f32(cq_norm.data(), ly.dsa_wq_b.data(), q_idx_f.data(), num_rows, Hidx_loc * Didx, Rq);
            cpu_ref::gemm_bf16_f32(h_in.data(), ly.dsa_weights_proj.data(), w_idx_f.data(), num_rows, Hidx_loc, H);
            const float idx_gate_scale = 1.0f / std::sqrt(static_cast<float>(Didx * cfg.dsa_index_num_heads));

            for (uint32_t r = 0u; r < num_rows; ++r) {
                const uint32_t sl = static_cast<uint32_t>(rows[r].slot);
                std::vector<uint32_t> vis_pos;
                if (is_contiguous_prefill || rows[r].parent_row < 0) {
                    const uint32_t lim =
                        is_contiguous_prefill ? static_cast<uint32_t>(rows[r].pos)
                                              : state.slot_seq_lens[sl];
                    vis_pos.reserve(lim + 1u);
                    for (uint32_t p = 0u; p < lim; ++p) vis_pos.push_back(p);
                    if (is_contiguous_prefill || static_cast<uint32_t>(rows[r].pos) >= lim) {
                        vis_pos.push_back(static_cast<uint32_t>(rows[r].pos));
                    }
                } else {
                    const uint32_t base_len = state.slot_seq_lens[sl];
                    std::vector<uint32_t> anc;
                    int32_t cur = static_cast<int32_t>(r);
                    while (cur >= 0) {
                        anc.push_back(static_cast<uint32_t>(rows[cur].pos));
                        cur = rows[cur].parent_row;
                    }
                    std::reverse(anc.begin(), anc.end());
                    vis_pos.reserve(base_len + anc.size());
                    for (uint32_t p = 0u; p < base_len; ++p) vis_pos.push_back(p);
                    for (uint32_t p : anc) vis_pos.push_back(p);
                }

                if (vis_pos.size() <= cfg.dsa_index_topk) {
                    selected_positions[r] = std::move(vis_pos);
                } else {
                    /* Strict-NoPE ReLU FP8 MQA Indexer scan + AR16 over scores -> TopK */
                    std::vector<float> scores(vis_pos.size(), 0.0f);
                    std::vector<float> q_quant(Hidx_loc * Didx);
                    for (uint32_t m = 0u; m < Hidx_loc; ++m) {
                        const float* qm = q_idx_f.data() + (static_cast<size_t>(r) * Hidx_loc + m) * Didx;
                        float amax = 0.0f;
                        for (uint32_t d = 0u; d < Didx; ++d) amax = std::max(amax, std::fabs(qm[d]));
                        const float sc = (amax > 0.0f) ? (amax / fp8_e4m3_t::kMaxFinite) : 1.0f;
                        const float inv = 1.0f / sc;
                        for (uint32_t d = 0u; d < Didx; ++d) {
                            q_quant[m * Didx + d] = fp8_e4m3_t::from_float_sat(qm[d] * inv).to_float() * sc;
                        }
                    }

                    for (size_t si = 0u; si < vis_pos.size(); ++si) {
                        const uint32_t p   = vis_pos[si];
                        const uint32_t pid = state.slot_page_tables[sl][p / kKvPageTokens];
                        const uint32_t off = p % kKvPageTokens;
                        const auto& ke =
                            state.dsa_pages[(static_cast<size_t>(pid) * cfg.num_mla_layers + mo) * kKvPageTokens + off];
                        float k_deq[256]{};
                        for (uint32_t d = 0u; d < Didx; ++d) {
                            k_deq[d] = ke.k_idx[d].to_float() * ke.k_idx_scale;
                        }
                        float sc_sum = 0.0f;
                        for (uint32_t m = 0u; m < Hidx_loc; ++m) {
                            const float wm = w_idx_f[r * Hidx_loc + m] * idx_gate_scale;
                            float dot = 0.0f;
                            for (uint32_t d = 0u; d < Didx; ++d) dot += q_quant[m * Didx + d] * k_deq[d];
                            if (dot > 0.0f) sc_sum += wm * dot;
                        }
                        scores[si] = sc_sum;
                    }
                    ar_f32(scores);

                    std::vector<size_t> order(vis_pos.size());
                    std::iota(order.begin(), order.end(), 0u);
                    std::partial_sort(
                        order.begin(), order.begin() + cfg.dsa_index_topk, order.end(),
                        [&](size_t a, size_t b) {
                            if (scores[a] != scores[b]) return scores[a] > scores[b];
                            return vis_pos[a] < vis_pos[b];
                        });
                    selected_positions[r].resize(cfg.dsa_index_topk);
                    for (uint32_t k = 0u; k < cfg.dsa_index_topk; ++k) {
                        selected_positions[r][k] = vis_pos[order[k]];
                    }
                    std::sort(selected_positions[r].begin(), selected_positions[r].end());
                }
            }

            /* 4. Matrix-Absorbed Query `q_abs = [q_nope * W_kc | q_pe]` [num_rows, H_loc, Rkv + D_pe] */
            std::vector<float> qb_f(static_cast<size_t>(num_rows) * H_loc * D_qk);
            cpu_ref::gemm_bf16_f32(cq_norm.data(), ly.mla_q_b_proj.data(), qb_f.data(), num_rows, H_loc * D_qk, Rq);

            std::vector<float> q_abs_local(static_cast<size_t>(num_rows) * H_loc * D_abs, 0.0f);
            const uint32_t kvb_head_rows = D_nope + D_v;
            for (uint32_t r = 0u; r < num_rows; ++r) {
                for (uint32_t h = 0u; h < H_loc; ++h) {
                    const float* qh = qb_f.data() + (static_cast<size_t>(r) * H_loc + h) * D_qk;
                    const bf16_t* wkc =
                        ly.mla_kv_b_proj.data() + static_cast<size_t>(h) * kvb_head_rows * Rkv;
                    float* qa = q_abs_local.data() + (static_cast<size_t>(r) * H_loc + h) * D_abs;
                    for (uint32_t c = 0u; c < Rkv; ++c) {
                        float acc = 0.0f;
                        for (uint32_t d = 0u; d < D_nope; ++d) {
                            acc += qh[d] * wkc[static_cast<size_t>(d) * Rkv + c].to_float();
                        }
                        qa[c] = acc;
                    }
                    for (uint32_t d = 0u; d < D_pe; ++d) {
                        qa[Rkv + d] = qh[D_nope + d];
                    }
                }
            }

            /* 5. Intra-Switch 1-Hop OwnerCache Gather -> Sparse-MLA Softmax -> Scatter (Zero Cross-Island Traffic!) */
            const float s_mla = 1.0f / std::sqrt(static_cast<float>(D_qk));
            std::vector<float> latent_ctx_local(static_cast<size_t>(num_rows) * H_loc * Rkv, 0.0f);

            auto run_owner_attention = [&](const float* q_joined, uint32_t joined_ways, float* ctx_joined_out) {
                std::vector<float> c_kv_s(Rkv), k_pe_s(D_pe);
                for (uint32_t r = 0u; r < num_rows; ++r) {
                    const uint32_t sl = static_cast<uint32_t>(rows[r].slot);
                    const auto& sel = selected_positions[r];
                    /* Pre-dequantize selected <=2048 latent KV rows once and reuse across all 48 joined heads! */
                    std::vector<float> sel_ckv(sel.size() * Rkv);
                    std::vector<float> sel_klat(sel.size() * D_abs);
                    for (size_t si = 0u; si < sel.size(); ++si) {
                        const uint32_t p   = sel[si];
                        const uint32_t pid = state.slot_page_tables[sl][p / kKvPageTokens];
                        const uint32_t off = p % kKvPageTokens;
                        const auto& me =
                            state.mla_pages[(static_cast<size_t>(pid) * state.owned_mla_count +
                                             static_cast<size_t>(owned_slot)) * kKvPageTokens + off];
                        dequantize_mla_token(me, Rkv, D_pe, c_kv_s.data(), k_pe_s.data());
                        std::memcpy(sel_ckv.data() + si * Rkv, c_kv_s.data(), Rkv * sizeof(float));
                        std::memcpy(sel_klat.data() + si * D_abs, c_kv_s.data(), Rkv * sizeof(float));
                        std::memcpy(sel_klat.data() + si * D_abs + Rkv, k_pe_s.data(), D_pe * sizeof(float));
                    }

                    for (uint32_t way = 0u; way < joined_ways; ++way) {
                        for (uint32_t h = 0u; h < H_loc; ++h) {
                            const float* qa =
                                q_joined + ((static_cast<size_t>(way) * num_rows + r) * H_loc + h) * D_abs;
                            float* ctx_dst =
                                ctx_joined_out + ((static_cast<size_t>(way) * num_rows + r) * H_loc + h) * Rkv;

                            std::vector<float> logits(sel.size());
                            float max_l = -std::numeric_limits<float>::infinity();
                            for (size_t si = 0u; si < sel.size(); ++si) {
                                const float* kl = sel_klat.data() + si * D_abs;
                                float dot = 0.0f;
                                for (uint32_t d = 0u; d < D_abs; ++d) dot += qa[d] * kl[d];
                                logits[si] = dot * s_mla;
                                if (logits[si] > max_l) max_l = logits[si];
                            }
                            float denom = 0.0f;
                            for (size_t si = 0u; si < sel.size(); ++si) {
                                logits[si] = std::exp(logits[si] - max_l);
                                denom += logits[si];
                            }
                            const float inv_denom = 1.0f / denom;
                            std::fill(ctx_dst, ctx_dst + Rkv, 0.0f);
                            for (size_t si = 0u; si < sel.size(); ++si) {
                                const float alpha = logits[si] * inv_denom;
                                const float* ck = sel_ckv.data() + si * Rkv;
                                for (uint32_t c = 0u; c < Rkv; ++c) ctx_dst[c] += alpha * ck[c];
                            }
                        }
                    }
                }
            };

            if (fabric && W == 16u) {
                std::vector<float> q_owner_8x(8u * q_abs_local.size(), 0.0f);
                std::vector<float> ctx_owner_8x(8u * latent_ctx_local.size(), 0.0f);
                fabric->owner_cache_gather_queries(
                    inout_rdma_seq++, mo,
                    q_abs_local.data(), q_abs_local.size() * sizeof(float),
                    q_owner_8x.data());
                if (owned_slot >= 0) {
                    run_owner_attention(q_owner_8x.data(), 8u, ctx_owner_8x.data());
                }
                fabric->owner_cache_scatter_outputs(
                    inout_rdma_seq++, mo,
                    ctx_owner_8x.data(), latent_ctx_local.size() * sizeof(float),
                    latent_ctx_local.data());
            } else {
                run_owner_attention(q_abs_local.data(), 1u, latent_ctx_local.data());
            }

            /* 6. Local V Up-Projection `W_vc` + Sigmoid Output Gate `g_proj` -> `o_proj` + AR16 */
            std::vector<float> g_mla_f(static_cast<size_t>(num_rows) * O_loc);
            cpu_ref::gemm_bf16_f32(h_in.data(), ly.attn_g_proj.data(), g_mla_f.data(), num_rows, O_loc, H);

            std::vector<bf16_t> u_gated_b(static_cast<size_t>(num_rows) * O_loc);
            for (uint32_t r = 0u; r < num_rows; ++r) {
                for (uint32_t h = 0u; h < H_loc; ++h) {
                    const float* ctx = latent_ctx_local.data() + (static_cast<size_t>(r) * H_loc + h) * Rkv;
                    const bf16_t* wvc =
                        ly.mla_kv_b_proj.data() + (static_cast<size_t>(h) * kvb_head_rows + D_nope) * Rkv;
                    const float* gh = g_mla_f.data() + (static_cast<size_t>(r) * H_loc + h) * D_v;
                    bf16_t* dst     = u_gated_b.data() + (static_cast<size_t>(r) * H_loc + h) * D_v;
                    for (uint32_t v = 0u; v < D_v; ++v) {
                        float acc = 0.0f;
                        for (uint32_t c = 0u; c < Rkv; ++c) {
                            acc += ctx[c] * wvc[static_cast<size_t>(v) * Rkv + c].to_float();
                        }
                        const float sig = 1.0f / (1.0f + std::exp(-gh[v]));
                        dst[v] = bf16_t::from_float(acc * sig);
                    }
                }
            }

            std::vector<float> o_partial(static_cast<size_t>(num_rows) * H, 0.0f);
            cpu_ref::tp_output_projection_f32(u_gated_b.data(), ly.attn_o_proj.data(), o_partial.data(),
                                              num_rows, H, O_loc, W > 1u);
            ar_f32(o_partial);
            for (size_t i = 0u; i < o_partial.size(); ++i) {
                sublayer_out[i] = bf16_t::from_float(o_partial[i]);
            }
        }

        if (record_layer_probes) {
            out_result.probe_attn_out[l].resize(sublayer_out.size());
            for (size_t i = 0u; i < sublayer_out.size(); ++i) {
                out_result.probe_attn_out[l][i] = sublayer_out[i].to_float();
            }
        }

        /* 3D. Pre-FFN AttnResidual Aggregation */
        cpu_ref::attn_residual_aggregate_bf16(
            sublayer_out.data(), running_p.data(), res_bank.data(), nvb,
            false,
            ly.mlp_res_norm.data(), ly.mlp_res_proj.data(),
            ly.post_attention_layernorm.data(),
            nullptr, h_in.data(),
            num_rows, H, NB, cfg.rms_norm_eps);

        /* 3E. FFN Sublayer: L0 Dense SiTU MLP vs L1..92 Latent MXFP4 MoE */
        if (cfg.is_dense_mlp_layer(l)) {
            const uint32_t I_loc = cfg.intermediate_size / W;
            std::vector<float> gate_f(static_cast<size_t>(num_rows) * I_loc);
            std::vector<float> up_f(static_cast<size_t>(num_rows) * I_loc);
            cpu_ref::gemm_bf16_f32(h_in.data(), ly.dense_gate_proj.data(), gate_f.data(), num_rows, I_loc, H);
            cpu_ref::gemm_bf16_f32(h_in.data(), ly.dense_up_proj.data(),   up_f.data(),   num_rows, I_loc, H);

            std::vector<bf16_t> gate_b(gate_f.size()), up_b(up_f.size()), act_b(gate_f.size());
            for (size_t i = 0u; i < gate_f.size(); ++i) {
                gate_b[i] = bf16_t::from_float(gate_f[i]);
                up_b[i]   = bf16_t::from_float(up_f[i]);
            }
            cpu_ref::situ_and_mul_bf16(gate_b.data(), up_b.data(), act_b.data(), act_b.size(),
                                       cfg.situ_beta, cfg.situ_linear_beta);

            std::vector<float> down_partial(static_cast<size_t>(num_rows) * H, 0.0f);
            cpu_ref::tp_output_projection_f32(act_b.data(), ly.dense_down_proj.data(), down_partial.data(),
                                              num_rows, H, I_loc, W > 1u);
            ar_f32(down_partial);
            for (size_t i = 0u; i < down_partial.size(); ++i) {
                sublayer_out[i] = bf16_t::from_float(down_partial[i]);
            }
        } else {
            /* Latent MoE: 7168 -> 3584 -> Top-16 MXFP4 Experts -> REDUCE IN 3584-D -> RMSNorm(3584) -> 7168 + 2 Shared */
            const uint32_t H_lat    = cfg.routed_expert_hidden_size;
            const uint32_t Hlat_loc = H_lat / W;
            const uint32_t Hlat_off = R * Hlat_loc;
            const uint32_t I_moe    = cfg.moe_intermediate_size;
            const uint32_t Ish_loc  = cfg.shared_intermediate_size / W;
            const uint32_t topk     = cfg.num_experts_per_token;
            const uint32_t I_exp_loc= I_moe / weights.moe_tp_size;

            /* TP_ROW routed_expert_down_proj [H_lat / W, H] + PAIR_AG16 -> [num_rows, H_lat] */
            std::vector<float> zin_loc_f(static_cast<size_t>(num_rows) * Hlat_loc);
            cpu_ref::gemm_bf16_f32(
                h_in.data(), ly.moe_routed_down_proj.data(), zin_loc_f.data(), num_rows, Hlat_loc, H);
            std::vector<bf16_t> zin_loc_b(zin_loc_f.size());
            for (size_t i = 0u; i < zin_loc_f.size(); ++i) {
                zin_loc_b[i] = bf16_t::from_float(zin_loc_f[i]);
            }
            std::vector<bf16_t> zin_all_b(static_cast<size_t>(num_rows) * H_lat);
            if (W > 1u) {
                std::vector<bf16_t> gathered(static_cast<size_t>(W) * num_rows * Hlat_loc);
                ag_bytes(zin_loc_b.data(), zin_loc_b.size() * sizeof(bf16_t), gathered.data());
                for (uint32_t rk = 0u; rk < W; ++rk) {
                    for (uint32_t row = 0u; row < num_rows; ++row) {
                        std::memcpy(
                            zin_all_b.data() + static_cast<size_t>(row) * H_lat + static_cast<size_t>(rk) * Hlat_loc,
                            gathered.data() + (static_cast<size_t>(rk) * num_rows + row) * Hlat_loc,
                            Hlat_loc * sizeof(bf16_t));
                    }
                }
            } else {
                zin_all_b.swap(zin_loc_b);
            }

            const bool use_sp16_ep16 =
                sp16_ep16_prefill_mode && fabric && (W > 1u) &&
                (weights.ep_size == W) && (weights.moe_tp_size == 1u) &&
                ((num_rows % W) == 0u);

            std::vector<bf16_t> z_norm_all_b(static_cast<size_t>(num_rows) * H_lat);

            if (use_sp16_ep16) {
                /* Sequence-Parallel SP=W + EP=W AllToAll Prefill Path (268x less switch RDMA!) */
                const uint32_t M_loc  = num_rows / W;
                const bf16_t* h_loc   = h_in.data() + static_cast<size_t>(R) * M_loc * H;
                const bf16_t* zin_loc = zin_all_b.data() + static_cast<size_t>(R) * M_loc * H_lat;

                std::vector<cpu_ref::RouterTopKSelection> sel(M_loc);
                cpu_ref::moe_router_noaux_tc_ref(
                    h_loc, ly.moe_gate_weight.data(), ly.moe_e_score_corr_bias.data(),
                    sel.data(), M_loc, cfg);

                /* Quantize z_in per-32 to MXFP8 (H_lat E4M3 + H_lat/32 UE8M0) and build dispatch packets */
                const size_t k_blocks   = H_lat / 32u;
                const size_t route_bytes= H_lat + k_blocks;
                const size_t num_send   = static_cast<size_t>(M_loc) * topk;

                std::vector<Ep16DispatchTokenHeader> send_hdrs(num_send);
                std::vector<uint8_t> send_payloads(num_send * route_bytes);

                for (uint32_t t = 0u; t < M_loc; ++t) {
                    std::vector<uint8_t> row_mxfp8(route_bytes);
                    for (size_t b = 0u; b < k_blocks; ++b) {
                        fp8_e4m3_t qv[32]{};
                        ue8m0_t qs{};
                        float tmp32[32];
                        for (uint32_t i = 0u; i < 32u; ++i) {
                            tmp32[i] = zin_loc[t * H_lat + b * 32u + i].to_float();
                        }
                        quantize_mxfp8_block32(tmp32, qv, qs);
                        std::memcpy(row_mxfp8.data() + b * 32u, qv, 32u);
                        row_mxfp8[H_lat + b] = qs.bits;
                    }
                    for (uint32_t k = 0u; k < topk; ++k) {
                        const size_t idx = static_cast<size_t>(t) * topk + k;
                        send_hdrs[idx].src_rank      = R;
                        send_hdrs[idx].src_token_idx = t;
                        send_hdrs[idx].dst_expert_id = sel[t].expert_ids[k];
                        send_hdrs[idx].topk_slot     = static_cast<uint16_t>(k);
                        send_hdrs[idx].router_weight = sel[t].weights[k];
                        std::memcpy(send_payloads.data() + idx * route_bytes, row_mxfp8.data(), route_bytes);
                    }
                }

                const size_t max_recv = static_cast<size_t>(num_rows) * topk;
                std::vector<Ep16DispatchTokenHeader> recv_hdrs(max_recv);
                std::vector<uint8_t> recv_payloads(max_recv * route_bytes);
                size_t num_recv = 0u;
                fabric->ep16_dispatch_mxfp8(
                    inout_rdma_seq++,
                    send_hdrs.data(), send_payloads.data(), num_send, route_bytes,
                    recv_hdrs.data(), recv_payloads.data(), max_recv, num_recv);

                std::vector<Ep16CombineTokenHeader> comb_hdrs(num_recv);
                std::vector<bf16_t> comb_outs(num_recv * H_lat);
                std::vector<float> g1_f(I_exp_loc), u3_f(I_exp_loc), w2_f(H_lat);
                std::vector<bf16_t> g1_b(I_exp_loc), u3_b(I_exp_loc), act_b(I_exp_loc);

                for (size_t ri = 0u; ri < num_recv; ++ri) {
                    const auto& dh = recv_hdrs[ri];
                    const uint32_t le = dh.dst_expert_id - ly.local_expert_begin;
                    const auto& ex = ly.local_experts[le];
                    const uint8_t* pay = recv_payloads.data() + ri * route_bytes;
                    const auto* act_q  = reinterpret_cast<const fp8_e4m3_t*>(pay);
                    const auto* act_sc = reinterpret_cast<const ue8m0_t*>(pay + H_lat);

                    /* w1 & w3 MXFP8 x MXFP4 directly from received MXFP8 payload! */
                    for (uint32_t n = 0u; n < I_exp_loc; ++n) {
                        float acc1 = 0.0f, acc3 = 0.0f;
                        for (size_t b = 0u; b < k_blocks; ++b) {
                            acc1 += dot_mxfp8_mxfp4_block32(
                                act_q + b * 32u, act_sc[b],
                                ex.w1_packed.data() + static_cast<size_t>(n) * (H_lat / 2u) + b * 16u,
                                ex.w1_scale[static_cast<size_t>(n) * k_blocks + b]);
                            acc3 += dot_mxfp8_mxfp4_block32(
                                act_q + b * 32u, act_sc[b],
                                ex.w3_packed.data() + static_cast<size_t>(n) * (H_lat / 2u) + b * 16u,
                                ex.w3_scale[static_cast<size_t>(n) * k_blocks + b]);
                        }
                        g1_b[n] = bf16_t::from_float(acc1);
                        u3_b[n] = bf16_t::from_float(acc3);
                    }
                    cpu_ref::situ_and_mul_bf16(g1_b.data(), u3_b.data(), act_b.data(), I_exp_loc,
                                               cfg.situ_beta, cfg.situ_linear_beta);
                    cpu_ref::gemm_mxfp8_mxfp4_f32(
                        act_b.data(), ex.w2_packed.data(), ex.w2_scale.data(),
                        w2_f.data(), 1u, H_lat, I_exp_loc);

                    bf16_t* out_row = comb_outs.data() + ri * H_lat;
                    for (uint32_t d = 0u; d < H_lat; ++d) out_row[d] = bf16_t::from_float(w2_f[d]);

                    comb_hdrs[ri].dst_rank      = dh.src_rank;
                    comb_hdrs[ri].dst_token_idx = dh.src_token_idx;
                    comb_hdrs[ri].src_expert_id = dh.dst_expert_id;
                    comb_hdrs[ri].topk_slot     = dh.topk_slot;
                    comb_hdrs[ri].router_weight = dh.router_weight;
                }

                std::vector<float> z_routed_f32(static_cast<size_t>(M_loc) * H_lat, 0.0f);
                fabric->ep16_combine_latent_f32(
                    inout_rdma_seq++, comb_hdrs.data(), comb_outs.data(), num_recv,
                    H_lat, z_routed_f32.data(), M_loc);

                /* Strictly reduce 3584-D BEFORE routed_expert_norm! */
                std::vector<bf16_t> z_routed_b(z_routed_f32.size()), z_norm_loc_b(z_routed_f32.size());
                for (size_t i = 0u; i < z_routed_f32.size(); ++i) {
                    z_routed_b[i] = bf16_t::from_float(z_routed_f32[i]);
                }
                cpu_ref::rmsnorm_bf16(
                    z_routed_b.data(), ly.moe_routed_norm.data(),
                    z_norm_loc_b.data(), M_loc, H_lat, cfg.rms_norm_eps);

                /* Gather z_norm [W, M_loc, H_lat] -> [num_rows, H_lat] (7 KiB/tok instead of 14 KiB/tok!) */
                ag_bytes(z_norm_loc_b.data(), z_norm_loc_b.size() * sizeof(bf16_t), z_norm_all_b.data());
            } else {
                /* Replicated-Token Decode / Tree-Verify Path:
                 * Supports BOTH EP=W (moe_tp_size=1) AND EP=8 x MoE-TP=2 (moe_tp_size=2 via PAIR_LOCAL!) */
                std::vector<cpu_ref::RouterTopKSelection> sel(num_rows);
                cpu_ref::moe_router_noaux_tc_ref(
                    h_in.data(), ly.moe_gate_weight.data(), ly.moe_e_score_corr_bias.data(),
                    sel.data(), num_rows, cfg);

                std::vector<float> z_routed_ep(static_cast<size_t>(num_rows) * H_lat, 0.0f);
                std::vector<float> g1_f(I_exp_loc), u3_f(I_exp_loc), w2_partial_f(H_lat);
                std::vector<bf16_t> g1_b(I_exp_loc), u3_b(I_exp_loc), act_b(I_exp_loc);

                const bool use_pair_local_tp2 = (weights.moe_tp_size == 2u && fabric != nullptr);
                std::vector<float> pair_partial_batch;
                if (use_pair_local_tp2) {
                    pair_partial_batch.assign(static_cast<size_t>(num_rows) * topk * H_lat, 0.0f);
                }

                // Replicated decode reduces rank-local expert sums before BF16
                // rounding. A single left fold can cross a BF16 midpoint, so
                // the unsharded CPU oracle mirrors those 16 logical ranks.
                const bool emulate_ep16 = W == 1u && !sp16_ep16_prefill_mode &&
                                          cfg.num_experts >= 16u && cfg.num_experts % 16u == 0u;
                std::vector<std::array<float, 16>> partials(emulate_ep16 ? H_lat : 0u);
                for (uint32_t t = 0u; t < num_rows; ++t) {
                    const bf16_t* z_t = zin_all_b.data() + static_cast<size_t>(t) * H_lat;
                    if (emulate_ep16) std::fill(partials.begin(), partials.end(), std::array<float, 16>{});
                    /* Iterate top-k in ascending expert_id order (moe_router_noaux_tc_ref sorts ascending) */
                    for (uint32_t k = 0u; k < topk; ++k) {
                        const uint32_t eid = sel[t].expert_ids[k];
                        if (eid < ly.local_expert_begin ||
                            eid >= ly.local_expert_begin + ly.local_expert_count) {
                            continue;
                        }
                        const auto& ex = ly.local_experts[eid - ly.local_expert_begin];
                        cpu_ref::gemm_mxfp8_mxfp4_f32(z_t, ex.w1_packed.data(), ex.w1_scale.data(),
                                                      g1_f.data(), 1u, I_exp_loc, H_lat);
                        cpu_ref::gemm_mxfp8_mxfp4_f32(z_t, ex.w3_packed.data(), ex.w3_scale.data(),
                                                      u3_f.data(), 1u, I_exp_loc, H_lat);
                        for (uint32_t n = 0u; n < I_exp_loc; ++n) {
                            g1_b[n] = bf16_t::from_float(g1_f[n]);
                            u3_b[n] = bf16_t::from_float(u3_f[n]);
                        }
                        cpu_ref::situ_and_mul_bf16(g1_b.data(), u3_b.data(), act_b.data(), I_exp_loc,
                                                   cfg.situ_beta, cfg.situ_linear_beta);
                        cpu_ref::gemm_mxfp8_mxfp4_f32(act_b.data(), ex.w2_packed.data(), ex.w2_scale.data(),
                                                      w2_partial_f.data(), 1u, H_lat, I_exp_loc);

                        if (use_pair_local_tp2) {
                            std::memcpy(
                                pair_partial_batch.data() + (static_cast<size_t>(t) * topk + k) * H_lat,
                                w2_partial_f.data(),
                                H_lat * sizeof(float));
                        } else {
                            const float rw = sel[t].weights[k];
                            float* dst = z_routed_ep.data() + static_cast<size_t>(t) * H_lat;
                            const uint32_t owner = emulate_ep16 ? eid / (cfg.num_experts / 16u) : 0u;
                            for (uint32_t d = 0u; d < H_lat; ++d) {
                                float& sum = emulate_ep16 ? partials[d][owner] : dst[d];
                                sum += rw * bf16_t::from_float(w2_partial_f[d]).to_float();
                            }
                        }
                    }
                    if (emulate_ep16) {
                        float* dst = z_routed_ep.data() + static_cast<size_t>(t) * H_lat;
                        for (uint32_t d = 0u; d < H_lat; ++d)
                            dst[d] = canonical_tree_sum_f32_16(partials[d].data(), topo);
                    }
                }

                if (use_pair_local_tp2) {
                    /* Single lockstep 1-Hop Intra-Switch Sibling PAIR_LOCAL reduce across {2g, 2g+1} == pos^1 pair! */
                    std::vector<bf16_t> pair_reduced_batch(pair_partial_batch.size());
                    fabric->pair_local_ar2_f32_to_bf16(
                        inout_rdma_seq++,
                        pair_partial_batch.data(),
                        pair_reduced_batch.data(),
                        pair_partial_batch.size());

                    /* Canonical rank 2g < 2g+1 is lane 0 of every {2g, 2g+1} intra-switch sibling pair */
                    if ((R & 1u) == 0u) {
                        for (uint32_t t = 0u; t < num_rows; ++t) {
                            float* dst = z_routed_ep.data() + static_cast<size_t>(t) * H_lat;
                            for (uint32_t k = 0u; k < topk; ++k) {
                                const uint32_t eid = sel[t].expert_ids[k];
                                if (eid < ly.local_expert_begin ||
                                    eid >= ly.local_expert_begin + ly.local_expert_count) {
                                    continue;
                                }
                                const float rw = sel[t].weights[k];
                                const bf16_t* red =
                                    pair_reduced_batch.data() + (static_cast<size_t>(t) * topk + k) * H_lat;
                                for (uint32_t d = 0u; d < H_lat; ++d) {
                                    dst[d] += rw * red[d].to_float();
                                }
                            }
                        }
                    }
                }

                /* CRITICAL INVARIANT: Reduce 3584-D latent partial sums across EP ranks BEFORE routed_expert_norm! */
                ar_f32(z_routed_ep);

                std::vector<bf16_t> z_routed_b(z_routed_ep.size());
                for (size_t i = 0u; i < z_routed_ep.size(); ++i) {
                    z_routed_b[i] = bf16_t::from_float(z_routed_ep[i]);
                }
                cpu_ref::rmsnorm_bf16(
                    z_routed_b.data(), ly.moe_routed_norm.data(),
                    z_norm_all_b.data(), num_rows, H_lat, cfg.rms_norm_eps);
            }

            /* TP_COL routed_expert_up_proj [H, H_lat / W] + AR16 -> [num_rows, H] */
            std::vector<bf16_t> z_norm_slice(static_cast<size_t>(num_rows) * Hlat_loc);
            for (uint32_t r = 0u; r < num_rows; ++r) {
                std::memcpy(
                    z_norm_slice.data() + static_cast<size_t>(r) * Hlat_loc,
                    z_norm_all_b.data() + static_cast<size_t>(r) * H_lat + Hlat_off,
                    Hlat_loc * sizeof(bf16_t));
            }
            /* TP-sharded 2 Shared BF16 Experts */
            std::vector<float> sh_g_f(static_cast<size_t>(num_rows) * Ish_loc);
            std::vector<float> sh_u_f(static_cast<size_t>(num_rows) * Ish_loc);
            cpu_ref::gemm_bf16_f32(h_in.data(), ly.moe_shared_gate_proj.data(), sh_g_f.data(), num_rows, Ish_loc, H);
            cpu_ref::gemm_bf16_f32(h_in.data(), ly.moe_shared_up_proj.data(),   sh_u_f.data(), num_rows, Ish_loc, H);
            std::vector<bf16_t> sh_g_b(sh_g_f.size()), sh_u_b(sh_u_f.size()), sh_act_b(sh_g_f.size());
            for (size_t i = 0u; i < sh_g_f.size(); ++i) {
                sh_g_b[i] = bf16_t::from_float(sh_g_f[i]);
                sh_u_b[i] = bf16_t::from_float(sh_u_f[i]);
            }
            cpu_ref::situ_and_mul_bf16(sh_g_b.data(), sh_u_b.data(), sh_act_b.data(), sh_act_b.size(),
                                       cfg.situ_beta, cfg.situ_linear_beta);
            std::vector<float> y_partial(static_cast<size_t>(num_rows) * H);
            cpu_ref::tp_output_projection_f32(
                z_norm_slice.data(), ly.moe_routed_up_proj.data(), y_partial.data(),
                num_rows, H, Hlat_loc, W > 1u, sh_act_b.data(), ly.moe_shared_down_proj.data(), Ish_loc);
            ar_f32(y_partial);
            for (size_t i = 0; i < sublayer_out.size(); ++i) {
                sublayer_out[i] = bf16_t::from_float(y_partial[i]);
            }
        }

        if (record_layer_probes) {
            out_result.probe_ffn_out[l].resize(sublayer_out.size());
            for (size_t i = 0u; i < sublayer_out.size(); ++i) {
                out_result.probe_ffn_out[l][i] = sublayer_out[i].to_float();
            }
        }
    }

    /* 4. Final Output AttnResidual (`output_attn_res_{norm,proj}` + `model.norm`) + Final DSpark Tap */
    std::vector<bf16_t> h_final(static_cast<size_t>(num_rows) * H);
    cpu_ref::attn_residual_aggregate_bf16(
        sublayer_out.data(), running_p.data(), res_bank.data(), nvb,
        false,
        weights.output_attn_res_norm.data(), weights.output_attn_res_proj.data(),
        weights.final_norm.data(),
        mix_scratch.data(), h_final.data(),
        num_rows, H, NB, cfg.rms_norm_eps);

    const int32_t final_tap = cfg.dspark_tap_index(cfg.num_hidden_layers - 1u);
    if (final_tap >= 0 && static_cast<uint32_t>(final_tap) < cfg.dspark_num_taps) {
        for (uint32_t r = 0u; r < num_rows; ++r) {
            std::memcpy(
                out_result.dspark_row_taps.data() +
                    static_cast<size_t>(r) * tap_dim + static_cast<size_t>(final_tap) * H,
                running_p.data() + static_cast<size_t>(r) * H,
                H * sizeof(bf16_t));
        }
        std::memcpy(
            out_result.dspark_last_row_taps.data() + static_cast<size_t>(final_tap) * H,
            running_p.data() + static_cast<size_t>(num_rows - 1u) * H,
            H * sizeof(bf16_t));
    }

    /* 5. 16-Way Vocab-Sharded 2-Stage 4-Bit Cauchy-Schwarz Certified LM Head + PAIR_AG16 */
    out_result.certified_argmax_ids.assign(num_rows, 0);
    out_result.certified_pruned_rows = 0ULL;
    out_result.certified_total_rows  = static_cast<uint64_t>(num_rows) * V_loc;

    const auto& cert = weights.certified_lm_head;
    const uint32_t KB = cert.k_blocks;

    struct LocalArgmaxPacket {
        int32_t best_id;
        float   best_logit;
    };
    static_assert(sizeof(LocalArgmaxPacket) == 8);

    for (uint32_t r = 0u; r < num_rows; ++r) {
        const bf16_t* hr = h_final.data() + static_cast<size_t>(r) * H;
        std::vector<float> hr_f(H);
        double h_sq = 0.0;
        for (uint32_t d = 0u; d < H; ++d) {
            hr_f[d] = hr[d].to_float();
            h_sq += static_cast<double>(hr_f[d]) * static_cast<double>(hr_f[d]);
        }
        const float h_norm = static_cast<float>(std::sqrt(h_sq));

        /* Stage 1: Fast 4-bit dot + Cauchy-Schwarz upper bound UB(v) = dot_q4 + ||h||_2 * ||r_w(v)||_2 */
        std::vector<float> ub(V_loc);
        uint32_t top_ub_idx = 0u;
        float top_ub_val    = -std::numeric_limits<float>::infinity();
        for (uint32_t v = 0u; v < V_loc; ++v) {
            const mxfp4_e2m1x2_t* pk = cert.q4_packed.data() + static_cast<size_t>(v) * (H / 2u);
            const ue8m0_t* sc        = cert.q4_scales.data() + static_cast<size_t>(v) * KB;
            float approx_dot = 0.0f;
            for (uint32_t b = 0u; b < KB; ++b) {
                const float s = sc[b].to_float();
                float blk_sum = 0.0f;
                for (uint32_t j = 0u; j < 16u; ++j) {
                    blk_sum += hr_f[b * 32u + 2u * j]     * pk[b * 16u + j].decode_even(1.0f);
                    blk_sum += hr_f[b * 32u + 2u * j + 1u] * pk[b * 16u + j].decode_odd(1.0f);
                }
                approx_dot += blk_sum * s;
            }
            const float u_val = approx_dot + h_norm * cert.residual_l2[v];
            ub[v] = u_val;
            if (u_val > top_ub_val) {
                top_ub_val = u_val;
                top_ub_idx = v;
            }
        }

        auto exact_vocab_dot = [&](uint32_t v_loc_idx) -> float {
            const bf16_t* wrow = weights.lm_head_vocab_shard.data() + static_cast<size_t>(v_loc_idx) * H;
            float acc = 0.0f;
            for (uint32_t d = 0u; d < H; ++d) acc += hr_f[d] * wrow[d].to_float();
            return acc;
        };

        /* Establish exact lower bound LB on top Stage-1 candidate */
        float best_val    = (V_loc > 0u) ? exact_vocab_dot(top_ub_idx) : -std::numeric_limits<float>::infinity();
        uint32_t best_idx = top_ub_idx;

        /* Stage 2: Prune every vocab row with UB(v) < best_val (0-ULP mathematically certified!) */
        for (uint32_t v = 0u; v < V_loc; ++v) {
            if (v == top_ub_idx) continue;
            if (ub[v] < best_val) {
                ++out_result.certified_pruned_rows;
                continue;
            }
            const float ex_val = exact_vocab_dot(v);
            if (ex_val > best_val || (ex_val == best_val && v < best_idx)) {
                best_val = ex_val;
                best_idx = v;
            }
        }

        LocalArgmaxPacket my_best{static_cast<int32_t>(V_off + best_idx), best_val};
        std::vector<LocalArgmaxPacket> all_best(W, my_best);
        ag_bytes(&my_best, sizeof(LocalArgmaxPacket), all_best.data());

        int32_t win_id = all_best[0].best_id;
        float win_val  = all_best[0].best_logit;
        for (uint32_t rk = 1u; rk < W; ++rk) {
            if (all_best[rk].best_logit > win_val ||
                (all_best[rk].best_logit == win_val && all_best[rk].best_id < win_id)) {
                win_val = all_best[rk].best_logit;
                win_id  = all_best[rk].best_id;
            }
        }
        out_result.certified_argmax_ids[r] = win_id;
    }

    if (need_full_logits) {
        std::vector<float> loc_logits(static_cast<size_t>(num_rows) * V_loc, 0.0f);
        cpu_ref::gemm_bf16_f32(
            h_final.data(), weights.lm_head_vocab_shard.data(),
            loc_logits.data(), num_rows, V_loc, H);

        out_result.full_logits_f32.resize(static_cast<size_t>(num_rows) * V);
        if (W > 1u) {
            std::vector<float> gathered(static_cast<size_t>(W) * num_rows * V_loc);
            ag_bytes(loc_logits.data(), loc_logits.size() * sizeof(float), gathered.data());
            for (uint32_t rk = 0u; rk < W; ++rk) {
                for (uint32_t row = 0u; row < num_rows; ++row) {
                    std::memcpy(
                        out_result.full_logits_f32.data() +
                            static_cast<size_t>(row) * V + static_cast<size_t>(rk) * V_loc,
                        gathered.data() + (static_cast<size_t>(rk) * num_rows + row) * V_loc,
                        V_loc * sizeof(float));
                }
            }
        } else {
            out_result.full_logits_f32.swap(loc_logits);
        }
    } else {
        out_result.full_logits_f32.clear();
    }

    return true;
}

} // namespace s16::engine
