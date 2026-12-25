#include "s16_pack_loader.hpp"

#include <algorithm>
#include <array>
#include <cmath>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <limits>
#include <string>
#include <vector>

namespace {

int g_suites_passed = 0;

#define S16_TEST_ASSERT(cond)                                                                   \
    do {                                                                                        \
        if (!(cond)) {                                                                          \
            std::fprintf(stderr, "[FAIL] %s:%d: %s\n", __FILE__, __LINE__, #cond);              \
            std::exit(1);                                                                       \
        }                                                                                       \
    } while (0)

#define S16_RUN_SUITE(fn)                                     \
    do {                                                      \
        fn();                                                 \
        ++g_suites_passed;                                    \
        std::printf("  [PASS] %-48s\n", #fn);                 \
    } while (0)

using namespace s16;
using namespace s16::cpu_ref;

/* ============================================================================
 * 1. Norms, LayerNorm(128), L2 Head Norm, SiTU(4,25) & AttnResidual Order
 * ============================================================================ */

void test_norms_situ_and_attn_residual() {
    /* RMSNorm F32 & BF16 */
    constexpr uint32_t R = 3u, D = 64u;
    std::vector<float> x_f32(R * D), out_f32(R * D);
    std::vector<bf16_t> x_bf16(R * D), w_bf16(D), out_bf16(R * D);
    for (uint32_t i = 0u; i < D; ++i) {
        w_bf16[i] = bf16_t::from_float(0.8f + 0.01f * static_cast<float>(i));
    }
    for (uint32_t i = 0u; i < R * D; ++i) {
        x_f32[i]  = std::sin(static_cast<float>(i) * 0.17f) * 2.5f;
        x_bf16[i] = bf16_t::from_float(x_f32[i]);
    }
    rmsnorm_f32(x_f32.data(), w_bf16.data(), out_f32.data(), R, D, 1e-5f);
    rmsnorm_bf16(x_bf16.data(), w_bf16.data(), out_bf16.data(), R, D, 1e-5f);
    for (uint32_t i = 0u; i < R * D; ++i) {
        S16_TEST_ASSERT(std::fabs(out_f32[i] - out_bf16[i].to_float()) < 3e-2f);
    }

    /* Exact FP32 LayerNorm (mean + variance + gamma + beta) for DSA indexer.k_norm */
    constexpr uint32_t D_ln = 128u;
    std::vector<float> ln_in(2u * D_ln), gamma(D_ln), beta(D_ln), ln_out(2u * D_ln);
    for (uint32_t i = 0u; i < D_ln; ++i) {
        gamma[i] = 1.0f;
        beta[i]  = 0.0f;
        ln_in[i] = 10.0f + static_cast<float>(i) * 0.25f;
        ln_in[D_ln + i] = -5.0f + std::cos(static_cast<float>(i));
    }
    layernorm_f32(ln_in.data(), gamma.data(), beta.data(), ln_out.data(), 2u, D_ln, 1e-5f);
    for (uint32_t r = 0u; r < 2u; ++r) {
        float mean = 0.0f, var = 0.0f;
        for (uint32_t i = 0u; i < D_ln; ++i) mean += ln_out[r * D_ln + i];
        mean /= static_cast<float>(D_ln);
        for (uint32_t i = 0u; i < D_ln; ++i) {
            const float d = ln_out[r * D_ln + i] - mean;
            var += d * d;
        }
        var /= static_cast<float>(D_ln);
        S16_TEST_ASSERT(std::fabs(mean) < 1e-5f);
        S16_TEST_ASSERT(std::fabs(var - 1.0f) < 1e-4f);
    }

    /* Non-trivial gamma & beta */
    for (uint32_t i = 0u; i < D_ln; ++i) {
        gamma[i] = 2.0f;
        beta[i]  = 3.5f;
    }
    layernorm_f32(ln_in.data(), gamma.data(), beta.data(), ln_out.data(), 1u, D_ln, 1e-5f);
    float shifted_mean = 0.0f;
    for (uint32_t i = 0u; i < D_ln; ++i) shifted_mean += ln_out[i];
    shifted_mean /= static_cast<float>(D_ln);
    S16_TEST_ASSERT(std::fabs(shifted_mean - 3.5f) < 1e-4f);

    /* Per-head L2 norm */
    std::vector<float> l2_in(4u * 32u), l2_out(4u * 32u);
    for (size_t i = 0u; i < l2_in.size(); ++i) l2_in[i] = static_cast<float>(i + 1u) * 0.1f;
    l2_norm_heads_f32(l2_in.data(), l2_out.data(), 2u, 2u, 32u, 1e-6f);
    for (uint32_t h = 0u; h < 4u; ++h) {
        float n2 = 0.0f;
        for (uint32_t d = 0u; d < 32u; ++d) n2 += l2_out[h * 32u + d] * l2_out[h * 32u + d];
        S16_TEST_ASSERT(std::fabs(n2 - 1.0f) < 1e-5f);
    }

    /* SiTU(4.0, 25.0) SoftCap-GLU strict (-100, +100) bound */
    std::vector<bf16_t> sg(6), su(6), sout(6);
    const float test_vals[6] = {-500.0f, -12.0f, -0.5f, 0.0f, 3.0f, 500.0f};
    for (int i = 0; i < 6; ++i) {
        sg[i] = bf16_t::from_float(test_vals[i]);
        su[i] = bf16_t::from_float(test_vals[5 - i]);
    }
    situ_and_mul_bf16(sg.data(), su.data(), sout.data(), 6u, 4.0f, 25.0f);
    for (int i = 0; i < 6; ++i) {
        const float v   = sout[i].to_float();
        const float exp = bf16_t::from_float(situ_scalar_f32(sg[i].to_float(), su[i].to_float())).to_float();
        S16_TEST_ASSERT(v == exp);
        S16_TEST_ASSERT(std::fabs(v) <= 100.0f && std::fabs(v) < fp8_e4m3_t::kMaxFinite);
    }

    /* AttnResidual exact mix-BEFORE-snapshot order verification */
    constexpr uint32_t T = 2u, H = 16u, NB = 3u;
    std::vector<bf16_t> x0(T * H), ln_w(H, bf16_t::from_float(1.0f));
    std::vector<bf16_t> res_n(H, bf16_t::from_float(1.0f)), res_p(H, bf16_t::from_float(0.5f));
    std::vector<bf16_t> p_run(T * H), bank(T * NB * H, bf16_t::from_float(0.0f));
    std::vector<bf16_t> h_in(T * H), y_prev(T * H), mix_snap(T * H);
    for (uint32_t i = 0u; i < T * H; ++i) {
        x0[i]     = bf16_t::from_float(0.2f * static_cast<float>(i + 1u));
        y_prev[i] = bf16_t::from_float(0.5f * std::cos(static_cast<float>(i)));
    }

    uint32_t nvb = 0u;
    attn_residual_init_l0_bf16(x0.data(), ln_w.data(), p_run.data(), bank.data(), nvb, h_in.data(), T, H, NB);
    S16_TEST_ASSERT(nvb == 1u);

    /* Compare mixture m_t when write_bank_snapshot_after_mix=true vs write_bank_snapshot_after_mix=false:
     * Because snapshot happens AFTER mixing, the mixture m_t MUST be 0-ULP identical! */
    std::vector<bf16_t> p_copy = p_run;
    std::vector<bf16_t> b_copy = bank;
    uint32_t nvb_nosnap = nvb;
    std::vector<bf16_t> mix_nosnap(T * H), h_nosnap(T * H);

    attn_residual_aggregate_bf16(
        y_prev.data(), p_run.data(), bank.data(), nvb,
        true, /* snapshot AFTER mix -> nvb becomes 2 */
        res_n.data(), res_p.data(), ln_w.data(),
        mix_snap.data(), h_in.data(), T, H, NB);
    S16_TEST_ASSERT(nvb == 2u);

    attn_residual_aggregate_bf16(
        y_prev.data(), p_copy.data(), b_copy.data(), nvb_nosnap,
        false,
        res_n.data(), res_p.data(), ln_w.data(),
        mix_nosnap.data(), h_nosnap.data(), T, H, NB);
    S16_TEST_ASSERT(nvb_nosnap == 1u);

    /* Mix happened BEFORE snapshot, so mix_snap == mix_nosnap bit-for-bit, and bank[:, 1, :] == p_run! */
    S16_TEST_ASSERT(mix_snap == mix_nosnap);
    S16_TEST_ASSERT(h_in == h_nosnap);
    for (uint32_t t = 0u; t < T; ++t) {
        for (uint32_t d = 0u; d < H; ++d) {
            S16_TEST_ASSERT(bank[(t * NB + 1u) * H + d] == p_run[t * H + d]);
        }
    }
}

/* ============================================================================
 * 2. GEMMs & 2-Stage 4-Bit Cauchy-Schwarz Certified LM Head (>99% Pruning, 0-ULP!)
 * ============================================================================ */

void test_gemms_and_certified_4bit_lm_head() {
    /* MXFP8 x MXFP4 GEMM vs explicit per-block dot_mxfp8_mxfp4_block32 */
    constexpr uint32_t M = 3u, N = 5u, K = 64u;
    std::vector<bf16_t> act(M * K);
    std::vector<mxfp4_e2m1x2_t> wt_pk(N * (K / 2u));
    std::vector<ue8m0_t> wt_sc(N * (K / 32u));
    for (uint32_t i = 0u; i < M * K; ++i) {
        act[i] = bf16_t::from_float(std::sin(static_cast<float>(i) * 0.23f) * 3.0f);
    }
    for (uint32_t n = 0u; n < N; ++n) {
        for (uint32_t kb = 0u; kb < K / 32u; ++kb) {
            float src32[32]{};
            for (uint32_t j = 0u; j < 32u; ++j) {
                src32[j] = std::cos(static_cast<float>(n * 37u + kb * 32u + j) * 0.19f) * 0.5f;
            }
            quantize_mxfp4_block32(src32, wt_pk.data() + n * (K / 2u) + kb * 16u, wt_sc[n * (K / 32u) + kb]);
        }
    }
    std::vector<float> out_c(M * N, 0.0f);
    gemm_mxfp8_mxfp4_f32(act.data(), wt_pk.data(), wt_sc.data(), out_c.data(), M, N, K);

    for (uint32_t m = 0u; m < M; ++m) {
        fp8_e4m3_t aq0[32], aq1[32];
        ue8m0_t as0{}, as1{};
        quantize_mxfp8_block32_bf16(act.data() + m * K, aq0, as0);
        quantize_mxfp8_block32_bf16(act.data() + m * K + 32u, aq1, as1);
        for (uint32_t n = 0u; n < N; ++n) {
            const float expected =
                dot_mxfp8_mxfp4_block32(aq0, as0, wt_pk.data() + n * 32u, wt_sc[n * 2u]) +
                dot_mxfp8_mxfp4_block32(aq1, as1, wt_pk.data() + n * 32u + 16u, wt_sc[n * 2u + 1u]);
            S16_TEST_ASSERT(out_c[m * N + n] == expected); /* 0-ULP! */
        }
    }

    /* 2-Stage 4-Bit Cauchy-Schwarz Certified LM Head: V = 16,384, H = 256
     * Verify > 99% vocabulary pruning AND 0-ULP exact argmax & Top-8 match! */
    constexpr uint32_t V = 16384u, H_lm = 256u, K_top = 8u;
    std::vector<bf16_t> lm_w(static_cast<size_t>(V) * H_lm);
    uint64_t rng = 0x123456789ABCDEF0ULL;
    auto next_normal = [&]() -> float {
        rng += 0x9E3779B97F4A7C15ULL;
        uint64_t z = rng;
        z = (z ^ (z >> 30u)) * 0xBF58476D1CE4E5B9ULL;
        z = (z ^ (z >> 27u)) * 0x94D049BB133111EBULL;
        z ^= (z >> 31u);
        const float u0 = static_cast<float>(z & 0xFFFFu) / 65535.0f - 0.5f;
        const float u1 = static_cast<float>((z >> 16u) & 0xFFFFu) / 65535.0f - 0.5f;
        const float u2 = static_cast<float>((z >> 32u) & 0xFFFFu) / 65535.0f - 0.5f;
        return (u0 + u1 + u2) * 0.15f;
    };
    for (size_t i = 0u; i < lm_w.size(); ++i) {
        lm_w[i] = bf16_t::from_float(next_normal());
    }

    CertifiedLmHead4Bit cert_head;
    cert_head.build(lm_w.data(), V, H_lm);

    float sum_pruned_argmax = 0.0f;
    constexpr uint32_t kNumQueries = 16u;
    std::vector<bf16_t> h_q(H_lm);
    std::vector<float> dense_logits(V);

    for (uint32_t q = 0u; q < kNumQueries; ++q) {
        const uint32_t planted_v = (q * 997u + 41u) % V;
        for (uint32_t d = 0u; d < H_lm; ++d) {
            /* Realistic decoder hidden state aligned partially with target token + noise */
            const float sig = (q < 12u) ? (0.45f * lm_w[static_cast<size_t>(planted_v) * H_lm + d].to_float()) : 0.0f;
            h_q[d] = bf16_t::from_float(sig + next_normal());
        }

        gemm_bf16_f32(h_q.data(), lm_w.data(), dense_logits.data(), 1u, V, H_lm);

        std::vector<uint32_t> ord(V);
        for (uint32_t v = 0u; v < V; ++v) ord[v] = v;
        std::partial_sort(ord.begin(), ord.begin() + K_top, ord.end(), [&](uint32_t a, uint32_t b) {
            if (dense_logits[a] != dense_logits[b]) return dense_logits[a] > dense_logits[b];
            return a < b;
        });

        /* Certified Argmax */
        CertifiedLmHeadStats st1{};
        float cert_best_val = 0.0f;
        const int32_t cert_best_id = cert_head.query_exact_argmax(h_q.data(), &cert_best_val, &st1);
        S16_TEST_ASSERT(cert_best_id == static_cast<int32_t>(ord[0]));
        S16_TEST_ASSERT(cert_best_val == dense_logits[ord[0]]); /* 0-ULP exact! */
        sum_pruned_argmax += st1.pruned_fraction;

        /* Certified Top-8 */
        int32_t top_ids[K_top]{};
        float top_vals[K_top]{};
        CertifiedLmHeadStats st8{};
        cert_head.query_exact_topk(h_q.data(), K_top, top_ids, top_vals, &st8);
        for (uint32_t k = 0u; k < K_top; ++k) {
            S16_TEST_ASSERT(top_ids[k] == static_cast<int32_t>(ord[k]));
            S16_TEST_ASSERT(top_vals[k] == dense_logits[ord[k]]); /* 0-ULP exact! */
        }
    }

    const float mean_pruned = sum_pruned_argmax / static_cast<float>(kNumQueries);
    S16_TEST_ASSERT(mean_pruned >= 0.99f); /* > 99% vocabulary rows pruned! */
}

/* ============================================================================
 * 3. KDA Branching Conv1d, Tree Recurrent Non-Mutation, & Chunkwise WY (< 1e-4!)
 * ============================================================================ */

void test_kda_tree_and_chunkwise_wy_parity() {
    /* 3A. Branching short conv1d + recurrent tree vs linear path rollout + non-mutation */
    constexpr uint32_t W = 6u, Nh = 2u, D = 32u, P = Nh * D;
    /* Tree: 0 (root) -> 1 -> 3
     *                -> 2 -> 4 -> 5 */
    const int16_t parents[W] = {-1, 0, 0, 1, 2, 4};

    std::vector<bf16_t> base_hist(3u * P), x_tree(W * P);
    std::vector<float> conv_w(P * 4u), conv_tree_out(W * P);
    for (size_t i = 0u; i < base_hist.size(); ++i) {
        base_hist[i] = bf16_t::from_float(0.1f * std::sin(static_cast<float>(i)));
    }
    for (size_t i = 0u; i < x_tree.size(); ++i) {
        x_tree[i] = bf16_t::from_float(0.3f * std::cos(static_cast<float>(i) * 0.31f));
    }
    for (uint32_t c = 0u; c < P; ++c) {
        for (uint32_t k = 0u; k < 4u; ++k) {
            conv_w[c * 4u + k] = 0.2f * static_cast<float>(k + 1u) - 0.1f * static_cast<float>(c & 3u);
        }
    }

    kda_short_conv1d_silu_step(x_tree.data(), parents, conv_w.data(), base_hist.data(), conv_tree_out.data(), W, P);

    /* Compare path [0, 2, 4, 5] against sequential linear conv1d! */
    const uint32_t path_b[4] = {0u, 2u, 4u, 5u};
    std::vector<bf16_t> x_lin(4u * P);
    for (uint32_t s = 0u; s < 4u; ++s) {
        std::memcpy(x_lin.data() + s * P, x_tree.data() + path_b[s] * P, P * sizeof(bf16_t));
    }
    std::vector<float> conv_lin_out(4u * P);
    kda_short_conv1d_silu_step(x_lin.data(), nullptr, conv_w.data(), base_hist.data(), conv_lin_out.data(), 4u, P);
    for (uint32_t s = 0u; s < 4u; ++s) {
        for (uint32_t c = 0u; c < P; ++c) {
            S16_TEST_ASSERT(conv_tree_out[path_b[s] * P + c] == conv_lin_out[s * P + c]); /* 0-ULP! */
        }
    }

    /* 3B. Multi-chunk KDA Chunkwise WY (B_T=64, B_C=16) vs Sequential Recurrent KDA:
     *     T = 175 tokens (64 + 64 + 47 partial chunk!), non-zero initial ssm_state! */
    constexpr uint32_t T_seq = 175u;
    std::vector<float> q_raw(T_seq * P), k_raw(T_seq * P), v_conv(T_seq * P);
    std::vector<float> a_raw(T_seq * P), b_raw(T_seq * Nh), a_log(Nh), dt_bias(P);

    for (uint32_t h = 0u; h < Nh; ++h) {
        a_log[h] = -0.7f + 0.4f * static_cast<float>(h);
    }
    for (uint32_t i = 0u; i < P; ++i) {
        dt_bias[i] = -0.4f + 0.02f * static_cast<float>(i % 17u);
    }
    for (uint32_t t = 0u; t < T_seq; ++t) {
        for (uint32_t h = 0u; h < Nh; ++h) {
            b_raw[t * Nh + h] = -0.5f + std::sin(static_cast<float>(t * 3u + h) * 0.21f);
        }
        for (uint32_t c = 0u; c < P; ++c) {
            const float f = static_cast<float>(t * 7u + c);
            q_raw[t * P + c]  = std::sin(f * 0.13f);
            k_raw[t * P + c]  = std::cos(f * 0.17f);
            v_conv[t * P + c] = 0.5f * std::sin(f * 0.29f);
            a_raw[t * P + c]  = std::cos(f * 0.11f) * 1.5f;
        }
    }

    std::vector<float> q_hat(T_seq * P), k_hat(T_seq * P), g_log(T_seq * P), beta(T_seq * Nh);
    l2_norm_heads_f32(q_raw.data(), q_hat.data(), T_seq, Nh, D, 1e-6f);
    l2_norm_heads_f32(k_raw.data(), k_hat.data(), T_seq, Nh, D, 1e-6f);
    kda_safe_gate_f32(a_raw.data(), a_log.data(), dt_bias.data(), b_raw.data(), g_log.data(), beta.data(), T_seq, Nh, D);

    for (float gv : g_log) {
        S16_TEST_ASSERT(gv > -5.0f && gv < 0.0f);
    }
    for (float bv : beta) {
        S16_TEST_ASSERT(bv > 0.0f && bv < 1.0f);
    }

    std::vector<float> ssm_init(Nh * D * D);
    for (size_t i = 0u; i < ssm_init.size(); ++i) {
        ssm_init[i] = 0.05f * std::sin(static_cast<float>(i) * 0.37f);
    }

    /* Sequential recurrent reference (also verify committed_ssm is NOT mutated!) */
    const std::vector<float> ssm_frozen_copy = ssm_init;
    std::vector<float> out_recurrent(T_seq * P, 0.0f);
    kda_recurrent_tree_forward_f32(
        q_hat.data(), k_hat.data(), v_conv.data(), g_log.data(), beta.data(),
        nullptr, ssm_init.data(), out_recurrent.data(), T_seq, Nh, D);
    S16_TEST_ASSERT(ssm_init == ssm_frozen_copy); /* Must NOT mutate committed_ssm! */

    /* Compute final sequential recurrent state for state parity check */
    std::vector<float> ssm_recurrent_final = ssm_init;
    for (uint32_t h = 0u; h < Nh; ++h) {
        float* sh = ssm_recurrent_final.data() + h * D * D;
        for (uint32_t t = 0u; t < T_seq; ++t) {
            const size_t th = static_cast<size_t>(t) * Nh + h;
            kda_apply_rank1_step_f32(
                sh, sh,
                k_hat.data() + th * D,
                v_conv.data() + th * D,
                g_log.data() + th * D,
                beta[th],
                D);
        }
    }

    /* Chunkwise WY parallel prefill (B_T = 64, B_C = 16) */
    std::vector<float> ssm_wy = ssm_init;
    std::vector<float> out_wy(T_seq * P, 0.0f);
    kda_chunkwise_wy_prefill_f32(
        q_hat.data(), k_hat.data(), v_conv.data(), g_log.data(), beta.data(),
        ssm_wy.data(), out_wy.data(), T_seq, Nh, D);

    float max_out_diff = 0.0f;
    for (size_t i = 0u; i < out_wy.size(); ++i) {
        max_out_diff = std::max(max_out_diff, std::fabs(out_wy[i] - out_recurrent[i]));
    }
    float max_state_diff = 0.0f;
    for (size_t i = 0u; i < ssm_wy.size(); ++i) {
        max_state_diff = std::max(max_state_diff, std::fabs(ssm_wy[i] - ssm_recurrent_final[i]));
    }

    /* Requirement: Chunkwise WY matches sequential recurrent KDA to < 1e-4 across multi-chunk sequences! */
    S16_TEST_ASSERT(max_out_diff < 1e-4f);
    S16_TEST_ASSERT(max_state_diff < 1e-4f);
}

/* ============================================================================
 * 4. Strict-NoPE DSA Indexer + Sparse-MLA & Latent MoE noaux_tc Unbiased Router
 * ============================================================================ */

void test_strict_nope_dsa_mla_and_moe_router() {
    S16ModelConfig cfg = S16ModelConfig::micro_16rank(); /* index_topk = 16 */
    const uint32_t H     = cfg.hidden_size;
    const uint32_t R_q   = cfg.q_lora_rank;
    const uint32_t H_idx = cfg.dsa_index_num_heads;
    const uint32_t D_idx = cfg.dsa_index_head_dim;
    const uint32_t K_top = cfg.dsa_index_topk;

    /* Populate weights */
    auto make_bf16_vec = [](size_t n, uint64_t salt, float sc = 0.08f) {
        std::vector<bf16_t> v(n);
        for (size_t i = 0u; i < n; ++i) {
            v[i] = bf16_t::from_float(sc * std::sin(static_cast<float>(i * 11u + salt) * 0.19f));
        }
        return v;
    };

    const auto wq_b   = make_bf16_vec(H_idx * D_idx * R_q, 1u);
    const auto wk     = make_bf16_vec(D_idx * H, 2u);
    const auto w_proj = make_bf16_vec(H_idx * H, 3u);
    std::vector<float> kn_g(D_idx, 1.0f), kn_b(D_idx, 0.05f);

    /* Test 40 tokens (> index_topk = 16): tokens 0..15 hit fast path, tokens 16..39 hit ReLU MQA TopK! */
    constexpr uint32_t T = 40u;
    const auto h_in      = make_bf16_vec(T * H, 4u, 0.5f);
    const auto cq_normed = make_bf16_vec(T * R_q, 5u, 0.5f);
    std::vector<DsaIndexKTokenEntry> index_k(T);
    std::vector<int32_t> abs_pos(T), topk(T * K_top, -99);
    for (uint32_t t = 0u; t < T; ++t) abs_pos[t] = static_cast<int32_t>(t);

    dsa_indexer_nope_topk_ref(
        h_in.data(), cq_normed.data(),
        wq_b.data(), wk.data(), w_proj.data(),
        kn_g.data(), kn_b.data(),
        index_k.data(), abs_pos.data(), topk.data(),
        T, T, cfg);

    /* Check fast path at t = 5 (causal_len = 6 <= 16): [0,1,2,3,4,5, -1, ..., -1] */
    for (uint32_t k = 0u; k < K_top; ++k) {
        if (k < 6u) S16_TEST_ASSERT(topk[5u * K_top + k] == static_cast<int32_t>(k));
        else        S16_TEST_ASSERT(topk[5u * K_top + k] == -1);
    }
    /* Check MQA TopK path at t = 39 (causal_len = 40 > 16): exactly 16 distinct causal indices <= 39 */
    for (uint32_t k = 0u; k < K_top; ++k) {
        const int32_t idx = topk[39u * K_top + k];
        S16_TEST_ASSERT(idx >= 0 && idx <= 39);
        if (k > 0u) S16_TEST_ASSERT(idx > topk[39u * K_top + k - 1u]);
    }

    /* Strict NoPE Sparse-MLA test: shifting absolute positions while attending to identical
     * cached KV slots MUST produce bit-identical output (proves zero RoPE rotation!) */
    const auto qa  = make_bf16_vec(R_q * H, 10u);
    const auto qln = make_bf16_vec(R_q, 11u, 1.0f);
    const auto qb  = make_bf16_vec(cfg.mla_q_b_dim() * R_q, 12u);
    const auto kva = make_bf16_vec(cfg.mla_kv_a_dim() * H, 13u);
    const auto kln = make_bf16_vec(cfg.kv_lora_rank, 14u, 1.0f);
    const auto kvb = make_bf16_vec(cfg.mla_kv_b_dim() * cfg.kv_lora_rank, 15u);
    const auto gp  = make_bf16_vec(cfg.mla_o_dim() * H, 16u);
    const auto op  = make_bf16_vec(H * cfg.mla_o_dim(), 17u);

    std::vector<MlaFp8TokenEntry> mla_cache_a(128), mla_cache_b(128);
    std::vector<bf16_t> out_a(4u * H), out_b(4u * H);
    const int32_t pos_a[4] = {0, 1, 2, 3};
    const int32_t pos_b[4] = {50, 51, 52, 53};
    std::vector<int32_t> tk_a(4u * K_top, -1), tk_b(4u * K_top, -1);
    for (uint32_t q = 0u; q < 4u; ++q) {
        for (uint32_t s = 0u; s <= q; ++s) {
            tk_a[q * K_top + s] = pos_a[s];
            tk_b[q * K_top + s] = pos_b[s];
        }
    }
    sparse_mla_nope_forward_ref(
        h_in.data(), qa.data(), qln.data(), qb.data(), kva.data(), kln.data(),
        kvb.data(), gp.data(), op.data(), mla_cache_a.data(), tk_a.data(), pos_a, out_a.data(), 4u, cfg);
    sparse_mla_nope_forward_ref(
        h_in.data(), qa.data(), qln.data(), qb.data(), kva.data(), kln.data(),
        kvb.data(), gp.data(), op.data(), mla_cache_b.data(), tk_b.data(), pos_b, out_b.data(), 4u, cfg);
    S16_TEST_ASSERT(out_a == out_b); /* Strict NoPE position-shift invariance! */

    /* Latent MoE Router noaux_tc: selection uses p + bias, weights renormalize UNBIASED p! */
    std::vector<bf16_t> h_zero(H, bf16_t::from_float(0.0f)); /* sigmoid(0) == 0.5 for all experts! */
    std::vector<bf16_t> gate_w(cfg.num_experts * H, bf16_t::from_float(0.0f));
    std::vector<float> corr_bias(cfg.num_experts, -1.0f);
    /* Boost experts {13, 2, 15, 7} with HUGE distinct biases -> selected IDs sorted: {2, 7, 13, 15},
     * while unbiased sigmoid probabilities are ALL 0.5 -> renormalized weights MUST ALL equal 0.25! */
    corr_bias[13] = 100.0f;
    corr_bias[2]  = 50.0f;
    corr_bias[15] = 20.0f;
    corr_bias[7]  = 5.0f;

    RouterTopKSelection sel{};
    moe_router_noaux_tc_ref(h_zero.data(), gate_w.data(), corr_bias.data(), &sel, 1u, cfg);
    S16_TEST_ASSERT(sel.expert_ids[0] == 2u);
    S16_TEST_ASSERT(sel.expert_ids[1] == 7u);
    S16_TEST_ASSERT(sel.expert_ids[2] == 13u);
    S16_TEST_ASSERT(sel.expert_ids[3] == 15u);
    for (uint32_t k = 0u; k < 4u; ++k) {
        /* If bias had leaked into weights, weights would be wildly unequal instead of 0.25! */
        S16_TEST_ASSERT(std::fabs(sel.weights[k] - 0.25f) < 1e-6f);
    }
}

/* ============================================================================
 * 5. Speculative Tree Verifiers (Greedy, Shared-Gumbel, BlockVerify, OT-Fork)
 * ============================================================================ */

void test_speculative_tree_verifiers() {
    /* Branching tree: 0 (root=10) -> 1 (tok=20) -> 3 (tok=30)
     *                             -> 2 (tok=25) -> 4 (tok=35) */
    WireTreeCmd cmd{};
    cmd.slot        = 0;
    cmd.base_pos    = 16;
    cmd.num_nodes   = 5u;
    cmd.verify_mode = static_cast<uint8_t>(SpecVerifyMode::kGreedy);
    cmd.temperature = 0.0f;
    cmd.top_p       = 1.0f;
    cmd.philox_seed = 99ULL;

    const int32_t  toks[5]    = {10, 20, 25, 30, 35};
    const int16_t  parents[5] = {-1,  0,  0,  1,  2};
    const uint16_t depths[5]  = { 0,  1,  1,  2,  2};
    for (uint16_t i = 0u; i < 5u; ++i) {
        cmd.nodes[i].token_id   = toks[i];
        cmd.nodes[i].parent_idx = parents[i];
        cmd.nodes[i].depth      = depths[i];
        cmd.nodes[i].draft_prob = 0.45f;
        cmd.nodes[i].confidence = 0.85f;
    }

    constexpr uint32_t V = 64u;
    std::vector<float> logits(5u * V, -5.0f);
    logits[0u * V + 25u] = 10.0f; /* root picks child 2 (tok=25) */
    logits[2u * V + 35u] = 10.0f; /* node 2 picks child 4 (tok=35) */
    logits[4u * V + 42u] = 10.0f; /* leaf 4 emits bonus tok=42 */

    const TreeVerifyOutcome g_out = verify_speculative_tree_ref(cmd, logits.data(), V);
    S16_TEST_ASSERT(g_out.accepted_leaf_idx == 4u);
    S16_TEST_ASSERT(g_out.committed_count == 3u);
    S16_TEST_ASSERT(g_out.accepted_path_mask == ((1u << 0u) | (1u << 2u) | (1u << 4u)));
    S16_TEST_ASSERT(g_out.committed_tokens[0] == 10 && g_out.committed_tokens[1] == 25 && g_out.committed_tokens[2] == 35);
    S16_TEST_ASSERT(g_out.bonus_token_id == 42);

    /* Stochastic Shared-Gumbel, BlockVerify & OT-Fork sanity + determinism check */
    for (SpecVerifyMode m : {SpecVerifyMode::kSharedGumbel, SpecVerifyMode::kBlockVerify, SpecVerifyMode::kOtFork}) {
        cmd.verify_mode = static_cast<uint8_t>(m);
        cmd.temperature = 0.8f;
        cmd.top_p       = 0.95f;
        cmd.philox_step = 7ULL;
        const TreeVerifyOutcome r1 = verify_speculative_tree_ref(cmd, logits.data(), V);
        const TreeVerifyOutcome r2 = verify_speculative_tree_ref(cmd, logits.data(), V);
        S16_TEST_ASSERT(r1.accepted_leaf_idx == r2.accepted_leaf_idx);
        S16_TEST_ASSERT(r1.bonus_token_id == r2.bonus_token_id);
        S16_TEST_ASSERT(r1.committed_count >= 1u && r1.committed_count <= 3u);
        S16_TEST_ASSERT(r1.bonus_token_id >= 0 && static_cast<uint32_t>(r1.bonus_token_id) < V);
    }
}

/* ============================================================================
 * 6. End-to-End CpuRefModelRunner (WY vs Recurrent, Tree Delta-Log Replay,
 *    DSpark 5-Layer Qwen3-SWA + Markov + Conf, MoonViT3d, & Parity Probes)
 * ============================================================================ */

void test_end_to_end_cpu_ref_runner_dspark_and_vision() {
    const S16ModelConfig cfg = S16ModelConfig::mini_golden();
    pack::PackVmmLoader loader;
    pack::SyntheticPackOptions sopts{};
    sopts.world_size     = 1u;
    sopts.ep_size        = 1u;
    sopts.moe_tp_size    = 1u;
    sopts.seed           = 42ULL;
    sopts.stack_w13      = false;
    sopts.include_dspark = true;
    sopts.include_vision = true;

    std::string err;
    S16_TEST_ASSERT(pack::build_synthetic_rank_pack_in_memory(cfg, 0u, sopts, loader, {}, &err));

    /* 6A. Multi-chunk prefill (75 tokens > B_T=64): Chunkwise WY vs Recurrent full-model parity */
    CpuRefModelRunner runner_wy, runner_rec;
    S16_TEST_ASSERT(runner_wy.init(cfg, &loader, nullptr, nullptr, &err));
    S16_TEST_ASSERT(runner_rec.init(cfg, &loader, nullptr, nullptr, &err));

    std::vector<int32_t> prompt(75);
    for (size_t i = 0u; i < prompt.size(); ++i) prompt[i] = static_cast<int32_t>((i * 19u + 5u) % cfg.vocab_size);

    std::vector<float> logits_wy, logits_rec;
    S16_TEST_ASSERT(runner_wy.forward_tokens(prompt.data(), 75u, true, logits_wy, nullptr, 0u, &err));
    S16_TEST_ASSERT(runner_rec.forward_tokens(prompt.data(), 75u, false, logits_rec, nullptr, 0u, &err));

    const float* last_wy  = logits_wy.data() + 74u * cfg.vocab_size;
    const float* last_rec = logits_rec.data() + 74u * cfg.vocab_size;
    float max_diff  = 0.0f;
    double sum_diff = 0.0;
    int32_t top_wy = 0, top_rec = 0;
    for (uint32_t v = 0u; v < cfg.vocab_size; ++v) {
        const float d = std::fabs(last_wy[v] - last_rec[v]);
        max_diff  = std::max(max_diff, d);
        sum_diff += static_cast<double>(d);
        if (last_wy[v] > last_wy[top_wy]) top_wy = static_cast<int32_t>(v);
        if (last_rec[v] > last_rec[top_rec]) top_rec = static_cast<int32_t>(v);
    }
    const float mean_diff = static_cast<float>(sum_diff / static_cast<double>(cfg.vocab_size));
    /* Across 8 BF16 + FP8-E4M3 + MXFP8xMXFP4 layers (1 BF16 ULP near 1.0 = 7.8125e-3):
     * max_diff stays within ~2..3 BF16 ULPs (< 2.5e-2) and mean_diff < 5e-3 (< 1 BF16 ULP) */
    S16_TEST_ASSERT(max_diff < 2.5e-2f);
    S16_TEST_ASSERT(mean_diff < 5e-3f);
    S16_TEST_ASSERT(top_wy == top_rec);

    /* 6B. Companion DSpark draft rollout + confidence_head scores in (0, 1) */
    DSparkDraftOutput draft{};
    S16_TEST_ASSERT(runner_wy.draft_with_dspark(top_wy, 5u, draft));
    S16_TEST_ASSERT(draft.draft_tokens.size() == 5u);
    for (uint32_t s = 0u; s < 5u; ++s) {
        S16_TEST_ASSERT(draft.draft_tokens[s] >= 0 && static_cast<uint32_t>(draft.draft_tokens[s]) < cfg.vocab_size);
        S16_TEST_ASSERT(draft.confidences[s] > 0.0f && draft.confidences[s] < 1.0f);
    }

    /* 6C. Speculative Tree Forward + Delta-Log Replay KDA Commit == 0-ULP Linear Token Decode!
     *     Construct a branching tree containing the true greedy path + distractor branches,
     *     commit via Delta-Log Replay, then run 1 more decode step and verify 0-ULP parity
     *     against a clean linear autoregressive runner! */
    CpuRefModelRunner runner_lin;
    S16_TEST_ASSERT(runner_lin.init(cfg, &loader));
    std::vector<float> l0;
    const int32_t short_p[6] = {12, 34, 56, 78, 90, 112};
    S16_TEST_ASSERT(runner_lin.forward_tokens(short_p, 6u, false, l0));

    auto greedy_top1 = [&](const std::vector<float>& lg) -> int32_t {
        const float* r = lg.data() + (lg.size() - cfg.vocab_size);
        return static_cast<int32_t>(std::max_element(r, r + cfg.vocab_size) - r);
    };
    const int32_t g0 = greedy_top1(l0);
    std::vector<float> l1, l2, l3_lin;
    S16_TEST_ASSERT(runner_lin.forward_tokens(&g0, 1u, false, l1));
    const int32_t g1 = greedy_top1(l1);
    S16_TEST_ASSERT(runner_lin.forward_tokens(&g1, 1u, false, l2));
    const int32_t g2 = greedy_top1(l2);
    S16_TEST_ASSERT(runner_lin.forward_tokens(&g2, 1u, false, l3_lin));

    /* Now run branching speculative tree on runner_tree after the same 6-token prefill! */
    CpuRefModelRunner runner_tree;
    S16_TEST_ASSERT(runner_tree.init(cfg, &loader));
    std::vector<float> lt0;
    S16_TEST_ASSERT(runner_tree.forward_tokens(short_p, 6u, false, lt0));

    /* Tree: 0(g0) -> 1(wrong) -> 3(wrong)
     *             -> 2(g1)    -> 4(g2) (winning leaf!) */
    WireTreeCmd tree{};
    tree.slot      = 0;
    tree.base_pos  = 6;
    tree.num_nodes = 5u;
    tree.verify_mode = static_cast<uint8_t>(SpecVerifyMode::kGreedy);
    tree.temperature = 0.0f;
    const int32_t  t_ids[5] = {g0, (g1 + 7) % static_cast<int32_t>(cfg.vocab_size), g1, 3, g2};
    const int16_t  t_par[5] = {-1, 0, 0, 1, 2};
    const uint16_t t_dep[5] = { 0, 1, 1, 2, 2};
    for (uint16_t i = 0u; i < 5u; ++i) {
        tree.nodes[i].token_id   = t_ids[i];
        tree.nodes[i].parent_idx = t_par[i];
        tree.nodes[i].depth      = t_dep[i];
        tree.nodes[i].draft_prob = 0.8f;
        tree.nodes[i].confidence = 0.8f;
    }

    TreeVerifyOutcome v_out{};
    std::vector<float> all_tree_logits;
    S16_TEST_ASSERT(runner_tree.forward_and_verify_tree(tree, v_out, &all_tree_logits));
    S16_TEST_ASSERT(v_out.accepted_leaf_idx == 4u);
    S16_TEST_ASSERT(v_out.committed_count == 3u); /* committed [g0, g1, g2] in 1 pass! */
    S16_TEST_ASSERT(v_out.bonus_token_id == greedy_top1(l3_lin));

    /* Accepted leaf's logits AND subsequent decode step MUST match linear runner 0-ULP! */
    for (uint32_t v = 0u; v < cfg.vocab_size; ++v) {
        S16_TEST_ASSERT(all_tree_logits[4u * cfg.vocab_size + v] == l3_lin[v]);
    }
    const int32_t g3 = v_out.bonus_token_id;
    std::vector<float> l4_lin, l4_tree;
    S16_TEST_ASSERT(runner_lin.forward_tokens(&g3, 1u, false, l4_lin));
    S16_TEST_ASSERT(runner_tree.forward_tokens(&g3, 1u, false, l4_tree));
    S16_TEST_ASSERT(l4_tree == l4_lin); /* Proves Delta-Log Replay committed exact KDA+MLA state! */

    /* 6D. MoonViT3d + PatchMergerMLPV2 (1-frame & 2-frame video + bicubic 2D pos emb + multimodal forward) */
    const uint32_t H_px = cfg.vt_patch_size * 4u; /* 4x4 patches -> 2x2 = 4 merged visual tokens */
    const uint32_t W_px = cfg.vt_patch_size * 4u;
    std::vector<float> video_rgb(2u * 3u * H_px * W_px);
    for (size_t i = 0u; i < video_rgb.size(); ++i) {
        video_rgb[i] = std::sin(static_cast<float>(i) * 0.07f);
    }
    std::vector<bf16_t> vis_emb_1f, vis_emb_2f;
    S16_TEST_ASSERT(runner_wy.encode_vision(video_rgb.data(), 1u, H_px, W_px, vis_emb_1f));
    S16_TEST_ASSERT(runner_wy.encode_vision(video_rgb.data(), 2u, H_px, W_px, vis_emb_2f));
    S16_TEST_ASSERT(vis_emb_1f.size() == 4u * cfg.hidden_size);
    S16_TEST_ASSERT(vis_emb_2f.size() == 4u * cfg.hidden_size);
    S16_TEST_ASSERT(vis_emb_1f != vis_emb_2f); /* 2-frame temporal pos emb + tpool changes embedding */

    const int32_t mm_prompt[6] = {
        cfg.bos_token_id,
        cfg.media_placeholder_token_id,
        cfg.media_placeholder_token_id,
        cfg.media_placeholder_token_id,
        cfg.media_placeholder_token_id,
        25
    };
    runner_wy.reset_state();
    std::vector<float> mm_logits;
    S16_TEST_ASSERT(runner_wy.forward_tokens(mm_prompt, 6u, true, mm_logits, vis_emb_2f.data(), 4u));

    /* Verify parity probes across all 6 probe kinds */
    std::vector<float> pbuf(cfg.vocab_size);
    for (uint32_t pk : {S16_PROBE_FINAL_LOGITS, S16_PROBE_LAYER_ATTN_OUT, S16_PROBE_LAYER_FFN_OUT,
                        S16_PROBE_ATTNRES_MIXTURE, S16_PROBE_KDA_SSM_STATE, S16_PROBE_DSA_TOPK_INDICES}) {
        s16_parity_probe_t pr{};
        pr.layer_idx     = (pk == S16_PROBE_DSA_TOPK_INDICES) ? 2 : 0; /* L2 is MLA, L0 is KDA */
        pr.token_pos     = 5;
        pr.probe_kind    = pk;
        pr.out_f32_buf   = pbuf.data();
        pr.out_buf_elems = pbuf.size();
        S16_TEST_ASSERT(runner_wy.query_parity_probe(pr) == S16_OK);
        S16_TEST_ASSERT(pr.written_elems > 0u);
        S16_TEST_ASSERT(std::isfinite(pr.l2_norm));
    }
}

} // namespace

int main() {
    std::printf("=== spark16-fast Phase 2B Track 1: CPU Reference Oracle Test Suite ===\n");
    S16_RUN_SUITE(test_norms_situ_and_attn_residual);
    S16_RUN_SUITE(test_gemms_and_certified_4bit_lm_head);
    S16_RUN_SUITE(test_kda_tree_and_chunkwise_wy_parity);
    S16_RUN_SUITE(test_strict_nope_dsa_mla_and_moe_router);
    S16_RUN_SUITE(test_speculative_tree_verifiers);
    S16_RUN_SUITE(test_end_to_end_cpu_ref_runner_dspark_and_vision);
    std::printf("=== ALL %d CPU_REF TEST SUITES PASSED 100%% ===\n", g_suites_passed);
    return 0;
}
