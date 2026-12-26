#include "s16_pack_loader.hpp"

#include <algorithm>
#include <array>
#include <cmath>
#include <cstddef>
#include <cstdint>
#include <cstring>
#include <limits>
#include <utility>
#include <vector>

namespace s16::cpu_ref {

/* ============================================================================
 * 4. KDA (69-Layer Linear Delta Attention) Recurrent Tree & Chunkwise WY
 * ============================================================================ */

void kda_short_conv1d_silu_step(
    const bf16_t* x_raw,
    const int16_t* parent_idx,
    const float* conv_weight,
    const bf16_t* base_hist,
    float* out_silu_f32,
    uint32_t num_nodes,
    uint32_t proj_dim) noexcept
{
#if defined(__clang__)
#pragma clang fp contract(off)
#endif
    if (!x_raw || !conv_weight || !out_silu_f32 || num_nodes == 0u || proj_dim == 0u) {
        return;
    }

    for (uint32_t i = 0u; i < num_nodes; ++i) {
        /* Resolve 4 causal ancestor taps [m=0 (t-3), m=1 (t-2), m=2 (t-1), m=3 (t)]:
         *   source_kind[m] > 0  -> x_raw row (source_idx[m])
         *   source_kind[m] == 0 -> base_hist row (source_idx[m] in 0..2)
         *   source_kind[m] < 0  -> zero pad */
        int32_t src_kind[4] = {-1, -1, -1, 1};
        int32_t src_idx[4]  = {0, 0, 0, static_cast<int32_t>(i)};

        int32_t cur = static_cast<int32_t>(i);
        uint32_t tree_hops_before_root = 0u;
        bool crossed_root = false;

        for (uint32_t step_back = 1u; step_back <= 3u; ++step_back) {
            const uint32_t m = 3u - step_back;
            if (!crossed_root) {
                const int32_t p = parent_idx
                                      ? static_cast<int32_t>(parent_idx[cur])
                                      : (cur - 1);
                if (p >= 0 && static_cast<uint32_t>(p) < num_nodes) {
                    cur = p;
                    ++tree_hops_before_root;
                    src_kind[m] = 1;
                    src_idx[m]  = cur;
                    continue;
                }
                crossed_root = true;
            }
            /* Steps prior to root node: rem in 1..3 maps to base_hist[3 - rem] */
            const uint32_t rem = step_back - tree_hops_before_root;
            if (base_hist && rem >= 1u && rem <= 3u) {
                src_kind[m] = 0;
                src_idx[m]  = static_cast<int32_t>(3u - rem);
            } else {
                src_kind[m] = -1;
            }
        }

        const bf16_t* tap_ptrs[4]{};
        for (int m = 0; m < 4; ++m) {
            if (src_kind[m] == 1) {
                tap_ptrs[m] = x_raw + static_cast<size_t>(src_idx[m]) * proj_dim;
            } else if (src_kind[m] == 0) {
                tap_ptrs[m] = base_hist + static_cast<size_t>(src_idx[m]) * proj_dim;
            } else {
                tap_ptrs[m] = nullptr;
            }
        }

        float* out_row = out_silu_f32 + static_cast<size_t>(i) * proj_dim;
        for (uint32_t c = 0u; c < proj_dim; ++c) {
            const float* wc = conv_weight + static_cast<size_t>(c) * 4u;
            float u = 0.0f;
            for (int m = 0; m < 4; ++m) {
                const float xv = tap_ptrs[m] ? tap_ptrs[m][c].to_float() : 0.0f;
                u += wc[m] * xv;
            }
            const float sig = 1.0f / (1.0f + std::exp(-u));
            out_row[c] = u * sig;
        }
    }
}

void kda_safe_gate_f32(
    const float* a_raw,
    const float* a_log,
    const float* dt_bias,
    const float* b_raw,
    float* out_g_log,
    float* out_beta,
    uint32_t num_tokens,
    uint32_t local_heads,
    uint32_t head_dim,
    float gate_lower_bound) noexcept
{
#if defined(__clang__)
#pragma clang fp contract(off)
#endif
    if (!a_raw || !a_log || !dt_bias || !b_raw || !out_g_log || !out_beta) return;
    if (num_tokens == 0u || local_heads == 0u || head_dim == 0u) return;

    std::vector<float> exp_a(local_heads);
    for (uint32_t h = 0u; h < local_heads; ++h) {
        exp_a[h] = std::exp(a_log[h]);
    }

    for (uint32_t t = 0u; t < num_tokens; ++t) {
        for (uint32_t h = 0u; h < local_heads; ++h) {
            const size_t th = static_cast<size_t>(t) * local_heads + h;
            out_beta[th] = 1.0f / (1.0f + std::exp(-b_raw[th]));

            const float ea      = exp_a[h];
            const float* a_row  = a_raw + th * head_dim;
            const float* dt_row = dt_bias + static_cast<size_t>(h) * head_dim;
            float* g_row        = out_g_log + th * head_dim;
            for (uint32_t d = 0u; d < head_dim; ++d) {
                const float z   = ea * (a_row[d] + dt_row[d]);
                const float sig = 1.0f / (1.0f + std::exp(-z));
                g_row[d]        = gate_lower_bound * sig;
            }
        }
    }
}

// Independent linear oracle with the same precision boundary as the WY oracle.
// Keep FP64 scratch within a chunk and round only the persisted state to FP32.
// Otherwise a one-bit difference before the gated projection can change a top-k tie.
static void kda_linear_prefill_ref(
    const float* q_hat, const float* k_hat, const float* v_conv,
    const float* g_log, const float* beta, const float* initial,
    float* committed, float* out, uint32_t rows, uint32_t heads, uint32_t dim)
{
    const size_t stride = static_cast<size_t>(dim) * dim;
    const double scale = 1.0 / std::sqrt(static_cast<double>(dim));
    std::vector<double> state(stride), decay(dim);
    for (uint32_t h = 0; h < heads; ++h) {
        std::copy_n(initial + h * stride, stride, state.data());
        for (uint32_t t = 0; t < rows; ++t) {
            const size_t th = static_cast<size_t>(t) * heads + h;
            const size_t off = th * dim;
            for (uint32_t d = 0; d < dim; ++d) {
                decay[d] = std::exp(static_cast<double>(g_log[off + d]));
            }
            for (uint32_t v = 0; v < dim; ++v) {
                double* row = state.data() + static_cast<size_t>(v) * dim;
                double pred = 0.0;
                for (uint32_t d = 0; d < dim; ++d) {
                    row[d] *= decay[d];
                    pred += row[d] * k_hat[off + d];
                }
                const double delta = beta[th] * (v_conv[off + v] - pred);
                double readout = 0.0;
                for (uint32_t d = 0; d < dim; ++d) {
                    row[d] += delta * k_hat[off + d];
                    readout += row[d] * q_hat[off + d];
                }
                out[off + v] = static_cast<float>(scale * readout);
            }
            if ((t + 1u) % S16_K31_KDA_CHUNK_BT == 0u) {
                for (double& x : state) x = static_cast<float>(x);
            }
        }
        if (committed) std::copy_n(state.data(), stride, committed + h * stride);
    }
}

void kda_recurrent_tree_forward_f32(
    const float* q_hat,
    const float* k_hat,
    const float* v_conv,
    const float* g_log,
    const float* beta,
    const int16_t* parent_idx,
    const float* committed_ssm,
    float* out_attn_f32,
    uint32_t num_tree_nodes,
    uint32_t local_heads,
    uint32_t head_dim) noexcept
{
#if defined(__clang__)
#pragma clang fp contract(off)
#endif
    if (!q_hat || !k_hat || !v_conv || !g_log || !beta || !committed_ssm || !out_attn_f32) {
        return;
    }
    if (num_tree_nodes == 0u || local_heads == 0u || head_dim == 0u) return;

    const size_t state_elems = static_cast<size_t>(head_dim) * head_dim;
    const float s_kda        = 1.0f / std::sqrt(static_cast<float>(head_dim));

    // A linear FP32 scan needs a single rolling state. Trees retain each parent
    // so siblings always start from the same state, without modifying committed_ssm.
    const size_t scratch_rows = parent_idx ? num_tree_nodes : 1u;
    std::vector<float> tree_states(scratch_rows * state_elems);

    for (uint32_t h = 0u; h < local_heads; ++h) {
        const float* base_s = committed_ssm + static_cast<size_t>(h) * state_elems;
        for (uint32_t i = 0u; i < num_tree_nodes; ++i) {
            const int16_t p = parent_idx ? parent_idx[i] : (i == 0u ? -1 : 0);
            const float* prev_s =
                (p < 0) ? base_s
                        : (tree_states.data() + static_cast<size_t>(p) * state_elems);
            float* next_s = tree_states.data() + (parent_idx ? i * state_elems : 0u);

            const size_t ih = static_cast<size_t>(i) * local_heads + h;
            kda_apply_rank1_step_f32(
                prev_s,
                next_s,
                k_hat + ih * head_dim,
                v_conv + ih * head_dim,
                g_log + ih * head_dim,
                beta[ih],
                head_dim);

            const float* qi = q_hat + ih * head_dim;
            float* oi       = out_attn_f32 + ih * head_dim;
            for (uint32_t v = 0u; v < head_dim; ++v) {
                const float* s_row = next_s + static_cast<size_t>(v) * head_dim;
                float acc = 0.0f;
                for (uint32_t d = 0u; d < head_dim; ++d) {
                    acc += s_row[d] * (s_kda * qi[d]);
                }
                oi[v] = acc;
            }
        }
    }
}

void kda_chunkwise_wy_prefill_f32(
    const float* q_hat,
    const float* k_hat,
    const float* v_conv,
    const float* g_log,
    const float* beta,
    float* inout_ssm_state,
    float* out_attn_f32,
    uint32_t num_tokens,
    uint32_t local_heads,
    uint32_t head_dim) noexcept
{
#if defined(__clang__)
#pragma clang fp contract(off)
#endif
    if (!q_hat || !k_hat || !v_conv || !g_log || !beta || !inout_ssm_state || !out_attn_f32) {
        return;
    }
    if (num_tokens == 0u || local_heads == 0u || head_dim == 0u) return;

    constexpr uint32_t kBT = S16_K31_KDA_CHUNK_BT;    /* 64 */
    constexpr uint32_t kBC = S16_K31_KDA_SUBCHUNK_BC; /* 16 */
    const double s_kda     = 1.0 / std::sqrt(static_cast<double>(head_dim));
    const size_t state_sz  = static_cast<size_t>(head_dim) * head_dim;

    /* Use FP64 internal accumulators for the 64x64 WY triangular inversion and U - W*S^T factors
     * so chunkwise WY tracks sequential recurrent KDA to ~1e-6 across multi-chunk sequences */
    std::vector<double> gamma(static_cast<size_t>(kBT) * head_dim);
    std::vector<double> exp_gamma(static_cast<size_t>(kBT) * head_dim);
    std::array<double, kBT * kBT> A_mat{};
    std::array<double, kBT * kBT> A_qk{};
    std::array<double, kBT * kBT> T_wy{};
    std::vector<double> U_wy(static_cast<size_t>(kBT) * head_dim);
    std::vector<double> W_wy(static_cast<size_t>(kBT) * head_dim);
    std::vector<double> V_new(static_cast<size_t>(kBT) * head_dim);
    std::vector<double> S_next(state_sz);

    for (uint32_t h = 0u; h < local_heads; ++h) {
        float* S_cur = inout_ssm_state + static_cast<size_t>(h) * state_sz;

        for (uint32_t t0 = 0u; t0 < num_tokens; t0 += kBT) {
            const uint32_t L = std::min<uint32_t>(kBT, num_tokens - t0);

            /* 1. Cumulative log-decay prefix sum gamma[i, d] = sum_{tau=0..i} g_log[t0+tau, h, d] <= 0 */
            for (uint32_t i = 0u; i < L; ++i) {
                const size_t th = static_cast<size_t>(t0 + i) * local_heads + h;
                const float* gi = g_log + th * head_dim;
                double* gam_i   = gamma.data() + static_cast<size_t>(i) * head_dim;
                double* egam_i  = exp_gamma.data() + static_cast<size_t>(i) * head_dim;
                if (i == 0u) {
                    for (uint32_t d = 0u; d < head_dim; ++d) {
                        gam_i[d]  = static_cast<double>(gi[d]);
                        egam_i[d] = std::exp(gam_i[d]);
                    }
                } else {
                    const double* gam_prev = gamma.data() + static_cast<size_t>(i - 1u) * head_dim;
                    for (uint32_t d = 0u; d < head_dim; ++d) {
                        gam_i[d]  = gam_prev[d] + static_cast<double>(gi[d]);
                        egam_i[d] = std::exp(gam_i[d]);
                    }
                }
            }

            /* 2. Build strictly lower-triangular A [L, L] and lower-triangular A_qk [L, L] */
            A_mat.fill(0.0);
            A_qk.fill(0.0);
            T_wy.fill(0.0);

            for (uint32_t i = 0u; i < L; ++i) {
                const size_t thi     = static_cast<size_t>(t0 + i) * local_heads + h;
                const float* ki      = k_hat + thi * head_dim;
                const float* qi      = q_hat + thi * head_dim;
                const double* gam_i  = gamma.data() + static_cast<size_t>(i) * head_dim;
                const double beta_ih = static_cast<double>(beta[thi]);

                for (uint32_t j = 0u; j <= i; ++j) {
                    const size_t thj    = static_cast<size_t>(t0 + j) * local_heads + h;
                    const float* kj     = k_hat + thj * head_dim;
                    const double* gam_j = gamma.data() + static_cast<size_t>(j) * head_dim;

                    double kk_dot = 0.0;
                    double qk_dot = 0.0;
                    for (uint32_t d = 0u; d < head_dim; ++d) {
                        /* gamma[i, d] - gamma[j, d] = sum_{tau=j+1..i} g_tau <= 0 -> overflow-free! */
                        const double decay_ij = std::exp(gam_i[d] - gam_j[d]);
                        const double kj_dec   = static_cast<double>(kj[d]) * decay_ij;
                        if (i > j) {
                            kk_dot += static_cast<double>(ki[d]) * kj_dec;
                        }
                        qk_dot += static_cast<double>(qi[d]) * kj_dec;
                    }
                    if (i > j) {
                        A_mat[i * kBT + j] = beta_ih * kk_dot;
                    }
                    A_qk[i * kBT + j] = s_kda * qk_dot;
                }
            }

            /* 3. Solve T_wy = (I_L + A)^{-1} via 4 x (B_C=16 x 16) block forward substitution */
            const uint32_t num_sub = (L + kBC - 1u) / kBC;

            /* 3a. Invert each diagonal 16x16 unit-lower-triangular sub-block T_{b,b} = (I + A_{b,b})^{-1} */
            for (uint32_t b = 0u; b < num_sub; ++b) {
                const uint32_t r0 = b * kBC;
                const uint32_t r1 = std::min<uint32_t>(L, r0 + kBC);
                for (uint32_t r = r0; r < r1; ++r) {
                    T_wy[r * kBT + r] = 1.0;
                    for (uint32_t c = r0; c < r; ++c) {
                        double sum = 0.0;
                        for (uint32_t m = c; m < r; ++m) {
                            sum += A_mat[r * kBT + m] * T_wy[m * kBT + c];
                        }
                        T_wy[r * kBT + c] = -sum;
                    }
                }
            }

            /* 3b. Block forward substitution for off-diagonal 16x16 tiles:
             *     T_{b, cb} = - T_{b, b} * sum_{mb = cb}^{b - 1} (A_{b, mb} * T_{mb, cb}) */
            std::array<double, kBC * kBC> blk_tmp{};
            for (uint32_t b = 1u; b < num_sub; ++b) {
                const uint32_t r0 = b * kBC;
                const uint32_t r1 = std::min<uint32_t>(L, r0 + kBC);
                const uint32_t br = r1 - r0;

                for (uint32_t cb = 0u; cb < b; ++cb) {
                    const uint32_t c0 = cb * kBC;
                    const uint32_t c1 = std::min<uint32_t>(L, c0 + kBC);
                    const uint32_t bc = c1 - c0;

                    blk_tmp.fill(0.0);
                    for (uint32_t mb = cb; mb < b; ++mb) {
                        const uint32_t m0 = mb * kBC;
                        const uint32_t m1 = std::min<uint32_t>(L, m0 + kBC);
                        const uint32_t bm = m1 - m0;

                        for (uint32_t ir = 0u; ir < br; ++ir) {
                            for (uint32_t ic = 0u; ic < bc; ++ic) {
                                double acc = 0.0;
                                for (uint32_t im = 0u; im < bm; ++im) {
                                    acc += A_mat[(r0 + ir) * kBT + (m0 + im)] *
                                           T_wy[(m0 + im) * kBT + (c0 + ic)];
                                }
                                blk_tmp[ir * kBC + ic] += acc;
                            }
                        }
                    }

                    for (uint32_t ir = 0u; ir < br; ++ir) {
                        for (uint32_t ic = 0u; ic < bc; ++ic) {
                            double acc = 0.0;
                            for (uint32_t im = 0u; im <= ir; ++im) {
                                acc += T_wy[(r0 + ir) * kBT + (r0 + im)] *
                                       blk_tmp[im * kBC + ic];
                            }
                            T_wy[(r0 + ir) * kBT + (c0 + ic)] = -acc;
                        }
                    }
                }
            }

            /* 4. Compute WY factors U = T_wy * (diag(beta) * V) and W = T_wy * (diag(beta) * (K_hat * exp(gamma))) */
            for (uint32_t i = 0u; i < L; ++i) {
                double* ui = U_wy.data() + static_cast<size_t>(i) * head_dim;
                double* wi = W_wy.data() + static_cast<size_t>(i) * head_dim;
                std::fill(ui, ui + head_dim, 0.0);
                std::fill(wi, wi + head_dim, 0.0);

                for (uint32_t j = 0u; j <= i; ++j) {
                    const double tij     = T_wy[i * kBT + j];
                    const size_t thj     = static_cast<size_t>(t0 + j) * local_heads + h;
                    const double tb      = tij * static_cast<double>(beta[thj]);
                    const float* vj      = v_conv + thj * head_dim;
                    const float* kj      = k_hat + thj * head_dim;
                    const double* egam_j = exp_gamma.data() + static_cast<size_t>(j) * head_dim;

                    for (uint32_t d = 0u; d < head_dim; ++d) {
                        ui[d] += tb * static_cast<double>(vj[d]);
                        wi[d] += tb * (static_cast<double>(kj[d]) * egam_j[d]);
                    }
                }
            }

            /* 5. Inter-chunk propagation:
             *    V_new = U - W * S_cur^T
             *    O     = s_kda * (Q_hat * exp(gamma)) * S_cur^T + A_qk * V_new */
            for (uint32_t i = 0u; i < L; ++i) {
                const double* ui = U_wy.data() + static_cast<size_t>(i) * head_dim;
                const double* wi = W_wy.data() + static_cast<size_t>(i) * head_dim;
                double* vni      = V_new.data() + static_cast<size_t>(i) * head_dim;
                for (uint32_t v = 0u; v < head_dim; ++v) {
                    const float* s_row = S_cur + static_cast<size_t>(v) * head_dim;
                    double ws = 0.0;
                    for (uint32_t d = 0u; d < head_dim; ++d) {
                        ws += wi[d] * static_cast<double>(s_row[d]);
                    }
                    vni[v] = ui[v] - ws;
                }
            }

            for (uint32_t i = 0u; i < L; ++i) {
                const size_t thi     = static_cast<size_t>(t0 + i) * local_heads + h;
                const float* qi      = q_hat + thi * head_dim;
                const double* egam_i = exp_gamma.data() + static_cast<size_t>(i) * head_dim;
                float* oi            = out_attn_f32 + thi * head_dim;

                for (uint32_t v = 0u; v < head_dim; ++v) {
                    const float* s_row = S_cur + static_cast<size_t>(v) * head_dim;
                    double inter = 0.0;
                    for (uint32_t d = 0u; d < head_dim; ++d) {
                        inter += (static_cast<double>(qi[d]) * egam_i[d]) * static_cast<double>(s_row[d]);
                    }
                    double intra = 0.0;
                    for (uint32_t j = 0u; j <= i; ++j) {
                        intra += A_qk[i * kBT + j] * V_new[static_cast<size_t>(j) * head_dim + v];
                    }
                    oi[v] = static_cast<float>(s_kda * inter + intra);
                }
            }

            /* 6. Update S_cur -> S^{(c+1)}:
             *    S_next[v, d] = S_cur[v, d] * exp(gamma[L-1, d])
             *                 + sum_{i=0..L-1} V_new[i, v] * (k_hat[i, d] * exp(gamma[L-1, d] - gamma[i, d])) */
            const double* gam_last  = gamma.data() + static_cast<size_t>(L - 1u) * head_dim;
            const double* egam_last = exp_gamma.data() + static_cast<size_t>(L - 1u) * head_dim;

            for (uint32_t v = 0u; v < head_dim; ++v) {
                const float* s_in = S_cur + static_cast<size_t>(v) * head_dim;
                double* s_out     = S_next.data() + static_cast<size_t>(v) * head_dim;
                for (uint32_t d = 0u; d < head_dim; ++d) {
                    s_out[d] = static_cast<double>(s_in[d]) * egam_last[d];
                }
            }

            for (uint32_t i = 0u; i < L; ++i) {
                const size_t thi    = static_cast<size_t>(t0 + i) * local_heads + h;
                const float* ki     = k_hat + thi * head_dim;
                const double* gam_i = gamma.data() + static_cast<size_t>(i) * head_dim;
                const double* vni   = V_new.data() + static_cast<size_t>(i) * head_dim;

                double k_decayed[256]{};
                for (uint32_t d = 0u; d < head_dim; ++d) {
                    k_decayed[d] = static_cast<double>(ki[d]) * std::exp(gam_last[d] - gam_i[d]);
                }
                for (uint32_t v = 0u; v < head_dim; ++v) {
                    double* s_out   = S_next.data() + static_cast<size_t>(v) * head_dim;
                    const double vv = vni[v];
                    for (uint32_t d = 0u; d < head_dim; ++d) {
                        s_out[d] += vv * k_decayed[d];
                    }
                }
            }

            for (size_t idx = 0u; idx < state_sz; ++idx) {
                S_cur[idx] = static_cast<float>(S_next[idx]);
            }
        }
    }
}

void kda_layer_forward_ref(
    const bf16_t* h_in,
    const KdaLayerWeightsView& w,
    const int16_t* tree_parent_idx,
    bool use_chunkwise_wy,
    bool commit_linear_state_inplace,
    float* inout_ssm_state,
    bf16_t* inout_conv_hist_qkv,
    bf16_t* out_attn_bf16,
    uint32_t num_tokens,
    const S16ModelConfig& cfg,
    float* out_tree_k_hat,
    float* out_tree_v,
    float* out_tree_g,
    float* out_tree_beta,
    bf16_t* out_tree_raw_qkv)
{
#if defined(__clang__)
#pragma clang fp contract(off)
#endif
    if (!h_in || !inout_ssm_state || !out_attn_bf16 || num_tokens == 0u) return;

    const uint32_t H   = cfg.hidden_size;
    const uint32_t Nh  = cfg.kda_num_heads;
    const uint32_t D   = cfg.kda_head_dim;
    const uint32_t P   = Nh * D;
    const uint32_t Rf  = cfg.kda_forget_rank;

    auto f32_to_bf16_vec = [](const std::vector<float>& src, std::vector<bf16_t>& dst) {
        dst.resize(src.size());
        for (size_t i = 0u; i < src.size(); ++i) dst[i] = bf16_t::from_float(src[i]);
    };

    /* 1. Input BF16 linear projections */
    std::vector<float> q_f32(static_cast<size_t>(num_tokens) * P);
    std::vector<float> k_f32(static_cast<size_t>(num_tokens) * P);
    std::vector<float> v_f32(static_cast<size_t>(num_tokens) * P);
    std::vector<float> g_out_f32(static_cast<size_t>(num_tokens) * P);
    std::vector<float> b_raw_f32(static_cast<size_t>(num_tokens) * Nh);
    std::vector<float> fa_f32(static_cast<size_t>(num_tokens) * Rf);
    std::vector<float> a_raw_f32(static_cast<size_t>(num_tokens) * P);

    gemm_bf16_f32(h_in, w.q_proj, q_f32.data(), num_tokens, P, H);
    gemm_bf16_f32(h_in, w.k_proj, k_f32.data(), num_tokens, P, H);
    gemm_bf16_f32(h_in, w.v_proj, v_f32.data(), num_tokens, P, H);
    gemm_bf16_f32(h_in, w.g_proj, g_out_f32.data(), num_tokens, P, H);
    gemm_bf16_f32(h_in, w.b_proj, b_raw_f32.data(), num_tokens, Nh, H);
    gemm_bf16_f32(h_in, w.f_a_proj, fa_f32.data(), num_tokens, Rf, H);

    std::vector<bf16_t> fa_bf16;
    f32_to_bf16_vec(fa_f32, fa_bf16);
    gemm_bf16_f32(fa_bf16.data(), w.f_b_proj, a_raw_f32.data(), num_tokens, P, Rf);

    std::vector<bf16_t> q_raw_bf16, k_raw_bf16, v_raw_bf16;
    f32_to_bf16_vec(q_f32, q_raw_bf16);
    f32_to_bf16_vec(k_f32, k_raw_bf16);
    f32_to_bf16_vec(v_f32, v_raw_bf16);

    // The gate kernels consume BF16 projections and evaluate the nonlinearities in FP32.
    for (auto* proj : {&a_raw_f32, &b_raw_f32, &g_out_f32}) {
        for (float& x : *proj) x = bf16_t::from_float(x).to_float();
    }

    if (out_tree_raw_qkv) {
        /* Pack [T, 3, P] for per-head/per-channel Delta-Log conv_state replay */
        for (uint32_t t = 0u; t < num_tokens; ++t) {
            bf16_t* dst = out_tree_raw_qkv + static_cast<size_t>(t) * 3u * P;
            std::memcpy(dst + 0u * P, q_raw_bf16.data() + static_cast<size_t>(t) * P, P * sizeof(bf16_t));
            std::memcpy(dst + 1u * P, k_raw_bf16.data() + static_cast<size_t>(t) * P, P * sizeof(bf16_t));
            std::memcpy(dst + 2u * P, v_raw_bf16.data() + static_cast<size_t>(t) * P, P * sizeof(bf16_t));
        }
    }

    /* 2. Causal Short-Conv1d (W=4) + SiLU */
    const bf16_t* q_hist = inout_conv_hist_qkv ? (inout_conv_hist_qkv + 0u * 3u * P) : nullptr;
    const bf16_t* k_hist = inout_conv_hist_qkv ? (inout_conv_hist_qkv + 1u * 3u * P) : nullptr;
    const bf16_t* v_hist = inout_conv_hist_qkv ? (inout_conv_hist_qkv + 2u * 3u * P) : nullptr;

    std::vector<float> q_conv(static_cast<size_t>(num_tokens) * P);
    std::vector<float> k_conv(static_cast<size_t>(num_tokens) * P);
    std::vector<float> v_conv(static_cast<size_t>(num_tokens) * P);

    kda_short_conv1d_silu_step(q_raw_bf16.data(), tree_parent_idx, w.q_conv1d, q_hist, q_conv.data(), num_tokens, P);
    kda_short_conv1d_silu_step(k_raw_bf16.data(), tree_parent_idx, w.k_conv1d, k_hist, k_conv.data(), num_tokens, P);
    kda_short_conv1d_silu_step(v_raw_bf16.data(), tree_parent_idx, w.v_conv1d, v_hist, v_conv.data(), num_tokens, P);

    /* Update rolling 3-token conv history when running linear committed steps */
    if (!tree_parent_idx && commit_linear_state_inplace && inout_conv_hist_qkv) {
        const bf16_t* raws[3] = {q_raw_bf16.data(), k_raw_bf16.data(), v_raw_bf16.data()};
        for (uint32_t ch = 0u; ch < 3u; ++ch) {
            bf16_t* hist = inout_conv_hist_qkv + static_cast<size_t>(ch) * 3u * P;
            for (uint32_t t = 0u; t < num_tokens; ++t) {
                std::memmove(hist, hist + P, 2u * P * sizeof(bf16_t));
                std::memcpy(hist + 2u * P, raws[ch] + static_cast<size_t>(t) * P, P * sizeof(bf16_t));
            }
        }
    }

    /* 3. Per-head L2 norm on q and k (eps = 1e-6) + KDA safe log-decay gate */
    std::vector<float> q_hat(static_cast<size_t>(num_tokens) * P);
    std::vector<float> k_hat(static_cast<size_t>(num_tokens) * P);
    l2_norm_heads_f32(q_conv.data(), q_hat.data(), num_tokens, Nh, D, cfg.kda_l2_norm_eps);
    l2_norm_heads_f32(k_conv.data(), k_hat.data(), num_tokens, Nh, D, cfg.kda_l2_norm_eps);

    std::vector<float> g_log(static_cast<size_t>(num_tokens) * P);
    std::vector<float> beta(static_cast<size_t>(num_tokens) * Nh);
    kda_safe_gate_f32(
        a_raw_f32.data(), w.a_log, w.dt_bias, b_raw_f32.data(),
        g_log.data(), beta.data(),
        num_tokens, Nh, D, cfg.kda_gate_lower_bound);

    if (out_tree_k_hat) std::memcpy(out_tree_k_hat, k_hat.data(), k_hat.size() * sizeof(float));
    if (out_tree_v)     std::memcpy(out_tree_v, v_conv.data(), v_conv.size() * sizeof(float));
    if (out_tree_g)     std::memcpy(out_tree_g, g_log.data(), g_log.size() * sizeof(float));
    if (out_tree_beta)  std::memcpy(out_tree_beta, beta.data(), beta.size() * sizeof(float));

    /* 4. Recurrent tree forward OR Chunkwise WY parallel prefill */
    std::vector<float> attn_raw(static_cast<size_t>(num_tokens) * P, 0.0f);
    if (!tree_parent_idx && use_chunkwise_wy && commit_linear_state_inplace) {
        kda_chunkwise_wy_prefill_f32(
            q_hat.data(), k_hat.data(), v_conv.data(), g_log.data(), beta.data(),
            inout_ssm_state, attn_raw.data(),
            num_tokens, Nh, D);
    } else if (!tree_parent_idx && num_tokens > 1u) {
        kda_linear_prefill_ref(
            q_hat.data(), k_hat.data(), v_conv.data(), g_log.data(), beta.data(),
            inout_ssm_state, commit_linear_state_inplace ? inout_ssm_state : nullptr,
            attn_raw.data(), num_tokens, Nh, D);
    } else {
        kda_recurrent_tree_forward_f32(
            q_hat.data(), k_hat.data(), v_conv.data(), g_log.data(), beta.data(),
            tree_parent_idx, inout_ssm_state, attn_raw.data(),
            num_tokens, Nh, D);

        if (!tree_parent_idx && commit_linear_state_inplace) {
            const size_t state_sz = static_cast<size_t>(D) * D;
            for (uint32_t h = 0u; h < Nh; ++h) {
                float* sh = inout_ssm_state + static_cast<size_t>(h) * state_sz;
                kda_apply_rank1_step_f32(
                    sh, sh, k_hat.data() + h * D, v_conv.data() + h * D,
                    g_log.data() + h * D, beta[h], D);
            }
        }
    }

    /* 5. Per-head gated RMSNorm (o_norm * sigmoid(g_proj)) & o_proj */
    std::vector<float> o_norm_w(D, 1.0f);
    if (w.o_norm_f32) {
        for (uint32_t d = 0u; d < D; ++d) o_norm_w[d] = w.o_norm_f32[d];
    } else if (w.o_norm_bf16) {
        for (uint32_t d = 0u; d < D; ++d) o_norm_w[d] = w.o_norm_bf16[d].to_float();
    }

    std::vector<bf16_t> gated_bf16(static_cast<size_t>(num_tokens) * P);
    const float inv_d = 1.0f / static_cast<float>(D);
    for (size_t th = 0u; th < static_cast<size_t>(num_tokens) * Nh; ++th) {
        const float* oh = attn_raw.data() + th * D;
        const float* gh = g_out_f32.data() + th * D;
        bf16_t* dst     = gated_bf16.data() + th * D;
        float sq = 0.0f;
        for (uint32_t d = 0u; d < D; ++d) sq += oh[d] * oh[d];
        const float inv_rms = 1.0f / std::sqrt(sq * inv_d + cfg.rms_norm_eps);
        for (uint32_t d = 0u; d < D; ++d) {
            const float sig_g = 1.0f / (1.0f + std::exp(-gh[d]));
            dst[d] = bf16_t::from_float((oh[d] * inv_rms) * o_norm_w[d] * sig_g);
        }
    }

    std::vector<float> out_f32(static_cast<size_t>(num_tokens) * H);
    tp_output_projection_f32(gated_bf16.data(), w.o_proj, out_f32.data(), num_tokens, H, P, false);
    for (size_t i = 0u; i < out_f32.size(); ++i) {
        out_attn_bf16[i] = bf16_t::from_float(out_f32[i]);
    }
}

/* ============================================================================
 * 5. Sparse-MLA + Strict-NoPE DSA Indexer (24 Layers, TopK=2048, skip_rope=true)
 * ============================================================================ */

namespace {

inline void quantize_fp8_e4m3_per_block(
    const float* src,
    uint32_t len,
    fp8_e4m3_t* dst_q,
    float& dst_scale) noexcept
{
    float amax = 0.0f;
    for (uint32_t i = 0u; i < len; ++i) {
        const float a = std::fabs(src[i]);
        if (a > amax) amax = a;
    }
    const float scale = (amax > 0.0f) ? (amax / fp8_e4m3_t::kMaxFinite) : 1.0f;
    const float inv_s = 1.0f / scale;
    dst_scale = scale;
    for (uint32_t i = 0u; i < len; ++i) {
        dst_q[i] = fp8_e4m3_t::from_float_sat(src[i] * inv_s);
    }
}

} // namespace

void dsa_indexer_nope_topk_ref(
    const bf16_t* h_in,
    const bf16_t* c_q_normed,
    const bf16_t* wq_b,
    const bf16_t* wk,
    const bf16_t* weights_proj,
    const float* k_norm_gamma,
    const float* k_norm_beta,
    DsaIndexKTokenEntry* kv_index_k,
    const int32_t* query_abs_pos,
    int32_t* out_topk_indices,
    uint32_t num_queries,
    uint32_t total_kv_len,
    const S16ModelConfig& cfg) noexcept
{
#if defined(__clang__)
#pragma clang fp contract(off)
#endif
    if (!h_in || !c_q_normed || !wq_b || !wk || !weights_proj || !kv_index_k || !out_topk_indices) {
        return;
    }
    if (num_queries == 0u || cfg.dsa_index_topk == 0u) return;

    const uint32_t H      = cfg.hidden_size;
    const uint32_t R_q    = cfg.q_lora_rank;
    const uint32_t H_idx  = cfg.dsa_index_num_heads;
    const uint32_t D_idx  = cfg.dsa_index_head_dim;
    const uint32_t Q_idx  = H_idx * D_idx;
    const uint32_t K_top  = cfg.dsa_index_topk;

    /* 1. Compute & store new tokens' FP32-LayerNormed FP8 E4M3 index_k entries (132B each, Strict NoPE!) */
    std::vector<float> k_raw(static_cast<size_t>(num_queries) * D_idx);
    std::vector<float> k_ln(static_cast<size_t>(num_queries) * D_idx);
    gemm_bf16_f32(h_in, wk, k_raw.data(), num_queries, D_idx, H);
    layernorm_f32(k_raw.data(), k_norm_gamma, k_norm_beta, k_ln.data(), num_queries, D_idx, cfg.dsa_layernorm_eps);

    const int32_t default_base =
        (total_kv_len >= num_queries) ? static_cast<int32_t>(total_kv_len - num_queries) : 0;

    for (uint32_t q = 0u; q < num_queries; ++q) {
        const int32_t pos = query_abs_pos ? query_abs_pos[q] : (default_base + static_cast<int32_t>(q));
        if (pos >= 0 && static_cast<uint32_t>(pos) < total_kv_len) {
            DsaIndexKTokenEntry entry{};
            quantize_fp8_e4m3_per_block(
                k_ln.data() + static_cast<size_t>(q) * D_idx,
                std::min<uint32_t>(D_idx, S16_K31_DSA_INDEX_HEAD_DIM),
                entry.k_idx,
                entry.k_idx_scale);
            kv_index_k[pos] = entry;
        }
    }

    /* 2. Project indexer queries q_idx [T_q, H_idx, D_idx] and head gates w_idx [T_q, H_idx] */
    std::vector<float> q_idx_raw(static_cast<size_t>(num_queries) * Q_idx);
    std::vector<float> w_idx_raw(static_cast<size_t>(num_queries) * H_idx);
    gemm_bf16_f32(c_q_normed, wq_b, q_idx_raw.data(), num_queries, Q_idx, R_q);
    gemm_bf16_f32(h_in, weights_proj, w_idx_raw.data(), num_queries, H_idx, H);

    const float head_gate_scale = 1.0f / std::sqrt(static_cast<float>(D_idx * H_idx));
    for (float& wv : w_idx_raw) {
        wv *= head_gate_scale;
    }

    /* 3. Per-query TopK selection (fast path when L_causal <= K_top, else FP8 ReLU MQA scan) */
    std::vector<float> q_head_deq(Q_idx);
    std::vector<std::pair<float, int32_t>> cand_scores;

    for (uint32_t q = 0u; q < num_queries; ++q) {
        const int32_t pos = query_abs_pos ? query_abs_pos[q] : (default_base + static_cast<int32_t>(q));
        int32_t* out_row  = out_topk_indices + static_cast<size_t>(q) * K_top;
        std::fill(out_row, out_row + K_top, -1);

        if (pos < 0 || total_kv_len == 0u) continue;
        const uint32_t causal_len =
            std::min<uint32_t>(static_cast<uint32_t>(pos) + 1u, total_kv_len);

        /* Fast path: L_causal <= index_topk skips MQA scorer and selects {0..causal_len-1} */
        if (causal_len <= K_top) {
            for (uint32_t s = 0u; s < causal_len; ++s) {
                out_row[s] = static_cast<int32_t>(s);
            }
            continue;
        }

        /* Quantize each indexer query head [D_idx] to FP8 E4M3 + scale to match hardware fp8_mqa_logits */
        const float* qr = q_idx_raw.data() + static_cast<size_t>(q) * Q_idx;
        for (uint32_t m = 0u; m < H_idx; ++m) {
            fp8_e4m3_t q_fp8[256]{};
            float q_sc = 1.0f;
            quantize_fp8_e4m3_per_block(qr + static_cast<size_t>(m) * D_idx, D_idx, q_fp8, q_sc);
            for (uint32_t d = 0u; d < D_idx; ++d) {
                q_head_deq[static_cast<size_t>(m) * D_idx + d] = q_fp8[d].to_float() * q_sc;
            }
        }

        const float* wg = w_idx_raw.data() + static_cast<size_t>(q) * H_idx;
        cand_scores.resize(causal_len);
        for (uint32_t s = 0u; s < causal_len; ++s) {
            const DsaIndexKTokenEntry& ke = kv_index_k[s];
            float k_deq[256]{};
            for (uint32_t d = 0u; d < D_idx; ++d) {
                k_deq[d] = ke.k_idx[d].to_float() * ke.k_idx_scale;
            }
            float total_score = 0.0f;
            for (uint32_t m = 0u; m < H_idx; ++m) {
                const float* qm = q_head_deq.data() + static_cast<size_t>(m) * D_idx;
                float dot = 0.0f;
                for (uint32_t d = 0u; d < D_idx; ++d) {
                    dot += qm[d] * k_deq[d];
                }
                if (dot > 0.0f) {
                    total_score += wg[m] * dot;
                }
            }
            cand_scores[s] = {total_score, static_cast<int32_t>(s)};
        }

        /* Deterministic tie-break: descending score, ascending token position */
        std::partial_sort(
            cand_scores.begin(),
            cand_scores.begin() + K_top,
            cand_scores.end(),
            [](const auto& a, const auto& b) {
                if (a.first != b.first) return a.first > b.first;
                return a.second < b.second;
            });

        for (uint32_t k = 0u; k < K_top; ++k) {
            out_row[k] = cand_scores[k].second;
        }
        std::sort(out_row, out_row + K_top);
    }
}

void sparse_mla_nope_forward_ref(
    const bf16_t* h_in,
    const bf16_t* q_a_proj,
    const bf16_t* q_a_ln,
    const bf16_t* q_b_proj,
    const bf16_t* kv_a_proj,
    const bf16_t* kv_a_ln,
    const bf16_t* kv_b_proj,
    const bf16_t* g_proj,
    const bf16_t* o_proj,
    MlaFp8TokenEntry* mla_kv_cache,
    const int32_t* topk_indices,
    const int32_t* query_abs_pos,
    bf16_t* out_attn_bf16,
    uint32_t num_queries,
    const S16ModelConfig& cfg) noexcept
{
#if defined(__clang__)
#pragma clang fp contract(off)
#endif
    if (!h_in || !q_a_proj || !q_a_ln || !q_b_proj || !kv_a_proj || !kv_a_ln ||
        !kv_b_proj || !o_proj || !mla_kv_cache || !topk_indices || !out_attn_bf16) {
        return;
    }
    if (num_queries == 0u) return;

    const uint32_t H       = cfg.hidden_size;
    const uint32_t Nh      = cfg.mla_num_heads;
    const uint32_t R_q     = cfg.q_lora_rank;
    const uint32_t R_kv    = cfg.kv_lora_rank;
    const uint32_t D_nope  = cfg.qk_nope_head_dim;
    const uint32_t D_pe    = cfg.qk_rope_head_dim; /* Unrotated Strict-NoPE MQA channels! */
    const uint32_t D_qk    = D_nope + D_pe;
    const uint32_t D_v     = cfg.v_head_dim;
    const uint32_t KV_a    = R_kv + D_pe;
    const uint32_t Q_b     = Nh * D_qk;
    const uint32_t O_dim   = Nh * D_v;
    const uint32_t K_top   = cfg.dsa_index_topk;
    const float    s_mla   = 1.0f / std::sqrt(static_cast<float>(D_qk));

    /* 1. Query compression & up-projection (Strict NoPE: zero RoPE!) */
    std::vector<float> cq_raw(static_cast<size_t>(num_queries) * R_q);
    gemm_bf16_f32(h_in, q_a_proj, cq_raw.data(), num_queries, R_q, H);

    std::vector<bf16_t> cq_raw_bf16(cq_raw.size());
    for (size_t i = 0u; i < cq_raw.size(); ++i) cq_raw_bf16[i] = bf16_t::from_float(cq_raw[i]);
    std::vector<bf16_t> cq_norm_bf16(cq_raw.size());
    rmsnorm_bf16(cq_raw_bf16.data(), q_a_ln, cq_norm_bf16.data(), num_queries, R_q, cfg.rms_norm_eps);

    std::vector<float> q_full(static_cast<size_t>(num_queries) * Q_b);
    gemm_bf16_f32(cq_norm_bf16.data(), q_b_proj, q_full.data(), num_queries, Q_b, R_q);

    /* 2. Latent KV compression & 656B fp8_ds_mla cache write (Strict NoPE: zero RoPE!) */
    std::vector<float> kva_raw(static_cast<size_t>(num_queries) * KV_a);
    gemm_bf16_f32(h_in, kv_a_proj, kva_raw.data(), num_queries, KV_a, H);

    for (uint32_t q = 0u; q < num_queries; ++q) {
        const int32_t pos = query_abs_pos ? query_abs_pos[q] : static_cast<int32_t>(q);
        if (pos < 0) continue;

        const float* row = kva_raw.data() + static_cast<size_t>(q) * KV_a;
        float ckv_norm[S16_K31_KV_LORA_RANK]{};
        rmsnorm_f32(row, kv_a_ln, ckv_norm, 1u, R_kv, cfg.rms_norm_eps);

        MlaFp8TokenEntry entry{};
        const uint32_t num_blks = (R_kv + 127u) / 128u;
        for (uint32_t b = 0u; b < num_blks && b < 4u; ++b) {
            const uint32_t b0  = b * 128u;
            const uint32_t len = std::min<uint32_t>(128u, R_kv - b0);
            quantize_fp8_e4m3_per_block(ckv_norm + b0, len, entry.c_kv + b0, entry.c_kv_scales[b]);
        }
        for (uint32_t p = 0u; p < D_pe && p < S16_K31_QK_ROPE_HEAD_DIM; ++p) {
            entry.k_pe[p] = bf16_t::from_float(row[R_kv + p]);
        }
        mla_kv_cache[pos] = entry;
    }

    /* 3. Matrix-absorbed Sparse-MLA attention over DSA TopK indices */
    std::vector<float> u_all(static_cast<size_t>(num_queries) * O_dim, 0.0f);
    std::vector<int32_t> valid_s;
    std::vector<float> logits;
    valid_s.reserve(K_top);
    logits.reserve(K_top);

    auto dequant_mla_entry = [&](const MlaFp8TokenEntry& e, float* out_ckv, float* out_kpe) {
        for (uint32_t r = 0u; r < R_kv; ++r) {
            out_ckv[r] = e.c_kv[r].to_float() * e.c_kv_scales[r / 128u];
        }
        for (uint32_t p = 0u; p < D_pe; ++p) {
            out_kpe[p] = e.k_pe[p].to_float();
        }
    };

    std::vector<float> q_abs_lat(R_kv);
    std::vector<float> ckv_s(R_kv);
    std::vector<float> kpe_s(D_pe);
    std::vector<float> u_lat(R_kv);

    for (uint32_t q = 0u; q < num_queries; ++q) {
        const int32_t pos        = query_abs_pos ? query_abs_pos[q] : static_cast<int32_t>(q);
        const int32_t* topk_row  = topk_indices + static_cast<size_t>(q) * K_top;

        valid_s.clear();
        for (uint32_t k = 0u; k < K_top; ++k) {
            const int32_t s = topk_row[k];
            if (s >= 0 && s <= pos) {
                valid_s.push_back(s);
            }
        }
        if (valid_s.empty()) continue;

        /* Dequantize selected KV entries once across all 96 query heads! */
        std::vector<float> sel_ckv(valid_s.size() * R_kv);
        std::vector<float> sel_kpe(valid_s.size() * D_pe);
        for (size_t idx = 0u; idx < valid_s.size(); ++idx) {
            dequant_mla_entry(
                mla_kv_cache[valid_s[idx]],
                sel_ckv.data() + idx * R_kv,
                sel_kpe.data() + idx * D_pe);
        }

        for (uint32_t h = 0u; h < Nh; ++h) {
            const float* q_h    = q_full.data() + (static_cast<size_t>(q) * Nh + h) * D_qk;
            const float* q_nope = q_h;
            const float* q_pe   = q_h + D_nope;

            /* kv_b_proj reshaped [Nh, D_nope + D_v, R_kv]: split W_kc [D_nope, R_kv] & W_vc [D_v, R_kv] */
            const bf16_t* kvb_h = kv_b_proj + static_cast<size_t>(h) * (D_nope + D_v) * R_kv;
            const bf16_t* w_kc  = kvb_h;
            const bf16_t* w_vc  = kvb_h + static_cast<size_t>(D_nope) * R_kv;

            /* Absorb W_kc into q_nope: q_abs_lat[r] = sum_d q_nope[d] * W_kc[d, r] */
            std::fill(q_abs_lat.begin(), q_abs_lat.end(), 0.0f);
            for (uint32_t d = 0u; d < D_nope; ++d) {
                const float qd       = q_nope[d];
                const bf16_t* wkc_dr = w_kc + static_cast<size_t>(d) * R_kv;
                for (uint32_t r = 0u; r < R_kv; ++r) {
                    q_abs_lat[r] += qd * wkc_dr[r].to_float();
                }
            }

            logits.resize(valid_s.size());
            float max_l = -std::numeric_limits<float>::infinity();
            for (size_t idx = 0u; idx < valid_s.size(); ++idx) {
                const float* ck = sel_ckv.data() + idx * R_kv;
                const float* kp = sel_kpe.data() + idx * D_pe;
                float dot = 0.0f;
                for (uint32_t r = 0u; r < R_kv; ++r) dot += q_abs_lat[r] * ck[r];
                for (uint32_t p = 0u; p < D_pe; ++p) dot += q_pe[p] * kp[p];
                const float sc = dot * s_mla;
                logits[idx] = sc;
                if (sc > max_l) max_l = sc;
            }

            float sum_exp = 0.0f;
            for (float& lv : logits) {
                lv = std::exp(lv - max_l);
                sum_exp += lv;
            }
            const float inv_sum = 1.0f / sum_exp;

            std::fill(u_lat.begin(), u_lat.end(), 0.0f);
            for (size_t idx = 0u; idx < valid_s.size(); ++idx) {
                const float alpha = logits[idx] * inv_sum;
                const float* ck   = sel_ckv.data() + idx * R_kv;
                for (uint32_t r = 0u; r < R_kv; ++r) {
                    u_lat[r] += alpha * ck[r];
                }
            }

            /* Up-project latent context u_lat [R_kv] through W_vc [D_v, R_kv] */
            float* u_out = u_all.data() + (static_cast<size_t>(q) * Nh + h) * D_v;
            for (uint32_t v = 0u; v < D_v; ++v) {
                const bf16_t* wvc_vr = w_vc + static_cast<size_t>(v) * R_kv;
                float acc = 0.0f;
                for (uint32_t r = 0u; r < R_kv; ++r) {
                    acc += u_lat[r] * wvc_vr[r].to_float();
                }
                u_out[v] = acc;
            }
        }
    }

    /* 4. Full-rank sigmoid output gate (g_proj) & o_proj */
    std::vector<bf16_t> u_gated_bf16(u_all.size());
    if (cfg.mla_use_output_gate != 0u && g_proj != nullptr) {
        std::vector<float> g_raw(static_cast<size_t>(num_queries) * O_dim);
        gemm_bf16_f32(h_in, g_proj, g_raw.data(), num_queries, O_dim, H);
        for (size_t i = 0u; i < u_all.size(); ++i) {
            const float sig_g = 1.0f / (1.0f + std::exp(-g_raw[i]));
            u_gated_bf16[i]   = bf16_t::from_float(u_all[i] * sig_g);
        }
    } else {
        for (size_t i = 0u; i < u_all.size(); ++i) {
            u_gated_bf16[i] = bf16_t::from_float(u_all[i]);
        }
    }

    std::vector<float> out_f32(static_cast<size_t>(num_queries) * H);
    tp_output_projection_f32(u_gated_bf16.data(), o_proj, out_f32.data(), num_queries, H, O_dim, false);
    for (size_t i = 0u; i < out_f32.size(); ++i) {
        out_attn_bf16[i] = bf16_t::from_float(out_f32[i]);
    }
}

/* ============================================================================
 * 6. Latent MoE Router (noaux_tc Unbiased Renorm) & Dense / Latent MoE FFN
 * ============================================================================ */

void moe_router_noaux_tc_ref(
    const bf16_t* h_in,
    const bf16_t* gate_weight,
    const float* e_score_corr_bias,
    RouterTopKSelection* out_sel,
    uint32_t num_tokens,
    const S16ModelConfig& cfg) noexcept
{
#if defined(__clang__)
#pragma clang fp contract(off)
#endif
    if (!h_in || !gate_weight || !out_sel || num_tokens == 0u) return;

    const uint32_t H = cfg.hidden_size;
    const uint32_t E = cfg.num_experts;
    const uint32_t K = std::min<uint32_t>(
        std::min<uint32_t>(cfg.num_experts_per_token, E),
        S16_K31_NUM_EXPERTS_PER_TOKEN);

    std::vector<float> logits(static_cast<size_t>(num_tokens) * E);
    gemm_bf16_f32(h_in, gate_weight, logits.data(), num_tokens, E, H);

    struct ExpertCand {
        float    biased_score;
        float    unbiased_prob;
        uint16_t expert_id;
    };
    std::vector<ExpertCand> cands(E);

    for (uint32_t t = 0u; t < num_tokens; ++t) {
        RouterTopKSelection& sel = out_sel[t];
        for (uint32_t k = 0u; k < S16_K31_NUM_EXPERTS_PER_TOKEN; ++k) {
            sel.expert_ids[k] = 0u;
            sel.weights[k]    = 0.0f;
        }
        if (K == 0u) continue;

        const float* row = logits.data() + static_cast<size_t>(t) * E;
        for (uint32_t e = 0u; e < E; ++e) {
            const float p    = 1.0f / (1.0f + std::exp(-row[e]));
            const float bias = e_score_corr_bias ? e_score_corr_bias[e] : 0.0f;
            cands[e]         = ExpertCand{p + bias, p, static_cast<uint16_t>(e)};
        }

        /* Select Top-K by descending (p + e_score_correction_bias), ascending expert_id tie-break */
        std::partial_sort(
            cands.begin(),
            cands.begin() + K,
            cands.end(),
            [](const ExpertCand& a, const ExpertCand& b) noexcept {
                if (a.biased_score != b.biased_score) return a.biased_score > b.biased_score;
                return a.expert_id < b.expert_id;
            });

        /* Sort selected Top-K ascending by expert_id for 0-ULP canonical combine order! */
        std::sort(
            cands.begin(),
            cands.begin() + K,
            [](const ExpertCand& a, const ExpertCand& b) noexcept {
                return a.expert_id < b.expert_id;
            });

        /* Gather UNBIASED sigmoid probabilities p_e and renormalize! */
        float sum_unbiased = 0.0f;
        for (uint32_t k = 0u; k < K; ++k) {
            sum_unbiased += cands[k].unbiased_prob;
        }
        const float denom = (cfg.moe_renormalize != 0u)
                                ? (sum_unbiased + S16_K31_MOE_RENORM_EPS)
                                : 1.0f;
        const float scale = cfg.routed_scaling_factor / denom;

        for (uint32_t k = 0u; k < K; ++k) {
            sel.expert_ids[k] = cands[k].expert_id;
            sel.weights[k]    = cands[k].unbiased_prob * scale;
        }
    }
}

static std::vector<bf16_t> dense_situ_activation(
    const bf16_t* h_in, const bf16_t* gate_proj, const bf16_t* up_proj,
    uint32_t num_tokens, uint32_t hidden_size, uint32_t intermediate_size,
    float situ_beta, float situ_linear_beta)
{
    const size_t ti = static_cast<size_t>(num_tokens) * intermediate_size;
    std::vector<float> gate_f32(ti);
    std::vector<float> up_f32(ti);
    gemm_bf16_f32(h_in, gate_proj, gate_f32.data(), num_tokens, intermediate_size, hidden_size);
    gemm_bf16_f32(h_in, up_proj, up_f32.data(), num_tokens, intermediate_size, hidden_size);

    std::vector<bf16_t> gate_bf16(ti), up_bf16(ti), act_bf16(ti);
    for (size_t i = 0u; i < ti; ++i) {
        gate_bf16[i] = bf16_t::from_float(gate_f32[i]);
        up_bf16[i]   = bf16_t::from_float(up_f32[i]);
    }
    situ_and_mul_bf16(gate_bf16.data(), up_bf16.data(), act_bf16.data(), ti, situ_beta, situ_linear_beta);
    return act_bf16;
}

void dense_situ_mlp_forward_ref(
    const bf16_t* h_in,
    const bf16_t* gate_proj,
    const bf16_t* up_proj,
    const bf16_t* down_proj,
    bf16_t* out_ffn_bf16,
    uint32_t num_tokens,
    uint32_t hidden_size,
    uint32_t intermediate_size,
    float situ_beta,
    float situ_linear_beta) noexcept
{
    if (!h_in || !gate_proj || !up_proj || !down_proj || !out_ffn_bf16 || num_tokens == 0u) {
        return;
    }
    const auto act_bf16 = dense_situ_activation(h_in, gate_proj, up_proj, num_tokens, hidden_size,
                                                intermediate_size, situ_beta, situ_linear_beta);
    std::vector<float> out_f32(static_cast<size_t>(num_tokens) * hidden_size);
    tp_output_projection_f32(act_bf16.data(), down_proj, out_f32.data(),
                             num_tokens, hidden_size, intermediate_size, false);
    for (size_t i = 0u; i < out_f32.size(); ++i) {
        out_ffn_bf16[i] = bf16_t::from_float(out_f32[i]);
    }
}

void latent_moe_forward_ref(
    const bf16_t* h_in,
    const bf16_t* gate_weight,
    const float* e_score_corr_bias,
    const bf16_t* routed_down_proj,
    const bf16_t* routed_norm_weight,
    const bf16_t* routed_up_proj,
    const RoutedExpertWeightsView* experts,
    const bf16_t* shared_gate_proj,
    const bf16_t* shared_up_proj,
    const bf16_t* shared_down_proj,
    bf16_t* out_ffn_bf16,
    uint32_t num_tokens,
    const S16ModelConfig& cfg,
    RouterTopKSelection* out_selections) noexcept
{
#if defined(__clang__)
#pragma clang fp contract(off)
#endif
    if (!h_in || !gate_weight || !routed_down_proj || !routed_up_proj || !experts ||
        !shared_gate_proj || !shared_up_proj || !shared_down_proj || !out_ffn_bf16 || num_tokens == 0u) {
        return;
    }

    const uint32_t H     = cfg.hidden_size;
    const uint32_t H_lat = cfg.routed_expert_hidden_size;
    const uint32_t I_moe = cfg.moe_intermediate_size;
    const uint32_t I_sh  = cfg.shared_intermediate_size;
    const uint32_t K_top = std::min<uint32_t>(cfg.num_experts_per_token, S16_K31_NUM_EXPERTS_PER_TOKEN);

    /* 1. Router selection (FP32 sigmoid + noaux_tc bias, unbiased renorm, sorted ascending expert_id) */
    std::vector<RouterTopKSelection> local_sels;
    RouterTopKSelection* sels = out_selections;
    if (!sels) {
        local_sels.resize(num_tokens);
        sels = local_sels.data();
    }
    moe_router_noaux_tc_ref(h_in, gate_weight, e_score_corr_bias, sels, num_tokens, cfg);

    /* 2. Latent down-projection: 7168 -> 3584 */
    std::vector<float> z_in_f32(static_cast<size_t>(num_tokens) * H_lat);
    gemm_bf16_f32(h_in, routed_down_proj, z_in_f32.data(), num_tokens, H_lat, H);
    std::vector<bf16_t> z_in_bf16(z_in_f32.size());
    for (size_t i = 0u; i < z_in_f32.size(); ++i) {
        z_in_bf16[i] = bf16_t::from_float(z_in_f32[i]);
    }

    /* 3. Routed MXFP8 x MXFP4 experts in 3584-D latent space (canonical ascending expert_id FP32 sum!) */
    std::vector<float> z_routed_f32(static_cast<size_t>(num_tokens) * H_lat, 0.0f);
    std::vector<float> g1_f32(I_moe), u3_f32(I_moe), w2_f32(H_lat);
    std::vector<bf16_t> g1_bf16(I_moe), u3_bf16(I_moe), act_bf16(I_moe);

    for (uint32_t t = 0u; t < num_tokens; ++t) {
        const bf16_t* zt   = z_in_bf16.data() + static_cast<size_t>(t) * H_lat;
        float* z_acc       = z_routed_f32.data() + static_cast<size_t>(t) * H_lat;
        const auto& sel_t  = sels[t];

        for (uint32_t k = 0u; k < K_top; ++k) {
            const uint16_t eid = sel_t.expert_ids[k];
            const float wt     = sel_t.weights[k];
            if (eid >= cfg.num_experts || wt == 0.0f) continue;

            const RoutedExpertWeightsView& ew = experts[eid];
            gemm_mxfp8_mxfp4_f32(zt, ew.w1_packed, ew.w1_scales, g1_f32.data(), 1u, I_moe, H_lat);
            gemm_mxfp8_mxfp4_f32(zt, ew.w3_packed, ew.w3_scales, u3_f32.data(), 1u, I_moe, H_lat);

            for (uint32_t i = 0u; i < I_moe; ++i) {
                g1_bf16[i] = bf16_t::from_float(g1_f32[i]);
                u3_bf16[i] = bf16_t::from_float(u3_f32[i]);
            }
            situ_and_mul_bf16(
                g1_bf16.data(), u3_bf16.data(), act_bf16.data(),
                I_moe, cfg.situ_beta, cfg.situ_linear_beta);

            gemm_mxfp8_mxfp4_f32(act_bf16.data(), ew.w2_packed, ew.w2_scales, w2_f32.data(), 1u, H_lat, I_moe);

            /* Accumulate weighted BF16 expert outputs in FP32 BEFORE routed_expert_norm! */
            for (uint32_t d = 0u; d < H_lat; ++d) {
                const float exp_out = bf16_t::from_float(w2_f32[d]).to_float();
                z_acc[d] += wt * exp_out;
            }
        }
    }

    /* 4. Latent RMSNorm (routed_expert_norm, AFTER full reduction!) & Latent Up-Proj (3584 -> 7168) */
    std::vector<bf16_t> z_norm_bf16(z_routed_f32.size());
    for (size_t i = 0u; i < z_routed_f32.size(); ++i) {
        z_norm_bf16[i] = bf16_t::from_float(z_routed_f32[i]);
    }
    if (cfg.latent_moe_use_norm != 0u && routed_norm_weight != nullptr) {
        rmsnorm_bf16(
            z_norm_bf16.data(), routed_norm_weight, z_norm_bf16.data(),
            num_tokens, H_lat, cfg.rms_norm_eps);
    }

    /* 5. Accumulate the routed and shared projections in FP32 on each
     * logical shard. Round once after their common TP reduction. */
    const auto shared_act = dense_situ_activation(h_in, shared_gate_proj, shared_up_proj,
                                                 num_tokens, H, I_sh, cfg.situ_beta, cfg.situ_linear_beta);
    std::vector<float> y_f32(static_cast<size_t>(num_tokens) * H);
    tp_output_projection_f32(z_norm_bf16.data(), routed_up_proj, y_f32.data(),
                             num_tokens, H, H_lat, false, shared_act.data(), shared_down_proj, I_sh);
    for (size_t i = 0u; i < y_f32.size(); ++i) {
        out_ffn_bf16[i] = bf16_t::from_float(y_f32[i]);
    }
}

} // namespace s16::cpu_ref
