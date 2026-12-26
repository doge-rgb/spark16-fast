#include "s16_pack_loader.hpp"
#include "s16_rdma.hpp"

#include <algorithm>
#include <cmath>
#include <cstddef>
#include <cstdint>
#include <cstring>
#include <limits>
#include <utility>
#include <vector>

namespace s16::cpu_ref {

/* ============================================================================
 * 1. Norms & SiTU(4.0, 25.0) SoftCap-GLU Activation
 * ============================================================================ */

void rmsnorm_f32(
    const float* x,
    const bf16_t* weight,
    float* out,
    uint32_t rows,
    uint32_t dim,
    float eps) noexcept
{
#if defined(__clang__)
#pragma clang fp contract(off)
#endif
    if (!x || !out || rows == 0u || dim == 0u) return;
    const float inv_dim = 1.0f / static_cast<float>(dim);
    for (uint32_t r = 0u; r < rows; ++r) {
        const float* xr = x + static_cast<size_t>(r) * dim;
        float* orow     = out + static_cast<size_t>(r) * dim;
        float sum_sq    = 0.0f;
        for (uint32_t i = 0u; i < dim; ++i) {
            sum_sq += xr[i] * xr[i];
        }
        const float inv_rms = 1.0f / std::sqrt(sum_sq * inv_dim + eps);
        if (weight) {
            for (uint32_t i = 0u; i < dim; ++i) {
                orow[i] = (xr[i] * inv_rms) * weight[i].to_float();
            }
        } else {
            for (uint32_t i = 0u; i < dim; ++i) {
                orow[i] = xr[i] * inv_rms;
            }
        }
    }
}

void rmsnorm_bf16(
    const bf16_t* x,
    const bf16_t* weight,
    bf16_t* out,
    uint32_t rows,
    uint32_t dim,
    float eps) noexcept
{
#if defined(__clang__)
#pragma clang fp contract(off)
#endif
    if (!x || !out || rows == 0u || dim == 0u) return;
    const float inv_dim = 1.0f / static_cast<float>(dim);
    for (uint32_t r = 0u; r < rows; ++r) {
        const bf16_t* xr = x + static_cast<size_t>(r) * dim;
        bf16_t* orow     = out + static_cast<size_t>(r) * dim;
        float sum_sq     = 0.0f;
        for (uint32_t i = 0u; i < dim; ++i) {
            const float v = xr[i].to_float();
            sum_sq += v * v;
        }
        const float inv_rms = 1.0f / std::sqrt(sum_sq * inv_dim + eps);
        if (weight) {
            for (uint32_t i = 0u; i < dim; ++i) {
                const float v = xr[i].to_float();
                orow[i] = bf16_t::from_float((v * inv_rms) * weight[i].to_float());
            }
        } else {
            for (uint32_t i = 0u; i < dim; ++i) {
                const float v = xr[i].to_float();
                orow[i] = bf16_t::from_float(v * inv_rms);
            }
        }
    }
}

void layernorm_f32(
    const float* x,
    const float* gamma,
    const float* beta,
    float* out,
    uint32_t rows,
    uint32_t dim,
    float eps) noexcept
{
#if defined(__clang__)
#pragma clang fp contract(off)
#endif
    if (!x || !out || rows == 0u || dim == 0u) return;
    const float inv_dim = 1.0f / static_cast<float>(dim);
    for (uint32_t r = 0u; r < rows; ++r) {
        const float* xr = x + static_cast<size_t>(r) * dim;
        float* orow     = out + static_cast<size_t>(r) * dim;
        float sum       = 0.0f;
        for (uint32_t i = 0u; i < dim; ++i) {
            sum += xr[i];
        }
        const float mean = sum * inv_dim;
        float var_sum    = 0.0f;
        for (uint32_t i = 0u; i < dim; ++i) {
            const float d = xr[i] - mean;
            var_sum += d * d;
        }
        const float inv_std = 1.0f / std::sqrt(var_sum * inv_dim + eps);
        for (uint32_t i = 0u; i < dim; ++i) {
            const float normed = (xr[i] - mean) * inv_std;
            const float g      = gamma ? gamma[i] : 1.0f;
            const float b      = beta ? beta[i] : 0.0f;
            orow[i]            = normed * g + b;
        }
    }
}

void l2_norm_heads_f32(
    const float* x,
    float* out,
    uint32_t rows,
    uint32_t num_heads,
    uint32_t head_dim,
    float eps) noexcept
{
#if defined(__clang__)
#pragma clang fp contract(off)
#endif
    if (!x || !out || rows == 0u || num_heads == 0u || head_dim == 0u) return;
    const size_t total_heads = static_cast<size_t>(rows) * num_heads;
    for (size_t rh = 0u; rh < total_heads; ++rh) {
        const float* vh = x + rh * head_dim;
        float* oh       = out + rh * head_dim;
        float sum_sq    = 0.0f;
        for (uint32_t d = 0u; d < head_dim; ++d) {
            sum_sq += vh[d] * vh[d];
        }
        const float inv_norm = 1.0f / std::sqrt(sum_sq + eps);
        for (uint32_t d = 0u; d < head_dim; ++d) {
            oh[d] = vh[d] * inv_norm;
        }
    }
}

void situ_and_mul_bf16(
    const bf16_t* gate,
    const bf16_t* up,
    bf16_t* out,
    size_t num_elems,
    float beta,
    float linear_beta) noexcept
{
    if (!gate || !up || !out) return;
    for (size_t i = 0u; i < num_elems; ++i) {
        out[i] = bf16_t::from_float(
            situ_scalar_f32(gate[i].to_float(), up[i].to_float(), beta, linear_beta));
    }
}

/* ============================================================================
 * 2. Attention Residual Stream (AttnResidual, Mix-BEFORE-Snapshot Order!)
 * ============================================================================ */

void attn_residual_init_l0_bf16(
    const bf16_t* x_embed,
    const bf16_t* input_ln_weight,
    bf16_t* out_running_prefix_p,
    bf16_t* out_bank,
    uint32_t& out_nvb,
    bf16_t* out_h_attn0,
    uint32_t num_tokens,
    uint32_t hidden_size,
    uint32_t max_blocks,
    float eps) noexcept
{
    if (!x_embed || !out_running_prefix_p || !out_bank || !out_h_attn0) return;
    if (num_tokens == 0u || hidden_size == 0u || max_blocks == 0u) {
        out_nvb = 0u;
        return;
    }
    const size_t row_bytes = static_cast<size_t>(hidden_size) * sizeof(bf16_t);
    // The embedding lives in slot zero. The first block starts with an empty prefix.
    std::fill_n(out_running_prefix_p, static_cast<size_t>(num_tokens) * hidden_size, bf16_t::from_bits(0u));

    /* Write slot 0 of bank [T, max_blocks, H] */
    for (uint32_t t = 0u; t < num_tokens; ++t) {
        bf16_t* dst_slot0 = out_bank + (static_cast<size_t>(t) * max_blocks) * hidden_size;
        const bf16_t* src = x_embed + static_cast<size_t>(t) * hidden_size;
        std::memcpy(dst_slot0, src, row_bytes);
    }
    out_nvb = 1u;

    rmsnorm_bf16(x_embed, input_ln_weight, out_h_attn0, num_tokens, hidden_size, eps);
}

void attn_residual_aggregate_bf16(
    const bf16_t* prev_sublayer_out,
    bf16_t* inout_running_prefix_p,
    bf16_t* inout_bank,
    uint32_t& inout_nvb,
    bool write_bank_snapshot_after_mix,
    const bf16_t* res_norm_weight,
    const bf16_t* res_proj_weight,
    const bf16_t* out_ln_weight,
    bf16_t* out_unnormed_mixture_m,
    bf16_t* out_normed_h_in,
    uint32_t num_tokens,
    uint32_t hidden_size,
    uint32_t max_blocks,
    float eps) noexcept
{
#if defined(__clang__)
#pragma clang fp contract(off)
#endif
    if (!inout_running_prefix_p || !inout_bank || !res_norm_weight || !res_proj_weight || !out_normed_h_in) {
        return;
    }
    if (num_tokens == 0u || hidden_size == 0u || max_blocks == 0u) return;

    /* 1. Fold previous sublayer output y_prev into running prefix p: p <- bf16(p + y_prev) */
    if (prev_sublayer_out) {
        const size_t total = static_cast<size_t>(num_tokens) * hidden_size;
        for (size_t i = 0u; i < total; ++i) {
            inout_running_prefix_p[i] = bf16_t::from_float(
                inout_running_prefix_p[i].to_float() + prev_sublayer_out[i].to_float());
        }
    }

    /* 2. Precompute fused FP32 scoring vector c = float(res_norm) * float(res_proj) */
    std::vector<float> score_c(hidden_size);
    for (uint32_t i = 0u; i < hidden_size; ++i) {
        score_c[i] = res_norm_weight[i].to_float() * res_proj_weight[i].to_float();
    }

    const uint32_t nvb     = std::min<uint32_t>(inout_nvb, max_blocks);
    const uint32_t R       = nvb + 1u; /* nvb frozen snapshots + 1 running prefix p */
    const float inv_h      = 1.0f / static_cast<float>(hidden_size);
    std::vector<float> scores(R);
    std::vector<float> alphas(R);
    std::vector<bf16_t> mix_row(hidden_size);

    for (uint32_t t = 0u; t < num_tokens; ++t) {
        const bf16_t* bank_t = inout_bank + (static_cast<size_t>(t) * max_blocks) * hidden_size;
        const bf16_t* p_t    = inout_running_prefix_p + static_cast<size_t>(t) * hidden_size;

        float max_s = -std::numeric_limits<float>::infinity();
        for (uint32_t r = 0u; r < R; ++r) {
            const bf16_t* vr = (r < nvb) ? (bank_t + static_cast<size_t>(r) * hidden_size) : p_t;
            float dot = 0.0f;
            float sq  = 0.0f;
            for (uint32_t i = 0u; i < hidden_size; ++i) {
                const float v = vr[i].to_float();
                dot += v * score_c[i];
                sq  += v * v;
            }
            const float s = dot / std::sqrt(sq * inv_h + eps);
            scores[r] = s;
            if (s > max_s) max_s = s;
        }

        float sum_exp = 0.0f;
        for (uint32_t r = 0u; r < R; ++r) {
            alphas[r] = std::exp(scores[r] - max_s);
            sum_exp += alphas[r];
        }
        const float inv_sum = 1.0f / sum_exp;
        for (uint32_t r = 0u; r < R; ++r) {
            alphas[r] *= inv_sum;
        }

        for (uint32_t i = 0u; i < hidden_size; ++i) {
            float acc = 0.0f;
            for (uint32_t r = 0u; r < nvb; ++r) {
                acc += alphas[r] * bank_t[static_cast<size_t>(r) * hidden_size + i].to_float();
            }
            acc += alphas[nvb] * p_t[i].to_float();
            mix_row[i] = bf16_t::from_float(acc);
        }

        if (out_unnormed_mixture_m) {
            std::memcpy(
                out_unnormed_mixture_m + static_cast<size_t>(t) * hidden_size,
                mix_row.data(),
                static_cast<size_t>(hidden_size) * sizeof(bf16_t));
        }

        rmsnorm_bf16(
            mix_row.data(),
            out_ln_weight,
            out_normed_h_in + static_cast<size_t>(t) * hidden_size,
            1u,
            hidden_size,
            eps);
    }

    /* 3. CRITICAL: Snapshot un-mixed running prefix p into bank[:, nvb, :] AFTER mixing! */
    if (write_bank_snapshot_after_mix && nvb < max_blocks) {
        const size_t row_bytes = static_cast<size_t>(hidden_size) * sizeof(bf16_t);
        for (uint32_t t = 0u; t < num_tokens; ++t) {
            bf16_t* dst =
                inout_bank + (static_cast<size_t>(t) * max_blocks + nvb) * hidden_size;
            bf16_t* src = inout_running_prefix_p + static_cast<size_t>(t) * hidden_size;
            std::memcpy(dst, src, row_bytes);
            std::fill_n(src, hidden_size, bf16_t::from_bits(0u));
        }
        inout_nvb = nvb + 1u;
    }
}

/* ============================================================================
 * 3. BF16 & Block-Scaled MXFP8 x MXFP4 Reference GEMMs (sm_121a m16n8k32)
 * ============================================================================ */

void gemm_bf16_f32(
    const bf16_t* a_row_major,
    const bf16_t* b_row_major,
    float* c_out_f32,
    uint32_t M,
    uint32_t N,
    uint32_t K) noexcept
{
#if defined(__clang__)
#pragma clang fp contract(off)
#endif
    if (!c_out_f32 || M == 0u || N == 0u) return;
    if (!a_row_major || !b_row_major || K == 0u) {
        std::memset(c_out_f32, 0, static_cast<size_t>(M) * N * sizeof(float));
        return;
    }

    std::vector<float> a_f32(K);
    for (uint32_t m = 0u; m < M; ++m) {
        const bf16_t* am = a_row_major + static_cast<size_t>(m) * K;
        for (uint32_t k = 0u; k < K; ++k) {
            a_f32[k] = am[k].to_float();
        }
        float* cm = c_out_f32 + static_cast<size_t>(m) * N;
        for (uint32_t n = 0u; n < N; ++n) {
            const bf16_t* bn = b_row_major + static_cast<size_t>(n) * K;
            float acc = 0.0f;
            for (uint32_t k = 0u; k < K; ++k) {
                acc += a_f32[k] * bn[k].to_float();
            }
            cm[n] = acc;
        }
    }
}

void tp_output_projection_f32(
    const bf16_t* a, const bf16_t* weight, float* out,
    uint32_t rows, uint32_t cols, uint32_t width, bool local_shard,
    const bf16_t* shared_a, const bf16_t* shared_weight, uint32_t shared_width) noexcept
{
#if defined(__clang__)
#pragma clang fp contract(off)
#endif
    if (!out || !rows || !cols) return;
    if (!a || !weight || !width || (shared_width && (!shared_a || !shared_weight))) {
        std::fill_n(out, static_cast<size_t>(rows) * cols, 0.0f);
        return;
    }
    // An unpartitioned left fold and an AR16 tree can round to opposite
    // sides of a BF16 midpoint. Use the same K slices for both CPU paths.
    const uint32_t parts = !local_shard && width % 16u == 0u && shared_width % 16u == 0u ? 16u : 1u;
    const uint32_t k = width / parts, sk = shared_width / parts;
    auto dot = [](const bf16_t* x, const bf16_t* w, uint32_t n) {
        float acc = 0.0f;
        for (uint32_t j = 0; j < n; ++j) acc += x[j].to_float() * w[j].to_float();
        return acc;
    };
    for (size_t m = 0; m < rows; ++m) {
        for (size_t n = 0; n < cols; ++n) {
            float partial[16];
            for (uint32_t r = 0; r < parts; ++r) {
                partial[r] = dot(a + m * width + r * k, weight + n * width + r * k, k);
                if (sk) {
                    partial[r] += dot(shared_a + m * shared_width + r * sk,
                                      shared_weight + n * shared_width + r * sk, sk);
                }
            }
            out[m * cols + n] = parts == 16u ? canonical_tree_sum_f32_16(partial) : partial[0];
        }
    }
}

void gemm_mxfp8_mxfp4_f32(
    const bf16_t* act_bf16,
    const mxfp4_e2m1x2_t* wt_packed,
    const ue8m0_t* wt_scales_row_major,
    float* c_out_f32,
    uint32_t M,
    uint32_t N,
    uint32_t K) noexcept
{
#if defined(__clang__)
#pragma clang fp contract(off)
#endif
    if (!c_out_f32 || M == 0u || N == 0u) return;
    if (!act_bf16 || !wt_packed || !wt_scales_row_major || K == 0u) {
        std::memset(c_out_f32, 0, static_cast<size_t>(M) * N * sizeof(float));
        return;
    }

    const uint32_t num_blocks = (K + 31u) / 32u;
    const uint32_t k_packed   = (K + 1u) / 2u;

    std::vector<fp8_e4m3_t> act_q(static_cast<size_t>(num_blocks) * 32u);
    std::vector<ue8m0_t>    act_sc(num_blocks);

    for (uint32_t m = 0u; m < M; ++m) {
        const bf16_t* am = act_bf16 + static_cast<size_t>(m) * K;
        for (uint32_t kb = 0u; kb < num_blocks; ++kb) {
            const uint32_t k0 = kb * 32u;
            if (k0 + 32u <= K) {
                quantize_mxfp8_block32_bf16(am + k0, act_q.data() + kb * 32u, act_sc[kb]);
            } else {
                bf16_t pad_blk[32]{};
                for (uint32_t i = 0u; k0 + i < K; ++i) pad_blk[i] = am[k0 + i];
                quantize_mxfp8_block32_bf16(pad_blk, act_q.data() + kb * 32u, act_sc[kb]);
            }
        }

        float* cm = c_out_f32 + static_cast<size_t>(m) * N;
        for (uint32_t n = 0u; n < N; ++n) {
            const mxfp4_e2m1x2_t* wn = wt_packed + static_cast<size_t>(n) * k_packed;
            const ue8m0_t*        sn = wt_scales_row_major + static_cast<size_t>(n) * num_blocks;
            float acc = 0.0f;
            for (uint32_t kb = 0u; kb < num_blocks; ++kb) {
                if ((kb + 1u) * 16u <= k_packed) {
                    acc += dot_mxfp8_mxfp4_block32(
                        act_q.data() + kb * 32u,
                        act_sc[kb],
                        wn + kb * 16u,
                        sn[kb]);
                } else {
                    mxfp4_e2m1x2_t pad_w[16]{};
                    for (uint32_t j = 0u; kb * 16u + j < k_packed; ++j) {
                        pad_w[j] = wn[kb * 16u + j];
                    }
                    acc += dot_mxfp8_mxfp4_block32(
                        act_q.data() + kb * 32u,
                        act_sc[kb],
                        pad_w,
                        sn[kb]);
                }
            }
            cm[n] = acc;
        }
    }
}

/* ============================================================================
 * 4. Two-Stage 4-Bit Cauchy-Schwarz Certified LM Head (0-ULP Exact Pruning)
 * ============================================================================ */

namespace {

inline float exact_bf16_row_dot_f32(const float* x_f32, const bf16_t* w_row, uint32_t K) noexcept {
#if defined(__clang__)
#pragma clang fp contract(off)
#endif
    float acc = 0.0f;
    for (uint32_t k = 0u; k < K; ++k) {
        acc += x_f32[k] * w_row[k].to_float();
    }
    return acc;
}

inline float mxfp4_row_dot_f32(
    const float* x_f32,
    const mxfp4_e2m1x2_t* w_pk,
    const ue8m0_t* w_sc,
    uint32_t k_blocks) noexcept
{
#if defined(__clang__)
#pragma clang fp contract(off)
#endif
    float total = 0.0f;
    for (uint32_t kb = 0u; kb < k_blocks; ++kb) {
        const float* xb = x_f32 + kb * 32u;
        const mxfp4_e2m1x2_t* wb = w_pk + kb * 16u;
        float blk = 0.0f;
        for (uint32_t j = 0u; j < 16u; ++j) {
            blk += xb[2u * j]     * wb[j].decode_even(1.0f);
            blk += xb[2u * j + 1u] * wb[j].decode_odd(1.0f);
        }
        total += blk * w_sc[kb].to_float();
    }
    return total;
}

} // namespace

void CertifiedLmHead4Bit::build(
    const bf16_t* lm_head_bf16,
    uint32_t vocab_rows,
    uint32_t hidden_size)
{
    lm_head_bf16_ = lm_head_bf16;
    vocab_rows_   = vocab_rows;
    hidden_size_  = hidden_size;
    k_blocks_     = (hidden_size + 31u) / 32u;

    if (!lm_head_bf16 || vocab_rows == 0u || hidden_size == 0u) {
        return;
    }

    const size_t pk_per_row = static_cast<size_t>(k_blocks_) * 16u;
    coarse_packed_.assign(static_cast<size_t>(vocab_rows) * pk_per_row, mxfp4_e2m1x2_t{0u});
    coarse_scales_.assign(static_cast<size_t>(vocab_rows) * k_blocks_, ue8m0_t{0u});
    coarse_res_l2_.assign(vocab_rows, 0.0f);

    resid_packed_.assign(static_cast<size_t>(vocab_rows) * pk_per_row, mxfp4_e2m1x2_t{0u});
    resid_scales_.assign(static_cast<size_t>(vocab_rows) * k_blocks_, ue8m0_t{0u});
    resid_res_l2_.assign(vocab_rows, 0.0f);

    /* Sound FP32 rounding margin: accounts for <= K * eps_f32 dot accumulation difference */
    const double fp_guard = 1.0 + static_cast<double>(hidden_size + 32u) * 1.19209290e-7;

    std::vector<float> w_padded(static_cast<size_t>(k_blocks_) * 32u, 0.0f);
    std::vector<float> r1_padded(static_cast<size_t>(k_blocks_) * 32u, 0.0f);
    float deq_blk[32]{};

    for (uint32_t v = 0u; v < vocab_rows; ++v) {
        std::fill(w_padded.begin(), w_padded.end(), 0.0f);
        const bf16_t* w_row = lm_head_bf16 + static_cast<size_t>(v) * hidden_size;
        double w_norm_sq = 0.0;
        for (uint32_t k = 0u; k < hidden_size; ++k) {
            const float wf = w_row[k].to_float();
            w_padded[k] = wf;
            w_norm_sq += static_cast<double>(wf) * static_cast<double>(wf);
        }
        const double w_norm = std::sqrt(w_norm_sq);

        mxfp4_e2m1x2_t* c_pk = coarse_packed_.data() + static_cast<size_t>(v) * pk_per_row;
        ue8m0_t*        c_sc = coarse_scales_.data() + static_cast<size_t>(v) * k_blocks_;
        mxfp4_e2m1x2_t* r_pk = resid_packed_.data()  + static_cast<size_t>(v) * pk_per_row;
        ue8m0_t*        r_sc = resid_scales_.data()  + static_cast<size_t>(v) * k_blocks_;

        double r1_sq = 0.0;
        for (uint32_t kb = 0u; kb < k_blocks_; ++kb) {
            quantize_mxfp4_block32(w_padded.data() + kb * 32u, c_pk + kb * 16u, c_sc[kb]);
            dequantize_mxfp4_block32(c_pk + kb * 16u, c_sc[kb], deq_blk);
            for (uint32_t i = 0u; i < 32u; ++i) {
                const float err1 = w_padded[kb * 32u + i] - deq_blk[i];
                r1_padded[kb * 32u + i] = err1;
                r1_sq += static_cast<double>(err1) * static_cast<double>(err1);
            }
        }

        double r2_sq = 0.0;
        for (uint32_t kb = 0u; kb < k_blocks_; ++kb) {
            quantize_mxfp4_block32(r1_padded.data() + kb * 32u, r_pk + kb * 16u, r_sc[kb]);
            dequantize_mxfp4_block32(r_pk + kb * 16u, r_sc[kb], deq_blk);
            for (uint32_t i = 0u; i < 32u; ++i) {
                const float err2 = r1_padded[kb * 32u + i] - deq_blk[i];
                r2_sq += static_cast<double>(err2) * static_cast<double>(err2);
            }
        }

        /* Upward-guarded Cauchy-Schwarz residual radii + IEEE roundoff cushion:
         * |<x, w> - (<x, w1>)| <= ||x||_2 * ||w - w1||_2 + K * eps * ||x||_2 * ||w||_2 */
        const double eps_term = static_cast<double>(hidden_size + 16u) * 1.19209290e-7 * w_norm;
        coarse_res_l2_[v] = static_cast<float>(
            std::nextafter(std::sqrt(r1_sq) * fp_guard + eps_term, std::numeric_limits<double>::infinity()));
        resid_res_l2_[v] = static_cast<float>(
            std::nextafter(std::sqrt(r2_sq) * fp_guard + 2.0 * eps_term, std::numeric_limits<double>::infinity()));
    }
}

void CertifiedLmHead4Bit::query_exact_topk(
    const bf16_t* hidden_bf16,
    uint32_t top_k,
    int32_t* out_token_ids,
    float* out_logits_f32,
    CertifiedLmHeadStats* out_stats) const
{
    if (!hidden_bf16 || !out_token_ids || !out_logits_f32 || top_k == 0u || vocab_rows_ == 0u) {
        return;
    }
    const uint32_t K_top = std::min<uint32_t>(top_k, vocab_rows_);
    const size_t pk_per_row = static_cast<size_t>(k_blocks_) * 16u;

    std::vector<float> x_padded(static_cast<size_t>(k_blocks_) * 32u, 0.0f);
    double x_sq = 0.0;
    for (uint32_t i = 0u; i < hidden_size_; ++i) {
        const float xf = hidden_bf16[i].to_float();
        x_padded[i] = xf;
        x_sq += static_cast<double>(xf) * static_cast<double>(xf);
    }
    const float x_norm = static_cast<float>(
        std::nextafter(std::sqrt(x_sq), std::numeric_limits<double>::infinity()));

    /* Maintain top-K exact BF16 leaderboard: descending score, ascending token_id */
    auto better = [](const std::pair<float, int32_t>& a, const std::pair<float, int32_t>& b) noexcept {
        if (a.first != b.first) return a.first > b.first;
        return a.second < b.second;
    };

    std::vector<bool> exact_done(vocab_rows_, false);
    std::vector<std::pair<float, int32_t>> top_exact;
    top_exact.reserve(K_top + 1u);
    uint32_t exact_evals = 0u;

    auto eval_exact_and_consider = [&](uint32_t v) {
        if (exact_done[v]) return;
        exact_done[v] = true;
        ++exact_evals;
        const float score = exact_bf16_row_dot_f32(
            x_padded.data(),
            lm_head_bf16_ + static_cast<size_t>(v) * hidden_size_,
            hidden_size_);
        const std::pair<float, int32_t> cand{score, static_cast<int32_t>(v)};
        if (top_exact.size() < K_top) {
            top_exact.push_back(cand);
            std::sort(top_exact.begin(), top_exact.end(), better);
        } else if (better(cand, top_exact.back())) {
            top_exact.back() = cand;
            std::sort(top_exact.begin(), top_exact.end(), better);
        }
    };

    /* Stage 1: Coarse 4-bit scan across all vocab_rows_ + top-(K_top + 8) seed selection */
    const uint32_t num_seeds = std::min<uint32_t>(vocab_rows_, std::max<uint32_t>(8u, K_top + 8u));
    std::vector<float> y1_scores(vocab_rows_);
    std::vector<float> ub1_scores(vocab_rows_);
    std::vector<uint32_t> seed_ids(vocab_rows_);
    for (uint32_t v = 0u; v < vocab_rows_; ++v) {
        const float y1 = mxfp4_row_dot_f32(
            x_padded.data(),
            coarse_packed_.data() + static_cast<size_t>(v) * pk_per_row,
            coarse_scales_.data() + static_cast<size_t>(v) * k_blocks_,
            k_blocks_);
        y1_scores[v]  = y1;
        ub1_scores[v] = y1 + x_norm * coarse_res_l2_[v];
        seed_ids[v]   = v;
    }

    std::partial_sort(
        seed_ids.begin(),
        seed_ids.begin() + num_seeds,
        seed_ids.end(),
        [&](uint32_t a, uint32_t b) {
            if (y1_scores[a] != y1_scores[b]) return y1_scores[a] > y1_scores[b];
            return a < b;
        });

    for (uint32_t s = 0u; s < num_seeds; ++s) {
        eval_exact_and_consider(seed_ids[s]);
    }
    float threshold = top_exact.back().first;

    /* Filter Stage 1: keep only non-evaluated rows whose certified upper bound >= threshold */
    std::vector<uint32_t> stage1_surv;
    for (uint32_t v = 0u; v < vocab_rows_; ++v) {
        if (exact_done[v]) continue;
        if (ub1_scores[v] > threshold ||
            (ub1_scores[v] == threshold && static_cast<int32_t>(v) < top_exact.back().second)) {
            stage1_surv.push_back(v);
        }
    }

    /* Stage 2: Residual 4-bit plane refinement ONLY on Stage-1 survivors */
    struct Stage2Cand {
        uint32_t v;
        float    y2;
        float    ub2;
    };
    std::vector<Stage2Cand> stage2_cands;
    stage2_cands.reserve(stage1_surv.size());
    for (uint32_t v : stage1_surv) {
        const float dy = mxfp4_row_dot_f32(
            x_padded.data(),
            resid_packed_.data() + static_cast<size_t>(v) * pk_per_row,
            resid_scales_.data() + static_cast<size_t>(v) * k_blocks_,
            k_blocks_);
        const float y2  = y1_scores[v] + dy;
        const float ub2 = y2 + x_norm * resid_res_l2_[v];
        if (ub2 > threshold ||
            (ub2 == threshold && static_cast<int32_t>(v) < top_exact.back().second)) {
            stage2_cands.push_back(Stage2Cand{v, y2, ub2});
        }
    }

    /* Sort Stage-2 survivors descending by y2 so tightening threshold prunes remaining tail */
    std::sort(
        stage2_cands.begin(),
        stage2_cands.end(),
        [](const Stage2Cand& a, const Stage2Cand& b) {
            if (a.y2 != b.y2) return a.y2 > b.y2;
            return a.v < b.v;
        });

    uint32_t stage2_surv_count = 0u;
    for (const auto& c : stage2_cands) {
        threshold = top_exact.back().first;
        if (c.ub2 > threshold ||
            (c.ub2 == threshold && static_cast<int32_t>(c.v) < top_exact.back().second)) {
            ++stage2_surv_count;
            eval_exact_and_consider(c.v);
        }
    }

    for (uint32_t k = 0u; k < K_top; ++k) {
        out_logits_f32[k] = top_exact[k].first;
        out_token_ids[k]  = top_exact[k].second;
    }

    if (out_stats) {
        out_stats->vocab_rows        = vocab_rows_;
        out_stats->stage1_survivors  = static_cast<uint32_t>(stage1_surv.size());
        out_stats->stage2_survivors  = stage2_surv_count;
        out_stats->exact_bf16_evals  = exact_evals;
        out_stats->pruned_fraction   =
            (vocab_rows_ > 0u)
                ? (1.0f - static_cast<float>(exact_evals) / static_cast<float>(vocab_rows_))
                : 0.0f;
    }
}

int32_t CertifiedLmHead4Bit::query_exact_argmax(
    const bf16_t* hidden_bf16,
    float* out_best_logit,
    CertifiedLmHeadStats* out_stats) const
{
    int32_t best_id = 0;
    float best_val  = -std::numeric_limits<float>::infinity();
    query_exact_topk(hidden_bf16, 1u, &best_id, &best_val, out_stats);
    if (out_best_logit) *out_best_logit = best_val;
    return best_id;
}

} // namespace s16::cpu_ref
