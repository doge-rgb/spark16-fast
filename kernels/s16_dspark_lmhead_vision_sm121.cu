#include "s16_kernels.cuh"
#include "s16_sampling.hpp"

#if S16_CUDA_DEVICE_COMPILATION

namespace s16::kernels {

static_assert(sizeof(CertifiedLmHeadSmem)      <= 101376, "GB10 sm_121a 99 KiB SMEM limit");
static_assert(sizeof(DsparkSwaGqaSmem)         <= 101376, "GB10 sm_121a 99 KiB SMEM limit");
static_assert(sizeof(MoonVit2dRopeAttnSmem)    <= 101376, "GB10 sm_121a 99 KiB SMEM limit");
static_assert(sizeof(ShardedGumbelMaxSmem)     <= 101376, "GB10 sm_121a 99 KiB SMEM limit");
static_assert(sizeof(ShardedNucleusVerifySmem) <= 101376, "GB10 sm_121a 99 KiB SMEM limit");

/* ============================================================================
 * 1. 2-Stage 4-Bit Cauchy-Schwarz Certified LM Head (163,840 Vocab, 0-ULP Exact!)
 *
 *   Mathematical Proof of 0-ULP Exactness:
 *     Let x in R^H be the BF16 query vector and w_v in R^H the BF16 vocab row.
 *     Let x_tilde be block-32 MXFP8(x) and w_tilde_v be block-32 MXFP4(w_v).
 *     Since:
 *       x . w_v - x_tilde . w_tilde_v = (x - x_tilde) . w_tilde_v + x . (w_v - w_tilde_v)
 *     By Cauchy-Schwarz + Higham FP32 inner-product rounding margin gamma_H:
 *       UB(v) = (x_tilde . w_tilde_v)
 *             + ||x - x_tilde||_2 * ||w_tilde_v||_2
 *             + ||x||_2 * ||w_v - w_tilde_v||_2
 *             + gamma_H * ||x||_2 * (||w_tilde_v||_2 + ||w_v - w_tilde_v||_2)
 *             >= x . w_v  (PROVABLY ALWAYS!)
 *     Stage 1 computes UB(v) in 4-bit MXFP4 + picks top-8 seed rows for an exact
 *     BF16 threshold L*. Any row with UB(v) < L* CANNOT beat the seed in exact
 *     BF16! Stage 2 evaluates exact BF16 dot products on all survivors UB(v) >= L*,
 *     returning the 0-ULP exact BF16 argmax!
 * ============================================================================ */

__device__ __forceinline__ float dev_decode_e2m1_nib(uint8_t nib) {
    constexpr float kLut[8] = {0.0f, 0.5f, 1.0f, 1.5f, 2.0f, 3.0f, 4.0f, 6.0f};
    const float mag = kLut[nib & 7u];
    return ((nib & 8u) != 0u) ? -mag : mag;
}

__global__ void s16_lmhead_cert_stage1_bounds_kernel(
    const bf16_t* __restrict__ x_bf16,
    const mxfp4_e2m1x2_t* __restrict__ wt_packed,
    const ue8m0_t* __restrict__ wt_scales_rm,
    const float* __restrict__ w_tilde_l2_up,
    const float* __restrict__ w_resid_l2_up,
    float* __restrict__ out_ub,          /* [M, V_local] */
    int32_t* __restrict__ out_seed_ids,  /* [M, 8] */
    uint32_t M,
    uint32_t V_local,
    uint32_t hidden_dim)
{
    __shared__ CertifiedLmHeadSmem smem;
    static_assert(sizeof(CertifiedLmHeadSmem) <= 101376, "GB10 sm_121a 99 KiB SMEM limit");
    __shared__ float sm_x_l2;
    __shared__ float sm_rx_l2;
    __shared__ float sm_warp_x2[8];
    __shared__ float sm_warp_r2[8];

    const uint32_t tid      = threadIdx.x; /* 256 threads = 8 warps */
    const uint32_t warp_id  = tid >> 5u;   /* warp 0..7 owns 8 vocab rows = 64 rows/CTA! */
    const uint32_t lane     = tid & 31u;
    const uint32_t g        = lane >> 2u;
    const uint32_t t        = lane & 3u;
    const uint32_t v_cta    = blockIdx.x * 64u;
    const uint32_t m        = blockIdx.y;
    if (m >= M || v_cta >= V_local) return;

    const uint32_t k_blocks    = hidden_dim >> 5u;
    const bf16_t* x_row        = x_bf16 + static_cast<size_t>(m) * hidden_dim;
    const uint64_t evict_first = sm121::l2_policy_evict_first();

    /* Step 1: Compute ||x||_2 and ||x - x_tilde||_2 across hidden_dim */
    float loc_x2 = 0.0f;
    float loc_r2 = 0.0f;
    for (uint32_t kb = warp_id; kb < k_blocks; kb += 8u) {
        const uint32_t col = (kb << 5u) + lane;
        const float xv = x_row[col].to_float();
        uint8_t q_e4 = 0u;
        uint8_t sc_u8 = 0x7Fu;
        sm121::warp_quantize_block32_mxfp8(xv, q_e4, sc_u8);
        const float x_deq =
            sm121::dev_fp8_from_bits(q_e4).to_float() * sm121::dev_ue8m0_from_bits(sc_u8).to_float();
        const float diff = xv - x_deq;
        loc_x2 += xv * xv;
        loc_r2 += diff * diff;
    }
    loc_x2 = sm121::warp_sum_f32(loc_x2);
    loc_r2 = sm121::warp_sum_f32(loc_r2);
    if (lane == 0u) {
        sm_warp_x2[warp_id] = loc_x2;
        sm_warp_r2[warp_id] = loc_r2;
    }
    __syncthreads();

    if (warp_id == 0u) {
        float tx2 = (lane < 8u) ? sm_warp_x2[lane] : 0.0f;
        float tr2 = (lane < 8u) ? sm_warp_r2[lane] : 0.0f;
        tx2 = sm121::warp_sum_f32(tx2);
        tr2 = sm121::warp_sum_f32(tr2);
        if (lane == 0u) {
            sm_x_l2  = sqrtf(tx2) * 1.0009765625f;
            sm_rx_l2 = sqrtf(tr2) * 1.0009765625f;
        }
    }
    /* Zero rows 1..15 of smem.x_fp8 once for single-row m16n8k32 tile */
    for (uint32_t el = tid; el < 15u * 256u; el += 256u) {
        smem.x_fp8[1u + (el >> 8u)][el & 255u] = 0u;
    }
    if (tid < 16u * 8u) {
        smem.x_sfa[tid >> 3u][tid & 7u] = 0x7Fu;
    }
    __syncthreads();

    /* Step 2: Native sm_121a mma_m16n8k32_mxf8f4 scan over 64 vocab rows (8 warps x 8 cols)! */
    const uint32_t v_warp = v_cta + warp_id * 8u;
    const uint32_t v_lane = v_warp + g;
    const bool v_valid    = (v_lane < V_local);
    const uint4* w_u4_ptr = reinterpret_cast<const uint4*>(
        reinterpret_cast<const uint8_t*>(wt_packed) +
        static_cast<size_t>(v_valid ? v_lane : 0u) * (hidden_dim >> 1u));
    const ue8m0_t* ws_row = wt_scales_rm + static_cast<size_t>(v_valid ? v_lane : 0u) * k_blocks;

    float d0 = 0.0f, d1 = 0.0f, d2 = 0.0f, d3 = 0.0f;

    for (uint32_t kb0 = 0u; kb0 < k_blocks; kb0 += 8u) {
        const uint32_t span_kb = min(8u, k_blocks - kb0);
        if (warp_id < span_kb) {
            const uint32_t col = ((kb0 + warp_id) << 5u) + lane;
            const float xv = x_row[col].to_float();
            uint8_t q_e4 = 0u;
            uint8_t sc_u8 = 0x7Fu;
            sm121::warp_quantize_block32_mxfp8(xv, q_e4, sc_u8);
            smem.x_fp8[0][warp_id * 32u + lane] = q_e4;
            if (lane == 0u) {
                smem.x_sfa[0][warp_id] = sc_u8;
            }
        }
        __syncthreads();

        for (uint32_t sub4 = 0u; sub4 < span_kb; sub4 += 4u) {
            const uint32_t rem4 = min(4u, span_kb - sub4);
            uint4 w_u4 = make_uint4(0u, 0u, 0u, 0u);
            if (v_valid && t < rem4) {
                w_u4 = sm121::ld_global_u4_pol(w_u4_ptr + kb0 + sub4 + t, evict_first);
            }
            for (uint32_t ks = 0u; ks < rem4; ++ks) {
                const int src_lane = static_cast<int>((g << 2u) | ks);
                const uint32_t wx = __shfl_sync(0xFFFFFFFFu, w_u4.x, src_lane);
                const uint32_t wy = __shfl_sync(0xFFFFFFFFu, w_u4.y, src_lane);
                const uint32_t wz = __shfl_sync(0xFFFFFFFFu, w_u4.z, src_lane);
                const uint32_t ww = __shfl_sync(0xFFFFFFFFu, w_u4.w, src_lane);
                const uint32_t p_nib = sm121::extract_mxfp4_k32_for_tid(wx, wy, wz, ww, t);
                uint32_t b0 = 0u, b1 = 0u;
                sm121::expand_8fp4_to_mxf8f6f4_b(p_nib, b0, b1);

                const uint32_t sfb = v_valid ? ws_row[kb0 + sub4 + ks].bits : 0x7Fu;
                const uint32_t k_col = (sub4 + ks) * 32u;
                const uint32_t a0 = *reinterpret_cast<const uint32_t*>(&smem.x_fp8[g][k_col + 4u * t]);
                const uint32_t a1 = *reinterpret_cast<const uint32_t*>(&smem.x_fp8[g + 8u][k_col + 4u * t]);
                const uint32_t a2 = *reinterpret_cast<const uint32_t*>(&smem.x_fp8[g][k_col + 16u + 4u * t]);
                const uint32_t a3 = *reinterpret_cast<const uint32_t*>(&smem.x_fp8[g + 8u][k_col + 16u + 4u * t]);
                const uint32_t sfa = smem.x_sfa[(t & 1u) ? (g + 8u) : g][sub4 + ks];

                sm121::mma_m16n8k32_mxf8f4<0u, 0u>(d0, d1, d2, d3, a0, a1, a2, a3, b0, b1, sfa, sfb);
            }
        }
        __syncthreads();
    }

    /* Quad g == 0 (lanes 0..3) holds row m_local=0 outputs {d0, d1} for the 8 vocab rows! */
    const float gamma_h = static_cast<float>(hidden_dim) * 1.1920929e-7f;
    float lane_best_c   = -INFINITY;
    int32_t lane_best_v = -1;

    if (g == 0u) {
        const uint32_t v0 = v_warp + 2u * t;
        const uint32_t v1 = v0 + 1u;
        if (v0 < V_local) {
            const float wt0 = w_tilde_l2_up[v0];
            const float wr0 = w_resid_l2_up[v0];
            out_ub[static_cast<size_t>(m) * V_local + v0] =
                d0 + (sm_rx_l2 * wt0) + (sm_x_l2 * wr0) + (gamma_h * sm_x_l2 * (wt0 + wr0));
            lane_best_c = d0;
            lane_best_v = static_cast<int32_t>(v0);
        }
        if (v1 < V_local) {
            const float wt1 = w_tilde_l2_up[v1];
            const float wr1 = w_resid_l2_up[v1];
            out_ub[static_cast<size_t>(m) * V_local + v1] =
                d1 + (sm_rx_l2 * wt1) + (sm_x_l2 * wr1) + (gamma_h * sm_x_l2 * (wt1 + wr1));
            if (d1 > lane_best_c) {
                lane_best_c = d1;
                lane_best_v = static_cast<int32_t>(v1);
            }
        }
    }

    #pragma unroll
    for (int off = 16; off > 0; off >>= 1) {
        const float o_val  = __shfl_xor_sync(0xFFFFFFFFu, lane_best_c, off);
        const int32_t o_id = __shfl_xor_sync(0xFFFFFFFFu, lane_best_v, off);
        if (o_val > lane_best_c ||
            (o_val == lane_best_c && o_id >= 0 && (lane_best_v < 0 || o_id < lane_best_v))) {
            lane_best_c = o_val;
            lane_best_v = o_id;
        }
    }
    if (lane == 0u) {
        smem.best_scores[0][warp_id] = lane_best_c;
        smem.best_ids[0][warp_id]    = lane_best_v;
    }
    __syncthreads();

    if (tid == 0u && blockIdx.x < 8u && out_seed_ids != nullptr) {
        float c_best = -INFINITY;
        int32_t c_id = 0;
        for (uint32_t w = 0u; w < 8u; ++w) {
            if (smem.best_scores[0][w] > c_best) {
                c_best = smem.best_scores[0][w];
                c_id   = smem.best_ids[0][w];
            }
        }
        out_seed_ids[m * 8u + blockIdx.x] = (c_id >= 0) ? c_id : 0;
    }
}

__global__ void s16_lmhead_cert_seed_filter_and_exact_bf16_kernel(
    const bf16_t* __restrict__ x_bf16,
    const bf16_t* __restrict__ lmhead_bf16,
    const float* __restrict__ ub_scores,
    float* __restrict__ scratch_thresholds,
    int32_t* __restrict__ scratch_survivors,
    uint32_t* __restrict__ scratch_surv_counts,
    int32_t* __restrict__ out_best_ids,
    float* __restrict__ out_best_scores,
    uint32_t M,
    uint32_t V_local,
    uint32_t hidden_dim,
    uint32_t vocab_offset)
{
    __shared__ float sm_part[8];
    __shared__ float sm_l_star;
    __shared__ uint32_t sm_surv_cnt;

    const uint32_t m = blockIdx.x;
    if (m >= M || V_local == 0u) return;

    const uint32_t tid     = threadIdx.x; /* 256 threads = 8 warps */
    const uint32_t warp_id = tid >> 5u;
    const uint32_t lane    = tid & 31u;

    const bf16_t* x_row = x_bf16 + static_cast<size_t>(m) * hidden_dim;
    const float* m_ub   = ub_scores + static_cast<size_t>(m) * V_local;
    int32_t* m_surv     = scratch_survivors + static_cast<size_t>(m) * V_local;

    /* Find top-8 UB rows as initial exact-BF16 seeds to tighten L* */
    __shared__ int32_t sm_seeds[8];
    if (tid == 0u) {
        for (uint32_t s = 0u; s < 8u; ++s) {
            sm_seeds[s] = static_cast<int32_t>((s * V_local) / 8u);
        }
        /* Pick global max UB row as seed 0 */
        float max_ub = -INFINITY;
        int32_t max_v = 0;
        for (uint32_t v = 0u; v < V_local; ++v) {
            if (m_ub[v] > max_ub) {
                max_ub = m_ub[v];
                max_v  = static_cast<int32_t>(v);
            }
        }
        sm_seeds[0] = max_v;
        sm_l_star   = -INFINITY;
        sm_surv_cnt = 0u;
    }
    __syncthreads();

    /* Evaluate exact BF16 dot products on the 8 seed rows to establish certified L* */
    for (uint32_t s = 0u; s < 8u; ++s) {
        const uint32_t sv = static_cast<uint32_t>(sm_seeds[s]);
        const bf16_t* w_row = lmhead_bf16 + static_cast<size_t>(sv) * hidden_dim;
        float acc = 0.0f;
        for (uint32_t k = tid; k < hidden_dim; k += blockDim.x) {
            acc += x_row[k].to_float() * w_row[k].to_float();
        }
        acc = sm121::warp_sum_f32(acc);
        if (lane == 0u) sm_part[warp_id] = acc;
        __syncthreads();

        if (warp_id == 0u) {
            float tot = (lane < 8u) ? sm_part[lane] : 0.0f;
            tot = sm121::warp_sum_f32(tot);
            if (lane == 0u && tot > sm_l_star) {
                sm_l_star = tot;
            }
        }
        __syncthreads();
    }

    if (tid == 0u && scratch_thresholds != nullptr) {
        scratch_thresholds[m] = sm_l_star;
    }

    /* Filter all rows with UB(v) >= L* (provably 0-ULP safe!) */
    const float l_star = sm_l_star;
    for (uint32_t v = tid; v < V_local; v += blockDim.x) {
        if (m_ub[v] >= l_star) {
            const uint32_t pos = atomicAdd(&sm_surv_cnt, 1u);
            m_surv[pos] = static_cast<int32_t>(v);
        }
    }
    __syncthreads();

    const uint32_t num_surv = sm_surv_cnt;
    if (tid == 0u && scratch_surv_counts != nullptr) {
        scratch_surv_counts[m] = num_surv;
    }

    /* Stage 2: Exact canonical BF16 dot products over surviving rows */
    __shared__ float sm_best_score;
    __shared__ int32_t sm_best_gid;
    if (tid == 0u) {
        sm_best_score = -INFINITY;
        sm_best_gid   = static_cast<int32_t>(vocab_offset);
    }
    __syncthreads();

    for (uint32_t si = 0u; si < num_surv; ++si) {
        const uint32_t v = static_cast<uint32_t>(m_surv[si]);
        const bf16_t* w_row = lmhead_bf16 + static_cast<size_t>(v) * hidden_dim;
        float acc = 0.0f;
        for (uint32_t k = tid; k < hidden_dim; k += blockDim.x) {
            acc += x_row[k].to_float() * w_row[k].to_float();
        }
        acc = sm121::warp_sum_f32(acc);
        if (lane == 0u) sm_part[warp_id] = acc;
        __syncthreads();

        if (warp_id == 0u) {
            float exact_score = (lane < 8u) ? sm_part[lane] : 0.0f;
            exact_score = sm121::warp_sum_f32(exact_score);
            if (lane == 0u) {
                const int32_t gid = static_cast<int32_t>(vocab_offset + v);
                if (exact_score > sm_best_score ||
                    (exact_score == sm_best_score && gid < sm_best_gid)) {
                    sm_best_score = exact_score;
                    sm_best_gid   = gid;
                }
            }
        }
        __syncthreads();
    }

    if (tid == 0u) {
        out_best_ids[m]    = sm_best_gid;
        out_best_scores[m] = sm_best_score;
    }
}

/* ============================================================================
 * 2. Companion DSpark 5-Layer Qwen3-SWA-2048 GQA Block-7 Drafter + BF16
 *    VanillaMarkov(512) + [1, 7680] confidence_head
 * ============================================================================ */

__global__ void s16_dspark_add_rmsnorm_kernel(
    bf16_t* residual, const bf16_t* delta_bf16, const float* delta_f32,
    const bf16_t* weight, bf16_t* out_bf16, fp8_e4m3_t* out_fp8, ue8m0_t* out_sc,
    uint32_t dim, float eps)
{
    S16_EXTERN_SHARED_BYTES(dspark_norm_smem);
    auto* x = reinterpret_cast<bf16_t*>(dspark_norm_smem);
    const uint32_t row = blockIdx.x;
    const size_t base = static_cast<size_t>(row) * dim;
    const uint32_t tid = threadIdx.x;
    // Stage the rounded residual once. The two projection collectives
    // supply either reduced BF16 or FP32, and the seed has no delta.
    for (uint32_t c = tid; c < dim; c += blockDim.x) {
        const size_t i = base + c;
        bf16_t value = residual[i];
        if (delta_bf16 || delta_f32) {
            const float delta = delta_bf16 ? delta_bf16[i].to_float() : delta_f32[i];
            value = bf16_t::from_float(value.to_float() + delta);
            if (out_bf16 != residual) residual[i] = value;
        }
        x[c] = value;
    }
    __syncthreads();

    // Match the runner's s16_rmsnorm_to_slice thread-to-column assignment,
    // including the order of the eight products for aligned BF16 vectors.
    const uintptr_t ptrs = reinterpret_cast<uintptr_t>(residual) |
        reinterpret_cast<uintptr_t>(weight) | reinterpret_cast<uintptr_t>(out_bf16);
    float sq = 0.f;
    if (!(ptrs & 15u) && !(dim & 7u)) {
        for (uint32_t i = tid; i < dim / 8u; i += blockDim.x) {
            const uint4 v = reinterpret_cast<const uint4*>(x)[i];
            const auto add_pair = [&](uint32_t packed) {
                const float a = bits_to_f32_hd(packed << 16u);
                const float b = bits_to_f32_hd(packed & 0xffff0000u);
                sq += a * a;
                sq += b * b;
            };
            add_pair(v.x);
            add_pair(v.y);
            add_pair(v.z);
            add_pair(v.w);
        }
    } else {
        for (uint32_t c = tid; c < dim; c += blockDim.x) {
            const float v = x[c].to_float();
            sq += v * v;
        }
    }
    const float inv = sm121::inv_rms_256(sq, dim, eps);
    for (uint32_t c = tid; c < dim; c += blockDim.x) {
        const auto value = bf16_t::from_float(x[c].to_float() * inv * weight[c].to_float());
        if (out_bf16) out_bf16[base + c] = value;
        if (out_fp8) sm121::warp_store_bf16_mxfp8_rm(value, out_fp8, out_sc, row, c, dim);
    }
}

cudaError_t launch_dspark_add_rmsnorm(
    bf16_t* residual, const bf16_t* delta_bf16, const float* delta_f32,
    const bf16_t* weight, bf16_t* out_bf16, fp8_e4m3_t* out_fp8, ue8m0_t* out_sc,
    uint32_t rows, uint32_t dim, float eps, cudaStream_t stream)
{
    if (!rows) return cudaSuccess;
    // Stay below the default shared memory limit including the aligned
    // eight-warp reduction scratch. DSpark's 7168-wide row uses 14 KiB.
    const size_t smem = dim * sizeof(bf16_t);
    if (!residual || !weight || !dim || smem + 128u > 48u * 1024u ||
        (delta_bf16 && delta_f32) || (!out_bf16 && !out_fp8) ||
        (!!out_fp8 != !!out_sc) || (out_fp8 && (dim & 31u))) return cudaErrorInvalidValue;
    S16_LAUNCH_KERNEL(s16_dspark_add_rmsnorm_kernel, rows, 256u, smem, stream,
                      residual, delta_bf16, delta_f32, weight, out_bf16, out_fp8, out_sc, dim, eps);
    return cudaGetLastError();
}

__global__ void s16_dspark_ring_frequencies_kernel(float* freqs, uint32_t half, float theta)
{
    const uint32_t lane = threadIdx.x;
    if (lane >= half) return;
    const float exponent = -static_cast<float>(lane) / half;
    freqs[lane] = powf(theta, exponent);
}

cudaError_t launch_dspark_ring_frequencies(
    float* freqs, uint32_t dim, float theta, cudaStream_t stream)
{
    if (!freqs || !dim || dim > 64u || (dim & 1u)) return cudaErrorInvalidValue;
    S16_LAUNCH_KERNEL(s16_dspark_ring_frequencies_kernel, 1u, 32u, 0u, stream, freqs, dim / 2u, theta);
    return cudaGetLastError();
}

/* A warp owns a complete GQA head. Each lane holds a NeoX pair. */
__device__ __forceinline__ float2 dspark_rotate_pair(
    const bf16_t* x, const bf16_t* weight, const DsparkRingView& ring,
    uint32_t pos, uint32_t row, bool query)
{
    const uint32_t lane = threadIdx.x & 31u;
    const uint32_t half = ring.head_dim / 2u;
    const float a = lane < half ? x[lane].to_float() : 0.0f;
    const float b = lane < half ? x[lane + half].to_float() : 0.0f;
    const float inv = rsqrtf(sm121::warp_sum_f32(a * a + b * b) / ring.head_dim + ring.eps);
    if (lane >= half) return make_float2(0.0f, 0.0f);
    const float x0 = a * inv * weight[lane].to_float();
    const float x1 = b * inv * weight[lane + half].to_float();
    float sn, cs;
    const size_t idx = size_t(row) * ring.head_dim + lane;
    if (query && ring.draft_rope) {
        sn = ring.draft_rope[idx];
        cs = ring.draft_rope[idx + half];
    } else {
        const float freq = ring.inv_freq ? ring.inv_freq[lane]
                                          : powf(ring.theta, -static_cast<float>(lane) / half);
        sm121::sincosf_nostack_hd(static_cast<float>(pos) * freq, sn, cs);
        if (ring.draft_rope && !blockIdx.y && !blockIdx.z) {
            ring.draft_rope[idx] = sn;
            ring.draft_rope[idx + half] = cs;
        }
    }
    return make_float2(bf16_t::from_float(x0 * cs - x1 * sn).to_float(),
                       bf16_t::from_float(x0 * sn + x1 * cs).to_float());
}

__global__ void s16_dspark_ring_store_kernel(
    const bf16_t* k_raw, const bf16_t* v_raw, const bf16_t* k_norm,
    DsparkRingView ring, uint32_t first_pos, uint32_t rows,
    uint32_t row_stride, bool draft)
{
    const uint32_t row = blockIdx.x * 4u + (threadIdx.x >> 5u);
    if (row >= rows) return;
    const uint32_t lane = threadIdx.x & 31u;
    const uint32_t half = ring.head_dim / 2u;
    const auto meta = ring.rows ? ring.rows[row] : DsparkRow{0u, first_pos + row, row, 0u};
    const uint32_t pos = meta.pos;
    const uint32_t slot = draft ? ring.window + meta.local_row : pos % ring.window;
    const uint32_t col = blockIdx.y * ring.head_dim;
    const size_t src = static_cast<size_t>(row) * row_stride + col;
    const size_t layer_col = static_cast<size_t>(blockIdx.z) * 2u * ring.kv_heads * ring.head_dim;
    k_norm += blockIdx.z * ring.head_dim;
    const uint32_t width = ring.head_dim * ring.kv_heads;
    auto* dst = ring.kv + blockIdx.z * ring.layer_stride + meta.slot * ring.slot_stride +
                static_cast<size_t>(slot) * 2u * width + col;
    const auto* key = k_raw + layer_col + src;
    const auto* val = v_raw + layer_col + src;
    const bool vector = half == 32u && ring.inv_freq &&
        !((reinterpret_cast<uintptr_t>(key) | reinterpret_cast<uintptr_t>(val) |
           reinterpret_cast<uintptr_t>(dst)) & 15u);
    __shared__ uint4 keys[4][8];
    if (vector) {
        auto* tile = keys[threadIdx.x >> 5u];
        if (lane < 8u) {
            tile[lane] = __ldg(reinterpret_cast<const uint4*>(key) + lane);
            reinterpret_cast<uint4*>(dst + width)[lane] = __ldg(reinterpret_cast<const uint4*>(val) + lane);
        }
        __syncwarp();
        key = reinterpret_cast<const bf16_t*>(tile);
    }
    const float2 pair = dspark_rotate_pair(key, k_norm, ring, pos, row, false);
    if (lane >= half) return;
    dst[lane] = bf16_t::from_float(pair.x);
    dst[lane + half] = bf16_t::from_float(pair.y);
    if (!vector) {
        dst[width + lane] = val[lane];
        dst[width + lane + half] = val[lane + half];
    }
}

__global__ void s16_dspark_ring_attention_kernel(
    const bf16_t* q_raw, const bf16_t* q_norm, bf16_t* output,
    DsparkRingView ring, uint32_t anchor, uint32_t q_heads)
{
    __shared__ float2 partial[8][32];
    __shared__ float maxima[8];
    __shared__ float sums[8];
    __shared__ float weights[8];
    const uint32_t warp = threadIdx.x >> 5u;
    const uint32_t lane = threadIdx.x & 31u;
    const uint32_t half = ring.head_dim / 2u;
    const uint32_t kh = blockIdx.x / (q_heads / ring.kv_heads);
    const uint32_t width = ring.kv_heads * ring.head_dim;
    const uint32_t row = blockIdx.y;
    const auto meta = ring.rows ? ring.rows[row] : DsparkRow{0u, anchor + row, row, 0u};
    const uint32_t pos = meta.pos;
    anchor = pos - meta.local_row;
    const uint32_t first = max(meta.valid_from, (pos + 1u > ring.window) ? pos + 1u - ring.window : 0u);
    const size_t base = (static_cast<size_t>(blockIdx.y) * q_heads + blockIdx.x) * ring.head_dim;
    __shared__ float2 rotated[32];
    if (!warp) rotated[lane] = dspark_rotate_pair(q_raw + base, q_norm, ring, pos, row, true);
    __syncthreads();
    const float2 query = rotated[lane];
    const float scale = rsqrtf(static_cast<float>(ring.head_dim));
    float m = -INFINITY, sum = 0.0f;
    float2 acc = make_float2(0.0f, 0.0f);
    const auto* kv = ring.kv + meta.slot * ring.slot_stride + kh * ring.head_dim;
    const auto key_at = [&](uint32_t k) {
        const uint32_t slot = k < anchor ? k % ring.window : ring.window + k - anchor;
        return kv + static_cast<size_t>(slot) * 2u * width;
    };
    const auto consume = [&](const bf16_t* key, const bf16_t* val) {
        const float dot = lane < half ? query.x * key[lane].to_float() +
                                       query.y * key[lane + half].to_float() : 0.0f;
        const float logit = sm121::warp_sum_f32(dot) * scale;
        const float next_m = fmaxf(logit, m);
        const float rescale = expf(m - next_m);
        const float p = expf(logit - next_m);
        sum = sum * rescale + p;
        if (lane < half) {
            acc.x = acc.x * rescale + val[lane].to_float() * p;
            acc.y = acc.y * rescale + val[lane + half].to_float() * p;
        }
        m = next_m;
    };
    uint32_t k = first + warp;
    if (half == 32u && ring.inv_freq && !(reinterpret_cast<uintptr_t>(kv) & 15u)) {
        // Four independent cache lines per warp load. Preserve the lane
        // pairs, XOR tree and online softmax order k, k+8, k+16, k+24.
        __shared__ uint4 lines[8][2][32];
        auto& tile = lines[warp];
        for (; k + 24u <= pos; k += 32u) {
            const auto* src = key_at(k + (lane / 8u) * 8u);
            tile[0][lane] = __ldg(reinterpret_cast<const uint4*>(src) + lane % 8u);
            tile[1][lane] = __ldg(reinterpret_cast<const uint4*>(src + width) + lane % 8u);
            __syncwarp();
            #pragma unroll
            for (uint32_t j = 0; j < 4u; ++j)
                consume(reinterpret_cast<const bf16_t*>(tile[0] + j * 8u),
                        reinterpret_cast<const bf16_t*>(tile[1] + j * 8u));
            __syncwarp();
        }
    }
    for (; k <= pos; k += 8u) {
        const auto* key = key_at(k);
        consume(key, key + width);
    }
    if (lane == 0u) {
        maxima[warp] = m;
        sums[warp] = sum;
    }
    partial[warp][lane] = acc;
    __syncthreads();
    if (warp == 0u) {
        const float local_max = lane < 8u ? maxima[lane] : -INFINITY;
        const float global_max = sm121::warp_max_f32(local_max);
        const float factor = local_max > -INFINITY ? expf(local_max - global_max) : 0.0f;
        const float denom = sm121::warp_sum_f32(lane < 8u ? sums[lane] * factor : 0.0f);
        if (lane < 8u) weights[lane] = factor / denom;
        __syncwarp();
        if (lane < half) {
            float2 result = make_float2(0.0f, 0.0f);
            #pragma unroll
            for (uint32_t i = 0; i < 8u; ++i) {
                result.x += partial[i][lane].x * weights[i];
                result.y += partial[i][lane].y * weights[i];
            }
            output[base + lane] = bf16_t::from_float(result.x);
            output[base + lane + half] = bf16_t::from_float(result.y);
        }
    }
}

cudaError_t launch_dspark_ring_store(
    const bf16_t* k_raw, const bf16_t* v_raw, const bf16_t* k_norm,
    DsparkRingView ring, uint32_t first_pos, uint32_t rows,
    uint32_t row_stride, bool draft, cudaStream_t stream)
{
    if (!rows) return cudaSuccess;
    if (!ring.kv || !ring.window || !ring.kv_heads || !ring.head_dim || ring.head_dim > 64u ||
        (ring.head_dim & 1u) || (ring.rows ? !ring.slot_stride : rows > (draft ? S16_DSPARK_BLOCK_SIZE : ring.window))) return cudaErrorInvalidValue;
    if (!ring.layers || ring.layers > S16_DSPARK_NUM_LAYERS) return cudaErrorInvalidValue;
    if (ring.layers > 1u && (draft || !ring.layer_stride ||
        row_stride < 2u * ring.layers * ring.kv_heads * ring.head_dim)) return cudaErrorInvalidValue;
    const dim3 grid((rows + 3u) / 4u, ring.kv_heads, ring.layers);
    S16_LAUNCH_KERNEL(
        s16_dspark_ring_store_kernel, grid, 128u, 0u, stream,
        k_raw, v_raw, k_norm, ring, first_pos, rows, row_stride, draft);
    return cudaGetLastError();
}

cudaError_t launch_dspark_ring_attention(
    const bf16_t* q_raw, const bf16_t* q_norm, bf16_t* output,
    DsparkRingView ring, uint32_t anchor, uint32_t rows,
    uint32_t q_heads, cudaStream_t stream)
{
    if (!rows) return cudaSuccess;
    if (!ring.kv || !ring.window || !ring.kv_heads || !q_heads || q_heads % ring.kv_heads ||
        !ring.head_dim || ring.head_dim > 64u || (ring.head_dim & 1u) ||
        (ring.rows ? !ring.slot_stride : rows > S16_DSPARK_BLOCK_SIZE)) return cudaErrorInvalidValue;
    const dim3 grid(q_heads, rows);
    S16_LAUNCH_KERNEL(
        s16_dspark_ring_attention_kernel, grid, 256u, 0u, stream,
        q_raw, q_norm, output, ring, anchor, q_heads);
    return cudaGetLastError();
}

__global__ void s16_dspark_qk_rmsnorm_rope1d_kernel(
    const bf16_t* __restrict__ q_bf16,      /* [7, H_q_local, 64] */
    const bf16_t* __restrict__ k_bf16,      /* [7, H_kv_local, 64] */
    const bf16_t* __restrict__ v_bf16,      /* [7, H_kv_local, 64] */
    const bf16_t* __restrict__ q_norm_w,    /* [64] */
    const bf16_t* __restrict__ k_norm_w,    /* [64] */
    bf16_t* __restrict__ q_rot_out,         /* [7, H_q_local, 64] */
    bf16_t* __restrict__ k_cache,           /* [max_ctx, H_kv_local, 64] */
    bf16_t* __restrict__ v_cache,           /* [max_ctx, H_kv_local, 64] */
    uint32_t base_ctx_pos,
    uint32_t block_tokens,
    uint32_t local_q_heads,
    uint32_t local_kv_heads,
    float rope_theta,
    float norm_eps)
{
    const uint32_t s = blockIdx.x; /* 0..block_tokens-1 (7 tokens) */
    if (s >= block_tokens) return;

    const uint32_t lane = threadIdx.x & 31u; /* 1 warp = 32 pairs = 64 head_dim! */
    const uint32_t pos  = base_ctx_pos + s;
    const float inv_freq = powf(rope_theta, -static_cast<float>(2u * lane) / 64.0f);
    float sn = 0.0f, cs = 1.0f;
    sm121::sincosf_nostack_hd(static_cast<float>(pos) * inv_freq, sn, cs);

    /* Rotate Q heads with per-head RMSNorm(64) */
    for (uint32_t hq = threadIdx.y; hq < local_q_heads; hq += blockDim.y) {
        const size_t off = (static_cast<size_t>(s) * local_q_heads + hq) * 64u;
        const float x0 = q_bf16[off + lane].to_float();
        const float x1 = q_bf16[off + 32u + lane].to_float();
        const float sq = sm121::warp_sum_f32(x0 * x0 + x1 * x1);
        const float inv_rms = rsqrtf((sq * (1.0f / 64.0f)) + norm_eps);

        const float n0 = x0 * inv_rms * q_norm_w[lane].to_float();
        const float n1 = x1 * inv_rms * q_norm_w[32u + lane].to_float();
        q_rot_out[off + lane]       = bf16_t::from_float(n0 * cs - n1 * sn);
        q_rot_out[off + 32u + lane] = bf16_t::from_float(n1 * cs + n0 * sn);
    }

    /* Rotate K heads with per-head RMSNorm(64) and append K, V into sliding KV cache */
    for (uint32_t hkv = threadIdx.y; hkv < local_kv_heads; hkv += blockDim.y) {
        const size_t in_off  = (static_cast<size_t>(s) * local_kv_heads + hkv) * 64u;
        const size_t dst_off = (static_cast<size_t>(pos) * local_kv_heads + hkv) * 64u;

        const float x0 = k_bf16[in_off + lane].to_float();
        const float x1 = k_bf16[in_off + 32u + lane].to_float();
        const float sq = sm121::warp_sum_f32(x0 * x0 + x1 * x1);
        const float inv_rms = rsqrtf((sq * (1.0f / 64.0f)) + norm_eps);

        const float n0 = x0 * inv_rms * k_norm_w[lane].to_float();
        const float n1 = x1 * inv_rms * k_norm_w[32u + lane].to_float();
        k_cache[dst_off + lane]       = bf16_t::from_float(n0 * cs - n1 * sn);
        k_cache[dst_off + 32u + lane] = bf16_t::from_float(n1 * cs + n0 * sn);

        v_cache[dst_off + lane]       = v_bf16[in_off + lane];
        v_cache[dst_off + 32u + lane] = v_bf16[in_off + 32u + lane];
    }
}

__global__ void s16_dspark_swa2048_gqa_block7_kernel(
    const bf16_t* q_rot,                 /* [block_tokens, H_q_local, 64] (may alias out_attn_bf16) */
    const bf16_t* __restrict__ k_cache,  /* [total_len, H_kv_local, 64] */
    const bf16_t* __restrict__ v_cache,  /* [total_len, H_kv_local, 64] */
    bf16_t* out_attn_bf16,               /* [block_tokens, H_q_local, 64] */
    uint32_t base_ctx_pos,
    uint32_t block_tokens,
    uint32_t local_q_heads,
    uint32_t local_kv_heads,
    uint32_t sliding_window)
{
    static_assert(sizeof(DsparkSwaGqaSmem) <= 101376, "GB10 sm_121a 99 KiB SMEM limit");

    const uint32_t hq = blockIdx.x;
    const uint32_t s  = blockIdx.y;
    if (hq >= local_q_heads || s >= block_tokens) return;

    const uint32_t tid   = threadIdx.x; /* 64 threads = 2 warps */
    const uint32_t gqa_r = (local_kv_heads > 0u) ? (local_q_heads / local_kv_heads) : 1u;
    const uint32_t hkv   = (gqa_r > 0u) ? (hq / gqa_r) : 0u;

    const uint32_t q_pos     = base_ctx_pos + s;
    const uint32_t win_start = (q_pos + 1u > sliding_window) ? (q_pos + 1u - sliding_window) : 0u;
    const float scale        = 0.125f; /* 1 / sqrt(64) */

    __shared__ float sm_q[64];
    __shared__ float sm_out[64];
    __shared__ float sm_wdot[2];
    __shared__ float sm_m;
    __shared__ float sm_l;

    const size_t q_off = (static_cast<size_t>(s) * local_q_heads + hq) * 64u;
    if (tid < 64u) {
        sm_q[tid]   = q_rot[q_off + tid].to_float();
        sm_out[tid] = 0.0f;
    }
    if (tid == 0u) {
        sm_m = -INFINITY;
        sm_l = 0.0f;
    }
    __syncthreads();

    const uint32_t warp_id = tid >> 5u;
    const uint32_t lane    = tid & 31u;

    for (uint32_t t_kv = win_start; t_kv <= q_pos; ++t_kv) {
        const size_t kv_off = (static_cast<size_t>(t_kv) * local_kv_heads + hkv) * 64u;
        const float prod = (tid < 64u) ? (sm_q[tid] * k_cache[kv_off + tid].to_float()) : 0.0f;
        const float wsum = sm121::warp_sum_f32(prod);
        if (lane == 0u) sm_wdot[warp_id] = wsum;
        __syncthreads();

        if (tid == 0u) {
            const float logit = (sm_wdot[0] + sm_wdot[1]) * scale;
            const float m_old = sm_m;
            const float m_new = fmaxf(m_old, logit);
            const float resc  = (m_old == -INFINITY) ? 0.0f : expf(m_old - m_new);
            const float p_new = expf(logit - m_new);
            sm_m = m_new;
            sm_l = sm_l * resc + p_new;
            sm_wdot[0] = resc;
            sm_wdot[1] = p_new;
        }
        __syncthreads();

        if (tid < 64u) {
            sm_out[tid] = sm_out[tid] * sm_wdot[0] + sm_wdot[1] * v_cache[kv_off + tid].to_float();
        }
        __syncthreads();
    }

    if (tid < 64u) {
        const float inv_l = (sm_l > 0.0f) ? (1.0f / sm_l) : 0.0f;
        out_attn_bf16[q_off + tid] = bf16_t::from_float(sm_out[tid] * inv_l);
    }
}

/* Native BF16 VanillaMarkov(512) + [1, 7680] confidence_head (NEVER FP8 — preserves 3.514 accept_len!) */
__global__ void s16_dspark_markov512_confidence_kernel(
    const float* __restrict__ base_logits,   /* [7, V_local] */
    const bf16_t* __restrict__ h_draft,      /* [7, hidden_dim] */
    const bf16_t* __restrict__ markov_w1,    /* [V_global, 512] */
    const bf16_t* __restrict__ markov_w2,    /* [V_local, 512] */
    const bf16_t* __restrict__ conf_weight,  /* [hidden_dim + 512] */
    const bf16_t* __restrict__ conf_bias,    /* [1] */
    int32_t anchor_token_id,
    int32_t* __restrict__ out_draft_tokens,  /* [7] */
    float* __restrict__ out_confidences,     /* [7] */
    uint32_t V_local,
    uint32_t vocab_offset,
    uint32_t hidden_dim,
    uint32_t markov_rank)
{
    __shared__ float sm_m1[S16_DSPARK_MARKOV_RANK];
    __shared__ float sm_wbest[8];
    __shared__ int32_t sm_wid[8];
    __shared__ int32_t sm_prev_tok;

    const uint32_t tid     = threadIdx.x; /* 256 threads = 8 warps */
    const uint32_t warp_id = tid >> 5u;
    const uint32_t lane    = tid & 31u;

    if (tid == 0u) {
        sm_prev_tok = anchor_token_id;
    }
    __syncthreads();

    for (uint32_t step = 0u; step < S16_DSPARK_BLOCK_SIZE; ++step) {
        const int32_t prev_tok = sm_prev_tok;
        for (uint32_t r = tid; r < markov_rank; r += blockDim.x) {
            sm_m1[r] = (prev_tok >= 0)
                           ? markov_w1[static_cast<size_t>(prev_tok) * markov_rank + r].to_float()
                           : 0.0f;
        }
        __syncthreads();

        /* Compute confidence_head = sigmoid(dot([h_draft[step] | markov_w1[prev_tok]], conf_w) + conf_b) */
        float c_acc = 0.0f;
        const bf16_t* h_row = h_draft + static_cast<size_t>(step) * hidden_dim;
        for (uint32_t d = tid; d < hidden_dim; d += blockDim.x) {
            c_acc += h_row[d].to_float() * conf_weight[d].to_float();
        }
        for (uint32_t r = tid; r < markov_rank; r += blockDim.x) {
            c_acc += sm_m1[r] * conf_weight[hidden_dim + r].to_float();
        }
        c_acc = sm121::warp_sum_f32(c_acc);
        if (lane == 0u) sm_wbest[warp_id] = c_acc;
        __syncthreads();

        if (warp_id == 0u) {
            float c_tot = (lane < 8u) ? sm_wbest[lane] : 0.0f;
            c_tot = sm121::warp_sum_f32(c_tot);
            if (lane == 0u) {
                const float b = (conf_bias != nullptr) ? conf_bias[0].to_float() : 0.0f;
                out_confidences[step] = 1.0f / (1.0f + expf(-(c_tot + b)));
            }
        }
        __syncthreads();

        /* The first Markov transition starts from the supplied anchor token. */
        float best_val = -INFINITY;
        int32_t best_id = static_cast<int32_t>(vocab_offset);
        const float* base_row = base_logits + static_cast<size_t>(step) * V_local;

        for (uint32_t v = tid; v < V_local; v += blockDim.x) {
            float logit = base_row[v];
            {
                const bf16_t* w2_row = markov_w2 + static_cast<size_t>(v) * markov_rank;
                float m_dot = 0.0f;
                for (uint32_t r = 0u; r < markov_rank; ++r) {
                    m_dot += sm_m1[r] * w2_row[r].to_float();
                }
                logit += m_dot;
            }
            const int32_t gid = static_cast<int32_t>(vocab_offset + v);
            if (logit > best_val || (logit == best_val && gid < best_id)) {
                best_val = logit;
                best_id  = gid;
            }
        }

        #pragma unroll
        for (int off = 16; off > 0; off >>= 1) {
            const float ov   = __shfl_xor_sync(0xFFFFFFFFu, best_val, off);
            const int32_t oi = __shfl_xor_sync(0xFFFFFFFFu, best_id, off);
            if (ov > best_val || (ov == best_val && oi < best_id)) {
                best_val = ov;
                best_id  = oi;
            }
        }
        if (lane == 0u) {
            sm_wbest[warp_id] = best_val;
            sm_wid[warp_id]   = best_id;
        }
        __syncthreads();

        if (tid == 0u) {
            float g_best   = sm_wbest[0];
            int32_t g_tok  = sm_wid[0];
            for (uint32_t w = 1u; w < 8u; ++w) {
                if (sm_wbest[w] > g_best || (sm_wbest[w] == g_best && sm_wid[w] < g_tok)) {
                    g_best = sm_wbest[w];
                    g_tok  = sm_wid[w];
                }
            }
            out_draft_tokens[step] = g_tok;
            sm_prev_tok            = g_tok;
        }
        __syncthreads();
    }
}

/* ============================================================================
 * 3. MoonViT3d Multimodal Vision Tower (14x14 Conv + Bicubic/Temporal PosEmb
 *    + 2D Axial RoPE 1024/1536 Expanded-QKV ViT + 2x2 PatchMergerMLPV2)
 * ============================================================================ */

__device__ __forceinline__ float cubic_hermite_weight(float x, int k) {
    /* Catmull-Rom / bicubic kernel (a = -0.5f) for k in {-1, 0, 1, 2} */
    const float d = fabsf(x - static_cast<float>(k));
    constexpr float a = -0.5f;
    if (d <= 1.0f) {
        return ((a + 2.0f) * d - (a + 3.0f)) * d * d + 1.0f;
    }
    if (d < 2.0f) {
        return (((d - 5.0f) * d + 8.0f) * d - 4.0f) * a;
    }
    return 0.0f;
}

__global__ void s16_moonvit3d_patch_embed_posemb_kernel(
    const float* __restrict__ rgb_chw_t,
    const bf16_t* __restrict__ patch_conv_w,
    const bf16_t* __restrict__ pos_emb_2d, /* [pos_h=64, pos_w=64, hidden_dim] */
    bf16_t* __restrict__ out_patches,
    uint32_t temporal_frames,
    uint32_t height_px,
    uint32_t width_px,
    uint32_t patch_size,
    uint32_t pos_grid_hw,
    uint32_t hidden_dim)
{
    const uint32_t grid_h      = height_px / patch_size;
    const uint32_t grid_w      = width_px / patch_size;
    const uint32_t num_patches = temporal_frames * grid_h * grid_w;
    const uint32_t patch_idx   = blockIdx.x;
    if (patch_idx >= num_patches) return;

    const uint32_t tf = patch_idx / (grid_h * grid_w);
    const uint32_t rem = patch_idx % (grid_h * grid_w);
    const uint32_t py = rem / grid_w;
    const uint32_t px = rem % grid_w;

    /* Bicubic coordinate mapping into [pos_grid_hw, pos_grid_hw] learnable 2D grid */
    const float fy = ((static_cast<float>(py) + 0.5f) * static_cast<float>(pos_grid_hw) /
                      static_cast<float>(grid_h)) - 0.5f;
    const float fx = ((static_cast<float>(px) + 0.5f) * static_cast<float>(pos_grid_hw) /
                      static_cast<float>(grid_w)) - 0.5f;
    const int iy0 = static_cast<int>(floorf(fy));
    const int ix0 = static_cast<int>(floorf(fx));
    const float ty = fy - static_cast<float>(iy0);
    const float tx = fx - static_cast<float>(ix0);

    const float* frame_rgb =
        rgb_chw_t + static_cast<size_t>(tf) * 3u * height_px * width_px;

    for (uint32_t oc = threadIdx.x; oc < hidden_dim; oc += blockDim.x) {
        /* 1. Bias-free Conv2d(3, hidden_dim, kernel=patch_size, stride=patch_size) */
        const bf16_t* w_oc =
            patch_conv_w + static_cast<size_t>(oc) * 3u * patch_size * patch_size;
        float conv_acc = 0.0f;
        for (uint32_t ic = 0u; ic < 3u; ++ic) {
            const float* ch_img = frame_rgb + static_cast<size_t>(ic) * height_px * width_px;
            const bf16_t* w_ic  = w_oc + static_cast<size_t>(ic) * patch_size * patch_size;
            for (uint32_t ky = 0u; ky < patch_size; ++ky) {
                const size_t img_y = static_cast<size_t>(py * patch_size + ky) * width_px + px * patch_size;
                for (uint32_t kx = 0u; kx < patch_size; ++kx) {
                    conv_acc += ch_img[img_y + kx] * w_ic[ky * patch_size + kx].to_float();
                }
            }
        }

        /* 2. Bicubic-interpolated 2D learnable position embedding */
        float pos2d = 0.0f;
        for (int dy = -1; dy <= 2; ++dy) {
            const float wy = cubic_hermite_weight(ty, dy);
            const int sy = max(0, min(static_cast<int>(pos_grid_hw) - 1, iy0 + dy));
            for (int dx = -1; dx <= 2; ++dx) {
                const float wx = cubic_hermite_weight(tx, dx);
                const int sx = max(0, min(static_cast<int>(pos_grid_hw) - 1, ix0 + dx));
                pos2d += (wy * wx) *
                         pos_emb_2d[(static_cast<size_t>(sy) * pos_grid_hw + static_cast<size_t>(sx)) *
                                        hidden_dim + oc].to_float();
            }
        }

        /* 3. Fixed 1D sinusoidal temporal embedding (for multi-frame video t > 0) */
        float temp_emb = 0.0f;
        if (temporal_frames > 1u) {
            const uint32_t pair = oc >> 1u;
            const float freq = powf(10000.0f, -static_cast<float>(2u * pair) / static_cast<float>(hidden_dim));
            float sn = 0.0f, cs = 1.0f;
            sm121::sincosf_nostack_hd(static_cast<float>(tf) * freq, sn, cs);
            temp_emb = ((oc & 1u) == 0u) ? sn : cs;
        }

        out_patches[static_cast<size_t>(patch_idx) * hidden_dim + oc] =
            bf16_t::from_float(conv_acc + pos2d + temp_emb);
    }
}

__device__ __forceinline__ float apply_2d_axial_rope_elem(
    const bf16_t* vec,
    uint32_t d,
    uint32_t head_dim,
    uint32_t py,
    uint32_t px,
    float rope_theta)
{
    const uint32_t half_hd = head_dim >> 1u; /* 64 Y-dims + 64 X-dims for head_dim=128 */
    const bool is_x_axis   = (d >= half_hd);
    const uint32_t loc_d   = is_x_axis ? (d - half_hd) : d;
    const uint32_t quarter = half_hd >> 1u;
    const uint32_t pair    = (loc_d < quarter) ? loc_d : (loc_d - quarter);
    const float coord      = static_cast<float>(is_x_axis ? px : py);
    const float inv_freq   = powf(rope_theta, -static_cast<float>(2u * pair) / static_cast<float>(half_hd));
    float sn = 0.0f, cs = 1.0f;
    sm121::sincosf_nostack_hd(coord * inv_freq, sn, cs);

    const uint32_t base = is_x_axis ? half_hd : 0u;
    const float v0 = vec[base + pair].to_float();
    const float v1 = vec[base + quarter + pair].to_float();
    return (loc_d < quarter) ? (v0 * cs - v1 * sn) : (v1 * cs + v0 * sn);
}

__global__ void s16_moonvit3d_2drope_mha_kernel(
    const bf16_t* __restrict__ qkv_bf16, /* [N_patches, 3 (Q,K,V), num_heads, head_dim] */
    bf16_t* __restrict__ out_attn_bf16,  /* [N_patches, num_heads * head_dim] */
    uint32_t temporal_frames,
    uint32_t grid_h,
    uint32_t grid_w,
    uint32_t num_heads,
    uint32_t head_dim,
    float rope_theta)
{
    static_assert(sizeof(MoonVit2dRopeAttnSmem) <= 101376, "GB10 sm_121a 99 KiB SMEM limit");

    const uint32_t spatial_tokens = grid_h * grid_w;
    const uint32_t total_patches  = temporal_frames * spatial_tokens;
    const uint32_t h              = blockIdx.x;
    const uint32_t q_idx          = blockIdx.y;
    if (h >= num_heads || q_idx >= total_patches) return;

    const uint32_t tid   = threadIdx.x; /* 128 threads = 4 warps */
    const uint32_t tf    = q_idx / spatial_tokens;
    const uint32_t q_rem = q_idx % spatial_tokens;
    const uint32_t q_py  = q_rem / grid_w;
    const uint32_t q_px  = q_rem % grid_w;
    const float scale    = rsqrtf(static_cast<float>(head_dim));
    const size_t qkv_stride = static_cast<size_t>(3u) * num_heads * head_dim;

    __shared__ float sm_q[S16_VIT_HEAD_DIM];
    __shared__ float sm_out[S16_VIT_HEAD_DIM];
    __shared__ float sm_wdot[4];
    __shared__ float sm_m;
    __shared__ float sm_l;

    const bf16_t* q_vec = qkv_bf16 + static_cast<size_t>(q_idx) * qkv_stride +
                          (0u * num_heads + h) * head_dim;
    if (tid < head_dim) {
        sm_q[tid]   = apply_2d_axial_rope_elem(q_vec, tid, head_dim, q_py, q_px, rope_theta);
        sm_out[tid] = 0.0f;
    }
    if (tid == 0u) {
        sm_m = -INFINITY;
        sm_l = 0.0f;
    }
    __syncthreads();

    const uint32_t warp_id = tid >> 5u;
    const uint32_t lane    = tid & 31u;
    const uint32_t frame_begin = tf * spatial_tokens;
    const uint32_t frame_end   = frame_begin + spatial_tokens;

    for (uint32_t k_idx = frame_begin; k_idx < frame_end; ++k_idx) {
        const uint32_t k_rem = k_idx - frame_begin;
        const uint32_t k_py  = k_rem / grid_w;
        const uint32_t k_px  = k_rem % grid_w;

        const bf16_t* k_vec = qkv_bf16 + static_cast<size_t>(k_idx) * qkv_stride +
                              (1u * num_heads + h) * head_dim;
        const bf16_t* v_vec = qkv_bf16 + static_cast<size_t>(k_idx) * qkv_stride +
                              (2u * num_heads + h) * head_dim;

        float prod = 0.0f;
        if (tid < head_dim) {
            const float kv_rot = apply_2d_axial_rope_elem(k_vec, tid, head_dim, k_py, k_px, rope_theta);
            prod = sm_q[tid] * kv_rot;
        }
        const float wsum = sm121::warp_sum_f32(prod);
        if (lane == 0u) sm_wdot[warp_id] = wsum;
        __syncthreads();

        if (tid == 0u) {
            const float logit = (sm_wdot[0] + sm_wdot[1] + sm_wdot[2] + sm_wdot[3]) * scale;
            const float m_old = sm_m;
            const float m_new = fmaxf(m_old, logit);
            const float resc  = (m_old == -INFINITY) ? 0.0f : expf(m_old - m_new);
            const float p_new = expf(logit - m_new);
            sm_m = m_new;
            sm_l = sm_l * resc + p_new;
            sm_wdot[0] = resc;
            sm_wdot[1] = p_new;
        }
        __syncthreads();

        if (tid < head_dim) {
            sm_out[tid] = sm_out[tid] * sm_wdot[0] + sm_wdot[1] * v_vec[tid].to_float();
        }
        __syncthreads();
    }

    if (tid < head_dim) {
        const float inv_l = (sm_l > 0.0f) ? (1.0f / sm_l) : 0.0f;
        out_attn_bf16[(static_cast<size_t>(q_idx) * num_heads + h) * head_dim + tid] =
            bf16_t::from_float(sm_out[tid] * inv_l);
    }
}

/* Temporal pooling + 2x2 spatial patch merge (sd2_tpool -> 4 * vt_hidden) for PatchMergerMLPV2 */
__global__ void s16_patch_merger_2x2_tpool_kernel(
    const bf16_t* __restrict__ vit_tokens,
    bf16_t* __restrict__ out_merged_4x,
    uint32_t temporal_frames,
    uint32_t grid_h,
    uint32_t grid_w,
    uint32_t vt_hidden)
{
    const uint32_t merged_h    = grid_h >> 1u;
    const uint32_t merged_w    = grid_w >> 1u;
    const uint32_t num_merged  = merged_h * merged_w;
    const uint32_t m_idx       = blockIdx.x;
    if (m_idx >= num_merged || temporal_frames == 0u) return;

    const uint32_t my = m_idx / merged_w;
    const uint32_t mx = m_idx % merged_w;
    const float inv_t = 1.0f / static_cast<float>(temporal_frames);

    for (uint32_t sub = 0u; sub < 4u; ++sub) {
        const uint32_t dy = sub >> 1u;
        const uint32_t dx = sub & 1u;
        const uint32_t py = my * 2u + dy;
        const uint32_t px = mx * 2u + dx;

        for (uint32_t c = threadIdx.x; c < vt_hidden; c += blockDim.x) {
            float t_sum = 0.0f;
            for (uint32_t tf = 0u; tf < temporal_frames; ++tf) {
                const size_t src_off =
                    ((static_cast<size_t>(tf) * grid_h + py) * grid_w + px) * vt_hidden + c;
                t_sum += vit_tokens[src_off].to_float();
            }
            out_merged_4x[(static_cast<size_t>(m_idx) * 4u + sub) * vt_hidden + c] =
                bf16_t::from_float(t_sum * inv_t);
        }
    }
}

/* ============================================================================
 * 3B. 16-Way Vocab-Sharded sm_121a Fused Stochastic Sampling & Tree Verification
 *
 *   Eliminates the 2.68 GB/step full-vocab PAIR_AG16 host bottleneck at T > 0:
 *     1. Fast Path (`top_p >= 1.0 && top_k <= 0`):
 *        After applying penalties and grammar, gather the eligible maxima
 *        (4 B/row per rank). Score (logit - global_max) / T - ln(-ln(U))
 *        and gather one 8 B winner per row per rank.
 *     2. Nucleus / Top-K Path (`0 < top_p < 1 || top_k > 0`):
 *        Radix selection resolves the exact candidate and tie cutoff over all
 *        shards. The GPU then runs `kSharedGumbel` or Point-Mass Sequential
 *        Residual Telescoping (`kBlockVerify` / `kOtFork`) on GPU, emitting only
 *        `32 B/slot` `GpuTreeVerifyOutcome`!
 * ============================================================================ */

__global__ void s16_gpu_sharded_penalty_grammar_gumbel_max_kernel(
    const float* __restrict__ local_logits,
    const uint32_t* __restrict__ slot_gen_counts_loc,
    const int32_t* __restrict__ row_slot_ids,
    const int32_t* __restrict__ row_ancestor_tokens,
    const uint32_t* __restrict__ row_ancestor_lens,
    const uint32_t* __restrict__ grammar_allowed_bits,
    const uint8_t* __restrict__ row_grammar_armed,
    const uint8_t* __restrict__ row_grammar_any_glob,
    const uint64_t* __restrict__ row_philox_seeds,
    const uint64_t* __restrict__ row_philox_steps,
    const uint64_t* __restrict__ row_seq_positions,
    const float* __restrict__ row_temperatures,
    const float* __restrict__ row_maxima,
    const float* __restrict__ row_freq_penalties,
    const float* __restrict__ row_pres_penalties,
    ShardedGumbelWinner* __restrict__ out_winners,
    uint32_t M,
    uint32_t V_local,
    uint32_t vocab_offset,
    uint32_t grammar_words_per_row,
    int32_t eos_token_id)
{
    __shared__ ShardedGumbelMaxSmem smem;
    static_assert(sizeof(ShardedGumbelMaxSmem) <= 101376, "GB10 sm_121a 99 KiB SMEM limit");

    const uint32_t m = blockIdx.x;
    if (m >= M || V_local == 0u) return;

    const uint32_t tid     = threadIdx.x; /* 256 threads = 8 warps */
    const uint32_t warp_id = tid >> 5u;
    const uint32_t lane    = tid & 31u;

    const uint32_t anc_len = (row_ancestor_lens != nullptr)
                                 ? min(row_ancestor_lens[m], 32u)
                                 : 0u;
    if (tid < 32u) {
        smem.anc_toks[tid] = (tid < anc_len && row_ancestor_tokens != nullptr)
                                 ? row_ancestor_tokens[static_cast<size_t>(m) * 32u + tid]
                                 : -1;
    }

    const bool g_armed = (grammar_allowed_bits != nullptr) &&
                         ((row_grammar_armed == nullptr) || (row_grammar_armed[m] != 0u));
    const uint32_t* g_row = g_armed
        ? (grammar_allowed_bits + static_cast<size_t>(m) * grammar_words_per_row)
        : nullptr;

    /* Detect dead grammar state (0 allowed bits -> fail closed strictly to eos_token_id!) */
    uint32_t loc_any = 0u;
    if (g_armed && row_grammar_any_glob == nullptr) {
        for (uint32_t w = tid; w < grammar_words_per_row; w += blockDim.x) {
            loc_any |= g_row[w];
        }
        #pragma unroll
        for (int off = 16; off > 0; off >>= 1) {
            loc_any |= __shfl_xor_sync(0xFFFFFFFFu, loc_any, off);
        }
        if (lane == 0u) smem.warp_any_allowed[warp_id] = loc_any;
    }
    __syncthreads();

    if (tid == 0u) {
        if (!g_armed) {
            smem.any_allowed = 1u;
        } else if (row_grammar_any_glob != nullptr) {
            smem.any_allowed = (row_grammar_any_glob[m] != 0u) ? 1u : 0u;
        } else {
            uint32_t acc = 0u;
            for (uint32_t w = 0u; w < 8u; ++w) acc |= smem.warp_any_allowed[w];
            smem.any_allowed = (acc != 0u) ? 1u : 0u;
        }
    }
    __syncthreads();

    const bool dead_grammar = g_armed && (smem.any_allowed == 0u);
    const int32_t slot_id   = (row_slot_ids != nullptr) ? row_slot_ids[m] : 0;
    const uint32_t* base_counts =
        (slot_gen_counts_loc != nullptr && slot_id >= 0)
            ? (slot_gen_counts_loc + static_cast<size_t>(slot_id) * V_local)
            : nullptr;

    const float temp     = (row_temperatures != nullptr && row_temperatures[m] > 0.0f)
                               ? row_temperatures[m]
                               : 1.0f;
    const double inv_t   = 1.0 / static_cast<double>(temp);
    const float freq_pen = (row_freq_penalties != nullptr) ? row_freq_penalties[m] : 0.0f;
    const float pres_pen = (row_pres_penalties != nullptr) ? row_pres_penalties[m] : 0.0f;
    const uint64_t step_seed =
        dev_derive_philox_step_seed(row_philox_seeds[m], row_philox_steps[m]);
    const uint64_t seq_pos = row_seq_positions[m];
    const float* logits_m  = local_logits + static_cast<size_t>(m) * V_local;

    constexpr uint32_t kDomainGumbel = 0x53313647u; /* "S16G" */
    float   best_val = -INFINITY;
    int32_t best_tok = -1;

    for (uint32_t v_loc = tid; v_loc < V_local; v_loc += blockDim.x) {
        const uint32_t global_v = vocab_offset + v_loc;
        const int32_t  gid_i32  = static_cast<int32_t>(global_v);

        if (g_armed) {
            if (dead_grammar) {
                if (gid_i32 != eos_token_id) continue;
            } else {
                const uint32_t w_idx = v_loc >> 5u;
                const uint32_t b_msk = 1u << (v_loc & 31u);
                if (w_idx >= grammar_words_per_row || (g_row[w_idx] & b_msk) == 0u) {
                    continue;
                }
            }
        }

        float lv = logits_m[v_loc];
        if (!(lv > -INFINITY && lv < INFINITY)) {
            if (dead_grammar && gid_i32 == eos_token_id) {
                lv = 0.0f;
            } else {
                continue;
            }
        }

        uint32_t cnt = (base_counts != nullptr) ? base_counts[v_loc] : 0u;
        for (uint32_t a = 0u; a < anc_len; ++a) {
            if (smem.anc_toks[a] == gid_i32) ++cnt;
        }
        if (cnt > 0u) {
            lv -= (freq_pen * static_cast<float>(cnt) + pres_pen);
        }

        /* Unnormalized Philox4x32-10 Gumbel-Max: ZERO exp() / softmax! */
        const double u = dev_philox4x32_uniform_f64(step_seed, seq_pos, global_v, kDomainGumbel);
        // A common offset keeps equal maxima distinguishable even at tiny T.
        const float g_score = centered_gumbel_score(lv, row_maxima[m], inv_t, -log(-log(u)));

        if (g_score > best_val ||
            (g_score == best_val && (best_tok < 0 || gid_i32 < best_tok))) {
            best_val = g_score;
            best_tok = gid_i32;
        }
    }

    #pragma unroll
    for (int off = 16; off > 0; off >>= 1) {
        const float   o_val = __shfl_xor_sync(0xFFFFFFFFu, best_val, off);
        const int32_t o_tok = __shfl_xor_sync(0xFFFFFFFFu, best_tok, off);
        if (o_val > best_val ||
            (o_val == best_val && o_tok >= 0 && (best_tok < 0 || o_tok < best_tok))) {
            best_val = o_val;
            best_tok = o_tok;
        }
    }
    if (lane == 0u) {
        smem.warp_best_val[warp_id] = best_val;
        smem.warp_best_tok[warp_id] = best_tok;
    }
    __syncthreads();

    if (tid == 0u) {
        float   cta_val = -INFINITY;
        int32_t cta_tok = -1;
        for (uint32_t w = 0u; w < 8u; ++w) {
            const float   wv = smem.warp_best_val[w];
            const int32_t wt = smem.warp_best_tok[w];
            if (wv > cta_val ||
                (wv == cta_val && wt >= 0 && (cta_tok < 0 || wt < cta_tok))) {
                cta_val = wv;
                cta_tok = wt;
            }
        }
        out_winners[m].best_gumbel = cta_val;
        out_winners[m].best_tok    = cta_tok;
    }
}

__device__ __forceinline__ uint32_t dev_extract_root_to_leaf_path(
    const WireTreeCmd& tree,
    uint16_t leaf_idx,
    uint16_t* out_path)
{
    if (leaf_idx >= tree.num_nodes) return 0u;
    uint32_t len = 0u;
    int16_t cur = static_cast<int16_t>(leaf_idx);
    while (cur >= 0 && len < kMaxWireTreeNodes) {
        ++len;
        cur = tree.nodes[cur].parent_idx;
    }
    cur = static_cast<int16_t>(leaf_idx);
    for (uint32_t s = 0u; s < len && cur >= 0; ++s) {
        out_path[len - 1u - s] = static_cast<uint16_t>(cur);
        cur = tree.nodes[cur].parent_idx;
    }
    return len;
}

// Normalize the masked, penalized local logits once, using the global maximum.
// Subsequent digits reuse these FP32 scores. A per-warp histogram avoids a
// block-wide atomic hotspot when most scores share the same high-order bits.
__global__ void s16_gpu_sharded_nucleus_radix_kernel(
    float* __restrict__ scores, const float* __restrict__ row_max, float temperature,
    const NucleusRadixRow* __restrict__ state, NucleusRadixBins* __restrict__ local,
    uint32_t vocab_local, uint32_t vocab_offset, uint32_t id_bits, uint32_t shift, bool mass,
    const NucleusSampling* __restrict__ params)
{
    __shared__ double hist[8][kNucleusBins];
    static_assert(sizeof(hist) <= 101376, "GB10 sm_121a 99 KiB SMEM limit");
    const uint32_t u = blockIdx.x;
    const uint32_t tid = threadIdx.x;
    const uint32_t warp = tid >> 5u;
    for (uint32_t b = tid & 31u; b < kNucleusBins; b += 32u) hist[warp][b] = 0;
    __syncwarp();
    const uint64_t prefix = state[u].prefix;
    const uint64_t limit = state[u].limit;
    const double inv_t = 1.0 / static_cast<double>(params ? params[u].temperature : temperature);
    float* row = scores + static_cast<size_t>(u) * vocab_local;
    for (uint32_t v = tid; v < vocab_local; v += blockDim.x) {
        float z = row[v];
        const uint32_t global_v = vocab_offset + v;
        if (row_max) {
            const float mx = row_max[u];
            if (mx > -INFINITY) {
                const double centered = (static_cast<double>(z) - mx) * inv_t;
                z = centered < -87.0 ? -INFINITY : static_cast<float>(centered);
            } else {
                z = global_v == 0u ? 0.0f : -INFINITY;
            }
            row[v] = z;
        }
        if (!local || !(z > -INFINITY)) continue;
        const uint64_t key = (static_cast<uint64_t>(__float_as_uint(fabsf(z))) << id_bits) | global_v;
        if (key > limit || ((key ^ prefix) >> (shift + kNucleusDigitBits))) continue;
        const uint32_t b = static_cast<uint32_t>(key >> shift) & (kNucleusBins - 1u);
        atomicAdd(&hist[warp][b], mass ? exp(static_cast<double>(z)) : 1.0);
    }
    __syncthreads();
    if (local && tid < kNucleusBins) {
        double sum = 0;
        #pragma unroll
        for (uint32_t w = 0; w < 8u; ++w) sum += hist[w][tid];
        local[u].bins[tid] = sum;
    }
}

__global__ void s16_gpu_sharded_nucleus_tree_verify_kernel(
    const WireTreeCmd* __restrict__ d_tree_cmd,
    const float* __restrict__ local_logits,
    const uint32_t* __restrict__ base_gen_counts_loc,
    const uint32_t* __restrict__ grammar_allowed_bits,
    const uint8_t* __restrict__ node_grammar_armed,
    const uint8_t* __restrict__ node_grammar_any_glob,
    const float* __restrict__ pivot_lo,
    const float* __restrict__ pivot_hi,
    const float* __restrict__ global_tau_thresholds,
    const int32_t* __restrict__ global_max_tie_ids,
    const float* __restrict__ global_kept_sum_exp,
    const float* __restrict__ global_child_probs,
    const ShardedGumbelWinner* __restrict__ ag16_kept_winners,
    const ShardedGumbelWinner* __restrict__ ag16_resid_winners,
    ShardedNucleusAr16Summary* __restrict__ out_ar16_summaries,
    ShardedGumbelWinner* __restrict__ out_local_kept_winners,
    ShardedGumbelWinner* __restrict__ out_local_resid_winners,
    GpuTreeVerifyOutcome* __restrict__ out_outcome_32b,
    uint32_t num_nodes,
    uint32_t V_local,
    uint32_t vocab_offset,
    uint32_t grammar_words_per_row,
    int32_t top_k,
    int32_t eos_token_id,
    float frequency_penalty,
    float presence_penalty,
    uint32_t phase)
{
    __shared__ ShardedNucleusVerifySmem smem;
    static_assert(sizeof(ShardedNucleusVerifySmem) <= 101376, "GB10 sm_121a 99 KiB SMEM limit");

    if (d_tree_cmd == nullptr || num_nodes == 0u) return;
    const WireTreeCmd& tree = *d_tree_cmd;
    const uint32_t W        = min(static_cast<uint32_t>(tree.num_nodes), min(num_nodes, 32u));
    const uint32_t tid      = threadIdx.x; /* 256 threads = 8 warps */
    const uint32_t warp_id  = tid >> 5u;
    const uint32_t lane     = tid & 31u;

    constexpr uint32_t kDomainGumbel   = 0x53313647u; /* "S16G" */
    constexpr uint32_t kDomainUniform  = 0x42565531u; /* "BVU1" */
    constexpr uint32_t kDomainBlockU   = 0x424C4B55u; /* "BLKU" */
    constexpr uint32_t kDomainResidual = 0x42565231u; /* "BVR1" */

    /* Phase 1: Single-CTA GPU Speculative Tree Walk emitting 32 B/slot GpuTreeVerifyOutcome! */
    if (phase == 1u) {
        if (blockIdx.x != 0u || tid != 0u || out_outcome_32b == nullptr) return;

        const auto mode       = static_cast<SpecVerifyMode>(tree.verify_mode);
        const uint64_t s_seed = dev_derive_philox_step_seed(tree.philox_seed, tree.philox_step);
        const uint32_t c_dom  = (mode == SpecVerifyMode::kBlockVerify) ? kDomainBlockU : kDomainUniform;

        uint16_t* subtree_sz = smem.p1_subtree_sz;
        for (uint32_t i = 0u; i < 32u; ++i) subtree_sz[i] = 0u;
        if (mode == SpecVerifyMode::kBlockVerify) {
            for (int i = static_cast<int>(W) - 1; i >= 0; --i) {
                subtree_sz[i] = static_cast<uint16_t>(subtree_sz[i] + 1u);
                const int16_t p = tree.nodes[i].parent_idx;
                if (p >= 0 && static_cast<uint32_t>(p) < W) {
                    subtree_sz[p] = static_cast<uint16_t>(subtree_sz[p] + subtree_sz[i]);
                }
            }
        }

        auto reduce_ag16 = [](const ShardedGumbelWinner* arr16) -> ShardedGumbelWinner {
            ShardedGumbelWinner best{-INFINITY, 0};
            if (arr16 == nullptr) return best;
            bool has_any = false;
            for (uint32_t r = 0u; r < 16u; ++r) {
                const ShardedGumbelWinner w = arr16[r];
                if (w.best_tok < 0) continue;
                if (!has_any || w.best_gumbel > best.best_gumbel ||
                    (w.best_gumbel == best.best_gumbel && w.best_tok < best.best_tok)) {
                    best    = w;
                    has_any = true;
                }
            }
            return best;
        };

        uint16_t cur_node  = 0u;
        int32_t  bonus_tok = 0;
        float    bonus_lp  = 0.0f;

        while (true) {
            uint16_t* children = smem.p1_children;
            uint32_t n_ch = 0u;
            for (uint16_t c = static_cast<uint16_t>(cur_node + 1u); c < W; ++c) {
                if (tree.nodes[c].parent_idx == static_cast<int16_t>(cur_node)) {
                    children[n_ch++] = c;
                }
            }

            if (mode == SpecVerifyMode::kSharedGumbel) {
                const ShardedGumbelWinner win =
                    reduce_ag16(ag16_kept_winners != nullptr ? (ag16_kept_winners + cur_node * 16u) : nullptr);
                int32_t matched = -1;
                for (uint32_t j = 0u; j < n_ch; ++j) {
                    if (tree.nodes[children[j]].token_id == win.best_tok) {
                        matched = static_cast<int32_t>(children[j]);
                        break;
                    }
                }
                if (matched >= 0) {
                    cur_node = static_cast<uint16_t>(matched);
                    continue;
                }
                bonus_tok = win.best_tok;
                bonus_lp  = win.best_gumbel;
                break;
            }

            /* kBlockVerify / kOtFork: Point-Mass Sequential Residual Telescoping on GPU */
            if (n_ch == 0u) {
                ShardedGumbelWinner win =
                    reduce_ag16(ag16_resid_winners != nullptr ? (ag16_resid_winners + cur_node * 16u) : nullptr);
                if (win.best_tok < 0) {
                    win = reduce_ag16(ag16_kept_winners != nullptr ? (ag16_kept_winners + cur_node * 16u) : nullptr);
                }
                bonus_tok = win.best_tok;
                bonus_lp  = win.best_gumbel;
                break;
            }

            if (mode == SpecVerifyMode::kBlockVerify && n_ch > 1u) {
                for (uint32_t a = 0u; a < n_ch; ++a) {
                    for (uint32_t b = a + 1u; b < n_ch; ++b) {
                        const uint16_t ca = children[a];
                        const uint16_t cb = children[b];
                        if (subtree_sz[cb] > subtree_sz[ca] ||
                            (subtree_sz[cb] == subtree_sz[ca] && cb < ca)) {
                            children[a] = cb;
                            children[b] = ca;
                        }
                    }
                }
            }

            const uint64_t seq_pos =
                static_cast<uint64_t>(tree.base_pos) + tree.nodes[cur_node].depth;
            const float* c_probs =
                (global_child_probs != nullptr) ? (global_child_probs + cur_node * 32u) : nullptr;

            double   rem            = 1.0;
            int32_t  accepted_child = -1;
            int32_t  last_pos_child = -1;
            int32_t* tested_toks    = smem.p1_tested_toks;
            uint32_t n_tested       = 0u;

            for (uint32_t j = 0u; j < n_ch; ++j) {
                const uint16_t c   = children[j];
                const int32_t  tok = tree.nodes[c].token_id;
                bool dup = false;
                for (uint32_t k = 0u; k < n_tested; ++k) {
                    if (tested_toks[k] == tok) {
                        dup = true;
                        break;
                    }
                }
                if (dup) continue;
                tested_toks[n_tested++] = tok;

                const double pc = (c_probs != nullptr) ? static_cast<double>(c_probs[c]) : 0.0;
                if (pc <= 0.0) continue;
                last_pos_child = static_cast<int32_t>(c);
                if (rem <= 1e-12) {
                    accepted_child = static_cast<int32_t>(c);
                    break;
                }
                const double raw_a = pc / rem;
                const double alpha = (raw_a > 1.0) ? 1.0 : ((raw_a < 0.0) ? 0.0 : raw_a);
                const double u_d   = dev_philox4x32_uniform_f64(
                    s_seed, seq_pos, static_cast<uint32_t>(c), c_dom);
                if (u_d < alpha) {
                    accepted_child = static_cast<int32_t>(c);
                    break;
                }
                rem = (rem > pc) ? (rem - pc) : 0.0;
            }

            if (accepted_child >= 0) {
                cur_node = static_cast<uint16_t>(accepted_child);
                continue;
            }

            const ShardedGumbelWinner r_win =
                reduce_ag16(ag16_resid_winners != nullptr ? (ag16_resid_winners + cur_node * 16u) : nullptr);
            if (rem <= 1e-7 && r_win.best_tok < 0 && last_pos_child >= 0) {
                cur_node = static_cast<uint16_t>(last_pos_child);
                continue;
            }
            if (r_win.best_tok >= 0) {
                bonus_tok = r_win.best_tok;
                bonus_lp  = r_win.best_gumbel;
            } else {
                const ShardedGumbelWinner k_win =
                    reduce_ag16(ag16_kept_winners != nullptr ? (ag16_kept_winners + cur_node * 16u) : nullptr);
                bonus_tok = k_win.best_tok;
                bonus_lp  = k_win.best_gumbel;
            }
            break;
        }

        uint16_t* path = smem.p1_path;
        const uint32_t tau = dev_extract_root_to_leaf_path(tree, cur_node, path);
        uint32_t pmask = 0u;
        for (uint32_t s = 0u; s < tau; ++s) {
            pmask |= (1u << path[s]);
        }

        GpuTreeVerifyOutcome res{};
        res.accepted_leaf_idx  = cur_node;
        res.committed_count    = static_cast<uint16_t>(tau);
        res.accepted_path_mask = pmask;
        res.bonus_token_id     = bonus_tok;
        res.accepted_logprob   = bonus_lp;
        res.philox_step_used   = tree.philox_step;
        res.slot               = tree.slot;
        res.flags              = static_cast<uint32_t>(tree.verify_mode);
        *out_outcome_32b       = res;
        return;
    }

    /* Phase 0: Per-Node Local Transform + 64 B/row 16-Bin AR16 Summary & Local Kept/Resid Winners */
    const uint32_t u = blockIdx.x;
    if (u >= W || V_local == 0u || local_logits == nullptr) return;
    (void)top_k;

    /* Reconstruct root -> u draft ancestor tokens (excluding root node 0 anchor) */
    if (tid == 0u) {
        uint16_t* path = smem.p1_path;
        const uint32_t plen = dev_extract_root_to_leaf_path(tree, static_cast<uint16_t>(u), path);
        const uint32_t alen = (plen > 1u) ? (plen - 1u) : 0u;
        for (uint32_t i = 0u; i < 32u; ++i) {
            smem.anc_toks[i] = (i < alen) ? tree.nodes[path[i + 1u]].token_id : -1;
        }
        smem.tau_threshold    = (global_tau_thresholds != nullptr) ? global_tau_thresholds[u] : -INFINITY;
        smem.max_tie_global_v = (global_max_tie_ids != nullptr)    ? global_max_tie_ids[u]    : 0x7FFFFFFF;
    }
    if (tid < 16u) smem.bin_acc[tid] = 0.0f;

    const bool g_armed = (grammar_allowed_bits != nullptr) &&
                         ((node_grammar_armed == nullptr) || (node_grammar_armed[u] != 0u));
    const uint32_t* g_row = g_armed
        ? (grammar_allowed_bits + static_cast<size_t>(u) * grammar_words_per_row)
        : nullptr;

    uint32_t loc_any = 0u;
    if (g_armed && node_grammar_any_glob == nullptr) {
        for (uint32_t w = tid; w < grammar_words_per_row; w += blockDim.x) loc_any |= g_row[w];
        #pragma unroll
        for (int off = 16; off > 0; off >>= 1) loc_any |= __shfl_xor_sync(0xFFFFFFFFu, loc_any, off);
        if (lane == 0u) smem.warp_any_allowed[warp_id] = loc_any;
    }
    __syncthreads();

    if (tid == 0u) {
        if (!g_armed) {
            smem.any_allowed = 1u;
        } else if (node_grammar_any_glob != nullptr) {
            smem.any_allowed = (node_grammar_any_glob[u] != 0u) ? 1u : 0u;
        } else {
            uint32_t acc = 0u;
            for (uint32_t w = 0u; w < 8u; ++w) acc |= smem.warp_any_allowed[w];
            smem.any_allowed = (acc != 0u) ? 1u : 0u;
        }
    }
    __syncthreads();

    const bool   dead_grammar = g_armed && (smem.any_allowed == 0u);
    const float  inv_temp     = (tree.temperature > 0.0f) ? (1.0f / tree.temperature) : 1.0f;
    const float* row_l        = local_logits + static_cast<size_t>(u) * V_local;

    auto eval_transformed = [&](uint32_t v_loc, float& out_z) -> bool {
        const int32_t gid = static_cast<int32_t>(vocab_offset + v_loc);
        if (g_armed) {
            if (dead_grammar) {
                if (gid != eos_token_id) return false;
            } else {
                const uint32_t wi = v_loc >> 5u;
                if (wi >= grammar_words_per_row || (g_row[wi] & (1u << (v_loc & 31u))) == 0u) {
                    return false;
                }
            }
        }
        float lv = row_l[v_loc];
        if (!(lv > -INFINITY && lv < INFINITY)) {
            if (dead_grammar && gid == eos_token_id) {
                lv = 0.0f;
            } else {
                return false;
            }
        }
        uint32_t cnt = (base_gen_counts_loc != nullptr) ? base_gen_counts_loc[v_loc] : 0u;
        for (uint32_t a = 0u; a < 32u; ++a) {
            const int32_t at = smem.anc_toks[a];
            if (at < 0) break;
            if (at == gid) ++cnt;
        }
        if (cnt > 0u) {
            lv -= (frequency_penalty * static_cast<float>(cnt) + presence_penalty);
        }
        out_z = lv * inv_temp;
        return true;
    };

    /* Pass 1: Local max over transformed shard logits */
    float lmax = -INFINITY;
    for (uint32_t v_loc = tid; v_loc < V_local; v_loc += blockDim.x) {
        float z = -INFINITY;
        if (eval_transformed(v_loc, z) && z > lmax) lmax = z;
    }
    #pragma unroll
    for (int off = 16; off > 0; off >>= 1) {
        const float o = __shfl_xor_sync(0xFFFFFFFFu, lmax, off);
        if (o > lmax) lmax = o;
    }
    if (lane == 0u) smem.warp_max[warp_id] = lmax;
    __syncthreads();

    if (tid == 0u) {
        float m_best = -INFINITY;
        for (uint32_t w = 0u; w < 8u; ++w) {
            if (smem.warp_max[w] > m_best) m_best = smem.warp_max[w];
        }
        smem.row_max_logit = m_best;
    }
    __syncthreads();

    const float m_ref = (pivot_hi != nullptr) ? pivot_hi[u] : smem.row_max_logit;
    const float p_lo  = (pivot_lo != nullptr) ? pivot_lo[u] : (m_ref - 24.0f);
    const float p_hi  = (pivot_hi != nullptr) ? pivot_hi[u] : (m_ref + 1e-5f);
    const float inv_w = (p_hi > p_lo) ? (16.0f / (p_hi - p_lo)) : 1.0f;

    /* Pass 2: Populate 64 B/row 16-bin exp-mass summary + kept & non-child residual Gumbel winners */
    const float   tau_cut = smem.tau_threshold;
    const int32_t tie_lim = smem.max_tie_global_v;
    (void)global_kept_sum_exp; // Child probabilities come from the reduced partition in phase 1.

    const uint64_t step_seed = dev_derive_philox_step_seed(tree.philox_seed, tree.philox_step);
    const uint64_t seq_pos   = static_cast<uint64_t>(tree.base_pos) + tree.nodes[u].depth;

    float   kept_best_sc  = -INFINITY;
    int32_t kept_best_id  = -1;
    float   resid_best_sc = -INFINITY;
    int32_t resid_best_id = -1;

    for (uint32_t v_loc = tid; v_loc < V_local; v_loc += blockDim.x) {
        float z = -INFINITY;
        if (!eval_transformed(v_loc, z)) continue;

        const uint32_t global_v = vocab_offset + v_loc;
        const int32_t  gid      = static_cast<int32_t>(global_v);
        const bool is_kept = (z > tau_cut) || (z == tau_cut && gid <= tie_lim);
        if (!is_kept) continue;
        if (out_ar16_summaries && z <= p_hi && z >= p_lo) {
            const int b = min(15, static_cast<int>((p_hi - z) * inv_w));
            atomicAdd(&smem.bin_acc[b], expf(z - m_ref));
        }

        /* Check if global_v is one of cur_node u's direct speculative children */
        bool is_child = false;
        for (uint16_t c = static_cast<uint16_t>(u + 1u); out_local_resid_winners && c < W; ++c) {
            if (tree.nodes[c].parent_idx == static_cast<int16_t>(u) &&
                tree.nodes[c].token_id == gid) {
                is_child = true;
                break;
            }
        }

        const double uk  = dev_philox4x32_uniform_f64(step_seed, seq_pos, global_v, kDomainGumbel);
        const float  sck = static_cast<float>(static_cast<double>(z) - log(-log(uk)));
        if (sck > kept_best_sc ||
            (sck == kept_best_sc && (kept_best_id < 0 || gid < kept_best_id))) {
            kept_best_sc = sck;
            kept_best_id = gid;
        }

        if (out_local_resid_winners && !is_child) {
            const double ur  = dev_philox4x32_uniform_f64(step_seed, seq_pos, global_v, kDomainResidual);
            const float  scr = static_cast<float>(static_cast<double>(z) - log(-log(ur)));
            if (scr > resid_best_sc ||
                (scr == resid_best_sc && (resid_best_id < 0 || gid < resid_best_id))) {
                resid_best_sc = scr;
                resid_best_id = gid;
            }
        }
    }

    /* Reduce kept_best across CTA */
    #pragma unroll
    for (int off = 16; off > 0; off >>= 1) {
        const float   ov = __shfl_xor_sync(0xFFFFFFFFu, kept_best_sc, off);
        const int32_t oi = __shfl_xor_sync(0xFFFFFFFFu, kept_best_id, off);
        if (ov > kept_best_sc ||
            (ov == kept_best_sc && oi >= 0 && (kept_best_id < 0 || oi < kept_best_id))) {
            kept_best_sc = ov;
            kept_best_id = oi;
        }
    }
    if (lane == 0u) {
        smem.warp_best_sc[warp_id] = kept_best_sc;
        smem.warp_best_id[warp_id] = kept_best_id;
    }
    __syncthreads();

    if (tid == 0u && out_local_kept_winners != nullptr) {
        float   bv = -INFINITY;
        int32_t bi = -1;
        for (uint32_t w = 0u; w < 8u; ++w) {
            const float   wv = smem.warp_best_sc[w];
            const int32_t wi = smem.warp_best_id[w];
            if (wv > bv || (wv == bv && wi >= 0 && (bi < 0 || wi < bi))) {
                bv = wv;
                bi = wi;
            }
        }
        out_local_kept_winners[u] = ShardedGumbelWinner{bv, bi};
    }
    if (!out_local_resid_winners && !out_ar16_summaries) return;
    __syncthreads();

    /* Reduce resid_best across CTA */
    #pragma unroll
    for (int off = 16; off > 0; off >>= 1) {
        const float   ov = __shfl_xor_sync(0xFFFFFFFFu, resid_best_sc, off);
        const int32_t oi = __shfl_xor_sync(0xFFFFFFFFu, resid_best_id, off);
        if (ov > resid_best_sc ||
            (ov == resid_best_sc && oi >= 0 && (resid_best_id < 0 || oi < resid_best_id))) {
            resid_best_sc = ov;
            resid_best_id = oi;
        }
    }
    if (lane == 0u) {
        smem.warp_best_sc[warp_id] = resid_best_sc;
        smem.warp_best_id[warp_id] = resid_best_id;
    }
    __syncthreads();

    if (tid == 0u && out_local_resid_winners != nullptr) {
        float   bv = -INFINITY;
        int32_t bi = -1;
        for (uint32_t w = 0u; w < 8u; ++w) {
            const float   wv = smem.warp_best_sc[w];
            const int32_t wi = smem.warp_best_id[w];
            if (wv > bv || (wv == bv && wi >= 0 && (bi < 0 || wi < bi))) {
                bv = wv;
                bi = wi;
            }
        }
        out_local_resid_winners[u] = ShardedGumbelWinner{bv, bi};
    }

    if (tid < 16u && out_ar16_summaries != nullptr) {
        out_ar16_summaries[u].bins[tid] = smem.bin_acc[tid];
    }
}

/* ============================================================================
 * 4. Host-Callable CUDA Launch Wrappers
 * ============================================================================ */

cudaError_t launch_certified_lmhead_2stage(
    const bf16_t* d_x_bf16,
    const bf16_t* d_lmhead_bf16,
    const mxfp4_e2m1x2_t* d_wt_packed,
    const ue8m0_t* d_wt_scales_rm,
    const float* d_w_tilde_l2_up,
    const float* d_w_resid_l2_up,
    float* d_scratch_ub,
    int32_t* d_scratch_survivors,
    uint32_t* d_scratch_surv_counts,
    float* d_scratch_thresholds,
    int32_t* d_out_best_ids,
    float* d_out_best_scores,
    uint32_t M,
    uint32_t V_local,
    uint32_t hidden_dim,
    uint32_t vocab_offset,
    cudaStream_t stream)
{
    if (M == 0u || V_local == 0u) return cudaSuccess;
    const dim3 s1_grid((V_local + 63u) / 64u, M, 1u);
    S16_LAUNCH_KERNEL(
        s16_lmhead_cert_stage1_bounds_kernel, s1_grid, 256u, 0u, stream,
        d_x_bf16, d_wt_packed, d_wt_scales_rm,
        d_w_tilde_l2_up, d_w_resid_l2_up,
        d_scratch_ub, nullptr, M, V_local, hidden_dim);
    const cudaError_t err = cudaGetLastError();
    if (err != cudaSuccess) return err;

    S16_LAUNCH_KERNEL(
        s16_lmhead_cert_seed_filter_and_exact_bf16_kernel, M, 256u, 0u, stream,
        d_x_bf16, d_lmhead_bf16, d_scratch_ub,
        d_scratch_thresholds, d_scratch_survivors, d_scratch_surv_counts,
        d_out_best_ids, d_out_best_scores,
        M, V_local, hidden_dim, vocab_offset);
    return cudaGetLastError();
}

cudaError_t launch_dspark_swa_block7_and_markov(
    const bf16_t* d_q_bf16,
    const bf16_t* d_k_bf16,
    const bf16_t* d_v_bf16,
    const bf16_t* d_q_norm_w,
    const bf16_t* d_k_norm_w,
    bf16_t* d_k_cache,
    bf16_t* d_v_cache,
    bf16_t* d_out_attn_bf16,
    uint32_t ctx_len,
    uint32_t local_q_heads,
    uint32_t local_kv_heads,
    uint32_t sliding_window,
    float rope_theta,
    float norm_eps,
    cudaStream_t stream)
{
    if (local_q_heads == 0u) return cudaSuccess;
    constexpr uint32_t kBlockToks = S16_DSPARK_BLOCK_SIZE; /* 7 */
    const dim3 rope_block(32u, 4u, 1u);
    S16_LAUNCH_KERNEL(
        s16_dspark_qk_rmsnorm_rope1d_kernel, kBlockToks, rope_block, 0u, stream,
        d_q_bf16, d_k_bf16, d_v_bf16, d_q_norm_w, d_k_norm_w,
        d_out_attn_bf16, d_k_cache, d_v_cache,
        ctx_len, kBlockToks, local_q_heads, local_kv_heads, rope_theta, norm_eps);
    const cudaError_t err = cudaGetLastError();
    if (err != cudaSuccess) return err;

    const dim3 attn_grid(local_q_heads, kBlockToks, 1u);
    S16_LAUNCH_KERNEL(
        s16_dspark_swa2048_gqa_block7_kernel, attn_grid, 64u, 0u, stream,
        d_out_attn_bf16, d_k_cache, d_v_cache, d_out_attn_bf16,
        ctx_len, kBlockToks, local_q_heads, local_kv_heads, sliding_window);
    return cudaGetLastError();
}

cudaError_t launch_dspark_markov512_confidence(
    const float* d_base_logits,
    const bf16_t* d_h_draft,
    const bf16_t* d_markov_w1,
    const bf16_t* d_markov_w2,
    const bf16_t* d_conf_weight,
    const bf16_t* d_conf_bias,
    int32_t anchor_token_id,
    int32_t* d_out_draft_tokens,
    float* d_out_confidences,
    uint32_t V_local,
    uint32_t vocab_offset,
    uint32_t hidden_dim,
    uint32_t markov_rank,
    cudaStream_t stream)
{
    if (V_local == 0u) return cudaSuccess;
    S16_LAUNCH_KERNEL(
        s16_dspark_markov512_confidence_kernel, 1u, 256u, 0u, stream,
        d_base_logits, d_h_draft, d_markov_w1, d_markov_w2,
        d_conf_weight, d_conf_bias, anchor_token_id,
        d_out_draft_tokens, d_out_confidences,
        V_local, vocab_offset, hidden_dim, markov_rank);
    return cudaGetLastError();
}

cudaError_t launch_moonvit3d_patch_and_2drope_attn(
    const float* d_rgb_chw_t,
    const bf16_t* d_patch_conv_w,
    const bf16_t* d_pos_emb_2d,
    bf16_t* d_out_patches,
    uint32_t temporal_frames,
    uint32_t height_px,
    uint32_t width_px,
    uint32_t patch_size,
    uint32_t hidden_dim,
    cudaStream_t stream)
{
    if (temporal_frames == 0u || patch_size == 0u) return cudaSuccess;
    const uint32_t num_patches = temporal_frames * (height_px / patch_size) * (width_px / patch_size);
    if (num_patches == 0u) return cudaSuccess;
    S16_LAUNCH_KERNEL(
        s16_moonvit3d_patch_embed_posemb_kernel, num_patches, 256u, 0u, stream,
        d_rgb_chw_t, d_patch_conv_w, d_pos_emb_2d, d_out_patches,
        temporal_frames, height_px, width_px, patch_size, S16_VIT_POS_HEIGHT, hidden_dim);
    return cudaGetLastError();
}

cudaError_t launch_moonvit3d_2drope_mha(
    const bf16_t* d_qkv_bf16,
    bf16_t* d_out_attn_bf16,
    uint32_t temporal_frames,
    uint32_t grid_h,
    uint32_t grid_w,
    uint32_t num_heads,
    uint32_t head_dim,
    float rope_theta,
    cudaStream_t stream)
{
    const uint32_t total_patches = temporal_frames * grid_h * grid_w;
    if (total_patches == 0u || num_heads == 0u) return cudaSuccess;
    const dim3 grid(num_heads, total_patches, 1u);
    S16_LAUNCH_KERNEL(
        s16_moonvit3d_2drope_mha_kernel, grid, 128u, 0u, stream,
        d_qkv_bf16, d_out_attn_bf16,
        temporal_frames, grid_h, grid_w, num_heads, head_dim, rope_theta);
    return cudaGetLastError();
}

cudaError_t launch_patch_merger_2x2_and_scatter(
    const bf16_t* d_vit_tokens,
    bf16_t* d_out_merged_4x,
    uint32_t temporal_frames,
    uint32_t grid_h,
    uint32_t grid_w,
    uint32_t vt_hidden,
    cudaStream_t stream)
{
    const uint32_t num_merged = (grid_h >> 1u) * (grid_w >> 1u);
    if (num_merged == 0u || temporal_frames == 0u) return cudaSuccess;
    S16_LAUNCH_KERNEL(
        s16_patch_merger_2x2_tpool_kernel, num_merged, 256u, 0u, stream,
        d_vit_tokens, d_out_merged_4x, temporal_frames, grid_h, grid_w, vt_hidden);
    return cudaGetLastError();
}

cudaError_t launch_gpu_sharded_penalty_grammar_gumbel_max(
    const float* d_local_logits,
    const uint32_t* d_slot_gen_counts_loc,
    const int32_t* d_row_slot_ids,
    const int32_t* d_row_ancestor_tokens,
    const uint32_t* d_row_ancestor_lens,
    const uint32_t* d_grammar_allowed_bits,
    const uint8_t* d_row_grammar_armed,
    const uint8_t* d_row_grammar_any_glob,
    const uint64_t* d_row_philox_seeds,
    const uint64_t* d_row_philox_steps,
    const uint64_t* d_row_seq_positions,
    const float* d_row_temperatures,
    const float* d_row_maxima,
    const float* d_row_freq_penalties,
    const float* d_row_pres_penalties,
    ShardedGumbelWinner* d_out_winners,
    uint32_t M,
    uint32_t V_local,
    uint32_t vocab_offset,
    uint32_t grammar_words_per_row,
    int32_t eos_token_id,
    cudaStream_t stream)
{
    if (!M || !V_local || !d_local_logits || !d_row_philox_seeds || !d_row_philox_steps ||
        !d_row_seq_positions || !d_row_maxima || !d_out_winners) return cudaErrorInvalidValue;
    S16_LAUNCH_KERNEL(
        s16_gpu_sharded_penalty_grammar_gumbel_max_kernel, M, 256u, 0u, stream,
        d_local_logits, d_slot_gen_counts_loc, d_row_slot_ids,
        d_row_ancestor_tokens, d_row_ancestor_lens,
        d_grammar_allowed_bits, d_row_grammar_armed, d_row_grammar_any_glob,
        d_row_philox_seeds, d_row_philox_steps, d_row_seq_positions,
        d_row_temperatures, d_row_maxima, d_row_freq_penalties, d_row_pres_penalties,
        d_out_winners, M, V_local, vocab_offset, grammar_words_per_row, eos_token_id);
    return cudaGetLastError();
}

cudaError_t launch_gpu_sharded_nucleus_radix(
    float* d_scores, const float* d_max, float temperature, const NucleusRadixRow* d_state,
    NucleusRadixBins* d_local, uint32_t rows, uint32_t vocab_local, uint32_t vocab_offset,
    uint32_t id_bits, uint32_t shift, bool mass, cudaStream_t stream,
    const NucleusSampling* d_params)
{
    if (!rows || !vocab_local || !d_scores || !d_state || !(temperature > 0.0f) ||
        id_bits > 31u || shift + kNucleusDigitBits >= 64u) return cudaErrorInvalidValue;
    S16_LAUNCH_KERNEL(
        s16_gpu_sharded_nucleus_radix_kernel, rows, 256u, 0u, stream,
        d_scores, d_max, temperature, d_state, d_local,
        vocab_local, vocab_offset, id_bits, shift, mass, d_params);
    return cudaGetLastError();
}

cudaError_t launch_gpu_sharded_nucleus_tree_verify(
    const WireTreeCmd* d_tree_cmd,
    const float* d_local_logits,
    const uint32_t* d_base_gen_counts_loc,
    const uint32_t* d_grammar_allowed_bits,
    const uint8_t* d_node_grammar_armed,
    const uint8_t* d_node_grammar_any_glob,
    const float* d_pivot_lo,
    const float* d_pivot_hi,
    const float* d_global_tau_thresholds,
    const int32_t* d_global_max_tie_ids,
    const float* d_global_kept_sum_exp,
    const float* d_global_child_probs,
    const ShardedGumbelWinner* d_ag16_kept_winners,
    const ShardedGumbelWinner* d_ag16_resid_winners,
    ShardedNucleusAr16Summary* d_out_ar16_summaries,
    ShardedGumbelWinner* d_out_local_kept_winners,
    ShardedGumbelWinner* d_out_local_resid_winners,
    GpuTreeVerifyOutcome* d_out_outcome_32b,
    uint32_t num_nodes,
    uint32_t V_local,
    uint32_t vocab_offset,
    uint32_t grammar_words_per_row,
    int32_t top_k,
    int32_t eos_token_id,
    float frequency_penalty,
    float presence_penalty,
    uint32_t phase,
    cudaStream_t stream)
{
    if (!d_tree_cmd || !num_nodes || num_nodes > kMaxWireTreeNodes || phase > 1u ||
        (!phase && (!d_local_logits || !V_local)) || (phase && !d_out_outcome_32b))
        return cudaErrorInvalidValue;
    const uint32_t grid_ctas = (phase == 1u) ? 1u : num_nodes;
    const uint32_t block_ths = (phase == 1u) ? 32u : 256u;
    S16_LAUNCH_KERNEL(
        s16_gpu_sharded_nucleus_tree_verify_kernel, grid_ctas, block_ths, 0u, stream,
        d_tree_cmd, d_local_logits, d_base_gen_counts_loc,
        d_grammar_allowed_bits, d_node_grammar_armed, d_node_grammar_any_glob,
        d_pivot_lo, d_pivot_hi, d_global_tau_thresholds, d_global_max_tie_ids,
        d_global_kept_sum_exp, d_global_child_probs,
        d_ag16_kept_winners, d_ag16_resid_winners,
        d_out_ar16_summaries, d_out_local_kept_winners, d_out_local_resid_winners,
        d_out_outcome_32b, num_nodes, V_local, vocab_offset, grammar_words_per_row,
        top_k, eos_token_id, frequency_penalty, presence_penalty, phase);
    return cudaGetLastError();
}

} // namespace s16::kernels

#endif /* S16_CUDA_DEVICE_COMPILATION */
