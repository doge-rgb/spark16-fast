#include "s16_kernels.cuh"

#if S16_CUDA_DEVICE_COMPILATION

namespace s16::kernels {

static_assert(sizeof(AttnResFusedSmem) <= 101376, "GB10 sm_121a 99 KiB SMEM limit");

/* ============================================================================
 * 1. L0 Pre-Attention AttnResidual Initialization + RMSNorm + Dynamic MXFP8
 *    - Snapshots bank[:, 0, :] = x_embed and starts the new block with p = 0
 *    - Computes h_attn0 = RMSNorm(x_embed, input_ln_weight, eps)
 *    - Optional block-32 dynamic MXFP8 quant + SfAtom32x4 scale write + PDL
 * ============================================================================ */

template <bool USE_PDL>
__global__ void s16_attn_res_init_l0_kernel(
    const bf16_t* __restrict__ x_embed,
    const bf16_t* __restrict__ input_ln_weight,
    bf16_t* __restrict__ out_running_p,
    bf16_t* __restrict__ out_bank,
    bf16_t* __restrict__ out_h_attn0_bf16,
    fp8_e4m3_t* __restrict__ out_h_attn0_fp8,
    ue8m0_t* __restrict__ out_h_attn0_sfatom,
    uint32_t num_tokens,
    uint32_t hidden_size,
    uint32_t max_blocks,
    float eps)
{
    __shared__ AttnResFusedSmem smem;
    static_assert(sizeof(AttnResFusedSmem) <= 101376, "GB10 sm_121a 99 KiB SMEM limit");

    const uint32_t row = blockIdx.x;
    if (row >= num_tokens) return;

    const uint32_t tid     = threadIdx.x;
    const uint32_t warp_id = tid >> 5u;
    const uint32_t lane    = tid & 31u;

    sm121::pdl_wait<USE_PDL>();

    const size_t row_off  = static_cast<size_t>(row) * hidden_size;
    const size_t bank0_off = static_cast<size_t>(row) * max_blocks * hidden_size;

    float local_sq = 0.0f;
    for (uint32_t col = tid; col < hidden_size; col += blockDim.x) {
        const bf16_t xb = x_embed[row_off + col];
        out_running_p[row_off + col] = max_blocks ? bf16_t::from_bits(0u) : xb;
        if (max_blocks > 0u) {
            out_bank[bank0_off + col] = xb;
        }
        const float xf = xb.to_float();
        local_sq += xf * xf;
    }

    const float warp_sq = sm121::warp_sum_f32(local_sq);
    if (lane == 0u) {
        smem.norm_sq[warp_id] = warp_sq;
    }
    __syncthreads();

    if (warp_id == 0u) {
        float total_sq = (lane < kAttnResWarps) ? smem.norm_sq[lane] : 0.0f;
        total_sq = sm121::warp_sum_f32(total_sq);
        if (lane == 0u) {
            smem.inv_rms = rsqrtf((total_sq / static_cast<float>(hidden_size)) + eps);
        }
    }
    __syncthreads();

    const float inv_rms = smem.inv_rms;
    const uint32_t num_k_blocks = hidden_size >> 5u;
    const size_t padded_k_blocks = sm121::dev_padded_k_blocks_4(num_k_blocks);

    for (uint32_t kb = warp_id; kb < num_k_blocks; kb += kAttnResWarps) {
        const uint32_t col = (kb << 5u) + lane;
        const float xf = x_embed[row_off + col].to_float();
        const float wf = input_ln_weight[col].to_float();
        const bf16_t hb = bf16_t::from_float(xf * inv_rms * wf);
        out_h_attn0_bf16[row_off + col] = hb;

        if (out_h_attn0_fp8 != nullptr) {
            uint8_t q_e4m3 = 0u;
            uint8_t sc_ue8 = 0x7Fu;
            sm121::warp_quantize_block32_mxfp8(hb.to_float(), q_e4m3, sc_ue8);
            out_h_attn0_fp8[row_off + col] = sm121::dev_fp8_from_bits(q_e4m3);
            if (lane == 0u && out_h_attn0_sfatom != nullptr) {
                const size_t sf_off = SfAtom32x4::swizzled_offset(row, kb, padded_k_blocks);
                out_h_attn0_sfatom[sf_off] = sm121::dev_ue8m0_from_bits(sc_ue8);
            }
        }
    }

    /* Pad SfAtom32x4 unused K-blocks & trailing 128-row atom padding with neutral 0x7Fu (1.0f) */
    if (out_h_attn0_fp8 != nullptr && out_h_attn0_sfatom != nullptr) {
        for (uint32_t kb = num_k_blocks + tid; kb < padded_k_blocks; kb += blockDim.x) {
            out_h_attn0_sfatom[SfAtom32x4::swizzled_offset(row, kb, padded_k_blocks)] =
                sm121::dev_ue8m0_from_bits(0x7Fu);
        }
        if (row + 1u == num_tokens) {
            const size_t padded_rows = sm121::dev_padded_rows_128(num_tokens);
            const size_t pad_rows_cnt = padded_rows - num_tokens;
            const size_t total_pad = pad_rows_cnt * padded_k_blocks;
            for (size_t idx = tid; idx < total_pad; idx += blockDim.x) {
                const size_t pr = num_tokens + (idx / padded_k_blocks);
                const size_t pk = idx % padded_k_blocks;
                out_h_attn0_sfatom[SfAtom32x4::swizzled_offset(pr, pk, padded_k_blocks)] =
                    sm121::dev_ue8m0_from_bits(0x7Fu);
            }
        }
    }

    /* Handle any tail elements if hidden_size is not a multiple of 32 in synthetic tests */
    for (uint32_t col = (num_k_blocks << 5u) + tid; col < hidden_size; col += blockDim.x) {
        const float xf = x_embed[row_off + col].to_float();
        const float wf = input_ln_weight[col].to_float();
        out_h_attn0_bf16[row_off + col] = bf16_t::from_float(xf * inv_rms * wf);
    }

    sm121::pdl_launch_dependents<USE_PDL>();
}

/* ============================================================================
 * 2. Fused 9-Candidate AttnResidual + Post-Mix Snapshot + Sublayer RMSNorm
 *    + Block-32 Dynamic MXFP8 Quantization + DSpark Tap Capture + PDL
 *
 * CRITICAL KIMI K3.1 PRO INVARIANT:
 *   1. Fold p <- bf16(p + y_prev).
 *   2. Score & softmax-mix over R = current_nvb + 1 candidates [B[:, 0..nvb-1], p] FIRST.
 *   3. Capture the folded prefix for DSpark and the un-normalized mixture for probes.
 *   4. ONLY AFTER mixing, if write_bank_snapshot_after == true, write un-mixed p
 *      into B[:, current_nvb, :] and clear p for the next block.
 *   5. Apply sublayer RMSNorm(m_t, out_ln_weight) + dynamic block-32 MXFP8 quant.
 * ============================================================================ */

template <bool USE_PDL>
__global__ void s16_attn_res_fused_aggregate_kernel(
    const bf16_t* __restrict__ prev_sublayer_out,
    bf16_t* __restrict__ inout_running_p,
    bf16_t* __restrict__ inout_bank,
    uint32_t current_nvb,
    bool write_bank_snapshot_after,
    const bf16_t* __restrict__ res_norm_weight,
    const bf16_t* __restrict__ res_proj_weight,
    const bf16_t* __restrict__ out_ln_weight,
    bf16_t* __restrict__ out_mixture,
    bf16_t* __restrict__ out_prefix,
    bf16_t* __restrict__ out_normed_bf16,
    fp8_e4m3_t* __restrict__ out_normed_fp8,
    ue8m0_t* __restrict__ out_normed_scales_rm,
    ue8m0_t* __restrict__ out_normed_sfatom,
    uint32_t num_tokens,
    uint32_t hidden_size,
    uint32_t max_blocks,
    float eps)
{
    __shared__ AttnResFusedSmem smem;
    static_assert(sizeof(AttnResFusedSmem) <= 101376, "GB10 sm_121a 99 KiB SMEM limit");

    const uint32_t row = blockIdx.x;
    if (row >= num_tokens) return;

    const uint32_t tid     = threadIdx.x;
    const uint32_t warp_id = tid >> 5u;
    const uint32_t lane    = tid & 31u;

    const uint32_t nvb = (current_nvb < (kMaxAttnResCandidates - 1u))
                             ? current_nvb
                             : (kMaxAttnResCandidates - 1u);
    const uint32_t num_cands = nvb + 1u;

    sm121::pdl_wait<USE_PDL>();

    const size_t row_off  = static_cast<size_t>(row) * hidden_size;
    const size_t bank_row = static_cast<size_t>(row) * max_blocks * hidden_size;

    float local_dot[kMaxAttnResCandidates];
    float local_sq[kMaxAttnResCandidates];
    #pragma unroll
    for (uint32_t r = 0u; r < kMaxAttnResCandidates; ++r) {
        local_dot[r] = 0.0f;
        local_sq[r]  = 0.0f;
    }

    /* Pass 1: Fold prev_sublayer_out into p, and accumulate FP32 RMS-projected dots for all R candidates */
    for (uint32_t col = tid; col < hidden_size; col += blockDim.x) {
        float pf = inout_running_p[row_off + col].to_float();
        if (prev_sublayer_out != nullptr) {
            pf += prev_sublayer_out[row_off + col].to_float();
        }
        const bf16_t p_new = bf16_t::from_float(pf);
        inout_running_p[row_off + col] = p_new;
        const float p_val = p_new.to_float();

        const float c_score =
            res_norm_weight[col].to_float() * res_proj_weight[col].to_float();

        #pragma unroll
        for (uint32_t r = 0u; r < kMaxAttnResCandidates; ++r) {
            if (r < nvb) {
                const float vr =
                    inout_bank[bank_row + static_cast<size_t>(r) * hidden_size + col].to_float();
                local_dot[r] += vr * c_score;
                local_sq[r]  += vr * vr;
            } else if (r == nvb) {
                local_dot[r] += p_val * c_score;
                local_sq[r]  += p_val * p_val;
            }
        }
    }

    #pragma unroll
    for (uint32_t r = 0u; r < kMaxAttnResCandidates; ++r) {
        if (r < num_cands) {
            const float wd = sm121::warp_sum_f32(local_dot[r]);
            const float ws = sm121::warp_sum_f32(local_sq[r]);
            if (lane == 0u) {
                smem.cand_dot[r][warp_id] = wd;
                smem.cand_sq[r][warp_id]  = ws;
            }
        }
    }
    __syncthreads();

    /* Compute candidate RMS-dot logits and FP32 softmax weights alpha[0..nvb] on warp 0 */
    if (warp_id == 0u) {
        for (uint32_t r = 0u; r < num_cands; ++r) {
            float d_sum = (lane < kAttnResWarps) ? smem.cand_dot[r][lane] : 0.0f;
            float s_sum = (lane < kAttnResWarps) ? smem.cand_sq[r][lane]  : 0.0f;
            d_sum = sm121::warp_sum_f32(d_sum);
            s_sum = sm121::warp_sum_f32(s_sum);
            if (lane == 0u) {
                const float inv_cand_rms = rsqrtf((s_sum / static_cast<float>(hidden_size)) + eps);
                smem.alpha[r] = d_sum * inv_cand_rms;
            }
        }
        __syncwarp();
        if (lane == 0u) {
            float s_max = smem.alpha[0];
            for (uint32_t r = 1u; r < num_cands; ++r) {
                s_max = fmaxf(s_max, smem.alpha[r]);
            }
            float exp_sum = 0.0f;
            for (uint32_t r = 0u; r < num_cands; ++r) {
                const float e = expf(smem.alpha[r] - s_max);
                smem.alpha[r] = e;
                exp_sum += e;
            }
            const float inv_sum = 1.0f / exp_sum;
            for (uint32_t r = 0u; r < num_cands; ++r) {
                smem.alpha[r] *= inv_sum;
            }
        }
    }
    __syncthreads();

    /* Pass 2: Form un-normed BF16 mixture m_t, capture DSpark tap, write post-mix bank snapshot,
     * and accumulate sum(float(m_t)^2) for sublayer RMSNorm! */
    float m_local_sq = 0.0f;
    for (uint32_t col = tid; col < hidden_size; col += blockDim.x) {
        const bf16_t p_cur = inout_running_p[row_off + col];
        float mix = smem.alpha[nvb] * p_cur.to_float();
        for (uint32_t r = 0u; r < nvb; ++r) {
            const float vr = inout_bank[bank_row + static_cast<size_t>(r) * hidden_size + col].to_float();
            mix += smem.alpha[r] * vr;
        }
        const bf16_t m_bf16 = bf16_t::from_float(mix);
        if (out_prefix != nullptr) out_prefix[row_off + col] = p_cur;
        if (out_mixture != nullptr) {
            out_mixture[row_off + col] = m_bf16;
        }
        /* Temporarily stage m_bf16 in out_normed_bf16 before scaling by out_ln_weight * inv_rms */
        out_normed_bf16[row_off + col] = m_bf16;

        /* Snapshot un-mixed p_cur into bank[:, nvb, :] STRICTLY AFTER reading bank[:, 0..nvb-1]! */
        if (write_bank_snapshot_after && nvb < max_blocks) {
            inout_bank[bank_row + static_cast<size_t>(nvb) * hidden_size + col] = p_cur;
            // The first FFN in the new block reads the attention output alone as its head.
            inout_running_p[row_off + col] = bf16_t::from_bits(0u);
        }

        const float mf = m_bf16.to_float();
        m_local_sq += mf * mf;
    }

    const float m_warp_sq = sm121::warp_sum_f32(m_local_sq);
    if (lane == 0u) {
        smem.norm_sq[warp_id] = m_warp_sq;
    }
    __syncthreads();

    if (warp_id == 0u) {
        float total_sq = (lane < kAttnResWarps) ? smem.norm_sq[lane] : 0.0f;
        total_sq = sm121::warp_sum_f32(total_sq);
        if (lane == 0u) {
            smem.inv_rms = rsqrtf((total_sq / static_cast<float>(hidden_size)) + eps);
        }
    }
    __syncthreads();

    /* Pass 3: Finalize sublayer RMSNorm + optional block-32 dynamic MXFP8 quant + SfAtom32x4 */
    const float inv_rms = smem.inv_rms;
    const uint32_t num_k_blocks = hidden_size >> 5u;
    const size_t padded_k_blocks = sm121::dev_padded_k_blocks_4(num_k_blocks);

    for (uint32_t kb = warp_id; kb < num_k_blocks; kb += kAttnResWarps) {
        const uint32_t col = (kb << 5u) + lane;
        const float mf = out_normed_bf16[row_off + col].to_float();
        const float wf = out_ln_weight[col].to_float();
        const bf16_t hb = bf16_t::from_float(mf * inv_rms * wf);
        out_normed_bf16[row_off + col] = hb;

        if (out_normed_fp8 != nullptr) {
            uint8_t q_e4m3 = 0u;
            uint8_t sc_ue8 = 0x7Fu;
            sm121::warp_quantize_block32_mxfp8(hb.to_float(), q_e4m3, sc_ue8);
            out_normed_fp8[row_off + col] = sm121::dev_fp8_from_bits(q_e4m3);
            if (lane == 0u) {
                if (out_normed_scales_rm != nullptr) {
                    out_normed_scales_rm[static_cast<size_t>(row) * num_k_blocks + kb] =
                        sm121::dev_ue8m0_from_bits(sc_ue8);
                }
                if (out_normed_sfatom != nullptr) {
                    const size_t sf_off = SfAtom32x4::swizzled_offset(row, kb, padded_k_blocks);
                    out_normed_sfatom[sf_off] = sm121::dev_ue8m0_from_bits(sc_ue8);
                }
            }
        }
    }

    if (out_normed_fp8 != nullptr && out_normed_sfatom != nullptr) {
        for (uint32_t kb = num_k_blocks + tid; kb < padded_k_blocks; kb += blockDim.x) {
            out_normed_sfatom[SfAtom32x4::swizzled_offset(row, kb, padded_k_blocks)] =
                sm121::dev_ue8m0_from_bits(0x7Fu);
        }
        if (row + 1u == num_tokens) {
            const size_t padded_rows = sm121::dev_padded_rows_128(num_tokens);
            const size_t pad_rows_cnt = padded_rows - num_tokens;
            const size_t total_pad = pad_rows_cnt * padded_k_blocks;
            for (size_t idx = tid; idx < total_pad; idx += blockDim.x) {
                const size_t pr = num_tokens + (idx / padded_k_blocks);
                const size_t pk = idx % padded_k_blocks;
                out_normed_sfatom[SfAtom32x4::swizzled_offset(pr, pk, padded_k_blocks)] =
                    sm121::dev_ue8m0_from_bits(0x7Fu);
            }
        }
    }

    for (uint32_t col = (num_k_blocks << 5u) + tid; col < hidden_size; col += blockDim.x) {
        const float mf = out_normed_bf16[row_off + col].to_float();
        const float wf = out_ln_weight[col].to_float();
        out_normed_bf16[row_off + col] = bf16_t::from_float(mf * inv_rms * wf);
    }

    sm121::pdl_launch_dependents<USE_PDL>();
}

/* One aligned vector per thread for the production path. All rows
 * use the same 28-warp reductions, independent of the decode/verify width. */
constexpr uint32_t kAttnVecThreads = S16_K31_HIDDEN_SIZE / 8u;
constexpr uint32_t kAttnVecWarps = kAttnVecThreads / sm121::kWarpSize;
constexpr uint32_t kAttnVecBanks = S16_K31_ATTN_RES_NUM_BLOCKS;
static_assert(kAttnVecThreads == 896u && kAttnVecBanks == 8u);

struct AttnVecNormSmem {
    float norm_sq[kAttnVecWarps];
    float inv_rms;
};

struct AttnVecSmem {
    uint4 sm_bank[3][kAttnVecThreads];
    float cand_dot[kAttnVecBanks + 1u][kAttnVecWarps];
    float cand_sq[kAttnVecBanks + 1u][kAttnVecWarps];
    float alpha[kAttnVecBanks + 1u];
    AttnVecNormSmem norm;
};
static_assert(sizeof(AttnVecNormSmem) < 1024u);
static_assert(sizeof(AttnVecSmem) < 48000u, "Static shared memory must fit without opt-in");

// The element index is constant after unrolling. Keep the vector in registers.
__device__ __forceinline__ float attn_elem(uint4 v, uint32_t i)
{
    const uint32_t pair = i < 2u ? v.x : i < 4u ? v.y : i < 6u ? v.z : v.w;
    return __uint_as_float((i & 1u) ? (pair & 0xffff0000u) : (pair << 16u));
}

__device__ __forceinline__ uint32_t attn_pair(float lo, float hi)
{
#ifdef __CUDA_ARCH__
    uint32_t packed;
    asm("cvt.rn.bf16x2.f32 %0, %1, %2;" : "=r"(packed) : "f"(hi), "f"(lo));
    return packed;
#else
    return bf16_t::from_float(lo).bits | (uint32_t(bf16_t::from_float(hi).bits) << 16u);
#endif
}

__device__ __forceinline__ uint4 attn_pack(const float (&v)[8])
{
    return make_uint4(attn_pair(v[0], v[1]), attn_pair(v[2], v[3]),
                      attn_pair(v[4], v[5]), attn_pair(v[6], v[7]));
}

__device__ __forceinline__ uint4 attn_norm_vec(
    uint4 x, const bf16_t* weight, float eps, AttnVecNormSmem& sm)
{
    const uint32_t warp = threadIdx.x >> 5u, lane = threadIdx.x & 31u;
    float sq = 0.0f;
    #pragma unroll
    for (uint32_t i = 0u; i < 8u; ++i) {
        const float f = attn_elem(x, i);
        sq += f * f;
    }
    sq = sm121::warp_sum_f32(sq);
    if (lane == 0u) sm.norm_sq[warp] = sq;
    __syncthreads();
    if (warp == 0u) {
        const float total = sm121::warp_sum_f32(lane < kAttnVecWarps ? sm.norm_sq[lane] : 0.0f);
        if (lane == 0u) sm.inv_rms = rsqrtf(total / float(S16_K31_HIDDEN_SIZE) + eps);
    }
    __syncthreads();

    const uint4 w = __ldg(reinterpret_cast<const uint4*>(weight) + threadIdx.x);
    float y[8];
    #pragma unroll
    for (uint32_t i = 0u; i < 8u; ++i)
        y[i] = attn_elem(x, i) * sm.inv_rms * attn_elem(w, i);
    return attn_pack(y);
}

template <bool USE_PDL>
__global__
#ifdef __CUDACC__
__launch_bounds__(896, 1)
#endif
void s16_attn_res_init_l0_7168_kernel(
    const bf16_t* __restrict__ x_embed, const bf16_t* __restrict__ input_ln_weight,
    bf16_t* __restrict__ out_running_p, bf16_t* __restrict__ out_bank,
    bf16_t* __restrict__ out_h_attn0_bf16, uint32_t max_blocks, float eps,
    uint32_t first, uint32_t count)
{
    __shared__ AttnVecNormSmem sm;
    const size_t base = static_cast<size_t>(blockIdx.x) * kAttnVecThreads;
    const size_t idx = base + threadIdx.x;
    sm121::pdl_wait<USE_PDL>();
    const uint4 x = reinterpret_cast<const uint4*>(x_embed)[idx];
    const uint32_t local = blockIdx.x - first;
    if (local < count) {
        const size_t offset = static_cast<size_t>(local) * kAttnVecThreads;
        reinterpret_cast<uint4*>(out_running_p)[offset + threadIdx.x] = max_blocks ? uint4{} : x;
        if (max_blocks) reinterpret_cast<uint4*>(out_bank)[offset * max_blocks + threadIdx.x] = x;
    }
    reinterpret_cast<uint4*>(out_h_attn0_bf16)[idx] = attn_norm_vec(x, input_ln_weight, eps, sm);
    sm121::pdl_launch_dependents<USE_PDL>();
}

// Reduce one candidate immediately so only its two local accumulators are live.
__device__ __forceinline__ void attn_score_vec(
    uint4 v, const float (&coeff)[8], uint32_t r, AttnVecSmem& sm)
{
    float dot = 0.0f, sq = 0.0f;
    #pragma unroll
    for (uint32_t i = 0u; i < 8u; ++i) {
        const float f = attn_elem(v, i);
        dot += f * coeff[i];
        sq += f * f;
    }
    dot = sm121::warp_sum_f32(dot);
    sq = sm121::warp_sum_f32(sq);
    if ((threadIdx.x & 31u) == 0u) {
        sm.cand_dot[r][threadIdx.x >> 5u] = dot;
        sm.cand_sq[r][threadIdx.x >> 5u] = sq;
    }
}

__device__ __forceinline__ void attn_softmax_vec(AttnVecSmem& sm, uint32_t nvb, float eps)
{
    const uint32_t lane = threadIdx.x & 31u;
    float logit = -INFINITY;
    for (uint32_t r = 0u; r <= nvb; ++r) {
        const float d = sm121::warp_sum_f32(lane < kAttnVecWarps ? sm.cand_dot[r][lane] : 0.0f);
        const float s = sm121::warp_sum_f32(lane < kAttnVecWarps ? sm.cand_sq[r][lane] : 0.0f);
        if (lane == r) logit = d * rsqrtf(s / float(S16_K31_HIDDEN_SIZE) + eps);
    }
    // Parallel exponentials, with the same ascending FP32 sum as the generic path.
    const float e = expf(logit - sm121::warp_max_f32(logit));
    float sum = 0.0f;
    for (uint32_t r = 0u; r <= nvb; ++r) sum += __shfl_sync(0xffffffffu, e, r);
    if (lane <= nvb) sm.alpha[lane] = e * (1.0f / sum);
}

template <bool USE_PDL>
__global__
#ifdef __CUDACC__
__launch_bounds__(896, 1)
#endif
void s16_attn_res_fused_aggregate_7168_kernel(
    const bf16_t* __restrict__ prev_sublayer_out, bf16_t* __restrict__ inout_running_p,
    bf16_t* __restrict__ inout_bank, uint32_t nvb, bool write_bank_snapshot_after,
    const bf16_t* __restrict__ res_norm_weight, const bf16_t* __restrict__ res_proj_weight,
    const bf16_t* __restrict__ out_ln_weight, bf16_t* __restrict__ out_mixture,
    bf16_t* __restrict__ out_prefix, bf16_t* __restrict__ out_normed_bf16,
    fp8_e4m3_t* __restrict__ out_fp8, ue8m0_t* __restrict__ out_sc,
    uint32_t max_blocks, float eps, const PrefillSpan* tails, uint32_t span_count, uint32_t row_base)
{
    __shared__ AttnVecSmem sm;
    const uint32_t tid = threadIdx.x;
    const size_t base = static_cast<size_t>(blockIdx.x) * kAttnVecThreads;
    const size_t idx = base + tid;
    const size_t bank_idx = base * max_blocks + tid;
    uint4* const bank = reinterpret_cast<uint4*>(inout_bank);
    uint4* const running = reinterpret_cast<uint4*>(inout_running_p);
    sm121::pdl_wait<USE_PDL>();

    // Fold once, keeping the rounded prefix live through the snapshot decision.
    uint4 p_u4 = running[idx];
    if (prev_sublayer_out) {
        const uint4 y = reinterpret_cast<const uint4*>(prev_sublayer_out)[idx];
        float folded[8];
        #pragma unroll
        for (uint32_t i = 0u; i < 8u; ++i) folded[i] = attn_elem(p_u4, i) + attn_elem(y, i);
        p_u4 = attn_pack(folded);
    }
    // The final SP pass still needs every folded prefix for DSpark. Only
    // logit-producing rows need the bank reduction and output norm. Assign
    // one warp-uniform destination per CTA from replay-time span metadata.
    if (out_prefix) reinterpret_cast<uint4*>(out_prefix)[idx] = p_u4;
    size_t output_idx = idx;
    if (tails) {
        uint32_t i = 0u;
        for (; i < span_count; ++i) {
            if (tails[i].first + tails[i].count == row_base + blockIdx.x + 1u) break;
        }
        if (i == span_count) return;
        // If there are more spans than local rows, use the local row index.
        if (span_count <= gridDim.x) output_idx = static_cast<size_t>(i) * kAttnVecThreads + tid;
    }
    const uint4 norm = __ldg(reinterpret_cast<const uint4*>(res_norm_weight) + tid);
    const uint4 proj = __ldg(reinterpret_cast<const uint4*>(res_proj_weight) + tid);
    float coeff[8];
    #pragma unroll
    for (uint32_t i = 0u; i < 8u; ++i) coeff[i] = attn_elem(norm, i) * attn_elem(proj, i);

    uint4 b3{}, b4{}, b5{};
    #pragma unroll
    for (uint32_t r = 0u; r < kAttnVecBanks; ++r) {
        if (r < nvb) {
            const uint4 v = bank[bank_idx + r * kAttnVecThreads];
            if (r < 3u) sm.sm_bank[r][tid] = v;
            if (r == 3u) b3 = v;
            if (r == 4u) b4 = v;
            if (r == 5u) b5 = v;
            attn_score_vec(v, coeff, r, sm);
        }
    }
    attn_score_vec(p_u4, coeff, nvb, sm);
    __syncthreads();
    if (tid < 32u) attn_softmax_vec(sm, nvb, eps);
    __syncthreads();

    // Start with p and add bank rows in order. Only rows 6 and 7 need a reload.
    float mix[8];
    #pragma unroll
    for (uint32_t i = 0u; i < 8u; ++i) mix[i] = sm.alpha[nvb] * attn_elem(p_u4, i);
    #pragma unroll
    for (uint32_t r = 0u; r < kAttnVecBanks; ++r) {
        if (r < nvb) {
            const uint4 v = r < 3u ? sm.sm_bank[r][tid] :
                            r == 3u ? b3 : r == 4u ? b4 : r == 5u ? b5 :
                            __ldg(bank + bank_idx + r * kAttnVecThreads);
            #pragma unroll
            for (uint32_t i = 0u; i < 8u; ++i) mix[i] += sm.alpha[r] * attn_elem(v, i);
        }
    }
    const uint4 m_u4 = attn_pack(mix);
    if (out_mixture) reinterpret_cast<uint4*>(out_mixture)[idx] = m_u4;
    if (write_bank_snapshot_after && nvb < max_blocks) {
        bank[bank_idx + nvb * kAttnVecThreads] = p_u4;
        running[idx] = uint4{};
    } else {
        running[idx] = p_u4;
    }
    const uint4 normed = attn_norm_vec(m_u4, out_ln_weight, eps, sm.norm);
    reinterpret_cast<uint4*>(out_normed_bf16)[output_idx] = normed;
    // Quantize the same rounded BF16 vector consumed by the exact router.
    // Four adjacent lanes own one block of 32 channels.
    if (out_fp8) {
        uint2 q;
        uint8_t scale;
        sm121::quad_quantize_8x_block32_bf16_to_mxfp8(normed, q, scale);
        reinterpret_cast<uint2*>(out_fp8)[idx] = q;
        if ((tid & 3u) == 0u) out_sc[idx / 4u] = ue8m0_t{scale};
    }
    sm121::pdl_launch_dependents<USE_PDL>();
}

/* ============================================================================
 * 3. Host-Callable CUDA Launch Wrappers
 * ============================================================================ */

template <typename... Ptr>
static bool attn_aligned_16(Ptr... ptr)
{
    return ((reinterpret_cast<uintptr_t>(ptr) | ...) & 15u) == 0u;
}

cudaError_t launch_attn_res_init_l0(
    const bf16_t* d_x_embed,
    const bf16_t* d_input_ln_weight,
    bf16_t* d_out_running_p,
    bf16_t* d_out_bank,
    bf16_t* d_out_h_attn0_bf16,
    fp8_e4m3_t* d_out_h_attn0_fp8,
    ue8m0_t* d_out_h_attn0_sfatom,
    uint32_t num_tokens,
    uint32_t hidden_size,
    uint32_t max_blocks,
    float eps,
    bool enable_pdl,
    cudaStream_t stream, uint32_t first, uint32_t count)
{
    if (num_tokens == 0u || hidden_size == 0u) return cudaSuccess;
    const dim3 grid(num_tokens, 1u, 1u);
    const bool fast = hidden_size == S16_K31_HIDDEN_SIZE && !d_out_h_attn0_fp8 &&
        max_blocks <= kAttnVecBanks && attn_aligned_16(
            d_x_embed, d_input_ln_weight, d_out_running_p, d_out_bank, d_out_h_attn0_bf16);
    if (!fast && (first || count < num_tokens)) return cudaErrorInvalidValue;
    const dim3 block(fast ? kAttnVecThreads : kAttnResWarps * sm121::kWarpSize);

    if (enable_pdl && num_tokens <= 16u) {
        cudaLaunchConfig_t cfg{};
        cfg.gridDim          = grid;
        cfg.blockDim         = block;
        cfg.dynamicSmemBytes = 0u;
        cfg.stream           = stream;
        cudaLaunchAttribute attr{};
        attr.id              = cudaLaunchAttributeProgrammaticStreamSerialization;
        attr.val.programmaticStreamSerializationAllowed = 1;
        cfg.attrs            = &attr;
        cfg.numAttrs         = 1u;
        if (fast) {
            return cudaLaunchKernelEx(&cfg, s16_attn_res_init_l0_7168_kernel<true>,
                d_x_embed, d_input_ln_weight, d_out_running_p, d_out_bank,
                d_out_h_attn0_bf16, max_blocks, eps, first, count);
        }
        return cudaLaunchKernelEx(
            &cfg,
            s16_attn_res_init_l0_kernel<true>,
            d_x_embed, d_input_ln_weight, d_out_running_p, d_out_bank,
            d_out_h_attn0_bf16, d_out_h_attn0_fp8, d_out_h_attn0_sfatom,
            num_tokens, hidden_size, max_blocks, eps);
    }
    if (fast) {
        S16_LAUNCH_KERNEL(s16_attn_res_init_l0_7168_kernel<false>, grid, block, 0u, stream,
            d_x_embed, d_input_ln_weight, d_out_running_p, d_out_bank,
            d_out_h_attn0_bf16, max_blocks, eps, first, count);
        return cudaGetLastError();
    }
    S16_LAUNCH_KERNEL(
        s16_attn_res_init_l0_kernel<false>, grid, block, 0u, stream,
        d_x_embed, d_input_ln_weight, d_out_running_p, d_out_bank,
        d_out_h_attn0_bf16, d_out_h_attn0_fp8, d_out_h_attn0_sfatom,
        num_tokens, hidden_size, max_blocks, eps);
    return cudaGetLastError();
}

cudaError_t launch_attn_res_fused_aggregate(
    const bf16_t* d_prev_sublayer_out,
    bf16_t* d_inout_running_p,
    bf16_t* d_inout_bank,
    uint32_t current_nvb,
    bool write_bank_snapshot_after,
    const bf16_t* d_res_norm_weight,
    const bf16_t* d_res_proj_weight,
    const bf16_t* d_out_ln_weight,
    bf16_t* d_out_mixture,
    bf16_t* d_out_normed_bf16,
    fp8_e4m3_t* d_out_normed_fp8,
    ue8m0_t* d_out_normed_scales_rm,
    ue8m0_t* d_out_normed_sfatom,
    uint32_t num_tokens,
    uint32_t hidden_size,
    uint32_t max_blocks,
    float eps,
    bool enable_pdl,
    cudaStream_t stream,
    bf16_t* d_out_prefix, const PrefillSpan* tails, uint32_t span_count, uint32_t row_base)
{
    if (num_tokens == 0u || hidden_size == 0u) return cudaSuccess;
    const dim3 grid(num_tokens, 1u, 1u);
    const bool fast = hidden_size == S16_K31_HIDDEN_SIZE &&
        (!d_out_normed_fp8 || (d_out_normed_scales_rm && !d_out_normed_sfatom &&
                              attn_aligned_16(d_out_normed_fp8))) &&
        max_blocks <= kAttnVecBanks && attn_aligned_16(
            d_prev_sublayer_out, d_inout_running_p, d_inout_bank, d_res_norm_weight,
            d_res_proj_weight, d_out_ln_weight, d_out_normed_bf16, d_out_mixture, d_out_prefix);
    if (tails && (!fast || write_bank_snapshot_after || d_out_normed_fp8 || enable_pdl))
        return cudaErrorInvalidValue;
    const dim3 block(fast ? kAttnVecThreads : kAttnResWarps * sm121::kWarpSize);
    const uint32_t nvb = std::min(current_nvb, max_blocks);

    if (enable_pdl && num_tokens <= 16u) {
        cudaLaunchConfig_t cfg{};
        cfg.gridDim          = grid;
        cfg.blockDim         = block;
        cfg.dynamicSmemBytes = 0u;
        cfg.stream           = stream;
        cudaLaunchAttribute attr{};
        attr.id              = cudaLaunchAttributeProgrammaticStreamSerialization;
        attr.val.programmaticStreamSerializationAllowed = 1;
        cfg.attrs            = &attr;
        cfg.numAttrs         = 1u;
        if (fast) {
            return cudaLaunchKernelEx(&cfg, s16_attn_res_fused_aggregate_7168_kernel<true>,
                d_prev_sublayer_out, d_inout_running_p, d_inout_bank, nvb, write_bank_snapshot_after,
                d_res_norm_weight, d_res_proj_weight, d_out_ln_weight,
                d_out_mixture, d_out_prefix, d_out_normed_bf16,
                d_out_normed_fp8, d_out_normed_scales_rm, max_blocks, eps, tails, span_count, row_base);
        }
        return cudaLaunchKernelEx(
            &cfg,
            s16_attn_res_fused_aggregate_kernel<true>,
            d_prev_sublayer_out, d_inout_running_p, d_inout_bank,
            current_nvb, write_bank_snapshot_after,
            d_res_norm_weight, d_res_proj_weight, d_out_ln_weight,
            d_out_mixture, d_out_prefix, d_out_normed_bf16, d_out_normed_fp8,
            d_out_normed_scales_rm, d_out_normed_sfatom,
            num_tokens, hidden_size, max_blocks, eps);
    }
    if (fast) {
        S16_LAUNCH_KERNEL(s16_attn_res_fused_aggregate_7168_kernel<false>, grid, block, 0u, stream,
            d_prev_sublayer_out, d_inout_running_p, d_inout_bank, nvb, write_bank_snapshot_after,
            d_res_norm_weight, d_res_proj_weight, d_out_ln_weight,
            d_out_mixture, d_out_prefix, d_out_normed_bf16,
            d_out_normed_fp8, d_out_normed_scales_rm, max_blocks, eps, tails, span_count, row_base);
        return cudaGetLastError();
    }
    S16_LAUNCH_KERNEL(
        s16_attn_res_fused_aggregate_kernel<false>, grid, block, 0u, stream,
        d_prev_sublayer_out, d_inout_running_p, d_inout_bank,
        current_nvb, write_bank_snapshot_after,
        d_res_norm_weight, d_res_proj_weight, d_out_ln_weight,
        d_out_mixture, d_out_prefix, d_out_normed_bf16, d_out_normed_fp8,
        d_out_normed_scales_rm, d_out_normed_sfatom,
        num_tokens, hidden_size, max_blocks, eps);
    return cudaGetLastError();
}

} // namespace s16::kernels

#endif /* S16_CUDA_DEVICE_COMPILATION */
