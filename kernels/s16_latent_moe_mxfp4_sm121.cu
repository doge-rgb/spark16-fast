#include "s16_kernels.cuh"

#if S16_CUDA_DEVICE_COMPILATION

#if defined(__CUDACC__) && __has_include(<cublas_v2.h>)
#define S16_HAS_CUBLAS_HEADERS 1
#include <cublas_v2.h>
#include <dlfcn.h>
#include <cstdlib>
#include <mutex>
#include <unordered_map>
#else
#define S16_HAS_CUBLAS_HEADERS 0
#endif

namespace s16::kernels {

static_assert(sizeof(MoeRouterCsr1CtaSmem)        <= 101376, "GB10 sm_121a 99 KiB SMEM limit");
static_assert(sizeof(MoeRouterScoreMultiCtaSmem)  <= 101376, "GB10 sm_121a 99 KiB SMEM limit");
static_assert(sizeof(MoeLptMxfp4TileSmem)         <= 101376, "GB10 sm_121a 99 KiB SMEM limit");
static_assert(sizeof(DenseGemmTma2StageSmem)      <= 101376, "GB10 sm_121a 99 KiB SMEM limit");
static_assert(sizeof(Bf16Tc64x64SwizzleSmem)      <= 101376, "GB10 sm_121a 99 KiB SMEM limit");

/* ============================================================================
 * 1. Canonical FP32 sigmoid + noaux_tc Top-16 Router + Unbiased Renormalization
 *    + Expert-Major CSR + LPT 4-Bucket Work-Stealing Sorter
 *
 * CRITICAL KIMI K3.1 PRO INVARIANTS:
 *   - num_experts = 896, top_k = 16 (NEVER 10!).
 *   - p[e] = sigmoid(dot_f32(h_in, gate_weight[e]))
 *   - Select Top-16 on (p[e] + e_score_correction_bias[e]) with strict
 *     descending score, ascending expert_id tie-break.
 *   - Sort chosen 16 experts by ascending expert_id for 0-ULP canonical combine.
 *   - Gather UNBIASED p[e] and renormalize: w[e] = p[e] / (sum p + 1e-20) * scale.
 *   - For M <= 8: fused 1-CTA kernel (zero extra launch latency).
 *   - For M > 8 (e.g. M = 24, 128, 2048): parallel M-CTA uint4 scorer + 1-CTA CSR/LPT!
 * ============================================================================ */

__device__ __forceinline__ float dev_dot_bf16x8_u4(const uint4& av, const uint4& wv) {
    float s = 0.0f;
    s += sm121::dev_bf16_from_bits(static_cast<uint16_t>(av.x & 0xFFFFu)).to_float() *
         sm121::dev_bf16_from_bits(static_cast<uint16_t>(wv.x & 0xFFFFu)).to_float();
    s += sm121::dev_bf16_from_bits(static_cast<uint16_t>(av.x >> 16u)).to_float() *
         sm121::dev_bf16_from_bits(static_cast<uint16_t>(wv.x >> 16u)).to_float();
    s += sm121::dev_bf16_from_bits(static_cast<uint16_t>(av.y & 0xFFFFu)).to_float() *
         sm121::dev_bf16_from_bits(static_cast<uint16_t>(wv.y & 0xFFFFu)).to_float();
    s += sm121::dev_bf16_from_bits(static_cast<uint16_t>(av.y >> 16u)).to_float() *
         sm121::dev_bf16_from_bits(static_cast<uint16_t>(wv.y >> 16u)).to_float();
    s += sm121::dev_bf16_from_bits(static_cast<uint16_t>(av.z & 0xFFFFu)).to_float() *
         sm121::dev_bf16_from_bits(static_cast<uint16_t>(wv.z & 0xFFFFu)).to_float();
    s += sm121::dev_bf16_from_bits(static_cast<uint16_t>(av.z >> 16u)).to_float() *
         sm121::dev_bf16_from_bits(static_cast<uint16_t>(wv.z >> 16u)).to_float();
    s += sm121::dev_bf16_from_bits(static_cast<uint16_t>(av.w & 0xFFFFu)).to_float() *
         sm121::dev_bf16_from_bits(static_cast<uint16_t>(wv.w & 0xFFFFu)).to_float();
    s += sm121::dev_bf16_from_bits(static_cast<uint16_t>(av.w >> 16u)).to_float() *
         sm121::dev_bf16_from_bits(static_cast<uint16_t>(wv.w >> 16u)).to_float();
    return s;
}

__device__ __forceinline__ float dev_router_warp_dot_row(
    const bf16_t* x_row,
    const bf16_t* w_row,
    uint32_t hidden_size,
    uint32_t lane)
{
    float acc = 0.0f;
    if ((hidden_size & 7u) == 0u &&
        ((reinterpret_cast<uintptr_t>(x_row) | reinterpret_cast<uintptr_t>(w_row)) & 15ULL) == 0ULL) {
        const uint32_t k_u4  = hidden_size >> 3u;
        const uint4* x_u4    = reinterpret_cast<const uint4*>(x_row);
        const uint4* w_u4    = reinterpret_cast<const uint4*>(w_row);
        for (uint32_t idx = lane; idx < k_u4; idx += 32u) {
            acc += dev_dot_bf16x8_u4(__ldg(x_u4 + idx), __ldg(w_u4 + idx));
        }
    } else {
        for (uint32_t k = lane; k < hidden_size; k += 32u) {
            acc += x_row[k].to_float() * w_row[k].to_float();
        }
    }
    return sm121::warp_sum_f32(acc);
}

__global__ void s16_moe_router_topk16_csr_1cta_kernel(
    const bf16_t* __restrict__ h_in,
    const bf16_t* __restrict__ gate_weight,
    const float* __restrict__ e_score_corr_bias,
    uint16_t* __restrict__ out_topk_ids,
    float* __restrict__ out_topk_weights,
    int32_t* __restrict__ out_expert_offsets,
    int32_t* __restrict__ out_expert_rows,
    int32_t* __restrict__ out_expert_kslots,
    float* __restrict__ out_expert_rweights,
    uint16_t* __restrict__ out_lpt_active_exps,
    uint32_t* __restrict__ out_num_active_exps,
    uint32_t num_tokens,
    uint32_t hidden_size,
    uint32_t num_experts,
    uint32_t top_k,
    uint32_t local_expert_begin,
    uint32_t num_local_experts,
    float routed_scaling_factor)
{
    __shared__ MoeRouterCsr1CtaSmem smem;
    static_assert(sizeof(MoeRouterCsr1CtaSmem) <= 101376, "GB10 sm_121a 99 KiB SMEM limit");

    const uint32_t tid       = threadIdx.x; /* 256 threads = 8 warps */
    const uint32_t warp_id   = tid >> 5u;
    const uint32_t lane      = tid & 31u;
    const uint32_t num_warps = blockDim.x >> 5u;

    for (uint32_t e = tid; e < S16_K31_NUM_EXPERTS; e += blockDim.x) {
        smem.expert_counts[e]  = 0u;
        smem.expert_cursors[e] = 0u;
    }
    if (tid < 4u) {
        smem.bucket_counts[tid] = 0u;
    }
    __syncthreads();

    for (uint32_t m = 0u; m < num_tokens; ++m) {
        const bf16_t* x_row = h_in + static_cast<size_t>(m) * hidden_size;

        for (uint32_t e = warp_id; e < num_experts; e += num_warps) {
            const bf16_t* w_row = gate_weight + static_cast<size_t>(e) * hidden_size;
            const float acc = dev_router_warp_dot_row(x_row, w_row, hidden_size, lane);
            if (lane == 0u) {
                const float p = 1.0f / (1.0f + expf(-acc));
                smem.probs[e]         = p;
                smem.biased_scores[e] = p + ((e_score_corr_bias != nullptr) ? e_score_corr_bias[e] : 0.0f);
            }
        }
        __syncthreads();

        if (tid == 0u) {
            uint16_t* chosen_ids = smem.chosen_ids;
            const uint32_t eff_k = min(top_k, S16_K31_NUM_EXPERTS_PER_TOKEN);

            for (uint32_t sel = 0u; sel < eff_k; ++sel) {
                float best_s    = -INFINITY;
                uint32_t best_e = 0u;
                for (uint32_t e = 0u; e < num_experts; ++e) {
                    const float s = smem.biased_scores[e];
                    if (s > best_s) {
                        best_s = s;
                        best_e = e;
                    }
                }
                chosen_ids[sel] = static_cast<uint16_t>(best_e);
                smem.biased_scores[best_e] = -INFINITY;
            }

            for (uint32_t i = 1u; i < eff_k; ++i) {
                const uint16_t key = chosen_ids[i];
                int j = static_cast<int>(i) - 1;
                while (j >= 0 && chosen_ids[j] > key) {
                    chosen_ids[j + 1] = chosen_ids[j];
                    --j;
                }
                chosen_ids[j + 1] = key;
            }

            float unbiased_sum = S16_K31_MOE_RENORM_EPS;
            for (uint32_t k = 0u; k < eff_k; ++k) {
                unbiased_sum += smem.probs[chosen_ids[k]];
            }
            const float inv_sum = routed_scaling_factor / unbiased_sum;

            uint16_t* dst_ids = out_topk_ids + static_cast<size_t>(m) * top_k;
            float* dst_w      = out_topk_weights + static_cast<size_t>(m) * top_k;
            for (uint32_t k = 0u; k < eff_k; ++k) {
                const uint16_t gid = chosen_ids[k];
                const float rw     = smem.probs[gid] * inv_sum;
                dst_ids[k] = gid;
                dst_w[k]   = rw;
                if (gid >= local_expert_begin && gid < (local_expert_begin + num_local_experts)) {
                    const uint32_t lid = gid - local_expert_begin;
                    smem.expert_counts[lid] += 1u;
                }
            }
        }
        __syncthreads();
    }

    if (tid == 0u) {
        uint32_t prefix = 0u;
        for (uint32_t lid = 0u; lid < num_local_experts; ++lid) {
            smem.expert_offsets[lid] = prefix;
            smem.expert_cursors[lid] = prefix;
            out_expert_offsets[lid]  = static_cast<int32_t>(prefix);
            const uint32_t cnt = smem.expert_counts[lid];
            prefix += cnt;

            if (cnt > 0u) {
                const uint32_t bkt = (cnt >= 9u) ? 0u : (cnt >= 5u) ? 1u : (cnt >= 2u) ? 2u : 3u;
                const uint32_t pos = smem.bucket_counts[bkt]++;
                smem.bucket_lists[bkt][pos] = static_cast<uint16_t>(lid);
            }
        }
        smem.expert_offsets[num_local_experts] = prefix;
        out_expert_offsets[num_local_experts]  = static_cast<int32_t>(prefix);

        uint32_t active_total = 0u;
        for (uint32_t bkt = 0u; bkt < 4u; ++bkt) {
            const uint32_t bcnt = smem.bucket_counts[bkt];
            for (uint32_t i = 0u; i < bcnt; ++i) {
                out_lpt_active_exps[active_total++] = smem.bucket_lists[bkt][i];
            }
        }
        *out_num_active_exps = active_total;

        for (uint32_t m = 0u; m < num_tokens; ++m) {
            const uint16_t* ids = out_topk_ids + static_cast<size_t>(m) * top_k;
            const float* ws     = out_topk_weights + static_cast<size_t>(m) * top_k;
            for (uint32_t k = 0u; k < top_k; ++k) {
                const uint16_t gid = ids[k];
                if (gid >= local_expert_begin && gid < (local_expert_begin + num_local_experts)) {
                    const uint32_t lid = gid - local_expert_begin;
                    const uint32_t dst = smem.expert_cursors[lid]++;
                    out_expert_rows[dst]     = static_cast<int32_t>(m);
                    out_expert_kslots[dst]   = static_cast<int32_t>(k);
                    out_expert_rweights[dst] = ws[k];
                }
            }
        }
    }
}

/* One CTA per token. In the model runner all rows are projected together
 * by the merged down+gate GEMM. The independent launcher can supply the
 * unprojected hidden rows when no merged projection is available. */
__global__ void s16_moe_router_topk16_score_multi_cta_kernel(
    const float* __restrict__ router_logits,
    const bf16_t* __restrict__ h_in,
    const bf16_t* __restrict__ gate_weight,
    const float* __restrict__ e_score_corr_bias,
    uint16_t* __restrict__ out_topk_ids,
    float* __restrict__ out_topk_weights,
    uint32_t num_tokens,
    uint32_t hidden_size,
    uint32_t num_experts,
    uint32_t top_k,
    float routed_scaling_factor)
{
    __shared__ MoeRouterScoreMultiCtaSmem smem;
    __shared__ float warp_scores[8];
    __shared__ uint32_t warp_ids[8];
    __shared__ uint16_t ordered[S16_K31_NUM_EXPERTS_PER_TOKEN];

    const uint32_t m = blockIdx.x;
    if (m >= num_tokens) return;

    const uint32_t tid = threadIdx.x;
    const uint32_t warp = tid >> 5u;
    const uint32_t lane = tid & 31u;
    const uint32_t eff_k = min(top_k, S16_K31_NUM_EXPERTS_PER_TOKEN);
    if (router_logits) {
        const float* row = router_logits + static_cast<size_t>(m) * num_experts;
        for (uint32_t e = tid; e < num_experts; e += blockDim.x) {
            const float p = 1.0f / (1.0f + expf(-row[e]));
            smem.probs[e] = p;
            // Reserve -infinity for selected IDs, even for nonfinite input.
            smem.biased_scores[e] = fmaxf(-3.402823466e38f, p + (e_score_corr_bias ? e_score_corr_bias[e] : 0.0f));
        }
    } else {
        const bf16_t* x = h_in + static_cast<size_t>(m) * hidden_size;
        for (uint32_t e = warp; e < num_experts; e += 8u) {
            const bf16_t* w = gate_weight + static_cast<size_t>(e) * hidden_size;
            const float acc = dev_router_warp_dot_row(x, w, hidden_size, lane);
            if (lane == 0u) {
                const float p = 1.0f / (1.0f + expf(-acc));
                smem.probs[e] = p;
                smem.biased_scores[e] = fmaxf(-3.402823466e38f, p + (e_score_corr_bias ? e_score_corr_bias[e] : 0.0f));
            }
        }
    }
    __syncthreads();

    for (uint32_t k = 0u; k < eff_k; ++k) {
        float best = -INFINITY;
        uint32_t id = 0xFFFFFFFFu;
        auto consider = [&](float v, uint32_t e) {
            if (v > best || (v == best && e < id)) {
                best = v;
                id = e;
            }
        };
        for (uint32_t e = tid; e < num_experts; e += blockDim.x)
            consider(smem.biased_scores[e], e);
        #pragma unroll
        for (int off = 16; off > 0; off >>= 1)
            consider(__shfl_xor_sync(0xFFFFFFFFu, best, off), __shfl_xor_sync(0xFFFFFFFFu, id, off));
        if (lane == 0u) {
            warp_scores[warp] = best;
            warp_ids[warp] = id;
        }
        __syncthreads();
        if (warp == 0u) {
            best = lane < 8u ? warp_scores[lane] : -INFINITY;
            id = lane < 8u ? warp_ids[lane] : 0xFFFFFFFFu;
            #pragma unroll
            for (int off = 4; off > 0; off >>= 1)
                consider(__shfl_xor_sync(0xFFFFFFFFu, best, off), __shfl_xor_sync(0xFFFFFFFFu, id, off));
            if (lane == 0u) {
                smem.chosen_ids[k] = static_cast<uint16_t>(id);
                smem.biased_scores[id] = -INFINITY;
            }
        }
        __syncthreads();
    }

    // Unique IDs let the first 16 threads sort the winners by counting.
    if (tid < eff_k) {
        const uint16_t id = smem.chosen_ids[tid];
        uint32_t pos = 0u;
        for (uint32_t k = 0u; k < eff_k; ++k) pos += smem.chosen_ids[k] < id;
        ordered[pos] = id;
    }
    __syncthreads();
    if (tid < eff_k) {
        float sum = S16_K31_MOE_RENORM_EPS;
        for (uint32_t k = 0u; k < eff_k; ++k) sum += smem.probs[ordered[k]];
        const size_t dst = static_cast<size_t>(m) * top_k + tid;
        out_topk_ids[dst] = ordered[tid];
        out_topk_weights[dst] = smem.probs[ordered[tid]] * (routed_scaling_factor / sum);
    }
}

/* Parallel CSR + deterministic 4-bucket LPT builder from pre-scored [M, top_k] arrays */
__global__ void s16_moe_router_build_csr_lpt_1cta_kernel(
    const uint16_t* __restrict__ topk_ids,
    const float* __restrict__ topk_weights,
    int32_t* __restrict__ out_expert_offsets,
    int32_t* __restrict__ out_expert_rows,
    int32_t* __restrict__ out_expert_kslots,
    float* __restrict__ out_expert_rweights,
    uint16_t* __restrict__ out_lpt_active_exps,
    uint32_t* __restrict__ out_num_active_exps,
    uint32_t num_tokens,
    uint32_t top_k,
    uint32_t local_expert_begin,
    uint32_t num_local_experts)
{
    __shared__ MoeRouterCsr1CtaSmem smem;
    static_assert(sizeof(MoeRouterCsr1CtaSmem) <= 101376, "GB10 sm_121a 99 KiB SMEM limit");

    const uint32_t tid = threadIdx.x;
    for (uint32_t e = tid; e < S16_K31_NUM_EXPERTS; e += blockDim.x) {
        smem.expert_counts[e]  = 0u;
        smem.expert_cursors[e] = 0u;
    }
    if (tid < 4u) {
        smem.bucket_counts[tid] = 0u;
    }
    __syncthreads();

    const uint32_t eff_k = min(top_k, S16_K31_NUM_EXPERTS_PER_TOKEN);
    const size_t total_pairs = static_cast<size_t>(num_tokens) * top_k;
    for (size_t idx = tid; idx < total_pairs; idx += blockDim.x) {
        const uint32_t k = static_cast<uint32_t>(idx % top_k);
        if (k < eff_k) {
            const uint16_t gid = topk_ids[idx];
            if (gid >= local_expert_begin && gid < (local_expert_begin + num_local_experts)) {
                atomicAdd(&smem.expert_counts[gid - local_expert_begin], 1u);
            }
        }
    }
    __syncthreads();

    if (tid == 0u) {
        uint32_t prefix = 0u;
        for (uint32_t lid = 0u; lid < num_local_experts; ++lid) {
            smem.expert_offsets[lid] = prefix;
            smem.expert_cursors[lid] = prefix;
            out_expert_offsets[lid]  = static_cast<int32_t>(prefix);
            const uint32_t cnt = smem.expert_counts[lid];
            prefix += cnt;

            if (cnt > 0u) {
                const uint32_t bkt = (cnt >= 9u) ? 0u : (cnt >= 5u) ? 1u : (cnt >= 2u) ? 2u : 3u;
                const uint32_t pos = smem.bucket_counts[bkt]++;
                smem.bucket_lists[bkt][pos] = static_cast<uint16_t>(lid);
            }
        }
        smem.expert_offsets[num_local_experts] = prefix;
        out_expert_offsets[num_local_experts]  = static_cast<int32_t>(prefix);

        uint32_t active_total = 0u;
        for (uint32_t bkt = 0u; bkt < 4u; ++bkt) {
            const uint32_t bcnt = smem.bucket_counts[bkt];
            for (uint32_t i = 0u; i < bcnt; ++i) {
                out_lpt_active_exps[active_total++] = smem.bucket_lists[bkt][i];
            }
        }
        *out_num_active_exps = active_total;
    }
    __syncthreads();

    // CSR order within each expert is free. W2 writes to the original
    // (token, top-k slot), so the FP32 combine still sums in ascending ID order.
    for (size_t idx = tid; idx < total_pairs; idx += blockDim.x) {
        const uint32_t k = static_cast<uint32_t>(idx % top_k);
        if (k >= eff_k) continue;
        const uint32_t lid = static_cast<uint32_t>(topk_ids[idx]) - local_expert_begin;
        if (lid >= num_local_experts) continue;
        const uint32_t dst = atomicAdd(&smem.expert_cursors[lid], 1u);
        out_expert_rows[dst] = static_cast<int32_t>(idx / top_k);
        out_expert_kslots[dst] = static_cast<int32_t>(k);
        out_expert_rweights[dst] = topk_weights[idx];
    }
}

/* ============================================================================
 * 2. 192-CTA LPT Work-Stealing Grouped MXFP8 x MXFP4 W13 + SiTU(4,25) + Quant
 *
 *   - 256 threads = 8 warps/CTA (2-way Intra-CTA K-split across 128B full MXFP4
 *     cachelines: warps 0..3 compute ks=0..3 [bytes 0..63] while warps 4..7
 *     simultaneously compute ks=4..7 [bytes 64..127] of the same 128B cacheline!).
 *   - Loads ONLY m_valid active rows (zero wasted SMEM loads when m_cnt = 1..2!),
 *     overlaps L2::evict_first DRAM weight loads with SMEM activation loads,
 *     and skips ms = 1 when m_valid <= 16!
 * ============================================================================ */

__device__ __forceinline__ uint32_t shuffle_extract_mxfp4_lane_blk(
    const uint4& lane_u4,
    uint32_t g,
    uint32_t t,
    uint32_t ks)
{
    const int src_lane = static_cast<int>((g << 2u) | ks);
    const uint32_t wx = __shfl_sync(0xFFFFFFFFu, lane_u4.x, src_lane);
    const uint32_t wy = __shfl_sync(0xFFFFFFFFu, lane_u4.y, src_lane);
    const uint32_t wz = __shfl_sync(0xFFFFFFFFu, lane_u4.z, src_lane);
    const uint32_t ww = __shfl_sync(0xFFFFFFFFu, lane_u4.w, src_lane);
    return sm121::extract_mxfp4_k32_for_tid(wx, wy, wz, ww, t);
}

__device__ __forceinline__ uint32_t load_4scales_sfatom_or_hybrid(
    const ue8m0_t* sfatom_base,
    size_t padded_k_blocks,
    const uint8_t* hybrid_blob,
    const uint32_t* hybrid_offs,
    size_t global_row,
    size_t local_row_in_mat,
    uint32_t kb0)
{
    if (sfatom_base != nullptr) {
        const size_t off = SfAtom32x4::swizzled_offset(local_row_in_mat, kb0, padded_k_blocks);
        return *reinterpret_cast<const uint32_t*>(sfatom_base + off);
    }
    if (hybrid_blob != nullptr && hybrid_offs != nullptr) {
        return sm121::read_4scales_hybrid_u32(hybrid_blob + hybrid_offs[global_row], kb0);
    }
    return 0x7F7F7F7Fu;
}

__global__ void s16_moe_lpt144_w13_situ_quant_kernel(
    const fp8_e4m3_t* __restrict__ z_in_fp8,
    const ue8m0_t* __restrict__ z_in_scales_rm,
    const int32_t* __restrict__ expert_offsets,
    const int32_t* __restrict__ expert_rows,
    const uint16_t* __restrict__ lpt_active_exps,
    const uint32_t* __restrict__ num_active_exps_ptr,
    const mxfp4_e2m1x2_t* __restrict__ w13_packed,
    const ue8m0_t* __restrict__ w13_sfatom,
    const uint8_t* __restrict__ w13_hybrid_blob,
    const uint32_t* __restrict__ w13_hybrid_offs,
    fp8_e4m3_t* __restrict__ out_inter_fp8,
    ue8m0_t* __restrict__ out_inter_scales_rm,
    uint32_t* __restrict__ work_counter_w13,
    uint32_t latent_dim,
    uint32_t moe_inter_local)
{
    __shared__ MoeLptMxfp4TileSmem smem;
    static_assert(sizeof(MoeLptMxfp4TileSmem) <= 101376, "GB10 sm_121a 99 KiB SMEM limit");

    const uint32_t num_active      = *num_active_exps_ptr;
    const uint32_t n_tiles_per_exp = (moe_inter_local + 31u) / 32u;
    const uint32_t total_tasks     = num_active * n_tiles_per_exp;
    if (total_tasks == 0u) return;

    const uint32_t tid     = threadIdx.x; /* 256 threads = 8 warps */
    const uint32_t warp_id = tid >> 5u;
    const uint32_t lane    = tid & 31u;
    const uint32_t g       = lane >> 2u;
    const uint32_t t       = lane & 3u;
    const uint32_t sk_id   = warp_id >> 2u; /* 0 (warps 0..3 -> ks 0..3) or 1 (warps 4..7 -> ks 4..7) */
    const uint32_t n_warp  = warp_id & 3u;  /* 0..3 -> 8 cols each = 32 cols */

    const uint32_t k_blocks        = latent_dim >> 5u;
    const size_t padded_k_blocks   = sm121::dev_padded_k_blocks_4(k_blocks);
    const size_t sfatom_exp_stride = sm121::dev_sfatom_size_bytes(2u * moe_inter_local, k_blocks);
    const uint64_t evict_first     = sm121::l2_policy_evict_first();

    for (;;) {
        if (tid == 0u) {
            smem.task_idx = atomicAdd(work_counter_w13, 1u);
        }
        __syncthreads();
        const uint32_t task = smem.task_idx;
        if (task >= total_tasks) break;

        const uint32_t ei     = task / n_tiles_per_exp;
        const uint32_t n_tile = (task - ei * n_tiles_per_exp) * 32u;
        const uint32_t lid    = lpt_active_exps[ei];

        const int32_t p0    = expert_offsets[lid];
        const int32_t p1    = expert_offsets[lid + 1u];
        const int32_t m_cnt = p1 - p0;
        if (m_cnt <= 0) continue;

        const uint32_t g_n     = n_tile + n_warp * 8u + g;
        const bool n_valid     = (g_n < moe_inter_local);
        const size_t w1_row    = static_cast<size_t>(lid) * (2u * moe_inter_local) + (n_valid ? g_n : 0u);
        const size_t w3_row    = w1_row + moe_inter_local;
        const uint4* w1_u4_ptr = reinterpret_cast<const uint4*>(
            reinterpret_cast<const uint8_t*>(w13_packed) + w1_row * (latent_dim >> 1u));
        const uint4* w3_u4_ptr = reinterpret_cast<const uint4*>(
            reinterpret_cast<const uint8_t*>(w13_packed) + w3_row * (latent_dim >> 1u));
        const ue8m0_t* exp_sf  = (w13_sfatom != nullptr) ? (w13_sfatom + lid * sfatom_exp_stride) : nullptr;

        for (int32_t m_off = 0; m_off < m_cnt; m_off += static_cast<int32_t>(MoeLptMxfp4TileSmem::kMTile)) {
            const uint32_t m_valid = static_cast<uint32_t>(
                min(static_cast<int32_t>(MoeLptMxfp4TileSmem::kMTile), m_cnt - m_off));
            if (tid < MoeLptMxfp4TileSmem::kMTile) {
                smem.sm_token_rows[tid] = (tid < m_valid) ? expert_rows[p0 + m_off + static_cast<int32_t>(tid)] : -1;
            }
            /* Zero inactive rows up to m_pad (16 or 32) once per M-tile */
            const uint32_t m_pad = (m_valid <= 16u) ? 16u : 32u;
            for (uint32_t u = tid; u < m_pad * 16u; u += 256u) {
                const uint32_t mr = u >> 4u;
                if (mr >= m_valid) {
                    reinterpret_cast<uint4*>(smem.sm_act_fp8[mr])[u & 15u] = make_uint4(0u, 0u, 0u, 0u);
                }
            }
            if (tid < m_pad && tid >= m_valid) {
                *reinterpret_cast<uint64_t*>(smem.sm_act_sfa[tid]) = 0x7F7F7F7F7F7F7F7FULL;
            }
            __syncthreads();

            float gate0_0 = 0.0f, gate1_0 = 0.0f, gate2_0 = 0.0f, gate3_0 = 0.0f;
            float gate0_1 = 0.0f, gate1_1 = 0.0f, gate2_1 = 0.0f, gate3_1 = 0.0f;
            float up0_0   = 0.0f, up1_0   = 0.0f, up2_0   = 0.0f, up3_0   = 0.0f;
            float up0_1   = 0.0f, up1_1   = 0.0f, up2_1   = 0.0f, up3_1   = 0.0f;

            for (uint32_t kb0 = 0u; kb0 < k_blocks; kb0 += 8u) {
                /* 1. Issue 128B full-cacheline L2::evict_first weight loads FIRST (warps 0..3 + 4..7)! */
                const uint32_t kb_w = kb0 + sk_id * 4u;
                uint4 w1_u4 = make_uint4(0u, 0u, 0u, 0u);
                uint4 w3_u4 = make_uint4(0u, 0u, 0u, 0u);
                uint32_t s1_pk = 0x7F7F7F7Fu;
                uint32_t s3_pk = 0x7F7F7F7Fu;
                if (n_valid && kb_w < k_blocks) {
                    if ((kb_w + t) < k_blocks) {
                        w1_u4 = sm121::ld_global_u4_pol(w1_u4_ptr + kb_w + t, evict_first);
                        w3_u4 = sm121::ld_global_u4_pol(w3_u4_ptr + kb_w + t, evict_first);
                    }
                    s1_pk = load_4scales_sfatom_or_hybrid(
                        exp_sf, padded_k_blocks, w13_hybrid_blob, w13_hybrid_offs,
                        w1_row, g_n, kb_w);
                    s3_pk = load_4scales_sfatom_or_hybrid(
                        exp_sf, padded_k_blocks, w13_hybrid_blob, w13_hybrid_offs,
                        w3_row, moe_inter_local + g_n, kb_w);
                }

                /* 2. Coalesced load of ONLY [m_valid, 256] MXFP8 activations + [m_valid, 8] scales! */
                const uint32_t rem_kb8 = min(8u, k_blocks - kb0);
                for (uint32_t u = tid; u < m_valid * 16u; u += 256u) {
                    const uint32_t mr  = u >> 4u;
                    const uint32_t c16 = u & 15u;
                    const int32_t rid  = smem.sm_token_rows[mr];
                    uint4 val = make_uint4(0u, 0u, 0u, 0u);
                    if (rid >= 0 && (kb0 * 32u + c16 * 16u) < latent_dim) {
                        const uint4* src = reinterpret_cast<const uint4*>(
                            reinterpret_cast<const uint8_t*>(z_in_fp8) +
                            static_cast<size_t>(rid) * latent_dim + kb0 * 32u);
                        val = __ldg(src + c16);
                    }
                    reinterpret_cast<uint4*>(smem.sm_act_fp8[mr])[c16] = val;
                }
                if (tid < m_valid) {
                    const int32_t rid = smem.sm_token_rows[tid];
                    uint64_t sv = 0x7F7F7F7F7F7F7F7FULL;
                    if (rid >= 0) {
                        const ue8m0_t* sptr = z_in_scales_rm + static_cast<size_t>(rid) * k_blocks + kb0;
                        if (rem_kb8 == 8u && ((reinterpret_cast<uintptr_t>(sptr) & 7ULL) == 0ULL)) {
                            sv = *reinterpret_cast<const uint64_t*>(sptr);
                        } else {
                            uint8_t sb[8] = {0x7Fu,0x7Fu,0x7Fu,0x7Fu,0x7Fu,0x7Fu,0x7Fu,0x7Fu};
                            for (uint32_t b = 0u; b < rem_kb8; ++b) sb[b] = sptr[b].bits;
                            sv = static_cast<uint64_t>(sb[0])
                               | (static_cast<uint64_t>(sb[1]) << 8u)
                               | (static_cast<uint64_t>(sb[2]) << 16u)
                               | (static_cast<uint64_t>(sb[3]) << 24u)
                               | (static_cast<uint64_t>(sb[4]) << 32u)
                               | (static_cast<uint64_t>(sb[5]) << 40u)
                               | (static_cast<uint64_t>(sb[6]) << 48u)
                               | (static_cast<uint64_t>(sb[7]) << 56u);
                        }
                    }
                    *reinterpret_cast<uint64_t*>(smem.sm_act_sfa[tid]) = sv;
                }
                __syncthreads();

                const uint32_t rem_w = (kb_w < k_blocks) ? min(4u, k_blocks - kb_w) : 0u;
                const uint32_t b_off = sk_id * 4u;
                #pragma unroll
                for (uint32_t ks = 0u; ks < 4u; ++ks) {
                    if (ks < rem_w) {
                        const uint32_t p1_nib = shuffle_extract_mxfp4_lane_blk(w1_u4, g, t, ks);
                        const uint32_t p3_nib = shuffle_extract_mxfp4_lane_blk(w3_u4, g, t, ks);
                        uint32_t w1_b0 = 0u, w1_b1 = 0u, w3_b0 = 0u, w3_b1 = 0u;
                        sm121::expand_8fp4_to_mxf8f6f4_b(p1_nib, w1_b0, w1_b1);
                        sm121::expand_8fp4_to_mxf8f6f4_b(p3_nib, w3_b0, w3_b1);

                        const uint32_t a_col  = (b_off + ks) * 32u;
                        const uint32_t a0_0   = *reinterpret_cast<const uint32_t*>(&smem.sm_act_fp8[g][a_col + t * 4u]);
                        const uint32_t a1_0   = *reinterpret_cast<const uint32_t*>(&smem.sm_act_fp8[g + 8u][a_col + t * 4u]);
                        const uint32_t a2_0   = *reinterpret_cast<const uint32_t*>(&smem.sm_act_fp8[g][a_col + 16u + t * 4u]);
                        const uint32_t a3_0   = *reinterpret_cast<const uint32_t*>(&smem.sm_act_fp8[g + 8u][a_col + 16u + t * 4u]);
                        const uint32_t sfa_0  = *reinterpret_cast<const uint32_t*>(&smem.sm_act_sfa[(t & 1u) ? (g + 8u) : g][b_off]);

                        if (ks == 0u) {
                            sm121::mma_m16n8k32_mxf8f4<0u, 0u>(gate0_0, gate1_0, gate2_0, gate3_0, a0_0, a1_0, a2_0, a3_0, w1_b0, w1_b1, sfa_0, s1_pk);
                            sm121::mma_m16n8k32_mxf8f4<0u, 0u>(up0_0,   up1_0,   up2_0,   up3_0,   a0_0, a1_0, a2_0, a3_0, w3_b0, w3_b1, sfa_0, s3_pk);
                        } else if (ks == 1u) {
                            sm121::mma_m16n8k32_mxf8f4<1u, 1u>(gate0_0, gate1_0, gate2_0, gate3_0, a0_0, a1_0, a2_0, a3_0, w1_b0, w1_b1, sfa_0, s1_pk);
                            sm121::mma_m16n8k32_mxf8f4<1u, 1u>(up0_0,   up1_0,   up2_0,   up3_0,   a0_0, a1_0, a2_0, a3_0, w3_b0, w3_b1, sfa_0, s3_pk);
                        } else if (ks == 2u) {
                            sm121::mma_m16n8k32_mxf8f4<2u, 2u>(gate0_0, gate1_0, gate2_0, gate3_0, a0_0, a1_0, a2_0, a3_0, w1_b0, w1_b1, sfa_0, s1_pk);
                            sm121::mma_m16n8k32_mxf8f4<2u, 2u>(up0_0,   up1_0,   up2_0,   up3_0,   a0_0, a1_0, a2_0, a3_0, w3_b0, w3_b1, sfa_0, s3_pk);
                        } else {
                            sm121::mma_m16n8k32_mxf8f4<3u, 3u>(gate0_0, gate1_0, gate2_0, gate3_0, a0_0, a1_0, a2_0, a3_0, w1_b0, w1_b1, sfa_0, s1_pk);
                            sm121::mma_m16n8k32_mxf8f4<3u, 3u>(up0_0,   up1_0,   up2_0,   up3_0,   a0_0, a1_0, a2_0, a3_0, w3_b0, w3_b1, sfa_0, s3_pk);
                        }

                        if (m_valid > 16u) {
                            const uint32_t a0_1  = *reinterpret_cast<const uint32_t*>(&smem.sm_act_fp8[16u + g][a_col + t * 4u]);
                            const uint32_t a1_1  = *reinterpret_cast<const uint32_t*>(&smem.sm_act_fp8[24u + g][a_col + t * 4u]);
                            const uint32_t a2_1  = *reinterpret_cast<const uint32_t*>(&smem.sm_act_fp8[16u + g][a_col + 16u + t * 4u]);
                            const uint32_t a3_1  = *reinterpret_cast<const uint32_t*>(&smem.sm_act_fp8[24u + g][a_col + 16u + t * 4u]);
                            const uint32_t sfa_1 = *reinterpret_cast<const uint32_t*>(&smem.sm_act_sfa[(t & 1u) ? (24u + g) : (16u + g)][b_off]);

                            if (ks == 0u) {
                                sm121::mma_m16n8k32_mxf8f4<0u, 0u>(gate0_1, gate1_1, gate2_1, gate3_1, a0_1, a1_1, a2_1, a3_1, w1_b0, w1_b1, sfa_1, s1_pk);
                                sm121::mma_m16n8k32_mxf8f4<0u, 0u>(up0_1,   up1_1,   up2_1,   up3_1,   a0_1, a1_1, a2_1, a3_1, w3_b0, w3_b1, sfa_1, s3_pk);
                            } else if (ks == 1u) {
                                sm121::mma_m16n8k32_mxf8f4<1u, 1u>(gate0_1, gate1_1, gate2_1, gate3_1, a0_1, a1_1, a2_1, a3_1, w1_b0, w1_b1, sfa_1, s1_pk);
                                sm121::mma_m16n8k32_mxf8f4<1u, 1u>(up0_1,   up1_1,   up2_1,   up3_1,   a0_1, a1_1, a2_1, a3_1, w3_b0, w3_b1, sfa_1, s3_pk);
                            } else if (ks == 2u) {
                                sm121::mma_m16n8k32_mxf8f4<2u, 2u>(gate0_1, gate1_1, gate2_1, gate3_1, a0_1, a1_1, a2_1, a3_1, w1_b0, w1_b1, sfa_1, s1_pk);
                                sm121::mma_m16n8k32_mxf8f4<2u, 2u>(up0_1,   up1_1,   up2_1,   up3_1,   a0_1, a1_1, a2_1, a3_1, w3_b0, w3_b1, sfa_1, s3_pk);
                            } else {
                                sm121::mma_m16n8k32_mxf8f4<3u, 3u>(gate0_1, gate1_1, gate2_1, gate3_1, a0_1, a1_1, a2_1, a3_1, w1_b0, w1_b1, sfa_1, s1_pk);
                                sm121::mma_m16n8k32_mxf8f4<3u, 3u>(up0_1,   up1_1,   up2_1,   up3_1,   a0_1, a1_1, a2_1, a3_1, w3_b0, w3_b1, sfa_1, s3_pk);
                            }
                        }
                    }
                }
                __syncthreads();
            }

            /* Reduce 2-way Intra-CTA K-split (sk_id=1 -> SMEM, sk_id=0 adds & runs SiTU(4.0, 25.0)!) */
            const uint32_t c0_loc = n_warp * 8u + 2u * t;
            const uint32_t c1_loc = c0_loc + 1u;
            if (sk_id == 1u) {
                smem.sm_epi_situ[g][c0_loc]      = gate0_0;
                smem.sm_epi_situ[g][c1_loc]      = gate1_0;
                smem.sm_epi_situ[g + 8u][c0_loc] = gate2_0;
                smem.sm_epi_situ[g + 8u][c1_loc] = gate3_0;
                smem.sm_epi_up[g][c0_loc]        = up0_0;
                smem.sm_epi_up[g][c1_loc]        = up1_0;
                smem.sm_epi_up[g + 8u][c0_loc]   = up2_0;
                smem.sm_epi_up[g + 8u][c1_loc]   = up3_0;
                if (m_valid > 16u) {
                    smem.sm_epi_situ[16u + g][c0_loc] = gate0_1;
                    smem.sm_epi_situ[16u + g][c1_loc] = gate1_1;
                    smem.sm_epi_situ[24u + g][c0_loc] = gate2_1;
                    smem.sm_epi_situ[24u + g][c1_loc] = gate3_1;
                    smem.sm_epi_up[16u + g][c0_loc]   = up0_1;
                    smem.sm_epi_up[16u + g][c1_loc]   = up1_1;
                    smem.sm_epi_up[24u + g][c0_loc]   = up2_1;
                    smem.sm_epi_up[24u + g][c1_loc]   = up3_1;
                }
            }
            __syncthreads();

            if (sk_id == 0u) {
                const bool ok0 = ((n_tile + c0_loc) < moe_inter_local);
                const bool ok1 = ((n_tile + c1_loc) < moe_inter_local);
                smem.sm_epi_situ[g][c0_loc]      = ok0 ? sm121::situ_f32(gate0_0 + smem.sm_epi_situ[g][c0_loc],      up0_0 + smem.sm_epi_up[g][c0_loc])      : 0.0f;
                smem.sm_epi_situ[g][c1_loc]      = ok1 ? sm121::situ_f32(gate1_0 + smem.sm_epi_situ[g][c1_loc],      up1_0 + smem.sm_epi_up[g][c1_loc])      : 0.0f;
                smem.sm_epi_situ[g + 8u][c0_loc] = ok0 ? sm121::situ_f32(gate2_0 + smem.sm_epi_situ[g + 8u][c0_loc], up2_0 + smem.sm_epi_up[g + 8u][c0_loc]) : 0.0f;
                smem.sm_epi_situ[g + 8u][c1_loc] = ok1 ? sm121::situ_f32(gate3_0 + smem.sm_epi_situ[g + 8u][c1_loc], up3_0 + smem.sm_epi_up[g + 8u][c1_loc]) : 0.0f;
                if (m_valid > 16u) {
                    smem.sm_epi_situ[16u + g][c0_loc] = ok0 ? sm121::situ_f32(gate0_1 + smem.sm_epi_situ[16u + g][c0_loc], up0_1 + smem.sm_epi_up[16u + g][c0_loc]) : 0.0f;
                    smem.sm_epi_situ[16u + g][c1_loc] = ok1 ? sm121::situ_f32(gate1_1 + smem.sm_epi_situ[16u + g][c1_loc], up1_1 + smem.sm_epi_up[16u + g][c1_loc]) : 0.0f;
                    smem.sm_epi_situ[24u + g][c0_loc] = ok0 ? sm121::situ_f32(gate2_1 + smem.sm_epi_situ[24u + g][c0_loc], up2_1 + smem.sm_epi_up[24u + g][c0_loc]) : 0.0f;
                    smem.sm_epi_situ[24u + g][c1_loc] = ok1 ? sm121::situ_f32(gate3_1 + smem.sm_epi_situ[24u + g][c1_loc], up3_1 + smem.sm_epi_up[24u + g][c1_loc]) : 0.0f;
                }
            }
            __syncthreads();

            /* 8 warps cooperatively quantize the m_valid x 32-element SiTU block to MXFP8 */
            const uint32_t inter_k_blocks = moe_inter_local >> 5u;
            const uint32_t out_kb = n_tile >> 5u;
            for (uint32_t mr = warp_id; mr < m_valid; mr += 8u) {
                const float val = smem.sm_epi_situ[mr][lane];
                uint8_t q_e4  = 0u;
                uint8_t sc_u8 = 0x7Fu;
                sm121::warp_quantize_block32_mxfp8(val, q_e4, sc_u8);
                const size_t csr_row = static_cast<size_t>(p0 + m_off) + mr;
                if ((n_tile + lane) < moe_inter_local) {
                    out_inter_fp8[csr_row * moe_inter_local + n_tile + lane] =
                        sm121::dev_fp8_from_bits(q_e4);
                }
                if (lane == 0u && out_kb < inter_k_blocks) {
                    out_inter_scales_rm[csr_row * inter_k_blocks + out_kb] =
                        sm121::dev_ue8m0_from_bits(sc_u8);
                }
            }
            __syncthreads();
        }
    }
}

/* ============================================================================
 * 3. 192-CTA LPT Work-Stealing Grouped MXFP8 x MXFP4 W2 Kernel
 *    - 16-col d_tile (224 tasks/expert at D_lat=3584 -> saturates all 48 SMs even for 1 expert!)
 *    - 128 threads = 4 warps/CTA (2 N-warps x 2-way Intra-CTA K-split across 128B cachelines!)
 *    - Supports InlineW2ScaleDesc, SfAtom32x4, and Hybrid 1b/2b/raw row scales!
 * ============================================================================ */

__device__ __forceinline__ uint32_t load_w2_4scales(
    const InlineW2ScaleDesc* inline_descs,
    const ue8m0_t* sfatom_base,
    size_t padded_k_blocks,
    const uint8_t* hybrid_blob,
    const uint32_t* hybrid_offs,
    size_t global_row,
    size_t local_row_in_mat,
    uint32_t kb0)
{
    if (inline_descs != nullptr) {
        const uint32_t desc_word = inline_descs[global_row].word;
        if (sm121::dev_inline_w2_is_inline(desc_word)) {
            return sm121::dev_inline_w2_unpack_4scales(desc_word, kb0);
        }
    }
    return load_4scales_sfatom_or_hybrid(
        sfatom_base, padded_k_blocks, hybrid_blob, hybrid_offs,
        global_row, local_row_in_mat, kb0);
}

__global__ void s16_moe_lpt144_w2_mxfp4_kernel(
    const fp8_e4m3_t* __restrict__ inter_fp8,
    const ue8m0_t* __restrict__ inter_scales_rm,
    const int32_t* __restrict__ expert_offsets,
    const int32_t* __restrict__ expert_rows,
    const int32_t* __restrict__ expert_kslots,
    const float* __restrict__ expert_rweights,
    const uint16_t* __restrict__ lpt_active_exps,
    const uint32_t* __restrict__ num_active_exps_ptr,
    const mxfp4_e2m1x2_t* __restrict__ w2_packed,
    const ue8m0_t* __restrict__ w2_sfatom,
    const uint8_t* __restrict__ w2_hybrid_blob,
    const uint32_t* __restrict__ w2_hybrid_offs,
    const InlineW2ScaleDesc* __restrict__ w2_inline_descs,
    bf16_t* __restrict__ out_pair_bf16, /* [M, top_k, latent_dim] */
    uint32_t* __restrict__ work_counter_w2,
    uint32_t top_k,
    uint32_t latent_dim,
    uint32_t moe_inter_local)
{
    __shared__ MoeLptMxfp4TileSmem smem;
    static_assert(sizeof(MoeLptMxfp4TileSmem) <= 101376, "GB10 sm_121a 99 KiB SMEM limit");

    const uint32_t num_active      = *num_active_exps_ptr;
    const uint32_t d_tiles_per_exp = (latent_dim + 15u) / 16u; /* 16 cols/CTA -> 224 tasks/expert! */
    const uint32_t total_tasks     = num_active * d_tiles_per_exp;
    if (total_tasks == 0u) return;

    const uint32_t tid     = threadIdx.x; /* 128 threads = 4 warps */
    const uint32_t warp_id = tid >> 5u;
    const uint32_t lane    = tid & 31u;
    const uint32_t g       = lane >> 2u;
    const uint32_t t       = lane & 3u;
    const uint32_t sk_id   = warp_id >> 1u; /* 0 (warps 0..1 -> ks 0..3) or 1 (warps 2..3 -> ks 4..7) */
    const uint32_t n_warp  = warp_id & 1u;  /* 0..1 -> 8 cols each = 16 cols */

    const uint32_t k_blocks        = moe_inter_local >> 5u;
    const size_t padded_k_blocks   = sm121::dev_padded_k_blocks_4(k_blocks);
    const size_t sfatom_exp_stride = sm121::dev_sfatom_size_bytes(latent_dim, k_blocks);
    const uint64_t evict_first     = sm121::l2_policy_evict_first();

    for (;;) {
        if (tid == 0u) {
            smem.task_idx = atomicAdd(work_counter_w2, 1u);
        }
        __syncthreads();
        const uint32_t task = smem.task_idx;
        if (task >= total_tasks) break;

        const uint32_t ei     = task / d_tiles_per_exp;
        const uint32_t d_tile = (task - ei * d_tiles_per_exp) * 16u;
        const uint32_t lid    = lpt_active_exps[ei];

        const int32_t p0    = expert_offsets[lid];
        const int32_t p1    = expert_offsets[lid + 1u];
        const int32_t m_cnt = p1 - p0;
        if (m_cnt <= 0) continue;

        const uint32_t g_d     = d_tile + n_warp * 8u + g;
        const bool d_valid     = (g_d < latent_dim);
        const size_t w2_row    = static_cast<size_t>(lid) * latent_dim + (d_valid ? g_d : 0u);
        const uint4* w2_u4_ptr = reinterpret_cast<const uint4*>(
            reinterpret_cast<const uint8_t*>(w2_packed) + w2_row * (moe_inter_local >> 1u));
        const ue8m0_t* exp_sf  = (w2_sfatom != nullptr) ? (w2_sfatom + lid * sfatom_exp_stride) : nullptr;

        for (int32_t m_off = 0; m_off < m_cnt; m_off += static_cast<int32_t>(MoeLptMxfp4TileSmem::kMTile)) {
            const uint32_t m_valid = static_cast<uint32_t>(
                min(static_cast<int32_t>(MoeLptMxfp4TileSmem::kMTile), m_cnt - m_off));
            if (tid < MoeLptMxfp4TileSmem::kMTile) {
                if (tid < m_valid) {
                    const int32_t csr_idx    = p0 + m_off + static_cast<int32_t>(tid);
                    smem.sm_token_rows[tid]  = expert_rows[csr_idx];
                    smem.sm_topk_slots[tid]  = expert_kslots[csr_idx];
                    smem.sm_weights[tid]     = expert_rweights[csr_idx];
                } else {
                    smem.sm_token_rows[tid]  = -1;
                    smem.sm_topk_slots[tid]  = 0;
                    smem.sm_weights[tid]     = 0.0f;
                }
            }
            const uint32_t m_pad = (m_valid <= 16u) ? 16u : 32u;
            for (uint32_t u = tid; u < m_pad * 16u; u += 128u) {
                const uint32_t mr = u >> 4u;
                if (mr >= m_valid) {
                    reinterpret_cast<uint4*>(smem.sm_act_fp8[mr])[u & 15u] = make_uint4(0u, 0u, 0u, 0u);
                }
            }
            if (tid < m_pad && tid >= m_valid) {
                *reinterpret_cast<uint64_t*>(smem.sm_act_sfa[tid]) = 0x7F7F7F7F7F7F7F7FULL;
            }
            __syncthreads();

            float acc0_0 = 0.0f, acc1_0 = 0.0f, acc2_0 = 0.0f, acc3_0 = 0.0f;
            float acc0_1 = 0.0f, acc1_1 = 0.0f, acc2_1 = 0.0f, acc3_1 = 0.0f;

            for (uint32_t kb0 = 0u; kb0 < k_blocks; kb0 += 8u) {
                /* 1. Issue 128B full-cacheline L2::evict_first weight loads FIRST! */
                const uint32_t kb_w = kb0 + sk_id * 4u;
                uint4 w2_u4 = make_uint4(0u, 0u, 0u, 0u);
                uint32_t s2_pk = 0x7F7F7F7Fu;
                if (d_valid && kb_w < k_blocks) {
                    if ((kb_w + t) < k_blocks) {
                        w2_u4 = sm121::ld_global_u4_pol(w2_u4_ptr + kb_w + t, evict_first);
                    }
                    s2_pk = load_w2_4scales(
                        w2_inline_descs, exp_sf, padded_k_blocks,
                        w2_hybrid_blob, w2_hybrid_offs, w2_row, g_d, kb_w);
                }

                /* 2. Coalesced load of ONLY [m_valid, 256] intermediate MXFP8 + [m_valid, 8] scales! */
                const uint32_t rem_kb8 = min(8u, k_blocks - kb0);
                for (uint32_t u = tid; u < m_valid * 16u; u += 128u) {
                    const uint32_t mr  = u >> 4u;
                    const uint32_t c16 = u & 15u;
                    uint4 val = make_uint4(0u, 0u, 0u, 0u);
                    if ((kb0 * 32u + c16 * 16u) < moe_inter_local) {
                        const size_t csr_row = static_cast<size_t>(p0 + m_off) + mr;
                        const uint4* src = reinterpret_cast<const uint4*>(
                            reinterpret_cast<const uint8_t*>(inter_fp8) +
                            csr_row * moe_inter_local + kb0 * 32u);
                        val = __ldg(src + c16);
                    }
                    reinterpret_cast<uint4*>(smem.sm_act_fp8[mr])[c16] = val;
                }
                if (tid < m_valid) {
                    const size_t csr_row = static_cast<size_t>(p0 + m_off) + tid;
                    const ue8m0_t* sptr  = inter_scales_rm + csr_row * k_blocks + kb0;
                    uint64_t sv = 0x7F7F7F7F7F7F7F7FULL;
                    if (rem_kb8 == 8u && ((reinterpret_cast<uintptr_t>(sptr) & 7ULL) == 0ULL)) {
                        sv = *reinterpret_cast<const uint64_t*>(sptr);
                    } else {
                        uint8_t sb[8] = {0x7Fu,0x7Fu,0x7Fu,0x7Fu,0x7Fu,0x7Fu,0x7Fu,0x7Fu};
                        for (uint32_t b = 0u; b < rem_kb8; ++b) sb[b] = sptr[b].bits;
                        sv = static_cast<uint64_t>(sb[0])
                           | (static_cast<uint64_t>(sb[1]) << 8u)
                           | (static_cast<uint64_t>(sb[2]) << 16u)
                           | (static_cast<uint64_t>(sb[3]) << 24u)
                           | (static_cast<uint64_t>(sb[4]) << 32u)
                           | (static_cast<uint64_t>(sb[5]) << 40u)
                           | (static_cast<uint64_t>(sb[6]) << 48u)
                           | (static_cast<uint64_t>(sb[7]) << 56u);
                    }
                    *reinterpret_cast<uint64_t*>(smem.sm_act_sfa[tid]) = sv;
                }
                __syncthreads();

                const uint32_t rem_w = (kb_w < k_blocks) ? min(4u, k_blocks - kb_w) : 0u;
                const uint32_t b_off = sk_id * 4u;
                #pragma unroll
                for (uint32_t ks = 0u; ks < 4u; ++ks) {
                    if (ks < rem_w) {
                        const uint32_t p2_nib = shuffle_extract_mxfp4_lane_blk(w2_u4, g, t, ks);
                        uint32_t w2_b0 = 0u, w2_b1 = 0u;
                        sm121::expand_8fp4_to_mxf8f6f4_b(p2_nib, w2_b0, w2_b1);

                        const uint32_t a_col = (b_off + ks) * 32u;
                        const uint32_t a0_0  = *reinterpret_cast<const uint32_t*>(&smem.sm_act_fp8[g][a_col + t * 4u]);
                        const uint32_t a1_0  = *reinterpret_cast<const uint32_t*>(&smem.sm_act_fp8[g + 8u][a_col + t * 4u]);
                        const uint32_t a2_0  = *reinterpret_cast<const uint32_t*>(&smem.sm_act_fp8[g][a_col + 16u + t * 4u]);
                        const uint32_t a3_0  = *reinterpret_cast<const uint32_t*>(&smem.sm_act_fp8[g + 8u][a_col + 16u + t * 4u]);
                        const uint32_t sfa_0 = *reinterpret_cast<const uint32_t*>(&smem.sm_act_sfa[(t & 1u) ? (g + 8u) : g][b_off]);

                        if (ks == 0u)      sm121::mma_m16n8k32_mxf8f4<0u, 0u>(acc0_0, acc1_0, acc2_0, acc3_0, a0_0, a1_0, a2_0, a3_0, w2_b0, w2_b1, sfa_0, s2_pk);
                        else if (ks == 1u) sm121::mma_m16n8k32_mxf8f4<1u, 1u>(acc0_0, acc1_0, acc2_0, acc3_0, a0_0, a1_0, a2_0, a3_0, w2_b0, w2_b1, sfa_0, s2_pk);
                        else if (ks == 2u) sm121::mma_m16n8k32_mxf8f4<2u, 2u>(acc0_0, acc1_0, acc2_0, acc3_0, a0_0, a1_0, a2_0, a3_0, w2_b0, w2_b1, sfa_0, s2_pk);
                        else               sm121::mma_m16n8k32_mxf8f4<3u, 3u>(acc0_0, acc1_0, acc2_0, acc3_0, a0_0, a1_0, a2_0, a3_0, w2_b0, w2_b1, sfa_0, s2_pk);

                        if (m_valid > 16u) {
                            const uint32_t a0_1  = *reinterpret_cast<const uint32_t*>(&smem.sm_act_fp8[16u + g][a_col + t * 4u]);
                            const uint32_t a1_1  = *reinterpret_cast<const uint32_t*>(&smem.sm_act_fp8[24u + g][a_col + t * 4u]);
                            const uint32_t a2_1  = *reinterpret_cast<const uint32_t*>(&smem.sm_act_fp8[16u + g][a_col + 16u + t * 4u]);
                            const uint32_t a3_1  = *reinterpret_cast<const uint32_t*>(&smem.sm_act_fp8[24u + g][a_col + 16u + t * 4u]);
                            const uint32_t sfa_1 = *reinterpret_cast<const uint32_t*>(&smem.sm_act_sfa[(t & 1u) ? (24u + g) : (16u + g)][b_off]);

                            if (ks == 0u)      sm121::mma_m16n8k32_mxf8f4<0u, 0u>(acc0_1, acc1_1, acc2_1, acc3_1, a0_1, a1_1, a2_1, a3_1, w2_b0, w2_b1, sfa_1, s2_pk);
                            else if (ks == 1u) sm121::mma_m16n8k32_mxf8f4<1u, 1u>(acc0_1, acc1_1, acc2_1, acc3_1, a0_1, a1_1, a2_1, a3_1, w2_b0, w2_b1, sfa_1, s2_pk);
                            else if (ks == 2u) sm121::mma_m16n8k32_mxf8f4<2u, 2u>(acc0_1, acc1_1, acc2_1, acc3_1, a0_1, a1_1, a2_1, a3_1, w2_b0, w2_b1, sfa_1, s2_pk);
                            else               sm121::mma_m16n8k32_mxf8f4<3u, 3u>(acc0_1, acc1_1, acc2_1, acc3_1, a0_1, a1_1, a2_1, a3_1, w2_b0, w2_b1, sfa_1, s2_pk);
                        }
                    }
                }
                __syncthreads();
            }

            /* Reduce 2-way Intra-CTA K-split and write lock-free into (token_row, kslot)! */
            const uint32_t c0_loc = n_warp * 8u + 2u * t;
            const uint32_t c1_loc = c0_loc + 1u;
            if (sk_id == 1u) {
                smem.sm_epi_situ[g][c0_loc]      = acc0_0;
                smem.sm_epi_situ[g][c1_loc]      = acc1_0;
                smem.sm_epi_situ[g + 8u][c0_loc] = acc2_0;
                smem.sm_epi_situ[g + 8u][c1_loc] = acc3_0;
                if (m_valid > 16u) {
                    smem.sm_epi_situ[16u + g][c0_loc] = acc0_1;
                    smem.sm_epi_situ[16u + g][c1_loc] = acc1_1;
                    smem.sm_epi_situ[24u + g][c0_loc] = acc2_1;
                    smem.sm_epi_situ[24u + g][c1_loc] = acc3_1;
                }
            }
            __syncthreads();

            if (sk_id == 0u) {
                const uint32_t c0 = d_tile + c0_loc;
                const uint32_t c1 = d_tile + c1_loc;
                if (g < m_valid) {
                    const size_t dst_off =
                        (static_cast<size_t>(smem.sm_token_rows[g]) * top_k +
                         static_cast<size_t>(smem.sm_topk_slots[g])) * latent_dim;
                    const float rw = smem.sm_weights[g];
                    if (c0 < latent_dim) out_pair_bf16[dst_off + c0] = bf16_t::from_float((acc0_0 + smem.sm_epi_situ[g][c0_loc]) * rw);
                    if (c1 < latent_dim) out_pair_bf16[dst_off + c1] = bf16_t::from_float((acc1_0 + smem.sm_epi_situ[g][c1_loc]) * rw);
                }
                if ((g + 8u) < m_valid) {
                    const size_t dst_off =
                        (static_cast<size_t>(smem.sm_token_rows[g + 8u]) * top_k +
                         static_cast<size_t>(smem.sm_topk_slots[g + 8u])) * latent_dim;
                    const float rw = smem.sm_weights[g + 8u];
                    if (c0 < latent_dim) out_pair_bf16[dst_off + c0] = bf16_t::from_float((acc2_0 + smem.sm_epi_situ[g + 8u][c0_loc]) * rw);
                    if (c1 < latent_dim) out_pair_bf16[dst_off + c1] = bf16_t::from_float((acc3_0 + smem.sm_epi_situ[g + 8u][c1_loc]) * rw);
                }
                if (m_valid > 16u) {
                    if ((16u + g) < m_valid) {
                        const size_t dst_off =
                            (static_cast<size_t>(smem.sm_token_rows[16u + g]) * top_k +
                             static_cast<size_t>(smem.sm_topk_slots[16u + g])) * latent_dim;
                        const float rw = smem.sm_weights[16u + g];
                        if (c0 < latent_dim) out_pair_bf16[dst_off + c0] = bf16_t::from_float((acc0_1 + smem.sm_epi_situ[16u + g][c0_loc]) * rw);
                        if (c1 < latent_dim) out_pair_bf16[dst_off + c1] = bf16_t::from_float((acc1_1 + smem.sm_epi_situ[16u + g][c1_loc]) * rw);
                    }
                    if ((24u + g) < m_valid) {
                        const size_t dst_off =
                            (static_cast<size_t>(smem.sm_token_rows[24u + g]) * top_k +
                             static_cast<size_t>(smem.sm_topk_slots[24u + g])) * latent_dim;
                        const float rw = smem.sm_weights[24u + g];
                        if (c0 < latent_dim) out_pair_bf16[dst_off + c0] = bf16_t::from_float((acc2_1 + smem.sm_epi_situ[24u + g][c0_loc]) * rw);
                        if (c1 < latent_dim) out_pair_bf16[dst_off + c1] = bf16_t::from_float((acc3_1 + smem.sm_epi_situ[24u + g][c1_loc]) * rw);
                    }
                }
            }
            __syncthreads();
        }
    }
}

/* ============================================================================
 * 4. Ascending-Expert-ID Latent Combine + discard.global.L2 + Post-Combine
 *    RMSNorm(3584) (STRICTLY AFTER Cross-GPU 3584-D Latent Reduction!)
 * ============================================================================ */

__global__ void s16_moe_combine_ascending_discard_kernel(
    bf16_t* __restrict__ pair_out_scratch,
    float* __restrict__ out_latent_partial_f32,
    uint32_t num_tokens,
    uint32_t top_k,
    uint32_t latent_dim)
{
    const uint32_t m = blockIdx.x;
    if (m >= num_tokens) return;

    for (uint32_t d = threadIdx.x; d < latent_dim; d += blockDim.x) {
        float sum = 0.0f;
        for (uint32_t k = 0u; k < top_k; ++k) {
            const size_t idx = (static_cast<size_t>(m) * top_k + k) * latent_dim + d;
            sum += pair_out_scratch[idx].to_float();
        }
        out_latent_partial_f32[static_cast<size_t>(m) * latent_dim + d] = sum;
    }
    __syncthreads();

    uint8_t* row_base = reinterpret_cast<uint8_t*>(
        pair_out_scratch + static_cast<size_t>(m) * top_k * latent_dim);
    const size_t row_bytes = static_cast<size_t>(top_k) * latent_dim * sizeof(bf16_t);
    const uintptr_t start_aligned = (reinterpret_cast<uintptr_t>(row_base) + 127ULL) & ~127ULL;
    const uintptr_t end_addr      = reinterpret_cast<uintptr_t>(row_base) + row_bytes;
    for (uintptr_t p = start_aligned + static_cast<uintptr_t>(threadIdx.x) * 128ULL;
         p + 128ULL <= end_addr;
         p += static_cast<uintptr_t>(blockDim.x) * 128ULL) {
        sm121::discard_global_l2_128(reinterpret_cast<void*>(p));
    }
}

__global__ void s16_moe_post_combine_rmsnorm3584_kernel(
    const float* __restrict__ reduced_latent_f32,
    const bf16_t* __restrict__ routed_norm_weight,
    bf16_t* __restrict__ out_normed_latent_bf16,
    uint32_t num_tokens,
    uint32_t latent_dim,
    float eps)
{
    __shared__ float sm_warp_sq[8];
    __shared__ float sm_inv_rms;

    const uint32_t m = blockIdx.x;
    if (m >= num_tokens) return;

    const uint32_t tid     = threadIdx.x; /* 256 threads = 8 warps */
    const uint32_t warp_id = tid >> 5u;
    const uint32_t lane    = tid & 31u;
    const float* src       = reduced_latent_f32 + static_cast<size_t>(m) * latent_dim;
    bf16_t* dst            = out_normed_latent_bf16 + static_cast<size_t>(m) * latent_dim;

    float sq = 0.0f;
    for (uint32_t d = tid; d < latent_dim; d += blockDim.x) {
        const float v = src[d];
        sq += v * v;
    }
    const float wsq = sm121::warp_sum_f32(sq);
    if (lane == 0u) sm_warp_sq[warp_id] = wsq;
    __syncthreads();

    if (warp_id == 0u) {
        float tot = (lane < 8u) ? sm_warp_sq[lane] : 0.0f;
        tot = sm121::warp_sum_f32(tot);
        if (lane == 0u) {
            sm_inv_rms = rsqrtf((tot / static_cast<float>(latent_dim)) + eps);
        }
    }
    __syncthreads();

    const float inv_rms = sm_inv_rms;
    for (uint32_t d = tid; d < latent_dim; d += blockDim.x) {
        dst[d] = bf16_t::from_float(src[d] * inv_rms * routed_norm_weight[d].to_float());
    }
}

/* ============================================================================
 * 5. Lossless BF16 (m16n8k16) & Opt-In MXFP8 2D-TMA (m16n8k32) Dense /
 *    shared_experts GEMMs with 2-Wave Wormhole HOST_NUMA Doorbell Epilogues,
 *    PLUS Narrow-M / Wave-Balanced LPDDR5x Ceiling Fast Paths!
 * ============================================================================ */

__device__ __forceinline__ void dev_write_gemm_out(float* dst, size_t idx, float val) {
    dst[idx] = val;
}

__device__ __forceinline__ void dev_write_gemm_out(bf16_t* dst, size_t idx, float val) {
    dst[idx] = bf16_t::from_float(val);
}

__device__ __forceinline__ void dev_atomic_add_gemm_out(float* dst, size_t idx, float val) {
    atomicAdd(&dst[idx], val);
}

__device__ __forceinline__ void dev_atomic_add_gemm_out(bf16_t* dst, size_t idx, float val) {
    /* Only instantiated when USE_GRID_SPLITK == false for bf16_t! */
    dst[idx] = bf16_t::from_float(val);
}

/* 5A. Narrow-M (M <= 8) Coalesced uint4 Intra-CTA Split-K Kernel (201..258 GB/s Cold DRAM!) */
template <typename OutT, uint32_t MAX_M, uint32_t CTA_WARPS, uint32_t SK_WARPS>
__global__ void s16_gemm_bf16_narrow_m_subtile_kernel(
    const bf16_t* __restrict__ a_bf16,
    const bf16_t* __restrict__ w_bf16,
    OutT* __restrict__ out_ptr,
    uint32_t M,
    uint32_t N,
    uint32_t K)
{
    static constexpr uint32_t kRowsPerCta = CTA_WARPS / SK_WARPS;
    __shared__ Bf16NarrowMSubtileSmem<CTA_WARPS, MAX_M> smem;
    static_assert(sizeof(Bf16NarrowMSubtileSmem<CTA_WARPS, MAX_M>) <= 101376, "GB10 sm_121a 99 KiB SMEM limit");

    uint32_t nx = blockIdx.x;
    uint32_t my = blockIdx.y;
    if (gridDim.y > 1u) {
        constexpr uint32_t kGroupN = 32u;
        const uint32_t linear = blockIdx.y * gridDim.x + blockIdx.x;
        const uint32_t grp_sz = kGroupN * gridDim.y;
        const uint32_t grp_id = linear / grp_sz;
        const uint32_t in_grp = linear % grp_sz;
        const uint32_t cur_gn = min(kGroupN, gridDim.x - grp_id * kGroupN);
        nx = grp_id * kGroupN + (in_grp % cur_gn);
        my = in_grp / cur_gn;
    }

    const uint32_t tid        = threadIdx.x;
    const uint32_t warp_id    = tid >> 5u;
    const uint32_t lane       = tid & 31u;
    const uint32_t row_in_cta = warp_id / SK_WARPS;
    const uint32_t sk_id      = warp_id % SK_WARPS;
    const uint32_t cta_n_base = nx * kRowsPerCta;
    const uint32_t n          = cta_n_base + row_in_cta;
    const uint32_t m_base     = my * MAX_M;
    if (cta_n_base >= N || m_base >= M) return;
    const bool     n_valid    = (n < N);

    const uint32_t k_u4    = K >> 3u;
    const uint4* w_row_u4  = reinterpret_cast<const uint4*>(
        w_bf16 + static_cast<size_t>(n_valid ? n : cta_n_base) * K);
    const uint4* a_u4_base = reinterpret_cast<const uint4*>(a_bf16 + static_cast<size_t>(m_base) * K);
    const uint32_t m_rem   = min(MAX_M, M - m_base);

    float acc[MAX_M];
    #pragma unroll
    for (uint32_t m = 0u; m < MAX_M; ++m) acc[m] = 0.0f;

    if (n_valid) {
        const uint32_t stride = 32u * SK_WARPS;
        uint32_t idx = sk_id * 32u + lane;
        for (; idx + 3u * stride < k_u4; idx += 4u * stride) {
            const uint4 w0 = __ldg(w_row_u4 + idx);
            const uint4 w1 = __ldg(w_row_u4 + idx + stride);
            const uint4 w2 = __ldg(w_row_u4 + idx + 2u * stride);
            const uint4 w3 = __ldg(w_row_u4 + idx + 3u * stride);
            #pragma unroll
            for (uint32_t m = 0u; m < MAX_M; ++m) {
                if (m < m_rem) {
                    const uint4* am = a_u4_base + static_cast<size_t>(m) * k_u4;
                    acc[m] += dev_dot_bf16x8_u4(__ldg(am + idx), w0) +
                              dev_dot_bf16x8_u4(__ldg(am + idx + stride), w1) +
                              dev_dot_bf16x8_u4(__ldg(am + idx + 2u * stride), w2) +
                              dev_dot_bf16x8_u4(__ldg(am + idx + 3u * stride), w3);
                }
            }
        }
        for (; idx < k_u4; idx += stride) {
            const uint4 w0 = __ldg(w_row_u4 + idx);
            #pragma unroll
            for (uint32_t m = 0u; m < MAX_M; ++m) {
                if (m < m_rem) {
                    acc[m] += dev_dot_bf16x8_u4(__ldg(a_u4_base + static_cast<size_t>(m) * k_u4 + idx), w0);
                }
            }
        }
    }

    #pragma unroll
    for (uint32_t m = 0u; m < MAX_M; ++m) {
        acc[m] = sm121::warp_sum_f32(acc[m]);
        if constexpr (SK_WARPS == 1u) {
            if (n_valid && lane == 0u && m < m_rem) {
                dev_write_gemm_out(out_ptr, static_cast<size_t>(m_base + m) * N + n, acc[m]);
            }
        } else {
            if (lane == 0u) smem.sm_red[warp_id][m] = acc[m];
        }
    }
    if constexpr (SK_WARPS > 1u) {
        __syncthreads();
        if (n_valid && sk_id == 0u && lane == 0u) {
            #pragma unroll
            for (uint32_t m = 0u; m < MAX_M; ++m) {
                if (m < m_rem) {
                    float sum = 0.0f;
                    #pragma unroll
                    for (uint32_t s = 0u; s < SK_WARPS; ++s) {
                        sum += smem.sm_red[row_in_cta * SK_WARPS + s][m];
                    }
                    dev_write_gemm_out(out_ptr, static_cast<size_t>(m_base + m) * N + n, sum);
                }
            }
        }
    }
}

/* 5B. Direct-Register-B + M_TILE=32 SMEM-A Tensor-Core BF16 Kernel (M = 1..32 & Narrow-N Prefill)
 *     Reads W strictly ONCE at M <= 32 (grid.y = 1!), full 128B cacheline per weight row! */
template <typename OutT, uint32_t N_WARPS, uint32_t SK_WARPS, bool USE_GRID_SPLITK>
__global__ void s16_gemm_bf16_tc_regb_m32_kernel(
    const bf16_t* __restrict__ a_bf16,
    const bf16_t* __restrict__ w_bf16,
    OutT* __restrict__ out_ptr,
    uint32_t M,
    uint32_t N,
    uint32_t K)
{
    static constexpr uint32_t kTotalWarps = N_WARPS * SK_WARPS;
    static constexpr uint32_t kNTile      = N_WARPS * 8u;
    static constexpr uint32_t kKStep      = SK_WARPS * 64u;

    __shared__ Bf16TcRegBM32Smem<N_WARPS, SK_WARPS> smem;
    static_assert(sizeof(Bf16TcRegBM32Smem<N_WARPS, SK_WARPS>) <= 101376, "GB10 sm_121a 99 KiB SMEM limit");

    const uint32_t n_tiles = gridDim.x;
    const uint32_t m_tiles = gridDim.y;
    uint32_t nt = blockIdx.x;
    uint32_t mt = blockIdx.y;
    if (m_tiles > 1u) {
        constexpr uint32_t kGroupN = 16u;
        const uint32_t linear = blockIdx.y * n_tiles + blockIdx.x;
        const uint32_t grp_sz = kGroupN * m_tiles;
        const uint32_t grp_id = linear / grp_sz;
        const uint32_t in_grp = linear % grp_sz;
        const uint32_t cur_gn = min(kGroupN, n_tiles - grp_id * kGroupN);
        nt = grp_id * kGroupN + (in_grp % cur_gn);
        mt = in_grp / cur_gn;
    }

    const uint32_t n_base = nt * kNTile;
    const uint32_t m_base = mt * 32u;
    if (n_base >= N || m_base >= M) return;

    const uint32_t tid     = threadIdx.x;
    const uint32_t warp_id = tid >> 5u;
    const uint32_t lane    = tid & 31u;
    const uint32_t g       = lane >> 2u;
    const uint32_t t       = lane & 3u;

    const uint32_t n_warp  = warp_id / SK_WARPS;
    const uint32_t sk_id   = warp_id % SK_WARPS;
    const uint32_t m_valid = min(32u, M - m_base);

    const uint32_t g_n      = n_base + n_warp * 8u + g;
    const bool     n_valid  = (g_n < N);
    const uint4*   w_u4_ptr = reinterpret_cast<const uint4*>(
        w_bf16 + static_cast<size_t>(n_valid ? g_n : 0u) * K);

    for (uint32_t idx = tid; idx < 32u * (kKStep + 8u); idx += kTotalWarps * 32u) {
        const uint32_t r = idx / (kKStep + 8u);
        if (r >= m_valid) smem.sm_a[r][idx % (kKStep + 8u)] = 0u;
    }
    __syncthreads();

    uint32_t k_begin = 0u;
    uint32_t k_end   = K;
    if constexpr (USE_GRID_SPLITK) {
        const uint32_t sk_grid      = gridDim.z;
        const uint32_t k_steps_tot  = (K + kKStep - 1u) / kKStep;
        const uint32_t steps_per_sk = (k_steps_tot + sk_grid - 1u) / sk_grid;
        k_begin = min(K, blockIdx.z * steps_per_sk * kKStep);
        k_end   = min(K, (blockIdx.z + 1u) * steps_per_sk * kKStep);
    }

    float d0_0 = 0.0f, d1_0 = 0.0f, d2_0 = 0.0f, d3_0 = 0.0f;
    float d0_1 = 0.0f, d1_1 = 0.0f, d2_1 = 0.0f, d3_1 = 0.0f;
    const uint32_t k_u4_total = K >> 3u;

    for (uint32_t k0 = k_begin; k0 < k_end; k0 += kKStep) {
        const uint32_t w_u4_off = (k0 >> 3u) + sk_id * 8u;
        uint4 w_lo = make_uint4(0u, 0u, 0u, 0u);
        uint4 w_hi = make_uint4(0u, 0u, 0u, 0u);
        if (n_valid && (k0 + sk_id * 64u) < k_end) {
            if ((w_u4_off + t) < k_u4_total)      w_lo = __ldg(w_u4_ptr + w_u4_off + t);
            if ((w_u4_off + 4u + t) < k_u4_total) w_hi = __ldg(w_u4_ptr + w_u4_off + 4u + t);
        }

        constexpr uint32_t kRowU4  = kKStep >> 3u;
        const uint32_t total_a_u4  = m_valid * kRowU4;
        const uint32_t a_u4_base_k = k0 >> 3u;
        const uint32_t k_u4_limit  = k_end >> 3u;
        for (uint32_t u = tid; u < total_a_u4; u += kTotalWarps * 32u) {
            const uint32_t r  = u / kRowU4;
            const uint32_t c8 = u % kRowU4;
            uint4 av = make_uint4(0u, 0u, 0u, 0u);
            if ((a_u4_base_k + c8) < k_u4_limit) {
                av = __ldg(reinterpret_cast<const uint4*>(
                    a_bf16 + static_cast<size_t>(m_base + r) * K) + a_u4_base_k + c8);
            }
            *reinterpret_cast<uint4*>(&smem.sm_a[r][c8 * 8u]) = av;
        }
        __syncthreads();

        auto pick_word = [](const uint4& v, uint32_t idx) -> uint32_t {
            if (idx == 0u) return v.x;
            if (idx == 1u) return v.y;
            if (idx == 2u) return v.z;
            return v.w;
        };
        auto run_2_k16 = [&](const uint4& w_vec, uint32_t k_smem_base) {
            #pragma unroll
            for (uint32_t sub = 0u; sub < 2u; ++sub) {
                const int s0 = static_cast<int>((g << 2u) | (2u * sub + 0u));
                const int s1 = static_cast<int>((g << 2u) | (2u * sub + 1u));
                const uint4 u0 = make_uint4(
                    __shfl_sync(0xFFFFFFFFu, w_vec.x, s0), __shfl_sync(0xFFFFFFFFu, w_vec.y, s0),
                    __shfl_sync(0xFFFFFFFFu, w_vec.z, s0), __shfl_sync(0xFFFFFFFFu, w_vec.w, s0));
                const uint4 u1 = make_uint4(
                    __shfl_sync(0xFFFFFFFFu, w_vec.x, s1), __shfl_sync(0xFFFFFFFFu, w_vec.y, s1),
                    __shfl_sync(0xFFFFFFFFu, w_vec.z, s1), __shfl_sync(0xFFFFFFFFu, w_vec.w, s1));
                const uint32_t b0 = pick_word(u0, t);
                const uint32_t b1 = pick_word(u1, t);

                const uint32_t k_sub = k_smem_base + sub * 16u;
                const uint32_t a0_0 = *reinterpret_cast<const uint32_t*>(&smem.sm_a[g][k_sub + 2u * t]);
                const uint32_t a1_0 = *reinterpret_cast<const uint32_t*>(&smem.sm_a[g + 8u][k_sub + 2u * t]);
                const uint32_t a2_0 = *reinterpret_cast<const uint32_t*>(&smem.sm_a[g][k_sub + 8u + 2u * t]);
                const uint32_t a3_0 = *reinterpret_cast<const uint32_t*>(&smem.sm_a[g + 8u][k_sub + 8u + 2u * t]);
                sm121::mma_m16n8k16_bf16(d0_0, d1_0, d2_0, d3_0, a0_0, a1_0, a2_0, a3_0, b0, b1);

                if (m_valid > 16u) {
                    const uint32_t a0_1 = *reinterpret_cast<const uint32_t*>(&smem.sm_a[16u + g][k_sub + 2u * t]);
                    const uint32_t a1_1 = *reinterpret_cast<const uint32_t*>(&smem.sm_a[24u + g][k_sub + 2u * t]);
                    const uint32_t a2_1 = *reinterpret_cast<const uint32_t*>(&smem.sm_a[16u + g][k_sub + 8u + 2u * t]);
                    const uint32_t a3_1 = *reinterpret_cast<const uint32_t*>(&smem.sm_a[24u + g][k_sub + 8u + 2u * t]);
                    sm121::mma_m16n8k16_bf16(d0_1, d1_1, d2_1, d3_1, a0_1, a1_1, a2_1, a3_1, b0, b1);
                }
            }
        };

        const uint32_t sk_kbase = sk_id * 64u;
        if ((k0 + sk_kbase) < k_end)       run_2_k16(w_lo, sk_kbase);
        if ((k0 + sk_kbase + 32u) < k_end) run_2_k16(w_hi, sk_kbase + 32u);
        __syncthreads();
    }

    const uint32_t c0_loc = n_warp * 8u + 2u * t;
    const uint32_t c1_loc = c0_loc + 1u;
    if constexpr (SK_WARPS == 1u) {
        const uint32_t c0 = n_base + c0_loc, c1 = n_base + c1_loc;
        const uint32_t r0_0 = m_base + g, r1_0 = r0_0 + 8u;
        const uint32_t r0_1 = m_base + 16u + g, r1_1 = r0_1 + 8u;
        if constexpr (USE_GRID_SPLITK) {
            if (r0_0 < M) {
                if (c0 < N) dev_atomic_add_gemm_out(out_ptr, static_cast<size_t>(r0_0) * N + c0, d0_0);
                if (c1 < N) dev_atomic_add_gemm_out(out_ptr, static_cast<size_t>(r0_0) * N + c1, d1_0);
            }
            if (r1_0 < M) {
                if (c0 < N) dev_atomic_add_gemm_out(out_ptr, static_cast<size_t>(r1_0) * N + c0, d2_0);
                if (c1 < N) dev_atomic_add_gemm_out(out_ptr, static_cast<size_t>(r1_0) * N + c1, d3_0);
            }
            if (m_valid > 16u) {
                if (r0_1 < M) {
                    if (c0 < N) dev_atomic_add_gemm_out(out_ptr, static_cast<size_t>(r0_1) * N + c0, d0_1);
                    if (c1 < N) dev_atomic_add_gemm_out(out_ptr, static_cast<size_t>(r0_1) * N + c1, d1_1);
                }
                if (r1_1 < M) {
                    if (c0 < N) dev_atomic_add_gemm_out(out_ptr, static_cast<size_t>(r1_1) * N + c0, d2_1);
                    if (c1 < N) dev_atomic_add_gemm_out(out_ptr, static_cast<size_t>(r1_1) * N + c1, d3_1);
                }
            }
        } else {
            if (r0_0 < M) {
                if (c0 < N) dev_write_gemm_out(out_ptr, static_cast<size_t>(r0_0) * N + c0, d0_0);
                if (c1 < N) dev_write_gemm_out(out_ptr, static_cast<size_t>(r0_0) * N + c1, d1_0);
            }
            if (r1_0 < M) {
                if (c0 < N) dev_write_gemm_out(out_ptr, static_cast<size_t>(r1_0) * N + c0, d2_0);
                if (c1 < N) dev_write_gemm_out(out_ptr, static_cast<size_t>(r1_0) * N + c1, d3_0);
            }
            if (m_valid > 16u) {
                if (r0_1 < M) {
                    if (c0 < N) dev_write_gemm_out(out_ptr, static_cast<size_t>(r0_1) * N + c0, d0_1);
                    if (c1 < N) dev_write_gemm_out(out_ptr, static_cast<size_t>(r0_1) * N + c1, d1_1);
                }
                if (r1_1 < M) {
                    if (c0 < N) dev_write_gemm_out(out_ptr, static_cast<size_t>(r1_1) * N + c0, d2_1);
                    if (c1 < N) dev_write_gemm_out(out_ptr, static_cast<size_t>(r1_1) * N + c1, d3_1);
                }
            }
        }
    } else {
        smem.sm_red[sk_id][g][c0_loc]       = d0_0;
        smem.sm_red[sk_id][g][c1_loc]       = d1_0;
        smem.sm_red[sk_id][g + 8u][c0_loc]  = d2_0;
        smem.sm_red[sk_id][g + 8u][c1_loc]  = d3_0;
        smem.sm_red[sk_id][16u + g][c0_loc] = d0_1;
        smem.sm_red[sk_id][16u + g][c1_loc] = d1_1;
        smem.sm_red[sk_id][24u + g][c0_loc] = d2_1;
        smem.sm_red[sk_id][24u + g][c1_loc] = d3_1;
        __syncthreads();

        for (uint32_t idx = tid; idx < m_valid * kNTile; idx += kTotalWarps * 32u) {
            const uint32_t mr = idx / kNTile;
            const uint32_t nc = idx % kNTile;
            if ((n_base + nc) < N) {
                float sum = 0.0f;
                #pragma unroll
                for (uint32_t s = 0u; s < SK_WARPS; ++s) sum += smem.sm_red[s][mr][nc];
                if constexpr (USE_GRID_SPLITK) {
                    dev_atomic_add_gemm_out(out_ptr, static_cast<size_t>(m_base + mr) * N + n_base + nc, sum);
                } else {
                    dev_write_gemm_out(out_ptr, static_cast<size_t>(m_base + mr) * N + n_base + nc, sum);
                }
            }
        }
    }
}

/* 5C. Prefill / Large-(M,N) 64x64 Tile BF16 Tensor-Core GEMM with L2 Group-N=8 Swizzle */
template <typename OutT>
__global__ void s16_gemm_bf16_tc_64x64_swizzle_kernel(
    const bf16_t* __restrict__ a_bf16,
    const bf16_t* __restrict__ w_bf16,
    OutT* __restrict__ out_ptr,
    uint32_t M,
    uint32_t N,
    uint32_t K)
{
    __shared__ Bf16Tc64x64SwizzleSmem smem;
    static_assert(sizeof(Bf16Tc64x64SwizzleSmem) <= 101376, "GB10 sm_121a 99 KiB SMEM limit");

    const uint32_t n_tiles = gridDim.x;
    const uint32_t m_tiles = gridDim.y;
    uint32_t nt = blockIdx.x;
    uint32_t mt = blockIdx.y;
    if (m_tiles > 1u) {
        constexpr uint32_t kGroupN = 8u;
        const uint32_t linear = blockIdx.y * n_tiles + blockIdx.x;
        const uint32_t grp_sz = kGroupN * m_tiles;
        const uint32_t grp_id = linear / grp_sz;
        const uint32_t in_grp = linear % grp_sz;
        const uint32_t cur_gn = min(kGroupN, n_tiles - grp_id * kGroupN);
        nt = grp_id * kGroupN + (in_grp % cur_gn);
        mt = in_grp / cur_gn;
    }

    const uint32_t n_base = nt * 64u;
    const uint32_t m_base = mt * 64u;
    if (n_base >= N || m_base >= M) return;

    const uint32_t tid     = threadIdx.x; /* 256 threads = 8 warps */
    const uint32_t warp_id = tid >> 5u;
    const uint32_t lane    = tid & 31u;
    const uint32_t g       = lane >> 2u;
    const uint32_t t       = lane & 3u;

    const uint32_t warp_m = warp_id >> 2u;
    const uint32_t warp_n = warp_id & 3u;

    float d0_00 = 0.0f, d1_00 = 0.0f, d2_00 = 0.0f, d3_00 = 0.0f;
    float d0_01 = 0.0f, d1_01 = 0.0f, d2_01 = 0.0f, d3_01 = 0.0f;
    float d0_10 = 0.0f, d1_10 = 0.0f, d2_10 = 0.0f, d3_10 = 0.0f;
    float d0_11 = 0.0f, d1_11 = 0.0f, d2_11 = 0.0f, d3_11 = 0.0f;

    for (uint32_t k0 = 0u; k0 < K; k0 += 32u) {
        const uint32_t r  = tid >> 2u;
        const uint32_t c8 = tid & 3u;
        const uint32_t gk = k0 + c8 * 8u;
        uint4 av = make_uint4(0u, 0u, 0u, 0u);
        if ((m_base + r) < M && (gk + 8u) <= K) {
            av = __ldg(reinterpret_cast<const uint4*>(a_bf16 + static_cast<size_t>(m_base + r) * K + gk));
        }
        *reinterpret_cast<uint4*>(&smem.sm_a[r][c8 * 8u]) = av;

        uint4 bv = make_uint4(0u, 0u, 0u, 0u);
        if ((n_base + r) < N && (gk + 8u) <= K) {
            bv = __ldg(reinterpret_cast<const uint4*>(w_bf16 + static_cast<size_t>(n_base + r) * K + gk));
        }
        *reinterpret_cast<uint4*>(&smem.sm_b[r][c8 * 8u]) = bv;
        __syncthreads();

        #pragma unroll
        for (uint32_t ks = 0u; ks < 2u; ++ks) {
            const uint32_t k_sub = ks * 16u;
            const uint32_t rm0 = warp_m * 32u + g;
            const uint32_t rm1 = rm0 + 16u;
            const uint32_t a0_0 = *reinterpret_cast<const uint32_t*>(&smem.sm_a[rm0][k_sub + 2u * t]);
            const uint32_t a1_0 = *reinterpret_cast<const uint32_t*>(&smem.sm_a[rm0 + 8u][k_sub + 2u * t]);
            const uint32_t a2_0 = *reinterpret_cast<const uint32_t*>(&smem.sm_a[rm0][k_sub + 8u + 2u * t]);
            const uint32_t a3_0 = *reinterpret_cast<const uint32_t*>(&smem.sm_a[rm0 + 8u][k_sub + 8u + 2u * t]);

            const uint32_t a0_1 = *reinterpret_cast<const uint32_t*>(&smem.sm_a[rm1][k_sub + 2u * t]);
            const uint32_t a1_1 = *reinterpret_cast<const uint32_t*>(&smem.sm_a[rm1 + 8u][k_sub + 2u * t]);
            const uint32_t a2_1 = *reinterpret_cast<const uint32_t*>(&smem.sm_a[rm1][k_sub + 8u + 2u * t]);
            const uint32_t a3_1 = *reinterpret_cast<const uint32_t*>(&smem.sm_a[rm1 + 8u][k_sub + 8u + 2u * t]);

            const uint32_t rn0  = warp_n * 16u + g;
            const uint32_t rn1  = rn0 + 8u;
            const uint32_t b0_0 = *reinterpret_cast<const uint32_t*>(&smem.sm_b[rn0][k_sub + 2u * t]);
            const uint32_t b1_0 = *reinterpret_cast<const uint32_t*>(&smem.sm_b[rn0][k_sub + 8u + 2u * t]);
            const uint32_t b0_1 = *reinterpret_cast<const uint32_t*>(&smem.sm_b[rn1][k_sub + 2u * t]);
            const uint32_t b1_1 = *reinterpret_cast<const uint32_t*>(&smem.sm_b[rn1][k_sub + 8u + 2u * t]);

            sm121::mma_m16n8k16_bf16(d0_00, d1_00, d2_00, d3_00, a0_0, a1_0, a2_0, a3_0, b0_0, b1_0);
            sm121::mma_m16n8k16_bf16(d0_01, d1_01, d2_01, d3_01, a0_0, a1_0, a2_0, a3_0, b0_1, b1_1);
            sm121::mma_m16n8k16_bf16(d0_10, d1_10, d2_10, d3_10, a0_1, a1_1, a2_1, a3_1, b0_0, b1_0);
            sm121::mma_m16n8k16_bf16(d0_11, d1_11, d2_11, d3_11, a0_1, a1_1, a2_1, a3_1, b0_1, b1_1);
        }
        __syncthreads();
    }

    auto store_tile = [&](uint32_t ms, uint32_t ns, float v0, float v1, float v2, float v3) {
        const uint32_t r0 = m_base + warp_m * 32u + ms * 16u + g;
        const uint32_t r1 = r0 + 8u;
        const uint32_t c0 = n_base + warp_n * 16u + ns * 8u + 2u * t;
        const uint32_t c1 = c0 + 1u;
        if (r0 < M) {
            if (c0 < N) dev_write_gemm_out(out_ptr, static_cast<size_t>(r0) * N + c0, v0);
            if (c1 < N) dev_write_gemm_out(out_ptr, static_cast<size_t>(r0) * N + c1, v1);
        }
        if (r1 < M) {
            if (c0 < N) dev_write_gemm_out(out_ptr, static_cast<size_t>(r1) * N + c0, v2);
            if (c1 < N) dev_write_gemm_out(out_ptr, static_cast<size_t>(r1) * N + c1, v3);
        }
    };
    store_tile(0u, 0u, d0_00, d1_00, d2_00, d3_00);
    store_tile(0u, 1u, d0_01, d1_01, d2_01, d3_01);
    store_tile(1u, 0u, d0_10, d1_10, d2_10, d3_10);
    store_tile(1u, 1u, d0_11, d1_11, d2_11, d3_11);
}

/* 5D. Wave-Balanced MXFP8 x MXFP4 Fast Path (Quad-Vectorized uint4 BF16->MXFP8 + 128B Weight Cachelines) */
template <uint32_t MAX_M_ROWS, uint32_t N_WARPS, uint32_t SK_WARPS>
__global__ void s16_gemm_mxfp8_mxfp4_wavebal_f32_kernel(
    const bf16_t* __restrict__ act_bf16,
    const mxfp4_e2m1x2_t* __restrict__ wt_packed,
    const ue8m0_t* __restrict__ wt_sfatom,
    const uint8_t* __restrict__ wt_hybrid_blob,
    const uint32_t* __restrict__ wt_hybrid_offs,
    const InlineW2ScaleDesc* __restrict__ wt_inline_descs,
    float* __restrict__ out_f32,
    uint32_t M,
    uint32_t N,
    uint32_t K)
{
    static constexpr uint32_t kTotalWarps = N_WARPS * SK_WARPS;
    static constexpr uint32_t kNTile      = N_WARPS * 8u;
    static constexpr uint32_t kKbStep     = SK_WARPS * 8u;

    __shared__ Mxfp8Mxfp4WaveBalSmem<MAX_M_ROWS, N_WARPS, SK_WARPS> smem;
    static_assert(sizeof(Mxfp8Mxfp4WaveBalSmem<MAX_M_ROWS, N_WARPS, SK_WARPS>) <= 101376,
                  "GB10 sm_121a 99 KiB SMEM limit");

    const uint32_t n_tiles = gridDim.x;
    const uint32_t m_tiles = gridDim.y;
    uint32_t nt = blockIdx.x;
    uint32_t mt = blockIdx.y;
    if (m_tiles > 1u) {
        constexpr uint32_t kGroupN = 16u;
        const uint32_t linear = blockIdx.y * n_tiles + blockIdx.x;
        const uint32_t grp_sz = kGroupN * m_tiles;
        const uint32_t grp_id = linear / grp_sz;
        const uint32_t in_grp = linear % grp_sz;
        const uint32_t cur_gn = min(kGroupN, n_tiles - grp_id * kGroupN);
        nt = grp_id * kGroupN + (in_grp % cur_gn);
        mt = in_grp / cur_gn;
    }

    const uint32_t n_base = nt * kNTile;
    const uint32_t m_base = mt * MAX_M_ROWS;
    if (n_base >= N || m_base >= M) return;

    const uint32_t tid     = threadIdx.x;
    const uint32_t warp_id = tid >> 5u;
    const uint32_t lane    = tid & 31u;
    const uint32_t g       = lane >> 2u;
    const uint32_t t       = lane & 3u;

    const uint32_t n_warp  = warp_id / SK_WARPS;
    const uint32_t sk_id   = warp_id % SK_WARPS;
    const uint32_t m_valid = min(MAX_M_ROWS, M - m_base);

    const uint32_t k_blocks        = K >> 5u;
    const size_t   padded_k_blocks = sm121::dev_padded_k_blocks_4(k_blocks);
    const uint32_t g_n             = n_base + n_warp * 8u + g;
    const bool     n_valid         = (g_n < N);
    const uint4*   w_u4_ptr        = reinterpret_cast<const uint4*>(
        reinterpret_cast<const uint8_t*>(wt_packed) +
        static_cast<size_t>(n_valid ? g_n : 0u) * (K >> 1u));

    for (uint32_t idx = tid; idx < MAX_M_ROWS * (kKbStep * 32u); idx += kTotalWarps * 32u) {
        const uint32_t r = idx / (kKbStep * 32u);
        if (r >= m_valid) smem.sm_act_fp8[r][idx % (kKbStep * 32u)] = 0u;
    }
    for (uint32_t idx = tid; idx < MAX_M_ROWS * kKbStep; idx += kTotalWarps * 32u) {
        const uint32_t r = idx / kKbStep;
        if (r >= m_valid) smem.sm_act_sfa[r][idx % kKbStep] = 0x7Fu;
    }
    __syncthreads();

    float acc0_0 = 0.0f, acc1_0 = 0.0f, acc2_0 = 0.0f, acc3_0 = 0.0f;
    float acc0_1 = 0.0f, acc1_1 = 0.0f, acc2_1 = 0.0f, acc3_1 = 0.0f;

    for (uint32_t kb_cta = 0u; kb_cta < k_blocks; kb_cta += kKbStep) {
        const uint32_t kb_w = kb_cta + sk_id * 8u;
        uint4 w_lo = make_uint4(0u, 0u, 0u, 0u);
        uint4 w_hi = make_uint4(0u, 0u, 0u, 0u);
        uint32_t sfb_lo = 0x7F7F7F7Fu;
        uint32_t sfb_hi = 0x7F7F7F7Fu;
        if (n_valid && kb_w < k_blocks) {
            if ((kb_w + t) < k_blocks)      w_lo = __ldg(w_u4_ptr + kb_w + t);
            if ((kb_w + 4u + t) < k_blocks) w_hi = __ldg(w_u4_ptr + kb_w + 4u + t);
            sfb_lo = load_w2_4scales(
                wt_inline_descs, wt_sfatom, padded_k_blocks,
                wt_hybrid_blob, wt_hybrid_offs, g_n, g_n, kb_w);
            if ((kb_w + 4u) < k_blocks) {
                sfb_hi = load_w2_4scales(
                    wt_inline_descs, wt_sfatom, padded_k_blocks,
                    wt_hybrid_blob, wt_hybrid_offs, g_n, g_n, kb_w + 4u);
            }
        }

        const uint32_t total_row_chunks = m_valid * SK_WARPS;
        for (uint32_t rc = warp_id; rc < total_row_chunks; rc += kTotalWarps) {
            const uint32_t mr     = rc / SK_WARPS;
            const uint32_t chunk  = rc % SK_WARPS;
            const uint32_t kb_blk = kb_cta + chunk * 8u + g;
            const bool blk_valid  = (kb_blk < k_blocks);
            uint4 v8 = make_uint4(0u, 0u, 0u, 0u);
            if (blk_valid) {
                const uint4* row_u4 = reinterpret_cast<const uint4*>(
                    act_bf16 + static_cast<size_t>(m_base + mr) * K + kb_blk * 32u);
                v8 = __ldg(row_u4 + t);
            }
            /* Execute warp shuffle uniformly across all 32 lanes (never inside divergent if!) */
            uint2 q8 = make_uint2(0u, 0u);
            uint8_t sc = 0x7Fu;
            sm121::quad_quantize_8x_block32_bf16_to_mxfp8(v8, q8, sc);
            if (!blk_valid) {
                q8 = make_uint2(0u, 0u);
                sc = 0x7Fu;
            }
            *reinterpret_cast<uint2*>(&smem.sm_act_fp8[mr][(chunk * 8u + g) * 32u + t * 8u]) = q8;
            if (t == 0u) smem.sm_act_sfa[mr][chunk * 8u + g] = sc;
        }
        __syncthreads();

        const uint32_t rem_w = (kb_w < k_blocks) ? min(8u, k_blocks - kb_w) : 0u;
        const uint32_t sm_b_base = sk_id * 8u;

        auto mma_4blks = [&](const uint4& w_u4, uint32_t sfb_pk, uint32_t b_off) {
            #pragma unroll
            for (uint32_t ks = 0u; ks < 4u; ++ks) {
                if ((b_off + ks) < rem_w) {
                    const uint32_t p_nib = shuffle_extract_mxfp4_lane_blk(w_u4, g, t, ks);
                    uint32_t w_b0 = 0u, w_b1 = 0u;
                    sm121::expand_8fp4_to_mxf8f6f4_b(p_nib, w_b0, w_b1);

                    const uint32_t a_col = (sm_b_base + b_off + ks) * 32u;
                    const uint32_t a0_0 = *reinterpret_cast<const uint32_t*>(&smem.sm_act_fp8[g][a_col + t * 4u]);
                    const uint32_t a1_0 = *reinterpret_cast<const uint32_t*>(&smem.sm_act_fp8[g + 8u][a_col + t * 4u]);
                    const uint32_t a2_0 = *reinterpret_cast<const uint32_t*>(&smem.sm_act_fp8[g][a_col + 16u + t * 4u]);
                    const uint32_t a3_0 = *reinterpret_cast<const uint32_t*>(&smem.sm_act_fp8[g + 8u][a_col + 16u + t * 4u]);
                    const uint32_t sfa_0 = *reinterpret_cast<const uint32_t*>(&smem.sm_act_sfa[(t & 1u) ? (g + 8u) : g][sm_b_base + b_off]);

                    if (ks == 0u)      sm121::mma_m16n8k32_mxf8f4<0u, 0u>(acc0_0, acc1_0, acc2_0, acc3_0, a0_0, a1_0, a2_0, a3_0, w_b0, w_b1, sfa_0, sfb_pk);
                    else if (ks == 1u) sm121::mma_m16n8k32_mxf8f4<1u, 1u>(acc0_0, acc1_0, acc2_0, acc3_0, a0_0, a1_0, a2_0, a3_0, w_b0, w_b1, sfa_0, sfb_pk);
                    else if (ks == 2u) sm121::mma_m16n8k32_mxf8f4<2u, 2u>(acc0_0, acc1_0, acc2_0, acc3_0, a0_0, a1_0, a2_0, a3_0, w_b0, w_b1, sfa_0, sfb_pk);
                    else               sm121::mma_m16n8k32_mxf8f4<3u, 3u>(acc0_0, acc1_0, acc2_0, acc3_0, a0_0, a1_0, a2_0, a3_0, w_b0, w_b1, sfa_0, sfb_pk);

                    if constexpr (MAX_M_ROWS == 32u) {
                        if (m_valid > 16u) {
                            const uint32_t a0_1 = *reinterpret_cast<const uint32_t*>(&smem.sm_act_fp8[16u + g][a_col + t * 4u]);
                            const uint32_t a1_1 = *reinterpret_cast<const uint32_t*>(&smem.sm_act_fp8[24u + g][a_col + t * 4u]);
                            const uint32_t a2_1 = *reinterpret_cast<const uint32_t*>(&smem.sm_act_fp8[16u + g][a_col + 16u + t * 4u]);
                            const uint32_t a3_1 = *reinterpret_cast<const uint32_t*>(&smem.sm_act_fp8[24u + g][a_col + 16u + t * 4u]);
                            const uint32_t sfa_1 = *reinterpret_cast<const uint32_t*>(&smem.sm_act_sfa[(t & 1u) ? (24u + g) : (16u + g)][sm_b_base + b_off]);

                            if (ks == 0u)      sm121::mma_m16n8k32_mxf8f4<0u, 0u>(acc0_1, acc1_1, acc2_1, acc3_1, a0_1, a1_1, a2_1, a3_1, w_b0, w_b1, sfa_1, sfb_pk);
                            else if (ks == 1u) sm121::mma_m16n8k32_mxf8f4<1u, 1u>(acc0_1, acc1_1, acc2_1, acc3_1, a0_1, a1_1, a2_1, a3_1, w_b0, w_b1, sfa_1, sfb_pk);
                            else if (ks == 2u) sm121::mma_m16n8k32_mxf8f4<2u, 2u>(acc0_1, acc1_1, acc2_1, acc3_1, a0_1, a1_1, a2_1, a3_1, w_b0, w_b1, sfa_1, sfb_pk);
                            else               sm121::mma_m16n8k32_mxf8f4<3u, 3u>(acc0_1, acc1_1, acc2_1, acc3_1, a0_1, a1_1, a2_1, a3_1, w_b0, w_b1, sfa_1, sfb_pk);
                        }
                    }
                }
            }
        };

        if (rem_w > 0u) mma_4blks(w_lo, sfb_lo, 0u);
        if (rem_w > 4u) mma_4blks(w_hi, sfb_hi, 4u);
        __syncthreads();
    }

    const uint32_t c0_loc = n_warp * 8u + 2u * t;
    const uint32_t c1_loc = c0_loc + 1u;
    if constexpr (SK_WARPS == 1u) {
        const uint32_t c0 = n_base + c0_loc, c1 = n_base + c1_loc;
        const uint32_t r0_0 = m_base + g, r1_0 = r0_0 + 8u;
        if (r0_0 < M) {
            if (c0 < N) out_f32[static_cast<size_t>(r0_0) * N + c0] = acc0_0;
            if (c1 < N) out_f32[static_cast<size_t>(r0_0) * N + c1] = acc1_0;
        }
        if (r1_0 < M) {
            if (c0 < N) out_f32[static_cast<size_t>(r1_0) * N + c0] = acc2_0;
            if (c1 < N) out_f32[static_cast<size_t>(r1_0) * N + c1] = acc3_0;
        }
        if constexpr (MAX_M_ROWS == 32u) {
            if (m_valid > 16u) {
                const uint32_t r0_1 = m_base + 16u + g, r1_1 = r0_1 + 8u;
                if (r0_1 < M) {
                    if (c0 < N) out_f32[static_cast<size_t>(r0_1) * N + c0] = acc0_1;
                    if (c1 < N) out_f32[static_cast<size_t>(r0_1) * N + c1] = acc1_1;
                }
                if (r1_1 < M) {
                    if (c0 < N) out_f32[static_cast<size_t>(r1_1) * N + c0] = acc2_1;
                    if (c1 < N) out_f32[static_cast<size_t>(r1_1) * N + c1] = acc3_1;
                }
            }
        }
    } else {
        smem.sm_red[sk_id][g][c0_loc]      = acc0_0;
        smem.sm_red[sk_id][g][c1_loc]      = acc1_0;
        smem.sm_red[sk_id][g + 8u][c0_loc] = acc2_0;
        smem.sm_red[sk_id][g + 8u][c1_loc] = acc3_0;
        if constexpr (MAX_M_ROWS == 32u) {
            smem.sm_red[sk_id][16u + g][c0_loc] = acc0_1;
            smem.sm_red[sk_id][16u + g][c1_loc] = acc1_1;
            smem.sm_red[sk_id][24u + g][c0_loc] = acc2_1;
            smem.sm_red[sk_id][24u + g][c1_loc] = acc3_1;
        }
        __syncthreads();

        for (uint32_t idx = tid; idx < m_valid * kNTile; idx += kTotalWarps * 32u) {
            const uint32_t mr = idx / kNTile;
            const uint32_t nc = idx % kNTile;
            if ((n_base + nc) < N) {
                float sum = 0.0f;
                #pragma unroll
                for (uint32_t s = 0u; s < SK_WARPS; ++s) sum += smem.sm_red[s][mr][nc];
                out_f32[static_cast<size_t>(m_base + mr) * N + n_base + nc] = sum;
            }
        }
    }
}

/* 5E. 2-Wave Wormhole Epilogue Signaler & Unaligned-K / Doorbell Fallback Kernels */
__device__ __forceinline__ void wormhole_2wave_epilogue_signal(
    GpuDirectRingControl* ring_ctrl,
    uint32_t* wave_cta_counters,
    uint32_t cta_n_col,
    uint32_t N,
    uint32_t wave0_expected_ctas,
    uint32_t wave1_expected_ctas,
    uint64_t wormhole_seq)
{
    if (ring_ctrl == nullptr || wave_cta_counters == nullptr || wormhole_seq == 0ULL) return;
    __syncthreads();
    if (threadIdx.x == 0u) {
        const uint32_t half_n   = (N / 2u);
        const uint32_t wave_idx = (cta_n_col < half_n) ? 0u : 1u;
        const uint32_t expected = (wave_idx == 0u) ? wave0_expected_ctas : wave1_expected_ctas;
        if (expected > 0u && sm121::is_last_cta_arriving_gpu(&wave_cta_counters[wave_idx], expected)) {
            const uint32_t slot = sm121::dev_ring_slot_for_seq(wormhole_seq);
            sm121::sys_store_release_u64(
                &ring_ctrl->slots[slot].gpu_wave_ready_seq[wave_idx].seq,
                wormhole_seq);
            if (wave_idx == 1u) {
                sm121::sys_store_release_u64(
                    &ring_ctrl->slots[slot].gpu_ready_seq.seq,
                    wormhole_seq);
            }
        }
    }
}

__global__ void s16_gemm_bf16_tc_wormhole_kernel(
    const bf16_t* __restrict__ a_bf16,
    const bf16_t* __restrict__ w_bf16,
    bf16_t* __restrict__ out_bf16,
    uint32_t M,
    uint32_t N,
    uint32_t K,
    GpuDirectRingControl* __restrict__ ring_ctrl,
    uint32_t* __restrict__ wave_cta_counters,
    uint32_t wave0_expected_ctas,
    uint32_t wave1_expected_ctas,
    uint64_t wormhole_seq)
{
    __shared__ uint16_t sm_a[32][32];
    __shared__ uint16_t sm_b[32][32];

    const uint32_t n_base = blockIdx.x * 32u;
    const uint32_t m_base = blockIdx.y * 32u;
    if (n_base >= N || m_base >= M) return;

    const uint32_t tid     = threadIdx.x;
    const uint32_t warp_id = tid >> 5u;
    const uint32_t lane    = tid & 31u;
    const uint32_t g       = lane >> 2u;
    const uint32_t t       = lane & 3u;

    float d0[2] = {0.0f, 0.0f}, d1[2] = {0.0f, 0.0f};
    float d2[2] = {0.0f, 0.0f}, d3[2] = {0.0f, 0.0f};

    for (uint32_t k0 = 0u; k0 < K; k0 += 32u) {
        for (uint32_t el = tid; el < 32u * 32u; el += 128u) {
            const uint32_t r = el >> 5u;
            const uint32_t c = el & 31u;
            sm_a[r][c] = ((m_base + r) < M && (k0 + c) < K)
                             ? a_bf16[static_cast<size_t>(m_base + r) * K + k0 + c].bits
                             : 0u;
            sm_b[r][c] = ((n_base + r) < N && (k0 + c) < K)
                             ? w_bf16[static_cast<size_t>(n_base + r) * K + k0 + c].bits
                             : 0u;
        }
        __syncthreads();

        const uint32_t bn = warp_id * 8u + g;
        #pragma unroll
        for (uint32_t ks = 0u; ks < 2u; ++ks) {
            const uint32_t k_sub = ks * 16u;
            const uint32_t b0 = *reinterpret_cast<const uint32_t*>(&sm_b[bn][k_sub + 2u * t]);
            const uint32_t b1 = *reinterpret_cast<const uint32_t*>(&sm_b[bn][k_sub + 8u + 2u * t]);

            #pragma unroll
            for (uint32_t ms = 0u; ms < 2u; ++ms) {
                const uint32_t r0 = ms * 16u + g;
                const uint32_t r1 = r0 + 8u;
                const uint32_t a0 = *reinterpret_cast<const uint32_t*>(&sm_a[r0][k_sub + 2u * t]);
                const uint32_t a1 = *reinterpret_cast<const uint32_t*>(&sm_a[r1][k_sub + 2u * t]);
                const uint32_t a2 = *reinterpret_cast<const uint32_t*>(&sm_a[r0][k_sub + 8u + 2u * t]);
                const uint32_t a3 = *reinterpret_cast<const uint32_t*>(&sm_a[r1][k_sub + 8u + 2u * t]);

                sm121::mma_m16n8k16_bf16(
                    d0[ms], d1[ms], d2[ms], d3[ms],
                    a0, a1, a2, a3, b0, b1);
            }
        }
        __syncthreads();
    }

    const uint32_t c0 = n_base + warp_id * 8u + 2u * t;
    const uint32_t c1 = c0 + 1u;
    #pragma unroll
    for (uint32_t ms = 0u; ms < 2u; ++ms) {
        const uint32_t r0 = m_base + ms * 16u + g;
        const uint32_t r1 = r0 + 8u;
        if (r0 < M) {
            if (c0 < N) out_bf16[static_cast<size_t>(r0) * N + c0] = bf16_t::from_float(d0[ms]);
            if (c1 < N) out_bf16[static_cast<size_t>(r0) * N + c1] = bf16_t::from_float(d1[ms]);
        }
        if (r1 < M) {
            if (c0 < N) out_bf16[static_cast<size_t>(r1) * N + c0] = bf16_t::from_float(d2[ms]);
            if (c1 < N) out_bf16[static_cast<size_t>(r1) * N + c1] = bf16_t::from_float(d3[ms]);
        }
    }

    wormhole_2wave_epilogue_signal(
        ring_ctrl, wave_cta_counters, n_base, N,
        wave0_expected_ctas, wave1_expected_ctas, wormhole_seq);
}

/* Opt-in --dense-mxfp8 2D-TMA + m16n8k32.e4m3.e4m3 GEMM with 2-wave Wormhole epilogue */
__global__ void s16_gemm_mxfp8_tma_wormhole_kernel(
    const __grid_constant__ CUtensorMap tmap_a,
    const __grid_constant__ CUtensorMap tmap_w,
    const fp8_e4m3_t* __restrict__ a_fp8_fallback,
    const ue8m0_t* __restrict__ a_sfatom,
    const fp8_e4m3_t* __restrict__ w_fp8_fallback,
    const ue8m0_t* __restrict__ w_sfatom,
    bf16_t* __restrict__ out_bf16,
    uint32_t M,
    uint32_t N,
    uint32_t K,
    bool use_tma_maps,
    GpuDirectRingControl* __restrict__ ring_ctrl,
    uint32_t* __restrict__ wave_cta_counters,
    uint32_t wave0_expected_ctas,
    uint32_t wave1_expected_ctas,
    uint64_t wormhole_seq)
{
    __shared__ DenseGemmTma2StageSmem smem;
    static_assert(sizeof(DenseGemmTma2StageSmem) <= 101376, "GB10 sm_121a 99 KiB SMEM limit");

    const uint32_t n_base = blockIdx.x * 32u;
    const uint32_t m_base = blockIdx.y * 32u;
    if (n_base >= N || m_base >= M) return;

    const uint32_t tid     = threadIdx.x;
    const uint32_t warp_id = tid >> 5u;
    const uint32_t lane    = tid & 31u;
    const uint32_t g       = lane >> 2u;
    const uint32_t t       = lane & 3u;

    const uint32_t k_blocks      = K >> 5u;
    const size_t padded_k_blocks = sm121::dev_padded_k_blocks_4(k_blocks);
    const uint64_t pol_last      = sm121::l2_policy_evict_last();

    if (use_tma_maps && tid == 0u) {
        sm121::tma_mbar_init(&smem.mbar_full[0], 1u);
        sm121::tma_mbar_init(&smem.mbar_full[1], 1u);
        sm121::tma_fence_proxy_async_shared();
    }
    __syncthreads();

    float d0[2] = {0.0f, 0.0f}, d1[2] = {0.0f, 0.0f};
    float d2[2] = {0.0f, 0.0f}, d3[2] = {0.0f, 0.0f};
    uint32_t parity0 = 0u;
    uint32_t parity1 = 0u;

    for (uint32_t kb0 = 0u, stage_idx = 0u; kb0 < k_blocks; kb0 += 4u, ++stage_idx) {
        const uint32_t stg    = stage_idx & 1u;
        const uint32_t k_off  = kb0 * 32u;
        const uint32_t rem_kb = min(4u, k_blocks - kb0);

        if (use_tma_maps && (m_base + 32u <= M) && (n_base + 32u <= N) && (k_off + 128u <= K)) {
            if (tid == 0u) {
                constexpr uint32_t kTxBytes = 32u * 128u * 2u;
                sm121::tma_mbar_arrive_expect_tx(&smem.mbar_full[stg], kTxBytes);
                sm121::tma_cp_async_bulk_2d(
                    smem.stage_a[stg], &tmap_a,
                    static_cast<int32_t>(k_off), static_cast<int32_t>(m_base),
                    &smem.mbar_full[stg], pol_last);
                sm121::tma_cp_async_bulk_2d(
                    smem.stage_b[stg], &tmap_w,
                    static_cast<int32_t>(k_off), static_cast<int32_t>(n_base),
                    &smem.mbar_full[stg], pol_last);
            }
            const uint32_t cur_par = (stg == 0u) ? parity0 : parity1;
            sm121::tma_mbar_wait_parity(&smem.mbar_full[stg], cur_par);
            if (stg == 0u) {
                parity0 ^= 1u;
            } else {
                parity1 ^= 1u;
            }
        } else {
            for (uint32_t el = tid; el < 32u * 128u; el += 128u) {
                const uint32_t r = el >> 7u;
                const uint32_t c = el & 127u;
                smem.stage_a[stg][el] = ((m_base + r) < M && (k_off + c) < K)
                    ? a_fp8_fallback[static_cast<size_t>(m_base + r) * K + k_off + c].bits
                    : 0u;
                smem.stage_b[stg][el] = ((n_base + r) < N && (k_off + c) < K)
                    ? w_fp8_fallback[static_cast<size_t>(n_base + r) * K + k_off + c].bits
                    : 0u;
            }
        }

        if (tid < 32u) {
            smem.stage_sfa[stg][tid] = ((m_base + tid) < M)
                ? *reinterpret_cast<const uint32_t*>(
                      a_sfatom + SfAtom32x4::swizzled_offset(m_base + tid, kb0, padded_k_blocks))
                : 0x7F7F7F7Fu;
            smem.stage_sfb[stg][tid] = ((n_base + tid) < N)
                ? *reinterpret_cast<const uint32_t*>(
                      w_sfatom + SfAtom32x4::swizzled_offset(n_base + tid, kb0, padded_k_blocks))
                : 0x7F7F7F7Fu;
        }
        __syncthreads();

        const uint32_t bn     = warp_id * 8u + g;
        const uint32_t sfb_pk = smem.stage_sfb[stg][bn];
        for (uint32_t ks = 0u; ks < rem_kb; ++ks) {
            const uint32_t sub_k = ks * 32u;
            const uint32_t b0 = *reinterpret_cast<const uint32_t*>(&smem.stage_b[stg][bn * 128u + sub_k + 4u * t]);
            const uint32_t b1 = *reinterpret_cast<const uint32_t*>(&smem.stage_b[stg][bn * 128u + sub_k + 16u + 4u * t]);
            const uint32_t sfb = (sfb_pk >> (ks * 8u)) & 0xFFu;

            #pragma unroll
            for (uint32_t ms = 0u; ms < 2u; ++ms) {
                const uint32_t r0 = ms * 16u + g;
                const uint32_t r1 = r0 + 8u;
                const uint32_t a0 = *reinterpret_cast<const uint32_t*>(&smem.stage_a[stg][r0 * 128u + sub_k + 4u * t]);
                const uint32_t a1 = *reinterpret_cast<const uint32_t*>(&smem.stage_a[stg][r1 * 128u + sub_k + 4u * t]);
                const uint32_t a2 = *reinterpret_cast<const uint32_t*>(&smem.stage_a[stg][r0 * 128u + sub_k + 16u + 4u * t]);
                const uint32_t a3 = *reinterpret_cast<const uint32_t*>(&smem.stage_a[stg][r1 * 128u + sub_k + 16u + 4u * t]);
                const uint32_t sfa_pk = smem.stage_sfa[stg][(t & 1u) ? r1 : r0];
                const uint32_t sfa = (sfa_pk >> (ks * 8u)) & 0xFFu;

                sm121::mma_m16n8k32_mxf8f8<0u, 0u>(
                    d0[ms], d1[ms], d2[ms], d3[ms],
                    a0, a1, a2, a3, b0, b1, sfa, sfb);
            }
        }
        __syncthreads();
    }

    const uint32_t c0 = n_base + warp_id * 8u + 2u * t;
    const uint32_t c1 = c0 + 1u;
    #pragma unroll
    for (uint32_t ms = 0u; ms < 2u; ++ms) {
        const uint32_t r0 = m_base + ms * 16u + g;
        const uint32_t r1 = r0 + 8u;
        if (r0 < M) {
            if (c0 < N) out_bf16[static_cast<size_t>(r0) * N + c0] = bf16_t::from_float(d0[ms]);
            if (c1 < N) out_bf16[static_cast<size_t>(r0) * N + c1] = bf16_t::from_float(d1[ms]);
        }
        if (r1 < M) {
            if (c0 < N) out_bf16[static_cast<size_t>(r1) * N + c0] = bf16_t::from_float(d2[ms]);
            if (c1 < N) out_bf16[static_cast<size_t>(r1) * N + c1] = bf16_t::from_float(d3[ms]);
        }
    }

    wormhole_2wave_epilogue_signal(
        ring_ctrl, wave_cta_counters, n_base, N,
        wave0_expected_ctas, wave1_expected_ctas, wormhole_seq);
}

/* General unaligned-K fallback MXFP8 x MXFP4 -> FP32 GEMM */
__global__ void s16_gemm_mxfp8_mxfp4_f32_kernel(
    const bf16_t* __restrict__ act_bf16,
    const mxfp4_e2m1x2_t* __restrict__ wt_packed,
    const ue8m0_t* __restrict__ wt_sfatom,
    const uint8_t* __restrict__ wt_hybrid_blob,
    const uint32_t* __restrict__ wt_hybrid_offs,
    const InlineW2ScaleDesc* __restrict__ wt_inline_descs,
    float* __restrict__ out_f32,
    uint32_t M,
    uint32_t N,
    uint32_t K)
{
    __shared__ MoeLptMxfp4TileSmem smem;
    static_assert(sizeof(MoeLptMxfp4TileSmem) <= 101376, "GB10 sm_121a 99 KiB SMEM limit");

    const uint32_t n_base = blockIdx.x * 32u;
    const uint32_t m_base = blockIdx.y * 32u;
    if (n_base >= N || m_base >= M) return;

    const uint32_t tid     = threadIdx.x;
    const uint32_t warp_id = tid >> 5u;
    const uint32_t lane    = tid & 31u;
    const uint32_t g       = lane >> 2u;
    const uint32_t t       = lane & 3u;

    const uint32_t k_blocks      = (K + 31u) >> 5u;
    const uint32_t k_packed      = (K + 1u) >> 1u;
    const size_t padded_k_blocks = sm121::dev_padded_k_blocks_4(k_blocks);

    const uint32_t g_n   = n_base + warp_id * 8u + g;
    const bool n_valid   = (g_n < N);
    const uint8_t* w_row = reinterpret_cast<const uint8_t*>(wt_packed) +
                           static_cast<size_t>(n_valid ? g_n : 0u) * k_packed;

    float acc0_0 = 0.0f, acc1_0 = 0.0f, acc2_0 = 0.0f, acc3_0 = 0.0f;
    float acc0_1 = 0.0f, acc1_1 = 0.0f, acc2_1 = 0.0f, acc3_1 = 0.0f;

    for (uint32_t kb0 = 0u; kb0 < k_blocks; kb0 += 4u) {
        const uint32_t rem_kb = min(4u, k_blocks - kb0);

        for (uint32_t idx = warp_id; idx < 32u * 4u; idx += 4u) {
            const uint32_t mr = idx >> 2u;
            const uint32_t b  = idx & 3u;
            const uint32_t gr = m_base + mr;
            const uint32_t gk = (kb0 + b) * 32u + lane;
            if (b < rem_kb && gr < M) {
                const float xv = (gk < K) ? act_bf16[static_cast<size_t>(gr) * K + gk].to_float() : 0.0f;
                uint8_t q_e4   = 0u;
                uint8_t sc_u8  = 0x7Fu;
                sm121::warp_quantize_block32_mxfp8(xv, q_e4, sc_u8);
                smem.sm_act_fp8[mr][b * 32u + lane] = q_e4;
                if (lane == 0u) smem.sm_act_sfa[mr][b] = sc_u8;
            } else {
                smem.sm_act_fp8[mr][b * 32u + lane] = 0u;
                if (lane == 0u) smem.sm_act_sfa[mr][b] = 0x7Fu;
            }
        }
        __syncthreads();

        uint4 w_u4 = make_uint4(0u, 0u, 0u, 0u);
        if (n_valid && t < rem_kb) {
            const size_t byte_off = static_cast<size_t>(kb0 + t) * 16u;
            if ((k_packed & 15u) == 0u && byte_off + 16u <= k_packed) {
                w_u4 = *reinterpret_cast<const uint4*>(w_row + byte_off);
            } else {
                auto rd_b = [&](uint32_t j) -> uint32_t {
                    return (byte_off + j < k_packed) ? static_cast<uint32_t>(w_row[byte_off + j]) : 0u;
                };
                w_u4.x = rd_b(0u)  | (rd_b(1u) << 8u)  | (rd_b(2u) << 16u)  | (rd_b(3u) << 24u);
                w_u4.y = rd_b(4u)  | (rd_b(5u) << 8u)  | (rd_b(6u) << 16u)  | (rd_b(7u) << 24u);
                w_u4.z = rd_b(8u)  | (rd_b(9u) << 8u)  | (rd_b(10u) << 16u) | (rd_b(11u) << 24u);
                w_u4.w = rd_b(12u) | (rd_b(13u) << 8u) | (rd_b(14u) << 16u) | (rd_b(15u) << 24u);
            }
        }

        const uint32_t sfb_pk = n_valid
            ? load_w2_4scales(wt_inline_descs, wt_sfatom, padded_k_blocks,
                              wt_hybrid_blob, wt_hybrid_offs, g_n, g_n, kb0)
            : 0x7F7F7F7Fu;

        #pragma unroll
        for (uint32_t ks = 0u; ks < 4u; ++ks) {
            if (ks < rem_kb) {
                const uint32_t p_nib = shuffle_extract_mxfp4_lane_blk(w_u4, g, t, ks);
                uint32_t w_b0 = 0u, w_b1 = 0u;
                sm121::expand_8fp4_to_mxf8f6f4_b(p_nib, w_b0, w_b1);
                const uint32_t a_col = ks * 32u;

                const uint32_t a0_0 = *reinterpret_cast<const uint32_t*>(&smem.sm_act_fp8[g][a_col + t * 4u]);
                const uint32_t a1_0 = *reinterpret_cast<const uint32_t*>(&smem.sm_act_fp8[g + 8u][a_col + t * 4u]);
                const uint32_t a2_0 = *reinterpret_cast<const uint32_t*>(&smem.sm_act_fp8[g][a_col + 16u + t * 4u]);
                const uint32_t a3_0 = *reinterpret_cast<const uint32_t*>(&smem.sm_act_fp8[g + 8u][a_col + 16u + t * 4u]);
                const uint32_t sfa_0 = *reinterpret_cast<const uint32_t*>(&smem.sm_act_sfa[(t & 1u) ? (g + 8u) : g][0]);

                if (ks == 0u)      sm121::mma_m16n8k32_mxf8f4<0u, 0u>(acc0_0, acc1_0, acc2_0, acc3_0, a0_0, a1_0, a2_0, a3_0, w_b0, w_b1, sfa_0, sfb_pk);
                else if (ks == 1u) sm121::mma_m16n8k32_mxf8f4<1u, 1u>(acc0_0, acc1_0, acc2_0, acc3_0, a0_0, a1_0, a2_0, a3_0, w_b0, w_b1, sfa_0, sfb_pk);
                else if (ks == 2u) sm121::mma_m16n8k32_mxf8f4<2u, 2u>(acc0_0, acc1_0, acc2_0, acc3_0, a0_0, a1_0, a2_0, a3_0, w_b0, w_b1, sfa_0, sfb_pk);
                else               sm121::mma_m16n8k32_mxf8f4<3u, 3u>(acc0_0, acc1_0, acc2_0, acc3_0, a0_0, a1_0, a2_0, a3_0, w_b0, w_b1, sfa_0, sfb_pk);

                const uint32_t a0_1 = *reinterpret_cast<const uint32_t*>(&smem.sm_act_fp8[16u + g][a_col + t * 4u]);
                const uint32_t a1_1 = *reinterpret_cast<const uint32_t*>(&smem.sm_act_fp8[24u + g][a_col + t * 4u]);
                const uint32_t a2_1 = *reinterpret_cast<const uint32_t*>(&smem.sm_act_fp8[16u + g][a_col + 16u + t * 4u]);
                const uint32_t a3_1 = *reinterpret_cast<const uint32_t*>(&smem.sm_act_fp8[24u + g][a_col + 16u + t * 4u]);
                const uint32_t sfa_1 = *reinterpret_cast<const uint32_t*>(&smem.sm_act_sfa[(t & 1u) ? (24u + g) : (16u + g)][0]);

                if (ks == 0u)      sm121::mma_m16n8k32_mxf8f4<0u, 0u>(acc0_1, acc1_1, acc2_1, acc3_1, a0_1, a1_1, a2_1, a3_1, w_b0, w_b1, sfa_1, sfb_pk);
                else if (ks == 1u) sm121::mma_m16n8k32_mxf8f4<1u, 1u>(acc0_1, acc1_1, acc2_1, acc3_1, a0_1, a1_1, a2_1, a3_1, w_b0, w_b1, sfa_1, sfb_pk);
                else if (ks == 2u) sm121::mma_m16n8k32_mxf8f4<2u, 2u>(acc0_1, acc1_1, acc2_1, acc3_1, a0_1, a1_1, a2_1, a3_1, w_b0, w_b1, sfa_1, sfb_pk);
                else               sm121::mma_m16n8k32_mxf8f4<3u, 3u>(acc0_1, acc1_1, acc2_1, acc3_1, a0_1, a1_1, a2_1, a3_1, w_b0, w_b1, sfa_1, sfb_pk);
            }
        }
        __syncthreads();
    }

    const uint32_t c0 = n_base + warp_id * 8u + 2u * t;
    const uint32_t c1 = c0 + 1u;
    const uint32_t r0_0 = m_base + g, r1_0 = r0_0 + 8u;
    if (r0_0 < M) {
        if (c0 < N) out_f32[static_cast<size_t>(r0_0) * N + c0] = acc0_0;
        if (c1 < N) out_f32[static_cast<size_t>(r0_0) * N + c1] = acc1_0;
    }
    if (r1_0 < M) {
        if (c0 < N) out_f32[static_cast<size_t>(r1_0) * N + c0] = acc2_0;
        if (c1 < N) out_f32[static_cast<size_t>(r1_0) * N + c1] = acc3_0;
    }
    const uint32_t r0_1 = m_base + 16u + g, r1_1 = r0_1 + 8u;
    if (r0_1 < M) {
        if (c0 < N) out_f32[static_cast<size_t>(r0_1) * N + c0] = acc0_1;
        if (c1 < N) out_f32[static_cast<size_t>(r0_1) * N + c1] = acc1_1;
    }
    if (r1_1 < M) {
        if (c0 < N) out_f32[static_cast<size_t>(r1_1) * N + c0] = acc2_1;
        if (c1 < N) out_f32[static_cast<size_t>(r1_1) * N + c1] = acc3_1;
    }
}

/* General unaligned-K fallback BF16 -> FP32 Tensor-Core GEMM */
__global__ void s16_gemm_bf16_tc_f32_kernel(
    const bf16_t* __restrict__ a_bf16,
    const bf16_t* __restrict__ w_bf16,
    float* __restrict__ out_f32,
    uint32_t M,
    uint32_t N,
    uint32_t K)
{
    __shared__ uint16_t sm_a[32][32];
    __shared__ uint16_t sm_b[32][32];

    const uint32_t n_base = blockIdx.x * 32u;
    const uint32_t m_base = blockIdx.y * 32u;
    if (n_base >= N || m_base >= M) return;

    const uint32_t tid     = threadIdx.x;
    const uint32_t warp_id = tid >> 5u;
    const uint32_t lane    = tid & 31u;
    const uint32_t g       = lane >> 2u;
    const uint32_t t       = lane & 3u;

    float d0[2] = {0.0f, 0.0f}, d1[2] = {0.0f, 0.0f};
    float d2[2] = {0.0f, 0.0f}, d3[2] = {0.0f, 0.0f};

    for (uint32_t k0 = 0u; k0 < K; k0 += 32u) {
        for (uint32_t el = tid; el < 32u * 32u; el += 128u) {
            const uint32_t r = el >> 5u;
            const uint32_t c = el & 31u;
            sm_a[r][c] = ((m_base + r) < M && (k0 + c) < K)
                             ? a_bf16[static_cast<size_t>(m_base + r) * K + k0 + c].bits
                             : 0u;
            sm_b[r][c] = ((n_base + r) < N && (k0 + c) < K)
                             ? w_bf16[static_cast<size_t>(n_base + r) * K + k0 + c].bits
                             : 0u;
        }
        __syncthreads();

        const uint32_t bn = warp_id * 8u + g;
        #pragma unroll
        for (uint32_t ks = 0u; ks < 2u; ++ks) {
            const uint32_t k_sub = ks * 16u;
            const uint32_t b0 = *reinterpret_cast<const uint32_t*>(&sm_b[bn][k_sub + 2u * t]);
            const uint32_t b1 = *reinterpret_cast<const uint32_t*>(&sm_b[bn][k_sub + 8u + 2u * t]);

            #pragma unroll
            for (uint32_t ms = 0u; ms < 2u; ++ms) {
                const uint32_t r0 = ms * 16u + g;
                const uint32_t r1 = r0 + 8u;
                const uint32_t a0 = *reinterpret_cast<const uint32_t*>(&sm_a[r0][k_sub + 2u * t]);
                const uint32_t a1 = *reinterpret_cast<const uint32_t*>(&sm_a[r1][k_sub + 2u * t]);
                const uint32_t a2 = *reinterpret_cast<const uint32_t*>(&sm_a[r0][k_sub + 8u + 2u * t]);
                const uint32_t a3 = *reinterpret_cast<const uint32_t*>(&sm_a[r1][k_sub + 8u + 2u * t]);

                sm121::mma_m16n8k16_bf16(
                    d0[ms], d1[ms], d2[ms], d3[ms],
                    a0, a1, a2, a3, b0, b1);
            }
        }
        __syncthreads();
    }

    const uint32_t c0 = n_base + warp_id * 8u + 2u * t;
    const uint32_t c1 = c0 + 1u;
    #pragma unroll
    for (uint32_t ms = 0u; ms < 2u; ++ms) {
        const uint32_t r0 = m_base + ms * 16u + g;
        const uint32_t r1 = r0 + 8u;
        if (r0 < M) {
            if (c0 < N) out_f32[static_cast<size_t>(r0) * N + c0] = d0[ms];
            if (c1 < N) out_f32[static_cast<size_t>(r0) * N + c1] = d1[ms];
        }
        if (r1 < M) {
            if (c0 < N) out_f32[static_cast<size_t>(r1) * N + c0] = d2[ms];
            if (c1 < N) out_f32[static_cast<size_t>(r1) * N + c1] = d3[ms];
        }
    }
}

/* ============================================================================
 * 6. Host-Callable CUDA Launch Wrappers (100% Backward-Compatible Signatures!)
 * ============================================================================ */

static cudaError_t launch_parallel_router(
    const float* d_router_logits,
    const bf16_t* d_h_in,
    const bf16_t* d_gate_weight,
    const float* d_e_score_corr_bias,
    uint16_t* d_out_topk_ids,
    float* d_out_topk_weights,
    int32_t* d_out_expert_offsets,
    int32_t* d_out_expert_rows,
    int32_t* d_out_expert_kslots,
    float* d_out_expert_rweights,
    uint16_t* d_out_lpt_active_exps,
    uint32_t* d_out_num_active_exps,
    uint32_t num_tokens,
    uint32_t hidden_size,
    uint32_t num_experts,
    uint32_t top_k,
    uint32_t local_expert_begin,
    uint32_t num_local_experts,
    float routed_scaling_factor,
    cudaStream_t stream)
{
    if (num_experts > S16_K31_NUM_EXPERTS || top_k == 0u ||
        top_k > num_experts || top_k > S16_K31_NUM_EXPERTS_PER_TOKEN ||
        local_expert_begin > num_experts || num_local_experts > num_experts - local_expert_begin ||
        (!d_router_logits && (!d_h_in || !d_gate_weight))) {
        return cudaErrorInvalidValue;
    }
    S16_LAUNCH_KERNEL(
        s16_moe_router_topk16_score_multi_cta_kernel, num_tokens, 256u, 0u, stream,
        d_router_logits, d_h_in, d_gate_weight, d_e_score_corr_bias,
        d_out_topk_ids, d_out_topk_weights,
        num_tokens, hidden_size, num_experts, top_k, routed_scaling_factor);
    cudaError_t err = cudaGetLastError();
    if (err != cudaSuccess) return err;

    S16_LAUNCH_KERNEL(
        s16_moe_router_build_csr_lpt_1cta_kernel, 1u, 256u, 0u, stream,
        d_out_topk_ids, d_out_topk_weights,
        d_out_expert_offsets, d_out_expert_rows, d_out_expert_kslots, d_out_expert_rweights,
        d_out_lpt_active_exps, d_out_num_active_exps,
        num_tokens, top_k, local_expert_begin, num_local_experts);
    return cudaGetLastError();
}

cudaError_t launch_moe_router_topk16_lpt_csr(
    const bf16_t* d_h_in,
    const bf16_t* d_gate_weight,
    const float* d_e_score_corr_bias,
    uint16_t* d_out_topk_ids,
    float* d_out_topk_weights,
    int32_t* d_out_expert_offsets,
    int32_t* d_out_expert_rows,
    int32_t* d_out_expert_kslots,
    float* d_out_expert_rweights,
    uint16_t* d_out_lpt_active_exps,
    uint32_t* d_out_num_active_exps,
    uint32_t num_tokens,
    uint32_t hidden_size,
    uint32_t num_experts,
    uint32_t top_k,
    uint32_t local_expert_begin,
    uint32_t num_local_experts,
    float routed_scaling_factor,
    cudaStream_t stream)
{
    if (num_tokens == 0u || num_experts == 0u) return cudaSuccess;
    if (num_tokens <= 8u) {
        S16_LAUNCH_KERNEL(
            s16_moe_router_topk16_csr_1cta_kernel, 1u, 256u, 0u, stream,
            d_h_in, d_gate_weight, d_e_score_corr_bias,
            d_out_topk_ids, d_out_topk_weights,
            d_out_expert_offsets, d_out_expert_rows, d_out_expert_kslots, d_out_expert_rweights,
            d_out_lpt_active_exps, d_out_num_active_exps,
            num_tokens, hidden_size, num_experts, top_k,
            local_expert_begin, num_local_experts, routed_scaling_factor);
        return cudaGetLastError();
    }

    return launch_parallel_router(
        nullptr, d_h_in, d_gate_weight, d_e_score_corr_bias,
        d_out_topk_ids, d_out_topk_weights,
        d_out_expert_offsets, d_out_expert_rows, d_out_expert_kslots, d_out_expert_rweights,
        d_out_lpt_active_exps, d_out_num_active_exps,
        num_tokens, hidden_size, num_experts, top_k,
        local_expert_begin, num_local_experts, routed_scaling_factor, stream);
}

cudaError_t launch_moe_router_topk16_from_logits_lpt_csr(
    const float* d_router_logits,
    const float* d_e_score_corr_bias,
    uint16_t* d_out_topk_ids,
    float* d_out_topk_weights,
    int32_t* d_out_expert_offsets,
    int32_t* d_out_expert_rows,
    int32_t* d_out_expert_kslots,
    float* d_out_expert_rweights,
    uint16_t* d_out_lpt_active_exps,
    uint32_t* d_out_num_active_exps,
    uint32_t num_tokens,
    uint32_t num_experts,
    uint32_t top_k,
    uint32_t local_expert_begin,
    uint32_t num_local_experts,
    float routed_scaling_factor,
    cudaStream_t stream)
{
    if (num_tokens == 0u || num_experts == 0u) return cudaSuccess;
    return launch_parallel_router(
        d_router_logits, nullptr, nullptr, d_e_score_corr_bias,
        d_out_topk_ids, d_out_topk_weights,
        d_out_expert_offsets, d_out_expert_rows, d_out_expert_kslots, d_out_expert_rweights,
        d_out_lpt_active_exps, d_out_num_active_exps,
        num_tokens, 0u, num_experts, top_k,
        local_expert_begin, num_local_experts, routed_scaling_factor, stream);
}

cudaError_t launch_moe_lpt144_mxfp8_mxfp4_grouped(
    const fp8_e4m3_t* d_z_in_fp8,
    const ue8m0_t* d_z_in_scales_rm,
    const int32_t* d_expert_offsets,
    const int32_t* d_expert_rows,
    const int32_t* d_expert_kslots,
    const float* d_expert_rweights,
    const uint16_t* d_lpt_active_exps,
    const uint32_t* d_num_active_exps,
    const mxfp4_e2m1x2_t* d_w13_packed,
    const ue8m0_t* d_w13_sfatom,
    const uint8_t* d_w13_hybrid_blob,
    const uint32_t* d_w13_hybrid_offs,
    const mxfp4_e2m1x2_t* d_w2_packed,
    const ue8m0_t* d_w2_sfatom,
    const uint8_t* d_w2_hybrid_blob,
    const uint32_t* d_w2_hybrid_offs,
    const InlineW2ScaleDesc* d_w2_inline_descs,
    fp8_e4m3_t* d_inter_fp8_scratch,
    ue8m0_t* d_inter_scales_scratch,
    bf16_t* d_pair_out_scratch,
    uint32_t* d_work_counters,
    float* d_out_latent_partial_f32,
    uint32_t num_tokens,
    uint32_t top_k,
    uint32_t latent_dim,
    uint32_t moe_inter_local,
    cudaStream_t stream)
{
    if (num_tokens == 0u) return cudaSuccess;
    cudaError_t err = cudaMemsetAsync(d_work_counters, 0, 2u * sizeof(uint32_t), stream);
    if (err != cudaSuccess) return err;

    err = cudaMemsetAsync(
        d_pair_out_scratch, 0,
        static_cast<size_t>(num_tokens) * top_k * latent_dim * sizeof(bf16_t), stream);
    if (err != cudaSuccess) return err;

    /* Match exact hardware co-residency on 48 GB10 SMs (zero dead second-wave tail!):
     *   - W13 (256 threads = 8 warps/CTA, 96 regs -> 2 CTAs/SM): 96 CTAs = 768 co-resident warps!
     *   - W2  (128 threads = 4 warps/CTA, 72 regs -> 4+ CTAs/SM): 192 CTAs = 768 co-resident warps! */
    constexpr uint32_t kPersistentW13Ctas = 2u * sm121::kNumSms; /*  96 CTAs */
    constexpr uint32_t kPersistentW2Ctas  = 4u * sm121::kNumSms; /* 192 CTAs */
    S16_LAUNCH_KERNEL(
        s16_moe_lpt144_w13_situ_quant_kernel, kPersistentW13Ctas, 256u, 0u, stream,
        d_z_in_fp8, d_z_in_scales_rm,
        d_expert_offsets, d_expert_rows, d_lpt_active_exps, d_num_active_exps,
        d_w13_packed, d_w13_sfatom, d_w13_hybrid_blob, d_w13_hybrid_offs,
        d_inter_fp8_scratch, d_inter_scales_scratch,
        &d_work_counters[0], latent_dim, moe_inter_local);
    err = cudaGetLastError();
    if (err != cudaSuccess) return err;

    S16_LAUNCH_KERNEL(
        s16_moe_lpt144_w2_mxfp4_kernel, kPersistentW2Ctas, 128u, 0u, stream,
        d_inter_fp8_scratch, d_inter_scales_scratch,
        d_expert_offsets, d_expert_rows, d_expert_kslots, d_expert_rweights,
        d_lpt_active_exps, d_num_active_exps,
        d_w2_packed, d_w2_sfatom, d_w2_hybrid_blob, d_w2_hybrid_offs, d_w2_inline_descs,
        d_pair_out_scratch, &d_work_counters[1],
        top_k, latent_dim, moe_inter_local);
    err = cudaGetLastError();
    if (err != cudaSuccess) return err;

    S16_LAUNCH_KERNEL(
        s16_moe_combine_ascending_discard_kernel, num_tokens, 256u, 0u, stream,
        d_pair_out_scratch, d_out_latent_partial_f32,
        num_tokens, top_k, latent_dim);
    return cudaGetLastError();
}

cudaError_t launch_moe_post_combine_rmsnorm3584(
    const float* d_reduced_latent_f32,
    const bf16_t* d_routed_norm_weight,
    bf16_t* d_out_normed_latent_bf16,
    uint32_t num_tokens,
    uint32_t latent_dim,
    float eps,
    cudaStream_t stream)
{
    if (num_tokens == 0u || latent_dim == 0u) return cudaSuccess;
    S16_LAUNCH_KERNEL(
        s16_moe_post_combine_rmsnorm3584_kernel, num_tokens, 256u, 0u, stream,
        d_reduced_latent_f32, d_routed_norm_weight, d_out_normed_latent_bf16,
        num_tokens, latent_dim, eps);
    return cudaGetLastError();
}

/* Keep the shared library loadable on runtime-only installations without
 * cuBLAS. Each non-default stream gets its own immutable handle, including
 * a separate handle for the shared experts. No rebinding or handle creation
 * happens in the forward pass. */
#if S16_HAS_CUBLAS_HEADERS
namespace {
struct BlasApi {
    using GemmEx = cublasStatus_t (*)(cublasHandle_t, cublasOperation_t, cublasOperation_t,
                                      int, int, int, const void*, const void*, cudaDataType_t, int,
                                      const void*, cudaDataType_t, int, const void*, void*,
                                      cudaDataType_t, int, cublasComputeType_t, cublasGemmAlgo_t);
    decltype(&cublasCreate_v2) create = nullptr;
    decltype(&cublasDestroy_v2) destroy = nullptr;
    decltype(&cublasSetStream_v2) set_stream = nullptr;
    GemmEx gemm = nullptr;

    BlasApi() {
        if (std::getenv("S16_DISABLE_CUBLAS")) return;
        void* lib = dlopen("libcublas.so.13", RTLD_NOW | RTLD_LOCAL);
        if (!lib) return;
        create = reinterpret_cast<decltype(create)>(dlsym(lib, "cublasCreate_v2"));
        destroy = reinterpret_cast<decltype(destroy)>(dlsym(lib, "cublasDestroy_v2"));
        set_stream = reinterpret_cast<decltype(set_stream)>(dlsym(lib, "cublasSetStream_v2"));
        gemm = reinterpret_cast<GemmEx>(dlsym(lib, "cublasGemmEx"));
    }
};

struct BlasHandle {
    int device;
    cublasHandle_t handle;
};
struct BlasStreams {
    BlasApi api;
    std::mutex mutex;
    std::unordered_map<cudaStream_t, BlasHandle> handles;
};
BlasStreams& blas_streams() {
    static BlasStreams state;
    return state;
}

template <typename OutT>
bool try_blas_gemm(const bf16_t* a, const bf16_t* w, OutT* out,
                   uint32_t M, uint32_t N, uint32_t K, cudaStream_t stream) {
    if (!stream) return false;
    auto& state = blas_streams();
    std::lock_guard<std::mutex> lock(state.mutex);
    const auto it = state.handles.find(stream);
    if (it == state.handles.end()) return false;
    int device = -1;
    if (cudaGetDevice(&device) != cudaSuccess || it->second.device != device) return false;
    constexpr auto out_type = sizeof(OutT) == sizeof(float) ? CUDA_R_32F : CUDA_R_16BF;
    constexpr float alpha = 1.0f, beta = 0.0f;
    // Row-major C[M,N] = A[M,K] W[N,K]^T, interpreted as column-major C^T.
    return state.api.gemm(it->second.handle, CUBLAS_OP_T, CUBLAS_OP_N, N, M, K,
                          &alpha, w, CUDA_R_16BF, K, a, CUDA_R_16BF, K,
                          &beta, out, out_type, N, CUBLAS_COMPUTE_32F, CUBLAS_GEMM_DEFAULT)
           == CUBLAS_STATUS_SUCCESS;
}
} // namespace
#endif

bool register_blas_stream(cudaStream_t stream) {
#if S16_HAS_CUBLAS_HEADERS
    auto& state = blas_streams();
    const auto& api = state.api;
    if (!stream || !api.create || !api.destroy || !api.set_stream || !api.gemm) return false;
    int device = -1;
    if (cudaGetDevice(&device) != cudaSuccess) return false;
    std::lock_guard<std::mutex> lock(state.mutex);
    const auto [it, fresh] = state.handles.try_emplace(stream, BlasHandle{device, nullptr});
    if (!fresh) return it->second.device == device;
    auto& h = it->second.handle;
    if (api.create(&h) == CUBLAS_STATUS_SUCCESS) {
        if (api.set_stream(h, stream) == CUBLAS_STATUS_SUCCESS) return true;
        (void)api.destroy(h);
    }
    state.handles.erase(it);
#else
    (void)stream;
#endif
    return false;
}

void unregister_blas_stream(cudaStream_t stream) noexcept {
#if S16_HAS_CUBLAS_HEADERS
    auto& state = blas_streams();
    std::lock_guard<std::mutex> lock(state.mutex);
    const auto it = state.handles.find(stream);
    if (it == state.handles.end()) return;
    int prior = -1;
    if (cudaGetDevice(&prior) == cudaSuccess) {
        if (prior != it->second.device) (void)cudaSetDevice(it->second.device);
        (void)state.api.destroy(it->second.handle);
        if (prior != it->second.device) (void)cudaSetDevice(prior);
    }
    state.handles.erase(it);
#else
    (void)stream;
#endif
}

/* Shared helper for dispatching aligned narrow-M / wave-balanced BF16 GEMM (bf16_t or float output) */
template <typename OutT>
static inline cudaError_t dispatch_bf16_aligned_fast(
    const bf16_t* d_a_bf16,
    const bf16_t* d_w_bf16,
    OutT* d_out,
    uint32_t M,
    uint32_t N,
    uint32_t K,
    cudaStream_t stream)
{
    // Non-Tensor-Core tails use the narrow vector kernel. For all production
    // K dimensions, use one fixed CTA reduction across M=1..32. Changing
    // the summation order at W=1 can change routed IDs and greedy samples.
    if ((K & 31u) && M <= 8u) {
        if (M == 1u) {
            if (N <= 256u) {
                S16_LAUNCH_KERNEL((s16_gemm_bf16_narrow_m_subtile_kernel<OutT, 1u, 8u, 8u>), N, 256u, 0u, stream, d_a_bf16, d_w_bf16, d_out, M, N, K);
            } else if (N <= 512u) {
                S16_LAUNCH_KERNEL((s16_gemm_bf16_narrow_m_subtile_kernel<OutT, 1u, 4u, 4u>), N, 128u, 0u, stream, d_a_bf16, d_w_bf16, d_out, M, N, K);
            } else if (N <= 1024u) {
                S16_LAUNCH_KERNEL((s16_gemm_bf16_narrow_m_subtile_kernel<OutT, 1u, 4u, 2u>), (N + 1u) / 2u, 128u, 0u, stream, d_a_bf16, d_w_bf16, d_out, M, N, K);
            } else {
                S16_LAUNCH_KERNEL((s16_gemm_bf16_narrow_m_subtile_kernel<OutT, 1u, 4u, 1u>), (N + 3u) / 4u, 128u, 0u, stream, d_a_bf16, d_w_bf16, d_out, M, N, K);
            }
            return cudaGetLastError();
        }
        /* M in 2..8: subtile MAX_M=4 when N <= 2048 (fits 100% in 24 MiB L2!), MAX_M=8 when N > 2048 (1x DRAM read!) */
        if (N <= 512u) {
            const dim3 grid((N + 1u) / 2u, (M + 3u) / 4u, 1u);
            S16_LAUNCH_KERNEL((s16_gemm_bf16_narrow_m_subtile_kernel<OutT, 4u, 4u, 2u>), grid, 128u, 0u, stream, d_a_bf16, d_w_bf16, d_out, M, N, K);
        } else if (N <= 2048u) {
            const dim3 grid((N + 3u) / 4u, (M + 3u) / 4u, 1u);
            S16_LAUNCH_KERNEL((s16_gemm_bf16_narrow_m_subtile_kernel<OutT, 4u, 4u, 1u>), grid, 128u, 0u, stream, d_a_bf16, d_w_bf16, d_out, M, N, K);
        } else {
            const dim3 grid((N + 3u) / 4u, 1u, 1u);
            S16_LAUNCH_KERNEL((s16_gemm_bf16_narrow_m_subtile_kernel<OutT, 8u, 4u, 1u>), grid, 128u, 0u, stream, d_a_bf16, d_w_bf16, d_out, M, N, K);
        }
        return cudaGetLastError();
    }

    if (M <= 32u) {
        if (N <= 1536u) {
            /* N=1536 -> 192 CTAs (1.00 exact wave of 48 SMs, ZERO cudaMemsetAsync, ZERO atomicAdd!) */
            const dim3 grid((N + 7u) / 8u, 1u, 1u);
            S16_LAUNCH_KERNEL((s16_gemm_bf16_tc_regb_m32_kernel<OutT, 1u, 4u, false>), grid, 128u, 0u, stream, d_a_bf16, d_w_bf16, d_out, M, N, K);
        } else if (N <= 2048u) {
            const dim3 grid((N + 15u) / 16u, 1u, 1u);
            S16_LAUNCH_KERNEL((s16_gemm_bf16_tc_regb_m32_kernel<OutT, 2u, 2u, false>), grid, 128u, 0u, stream, d_a_bf16, d_w_bf16, d_out, M, N, K);
        } else {
            const dim3 grid((N + 31u) / 32u, 1u, 1u);
            S16_LAUNCH_KERNEL((s16_gemm_bf16_tc_regb_m32_kernel<OutT, 4u, 1u, false>), grid, 128u, 0u, stream, d_a_bf16, d_w_bf16, d_out, M, N, K);
        }
        return cudaGetLastError();
    }

    /* Large M > 32 (e.g. M = 128, 2048 prefill) */
#if S16_HAS_CUBLAS_HEADERS
    if (try_blas_gemm(d_a_bf16, d_w_bf16, d_out, M, N, K, stream)) return cudaSuccess;
#endif
    if (N < 1024u) {
        const dim3 grid((N + 15u) / 16u, (M + 31u) / 32u, 1u);
        S16_LAUNCH_KERNEL((s16_gemm_bf16_tc_regb_m32_kernel<OutT, 2u, 2u, false>), grid, 128u, 0u, stream, d_a_bf16, d_w_bf16, d_out, M, N, K);
        return cudaGetLastError();
    }
    const dim3 grid((N + 63u) / 64u, (M + 63u) / 64u, 1u);
    S16_LAUNCH_KERNEL((s16_gemm_bf16_tc_64x64_swizzle_kernel<OutT>), grid, 256u, 0u, stream, d_a_bf16, d_w_bf16, d_out, M, N, K);
    return cudaGetLastError();
}

cudaError_t launch_dense_gemm_bf16_or_mxfp8_wormhole(
    const bf16_t* d_a_bf16,
    const fp8_e4m3_t* d_a_fp8,
    const ue8m0_t* d_a_sfatom,
    const bf16_t* d_w_bf16,
    const fp8_e4m3_t* d_w_fp8,
    const ue8m0_t* d_w_sfatom,
    bf16_t* d_out_bf16,
    uint32_t M,
    uint32_t N,
    uint32_t K,
    bool use_mxfp8,
    GpuDirectRingControl* d_ring_ctrl,
    uint32_t* d_wave_cta_counters,
    uint64_t wormhole_seq,
    cudaStream_t stream)
{
    if (M == 0u || N == 0u || K == 0u) return cudaSuccess;

    const bool wormhole_active =
        (d_ring_ctrl != nullptr && d_wave_cta_counters != nullptr && wormhole_seq != 0ULL);

    if (!use_mxfp8 && !wormhole_active && (K & 7u) == 0u &&
        ((reinterpret_cast<uintptr_t>(d_a_bf16) | reinterpret_cast<uintptr_t>(d_w_bf16)) & 15ULL) == 0ULL) {
        return dispatch_bf16_aligned_fast<bf16_t>(d_a_bf16, d_w_bf16, d_out_bf16, M, N, K, stream);
    }

    const uint32_t n_tiles = (N + 31u) / 32u;
    const uint32_t m_tiles = (M + 31u) / 32u;
    const dim3 grid(n_tiles, m_tiles, 1u);

    uint32_t w0_ctas = 0u;
    uint32_t w1_ctas = 0u;
    const uint32_t half_n = N / 2u;
    for (uint32_t nt = 0u; nt < n_tiles; ++nt) {
        if ((nt * 32u) < half_n) w0_ctas += m_tiles;
        else                     w1_ctas += m_tiles;
    }

    if (use_mxfp8 && d_a_fp8 != nullptr && d_w_fp8 != nullptr) {
        CUtensorMap tmap_a{};
        CUtensorMap tmap_w{};
        const bool ok_a = sm121::encode_tma_2d_u8_map(tmap_a, d_a_fp8, K, M, K, 128u, 32u, CU_TENSOR_MAP_SWIZZLE_NONE);
        const bool ok_w = sm121::encode_tma_2d_u8_map(tmap_w, d_w_fp8, K, N, K, 128u, 32u, CU_TENSOR_MAP_SWIZZLE_NONE);
        S16_LAUNCH_KERNEL(
            s16_gemm_mxfp8_tma_wormhole_kernel, grid, 128u, 0u, stream,
            tmap_a, tmap_w,
            d_a_fp8, d_a_sfatom, d_w_fp8, d_w_sfatom, d_out_bf16,
            M, N, K, (ok_a && ok_w),
            d_ring_ctrl, d_wave_cta_counters, w0_ctas, w1_ctas, wormhole_seq);
        return cudaGetLastError();
    }

    S16_LAUNCH_KERNEL(
        s16_gemm_bf16_tc_wormhole_kernel, grid, 128u, 0u, stream,
        d_a_bf16, d_w_bf16, d_out_bf16, M, N, K,
        d_ring_ctrl, d_wave_cta_counters, w0_ctas, w1_ctas, wormhole_seq);
    return cudaGetLastError();
}

cudaError_t launch_gemm_mxfp8_mxfp4_sm121_f32(
    const bf16_t* d_act_bf16,
    const mxfp4_e2m1x2_t* d_wt_packed,
    const ue8m0_t* d_wt_sfatom,
    const uint8_t* d_wt_hybrid_blob,
    const uint32_t* d_wt_hybrid_offs,
    const InlineW2ScaleDesc* d_wt_inline_descs,
    float* d_out_f32,
    uint32_t M,
    uint32_t N,
    uint32_t K,
    cudaStream_t stream)
{
    if (M == 0u || N == 0u || K == 0u) return cudaSuccess;

    if ((K & 31u) == 0u &&
        ((reinterpret_cast<uintptr_t>(d_act_bf16) | reinterpret_cast<uintptr_t>(d_wt_packed)) & 15ULL) == 0ULL) {
        const uint32_t k_blocks = K >> 5u;
        if (M <= 16u) {
            if (((N + 31u) / 32u) < 192u && k_blocks >= 16u) {
                const dim3 grid((N + 15u) / 16u, 1u, 1u);
                S16_LAUNCH_KERNEL(
                    (s16_gemm_mxfp8_mxfp4_wavebal_f32_kernel<16u, 2u, 2u>), grid, 128u, 0u, stream,
                    d_act_bf16, d_wt_packed, d_wt_sfatom, d_wt_hybrid_blob, d_wt_hybrid_offs, d_wt_inline_descs,
                    d_out_f32, M, N, K);
            } else {
                const dim3 grid((N + 31u) / 32u, 1u, 1u);
                S16_LAUNCH_KERNEL(
                    (s16_gemm_mxfp8_mxfp4_wavebal_f32_kernel<16u, 4u, 1u>), grid, 128u, 0u, stream,
                    d_act_bf16, d_wt_packed, d_wt_sfatom, d_wt_hybrid_blob, d_wt_hybrid_offs, d_wt_inline_descs,
                    d_out_f32, M, N, K);
            }
            return cudaGetLastError();
        }
        const uint32_t m_tiles32 = (M + 31u) / 32u;
        if (((N + 31u) / 32u) * m_tiles32 < 96u && k_blocks >= 16u) {
            const dim3 grid((N + 15u) / 16u, m_tiles32, 1u);
            S16_LAUNCH_KERNEL(
                (s16_gemm_mxfp8_mxfp4_wavebal_f32_kernel<32u, 2u, 2u>), grid, 128u, 0u, stream,
                d_act_bf16, d_wt_packed, d_wt_sfatom, d_wt_hybrid_blob, d_wt_hybrid_offs, d_wt_inline_descs,
                d_out_f32, M, N, K);
        } else {
            const dim3 grid((N + 31u) / 32u, m_tiles32, 1u);
            S16_LAUNCH_KERNEL(
                (s16_gemm_mxfp8_mxfp4_wavebal_f32_kernel<32u, 4u, 1u>), grid, 128u, 0u, stream,
                d_act_bf16, d_wt_packed, d_wt_sfatom, d_wt_hybrid_blob, d_wt_hybrid_offs, d_wt_inline_descs,
                d_out_f32, M, N, K);
        }
        return cudaGetLastError();
    }

    const dim3 grid((N + 31u) / 32u, (M + 31u) / 32u, 1u);
    S16_LAUNCH_KERNEL(
        s16_gemm_mxfp8_mxfp4_f32_kernel, grid, 128u, 0u, stream,
        d_act_bf16, d_wt_packed, d_wt_sfatom,
        d_wt_hybrid_blob, d_wt_hybrid_offs, d_wt_inline_descs,
        d_out_f32, M, N, K);
    return cudaGetLastError();
}

cudaError_t launch_gemm_bf16_sm121_f32(
    const bf16_t* d_a_bf16,
    const bf16_t* d_w_bf16,
    float* d_out_f32,
    uint32_t M,
    uint32_t N,
    uint32_t K,
    cudaStream_t stream)
{
    if (M == 0u || N == 0u || K == 0u) return cudaSuccess;

    if ((K & 7u) == 0u &&
        ((reinterpret_cast<uintptr_t>(d_a_bf16) | reinterpret_cast<uintptr_t>(d_w_bf16)) & 15ULL) == 0ULL) {
        return dispatch_bf16_aligned_fast<float>(d_a_bf16, d_w_bf16, d_out_f32, M, N, K, stream);
    }

    const dim3 grid((N + 31u) / 32u, (M + 31u) / 32u, 1u);
    S16_LAUNCH_KERNEL(
        s16_gemm_bf16_tc_f32_kernel, grid, 128u, 0u, stream,
        d_a_bf16, d_w_bf16, d_out_f32, M, N, K);
    return cudaGetLastError();
}

} // namespace s16::kernels

#endif /* S16_CUDA_DEVICE_COMPILATION */
