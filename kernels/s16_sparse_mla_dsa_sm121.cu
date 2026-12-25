#include "s16_kernels.cuh"

#if S16_CUDA_DEVICE_COMPILATION

namespace s16::kernels {

static_assert(sizeof(DsaMqaScorerSmem)    <= 101376, "GB10 sm_121a 99 KiB SMEM limit");
static_assert(sizeof(DsaRadixTopKSmem)    <= 101376, "GB10 sm_121a 99 KiB SMEM limit");
static_assert(sizeof(SparseMlaSplitKSmem) <= 101376, "GB10 sm_121a 99 KiB SMEM limit");
static_assert(S16_K31_MLA_USE_NOPE == 1u && S16_K31_DSA_INDEX_ROPE_DIM == 0u,
              "Kimi K3.1 Pro Sparse-MLA & DSA Indexer must enforce Strict NoPE!");

/* ============================================================================
 * 1. Strict-NoPE DSA Indexer: FP32 LayerNorm(128) + 132B FP8 index_k Write
 *    (Mean + Variance, gamma + beta, eps=1e-5; ZERO positional rotation!)
 * ============================================================================ */

__global__ void s16_dsa_k_layernorm_fp8_write_kernel(
    const bf16_t* __restrict__ k_raw_bf16,
    const float* __restrict__ k_norm_gamma,
    const float* __restrict__ k_norm_beta,
    DsaIndexKTokenEntry* __restrict__ index_k_pool,
    const int32_t* __restrict__ write_kv_slots,
    uint32_t num_queries,
    uint32_t index_head_dim,
    float eps)
{
    __shared__ float sm_sum[4];
    __shared__ float sm_sq[4];
    __shared__ float sm_mean;
    __shared__ float sm_inv_std;
    __shared__ float sm_amax[4];
    __shared__ float sm_scale;

    const uint32_t q = blockIdx.x;
    if (q >= num_queries) return;

    const int32_t dst_slot = (write_kv_slots != nullptr)
                                 ? write_kv_slots[q]
                                 : static_cast<int32_t>(q);
    if (dst_slot < 0) return;

    const uint32_t tid       = threadIdx.x; /* 128 threads = 4 warps */
    const uint32_t warp_id   = tid >> 5u;
    const uint32_t lane      = tid & 31u;
    const uint32_t num_warps = blockDim.x >> 5u;

    const float x = (tid < index_head_dim)
                        ? k_raw_bf16[static_cast<size_t>(q) * index_head_dim + tid].to_float()
                        : 0.0f;

    const float w_sum = sm121::warp_sum_f32(x);
    const float w_sq  = sm121::warp_sum_f32(x * x);
    if (lane == 0u) {
        sm_sum[warp_id] = w_sum;
        sm_sq[warp_id]  = w_sq;
    }
    __syncthreads();

    if (warp_id == 0u) {
        float tot_sum = (lane < num_warps) ? sm_sum[lane] : 0.0f;
        float tot_sq  = (lane < num_warps) ? sm_sq[lane]  : 0.0f;
        tot_sum = sm121::warp_sum_f32(tot_sum);
        tot_sq  = sm121::warp_sum_f32(tot_sq);
        if (lane == 0u) {
            const float inv_d = 1.0f / static_cast<float>(index_head_dim);
            const float mean  = tot_sum * inv_d;
            const float var   = fmaxf(0.0f, (tot_sq * inv_d) - (mean * mean));
            sm_mean    = mean;
            sm_inv_std = rsqrtf(var + eps);
        }
    }
    __syncthreads();

    float y = 0.0f;
    if (tid < index_head_dim) {
        y = ((x - sm_mean) * sm_inv_std) * k_norm_gamma[tid] + k_norm_beta[tid];
    }

    const float w_amax = sm121::warp_amax_f32(y);
    if (lane == 0u) {
        sm_amax[warp_id] = w_amax;
    }
    __syncthreads();

    if (warp_id == 0u) {
        float tot_amax = (lane < num_warps) ? sm_amax[lane] : 0.0f;
        tot_amax = sm121::warp_max_f32(tot_amax);
        if (lane == 0u) {
            sm_scale = (tot_amax > 0.0f) ? (tot_amax * (1.0f / fp8_e4m3_t::kMaxFinite)) : 1.0f;
        }
    }
    __syncthreads();

    DsaIndexKTokenEntry& entry = index_k_pool[dst_slot];
    if (tid < index_head_dim) {
        entry.k_idx[tid] = fp8_e4m3_t::from_float_sat(y / sm_scale);
    }
    for (uint32_t pad_d = index_head_dim + tid; pad_d < S16_K31_DSA_INDEX_HEAD_DIM; pad_d += blockDim.x) {
        entry.k_idx[pad_d] = sm121::dev_fp8_from_bits(0u);
    }
    if (tid == 0u) {
        entry.k_idx_scale = sm_scale;
    }
}

/* ============================================================================
 * 2. Fast L <= index_topk (L <= 2048) Indexer Bypass Kernel
 * ============================================================================ */

__global__ void s16_dsa_bypass_topk_kernel(
    const int32_t* __restrict__ query_abs_pos,
    int32_t* __restrict__ out_topk_indices,
    uint32_t num_queries,
    uint32_t total_kv_len,
    uint32_t index_topk)
{
    const uint32_t q = blockIdx.x;
    if (q >= num_queries) return;

    const int32_t max_pos = (query_abs_pos != nullptr)
                                ? query_abs_pos[q]
                                : static_cast<int32_t>(total_kv_len) - 1;
    const uint32_t valid_len =
        (max_pos >= 0)
            ? min(total_kv_len, static_cast<uint32_t>(max_pos + 1))
            : 0u;

    int32_t* dst = out_topk_indices + static_cast<size_t>(q) * index_topk;
    for (uint32_t k = threadIdx.x; k < index_topk; k += blockDim.x) {
        dst[k] = (k < valid_len) ? static_cast<int32_t>(k) : -1;
    }
}

/* ============================================================================
 * 3. Tiled sm_121a m16n8k32 FP8 MQA ReLU Scorer Kernel (L > 2048)
 *    Uses native mma.sync.aligned.kind::mxf8f6f4...m16n8k32.e4m3.e4m3.ue8m0
 *    across 32 indexer heads (2 x m16) x 64 KV keys per CTA tile (8 x n8), K=128!
 * ============================================================================ */

__global__ void s16_dsa_mqa_relu_scores_m16n8k32_kernel(
    const bf16_t* __restrict__ q_idx_bf16,
    const bf16_t* __restrict__ w_raw_bf16,
    const DsaIndexKTokenEntry* __restrict__ index_k_pool,
    const uint32_t* __restrict__ page_table,
    const int32_t* __restrict__ query_abs_pos,
    float* __restrict__ out_scores,
    uint32_t num_queries,
    uint32_t total_kv_len,
    uint32_t index_num_heads,
    uint32_t index_head_dim)
{
    __shared__ DsaMqaScorerSmem smem;
    static_assert(sizeof(DsaMqaScorerSmem) <= 101376, "GB10 sm_121a 99 KiB SMEM limit");

    const uint32_t kv_tile_base = blockIdx.x * 64u;
    const uint32_t q            = blockIdx.y;
    if (q >= num_queries || kv_tile_base >= total_kv_len) return;

    const uint32_t tid     = threadIdx.x; /* 256 threads = 8 warps */
    const uint32_t warp_id = tid >> 5u;   /* warp 0..7 owns n8 sub-tile warp_id * 8 */
    const uint32_t lane    = tid & 31u;
    const uint32_t g       = lane >> 2u;
    const uint32_t t       = lane & 3u;

    const float head_gate_scale = rsqrtf(static_cast<float>(index_head_dim));

    /* Quantize query [32, 128] to FP8 E4M3 + FP32 scale in SMEM */
    for (uint32_t h = warp_id; h < S16_K31_DSA_INDEX_NUM_HEADS; h += 8u) {
        if (h < index_num_heads) {
            float amax = 0.0f;
            for (uint32_t d = lane; d < index_head_dim; d += 32u) {
                const float qv =
                    q_idx_bf16[(static_cast<size_t>(q) * index_num_heads + h) * index_head_dim + d].to_float();
                amax = fmaxf(amax, fabsf(qv));
            }
            amax = sm121::warp_max_f32(amax);
            const float qs = (amax > 0.0f) ? (amax * (1.0f / fp8_e4m3_t::kMaxFinite)) : 1.0f;
            if (lane == 0u) {
                smem.q_scale[h] = qs;
                smem.w_head[h] =
                    w_raw_bf16[static_cast<size_t>(q) * index_num_heads + h].to_float() * head_gate_scale;
            }
            for (uint32_t d = lane; d < S16_K31_DSA_INDEX_HEAD_DIM; d += 32u) {
                if (d < index_head_dim) {
                    const float qv =
                        q_idx_bf16[(static_cast<size_t>(q) * index_num_heads + h) * index_head_dim + d].to_float();
                    smem.q_fp8[h][d] = fp8_e4m3_t::from_float_sat(qv / qs).bits;
                } else {
                    smem.q_fp8[h][d] = 0u;
                }
            }
        } else {
            if (lane == 0u) {
                smem.q_scale[h] = 1.0f;
                smem.w_head[h]  = 0.0f;
            }
            for (uint32_t d = lane; d < S16_K31_DSA_INDEX_HEAD_DIM; d += 32u) {
                smem.q_fp8[h][d] = 0u;
            }
        }
    }

    /* Load 64 DsaIndexKTokenEntry keys (132B each) into SMEM */
    const uint32_t kv_valid = min(64u, total_kv_len - kv_tile_base);
    for (uint32_t ks = warp_id; ks < 64u; ks += 8u) {
        if (ks < kv_valid) {
            const uint32_t logical_tok = kv_tile_base + ks;
            uint32_t phys_tok = logical_tok;
            if (page_table != nullptr) {
                const uint32_t pid = page_table[logical_tok / kKvPageTokens];
                phys_tok = pid * kKvPageTokens + (logical_tok % kKvPageTokens);
            }
            const DsaIndexKTokenEntry& ke = index_k_pool[phys_tok];
            if (lane == 0u) {
                smem.k_scale[ks] = ke.k_idx_scale;
            }
            for (uint32_t d = lane; d < S16_K31_DSA_INDEX_HEAD_DIM; d += 32u) {
                smem.k_fp8[ks][d] = (d < index_head_dim) ? ke.k_idx[d].bits : 0u;
            }
        } else {
            if (lane == 0u) smem.k_scale[ks] = 0.0f;
            for (uint32_t d = lane; d < S16_K31_DSA_INDEX_HEAD_DIM; d += 32u) {
                smem.k_fp8[ks][d] = 0u;
            }
        }
    }
    __syncthreads();

    /* Each of the 8 warps computes [32 heads (2 x m16)] x [8 keys (n8)] using unit UE8M0=0x7F
     * inside mma_m16n8k32_mxf8f8, then multiplies by exact FP32 q_scale[h] * k_scale[n]! */
    const uint32_t n_base = warp_id * 8u;
    const uint32_t unit_sf = 0x7F7F7F7Fu; /* UE8M0 = 127 -> exact 1.0f */

    #pragma unroll
    for (uint32_t m_sub = 0u; m_sub < 2u; ++m_sub) {
        const uint32_t h0 = m_sub * 16u + g;
        const uint32_t h1 = h0 + 8u;
        const uint32_t nk = n_base + g;

        float d0 = 0.0f, d1 = 0.0f, d2 = 0.0f, d3 = 0.0f;
        #pragma unroll
        for (uint32_t ks = 0u; ks < 4u; ++ks) {
            const uint32_t k_off = ks * 32u;
            const uint32_t a0 = *reinterpret_cast<const uint32_t*>(&smem.q_fp8[h0][k_off + t * 4u]);
            const uint32_t a1 = *reinterpret_cast<const uint32_t*>(&smem.q_fp8[h1][k_off + t * 4u]);
            const uint32_t a2 = *reinterpret_cast<const uint32_t*>(&smem.q_fp8[h0][k_off + 16u + t * 4u]);
            const uint32_t a3 = *reinterpret_cast<const uint32_t*>(&smem.q_fp8[h1][k_off + 16u + t * 4u]);

            const uint32_t b0 = *reinterpret_cast<const uint32_t*>(&smem.k_fp8[nk][k_off + t * 4u]);
            const uint32_t b1 = *reinterpret_cast<const uint32_t*>(&smem.k_fp8[nk][k_off + 16u + t * 4u]);

            sm121::mma_m16n8k32_mxf8f8<0u, 0u>(d0, d1, d2, d3, a0, a1, a2, a3, b0, b1, unit_sf, unit_sf);
        }

        const uint32_t c0 = n_base + 2u * t;
        const uint32_t c1 = c0 + 1u;
        smem.tile_scores[h0][c0] = smem.w_head[h0] * fmaxf(0.0f, d0 * smem.q_scale[h0] * smem.k_scale[c0]);
        smem.tile_scores[h0][c1] = smem.w_head[h0] * fmaxf(0.0f, d1 * smem.q_scale[h0] * smem.k_scale[c1]);
        smem.tile_scores[h1][c0] = smem.w_head[h1] * fmaxf(0.0f, d2 * smem.q_scale[h1] * smem.k_scale[c0]);
        smem.tile_scores[h1][c1] = smem.w_head[h1] * fmaxf(0.0f, d3 * smem.q_scale[h1] * smem.k_scale[c1]);
    }
    __syncthreads();

    /* Reduce across the 32 indexer heads for each of the 64 keys in this tile */
    const int32_t max_pos = (query_abs_pos != nullptr)
                                ? query_abs_pos[q]
                                : static_cast<int32_t>(total_kv_len) - 1;
    if (tid < kv_valid) {
        const uint32_t abs_s = kv_tile_base + tid;
        float score = -INFINITY;
        if (static_cast<int32_t>(abs_s) <= max_pos) {
            score = 0.0f;
            for (uint32_t h = 0u; h < index_num_heads; ++h) {
                score += smem.tile_scores[h][tid];
            }
        }
        out_scores[static_cast<size_t>(q) * total_kv_len + abs_s] = score;
    }
}

/* ============================================================================
 * 4. 2-Pass Warp-Radix Top-2048 Selector Kernel (L > 2048)
 * ============================================================================ */

__device__ __forceinline__ uint32_t float_to_sortable_u32(float f) {
    const uint32_t u = __float_as_uint(f);
    return (u & 0x80000000u) ? (~u) : (u | 0x80000000u);
}

__global__ void s16_dsa_topk2048_radix_select_kernel(
    const float* __restrict__ scores,
    const int32_t* __restrict__ query_abs_pos,
    int32_t* __restrict__ out_topk_indices,
    uint32_t num_queries,
    uint32_t total_kv_len,
    uint32_t index_topk)
{
    __shared__ DsaRadixTopKSmem smem;
    static_assert(sizeof(DsaRadixTopKSmem) <= 101376, "GB10 sm_121a 99 KiB SMEM limit");

    const uint32_t q = blockIdx.x;
    if (q >= num_queries) return;

    const uint32_t tid = threadIdx.x;
    const float* q_scores = scores + static_cast<size_t>(q) * total_kv_len;
    int32_t* dst = out_topk_indices + static_cast<size_t>(q) * index_topk;

    const int32_t max_pos = (query_abs_pos != nullptr)
                                ? query_abs_pos[q]
                                : static_cast<int32_t>(total_kv_len) - 1;
    const uint32_t causal_len =
        (max_pos >= 0) ? min(total_kv_len, static_cast<uint32_t>(max_pos + 1)) : 0u;

    if (causal_len <= index_topk) {
        for (uint32_t k = tid; k < index_topk; k += blockDim.x) {
            dst[k] = (k < causal_len) ? static_cast<int32_t>(k) : -1;
        }
        return;
    }

    for (uint32_t b = tid; b < DsaRadixTopKSmem::kRadixBins; b += blockDim.x) {
        smem.hist[b]     = 0u;
        smem.sub_hist[b] = 0u;
    }
    __syncthreads();

    /* Pass 1: Top 11 bits histogram [31:21] */
    for (uint32_t s = tid; s < causal_len; s += blockDim.x) {
        const uint32_t key = float_to_sortable_u32(q_scores[s]);
        atomicAdd(&smem.hist[key >> 21u], 1u);
    }
    __syncthreads();

    if (tid == 0u) {
        uint32_t acc = 0u;
        uint32_t pbin = 0u;
        for (int b = static_cast<int>(DsaRadixTopKSmem::kRadixBins) - 1; b >= 0; --b) {
            const uint32_t cnt = smem.hist[b];
            if (acc + cnt >= index_topk) {
                pbin = static_cast<uint32_t>(b);
                break;
            }
            acc += cnt;
        }
        smem.pivot_bin   = pbin;
        smem.count_above = acc;
    }
    __syncthreads();

    /* Pass 2: Next 11 bits [20:10] inside pivot_bin */
    const uint32_t pbin = smem.pivot_bin;
    for (uint32_t s = tid; s < causal_len; s += blockDim.x) {
        const uint32_t key = float_to_sortable_u32(q_scores[s]);
        if ((key >> 21u) == pbin) {
            atomicAdd(&smem.sub_hist[(key >> 10u) & 2047u], 1u);
        }
    }
    __syncthreads();

    if (tid == 0u) {
        uint32_t acc = smem.count_above;
        uint32_t sbin = 0u;
        for (int b = static_cast<int>(DsaRadixTopKSmem::kRadixBins) - 1; b >= 0; --b) {
            const uint32_t cnt = smem.sub_hist[b];
            if (acc + cnt >= index_topk) {
                sbin = static_cast<uint32_t>(b);
                break;
            }
            acc += cnt;
        }
        smem.pivot_key   = (pbin << 21u) | (sbin << 10u);
        smem.count_above = acc;
        smem.out_cursor  = 0u;
    }
    __syncthreads();

    /* Collect strictly greater keys (> pivot_key | 0x3FF), then fill remaining ties in ascending index order */
    const uint32_t strict_floor = smem.pivot_key | 0x3FFu;
    const uint32_t tie_prefix   = smem.pivot_key >> 10u;

    for (uint32_t s = tid; s < causal_len; s += blockDim.x) {
        const uint32_t key = float_to_sortable_u32(q_scores[s]);
        if (key > strict_floor) {
            const uint32_t pos = atomicAdd(&smem.out_cursor, 1u);
            if (pos < index_topk) {
                dst[pos] = static_cast<int32_t>(s);
            }
        }
    }
    __syncthreads();

    /* Deterministic ascending-index tie collection on thread 0 (typically <= a few dozen candidates) */
    if (tid == 0u && smem.out_cursor < index_topk) {
        for (uint32_t s = 0u; s < causal_len && smem.out_cursor < index_topk; ++s) {
            const uint32_t key = float_to_sortable_u32(q_scores[s]);
            if (key <= strict_floor && (key >> 10u) == tie_prefix) {
                dst[smem.out_cursor++] = static_cast<int32_t>(s);
            }
        }
        while (smem.out_cursor < index_topk) {
            dst[smem.out_cursor++] = -1;
        }
    }
}

/* ============================================================================
 * 5. Matrix-Absorbed Strict-NoPE Sparse-MLA Kernels (fp8_ds_mla 656B Cache)
 *    - 656B MlaFp8TokenEntry write (RMSNorm_512 -> 4x128 FP8 + 4xFP32 + 64 BF16 k_pe)
 *    - Matrix absorption q_abs = [q_nope * W_kc | q_pe] (576-D)
 *    - Split-K=8 shared-latent FlashDecoding (s_mla = 1/sqrt(192), ZERO RoPE/YaRN!)
 *    - LSE merge + W_vc up-projection + full-rank sigmoid(g_proj) output gate
 * ============================================================================ */

__global__ void s16_mla_kv_rmsnorm_pack_656b_kernel(
    const bf16_t* __restrict__ kv_a_raw_bf16,
    const bf16_t* __restrict__ kv_a_ln_weight,
    MlaFp8TokenEntry* __restrict__ mla_kv_pool,
    const int32_t* __restrict__ write_kv_slots,
    uint32_t num_queries,
    uint32_t kv_lora_rank,
    uint32_t qk_pe_dim,
    float eps)
{
    __shared__ float sm_warp_sq[8];
    __shared__ float sm_inv_rms;
    __shared__ float sm_blk_amax[4][4];
    __shared__ float sm_blk_scale[4];

    const uint32_t q = blockIdx.x;
    if (q >= num_queries) return;

    const int32_t dst_slot = (write_kv_slots != nullptr)
                                 ? write_kv_slots[q]
                                 : static_cast<int32_t>(q);
    if (dst_slot < 0) return;

    const uint32_t tid     = threadIdx.x; /* 256 threads = 8 warps */
    const uint32_t warp_id = tid >> 5u;
    const uint32_t lane    = tid & 31u;
    const uint32_t kv_a_dim = kv_lora_rank + qk_pe_dim;
    const bf16_t* row_in = kv_a_raw_bf16 + static_cast<size_t>(q) * kv_a_dim;

    float sq = 0.0f;
    for (uint32_t d = tid; d < kv_lora_rank; d += blockDim.x) {
        const float v = row_in[d].to_float();
        sq += v * v;
    }
    const float wsq = sm121::warp_sum_f32(sq);
    if (lane == 0u) sm_warp_sq[warp_id] = wsq;
    __syncthreads();

    if (warp_id == 0u) {
        float tot = (lane < 8u) ? sm_warp_sq[lane] : 0.0f;
        tot = sm121::warp_sum_f32(tot);
        if (lane == 0u) {
            sm_inv_rms = rsqrtf((tot / static_cast<float>(kv_lora_rank)) + eps);
        }
    }
    if (tid < 16u) {
        sm_blk_amax[tid >> 2u][tid & 3u] = 0.0f;
    }
    __syncthreads();

    /* Compute per-128-block amax across the 4 blocks of 128 in c_kv [512] */
    for (uint32_t d = tid; d < kv_lora_rank; d += blockDim.x) {
        const uint32_t blk128 = d >> 7u;
        const uint32_t sub_w  = (d & 127u) >> 5u;
        const float c_val = row_in[d].to_float() * sm_inv_rms * kv_a_ln_weight[d].to_float();
        const float wmax = sm121::warp_amax_f32(c_val);
        if (lane == 0u && blk128 < 4u) {
            sm_blk_amax[blk128][sub_w] = wmax;
        }
    }
    __syncthreads();

    if (tid < 4u) {
        float bmax = fmaxf(fmaxf(sm_blk_amax[tid][0], sm_blk_amax[tid][1]),
                           fmaxf(sm_blk_amax[tid][2], sm_blk_amax[tid][3]));
        sm_blk_scale[tid] = (bmax > 0.0f) ? (bmax * (1.0f / fp8_e4m3_t::kMaxFinite)) : 1.0f;
    }
    __syncthreads();

    MlaFp8TokenEntry& entry = mla_kv_pool[dst_slot];
    for (uint32_t d = tid; d < S16_K31_KV_LORA_RANK; d += blockDim.x) {
        if (d < kv_lora_rank) {
            const float c_val = row_in[d].to_float() * sm_inv_rms * kv_a_ln_weight[d].to_float();
            entry.c_kv[d] = fp8_e4m3_t::from_float_sat(c_val / sm_blk_scale[d >> 7u]);
        } else {
            entry.c_kv[d] = sm121::dev_fp8_from_bits(0u);
        }
    }
    if (tid < 4u) {
        entry.c_kv_scales[tid] = sm_blk_scale[tid];
    }
    /* Strict NoPE: copy unrotated k_pe [64] directly in lossless BF16! */
    for (uint32_t d = tid; d < S16_K31_QK_ROPE_HEAD_DIM; d += blockDim.x) {
        entry.k_pe[d] = (d < qk_pe_dim) ? row_in[kv_lora_rank + d] : sm121::dev_bf16_from_bits(0u);
    }
}

__global__ void s16_mla_absorb_q_and_splitk8_kernel(
    const bf16_t* __restrict__ q_nope_pe_bf16,
    const bf16_t* __restrict__ w_kc_bf16,
    const MlaFp8TokenEntry* __restrict__ mla_kv_pool,
    const int32_t* __restrict__ topk_indices,
    const int32_t* __restrict__ query_abs_pos,
    float* __restrict__ splitk_scratch, /* [num_queries, local_heads, kMlaSplitK, 514] */
    uint32_t num_queries,
    uint32_t local_heads,
    uint32_t kv_lora_rank,
    uint32_t qk_nope_dim,
    uint32_t qk_pe_dim,
    uint32_t index_topk)
{
    __shared__ float sm_q_abs[S16_K31_KV_A_PROJ_DIM];
    __shared__ float sm_ckv_acc[S16_K31_KV_LORA_RANK];
    __shared__ float sm_dot_part[8];
    __shared__ float sm_m_max;
    __shared__ float sm_l_sum;

    const uint32_t split_id = blockIdx.x; /* 0..7 */
    const uint32_t h        = blockIdx.y;
    const uint32_t q        = blockIdx.z;
    if (split_id >= kMlaSplitK || h >= local_heads || q >= num_queries) return;

    const uint32_t tid     = threadIdx.x; /* 256 threads = 8 warps */
    const uint32_t warp_id = tid >> 5u;
    const uint32_t lane    = tid & 31u;

    const uint32_t qk_dim = qk_nope_dim + qk_pe_dim;
    const float s_mla = rsqrtf(static_cast<float>(qk_dim)); /* Strict NoPE: 1 / sqrt(192) */
    const bf16_t* q_head = q_nope_pe_bf16 + (static_cast<size_t>(q) * local_heads + h) * qk_dim;
    const bf16_t* w_kc_h = w_kc_bf16 + static_cast<size_t>(h) * qk_nope_dim * kv_lora_rank;

    /* Absorb q_nope [128] * W_kc [128, 512] -> q_abs[0..511], and copy unrotated q_pe -> q_abs[512..575] */
    for (uint32_t c = tid; c < kv_lora_rank; c += blockDim.x) {
        float acc = 0.0f;
        for (uint32_t d = 0u; d < qk_nope_dim; ++d) {
            acc += q_head[d].to_float() * w_kc_h[static_cast<size_t>(d) * kv_lora_rank + c].to_float();
        }
        sm_q_abs[c] = acc;
        sm_ckv_acc[c] = 0.0f;
    }
    for (uint32_t c = tid; c < qk_pe_dim; c += blockDim.x) {
        sm_q_abs[kv_lora_rank + c] = q_head[qk_nope_dim + c].to_float();
    }
    if (tid == 0u) {
        sm_m_max = -INFINITY;
        sm_l_sum = 0.0f;
    }
    __syncthreads();

    const uint32_t per_split = (index_topk + kMlaSplitK - 1u) / kMlaSplitK;
    const uint32_t k_begin   = split_id * per_split;
    const uint32_t k_end     = min(index_topk, k_begin + per_split);
    const int32_t max_pos    = (query_abs_pos != nullptr) ? query_abs_pos[q] : INT32_MAX;
    const int32_t* q_topk    = topk_indices + static_cast<size_t>(q) * index_topk;

    for (uint32_t ki = k_begin; ki < k_end; ++ki) {
        const int32_t kv_idx = q_topk[ki];
        if (kv_idx < 0 || kv_idx > max_pos) continue;

        const MlaFp8TokenEntry& kv_e = mla_kv_pool[kv_idx];
        float part_dot = 0.0f;
        for (uint32_t c = tid; c < kv_lora_rank; c += blockDim.x) {
            const float c_deq = kv_e.c_kv[c].to_float() * kv_e.c_kv_scales[c >> 7u];
            part_dot += sm_q_abs[c] * c_deq;
        }
        for (uint32_t c = tid; c < qk_pe_dim; c += blockDim.x) {
            part_dot += sm_q_abs[kv_lora_rank + c] * kv_e.k_pe[c].to_float();
        }
        const float w_dot = sm121::warp_sum_f32(part_dot);
        if (lane == 0u) sm_dot_part[warp_id] = w_dot;
        __syncthreads();

        float logit = 0.0f;
        if (warp_id == 0u) {
            float tot = (lane < 8u) ? sm_dot_part[lane] : 0.0f;
            tot = sm121::warp_sum_f32(tot);
            if (lane == 0u) {
                logit = tot * s_mla;
                const float m_old = sm_m_max;
                const float m_new = fmaxf(m_old, logit);
                const float rescale = (m_old == -INFINITY) ? 0.0f : expf(m_old - m_new);
                const float p_new   = expf(logit - m_new);
                sm_m_max = m_new;
                sm_l_sum = sm_l_sum * rescale + p_new;
                sm_dot_part[0] = rescale;
                sm_dot_part[1] = p_new;
            }
        }
        __syncthreads();

        const float rescale = sm_dot_part[0];
        const float p_new   = sm_dot_part[1];
        for (uint32_t c = tid; c < kv_lora_rank; c += blockDim.x) {
            const float c_deq = kv_e.c_kv[c].to_float() * kv_e.c_kv_scales[c >> 7u];
            sm_ckv_acc[c] = sm_ckv_acc[c] * rescale + p_new * c_deq;
        }
        __syncthreads();
    }

    const size_t slot_stride = static_cast<size_t>(kv_lora_rank) + 2u;
    float* dst = splitk_scratch +
                 (((static_cast<size_t>(q) * local_heads + h) * kMlaSplitK + split_id) * slot_stride);
    if (tid == 0u) {
        dst[0] = sm_m_max;
        dst[1] = sm_l_sum;
    }
    for (uint32_t c = tid; c < kv_lora_rank; c += blockDim.x) {
        dst[2u + c] = sm_ckv_acc[c];
    }
}

__global__ void s16_sparse_mla_reduce_upproj_gate_kernel(
    const float* __restrict__ splitk_scratch,
    const bf16_t* __restrict__ w_vc_bf16,
    const bf16_t* __restrict__ g_out_bf16,
    bf16_t* __restrict__ out_gated_bf16,
    uint32_t num_queries,
    uint32_t local_heads,
    uint32_t kv_lora_rank,
    uint32_t v_head_dim)
{
    __shared__ float sm_merged_ckv[S16_K31_KV_LORA_RANK];
    __shared__ float sm_m_global;
    __shared__ float sm_inv_l;

    const uint32_t h = blockIdx.x;
    const uint32_t q = blockIdx.y;
    if (h >= local_heads || q >= num_queries) return;

    const uint32_t tid = threadIdx.x; /* 128 threads */
    const size_t slot_stride = static_cast<size_t>(kv_lora_rank) + 2u;
    const float* base = splitk_scratch + (static_cast<size_t>(q) * local_heads + h) * kMlaSplitK * slot_stride;

    if (tid == 0u) {
        float m_g = -INFINITY;
        for (uint32_t k = 0u; k < kMlaSplitK; ++k) {
            m_g = fmaxf(m_g, base[k * slot_stride + 0u]);
        }
        float l_g = 0.0f;
        if (m_g > -INFINITY) {
            for (uint32_t k = 0u; k < kMlaSplitK; ++k) {
                const float mk = base[k * slot_stride + 0u];
                const float lk = base[k * slot_stride + 1u];
                if (mk > -INFINITY) l_g += lk * expf(mk - m_g);
            }
        }
        sm_m_global = m_g;
        sm_inv_l    = (l_g > 0.0f) ? (1.0f / l_g) : 0.0f;
    }
    __syncthreads();

    for (uint32_t c = tid; c < kv_lora_rank; c += blockDim.x) {
        float acc = 0.0f;
        if (sm_m_global > -INFINITY) {
            for (uint32_t k = 0u; k < kMlaSplitK; ++k) {
                const float mk = base[k * slot_stride + 0u];
                if (mk > -INFINITY) {
                    acc += base[k * slot_stride + 2u + c] * expf(mk - sm_m_global);
                }
            }
        }
        sm_merged_ckv[c] = acc * sm_inv_l;
    }
    __syncthreads();

    /* Project merged latent [512] through W_vc [128, 512] and apply full-rank sigmoid(g_proj) gate */
    if (tid < v_head_dim) {
        const bf16_t* w_vc_row =
            w_vc_bf16 + (static_cast<size_t>(h) * v_head_dim + tid) * kv_lora_rank;
        float u_val = 0.0f;
        for (uint32_t c = 0u; c < kv_lora_rank; ++c) {
            u_val += sm_merged_ckv[c] * w_vc_row[c].to_float();
        }
        const size_t out_off = (static_cast<size_t>(q) * local_heads + h) * v_head_dim + tid;
        float gate = 1.0f;
        if (g_out_bf16 != nullptr) {
            const float g = g_out_bf16[out_off].to_float();
            gate = 1.0f / (1.0f + expf(-g));
        }
        out_gated_bf16[out_off] = bf16_t::from_float(u_val * gate);
    }
}

/* ============================================================================
 * 6. Intra-Switch 8-Way OwnerCache Coherent HOST_NUMA Pack / Unpack Kernels
 *    (Uses system-scope st.release.sys.global.u64 & L1-bypass __ldcv — ZERO UAR MMIO!)
 * ============================================================================ */

__global__ void s16_ownercache_pack_queries_kernel(
    const uint4* __restrict__ src_q_abs,
    uint4* __restrict__ host_numa_tx_buf,
    GpuDirectRingControl* __restrict__ ring_ctrl,
    uint32_t num_u4,
    uint64_t seq)
{
    const uint32_t idx = blockIdx.x * blockDim.x + threadIdx.x;
    for (uint32_t i = idx; i < num_u4; i += gridDim.x * blockDim.x) {
        host_numa_tx_buf[i] = src_q_abs[i];
    }
    __syncthreads();
    if (ring_ctrl != nullptr && gridDim.x == 1u && threadIdx.x == 0u) {
        const uint32_t slot = sm121::dev_ring_slot_for_seq(seq);
        sm121::sys_store_release_u64(&ring_ctrl->slots[slot].gpu_ready_seq.seq, seq);
    }
}

__global__ void s16_ownercache_unpack_outputs_kernel(
    GpuDirectRingControl* __restrict__ ring_ctrl,
    const uint4* __restrict__ host_numa_rx_buf,
    uint4* __restrict__ dst_attn_out,
    uint32_t owner_peer_rank,
    uint32_t num_u4,
    uint64_t seq)
{
    if (ring_ctrl != nullptr) {
        const uint32_t slot = sm121::dev_ring_slot_for_seq(seq);
        if (!sm121::wait_host_numa_seq_or_latch(
                ring_ctrl,
                &ring_ctrl->slots[slot].proxy_done_seq.seq,
                seq,
                owner_peer_rank,
                0u)) {
            return;
        }
    }
    const uint32_t idx = blockIdx.x * blockDim.x + threadIdx.x;
    for (uint32_t i = idx; i < num_u4; i += gridDim.x * blockDim.x) {
        /* L1-bypass coherent load (__ldcv) guarantees fresh NIC-written UMA cachelines! */
        dst_attn_out[i] = sm121::ldcv_u4(host_numa_rx_buf + i);
    }
}

/* ============================================================================
 * 7. Host-Callable CUDA Launch Wrappers
 * ============================================================================ */

cudaError_t launch_dsa_indexer_strict_nope(
    const bf16_t* d_q_idx_bf16,
    const bf16_t* d_k_raw_bf16,
    const bf16_t* d_w_raw_bf16,
    const float* d_k_norm_gamma,
    const float* d_k_norm_beta,
    DsaIndexKTokenEntry* d_index_k_pool,
    const int32_t* d_write_kv_slots,
    const uint32_t* d_page_table,
    const int32_t* d_query_abs_pos,
    float* d_scores_scratch,
    int32_t* d_out_topk_indices,
    uint32_t num_queries,
    uint32_t total_kv_len,
    uint32_t index_num_heads,
    uint32_t index_head_dim,
    uint32_t index_topk,
    float layernorm_eps,
    cudaStream_t stream)
{
    if (num_queries == 0u) return cudaSuccess;

    if (d_k_raw_bf16 != nullptr && d_index_k_pool != nullptr) {
        S16_LAUNCH_KERNEL(
            s16_dsa_k_layernorm_fp8_write_kernel, num_queries, 128u, 0u, stream,
            d_k_raw_bf16, d_k_norm_gamma, d_k_norm_beta,
            d_index_k_pool, d_write_kv_slots,
            num_queries, index_head_dim, layernorm_eps);
        const cudaError_t err = cudaGetLastError();
        if (err != cudaSuccess) return err;
    }

    /* Fast path: when causal context L <= index_topk (<= 2048), skip MQA scan! */
    if (total_kv_len <= index_topk) {
        S16_LAUNCH_KERNEL(
            s16_dsa_bypass_topk_kernel, num_queries, 256u, 0u, stream,
            d_query_abs_pos, d_out_topk_indices,
            num_queries, total_kv_len, index_topk);
        return cudaGetLastError();
    }

    const uint32_t kv_tiles = (total_kv_len + 63u) / 64u;
    const dim3 score_grid(kv_tiles, num_queries, 1u);
    S16_LAUNCH_KERNEL(
        s16_dsa_mqa_relu_scores_m16n8k32_kernel, score_grid, 256u, 0u, stream,
        d_q_idx_bf16, d_w_raw_bf16, d_index_k_pool,
        d_page_table, d_query_abs_pos, d_scores_scratch,
        num_queries, total_kv_len, index_num_heads, index_head_dim);
    const cudaError_t err = cudaGetLastError();
    if (err != cudaSuccess) return err;

    S16_LAUNCH_KERNEL(
        s16_dsa_topk2048_radix_select_kernel, num_queries, 256u, 0u, stream,
        d_scores_scratch, d_query_abs_pos, d_out_topk_indices,
        num_queries, total_kv_len, index_topk);
    return cudaGetLastError();
}

cudaError_t launch_sparse_mla_strict_nope_decode(
    const bf16_t* d_q_nope_pe_bf16,
    const bf16_t* d_kv_a_raw_bf16,
    const bf16_t* d_kv_a_ln_weight,
    const bf16_t* d_w_kc_bf16,
    const bf16_t* d_w_vc_bf16,
    const bf16_t* d_g_out_bf16,
    MlaFp8TokenEntry* d_mla_kv_pool,
    const int32_t* d_write_kv_slots,
    const int32_t* d_topk_indices,
    const int32_t* d_query_abs_pos,
    float* d_splitk_scratch,
    bf16_t* d_out_gated_bf16,
    uint32_t num_queries,
    uint32_t local_heads,
    uint32_t kv_lora_rank,
    uint32_t qk_nope_dim,
    uint32_t qk_pe_dim,
    uint32_t v_head_dim,
    uint32_t index_topk,
    float rms_eps,
    cudaStream_t stream)
{
    if (num_queries == 0u || local_heads == 0u) return cudaSuccess;

    if (d_kv_a_raw_bf16 != nullptr && d_mla_kv_pool != nullptr) {
        S16_LAUNCH_KERNEL(
            s16_mla_kv_rmsnorm_pack_656b_kernel, num_queries, 256u, 0u, stream,
            d_kv_a_raw_bf16, d_kv_a_ln_weight, d_mla_kv_pool, d_write_kv_slots,
            num_queries, kv_lora_rank, qk_pe_dim, rms_eps);
        const cudaError_t err = cudaGetLastError();
        if (err != cudaSuccess) return err;
    }

    const dim3 split_grid(kMlaSplitK, local_heads, num_queries);
    S16_LAUNCH_KERNEL(
        s16_mla_absorb_q_and_splitk8_kernel, split_grid, 256u, 0u, stream,
        d_q_nope_pe_bf16, d_w_kc_bf16, d_mla_kv_pool,
        d_topk_indices, d_query_abs_pos, d_splitk_scratch,
        num_queries, local_heads, kv_lora_rank, qk_nope_dim, qk_pe_dim, index_topk);
    const cudaError_t err = cudaGetLastError();
    if (err != cudaSuccess) return err;

    const dim3 red_grid(local_heads, num_queries, 1u);
    S16_LAUNCH_KERNEL(
        s16_sparse_mla_reduce_upproj_gate_kernel, red_grid, 128u, 0u, stream,
        d_splitk_scratch, d_w_vc_bf16, d_g_out_bf16, d_out_gated_bf16,
        num_queries, local_heads, kv_lora_rank, v_head_dim);
    return cudaGetLastError();
}

} // namespace s16::kernels

#endif /* S16_CUDA_DEVICE_COMPILATION */
