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

// Between the short-path address builder and the long-path selector the
// 8 KiB output of each long query is available. Keep its packed query there
// for the duration of the score kernel. Short rows retain their addresses.
struct alignas(16) DsaPackedQuery {
    uint8_t q_fp8[S16_K31_DSA_INDEX_NUM_HEADS][S16_K31_DSA_INDEX_HEAD_DIM];
    float q_scale[S16_K31_DSA_INDEX_NUM_HEADS];
    float w_head[S16_K31_DSA_INDEX_NUM_HEADS];
};
static_assert(sizeof(DsaPackedQuery) <= S16_K31_DSA_INDEX_TOPK * sizeof(int32_t));
static_assert(sizeof(DsaPackedQuery::q_fp8) == 256u * sizeof(uint4));

template <class Storage>
__device__ __forceinline__ void dsa_quantize_query(
    const bf16_t* q_idx_bf16, const bf16_t* w_raw_bf16,
    uint32_t q, uint32_t index_num_heads, uint32_t index_head_dim, Storage& dst,
    uint32_t first_head = 0u, uint32_t head_stride = 8u)
{
    const uint32_t warp_id = threadIdx.x >> 5u;
    const uint32_t lane = threadIdx.x & 31u;
    const float head_gate_scale = rsqrtf(static_cast<float>(index_head_dim * index_num_heads));

    for (uint32_t h = first_head + warp_id; h < S16_K31_DSA_INDEX_NUM_HEADS; h += head_stride) {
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
                dst.q_scale[h] = qs;
                dst.w_head[h] =
                    w_raw_bf16[static_cast<size_t>(q) * index_num_heads + h].to_float() * head_gate_scale;
            }
            for (uint32_t d = lane; d < S16_K31_DSA_INDEX_HEAD_DIM; d += 32u) {
                if (d < index_head_dim) {
                    const float qv =
                        q_idx_bf16[(static_cast<size_t>(q) * index_num_heads + h) * index_head_dim + d].to_float();
                    const float scaled = qv / qs;
                    const uint32_t bits = __float_as_uint(scaled);
                    dst.q_fp8[h][d] = (bits & 0x7fffffffu) > 0x7f800000u
                        ? static_cast<uint8_t>((bits >> 24u) | 0x7fu)
                        : sm121::f32_to_e4m3_rn_sat_ptx(scaled);
                } else {
                    dst.q_fp8[h][d] = 0u;
                }
            }
        } else {
            if (lane == 0u) {
                dst.q_scale[h] = 1.0f;
                dst.w_head[h]  = 0.0f;
            }
            for (uint32_t d = lane; d < S16_K31_DSA_INDEX_HEAD_DIM; d += 32u) {
                dst.q_fp8[h][d] = 0u;
            }
        }
    }
}

__global__ void s16_dsa_pack_queries_kernel(
    const bf16_t* __restrict__ queries,
    const bf16_t* __restrict__ weights,
    int32_t* __restrict__ packed_rows,
    DsaPagedBatch batch)
{
    const uint32_t q = blockIdx.x;
    if (batch.rows && !batch.long_lengths[batch.row_offset + q]) return;
    auto* dst = reinterpret_cast<DsaPackedQuery*>(
        packed_rows + static_cast<size_t>(q) * S16_K31_DSA_INDEX_TOPK);
    const uint32_t warps = blockDim.x >> 5u;
    dsa_quantize_query(queries, weights, q, S16_K31_DSA_INDEX_NUM_HEADS, S16_K31_DSA_INDEX_HEAD_DIM,
                       *dst, blockIdx.y * warps, gridDim.y * warps);
}

// Warp lanes write disjoint banks when storing a column pair from eight
// heads. The readers use the inverse permutation while summing heads in order.
__device__ __forceinline__ uint32_t dsa_score_swizzle(uint32_t head) {
    return ((head & 3u) << 3u) | ((head & 4u) >> 2u);
}

template <bool Packed>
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
    uint32_t index_head_dim,
    DsaPagedBatch batch,
    const int32_t* __restrict__ packed_rows)
{
    __shared__ DsaMqaScorerSmem smem;
    static_assert(sizeof(DsaMqaScorerSmem) <= 101376, "GB10 sm_121a 99 KiB SMEM limit");

    const uint32_t kv_tile_base = blockIdx.x * 64u;
    const uint32_t q            = blockIdx.y;
    if (q >= num_queries) return;
    const uint32_t visible_len = batch.rows ? batch.long_lengths[batch.row_offset + q] : total_kv_len;
    if (kv_tile_base >= visible_len) return;

    const uint32_t tid     = threadIdx.x; /* 256 threads = 8 warps */
    const uint32_t warp_id = tid >> 5u;   /* warp 0..7 owns n8 sub-tile warp_id * 8 */
    const uint32_t lane    = tid & 31u;
    const uint32_t g       = lane >> 2u;
    const uint32_t t       = lane & 3u;

    if constexpr (Packed) {
        const auto* packed = reinterpret_cast<const DsaPackedQuery*>(
            packed_rows + static_cast<size_t>(q) * S16_K31_DSA_INDEX_TOPK);
        // XOR the 16-byte column with the low three row bits for conflict-free
        // m16n8k32 fragment loads. K uses the same permutation below.
        const uint32_t vec = tid ^ ((tid >> 3u) & 7u);
        reinterpret_cast<uint4*>(smem.q_fp8)[vec] =
            reinterpret_cast<const uint4*>(packed->q_fp8)[tid];
        if (tid < S16_K31_DSA_INDEX_NUM_HEADS) {
            smem.q_scale[tid] = packed->q_scale[tid];
            smem.w_head[tid] = packed->w_head[tid];
        }
    } else {
        dsa_quantize_query(q_idx_bf16, w_raw_bf16, q, index_num_heads, index_head_dim, smem);
    }

    // A 64-key tile spans exactly one physical page, except for a tree
    // suffix whose selected ancestors can be noncontiguous across pages.
    static_assert(kKvPageTokens == 64u);
    const uint32_t kv_valid = min(64u, visible_len - kv_tile_base);
    const uint32_t row = batch.row_offset + q;
    const bool has_tree_suffix = batch.rows && batch.slot_seq_lens && batch.rows[row].parent_row >= 0 &&
        kv_tile_base + kv_valid > batch.slot_seq_lens[batch.rows[row].slot];
    const uint32_t page_base = has_tree_suffix ? 0u :
        dsa_physical_token(page_table, batch, q, visible_len, kv_tile_base);
    #pragma unroll 2
    for (uint32_t ks = warp_id; ks < 64u; ks += 8u) {
        const DsaIndexKTokenEntry* ke = nullptr;
        if (ks < kv_valid) {
            const uint32_t phys_tok = has_tree_suffix
                ? dsa_physical_token(page_table, batch, q, visible_len, kv_tile_base + ks)
                : page_base + ks;
            ke = index_k_pool + phys_tok;
        }
        if (lane == 0u) smem.k_scale[ks] = ke ? ke->k_idx_scale : 0.0f;
        if constexpr (Packed) {
            // Each 132-byte cache entry is word-aligned. One warp moves
            // its 128 FP8 components in one word per lane.
            const uint32_t col = lane ^ ((ks & 7u) << 2u);
            reinterpret_cast<uint32_t*>(smem.k_fp8[ks])[col] =
                ke ? reinterpret_cast<const uint32_t*>(ke->k_idx)[lane] : 0u;
        } else {
            for (uint32_t d = lane; d < S16_K31_DSA_INDEX_HEAD_DIM; d += 32u) {
                smem.k_fp8[ks][d] = ke && d < index_head_dim ? ke->k_idx[d].bits : 0u;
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
            // h0, h1 and nk have the same low three bits (g).
            const uint32_t lo = (ks * 32u + t * 4u) ^ (Packed ? g * 16u : 0u);
            const uint32_t hi = lo ^ 16u;
            const uint32_t a0 = *reinterpret_cast<const uint32_t*>(&smem.q_fp8[h0][lo]);
            const uint32_t a1 = *reinterpret_cast<const uint32_t*>(&smem.q_fp8[h1][lo]);
            const uint32_t a2 = *reinterpret_cast<const uint32_t*>(&smem.q_fp8[h0][hi]);
            const uint32_t a3 = *reinterpret_cast<const uint32_t*>(&smem.q_fp8[h1][hi]);
            const uint32_t b0 = *reinterpret_cast<const uint32_t*>(&smem.k_fp8[nk][lo]);
            const uint32_t b1 = *reinterpret_cast<const uint32_t*>(&smem.k_fp8[nk][hi]);

            sm121::mma_m16n8k32_mxf8f8<0u, 0u>(d0, d1, d2, d3, a0, a1, a2, a3, b0, b1, unit_sf, unit_sf);
        }

        const uint32_t c0 = n_base + 2u * t;
        const uint32_t c1 = c0 + 1u;
        const uint32_t mask = dsa_score_swizzle(g);
        smem.tile_scores[h0][c0 ^ mask] = smem.w_head[h0] * fmaxf(0.0f, d0 * smem.q_scale[h0] * smem.k_scale[c0]);
        smem.tile_scores[h0][c1 ^ mask] = smem.w_head[h0] * fmaxf(0.0f, d1 * smem.q_scale[h0] * smem.k_scale[c1]);
        smem.tile_scores[h1][c0 ^ mask] = smem.w_head[h1] * fmaxf(0.0f, d2 * smem.q_scale[h1] * smem.k_scale[c0]);
        smem.tile_scores[h1][c1 ^ mask] = smem.w_head[h1] * fmaxf(0.0f, d3 * smem.q_scale[h1] * smem.k_scale[c1]);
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
            const uint32_t heads = Packed ? S16_K31_DSA_INDEX_NUM_HEADS : index_num_heads;
            #pragma unroll 4
            for (uint32_t h = 0u; h < heads; ++h) {
                score += smem.tile_scores[h][tid ^ dsa_score_swizzle(h)];
            }
        }
        out_scores[static_cast<size_t>(q) * total_kv_len + abs_s] = score;
    }
}

// A warp retains both m16 panels of one packed query across the entire
// strip. Four explicit K32 fragments per panel keep indexing static.
struct DsaQ8Panel {
    uint4 a0, a1, a2, a3;
    float scale0, scale1, weight0, weight1;
};

__device__ __forceinline__ DsaQ8Panel dsa_q8_panel(
    const DsaQ8ScorerSmem& sm, const DsaPackedQuery& p, uint32_t warp, uint32_t first_head)
{
    const uint32_t g = (threadIdx.x & 31u) >> 2u, t = threadIdx.x & 3u;
    const uint32_t h = first_head + g;
    const auto fragment = [&](uint32_t k) {
        const uint32_t col = (8u * k + t) ^ (4u * g);
        return uint4{sm.query[warp][h][col], sm.query[warp][h + 8u][col],
                     sm.query[warp][h][col ^ 4u], sm.query[warp][h + 8u][col ^ 4u]};
    };
    return {fragment(0u), fragment(1u), fragment(2u), fragment(3u),
            p.q_scale[h], p.q_scale[h + 8u], p.w_head[h], p.w_head[h + 8u]};
}

__device__ __forceinline__ void dsa_q8_mma(
    DsaQ8ScorerSmem& sm, const DsaQ8Panel& panel,
    uint32_t warp, uint32_t first_head, uint32_t key_base)
{
    const uint32_t g = (threadIdx.x & 31u) >> 2u, t = threadIdx.x & 3u;
    const uint32_t h = first_head + g;
    float d0 = 0.f, d1 = 0.f, d2 = 0.f, d3 = 0.f;
    const auto step = [&](uint32_t k, uint4 a) {
        const uint32_t col = (8u * k + t) ^ (4u * g);
        const auto* b = sm.page.key[key_base + g];
        constexpr uint32_t unit = 0x7F7F7F7Fu;
        sm121::mma_m16n8k32_mxf8f8<0u, 0u>(d0, d1, d2, d3, a.x, a.y, a.z, a.w,
                                            b[col], b[col ^ 4u], unit, unit);
    };
    step(0u, panel.a0);
    step(1u, panel.a1);
    step(2u, panel.a2);
    step(3u, panel.a3);
    const uint32_t c = key_base + 2u * t;
    const uint32_t out = (c & 15u) ^ dsa_q8_swizzle(h);
    const float k0 = sm.page.scale[c], k1 = sm.page.scale[c + 1u];
    auto* tile = sm.page.contrib[warp];
    tile[h][out]           = panel.weight0 * fmaxf(0.0f, d0 * panel.scale0 * k0);
    tile[h][out ^ 1u]      = panel.weight0 * fmaxf(0.0f, d1 * panel.scale0 * k1);
    tile[h + 8u][out]      = panel.weight1 * fmaxf(0.0f, d2 * panel.scale1 * k0);
    tile[h + 8u][out ^ 1u] = panel.weight1 * fmaxf(0.0f, d3 * panel.scale1 * k1);
}

__global__
#ifdef __CUDACC__
__launch_bounds__(256u)
#endif
void s16_dsa_mqa_relu_scores_q8_m16n8k32_kernel(
    const DsaIndexKTokenEntry* __restrict__ keys, const uint32_t* __restrict__ pages,
    const int32_t* __restrict__ query_pos, float* __restrict__ scores,
    uint32_t rows, uint32_t stride, DsaPagedBatch batch, const int32_t* __restrict__ packed_rows)
{
    __shared__ DsaQ8ScorerSmem sm;
    static_assert(sizeof(DsaIndexKTokenEntry) == 132u && kKvPageTokens == 64u);
    const uint32_t warp = threadIdx.x >> 5u, lane = threadIdx.x & 31u;
    const uint32_t group = 8u * blockIdx.y, q = group + warp;
    const uint32_t begin = blockIdx.x * batch.q8_pages * 64u;
    // Every warp derives the same slot groups, including on the partial
    // last CTA. In the common single-slot case only one strip is loaded.
    const uint32_t row = batch.row_offset + group + lane;
    const uint32_t length = lane < 8u && group + lane < rows
        ? (batch.rows ? batch.long_lengths[row] : stride) : 0u;
    const uint32_t slot = batch.rows && length > begin ? batch.rows[row].slot : 0u;
    constexpr uint32_t all = 0xffffffffu;
    uint32_t pending = __ballot_sync(all, length > begin);
    if (!pending) return;
    const uint32_t visible = __shfl_sync(all, length, warp);
    const int32_t max_pos = query_pos && visible > begin ? query_pos[q] : static_cast<int32_t>(stride) - 1;
    DsaQ8Panel lo{}, hi{};
    if (visible > begin) {
        const auto* p = reinterpret_cast<const DsaPackedQuery*>(
            packed_rows + static_cast<size_t>(q) * S16_K31_DSA_INDEX_TOPK);
        #pragma unroll
        for (uint32_t i = lane; i < 256u; i += 32u) {
            const uint32_t vec = i ^ ((i >> 3u) & 7u);
            reinterpret_cast<uint4*>(sm.query[warp])[vec] = reinterpret_cast<const uint4*>(p->q_fp8)[i];
        }
        __syncwarp();
        lo = dsa_q8_panel(sm, *p, warp, 0u);
        hi = dsa_q8_panel(sm, *p, warp, 16u);
    }
    __syncthreads(); // All A fragments are live before reusing query storage.
    for (uint32_t leader = 0u; pending; ++leader) {
        if (!(pending & (1u << leader))) continue;
        const uint32_t owner = __shfl_sync(all, slot, leader);
        const uint32_t members = __ballot_sync(all, slot == owner && length > begin);
        pending &= ~members;
        uint32_t last = slot == owner ? length : 0u;
        #pragma unroll
        for (uint32_t mask = 4u; mask; mask >>= 1u)
            last = max(last, __shfl_xor_sync(all, last, mask));
        last = min(begin + batch.q8_pages * 64u, __shfl_sync(all, last, 0));
        for (uint32_t base = begin; base < last; base += 64u) {
            const uint32_t phys = dsa_physical_token(pages, batch, group + leader, last, base);
            // An index entry is only word-aligned. Each warp copies one
            // 128-byte row at a time and lane zero fetches its scale.
            #pragma unroll 2
            for (uint32_t i = warp; i < 64u; i += 8u) {
                const bool valid = base + i < last;
                const uint32_t col = lane ^ ((i & 7u) << 2u);
                sm.page.key[i][col] = valid
                    ? reinterpret_cast<const uint32_t*>(keys[phys + i].k_idx)[lane] : 0u;
                if (!lane) sm.page.scale[i] = valid ? keys[phys + i].k_idx_scale : 0.f;
            }
            __syncthreads();
            if ((members & (1u << warp)) && base < visible) {
                for (uint32_t k = 0u; k < 64u; k += 16u) {
                    dsa_q8_mma(sm, lo, warp, 0u, k);
                    dsa_q8_mma(sm, hi, warp, 16u, k);
                    dsa_q8_mma(sm, lo, warp, 0u, k + 8u);
                    dsa_q8_mma(sm, hi, warp, 16u, k + 8u);
                    __syncwarp();
                    const uint32_t abs_s = base + k + lane;
                    if (lane < 16u && abs_s < visible) {
                        float score = -INFINITY;
                        if (static_cast<int32_t>(abs_s) <= max_pos) {
                            score = 0.f;
                            #pragma unroll 4
                            for (uint32_t h = 0u; h < 32u; ++h)
                                score += sm.page.contrib[warp][h][lane ^ dsa_q8_swizzle(h)];
                        }
                        scores[static_cast<size_t>(q) * stride + abs_s] = score;
                    }
                    __syncwarp();
                }
            }
            __syncthreads();
        }
    }
}

/* ============================================================================
 * 4. Exact Warp-Radix Top-2048 Selector Kernel (L > 2048)
 * ============================================================================ */

__device__ __forceinline__ uint32_t float_to_sortable_u32(float f) {
    const uint32_t u = __float_as_uint(f);
    return (u & 0x80000000u) ? (~u) : (u | 0x80000000u);
}

/* Up to four byte-wise radix passes retain all 32 bits of each score. The previous
 * 22-bit cutoff silently treated nearby scores as ties. Split the final scan
 * into eight consecutive warp ranges to emit winners in chronological order
 * with the earliest position winning true ties. This avoids a separate sort. */
__global__ void s16_dsa_topk2048_radix_select_kernel(
    const float* __restrict__ scores,
    const int32_t* __restrict__ query_abs_pos,
    int32_t* __restrict__ out_topk_indices,
    uint32_t num_queries,
    uint32_t total_kv_len,
    uint32_t index_topk,
    const uint32_t* __restrict__ page_table,
    DsaPagedBatch batch)
{
    __shared__ DsaRadixTopKSmem smem;
    __shared__ uint32_t covered;
    const uint32_t q = blockIdx.x;
    if (q >= num_queries) return;
    const uint32_t tid = threadIdx.x;
    const uint32_t warp = tid >> 5u;
    const uint32_t lane = tid & 31u;
    const float* q_scores = scores + static_cast<size_t>(q) * total_kv_len;
    int32_t* dst = out_topk_indices + static_cast<size_t>(q) * index_topk;
    const uint32_t causal_len = batch.rows ? batch.long_lengths[batch.row_offset + q] :
        (query_abs_pos ? min(total_kv_len, static_cast<uint32_t>(max(0, query_abs_pos[q] + 1)))
                       : total_kv_len);
    if (batch.rows && causal_len == 0u) return;
    if (causal_len <= index_topk) {
        for (uint32_t k = tid; k < index_topk; k += blockDim.x) {
            dst[k] = (k < causal_len) ? static_cast<int32_t>(k) : -1;
        }
        return;
    }

    uint32_t prefix = 0u, mask = 0u, above = 0u;
    const uint32_t lower = (1u << lane) - 1u;
    for (int shift = 24; shift >= 0; shift -= 8) {
        smem.hist[tid] = 0u;
        __syncthreads();
        for (uint32_t s = tid; s < causal_len; s += blockDim.x) {
            const uint32_t key = float_to_sortable_u32(q_scores[s]);
            if ((key & mask) != prefix) continue;
            const uint32_t bucket = (key >> shift) & 255u;
#ifdef __CUDA_ARCH__
            // The first pass concentrates similar exponents into very few
            // bins. Use one shared atomic per distinct byte in the warp.
            if (shift == 24) {
                const uint32_t group = __match_any_sync(__activemask(), bucket);
                if (!(group & lower)) atomicAdd(&smem.hist[bucket], static_cast<uint32_t>(__popc(group)));
                continue;
            }
#endif
            atomicAdd(&smem.hist[bucket], 1u);
        }
        __syncthreads();

        const uint32_t bin = 255u - tid;
        const uint32_t count = smem.hist[bin];
        uint32_t incl = count;
        #pragma unroll
        for (int offset = 1; offset < 32; offset <<= 1) {
            const uint32_t prior = __shfl_up_sync(0xFFFFFFFFu, incl, offset);
            if (lane >= static_cast<uint32_t>(offset)) incl += prior;
        }
        if (lane == 31u) smem.warp_above[warp] = incl;
        __syncthreads();
        uint32_t prior = above + incl - count;
        for (uint32_t w = 0; w < warp; ++w) prior += smem.warp_above[w];
        if (prior < index_topk && prior + count >= index_topk) {
            smem.pivot_key = prefix | (bin << shift);
            smem.count_above = prior;
            covered = prior + count;
        }
        __syncthreads();
        prefix = smem.pivot_key;
        above = smem.count_above;
        // If the bucket fits exactly, all of its low-bit variants qualify.
        // A split bucket is refined to the last bit before any tie is cut.
        if (covered == index_topk) break;
        mask |= 255u << shift;
    }
    const uint32_t tie_budget = index_topk - above;
    const uint32_t range = ((causal_len + 255u) / 256u) * 32u;
    const uint32_t first = range * warp;
    const uint32_t end = min(first + range, causal_len);
    uint32_t greater = 0u, equal = 0u;
    for (uint32_t start = first; start < end; start += 32u) {
        const uint32_t s = start + lane;
        const uint32_t key = s < end ? float_to_sortable_u32(q_scores[s]) : 0u;
        greater += __popc(__ballot_sync(0xFFFFFFFFu, key > prefix));
        equal += __popc(__ballot_sync(0xFFFFFFFFu, key == prefix));
    }
    if (lane == 0u) {
        smem.warp_above[warp] = greater;
        smem.warp_equal[warp] = equal;
    }
    __syncthreads();
    uint32_t cursor = 0u, ties = 0u;
    for (uint32_t w = 0; w < warp; ++w) {
        cursor += smem.warp_above[w];
        ties += smem.warp_equal[w];
    }
    cursor += min(tie_budget, ties);
    for (uint32_t start = first; start < end; start += 32u) {
        const uint32_t s = start + lane;
        const uint32_t key = s < end ? float_to_sortable_u32(q_scores[s]) : 0u;
        const uint32_t tied = __ballot_sync(0xFFFFFFFFu, key == prefix);
        const bool keep = s < end && (key > prefix ||
            (key == prefix && ties + __popc(tied & lower) < tie_budget));
        const uint32_t winners = __ballot_sync(0xFFFFFFFFu, keep);
        if (keep) {
            const uint32_t token = batch.rows ? dsa_physical_token(page_table, batch, q, causal_len, s) : s;
            dst[cursor + __popc(winners & lower)] = static_cast<int32_t>(token);
        }
        cursor += __popc(winners);
        ties += __popc(tied);
    }
}

// Parallel exact radix. All launches use the score stride as a common upper
// bound. Shorter rows ignore idle stripes on device, including their stale
// histogram contents, so a tile can reuse the same scratch without clearing it.
struct DsaRadix11Params {
    const float* scores;
    const int32_t* query_pos;
    int32_t* selected;
    const uint32_t* pages;
    DsaPagedBatch batch;
    uint32_t* scratch;
    uint32_t stride;
};

__device__ __forceinline__ uint32_t dsa_radix11_length(const DsaRadix11Params& p, uint32_t q) {
    if (p.batch.rows) return p.batch.long_lengths[p.batch.row_offset + q];
    if (!p.query_pos) return p.stride;
    return min(p.stride, static_cast<uint32_t>(max(0, p.query_pos[q] + 1)));
}

__device__ __forceinline__ DsaRadix11Pivot dsa_radix11_load(const uint32_t* row) {
    return {row[0], row[1], row[2], row[3]};
}

__device__ __forceinline__ uint32_t dsa_radix11_key(float score) {
    return float_to_sortable_u32(score);
}
__device__ __forceinline__ uint32_t dsa_radix11_key(uint32_t key) { return key; }

__device__ __forceinline__ void dsa_radix11_histogram_add(
    uint32_t* hist, uint32_t bucket, uint32_t active_mask)
{
#ifdef __CUDA_ARCH__
    // Collapse duplicate buckets, especially common exponents and exact ties.
    const uint32_t group = __match_any_sync(active_mask, bucket);
    if (!(group & ((1u << (threadIdx.x & 31u)) - 1u)))
        atomicAdd(hist + bucket, static_cast<uint32_t>(__popc(group)));
#else
    (void)active_mask;
    atomicAdd(hist + bucket, 1u);
#endif
}

// Striped scores and compact keys both start on warp boundaries. Every lane
// ballots on the last iteration even when only part of the warp has a key.
template <class Key>
__device__ __forceinline__ void dsa_radix11_histogram(
    uint32_t* hist, uint32_t bins, const Key* keys, uint32_t begin, uint32_t end,
    DsaRadix11Pivot pivot, uint32_t shift)
{
    for (uint32_t i = threadIdx.x; i < bins; i += blockDim.x) hist[i] = 0u;
    __syncthreads();
    const uint32_t warp_base = begin + (threadIdx.x & ~31u);
    const uint32_t limit_rounded_32 = (end + 31u) & ~31u;
    for (uint32_t base = warp_base; base < limit_rounded_32; base += blockDim.x) {
        const uint32_t s = base + (threadIdx.x & 31u);
        const uint32_t key = s < end ? dsa_radix11_key(keys[s]) : 0u;
        const bool pred = s < end && (key & pivot.mask) == pivot.key;
        const uint32_t active_mask = __ballot_sync(0xffffffffu, pred);
        if (pred) dsa_radix11_histogram_add(hist, (key >> shift) & (bins - 1u), active_mask);
    }
    __syncthreads();
}

__global__ void s16_dsa_topk2048_radix11_hist_kernel(const __grid_constant__ DsaRadix11Params p, uint32_t shift) {
    __shared__ uint32_t hist[kDsaRadixBins];
    const uint32_t q = blockIdx.y, begin = blockIdx.x * kDsaRadixStripe;
    const uint32_t len = dsa_radix11_length(p, q);
    if (len <= S16_K31_DSA_INDEX_TOPK || begin >= len) return;
    uint32_t* row = p.scratch + q * dsa_radix11_row_words(p.stride);
    const DsaRadix11Pivot prev = shift == 21u ? DsaRadix11Pivot{} : dsa_radix11_load(row);
    if (prev.done() || prev.compact_ready()) return;
    const uint32_t bins = shift ? kDsaRadixBins : 1024u;
    const float* scores = p.scores + size_t(q) * p.stride;
    const uint32_t end = min(len, begin + kDsaRadixStripe);
    dsa_radix11_histogram(hist, bins, scores, begin, end, prev, shift);
    uint32_t* out = row + 4u + blockIdx.x * kDsaRadixBins;
    for (uint32_t i = threadIdx.x; i < bins; i += blockDim.x) out[i] = hist[i];
}

__device__ __forceinline__ uint32_t dsa_radix11_warp_scan(uint32_t value) {
    #pragma unroll
    for (uint32_t offset = 1u; offset < 32u; offset <<= 1u) {
        const uint32_t prior = __shfl_up_sync(0xffffffffu, value, offset);
        if ((threadIdx.x & 31u) >= offset) value += prior;
    }
    return value;
}

// Each lane scans four or eight consecutive descending bins. Exactly one
// thread owns the split bucket. Preserve all previous high bits on refinement.
__device__ __forceinline__ void dsa_radix11_pick(
    const uint32_t* hist, uint32_t* sums, DsaRadix11Pivot& result,
    DsaRadix11Pivot prev, uint32_t shift)
{
    const uint32_t bins = shift ? kDsaRadixBins : 1024u;
    const uint32_t per = bins / 256u, end = bins - threadIdx.x * per;
    const uint32_t warp = threadIdx.x >> 5u;
    uint32_t count = 0u;
    for (uint32_t b = end - per; b < end; ++b) count += hist[b];
    const uint32_t inclusive = dsa_radix11_warp_scan(count);
    if (threadIdx.x == 0u) result = prev;
    if ((threadIdx.x & 31u) == 31u) sums[warp] = inclusive;
    __syncthreads();
    uint32_t above = prev.above + inclusive - count;
    for (uint32_t w = 0; w < warp; ++w) above += sums[w];
    if (above < S16_K31_DSA_INDEX_TOPK && above + count >= S16_K31_DSA_INDEX_TOPK) {
        for (uint32_t b = end; b > end - per;) {
            const uint32_t n = hist[--b];
            if (above + n >= S16_K31_DSA_INDEX_TOPK) {
                result = {prev.key | (b << shift), UINT32_MAX << shift, above, above + n};
                break;
            }
            above += n;
        }
    }
    __syncthreads();
}

__global__ void s16_dsa_topk2048_radix11_pivot_kernel(const __grid_constant__ DsaRadix11Params p, uint32_t shift) {
    __shared__ uint32_t hist[kDsaRadixBins], sums[kDsaRadixWarps];
    __shared__ DsaRadix11Pivot result;
    const uint32_t q = blockIdx.x, len = dsa_radix11_length(p, q);
    if (len <= S16_K31_DSA_INDEX_TOPK) return;
    uint32_t* row = p.scratch + q * dsa_radix11_row_words(p.stride);
    const DsaRadix11Pivot prev = shift == 21u ? DsaRadix11Pivot{} : dsa_radix11_load(row);
    if (prev.done() || prev.compact_ready()) return;
    const uint32_t bins = shift ? kDsaRadixBins : 1024u;
    for (uint32_t b = threadIdx.x; b < bins; b += blockDim.x) {
        uint32_t total = 0u;
        for (uint32_t stripe = 0u; stripe < dsa_radix11_stripes(len); ++stripe)
            total += row[4u + stripe * kDsaRadixBins + b];
        hist[b] = total;
    }
    __syncthreads();
    dsa_radix11_pick(hist, sums, result, prev, shift);
    if (threadIdx.x == 0u) {
        row[0] = result.key;
        row[1] = result.mask;
        row[2] = result.above;
        row[3] = result.covered;
    }
}

// In a compact row the first scatter retains every candidate through the
// pivot bucket. The same scan is used again after shared-memory refinement.
template <class Key>
__device__ __forceinline__ void dsa_radix11_count(
    const Key* keys, uint32_t first, uint32_t end, DsaRadix11Pivot pivot,
    uint32_t* greater, uint32_t* equal)
{
    const uint32_t lane = threadIdx.x & 31u;
    uint32_t gt = 0u, eq = 0u;
    for (uint32_t i = first; i < end; i += 32u) {
        const uint32_t s = i + lane;
        const uint32_t key = s < end ? dsa_radix11_key(keys[s]) & pivot.mask : 0u;
        gt += __popc(__ballot_sync(0xffffffffu, s < end && key > pivot.key));
        eq += __popc(__ballot_sync(0xffffffffu, s < end && key == pivot.key));
    }
    if (!lane) {
        *greater = gt;
        *equal = eq;
    }
}

__global__ void s16_dsa_topk2048_radix11_count_kernel(const __grid_constant__ DsaRadix11Params p) {
    const uint32_t q = blockIdx.y, len = dsa_radix11_length(p, q);
    if (len <= S16_K31_DSA_INDEX_TOPK || blockIdx.x * kDsaRadixStripe >= len) return;
    uint32_t* row = p.scratch + q * dsa_radix11_row_words(p.stride);
    const uint32_t w = blockIdx.x * kDsaRadixWarps + (threadIdx.x >> 5u);
    constexpr uint32_t span = kDsaRadixStripe / kDsaRadixWarps;
    dsa_radix11_count(p.scores + size_t(q) * p.stride, w * span, min(len, (w + 1u) * span),
                      dsa_radix11_load(row), row + 4u + 2u * w, row + 5u + 2u * w);
}

// Exclusive scan of (greater, equal) across stripes and their eight
// chronological warp subranges. At 1M this is just two rounds of 256 pairs.
__global__ void s16_dsa_topk2048_radix11_prefix_kernel(const __grid_constant__ DsaRadix11Params p) {
    __shared__ uint32_t greater[kDsaRadixWarps], equal[kDsaRadixWarps];
    const uint32_t q = blockIdx.x, len = dsa_radix11_length(p, q);
    if (len <= S16_K31_DSA_INDEX_TOPK) return;
    uint32_t* counts = p.scratch + q * dsa_radix11_row_words(p.stride) + 4u;
    const uint32_t warp = threadIdx.x >> 5u;
    const uint32_t n = dsa_radix11_stripes(len) * kDsaRadixWarps;
    uint32_t gt_base = 0u, eq_base = 0u;
    for (uint32_t start = 0u; start < n; start += blockDim.x) {
        const uint32_t i = start + threadIdx.x;
        const uint32_t gt = i < n ? counts[2u * i] : 0u;
        const uint32_t eq = i < n ? counts[2u * i + 1u] : 0u;
        const uint32_t g = dsa_radix11_warp_scan(gt), e = dsa_radix11_warp_scan(eq);
        if ((threadIdx.x & 31u) == 31u) {
            greater[warp] = g;
            equal[warp] = e;
        }
        __syncthreads();
        uint32_t gt_before = gt_base + g - gt;
        uint32_t eq_before = eq_base + e - eq;
        #pragma unroll
        for (uint32_t w = 0u; w < kDsaRadixWarps; ++w) {
            if (w < warp) {
                gt_before += greater[w];
                eq_before += equal[w];
            }
            gt_base += greater[w];
            eq_base += equal[w];
        }
        if (i < n) {
            counts[2u * i] = gt_before;
            counts[2u * i + 1u] = eq_before;
        }
        __syncthreads();
    }
}

template <class Key>
__device__ __forceinline__ void dsa_radix11_emit(
    const DsaRadix11Params& p, uint32_t q, uint32_t len, const Key* keys, DsaRadix11Pivot pivot,
    uint32_t first, uint32_t end, uint32_t greater, uint32_t equal,
    uint32_t* candidates, const uint32_t* positions)
{
    const uint32_t lane = threadIdx.x & 31u, lower = (1u << lane) - 1u;
    const uint32_t budget = pivot.tie_budget();
    uint32_t cursor = greater + min(budget, equal);
    for (uint32_t i = first; i < end; i += 32u) {
        const uint32_t s = i + lane;
        const uint32_t key = s < end ? dsa_radix11_key(keys[s]) & pivot.mask : 0u;
        const uint32_t tied = __ballot_sync(0xffffffffu, s < end && key == pivot.key);
        const bool keep = s < end && (key > pivot.key ||
            (key == pivot.key && equal + __popc(tied & lower) < budget));
        const uint32_t winners = __ballot_sync(0xffffffffu, keep);
        if (keep) {
            const uint32_t out = cursor + __popc(winners & lower);
            if (candidates) {
                candidates[out] = s;
            } else {
                const uint32_t index = positions ? positions[s] : s;
                const uint32_t token = p.batch.rows ? dsa_physical_token(p.pages, p.batch, q, len, index) : index;
                p.selected[size_t(q) * S16_K31_DSA_INDEX_TOPK + out] = static_cast<int32_t>(token);
            }
        }
        cursor += __popc(winners);
        equal += __popc(tied);
    }
}

__global__ void s16_dsa_topk2048_radix11_scatter_kernel(const __grid_constant__ DsaRadix11Params p) {
    const uint32_t q = blockIdx.y, len = dsa_radix11_length(p, q);
    if (len <= S16_K31_DSA_INDEX_TOPK) {
        if (blockIdx.x || (p.batch.rows && !len)) return;
        for (uint32_t k = threadIdx.x; k < S16_K31_DSA_INDEX_TOPK; k += blockDim.x)
            p.selected[size_t(q) * S16_K31_DSA_INDEX_TOPK + k] = k < len ? static_cast<int32_t>(k) : -1;
        return;
    }
    if (blockIdx.x * kDsaRadixStripe >= len) return;
    uint32_t* row = p.scratch + q * dsa_radix11_row_words(p.stride);
    const DsaRadix11Pivot pivot = dsa_radix11_load(row);
    const uint32_t w = blockIdx.x * kDsaRadixWarps + (threadIdx.x >> 5u);
    constexpr uint32_t span = kDsaRadixStripe / kDsaRadixWarps;
    uint32_t* candidates = pivot.compact_ready()
        ? row + 4u + 2u * kDsaRadixWarps * dsa_radix11_stripes(len) : nullptr;
    dsa_radix11_emit(p, q, len, p.scores + size_t(q) * p.stride, pivot,
                     w * span, min(len, (w + 1u) * span),
                     row[4u + 2u * w], row[5u + 2u * w], candidates, nullptr);
}

__global__ void s16_dsa_topk2048_radix11_compact_kernel(const __grid_constant__ DsaRadix11Params p) {
    __shared__ DsaRadix11CompactSmem sm;
    const uint32_t q = blockIdx.x, len = dsa_radix11_length(p, q);
    if (len <= S16_K31_DSA_INDEX_TOPK) return;
    const uint32_t* row = p.scratch + q * dsa_radix11_row_words(p.stride);
    DsaRadix11Pivot pivot = dsa_radix11_load(row);
    if (!pivot.compact_ready()) return;
    const uint32_t count = pivot.covered;
    const uint32_t* positions = row + 4u + 2u * kDsaRadixWarps * dsa_radix11_stripes(len);
    for (uint32_t i = threadIdx.x; i < count; i += blockDim.x)
        sm.keys[i] = float_to_sortable_u32(p.scores[size_t(q) * p.stride + positions[i]]);
    // The first two passes may request a compact finish. At most 21 low
    // bits remain. Only the split bucket is refined, retaining 'above'.
    while (!pivot.done()) {
        const uint32_t shift = pivot.mask == (UINT32_MAX << 21u) ? 10u : 0u;
        const uint32_t bins = shift ? kDsaRadixBins : 1024u;
        dsa_radix11_histogram(sm.hist, bins, sm.keys, 0u, count, pivot, shift);
        dsa_radix11_pick(sm.hist, sm.greater, sm.pivot, pivot, shift);
        pivot = sm.pivot;
    }
    const uint32_t warp = threadIdx.x >> 5u;
    constexpr uint32_t span = kDsaRadixCompact / kDsaRadixWarps;
    const uint32_t first = warp * span, end = min(count, first + span);
    dsa_radix11_count(sm.keys, first, end, pivot, sm.greater + warp, sm.equal + warp);
    __syncthreads();
    uint32_t gt = 0u, eq = 0u;
    for (uint32_t w = 0u; w < warp; ++w) {
        gt += sm.greater[w];
        eq += sm.equal[w];
    }
    dsa_radix11_emit(p, q, len, sm.keys, pivot, first, end, gt, eq, nullptr, positions);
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

__device__ __forceinline__ float2 owner_dequant_pair(const fp8_e4m3_t* src)
{
#ifdef __CUDA_ARCH__
    const uint16_t packed = static_cast<uint16_t>(src[0].bits | (src[1].bits << 8u));
    const __half2 h = __nv_cvt_fp8x2_to_halfraw2(packed, __NV_E4M3);
    return __half22float2(h);
#else
    return make_float2(src[0].to_float(), src[1].to_float());
#endif
}

/* De-interleaves MLA kv_b_proj [H_loc, D_nope + D_v, R_kv] into contiguous
 * w_kc [H_loc, D_nope, R_kv] and w_vc_t [H_loc, R_kv, D_v] at load time */
__global__ void s16_deinterleave_mla_kv_b_kernel(
    const bf16_t* __restrict__ kv_b_src,
    bf16_t* __restrict__ out_w_kc,
    bf16_t* __restrict__ out_w_vc_t,
    uint32_t local_heads,
    uint32_t qk_nope_dim,
    uint32_t v_head_dim,
    uint32_t kv_lora_rank)
{
    const uint32_t h = blockIdx.y;
    const uint32_t r = blockIdx.x;
    if (h >= local_heads || r >= (qk_nope_dim + v_head_dim)) return;

    const size_t head_stride = static_cast<size_t>(qk_nope_dim + v_head_dim) * kv_lora_rank;
    const bf16_t* src_row =
        kv_b_src + static_cast<size_t>(h) * head_stride + static_cast<size_t>(r) * kv_lora_rank;

    if (r < qk_nope_dim) {
        bf16_t* dst_row = out_w_kc + (static_cast<size_t>(h) * qk_nope_dim + r) * kv_lora_rank;
        for (uint32_t c = threadIdx.x; c < kv_lora_rank; c += blockDim.x) {
            dst_row[c] = src_row[c];
        }
    } else {
        const uint32_t vr = r - qk_nope_dim;
        bf16_t* dst_col = out_w_vc_t + static_cast<size_t>(h) * v_head_dim * kv_lora_rank + vr;
        for (uint32_t c = threadIdx.x; c < kv_lora_rank; c += blockDim.x) {
            dst_col[c * v_head_dim] = src_row[c];
        }
    }
}

cudaError_t launch_owner_mla_unpack_weights(
    const bf16_t* kvb, bf16_t* wkc, bf16_t* wvc_t, uint32_t heads, uint32_t nope,
    uint32_t v_dim, uint32_t rank, cudaStream_t stream)
{
    if (!kvb || !wkc || !wvc_t || !heads || !nope || !v_dim || !rank) return cudaErrorInvalidValue;
    const dim3 grid(nope + v_dim, heads);
    S16_LAUNCH_KERNEL(
        s16_deinterleave_mla_kv_b_kernel, grid, 128u, 0u, stream,
        kvb, wkc, wvc_t, heads, nope, v_dim, rank);
    return cudaGetLastError();
}

// Both projections operate on contiguous weight columns. Each thread owns
// one column and reuses its load across rows. Keep FP32 accumulation strictly
// in ascending input-channel order, even on the single-token decode path.
template <bool Absorb, uint32_t Rows>
__global__ void s16_owner_mla_projection_kernel(
    const bf16_t* __restrict__ in_bf16, const float* __restrict__ latent,
    const bf16_t* __restrict__ weights, const bf16_t* __restrict__ gates,
    float* __restrict__ query, bf16_t* __restrict__ out_bf16,
    fp8_e4m3_t* __restrict__ out_fp8, ue8m0_t* __restrict__ out_sc,
    uint32_t count, uint32_t heads, uint32_t k, uint32_t n, uint32_t pe)
{
    constexpr uint32_t max_k = Absorb ? 256u : S16_K31_KV_LORA_RANK;
    __shared__ float x[Rows][max_k];
    const uint32_t h = blockIdx.x;
    const uint32_t row = blockIdx.y * Rows;
    const uint32_t col = blockIdx.z * blockDim.x + threadIdx.x;
    #pragma unroll
    for (uint32_t m = 0; m < Rows; ++m) {
        const size_t head = static_cast<size_t>(row + m) * heads + h;
        for (uint32_t d = threadIdx.x; d < k; d += blockDim.x) {
            const size_t idx = head * (Absorb ? k + pe : k) + d;
            x[m][d] = row + m >= count ? 0.0f :
                (Absorb || in_bf16 ? in_bf16[idx].to_float() : latent[idx]);
        }
        if constexpr (Absorb) {
            if (blockIdx.z == 0u && row + m < count) {
                for (uint32_t d = threadIdx.x; d < pe; d += blockDim.x) {
                    const bf16_t rope = in_bf16[head * (k + pe) + k + d];
                    const size_t idx = head * (n + pe) + n + d;
                    if (query) query[idx] = rope.to_float();
                    if (out_bf16) out_bf16[idx] = rope;
                }
            }
        }
    }
    __syncthreads();
    if (col >= n) return;
    const bf16_t* w = weights + static_cast<size_t>(h) * k * n + col;
    float acc[Rows]{};
    #pragma unroll 8
    for (uint32_t d = 0; d < k; ++d) {
        const float val = w[d * n].to_float();
        #pragma unroll
        for (uint32_t m = 0; m < Rows; ++m) acc[m] += x[m][d] * val;
    }
    #pragma unroll
    for (uint32_t m = 0; m < Rows; ++m) {
        if (row + m >= count) continue;
        const size_t head = static_cast<size_t>(row + m) * heads + h;
        if constexpr (Absorb) {
            const size_t idx = head * (n + pe) + col;
            if (query) query[idx] = acc[m];
            if (out_bf16) out_bf16[idx] = bf16_t::from_float(acc[m]);
        } else {
            const size_t idx = head * n + col;
            const float sigmoid = 1.0f / (1.0f + expf(-gates[idx].to_float()));
            const bf16_t gated = bf16_t::from_float(acc[m] * sigmoid);
            if (out_bf16) out_bf16[idx] = gated;
            if (out_fp8) sm121::warp_store_bf16_mxfp8_rm(
                gated, out_fp8, out_sc, row + m, h * n + col, heads * n);
        }
    }
}

template <bool Absorb>
static cudaError_t launch_owner_mla_projection(
    const bf16_t* in_bf16, const float* latent, const bf16_t* weights, const bf16_t* gates,
    float* query, bf16_t* out_bf16, fp8_e4m3_t* out_fp8, ue8m0_t* out_sc,
    uint32_t count, uint32_t heads, uint32_t k, uint32_t n,
    uint32_t pe, cudaStream_t stream)
{
    if (!count) return cudaSuccess;
    if (!heads || !weights || !k || !n || k > (Absorb ? 256u : S16_K31_KV_LORA_RANK))
        return cudaErrorInvalidValue;
    if constexpr (Absorb) {
        if (!in_bf16 || (!query && !out_bf16)) return cudaErrorInvalidValue;
    } else {
        if ((!in_bf16 && !latent) || !gates || (!out_bf16 && !out_fp8) ||
            (!!out_fp8 != !!out_sc) || (out_fp8 && (n & 31u))) return cudaErrorInvalidValue;
    }
    const uint32_t threads = count > 32u ? 128u : (Absorb ? 64u : 32u);
    const uint32_t cols = (n + threads - 1u) / threads;
    if (count <= 2u) {
        const dim3 grid(heads, count, cols);
        S16_LAUNCH_KERNEL((s16_owner_mla_projection_kernel<Absorb, 1u>), grid, threads, 0u, stream,
                          in_bf16, latent, weights, gates, query, out_bf16, out_fp8, out_sc,
                          count, heads, k, n, pe);
    } else if (count <= 32u && heads * cols * ((count + 3u) / 4u) < 2u * sm121::kNumSms) {
        // Split independent query rows when the four-row grid is thin.
        const dim3 grid(heads, (count + 1u) / 2u, cols);
        S16_LAUNCH_KERNEL((s16_owner_mla_projection_kernel<Absorb, 2u>), grid, threads, 0u, stream,
                          in_bf16, latent, weights, gates, query, out_bf16, out_fp8, out_sc,
                          count, heads, k, n, pe);
    } else {
        const dim3 grid(heads, (count + 3u) / 4u, cols);
        S16_LAUNCH_KERNEL((s16_owner_mla_projection_kernel<Absorb, 4u>), grid, threads, 0u, stream,
                          in_bf16, latent, weights, gates, query, out_bf16, out_fp8, out_sc,
                          count, heads, k, n, pe);
    }
    return cudaGetLastError();
}

cudaError_t launch_owner_mla_absorb(
    const bf16_t* q, const bf16_t* wkc, float* query, uint32_t count, uint32_t heads,
    uint32_t nope, uint32_t pe, uint32_t rank, cudaStream_t stream, bf16_t* out_bf16)
{
    return launch_owner_mla_projection<true>(
        q, nullptr, wkc, nullptr, query, out_bf16, nullptr, nullptr,
        count, heads, nope, rank, pe, stream);
}

cudaError_t launch_owner_mla_project(
    const float* latent, const bf16_t* wvc_t, const bf16_t* gates, bf16_t* output,
    uint32_t count, uint32_t heads, uint32_t rank, uint32_t v_dim, cudaStream_t stream,
    const bf16_t* in_bf16, fp8_e4m3_t* out_fp8, ue8m0_t* out_sc)
{
    return launch_owner_mla_projection<false>(
        in_bf16, latent, wvc_t, gates, nullptr, output, out_fp8, out_sc,
        count, heads, rank, v_dim, 0u, stream);
}

// OwnerCache shares a single physical KV list across the eight callers.
// A group of four warps owns 16 heads. Each warp keeps one 128-channel
// scale block of Q and the corresponding output fragment in registers.
struct alignas(16) OwnerMlaPartial {
    float value[512];
    float maximum, sum;
};

static constexpr uint32_t kOwnerDecodeRows = 32u;
static constexpr uint32_t kOwnerDecodeSplits = 8u;

// Finite BF16 queries supply exact MMA operands. Only a full precision
// query needs the second BF16 term for each latent and PE fragment.
template <uint32_t Heads, typename Wire>
struct OwnerMlaQuery {
    uint4 pe[Heads / 4][32];
};
template <uint32_t Heads>
struct OwnerMlaQuery<Heads, float> {
    uint4 pe[Heads / 4][32];
    uint4 residual[Heads / 4][9][32];
};

template <uint32_t Heads, typename Wire>
struct OwnerMlaTile {
    uint4 kv[16][72];                     // 576 unscaled BF16 channels
    union {
        float4 dot[Heads / 16][4][2][32]; // per-block QK, two n8 fragments
        float2 single[256];
        uint4 raw[16][41];                // next tile of 656-byte entries
    };
    float scale[4][16];
    int32_t index[S16_K31_DSA_INDEX_TOPK];
    OwnerMlaQuery<Heads, Wire> q;
};
static_assert(sizeof(OwnerMlaTile<48, float>) <= sm121::kMaxOptInSmemBytes);
static_assert(sizeof(OwnerMlaTile<48, bf16_t>) == 45312u);
static_assert(sizeof(OwnerMlaTile<16, bf16_t>) == 39424u);

__device__ __forceinline__ uint32_t owner_mla_head(
    uint32_t h, uint32_t row, uint32_t rows, uint32_t local_heads)
{
    return ((h / local_heads) * rows + row) * local_heads + h % local_heads;
}

__device__ __forceinline__ uint32_t owner_bf16_pair(float x, float y)
{
#ifdef __CUDA_ARCH__
    uint32_t packed;
    asm("cvt.rn.bf16x2.f32 %0, %1, %2;" : "=r"(packed) : "f"(y), "f"(x));
    return packed;
#else
    return bf16_t::from_float(x).bits | (uint32_t(bf16_t::from_float(y).bits) << 16u);
#endif
}

// P*scale always requires both BF16 terms, including on the BF16 wire.
__device__ __forceinline__ uint32_t owner_split_pair(float x, float y, uint32_t& low)
{
    const uint32_t hi = owner_bf16_pair(x, y);
    low = owner_bf16_pair(x - __uint_as_float(hi << 16u), y - __uint_as_float(hi & 0xffff0000u));
    return hi;
}

__device__ __forceinline__ uint32_t owner_widen_e4m3(uint16_t pair)
{
#ifdef __CUDA_ARCH__
    const __half2 halves = __nv_cvt_fp8x2_to_halfraw2(pair, __NV_E4M3);
    const float2 f = __half22float2(halves);
    return __byte_perm(__float_as_uint(f.x), __float_as_uint(f.y), 0x7632u);
#else
    return owner_bf16_pair(sm121::dev_fp8_from_bits(pair & 255u).to_float(),
                           sm121::dev_fp8_from_bits(pair >> 8u).to_float());
#endif
}

// Each 16-byte vector is XOR-swizzled by key for conflict-free 8x8 loads.
// The same data supplies K^T in QK and V (transposed load) in PV.
template <bool Transpose>
__device__ __forceinline__ uint4 owner_load_kv(const uint4* src)
{
    uint4 b{};
#ifdef __CUDA_ARCH__
    const uint32_t addr = static_cast<uint32_t>(__cvta_generic_to_shared(src));
    if constexpr (Transpose) {
        asm("ldmatrix.sync.aligned.m8n8.x4.trans.shared.b16 {%0,%1,%2,%3}, [%4];"
            : "=r"(b.x), "=r"(b.y), "=r"(b.z), "=r"(b.w) : "r"(addr) : "memory");
    } else {
        asm("ldmatrix.sync.aligned.m8n8.x4.shared.b16 {%0,%1,%2,%3}, [%4];"
            : "=r"(b.x), "=r"(b.y), "=r"(b.z), "=r"(b.w) : "r"(addr) : "memory");
    }
#else
    (void)src;
#endif
    return b;
}

__device__ __forceinline__ void owner_mma(float4& d, uint4 a, uint32_t b0, uint32_t b1)
{
    sm121::mma_m16n8k16_bf16(d.x, d.y, d.z, d.w, a.x, a.y, a.z, a.w, b0, b1);
}

// Prefetch into the score buffer while tensor cores consume the current V.
// Copy each 656-byte entry in 41 vectors, including scales and PE.
// A zero-size source fills a masked key with zero without reading the pool.
template <uint32_t Heads, typename Wire>
__device__ __forceinline__ void owner_prefetch(
    OwnerMlaTile<Heads, Wire>& sm, const MlaFp8TokenEntry* pool, uint32_t base)
{
#ifdef __CUDA_ARCH__
    // Rematerialize the copy index here. Keeping the prefetch addresses
    // live across both MMA loops spills at 384 threads per CTA.
    uint32_t tid;
    asm volatile("mov.u32 %0, %%tid.x;" : "=r"(tid));
#else
    const uint32_t tid = threadIdx.x;
#endif
    #pragma unroll
    for (uint32_t i = tid; i < 16u * 41u; i += Heads * 8u) {
        const uint32_t n = i / 41u;
        const int32_t pos = sm.index[base + n];
        const uint4* src = reinterpret_cast<const uint4*>(pool + max(pos, 0)) + i % 41u;
        uint4* dst = &sm.raw[n][i % 41u];
#ifdef __CUDA_ARCH__
        asm volatile("cp.async.cg.shared.global [%0], [%1], 16, %2;"
                     :: "r"(static_cast<uint32_t>(__cvta_generic_to_shared(dst))),
                        "l"(src), "r"(pos >= 0 ? 16 : 0) : "memory");
#else
        *dst = pos >= 0 ? *src : uint4{};
#endif
    }
}

template <uint32_t Heads, typename Wire>
__device__ __forceinline__ void owner_stage_kv(OwnerMlaTile<Heads, Wire>& sm)
{
    const uint32_t tid = threadIdx.x;
    #pragma unroll
    for (uint32_t i = tid; i < 16u * 64u; i += Heads * 8u) {
        const uint32_t n = i >> 6u;
        const uint32_t col = i & 63u;
        const uint2 x = reinterpret_cast<const uint2*>(sm.raw[n])[col];
        sm.kv[n][col ^ (n & 7u)] =
            make_uint4(owner_widen_e4m3(x.x), owner_widen_e4m3(x.x >> 16u),
                       owner_widen_e4m3(x.y), owner_widen_e4m3(x.y >> 16u));
    }
    if (tid < 128u) {
        const uint32_t n = tid >> 3u;
        const uint32_t col = tid & 7u;
        sm.kv[n][64u + (col ^ (n & 7u))] = sm.raw[n][33u + col];
        if constexpr (Heads == 16u) {
            // No fifth warp to load scales for the local six-head tile.
            if (tid < 64u) {
                const uint32_t k = tid >> 2u;
                sm.scale[tid & 3u][k] = reinterpret_cast<const float*>(&sm.raw[k][32])[tid & 3u];
            }
        }
    } else if (tid < 192u) {
        const uint32_t n = (tid - 128u) >> 2u;
        const uint32_t b = tid & 3u;
        sm.scale[b][n] = reinterpret_cast<const float*>(&sm.raw[n][32])[b];
    }
}

// A four-lane group owns one head and four keys per lane. Update the
// online normalizer in FP32 before folding the per-key V scales into P.
__device__ __forceinline__ float owner_softmax(
    float& a, float& b, float& c, float& d, float& maximum, float& sum)
{
    float next = fmaxf(fmaxf(a, b), fmaxf(c, d));
    next = fmaxf(next, __shfl_xor_sync(0xffffffffu, next, 1));
    next = fmaxf(next, __shfl_xor_sync(0xffffffffu, next, 2));
    next = fmaxf(next, maximum);
    const float rescale = expf(maximum - next);
    maximum = next;
    a = expf(a - next);
    b = expf(b - next);
    c = expf(c - next);
    d = expf(d - next);
    float subtotal = (a + b) + (c + d);
    subtotal += __shfl_xor_sync(0xffffffffu, subtotal, 1);
    subtotal += __shfl_xor_sync(0xffffffffu, subtotal, 2);
    sum = sum * rescale + subtotal;
    return rescale;
}

__device__ __forceinline__ uint32_t owner_load_query(const float* src, uint32_t& low)
{
    const float2 v = *reinterpret_cast<const float2*>(src);
    return owner_split_pair(v.x, v.y, low);
}

__device__ __forceinline__ uint32_t owner_load_query(const bf16_t* src)
{
    return *reinterpret_cast<const uint32_t*>(src);
}

template <typename Out>
__device__ __forceinline__ void owner_store_pair(Out* dst, float2 value)
{
    if constexpr (std::is_same_v<Out, float>) {
        *reinterpret_cast<float2*>(dst) = value;
    } else {
        *reinterpret_cast<uint32_t*>(dst) = bf16_t::from_float(value.x).bits |
            (uint32_t{bf16_t::from_float(value.y).bits} << 16u);
    }
}

template <typename Out>
__device__ __forceinline__ Out* owner_output(
    Out* output, uint32_t head, OwnerMlaPartial* partial, size_t slot)
{
    if constexpr (std::is_same_v<Out, float>) {
        if (partial) return partial[slot].value;
    }
    return output + head * 512u;
}

template <uint32_t Heads, typename Wire, typename Out>
__global__
#ifdef __CUDACC__
__launch_bounds__(Heads * 8u)
#endif
void s16_owner_shared_mla_kernel(
    const Wire* __restrict__ queries, const MlaFp8TokenEntry* __restrict__ pool,
    const int32_t* __restrict__ indices, Out* __restrict__ output,
    OwnerMlaPartial* __restrict__ partial, uint32_t rows, uint32_t topk, float scale)
{
    static_assert(Heads == 16u || Heads == 32u || Heads == 48u);
    // One MMA group services the six local heads for prefill and replica decode.
    // Mask stores for the unused lanes without diverging at CTA barriers.
    constexpr bool local = Heads == 16u;
    constexpr uint32_t live_heads = local ? 6u : Heads;
    static_assert(sizeof(MlaFp8TokenEntry) == 41u * sizeof(uint4));
    // With row in grid.y even 65535 rows * 48 heads * 576 fits in uint32_t.
    constexpr uint32_t local_heads = local ? live_heads : Heads / 8u;
    S16_EXTERN_SHARED_BYTES(raw_tile);
    auto& sm = *reinterpret_cast<OwnerMlaTile<Heads, Wire>*>(raw_tile);
    // Schedule longer causal prefixes first. Each row keeps its original
    // interleaved splits and writes to its original output and merge slots.
    // rows is the way stride. gridDim.y is the local scratch tile.
    const uint32_t row = gridDim.y - 1u - blockIdx.y;
    const uint32_t split = blockIdx.x;
    const uint32_t splits = gridDim.x;
    const uint32_t tid = threadIdx.x;
    const uint32_t warp = tid >> 5u;
    const uint32_t lane = tid & 31u;
    const uint32_t group = warp >> 2u;
    const uint32_t block = warp & 3u;
    const uint32_t h = group * 16u + (lane >> 2u);
    const uint32_t t = (lane & 3u) * 2u;
    indices += static_cast<size_t>(row) * topk;
    // Only load the 16-key stripes this CTA consumes. Split zero alone
    // checks for the single-key fast path.
    const uint32_t first = split * 16u;
    for (uint32_t i = first + (tid >> 4u) * splits * 16u + (tid & 15u);
         i < ((topk + 15u) & ~15u); i += Heads * 8u * splits)
        sm.index[i] = i < topk ? indices[i] : -1;
    __syncthreads();

    // A single key has probability one. Preserve the exact FP32 dequant
    // and bypass both tensor products. Empty splits only publish metadata.
    if (first >= topk || sm.index[first] < 0 || (split == 0u && sm.index[1] < 0)) {
        const bool single = split == 0u && sm.index[0] >= 0;
        if (partial && tid < Heads) {
            OwnerMlaPartial& dst = partial[(row * Heads + tid) * splits + split];
            dst.maximum = single ? 0.0f : -INFINITY;
            dst.sum = single ? 1.0f : 0.0f;
        }
        if (partial && !single) return;
        auto load_single = [&](uint32_t i) {
            float2 x{};
            if (single) {
                const MlaFp8TokenEntry& entry = pool[sm.index[0]];
                x = owner_dequant_pair(entry.c_kv + 2u * i);
                const float factor = entry.c_kv_scales[i / 64u];
                x.x *= factor;
                x.y *= factor;
            }
            sm.single[i] = x;
        };
        if (tid < 256u) load_single(tid);
        if constexpr (local) load_single(tid + 128u);
        __syncthreads();
        for (uint32_t i = tid; i < live_heads * 256u; i += Heads * 8u) {
            const uint32_t head = i / 256u;
            const size_t slot = row * Heads + head;
            auto* dst = owner_output(output, owner_mla_head(head, row, rows, local_heads),
                                     partial, slot * splits);
            owner_store_pair(dst + 2u * (i & 255u), sm.single[i & 255u]);
        }
        return;
    }

    owner_prefetch(sm, pool, first);
    const uint32_t head0 = owner_mla_head(local ? min(h, 5u) : h, row, rows, local_heads);
    const uint32_t head1 = local ? head0 : owner_mla_head(h + 8u, row, rows, local_heads);
    // MMA operand A packs rows g and g+8 at columns 2*t and 2*t+8.
    // The ninth k16 fragment is this warp's quarter of unscaled PE.
    uint4 q[9];
    #pragma unroll
    for (uint32_t k = 0; k < 9u; ++k) {
        const uint32_t d = (k == 8u ? 512u + block * 16u : block * 128u + k * 16u) + t;
        const auto* x = queries + head0 * 576u + d;
        const auto* y = queries + head1 * 576u + d;
        if constexpr (std::is_same_v<Wire, float>) {
            uint4 lo;
            q[k].x = owner_load_query(x, lo.x);
            q[k].y = owner_load_query(y, lo.y);
            q[k].z = owner_load_query(x + 8u, lo.z);
            q[k].w = owner_load_query(y + 8u, lo.w);
            sm.q.residual[warp][k][lane] = lo;
        } else {
            q[k] = make_uint4(owner_load_query(x), owner_load_query(y),
                              owner_load_query(x + 8u), owner_load_query(y + 8u));
        }
        if (k == 8u) sm.q.pe[warp][lane] = q[k];
    }

    float4 acc[16]{};
    float m0 = -INFINITY, m1 = -INFINITY, sum0 = 0.0f, sum1 = 0.0f;
    const uint32_t key = lane & 15u;
    const uint32_t swizzle = (lane >> 4u) ^ (key & 7u);
    for (uint32_t base = first; base < topk && sm.index[base] >= 0; base += splits * 16u) {
#ifdef __CUDA_ARCH__
        asm volatile("cp.async.wait_all;" ::: "memory");
#endif
        // Wait for both the global copies and all readers of the prior V.
        __syncthreads();
        owner_stage_kv(sm);
        __syncthreads();

        float4 score[2]{};
        #pragma unroll
        for (uint32_t k = 0; k < 8u; ++k) {
            const uint4 kv = owner_load_kv<false>(&sm.kv[key][(block * 16u + k * 2u) ^ swizzle]);
            owner_mma(score[0], q[k], kv.x, kv.z);
            owner_mma(score[1], q[k], kv.y, kv.w);
            if constexpr (std::is_same_v<Wire, float>) {
                const uint4 lo = sm.q.residual[warp][k][lane];
                owner_mma(score[0], lo, kv.x, kv.z);
                owner_mma(score[1], lo, kv.y, kv.w);
            }
        }
        const uint4 pe = owner_load_kv<false>(&sm.kv[key][(64u + block * 2u) ^ swizzle]);
        #pragma unroll
        for (uint32_t j = 0; j < 2u; ++j) {
            const uint32_t n = 8u * j + t;
            const float sx = sm.scale[block][n], sy = sm.scale[block][n + 1u];
            float4 s = score[j];
            s.x *= sx; s.y *= sy; s.z *= sx; s.w *= sy;
            // PE is already BF16 and must never receive the latent scale.
            owner_mma(s, sm.q.pe[warp][lane], j ? pe.y : pe.x, j ? pe.w : pe.z);
            if constexpr (std::is_same_v<Wire, float>)
                owner_mma(s, sm.q.residual[warp][8][lane], j ? pe.y : pe.x, j ? pe.w : pe.z);
            sm.dot[group][block][j][lane] = s;
        }
        __syncthreads();

        #pragma unroll
        for (uint32_t j = 0; j < 2u; ++j) {
            // Identical block order gives the four V warps the same softmax.
            float4 s = sm.dot[group][0][j][lane];
            #pragma unroll
            for (uint32_t b = 1; b < 4u; ++b) {
                const float4 p = sm.dot[group][b][j][lane];
                s.x += p.x; s.y += p.y; s.z += p.z; s.w += p.w;
            }
            const uint32_t n = base + 8u * j + t;
            const bool x = sm.index[n] >= 0, y = sm.index[n + 1u] >= 0;
            score[j] = make_float4(x ? s.x * scale : -INFINITY, y ? s.y * scale : -INFINITY,
                                   x ? s.z * scale : -INFINITY, y ? s.w * scale : -INFINITY);
        }
        const uint32_t next = base + splits * 16u;
        if (next < topk && sm.index[next] >= 0) {
            // All score readers must finish before raw aliases dot again.
            __syncthreads();
            owner_prefetch(sm, pool, next);
        }
        float4& a = score[0];
        float4& b = score[1];
        const float r0 = owner_softmax(a.x, a.y, b.x, b.y, m0, sum0);
        const float r1 = owner_softmax(a.z, a.w, b.z, b.w, m1, sum1);
        const float* s = sm.scale[block];
        uint4 p, lo;
        p.x = owner_split_pair(a.x * s[t], a.y * s[t + 1u], lo.x);
        p.y = owner_split_pair(a.z * s[t], a.w * s[t + 1u], lo.y);
        p.z = owner_split_pair(b.x * s[t + 8u], b.y * s[t + 9u], lo.z);
        p.w = owner_split_pair(b.z * s[t + 8u], b.w * s[t + 9u], lo.w);
        #pragma unroll
        for (uint32_t k = 0; k < 8u; ++k) {
            const uint4 kv = owner_load_kv<true>(&sm.kv[key][(block * 16u + k * 2u) ^ swizzle]);
            #pragma unroll
            for (uint32_t j = 0; j < 2u; ++j) {
                float4& v = acc[2u * k + j];
                v.x *= r0; v.y *= r0; v.z *= r1; v.w *= r1;
                owner_mma(v, p, j ? kv.z : kv.x, j ? kv.w : kv.y);
                owner_mma(v, lo, j ? kv.z : kv.x, j ? kv.w : kv.y);
            }
        }
    }

#ifdef __CUDA_ARCH__
    // Recompute output coordinates after the MMA loop. Keeping the head,
    // lane and row live across it spills registers at 384 threads per CTA.
    uint32_t out_tid, y_cta, tile_rows;
    asm volatile("mov.u32 %0, %%tid.x;" : "=r"(out_tid));
    asm volatile("mov.u32 %0, %%ctaid.y;" : "=r"(y_cta));
    asm volatile("mov.u32 %0, %%nctaid.y;" : "=r"(tile_rows));
    const uint32_t out_row = tile_rows - 1u - y_cta;
#else
    const uint32_t out_tid = tid, out_row = row;
#endif
    const uint32_t out_h = (out_tid >> 7u) * 16u + ((out_tid >> 2u) & 7u);
    const uint32_t out_block = (out_tid >> 5u) & 3u;
    const uint32_t out_t = (out_tid & 3u) * 2u;
    if (local && out_h >= live_heads) return;
    const uint32_t slot = (out_row * Heads + out_h) * splits + split;
    if (partial && out_block == 0u && out_t == 0u) {
        partial[slot].maximum = m0;
        partial[slot].sum = sum0;
        partial[slot + 8u * splits].maximum = m1;
        partial[slot + 8u * splits].sum = sum1;
    }
    const uint32_t dst0 = owner_mla_head(out_h, out_row, rows, local_heads);
    const uint32_t dst1 = local ? dst0 : owner_mla_head(out_h + 8u, out_row, rows, local_heads);
    auto* out0 = owner_output(output, dst0, partial, slot);
    auto* out1 = owner_output(output, dst1, partial, slot + 8u * splits);
    const float inv0 = partial ? 1.0f : 1.0f / sum0;
    const float inv1 = partial ? 1.0f : 1.0f / sum1;
    #pragma unroll
    for (uint32_t j = 0; j < 16u; ++j) {
        const uint32_t d = out_block * 128u + j * 8u + out_t;
        const float4 v = acc[j];
        owner_store_pair(out0 + d, make_float2(v.x * inv0, v.y * inv0));
        if (!local) owner_store_pair(out1 + d, make_float2(v.z * inv1, v.w * inv1));
    }
}

// Only short batches need a second launch. Merge unnormalized numerators
// and denominators at a common maximum. Empty splits have no value payload.
template <typename Wire>
__global__ void s16_owner_mla_merge_kernel(
    const OwnerMlaPartial* __restrict__ partial, Wire* __restrict__ output,
    uint32_t local_heads, uint32_t splits, uint32_t rows, uint32_t pitch)
{
    static_assert(sm121::kNumSms <= 64u);
    __shared__ float weight[sm121::kNumSms];
    const uint32_t h = blockIdx.x;
    const uint32_t row = blockIdx.y;
    const uint32_t tid = threadIdx.x;
    const OwnerMlaPartial* src = partial + (static_cast<size_t>(row) * pitch + h) * splits;
    if (tid < 32u) {
        const float m0 = tid < splits ? src[tid].maximum : -INFINITY;
        const float m1 = tid + 32u < splits ? src[tid + 32u].maximum : -INFINITY;
        const float m = sm121::warp_max_f32(fmaxf(m0, m1));
        const float f0 = m0 > -INFINITY ? expf(m0 - m) : 0.0f;
        const float f1 = m1 > -INFINITY ? expf(m1 - m) : 0.0f;
        const float z0 = tid < splits ? src[tid].sum * f0 : 0.0f;
        const float z1 = tid + 32u < splits ? src[tid + 32u].sum * f1 : 0.0f;
        const float sum = sm121::warp_sum_f32(z0 + z1);
        const float inv = sum > 0.0f ? 1.0f / sum : 0.0f;
        if (tid < splits) weight[tid] = f0 * inv;
        if (tid + 32u < splits) weight[tid + 32u] = f1 * inv;
    }
    __syncthreads();
    float2 value{};
    #pragma unroll 4
    for (uint32_t i = 0; i < splits; ++i) {
        const float w = weight[i];
        if (w == 0.0f) continue;
        const float2 x = reinterpret_cast<const float2*>(src[i].value)[tid];
        value.x += w * x.x;
        value.y += w * x.y;
    }
    const size_t head = owner_mla_head(h, row, rows, local_heads);
    owner_store_pair(output + head * 512u + tid * 2u, value);
}

size_t owner_mla_scratch_bytes() noexcept {
    // Unpacked prefills only split for rows < SM count. In that case
    // rows * ceil(SMs / rows) is strictly less than twice the SM count.
    static_assert(2u * sm121::kNumSms <= kOwnerDecodeRows * kOwnerDecodeSplits);
    return kOwnerDecodeRows * 48u * kOwnerDecodeSplits * sizeof(OwnerMlaPartial);
}

cudaError_t prepare_owner_mla() {
    cudaError_t err = cudaFuncSetAttribute(
        s16_owner_shared_mla_kernel<32u, float, float>,
        cudaFuncAttributeMaxDynamicSharedMemorySize,
        static_cast<int>(sizeof(OwnerMlaTile<32u, float>)));
    if (err != cudaSuccess) return err;
    err = cudaFuncSetAttribute(
        s16_owner_shared_mla_kernel<48u, float, float>,
        cudaFuncAttributeMaxDynamicSharedMemorySize,
        static_cast<int>(sizeof(OwnerMlaTile<48u, float>)));
    if (err != cudaSuccess) return err;
    err = cudaFuncSetAttribute(
        s16_owner_shared_mla_kernel<48u, bf16_t, float>,
        cudaFuncAttributeMaxDynamicSharedMemorySize,
        static_cast<int>(sizeof(OwnerMlaTile<48u, bf16_t>)));
    if (err != cudaSuccess) return err;
    err = cudaFuncSetAttribute(
        s16_owner_shared_mla_kernel<48u, bf16_t, bf16_t>,
        cudaFuncAttributeMaxDynamicSharedMemorySize,
        static_cast<int>(sizeof(OwnerMlaTile<48u, bf16_t>)));
    if (err != cudaSuccess) return err;
    err = cudaFuncSetAttribute(
        s16_owner_shared_mla_kernel<16u, bf16_t, bf16_t>,
        cudaFuncAttributeMaxDynamicSharedMemorySize,
        static_cast<int>(sizeof(OwnerMlaTile<16u, bf16_t>)));
    if (err != cudaSuccess) return err;
    err = cudaFuncSetAttribute(
        s16_owner_shared_mla_kernel<16u, bf16_t, float>,
        cudaFuncAttributeMaxDynamicSharedMemorySize,
        static_cast<int>(sizeof(OwnerMlaTile<16u, bf16_t>)));
    return err;
}

template <uint32_t Heads, typename Wire>
static cudaError_t launch_owner_shared_mla(
    const Wire* queries, const MlaFp8TokenEntry* pool, const int32_t* indices,
    Wire* output, uint32_t rows, uint32_t topk, float scale, cudaStream_t stream,
    bool packed_decode, OwnerMlaScratch scratch, uint32_t full_rows = 0u)
{
    constexpr size_t bytes = sizeof(OwnerMlaTile<Heads, Wire>);
    cudaError_t status = cudaSuccess;
    // Decode and tree verification must interleave tiles and merge partials
    // in the same FP32 order for every batch width.
    const uint32_t reduction_rows = std::max(full_rows, rows);
    const bool decode = packed_decode || reduction_rows <= kOwnerDecodeRows;
    const uint32_t tile = decode ? std::min(kOwnerDecodeRows, rows) : rows;
    const uint32_t split_limit = decode ? kOwnerDecodeSplits : 1u + (sm121::kNumSms - 1u) / reduction_rows;
    const uint32_t splits = std::min(split_limit, (topk + 15u) / 16u);
    const size_t need = splits > 1u ? size_t(tile) * Heads * splits * sizeof(OwnerMlaPartial) : 0u;

    // Only standalone eager calls can borrow a temporary. Never capture a
    // pointer whose lifetime ends at launcher return.
    struct Temporary {
        void* ptr = nullptr;
        cudaStream_t stream;
        ~Temporary() {
            if (!ptr) return;
#if defined(__CUDACC__) || defined(S16_DIRECT)
            (void)cudaStreamSynchronize(stream);
#endif
            (void)cudaFree(ptr);
        }
    } tmp{nullptr, stream};
    if (!scratch.data) {
#if defined(__CUDACC__) || defined(S16_DIRECT)
        cudaStreamCaptureStatus capture = cudaStreamCaptureStatusNone;
        status = cudaStreamIsCapturing(stream, &capture);
        if (status != cudaSuccess) return status;
        if (capture != cudaStreamCaptureStatusNone) return cudaErrorNotSupported;
#endif
        status = prepare_owner_mla();
        if (status != cudaSuccess) return status;
        if (need && (status = cudaMalloc(&tmp.ptr, need)) != cudaSuccess) return status;
        scratch = {tmp.ptr, need};
    }
    if (need > scratch.bytes) return cudaErrorInvalidValue;
    auto* partial = need ? static_cast<OwnerMlaPartial*>(scratch.data) : nullptr;
    constexpr uint32_t local_heads = Heads == 16u ? 6u : Heads / 8u;
    constexpr uint32_t live_heads = Heads == 16u ? 6u : Heads;
    // Reuse one 32-row partial buffer for packed decode. The way-major
    // stride remains the full batch, even for a one-row final tile.
    for (uint32_t base = 0; base < rows; base += tile) {
        const uint32_t count = std::min(rows - base, tile);
        const dim3 grid(splits, count);
        const size_t head = static_cast<size_t>(base) * local_heads;
        const auto* q = queries + head * 576u;
        const auto* ids = indices + static_cast<size_t>(base) * topk;
        auto* dst = output + head * 512u;
        if (partial) {
            S16_LAUNCH_KERNEL((s16_owner_shared_mla_kernel<Heads, Wire, float>), grid, Heads * 8u, bytes, stream,
                              q, pool, ids, nullptr, partial, rows, topk, scale);
        } else {
            S16_LAUNCH_KERNEL((s16_owner_shared_mla_kernel<Heads, Wire, Wire>), grid, Heads * 8u, bytes, stream,
                              q, pool, ids, dst, nullptr, rows, topk, scale);
        }
        status = cudaGetLastError();
        if (status != cudaSuccess) return status;
        if (partial) {
            const dim3 merge_grid(live_heads, count);
            S16_LAUNCH_KERNEL(s16_owner_mla_merge_kernel<Wire>, merge_grid, 256u, 0u, stream,
                              partial, dst, local_heads, splits, rows, Heads);
            status = cudaGetLastError();
            if (status != cudaSuccess) return status;
        }
    }
    return status;
}

/* Each warp takes every eighth key, including on short prompts. One CTA owns
 * all eight online softmax states for a head. Merge them before writing back,
 * without materializing [ways, rows, heads, splits, rank + 2] in device memory. */
template <uint32_t Rank>
__global__ void s16_owner_sparse_mla_splitk8_kernel(
    const float* __restrict__ joined_queries,
    const MlaFp8TokenEntry* __restrict__ pool,
    const int32_t* __restrict__ phys_topk,
    float* __restrict__ joined_outputs,
    uint32_t num_queries,
    uint32_t local_heads,
    uint32_t pe_dim,
    uint32_t index_topk,
    float scale)
{
    static_assert(Rank % 64u == 0u && kMlaSplitK == 8u);
    constexpr uint32_t pairs = Rank / 64u;
    __shared__ float2 partial[kMlaSplitK][Rank / 2u];
    __shared__ float maxima[kMlaSplitK];
    __shared__ float sums[kMlaSplitK];
    __shared__ float weights[kMlaSplitK];
    const uint32_t lane = threadIdx.x & 31u;
    const uint32_t warp = threadIdx.x >> 5u;
    const uint32_t q = blockIdx.y;
    const size_t head = (static_cast<size_t>(blockIdx.z) * num_queries + q) * local_heads + blockIdx.x;
    const float* x = joined_queries + head * (Rank + pe_dim);
    const int32_t* indices = phys_topk + static_cast<size_t>(q) * index_topk;
    float2 query[pairs];
    float2 acc[pairs];
    #pragma unroll
    for (uint32_t i = 0u; i < pairs; ++i) {
        const uint32_t c = i * 64u + lane * 2u;
        query[i] = make_float2(x[c], x[c + 1u]);
        acc[i] = make_float2(0.0f, 0.0f);
    }
    const float pe0 = lane < pe_dim ? x[Rank + lane] : 0.0f;
    const float pe1 = lane + 32u < pe_dim ? x[Rank + lane + 32u] : 0.0f;
    float m = -INFINITY, sum = 0.0f;
    for (uint32_t ki = warp; ki < index_topk; ki += kMlaSplitK) {
        const int32_t pos = indices[ki];
        if (pos < 0) break;
        const MlaFp8TokenEntry& entry = pool[pos];
        float2 value[pairs];
        float dot = 0.0f;
        #pragma unroll
        for (uint32_t i = 0u; i < pairs; ++i) {
            const float2 raw = owner_dequant_pair(&entry.c_kv[i * 64u + 2u * lane]);
            const float factor = entry.c_kv_scales[i >> 1u];
            value[i] = make_float2(raw.x * factor, raw.y * factor);
            dot += query[i].x * value[i].x;
            dot += query[i].y * value[i].y;
        }
        if (lane < pe_dim) dot += pe0 * entry.k_pe[lane].to_float();
        if (lane + 32u < pe_dim) dot += pe1 * entry.k_pe[lane + 32u].to_float();
        const float logit = sm121::warp_sum_f32(dot) * scale;
        const float next_m = fmaxf(m, logit);
        const float rescale = expf(m - next_m);
        const float prob = expf(logit - next_m);
        sum = sum * rescale + prob;
        m = next_m;
        #pragma unroll
        for (uint32_t i = 0u; i < pairs; ++i) {
            acc[i].x = acc[i].x * rescale + value[i].x * prob;
            acc[i].y = acc[i].y * rescale + value[i].y * prob;
        }
    }

    if (lane == 0u) {
        maxima[warp] = m;
        sums[warp] = sum;
    }
    #pragma unroll
    for (uint32_t i = 0u; i < pairs; ++i) partial[warp][i * 32u + lane] = acc[i];
    __syncthreads();
    if (warp == 0u) {
        const float local_max = lane < kMlaSplitK ? maxima[lane] : -INFINITY;
        const float global_max = sm121::warp_max_f32(local_max);
        const float factor = local_max > -INFINITY ? expf(local_max - global_max) : 0.0f;
        const float denom = sm121::warp_sum_f32(lane < kMlaSplitK ? sums[lane] * factor : 0.0f);
        if (lane < kMlaSplitK) weights[lane] = denom > 0.0f ? factor / denom : 0.0f;
    }
    __syncthreads();
    const uint32_t pair = threadIdx.x;
    if (pair < Rank / 2u) {
        float2 out = make_float2(0.0f, 0.0f);
        #pragma unroll
        for (uint32_t k = 0u; k < kMlaSplitK; ++k) {
            out.x += weights[k] * partial[k][pair].x;
            out.y += weights[k] * partial[k][pair].y;
        }
        joined_outputs[head * Rank + pair * 2u] = out.x;
        joined_outputs[head * Rank + pair * 2u + 1u] = out.y;
    }
}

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

// The first word is the exact packet length. A 16-byte header keeps the
// packed KV entries aligned after rows of 2048 uint16_t remapped indices.
// Assign IDs once per physical slot, including when several slots share a
// prefix. The numbering can vary, but key order within each row cannot.
__global__ void s16_mla_unique_slots_kernel(
    const int32_t* indices, uint32_t n, uint32_t* map, uint32_t slots,
    uint32_t* unique, uint32_t* count, uint32_t capacity)
{
    const uint32_t i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i >= n || indices[i] < 0) return;
    const uint32_t slot = indices[i];
    if (slot >= slots) {
#ifdef __CUDA_ARCH__
        atomicMax(count, capacity + 1u);
#else
        *count = capacity + 1u;
#endif
        return;
    }
#ifdef __CUDA_ARCH__
    if (atomicCAS(map + slot, 0u, UINT32_MAX)) return;
#else
    if (map[slot]) return;
#endif
    const uint32_t id = atomicAdd(count, 1u);
    if (id < capacity) unique[id] = slot;
#ifdef __CUDA_ARCH__
    atomicExch(map + slot, id + 1u);
#else
    map[slot] = id + 1u;
#endif
}

__global__ void s16_mla_pack_packet_kernel(
    const int32_t* indices, uint32_t n, const uint32_t* map,
    const uint32_t* unique, const uint32_t* count, uint32_t capacity,
    const MlaFp8TokenEntry* pool, uint8_t* packet)
{
    const uint32_t i = blockIdx.x * blockDim.x + threadIdx.x;
    const uint32_t size = *count;
    const uint32_t start = 16u + n * sizeof(uint16_t);
    if (!i) {
        *reinterpret_cast<uint4*>(packet) = make_uint4(
            size > capacity ? 0u : start + size * sizeof(MlaFp8TokenEntry), 0u, 0u, 0u);
    }
    if (size > capacity) return;
    if (i < n) {
        const int32_t k = indices[i];
        reinterpret_cast<uint16_t*>(packet + 16u)[i] = k < 0 ? UINT16_MAX : map[k] - 1u;
    }
    for (uint32_t j = i; j < size * 41u; j += gridDim.x * blockDim.x) {
        const auto* src = reinterpret_cast<const uint4*>(pool + unique[j / 41u]);
        reinterpret_cast<uint4*>(packet + start)[j] = src[j % 41u];
    }
}

cudaError_t launch_mla_pack_packet(
    const MlaFp8TokenEntry* pool, const int32_t* indices, uint32_t rows,
    uint32_t slots, uint32_t capacity, uint32_t* scratch, uint8_t* packet, cudaStream_t stream)
{
    if (!pool || !indices || !scratch || !packet || !rows || rows > UINT16_MAX ||
        !slots || !capacity || capacity > UINT16_MAX) return cudaErrorInvalidValue;
    auto* count = scratch + slots;
    auto* unique = count + 1;
    const auto clear = cudaMemsetAsync(scratch, 0, (slots + 1u) * sizeof(uint32_t), stream);
    if (clear != cudaSuccess) return clear;
    const uint32_t n = rows * S16_K31_DSA_INDEX_TOPK;
    S16_LAUNCH_KERNEL(s16_mla_unique_slots_kernel, n / 256u, 256u, 0u, stream,
                      indices, n, scratch, slots, unique, count, capacity);
    const auto status = cudaGetLastError();
    if (status != cudaSuccess) return status;
    S16_LAUNCH_KERNEL(s16_mla_pack_packet_kernel, n / 256u, 256u, 0u, stream,
                      indices, n, scratch, unique, count, capacity, pool, packet);
    return cudaGetLastError();
}

// Copy only live entries into device-cacheable scratch. Leave the original
// physical top-k matrix intact for short rows on the next MLA layer.
__global__ void s16_mla_unpack_packet_kernel(
    const uint8_t* packet, uint32_t n, int32_t* indices, MlaFp8TokenEntry* pool)
{
    const uint32_t i = blockIdx.x * blockDim.x + threadIdx.x;
    const uint32_t start = 16u + n * sizeof(uint16_t);
    const uint32_t bytes = *reinterpret_cast<const uint32_t*>(packet);
    if (i < n) {
        const uint16_t id = reinterpret_cast<const uint16_t*>(packet + 16u)[i];
        indices[i] = id == UINT16_MAX ? -1 : int32_t(id);
    }
    for (uint32_t j = i; j < (bytes - start) / 16u; j += gridDim.x * blockDim.x)
        reinterpret_cast<uint4*>(pool)[j] = reinterpret_cast<const uint4*>(packet + start)[j];
}

cudaError_t launch_mla_local_prefill(
    const bf16_t* queries, const uint8_t* packet, int32_t* indices,
    MlaFp8TokenEntry* pool, bf16_t* output, uint32_t rows, cudaStream_t stream)
{
    if (!queries || !packet || !indices || !pool || !output || !rows || rows > UINT16_MAX)
        return cudaErrorInvalidValue;
    constexpr uint32_t topk = S16_K31_DSA_INDEX_TOPK;
    constexpr size_t bytes = sizeof(OwnerMlaTile<16u, bf16_t>);
#if defined(__CUDACC__) || defined(S16_DIRECT)
    const auto attrs = prepare_owner_mla();
    if (attrs != cudaSuccess) return attrs;
#endif
    const uint32_t n = rows * topk;
    S16_LAUNCH_KERNEL(s16_mla_unpack_packet_kernel, n / 256u, 256u, 0u, stream,
                      packet, n, indices, pool);
    const auto status = cudaGetLastError();
    if (status != cudaSuccess) return status;
    // Even a short final tile uses the unsplit full-prefill reduction order.
    const float scale = 1.0f / sqrtf(static_cast<float>(S16_K31_QK_HEAD_DIM));
    const dim3 grid(1u, rows);
    S16_LAUNCH_KERNEL((s16_owner_shared_mla_kernel<16u, bf16_t, bf16_t>), grid, 128u, bytes, stream,
                      queries, pool, indices, output, nullptr, rows, topk, scale);
    return cudaGetLastError();
}

template <uint32_t Heads>
static cudaError_t launch_sparse_mla_bf16(
    const bf16_t* queries, const MlaFp8TokenEntry* pool, const int32_t* indices,
    bf16_t* output, uint32_t rows, uint32_t topk, cudaStream_t stream, bool packed_decode,
    OwnerMlaScratch scratch, uint32_t full_rows = 0u)
{
    if (!rows) return cudaSuccess;
    if (!queries || !pool || !indices || !output || !topk || topk > S16_K31_DSA_INDEX_TOPK ||
        reinterpret_cast<uintptr_t>(pool) % alignof(uint4) ||
        reinterpret_cast<uintptr_t>(queries) % alignof(uint32_t) ||
        reinterpret_cast<uintptr_t>(output) % alignof(uint32_t)) return cudaErrorInvalidValue;
    const float scale = 1.0f / sqrtf(static_cast<float>(S16_K31_QK_HEAD_DIM));
    return launch_owner_shared_mla<Heads>(queries, pool, indices, output, rows, topk, scale, stream, packed_decode, scratch, full_rows);
}

cudaError_t launch_owner_sparse_mla_bf16(
    const bf16_t* queries, const MlaFp8TokenEntry* pool, const int32_t* indices,
    bf16_t* output, uint32_t rows, uint32_t topk, cudaStream_t stream, bool packed_decode,
    OwnerMlaScratch scratch, uint32_t full_rows)
{
    return launch_sparse_mla_bf16<48u>(queries, pool, indices, output, rows, topk, stream, packed_decode, scratch, full_rows);
}

cudaError_t launch_local_sparse_mla_bf16(
    const bf16_t* queries, const MlaFp8TokenEntry* pool, const int32_t* indices,
    bf16_t* output, uint32_t rows, uint32_t topk, cudaStream_t stream, bool packed_decode,
    OwnerMlaScratch scratch)
{
    return launch_sparse_mla_bf16<16u>(queries, pool, indices, output, rows, topk, stream, packed_decode, scratch);
}

cudaError_t launch_owner_sparse_mla(
    const float* d_joined_queries,
    const MlaFp8TokenEntry* d_mla_kv_pool,
    const int32_t* d_phys_topk,
    float* d_joined_outputs,
    uint32_t joined_ways,
    uint32_t num_queries,
    uint32_t local_heads,
    uint32_t kv_lora_rank,
    uint32_t qk_nope_dim,
    uint32_t qk_pe_dim,
    uint32_t index_topk,
    cudaStream_t stream, bool packed_decode,
    OwnerMlaScratch scratch)
{
    if (!num_queries) return cudaSuccess;
    if (!joined_ways || !local_heads) return cudaSuccess;
    if (qk_pe_dim > S16_K31_QK_ROPE_HEAD_DIM) return cudaErrorInvalidValue;
    const float scale = 1.0f / sqrtf(static_cast<float>(qk_nope_dim + qk_pe_dim));
    if (joined_ways == 8u && kv_lora_rank == 512u && qk_pe_dim == 64u &&
        index_topk && index_topk <= S16_K31_DSA_INDEX_TOPK &&
        reinterpret_cast<uintptr_t>(d_mla_kv_pool) % alignof(uint4) == 0u &&
        reinterpret_cast<uintptr_t>(d_joined_queries) % alignof(float2) == 0u &&
        reinterpret_cast<uintptr_t>(d_joined_outputs) % alignof(float2) == 0u) {
        if (local_heads == 4u)
            return launch_owner_shared_mla<32u>(d_joined_queries, d_mla_kv_pool, d_phys_topk,
                d_joined_outputs, num_queries, index_topk, scale, stream, packed_decode, scratch);
        if (local_heads == 6u)
            return launch_owner_shared_mla<48u>(d_joined_queries, d_mla_kv_pool, d_phys_topk,
                d_joined_outputs, num_queries, index_topk, scale, stream, packed_decode, scratch);
    }
    const dim3 grid(local_heads, num_queries, joined_ways);
    if (kv_lora_rank == S16_K31_KV_LORA_RANK) {
        S16_LAUNCH_KERNEL(
            s16_owner_sparse_mla_splitk8_kernel<S16_K31_KV_LORA_RANK>, grid, 256u, 0u, stream,
            d_joined_queries, d_mla_kv_pool, d_phys_topk, d_joined_outputs,
            num_queries, local_heads, qk_pe_dim, index_topk, scale);
    } else if (kv_lora_rank == 64u) {
        S16_LAUNCH_KERNEL(
            s16_owner_sparse_mla_splitk8_kernel<64u>, grid, 256u, 0u, stream,
            d_joined_queries, d_mla_kv_pool, d_phys_topk, d_joined_outputs,
            num_queries, local_heads, qk_pe_dim, index_topk, scale);
    } else {
        return cudaErrorInvalidValue;
    }
    return cudaGetLastError();
}

// Both launchers use the identical scorer. Small synthetic layouts retain
// in-CTA quantization if their top-k output cannot hold a full packed row.
static cudaError_t launch_dsa_scores(
    const bf16_t* queries, const bf16_t* weights, const DsaIndexKTokenEntry* keys,
    const uint32_t* pages, const int32_t* query_pos, DsaPagedBatch batch,
    float* scores, int32_t* topk, uint32_t rows, uint32_t stride,
    uint32_t heads, uint32_t dim, uint32_t k, cudaStream_t stream)
{
    const dim3 grid((stride + 63u) / 64u, rows, 1u);
    if (heads == S16_K31_DSA_INDEX_NUM_HEADS && dim == S16_K31_DSA_INDEX_HEAD_DIM &&
        k == S16_K31_DSA_INDEX_TOPK && reinterpret_cast<uintptr_t>(topk) % alignof(DsaPackedQuery) == 0u) {
        // An owner may receive only a few rows. Give each query head its
        // own warp on short grids, retaining the same per-head reduction.
        const uint32_t groups = rows <= 8u ? 8u : (rows < sm121::kNumSms ? 4u : 1u);
        const dim3 pack_grid(rows, groups);
        S16_LAUNCH_KERNEL(s16_dsa_pack_queries_kernel, pack_grid, groups == 8u ? 128u : 256u,
                          0u, stream, queries, weights, topk, batch);
        const cudaError_t err = cudaGetLastError();
        if (err != cudaSuccess) return err;
        if (dsa_q8_eligible(batch)) {
            const uint32_t strip = batch.q8_pages * 64u;
            const dim3 q8_grid((stride + strip - 1u) / strip, (rows + 7u) / 8u);
            S16_LAUNCH_KERNEL(s16_dsa_mqa_relu_scores_q8_m16n8k32_kernel, q8_grid, 256u, 0u, stream,
                              keys, pages, query_pos, scores, rows, stride, batch, topk);
            return cudaGetLastError();
        }
        S16_LAUNCH_KERNEL(
            s16_dsa_mqa_relu_scores_m16n8k32_kernel<true>, grid, 256u, 0u, stream,
            queries, weights, keys, pages, query_pos, scores, rows, stride, heads, dim, batch, topk);
    } else {
        S16_LAUNCH_KERNEL(
            s16_dsa_mqa_relu_scores_m16n8k32_kernel<false>, grid, 256u, 0u, stream,
            queries, weights, keys, pages, query_pos, scores, rows, stride, heads, dim, batch, nullptr);
    }
    return cudaGetLastError();
}

cudaError_t launch_dsa_topk2048(
    const float* scores, const int32_t* query_pos, int32_t* selected,
    uint32_t rows, uint32_t stride, uint32_t index_topk, const uint32_t* pages,
    DsaPagedBatch batch, cudaStream_t stream, uint32_t* radix11_scratch)
{
    if (!rows) return cudaSuccess;
    if (!radix11_scratch || index_topk != S16_K31_DSA_INDEX_TOPK || !stride) {
        S16_LAUNCH_KERNEL(s16_dsa_topk2048_radix_select_kernel, rows, 256u, 0u, stream,
                          scores, query_pos, selected, rows, stride, index_topk, pages, batch);
        return cudaGetLastError();
    }
    const DsaRadix11Params p{scores, query_pos, selected, pages, batch, radix11_scratch, stride};
    const dim3 stripes(dsa_radix11_stripes(stride), rows);
    // Fixed launch list. No device status reads or stream synchronization
    // between passes. Each query can terminate or compact independently.
    for (uint32_t shift : {21u, 10u, 0u}) {
        S16_LAUNCH_KERNEL(s16_dsa_topk2048_radix11_hist_kernel, stripes, 256u, 0u, stream, p, shift);
        if (const auto err = cudaGetLastError(); err != cudaSuccess) return err;
        S16_LAUNCH_KERNEL(s16_dsa_topk2048_radix11_pivot_kernel, rows, 256u, 0u, stream, p, shift);
        if (const auto err = cudaGetLastError(); err != cudaSuccess) return err;
    }
    S16_LAUNCH_KERNEL(s16_dsa_topk2048_radix11_count_kernel, stripes, 256u, 0u, stream, p);
    if (const auto err = cudaGetLastError(); err != cudaSuccess) return err;
    S16_LAUNCH_KERNEL(s16_dsa_topk2048_radix11_prefix_kernel, rows, 256u, 0u, stream, p);
    if (const auto err = cudaGetLastError(); err != cudaSuccess) return err;
    S16_LAUNCH_KERNEL(s16_dsa_topk2048_radix11_scatter_kernel, stripes, 256u, 0u, stream, p);
    if (const auto err = cudaGetLastError(); err != cudaSuccess) return err;
    S16_LAUNCH_KERNEL(s16_dsa_topk2048_radix11_compact_kernel, rows, 256u, 0u, stream, p);
    return cudaGetLastError();
}

cudaError_t launch_dsa_paged_batch(
    const bf16_t* d_q_idx_bf16,
    const bf16_t* d_w_raw_bf16,
    const DsaIndexKTokenEntry* d_index_k_pool,
    const uint32_t* d_slot_page_tables,
    DsaPagedBatch batch,
    float* d_scores_scratch,
    int32_t* d_phys_topk,
    uint32_t num_queries,
    uint32_t score_stride,
    uint32_t index_num_heads,
    uint32_t index_head_dim,
    uint32_t index_topk,
    cudaStream_t stream,
    uint32_t* radix11_scratch)
{
    if (num_queries == 0u) return cudaSuccess;
    const cudaError_t err = launch_dsa_scores(
        d_q_idx_bf16, d_w_raw_bf16, d_index_k_pool, d_slot_page_tables, nullptr, batch,
        d_scores_scratch, d_phys_topk, num_queries, score_stride,
        index_num_heads, index_head_dim, index_topk, stream);
    if (err != cudaSuccess) return err;
    return launch_dsa_topk2048(d_scores_scratch, nullptr, d_phys_topk,
        num_queries, score_stride, index_topk, d_slot_page_tables, batch, stream, radix11_scratch);
}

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
    cudaStream_t stream,
    uint32_t q8_pages)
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

    if (total_kv_len == 0u) return cudaSuccess; // cache write only

    /* Fast path: when causal context L <= index_topk (<= 2048), skip MQA scan! */
    if (total_kv_len <= index_topk) {
        S16_LAUNCH_KERNEL(
            s16_dsa_bypass_topk_kernel, num_queries, 256u, 0u, stream,
            d_query_abs_pos, d_out_topk_indices,
            num_queries, total_kv_len, index_topk);
        return cudaGetLastError();
    }

    DsaPagedBatch batch{};
    batch.q8_pages = q8_pages;
    const cudaError_t err = launch_dsa_scores(
        d_q_idx_bf16, d_w_raw_bf16, d_index_k_pool, d_page_table, d_query_abs_pos, batch,
        d_scores_scratch, d_out_topk_indices, num_queries, total_kv_len,
        index_num_heads, index_head_dim, index_topk, stream);
    if (err != cudaSuccess) return err;

    S16_LAUNCH_KERNEL(
        s16_dsa_topk2048_radix_select_kernel, num_queries, 256u, 0u, stream,
        d_scores_scratch, d_query_abs_pos, d_out_topk_indices,
        num_queries, total_kv_len, index_topk, nullptr, DsaPagedBatch{});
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
