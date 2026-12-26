#include "s16_gpu_engine.cuh"

#if S16_CUDA_DEVICE_COMPILATION

#include <algorithm>
#include <array>
#include <chrono>
#include <cmath>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <limits>
#include <memory>
#include <numeric>
#include <string>
#include <vector>

namespace s16::gpu_engine {

namespace {

using cuda_runtime::CoherentHostNumaDirectMrAllocator;
using cuda_runtime::DeviceWeightSlabAllocator;
using cuda_runtime::ElasticOwnerCacheVmmAllocator;
using cuda_runtime::S16CudaMultiStreamRuntime;

inline constexpr size_t kGpuAlignBytes = 256u;

constexpr size_t align_up_sz(size_t v, size_t a = kGpuAlignBytes) noexcept {
    return ((v + a - 1u) / a) * a;
}

struct SlabSubAllocator {
    uint8_t* base   = nullptr;
    size_t   cap    = 0u;
    size_t   cursor = 0u;

    void reset(void* ptr, size_t total_bytes) noexcept {
        base   = static_cast<uint8_t*>(ptr);
        cap    = total_bytes;
        cursor = 0u;
    }

    template <typename T>
    T* alloc(size_t count, size_t align = kGpuAlignBytes) noexcept {
        cursor = align_up_sz(cursor, std::max<size_t>(align, alignof(T)));
        const size_t bytes = count * sizeof(T);
        if (base != nullptr && cursor + bytes > cap) {
            return nullptr;
        }
        T* out = (base != nullptr) ? reinterpret_cast<T*>(base + cursor) : nullptr;
        cursor += bytes;
        return out;
    }
};

/* ============================================================================
 * 1. Auxiliary `sm_121a` Device Kernels (0-Byte Stack, <= 16 KiB SMEM, 0 Spills)
 * ============================================================================ */

/* Converts BF16 -> FP32 or FP32 -> BF16 across N elements */
__global__ void s16_cast_f32_to_bf16_kernel(
    const float* __restrict__ src,
    bf16_t* __restrict__ dst,
    size_t n)
{
    const size_t idx    = static_cast<size_t>(blockIdx.x) * blockDim.x + threadIdx.x;
    const size_t stride = static_cast<size_t>(gridDim.x) * blockDim.x;
    for (size_t i = idx; i < n; i += stride) {
        dst[i] = bf16_t::from_float(src[i]);
    }
}

__global__ void s16_cast_bf16_to_f32_kernel(
    const bf16_t* __restrict__ src,
    float* __restrict__ dst,
    size_t n)
{
    const size_t idx    = static_cast<size_t>(blockIdx.x) * blockDim.x + threadIdx.x;
    const size_t stride = static_cast<size_t>(gridDim.x) * blockDim.x;
    for (size_t i = idx; i < n; i += stride) {
        dst[i] = src[i].to_float();
    }
}

/* De-interleaves MLA kv_b_proj [H_loc, D_nope + D_v, R_kv] into contiguous
 * w_kc [H_loc, D_nope, R_kv] and w_vc [H_loc, D_v, R_kv] at load time */
__global__ void s16_deinterleave_mla_kv_b_kernel(
    const bf16_t* __restrict__ kv_b_src,
    bf16_t* __restrict__ out_w_kc,
    bf16_t* __restrict__ out_w_vc,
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
        bf16_t* dst_row = out_w_vc + (static_cast<size_t>(h) * v_head_dim + vr) * kv_lora_rank;
        for (uint32_t c = threadIdx.x; c < kv_lora_rank; c += blockDim.x) {
            dst_row[c] = src_row[c];
        }
    }
}

/* Builds 4-bit MXFP4 Cauchy-Schwarz Certified LM Head planes on GPU at startup (< 1 ms) */
__global__ void s16_build_certified_lmhead_4bit_kernel(
    const bf16_t* __restrict__ lm_head_bf16,
    mxfp4_e2m1x2_t* __restrict__ out_wt_packed,
    ue8m0_t* __restrict__ out_wt_scales_rm,
    float* __restrict__ out_w_tilde_l2_up,
    float* __restrict__ out_w_resid_l2_up,
    uint32_t vocab_local,
    uint32_t hidden_dim)
{
    __shared__ float sm_tilde_sq[8];
    __shared__ float sm_resid_sq[8];

    const uint32_t v = blockIdx.x;
    if (v >= vocab_local) return;

    const uint32_t tid      = threadIdx.x; /* 256 threads = 8 warps */
    const uint32_t warp_id  = tid >> 5u;
    const uint32_t lane     = tid & 31u;
    const uint32_t k_blocks = hidden_dim >> 5u;

    const bf16_t* row = lm_head_bf16 + static_cast<size_t>(v) * hidden_dim;
    mxfp4_e2m1x2_t* pk_row = out_wt_packed + static_cast<size_t>(v) * (hidden_dim >> 1u);
    ue8m0_t* sc_row = out_wt_scales_rm + static_cast<size_t>(v) * k_blocks;

    float tilde_sq = 0.0f;
    float resid_sq = 0.0f;

    /* Each warp quantizes 1 block of 32 elements per step */
    for (uint32_t b = warp_id; b < k_blocks; b += 8u) {
        const float w_val = row[b * 32u + lane].to_float();
        const float amax  = sm121::warp_amax_f32(w_val);
        const ue8m0_t sc  = ue8m0_t::from_amax_for_e2m1(amax);
        const float inv_s = sm121::ue8m0_inv_scale_f32(sc.bits);
        const uint8_t nib = mxfp4_e2m1x2_t::encode_e2m1_rne(w_val * inv_s);
        const uint8_t odd_nib = static_cast<uint8_t>(__shfl_xor_sync(0xFFFFFFFFu, static_cast<int>(nib), 1));
        if ((lane & 1u) == 0u) {
            pk_row[b * 16u + (lane >> 1u)] = mxfp4_e2m1x2_t(nib, odd_nib);
        }
        if (lane == 0u) {
            sc_row[b] = sc;
        }
        const float w_deq = mxfp4_e2m1x2_t::decode_nibble(nib) * sc.to_float();
        const float diff  = w_val - w_deq;
        tilde_sq += w_deq * w_deq;
        resid_sq += diff * diff;
    }

    tilde_sq = sm121::warp_sum_f32(tilde_sq);
    resid_sq = sm121::warp_sum_f32(resid_sq);
    if (lane == 0u) {
        sm_tilde_sq[warp_id] = tilde_sq;
        sm_resid_sq[warp_id] = resid_sq;
    }
    __syncthreads();

    if (warp_id == 0u) {
        float t_sum = (lane < 8u) ? sm_tilde_sq[lane] : 0.0f;
        float r_sum = (lane < 8u) ? sm_resid_sq[lane] : 0.0f;
        t_sum = sm121::warp_sum_f32(t_sum);
        r_sum = sm121::warp_sum_f32(r_sum);
        if (lane == 0u) {
            out_w_tilde_l2_up[v] = sqrtf(t_sum) * 1.0001f;
            out_w_resid_l2_up[v] = sqrtf(r_sum) * 1.0001f;
        }
    }
}

/* Vocab-parallel embedding lookup -> FP32 collective TX buffer + post-AR16 BF16 & visual scatter */
__global__ void s16_vocab_parallel_embed_f32_kernel(
    const WireRowMeta* __restrict__ rows,
    const bf16_t* __restrict__ embed_shard,
    float* __restrict__ out_f32,
    uint32_t num_rows,
    uint32_t hidden_size,
    uint32_t vocab_offset,
    uint32_t vocab_local)
{
    const uint32_t r = blockIdx.y;
    const uint32_t d = blockIdx.x * blockDim.x + threadIdx.x;
    if (r >= num_rows || d >= hidden_size) return;

    const int32_t tok = rows[r].token_id;
    float val = 0.0f;
    if (tok >= static_cast<int32_t>(vocab_offset) &&
        tok < static_cast<int32_t>(vocab_offset + vocab_local)) {
        const size_t loc_v = static_cast<size_t>(tok - static_cast<int32_t>(vocab_offset));
        val = embed_shard[loc_v * hidden_size + d].to_float();
    }
    out_f32[static_cast<size_t>(r) * hidden_size + d] = val;
}

__global__ void s16_embed_finalize_and_visual_scatter_kernel(
    const float* __restrict__ reduced_embed_f32,
    const bf16_t* __restrict__ override_visual_rows,
    const int32_t* __restrict__ row_visual_idx,
    bf16_t* __restrict__ out_embed_bf16,
    uint32_t num_rows,
    uint32_t hidden_size)
{
    const uint32_t r = blockIdx.y;
    const uint32_t d = blockIdx.x * blockDim.x + threadIdx.x;
    if (r >= num_rows || d >= hidden_size) return;

    const int32_t vidx = (row_visual_idx != nullptr) ? row_visual_idx[r] : -1;
    if (vidx >= 0 && override_visual_rows != nullptr) {
        out_embed_bf16[static_cast<size_t>(r) * hidden_size + d] =
            override_visual_rows[static_cast<size_t>(vidx) * hidden_size + d];
    } else {
        out_embed_bf16[static_cast<size_t>(r) * hidden_size + d] =
            bf16_t::from_float(reduced_embed_f32[static_cast<size_t>(r) * hidden_size + d]);
    }
}

/* Splits a fused row-major `[M, N_total]` FP32 or BF16 matrix into up to 6 sub-matrices */
struct FusedSplit6Desc {
    void*    dst[6]{};
    uint32_t cols[6]{};
    uint32_t col_offs[6]{};
    uint8_t  dst_is_f32[6]{};
    uint32_t num_outs  = 0u;
    uint32_t total_cols= 0u;
};

__global__ void s16_split_fused_f32_outputs_kernel(
    const float* __restrict__ src_f32,
    FusedSplit6Desc desc,
    uint32_t M)
{
    const uint32_t r = blockIdx.y;
    const uint32_t c = blockIdx.x * blockDim.x + threadIdx.x;
    if (r >= M || c >= desc.total_cols) return;

    const float v = src_f32[static_cast<size_t>(r) * desc.total_cols + c];
    bool done = false;
    #pragma unroll
    for (uint32_t i = 0u; i < 6u; ++i) {
        if (!done && i < desc.num_outs && c >= desc.col_offs[i] && c < desc.col_offs[i] + desc.cols[i]) {
            const uint32_t lc = c - desc.col_offs[i];
            const size_t idx  = static_cast<size_t>(r) * desc.cols[i] + lc;
            if (desc.dst_is_f32[i] != 0u) {
                static_cast<float*>(desc.dst[i])[idx] = v;
            } else {
                static_cast<bf16_t*>(desc.dst[i])[idx] = bf16_t::from_float(v);
            }
            done = true;
        }
    }
}

/* Transposes PAIR_AG16 gathered `[W, M, C_loc]` BF16 -> row-major `[M, W * C_loc]` BF16 */
__global__ void s16_transpose_ag16_bf16_kernel(
    const bf16_t* __restrict__ gathered_w_m_c,
    bf16_t* __restrict__ out_m_wc,
    uint32_t world_size,
    uint32_t M,
    uint32_t c_loc)
{
    const uint32_t r   = blockIdx.y;
    const uint32_t col = blockIdx.x * blockDim.x + threadIdx.x;
    const uint32_t tot = world_size * c_loc;
    if (r >= M || col >= tot) return;

    const uint32_t rk = col / c_loc;
    const uint32_t lc = col - rk * c_loc;
    out_m_wc[static_cast<size_t>(r) * tot + col] =
        gathered_w_m_c[(static_cast<size_t>(rk) * M + r) * c_loc + lc];
}

/* Transposes PAIR_AG16 gathered `[W, M, C_loc]` FP32 -> row-major `[M, W * C_loc]` FP32 */
__global__ void s16_transpose_ag16_f32_kernel(
    const float* __restrict__ gathered_w_m_c,
    float* __restrict__ out_m_wc,
    uint32_t world_size,
    uint32_t M,
    uint32_t c_loc)
{
    const uint32_t r   = blockIdx.y;
    const uint32_t col = blockIdx.x * blockDim.x + threadIdx.x;
    const uint32_t tot = world_size * c_loc;
    if (r >= M || col >= tot) return;

    const uint32_t rk = col / c_loc;
    const uint32_t lc = col - rk * c_loc;
    out_m_wc[static_cast<size_t>(r) * tot + col] =
        gathered_w_m_c[(static_cast<size_t>(rk) * M + r) * c_loc + lc];
}

/* Updates rolling 3-token KDA BF16 conv1d history `[3 (q,k,v), 3 (hist), P_loc]` after linear prefill */
__global__ void s16_kda_update_prefill_conv_hist_kernel(
    const bf16_t* __restrict__ q_raw,
    const bf16_t* __restrict__ k_raw,
    const bf16_t* __restrict__ v_raw,
    bf16_t* __restrict__ inout_conv_slot, /* [3, 3, P_loc] */
    uint32_t num_tokens,
    uint32_t proj_dim)
{
    const uint32_t c = blockIdx.x * blockDim.x + threadIdx.x;
    if (c >= proj_dim || num_tokens == 0u) return;

    const bf16_t* srcs[3] = {q_raw, k_raw, v_raw};
    #pragma unroll
    for (uint32_t ch = 0u; ch < 3u; ++ch) {
        bf16_t* hist = inout_conv_slot + static_cast<size_t>(ch) * 3u * proj_dim;
        bf16_t h0 = hist[0u * proj_dim + c];
        bf16_t h1 = hist[1u * proj_dim + c];
        bf16_t h2 = hist[2u * proj_dim + c];
        const uint32_t start = (num_tokens > 3u) ? (num_tokens - 3u) : 0u;
        for (uint32_t t = start; t < num_tokens; ++t) {
            h0 = h1;
            h1 = h2;
            h2 = srcs[ch][static_cast<size_t>(t) * proj_dim + c];
        }
        hist[0u * proj_dim + c] = h0;
        hist[1u * proj_dim + c] = h1;
        hist[2u * proj_dim + c] = h2;
    }
}

/* Packs tree-verify `(q_raw, k_raw, v_raw)` `[sl_rows, P_loc]` into `d_raw_qkv_bf16`
 * `[69, pool_rows, 3, P_loc]` for `launch_kda_delta_log_commit_69cta` */
__global__ void s16_kda_pack_verify_raw_qkv_kernel(
    const bf16_t* __restrict__ q_raw,
    const bf16_t* __restrict__ k_raw,
    const bf16_t* __restrict__ v_raw,
    bf16_t* __restrict__ dst_layer_pool, /* [pool_rows, 3, P_loc] */
    uint32_t base_row,
    uint32_t sl_rows,
    uint32_t proj_dim)
{
    const uint32_t r = blockIdx.y;
    const uint32_t c = blockIdx.x * blockDim.x + threadIdx.x;
    if (r >= sl_rows || c >= proj_dim) return;

    bf16_t* dst = dst_layer_pool + static_cast<size_t>(base_row + r) * 3u * proj_dim;
    dst[0u * proj_dim + c] = q_raw[static_cast<size_t>(r) * proj_dim + c];
    dst[1u * proj_dim + c] = k_raw[static_cast<size_t>(r) * proj_dim + c];
    dst[2u * proj_dim + c] = v_raw[static_cast<size_t>(r) * proj_dim + c];
}

/* Reconstructs verify-stage in-flight leaf KDA SSM state on GPU when `S16_PROBE_KDA_SSM_STATE`
 * (`token_pos == -2`) is requested by parity tests */
__global__ void s16_kda_reconstruct_leaf_ssm_probe_kernel(
    const float* __restrict__ committed_ssm,   /* [L_kda, max_slots, H_loc, D, D] */
    const bf16_t* __restrict__ delta_k_bf16,   /* [L_kda, pool_rows, H_loc, D] */
    const bf16_t* __restrict__ delta_v_bf16,
    const bf16_t* __restrict__ delta_g_bf16,
    const float* __restrict__ delta_beta_f32,  /* [L_kda, pool_rows, H_loc] */
    const uint16_t* __restrict__ path_nodes,   /* [tau] */
    float* __restrict__ out_leaf_ssm,          /* [L_kda, H_loc, D, D] */
    uint32_t slot,
    uint32_t base_row,
    uint32_t tau,
    uint32_t num_kda_layers,
    uint32_t max_slots,
    uint32_t pool_rows,
    uint32_t local_heads,
    uint32_t head_dim)
{
    __shared__ float sm_k[S16_K31_KDA_HEAD_DIM];
    __shared__ float sm_v[S16_K31_KDA_HEAD_DIM];
    __shared__ float sm_expg[S16_K31_KDA_HEAD_DIM];

    const uint32_t ko = blockIdx.x;
    const uint32_t h  = blockIdx.y;
    if (ko >= num_kda_layers || h >= local_heads) return;

    const uint32_t tid = threadIdx.x;
    const size_t hd2   = static_cast<size_t>(head_dim) * head_dim;
    const float* src_s =
        committed_ssm + ((static_cast<size_t>(ko) * max_slots + slot) * local_heads + h) * hd2;
    float* dst_s =
        out_leaf_ssm + (static_cast<size_t>(ko) * local_heads + h) * hd2;

    if (tid < head_dim) {
        for (uint32_t d = 0u; d < head_dim; ++d) {
            dst_s[static_cast<size_t>(tid) * head_dim + d] =
                src_s[static_cast<size_t>(tid) * head_dim + d];
        }
    }
    __syncthreads();

    for (uint32_t step = 0u; step < tau; ++step) {
        const size_t prow = static_cast<size_t>(base_row) + path_nodes[step];
        if (prow >= pool_rows) break;
        const size_t voff = ((static_cast<size_t>(ko) * pool_rows + prow) * local_heads + h) * head_dim;
        const size_t soff = (static_cast<size_t>(ko) * pool_rows + prow) * local_heads + h;
        if (tid < head_dim) {
            sm_k[tid]    = delta_k_bf16[voff + tid].to_float();
            sm_v[tid]    = delta_v_bf16[voff + tid].to_float();
            sm_expg[tid] = expf(delta_g_bf16[voff + tid].to_float());
        }
        const float bval = delta_beta_f32[soff];
        __syncthreads();

        if (tid < head_dim) {
            float* s_row = dst_s + static_cast<size_t>(tid) * head_dim;
            float pred = 0.0f;
            for (uint32_t d = 0u; d < head_dim; ++d) {
                const float st = s_row[d] * sm_expg[d];
                s_row[d] = st;
                pred += st * sm_k[d];
            }
            const float dv = bval * (sm_v[tid] - pred);
            for (uint32_t d = 0u; d < head_dim; ++d) {
                s_row[d] += dv * sm_k[d];
            }
        }
        __syncthreads();
    }
}

/* Row-wise BF16 RMSNorm (supports in-place `x_in == y_out` for `dspark` & `mm_post_norm`) */
__global__ void s16_rmsnorm_bf16_rows_kernel(
    const bf16_t* x_in,
    const bf16_t* __restrict__ weight,
    bf16_t* y_out,
    uint32_t num_rows,
    uint32_t dim,
    float eps)
{
    __shared__ float sm_wsq[8];
    __shared__ float sm_inv_rms;

    const uint32_t r = blockIdx.x;
    if (r >= num_rows) return;

    const uint32_t tid     = threadIdx.x; /* 256 threads = 8 warps */
    const uint32_t warp_id = tid >> 5u;
    const uint32_t lane    = tid & 31u;
    const bf16_t* row_in   = x_in + static_cast<size_t>(r) * dim;
    bf16_t* row_out        = y_out + static_cast<size_t>(r) * dim;

    float sq = 0.0f;
    for (uint32_t d = tid; d < dim; d += blockDim.x) {
        const float v = row_in[d].to_float();
        sq += v * v;
    }
    sq = sm121::warp_sum_f32(sq);
    if (lane == 0u) sm_wsq[warp_id] = sq;
    __syncthreads();

    if (warp_id == 0u) {
        float tot = (lane < 8u) ? sm_wsq[lane] : 0.0f;
        tot = sm121::warp_sum_f32(tot);
        if (lane == 0u) {
            sm_inv_rms = rsqrtf((tot / static_cast<float>(dim)) + eps);
        }
    }
    __syncthreads();

    const float inv = sm_inv_rms;
    for (uint32_t d = tid; d < dim; d += blockDim.x) {
        row_out[d] = bf16_t::from_float(row_in[d].to_float() * inv * weight[d].to_float());
    }
}

/* Builds exact causal / tree-ancestor physical KV slot list `[num_rows, index_topk]` when
 * `vis_len <= index_topk` (`<= 2048`), plus physical `write_kv_slots[num_rows]` */
__global__ void s16_build_mla_write_and_short_phys_topk_kernel(
    const WireRowMeta* __restrict__ rows,
    const uint32_t* __restrict__ slot_page_tables, /* [max_slots, max_pages_per_slot] */
    const uint32_t* __restrict__ slot_seq_lens,    /* [max_slots] */
    int32_t* __restrict__ out_write_kv_slots,      /* [num_rows] */
    int32_t* __restrict__ out_phys_topk,           /* [num_rows, index_topk] */
    uint32_t* __restrict__ out_row_need_long_dsa,  /* [num_rows] 1 if vis_len > index_topk */
    uint32_t num_rows,
    uint32_t max_pages_per_slot,
    uint32_t index_topk,
    bool is_contiguous_prefill)
{
    __shared__ uint32_t sm_anc_pos[32];
    __shared__ uint32_t sm_anc_cnt;
    __shared__ uint32_t sm_base_len;

    const uint32_t r = blockIdx.x;
    if (r >= num_rows) return;

    const uint32_t tid      = threadIdx.x;
    const WireRowMeta meta  = rows[r];
    const uint32_t sl       = static_cast<uint32_t>(meta.slot);
    const uint32_t my_pos   = static_cast<uint32_t>(meta.pos);
    const uint32_t* pt      = slot_page_tables + static_cast<size_t>(sl) * max_pages_per_slot;

    if (tid == 0u) {
        const uint32_t pid = pt[my_pos / kKvPageTokens];
        out_write_kv_slots[r] = static_cast<int32_t>(pid * kKvPageTokens + (my_pos % kKvPageTokens));

        if (is_contiguous_prefill || meta.parent_row < 0) {
            const uint32_t lim = is_contiguous_prefill ? my_pos : slot_seq_lens[sl];
            sm_base_len = lim;
            if (is_contiguous_prefill || my_pos >= lim) {
                sm_anc_pos[0] = my_pos;
                sm_anc_cnt    = 1u;
            } else {
                sm_anc_cnt = 0u;
            }
        } else {
            sm_base_len = slot_seq_lens[sl];
            uint32_t cnt = 0u;
            int32_t cur = static_cast<int32_t>(r);
            while (cur >= 0 && cnt < 32u) {
                sm_anc_pos[cnt++] = static_cast<uint32_t>(rows[cur].pos);
                cur = rows[cur].parent_row;
            }
            /* Reverse into ascending root -> node order */
            for (uint32_t i = 0u; i < (cnt >> 1u); ++i) {
                const uint32_t tmp = sm_anc_pos[i];
                sm_anc_pos[i] = sm_anc_pos[cnt - 1u - i];
                sm_anc_pos[cnt - 1u - i] = tmp;
            }
            sm_anc_cnt = cnt;
        }
        const uint32_t vis_total = sm_base_len + sm_anc_cnt;
        out_row_need_long_dsa[r] = (vis_total > index_topk) ? vis_total : 0u;
    }
    __syncthreads();

    const uint32_t base_len  = sm_base_len;
    const uint32_t anc_cnt   = sm_anc_cnt;
    const uint32_t vis_total = base_len + anc_cnt;
    if (vis_total > index_topk) return;

    int32_t* dst = out_phys_topk + static_cast<size_t>(r) * index_topk;
    for (uint32_t k = tid; k < index_topk; k += blockDim.x) {
        if (k < base_len) {
            const uint32_t pid = pt[k / kKvPageTokens];
            dst[k] = static_cast<int32_t>(pid * kKvPageTokens + (k % kKvPageTokens));
        } else if (k < vis_total) {
            const uint32_t lp  = sm_anc_pos[k - base_len];
            const uint32_t pid = pt[lp / kKvPageTokens];
            dst[k] = static_cast<int32_t>(pid * kKvPageTokens + (lp % kKvPageTokens));
        } else {
            dst[k] = -1;
        }
    }
}

/* Masks non-ancestor tree positions in DSA score buffer `[1, total_kv_len]` when `vis_len > index_topk`,
 * and maps selected logical `topk_indices` -> physical `mla_kv_pool` slot indices */
__global__ void s16_mask_tree_dsa_scores_kernel(
    const WireRowMeta* __restrict__ rows,
    float* __restrict__ scores_row,
    uint32_t row_idx,
    uint32_t base_len,
    uint32_t total_kv_len)
{
    __shared__ uint32_t sm_anc[32];
    __shared__ uint32_t sm_cnt;

    if (threadIdx.x == 0u) {
        uint32_t cnt = 0u;
        int32_t cur = static_cast<int32_t>(row_idx);
        while (cur >= 0 && cnt < 32u) {
            sm_anc[cnt++] = static_cast<uint32_t>(rows[cur].pos);
            cur = rows[cur].parent_row;
        }
        sm_cnt = cnt;
    }
    __syncthreads();

    for (uint32_t pos = base_len + threadIdx.x; pos < total_kv_len; pos += blockDim.x) {
        bool allowed = false;
        for (uint32_t i = 0u; i < sm_cnt; ++i) {
            if (sm_anc[i] == pos) {
                allowed = true;
                break;
            }
        }
        if (!allowed) {
            scores_row[pos] = -INFINITY;
        }
    }
}

__device__ __forceinline__ uint32_t s16_float_to_sortable_u32(float f) {
    const uint32_t u = __float_as_uint(f);
    return (u & 0x80000000u) ? (~u) : (u | 0x80000000u);
}

__global__ void s16_select_masked_dsa_topk_kernel(
    const float* __restrict__ q_scores,
    int32_t* __restrict__ dst,
    uint32_t total_kv_len,
    uint32_t index_topk)
{
    __shared__ kernels::DsaRadixTopKSmem smem;
    const uint32_t tid = threadIdx.x;

    if (total_kv_len <= index_topk) {
        for (uint32_t k = tid; k < index_topk; k += blockDim.x) {
            dst[k] = (k < total_kv_len && q_scores[k] > -INFINITY) ? static_cast<int32_t>(k) : -1;
        }
        return;
    }

    for (uint32_t b = tid; b < kernels::DsaRadixTopKSmem::kRadixBins; b += blockDim.x) {
        smem.hist[b]     = 0u;
        smem.sub_hist[b] = 0u;
    }
    __syncthreads();

    for (uint32_t s = tid; s < total_kv_len; s += blockDim.x) {
        const uint32_t key = s16_float_to_sortable_u32(q_scores[s]);
        atomicAdd(&smem.hist[key >> 21u], 1u);
    }
    __syncthreads();

    if (tid == 0u) {
        uint32_t acc = 0u;
        uint32_t pbin = 0u;
        for (int b = static_cast<int>(kernels::DsaRadixTopKSmem::kRadixBins) - 1; b >= 0; --b) {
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

    const uint32_t pbin = smem.pivot_bin;
    for (uint32_t s = tid; s < total_kv_len; s += blockDim.x) {
        const uint32_t key = s16_float_to_sortable_u32(q_scores[s]);
        if ((key >> 21u) == pbin) {
            atomicAdd(&smem.sub_hist[(key >> 10u) & 2047u], 1u);
        }
    }
    __syncthreads();

    if (tid == 0u) {
        uint32_t acc = smem.count_above;
        uint32_t sbin = 0u;
        for (int b = static_cast<int>(kernels::DsaRadixTopKSmem::kRadixBins) - 1; b >= 0; --b) {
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

    const uint32_t neg_inf_key  = s16_float_to_sortable_u32(-INFINITY);
    const uint32_t strict_floor = smem.pivot_key | 0x3FFu;
    const uint32_t tie_prefix   = smem.pivot_key >> 10u;

    for (uint32_t s = tid; s < total_kv_len; s += blockDim.x) {
        const uint32_t key = s16_float_to_sortable_u32(q_scores[s]);
        if (key > strict_floor && key > neg_inf_key) {
            const uint32_t pos = atomicAdd(&smem.out_cursor, 1u);
            if (pos < index_topk) {
                dst[pos] = static_cast<int32_t>(s);
            }
        }
    }
    __syncthreads();

    if (tid == 0u && smem.out_cursor < index_topk) {
        for (uint32_t s = 0u; s < total_kv_len && smem.out_cursor < index_topk; ++s) {
            const uint32_t key = s16_float_to_sortable_u32(q_scores[s]);
            if (key <= strict_floor && (key >> 10u) == tie_prefix && key > neg_inf_key) {
                dst[smem.out_cursor++] = static_cast<int32_t>(s);
            }
        }
        while (smem.out_cursor < index_topk) {
            dst[smem.out_cursor++] = -1;
        }
    }
}

__global__ void s16_mla_kv_rmsnorm_pack_656b_local_kernel(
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

    const int32_t dst_slot = (write_kv_slots != nullptr) ? write_kv_slots[q] : static_cast<int32_t>(q);
    if (dst_slot < 0) return;

    const uint32_t tid      = threadIdx.x;
    const uint32_t warp_id  = tid >> 5u;
    const uint32_t lane     = tid & 31u;
    const uint32_t kv_a_dim = kv_lora_rank + qk_pe_dim;
    const bf16_t* row_in    = kv_a_raw_bf16 + static_cast<size_t>(q) * kv_a_dim;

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

    for (uint32_t d = tid; d < kv_lora_rank; d += blockDim.x) {
        const uint32_t blk128 = d >> 7u;
        const uint32_t sub_w  = (d & 127u) >> 5u;
        const float c_val = row_in[d].to_float() * sm_inv_rms * kv_a_ln_weight[d].to_float();
        const float wmax  = sm121::warp_amax_f32(c_val);
        if (lane == 0u && blk128 < 4u) {
            sm_blk_amax[blk128][sub_w] = wmax;
        }
    }
    __syncthreads();

    if (tid < 4u) {
        const float bmax = fmaxf(fmaxf(sm_blk_amax[tid][0], sm_blk_amax[tid][1]),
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
    for (uint32_t d = tid; d < S16_K31_QK_ROPE_HEAD_DIM; d += blockDim.x) {
        entry.k_pe[d] = (d < qk_pe_dim) ? row_in[kv_lora_rank + d] : sm121::dev_bf16_from_bits(0u);
    }
}

__global__ void s16_remap_logical_topk_to_phys_kernel(
    const int32_t* __restrict__ logical_topk,
    const uint32_t* __restrict__ page_table,
    int32_t* __restrict__ out_phys_topk,
    uint32_t num_queries,
    uint32_t index_topk)
{
    __shared__ int32_t sm_lp[S16_K31_DSA_INDEX_TOPK];

    const uint32_t q = blockIdx.x;
    if (q >= num_queries || index_topk == 0u) return;

    const uint32_t tid = threadIdx.x;
    const int32_t* src = logical_topk + static_cast<size_t>(q) * index_topk;
    int32_t* dst       = out_phys_topk + static_cast<size_t>(q) * index_topk;

    if (index_topk <= S16_K31_DSA_INDEX_TOPK) {
        /* Sort logical Top-K positions in ascending order before Split-K MLA reduction
         * so Long-DSA attention is 100% bit-for-bit deterministic across warp schedules
         * and identical between W=1 greedy decode and W<=32 speculative tree verify! */
        uint32_t n_pow2 = 1u;
        while (n_pow2 < index_topk && n_pow2 < S16_K31_DSA_INDEX_TOPK) n_pow2 <<= 1u;

        for (uint32_t k = tid; k < n_pow2; k += blockDim.x) {
            const int32_t v = (k < index_topk) ? src[k] : -1;
            sm_lp[k] = (v >= 0) ? v : 0x7FFFFFFF;
        }
        __syncthreads();

        for (uint32_t size = 2u; size <= n_pow2; size <<= 1u) {
            for (uint32_t stride = (size >> 1u); stride > 0u; stride >>= 1u) {
                for (uint32_t i = tid; i < n_pow2; i += blockDim.x) {
                    const uint32_t ixj = i ^ stride;
                    if (ixj > i) {
                        const bool asc = ((i & size) == 0u);
                        const int32_t vi = sm_lp[i];
                        const int32_t vj = sm_lp[ixj];
                        if ((asc && vi > vj) || (!asc && vi < vj)) {
                            sm_lp[i]   = vj;
                            sm_lp[ixj] = vi;
                        }
                    }
                }
                __syncthreads();
            }
        }

        for (uint32_t k = tid; k < index_topk; k += blockDim.x) {
            const int32_t lp = sm_lp[k];
            int32_t phys = -1;
            if (lp >= 0 && lp < 0x7FFFFFFF) {
                const uint32_t ulp = static_cast<uint32_t>(lp);
                const uint32_t pid = page_table[ulp / kKvPageTokens];
                phys = static_cast<int32_t>(pid * kKvPageTokens + (ulp % kKvPageTokens));
            }
            dst[k] = phys;
        }
        return;
    }

    for (uint32_t k = tid; k < index_topk; k += blockDim.x) {
        const int32_t lp = src[k];
        int32_t phys = -1;
        if (lp >= 0) {
            const uint32_t ulp = static_cast<uint32_t>(lp);
            const uint32_t pid = page_table[ulp / kKvPageTokens];
            phys = static_cast<int32_t>(pid * kKvPageTokens + (ulp % kKvPageTokens));
        }
        dst[k] = phys;
    }
}

/* Matrix-absorbs local MLA heads `q_abs_local = [q_nope * W_kc | q_pe]` `[M, H_loc, Rkv + D_pe]`
 * directly into coherent HOST_NUMA TX buffer for 1-hop intra-switch OwnerCache gather! */
__global__ void s16_mla_absorb_local_queries_f32_kernel(
    const bf16_t* __restrict__ q_nope_pe_bf16, /* [M, H_loc, D_nope + D_pe] */
    const bf16_t* __restrict__ w_kc_bf16,      /* [H_loc, D_nope, R_kv] */
    float* __restrict__ out_q_abs_f32,         /* [M, H_loc, R_kv + D_pe] */
    uint32_t num_queries,
    uint32_t local_heads,
    uint32_t qk_nope_dim,
    uint32_t qk_pe_dim,
    uint32_t kv_lora_rank)
{
    __shared__ float sm_qnope[256];

    const uint32_t h = blockIdx.x;
    const uint32_t q = blockIdx.y;
    if (h >= local_heads || q >= num_queries) return;

    const uint32_t tid    = threadIdx.x;
    const uint32_t d_qk   = qk_nope_dim + qk_pe_dim;
    const uint32_t d_abs  = kv_lora_rank + qk_pe_dim;
    const bf16_t* q_head  = q_nope_pe_bf16 + (static_cast<size_t>(q) * local_heads + h) * d_qk;
    const bf16_t* w_kc_h  = w_kc_bf16 + static_cast<size_t>(h) * qk_nope_dim * kv_lora_rank;
    float* dst            = out_q_abs_f32 + (static_cast<size_t>(q) * local_heads + h) * d_abs;

    for (uint32_t d = tid; d < qk_nope_dim && d < 256u; d += blockDim.x) {
        sm_qnope[d] = q_head[d].to_float();
    }
    __syncthreads();

    for (uint32_t c = tid; c < kv_lora_rank; c += blockDim.x) {
        float acc = 0.0f;
        for (uint32_t d = 0u; d < qk_nope_dim; ++d) {
            acc += sm_qnope[d] * w_kc_h[static_cast<size_t>(d) * kv_lora_rank + c].to_float();
        }
        dst[c] = acc;
    }
    for (uint32_t c = tid; c < qk_pe_dim; c += blockDim.x) {
        dst[kv_lora_rank + c] = q_head[qk_nope_dim + c].to_float();
    }
}

/* OwnerCache Split-K=8 Shared-Latent Sparse-MLA Kernel over `joined_ways * H_loc` (48) heads!
 * Note: `q_joined_f32` has layout `[joined_ways, num_queries, local_heads, R_kv + D_pe]`,
 * and all 8 ways for query `q` share the SAME `phys_topk[q, 0..index_topk-1]`! */
__global__ void s16_owner_sparse_mla_splitk8_kernel(
    const float* __restrict__ q_joined_f32,
    const MlaFp8TokenEntry* __restrict__ mla_kv_pool,
    const int32_t* __restrict__ phys_topk_indices, /* [num_queries, index_topk] */
    float* __restrict__ splitk_scratch,            /* [joined_ways, num_queries, local_heads, 8, R_kv+2] */
    uint32_t joined_ways,
    uint32_t num_queries,
    uint32_t local_heads,
    uint32_t kv_lora_rank,
    uint32_t qk_nope_dim,
    uint32_t qk_pe_dim,
    uint32_t index_topk)
{
    __shared__ float sm_q_abs[S16_K31_KV_A_PROJ_DIM];
    __shared__ float sm_ckv_acc[S16_K31_KV_LORA_RANK];
    __shared__ float sm_wdot[8];
    __shared__ float sm_m_max;
    __shared__ float sm_l_sum;

    const uint32_t split_id = blockIdx.x;
    const uint32_t wh       = blockIdx.y; /* way * local_heads + h in 0..47 */
    const uint32_t q        = blockIdx.z;
    const uint32_t tot_wh   = joined_ways * local_heads;
    if (split_id >= kernels::kMlaSplitK || wh >= tot_wh || q >= num_queries) return;

    const uint32_t way     = wh / local_heads;
    const uint32_t h       = wh - way * local_heads;
    const uint32_t tid     = threadIdx.x; /* 256 threads = 8 warps */
    const uint32_t warp_id = tid >> 5u;
    const uint32_t lane    = tid & 31u;
    const uint32_t d_abs   = kv_lora_rank + qk_pe_dim;
    const float s_mla      = rsqrtf(static_cast<float>(qk_nope_dim + qk_pe_dim));

    const float* q_src =
        q_joined_f32 + ((static_cast<size_t>(way) * num_queries + q) * local_heads + h) * d_abs;
    for (uint32_t d = tid; d < d_abs; d += blockDim.x) {
        sm_q_abs[d] = q_src[d];
    }
    for (uint32_t c = tid; c < kv_lora_rank; c += blockDim.x) {
        sm_ckv_acc[c] = 0.0f;
    }
    if (tid == 0u) {
        sm_m_max = -INFINITY;
        sm_l_sum = 0.0f;
    }
    __syncthreads();

    const uint32_t per_split = (index_topk + kernels::kMlaSplitK - 1u) / kernels::kMlaSplitK;
    const uint32_t k_begin   = split_id * per_split;
    const uint32_t k_end     = min(index_topk, k_begin + per_split);
    const int32_t* q_topk    = phys_topk_indices + static_cast<size_t>(q) * index_topk;

    for (uint32_t ki = k_begin; ki < k_end; ++ki) {
        const int32_t phys_idx = q_topk[ki];
        if (phys_idx < 0) continue;

        const MlaFp8TokenEntry& kv_e = mla_kv_pool[phys_idx];
        float part_dot = 0.0f;
        for (uint32_t c = tid; c < kv_lora_rank; c += blockDim.x) {
            const float c_deq = kv_e.c_kv[c].to_float() * kv_e.c_kv_scales[c >> 7u];
            part_dot += sm_q_abs[c] * c_deq;
        }
        for (uint32_t c = tid; c < qk_pe_dim; c += blockDim.x) {
            part_dot += sm_q_abs[kv_lora_rank + c] * kv_e.k_pe[c].to_float();
        }
        part_dot = sm121::warp_sum_f32(part_dot);
        if (lane == 0u) sm_wdot[warp_id] = part_dot;
        __syncthreads();

        if (warp_id == 0u) {
            float tot = (lane < 8u) ? sm_wdot[lane] : 0.0f;
            tot = sm121::warp_sum_f32(tot);
            if (lane == 0u) {
                const float logit = tot * s_mla;
                const float m_old = sm_m_max;
                const float m_new = fmaxf(m_old, logit);
                const float resc  = (m_old == -INFINITY) ? 0.0f : expf(m_old - m_new);
                const float p_new = expf(logit - m_new);
                sm_m_max   = m_new;
                sm_l_sum   = sm_l_sum * resc + p_new;
                sm_wdot[0] = resc;
                sm_wdot[1] = p_new;
            }
        }
        __syncthreads();

        const float resc  = sm_wdot[0];
        const float p_new = sm_wdot[1];
        for (uint32_t c = tid; c < kv_lora_rank; c += blockDim.x) {
            const float c_deq = kv_e.c_kv[c].to_float() * kv_e.c_kv_scales[c >> 7u];
            sm_ckv_acc[c] = sm_ckv_acc[c] * resc + p_new * c_deq;
        }
        __syncthreads();
    }

    const size_t slot_stride = static_cast<size_t>(kv_lora_rank) + 2u;
    const size_t head_idx = (static_cast<size_t>(way) * num_queries + q) * local_heads + h;
    float* dst = splitk_scratch + (head_idx * kernels::kMlaSplitK + split_id) * slot_stride;
    if (tid == 0u) {
        dst[0] = sm_m_max;
        dst[1] = sm_l_sum;
    }
    for (uint32_t c = tid; c < kv_lora_rank; c += blockDim.x) {
        dst[2u + c] = sm_ckv_acc[c];
    }
}

__global__ void s16_owner_sparse_mla_lse_merge_kernel(
    const float* __restrict__ splitk_scratch,
    float* __restrict__ out_ctx_joined_f32, /* [joined_ways, num_queries, local_heads, R_kv] */
    uint32_t total_way_query_heads,
    uint32_t kv_lora_rank)
{
    __shared__ float sm_m_global;
    __shared__ float sm_inv_l;

    const uint32_t idx = blockIdx.x;
    if (idx >= total_way_query_heads) return;

    const uint32_t tid       = threadIdx.x;
    const size_t slot_stride = static_cast<size_t>(kv_lora_rank) + 2u;
    const float* base        = splitk_scratch + static_cast<size_t>(idx) * kernels::kMlaSplitK * slot_stride;

    if (tid == 0u) {
        float mg = -INFINITY;
        for (uint32_t k = 0u; k < kernels::kMlaSplitK; ++k) {
            mg = fmaxf(mg, base[k * slot_stride]);
        }
        float lg = 0.0f;
        if (mg > -INFINITY) {
            for (uint32_t k = 0u; k < kernels::kMlaSplitK; ++k) {
                const float mk = base[k * slot_stride];
                if (mk > -INFINITY) lg += base[k * slot_stride + 1u] * expf(mk - mg);
            }
        }
        sm_m_global = mg;
        sm_inv_l    = (lg > 0.0f) ? (1.0f / lg) : 0.0f;
    }
    __syncthreads();

    float* dst = out_ctx_joined_f32 + static_cast<size_t>(idx) * kv_lora_rank;
    for (uint32_t c = tid; c < kv_lora_rank; c += blockDim.x) {
        float acc = 0.0f;
        if (sm_m_global > -INFINITY) {
            for (uint32_t k = 0u; k < kernels::kMlaSplitK; ++k) {
                const float mk = base[k * slot_stride];
                if (mk > -INFINITY) {
                    acc += base[k * slot_stride + 2u + c] * expf(mk - sm_m_global);
                }
            }
        }
        dst[c] = acc * sm_inv_l;
    }
}

/* Local MLA `W_vc` up-projection + full-rank `sigmoid(g_proj)` gate after OwnerCache scatter */
__global__ void s16_mla_local_v_upproj_gate_kernel(
    const float* __restrict__ latent_ctx_local, /* [M, H_loc, R_kv] */
    const bf16_t* __restrict__ w_vc_bf16,       /* [H_loc, D_v, R_kv] */
    const bf16_t* __restrict__ g_out_bf16,      /* [M, H_loc, D_v] */
    bf16_t* __restrict__ out_gated_bf16,        /* [M, H_loc, D_v] */
    uint32_t num_queries,
    uint32_t local_heads,
    uint32_t kv_lora_rank,
    uint32_t v_head_dim)
{
    __shared__ float sm_ctx[S16_K31_KV_LORA_RANK];

    const uint32_t h = blockIdx.x;
    const uint32_t q = blockIdx.y;
    if (h >= local_heads || q >= num_queries) return;

    const uint32_t tid     = threadIdx.x;
    const float* ctx_src   = latent_ctx_local + (static_cast<size_t>(q) * local_heads + h) * kv_lora_rank;
    for (uint32_t c = tid; c < kv_lora_rank; c += blockDim.x) {
        sm_ctx[c] = ctx_src[c];
    }
    __syncthreads();

    for (uint32_t v = tid; v < v_head_dim; v += blockDim.x) {
        const bf16_t* wrow = w_vc_bf16 + (static_cast<size_t>(h) * v_head_dim + v) * kv_lora_rank;
        float acc = 0.0f;
        for (uint32_t c = 0u; c < kv_lora_rank; ++c) {
            acc += sm_ctx[c] * wrow[c].to_float();
        }
        const size_t o_off = (static_cast<size_t>(q) * local_heads + h) * v_head_dim + v;
        const float g      = g_out_bf16[o_off].to_float();
        const float sig    = 1.0f / (1.0f + expf(-g));
        out_gated_bf16[o_off] = bf16_t::from_float(acc * sig);
    }
}

/* Fused `SiTU(4.0, 25.0)` activation over concatenated `[M, 2 * I_loc]` (or separate gate/up) */
__global__ void s16_situ_and_mul_bf16_kernel(
    const bf16_t* __restrict__ gate_in,
    const bf16_t* __restrict__ up_in,
    bf16_t* __restrict__ out_bf16,
    uint32_t num_rows,
    uint32_t inter_dim,
    uint32_t in_row_stride,
    float beta,
    float linear_beta)
{
    const uint32_t r = blockIdx.y;
    const uint32_t c = blockIdx.x * blockDim.x + threadIdx.x;
    if (r >= num_rows || c >= inter_dim) return;

    const float g = gate_in[static_cast<size_t>(r) * in_row_stride + c].to_float();
    const float u = up_in[static_cast<size_t>(r) * in_row_stride + c].to_float();
    out_bf16[static_cast<size_t>(r) * inter_dim + c] =
        bf16_t::from_float(sm121::situ_f32(g, u, beta, linear_beta));
}

/* Block-32 dynamic MXFP8 quantizer (`BF16 [M, K]` -> `fp8_e4m3_t [M, K]` + `ue8m0_t [M, K/32]`) */
__global__ void s16_quantize_bf16_to_mxfp8_rm_kernel(
    const bf16_t* __restrict__ x_bf16,
    fp8_e4m3_t* __restrict__ out_fp8,
    ue8m0_t* __restrict__ out_scales_rm,
    uint32_t num_rows,
    uint32_t K)
{
    const uint32_t r  = blockIdx.y;
    const uint32_t kb = blockIdx.x * (blockDim.x >> 5u) + (threadIdx.x >> 5u);
    const uint32_t ln = threadIdx.x & 31u;
    const uint32_t total_kb = K >> 5u;
    if (r >= num_rows || kb >= total_kb) return;

    const size_t elem_off = static_cast<size_t>(r) * K + kb * 32u + ln;
    const float val       = x_bf16[elem_off].to_float();
    uint8_t q_bits = 0u, sc_bits = 0x7Fu;
    sm121::warp_quantize_block32_mxfp8(val, q_bits, sc_bits);
    out_fp8[elem_off] = sm121::dev_fp8_from_bits(q_bits);
    if (ln == 0u) {
        out_scales_rm[static_cast<size_t>(r) * total_kb + kb] = sm121::dev_ue8m0_from_bits(sc_bits);
    }
}

/* Single-CTA `noaux_tc` Top-16 Router + CSR + 4-Bucket LPT Sorter from precomputed FP32 logits */
__global__ void s16_moe_router_from_logits_csr_1cta_kernel(
    const float* __restrict__ router_logits, /* [M, E] */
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
    uint32_t num_experts,
    uint32_t top_k,
    uint32_t local_expert_begin,
    uint32_t num_local_experts,
    float routed_scaling_factor)
{
    __shared__ kernels::MoeRouterCsr1CtaSmem smem;
    const uint32_t tid     = threadIdx.x;
    const uint32_t warp_id = tid >> 5u;
    const uint32_t lane    = tid & 31u;

    for (uint32_t e = tid; e < S16_K31_NUM_EXPERTS; e += blockDim.x) {
        smem.expert_counts[e] = 0u;
    }
    __syncthreads();

    for (uint32_t m = 0u; m < num_tokens; ++m) {
        const float* lrow = router_logits + static_cast<size_t>(m) * num_experts;
        for (uint32_t e = tid; e < num_experts; e += blockDim.x) {
            const float p = 1.0f / (1.0f + expf(-lrow[e]));
            smem.probs[e]         = p;
            smem.biased_scores[e] = p + ((e_score_corr_bias != nullptr) ? e_score_corr_bias[e] : 0.0f);
        }
        __syncthreads();

        for (uint32_t k = 0u; k < top_k; ++k) {
            float best_val = -INFINITY;
            uint32_t best_id = 0xFFFFFFFFu;
            for (uint32_t e = tid; e < num_experts; e += blockDim.x) {
                const float v = smem.biased_scores[e];
                if (v > best_val || (v == best_val && e < best_id)) {
                    best_val = v;
                    best_id  = e;
                }
            }
            #pragma unroll
            for (int off = 16; off > 0; off >>= 1) {
                const float ov    = __shfl_xor_sync(0xFFFFFFFFu, best_val, off);
                const uint32_t oi = __shfl_xor_sync(0xFFFFFFFFu, best_id, off);
                if (ov > best_val || (ov == best_val && oi < best_id)) {
                    best_val = ov;
                    best_id  = oi;
                }
            }
            if (lane == 0u) {
                smem.warp_partial[warp_id]      = best_val;
                smem.warp_partial[8u + warp_id] = __uint_as_float(best_id);
            }
            __syncthreads();

            if (warp_id == 0u) {
                float gv    = (lane < 8u) ? smem.warp_partial[lane] : -INFINITY;
                uint32_t gi = (lane < 8u) ? __float_as_uint(smem.warp_partial[8u + lane]) : 0xFFFFFFFFu;
                #pragma unroll
                for (int off = 4; off > 0; off >>= 1) {
                    const float ov    = __shfl_xor_sync(0xFFFFFFFFu, gv, off);
                    const uint32_t oi = __shfl_xor_sync(0xFFFFFFFFu, gi, off);
                    if (ov > gv || (ov == gv && oi < gi)) {
                        gv = ov;
                        gi = oi;
                    }
                }
                if (lane == 0u) {
                    smem.chosen_ids[k]     = static_cast<uint16_t>(gi);
                    smem.biased_scores[gi] = -INFINITY;
                }
            }
            __syncthreads();
        }

        if (tid == 0u) {
            for (uint32_t i = 0u; i < top_k; ++i) {
                for (uint32_t j = i + 1u; j < top_k; ++j) {
                    if (smem.chosen_ids[j] < smem.chosen_ids[i]) {
                        const uint16_t tmp = smem.chosen_ids[i];
                        smem.chosen_ids[i] = smem.chosen_ids[j];
                        smem.chosen_ids[j] = tmp;
                    }
                }
            }
            float sum_unbiased = 0.0f;
            for (uint32_t k = 0u; k < top_k; ++k) {
                sum_unbiased += smem.probs[smem.chosen_ids[k]];
            }
            const float inv_s = routed_scaling_factor / (sum_unbiased + 1e-20f);
            for (uint32_t k = 0u; k < top_k; ++k) {
                const uint16_t eid = smem.chosen_ids[k];
                out_topk_ids[static_cast<size_t>(m) * top_k + k]     = eid;
                out_topk_weights[static_cast<size_t>(m) * top_k + k] = smem.probs[eid] * inv_s;
                if (eid >= local_expert_begin && eid < local_expert_begin + num_local_experts) {
                    smem.expert_counts[eid - local_expert_begin] += 1u;
                }
            }
        }
        __syncthreads();
    }

    if (tid == 0u) {
        uint32_t prefix = 0u;
        for (uint32_t b = 0u; b < 4u; ++b) smem.bucket_counts[b] = 0u;
        for (uint32_t le = 0u; le < num_local_experts; ++le) {
            const uint32_t cnt = smem.expert_counts[le];
            smem.expert_offsets[le] = prefix;
            smem.expert_cursors[le] = prefix;
            prefix += cnt;
            if (cnt >= 9u) {
                smem.bucket_lists[0][smem.bucket_counts[0]++] = static_cast<uint16_t>(le);
            } else if (cnt >= 5u) {
                smem.bucket_lists[1][smem.bucket_counts[1]++] = static_cast<uint16_t>(le);
            } else if (cnt >= 2u) {
                smem.bucket_lists[2][smem.bucket_counts[2]++] = static_cast<uint16_t>(le);
            } else if (cnt == 1u) {
                smem.bucket_lists[3][smem.bucket_counts[3]++] = static_cast<uint16_t>(le);
            }
        }
        smem.expert_offsets[num_local_experts] = prefix;

        uint32_t act = 0u;
        for (uint32_t b = 0u; b < 4u; ++b) {
            for (uint32_t i = 0u; i < smem.bucket_counts[b]; ++i) {
                out_lpt_active_exps[act++] = smem.bucket_lists[b][i];
            }
        }
        *out_num_active_exps = act;
    }
    __syncthreads();

    for (uint32_t le = tid; le <= num_local_experts; le += blockDim.x) {
        out_expert_offsets[le] = static_cast<int32_t>(smem.expert_offsets[le]);
    }
    if (tid == 0u) {
        for (uint32_t m = 0u; m < num_tokens; ++m) {
            for (uint32_t k = 0u; k < top_k; ++k) {
                const uint16_t eid = out_topk_ids[static_cast<size_t>(m) * top_k + k];
                if (eid >= local_expert_begin && eid < local_expert_begin + num_local_experts) {
                    const uint32_t le  = eid - local_expert_begin;
                    const uint32_t pos = smem.expert_cursors[le]++;
                    out_expert_rows[pos]     = static_cast<int32_t>(m);
                    out_expert_kslots[pos]   = static_cast<int32_t>(k);
                    out_expert_rweights[pos] = out_topk_weights[static_cast<size_t>(m) * top_k + k];
                }
            }
        }
    }
}

/* Extracts column slice `[col_off .. col_off + col_cnt)` from `[M, total_cols]` BF16 */
__global__ void s16_slice_bf16_cols_kernel(
    const bf16_t* __restrict__ src,
    bf16_t* __restrict__ dst,
    uint32_t M,
    uint32_t total_cols,
    uint32_t col_off,
    uint32_t col_cnt)
{
    const uint32_t r = blockIdx.y;
    const uint32_t c = blockIdx.x * blockDim.x + threadIdx.x;
    if (r >= M || c >= col_cnt) return;
    dst[static_cast<size_t>(r) * col_cnt + c] =
        src[static_cast<size_t>(r) * total_cols + col_off + c];
}

/* Combines reduced `[y_routed_f32 | y_shared_f32]` -> `bf16(bf16(yr) + bf16(ys))` */
__global__ void s16_add_routed_and_shared_f32_to_bf16_kernel(
    const float* __restrict__ yr_f32,
    const float* __restrict__ ys_f32,
    bf16_t* __restrict__ out_bf16,
    size_t n)
{
    const size_t idx    = static_cast<size_t>(blockIdx.x) * blockDim.x + threadIdx.x;
    const size_t stride = static_cast<size_t>(gridDim.x) * blockDim.x;
    for (size_t i = idx; i < n; i += stride) {
        const float r = bf16_t::from_float(yr_f32[i]).to_float();
        const float s = bf16_t::from_float(ys_f32[i]).to_float();
        out_bf16[i]   = bf16_t::from_float(r + s);
    }
}

/* Transposes planar DSpark taps `[num_taps, M, H]` -> `[M, num_taps * H]` */
__global__ void s16_transpose_dspark_taps_kernel(
    const bf16_t* __restrict__ taps_planar,
    bf16_t* __restrict__ taps_row_major,
    uint32_t num_taps,
    uint32_t M,
    uint32_t H)
{
    const uint32_t r   = blockIdx.y;
    const uint32_t col = blockIdx.x * blockDim.x + threadIdx.x;
    const uint32_t tot = num_taps * H;
    if (r >= M || col >= tot) return;
    const uint32_t t  = col / H;
    const uint32_t hd = col - t * H;
    taps_row_major[static_cast<size_t>(r) * tot + col] =
        taps_planar[(static_cast<size_t>(t) * M + r) * H + hd];
}

/* Exact Greedy penalized + grammar-masked local shard argmax -> 8 B/row `ShardedGumbelWinner` */
__global__ void s16_gpu_sharded_greedy_argmax_kernel(
    const WireTreeCmd* __restrict__ d_tree_cmd,
    const float* __restrict__ local_logits,
    const uint32_t* __restrict__ base_gen_counts_loc,
    const uint32_t* __restrict__ grammar_allowed_bits,
    const uint8_t* __restrict__ node_grammar_armed,
    const uint8_t* __restrict__ node_grammar_any_glob,
    kernels::ShardedGumbelWinner* __restrict__ out_winners,
    uint32_t num_nodes,
    uint32_t V_local,
    uint32_t vocab_offset,
    uint32_t grammar_words_per_row,
    int32_t eos_token_id,
    float frequency_penalty,
    float presence_penalty)
{
    __shared__ int32_t  sm_anc[32];
    __shared__ uint16_t sm_path[32];
    __shared__ float    sm_wval[8];
    __shared__ int32_t  sm_wtok[8];

    const uint32_t u = blockIdx.x;
    if (d_tree_cmd == nullptr || u >= num_nodes) return;

    const WireTreeCmd& tree = *d_tree_cmd;
    const uint32_t tid      = threadIdx.x; /* 256 threads */
    const uint32_t warp_id  = tid >> 5u;
    const uint32_t lane     = tid & 31u;

    if (tid == 0u) {
        uint32_t len = 0u;
        int16_t cur  = static_cast<int16_t>(u);
        while (cur >= 0 && len < 32u) {
            ++len;
            cur = tree.nodes[cur].parent_idx;
        }
        cur = static_cast<int16_t>(u);
        for (uint32_t s = 0u; s < len && cur >= 0; ++s) {
            sm_path[len - 1u - s] = static_cast<uint16_t>(cur);
            cur = tree.nodes[cur].parent_idx;
        }
        const uint32_t alen = (len > 1u) ? (len - 1u) : 0u;
        for (uint32_t i = 0u; i < 32u; ++i) {
            sm_anc[i] = (i < alen) ? tree.nodes[sm_path[i + 1u]].token_id : -1;
        }
    }
    __syncthreads();

    const bool g_armed = (grammar_allowed_bits != nullptr) &&
                         ((node_grammar_armed == nullptr) || (node_grammar_armed[u] != 0u));
    const bool dead_g  = g_armed && (node_grammar_any_glob != nullptr) &&
                         (node_grammar_any_glob[u] == 0u);
    const uint32_t* g_row = g_armed
        ? (grammar_allowed_bits + static_cast<size_t>(u) * grammar_words_per_row)
        : nullptr;
    const float* row_l = local_logits + static_cast<size_t>(u) * V_local;

    float   best_v = -INFINITY;
    int32_t best_i = -1;

    for (uint32_t vl = tid; vl < V_local; vl += blockDim.x) {
        const int32_t gid = static_cast<int32_t>(vocab_offset + vl);
        if (g_armed) {
            if (dead_g) {
                if (gid != eos_token_id) continue;
            } else {
                const uint32_t wi = vl >> 5u;
                if (wi >= grammar_words_per_row || (g_row[wi] & (1u << (vl & 31u))) == 0u) {
                    continue;
                }
            }
        }
        float lv = row_l[vl];
        if (!(lv > -INFINITY && lv < INFINITY)) {
            if (dead_g && gid == eos_token_id) lv = 0.0f;
            else continue;
        }
        uint32_t cnt = (base_gen_counts_loc != nullptr) ? base_gen_counts_loc[vl] : 0u;
        for (uint32_t a = 0u; a < 32u; ++a) {
            const int32_t at = sm_anc[a];
            if (at < 0) break;
            if (at == gid) ++cnt;
        }
        if (cnt > 0u) {
            lv -= (frequency_penalty * static_cast<float>(cnt) + presence_penalty);
        }
        if (lv > best_v || (lv == best_v && (best_i < 0 || gid < best_i))) {
            best_v = lv;
            best_i = gid;
        }
    }

    #pragma unroll
    for (int off = 16; off > 0; off >>= 1) {
        const float   ov = __shfl_xor_sync(0xFFFFFFFFu, best_v, off);
        const int32_t oi = __shfl_xor_sync(0xFFFFFFFFu, best_i, off);
        if (ov > best_v || (ov == best_v && oi >= 0 && (best_i < 0 || oi < best_i))) {
            best_v = ov;
            best_i = oi;
        }
    }
    if (lane == 0u) {
        sm_wval[warp_id] = best_v;
        sm_wtok[warp_id] = best_i;
    }
    __syncthreads();

    if (tid == 0u) {
        float   cv = -INFINITY;
        int32_t ci = -1;
        for (uint32_t w = 0u; w < 8u; ++w) {
            const float   wv = sm_wval[w];
            const int32_t wi = sm_wtok[w];
            if (wv > cv || (wv == cv && wi >= 0 && (ci < 0 || wi < ci))) {
                cv = wv;
                ci = wi;
            }
        }
        out_winners[u] = kernels::ShardedGumbelWinner{cv, ci};
    }
}

/* Computes local `(max_logit, sum_exp, selected_tok_logit)` per row for exact target logprobs */
__global__ void s16_sharded_logprob_stats_pass1_kernel(
    const float* __restrict__ local_logits,
    const int32_t* __restrict__ selected_toks,
    float* __restrict__ out_local_max,
    float* __restrict__ out_local_sel_logit,
    uint32_t num_rows,
    uint32_t V_local,
    uint32_t vocab_offset)
{
    __shared__ float sm_wmax[8];
    const uint32_t r = blockIdx.x;
    if (r >= num_rows) return;

    const uint32_t tid     = threadIdx.x;
    const uint32_t warp_id = tid >> 5u;
    const uint32_t lane    = tid & 31u;
    const float* row       = local_logits + static_cast<size_t>(r) * V_local;

    float mx = -INFINITY;
    for (uint32_t v = tid; v < V_local; v += blockDim.x) {
        const float lv = row[v];
        if (lv > -INFINITY && lv < INFINITY && lv > mx) mx = lv;
    }
    mx = sm121::warp_max_f32(mx);
    if (lane == 0u) sm_wmax[warp_id] = mx;
    __syncthreads();

    if (tid == 0u) {
        float gmax = -INFINITY;
        for (uint32_t w = 0u; w < 8u; ++w) {
            if (sm_wmax[w] > gmax) gmax = sm_wmax[w];
        }
        out_local_max[r] = gmax;
        const int32_t st = selected_toks[r];
        if (st >= static_cast<int32_t>(vocab_offset) &&
            st < static_cast<int32_t>(vocab_offset + V_local)) {
            out_local_sel_logit[r] = row[st - static_cast<int32_t>(vocab_offset)];
        } else {
            out_local_sel_logit[r] = 0.0f;
        }
    }
}

__global__ void s16_sharded_logprob_stats_pass2_kernel(
    const float* __restrict__ local_logits,
    const float* __restrict__ global_max,
    float* __restrict__ out_local_sum_exp,
    uint32_t num_rows,
    uint32_t V_local)
{
    __shared__ float sm_wsum[8];
    const uint32_t r = blockIdx.x;
    if (r >= num_rows) return;

    const uint32_t tid     = threadIdx.x;
    const uint32_t warp_id = tid >> 5u;
    const uint32_t lane    = tid & 31u;
    const float* row       = local_logits + static_cast<size_t>(r) * V_local;
    const float gmax       = global_max[r];

    float se = 0.0f;
    if (gmax > -INFINITY && gmax < INFINITY) {
        for (uint32_t v = tid; v < V_local; v += blockDim.x) {
            const float lv = row[v];
            if (lv > -INFINITY && lv < INFINITY) {
                se += expf(lv - gmax);
            }
        }
    }
    se = sm121::warp_sum_f32(se);
    if (lane == 0u) sm_wsum[warp_id] = se;
    __syncthreads();

    if (tid == 0u) {
        float tot = 0.0f;
        for (uint32_t w = 0u; w < 8u; ++w) tot += sm_wsum[w];
        out_local_sum_exp[r] = tot;
    }
}

/* Nucleus Pass-0 helper: computes local max transformed logit AND local child probabilities */
__global__ void s16_sharded_nucleus_max_and_child_prob_kernel(
    const WireTreeCmd* __restrict__ d_tree_cmd,
    const float* __restrict__ local_logits,
    const uint32_t* __restrict__ base_gen_counts_loc,
    const uint32_t* __restrict__ grammar_allowed_bits,
    const uint8_t* __restrict__ node_grammar_armed,
    const uint8_t* __restrict__ node_grammar_any_glob,
    const float* __restrict__ global_max_ref,
    const float* __restrict__ global_tau,
    const int32_t* __restrict__ global_tie_id,
    float* __restrict__ out_local_max,          /* [W] if mode == 0 */
    float* __restrict__ out_kept_sum_and_child, /* [W * 33]: [0]=kept_sum_exp, [1..32]=child_exp */
    uint32_t num_nodes,
    uint32_t V_local,
    uint32_t vocab_offset,
    uint32_t grammar_words_per_row,
    int32_t eos_token_id,
    float frequency_penalty,
    float presence_penalty,
    uint32_t mode) /* 0 = compute local max, 1 = compute kept_sum_exp & child_exp */
{
    __shared__ int32_t  sm_anc[32];
    __shared__ uint16_t sm_path[32];
    __shared__ float    sm_wbuf[8];
    __shared__ float    sm_child[32];

    const uint32_t u = blockIdx.x;
    if (d_tree_cmd == nullptr || u >= num_nodes) return;

    const WireTreeCmd& tree = *d_tree_cmd;
    const uint32_t W        = min(static_cast<uint32_t>(tree.num_nodes), min(num_nodes, 32u));
    const uint32_t tid      = threadIdx.x;
    const uint32_t warp_id  = tid >> 5u;
    const uint32_t lane     = tid & 31u;

    if (tid == 0u) {
        uint32_t len = 0u;
        int16_t cur  = static_cast<int16_t>(u);
        while (cur >= 0 && len < 32u) {
            ++len;
            cur = tree.nodes[cur].parent_idx;
        }
        cur = static_cast<int16_t>(u);
        for (uint32_t s = 0u; s < len && cur >= 0; ++s) {
            sm_path[len - 1u - s] = static_cast<uint16_t>(cur);
            cur = tree.nodes[cur].parent_idx;
        }
        const uint32_t alen = (len > 1u) ? (len - 1u) : 0u;
        for (uint32_t i = 0u; i < 32u; ++i) {
            sm_anc[i] = (i < alen) ? tree.nodes[sm_path[i + 1u]].token_id : -1;
        }
    }
    if (tid < 32u) sm_child[tid] = 0.0f;
    __syncthreads();

    const bool g_armed = (grammar_allowed_bits != nullptr) &&
                         ((node_grammar_armed == nullptr) || (node_grammar_armed[u] != 0u));
    const bool dead_g  = g_armed && (node_grammar_any_glob != nullptr) &&
                         (node_grammar_any_glob[u] == 0u);
    const uint32_t* g_row = g_armed
        ? (grammar_allowed_bits + static_cast<size_t>(u) * grammar_words_per_row)
        : nullptr;
    const float inv_t  = (tree.temperature > 1e-7f) ? (1.0f / tree.temperature) : 1.0f;
    const float* row_l = local_logits + static_cast<size_t>(u) * V_local;

    auto eval_z = [&](uint32_t vl, float& out_z) -> bool {
        const int32_t gid = static_cast<int32_t>(vocab_offset + vl);
        if (g_armed) {
            if (dead_g) {
                if (gid != eos_token_id) return false;
            } else {
                const uint32_t wi = vl >> 5u;
                if (wi >= grammar_words_per_row || (g_row[wi] & (1u << (vl & 31u))) == 0u) {
                    return false;
                }
            }
        }
        float lv = row_l[vl];
        if (!(lv > -INFINITY && lv < INFINITY)) {
            if (dead_g && gid == eos_token_id) lv = 0.0f;
            else return false;
        }
        uint32_t cnt = (base_gen_counts_loc != nullptr) ? base_gen_counts_loc[vl] : 0u;
        for (uint32_t a = 0u; a < 32u; ++a) {
            const int32_t at = sm_anc[a];
            if (at < 0) break;
            if (at == gid) ++cnt;
        }
        if (cnt > 0u) {
            lv -= (frequency_penalty * static_cast<float>(cnt) + presence_penalty);
        }
        out_z = lv * inv_t;
        return true;
    };

    if (mode == 0u) {
        float mx = -INFINITY;
        for (uint32_t vl = tid; vl < V_local; vl += blockDim.x) {
            float z = -INFINITY;
            if (eval_z(vl, z) && z > mx) mx = z;
        }
        mx = sm121::warp_max_f32(mx);
        if (lane == 0u) sm_wbuf[warp_id] = mx;
        __syncthreads();
        if (tid == 0u && out_local_max != nullptr) {
            float gmax = -INFINITY;
            for (uint32_t w = 0u; w < 8u; ++w) {
                if (sm_wbuf[w] > gmax) gmax = sm_wbuf[w];
            }
            out_local_max[u] = gmax;
        }
        return;
    }

    if (mode == 2u) {
        /* 16-bin count histogram over `[lo, hi]` for sharded Top-K cutoff discovery (`16` floats/node) */
        const float lo = (global_max_ref != nullptr) ? global_max_ref[u] : -24.0f;
        const float hi = (global_tau != nullptr)     ? global_tau[u]     : 0.0f;
        const float span = fmaxf(hi - lo, 1e-6f);
        for (uint32_t vl = tid; vl < V_local; vl += blockDim.x) {
            float z = -INFINITY;
            if (!eval_z(vl, z) || z > hi) continue;
            int bin = static_cast<int>(((hi - z) / span) * 16.0f);
            if (bin < 0) bin = 0;
            if (bin > 15) bin = 15;
            atomicAdd(&sm_child[bin], 1.0f);
        }
        __syncthreads();
        if (tid < 16u && out_kept_sum_and_child != nullptr) {
            out_kept_sum_and_child[static_cast<size_t>(u) * 16u + tid] = sm_child[tid];
        }
        return;
    }

    const float m_ref   = (global_max_ref != nullptr) ? global_max_ref[u] : 0.0f;
    const float tau_cut = (global_tau != nullptr)     ? global_tau[u]     : -INFINITY;
    const int32_t tie_c = (global_tie_id != nullptr)  ? global_tie_id[u]  : 0x7FFFFFFF;

    float ksum = 0.0f;
    for (uint32_t vl = tid; vl < V_local; vl += blockDim.x) {
        float z = -INFINITY;
        if (!eval_z(vl, z)) continue;
        const int32_t gid = static_cast<int32_t>(vocab_offset + vl);
        if (!((z > tau_cut) || (z == tau_cut && gid <= tie_c))) continue;
        const float ev = (m_ref > -INFINITY) ? expf(z - m_ref) : 0.0f;
        ksum += ev;
        for (uint16_t c = static_cast<uint16_t>(u + 1u); c < W; ++c) {
            if (tree.nodes[c].parent_idx == static_cast<int16_t>(u) &&
                tree.nodes[c].token_id == gid) {
                sm_child[c] = ev;
            }
        }
    }
    ksum = sm121::warp_sum_f32(ksum);
    if (lane == 0u) sm_wbuf[warp_id] = ksum;
    __syncthreads();

    if (out_kept_sum_and_child != nullptr) {
        float* dst = out_kept_sum_and_child + static_cast<size_t>(u) * 33u;
        if (tid == 0u) {
            float tot = 0.0f;
            for (uint32_t w = 0u; w < 8u; ++w) tot += sm_wbuf[w];
            dst[0] = tot;
        }
        if (tid < 32u) {
            dst[1u + tid] = sm_child[tid];
        }
    }
}

/* GPU COW KV Page Copy & Post-Verify Accepted-Path KV Compaction */
__global__ void s16_copy_mla_and_dsa_page_cow_kernel(
    MlaFp8TokenEntry* __restrict__ mla_pool,       /* [owned_mla_count, max_pages, 64] */
    DsaIndexKTokenEntry* __restrict__ dsa_pool,    /* [num_mla_layers, max_pages, 64] */
    uint32_t max_pages,
    uint32_t owned_mla_count,
    uint32_t num_mla_layers,
    uint32_t src_pid,
    uint32_t dst_pid)
{
    const uint32_t tok = blockIdx.x; /* 0..63 */
    if (tok >= kKvPageTokens) return;

    for (uint32_t ow = 0u; ow < owned_mla_count; ++ow) {
        const size_t base = static_cast<size_t>(ow) * max_pages * kKvPageTokens;
        const auto* s = reinterpret_cast<const uint32_t*>(&mla_pool[base + static_cast<size_t>(src_pid) * kKvPageTokens + tok]);
        auto* d       = reinterpret_cast<uint32_t*>(&mla_pool[base + static_cast<size_t>(dst_pid) * kKvPageTokens + tok]);
        for (uint32_t w = threadIdx.x; w < sizeof(MlaFp8TokenEntry) / sizeof(uint32_t); w += blockDim.x) {
            d[w] = s[w];
        }
    }
    for (uint32_t mo = 0u; mo < num_mla_layers; ++mo) {
        const size_t base = static_cast<size_t>(mo) * max_pages * kKvPageTokens;
        const auto* s = reinterpret_cast<const uint32_t*>(&dsa_pool[base + static_cast<size_t>(src_pid) * kKvPageTokens + tok]);
        auto* d       = reinterpret_cast<uint32_t*>(&dsa_pool[base + static_cast<size_t>(dst_pid) * kKvPageTokens + tok]);
        for (uint32_t w = threadIdx.x; w < sizeof(DsaIndexKTokenEntry) / sizeof(uint32_t); w += blockDim.x) {
            d[w] = s[w];
        }
    }
}

__global__ void s16_compact_accepted_kv_tokens_kernel(
    MlaFp8TokenEntry* __restrict__ mla_pool,
    DsaIndexKTokenEntry* __restrict__ dsa_pool,
    uint32_t max_pages,
    uint32_t owned_mla_count,
    uint32_t num_mla_layers,
    uint32_t src_phys_tok,
    uint32_t dst_phys_tok)
{
    const uint32_t layer = blockIdx.x;
    if (layer < owned_mla_count) {
        const size_t base = static_cast<size_t>(layer) * max_pages * kKvPageTokens;
        const auto* s = reinterpret_cast<const uint32_t*>(&mla_pool[base + src_phys_tok]);
        auto* d       = reinterpret_cast<uint32_t*>(&mla_pool[base + dst_phys_tok]);
        for (uint32_t w = threadIdx.x; w < sizeof(MlaFp8TokenEntry) / sizeof(uint32_t); w += blockDim.x) {
            d[w] = s[w];
        }
    }
    if (layer < num_mla_layers) {
        const size_t base = static_cast<size_t>(layer) * max_pages * kKvPageTokens;
        const auto* s = reinterpret_cast<const uint32_t*>(&dsa_pool[base + src_phys_tok]);
        auto* d       = reinterpret_cast<uint32_t*>(&dsa_pool[base + dst_phys_tok]);
        for (uint32_t w = threadIdx.x; w < sizeof(DsaIndexKTokenEntry) / sizeof(uint32_t); w += blockDim.x) {
            d[w] = s[w];
        }
    }
}

/* Radix KDA Snapshot BF16 Compress / Decompress Kernels (strided across `[L_kda, max_slots]`) */
__global__ void s16_kda_snapshot_capture_kernel(
    const float* __restrict__ ssm_pool,  /* [L_kda, max_slots, ssm_per_layer] */
    const bf16_t* __restrict__ conv_pool,/* [L_kda, max_slots, conv_per_layer] */
    bf16_t* __restrict__ snap_ssm_bf16,  /* [L_kda, ssm_per_layer] */
    bf16_t* __restrict__ snap_conv_bf16, /* [L_kda, conv_per_layer] */
    uint32_t slot,
    uint32_t max_slots,
    uint32_t num_kda_layers,
    uint32_t ssm_per_layer,
    uint32_t conv_per_layer)
{
    const uint32_t ko = blockIdx.y;
    if (ko >= num_kda_layers) return;

    const float* s_src =
        ssm_pool + (static_cast<size_t>(ko) * max_slots + slot) * ssm_per_layer;
    bf16_t* s_dst = snap_ssm_bf16 + static_cast<size_t>(ko) * ssm_per_layer;
    for (uint32_t i = blockIdx.x * blockDim.x + threadIdx.x;
         i < ssm_per_layer;
         i += gridDim.x * blockDim.x) {
        s_dst[i] = bf16_t::from_float(s_src[i]);
    }

    const bf16_t* c_src =
        conv_pool + (static_cast<size_t>(ko) * max_slots + slot) * conv_per_layer;
    bf16_t* c_dst = snap_conv_bf16 + static_cast<size_t>(ko) * conv_per_layer;
    for (uint32_t i = blockIdx.x * blockDim.x + threadIdx.x;
         i < conv_per_layer;
         i += gridDim.x * blockDim.x) {
        c_dst[i] = c_src[i];
    }
}

__global__ void s16_kda_snapshot_restore_kernel(
    const bf16_t* __restrict__ snap_ssm_bf16,
    const bf16_t* __restrict__ snap_conv_bf16,
    float* __restrict__ ssm_pool,
    bf16_t* __restrict__ conv_pool,
    uint32_t slot,
    uint32_t max_slots,
    uint32_t num_kda_layers,
    uint32_t ssm_per_layer,
    uint32_t conv_per_layer)
{
    const uint32_t ko = blockIdx.y;
    if (ko >= num_kda_layers) return;

    const bf16_t* s_src = snap_ssm_bf16 + static_cast<size_t>(ko) * ssm_per_layer;
    float* s_dst =
        ssm_pool + (static_cast<size_t>(ko) * max_slots + slot) * ssm_per_layer;
    for (uint32_t i = blockIdx.x * blockDim.x + threadIdx.x;
         i < ssm_per_layer;
         i += gridDim.x * blockDim.x) {
        s_dst[i] = s_src[i].to_float();
    }

    const bf16_t* c_src = snap_conv_bf16 + static_cast<size_t>(ko) * conv_per_layer;
    bf16_t* c_dst =
        conv_pool + (static_cast<size_t>(ko) * max_slots + slot) * conv_per_layer;
    for (uint32_t i = blockIdx.x * blockDim.x + threadIdx.x;
         i < conv_per_layer;
         i += gridDim.x * blockDim.x) {
        c_dst[i] = c_src[i];
    }
}

/* MoonViT3d & PatchMergerMLPV2 GPU helper kernels (residual add & exact erf/tanh GELU) */
__global__ void s16_add_f32_into_bf16_kernel(
    bf16_t* __restrict__ inout_bf16,
    const float* __restrict__ delta_f32,
    size_t n)
{
    const size_t idx    = static_cast<size_t>(blockIdx.x) * blockDim.x + threadIdx.x;
    const size_t stride = static_cast<size_t>(gridDim.x) * blockDim.x;
    for (size_t i = idx; i < n; i += stride) {
        inout_bf16[i] = bf16_t::from_float(inout_bf16[i].to_float() + delta_f32[i]);
    }
}

__global__ void s16_gelu_f32_to_bf16_kernel(
    const float* __restrict__ src_f32,
    bf16_t* __restrict__ dst_bf16,
    size_t n)
{
    const size_t idx    = static_cast<size_t>(blockIdx.x) * blockDim.x + threadIdx.x;
    const size_t stride = static_cast<size_t>(gridDim.x) * blockDim.x;
    constexpr float kInvSqrt2 = 0.7071067811865475f;
    for (size_t i = idx; i < n; i += stride) {
        const float x = src_f32[i];
        const float y = 0.5f * x * (1.0f + erff(x * kInvSqrt2));
        dst_bf16[i]   = bf16_t::from_float(y);
    }
}

__global__ void s16_gelu_tanh_f32_to_bf16_kernel(
    const float* __restrict__ src_f32,
    bf16_t* __restrict__ dst_bf16,
    size_t n)
{
    const size_t idx    = static_cast<size_t>(blockIdx.x) * blockDim.x + threadIdx.x;
    const size_t stride = static_cast<size_t>(gridDim.x) * blockDim.x;
    constexpr float kSqrt2OverPi = 0.7978845608028654f;
    for (size_t i = idx; i < n; i += stride) {
        const float x     = src_f32[i];
        const float inner = kSqrt2OverPi * (x + 0.044715f * x * x * x);
        const float y     = 0.5f * x * (1.0f + tanhf(inner));
        dst_bf16[i]       = bf16_t::from_float(y);
    }
}

/* DSpark GPU Helpers: Vocab-parallel `[anchor, pad]` embed lookup + Block-B seed,
 * general HeadDim QK-Norm+RoPE + Causal SWA GQA, SwiGLU, Sharded Markov-W1/W2 + Top-2 */
__global__ void s16_dspark_lookup_2tok_embed_f32_kernel(
    const bf16_t* __restrict__ embed_vocab_shard, /* [V_loc, H_emb] */
    float* __restrict__ out_anchor_f32,           /* [H_dsp] */
    float* __restrict__ out_pad_f32,              /* [H_dsp] */
    int32_t anchor_tok,
    int32_t pad_tok,
    uint32_t V_off,
    uint32_t V_loc,
    uint32_t V_tot,
    uint32_t H_emb,
    uint32_t H_dsp)
{
    const uint32_t d = blockIdx.x * blockDim.x + threadIdx.x;
    if (d >= H_dsp) return;

    int32_t at = (anchor_tok >= 0 && static_cast<uint32_t>(anchor_tok) < V_tot) ? anchor_tok : 0;
    int32_t pt = (pad_tok >= 0 && static_cast<uint32_t>(pad_tok) < V_tot) ? pad_tok : 0;

    float av = 0.0f;
    if (d < H_emb && static_cast<uint32_t>(at) >= V_off && static_cast<uint32_t>(at) < V_off + V_loc) {
        av = embed_vocab_shard[static_cast<size_t>(static_cast<uint32_t>(at) - V_off) * H_emb + d].to_float();
    }
    float pv = 0.0f;
    if (d < H_emb && static_cast<uint32_t>(pt) >= V_off && static_cast<uint32_t>(pt) < V_off + V_loc) {
        pv = embed_vocab_shard[static_cast<size_t>(static_cast<uint32_t>(pt) - V_off) * H_emb + d].to_float();
    }
    out_anchor_f32[d] = av;
    out_pad_f32[d]    = pv;
}

__global__ void s16_dspark_seed_block_kernel(
    const float* __restrict__ emb_anchor_f32,    /* [H] */
    const float* __restrict__ emb_pad_f32,       /* [H] */
    bf16_t* __restrict__ out_h_block_bf16,       /* [B, H] */
    uint32_t B,
    uint32_t H)
{
    const uint32_t d = blockIdx.x * blockDim.x + threadIdx.x;
    if (d >= H) return;
    const bf16_t a_bf16 = bf16_t::from_float(emb_anchor_f32[d]);
    const bf16_t p_bf16 = bf16_t::from_float(emb_pad_f32[d]);
    for (uint32_t s = 0u; s < B; ++s) {
        out_h_block_bf16[static_cast<size_t>(s) * H + d] = (s == 0u) ? a_bf16 : p_bf16;
    }
}

__global__ void s16_dspark_general_gqa_layer_kernel(
    const bf16_t* __restrict__ q_block_raw,  /* [B, QH_loc * HD] */
    const bf16_t* __restrict__ k_all_raw,    /* [B + 1, KV_loc * HD] (slot 0 = c_target, 1..B = block) */
    const bf16_t* __restrict__ v_all_raw,    /* [B + 1, KV_loc * HD] */
    const bf16_t* __restrict__ q_norm_w,     /* [HD] */
    const bf16_t* __restrict__ k_norm_w,     /* [HD] */
    bf16_t* __restrict__ out_attn_bf16,      /* [B, QH_loc * HD] */
    int32_t anchor_pos,
    uint32_t B,
    uint32_t local_q_heads,
    uint32_t local_kv_heads,
    uint32_t head_dim,
    float rope_theta,
    float norm_eps)
{
    __shared__ float sm_q[64];
    __shared__ float sm_k[16][64];
    __shared__ float sm_v[16][64];
    __shared__ float sm_scores[16];
    __shared__ float sm_sq;

    const uint32_t qh = blockIdx.x;
    const uint32_t s  = blockIdx.y;
    if (qh >= local_q_heads || s >= B || head_dim > 64u || B > 15u) return;

    const uint32_t tid   = threadIdx.x; /* 64 threads */
    const uint32_t gqa_g = (local_kv_heads > 0u) ? (local_q_heads / local_kv_heads) : 1u;
    const uint32_t kh    = (gqa_g > 0u) ? (qh / gqa_g) : 0u;
    const uint32_t half  = head_dim >> 1u;

    /* 1. RMSNorm + 1D-RoPE on Query head (s, qh) at pos = anchor_pos + s */
    const bf16_t* q_src =
        q_block_raw + (static_cast<size_t>(s) * local_q_heads + qh) * head_dim;
    float qv = (tid < head_dim) ? q_src[tid].to_float() : 0.0f;
    float qsq = sm121::warp_sum_f32(qv * qv);
    if ((tid & 31u) == 0u) {
        if (tid == 0u) sm_sq = 0.0f;
    }
    __syncthreads();
    if ((tid & 31u) == 0u) atomicAdd(&sm_sq, qsq);
    __syncthreads();
    if (tid < head_dim) {
        const float inv = rsqrtf(sm_sq / static_cast<float>(head_dim) + norm_eps);
        sm_q[tid] = qv * inv * q_norm_w[tid].to_float();
    }
    __syncthreads();
    if (tid < half) {
        const float freq = powf(rope_theta, -static_cast<float>(2u * tid) / static_cast<float>(head_dim));
        float sn = 0.0f, cs = 1.0f;
        sm121::sincosf_nostack_hd(static_cast<float>(anchor_pos + static_cast<int32_t>(s)) * freq, sn, cs);
        const float x0 = sm_q[tid];
        const float x1 = sm_q[tid + half];
        sm_q[tid]        = x0 * cs - x1 * sn;
        sm_q[tid + half] = x0 * sn + x1 * cs;
    }
    __syncthreads();

    /* 2. RMSNorm + 1D-RoPE on KV slots t = 0 .. s + 1 */
    for (uint32_t t = 0u; t <= s + 1u; ++t) {
        const bf16_t* k_src = k_all_raw + (static_cast<size_t>(t) * local_kv_heads + kh) * head_dim;
        const bf16_t* v_src = v_all_raw + (static_cast<size_t>(t) * local_kv_heads + kh) * head_dim;
        const float kv = (tid < head_dim) ? k_src[tid].to_float() : 0.0f;
        if (tid < head_dim) sm_v[t][tid] = v_src[tid].to_float();
        float ksq = sm121::warp_sum_f32(kv * kv);
        if (tid == 0u) sm_sq = 0.0f;
        __syncthreads();
        if ((tid & 31u) == 0u) atomicAdd(&sm_sq, ksq);
        __syncthreads();
        if (tid < head_dim) {
            const float inv = rsqrtf(sm_sq / static_cast<float>(head_dim) + norm_eps);
            sm_k[t][tid] = kv * inv * k_norm_w[tid].to_float();
        }
        __syncthreads();
        if (tid < half) {
            const int32_t kpos =
                (t == 0u) ? max(0, anchor_pos - 1) : (anchor_pos + static_cast<int32_t>(t - 1u));
            const float freq = powf(rope_theta, -static_cast<float>(2u * tid) / static_cast<float>(head_dim));
            float sn = 0.0f, cs = 1.0f;
            sm121::sincosf_nostack_hd(static_cast<float>(kpos) * freq, sn, cs);
            const float x0 = sm_k[t][tid];
            const float x1 = sm_k[t][tid + half];
            sm_k[t][tid]        = x0 * cs - x1 * sn;
            sm_k[t][tid + half] = x0 * sn + x1 * cs;
        }
        __syncthreads();
    }

    /* 3. Causal attention softmax across t = 0 .. s + 1 */
    if (tid == 0u) {
        const float scale = rsqrtf(static_cast<float>(head_dim));
        float m_max = -INFINITY;
        for (uint32_t t = 0u; t <= s + 1u; ++t) {
            float dot = 0.0f;
            for (uint32_t d = 0u; d < head_dim; ++d) dot += sm_q[d] * sm_k[t][d];
            sm_scores[t] = dot * scale;
            if (sm_scores[t] > m_max) m_max = sm_scores[t];
        }
        float denom = 0.0f;
        for (uint32_t t = 0u; t <= s + 1u; ++t) {
            sm_scores[t] = expf(sm_scores[t] - m_max);
            denom += sm_scores[t];
        }
        const float inv_d = (denom > 0.0f) ? (1.0f / denom) : 0.0f;
        for (uint32_t t = 0u; t <= s + 1u; ++t) sm_scores[t] *= inv_d;
    }
    __syncthreads();

    if (tid < head_dim) {
        float acc = 0.0f;
        for (uint32_t t = 0u; t <= s + 1u; ++t) {
            acc += sm_scores[t] * sm_v[t][tid];
        }
        out_attn_bf16[(static_cast<size_t>(s) * local_q_heads + qh) * head_dim + tid] =
            bf16_t::from_float(acc);
    }
}

__global__ void s16_dspark_swiglu_bf16_kernel(
    const bf16_t* __restrict__ gate_in,
    const bf16_t* __restrict__ up_in,
    bf16_t* __restrict__ out_bf16,
    uint32_t num_rows,
    uint32_t inter_dim,
    uint32_t in_stride)
{
    const uint32_t r = blockIdx.y;
    const uint32_t c = blockIdx.x * blockDim.x + threadIdx.x;
    if (r >= num_rows || c >= inter_dim) return;
    const float g = gate_in[static_cast<size_t>(r) * in_stride + c].to_float();
    const float u = up_in[static_cast<size_t>(r) * in_stride + c].to_float();
    out_bf16[static_cast<size_t>(r) * inter_dim + c] =
        bf16_t::from_float((g / (1.0f + expf(-g))) * u);
}

struct alignas(16) DsparkInlineTop2Pkt {
    int32_t id0;
    float   val0;
    int32_t id1;
    float   val1;
};

__global__ void s16_dspark_local_markov_top2_and_conf_kernel(
    const float* __restrict__ base_logits_row, /* [V_local] */
    const bf16_t* __restrict__ h_draft_row,    /* [H] */
    const float* __restrict__ mvec_f32,        /* [MR] (nullptr on step 0) */
    const bf16_t* __restrict__ markov_w2,      /* [V_local, MR] */
    const bf16_t* __restrict__ conf_weight,    /* [H + MR] */
    const bf16_t* __restrict__ conf_bias,      /* [1] */
    float* __restrict__ out_combined_logits,   /* [V_local] */
    DsparkInlineTop2Pkt* __restrict__ out_top2,/* [1] */
    float* __restrict__ out_conf,              /* [1] */
    uint32_t V_local,
    uint32_t vocab_offset,
    uint32_t H,
    uint32_t MR)
{
    __shared__ float   sm_mvec[S16_DSPARK_MARKOV_RANK];
    __shared__ float   sm_wsum[8];
    __shared__ int32_t sm_id0[8];
    __shared__ float   sm_v0[8];
    __shared__ int32_t sm_id1[8];
    __shared__ float   sm_v1[8];

    const uint32_t tid     = threadIdx.x; /* 256 threads */
    const uint32_t warp_id = tid >> 5u;
    const uint32_t lane    = tid & 31u;

    for (uint32_t m = tid; m < MR; m += blockDim.x) {
        sm_mvec[m] = (mvec_f32 != nullptr) ? mvec_f32[m] : 0.0f;
    }
    __syncthreads();

    /* 1. Evaluate confidence_head = sigmoid(dot([h_draft | mvec], conf_w) + conf_b) */
    float c_acc = 0.0f;
    for (uint32_t d = tid; d < H; d += blockDim.x) {
        c_acc += h_draft_row[d].to_float() * conf_weight[d].to_float();
    }
    for (uint32_t m = tid; m < MR; m += blockDim.x) {
        c_acc += sm_mvec[m] * conf_weight[H + m].to_float();
    }
    c_acc = sm121::warp_sum_f32(c_acc);
    if (lane == 0u) sm_wsum[warp_id] = c_acc;
    __syncthreads();

    if (tid == 0u && out_conf != nullptr) {
        float tot = 0.0f;
        for (uint32_t w = 0u; w < 8u; ++w) tot += sm_wsum[w];
        const float b = (conf_bias != nullptr) ? conf_bias[0].to_float() : 0.0f;
        *out_conf = 1.0f / (1.0f + expf(-(tot + b)));
    }

    /* 2. Add Markov transition & extract local Top-2 `(id0, val0, id1, val1)` */
    int32_t id0 = 0, id1 = 0;
    float   v0  = -INFINITY, v1 = -INFINITY;
    auto push = [&](int32_t id, float val) {
        if (val > v0 || (val == v0 && id < id0)) {
            id1 = id0; v1 = v0;
            id0 = id;  v0 = val;
        } else if (val > v1 || (val == v1 && id < id1)) {
            id1 = id;  v1 = val;
        }
    };

    for (uint32_t v = tid; v < V_local; v += blockDim.x) {
        float lv = base_logits_row[v];
        if (mvec_f32 != nullptr) {
            const bf16_t* w2r = markov_w2 + static_cast<size_t>(v) * MR;
            float md = 0.0f;
            for (uint32_t m = 0u; m < MR; ++m) md += sm_mvec[m] * w2r[m].to_float();
            lv += md;
        }
        out_combined_logits[v] = lv;
        push(static_cast<int32_t>(vocab_offset + v), lv);
    }

    #pragma unroll
    for (int off = 16; off > 0; off >>= 1) {
        const int32_t oid0 = __shfl_xor_sync(0xFFFFFFFFu, id0, off);
        const float   ov0  = __shfl_xor_sync(0xFFFFFFFFu, v0,  off);
        const int32_t oid1 = __shfl_xor_sync(0xFFFFFFFFu, id1, off);
        const float   ov1  = __shfl_xor_sync(0xFFFFFFFFu, v1,  off);
        if (ov0 > -INFINITY) push(oid0, ov0);
        if (ov1 > -INFINITY) push(oid1, ov1);
    }
    if (lane == 0u) {
        sm_id0[warp_id] = id0; sm_v0[warp_id] = v0;
        sm_id1[warp_id] = id1; sm_v1[warp_id] = v1;
    }
    __syncthreads();

    if (tid == 0u && out_top2 != nullptr) {
        id0 = 0; id1 = 0; v0 = -INFINITY; v1 = -INFINITY;
        for (uint32_t w = 0u; w < 8u; ++w) {
            if (sm_v0[w] > -INFINITY) push(sm_id0[w], sm_v0[w]);
            if (sm_v1[w] > -INFINITY) push(sm_id1[w], sm_v1[w]);
        }
        *out_top2 = DsparkInlineTop2Pkt{id0, v0, id1, v1};
    }
}

__global__ void s16_dspark_local_exp_sum_kernel(
    const float* __restrict__ combined_logits,
    float global_max_val,
    float* __restrict__ out_exp_sum,
    uint32_t V_local)
{
    __shared__ float sm_wsum[8];
    const uint32_t tid     = threadIdx.x;
    const uint32_t warp_id = tid >> 5u;
    const uint32_t lane    = tid & 31u;

    float s = 0.0f;
    for (uint32_t v = tid; v < V_local; v += blockDim.x) {
        s += expf(combined_logits[v] - global_max_val);
    }
    s = sm121::warp_sum_f32(s);
    if (lane == 0u) sm_wsum[warp_id] = s;
    __syncthreads();
    if (tid == 0u) {
        float tot = 0.0f;
        for (uint32_t w = 0u; w < 8u; ++w) tot += sm_wsum[w];
        *out_exp_sum = tot;
    }
}

__global__ void s16_dspark_lookup_markov_w1_shard_kernel(
    const bf16_t* __restrict__ markov_w1_vocab, /* [V_local, MR] */
    int32_t prev_tok,
    float* __restrict__ out_mvec_f32,           /* [MR] */
    uint32_t vocab_offset,
    uint32_t V_local,
    uint32_t MR)
{
    const uint32_t m = blockIdx.x * blockDim.x + threadIdx.x;
    if (m >= MR) return;
    if (prev_tok >= static_cast<int32_t>(vocab_offset) &&
        prev_tok < static_cast<int32_t>(vocab_offset + V_local)) {
        const size_t lv = static_cast<size_t>(prev_tok - static_cast<int32_t>(vocab_offset));
        out_mvec_f32[m] = markov_w1_vocab[lv * MR + m].to_float();
    } else {
        out_mvec_f32[m] = 0.0f;
    }
}

/* ============================================================================
 * 2. Device Weight Views & Thread-Safe Pack -> `cuMemCreate(DEVICE)` Hook
 * ============================================================================ */

struct GpuPackAllocCtx {
    DeviceWeightSlabAllocator* alloc          = nullptr;
    int                        device_ordinal = 0;
    uint64_t                   uma_floor      = S16_GB10_UMA_SAFE_FLOOR_BYTES;
};

void* gpu_pack_slab_alloc(size_t bytes, size_t /*alignment*/, void* user_ctx) {
    auto* ctx = static_cast<GpuPackAllocCtx*>(user_ctx);
    if (!ctx || !ctx->alloc) return nullptr;
    if (!ctx->alloc->allocate(bytes, ctx->device_ordinal, ctx->uma_floor)) return nullptr;
    return ctx->alloc->data();
}

void gpu_pack_slab_free(void* /*ptr*/, size_t /*bytes*/, void* user_ctx) {
    auto* ctx = static_cast<GpuPackAllocCtx*>(user_ctx);
    if (ctx && ctx->alloc) ctx->alloc->release();
}

bool gpu_pack_slab_copy(void* slab_dst, const void* host_src, size_t bytes, void* user_ctx) {
    if (bytes == 0u) return true;
    auto* ctx = static_cast<GpuPackAllocCtx*>(user_ctx);
    if (ctx) {
        static thread_local int tls_bound_dev = -1;
        if (tls_bound_dev != ctx->device_ordinal) {
            if (cudaSetDevice(ctx->device_ordinal) != cudaSuccess) return false;
            tls_bound_dev = ctx->device_ordinal;
        }
    }
    return rt::memcpy_h2d(slab_dst, host_src, bytes) == cudaSuccess;
}

bool gpu_pack_slab_sync(void* user_ctx) {
    auto* ctx = static_cast<GpuPackAllocCtx*>(user_ctx);
    if (ctx) (void)cudaSetDevice(ctx->device_ordinal);
    return rt::device_sync() == cudaSuccess;
}

struct GpuLayerWeightPtrs {
    const bf16_t* d_input_ln      = nullptr;
    const bf16_t* d_post_attn_ln  = nullptr;
    const bf16_t* d_self_res_norm = nullptr;
    const bf16_t* d_self_res_proj = nullptr;
    const bf16_t* d_mlp_res_norm  = nullptr;
    const bf16_t* d_mlp_res_proj  = nullptr;

    const bf16_t* d_attn_g_proj   = nullptr;
    const bf16_t* d_attn_o_proj   = nullptr;

    /* KDA */
    const bf16_t* d_kda_q_proj    = nullptr;
    const bf16_t* d_kda_k_proj    = nullptr;
    const bf16_t* d_kda_v_proj    = nullptr;
    const float*  d_kda_q_conv1d  = nullptr;
    const float*  d_kda_k_conv1d  = nullptr;
    const float*  d_kda_v_conv1d  = nullptr;
    const bf16_t* d_kda_f_a_proj  = nullptr;
    const bf16_t* d_kda_f_b_proj  = nullptr;
    const bf16_t* d_kda_b_proj    = nullptr;
    const float*  d_kda_a_log     = nullptr;
    const float*  d_kda_dt_bias   = nullptr;
    const float*  d_kda_o_norm    = nullptr;
    bool          kda_in_fused_6  = false; /* [q; k; v; g; b; f_a] contiguous in slab */

    /* Sparse-MLA + Strict-NoPE DSA */
    const bf16_t* d_mla_q_a_proj  = nullptr;
    const bf16_t* d_mla_q_a_ln    = nullptr;
    const bf16_t* d_mla_q_b_proj  = nullptr;
    const bf16_t* d_mla_kv_a_proj = nullptr;
    const bf16_t* d_mla_kv_a_ln   = nullptr;
    const bf16_t* d_w_kc          = nullptr; /* De-interleaved [H_loc, D_nope, R_kv] */
    const bf16_t* d_w_vc          = nullptr; /* De-interleaved [H_loc, D_v, R_kv] */
    const bf16_t* d_dsa_wq_b      = nullptr;
    const bf16_t* d_dsa_wk        = nullptr;
    const bf16_t* d_dsa_w_proj_loc= nullptr; /* Local [H_idx / W, H] rows */
    const bf16_t* d_dsa_w_proj_all= nullptr; /* Full [H_idx, H] if replicated in slab */
    const float*  d_dsa_k_gamma   = nullptr;
    const float*  d_dsa_k_beta    = nullptr;
    bool          mla_front_fused = false;   /* [q_a; wk; wp_all; g; kv_a] contiguous */
    bool          mla_qb_wqb_fused= false;   /* [q_b; wq_b] contiguous */

    /* Layer 0 Dense SiTU MLP */
    const bf16_t* d_dense_gate    = nullptr;
    const bf16_t* d_dense_up      = nullptr;
    const bf16_t* d_dense_down    = nullptr;
    bool          dense_gu_fused  = false;

    /* Layers 1..92 Latent MXFP4 MoE */
    const bf16_t*          d_moe_gate_w       = nullptr;
    const float*           d_moe_corr_bias    = nullptr;
    const bf16_t*          d_moe_routed_down  = nullptr;
    const bf16_t*          d_moe_routed_norm  = nullptr;
    const bf16_t*          d_moe_routed_up    = nullptr;
    const bf16_t*          d_moe_sh_gate      = nullptr;
    const bf16_t*          d_moe_sh_up        = nullptr;
    const bf16_t*          d_moe_sh_down      = nullptr;
    bool                   moe_down_gate_fused= false;
    bool                   moe_sh_gu_fused    = false;

    uint32_t               local_expert_begin = 0u;
    uint32_t               local_expert_count = 0u;
    const mxfp4_e2m1x2_t*  d_w13_packed       = nullptr; /* [E_loc, 2*I_exp_loc, H_lat/2] */
    const ue8m0_t*         d_w13_sfatom       = nullptr;
    const mxfp4_e2m1x2_t*  d_w2_packed        = nullptr; /* [E_loc, H_lat, I_exp_loc/2] */
    const ue8m0_t*         d_w2_sfatom        = nullptr;
};

struct GpuDsparkLayerPtrs {
    const bf16_t* d_input_ln     = nullptr;
    const bf16_t* d_q_proj       = nullptr;
    const bf16_t* d_k_proj       = nullptr;
    const bf16_t* d_v_proj       = nullptr;
    const bf16_t* d_q_norm       = nullptr;
    const bf16_t* d_k_norm       = nullptr;
    const bf16_t* d_o_proj       = nullptr;
    const bf16_t* d_post_attn_ln = nullptr;
    const bf16_t* d_gate_proj    = nullptr;
    const bf16_t* d_up_proj      = nullptr;
    const bf16_t* d_down_proj    = nullptr;
    bool          qkv_fused      = false;
    bool          gu_fused       = false;
};

struct GpuDsparkPtrs {
    bool                           loaded      = false;
    const bf16_t*                  d_fc        = nullptr;
    const bf16_t*                  d_hid_norm  = nullptr;
    std::vector<GpuDsparkLayerPtrs> layers;
    const bf16_t*                  d_final_norm= nullptr;
    const bf16_t*                  d_markov_w1 = nullptr; /* [V_loc, MR] */
    const bf16_t*                  d_markov_w2 = nullptr; /* [V_loc, MR] */
    const bf16_t*                  d_conf_w    = nullptr; /* [H + MR] */
    const bf16_t*                  d_conf_b    = nullptr; /* [1] */
};

struct GpuVisionBlockPtrs {
    const bf16_t* d_norm0 = nullptr;
    const bf16_t* d_norm1 = nullptr;
    const bf16_t* d_wqkv  = nullptr;
    const bf16_t* d_wo    = nullptr;
    const bf16_t* d_fc0   = nullptr;
    const bf16_t* d_fc1   = nullptr;
};

struct GpuVisionPtrs {
    bool                            loaded          = false;
    const bf16_t*                   d_patch_proj    = nullptr;
    const bf16_t*                   d_patch_pos     = nullptr;
    const bf16_t*                   d_final_ln      = nullptr;
    std::vector<GpuVisionBlockPtrs> blocks;
    const bf16_t*                   d_mm_proj_0     = nullptr;
    const bf16_t*                   d_mm_proj_2     = nullptr;
    const bf16_t*                   d_mm_post_norm  = nullptr;
};

inline bool ptrs_contiguous_bf16(const bf16_t* a, size_t a_elems, const bf16_t* b) noexcept {
    return (a != nullptr) && (b != nullptr) && (a + a_elems == b);
}

} // namespace

/* ============================================================================
 * 3. `GpuRunnerHandle` — Complete 93-Layer `sm_121a` Execution Engine
 * ============================================================================ */

struct GpuRunnerHandle {
    int                           device_ordinal = 0;
    s16_init_cfg_t                init_cfg{};
    S16ModelConfig                cfg{};
    S16ClusterTopology            topo{};
    S16Fabric*                    fabric         = nullptr;
    void*                         coherent_slab  = nullptr;
    DirectSlabLayout              slab_layout{};
    uint64_t                      uma_floor      = S16_GB10_UMA_SAFE_FLOOR_BYTES;
    uint64_t                      pack_digest    = 0ULL;
    bool                          use_cuda_graphs= true;

    S16CudaMultiStreamRuntime     streams;

    /* Weight slabs (`cuMemCreate(DEVICE)` / `cudaMalloc`, full 24 MiB L2 speed!) */
    DeviceWeightSlabAllocator     main_weight_slab;
    DeviceWeightSlabAllocator     dspark_weight_slab;
    DeviceWeightSlabAllocator     aux_weight_slab;
    GpuPackAllocCtx               main_alloc_ctx{};
    GpuPackAllocCtx               dspark_alloc_ctx{};
    pack::PackVmmLoader           main_pack_loader;
    pack::PackVmmLoader           dspark_pack_loader;

    /* Bound device weight pointers */
    const bf16_t*                 d_embed_vocab_shard = nullptr;
    const bf16_t*                 d_out_res_norm      = nullptr;
    const bf16_t*                 d_out_res_proj      = nullptr;
    const bf16_t*                 d_final_norm        = nullptr;
    const bf16_t*                 d_lm_head_shard     = nullptr;
    mxfp4_e2m1x2_t*               d_cert_wt_packed    = nullptr;
    ue8m0_t*                      d_cert_wt_scales_rm = nullptr;
    float*                        d_cert_tilde_l2     = nullptr;
    float*                        d_cert_resid_l2     = nullptr;
    std::vector<GpuLayerWeightPtrs> layers;
    GpuDsparkPtrs                 dspark;
    GpuVisionPtrs                 vision;

    /* OwnerCache Paged MLA + Replicated DSA KV Pools on GPU */
    uint32_t                      owned_mla_count     = 0u;
    std::array<int32_t, 64>       mla_ord_to_owned{};
    uint32_t                      max_kv_pages        = 0u;
    uint32_t                      max_pages_per_slot  = 0u;
    uint32_t                      mapped_kv_pages     = 0u;
    bool                          kv_using_elastic_vmm= false;
    ElasticOwnerCacheVmmAllocator mla_elastic_vmm;
    ElasticOwnerCacheVmmAllocator dsa_elastic_vmm;
    DeviceWeightSlabAllocator     mla_fallback_slab;
    DeviceWeightSlabAllocator     dsa_fallback_slab;
    MlaFp8TokenEntry*             d_mla_kv_pool       = nullptr; /* [owned_mla_count, max_pages, 64] */
    DsaIndexKTokenEntry*          d_dsa_kv_pool       = nullptr; /* [num_mla_layers, max_pages, 64] */

    /* GPU KDA State, Delta-Log Pool, Radix Snapshots, & Page Tables */
    uint32_t                      delta_pool_rows     = 0u;
    uint32_t                      max_kda_snaps       = 0u;
    DeviceWeightSlabAllocator     state_slab;
    float*                        d_kda_ssm_state     = nullptr; /* [L_kda, max_slots, H_loc, D, D] */
    bf16_t*                       d_kda_conv_state    = nullptr; /* [L_kda, max_slots, 3, 3, P_loc] */
    bf16_t*                       d_delta_k_bf16      = nullptr; /* [L_kda, pool_rows, H_loc, D] */
    bf16_t*                       d_delta_v_bf16      = nullptr;
    bf16_t*                       d_delta_g_bf16      = nullptr;
    float*                        d_delta_beta_f32    = nullptr; /* [L_kda, pool_rows, H_loc] */
    bf16_t*                       d_raw_qkv_bf16      = nullptr; /* [L_kda, pool_rows, 3, P_loc] */
    bf16_t*                       d_snap_ssm_bf16     = nullptr; /* [max_snaps, L_kda * ssm_per_layer] */
    bf16_t*                       d_snap_conv_bf16    = nullptr; /* [max_snaps, L_kda * conv_per_layer] */
    uint32_t*                     d_slot_page_tables  = nullptr; /* [max_slots, max_pages_per_slot] */
    uint32_t*                     d_slot_seq_lens     = nullptr; /* [max_slots] */

    std::vector<uint32_t>         host_slot_seq_lens;
    std::vector<std::vector<uint32_t>> host_slot_page_tables;
    std::vector<uint32_t>         last_verify_slot_base_row; /* [max_slots] row offset in last verify */
    std::vector<uint32_t>         last_verify_slot_nodes;    /* [max_slots] node count in last verify */
    std::vector<int16_t>          last_verify_parents;       /* [last_num_rows] */

    /* Per-slot GPU Multimodal Visual Embeddings */
    struct SlotVisualGpu {
        DeviceWeightSlabAllocator slab;
        uint32_t                  total_tokens = 0u;
        uint32_t                  cursor       = 0u;
    };
    std::array<SlotVisualGpu, S16_MAX_SLOTS> slot_visuals{};

    /* Dynamic Activation & Scratch Workspace on GPU + Coherent `HOST_NUMA` Collective Arena */
    uint32_t                      act_cap_rows        = 0u;
    uint32_t                      dsa_score_cap_kv    = 0u;
    DeviceWeightSlabAllocator     act_slab;
    DeviceWeightSlabAllocator     dsa_score_slab;
    CoherentHostNumaDirectMrAllocator coll_numa_slab;

    /* Sub-allocated activation pointers (for `act_cap_rows`) */
    WireRowMeta*                  d_row_meta          = nullptr;
    int32_t*                      d_row_visual_idx    = nullptr;
    bf16_t*                       d_visual_batch_rows = nullptr;
    int32_t*                      d_write_kv_slots    = nullptr;
    uint32_t*                     d_row_need_long_dsa = nullptr;
    int32_t*                      d_phys_topk         = nullptr; /* [M, index_topk] */
    int32_t*                      d_logical_topk      = nullptr; /* [M, index_topk] */
    int16_t*                      d_local_parents     = nullptr; /* [M] */

    bf16_t*                       d_x_embed           = nullptr; /* [M, H] */
    bf16_t*                       d_running_p         = nullptr; /* [M, H] */
    bf16_t*                       d_res_bank          = nullptr; /* [M, NB, H] */
    bf16_t*                       d_h_in              = nullptr; /* [M, H] */
    bf16_t*                       d_sublayer_out      = nullptr; /* [M, H] */
    bf16_t*                       d_mix_scratch       = nullptr; /* [M, H] */
    bf16_t*                       d_dspark_planar     = nullptr; /* [num_taps, M, H] */
    bf16_t*                       d_dspark_row_major  = nullptr; /* [M, num_taps * H] */

    float*                        d_proj_f32_scratch  = nullptr; /* [M, max_fused_cols] */
    bf16_t*                       d_q_raw             = nullptr;
    bf16_t*                       d_k_raw             = nullptr;
    bf16_t*                       d_v_raw             = nullptr;
    bf16_t*                       d_g_out             = nullptr;
    bf16_t*                       d_b_raw             = nullptr;
    bf16_t*                       d_fa_full           = nullptr;
    bf16_t*                       d_a_raw             = nullptr;
    float*                        d_q_hat             = nullptr;
    float*                        d_k_hat             = nullptr;
    float*                        d_v_conv            = nullptr;
    float*                        d_g_log             = nullptr;
    float*                        d_beta              = nullptr;
    float*                        d_kda_attn_f32      = nullptr;
    bf16_t*                       d_attn_gated_bf16   = nullptr;

    bf16_t*                       d_cq_raw            = nullptr; /* [M, R_q] */
    bf16_t*                       d_cq_norm           = nullptr; /* [M, R_q] */
    bf16_t*                       d_mla_qb            = nullptr; /* [M, H_loc * D_qk] */
    bf16_t*                       d_mla_kva           = nullptr; /* [M, R_kv + D_pe] */
    bf16_t*                       d_dsa_q_loc         = nullptr; /* [M, H_idx_loc * D_idx] */
    bf16_t*                       d_dsa_q_full        = nullptr; /* [M, H_idx * D_idx] */
    bf16_t*                       d_dsa_k_raw         = nullptr; /* [M, D_idx] */
    bf16_t*                       d_dsa_w_full        = nullptr; /* [M, H_idx] */
    float*                        d_mla_splitk_scratch= nullptr; /* [8, M, H_loc, 8, R_kv+2] */

    bf16_t*                       d_zin_all           = nullptr; /* [M, H_lat] */
    fp8_e4m3_t*                   d_zin_fp8           = nullptr; /* [M, H_lat] */
    ue8m0_t*                      d_zin_scales_rm     = nullptr; /* [M, H_lat / 32] */
    uint16_t*                     d_topk_ids          = nullptr; /* [M, top_k] */
    float*                        d_topk_weights      = nullptr; /* [M, top_k] */
    int32_t*                      d_exp_offsets       = nullptr; /* [E_loc + 1] */
    int32_t*                      d_exp_rows          = nullptr; /* [M * top_k] */
    int32_t*                      d_exp_kslots        = nullptr; /* [M * top_k] */
    float*                        d_exp_rweights      = nullptr; /* [M * top_k] */
    uint16_t*                     d_lpt_active_exps   = nullptr; /* [E_loc] */
    uint32_t*                     d_num_active_exps   = nullptr; /* [1] */
    fp8_e4m3_t*                   d_moe_inter_fp8     = nullptr; /* [M * top_k, I_exp_loc] */
    ue8m0_t*                      d_moe_inter_scales  = nullptr; /* [M * top_k, I_exp_loc / 32] */
    bf16_t*                       d_moe_pair_out      = nullptr; /* [M, top_k, H_lat] */
    uint32_t*                     d_moe_work_counters = nullptr; /* [4] */
    bf16_t*                       d_znorm_all         = nullptr; /* [M, H_lat] */
    bf16_t*                       d_znorm_slice       = nullptr; /* [M, H_lat / W] */
    bf16_t*                       d_ffn_gu_bf16       = nullptr; /* [M, 2 * max(I_dense_loc, I_sh_loc)] */
    bf16_t*                       d_ffn_act_bf16      = nullptr; /* [M, max(I_dense_loc, I_sh_loc)] */
    float*                        d_shared_out_f32    = nullptr; /* [M, H] isolated shared_stream output */
    float*                        d_router_logits_f32 = nullptr; /* [M, E] isolated fused router logits */

    bf16_t*                       d_h_final           = nullptr; /* [M, H] */
    float*                        d_local_logits      = nullptr; /* [M, V_loc] */
    float*                        d_cert_ub_scratch   = nullptr; /* [M, V_loc] */
    int32_t*                      d_cert_survivors    = nullptr; /* [M, V_loc] */
    uint32_t*                     d_cert_surv_counts  = nullptr; /* [M] */
    float*                        d_cert_thresholds   = nullptr; /* [M] */
    int32_t*                      d_cert_best_ids     = nullptr; /* [M] */
    float*                        d_cert_best_scores  = nullptr; /* [M] */

    /* Sharded GPU Tree-Verify & DSpark Device Buffers */
    WireTreeCmd*                  d_verify_cmd        = nullptr;
    uint32_t*                     d_verify_gen_counts = nullptr; /* [V_loc] */
    uint32_t*                     d_verify_gram_bits  = nullptr; /* [32, ceil(V_loc/32)] */
    uint8_t*                      d_verify_gram_armed = nullptr; /* [32] */
    uint8_t*                      d_verify_gram_any   = nullptr; /* [32] */

    /* Coherent `HOST_NUMA` TX / RX Staging Pointers */
    uint8_t*                      h_coll_tx           = nullptr;
    uint8_t*                      h_coll_rx           = nullptr;
    size_t                        coll_half_bytes     = 0u;

    uint32_t                      last_forward_rows   = 0u;
    float                         last_gpu_compute_us = 0.0f;
    float                         last_rdma_coll_us   = 0.0f;

    bool ensure_kv_pages_mapped(uint32_t highest_pid);
    bool ensure_activation_workspace(uint32_t needed_rows);
    bool ensure_dsa_score_scratch(uint32_t max_kv_len);
    bool upload_seeded_synthetic_weights(uint64_t seed, std::string* out_err);
    bool bind_loaded_pack_weights(std::string* out_err);
};

/* ============================================================================
 * 4. Workspace & Elastic VMM Sizing Helpers
 * ============================================================================ */

bool GpuRunnerHandle::ensure_kv_pages_mapped(uint32_t highest_pid) {
    if (!kv_using_elastic_vmm) return true;
    const uint32_t need_pages = std::min<uint32_t>(max_kv_pages, highest_pid + 64u);
    if (need_pages <= mapped_kv_pages) return true;

    if (owned_mla_count > 0u) {
        /* Because layout is `[owned_mla_count, max_kv_pages, 64]`, map all `owned_mla_count` planes
         * up through `max_kv_pages` when first growing beyond initial pages so strided layer indexing
         * hits mapped physical 2 MiB slabs across every owned layer! */
        const size_t full_mla_bytes =
            static_cast<size_t>(owned_mla_count) * max_kv_pages * kKvPageTokens * sizeof(MlaFp8TokenEntry);
        if (!mla_elastic_vmm.resize_mapped_bytes(full_mla_bytes, uma_floor)) {
            return false;
        }
    }
    if (cfg.num_mla_layers > 0u) {
        const size_t full_dsa_bytes =
            static_cast<size_t>(cfg.num_mla_layers) * max_kv_pages * kKvPageTokens * sizeof(DsaIndexKTokenEntry);
        if (!dsa_elastic_vmm.resize_mapped_bytes(full_dsa_bytes, uma_floor)) {
            return false;
        }
    }
    mapped_kv_pages = max_kv_pages;
    return true;
}

bool GpuRunnerHandle::ensure_dsa_score_scratch(uint32_t max_kv_len) {
    if (max_kv_len <= dsa_score_cap_kv) return true;
    const uint32_t new_cap = ((max_kv_len + 4095u) / 4096u) * 4096u;
    if (!dsa_score_slab.allocate(static_cast<size_t>(new_cap) * sizeof(float), device_ordinal, uma_floor)) {
        return false;
    }
    dsa_score_cap_kv = new_cap;
    return true;
}

bool GpuRunnerHandle::ensure_activation_workspace(uint32_t needed_rows) {
    if (needed_rows <= act_cap_rows && act_slab.data() != nullptr && coll_numa_slab.base_ptr() != nullptr) {
        return true;
    }

    /* Invalidate any captured CUDA graphs since workspace base pointers are reallocating */
    streams.invalidate_all_graphs();

    const uint32_t M          = std::max<uint32_t>(needed_rows, 64u);
    const uint32_t W          = std::max<uint32_t>(1u, init_cfg.world_size);
    const uint32_t H          = cfg.hidden_size;
    const uint32_t V          = cfg.vocab_size;
    const uint32_t V_loc      = V / W;
    const uint32_t NB         = cfg.attn_res_num_blocks;
    const uint32_t num_taps   = std::max<uint32_t>(1u, cfg.dspark_num_taps);
    const uint32_t H_kda_loc  = cfg.kda_num_heads / W;
    const uint32_t P_kda_loc  = H_kda_loc * cfg.kda_head_dim;
    const uint32_t Rf         = cfg.kda_forget_rank;
    const uint32_t H_mla_loc  = cfg.mla_num_heads / W;
    const uint32_t D_qk       = cfg.mla_qk_head_dim();
    const uint32_t O_mla_loc  = H_mla_loc * cfg.v_head_dim;
    const uint32_t Rq         = cfg.q_lora_rank;
    const uint32_t Rkv        = cfg.kv_lora_rank;
    const uint32_t Kva_dim    = cfg.mla_kv_a_dim();
    const uint32_t Hidx       = cfg.dsa_index_num_heads;
    const uint32_t Hidx_loc   = Hidx / W;
    const uint32_t Didx       = cfg.dsa_index_head_dim;
    const uint32_t TopK_dsa   = std::max<uint32_t>(1u, cfg.dsa_index_topk);
    const uint32_t E          = cfg.num_experts;
    const uint32_t E_loc      = E / std::max<uint32_t>(1u, init_cfg.ep_size);
    const uint32_t TopK_moe   = std::max<uint32_t>(1u, cfg.num_experts_per_token);
    const uint32_t H_lat      = cfg.routed_expert_hidden_size;
    const uint32_t Hlat_loc   = H_lat / W;
    const uint32_t I_exp_loc  = cfg.moe_intermediate_size / std::max<uint32_t>(1u, init_cfg.moe_tp_size);
    const uint32_t I_ffn_max  = std::max<uint32_t>(cfg.intermediate_size / W, cfg.shared_intermediate_size / W);
    const uint32_t P_attn_max = std::max<uint32_t>(P_kda_loc, O_mla_loc);

    uint32_t max_fused_cols = 4u * P_kda_loc + H_kda_loc + (Rf / W);
    max_fused_cols = std::max<uint32_t>(max_fused_cols, (Rq / W) + Didx + Hidx + O_mla_loc + Kva_dim);
    max_fused_cols = std::max<uint32_t>(max_fused_cols, H_mla_loc * D_qk + Hidx_loc * Didx);
    max_fused_cols = std::max<uint32_t>(max_fused_cols, Hlat_loc + E);
    max_fused_cols = std::max<uint32_t>(max_fused_cols, 2u * I_ffn_max);
    max_fused_cols = std::max<uint32_t>(max_fused_cols, H);

    const uint32_t gram_words_loc = (V_loc + 31u) / 32u;

    auto layout_pass = [&](SlabSubAllocator& sub) {
        d_row_meta           = sub.alloc<WireRowMeta>(M);
        d_row_visual_idx     = sub.alloc<int32_t>(M);
        d_visual_batch_rows  = sub.alloc<bf16_t>(static_cast<size_t>(M) * H);
        d_write_kv_slots     = sub.alloc<int32_t>(M);
        d_row_need_long_dsa  = sub.alloc<uint32_t>(M);
        d_phys_topk          = sub.alloc<int32_t>(static_cast<size_t>(M) * TopK_dsa);
        d_logical_topk       = sub.alloc<int32_t>(static_cast<size_t>(M) * TopK_dsa);
        d_local_parents      = sub.alloc<int16_t>(M);

        d_x_embed            = sub.alloc<bf16_t>(static_cast<size_t>(M) * H);
        d_running_p          = sub.alloc<bf16_t>(static_cast<size_t>(M) * H);
        d_res_bank           = sub.alloc<bf16_t>(static_cast<size_t>(M) * NB * H);
        d_h_in               = sub.alloc<bf16_t>(static_cast<size_t>(M) * H);
        d_sublayer_out       = sub.alloc<bf16_t>(static_cast<size_t>(M) * H);
        d_mix_scratch        = sub.alloc<bf16_t>(static_cast<size_t>(M) * H);
        d_dspark_planar      = sub.alloc<bf16_t>(static_cast<size_t>(num_taps) * M * H);
        d_dspark_row_major   = sub.alloc<bf16_t>(static_cast<size_t>(M) * num_taps * H);

        d_proj_f32_scratch   = sub.alloc<float>(static_cast<size_t>(M) * max_fused_cols);
        d_q_raw              = sub.alloc<bf16_t>(static_cast<size_t>(M) * P_kda_loc);
        d_k_raw              = sub.alloc<bf16_t>(static_cast<size_t>(M) * P_kda_loc);
        d_v_raw              = sub.alloc<bf16_t>(static_cast<size_t>(M) * P_kda_loc);
        d_g_out              = sub.alloc<bf16_t>(static_cast<size_t>(M) * P_attn_max);
        d_b_raw              = sub.alloc<bf16_t>(static_cast<size_t>(M) * H_kda_loc);
        d_fa_full            = sub.alloc<bf16_t>(static_cast<size_t>(M) * Rf);
        d_a_raw              = sub.alloc<bf16_t>(static_cast<size_t>(M) * P_kda_loc);
        d_q_hat              = sub.alloc<float>(static_cast<size_t>(M) * P_kda_loc);
        d_k_hat              = sub.alloc<float>(static_cast<size_t>(M) * P_kda_loc);
        d_v_conv             = sub.alloc<float>(static_cast<size_t>(M) * P_kda_loc);
        d_g_log              = sub.alloc<float>(static_cast<size_t>(M) * P_kda_loc);
        d_beta               = sub.alloc<float>(static_cast<size_t>(M) * H_kda_loc);
        d_kda_attn_f32       = sub.alloc<float>(static_cast<size_t>(M) * P_kda_loc);
        d_attn_gated_bf16    = sub.alloc<bf16_t>(static_cast<size_t>(M) * P_attn_max);

        d_cq_raw             = sub.alloc<bf16_t>(static_cast<size_t>(M) * Rq);
        d_cq_norm            = sub.alloc<bf16_t>(static_cast<size_t>(M) * Rq);
        d_mla_qb             = sub.alloc<bf16_t>(static_cast<size_t>(M) * H_mla_loc * D_qk);
        d_mla_kva            = sub.alloc<bf16_t>(static_cast<size_t>(M) * Kva_dim);
        d_dsa_q_loc          = sub.alloc<bf16_t>(static_cast<size_t>(M) * Hidx_loc * Didx);
        d_dsa_q_full         = sub.alloc<bf16_t>(static_cast<size_t>(M) * Hidx * Didx);
        d_dsa_k_raw          = sub.alloc<bf16_t>(static_cast<size_t>(M) * Didx);
        d_dsa_w_full         = sub.alloc<bf16_t>(static_cast<size_t>(M) * Hidx);
        const uint32_t ways  = (W == 16u) ? 8u : 1u;
        d_mla_splitk_scratch = sub.alloc<float>(
            static_cast<size_t>(ways) * M * H_mla_loc * kernels::kMlaSplitK * (Rkv + 2u));

        d_zin_all            = sub.alloc<bf16_t>(static_cast<size_t>(M) * H_lat);
        d_zin_fp8            = sub.alloc<fp8_e4m3_t>(static_cast<size_t>(M) * H_lat);
        d_zin_scales_rm      = sub.alloc<ue8m0_t>(static_cast<size_t>(M) * (H_lat / 32u));
        d_topk_ids           = sub.alloc<uint16_t>(static_cast<size_t>(M) * TopK_moe);
        d_topk_weights       = sub.alloc<float>(static_cast<size_t>(M) * TopK_moe);
        d_exp_offsets        = sub.alloc<int32_t>(E_loc + 1u);
        d_exp_rows           = sub.alloc<int32_t>(static_cast<size_t>(M) * TopK_moe);
        d_exp_kslots         = sub.alloc<int32_t>(static_cast<size_t>(M) * TopK_moe);
        d_exp_rweights       = sub.alloc<float>(static_cast<size_t>(M) * TopK_moe);
        d_lpt_active_exps    = sub.alloc<uint16_t>(std::max<uint32_t>(1u, E_loc));
        d_num_active_exps    = sub.alloc<uint32_t>(4u);
        d_moe_inter_fp8      = sub.alloc<fp8_e4m3_t>(static_cast<size_t>(M) * TopK_moe * I_exp_loc);
        d_moe_inter_scales   = sub.alloc<ue8m0_t>(static_cast<size_t>(M) * TopK_moe * (I_exp_loc / 32u));
        d_moe_pair_out       = sub.alloc<bf16_t>(static_cast<size_t>(M) * TopK_moe * H_lat);
        d_moe_work_counters  = sub.alloc<uint32_t>(8u);
        d_znorm_all          = sub.alloc<bf16_t>(static_cast<size_t>(M) * H_lat);
        d_znorm_slice        = sub.alloc<bf16_t>(static_cast<size_t>(M) * Hlat_loc);
        d_ffn_gu_bf16        = sub.alloc<bf16_t>(static_cast<size_t>(M) * 2u * I_ffn_max);
        d_ffn_act_bf16       = sub.alloc<bf16_t>(static_cast<size_t>(M) * I_ffn_max);
        d_shared_out_f32     = sub.alloc<float>(static_cast<size_t>(M) * H);
        d_router_logits_f32  = sub.alloc<float>(static_cast<size_t>(M) * std::max<uint32_t>(1u, E));

        d_h_final            = sub.alloc<bf16_t>(static_cast<size_t>(M) * H);
        d_local_logits       = sub.alloc<float>(static_cast<size_t>(M) * V_loc);
        d_cert_ub_scratch    = sub.alloc<float>(static_cast<size_t>(M) * V_loc);
        d_cert_survivors     = sub.alloc<int32_t>(static_cast<size_t>(M) * V_loc);
        d_cert_surv_counts   = sub.alloc<uint32_t>(M);
        d_cert_thresholds    = sub.alloc<float>(M);
        d_cert_best_ids      = sub.alloc<int32_t>(M);
        d_cert_best_scores   = sub.alloc<float>(M);

        d_verify_cmd         = sub.alloc<WireTreeCmd>(1u);
        d_verify_gen_counts  = sub.alloc<uint32_t>(V_loc);
        d_verify_gram_bits   = sub.alloc<uint32_t>(32ULL * gram_words_loc);
        d_verify_gram_armed  = sub.alloc<uint8_t>(32u);
        d_verify_gram_any    = sub.alloc<uint8_t>(32u);
    };

    SlabSubAllocator dry_sub;
    layout_pass(dry_sub);
    if (!act_slab.allocate(dry_sub.cursor, device_ordinal, uma_floor)) {
        return false;
    }
    SlabSubAllocator real_sub;
    real_sub.reset(act_slab.data(), act_slab.size());
    layout_pass(real_sub);

    /* Coherent HOST_NUMA collective staging (covers `[2 * M * H]` FP32, `8 * [M, H_loc, 576]` FP32,
     * and full-vocab `[M, V]` FP32 AllGather when probes are active) */
    size_t need_half = static_cast<size_t>(M) * 2u * H * sizeof(float);
    need_half = std::max<size_t>(need_half, static_cast<size_t>(M) * 8u * H_mla_loc * Kva_dim * sizeof(float));
    need_half = std::max<size_t>(need_half, static_cast<size_t>(M) * H_lat * sizeof(float));
    need_half = std::max<size_t>(need_half, static_cast<size_t>(M) * TopK_moe * (H_lat + H_lat / 32u + 32u));
    if (init_cfg.init_flags & (S16_INIT_FLAG_MICRO_16RANK | S16_INIT_FLAG_MINI_GOLDEN)) {
        need_half = std::max<size_t>(need_half, static_cast<size_t>(M) * V * sizeof(float));
    } else {
        need_half = std::max<size_t>(need_half, 8ULL * V * sizeof(float));
    }
    need_half = align_up_sz(std::max<size_t>(need_half, 4ULL << 20), 4096u);

    if (need_half > coll_half_bytes || coll_numa_slab.base_ptr() == nullptr) {
        if (!coll_numa_slab.allocate_raw_coherent(2u * need_half, device_ordinal, 0)) {
            return false;
        }
        coll_half_bytes = need_half;
        h_coll_tx       = static_cast<uint8_t*>(coll_numa_slab.base_ptr());
        h_coll_rx       = h_coll_tx + coll_half_bytes;
    }

    act_cap_rows = M;
    return true;
}

/* ============================================================================
 * 5. Seeded Synthetic Weight Upload & `.s16p` / `part16` Device Pointer Binding
 * ============================================================================ */

bool GpuRunnerHandle::upload_seeded_synthetic_weights(uint64_t seed, std::string* out_err) {
    /* Generates exact ShardedModelWeights::init_from_seed tensors on host and streams into
     * PackWriter -> DeviceWeightSlabAllocator so GPU & CPU share 0-bit identical weights! */
    engine::ShardedModelWeights sw;
    sw.init_from_seed(
        cfg, init_cfg.rank, init_cfg.world_size, init_cfg.ep_size, init_cfg.moe_tp_size, seed);
    pack_digest = sw.pack_digest;

    const uint32_t W          = init_cfg.world_size;
    const uint32_t R          = init_cfg.rank;
    const uint32_t H          = cfg.hidden_size;
    const uint32_t V_loc      = cfg.vocab_size / W;
    const uint32_t ep_rank    = R / init_cfg.moe_tp_size;
    const uint32_t moe_tp_idx = R % init_cfg.moe_tp_size;

    uint32_t pflags = S16_PACK_FLAG_W13_STACKED | S16_PACK_FLAG_SFATOM_SWIZZLED;
    if (W == 16u) pflags |= S16_PACK_FLAG_OWNER_CACHE_8;
    if (cfg.has_dspark) pflags |= S16_PACK_FLAG_HAS_DSPARK;
    if (cfg.has_vision) pflags |= S16_PACK_FLAG_HAS_VISION;

    pack::PackWriter pw;
    pw.reset(W, R, init_cfg.ep_size, ep_rank, init_cfg.moe_tp_size, moe_tp_idx,
             cfg.num_hidden_layers, H, cfg.num_experts, pflags);

    auto add_bf16 = [&](const std::string& nm, s16_section_t sec, int32_t L,
                        const std::vector<bf16_t>& v, uint64_t r0, uint64_t c0, uint32_t fl) {
        const uint64_t sh[4]  = {r0, c0, 0, 0};
        const uint64_t gsh[2] = {r0, c0};
        return pw.add_tensor(nm, S16_DTYPE_BF16, sec, L, -1, (c0 > 0u ? 2u : 1u),
                             sh, gsh, fl, v.data(), v.size() * sizeof(bf16_t));
    };
    auto add_f32 = [&](const std::string& nm, s16_section_t sec, int32_t L,
                       const std::vector<float>& v, uint64_t r0, uint64_t c0, uint32_t fl) {
        const uint64_t sh[4]  = {r0, c0, 0, 0};
        const uint64_t gsh[2] = {r0, c0};
        return pw.add_tensor(nm, S16_DTYPE_F32, sec, L, -1, (c0 > 0u ? 2u : 1u),
                             sh, gsh, fl, v.data(), v.size() * sizeof(float));
    };

    if (!add_bf16(pack::k31_tensor_name(S16_PAT_EMBED_TOKENS), S16_SEC_EMBED, -1, sw.embed_vocab_shard, V_loc, H, S16_TENSOR_FLAG_TP_ROW_SHARD) ||
        !add_bf16(pack::k31_tensor_name(S16_PAT_OUTPUT_ATTN_RES_NORM), S16_SEC_NORM_ATTNRES, -1, sw.output_attn_res_norm, H, 0u, S16_TENSOR_FLAG_REPLICATED) ||
        !add_bf16(pack::k31_tensor_name(S16_PAT_OUTPUT_ATTN_RES_PROJ), S16_SEC_NORM_ATTNRES, -1, sw.output_attn_res_proj, 1u, H, S16_TENSOR_FLAG_REPLICATED) ||
        !add_bf16(pack::k31_tensor_name(S16_PAT_FINAL_NORM), S16_SEC_NORM_ATTNRES, -1, sw.final_norm, H, 0u, S16_TENSOR_FLAG_REPLICATED) ||
        !add_bf16(pack::k31_tensor_name(S16_PAT_LM_HEAD), S16_SEC_LM_HEAD, -1, sw.lm_head_vocab_shard, V_loc, H, S16_TENSOR_FLAG_TP_ROW_SHARD)) {
        if (out_err) *out_err = "Failed packing global synthetic tensors";
        return false;
    }

    for (uint32_t l = 0u; l < cfg.num_hidden_layers; ++l) {
        const auto& ly  = sw.layers[l];
        const int32_t L = static_cast<int32_t>(l);
        if (!add_bf16(pack::k31_tensor_name(S16_PAT_LAYER_INPUT_LAYERNORM, L), S16_SEC_NORM_ATTNRES, L, ly.input_layernorm, H, 0u, S16_TENSOR_FLAG_REPLICATED) ||
            !add_bf16(pack::k31_tensor_name(S16_PAT_LAYER_POST_ATTN_LAYERNORM, L), S16_SEC_NORM_ATTNRES, L, ly.post_attention_layernorm, H, 0u, S16_TENSOR_FLAG_REPLICATED) ||
            !add_bf16(pack::k31_tensor_name(S16_PAT_LAYER_SELF_ATTN_RES_NORM, L), S16_SEC_NORM_ATTNRES, L, ly.self_attn_res_norm, H, 0u, S16_TENSOR_FLAG_REPLICATED) ||
            !add_bf16(pack::k31_tensor_name(S16_PAT_LAYER_SELF_ATTN_RES_PROJ, L), S16_SEC_NORM_ATTNRES, L, ly.self_attn_res_proj, 1u, H, S16_TENSOR_FLAG_REPLICATED) ||
            !add_bf16(pack::k31_tensor_name(S16_PAT_LAYER_MLP_RES_NORM, L), S16_SEC_NORM_ATTNRES, L, ly.mlp_res_norm, H, 0u, S16_TENSOR_FLAG_REPLICATED) ||
            !add_bf16(pack::k31_tensor_name(S16_PAT_LAYER_MLP_RES_PROJ, L), S16_SEC_NORM_ATTNRES, L, ly.mlp_res_proj, 1u, H, S16_TENSOR_FLAG_REPLICATED)) {
            return false;
        }

        if (cfg.is_kda_layer(l)) {
            const uint32_t H_loc = cfg.kda_num_heads / W;
            const uint32_t D_kda = cfg.kda_head_dim;
            const uint32_t P_loc = H_loc * D_kda;
            const uint32_t Rf    = cfg.kda_forget_rank;
            std::vector<float> on_f32(D_kda);
            for (uint32_t d = 0u; d < D_kda; ++d) on_f32[d] = ly.kda_o_norm[d].to_float();

            if (!add_bf16(pack::k31_tensor_name(S16_PAT_KDA_Q_PROJ, L), S16_SEC_ATTN_KDA, L, ly.kda_q_proj, P_loc, H, S16_TENSOR_FLAG_TP_ROW_SHARD) ||
                !add_bf16(pack::k31_tensor_name(S16_PAT_KDA_K_PROJ, L), S16_SEC_ATTN_KDA, L, ly.kda_k_proj, P_loc, H, S16_TENSOR_FLAG_TP_ROW_SHARD) ||
                !add_bf16(pack::k31_tensor_name(S16_PAT_KDA_V_PROJ, L), S16_SEC_ATTN_KDA, L, ly.kda_v_proj, P_loc, H, S16_TENSOR_FLAG_TP_ROW_SHARD) ||
                !add_bf16(pack::k31_tensor_name(S16_PAT_ATTN_G_PROJ, L), S16_SEC_ATTN_KDA, L, ly.attn_g_proj, P_loc, H, S16_TENSOR_FLAG_TP_ROW_SHARD) ||
                !add_bf16(pack::k31_tensor_name(S16_PAT_KDA_B_PROJ, L), S16_SEC_ATTN_KDA, L, ly.kda_b_proj, H_loc, H, S16_TENSOR_FLAG_TP_ROW_SHARD) ||
                !add_bf16(pack::k31_tensor_name(S16_PAT_KDA_F_A_PROJ, L), S16_SEC_ATTN_KDA, L, ly.kda_f_a_proj, Rf / W, H, S16_TENSOR_FLAG_TP_ROW_SHARD) ||
                !add_bf16(pack::k31_tensor_name(S16_PAT_KDA_F_B_PROJ, L), S16_SEC_ATTN_KDA, L, ly.kda_f_b_proj, P_loc, Rf, S16_TENSOR_FLAG_TP_ROW_SHARD) ||
                !add_bf16(pack::k31_tensor_name(S16_PAT_ATTN_O_PROJ, L), S16_SEC_ATTN_KDA, L, ly.attn_o_proj, H, P_loc, S16_TENSOR_FLAG_TP_COL_SHARD) ||
                !add_f32(pack::k31_tensor_name(S16_PAT_KDA_Q_CONV1D, L), S16_SEC_ATTN_KDA, L, ly.kda_q_conv1d, P_loc, cfg.kda_short_conv_kernel, S16_TENSOR_FLAG_TP_ROW_SHARD) ||
                !add_f32(pack::k31_tensor_name(S16_PAT_KDA_K_CONV1D, L), S16_SEC_ATTN_KDA, L, ly.kda_k_conv1d, P_loc, cfg.kda_short_conv_kernel, S16_TENSOR_FLAG_TP_ROW_SHARD) ||
                !add_f32(pack::k31_tensor_name(S16_PAT_KDA_V_CONV1D, L), S16_SEC_ATTN_KDA, L, ly.kda_v_conv1d, P_loc, cfg.kda_short_conv_kernel, S16_TENSOR_FLAG_TP_ROW_SHARD) ||
                !add_f32(pack::k31_tensor_name(S16_PAT_KDA_A_LOG, L), S16_SEC_ATTN_KDA, L, ly.kda_a_log, H_loc, 0u, S16_TENSOR_FLAG_TP_ROW_SHARD) ||
                !add_f32(pack::k31_tensor_name(S16_PAT_KDA_DT_BIAS, L), S16_SEC_ATTN_KDA, L, ly.kda_dt_bias, P_loc, 0u, S16_TENSOR_FLAG_TP_ROW_SHARD) ||
                !add_f32(pack::k31_tensor_name(S16_PAT_KDA_O_NORM, L), S16_SEC_ATTN_KDA, L, on_f32, D_kda, 0u, S16_TENSOR_FLAG_REPLICATED)) {
                return false;
            }
        } else {
            const uint32_t H_loc    = cfg.mla_num_heads / W;
            const uint32_t D_qk     = cfg.mla_qk_head_dim();
            const uint32_t D_kvb    = cfg.qk_nope_head_dim + cfg.v_head_dim;
            const uint32_t O_loc    = H_loc * cfg.v_head_dim;
            const uint32_t Rq       = cfg.q_lora_rank;
            const uint32_t Rkv      = cfg.kv_lora_rank;
            const uint32_t Hidx_loc = cfg.dsa_index_num_heads / W;
            const uint32_t Didx     = cfg.dsa_index_head_dim;

            if (!add_bf16(pack::k31_tensor_name(S16_PAT_MLA_Q_A_PROJ, L), S16_SEC_ATTN_MLA, L, ly.mla_q_a_proj, Rq / W, H, S16_TENSOR_FLAG_TP_ROW_SHARD) ||
                !add_bf16(pack::k31_tensor_name(S16_PAT_DSA_WK, L), S16_SEC_ATTN_DSA_INDEXER, L, ly.dsa_wk, Didx, H, S16_TENSOR_FLAG_REPLICATED) ||
                !add_bf16(pack::k31_tensor_name(S16_PAT_DSA_WEIGHTS_PROJ, L), S16_SEC_ATTN_DSA_INDEXER, L, ly.dsa_weights_proj, Hidx_loc, H, S16_TENSOR_FLAG_TP_ROW_SHARD) ||
                !add_bf16(pack::k31_tensor_name(S16_PAT_ATTN_G_PROJ, L), S16_SEC_ATTN_MLA, L, ly.attn_g_proj, O_loc, H, S16_TENSOR_FLAG_TP_ROW_SHARD) ||
                !add_bf16(pack::k31_tensor_name(S16_PAT_MLA_KV_A_PROJ_WITH_MQA, L), S16_SEC_ATTN_MLA, L, ly.mla_kv_a_proj, cfg.mla_kv_a_dim(), H, S16_TENSOR_FLAG_REPLICATED) ||
                !add_bf16(pack::k31_tensor_name(S16_PAT_MLA_Q_B_PROJ, L), S16_SEC_ATTN_MLA, L, ly.mla_q_b_proj, H_loc * D_qk, Rq, S16_TENSOR_FLAG_TP_ROW_SHARD) ||
                !add_bf16(pack::k31_tensor_name(S16_PAT_DSA_WQ_B, L), S16_SEC_ATTN_DSA_INDEXER, L, ly.dsa_wq_b, Hidx_loc * Didx, Rq, S16_TENSOR_FLAG_TP_ROW_SHARD) ||
                !add_bf16(pack::k31_tensor_name(S16_PAT_MLA_Q_A_LAYERNORM, L), S16_SEC_ATTN_MLA, L, ly.mla_q_a_layernorm, Rq, 0u, S16_TENSOR_FLAG_REPLICATED) ||
                !add_bf16(pack::k31_tensor_name(S16_PAT_MLA_KV_A_LAYERNORM, L), S16_SEC_ATTN_MLA, L, ly.mla_kv_a_layernorm, Rkv, 0u, S16_TENSOR_FLAG_REPLICATED) ||
                !add_bf16(pack::k31_tensor_name(S16_PAT_MLA_KV_B_PROJ, L), S16_SEC_ATTN_MLA, L, ly.mla_kv_b_proj, H_loc * D_kvb, Rkv, S16_TENSOR_FLAG_TP_ROW_SHARD) ||
                !add_bf16(pack::k31_tensor_name(S16_PAT_ATTN_O_PROJ, L), S16_SEC_ATTN_MLA, L, ly.attn_o_proj, H, O_loc, S16_TENSOR_FLAG_TP_COL_SHARD) ||
                !add_f32(pack::k31_tensor_name(S16_PAT_DSA_K_NORM_WEIGHT, L), S16_SEC_ATTN_DSA_INDEXER, L, ly.dsa_k_norm_weight, Didx, 0u, S16_TENSOR_FLAG_REPLICATED) ||
                !add_f32(pack::k31_tensor_name(S16_PAT_DSA_K_NORM_BIAS, L), S16_SEC_ATTN_DSA_INDEXER, L, ly.dsa_k_norm_bias, Didx, 0u, S16_TENSOR_FLAG_REPLICATED)) {
                return false;
            }
        }

        if (cfg.is_dense_mlp_layer(l)) {
            const uint32_t I_loc = cfg.intermediate_size / W;
            if (!add_bf16(pack::k31_tensor_name(S16_PAT_DENSE_MLP_GATE_PROJ, L), S16_SEC_MLP_DENSE, L, ly.dense_gate_proj, I_loc, H, S16_TENSOR_FLAG_TP_ROW_SHARD) ||
                !add_bf16(pack::k31_tensor_name(S16_PAT_DENSE_MLP_UP_PROJ, L), S16_SEC_MLP_DENSE, L, ly.dense_up_proj, I_loc, H, S16_TENSOR_FLAG_TP_ROW_SHARD) ||
                !add_bf16(pack::k31_tensor_name(S16_PAT_DENSE_MLP_DOWN_PROJ, L), S16_SEC_MLP_DENSE, L, ly.dense_down_proj, H, I_loc, S16_TENSOR_FLAG_TP_COL_SHARD)) {
                return false;
            }
        } else {
            const uint32_t E        = cfg.num_experts;
            const uint32_t H_lat    = cfg.routed_expert_hidden_size;
            const uint32_t Hlat_loc = H_lat / W;
            const uint32_t Ish_loc  = cfg.shared_intermediate_size / W;
            const uint32_t I_exp_loc= cfg.moe_intermediate_size / init_cfg.moe_tp_size;
            const uint32_t kb_13    = H_lat / 32u;
            const uint32_t kb_2     = I_exp_loc / 32u;

            if (!add_bf16(pack::k31_tensor_name(S16_PAT_MOE_ROUTED_DOWN_PROJ, L), S16_SEC_MOE_ROUTER_LATENT, L, ly.moe_routed_down_proj, Hlat_loc, H, S16_TENSOR_FLAG_TP_ROW_SHARD) ||
                !add_bf16(pack::k31_tensor_name(S16_PAT_MOE_GATE_WEIGHT, L), S16_SEC_MOE_ROUTER_LATENT, L, ly.moe_gate_weight, E, H, S16_TENSOR_FLAG_REPLICATED) ||
                !add_f32(pack::k31_tensor_name(S16_PAT_MOE_E_SCORE_CORRECTION_BIAS, L), S16_SEC_MOE_ROUTER_LATENT, L, ly.moe_e_score_corr_bias, E, 0u, S16_TENSOR_FLAG_REPLICATED) ||
                !add_bf16(pack::k31_tensor_name(S16_PAT_MOE_ROUTED_NORM, L), S16_SEC_MOE_ROUTER_LATENT, L, ly.moe_routed_norm, H_lat, 0u, S16_TENSOR_FLAG_REPLICATED) ||
                !add_bf16(pack::k31_tensor_name(S16_PAT_MOE_ROUTED_UP_PROJ, L), S16_SEC_MOE_ROUTER_LATENT, L, ly.moe_routed_up_proj, H, Hlat_loc, S16_TENSOR_FLAG_TP_COL_SHARD) ||
                !add_bf16(pack::k31_tensor_name(S16_PAT_MOE_SHARED_GATE_PROJ, L), S16_SEC_MOE_SHARED, L, ly.moe_shared_gate_proj, Ish_loc, H, S16_TENSOR_FLAG_TP_ROW_SHARD) ||
                !add_bf16(pack::k31_tensor_name(S16_PAT_MOE_SHARED_UP_PROJ, L), S16_SEC_MOE_SHARED, L, ly.moe_shared_up_proj, Ish_loc, H, S16_TENSOR_FLAG_TP_ROW_SHARD) ||
                !add_bf16(pack::k31_tensor_name(S16_PAT_MOE_SHARED_DOWN_PROJ, L), S16_SEC_MOE_SHARED, L, ly.moe_shared_down_proj, H, Ish_loc, S16_TENSOR_FLAG_TP_COL_SHARD)) {
                return false;
            }

            /* Contiguous 4-array expert layout per layer */
            for (uint32_t le = 0u; le < ly.local_expert_count; ++le) {
                const int32_t ge = static_cast<int32_t>(ly.local_expert_begin + le);
                const auto& ex   = ly.local_experts[le];
                std::vector<mxfp4_e2m1x2_t> w13_pk(ex.w1_packed);
                w13_pk.insert(w13_pk.end(), ex.w3_packed.begin(), ex.w3_packed.end());
                const uint64_t sh[4]  = {2ULL * I_exp_loc, H_lat / 2u, 0, 0};
                const uint64_t gsh[2] = {2ULL * cfg.moe_intermediate_size, H_lat / 2u};
                if (!pw.add_tensor(pack::k31_stacked_w13_name(L, ge, false), S16_DTYPE_MXFP4_E2M1X2,
                                   S16_SEC_MOE_ROUTED_MXFP4, L, ge, 2u, sh, gsh, S16_TENSOR_FLAG_EP_SHARD,
                                   w13_pk.data(), w13_pk.size())) {
                    return false;
                }
            }
            for (uint32_t le = 0u; le < ly.local_expert_count; ++le) {
                const int32_t ge = static_cast<int32_t>(ly.local_expert_begin + le);
                const auto& ex   = ly.local_experts[le];
                std::vector<ue8m0_t> s13_rm(ex.w1_scale);
                s13_rm.insert(s13_rm.end(), ex.w3_scale.begin(), ex.w3_scale.end());
                std::vector<ue8m0_t> s13_sf(SfAtom32x4::swizzled_size_bytes(2u * I_exp_loc, kb_13));
                SfAtom32x4::swizzle_scales(s13_rm.data(), 2u * I_exp_loc, kb_13, s13_sf.data());
                const uint64_t sh[4]  = {2ULL * I_exp_loc, kb_13, 0, 0};
                const uint64_t gsh[2] = {2ULL * cfg.moe_intermediate_size, kb_13};
                if (!pw.add_tensor(pack::k31_stacked_w13_name(L, ge, true), S16_DTYPE_UE8M0_SFATOM,
                                   S16_SEC_MOE_ROUTED_MXFP4, L, ge, 2u, sh, gsh,
                                   S16_TENSOR_FLAG_EP_SHARD | S16_TENSOR_FLAG_SFATOM_32X4,
                                   s13_sf.data(), s13_sf.size())) {
                    return false;
                }
            }
            for (uint32_t le = 0u; le < ly.local_expert_count; ++le) {
                const int32_t ge = static_cast<int32_t>(ly.local_expert_begin + le);
                const auto& ex   = ly.local_experts[le];
                const uint64_t sh[4]  = {H_lat, I_exp_loc / 2u, 0, 0};
                const uint64_t gsh[2] = {H_lat, cfg.moe_intermediate_size / 2u};
                if (!pw.add_tensor(pack::k31_tensor_name(S16_PAT_MOE_EXPERT_W2_PACKED, L, ge),
                                   S16_DTYPE_MXFP4_E2M1X2, S16_SEC_MOE_ROUTED_MXFP4, L, ge, 2u,
                                   sh, gsh, S16_TENSOR_FLAG_EP_SHARD,
                                   ex.w2_packed.data(), ex.w2_packed.size())) {
                    return false;
                }
            }
            for (uint32_t le = 0u; le < ly.local_expert_count; ++le) {
                const int32_t ge = static_cast<int32_t>(ly.local_expert_begin + le);
                const auto& ex   = ly.local_experts[le];
                std::vector<ue8m0_t> s2_sf(SfAtom32x4::swizzled_size_bytes(H_lat, kb_2));
                SfAtom32x4::swizzle_scales(ex.w2_scale.data(), H_lat, kb_2, s2_sf.data());
                const uint64_t sh[4]  = {H_lat, kb_2, 0, 0};
                const uint64_t gsh[2] = {H_lat, cfg.moe_intermediate_size / 32u};
                if (!pw.add_tensor(pack::k31_tensor_name(S16_PAT_MOE_EXPERT_W2_SCALE, L, ge),
                                   S16_DTYPE_UE8M0_SFATOM, S16_SEC_MOE_ROUTED_MXFP4, L, ge, 2u,
                                   sh, gsh, S16_TENSOR_FLAG_EP_SHARD | S16_TENSOR_FLAG_SFATOM_32X4,
                                   s2_sf.data(), s2_sf.size())) {
                    return false;
                }
            }
        }
    }

    if (cfg.has_dspark) {
        const uint32_t H_d  = cfg.dspark_hidden_size;
        const uint32_t Floc = cfg.dspark_fusion_in_dim() / W;
        const uint32_t Qloc = (cfg.dspark_num_q_heads / W) * cfg.dspark_head_dim;
        const uint32_t Kloc = (cfg.dspark_num_kv_heads / W) * cfg.dspark_head_dim;
        const uint32_t HD   = cfg.dspark_head_dim;
        const uint32_t Iloc = cfg.dspark_intermediate_size / W;
        const uint32_t MR   = cfg.dspark_markov_rank;
        std::vector<bf16_t> bvec = {sw.dspark.conf_proj_bias};

        if (!add_bf16(pack::dspark_tensor_name(S16_DSPARK_PAT_FC_WEIGHT, -1, true), S16_SEC_DSPARK, -1, sw.dspark.fc_col_shard, H_d, Floc, S16_TENSOR_FLAG_TP_COL_SHARD) ||
            !add_bf16(pack::dspark_tensor_name(S16_DSPARK_PAT_HIDDEN_NORM_WEIGHT, -1, true), S16_SEC_DSPARK, -1, sw.dspark.hidden_norm, H_d, 0u, S16_TENSOR_FLAG_REPLICATED) ||
            !add_bf16(pack::dspark_tensor_name(S16_DSPARK_PAT_FINAL_NORM_WEIGHT, -1, true), S16_SEC_DSPARK, -1, sw.dspark.final_norm, H_d, 0u, S16_TENSOR_FLAG_REPLICATED) ||
            !add_bf16(pack::dspark_tensor_name(S16_DSPARK_PAT_MARKOV_W1_WEIGHT, -1, true), S16_SEC_DSPARK, -1, sw.dspark.markov_w1_vocab, V_loc, MR, S16_TENSOR_FLAG_TP_ROW_SHARD) ||
            !add_bf16(pack::dspark_tensor_name(S16_DSPARK_PAT_MARKOV_W2_WEIGHT, -1, true), S16_SEC_DSPARK, -1, sw.dspark.markov_w2_vocab, V_loc, MR, S16_TENSOR_FLAG_TP_ROW_SHARD) ||
            !add_bf16(pack::dspark_tensor_name(S16_DSPARK_PAT_CONFIDENCE_PROJ_WEIGHT, -1, true), S16_SEC_DSPARK, -1, sw.dspark.conf_proj_weight, 1u, cfg.dspark_conf_in_dim(), S16_TENSOR_FLAG_REPLICATED) ||
            !add_bf16(pack::dspark_tensor_name(S16_DSPARK_PAT_CONFIDENCE_PROJ_BIAS, -1, true), S16_SEC_DSPARK, -1, bvec, 1u, 0u, S16_TENSOR_FLAG_REPLICATED)) {
            return false;
        }
        for (uint32_t d = 0u; d < cfg.dspark_num_layers; ++d) {
            const int32_t D = static_cast<int32_t>(d);
            const auto& dl  = sw.dspark.layers[d];
            if (!add_bf16(pack::dspark_tensor_name(S16_DSPARK_PAT_LAYER_INPUT_LAYERNORM, D, true), S16_SEC_DSPARK, D, dl.input_layernorm, H_d, 0u, S16_TENSOR_FLAG_REPLICATED) ||
                !add_bf16(pack::dspark_tensor_name(S16_DSPARK_PAT_LAYER_Q_PROJ, D, true), S16_SEC_DSPARK, D, dl.q_proj, Qloc, H_d, S16_TENSOR_FLAG_TP_ROW_SHARD) ||
                !add_bf16(pack::dspark_tensor_name(S16_DSPARK_PAT_LAYER_K_PROJ, D, true), S16_SEC_DSPARK, D, dl.k_proj, Kloc, H_d, S16_TENSOR_FLAG_TP_ROW_SHARD) ||
                !add_bf16(pack::dspark_tensor_name(S16_DSPARK_PAT_LAYER_V_PROJ, D, true), S16_SEC_DSPARK, D, dl.v_proj, Kloc, H_d, S16_TENSOR_FLAG_TP_ROW_SHARD) ||
                !add_bf16(pack::dspark_tensor_name(S16_DSPARK_PAT_LAYER_Q_NORM, D, true), S16_SEC_DSPARK, D, dl.q_norm, HD, 0u, S16_TENSOR_FLAG_REPLICATED) ||
                !add_bf16(pack::dspark_tensor_name(S16_DSPARK_PAT_LAYER_K_NORM, D, true), S16_SEC_DSPARK, D, dl.k_norm, HD, 0u, S16_TENSOR_FLAG_REPLICATED) ||
                !add_bf16(pack::dspark_tensor_name(S16_DSPARK_PAT_LAYER_O_PROJ, D, true), S16_SEC_DSPARK, D, dl.o_proj, H_d, Qloc, S16_TENSOR_FLAG_TP_COL_SHARD) ||
                !add_bf16(pack::dspark_tensor_name(S16_DSPARK_PAT_LAYER_POST_ATTN_LAYERNORM, D, true), S16_SEC_DSPARK, D, dl.post_attention_layernorm, H_d, 0u, S16_TENSOR_FLAG_REPLICATED) ||
                !add_bf16(pack::dspark_tensor_name(S16_DSPARK_PAT_LAYER_MLP_GATE_PROJ, D, true), S16_SEC_DSPARK, D, dl.gate_proj, Iloc, H_d, S16_TENSOR_FLAG_TP_ROW_SHARD) ||
                !add_bf16(pack::dspark_tensor_name(S16_DSPARK_PAT_LAYER_MLP_UP_PROJ, D, true), S16_SEC_DSPARK, D, dl.up_proj, Iloc, H_d, S16_TENSOR_FLAG_TP_ROW_SHARD) ||
                !add_bf16(pack::dspark_tensor_name(S16_DSPARK_PAT_LAYER_MLP_DOWN_PROJ, D, true), S16_SEC_DSPARK, D, dl.down_proj, H_d, Iloc, S16_TENSOR_FLAG_TP_COL_SHARD)) {
                return false;
            }
        }
    }

    if (cfg.has_vision && !sw.vision.patch_embed_proj.empty()) {
        const uint32_t vH   = cfg.vt_hidden_size;
        const uint32_t vI   = cfg.vt_intermediate_size;
        const uint32_t qH   = cfg.vt_qkv_hidden_size;
        const uint32_t pDim = cfg.vt_in_channels * cfg.vt_patch_size * cfg.vt_patch_size;
        const uint32_t pHW  = cfg.vt_pos_height * cfg.vt_pos_width;
        const uint32_t dMM  = cfg.mm_merged_in_dim();

        if (!add_bf16(pack::k31_tensor_name(S16_PAT_VIT_PATCH_EMBED_PROJ), S16_SEC_VISION_VIT, -1, sw.vision.patch_embed_proj, vH, pDim, S16_TENSOR_FLAG_REPLICATED) ||
            !add_bf16(pack::k31_tensor_name(S16_PAT_VIT_PATCH_EMBED_POS_EMB), S16_SEC_VISION_VIT, -1, sw.vision.patch_embed_pos, pHW, vH, S16_TENSOR_FLAG_REPLICATED) ||
            !add_bf16(pack::k31_tensor_name(S16_PAT_VIT_FINAL_LAYERNORM), S16_SEC_VISION_VIT, -1, sw.vision.final_layernorm, vH, 0u, S16_TENSOR_FLAG_REPLICATED) ||
            !add_bf16(pack::k31_tensor_name(S16_PAT_MM_PROJ_0_WEIGHT), S16_SEC_MM_PROJECTOR, -1, sw.vision.mm_proj_0, dMM, dMM, S16_TENSOR_FLAG_REPLICATED) ||
            !add_bf16(pack::k31_tensor_name(S16_PAT_MM_PROJ_2_WEIGHT), S16_SEC_MM_PROJECTOR, -1, sw.vision.mm_proj_2, H, dMM, S16_TENSOR_FLAG_REPLICATED) ||
            !add_bf16(pack::k31_tensor_name(S16_PAT_MM_POST_NORM_WEIGHT), S16_SEC_MM_PROJECTOR, -1, sw.vision.mm_post_norm, H, 0u, S16_TENSOR_FLAG_REPLICATED)) {
            return false;
        }
        for (uint32_t b = 0u; b < cfg.vt_num_hidden_layers; ++b) {
            const int32_t B = static_cast<int32_t>(b);
            const auto& blk = sw.vision.blocks[b];
            if (!add_bf16(pack::k31_tensor_name(S16_PAT_VIT_BLOCK_NORM0, B), S16_SEC_VISION_VIT, B, blk.norm0, vH, 0u, S16_TENSOR_FLAG_REPLICATED) ||
                !add_bf16(pack::k31_tensor_name(S16_PAT_VIT_BLOCK_NORM1, B), S16_SEC_VISION_VIT, B, blk.norm1, vH, 0u, S16_TENSOR_FLAG_REPLICATED) ||
                !add_bf16(pack::k31_tensor_name(S16_PAT_VIT_BLOCK_WQKV, B), S16_SEC_VISION_VIT, B, blk.wqkv, 3u * qH, vH, S16_TENSOR_FLAG_REPLICATED) ||
                !add_bf16(pack::k31_tensor_name(S16_PAT_VIT_BLOCK_WO, B), S16_SEC_VISION_VIT, B, blk.wo, vH, qH, S16_TENSOR_FLAG_REPLICATED) ||
                !add_bf16(pack::k31_tensor_name(S16_PAT_VIT_BLOCK_MLP_FC0, B), S16_SEC_VISION_VIT, B, blk.fc0, vI, vH, S16_TENSOR_FLAG_REPLICATED) ||
                !add_bf16(pack::k31_tensor_name(S16_PAT_VIT_BLOCK_MLP_FC1, B), S16_SEC_VISION_VIT, B, blk.fc1, vH, vI, S16_TENSOR_FLAG_REPLICATED)) {
                return false;
            }
        }
    }

    std::vector<uint8_t> pack_bytes;
    if (!pw.finalize_to_buffer(pack_bytes, out_err)) return false;

    pack::PackLoadOptions lopts{};
    lopts.verify_sha256         = false;
    lopts.host_readable_slab    = false;
    lopts.allocator.alloc_fn    = gpu_pack_slab_alloc;
    lopts.allocator.free_fn     = gpu_pack_slab_free;
    lopts.allocator.copy_fn     = gpu_pack_slab_copy;
    lopts.allocator.sync_fn     = gpu_pack_slab_sync;
    lopts.allocator.user_ctx    = &main_alloc_ctx;

    return main_pack_loader.init_from_buffer(
               pack_bytes.data(), pack_bytes.size(), lopts, out_err) == S16_OK;
}

bool GpuRunnerHandle::bind_loaded_pack_weights(std::string* out_err) {
    const uint32_t W          = init_cfg.world_size;
    const uint32_t R          = init_cfg.rank;
    const uint32_t H          = cfg.hidden_size;
    const uint32_t V_loc      = cfg.vocab_size / W;
    const uint32_t ep_rank    = R / init_cfg.moe_tp_size;
    const uint32_t E_per_ep   = cfg.num_experts / init_cfg.ep_size;
    const uint32_t I_exp_loc  = cfg.moe_intermediate_size / init_cfg.moe_tp_size;
    const uint32_t H_lat      = cfg.routed_expert_hidden_size;
    const uint32_t kb_13      = H_lat / 32u;
    const uint32_t kb_2       = I_exp_loc / 32u;

    auto req_bf16 = [&](const pack::PackVmmLoader& ld, const std::string& nm, size_t elems) -> const bf16_t* {
        const S16TensorEntry* e = ld.find_entry(nm);
        if (!e || e->dtype != S16_DTYPE_BF16 || e->nbytes != elems * sizeof(bf16_t)) {
            if (out_err) *out_err = "Missing or mismatched device BF16 tensor: " + nm;
            return nullptr;
        }
        return static_cast<const bf16_t*>(ld.tensor_ptr(*e));
    };

    d_embed_vocab_shard = req_bf16(main_pack_loader, pack::k31_tensor_name(S16_PAT_EMBED_TOKENS), static_cast<size_t>(V_loc) * H);
    d_out_res_norm      = req_bf16(main_pack_loader, pack::k31_tensor_name(S16_PAT_OUTPUT_ATTN_RES_NORM), H);
    d_out_res_proj      = req_bf16(main_pack_loader, pack::k31_tensor_name(S16_PAT_OUTPUT_ATTN_RES_PROJ), H);
    d_final_norm        = req_bf16(main_pack_loader, pack::k31_tensor_name(S16_PAT_FINAL_NORM), H);
    d_lm_head_shard     = req_bf16(main_pack_loader, pack::k31_tensor_name(S16_PAT_LM_HEAD), static_cast<size_t>(V_loc) * H);
    if (!d_embed_vocab_shard || !d_out_res_norm || !d_out_res_proj || !d_final_norm || !d_lm_head_shard) {
        return false;
    }

    /* First pass: compute exact auxiliary device slab bytes needed:
     *   - CertifiedLmHead 4-bit pack (~37.3 MiB on K3.1 Pro)
     *   - De-interleaved MLA w_kc & w_vc (~36.0 MiB across 24 MLA layers on K3.1 Pro)
     *   - Optional BF16->F32 norm vectors & non-contiguous expert repacking (0 B for part16!) */
    const size_t w13_pk_stride = static_cast<size_t>(2u * I_exp_loc) * (H_lat / 2u);
    const size_t w13_sf_stride = SfAtom32x4::swizzled_size_bytes(2u * I_exp_loc, kb_13);
    const size_t w2_pk_stride  = static_cast<size_t>(H_lat) * (I_exp_loc / 2u);
    const size_t w2_sf_stride  = SfAtom32x4::swizzled_size_bytes(H_lat, kb_2);

    std::vector<uint8_t> layer_needs_exp_repack(cfg.num_hidden_layers, 0u);
    SlabSubAllocator aux_dry;

    aux_dry.alloc<mxfp4_e2m1x2_t>(static_cast<size_t>(V_loc) * (H / 2u));
    aux_dry.alloc<ue8m0_t>(static_cast<size_t>(V_loc) * (H / 32u));
    aux_dry.alloc<float>(V_loc);
    aux_dry.alloc<float>(V_loc);

    for (uint32_t l = 0u; l < cfg.num_hidden_layers; ++l) {
        const int32_t L = static_cast<int32_t>(l);
        if (cfg.is_kda_layer(l)) {
            /* Reserve small F32 conversion slots in case an external .s16p stored BF16 norms/biases */
            aux_dry.alloc<float>(cfg.kda_head_dim + (cfg.kda_num_heads / W) * cfg.kda_head_dim + (cfg.kda_num_heads / W));
        } else {
            const uint32_t H_loc = cfg.mla_num_heads / W;
            aux_dry.alloc<bf16_t>(static_cast<size_t>(H_loc) * cfg.qk_nope_head_dim * cfg.kv_lora_rank);
            aux_dry.alloc<bf16_t>(static_cast<size_t>(H_loc) * cfg.v_head_dim * cfg.kv_lora_rank);
            aux_dry.alloc<float>(2u * cfg.dsa_index_head_dim);
        }
        if (cfg.is_latent_moe_layer(l)) {
            aux_dry.alloc<float>(cfg.num_experts);
            const uint32_t exp_begin = ep_rank * E_per_ep;
            bool zero_copy_ok = true;
            const auto* e0_w13p = main_pack_loader.find_entry(pack::k31_stacked_w13_name(L, static_cast<int32_t>(exp_begin), false));
            const auto* e0_w13s = main_pack_loader.find_entry(pack::k31_stacked_w13_name(L, static_cast<int32_t>(exp_begin), true));
            const auto* e0_w2p  = main_pack_loader.find_entry(pack::k31_tensor_name(S16_PAT_MOE_EXPERT_W2_PACKED, L, static_cast<int32_t>(exp_begin)));
            const auto* e0_w2s  = main_pack_loader.find_entry(pack::k31_tensor_name(S16_PAT_MOE_EXPERT_W2_SCALE, L, static_cast<int32_t>(exp_begin)));
            if (!e0_w13p || !e0_w13s || !e0_w2p || !e0_w2s ||
                e0_w13s->dtype != S16_DTYPE_UE8M0_SFATOM ||
                e0_w2s->dtype != S16_DTYPE_UE8M0_SFATOM) {
                zero_copy_ok = false;
            } else {
                for (uint32_t le = 1u; le < E_per_ep; ++le) {
                    const int32_t ge = static_cast<int32_t>(exp_begin + le);
                    const auto* ep13 = main_pack_loader.find_entry(pack::k31_stacked_w13_name(L, ge, false));
                    const auto* es13 = main_pack_loader.find_entry(pack::k31_stacked_w13_name(L, ge, true));
                    const auto* ep2  = main_pack_loader.find_entry(pack::k31_tensor_name(S16_PAT_MOE_EXPERT_W2_PACKED, L, ge));
                    const auto* es2  = main_pack_loader.find_entry(pack::k31_tensor_name(S16_PAT_MOE_EXPERT_W2_SCALE, L, ge));
                    if (!ep13 || !es13 || !ep2 || !es2 ||
                        ep13->offset != e0_w13p->offset + le * w13_pk_stride ||
                        es13->offset != e0_w13s->offset + le * w13_sf_stride ||
                        ep2->offset  != e0_w2p->offset  + le * w2_pk_stride  ||
                        es2->offset  != e0_w2s->offset  + le * w2_sf_stride) {
                        zero_copy_ok = false;
                        break;
                    }
                }
            }
            if (!zero_copy_ok) {
                layer_needs_exp_repack[l] = 1u;
                aux_dry.alloc<mxfp4_e2m1x2_t>(E_per_ep * w13_pk_stride);
                aux_dry.alloc<ue8m0_t>(E_per_ep * w13_sf_stride);
                aux_dry.alloc<mxfp4_e2m1x2_t>(E_per_ep * w2_pk_stride);
                aux_dry.alloc<ue8m0_t>(E_per_ep * w2_sf_stride);
            }
        }
    }

    if (!aux_weight_slab.allocate(aux_dry.cursor, device_ordinal, uma_floor)) {
        if (out_err) *out_err = "Failed allocating GPU auxiliary weight view slab";
        return false;
    }
    SlabSubAllocator aux_sub;
    aux_sub.reset(aux_weight_slab.data(), aux_weight_slab.size());

    d_cert_wt_packed    = aux_sub.alloc<mxfp4_e2m1x2_t>(static_cast<size_t>(V_loc) * (H / 2u));
    d_cert_wt_scales_rm = aux_sub.alloc<ue8m0_t>(static_cast<size_t>(V_loc) * (H / 32u));
    d_cert_tilde_l2     = aux_sub.alloc<float>(V_loc);
    d_cert_resid_l2     = aux_sub.alloc<float>(V_loc);

    S16_LAUNCH_KERNEL(
        s16_build_certified_lmhead_4bit_kernel, V_loc, 256u, 0u, streams.compute_stream(),
        d_lm_head_shard, d_cert_wt_packed, d_cert_wt_scales_rm,
        d_cert_tilde_l2, d_cert_resid_l2, V_loc, H);

    auto bind_f32_or_convert = [&](const std::string& nm, size_t elems) -> const float* {
        const S16TensorEntry* e = main_pack_loader.find_entry(nm);
        if (!e) {
            if (out_err) *out_err = "Missing device F32/BF16 tensor: " + nm;
            return nullptr;
        }
        if (e->dtype == S16_DTYPE_F32 && e->nbytes == elems * sizeof(float)) {
            return static_cast<const float*>(main_pack_loader.tensor_ptr(*e));
        }
        if (e->dtype == S16_DTYPE_BF16 && e->nbytes == elems * sizeof(bf16_t)) {
            float* dst = aux_sub.alloc<float>(elems);
            if (!dst) return nullptr;
            const uint32_t blks = static_cast<uint32_t>((elems + 255u) / 256u);
            S16_LAUNCH_KERNEL(
                s16_cast_bf16_to_f32_kernel, blks, 256u, 0u, streams.compute_stream(),
                static_cast<const bf16_t*>(main_pack_loader.tensor_ptr(*e)), dst, elems);
            return dst;
        }
        if (out_err) *out_err = "Unexpected dtype/size on F32/BF16 tensor: " + nm;
        return nullptr;
    };

    layers.assign(cfg.num_hidden_layers, GpuLayerWeightPtrs{});
    for (uint32_t l = 0u; l < cfg.num_hidden_layers; ++l) {
        auto& ly        = layers[l];
        const int32_t L = static_cast<int32_t>(l);

        ly.d_input_ln      = req_bf16(main_pack_loader, pack::k31_tensor_name(S16_PAT_LAYER_INPUT_LAYERNORM, L), H);
        ly.d_post_attn_ln  = req_bf16(main_pack_loader, pack::k31_tensor_name(S16_PAT_LAYER_POST_ATTN_LAYERNORM, L), H);
        ly.d_self_res_norm = req_bf16(main_pack_loader, pack::k31_tensor_name(S16_PAT_LAYER_SELF_ATTN_RES_NORM, L), H);
        ly.d_self_res_proj = req_bf16(main_pack_loader, pack::k31_tensor_name(S16_PAT_LAYER_SELF_ATTN_RES_PROJ, L), H);
        ly.d_mlp_res_norm  = req_bf16(main_pack_loader, pack::k31_tensor_name(S16_PAT_LAYER_MLP_RES_NORM, L), H);
        ly.d_mlp_res_proj  = req_bf16(main_pack_loader, pack::k31_tensor_name(S16_PAT_LAYER_MLP_RES_PROJ, L), H);
        if (!ly.d_input_ln || !ly.d_post_attn_ln || !ly.d_self_res_norm ||
            !ly.d_self_res_proj || !ly.d_mlp_res_norm || !ly.d_mlp_res_proj) {
            return false;
        }

        if (cfg.is_kda_layer(l)) {
            const uint32_t H_loc  = cfg.kda_num_heads / W;
            const uint32_t D_kda  = cfg.kda_head_dim;
            const uint32_t P_loc  = H_loc * D_kda;
            const uint32_t Rf     = cfg.kda_forget_rank;
            const uint32_t Rf_loc = Rf / W;
            const uint32_t K_conv = cfg.kda_short_conv_kernel;

            ly.d_kda_q_proj   = req_bf16(main_pack_loader, pack::k31_tensor_name(S16_PAT_KDA_Q_PROJ, L), static_cast<size_t>(P_loc) * H);
            ly.d_kda_k_proj   = req_bf16(main_pack_loader, pack::k31_tensor_name(S16_PAT_KDA_K_PROJ, L), static_cast<size_t>(P_loc) * H);
            ly.d_kda_v_proj   = req_bf16(main_pack_loader, pack::k31_tensor_name(S16_PAT_KDA_V_PROJ, L), static_cast<size_t>(P_loc) * H);
            ly.d_attn_g_proj  = req_bf16(main_pack_loader, pack::k31_tensor_name(S16_PAT_ATTN_G_PROJ, L), static_cast<size_t>(P_loc) * H);
            ly.d_kda_b_proj   = req_bf16(main_pack_loader, pack::k31_tensor_name(S16_PAT_KDA_B_PROJ, L), static_cast<size_t>(H_loc) * H);
            ly.d_kda_f_a_proj = req_bf16(main_pack_loader, pack::k31_tensor_name(S16_PAT_KDA_F_A_PROJ, L), static_cast<size_t>(Rf_loc) * H);
            ly.d_kda_f_b_proj = req_bf16(main_pack_loader, pack::k31_tensor_name(S16_PAT_KDA_F_B_PROJ, L), static_cast<size_t>(P_loc) * Rf);
            ly.d_attn_o_proj  = req_bf16(main_pack_loader, pack::k31_tensor_name(S16_PAT_ATTN_O_PROJ, L), static_cast<size_t>(H) * P_loc);
            ly.d_kda_q_conv1d = bind_f32_or_convert(pack::k31_tensor_name(S16_PAT_KDA_Q_CONV1D, L), static_cast<size_t>(P_loc) * K_conv);
            ly.d_kda_k_conv1d = bind_f32_or_convert(pack::k31_tensor_name(S16_PAT_KDA_K_CONV1D, L), static_cast<size_t>(P_loc) * K_conv);
            ly.d_kda_v_conv1d = bind_f32_or_convert(pack::k31_tensor_name(S16_PAT_KDA_V_CONV1D, L), static_cast<size_t>(P_loc) * K_conv);
            ly.d_kda_a_log    = bind_f32_or_convert(pack::k31_tensor_name(S16_PAT_KDA_A_LOG, L), H_loc);
            ly.d_kda_dt_bias  = bind_f32_or_convert(pack::k31_tensor_name(S16_PAT_KDA_DT_BIAS, L), P_loc);
            ly.d_kda_o_norm   = bind_f32_or_convert(pack::k31_tensor_name(S16_PAT_KDA_O_NORM, L), D_kda);

            if (!ly.d_kda_q_proj || !ly.d_kda_k_proj || !ly.d_kda_v_proj || !ly.d_attn_g_proj ||
                !ly.d_kda_b_proj || !ly.d_kda_f_a_proj || !ly.d_kda_f_b_proj || !ly.d_attn_o_proj ||
                !ly.d_kda_q_conv1d || !ly.d_kda_k_conv1d || !ly.d_kda_v_conv1d ||
                !ly.d_kda_a_log || !ly.d_kda_dt_bias || !ly.d_kda_o_norm) {
                return false;
            }
            ly.kda_in_fused_6 =
                ptrs_contiguous_bf16(ly.d_kda_q_proj,   static_cast<size_t>(P_loc) * H, ly.d_kda_k_proj) &&
                ptrs_contiguous_bf16(ly.d_kda_k_proj,   static_cast<size_t>(P_loc) * H, ly.d_kda_v_proj) &&
                ptrs_contiguous_bf16(ly.d_kda_v_proj,   static_cast<size_t>(P_loc) * H, ly.d_attn_g_proj) &&
                ptrs_contiguous_bf16(ly.d_attn_g_proj,  static_cast<size_t>(P_loc) * H, ly.d_kda_b_proj) &&
                ptrs_contiguous_bf16(ly.d_kda_b_proj,   static_cast<size_t>(H_loc) * H, ly.d_kda_f_a_proj);
        } else {
            const uint32_t H_loc    = cfg.mla_num_heads / W;
            const uint32_t D_qk     = cfg.mla_qk_head_dim();
            const uint32_t D_kvb    = cfg.qk_nope_head_dim + cfg.v_head_dim;
            const uint32_t O_loc    = H_loc * cfg.v_head_dim;
            const uint32_t Rq       = cfg.q_lora_rank;
            const uint32_t Rq_loc   = Rq / W;
            const uint32_t Rkv      = cfg.kv_lora_rank;
            const uint32_t Kva      = cfg.mla_kv_a_dim();
            const uint32_t Hidx     = cfg.dsa_index_num_heads;
            const uint32_t Hidx_loc = Hidx / W;
            const uint32_t Didx     = cfg.dsa_index_head_dim;

            ly.d_mla_q_a_proj  = req_bf16(main_pack_loader, pack::k31_tensor_name(S16_PAT_MLA_Q_A_PROJ, L), static_cast<size_t>(Rq_loc) * H);
            ly.d_mla_q_a_ln    = req_bf16(main_pack_loader, pack::k31_tensor_name(S16_PAT_MLA_Q_A_LAYERNORM, L), Rq);
            ly.d_mla_q_b_proj  = req_bf16(main_pack_loader, pack::k31_tensor_name(S16_PAT_MLA_Q_B_PROJ, L), static_cast<size_t>(H_loc) * D_qk * Rq);
            ly.d_mla_kv_a_proj = req_bf16(main_pack_loader, pack::k31_tensor_name(S16_PAT_MLA_KV_A_PROJ_WITH_MQA, L), static_cast<size_t>(Kva) * H);
            ly.d_mla_kv_a_ln   = req_bf16(main_pack_loader, pack::k31_tensor_name(S16_PAT_MLA_KV_A_LAYERNORM, L), Rkv);
            const bf16_t* kvb  = req_bf16(main_pack_loader, pack::k31_tensor_name(S16_PAT_MLA_KV_B_PROJ, L), static_cast<size_t>(H_loc) * D_kvb * Rkv);
            ly.d_attn_g_proj   = req_bf16(main_pack_loader, pack::k31_tensor_name(S16_PAT_ATTN_G_PROJ, L), static_cast<size_t>(O_loc) * H);
            ly.d_attn_o_proj   = req_bf16(main_pack_loader, pack::k31_tensor_name(S16_PAT_ATTN_O_PROJ, L), static_cast<size_t>(H) * O_loc);
            ly.d_dsa_wq_b      = req_bf16(main_pack_loader, pack::k31_tensor_name(S16_PAT_DSA_WQ_B, L), static_cast<size_t>(Hidx_loc) * Didx * Rq);
            ly.d_dsa_wk        = req_bf16(main_pack_loader, pack::k31_tensor_name(S16_PAT_DSA_WK, L), static_cast<size_t>(Didx) * H);
            ly.d_dsa_k_gamma   = bind_f32_or_convert(pack::k31_tensor_name(S16_PAT_DSA_K_NORM_WEIGHT, L), Didx);
            ly.d_dsa_k_beta    = bind_f32_or_convert(pack::k31_tensor_name(S16_PAT_DSA_K_NORM_BIAS, L), Didx);

            const S16TensorEntry* wp_e = main_pack_loader.find_entry(pack::k31_tensor_name(S16_PAT_DSA_WEIGHTS_PROJ, L));
            if (!wp_e || wp_e->dtype != S16_DTYPE_BF16) {
                if (out_err) *out_err = "Missing MLA dsa_weights_proj on L" + std::to_string(l);
                return false;
            }
            const auto* wp_ptr = static_cast<const bf16_t*>(main_pack_loader.tensor_ptr(*wp_e));
            if (wp_e->nbytes == static_cast<size_t>(Hidx) * H * sizeof(bf16_t)) {
                ly.d_dsa_w_proj_all = wp_ptr;
                ly.d_dsa_w_proj_loc = wp_ptr + static_cast<size_t>(R) * Hidx_loc * H;
            } else if (wp_e->nbytes == static_cast<size_t>(Hidx_loc) * H * sizeof(bf16_t)) {
                ly.d_dsa_w_proj_loc = wp_ptr;
            } else {
                if (out_err) *out_err = "Unexpected size on MLA dsa_weights_proj";
                return false;
            }

            if (!ly.d_mla_q_a_proj || !ly.d_mla_q_a_ln || !ly.d_mla_q_b_proj || !ly.d_mla_kv_a_proj ||
                !ly.d_mla_kv_a_ln || !kvb || !ly.d_attn_g_proj || !ly.d_attn_o_proj ||
                !ly.d_dsa_wq_b || !ly.d_dsa_wk || !ly.d_dsa_k_gamma || !ly.d_dsa_k_beta) {
                return false;
            }

            bf16_t* w_kc = aux_sub.alloc<bf16_t>(static_cast<size_t>(H_loc) * cfg.qk_nope_head_dim * Rkv);
            bf16_t* w_vc = aux_sub.alloc<bf16_t>(static_cast<size_t>(H_loc) * cfg.v_head_dim * Rkv);
            const dim3 deint_grid(D_kvb, H_loc, 1u);
            S16_LAUNCH_KERNEL(
                s16_deinterleave_mla_kv_b_kernel, deint_grid, 128u, 0u, streams.compute_stream(),
                kvb, w_kc, w_vc, H_loc, cfg.qk_nope_head_dim, cfg.v_head_dim, Rkv);
            ly.d_w_kc = w_kc;
            ly.d_w_vc = w_vc;

            ly.mla_front_fused =
                (ly.d_dsa_w_proj_all != nullptr) &&
                ptrs_contiguous_bf16(ly.d_mla_q_a_proj,   static_cast<size_t>(Rq_loc) * H, ly.d_dsa_wk) &&
                ptrs_contiguous_bf16(ly.d_dsa_wk,         static_cast<size_t>(Didx) * H,   ly.d_dsa_w_proj_all) &&
                ptrs_contiguous_bf16(ly.d_dsa_w_proj_all, static_cast<size_t>(Hidx) * H,   ly.d_attn_g_proj) &&
                ptrs_contiguous_bf16(ly.d_attn_g_proj,    static_cast<size_t>(O_loc) * H,  ly.d_mla_kv_a_proj);

            ly.mla_qb_wqb_fused =
                ptrs_contiguous_bf16(ly.d_mla_q_b_proj, static_cast<size_t>(H_loc) * D_qk * Rq, ly.d_dsa_wq_b);
        }

        if (cfg.is_dense_mlp_layer(l)) {
            const uint32_t I_loc = cfg.intermediate_size / W;
            ly.d_dense_gate = req_bf16(main_pack_loader, pack::k31_tensor_name(S16_PAT_DENSE_MLP_GATE_PROJ, L), static_cast<size_t>(I_loc) * H);
            ly.d_dense_up   = req_bf16(main_pack_loader, pack::k31_tensor_name(S16_PAT_DENSE_MLP_UP_PROJ, L), static_cast<size_t>(I_loc) * H);
            ly.d_dense_down = req_bf16(main_pack_loader, pack::k31_tensor_name(S16_PAT_DENSE_MLP_DOWN_PROJ, L), static_cast<size_t>(H) * I_loc);
            if (!ly.d_dense_gate || !ly.d_dense_up || !ly.d_dense_down) return false;
            ly.dense_gu_fused = ptrs_contiguous_bf16(ly.d_dense_gate, static_cast<size_t>(I_loc) * H, ly.d_dense_up);
        } else {
            const uint32_t E        = cfg.num_experts;
            const uint32_t Hlat_loc = H_lat / W;
            const uint32_t Ish_loc  = cfg.shared_intermediate_size / W;

            ly.d_moe_routed_down = req_bf16(main_pack_loader, pack::k31_tensor_name(S16_PAT_MOE_ROUTED_DOWN_PROJ, L), static_cast<size_t>(Hlat_loc) * H);
            ly.d_moe_gate_w      = req_bf16(main_pack_loader, pack::k31_tensor_name(S16_PAT_MOE_GATE_WEIGHT, L), static_cast<size_t>(E) * H);
            ly.d_moe_corr_bias   = bind_f32_or_convert(pack::k31_tensor_name(S16_PAT_MOE_E_SCORE_CORRECTION_BIAS, L), E);
            ly.d_moe_routed_norm = req_bf16(main_pack_loader, pack::k31_tensor_name(S16_PAT_MOE_ROUTED_NORM, L), H_lat);
            ly.d_moe_routed_up   = req_bf16(main_pack_loader, pack::k31_tensor_name(S16_PAT_MOE_ROUTED_UP_PROJ, L), static_cast<size_t>(H) * Hlat_loc);
            ly.d_moe_sh_gate     = req_bf16(main_pack_loader, pack::k31_tensor_name(S16_PAT_MOE_SHARED_GATE_PROJ, L), static_cast<size_t>(Ish_loc) * H);
            ly.d_moe_sh_up       = req_bf16(main_pack_loader, pack::k31_tensor_name(S16_PAT_MOE_SHARED_UP_PROJ, L), static_cast<size_t>(Ish_loc) * H);
            ly.d_moe_sh_down     = req_bf16(main_pack_loader, pack::k31_tensor_name(S16_PAT_MOE_SHARED_DOWN_PROJ, L), static_cast<size_t>(H) * Ish_loc);
            if (!ly.d_moe_routed_down || !ly.d_moe_gate_w || !ly.d_moe_corr_bias ||
                !ly.d_moe_routed_norm || !ly.d_moe_routed_up ||
                !ly.d_moe_sh_gate || !ly.d_moe_sh_up || !ly.d_moe_sh_down) {
                return false;
            }
            ly.moe_down_gate_fused =
                ptrs_contiguous_bf16(ly.d_moe_routed_down, static_cast<size_t>(Hlat_loc) * H, ly.d_moe_gate_w);
            ly.moe_sh_gu_fused =
                ptrs_contiguous_bf16(ly.d_moe_sh_gate, static_cast<size_t>(Ish_loc) * H, ly.d_moe_sh_up);

            ly.local_expert_begin = ep_rank * E_per_ep;
            ly.local_expert_count = E_per_ep;

            if (layer_needs_exp_repack[l] == 0u) {
                /* Zero-copy direct slab bind (`0` extra bytes — standard for `part16` & `s16-pack-local`!) */
                const int32_t ge0 = static_cast<int32_t>(ly.local_expert_begin);
                ly.d_w13_packed = static_cast<const mxfp4_e2m1x2_t*>(
                    main_pack_loader.tensor_ptr(pack::k31_stacked_w13_name(L, ge0, false)));
                ly.d_w13_sfatom = static_cast<const ue8m0_t*>(
                    main_pack_loader.tensor_ptr(pack::k31_stacked_w13_name(L, ge0, true)));
                ly.d_w2_packed = static_cast<const mxfp4_e2m1x2_t*>(
                    main_pack_loader.tensor_ptr(pack::k31_tensor_name(S16_PAT_MOE_EXPERT_W2_PACKED, L, ge0)));
                ly.d_w2_sfatom = static_cast<const ue8m0_t*>(
                    main_pack_loader.tensor_ptr(pack::k31_tensor_name(S16_PAT_MOE_EXPERT_W2_SCALE, L, ge0)));
            } else {
                /* Fallback repacker for external `.s16p` shards with split w1/w3 or interleaved directory */
                auto* w13_p_dst = aux_sub.alloc<mxfp4_e2m1x2_t>(E_per_ep * w13_pk_stride);
                auto* w13_s_dst = aux_sub.alloc<ue8m0_t>(E_per_ep * w13_sf_stride);
                auto* w2_p_dst  = aux_sub.alloc<mxfp4_e2m1x2_t>(E_per_ep * w2_pk_stride);
                auto* w2_s_dst  = aux_sub.alloc<ue8m0_t>(E_per_ep * w2_sf_stride);
                const size_t half_pk = w13_pk_stride / 2u;

                for (uint32_t le = 0u; le < E_per_ep; ++le) {
                    const int32_t ge = static_cast<int32_t>(ly.local_expert_begin + le);
                    if (const auto* e13 = main_pack_loader.find_entry(pack::k31_stacked_w13_name(L, ge, false))) {
                        (void)rt::memcpy_d2d_async(
                            w13_p_dst + le * w13_pk_stride, main_pack_loader.tensor_ptr(*e13),
                            w13_pk_stride, streams.compute_stream());
                        const auto* s13 = main_pack_loader.find_entry(pack::k31_stacked_w13_name(L, ge, true));
                        if (!s13) return false;
                        if (s13->dtype == S16_DTYPE_UE8M0_SFATOM) {
                            (void)rt::memcpy_d2d_async(
                                w13_s_dst + le * w13_sf_stride, main_pack_loader.tensor_ptr(*s13),
                                w13_sf_stride, streams.compute_stream());
                        } else {
                            std::vector<uint8_t> raw(static_cast<size_t>(s13->nbytes));
                            (void)rt::memcpy_d2h(raw.data(), main_pack_loader.tensor_ptr(*s13), raw.size());
                            std::vector<ue8m0_t> swz(w13_sf_stride);
                            SfAtom32x4::swizzle_scales(
                                reinterpret_cast<const ue8m0_t*>(raw.data()),
                                2u * I_exp_loc, kb_13, swz.data());
                            (void)rt::memcpy_h2d_async(
                                w13_s_dst + le * w13_sf_stride, swz.data(), w13_sf_stride, streams.compute_stream());
                        }
                    } else {
                        const auto* e1 = main_pack_loader.find_entry(pack::k31_tensor_name(S16_PAT_MOE_EXPERT_W1_PACKED, L, ge));
                        const auto* e3 = main_pack_loader.find_entry(pack::k31_tensor_name(S16_PAT_MOE_EXPERT_W3_PACKED, L, ge));
                        const auto* s1 = main_pack_loader.find_entry(pack::k31_tensor_name(S16_PAT_MOE_EXPERT_W1_SCALE, L, ge));
                        const auto* s3 = main_pack_loader.find_entry(pack::k31_tensor_name(S16_PAT_MOE_EXPERT_W3_SCALE, L, ge));
                        if (!e1 || !e3 || !s1 || !s3) return false;
                        (void)rt::memcpy_d2d_async(w13_p_dst + le * w13_pk_stride, main_pack_loader.tensor_ptr(*e1), half_pk, streams.compute_stream());
                        (void)rt::memcpy_d2d_async(w13_p_dst + le * w13_pk_stride + half_pk, main_pack_loader.tensor_ptr(*e3), half_pk, streams.compute_stream());

                        const size_t half_sc = static_cast<size_t>(I_exp_loc) * kb_13;
                        std::vector<ue8m0_t> rm(2u * half_sc);
                        if (s1->dtype == S16_DTYPE_UE8M0 && s3->dtype == S16_DTYPE_UE8M0) {
                            (void)rt::memcpy_d2h(rm.data(), main_pack_loader.tensor_ptr(*s1), half_sc);
                            (void)rt::memcpy_d2h(rm.data() + half_sc, main_pack_loader.tensor_ptr(*s3), half_sc);
                        } else if (s1->dtype == S16_DTYPE_UE8M0_SFATOM && s3->dtype == S16_DTYPE_UE8M0_SFATOM) {
                            std::vector<ue8m0_t> sf1(static_cast<size_t>(s1->nbytes));
                            std::vector<ue8m0_t> sf3(static_cast<size_t>(s3->nbytes));
                            (void)rt::memcpy_d2h(sf1.data(), main_pack_loader.tensor_ptr(*s1), sf1.size());
                            (void)rt::memcpy_d2h(sf3.data(), main_pack_loader.tensor_ptr(*s3), sf3.size());
                            SfAtom32x4::unswizzle_scales(sf1.data(), I_exp_loc, kb_13, rm.data());
                            SfAtom32x4::unswizzle_scales(sf3.data(), I_exp_loc, kb_13, rm.data() + half_sc);
                        } else {
                            if (out_err) *out_err = "Unsupported split scale codec in fallback repacker";
                            return false;
                        }
                        std::vector<ue8m0_t> swz(w13_sf_stride);
                        SfAtom32x4::swizzle_scales(rm.data(), 2u * I_exp_loc, kb_13, swz.data());
                        (void)rt::memcpy_h2d_async(w13_s_dst + le * w13_sf_stride, swz.data(), w13_sf_stride, streams.compute_stream());
                    }

                    const auto* e2 = main_pack_loader.find_entry(pack::k31_tensor_name(S16_PAT_MOE_EXPERT_W2_PACKED, L, ge));
                    const auto* s2 = main_pack_loader.find_entry(pack::k31_tensor_name(S16_PAT_MOE_EXPERT_W2_SCALE, L, ge));
                    if (!e2 || !s2) return false;
                    (void)rt::memcpy_d2d_async(w2_p_dst + le * w2_pk_stride, main_pack_loader.tensor_ptr(*e2), w2_pk_stride, streams.compute_stream());
                    if (s2->dtype == S16_DTYPE_UE8M0_SFATOM) {
                        (void)rt::memcpy_d2d_async(w2_s_dst + le * w2_sf_stride, main_pack_loader.tensor_ptr(*s2), w2_sf_stride, streams.compute_stream());
                    } else {
                        std::vector<ue8m0_t> rm(static_cast<size_t>(H_lat) * kb_2);
                        (void)rt::memcpy_d2h(rm.data(), main_pack_loader.tensor_ptr(*s2), rm.size());
                        std::vector<ue8m0_t> swz(w2_sf_stride);
                        SfAtom32x4::swizzle_scales(rm.data(), H_lat, kb_2, swz.data());
                        (void)rt::memcpy_h2d_async(w2_s_dst + le * w2_sf_stride, swz.data(), w2_sf_stride, streams.compute_stream());
                    }
                }
                ly.d_w13_packed = w13_p_dst;
                ly.d_w13_sfatom = w13_s_dst;
                ly.d_w2_packed  = w2_p_dst;
                ly.d_w2_sfatom  = w2_s_dst;
            }
        }
    }

    /* Bind Companion DSpark if present in `dspark_pack_loader` or `main_pack_loader` */
    dspark = GpuDsparkPtrs{};
    if (cfg.has_dspark != 0u) {
        const pack::PackVmmLoader* dld = nullptr;
        bool pfx = true;
        if (dspark_pack_loader.is_loaded()) {
            dld = &dspark_pack_loader;
            pfx = (dld->find_entry(pack::dspark_tensor_name(S16_DSPARK_PAT_FC_WEIGHT, -1, true)) != nullptr);
        } else if (main_pack_loader.find_entry(pack::dspark_tensor_name(S16_DSPARK_PAT_FC_WEIGHT, -1, true)) != nullptr) {
            dld = &main_pack_loader;
            pfx = true;
        } else if (main_pack_loader.find_entry(pack::dspark_tensor_name(S16_DSPARK_PAT_FC_WEIGHT, -1, false)) != nullptr) {
            dld = &main_pack_loader;
            pfx = false;
        }

        if (dld != nullptr) {
            const uint32_t H_d  = cfg.dspark_hidden_size;
            const uint32_t Floc = cfg.dspark_fusion_in_dim() / W;
            const uint32_t Qloc = (cfg.dspark_num_q_heads / W) * cfg.dspark_head_dim;
            const uint32_t Kloc = (cfg.dspark_num_kv_heads / W) * cfg.dspark_head_dim;
            const uint32_t HD   = cfg.dspark_head_dim;
            const uint32_t Iloc = cfg.dspark_intermediate_size / W;
            const uint32_t MR   = cfg.dspark_markov_rank;

            dspark.d_fc         = req_bf16(*dld, pack::dspark_tensor_name(S16_DSPARK_PAT_FC_WEIGHT, -1, pfx), static_cast<size_t>(H_d) * Floc);
            dspark.d_hid_norm   = req_bf16(*dld, pack::dspark_tensor_name(S16_DSPARK_PAT_HIDDEN_NORM_WEIGHT, -1, pfx), H_d);
            dspark.d_final_norm = req_bf16(*dld, pack::dspark_tensor_name(S16_DSPARK_PAT_FINAL_NORM_WEIGHT, -1, pfx), H_d);
            dspark.d_markov_w1  = req_bf16(*dld, pack::dspark_tensor_name(S16_DSPARK_PAT_MARKOV_W1_WEIGHT, -1, pfx), static_cast<size_t>(V_loc) * MR);
            dspark.d_markov_w2  = req_bf16(*dld, pack::dspark_tensor_name(S16_DSPARK_PAT_MARKOV_W2_WEIGHT, -1, pfx), static_cast<size_t>(V_loc) * MR);
            dspark.d_conf_w     = req_bf16(*dld, pack::dspark_tensor_name(S16_DSPARK_PAT_CONFIDENCE_PROJ_WEIGHT, -1, pfx), cfg.dspark_conf_in_dim());
            dspark.d_conf_b     = req_bf16(*dld, pack::dspark_tensor_name(S16_DSPARK_PAT_CONFIDENCE_PROJ_BIAS, -1, pfx), 1u);
            if (!dspark.d_fc || !dspark.d_hid_norm || !dspark.d_final_norm ||
                !dspark.d_markov_w1 || !dspark.d_markov_w2 || !dspark.d_conf_w || !dspark.d_conf_b) {
                return false;
            }
            dspark.layers.resize(cfg.dspark_num_layers);
            for (uint32_t d = 0u; d < cfg.dspark_num_layers; ++d) {
                const int32_t D = static_cast<int32_t>(d);
                auto& dl        = dspark.layers[d];
                dl.d_input_ln     = req_bf16(*dld, pack::dspark_tensor_name(S16_DSPARK_PAT_LAYER_INPUT_LAYERNORM, D, pfx), H_d);
                dl.d_q_proj       = req_bf16(*dld, pack::dspark_tensor_name(S16_DSPARK_PAT_LAYER_Q_PROJ, D, pfx), static_cast<size_t>(Qloc) * H_d);
                dl.d_k_proj       = req_bf16(*dld, pack::dspark_tensor_name(S16_DSPARK_PAT_LAYER_K_PROJ, D, pfx), static_cast<size_t>(Kloc) * H_d);
                dl.d_v_proj       = req_bf16(*dld, pack::dspark_tensor_name(S16_DSPARK_PAT_LAYER_V_PROJ, D, pfx), static_cast<size_t>(Kloc) * H_d);
                dl.d_q_norm       = req_bf16(*dld, pack::dspark_tensor_name(S16_DSPARK_PAT_LAYER_Q_NORM, D, pfx), HD);
                dl.d_k_norm       = req_bf16(*dld, pack::dspark_tensor_name(S16_DSPARK_PAT_LAYER_K_NORM, D, pfx), HD);
                dl.d_o_proj       = req_bf16(*dld, pack::dspark_tensor_name(S16_DSPARK_PAT_LAYER_O_PROJ, D, pfx), static_cast<size_t>(H_d) * Qloc);
                dl.d_post_attn_ln = req_bf16(*dld, pack::dspark_tensor_name(S16_DSPARK_PAT_LAYER_POST_ATTN_LAYERNORM, D, pfx), H_d);
                dl.d_gate_proj    = req_bf16(*dld, pack::dspark_tensor_name(S16_DSPARK_PAT_LAYER_MLP_GATE_PROJ, D, pfx), static_cast<size_t>(Iloc) * H_d);
                dl.d_up_proj      = req_bf16(*dld, pack::dspark_tensor_name(S16_DSPARK_PAT_LAYER_MLP_UP_PROJ, D, pfx), static_cast<size_t>(Iloc) * H_d);
                dl.d_down_proj    = req_bf16(*dld, pack::dspark_tensor_name(S16_DSPARK_PAT_LAYER_MLP_DOWN_PROJ, D, pfx), static_cast<size_t>(H_d) * Iloc);
                if (!dl.d_input_ln || !dl.d_q_proj || !dl.d_k_proj || !dl.d_v_proj ||
                    !dl.d_q_norm || !dl.d_k_norm || !dl.d_o_proj || !dl.d_post_attn_ln ||
                    !dl.d_gate_proj || !dl.d_up_proj || !dl.d_down_proj) {
                    return false;
                }
                dl.qkv_fused =
                    ptrs_contiguous_bf16(dl.d_q_proj, static_cast<size_t>(Qloc) * H_d, dl.d_k_proj) &&
                    ptrs_contiguous_bf16(dl.d_k_proj, static_cast<size_t>(Kloc) * H_d, dl.d_v_proj);
                dl.gu_fused =
                    ptrs_contiguous_bf16(dl.d_gate_proj, static_cast<size_t>(Iloc) * H_d, dl.d_up_proj);
            }
            dspark.loaded = true;
        }
    }

    /* Bind Optional MoonViT3d + PatchMergerMLPV2 */
    vision = GpuVisionPtrs{};
    if (cfg.has_vision != 0u &&
        main_pack_loader.find_entry(pack::k31_tensor_name(S16_PAT_VIT_PATCH_EMBED_PROJ)) != nullptr) {
        const uint32_t vH   = cfg.vt_hidden_size;
        const uint32_t vI   = cfg.vt_intermediate_size;
        const uint32_t qH   = cfg.vt_qkv_hidden_size;
        const uint32_t pDim = cfg.vt_in_channels * cfg.vt_patch_size * cfg.vt_patch_size;
        const uint32_t pHW  = cfg.vt_pos_height * cfg.vt_pos_width;
        const uint32_t dMM  = cfg.mm_merged_in_dim();

        vision.d_patch_proj   = req_bf16(main_pack_loader, pack::k31_tensor_name(S16_PAT_VIT_PATCH_EMBED_PROJ), static_cast<size_t>(vH) * pDim);
        vision.d_patch_pos    = req_bf16(main_pack_loader, pack::k31_tensor_name(S16_PAT_VIT_PATCH_EMBED_POS_EMB), static_cast<size_t>(pHW) * vH);
        vision.d_final_ln     = req_bf16(main_pack_loader, pack::k31_tensor_name(S16_PAT_VIT_FINAL_LAYERNORM), vH);
        vision.d_mm_proj_0    = req_bf16(main_pack_loader, pack::k31_tensor_name(S16_PAT_MM_PROJ_0_WEIGHT), static_cast<size_t>(dMM) * dMM);
        vision.d_mm_proj_2    = req_bf16(main_pack_loader, pack::k31_tensor_name(S16_PAT_MM_PROJ_2_WEIGHT), static_cast<size_t>(H) * dMM);
        vision.d_mm_post_norm = req_bf16(main_pack_loader, pack::k31_tensor_name(S16_PAT_MM_POST_NORM_WEIGHT), H);
        bool ok = vision.d_patch_proj && vision.d_patch_pos && vision.d_final_ln &&
                  vision.d_mm_proj_0 && vision.d_mm_proj_2 && vision.d_mm_post_norm;
        vision.blocks.resize(cfg.vt_num_hidden_layers);
        for (uint32_t b = 0u; ok && b < cfg.vt_num_hidden_layers; ++b) {
            const int32_t B = static_cast<int32_t>(b);
            auto& blk       = vision.blocks[b];
            blk.d_norm0 = req_bf16(main_pack_loader, pack::k31_tensor_name(S16_PAT_VIT_BLOCK_NORM0, B), vH);
            blk.d_norm1 = req_bf16(main_pack_loader, pack::k31_tensor_name(S16_PAT_VIT_BLOCK_NORM1, B), vH);
            blk.d_wqkv  = req_bf16(main_pack_loader, pack::k31_tensor_name(S16_PAT_VIT_BLOCK_WQKV, B), static_cast<size_t>(3u * qH) * vH);
            blk.d_wo    = req_bf16(main_pack_loader, pack::k31_tensor_name(S16_PAT_VIT_BLOCK_WO, B), static_cast<size_t>(vH) * qH);
            blk.d_fc0   = req_bf16(main_pack_loader, pack::k31_tensor_name(S16_PAT_VIT_BLOCK_MLP_FC0, B), static_cast<size_t>(vI) * vH);
            blk.d_fc1   = req_bf16(main_pack_loader, pack::k31_tensor_name(S16_PAT_VIT_BLOCK_MLP_FC1, B), static_cast<size_t>(vH) * vI);
            ok = blk.d_norm0 && blk.d_norm1 && blk.d_wqkv && blk.d_wo && blk.d_fc0 && blk.d_fc1;
        }
        vision.loaded = ok;
        if (!ok && out_err) out_err->clear();
    }

    return rt::stream_sync(streams.compute_stream()) == cudaSuccess;
}

/* ============================================================================
 * 6. Vtable Entrypoint Implementations
 * ============================================================================ */

namespace {

int resolve_device_ordinal(uint32_t rank) noexcept {
    if (const char* env_dev = std::getenv("S16_CUDA_DEVICE")) {
        return std::max<int>(0, std::atoi(env_dev));
    }
    if (const char* multi_dev = std::getenv("S16_MULTI_GPU_LOCAL")) {
        if (std::atoi(multi_dev) != 0) return static_cast<int>(rank);
    }
    return 0; /* 1 GB10 GPU per Spark node */
}

void* vt_alloc_coherent_direct_mr_slab(
    const DirectSlabLayout& layout,
    uint32_t world_size,
    uint32_t my_rank,
    int device_ordinal,
    void** out_alloc_handle)
{
    if (out_alloc_handle) *out_alloc_handle = nullptr;
    const int dev = (device_ordinal >= 0) ? device_ordinal : resolve_device_ordinal(my_rank);
    auto alloc = std::unique_ptr<CoherentHostNumaDirectMrAllocator>(
        new (std::nothrow) CoherentHostNumaDirectMrAllocator());
    if (!alloc || !alloc->allocate_and_init(layout, world_size, my_rank, dev, 0)) {
        return nullptr;
    }
    void* base = alloc->base_ptr();
    if (out_alloc_handle) *out_alloc_handle = alloc.release();
    return base;
}

void vt_free_coherent_direct_mr_slab(void* alloc_handle) noexcept {
    delete static_cast<CoherentHostNumaDirectMrAllocator*>(alloc_handle);
}

s16_status_t vt_create_runner_and_load_weights(
    const s16_init_cfg_t& init_cfg,
    const S16ModelConfig& model_cfg,
    uint64_t* out_pack_digest,
    GpuRunnerHandle** out_runner,
    std::string* out_err)
{
    if (!out_runner) return S16_ERR_INVALID_ARG;
    *out_runner = nullptr;

    auto r = std::unique_ptr<GpuRunnerHandle>(new (std::nothrow) GpuRunnerHandle());
    if (!r) return S16_ERR_OOM_UMA_FLOOR;

    r->device_ordinal = resolve_device_ordinal(init_cfg.rank);
    r->init_cfg       = init_cfg;
    r->cfg            = model_cfg;
    r->uma_floor      = (init_cfg.uma_free_floor_bytes > 0ULL)
                            ? init_cfg.uma_free_floor_bytes
                            : S16_GB10_UMA_SAFE_FLOOR_BYTES;
    if (const char* cg = std::getenv("S16_CUDA_GRAPHS")) {
        r->use_cuda_graphs = (std::atoi(cg) != 0);
    }

    if (!r->streams.init(r->device_ordinal)) {
        if (out_err) *out_err = "Failed initializing CUDA sm_121a streams on device";
        return S16_ERR_INTERNAL;
    }

    r->main_alloc_ctx   = GpuPackAllocCtx{&r->main_weight_slab, r->device_ordinal, r->uma_floor};
    r->dspark_alloc_ctx = GpuPackAllocCtx{&r->dspark_weight_slab, r->device_ordinal, r->uma_floor};

    if (init_cfg.pack_path && init_cfg.pack_path[0] != '\0') {
        pack::SafetensorsLoadOptions sopts{};
        sopts.worker_threads                    = 0u; /* auto up to 16 Cortex-X925/A725 threads */
        sopts.stack_w13                         = true;
        sopts.swizzle_sfatom                    = true;
        sopts.compute_tensor_sha256             = false;
        sopts.drop_page_cache                   = true;
        sopts.pack_opts.host_readable_slab      = false;
        sopts.pack_opts.allocator.alloc_fn      = gpu_pack_slab_alloc;
        sopts.pack_opts.allocator.free_fn       = gpu_pack_slab_free;
        sopts.pack_opts.allocator.copy_fn       = gpu_pack_slab_copy;
        sopts.pack_opts.allocator.sync_fn       = gpu_pack_slab_sync;
        sopts.pack_opts.allocator.user_ctx      = &r->main_alloc_ctx;

        /* Note: if companion DSpark is a separate .s16p file, point its user_ctx to dspark_alloc_ctx! */
        const bool main_is_st = pack::is_safetensors_path(init_cfg.pack_path);
        const bool has_dsp    = (init_cfg.dspark_pack_path && init_cfg.dspark_pack_path[0] != '\0');
        const bool dsp_is_st  = has_dsp && pack::is_safetensors_path(init_cfg.dspark_pack_path);

        if (main_is_st || !has_dsp) {
            const s16_status_t st = pack::load_pack_or_safetensors_auto(
                init_cfg.pack_path,
                dsp_is_st ? init_cfg.dspark_pack_path : nullptr,
                model_cfg,
                init_cfg.rank,
                init_cfg.world_size,
                init_cfg.ep_size,
                init_cfg.moe_tp_size,
                r->main_pack_loader,
                nullptr,
                sopts,
                out_err);
            if (st != S16_OK) return st;

            if (has_dsp && !dsp_is_st) {
                pack::PackLoadOptions dopts = sopts.pack_opts;
                dopts.allocator.user_ctx = &r->dspark_alloc_ctx;
                const s16_status_t dst =
                    r->dspark_pack_loader.load_file(init_cfg.dspark_pack_path, dopts, out_err);
                if (dst != S16_OK) return dst;
            }
        } else {
            const s16_status_t mst =
                r->main_pack_loader.load_file(init_cfg.pack_path, sopts.pack_opts, out_err);
            if (mst != S16_OK) return mst;

            const S16PackHeader& hdr = r->main_pack_loader.header();
            if (hdr.world_size != init_cfg.world_size || hdr.rank != init_cfg.rank ||
                hdr.ep_size != init_cfg.ep_size || hdr.moe_tp_size != init_cfg.moe_tp_size ||
                hdr.num_layers != model_cfg.num_hidden_layers ||
                hdr.hidden_size != model_cfg.hidden_size ||
                hdr.num_experts != model_cfg.num_experts) {
                if (out_err) *out_err = "S16PackHeader rank/topology mismatch on GPU load";
                return S16_ERR_PACK_CORRUPT;
            }

            pack::SafetensorsLoadOptions dopts = sopts;
            dopts.pack_opts.allocator.user_ctx = &r->dspark_alloc_ctx;
            if (dsp_is_st) {
                const s16_status_t dst = pack::load_dspark_safetensors_into_pack_loader(
                    init_cfg.dspark_pack_path, model_cfg, init_cfg.rank, init_cfg.world_size,
                    r->dspark_pack_loader, dopts, out_err);
                if (dst != S16_OK) return dst;
            } else {
                const s16_status_t dst = r->dspark_pack_loader.load_file(
                    init_cfg.dspark_pack_path, dopts.pack_opts, out_err);
                if (dst != S16_OK) return dst;
            }
        }
        r->pack_digest = pack::compute_pack_startup_digest(r->main_pack_loader.header());
    } else {
        if (!r->upload_seeded_synthetic_weights(42ULL, out_err)) {
            return S16_ERR_OOM_UMA_FLOOR;
        }
    }

    if (!r->bind_loaded_pack_weights(out_err)) {
        return S16_ERR_PACK_CORRUPT;
    }

    if (out_pack_digest) *out_pack_digest = r->pack_digest;
    *out_runner = r.release();
    return S16_OK;
}

s16_status_t vt_bind_fabric_and_alloc_state(
    GpuRunnerHandle* r,
    const S16ClusterTopology& topo,
    S16Fabric* fabric,
    void* coherent_slab,
    const DirectSlabLayout& slab_layout,
    std::string* out_err)
{
    if (!r) return S16_ERR_INVALID_ARG;
    (void)cudaSetDevice(r->device_ordinal);

    r->topo          = topo;
    r->fabric        = fabric;
    r->coherent_slab = coherent_slab;
    r->slab_layout   = slab_layout;

    const uint32_t W = r->init_cfg.world_size;
    const uint32_t R = r->init_cfg.rank;

    r->mla_ord_to_owned.fill(-1);
    r->owned_mla_count = 0u;
    for (uint32_t ord = 0u; ord < r->cfg.num_mla_layers; ++ord) {
        const bool owns = (W < 16u) || topo.is_mla_owner(R, ord);
        if (owns) {
            r->mla_ord_to_owned[ord] = static_cast<int32_t>(r->owned_mla_count++);
        }
    }

    const uint32_t kv_tokens = std::max<uint32_t>(64u, r->init_cfg.kv_pool_tokens);
    r->max_kv_pages          = (kv_tokens + kKvPageTokens - 1u) / kKvPageTokens;
    r->max_pages_per_slot    =
        (std::max<uint32_t>(kv_tokens, r->init_cfg.max_model_len) + kKvPageTokens - 1u) / kKvPageTokens;
    r->max_pages_per_slot    = std::min<uint32_t>(r->max_pages_per_slot, r->max_kv_pages + 64u);

    const size_t mla_pool_bytes =
        static_cast<size_t>(std::max<uint32_t>(1u, r->owned_mla_count)) *
        r->max_kv_pages * kKvPageTokens * sizeof(MlaFp8TokenEntry);
    const size_t dsa_pool_bytes =
        static_cast<size_t>(std::max<uint32_t>(1u, r->cfg.num_mla_layers)) *
        r->max_kv_pages * kKvPageTokens * sizeof(DsaIndexKTokenEntry);

    if (!r->mla_fallback_slab.allocate(mla_pool_bytes, r->device_ordinal, r->uma_floor) ||
        !r->dsa_fallback_slab.allocate(dsa_pool_bytes, r->device_ordinal, r->uma_floor)) {
        if (out_err) *out_err = "Failed allocating GPU OwnerCache MLA/DSA KV pools (UMA floor)";
        return S16_ERR_OOM_UMA_FLOOR;
    }
    r->d_mla_kv_pool        = static_cast<MlaFp8TokenEntry*>(r->mla_fallback_slab.data());
    r->d_dsa_kv_pool        = static_cast<DsaIndexKTokenEntry*>(r->dsa_fallback_slab.data());
    r->mapped_kv_pages      = r->max_kv_pages;
    r->kv_using_elastic_vmm = false;

    /* Allocate 69-layer FP32 KDA SSM state, BF16 conv state, Delta-Log pool, & Radix snapshots */
    const uint32_t max_slots = std::clamp<uint32_t>(r->init_cfg.max_slots, 1u, S16_MAX_SLOTS);
    const uint32_t L_kda     = r->cfg.num_kda_layers;
    const uint32_t H_kda_loc = r->cfg.kda_num_heads / W;
    const uint32_t D_kda     = r->cfg.kda_head_dim;
    const uint32_t P_kda_loc = H_kda_loc * D_kda;
    const size_t ssm_per_ly  = static_cast<size_t>(H_kda_loc) * D_kda * D_kda;
    const size_t conv_per_ly = 9ULL * P_kda_loc;

    r->delta_pool_rows = std::max<uint32_t>(256u, max_slots * S16_DSPARK_MAX_TREE_NODES);
    /* Size Radix KDA snapshot pool conservatively within UMA floor (64 snapshots = 0.81 GiB BF16) */
    r->max_kda_snaps   = std::min<uint32_t>(64u, std::max<uint32_t>(16u, r->max_kv_pages));

    auto layout_state = [&](SlabSubAllocator& sub) {
        r->d_kda_ssm_state    = sub.alloc<float>(static_cast<size_t>(L_kda) * max_slots * ssm_per_ly);
        r->d_kda_conv_state   = sub.alloc<bf16_t>(static_cast<size_t>(L_kda) * max_slots * conv_per_ly);
        r->d_delta_k_bf16     = sub.alloc<bf16_t>(static_cast<size_t>(L_kda) * r->delta_pool_rows * P_kda_loc);
        r->d_delta_v_bf16     = sub.alloc<bf16_t>(static_cast<size_t>(L_kda) * r->delta_pool_rows * P_kda_loc);
        r->d_delta_g_bf16     = sub.alloc<bf16_t>(static_cast<size_t>(L_kda) * r->delta_pool_rows * P_kda_loc);
        r->d_delta_beta_f32   = sub.alloc<float>(static_cast<size_t>(L_kda) * r->delta_pool_rows * H_kda_loc);
        r->d_raw_qkv_bf16     = sub.alloc<bf16_t>(static_cast<size_t>(L_kda) * r->delta_pool_rows * 3u * P_kda_loc);
        r->d_snap_ssm_bf16    = sub.alloc<bf16_t>(static_cast<size_t>(r->max_kda_snaps) * L_kda * ssm_per_ly);
        r->d_snap_conv_bf16   = sub.alloc<bf16_t>(static_cast<size_t>(r->max_kda_snaps) * L_kda * conv_per_ly);
        r->d_slot_page_tables = sub.alloc<uint32_t>(static_cast<size_t>(max_slots) * r->max_pages_per_slot);
        r->d_slot_seq_lens    = sub.alloc<uint32_t>(max_slots);
    };

    SlabSubAllocator st_dry;
    layout_state(st_dry);
    if (!r->state_slab.allocate(st_dry.cursor, r->device_ordinal, r->uma_floor)) {
        if (out_err) *out_err = "Failed allocating GPU 69-layer KDA SSM/Delta-Log state slab";
        return S16_ERR_OOM_UMA_FLOOR;
    }
    (void)cudaMemsetAsync(r->state_slab.data(), 0, r->state_slab.size(), r->streams.compute_stream());
    SlabSubAllocator st_real;
    st_real.reset(r->state_slab.data(), r->state_slab.size());
    layout_state(st_real);

    r->host_slot_seq_lens.assign(max_slots, 0u);
    r->host_slot_page_tables.assign(max_slots, {});
    r->last_verify_slot_base_row.assign(max_slots, 0u);
    r->last_verify_slot_nodes.assign(max_slots, 0u);

    const uint32_t init_act_rows = std::max<uint32_t>(
        64u, std::min<uint32_t>(256u, max_slots * std::max<uint32_t>(1u, r->init_cfg.max_tree_nodes)));
    if (!r->ensure_activation_workspace(init_act_rows)) {
        if (out_err) *out_err = "Failed allocating GPU activation + coherent HOST_NUMA workspace";
        return S16_ERR_OOM_UMA_FLOOR;
    }

    (void)rt::stream_sync(r->streams.compute_stream());
    return S16_OK;
}

void vt_destroy_runner(GpuRunnerHandle* runner) noexcept {
    if (!runner) return;
    (void)cudaSetDevice(runner->device_ordinal);
    (void)rt::device_sync();
    delete runner;
}

void vt_reset_slot(GpuRunnerHandle* r, uint32_t slot) {
    if (!r || slot >= r->host_slot_seq_lens.size()) return;
    (void)cudaSetDevice(r->device_ordinal);

    const uint32_t max_slots = static_cast<uint32_t>(r->host_slot_seq_lens.size());
    const uint32_t L_kda     = r->cfg.num_kda_layers;
    const uint32_t H_loc     = r->cfg.kda_num_heads / r->init_cfg.world_size;
    const uint32_t D         = r->cfg.kda_head_dim;
    const size_t ssm_bytes   = static_cast<size_t>(H_loc) * D * D * sizeof(float);
    const size_t conv_bytes  = 9ULL * H_loc * D * sizeof(bf16_t);

    for (uint32_t ko = 0u; ko < L_kda; ++ko) {
        float* s_ptr = r->d_kda_ssm_state +
                       (static_cast<size_t>(ko) * max_slots + slot) * (static_cast<size_t>(H_loc) * D * D);
        bf16_t* c_ptr = r->d_kda_conv_state +
                        (static_cast<size_t>(ko) * max_slots + slot) * (9ULL * H_loc * D);
        (void)cudaMemsetAsync(s_ptr, 0, ssm_bytes, r->streams.compute_stream());
        (void)cudaMemsetAsync(c_ptr, 0, conv_bytes, r->streams.compute_stream());
    }

    r->host_slot_seq_lens[slot] = 0u;
    r->host_slot_page_tables[slot].clear();
    r->last_verify_slot_nodes[slot] = 0u;
    (void)cudaMemsetAsync(r->d_slot_seq_lens + slot, 0, sizeof(uint32_t), r->streams.compute_stream());

    if (slot < r->slot_visuals.size()) {
        r->slot_visuals[slot].slab.release();
        r->slot_visuals[slot].total_tokens = 0u;
        r->slot_visuals[slot].cursor       = 0u;
    }
}

bool vt_sync_slot_pages_and_cow(
    GpuRunnerHandle* r,
    uint32_t slot,
    const uint32_t* host_page_table,
    uint32_t num_pages,
    uint32_t highest_allocated_pid,
    int32_t cow_src_pid,
    int32_t cow_dst_pid)
{
    if (!r || slot >= r->host_slot_seq_lens.size()) return false;
    (void)cudaSetDevice(r->device_ordinal);
    if (!r->ensure_kv_pages_mapped(highest_allocated_pid)) return false;

    if (cow_src_pid >= 0 && cow_dst_pid >= 0 && cow_src_pid != cow_dst_pid) {
        S16_LAUNCH_KERNEL(
            s16_copy_mla_and_dsa_page_cow_kernel,
            kKvPageTokens, 128u, 0u, r->streams.compute_stream(),
            r->d_mla_kv_pool, r->d_dsa_kv_pool,
            r->max_kv_pages, r->owned_mla_count, r->cfg.num_mla_layers,
            static_cast<uint32_t>(cow_src_pid), static_cast<uint32_t>(cow_dst_pid));
    }

    const uint32_t copy_pages = std::min<uint32_t>(num_pages, r->max_pages_per_slot);
    r->host_slot_page_tables[slot].assign(host_page_table, host_page_table + copy_pages);
    if (copy_pages > 0u) {
        uint32_t* dst = r->d_slot_page_tables + static_cast<size_t>(slot) * r->max_pages_per_slot;
        if (rt::memcpy_h2d_async(
                dst, host_page_table, copy_pages * sizeof(uint32_t), r->streams.compute_stream()) != cudaSuccess) {
            return false;
        }
    }
    return true;
}

bool vt_update_slot_seq_len(GpuRunnerHandle* r, uint32_t slot, uint32_t new_seq_len) {
    if (!r || slot >= r->host_slot_seq_lens.size()) return false;
    (void)cudaSetDevice(r->device_ordinal);
    r->host_slot_seq_lens[slot] = new_seq_len;
    return rt::memcpy_h2d_async(
               r->d_slot_seq_lens + slot, &new_seq_len, sizeof(uint32_t), r->streams.compute_stream()) == cudaSuccess;
}

bool vt_commit_tree_truncation(
    GpuRunnerHandle* r,
    const CoalescedTruncateItem& item,
    const WireTreeCmd* tree_cmd,
    const uint32_t* post_commit_page_table,
    uint32_t num_pages)
{
    if (!r) return false;
    const uint32_t slot = static_cast<uint32_t>(item.slot);
    if (slot >= r->host_slot_seq_lens.size()) return false;
    (void)cudaSetDevice(r->device_ordinal);

    const uint32_t copy_pages = std::min<uint32_t>(num_pages, r->max_pages_per_slot);

    if ((item.flags & kTruncFlagReplayDeltaLog) != 0u && r->last_verify_slot_nodes[slot] > 0u) {
        uint16_t path[S16_DSPARK_MAX_TREE_NODES]{};
        uint32_t tau = 0u;
        if (tree_cmd && item.accepted_tree_leaf >= 0) {
            tau = tree_cmd->extract_root_to_leaf_path(
                static_cast<uint16_t>(item.accepted_tree_leaf), path);
        } else {
            for (uint16_t b = 0u; b < r->last_verify_slot_nodes[slot] && b < 32u; ++b) {
                if ((item.accepted_path_mask & (1u << b)) != 0u) path[tau++] = b;
            }
        }

        if (tau > 0u && r->cfg.num_kda_layers > 0u) {
            /* Stage tiny 1-commit descriptor in coherent HOST_NUMA buffer */
            auto* c_slot = reinterpret_cast<int32_t*>(r->h_coll_tx);
            auto* c_base = reinterpret_cast<uint32_t*>(r->h_coll_tx + 64u);
            auto* c_tau  = reinterpret_cast<uint32_t*>(r->h_coll_tx + 128u);
            auto* c_path = reinterpret_cast<uint16_t*>(r->h_coll_tx + 192u);
            *c_slot = static_cast<int32_t>(slot);
            *c_base = r->last_verify_slot_base_row[slot];
            *c_tau  = tau;
            std::memcpy(c_path, path, S16_DSPARK_MAX_TREE_NODES * sizeof(uint16_t));

            const uint32_t H_loc = r->cfg.kda_num_heads / r->init_cfg.world_size;
            if (kernels::launch_kda_delta_log_commit_69cta(
                    r->d_kda_ssm_state,
                    r->d_kda_conv_state,
                    r->d_delta_k_bf16,
                    r->d_delta_v_bf16,
                    r->d_delta_g_bf16,
                    r->d_delta_beta_f32,
                    r->d_raw_qkv_bf16,
                    c_slot, c_base, c_path, c_tau,
                    r->cfg.num_kda_layers,
                    static_cast<uint32_t>(r->host_slot_seq_lens.size()),
                    r->delta_pool_rows,
                    1u,
                    H_loc,
                    r->cfg.kda_head_dim,
                    r->streams.compute_stream()) != cudaSuccess) {
                return false;
            }
            /* Synchronize so coherent HOST_NUMA staging can be safely reused by next collective */
            (void)rt::stream_sync(r->streams.compute_stream());
        }

        /* Compact accepted MLA/DSA KV entries from `[base_pos + path[step]]` -> `[base_pos + step]`
         * BEFORE popping trailing unaccepted tree pages from `r->host_slot_page_tables[slot]`! */
        if (tree_cmd && tau > 1u) {
            const auto& pre_pt      = r->host_slot_page_tables[slot];
            const uint32_t base_pos = static_cast<uint32_t>(tree_cmd->base_pos);
            const uint32_t grid_ly  = std::max<uint32_t>(1u, std::max<uint32_t>(r->owned_mla_count, r->cfg.num_mla_layers));
            for (uint32_t step = 1u; step < tau; ++step) {
                const uint32_t src_pos = base_pos + path[step];
                const uint32_t dst_pos = base_pos + step;
                if (src_pos == dst_pos) continue;
                const uint32_t src_blk = src_pos / kKvPageTokens;
                const uint32_t dst_blk = dst_pos / kKvPageTokens;
                if (dst_blk >= copy_pages) continue;
                uint32_t src_pid = kInvalidPageId;
                if (src_blk < pre_pt.size()) {
                    src_pid = pre_pt[src_blk];
                } else if (src_blk < copy_pages) {
                    src_pid = post_commit_page_table[src_blk];
                } else {
                    continue;
                }
                const uint32_t dst_pid  = post_commit_page_table[dst_blk];
                const uint32_t src_phys = src_pid * kKvPageTokens + (src_pos % kKvPageTokens);
                const uint32_t dst_phys = dst_pid * kKvPageTokens + (dst_pos % kKvPageTokens);
                S16_LAUNCH_KERNEL(
                    s16_compact_accepted_kv_tokens_kernel,
                    grid_ly, 128u, 0u, r->streams.compute_stream(),
                    r->d_mla_kv_pool, r->d_dsa_kv_pool,
                    r->max_kv_pages, r->owned_mla_count, r->cfg.num_mla_layers,
                    src_phys, dst_phys);
            }
        }
        r->last_verify_slot_nodes[slot] = 0u;
    }

    r->host_slot_page_tables[slot].assign(post_commit_page_table, post_commit_page_table + copy_pages);
    if (copy_pages > 0u) {
        (void)rt::memcpy_h2d_async(
            r->d_slot_page_tables + static_cast<size_t>(slot) * r->max_pages_per_slot,
            post_commit_page_table,
            copy_pages * sizeof(uint32_t),
            r->streams.compute_stream());
    }

    const uint32_t new_len = static_cast<uint32_t>(std::max<int32_t>(0, item.new_seq_len));
    return vt_update_slot_seq_len(r, slot, new_len);
}

bool vt_capture_kda_snapshot(GpuRunnerHandle* r, uint32_t slot, uint32_t snap_id) {
    if (!r || slot >= r->host_slot_seq_lens.size() || snap_id >= r->max_kda_snaps) return false;
    if (r->cfg.num_kda_layers == 0u) return true;
    (void)cudaSetDevice(r->device_ordinal);

    const uint32_t L_kda = r->cfg.num_kda_layers;
    const uint32_t H_loc = r->cfg.kda_num_heads / r->init_cfg.world_size;
    const uint32_t D     = r->cfg.kda_head_dim;
    const uint32_t ssm_ly  = H_loc * D * D;
    const uint32_t conv_ly = 9u * H_loc * D;
    const dim3 grid((ssm_ly + 255u) / 256u, L_kda, 1u);

    S16_LAUNCH_KERNEL(
        s16_kda_snapshot_capture_kernel, grid, 256u, 0u, r->streams.compute_stream(),
        r->d_kda_ssm_state, r->d_kda_conv_state,
        r->d_snap_ssm_bf16  + static_cast<size_t>(snap_id) * L_kda * ssm_ly,
        r->d_snap_conv_bf16 + static_cast<size_t>(snap_id) * L_kda * conv_ly,
        slot, static_cast<uint32_t>(r->host_slot_seq_lens.size()),
        L_kda, ssm_ly, conv_ly);
    return cudaGetLastError() == cudaSuccess;
}

bool vt_restore_kda_snapshot(GpuRunnerHandle* r, uint32_t slot, uint32_t snap_id) {
    if (!r || slot >= r->host_slot_seq_lens.size() || snap_id >= r->max_kda_snaps) return false;
    if (r->cfg.num_kda_layers == 0u) return true;
    (void)cudaSetDevice(r->device_ordinal);

    const uint32_t L_kda = r->cfg.num_kda_layers;
    const uint32_t H_loc = r->cfg.kda_num_heads / r->init_cfg.world_size;
    const uint32_t D     = r->cfg.kda_head_dim;
    const uint32_t ssm_ly  = H_loc * D * D;
    const uint32_t conv_ly = 9u * H_loc * D;
    const dim3 grid((ssm_ly + 255u) / 256u, L_kda, 1u);

    S16_LAUNCH_KERNEL(
        s16_kda_snapshot_restore_kernel, grid, 256u, 0u, r->streams.compute_stream(),
        r->d_snap_ssm_bf16  + static_cast<size_t>(snap_id) * L_kda * ssm_ly,
        r->d_snap_conv_bf16 + static_cast<size_t>(snap_id) * L_kda * conv_ly,
        r->d_kda_ssm_state, r->d_kda_conv_state,
        slot, static_cast<uint32_t>(r->host_slot_seq_lens.size()),
        L_kda, ssm_ly, conv_ly);
    return cudaGetLastError() == cudaSuccess;
}

__device__ __forceinline__ float compat_bicubic_weight(float x, int k) {
    const float d = fabsf(x - static_cast<float>(k));
    constexpr float a = -0.75f; /* PyTorch F.interpolate(mode="bicubic", align_corners=False) */
    if (d <= 1.0f) return ((a + 2.0f) * d - (a + 3.0f)) * d * d + 1.0f;
    if (d < 2.0f)  return (((d - 5.0f) * d + 8.0f) * d - 4.0f) * a;
    return 0.0f;
}

__device__ __forceinline__ float moonvit_rope2d_repeated_elem(
    const bf16_t* vec,
    uint32_t d,
    uint32_t head_dim,
    uint32_t py,
    uint32_t px,
    float rope_theta)
{
    /* Rope2DPosEmbRepeated (`kimi_k3_vl.py`):
     *   m = d >> 2, freqs[m] = 1 / (theta ** (4*m / head_dim)).
     *   Complex pair 2*m   (dims 4*m+0, 4*m+1) rotated by x_pos * freqs[m];
     *   Complex pair 2*m+1 (dims 4*m+2, 4*m+3) rotated by y_pos * freqs[m]. */
    const uint32_t m    = d >> 2u;
    const uint32_t sub  = d & 3u;
    const float freq    = powf(rope_theta, -static_cast<float>(4u * m) / static_cast<float>(head_dim));
    const float coord   = (sub < 2u) ? static_cast<float>(px) : static_cast<float>(py);
    float sn = 0.0f, cs = 1.0f;
    sm121::sincosf_nostack_hd(coord * freq, sn, cs);

    const uint32_t base = (m << 2u) + ((sub < 2u) ? 0u : 2u);
    const float v_re    = vec[base + 0u].to_float();
    const float v_im    = vec[base + 1u].to_float();
    return ((sub & 1u) == 0u) ? (v_re * cs - v_im * sn) : (v_re * sn + v_im * cs);
}

__global__ void s16_moonvit3d_2drope_mha_exact_kernel(
    const bf16_t* __restrict__ qkv_bf16, /* [N_patches, 3 (Q,K,V), num_heads, head_dim] */
    bf16_t* __restrict__ out_attn_bf16,  /* [N_patches, num_heads * head_dim] */
    uint32_t temporal_frames,
    uint32_t grid_h,
    uint32_t grid_w,
    uint32_t num_heads,
    uint32_t head_dim,
    float rope_theta)
{
    const uint32_t spatial_tokens = grid_h * grid_w;
    const uint32_t total_patches  = temporal_frames * spatial_tokens;
    const uint32_t h              = blockIdx.x;
    const uint32_t q_idx          = blockIdx.y;
    if (h >= num_heads || q_idx >= total_patches || head_dim > S16_VIT_HEAD_DIM) return;

    const uint32_t tid   = threadIdx.x; /* 128 threads = 4 warps */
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
        sm_q[tid]   = moonvit_rope2d_repeated_elem(q_vec, tid, head_dim, q_py, q_px, rope_theta);
        sm_out[tid] = 0.0f;
    }
    if (tid == 0u) {
        sm_m = -INFINITY;
        sm_l = 0.0f;
    }
    __syncthreads();

    const uint32_t warp_id = tid >> 5u;
    const uint32_t lane    = tid & 31u;

    /* Full bidirectional ViT attention across all N_patches = T_f * grid_h * grid_w */
    for (uint32_t k_idx = 0u; k_idx < total_patches; ++k_idx) {
        const uint32_t k_rem = k_idx % spatial_tokens;
        const uint32_t k_py  = k_rem / grid_w;
        const uint32_t k_px  = k_rem % grid_w;

        const bf16_t* k_vec = qkv_bf16 + static_cast<size_t>(k_idx) * qkv_stride +
                              (1u * num_heads + h) * head_dim;
        const bf16_t* v_vec = qkv_bf16 + static_cast<size_t>(k_idx) * qkv_stride +
                              (2u * num_heads + h) * head_dim;

        float prod = 0.0f;
        if (tid < head_dim) {
            const float kv_rot = moonvit_rope2d_repeated_elem(k_vec, tid, head_dim, k_py, k_px, rope_theta);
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

__global__ void s16_moonvit3d_patch_embed_posemb_kernel_compat(
    const float* __restrict__ rgb_chw_t,
    const bf16_t* __restrict__ patch_conv_w,
    const bf16_t* __restrict__ pos_emb_2d,
    bf16_t* __restrict__ out_patches,
    uint32_t temporal_frames,
    uint32_t height_px,
    uint32_t width_px,
    uint32_t patch_size,
    uint32_t pos_h,
    uint32_t pos_w,
    uint32_t hidden_dim)
{
    const uint32_t grid_h      = height_px / patch_size;
    const uint32_t grid_w      = width_px / patch_size;
    const uint32_t num_patches = temporal_frames * grid_h * grid_w;
    const uint32_t patch_idx   = blockIdx.x;
    if (patch_idx >= num_patches) return;

    const uint32_t tf  = patch_idx / (grid_h * grid_w);
    const uint32_t rem = patch_idx % (grid_h * grid_w);
    const uint32_t py  = rem / grid_w;
    const uint32_t px  = rem % grid_w;

    const float fy = ((static_cast<float>(py) + 0.5f) * static_cast<float>(pos_h) /
                      static_cast<float>(grid_h)) - 0.5f;
    const float fx = ((static_cast<float>(px) + 0.5f) * static_cast<float>(pos_w) /
                      static_cast<float>(grid_w)) - 0.5f;
    const int iy0  = static_cast<int>(floorf(fy));
    const int ix0  = static_cast<int>(floorf(fx));
    const float ty = fy - static_cast<float>(iy0);
    const float tx = fx - static_cast<float>(ix0);

    const float* frame_rgb = rgb_chw_t + static_cast<size_t>(tf) * 3u * height_px * width_px;

    for (uint32_t oc = threadIdx.x; oc < hidden_dim; oc += blockDim.x) {
        const bf16_t* w_oc = patch_conv_w + static_cast<size_t>(oc) * 3u * patch_size * patch_size;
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

        float pos2d = 0.0f;
        if (pos_h == grid_h && pos_w == grid_w) {
            pos2d = pos_emb_2d[(static_cast<size_t>(py) * pos_w + px) * hidden_dim + oc].to_float();
        } else {
            for (int dy = -1; dy <= 2; ++dy) {
                const float wy = compat_bicubic_weight(ty, dy);
                const int sy = max(0, min(static_cast<int>(pos_h) - 1, iy0 + dy));
                for (int dx = -1; dx <= 2; ++dx) {
                    const float wx = compat_bicubic_weight(tx, dx);
                    const int sx = max(0, min(static_cast<int>(pos_w) - 1, ix0 + dx));
                    pos2d += (wy * wx) *
                             pos_emb_2d[(static_cast<size_t>(sy) * pos_w + static_cast<size_t>(sx)) *
                                            hidden_dim + oc].to_float();
                }
            }
        }

        float temp_emb = 0.0f;
        if (temporal_frames > 1u) {
            const uint32_t half_d = hidden_dim >> 1u;
            const uint32_t k      = (oc < half_d) ? oc : (oc - half_d);
            const float freq      = powf(10000.0f, -static_cast<float>(k) / static_cast<float>(half_d));
            float sn = 0.0f, cs = 1.0f;
            sm121::sincosf_nostack_hd(static_cast<float>(tf) * freq, sn, cs);
            temp_emb = (oc < half_d) ? sn : cs;
        }

        const float pos_val = bf16_t::from_float(pos2d).to_float() + temp_emb;
        out_patches[static_cast<size_t>(patch_idx) * hidden_dim + oc] =
            bf16_t::from_float(bf16_t::from_float(conv_acc).to_float() + pos_val);
    }
}

bool vt_encode_vision_into_slot(
    GpuRunnerHandle* r,
    uint32_t slot,
    const s16_image_ref_t* imgs,
    uint32_t num_imgs)
{
    if (!r || slot >= r->slot_visuals.size()) return false;
    if (!imgs || num_imgs == 0u || !r->cfg.has_vision || !r->vision.loaded) return true;
    (void)cudaSetDevice(r->device_ordinal);

    auto& sv = r->slot_visuals[slot];
    sv.slab.release();
    sv.total_tokens = 0u;
    sv.cursor       = 0u;

    const uint32_t H   = r->cfg.hidden_size;
    const uint32_t vH  = r->cfg.vt_hidden_size;
    const uint32_t vI  = r->cfg.vt_intermediate_size;
    const uint32_t qH  = r->cfg.vt_qkv_hidden_size;
    const uint32_t P   = r->cfg.vt_patch_size;
    const uint32_t MRG = r->cfg.mm_merge_kernel;
    const uint32_t dMM = r->cfg.mm_merged_in_dim();

    uint32_t total_merged = 0u;
    for (uint32_t im = 0u; im < num_imgs; ++im) {
        const uint32_t hp = std::max<uint32_t>(P * MRG, (imgs[im].height / (P * MRG)) * (P * MRG));
        const uint32_t wp = std::max<uint32_t>(P * MRG, (imgs[im].width  / (P * MRG)) * (P * MRG));
        total_merged += (hp / (P * MRG)) * (wp / (P * MRG));
    }
    if (total_merged == 0u) return true;
    if (!sv.slab.allocate(static_cast<size_t>(total_merged) * H * sizeof(bf16_t),
                          r->device_ordinal, r->uma_floor)) {
        return false;
    }

    uint32_t out_tok_off = 0u;
    cudaStream_t st = r->streams.compute_stream();

    for (uint32_t im = 0u; im < num_imgs; ++im) {
        const auto& ref = imgs[im];
        const uint32_t tf = std::clamp<uint32_t>(
            ref.temporal_frames > 0u ? ref.temporal_frames : 1u, 1u, r->cfg.vt_pos_time);
        const uint32_t hp     = std::max<uint32_t>(P * MRG, (ref.height / (P * MRG)) * (P * MRG));
        const uint32_t wp     = std::max<uint32_t>(P * MRG, (ref.width  / (P * MRG)) * (P * MRG));
        const uint32_t gh     = hp / P;
        const uint32_t gw     = wp / P;
        const uint32_t npatch = tf * gh * gw;
        const uint32_t nmerg  = (gh / MRG) * (gw / MRG);

        std::vector<float> rgb(static_cast<size_t>(tf) * 3u * hp * wp, 0.0f);
        if (ref.pixels_or_bytes && ref.byte_len > 0u) {
            if (ref.pixel_format == 1u && ref.byte_len >= rgb.size() * sizeof(float)) {
                std::memcpy(rgb.data(), ref.pixels_or_bytes, rgb.size() * sizeof(float));
            } else {
                for (uint32_t t = 0u; t < tf; ++t) {
                    for (uint32_t y = 0u; y < hp; ++y) {
                        for (uint32_t x = 0u; x < wp; ++x) {
                            const size_t hwc = ((static_cast<size_t>(t) * hp + y) * wp + x) * 3u;
                            for (uint32_t c = 0u; c < 3u; ++c) {
                                const uint8_t px = ref.pixels_or_bytes[(hwc + c) % ref.byte_len];
                                rgb[((static_cast<size_t>(t) * 3u + c) * hp + y) * wp + x] =
                                    (static_cast<float>(px) / 127.5f) - 1.0f;
                            }
                        }
                    }
                }
            }
        }

        const size_t tmp_bytes =
            align_up_sz(rgb.size() * sizeof(float)) +
            align_up_sz(static_cast<size_t>(npatch) * vH * sizeof(bf16_t)) * 2u +
            align_up_sz(static_cast<size_t>(npatch) * 3u * qH * sizeof(bf16_t)) +
            align_up_sz(static_cast<size_t>(npatch) * qH * sizeof(bf16_t)) +
            align_up_sz(static_cast<size_t>(npatch) * std::max<uint32_t>(vI, H) * sizeof(float)) +
            align_up_sz(static_cast<size_t>(npatch) * vI * sizeof(bf16_t)) +
            align_up_sz(static_cast<size_t>(nmerg) * dMM * sizeof(bf16_t)) * 2u;

        DeviceWeightSlabAllocator tmp_slab;
        if (!tmp_slab.allocate(tmp_bytes, r->device_ordinal, r->uma_floor)) return false;
        SlabSubAllocator sub;
        sub.reset(tmp_slab.data(), tmp_slab.size());

        float*  d_rgb    = sub.alloc<float>(rgb.size());
        bf16_t* d_x      = sub.alloc<bf16_t>(static_cast<size_t>(npatch) * vH);
        bf16_t* d_xn     = sub.alloc<bf16_t>(static_cast<size_t>(npatch) * vH);
        bf16_t* d_qkv    = sub.alloc<bf16_t>(static_cast<size_t>(npatch) * 3u * qH);
        bf16_t* d_aout   = sub.alloc<bf16_t>(static_cast<size_t>(npatch) * qH);
        float*  d_f32    = sub.alloc<float>(static_cast<size_t>(npatch) * std::max<uint32_t>(vI, H));
        bf16_t* d_fc_act = sub.alloc<bf16_t>(static_cast<size_t>(npatch) * vI);
        bf16_t* d_mrg    = sub.alloc<bf16_t>(static_cast<size_t>(nmerg) * dMM);
        bf16_t* d_mrg2   = sub.alloc<bf16_t>(static_cast<size_t>(nmerg) * dMM);

        (void)rt::memcpy_h2d_async(d_rgb, rgb.data(), rgb.size() * sizeof(float), st);

        /* Patch Conv2d + Bicubic 2D PosEmb (`vt_pos_height` grid!) */
        S16_LAUNCH_KERNEL(
            s16_moonvit3d_patch_embed_posemb_kernel_compat, npatch, 256u, 0u, st,
            d_rgb, r->vision.d_patch_proj, r->vision.d_patch_pos, d_x,
            tf, hp, wp, P, r->cfg.vt_pos_height, r->cfg.vt_pos_width, vH);

        for (uint32_t b = 0u; b < r->cfg.vt_num_hidden_layers; ++b) {
            const auto& blk = r->vision.blocks[b];
            S16_LAUNCH_KERNEL(
                s16_rmsnorm_bf16_rows_kernel, npatch, 256u, 0u, st,
                d_x, blk.d_norm0, d_xn, npatch, vH, r->cfg.vt_norm_eps);
            (void)kernels::launch_dense_gemm_bf16_or_mxfp8_wormhole(
                d_xn, nullptr, nullptr, blk.d_wqkv, nullptr, nullptr, d_qkv,
                npatch, 3u * qH, vH, false, nullptr, nullptr, 0ULL, st);
            const dim3 mha_grid(r->cfg.vt_num_attention_heads, npatch, 1u);
            S16_LAUNCH_KERNEL(
                s16_moonvit3d_2drope_mha_exact_kernel, mha_grid, 128u, 0u, st,
                d_qkv, d_aout, tf, gh, gw,
                r->cfg.vt_num_attention_heads, qH / r->cfg.vt_num_attention_heads,
                r->cfg.vt_rope_theta);
            (void)kernels::launch_gemm_bf16_sm121_f32(
                d_aout, blk.d_wo, d_f32, npatch, vH, qH, st);
            S16_LAUNCH_KERNEL(
                s16_add_f32_into_bf16_kernel,
                static_cast<uint32_t>((static_cast<size_t>(npatch) * vH + 255u) / 256u), 256u, 0u, st,
                d_x, d_f32, static_cast<size_t>(npatch) * vH);

            S16_LAUNCH_KERNEL(
                s16_rmsnorm_bf16_rows_kernel, npatch, 256u, 0u, st,
                d_x, blk.d_norm1, d_xn, npatch, vH, r->cfg.vt_norm_eps);
            (void)kernels::launch_gemm_bf16_sm121_f32(
                d_xn, blk.d_fc0, d_f32, npatch, vI, vH, st);
            S16_LAUNCH_KERNEL(
                s16_gelu_tanh_f32_to_bf16_kernel,
                static_cast<uint32_t>((static_cast<size_t>(npatch) * vI + 255u) / 256u), 256u, 0u, st,
                d_f32, d_fc_act, static_cast<size_t>(npatch) * vI);
            (void)kernels::launch_gemm_bf16_sm121_f32(
                d_fc_act, blk.d_fc1, d_f32, npatch, vH, vI, st);
            S16_LAUNCH_KERNEL(
                s16_add_f32_into_bf16_kernel,
                static_cast<uint32_t>((static_cast<size_t>(npatch) * vH + 255u) / 256u), 256u, 0u, st,
                d_x, d_f32, static_cast<size_t>(npatch) * vH);
        }

        S16_LAUNCH_KERNEL(
            s16_rmsnorm_bf16_rows_kernel, npatch, 256u, 0u, st,
            d_x, r->vision.d_final_ln, d_xn, npatch, vH, r->cfg.vt_norm_eps);
        (void)kernels::launch_patch_merger_2x2_and_scatter(
            d_xn, d_mrg, tf, gh, gw, vH, st);
        (void)kernels::launch_gemm_bf16_sm121_f32(
            d_mrg, r->vision.d_mm_proj_0, d_f32, nmerg, dMM, dMM, st);
        S16_LAUNCH_KERNEL(
            s16_gelu_f32_to_bf16_kernel,
            static_cast<uint32_t>((static_cast<size_t>(nmerg) * dMM + 255u) / 256u), 256u, 0u, st,
            d_f32, d_mrg2, static_cast<size_t>(nmerg) * dMM);
        (void)kernels::launch_gemm_bf16_sm121_f32(
            d_mrg2, r->vision.d_mm_proj_2, d_f32, nmerg, H, dMM, st);

        bf16_t* dst_slot_vis = static_cast<bf16_t*>(sv.slab.data()) + static_cast<size_t>(out_tok_off) * H;
        S16_LAUNCH_KERNEL(
            s16_cast_f32_to_bf16_kernel,
            static_cast<uint32_t>((static_cast<size_t>(nmerg) * H + 255u) / 256u), 256u, 0u, st,
            d_f32, dst_slot_vis, static_cast<size_t>(nmerg) * H);
        S16_LAUNCH_KERNEL(
            s16_rmsnorm_bf16_rows_kernel, nmerg, 256u, 0u, st,
            dst_slot_vis, r->vision.d_mm_post_norm, dst_slot_vis, nmerg, H, r->cfg.mm_norm_eps);

        (void)rt::stream_sync(st);
        out_tok_off += nmerg;
    }

    sv.total_tokens = out_tok_off;
    sv.cursor       = 0u;
    return true;
}

/* ============================================================================
 * 7. Full 93-Layer Native `sm_121a` Distributed Forward Pass (`vt_execute_forward`)
 * ============================================================================ */

bool vt_execute_forward(
    GpuRunnerHandle* r,
    uint64_t& inout_rdma_seq,
    const WireRowMeta* rows,
    uint32_t num_rows,
    bool sp16_ep16_prefill_mode,
    bool need_full_logits,
    bool record_layer_probes,
    bool is_prefill_step,
    engine::StepForwardResult& out_result)
{
    if (!r || !rows || num_rows == 0u) return false;
    (void)cudaSetDevice(r->device_ordinal);

    if (!r->ensure_activation_workspace(num_rows)) return false;

    const auto t_fwd_start = std::chrono::steady_clock::now();
    double rdma_us_accum   = 0.0;

    const S16ModelConfig& cfg = r->cfg;
    const uint32_t W          = r->init_cfg.world_size;
    const uint32_t R          = r->init_cfg.rank;
    const uint32_t H          = cfg.hidden_size;
    const uint32_t V          = cfg.vocab_size;
    const uint32_t V_loc      = V / W;
    const uint32_t V_off      = R * V_loc;
    const uint32_t NB         = cfg.attn_res_num_blocks;
    const uint32_t max_slots  = static_cast<uint32_t>(r->host_slot_seq_lens.size());
    cudaStream_t cstream      = r->streams.compute_stream();
    cudaStream_t sstream      = r->streams.shared_stream();

    auto sync_and_ar16_f32 = [&](float* tx_f32, float* rx_f32, size_t count) {
        if (r->fabric && W > 1u) {
            (void)rt::stream_sync(cstream);
            const auto t0 = std::chrono::steady_clock::now();
            r->fabric->ar16_f32(inout_rdma_seq++, tx_f32, rx_f32, count);
            const auto t1 = std::chrono::steady_clock::now();
            rdma_us_accum += std::chrono::duration<double, std::micro>(t1 - t0).count();
        } else if (tx_f32 != rx_f32) {
            (void)rt::memcpy_d2d_async(rx_f32, tx_f32, count * sizeof(float), cstream);
        }
    };

    auto sync_and_ag16_bytes = [&](const void* loc_buf, size_t loc_bytes, void* all_buf) {
        if (r->fabric && W > 1u) {
            (void)rt::stream_sync(cstream);
            const auto t0 = std::chrono::steady_clock::now();
            r->fabric->pair_ag16(inout_rdma_seq++, loc_buf, loc_bytes, all_buf);
            const auto t1 = std::chrono::steady_clock::now();
            rdma_us_accum += std::chrono::duration<double, std::micro>(t1 - t0).count();
        } else if (loc_buf != all_buf) {
            (void)rt::memcpy_d2d_async(all_buf, loc_buf, loc_bytes, cstream);
        }
    };

    const int32_t first_slot = rows[0].slot;
    bool is_contiguous_prefill = (rows[0].parent_row < 0) && (is_prefill_step || num_rows > 1u);
    bool single_slot_batch = true;
    uint32_t max_possible_vis = 0u;

    for (uint32_t i = 0u; i < num_rows; ++i) {
        const uint32_t sl = static_cast<uint32_t>(rows[i].slot);
        if (rows[i].slot != first_slot) single_slot_batch = false;
        if (i > 0u && (rows[i].slot != first_slot || rows[i].parent_row >= 0 ||
                       rows[i].pos != rows[i - 1u].pos + 1)) {
            is_contiguous_prefill = false;
        }
        const uint32_t cand_vis =
            std::max<uint32_t>(static_cast<uint32_t>(rows[i].pos + 1),
                               (sl < r->host_slot_seq_lens.size() ? r->host_slot_seq_lens[sl] : 0u) + 32u);
        if (cand_vis > max_possible_vis) max_possible_vis = cand_vis;
    }

    /* Record per-slot tree row spans & parents for `launch_kda_delta_log_commit_69cta` */
    std::fill(r->last_verify_slot_nodes.begin(), r->last_verify_slot_nodes.end(), 0u);
    r->last_verify_parents.resize(num_rows);
    std::vector<int16_t> host_local_parents(num_rows, -1);

    {
        uint32_t rb = 0u;
        while (rb < num_rows) {
            const uint32_t sl = static_cast<uint32_t>(rows[rb].slot);
            uint32_t re = rb + 1u;
            while (re < num_rows && static_cast<uint32_t>(rows[re].slot) == sl) ++re;
            if (!is_contiguous_prefill && sl < max_slots) {
                r->last_verify_slot_base_row[sl] = rb;
                r->last_verify_slot_nodes[sl]    = re - rb;
            }
            for (uint32_t i = rb; i < re; ++i) {
                r->last_verify_parents[i] = static_cast<int16_t>(rows[i].parent_row);
                if (is_contiguous_prefill) {
                    host_local_parents[i] =
                        (i == rb) ? static_cast<int16_t>(-1) : static_cast<int16_t>(i - rb - 1u);
                } else {
                    const int32_t pr = rows[i].parent_row;
                    host_local_parents[i] =
                        (pr < 0) ? static_cast<int16_t>(-1)
                                 : static_cast<int16_t>(pr - static_cast<int32_t>(rb));
                }
            }
            rb = re;
        }
    }

    /* Upload batch metadata, parent indices, & any `<|media_pad|>` GPU visual overrides */
    (void)rt::memcpy_h2d_async(r->d_row_meta, rows, num_rows * sizeof(WireRowMeta), cstream);
    (void)rt::memcpy_h2d_async(r->d_local_parents, host_local_parents.data(), num_rows * sizeof(int16_t), cstream);

    bool any_visual = false;
    std::vector<int32_t> host_vis_idx(num_rows, -1);
    uint32_t vis_batch_cnt = 0u;
    for (uint32_t i = 0u; i < num_rows; ++i) {
        if (rows[i].token_id == cfg.media_placeholder_token_id) {
            const uint32_t sl = static_cast<uint32_t>(rows[i].slot);
            if (sl < r->slot_visuals.size()) {
                auto& sv = r->slot_visuals[sl];
                if (sv.cursor < sv.total_tokens && sv.slab.data() != nullptr) {
                    const bf16_t* src_v =
                        static_cast<const bf16_t*>(sv.slab.data()) + static_cast<size_t>(sv.cursor) * H;
                    (void)rt::memcpy_d2d_async(
                        r->d_visual_batch_rows + static_cast<size_t>(vis_batch_cnt) * H,
                        src_v, H * sizeof(bf16_t), cstream);
                    host_vis_idx[i] = static_cast<int32_t>(vis_batch_cnt++);
                    ++sv.cursor;
                    any_visual = true;
                }
            }
        }
    }
    if (any_visual) {
        (void)rt::memcpy_h2d_async(r->d_row_visual_idx, host_vis_idx.data(), num_rows * sizeof(int32_t), cstream);
    }

    /* Build physical `write_kv_slots` & short-context (`vis_len <= dsa_index_topk`) `d_phys_topk` on GPU */
    S16_LAUNCH_KERNEL(
        s16_build_mla_write_and_short_phys_topk_kernel, num_rows, 256u, 0u, cstream,
        r->d_row_meta, r->d_slot_page_tables, r->d_slot_seq_lens,
        r->d_write_kv_slots, r->d_phys_topk, r->d_row_need_long_dsa,
        num_rows, r->max_pages_per_slot, cfg.dsa_index_topk, is_contiguous_prefill);

    std::vector<uint32_t> host_need_long_dsa;
    bool has_any_long_dsa = false;
    if (max_possible_vis > cfg.dsa_index_topk) {
        host_need_long_dsa.resize(num_rows, 0u);
        (void)rt::memcpy_d2h_async(
            host_need_long_dsa.data(), r->d_row_need_long_dsa, num_rows * sizeof(uint32_t), cstream);
        (void)rt::stream_sync(cstream);
        uint32_t max_long_kv = 0u;
        for (uint32_t vlen : host_need_long_dsa) {
            if (vlen > max_long_kv) max_long_kv = vlen;
        }
        if (max_long_kv > 0u) {
            has_any_long_dsa = true;
            if (!r->ensure_dsa_score_scratch(max_long_kv)) return false;
        }
    }

    /* Segmented CUDA Graph eligibility: single-slot (`slot == 0`), exact bucket M <= 32,
     * short/medium context (`<= dsa_index_topk`), decode/tree-verify without probes */
    const int32_t graph_bkt = sm121::graph_bucket_index(num_rows);
    const bool seg_graph_active =
        r->use_cuda_graphs &&
        (graph_bkt >= 0) &&
        (num_rows <= 32u) &&
        single_slot_batch &&
        (first_slot == 0) &&
        !is_contiguous_prefill &&
        !sp16_ep16_prefill_mode &&
        !record_layer_probes &&
        !has_any_long_dsa &&
        !any_visual;
    uint32_t seg_cursor = 0u;

    auto exec_gpu_segment = [&](auto&& body_fn) {
        if (!seg_graph_active) {
            body_fn();
            return;
        }
        const uint32_t sid = seg_cursor++;
        if (r->streams.has_captured_segment(graph_bkt, sid)) {
            (void)r->streams.launch_captured_segment(graph_bkt, sid);
            return;
        }
        if (r->streams.begin_segment_capture(graph_bkt, sid)) {
            body_fn();
            if (r->streams.end_segment_capture(graph_bkt, sid)) {
                (void)r->streams.launch_captured_segment(graph_bkt, sid);
                return;
            }
        }
        body_fn();
    };

    /* 1. Vocab-Parallel Embedding Lookup + AR16 + Multimodal Scatter */
    auto* tx_f32  = reinterpret_cast<float*>(r->h_coll_tx);
    auto* rx_f32  = reinterpret_cast<float*>(r->h_coll_rx);
    auto* tx_bf16 = reinterpret_cast<bf16_t*>(r->h_coll_tx);
    auto* rx_bf16 = reinterpret_cast<bf16_t*>(r->h_coll_rx);

    exec_gpu_segment([&]() {
        const dim3 egrid((H + 255u) / 256u, num_rows, 1u);
        S16_LAUNCH_KERNEL(
            s16_vocab_parallel_embed_f32_kernel, egrid, 256u, 0u, cstream,
            r->d_row_meta, r->d_embed_vocab_shard, tx_f32,
            num_rows, H, V_off, V_loc);
    });
    sync_and_ar16_f32(tx_f32, rx_f32, static_cast<size_t>(num_rows) * H);

    /* Prepare probe & DSpark tap containers */
    const size_t tap_dim = static_cast<size_t>(cfg.dspark_num_taps) * H;
    if (record_layer_probes) {
        out_result.probe_attn_out.assign(cfg.num_hidden_layers, {});
        out_result.probe_ffn_out.assign(cfg.num_hidden_layers, {});
        out_result.probe_attnres_mix.assign(cfg.num_hidden_layers, {});
        out_result.probe_attnres_nvb.assign(cfg.num_hidden_layers, 0u);
    }

    auto record_bf16_probe = [&](const bf16_t* d_src, size_t elems, std::vector<float>& dst) {
        std::vector<bf16_t> tmp(elems);
        (void)rt::memcpy_d2h_async(tmp.data(), d_src, elems * sizeof(bf16_t), cstream);
        (void)rt::stream_sync(cstream);
        dst.resize(elems);
        for (size_t i = 0u; i < elems; ++i) dst[i] = tmp[i].to_float();
    };

    uint32_t nvb = 0u;

    /* 2. Execute All 93 Hybrid KDA + NoPE Sparse-MLA + Latent MXFP4 MoE Layers on GPU */
    for (uint32_t l = 0u; l < cfg.num_hidden_layers; ++l) {
        const auto& ly = r->layers[l];

        /* 2A. Pre-Attention AttnResidual (`NB=8`) + DSpark Tap Capture + Front-End Projections! */
        const uint32_t cur_nvb    = nvb;
        const bool     snap_after = (l > 0u) && cfg.writes_attn_res_bank_pre_attn(l);
        const int32_t  prev_tap   = (l > 0u) ? cfg.dspark_tap_index(l - 1u) : -1;

        if (cfg.is_kda_layer(l)) {
            const uint32_t ko     = static_cast<uint32_t>(cfg.kda_ordinal(l));
            const uint32_t H_loc  = cfg.kda_num_heads / W;
            const uint32_t D_kda  = cfg.kda_head_dim;
            const uint32_t P_loc  = H_loc * D_kda;
            const uint32_t Rf     = cfg.kda_forget_rank;
            const uint32_t Rf_loc = Rf / W;

            exec_gpu_segment([&]() {
                if (l == 0u) {
                    const dim3 egrid((H + 255u) / 256u, num_rows, 1u);
                    S16_LAUNCH_KERNEL(
                        s16_embed_finalize_and_visual_scatter_kernel, egrid, 256u, 0u, cstream,
                        rx_f32,
                        any_visual ? r->d_visual_batch_rows : nullptr,
                        any_visual ? r->d_row_visual_idx : nullptr,
                        r->d_x_embed, num_rows, H);
                    (void)kernels::launch_attn_res_init_l0(
                        r->d_x_embed, ly.d_input_ln, r->d_running_p, r->d_res_bank,
                        r->d_h_in, nullptr, nullptr, num_rows, H, NB, cfg.rms_norm_eps, false, cstream);
                } else {
                    bf16_t* tap_dst =
                        (prev_tap >= 0 && static_cast<uint32_t>(prev_tap) < cfg.dspark_num_taps)
                            ? (r->d_dspark_planar + static_cast<size_t>(prev_tap) * num_rows * H)
                            : (record_layer_probes ? r->d_mix_scratch : nullptr);
                    (void)kernels::launch_attn_res_fused_aggregate(
                        r->d_sublayer_out, r->d_running_p, r->d_res_bank,
                        cur_nvb, snap_after,
                        ly.d_self_res_norm, ly.d_self_res_proj, ly.d_input_ln,
                        tap_dst, r->d_h_in, nullptr, nullptr, nullptr,
                        num_rows, H, NB, cfg.rms_norm_eps, false, cstream);
                }

                /* Fused 6-way `[q; k; v; g; b; f_a]` GEMM `[3086, 7168]` when contiguous in slab! */
                if (ly.kda_in_fused_6) {
                    const uint32_t n_tot = 4u * P_loc + H_loc + Rf_loc;
                    (void)kernels::launch_gemm_bf16_sm121_f32(
                        r->d_h_in, ly.d_kda_q_proj, r->d_proj_f32_scratch,
                        num_rows, n_tot, H, cstream);
                    FusedSplit6Desc sp{};
                    sp.num_outs   = 6u;
                    sp.total_cols = n_tot;
                    sp.dst[0] = r->d_q_raw; sp.cols[0] = P_loc;  sp.col_offs[0] = 0u;
                    sp.dst[1] = r->d_k_raw; sp.cols[1] = P_loc;  sp.col_offs[1] = P_loc;
                    sp.dst[2] = r->d_v_raw; sp.cols[2] = P_loc;  sp.col_offs[2] = 2u * P_loc;
                    sp.dst[3] = r->d_g_out; sp.cols[3] = P_loc;  sp.col_offs[3] = 3u * P_loc;
                    sp.dst[4] = r->d_b_raw; sp.cols[4] = H_loc;  sp.col_offs[4] = 4u * P_loc;
                    sp.dst[5] = tx_bf16;    sp.cols[5] = Rf_loc; sp.col_offs[5] = 4u * P_loc + H_loc;
                    const dim3 sgrid((n_tot + 255u) / 256u, num_rows, 1u);
                    S16_LAUNCH_KERNEL(
                        s16_split_fused_f32_outputs_kernel, sgrid, 256u, 0u, cstream,
                        r->d_proj_f32_scratch, sp, num_rows);
                } else {
                    (void)kernels::launch_dense_gemm_bf16_or_mxfp8_wormhole(r->d_h_in, nullptr, nullptr, ly.d_kda_q_proj, nullptr, nullptr, r->d_q_raw, num_rows, P_loc, H, false, nullptr, nullptr, 0ULL, cstream);
                    (void)kernels::launch_dense_gemm_bf16_or_mxfp8_wormhole(r->d_h_in, nullptr, nullptr, ly.d_kda_k_proj, nullptr, nullptr, r->d_k_raw, num_rows, P_loc, H, false, nullptr, nullptr, 0ULL, cstream);
                    (void)kernels::launch_dense_gemm_bf16_or_mxfp8_wormhole(r->d_h_in, nullptr, nullptr, ly.d_kda_v_proj, nullptr, nullptr, r->d_v_raw, num_rows, P_loc, H, false, nullptr, nullptr, 0ULL, cstream);
                    (void)kernels::launch_dense_gemm_bf16_or_mxfp8_wormhole(r->d_h_in, nullptr, nullptr, ly.d_attn_g_proj, nullptr, nullptr, r->d_g_out, num_rows, P_loc, H, false, nullptr, nullptr, 0ULL, cstream);
                    (void)kernels::launch_dense_gemm_bf16_or_mxfp8_wormhole(r->d_h_in, nullptr, nullptr, ly.d_kda_b_proj, nullptr, nullptr, r->d_b_raw, num_rows, H_loc, H, false, nullptr, nullptr, 0ULL, cstream);
                    (void)kernels::launch_dense_gemm_bf16_or_mxfp8_wormhole(r->d_h_in, nullptr, nullptr, ly.d_kda_f_a_proj, nullptr, nullptr, tx_bf16, num_rows, Rf_loc, H, false, nullptr, nullptr, 0ULL, cstream);
                }
            });

            if (l == 0u) nvb = 1u;
            else if (snap_after) ++nvb;

            if (record_layer_probes) {
                out_result.probe_attnres_nvb[l] = nvb;
                const bf16_t* mix_src =
                    (l == 0u) ? r->d_x_embed
                              : ((prev_tap >= 0 && static_cast<uint32_t>(prev_tap) < cfg.dspark_num_taps)
                                     ? (r->d_dspark_planar + static_cast<size_t>(prev_tap) * num_rows * H)
                                     : r->d_mix_scratch);
                record_bf16_probe(mix_src, static_cast<size_t>(num_rows) * H, out_result.probe_attnres_mix[l]);
            }

            /* 2-Hop `PAIR_AG16` on forget bottleneck `f_a` (`[num_rows, Rf_loc]` BF16 = `16 B/row`) */
            sync_and_ag16_bytes(tx_bf16, static_cast<size_t>(num_rows) * Rf_loc * sizeof(bf16_t), rx_bf16);

            exec_gpu_segment([&]() {
                if (W > 1u) {
                    const dim3 tgrid((Rf + 255u) / 256u, num_rows, 1u);
                    S16_LAUNCH_KERNEL(
                        s16_transpose_ag16_bf16_kernel, tgrid, 256u, 0u, cstream,
                        rx_bf16, r->d_fa_full, W, num_rows, Rf_loc);
                } else {
                    (void)rt::memcpy_d2d_async(r->d_fa_full, rx_bf16, static_cast<size_t>(num_rows) * Rf * sizeof(bf16_t), cstream);
                }

                (void)kernels::launch_dense_gemm_bf16_or_mxfp8_wormhole(
                    r->d_fa_full, nullptr, nullptr, ly.d_kda_f_b_proj, nullptr, nullptr,
                    r->d_a_raw, num_rows, P_loc, Rf, false, nullptr, nullptr, 0ULL, cstream);

                /* Per-slot KDA Conv1d+SiLU+L2Norm+Gate + Chunk-64 WY Prefill or Delta-Log Tree Verify */
                uint32_t rb = 0u;
                while (rb < num_rows) {
                    const uint32_t sl = static_cast<uint32_t>(rows[rb].slot);
                    uint32_t re = rb + 1u;
                    while (re < num_rows && static_cast<uint32_t>(rows[re].slot) == sl) ++re;
                    const uint32_t sl_rows = re - rb;

                    bf16_t* conv_slot =
                        r->d_kda_conv_state +
                        (static_cast<size_t>(ko) * max_slots + sl) * (9ULL * P_loc);
                    float* ssm_slot =
                        r->d_kda_ssm_state +
                        (static_cast<size_t>(ko) * max_slots + sl) * (static_cast<size_t>(H_loc) * D_kda * D_kda);

                    (void)kernels::launch_kda_fused_conv_silu_l2_gate(
                        r->d_q_raw + static_cast<size_t>(rb) * P_loc,
                        r->d_k_raw + static_cast<size_t>(rb) * P_loc,
                        r->d_v_raw + static_cast<size_t>(rb) * P_loc,
                        is_contiguous_prefill ? nullptr : (r->d_local_parents + rb),
                        ly.d_kda_q_conv1d, ly.d_kda_k_conv1d, ly.d_kda_v_conv1d,
                        conv_slot,
                        r->d_a_raw + static_cast<size_t>(rb) * P_loc,
                        ly.d_kda_a_log, ly.d_kda_dt_bias,
                        r->d_b_raw + static_cast<size_t>(rb) * H_loc,
                        r->d_q_hat + static_cast<size_t>(rb) * P_loc,
                        r->d_k_hat + static_cast<size_t>(rb) * P_loc,
                        r->d_v_conv + static_cast<size_t>(rb) * P_loc,
                        r->d_g_log + static_cast<size_t>(rb) * P_loc,
                        r->d_beta + static_cast<size_t>(rb) * H_loc,
                        sl_rows, H_loc, D_kda, cfg.kda_l2_norm_eps, cfg.kda_gate_lower_bound, cstream);

                    if (is_contiguous_prefill) {
                        (void)kernels::launch_kda_chunk_wy_prefill(
                            r->d_q_hat + static_cast<size_t>(rb) * P_loc,
                            r->d_k_hat + static_cast<size_t>(rb) * P_loc,
                            r->d_v_conv + static_cast<size_t>(rb) * P_loc,
                            r->d_g_log + static_cast<size_t>(rb) * P_loc,
                            r->d_beta + static_cast<size_t>(rb) * H_loc,
                            ssm_slot,
                            r->d_kda_attn_f32 + static_cast<size_t>(rb) * P_loc,
                            sl_rows, H_loc, D_kda, cstream);

                        S16_LAUNCH_KERNEL(
                            s16_kda_update_prefill_conv_hist_kernel,
                            (P_loc + 127u) / 128u, 128u, 0u, cstream,
                            r->d_q_raw + static_cast<size_t>(rb) * P_loc,
                            r->d_k_raw + static_cast<size_t>(rb) * P_loc,
                            r->d_v_raw + static_cast<size_t>(rb) * P_loc,
                            conv_slot, sl_rows, P_loc);
                    } else {
                        const size_t dl_ly_vec = static_cast<size_t>(ko) * r->delta_pool_rows * P_loc;
                        const size_t dl_ly_sc  = static_cast<size_t>(ko) * r->delta_pool_rows * H_loc;
                        (void)kernels::launch_kda_delta_log_tree_verify(
                            r->d_q_hat + static_cast<size_t>(rb) * P_loc,
                            r->d_k_hat + static_cast<size_t>(rb) * P_loc,
                            r->d_v_conv + static_cast<size_t>(rb) * P_loc,
                            r->d_g_log + static_cast<size_t>(rb) * P_loc,
                            r->d_beta + static_cast<size_t>(rb) * H_loc,
                            r->d_local_parents + rb,
                            ssm_slot,
                            r->d_kda_attn_f32 + static_cast<size_t>(rb) * P_loc,
                            r->d_delta_k_bf16 + dl_ly_vec + static_cast<size_t>(rb) * P_loc,
                            r->d_delta_v_bf16 + dl_ly_vec + static_cast<size_t>(rb) * P_loc,
                            r->d_delta_g_bf16 + dl_ly_vec + static_cast<size_t>(rb) * P_loc,
                            r->d_delta_beta_f32 + dl_ly_sc + static_cast<size_t>(rb) * H_loc,
                            1u, sl_rows, H_loc, D_kda, cstream);

                        const dim3 pgrid((P_loc + 127u) / 128u, sl_rows, 1u);
                        S16_LAUNCH_KERNEL(
                            s16_kda_pack_verify_raw_qkv_kernel, pgrid, 128u, 0u, cstream,
                            r->d_q_raw + static_cast<size_t>(rb) * P_loc,
                            r->d_k_raw + static_cast<size_t>(rb) * P_loc,
                            r->d_v_raw + static_cast<size_t>(rb) * P_loc,
                            r->d_raw_qkv_bf16 + static_cast<size_t>(ko) * r->delta_pool_rows * 3u * P_loc,
                            rb, sl_rows, P_loc);
                    }
                    rb = re;
                }

                (void)kernels::launch_kda_fused_rmsnorm_gated(
                    r->d_kda_attn_f32, r->d_g_out, ly.d_kda_o_norm,
                    r->d_attn_gated_bf16, num_rows, H_loc, D_kda, cfg.rms_norm_eps, cstream);

                (void)kernels::launch_gemm_bf16_sm121_f32(
                    r->d_attn_gated_bf16, ly.d_attn_o_proj, tx_f32,
                    num_rows, H, P_loc, cstream);
            });

            sync_and_ar16_f32(tx_f32, rx_f32, static_cast<size_t>(num_rows) * H);

            exec_gpu_segment([&]() {
                const size_t ne = static_cast<size_t>(num_rows) * H;
                S16_LAUNCH_KERNEL(
                    s16_cast_f32_to_bf16_kernel,
                    static_cast<uint32_t>((ne + 255u) / 256u), 256u, 0u, cstream,
                    rx_f32, r->d_sublayer_out, ne);
            });
        } else {
            /* 2B. Strict-NoPE Sparse-MLA + DSA Indexer + 8-Way Intra-Switch OwnerCache */
            const uint32_t mo         = static_cast<uint32_t>(cfg.mla_ordinal(l));
            const int32_t  owned_slot = r->mla_ord_to_owned[mo];
            const uint32_t H_loc      = cfg.mla_num_heads / W;
            const uint32_t D_nope     = cfg.qk_nope_head_dim;
            const uint32_t D_pe       = cfg.qk_rope_head_dim;
            const uint32_t D_qk       = D_nope + D_pe;
            const uint32_t D_v        = cfg.v_head_dim;
            const uint32_t O_loc      = H_loc * D_v;
            const uint32_t Rq         = cfg.q_lora_rank;
            const uint32_t Rq_loc     = Rq / W;
            const uint32_t Rkv        = cfg.kv_lora_rank;
            const uint32_t Kva        = Rkv + D_pe;
            const uint32_t Hidx       = cfg.dsa_index_num_heads;
            const uint32_t Hidx_loc   = Hidx / W;
            const uint32_t Didx       = cfg.dsa_index_head_dim;

            exec_gpu_segment([&]() {
                if (l == 0u) {
                    const dim3 egrid((H + 255u) / 256u, num_rows, 1u);
                    S16_LAUNCH_KERNEL(
                        s16_embed_finalize_and_visual_scatter_kernel, egrid, 256u, 0u, cstream,
                        rx_f32,
                        any_visual ? r->d_visual_batch_rows : nullptr,
                        any_visual ? r->d_row_visual_idx : nullptr,
                        r->d_x_embed, num_rows, H);
                    (void)kernels::launch_attn_res_init_l0(
                        r->d_x_embed, ly.d_input_ln, r->d_running_p, r->d_res_bank,
                        r->d_h_in, nullptr, nullptr, num_rows, H, NB, cfg.rms_norm_eps, false, cstream);
                } else {
                    bf16_t* tap_dst =
                        (prev_tap >= 0 && static_cast<uint32_t>(prev_tap) < cfg.dspark_num_taps)
                            ? (r->d_dspark_planar + static_cast<size_t>(prev_tap) * num_rows * H)
                            : (record_layer_probes ? r->d_mix_scratch : nullptr);
                    (void)kernels::launch_attn_res_fused_aggregate(
                        r->d_sublayer_out, r->d_running_p, r->d_res_bank,
                        cur_nvb, snap_after,
                        ly.d_self_res_norm, ly.d_self_res_proj, ly.d_input_ln,
                        tap_dst, r->d_h_in, nullptr, nullptr, nullptr,
                        num_rows, H, NB, cfg.rms_norm_eps, false, cstream);
                }

                if (ly.mla_front_fused) {
                    const uint32_t n_tot = Rq_loc + Didx + Hidx + O_loc + ((owned_slot >= 0) ? Kva : 0u);
                    (void)kernels::launch_gemm_bf16_sm121_f32(
                        r->d_h_in, ly.d_mla_q_a_proj, r->d_proj_f32_scratch,
                        num_rows, n_tot, H, cstream);
                    FusedSplit6Desc sp{};
                    sp.num_outs   = (owned_slot >= 0) ? 5u : 4u;
                    sp.total_cols = n_tot;
                    sp.dst[0] = tx_bf16;         sp.cols[0] = Rq_loc; sp.col_offs[0] = 0u;
                    sp.dst[1] = r->d_dsa_k_raw;  sp.cols[1] = Didx;   sp.col_offs[1] = Rq_loc;
                    sp.dst[2] = r->d_dsa_w_full; sp.cols[2] = Hidx;   sp.col_offs[2] = Rq_loc + Didx;
                    sp.dst[3] = r->d_g_out;      sp.cols[3] = O_loc;  sp.col_offs[3] = Rq_loc + Didx + Hidx;
                    if (owned_slot >= 0) {
                        sp.dst[4] = r->d_mla_kva;
                        sp.cols[4] = Kva;
                        sp.col_offs[4] = Rq_loc + Didx + Hidx + O_loc;
                    }
                    const dim3 sgrid((n_tot + 255u) / 256u, num_rows, 1u);
                    S16_LAUNCH_KERNEL(
                        s16_split_fused_f32_outputs_kernel, sgrid, 256u, 0u, cstream,
                        r->d_proj_f32_scratch, sp, num_rows);
                } else {
                    (void)kernels::launch_dense_gemm_bf16_or_mxfp8_wormhole(r->d_h_in, nullptr, nullptr, ly.d_mla_q_a_proj, nullptr, nullptr, tx_bf16, num_rows, Rq_loc, H, false, nullptr, nullptr, 0ULL, cstream);
                    (void)kernels::launch_dense_gemm_bf16_or_mxfp8_wormhole(r->d_h_in, nullptr, nullptr, ly.d_dsa_wk, nullptr, nullptr, r->d_dsa_k_raw, num_rows, Didx, H, false, nullptr, nullptr, 0ULL, cstream);
                    (void)kernels::launch_dense_gemm_bf16_or_mxfp8_wormhole(r->d_h_in, nullptr, nullptr, ly.d_attn_g_proj, nullptr, nullptr, r->d_g_out, num_rows, O_loc, H, false, nullptr, nullptr, 0ULL, cstream);
                    if (owned_slot >= 0) {
                        (void)kernels::launch_dense_gemm_bf16_or_mxfp8_wormhole(r->d_h_in, nullptr, nullptr, ly.d_mla_kv_a_proj, nullptr, nullptr, r->d_mla_kva, num_rows, Kva, H, false, nullptr, nullptr, 0ULL, cstream);
                    }
                    if (ly.d_dsa_w_proj_all != nullptr) {
                        (void)kernels::launch_dense_gemm_bf16_or_mxfp8_wormhole(r->d_h_in, nullptr, nullptr, ly.d_dsa_w_proj_all, nullptr, nullptr, r->d_dsa_w_full, num_rows, Hidx, H, false, nullptr, nullptr, 0ULL, cstream);
                    } else if (has_any_long_dsa) {
                        (void)kernels::launch_dense_gemm_bf16_or_mxfp8_wormhole(r->d_h_in, nullptr, nullptr, ly.d_dsa_w_proj_loc, nullptr, nullptr, r->d_dsa_w_full, num_rows, Hidx_loc, H, false, nullptr, nullptr, 0ULL, cstream);
                    }
                }
            });

            if (l == 0u) nvb = 1u;
            else if (snap_after) ++nvb;

            if (record_layer_probes) {
                out_result.probe_attnres_nvb[l] = nvb;
                const bf16_t* mix_src =
                    (l == 0u) ? r->d_x_embed
                              : ((prev_tap >= 0 && static_cast<uint32_t>(prev_tap) < cfg.dspark_num_taps)
                                     ? (r->d_dspark_planar + static_cast<size_t>(prev_tap) * num_rows * H)
                                     : r->d_mix_scratch);
                record_bf16_probe(mix_src, static_cast<size_t>(num_rows) * H, out_result.probe_attnres_mix[l]);
            }

            /* `PAIR_AG16` on `q_a_proj` (`[num_rows, Rq_loc]` BF16) */
            sync_and_ag16_bytes(tx_bf16, static_cast<size_t>(num_rows) * Rq_loc * sizeof(bf16_t), rx_bf16);

            DsaIndexKTokenEntry* dsa_layer_pool =
                r->d_dsa_kv_pool + static_cast<size_t>(mo) * r->max_kv_pages * kKvPageTokens;
            MlaFp8TokenEntry* mla_layer_pool =
                (owned_slot >= 0)
                    ? (r->d_mla_kv_pool + static_cast<size_t>(owned_slot) * r->max_kv_pages * kKvPageTokens)
                    : nullptr;

            exec_gpu_segment([&]() {
                if (W > 1u) {
                    const dim3 tgrid((Rq + 255u) / 256u, num_rows, 1u);
                    S16_LAUNCH_KERNEL(
                        s16_transpose_ag16_bf16_kernel, tgrid, 256u, 0u, cstream,
                        rx_bf16, r->d_cq_raw, W, num_rows, Rq_loc);
                } else {
                    (void)rt::memcpy_d2d_async(r->d_cq_raw, rx_bf16, static_cast<size_t>(num_rows) * Rq * sizeof(bf16_t), cstream);
                }

                S16_LAUNCH_KERNEL(
                    s16_rmsnorm_bf16_rows_kernel, num_rows, 256u, 0u, cstream,
                    r->d_cq_raw, ly.d_mla_q_a_ln, r->d_cq_norm, num_rows, Rq, cfg.rms_norm_eps);

                if (ly.mla_qb_wqb_fused && has_any_long_dsa) {
                    const uint32_t n_tot = H_loc * D_qk + Hidx_loc * Didx;
                    (void)kernels::launch_gemm_bf16_sm121_f32(
                        r->d_cq_norm, ly.d_mla_q_b_proj, r->d_proj_f32_scratch,
                        num_rows, n_tot, Rq, cstream);
                    FusedSplit6Desc sp{};
                    sp.num_outs   = 2u;
                    sp.total_cols = n_tot;
                    sp.dst[0] = r->d_mla_qb;    sp.cols[0] = H_loc * D_qk;    sp.col_offs[0] = 0u;
                    sp.dst[1] = r->d_dsa_q_loc; sp.cols[1] = Hidx_loc * Didx; sp.col_offs[1] = H_loc * D_qk;
                    const dim3 sgrid((n_tot + 255u) / 256u, num_rows, 1u);
                    S16_LAUNCH_KERNEL(
                        s16_split_fused_f32_outputs_kernel, sgrid, 256u, 0u, cstream,
                        r->d_proj_f32_scratch, sp, num_rows);
                } else {
                    (void)kernels::launch_dense_gemm_bf16_or_mxfp8_wormhole(
                        r->d_cq_norm, nullptr, nullptr, ly.d_mla_q_b_proj, nullptr, nullptr,
                        r->d_mla_qb, num_rows, H_loc * D_qk, Rq, false, nullptr, nullptr, 0ULL, cstream);
                    if (has_any_long_dsa) {
                        (void)kernels::launch_dense_gemm_bf16_or_mxfp8_wormhole(
                            r->d_cq_norm, nullptr, nullptr, ly.d_dsa_wq_b, nullptr, nullptr,
                            r->d_dsa_q_loc, num_rows, Hidx_loc * Didx, Rq, false, nullptr, nullptr, 0ULL, cstream);
                    }
                }

                /* Write replicated 132B FP8 `DsaIndexKTokenEntry` on ALL ranks (pass total_kv_len=0 to skip scan here!) */
                (void)kernels::launch_dsa_indexer_strict_nope(
                    r->d_dsa_q_loc, r->d_dsa_k_raw, r->d_dsa_w_full,
                    ly.d_dsa_k_gamma, ly.d_dsa_k_beta,
                    dsa_layer_pool, r->d_write_kv_slots, nullptr, nullptr,
                    nullptr, r->d_logical_topk,
                    num_rows, 0u, Hidx, Didx, cfg.dsa_index_topk, cfg.dsa_layernorm_eps, cstream);

                /* Owner rank writes 656B `MlaFp8TokenEntry` into local `OwnerCache` page pool */
                if (owned_slot >= 0) {
                    S16_LAUNCH_KERNEL(
                        s16_mla_kv_rmsnorm_pack_656b_local_kernel, num_rows, 256u, 0u, cstream,
                        r->d_mla_kva, ly.d_mla_kv_a_ln, mla_layer_pool, r->d_write_kv_slots,
                        num_rows, Rkv, D_pe, cfg.rms_norm_eps);
                }
            });

            /* Long-context (`vis_len > dsa_index_topk`, `> 2048`) Strict-NoPE `m16n8k32` Tensor-Core DSA Top-K */
            if (has_any_long_dsa) {
                if (W > 1u) {
                    (void)rt::memcpy_d2d_async(
                        tx_bf16, r->d_dsa_q_loc,
                        static_cast<size_t>(num_rows) * Hidx_loc * Didx * sizeof(bf16_t), cstream);
                    sync_and_ag16_bytes(
                        tx_bf16, static_cast<size_t>(num_rows) * Hidx_loc * Didx * sizeof(bf16_t), rx_bf16);
                    const dim3 tgrid((Hidx * Didx + 255u) / 256u, num_rows, 1u);
                    S16_LAUNCH_KERNEL(
                        s16_transpose_ag16_bf16_kernel, tgrid, 256u, 0u, cstream,
                        rx_bf16, r->d_dsa_q_full, W, num_rows, Hidx_loc * Didx);

                    if (ly.d_dsa_w_proj_all == nullptr) {
                        (void)rt::memcpy_d2d_async(
                            tx_bf16, r->d_dsa_w_full,
                            static_cast<size_t>(num_rows) * Hidx_loc * sizeof(bf16_t), cstream);
                        sync_and_ag16_bytes(
                            tx_bf16, static_cast<size_t>(num_rows) * Hidx_loc * sizeof(bf16_t), rx_bf16);
                        const dim3 twgrid((Hidx + 255u) / 256u, num_rows, 1u);
                        S16_LAUNCH_KERNEL(
                            s16_transpose_ag16_bf16_kernel, twgrid, 256u, 0u, cstream,
                            rx_bf16, r->d_dsa_w_full, W, num_rows, Hidx_loc);
                    }
                } else {
                    (void)rt::memcpy_d2d_async(
                        r->d_dsa_q_full, r->d_dsa_q_loc,
                        static_cast<size_t>(num_rows) * Hidx * Didx * sizeof(bf16_t), cstream);
                }

                float* d_scores = static_cast<float*>(r->dsa_score_slab.data());
                for (uint32_t q = 0u; q < num_rows; ++q) {
                    if (host_need_long_dsa[q] == 0u) continue;
                    const uint32_t sl = static_cast<uint32_t>(rows[q].slot);
                    const uint32_t total_kv_len = static_cast<uint32_t>(rows[q].pos + 1);
                    const uint32_t* d_pt = r->d_slot_page_tables + static_cast<size_t>(sl) * r->max_pages_per_slot;

                    (void)kernels::launch_dsa_indexer_strict_nope(
                        r->d_dsa_q_full + static_cast<size_t>(q) * Hidx * Didx,
                        nullptr,
                        r->d_dsa_w_full + static_cast<size_t>(q) * Hidx,
                        ly.d_dsa_k_gamma, ly.d_dsa_k_beta,
                        dsa_layer_pool, nullptr, d_pt, nullptr,
                        d_scores,
                        r->d_logical_topk + static_cast<size_t>(q) * cfg.dsa_index_topk,
                        1u, total_kv_len, Hidx, Didx, cfg.dsa_index_topk, cfg.dsa_layernorm_eps, cstream);

                    /* If branching tree node (`parent_row >= 0`), mask non-ancestor tree positions & re-select */
                    if (!is_contiguous_prefill && rows[q].parent_row >= 0) {
                        const uint32_t base_len = r->host_slot_seq_lens[sl];
                        if (total_kv_len > base_len) {
                            S16_LAUNCH_KERNEL(
                                s16_mask_tree_dsa_scores_kernel, 1u, 128u, 0u, cstream,
                                r->d_row_meta, d_scores, q, base_len, total_kv_len);
                            S16_LAUNCH_KERNEL(
                                s16_select_masked_dsa_topk_kernel, 1u, 256u, 0u, cstream,
                                d_scores,
                                r->d_logical_topk + static_cast<size_t>(q) * cfg.dsa_index_topk,
                                total_kv_len,
                                cfg.dsa_index_topk);
                        }
                    }

                    S16_LAUNCH_KERNEL(
                        s16_remap_logical_topk_to_phys_kernel, 1u, 256u, 0u, cstream,
                        r->d_logical_topk + static_cast<size_t>(q) * cfg.dsa_index_topk,
                        d_pt,
                        r->d_phys_topk + static_cast<size_t>(q) * cfg.dsa_index_topk,
                        1u, cfg.dsa_index_topk);
                }
            }

            /* Matrix-absorbed `q_abs_local = [q_nope * W_kc | q_pe]` -> 1-hop OwnerCache Gather/Scatter */
            const size_t q_abs_elems = static_cast<size_t>(num_rows) * H_loc * Kva;
            const size_t ctx_elems   = static_cast<size_t>(num_rows) * H_loc * Rkv;

            exec_gpu_segment([&]() {
                const dim3 abs_grid(H_loc, num_rows, 1u);
                S16_LAUNCH_KERNEL(
                    s16_mla_absorb_local_queries_f32_kernel, abs_grid, 128u, 0u, cstream,
                    r->d_mla_qb, ly.d_w_kc, tx_f32,
                    num_rows, H_loc, D_nope, D_pe, Rkv);
            });

            if (r->fabric && W == 16u) {
                (void)rt::stream_sync(cstream);
                const auto t0 = std::chrono::steady_clock::now();
                r->fabric->owner_cache_gather_queries(
                    inout_rdma_seq++, mo, tx_f32, q_abs_elems * sizeof(float), rx_f32);
                const auto t1 = std::chrono::steady_clock::now();
                rdma_us_accum += std::chrono::duration<double, std::micro>(t1 - t0).count();

                if (owned_slot >= 0) {
                    exec_gpu_segment([&]() {
                        const dim3 sk_grid(kernels::kMlaSplitK, 8u * H_loc, num_rows);
                        S16_LAUNCH_KERNEL(
                            s16_owner_sparse_mla_splitk8_kernel, sk_grid, 256u, 0u, cstream,
                            rx_f32, mla_layer_pool, r->d_phys_topk, r->d_mla_splitk_scratch,
                            8u, num_rows, H_loc, Rkv, D_nope, D_pe, cfg.dsa_index_topk);
                        S16_LAUNCH_KERNEL(
                            s16_owner_sparse_mla_lse_merge_kernel,
                            8u * num_rows * H_loc, 128u, 0u, cstream,
                            r->d_mla_splitk_scratch, tx_f32, 8u * num_rows * H_loc, Rkv);
                    });
                }

                (void)rt::stream_sync(cstream);
                const auto t2 = std::chrono::steady_clock::now();
                r->fabric->owner_cache_scatter_outputs(
                    inout_rdma_seq++, mo, tx_f32, ctx_elems * sizeof(float), rx_f32);
                const auto t3 = std::chrono::steady_clock::now();
                rdma_us_accum += std::chrono::duration<double, std::micro>(t3 - t2).count();
            } else {
                exec_gpu_segment([&]() {
                    const dim3 sk_grid(kernels::kMlaSplitK, H_loc, num_rows);
                    S16_LAUNCH_KERNEL(
                        s16_owner_sparse_mla_splitk8_kernel, sk_grid, 256u, 0u, cstream,
                        tx_f32, mla_layer_pool, r->d_phys_topk, r->d_mla_splitk_scratch,
                        1u, num_rows, H_loc, Rkv, D_nope, D_pe, cfg.dsa_index_topk);
                    S16_LAUNCH_KERNEL(
                        s16_owner_sparse_mla_lse_merge_kernel,
                        num_rows * H_loc, 128u, 0u, cstream,
                        r->d_mla_splitk_scratch, rx_f32, num_rows * H_loc, Rkv);
                });
            }

            exec_gpu_segment([&]() {
                const dim3 up_grid(H_loc, num_rows, 1u);
                S16_LAUNCH_KERNEL(
                    s16_mla_local_v_upproj_gate_kernel, up_grid, 128u, 0u, cstream,
                    rx_f32, ly.d_w_vc, r->d_g_out, r->d_attn_gated_bf16,
                    num_rows, H_loc, Rkv, D_v);

                (void)kernels::launch_gemm_bf16_sm121_f32(
                    r->d_attn_gated_bf16, ly.d_attn_o_proj, tx_f32,
                    num_rows, H, O_loc, cstream);
            });

            sync_and_ar16_f32(tx_f32, rx_f32, static_cast<size_t>(num_rows) * H);

            exec_gpu_segment([&]() {
                const size_t ne = static_cast<size_t>(num_rows) * H;
                S16_LAUNCH_KERNEL(
                    s16_cast_f32_to_bf16_kernel,
                    static_cast<uint32_t>((ne + 255u) / 256u), 256u, 0u, cstream,
                    rx_f32, r->d_sublayer_out, ne);
            });
        }

        if (record_layer_probes) {
            record_bf16_probe(r->d_sublayer_out, static_cast<size_t>(num_rows) * H, out_result.probe_attn_out[l]);
        }

        /* 2C. Pre-FFN AttnResidual + L0 Dense SiTU MLP vs L1..92 Latent MXFP4 MoE */
        const uint32_t ffn_nvb = nvb;

        if (cfg.is_dense_mlp_layer(l)) {
            const uint32_t I_loc = cfg.intermediate_size / W;
            exec_gpu_segment([&]() {
                (void)kernels::launch_attn_res_fused_aggregate(
                    r->d_sublayer_out, r->d_running_p, r->d_res_bank,
                    ffn_nvb, false,
                    ly.d_mlp_res_norm, ly.d_mlp_res_proj, ly.d_post_attn_ln,
                    nullptr, r->d_h_in, nullptr, nullptr, nullptr,
                    num_rows, H, NB, cfg.rms_norm_eps, false, cstream);

                if (ly.dense_gu_fused) {
                    (void)kernels::launch_dense_gemm_bf16_or_mxfp8_wormhole(
                        r->d_h_in, nullptr, nullptr, ly.d_dense_gate, nullptr, nullptr,
                        r->d_ffn_gu_bf16, num_rows, 2u * I_loc, H, false, nullptr, nullptr, 0ULL, cstream);
                    const dim3 sgrid((I_loc + 255u) / 256u, num_rows, 1u);
                    S16_LAUNCH_KERNEL(
                        s16_situ_and_mul_bf16_kernel, sgrid, 256u, 0u, cstream,
                        r->d_ffn_gu_bf16, r->d_ffn_gu_bf16 + I_loc, r->d_ffn_act_bf16,
                        num_rows, I_loc, 2u * I_loc, cfg.situ_beta, cfg.situ_linear_beta);
                } else {
                    bf16_t* g_buf = r->d_ffn_gu_bf16;
                    bf16_t* u_buf = r->d_ffn_gu_bf16 + static_cast<size_t>(num_rows) * I_loc;
                    (void)kernels::launch_dense_gemm_bf16_or_mxfp8_wormhole(r->d_h_in, nullptr, nullptr, ly.d_dense_gate, nullptr, nullptr, g_buf, num_rows, I_loc, H, false, nullptr, nullptr, 0ULL, cstream);
                    (void)kernels::launch_dense_gemm_bf16_or_mxfp8_wormhole(r->d_h_in, nullptr, nullptr, ly.d_dense_up, nullptr, nullptr, u_buf, num_rows, I_loc, H, false, nullptr, nullptr, 0ULL, cstream);
                    const dim3 sgrid((I_loc + 255u) / 256u, num_rows, 1u);
                    S16_LAUNCH_KERNEL(
                        s16_situ_and_mul_bf16_kernel, sgrid, 256u, 0u, cstream,
                        g_buf, u_buf, r->d_ffn_act_bf16,
                        num_rows, I_loc, I_loc, cfg.situ_beta, cfg.situ_linear_beta);
                }

                (void)kernels::launch_gemm_bf16_sm121_f32(
                    r->d_ffn_act_bf16, ly.d_dense_down, tx_f32,
                    num_rows, H, I_loc, cstream);
            });

            sync_and_ar16_f32(tx_f32, rx_f32, static_cast<size_t>(num_rows) * H);

            exec_gpu_segment([&]() {
                const size_t ne = static_cast<size_t>(num_rows) * H;
                S16_LAUNCH_KERNEL(
                    s16_cast_f32_to_bf16_kernel,
                    static_cast<uint32_t>((ne + 255u) / 256u), 256u, 0u, cstream,
                    rx_f32, r->d_sublayer_out, ne);
            });
        } else {
            /* Latent `3584`-D MXFP4 MoE (`EP=8 x MoE-TP=2` AND `EP=16`, plus `SP=16 + EP=16` prefill!) */
            const uint32_t E        = cfg.num_experts;
            const uint32_t H_lat    = cfg.routed_expert_hidden_size;
            const uint32_t Hlat_loc = H_lat / W;
            const uint32_t Hlat_off = R * Hlat_loc;
            const uint32_t Ish_loc  = cfg.shared_intermediate_size / W;
            const uint32_t TopK_moe = cfg.num_experts_per_token;
            const uint32_t I_exp_loc= cfg.moe_intermediate_size / r->init_cfg.moe_tp_size;

            const bool use_sp16_ep16 =
                sp16_ep16_prefill_mode && (r->fabric != nullptr) && (W > 1u) &&
                (r->init_cfg.ep_size == W) && (r->init_cfg.moe_tp_size == 1u) &&
                ((num_rows % W) == 0u);

            const bool fuse_down_and_gate = ly.moe_down_gate_fused && !use_sp16_ep16 && (num_rows <= 16u);

            exec_gpu_segment([&]() {
                (void)kernels::launch_attn_res_fused_aggregate(
                    r->d_sublayer_out, r->d_running_p, r->d_res_bank,
                    ffn_nvb, false,
                    ly.d_mlp_res_norm, ly.d_mlp_res_proj, ly.d_post_attn_ln,
                    nullptr, r->d_h_in, nullptr, nullptr, nullptr,
                    num_rows, H, NB, cfg.rms_norm_eps, false, cstream);

                if (fuse_down_and_gate) {
                    const uint32_t n_tot = Hlat_loc + E;
                    (void)kernels::launch_gemm_bf16_sm121_f32(
                        r->d_h_in, ly.d_moe_routed_down, r->d_proj_f32_scratch,
                        num_rows, n_tot, H, cstream);
                    FusedSplit6Desc sp{};
                    sp.num_outs      = 2u;
                    sp.total_cols    = n_tot;
                    sp.dst[0]        = tx_bf16;
                    sp.cols[0]       = Hlat_loc;
                    sp.col_offs[0]   = 0u;
                    sp.dst_is_f32[0] = 0u;
                    sp.dst[1]        = r->d_router_logits_f32;
                    sp.cols[1]       = E;
                    sp.col_offs[1]   = Hlat_loc;
                    sp.dst_is_f32[1] = 1u;
                    const dim3 sgrid((n_tot + 255u) / 256u, num_rows, 1u);
                    S16_LAUNCH_KERNEL(
                        s16_split_fused_f32_outputs_kernel, sgrid, 256u, 0u, cstream,
                        r->d_proj_f32_scratch, sp, num_rows);
                } else {
                    (void)kernels::launch_dense_gemm_bf16_or_mxfp8_wormhole(
                        r->d_h_in, nullptr, nullptr, ly.d_moe_routed_down, nullptr, nullptr,
                        tx_bf16, num_rows, Hlat_loc, H, false, nullptr, nullptr, 0ULL, cstream);
                }
            });

            /* When not inside segmented capture, fork `shared_stream` BEFORE `PAIR_AG16` so
             * `shared_experts` overlaps BOTH `PAIR_AG16(z_in)` AND `LPT144 + AR16(latent_3584)`! */
            auto launch_shared_experts = [&](cudaStream_t target_st, float* out_sh_f32) {
                if (ly.moe_sh_gu_fused) {
                    (void)kernels::launch_dense_gemm_bf16_or_mxfp8_wormhole(
                        r->d_h_in, nullptr, nullptr, ly.d_moe_sh_gate, nullptr, nullptr,
                        r->d_ffn_gu_bf16, num_rows, 2u * Ish_loc, H, false, nullptr, nullptr, 0ULL, target_st);
                    const dim3 sgrid((Ish_loc + 255u) / 256u, num_rows, 1u);
                    S16_LAUNCH_KERNEL(
                        s16_situ_and_mul_bf16_kernel, sgrid, 256u, 0u, target_st,
                        r->d_ffn_gu_bf16, r->d_ffn_gu_bf16 + Ish_loc, r->d_ffn_act_bf16,
                        num_rows, Ish_loc, 2u * Ish_loc, cfg.situ_beta, cfg.situ_linear_beta);
                } else {
                    bf16_t* g_buf = r->d_ffn_gu_bf16;
                    bf16_t* u_buf = r->d_ffn_gu_bf16 + static_cast<size_t>(num_rows) * Ish_loc;
                    (void)kernels::launch_dense_gemm_bf16_or_mxfp8_wormhole(r->d_h_in, nullptr, nullptr, ly.d_moe_sh_gate, nullptr, nullptr, g_buf, num_rows, Ish_loc, H, false, nullptr, nullptr, 0ULL, target_st);
                    (void)kernels::launch_dense_gemm_bf16_or_mxfp8_wormhole(r->d_h_in, nullptr, nullptr, ly.d_moe_sh_up, nullptr, nullptr, u_buf, num_rows, Ish_loc, H, false, nullptr, nullptr, 0ULL, target_st);
                    const dim3 sgrid((Ish_loc + 255u) / 256u, num_rows, 1u);
                    S16_LAUNCH_KERNEL(
                        s16_situ_and_mul_bf16_kernel, sgrid, 256u, 0u, target_st,
                        g_buf, u_buf, r->d_ffn_act_bf16,
                        num_rows, Ish_loc, Ish_loc, cfg.situ_beta, cfg.situ_linear_beta);
                }
                (void)kernels::launch_gemm_bf16_sm121_f32(
                    r->d_ffn_act_bf16, ly.d_moe_sh_down, out_sh_f32,
                    num_rows, H, Ish_loc, target_st);
            };

            if (!seg_graph_active) {
                (void)r->streams.fork_shared_stream();
                launch_shared_experts(sstream, r->d_shared_out_f32);
            }

            /* `PAIR_AG16` on `routed_expert_down_proj` `[num_rows, H_lat / W]` -> `[num_rows, 3584]` */
            sync_and_ag16_bytes(tx_bf16, static_cast<size_t>(num_rows) * Hlat_loc * sizeof(bf16_t), rx_bf16);

            if (use_sp16_ep16) {
                /* `SP=16 + EP=16` Sequence-Parallel AllToAll Prefill Path (268x less switch RDMA!) */
                const uint32_t M_loc = num_rows / W;
                const dim3 tgrid((H_lat + 255u) / 256u, num_rows, 1u);
                S16_LAUNCH_KERNEL(
                    s16_transpose_ag16_bf16_kernel, tgrid, 256u, 0u, cstream,
                    rx_bf16, r->d_zin_all, W, num_rows, Hlat_loc);

                const bf16_t* d_h_loc   = r->d_h_in + static_cast<size_t>(R) * M_loc * H;
                const bf16_t* d_zin_loc = r->d_zin_all + static_cast<size_t>(R) * M_loc * H_lat;

                (void)kernels::launch_moe_router_topk16_lpt_csr(
                    d_h_loc, ly.d_moe_gate_w, ly.d_moe_corr_bias,
                    r->d_topk_ids, r->d_topk_weights,
                    r->d_exp_offsets, r->d_exp_rows, r->d_exp_kslots, r->d_exp_rweights,
                    r->d_lpt_active_exps, r->d_num_active_exps,
                    M_loc, H, E, TopK_moe,
                    ly.local_expert_begin, ly.local_expert_count, cfg.routed_scaling_factor, cstream);

                const uint32_t kb_lat = H_lat >> 5u;
                const dim3 qgrid((kb_lat + 7u) / 8u, M_loc, 1u);
                S16_LAUNCH_KERNEL(
                    s16_quantize_bf16_to_mxfp8_rm_kernel, qgrid, 256u, 0u, cstream,
                    d_zin_loc, r->d_zin_fp8, r->d_zin_scales_rm, M_loc, H_lat);

                std::vector<uint16_t> h_ids(static_cast<size_t>(M_loc) * TopK_moe);
                std::vector<float>    h_wts(static_cast<size_t>(M_loc) * TopK_moe);
                std::vector<uint8_t>  h_fp8(static_cast<size_t>(M_loc) * H_lat);
                std::vector<uint8_t>  h_scs(static_cast<size_t>(M_loc) * kb_lat);
                (void)rt::memcpy_d2h_async(h_ids.data(), r->d_topk_ids, h_ids.size() * sizeof(uint16_t), cstream);
                (void)rt::memcpy_d2h_async(h_wts.data(), r->d_topk_weights, h_wts.size() * sizeof(float), cstream);
                (void)rt::memcpy_d2h_async(h_fp8.data(), r->d_zin_fp8, h_fp8.size(), cstream);
                (void)rt::memcpy_d2h_async(h_scs.data(), r->d_zin_scales_rm, h_scs.size(), cstream);
                (void)rt::stream_sync(cstream);

                const size_t route_bytes = H_lat + kb_lat;
                const size_t num_send    = static_cast<size_t>(M_loc) * TopK_moe;
                std::vector<Ep16DispatchTokenHeader> send_hdrs(num_send);
                std::vector<uint8_t> send_pay(num_send * route_bytes);
                for (uint32_t t = 0u; t < M_loc; ++t) {
                    for (uint32_t k = 0u; k < TopK_moe; ++k) {
                        const size_t idx = static_cast<size_t>(t) * TopK_moe + k;
                        send_hdrs[idx].src_rank      = R;
                        send_hdrs[idx].src_token_idx = t;
                        send_hdrs[idx].dst_expert_id = h_ids[idx];
                        send_hdrs[idx].topk_slot     = static_cast<uint16_t>(k);
                        send_hdrs[idx].router_weight = h_wts[idx];
                        std::memcpy(send_pay.data() + idx * route_bytes, h_fp8.data() + static_cast<size_t>(t) * H_lat, H_lat);
                        std::memcpy(send_pay.data() + idx * route_bytes + H_lat, h_scs.data() + static_cast<size_t>(t) * kb_lat, kb_lat);
                    }
                }

                const size_t max_recv = static_cast<size_t>(num_rows) * TopK_moe;
                std::vector<Ep16DispatchTokenHeader> recv_hdrs(max_recv);
                std::vector<uint8_t> recv_pay(max_recv * route_bytes);
                size_t num_recv = 0u;
                const auto td0 = std::chrono::steady_clock::now();
                r->fabric->ep16_dispatch_mxfp8(
                    inout_rdma_seq++, send_hdrs.data(), send_pay.data(), num_send, route_bytes,
                    recv_hdrs.data(), recv_pay.data(), max_recv, num_recv);
                const auto td1 = std::chrono::steady_clock::now();
                rdma_us_accum += std::chrono::duration<double, std::micro>(td1 - td0).count();

                std::vector<Ep16CombineTokenHeader> comb_hdrs(num_recv);
                std::vector<bf16_t> comb_outs(num_recv * H_lat);

                if (num_recv > 0u) {
                    /* Ensure workspace handles `num_recv` dispatched expert-token rows on GPU! */
                    DeviceWeightSlabAllocator sp_slab;
                    const size_t sp_bytes =
                        align_up_sz(num_recv * H_lat) +
                        align_up_sz(num_recv * kb_lat) +
                        align_up_sz(num_recv * I_exp_loc) +
                        align_up_sz(num_recv * (I_exp_loc / 32u)) +
                        align_up_sz(num_recv * H_lat * sizeof(bf16_t)) +
                        align_up_sz(num_recv * H_lat * sizeof(float)) +
                        align_up_sz((ly.local_expert_count + 1u) * sizeof(int32_t)) +
                        align_up_sz(num_recv * sizeof(int32_t)) * 2u +
                        align_up_sz(num_recv * sizeof(float)) +
                        align_up_sz(ly.local_expert_count * sizeof(uint16_t)) + 512u;
                    if (!sp_slab.allocate(sp_bytes, r->device_ordinal, r->uma_floor)) return false;
                    SlabSubAllocator ssub;
                    ssub.reset(sp_slab.data(), sp_slab.size());

                    auto* d_rfp8  = ssub.alloc<fp8_e4m3_t>(num_recv * H_lat);
                    auto* d_rscs  = ssub.alloc<ue8m0_t>(num_recv * kb_lat);
                    auto* d_ifp8  = ssub.alloc<fp8_e4m3_t>(num_recv * I_exp_loc);
                    auto* d_iscs  = ssub.alloc<ue8m0_t>(num_recv * (I_exp_loc / 32u));
                    auto* d_pout  = ssub.alloc<bf16_t>(num_recv * H_lat);
                    auto* d_spout = ssub.alloc<float>(num_recv * H_lat);
                    auto* d_eoff  = ssub.alloc<int32_t>(ly.local_expert_count + 1u);
                    auto* d_erow  = ssub.alloc<int32_t>(num_recv);
                    auto* d_eksl  = ssub.alloc<int32_t>(num_recv);
                    auto* d_erwt  = ssub.alloc<float>(num_recv);
                    auto* d_elpt  = ssub.alloc<uint16_t>(ly.local_expert_count);
                    auto* d_enac  = ssub.alloc<uint32_t>(2u);

                    std::vector<uint8_t> r_fp8(num_recv * H_lat);
                    std::vector<uint8_t> r_scs(num_recv * kb_lat);
                    std::vector<uint32_t> e_cnt(ly.local_expert_count, 0u);
                    for (size_t ri = 0u; ri < num_recv; ++ri) {
                        std::memcpy(r_fp8.data() + ri * H_lat, recv_pay.data() + ri * route_bytes, H_lat);
                        std::memcpy(r_scs.data() + ri * kb_lat, recv_pay.data() + ri * route_bytes + H_lat, kb_lat);
                        const uint32_t le = recv_hdrs[ri].dst_expert_id - ly.local_expert_begin;
                        if (le < ly.local_expert_count) ++e_cnt[le];

                        comb_hdrs[ri].dst_rank      = recv_hdrs[ri].src_rank;
                        comb_hdrs[ri].dst_token_idx = recv_hdrs[ri].src_token_idx;
                        comb_hdrs[ri].src_expert_id = recv_hdrs[ri].dst_expert_id;
                        comb_hdrs[ri].topk_slot     = recv_hdrs[ri].topk_slot;
                        comb_hdrs[ri].router_weight = recv_hdrs[ri].router_weight;
                    }

                    std::vector<int32_t> h_off(ly.local_expert_count + 1u, 0);
                    std::vector<int32_t> h_cur(ly.local_expert_count, 0);
                    for (uint32_t le = 0u; le < ly.local_expert_count; ++le) {
                        h_off[le + 1u] = h_off[le] + static_cast<int32_t>(e_cnt[le]);
                        h_cur[le]      = h_off[le];
                    }
                    std::vector<int32_t> h_row(num_recv), h_ksl(num_recv, 0);
                    std::vector<float>   h_rwt(num_recv, 1.0f); /* unit weight; combine applies router_weight! */
                    for (size_t ri = 0u; ri < num_recv; ++ri) {
                        const uint32_t le = recv_hdrs[ri].dst_expert_id - ly.local_expert_begin;
                        const int32_t pos = h_cur[le]++;
                        h_row[static_cast<size_t>(pos)] = static_cast<int32_t>(ri);
                    }
                    std::vector<uint16_t> h_lpt;
                    const auto plan = kernels::plan_moe_lpt_schedule(
                        e_cnt.data(), ly.local_expert_count, I_exp_loc, H_lat, &h_lpt);
                    const uint32_t n_act = plan.num_active_experts;

                    (void)rt::memcpy_h2d_async(d_rfp8, r_fp8.data(), r_fp8.size(), cstream);
                    (void)rt::memcpy_h2d_async(d_rscs, r_scs.data(), r_scs.size(), cstream);
                    (void)rt::memcpy_h2d_async(d_eoff, h_off.data(), h_off.size() * sizeof(int32_t), cstream);
                    (void)rt::memcpy_h2d_async(d_erow, h_row.data(), h_row.size() * sizeof(int32_t), cstream);
                    (void)rt::memcpy_h2d_async(d_eksl, h_ksl.data(), h_ksl.size() * sizeof(int32_t), cstream);
                    (void)rt::memcpy_h2d_async(d_erwt, h_rwt.data(), h_rwt.size() * sizeof(float), cstream);
                    if (!h_lpt.empty()) {
                        (void)rt::memcpy_h2d_async(d_elpt, h_lpt.data(), h_lpt.size() * sizeof(uint16_t), cstream);
                    }
                    (void)rt::memcpy_h2d_async(d_enac, &n_act, sizeof(uint32_t), cstream);

                    /* Run 144-CTA LPT MXFP8 x MXFP4 W13 + SiTU + W2 across all dispatched tokens on GPU! */
                    (void)kernels::launch_moe_lpt144_mxfp8_mxfp4_grouped(
                        d_rfp8, d_rscs, d_eoff, d_erow, d_eksl, d_erwt, d_elpt, d_enac,
                        ly.d_w13_packed, ly.d_w13_sfatom, nullptr, nullptr,
                        ly.d_w2_packed, ly.d_w2_sfatom, nullptr, nullptr, nullptr,
                        d_ifp8, d_iscs, d_pout, r->d_moe_work_counters, d_spout,
                        static_cast<uint32_t>(num_recv), 1u, H_lat, I_exp_loc, cstream);

                    /* `d_spout` now holds `[num_recv, H_lat]` FP32 expert outputs (`top_k == 1` per recv slot)! */
                    S16_LAUNCH_KERNEL(
                        s16_cast_f32_to_bf16_kernel,
                        static_cast<uint32_t>((num_recv * H_lat + 255u) / 256u), 256u, 0u, cstream,
                        d_spout, d_pout, num_recv * H_lat);
                    (void)rt::memcpy_d2h_async(
                        comb_outs.data(), d_pout, comb_outs.size() * sizeof(bf16_t), cstream);
                    (void)rt::stream_sync(cstream);
                }

                const auto tc0 = std::chrono::steady_clock::now();
                r->fabric->ep16_combine_latent_f32(
                    inout_rdma_seq++, comb_hdrs.data(), comb_outs.data(), num_recv,
                    H_lat, rx_f32, M_loc);
                const auto tc1 = std::chrono::steady_clock::now();
                rdma_us_accum += std::chrono::duration<double, std::micro>(tc1 - tc0).count();

                /* Reduce 3584-D BEFORE `routed_expert_norm` -> `PAIR_AG16` `[W, M_loc, H_lat]` */
                (void)kernels::launch_moe_post_combine_rmsnorm3584(
                    rx_f32, ly.d_moe_routed_norm, tx_bf16, M_loc, H_lat, cfg.rms_norm_eps, cstream);
                sync_and_ag16_bytes(tx_bf16, static_cast<size_t>(M_loc) * H_lat * sizeof(bf16_t), rx_bf16);
                (void)rt::memcpy_d2d_async(
                    r->d_znorm_all, rx_bf16, static_cast<size_t>(num_rows) * H_lat * sizeof(bf16_t), cstream);
            } else {
                /* Replicated-Token Decode / Tree-Verify Path (`EP=8 x MoE-TP=2` AND `EP=16`) */
                exec_gpu_segment([&]() {
                    if (seg_graph_active) {
                        (void)r->streams.fork_shared_stream();
                        launch_shared_experts(sstream, r->d_shared_out_f32);
                    }

                    if (W > 1u) {
                        const dim3 tgrid((H_lat + 255u) / 256u, num_rows, 1u);
                        S16_LAUNCH_KERNEL(
                            s16_transpose_ag16_bf16_kernel, tgrid, 256u, 0u, cstream,
                            rx_bf16, r->d_zin_all, W, num_rows, Hlat_loc);
                    } else {
                        (void)rt::memcpy_d2d_async(
                            r->d_zin_all, rx_bf16, static_cast<size_t>(num_rows) * H_lat * sizeof(bf16_t), cstream);
                    }

                    const uint32_t kb_lat = H_lat >> 5u;
                    const dim3 qgrid((kb_lat + 7u) / 8u, num_rows, 1u);
                    S16_LAUNCH_KERNEL(
                        s16_quantize_bf16_to_mxfp8_rm_kernel, qgrid, 256u, 0u, cstream,
                        r->d_zin_all, r->d_zin_fp8, r->d_zin_scales_rm, num_rows, H_lat);

                    if (fuse_down_and_gate) {
                        S16_LAUNCH_KERNEL(
                            s16_moe_router_from_logits_csr_1cta_kernel, 1u, 256u, 0u, cstream,
                            r->d_router_logits_f32, ly.d_moe_corr_bias,
                            r->d_topk_ids, r->d_topk_weights,
                            r->d_exp_offsets, r->d_exp_rows, r->d_exp_kslots, r->d_exp_rweights,
                            r->d_lpt_active_exps, r->d_num_active_exps,
                            num_rows, E, TopK_moe,
                            ly.local_expert_begin, ly.local_expert_count,
                            cfg.routed_scaling_factor);
                    } else {
                        (void)kernels::launch_moe_router_topk16_lpt_csr(
                            r->d_h_in, ly.d_moe_gate_w, ly.d_moe_corr_bias,
                            r->d_topk_ids, r->d_topk_weights,
                            r->d_exp_offsets, r->d_exp_rows, r->d_exp_kslots, r->d_exp_rweights,
                            r->d_lpt_active_exps, r->d_num_active_exps,
                            num_rows, H, E, TopK_moe,
                            ly.local_expert_begin, ly.local_expert_count,
                            cfg.routed_scaling_factor, cstream);
                    }

                    (void)kernels::launch_moe_lpt144_mxfp8_mxfp4_grouped(
                        r->d_zin_fp8, r->d_zin_scales_rm,
                        r->d_exp_offsets, r->d_exp_rows, r->d_exp_kslots, r->d_exp_rweights,
                        r->d_lpt_active_exps, r->d_num_active_exps,
                        ly.d_w13_packed, ly.d_w13_sfatom, nullptr, nullptr,
                        ly.d_w2_packed, ly.d_w2_sfatom, nullptr, nullptr, nullptr,
                        r->d_moe_inter_fp8, r->d_moe_inter_scales,
                        r->d_moe_pair_out, r->d_moe_work_counters,
                        tx_f32,
                        num_rows, TopK_moe, H_lat, I_exp_loc, cstream);

                    if (seg_graph_active) {
                        /* Join forked shared_stream inside the captured segment before EndCapture! */
                        (void)r->streams.join_shared_stream();
                    }
                });

                /* CRITICAL INVARIANT: Reduce 3584-D latent partial sums across all 16 GPUs
                 * (summing BOTH MoE-TP=2 halves `{2g, 2g+1}` AND EP=8/16 groups) STRICTLY
                 * BEFORE `routed_expert_norm`! */
                sync_and_ar16_f32(tx_f32, rx_f32, static_cast<size_t>(num_rows) * H_lat);

                exec_gpu_segment([&]() {
                    (void)kernels::launch_moe_post_combine_rmsnorm3584(
                        rx_f32, ly.d_moe_routed_norm, r->d_znorm_all,
                        num_rows, H_lat, cfg.rms_norm_eps, cstream);
                });
            }

            /* `TP_COL` `routed_expert_up_proj` + join `shared_stream` + single fused `2 * M * H` `AR16`! */
            const size_t mh_elems = static_cast<size_t>(num_rows) * H;
            exec_gpu_segment([&]() {
                const dim3 sl_grid((Hlat_loc + 255u) / 256u, num_rows, 1u);
                S16_LAUNCH_KERNEL(
                    s16_slice_bf16_cols_kernel, sl_grid, 256u, 0u, cstream,
                    r->d_znorm_all, r->d_znorm_slice, num_rows, H_lat, Hlat_off, Hlat_loc);

                (void)kernels::launch_gemm_bf16_sm121_f32(
                    r->d_znorm_slice, ly.d_moe_routed_up, tx_f32,
                    num_rows, H, Hlat_loc, cstream);

                if (!seg_graph_active) {
                    (void)r->streams.join_shared_stream();
                }
                (void)rt::memcpy_d2d_async(
                    tx_f32 + mh_elems, r->d_shared_out_f32, mh_elems * sizeof(float), cstream);
            });

            sync_and_ar16_f32(tx_f32, rx_f32, 2u * mh_elems);

            exec_gpu_segment([&]() {
                S16_LAUNCH_KERNEL(
                    s16_add_routed_and_shared_f32_to_bf16_kernel,
                    static_cast<uint32_t>((mh_elems + 255u) / 256u), 256u, 0u, cstream,
                    rx_f32, rx_f32 + mh_elems, r->d_sublayer_out, mh_elems);
            });
        }

        if (record_layer_probes) {
            record_bf16_probe(r->d_sublayer_out, static_cast<size_t>(num_rows) * H, out_result.probe_ffn_out[l]);
        }
    }

    /* Update slot logical sequence length on contiguous prefill */
    if (is_contiguous_prefill) {
        const uint32_t sl      = static_cast<uint32_t>(first_slot);
        const uint32_t new_len = static_cast<uint32_t>(rows[num_rows - 1u].pos + 1);
        (void)vt_update_slot_seq_len(r, sl, new_len);
    }

    /* 3. Final Output AttnResidual + `model.norm` + Final DSpark Tap + Vocab-Sharded `lm_head` */
    const int32_t final_tap  = cfg.dspark_tap_index(cfg.num_hidden_layers - 1u);
    const uint32_t final_nvb = nvb;

    exec_gpu_segment([&]() {
        bf16_t* tap_dst =
            (final_tap >= 0 && static_cast<uint32_t>(final_tap) < cfg.dspark_num_taps)
                ? (r->d_dspark_planar + static_cast<size_t>(final_tap) * num_rows * H)
                : nullptr;
        (void)kernels::launch_attn_res_fused_aggregate(
            r->d_sublayer_out, r->d_running_p, r->d_res_bank,
            final_nvb, false,
            r->d_out_res_norm, r->d_out_res_proj, r->d_final_norm,
            tap_dst, r->d_h_final, nullptr, nullptr, nullptr,
            num_rows, H, NB, cfg.rms_norm_eps, false, cstream);

        if (cfg.has_dspark && cfg.dspark_num_taps > 0u) {
            const dim3 dt_grid((static_cast<uint32_t>(tap_dim) + 255u) / 256u, num_rows, 1u);
            S16_LAUNCH_KERNEL(
                s16_transpose_dspark_taps_kernel, dt_grid, 256u, 0u, cstream,
                r->d_dspark_planar, r->d_dspark_row_major,
                cfg.dspark_num_taps, num_rows, H);
        }

        /* Exact FP32 local shard logits `[num_rows, V_loc]` (`10,240` cols/GPU @ `257 GB/s`) */
        (void)kernels::launch_gemm_bf16_sm121_f32(
            r->d_h_final, r->d_lm_head_shard, r->d_local_logits,
            num_rows, V_loc, H, cstream);

        /* 0-ULP 2-Stage 4-Bit Cauchy-Schwarz Certified Greedy Argmax (`8 B/row` PAIR_AG16!) */
        (void)kernels::launch_certified_lmhead_2stage(
            r->d_h_final, r->d_lm_head_shard,
            r->d_cert_wt_packed, r->d_cert_wt_scales_rm,
            r->d_cert_tilde_l2, r->d_cert_resid_l2,
            r->d_cert_ub_scratch, r->d_cert_survivors,
            r->d_cert_surv_counts, r->d_cert_thresholds,
            r->d_cert_best_ids, r->d_cert_best_scores,
            num_rows, V_loc, H, V_off, cstream);
    });

    /* Copy compact DSpark taps (`<= 32 * 35840 * 2 = 2.2 MiB` on verify, or last row on prefill)
     * and local 8 B/row certified argmax winners to host */
    struct alignas(8) LocalArgmaxPkt {
        int32_t best_id;
        float   best_logit;
    };
    std::vector<int32_t> h_best_ids(num_rows, 0);
    std::vector<float>   h_best_scores(num_rows, 0.0f);
    std::vector<uint32_t> h_surv_cnts(num_rows, 0u);

    (void)rt::memcpy_d2h_async(h_best_ids.data(), r->d_cert_best_ids, num_rows * sizeof(int32_t), cstream);
    (void)rt::memcpy_d2h_async(h_best_scores.data(), r->d_cert_best_scores, num_rows * sizeof(float), cstream);
    (void)rt::memcpy_d2h_async(h_surv_cnts.data(), r->d_cert_surv_counts, num_rows * sizeof(uint32_t), cstream);

    out_result.dspark_last_row_taps.assign(tap_dim, bf16_t::from_float(0.0f));
    if (cfg.has_dspark && tap_dim > 0u) {
        if (is_contiguous_prefill && num_rows > 32u) {
            /* On long prefill chunks, only the final row's DSpark taps are needed! */
            out_result.dspark_row_taps.clear();
            (void)rt::memcpy_d2h_async(
                out_result.dspark_last_row_taps.data(),
                r->d_dspark_row_major + static_cast<size_t>(num_rows - 1u) * tap_dim,
                tap_dim * sizeof(bf16_t), cstream);
        } else {
            out_result.dspark_row_taps.resize(static_cast<size_t>(num_rows) * tap_dim);
            (void)rt::memcpy_d2h_async(
                out_result.dspark_row_taps.data(), r->d_dspark_row_major,
                out_result.dspark_row_taps.size() * sizeof(bf16_t), cstream);
        }
    } else {
        out_result.dspark_row_taps.clear();
    }
    (void)rt::stream_sync(cstream);

    if (!out_result.dspark_row_taps.empty() && tap_dim > 0u) {
        std::memcpy(
            out_result.dspark_last_row_taps.data(),
            out_result.dspark_row_taps.data() + static_cast<size_t>(num_rows - 1u) * tap_dim,
            tap_dim * sizeof(bf16_t));
    }

    uint64_t total_surv = 0ULL;
    for (uint32_t sc : h_surv_cnts) total_surv += sc;
    out_result.certified_total_rows  = static_cast<uint64_t>(num_rows) * V_loc;
    out_result.certified_pruned_rows =
        (out_result.certified_total_rows > total_surv)
            ? (out_result.certified_total_rows - total_surv)
            : 0ULL;

    /* 8 B/row `PAIR_AG16` reduction for greedy `certified_argmax_ids` */
    auto* my_pkts  = reinterpret_cast<LocalArgmaxPkt*>(r->h_coll_tx);
    auto* all_pkts = reinterpret_cast<LocalArgmaxPkt*>(r->h_coll_rx);
    for (uint32_t i = 0u; i < num_rows; ++i) {
        my_pkts[i] = LocalArgmaxPkt{h_best_ids[i], h_best_scores[i]};
    }
    sync_and_ag16_bytes(my_pkts, num_rows * sizeof(LocalArgmaxPkt), all_pkts);

    out_result.certified_argmax_ids.resize(num_rows);
    for (uint32_t i = 0u; i < num_rows; ++i) {
        int32_t win_id = all_pkts[i].best_id;
        float   win_v  = all_pkts[i].best_logit;
        for (uint32_t rk = 1u; rk < W; ++rk) {
            const LocalArgmaxPkt p = all_pkts[static_cast<size_t>(rk) * num_rows + i];
            if (p.best_logit > win_v || (p.best_logit == win_v && p.best_id < win_id)) {
                win_v  = p.best_logit;
                win_id = p.best_id;
            }
        }
        out_result.certified_argmax_ids[i] = win_id;
    }

    /* Full-vocab AllGather ONLY when `need_full_logits` is requested (e.g. probes or prefill tail) */
    if (need_full_logits) {
        /* On large prefill chunks without probes, gather only the final row `[1, V]` (`655 KiB` vs `1.34 GiB`!) */
        const bool tail_only_prefill = is_contiguous_prefill && !record_layer_probes && (num_rows > 1u);
        const uint32_t g_rows        = tail_only_prefill ? 1u : num_rows;
        const float* d_src_logits    = tail_only_prefill
                                           ? (r->d_local_logits + static_cast<size_t>(num_rows - 1u) * V_loc)
                                           : r->d_local_logits;

        const size_t shard_elems = static_cast<size_t>(g_rows) * V_loc;
        (void)rt::memcpy_d2d_async(tx_f32, d_src_logits, shard_elems * sizeof(float), cstream);
        sync_and_ag16_bytes(tx_f32, shard_elems * sizeof(float), rx_f32);

        out_result.full_logits_f32.resize(static_cast<size_t>(g_rows) * V);
        if (W > 1u) {
            const dim3 lg_grid((V + 255u) / 256u, g_rows, 1u);
            S16_LAUNCH_KERNEL(
                s16_transpose_ag16_f32_kernel, lg_grid, 256u, 0u, cstream,
                rx_f32, tx_f32, W, g_rows, V_loc);
            (void)rt::stream_sync(cstream);
            std::memcpy(out_result.full_logits_f32.data(), tx_f32,
                        out_result.full_logits_f32.size() * sizeof(float));
        } else {
            (void)rt::stream_sync(cstream);
            std::memcpy(out_result.full_logits_f32.data(), rx_f32,
                        out_result.full_logits_f32.size() * sizeof(float));
        }
    } else {
        out_result.full_logits_f32.clear();
    }

    r->last_forward_rows = num_rows;
    const auto t_fwd_end = std::chrono::steady_clock::now();
    const double tot_us  = std::chrono::duration<double, std::micro>(t_fwd_end - t_fwd_start).count();
    r->last_rdma_coll_us   = static_cast<float>(rdma_us_accum);
    r->last_gpu_compute_us = static_cast<float>(std::max<double>(0.0, tot_us - rdma_us_accum));
    return true;
}

/* ============================================================================
 * 8. 16-Way Vocab-Sharded GPU Speculative Tree Verification (`8 B..64 B/row`)
 *    Zero `20.97 MiB/step` Full-Vocab AllGather!
 * ============================================================================ */

bool vt_verify_trees_sharded_gpu(
    GpuRunnerHandle* r,
    uint64_t& inout_rdma_seq,
    const WireTreeCmd* trees,
    const GpuVerifyTreeSamplingMeta* metas,
    uint32_t num_trees,
    GpuVerifiedTreeResult* out_results)
{
    if (!r || !trees || !metas || num_trees == 0u || !out_results) return false;
    (void)cudaSetDevice(r->device_ordinal);

    const uint32_t W          = r->init_cfg.world_size;
    const uint32_t R          = r->init_cfg.rank;
    const uint32_t V_loc      = r->cfg.vocab_size / W;
    const uint32_t V_off      = R * V_loc;
    const uint32_t gram_words = (V_loc + 31u) / 32u;
    const uint32_t glob_words = (r->cfg.vocab_size + 31u) / 32u;
    cudaStream_t cstream      = r->streams.compute_stream();

    size_t row_cursor = 0u;
    for (uint32_t t = 0u; t < num_trees; ++t) {
        const WireTreeCmd& tr = trees[t];
        const auto& mt        = metas[t];
        const uint32_t N      = tr.num_nodes;
        if (N == 0u || N > kMaxWireTreeNodes || row_cursor + N > r->last_forward_rows) {
            return false;
        }
        const float* d_tree_logits = r->d_local_logits + row_cursor * V_loc;
        row_cursor += N;

        const bool is_greedy =
            !std::isfinite(tr.temperature) || (tr.temperature <= 0.0f) || (mt.top_k == 1);
        const bool has_pen =
            (std::isfinite(mt.presence_penalty) && mt.presence_penalty != 0.0f) ||
            (std::isfinite(mt.frequency_penalty) && mt.frequency_penalty != 0.0f);
        const bool has_gram = (mt.has_grammar != 0u) && !mt.global_grammar_bits.empty();

        WireTreeCmd norm_cmd = tr;
        if (is_greedy) {
            norm_cmd.verify_mode = static_cast<uint8_t>(SpecVerifyMode::kGreedy);
            norm_cmd.temperature = 0.0f;
            norm_cmd.top_p       = 1.0f;
        } else if (norm_cmd.verify_mode == static_cast<uint8_t>(SpecVerifyMode::kGreedy)) {
            norm_cmd.verify_mode = static_cast<uint8_t>(SpecVerifyMode::kSharedGumbel);
        }
        (void)rt::memcpy_h2d_async(r->d_verify_cmd, &norm_cmd, sizeof(WireTreeCmd), cstream);

        const uint32_t* d_cnts_ptr = nullptr;
        if (has_pen && !mt.sparse_gen_counts.empty()) {
            std::vector<uint32_t> loc_cnts(V_loc, 0u);
            for (const auto& kv : mt.sparse_gen_counts) {
                if (kv.first >= static_cast<int32_t>(V_off) &&
                    kv.first < static_cast<int32_t>(V_off + V_loc)) {
                    loc_cnts[static_cast<size_t>(kv.first - static_cast<int32_t>(V_off))] = kv.second;
                }
            }
            (void)rt::memcpy_h2d_async(
                r->d_verify_gen_counts, loc_cnts.data(), V_loc * sizeof(uint32_t), cstream);
            d_cnts_ptr = r->d_verify_gen_counts;
        }

        const uint32_t* d_gbits_ptr  = nullptr;
        const uint8_t*  d_garmed_ptr = nullptr;
        const uint8_t*  d_gany_ptr   = nullptr;
        if (has_gram) {
            std::vector<uint32_t> loc_bits(static_cast<size_t>(N) * gram_words, 0u);
            for (uint32_t u = 0u; u < N; ++u) {
                const uint32_t* g_src = mt.global_grammar_bits.data() + static_cast<size_t>(u) * glob_words;
                uint32_t* l_dst       = loc_bits.data() + static_cast<size_t>(u) * gram_words;
                for (uint32_t vl = 0u; vl < V_loc; ++vl) {
                    const uint32_t gv = V_off + vl;
                    if ((g_src[gv >> 5u] & (1u << (gv & 31u))) != 0u) {
                        l_dst[vl >> 5u] |= (1u << (vl & 31u));
                    }
                }
            }
            (void)rt::memcpy_h2d_async(
                r->d_verify_gram_bits, loc_bits.data(), loc_bits.size() * sizeof(uint32_t), cstream);
            (void)rt::memcpy_h2d_async(
                r->d_verify_gram_armed, mt.node_grammar_armed.data(), N * sizeof(uint8_t), cstream);
            (void)rt::memcpy_h2d_async(
                r->d_verify_gram_any, mt.node_grammar_any_allowed.data(), N * sizeof(uint8_t), cstream);
            d_gbits_ptr  = r->d_verify_gram_bits;
            d_garmed_ptr = r->d_verify_gram_armed;
            d_gany_ptr   = r->d_verify_gram_any;
        }

        GpuVerifiedTreeResult vres{};

        if (is_greedy) {
            /* 1. Greedy Verification (`8 B/row` `PAIR_AG16`) */
            auto* loc_win = reinterpret_cast<kernels::ShardedGumbelWinner*>(r->h_coll_tx);
            auto* all_win = reinterpret_cast<kernels::ShardedGumbelWinner*>(r->h_coll_rx);
            S16_LAUNCH_KERNEL(
                s16_gpu_sharded_greedy_argmax_kernel, N, 256u, 0u, cstream,
                r->d_verify_cmd, d_tree_logits, d_cnts_ptr,
                d_gbits_ptr, d_garmed_ptr, d_gany_ptr,
                loc_win, N, V_loc, V_off, gram_words, r->cfg.eos_token_id,
                mt.frequency_penalty, mt.presence_penalty);
            (void)rt::stream_sync(cstream);

            if (r->fabric && W > 1u) {
                r->fabric->pair_ag16(inout_rdma_seq++, loc_win, N * sizeof(kernels::ShardedGumbelWinner), all_win);
            } else {
                std::memcpy(all_win, loc_win, N * sizeof(kernels::ShardedGumbelWinner));
            }

            int32_t row_argmax[kMaxWireTreeNodes]{};
            for (uint32_t u = 0u; u < N; ++u) {
                float   bv = -std::numeric_limits<float>::infinity();
                int32_t bi = -1;
                for (uint32_t rk = 0u; rk < W; ++rk) {
                    const auto w = all_win[static_cast<size_t>(rk) * N + u];
                    if (w.best_tok < 0) continue;
                    if (w.best_gumbel > bv || (w.best_gumbel == bv && (bi < 0 || w.best_tok < bi))) {
                        bv = w.best_gumbel;
                        bi = w.best_tok;
                    }
                }
                row_argmax[u] = (bi >= 0) ? bi : r->cfg.eos_token_id;
            }

            uint16_t cur = 0u;
            while (true) {
                int32_t matched_child = -1;
                for (uint16_t c = static_cast<uint16_t>(cur + 1u); c < N; ++c) {
                    if (norm_cmd.nodes[c].parent_idx == static_cast<int16_t>(cur) &&
                        norm_cmd.nodes[c].token_id == row_argmax[cur]) {
                        matched_child = static_cast<int32_t>(c);
                        break;
                    }
                }
                if (matched_child >= 0) {
                    cur = static_cast<uint16_t>(matched_child);
                } else {
                    break;
                }
            }
            uint16_t path[kMaxWireTreeNodes]{};
            const uint32_t tau = norm_cmd.extract_root_to_leaf_path(cur, path);
            uint32_t pmask = 0u;
            for (uint32_t s = 0u; s < tau; ++s) pmask |= (1u << path[s]);
            vres.accepted_leaf_idx  = cur;
            vres.committed_count    = static_cast<uint16_t>(tau);
            vres.accepted_path_mask = pmask;
            vres.bonus_token_id     = row_argmax[cur];
        } else if (mt.top_k <= 0 && norm_cmd.top_p >= 1.0f &&
                   norm_cmd.verify_mode == static_cast<uint8_t>(SpecVerifyMode::kSharedGumbel)) {
            /* 2. Fast-Path Stochastic `kSharedGumbel` (`8 B/row` `PAIR_AG16`, ZERO `exp()`!) */
            auto* h_anc_toks = reinterpret_cast<int32_t*>(r->h_coll_tx);
            auto* h_anc_lens = reinterpret_cast<uint32_t*>(r->h_coll_tx + 4096u);
            auto* h_p_seeds  = reinterpret_cast<uint64_t*>(r->h_coll_tx + 4352u);
            auto* h_p_steps  = reinterpret_cast<uint64_t*>(r->h_coll_tx + 4608u);
            auto* h_seq_pos  = reinterpret_cast<uint64_t*>(r->h_coll_tx + 4864u);
            auto* h_temps    = reinterpret_cast<float*>(r->h_coll_tx + 5120u);
            auto* h_fpen     = reinterpret_cast<float*>(r->h_coll_tx + 5376u);
            auto* h_ppen     = reinterpret_cast<float*>(r->h_coll_tx + 5632u);
            auto* h_slot_ids = reinterpret_cast<int32_t*>(r->h_coll_tx + 5888u);
            auto* loc_win    = reinterpret_cast<kernels::ShardedGumbelWinner*>(r->h_coll_tx + 6144u);
            auto* all_win    = reinterpret_cast<kernels::ShardedGumbelWinner*>(r->h_coll_rx);

            for (uint32_t u = 0u; u < N; ++u) {
                uint16_t path[kMaxWireTreeNodes]{};
                const uint32_t plen = norm_cmd.extract_root_to_leaf_path(static_cast<uint16_t>(u), path);
                const uint32_t alen = (plen > 1u) ? (plen - 1u) : 0u;
                h_anc_lens[u] = alen;
                for (uint32_t i = 0u; i < 32u; ++i) {
                    h_anc_toks[u * 32u + i] = (i < alen) ? norm_cmd.nodes[path[i + 1u]].token_id : -1;
                }
                h_p_seeds[u]  = norm_cmd.philox_seed;
                h_p_steps[u]  = norm_cmd.philox_step;
                h_seq_pos[u]  = static_cast<uint64_t>(norm_cmd.base_pos) + norm_cmd.nodes[u].depth;
                h_temps[u]    = norm_cmd.temperature;
                h_fpen[u]     = mt.frequency_penalty;
                h_ppen[u]     = mt.presence_penalty;
                h_slot_ids[u] = 0;
            }

            (void)kernels::launch_gpu_sharded_penalty_grammar_gumbel_max(
                d_tree_logits, d_cnts_ptr, h_slot_ids,
                h_anc_toks, h_anc_lens,
                d_gbits_ptr, d_garmed_ptr, d_gany_ptr,
                h_p_seeds, h_p_steps, h_seq_pos, h_temps, h_fpen, h_ppen,
                loc_win, N, V_loc, V_off, gram_words, r->cfg.eos_token_id, cstream);
            (void)rt::stream_sync(cstream);

            if (r->fabric && W > 1u) {
                r->fabric->pair_ag16(inout_rdma_seq++, loc_win, N * sizeof(kernels::ShardedGumbelWinner), all_win);
            } else {
                std::memcpy(all_win, loc_win, N * sizeof(kernels::ShardedGumbelWinner));
            }

            int32_t row_win[kMaxWireTreeNodes]{};
            for (uint32_t u = 0u; u < N; ++u) {
                float   bv = -std::numeric_limits<float>::infinity();
                int32_t bi = -1;
                for (uint32_t rk = 0u; rk < W; ++rk) {
                    const auto w = all_win[static_cast<size_t>(rk) * N + u];
                    if (w.best_tok < 0) continue;
                    if (w.best_gumbel > bv || (w.best_gumbel == bv && (bi < 0 || w.best_tok < bi))) {
                        bv = w.best_gumbel;
                        bi = w.best_tok;
                    }
                }
                row_win[u] = (bi >= 0) ? bi : r->cfg.eos_token_id;
            }

            uint16_t cur = 0u;
            while (true) {
                int32_t matched = -1;
                for (uint16_t c = static_cast<uint16_t>(cur + 1u); c < N; ++c) {
                    if (norm_cmd.nodes[c].parent_idx == static_cast<int16_t>(cur) &&
                        norm_cmd.nodes[c].token_id == row_win[cur]) {
                        matched = static_cast<int32_t>(c);
                        break;
                    }
                }
                if (matched >= 0) cur = static_cast<uint16_t>(matched);
                else break;
            }
            uint16_t path[kMaxWireTreeNodes]{};
            const uint32_t tau = norm_cmd.extract_root_to_leaf_path(cur, path);
            uint32_t pmask = 0u;
            for (uint32_t s = 0u; s < tau; ++s) pmask |= (1u << path[s]);
            vres.accepted_leaf_idx  = cur;
            vres.committed_count    = static_cast<uint16_t>(tau);
            vres.accepted_path_mask = pmask;
            vres.bonus_token_id     = row_win[cur];
        } else {
            /* 3. Full Sharded Nucleus (`top_p < 1`, `top_k > 0`, `kBlockVerify`, `kOtFork`)
             *    Dual-Pivot `64 B/row` `AR16` Histogram + `32 B` `GpuTreeVerifyOutcome`! */
            auto* loc_max    = reinterpret_cast<float*>(r->h_coll_tx);
            auto* ag_max     = reinterpret_cast<float*>(r->h_coll_rx);
            S16_LAUNCH_KERNEL(
                s16_sharded_nucleus_max_and_child_prob_kernel, N, 256u, 0u, cstream,
                r->d_verify_cmd, d_tree_logits, d_cnts_ptr,
                d_gbits_ptr, d_garmed_ptr, d_gany_ptr,
                nullptr, nullptr, nullptr,
                loc_max, nullptr, N, V_loc, V_off, gram_words,
                r->cfg.eos_token_id, mt.frequency_penalty, mt.presence_penalty, 0u);
            (void)rt::stream_sync(cstream);

            if (r->fabric && W > 1u) {
                r->fabric->pair_ag16(inout_rdma_seq++, loc_max, N * sizeof(float), ag_max);
            } else {
                std::memcpy(ag_max, loc_max, N * sizeof(float));
            }

            float gmax[kMaxWireTreeNodes]{};
            for (uint32_t u = 0u; u < N; ++u) {
                float m = -std::numeric_limits<float>::infinity();
                for (uint32_t rk = 0u; rk < W; ++rk) {
                    const float v = ag_max[static_cast<size_t>(rk) * N + u];
                    if (v > m) m = v;
                }
                gmax[u] = std::isfinite(m) ? m : 0.0f;
            }

            /* Stage pointers inside coherent HOST_NUMA buffer */
            auto* p_lo       = reinterpret_cast<float*>(r->h_coll_tx);
            auto* p_hi       = reinterpret_cast<float*>(r->h_coll_tx + 256u);
            auto* p_tau      = reinterpret_cast<float*>(r->h_coll_tx + 512u);
            auto* p_tie      = reinterpret_cast<int32_t*>(r->h_coll_tx + 768u);
            auto* p_ksum     = reinterpret_cast<float*>(r->h_coll_tx + 1024u);
            auto* p_cprob    = reinterpret_cast<float*>(r->h_coll_tx + 1280u); /* [32 * 32] */
            auto* loc_sum16  = reinterpret_cast<kernels::ShardedNucleusAr16Summary*>(r->h_coll_tx + 5632u);
            auto* red_sum16  = reinterpret_cast<kernels::ShardedNucleusAr16Summary*>(r->h_coll_rx);
            auto* loc_kwin   = reinterpret_cast<kernels::ShardedGumbelWinner*>(r->h_coll_tx + 8192u);
            auto* loc_rwin   = reinterpret_cast<kernels::ShardedGumbelWinner*>(r->h_coll_tx + 8448u);
            auto* ag_kwin16  = reinterpret_cast<kernels::ShardedGumbelWinner*>(r->h_coll_tx + 8704u);  /* [N, 16] */
            auto* ag_rwin16  = reinterpret_cast<kernels::ShardedGumbelWinner*>(r->h_coll_tx + 12800u); /* [N, 16] */
            auto* out_32b    = reinterpret_cast<kernels::GpuTreeVerifyOutcome*>(r->h_coll_tx + 16896u);

            for (uint32_t u = 0u; u < N; ++u) {
                p_lo[u]  = gmax[u] - 24.0f;
                p_hi[u]  = gmax[u] + 1e-5f;
                p_tau[u] = -std::numeric_limits<float>::infinity();
                p_tie[u] = 0x7FFFFFFF;
                p_ksum[u]= 1.0f;
            }

            const bool need_topk =
                (mt.top_k > 0 && static_cast<uint32_t>(mt.top_k) < r->cfg.vocab_size);
            if (need_topk) {
                float k_lo[kMaxWireTreeNodes]{};
                float k_hi[kMaxWireTreeNodes]{};
                float k_above[kMaxWireTreeNodes]{};
                for (uint32_t u = 0u; u < N; ++u) {
                    k_lo[u]    = gmax[u] - 32.0f;
                    k_hi[u]    = gmax[u] + 1e-5f;
                    k_above[u] = 0.0f;
                }
                auto* loc_cnt16 = reinterpret_cast<float*>(loc_sum16);
                auto* red_cnt16 = reinterpret_cast<float*>(red_sum16);
                for (int zoom = 0; zoom < 3; ++zoom) {
                    std::memcpy(p_lo, k_lo, N * sizeof(float));
                    std::memcpy(p_hi, k_hi, N * sizeof(float));
                    S16_LAUNCH_KERNEL(
                        s16_sharded_nucleus_max_and_child_prob_kernel, N, 256u, 0u, cstream,
                        r->d_verify_cmd, d_tree_logits, d_cnts_ptr,
                        d_gbits_ptr, d_garmed_ptr, d_gany_ptr,
                        p_lo, p_hi, nullptr,
                        nullptr, loc_cnt16, N, V_loc, V_off, gram_words,
                        r->cfg.eos_token_id, mt.frequency_penalty, mt.presence_penalty, 2u);
                    (void)rt::stream_sync(cstream);

                    if (r->fabric && W > 1u) {
                        r->fabric->ar16_f32(inout_rdma_seq++, loc_cnt16, red_cnt16, static_cast<size_t>(N) * 16u);
                    } else {
                        std::memcpy(red_cnt16, loc_cnt16, static_cast<size_t>(N) * 16u * sizeof(float));
                    }

                    const float target_k = static_cast<float>(mt.top_k);
                    for (uint32_t u = 0u; u < N; ++u) {
                        const float bw = (k_hi[u] - k_lo[u]) / 16.0f;
                        float acc = k_above[u];
                        int chosen_b = 15;
                        for (int b = 0; b < 16; ++b) {
                            const float bc = red_cnt16[u * 16u + static_cast<uint32_t>(b)];
                            if (acc + bc >= target_k) {
                                chosen_b = b;
                                break;
                            }
                            acc += bc;
                        }
                        const float nh = k_hi[u] - static_cast<float>(chosen_b) * bw;
                        const float nl = nh - bw;
                        if (zoom < 2) {
                            k_above[u] = acc;
                            k_hi[u]    = nh;
                            k_lo[u]    = nl;
                        } else {
                            const float bc = std::max<float>(
                                red_cnt16[u * 16u + static_cast<uint32_t>(chosen_b)], 1.0f);
                            const float frac = std::clamp((target_k - acc) / bc, 0.0f, 1.0f);
                            p_tau[u] = nh - frac * bw;
                        }
                    }
                }
                for (uint32_t u = 0u; u < N; ++u) {
                    p_lo[u] = gmax[u] - 24.0f;
                    p_hi[u] = gmax[u] + 1e-5f;
                }
            }

            const bool need_topp = (norm_cmd.top_p > 0.0f && norm_cmd.top_p < 1.0f);
            if (need_topp) {
                const float topk_floor[kMaxWireTreeNodes] = {};
                float saved_topk_tau[kMaxWireTreeNodes]{};
                (void)topk_floor;
                for (uint32_t u = 0u; u < N; ++u) saved_topk_tau[u] = p_tau[u];
                float total_z[kMaxWireTreeNodes]{};
                float cum_above[kMaxWireTreeNodes]{};
                for (int zoom = 0; zoom < 2; ++zoom) {
                    (void)kernels::launch_gpu_sharded_nucleus_tree_verify(
                        r->d_verify_cmd, d_tree_logits, d_cnts_ptr,
                        d_gbits_ptr, d_garmed_ptr, d_gany_ptr,
                        p_lo, p_hi, p_tau, p_tie, nullptr, nullptr, nullptr, nullptr,
                        loc_sum16, nullptr, nullptr, nullptr,
                        N, V_loc, V_off, gram_words, mt.top_k, r->cfg.eos_token_id,
                        mt.frequency_penalty, mt.presence_penalty, 0u, cstream);
                    (void)rt::stream_sync(cstream);

                    if (r->fabric && W > 1u) {
                        r->fabric->ar16_f32(
                            inout_rdma_seq++,
                            reinterpret_cast<const float*>(loc_sum16),
                            reinterpret_cast<float*>(red_sum16),
                            static_cast<size_t>(N) * 16u);
                    } else {
                        std::memcpy(red_sum16, loc_sum16, N * sizeof(kernels::ShardedNucleusAr16Summary));
                    }

                    for (uint32_t u = 0u; u < N; ++u) {
                        /* Scale bin exp masses from `exp(z - p_hi)` consistently across zoom */
                        const float scale_to_gmax = std::exp(p_hi[u] - gmax[u]);
                        if (zoom == 0) {
                            float s = 0.0f;
                            for (int b = 0; b < 16; ++b) s += red_sum16[u].bins[b] * scale_to_gmax;
                            total_z[u]   = std::max<float>(s, 1e-12f);
                            cum_above[u] = 0.0f;
                        }
                        const float target = norm_cmd.top_p * total_z[u];
                        const float bw     = (p_hi[u] - p_lo[u]) / 16.0f;
                        float acc = cum_above[u];
                        int chosen_b = 15;
                        for (int b = 0; b < 16; ++b) {
                            const float bm = red_sum16[u].bins[b] * scale_to_gmax;
                            if (acc + bm >= target) {
                                chosen_b = b;
                                break;
                            }
                            acc += bm;
                        }
                        const float new_hi = p_hi[u] - static_cast<float>(chosen_b) * bw;
                        const float new_lo = new_hi - bw;
                        if (zoom == 0) {
                            cum_above[u] = acc;
                            p_hi[u]      = new_hi;
                            p_lo[u]      = new_lo;
                        } else {
                            const float bm = std::max<float>(red_sum16[u].bins[chosen_b] * scale_to_gmax, 1e-12f);
                            const float frac = std::clamp((target - acc) / bm, 0.0f, 1.0f);
                            const float tau_p = new_hi - frac * bw;
                            p_tau[u] = std::max(saved_topk_tau[u], tau_p);
                        }
                    }
                }
            }

            /* Compute reduced `kept_sum_exp` & child probabilities (`33` floats/node `AR16`) */
            auto* loc_kc = reinterpret_cast<float*>(r->h_coll_tx + 20480u);
            auto* red_kc = reinterpret_cast<float*>(r->h_coll_rx);
            S16_LAUNCH_KERNEL(
                s16_sharded_nucleus_max_and_child_prob_kernel, N, 256u, 0u, cstream,
                r->d_verify_cmd, d_tree_logits, d_cnts_ptr,
                d_gbits_ptr, d_garmed_ptr, d_gany_ptr,
                gmax, p_tau, p_tie,
                nullptr, loc_kc, N, V_loc, V_off, gram_words,
                r->cfg.eos_token_id, mt.frequency_penalty, mt.presence_penalty, 1u);
            (void)rt::stream_sync(cstream);

            if (r->fabric && W > 1u) {
                r->fabric->ar16_f32(inout_rdma_seq++, loc_kc, red_kc, static_cast<size_t>(N) * 33u);
            } else {
                std::memcpy(red_kc, loc_kc, static_cast<size_t>(N) * 33u * sizeof(float));
            }

            for (uint32_t u = 0u; u < N; ++u) {
                const float kz = std::max<float>(red_kc[u * 33u], 1e-12f);
                p_ksum[u] = kz;
                for (uint32_t c = 0u; c < 32u; ++c) {
                    p_cprob[u * 32u + c] = red_kc[u * 33u + 1u + c] / kz;
                }
                p_hi[u] = gmax[u];
                p_lo[u] = gmax[u] - 24.0f;
            }

            /* Sample local kept & non-child residual Gumbel winners (`16 B/row` `PAIR_AG16`) */
            (void)kernels::launch_gpu_sharded_nucleus_tree_verify(
                r->d_verify_cmd, d_tree_logits, d_cnts_ptr,
                d_gbits_ptr, d_garmed_ptr, d_gany_ptr,
                p_lo, p_hi, p_tau, p_tie, p_ksum, nullptr, nullptr, nullptr,
                nullptr, loc_kwin, loc_rwin, nullptr,
                N, V_loc, V_off, gram_words, mt.top_k, r->cfg.eos_token_id,
                mt.frequency_penalty, mt.presence_penalty, 0u, cstream);
            (void)rt::stream_sync(cstream);

            auto* raw_ag_k = reinterpret_cast<kernels::ShardedGumbelWinner*>(r->h_coll_rx);
            auto* raw_ag_r = raw_ag_k + static_cast<size_t>(W) * N;
            if (r->fabric && W > 1u) {
                r->fabric->pair_ag16(inout_rdma_seq++, loc_kwin, N * sizeof(kernels::ShardedGumbelWinner), raw_ag_k);
                r->fabric->pair_ag16(inout_rdma_seq++, loc_rwin, N * sizeof(kernels::ShardedGumbelWinner), raw_ag_r);
            } else {
                std::memcpy(raw_ag_k, loc_kwin, N * sizeof(kernels::ShardedGumbelWinner));
                std::memcpy(raw_ag_r, loc_rwin, N * sizeof(kernels::ShardedGumbelWinner));
            }

            /* Transpose `[W, N]` -> `[N, 16]` expected by Phase-1 `reduce_ag16` */
            for (uint32_t u = 0u; u < N; ++u) {
                for (uint32_t rk = 0u; rk < 16u; ++rk) {
                    ag_kwin16[u * 16u + rk] =
                        (rk < W) ? raw_ag_k[static_cast<size_t>(rk) * N + u]
                                 : kernels::ShardedGumbelWinner{-INFINITY, -1};
                    ag_rwin16[u * 16u + rk] =
                        (rk < W) ? raw_ag_r[static_cast<size_t>(rk) * N + u]
                                 : kernels::ShardedGumbelWinner{-INFINITY, -1};
                }
            }

            /* Phase 1: Single-CTA GPU Tree Verify -> `32 B` `GpuTreeVerifyOutcome`! */
            (void)kernels::launch_gpu_sharded_nucleus_tree_verify(
                r->d_verify_cmd, d_tree_logits, nullptr, nullptr, nullptr, nullptr,
                nullptr, nullptr, nullptr, nullptr, nullptr, p_cprob,
                ag_kwin16, ag_rwin16, nullptr, nullptr, nullptr, out_32b,
                N, V_loc, V_off, gram_words, mt.top_k, r->cfg.eos_token_id,
                mt.frequency_penalty, mt.presence_penalty, 1u, cstream);
            (void)rt::stream_sync(cstream);

            vres.accepted_leaf_idx  = out_32b->accepted_leaf_idx;
            vres.committed_count    = out_32b->committed_count;
            vres.accepted_path_mask = out_32b->accepted_path_mask;
            vres.bonus_token_id     = (out_32b->bonus_token_id >= 0)
                                          ? out_32b->bonus_token_id
                                          : r->cfg.eos_token_id;
        }

        /* Compute exact raw target logprobs along accepted path (`tau` tokens, `<= 32` floats!) */
        uint16_t path[kMaxWireTreeNodes]{};
        const uint32_t tau = norm_cmd.extract_root_to_leaf_path(vres.accepted_leaf_idx, path);
        if (tau > 0u) {
            auto* h_sel_toks = reinterpret_cast<int32_t*>(r->h_coll_tx);
            auto* h_loc_max  = reinterpret_cast<float*>(r->h_coll_tx + 256u);
            auto* h_loc_sel  = reinterpret_cast<float*>(r->h_coll_tx + 512u);
            auto* h_loc_sum  = reinterpret_cast<float*>(r->h_coll_tx + 768u);
            auto* h_ag_max   = reinterpret_cast<float*>(r->h_coll_rx);

            /* Gather the `tau` source rows' local logits into contiguous rows if needed, or index per-node */
            int32_t all_node_sel[kMaxWireTreeNodes]{};
            for (uint32_t u = 0u; u < N; ++u) all_node_sel[u] = vres.bonus_token_id;
            for (uint32_t k = 1u; k < tau; ++k) {
                all_node_sel[path[k - 1u]] = norm_cmd.nodes[path[k]].token_id;
            }
            all_node_sel[vres.accepted_leaf_idx] = vres.bonus_token_id;
            std::memcpy(h_sel_toks, all_node_sel, N * sizeof(int32_t));

            S16_LAUNCH_KERNEL(
                s16_sharded_logprob_stats_pass1_kernel, N, 256u, 0u, cstream,
                d_tree_logits, h_sel_toks, h_loc_max, h_loc_sel, N, V_loc, V_off);
            (void)rt::stream_sync(cstream);

            if (r->fabric && W > 1u) {
                r->fabric->pair_ag16(inout_rdma_seq++, h_loc_max, N * sizeof(float), h_ag_max);
            } else {
                std::memcpy(h_ag_max, h_loc_max, N * sizeof(float));
            }
            for (uint32_t u = 0u; u < N; ++u) {
                float mx = -std::numeric_limits<float>::infinity();
                for (uint32_t rk = 0u; rk < W; ++rk) {
                    const float v = h_ag_max[static_cast<size_t>(rk) * N + u];
                    if (v > mx) mx = v;
                }
                h_loc_max[u] = std::isfinite(mx) ? mx : 0.0f;
            }

            S16_LAUNCH_KERNEL(
                s16_sharded_logprob_stats_pass2_kernel, N, 256u, 0u, cstream,
                d_tree_logits, h_loc_max, h_loc_sum, N, V_loc);
            (void)rt::stream_sync(cstream);

            /* Pack `[h_loc_sel(N) | h_loc_sum(N)]` into 1 tiny `2*N` float `AR16`! */
            std::memcpy(h_loc_sel + N, h_loc_sum, N * sizeof(float));
            if (r->fabric && W > 1u) {
                r->fabric->ar16_f32(inout_rdma_seq++, h_loc_sel, h_ag_max, 2u * N);
            } else {
                std::memcpy(h_ag_max, h_loc_sel, 2u * N * sizeof(float));
            }

            for (uint32_t i = 0u; i < tau; ++i) {
                const uint16_t src_u = (i + 1u < tau) ? path[i] : vres.accepted_leaf_idx;
                const float sel_l    = h_ag_max[src_u];
                const float sum_e    = std::max<float>(h_ag_max[N + src_u], 1e-12f);
                vres.emitted_token_logprobs[i] = (sel_l - h_loc_max[src_u]) - std::log(sum_e);
            }
        }

        out_results[t] = vres;
    }
    return true;
}

/* ============================================================================
 * 9. 16-Way Sharded 5-Layer Qwen3-SWA-2048 GPU `DSpark` + `VanillaMarkov(512)`
 * ============================================================================ */

bool vt_run_dspark_draft_gpu(
    GpuRunnerHandle* r,
    uint64_t& inout_rdma_seq,
    int32_t anchor_token_id,
    int32_t anchor_pos,
    const bf16_t* tap_mixtures_5xH,
    uint32_t max_depth,
    std::vector<DraftCandidateBranch>& out_branches)
{
    out_branches.clear();
    if (!r || !r->cfg.has_dspark || !r->dspark.loaded || max_depth == 0u || !tap_mixtures_5xH) {
        return false;
    }
    (void)cudaSetDevice(r->device_ordinal);

    const S16ModelConfig& cfg = r->cfg;
    const uint32_t W          = r->init_cfg.world_size;
    const uint32_t R          = r->init_cfg.rank;
    const uint32_t H          = cfg.dspark_hidden_size;
    const uint32_t B          = std::min<uint32_t>(max_depth, cfg.dspark_block_size);
    const uint32_t F_loc      = cfg.dspark_fusion_in_dim() / W;
    const uint32_t F_off      = R * F_loc;
    const uint32_t QH_loc     = cfg.dspark_num_q_heads / W;
    const uint32_t KV_loc     = cfg.dspark_num_kv_heads / W;
    const uint32_t HD         = cfg.dspark_head_dim;
    const uint32_t Q_loc      = QH_loc * HD;
    const uint32_t K_loc      = KV_loc * HD;
    const uint32_t I_loc      = cfg.dspark_intermediate_size / W;
    const uint32_t V_loc      = cfg.vocab_size / W;
    const uint32_t V_off      = R * V_loc;
    const uint32_t MR         = cfg.dspark_markov_rank;
    cudaStream_t cstream      = r->streams.compute_stream();

    if (!r->ensure_activation_workspace(std::max<uint32_t>(r->act_cap_rows, B + 8u))) {
        return false;
    }

    auto* tx_f32 = reinterpret_cast<float*>(r->h_coll_tx);
    auto* rx_f32 = reinterpret_cast<float*>(r->h_coll_rx);

    auto ar_f32 = [&](float* tx, float* rx, size_t cnt) {
        (void)rt::stream_sync(cstream);
        if (r->fabric && W > 1u) {
            r->fabric->ar16_f32(inout_rdma_seq++, tx, rx, cnt);
        } else if (tx != rx) {
            std::memcpy(rx, tx, cnt * sizeof(float));
        }
    };

    /* 1. Upload local tap slice `[F_off .. F_off + F_loc)` -> `fc` GEMM + sharded `[anchor, pad]`
     *    shared `embed_tokens` lookup -> single fused `3 * H` `AR16` -> `hidden_norm` + Block-B seed! */
    bf16_t* d_fslice = r->d_x_embed;
    bf16_t* d_ctarg  = r->d_running_p;
    bf16_t* d_hblk   = r->d_h_in;
    bf16_t* d_hnorm  = r->d_sublayer_out;

    (void)rt::memcpy_h2d_async(d_fslice, tap_mixtures_5xH + F_off, F_loc * sizeof(bf16_t), cstream);
    (void)kernels::launch_gemm_bf16_sm121_f32(d_fslice, r->dspark.d_fc, tx_f32, 1u, H, F_loc, cstream);
    S16_LAUNCH_KERNEL(
        s16_dspark_lookup_2tok_embed_f32_kernel, (H + 255u) / 256u, 256u, 0u, cstream,
        r->d_embed_vocab_shard, tx_f32 + H, tx_f32 + 2u * H,
        anchor_token_id, cfg.pad_token_id, V_off, V_loc, cfg.vocab_size, cfg.hidden_size, H);
    ar_f32(tx_f32, rx_f32, 3u * H);

    S16_LAUNCH_KERNEL(s16_cast_f32_to_bf16_kernel, (H + 255u) / 256u, 256u, 0u, cstream, rx_f32, d_ctarg, H);
    S16_LAUNCH_KERNEL(s16_rmsnorm_bf16_rows_kernel, 1u, 256u, 0u, cstream, d_ctarg, r->dspark.d_hid_norm, d_ctarg, 1u, H, cfg.rms_norm_eps);
    S16_LAUNCH_KERNEL(
        s16_dspark_seed_block_kernel, (H + 255u) / 256u, 256u, 0u, cstream,
        rx_f32 + H, rx_f32 + 2u * H, d_hblk, B, H);

    /* 2. 5-Layer Qwen3-SWA-2048 Block Forward on GPU */
    bf16_t* d_q_all  = r->d_res_bank;                                       /* [B, Q_loc] */
    bf16_t* d_k_all  = d_q_all + align_up_sz(static_cast<size_t>(B) * Q_loc); /* [B+1, K_loc] */
    bf16_t* d_v_all  = d_k_all + align_up_sz(static_cast<size_t>(B + 1u) * K_loc);
    bf16_t* d_a_out  = r->d_mix_scratch;                                    /* [B, Q_loc] */

    for (uint32_t l = 0u; l < cfg.dspark_num_layers; ++l) {
        const auto& dl = r->dspark.layers[l];
        /* Project target context KV at slot 0 */
        (void)kernels::launch_dense_gemm_bf16_or_mxfp8_wormhole(
            d_ctarg, nullptr, nullptr, dl.d_k_proj, nullptr, nullptr, d_k_all, 1u, K_loc, H, false, nullptr, nullptr, 0ULL, cstream);
        (void)kernels::launch_dense_gemm_bf16_or_mxfp8_wormhole(
            d_ctarg, nullptr, nullptr, dl.d_v_proj, nullptr, nullptr, d_v_all, 1u, K_loc, H, false, nullptr, nullptr, 0ULL, cstream);

        /* RMSNorm + QKV on B draft block rows */
        S16_LAUNCH_KERNEL(
            s16_rmsnorm_bf16_rows_kernel, B, 256u, 0u, cstream,
            d_hblk, dl.d_input_ln, d_hnorm, B, H, cfg.rms_norm_eps);

        if (dl.qkv_fused) {
            const uint32_t n_qkv = Q_loc + 2u * K_loc;
            (void)kernels::launch_gemm_bf16_sm121_f32(
                d_hnorm, dl.d_q_proj, r->d_proj_f32_scratch, B, n_qkv, H, cstream);
            FusedSplit6Desc sp{};
            sp.num_outs   = 3u;
            sp.total_cols = n_qkv;
            sp.dst[0] = d_q_all;         sp.cols[0] = Q_loc; sp.col_offs[0] = 0u;
            sp.dst[1] = d_k_all + K_loc; sp.cols[1] = K_loc; sp.col_offs[1] = Q_loc;
            sp.dst[2] = d_v_all + K_loc; sp.cols[2] = K_loc; sp.col_offs[2] = Q_loc + K_loc;
            const dim3 sgrid((n_qkv + 255u) / 256u, B, 1u);
            S16_LAUNCH_KERNEL(s16_split_fused_f32_outputs_kernel, sgrid, 256u, 0u, cstream, r->d_proj_f32_scratch, sp, B);
        } else {
            (void)kernels::launch_dense_gemm_bf16_or_mxfp8_wormhole(d_hnorm, nullptr, nullptr, dl.d_q_proj, nullptr, nullptr, d_q_all, B, Q_loc, H, false, nullptr, nullptr, 0ULL, cstream);
            (void)kernels::launch_dense_gemm_bf16_or_mxfp8_wormhole(d_hnorm, nullptr, nullptr, dl.d_k_proj, nullptr, nullptr, d_k_all + K_loc, B, K_loc, H, false, nullptr, nullptr, 0ULL, cstream);
            (void)kernels::launch_dense_gemm_bf16_or_mxfp8_wormhole(d_hnorm, nullptr, nullptr, dl.d_v_proj, nullptr, nullptr, d_v_all + K_loc, B, K_loc, H, false, nullptr, nullptr, 0ULL, cstream);
        }

        const dim3 gqa_grid(QH_loc, B, 1u);
        S16_LAUNCH_KERNEL(
            s16_dspark_general_gqa_layer_kernel, gqa_grid, 64u, 0u, cstream,
            d_q_all, d_k_all, d_v_all, dl.d_q_norm, dl.d_k_norm, d_a_out,
            anchor_pos, B, QH_loc, KV_loc, HD, cfg.dspark_rope_theta, cfg.rms_norm_eps);

        (void)kernels::launch_gemm_bf16_sm121_f32(d_a_out, dl.d_o_proj, tx_f32, B, H, Q_loc, cstream);
        ar_f32(tx_f32, rx_f32, static_cast<size_t>(B) * H);
        S16_LAUNCH_KERNEL(
            s16_add_f32_into_bf16_kernel,
            static_cast<uint32_t>((static_cast<size_t>(B) * H + 255u) / 256u), 256u, 0u, cstream,
            d_hblk, rx_f32, static_cast<size_t>(B) * H);

        /* SwiGLU MLP + AR16 */
        S16_LAUNCH_KERNEL(
            s16_rmsnorm_bf16_rows_kernel, B, 256u, 0u, cstream,
            d_hblk, dl.d_post_attn_ln, d_hnorm, B, H, cfg.rms_norm_eps);
        if (dl.gu_fused) {
            (void)kernels::launch_dense_gemm_bf16_or_mxfp8_wormhole(
                d_hnorm, nullptr, nullptr, dl.d_gate_proj, nullptr, nullptr,
                r->d_ffn_gu_bf16, B, 2u * I_loc, H, false, nullptr, nullptr, 0ULL, cstream);
            const dim3 sw_grid((I_loc + 255u) / 256u, B, 1u);
            S16_LAUNCH_KERNEL(
                s16_dspark_swiglu_bf16_kernel, sw_grid, 256u, 0u, cstream,
                r->d_ffn_gu_bf16, r->d_ffn_gu_bf16 + I_loc, r->d_ffn_act_bf16, B, I_loc, 2u * I_loc);
        } else {
            bf16_t* gb = r->d_ffn_gu_bf16;
            bf16_t* ub = r->d_ffn_gu_bf16 + static_cast<size_t>(B) * I_loc;
            (void)kernels::launch_dense_gemm_bf16_or_mxfp8_wormhole(d_hnorm, nullptr, nullptr, dl.d_gate_proj, nullptr, nullptr, gb, B, I_loc, H, false, nullptr, nullptr, 0ULL, cstream);
            (void)kernels::launch_dense_gemm_bf16_or_mxfp8_wormhole(d_hnorm, nullptr, nullptr, dl.d_up_proj, nullptr, nullptr, ub, B, I_loc, H, false, nullptr, nullptr, 0ULL, cstream);
            const dim3 sw_grid((I_loc + 255u) / 256u, B, 1u);
            S16_LAUNCH_KERNEL(s16_dspark_swiglu_bf16_kernel, sw_grid, 256u, 0u, cstream, gb, ub, r->d_ffn_act_bf16, B, I_loc, I_loc);
        }
        (void)kernels::launch_gemm_bf16_sm121_f32(r->d_ffn_act_bf16, dl.d_down_proj, tx_f32, B, H, I_loc, cstream);
        ar_f32(tx_f32, rx_f32, static_cast<size_t>(B) * H);
        S16_LAUNCH_KERNEL(
            s16_add_f32_into_bf16_kernel,
            static_cast<uint32_t>((static_cast<size_t>(B) * H + 255u) / 256u), 256u, 0u, cstream,
            d_hblk, rx_f32, static_cast<size_t>(B) * H);
    }

    /* Final norm + shared target `lm_head` `[B, V_loc]` FP32 base logits on GPU! */
    S16_LAUNCH_KERNEL(
        s16_rmsnorm_bf16_rows_kernel, B, 256u, 0u, cstream,
        d_hblk, r->dspark.d_final_norm, d_hblk, B, H, cfg.rms_norm_eps);
    float* d_base_logits = r->d_cert_ub_scratch; /* [>= B, V_loc] scratch (never clobbers d_local_logits!) */
    float* d_comb_logits = reinterpret_cast<float*>(r->d_cert_survivors);
    (void)kernels::launch_gemm_bf16_sm121_f32(d_hblk, r->d_lm_head_shard, d_base_logits, B, V_loc, H, cstream);

    /* 3. BF16 VanillaMarkov(512) + `confidence_head` Y-Tree Rollout on GPU (`16 B` `PAIR_AG16`!) */
    auto* h_my_top2  = reinterpret_cast<DsparkInlineTop2Pkt*>(r->h_coll_tx);
    auto* h_all_top2 = reinterpret_cast<DsparkInlineTop2Pkt*>(r->h_coll_rx);
    auto* h_conf_out = reinterpret_cast<float*>(r->h_coll_tx + 256u);
    auto* h_esum_tx  = reinterpret_cast<float*>(r->h_coll_tx + 512u);
    auto* h_esum_rx  = reinterpret_cast<float*>(r->h_coll_rx + 512u);
    auto* h_mvec_tx  = reinterpret_cast<float*>(r->h_coll_tx + 1024u);
    auto* h_mvec_rx  = reinterpret_cast<float*>(r->h_coll_rx + 1024u);

    auto eval_step_gpu = [&](uint32_t step_s, const float* mvec_ptr,
                             DsparkInlineTop2Pkt& out_gtop2, float& out_p0, float& out_p1, float& out_conf) {
        S16_LAUNCH_KERNEL(
            s16_dspark_local_markov_top2_and_conf_kernel, 1u, 256u, 0u, cstream,
            d_base_logits + static_cast<size_t>(step_s) * V_loc,
            d_hblk + static_cast<size_t>(step_s) * H,
            mvec_ptr, r->dspark.d_markov_w2, r->dspark.d_conf_w, r->dspark.d_conf_b,
            d_comb_logits, h_my_top2, h_conf_out, V_loc, V_off, H, MR);
        (void)rt::stream_sync(cstream);
        out_conf = *h_conf_out;

        if (r->fabric && W > 1u) {
            r->fabric->pair_ag16(inout_rdma_seq++, h_my_top2, sizeof(DsparkInlineTop2Pkt), h_all_top2);
        } else {
            h_all_top2[0] = *h_my_top2;
        }

        int32_t id0 = 0, id1 = 0;
        float v0 = -std::numeric_limits<float>::infinity(), v1 = -std::numeric_limits<float>::infinity();
        auto push = [&](int32_t id, float val) {
            if (val > v0 || (val == v0 && id < id0)) { id1 = id0; v1 = v0; id0 = id; v0 = val; }
            else if (val > v1 || (val == v1 && id < id1)) { id1 = id; v1 = val; }
        };
        for (uint32_t rk = 0u; rk < W; ++rk) {
            push(h_all_top2[rk].id0, h_all_top2[rk].val0);
            push(h_all_top2[rk].id1, h_all_top2[rk].val1);
        }
        out_gtop2 = DsparkInlineTop2Pkt{id0, v0, id1, v1};

        S16_LAUNCH_KERNEL(
            s16_dspark_local_exp_sum_kernel, 1u, 256u, 0u, cstream,
            d_comb_logits, v0, h_esum_tx, V_loc);
        ar_f32(h_esum_tx, h_esum_rx, 1u);
        const float z = std::max<float>(1.0f, *h_esum_rx);
        out_p0 = 1.0f / z;
        out_p1 = std::exp(v1 - v0) / z;
    };

    auto lookup_m1_gpu = [&](int32_t prev_tok) {
        S16_LAUNCH_KERNEL(
            s16_dspark_lookup_markov_w1_shard_kernel, (MR + 127u) / 128u, 128u, 0u, cstream,
            r->dspark.d_markov_w1, prev_tok, h_mvec_tx, V_off, V_loc, MR);
        ar_f32(h_mvec_tx, h_mvec_rx, MR);
    };

    DsparkInlineTop2Pkt root_top2{};
    float root_p0 = 0.7f, root_p1 = 0.15f, conf0 = 0.75f;
    eval_step_gpu(0u, nullptr, root_top2, root_p0, root_p1, conf0);

    DraftCandidateBranch br_main{};
    br_main.tokens.push_back(root_top2.id0);
    br_main.probs.push_back(root_p0);
    br_main.confidences.push_back(conf0);

    DraftCandidateBranch br_alt0{};
    br_alt0.tokens.push_back(root_top2.id1);
    br_alt0.probs.push_back(root_p1);
    br_alt0.confidences.push_back(conf0 * 0.65f);

    DraftCandidateBranch br_alt1{};
    bool has_alt1 = false;

    int32_t cur_main = root_top2.id0;
    for (uint32_t s = 1u; s < B; ++s) {
        lookup_m1_gpu(cur_main);
        DsparkInlineTop2Pkt st_top2{};
        float p0 = 0.0f, p1 = 0.0f, cs = 0.0f;
        eval_step_gpu(s, h_mvec_rx, st_top2, p0, p1, cs);
        if (s == 1u) {
            br_alt1.tokens      = {root_top2.id0, st_top2.id1};
            br_alt1.probs       = {root_p0, p1};
            br_alt1.confidences = {conf0, cs * 0.70f};
            has_alt1 = true;
        }
        br_main.tokens.push_back(st_top2.id0);
        br_main.probs.push_back(p0);
        br_main.confidences.push_back(cs);
        cur_main = st_top2.id0;
    }

    int32_t cur_alt = root_top2.id1;
    for (uint32_t s = 1u; s < std::min<uint32_t>(B, 3u); ++s) {
        lookup_m1_gpu(cur_alt);
        DsparkInlineTop2Pkt st_top2{};
        float p0 = 0.0f, p1 = 0.0f, cs = 0.0f;
        eval_step_gpu(s, h_mvec_rx, st_top2, p0, p1, cs);
        br_alt0.tokens.push_back(st_top2.id0);
        br_alt0.probs.push_back(p0);
        br_alt0.confidences.push_back(cs * 0.65f);
        cur_alt = st_top2.id0;
    }

    out_branches.push_back(std::move(br_main));
    out_branches.push_back(std::move(br_alt0));
    if (has_alt1) out_branches.push_back(std::move(br_alt1));
    return true;
}

/* ============================================================================
 * 10. Parity Probe Reader & Diagnostics
 * ============================================================================ */

bool vt_read_kda_ssm_probe(
    GpuRunnerHandle* r,
    uint32_t slot,
    int32_t token_pos,
    int32_t leaf_idx,
    std::vector<float>& out_ssm_f32)
{
    if (!r || slot >= r->host_slot_seq_lens.size()) return false;
    (void)cudaSetDevice(r->device_ordinal);

    const uint32_t L_kda     = r->cfg.num_kda_layers;
    const uint32_t max_slots = static_cast<uint32_t>(r->host_slot_seq_lens.size());
    const uint32_t H_loc     = r->cfg.kda_num_heads / r->init_cfg.world_size;
    const uint32_t D         = r->cfg.kda_head_dim;
    const size_t ssm_per_ly  = static_cast<size_t>(H_loc) * D * D;
    const size_t tot_elems   = static_cast<size_t>(L_kda) * ssm_per_ly;
    if (tot_elems == 0u) return false;

    out_ssm_f32.resize(tot_elems);
    cudaStream_t cstream = r->streams.compute_stream();

    if (token_pos == -2) {
        /* Reconstruct verify-stage in-flight leaf state for `leaf_idx` on GPU! */
        const uint32_t wn = r->last_verify_slot_nodes[slot];
        const uint32_t br = r->last_verify_slot_base_row[slot];
        if (leaf_idx < 0 || static_cast<uint32_t>(leaf_idx) >= wn) return false;

        uint16_t rev[32]{};
        uint32_t tau = 0u;
        int32_t cur = static_cast<int32_t>(br) + leaf_idx;
        while (cur >= static_cast<int32_t>(br) && tau < 32u) {
            rev[tau++] = static_cast<uint16_t>(cur - static_cast<int32_t>(br));
            const int16_t p = r->last_verify_parents[static_cast<size_t>(cur)];
            cur = (p < 0) ? -1 : static_cast<int32_t>(p);
        }
        auto* h_path = reinterpret_cast<uint16_t*>(r->h_coll_tx);
        for (uint32_t i = 0u; i < tau; ++i) h_path[i] = rev[tau - 1u - i];

        DeviceWeightSlabAllocator tmp;
        if (!tmp.allocate(tot_elems * sizeof(float), r->device_ordinal, r->uma_floor)) return false;
        auto* d_out = static_cast<float*>(tmp.data());
        const dim3 grid(L_kda, H_loc, 1u);
        S16_LAUNCH_KERNEL(
            s16_kda_reconstruct_leaf_ssm_probe_kernel, grid, 128u, 0u, cstream,
            r->d_kda_ssm_state, r->d_delta_k_bf16, r->d_delta_v_bf16,
            r->d_delta_g_bf16, r->d_delta_beta_f32, h_path, d_out,
            slot, br, tau, L_kda, max_slots, r->delta_pool_rows, H_loc, D);
        (void)rt::memcpy_d2h_async(out_ssm_f32.data(), d_out, tot_elems * sizeof(float), cstream);
        return rt::stream_sync(cstream) == cudaSuccess;
    }

    for (uint32_t ko = 0u; ko < L_kda; ++ko) {
        const float* src =
            r->d_kda_ssm_state + (static_cast<size_t>(ko) * max_slots + slot) * ssm_per_ly;
        (void)rt::memcpy_d2h_async(
            out_ssm_f32.data() + static_cast<size_t>(ko) * ssm_per_ly,
            src, ssm_per_ly * sizeof(float), cstream);
    }
    return rt::stream_sync(cstream) == cudaSuccess;
}

uint64_t vt_allocated_device_bytes(const GpuRunnerHandle* r) noexcept {
    if (!r) return 0ULL;
    uint64_t b = 0ULL;
    b += r->main_weight_slab.size();
    b += r->dspark_weight_slab.size();
    b += r->aux_weight_slab.size();
    b += r->mla_fallback_slab.size() + r->mla_elastic_vmm.mapped_bytes();
    b += r->dsa_fallback_slab.size() + r->dsa_elastic_vmm.mapped_bytes();
    b += r->state_slab.size();
    b += r->act_slab.size();
    b += r->dsa_score_slab.size();
    b += r->coll_numa_slab.size();
    for (const auto& sv : r->slot_visuals) b += sv.slab.size();
    return b;
}

void vt_query_step_timing_us(
    const GpuRunnerHandle* r,
    float& out_gpu_compute_us,
    float& out_rdma_coll_us) noexcept
{
    if (!r) {
        out_gpu_compute_us = 0.0f;
        out_rdma_coll_us   = 0.0f;
        return;
    }
    out_gpu_compute_us = r->last_gpu_compute_us;
    out_rdma_coll_us   = r->last_rdma_coll_us;
}

const GpuBackendVtable kCudaGpuVtable = []() noexcept {
    GpuBackendVtable vt{};
    vt.abi_magic                       = 0x53313647u;
    vt.alloc_coherent_direct_mr_slab   = vt_alloc_coherent_direct_mr_slab;
    vt.free_coherent_direct_mr_slab    = vt_free_coherent_direct_mr_slab;
    vt.create_runner_and_load_weights  = vt_create_runner_and_load_weights;
    vt.bind_fabric_and_alloc_state     = vt_bind_fabric_and_alloc_state;
    vt.destroy_runner                  = vt_destroy_runner;
    vt.reset_slot                      = vt_reset_slot;
    vt.sync_slot_pages_and_cow         = vt_sync_slot_pages_and_cow;
    vt.update_slot_seq_len             = vt_update_slot_seq_len;
    vt.commit_tree_truncation          = vt_commit_tree_truncation;
    vt.capture_kda_snapshot            = vt_capture_kda_snapshot;
    vt.restore_kda_snapshot            = vt_restore_kda_snapshot;
    vt.encode_vision_into_slot         = vt_encode_vision_into_slot;
    vt.execute_forward                 = vt_execute_forward;
    vt.verify_trees_sharded_gpu        = vt_verify_trees_sharded_gpu;
    vt.run_dspark_draft_gpu            = vt_run_dspark_draft_gpu;
    vt.read_kda_ssm_probe              = vt_read_kda_ssm_probe;
    vt.allocated_device_bytes          = vt_allocated_device_bytes;
    vt.query_step_timing_us            = vt_query_step_timing_us;
    return vt;
}();

struct AutoRegisterCudaBackend {
    AutoRegisterCudaBackend() noexcept {
        register_gpu_backend_vtable(&kCudaGpuVtable);
    }
};

const AutoRegisterCudaBackend kAutoRegisterInstance{};

} // namespace
} // namespace s16::gpu_engine

extern "C" const s16::gpu_engine::GpuBackendVtable* s16_get_cuda_gpu_backend_vtable(void) {
    return &s16::gpu_engine::kCudaGpuVtable;
}

#endif /* S16_CUDA_DEVICE_COMPILATION */

