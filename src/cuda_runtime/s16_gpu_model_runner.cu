#include "s16_gpu_engine.cuh"
#include "s16_gpu_startup.hpp"
#include "s16_graph_cache.hpp"
#include "s16_ep2_shuffle.hpp"
#include "s16_decode_limits.hpp"
#include "s16_boundary_profile.hpp"
#ifdef S16_DIRECT
#include "s16_direct_coherency.hpp"
#endif

#if S16_CUDA_DEVICE_COMPILATION

#include <algorithm>
#include <array>
#include <bit>
#include <chrono>
#include <cmath>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <limits>
#include <map>
#include <memory>
#include <numeric>
#include <span>
#include <string>
#include <tuple>
#include <type_traits>
#include <vector>

namespace s16::gpu_engine {

using cuda_runtime::CoherentHostNumaDirectMrAllocator;
using cuda_runtime::DeviceWeightSlabAllocator;
using cuda_runtime::ElasticOwnerCacheVmmAllocator;
using cuda_runtime::S16CudaMultiStreamRuntime;

inline constexpr size_t kGpuAlignBytes = 256u;

// Keep the two writers and the per-launch metadata on separate cache lines.
// Direct always uses a separate default-cacheability page for the doorbell.
struct GpuCpuDoorbell {
    alignas(128) uint64_t gpu_ready_seq;
    alignas(128) uint64_t cpu_done_seq;
    alignas(128) uint64_t run_base_seq;
    uint32_t abort_flag;
};
static_assert(sizeof(GpuCpuDoorbell) <= 4096u);
constexpr uint32_t kDoorbellStride = 1024u;

namespace {
#ifdef __CUDACC__
// Only for standalone doorbell kernels. The preceding compute-stream kernel
// has completed all staging writes before this system-scope release.
__device__ __forceinline__ void s16_doorbell_publish_ready(GpuCpuDoorbell* db, uint64_t target) {
    asm volatile("st.release.sys.global.u64 [%0], %1;" :: "l"(&db->gpu_ready_seq), "l"(target) : "memory");
}

__device__ __forceinline__ void s16_doorbell_wait_done(const GpuCpuDoorbell* db, uint64_t target) {
    uint32_t spins = 0u;
    while (s16_sys_load_acquire_u64(&db->cpu_done_seq) < target) {
        if (((++spins) & 255u) == 0u && s16_ldcv_u32(&db->abort_flag)) return;
        if (spins < 512u) {
            asm volatile("nanosleep.u32 16;");
        } else {
            asm volatile("nanosleep.u32 32;");
        }
    }
}
#endif

__global__ void s16_gpu_doorbell_handoff_kernel(GpuCpuDoorbell* db, uint32_t step_offset) {
    if (threadIdx.x != 0u || blockIdx.x != 0u || db == nullptr) return;
#ifdef __CUDACC__
    const uint64_t target = s16_sys_load_acquire_u64(&db->run_base_seq) + step_offset;
    s16_doorbell_publish_ready(db, target);
    s16_doorbell_wait_done(db, target);
#else
    (void)step_offset;
#endif
}

__global__ void s16_gpu_doorbell_signal_only_kernel(GpuCpuDoorbell* db, uint32_t step_offset) {
    if (threadIdx.x != 0u || blockIdx.x != 0u || db == nullptr) return;
#ifdef __CUDACC__
    const uint64_t base = s16_sys_load_acquire_u64(&db->run_base_seq);
    const uint64_t target = base + step_offset;
    s16_doorbell_publish_ready(db, target);
#else
    (void)step_offset;
#endif
}

__global__ void s16_gpu_doorbell_wait_only_kernel(GpuCpuDoorbell* db, uint32_t step_offset) {
    if (threadIdx.x != 0u || blockIdx.x != 0u || db == nullptr) return;
#ifdef __CUDACC__
    const uint64_t base = s16_sys_load_acquire_u64(&db->run_base_seq);
    const uint64_t target = base + step_offset;
    s16_doorbell_wait_done(db, target);
#else
    (void)step_offset;
#endif
}

} // namespace

enum class ForwardOp : uint8_t {
    ReduceF32, ReduceBF16, ReduceToBF16, ScatterBF16, PairGather, SpGather, RoutedGather,
    SpAllToAll, AllToAll, OwnerGather, OwnerScatter, OwnerBroadcast
};

enum class ForwardStage : uint8_t { Embed, Kda, Mla, Ffn, Dspark };

struct ForwardCollective {
    ForwardOp op;
    size_t count;  // Elements for reductions, bytes per rank for gathers and scatters.
    uint32_t mla_ordinal;
    ForwardStage stage;
    size_t routed_offset = 0u; // Retained across graph replay.
};

struct WholePassGraph {
    cudaGraphExec_t exec = nullptr;
    std::vector<ForwardCollective> steps;
    uint64_t last_use = 0;
    size_t pinned_bytes = 0;

    WholePassGraph() = default;
    WholePassGraph(const WholePassGraph&) = delete;
    WholePassGraph& operator=(const WholePassGraph&) = delete;
    ~WholePassGraph() {
        if (exec) (void)cudaGraphExecDestroy(exec);
    }
};

constexpr size_t align_up_sz(size_t v, size_t a = kGpuAlignBytes) noexcept {
    return ((v + a - 1u) / a) * a;
}

namespace {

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

__device__ __forceinline__ bool s16_aligned16(const void* ptr)
{
    return (reinterpret_cast<uintptr_t>(ptr) & 15u) == 0u;
}

__device__ __forceinline__ float4 s16_unpack_bf16x4(uint2 v)
{
    return make_float4(bits_to_f32_hd(v.x << 16u), bits_to_f32_hd(v.x & 0xffff0000u),
                       bits_to_f32_hd(v.y << 16u), bits_to_f32_hd(v.y & 0xffff0000u));
}

__device__ __forceinline__ uint2 s16_pack_bf16x4(float4 v)
{
    // Match the scalar conversion, including ties and quiet NaN payloads.
    return make_uint2(bf16_t::from_float(v.x).bits | (uint32_t{bf16_t::from_float(v.y).bits} << 16u),
                      bf16_t::from_float(v.z).bits | (uint32_t{bf16_t::from_float(v.w).bits} << 16u));
}

// With unaligned buffers the scalar loop covers all elements in grid strides.
inline uint32_t s16_vec4_blocks(size_t n)
{
    const size_t threads = (n & 3u) == 0u ? n / 4u : n;
    return static_cast<uint32_t>((threads + 255u) / 256u);
}

/* Converts BF16 -> FP32 or FP32 -> BF16 across N elements */
__global__ void s16_cast_f32_to_bf16_kernel(
    const float* __restrict__ src,
    bf16_t* __restrict__ dst,
    size_t n)
{
    const size_t idx    = static_cast<size_t>(blockIdx.x) * blockDim.x + threadIdx.x;
    const size_t stride = static_cast<size_t>(gridDim.x) * blockDim.x;
    if ((n & 3u) == 0u && s16_aligned16(src) && s16_aligned16(dst)) {
        for (size_t i = idx; i < n / 4u; i += stride) {
            reinterpret_cast<uint2*>(dst)[i] = s16_pack_bf16x4(reinterpret_cast<const float4*>(src)[i]);
        }
        return;
    }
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
    if ((n & 3u) == 0u && s16_aligned16(src) && s16_aligned16(dst)) {
        for (size_t i = idx; i < n / 4u; i += stride) {
            reinterpret_cast<float4*>(dst)[i] = s16_unpack_bf16x4(reinterpret_cast<const uint2*>(src)[i]);
        }
        return;
    }
    for (size_t i = idx; i < n; i += stride) {
        dst[i] = src[i].to_float();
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

/* Transposes PAIR_AG16 gathered `[W, M, C_loc]` BF16 -> row-major `[M, W * C_loc]` BF16 */
// Each nibble maps an output slice to an input slice. Queries fan out
// to the two scorers at each island position. Top-k rows take the inverse
// permutation on decode, discarding the duplicate from the other island.
__global__ void s16_dsa_route_slices_kernel(
    const uint4* __restrict__ src, uint4* __restrict__ dst, uint64_t sources,
    uint32_t slice, uint32_t input_count, uint32_t output_count)
{
    const uint32_t i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i >= output_count) return;
    const uint32_t p = i / slice;
    const uint32_t j = ((sources >> (4u * p)) & 15u) * slice + i % slice;
    dst[i] = j < input_count ? src[j] : uint4{};
}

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

// Derive every checkpoint from the same pre-pass history. Write live
// state last, so a 1- or 2-token warm tail can still read old history.
__global__ void s16_kda_update_prefill_conv_hist_kernel(
    const bf16_t* __restrict__ q_raw,
    const bf16_t* __restrict__ k_raw,
    const bf16_t* __restrict__ v_raw,
    bf16_t* __restrict__ conv_layer,
    bf16_t* __restrict__ snap_layer,
    const PrefillSpan* __restrict__ spans,
    uint32_t layers, uint32_t proj_dim)
{
    const uint32_t c = blockIdx.x * blockDim.x + threadIdx.x;
    if (c >= proj_dim) return;
    const PrefillSpan& span = spans[blockIdx.y];
    const size_t stride = 9u * proj_dim;
    const bf16_t* srcs[3] = {q_raw, k_raw, v_raw};
    for (uint32_t ch = 0; ch < 3u; ++ch) {
        const size_t col = static_cast<size_t>(ch) * 3u * proj_dim + c;
        bf16_t* live = conv_layer + span.slot * stride + col;
        for (uint32_t j = 0; j <= 3u; ++j) {
            const bool snap = j < 3u && span.snap_rows[j];
            const uint32_t end = snap ? span.snap_rows[j] : span.count;
            bf16_t* dst = snap ? snap_layer + span.snap_ids[j] * layers * stride + col : live;
            #pragma unroll
            for (uint32_t t = 0; t < 3u; ++t) {
                const uint32_t k = end + t;
                dst[t * proj_dim] = k < 3u ? live[k * proj_dim] :
                    srcs[ch][static_cast<size_t>(span.first + k - 3u) * proj_dim + c];
            }
            if (!snap) break;
        }
    }
}

// Each rank emits a contiguous range of rows, with zeroed padding at
// the end. Gather planes in one packet so router ids and FP32 weights
// always travel with the activation that produced them.
__global__ void s16_sp_unpack_hidden_kernel(
    const uint8_t* __restrict__ input, uint32_t local, uint32_t h, uint32_t k,
    bf16_t* __restrict__ bf, fp8_e4m3_t* __restrict__ fp, ue8m0_t* __restrict__ scales,
    uint16_t* __restrict__ ids, float* __restrict__ weights)
{
    const uint32_t row = blockIdx.y;
    const uint32_t i = row % local;
    const uint32_t v = blockIdx.x * blockDim.x + threadIdx.x;
    const uint32_t width = fp ? h : 2u * h;
    const uint32_t hidden = width + (fp ? h / 32u : 0u);
    const size_t stride = static_cast<size_t>(local) * (hidden + k * 6u);
    const uint8_t* src = input + (row / local) * stride;
    if (v < width / 16u) {
        auto* dst = fp ? reinterpret_cast<uint4*>(fp) : reinterpret_cast<uint4*>(bf);
        dst[row * (width / 16u) + v] = reinterpret_cast<const uint4*>(src)[i * (width / 16u) + v];
    }
    if (fp && v < h / 512u) {
        reinterpret_cast<uint4*>(scales)[row * (h / 512u) + v] =
            reinterpret_cast<const uint4*>(src + local * width)[i * (h / 512u) + v];
    }
    src += local * hidden;
    if (v < k) {
        ids[row * k + v] = reinterpret_cast<const uint16_t*>(src)[i * k + v];
        weights[row * k + v] = reinterpret_cast<const float*>(src + local * k * 2u)[i * k + v];
    }
}

// A shard can span two taps. Flatten the five planes in the
// same order as the FC weights, then send one packet per destination.
__global__ void s16_sp_pack_taps_kernel(
    const bf16_t* __restrict__ planar, bf16_t* __restrict__ packets,
    uint32_t rows, uint32_t local, uint32_t valid, uint32_t h, uint32_t shard)
{
    const uint32_t v = blockIdx.x * blockDim.x + threadIdx.x;
    if (v >= shard / 8u) return;
    const uint32_t row = blockIdx.y;
    const uint32_t dest = blockIdx.z;
    const uint32_t col = dest * shard + v * 8u;
    const size_t src = kernels::sp_tap_element(rows, row, h, col);
    const size_t dst = kernels::sp_packet_row(dest, local, row) * (shard / 8u) + v;
    reinterpret_cast<uint4*>(packets)[dst] = row < valid
        ? *reinterpret_cast<const uint4*>(planar + src) : make_uint4(0u, 0u, 0u, 0u);
}

// Each sender owns consecutive rows. Source-major RX is already in global
// row order. A 232-byte record can be eight-byte but not 16-byte aligned.
__global__ void s16_sp_unpack_latent_kernel(
    const uint8_t* __restrict__ input, uint32_t width,
    fp8_e4m3_t* __restrict__ fp, ue8m0_t* __restrict__ scales)
{
    const uint32_t row = blockIdx.x;
    const uint32_t t = threadIdx.x;
    const uint32_t stride = kernels::sp_latent_bytes(width) - width;
    const uint8_t* src = input + size_t(row) * (width + stride);
    for (uint32_t i = t; i < width / 4u; i += blockDim.x) {
        reinterpret_cast<uint32_t*>(fp + size_t(row) * width)[i] =
            reinterpret_cast<const uint32_t*>(src)[i];
    }
    for (uint32_t i = t; i < stride / 4u; i += blockDim.x) {
        reinterpret_cast<uint32_t*>(scales + size_t(row) * stride)[i] =
            reinterpret_cast<const uint32_t*>(src + width)[i];
    }
}

__global__ void s16_sp_unpack_final_kernel(
    const bf16_t* __restrict__ input, const PrefillSpan* __restrict__ spans,
    uint32_t rows, uint32_t local, uint32_t n, uint32_t h,
    bf16_t* __restrict__ tail)
{
    const uint32_t row = blockIdx.y;
    const uint32_t col = blockIdx.x * blockDim.x + threadIdx.x;
    if (col >= h / 8u) return;
    const uint32_t stride = min(local, n);
    const auto* src = reinterpret_cast<const uint4*>(input);
    if (row < n) {
        const uint32_t last = spans[row].first + spans[row].count - 1u;
        const uint32_t base = last / local * local;
        const uint32_t valid = min(local, rows - base);
        const uint32_t idx = last / local * stride + (n <= valid ? row : last - base);
        reinterpret_cast<uint4*>(tail)[row * (h / 8u) + col] = src[idx * (h / 8u) + col];
    }
}

__global__ void s16_prefill_tail_kernel(
    const bf16_t* __restrict__ hidden, const PrefillSpan* __restrict__ spans,
    const WireRowMeta* __restrict__ rows, bf16_t* __restrict__ tail,
    uint32_t* __restrict__ lengths, uint32_t h)
{
    const uint32_t i = blockIdx.y;
    const uint32_t col = threadIdx.x + blockIdx.x * blockDim.x;
    const PrefillSpan& span = spans[i];
    const uint32_t row = span.first + span.count - 1u;
    if (!col) lengths[span.slot] = static_cast<uint32_t>(rows[row].pos + 1);
    if (col < h && tail) tail[static_cast<size_t>(i) * h + col] = hidden[static_cast<size_t>(row) * h + col];
}

__global__ void s16_prefill_pack_taps_kernel(
    const bf16_t* __restrict__ taps, const kernels::DsparkRow* __restrict__ rows,
    bf16_t* __restrict__ packed, uint32_t width, uint32_t offset, uint32_t local)
{
    const uint32_t col = threadIdx.x + blockIdx.x * blockDim.x;
    const uint32_t i = blockIdx.y;
    if (col < local) packed[static_cast<size_t>(i) * local + col] =
        taps[static_cast<size_t>(rows[i].local_row) * width + offset + col];
}

__device__ __forceinline__ float s16_as_f32(float v) { return v; }
__device__ __forceinline__ float s16_as_f32(bf16_t v) { return v.to_float(); }

__device__ __forceinline__ float s16_accumulate_sq4(float sq, float4 x)
{
    sq += x.x * x.x;
    sq += x.y * x.y;
    sq += x.z * x.z;
    sq += x.w * x.w;
    return sq;
}

__device__ __forceinline__ uint2 s16_normalize4(float4 x, float inv, uint2 weight)
{
    const float4 w = s16_unpack_bf16x4(weight);
    return s16_pack_bf16x4(make_float4(x.x * inv * w.x, x.y * inv * w.y,
                                      x.z * inv * w.z, x.w * inv * w.w));
}

// Normalize a full row or just its local output columns. The vector path
// accumulates consecutive values per thread in the same order for every row.
template <typename InT>
__device__ __forceinline__ void s16_rmsnorm_to_slice(
    const InT* src, const bf16_t* weight, bf16_t* dst,
    uint32_t dim, uint32_t offset, uint32_t local_cols, float eps, bool aligned,
    fp8_e4m3_t* fp, ue8m0_t* sc, uint32_t row, uint32_t rows, uint32_t shard_cols)
{
    constexpr bool bf16_input = std::is_same_v<InT, bf16_t>;
    constexpr uint32_t width = bf16_input ? 8u : 4u;
    const uint32_t tid = threadIdx.x;
    float sq = 0.0f;
    const bool vectorized = aligned && ((dim | offset | local_cols) & (width - 1u)) == 0u;
    if (vectorized) {
        for (uint32_t i = tid; i < dim / width; i += blockDim.x) {
            if constexpr (bf16_input) {
                const uint4 x = reinterpret_cast<const uint4*>(src)[i];
                sq = s16_accumulate_sq4(sq, s16_unpack_bf16x4(make_uint2(x.x, x.y)));
                sq = s16_accumulate_sq4(sq, s16_unpack_bf16x4(make_uint2(x.z, x.w)));
            } else {
                sq = s16_accumulate_sq4(sq, reinterpret_cast<const float4*>(src)[i]);
            }
        }
    } else {
        for (uint32_t d = tid; d < dim; d += blockDim.x) {
            const float v = s16_as_f32(src[d]);
            sq += v * v;
        }
    }
    // Preserve the input reduction order even when each warp switches to
    // one contiguous 32-column quantization block for the output.
    const float inv = sm121::inv_rms_256(sq, dim, eps);
    if (vectorized && !fp) {
        for (uint32_t i = tid; i < local_cols / width; i += blockDim.x) {
            const uint32_t j = offset / width + i;
            if constexpr (bf16_input) {
                const uint4 x = reinterpret_cast<const uint4*>(src)[j];
                const uint4 w = reinterpret_cast<const uint4*>(weight)[j];
                const uint2 lo = s16_normalize4(
                    s16_unpack_bf16x4(make_uint2(x.x, x.y)), inv, make_uint2(w.x, w.y));
                const uint2 hi = s16_normalize4(
                    s16_unpack_bf16x4(make_uint2(x.z, x.w)), inv, make_uint2(w.z, w.w));
                reinterpret_cast<uint4*>(dst)[i] = make_uint4(lo.x, lo.y, hi.x, hi.y);
            } else {
                const float4 x = reinterpret_cast<const float4*>(src)[j];
                const uint2 w = reinterpret_cast<const uint2*>(weight)[j];
                reinterpret_cast<uint2*>(dst)[i] = s16_normalize4(x, inv, w);
            }
        }
        return;
    }
    for (uint32_t c = tid; c < local_cols; c += blockDim.x) {
        const uint32_t d = offset + c;
        const bf16_t value = bf16_t::from_float(s16_as_f32(src[d]) * inv * weight[d].to_float());
        if (dst) dst[c] = value;
        if (shard_cols) {
            const uint32_t stride = kernels::sp_latent_bytes(shard_cols);
            const size_t record = kernels::sp_packet_row(c / shard_cols, rows, row);
            auto* data = fp + record * stride;
            sm121::warp_store_bf16_mxfp8_rm(value, data, reinterpret_cast<ue8m0_t*>(data + shard_cols),
                                            0u, c % shard_cols, shard_cols);
        } else if (fp) {
            sm121::warp_store_bf16_mxfp8_rm(value, fp, sc, row, c, local_cols);
        }
    }
}

/* Row-wise BF16 RMSNorm (supports in-place `x_in == y_out` for `dspark` & `mm_post_norm`) */
__global__ void s16_rmsnorm_bf16_rows_kernel(
    const bf16_t* x_in,
    const bf16_t* __restrict__ weight,
    bf16_t* y_out,
    uint32_t num_rows,
    uint32_t dim,
    float eps,
    fp8_e4m3_t* fp = nullptr, ue8m0_t* sc = nullptr)
{
    const uint32_t r = blockIdx.x;
    if (r >= num_rows) return;
    const size_t base = static_cast<size_t>(r) * dim;
    const bool aligned = s16_aligned16(x_in) && s16_aligned16(weight) && s16_aligned16(y_out);
    s16_rmsnorm_to_slice(x_in + base, weight, y_out ? y_out + base : nullptr,
                         dim, 0u, dim, eps, aligned, fp, sc, r, num_rows, 0u);
}

__global__ void s16_transpose_ag16_rmsnorm_bf16_kernel(
    const bf16_t* __restrict__ gathered,
    const bf16_t* __restrict__ weight,
    bf16_t* __restrict__ out,
    uint32_t rows, uint32_t dim, uint32_t local_cols, float eps,
    fp8_e4m3_t* fp, ue8m0_t* sc, bool match_replica)
{
    const uint32_t row = blockIdx.x;
    if (row >= rows) return;
    // Reassemble one contiguous row. Sharded production Q-A uses the
    // replica's eight BF16 values per lane. Legacy fixtures keep scalar RMS.
    S16_EXTERN_SHARED_BYTES(storage);
    auto* values = reinterpret_cast<bf16_t*>(storage);
    const bool aligned = match_replica && s16_aligned16(weight) && s16_aligned16(out);
    if (aligned && s16_aligned16(gathered) && !(local_cols & 7u)) {
        for (uint32_t d = threadIdx.x * 8u; d < dim; d += blockDim.x * 8u) {
            const size_t idx = (size_t(d / local_cols) * rows + row) * local_cols + d % local_cols;
            *reinterpret_cast<uint4*>(values + d) = *reinterpret_cast<const uint4*>(gathered + idx);
        }
    } else {
        for (uint32_t d = threadIdx.x; d < dim; d += blockDim.x)
            values[d] = gathered[(size_t(d / local_cols) * rows + row) * local_cols + d % local_cols];
    }
    __syncthreads();
    s16_rmsnorm_to_slice(values, weight, out ? out + size_t(row) * dim : nullptr,
                         dim, 0u, dim, eps, aligned, fp, sc, row, rows, 0u);
}

template <typename InT>
__global__ void s16_moe_rmsnorm3584_to_local_slice_kernel(
    const InT* __restrict__ reduced,
    const bf16_t* __restrict__ weight,
    bf16_t* __restrict__ out,
    uint32_t rows, uint32_t dim, uint32_t offset, uint32_t local_cols, float eps,
    fp8_e4m3_t* fp, ue8m0_t* sc, uint32_t shard_cols)
{
    const uint32_t row = blockIdx.x;
    if (row >= rows) return;
    const InT* src = reduced + static_cast<size_t>(row) * dim;
    bf16_t* dst = out ? out + static_cast<size_t>(row) * local_cols : nullptr;
    const bool aligned = s16_aligned16(reduced) && s16_aligned16(weight) && s16_aligned16(out);
    s16_rmsnorm_to_slice(src, weight, dst, dim, offset, local_cols, eps, aligned,
                         fp, sc, row, rows, shard_cols);
}

/* Builds exact causal / tree-ancestor physical KV slot list `[num_rows, index_topk]` when
 * `vis_len <= index_topk` (`<= 2048`), plus physical `write_kv_slots[num_rows]` */
__global__ void s16_build_mla_write_and_short_phys_topk_kernel(
    const WireRowMeta* __restrict__ rows,
    const uint32_t* __restrict__ slot_page_tables, /* [max_slots, max_pages_per_slot] */
    const uint32_t* __restrict__ slot_seq_lens,    /* [max_slots] */
    int32_t* __restrict__ out_write_kv_slots,      /* [num_rows] */
    int32_t* __restrict__ out_phys_topk,           /* [num_rows, index_topk] */
    uint32_t* __restrict__ out_row_need_long_dsa,  /* [num_rows] vis_len if long, else 0 */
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

__global__ void s16_mla_kv_rmsnorm_pack_656b_local_kernel(
    const bf16_t* __restrict__ kv_a_raw_bf16,
    const bf16_t* __restrict__ kv_a_ln_weight,
    MlaFp8TokenEntry* __restrict__ mla_kv_pool,
    const int32_t* __restrict__ write_kv_slots,
    uint32_t num_queries,
    uint32_t kv_lora_rank,
    uint32_t qk_pe_dim,
    float eps, uint32_t capacity)
{
    __shared__ float sm_warp_sq[8];
    __shared__ float sm_inv_rms;
    __shared__ float sm_blk_amax[4][4];
    __shared__ float sm_blk_scale[4];

    const uint32_t q = blockIdx.x;
    if (q >= num_queries) return;

    const int32_t dst_slot = (write_kv_slots != nullptr) ? write_kv_slots[q] : static_cast<int32_t>(q);
    if (dst_slot < 0 || static_cast<uint32_t>(dst_slot) >= capacity) return;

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

/* Fused `SiTU(4.0, 25.0)` activation over concatenated `[M, 2 * I_loc]` (or separate gate/up) */
__global__ void s16_situ_and_mul_bf16_kernel(
    const bf16_t* __restrict__ gate_in,
    const bf16_t* __restrict__ up_in,
    bf16_t* __restrict__ out_bf16,
    uint32_t num_rows,
    uint32_t inter_dim,
    uint32_t in_row_stride,
    float beta,
    float linear_beta,
    fp8_e4m3_t* fp, ue8m0_t* sc)
{
    const uint32_t r = blockIdx.y;
    const uint32_t c = blockIdx.x * blockDim.x + threadIdx.x;
    if (r >= num_rows || c >= inter_dim) return;

    const float g = gate_in[static_cast<size_t>(r) * in_row_stride + c].to_float();
    const float u = up_in[static_cast<size_t>(r) * in_row_stride + c].to_float();
    const auto value = bf16_t::from_float(sm121::situ_f32(g, u, beta, linear_beta));
    if (out_bf16) out_bf16[static_cast<size_t>(r) * inter_dim + c] = value;
    if (fp) sm121::warp_store_bf16_mxfp8_rm(value, fp, sc, r, c, inter_dim);
}

// nvcc -arch=sm_121a also emits generic compute_121 PTX. Only the
// architecture-specific image supports the packed UE8M0 conversion.
__device__ __forceinline__ void s16_quantize_moe_block32(float v, uint8_t& q, uint8_t& scale) {
#if defined(__CUDA_ARCH__) && !defined(__CUDA_ARCH_FEAT_SM121_ALL)
    scale = ue8m0_t::from_amax_for_e4m3(sm121::warp_amax_f32(v)).bits;
    q = scale == 0xffu ? 0x7fu : sm121::f32_to_e4m3_rn_sat_ptx(v * sm121::ue8m0_inv_scale_f32(scale));
#else
    sm121::warp_quantize_block32_mxfp8(v, q, scale);
#endif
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
    s16_quantize_moe_block32(val, q_bits, sc_bits);
    out_fp8[elem_off] = sm121::dev_fp8_from_bits(q_bits);
    if (ln == 0u) {
        out_scales_rm[static_cast<size_t>(r) * total_kb + kb] = sm121::dev_ue8m0_from_bits(sc_bits);
    }
}

// The local down projection ends on a block32 boundary. Keep the BF16
// rounding performed by the ordinary split before computing MXFP8 scales.
// A null router_logits appends this rank's FP32 gate shard to the payload.
// The scale plane can end at any byte (231 bytes per row on K3.1).
__global__ void s16_split_moe_quantize_local_kernel(
    const float* __restrict__ projected,
    const float* __restrict__ separate_gate,
    uint8_t* __restrict__ payload,
    float* __restrict__ router_logits,
    uint32_t rows, uint32_t local_cols, uint32_t experts)
{
    const uint32_t row = blockIdx.y;
    const uint32_t col = blockIdx.x * blockDim.x + threadIdx.x;
    const uint32_t width = local_cols + experts;
    if (row >= rows || col >= width) return;
    const float value = separate_gate
        ? (col < local_cols ? projected[static_cast<size_t>(row) * local_cols + col]
                            : separate_gate[static_cast<size_t>(row) * experts + col - local_cols])
        : projected[static_cast<size_t>(row) * width + col];
    if (col >= local_cols) {
        const size_t idx = static_cast<size_t>(row) * experts + col - local_cols;
        if (router_logits) {
            router_logits[idx] = value;
        } else {
            const size_t elems = static_cast<size_t>(rows) * local_cols;
            uint8_t* dst = payload + elems + (elems >> 5u) + idx * sizeof(float);
            const uint32_t bits = f32_to_bits_hd(value);
            #pragma unroll
            for (uint32_t b = 0; b < sizeof(float); ++b) dst[b] = static_cast<uint8_t>(bits >> (8u * b));
        }
        return;
    }
    uint8_t q = 0u, scale = 0u;
    s16_quantize_moe_block32(bf16_t::from_float(value).to_float(), q, scale);
    const size_t idx = static_cast<size_t>(row) * local_cols + col;
    payload[idx] = q;
    if ((col & 31u) == 0u) payload[static_cast<size_t>(rows) * local_cols + (idx >> 5u)] = scale;
}

// Each rank contributes E4M3, UE8M0 and optionally exact FP32 router logits.
// Transpose all planes directly to their respective row-major consumers.
__global__ void s16_transpose_ag16_mxfp8_kernel(
    const uint8_t* __restrict__ gathered,
    fp8_e4m3_t* __restrict__ out_fp8,
    ue8m0_t* __restrict__ out_scales,
    float* __restrict__ router_logits,
    uint32_t rows, uint32_t local_cols, uint32_t local_experts, uint32_t world)
{
    const uint32_t row = blockIdx.y;
    const uint32_t rank = blockIdx.z;
    const uint32_t col = blockIdx.x * blockDim.x + threadIdx.x;
    if (row >= rows || (col >= local_cols && col >= local_experts)) return;
    const size_t elems = static_cast<size_t>(rows) * local_cols;
    const size_t fp8_bytes = elems + (elems >> 5u);
    const uint8_t* payload = gathered + rank * (fp8_bytes + static_cast<size_t>(rows) * local_experts * sizeof(float));
    const size_t dst_shard = static_cast<size_t>(row) * world + rank;
    if (col < local_cols) {
        const size_t src = static_cast<size_t>(row) * local_cols + col;
        const size_t dst = dst_shard * local_cols + col;
        out_fp8[dst] = sm121::dev_fp8_from_bits(payload[src]);
        if ((col & 31u) == 0u) {
            out_scales[dst >> 5u] = sm121::dev_ue8m0_from_bits(payload[elems + (src >> 5u)]);
        }
    }
    if (col < local_experts) {
        const size_t src = static_cast<size_t>(row) * local_experts + col;
        const uint8_t* bytes = payload + fp8_bytes + src * sizeof(float);
        uint32_t bits = 0u;
        #pragma unroll
        for (uint32_t b = 0; b < sizeof(float); ++b) bits |= static_cast<uint32_t>(bytes[b]) << (8u * b);
        router_logits[dst_shard * local_experts + col] = bits_to_f32_hd(bits);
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

/* Sum both local FP32 contributions before the final hidden-state reduction. */
__global__ void s16_sum_ffn_partials_kernel(float* routed, const float* shared, size_t n) {
    const size_t i = static_cast<size_t>(blockIdx.x) * blockDim.x + threadIdx.x;
    if (i >= n) return;
    const float sum = routed[i] + shared[i];
    routed[i] = sum;
}

__global__ void s16_sum_ffn_partials_to_bf16_kernel(
    const float* __restrict__ routed, const float* __restrict__ shared,
    bf16_t* __restrict__ out, size_t n)
{
    const size_t idx = static_cast<size_t>(blockIdx.x) * blockDim.x + threadIdx.x;
    if ((n & 3u) == 0u && s16_aligned16(routed) && s16_aligned16(shared) && s16_aligned16(out)) {
        if (idx >= n / 4u) return;
        const float4 a = reinterpret_cast<const float4*>(routed)[idx];
        const float4 b = reinterpret_cast<const float4*>(shared)[idx];
        reinterpret_cast<uint2*>(out)[idx] =
            s16_pack_bf16x4(make_float4(a.x + b.x, a.y + b.y, a.z + b.z, a.w + b.w));
        return;
    }
    const size_t stride = static_cast<size_t>(gridDim.x) * blockDim.x;
    for (size_t i = idx; i < n; i += stride) {
        out[i] = bf16_t::from_float(routed[i] + shared[i]);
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
    if (u >= num_nodes) return;

    const uint32_t tid      = threadIdx.x; /* 256 threads */
    const uint32_t warp_id  = tid >> 5u;
    const uint32_t lane     = tid & 31u;

    if (tid == 0u && !d_tree_cmd) sm_anc[0] = -1;
    if (tid == 0u && d_tree_cmd) {
        const WireTreeCmd& tree = *d_tree_cmd;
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

// Pass 0 materializes masked, penalized scores before temperature scaling.
// Pass 1 consumes normalized scores only for residual verification modes.
__global__ void s16_sharded_nucleus_max_and_child_prob_kernel(
    const WireTreeCmd* __restrict__ d_tree_cmd,
    const float* __restrict__ local_logits,
    const uint32_t* __restrict__ base_gen_counts_loc,
    const uint32_t* __restrict__ grammar_allowed_bits,
    const uint8_t* __restrict__ node_grammar_armed,
    const uint8_t* __restrict__ node_grammar_any_glob,
    float* __restrict__ out_masked_scores,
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
        out_z = lv;
        return true;
    };

    if (mode == 0u) {
        float mx = -INFINITY;
        for (uint32_t vl = tid; vl < V_local; vl += blockDim.x) {
            float z = -INFINITY;
            if (eval_z(vl, z) && z > mx) mx = z;
            out_masked_scores[static_cast<size_t>(u) * V_local + vl] = z;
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

    const float tau_cut = (global_tau != nullptr)     ? global_tau[u]     : -INFINITY;
    const int32_t tie_c = (global_tie_id != nullptr)  ? global_tie_id[u]  : 0x7FFFFFFF;

    float ksum = 0.0f;
    for (uint32_t vl = tid; vl < V_local; vl += blockDim.x) {
        const float z = row_l[vl];
        if (!(z > -INFINITY)) continue;
        const int32_t gid = static_cast<int32_t>(vocab_offset + vl);
        if (!((z > tau_cut) || (z == tau_cut && gid <= tie_c))) continue;
        const float ev = expf(z);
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
    uint32_t dst_pid,
    MlaFp8TokenEntry* __restrict__ replica, uint32_t replica_pages)
{
    const uint32_t tok = blockIdx.x; /* 0..63 */
    if (tok >= kKvPageTokens) return;

    if (src_pid < replica_pages && dst_pid < replica_pages) {
        for (uint32_t i = 0; i + owned_mla_count < num_mla_layers; ++i) {
            const size_t base = static_cast<size_t>(i) * replica_pages * kKvPageTokens + tok;
            const auto* s = reinterpret_cast<const uint32_t*>(replica + base + src_pid * kKvPageTokens);
            auto* d = reinterpret_cast<uint32_t*>(replica + base + dst_pid * kKvPageTokens);
            for (uint32_t w = threadIdx.x; w < sizeof(MlaFp8TokenEntry) / 4u; w += blockDim.x) d[w] = s[w];
        }
    }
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

// Slot state is interleaved by layer. Reset the entire strided slice and
// its sequence length with one launch when a request finishes or cancels.
__global__ void s16_kda_clear_slot_kernel(
    float* __restrict__ ssm_pool, bf16_t* __restrict__ conv_pool,
    uint32_t* __restrict__ lengths, uint32_t slot, uint32_t max_slots,
    uint32_t ssm_per_layer, uint32_t conv_per_layer)
{
    const size_t state = static_cast<size_t>(blockIdx.y) * max_slots + slot;
    const uint32_t i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i < ssm_per_layer) ssm_pool[state * ssm_per_layer + i] = 0.0f;
    if (i < conv_per_layer) conv_pool[state * conv_per_layer + i] = bf16_t{};
    if (!i && !blockIdx.y) lengths[slot] = 0u;
}

/* Radix KDA snapshot copies at native state precision (strided across `[L_kda, max_slots]`) */
__global__ void s16_kda_snapshot_capture_kernel(
    const float* __restrict__ ssm_pool,  /* [L_kda, max_slots, ssm_per_layer] */
    const bf16_t* __restrict__ conv_pool,/* [L_kda, max_slots, conv_per_layer] */
    float* __restrict__ snap_ssm_f32,  /* [L_kda, ssm_per_layer] */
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
    float* s_dst = snap_ssm_f32 + static_cast<size_t>(ko) * ssm_per_layer;
    for (uint32_t i = blockIdx.x * blockDim.x + threadIdx.x;
         i < ssm_per_layer;
         i += gridDim.x * blockDim.x) {
        s_dst[i] = s_src[i];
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
    const float* __restrict__ snap_ssm_f32,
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

    const float* s_src = snap_ssm_f32 + static_cast<size_t>(ko) * ssm_per_layer;
    float* s_dst =
        ssm_pool + (static_cast<size_t>(ko) * max_slots + slot) * ssm_per_layer;
    for (uint32_t i = blockIdx.x * blockDim.x + threadIdx.x;
         i < ssm_per_layer;
         i += gridDim.x * blockDim.x) {
        s_dst[i] = s_src[i];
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
template <typename InT>
__global__ void s16_add_into_bf16_kernel(
    bf16_t* __restrict__ inout_bf16,
    const InT* __restrict__ delta,
    size_t n)
{
    const size_t idx    = static_cast<size_t>(blockIdx.x) * blockDim.x + threadIdx.x;
    const size_t stride = static_cast<size_t>(gridDim.x) * blockDim.x;
    for (size_t i = idx; i < n; i += stride) {
        inout_bf16[i] = bf16_t::from_float(inout_bf16[i].to_float() + s16_as_f32(delta[i]));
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
__global__ void s16_dspark_pack_pending_kernel(
    const kernels::DsparkRow* rows, const bf16_t* pending, bf16_t* packed, uint32_t width)
{
    const uint32_t d = blockIdx.x * blockDim.x + threadIdx.x;
    if (d >= width) return;
    const auto row = rows[blockIdx.y];
    const size_t src = static_cast<size_t>(row.slot) * kMaxWireTreeNodes + row.local_row;
    packed[static_cast<size_t>(blockIdx.y) * width + d] = pending[src * width + d];
}

// Each active request needs one anchor. The entire batch shares a mask row.
__global__ void s16_dspark_lookup_embed_f32_kernel(
    const bf16_t* embed_vocab_shard, float* out, const WireDsparkDraft* drafts,
    uint32_t count, int32_t pad_tok, uint32_t offset, uint32_t vocab, uint32_t hidden)
{
    const uint32_t d = blockIdx.x * blockDim.x + threadIdx.x;
    if (d >= hidden) return;
    const uint32_t t = blockIdx.y;
    const uint32_t token = static_cast<uint32_t>(t == count ? pad_tok : drafts[t].anchor_token);
    const uint32_t local = token - offset;
    out[static_cast<size_t>(t) * hidden + d] =
        local < vocab ? embed_vocab_shard[static_cast<size_t>(local) * hidden + d].to_float() : 0.0f;
}

__global__ void s16_dspark_seed_block_kernel(
    const float* embeddings, const kernels::DsparkRow* rows, bf16_t* blocks,
    uint32_t count, uint32_t hidden)
{
    const uint32_t d = blockIdx.x * blockDim.x + threadIdx.x;
    if (d >= hidden) return;
    const auto row = rows[blockIdx.y];
    // Each block starts with its own anchor in a shared proposal suffix.
    const uint32_t token = row.local_row % S16_DSPARK_BLOCK_SIZE == 0u ? row.request : count;
    blocks[static_cast<size_t>(blockIdx.y) * hidden + d] =
        bf16_t::from_float(embeddings[static_cast<size_t>(token) * hidden + d]);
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

__global__ void s16_dspark_advance_markov_kernel(
    const DsparkInlineTop2Pkt* __restrict__ all, DsparkTransition* __restrict__ transitions,
    DsparkRolloutState* __restrict__ states, DsparkCandidates* __restrict__ history,
    uint32_t rows, uint32_t width, uint32_t step, uint32_t depth, uint32_t world, uint32_t vocab)
{
    __shared__ DsparkCandidates scores[kDsparkMaxTransitionsPerSlot];
    const uint32_t i = blockIdx.x, lane = threadIdx.x;
    if (lane < width) {
        const uint32_t t = i * width + lane;
        if (!dspark_merge_markov(all, rows, t, world, scores[lane]))
            scores[lane] = {-1, -1, 0.0f, 0.0f, 0.0f};
        history[t] = scores[lane];
    }
    __syncwarp();
    if (lane || step + 1u >= depth) return;
    const uint32_t row = i * depth + step + 1u;
    // Continuation graphs have exactly one transition per slot at every depth.
    if (!states) {
        transitions[i] = {row, scores[0].first};
        return;
    }
    auto& state = states[i];
    if (!step) state = DsparkRolloutState{};
    const uint32_t fork = state.advance(scores, width - 1u, step, S16_DSPARK_BLOCK_SIZE - 1u, vocab);
    const uint32_t next = width < kDsparkMaxTransitionsPerSlot ? width + 1u : width;
    auto* dst = transitions + i * next;
    dst[0] = {row, scores[0].first};
    for (uint32_t f = 0; f + 1u < next; ++f) {
        const int32_t prev = fork == f ? scores[0].second :
            (state.lanes[f].branch ? scores[f + 1u].first : scores[0].first);
        dst[f + 1u] = {row, prev};
    }
}

// The host seeds the first aligned pairs before launching the graph.
static_assert(sizeof(DsparkTransition) == sizeof(uint64_t) && offsetof(DsparkTransition, previous) == 4u);
__device__ __forceinline__ DsparkTransition s16_dspark_load_transition(const DsparkTransition* ptr) {
#ifdef __CUDACC__
    const uint64_t bits = s16_sys_load_acquire_u64(reinterpret_cast<const uint64_t*>(ptr));
    return {static_cast<uint32_t>(bits), static_cast<int32_t>(bits >> 32u)};
#else
    return *ptr;
#endif
}

// One tile owns the strided vocabulary rows of one original reduction warp.
// This preserves the FP32 lane, warp and shard sum order exactly.
constexpr uint32_t kMarkovTiles = 8u;
constexpr uint32_t kMarkovThreads = 256u;
static_assert(kMarkovTiles * 32u == kMarkovThreads);

struct MarkovTop2 {
    int32_t id0, id1;
    float v0, v1;
};

struct MarkovScratch {
    float maximum[kMarkovTiles];
    float exp_sum[kMarkovTiles];
    MarkovTop2 top[kMarkovTiles];
};

__device__ __forceinline__ void s16_markov_push(MarkovTop2& p, int32_t id, float value) {
    if (value > p.v0 || (value == p.v0 && id < p.id0)) {
        p.id1 = p.id0; p.v1 = p.v0;
        p.id0 = id; p.v0 = value;
    } else if (value > p.v1 || (value == p.v1 && id < p.id1)) {
        p.id1 = id; p.v1 = value;
    }
}

// Publish all raw maxima before ranking. A tile-local top-p cutoff would
// discard the wrong Gumbel candidates, and rescaling independently rounded
// tile sums can change the shard normalizer by several ulps.
__global__ void s16_dspark_markov_logits_kernel(
    const DsparkTransition* active, const float* __restrict__ base,
    float* __restrict__ logits, MarkovScratch* __restrict__ scratch, uint32_t V_local)
{
    const uint32_t t = blockIdx.y, tile = blockIdx.x, tid = threadIdx.x;
    const size_t row = s16_dspark_load_transition(active + t).row;
    base += row * V_local;
    logits += static_cast<size_t>(t) * V_local;
    float mx = -INFINITY;
    const uint32_t first = (tid >> 5u) * kMarkovThreads + tile * 32u + (tid & 31u);
    for (uint32_t v = first; v < V_local; v += kMarkovTiles * kMarkovThreads) {
        const float value = base[v] + logits[v];
        logits[v] = value;
        mx = fmaxf(mx, value);
    }
    __shared__ float maxima[8];
    mx = sm121::warp_max_f32(mx);
    if (!(tid & 31u)) maxima[tid >> 5u] = mx;
    __syncthreads();
    if (!tid) {
        for (uint32_t w = 1u; w < 8u; ++w) mx = fmaxf(mx, maxima[w]);
        scratch[t].maximum[tile] = mx;
    }
}

__global__ void s16_dspark_local_markov_top2_and_conf_kernel(
    const DsparkTransition* active, const kernels::DsparkRow* __restrict__ rows,
    const WireDsparkDraft* __restrict__ drafts, const float* __restrict__ logits,
    MarkovScratch* __restrict__ scratch, uint32_t V_local, uint32_t vocab_offset)
{
    const uint32_t t = blockIdx.y, tile = blockIdx.x, tid = threadIdx.x;
    const uint32_t warp = tid >> 5u, lane = tid & 31u;
    const auto meta = rows[s16_dspark_load_transition(active + t).row];
    const auto& draft = drafts[meta.request];
    logits += static_cast<size_t>(t) * V_local;
    auto& partial = scratch[t];
    float mx = -INFINITY;
    #pragma unroll
    for (uint32_t i = 0u; i < kMarkovTiles; ++i) mx = fmaxf(mx, partial.maximum[i]);

    // 10,240 logits per rank take one pass. All eight warps evaluate the
    // expensive exp and Philox operations, then warp zero folds their
    // results in the original order. Larger single-rank shards use chunks.
    constexpr uint32_t stripes = 40u;
    __shared__ float terms[stripes * 32u];
    __shared__ MarkovTop2 winners[8];
    MarkovTop2 top{0, 0, -INFINITY, -INFINITY};
    float sum = 0.0f;
    for (uint32_t start = 0u; start < V_local; start += stripes * kMarkovThreads) {
        #pragma unroll 1
        for (uint32_t j = warp; j < stripes; j += 8u) {
            const uint32_t v = start + j * kMarkovThreads + tile * 32u + lane;
            float term = 0.0f;
            if (v < V_local) {
                const float raw = logits[v];
                const float score = dspark_rank_logit(draft, meta.pos, vocab_offset + v, raw, mx);
                s16_markov_push(top, static_cast<int32_t>(vocab_offset + v), score);
                if (std::isfinite(mx)) term = expf(raw - mx);
            }
            terms[j * 32u + lane] = term;
        }
        __syncthreads();
        if (!warp) {
            #pragma unroll
            for (uint32_t j = 0u; j < stripes; ++j) sum += terms[j * 32u + lane];
        }
        if (start + stripes * kMarkovThreads < V_local) __syncthreads();
    }
    if (!warp) {
        sum = sm121::warp_sum_f32(sum);
        if (!lane) partial.exp_sum[tile] = sum;
    }
    #pragma unroll
    for (int off = 16; off > 0; off >>= 1) {
        const int32_t id0 = __shfl_xor_sync(0xffffffffu, top.id0, off);
        const float v0 = __shfl_xor_sync(0xffffffffu, top.v0, off);
        const int32_t id1 = __shfl_xor_sync(0xffffffffu, top.id1, off);
        const float v1 = __shfl_xor_sync(0xffffffffu, top.v1, off);
        s16_markov_push(top, id0, v0);
        s16_markov_push(top, id1, v1);
    }
    if (!lane) winners[warp] = top;
    __syncthreads();
    if (!tid) {
        for (uint32_t w = 1u; w < 8u; ++w) {
            s16_markov_push(top, winners[w].id0, winners[w].v0);
            s16_markov_push(top, winners[w].id1, winners[w].v1);
        }
        partial.top[tile] = top;
    }
}

__global__ void s16_dspark_merge_markov_top2_and_conf_kernel(
    const DsparkTransition* active, const MarkovScratch* __restrict__ scratch,
    const float* __restrict__ logits, const bf16_t* __restrict__ hidden,
    const float* __restrict__ mvec, const bf16_t* __restrict__ weight,
    const bf16_t* __restrict__ bias, DsparkInlineTop2Pkt* __restrict__ packets,
    uint32_t V_local, uint32_t vocab_offset, uint32_t H, uint32_t MR)
{
    const uint32_t t = blockIdx.x, tid = threadIdx.x;
    const size_t row = s16_dspark_load_transition(active + t).row;
    hidden += row * H;
    mvec += static_cast<size_t>(t) * MR;
    // Same 256-thread confidence dot, including the order of the two terms.
    float c = 0.0f;
    for (uint32_t d = tid; d < H; d += kMarkovThreads)
        c += hidden[d].to_float() * weight[d].to_float();
    for (uint32_t m = tid; m < MR; m += kMarkovThreads)
        c += mvec[m] * weight[H + m].to_float();
    __shared__ float sums[8];
    c = sm121::warp_sum_f32(c);
    if (!(tid & 31u)) sums[tid >> 5u] = c;
    __syncthreads();
    if (tid) return;

    const auto& partial = scratch[t];
    MarkovTop2 top{0, 0, -INFINITY, -INFINITY};
    float mx = -INFINITY, total = 0.0f, dot = 0.0f;
    #pragma unroll
    for (uint32_t i = 0u; i < kMarkovTiles; ++i) {
        const auto p = partial.top[i];
        s16_markov_push(top, p.id0, p.v0);
        s16_markov_push(top, p.id1, p.v1);
        mx = fmaxf(mx, partial.maximum[i]);
        total += partial.exp_sum[i]; // already relative to the common maximum
        dot += sums[i];
    }
    const float conf = 1.0f / (1.0f + expf(-(dot + (bias ? bias->to_float() : 0.0f))));
    logits += static_cast<size_t>(t) * V_local;
    const float raw0 = std::isfinite(top.v0) ? logits[top.id0 - vocab_offset] : -INFINITY;
    const float raw1 = std::isfinite(top.v1) ? logits[top.id1 - vocab_offset] : -INFINITY;
    packets[t] = {top.id0, top.id1, top.v0, top.v1, raw0, raw1, mx, total, conf};
}

__global__ void s16_dspark_lookup_markov_w1_kernel(
    const bf16_t* __restrict__ markov_w1_vocab,
    const DsparkTransition* active,
    float* __restrict__ out_mvec_f32,
    bf16_t* __restrict__ out_mvec_bf16,
    uint32_t vocab_offset,
    uint32_t V_local,
    uint32_t MR)
{
    const uint32_t m = blockIdx.x * blockDim.x + threadIdx.x;
    if (m >= MR) return;
    const int32_t prev_tok = s16_dspark_load_transition(active + blockIdx.y).previous;
    const size_t dst = static_cast<size_t>(blockIdx.y) * MR + m;
    bf16_t value{0};
    if (prev_tok >= static_cast<int32_t>(vocab_offset) &&
        prev_tok < static_cast<int32_t>(vocab_offset + V_local)) {
        const size_t lv = static_cast<size_t>(prev_tok - static_cast<int32_t>(vocab_offset));
        value = markov_w1_vocab[lv * MR + m];
    }
    out_mvec_f32[dst] = value.to_float();
    if (out_mvec_bf16) out_mvec_bf16[dst] = value;
}

} // namespace

cudaError_t launch_dspark_markov_top2(
    const DsparkTransition* active, const kernels::DsparkRow* rows, const WireDsparkDraft* drafts,
    const float* base, float* logits, const bf16_t* hidden, const float* mvec,
    const bf16_t* weight, const bf16_t* bias, void* scratch, size_t scratch_bytes,
    DsparkInlineTop2Pkt* packets, uint32_t n, uint32_t vocab_local, uint32_t vocab_offset,
    uint32_t hidden_size, uint32_t markov_rank, cudaStream_t stream)
{
    if (!n || !scratch || scratch_bytes < n * sizeof(MarkovScratch)) return cudaErrorInvalidValue;
    auto* tiles = static_cast<MarkovScratch*>(scratch);
    const dim3 grid(kMarkovTiles, n);
    S16_LAUNCH_KERNEL(s16_dspark_markov_logits_kernel, grid, kMarkovThreads, 0u, stream,
                      active, base, logits, tiles, vocab_local);
    if (const auto err = cudaGetLastError(); err != cudaSuccess) return err;
    S16_LAUNCH_KERNEL(s16_dspark_local_markov_top2_and_conf_kernel, grid, kMarkovThreads, 0u, stream,
                      active, rows, drafts, logits, tiles, vocab_local, vocab_offset);
    if (const auto err = cudaGetLastError(); err != cudaSuccess) return err;
    S16_LAUNCH_KERNEL(s16_dspark_merge_markov_top2_and_conf_kernel, n, kMarkovThreads, 0u, stream,
                      active, tiles, logits, hidden, mvec, weight, bias, packets,
                      vocab_local, vocab_offset, hidden_size, markov_rank);
    return cudaGetLastError();
}

/* ============================================================================
 * 2. Device Weight Views & Thread-Safe Pack -> `cuMemCreate(DEVICE)` Hook
 * ============================================================================ */

struct GpuPackAllocCtx {
    DeviceWeightSlabAllocator* alloc          = nullptr;
    int                        device_ordinal = 0;
    uint64_t                   uma_floor      = S16_GB10_UMA_SAFE_FLOOR_BYTES;
#ifdef S16_DIRECT
    uint8_t*                   upload_alias   = nullptr;
#endif
};

namespace {

void* gpu_pack_slab_alloc(size_t bytes, size_t /*alignment*/, void* user_ctx) {
    auto* ctx = static_cast<GpuPackAllocCtx*>(user_ctx);
    if (!ctx || !ctx->alloc) return nullptr;
    if (!ctx->alloc->allocate(bytes, ctx->device_ordinal, ctx->uma_floor)) return nullptr;
#ifdef S16_DIRECT
    ctx->upload_alias = static_cast<uint8_t*>(direct::upload_mapping(ctx->alloc->data(), bytes));
    if (!ctx->upload_alias) (void)cudaGetLastError();
#endif
    return ctx->alloc->data();
}

void gpu_pack_slab_free(void* /*ptr*/, size_t /*bytes*/, void* user_ctx) {
    auto* ctx = static_cast<GpuPackAllocCtx*>(user_ctx);
#ifdef S16_DIRECT
    if (ctx && ctx->upload_alias) {
        (void)direct::finish_upload(ctx->alloc->data());
        ctx->upload_alias = nullptr;
    }
#endif
    if (ctx && ctx->alloc) ctx->alloc->release();
}

bool gpu_pack_slab_copy(void* slab_dst, const void* host_src, size_t bytes, void* user_ctx) {
    if (bytes == 0u) return true;
    auto* ctx = static_cast<GpuPackAllocCtx*>(user_ctx);
    if (ctx) {
#ifdef S16_DIRECT
        // Loader workers own disjoint output slices. The final sync closes
        // the CPU alias after every worker has completed its last store.
        if (ctx->upload_alias) {
            const uintptr_t offset = reinterpret_cast<uintptr_t>(slab_dst) -
                                     reinterpret_cast<uintptr_t>(ctx->alloc->data());
            if (offset > ctx->alloc->size() || bytes > ctx->alloc->size() - offset) return false;
            std::memcpy(ctx->upload_alias + offset, host_src, bytes);
            return true;
        }
#endif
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
#ifdef S16_DIRECT
    if (ctx && ctx->upload_alias) {
        ctx->upload_alias = nullptr;
        return direct::finish_upload(ctx->alloc->data()) == cudaSuccess;
    }
#endif
    if (ctx) (void)cudaSetDevice(ctx->device_ordinal);
    return rt::device_sync() == cudaSuccess;
}

} // namespace

struct Mxfp8Mat {
    const fp8_e4m3_t* fp8 = nullptr;
    const ue8m0_t*    sc  = nullptr;
    bool prepacked = false;

    Mxfp8Mat slice(size_t first, uint32_t k) const noexcept {
        return fp8 ? Mxfp8Mat{fp8 + first * k, sc + first * scale_stride(k), prepacked} : Mxfp8Mat{};
    }

    static constexpr size_t scale_stride(uint32_t k) noexcept { return align_up_sz(k >> 5u, 4u); }
    explicit operator bool() const noexcept { return fp8 && sc; }
};

struct GpuLayerWeightPtrs {
    const bf16_t* d_input_ln      = nullptr;
    const bf16_t* d_post_attn_ln  = nullptr;
    const bf16_t* d_self_res_norm = nullptr;
    const bf16_t* d_self_res_proj = nullptr;
    const bf16_t* d_mlp_res_norm  = nullptr;
    const bf16_t* d_mlp_res_proj  = nullptr;

    const bf16_t* d_attn_g_proj   = nullptr;
    const bf16_t* d_attn_o_proj   = nullptr;
    Mxfp8Mat      mx_attn_g, mx_attn_o;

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
    bool          kda_fa_replicated = false;
    bool          kda_in_fused_6  = false; /* [q; k; v; g; b; f_a] contiguous in slab */
    Mxfp8Mat      mx_kda_q, mx_kda_k, mx_kda_v, mx_kda_b, mx_kda_fa, mx_kda_fb;

    /* Sparse-MLA + Strict-NoPE DSA */
    const bf16_t* d_mla_q_a_proj  = nullptr;
    const bf16_t* d_mla_q_a_proj_repl = nullptr;
    bool          mla_qa_replicated = false;
    const bf16_t* d_mla_q_a_ln    = nullptr;
    const bf16_t* d_mla_q_b_proj  = nullptr;
    const bf16_t* d_mla_kv_a_proj = nullptr;
    const bf16_t* d_mla_kv_a_ln   = nullptr;
    const bf16_t* d_w_kc          = nullptr; /* De-interleaved [H_loc, D_nope, R_kv] */
    const bf16_t* d_w_vc_t        = nullptr; /* Transposed [H_loc, R_kv, D_v] */
    const bf16_t* d_dsa_wq_b      = nullptr;
    const bf16_t* d_dsa_wk        = nullptr;
    const bf16_t* d_dsa_w_proj_loc= nullptr; /* Local [H_idx / W, H] rows */
    const bf16_t* d_dsa_w_proj_all= nullptr; /* Full [H_idx, H] if replicated in slab */
    const float*  d_dsa_k_gamma   = nullptr;
    const float*  d_dsa_k_beta    = nullptr;
    bool          mla_front_fused = false;   /* [q_a; wk; wp_all; g; kv_a] contiguous */
    bool          mla_qb_wqb_fused= false;   /* [q_b; wq_b] contiguous */
    Mxfp8Mat      mx_mla_qa, mx_mla_front, mx_mla_qb, mx_mla_kva;
    Mxfp8Mat      mx_dsa_wk, mx_dsa_w_proj, mx_dsa_wqb;

    /* Layer 0 Dense SiTU MLP */
    const bf16_t* d_dense_gate    = nullptr;
    const bf16_t* d_dense_up      = nullptr;
    const bf16_t* d_dense_down    = nullptr;
    bool          dense_gu_fused  = false;
    Mxfp8Mat      mx_dense_gate, mx_dense_up, mx_dense_down;

    /* Layers 1..92 Latent MXFP4 MoE */
    const bf16_t*          d_moe_gate_w       = nullptr;
    const bf16_t*          d_moe_down_gate_shard = nullptr;
    const float*           d_moe_corr_bias    = nullptr;
    const bf16_t*          d_moe_routed_down  = nullptr;
    const bf16_t*          d_moe_routed_norm  = nullptr;
    const bf16_t*          d_moe_routed_up    = nullptr;
    const bf16_t*          d_moe_sh_gate      = nullptr;
    const bf16_t*          d_moe_sh_up        = nullptr;
    const bf16_t*          d_moe_sh_down      = nullptr;
    bool                   moe_down_gate_fused= false;
    bool                   moe_sh_gu_fused    = false;
    Mxfp8Mat               mx_moe_sh_gate, mx_moe_sh_up, mx_moe_sh_down, mx_moe_routed_up, mx_moe_routed_down;

    MoeExpertRange         experts{};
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
    Mxfp8Mat      mx_q, mx_k, mx_v, mx_o;
    Mxfp8Mat      mx_gate, mx_up, mx_down;
};

struct GpuDsparkPtrs {
    bool                           loaded      = false;
    const bf16_t*                  d_fc        = nullptr;
    const bf16_t*                  d_hid_norm  = nullptr;
    std::vector<GpuDsparkLayerPtrs> layers;
    const bf16_t*                  d_final_norm= nullptr;
    bool                           markov_w1_replicated = false;
    const bf16_t*                  d_markov_w1 = nullptr; /* [V or V_loc, MR] */
    const bf16_t*                  d_markov_w2 = nullptr; /* [V_loc, MR] */
    const bf16_t*                  d_conf_w    = nullptr; /* [H + MR] */
    const bf16_t*                  d_conf_b    = nullptr; /* [1] */
    Mxfp8Mat                       mx_lm_head, mx_context_kv;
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

namespace {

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
    bool                          dense_mxfp8_active = false;
    bool                          parity_probes_enabled = false;
    bool                          profile = false;
    RuntimeModes                  modes{};
    size_t                        agreed_coll_half_bytes = SIZE_MAX;
    size_t                        dsa_free_offset = 0u, dsa_free_bytes = 0u;

    S16CudaMultiStreamRuntime     streams;

    /* Weight slabs (`cuMemCreate(DEVICE)` / `cudaMalloc`, full 24 MiB L2 speed!) */
    DeviceWeightSlabAllocator     main_weight_slab;
    DeviceWeightSlabAllocator     dspark_weight_slab;
    DeviceWeightSlabAllocator     dspark_lm_mxfp8_slab;
    DeviceWeightSlabAllocator     dspark_context_kv_slab;
    DeviceWeightSlabAllocator     aux_weight_slab;
    DeviceWeightSlabAllocator     bf16_router_slab;
    DeviceWeightSlabAllocator     mla_qa_repl_slab;
    bool mla_qa_sharded = false; // Unanimous startup choice, fixed for graph replay.
    DeviceWeightSlabAllocator     mla_replica_slab;
    MlaFp8TokenEntry*             d_mla_replica_pool = nullptr;
    MlaReplicaCoverage            mla_replica{};
    uint32_t                      mla_replica_tokens = 0u;
    std::array<uint32_t, 64>      mla_ord_to_replica{};
    uint32_t                      prefill_slices = 1u;
    PrefillMode                   prefill_dual = PrefillMode::Unsplit;
    GpuPackAllocCtx               main_alloc_ctx{};
    GpuPackAllocCtx               dspark_alloc_ctx{};
    pack::PackVmmLoader           main_pack_loader;
    pack::PackVmmLoader           dspark_pack_loader;

    /* Bound device weight pointers */
    const bf16_t*                 d_embed_vocab_shard = nullptr;
    const bf16_t*                 d_out_res_norm      = nullptr;
    const bf16_t*                 d_out_res_proj      = nullptr;
    const bf16_t*                 d_final_norm        = nullptr;
    Mxfp8Mat                      mx_target_head;
    const bf16_t*                 d_lm_head_shard     = nullptr;
    mxfp4_e2m1x2_t*               d_cert_wt_packed    = nullptr;
    ue8m0_t*                      d_cert_wt_scales_rm = nullptr;
    float*                        d_cert_tilde_l2     = nullptr;
    float*                        d_cert_resid_l2     = nullptr;
    std::vector<GpuLayerWeightPtrs> layers;
    GpuDsparkPtrs                 dspark;
    GpuVisionPtrs                 vision;

    // One bounded ring per slot and one per prefix snapshot. Keep accepted
    // local FC input slices separate from the next verification workspace.
    bf16_t*                       d_dspark_rings = nullptr;
    float*                        d_dspark_inv_freq = nullptr;
    bf16_t*                       d_dspark_pending = nullptr;
    std::vector<uint32_t>         dspark_pending_rows;
    std::vector<uint32_t>         dspark_valid_from;
    std::vector<uint32_t>         dspark_snapshot_valid_from;

    WireDsparkDraft               previous_draft{};

    size_t dspark_layer_elems() const {
        // Proposal suffixes are disjoint from the committed ring, even at wraparound.
        return static_cast<size_t>(cfg.dspark_sliding_window + kDsparkMaxBlocks * cfg.dspark_block_size) * 2u *
               (cfg.dspark_num_kv_heads / init_cfg.world_size) * cfg.dspark_head_dim;
    }
    size_t dspark_slot_elems() const { return dspark_layer_elems() * cfg.dspark_num_layers; }
    bf16_t* pending_slice(uint32_t slot) const {
        return d_dspark_pending + static_cast<size_t>(slot) * kMaxWireTreeNodes *
                                  (cfg.dspark_fusion_in_dim() / init_cfg.world_size);
    }
    kernels::DsparkRingView dspark_ring(uint32_t slot, uint32_t layer) const {
        kernels::DsparkRingView ring{
            d_dspark_rings + dspark_slot_elems() * slot + dspark_layer_elems() * layer,
            cfg.dspark_sliding_window, cfg.dspark_num_kv_heads / init_cfg.world_size,
            cfg.dspark_head_dim, cfg.dspark_rope_theta, cfg.rms_norm_eps};
        ring.inv_freq = d_dspark_inv_freq;
        return ring;
    }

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
    kernels::OwnerMlaScratch      owner_mla_scratch{};
    float*                        d_kda_ssm_state     = nullptr; /* [L_kda, max_slots, H_loc, D, D] */
    bf16_t*                       d_kda_conv_state    = nullptr; /* [L_kda, max_slots, 3, 3, P_loc] */
    float*                        d_delta_k_f32      = nullptr; /* [L_kda, pool_rows, H_loc, D] */
    float*                        d_delta_v_f32      = nullptr;
    float*                        d_delta_g_f32      = nullptr;
    float*                        d_delta_beta_f32    = nullptr; /* [L_kda, pool_rows, H_loc] */
    bf16_t*                       d_raw_qkv_bf16      = nullptr; /* [L_kda, pool_rows, 3, P_loc] */
    float*                        d_snap_ssm_f32     = nullptr; /* [max_snaps, L_kda * ssm_per_layer] */
    bf16_t*                       d_snap_conv_bf16    = nullptr; /* [max_snaps, L_kda * conv_per_layer] */
    uint32_t*                     d_slot_page_tables  = nullptr; /* [max_slots, max_pages_per_slot] */
    kernels::TreeCommit*          d_commits           = nullptr;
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
    uint32_t                      decode_scratch_rows = 0u;
    uint32_t                      full_logits_tile_rows = 0u;
    uint32_t                      dsa_score_cap_elems    = 0u;
    DeviceWeightSlabAllocator     act_slab;
    DeviceWeightSlabAllocator     dsa_score_slab;
    CoherentHostNumaDirectMrAllocator coll_numa_slab;
#ifdef S16_DIRECT
    std::unique_ptr<void, decltype(&cudaFreeHost)> doorbell_page{nullptr, &cudaFreeHost};
#endif

    /* Sub-allocated activation pointers (for `act_cap_rows`) */
    WireRowMeta*                  d_row_meta          = nullptr;
    int32_t*                      d_row_visual_idx    = nullptr;
    bf16_t*                       d_visual_batch_rows = nullptr;
    int32_t*                      d_write_kv_slots    = nullptr;
    kernels::DsparkRow*           d_dspark_rows = nullptr;
    WireDsparkDraft*              d_dspark_drafts = nullptr;
    uint32_t*                     d_row_need_long_dsa = nullptr;
    int32_t*                      d_phys_topk         = nullptr; /* [M, index_topk] */
    PrefillSpan*                  d_prefill_spans     = nullptr;
    kernels::KdaVerifySpan*        d_kda_spans         = nullptr; /* [active slots] */

    bf16_t*                       d_x_embed           = nullptr; /* [M, H] */
    bf16_t*                       d_running_p         = nullptr; /* [M, H] */
    bf16_t*                       d_res_bank          = nullptr; /* [bank_rows, NB, H] */
    uint32_t                      bank_rows           = 0u;
    bf16_t*                       d_h_in              = nullptr; /* [M, H] */
    bf16_t*                       d_sublayer_out      = nullptr; /* [M, H] */
    bf16_t*                       d_mix_scratch       = nullptr; /* [M, H] */
    bf16_t*                       d_dspark_planar     = nullptr; /* [num_taps, M, H] */
    bf16_t*                       d_dspark_row_major  = nullptr; /* [M, num_taps * H] */

    fp8_e4m3_t*                   d_h_in_fp8          = nullptr;
    ue8m0_t*                      d_h_in_sc           = nullptr;
    fp8_e4m3_t*                   d_dense_act_fp8     = nullptr;
    ue8m0_t*                      d_dense_act_sc      = nullptr;
    fp8_e4m3_t*                   d_ffn_act_fp8       = nullptr;
    ue8m0_t*                      d_ffn_act_sc        = nullptr;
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

    bf16_t*                       d_cq_norm           = nullptr; /* [M, R_q] */
    bf16_t*                       d_mla_qb            = nullptr; /* [M, H_loc * D_qk] */
    bf16_t*                       d_mla_kva           = nullptr; /* [M, R_kv + D_pe] */
    bf16_t*                       d_dsa_q_loc         = nullptr; /* [M, H_idx_loc * D_idx] */
    bf16_t*                       d_dsa_q_full        = nullptr; /* [M, H_idx * D_idx] */
    bf16_t*                       d_dsa_k_raw         = nullptr; /* [M, D_idx] */
    bf16_t*                       d_dsa_w_full        = nullptr; /* [M, H_idx] */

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
    uint32_t*                     d_moe_work_counters = nullptr; /* [kMoeWorkWords] */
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
    GpuCpuDoorbell*               d_doorbell          = nullptr;
    bool                          use_whole_graph     = true;
    uint64_t whole_graph_clock = 0;
    std::map<WholePassKey, WholePassGraph> whole_graphs;
    size_t graph_bytes() const noexcept {
        return streams.segment_bytes() + pinned_graph_bytes(whole_graphs, dspark_whole_graphs,
                                                           dspark_markov_graphs, dspark_markov_chain_graphs);
    }
    void evict_target_graph() {
        whole_graphs.erase(std::min_element(whole_graphs.begin(), whole_graphs.end(),
            [](const auto& a, const auto& b) { return a.second.last_use < b.second.last_use; }));
    }
    std::map<std::pair<uint32_t, uint32_t>, WholePassGraph> dspark_whole_graphs;
    std::map<uint32_t, WholePassGraph> dspark_markov_graphs;
    DsparkRolloutState* d_markov_states = nullptr;
    std::map<std::tuple<uint32_t, uint32_t, bool>, WholePassGraph> dspark_markov_chain_graphs;

    uint32_t                      last_forward_rows   = 0u;
    float                         last_gpu_compute_us = 0.0f;
    float                         last_rdma_coll_us   = 0.0f;

    // The stream runtime outlives state_slab. Retire its segment graphs
    // before freeing the split-K workspace referenced by captured nodes.
    ~GpuRunnerHandle() { streams.invalidate_all_graphs(); }

    bool ensure_kv_pages_mapped(uint32_t highest_pid);
    bool ensure_activation_workspace(uint32_t needed_rows, size_t reserve_bytes = 0u);
    bool ensure_dsa_score_scratch(uint32_t score_count);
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

bool GpuRunnerHandle::ensure_dsa_score_scratch(uint32_t score_count) {
    if (score_count <= dsa_score_cap_elems) return true;
    // All visibility buckets captured by whole-pass graphs share this address.
    const uint32_t new_cap = std::max(kDsaScratchFloats, score_count);
    // Only long-context target graphs embed this address. Segment graphs
    // exclude long DSA. Invalidate before allocate() releases the old slab.
    if (dsa_score_slab.data()) {
        std::erase_if(whole_graphs, [](const auto& entry) { return entry.first.score_stride != 0u; });
        dsa_score_cap_elems = 0u;
    }
    if (!dsa_score_slab.allocate(static_cast<size_t>(new_cap) * sizeof(float), device_ordinal, uma_floor)) {
        return false;
    }
    dsa_score_cap_elems = new_cap;
    return true;
}

bool GpuRunnerHandle::ensure_activation_workspace(uint32_t needed_rows, size_t reserve_bytes) {
    // A failed CUDA drain leaves the abort sentinel set. In that state the
    // old graph may still reference both workspaces, so neither can be reused.
    if (d_doorbell && (__atomic_load_n(&d_doorbell->abort_flag, __ATOMIC_ACQUIRE) ||
                       __atomic_load_n(&d_doorbell->cpu_done_seq, __ATOMIC_ACQUIRE) == UINT64_MAX)) return false;
    if (needed_rows <= act_cap_rows && act_slab.data() != nullptr && coll_numa_slab.base_ptr() != nullptr) {
        return true;
    }

    /* Invalidate any captured CUDA graphs since workspace base pointers are reallocating */
    whole_graphs.clear();
    dspark_whole_graphs.clear();
    dspark_markov_graphs.clear();
    dspark_markov_chain_graphs.clear();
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

    uint32_t max_fused_cols = 4u * P_kda_loc + H_kda_loc + Rf;
    max_fused_cols = std::max<uint32_t>(max_fused_cols, (Rq / W) + Didx + Hidx + O_mla_loc + Kva_dim);
    max_fused_cols = std::max<uint32_t>(max_fused_cols, H_mla_loc * D_qk + Hidx_loc * Didx);
    max_fused_cols = std::max<uint32_t>(max_fused_cols, Hlat_loc + E);
    max_fused_cols = std::max<uint32_t>(max_fused_cols, 2u * I_ffn_max);
    max_fused_cols = std::max<uint32_t>(max_fused_cols, H);

    const uint32_t gram_words_loc = (V_loc + 31u) / 32u;

    // Only the rank's own residual history survives a sequence-parallel
    // layer. Preserve full capacity for verification trees, DSpark QKV
    // scratch, probes, small models and the unsharded short tail.
    const bool compact = W == 16u && fabric && H == S16_K31_HIDDEN_SIZE &&
        cfg.num_hidden_layers == S16_K31_NUM_LAYERS && NB == 8u &&
        !parity_probes_enabled;
    const uint32_t decode_rows = compact ? std::min(M,
        unsharded_rows(modes.sp16_rows, delta_pool_rows, init_cfg.max_slots * cfg.dspark_block_size)) : M;
    const size_t ds_stride = static_cast<size_t>(cfg.dspark_num_layers) * 2u *
        (cfg.dspark_num_kv_heads / W) * cfg.dspark_head_dim;
    bank_rows = compact && ds_stride * W <= static_cast<size_t>(NB) * H
        ? std::max(decode_rows, (M + W - 1u) / W) : M;

    auto layout_pass = [&](SlabSubAllocator& sub) {
        d_row_meta           = sub.alloc<WireRowMeta>(M);
        d_dspark_rows        = sub.alloc<kernels::DsparkRow>(M);
        d_dspark_drafts      = sub.alloc<WireDsparkDraft>(std::min(M, init_cfg.max_slots));
        d_markov_states      = sub.alloc<DsparkRolloutState>(std::min(M, init_cfg.max_slots));
        d_row_visual_idx     = sub.alloc<int32_t>(M);
        d_visual_batch_rows  = sub.alloc<bf16_t>(static_cast<size_t>(M) * H);
        d_write_kv_slots     = sub.alloc<int32_t>(M);
        d_row_need_long_dsa  = sub.alloc<uint32_t>(M);
        d_phys_topk          = sub.alloc<int32_t>(static_cast<size_t>(M) * TopK_dsa);
        d_kda_spans          = sub.alloc<kernels::KdaVerifySpan>(M);
        d_prefill_spans      = sub.alloc<PrefillSpan>(M);

        d_x_embed            = sub.alloc<bf16_t>(static_cast<size_t>(M) * H);
        d_running_p          = sub.alloc<bf16_t>(static_cast<size_t>(M) * H);
        d_res_bank           = sub.alloc<bf16_t>(static_cast<size_t>(bank_rows) * NB * H);
        d_h_in               = sub.alloc<bf16_t>(static_cast<size_t>(M) * H);
        d_sublayer_out       = sub.alloc<bf16_t>(static_cast<size_t>(decode_rows) * H);
        d_mix_scratch        = sub.alloc<bf16_t>(static_cast<size_t>(decode_rows) * H);
        d_dspark_planar      = sub.alloc<bf16_t>(static_cast<size_t>(num_taps) * M * H);

        // The independently scheduled shared-down projection must not
        // overwrite the routed path's prequantized inputs.
        const auto max_k = std::max({H, Rq, Rf, Hlat_loc, P_attn_max, I_ffn_max, cfg.dspark_hidden_size});
        d_h_in_fp8           = sub.alloc<fp8_e4m3_t>(static_cast<size_t>(M) * H);
        d_h_in_sc            = sub.alloc<ue8m0_t>(M * Mxfp8Mat::scale_stride(H));
        d_dense_act_fp8      = sub.alloc<fp8_e4m3_t>(static_cast<size_t>(M) * max_k);
        d_dense_act_sc       = sub.alloc<ue8m0_t>(M * Mxfp8Mat::scale_stride(max_k));
        d_ffn_act_fp8        = sub.alloc<fp8_e4m3_t>(static_cast<size_t>(M) * I_ffn_max);
        d_ffn_act_sc         = sub.alloc<ue8m0_t>(M * Mxfp8Mat::scale_stride(I_ffn_max));
        d_proj_f32_scratch   = sub.alloc<float>(static_cast<size_t>(M) * max_fused_cols);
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
        d_moe_work_counters  = sub.alloc<uint32_t>(kernels::kMoeWorkWords);
        d_znorm_all          = sub.alloc<bf16_t>(static_cast<size_t>(M) * H_lat);
        d_znorm_slice        = sub.alloc<bf16_t>(static_cast<size_t>(M) * Hlat_loc);
        d_ffn_gu_bf16        = sub.alloc<bf16_t>(static_cast<size_t>(M) * 2u * I_ffn_max);
        d_ffn_act_bf16       = sub.alloc<bf16_t>(static_cast<size_t>(M) * I_ffn_max);
        d_shared_out_f32     = sub.alloc<float>(static_cast<size_t>(M) * H);
        d_router_logits_f32  = sub.alloc<float>(static_cast<size_t>(M) * std::max<uint32_t>(1u, E));

        // Attention temporaries die before MoE, and all MoE streams
        // have joined before the head transposes taps and writes logits.
        // DSpark reuses the head scratch between passes, so the shared
        // projection inputs and all residual state stay outside this span.
        const size_t phase_base = sub.cursor;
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

        d_cq_norm            = sub.alloc<bf16_t>(static_cast<size_t>(M) * Rq);
        d_mla_qb             = sub.alloc<bf16_t>(static_cast<size_t>(M) * H_mla_loc * D_qk);
        d_mla_kva            = sub.alloc<bf16_t>(static_cast<size_t>(M) * Kva_dim);
        d_dsa_q_loc          = sub.alloc<bf16_t>(static_cast<size_t>(M) * Hidx_loc * Didx);
        d_dsa_q_full         = sub.alloc<bf16_t>(static_cast<size_t>(M) * Hidx * Didx);
        d_dsa_k_raw          = sub.alloc<bf16_t>(static_cast<size_t>(M) * Didx);
        d_dsa_w_full         = sub.alloc<bf16_t>(static_cast<size_t>(M) * Hidx);
        const size_t attn_end = sub.cursor;
        sub.cursor = phase_base;
        d_moe_inter_fp8      = sub.alloc<fp8_e4m3_t>(static_cast<size_t>(M) * TopK_moe * I_exp_loc);
        d_moe_inter_scales   = sub.alloc<ue8m0_t>(static_cast<size_t>(M) * TopK_moe * (I_exp_loc / 32u));
        d_moe_pair_out       = sub.alloc<bf16_t>(static_cast<size_t>(M) * TopK_moe * H_lat);
        const size_t moe_end = sub.cursor;
        // Only the tail of the MoE workspace is dead during attention.
        // Derive it in both passes, without moving any captured pointer.
        dsa_free_offset = align_up_sz(attn_end);
        dsa_free_bytes = moe_end > dsa_free_offset ? moe_end - dsa_free_offset : 0u;
        sub.cursor = phase_base;
        d_dspark_row_major   = sub.alloc<bf16_t>(static_cast<size_t>(M) * num_taps * H);
        d_h_final            = sub.alloc<bf16_t>(static_cast<size_t>(M) * H);
        d_local_logits       = sub.alloc<float>(static_cast<size_t>(decode_rows) * V_loc);
        d_cert_ub_scratch    = sub.alloc<float>(static_cast<size_t>(decode_rows) * V_loc);
        d_cert_survivors     = sub.alloc<int32_t>(static_cast<size_t>(decode_rows) * V_loc);
        d_cert_surv_counts   = sub.alloc<uint32_t>(M);
        d_cert_thresholds    = sub.alloc<float>(M);
        d_cert_best_ids      = sub.alloc<int32_t>(M);
        d_cert_best_scores   = sub.alloc<float>(M);

        sub.cursor = std::max({attn_end, moe_end, sub.cursor});

        d_verify_cmd         = sub.alloc<WireTreeCmd>(S16_MAX_SLOTS);
        d_verify_gen_counts  = sub.alloc<uint32_t>(V_loc);
        d_verify_gram_bits   = sub.alloc<uint32_t>(32ULL * gram_words_loc);
        d_verify_gram_armed  = sub.alloc<uint8_t>(32u);
        d_verify_gram_any    = sub.alloc<uint8_t>(32u);
    };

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

    const size_t coherent_bytes = 2u * need_half + 4096u;
    // The dry layout clears every suballocation pointer. A failed growth
    // attempt must rebuild even when retrying the previous row count.
    act_cap_rows = decode_scratch_rows = 0u;
    SlabSubAllocator dry_sub;
    layout_pass(dry_sub);
    if (reserve_bytes && !cuda_runtime::verify_uma_allocation_headroom(
            dry_sub.cursor + coherent_bytes + reserve_bytes, uma_floor)) return false;
    if (!act_slab.allocate(dry_sub.cursor, device_ordinal, uma_floor)) return false;
    SlabSubAllocator real_sub;
    real_sub.reset(act_slab.data(), act_slab.size());
    layout_pass(real_sub);

    if (need_half > coll_half_bytes || coll_numa_slab.base_ptr() == nullptr) {
        d_doorbell = nullptr;
        // Check the replacement against the configured floor after releasing
        // the old staging area. The allocator itself guards the default floor.
        coll_numa_slab.release();
        if (!cuda_runtime::verify_uma_allocation_headroom(coherent_bytes, uma_floor)) return false;
        size_t data_bytes = coherent_bytes;
#ifdef S16_DIRECT
        if (!doorbell_page) {
            void* page = nullptr;
            if (cudaHostAlloc(&page, 4096u, cudaHostAllocMapped) != cudaSuccess) return false;
            doorbell_page.reset(page);
        }
        data_bytes -= 4096u;
#endif
        if (!coll_numa_slab.allocate_raw_coherent(data_bytes, device_ordinal, 0)) return false;
        coll_half_bytes = need_half;
        h_coll_tx       = static_cast<uint8_t*>(coll_numa_slab.base_ptr());
        h_coll_rx       = h_coll_tx + coll_half_bytes;
#ifdef S16_DIRECT
        d_doorbell      = new (doorbell_page.get()) GpuCpuDoorbell{};
#else
        d_doorbell      = new (h_coll_rx + coll_half_bytes) GpuCpuDoorbell{};
#endif
    }

    act_cap_rows = M;
    decode_scratch_rows = decode_rows;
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
        const uint64_t gsh[2] = {r0 * (fl & S16_TENSOR_FLAG_TP_ROW_SHARD ? W : 1u),
                                 c0 * (fl & S16_TENSOR_FLAG_TP_COL_SHARD ? W : 1u)};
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

    /* First pass: compute auxiliary device slab bytes in binding order:
     *   - CertifiedLmHead 4-bit pack (~37.3 MiB on K3.1 Pro)
     *   - De-interleaved MLA w_kc & w_vc (~36.0 MiB across 24 MLA layers on K3.1 Pro)
     *   - Contiguous local down and router weights (~352 MiB across 92 MoE layers)
     *   - Optional BF16->F32 norm vectors & non-contiguous expert repacking (0 B for part16!) */
    const size_t w13_pk_stride = static_cast<size_t>(2u * I_exp_loc) * (H_lat / 2u);
    const size_t w13_sf_stride = SfAtom32x4::swizzled_size_bytes(2u * I_exp_loc, kb_13);
    const size_t w2_pk_stride  = static_cast<size_t>(H_lat) * (I_exp_loc / 2u);
    const size_t w2_sf_stride  = SfAtom32x4::swizzled_size_bytes(H_lat, kb_2);

    std::vector<uint8_t> layer_needs_exp_repack(cfg.num_hidden_layers, 0u);
    SlabSubAllocator aux_dry;

    // Bind in the same order for dry sizing and real allocation. The
    // shared verification buffers live separately in the activation slab.
    auto bind_certified = [&](SlabSubAllocator& sub) {
        const auto cert = certified_head_sizes(parity_probes_enabled, V_loc, H);
        if (!cert.norms) return;
        d_cert_wt_packed    = sub.alloc<mxfp4_e2m1x2_t>(cert.packed);
        d_cert_wt_scales_rm = sub.alloc<ue8m0_t>(cert.scales);
        d_cert_tilde_l2     = sub.alloc<float>(cert.norms);
        d_cert_resid_l2     = sub.alloc<float>(cert.norms);
    };
    bind_certified(aux_dry);

    for (uint32_t l = 0u; l < cfg.num_hidden_layers; ++l) {
        const int32_t L = static_cast<int32_t>(l);
        // Mirror each aligned allocation made by bind_f32_or_convert. The
        // original pack storage is used directly for native FP32 tensors.
        auto reserve_conversion = [&](s16_k31_tensor_pattern_t pattern, size_t elems) {
            const auto* e = main_pack_loader.find_entry(pack::k31_tensor_name(pattern, L));
            if (e && e->dtype == S16_DTYPE_BF16) aux_dry.alloc<float>(elems);
        };
        if (cfg.is_kda_layer(l)) {
            const uint32_t H_loc = cfg.kda_num_heads / W;
            const size_t P_loc = static_cast<size_t>(H_loc) * cfg.kda_head_dim;
            const size_t conv_elems = P_loc * cfg.kda_short_conv_kernel;
            reserve_conversion(S16_PAT_KDA_Q_CONV1D, conv_elems);
            reserve_conversion(S16_PAT_KDA_K_CONV1D, conv_elems);
            reserve_conversion(S16_PAT_KDA_V_CONV1D, conv_elems);
            reserve_conversion(S16_PAT_KDA_A_LOG, H_loc);
            reserve_conversion(S16_PAT_KDA_DT_BIAS, P_loc);
            reserve_conversion(S16_PAT_KDA_O_NORM, cfg.kda_head_dim);
        } else {
            const uint32_t H_loc = cfg.mla_num_heads / W;
            reserve_conversion(S16_PAT_DSA_K_NORM_WEIGHT, cfg.dsa_index_head_dim);
            reserve_conversion(S16_PAT_DSA_K_NORM_BIAS, cfg.dsa_index_head_dim);
            aux_dry.alloc<bf16_t>(static_cast<size_t>(H_loc) * cfg.qk_nope_head_dim * cfg.kv_lora_rank);
            aux_dry.alloc<bf16_t>(static_cast<size_t>(H_loc) * cfg.v_head_dim * cfg.kv_lora_rank);
        }
        if (cfg.is_latent_moe_layer(l)) {
            reserve_conversion(S16_PAT_MOE_E_SCORE_CORRECTION_BIAS, cfg.num_experts);
            bool zero_copy_ok = false;
            if (!main_pack_loader.validate_gpu_experts(cfg, L, zero_copy_ok, out_err)) return false;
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

    bind_certified(aux_sub);
    if (parity_probes_enabled) {
        S16_LAUNCH_KERNEL(
            s16_build_certified_lmhead_4bit_kernel, V_loc, 256u, 0u, streams.compute_stream(),
            d_lm_head_shard, d_cert_wt_packed, d_cert_wt_scales_rm,
            d_cert_tilde_l2, d_cert_resid_l2, V_loc, H);
    }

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
            S16_LAUNCH_KERNEL(
                s16_cast_bf16_to_f32_kernel, s16_vec4_blocks(elems), 256u, 0u, streams.compute_stream(),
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
            const auto fa_name = pack::k31_tensor_name(S16_PAT_KDA_F_A_PROJ, L);
            const auto* fa = main_pack_loader.find_entry(fa_name);
            ly.kda_fa_replicated = fa && fa->nbytes == static_cast<size_t>(Rf) * H * sizeof(bf16_t);
            const uint32_t Rf_loc = ly.kda_fa_replicated ? Rf : Rf / W;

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
            if (kernels::launch_owner_mla_unpack_weights(
                    kvb, w_kc, w_vc, H_loc, cfg.qk_nope_head_dim, cfg.v_head_dim,
                    Rkv, streams.compute_stream()) != cudaSuccess) return false;
            ly.d_w_kc = w_kc;
            ly.d_w_vc_t = w_vc;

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

            ly.experts = {ep_rank * E_per_ep, E_per_ep};

            if (layer_needs_exp_repack[l] == 0u) {
                /* Zero-copy direct slab bind (`0` extra bytes — standard for `part16` & `s16-pack-local`!) */
                const int32_t ge0 = static_cast<int32_t>(ly.experts.begin0);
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
                    const int32_t ge = static_cast<int32_t>(ly.experts.begin0 + le);
                    if (const auto* e13 = main_pack_loader.find_entry(pack::k31_stacked_w13_name(L, ge, false))) {
                        if (rt::memcpy_d2d_async(
                            w13_p_dst + le * w13_pk_stride, main_pack_loader.tensor_ptr(*e13),
                            w13_pk_stride, streams.compute_stream()) != cudaSuccess) return false;
                        const auto* s13 = main_pack_loader.find_entry(pack::k31_stacked_w13_name(L, ge, true));
                        if (!s13) return false;
                        if (s13->dtype == S16_DTYPE_UE8M0_SFATOM) {
                            if (rt::memcpy_d2d_async(
                                w13_s_dst + le * w13_sf_stride, main_pack_loader.tensor_ptr(*s13),
                                w13_sf_stride, streams.compute_stream()) != cudaSuccess) return false;
                        } else {
                            std::vector<uint8_t> raw(static_cast<size_t>(s13->nbytes));
                            if (rt::memcpy_d2h(raw.data(), main_pack_loader.tensor_ptr(*s13), raw.size()) != cudaSuccess) return false;
                            std::vector<ue8m0_t> swz(w13_sf_stride);
                            SfAtom32x4::swizzle_scales(
                                reinterpret_cast<const ue8m0_t*>(raw.data()),
                                2u * I_exp_loc, kb_13, swz.data());
                            if (rt::memcpy_h2d(
                                w13_s_dst + le * w13_sf_stride, swz.data(), w13_sf_stride) != cudaSuccess) return false;
                        }
                    } else {
                        const auto* e1 = main_pack_loader.find_entry(pack::k31_tensor_name(S16_PAT_MOE_EXPERT_W1_PACKED, L, ge));
                        const auto* e3 = main_pack_loader.find_entry(pack::k31_tensor_name(S16_PAT_MOE_EXPERT_W3_PACKED, L, ge));
                        const auto* s1 = main_pack_loader.find_entry(pack::k31_tensor_name(S16_PAT_MOE_EXPERT_W1_SCALE, L, ge));
                        const auto* s3 = main_pack_loader.find_entry(pack::k31_tensor_name(S16_PAT_MOE_EXPERT_W3_SCALE, L, ge));
                        if (!e1 || !e3 || !s1 || !s3) return false;
                        if (rt::memcpy_d2d_async(w13_p_dst + le * w13_pk_stride, main_pack_loader.tensor_ptr(*e1), half_pk, streams.compute_stream()) != cudaSuccess) return false;
                        if (rt::memcpy_d2d_async(w13_p_dst + le * w13_pk_stride + half_pk, main_pack_loader.tensor_ptr(*e3), half_pk, streams.compute_stream()) != cudaSuccess) return false;

                        const size_t half_sc = static_cast<size_t>(I_exp_loc) * kb_13;
                        std::vector<ue8m0_t> rm(2u * half_sc);
                        if (s1->dtype == S16_DTYPE_UE8M0 && s3->dtype == S16_DTYPE_UE8M0) {
                            if (rt::memcpy_d2h(rm.data(), main_pack_loader.tensor_ptr(*s1), half_sc) != cudaSuccess) return false;
                            if (rt::memcpy_d2h(rm.data() + half_sc, main_pack_loader.tensor_ptr(*s3), half_sc) != cudaSuccess) return false;
                        } else if (s1->dtype == S16_DTYPE_UE8M0_SFATOM && s3->dtype == S16_DTYPE_UE8M0_SFATOM) {
                            std::vector<ue8m0_t> sf1(static_cast<size_t>(s1->nbytes));
                            std::vector<ue8m0_t> sf3(static_cast<size_t>(s3->nbytes));
                            if (rt::memcpy_d2h(sf1.data(), main_pack_loader.tensor_ptr(*s1), sf1.size()) != cudaSuccess) return false;
                            if (rt::memcpy_d2h(sf3.data(), main_pack_loader.tensor_ptr(*s3), sf3.size()) != cudaSuccess) return false;
                            SfAtom32x4::unswizzle_scales(sf1.data(), I_exp_loc, kb_13, rm.data());
                            SfAtom32x4::unswizzle_scales(sf3.data(), I_exp_loc, kb_13, rm.data() + half_sc);
                        } else {
                            if (out_err) *out_err = "Unsupported split scale codec in fallback repacker";
                            return false;
                        }
                        std::vector<ue8m0_t> swz(w13_sf_stride);
                        SfAtom32x4::swizzle_scales(rm.data(), 2u * I_exp_loc, kb_13, swz.data());
                        if (rt::memcpy_h2d(w13_s_dst + le * w13_sf_stride, swz.data(), w13_sf_stride) != cudaSuccess) return false;
                    }

                    const auto* e2 = main_pack_loader.find_entry(pack::k31_tensor_name(S16_PAT_MOE_EXPERT_W2_PACKED, L, ge));
                    const auto* s2 = main_pack_loader.find_entry(pack::k31_tensor_name(S16_PAT_MOE_EXPERT_W2_SCALE, L, ge));
                    if (!e2 || !s2) return false;
                    if (rt::memcpy_d2d_async(w2_p_dst + le * w2_pk_stride, main_pack_loader.tensor_ptr(*e2), w2_pk_stride, streams.compute_stream()) != cudaSuccess) return false;
                    if (s2->dtype == S16_DTYPE_UE8M0_SFATOM) {
                        if (rt::memcpy_d2d_async(w2_s_dst + le * w2_sf_stride, main_pack_loader.tensor_ptr(*s2), w2_sf_stride, streams.compute_stream()) != cudaSuccess) return false;
                    } else {
                        std::vector<ue8m0_t> rm(static_cast<size_t>(H_lat) * kb_2);
                        if (rt::memcpy_d2h(rm.data(), main_pack_loader.tensor_ptr(*s2), rm.size()) != cudaSuccess) return false;
                        std::vector<ue8m0_t> swz(w2_sf_stride);
                        SfAtom32x4::swizzle_scales(rm.data(), H_lat, kb_2, swz.data());
                        if (rt::memcpy_h2d(w2_s_dst + le * w2_sf_stride, swz.data(), w2_sf_stride) != cudaSuccess) return false;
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

        if (!dld && ((main_pack_loader.header().flags & S16_PACK_FLAG_HAS_DSPARK) ||
                     ((init_cfg.init_flags & S16_INIT_FLAG_DSPARK) && init_cfg.max_tree_nodes > 1u))) {
            if (out_err) *out_err = "Missing DSpark companion weights";
            return false;
        }
        if (dld != nullptr) {
            if (!dld->validate_dspark_layout(cfg, R, W, pfx, dspark.markov_w1_replicated, out_err))
                return false;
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
            const auto w1_name = pack::dspark_tensor_name(S16_DSPARK_PAT_MARKOV_W1_WEIGHT, -1, pfx);
            const size_t full_w1 = static_cast<size_t>(cfg.vocab_size) * MR;
            dspark.d_markov_w1 = req_bf16(*dld, w1_name,
                dspark.markov_w1_replicated ? full_w1 : static_cast<size_t>(V_loc) * MR);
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
    uint16_t& out_startup_flags,
    GpuRunnerHandle** out_runner,
    std::string* out_err)
{
    if (!out_runner) return S16_ERR_INVALID_ARG;
    *out_runner = nullptr;

    auto r = std::unique_ptr<GpuRunnerHandle>(new (std::nothrow) GpuRunnerHandle());
    if (!r) return S16_ERR_OOM_UMA_FLOOR;

    r->device_ordinal = resolve_device_ordinal(init_cfg.rank);
    r->init_cfg       = init_cfg;
    r->modes          = RuntimeModes::from_env();
    r->parity_probes_enabled = parity_probes_enabled(init_cfg.init_flags, std::getenv("S16_ENABLE_PARITY_PROBES"));
    r->profile        = r->modes.profile && (!init_cfg.rank || r->modes.profile_all_ranks);
    r->cfg            = model_cfg;
    r->uma_floor = std::max<uint64_t>(init_cfg.uma_free_floor_bytes, S16_GB10_UMA_SAFE_FLOOR_BYTES);
    if (const char* cg = std::getenv("S16_CUDA_GRAPHS")) {
        r->use_cuda_graphs = (std::atoi(cg) != 0);
    }
    if (const char* wg = std::getenv("S16_WHOLE_GRAPH")) {
        r->use_whole_graph = std::strcmp(wg, "0") != 0;
    }

    // A blocking launch cannot return control to the host doorbell loop.
    if (const char* blocking = std::getenv("CUDA_LAUNCH_BLOCKING")) {
        if (std::atoi(blocking) != 0) r->use_whole_graph = false;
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
                hdr.ep_rank != init_cfg.rank / init_cfg.moe_tp_size ||
                hdr.moe_tp_rank != init_cfg.rank % init_cfg.moe_tp_size ||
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

    if ((r->dspark_pack_loader.is_loaded() && !model_cfg.has_dspark) || !r->bind_loaded_pack_weights(out_err)) {
        return S16_ERR_PACK_CORRUPT;
    }

    out_startup_flags = 0u;
    if (r->dspark.loaded) out_startup_flags |= kStartupFlagDsparkLoaded;
    if (r->dspark.markov_w1_replicated) out_startup_flags |= kStartupFlagMarkovW1Repl;
    if (r->dspark_pack_loader.is_loaded())
        r->pack_digest = pack::include_companion_digest(r->pack_digest, r->dspark_pack_loader.header());
    if (out_pack_digest) *out_pack_digest = r->pack_digest;
    *out_runner = r.release();
    return S16_OK;
}

constexpr uint64_t kMlaQaMargin = 1024ULL << 20;

size_t mla_qa_stride(const S16ModelConfig& cfg) {
    return align_up_sz(static_cast<size_t>(cfg.q_lora_rank) * cfg.hidden_size * sizeof(bf16_t));
}

// Called with only the small decode workspace, before sizing prefill.
// Votes bracket the copies so no rank can publish a partial replica or
// drop a collective on its own.
bool replicate_mla_qa(GpuRunnerHandle* r) {
    constexpr uint32_t W = 16u;
    const auto& cfg = r->cfg;
    const uint32_t local_rows = cfg.q_lora_rank / W;
    const size_t row_bytes = static_cast<size_t>(cfg.hidden_size) * sizeof(bf16_t);
    const size_t stride = mla_qa_stride(cfg);
    const size_t total = cfg.num_mla_layers * stride;
    const uint64_t floor = std::max<uint64_t>(r->uma_floor, S16_GB10_UMA_SAFE_FLOOR_BYTES) + kMlaQaMargin;
    auto& slab = r->mla_qa_repl_slab;
    uint64_t init_seq = 1u;  // The fabric maintains its own monotonic wire sequence.
    std::array<uint32_t, W> votes{};
    auto vote = [&](uint32_t local) {
        return r->fabric->pair_ag16(init_seq++, &local, sizeof(local), votes.data());
    };

    // A zero capacity vetoes replication. Smaller activation workspaces may
    // hold only part of a full [Rq,H] matrix in the coherent RX half.
    uint32_t capacity = row_bytes ? static_cast<uint32_t>(
        std::min<size_t>(local_rows, r->coll_half_bytes / (W * row_bytes))) : 0u;
    if (capacity && !slab.allocate(total, r->device_ordinal, floor)) {
        (void)cudaGetLastError();
        capacity = 0u;
    }
    if (!vote(capacity)) return false;
    const uint32_t chunk_rows = *std::min_element(votes.begin(), votes.end());
    if (!chunk_rows) {
        slab.release();
        return true;
    }

    auto* base = static_cast<uint8_t*>(slab.data());
    const auto stream = r->streams.compute_stream();
    bool copied = true;
    for (uint32_t l = 0; l < cfg.num_hidden_layers; ++l) {
        if (!cfg.is_mla_layer(l)) continue;
        const auto* src = r->layers[l].d_mla_q_a_proj;
        auto* dst = base + stride * cfg.mla_ordinal(l);
        for (uint32_t first = 0; first < local_rows; first += chunk_rows) {
            const size_t bytes = std::min(chunk_rows, local_rows - first) * row_bytes;
            if (copied) {
                copied = rt::memcpy_d2d_async(r->h_coll_tx, src + static_cast<size_t>(first) * cfg.hidden_size,
                                              bytes, stream) == cudaSuccess &&
                         rt::stream_sync(stream) == cudaSuccess;
            }
            // Keep the wire schedule identical even if a local copy failed.
            if (!copied) std::memset(r->h_coll_tx, 0, bytes);
            if (!r->fabric->pair_ag16(init_seq++, r->h_coll_tx, bytes, r->h_coll_rx)) return false;
            if (!copied) continue;
            // Rank k owns rows [k*local_rows,(k+1)*local_rows). A full gather
            // is already [Rq,H]. Only partial gathers need a strided copy.
            if (chunk_rows == local_rows) {
                copied = rt::memcpy_d2d_async(dst, r->h_coll_rx, W * bytes, stream) == cudaSuccess;
            } else {
                for (uint32_t rk = 0; copied && rk < W; ++rk) {
                    copied = rt::memcpy_d2d_async(dst + (rk * local_rows + first) * row_bytes,
                                                  r->h_coll_rx + rk * bytes, bytes, stream) == cudaSuccess;
                }
            }
            if (rt::stream_sync(stream) != cudaSuccess) copied = false;
        }
    }
    if (!copied) (void)cudaGetLastError();
    if (!vote(copied && cuda_runtime::verify_uma_allocation_headroom(0u, floor))) return false;
    if (std::find(votes.begin(), votes.end(), 0u) != votes.end()) {
        slab.release();
        return true;
    }
    for (uint32_t l = 0; l < cfg.num_hidden_layers; ++l) {
        if (!cfg.is_mla_layer(l)) continue;
        auto& ly = r->layers[l];
        ly.d_mla_q_a_proj_repl = reinterpret_cast<const bf16_t*>(base + stride * cfg.mla_ordinal(l));
        ly.mla_qa_replicated = true;
    }
    if (r->init_cfg.rank == 0u && r->profile) {
        std::fprintf(stderr, "[mla] replicated q_a layers=%u bytes=%zu\n", cfg.num_mla_layers, total);
    }
    return true;
}

// Agree on the wire schedule before converting the weights. The production
// pack reserves the original BF16 KV-A and LN on every rank. A full fused
// MXFP8 front fits in that span, including its padded scale rows.
bool plan_prefill_and_replica(GpuRunnerHandle* r) {
    const auto& cfg = r->cfg;
    struct Vote { uint32_t pages, slices; PrefillMode dual; };
    Vote local{0u, 1u, PrefillMode::Unsplit};
#ifdef S16_DIRECT
    local.dual = r->modes.prefill_dual_mb;
    local.slices = std::max(1u, r->modes.prefill_rs_slices);
#endif
    if (!(r->init_cfg.init_flags & S16_INIT_FLAG_REPLICATE_MLA) &&
        (r->init_cfg.init_flags & S16_INIT_FLAG_DENSE_MXFP8) &&
        cfg.hidden_size == S16_K31_HIDDEN_SIZE && cfg.mla_num_heads == 96u &&
        cfg.num_mla_layers == 24u && r->owned_mla_count == 3u &&
        cfg.kv_lora_rank == 512u && cfg.qk_rope_head_dim == 64u &&
        cfg.qk_nope_head_dim == 128u && cfg.dsa_index_topk == 2048u &&
        cfg.routed_expert_hidden_size >= 6u * cfg.mla_kv_a_dim()) {
        local.pages = std::min(r->max_kv_pages, r->modes.mla_replica_tokens / kKvPageTokens);
        if (local.pages && !cuda_runtime::verify_uma_allocation_headroom(640ULL << 20, r->uma_floor))
            local.pages = 0u;
    }
    std::array<Vote, 16> votes{};
    if (!r->fabric->pair_ag16(1u, &local, sizeof(local), votes.data())) return false;
    const Vote requested = local;
    bool mismatch = false;
    for (const auto& v : votes) {
        mismatch |= v.pages != requested.pages || v.slices != requested.slices || v.dual != requested.dual;
        if (v.pages != local.pages) local.pages = 0u;
        if (v.slices != local.slices) local.slices = 1u;
        if (v.dual != local.dual) local.dual = PrefillMode::Unsplit;
    }
    if (!r->init_cfg.rank && (mismatch || r->profile)) {
        std::fprintf(stderr, "[prefill] %sreplica_pages=%u rs_slices=%u dual_mb=%u "
                     "(rank0 requested %u/%u/%u)\n", mismatch ? "rank mismatch, downgraded " : "",
                     local.pages, local.slices, unsigned(local.dual),
                     requested.pages, requested.slices, unsigned(requested.dual));
    }
    r->prefill_slices = local.slices;
    r->prefill_dual = local.dual;
    r->mla_replica.pages = local.pages;
    return true;
}

// Give the existing prefill workspace priority. A single veto drops all
// replicas before the first owner broadcast. Never publish a partial pool.
bool replicate_mla_kva(GpuRunnerHandle* r) {
    auto& coverage = r->mla_replica;
    if (!coverage.pages) return true;
    const auto& cfg = r->cfg;
    const uint32_t tokens = coverage.pages * kKvPageTokens;
    const size_t bytes = size_t(cfg.num_mla_layers - r->owned_mla_count) * tokens * sizeof(MlaFp8TokenEntry);
    const auto k = cfg.hidden_size;
    const uint32_t kva = cfg.mla_kv_a_dim();
    const size_t fp_bytes = size_t(kva) * k;
    const size_t sc_bytes = kva * Mxfp8Mat::scale_stride(k);
    const size_t ln_bytes = cfg.kv_lora_rank * sizeof(bf16_t);
    const uint32_t packet = static_cast<uint32_t>(16u + fp_bytes + sc_bytes + ln_bytes);
    auto& slab = r->mla_replica_slab;
    bool ready = r->dense_mxfp8_active && packet <= r->coll_half_bytes &&
                 cuda_runtime::verify_uma_allocation_headroom(640ULL << 20, r->uma_floor);
    for (uint32_t l = 0; ready && l < cfg.num_hidden_layers; ++l) {
        if (!cfg.is_mla_layer(l)) continue;
        const auto& ly = r->layers[l];
        ready = ly.mla_front_fused ? bool(ly.mx_mla_front) : bool(ly.mx_mla_kva);
    }
    if (ready && !slab.allocate(bytes, r->device_ordinal, r->uma_floor)) {
        (void)cudaGetLastError();
        ready = false;
    }
    uint64_t seq = 1u;
    std::array<uint32_t, 16> votes{};
    auto agree = [&](uint32_t ok) {
        return r->fabric->pair_ag16(seq++, &ok, sizeof(ok), votes.data());
    };
    if (!agree(ready)) return false;
    if (std::find(votes.begin(), votes.end(), 0u) != votes.end()) {
        slab.release();
        coverage.pages = 0u;
        return true;
    }

    const auto stream = r->streams.compute_stream();
    auto* tx = r->h_coll_tx;
    uint32_t plane = 0u;
    bool ok = true;
    for (uint32_t l = 0; l < cfg.num_hidden_layers; ++l) {
        if (!cfg.is_mla_layer(l)) continue;
        auto& ly = r->layers[l];
        const uint32_t mo = cfg.mla_ordinal(l);
        const bool owner = r->mla_ord_to_owned[mo] >= 0;
        if (!owner) r->mla_ord_to_replica[mo] = plane++;
        if (ly.mla_front_fused) {
            const size_t first = (ly.mla_qa_replicated || r->mla_qa_sharded ? 0u : cfg.q_lora_rank / 16u) +
                cfg.dsa_index_head_dim + cfg.dsa_index_num_heads + cfg.mla_o_dim() / 16u;
            ly.mx_mla_kva = ly.mx_mla_front.slice(first, k);
        }
        auto transfer = [&](bool send) {
            auto copy = [&](size_t off, const void* ptr, size_t n) {
                if (!ok) return;
                ok = (send ? rt::memcpy_d2d_async(tx + off, ptr, n, stream)
                           : rt::memcpy_d2d_async(const_cast<void*>(ptr), tx + off, n, stream)) == cudaSuccess;
            };
            copy(16u, ly.mx_mla_kva.fp8, fp_bytes);
            copy(16u + fp_bytes, ly.mx_mla_kva.sc, sc_bytes);
            copy(16u + fp_bytes + sc_bytes, ly.d_mla_kv_a_ln, ln_bytes);
            if (rt::stream_sync(stream) != cudaSuccess) ok = false;
        };
        if (owner) {
            transfer(true);
            std::memset(tx, 0, 16u);
            std::memcpy(tx, &packet, sizeof(packet));
        }
        if (!r->fabric->owner_cache_broadcast(seq++, mo, tx, packet)) return false;
        if (!owner) transfer(false);
    }
    if (!agree(ok) || std::find(votes.begin(), votes.end(), 0u) != votes.end()) return false;
    r->d_mla_replica_pool = static_cast<MlaFp8TokenEntry*>(slab.data());
    r->mla_replica_tokens = tokens;
    if (!r->init_cfg.rank && r->profile)
        std::fprintf(stderr, "[mla] replica pages=%u planes=%u bytes=%zu kva=in-place\n",
                     coverage.pages, plane, bytes);
    return true;
}

// The original BF16 span is writable during bind. A skipped matrix keeps its
// null descriptor and continues to use the original BF16 bytes.
bool quantize_dense_matrix_in_place(
    const bf16_t* src, uint32_t N, uint32_t K, Mxfp8Mat& dst,
    DeviceWeightSlabAllocator& tmp, cudaStream_t stream)
{
    if (!src || !N || !K || (K & 31u)) return true;
    const size_t elems = static_cast<size_t>(N) * K;
    if (elems > std::numeric_limits<size_t>::max() / sizeof(bf16_t)) return false;
    const size_t padded_kb4 = Mxfp8Mat::scale_stride(K);
    const size_t scale_offset = align_up_sz(elems);
    const size_t scale_bytes = N * padded_kb4;
    const size_t src_bytes = elems * sizeof(bf16_t);
    if (scale_offset + scale_bytes > src_bytes) return true;

    auto* base = reinterpret_cast<uint8_t*>(const_cast<bf16_t*>(src));
    auto* fp8 = reinterpret_cast<fp8_e4m3_t*>(base);
    auto* scales = reinterpret_cast<ue8m0_t*>(base + scale_offset);
    auto* scratch = static_cast<uint8_t*>(tmp.data());

    // FP8 advances at half the BF16 rate. Scales start near the middle of
    // the source, so for multi-chunk matrices stage them at the end of tmp
    // until every BF16 row has been read. All operations use the same stream.
    const bool chunked = src_bytes > tmp.size();
    const size_t reserved = chunked ? align_up_sz(scale_bytes) : 0u;
    const size_t row_bytes = static_cast<size_t>(K) * sizeof(bf16_t);
    if (reserved + row_bytes > tmp.size()) return true;
    const size_t capacity = (tmp.size() - reserved) / row_bytes;
    auto* scale_out = chunked ? reinterpret_cast<ue8m0_t*>(scratch + tmp.size() - reserved) : scales;
    for (size_t first = 0; first < N; ) {
        const auto count = static_cast<uint32_t>(std::min<size_t>(N - first, capacity));
        if (rt::memcpy_d2d_async(scratch, src + first * K, count * row_bytes, stream) != cudaSuccess ||
            kernels::launch_quantize_bf16_weight_to_mxfp8_rowmajor(
                reinterpret_cast<const bf16_t*>(scratch), fp8 + first * K,
                scale_out + first * padded_kb4, count, K, stream, true) != cudaSuccess) return false;
        first += count;
    }
    if (chunked && rt::memcpy_d2d_async(scales, scale_out, scale_bytes, stream) != cudaSuccess) return false;
    dst = {fp8, scales, true};
    return true;
}

s16_status_t quantize_dense_weights_mxfp8(GpuRunnerHandle* r, bool pack_head) {
    const auto& cfg = r->cfg;
    const uint32_t W = r->init_cfg.world_size;
    const uint32_t H = cfg.hidden_size;
    // Diagnostic for comparing the original BF16 routed-down projection.
    // Replicated MLA Q-A was already MXFP8 in the original packed layout.
    const bool pack_target = (r->init_cfg.init_flags & S16_INIT_FLAG_DENSE_MXFP8) != 0u;
    const char* legacy = std::getenv("S16_LEGACY_DENSE_PACK");
    const bool pack_down = pack_target && !(legacy && std::strcmp(legacy, "1") == 0);
    const uint32_t layout = pack_down ? 2u : pack_target ? 1u : 0u;
    uint64_t init_seq = 1u;
    bool ok = true;
    auto unanimous = [&](bool& ready) {
        if (W != 16u || !r->fabric) return true;
        const ConversionVote local{layout, ok, ready};
        std::array<ConversionVote, 16> votes{};
        if (!r->fabric->pair_ag16(init_seq++, &local, sizeof(local), votes.data())) return false;
        return agree_conversion(votes, ok, ready);
    };

    // Match engine_c_api.cpp's probe policy. Parity probes need the original
    // weights, so a probe request also vetoes destructive conversion.
    const bool probes = r->parity_probes_enabled;
    DeviceWeightSlabAllocator tmp_q_slab;
    bool ready = !probes && tmp_q_slab.allocate(64ULL << 20, r->device_ordinal, r->uma_floor);
    if (!ready && !probes) (void)cudaGetLastError();
    if (!unanimous(ready)) return S16_ERR_RDMA_FAULT;
    if (!ready) {
        tmp_q_slab.release();
        return probes ? S16_OK : S16_ERR_OOM_UMA_FLOOR;
    }

    const auto stream = r->streams.compute_stream();
    auto pack = [&](const bf16_t* src, uint32_t n, uint32_t k, Mxfp8Mat& dst) {
        if (ok) ok = quantize_dense_matrix_in_place(src, n, k, dst, tmp_q_slab, stream);
    };
    for (uint32_t l = 0; pack_target && ok && l < cfg.num_hidden_layers; ++l) {
        auto& ly = r->layers[l];
        if (cfg.is_kda_layer(l)) {
            const uint32_t H_loc = cfg.kda_num_heads / W;
            const uint32_t P_loc = H_loc * cfg.kda_head_dim;
            const uint32_t Rf = cfg.kda_forget_rank;
            const uint32_t Rf_loc = ly.kda_fa_replicated ? Rf : Rf / W;
            if (ly.kda_in_fused_6) {
                pack(ly.d_kda_q_proj, 4u * P_loc + H_loc + Rf_loc, H, ly.mx_kda_q);
            } else {
                pack(ly.d_kda_q_proj, P_loc, H, ly.mx_kda_q);
                pack(ly.d_kda_k_proj, P_loc, H, ly.mx_kda_k);
                pack(ly.d_kda_v_proj, P_loc, H, ly.mx_kda_v);
                pack(ly.d_attn_g_proj, P_loc, H, ly.mx_attn_g);
                pack(ly.d_kda_b_proj, H_loc, H, ly.mx_kda_b);
                pack(ly.d_kda_f_a_proj, Rf_loc, H, ly.mx_kda_fa);
            }
            pack(ly.d_kda_f_b_proj, P_loc, Rf, ly.mx_kda_fb);
            pack(ly.d_attn_o_proj, H, P_loc, ly.mx_attn_o);
        } else {
            const uint32_t H_loc = cfg.mla_num_heads / W;
            const uint32_t O_loc = H_loc * cfg.v_head_dim;
            const uint32_t Rq = cfg.q_lora_rank;
            const uint32_t Hidx = cfg.dsa_index_num_heads;
            const uint32_t Didx = cfg.dsa_index_head_dim;
            const bool owned = r->mla_ord_to_owned[cfg.mla_ordinal(l)] >= 0;
            const uint32_t Kva = owned || r->mla_replica.pages ? cfg.mla_kv_a_dim() : 0u;
            if (ly.mla_qa_replicated) pack(ly.d_mla_q_a_proj_repl, Rq, H, ly.mx_mla_qa);
            else if (r->mla_qa_sharded || !ly.mla_front_fused)
                pack(ly.d_mla_q_a_proj, Rq / W, H, ly.mx_mla_qa);
            if (ly.mla_front_fused) {
                const uint32_t prefix = ly.mla_qa_replicated || r->mla_qa_sharded ? 0u : Rq / W;
                const auto* front = prefix ? ly.d_mla_q_a_proj : ly.d_dsa_wk;
                pack(front, prefix + Didx + Hidx + O_loc + Kva, H, ly.mx_mla_front);
            } else {
                pack(ly.d_dsa_wk, Didx, H, ly.mx_dsa_wk);
                pack(ly.d_attn_g_proj, O_loc, H, ly.mx_attn_g);
                if (Kva) pack(ly.d_mla_kv_a_proj, Kva, H, ly.mx_mla_kva);
                if (ly.d_dsa_w_proj_all) pack(ly.d_dsa_w_proj_all, Hidx, H, ly.mx_dsa_w_proj);
                else pack(ly.d_dsa_w_proj_loc, Hidx / W, H, ly.mx_dsa_w_proj);
            }
            // A short context reads just the q_b prefix. Both row-major
            // arrays retain their original base addresses for that prefix.
            const uint32_t qb = H_loc * cfg.mla_qk_head_dim();
            const uint32_t wqb = (Hidx / W) * Didx;
            pack(ly.d_mla_q_b_proj, qb + (ly.mla_qb_wqb_fused ? wqb : 0u), Rq, ly.mx_mla_qb);
            if (!ly.mla_qb_wqb_fused) pack(ly.d_dsa_wq_b, wqb, Rq, ly.mx_dsa_wqb);
            pack(ly.d_attn_o_proj, H, O_loc, ly.mx_attn_o);
        }

        if (cfg.is_dense_mlp_layer(l)) {
            const uint32_t I_loc = cfg.intermediate_size / W;
            pack(ly.d_dense_gate, ly.dense_gu_fused ? 2u * I_loc : I_loc, H, ly.mx_dense_gate);
            if (!ly.dense_gu_fused) pack(ly.d_dense_up, I_loc, H, ly.mx_dense_up);
            pack(ly.d_dense_down, H, I_loc, ly.mx_dense_down);
        } else {
            // The projection is independent of the BF16 router, even when
            // the original allocation placed their rows back to back.
            if (pack_down)
                pack(ly.d_moe_routed_down, cfg.routed_expert_hidden_size / W, H, ly.mx_moe_routed_down);
            const uint32_t Ish_loc = cfg.shared_intermediate_size / W;
            pack(ly.d_moe_sh_gate, ly.moe_sh_gu_fused ? 2u * Ish_loc : Ish_loc, H, ly.mx_moe_sh_gate);
            if (!ly.moe_sh_gu_fused) pack(ly.d_moe_sh_up, Ish_loc, H, ly.mx_moe_sh_up);
            pack(ly.d_moe_sh_down, H, Ish_loc, ly.mx_moe_sh_down);
            pack(ly.d_moe_routed_up, H, cfg.routed_expert_hidden_size / W, ly.mx_moe_routed_up);
        }
    }

    const uint32_t V_loc = cfg.vocab_size / W;
    auto& ds = r->dspark;
    // Every rank must enter the fusion vote even if its target pack failed
    // or no DSpark weights were loaded. Only the local work is conditional.
    {
        const uint32_t H_d = cfg.dspark_hidden_size;
        const uint32_t Q_loc = (cfg.dspark_num_q_heads / W) * cfg.dspark_head_dim;
        const uint32_t K_loc = (cfg.dspark_num_kv_heads / W) * cfg.dspark_head_dim;
        const uint32_t I_loc = cfg.dspark_intermediate_size / W;
        // Capture each original K/V before any in-place QKV conversion.
        // Layout is [layer, K or V, local channel, hidden]. The packed copy
        // is used only for proposals. Target weights and logits are unchanged.
        const uint32_t layers = cfg.dspark_num_layers;
        const uint32_t width = 2u * K_loc * layers;
        const size_t part = static_cast<size_t>(K_loc) * H_d;
        auto& kv = r->dspark_context_kv_slab;
        bool fused = ok && ds.loaded && layers == S16_DSPARK_NUM_LAYERS && ds.layers.size() == layers &&
                     width <= H_d && K_loc && kv.allocate(layers * (2u * part + cfg.dspark_head_dim) * sizeof(bf16_t),
                                                          r->device_ordinal, r->uma_floor);
        if (!fused && ok && ds.loaded) (void)cudaGetLastError();
        if (!unanimous(fused)) return S16_ERR_RDMA_FAULT;
        if (fused) {
            auto* base = static_cast<bf16_t*>(kv.data());
            for (uint32_t l = 0; ok && l < layers; ++l) {
                auto* dst = base + 2u * l * part;
                auto* norm = base + 2u * layers * part + l * cfg.dspark_head_dim;
                ok = rt::memcpy_d2d_async(norm, ds.layers[l].d_k_norm,
                                          cfg.dspark_head_dim * sizeof(bf16_t), stream) == cudaSuccess &&
                     rt::memcpy_d2d_async(dst, ds.layers[l].d_k_proj, part * sizeof(bf16_t), stream) == cudaSuccess &&
                     rt::memcpy_d2d_async(dst + part, ds.layers[l].d_v_proj, part * sizeof(bf16_t), stream) == cudaSuccess;
            }
            pack(base, width, H_d, ds.mx_context_kv);
        } else {
            kv.release();
        }
        // Keep the tap fusion FC and VanillaMarkov W2 in their original BF16
        // layout for every path, including pending rows and prefix snapshots.
        for (auto& dl : ds.layers) {
            if (dl.qkv_fused) {
                pack(dl.d_q_proj, Q_loc + 2u * K_loc, H_d, dl.mx_q);
                // Committed rows project only the KV suffix of the packed QKV.
                if (dl.mx_q) {
                    dl.mx_k = dl.mx_q.slice(Q_loc, H_d);
                }
            } else {
                pack(dl.d_q_proj, Q_loc, H_d, dl.mx_q);
                pack(dl.d_k_proj, K_loc, H_d, dl.mx_k);
                pack(dl.d_v_proj, K_loc, H_d, dl.mx_v);
            }
            pack(dl.d_o_proj, H_d, Q_loc, dl.mx_o);
            pack(dl.d_gate_proj, dl.gu_fused ? 2u * I_loc : I_loc, H_d, dl.mx_gate);
            if (!dl.gu_fused) pack(dl.d_up_proj, I_loc, H_d, dl.mx_up);
            pack(dl.d_down_proj, H_d, I_loc, dl.mx_down);
        }
    }

    if (pack_head) {
        pack(r->d_lm_head_shard, V_loc, H, r->mx_target_head);
        ok = ok && static_cast<bool>(r->mx_target_head);
    }

    // Drain even after a failed enqueue. Once any weights have been
    // overwritten, an error must stop startup on every rank.
    if (rt::stream_sync(stream) != cudaSuccess) ok = false;
    tmp_q_slab.release();
    if (!unanimous(ready)) return S16_ERR_RDMA_FAULT;
    if (!ok) return S16_ERR_INTERNAL;

    r->dense_mxfp8_active = pack_target;
    if (pack_head) {
        // Share a single packed head with the draft. Its BF16 source is gone.
        if (ds.loaded) ds.mx_lm_head = r->mx_target_head;
        return S16_OK;
    }
    // A BF16 target can still have an independent MXFP8 proposal head.
    auto& lm_slab = r->dspark_lm_mxfp8_slab;
    const size_t scale_offset = align_up_sz(static_cast<size_t>(V_loc) * H);
    const size_t scale_bytes = align_up_sz(V_loc * Mxfp8Mat::scale_stride(H));
    bool lm_ready = ds.loaded && (H & 31u) == 0u;
    if (lm_ready && !lm_slab.allocate(scale_offset + scale_bytes, r->device_ordinal, r->uma_floor)) {
        (void)cudaGetLastError();
        lm_ready = false;
    }
    if (!unanimous(lm_ready)) return S16_ERR_RDMA_FAULT;
    if (!lm_ready) {
        lm_slab.release();
    } else {
        auto* base = static_cast<uint8_t*>(lm_slab.data());
        auto* fp8 = reinterpret_cast<fp8_e4m3_t*>(base);
        auto* scales = reinterpret_cast<ue8m0_t*>(base + scale_offset);
        ok = kernels::launch_quantize_bf16_weight_to_mxfp8_rowmajor(
            r->d_lm_head_shard, fp8, scales, V_loc, H, stream, true) == cudaSuccess;
        if (rt::stream_sync(stream) != cudaSuccess) ok = false;
        if (!unanimous(lm_ready)) return S16_ERR_RDMA_FAULT;
        if (!ok) {
            lm_slab.release();
            return S16_ERR_INTERNAL;
        }
        ds.mx_lm_head = {fp8, scales, true};
    }
    return S16_OK;
}

// Wait for the conversion vote. Only legacy or unconverted layers need a
// contiguous BF16 copy of [routed_down; local router]. Never copy a matrix
// whose original BF16 storage has already been repacked in place.
static s16_status_t prepare_router_shards(GpuRunnerHandle* r) {
    const auto& cfg = r->cfg;
    const uint32_t W = r->init_cfg.world_size;
    if (W != 16u || !cfg.num_experts || cfg.num_experts % W) return S16_OK;
    const size_t gate = static_cast<size_t>(cfg.num_experts / W) * cfg.hidden_size;
    const size_t down = static_cast<size_t>(cfg.routed_expert_hidden_size / W) * cfg.hidden_size;
    const auto needs_copy = [&](const GpuLayerWeightPtrs& ly) {
        return ly.d_moe_gate_w && router_shard(W, cfg.num_experts, r->dense_mxfp8_active,
            static_cast<bool>(ly.mx_moe_routed_down)) == RouterShard::Bf16;
    };
    const size_t count = std::count_if(r->layers.begin(), r->layers.end(), needs_copy);
    const size_t stride = align_up_sz((down + gate) * sizeof(bf16_t));
    auto& slab = r->bf16_router_slab;
    bool ok = !count || slab.allocate(count * stride, r->device_ordinal, r->uma_floor);
    const auto stream = r->streams.compute_stream();
    size_t offset = 0;
    for (auto& ly : r->layers) {
        if (!ok || !needs_copy(ly)) continue;
        auto* shard = reinterpret_cast<bf16_t*>(static_cast<uint8_t*>(slab.data()) + offset);
        const auto* local_gate = ly.d_moe_gate_w + r->init_cfg.rank * gate;
        ok = rt::memcpy_d2d_async(shard, ly.d_moe_routed_down, down * sizeof(bf16_t), stream) == cudaSuccess &&
             rt::memcpy_d2d_async(shard + down, local_gate, gate * sizeof(bf16_t), stream) == cudaSuccess;
        ly.d_moe_down_gate_shard = shard;
        offset += stride;
    }
    if (count && rt::stream_sync(stream) != cudaSuccess) ok = false;
    if (r->fabric) {
        const uint32_t local = ok ? static_cast<uint32_t>(count) : UINT32_MAX;
        std::array<uint32_t, 16> votes{};
        if (!r->fabric->pair_ag16(1u, &local, sizeof(local), votes.data())) return S16_ERR_RDMA_FAULT;
        for (const auto vote : votes) {
            if (vote == UINT32_MAX) return S16_ERR_OOM_UMA_FLOOR;
            if (vote != local) return S16_ERR_STARTUP_DISAGREE;
        }
    }
    return ok ? S16_OK : S16_ERR_OOM_UMA_FLOOR;
}

// Gather four contiguous quarters directly from the device plane into the
// single coherent staging slab. Both packed weights and whole scale atoms
// have 16-byte aligned strips, including the 192-byte W2 subrows.
__global__ void s16_ep2_pack_quarters_kernel(
    const uint4* __restrict__ src, uint4* __restrict__ dst, uint32_t quarter, uint32_t strip)
{
    const uint32_t i = blockIdx.x * blockDim.x + threadIdx.x;
    const uint32_t slot = blockIdx.y;
    if (i < quarter) dst[slot * quarter + i] = src[ep2::source_vector(slot, i, strip)];
}

template <uint32_t Tag>
__global__ void s16_ep1_pack_halves_kernel(const void* input, void* output, uint32_t half_units)
{
    constexpr auto P = static_cast<ep16::Plane>(Tag);
    using Unit = std::conditional_t<ep1::unit_bytes(P) == 16u, uint4,
                 std::conditional_t<ep1::unit_bytes(P) == 4u, uint32_t, uint16_t>>;
    const auto* src = static_cast<const Unit*>(input);
    auto* dst = static_cast<Unit*>(output);
    const uint32_t i = blockIdx.x * blockDim.x + threadIdx.x;
    const uint32_t half = blockIdx.y;
    if (i < half_units) dst[half * half_units + i] = src[ep1::source_unit(P, half, i)];
}

// This is a startup-only layout conversion. Read and update the private
// allocation already populated by the loader. No model file is writable.
static s16_status_t reshard_ep8(GpuRunnerHandle* r, bool to_ep2, bool to_ep1) {
    using ep16::Plane;
    const uint32_t rank = r->init_cfg.rank;
    if (!r->fabric || r->init_cfg.world_size != 16u) return S16_ERR_INVALID_ARG;
    uint64_t seq = 1u;
    auto agree = [&](bool ready) {
        const uint32_t flag = ready ? 1u : 0u;
        std::array<uint32_t, 16> votes{};
        return r->fabric->pair_ag16(seq++, &flag, sizeof(flag), votes.data()) &&
               std::find(votes.begin(), votes.end(), 0u) == votes.end();
    };
    const auto& hdr = r->main_pack_loader.header();
    bool valid = (to_ep2 || r->topo.intra_switch_sibling_rank(rank) == (rank ^ 1u)) &&
                 hdr.world_size == 16u && hdr.rank == rank && hdr.ep_size == 8u &&
                 hdr.moe_tp_size == 2u && hdr.ep_rank == rank / 2u && hdr.moe_tp_rank == rank % 2u &&
                 r->layers.size() == r->cfg.num_hidden_layers &&
                 r->init_cfg.ep_size == 8u && r->init_cfg.moe_tp_size == 2u &&
                 r->cfg.num_experts == 896u && r->cfg.routed_expert_hidden_size == 3584u &&
                 r->cfg.moe_intermediate_size == 3072u;
    for (uint32_t i = 0; i < r->layers.size(); ++i) {
        const auto& layer = r->layers[i];
        if (r->cfg.is_dense_mlp_layer(i)) {
            valid = valid && layer.experts.size() == 0u;
            continue;
        }
        valid = valid && layer.experts.size() == 112u &&
                layer.experts.begin0 == (rank / 2u) * 112u &&
                layer.d_w13_packed && layer.d_w13_sfatom && layer.d_w2_packed && layer.d_w2_sfatom;
    }
    ep2::Plan plan{}, peer_plan{};
    if (to_ep2) {
        const ep2::Vote local{r->topo.entry(rank).island_group, hdr.ep_rank, hdr.moe_tp_rank, valid};
        std::array<ep2::Vote, 16> votes{};
        if (!r->fabric->pair_ag16(seq++, &local, sizeof(local), votes.data())) return S16_ERR_RDMA_FAULT;
        if (!ep2::make_plan(r->topo, votes, rank, plan)) return S16_ERR_STARTUP_DISAGREE;
        const auto peer = r->topo.cross_island_direct_partner_rank(rank);
        if (to_ep1 && !ep2::make_plan(r->topo, votes, peer, peer_plan)) return S16_ERR_STARTUP_DISAGREE;
    } else if (!agree(valid)) {
        return S16_ERR_STARTUP_DISAGREE;
    }

    // A single coherent plane can be reached by both the GPU copy kernel
    // and the CPU permutation. Release it before allocating the KV pools.
    CoherentHostNumaDirectMrAllocator tmp;
    std::unique_ptr<ep16::Scratch> scratch(to_ep2 ? nullptr : new (std::nothrow) ep16::Scratch);
    const size_t maximum = ep16::plane_bytes(Plane::W13);
    if (!agree((to_ep2 || scratch) && cuda_runtime::verify_uma_allocation_headroom(maximum, r->uma_floor) &&
               tmp.allocate_raw_coherent(maximum, r->device_ordinal, 0))) return S16_ERR_OOM_UMA_FLOOR;
    const auto stream = r->streams.compute_stream();
    auto* stage = static_cast<uint8_t*>(tmp.base_ptr());
    auto copy = [&](void* dst, const void* src, size_t bytes) {
        return rt::memcpy_d2d_async(dst, src, bytes, stream) == cudaSuccess &&
               rt::stream_sync(stream) == cudaSuccess;
    };
    auto transform = [&](Plane p, const void* weights) {
        const size_t bytes = ep16::plane_bytes(p);
        if (to_ep2) {
            const uint32_t quarter = static_cast<uint32_t>(bytes / 4u / sizeof(uint4));
            const dim3 grid((quarter + 255u) / 256u, 4u);
            S16_LAUNCH_KERNEL(s16_ep2_pack_quarters_kernel, grid, 256u, 0u, stream,
                static_cast<const uint4*>(weights), reinterpret_cast<uint4*>(stage),
                quarter, ep2::slice_bytes(p) / sizeof(uint4));
            if (!agree(cudaGetLastError() == cudaSuccess && rt::stream_sync(stream) == cudaSuccess))
                return false;
            if (!ep2::exchange(*r->fabric, seq, plan, stage, bytes / 4u)) return false;
            auto* dst = static_cast<uint8_t*>(const_cast<void*>(weights));
            if (!agree(copy(dst, stage, bytes))) return false;
            if (!to_ep1) return true;

            // Reuse the same coherent plane for both compact halves.
            const auto split = [&]<Plane P>() {
                constexpr uint32_t tag = static_cast<uint32_t>(P);
                const uint32_t count = static_cast<uint32_t>(bytes / (2u * ep1::unit_bytes(P)));
                const dim3 halves((count + 255u) / 256u, 2u);
                S16_LAUNCH_KERNEL((s16_ep1_pack_halves_kernel<tag>), halves, 256u, 0u, stream,
                    weights, stage, count);
            };
            switch (p) {
                case Plane::W13:      split.template operator()<Plane::W13>(); break;
                case Plane::W13Scale: split.template operator()<Plane::W13Scale>(); break;
                case Plane::W2:       split.template operator()<Plane::W2>(); break;
                case Plane::W2Scale:  split.template operator()<Plane::W2Scale>(); break;
            }
            if (!agree(cudaGetLastError() == cudaSuccess && rt::stream_sync(stream) == cudaSuccess))
                return false;
            const bool ok = ep1::exchange(*r->fabric, seq, r->topo.entry(rank).island_group,
                plan.experts, peer_plan.experts, stage, ep1::expert_bytes(p),
                [&](size_t off, const uint8_t* src, size_t n) {
                    return rt::memcpy_d2d_async(dst + off, src, n, stream) == cudaSuccess;
                });
            return agree(rt::stream_sync(stream) == cudaSuccess && ok);
        }
        if (!agree(copy(stage, weights, bytes))) return false;
        // Even ranks send their upper 56, odd ranks their lower 56.
        // Both retain [TP0 x 56][TP1 x 56] at the point of permutation.
        auto* send = stage + ((rank & 1u) ? 0u : bytes / 2u);
        if (!r->fabric->exchange_sibling_bytes(seq++, send, send, bytes / 2u)) return false;
        return agree(ep16::repack(p, stage, bytes, *scratch) &&
                     copy(const_cast<void*>(weights), stage, bytes));
    };
    for (const auto& layer : r->layers) {
        if (!layer.experts.size()) continue;
        if (!transform(Plane::W13, layer.d_w13_packed) ||
            !transform(Plane::W13Scale, layer.d_w13_sfatom) ||
            !transform(Plane::W2, layer.d_w2_packed) ||
            !transform(Plane::W2Scale, layer.d_w2_sfatom)) return S16_ERR_RDMA_FAULT;
    }
    for (auto& layer : r->layers) {
        if (!layer.experts.size()) continue;
        layer.experts = to_ep1 ? MoeExpertRange{0u, ep1::kExperts}
                               : to_ep2 ? plan.experts : MoeExpertRange{rank * 56u, 56u};
    }
    r->init_cfg.ep_size = to_ep1 ? 1u : to_ep2 ? 2u : 16u;
    r->init_cfg.moe_tp_size = 16u / r->init_cfg.ep_size;
    if (to_ep1) {
        std::fprintf(stderr, "[moe] ep1_tp16 shuffle complete rank=%u peer=%u ep_size=1 moe_tp_size=16 "
                     "experts=896 width=192\n", rank, r->topo.cross_island_direct_partner_rank(rank));
    } else if (to_ep2) {
        std::fprintf(stderr, "[moe] ep2_tp8 shuffle complete rank=%u slot=%u ep_size=2 moe_tp_size=8 "
                     "experts=%u+%u width=%u\n", rank, plan.slot, plan.experts.count0,
                     plan.experts.count1, ep2::kWidth);
    }
    return S16_OK;
}

bool prewarm_whole_pass_graphs(GpuRunnerHandle* r);

s16_status_t vt_bind_fabric_and_alloc_state(
    GpuRunnerHandle* r,
    const S16ClusterTopology& topo,
    S16Fabric* fabric,
    void* coherent_slab,
    const DirectSlabLayout& slab_layout,
    uint16_t startup_flags,
    s16_init_cfg_t& effective_cfg,
    std::string* out_err)
{
    auto& prefill_chunk_tokens = effective_cfg.prefill_chunk_tokens;
    if (!r || r->dense_mxfp8_active) return S16_ERR_INVALID_ARG;
    const bool to_ep2 = (startup_flags & kStartupFlagMoeEp2Tp8) != 0u;
    // Recheck the exact snapshot used for weight binding and graph policy.
    // No optional conversion or differently sized fabric call precedes this vote.
    auto local_modes = r->modes;
    if (r->parity_probes_enabled != bool(startup_flags & kStartupFlagParityProbes) ||
        local_modes != RuntimeModes::from_env()) local_modes.valid = 0;
    if (r->init_cfg.world_size == 16u && fabric) {
        std::array<RuntimeModes, 16> votes{};
        if (!fabric->pair_ag16(1u, &local_modes, sizeof(local_modes), votes.data())) return S16_ERR_RDMA_FAULT;
        if (!agree_runtime_modes(votes) || local_modes != votes.front()) return S16_ERR_STARTUP_DISAGREE;
    }
    if (!local_modes.valid) return S16_ERR_INVALID_ARG;
    (void)cudaSetDevice(r->device_ordinal);

    r->topo          = topo;
    r->fabric        = fabric;
    r->coherent_slab = coherent_slab;
    r->slab_layout   = slab_layout;
#ifdef S16_DIRECT
    // All ranks vote before any optional GPU/NIC work. An unsupported
    // topology or stale CPU/GPU/NIC line must prevent serving cached data.
    const uint32_t cached = direct::force_cached_requested();
    if (r->init_cfg.world_size == 16u && fabric && slab_layout.reduce_plane_bytes) {
        uint64_t seq = 1;
        std::array<uint32_t, 16> modes{};
        if (!fabric->pair_ag16(seq++, &cached, sizeof(cached), modes.data()) ||
            !std::all_of(modes.begin(), modes.end(), [&](uint32_t m) { return m == cached; }))
            return S16_ERR_STARTUP_DISAGREE;
        if (cached && !direct::probe_registered_planes(coherent_slab, slab_layout, *fabric, seq))
            return S16_ERR_RDMA_FAULT;
    } else if (cached) {
        return S16_ERR_INVALID_ARG;
    }
#endif
    // The handshake froze the mode on all ranks. Release the staging plane
    // before allocating any KV or activation storage.
    const bool ep16_required = (r->init_cfg.init_flags & S16_INIT_FLAG_REQUIRE_EP16) != 0u;
    if (to_ep2 || (ep16_required && r->init_cfg.ep_size != 16u)) {
        const auto status = reshard_ep8(r, to_ep2, (startup_flags & kStartupFlagMoeEp1Tp16) != 0u);
        if (status != S16_OK) return status;
    }
    effective_cfg.ep_size = r->init_cfg.ep_size;
    effective_cfg.moe_tp_size = r->init_cfg.moe_tp_size;

    const uint32_t W = r->init_cfg.world_size;
    const uint32_t R = r->init_cfg.rank;

    // No local allocation or CUDA failure may strand peers at the next
    // weights collective. Publish the first failed rank's status to all.
    auto vote_status = [&](s16_status_t local) -> s16_status_t {
        if (W != 16u || !fabric) return local;
        std::array<s16_status_t, 16> votes{};
        if (!fabric->pair_ag16(1u, &local, sizeof(local), votes.data())) return S16_ERR_RDMA_FAULT;
        for (auto status : votes) if (status != S16_OK) return status;
        return S16_OK;
    };

    r->mla_ord_to_owned.fill(-1);
    r->owned_mla_count = 0u;
    for (uint32_t ord = 0u; ord < r->cfg.num_mla_layers; ++ord) {
        const bool owns = (W < 16u) || (r->init_cfg.init_flags & S16_INIT_FLAG_REPLICATE_MLA)
                          || topo.is_mla_owner(R, ord);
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

    const bool pools = r->mla_fallback_slab.allocate(mla_pool_bytes, r->device_ordinal, r->uma_floor) &&
                       r->dsa_fallback_slab.allocate(dsa_pool_bytes, r->device_ordinal, r->uma_floor);
    if (auto status = vote_status(pools ? S16_OK : S16_ERR_OOM_UMA_FLOOR); status != S16_OK) {
        if (out_err) *out_err = "Failed allocating GPU OwnerCache MLA/DSA KV pools (UMA floor)";
        return status;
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

    // Size the FP32 delta pool for the actual tree limit. Raw conv projections remain BF16.
    r->delta_pool_rows = decode_pool_rows(max_slots, r->init_cfg.max_tree_nodes);
    // 64 lossless snapshots cost 1.674 GiB for FP32 SSM + BF16 conv and
    // 0.162 GiB for DSpark rings. Thin the 8K grid to 16K at 1M to stay
    // above the 10 GiB UMA floor with the full KV pool mapped.
    r->max_kda_snaps   = KdaSnapshotPool::gpu_capacity(r->max_kv_pages);

    // State is allocated once at bind, before whole or segment capture.
    // All attention launches share the same ordered compute stream.
    const size_t mla_bytes = W == 16u && r->cfg.num_mla_layers && r->cfg.kv_lora_rank == 512u
        ? kernels::owner_mla_scratch_bytes() : 0u;
    auto layout_state = [&](SlabSubAllocator& sub) {
        if (mla_bytes) r->owner_mla_scratch = {sub.alloc<uint8_t>(mla_bytes), mla_bytes};
        r->d_kda_ssm_state    = sub.alloc<float>(static_cast<size_t>(L_kda) * max_slots * ssm_per_ly);
        r->d_kda_conv_state   = sub.alloc<bf16_t>(static_cast<size_t>(L_kda) * max_slots * conv_per_ly);
        r->d_delta_k_f32     = sub.alloc<float>(static_cast<size_t>(L_kda) * r->delta_pool_rows * P_kda_loc);
        r->d_delta_v_f32     = sub.alloc<float>(static_cast<size_t>(L_kda) * r->delta_pool_rows * P_kda_loc);
        r->d_delta_g_f32     = sub.alloc<float>(static_cast<size_t>(L_kda) * r->delta_pool_rows * P_kda_loc);
        r->d_delta_beta_f32   = sub.alloc<float>(static_cast<size_t>(L_kda) * r->delta_pool_rows * H_kda_loc);
        r->d_raw_qkv_bf16     = sub.alloc<bf16_t>(static_cast<size_t>(L_kda) * r->delta_pool_rows * 3u * P_kda_loc);
        r->d_snap_ssm_f32     = sub.alloc<float>(static_cast<size_t>(r->max_kda_snaps) * L_kda * ssm_per_ly);
        r->d_snap_conv_bf16   = sub.alloc<bf16_t>(static_cast<size_t>(r->max_kda_snaps) * L_kda * conv_per_ly);
        r->d_slot_page_tables = sub.alloc<uint32_t>(static_cast<size_t>(max_slots) * r->max_pages_per_slot);
        r->d_slot_seq_lens    = sub.alloc<uint32_t>(max_slots);
        r->d_commits          = sub.alloc<kernels::TreeCommit>(max_slots);
        if (r->dspark.loaded && (r->init_cfg.init_flags & S16_INIT_FLAG_DSPARK) &&
            r->init_cfg.max_tree_nodes > 1u) {
            r->d_dspark_inv_freq = sub.alloc<float>(r->cfg.dspark_head_dim / 2u);
            r->d_dspark_rings = sub.alloc<bf16_t>(r->dspark_slot_elems() * (max_slots + r->max_kda_snaps));
            r->d_dspark_pending = sub.alloc<bf16_t>(static_cast<size_t>(max_slots) * kMaxWireTreeNodes *
                                                   (r->cfg.dspark_fusion_in_dim() / W));
        }
    };

    SlabSubAllocator st_dry;
    layout_state(st_dry);
    const bool state_allocated = r->state_slab.allocate(st_dry.cursor, r->device_ordinal, r->uma_floor);
    const auto initialized = !state_allocated ? S16_ERR_OOM_UMA_FLOOR :
        cudaMemsetAsync(r->state_slab.data(), 0, r->state_slab.size(), r->streams.compute_stream()) == cudaSuccess
        ? S16_OK : S16_ERR_INTERNAL;
    if (auto status = vote_status(initialized); status != S16_OK) {
        if (out_err) *out_err = "Failed allocating or clearing KDA state and page tables";
        return status;
    }
    SlabSubAllocator st_real;
    st_real.reset(r->state_slab.data(), r->state_slab.size());
    layout_state(st_real);
    const bool freq_ok = !r->d_dspark_inv_freq || kernels::launch_dspark_ring_frequencies(
        r->d_dspark_inv_freq, r->cfg.dspark_head_dim, r->cfg.dspark_rope_theta,
        r->streams.compute_stream()) == cudaSuccess;

    r->host_slot_seq_lens.assign(max_slots, 0u);
    r->host_slot_page_tables.assign(max_slots, {});
    r->last_verify_slot_base_row.assign(max_slots, 0u);
    r->last_verify_slot_nodes.assign(max_slots, 0u);
    r->dspark_pending_rows.assign(max_slots, 0u);
    r->dspark_snapshot_valid_from.assign(r->max_kda_snaps, 0u);
    r->dspark_valid_from.assign(max_slots, 0u);

    const bool production = W == 16u && r->fabric && r->cfg.num_hidden_layers >= 60u;
    const bool prewarm = production && r->use_cuda_graphs && r->use_whole_graph &&
                         !(r->init_cfg.init_flags & S16_INIT_FLAG_REPLICATE_MLA);
    const uint32_t init_act_rows = std::max<uint32_t>(
        64u, r->delta_pool_rows);
    const bool workspace = (!mla_bytes || (r->owner_mla_scratch.data && kernels::prepare_owner_mla() == cudaSuccess)) &&
                           r->ensure_activation_workspace(init_act_rows);
    const bool synced = rt::stream_sync(r->streams.compute_stream()) == cudaSuccess && freq_ok;
    if (auto status = vote_status(!workspace ? S16_ERR_OOM_UMA_FLOOR : synced ? S16_OK : S16_ERR_INTERNAL);
        status != S16_OK) {
        if (out_err) *out_err = "Failed allocating GPU activation + coherent HOST_NUMA workspace";
        return status;
    }

    if (W == 16u && r->fabric && r->cfg.num_mla_layers) {
        const char* env = std::getenv("S16_MLA_QA_SHARD");
        // Vote even on malformed input. No rank may skip a replication
        // collective or enqueue a new decode boundary on its own.
        const uint32_t mode = !env || !std::strcmp(env, "1") ? 1u :
                              !std::strcmp(env, "0") ? 0u : 2u;
        std::array<uint32_t, 16> votes{};
        if (!r->fabric->pair_ag16(1u, &mode, sizeof(mode), votes.data())) return S16_ERR_RDMA_FAULT;
        if (mode > 1u || !std::all_of(votes.begin(), votes.end(), [mode](auto v) { return v == mode; })) {
            if (out_err) *out_err = "S16_MLA_QA_SHARD must be 0 or 1 and identical on all ranks";
            return S16_ERR_INVALID_ARG;
        }
        r->mla_qa_sharded = mode == 1u;
        if (!r->mla_qa_sharded && !replicate_mla_qa(r)) {
            if (out_err) *out_err = "MLA q_a startup all-gather failed";
            return S16_ERR_RDMA_FAULT;
        }
        if (production && !r->mla_qa_sharded && !r->mla_qa_repl_slab.data()) {
            if (out_err) *out_err = "MLA q_a replication failed on at least one rank";
            return S16_ERR_OOM_UMA_FLOOR;
        }
    }
    if (production && !plan_prefill_and_replica(r)) return S16_ERR_RDMA_FAULT;
    if ((r->init_cfg.init_flags & S16_INIT_FLAG_DENSE_MXFP8) != 0u) {
        const auto status = quantize_dense_weights_mxfp8(r, (startup_flags & kStartupFlagMxfp8Head) != 0u);
        if (status != S16_OK) {
            if (out_err) *out_err = status == S16_ERR_RDMA_FAULT
                ? "Dense MXFP8 startup vote failed" : "Dense MXFP8 quantization failed";
            return status;
        }
    }
    if (const auto status = prepare_router_shards(r); status != S16_OK) {
        if (out_err) *out_err = "Failed preparing BF16 router shards";
        return status;
    }
    uint32_t local_prefill = init_act_rows;
    if (production) {
        // Replicas and draft weights now have stable addresses. Reserve
        // another 512 MiB for graphs and DSA scratch above the UMA floor.
        const uint32_t requested = std::min({kv_tokens, prefill_chunk_tokens, 8192u});
        local_prefill = 0u;
        for (uint32_t n : {requested, 6144u, 4800u, 4096u, 3072u, 2048u, 1024u, 512u, init_act_rows}) {
            if (n > requested) continue;
            const uint32_t rows = std::max(init_act_rows, (n + 15u) & ~15u);
            if (r->ensure_activation_workspace(rows, 512ULL << 20)) {
                local_prefill = n;
                break;
            }
            (void)cudaGetLastError();
        }
    }
    // Coherent staging can differ even at the same logical prefill bound.
    WorkspaceVote limits{local_prefill, static_cast<uint32_t>(
        r->coll_half_bytes / (size_t(r->cfg.vocab_size) * sizeof(float))), r->coll_half_bytes};
    if (W == 16u && r->fabric) {
        std::array<WorkspaceVote, 16> votes{};
        if (!r->fabric->pair_ag16(1u, &limits, sizeof(limits), votes.data())) return S16_ERR_RDMA_FAULT;
        limits = agree_workspace(votes);
    }
    if (!limits.prefill_rows || limits.full_logits_tile_rows < kMinLogitTileRows) {
        if (out_err) *out_err = "No common prefill and full-logit workspace within the UMA floor";
        return S16_ERR_OOM_UMA_FLOOR;
    }
    r->full_logits_tile_rows = limits.full_logits_tile_rows;
    if (production) {
        r->agreed_coll_half_bytes = limits.collective_half_bytes;
        const uint32_t agreed = limits.prefill_rows;
        if (!R && (agreed != prefill_chunk_tokens || r->profile)) {
            std::fprintf(stderr, "[prefill] requested=%u provisioned=%u full_logits_tile_rows=%u mla_qa_repl=%u\n",
                         prefill_chunk_tokens, agreed, r->full_logits_tile_rows,
                         unsigned(r->mla_qa_repl_slab.data() != nullptr));
        }
        r->init_cfg.prefill_chunk_tokens = prefill_chunk_tokens = agreed;
    }
    if (!replicate_mla_kva(r)) {
        if (out_err) *out_err = "MLA KV-A startup broadcast failed";
        return S16_ERR_RDMA_FAULT;
    }
    // Decode and short suffixes cannot borrow the MoE tail. Reserve their
    // shared slab before graph capture and vote even if this rank runs out.
    static_assert(S16_K31_MAX_POSITION_EMBEDDINGS <= kDsaScratchFloats);
    const bool need_scores = production && r->cfg.dsa_index_topk > 0u &&
        static_cast<size_t>(r->max_kv_pages) * kKvPageTokens > r->cfg.dsa_index_topk;
    auto ready = S16_OK;
    if (need_scores && !r->ensure_dsa_score_scratch(kDsaScratchFloats))
        ready = S16_ERR_OOM_UMA_FLOOR;
    else if (prewarm && !prewarm_whole_pass_graphs(r))
        ready = S16_ERR_INTERNAL;
    else if (production && !cuda_runtime::verify_uma_allocation_headroom(0u, r->uma_floor))
        ready = S16_ERR_OOM_UMA_FLOOR;
    if (auto status = vote_status(ready); status != S16_OK) {
        if (out_err) *out_err = status == S16_ERR_OOM_UMA_FLOOR
            ? "Insufficient MemAvailable for DSA scratch or graph warmup" : "Failed initializing graph scratch metadata";
        return status;
    }
#ifdef S16_DIRECT
    if (production && r->profile) {
        const size_t ring = r->d_dspark_rings ? size_t(max_slots + r->max_kda_snaps) *
            r->cfg.dspark_num_layers * r->cfg.dspark_block_size * 2u *
            (r->cfg.dspark_num_kv_heads / W) * r->cfg.dspark_head_dim * sizeof(bf16_t) : 0u;
        const auto mapped = [](size_t bytes) {
            return align_up_sz(bytes, bytes >= kVmmGranularityBytes ? kVmmGranularityBytes : 4096u);
        };
        const size_t state = r->state_slab.size();
        std::fprintf(stderr, "[direct-state] rank=%u replica_bytes=%zu replica_mapped=%zu ring_extra=%zu "
                     "state_mapped_extra=%zu target_graphs=%zu graph_pinned=%zu\n", R,
                     r->mla_replica_slab.size(), mapped(r->mla_replica_slab.size()), ring,
                     mapped(state) - mapped(state - ring), r->whole_graphs.size(), r->graph_bytes());
    }
#endif
    return S16_OK;
}

void vt_destroy_runner(GpuRunnerHandle* runner) noexcept {
    if (!runner) return;
    (void)cudaSetDevice(runner->device_ordinal);
    (void)rt::device_sync();
    delete runner;
}

bool vt_reset_slot(GpuRunnerHandle* r, uint32_t slot) {
    if (!r || slot >= r->host_slot_seq_lens.size() || cudaSetDevice(r->device_ordinal) != cudaSuccess)
        return false;

    const uint32_t max_slots = static_cast<uint32_t>(r->host_slot_seq_lens.size());
    const uint32_t L_kda     = r->cfg.num_kda_layers;
    const uint32_t H_loc     = r->cfg.kda_num_heads / r->init_cfg.world_size;
    const uint32_t D         = r->cfg.kda_head_dim;
    const uint32_t ssm = L_kda ? H_loc * D * D : 0u;
    const uint32_t conv = L_kda ? 9u * H_loc * D : 0u;
    const dim3 grid(std::max(1u, (std::max(ssm, conv) + 255u) / 256u), std::max(1u, L_kda));
    S16_LAUNCH_KERNEL(s16_kda_clear_slot_kernel, grid, 256u, 0u, r->streams.compute_stream(),
                      r->d_kda_ssm_state, r->d_kda_conv_state, r->d_slot_seq_lens,
                      slot, max_slots, ssm, conv);
    if (cudaGetLastError() != cudaSuccess) return false;

    if (r->previous_draft.slot == slot) r->previous_draft = {};
    r->host_slot_seq_lens[slot] = 0u;
    r->dspark_pending_rows[slot] = 0u;
    r->dspark_valid_from[slot] = 0u;
    r->host_slot_page_tables[slot].clear();
    r->last_verify_slot_nodes[slot] = 0u;

    if (slot < r->slot_visuals.size()) {
        r->slot_visuals[slot].slab.release();
        r->slot_visuals[slot].total_tokens = 0u;
        r->slot_visuals[slot].cursor       = 0u;
    }
    return true;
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
    if (!r || slot >= r->host_slot_seq_lens.size() || !host_page_table || !num_pages ||
        num_pages > r->max_pages_per_slot || highest_allocated_pid >= r->max_kv_pages ||
        (cow_src_pid < 0) != (cow_dst_pid < 0)) return false;
    (void)cudaSetDevice(r->device_ordinal);
    if (!r->ensure_kv_pages_mapped(highest_allocated_pid)) return false;

    if (cow_src_pid >= 0) {
        if (cow_src_pid == cow_dst_pid || static_cast<uint32_t>(cow_src_pid) >= r->max_kv_pages ||
            static_cast<uint32_t>(cow_dst_pid) > highest_allocated_pid) return false;
        // Publish the new table only after both the MLA and indexer copies
        // have been queued on the same stream as the suffix prefill.
        S16_LAUNCH_KERNEL(
            s16_copy_mla_and_dsa_page_cow_kernel,
            kKvPageTokens, 128u, 0u, r->streams.compute_stream(),
            r->d_mla_kv_pool, r->d_dsa_kv_pool,
            r->max_kv_pages, r->owned_mla_count, r->cfg.num_mla_layers,
            static_cast<uint32_t>(cow_src_pid), static_cast<uint32_t>(cow_dst_pid),
            r->d_mla_replica_pool, r->mla_replica.pages);
        if (cudaGetLastError() != cudaSuccess) return false;
        r->mla_replica.copy_page(cow_src_pid, cow_dst_pid);
    }

    r->host_slot_page_tables[slot].assign(host_page_table, host_page_table + num_pages);
    uint32_t* dst = r->d_slot_page_tables + static_cast<size_t>(slot) * r->max_pages_per_slot;
    return rt::memcpy_h2d_async(dst, host_page_table, num_pages * sizeof(uint32_t),
                                r->streams.compute_stream()) == cudaSuccess;
}

bool vt_update_slot_seq_len(GpuRunnerHandle* r, uint32_t slot, uint32_t new_seq_len) {
    if (!r || slot >= r->host_slot_seq_lens.size()) return false;
    (void)cudaSetDevice(r->device_ordinal);
    r->host_slot_seq_lens[slot] = new_seq_len;
    return rt::memcpy_h2d_async(
               r->d_slot_seq_lens + slot, &new_seq_len, sizeof(uint32_t), r->streams.compute_stream()) == cudaSuccess;
}

bool vt_commit_tree_batch(
    GpuRunnerHandle* r, const engine::PendingTruncateBundle* items, uint32_t count)
{
    if (!r || !items || !count || count > r->host_slot_seq_lens.size()) return false;
    std::array<kernels::TreeCommit, S16_MAX_SLOTS> commits{};
    std::array<bool, S16_MAX_SLOTS> seen{};
    const uint32_t max_slots = static_cast<uint32_t>(r->host_slot_seq_lens.size());
    const auto stream = r->streams.compute_stream();
    for (uint32_t i = 0; i < count; ++i) {
        const auto& b = items[i];
        const auto& item = b.item;
        const uint32_t slot = static_cast<uint32_t>(item.slot);
        if (slot >= max_slots || seen[slot] || item.new_seq_len < 0) return false;
        seen[slot] = true;
        auto& c = commits[i];
        c.kda.slot = slot;
        c.new_len = static_cast<uint32_t>(item.new_seq_len);
        const auto& pt = r->host_slot_page_tables[slot];
        if (c.new_len > pt.size() * kKvPageTokens) return false;
        if (!(item.flags & kTruncFlagReplayDeltaLog)) continue;
        const auto nodes = r->last_verify_slot_nodes[slot];
        c.kda.first = r->last_verify_slot_base_row[slot];
        if (!nodes || nodes > kMaxWireTreeNodes || c.kda.first + nodes > r->delta_pool_rows ||
            !b.has_tree || b.tree.slot != item.slot || b.tree.base_pos < 0 ||
            b.tree.num_nodes != nodes || item.accepted_tree_leaf < 0 ||
            static_cast<uint32_t>(item.accepted_tree_leaf) >= nodes) return false;
        c.base_pos = static_cast<uint32_t>(b.tree.base_pos);
        uint16_t path[kMaxWireTreeNodes]{};
        const uint32_t tau = b.tree.extract_root_to_leaf_path(
            static_cast<uint16_t>(item.accepted_tree_leaf), path);
        if (!tau || c.base_pos + tau != c.new_len || path[0] != 0u) return false;
        for (uint32_t t = 0; t < tau; ++t) {
            if (path[t] >= nodes || (t && path[t] <= path[t - 1])) return false;
            const uint32_t src = (c.base_pos + path[t]) / kKvPageTokens;
            const uint32_t dst = (c.base_pos + t) / kKvPageTokens;
            if (src >= pt.size() || pt[src] >= r->max_kv_pages || pt[dst] >= r->max_kv_pages) return false;
            c.kda.path_mask |= 1u << path[t];
        }
        const uint32_t pending = r->dspark_pending_rows[slot];
        if (pending + tau > kMaxWireTreeNodes) return false;
        c.pending_offset = pending;
    }
    if (rt::memcpy_h2d_async(r->d_commits, commits.data(), count * sizeof(commits[0]), stream) != cudaSuccess)
        return false;
    const uint32_t width = r->cfg.dspark_fusion_in_dim();
    const uint32_t local = width / r->init_cfg.world_size;
    const kernels::TreeCommitBatch batch{
        r->d_commits, r->d_slot_page_tables, r->d_slot_seq_lens,
        r->d_mla_kv_pool, r->d_dsa_kv_pool, r->d_dspark_row_major, r->d_dspark_pending,
        count, r->max_pages_per_slot, r->max_kv_pages, r->owned_mla_count, r->cfg.num_mla_layers,
        width, local, r->init_cfg.rank * local, r->d_mla_replica_pool, r->mla_replica_tokens};
    if (kernels::launch_kda_delta_log_commit(
            r->d_kda_ssm_state, r->d_kda_conv_state, r->d_delta_k_f32, r->d_delta_v_f32,
            r->d_delta_g_f32, r->d_delta_beta_f32, r->d_raw_qkv_bf16, {},
            r->cfg.num_kda_layers, max_slots, r->delta_pool_rows,
            r->cfg.kda_num_heads / r->init_cfg.world_size, r->cfg.kda_head_dim,
            stream, nullptr, batch) != cudaSuccess) return false;
    for (uint32_t i = 0; i < count; ++i) {
        const auto& c = commits[i];
        const auto slot = c.kda.slot;
        if (r->d_dspark_pending && c.kda.path_mask) {
            auto& pending = r->dspark_pending_rows[slot];
            pending = c.pending_offset + std::popcount(c.kda.path_mask);
        }
        if (r->mla_replica_tokens) {
            const auto& pt = r->host_slot_page_tables[slot];
            uint32_t dst = c.base_pos;
            for (uint32_t mask = c.kda.path_mask; mask; mask &= mask - 1u, ++dst) {
                const uint32_t src = c.base_pos + std::countr_zero(mask);
                r->mla_replica.write(pt[dst / kKvPageTokens], dst,
                                     pt[src / kKvPageTokens] < r->mla_replica.pages);
            }
        }
        r->last_verify_slot_nodes[slot] = 0u;
        r->host_slot_seq_lens[slot] = c.new_len;
        // Truncation only drops a suffix. New pages are installed on demand.
        r->host_slot_page_tables[slot].resize((c.new_len + kKvPageTokens - 1u) / kKvPageTokens);
    }
    return true;
}

bool flush_dspark_pending(GpuRunnerHandle* r, uint64_t& seq, uint32_t slot);

bool vt_capture_kda_snapshot(GpuRunnerHandle* r, uint64_t& seq, uint32_t slot, uint32_t snap_id) {
    if (!r || slot >= r->host_slot_seq_lens.size() || snap_id >= r->max_kda_snaps) return false;
    (void)cudaSetDevice(r->device_ordinal);
    if (r->d_dspark_rings && !flush_dspark_pending(r, seq, slot)) return false;
    r->dspark_snapshot_valid_from[snap_id] = r->dspark_valid_from[slot];
    if (r->cfg.num_kda_layers == 0u) return true;

    const uint32_t L_kda = r->cfg.num_kda_layers;
    const uint32_t H_loc = r->cfg.kda_num_heads / r->init_cfg.world_size;
    const uint32_t D     = r->cfg.kda_head_dim;
    const uint32_t ssm_ly  = H_loc * D * D;
    const uint32_t conv_ly = 9u * H_loc * D;
    const dim3 grid((ssm_ly + 255u) / 256u, L_kda, 1u);

    if (r->d_dspark_rings) {
        const size_t n = r->dspark_slot_elems();
        if (rt::memcpy_d2d_async(r->d_dspark_rings + n * (r->host_slot_seq_lens.size() + snap_id),
                r->d_dspark_rings + n * slot, n * sizeof(bf16_t),
                r->streams.compute_stream()) != cudaSuccess) return false;
    }
    S16_LAUNCH_KERNEL(
        s16_kda_snapshot_capture_kernel, grid, 256u, 0u, r->streams.compute_stream(),
        r->d_kda_ssm_state, r->d_kda_conv_state,
        r->d_snap_ssm_f32  + static_cast<size_t>(snap_id) * L_kda * ssm_ly,
        r->d_snap_conv_bf16 + static_cast<size_t>(snap_id) * L_kda * conv_ly,
        slot, static_cast<uint32_t>(r->host_slot_seq_lens.size()),
        L_kda, ssm_ly, conv_ly);
    return cudaGetLastError() == cudaSuccess;
}

bool vt_restore_kda_snapshot(GpuRunnerHandle* r, uint32_t slot, uint32_t snap_id) {
    if (!r || slot >= r->host_slot_seq_lens.size() || snap_id >= r->max_kda_snaps) return false;
    if (r->previous_draft.slot == slot) r->previous_draft = {};
    if (r->cfg.num_kda_layers == 0u) return true;
    (void)cudaSetDevice(r->device_ordinal);

    const uint32_t L_kda = r->cfg.num_kda_layers;
    const uint32_t H_loc = r->cfg.kda_num_heads / r->init_cfg.world_size;
    const uint32_t D     = r->cfg.kda_head_dim;
    const uint32_t ssm_ly  = H_loc * D * D;
    const uint32_t conv_ly = 9u * H_loc * D;
    const dim3 grid((ssm_ly + 255u) / 256u, L_kda, 1u);

    if (r->d_dspark_rings) {
        const size_t n = r->dspark_slot_elems();
        if (rt::memcpy_d2d_async(r->d_dspark_rings + n * slot,
                r->d_dspark_rings + n * (r->host_slot_seq_lens.size() + snap_id), n * sizeof(bf16_t),
                r->streams.compute_stream()) != cudaSuccess) return false;
    }
    r->dspark_pending_rows[slot] = 0u;
    r->dspark_valid_from[slot] = r->dspark_snapshot_valid_from[snap_id];
    S16_LAUNCH_KERNEL(
        s16_kda_snapshot_restore_kernel, grid, 256u, 0u, r->streams.compute_stream(),
        r->d_snap_ssm_f32  + static_cast<size_t>(snap_id) * L_kda * ssm_ly,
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
    if (!imgs || !num_imgs || !r->cfg.has_vision || !r->vision.loaded ||
        cudaSetDevice(r->device_ordinal) != cudaSuccess) return false;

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
    if (total_merged == 0u) return false;
    // A reported allocation or upload failure must not leave a sticky
    // launch error for the coordinator's subsequent reset.
    auto clear_error_and_fail = [] {
        (void)cudaGetLastError();
        return false;
    };
    if (!sv.slab.allocate(static_cast<size_t>(total_merged) * H * sizeof(bf16_t),
                          r->device_ordinal, r->uma_floor)) return clear_error_and_fail();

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
        if (!tmp_slab.allocate(tmp_bytes, r->device_ordinal, r->uma_floor)) return clear_error_and_fail();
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

        if (!d_rgb || !d_x || !d_xn || !d_qkv || !d_aout || !d_f32 || !d_fc_act || !d_mrg || !d_mrg2)
            return false;
        // Drain pending reads before the local upload and device scratch
        // leave scope, even when a later kernel fails to enqueue.
        auto drain_and_fail = [&] {
            if (rt::stream_sync(st) != cudaSuccess)
                std::fprintf(stderr, "[vision] failed to drain slot %u after encode error\n", slot);
            return clear_error_and_fail();
        };
        if (rt::memcpy_h2d_async(d_rgb, rgb.data(), rgb.size() * sizeof(float), st) != cudaSuccess) return drain_and_fail();

        /* Patch Conv2d + Bicubic 2D PosEmb (`vt_pos_height` grid!) */
        S16_LAUNCH_KERNEL(
            s16_moonvit3d_patch_embed_posemb_kernel_compat, npatch, 256u, 0u, st,
            d_rgb, r->vision.d_patch_proj, r->vision.d_patch_pos, d_x,
            tf, hp, wp, P, r->cfg.vt_pos_height, r->cfg.vt_pos_width, vH);
        if (cudaGetLastError() != cudaSuccess) return drain_and_fail();

        for (uint32_t b = 0u; b < r->cfg.vt_num_hidden_layers; ++b) {
            const auto& blk = r->vision.blocks[b];
            S16_LAUNCH_KERNEL(
                s16_rmsnorm_bf16_rows_kernel, npatch, 256u, 0u, st,
                d_x, blk.d_norm0, d_xn, npatch, vH, r->cfg.vt_norm_eps);
            if (cudaGetLastError() != cudaSuccess) return drain_and_fail();
            if (kernels::launch_dense_gemm_bf16_or_mxfp8_wormhole(
                d_xn, nullptr, nullptr, blk.d_wqkv, nullptr, nullptr, d_qkv,
                npatch, 3u * qH, vH, false, nullptr, nullptr, 0ULL, st) != cudaSuccess) return drain_and_fail();
            const dim3 mha_grid(r->cfg.vt_num_attention_heads, npatch, 1u);
            S16_LAUNCH_KERNEL(
                s16_moonvit3d_2drope_mha_exact_kernel, mha_grid, 128u, 0u, st,
                d_qkv, d_aout, tf, gh, gw,
                r->cfg.vt_num_attention_heads, qH / r->cfg.vt_num_attention_heads,
                r->cfg.vt_rope_theta);
            if (cudaGetLastError() != cudaSuccess) return drain_and_fail();
            if (kernels::launch_gemm_bf16_sm121_f32(
                d_aout, blk.d_wo, d_f32, npatch, vH, qH, st) != cudaSuccess) return drain_and_fail();
            S16_LAUNCH_KERNEL(
                s16_add_into_bf16_kernel<float>,
                static_cast<uint32_t>((static_cast<size_t>(npatch) * vH + 255u) / 256u), 256u, 0u, st,
                d_x, d_f32, static_cast<size_t>(npatch) * vH);
            if (cudaGetLastError() != cudaSuccess) return drain_and_fail();

            S16_LAUNCH_KERNEL(
                s16_rmsnorm_bf16_rows_kernel, npatch, 256u, 0u, st,
                d_x, blk.d_norm1, d_xn, npatch, vH, r->cfg.vt_norm_eps);
            if (cudaGetLastError() != cudaSuccess) return drain_and_fail();
            if (kernels::launch_gemm_bf16_sm121_f32(
                d_xn, blk.d_fc0, d_f32, npatch, vI, vH, st) != cudaSuccess) return drain_and_fail();
            S16_LAUNCH_KERNEL(
                s16_gelu_tanh_f32_to_bf16_kernel,
                static_cast<uint32_t>((static_cast<size_t>(npatch) * vI + 255u) / 256u), 256u, 0u, st,
                d_f32, d_fc_act, static_cast<size_t>(npatch) * vI);
            if (cudaGetLastError() != cudaSuccess) return drain_and_fail();
            if (kernels::launch_gemm_bf16_sm121_f32(
                d_fc_act, blk.d_fc1, d_f32, npatch, vH, vI, st) != cudaSuccess) return drain_and_fail();
            S16_LAUNCH_KERNEL(
                s16_add_into_bf16_kernel<float>,
                static_cast<uint32_t>((static_cast<size_t>(npatch) * vH + 255u) / 256u), 256u, 0u, st,
                d_x, d_f32, static_cast<size_t>(npatch) * vH);
            if (cudaGetLastError() != cudaSuccess) return drain_and_fail();
        }

        S16_LAUNCH_KERNEL(
            s16_rmsnorm_bf16_rows_kernel, npatch, 256u, 0u, st,
            d_x, r->vision.d_final_ln, d_xn, npatch, vH, r->cfg.vt_norm_eps);
        if (cudaGetLastError() != cudaSuccess) return drain_and_fail();
        if (kernels::launch_patch_merger_2x2_and_scatter(
            d_xn, d_mrg, tf, gh, gw, vH, st) != cudaSuccess) return drain_and_fail();
        if (kernels::launch_gemm_bf16_sm121_f32(
            d_mrg, r->vision.d_mm_proj_0, d_f32, nmerg, dMM, dMM, st) != cudaSuccess) return drain_and_fail();
        S16_LAUNCH_KERNEL(
            s16_gelu_f32_to_bf16_kernel,
            static_cast<uint32_t>((static_cast<size_t>(nmerg) * dMM + 255u) / 256u), 256u, 0u, st,
            d_f32, d_mrg2, static_cast<size_t>(nmerg) * dMM);
        if (cudaGetLastError() != cudaSuccess) return drain_and_fail();
        if (kernels::launch_gemm_bf16_sm121_f32(
            d_mrg2, r->vision.d_mm_proj_2, d_f32, nmerg, H, dMM, st) != cudaSuccess) return drain_and_fail();

        bf16_t* dst_slot_vis = static_cast<bf16_t*>(sv.slab.data()) + static_cast<size_t>(out_tok_off) * H;
        S16_LAUNCH_KERNEL(
            s16_cast_f32_to_bf16_kernel, s16_vec4_blocks(static_cast<size_t>(nmerg) * H), 256u, 0u, st,
            d_f32, dst_slot_vis, static_cast<size_t>(nmerg) * H);
        if (cudaGetLastError() != cudaSuccess) return drain_and_fail();
        S16_LAUNCH_KERNEL(
            s16_rmsnorm_bf16_rows_kernel, nmerg, 256u, 0u, st,
            dst_slot_vis, r->vision.d_mm_post_norm, dst_slot_vis, nmerg, H, r->cfg.mm_norm_eps);
        if (cudaGetLastError() != cudaSuccess) return drain_and_fail();

        if (rt::stream_sync(st) != cudaSuccess) return clear_error_and_fail();
        out_tok_off += nmerg;
    }

    sv.total_tokens = out_tok_off;
    sv.cursor       = 0u;
    return true;
}

// In-place packing replaces the BF16 bytes. Prefill, committed rows and
// draft blocks must all select the same representation for each projection.
bool dspark_gemm(const bf16_t* in, const bf16_t* weights, const Mxfp8Mat& mx,
                 bf16_t* out, uint32_t m, uint32_t n, uint32_t k, cudaStream_t stream)
{
    if (mx) {
        return kernels::launch_gemm_dense_mxfp8_sm121_bf16(
            in, mx.fp8, mx.sc, out, m, n, k, stream, mx.prepacked) == cudaSuccess;
    }
    return kernels::launch_dense_gemm_bf16_or_mxfp8_wormhole(
        in, nullptr, nullptr, weights, nullptr, nullptr, out, m, n, k,
        false, nullptr, nullptr, 0ULL, stream) == cudaSuccess;
}

bool dspark_gemm(const bf16_t* in, const bf16_t* weights, const Mxfp8Mat& mx,
                 float* out, uint32_t m, uint32_t n, uint32_t k, cudaStream_t stream)
{
    if (mx) {
        return kernels::launch_gemm_dense_mxfp8_sm121_f32(
            in, mx.fp8, mx.sc, out, m, n, k, stream, mx.prepacked) == cudaSuccess;
    }
    return kernels::launch_gemm_bf16_sm121_f32(in, weights, out, m, n, k, stream) == cudaSuccess;
}

/* A target row goes through fc and hidden_norm once. Each draft layer
 * projects its own KV from that same context, with no draft input norm. */
bool cache_dspark_target_rows(GpuRunnerHandle* r, const float* fc_output,
                              uint32_t slot, uint32_t pos, uint32_t count,
                              const kernels::DsparkRow* rows = nullptr)
{
    if (!count) return true;
    const auto& cfg = r->cfg;
    const uint32_t H = cfg.dspark_hidden_size;
    const uint32_t K = (cfg.dspark_num_kv_heads / r->init_cfg.world_size) * cfg.dspark_head_dim;
    const auto st = r->streams.compute_stream();
    bf16_t* hidden = r->d_running_p;
    bf16_t* k = r->d_res_bank;
    const size_t elems = static_cast<size_t>(count) * H;
    S16_LAUNCH_KERNEL(s16_cast_f32_to_bf16_kernel, s16_vec4_blocks(elems), 256u, 0u, st,
                      fc_output, hidden, elems);
    S16_LAUNCH_KERNEL(s16_rmsnorm_bf16_rows_kernel, count, 256u, 0u, st,
                      hidden, r->dspark.d_hid_norm, hidden, count, H, cfg.rms_norm_eps);

    if (r->dspark.mx_context_kv) {
        const uint32_t stride = cfg.dspark_num_layers * 2u * K;
        if (!dspark_gemm(hidden, nullptr, r->dspark.mx_context_kv, k, count, stride, H, st)) return false;
        auto ring = r->dspark_ring(slot, 0u);
        ring.rows = rows;
        ring.slot_stride = r->dspark_slot_elems();
        ring.layer_stride = r->dspark_layer_elems();
        ring.layers = cfg.dspark_num_layers;
        const auto* norms = static_cast<const bf16_t*>(r->dspark_context_kv_slab.data()) +
                            static_cast<size_t>(stride) * H;
        return kernels::launch_dspark_ring_store(k, k + K, norms, ring,
                                                pos, count, stride, false, st) == cudaSuccess;
    }

    for (uint32_t l = 0u; l < cfg.dspark_num_layers; ++l) {
        const auto& dl = r->dspark.layers[l];
        bf16_t* v = k + (dl.qkv_fused ? K : static_cast<size_t>(count) * K);
        const uint32_t stride = dl.qkv_fused ? 2u * K : K;
        if (!dspark_gemm(hidden, dl.d_k_proj, dl.mx_k, k, count, stride, H, st) ||
            (!dl.qkv_fused && !dspark_gemm(hidden, dl.d_v_proj, dl.mx_v, v, count, K, H, st))) return false;
        auto ring = r->dspark_ring(slot, l);
        ring.rows = rows;
        ring.slot_stride = r->dspark_slot_elems();
        if (kernels::launch_dspark_ring_store(
                k, v, dl.d_k_norm, ring, pos, count, stride, false, st) != cudaSuccess) return false;
    }
    return true;
}

/* ============================================================================
 * 7. Full 93-Layer Native `sm_121a` Distributed Forward Pass (`vt_execute_forward`)
 * ============================================================================ */

// The target and draft share one ordered fabric sequence and one doorbell.
// Only one pass may use the coherent buffers at a time.
struct DoorbellRun {
    GpuCpuDoorbell* db;
    cudaStream_t cstream;
    uint64_t target = 0u;
    bool active = false;
#ifdef S16_DIRECT
    bool presubmitted = false;
#endif

    void begin(uint64_t base);
    bool signal_eager(uint64_t seq);
    bool signal_offset(uint32_t offset);
    bool launch_graph(const WholePassGraph& graph);
    bool wait_ready();
    bool abort_and_drain();
    bool acknowledge() {
#ifdef S16_DIRECT
        if (!presubmitted) return direct::advance_segment(&db->cpu_done_seq, target) == cudaSuccess;
#endif
        __atomic_store_n(&db->cpu_done_seq, target, __ATOMIC_RELEASE);
        return true;
    }
    // The final signal has no GPU wait. Eager producers never need a GPU wait.
    bool finish() {
        if (!wait_ready()) return false;
#ifdef S16_DIRECT
        if (presubmitted && direct::finish_segments(&db->cpu_done_seq) != cudaSuccess) return false;
        presubmitted = false;
#endif
        active = false;
        return true;
    }
    ~DoorbellRun();
};

// The current producer and the outstanding fabric call may address different
// halves. Keep their offsets by value until the NIC has finished the call.
struct CollectiveSlice {
    size_t staged = 0u;       // bytes in each host staging half
    size_t reduction = 0u;    // BF16 TX elements, RX holds one sixteenth
    size_t gather = 0u;       // bytes beyond the registered RS result
    size_t routed = 0u;       // after all padded SP hidden packets
};

// Graphs share kPinnedGraphLimit and tolerate the same runtime variation as UmaTripGuard.
constexpr cuda_runtime::RuntimeGraphUmaFloor runtime_graph_uma_floor(uint64_t allocation_floor) noexcept {
    constexpr uint64_t slack = 2ULL << 30;
    return {allocation_floor > slack ? allocation_floor - slack : allocation_floor / 2ULL};
}
static_assert(runtime_graph_uma_floor(10ULL << 30).bytes == (8ULL << 30));
static_assert(runtime_graph_uma_floor(2ULL << 30).bytes == (1ULL << 30));
static_assert(runtime_graph_uma_floor(0u).bytes == 0u);

struct CollectivePass {
    GpuRunnerHandle* r;
    uint64_t& inout_rdma_seq;
    const uint32_t W = r->init_cfg.world_size;
    cudaStream_t cstream = r->streams.compute_stream();
    float* tx_f32   = reinterpret_cast<float*>(r->h_coll_tx);
    float* rx_f32   = reinterpret_cast<float*>(r->h_coll_rx);
    bf16_t* tx_bf16 = reinterpret_cast<bf16_t*>(r->h_coll_tx);
    bf16_t* rx_bf16 = reinterpret_cast<bf16_t*>(r->h_coll_rx);

    WholePassGraph* recording = nullptr;
    DoorbellRun doorbell{r->d_doorbell, cstream};
    ForwardCollective pending_step{};
    ForwardStage stage = ForwardStage::Embed;
    bool launch_ok = true;
    bool graph_uma_limited = false;
    bool eager_doorbell = false;
    double attn_us = 0, ffn_us = 0, kda_us = 0, rdma_us_accum = 0;
    BoundaryProfile boundary{};
    std::array<double, static_cast<size_t>(ForwardOp::OwnerBroadcast) + 1> fabric_us{};

    CollectiveSlice wire{};
    bool pipelined = false;
    uint32_t issued = 0u;
    ForwardCollective outstanding{};
    CollectiveSlice outstanding_wire{};

    bool registered_reduction(size_t count, CollectiveSlice slice) const {
        const auto capacity = r->slab_layout.reduce_plane_bytes / sizeof(bf16_t);
        return r->coherent_slab && count && slice.reduction < capacity && count <= capacity - slice.reduction;
    }
    bf16_t* reduce_plane(size_t count, bool input, CollectiveSlice slice) const {
        const auto& layout = r->slab_layout;
        if (registered_reduction(count, slice)) {
            const auto offset = input ? layout.reduce_tx_offset : layout.reduce_rx_offset;
            return reinterpret_cast<bf16_t*>(static_cast<uint8_t*>(r->coherent_slab) + offset)
                   + (input ? slice.reduction : slice.reduction / 16u);
        }
        return reinterpret_cast<bf16_t*>((input ? r->h_coll_tx : r->h_coll_rx) + slice.staged);
    }
    bf16_t* reduce_plane(size_t count, bool input) const {
        return reduce_plane(count, input, wire);
    }
    uint8_t* sp_gather_rx(size_t shard_bytes, CollectiveSlice slice) const {
        const auto& layout = r->slab_layout;
        if (W == 16u && r->coherent_slab && layout.can_gather_sp(shard_bytes, slice.gather))
            return static_cast<uint8_t*>(r->coherent_slab) + layout.sp_gather_offset() + slice.gather;
        return r->h_coll_rx + slice.staged;
    }
    uint8_t* sp_gather_rx(size_t shard_bytes) const { return sp_gather_rx(shard_bytes, wire); }
    bool run_collective(const ForwardCollective& step, CollectiveSlice slice = {});
    bool handoff(ForwardOp op, size_t count);
    bool drain_pipeline();
    bool record_collective(const ForwardCollective& step, bool split);
    bool collective(ForwardOp op, size_t count, uint32_t mla_ordinal = 0u);
    bool collective_begin(ForwardOp op, size_t count, uint32_t mla_ordinal = 0u);
    bool collective_end();
    template <class Enqueue>
    bool capture_graph(WholePassGraph& graph, Enqueue&& enqueue);
    bool run_doorbell(const WholePassGraph& graph);
};

// A finished slot can have accepted target rows without a subsequent
// draft. Fold their local tap shards through FC before saving its ring.
bool flush_dspark_pending(GpuRunnerHandle* r, uint64_t& seq, uint32_t slot) {
    const uint32_t count = r->dspark_pending_rows[slot];
    if (!count) return true;
    const uint32_t end = r->host_slot_seq_lens[slot];
    const uint32_t h = r->cfg.dspark_hidden_size;
    const uint32_t local = r->cfg.dspark_fusion_in_dim() / r->init_cfg.world_size;
    if (count > end || count > kMaxWireTreeNodes || !r->ensure_activation_workspace(count)) return false;
    CollectivePass pass{r, seq};
    pass.stage = ForwardStage::Dspark;
    if (!dspark_gemm(r->pending_slice(slot), r->dspark.d_fc, {},
                     pass.tx_f32, count, h, local, pass.cstream) ||
        !pass.collective(ForwardOp::ReduceF32, static_cast<size_t>(count) * h) ||
        !cache_dspark_target_rows(r, pass.rx_f32, slot, end - count, count)) return false;
    r->dspark_pending_rows[slot] = 0u;
    return true;
}

// Row and slot metadata change on replay. Row count, span count and the DSA
// score stride determine the captured launch shapes for this activation slab.
struct ForwardPass : CollectivePass {
    const WireRowMeta* rows;
    uint32_t num_rows;
    bool sp16_ep16_prefill_mode;
    bool need_full_logits;
    bool record_layer_probes;
    bool is_prefill_step;
    engine::StepForwardResult& out_result;

    const S16ModelConfig& cfg = r->cfg;
    const uint32_t R          = r->init_cfg.rank;
    const uint32_t H          = cfg.hidden_size;
    const uint32_t V          = cfg.vocab_size;
    const uint32_t V_loc      = V / W;
    const uint32_t V_off      = R * V_loc;
    const uint32_t NB         = cfg.attn_res_num_blocks;
    const uint32_t max_slots  = static_cast<uint32_t>(r->host_slot_seq_lens.size());
    cudaStream_t sstream      = r->streams.shared_stream();

    const size_t tap_dim = static_cast<size_t>(cfg.dspark_num_taps) * H;
    const bool owner_cache = r->fabric && W == 16u && !(r->init_cfg.init_flags & S16_INIT_FLAG_REPLICATE_MLA);
    const int32_t first_slot = rows[0].slot;
    bool is_contiguous_prefill = is_prefill_step;
    bool single_slot_batch = true;
    bool any_visual = false;
    bool has_any_long_dsa = false;
    bool use_mla_replica = false;
    uint32_t split_rows = 0u;
    bf16_t* hybrid_ffn_out = nullptr;
    uint32_t max_possible_vis = 0u;
    uint32_t score_tile_rows = 0u;
    bool reclaimed_scores = false, radix11 = false;
    LongPrefillProfile<> timing{};
    uint32_t max_slot_span = 0u;
    std::vector<kernels::KdaVerifySpan> kda_spans{};
    std::vector<int32_t> host_vis_idx{};

    bool seg_graph_active = false;

    bool sequence_parallel() const {
        return sp16_ep16_prefill_mode && W == 16u && r->fabric && !record_layer_probes &&
               is_contiguous_prefill && H == S16_K31_HIDDEN_SIZE;
    }
    bool prepare();
    enum class Phase { Full, Embed, AttnHidden, Attention, FullFfn, FfnHidden, Down, Experts, Norm, Up, Head };
    bool enqueue_slice(SpRows mb, Phase phase, uint32_t layer, uint32_t& nvb);
    bool enqueue_layers();
    bool capture_whole_pass_graph(WholePassGraph& graph);
    const WholePassGraph* cached_whole_pass_graph();
    bool run();
};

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
    // A late probe cannot use a BF16 view after in-place conversion.
    if (record_layer_probes && (!r->parity_probes_enabled || r->dense_mxfp8_active)) return false;
    if (cudaSetDevice(r->device_ordinal) != cudaSuccess) return false;

    if (!r->ensure_activation_workspace(num_rows)) return false;

    return ForwardPass{{r, inout_rdma_seq}, rows, num_rows, sp16_ep16_prefill_mode,
                       need_full_logits, record_layer_probes, is_prefill_step, out_result}.run();
}

bool ForwardPass::prepare() {
    if (!forward_scratch_fits(num_rows, r->decode_scratch_rows, sequence_parallel())) return false;
    for (uint32_t i = 0u; i < num_rows; ++i) {
        const uint32_t sl = static_cast<uint32_t>(rows[i].slot);
        if (rows[i].slot != first_slot) single_slot_batch = false;
        if (sl >= max_slots) return false;
        if (rows[i].pos < 0) return false;
        if (is_contiguous_prefill)
            max_possible_vis = std::max(max_possible_vis, static_cast<uint32_t>(rows[i].pos) + 1u);
    }

    // Pack each slot once per step. KDA reads global parent indices directly
    // from the same row metadata used by MLA, including for ragged trees.
    std::fill(r->last_verify_slot_nodes.begin(), r->last_verify_slot_nodes.end(), 0u);
    if (static_cast<uint32_t>(first_slot) >= max_slots) return false;
    if (is_contiguous_prefill) {
        const auto& spans = out_result.prefill_spans;
        if (spans.empty() || spans.size() > num_rows) return false;
        // An explicit long-context transport also applies to warm prefixes.
        // Keep the replica for short prompts and the default policy.
        use_mla_replica = num_rows < 256u && r->mla_replica_tokens && !record_layer_probes &&
            (!owner_cache || max_possible_vis <= cfg.dsa_index_topk || r->modes.mla_long == MlaLongMode::Auto);
        uint32_t next = 0u;
        for (const auto& s : spans) {
            if (!s.count || s.first != next || s.count > num_rows - next || s.slot >= max_slots)
                return false;
            if (use_mla_replica) {
                const auto& pt = r->host_slot_page_tables[s.slot];
                const uint32_t prefix = static_cast<uint32_t>(rows[s.first].pos);
                use_mla_replica = r->mla_replica.covers(pt.data(), pt.size(), prefix, s.count);
            }
            next += s.count;
            kda_spans.push_back({s.slot, s.first, s.count});
        }
        if (next != num_rows || rt::memcpy_h2d_async(r->d_prefill_spans, spans.data(),
                spans.size() * sizeof(PrefillSpan), cstream) != cudaSuccess) return false;
    } else {
        if (num_rows > r->delta_pool_rows) return false;
        use_mla_replica = r->mla_replica_tokens && !record_layer_probes;
        kda_spans.reserve(std::min(max_slots, num_rows));
        r->last_verify_parents.resize(num_rows);
        for (uint32_t rb = 0u; rb < num_rows;) {
            const uint32_t sl = static_cast<uint32_t>(rows[rb].slot);
            if (sl >= max_slots || r->last_verify_slot_nodes[sl]) return false;
            uint32_t re = rb;
            while (re < num_rows && static_cast<uint32_t>(rows[re].slot) == sl) ++re;
            const uint32_t visible = decode_visible_length(rows, rb, re - rb, r->host_slot_seq_lens[sl]);
            if (!visible) return false;
            if (use_mla_replica) {
                const auto& pt = r->host_slot_page_tables[sl];
                use_mla_replica = r->mla_replica.covers(pt.data(), pt.size(), r->host_slot_seq_lens[sl], re - rb);
            }
            max_possible_vis = std::max(max_possible_vis, visible);
            for (uint32_t i = rb; i < re; ++i)
                r->last_verify_parents[i] = static_cast<int16_t>(rows[i].parent_row);
            max_slot_span = std::max(max_slot_span, re - rb);
            kda_spans.push_back({sl, rb, re - rb});
            r->last_verify_slot_base_row[sl] = rb;
            r->last_verify_slot_nodes[sl] = re - rb;
            rb = re;
        }
        // All ranks have received the command here. A root-only stream
        // can run indefinitely without a draft and must drain before commit.
        for (const auto& span : kda_spans) {
            if (r->dspark_pending_rows[span.slot] + span.count > kMaxWireTreeNodes &&
                !flush_dspark_pending(r, inout_rdma_seq, span.slot)) return false;
        }
        if (rt::memcpy_h2d_async(r->d_kda_spans, kda_spans.data(),
                kda_spans.size() * sizeof(kernels::KdaVerifySpan), cstream) != cudaSuccess) return false;
    }
    if (rt::memcpy_h2d_async(r->d_row_meta, rows, num_rows * sizeof(WireRowMeta), cstream) != cudaSuccess) return false;

    uint32_t vis_batch_cnt = 0u;
    for (uint32_t i = 0u; i < num_rows; ++i) {
        if (rows[i].token_id == cfg.media_placeholder_token_id) {
            const uint32_t sl = static_cast<uint32_t>(rows[i].slot);
            if (sl < r->slot_visuals.size()) {
                auto& sv = r->slot_visuals[sl];
                if (sv.cursor < sv.total_tokens && sv.slab.data() != nullptr) {
                    if (!any_visual) host_vis_idx.assign(num_rows, -1);
                    const bf16_t* src_v =
                        static_cast<const bf16_t*>(sv.slab.data()) + static_cast<size_t>(sv.cursor) * H;
                    if (rt::memcpy_d2d_async(
                        r->d_visual_batch_rows + static_cast<size_t>(vis_batch_cnt) * H,
                        src_v, H * sizeof(bf16_t), cstream) != cudaSuccess) return false;
                    host_vis_idx[i] = static_cast<int32_t>(vis_batch_cnt++);
                    ++sv.cursor;
                    any_visual = true;
                }
            }
        }
    }
    if (any_visual) {
        if (rt::memcpy_h2d_async(r->d_row_visual_idx, host_vis_idx.data(),
                                 num_rows * sizeof(int32_t), cstream) != cudaSuccess) return false;
    }

    split_rows = prefill_split_rows(num_rows, r->prefill_dual, sequence_parallel(),
                                    record_layer_probes, any_visual, kda_spans.size());
    if (split_rows) {
        const auto& span = out_result.prefill_spans.front();
        const PrefillSpan parts[]{prefill_slice(span, 0u, split_rows),
                                  prefill_slice(span, split_rows, num_rows - split_rows)};
        if (rt::memcpy_h2d_async(r->d_prefill_spans + 1u, parts, sizeof(parts), cstream) != cudaSuccess)
            return false;
    }

    // Bucket just the score stride. Device metadata supplies exact visible lengths.
    if (max_possible_vis > cfg.max_position_embeddings) return false;
    has_any_long_dsa = max_possible_vis > cfg.dsa_index_topk;
    if (num_rows <= 256u && has_any_long_dsa) {
        max_possible_vis = std::min(std::bit_ceil(max_possible_vis), cfg.max_position_embeddings);
    }
    score_tile_rows = std::min(num_rows, std::max(1u, kDsaScratchFloats / std::max(1u, max_possible_vis)));
    if (!has_any_long_dsa) return true;
    const auto& modes = r->modes;
    if (is_contiguous_prefill && (modes.dsa_q8 || modes.dsa_radix11 || modes.dsa_score_rows)) {
        // Only large prefills reclaim activation scratch. Short suffixes
        // share the existing score slab with decode.
        const size_t available = !recording && num_rows >= 256u ? r->dsa_free_bytes : 0u;
        const auto histogram = modes.dsa_radix11 && cfg.dsa_index_topk == S16_K31_DSA_INDEX_TOPK
            ? kernels::dsa_radix11_scratch_bytes(1u, max_possible_vis) : 0u;
        const auto plan = dsa_scratch_plan(num_rows, max_possible_vis, available, histogram, modes.dsa_score_rows);
        score_tile_rows = plan.rows;
        reclaimed_scores = plan.reclaimed;
        radix11 = plan.radix;
        if (reclaimed_scores) return true;
    }
    const uint32_t histogram_words = radix11
        ? static_cast<uint32_t>(kernels::dsa_radix11_row_words(max_possible_vis)) : 0u;
    return r->ensure_dsa_score_scratch(score_tile_rows * (max_possible_vis + histogram_words));
}

bool CollectivePass::run_collective(const ForwardCollective& step, CollectiveSlice slice) {
    auto* tx = r->h_coll_tx + slice.staged;
    auto* rx = r->h_coll_rx + slice.staged;
    const auto t0 = std::chrono::steady_clock::now();
    const uint64_t seq = inout_rdma_seq++;
    bool ok = false;
    switch (step.op) {
        case ForwardOp::ReduceF32:
            ok = r->fabric->ar16_f32(seq, reinterpret_cast<float*>(tx), reinterpret_cast<float*>(rx), step.count);
            break;
        case ForwardOp::ReduceBF16:
            ok = r->fabric->ar16_bf16(seq, reduce_plane(step.count, true, slice),
                                      reduce_plane(step.count, false, slice), step.count);
            break;
        case ForwardOp::ReduceToBF16:
            ok = r->fabric->ar16_f32_to_bf16(seq, reinterpret_cast<float*>(tx),
                                              reinterpret_cast<bf16_t*>(rx), step.count);
            break;
        case ForwardOp::ScatterBF16:
            ok = r->fabric->rs16_bf16(seq, reduce_plane(step.count, true, slice),
                                     reduce_plane(step.count, false, slice), step.count,
                                     registered_reduction(step.count, slice));
            break;
        case ForwardOp::PairGather:
            ok = r->fabric->pair_ag16(seq, tx, step.count, rx);
            break;
        case ForwardOp::RoutedGather:
            slice.gather = step.routed_offset;
            [[fallthrough]];
        case ForwardOp::SpGather:
            ok = r->fabric->pair_ag16(seq, tx, step.count, sp_gather_rx(step.count, slice));
            break;
        case ForwardOp::SpAllToAll:
        case ForwardOp::AllToAll:
            ok = r->fabric->alltoall_16(seq, tx, step.count,
                step.op == ForwardOp::SpAllToAll ? sp_gather_rx(step.count, slice) : rx);
            break;
        case ForwardOp::OwnerGather:
            ok = r->fabric->owner_cache_gather_queries(seq, step.mla_ordinal, tx, step.count, rx);
            break;
        case ForwardOp::OwnerBroadcast:
            ok = r->fabric->owner_cache_broadcast(seq, step.mla_ordinal, tx, step.count);
            break;
        case ForwardOp::OwnerScatter:
            ok = r->fabric->owner_cache_scatter_outputs(seq, step.mla_ordinal, tx, step.count, rx);
            break;
    }
    const double elapsed = std::chrono::duration<double, std::micro>(std::chrono::steady_clock::now() - t0).count();
    rdma_us_accum += elapsed;
    fabric_us[static_cast<size_t>(step.op)] += elapsed;
    return ok;
}

bool CollectivePass::record_collective(const ForwardCollective& step, bool split) {
    // One entry per fabric call, even when signal and wait are separate nodes.
    if (recording->steps.size() + 2u >= kDoorbellStride) return false;
    recording->steps.push_back(step);
    const uint32_t step_idx = static_cast<uint32_t>(recording->steps.size());
#ifdef S16_DIRECT
    auto* db = r->d_doorbell;
    if (direct::signal(cstream, &db->gpu_ready_seq, &db->run_base_seq, step_idx) != cudaSuccess) return false;
    return split || direct::acquire(cstream, &db->cpu_done_seq, &db->run_base_seq, step_idx) == cudaSuccess;
#else
    if (split) {
        S16_LAUNCH_KERNEL(s16_gpu_doorbell_signal_only_kernel, 1u, 1u, 0u, cstream, r->d_doorbell, step_idx);
    } else {
        S16_LAUNCH_KERNEL(s16_gpu_doorbell_handoff_kernel, 1u, 1u, 0u, cstream, r->d_doorbell, step_idx);
    }
    return cudaGetLastError() == cudaSuccess;
#endif
}

// A handoff publishes this producer before waiting on the previous one.
// The next call must produce the opposite slice. A synchronous dependency
// (for example a DSA exchange inside MLA) also consumes its own signal.
bool CollectivePass::handoff(ForwardOp op, size_t count) {
    if (!pipelined) return collective(op, count);
    return collective_begin(op, count) && collective_end();
}

bool CollectivePass::drain_pipeline() {
    if (!outstanding.count) return true;
    if (!doorbell.finish() || !run_collective(outstanding, outstanding_wire)) return false;
    outstanding = {};
    issued = 0u;
    return true;
}

bool CollectivePass::collective(ForwardOp op, size_t count, uint32_t mla_ordinal) {
    if (!launch_ok) return false;
    const ForwardCollective step{op, count, mla_ordinal, stage, wire.routed};
    if (recording) return record_collective(step, false);
    if (pipelined) return collective_begin(op, count, mla_ordinal) && collective_end() && drain_pipeline();
    if (!r->fabric || W == 1u) {
        const size_t bytes = op == ForwardOp::ReduceF32 ? count * sizeof(float) :
                             op == ForwardOp::ReduceBF16 ? count * sizeof(bf16_t) : count;
        if (stage == ForwardStage::Dspark) {
            // Local rollout reads packets and rewrites transitions on the host.
            if (rt::stream_sync(cstream) != cudaSuccess) return false;
            std::memcpy(r->h_coll_rx, r->h_coll_tx, bytes);
            return true;
        }
        return rt::memcpy_d2d_async(r->h_coll_rx, r->h_coll_tx, bytes, cstream) == cudaSuccess;
    }
    const bool ready = eager_doorbell ? doorbell.signal_eager(inout_rdma_seq) && doorbell.finish()
                                      : rt::stream_sync(cstream) == cudaSuccess;
    return ready && run_collective(step, wire);
}

bool CollectivePass::collective_begin(ForwardOp op, size_t count, uint32_t mla_ordinal) {
    if (!launch_ok) return false;
    pending_step = {op, count, mla_ordinal, stage, wire.routed};
    if (recording) return record_collective(pending_step, true);
    if (pipelined) {
        if (!count || (outstanding.count && outstanding_wire.staged == wire.staged)) return false;
        if (!issued) doorbell.begin(0u);
        return doorbell.signal_offset(++issued);
    }
    if (r->fabric && W > 1u && eager_doorbell) return doorbell.signal_eager(inout_rdma_seq);
    return true;
}

bool CollectivePass::collective_end() {
    if (!launch_ok) return false;
    if (recording) {
#ifdef S16_DIRECT
        auto* db = r->d_doorbell;
        return direct::acquire(cstream, &db->cpu_done_seq, &db->run_base_seq,
                               static_cast<uint32_t>(recording->steps.size())) == cudaSuccess;
#else
        S16_LAUNCH_KERNEL(s16_gpu_doorbell_wait_only_kernel, 1u, 1u, 0u, cstream,
                          r->d_doorbell, static_cast<uint32_t>(recording->steps.size()));
        return cudaGetLastError() == cudaSuccess;
#endif
    }
    // No eager consumer has been enqueued yet, so only the CPU needs to wait.
#ifdef S16_DIRECT
    if (doorbell.active && direct::kick() != cudaSuccess) return false;
#endif
    if (pipelined) {
        if (outstanding.count && (!doorbell.wait_ready() ||
                                 !run_collective(outstanding, outstanding_wire))) return false;
        outstanding = pending_step;
        outstanding_wire = wire;
        return true;
    }
    if (doorbell.active) return doorbell.finish() && run_collective(pending_step, wire);
    return collective(pending_step.op, pending_step.count, pending_step.mla_ordinal);
}

bool ForwardPass::enqueue_layers() {
    uint32_t nvb[2]{};
    const auto full = sp_rows(0u, num_rows, R);
    if (!split_rows) return enqueue_slice(full, Phase::Full, 0u, nvb[0]);
    if (!enqueue_slice(full, Phase::Embed, 0u, nvb[0])) return false;

    // Publishing B retires A's fabric call. Publishing A of the next
    // phase retires B. Keep the two wire slices live through routed down.
    const SpRows parts[]{sp_rows(0u, split_rows, R), sp_rows(split_rows, num_rows - split_rows, R)};
    const bool hybrid = r->prefill_dual == PrefillMode::Hybrid;
    // Only B of the last rank can have padding. The hybrid FFN restores
    // [A_rank, B_rank] when writing its final projection strips.
    if (full.local > r->bank_rows || parts[1].local_first + parts[1].local != full.local ||
        parts[0].valid + parts[1].valid != full.valid) return false;
    auto both = [&](Phase phase, uint32_t layer) {
        return enqueue_slice(parts[0], phase, layer, nvb[0]) &&
               enqueue_slice(parts[1], phase, layer, nvb[1]);
    };
    for (uint32_t l = 0u; l < cfg.num_hidden_layers; ++l) {
        const auto start = std::chrono::steady_clock::now();
        pipelined = true;
        if ((l && !both(Phase::AttnHidden, l)) || !both(Phase::Attention, l)) return false;
        const auto mid = std::chrono::steady_clock::now();
        const auto attention = std::chrono::duration<double, std::micro>(mid - start).count();
        attn_us += attention;
        if (cfg.is_kda_layer(l)) kda_us += attention;
        const bool moe = !cfg.is_dense_mlp_layer(l);
        if (!both(Phase::FfnHidden, l) || ((moe || !hybrid) && !both(Phase::Down, l))) return false;
        if (hybrid) {
            // Only PairGather(B), or the dense hidden gather(B), remains.
            // The full projection strips now have exclusive use of the doorbell.
            if (!drain_pipeline() || nvb[0] != nvb[1]) return false;
            pipelined = false;
            if (!enqueue_slice(full, Phase::FullFfn, l, nvb[0])) return false;
        } else if (moe) {
            if (!both(Phase::Experts, l) || !both(Phase::Norm, l) || !both(Phase::Up, l)) return false;
        }
        ffn_us += std::chrono::duration<double, std::micro>(std::chrono::steady_clock::now() - mid).count();
    }
    if (!drain_pipeline()) return false;
    pipelined = false;
    // Only B contains the sample. Both slices can contribute the final tap.
    const bool ok = both(Phase::Head, cfg.num_hidden_layers);
    wire = {};
    return ok;
}

bool ForwardPass::enqueue_slice(SpRows mb, Phase phase, uint32_t layer, uint32_t& nvb) {
    const uint32_t num_rows = mb.count;
    const bool dual = num_rows != this->num_rows;
    const bool full_ffn = phase == Phase::FullFfn;
    // Partition all data live across handoffs. Single-stage temporaries
    // (attention QKV, dense projection scratch and expert CSR) are ordered
    // on the same queue and can be reused immediately by the other slice.
    const size_t row_offset = mb.first;
    const size_t common_half = std::min(r->coll_half_bytes, r->agreed_coll_half_bytes);
    const size_t stride = common_half / this->num_rows;
    const size_t coll_half_bytes = dual ? stride * num_rows : common_half;
    const size_t hidden_row = H + H / 32u + 6u * cfg.num_experts_per_token;
    const size_t routed_row = cfg.routed_expert_hidden_size + cfg.routed_expert_hidden_size / 32u;
    const auto slice_wire = [&](size_t first) {
        return CollectiveSlice{first * stride, first * H, first * hidden_row,
            routed_gather_offset(this->num_rows, first, hidden_row, routed_row)};
    };
    wire = slice_wire(row_offset);
    // The two gathers have independent source pitches and may even use
    // different backing planes. Unpack into consecutive prompt rows.
    const auto unpack_gathers = [&](auto&& unpack) {
        if (full_ffn) {
            unpack(sp_rows(0u, split_rows, R), slice_wire(0u));
            unpack(sp_rows(split_rows, num_rows - split_rows, R), slice_wire(split_rows));
        } else {
            unpack(mb, wire);
        }
    };
    auto* tx = r->h_coll_tx + wire.staged;
    auto* rx = r->h_coll_rx + wire.staged;
    auto* tx_bf16 = reinterpret_cast<bf16_t*>(tx);
    auto* rx_bf16 = reinterpret_cast<bf16_t*>(rx);
    auto* tx_f32 = reinterpret_cast<float*>(tx);
    auto* rx_f32 = reinterpret_cast<float*>(rx);
    auto* row_meta = r->d_row_meta + row_offset;
    auto* phys_topk = r->d_phys_topk + row_offset * cfg.dsa_index_topk;
    auto* write_slots = r->d_write_kv_slots + row_offset;
    auto* long_dsa = r->d_row_need_long_dsa + row_offset;
    auto* spans = r->d_prefill_spans + (dual ? (row_offset ? 2u : 1u) : 0u);
    auto* h_in = r->d_h_in + row_offset * H;
    auto* topk_ids = r->d_topk_ids + row_offset * cfg.num_experts_per_token;
    auto* topk_weights = r->d_topk_weights + row_offset * cfg.num_experts_per_token;
    auto* taps = r->d_dspark_planar + size_t(mb.local_first) * H;
    // The allocation fits the larger projection, but SiTU and shared down
    // use the actual layer's row stride, including the padded scale pitch.
    const uint32_t ffn_width = (cfg.is_dense_mlp_layer(layer) ? cfg.intermediate_size
                                                             : cfg.shared_intermediate_size) / W;
    auto* gu = r->d_ffn_gu_bf16 + row_offset * 2u * ffn_width;
    auto* act_bf = r->d_ffn_act_bf16 + row_offset * ffn_width;
    auto* act_fp = r->d_ffn_act_fp8 + row_offset * ffn_width;
    auto* act_sc = r->d_ffn_act_sc + row_offset * Mxfp8Mat::scale_stride(ffn_width);
    auto* shared_out = r->d_shared_out_f32 + row_offset * H;
    auto* zin = r->d_zin_all + row_offset * cfg.routed_expert_hidden_size;
    auto* znorm = r->d_znorm_all + row_offset * cfg.routed_expert_hidden_size;
    auto* zin_fp = r->d_zin_fp8 + row_offset * cfg.routed_expert_hidden_size;
    auto* zin_sc = r->d_zin_scales_rm + row_offset * (cfg.routed_expert_hidden_size / 32u);
    const bool embed = phase == Phase::Full || phase == Phase::Embed;
    if (embed) {
        /* Build physical `write_kv_slots` & short-context (`vis_len <= dsa_index_topk`) `d_phys_topk` on GPU */
        S16_LAUNCH_KERNEL(
            s16_build_mla_write_and_short_phys_topk_kernel, num_rows, 256u, 0u, cstream,
            row_meta, r->d_slot_page_tables, r->d_slot_seq_lens,
            write_slots, phys_topk, long_dsa,
            num_rows, r->max_pages_per_slot, cfg.dsa_index_topk, is_contiguous_prefill);
    }
    const int32_t graph_bkt = sm121::graph_bucket_index(num_rows);
    uint32_t seg_cursor = 0u;

    // Kernel wrappers consume their launch errors. Latch them before a
    // later successful launch can hide a missing node in a cached graph.
    cudaError_t segment_error = cudaSuccess;
    auto check_launch = [&](cudaError_t status) {
        if (status == cudaSuccess) return;
        if (launch_ok || status != cudaErrorNotSupported) segment_error = status;
        launch_ok = false;
    };
    auto exec_gpu_segment = [&](auto&& body_fn) {
        if (!launch_ok) return;
        if (!seg_graph_active) {
            body_fn();
            return;
        }
        const uint32_t sid = seg_cursor++;
        if (r->streams.has_captured_segment(graph_bkt, sid)) {
            launch_ok = r->streams.launch_captured_segment(graph_bkt, sid) == cudaSuccess;
            return;
        }
        if (r->streams.begin_segment_capture(graph_bkt, sid)) {
            body_fn();
            check_launch(cudaGetLastError());
            const bool captured = r->streams.end_segment_capture(
                graph_bkt, sid, kPinnedGraphLimit - r->graph_bytes(), launch_ok, runtime_graph_uma_floor(r->uma_floor));
            if (!launch_ok && segment_error != cudaErrorNotSupported) return;
            if (captured) {
                launch_ok = r->streams.launch_captured_segment(graph_bkt, sid) == cudaSuccess;
                return;
            }
        }
        // No nodes executed during capture. Discard the incomplete graph
        // and clear a recoverable capture error before eager submission.
        (void)cudaGetLastError();
        launch_ok = true;
        segment_error = cudaSuccess;
        body_fn();
    };

    auto finalize_embedding = [&]() {
        const dim3 grid((H + 255u) / 256u, num_rows, 1u);
        S16_LAUNCH_KERNEL(s16_embed_finalize_and_visual_scatter_kernel, grid, 256u, 0u, cstream,
            rx_f32, any_visual ? r->d_visual_batch_rows : nullptr,
            any_visual ? r->d_row_visual_idx : nullptr, r->d_x_embed, num_rows, H);
    };
    if (embed) {
        /* 1. Vocab-Parallel Embedding Lookup + AR16 + Multimodal Scatter */
        exec_gpu_segment([&]() {
            const dim3 egrid((H + 255u) / 256u, num_rows, 1u);
            S16_LAUNCH_KERNEL(
                s16_vocab_parallel_embed_f32_kernel, egrid, 256u, 0u, cstream,
                row_meta, r->d_embed_vocab_shard, tx_f32,
                num_rows, H, V_off, V_loc);
        });
        if (!collective(ForwardOp::ReduceF32, static_cast<size_t>(num_rows) * H)) return false;

        /* Prepare probe & DSpark tap containers */
        if (record_layer_probes) {
            out_result.probe_attn_out.assign(cfg.num_hidden_layers, {});
            out_result.probe_ffn_out.assign(cfg.num_hidden_layers, {});
            out_result.probe_attnres_mix.assign(cfg.num_hidden_layers, {});
            out_result.probe_attnres_nvb.assign(cfg.num_hidden_layers, 0u);
        }

        if (phase == Phase::Embed) {
            // Consume both halves of the contiguous FP32 embedding before
            // the first attention producer can reuse staged RX.
            finalize_embedding();
            return cudaGetLastError() == cudaSuccess;
        }
    }

    auto record_bf16_probe = [&](const bf16_t* d_src, size_t elems, std::vector<float>& dst) {
        if (d_src == rx_bf16) {
            // The synchronous mixed collective has already completed this host buffer.
            dst.resize(elems);
            for (size_t i = 0; i < elems; ++i) dst[i] = d_src[i].to_float();
            return true;
        }
        std::vector<bf16_t> tmp(elems);
        if (rt::memcpy_d2h_async(tmp.data(), d_src, elems * sizeof(bf16_t), cstream) != cudaSuccess)
            return false;
        if (rt::stream_sync(cstream) != cudaSuccess) return false;
        dst.resize(elems);
        for (size_t i = 0u; i < elems; ++i) dst[i] = tmp[i].to_float();
        return true;
    };

    // AttnRes consumes the BF16 result directly from coherent RX. Probes
    // and small models retain FP32 inputs to the mixed-precision reduction.
    const bool fast_bf16_wire = (W == 16u) && (r->fabric != nullptr) &&
                                !record_layer_probes && (cfg.hidden_size >= 4096u);
    const bool use_mixed_ar = r->fabric && W > 1u;
    // Only reduction buffers are padded. The GPU sees exactly num_rows
    // metadata entries, so dummy rows cannot address a page, recurrent
    // state, snapshot, router, DSpark window or logit.
    const bool sp = sequence_parallel();
    // A physical page may be shared by several cached prefixes. The sum
    // over spans bounds the number of distinct slots without assuming
    // contiguous page IDs. Exact lengths are available outside capture.
    size_t visible_bound = 0;
    if (dual) {
        visible_bound = static_cast<size_t>(rows[row_offset + num_rows - 1u].pos) + 1u;
    } else if (is_contiguous_prefill) {
        for (const auto& span : out_result.prefill_spans)
            visible_bound += static_cast<size_t>(rows[span.first + span.count - 1u].pos) + 1u;
    }
    const uint32_t local_rows = sp ? mb.local : num_rows;
    const uint32_t wire_rows = sp ? local_rows * W : num_rows;
    const uint32_t row_base = sp ? mb.base : 0u;
    const uint32_t valid_rows = sp ? mb.valid : num_rows;
    const size_t sublayer_size = static_cast<size_t>(wire_rows) * H;
    const auto zero_pad = [&](uint32_t cols) {
        if (wire_rows == num_rows) return;
        const size_t count = static_cast<size_t>(wire_rows) * cols;
        check_launch(cudaMemsetAsync(reduce_plane(count, true) + static_cast<size_t>(num_rows) * cols,
                                     0, (wire_rows - num_rows) * cols * sizeof(bf16_t), cstream));
    };
    bf16_t* sublayer_out = fast_bf16_wire ? reduce_plane(sublayer_size, false) :
                           use_mixed_ar ? rx_bf16 : r->d_sublayer_out;
    // Both AttnHidden (or Head) calls consume the full FFN result before
    // the attention kernels can reuse the projection scratch.
    if (hybrid_ffn_out && (phase == Phase::AttnHidden || phase == Phase::Head))
        sublayer_out = hybrid_ffn_out + size_t(mb.local_first) * H;
    const bool use_mx = r->dense_mxfp8_active && !record_layer_probes;
    auto* h_fp8 = use_mx && H == S16_K31_HIDDEN_SIZE ? (r->d_h_in_fp8 + row_offset * H) : nullptr;
    auto* h_sc = h_fp8 ? (r->d_h_in_sc + row_offset * Mxfp8Mat::scale_stride(H)) : nullptr;
    auto gemm_split = [&](const bf16_t* act, const bf16_t* weights, const Mxfp8Mat& mx,
                          kernels::FusedSplitOutDesc out, uint32_t m, uint32_t k, cudaStream_t st,
                          uint32_t projection_cols = 0u, bool prequantized = false) {
        if (use_mx && mx) {
            const bool hidden = act == h_in && h_fp8;
            const bool ffn = act == act_bf;
            auto* fp8 = hidden ? h_fp8 : ffn ? act_fp : r->d_dense_act_fp8;
            auto* sc = hidden ? h_sc : ffn ? act_sc : r->d_dense_act_sc;
            if (!hidden && !prequantized) {
                check_launch(kernels::launch_quantize_bf16_weight_to_mxfp8_rowmajor(
                    act, fp8, sc, m, k, st));
            }
            out.prepacked = mx.prepacked;
            check_launch(kernels::launch_dense_split_sm121(
                fp8, sc, mx.fp8, mx.sc, out, m, k, st, !is_contiguous_prefill, projection_cols));
        } else {
            check_launch(kernels::launch_dense_split_sm121(act, nullptr, weights, nullptr, out, m, k, st));
        }
    };
    auto gemm_out = [&](const bf16_t* act, const bf16_t* weights, const Mxfp8Mat& mx,
                        auto* dst, uint32_t m, uint32_t n, uint32_t k, cudaStream_t st,
                        bool prequantized = false, uint32_t projection_cols = 0u,
                        bool match_bf16_splits = false) {
        if (use_mx && mx) {
            kernels::FusedSplitOutDesc out{};
            out.num_outs = 1u;
            out.total_cols = out.cols[0] = n;
            out.dst[0] = dst;
            out.dst_is_f32[0] = sizeof(*dst) == sizeof(float);
            gemm_split(act, weights, mx, out, m, k, st, projection_cols, prequantized);
        } else {
            // Keep the BF16 warp reductions (including the router and LM
            // head) when multiple slots together exceed one decode tile.
            const uint32_t tile = is_contiguous_prefill ? m : 32u;
            for (uint32_t base = 0; base < m; base += tile) {
                const uint32_t count = std::min(m - base, tile);
                const auto* x = act + static_cast<size_t>(base) * k;
                auto* y = dst + static_cast<size_t>(base) * n;
                if constexpr (sizeof(*dst) == sizeof(float)) {
                    check_launch(kernels::launch_gemm_bf16_sm121_f32(x, weights, y, count, n, k, st));
                } else {
                    check_launch(kernels::launch_dense_gemm_bf16_or_mxfp8_wormhole(
                        x, nullptr, nullptr, weights, nullptr, nullptr, y, count, n, k,
                        false, nullptr, nullptr, 0ULL, st,
                        match_bf16_splits ? projection_cols : 0u));
                }
            }
        }
    };
    // Each strip is [16, local_rows, H/S]. The registered RX prefix holds
    // the S packed results, so the SP gather region is never a temporary.
    // The projection scratch is dead by the time AttnRes needs the unpack.
    const uint32_t slices = sp && !dual ? prefill_rs_slices(num_rows, r->prefill_slices) : 1u;
    bool reduced_strips = false;
    auto project_sublayer = [&](const bf16_t* in, const bf16_t* weights, const Mxfp8Mat& mx,
                                 uint32_t k, bool prequantized, const float* add = nullptr) {
        if (!fast_bf16_wire) {
            gemm_out(in, weights, mx, tx_f32, num_rows, H, k, cstream, prequantized);
            return;
        }
        auto* tx = reduce_plane(sublayer_size, true);
        const uint32_t width = H / slices;
        const size_t count = size_t(wire_rows) * width;
        auto project = [&](uint32_t s) {
            const size_t first = size_t(s) * width;
            auto* dst = tx + s * count;
            const auto strip = mx.slice(first, k);
            if (add || full_ffn) {
                kernels::FusedSplitOutDesc out{};
                out.num_outs = 1u;
                out.total_cols = out.cols[0] = width;
                out.dst[0] = dst;
                out.add_f32 = add ? add + first : nullptr;
                out.add_stride = H;
                out.sp_split_rows = full_ffn ? split_rows : 0u;
                gemm_split(in, weights + first * k, strip, out, num_rows, k, cstream, H, prequantized);
            } else {
                gemm_out(in, weights + first * k, strip, dst, num_rows, width, k, cstream, prequantized, H);
            }
        };
        if (slices == 1u) {
            project(0u);
            return;
        }

        auto* rx = reduce_plane(sublayer_size, false);
        const uint32_t base = static_cast<uint32_t>(inout_rdma_seq);
        doorbell.begin(base > UINT32_MAX - slices ? 0u : base);
        auto submit = [&](uint32_t s) {
            project(s);
            if (wire_rows > num_rows)
                check_launch(cudaMemsetAsync(tx + s * count + size_t(num_rows) * width, 0,
                    size_t(wire_rows - num_rows) * width * sizeof(bf16_t), cstream));
            return launch_ok && doorbell.signal_offset(s + 1u);
        };
        launch_ok = submit(0u);
        for (uint32_t s = 0; launch_ok && s < slices; ++s) {
            // Both signals share a base. The GPU may already have produced
            // the next strip when wait_ready() observes the first one.
            const bool last = s + 1u == slices;
            launch_ok = last ? doorbell.finish() : submit(s + 1u) && doorbell.wait_ready();
            if (!launch_ok) return;
            const auto start = std::chrono::steady_clock::now();
            launch_ok = r->fabric->rs16_bf16(inout_rdma_seq++, tx + s * count, rx + s * (count / W),
                                              count, registered_reduction(sublayer_size, wire));
            const double us = std::chrono::duration<double, std::micro>(
                std::chrono::steady_clock::now() - start).count();
            rdma_us_accum += us;
            fabric_us[static_cast<size_t>(ForwardOp::ScatterBF16)] += us;
        }
        if (!launch_ok) return;
        sublayer_out = reinterpret_cast<bf16_t*>(r->d_proj_f32_scratch);
        const dim3 grid((H + 255u) / 256u, local_rows);
        S16_LAUNCH_KERNEL(s16_transpose_ag16_bf16_kernel, grid, 256u, 0u, cstream,
                          rx, sublayer_out, slices, local_rows, width);
        check_launch(cudaGetLastError());
        reduced_strips = true;
    };
    auto situ = [&](const bf16_t* gate, const bf16_t* up, uint32_t width, uint32_t stride,
                    const Mxfp8Mat& down, cudaStream_t stream) {
        const bool quant = use_mx && down && !(width & 31u);
        const dim3 grid((width + 255u) / 256u, num_rows);
        S16_LAUNCH_KERNEL(s16_situ_and_mul_bf16_kernel, grid, 256u, 0u, stream,
            gate, up, quant ? nullptr : act_bf, num_rows, width, stride,
            cfg.situ_beta, cfg.situ_linear_beta, quant ? act_fp : nullptr,
            quant ? act_sc : nullptr);
        check_launch(cudaGetLastError());
        return quant;
    };
    auto reduce_sublayer = [&]() {
        if (!launch_ok) return false;
        const size_t count = sublayer_size;
        if (sp) {
            if (reduced_strips) {
                reduced_strips = false;
                return true;
            }
            sublayer_out = reduce_plane(sublayer_size, false);
            zero_pad(H);
            return handoff(ForwardOp::ScatterBF16, count);
        }
        if (fast_bf16_wire) return collective(ForwardOp::ReduceBF16, count);
        if (use_mixed_ar) {
            return collective(ForwardOp::ReduceToBF16, count);
        } else {
            exec_gpu_segment([&]() {
                S16_LAUNCH_KERNEL(
                    s16_cast_f32_to_bf16_kernel, s16_vec4_blocks(count), 256u, 0u, cstream,
                    tx_f32, sublayer_out, count);
            });
        }
        return true;
    };

    if (valid_rows > r->bank_rows) return false;
    auto* running = r->d_running_p + size_t(mb.local_first) * H;
    auto* bank = r->d_res_bank + size_t(mb.local_first) * NB * H;
    const auto sp_hidden = [&](const auto& ly, bool ffn, uint32_t blocks, bool snapshot, int32_t tap) {
        const bool route = ffn && ly.d_moe_gate_w;
        const uint32_t k = route ? cfg.num_experts_per_token : 0u;
        // A legacy unpacked routed-down projection still needs BF16.
        const bool fp = h_fp8 && (!route || ly.mx_moe_routed_down);
        const size_t elems = static_cast<size_t>(local_rows) * H;
        const size_t hidden = fp ? elems + elems / 32u : elems * sizeof(bf16_t);
        const size_t pairs = static_cast<size_t>(local_rows) * k;
        const size_t bytes = hidden + pairs * 6u;
        if (bytes > coll_half_bytes / W) return false;
        if (phase == Phase::Full || phase == Phase::AttnHidden || phase == Phase::FfnHidden) {
            auto* ids = reinterpret_cast<uint16_t*>(tx + hidden);
            auto* weights = reinterpret_cast<float*>(ids + pairs);
            if (valid_rows != local_rows) check_launch(cudaMemsetAsync(tx, 0, bytes, cstream));
            if (valid_rows) {
                auto* local_bf = fp ? h_in : tx_bf16;
                check_launch(kernels::launch_attn_res_fused_aggregate(
                    sublayer_out, running, bank, blocks, snapshot,
                    ffn ? ly.d_mlp_res_norm : ly.d_self_res_norm,
                    ffn ? ly.d_mlp_res_proj : ly.d_self_res_proj,
                    ffn ? ly.d_post_attn_ln : ly.d_input_ln, nullptr, local_bf,
                    fp ? reinterpret_cast<fp8_e4m3_t*>(tx) : nullptr,
                    fp ? reinterpret_cast<ue8m0_t*>(tx + elems) : nullptr,
                    nullptr, valid_rows, H, NB, cfg.rms_norm_eps, false, cstream,
                    tap >= 0 ? taps + size_t(tap) * this->num_rows * H : nullptr));
                if (route) {
                    // Match the long-prefill BF16 accumulation order even when
                    // this rank owns fewer than 32 rows.
                    kernels::FusedSplitOutDesc gate{};
                    gate.num_outs = 1u;
                    gate.total_cols = gate.cols[0] = cfg.num_experts;
                    gate.dst[0] = r->d_router_logits_f32;
                    gate.dst_is_f32[0] = 1u;
                    check_launch(kernels::launch_dense_split_sm121(local_bf, nullptr, ly.d_moe_gate_w,
                        nullptr, gate, valid_rows, H, cstream));
                    check_launch(kernels::launch_moe_router_select(r->d_router_logits_f32, ly.d_moe_corr_bias,
                        ids, weights, valid_rows, cfg.num_experts, k, cfg.routed_scaling_factor, cstream));
                }
            }
            // The preceding RS protects the registered gather plane from
            // reuse. Tap planes stay local until the FC exchange.
            if (!handoff(fp ? ForwardOp::SpGather : ForwardOp::PairGather, bytes)) return false;
            if (dual) return true;
        }
        unpack_gathers([&](SpRows part, CollectiveSlice src) {
            const size_t part_bytes = size_t(part.local) * (fp ? H + H / 32u : H * sizeof(bf16_t)) +
                                      size_t(part.local) * k * 6u;
            const size_t first = part.first - mb.first;
            const dim3 grid((H / 8u + 255u) / 256u, part.count);
            S16_LAUNCH_KERNEL(s16_sp_unpack_hidden_kernel, grid, 256u, 0u, cstream,
                fp ? sp_gather_rx(part_bytes, src) : r->h_coll_rx + src.staged, part.local, H, k,
                h_in + first * H, fp ? h_fp8 + first * H : nullptr,
                fp ? h_sc + first * Mxfp8Mat::scale_stride(H) : nullptr,
                topk_ids + first * k, topk_weights + first * k);
        });
        if (!fp && h_fp8) check_launch(kernels::launch_quantize_bf16_weight_to_mxfp8_rowmajor(
            h_in, h_fp8, h_sc, num_rows, H, cstream));
        return launch_ok && cudaGetLastError() == cudaSuccess;
    };

    /* 2. Execute All 93 Hybrid KDA + NoPE Sparse-MLA + Latent MXFP4 MoE Layers on GPU */
    for (uint32_t l = layer; l < cfg.num_hidden_layers; ++l) {
        const auto& ly = r->layers[l];

        const bool attention = phase == Phase::Full || phase == Phase::AttnHidden || phase == Phase::Attention;
        stage = cfg.is_kda_layer(l) ? ForwardStage::Kda : ForwardStage::Mla;
        const auto t_attn = split_rows ? std::chrono::steady_clock::time_point{} : std::chrono::steady_clock::now();
        /* 2A. Pre-Attention AttnResidual (`NB=8`) + DSpark Tap Capture + Front-End Projections! */
        const uint32_t cur_nvb    = nvb;
        const bool     snap_after = (l > 0u) && cfg.writes_attn_res_bank_pre_attn(l);
        const int32_t  prev_tap   = (l > 0u) ? cfg.dspark_tap_index(l - 1u) : -1;

        if (attention && sp && l && !sp_hidden(ly, false, cur_nvb, snap_after, prev_tap)) return false;
        if (phase == Phase::AttnHidden) return true;

        if (attention && cfg.is_kda_layer(l)) {
            const uint32_t ko     = static_cast<uint32_t>(cfg.kda_ordinal(l));
            const uint32_t H_loc  = cfg.kda_num_heads / W;
            const uint32_t D_kda  = cfg.kda_head_dim;
            const uint32_t P_loc  = H_loc * D_kda;
            const uint32_t Rf     = cfg.kda_forget_rank;
            const uint32_t Rf_loc = ly.kda_fa_replicated ? Rf : Rf / W;
            bf16_t* fa_dst = ly.kda_fa_replicated ? r->d_fa_full : tx_bf16;

            exec_gpu_segment([&]() {
                if (l == 0u) {
                    if (!dual) finalize_embedding();
                    check_launch(kernels::launch_attn_res_init_l0(
                        r->d_x_embed + row_offset * H, ly.d_input_ln, running, bank,
                        h_in, nullptr, nullptr, num_rows, H, NB, cfg.rms_norm_eps, false, cstream,
                        row_base, valid_rows));
                    if (h_fp8) check_launch(kernels::launch_quantize_bf16_weight_to_mxfp8_rowmajor(
                        h_in, h_fp8, h_sc, num_rows, H, cstream));
                } else if (!sp) {
                    bf16_t* tap_dst =
                        (prev_tap >= 0 && static_cast<uint32_t>(prev_tap) < cfg.dspark_num_taps)
                            ? (r->d_dspark_planar + static_cast<size_t>(prev_tap) * num_rows * H)
                            : nullptr;
                    check_launch(kernels::launch_attn_res_fused_aggregate(
                        sublayer_out, running, bank,
                        cur_nvb, snap_after,
                        ly.d_self_res_norm, ly.d_self_res_proj, ly.d_input_ln,
                        record_layer_probes ? r->d_mix_scratch : nullptr, h_in, h_fp8, h_sc, nullptr,
                        num_rows, H, NB, cfg.rms_norm_eps, false, cstream, tap_dst));
                }

                /* Fused 6-way `[q; k; v; g; b; f_a]` GEMM when contiguous in slab! */
                if (ly.kda_in_fused_6) {
                    const uint32_t n_tot = 4u * P_loc + H_loc + Rf_loc;
                    kernels::FusedSplitOutDesc sp{};
                    sp.num_outs   = 6u;
                    sp.total_cols = n_tot;
                    sp.dst[0] = r->d_q_raw; sp.cols[0] = P_loc;  sp.col_offs[0] = 0u;
                    sp.dst[1] = r->d_k_raw; sp.cols[1] = P_loc;  sp.col_offs[1] = P_loc;
                    sp.dst[2] = r->d_v_raw; sp.cols[2] = P_loc;  sp.col_offs[2] = 2u * P_loc;
                    sp.dst[3] = r->d_g_out; sp.cols[3] = P_loc;  sp.col_offs[3] = 3u * P_loc;
                    sp.dst[4] = r->d_b_raw; sp.cols[4] = H_loc;  sp.col_offs[4] = 4u * P_loc;
                    sp.dst[5] = fa_dst;    sp.cols[5] = Rf_loc; sp.col_offs[5] = 4u * P_loc + H_loc;
                    gemm_split(h_in, ly.d_kda_q_proj, ly.mx_kda_q, sp, num_rows, H, cstream);
                } else {
                    gemm_out(h_in, ly.d_kda_q_proj, ly.mx_kda_q, r->d_q_raw, num_rows, P_loc, H, cstream);
                    gemm_out(h_in, ly.d_kda_k_proj, ly.mx_kda_k, r->d_k_raw, num_rows, P_loc, H, cstream);
                    gemm_out(h_in, ly.d_kda_v_proj, ly.mx_kda_v, r->d_v_raw, num_rows, P_loc, H, cstream);
                    gemm_out(h_in, ly.d_attn_g_proj, ly.mx_attn_g,
                                  r->d_g_out, num_rows, P_loc, H, cstream);
                    gemm_out(h_in, ly.d_kda_b_proj, ly.mx_kda_b, r->d_b_raw, num_rows, H_loc, H, cstream);
                    // Replicated FA follows the six-way schedule even on an unpacked rank.
                    gemm_out(h_in, ly.d_kda_f_a_proj, ly.mx_kda_fa, fa_dst, num_rows, Rf_loc, H, cstream,
                             false, ly.kda_fa_replicated ? 4u * P_loc + H_loc + Rf_loc : 0u);
                }
            });

            if (l == 0u) nvb = 1u;
            else if (snap_after) ++nvb;

            if (record_layer_probes) {
                out_result.probe_attnres_nvb[l] = nvb;
                const bf16_t* mix_src =
                    (l == 0u) ? r->d_x_embed
                              : r->d_mix_scratch;
                if (!record_bf16_probe(mix_src, static_cast<size_t>(num_rows) * H, out_result.probe_attnres_mix[l])) return false;
            }

            /* 2-Hop `PAIR_AG16` on forget bottleneck `f_a` (`[num_rows, Rf_loc]` BF16 = `16 B/row`) */
            if (!ly.kda_fa_replicated) {
                if (!collective(ForwardOp::PairGather, static_cast<size_t>(num_rows) * Rf_loc * sizeof(bf16_t))) return false;
            }

            exec_gpu_segment([&]() {
                if (!ly.kda_fa_replicated && W > 1u) {
                    const dim3 tgrid((Rf + 255u) / 256u, num_rows, 1u);
                    S16_LAUNCH_KERNEL(
                        s16_transpose_ag16_bf16_kernel, tgrid, 256u, 0u, cstream,
                        rx_bf16, r->d_fa_full, W, num_rows, Rf_loc);
                } else if (!ly.kda_fa_replicated) {
                    check_launch(rt::memcpy_d2d_async(r->d_fa_full, rx_bf16,
                        static_cast<size_t>(num_rows) * Rf * sizeof(bf16_t), cstream));
                }

                const bool fuse_fb = ly.kda_fa_replicated && use_mx && ly.mx_kda_fb &&
                                     D_kda == 128u && Rf == 128u;
                if (!fuse_fb) gemm_out(r->d_fa_full, ly.d_kda_f_b_proj, ly.mx_kda_fb,
                                       r->d_a_raw, num_rows, P_loc, Rf, cstream);

                // Global parents in B would index A's raw rows. Use the
                // linear conv path with this slot's history, already updated
                // by A on the ordered queue. Replay keeps its metadata path.
                const size_t state_idx = static_cast<size_t>(ko) * max_slots;
                bf16_t* conv = r->d_kda_conv_state + state_idx * 9u * P_loc;
                float* ssm = r->d_kda_ssm_state + state_idx * P_loc * D_kda;
                check_launch(kernels::launch_kda_fused_conv_silu_l2_gate(
                    r->d_q_raw, r->d_k_raw, r->d_v_raw, nullptr,
                    ly.d_kda_q_conv1d, ly.d_kda_k_conv1d, ly.d_kda_v_conv1d,
                    dual ? conv + size_t(first_slot) * 9u * P_loc : conv,
                    r->d_a_raw, ly.d_kda_a_log, ly.d_kda_dt_bias, r->d_b_raw,
                    r->d_q_hat, r->d_k_hat, r->d_v_conv, r->d_g_log, r->d_beta,
                    num_rows, H_loc, D_kda, cfg.kda_l2_norm_eps, cfg.kda_gate_lower_bound,
                    cstream, dual ? nullptr : r->d_row_meta, is_contiguous_prefill ? nullptr :
                        r->d_raw_qkv_bf16 + size_t(ko) * r->delta_pool_rows * 3u * P_loc,
                    fuse_fb ? r->d_fa_full : nullptr, fuse_fb ? ly.mx_kda_fb.fp8 : nullptr,
                    fuse_fb ? ly.mx_kda_fb.sc : nullptr, ly.mx_kda_fb.prepacked));

                if (is_contiguous_prefill) {
                    const uint32_t n = static_cast<uint32_t>(kda_spans.size());
                    float* snapshots = r->d_snap_ssm_f32 + static_cast<size_t>(ko) * P_loc * D_kda;
                    // Large, eager slices may borrow the inactive projection scratch.
                    // Only the ragged tail resumes the register scan after WY.
                    const auto& span = out_result.prefill_spans.front();
                    // A single unaligned checkpoint disables WY on both halves,
                    // exactly as in the unsplit recurrence.
                    const uint32_t wy_end = n == 1u && !record_layer_probes && num_rows > 256u &&
                        H_loc == 6u && D_kda == 128u && H >= 7168u ? kda_wy_rows(this->num_rows, span.snap_rows) : 0u;
                    const uint32_t wy_rows = wy_end > mb.first ? std::min(num_rows, wy_end - mb.first) : 0u;
                    if (wy_rows) {
                        check_launch(kernels::launch_kda_chunk64_sm121(
                            r->d_q_hat, r->d_k_hat, r->d_v_conv, r->d_g_log, r->d_beta,
                            ssm, r->d_kda_attn_f32, wy_rows, H_loc, cstream, r->d_proj_f32_scratch,
                            static_cast<size_t>(num_rows) * H * sizeof(float),
                            spans, snapshots, cfg.num_kda_layers));
                    }
                    if (wy_rows < num_rows) {
                        check_launch(kernels::launch_kda_linear_prefill(
                            r->d_q_hat, r->d_k_hat, r->d_v_conv, r->d_g_log, r->d_beta,
                            ssm, r->d_kda_attn_f32, num_rows, H_loc, D_kda, cstream,
                            spans, n, snapshots, cfg.num_kda_layers, wy_rows));
                    }
                    const dim3 grid((P_loc + 127u) / 128u, n);
                    S16_LAUNCH_KERNEL(
                        s16_kda_update_prefill_conv_hist_kernel, grid, 128u, 0u, cstream,
                        r->d_q_raw, r->d_k_raw, r->d_v_raw, conv,
                        r->d_snap_conv_bf16 + static_cast<size_t>(ko) * 9u * P_loc,
                        spans, cfg.num_kda_layers, P_loc);
                } else {
                    const size_t vec = static_cast<size_t>(ko) * r->delta_pool_rows * P_loc;
                    const size_t sc = static_cast<size_t>(ko) * r->delta_pool_rows * H_loc;
                    check_launch(kernels::launch_kda_delta_log_tree_verify(
                        r->d_q_hat, r->d_k_hat, r->d_v_conv, r->d_g_log, r->d_beta,
                        nullptr, ssm, r->d_kda_attn_f32,
                        r->d_delta_k_f32 + vec, r->d_delta_v_f32 + vec, r->d_delta_g_f32 + vec,
                        r->d_delta_beta_f32 + sc, static_cast<uint32_t>(kda_spans.size()),
                        num_rows, H_loc, D_kda, cstream, r->d_kda_spans, row_meta, max_slot_span,
                        r->modes.kda_ancestor_masks));
                }

                const bool quant = use_mx && ly.mx_attn_o && !(D_kda & 31u);
                check_launch(kernels::launch_kda_fused_rmsnorm_gated(
                    r->d_kda_attn_f32, r->d_g_out, ly.d_kda_o_norm,
                    quant ? nullptr : r->d_attn_gated_bf16, num_rows, H_loc, D_kda, cfg.rms_norm_eps,
                    cstream, quant ? r->d_dense_act_fp8 : nullptr, quant ? r->d_dense_act_sc : nullptr));

                project_sublayer(r->d_attn_gated_bf16, ly.d_attn_o_proj, ly.mx_attn_o, P_loc, quant);
            });

            if (!reduce_sublayer()) return false;
        } else if (attention) {
            /* 2B. Strict-NoPE Sparse-MLA + DSA Indexer + 8-Way Intra-Switch OwnerCache */
            const uint32_t mo         = static_cast<uint32_t>(cfg.mla_ordinal(l));
            const int32_t  owned_slot = r->mla_ord_to_owned[mo];
            // Prefill and mixed hot/cold batches still populate the hot slots.
            const bool write_mla = owned_slot >= 0 || r->mla_replica_tokens;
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

            auto launch_front = [&]() {
                // Replicated index projections follow one owner schedule even
                // when only some ranks have a contiguous pack.
                const uint32_t prefix = ly.mla_qa_replicated || r->mla_qa_sharded ? 0u : Rq_loc;
                const uint32_t owner_cols = prefix + Didx + Hidx + O_loc + Kva;
                if (ly.mla_front_fused) {
                    const auto* front = prefix ? ly.d_mla_q_a_proj : ly.d_dsa_wk;
                    const uint32_t n_tot = prefix + Didx + Hidx + O_loc + (write_mla ? Kva : 0u);
                    kernels::FusedSplitOutDesc sp{};
                    sp.total_cols = n_tot;
                    auto add_output = [&](bf16_t* dst, uint32_t cols) {
                        const uint32_t i = sp.num_outs++;
                        sp.dst[i] = dst;
                        sp.cols[i] = cols;
                        if (i) sp.col_offs[i] = sp.col_offs[i - 1u] + sp.cols[i - 1u];
                    };
                    if (prefix) add_output(tx_bf16, prefix);
                    add_output(r->d_dsa_k_raw, Didx);
                    add_output(r->d_dsa_w_full, Hidx);
                    // A non-owner omits KV-A (928 instead of 1504 columns
                    // on K3.1). Its four-way sum would make the replicated
                    // index keys and weights differ from the owner's two-way
                    // sum. Later, paged DSA can score on either rank.
                    // Preserve the original four-way local attention gate.
                    const auto plan = kernels::mla_front_plan(n_tot, owner_cols, H);
                    if (use_mx && ly.mx_mla_front && (!is_contiguous_prefill || num_rows <= 32u) &&
                        plan.separate_gate()) {
                        const uint32_t first = prefix + Didx + Hidx;
                        sp.total_cols = first;
                        gemm_split(h_in, front, ly.mx_mla_front, sp, num_rows, H, cstream, plan.index_cols);
                        const auto gate = ly.mx_mla_front.slice(first, H);
                        kernels::FusedSplitOutDesc g{};
                        g.num_outs = 1u;
                        g.total_cols = g.cols[0] = O_loc;
                        g.dst[0] = r->d_g_out;
                        gemm_split(h_in, ly.d_attn_g_proj, gate, g, num_rows, H, cstream, plan.gate_cols);
                    } else {
                        add_output(r->d_g_out, O_loc);
                        if (write_mla) add_output(r->d_mla_kva, Kva);
                        gemm_split(h_in, front, ly.mx_mla_front, sp, num_rows, H, cstream);
                    }
                } else {
                    if (prefix)
                        gemm_out(h_in, ly.d_mla_q_a_proj, ly.mx_mla_qa, tx_bf16, num_rows, Rq_loc, H, cstream);
                    gemm_out(h_in, ly.d_dsa_wk, ly.mx_dsa_wk, r->d_dsa_k_raw,
                             num_rows, Didx, H, cstream, false, owner_cols);
                    gemm_out(h_in, ly.d_attn_g_proj, ly.mx_attn_g,
                                  r->d_g_out, num_rows, O_loc, H, cstream, false,
                                  r->mla_replica_tokens ? owner_cols : 0u);
                    if (write_mla) {
                        gemm_out(h_in, ly.d_mla_kv_a_proj, ly.mx_mla_kva,
                                      r->d_mla_kva, num_rows, Kva, H, cstream, false,
                                      r->mla_replica_tokens ? owner_cols : 0u);
                    }
                    if (ly.d_dsa_w_proj_all != nullptr) {
                        gemm_out(h_in, ly.d_dsa_w_proj_all, ly.mx_dsa_w_proj,
                                      r->d_dsa_w_full, num_rows, Hidx, H, cstream, false, owner_cols);
                    } else if (has_any_long_dsa) {
                        gemm_out(h_in, ly.d_dsa_w_proj_loc, ly.mx_dsa_w_proj,
                                      r->d_dsa_w_full, num_rows, Hidx_loc, H, cstream);
                    }
                }
            };

            exec_gpu_segment([&]() {
                if (l == 0u) {
                    if (!dual) finalize_embedding();
                    check_launch(kernels::launch_attn_res_init_l0(
                        r->d_x_embed + row_offset * H, ly.d_input_ln, running, bank,
                        h_in, nullptr, nullptr, num_rows, H, NB, cfg.rms_norm_eps, false, cstream,
                        row_base, valid_rows));
                    if (h_fp8) check_launch(kernels::launch_quantize_bf16_weight_to_mxfp8_rowmajor(
                        h_in, h_fp8, h_sc, num_rows, H, cstream));
                } else if (!sp) {
                    bf16_t* tap_dst =
                        (prev_tap >= 0 && static_cast<uint32_t>(prev_tap) < cfg.dspark_num_taps)
                            ? (r->d_dspark_planar + static_cast<size_t>(prev_tap) * num_rows * H)
                            : nullptr;
                    check_launch(kernels::launch_attn_res_fused_aggregate(
                        sublayer_out, running, bank,
                        cur_nvb, snap_after,
                        ly.d_self_res_norm, ly.d_self_res_proj, ly.d_input_ln,
                        record_layer_probes ? r->d_mix_scratch : nullptr, h_in, h_fp8, h_sc, nullptr,
                        num_rows, H, NB, cfg.rms_norm_eps, false, cstream, tap_dst));
                }

                // Use the same (N=Rq,K=H) projection for every verification
                // width. The aligned GEMM picks its K partition from N,K.
                if (ly.mla_qa_replicated) {
                    gemm_out(h_in, ly.d_mla_q_a_proj_repl, ly.mx_mla_qa,
                                  r->d_cq_norm, num_rows, Rq, H, cstream);
                } else if (r->mla_qa_sharded) {
                    gemm_out(h_in, ly.d_mla_q_a_proj, ly.mx_mla_qa, tx_bf16,
                             num_rows, Rq_loc, H, cstream, false, Rq, true);
                }
                if (!r->mla_qa_sharded) launch_front();
            });
            if (r->mla_qa_sharded) {
                if (!collective_begin(ForwardOp::PairGather, size_t(num_rows) * Rq_loc * sizeof(bf16_t)))
                    return false;
                exec_gpu_segment(launch_front);
                if (!collective_end() || !drain_pipeline()) return false;
            }

            if (l == 0u) nvb = 1u;
            else if (snap_after) ++nvb;

            if (record_layer_probes) {
                out_result.probe_attnres_nvb[l] = nvb;
                const bf16_t* mix_src =
                    (l == 0u) ? r->d_x_embed
                              : r->d_mix_scratch;
                if (!record_bf16_probe(mix_src, static_cast<size_t>(num_rows) * H, out_result.probe_attnres_mix[l])) return false;
            }

            if (!ly.mla_qa_replicated && !r->mla_qa_sharded &&
                !collective(ForwardOp::PairGather, size_t(num_rows) * Rq_loc * sizeof(bf16_t))) return false;

            DsaIndexKTokenEntry* dsa_layer_pool =
                r->d_dsa_kv_pool + static_cast<size_t>(mo) * r->max_kv_pages * kKvPageTokens;
            MlaFp8TokenEntry* mla_layer_pool =
                (owned_slot >= 0)
                    ? (r->d_mla_kv_pool + static_cast<size_t>(owned_slot) * r->max_kv_pages * kKvPageTokens)
                    : write_mla ? r->d_mla_replica_pool + size_t(r->mla_ord_to_replica[mo]) * r->mla_replica_tokens
                                : nullptr;

            exec_gpu_segment([&]() {
                const bool quant = use_mx && ly.mx_mla_qb && !(Rq & 31u);
                const bool keep_bf = !quant || (has_any_long_dsa && !ly.mla_qb_wqb_fused && !ly.mx_dsa_wqb);
                auto* cq = keep_bf ? r->d_cq_norm : nullptr;
                auto* cq_fp = quant ? r->d_dense_act_fp8 : nullptr;
                auto* cq_sc = quant ? r->d_dense_act_sc : nullptr;
                if (!ly.mla_qa_replicated && W > 1u) {
                    S16_LAUNCH_KERNEL(
                        s16_transpose_ag16_rmsnorm_bf16_kernel, num_rows, 256u, Rq * sizeof(bf16_t), cstream,
                        rx_bf16, ly.d_mla_q_a_ln, cq, num_rows, Rq, Rq_loc, cfg.rms_norm_eps,
                        cq_fp, cq_sc, r->mla_qa_sharded);
                } else {
                    S16_LAUNCH_KERNEL(
                        s16_rmsnorm_bf16_rows_kernel, num_rows, 256u, 0u, cstream,
                        ly.mla_qa_replicated ? r->d_cq_norm : rx_bf16,
                        ly.d_mla_q_a_ln, cq, num_rows, Rq, cfg.rms_norm_eps, cq_fp, cq_sc);
                }

                // BF16 keeps the same warp-dot Q-B projection for short,
                // mixed and long batches. Only MXFP8 packs both matrices.
                if (ly.mla_qb_wqb_fused && has_any_long_dsa && use_mx && ly.mx_mla_qb) {
                    const uint32_t n_tot = H_loc * D_qk + Hidx_loc * Didx;
                    kernels::FusedSplitOutDesc sp{};
                    sp.num_outs   = 2u;
                    sp.total_cols = n_tot;
                    sp.dst[0] = r->d_mla_qb;    sp.cols[0] = H_loc * D_qk;    sp.col_offs[0] = 0u;
                    sp.dst[1] = r->d_dsa_q_loc; sp.cols[1] = Hidx_loc * Didx; sp.col_offs[1] = H_loc * D_qk;
                    gemm_split(r->d_cq_norm, ly.d_mla_q_b_proj, ly.mx_mla_qb, sp,
                               num_rows, Rq, cstream, H_loc * D_qk, quant);
                } else {
                    gemm_out(r->d_cq_norm, ly.d_mla_q_b_proj, ly.mx_mla_qb,
                                  r->d_mla_qb, num_rows, H_loc * D_qk, Rq, cstream, quant);
                    if (has_any_long_dsa) {
                        gemm_out(r->d_cq_norm, ly.d_dsa_wq_b, ly.mx_dsa_wqb,
                                      r->d_dsa_q_loc, num_rows, Hidx_loc * Didx, Rq, cstream, quant);
                    }
                }

                /* Write replicated 132B FP8 `DsaIndexKTokenEntry` on ALL ranks (pass total_kv_len=0 to skip scan here!) */
                check_launch(kernels::launch_dsa_indexer_strict_nope(
                    r->d_dsa_q_loc, r->d_dsa_k_raw, r->d_dsa_w_full,
                    ly.d_dsa_k_gamma, ly.d_dsa_k_beta,
                    dsa_layer_pool, write_slots, nullptr, nullptr,
                    nullptr, nullptr,
                    num_rows, 0u, Hidx, Didx, cfg.dsa_index_topk, cfg.dsa_layernorm_eps, cstream));

                if (write_mla) {
                    S16_LAUNCH_KERNEL(
                        s16_mla_kv_rmsnorm_pack_656b_local_kernel, num_rows, 256u, 0u, cstream,
                        r->d_mla_kva, ly.d_mla_kv_a_ln, mla_layer_pool, write_slots,
                        num_rows, Rkv, D_pe, cfg.rms_norm_eps,
                        owned_slot >= 0 ? r->max_kv_pages * kKvPageTokens : r->mla_replica_tokens);
                }
            });

            // Profiling fences only complete stages, never individual radix passes.
            const bool measure = r->profile && is_contiguous_prefill && has_any_long_dsa && !recording;
            auto mark = [&](double* elapsed) {
                return timing.mark(measure, elapsed, [&] { return rt::stream_sync(cstream) == cudaSuccess; });
            };
            if (has_any_long_dsa) {
                const size_t row_bytes = cfg.dsa_index_topk * sizeof(int32_t);
                const size_t q_bytes = size_t(Hidx_loc) * Didx * sizeof(bf16_t);
                const auto [ways, chunk_rows, begin, end, routed] = dsa_shard(
                    r->modes.dsa_ways, W, R, r->topo.entry(R).island_pos, num_rows, max_possible_vis,
                    is_contiguous_prefill, owner_cache, use_mla_replica, owned_slot >= 0,
                    coll_half_bytes, q_bytes, row_bytes);
                const size_t slice_bytes = chunk_rows * row_bytes;
                auto route = [&](const void* src, void* dst, uint64_t sources,
                                 size_t width, size_t input, size_t output) {
                    S16_LAUNCH_KERNEL(s16_dsa_route_slices_kernel,
                        (output / sizeof(uint4) + 255u) / 256u, 256u, 0u, cstream,
                        static_cast<const uint4*>(src), static_cast<uint4*>(dst), sources,
                        width / sizeof(uint4), input / sizeof(uint4), output / sizeof(uint4));
                    check_launch(cudaGetLastError());
                };
                if (W > 1u) {
                    const uint32_t gathered = routed ? chunk_rows : num_rows;
                    if (routed) {
                        route(r->d_dsa_q_loc, tx_bf16, ways == 16u ? kDsaLogicalRanks : dsa_query_positions(r->topo),
                              chunk_rows * q_bytes,
                              num_rows * q_bytes, W * chunk_rows * q_bytes);
                        if (!collective(ForwardOp::AllToAll, chunk_rows * q_bytes)) return false;
                    } else {
                        check_launch(rt::memcpy_d2d_async(tx_bf16, r->d_dsa_q_loc, num_rows * q_bytes, cstream));
                        if (!collective(ForwardOp::PairGather, num_rows * q_bytes)) return false;
                    }
                    const dim3 tgrid((Hidx * Didx + 255u) / 256u, gathered, 1u);
                    S16_LAUNCH_KERNEL(
                        s16_transpose_ag16_bf16_kernel, tgrid, 256u, 0u, cstream,
                        rx_bf16, r->d_dsa_q_full, W, gathered, Hidx_loc * Didx);
                    check_launch(cudaGetLastError());

                    if (ly.d_dsa_w_proj_all == nullptr) {
                        check_launch(rt::memcpy_d2d_async(
                            tx_bf16, r->d_dsa_w_full,
                            static_cast<size_t>(num_rows) * Hidx_loc * sizeof(bf16_t), cstream));
                        if (!collective(ForwardOp::PairGather, static_cast<size_t>(num_rows) * Hidx_loc * sizeof(bf16_t))) return false;
                        const dim3 twgrid((Hidx + 255u) / 256u, num_rows, 1u);
                        S16_LAUNCH_KERNEL(
                            s16_transpose_ag16_bf16_kernel, twgrid, 256u, 0u, cstream,
                            rx_bf16, r->d_dsa_w_full, W, num_rows, Hidx_loc);
                        check_launch(cudaGetLastError());
                    }
                } else {
                    check_launch(rt::memcpy_d2d_async(
                        r->d_dsa_q_full, r->d_dsa_q_loc,
                        static_cast<size_t>(num_rows) * Hidx * Didx * sizeof(bf16_t), cstream));
                }

                // Score in device memory. The scorer uses this buffer as packed
                // query scratch and leaves precomputed short rows untouched.
                if (!mark(nullptr)) return false;
                if (reclaimed_scores && recording) return false;
                auto* scores = reclaimed_scores
                    ? reinterpret_cast<float*>(static_cast<uint8_t*>(r->act_slab.data()) + r->dsa_free_offset)
                    : static_cast<float*>(r->dsa_score_slab.data());
                auto* histogram = radix11
                    ? reinterpret_cast<uint32_t*>(scores + size_t(score_tile_rows) * max_possible_vis) : nullptr;
                const uint32_t pages = is_contiguous_prefill && r->modes.dsa_q8 ? r->modes.dsa_k_pages : 0u;
                for (uint32_t base = begin; base < end; base += score_tile_rows) {
                    const kernels::DsaPagedBatch batch{
                        row_meta, long_dsa,
                        is_contiguous_prefill ? nullptr : r->d_slot_seq_lens,
                        r->max_pages_per_slot, base, pages};
                    const cudaError_t status = kernels::launch_dsa_paged_batch(
                        r->d_dsa_q_full + size_t(routed ? base - begin : base) * Hidx * Didx,
                        r->d_dsa_w_full + static_cast<size_t>(base) * Hidx,
                        dsa_layer_pool, r->d_slot_page_tables, batch,
                        scores,
                        phys_topk + static_cast<size_t>(base) * cfg.dsa_index_topk,
                        std::min(end - base, score_tile_rows), max_possible_vis,
                        Hidx, Didx, cfg.dsa_index_topk, cstream, histogram);
                    if (status != cudaSuccess) return false;
                }
                if (!mark(&timing.score_us)) return false;
                if (ways > 1u) {
                    const size_t bytes = (end - begin) * row_bytes;
                    const auto* indices = phys_topk + static_cast<size_t>(begin) * cfg.dsa_index_topk;
                    if (bytes && rt::memcpy_d2d_async(tx, indices, bytes, cstream) != cudaSuccess) return false;
                    if (bytes < slice_bytes && cudaMemsetAsync(tx + bytes, 0xff,
                            slice_bytes - bytes, cstream) != cudaSuccess) return false;
                    if (ways == 16u) {
                        // PairGather writes rank * slice_bytes regardless of island order.
                        // Only the contiguous prefix comprises actual prompt rows.
                        if (!collective(ForwardOp::PairGather, slice_bytes) ||
                            rt::memcpy_d2d_async(phys_topk, rx, num_rows * row_bytes, cstream) != cudaSuccess)
                            return false;
                    } else if (use_mla_replica) {
                        if (!collective(ForwardOp::PairGather, slice_bytes)) return false;
                        route(rx, phys_topk, dsa_scorer_ranks(r->topo, R), slice_bytes,
                              W * slice_bytes, num_rows * row_bytes);
                    } else {
                        if (!collective(ForwardOp::OwnerGather, slice_bytes, mo)) return false;
                        if (owned_slot >= 0 && rt::memcpy_d2d_async(phys_topk, rx,
                                num_rows * row_bytes, cstream) != cudaSuccess) return false;
                    }
                    if (!mark(&timing.index_us)) return false;
                }
            }

            /* Matrix-absorbed `q_abs_local = [q_nope * W_kc | q_pe]` -> 1-hop OwnerCache Gather/Scatter */
            const size_t q_abs_elems = static_cast<size_t>(num_rows) * H_loc * Kva;
            const size_t ctx_elems   = static_cast<size_t>(num_rows) * H_loc * Rkv;
            const bool owner_bf16 = owner_cache && fast_bf16_wire;
            const bool native_owner = owner_bf16 && H_loc == 6u && Rkv == S16_K31_KV_LORA_RANK &&
                D_nope == S16_K31_QK_NOPE_HEAD_DIM && D_pe == S16_K31_QK_ROPE_HEAD_DIM &&
                cfg.dsa_index_topk == S16_K31_DSA_INDEX_TOPK;
            const uint32_t slots = r->max_kv_pages * kKvPageTokens;
            // Reuse inactive MoE buffers for Q, O and the cacheable KV replica.
            // After absorption, the projection scratch can hold either the
            // physical-to-compact map or the expanded, remapped top-k rows.
            const size_t scratch_words = static_cast<size_t>(num_rows) * H;
            const uint32_t capacity = static_cast<uint32_t>(std::min<size_t>(
                UINT16_MAX, scratch_words * sizeof(float) / sizeof(MlaFp8TokenEntry)));
            const auto mode = r->modes.mla_long;
            const bool parallel_mla = native_owner && is_contiguous_prefill && !use_mla_replica &&
                mla_broadcast_requested(mode, num_rows >= 256u, num_rows >= sm121::kNumSms,
                                        visible_bound <= capacity) &&
                H == S16_K31_HIDDEN_SIZE && cfg.routed_expert_hidden_size >= H_loc * Kva &&
                capacity >= cfg.dsa_index_topk &&
                static_cast<size_t>(slots) + capacity + 1u <= scratch_words;
            const size_t wire_bytes = owner_bf16 ? sizeof(bf16_t) : sizeof(float);
            const size_t query_row = size_t(H_loc) * Kva * wire_bytes;
            const size_t context_row = size_t(H_loc) * Rkv * wire_bytes;
            const bool gather_native = native_owner && !parallel_mla && !use_mla_replica;
            const uint32_t owner_tile = gather_native
                ? owner_mla_tile_rows(num_rows, coll_half_bytes, query_row, context_row) : num_rows;
            const bool tiled = owner_tile < num_rows;
            if (gather_native && (!owner_tile || !r->owner_mla_scratch.data ||
                r->owner_mla_scratch.bytes < kernels::owner_mla_scratch_bytes() ||
                (tiled && cfg.routed_expert_hidden_size < H_loc * Kva))) return false;
            const bool device_io = parallel_mla || use_mla_replica || tiled;
            // Only the non-native owner fallback still expands full gathered buffers.
            auto pack_tx = [&](const float* src, size_t n) {
                S16_LAUNCH_KERNEL(s16_cast_f32_to_bf16_kernel, s16_vec4_blocks(n),
                                  256u, 0u, cstream, src, tx_bf16, n);
            };
            auto expand_rx = [&](float* dst, size_t n) {
                S16_LAUNCH_KERNEL(s16_cast_bf16_to_f32_kernel, s16_vec4_blocks(n),
                                  256u, 0u, cstream, rx_bf16, dst, n);
            };

            exec_gpu_segment([&]() {
                check_launch(kernels::launch_owner_mla_absorb(
                    r->d_mla_qb, ly.d_w_kc, owner_bf16 ? nullptr : tx_f32,
                    num_rows, H_loc, D_nope, D_pe, Rkv, cstream,
                    device_io ? zin : owner_bf16 ? tx_bf16 : nullptr));
            });

            if (use_mla_replica) {
                check_launch(kernels::launch_local_sparse_mla_bf16(
                    zin, mla_layer_pool, phys_topk, znorm,
                    num_rows, cfg.dsa_index_topk, cstream, !is_contiguous_prefill, r->owner_mla_scratch));
            } else if (parallel_mla) {
                // Usually a single broadcast. When a long prefix could exceed
                // the uint16_t dictionary, bound each tile by its worst case
                // of topk distinct keys per row. Never truncate a selection.
                const uint32_t tile = visible_bound <= capacity ? num_rows : capacity / cfg.dsa_index_topk;
                for (uint32_t first = 0; first < num_rows; first += tile) {
                    const uint32_t count = std::min(tile, num_rows - first);
                    const uint32_t limit = std::min<size_t>(visible_bound, count * cfg.dsa_index_topk);
                    const size_t packet_bytes = 16u + size_t(count) * cfg.dsa_index_topk * sizeof(uint16_t)
                                              + size_t(limit) * sizeof(MlaFp8TokenEntry);
                    if (packet_bytes > coll_half_bytes) return false;
                    if (owned_slot >= 0) {
                        check_launch(kernels::launch_mla_pack_packet(
                            mla_layer_pool, phys_topk + size_t(first) * cfg.dsa_index_topk,
                            count, slots, limit, reinterpret_cast<uint32_t*>(r->d_proj_f32_scratch),
                            tx, cstream));
                    }
                    if (!collective(ForwardOp::OwnerBroadcast, packet_bytes, mo)) return false;
                    if (measure) timing.packet(tx, limit);
                    check_launch(kernels::launch_mla_local_prefill(
                        zin + size_t(first) * H_loc * Kva, tx,
                        reinterpret_cast<int32_t*>(r->d_proj_f32_scratch),
                        reinterpret_cast<MlaFp8TokenEntry*>(shared_out),
                        znorm + size_t(first) * H_loc * Rkv, count, cstream));
                }
            } else if (tiled) {
                // Use the same device Q/O storage as parallel MLA. The two
                // wire halves hold only a tile, in way-major order on the owner.
                for (uint32_t first = 0; first < num_rows; first += owner_tile) {
                    const auto count = std::min(owner_tile, num_rows - first);
                    if (rt::memcpy_d2d_async(tx, zin + size_t(first) * H_loc * Kva,
                            count * query_row, cstream) != cudaSuccess ||
                        !collective(ForwardOp::OwnerGather, count * query_row, mo)) return false;
                    if (owned_slot >= 0)
                        check_launch(kernels::launch_owner_sparse_mla_bf16(
                            rx_bf16, mla_layer_pool, phys_topk + size_t(first) * cfg.dsa_index_topk, tx_bf16,
                            count, cfg.dsa_index_topk, cstream, !is_contiguous_prefill, r->owner_mla_scratch,
                            num_rows));
                    if (!collective(ForwardOp::OwnerScatter, count * context_row, mo) ||
                        rt::memcpy_d2d_async(znorm + size_t(first) * H_loc * Rkv, rx,
                            count * context_row, cstream) != cudaSuccess) return false;
                }
            } else if (owner_cache) {
                // Non-owners record both handoffs with no intervening MLA kernel.
                if (!collective(ForwardOp::OwnerGather, q_abs_elems * wire_bytes, mo)) return false;

                if (owned_slot >= 0) {
                    exec_gpu_segment([&]() {
                        constexpr uint32_t ways = S16ClusterTopology::kOwnerCacheWays;
                        if (native_owner) {
                            check_launch(kernels::launch_owner_sparse_mla_bf16(
                                rx_bf16, mla_layer_pool, phys_topk, tx_bf16,
                                num_rows, cfg.dsa_index_topk, cstream, !is_contiguous_prefill, r->owner_mla_scratch));
                            return;
                        }
                        float* queries = owner_bf16 ? tx_f32 : rx_f32;
                        float* contexts = owner_bf16 ? rx_f32 : tx_f32;
                        if (owner_bf16) expand_rx(queries, ways * q_abs_elems);
                        check_launch(kernels::launch_owner_sparse_mla(
                            queries, mla_layer_pool, phys_topk, contexts,
                            ways, num_rows, H_loc, Rkv, D_nope, D_pe, cfg.dsa_index_topk, cstream, !is_contiguous_prefill, r->owner_mla_scratch));
                        if (owner_bf16) pack_tx(contexts, ways * ctx_elems);
                    });
                }

                if (!collective(ForwardOp::OwnerScatter, ctx_elems * wire_bytes, mo)) return false;
            } else {
                exec_gpu_segment([&]() {
                    check_launch(kernels::launch_owner_sparse_mla(
                        tx_f32, mla_layer_pool, phys_topk, rx_f32,
                        1u, num_rows, H_loc, Rkv, D_nope, D_pe, cfg.dsa_index_topk, cstream));
                });
            }

            if (!mark(use_mla_replica ? &timing.replica_us :
                      parallel_mla ? &timing.broadcast_us : &timing.owner_us)) return false;
            exec_gpu_segment([&]() {
                const bool quant = use_mx && ly.mx_attn_o && !(D_v & 31u);
                check_launch(kernels::launch_owner_mla_project(
                    owner_bf16 ? nullptr : rx_f32, ly.d_w_vc_t, r->d_g_out,
                    quant ? nullptr : r->d_attn_gated_bf16, num_rows, H_loc, Rkv, D_v, cstream,
                    device_io ? znorm : owner_bf16 ? rx_bf16 : nullptr,
                    quant ? r->d_dense_act_fp8 : nullptr, quant ? r->d_dense_act_sc : nullptr));

                project_sublayer(r->d_attn_gated_bf16, ly.d_attn_o_proj, ly.mx_attn_o, O_loc, quant);
            });

            if (!reduce_sublayer()) return false;
        }

        if (phase == Phase::Attention) return launch_ok && cudaGetLastError() == cudaSuccess;
        if (record_layer_probes) {
            if (!record_bf16_probe(sublayer_out, static_cast<size_t>(num_rows) * H, out_result.probe_attn_out[l])) return false;
        }

        stage = ForwardStage::Ffn;
        const auto t_ffn = split_rows ? std::chrono::steady_clock::time_point{} : std::chrono::steady_clock::now();
        if (!split_rows) {
            const double layer_attn = std::chrono::duration<double, std::micro>(t_ffn - t_attn).count();
            attn_us += layer_attn;
            if (cfg.is_kda_layer(l)) kda_us += layer_attn;
        }
        /* 2C. Pre-FFN AttnResidual + L0 Dense SiTU MLP vs L1..92 Latent MXFP4 MoE */
        const uint32_t ffn_nvb = nvb;
        const bool down = phase == Phase::Full || phase == Phase::Down;
        if (sp && (down || phase == Phase::FfnHidden || (full_ffn && cfg.is_dense_mlp_layer(l))) &&
            !sp_hidden(ly, true, ffn_nvb, false, -1)) return false;
        if (phase == Phase::FfnHidden) return true;

        if (cfg.is_dense_mlp_layer(l)) {
            const uint32_t I_loc = cfg.intermediate_size / W;
            exec_gpu_segment([&]() {
                if (!sp) check_launch(kernels::launch_attn_res_fused_aggregate(
                    sublayer_out, running, bank,
                    ffn_nvb, false,
                    ly.d_mlp_res_norm, ly.d_mlp_res_proj, ly.d_post_attn_ln,
                    nullptr, h_in, h_fp8, h_sc, nullptr,
                    num_rows, H, NB, cfg.rms_norm_eps, false, cstream));

                const uint32_t stride = ly.dense_gu_fused ? 2u * I_loc : I_loc;
                auto* gate = gu;
                auto* up = gate + (ly.dense_gu_fused ? I_loc : size_t(num_rows) * I_loc);
                gemm_out(h_in, ly.d_dense_gate, ly.mx_dense_gate, gate, num_rows, stride, H, cstream);
                if (!ly.dense_gu_fused)
                    gemm_out(h_in, ly.d_dense_up, ly.mx_dense_up, up, num_rows, I_loc, H, cstream);
                const bool quant = situ(gate, up, I_loc, stride, ly.mx_dense_down, cstream);
                project_sublayer(act_bf, ly.d_dense_down, ly.mx_dense_down, I_loc, quant);
            });

            if (!reduce_sublayer()) return false;
        } else {
            // Latent MXFP4 MoE with the post-bind expert range and TP width.
            const uint32_t E        = cfg.num_experts;
            const uint32_t H_lat    = cfg.routed_expert_hidden_size;
            const uint32_t Hlat_loc = H_lat / W;
            const uint32_t Hlat_off = R * Hlat_loc;
            const uint32_t Ish_loc  = cfg.shared_intermediate_size / W;
            const uint32_t TopK_moe = cfg.num_experts_per_token;
            const uint32_t I_exp_loc= cfg.moe_intermediate_size / r->init_cfg.moe_tp_size;

            // Each group already owns disjoint experts (or TP halves).
            // Keep the router and expert CSR resident. Split the sequence
            // after the expert reduction, across both EP configurations.
            const bool sp_norm = sp;
            const bool norm_mx = use_mx && ly.mx_moe_routed_up && !(Hlat_loc & 31u);
            const bool sp_mx = sp && norm_mx;
            const size_t norm_bytes = size_t(local_rows) * (sp_mx
                ? kernels::sp_latent_bytes(Hlat_loc) : H_lat * sizeof(bf16_t));
            if (sp && norm_bytes > coll_half_bytes / W) return false;
            const bool gather_mxfp8 = W == 16u && r->fabric &&
                Hlat_loc && Hlat_loc * W == H_lat && (Hlat_loc & 31u) == 0u;
            const size_t local_elems = static_cast<size_t>(num_rows) * Hlat_loc;
            const size_t fp8_bytes = local_elems + (local_elems >> 5u);
            const uint32_t E_loc = E / W;
            const size_t shard_bytes = fp8_bytes + static_cast<size_t>(num_rows) * E_loc * sizeof(float);
            // PAIR_AG16 forwards two shards per switch peer. Keep the old
            // projection on undersized staging slabs, without another gather.
            const bool split_down = use_mx && ly.mx_moe_routed_down;
            const auto shard = router_shard(W, E, use_mx, static_cast<bool>(ly.mx_moe_routed_down));
            const bool shard_gate = !sp && gather_mxfp8 &&
                (shard == RouterShard::Mxfp8 || (shard == RouterShard::Bf16 && ly.d_moe_down_gate_shard)) &&
                shard_bytes <= coll_half_bytes / W &&
                shard_bytes <= std::min(r->slab_layout.tx_per_slot_bytes, r->slab_layout.rx_per_peer_bytes) / 2u;
            const bool fuse_down_and_gate = !sp && (shard_gate || ly.moe_down_gate_fused);
            const size_t local_shard_bytes = shard_gate ? shard_bytes :
                (gather_mxfp8 ? fp8_bytes : local_elems * sizeof(bf16_t));
            if (local_shard_bytes > coll_half_bytes / W) return false;
            // Check the entire A+B region with the full prompt geometry.
            // Unpack and the fabric must make exactly the same fallback.
            const bool reg_down = r->modes.reg_routed_gather && sp && gather_mxfp8 &&
                r->coherent_slab && r->slab_layout.can_gather_sp(
                    size_t(this->num_rows) * routed_row / W, slice_wire(0u).routed);

            bool sh_quant = use_mx && ly.mx_moe_sh_down && !(Ish_loc & 31u);
            if (down) {
                exec_gpu_segment([&]() {
                    if (!sp) check_launch(kernels::launch_attn_res_fused_aggregate(
                        sublayer_out, running, bank,
                        ffn_nvb, false,
                        ly.d_mlp_res_norm, ly.d_mlp_res_proj, ly.d_post_attn_ln,
                        nullptr, h_in, h_fp8, h_sc, nullptr,
                        num_rows, H, NB, cfg.rms_norm_eps, false, cstream));

                    if (fuse_down_and_gate) {
                        const uint32_t gate_cols = shard_gate ? E_loc : E;
                        const uint32_t n_tot = Hlat_loc + gate_cols;
                        const auto* gate = ly.d_moe_gate_w + (shard_gate ? static_cast<size_t>(R) * E_loc * H : 0u);
                        const auto* fused = shard_gate && !split_down ? ly.d_moe_down_gate_shard : ly.d_moe_routed_down;
                        if (gather_mxfp8) {
                            const bool split = split_down;
                            if (split) {
                                gemm_out(h_in, ly.d_moe_routed_down, ly.mx_moe_routed_down,
                                         r->d_proj_f32_scratch, num_rows, Hlat_loc, H, cstream);
                                gemm_out(h_in, gate, {}, r->d_router_logits_f32, num_rows, gate_cols, H, cstream);
                            } else {
                                gemm_out(h_in, fused, {}, r->d_proj_f32_scratch, num_rows, n_tot, H, cstream);
                            }
                            // A separate, full gate is already at the destination.
                            const uint32_t append = split && !shard_gate ? 0u : gate_cols;
                            const dim3 sgrid((Hlat_loc + append + 255u) / 256u, num_rows, 1u);
                            S16_LAUNCH_KERNEL(
                                s16_split_moe_quantize_local_kernel, sgrid, 256u, 0u, cstream,
                                r->d_proj_f32_scratch, split && shard_gate ? r->d_router_logits_f32 : nullptr,
                                tx, shard_gate ? nullptr : r->d_router_logits_f32,
                                num_rows, Hlat_loc, append);
                        } else if (use_mx && ly.mx_moe_routed_down) {
                            gemm_out(h_in, ly.d_moe_routed_down, ly.mx_moe_routed_down,
                                     tx_bf16, num_rows, Hlat_loc, H, cstream);
                            gemm_out(h_in, gate, {}, r->d_router_logits_f32, num_rows, E, H, cstream);
                        } else {
                            kernels::FusedSplitOutDesc sp{};
                            sp.num_outs = 2u;
                            sp.total_cols = n_tot;
                            sp.dst[0] = tx_bf16; sp.cols[0] = Hlat_loc;
                            sp.dst[1] = r->d_router_logits_f32; sp.cols[1] = E;
                            sp.col_offs[1] = Hlat_loc; sp.dst_is_f32[1] = 1u;
                            gemm_split(h_in, fused, {}, sp, num_rows, H, cstream);
                        }
                    } else {
                        gemm_out(h_in, ly.d_moe_routed_down, ly.mx_moe_routed_down,
                                 gather_mxfp8 ? zin : tx_bf16, num_rows, Hlat_loc, H, cstream);
                        if (gather_mxfp8) {
                            const dim3 qgrid((Hlat_loc + 255u) / 256u, num_rows, 1u);
                            S16_LAUNCH_KERNEL(
                                s16_quantize_bf16_to_mxfp8_rm_kernel, qgrid, 256u, 0u, cstream,
                                zin, reinterpret_cast<fp8_e4m3_t*>(tx),
                                reinterpret_cast<ue8m0_t*>(tx + local_elems), num_rows, Hlat_loc);
                        }
                    }
                });

                // Fork outside individual segments, after publishing the gather.
                // The activation stays on the shared stream until the latent reduction.
                if (!collective_begin(reg_down ? ForwardOp::RoutedGather : ForwardOp::PairGather,
                                      local_shard_bytes)) return false;
                if (!r->streams.fork_shared_stream()) return false;
                const uint32_t sh_stride = ly.moe_sh_gu_fused ? 2u * Ish_loc : Ish_loc;
                bf16_t* sh_gate = gu;
                bf16_t* sh_up = sh_gate + (ly.moe_sh_gu_fused ? Ish_loc : static_cast<size_t>(num_rows) * Ish_loc);
                gemm_out(h_in, ly.d_moe_sh_gate, ly.mx_moe_sh_gate, sh_gate, num_rows, sh_stride, H, sstream);
                if (!ly.moe_sh_gu_fused) {
                    gemm_out(h_in, ly.d_moe_sh_up, ly.mx_moe_sh_up, sh_up, num_rows, Ish_loc, H, sstream);
                }
                sh_quant = situ(sh_gate, sh_up, Ish_loc, sh_stride, ly.mx_moe_sh_down, sstream);
                if (!collective_end()) return false;
                if (dual) return launch_ok;
            }
            auto launch_shared_down = [&]() {
                gemm_out(act_bf, ly.d_moe_sh_down, ly.mx_moe_sh_down,
                         shared_out, num_rows, H, Ish_loc, sstream, sh_quant);
            };
            const size_t latent_elems = static_cast<size_t>(wire_rows) * H_lat;
            if (!dual || phase == Phase::Experts) {
                // TX cannot be narrowed in place across independent CTAs.
                float* latent = fast_bf16_wire ? (H_lat <= H ? r->d_proj_f32_scratch : rx_f32) : tx_f32;
                exec_gpu_segment([&]() {
                    unpack_gathers([&](SpRows part, CollectiveSlice src) {
                        src.gather = src.routed;
                        const auto* input = reg_down ? sp_gather_rx(size_t(part.count) * routed_row / W, src)
                                                     : r->h_coll_rx + src.staged;
                        const size_t offset = size_t(part.first - mb.first) * H_lat;
                        if (gather_mxfp8) {
                            const uint32_t gate_cols = shard_gate ? E_loc : 0u;
                            const dim3 tgrid((std::max(Hlat_loc, gate_cols) + 255u) / 256u, part.count, W);
                            S16_LAUNCH_KERNEL(
                                s16_transpose_ag16_mxfp8_kernel, tgrid, 256u, 0u, cstream,
                                input, zin_fp + offset, zin_sc + offset / 32u, r->d_router_logits_f32,
                                part.count, Hlat_loc, gate_cols, W);
                        } else if (W > 1u) {
                            const dim3 tgrid((H_lat + 255u) / 256u, part.count, 1u);
                            S16_LAUNCH_KERNEL(
                                s16_transpose_ag16_bf16_kernel, tgrid, 256u, 0u, cstream,
                                reinterpret_cast<const bf16_t*>(input), zin + offset, W, part.count, Hlat_loc);
                        } else {
                            check_launch(rt::memcpy_d2d_async(zin, input, size_t(part.count) * H_lat * sizeof(bf16_t),
                                                              cstream));
                        }
                    });
                    if (!gather_mxfp8) {
                        const uint32_t kb_lat = H_lat >> 5u;
                        const dim3 qgrid((kb_lat + 7u) / 8u, num_rows, 1u);
                        S16_LAUNCH_KERNEL(
                            s16_quantize_bf16_to_mxfp8_rm_kernel, qgrid, 256u, 0u, cstream,
                            zin, zin_fp, zin_sc, num_rows, H_lat);
                    }

                    if (sp) {
                        check_launch(kernels::launch_moe_router_index(
                            topk_ids, topk_weights,
                            r->d_exp_offsets, r->d_exp_rows, r->d_exp_kslots, r->d_exp_rweights,
                            r->d_lpt_active_exps, r->d_num_active_exps, num_rows, TopK_moe,
                            ly.experts, cstream, r->d_moe_work_counters));
                    } else if (fuse_down_and_gate) {
                        check_launch(kernels::launch_moe_router_topk16_from_logits_lpt_csr(
                            r->d_router_logits_f32, ly.d_moe_corr_bias,
                            topk_ids, topk_weights,
                            r->d_exp_offsets, r->d_exp_rows, r->d_exp_kslots, r->d_exp_rweights,
                            r->d_lpt_active_exps, r->d_num_active_exps,
                            num_rows, E, TopK_moe,
                            ly.experts,
                            cfg.routed_scaling_factor, cstream, r->d_moe_work_counters));
                    } else {
                        check_launch(kernels::launch_moe_router_topk16_lpt_csr(
                            h_in, ly.d_moe_gate_w, ly.d_moe_corr_bias,
                            topk_ids, topk_weights,
                            r->d_exp_offsets, r->d_exp_rows, r->d_exp_kslots, r->d_exp_rweights,
                            r->d_lpt_active_exps, r->d_num_active_exps,
                            num_rows, H, E, TopK_moe,
                            ly.experts,
                            cfg.routed_scaling_factor, cstream, r->d_moe_work_counters));
                    }

                    static_assert(uint32_t(kernels::MoeTilePolicy::Auto) == 0u &&
                                  uint32_t(kernels::MoeTilePolicy::Narrow) == 1u &&
                                  uint32_t(kernels::MoeTilePolicy::Wide) == 2u);
                    check_launch(kernels::launch_moe_lpt144_mxfp8_mxfp4_grouped(
                        zin_fp, zin_sc,
                        r->d_exp_offsets, r->d_exp_rows, r->d_exp_kslots, r->d_exp_rweights,
                        r->d_lpt_active_exps, r->d_num_active_exps,
                        ly.d_w13_packed, ly.d_w13_sfatom, nullptr, nullptr,
                        ly.d_w2_packed, ly.d_w2_sfatom, nullptr, nullptr, nullptr,
                        r->d_moe_inter_fp8, r->d_moe_inter_scales,
                        r->d_moe_pair_out, r->d_moe_work_counters,
                        fast_bf16_wire ? nullptr : latent,
                        num_rows, TopK_moe, H_lat, I_exp_loc, cstream,
                        fast_bf16_wire ? reduce_plane(latent_elems, true) : nullptr,
                        topk_ids, ly.experts, static_cast<kernels::MoeTilePolicy>(r->modes.moe_tile_policy), true,
                        r->modes.moe_w13_prefetch, r->modes.moe_w13_tile));
                });

                // Reduce all expert and TP partials before routed_expert_norm.
                zero_pad(H_lat);
                if (!collective_begin(sp_norm ? ForwardOp::ScatterBF16 :
                                      fast_bf16_wire ? ForwardOp::ReduceBF16 : ForwardOp::ReduceF32,
                                      latent_elems)) return false;
                // This second wait orders down after both SiTU and the ready
                // signal. A fused routed up needs its addend before launch.
                if (!r->streams.fork_shared_stream()) return false;
                launch_shared_down();
                if (!collective_end()) return false;
                if (dual) return launch_ok;
            }

            if (!dual || phase == Phase::Norm) {
                exec_gpu_segment([&]() {
                    if (sp_norm) {
                        // Send each TP rank only its block-aligned shard. Every row
                        // includes the padded scale stride expected by dense GEMM.
                        S16_LAUNCH_KERNEL(s16_moe_rmsnorm3584_to_local_slice_kernel<bf16_t>,
                            local_rows, 256u, 0u, cstream, reduce_plane(latent_elems, false), ly.d_moe_routed_norm,
                            sp_mx ? nullptr : tx_bf16, local_rows, H_lat, 0u, H_lat, cfg.rms_norm_eps,
                            sp_mx ? reinterpret_cast<fp8_e4m3_t*>(tx) : nullptr,
                            nullptr, sp_mx ? Hlat_loc : 0u);
                    } else if (record_layer_probes) {
                        check_launch(kernels::launch_moe_post_combine_rmsnorm3584(
                            rx_f32, ly.d_moe_routed_norm, znorm,
                            num_rows, H_lat, cfg.rms_norm_eps, cstream));
                    } else if (fast_bf16_wire) {
                        S16_LAUNCH_KERNEL(s16_moe_rmsnorm3584_to_local_slice_kernel<bf16_t>,
                            num_rows, 256u, 0u, cstream, reduce_plane(latent_elems, false), ly.d_moe_routed_norm,
                            norm_mx ? nullptr : r->d_znorm_slice, num_rows, H_lat, Hlat_off, Hlat_loc,
                            cfg.rms_norm_eps, norm_mx ? r->d_dense_act_fp8 : nullptr,
                            norm_mx ? r->d_dense_act_sc : nullptr, 0u);
                    } else {
                        S16_LAUNCH_KERNEL(s16_moe_rmsnorm3584_to_local_slice_kernel<float>,
                            num_rows, 256u, 0u, cstream, rx_f32, ly.d_moe_routed_norm,
                            norm_mx ? nullptr : r->d_znorm_slice, num_rows, H_lat, Hlat_off, Hlat_loc,
                            cfg.rms_norm_eps, norm_mx ? r->d_dense_act_fp8 : nullptr,
                            norm_mx ? r->d_dense_act_sc : nullptr, 0u);
                    }
                });
                if (sp_norm && !handoff(sp_mx ? ForwardOp::SpAllToAll : ForwardOp::PairGather, norm_bytes))
                    return false;
                if (dual) return launch_ok;
            }

            /* `TP_COL` `routed_expert_up_proj` + join `shared_stream` + single fused `M * H` `AR16`! */
            const size_t mh_elems = static_cast<size_t>(num_rows) * H;
            float* routed = fast_bf16_wire ? r->d_proj_f32_scratch : tx_f32;
#ifdef S16_DIRECT
            // Direct orders the shared projection before the acknowledgement
            // wait on the same queue. Its FP32 result is live at this point.
            const bool fuse_add = fast_bf16_wire && (full_ffn || (use_mx && ly.mx_moe_routed_up));
#else
            const bool fuse_add = fast_bf16_wire && full_ffn;
#endif
            if (fuse_add && !r->streams.join_shared_stream()) return false;
            exec_gpu_segment([&]() {
                if (sp_mx) {
                    S16_LAUNCH_KERNEL(s16_sp_unpack_latent_kernel, num_rows, 32u, 0u, cstream,
                        sp_gather_rx(norm_bytes), Hlat_loc,
                        r->d_dense_act_fp8, r->d_dense_act_sc);
                } else if (sp_norm || record_layer_probes) {
                    const dim3 sl_grid((Hlat_loc + 255u) / 256u, num_rows, 1u);
                    S16_LAUNCH_KERNEL(
                        s16_slice_bf16_cols_kernel, sl_grid, 256u, 0u, cstream,
                        sp_norm ? rx_bf16 : znorm, r->d_znorm_slice, num_rows, H_lat, Hlat_off, Hlat_loc);
                }

                if (fuse_add) {
                    project_sublayer(r->d_znorm_slice, ly.d_moe_routed_up, ly.mx_moe_routed_up,
                                     Hlat_loc, norm_mx, shared_out);
                } else {
                    gemm_out(r->d_znorm_slice, ly.d_moe_routed_up, ly.mx_moe_routed_up,
                             routed, num_rows, H, Hlat_loc, cstream, norm_mx);
                }
            });
            if (!fuse_add && !r->streams.join_shared_stream()) return false;
            if (!fuse_add) exec_gpu_segment([&]() {
                if (fast_bf16_wire) {
                    const uint32_t blocks = s16_vec4_blocks(mh_elems);
                    S16_LAUNCH_KERNEL(s16_sum_ffn_partials_to_bf16_kernel, blocks, 256u, 0u, cstream,
                                      routed, shared_out, reduce_plane(sublayer_size, true), mh_elems);
                } else {
                    const uint32_t blocks = static_cast<uint32_t>((mh_elems + 255u) / 256u);
                    S16_LAUNCH_KERNEL(s16_sum_ffn_partials_kernel, blocks, 256u, 0u, cstream,
                                      routed, shared_out, mh_elems);
                }
            });

            if (!reduce_sublayer()) return false;
        }

        if (full_ffn) {
            hybrid_ffn_out = sublayer_out;
            // Without a registered plane or projection strips the full
            // result aliases staged RX. Gather(A) may overwrite B's rows
            // while the GPU still reads them. Save them before publishing A.
            if (sublayer_out == rx_bf16) {
                hybrid_ffn_out = reinterpret_cast<bf16_t*>(r->d_proj_f32_scratch);
                check_launch(rt::memcpy_d2d_async(hybrid_ffn_out, sublayer_out,
                    size_t(local_rows) * H * sizeof(bf16_t), cstream));
            }
        }
        if (split_rows) return launch_ok && cudaGetLastError() == cudaSuccess;
        ffn_us += std::chrono::duration<double, std::micro>(std::chrono::steady_clock::now() - t_ffn).count();
        if (record_layer_probes) {
            if (!record_bf16_probe(sublayer_out, static_cast<size_t>(num_rows) * H, out_result.probe_ffn_out[l])) return false;
        }
    }

    /* 3. Final Output AttnResidual + `model.norm` + Final DSpark Tap + Vocab-Sharded `lm_head` */
    const int32_t final_tap  = cfg.dspark_tap_index(cfg.num_hidden_layers - 1u);
    const uint32_t final_nvb = nvb;

    auto* final_prefix = final_tap >= 0 ? taps + static_cast<size_t>(final_tap) * this->num_rows * H
                                        : nullptr;
    if (sp) {
        const uint32_t n = out_result.prefill_sample && (!dual || row_offset) ? static_cast<uint32_t>(kda_spans.size()) : 0u;
        const size_t bytes = size_t(std::min(local_rows, n)) * H * sizeof(bf16_t);
        if (bytes > coll_half_bytes / W) return false;
        if (bytes || final_prefix) {
            // No rank may publish stale padding or another rank's tails.
            if (bytes) check_launch(cudaMemsetAsync(tx_bf16, 0, bytes, cstream));
            if (valid_rows) check_launch(kernels::launch_attn_res_fused_aggregate(
                sublayer_out, running, bank, final_nvb, false,
                r->d_out_res_norm, r->d_out_res_proj, r->d_final_norm,
                nullptr, tx_bf16, nullptr, nullptr, nullptr,
                valid_rows, H, NB, cfg.rms_norm_eps, false, cstream,
                final_prefix, spans, n, row_base));
        }
        if (bytes) {
            if (!collective(ForwardOp::PairGather, bytes)) return false;
            const dim3 grid((H / 8u + 255u) / 256u, n);
            S16_LAUNCH_KERNEL(s16_sp_unpack_final_kernel, grid, 256u, 0u, cstream,
                rx_bf16, spans, num_rows, local_rows, n, H, r->d_x_embed);
        }
    }
    if (dual && !row_offset) return launch_ok && cudaGetLastError() == cudaSuccess;
    exec_gpu_segment([&]() {
        if (!sp) check_launch(kernels::launch_attn_res_fused_aggregate(
            sublayer_out, running, bank,
            final_nvb, false,
            r->d_out_res_norm, r->d_out_res_proj, r->d_final_norm,
            nullptr, r->d_h_final, nullptr, nullptr, nullptr,
            num_rows, H, NB, cfg.rms_norm_eps, false, cstream, final_prefix));

        if (!sp && cfg.has_dspark && cfg.dspark_num_taps > 0u) {
            const dim3 dt_grid((static_cast<uint32_t>(tap_dim) + 255u) / 256u, num_rows, 1u);
            S16_LAUNCH_KERNEL(
                s16_transpose_dspark_taps_kernel, dt_grid, 256u, 0u, cstream,
                r->d_dspark_planar, r->d_dspark_row_major,
                cfg.dspark_num_taps, num_rows, H);
        }

        // Compact one tail row per slot into the now unused embedding
        // space. A sharded first-token draw reuses the tree verifier.
        const bool tail = is_contiguous_prefill && !record_layer_probes;
        const uint32_t n = static_cast<uint32_t>(kda_spans.size());
        if (is_contiguous_prefill) {
            const bool head = !sp && tail && out_result.prefill_sample;
            const dim3 grid(head ? (H + 255u) / 256u : 1u, n);
            S16_LAUNCH_KERNEL(s16_prefill_tail_kernel, grid, 256u, 0u, cstream,
                r->d_h_final, spans, row_meta,
                head ? r->d_x_embed : nullptr, r->d_slot_seq_lens, H);
        }
        if (!tail || out_result.prefill_sample) {
            gemm_out(tail ? r->d_x_embed : r->d_h_final, r->d_lm_head_shard, r->mx_target_head,
                     r->d_local_logits, tail ? n : num_rows, V_loc, H, cstream);
        }
        if (!record_layer_probes) return;
        check_launch(kernels::launch_certified_lmhead_2stage(
            r->d_h_final, r->d_lm_head_shard,
            r->d_cert_wt_packed, r->d_cert_wt_scales_rm,
            r->d_cert_tilde_l2, r->d_cert_resid_l2,
            r->d_cert_ub_scratch, r->d_cert_survivors,
            r->d_cert_surv_counts, r->d_cert_thresholds,
            r->d_cert_best_ids, r->d_cert_best_scores,
            num_rows, V_loc, H, V_off, cstream));
    });

    return launch_ok && cudaGetLastError() == cudaSuccess;
}

bool ForwardPass::capture_whole_pass_graph(WholePassGraph& graph) {
    if (kernels::launch_kda_delta_log_tree_verify(
        nullptr, nullptr, nullptr, nullptr, nullptr, nullptr, nullptr, nullptr,
        nullptr, nullptr, nullptr, nullptr, 0u, S16_DSPARK_MAX_TREE_NODES,
        cfg.kda_num_heads / std::max(1u, W), cfg.kda_head_dim, cstream, nullptr, nullptr,
        S16_DSPARK_MAX_TREE_NODES, r->modes.kda_ancestor_masks) != cudaSuccess) return false;

    graph.steps.reserve(kDoorbellStride);
    return capture_graph(graph, [&] { return enqueue_layers(); });
}

template <class Enqueue>
bool CollectivePass::capture_graph(WholePassGraph& graph, Enqueue&& enqueue) {
    const auto graph_floor = runtime_graph_uma_floor(r->uma_floor);
    graph_uma_limited = !cuda_runtime::verify_uma_allocation_headroom(16ULL << 20, graph_floor);
    if (graph_uma_limited) return false;
    if (cudaStreamBeginCapture(cstream, cudaStreamCaptureModeThreadLocal) != cudaSuccess) return false;
    recording = &graph;
    bool ok = enqueue();
    recording = nullptr;
    if (ok) {
#ifdef S16_DIRECT
        auto* db = r->d_doorbell;
        ok = direct::signal(cstream, &db->gpu_ready_seq, &db->run_base_seq,
                            static_cast<uint32_t>(graph.steps.size()) + 1u) == cudaSuccess;
#else
        S16_LAUNCH_KERNEL(s16_gpu_doorbell_signal_only_kernel, 1u, 1u, 0u, cstream,
                          r->d_doorbell, static_cast<uint32_t>(graph.steps.size()) + 1u);
        ok = cudaGetLastError() == cudaSuccess;
#endif
    }
    // Always end an attempted capture, including a failed launch or fork.
    cudaGraph_t captured = nullptr;
    const cudaError_t status = cudaStreamEndCapture(cstream, &captured);
#ifdef S16_DIRECT
    constexpr auto flags = direct::graphWholePass;
    // Charge the actual rounded QMD and pushbuffer spans before instantiation.
    if (ok && status == cudaSuccess && captured) {
        const size_t bytes = direct::graph_pinned_bytes(captured);
        // Segments are the fallback path. Drop them first under pressure.
        if (r->streams.segment_bytes() && r->graph_bytes() + bytes > kPinnedGraphLimit)
            r->streams.invalidate_all_graphs();
        ok = reserve_graph_bytes(bytes + r->streams.segment_bytes(), r->whole_graphs, r->dspark_whole_graphs,
                                 r->dspark_markov_graphs, r->dspark_markov_chain_graphs) &&
             cuda_runtime::verify_uma_allocation_headroom(bytes, graph_floor);
        if (ok) graph.pinned_bytes = bytes;
    }
#else
    constexpr auto flags = 0ULL;
#endif
    ok = ok && status == cudaSuccess && captured &&
         cudaGraphInstantiate(&graph.exec, captured, flags) == cudaSuccess;
    if (captured) (void)cudaGraphDestroy(captured);
#ifdef __CUDACC__
    // Upload once, before any doorbell can run. With a large graph, a lazy
    // first launch can block in the driver while the GPU waits for this CPU.
    if (ok) ok = cudaGraphUpload(graph.exec, cstream) == cudaSuccess &&
                 rt::stream_sync(cstream) == cudaSuccess;
#endif
    if (!ok) graph.pinned_bytes = 0u;
    if (!ok && graph.exec) {
        (void)cudaGraphExecDestroy(graph.exec);
        graph.exec = nullptr;
    }
    return ok;
}

void DoorbellRun::begin(uint64_t base) {
    // Graphs reserve a stride, while eager signals use the fabric sequence.
    // On a backwards jump the last signal has already been consumed. Rebase
    // both words so a stale signal or acknowledgement cannot satisfy a wait.
    if (base == 0u || __atomic_load_n(&db->gpu_ready_seq, __ATOMIC_ACQUIRE) > base) {
        __atomic_store_n(&db->gpu_ready_seq, base, __ATOMIC_RELAXED);
        __atomic_store_n(&db->cpu_done_seq, base, __ATOMIC_RELAXED);
    }
    __atomic_store_n(&db->abort_flag, 0u, __ATOMIC_RELAXED);
    __atomic_store_n(&db->run_base_seq, base, __ATOMIC_RELEASE);
    __atomic_thread_fence(__ATOMIC_RELEASE);
    target = base;
    active = true;
}

bool DoorbellRun::signal_eager(uint64_t seq) {
    begin(static_cast<uint32_t>(seq) == UINT32_MAX ? 0u : static_cast<uint32_t>(seq));
    return signal_offset(1u);
}

bool DoorbellRun::signal_offset(uint32_t offset) {
#ifdef S16_DIRECT
    return direct::signal(cstream, &db->gpu_ready_seq, &db->run_base_seq, offset) == cudaSuccess;
#else
    S16_LAUNCH_KERNEL(s16_gpu_doorbell_signal_only_kernel, 1u, 1u, 0u, cstream, db, offset);
    return cudaGetLastError() == cudaSuccess;
#endif
}

bool DoorbellRun::launch_graph(const WholePassGraph& graph) {
    // Reserve a fresh sequence range for all the signals in this replay.
    const uint64_t base = db->run_base_seq + kDoorbellStride;
    begin(base > UINT32_MAX - kDoorbellStride ? 0u : base);
#ifdef S16_DIRECT
    presubmitted = direct::graph_presubmitted(graph.exec);
#endif
    return cudaGraphLaunch(graph.exec, cstream) == cudaSuccess;
}

bool DoorbellRun::abort_and_drain() {
    if (!active) return true;
    // Release reference-backend waits and prevent workspace reuse on failure.
    __atomic_store_n(&db->abort_flag, 1u, __ATOMIC_RELEASE);
    active = false;
#ifdef S16_DIRECT
    // A failed collective must leave its acquire blocked. Stepped graphs
    // retire the published prefix, presubmitted graphs stop the channel.
    if (direct::abort_segments(&db->cpu_done_seq) != cudaSuccess) return false;
#else
    __atomic_store_n(&db->cpu_done_seq, UINT64_MAX, __ATOMIC_RELEASE);
#endif
    if (rt::stream_sync(cstream) != cudaSuccess) return false;
    *db = GpuCpuDoorbell{};
    return true;
}

DoorbellRun::~DoorbellRun() {
    (void)abort_and_drain();
}

bool DoorbellRun::wait_ready() {
    ++target;
#if defined(__CUDACC__) || defined(S16_DIRECT)
    uint32_t spins = 0u;
#endif
    while (__atomic_load_n(&db->gpu_ready_seq, __ATOMIC_ACQUIRE) < target) {
#if defined(__aarch64__)
        asm volatile("yield" ::: "memory");
#endif
#if defined(__CUDACC__) || defined(S16_DIRECT)
        // Surface asynchronous device faults without a driver call on
        // the normal short wait. A completed stream must have signalled.
        if ((++spins & 0xffffu) == 0u) {
            const cudaError_t status = cudaStreamQuery(cstream);
            if (status != cudaErrorNotReady) {
                return status == cudaSuccess &&
                       __atomic_load_n(&db->gpu_ready_seq, __ATOMIC_ACQUIRE) >= target;
            }
        }
#endif
    }
    return true;
}

bool CollectivePass::run_doorbell(const WholePassGraph& graph) {
    if (!doorbell.launch_graph(graph)) return false;
    if (r->profile) {
        return boundary.measure(doorbell, graph.steps,
            [&](const ForwardCollective& step) { return run_collective(step); },
            [&](const ForwardCollective& step, double us) {
                if (step.stage == ForwardStage::Kda) kda_us += us;
                if (step.stage == ForwardStage::Kda || step.stage == ForwardStage::Mla) attn_us += us;
                if (step.stage == ForwardStage::Ffn) ffn_us += us;
            });
    }
    for (const auto& step : graph.steps) {
        if (!doorbell.wait_ready() || !run_collective(step) || !doorbell.acknowledge()) return false;
    }
    return doorbell.finish();
}

const WholePassGraph* ForwardPass::cached_whole_pass_graph() {
    const uint32_t spans = static_cast<uint32_t>(kda_spans.size());
    const uint32_t vis = has_any_long_dsa ? max_possible_vis : 0u;
    // Exact shapes avoid padded rows modifying KV or recurrent state.
    // The optional full-logit gather happens after graph replay.
    const WholePassKey key{num_rows, spans, is_contiguous_prefill ? 0u : span_bucket(max_slot_span), vis, is_contiguous_prefill,
                           is_contiguous_prefill && out_result.prefill_sample, sequence_parallel(), use_mla_replica};
    auto& cache = r->whole_graphs;
    auto it = cache.find(key);
    // A balanced eight-slot batch also fits the prewarmed ragged tile.
    // Only the KDA scratch capacity changes. Counts are read on replay.
    if (it == cache.end() && spans == 8u && key.span_capacity == 4u) {
        auto ragged = key;
        ragged.span_capacity = 8u;
        it = cache.find(ragged);
    }
    if (it != cache.end()) {
        if (it->second.exec) {
            it->second.last_use = ++r->whole_graph_clock;
            return &it->second;
        }
        cache.erase(it);
    }

    if (cache.size() >= kMaxCachedWholeGraphs) {
        // Row order is unrelated to recency. A large batch followed by
        // alternating small trees would otherwise evict its own last shape.
        r->evict_target_graph();
    }
    return lookup_or_capture(cache, key, r->whole_graph_clock, [&](WholePassGraph& graph) {
        const bool ok = capture_whole_pass_graph(graph);
        if (graph_uma_limited) return false;
        const cudaError_t err = ok ? cudaSuccess : cudaGetLastError();
        if (!ok || r->profile) {
            std::fprintf(stderr, "[whole_graph] rank=%u M=%u spans=%u vis=%u %s steps=%zu err=%d replica=%d pinned=%zu\n",
                         R, num_rows, spans, vis, ok ? "CAPTURED" : "CAPTURE_FAILED",
                         graph.steps.size(), static_cast<int>(err), int(use_mla_replica), graph.pinned_bytes);
        }
        // A failed capture has issued no wire operations. Retry eagerly now
        // and let a future step attempt a fresh capture for this key.
        launch_ok = true;
        attn_us = ffn_us = kda_us = 0.0;
        return ok;
    });
}

bool prewarm_whole_pass_graphs(GpuRunnerHandle* r) {
    // DSA scratch is already reserved. Allow room for graph executables.
    if (!cuda_runtime::verify_uma_allocation_headroom(128ULL << 20, r->uma_floor)) return true;

    // Bypass prepare() to leave host verify history and slot cursors untouched.
    std::array<WireRowMeta, std::max(kPrewarmWidths.back(), kPrewarmLongWidths.back())> rows{};
    const auto stream = r->streams.compute_stream();

    uint64_t unused_seq = 0u;
    engine::StepForwardResult unused_result{};
    // Leave room for demand-captured ragged trees.
    constexpr uint32_t long_stride = 16384u;
    static_assert(kPrewarmLongWidths.back() * long_stride <= kDsaScratchFloats);
    for (const uint32_t vis : {0u, long_stride}) {
        if (vis && (!r->cfg.dsa_index_topk || vis <= r->cfg.dsa_index_topk || vis > r->cfg.max_position_embeddings ||
                    vis > static_cast<size_t>(r->max_kv_pages) * kKvPageTokens)) continue;
        const std::span<const uint32_t> widths = vis ? std::span<const uint32_t>(kPrewarmLongWidths)
                                                      : std::span<const uint32_t>(kPrewarmWidths);
        for (const uint32_t m : widths) {
            const auto spans = prewarm_spans(m, r->init_cfg.max_slots, r->init_cfg.max_tree_nodes);
            if (!spans || m > r->delta_pool_rows) continue;
            if (r->graph_bytes() + (8ULL << 20) > kPinnedGraphLimit ||
                !cuda_runtime::verify_uma_allocation_headroom(32ULL << 20, r->uma_floor)) break;
            ForwardPass pass{{r, unused_seq}, rows.data(), m, false, false, false, false, unused_result};
            pass.is_contiguous_prefill = false;
            pass.use_mla_replica = r->mla_replica_tokens && vis <= r->mla_replica_tokens;
            // Reserve a full proposal for the first slot so the same graph
            // admits asymmetric trees. Distribute the remaining roots evenly.
            pass.max_slot_span = spans == 1u ? m : std::min(8u, r->init_cfg.max_tree_nodes);
            for (uint32_t slot = 0, first = 0; slot < spans; ++slot) {
                const uint32_t n = slot ? (m - first) / (spans - slot) : pass.max_slot_span;
                pass.kda_spans.push_back({slot, first, n});
                for (uint32_t i = 0; i < n; ++i)
                    rows[first + i] = {static_cast<int32_t>(slot), static_cast<int32_t>(i), 0,
                                       i ? static_cast<int32_t>(first + i - 1u) : -1};
                first += n;
            }
            if (rt::memcpy_h2d_async(r->d_row_meta, rows.data(), m * sizeof(WireRowMeta), stream) != cudaSuccess ||
                rt::memcpy_h2d_async(r->d_kda_spans, pass.kda_spans.data(),
                                     spans * sizeof(kernels::KdaVerifySpan), stream) != cudaSuccess ||
                rt::stream_sync(stream) != cudaSuccess) return false;
            pass.has_any_long_dsa = vis != 0u;
            pass.max_possible_vis = vis;
            pass.score_tile_rows = m;
            // Capture, instantiate and upload only. Never launch or service a doorbell.
            (void)pass.cached_whole_pass_graph();
        }
    }
    return cudaMemsetAsync(r->d_row_meta, 0, sizeof(rows), stream) == cudaSuccess &&
           cudaMemsetAsync(r->d_kda_spans, 0, 8u * sizeof(kernels::KdaVerifySpan), stream) == cudaSuccess &&
           rt::stream_sync(stream) == cudaSuccess;
}

bool ForwardPass::run() {
    const uint64_t seq_start = inout_rdma_seq;
    const auto t_fwd_start = std::chrono::steady_clock::now();
    if (!prepare()) return false;
    eager_doorbell = r->use_whole_graph && r->fabric != nullptr && W > 1u;

    // Exact prefill shapes rarely repeat. Avoid one-shot instantiation
    // and reserve graph cache space for decode and tree verification.
    const bool graph_eligible = r->use_cuda_graphs && !is_contiguous_prefill && num_rows <= 256u &&
        !record_layer_probes && !any_visual;
    const WholePassGraph* whole = (graph_eligible && r->use_whole_graph && owner_cache)
        ? cached_whole_pass_graph() : nullptr;
    if (whole) {
        if (!run_doorbell(*whole)) return false;
    } else {
        // Segment keys omit the extra DSA projections used for long contexts.
        seg_graph_active = graph_eligible && !use_mla_replica &&
                           !has_any_long_dsa && single_slot_batch && first_slot == 0 &&
                           sm121::graph_bucket_index(num_rows) >= 0;
        if (!enqueue_layers()) {
            (void)rt::stream_sync(sstream);
            return false;
        }
    }

    if (is_contiguous_prefill) {
        if (r->mla_replica_tokens) {
            for (uint32_t i = 0; i < num_rows; ++i) {
                const auto& pt = r->host_slot_page_tables[rows[i].slot];
                const uint32_t pos = rows[i].pos;
                if (pos / kKvPageTokens >= pt.size()) return false;
                r->mla_replica.write(pt[pos / kKvPageTokens], pos);
            }
        }
        for (const auto& s : out_result.prefill_spans)
            r->host_slot_seq_lens[s.slot] = static_cast<uint32_t>(rows[s.first + s.count - 1u].pos + 1);
    }
    if (is_contiguous_prefill && r->d_dspark_rings) {
        // Across all slots, project every useful tap exactly once. Stop at
        // checkpoints before later rows can overwrite the circular prefix.
        const uint32_t f_local = cfg.dspark_fusion_in_dim() / W;
        std::vector<kernels::DsparkRow> packed;
        packed.reserve(num_rows);
        std::array<uint32_t, 5> offsets{};
        for (uint32_t j = 0; j <= 3u; ++j) {
            for (const auto& s : out_result.prefill_spans) {
                const uint32_t begin = j ? s.snap_rows[j - 1u] : 0u;
                if (j && !begin) continue;
                const uint32_t end = j < 3u && s.snap_rows[j] ? s.snap_rows[j] : s.count;
                const uint32_t start = end - std::min(end - begin, cfg.dspark_sliding_window);
                for (uint32_t i = start; i < end; ++i) {
                    const uint32_t row = s.first + i;
                    uint32_t source = row;
                    if (split_rows) {
                        // The final all-to-all receives [A_rank, B_rank] from
                        // each peer. FC still consumes rows in prompt order.
                        const uint32_t first = row < split_rows ? 0u : split_rows;
                        const uint32_t count = first ? num_rows - first : split_rows;
                        source = sp_rows(first, count, R).packet_row(row, (num_rows + 15u) / 16u);
                    }
                    packed.push_back({s.slot, static_cast<uint32_t>(rows[row].pos), source, 0u});
                }
            }
            offsets[j + 1u] = static_cast<uint32_t>(packed.size());
        }
        if (rt::memcpy_h2d_async(r->d_dspark_rows, packed.data(),
                packed.size() * sizeof(kernels::DsparkRow), cstream) != cudaSuccess) return false;
        const uint32_t batch = static_cast<uint32_t>(packed.size());
        const bool sp = sequence_parallel();
        if (sp) {
            const uint32_t local = (num_rows + W - 1u) / W;
            const uint32_t valid = split_rows / 16u + sp_rows(split_rows, num_rows - split_rows, R).valid;
            const size_t bytes = size_t(local) * f_local * sizeof(bf16_t);
            if (bytes > r->coll_half_bytes / W || (f_local & 7u) || size_t(f_local) * W != tap_dim)
                return false;
            const dim3 grid((f_local / 8u + 255u) / 256u, local, W);
            S16_LAUNCH_KERNEL(s16_sp_pack_taps_kernel, grid, 256u, 0u, cstream,
                              r->d_dspark_planar, tx_bf16, num_rows, local, valid, H, f_local);
            if (cudaGetLastError() != cudaSuccess || !collective(ForwardOp::AllToAll, bytes))
                return false;
        }
        const dim3 slice_grid((f_local + 255u) / 256u, batch);
        S16_LAUNCH_KERNEL(s16_prefill_pack_taps_kernel, slice_grid, 256u, 0u, cstream,
                          sp ? rx_bf16 : r->d_dspark_row_major, r->d_dspark_rows, r->d_dspark_planar,
                          sp ? f_local : cfg.dspark_fusion_in_dim(), sp ? 0u : R * f_local, f_local);
        if (!dspark_gemm(r->d_dspark_planar, r->dspark.d_fc, {},
                         tx_f32, batch, H, f_local, cstream) ||
            !collective(ForwardOp::ReduceF32, static_cast<size_t>(batch) * H)) return false;
        for (uint32_t j = 0; j <= 3u; ++j) {
            const uint32_t count = offsets[j + 1u] - offsets[j];
            if (!count) break;
            if (!cache_dspark_target_rows(r, rx_f32 + static_cast<size_t>(offsets[j]) * H,
                    0u, 0u, count, r->d_dspark_rows + offsets[j])) return false;
            for (const auto& s : out_result.prefill_spans) {
                r->dspark_pending_rows[s.slot] = 0u;
                if (j == 3u || !s.snap_rows[j]) continue;
                const size_t n = r->dspark_slot_elems();
                const uint32_t id = s.snap_ids[j];
                r->dspark_snapshot_valid_from[id] = r->dspark_valid_from[s.slot];
                if (rt::memcpy_d2d_async(r->d_dspark_rings + n * (max_slots + id),
                        r->d_dspark_rings + n * s.slot, n * sizeof(bf16_t), cstream) != cudaSuccess)
                    return false;
            }
        }
    }

    // The GPU drafter consumes the resident prefix ring. Only diagnostic
    // probes need all hidden taps copied back to the CPU.
    out_result.dspark_last_row_taps.clear();
    out_result.dspark_row_taps.clear();
    if (record_layer_probes && cfg.has_dspark && tap_dim > 0u) {
        out_result.dspark_row_taps.resize(static_cast<size_t>(num_rows) * tap_dim);
        if (rt::memcpy_d2h_async(
            out_result.dspark_row_taps.data(), r->d_dspark_row_major,
            out_result.dspark_row_taps.size() * sizeof(bf16_t), cstream) != cudaSuccess) return false;
    }
    if (rt::stream_sync(cstream) != cudaSuccess) return false;
    if (!out_result.dspark_row_taps.empty()) {
        out_result.dspark_last_row_taps.assign(
            out_result.dspark_row_taps.end() - tap_dim, out_result.dspark_row_taps.end());
    }

    out_result.certified_argmax_ids.clear();
    out_result.certified_total_rows = out_result.certified_pruned_rows = 0;
    if (record_layer_probes) {
        struct alignas(8) LocalArgmaxPkt {
            int32_t best_id;
            float   best_logit;
        };
        std::vector<int32_t> h_best_ids(num_rows, 0);
        std::vector<float>   h_best_scores(num_rows, 0.0f);
        std::vector<uint32_t> h_surv_cnts(num_rows, 0u);

        const bool copied =
            rt::memcpy_d2h_async(h_best_ids.data(), r->d_cert_best_ids, num_rows * sizeof(int32_t), cstream) == cudaSuccess &&
            rt::memcpy_d2h_async(h_best_scores.data(), r->d_cert_best_scores, num_rows * sizeof(float), cstream) == cudaSuccess &&
            rt::memcpy_d2h_async(h_surv_cnts.data(), r->d_cert_surv_counts, num_rows * sizeof(uint32_t), cstream) == cudaSuccess;
        if (rt::stream_sync(cstream) != cudaSuccess || !copied) return false;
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
        if (!collective(ForwardOp::PairGather, num_rows * sizeof(LocalArgmaxPkt))) return false;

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

    }

    /* Full-vocab AllGather ONLY when `need_full_logits` is requested (e.g. probes or prefill tail) */
    if (need_full_logits) {
        const bool tail_only_prefill = is_contiguous_prefill && !record_layer_probes;
        const uint32_t g_rows = tail_only_prefill ? static_cast<uint32_t>(kda_spans.size()) : num_rows;
        const float* d_src_logits = r->d_local_logits;

        // A wide grammar fallback can exceed the normal eight-row gather
        // workspace. Tile the transfer without changing the output row order.
        const size_t cap = r->full_logits_tile_rows;
        if (cap < kMinLogitTileRows || cap * V * sizeof(float) > r->coll_half_bytes) return false;
        out_result.full_logits_f32.resize(static_cast<size_t>(g_rows) * V);
        for (size_t row = 0; row < g_rows; row += cap) {
            const size_t n = std::min<size_t>(cap, g_rows - row);
            if (rt::memcpy_d2d_async(tx_f32, d_src_logits + row * V_loc,
                                     n * V_loc * sizeof(float), cstream) != cudaSuccess) return false;
            if (!collective(ForwardOp::PairGather, n * V_loc * sizeof(float))) return false;
            if (W == 1u && rt::stream_sync(cstream) != cudaSuccess) return false;
            for (size_t j = 0; j < n; ++j) {
                for (size_t rank = 0; rank < W; ++rank) {
                    std::memcpy(out_result.full_logits_f32.data() + (row + j) * V + rank * V_loc,
                                rx_f32 + (rank * n + j) * V_loc, V_loc * sizeof(float));
                }
            }
        }
        if (tail_only_prefill) {
            for (uint32_t i = 0; i < g_rows; ++i) {
                const auto begin = out_result.full_logits_f32.begin() + static_cast<size_t>(i) * V;
                out_result.certified_argmax_ids.push_back(static_cast<int32_t>(
                    std::max_element(begin, begin + V) - begin));
            }
        }
    } else {
        out_result.full_logits_f32.clear();
    }

    r->last_forward_rows = is_contiguous_prefill && !record_layer_probes
        ? static_cast<uint32_t>(kda_spans.size()) : num_rows;
    const auto t_fwd_end = std::chrono::steady_clock::now();
    const double tot_us  = std::chrono::duration<double, std::micro>(t_fwd_end - t_fwd_start).count();
    if (r->profile) {
        // Sample the first occurrence of each decode batch size as well
        // as periodic steps. No request identifiers or token contents.
        static thread_local unsigned steps = 0;
        static thread_local bool seen[2049]{};
        const bool first = num_rows < 2049 && !seen[num_rows];
        if (!is_contiguous_prefill && first) seen[num_rows] = true;
        if (is_contiguous_prefill || ++steps <= 20 || first || steps % 128 == 0) {
            std::fprintf(stderr, "[forward] M=%u prefill=%d whole=%d calls=%llu total_us=%.0f kda_us=%.0f mla_us=%.0f ffn_us=%.0f other_us=%.0f fabric_us=%.0f "
                                 "rank=%u seq=%llu gpu_wait_us=%.1f coll_us=%.1f ack_us=%.1f finish_us=%.1f split_rows=%u replica=%d dual_mb=%u\n",
                         num_rows, int(is_contiguous_prefill), int(whole != nullptr), static_cast<unsigned long long>(inout_rdma_seq - seq_start),
                         tot_us, kda_us, attn_us-kda_us, ffn_us, tot_us-attn_us-ffn_us, rdma_us_accum,
                         R, static_cast<unsigned long long>(seq_start), boundary.gpu_wait_us, boundary.coll_us,
                         boundary.ack_us, boundary.finish_us, split_rows, int(use_mla_replica),
                         split_rows ? static_cast<unsigned>(r->prefill_dual) : 0u);
            if (is_contiguous_prefill && has_any_long_dsa)
                std::fprintf(stderr, "[long_prefill] rank=%u M=%u stride=%u score_rows=%u reclaimed=%d "
                             "dsa_pack_score_topk_us=%.1f dsa_index_exchange_us=%.1f mla_packets=%zu "
                             "mla_broadcast_bytes=%zu unique_key_bound=%zu mla_broadcast_us=%.1f "
                             "mla_owner_us=%.1f mla_replica_us=%.1f\n",
                             R, num_rows, max_possible_vis, score_tile_rows, int(reclaimed_scores),
                             timing.score_us, timing.index_us, timing.packets, timing.broadcast_bytes,
                             timing.unique_bound, timing.broadcast_us, timing.owner_us, timing.replica_us);
            auto elapsed = [&](ForwardOp op) { return fabric_us[static_cast<size_t>(op)]; };
            std::fprintf(stderr, "[fabric] M=%u ar_us=%.0f rs_us=%.0f pair_us=%.0f gather_us=%.0f scatter_us=%.0f bcast_us=%.0f rank=%u seq=%llu\n",
                         num_rows, elapsed(ForwardOp::ReduceF32) + elapsed(ForwardOp::ReduceBF16) +
                         elapsed(ForwardOp::ReduceToBF16), elapsed(ForwardOp::ScatterBF16),
                         elapsed(ForwardOp::PairGather) + elapsed(ForwardOp::SpGather) + elapsed(ForwardOp::RoutedGather) +
                         elapsed(ForwardOp::SpAllToAll) + elapsed(ForwardOp::AllToAll),
                         elapsed(ForwardOp::OwnerGather), elapsed(ForwardOp::OwnerScatter),
                         elapsed(ForwardOp::OwnerBroadcast), R, static_cast<unsigned long long>(seq_start));
        }
    }
    r->last_rdma_coll_us   = static_cast<float>(rdma_us_accum);
    r->last_gpu_compute_us = static_cast<float>(std::max<double>(0.0, tot_us - rdma_us_accum));
    return true;
}

/* ============================================================================
 * 8. Sharded speculative verification with one set of collectives per tile
 * ============================================================================ */

#include "sharded_verify.hpp"

/* ============================================================================
 * 9. 16-Way Sharded 5-Layer Qwen3-SWA-2048 GPU `DSpark` + `VanillaMarkov(512)`
 * ============================================================================ */

bool vt_run_dspark_draft_gpu(
    GpuRunnerHandle* r,
    uint64_t& inout_rdma_seq,
    const WireDsparkDraft* drafts,
    uint32_t count,
    std::vector<DraftCandidateBranch>* branches)
{
    if (!r || !r->cfg.has_dspark || !r->dspark.loaded || !r->d_dspark_rings ||
        !drafts || !branches || !count || count > r->dspark_pending_rows.size()) return false;
    const uint32_t D = drafts[0].depth;
    bool uniform_depth = true;
    std::array<bool, S16_MAX_SLOTS> seen{};
    std::vector<kernels::DsparkRow> committed, draft_rows;
    draft_rows.reserve(static_cast<size_t>(count) * r->cfg.dspark_block_size);
    for (uint32_t i = 0; i < count; ++i) {
        const auto& d = drafts[i];
        if (d.slot >= r->dspark_pending_rows.size() || seen[d.slot] || d.anchor_pos < 0 ||
            static_cast<uint32_t>(d.anchor_token) >= r->cfg.vocab_size ||
            !d.depth || d.depth > r->cfg.dspark_block_size || d.depth > S16_DSPARK_BLOCK_SIZE) return false;
        if (d.depth != D) uniform_depth = false;
        seen[d.slot] = true;
        const uint32_t anchor = static_cast<uint32_t>(d.anchor_pos);
        const uint32_t pending = r->dspark_pending_rows[d.slot];
        if (pending > anchor || pending > kMaxWireTreeNodes) return false;
        if (d.proposal_offset) {
            // Never read a stale proposal suffix or skip a block. Each replay
            // uses the same graph and a new rows[] array with absolute offsets.
            constexpr uint32_t block = S16_DSPARK_BLOCK_SIZE;
            const auto& prev = r->previous_draft;
            if (count != 1u || pending || d.depth != block || r->cfg.dspark_block_size != block ||
                d.proposal_offset % block || d.proposal_offset >= kDsparkMaxBlocks * block ||
                anchor < d.proposal_offset || anchor - d.proposal_offset != r->host_slot_seq_lens[d.slot] ||
                prev.slot != d.slot || prev.depth != block || prev.proposal_offset + block != d.proposal_offset ||
                static_cast<uint32_t>(prev.anchor_pos) != anchor - block) return false;
        }
        for (uint32_t j = 0; j < pending; ++j) committed.push_back({d.slot, anchor - pending + j, j, i});
        for (uint32_t j = 0; j < d.depth; ++j)
            draft_rows.push_back({d.slot, anchor + j, d.proposal_offset + j, i, r->dspark_valid_from[d.slot]});
    }
    if (cudaSetDevice(r->device_ordinal) != cudaSuccess) return false;

    const S16ModelConfig& cfg = r->cfg;
    const uint32_t W          = r->init_cfg.world_size;
    const uint32_t R          = r->init_cfg.rank;
    const uint32_t H          = cfg.dspark_hidden_size;
    const uint32_t B          = static_cast<uint32_t>(draft_rows.size());
    const uint32_t pending    = static_cast<uint32_t>(committed.size());
    const uint32_t F_loc      = cfg.dspark_fusion_in_dim() / W;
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

    if (H != cfg.hidden_size || !r->ensure_activation_workspace(std::max({B, pending, count + 1u}))) {
        return false;
    }

    CollectivePass pass{r, inout_rdma_seq};
    pass.stage = ForwardStage::Dspark;
    const bool graph_enabled = r->use_cuda_graphs && r->use_whole_graph && r->fabric && W == 16u;
    const bool fast_bf16_wire = W == 16u && r->fabric && cfg.hidden_size >= 4096u;
    pass.eager_doorbell = graph_enabled;
    auto cached_graph = [&](auto& cache, auto key, auto&& enqueue) -> const WholePassGraph* {
        return lookup_or_capture(cache, key, r->whole_graph_clock, [&](WholePassGraph& graph) {
            if (pass.capture_graph(graph, enqueue)) return true;
            if (pass.graph_uma_limited) return false;
            const cudaError_t err = cudaGetLastError();
            std::fprintf(stderr, "[dspark] rank=%u capture failed count=%u B=%u steps=%zu err=%d\n",
                         R, count, B, graph.steps.size(), static_cast<int>(err));
            pass.launch_ok = true;
            return false;
        });
    };
    auto run_cached = [&](auto& cache, auto key, bool eligible, auto&& enqueue) {
        if (!graph_enabled || !eligible) return enqueue();
        const auto* graph = cached_graph(cache, key, enqueue);
        return graph ? pass.run_doorbell(*graph) : enqueue();
    };

    // Keep the seed's RX address stable across different accepted lengths.
    // The pending FC rows share the initial FP32 reduction after the embeddings.
    const size_t fc_offset = static_cast<size_t>(count + 1u) * H;
    const size_t input_elems = fc_offset + static_cast<size_t>(pending) * H;
    if (input_elems * sizeof(float) > r->coll_half_bytes) return false;
    bf16_t* d_hblk = r->d_h_in;
    bf16_t* d_hnorm = r->d_sublayer_out;
    if (pending) {
        if (rt::memcpy_h2d_async(r->d_dspark_rows, committed.data(),
                pending * sizeof(kernels::DsparkRow), cstream) != cudaSuccess) return false;
        const bf16_t* fc_input = r->pending_slice(drafts[0].slot);
        if (count > 1u) {
            const dim3 grid((F_loc + 255u) / 256u, pending);
            S16_LAUNCH_KERNEL(s16_dspark_pack_pending_kernel, grid, 256u, 0u, cstream,
                              r->d_dspark_rows, r->d_dspark_pending, r->d_dspark_planar, F_loc);
            if (cudaGetLastError() != cudaSuccess) return false;
            fc_input = r->d_dspark_planar;
        }
        // A lexical bypass can leave several slots' worth of committed
        // taps. Keep both projections on their decode reduction schedule
        // while sharing one FP32 reduction across all pending rows.
        for (uint32_t first = 0; first < pending; first += 32u) {
            if (!dspark_gemm(fc_input + static_cast<size_t>(first) * F_loc, r->dspark.d_fc, {},
                             pass.tx_f32 + fc_offset + static_cast<size_t>(first) * H,
                             std::min(32u, pending - first), H, F_loc, cstream)) return false;
        }
    }

    // Replay always reads the refreshed descriptors at a stable address.
    if (rt::memcpy_h2d_async(r->d_dspark_drafts, drafts, count * sizeof(WireDsparkDraft), cstream)
        != cudaSuccess) return false;
    const dim3 embed_grid((H + 255u) / 256u, count + 1u);
    S16_LAUNCH_KERNEL(s16_dspark_lookup_embed_f32_kernel, embed_grid, 256u, 0u, cstream,
                      r->d_embed_vocab_shard, pass.tx_f32, r->d_dspark_drafts, count, cfg.pad_token_id, V_off, V_loc, H);
    if (cudaGetLastError() != cudaSuccess) return false;
    if (!pass.collective(ForwardOp::ReduceF32, input_elems)) return false;
    for (uint32_t first = 0; first < pending; first += 32u) {
        if (!cache_dspark_target_rows(r, pass.rx_f32 + fc_offset + static_cast<size_t>(first) * H,
                                      0u, 0u, std::min(32u, pending - first),
                                      r->d_dspark_rows + first)) return false;
    }
    for (uint32_t i = 0; i < count; ++i) r->dspark_pending_rows[drafts[i].slot] = 0u;
    if (rt::memcpy_h2d_async(r->d_dspark_rows, draft_rows.data(),
            B * sizeof(kernels::DsparkRow), cstream) != cudaSuccess) return false;
    // Both the draft block and each Markov round retain device pointers only.
    // The host refreshes row/transition data at those addresses before replay.
    float* d_base_logits = r->d_cert_ub_scratch;
    float* d_comb_logits = reinterpret_cast<float*>(r->d_cert_survivors);
    // The BF16 warp dot and narrow MX dispatch change at 33 rows.
    // Keep fallback projections on their single-request schedule.
    auto draft_gemm = [&](const bf16_t* in, const bf16_t* weights, const Mxfp8Mat& mx,
                          auto* out, uint32_t m, uint32_t n, uint32_t k) {
        // Wide MX outputs already use one K partition at every width.
        const uint32_t tile = mx && n >= 64u * sm121::kNumSms ? m : 32u;
        for (uint32_t i = 0; i < m; i += tile) {
            if (!dspark_gemm(in + size_t(i) * k, weights, mx, out + size_t(i) * n,
                             std::min(tile, m - i), n, k, cstream)) return false;
        }
        return true;
    };
    // Leave each reduced projection in RX until the next norm. The fused
    // producer rounds the residual and the normalized activation separately.
    const size_t elems = size_t(B) * H;
    auto project_residual = [&](const bf16_t* in, const bf16_t* weights, const Mxfp8Mat& mx, uint32_t k) {
        if (fast_bf16_wire)
            return draft_gemm(in, weights, mx, pass.reduce_plane(elems, true), B, H, k) &&
                   pass.collective(ForwardOp::ReduceBF16, elems);
        return draft_gemm(in, weights, mx, pass.tx_f32, B, H, k) &&
               pass.collective(ForwardOp::ReduceF32, elems);
    };
    auto norm = [&](const bf16_t* weight, bool add, bool quant, bf16_t* bf) {
        return kernels::launch_dspark_add_rmsnorm(d_hblk,
            add && fast_bf16_wire ? pass.reduce_plane(elems, false) : nullptr,
            add && !fast_bf16_wire ? pass.rx_f32 : nullptr,
            weight, bf, quant ? r->d_dense_act_fp8 : nullptr, quant ? r->d_dense_act_sc : nullptr,
            B, H, cfg.rms_norm_eps, cstream) == cudaSuccess;
    };
    auto normalized_gemm = [&](const bf16_t* in, const bf16_t* weights, const Mxfp8Mat& mx,
                               auto* out, uint32_t n, bool quant) {
        if (!quant) return draft_gemm(in, weights, mx, out, B, n, H);
        kernels::FusedSplitOutDesc desc{};
        desc.num_outs = 1u;
        desc.total_cols = desc.cols[0] = n;
        desc.dst[0] = out;
        desc.dst_is_f32[0] = sizeof(*out) == sizeof(float);
        desc.prepacked = mx.prepacked;
        return kernels::launch_dense_split_sm121(r->d_dense_act_fp8, r->d_dense_act_sc,
            mx.fp8, mx.sc, desc, B, H, cstream, true) == cudaSuccess;
    };

    auto enqueue_block = [&]() {
        const dim3 seed_grid((H + 255u) / 256u, B);
        S16_LAUNCH_KERNEL(s16_dspark_seed_block_kernel, seed_grid, 256u, 0u, cstream,
                          pass.rx_f32, r->d_dspark_rows, d_hblk, count, H);
        if (cudaGetLastError() != cudaSuccess) return false;

        bf16_t* d_q_all = r->d_res_bank;
        bf16_t* d_k_all = d_q_all + align_up_sz(static_cast<size_t>(B) * Q_loc);
        bf16_t* d_v_all = d_k_all + align_up_sz(static_cast<size_t>(B) * K_loc);
        bf16_t* d_a_out = r->d_mix_scratch;
        for (uint32_t l = 0u; l < cfg.dspark_num_layers; ++l) {
            const auto& dl = r->dspark.layers[l];
            const bool q_mx = dl.mx_q && (dl.qkv_fused || (dl.mx_k && dl.mx_v));
            if (!norm(dl.d_input_ln, l != 0u, q_mx, q_mx ? nullptr : d_hnorm)) return false;

            if (dl.qkv_fused) {
                const uint32_t n_qkv = Q_loc + 2u * K_loc;
                kernels::FusedSplitOutDesc sp{};
                sp.num_outs = 3u;
                sp.total_cols = n_qkv;
                sp.dst[0] = d_q_all; sp.cols[0] = Q_loc; sp.col_offs[0] = 0u;
                sp.dst[1] = d_k_all; sp.cols[1] = K_loc; sp.col_offs[1] = Q_loc;
                sp.dst[2] = d_v_all; sp.cols[2] = K_loc; sp.col_offs[2] = Q_loc + K_loc;
                if (dl.mx_q) {
                    sp.prepacked = dl.mx_q.prepacked;
                    if (kernels::launch_dense_split_sm121(
                            r->d_dense_act_fp8, r->d_dense_act_sc, dl.mx_q.fp8, dl.mx_q.sc,
                            sp, B, H, cstream, true) != cudaSuccess) return false;
                } else if (kernels::launch_dense_split_sm121(
                    d_hnorm, nullptr, dl.d_q_proj, nullptr, sp, B, H, cstream) != cudaSuccess) return false;
            } else if (!normalized_gemm(d_hnorm, dl.d_q_proj, dl.mx_q, d_q_all, Q_loc, q_mx) ||
                       !normalized_gemm(d_hnorm, dl.d_k_proj, dl.mx_k, d_k_all, K_loc, q_mx) ||
                       !normalized_gemm(d_hnorm, dl.d_v_proj, dl.mx_v, d_v_all, K_loc, q_mx)) {
                return false;
            }

            auto ring = r->dspark_ring(0u, l);
            ring.rows = r->d_dspark_rows;
            ring.slot_stride = r->dspark_slot_elems();
            // The target projection scratch is idle throughout the draft.
            ring.draft_rope = r->d_proj_f32_scratch;
            if (kernels::launch_dspark_ring_store(
                    d_k_all, d_v_all, dl.d_k_norm, ring, 0u, B, K_loc, true, cstream) != cudaSuccess ||
                kernels::launch_dspark_ring_attention(
                    d_q_all, dl.d_q_norm, d_a_out, ring, 0u, B, QH_loc, cstream) != cudaSuccess ||
                !project_residual(d_a_out, dl.d_o_proj, dl.mx_o, Q_loc)) return false;

            const bool gu_mx = dl.mx_gate && (dl.gu_fused || dl.mx_up);
            if (!norm(dl.d_post_attn_ln, true, gu_mx, gu_mx ? nullptr : d_hnorm)) return false;
            bf16_t* gate = r->d_ffn_gu_bf16;
            bf16_t* up = gate + (dl.gu_fused ? I_loc : static_cast<size_t>(B) * I_loc);
            const uint32_t stride = dl.gu_fused ? 2u * I_loc : I_loc;
            if (!normalized_gemm(d_hnorm, dl.d_gate_proj, dl.mx_gate, gate, stride, gu_mx) ||
                (!dl.gu_fused && !normalized_gemm(d_hnorm, dl.d_up_proj, dl.mx_up, up, I_loc, gu_mx)))
                return false;
            const dim3 sw_grid((I_loc + 255u) / 256u, B);
            S16_LAUNCH_KERNEL(s16_dspark_swiglu_bf16_kernel, sw_grid, 256u, 0u, cstream,
                              gate, up, r->d_ffn_act_bf16, B, I_loc, stride);
            if (cudaGetLastError() != cudaSuccess) return false;
            if (!project_residual(r->d_ffn_act_bf16, dl.d_down_proj, dl.mx_down, I_loc)) return false;
        }

        // Markov confidence also reads the normalized hidden state.
        const bool head_mx = static_cast<bool>(r->dspark.mx_lm_head);
        return norm(r->dspark.d_final_norm, cfg.dspark_num_layers != 0u, head_mx, d_hblk) &&
               normalized_gemm(d_hblk, r->d_lm_head_shard, r->dspark.mx_lm_head,
                               d_base_logits, V_loc, head_mx);
    };
    if (!run_cached(r->dspark_whole_graphs, std::make_pair(count, B), B <= 256u, enqueue_block)) return false;

    const bool replicated = r->dspark.markov_w1_replicated;
    auto* local = reinterpret_cast<DsparkInlineTop2Pkt*>(r->h_coll_tx);
    auto* all = reinterpret_cast<const DsparkInlineTop2Pkt*>(r->h_coll_rx);
    // Reserve one aligned transition array beyond every TX packet and vector
    // in the graph. RX can reuse the vectors once top-2 has consumed them.
    auto transition_buffer = [&](uint32_t n) -> DsparkTransition* {
        if (!n || n > B) return nullptr;
        const size_t vec_elems = static_cast<size_t>(n) * MR;
        const size_t packet_bytes = static_cast<size_t>(n) * sizeof(DsparkInlineTop2Pkt);
        const size_t transition_off = align_up_sz(std::max(packet_bytes, vec_elems * sizeof(float)));
        if (transition_off + n * sizeof(DsparkTransition) > r->coll_half_bytes ||
            packet_bytes > r->coll_half_bytes / W) return nullptr;
        return reinterpret_cast<DsparkTransition*>(r->h_coll_tx + transition_off);
    };
    auto enqueue_markov = [&](const DsparkTransition* transitions, uint32_t n) {
        const size_t vec_elems = static_cast<size_t>(n) * MR;
        const dim3 lookup_grid((MR + 127u) / 128u, n);
        S16_LAUNCH_KERNEL(s16_dspark_lookup_markov_w1_kernel, lookup_grid, 128u, 0u, cstream,
                          r->dspark.d_markov_w1, transitions, replicated ? pass.rx_f32 : pass.tx_f32,
                          replicated ? r->d_x_embed : nullptr, replicated ? 0u : V_off,
                          replicated ? cfg.vocab_size : V_loc, MR);
        if (cudaGetLastError() != cudaSuccess) return false;
        if (!replicated) {
            if (!pass.collective(ForwardOp::ReduceF32, vec_elems)) return false;
            S16_LAUNCH_KERNEL(s16_cast_f32_to_bf16_kernel, s16_vec4_blocks(vec_elems), 256u, 0u, cstream,
                              pass.rx_f32, r->d_x_embed, vec_elems);
            if (cudaGetLastError() != cudaSuccess) return false;
        }
        if (!draft_gemm(r->d_x_embed, r->dspark.d_markov_w2, {},
                        d_comb_logits, n, V_loc, MR)) return false;
        // Attention has finished with mix_scratch. No tile data overlaps
        // the graph's coherent transition list, history or TX/RX packets.
        if (launch_dspark_markov_top2(
                transitions, r->d_dspark_rows, r->d_dspark_drafts, d_base_logits, d_comb_logits,
                d_hblk, pass.rx_f32, r->dspark.d_conf_w, r->dspark.d_conf_b,
                r->d_mix_scratch, size_t(r->decode_scratch_rows) * H * sizeof(bf16_t),
                local, n, V_loc, V_off, H, MR, cstream) != cudaSuccess) return false;
        return pass.collective(ForwardOp::PairGather, n * sizeof(DsparkInlineTop2Pkt));
    };
    auto finish_rollout = [&](auto&& evaluate) {
        if (!dspark_batch_rollout(drafts, count, branches, evaluate, true, cfg.vocab_size)) return false;
        r->previous_draft = count == 1u ? drafts[0] : WireDsparkDraft{};
        return true;
    };
    if (graph_enabled && replicated && uniform_depth) {
        // One launch for all Markov rounds. GPU writes the next transition
        // list after each gather, and publishes the complete score history
        // in coherent memory at the final doorbell.
        const bool primary_only = drafts[0].proposal_offset != 0u;
        const uint32_t max_n = count * dspark_rows_per_slot(D - 1u, primary_only);
        auto* transitions = transition_buffer(max_n);
        const size_t history_bytes = static_cast<size_t>(D) * max_n * sizeof(DsparkCandidates);
        const size_t end = transitions ?
            reinterpret_cast<uint8_t*>(transitions + max_n) - r->h_coll_tx : 0u;
        if (transitions && align_up_sz(end) + history_bytes <= r->coll_half_bytes) {
            auto* history = reinterpret_cast<DsparkCandidates*>(r->h_coll_tx + align_up_sz(end));
            auto enqueue_chain = [&]() {
                uint32_t offset = 0u;
                for (uint32_t step = 0; step < D; ++step) {
                    const uint32_t width = dspark_rows_per_slot(step, primary_only);
                    const uint32_t n = count * width;
                    if (!enqueue_markov(transitions, n)) return false;
                    S16_LAUNCH_KERNEL(s16_dspark_advance_markov_kernel, count, 32u, 0u, cstream,
                                      all, transitions, primary_only ? nullptr : r->d_markov_states, history + offset,
                                      n, width, step, D, W, cfg.vocab_size);
                    if (cudaGetLastError() != cudaSuccess) return false;
                    offset += n;
                }
                return true;
            };
            const auto* chain = cached_graph(
                r->dspark_markov_chain_graphs, std::make_tuple(count, D, primary_only), enqueue_chain);
            if (chain && chain->steps.size() == D) {
                for (uint32_t i = 0; i < count; ++i)
                    transitions[i] = {i * D, drafts[i].anchor_token};
                __atomic_thread_fence(__ATOMIC_RELEASE);
                if (!pass.run_doorbell(*chain)) return false;
                uint32_t offset = 0u, step = 0u;
                auto consume = [&](const DsparkTransition*, uint32_t n, DsparkCandidates* scores) {
                    if (step >= D || n != count * dspark_rows_per_slot(step++, primary_only)) return false;
                    std::copy_n(history + offset, n, scores);
                    offset += n;
                    return true;
                };
                return finish_rollout(consume);
            }
        }
    }

    // Ragged depths, sharded W1 and failed captures retain per-round replay.
    auto evaluate = [&](const DsparkTransition* active, uint32_t n, DsparkCandidates* scores) {
        auto* transitions = transition_buffer(n);
        if (!transitions) return false;
        std::memcpy(transitions, active, n * sizeof(DsparkTransition));
        auto enqueue_round = [&]() { return enqueue_markov(transitions, n); };
        if (!run_cached(r->dspark_markov_graphs, n, replicated, enqueue_round)) return false;
        for (uint32_t t = 0; t < n; ++t)
            if (!dspark_merge_markov(all, n, t, W, scores[t])) return false;
        return true;
    };
    return finish_rollout(evaluate);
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

        kernels::KdaCommit commit{slot, br, 0u};
        for (int32_t cur = static_cast<int32_t>(br) + leaf_idx;
             cur >= static_cast<int32_t>(br); cur = r->last_verify_parents[cur]) {
            commit.path_mask |= 1u << (static_cast<uint32_t>(cur) - br);
        }

        DeviceWeightSlabAllocator tmp;
        if (!tmp.allocate(tot_elems * sizeof(float), r->device_ordinal, r->uma_floor)) return false;
        auto* d_out = static_cast<float*>(tmp.data());
        if (kernels::launch_kda_delta_log_commit(
                r->d_kda_ssm_state, nullptr, r->d_delta_k_f32, r->d_delta_v_f32,
                r->d_delta_g_f32, r->d_delta_beta_f32, nullptr, commit, L_kda, max_slots,
                r->delta_pool_rows, H_loc, D, cstream, d_out) != cudaSuccess) return false;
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
    b += r->dspark_lm_mxfp8_slab.size() + r->dspark_context_kv_slab.size();
    b += r->aux_weight_slab.size() + r->bf16_router_slab.size();
    b += r->mla_qa_repl_slab.size() + r->mla_replica_slab.size();
    b += r->mla_fallback_slab.size() + r->mla_elastic_vmm.mapped_bytes();
    b += r->dsa_fallback_slab.size() + r->dsa_elastic_vmm.mapped_bytes();
    b += r->state_slab.size();
    b += r->act_slab.size();
    b += r->dsa_score_slab.size();
    b += r->coll_numa_slab.size();
#ifdef S16_DIRECT
    if (r->doorbell_page) b += 4096u;
    b += r->graph_bytes();
#endif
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
    vt.alloc_coherent_direct_mr_slab   = vt_alloc_coherent_direct_mr_slab;
    vt.free_coherent_direct_mr_slab    = vt_free_coherent_direct_mr_slab;
    vt.create_runner_and_load_weights  = vt_create_runner_and_load_weights;
    vt.bind_fabric_and_alloc_state     = vt_bind_fabric_and_alloc_state;
    vt.destroy_runner                  = vt_destroy_runner;
    vt.reset_slot                      = vt_reset_slot;
    vt.sync_slot_pages_and_cow         = vt_sync_slot_pages_and_cow;
    vt.update_slot_seq_len             = vt_update_slot_seq_len;
    vt.commit_tree_batch               = vt_commit_tree_batch;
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

