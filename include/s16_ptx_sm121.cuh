#ifndef S16_PTX_SM121_CUH_
#define S16_PTX_SM121_CUH_

#include <algorithm>
#include <array>
#include <bit>
#include <cmath>
#include <cstddef>
#include <cstdint>
#include <cstring>
#include <limits>

#include "s16_config.h"
#include "s16_rdma.hpp"
#include "s16_types.hpp"

#ifdef __CUDACC__
#include <cuda.h>
#include <cudaTypedefs.h>
#include <cuda_bf16.h>
#include <cuda_fp16.h>
#include <cuda_fp8.h>
#include <cuda_runtime.h>
#define S16_CUDA_DEVICE_COMPILATION 1
#define S16_EXTERN_SHARED_BYTES(name) extern __shared__ __align__(128) uint8_t name[]
#define S16_LAUNCH_KERNEL(kernel_fn, grid, block, smem, stream, ...) \
    kernel_fn<<<(grid), (block), (smem), (stream)>>>(__VA_ARGS__)
#elif defined(S16_DIRECT)
#include "s16_direct.hpp"
#define S16_CUDA_DEVICE_COMPILATION 1
#define S16_LAUNCH_KERNEL(kernel_fn, grid, block, smem, stream, ...) \
    kernel_fn((grid), (block), (smem), (stream), true, __VA_ARGS__)
#elif defined(S16_HOST_CUDA_SYNTAX_CHECK)
#include "s16_cuda_host_stub.hpp"
#define S16_CUDA_DEVICE_COMPILATION 1
#define S16_EXTERN_SHARED_BYTES(name) alignas(128) static uint8_t name[101376]
#define S16_LAUNCH_KERNEL(kernel_fn, grid, block, smem, stream, ...) \
    do { \
        ::s16::cuda_stub::validate_launch_dims((grid), (block), (smem), (stream)); \
        kernel_fn(__VA_ARGS__); \
    } while (0)
#else
#define S16_CUDA_DEVICE_COMPILATION 0
#endif

namespace s16::sm121 {

/* ============================================================================
 * 1. NVIDIA GB10 Blackwell (sm_121a) Silicon Constants & Grid/Graph Planners
 *
 * MANDATORY GB10 INVARIANTS:
 *   - NO tcgen05, NO TMEM, NO 2-CTA Cluster MMA (those are datacenter B200 only).
 *   - Hard 101,376-byte (99.0 KiB) opt-in shared memory ceiling per SM.
 *   - 48 SMs: persistent grids quantized to {48, 96, 144, 192} CTAs.
 *   - Native warp-synchronous mma.sync.aligned.kind::mxf8f6f4.m16n8k32 + SfAtom32x4.
 * ============================================================================ */

inline constexpr uint32_t kSmArch                = S16_GB10_SM_ARCH;              /* 121 */
inline constexpr uint32_t kNumSms                = S16_GB10_NUM_SMS;              /* 48 */
inline constexpr size_t   kMaxOptInSmemBytes     = S16_GB10_MAX_OPTIN_SMEM_BYTES; /* 101,376 B */
inline constexpr size_t   kL2CacheBytes          = S16_GB10_L2_CACHE_BYTES;       /* 24 MiB */
inline constexpr uint32_t kWarpSize              = 32u;
inline constexpr uint32_t kLptPersistentMoeCtas  = 3u * kNumSms;                  /* 144 CTAs */
inline constexpr uint32_t kNumGraphBuckets       = 26u;

inline constexpr std::array<uint32_t, kNumGraphBuckets> kCanonicalGraphBuckets = {
    1u,  2u,  3u,  4u,  5u,  6u,  7u,  8u,
    10u, 12u, 14u, 16u, 20u, 24u, 28u, 32u,
    40u, 48u, 56u, 64u, 80u, 96u, 128u, 160u, 192u, 256u
};

/* Quantizes persistent CTA counts to exact multiples of 48 SMs in {48, 96, 144, 192} */
constexpr uint32_t quantize_persistent_grid_48(uint32_t desired_ctas) noexcept {
    if (desired_ctas <= 48u)  return 48u;
    if (desired_ctas <= 96u)  return 96u;
    if (desired_ctas <= 144u) return 144u;
    return 192u;
}

/* Maps an active decode/verify row count M in [1..256] to its canonical CUDA Graph bucket */
constexpr uint32_t select_graph_bucket_m(uint32_t active_rows) noexcept {
    const uint32_t need = (active_rows == 0u) ? 1u : active_rows;
    for (uint32_t b : kCanonicalGraphBuckets) {
        if (b >= need) return b;
    }
    return 0u; /* > 256 uses dynamic ungraphed prefill/high-batch path */
}

constexpr int32_t graph_bucket_index(uint32_t bucket_m) noexcept {
    for (size_t i = 0u; i < kCanonicalGraphBuckets.size(); ++i) {
        if (kCanonicalGraphBuckets[i] == bucket_m) {
            return static_cast<int32_t>(i);
        }
    }
    return -1;
}

/* ============================================================================
 * 2. Host + Device Shared Warp-Lane Indexing, Bit-Permute, Scale & RoPE Math
 *
 * AUTHORITATIVE SPEC CITATIONS (PTX ISA v9.1 / v9.2 & CUTLASS v3.8+/v4.x):
 *   [1] NVIDIA PTX ISA v9.1/v9.2, §9.7.16.5 "Warp-level matrix multiply-accumulate
 *       instructions: mma.sync.aligned.kind::mxf8f6f4.block_scale":
 *       - Shape `.m16n8k32.row.col.f32.{e4m3}.{e2m1,e4m3}.f32.ue8m0`:
 *         For warp lane `l` in [0..31]:
 *           groupID           g = l >> 2        in [0..7]
 *           threadID_in_group t = l & 3         in [0..3]
 *         * Multiplicand A ([16, 32], .row, .e4m3) -> 4x32b registers {a0..a3}:
 *             a0 = A[g,     4t .. 4t+3],   a1 = A[g + 8, 4t .. 4t+3]
 *             a2 = A[g, 16+4t .. 16+4t+3], a3 = A[g + 8, 16+4t .. 16+4t+3]
 *         * Multiplicand B ([8, 32], .col) -> 2x32b registers {b0, b1}:
 *             b0 = B[g,     4t .. 4t+3],   b1 = B[g, 16+4t .. 16+4t+3]
 *           Per PTX ISA Table "kind::mxf8f6f4 Data Alignment in 8-bit Container",
 *           4-bit `.e2m1` elements inside `kind::mxf8f6f4` occupy bits [5:2]
 *           (`nibble << 2`, MSB-aligned in the 6-bit sub-container, bits [1:0]=0)
 *           of each 8-bit byte slot in {b0, b1}.
 *         * Block Scale `.scale_vec::1X` (`ue8m0`, `{byte_id, thread_id_sel=0}`):
 *             SFA[g]     <- byte `byte_id` of `sfa` on lane (g, t=0) (lane 4g+0)
 *             SFA[g + 8] <- byte `byte_id` of `sfa` on lane (g, t=1) (lane 4g+1)
 *             SFB[g]     <- byte `byte_id` of `sfb` on lane (g, t=0) (lane 4g+0)
 *         * Accumulators D/C ([16, 8], .f32) -> 4xFP32 registers {d0..d3}:
 *             d0 = D[g, 2t], d1 = D[g, 2t+1], d2 = D[g+8, 2t], d3 = D[g+8, 2t+1]
 *   [2] NVIDIA PTX ISA v9.1/v9.2, §9.7.14.5.10 "mma.sync.aligned.m16n8k16 (.bf16)":
 *       - Same (g, t) subgroup coordinates and {d0..d3} accumulator mapping, with
 *         2 packed BF16 elements per 32-bit register across K=16 (2t..2t+1, 8+2t..9+2t).
 *   [3] NVIDIA CUTLASS `Sm1xxBlockScaledConfig` (`cutlass/detail/sm100_blockscaled_layout.hpp`):
 *       - `SfKMajorAtom = Layout<Shape<Shape<_32,_4>, _4>, Stride<Stride<_16,_4>, _1>>`
 *         (`SfAtom32x4` in `s16_types.hpp`): maps logical scale `(row, k_block)` into
 *         128-row x 4-k_block (512-byte) tiles at byte offset:
 *           tile_idx * 512 + (in_r % 32) * 16 + (in_r / 32) * 4 + (k_block % 4)
 *         so each lane reads 4 consecutive K-block UE8M0 scales in one aligned `uint32_t`
 *         and steps `BYTE_ID = 0, 1, 2, 3` across 4 `m16n8k32` instructions (K=128).
 * ============================================================================ */

S16_HOST_DEVICE constexpr uint32_t mma_lane_group(uint32_t lane) noexcept {
    return (lane >> 2u) & 7u; /* g in 0..7 */
}

S16_HOST_DEVICE constexpr uint32_t mma_lane_tid(uint32_t lane) noexcept {
    return lane & 3u; /* t in 0..3 */
}

/* Portable equivalent of CUDA __byte_perm(a, b, sel) */
S16_HOST_DEVICE constexpr uint32_t byte_perm_u32(uint32_t a, uint32_t b, uint32_t sel) noexcept {
    const uint64_t ab = static_cast<uint64_t>(a) | (static_cast<uint64_t>(b) << 32u);
    uint32_t out = 0u;
    for (uint32_t i = 0u; i < 4u; ++i) {
        const uint32_t idx = (sel >> (4u * i)) & 7u;
        const uint32_t byte_val = static_cast<uint32_t>((ab >> (8u * idx)) & 0xFFULL);
        out |= (byte_val << (8u * i));
    }
    return out;
}

/* Unpacks 8 packed E2M1 nibbles (packed8: low16 = K[4*t..4*t+3], high16 = K[16+4*t..16+4*t+3])
 * into the two 32-bit B-operand registers {b0, b1} expected by sm_121a kind::mxf8f6f4 .e2m1:
 * each E2M1 code is placed in bits [5:2] of its 8-bit container slot (<< 2). */
S16_HOST_DEVICE inline void expand_8fp4_to_mxf8f6f4_b(
    uint32_t packed8,
    uint32_t& b0,
    uint32_t& b1) noexcept
{
    const uint32_t lo = (packed8 & 0x0F0F0F0Fu) << 2u;
    const uint32_t hi = (packed8 & 0xF0F0F0F0u) >> 2u;
#if defined(__CUDA_ARCH__) || defined(S16_HOST_CUDA_SYNTAX_CHECK)
    b0 = __byte_perm(lo, hi, 0x5140u);
    b1 = __byte_perm(lo, hi, 0x7362u);
#else
    b0 = byte_perm_u32(lo, hi, 0x5140u);
    b1 = byte_perm_u32(lo, hi, 0x7362u);
#endif
}

/* Inverse of expand_8fp4_to_mxf8f6f4_b: recovers 8 4-bit E2M1 codes from {b0, b1} */
S16_HOST_DEVICE constexpr void decode_mxf8f6f4_b_to_8fp4(
    uint32_t b0,
    uint32_t b1,
    uint8_t out_nibbles[8]) noexcept
{
    out_nibbles[0] = static_cast<uint8_t>((b0 >>  2u) & 0x0Fu);
    out_nibbles[1] = static_cast<uint8_t>((b0 >> 10u) & 0x0Fu);
    out_nibbles[2] = static_cast<uint8_t>((b0 >> 18u) & 0x0Fu);
    out_nibbles[3] = static_cast<uint8_t>((b0 >> 26u) & 0x0Fu);
    out_nibbles[4] = static_cast<uint8_t>((b1 >>  2u) & 0x0Fu);
    out_nibbles[5] = static_cast<uint8_t>((b1 >> 10u) & 0x0Fu);
    out_nibbles[6] = static_cast<uint8_t>((b1 >> 18u) & 0x0Fu);
    out_nibbles[7] = static_cast<uint8_t>((b1 >> 26u) & 0x0Fu);
}

/* Extracts lane tid's (t in 0..3) 8 packed E2M1 nibbles from a 16-byte (32-nibble) K-block
 * {wx, wy, wz, ww}: low16 = K[4*t..4*t+3], high16 = K[16+4*t..16+4*t+3]. */
S16_HOST_DEVICE constexpr uint32_t extract_mxfp4_k32_for_tid(
    uint32_t wx,
    uint32_t wy,
    uint32_t wz,
    uint32_t ww,
    uint32_t tid_in_group) noexcept
{
    const uint32_t t = tid_in_group & 3u;
    const uint32_t lo_word = (t < 2u) ? wx : wy;
    const uint32_t hi_word = (t < 2u) ? wz : ww;
    const uint32_t lo16 = ((t & 1u) != 0u) ? (lo_word >> 16u) : (lo_word & 0xFFFFu);
    const uint32_t hi16 = ((t & 1u) != 0u) ? (hi_word >> 16u) : (hi_word & 0xFFFFu);
    return lo16 | (hi16 << 16u);
}

/* Device + Host lossless Hybrid 1b / 2b / Raw0 UE8M0 row scale reader */
S16_HOST_DEVICE inline uint8_t read_scale_hybrid_u8(const uint8_t* sp, uint32_t kb) noexcept {
    const uint8_t mode = sp[0];
    if (mode == static_cast<uint8_t>(HybridScaleMode::kDelta1Bit)) {
        const uint8_t base = sp[1];
        const uint8_t bit  = static_cast<uint8_t>((sp[2u + (kb >> 3u)] >> (kb & 7u)) & 1u);
        return static_cast<uint8_t>(base + bit);
    }
    if (mode == static_cast<uint8_t>(HybridScaleMode::kDelta2Bit)) {
        const uint8_t base = sp[1];
        const uint8_t val  = static_cast<uint8_t>((sp[2u + (kb >> 2u)] >> ((kb & 3u) * 2u)) & 3u);
        return static_cast<uint8_t>(base + val);
    }
    return sp[1u + kb];
}

S16_HOST_DEVICE inline uint32_t read_4scales_hybrid_u32(const uint8_t* sp, uint32_t kb0) noexcept {
    const uint32_t s0 = read_scale_hybrid_u8(sp, kb0 + 0u);
    const uint32_t s1 = read_scale_hybrid_u8(sp, kb0 + 1u);
    const uint32_t s2 = read_scale_hybrid_u8(sp, kb0 + 2u);
    const uint32_t s3 = read_scale_hybrid_u8(sp, kb0 + 3u);
    return s0 | (s1 << 8u) | (s2 << 16u) | (s3 << 24u);
}

S16_HOST_DEVICE inline float ue8m0_inv_scale_f32(uint8_t s_bits) noexcept {
    if (s_bits == 0xFFu) return 0.0f;
#if defined(__CUDA_ARCH__) || defined(S16_HOST_CUDA_SYNTAX_CHECK)
    if (s_bits == 0u)   return __uint_as_float(0x7F000000u);
    if (s_bits == 0xFEu) return __uint_as_float(0x00400000u);
    return __uint_as_float((254u - static_cast<uint32_t>(s_bits)) << 23u);
#else
    if (s_bits == 0u)   return std::bit_cast<float>(0x7F000000u);
    if (s_bits == 0xFEu) return std::bit_cast<float>(0x00400000u);
    const uint32_t inv_exp = 254u - static_cast<uint32_t>(s_bits);
    return std::bit_cast<float>(inv_exp << 23u);
#endif
}

/* SiTU(4.0, 25.0) SoftCap-GLU activation bounded strictly in (-100, +100) < 448.0 */
S16_HOST_DEVICE inline float situ_f32(
    float gate,
    float up,
    float beta = S16_K31_SITU_BETA,
    float linear_beta = S16_K31_SITU_LINEAR_BETA) noexcept
{
#if defined(__CUDA_ARCH__) || defined(S16_HOST_CUDA_SYNTAX_CHECK)
    const float sig_g = 1.0f / (1.0f + expf(-gate));
    const float lhs   = beta * tanhf(gate / beta) * sig_g;
    const float rhs   = linear_beta * tanhf(up / linear_beta);
    return lhs * rhs;
#else
    const float sig_g = 1.0f / (1.0f + std::exp(-gate));
    const float lhs   = beta * std::tanh(gate / beta) * sig_g;
    const float rhs   = linear_beta * std::tanh(up / linear_beta);
    return lhs * rhs;
#endif
}

/* Zero-stack register-only sincos for DSpark 1D-RoPE and MoonViT3d 2D-RoPE
 * (NEVER called in MLA or DSA due to Kimi K3.1 Pro Strict NoPE!). */
S16_HOST_DEVICE inline void sincosf_nostack_hd(float x, float& sn_out, float& cs_out) noexcept {
#if defined(__CUDA_ARCH__) || defined(S16_HOST_CUDA_SYNTAX_CHECK)
    const uint32_t xb = __float_as_uint(x);
    const uint32_t abits = xb & 0x7FFFFFFFu;
    if (abits < 0x47CE4780u) {
        const float kf = __fmul_rn(x, __uint_as_float(0x3F22F983u));
        const int q = __float2int_rn(kf);
        const float qf = __int2float_rn(q);
        float r = __fmaf_rn(qf, __uint_as_float(0xBFC90FDAu), x);
        r = __fmaf_rn(qf, __uint_as_float(0xB3A22168u), r);
        r = __fmaf_rn(qf, __uint_as_float(0xA7C234C5u), r);

        const float r2 = __fmul_rn(r, r);
        float c = __fmaf_rn(r2, __uint_as_float(0x37CBAC00u), __uint_as_float(0xBAB607EDu));
        c = __fmaf_rn(c, r2, __uint_as_float(0x3D2AAABBu));
        c = __fmaf_rn(c, r2, __uint_as_float(0xBEFFFFFFu));
        c = __fmaf_rn(c, r2, 1.0f);

        const float r3 = __fmul_rn(r2, r);
        float s = __fmaf_rn(r2, __uint_as_float(0xB94D4153u), __uint_as_float(0x3C0885E4u));
        s = __fmaf_rn(s, r2, __uint_as_float(0xBE2AAAA8u));
        s = __fmaf_rn(s, r3, r);

        float s_res = (q & 1) ? c : s;
        float c_res = (q & 1) ? s : c;
        if (q & 2) s_res = -s_res;
        if ((q + 1) & 2) c_res = -c_res;
        sn_out = s_res;
        cs_out = c_res;
        return;
    }
    /* Large angle |x| >= 105615: double-precision mod 2*pi in registers (0-byte stack!) */
    if (abits >= 0x7F800000u) {
        sn_out = __fmul_rn(x, 0.0f);
        cs_out = sn_out;
        return;
    }
    const double xd = static_cast<double>(x);
    const double k = nearbyint(xd * 0.63661977236758134308);
    const int q = static_cast<int>(static_cast<int64_t>(k) & 3LL);
    const float r = static_cast<float>(xd - k * 1.57079632679489661923);
    const float r2 = __fmul_rn(r, r);
    float c = __fmaf_rn(r2, __uint_as_float(0x37CBAC00u), __uint_as_float(0xBAB607EDu));
    c = __fmaf_rn(c, r2, __uint_as_float(0x3D2AAABBu));
    c = __fmaf_rn(c, r2, __uint_as_float(0xBEFFFFFFu));
    c = __fmaf_rn(c, r2, 1.0f);
    const float r3 = __fmul_rn(r2, r);
    float s = __fmaf_rn(r2, __uint_as_float(0xB94D4153u), __uint_as_float(0x3C0885E4u));
    s = __fmaf_rn(s, r2, __uint_as_float(0xBE2AAAA8u));
    s = __fmaf_rn(s, r3, r);
    float s_res = (q & 1) ? c : s;
    float c_res = (q & 1) ? s : c;
    if (q & 2) s_res = -s_res;
    if ((q + 1) & 2) c_res = -c_res;
    sn_out = s_res;
    cs_out = c_res;
#else
    sn_out = std::sin(x);
    cs_out = std::cos(x);
#endif
}

/* ============================================================================
 * 3. Host C++20 Software Warp-Lane Emulation of sm_121a Tensor-Core MMA
 *    (Tests exact 32-lane fragment packing, byte_perm, and SfAtom32x4 offsets)
 * ============================================================================ */

struct WarpFragA4 {
    uint32_t lane_reg[kWarpSize][4]{};
};

struct WarpFragB2 {
    uint32_t lane_reg[kWarpSize][2]{};
};

struct WarpScale1X {
    uint32_t lane_reg[kWarpSize]{};
};

struct WarpAccF32x4 {
    float lane_reg[kWarpSize][4]{};
};

/* Packs [16, 32] row-major E4M3 activation tile into 32-lane {a0, a1, a2, a3} */
void pack_warp_a_m16k32_e4m3(
    const fp8_e4m3_t* tile_a, /* [valid_m, stride_a], K offset already applied */
    uint32_t valid_m,
    size_t stride_a,
    WarpFragA4& out_a) noexcept;

/* Packs [8, 16] row-major packed E2M1x2 (32 K elements) into 32-lane {b0, b1} */
void pack_warp_b_n8k32_e2m1(
    const mxfp4_e2m1x2_t* tile_b, /* [valid_n, stride_b_bytes], K/2 offset already applied */
    uint32_t valid_n,
    size_t stride_b_bytes,
    WarpFragB2& out_b) noexcept;

/* Packs [8, 32] row-major E4M3 weight/key tile into 32-lane {b0, b1} */
void pack_warp_b_n8k32_e4m3(
    const fp8_e4m3_t* tile_b,
    uint32_t valid_n,
    size_t stride_b,
    WarpFragB2& out_b) noexcept;

/* Packs 16 row scales from SfAtom32x4 swizzled slab into 32-lane scale_vec::1X register */
void pack_warp_scale_a_from_sfatom(
    const ue8m0_t* sfatom_a,
    size_t base_m,
    size_t valid_m,
    size_t k_block_base4, /* multiple of 4 */
    size_t num_k_blocks_padded,
    WarpScale1X& out_sfa) noexcept;

/* Packs 8 col scales from SfAtom32x4 swizzled slab into 32-lane scale_vec::1X register */
void pack_warp_scale_b_from_sfatom(
    const ue8m0_t* sfatom_b,
    size_t base_n,
    size_t valid_n,
    size_t k_block_base4, /* multiple of 4 */
    size_t num_k_blocks_padded,
    WarpScale1X& out_sfb) noexcept;

/* Packs [16, 16] row-major BF16 tile into 32-lane {a0, a1, a2, a3} */
void pack_warp_a_m16k16_bf16(
    const bf16_t* tile_a,
    uint32_t valid_m,
    size_t stride_a,
    WarpFragA4& out_a) noexcept;

/* Packs [8, 16] row-major BF16 tile into 32-lane {b0, b1} */
void pack_warp_b_n8k16_bf16(
    const bf16_t* tile_b,
    uint32_t valid_n,
    size_t stride_b,
    WarpFragB2& out_b) noexcept;

/* Unpacks 32-lane {d0, d1, d2, d3} FP32 accumulators into [valid_m, valid_n] output tile */
void unpack_warp_acc_m16n8_f32(
    const WarpAccF32x4& acc,
    float* out_c,
    uint32_t valid_m,
    uint32_t valid_n,
    size_t stride_c) noexcept;

/* Exact 0-ULP host lane emulation of:
 * mma.sync.aligned.kind::mxf8f6f4.block_scale.scale_vec::1X.m16n8k32.row.col.f32.e4m3.e2m1.f32.ue8m0 */
void emulate_mma_m16n8k32_mxf8f4(
    WarpAccF32x4& inout_d,
    const WarpFragA4& a,
    const WarpFragB2& b,
    const WarpScale1X& sfa,
    uint16_t byte_id_a,
    const WarpScale1X& sfb,
    uint16_t byte_id_b) noexcept;

/* Exact 0-ULP host lane emulation of:
 * mma.sync.aligned.kind::mxf8f6f4.block_scale.scale_vec::1X.m16n8k32.row.col.f32.e4m3.e4m3.f32.ue8m0 */
void emulate_mma_m16n8k32_mxf8f8(
    WarpAccF32x4& inout_d,
    const WarpFragA4& a,
    const WarpFragB2& b,
    const WarpScale1X& sfa,
    uint16_t byte_id_a,
    const WarpScale1X& sfb,
    uint16_t byte_id_b) noexcept;

/* Exact 0-ULP host lane emulation of:
 * mma.sync.aligned.m16n8k16.row.col.f32.bf16.bf16.f32 */
void emulate_mma_m16n8k16_bf16(
    WarpAccF32x4& inout_d,
    const WarpFragA4& a,
    const WarpFragB2& b) noexcept;

/* ============================================================================
 * 4. Native sm_121a Device PTX 9.1-9.2 Primitives
 *    Guarded by `#if S16_CUDA_DEVICE_COMPILATION` (`__CUDACC__` or host full-AST check)
 * ============================================================================ */

#if defined(S16_DIRECT) && !defined(__CUDACC__)
inline bool encode_tma_2d_u8_map(CUtensorMap&, const void*, uint64_t, uint64_t,
                                  uint64_t, uint32_t, uint32_t, int) noexcept {
    return false;
}
#elif S16_CUDA_DEVICE_COMPILATION

/* Pure __device__ bit-constructors & layout helpers (zero --expt-relaxed-constexpr needed!) */
__device__ __forceinline__ bf16_t dev_bf16_from_bits(uint16_t raw) {
    bf16_t v;
    v.bits = raw;
    return v;
}

__device__ __forceinline__ fp8_e4m3_t dev_fp8_from_bits(uint8_t raw) {
    fp8_e4m3_t v;
    v.bits = raw;
    return v;
}

__device__ __forceinline__ ue8m0_t dev_ue8m0_from_bits(uint8_t raw) {
    ue8m0_t v;
    v.bits = raw;
    return v;
}

__device__ __forceinline__ size_t dev_padded_rows_128(size_t rows) {
    return ((rows + 127u) / 128u) * 128u;
}

__device__ __forceinline__ size_t dev_padded_k_blocks_4(size_t k_blocks) {
    return ((k_blocks + 3u) / 4u) * 4u;
}

__device__ __forceinline__ size_t dev_sfatom_size_bytes(size_t rows, size_t k_blocks) {
    return dev_padded_rows_128(rows) * dev_padded_k_blocks_4(k_blocks);
}

__device__ __forceinline__ uint32_t dev_ring_slot_for_seq(uint64_t seq) {
    return static_cast<uint32_t>((seq - 1ULL) % kGpuDirectRingSlots);
}

__device__ __forceinline__ bool dev_inline_w2_is_inline(uint32_t word) {
    return (word & 3u) != 0u;
}

__device__ __forceinline__ uint8_t dev_inline_w2_unpack_one(uint32_t word, uint32_t block_idx) {
    const uint32_t m    = word & 3u;
    const uint8_t base  = static_cast<uint8_t>((word >> 2u) & 0xFFu);
    const uint32_t pay  = word >> 10u;
    if (m == 1u) {
        return static_cast<uint8_t>(base + ((pay >> block_idx) & 1u));
    }
    if (m == 2u) {
        return static_cast<uint8_t>(base + ((pay >> (2u * block_idx)) & 3u));
    }
    return 0x7Fu;
}

__device__ __forceinline__ uint32_t dev_inline_w2_unpack_4scales(uint32_t word, uint32_t kb0) {
    return static_cast<uint32_t>(dev_inline_w2_unpack_one(word, kb0 + 0u))
         | (static_cast<uint32_t>(dev_inline_w2_unpack_one(word, kb0 + 1u)) << 8u)
         | (static_cast<uint32_t>(dev_inline_w2_unpack_one(word, kb0 + 2u)) << 16u)
         | (static_cast<uint32_t>(dev_inline_w2_unpack_one(word, kb0 + 3u)) << 24u);
}

#if defined(__CUDA_ARCH__) && (__CUDA_ARCH__ >= 900)
#define S16_DEV_HAS_SM90_PLUS 1
#else
#define S16_DEV_HAS_SM90_PLUS 0
#endif

#if defined(__CUDA_ARCH__) && (__CUDA_ARCH__ >= 1200)
#define S16_DEV_HAS_SM121_MMA 1
#else
#define S16_DEV_HAS_SM121_MMA 0
#endif

#if S16_DEV_HAS_SM121_MMA && defined(__CUDACC_VER_MAJOR__) && (__CUDACC_VER_MAJOR__ >= 13)
#define S16_DEV_HAS_PTX92_CVT 1
#else
#define S16_DEV_HAS_PTX92_CVT 0
#endif

/* 4.1 Native sm_121a Block-Scaled MXFP8 x MXFP4 -> FP32 MMA (214.00 TFLOPS @ 2.20 GHz) */
template <uint16_t BYTE_ID_A = 0u, uint16_t BYTE_ID_B = 0u>
__device__ __forceinline__ void mma_m16n8k32_mxf8f4(
    float& d0, float& d1, float& d2, float& d3,
    uint32_t a0, uint32_t a1, uint32_t a2, uint32_t a3,
    uint32_t b0, uint32_t b1,
    uint32_t sfa, uint32_t sfb)
{
#if S16_DEV_HAS_SM121_MMA
    asm volatile(
        "mma.sync.aligned.kind::mxf8f6f4.block_scale.scale_vec::1X.m16n8k32.row.col.f32.e4m3.e2m1.f32.ue8m0 "
        "{%0, %1, %2, %3}, {%4, %5, %6, %7}, {%8, %9}, {%10, %11, %12, %13}, "
        "%14, {%15, %16}, %17, {%18, %19};\n"
        : "+f"(d0), "+f"(d1), "+f"(d2), "+f"(d3)
        : "r"(a0), "r"(a1), "r"(a2), "r"(a3),
          "r"(b0), "r"(b1),
          "f"(d0), "f"(d1), "f"(d2), "f"(d3),
          "r"(sfa), "h"(BYTE_ID_A), "h"(static_cast<uint16_t>(0u)),
          "r"(sfb), "h"(BYTE_ID_B), "h"(static_cast<uint16_t>(0u))
    );
#else
    (void)d0; (void)d1; (void)d2; (void)d3;
    (void)a0; (void)a1; (void)a2; (void)a3;
    (void)b0; (void)b1; (void)sfa; (void)sfb;
#endif
}

/* 4.2 Native sm_121a Block-Scaled MXFP8 x MXFP8 -> FP32 MMA (213.68 TFLOPS @ 2.20 GHz) */
template <uint16_t BYTE_ID_A = 0u, uint16_t BYTE_ID_B = 0u>
__device__ __forceinline__ void mma_m16n8k32_mxf8f8(
    float& d0, float& d1, float& d2, float& d3,
    uint32_t a0, uint32_t a1, uint32_t a2, uint32_t a3,
    uint32_t b0, uint32_t b1,
    uint32_t sfa, uint32_t sfb)
{
#if S16_DEV_HAS_SM121_MMA
    asm volatile(
        "mma.sync.aligned.kind::mxf8f6f4.block_scale.scale_vec::1X.m16n8k32.row.col.f32.e4m3.e4m3.f32.ue8m0 "
        "{%0, %1, %2, %3}, {%4, %5, %6, %7}, {%8, %9}, {%10, %11, %12, %13}, "
        "%14, {%15, %16}, %17, {%18, %19};\n"
        : "+f"(d0), "+f"(d1), "+f"(d2), "+f"(d3)
        : "r"(a0), "r"(a1), "r"(a2), "r"(a3),
          "r"(b0), "r"(b1),
          "f"(d0), "f"(d1), "f"(d2), "f"(d3),
          "r"(sfa), "h"(BYTE_ID_A), "h"(static_cast<uint16_t>(0u)),
          "r"(sfb), "h"(BYTE_ID_B), "h"(static_cast<uint16_t>(0u))
    );
#else
    (void)d0; (void)d1; (void)d2; (void)d3;
    (void)a0; (void)a1; (void)a2; (void)a3;
    (void)b0; (void)b1; (void)sfa; (void)sfb;
#endif
}

/* 4.3 Native sm_121a Lossless BF16 x BF16 -> FP32 MMA (107.06 TFLOPS @ 2.20 GHz) */
__device__ __forceinline__ void mma_m16n8k16_bf16(
    float& d0, float& d1, float& d2, float& d3,
    uint32_t a0, uint32_t a1, uint32_t a2, uint32_t a3,
    uint32_t b0, uint32_t b1)
{
#if defined(__CUDA_ARCH__) && (__CUDA_ARCH__ >= 800)
    asm volatile(
        "mma.sync.aligned.m16n8k16.row.col.f32.bf16.bf16.f32 "
        "{%0, %1, %2, %3}, {%4, %5, %6, %7}, {%8, %9}, {%10, %11, %12, %13};\n"
        : "+f"(d0), "+f"(d1), "+f"(d2), "+f"(d3)
        : "r"(a0), "r"(a1), "r"(a2), "r"(a3),
          "r"(b0), "r"(b1),
          "f"(d0), "f"(d1), "f"(d2), "f"(d3)
    );
#else
    (void)d0; (void)d1; (void)d2; (void)d3;
    (void)a0; (void)a1; (void)a2; (void)a3;
    (void)b0; (void)b1;
#endif
}

/* 4.4 Full-Warp FP32 Amax via redux.sync.max.u32 + Hardware PTX 9.1/9.2 Conversions */
__device__ __forceinline__ float warp_amax_f32(float v) {
    const uint32_t ab = __float_as_uint(fabsf(v));
    /* If any lane is NaN (> 0x7F800000u), propagate canonical quiet NaN */
    if (__any_sync(0xFFFFFFFFu, ab > 0x7F800000u)) {
        return __uint_as_float(0x7FC00000u);
    }
#if defined(__CUDA_ARCH__) && (__CUDA_ARCH__ >= 800)
    uint32_t max_bits = 0u;
    asm("redux.sync.max.u32 %0, %1, 0xffffffff;" : "=r"(max_bits) : "r"(ab));
    return __uint_as_float(max_bits);
#else
    float amax = __uint_as_float(ab);
    #pragma unroll
    for (int off = 16; off > 0; off >>= 1) {
        amax = fmaxf(amax, __shfl_xor_sync(0xFFFFFFFFu, amax, off));
    }
    return amax;
#endif
}

__device__ __forceinline__ float warp_sum_f32(float v) {
    #pragma unroll
    for (int off = 16; off > 0; off >>= 1) {
        v += __shfl_xor_sync(0xFFFFFFFFu, v, off);
    }
    return v;
}

// All row RMSNorm producers use the same fixed 256-thread reduction tree.
__device__ __forceinline__ float inv_rms_256(float sq, uint32_t dim, float eps) {
    __shared__ float sm_wsq[8];
    __shared__ float sm_inv_rms;
    const uint32_t warp_id = threadIdx.x >> 5u;
    const uint32_t lane    = threadIdx.x & 31u;
    sq = warp_sum_f32(sq);
    if (lane == 0u) sm_wsq[warp_id] = sq;
    __syncthreads();
    if (warp_id == 0u) {
        float tot = (lane < 8u) ? sm_wsq[lane] : 0.0f;
        tot = warp_sum_f32(tot);
        if (lane == 0u) sm_inv_rms = rsqrtf((tot / static_cast<float>(dim)) + eps);
    }
    __syncthreads();
    return sm_inv_rms;
}

__device__ __forceinline__ float warp_max_f32(float v) {
    #pragma unroll
    for (int off = 16; off > 0; off >>= 1) {
        v = fmaxf(v, __shfl_xor_sync(0xFFFFFFFFu, v, off));
    }
    return v;
}

/* 0-ULP match to s16::ue8m0_t::from_amax_for_e4m3 using PTX 9.1/9.2 cvt.rp.ue8m0x2.f32 */
__device__ __forceinline__ uint8_t ue8m0_from_amax_e4m3_ptx(float amax) {
    const uint32_t u = __float_as_uint(fabsf(amax));
    if (u >= 0x7F800000u) return 0xFFu;
    const float raw = __uint_as_float(u) * (1.0f / 448.0f);
#if S16_DEV_HAS_PTX92_CVT
    const uint32_t ru = __float_as_uint(raw);
    if (ru >= 0x00800000u && ru <= 0x7E800000u) {
        uint16_t sf = 0u;
        asm("cvt.rp.ue8m0x2.f32 %0, %1, %2;" : "=h"(sf) : "f"(raw), "f"(raw));
        return static_cast<uint8_t>(sf & 0xFFu);
    }
#endif
    return ue8m0_t::ceil_pow2(raw).bits;
}

/* Packed BF16x2 * inv_scale -> saturating E4M3x2 via PTX 9.1/9.2 cvt.rn.satfinite.e4m3x2.bf16x2 */
__device__ __forceinline__ uint16_t bf16x2_scale_to_e4m3x2_ptx(
    uint32_t bf16x2_bits,
    uint8_t ue8m0_scale)
{
    if (ue8m0_scale == 0xFFu) {
        return 0x7F7Fu;
    }
#if S16_DEV_HAS_PTX92_CVT
    if (ue8m0_scale >= 1u && ue8m0_scale <= 253u) {
        const uint32_t inv_exp = 254u - static_cast<uint32_t>(ue8m0_scale);
        const uint32_t inv_bf2 = (inv_exp << 7u) | (inv_exp << 23u);
        uint16_t out16 = 0u;
        asm(
            "{\n\t"
            ".reg .b32 y;\n\t"
            "mul.rn.bf16x2 y, %1, %2;\n\t"
            "cvt.rn.satfinite.e4m3x2.bf16x2 %0, y;\n\t"
            "}"
            : "=h"(out16)
            : "r"(bf16x2_bits), "r"(inv_bf2)
        );
        return out16;
    }
#endif
    const float inv_s = ue8m0_inv_scale_f32(ue8m0_scale);
    const bf16_t b0 = dev_bf16_from_bits(static_cast<uint16_t>(bf16x2_bits & 0xFFFFu));
    const bf16_t b1 = dev_bf16_from_bits(static_cast<uint16_t>(bf16x2_bits >> 16u));
    const uint8_t e0 = fp8_e4m3_t::from_float_sat(b0.to_float() * inv_s).bits;
    const uint8_t e1 = fp8_e4m3_t::from_float_sat(b1.to_float() * inv_s).bits;
    return static_cast<uint16_t>(e0) | (static_cast<uint16_t>(e1) << 8u);
}

/* Single-lane FP32 -> saturating E4M3 via PTX cvt.rn.satfinite.e4m3x2.f32 */
__device__ __forceinline__ uint8_t f32_to_e4m3_rn_sat_ptx(float val) {
#if S16_DEV_HAS_PTX92_CVT
    uint16_t out2 = 0u;
    asm("cvt.rn.satfinite.e4m3x2.f32 %0, %1, %2;" : "=h"(out2) : "f"(0.0f), "f"(val));
    return static_cast<uint8_t>(out2 & 0xFFu);
#else
    return fp8_e4m3_t::from_float_sat(val).bits;
#endif
}

/* Warp-cooperative block-32 dynamic MXFP8 quantizer (32 lanes = 1 block of 32 elements) */
__device__ __forceinline__ void warp_quantize_block32_mxfp8(
    float lane_val,
    uint8_t& out_lane_e4m3,
    uint8_t& out_block_ue8m0)
{
    const float amax = warp_amax_f32(lane_val);
    const uint8_t sc = ue8m0_from_amax_e4m3_ptx(amax);
    out_block_ue8m0 = sc;
    if (sc == 0xFFu) {
        out_lane_e4m3 = 0x7Fu;
        return;
    }
    const float inv_s = ue8m0_inv_scale_f32(sc);
    out_lane_e4m3 = f32_to_e4m3_rn_sat_ptx(lane_val * inv_s);
}

/* Quad-vectorized (4 lanes x uint4 = 32 BF16s, 8 blocks/warp = 256 BF16s/pass) MXFP8 quantizer */
__device__ __forceinline__ void quad_quantize_8x_block32_bf16_to_mxfp8(
    const uint4& v_bf16x8,
    uint2& out_e4m3x8,
    uint8_t& out_ue8m0)
{
    const float f0 = dev_bf16_from_bits(static_cast<uint16_t>(v_bf16x8.x & 0xFFFFu)).to_float();
    const float f1 = dev_bf16_from_bits(static_cast<uint16_t>(v_bf16x8.x >> 16u)).to_float();
    const float f2 = dev_bf16_from_bits(static_cast<uint16_t>(v_bf16x8.y & 0xFFFFu)).to_float();
    const float f3 = dev_bf16_from_bits(static_cast<uint16_t>(v_bf16x8.y >> 16u)).to_float();
    const float f4 = dev_bf16_from_bits(static_cast<uint16_t>(v_bf16x8.z & 0xFFFFu)).to_float();
    const float f5 = dev_bf16_from_bits(static_cast<uint16_t>(v_bf16x8.z >> 16u)).to_float();
    const float f6 = dev_bf16_from_bits(static_cast<uint16_t>(v_bf16x8.w & 0xFFFFu)).to_float();
    const float f7 = dev_bf16_from_bits(static_cast<uint16_t>(v_bf16x8.w >> 16u)).to_float();

    float amax = fmaxf(fmaxf(fmaxf(fabsf(f0), fabsf(f1)), fmaxf(fabsf(f2), fabsf(f3))),
                       fmaxf(fmaxf(fabsf(f4), fabsf(f5)), fmaxf(fabsf(f6), fabsf(f7))));
    amax = fmaxf(amax, __shfl_xor_sync(0xFFFFFFFFu, amax, 1));
    amax = fmaxf(amax, __shfl_xor_sync(0xFFFFFFFFu, amax, 2));

    const uint8_t sc = ue8m0_from_amax_e4m3_ptx(amax);
    out_ue8m0 = sc;
    if (sc == 0xFFu) {
        out_e4m3x8 = make_uint2(0x7F7F7F7Fu, 0x7F7F7F7Fu);
        return;
    }
    const float inv_s = ue8m0_inv_scale_f32(sc);
#if S16_DEV_HAS_PTX92_CVT
    uint16_t p01 = 0u, p23 = 0u, p45 = 0u, p67 = 0u;
    asm("cvt.rn.satfinite.e4m3x2.f32 %0, %1, %2;" : "=h"(p01) : "f"(f1 * inv_s), "f"(f0 * inv_s));
    asm("cvt.rn.satfinite.e4m3x2.f32 %0, %1, %2;" : "=h"(p23) : "f"(f3 * inv_s), "f"(f2 * inv_s));
    asm("cvt.rn.satfinite.e4m3x2.f32 %0, %1, %2;" : "=h"(p45) : "f"(f5 * inv_s), "f"(f4 * inv_s));
    asm("cvt.rn.satfinite.e4m3x2.f32 %0, %1, %2;" : "=h"(p67) : "f"(f7 * inv_s), "f"(f6 * inv_s));
    out_e4m3x8 = make_uint2(
        static_cast<uint32_t>(p01) | (static_cast<uint32_t>(p23) << 16u),
        static_cast<uint32_t>(p45) | (static_cast<uint32_t>(p67) << 16u));
#else
    const uint32_t w0 = static_cast<uint32_t>(fp8_e4m3_t::from_float_sat(f0 * inv_s).bits)
                      | (static_cast<uint32_t>(fp8_e4m3_t::from_float_sat(f1 * inv_s).bits) << 8u)
                      | (static_cast<uint32_t>(fp8_e4m3_t::from_float_sat(f2 * inv_s).bits) << 16u)
                      | (static_cast<uint32_t>(fp8_e4m3_t::from_float_sat(f3 * inv_s).bits) << 24u);
    const uint32_t w1 = static_cast<uint32_t>(fp8_e4m3_t::from_float_sat(f4 * inv_s).bits)
                      | (static_cast<uint32_t>(fp8_e4m3_t::from_float_sat(f5 * inv_s).bits) << 8u)
                      | (static_cast<uint32_t>(fp8_e4m3_t::from_float_sat(f6 * inv_s).bits) << 16u)
                      | (static_cast<uint32_t>(fp8_e4m3_t::from_float_sat(f7 * inv_s).bits) << 24u);
    out_e4m3x8 = make_uint2(w0, w1);
#endif
}

// One contiguous block per full warp, starting at a multiple of 32.
// Match quad_quantize_8x_block32_bf16_to_mxfp8 after the BF16 rounding
// boundary. Its fmaxf tree ignores individual NaNs, unlike warp_amax_f32.
__device__ __forceinline__ void warp_store_bf16_mxfp8_rm(
    bf16_t value, fp8_e4m3_t* out_fp8, ue8m0_t* out_sc,
    size_t row, uint32_t col, uint32_t width)
{
    const float x = value.to_float();
#if defined(__CUDA_ARCH__) && (__CUDA_ARCH__ >= 800)
    // NaN sorts below every magnitude. An all-NaN block reduces to -1,
    // which reinterprets as NaN for the scale conversion.
    const uint32_t mag = __float_as_uint(fabsf(x));
    const uint32_t key = mag > 0x7f800000u ? 0xffffffffu : mag;
    uint32_t bits;
    asm("redux.sync.max.s32 %0, %1, 0xffffffff;" : "=r"(bits) : "r"(key));
    const float amax = __uint_as_float(bits);
#else
    const float amax = warp_max_f32(fabsf(x));
#endif
    const uint8_t sc = ue8m0_from_amax_e4m3_ptx(amax);
    const uint8_t q = sc == 0xffu ? uint8_t{0x7fu} :
        f32_to_e4m3_rn_sat_ptx(x * ue8m0_inv_scale_f32(sc));
    out_fp8[row * width + col] = dev_fp8_from_bits(q);
    if ((col & 31u) == 0u) {
        const uint32_t blocks = width >> 5u;
        const size_t stride = dev_padded_k_blocks_4(blocks);
        ue8m0_t* scales = out_sc + row * stride;
        scales[col >> 5u] = dev_ue8m0_from_bits(sc);
        if (col + 32u == width)
            for (size_t i = blocks; i < stride; ++i) scales[i] = dev_ue8m0_from_bits(0x7fu);
    }
}

/* 4.5 Programmatic Dependent Launch (PDL: griddepcontrol) */
template <bool USE_PDL>
__device__ __forceinline__ void pdl_wait() {
    if constexpr (USE_PDL) {
#if S16_DEV_HAS_SM90_PLUS && !defined(S16_DIRECT_DEVICE)
        asm volatile("griddepcontrol.wait;" ::: "memory");
#endif
    }
}

template <bool USE_PDL>
__device__ __forceinline__ void pdl_launch_dependents() {
    if constexpr (USE_PDL) {
#if S16_DEV_HAS_SM90_PLUS && !defined(S16_DIRECT_DEVICE)
        asm volatile("griddepcontrol.launch_dependents;" ::: "memory");
#endif
    }
}

/* 4.6 GB10 24 MiB L2 Cache Residency Policies, Discard & Prefetch */
__device__ __forceinline__ uint64_t l2_policy_evict_first() {
#if S16_DEV_HAS_SM90_PLUS
    uint64_t pol = 0ULL;
    asm volatile("createpolicy.fractional.L2::evict_first.b64 %0, 1.0;" : "=l"(pol));
    return pol;
#else
    return 0ULL;
#endif
}

__device__ __forceinline__ uint64_t l2_policy_evict_last() {
#if S16_DEV_HAS_SM90_PLUS
    uint64_t pol = 0ULL;
    asm volatile("createpolicy.fractional.L2::evict_last.b64 %0, 1.0;" : "=l"(pol));
    return pol;
#else
    return 0ULL;
#endif
}

__device__ __forceinline__ uint4 ld_global_u4_pol(const uint4* ptr, uint64_t pol) {
#if S16_DEV_HAS_SM90_PLUS
    uint4 v;
    asm volatile("ld.global.L2::cache_hint.v4.u32 {%0, %1, %2, %3}, [%4], %5;"
                 : "=r"(v.x), "=r"(v.y), "=r"(v.z), "=r"(v.w)
                 : "l"(ptr), "l"(pol));
    return v;
#else
    (void)pol;
    return __ldg(ptr);
#endif
}

__device__ __forceinline__ void st_global_u4_pol(uint4* ptr, uint4 v, uint64_t pol) {
#if S16_DEV_HAS_SM90_PLUS
    asm volatile("st.global.L2::cache_hint.v4.u32 [%0], {%1, %2, %3, %4}, %5;"
                 :: "l"(ptr), "r"(v.x), "r"(v.y), "r"(v.z), "r"(v.w), "l"(pol) : "memory");
#else
    (void)pol;
    *ptr = v;
#endif
}

/* Discards a 128B dirty temporary scratch cacheline in L2 (prevents LPDDR5x writeback!) */
__device__ __forceinline__ void discard_global_l2_128(void* aligned_128b_ptr) {
#if defined(__CUDA_ARCH__) && (__CUDA_ARCH__ >= 800)
    asm volatile("discard.global.L2 [%0], 128;" :: "l"(aligned_128b_ptr) : "memory");
#else
    (void)aligned_128b_ptr;
#endif
}

/* Wait-warp L2 prefetch of upcoming layer weights during RDMA ring polling */
__device__ __forceinline__ void prefetch_global_l2(const void* ptr) {
#if defined(__CUDA_ARCH__) && (__CUDA_ARCH__ >= 800)
    asm volatile("prefetch.global.L2 [%0];" :: "l"(ptr));
#else
    (void)ptr;
#endif
}

/* 4.7 Hardware 2D TMA (cp.async.bulk.tensor.2d + mbarrier) */
__device__ __forceinline__ void tma_mbar_init(uint64_t* smem_mbar, uint32_t arrive_count) {
#if S16_DEV_HAS_SM90_PLUS
    const uint32_t addr = static_cast<uint32_t>(__cvta_generic_to_shared(smem_mbar));
    asm volatile("mbarrier.init.shared::cta.b64 [%0], %1;\n" :: "r"(addr), "r"(arrive_count) : "memory");
#else
    (void)smem_mbar; (void)arrive_count;
#endif
}

__device__ __forceinline__ void tma_mbar_arrive_expect_tx(uint64_t* smem_mbar, uint32_t tx_bytes) {
#if S16_DEV_HAS_SM90_PLUS
    const uint32_t addr = static_cast<uint32_t>(__cvta_generic_to_shared(smem_mbar));
    asm volatile("mbarrier.arrive.expect_tx.release.cta.shared::cta.b64 _, [%0], %1;\n"
                 :: "r"(addr), "r"(tx_bytes) : "memory");
#else
    (void)smem_mbar; (void)tx_bytes;
#endif
}

__device__ __forceinline__ void tma_mbar_wait_parity(uint64_t* smem_mbar, uint32_t phase_parity) {
#if S16_DEV_HAS_SM90_PLUS
    const uint32_t addr = static_cast<uint32_t>(__cvta_generic_to_shared(smem_mbar));
    asm volatile(
        "{\n\t"
        ".reg .pred P_DONE;\n\t"
        "S16_TMA_WAIT_%=:\n\t"
        "mbarrier.try_wait.parity.acquire.cta.shared::cta.b64 P_DONE, [%0], %1;\n\t"
        "@!P_DONE bra S16_TMA_WAIT_%=;\n\t"
        "}"
        :: "r"(addr), "r"(phase_parity) : "memory");
#else
    (void)smem_mbar; (void)phase_parity;
#endif
}

__device__ __forceinline__ void tma_fence_proxy_async_shared() {
#if S16_DEV_HAS_SM90_PLUS
    asm volatile("fence.proxy.async.shared::cta;\n" ::: "memory");
#endif
}

__device__ __forceinline__ void tma_cp_async_bulk_2d(
    void* smem_dst,
    const CUtensorMap* tensor_map,
    int32_t coord_x,
    int32_t coord_y,
    uint64_t* smem_mbar,
    uint64_t l2_cache_hint)
{
#if S16_DEV_HAS_SM90_PLUS
    const uint32_t saddr = static_cast<uint32_t>(__cvta_generic_to_shared(smem_dst));
    const uint32_t maddr = static_cast<uint32_t>(__cvta_generic_to_shared(smem_mbar));
    asm volatile(
        "cp.async.bulk.tensor.2d.shared::cta.global.tile.mbarrier::complete_tx::bytes.L2::cache_hint "
        "[%0], [%1, {%2, %3}], [%4], %5;\n"
        :: "r"(saddr), "l"(tensor_map), "r"(coord_x), "r"(coord_y), "r"(maddr), "l"(l2_cache_hint)
        : "memory");
#else
    (void)smem_dst; (void)tensor_map; (void)coord_x; (void)coord_y;
    (void)smem_mbar; (void)l2_cache_hint;
#endif
}

/* Dynamic zero-link-dep loader for cuTensorMapEncodeTiled */
inline bool encode_tma_2d_u8_map(
    CUtensorMap& out_map,
    const void* global_ptr,
    uint64_t dim0_bytes,
    uint64_t dim1_rows,
    uint64_t stride0_bytes,
    uint32_t box0_bytes,
    uint32_t box1_rows,
    CUtensorMapSwizzle swizzle = CU_TENSOR_MAP_SWIZZLE_128B,
    CUtensorMapL2promotion l2_promo = CU_TENSOR_MAP_L2_PROMOTION_L2_128B) noexcept
{
    if (!global_ptr || dim0_bytes == 0u || dim1_rows == 0u) return false;
    const uintptr_t addr = reinterpret_cast<uintptr_t>(global_ptr);
    if ((addr & 15u) != 0u || (stride0_bytes & 15u) != 0u) return false;

    void* sym = nullptr;
    cudaDriverEntryPointQueryResult qres{};
    if (cudaGetDriverEntryPointByVersion(
            "cuTensorMapEncodeTiled", &sym, 12000, cudaEnableDefault, &qres) != cudaSuccess ||
        !sym) {
        return false;
    }
    auto fn = reinterpret_cast<PFN_cuTensorMapEncodeTiled_v12000>(sym);
    cuuint64_t gdim[2] = {static_cast<cuuint64_t>(dim0_bytes), static_cast<cuuint64_t>(dim1_rows)};
    cuuint64_t gstr[1] = {static_cast<cuuint64_t>(stride0_bytes)};
    cuuint32_t bdim[2] = {static_cast<cuuint32_t>(box0_bytes), static_cast<cuuint32_t>(box1_rows)};
    cuuint32_t estr[2] = {1u, 1u};
    return fn(&out_map,
              CU_TENSOR_MAP_DATA_TYPE_UINT8,
              2u,
              const_cast<void*>(global_ptr),
              gdim, gstr, bdim, estr,
              CU_TENSOR_MAP_INTERLEAVE_NONE,
              swizzle,
              l2_promo,
              CU_TENSOR_MAP_FLOAT_OOB_FILL_NONE) == CUDA_SUCCESS;
}

/* 4.8 Coherent HOST_NUMA System-Atomics, L1-Bypass __ldcv & Globaltimer Watchdog
 *     SAFETY RULE: NEVER ring ConnectX-7 NIC MMIO registers from GPU kernels! */

__device__ __forceinline__ uint64_t read_globaltimer_ns() {
#if defined(__CUDA_ARCH__)
    uint64_t ns = 0ULL;
    asm volatile("mov.u64 %0, %%globaltimer;" : "=l"(ns));
    return ns;
#else
    return 0ULL;
#endif
}

__device__ __forceinline__ void sys_store_release_u64(uint64_t* addr, uint64_t val) {
#if defined(__CUDA_ARCH__)
    __threadfence_system();
    asm volatile("st.release.sys.global.u64 [%0], %1;" :: "l"(addr), "l"(val) : "memory");
#else
    *addr = val;
#endif
}

__device__ __forceinline__ uint64_t sys_load_acquire_u64(const uint64_t* addr) {
#if defined(__CUDA_ARCH__)
    uint64_t val = 0ULL;
    asm volatile("ld.acquire.sys.global.u64 %0, [%1];" : "=l"(val) : "l"(addr) : "memory");
    return val;
#else
    return *addr;
#endif
}

__device__ __forceinline__ uint32_t ldcv_u32(const uint32_t* addr) {
#if defined(__CUDA_ARCH__)
    uint32_t val = 0u;
    asm volatile("ld.global.cv.u32 %0, [%1];" : "=r"(val) : "l"(addr));
    return val;
#else
    return *addr;
#endif
}

__device__ __forceinline__ uint4 ldcv_u4(const uint4* addr) {
#if defined(__CUDA_ARCH__)
    uint4 v;
    asm volatile("ld.global.cv.v4.u32 {%0, %1, %2, %3}, [%4];"
                 : "=r"(v.x), "=r"(v.y), "=r"(v.z), "=r"(v.w)
                 : "l"(addr));
    return v;
#else
    return *addr;
#endif
}

/* GPU-scope acquire-release CTA completion counter for 2-wave Wormhole epilogues */
__device__ __forceinline__ bool is_last_cta_arriving_gpu(uint32_t* counter, uint32_t expected_ctas) {
#if defined(__CUDA_ARCH__)
    uint32_t prev = 0u;
    asm volatile("atom.acq_rel.gpu.global.add.u32 %0, [%1], 1;"
                 : "=r"(prev) : "l"(counter) : "memory");
#else
    const uint32_t prev = (*counter)++;
#endif
    if (prev + 1u != expected_ctas) {
        return false;
    }
    *counter = 0u;
    return true;
}

/* Polls HOST_NUMA sequence flag with bounded globaltimer watchdog (latches GpuDirectFaultLatch
 * on timeout instead of hanging GPU!) while helper warps prefetch upcoming weights into L2! */
__device__ __forceinline__ bool wait_host_numa_seq_or_latch(
    GpuDirectRingControl* ring_ctrl,
    const uint64_t* target_seq_addr,
    uint64_t expected_seq,
    uint32_t peer_rank,
    uint32_t rail_idx,
    const uint8_t* prefetch_weight_base = nullptr,
    size_t prefetch_weight_bytes = 0u)
{
    if (sys_load_acquire_u64(reinterpret_cast<const uint64_t*>(&ring_ctrl->fault.status)) != 0ULL) {
        /* Check 32-bit status word cleanly */
        if (*reinterpret_cast<const volatile uint32_t*>(&ring_ctrl->fault.status) !=
            static_cast<uint32_t>(RingFaultStatus::kOk)) {
            return false;
        }
    }
    const uint32_t warp_id = threadIdx.x >> 5u;
    const uint32_t lane    = threadIdx.x & 31u;

    /* Helper warps (warp_id >= 1) stream read-only prefetch.global.L2 while warp 0 polls */
    if (warp_id > 0u && prefetch_weight_base != nullptr && prefetch_weight_bytes > 0u) {
        const uint32_t num_helper_threads = (blockDim.x > 32u) ? (blockDim.x - 32u) : 1u;
        const uint32_t helper_tid = threadIdx.x - 32u;
        const size_t stride = static_cast<size_t>(num_helper_threads) * 128u;
        for (size_t off = static_cast<size_t>(helper_tid) * 128u;
             off < prefetch_weight_bytes;
             off += stride) {
            prefetch_global_l2(prefetch_weight_base + off);
            if ((off & 0x3FFFu) == 0u && sys_load_acquire_u64(target_seq_addr) >= expected_seq) {
                break;
            }
        }
    }

    if (warp_id == 0u && lane == 0u) {
        const uint64_t timeout_ns =
            (ring_ctrl->fault.timeout_ns > 0ULL) ? ring_ctrl->fault.timeout_ns : kDefaultRingTimeoutNs;
        const uint64_t t_start = read_globaltimer_ns();
        while (sys_load_acquire_u64(target_seq_addr) < expected_seq) {
            if (*reinterpret_cast<const volatile uint32_t*>(&ring_ctrl->fault.status) !=
                static_cast<uint32_t>(RingFaultStatus::kOk)) {
                break;
            }
            if ((read_globaltimer_ns() - t_start) > timeout_ns) {
                // Share first-fault ownership with the CPU proxy and CQ pollers.
#if defined(__CUDA_ARCH__)
                if (atomicCAS_system(&ring_ctrl->fault.fault_claimed, 0u, 1u) != 0u) break;
#else
                if (__atomic_exchange_n(&ring_ctrl->fault.fault_claimed, 1u, __ATOMIC_ACQ_REL)) break;
#endif
                ring_ctrl->fault.fault_rank = peer_rank;
                ring_ctrl->fault.fault_rail = rail_idx;
                ring_ctrl->fault.fault_seq  = expected_seq;
                __threadfence_system();
                *reinterpret_cast<volatile uint32_t*>(&ring_ctrl->fault.status) =
                    static_cast<uint32_t>(RingFaultStatus::kTimeout);
                __threadfence_system();
                break;
            }
#if (defined(__CUDA_ARCH__) && (__CUDA_ARCH__ >= 700)) || defined(S16_HOST_CUDA_SYNTAX_CHECK)
            __nanosleep(64u);
#endif
        }
    }
    __syncthreads();
    return *reinterpret_cast<const volatile uint32_t*>(&ring_ctrl->fault.fault_claimed) == 0u &&
           *reinterpret_cast<const volatile uint32_t*>(&ring_ctrl->fault.status) ==
               static_cast<uint32_t>(RingFaultStatus::kOk);
}

#endif /* S16_CUDA_DEVICE_COMPILATION */

} // namespace s16::sm121

#endif /* S16_PTX_SM121_CUH_ */
