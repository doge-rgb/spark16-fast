#ifndef S16_TYPES_HPP_
#define S16_TYPES_HPP_

#include <algorithm>
#include <array>
#include <bit>
#include <cmath>
#include <cstddef>
#include <cstdint>
#include <cstring>
#include <limits>
#include <vector>

#ifdef __CUDACC__
#define S16_HOST_DEVICE __host__ __device__
#else
#define S16_HOST_DEVICE
#endif

namespace s16 {

S16_HOST_DEVICE inline uint32_t f32_to_bits_hd(float f) noexcept {
#if defined(__CUDA_ARCH__)
    return __float_as_uint(f);
#else
    return std::bit_cast<uint32_t>(f);
#endif
}

S16_HOST_DEVICE inline float bits_to_f32_hd(uint32_t u) noexcept {
#if defined(__CUDA_ARCH__)
    return __uint_as_float(u);
#else
    return std::bit_cast<float>(u);
#endif
}

/* ============================================================================
 * 1. IEEE 754 BFloat16 (Round-to-Nearest-Even)
 * ============================================================================ */

struct bf16_t {
    uint16_t bits;

    constexpr bf16_t() noexcept = default;
    S16_HOST_DEVICE constexpr explicit bf16_t(uint16_t raw_bits) noexcept : bits(raw_bits) {}

    S16_HOST_DEVICE static constexpr bf16_t from_bits(uint16_t raw_bits) noexcept {
        return bf16_t{raw_bits};
    }

    S16_HOST_DEVICE static inline bf16_t from_float(float f) noexcept {
        const uint32_t u = f32_to_bits_hd(f);
        /* NaN: exp == 0xFF and mantissa != 0 -> force quiet NaN bit 0x0040 */
        if (((u & 0x7F800000u) == 0x7F800000u) && ((u & 0x007FFFFFu) != 0u)) {
            return bf16_t{static_cast<uint16_t>((u >> 16u) | 0x0040u)};
        }
        /* IEEE 754 Round-to-Nearest-Even (ties to even LSB of bit 16) */
        const uint32_t lsb = (u >> 16u) & 1u;
        const uint32_t round_bias = 0x00007FFFu + lsb;
        return bf16_t{static_cast<uint16_t>((u + round_bias) >> 16u)};
    }

    S16_HOST_DEVICE inline float to_float() const noexcept {
        const uint32_t u = static_cast<uint32_t>(bits) << 16u;
        return bits_to_f32_hd(u);
    }

    S16_HOST_DEVICE constexpr bool operator==(const bf16_t& o) const noexcept { return bits == o.bits; }
    S16_HOST_DEVICE constexpr bool operator!=(const bf16_t& o) const noexcept { return bits != o.bits; }
};
static_assert(sizeof(bf16_t) == 2, "bf16_t must be 2 bytes");
static_assert(alignof(bf16_t) == 2, "bf16_t must be 2-byte aligned");

/* ============================================================================
 * 2. OCP FP8 E4M3FN (Saturating RNE, bias = 7, max finite = +-448.0, NaN = 0x7F/0xFF)
 * ============================================================================ */

struct fp8_e4m3_t {
    uint8_t bits;

    static constexpr float kMaxFinite = 448.0f;

    constexpr fp8_e4m3_t() noexcept = default;
    S16_HOST_DEVICE constexpr explicit fp8_e4m3_t(uint8_t raw_bits) noexcept : bits(raw_bits) {}

    S16_HOST_DEVICE static constexpr fp8_e4m3_t from_bits(uint8_t raw_bits) noexcept {
        return fp8_e4m3_t{raw_bits};
    }

    S16_HOST_DEVICE constexpr bool is_nan() const noexcept {
        return (bits & 0x7Fu) == 0x7Fu;
    }

    S16_HOST_DEVICE inline float to_float() const noexcept {
        const uint32_t sign = (static_cast<uint32_t>(bits) >> 7u) & 1u;
        const uint32_t exp  = (static_cast<uint32_t>(bits) >> 3u) & 0xFu;
        const uint32_t mant = static_cast<uint32_t>(bits) & 0x7u;

        if (exp == 0xFu && mant == 0x7u) {
            const uint32_t qnan = (sign << 31u) | 0x7FC00000u;
            return bits_to_f32_hd(qnan);
        }
        if (exp == 0u) {
            /* Subnormal: (-1)^sign * (mant / 8) * 2^-6 = mant * 2^-9 */
            if (mant == 0u) {
                return bits_to_f32_hd(sign << 31u);
            }
            const float val = static_cast<float>(mant) * (1.0f / 512.0f);
            return sign ? -val : val;
        }
        /* Normal: exp in 1..15 -> FP32 biased exp = (exp - 7) + 127 = exp + 120 */
        const uint32_t f32_bits = (sign << 31u) | ((exp + 120u) << 23u) | (mant << 20u);
        return bits_to_f32_hd(f32_bits);
    }

    S16_HOST_DEVICE static inline fp8_e4m3_t from_float_sat(float x) noexcept {
        const uint32_t u = f32_to_bits_hd(x);
        const uint8_t sign = static_cast<uint8_t>((u >> 24u) & 0x80u);
        const uint32_t abs_u = u & 0x7FFFFFFFu;

        /* NaN -> preserve sign bit in 0x7F / 0xFF */
        if (abs_u > 0x7F800000u) {
            return fp8_e4m3_t{static_cast<uint8_t>(sign | 0x7Fu)};
        }
        /* Saturate Inf and values >= 448.0f (0x43E00000) to +-448.0 (0x7E / 0xFE) */
        const float ax = bits_to_f32_hd(abs_u);
        if (ax >= kMaxFinite) {
            return fp8_e4m3_t{static_cast<uint8_t>(sign | 0x7Eu)};
        }
        /* Subnormal region: ax < 2^-6 = 0.015625f */
        if (ax < 0.015625f) {
            /* Scale by 2^9 = 512.0f and apply exact IEEE RNE */
            const float scaled = ax * 512.0f;
#if defined(__CUDA_ARCH__)
            const float fl = floorf(scaled);
#else
            const float fl = std::floor(scaled);
#endif
            const float diff = scaled - fl;
            uint32_t m = static_cast<uint32_t>(fl);
            if (diff > 0.5f || (diff == 0.5f && ((m & 1u) != 0u))) {
                ++m;
            }
            if (m >= 8u) {
                /* Rounded up to smallest normal 2^-6 (exp=1, mant=0 -> 0x08) */
                return fp8_e4m3_t{static_cast<uint8_t>(sign | 0x08u)};
            }
            return fp8_e4m3_t{static_cast<uint8_t>(sign | static_cast<uint8_t>(m))};
        }

        /* Normal region: 2^-6 <= ax < 448.0 -> f32_exp in [121..135] */
        const int32_t f32_exp = static_cast<int32_t>((abs_u >> 23u) & 0xFFu);
        const uint32_t f32_mant = abs_u & 0x007FFFFFu;
        int32_t e4 = f32_exp - 120; /* in [1..15] */

        /* Round 23-bit mantissa down to 3 bits (drop bottom 20 bits) with RNE */
        uint32_t m3 = f32_mant >> 20u;
        const uint32_t rem = f32_mant & 0x000FFFFFu;
        const uint32_t half = 0x00080000u;
        if (rem > half || (rem == half && ((m3 & 1u) != 0u))) {
            ++m3;
            if (m3 == 8u) {
                m3 = 0u;
                ++e4;
            }
        }
        if (e4 > 15 || (e4 == 15 && m3 >= 7u)) {
            return fp8_e4m3_t{static_cast<uint8_t>(sign | 0x7Eu)};
        }
        return fp8_e4m3_t{static_cast<uint8_t>(sign | (static_cast<uint8_t>(e4) << 3u) |
                                               static_cast<uint8_t>(m3))};
    }

    S16_HOST_DEVICE constexpr bool operator==(const fp8_e4m3_t& o) const noexcept { return bits == o.bits; }
    S16_HOST_DEVICE constexpr bool operator!=(const fp8_e4m3_t& o) const noexcept { return bits != o.bits; }
};
static_assert(sizeof(fp8_e4m3_t) == 1, "fp8_e4m3_t must be 1 byte");

/* ============================================================================
 * 3. OCP UE8M0 Power-of-Two Block-32 Scale (2^(e - 127), 0xFF = NaN)
 * ============================================================================ */

struct ue8m0_t {
    uint8_t bits;

    constexpr ue8m0_t() noexcept = default;
    S16_HOST_DEVICE constexpr explicit ue8m0_t(uint8_t raw_bits) noexcept : bits(raw_bits) {}

    S16_HOST_DEVICE static constexpr ue8m0_t from_bits(uint8_t raw_bits) noexcept {
        return ue8m0_t{raw_bits};
    }

    S16_HOST_DEVICE constexpr bool is_nan() const noexcept {
        return bits == 0xFFu;
    }

    S16_HOST_DEVICE inline float to_float() const noexcept {
        if (bits == 0xFFu) {
            return bits_to_f32_hd(0x7FC00000u);
        }
        if (bits == 0x00u) {
            /* Exact 2^-127 in IEEE 754 FP32 subnormal form (0x00400000) */
            return bits_to_f32_hd(0x00400000u);
        }
        return bits_to_f32_hd(static_cast<uint32_t>(bits) << 23u);
    }

    /* Matches PTX 9.1/9.2 cvt.rp.ue8m0x2.f32: smallest 2^(e - 127) >= positive_scale */
    S16_HOST_DEVICE static inline ue8m0_t ceil_pow2(float positive_scale) noexcept {
        const uint32_t u = f32_to_bits_hd(positive_scale);
        const uint32_t abs_u = u & 0x7FFFFFFFu;
        if (abs_u >= 0x7F800000u) {
            /* Inf or NaN -> 0xFF */
            return ue8m0_t{0xFFu};
        }
        if (positive_scale <= 0.0f) {
            return ue8m0_t{0x00u};
        }
        /* Smallest UE8M0 value is 2^-127 (0x00400000) */
        if (abs_u <= 0x00400000u) {
            return ue8m0_t{0x00u};
        }
        if (abs_u < 0x00800000u) {
            /* (2^-127, 2^-126] -> 2^-126 (biased exp = 1) */
            return ue8m0_t{0x01u};
        }
        uint32_t exp = (abs_u >> 23u) & 0xFFu; /* 1..254 */
        const uint32_t mant = abs_u & 0x007FFFFFu;
        if (mant != 0u) {
            ++exp;
        }
        if (exp >= 0xFEu) {
            return ue8m0_t{0xFEu};
        }
        return ue8m0_t{static_cast<uint8_t>(exp)};
    }

    S16_HOST_DEVICE static inline ue8m0_t from_amax_for_e4m3(float amax) noexcept {
        const uint32_t abs_u = f32_to_bits_hd(amax) & 0x7FFFFFFFu;
        if (abs_u >= 0x7F800000u) {
            return ue8m0_t{0xFFu};
        }
        return ceil_pow2(bits_to_f32_hd(abs_u) * (1.0f / fp8_e4m3_t::kMaxFinite));
    }

    S16_HOST_DEVICE static inline ue8m0_t from_amax_for_e2m1(float amax) noexcept {
        const uint32_t abs_u = f32_to_bits_hd(amax) & 0x7FFFFFFFu;
        if (abs_u >= 0x7F800000u) {
            return ue8m0_t{0xFFu};
        }
        return ceil_pow2(bits_to_f32_hd(abs_u) * (1.0f / 6.0f));
    }

    S16_HOST_DEVICE constexpr bool operator==(const ue8m0_t& o) const noexcept { return bits == o.bits; }
    S16_HOST_DEVICE constexpr bool operator!=(const ue8m0_t& o) const noexcept { return bits != o.bits; }
};
static_assert(sizeof(ue8m0_t) == 1, "ue8m0_t must be 1 byte");

/* ============================================================================
 * 4. OCP MXFP4 E2M1x2 (16-Entry LUT, Exact RNE Quantizer, Block-32 MXFP4 & MXFP8)
 * ============================================================================ */

inline constexpr std::array<float, 16> kE2M1Lut = {
     0.0f,  0.5f,  1.0f,  1.5f,  2.0f,  3.0f,  4.0f,  6.0f,
    -0.0f, -0.5f, -1.0f, -1.5f, -2.0f, -3.0f, -4.0f, -6.0f
};

struct mxfp4_e2m1x2_t {
    uint8_t bits; /* low nibble = even K index (2*j), high nibble = odd K index (2*j+1) */

    static constexpr float kMaxFinite = 6.0f;

    constexpr mxfp4_e2m1x2_t() noexcept = default;
    S16_HOST_DEVICE constexpr explicit mxfp4_e2m1x2_t(uint8_t raw_bits) noexcept : bits(raw_bits) {}
    S16_HOST_DEVICE constexpr mxfp4_e2m1x2_t(uint8_t even_nibble, uint8_t odd_nibble) noexcept
        : bits(static_cast<uint8_t>((even_nibble & 0x0Fu) | ((odd_nibble & 0x0Fu) << 4u))) {}

    S16_HOST_DEVICE constexpr uint8_t even_nibble() const noexcept { return static_cast<uint8_t>(bits & 0x0Fu); }
    S16_HOST_DEVICE constexpr uint8_t odd_nibble() const noexcept { return static_cast<uint8_t>((bits >> 4u) & 0x0Fu); }

    S16_HOST_DEVICE static constexpr float decode_nibble(uint8_t nib) noexcept {
        constexpr float lut[16] = {
             0.0f,  0.5f,  1.0f,  1.5f,  2.0f,  3.0f,  4.0f,  6.0f,
            -0.0f, -0.5f, -1.0f, -1.5f, -2.0f, -3.0f, -4.0f, -6.0f
        };
        return lut[nib & 0x0Fu];
    }

    S16_HOST_DEVICE inline float decode_even(float scale = 1.0f) const noexcept {
        return decode_nibble(even_nibble()) * scale;
    }

    S16_HOST_DEVICE inline float decode_odd(float scale = 1.0f) const noexcept {
        return decode_nibble(odd_nibble()) * scale;
    }

    /* Matches PTX cvt.rn.satfinite.e2m1x2.f32: exact tie-to-even at all 7 midpoints:
     * 0.25 -> 0.0 (000), 0.75 -> 1.0 (010), 1.25 -> 1.0 (010), 1.75 -> 2.0 (100),
     * 2.50 -> 2.0 (100), 3.50 -> 4.0 (110), 5.00 -> 4.0 (110). */
    S16_HOST_DEVICE static inline uint8_t encode_e2m1_rne(float x) noexcept {
        const uint32_t u = f32_to_bits_hd(x);
        const uint8_t sign = static_cast<uint8_t>((u >> 28u) & 0x08u);
        const uint32_t abs_u = u & 0x7FFFFFFFu;
        if (abs_u > 0x7F800000u) {
            return 0u; /* satfinite maps NaN to +0.0 */
        }
        const float ax = bits_to_f32_hd(abs_u);
        uint8_t mag = 0u;
        if (ax <= 0.25f) {
            mag = 0u; /* 0.0 (even) */
        } else if (ax < 0.75f) {
            mag = 1u; /* 0.5 (odd) */
        } else if (ax <= 1.25f) {
            mag = 2u; /* 1.0 (even) */
        } else if (ax < 1.75f) {
            mag = 3u; /* 1.5 (odd) */
        } else if (ax <= 2.50f) {
            mag = 4u; /* 2.0 (even) */
        } else if (ax < 3.50f) {
            mag = 5u; /* 3.0 (odd) */
        } else if (ax <= 5.00f) {
            mag = 6u; /* 4.0 (even) */
        } else {
            mag = 7u; /* 6.0 (odd, saturating) */
        }
        return static_cast<uint8_t>(sign | mag);
    }

    S16_HOST_DEVICE static inline mxfp4_e2m1x2_t pack_pair_rne(float x_even, float x_odd) noexcept {
        return mxfp4_e2m1x2_t(encode_e2m1_rne(x_even), encode_e2m1_rne(x_odd));
    }

    constexpr bool operator==(const mxfp4_e2m1x2_t& o) const noexcept { return bits == o.bits; }
    constexpr bool operator!=(const mxfp4_e2m1x2_t& o) const noexcept { return bits != o.bits; }
};
static_assert(sizeof(mxfp4_e2m1x2_t) == 1, "mxfp4_e2m1x2_t must be 1 byte");

/* Block-32 MXFP4 quantize & dequantize */
inline void quantize_mxfp4_block32(
    const float in[32],
    mxfp4_e2m1x2_t out_packed[16],
    ue8m0_t& out_scale) noexcept
{
    float amax = 0.0f;
    for (int i = 0; i < 32; ++i) {
        const float a = std::fabs(in[i]);
        if (std::isnan(a)) {
            amax = a;
            break;
        }
        if (a > amax) amax = a;
    }
    out_scale = ue8m0_t::from_amax_for_e2m1(amax);
    if (out_scale.is_nan()) {
        for (int j = 0; j < 16; ++j) out_packed[j] = mxfp4_e2m1x2_t{0u};
        return;
    }
    const float inv_scale = (out_scale.bits == 0u)
                                ? std::ldexp(1.0f, 127)
                                : std::ldexp(1.0f, 127 - static_cast<int>(out_scale.bits));
    for (int j = 0; j < 16; ++j) {
        out_packed[j] = mxfp4_e2m1x2_t::pack_pair_rne(
            in[2 * j] * inv_scale,
            in[2 * j + 1] * inv_scale);
    }
}

inline void dequantize_mxfp4_block32(
    const mxfp4_e2m1x2_t in_packed[16],
    ue8m0_t scale,
    float out[32]) noexcept
{
    const float s = scale.to_float();
    for (int j = 0; j < 16; ++j) {
        out[2 * j]     = in_packed[j].decode_even(s);
        out[2 * j + 1] = in_packed[j].decode_odd(s);
    }
}

/* Block-32 Dynamic MXFP8 (E4M3 + UE8M0) quantize & dequantize */
inline void quantize_mxfp8_block32(
    const float in[32],
    fp8_e4m3_t out_vals[32],
    ue8m0_t& out_scale) noexcept
{
    float amax = 0.0f;
    for (int i = 0; i < 32; ++i) {
        const float a = std::fabs(in[i]);
        if (std::isnan(a)) {
            amax = a;
            break;
        }
        if (a > amax) amax = a;
    }
    out_scale = ue8m0_t::from_amax_for_e4m3(amax);
    if (out_scale.is_nan()) {
        for (int i = 0; i < 32; ++i) out_vals[i] = fp8_e4m3_t{0x7Fu};
        return;
    }
    const float inv_scale = (out_scale.bits == 0u)
                                ? std::ldexp(1.0f, 127)
                                : std::ldexp(1.0f, 127 - static_cast<int>(out_scale.bits));
    for (int i = 0; i < 32; ++i) {
        out_vals[i] = fp8_e4m3_t::from_float_sat(in[i] * inv_scale);
    }
}

inline void quantize_mxfp8_block32_bf16(
    const bf16_t in[32],
    fp8_e4m3_t out_vals[32],
    ue8m0_t& out_scale) noexcept
{
    float tmp[32];
    for (int i = 0; i < 32; ++i) tmp[i] = in[i].to_float();
    quantize_mxfp8_block32(tmp, out_vals, out_scale);
}

inline void dequantize_mxfp8_block32(
    const fp8_e4m3_t in_vals[32],
    ue8m0_t scale,
    float out[32]) noexcept
{
    const float s = scale.to_float();
    for (int i = 0; i < 32; ++i) {
        out[i] = in_vals[i].to_float() * s;
    }
}

/* Exact 0-ULP reference for sm_121a mma.sync.aligned.kind::mxf8f6f4.block_scale.scale_vec::1X.m16n8k32 */
inline float dot_mxfp8_mxfp4_block32(
    const fp8_e4m3_t act_e4m3[32],
    ue8m0_t act_scale,
    const mxfp4_e2m1x2_t wt_e2m1x2[16],
    ue8m0_t wt_scale) noexcept
{
    if (act_scale.is_nan() || wt_scale.is_nan()) {
        return std::numeric_limits<float>::quiet_NaN();
    }
    float unscaled_sum = 0.0f;
    for (int j = 0; j < 16; ++j) {
        unscaled_sum += act_e4m3[2 * j].to_float() * wt_e2m1x2[j].decode_even(1.0f);
        unscaled_sum += act_e4m3[2 * j + 1].to_float() * wt_e2m1x2[j].decode_odd(1.0f);
    }
    const int combined_exp =
        (static_cast<int>(act_scale.bits) - 127) + (static_cast<int>(wt_scale.bits) - 127);
    return std::ldexp(unscaled_sum, combined_exp);
}

/* ============================================================================
 * 5. Lossless Hybrid 1-Bit / 2-Bit / Raw UE8M0 Row Scale Codec
 *    - Mode 1 (span <= 1, no 0xFF): [0x01, min_exp, ceil(cols/8) packed 1b deltas]
 *    - Mode 2 (span <= 3, no 0xFF): [0x02, min_exp, ceil(cols/4) packed 2b deltas]
 *    - Mode 0 (span > 3 or 0xFF):   [0x00, cols raw bytes]
 * ============================================================================ */

enum class HybridScaleMode : uint8_t {
    kRaw0 = 0x00u,
    kDelta1Bit = 0x01u,
    kDelta2Bit = 0x02u,
};

inline size_t encode_ue8m0_row_hybrid(
    const ue8m0_t* row,
    size_t cols,
    std::vector<uint8_t>& out_stream)
{
    const size_t start_sz = out_stream.size();
    if (cols == 0u) {
        out_stream.push_back(static_cast<uint8_t>(HybridScaleMode::kRaw0));
        return 1u;
    }
    uint8_t min_e = 0xFFu;
    uint8_t max_e = 0x00u;
    bool has_nan = false;
    for (size_t c = 0; c < cols; ++c) {
        const uint8_t v = row[c].bits;
        if (v == 0xFFu) {
            has_nan = true;
            break;
        }
        if (v < min_e) min_e = v;
        if (v > max_e) max_e = v;
    }
    const uint32_t span = has_nan ? 256u : static_cast<uint32_t>(max_e - min_e);

    if (!has_nan && span <= 1u) {
        const size_t payload_bytes = (cols + 7u) / 8u;
        out_stream.push_back(static_cast<uint8_t>(HybridScaleMode::kDelta1Bit));
        out_stream.push_back(min_e);
        out_stream.resize(start_sz + 2u + payload_bytes, 0u);
        uint8_t* dst = out_stream.data() + start_sz + 2u;
        for (size_t c = 0; c < cols; ++c) {
            const uint8_t d = static_cast<uint8_t>((row[c].bits - min_e) & 0x01u);
            dst[c >> 3u] |= static_cast<uint8_t>(d << (c & 7u));
        }
        return out_stream.size() - start_sz;
    }
    if (!has_nan && span <= 3u) {
        const size_t payload_bytes = (cols + 3u) / 4u;
        out_stream.push_back(static_cast<uint8_t>(HybridScaleMode::kDelta2Bit));
        out_stream.push_back(min_e);
        out_stream.resize(start_sz + 2u + payload_bytes, 0u);
        uint8_t* dst = out_stream.data() + start_sz + 2u;
        for (size_t c = 0; c < cols; ++c) {
            const uint8_t d = static_cast<uint8_t>((row[c].bits - min_e) & 0x03u);
            dst[c >> 2u] |= static_cast<uint8_t>(d << ((c & 3u) * 2u));
        }
        return out_stream.size() - start_sz;
    }
    out_stream.push_back(static_cast<uint8_t>(HybridScaleMode::kRaw0));
    out_stream.resize(start_sz + 1u + cols);
    uint8_t* dst = out_stream.data() + start_sz + 1u;
    for (size_t c = 0; c < cols; ++c) {
        dst[c] = row[c].bits;
    }
    return out_stream.size() - start_sz;
}

inline size_t decode_ue8m0_row_hybrid(
    const uint8_t* encoded,
    size_t max_bytes,
    size_t cols,
    ue8m0_t* out_row) noexcept
{
    if (max_bytes == 0u) return 0u;
    const uint8_t mode = encoded[0];
    if (mode == static_cast<uint8_t>(HybridScaleMode::kDelta1Bit)) {
        const size_t need = 2u + ((cols + 7u) / 8u);
        if (max_bytes < need) return 0u;
        const uint8_t min_e = encoded[1];
        const uint8_t* src = encoded + 2u;
        for (size_t c = 0; c < cols; ++c) {
            const uint8_t d = static_cast<uint8_t>((src[c >> 3u] >> (c & 7u)) & 0x01u);
            out_row[c] = ue8m0_t{static_cast<uint8_t>(min_e + d)};
        }
        return need;
    }
    if (mode == static_cast<uint8_t>(HybridScaleMode::kDelta2Bit)) {
        const size_t need = 2u + ((cols + 3u) / 4u);
        if (max_bytes < need) return 0u;
        const uint8_t min_e = encoded[1];
        const uint8_t* src = encoded + 2u;
        for (size_t c = 0; c < cols; ++c) {
            const uint8_t d = static_cast<uint8_t>((src[c >> 2u] >> ((c & 3u) * 2u)) & 0x03u);
            out_row[c] = ue8m0_t{static_cast<uint8_t>(min_e + d)};
        }
        return need;
    }
    if (mode == static_cast<uint8_t>(HybridScaleMode::kRaw0)) {
        const size_t need = 1u + cols;
        if (max_bytes < need) return 0u;
        const uint8_t* src = encoded + 1u;
        for (size_t c = 0; c < cols; ++c) {
            out_row[c] = ue8m0_t{src[c]};
        }
        return need;
    }
    return 0u;
}

/* ============================================================================
 * 6. Inline 32-Bit W2 Scale Descriptor (Eliminates Scale Pointer Fetch in Decode)
 *    Bit layout: [bits 0..1: mode (0=external, 1=1b <=22 blocks, 2=2b <=11 blocks)]
 *                [bits 2..9: min_exp (8b)]
 *                [bits 10..31: 22-bit packed delta payload]
 * ============================================================================ */

struct InlineW2ScaleDesc {
    uint32_t word;

    static constexpr uint32_t kMaxBlocks1Bit = 22u;
    static constexpr uint32_t kMaxBlocks2Bit = 11u;

    S16_HOST_DEVICE constexpr InlineW2ScaleDesc() noexcept : word(0u) {}
    S16_HOST_DEVICE constexpr explicit InlineW2ScaleDesc(uint32_t raw) noexcept : word(raw) {}

    S16_HOST_DEVICE constexpr uint32_t mode() const noexcept { return word & 0x3u; }
    S16_HOST_DEVICE constexpr bool is_inline() const noexcept { return mode() != 0u; }
    S16_HOST_DEVICE constexpr uint8_t min_exp() const noexcept { return static_cast<uint8_t>((word >> 2u) & 0xFFu); }

    static inline bool try_pack(
        const ue8m0_t* scales,
        uint32_t num_blocks,
        InlineW2ScaleDesc& out) noexcept
    {
        out.word = 0u;
        if (num_blocks == 0u || num_blocks > kMaxBlocks1Bit) {
            return false;
        }
        uint8_t min_e = 0xFFu;
        uint8_t max_e = 0x00u;
        for (uint32_t b = 0; b < num_blocks; ++b) {
            const uint8_t v = scales[b].bits;
            if (v == 0xFFu) return false;
            if (v < min_e) min_e = v;
            if (v > max_e) max_e = v;
        }
        const uint32_t span = static_cast<uint32_t>(max_e - min_e);
        if (span <= 1u && num_blocks <= kMaxBlocks1Bit) {
            uint32_t payload = 0u;
            for (uint32_t b = 0; b < num_blocks; ++b) {
                const uint32_t d = static_cast<uint32_t>(scales[b].bits - min_e) & 1u;
                payload |= (d << b);
            }
            out.word = 1u | (static_cast<uint32_t>(min_e) << 2u) | (payload << 10u);
            return true;
        }
        if (span <= 3u && num_blocks <= kMaxBlocks2Bit) {
            uint32_t payload = 0u;
            for (uint32_t b = 0; b < num_blocks; ++b) {
                const uint32_t d = static_cast<uint32_t>(scales[b].bits - min_e) & 3u;
                payload |= (d << (2u * b));
            }
            out.word = 2u | (static_cast<uint32_t>(min_e) << 2u) | (payload << 10u);
            return true;
        }
        return false;
    }

    S16_HOST_DEVICE constexpr ue8m0_t unpack_at(uint32_t block_idx) const noexcept {
        const uint32_t m = mode();
        const uint8_t base = min_exp();
        const uint32_t payload = word >> 10u;
        if (m == 1u) {
            const uint8_t d = static_cast<uint8_t>((payload >> block_idx) & 1u);
            return ue8m0_t{static_cast<uint8_t>(base + d)};
        }
        if (m == 2u) {
            const uint8_t d = static_cast<uint8_t>((payload >> (2u * block_idx)) & 3u);
            return ue8m0_t{static_cast<uint8_t>(base + d)};
        }
        return ue8m0_t{0x7Fu};
    }
};
static_assert(sizeof(InlineW2ScaleDesc) == 4, "InlineW2ScaleDesc must be 4 bytes");

/* ============================================================================
 * 7. Blackwell sm_121a m16n8k32 Block-Scaled SfAtom (32x4 Row-Group Scale Tile)
 *
 * Matches CUTLASS Sm1xxBlkScaledConfig SfKMajorAtom:
 *   Layout<Shape<Shape<_32, _4>, _4>, Stride<Stride<_16, _4>, _1>>
 * Each 512-byte scale atom covers 128 rows (4 groups of 32 warp lanes) x 4 K-scale
 * blocks (4 * 32 = 128 K elements). Within an atom:
 *   lane32 = row % 32       (stride 16 bytes -> coalesced uint4 per warp lane!)
 *   r_grp4 = (row / 32) % 4 (stride 4 bytes  -> 4 row-groups of 32)
 *   k4     = k_block % 4    (stride 1 byte   -> 4 consecutive UE8M0 K-scales)
 * ============================================================================ */

struct SfAtom32x4 {
    static constexpr size_t kWarpRows      = 32u;
    static constexpr size_t kRowGroups     = 4u;
    static constexpr size_t kAtomRows      = kWarpRows * kRowGroups; /* 128 */
    static constexpr size_t kAtomKBlocks   = 4u;
    static constexpr size_t kAtomBytes     = kAtomRows * kAtomKBlocks; /* 512 */

    static constexpr size_t padded_rows(size_t rows) noexcept {
        return ((rows + kAtomRows - 1u) / kAtomRows) * kAtomRows;
    }

    static constexpr size_t padded_k_blocks(size_t k_blocks) noexcept {
        return ((k_blocks + kAtomKBlocks - 1u) / kAtomKBlocks) * kAtomKBlocks;
    }

    static constexpr size_t swizzled_size_bytes(size_t rows, size_t k_blocks) noexcept {
        return padded_rows(rows) * padded_k_blocks(k_blocks);
    }

    S16_HOST_DEVICE static constexpr size_t offset_in_atom(
        size_t row_in_128,
        size_t k_in_4) noexcept
    {
        const size_t lane32 = row_in_128 & 31u;
        const size_t r_grp4 = (row_in_128 >> 5u) & 3u;
        const size_t k4     = k_in_4 & 3u;
        return (lane32 * 16u) + (r_grp4 * 4u) + k4;
    }

    S16_HOST_DEVICE static constexpr size_t swizzled_offset(
        size_t row,
        size_t k_block,
        size_t num_k_blocks_padded) noexcept
    {
        const size_t atom_row_idx = row / kAtomRows;
        const size_t atom_k_idx   = k_block / kAtomKBlocks;
        const size_t k_atoms_per_row = num_k_blocks_padded / kAtomKBlocks;
        const size_t atom_base =
            ((atom_row_idx * k_atoms_per_row) + atom_k_idx) * kAtomBytes;
        return atom_base + offset_in_atom(row % kAtomRows, k_block % kAtomKBlocks);
    }

    static inline void swizzle_scales(
        const ue8m0_t* row_major_src,
        size_t rows,
        size_t k_blocks,
        ue8m0_t* swizzled_dst) noexcept
    {
        const size_t p_rows = padded_rows(rows);
        const size_t p_k    = padded_k_blocks(k_blocks);
        const size_t total  = p_rows * p_k;
        for (size_t i = 0; i < total; ++i) {
            swizzled_dst[i] = ue8m0_t{0x7Fu}; /* neutral 1.0 padding */
        }
        for (size_t r = 0; r < rows; ++r) {
            for (size_t kb = 0; kb < k_blocks; ++kb) {
                swizzled_dst[swizzled_offset(r, kb, p_k)] =
                    row_major_src[r * k_blocks + kb];
            }
        }
    }

    static inline void unswizzle_scales(
        const ue8m0_t* swizzled_src,
        size_t rows,
        size_t k_blocks,
        ue8m0_t* row_major_dst) noexcept
    {
        const size_t p_k = padded_k_blocks(k_blocks);
        for (size_t r = 0; r < rows; ++r) {
            for (size_t kb = 0; kb < k_blocks; ++kb) {
                row_major_dst[r * k_blocks + kb] =
                    swizzled_src[swizzled_offset(r, kb, p_k)];
            }
        }
    }
};

} // namespace s16

#endif /* S16_TYPES_HPP_ */
