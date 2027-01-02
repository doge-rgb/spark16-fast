#include "s16_kernels.cuh"

#include <algorithm>
#include <bit>
#include <cmath>
#include <cstring>
#include <limits>
#include <vector>

namespace s16::sm121 {

/* ============================================================================
 * 1. Exact 32-Lane Warp Fragment Packers & Unpackers (sm_121a m16n8k32/k16)
 *
 * REFERENCE SPECIFICATIONS:
 *   - PTX ISA v9.1 / v9.2 §9.7.16.5 (`mma.sync.aligned.kind::mxf8f6f4.block_scale`,
 *     shape `.m16n8k32.row.col.f32.{e4m3}.{e2m1,e4m3}.f32.ue8m0`, `.scale_vec::1X`):
 *       groupID           g = lane >> 2  in [0..7]
 *       threadID_in_group t = lane & 3   in [0..3]
 *       * A [16, 32] (.row, .e4m3) -> {a0, a1, a2, a3}:
 *           a0 = pack4_u8(A[g,     4t .. 4t+3])
 *           a1 = pack4_u8(A[g + 8, 4t .. 4t+3])
 *           a2 = pack4_u8(A[g,     16 + 4t .. 19 + 4t])
 *           a3 = pack4_u8(A[g + 8, 16 + 4t .. 19 + 4t])
 *       * B [8, 32] (.col, .e2m1 or .e4m3) -> {b0, b1}:
 *           b0 = B[col=g, 4t .. 4t+3], b1 = B[col=g, 16 + 4t .. 19 + 4t]
 *           For `.e2m1` inside `kind::mxf8f6f4`, each 4-bit E2M1 code is placed in
 *           bits [5:2] (`code << 2`) of its 8-bit container byte (PTX ISA Table
 *           "kind::mxf8f6f4 Data Alignment in 8-bit Container").
 *       * Scale registers under `.scale_vec::1X` (`thread_id_sel = 0`, `byte_id` in 0..3):
 *           SFA[g]     <- byte `byte_id` of `sfa` on lane (g, t=0)
 *           SFA[g + 8] <- byte `byte_id` of `sfa` on lane (g, t=1)
 *           SFB[g]     <- byte `byte_id` of `sfb` on lane (g, t=0)
 *       * Accumulators D/C [16, 8] (.f32) -> {d0, d1, d2, d3}:
 *           d0 = D[g, 2t], d1 = D[g, 2t+1], d2 = D[g+8, 2t], d3 = D[g+8, 2t+1]
 *   - PTX ISA v9.1 / v9.2 §9.7.14.5.10 (`mma.sync.aligned.m16n8k16.row.col.f32.bf16.bf16.f32`):
 *       Same (g, t) subgroup mapping with 2xBF16 per 32-bit register across K=16:
 *       A -> {A[g, 2t..2t+1], A[g+8, 2t..2t+1], A[g, 8+2t..9+2t], A[g+8, 8+2t..9+2t]},
 *       B -> {B[g, 2t..2t+1], B[g, 8+2t..9+2t]}.
 *   - CUTLASS `Sm1xxBlockScaledConfig` (`cutlass/detail/sm100_blockscaled_layout.hpp`,
 *     `SfKMajorAtom = Layout<Shape<Shape<_32,_4>, _4>, Stride<Stride<_16,_4>, _1>>`):
 *       512B swizzled scale tile (`128 rows x 4 k_blocks`), byte offset:
 *         tile_idx * 512 + (in_r % 32) * 16 + (in_r / 32) * 4 + (k_block % 4).
 *       Aligned `uint32_t` load at `k_block_base4` fetches all 4 `byte_id` (0..3) scales.
 * ============================================================================ */

void pack_warp_a_m16k32_e4m3(
    const fp8_e4m3_t* tile_a,
    uint32_t valid_m,
    size_t stride_a,
    WarpFragA4& out_a) noexcept
{
    for (uint32_t lane = 0u; lane < kWarpSize; ++lane) {
        const uint32_t g  = mma_lane_group(lane);
        const uint32_t t  = mma_lane_tid(lane);
        const uint32_t r0 = g;
        const uint32_t r1 = g + 8u;

        auto pack4 = [&](uint32_t row, uint32_t k_off) noexcept -> uint32_t {
            if (row >= valid_m) return 0u;
            const fp8_e4m3_t* src = tile_a + static_cast<size_t>(row) * stride_a + k_off;
            return static_cast<uint32_t>(src[0].bits)
                 | (static_cast<uint32_t>(src[1].bits) << 8u)
                 | (static_cast<uint32_t>(src[2].bits) << 16u)
                 | (static_cast<uint32_t>(src[3].bits) << 24u);
        };

        out_a.lane_reg[lane][0] = pack4(r0, 4u * t);
        out_a.lane_reg[lane][1] = pack4(r1, 4u * t);
        out_a.lane_reg[lane][2] = pack4(r0, 16u + 4u * t);
        out_a.lane_reg[lane][3] = pack4(r1, 16u + 4u * t);
    }
}

void pack_warp_b_n8k32_e2m1(
    const mxfp4_e2m1x2_t* tile_b,
    uint32_t valid_n,
    size_t stride_b_bytes,
    WarpFragB2& out_b) noexcept
{
    for (uint32_t lane = 0u; lane < kWarpSize; ++lane) {
        const uint32_t g = mma_lane_group(lane);
        const uint32_t t = mma_lane_tid(lane);
        if (g >= valid_n) {
            out_b.lane_reg[lane][0] = 0u;
            out_b.lane_reg[lane][1] = 0u;
            continue;
        }
        const uint8_t* row_bytes =
            reinterpret_cast<const uint8_t*>(tile_b) + static_cast<size_t>(g) * stride_b_bytes;
        uint32_t wx = 0u, wy = 0u, wz = 0u, ww = 0u;
        std::memcpy(&wx, row_bytes + 0u,  4u);
        std::memcpy(&wy, row_bytes + 4u,  4u);
        std::memcpy(&wz, row_bytes + 8u,  4u);
        std::memcpy(&ww, row_bytes + 12u, 4u);

        const uint32_t packed8 = extract_mxfp4_k32_for_tid(wx, wy, wz, ww, t);
        expand_8fp4_to_mxf8f6f4_b(packed8, out_b.lane_reg[lane][0], out_b.lane_reg[lane][1]);
    }
}

void pack_warp_b_n8k32_e4m3(
    const fp8_e4m3_t* tile_b,
    uint32_t valid_n,
    size_t stride_b,
    WarpFragB2& out_b) noexcept
{
    for (uint32_t lane = 0u; lane < kWarpSize; ++lane) {
        const uint32_t g = mma_lane_group(lane);
        const uint32_t t = mma_lane_tid(lane);
        auto pack4 = [&](uint32_t col_n, uint32_t k_off) noexcept -> uint32_t {
            if (col_n >= valid_n) return 0u;
            const fp8_e4m3_t* src = tile_b + static_cast<size_t>(col_n) * stride_b + k_off;
            return static_cast<uint32_t>(src[0].bits)
                 | (static_cast<uint32_t>(src[1].bits) << 8u)
                 | (static_cast<uint32_t>(src[2].bits) << 16u)
                 | (static_cast<uint32_t>(src[3].bits) << 24u);
        };
        out_b.lane_reg[lane][0] = pack4(g, 4u * t);
        out_b.lane_reg[lane][1] = pack4(g, 16u + 4u * t);
    }
}

void pack_warp_scale_a_from_sfatom(
    const ue8m0_t* sfatom_a,
    size_t base_m,
    size_t valid_m,
    size_t k_block_base4,
    size_t num_k_blocks_padded,
    WarpScale1X& out_sfa) noexcept
{
    for (uint32_t lane = 0u; lane < kWarpSize; ++lane) {
        const uint32_t g = mma_lane_group(lane);
        const uint32_t t = mma_lane_tid(lane);
        const size_t row = base_m + (((t & 1u) != 0u) ? (g + 8u) : g);
        if (row < base_m + valid_m) {
            const size_t off = SfAtom32x4::swizzled_offset(row, k_block_base4, num_k_blocks_padded);
            uint32_t pk = 0x7F7F7F7Fu;
            std::memcpy(&pk, sfatom_a + off, sizeof(uint32_t));
            out_sfa.lane_reg[lane] = pk;
        } else {
            out_sfa.lane_reg[lane] = 0x7F7F7F7Fu;
        }
    }
}

void pack_warp_scale_b_from_sfatom(
    const ue8m0_t* sfatom_b,
    size_t base_n,
    size_t valid_n,
    size_t k_block_base4,
    size_t num_k_blocks_padded,
    WarpScale1X& out_sfb) noexcept
{
    for (uint32_t lane = 0u; lane < kWarpSize; ++lane) {
        const uint32_t g = mma_lane_group(lane);
        const size_t col = base_n + g;
        if (col < base_n + valid_n) {
            const size_t off = SfAtom32x4::swizzled_offset(col, k_block_base4, num_k_blocks_padded);
            uint32_t pk = 0x7F7F7F7Fu;
            std::memcpy(&pk, sfatom_b + off, sizeof(uint32_t));
            out_sfb.lane_reg[lane] = pk;
        } else {
            out_sfb.lane_reg[lane] = 0x7F7F7F7Fu;
        }
    }
}

void pack_warp_a_m16k16_bf16(
    const bf16_t* tile_a,
    uint32_t valid_m,
    size_t stride_a,
    WarpFragA4& out_a) noexcept
{
    for (uint32_t lane = 0u; lane < kWarpSize; ++lane) {
        const uint32_t g  = mma_lane_group(lane);
        const uint32_t t  = mma_lane_tid(lane);
        const uint32_t r0 = g;
        const uint32_t r1 = g + 8u;

        auto pack2 = [&](uint32_t row, uint32_t k_off) noexcept -> uint32_t {
            if (row >= valid_m) return 0u;
            const bf16_t* src = tile_a + static_cast<size_t>(row) * stride_a + k_off;
            return static_cast<uint32_t>(src[0].bits)
                 | (static_cast<uint32_t>(src[1].bits) << 16u);
        };

        out_a.lane_reg[lane][0] = pack2(r0, 2u * t);
        out_a.lane_reg[lane][1] = pack2(r1, 2u * t);
        out_a.lane_reg[lane][2] = pack2(r0, 8u + 2u * t);
        out_a.lane_reg[lane][3] = pack2(r1, 8u + 2u * t);
    }
}

void pack_warp_b_n8k16_bf16(
    const bf16_t* tile_b,
    uint32_t valid_n,
    size_t stride_b,
    WarpFragB2& out_b) noexcept
{
    for (uint32_t lane = 0u; lane < kWarpSize; ++lane) {
        const uint32_t g = mma_lane_group(lane);
        const uint32_t t = mma_lane_tid(lane);
        auto pack2 = [&](uint32_t col_n, uint32_t k_off) noexcept -> uint32_t {
            if (col_n >= valid_n) return 0u;
            const bf16_t* src = tile_b + static_cast<size_t>(col_n) * stride_b + k_off;
            return static_cast<uint32_t>(src[0].bits)
                 | (static_cast<uint32_t>(src[1].bits) << 16u);
        };
        out_b.lane_reg[lane][0] = pack2(g, 2u * t);
        out_b.lane_reg[lane][1] = pack2(g, 8u + 2u * t);
    }
}

void unpack_warp_acc_m16n8_f32(
    const WarpAccF32x4& acc,
    float* out_c,
    uint32_t valid_m,
    uint32_t valid_n,
    size_t stride_c) noexcept
{
    for (uint32_t lane = 0u; lane < kWarpSize; ++lane) {
        const uint32_t g  = mma_lane_group(lane);
        const uint32_t t  = mma_lane_tid(lane);
        const uint32_t r0 = g;
        const uint32_t r1 = g + 8u;
        const uint32_t c0 = 2u * t;
        const uint32_t c1 = c0 + 1u;

        if (r0 < valid_m) {
            if (c0 < valid_n) out_c[static_cast<size_t>(r0) * stride_c + c0] = acc.lane_reg[lane][0];
            if (c1 < valid_n) out_c[static_cast<size_t>(r0) * stride_c + c1] = acc.lane_reg[lane][1];
        }
        if (r1 < valid_m) {
            if (c0 < valid_n) out_c[static_cast<size_t>(r1) * stride_c + c0] = acc.lane_reg[lane][2];
            if (c1 < valid_n) out_c[static_cast<size_t>(r1) * stride_c + c1] = acc.lane_reg[lane][3];
        }
    }
}

/* ============================================================================
 * 2. Exact Software Lane Emulators for sm_121a Warp MMA Instructions
 * ============================================================================ */

void emulate_mma_m16n8k32_mxf8f4(
    WarpAccF32x4& inout_d,
    const WarpFragA4& a,
    const WarpFragB2& b,
    const WarpScale1X& sfa,
    uint16_t byte_id_a,
    const WarpScale1X& sfb,
    uint16_t byte_id_b) noexcept
{
    fp8_e4m3_t A_mat[16][32]{};
    mxfp4_e2m1x2_t B_mat[8][16]{};
    ue8m0_t SFA_vec[16]{};
    ue8m0_t SFB_vec[8]{};

    for (uint32_t lane = 0u; lane < kWarpSize; ++lane) {
        const uint32_t g  = mma_lane_group(lane);
        const uint32_t t  = mma_lane_tid(lane);
        const uint32_t r0 = g;
        const uint32_t r1 = g + 8u;

        auto unpack4_a = [&](uint32_t reg_val, uint32_t row, uint32_t k_off) noexcept {
            A_mat[row][k_off + 0u] = fp8_e4m3_t::from_bits(static_cast<uint8_t>((reg_val >>  0u) & 0xFFu));
            A_mat[row][k_off + 1u] = fp8_e4m3_t::from_bits(static_cast<uint8_t>((reg_val >>  8u) & 0xFFu));
            A_mat[row][k_off + 2u] = fp8_e4m3_t::from_bits(static_cast<uint8_t>((reg_val >> 16u) & 0xFFu));
            A_mat[row][k_off + 3u] = fp8_e4m3_t::from_bits(static_cast<uint8_t>((reg_val >> 24u) & 0xFFu));
        };
        unpack4_a(a.lane_reg[lane][0], r0, 4u * t);
        unpack4_a(a.lane_reg[lane][1], r1, 4u * t);
        unpack4_a(a.lane_reg[lane][2], r0, 16u + 4u * t);
        unpack4_a(a.lane_reg[lane][3], r1, 16u + 4u * t);

        uint8_t nibs[8]{};
        decode_mxf8f6f4_b_to_8fp4(b.lane_reg[lane][0], b.lane_reg[lane][1], nibs);
        B_mat[g][2u * t + 0u]      = mxfp4_e2m1x2_t(nibs[0], nibs[1]);
        B_mat[g][2u * t + 1u]      = mxfp4_e2m1x2_t(nibs[2], nibs[3]);
        B_mat[g][8u + 2u * t + 0u] = mxfp4_e2m1x2_t(nibs[4], nibs[5]);
        B_mat[g][8u + 2u * t + 1u] = mxfp4_e2m1x2_t(nibs[6], nibs[7]);
    }

    const uint32_t shift_a = static_cast<uint32_t>(byte_id_a & 3u) * 8u;
    const uint32_t shift_b = static_cast<uint32_t>(byte_id_b & 3u) * 8u;
    for (uint32_t g = 0u; g < 8u; ++g) {
        const uint32_t lane_t0 = (g << 2u) | 0u;
        const uint32_t lane_t1 = (g << 2u) | 1u;
        SFA_vec[g]      = ue8m0_t::from_bits(static_cast<uint8_t>((sfa.lane_reg[lane_t0] >> shift_a) & 0xFFu));
        SFA_vec[g + 8u] = ue8m0_t::from_bits(static_cast<uint8_t>((sfa.lane_reg[lane_t1] >> shift_a) & 0xFFu));
        SFB_vec[g]      = ue8m0_t::from_bits(static_cast<uint8_t>((sfb.lane_reg[lane_t0] >> shift_b) & 0xFFu));
    }

    for (uint32_t lane = 0u; lane < kWarpSize; ++lane) {
        const uint32_t g  = mma_lane_group(lane);
        const uint32_t t  = mma_lane_tid(lane);
        const uint32_t r0 = g;
        const uint32_t r1 = g + 8u;
        const uint32_t c0 = 2u * t;
        const uint32_t c1 = c0 + 1u;

        inout_d.lane_reg[lane][0] += dot_mxfp8_mxfp4_block32(A_mat[r0], SFA_vec[r0], B_mat[c0], SFB_vec[c0]);
        inout_d.lane_reg[lane][1] += dot_mxfp8_mxfp4_block32(A_mat[r0], SFA_vec[r0], B_mat[c1], SFB_vec[c1]);
        inout_d.lane_reg[lane][2] += dot_mxfp8_mxfp4_block32(A_mat[r1], SFA_vec[r1], B_mat[c0], SFB_vec[c0]);
        inout_d.lane_reg[lane][3] += dot_mxfp8_mxfp4_block32(A_mat[r1], SFA_vec[r1], B_mat[c1], SFB_vec[c1]);
    }
}

void emulate_mma_m16n8k32_mxf8f8(
    WarpAccF32x4& inout_d,
    const WarpFragA4& a,
    const WarpFragB2& b,
    const WarpScale1X& sfa,
    uint16_t byte_id_a,
    const WarpScale1X& sfb,
    uint16_t byte_id_b) noexcept
{
    fp8_e4m3_t A_mat[16][32]{};
    fp8_e4m3_t B_mat[8][32]{};
    ue8m0_t SFA_vec[16]{};
    ue8m0_t SFB_vec[8]{};

    for (uint32_t lane = 0u; lane < kWarpSize; ++lane) {
        const uint32_t g  = mma_lane_group(lane);
        const uint32_t t  = mma_lane_tid(lane);
        const uint32_t r0 = g;
        const uint32_t r1 = g + 8u;

        auto unpack4 = [](uint32_t reg_val, fp8_e4m3_t* dst) noexcept {
            dst[0] = fp8_e4m3_t::from_bits(static_cast<uint8_t>((reg_val >>  0u) & 0xFFu));
            dst[1] = fp8_e4m3_t::from_bits(static_cast<uint8_t>((reg_val >>  8u) & 0xFFu));
            dst[2] = fp8_e4m3_t::from_bits(static_cast<uint8_t>((reg_val >> 16u) & 0xFFu));
            dst[3] = fp8_e4m3_t::from_bits(static_cast<uint8_t>((reg_val >> 24u) & 0xFFu));
        };
        unpack4(a.lane_reg[lane][0], &A_mat[r0][4u * t]);
        unpack4(a.lane_reg[lane][1], &A_mat[r1][4u * t]);
        unpack4(a.lane_reg[lane][2], &A_mat[r0][16u + 4u * t]);
        unpack4(a.lane_reg[lane][3], &A_mat[r1][16u + 4u * t]);

        unpack4(b.lane_reg[lane][0], &B_mat[g][4u * t]);
        unpack4(b.lane_reg[lane][1], &B_mat[g][16u + 4u * t]);
    }

    const uint32_t shift_a = static_cast<uint32_t>(byte_id_a & 3u) * 8u;
    const uint32_t shift_b = static_cast<uint32_t>(byte_id_b & 3u) * 8u;
    for (uint32_t g = 0u; g < 8u; ++g) {
        const uint32_t lane_t0 = (g << 2u) | 0u;
        const uint32_t lane_t1 = (g << 2u) | 1u;
        SFA_vec[g]      = ue8m0_t::from_bits(static_cast<uint8_t>((sfa.lane_reg[lane_t0] >> shift_a) & 0xFFu));
        SFA_vec[g + 8u] = ue8m0_t::from_bits(static_cast<uint8_t>((sfa.lane_reg[lane_t1] >> shift_a) & 0xFFu));
        SFB_vec[g]      = ue8m0_t::from_bits(static_cast<uint8_t>((sfb.lane_reg[lane_t0] >> shift_b) & 0xFFu));
    }

    auto dot_f8_f8 = [](const fp8_e4m3_t ar[32], ue8m0_t sa, const fp8_e4m3_t br[32], ue8m0_t sb) noexcept -> float {
        if (sa.is_nan() || sb.is_nan()) return std::numeric_limits<float>::quiet_NaN();
        float sum = 0.0f;
        for (int k = 0; k < 32; ++k) {
            sum += ar[k].to_float() * br[k].to_float();
        }
        const int combined_exp = (static_cast<int>(sa.bits) - 127) + (static_cast<int>(sb.bits) - 127);
        return std::ldexp(sum, combined_exp);
    };

    for (uint32_t lane = 0u; lane < kWarpSize; ++lane) {
        const uint32_t g  = mma_lane_group(lane);
        const uint32_t t  = mma_lane_tid(lane);
        const uint32_t r0 = g;
        const uint32_t r1 = g + 8u;
        const uint32_t c0 = 2u * t;
        const uint32_t c1 = c0 + 1u;

        inout_d.lane_reg[lane][0] += dot_f8_f8(A_mat[r0], SFA_vec[r0], B_mat[c0], SFB_vec[c0]);
        inout_d.lane_reg[lane][1] += dot_f8_f8(A_mat[r0], SFA_vec[r0], B_mat[c1], SFB_vec[c1]);
        inout_d.lane_reg[lane][2] += dot_f8_f8(A_mat[r1], SFA_vec[r1], B_mat[c0], SFB_vec[c0]);
        inout_d.lane_reg[lane][3] += dot_f8_f8(A_mat[r1], SFA_vec[r1], B_mat[c1], SFB_vec[c1]);
    }
}

void emulate_mma_m16n8k16_bf16(
    WarpAccF32x4& inout_d,
    const WarpFragA4& a,
    const WarpFragB2& b) noexcept
{
    bf16_t A_mat[16][16]{};
    bf16_t B_mat[8][16]{};

    for (uint32_t lane = 0u; lane < kWarpSize; ++lane) {
        const uint32_t g  = mma_lane_group(lane);
        const uint32_t t  = mma_lane_tid(lane);
        const uint32_t r0 = g;
        const uint32_t r1 = g + 8u;

        auto unpack2 = [](uint32_t reg_val, bf16_t* dst) noexcept {
            dst[0] = bf16_t::from_bits(static_cast<uint16_t>(reg_val & 0xFFFFu));
            dst[1] = bf16_t::from_bits(static_cast<uint16_t>(reg_val >> 16u));
        };
        unpack2(a.lane_reg[lane][0], &A_mat[r0][2u * t]);
        unpack2(a.lane_reg[lane][1], &A_mat[r1][2u * t]);
        unpack2(a.lane_reg[lane][2], &A_mat[r0][8u + 2u * t]);
        unpack2(a.lane_reg[lane][3], &A_mat[r1][8u + 2u * t]);

        unpack2(b.lane_reg[lane][0], &B_mat[g][2u * t]);
        unpack2(b.lane_reg[lane][1], &B_mat[g][8u + 2u * t]);
    }

    auto dot16 = [](const bf16_t ar[16], const bf16_t br[16]) noexcept -> float {
        float s = 0.0f;
        for (int k = 0; k < 16; ++k) {
            s += ar[k].to_float() * br[k].to_float();
        }
        return s;
    };

    for (uint32_t lane = 0u; lane < kWarpSize; ++lane) {
        const uint32_t g  = mma_lane_group(lane);
        const uint32_t t  = mma_lane_tid(lane);
        const uint32_t r0 = g;
        const uint32_t r1 = g + 8u;
        const uint32_t c0 = 2u * t;
        const uint32_t c1 = c0 + 1u;

        inout_d.lane_reg[lane][0] += dot16(A_mat[r0], B_mat[c0]);
        inout_d.lane_reg[lane][1] += dot16(A_mat[r0], B_mat[c1]);
        inout_d.lane_reg[lane][2] += dot16(A_mat[r1], B_mat[c0]);
        inout_d.lane_reg[lane][3] += dot16(A_mat[r1], B_mat[c1]);
    }
}

} // namespace s16::sm121

namespace s16::kernels {

/* ============================================================================
 * 3. SMEM Static Audit Registry & LPT 4-Bucket MoE Schedule Planner
 * ============================================================================ */

const std::vector<KernelSmemSpec>& query_all_sm121_kernel_smem_specs() {
    static const std::vector<KernelSmemSpec> s_specs = {
        {"s16_attn_res_init_l0_kernel",                    "kernels/s16_attn_res_norm.cu",               sizeof(AttnResFusedSmem),      256u,  48u},
        {"s16_attn_res_fused_aggregate_kernel",            "kernels/s16_attn_res_norm.cu",               sizeof(AttnResFusedSmem),      256u,  48u},
        {"s16_kda_fused_conv_silu_l2_gate_kernel",         "kernels/s16_kda_sm121.cu",                   sizeof(KdaConvGateSmem),       128u,  96u},
        {"s16_kda_delta_log_tree_verify_kernel",           "kernels/s16_kda_sm121.cu",                   0u,                            128u, 192u},
        {"s16_kda_delta_log_commit_kernel",                "kernels/s16_kda_sm121.cu",                   0u,                            128u,  69u},
        {"s16_kda_linear_prefill_kernel",                  "kernels/s16_kda_sm121.cu",                   0u,                            128u, 192u},
        {"s16_kda_chunk_wy_prefill_kernel",                "kernels/s16_kda_sm121.cu",                   sizeof(KdaChunkWySmem),        128u,  48u},
        {"s16_dsa_mqa_relu_scores_m16n8k32_kernel",        "kernels/s16_sparse_mla_dsa_sm121.cu",        sizeof(DsaMqaScorerSmem),      256u,  96u},
        {"s16_dsa_mqa_relu_scores_q8_m16n8k32_kernel",     "kernels/s16_sparse_mla_dsa_sm121.cu",        sizeof(DsaQ8ScorerSmem),       256u,  96u},
        {"s16_dsa_topk2048_radix_select_kernel",           "kernels/s16_sparse_mla_dsa_sm121.cu",        sizeof(DsaRadixTopKSmem),      256u,  48u},
        {"s16_dsa_topk2048_radix11_hist_kernel", "kernels/s16_sparse_mla_dsa_sm121.cu", 8192u, 256u, 48u},
        {"s16_dsa_topk2048_radix11_pivot_kernel", "kernels/s16_sparse_mla_dsa_sm121.cu", 8240u, 256u, 48u},
        {"s16_dsa_topk2048_radix11_count_kernel", "kernels/s16_sparse_mla_dsa_sm121.cu", 0u, 256u, 48u},
        {"s16_dsa_topk2048_radix11_prefix_kernel", "kernels/s16_sparse_mla_dsa_sm121.cu", 64u, 256u, 48u},
        {"s16_dsa_topk2048_radix11_scatter_kernel", "kernels/s16_sparse_mla_dsa_sm121.cu", 0u, 256u, 48u},
        {"s16_dsa_topk2048_radix11_compact_kernel", "kernels/s16_sparse_mla_dsa_sm121.cu", sizeof(DsaRadix11CompactSmem), 256u, 48u},
        {"s16_mla_absorb_q_and_splitk8_kernel",            "kernels/s16_sparse_mla_dsa_sm121.cu",        sizeof(SparseMlaSplitKSmem),   256u,  48u},
        {"s16_moe_router_topk16_csr_1cta_kernel",          "kernels/s16_latent_moe_mxfp4_sm121.cu",      sizeof(MoeRouterCsr1CtaSmem),  256u,   1u},
        {"s16_moe_lpt144_w13_situ_quant_kernel",           "kernels/s16_latent_moe_mxfp4_sm121.cu",      sizeof(MoeLptMxfp4TileSmem),   256u, 144u},
        {"s16_moe_lpt_wide_w13_prefetch_kernel",           "kernels/s16_latent_moe_mxfp4_sm121.cu",      kMoeWideW13SmemBytes,          256u,  96u},
        {"s16_moe_lpt_wide_w13_n64_kernel<false>",         "kernels/s16_latent_moe_mxfp4_sm121.cu",      kMoeWideW13SmemBytes,          256u,  96u},
        {"s16_moe_lpt_wide_w13_n64_kernel<true>",          "kernels/s16_latent_moe_mxfp4_sm121.cu",      kMoeWideW13SmemBytes,          256u,  96u},
        {"s16_moe_lpt144_w2_mxfp4_kernel",                 "kernels/s16_latent_moe_mxfp4_sm121.cu",      sizeof(MoeLptMxfp4TileSmem),   256u, 192u},
        {"s16_moe_lpt144_w2_k192_nosplit_kernel<16>",      "kernels/s16_latent_moe_mxfp4_sm121.cu",     2u * sizeof(MoeW2K192Smem<16u>), 256u, 384u},
        {"s16_moe_lpt144_w2_k192_nosplit_kernel<32>",      "kernels/s16_latent_moe_mxfp4_sm121.cu",     2u * sizeof(MoeW2K192Smem<32u>), 256u, 240u},
        {"s16_moe_lpt144_w2_k192_nosplit_kernel<64>",      "kernels/s16_latent_moe_mxfp4_sm121.cu",     2u * sizeof(MoeW2K192Smem<64u>), 256u,  96u},
        {"s16_moe_lpt144_w2_k384_nosplit_kernel<true,128>", "kernels/s16_latent_moe_mxfp4_sm121.cu",     2u * sizeof(MoeW2K384Smem<16u>), 256u, 384u},
        {"s16_moe_lpt144_w2_k384_nosplit_kernel<false,64>", "kernels/s16_latent_moe_mxfp4_sm121.cu",     2u * sizeof(MoeW2K384Smem<32u>), 256u, 240u},
        {"s16_gemm_mxfp8_tma_wormhole_kernel",             "kernels/s16_latent_moe_mxfp4_sm121.cu",      sizeof(DenseGemmTma2StageSmem),128u, 144u},
        {"s16_lmhead_cert_stage1_bounds_kernel",           "kernels/s16_dspark_lmhead_vision_sm121.cu",  sizeof(CertifiedLmHeadSmem),      256u,  96u},
        {"s16_dspark_swa2048_gqa_block7_kernel",           "kernels/s16_dspark_lmhead_vision_sm121.cu",  sizeof(DsparkSwaGqaSmem),          64u,  48u},
        {"s16_moonvit3d_2drope_mha_kernel",                "kernels/s16_dspark_lmhead_vision_sm121.cu",  sizeof(MoonVit2dRopeAttnSmem),    128u,  48u},
        {"s16_gpu_sharded_penalty_grammar_gumbel_max_kernel","kernels/s16_dspark_lmhead_vision_sm121.cu",sizeof(ShardedGumbelMaxSmem),     256u,  48u},
        {"s16_gpu_sharded_nucleus_tree_verify_kernel",     "kernels/s16_dspark_lmhead_vision_sm121.cu",  sizeof(ShardedNucleusVerifySmem), 256u,  32u}
    };
    return s_specs;
}

// Mirror stripe storage and both chronological scatters. In particular the
// compact path must refine the remaining score bits before truncating ties.
void emulate_dsa_topk2048_radix11(
    const float* scores, const int32_t* query_pos, int32_t* selected,
    uint32_t rows, uint32_t stride, const uint32_t* pages,
    DsaPagedBatch batch, uint32_t* scratch)
{
    constexpr uint32_t k = S16_K31_DSA_INDEX_TOPK;
    for (uint32_t q = 0u; q < rows; ++q) {
        const uint32_t len = batch.rows ? batch.long_lengths[batch.row_offset + q] :
            (query_pos ? std::min(stride, static_cast<uint32_t>(std::max(0, query_pos[q] + 1))) : stride);
        int32_t* out = selected + size_t(q) * k;
        if (batch.rows && !len) continue;
        if (len <= k) {
            for (uint32_t i = 0u; i < k; ++i) out[i] = i < len ? static_cast<int32_t>(i) : -1;
            continue;
        }
        const uint32_t stripes = dsa_radix11_stripes(len);
        uint32_t* row = scratch + q * dsa_radix11_row_words(stride);
        uint32_t* plane = row + 4u;
        auto key_at = [&](uint32_t s) {
            const uint32_t u = f32_to_bits_hd(scores[size_t(q) * stride + s]);
            return u & 0x80000000u ? ~u : (u | 0x80000000u);
        };
        DsaRadix11Pivot pivot{};
        auto refine = [&](uint32_t shift, uint32_t n, const uint32_t* keys) {
            const uint32_t bins = shift ? kDsaRadixBins : 1024u;
            for (uint32_t stripe = 0u; stripe < dsa_radix11_stripes(n); ++stripe) {
                uint32_t* hist = plane + stripe * kDsaRadixBins;
                std::fill_n(hist, bins, 0u);
                const uint32_t begin = stripe * kDsaRadixStripe;
                const uint32_t end = std::min(n, begin + kDsaRadixStripe);
                for (uint32_t s = begin; s < end; ++s) {
                    const uint32_t key = keys ? keys[s] : key_at(s);
                    if ((key & pivot.mask) == pivot.key) ++hist[(key >> shift) & (bins - 1u)];
                }
            }
            for (uint32_t b = bins; b--;) {
                uint32_t count = 0u;
                for (uint32_t stripe = 0u; stripe < dsa_radix11_stripes(n); ++stripe)
                    count += plane[stripe * kDsaRadixBins + b];
                if (pivot.above + count >= k) {
                    pivot = {pivot.key | (b << shift), UINT32_MAX << shift, pivot.above, pivot.above + count};
                    return;
                }
                pivot.above += count;
            }
        };
        for (uint32_t shift : {21u, 10u, 0u}) {
            refine(shift, len, nullptr);
            if (pivot.done() || pivot.compact_ready()) break;
        }
        row[0] = pivot.key;
        row[1] = pivot.mask;
        row[2] = pivot.above;
        row[3] = pivot.covered;
        const uint32_t warps = stripes * kDsaRadixWarps;
        constexpr uint32_t span = kDsaRadixStripe / kDsaRadixWarps;
        uint32_t gt = 0u, eq = 0u;
        for (uint32_t w = 0u; w < warps; ++w) {
            plane[2u * w] = gt;
            plane[2u * w + 1u] = eq;
            for (uint32_t s = w * span; s < std::min(len, (w + 1u) * span); ++s) {
                const uint32_t key = key_at(s) & pivot.mask;
                gt += key > pivot.key;
                eq += key == pivot.key;
            }
        }
        auto store = [&](uint32_t i, uint32_t s) {
            out[i] = static_cast<int32_t>(batch.rows ? dsa_physical_token(pages, batch, q, len, s) : s);
        };
        uint32_t* positions = plane + 2u * warps;
        for (uint32_t w = 0u; w < warps; ++w) {
            uint32_t ties = plane[2u * w + 1u];
            uint32_t cursor = plane[2u * w] + std::min(ties, pivot.tie_budget());
            for (uint32_t s = w * span; s < std::min(len, (w + 1u) * span); ++s) {
                const uint32_t key = key_at(s) & pivot.mask;
                if (key > pivot.key || (key == pivot.key && ties++ < pivot.tie_budget())) {
                    if (pivot.compact_ready()) positions[cursor++] = s;
                    else store(cursor++, s);
                }
            }
        }
        if (pivot.compact_ready()) {
            const uint32_t count = pivot.covered;
            std::array<uint32_t, kDsaRadixCompact> keys, logical;
            // Copy positions first, since refine reuses the histogram plane.
            for (uint32_t i = 0u; i < count; ++i) {
                logical[i] = positions[i];
                keys[i] = key_at(logical[i]);
            }
            if (pivot.mask == (UINT32_MAX << 21u)) refine(10u, count, keys.data());
            if (!pivot.done()) refine(0u, count, keys.data());
            uint32_t cursor = 0u, ties = 0u;
            for (uint32_t i = 0u; i < count; ++i) {
                const uint32_t key = keys[i] & pivot.mask;
                if (key > pivot.key || (key == pivot.key && ties++ < pivot.tie_budget()))
                    store(cursor++, logical[i]);
            }
        }
    }
}

MoeLptSchedulePlan plan_moe_lpt_schedule(
    const uint32_t* expert_token_counts,
    uint32_t num_local_experts,
    uint32_t moe_inter_local,
    uint32_t latent_dim,
    std::vector<uint16_t>* out_lpt_expert_order)
{
    MoeLptSchedulePlan plan{};
    std::vector<uint16_t> buckets[4];
    for (uint32_t lid = 0u; lid < num_local_experts; ++lid) {
        const uint32_t cnt = expert_token_counts[lid];
        if (cnt == 0u) continue;
        const uint32_t bkt = (cnt >= 9u) ? 0u : (cnt >= 5u) ? 1u : (cnt >= 2u) ? 2u : 3u;
        buckets[bkt].push_back(static_cast<uint16_t>(lid));
        plan.bucket_counts[bkt] += 1u;
        plan.num_active_experts += 1u;
    }
    if (out_lpt_expert_order != nullptr) {
        out_lpt_expert_order->clear();
        out_lpt_expert_order->reserve(plan.num_active_experts);
        for (uint32_t bkt = 0u; bkt < 4u; ++bkt) {
            out_lpt_expert_order->insert(
                out_lpt_expert_order->end(), buckets[bkt].begin(), buckets[bkt].end());
        }
    }
    plan.persistent_ctas = sm121::kLptPersistentMoeCtas; /* 144 */
    plan.total_w13_tiles = plan.num_active_experts * ((moe_inter_local + 31u) / 32u);
    plan.total_w2_tiles  = plan.num_active_experts * ((latent_dim + 31u) / 32u);
    return plan;
}

/* ============================================================================
 * 4. Host Tiled GEMM Emulators (Exact 32-Lane Register Packing + SfAtom32x4)
 * ============================================================================ */

// Compare the scalar K32 reference with the actual warp register mapping.
// Both materialize the rounded contributions before summing heads in order.
void emulate_dsa_scores(
    const bf16_t* queries, const bf16_t* weights, const DsaIndexKTokenEntry* keys,
    const uint32_t* pages, const int32_t* query_pos, DsaPagedBatch batch,
    float* scores, uint32_t rows, uint32_t stride)
{
    using namespace sm121;
    const bool q8 = dsa_q8_eligible(batch);
    WarpScale1X unit{};
    for (auto& lane : unit.lane_reg) lane = 0x7f7f7f7fu;
    for (uint32_t q = 0; q < rows; ++q) {
        const uint32_t row = batch.row_offset + q;
        const uint32_t len = batch.rows ? batch.long_lengths[row] : stride;
        if (!len) continue;
        const int32_t max_pos = query_pos ? query_pos[q] : int32_t(stride) - 1;
        float* out = scores + size_t(q) * stride;
        float scale[32], gate[32];
        fp8_e4m3_t packed[32 * 128];
        for (uint32_t h = 0; h < 32u; ++h) {
            const auto* head = queries + (size_t(q) * 32u + h) * 128u;
            float amax = 0.f;
            for (uint32_t d = 0; d < 128u; ++d)
                amax = std::fmax(amax, std::fabs(head[d].to_float()));
            scale[h] = amax > 0.f ? amax * (1.f / fp8_e4m3_t::kMaxFinite) : 1.f;
            gate[h] = weights[size_t(q) * 32u + h].to_float() * (1.f / 64.f);
            for (uint32_t d = 0; d < 128u; ++d)
                packed[h * 128u + d] = fp8_e4m3_t::from_float_sat(head[d].to_float() / scale[h]);
        }
        if (!q8) {
            for (uint32_t s = 0; s < len; ++s) {
                const auto& key = keys[dsa_physical_token(pages, batch, q, len, s)];
                float sum = 0.f;
                for (uint32_t h = 0; h < 32u; ++h) {
                    float dot = 0.f;
                    for (uint32_t k = 0; k < 128u; k += 32u) {
                        float partial = 0.f;
                        for (uint32_t d = k; d < k + 32u; ++d)
                            partial += packed[h * 128u + d].to_float() * key.k_idx[d].to_float();
                        dot += partial;
                    }
                    const float value = gate[h] * std::fmax(0.f, dot * scale[h] * key.k_idx_scale);
                    sum += value;
                }
                out[s] = int32_t(s) <= max_pos ? sum : -INFINITY;
            }
            continue;
        }
        WarpFragA4 a[2][4];
        for (uint32_t m = 0; m < 2u; ++m)
            for (uint32_t k = 0; k < 4u; ++k)
                pack_warp_a_m16k32_e4m3(packed + m * 16u * 128u + k * 32u, 16u, 128u, a[m][k]);
        const uint32_t strip = batch.q8_pages * 64u;
        for (uint32_t first = 0; first < len; first += strip) {
            uint32_t leader = q & ~7u;
            if (batch.rows) {
                while (batch.long_lengths[batch.row_offset + leader] <= first ||
                       batch.rows[batch.row_offset + leader].slot != batch.rows[row].slot) ++leader;
            }
            for (uint32_t base = first; base < std::min(first + strip, len); base += 16u) {
                const auto* page = keys + dsa_physical_token(pages, batch, leader, len, base);
                const uint32_t count = std::min(16u, len - base);
                fp8_e4m3_t bdata[16 * 128];
                for (uint32_t i = 0; i < count; ++i)
                    std::memcpy(bdata + i * 128u, page[i].k_idx, 128u);
                float contrib[32][16];
                for (uint32_t n = 0; n < count; n += 8u) {
                    WarpAccF32x4 acc[2]{};
                    for (uint32_t k = 0; k < 4u; ++k) {
                        WarpFragB2 b;
                        pack_warp_b_n8k32_e4m3(bdata + n * 128u + k * 32u, count - n, 128u, b);
                        for (uint32_t m = 0; m < 2u; ++m)
                            emulate_mma_m16n8k32_mxf8f8(acc[m], a[m][k], b, unit, 0u, unit, 0u);
                    }
                    for (uint32_t lane = 0; lane < 32u; ++lane) {
                        for (uint32_t i = 0; i < 8u; ++i) {
                            const uint32_t h = lane / 4u + (i / 2u) * 8u;
                            const uint32_t c = n + 2u * (lane & 3u) + i % 2u;
                            if (c >= count) continue;
                            const float dot = acc[i / 4u].lane_reg[lane][i % 4u];
                            contrib[h][c ^ dsa_q8_swizzle(h)] =
                                gate[h] * std::fmax(0.f, dot * scale[h] * page[c].k_idx_scale);
                        }
                    }
                }
                for (uint32_t i = 0; i < count; ++i) {
                    float sum = 0.f;
                    for (uint32_t h = 0; h < 32u; ++h) sum += contrib[h][i ^ dsa_q8_swizzle(h)];
                    out[base + i] = int32_t(base + i) <= max_pos ? sum : -INFINITY;
                }
            }
        }
    }
}

void emulate_moe_wide_w13(
    const fp8_e4m3_t* input, const ue8m0_t* scales,
    const mxfp4_e2m1x2_t* packed, const ue8m0_t* sf,
    fp8_e4m3_t* inter, ue8m0_t* inter_scales,
    uint32_t rows, uint32_t K, uint32_t N, bool prefetch, uint32_t tile)
{
    const uint32_t blocks = K / 32u;
    const uint32_t cols = tile == 64u && !(N % 64u) ? 64u : 32u;
    for (uint32_t m = 0; m < rows; ++m) {
        for (uint32_t n = 0; n < N; n += cols) {
            float partial[2][2][64]{};
            for (uint32_t split = 0; split < 2u; ++split) {
                // Each vector spans one K32, addressed by the panel's
                // absolute output column and split-local K128 offset.
                const mxfp4_e2m1x2_t* next[2][64];
                const auto load = [&](uint32_t b) {
                    for (uint32_t w = 0; w < 2u; ++w)
                        for (uint32_t c = 0; c < cols; ++c)
                            next[w][c] = packed + (size_t(w * N + n + c) * blocks + b + split * 4u) * 16u;
                };
                if (prefetch) load(0u);
                for (uint32_t b = 0; b < blocks; b += 8u) {
                    if (!prefetch) load(b);
                    const mxfp4_e2m1x2_t* current[2][64];
                    for (uint32_t w = 0; w < 2u; ++w) std::copy_n(next[w], cols, current[w]);
                    if (prefetch && b + 8u < blocks) load(b + 8u);
                    for (uint32_t j = 0; j < 4u; ++j) {
                        const uint32_t kb = b + 4u * split + j;
                        const size_t a = size_t(m) * blocks + kb;
                        for (uint32_t w = 0; w < 2u; ++w) {
                            for (uint32_t c = 0; c < cols; ++c) {
                                const size_t offset = SfAtom32x4::swizzled_offset(w * N + n + c, kb, blocks);
                                partial[split][w][c] += dot_mxfp8_mxfp4_block32(
                                    input + a * 32u, scales[a], current[w][c] + j * 16u, sf[offset]);
                            }
                        }
                    }
                }
            }
            for (uint32_t panel = 0; panel < cols; panel += 32u) {
                float values[32];
                for (uint32_t lane = 0; lane < 32u; ++lane) {
                    const uint32_t c = panel + lane;
                    values[lane] = sm121::situ_f32(partial[0][0][c] + partial[1][0][c],
                                                   partial[0][1][c] + partial[1][1][c]);
                }
                const size_t pos = size_t(m) * N + n + panel;
                quantize_mxfp8_block32(values, inter + pos, inter_scales[pos / 32u]);
            }
        }
    }
}

void emulate_tiled_gemm_mxfp8_mxfp4_sfatom(
    const bf16_t* act_bf16,
    const mxfp4_e2m1x2_t* wt_packed,
    const ue8m0_t* wt_scales_sfatom,
    float* out_f32,
    uint32_t M,
    uint32_t N,
    uint32_t K)
{
    const uint32_t k_blocks        = K >> 5u;
    const size_t padded_k_blocks   = SfAtom32x4::padded_k_blocks(k_blocks);
    const size_t act_sfatom_bytes  = SfAtom32x4::swizzled_size_bytes(M, k_blocks);

    std::vector<fp8_e4m3_t> act_fp8(static_cast<size_t>(M) * K);
    std::vector<ue8m0_t> act_scales_rm(static_cast<size_t>(M) * k_blocks);
    std::vector<ue8m0_t> act_scales_sf(act_sfatom_bytes);

    for (uint32_t m = 0u; m < M; ++m) {
        for (uint32_t kb = 0u; kb < k_blocks; ++kb) {
            quantize_mxfp8_block32_bf16(
                act_bf16 + static_cast<size_t>(m) * K + kb * 32u,
                act_fp8.data() + static_cast<size_t>(m) * K + kb * 32u,
                act_scales_rm[static_cast<size_t>(m) * k_blocks + kb]);
        }
    }
    SfAtom32x4::swizzle_scales(act_scales_rm.data(), M, k_blocks, act_scales_sf.data());

    for (uint32_t m0 = 0u; m0 < M; m0 += 16u) {
        const uint32_t valid_m = std::min<uint32_t>(16u, M - m0);
        for (uint32_t n0 = 0u; n0 < N; n0 += 8u) {
            const uint32_t valid_n = std::min<uint32_t>(8u, N - n0);
            sm121::WarpAccF32x4 acc{};

            for (uint32_t kb0 = 0u; kb0 < k_blocks; kb0 += 4u) {
                const uint32_t rem_kb = std::min<uint32_t>(4u, k_blocks - kb0);
                sm121::WarpScale1X sfa{};
                sm121::WarpScale1X sfb{};
                sm121::pack_warp_scale_a_from_sfatom(
                    act_scales_sf.data(), m0, valid_m, kb0, padded_k_blocks, sfa);
                sm121::pack_warp_scale_b_from_sfatom(
                    wt_scales_sfatom, n0, valid_n, kb0, padded_k_blocks, sfb);

                for (uint32_t ks = 0u; ks < rem_kb; ++ks) {
                    const uint32_t kb = kb0 + ks;
                    sm121::WarpFragA4 frag_a{};
                    sm121::WarpFragB2 frag_b{};
                    sm121::pack_warp_a_m16k32_e4m3(
                        act_fp8.data() + static_cast<size_t>(m0) * K + kb * 32u,
                        valid_m, K, frag_a);
                    sm121::pack_warp_b_n8k32_e2m1(
                        wt_packed + static_cast<size_t>(n0) * (K >> 1u) + kb * 16u,
                        valid_n, (K >> 1u), frag_b);
                    sm121::emulate_mma_m16n8k32_mxf8f4(
                        acc, frag_a, frag_b, sfa, static_cast<uint16_t>(ks), sfb, static_cast<uint16_t>(ks));
                }
            }

            sm121::unpack_warp_acc_m16n8_f32(
                acc, out_f32 + static_cast<size_t>(m0) * N + n0, valid_m, valid_n, N);
        }
    }
}

void emulate_tiled_gemm_mxfp8_mxfp4_hybrid_inline(
    const bf16_t* act_bf16,
    const mxfp4_e2m1x2_t* wt_packed,
    const uint8_t* hybrid_scale_blob,
    const uint32_t* hybrid_row_offsets,
    const InlineW2ScaleDesc* inline_descs,
    float* out_f32,
    uint32_t M,
    uint32_t N,
    uint32_t K)
{
    const uint32_t k_blocks = K >> 5u;
    std::vector<fp8_e4m3_t> act_fp8(static_cast<size_t>(M) * K);
    std::vector<ue8m0_t> act_scales_rm(static_cast<size_t>(M) * k_blocks);

    for (uint32_t m = 0u; m < M; ++m) {
        for (uint32_t kb = 0u; kb < k_blocks; ++kb) {
            quantize_mxfp8_block32_bf16(
                act_bf16 + static_cast<size_t>(m) * K + kb * 32u,
                act_fp8.data() + static_cast<size_t>(m) * K + kb * 32u,
                act_scales_rm[static_cast<size_t>(m) * k_blocks + kb]);
        }
    }

    for (uint32_t m0 = 0u; m0 < M; m0 += 16u) {
        const uint32_t valid_m = std::min<uint32_t>(16u, M - m0);
        for (uint32_t n0 = 0u; n0 < N; n0 += 8u) {
            const uint32_t valid_n = std::min<uint32_t>(8u, N - n0);
            sm121::WarpAccF32x4 acc{};

            for (uint32_t kb = 0u; kb < k_blocks; ++kb) {
                sm121::WarpFragA4 frag_a{};
                sm121::WarpFragB2 frag_b{};
                sm121::WarpScale1X sfa{};
                sm121::WarpScale1X sfb{};

                sm121::pack_warp_a_m16k32_e4m3(
                    act_fp8.data() + static_cast<size_t>(m0) * K + kb * 32u,
                    valid_m, K, frag_a);
                sm121::pack_warp_b_n8k32_e2m1(
                    wt_packed + static_cast<size_t>(n0) * (K >> 1u) + kb * 16u,
                    valid_n, (K >> 1u), frag_b);

                for (uint32_t lane = 0u; lane < sm121::kWarpSize; ++lane) {
                    const uint32_t g = sm121::mma_lane_group(lane);
                    const uint32_t t = sm121::mma_lane_tid(lane);
                    const uint32_t r = m0 + (((t & 1u) != 0u) ? (g + 8u) : g);
                    sfa.lane_reg[lane] = (r < M) ? act_scales_rm[static_cast<size_t>(r) * k_blocks + kb].bits : 0x7Fu;

                    const uint32_t col = n0 + g;
                    uint8_t sb = 0x7Fu;
                    if (col < N) {
                        if (inline_descs != nullptr && inline_descs[col].is_inline()) {
                            sb = inline_descs[col].unpack_at(kb).bits;
                        } else if (hybrid_scale_blob != nullptr && hybrid_row_offsets != nullptr) {
                            sb = sm121::read_scale_hybrid_u8(hybrid_scale_blob + hybrid_row_offsets[col], kb);
                        }
                    }
                    sfb.lane_reg[lane] = sb;
                }

                sm121::emulate_mma_m16n8k32_mxf8f4(acc, frag_a, frag_b, sfa, 0u, sfb, 0u);
            }

            sm121::unpack_warp_acc_m16n8_f32(
                acc, out_f32 + static_cast<size_t>(m0) * N + n0, valid_m, valid_n, N);
        }
    }
}

void emulate_tiled_gemm_mxfp8_mxfp8_sfatom(
    const bf16_t* a_bf16,
    const bf16_t* b_bf16,
    float* out_f32,
    uint32_t M,
    uint32_t N,
    uint32_t K)
{
    const uint32_t k_blocks       = K >> 5u;
    const size_t padded_k_blocks  = SfAtom32x4::padded_k_blocks(k_blocks);
    std::vector<fp8_e4m3_t> a_fp8(static_cast<size_t>(M) * K);
    std::vector<fp8_e4m3_t> b_fp8(static_cast<size_t>(N) * K);
    std::vector<ue8m0_t> a_rm(static_cast<size_t>(M) * k_blocks);
    std::vector<ue8m0_t> b_rm(static_cast<size_t>(N) * k_blocks);
    std::vector<ue8m0_t> a_sf(SfAtom32x4::swizzled_size_bytes(M, k_blocks));
    std::vector<ue8m0_t> b_sf(SfAtom32x4::swizzled_size_bytes(N, k_blocks));

    for (uint32_t m = 0u; m < M; ++m) {
        for (uint32_t kb = 0u; kb < k_blocks; ++kb) {
            quantize_mxfp8_block32_bf16(
                a_bf16 + static_cast<size_t>(m) * K + kb * 32u,
                a_fp8.data() + static_cast<size_t>(m) * K + kb * 32u,
                a_rm[static_cast<size_t>(m) * k_blocks + kb]);
        }
    }
    for (uint32_t n = 0u; n < N; ++n) {
        for (uint32_t kb = 0u; kb < k_blocks; ++kb) {
            quantize_mxfp8_block32_bf16(
                b_bf16 + static_cast<size_t>(n) * K + kb * 32u,
                b_fp8.data() + static_cast<size_t>(n) * K + kb * 32u,
                b_rm[static_cast<size_t>(n) * k_blocks + kb]);
        }
    }
    SfAtom32x4::swizzle_scales(a_rm.data(), M, k_blocks, a_sf.data());
    SfAtom32x4::swizzle_scales(b_rm.data(), N, k_blocks, b_sf.data());

    for (uint32_t m0 = 0u; m0 < M; m0 += 16u) {
        const uint32_t valid_m = std::min<uint32_t>(16u, M - m0);
        for (uint32_t n0 = 0u; n0 < N; n0 += 8u) {
            const uint32_t valid_n = std::min<uint32_t>(8u, N - n0);
            sm121::WarpAccF32x4 acc{};

            for (uint32_t kb0 = 0u; kb0 < k_blocks; kb0 += 4u) {
                const uint32_t rem_kb = std::min<uint32_t>(4u, k_blocks - kb0);
                sm121::WarpScale1X sfa{};
                sm121::WarpScale1X sfb{};
                sm121::pack_warp_scale_a_from_sfatom(a_sf.data(), m0, valid_m, kb0, padded_k_blocks, sfa);
                sm121::pack_warp_scale_b_from_sfatom(b_sf.data(), n0, valid_n, kb0, padded_k_blocks, sfb);

                for (uint32_t ks = 0u; ks < rem_kb; ++ks) {
                    const uint32_t kb = kb0 + ks;
                    sm121::WarpFragA4 frag_a{};
                    sm121::WarpFragB2 frag_b{};
                    sm121::pack_warp_a_m16k32_e4m3(
                        a_fp8.data() + static_cast<size_t>(m0) * K + kb * 32u, valid_m, K, frag_a);
                    sm121::pack_warp_b_n8k32_e4m3(
                        b_fp8.data() + static_cast<size_t>(n0) * K + kb * 32u, valid_n, K, frag_b);
                    sm121::emulate_mma_m16n8k32_mxf8f8(
                        acc, frag_a, frag_b, sfa, static_cast<uint16_t>(ks), sfb, static_cast<uint16_t>(ks));
                }
            }

            sm121::unpack_warp_acc_m16n8_f32(
                acc, out_f32 + static_cast<size_t>(m0) * N + n0, valid_m, valid_n, N);
        }
    }
}

void emulate_tiled_gemm_bf16_m16n8k16(
    const bf16_t* a_bf16,
    const bf16_t* b_bf16,
    float* out_f32,
    uint32_t M,
    uint32_t N,
    uint32_t K)
{
    for (uint32_t m0 = 0u; m0 < M; m0 += 16u) {
        const uint32_t valid_m = std::min<uint32_t>(16u, M - m0);
        for (uint32_t n0 = 0u; n0 < N; n0 += 8u) {
            const uint32_t valid_n = std::min<uint32_t>(8u, N - n0);
            sm121::WarpAccF32x4 acc{};

            for (uint32_t k0 = 0u; k0 < K; k0 += 16u) {
                sm121::WarpFragA4 frag_a{};
                sm121::WarpFragB2 frag_b{};
                sm121::pack_warp_a_m16k16_bf16(
                    a_bf16 + static_cast<size_t>(m0) * K + k0, valid_m, K, frag_a);
                sm121::pack_warp_b_n8k16_bf16(
                    b_bf16 + static_cast<size_t>(n0) * K + k0, valid_n, K, frag_b);
                sm121::emulate_mma_m16n8k16_bf16(acc, frag_a, frag_b);
            }

            sm121::unpack_warp_acc_m16n8_f32(
                acc, out_f32 + static_cast<size_t>(m0) * N + n0, valid_m, valid_n, N);
        }
    }
}

/* ============================================================================
 * 5. Host 2-Stage 4-Bit Cauchy-Schwarz Certified LM Head Builder & Emulator
 * ============================================================================ */

void build_certified_lmhead_4bit_pack(
    const bf16_t* lm_head_bf16,
    uint32_t vocab_rows,
    uint32_t hidden_dim,
    CertifiedLmHead4BitPack& out_pack)
{
    const uint32_t k_blocks = hidden_dim >> 5u;
    out_pack.vocab_rows = vocab_rows;
    out_pack.hidden_dim = hidden_dim;
    out_pack.wt_packed.resize(static_cast<size_t>(vocab_rows) * (hidden_dim >> 1u));
    out_pack.wt_scales_rm.resize(static_cast<size_t>(vocab_rows) * k_blocks);
    out_pack.wt_scales_sf.resize(SfAtom32x4::swizzled_size_bytes(vocab_rows, k_blocks));
    out_pack.w_tilde_l2_up.resize(vocab_rows);
    out_pack.w_resid_l2_up.resize(vocab_rows);

    for (uint32_t v = 0u; v < vocab_rows; ++v) {
        double wt_sq = 0.0;
        double wr_sq = 0.0;
        const bf16_t* src_row = lm_head_bf16 + static_cast<size_t>(v) * hidden_dim;

        for (uint32_t kb = 0u; kb < k_blocks; ++kb) {
            float blk_in[32];
            float blk_deq[32];
            for (uint32_t j = 0u; j < 32u; ++j) {
                blk_in[j] = src_row[kb * 32u + j].to_float();
            }
            mxfp4_e2m1x2_t* dst_pk =
                out_pack.wt_packed.data() + static_cast<size_t>(v) * (hidden_dim >> 1u) + kb * 16u;
            ue8m0_t& dst_sc = out_pack.wt_scales_rm[static_cast<size_t>(v) * k_blocks + kb];
            quantize_mxfp4_block32(blk_in, dst_pk, dst_sc);
            dequantize_mxfp4_block32(dst_pk, dst_sc, blk_deq);

            for (uint32_t j = 0u; j < 32u; ++j) {
                const double t = static_cast<double>(blk_deq[j]);
                const double r = static_cast<double>(blk_in[j]) - t;
                wt_sq += t * t;
                wr_sq += r * r;
            }
        }
        out_pack.w_tilde_l2_up[v] = static_cast<float>(std::sqrt(wt_sq) * 1.0009765625);
        out_pack.w_resid_l2_up[v] = static_cast<float>(std::sqrt(wr_sq) * 1.0009765625);
    }

    SfAtom32x4::swizzle_scales(
        out_pack.wt_scales_rm.data(), vocab_rows, k_blocks, out_pack.wt_scales_sf.data());
}

void run_certified_lmhead_2stage_emul(
    const bf16_t* x_bf16,
    const bf16_t* lm_head_bf16,
    const CertifiedLmHead4BitPack& pack,
    uint32_t M,
    CertifiedLmHeadResult* out_results)
{
    const uint32_t V        = pack.vocab_rows;
    const uint32_t H        = pack.hidden_dim;
    const uint32_t k_blocks = H >> 5u;

    /* Stage 1: Evaluate 4-bit MXFP8 x MXFP4 coarse logits across all [M, V] via m16n8k32 emulator */
    std::vector<float> coarse_logits(static_cast<size_t>(M) * V);
    emulate_tiled_gemm_mxfp8_mxfp4_sfatom(
        x_bf16, pack.wt_packed.data(), pack.wt_scales_sf.data(),
        coarse_logits.data(), M, V, H);

    for (uint32_t m = 0u; m < M; ++m) {
        const bf16_t* x_row = x_bf16 + static_cast<size_t>(m) * H;
        double x_sq  = 0.0;
        double rx_sq = 0.0;
        for (uint32_t kb = 0u; kb < k_blocks; ++kb) {
            float x_in[32];
            fp8_e4m3_t x_q[32];
            ue8m0_t x_s{};
            float x_deq[32];
            for (uint32_t j = 0u; j < 32u; ++j) x_in[j] = x_row[kb * 32u + j].to_float();
            quantize_mxfp8_block32(x_in, x_q, x_s);
            dequantize_mxfp8_block32(x_q, x_s, x_deq);
            for (uint32_t j = 0u; j < 32u; ++j) {
                const double xv = static_cast<double>(x_in[j]);
                const double rv = xv - static_cast<double>(x_deq[j]);
                x_sq  += xv * xv;
                rx_sq += rv * rv;
            }
        }
        const float x_l2    = static_cast<float>(std::sqrt(x_sq) * 1.0009765625);
        const float rx_l2   = static_cast<float>(std::sqrt(rx_sq) * 1.0009765625);
        const float gamma_h = static_cast<float>(H) * 1.1920929e-7f;

        std::vector<float> ub(V);
        /* Track top-8 coarse seeds (not top-8 UB!) to establish a razor-tight exact BF16 lower bound L* */
        int32_t seeds[8] = {-1, -1, -1, -1, -1, -1, -1, -1};
        float seed_coarse[8];
        for (int i = 0; i < 8; ++i) seed_coarse[i] = -std::numeric_limits<float>::infinity();

        for (uint32_t v = 0u; v < V; ++v) {
            const float c_dot = coarse_logits[static_cast<size_t>(m) * V + v];
            const float wt_n  = pack.w_tilde_l2_up[v];
            const float wr_n  = pack.w_resid_l2_up[v];
            ub[v] = c_dot + (rx_l2 * wt_n) + (x_l2 * wr_n) + (gamma_h * x_l2 * (wt_n + wr_n));

            if (c_dot > seed_coarse[7]) {
                int pos = 7;
                while (pos > 0 && c_dot > seed_coarse[pos - 1]) {
                    seed_coarse[pos] = seed_coarse[pos - 1];
                    seeds[pos]       = seeds[pos - 1];
                    --pos;
                }
                seed_coarse[pos] = c_dot;
                seeds[pos]       = static_cast<int32_t>(v);
            }
        }

        auto eval_exact_bf16 = [&](uint32_t v) noexcept -> float {
            const bf16_t* w_row = lm_head_bf16 + static_cast<size_t>(v) * H;
            float acc = 0.0f;
            for (uint32_t k = 0u; k < H; ++k) {
                acc += x_row[k].to_float() * w_row[k].to_float();
            }
            return acc;
        };

        float l_star    = -std::numeric_limits<float>::infinity();
        int32_t best_id = 0;
        for (int i = 0; i < 8; ++i) {
            if (seeds[i] >= 0) {
                const uint32_t sv = static_cast<uint32_t>(seeds[i]);
                const float ex = eval_exact_bf16(sv);
                if (ex > l_star || (ex == l_star && static_cast<int32_t>(sv) < best_id)) {
                    l_star  = ex;
                    best_id = static_cast<int32_t>(sv);
                }
            }
        }

        /* Stage 2: Exact BF16 rescore ONLY on rows with UB[v] >= L* (0-ULP certified!) */
        uint32_t survivors = 0u;
        for (uint32_t v = 0u; v < V; ++v) {
            if (ub[v] >= l_star) {
                ++survivors;
                const float ex = eval_exact_bf16(v);
                if (ex > l_star || (ex == l_star && static_cast<int32_t>(v) < best_id)) {
                    l_star  = ex;
                    best_id = static_cast<int32_t>(v);
                }
            }
        }

        out_results[m].best_vocab_id  = best_id;
        out_results[m].exact_logit    = l_star;
        out_results[m].survivors_eval = survivors;
        out_results[m].pruned_rows    = (V >= survivors) ? (V - survivors) : 0u;
    }
}

/* ============================================================================
 * 6. Host-Emulated KDA Delta-Log Tree-Verify + Commit & Chunkwise WY Prefill
 * ============================================================================ */

void emulate_kda_delta_log_tree_verify_and_commit(
    const float* q_hat,
    const float* k_hat,
    const float* v_conv,
    const float* g_log,
    const float* beta,
    const bf16_t* raw_qkv,
    const int16_t* parent_idx,
    float* inout_committed_ssm,
    bf16_t* inout_committed_conv,
    float* out_verify_attn_f32,
    const uint16_t* accepted_path,
    uint32_t tau,
    uint32_t num_tree_nodes,
    uint32_t local_heads,
    uint32_t head_dim,
    bool ancestor_masks)
{
    const float s_kda = 1.0f / std::sqrt(static_cast<float>(head_dim));
    std::vector<float> s_work(static_cast<size_t>(head_dim) * head_dim);
    if (ancestor_masks && num_tree_nodes > S16_DSPARK_MAX_TREE_NODES) return;
    std::vector<KdaStep> tile(ancestor_masks ? num_tree_nodes : 0u);
    if (ancestor_masks) {
        for (uint32_t u = 0u; u < num_tree_nodes; ++u) tile[u].parent = parent_idx[u];
        kda_prepare_ancestor_masks(tile.data(), num_tree_nodes);
    }

    for (uint32_t h = 0u; h < local_heads; ++h) {
        const float* s_base = inout_committed_ssm + static_cast<size_t>(h) * head_dim * head_dim;
        int32_t cur_state_node = -2;

        /* 1. Tree-Verify Phase: mirrors s16_kda_delta_log_tree_verify_kernel (never mutates s_base!) */
        for (uint32_t u = 0u; u < num_tree_nodes; ++u) {
            const int16_t p = parent_idx[u];
            if (u == 0u || (ancestor_masks ? !kda_mask_continues(uint32_t(tile[u].parent), u)
                                           : static_cast<int32_t>(p) != cur_state_node)) {
                std::memcpy(s_work.data(), s_base, s_work.size() * sizeof(float));
                const auto replay = [&](uint32_t a) {
                    const size_t a_off = (static_cast<size_t>(a) * local_heads + h) * head_dim;
                    kda_apply_rank1_step_f32(
                        s_work.data(), s_work.data(),
                        k_hat + a_off, v_conv + a_off, g_log + a_off,
                        beta[static_cast<size_t>(a) * local_heads + h], head_dim);
                };
                if (ancestor_masks) {
                    for (uint32_t path = uint32_t(tile[u].parent); path; path &= path - 1u)
                        replay(std::countr_zero(path));
                } else if (p >= 0) {
                    uint16_t anc[S16_DSPARK_MAX_TREE_NODES]{};
                    uint32_t len = 0u;
                    int16_t c = p;
                    while (c >= 0 && len < S16_DSPARK_MAX_TREE_NODES) {
                        anc[len++] = static_cast<uint16_t>(c);
                        c = parent_idx[c];
                    }
                    for (uint32_t idx = len; idx > 0u; --idx) replay(anc[idx - 1u]);
                }
            }

            const size_t u_off = (static_cast<size_t>(u) * local_heads + h) * head_dim;
            kda_apply_rank1_step_f32(
                s_work.data(), s_work.data(),
                k_hat + u_off, v_conv + u_off, g_log + u_off,
                beta[static_cast<size_t>(u) * local_heads + h],
                head_dim);

            for (uint32_t v = 0u; v < head_dim; ++v) {
                float o_v = 0.0f;
                const float* s_row = s_work.data() + static_cast<size_t>(v) * head_dim;
                for (uint32_t d = 0u; d < head_dim; ++d) {
                    o_v += s_row[d] * (q_hat[u_off + d] * s_kda);
                }
                out_verify_attn_f32[u_off + v] = o_v;
            }
            cur_state_node = static_cast<int32_t>(u);
        }

        /* 2. Accepted-path FP32 delta-log replay */
        if (tau > 0u && accepted_path != nullptr) {
            std::vector<float> head_k(static_cast<size_t>(num_tree_nodes) * head_dim);
            std::vector<float> head_v(static_cast<size_t>(num_tree_nodes) * head_dim);
            std::vector<float> head_g(static_cast<size_t>(num_tree_nodes) * head_dim);
            std::vector<float> head_b(num_tree_nodes);
            std::vector<bf16_t> head_raw(static_cast<size_t>(num_tree_nodes) * 3u * head_dim);

            for (uint32_t u = 0u; u < num_tree_nodes; ++u) {
                const size_t u_off = (static_cast<size_t>(u) * local_heads + h) * head_dim;
                const size_t dst = static_cast<size_t>(u) * head_dim;
                std::copy_n(k_hat + u_off, head_dim, head_k.data() + dst);
                std::copy_n(v_conv + u_off, head_dim, head_v.data() + dst);
                std::copy_n(g_log + u_off, head_dim, head_g.data() + dst);
                head_b[u] = beta[static_cast<size_t>(u) * local_heads + h];
                if (raw_qkv != nullptr) {
                    std::memcpy(
                        head_raw.data() + static_cast<size_t>(u) * 3u * head_dim,
                        raw_qkv + (static_cast<size_t>(u) * local_heads + h) * 3u * head_dim,
                        3u * head_dim * sizeof(bf16_t));
                }
            }

            bf16_t* h_conv = (inout_committed_conv != nullptr)
                                 ? (inout_committed_conv + static_cast<size_t>(h) * 9u * head_dim)
                                 : nullptr;
            KdaDeltaLogSlotManager::replay_accepted_path_single_head(
                inout_committed_ssm + static_cast<size_t>(h) * head_dim * head_dim,
                h_conv,
                head_dim,
                3u,
                accepted_path,
                tau,
                head_k.data(),
                head_v.data(),
                head_g.data(),
                head_b.data(),
                (raw_qkv != nullptr) ? head_raw.data() : nullptr);
        }
    }
}

void emulate_kda_chunk_wy_prefill(
    const float* q_hat,
    const float* k_hat,
    const float* v_conv,
    const float* g_log,
    const float* beta,
    float* inout_ssm_state,
    float* out_attn_f32,
    uint32_t num_tokens,
    uint32_t local_heads,
    uint32_t head_dim)
{
    constexpr float kInvLn2 = 1.4426950408889634f;
    const float s_kda       = 1.0f / std::sqrt(static_cast<float>(head_dim));

    for (uint32_t h = 0u; h < local_heads; ++h) {
        float* s_state = inout_ssm_state + static_cast<size_t>(h) * head_dim * head_dim;

        for (uint32_t c_start = 0u; c_start < num_tokens; c_start += S16_K31_KDA_CHUNK_BT) {
            const uint32_t chunk_len = std::min<uint32_t>(S16_K31_KDA_CHUNK_BT, num_tokens - c_start);

            float gamma[S16_K31_KDA_CHUNK_BT][S16_K31_KDA_HEAD_DIM]{};
            for (uint32_t d = 0u; d < head_dim; ++d) {
                float run = 0.0f;
                for (uint32_t i = 0u; i < chunk_len; ++i) {
                    const size_t off = (static_cast<size_t>(c_start + i) * local_heads + h) * head_dim;
                    run += g_log[off + d] * kInvLn2;
                    gamma[i][d] = run;
                }
            }

            float A[S16_K31_KDA_CHUNK_BT][S16_K31_KDA_CHUNK_BT]{};
            float Aqk[S16_K31_KDA_CHUNK_BT][S16_K31_KDA_CHUNK_BT]{};
            float Twy[S16_K31_KDA_CHUNK_BT][S16_K31_KDA_CHUNK_BT]{};

            for (uint32_t i = 0u; i < S16_K31_KDA_CHUNK_BT; ++i) {
                Twy[i][i] = 1.0f;
            }
            for (uint32_t i = 0u; i < chunk_len; ++i) {
                const size_t off_i = (static_cast<size_t>(c_start + i) * local_heads + h) * head_dim;
                const float beta_i = beta[static_cast<size_t>(c_start + i) * local_heads + h];
                for (uint32_t j = 0u; j <= i; ++j) {
                    const size_t off_j = (static_cast<size_t>(c_start + j) * local_heads + h) * head_dim;
                    float sum_kk = 0.0f;
                    float sum_qk = 0.0f;
                    for (uint32_t d = 0u; d < head_dim; ++d) {
                        const float dec = std::exp2(gamma[i][d] - gamma[j][d]);
                        const float kj_d = k_hat[off_j + d] * dec;
                        if (i > j) sum_kk += k_hat[off_i + d] * kj_d;
                        sum_qk += q_hat[off_i + d] * kj_d;
                    }
                    if (i > j) A[i][j] = beta_i * sum_kk;
                    Aqk[i][j] = s_kda * sum_qk;
                }
            }

            /* 4 x (B_C=16 x 16) block WY inversion of (I + A) matching s16_kda_chunk_wy_prefill_kernel */
            for (uint32_t b = 0u; b < 4u; ++b) {
                const uint32_t base = b * S16_K31_KDA_SUBCHUNK_BC;
                for (uint32_t col = 0u; col < S16_K31_KDA_SUBCHUNK_BC; ++col) {
                    for (uint32_t r = col + 1u; r < S16_K31_KDA_SUBCHUNK_BC; ++r) {
                        float acc = 0.0f;
                        for (uint32_t m = col; m < r; ++m) {
                            acc += A[base + r][base + m] * Twy[base + m][base + col];
                        }
                        Twy[base + r][base + col] = -acc;
                    }
                }
            }
            for (uint32_t b = 1u; b < 4u; ++b) {
                const uint32_t rb = b * S16_K31_KDA_SUBCHUNK_BC;
                for (uint32_t c = 0u; c < b; ++c) {
                    const uint32_t cb = c * S16_K31_KDA_SUBCHUNK_BC;
                    float tmp[16][16]{};
                    for (uint32_t lr = 0u; lr < 16u; ++lr) {
                        for (uint32_t lc = 0u; lc < 16u; ++lc) {
                            float prod = 0.0f;
                            for (uint32_t m = c; m < b; ++m) {
                                const uint32_t mb = m * S16_K31_KDA_SUBCHUNK_BC;
                                for (uint32_t k = 0u; k < 16u; ++k) {
                                    prod += A[rb + lr][mb + k] * Twy[mb + k][cb + lc];
                                }
                            }
                            tmp[lr][lc] = prod;
                        }
                    }
                    for (uint32_t lr = 0u; lr < 16u; ++lr) {
                        for (uint32_t lc = 0u; lc < 16u; ++lc) {
                            float val = 0.0f;
                            for (uint32_t k = 0u; k <= lr; ++k) {
                                val += Twy[rb + lr][rb + k] * tmp[k][lc];
                            }
                            Twy[rb + lr][cb + lc] = -val;
                        }
                    }
                }
            }

            /* Propagate V_new, O^(c), and S^(c+1) per row v */
            for (uint32_t v = 0u; v < head_dim; ++v) {
                float* s_row = s_state + static_cast<size_t>(v) * head_dim;
                float v_new[S16_K31_KDA_CHUNK_BT]{};

                for (uint32_t i = 0u; i < chunk_len; ++i) {
                    float u_iv  = 0.0f;
                    float ws_iv = 0.0f;
                    for (uint32_t j = 0u; j <= i; ++j) {
                        const float tw = Twy[i][j];
                        const float bj = beta[static_cast<size_t>(c_start + j) * local_heads + h];
                        const size_t off_j = (static_cast<size_t>(c_start + j) * local_heads + h) * head_dim;
                        u_iv += tw * bj * v_conv[off_j + v];
                        float kj_s = 0.0f;
                        for (uint32_t d = 0u; d < head_dim; ++d) {
                            kj_s += (k_hat[off_j + d] * std::exp2(gamma[j][d])) * s_row[d];
                        }
                        ws_iv += tw * bj * kj_s;
                    }
                    v_new[i] = u_iv - ws_iv;
                }

                for (uint32_t i = 0u; i < chunk_len; ++i) {
                    const size_t off_i = (static_cast<size_t>(c_start + i) * local_heads + h) * head_dim;
                    float inter_o = 0.0f;
                    for (uint32_t d = 0u; d < head_dim; ++d) {
                        inter_o += (q_hat[off_i + d] * std::exp2(gamma[i][d])) * s_row[d];
                    }
                    float intra_o = 0.0f;
                    for (uint32_t j = 0u; j <= i; ++j) {
                        intra_o += Aqk[i][j] * v_new[j];
                    }
                    out_attn_f32[off_i + v] = s_kda * inter_o + intra_o;
                }

                const uint32_t last_i = chunk_len - 1u;
                for (uint32_t d = 0u; d < head_dim; ++d) {
                    const float g_end = gamma[last_i][d];
                    float s_next = s_row[d] * std::exp2(g_end);
                    for (uint32_t i = 0u; i < chunk_len; ++i) {
                        const size_t off_i = (static_cast<size_t>(c_start + i) * local_heads + h) * head_dim;
                        s_next += v_new[i] * (k_hat[off_i + d] * std::exp2(g_end - gamma[i][d]));
                    }
                    s_row[d] = s_next;
                }
            }
        }
    }
}

/* ============================================================================
 * 7. Host-Emulated Fused AttnResidual (Mix-BEFORE-Snapshot) & Canonical Router
 * ============================================================================ */

void emulate_attn_res_fused_aggregate(
    const bf16_t* prev_sublayer_out,
    bf16_t* inout_running_p,
    bf16_t* inout_bank,
    uint32_t& inout_nvb,
    bool write_bank_snapshot_after,
    const bf16_t* res_norm_weight,
    const bf16_t* res_proj_weight,
    const bf16_t* out_ln_weight,
    bf16_t* out_mixture,
    bf16_t* out_normed_bf16,
    fp8_e4m3_t* out_normed_fp8,
    ue8m0_t* out_normed_sfatom,
    uint32_t num_tokens,
    uint32_t hidden_size,
    uint32_t max_blocks,
    float eps)
{
    const uint32_t nvb       = inout_nvb;
    const uint32_t num_cands = nvb + 1u;
    const uint32_t k_blocks  = hidden_size >> 5u;
    std::vector<ue8m0_t> scales_rm(static_cast<size_t>(num_tokens) * k_blocks);

    for (uint32_t row = 0u; row < num_tokens; ++row) {
        const size_t row_off  = static_cast<size_t>(row) * hidden_size;
        const size_t bank_row = static_cast<size_t>(row) * max_blocks * hidden_size;

        for (uint32_t col = 0u; col < hidden_size; ++col) {
            float pf = inout_running_p[row_off + col].to_float();
            if (prev_sublayer_out != nullptr) {
                pf += prev_sublayer_out[row_off + col].to_float();
            }
            inout_running_p[row_off + col] = bf16_t::from_float(pf);
        }

        std::vector<float> logits(num_cands, 0.0f);
        float s_max = -std::numeric_limits<float>::infinity();
        for (uint32_t r = 0u; r < num_cands; ++r) {
            const bf16_t* cand = (r < nvb)
                ? (inout_bank + bank_row + static_cast<size_t>(r) * hidden_size)
                : (inout_running_p + row_off);
            float dot = 0.0f;
            float sq  = 0.0f;
            for (uint32_t col = 0u; col < hidden_size; ++col) {
                const float v = cand[col].to_float();
                const float c = res_norm_weight[col].to_float() * res_proj_weight[col].to_float();
                dot += v * c;
                sq  += v * v;
            }
            logits[r] = dot / std::sqrt((sq / static_cast<float>(hidden_size)) + eps);
            s_max     = std::max(s_max, logits[r]);
        }

        float exp_sum = 0.0f;
        for (uint32_t r = 0u; r < num_cands; ++r) {
            logits[r] = std::exp(logits[r] - s_max);
            exp_sum  += logits[r];
        }
        for (uint32_t r = 0u; r < num_cands; ++r) {
            logits[r] /= exp_sum;
        }

        float m_sq = 0.0f;
        for (uint32_t col = 0u; col < hidden_size; ++col) {
            const bf16_t p_cur = inout_running_p[row_off + col];
            float mix = logits[nvb] * p_cur.to_float();
            for (uint32_t r = 0u; r < nvb; ++r) {
                mix += logits[r] * inout_bank[bank_row + static_cast<size_t>(r) * hidden_size + col].to_float();
            }
            const bf16_t m_bf16 = bf16_t::from_float(mix);
            if (out_mixture != nullptr) {
                out_mixture[row_off + col] = m_bf16;
            }
            out_normed_bf16[row_off + col] = m_bf16;
            if (write_bank_snapshot_after && nvb < max_blocks) {
                inout_bank[bank_row + static_cast<size_t>(nvb) * hidden_size + col] = p_cur;
                inout_running_p[row_off + col] = bf16_t::from_bits(0u);
            }
            const float mf = m_bf16.to_float();
            m_sq += mf * mf;
        }

        const float inv_rms = 1.0f / std::sqrt((m_sq / static_cast<float>(hidden_size)) + eps);
        for (uint32_t col = 0u; col < hidden_size; ++col) {
            const float mf = out_normed_bf16[row_off + col].to_float();
            out_normed_bf16[row_off + col] = bf16_t::from_float(mf * inv_rms * out_ln_weight[col].to_float());
        }

        if (out_normed_fp8 != nullptr) {
            for (uint32_t kb = 0u; kb < k_blocks; ++kb) {
                quantize_mxfp8_block32_bf16(
                    out_normed_bf16 + row_off + kb * 32u,
                    out_normed_fp8 + row_off + kb * 32u,
                    scales_rm[static_cast<size_t>(row) * k_blocks + kb]);
            }
        }
    }

    if (out_normed_fp8 != nullptr && out_normed_sfatom != nullptr) {
        SfAtom32x4::swizzle_scales(scales_rm.data(), num_tokens, k_blocks, out_normed_sfatom);
    }
    if (write_bank_snapshot_after && inout_nvb < max_blocks) {
        ++inout_nvb;
    }
}

void emulate_moe_router_topk16_lpt(
    const bf16_t* h_in,
    const bf16_t* gate_weight,
    const float* e_score_corr_bias,
    uint16_t* out_topk_ids,
    float* out_topk_weights,
    std::vector<uint16_t>* out_lpt_active_exps,
    uint32_t num_tokens,
    uint32_t hidden_size,
    uint32_t num_experts,
    uint32_t top_k,
    MoeExpertRange experts,
    float routed_scaling_factor)
{
    std::vector<uint32_t> local_counts(experts.size(), 0u);
    std::vector<float> probs(num_experts);
    std::vector<float> biased(num_experts);

    for (uint32_t m = 0u; m < num_tokens; ++m) {
        const bf16_t* x_row = h_in + static_cast<size_t>(m) * hidden_size;
        for (uint32_t e = 0u; e < num_experts; ++e) {
            const bf16_t* w_row = gate_weight + static_cast<size_t>(e) * hidden_size;
            float dot = 0.0f;
            for (uint32_t k = 0u; k < hidden_size; ++k) {
                dot += x_row[k].to_float() * w_row[k].to_float();
            }
            const float p = 1.0f / (1.0f + std::exp(-dot));
            probs[e]  = p;
            biased[e] = p + ((e_score_corr_bias != nullptr) ? e_score_corr_bias[e] : 0.0f);
        }

        std::vector<uint16_t> chosen(top_k);
        for (uint32_t s = 0u; s < top_k; ++s) {
            float best_s    = -std::numeric_limits<float>::infinity();
            uint32_t best_e = 0u;
            for (uint32_t e = 0u; e < num_experts; ++e) {
                if (biased[e] > best_s) {
                    best_s = biased[e];
                    best_e = e;
                }
            }
            chosen[s]      = static_cast<uint16_t>(best_e);
            biased[best_e] = -std::numeric_limits<float>::infinity();
        }
        std::sort(chosen.begin(), chosen.end());

        float sum_p = S16_K31_MOE_RENORM_EPS;
        for (uint16_t gid : chosen) sum_p += probs[gid];
        const float inv_sum = routed_scaling_factor / sum_p;

        for (uint32_t k = 0u; k < top_k; ++k) {
            const uint16_t gid = chosen[k];
            out_topk_ids[static_cast<size_t>(m) * top_k + k]     = gid;
            out_topk_weights[static_cast<size_t>(m) * top_k + k] = probs[gid] * inv_sum;
            if (const auto lid = experts.local(gid); lid < experts.size()) {
                local_counts[lid] += 1u;
            }
        }
    }

    (void)plan_moe_lpt_schedule(
        local_counts.data(), experts.size(),
        S16_K31_MOE_INTERMEDIATE_SIZE, S16_K31_ROUTED_EXPERT_HIDDEN_SIZE,
        out_lpt_active_exps);
}

/* ============================================================================
 * 7. Host-Emulated 16-Way Vocab-Sharded GPU Fused Stochastic Sampling &
 *    Distributed Dual-Pivot Nucleus / Top-K Tree Verification
 * ============================================================================ */

namespace {

inline uint64_t host_splitmix64_mix(uint64_t x) noexcept {
    x += 0x9E3779B97F4A7C15ULL;
    x = (x ^ (x >> 30u)) * 0xBF58476D1CE4E5B9ULL;
    x = (x ^ (x >> 27u)) * 0x94D049BB133111EBULL;
    return x ^ (x >> 31u);
}

inline uint64_t host_derive_philox_step_seed(uint64_t seed, uint64_t step) noexcept {
    return host_splitmix64_mix(seed) ^
           host_splitmix64_mix(step ^ 0xD1B54A32D192ED03ULL);
}

inline double host_philox4x32_uniform_f64(
    uint64_t seed,
    uint64_t pos,
    uint32_t id,
    uint32_t domain) noexcept
{
    uint32_t k0 = static_cast<uint32_t>(seed);
    uint32_t k1 = static_cast<uint32_t>(seed >> 32u);
    uint32_t c0 = id;
    uint32_t c1 = static_cast<uint32_t>(pos);
    uint32_t c2 = static_cast<uint32_t>(pos >> 32u);
    uint32_t c3 = domain;

    for (int r = 0; r < 10; ++r) {
        const uint64_t p0  = static_cast<uint64_t>(0xD2511F53u) * c0;
        const uint64_t p1  = static_cast<uint64_t>(0xCD9E8D57u) * c2;
        const uint32_t hi0 = static_cast<uint32_t>(p0 >> 32u);
        const uint32_t lo0 = static_cast<uint32_t>(p0);
        const uint32_t hi1 = static_cast<uint32_t>(p1 >> 32u);
        const uint32_t lo1 = static_cast<uint32_t>(p1);
        c0 = hi1 ^ c1 ^ k0;
        c1 = lo1;
        c2 = hi0 ^ c3 ^ k1;
        c3 = lo0;
        k0 += 0x9E3779B9u;
        k1 += 0xBB67AE85u;
    }
    const uint64_t bits52 =
        ((static_cast<uint64_t>(c0) << 20u) ^ (c1 & 0xFFFFFu)) & ((1ULL << 52u) - 1ULL);
    return (static_cast<double>(bits52) + 0.5) * (1.0 / 4503599627370496.0);
}

/* Transforms one shard's local [V_local] logits for tree node u using ONLY local shard state */
void transform_shard_node_logits(
    const WireTreeCmd& tree_cmd,
    uint16_t node_u,
    const float* shard_raw_logits,         /* [V_local] */
    uint32_t V_local,
    uint32_t vocab_offset,
    uint32_t global_words_per_row,
    const uint32_t* base_gen_counts,       /* optional [V_global] (each rank reads [vocab_offset..]) */
    const uint32_t* per_node_grammar_bits, /* optional [W, global_words_per_row] */
    bool grammar_armed,
    bool dead_grammar_global,
    const ShardedGpuSamplingParams& params,
    std::vector<float>& out_penalized_logits)
{
    uint16_t path[kMaxWireTreeNodes]{};
    const uint32_t plen = tree_cmd.extract_root_to_leaf_path(node_u, path);
    int32_t anc_toks[kMaxWireTreeNodes]{};
    const uint32_t anc_len = (plen > 1u) ? (plen - 1u) : 0u;
    for (uint32_t i = 0u; i < anc_len; ++i) {
        anc_toks[i] = tree_cmd.nodes[path[i + 1u]].token_id;
    }

    out_penalized_logits.assign(V_local, -std::numeric_limits<float>::infinity());

    const uint32_t* g_node = (grammar_armed && per_node_grammar_bits != nullptr)
        ? (per_node_grammar_bits + static_cast<size_t>(node_u) * global_words_per_row)
        : nullptr;

    for (uint32_t vl = 0u; vl < V_local; ++vl) {
        const uint32_t gv = vocab_offset + vl;
        const int32_t gid = static_cast<int32_t>(gv);

        if (grammar_armed) {
            if (dead_grammar_global) {
                if (gid != params.eos_token_id) continue;
            } else if (g_node != nullptr) {
                const uint32_t wi = gv >> 5u;
                if (wi >= global_words_per_row || (g_node[wi] & (1u << (gv & 31u))) == 0u) {
                    continue;
                }
            }
        }

        float lv = shard_raw_logits[vl];
        if (!std::isfinite(lv)) {
            if (grammar_armed && dead_grammar_global && gid == params.eos_token_id) {
                lv = 0.0f;
            } else {
                continue;
            }
        }

        uint32_t cnt = (base_gen_counts != nullptr) ? base_gen_counts[gv] : 0u;
        for (uint32_t a = 0u; a < anc_len; ++a) {
            if (anc_toks[a] == gid) ++cnt;
        }
        if (cnt > 0u) {
            lv -= (params.frequency_penalty * static_cast<float>(cnt) + params.presence_penalty);
        }
        out_penalized_logits[vl] = lv;
    }
}

} // namespace

void emulate_16way_sharded_gpu_gumbel_max(
    const WireTreeCmd& tree_cmd,
    const float* full_raw_logits,
    uint32_t vocab_size,
    const uint32_t* base_gen_counts,
    const uint32_t* per_node_grammar_bits,
    const uint8_t* per_node_grammar_armed,
    const ShardedGpuSamplingParams& params,
    GpuTreeVerifyOutcome& out_gpu_32b,
    size_t* out_pair_ag16_bytes)
{
    out_gpu_32b = GpuTreeVerifyOutcome{};
    if (!full_raw_logits || vocab_size == 0u || !tree_cmd.validate_topology()) return;

    const uint32_t nranks  = (params.world_size > 0u) ? params.world_size : 16u;
    const uint32_t V_local = vocab_size / nranks;
    const uint16_t W       = tree_cmd.num_nodes;
    const uint32_t g_words = (vocab_size + 31u) / 32u;
    const uint64_t s_seed  = host_derive_philox_step_seed(tree_cmd.philox_seed, tree_cmd.philox_step);
    constexpr uint32_t kDomainGumbel = 0x53313647u;

    /* Each rank r in 0..15 runs s16_gpu_sharded_penalty_grammar_gumbel_max_kernel independently
     * on its local [W, V_local] shard (ZERO exp() / softmax!), producing 8 B/row ShardedGumbelWinner */
    std::vector<ShardedGumbelWinner> ag16_winners(static_cast<size_t>(W) * nranks,
                                                  ShardedGumbelWinner{-std::numeric_limits<float>::infinity(), -1});

    for (uint16_t u = 0u; u < W; ++u) {
        const bool g_armed = (per_node_grammar_bits != nullptr) &&
                             ((per_node_grammar_armed == nullptr) || (per_node_grammar_armed[u] != 0u));
        bool dead_grammar = false;
        if (g_armed) {
            uint32_t any_bits = 0u;
            const uint32_t* g_row = per_node_grammar_bits + static_cast<size_t>(u) * g_words;
            for (uint32_t w = 0u; w < g_words; ++w) any_bits |= g_row[w];
            dead_grammar = (any_bits == 0u);
        }

        const uint64_t seq_pos =
            static_cast<uint64_t>(tree_cmd.base_pos) + tree_cmd.nodes[u].depth;

        std::vector<std::vector<float>> shards(nranks);
        float maximum = -INFINITY;
        for (uint32_t r = 0u; r < nranks; ++r) {
            const uint32_t v_off = r * V_local;
            transform_shard_node_logits(
                tree_cmd, u,
                full_raw_logits + static_cast<size_t>(u) * vocab_size + v_off,
                V_local, v_off, g_words, base_gen_counts,
                per_node_grammar_bits, g_armed, dead_grammar, params,
                shards[r]);
            for (float lv : shards[r]) maximum = std::max(maximum, lv);
        }
        const double inv_t = tree_cmd.temperature > 0.f ? 1.0 / tree_cmd.temperature : 1.0;
        for (uint32_t r = 0u; r < nranks; ++r) {
            const uint32_t v_off = r * V_local;
            float   best_g = -std::numeric_limits<float>::infinity();
            int32_t best_t = -1;
            for (uint32_t vl = 0u; vl < V_local; ++vl) {
                const float z = shards[r][vl];
                if (!std::isfinite(z)) continue;
                const uint32_t gv = v_off + vl;
                const double u_f64 = host_philox4x32_uniform_f64(s_seed, seq_pos, gv, kDomainGumbel);
                const float g_sc = centered_gumbel_score(z, maximum, inv_t, -std::log(-std::log(u_f64)));
                const int32_t gid  = static_cast<int32_t>(gv);
                if (g_sc > best_g || (g_sc == best_g && (best_t < 0 || gid < best_t))) {
                    best_g = g_sc;
                    best_t = gid;
                }
            }
            ag16_winners[static_cast<size_t>(u) * nranks + r] = ShardedGumbelWinner{best_g, best_t};
        }
    }

    if (out_pair_ag16_bytes != nullptr) {
        /* One row maximum and one winner per rank. */
        *out_pair_ag16_bytes = static_cast<size_t>(W) * nranks * (sizeof(float) + sizeof(ShardedGumbelWinner));
    }

    /* Reduce 16 x 8 B/row winners and walk speculative tree */
    uint16_t cur_node  = 0u;
    int32_t  bonus_tok = 0;
    float    bonus_sc  = -std::numeric_limits<float>::infinity();

    while (true) {
        ShardedGumbelWinner win{-std::numeric_limits<float>::infinity(), 0};
        bool has_any = false;
        for (uint32_t r = 0u; r < nranks; ++r) {
            const auto cand = ag16_winners[static_cast<size_t>(cur_node) * nranks + r];
            if (cand.best_tok < 0) continue;
            if (!has_any || cand.best_gumbel > win.best_gumbel ||
                (cand.best_gumbel == win.best_gumbel && cand.best_tok < win.best_tok)) {
                win     = cand;
                has_any = true;
            }
        }

        int32_t matched = -1;
        for (uint16_t c = static_cast<uint16_t>(cur_node + 1u); c < W; ++c) {
            if (tree_cmd.nodes[c].parent_idx == static_cast<int16_t>(cur_node) &&
                tree_cmd.nodes[c].token_id == win.best_tok) {
                matched = static_cast<int32_t>(c);
                break;
            }
        }
        if (matched >= 0) {
            cur_node = static_cast<uint16_t>(matched);
        } else {
            bonus_tok = win.best_tok;
            bonus_sc  = win.best_gumbel;
            break;
        }
    }

    uint16_t path[kMaxWireTreeNodes]{};
    const uint32_t tau = tree_cmd.extract_root_to_leaf_path(cur_node, path);
    uint32_t pmask = 0u;
    for (uint32_t s = 0u; s < tau; ++s) pmask |= (1u << path[s]);

    out_gpu_32b.accepted_leaf_idx  = cur_node;
    out_gpu_32b.committed_count    = static_cast<uint16_t>(tau);
    out_gpu_32b.accepted_path_mask = pmask;
    out_gpu_32b.bonus_token_id     = bonus_tok;
    out_gpu_32b.accepted_logprob   = bonus_sc;
    out_gpu_32b.philox_step_used   = tree_cmd.philox_step;
    out_gpu_32b.slot               = tree_cmd.slot;
    out_gpu_32b.flags              = static_cast<uint32_t>(SpecVerifyMode::kSharedGumbel);
}

void emulate_16way_sharded_gpu_nucleus_tree_verify(
    const WireTreeCmd& tree_cmd,
    const float* full_raw_logits,
    uint32_t vocab_size,
    const uint32_t* base_gen_counts,
    const uint32_t* per_node_grammar_bits,
    const uint8_t* per_node_grammar_armed,
    const ShardedGpuSamplingParams& params,
    GpuTreeVerifyOutcome& out_gpu_32b,
    size_t* out_ar16_collective_bytes)
{
    out_gpu_32b = GpuTreeVerifyOutcome{};
    if (!full_raw_logits || vocab_size == 0u || !tree_cmd.validate_topology()) return;

    const uint32_t nranks  = (params.world_size > 0u) ? params.world_size : 16u;
    const uint32_t V_local = vocab_size / nranks;
    const uint16_t W       = tree_cmd.num_nodes;
    const uint32_t g_words = (vocab_size + 31u) / 32u;
    const uint64_t s_seed  = host_derive_philox_step_seed(tree_cmd.philox_seed, tree_cmd.philox_step);
    const auto     mode    = static_cast<SpecVerifyMode>(tree_cmd.verify_mode);

    constexpr uint32_t kDomainGumbel   = 0x53313647u;
    constexpr uint32_t kDomainUniform  = 0x42565531u;
    constexpr uint32_t kDomainBlockU   = 0x424C4B55u;
    constexpr uint32_t kDomainResidual = 0x42565231u;

    size_t collective_bytes = 0u;

    /* Per-node distributed results obtained strictly via 64 B/row AR16 & 16x8 B PAIR_AG16 */
    std::vector<std::array<double, kMaxWireTreeNodes>> node_child_probs(W);
    std::vector<ShardedGumbelWinner> node_kept_win(W, {-std::numeric_limits<float>::infinity(), 0});
    std::vector<ShardedGumbelWinner> node_resid_win(W, {-std::numeric_limits<float>::infinity(), -1});

    for (uint16_t u = 0u; u < W; ++u) {
        node_child_probs[u].fill(0.0);

        const bool g_armed = (per_node_grammar_bits != nullptr) &&
                             ((per_node_grammar_armed == nullptr) || (per_node_grammar_armed[u] != 0u));
        bool dead_grammar = false;
        if (g_armed) {
            uint32_t any_bits = 0u;
            const uint32_t* g_row = per_node_grammar_bits + static_cast<size_t>(u) * g_words;
            for (uint32_t w = 0u; w < g_words; ++w) any_bits |= g_row[w];
            dead_grammar = (any_bits == 0u);
        }

        /* Step 1: Each shard r in 0..15 transforms ONLY its local [V_local] logits */
        std::vector<std::vector<float>> shard_z(nranks);
        float global_max = -std::numeric_limits<float>::infinity();
        float global_min = std::numeric_limits<float>::infinity();
        uint32_t total_valid = 0u;

        for (uint32_t r = 0u; r < nranks; ++r) {
            const uint32_t v_off = r * V_local;
            transform_shard_node_logits(
                tree_cmd, u,
                full_raw_logits + static_cast<size_t>(u) * vocab_size + v_off,
                V_local, v_off, g_words, base_gen_counts,
                per_node_grammar_bits, g_armed, dead_grammar, params,
                shard_z[r]);
            for (uint32_t vl = 0u; vl < V_local; ++vl) {
                const float z = shard_z[r][vl];
                if (std::isfinite(z)) {
                    global_max = std::max(global_max, z);
                    global_min = std::min(global_min, z);
                    ++total_valid;
                }
            }
        }
        collective_bytes += sizeof(ShardedNucleusAr16Summary); /* 64 B/row scalar max/min/count AR16 */

        if (total_valid == 0u || !std::isfinite(global_max)) {
            node_kept_win[u] = ShardedGumbelWinner{0.0f, 0};
            continue;
        }

        if (tree_cmd.temperature > 0.f) {
            const double inv_t = 1.0 / tree_cmd.temperature;
            total_valid = 0;
            global_min = 0;
            for (auto& shard : shard_z) {
                for (auto& z : shard) {
                    const double scaled = (static_cast<double>(z) - global_max) * inv_t;
                    z = scaled < -87.0 ? -INFINITY : static_cast<float>(scaled);
                    if (std::isfinite(z)) {
                        global_min = std::min(global_min, z);
                        ++total_valid;
                    }
                }
            }
            global_max = 0;
        }

        /* Step 2: Optional distributed Top-K (64 B/row 16-bin count AR16 zoom, 0 vocab AllGather!) */
        if (params.top_k > 0 && static_cast<uint32_t>(params.top_k) < total_valid) {
            const uint32_t k_need = static_cast<uint32_t>(params.top_k);
            double lo = static_cast<double>(global_min);
            double hi = static_cast<double>(global_max);
            bool lo_inc = true;
            uint32_t rem_k = k_need;

            for (int pass = 0; pass < 14; ++pass) {
                if (hi - lo <= 1e-12) break;
                double edge[17]{};
                edge[0]  = hi;
                edge[16] = lo;
                for (int b = 1; b < 16; ++b) {
                    edge[b] = hi - (hi - lo) * (static_cast<double>(b) * 0.0625);
                }

                ShardedNucleusAr16Summary ar_cnt{};
                for (uint32_t r = 0u; r < nranks; ++r) {
                    for (uint32_t vl = 0u; vl < V_local; ++vl) {
                        const float z = shard_z[r][vl];
                        if (!std::isfinite(z)) continue;
                        const double zd = static_cast<double>(z);
                        if (zd > hi || (lo_inc ? (zd < lo) : (zd <= lo))) continue;
                        int b = 15;
                        for (int kb = 0; kb < 15; ++kb) {
                            if (zd > edge[kb + 1]) {
                                b = kb;
                                break;
                            }
                        }
                        ar_cnt.bins[b] += 1.0f;
                    }
                }
                collective_bytes += sizeof(ShardedNucleusAr16Summary);

                uint32_t cum_c = 0u;
                int chosen_b   = 15;
                for (int b = 0; b < 16; ++b) {
                    const uint32_t bc = static_cast<uint32_t>(ar_cnt.bins[b] + 0.5f);
                    if (cum_c + bc >= rem_k) {
                        chosen_b = b;
                        break;
                    }
                    cum_c += bc;
                }
                rem_k -= cum_c;
                lo_inc = (chosen_b == 15) ? lo_inc : false;
                hi     = edge[chosen_b];
                lo     = edge[chosen_b + 1];
            }

            /* Resolve exact IEEE-754 float pivot & lowest-global_v tie budget via 1 x 64 B AR16 */
            float tau_k = -std::numeric_limits<float>::infinity();
            for (uint32_t r = 0u; r < nranks; ++r) {
                for (uint32_t vl = 0u; vl < V_local; ++vl) {
                    const float z = shard_z[r][vl];
                    if (!std::isfinite(z)) continue;
                    const double zd = static_cast<double>(z);
                    if (zd <= hi && (lo_inc ? (zd >= lo) : (zd > lo))) {
                        tau_k = std::max(tau_k, z);
                    }
                }
            }
            uint32_t strict_above = 0u;
            uint32_t rank_ties[16]{};
            for (uint32_t r = 0u; r < nranks; ++r) {
                for (uint32_t vl = 0u; vl < V_local; ++vl) {
                    const float z = shard_z[r][vl];
                    if (!std::isfinite(z)) continue;
                    if (z > tau_k) ++strict_above;
                    else if (z == tau_k && r < 16u) ++rank_ties[r];
                }
            }
            collective_bytes += sizeof(ShardedNucleusAr16Summary);

            uint32_t tie_need = (k_need > strict_above) ? (k_need - strict_above) : 0u;
            int32_t max_tie_gv = -1;
            for (uint32_t r = 0u; r < nranks && tie_need > 0u; ++r) {
                for (uint32_t vl = 0u; vl < V_local && tie_need > 0u; ++vl) {
                    if (shard_z[r][vl] == tau_k) {
                        max_tie_gv = static_cast<int32_t>(r * V_local + vl);
                        --tie_need;
                    }
                }
            }

            for (uint32_t r = 0u; r < nranks; ++r) {
                for (uint32_t vl = 0u; vl < V_local; ++vl) {
                    const float z = shard_z[r][vl];
                    const int32_t gv = static_cast<int32_t>(r * V_local + vl);
                    if (!(z > tau_k || (z == tau_k && gv <= max_tie_gv))) {
                        shard_z[r][vl] = -std::numeric_limits<float>::infinity();
                    }
                }
            }
        }

        /* Step 3: Distributed sum-exp Z_total & optional Top-P 64 B/row 16-bin AR16 zoom */
        double Z_total = 0.0;
        float kept_min = std::numeric_limits<float>::infinity();
        for (uint32_t r = 0u; r < nranks; ++r) {
            for (uint32_t vl = 0u; vl < V_local; ++vl) {
                const float z = shard_z[r][vl];
                if (std::isfinite(z)) {
                    Z_total += std::exp(static_cast<double>(z) - static_cast<double>(global_max));
                    kept_min = std::min(kept_min, z);
                }
            }
        }
        collective_bytes += sizeof(ShardedNucleusAr16Summary);

        float   tau_p      = -std::numeric_limits<float>::infinity();
        int32_t max_tie_gv = 0x7FFFFFFF;

        if (tree_cmd.top_p > 0.0f && tree_cmd.top_p < 1.0f && std::isfinite(kept_min)) {
            const double target_mass = static_cast<double>(tree_cmd.top_p) * Z_total;
            double lo = static_cast<double>(kept_min);
            double hi = static_cast<double>(global_max);
            bool lo_inc = true;
            double rem_mass = target_mass;

            for (int pass = 0; pass < 14; ++pass) {
                if (hi - lo <= 1e-12) break;
                double edge[17]{};
                edge[0]  = hi;
                edge[16] = lo;
                for (int b = 1; b < 16; ++b) {
                    edge[b] = hi - (hi - lo) * (static_cast<double>(b) * 0.0625);
                }

                double bin_mass[16]{};
                for (uint32_t r = 0u; r < nranks; ++r) {
                    for (uint32_t vl = 0u; vl < V_local; ++vl) {
                        const float z = shard_z[r][vl];
                        if (!std::isfinite(z)) continue;
                        const double zd = static_cast<double>(z);
                        if (zd > hi || (lo_inc ? (zd < lo) : (zd <= lo))) continue;
                        int b = 15;
                        for (int kb = 0; kb < 15; ++kb) {
                            if (zd > edge[kb + 1]) {
                                b = kb;
                                break;
                            }
                        }
                        bin_mass[b] += std::exp(zd - static_cast<double>(global_max));
                    }
                }
                collective_bytes += sizeof(ShardedNucleusAr16Summary); /* 64 B/row 16-bin AR16 */

                double cum_m = 0.0;
                int chosen_b = 15;
                for (int b = 0; b < 16; ++b) {
                    if (cum_m + bin_mass[b] >= rem_mass - 1e-15) {
                        chosen_b = b;
                        break;
                    }
                    cum_m += bin_mass[b];
                }
                rem_mass = std::max(0.0, rem_mass - cum_m);
                lo_inc   = (chosen_b == 15) ? lo_inc : false;
                hi       = edge[chosen_b];
                lo       = edge[chosen_b + 1];
            }

            bool found_tau = false;
            for (uint32_t r = 0u; r < nranks; ++r) {
                for (uint32_t vl = 0u; vl < V_local; ++vl) {
                    const float z = shard_z[r][vl];
                    if (!std::isfinite(z)) continue;
                    const double zd = static_cast<double>(z);
                    if (zd <= hi && (lo_inc ? (zd >= lo) : (zd > lo))) {
                        tau_p = found_tau ? std::max(tau_p, z) : z;
                        found_tau = true;
                    }
                }
            }
            if (!found_tau) tau_p = global_max;

            /* Exact lowest-global_v tie resolution at boundary logit == tau_p */
            double above_norm = 0.0;
            uint32_t above_cnt = 0u;
            for (uint32_t r = 0u; r < nranks; ++r) {
                for (uint32_t vl = 0u; vl < V_local; ++vl) {
                    const float z = shard_z[r][vl];
                    if (std::isfinite(z) && z > tau_p) {
                        above_norm += std::exp(static_cast<double>(z) - static_cast<double>(global_max)) / Z_total;
                        ++above_cnt;
                    }
                }
            }
            collective_bytes += sizeof(ShardedNucleusAr16Summary);

            const double tie_unit_norm =
                std::exp(static_cast<double>(tau_p) - static_cast<double>(global_max)) / Z_total;
            double run_norm = above_norm;
            uint32_t kept_cnt = above_cnt;
            max_tie_gv = -1;
            if (run_norm < static_cast<double>(tree_cmd.top_p) || kept_cnt == 0u) {
                for (uint32_t r = 0u; r < nranks; ++r) {
                    for (uint32_t vl = 0u; vl < V_local; ++vl) {
                        if (shard_z[r][vl] == tau_p) {
                            max_tie_gv = static_cast<int32_t>(r * V_local + vl);
                            run_norm += tie_unit_norm;
                            ++kept_cnt;
                            if (run_norm >= static_cast<double>(tree_cmd.top_p)) break;
                        }
                    }
                    if (run_norm >= static_cast<double>(tree_cmd.top_p) && kept_cnt > 0u) break;
                }
            }
        }

        /* Step 4: Per-shard kept partition sum, child probabilities, & local Gumbel-Max winners */
        double kept_Z = 0.0;
        for (uint32_t r = 0u; r < nranks; ++r) {
            for (uint32_t vl = 0u; vl < V_local; ++vl) {
                const float z = shard_z[r][vl];
                const int32_t gv = static_cast<int32_t>(r * V_local + vl);
                if (std::isfinite(z) && (z > tau_p || (z == tau_p && gv <= max_tie_gv))) {
                    kept_Z += std::exp(static_cast<double>(z) - static_cast<double>(global_max));
                }
            }
        }
        collective_bytes += sizeof(ShardedNucleusAr16Summary);

        const uint64_t seq_pos =
            static_cast<uint64_t>(tree_cmd.base_pos) + tree_cmd.nodes[u].depth;
        double best_kept_f64  = -std::numeric_limits<double>::infinity();
        int32_t best_kept_id  = 0;
        double best_resid_f64 = -std::numeric_limits<double>::infinity();
        int32_t best_resid_id = -1;

        for (uint32_t r = 0u; r < nranks; ++r) {
            double r_kept_sc  = -std::numeric_limits<double>::infinity();
            int32_t r_kept_id = -1;
            double r_res_sc   = -std::numeric_limits<double>::infinity();
            int32_t r_res_id  = -1;

            for (uint32_t vl = 0u; vl < V_local; ++vl) {
                const float z = shard_z[r][vl];
                const uint32_t gv_u = r * V_local + vl;
                const int32_t  gv   = static_cast<int32_t>(gv_u);
                if (!(std::isfinite(z) && (z > tau_p || (z == tau_p && gv <= max_tie_gv)))) {
                    continue;
                }
                const double pv =
                    std::exp(static_cast<double>(z) - static_cast<double>(global_max)) / kept_Z;

                bool is_child = false;
                for (uint16_t c = static_cast<uint16_t>(u + 1u); c < W; ++c) {
                    if (tree_cmd.nodes[c].parent_idx == static_cast<int16_t>(u) &&
                        tree_cmd.nodes[c].token_id == gv) {
                        is_child = true;
                        node_child_probs[u][c] = pv;
                    }
                }

                const double uk  = host_philox4x32_uniform_f64(s_seed, seq_pos, gv_u, kDomainGumbel);
                const double sck = pv / (-std::log(uk));
                if (sck > r_kept_sc || (sck == r_kept_sc && (r_kept_id < 0 || gv < r_kept_id))) {
                    r_kept_sc = sck;
                    r_kept_id = gv;
                }

                if (!is_child) {
                    const double ur  = host_philox4x32_uniform_f64(s_seed, seq_pos, gv_u, kDomainResidual);
                    const double scr = pv / (-std::log(ur));
                    if (scr > r_res_sc || (scr == r_res_sc && (r_res_id < 0 || gv < r_res_id))) {
                        r_res_sc = scr;
                        r_res_id = gv;
                    }
                }
            }

            if (r_kept_id >= 0 &&
                (r_kept_sc > best_kept_f64 ||
                 (r_kept_sc == best_kept_f64 && r_kept_id < best_kept_id))) {
                best_kept_f64 = r_kept_sc;
                best_kept_id  = r_kept_id;
            }
            if (r_res_id >= 0 &&
                (r_res_sc > best_resid_f64 ||
                 (r_res_sc == best_resid_f64 && (best_resid_id < 0 || r_res_id < best_resid_id)))) {
                best_resid_f64 = r_res_sc;
                best_resid_id  = r_res_id;
            }
        }
        collective_bytes += nranks * 2u * sizeof(ShardedGumbelWinner);

        node_kept_win[u]  = ShardedGumbelWinner{static_cast<float>(best_kept_f64), best_kept_id};
        node_resid_win[u] = ShardedGumbelWinner{static_cast<float>(best_resid_f64), best_resid_id};
    }

    if (out_ar16_collective_bytes != nullptr) {
        *out_ar16_collective_bytes = collective_bytes;
    }

    /* Step 5: Device Phase-1 Tree Walk (kSharedGumbel / kBlockVerify / kOtFork) -> 32 B/slot */
    uint16_t subtree_sz[kMaxWireTreeNodes]{};
    if (mode == SpecVerifyMode::kBlockVerify) {
        for (int i = static_cast<int>(W) - 1; i >= 0; --i) {
            subtree_sz[i] = static_cast<uint16_t>(subtree_sz[i] + 1u);
            const int16_t p = tree_cmd.nodes[i].parent_idx;
            if (p >= 0 && static_cast<uint16_t>(p) < W) {
                subtree_sz[p] = static_cast<uint16_t>(subtree_sz[p] + subtree_sz[i]);
            }
        }
    }

    const uint32_t c_dom =
        (mode == SpecVerifyMode::kBlockVerify) ? kDomainBlockU : kDomainUniform;

    uint16_t cur_node  = 0u;
    int32_t  bonus_tok = 0;
    float    bonus_sc  = 0.0f;

    while (true) {
        uint16_t children[kMaxWireTreeNodes]{};
        uint32_t n_ch = 0u;
        for (uint16_t c = static_cast<uint16_t>(cur_node + 1u); c < W; ++c) {
            if (tree_cmd.nodes[c].parent_idx == static_cast<int16_t>(cur_node)) {
                children[n_ch++] = c;
            }
        }

        if (mode == SpecVerifyMode::kSharedGumbel) {
            const auto win = node_kept_win[cur_node];
            int32_t matched = -1;
            for (uint32_t j = 0u; j < n_ch; ++j) {
                if (tree_cmd.nodes[children[j]].token_id == win.best_tok) {
                    matched = static_cast<int32_t>(children[j]);
                    break;
                }
            }
            if (matched >= 0) {
                cur_node = static_cast<uint16_t>(matched);
                continue;
            }
            bonus_tok = win.best_tok;
            bonus_sc  = win.best_gumbel;
            break;
        }

        if (n_ch == 0u) {
            const auto r_leaf = node_resid_win[cur_node];
            if (r_leaf.best_tok >= 0) {
                bonus_tok = r_leaf.best_tok;
                bonus_sc  = r_leaf.best_gumbel;
            } else {
                bonus_tok = node_kept_win[cur_node].best_tok;
                bonus_sc  = node_kept_win[cur_node].best_gumbel;
            }
            break;
        }

        if (mode == SpecVerifyMode::kBlockVerify && n_ch > 1u) {
            std::sort(children, children + n_ch, [&](uint16_t a, uint16_t b) {
                if (subtree_sz[a] != subtree_sz[b]) return subtree_sz[a] > subtree_sz[b];
                return a < b;
            });
        }

        const uint64_t seq_pos =
            static_cast<uint64_t>(tree_cmd.base_pos) + tree_cmd.nodes[cur_node].depth;

        double   rem            = 1.0;
        int32_t  accepted_child = -1;
        int32_t  last_pos_child = -1;
        int32_t  tested_toks[kMaxWireTreeNodes]{};
        uint32_t n_tested       = 0u;

        for (uint32_t j = 0u; j < n_ch; ++j) {
            const uint16_t c   = children[j];
            const int32_t  tok = tree_cmd.nodes[c].token_id;
            bool dup = false;
            for (uint32_t k = 0u; k < n_tested; ++k) {
                if (tested_toks[k] == tok) {
                    dup = true;
                    break;
                }
            }
            if (dup) continue;
            tested_toks[n_tested++] = tok;

            const double pc = node_child_probs[cur_node][c];
            if (pc <= 0.0) continue;
            last_pos_child = static_cast<int32_t>(c);
            if (rem <= 0.0) {
                accepted_child = static_cast<int32_t>(c);
                break;
            }
            const double alpha = std::clamp(pc / rem, 0.0, 1.0);
            const double u_d   = host_philox4x32_uniform_f64(
                s_seed, seq_pos, static_cast<uint32_t>(c), c_dom);
            if (u_d < alpha) {
                accepted_child = static_cast<int32_t>(c);
                break;
            }
            rem = std::max(0.0, rem - pc);
        }

        if (accepted_child >= 0) {
            cur_node = static_cast<uint16_t>(accepted_child);
            continue;
        }

        const auto r_win = node_resid_win[cur_node];
        if (rem <= 1e-7 && r_win.best_tok < 0 && last_pos_child >= 0) {
            cur_node = static_cast<uint16_t>(last_pos_child);
            continue;
        }
        if (r_win.best_tok >= 0) {
            bonus_tok = r_win.best_tok;
            bonus_sc  = r_win.best_gumbel;
        } else {
            bonus_tok = node_kept_win[cur_node].best_tok;
            bonus_sc  = node_kept_win[cur_node].best_gumbel;
        }
        break;
    }

    uint16_t path[kMaxWireTreeNodes]{};
    const uint32_t tau = tree_cmd.extract_root_to_leaf_path(cur_node, path);
    uint32_t pmask = 0u;
    for (uint32_t s = 0u; s < tau; ++s) pmask |= (1u << path[s]);

    out_gpu_32b.accepted_leaf_idx  = cur_node;
    out_gpu_32b.committed_count    = static_cast<uint16_t>(tau);
    out_gpu_32b.accepted_path_mask = pmask;
    out_gpu_32b.bonus_token_id     = bonus_tok;
    out_gpu_32b.accepted_logprob   = bonus_sc;
    out_gpu_32b.philox_step_used   = tree_cmd.philox_step;
    out_gpu_32b.slot               = tree_cmd.slot;
    out_gpu_32b.flags              = static_cast<uint32_t>(tree_cmd.verify_mode);
}

} // namespace s16::kernels
