#include <algorithm>
#include <array>
#include <cmath>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <dlfcn.h>
#include <limits>
#include <numeric>
#include <string>
#include <vector>

#include "s16_cpu_ref.hpp"
#include "s16_sampling.hpp"
#include "moe_rounding.hpp"
#include "s16_kernels.cuh"
#include "s16_rdma.hpp"
#include "s16_topo.hpp"
#include "s16_decode_limits.hpp"
#include "s16_boundary_profile.hpp"
#include "dsa_radix_cases.hpp"

namespace {

int g_failures = 0;

#define S16_CHECK(cond, msg)                                                        \
    do {                                                                            \
        if (!(cond)) {                                                              \
            std::fprintf(stderr, "[FAIL] %s:%d: %s\n", __FILE__, __LINE__, (msg));  \
            ++g_failures;                                                           \
        }                                                                           \
    } while (0)

uint32_t splitmix32(uint64_t& state) noexcept {
    uint64_t z = (state += 0x9E3779B97F4A7C15ULL);
    z = (z ^ (z >> 30u)) * 0xBF58476D1CE4E5B9ULL;
    z = (z ^ (z >> 27u)) * 0x94D049BB133111EBULL;
    return static_cast<uint32_t>(z ^ (z >> 31u));
}

float rand_uniform(uint64_t& state, float lo = -1.5f, float hi = 1.5f) noexcept {
    const float u = static_cast<float>(splitmix32(state) & 0x00FFFFFFu) / static_cast<float>(0x01000000u);
    return lo + u * (hi - lo);
}

/* Self-contained scalar MXFP8 x MXFP4 oracle matching s16::cpu_ref::gemm_mxfp8_mxfp4_f32 */
void local_oracle_gemm_mxfp8_mxfp4(
    const s16::bf16_t* act_bf16,
    const s16::mxfp4_e2m1x2_t* wt_packed,
    const s16::ue8m0_t* wt_scales_rm,
    float* out_f32,
    uint32_t M,
    uint32_t N,
    uint32_t K) noexcept
{
    const uint32_t k_blocks = K >> 5u;
    for (uint32_t m = 0u; m < M; ++m) {
        for (uint32_t n = 0u; n < N; ++n) {
            float sum = 0.0f;
            for (uint32_t kb = 0u; kb < k_blocks; ++kb) {
                s16::fp8_e4m3_t act_q[32];
                s16::ue8m0_t act_s{};
                s16::quantize_mxfp8_block32_bf16(
                    act_bf16 + static_cast<size_t>(m) * K + kb * 32u,
                    act_q,
                    act_s);
                sum += s16::dot_mxfp8_mxfp4_block32(
                    act_q,
                    act_s,
                    wt_packed + static_cast<size_t>(n) * (K >> 1u) + kb * 16u,
                    wt_scales_rm[static_cast<size_t>(n) * k_blocks + kb]);
            }
            out_f32[static_cast<size_t>(m) * N + n] = sum;
        }
    }
}

void local_oracle_gemm_bf16(
    const s16::bf16_t* a,
    const s16::bf16_t* b,
    float* out_f32,
    uint32_t M,
    uint32_t N,
    uint32_t K) noexcept
{
    for (uint32_t m = 0u; m < M; ++m) {
        for (uint32_t n = 0u; n < N; ++n) {
            float s = 0.0f;
            for (uint32_t k = 0u; k < K; ++k) {
                s += a[static_cast<size_t>(m) * K + k].to_float() *
                     b[static_cast<size_t>(n) * K + k].to_float();
            }
            out_f32[static_cast<size_t>(m) * N + n] = s;
        }
    }
}

/* 1. Test SMEM static bounds (<= 101,376 B), 48-SM persistent grids, 24 graph buckets, VMM */
void test_sm121_hardware_planners_and_smem_bounds() {
    const auto& specs = s16::kernels::query_all_sm121_kernel_smem_specs();
    S16_CHECK(specs.size() >= 16u, "expected >= 16 registered sm_121a kernel SMEM specs");
    for (const auto& sp : specs) {
        S16_CHECK(sp.smem_bytes <= S16_GB10_MAX_OPTIN_SMEM_BYTES,
                  "kernel SMEM exceeds GB10 sm_121a 101,376 B (99 KiB) limit");
        S16_CHECK(sp.threads_per_cta >= 32u && (sp.threads_per_cta % 32u) == 0u,
                  "CTA threads must be an exact multiple of warp size 32");
    }

    /* Verify 48-SM persistent grid quantization */
    S16_CHECK(s16::sm121::quantize_persistent_grid_48(1u)   == 48u,  "grid quantize 1 -> 48");
    S16_CHECK(s16::sm121::quantize_persistent_grid_48(48u)  == 48u,  "grid quantize 48 -> 48");
    S16_CHECK(s16::sm121::quantize_persistent_grid_48(69u)  == 96u,  "grid quantize 69 -> 96");
    S16_CHECK(s16::sm121::quantize_persistent_grid_48(144u) == 144u, "grid quantize 144 -> 144");
    S16_CHECK(s16::sm121::quantize_persistent_grid_48(180u) == 192u, "grid quantize 180 -> 192");

    /* Verify 24 canonical CUDA Graph buckets M = 1..192 */
    S16_CHECK(s16::sm121::kCanonicalGraphBuckets.size() == 26u, "must have 26 graph buckets");
    S16_CHECK(s16::sm121::select_graph_bucket_m(1u)   == 1u,   "bucket M=1");
    S16_CHECK(s16::sm121::select_graph_bucket_m(9u)   == 10u,  "bucket M=9 -> 10");
    S16_CHECK(s16::sm121::select_graph_bucket_m(24u)  == 24u,  "bucket M=24 -> 24");
    S16_CHECK(s16::sm121::select_graph_bucket_m(150u) == 160u, "bucket M=150 -> 160");
    S16_CHECK(s16::sm121::select_graph_bucket_m(193u) == 256u, "bucket M=193 -> 256");
    S16_CHECK(s16::sm121::select_graph_bucket_m(257u) == 0u, "bucket M>256 -> ungraphed 0");
    for (size_t i = 0u; i < s16::sm121::kNumGraphBuckets; ++i) {
        const uint32_t b = s16::sm121::kCanonicalGraphBuckets[i];
        S16_CHECK(s16::sm121::graph_bucket_index(b) == static_cast<int32_t>(i),
                  "graph_bucket_index round-trip");
    }

    /* Verify 2 MiB VMM OwnerCache slab planner on full Kimi K3.1 Pro 1,049,600-token pool */
    const auto k31 = S16ModelConfig::kimi_k31_pro();
    const auto vmm_plan = s16::kernels::plan_elastic_vmm_kv(k31, S16_K31_VERIFIED_KV_POOL_TOKENS, 64u, 8u);
    S16_CHECK((vmm_plan.reserved_va_bytes % s16::kVmmGranularityBytes) == 0u,
              "reserved VA must be 2 MiB aligned");
    S16_CHECK(vmm_plan.reserved_va_bytes >= 5457920000ULL,
              "1,049,600 tokens x 5,200 B/tok must reserve >= 5.083 GiB");
    S16_CHECK(vmm_plan.mapped_physical_bytes == 11ULL * s16::kVmmGranularityBytes,
              "64 pages x 332,800 B = 21.3 MB -> 11 x 2 MiB slabs");
}

/* 2. Test 0-ULP Warp-Lane m16n8k32 MXFP8xMXFP4 + SfAtom32x4 + Hybrid 1b/2b + InlineW2ScaleDesc */
void test_m16n8k32_mxfp8_mxfp4_and_scale_swizzles() {
    uint64_t rng = 0x121A516FA57ULL;
    const uint32_t M = 37u;  /* intentionally non-multiple of 16 to test boundary tiles! */
    const uint32_t N = 53u;  /* intentionally non-multiple of 8! */
    const uint32_t K = 384u; /* 12 K-blocks of 32 = 3 SfAtom32x4 K-atoms */
    const uint32_t k_blocks = K >> 5u;

    std::vector<s16::bf16_t> act(static_cast<size_t>(M) * K);
    for (auto& x : act) x = s16::bf16_t::from_float(rand_uniform(rng, -3.0f, 3.0f));

    std::vector<s16::mxfp4_e2m1x2_t> wt_packed(static_cast<size_t>(N) * (K >> 1u));
    std::vector<s16::ue8m0_t> wt_scales_rm(static_cast<size_t>(N) * k_blocks);
    std::vector<uint8_t> hybrid_blob;
    std::vector<uint32_t> hybrid_offs(N);
    std::vector<s16::InlineW2ScaleDesc> inline_descs(N);

    for (uint32_t n = 0u; n < N; ++n) {
        /* Vary dynamic range per row so Mode-1 (1b), Mode-2 (2b), and Mode-0 (raw) all get exercised! */
        const float row_mag = (n % 3u == 0u) ? 0.8f : (n % 3u == 1u) ? 2.5f : 12.0f;
        for (uint32_t kb = 0u; kb < k_blocks; ++kb) {
            float w_in[32];
            const float blk_mult = (n % 3u == 0u)
                                       ? ((kb & 1u) ? 1.0f : 1.8f)
                                       : ((n % 3u == 1u) ? static_cast<float>(1u << (kb % 3u))
                                                         : static_cast<float>(1u << (kb % 6u)));
            for (int j = 0; j < 32; ++j) {
                w_in[j] = rand_uniform(rng, -row_mag, row_mag) * blk_mult;
            }
            s16::quantize_mxfp4_block32(
                w_in,
                wt_packed.data() + static_cast<size_t>(n) * (K >> 1u) + kb * 16u,
                wt_scales_rm[static_cast<size_t>(n) * k_blocks + kb]);
        }

        hybrid_offs[n] = static_cast<uint32_t>(hybrid_blob.size());
        const s16::ue8m0_t* row_sc = wt_scales_rm.data() + static_cast<size_t>(n) * k_blocks;
        s16::encode_ue8m0_row_hybrid(row_sc, k_blocks, hybrid_blob);
        (void)s16::InlineW2ScaleDesc::try_pack(row_sc, k_blocks, inline_descs[n]);
    }

    /* Verify SfAtom32x4 swizzle <-> unswizzle round-trip */
    std::vector<s16::ue8m0_t> wt_scales_sf(s16::SfAtom32x4::swizzled_size_bytes(N, k_blocks));
    std::vector<s16::ue8m0_t> unswizzled(wt_scales_rm.size());
    s16::SfAtom32x4::swizzle_scales(wt_scales_rm.data(), N, k_blocks, wt_scales_sf.data());
    s16::SfAtom32x4::unswizzle_scales(wt_scales_sf.data(), N, k_blocks, unswizzled.data());
    S16_CHECK(unswizzled == wt_scales_rm, "SfAtom32x4 swizzle/unswizzle 0-bit round-trip");

    std::vector<float> ref_out(static_cast<size_t>(M) * N, 0.0f);
    std::vector<float> sf_out(static_cast<size_t>(M) * N, -1.0f);
    std::vector<float> hyb_out(static_cast<size_t>(M) * N, -1.0f);

    local_oracle_gemm_mxfp8_mxfp4(act.data(), wt_packed.data(), wt_scales_rm.data(), ref_out.data(), M, N, K);
    s16::kernels::emulate_tiled_gemm_mxfp8_mxfp4_sfatom(
        act.data(), wt_packed.data(), wt_scales_sf.data(), sf_out.data(), M, N, K);
    s16::kernels::emulate_tiled_gemm_mxfp8_mxfp4_hybrid_inline(
        act.data(), wt_packed.data(), hybrid_blob.data(), hybrid_offs.data(), inline_descs.data(),
        hyb_out.data(), M, N, K);

    float max_diff_sf  = 0.0f;
    float max_diff_hyb = 0.0f;
    for (size_t i = 0u; i < ref_out.size(); ++i) {
        max_diff_sf  = std::max(max_diff_sf,  std::fabs(sf_out[i]  - ref_out[i]));
        max_diff_hyb = std::max(max_diff_hyb, std::fabs(hyb_out[i] - ref_out[i]));
    }
    S16_CHECK(max_diff_sf == 0.0f,  "m16n8k32 MXFP8xMXFP4 + SfAtom32x4 must be 0-ULP identical to scalar oracle");
    S16_CHECK(max_diff_hyb == 0.0f, "m16n8k32 MXFP8xMXFP4 + Hybrid/InlineW2ScaleDesc must be 0-ULP identical");

#ifdef S16_CUDA_TEST_WITH_CPU_REF
    std::vector<float> cpuref_out(static_cast<size_t>(M) * N, 0.0f);
    s16::cpu_ref::gemm_mxfp8_mxfp4_f32(
        act.data(), wt_packed.data(), wt_scales_rm.data(), cpuref_out.data(), M, N, K);
    float max_diff_cpuref = 0.0f;
    for (size_t i = 0u; i < ref_out.size(); ++i) {
        max_diff_cpuref = std::max(max_diff_cpuref, std::fabs(sf_out[i] - cpuref_out[i]));
    }
    S16_CHECK(max_diff_cpuref <= 1e-5f, "m16n8k32 emulator matches s16::cpu_ref::gemm_mxfp8_mxfp4_f32");
#endif
}

void test_wide_w13() {
    using namespace s16;
    using namespace s16::kernels;
    static_assert(kMoeWideW13SmemBytes <= 34u * 1024u);
    static_assert(kMoeWideW13SmemBytes + 1024u <= 34u * 1024u);
    uint64_t rng = 0x1316a0u;
    constexpr uint32_t M = 3u, K = 3584u, blocks = K / 32u;
    std::vector<fp8_e4m3_t> input(M * K);
    std::vector<ue8m0_t> scales(M * blocks);
    for (auto& v : input) v = fp8_e4m3_t::from_float_sat(rand_uniform(rng));
    for (auto& s : scales) s.bits = 122u + splitmix32(rng) % 6u;
    for (uint32_t N : {192u, 384u}) {
        std::vector<mxfp4_e2m1x2_t> weights(N * K);
        std::vector<ue8m0_t> row_scales(2u * N * blocks), sf(SfAtom32x4::swizzled_size_bytes(2u * N, blocks));
        for (auto& v : weights) v.bits = uint8_t(splitmix32(rng));
        for (auto& s : row_scales) s.bits = 116u + splitmix32(rng) % 8u;
        SfAtom32x4::swizzle_scales(row_scales.data(), 2u * N, blocks, sf.data());
        std::vector<fp8_e4m3_t> expected(M * N);
        std::vector<ue8m0_t> expected_scales(M * N / 32u);
        for (uint32_t m = 0; m < M; ++m) {
            const auto dot = [&](uint32_t n) {
                float sum[2]{};
                for (uint32_t b = 0; b < blocks; ++b) {
                    const uint32_t ia = m * blocks + b, ib = n * blocks + b;
                    sum[(b / 4u) % 2u] += dot_mxfp8_mxfp4_block32(
                        input.data() + ia * 32u, scales[ia], weights.data() + ib * 16u, row_scales[ib]);
                }
                return sum[0] + sum[1];
            };
            for (uint32_t n = 0; n < N; n += 32u) {
                float block[32];
                for (uint32_t i = 0; i < 32u; ++i)
                    block[i] = sm121::situ_f32(dot(n + i), dot(n + i + N));
                const uint32_t dest = m * N + n;
                quantize_mxfp8_block32(block, expected.data() + dest, expected_scales[dest / 32u]);
            }
        }
        for (bool prefetch : {false, true}) for (uint32_t tile : {32u, 64u}) {
            std::vector<fp8_e4m3_t> result(M * N, fp8_e4m3_t::from_bits(0xff));
            std::vector<ue8m0_t> sc(M * N / 32u, ue8m0_t::from_bits(0xff));
            emulate_moe_wide_w13(input.data(), scales.data(), weights.data(), sf.data(),
                                 result.data(), sc.data(), M, K, N, prefetch, tile);
            S16_CHECK(result == expected && sc == expected_scales,
                      "W13 lookahead and dual N32 panels preserve split order, FP8 bytes and scales");
        }
    }
}

void test_moe_rounding() {
    // In the production fixture, changing FP32 accumulation rounding with
    // identical FP8 inputs crosses these BF16 midpoints. Values below are
    // from CPU replay, before pair conversion and the ascending combine.
    struct Case { float nearest, toward_zero, rms, relative; };
    for (auto c : {Case{-0x1.770002p+0f, -0x1.76fffep+0f, 1.58872f, 0.004917f}, // EP16 (255,3513)
                   Case{-0x1.87p-1f, -0x1.86fffcp-1f, 1.18317f, 0.003302f}}) { // EP2 B (0,1672)
        s16::test::MoeChannel channel;
        channel.add(c.nearest, std::fabs(c.nearest));
        const auto other = s16::bf16_t::from_float(c.toward_zero).to_float();
        S16_CHECK(std::fabs(std::fabs(other - channel.ref) / c.rms - c.relative) < 1.e-6f,
                  "one BF16 midpoint accounts for the observed relative error");
        S16_CHECK(channel.contains(channel.ref) && channel.contains(other) &&
                  !channel.contains((channel.ref + other) * 0.5f) &&
                  !channel.contains(other + (other - channel.ref)),
                  "single BF16 midpoint admits exactly two sums");
    }
    s16::test::MoeChannel exact;
    exact.add(1.f, 1.f);
    S16_CHECK(exact.contains(1.f) && !exact.contains(std::nextafter(1.f, 0.f)),
              "even a one-ULP output change fails away from a midpoint");
}

void test_dense_layout_and_grids() {
    using namespace s16::kernels;
    // Decode takes two K64 vectors per lane. Prefill takes one, after a
    // whole-vector cp.async swizzle. Check both against the four original
    // row-major words delivered by each quad's transpose.
    for (uint32_t k : {32u, 96u, 128u, 224u, 384u, 1536u, 7168u}) {
        std::vector<uint32_t> words(k / 4u, UINT32_MAX);
        for (uint32_t w = 0; w < words.size(); ++w)
            words[w < (k / 64u) * 16u ? mx_b_word(w) : w] = w;
        for (uint32_t b = 0; b < k / 32u; ++b) {
            for (uint32_t lane = 0; lane < 32u; ++lane) {
                const uint32_t t = lane & 3u;
                const bool tail = (b | 1u) >= k / 32u;
                const uint32_t i = tail ? b * 8u + t : b / 2u * 16u + 4u * t + 2u * (b & 1u);
                S16_CHECK(words[i] == b * 8u + t && words[i + (tail ? 4u : 1u)] == b * 8u + t + 4u,
                          "prepacked B words match both original MMA operands, including a K32 tail");
            }
        }
    }
    for (uint32_t m : {1u, 4u, 8u, 12u, 16u}) {
        for (auto [n, grid] : {std::pair{224u, 28u}, {768u, 96u}, {1152u, 72u},
                               {1504u, 94u}, {1536u, 96u}, {3206u, 201u}, {7168u, 224u}}) {
            const auto splits = mx_projection_splits(n, n == 7168u ? 224u : 7168u);
            const auto width = mx_decode_nwarps(m, splits) * 8u;
            S16_CHECK((n + width - 1u) / width == grid, "decode grid coverage");
        }
        const auto cap = moe_grid_experts(m, 16u, 448u, true);
        S16_CHECK(std::min(192u, cap * 12u) == (m == 1u ? 120u : 192u) &&
                  std::min(384u, cap * 28u) == (m == 1u ? 280u : 384u), "EP2 persistent grids");
    }
    static_assert(moe_grid_experts(1u, 16u, 896u, false) * (192u / 32u) == 96u);
    static_assert(mx_decode_nwarps(32u, 2u) == 4u && mx_decode_nwarps(32u, 4u) == 2u);
    static_assert(mx_projection_splits(1536u, 7168u) == 2u);
}

/* 3. Test Lossless BF16 m16n8k16 & Opt-In MXFP8xMXFP8 m16n8k32 Emulators */
void test_bf16_m16n8k16_and_mxfp8_dense_emul() {
    uint64_t rng = 0xBEEF1616121ULL;
    const uint32_t M = 19u, N = 29u, K = 128u;

    std::vector<s16::bf16_t> a(static_cast<size_t>(M) * K);
    std::vector<s16::bf16_t> b(static_cast<size_t>(N) * K);
    for (auto& v : a) v = s16::bf16_t::from_float(rand_uniform(rng, -1.0f, 1.0f));
    for (auto& v : b) v = s16::bf16_t::from_float(rand_uniform(rng, -1.0f, 1.0f));

    std::vector<float> ref_bf16(static_cast<size_t>(M) * N);
    std::vector<float> emu_bf16(static_cast<size_t>(M) * N);
    std::vector<float> emu_f8(static_cast<size_t>(M) * N);

    local_oracle_gemm_bf16(a.data(), b.data(), ref_bf16.data(), M, N, K);
    s16::kernels::emulate_tiled_gemm_bf16_m16n8k16(a.data(), b.data(), emu_bf16.data(), M, N, K);
    s16::kernels::emulate_tiled_gemm_mxfp8_mxfp8_sfatom(a.data(), b.data(), emu_f8.data(), M, N, K);

    float max_bf16_diff = 0.0f;
    float mean_f8_err   = 0.0f;
    for (size_t i = 0u; i < ref_bf16.size(); ++i) {
        max_bf16_diff = std::max(max_bf16_diff, std::fabs(emu_bf16[i] - ref_bf16[i]));
        mean_f8_err  += std::fabs(emu_f8[i] - ref_bf16[i]);
    }
    mean_f8_err /= static_cast<float>(ref_bf16.size());
    S16_CHECK(max_bf16_diff <= 1e-5f, "m16n8k16 BF16 warp lane packing matches scalar BF16 GEMM");
    S16_CHECK(mean_f8_err < 0.25f,    "m16n8k32 MXFP8xMXFP8 tracks BF16 reference closely");

#ifdef S16_CUDA_TEST_WITH_CPU_REF
    std::vector<float> cpuref_bf16(static_cast<size_t>(M) * N);
    s16::cpu_ref::gemm_bf16_f32(a.data(), b.data(), cpuref_bf16.data(), M, N, K);
    float diff_cpuref = 0.0f;
    for (size_t i = 0u; i < ref_bf16.size(); ++i) {
        diff_cpuref = std::max(diff_cpuref, std::fabs(emu_bf16[i] - cpuref_bf16[i]));
    }
    S16_CHECK(diff_cpuref <= 1e-5f, "m16n8k16 BF16 matches s16::cpu_ref::gemm_bf16_f32");
#endif
}

/* 4. Test KDA Delta-Log Replay Branching Tree-Verify + Commit & Chunkwise WY (B_T=64, B_C=16) */
void test_kda_delta_log_tree_and_chunk_wy() {
    uint64_t rng = 0x4DA7EE121ULL;
    const uint32_t W = 9u; /* Branching tree: 0 -> 1 -> 2 -> 3, fork 1 -> 4 -> 5, fork 0 -> 6 -> 7 -> 8 */
    const int16_t parent_idx[9] = {-1, 0, 1, 2, 1, 4, 0, 6, 7};
    const uint32_t H_loc = 2u;
    const uint32_t D     = 32u;

    std::vector<float> q_hat(W * H_loc * D);
    std::vector<float> k_hat(W * H_loc * D);
    std::vector<float> v_conv(W * H_loc * D);
    std::vector<float> g_log(W * H_loc * D);
    std::vector<float> beta(W * H_loc);
    std::vector<s16::bf16_t> raw_qkv(W * H_loc * 3u * D);

    for (uint32_t u = 0u; u < W; ++u) {
        for (uint32_t h = 0u; h < H_loc; ++h) {
            const size_t off = (static_cast<size_t>(u) * H_loc + h) * D;
            float q2 = 1e-6f, k2 = 1e-6f;
            for (uint32_t d = 0u; d < D; ++d) {
                /* Use full FP32 inputs so a lossy replay log fails the exact state check. */
                q_hat[off + d]  = rand_uniform(rng, -1.0f, 1.0f);
                k_hat[off + d]  = rand_uniform(rng, -1.0f, 1.0f);
                v_conv[off + d] = rand_uniform(rng, -1.0f, 1.0f);
                g_log[off + d]  = rand_uniform(rng, -3.5f, -0.1f);
                q2 += q_hat[off + d] * q_hat[off + d];
                k2 += k_hat[off + d] * k_hat[off + d];
            }
            for (uint32_t d = 0u; d < D; ++d) {
                q_hat[off + d] /= std::sqrt(q2);
                k_hat[off + d] /= std::sqrt(k2);
            }
            beta[u * H_loc + h] = rand_uniform(rng, 0.1f, 0.9f);
        }
    }
    for (size_t i = 0u; i < raw_qkv.size(); ++i) {
        raw_qkv[i] = s16::bf16_t::from_bits(static_cast<uint16_t>(100u + (i & 255u)));
    }

    std::vector<float> ssm_init(H_loc * D * D);
    for (auto& s : ssm_init) s = rand_uniform(rng, -0.5f, 0.5f);
    std::vector<float> ssm_test = ssm_init;
    std::vector<s16::bf16_t> conv_test(H_loc * 9u * D, s16::bf16_t::from_bits(0u));
    std::vector<float> out_verify(W * H_loc * D, 0.0f);

    /* Accept forked branch path [0 -> 1 -> 4 -> 5] (tau = 4) */
    const uint16_t accepted_path[4] = {0u, 1u, 4u, 5u};
    s16::kernels::emulate_kda_delta_log_tree_verify_and_commit(
        q_hat.data(), k_hat.data(), v_conv.data(), g_log.data(), beta.data(),
        raw_qkv.data(), parent_idx,
        ssm_test.data(), conv_test.data(), out_verify.data(),
        accepted_path, 4u, W, H_loc, D);
    auto masked_state = ssm_init;
    std::vector<s16::bf16_t> masked_conv(conv_test.size(), s16::bf16_t::from_bits(0u));
    std::vector<float> masked_out(out_verify.size());
    s16::kernels::emulate_kda_delta_log_tree_verify_and_commit(
        q_hat.data(), k_hat.data(), v_conv.data(), g_log.data(), beta.data(),
        raw_qkv.data(), parent_idx, masked_state.data(), masked_conv.data(), masked_out.data(),
        accepted_path, 4u, W, H_loc, D, true);
    S16_CHECK(!std::memcmp(out_verify.data(), masked_out.data(), out_verify.size() * sizeof(float)) &&
              !std::memcmp(ssm_test.data(), masked_state.data(), ssm_test.size() * sizeof(float)) &&
              conv_test == masked_conv, "KDA ancestor masks preserve every bit of verification and commit");

    /* Independently materialize all W=9 branch states [W, H_loc, D, D] to verify 0-ULP parity! */
    std::vector<float> full_branch_states(static_cast<size_t>(W) * H_loc * D * D);
    const float s_kda = 1.0f / std::sqrt(static_cast<float>(D));
    float max_verify_out_diff = 0.0f;

    for (uint32_t u = 0u; u < W; ++u) {
        for (uint32_t h = 0u; h < H_loc; ++h) {
            const float* s_prev = (parent_idx[u] < 0)
                ? (ssm_init.data() + static_cast<size_t>(h) * D * D)
                : (full_branch_states.data() +
                   (static_cast<size_t>(parent_idx[u]) * H_loc + h) * D * D);
            float* s_cur = full_branch_states.data() + (static_cast<size_t>(u) * H_loc + h) * D * D;
            const size_t off = (static_cast<size_t>(u) * H_loc + h) * D;
            s16::kda_apply_rank1_step_f32(
                s_prev, s_cur, k_hat.data() + off, v_conv.data() + off, g_log.data() + off,
                beta[u * H_loc + h], D);

            for (uint32_t v = 0u; v < D; ++v) {
                float o_ref = 0.0f;
                for (uint32_t d = 0u; d < D; ++d) {
                    o_ref += s_cur[v * D + d] * (q_hat[off + d] * s_kda);
                }
                max_verify_out_diff = std::max(max_verify_out_diff,
                                               std::fabs(out_verify[off + v] - o_ref));
            }
        }
    }
    S16_CHECK(max_verify_out_diff == 0.0f,
              "Delta-Log Tree-Verify output matches full branch-materialized KDA to 0 ULP");

    /* Verify committed ssm_state after accepted path [0,1,4,5] equals leaf node 5's verify state! */
    float max_commit_ssm_diff = 0.0f;
    for (uint32_t h = 0u; h < H_loc; ++h) {
        const float* leaf5 = full_branch_states.data() + (5ULL * H_loc + h) * D * D;
        const float* comm  = ssm_test.data() + static_cast<size_t>(h) * D * D;
        for (uint32_t i = 0u; i < D * D; ++i) {
            max_commit_ssm_diff = std::max(max_commit_ssm_diff, std::fabs(comm[i] - leaf5[i]));
        }
    }
    S16_CHECK(max_commit_ssm_diff == 0.0f,
              "Delta-Log Replay committed ssm_state matches accepted leaf 5 state to 0 ULP");

    /* Verify Chunkwise WY Parallel Prefill (B_T=64, B_C=16) across T = 150 tokens (2 full + 1 tail chunk!) */
    const uint32_t T_seq = 150u;
    std::vector<float> sq(T_seq * H_loc * D), sk(T_seq * H_loc * D), sv(T_seq * H_loc * D), sg(T_seq * H_loc * D);
    std::vector<float> sb(T_seq * H_loc);
    for (uint32_t t = 0u; t < T_seq; ++t) {
        for (uint32_t h = 0u; h < H_loc; ++h) {
            const size_t off = (static_cast<size_t>(t) * H_loc + h) * D;
            float q2 = 1e-6f, k2 = 1e-6f;
            for (uint32_t d = 0u; d < D; ++d) {
                sq[off + d] = rand_uniform(rng, -1.0f, 1.0f);
                sk[off + d] = rand_uniform(rng, -1.0f, 1.0f);
                sv[off + d] = rand_uniform(rng, -1.0f, 1.0f);
                sg[off + d] = rand_uniform(rng, -4.5f, -0.05f); /* includes strong -4.5 decays! */
                q2 += sq[off + d] * sq[off + d];
                k2 += sk[off + d] * sk[off + d];
            }
            for (uint32_t d = 0u; d < D; ++d) {
                sq[off + d] /= std::sqrt(q2);
                sk[off + d] /= std::sqrt(k2);
            }
            sb[t * H_loc + h] = rand_uniform(rng, 0.05f, 0.95f);
        }
    }

    std::vector<float> ssm_wy  = ssm_init;
    std::vector<float> ssm_seq = ssm_init;
    std::vector<float> out_wy(T_seq * H_loc * D, 0.0f);
    std::vector<float> out_seq(T_seq * H_loc * D, 0.0f);

    s16::kernels::emulate_kda_chunk_wy_prefill(
        sq.data(), sk.data(), sv.data(), sg.data(), sb.data(),
        ssm_wy.data(), out_wy.data(), T_seq, H_loc, D);

    for (uint32_t t = 0u; t < T_seq; ++t) {
        for (uint32_t h = 0u; h < H_loc; ++h) {
            float* st = ssm_seq.data() + static_cast<size_t>(h) * D * D;
            const size_t off = (static_cast<size_t>(t) * H_loc + h) * D;
            s16::kda_apply_rank1_step_f32(
                st, st, sk.data() + off, sv.data() + off, sg.data() + off, sb[t * H_loc + h], D);
            for (uint32_t v = 0u; v < D; ++v) {
                float acc = 0.0f;
                for (uint32_t d = 0u; d < D; ++d) acc += st[v * D + d] * (sq[off + d] * s_kda);
                out_seq[off + v] = acc;
            }
        }
    }

    float max_wy_out_diff = 0.0f;
    float max_wy_ssm_diff = 0.0f;
    for (size_t i = 0u; i < out_wy.size(); ++i) {
        S16_CHECK(std::isfinite(out_wy[i]), "chunk_kda WY output must be finite (no 2^Gamma overflow!)");
        max_wy_out_diff = std::max(max_wy_out_diff, std::fabs(out_wy[i] - out_seq[i]));
    }
    for (size_t i = 0u; i < ssm_wy.size(); ++i) {
        max_wy_ssm_diff = std::max(max_wy_ssm_diff, std::fabs(ssm_wy[i] - ssm_seq[i]));
    }
    S16_CHECK(max_wy_out_diff < 5e-5f, "chunk_kda (B_T=64, B_C=16) WY matches sequential KDA < 5e-5");
    S16_CHECK(max_wy_ssm_diff < 5e-5f, "chunk_kda final ssm_state matches sequential KDA < 5e-5");

#ifdef S16_CUDA_TEST_WITH_CPU_REF
    std::vector<float> cpuref_tree_out(W * H_loc * D, 0.0f);
    s16::cpu_ref::kda_recurrent_tree_forward_f32(
        q_hat.data(), k_hat.data(), v_conv.data(), g_log.data(), beta.data(),
        parent_idx, ssm_init.data(), cpuref_tree_out.data(), W, H_loc, D);
    float diff_tree_cpuref = 0.0f;
    for (size_t i = 0u; i < out_verify.size(); ++i) {
        diff_tree_cpuref = std::max(diff_tree_cpuref, std::fabs(out_verify[i] - cpuref_tree_out[i]));
    }
    S16_CHECK(diff_tree_cpuref <= 1e-5f, "Delta-Log Tree-Verify matches s16::cpu_ref::kda_recurrent_tree_forward_f32");

    std::vector<float> cpuref_wy_ssm = ssm_init;
    std::vector<float> cpuref_wy_out(T_seq * H_loc * D, 0.0f);
    s16::cpu_ref::kda_chunkwise_wy_prefill_f32(
        sq.data(), sk.data(), sv.data(), sg.data(), sb.data(),
        cpuref_wy_ssm.data(), cpuref_wy_out.data(), T_seq, H_loc, D);
    float diff_wy_cpuref = 0.0f;
    for (size_t i = 0u; i < out_wy.size(); ++i) {
        diff_wy_cpuref = std::max(diff_wy_cpuref, std::fabs(out_wy[i] - cpuref_wy_out[i]));
    }
    S16_CHECK(diff_wy_cpuref < 1e-4f, "chunk_kda WY matches s16::cpu_ref::kda_chunkwise_wy_prefill_f32");
#endif
}

/* 5. Test 2-Stage 4-Bit Cauchy-Schwarz Certified LM Head (0-ULP Exact Pruning) */
void test_certified_lmhead_4bit_exactness() {
    uint64_t rng = 0xC40C875C8ULL;
    const uint32_t V = 512u;
    const uint32_t H = 256u;
    const uint32_t M = 24u;

    std::vector<s16::bf16_t> lm_head(static_cast<size_t>(V) * H);
    for (auto& w : lm_head) w = s16::bf16_t::from_float(rand_uniform(rng, -0.8f, 0.8f));

    /* Plant an adversarial near-tie pair on rows 137 and 411 so naive uncertified 4-bit quant would flip! */
    for (uint32_t k = 0u; k < H; ++k) {
        lm_head[411ULL * H + k] = lm_head[137ULL * H + k];
    }
    lm_head[411ULL * H + 7u] = s16::bf16_t::from_float(lm_head[137ULL * H + 7u].to_float() + 0.015f);

    s16::kernels::CertifiedLmHead4BitPack pack{};
    s16::kernels::build_certified_lmhead_4bit_pack(lm_head.data(), V, H, pack);

    std::vector<s16::bf16_t> x(static_cast<size_t>(M) * H);
    for (auto& xv : x) xv = s16::bf16_t::from_float(rand_uniform(rng, -1.5f, 1.5f));
    /* Align query row 0 strongly with row 411 to force the near-tie test */
    for (uint32_t k = 0u; k < H; ++k) {
        x[k] = lm_head[411ULL * H + k];
    }

    std::vector<s16::kernels::CertifiedLmHeadResult> cert_res(M);
    s16::kernels::run_certified_lmhead_2stage_emul(x.data(), lm_head.data(), pack, M, cert_res.data());

    std::vector<float> exact_logits(static_cast<size_t>(M) * V);
    local_oracle_gemm_bf16(x.data(), lm_head.data(), exact_logits.data(), M, V, H);

    uint32_t total_pruned = 0u;
    for (uint32_t m = 0u; m < M; ++m) {
        float best_ref = -std::numeric_limits<float>::infinity();
        int32_t best_v = 0;
        for (uint32_t v = 0u; v < V; ++v) {
            const float sc = exact_logits[static_cast<size_t>(m) * V + v];
            if (sc > best_ref) {
                best_ref = sc;
                best_v   = static_cast<int32_t>(v);
            }
        }
        S16_CHECK(cert_res[m].best_vocab_id == best_v,
                  "2-stage 4-bit Cauchy-Schwarz certified lm_head must return 0-ULP exact argmax");
        S16_CHECK(cert_res[m].exact_logit == best_ref,
                  "certified lm_head winning logit must equal exact BF16 logit to 0 ULP");
        total_pruned += cert_res[m].pruned_rows;
    }
    S16_CHECK(total_pruned > 0u, "certified Cauchy-Schwarz stage-1 bound must prune dominated rows");
}

/* 6. Test LPT 4-Bucket Work-Stealing Schedule Planner */
void test_moe_lpt_4bucket_scheduler() {
    const uint32_t counts[8] = {0u, 1u, 3u, 12u, 6u, 0u, 9u, 2u};
    std::vector<uint16_t> order;
    const auto plan = s16::kernels::plan_moe_lpt_schedule(counts, 8u, 3072u, 3584u, &order);

    S16_CHECK(plan.persistent_ctas == 144u, "GB10 LPT persistent grid must be 144 CTAs (3 x 48 SMs)");
    S16_CHECK(plan.num_active_experts == 6u, "6 non-empty experts");
    S16_CHECK(plan.bucket_counts[0] == 2u, "Bucket 0 (>=9 rows): experts 3 and 6");
    S16_CHECK(plan.bucket_counts[1] == 1u, "Bucket 1 (5..8 rows): expert 4");
    S16_CHECK(plan.bucket_counts[2] == 2u, "Bucket 2 (2..4 rows): experts 2 and 7");
    S16_CHECK(plan.bucket_counts[3] == 1u, "Bucket 3 (1 row): expert 1");
    const std::vector<uint16_t> expected = {3u, 6u, 4u, 2u, 7u, 1u};
    S16_CHECK(order == expected, "LPT schedule orders heaviest buckets first");

    // EP2 route membership, singleton offsets and combine masks. Each
    // group owns precisely half the candidates, including every endpoint.
    {
        using namespace s16;
        constexpr uint32_t E = 896, K = 16;
        constexpr std::array<uint16_t, K> selected{
            0, 33, 111, 112, 146, 223, 254, 344, 417, 507, 559, 560, 567, 700, 821, 895};
        constexpr MoeExpertRange ranges[] = {{0, 112, 560, 336}, {112, 448}};
        static_assert(!MoeExpertRange{0, 112, 111, 20}.valid(E));
        static_assert(!MoeExpertRange{0, 112, 560, 337}.valid(E));
        static_assert(ranges[0].local(UINT32_MAX) == UINT32_MAX);
        std::vector<bf16_t> gate(E), hidden(32, bf16_t::from_float(1.0f));
        std::vector<float> bias(E);
        for (auto id : selected) bias[id] = 1.0f; // equal, exactly representable unbiased p = 0.5
        for (uint32_t group = 0; group < 2; ++group) {
            const auto range = ranges[group];
            uint32_t local = 0;
            for (uint32_t e = 0; e < E; ++e) {
                const bool on_b = e >= 112u && e < 560u;
                const uint32_t expected_id = on_b == (group == 1u) ? local++ : UINT32_MAX;
                S16_CHECK(range.local(e) == expected_id, "EP2 ranks sort disjoint expert intervals by ID");
            }
            S16_CHECK(local == 448u && range.size() == local, "EP2 expert count");
            for (uint32_t m : {1u, 4u, 32u}) {
                std::vector<uint16_t> ids(m * K), active;
                std::vector<float> weights(m * K);
                kernels::emulate_moe_router_topk16_lpt(
                    hidden.data(), gate.data(), bias.data(), ids.data(), weights.data(), &active,
                    m, 1, E, K, range, 1.0f);
                std::vector<uint32_t> offsets(local + 1);
                std::vector<float> pairs(m * K, std::numeric_limits<float>::quiet_NaN());
                uint32_t mask = 0;
                float expected_sum = 0;
                for (uint32_t i = 0; i < m * K; ++i) {
                    const auto e = selected[i % K];
                    S16_CHECK(ids[i] == e, "EP2 router keeps the global top-k order");
                    const auto lid = range.local(ids[i]);
                    if (lid >= local) continue;
                    offsets[lid + 1u]++;
                    mask |= 1u << (i % K);
                    pairs[i] = bf16_t::from_float(weights[i] * e).to_float();
                    if (i < K) expected_sum += bf16_t::from_float(e * (1.0f / K)).to_float();
                }
                std::partial_sum(offsets.begin(), offsets.end(), offsets.begin());
                S16_CHECK(active.size() == K / 2u && offsets.back() == m * K / 2u,
                          "EP2 LPT and CSR pair count");
                for (uint32_t i = 0; i < active.size(); ++i) {
                    const uint32_t e = active[i];
                    S16_CHECK(offsets[e] == m * i && offsets[e + 1u] == m * (i + 1u),
                              "EP2 CSR offsets match ascending active IDs");
                }
                for (uint32_t row = 0; row < m; ++row) {
                    float sum = 0;
                    for (uint32_t bits = mask; bits; bits &= bits - 1u)
                        sum += pairs[row * K + std::countr_zero(bits)];
                    S16_CHECK(sum == expected_sum, "EP2 combine skips poisoned remote slots");
                }
            }
        }
    }

    /* 6b. Test AttnResidual mix-before-snapshot & canonical Top-K noaux_tc router against s16::cpu_ref */
    {
        uint64_t rng = 0xA7792E5ULL;
        const auto cfg = S16ModelConfig::mini_golden();
        const uint32_t T  = 3u;
        const uint32_t H  = cfg.hidden_size;
        const uint32_t NB = cfg.attn_res_num_blocks;

        std::vector<s16::bf16_t> prev_out(T * H), p_emu(T * H), bank_emu(T * NB * H);
        std::vector<s16::bf16_t> rn_w(H), rp_w(H), ln_w(H);
        for (auto& v : prev_out) v = s16::bf16_t::from_float(rand_uniform(rng, -0.5f, 0.5f));
        for (auto& v : p_emu)    v = s16::bf16_t::from_float(rand_uniform(rng, -0.5f, 0.5f));
        for (auto& v : bank_emu) v = s16::bf16_t::from_float(rand_uniform(rng, -0.5f, 0.5f));
        for (auto& v : rn_w)     v = s16::bf16_t::from_float(rand_uniform(rng, 0.5f, 1.5f));
        for (auto& v : rp_w)     v = s16::bf16_t::from_float(rand_uniform(rng, -0.5f, 0.5f));
        for (auto& v : ln_w)     v = s16::bf16_t::from_float(rand_uniform(rng, 0.5f, 1.5f));

        std::vector<s16::bf16_t> p_ref = p_emu, bank_ref = bank_emu;
        std::vector<s16::bf16_t> tap_emu(T * H), h_emu(T * H);
        std::vector<s16::fp8_e4m3_t> h_fp8(T * H);
        std::vector<s16::ue8m0_t> h_sf(s16::SfAtom32x4::swizzled_size_bytes(T, H >> 5u));
        uint32_t nvb_emu = 2u;

        s16::kernels::emulate_attn_res_fused_aggregate(
            prev_out.data(), p_emu.data(), bank_emu.data(), nvb_emu, true,
            rn_w.data(), rp_w.data(), ln_w.data(),
            tap_emu.data(), h_emu.data(), h_fp8.data(), h_sf.data(),
            T, H, NB, cfg.rms_norm_eps);
        S16_CHECK(nvb_emu == 3u, "AttnResidual bank snapshot increments nvb AFTER mix");
        for (auto p : p_emu) {
            S16_CHECK(p == s16::bf16_t::from_bits(0u), "AttnResidual starts a fresh prefix after a snapshot");
        }

        /* Router Top-K unbiased renorm + LPT sorter */
        const uint32_t E = cfg.num_experts;
        const uint32_t K_top = cfg.num_experts_per_token;
        std::vector<s16::bf16_t> gate_w(E * H);
        std::vector<float> corr_b(E);
        for (auto& v : gate_w) v = s16::bf16_t::from_float(rand_uniform(rng, -0.4f, 0.4f));
        for (auto& v : corr_b) v = rand_uniform(rng, -0.15f, 0.15f);

        std::vector<uint16_t> topk_ids(T * K_top);
        std::vector<float> topk_w(T * K_top);
        std::vector<uint16_t> lpt_active;
        s16::kernels::emulate_moe_router_topk16_lpt(
            h_emu.data(), gate_w.data(), corr_b.data(),
            topk_ids.data(), topk_w.data(), &lpt_active,
            T, H, E, K_top, {0u, E}, cfg.routed_scaling_factor);

        for (uint32_t m = 0u; m < T; ++m) {
            float w_sum = 0.0f;
            for (uint32_t k = 0u; k < K_top; ++k) {
                if (k > 0u) {
                    S16_CHECK(topk_ids[m * K_top + k] > topk_ids[m * K_top + k - 1u],
                              "router Top-K expert_ids must be strictly ascending");
                }
                w_sum += topk_w[m * K_top + k];
            }
            S16_CHECK(std::fabs(w_sum - cfg.routed_scaling_factor) < 1e-5f,
                      "router unbiased weights must sum to routed_scaling_factor");
        }

#ifdef S16_CUDA_TEST_WITH_CPU_REF
        std::vector<s16::bf16_t> tap_ref(T * H), h_ref(T * H);
        uint32_t nvb_ref = 2u;
        s16::cpu_ref::attn_residual_aggregate_bf16(
            prev_out.data(), p_ref.data(), bank_ref.data(), nvb_ref, true,
            rn_w.data(), rp_w.data(), ln_w.data(),
            tap_ref.data(), h_ref.data(), T, H, NB, cfg.rms_norm_eps);
        S16_CHECK(nvb_ref == nvb_emu, "AttnResidual nvb matches s16::cpu_ref");
        S16_CHECK(bank_ref == bank_emu, "AttnResidual post-mix bank snapshot matches s16::cpu_ref to 0 bits");
        float max_h_diff = 0.0f;
        for (size_t i = 0u; i < h_emu.size(); ++i) {
            max_h_diff = std::max(max_h_diff, std::fabs(h_emu[i].to_float() - h_ref[i].to_float()));
        }
        S16_CHECK(max_h_diff <= 2e-2f, "AttnResidual normed output matches s16::cpu_ref");

        std::vector<s16::cpu_ref::RouterTopKSelection> ref_sel(T);
        s16::cpu_ref::moe_router_noaux_tc_ref(
            h_emu.data(), gate_w.data(), corr_b.data(), ref_sel.data(), T, cfg);
        for (uint32_t m = 0u; m < T; ++m) {
            for (uint32_t k = 0u; k < K_top; ++k) {
                S16_CHECK(topk_ids[m * K_top + k] == ref_sel[m].expert_ids[k],
                          "router Top-K expert IDs match s16::cpu_ref::moe_router_noaux_tc_ref");
                S16_CHECK(std::fabs(topk_w[m * K_top + k] - ref_sel[m].weights[k]) < 1e-6f,
                          "router Top-K unbiased weights match s16::cpu_ref");
            }
        }
#endif
    }
}

/* 7. Test 16-Way Vocab-Sharded sm_121a GPU Fused Sampling & Distributed Nucleus Tree Verify
 *    Against Single-Rank s16::cpu_ref::verify_speculative_tree_ref Oracle! */
s16::cpu_ref::TreeVerifyOutcome local_oracle_verify_speculative_tree_ref(
    const s16::WireTreeCmd& tree_cmd,
    const float* target_logits_f32,
    uint32_t vocab_size) noexcept
{
    s16::cpu_ref::TreeVerifyOutcome out{};
    if (!target_logits_f32 || vocab_size == 0u || !tree_cmd.validate_topology()) return out;

    auto mix64 = [](uint64_t x) noexcept -> uint64_t {
        x += 0x9E3779B97F4A7C15ULL;
        x = (x ^ (x >> 30u)) * 0xBF58476D1CE4E5B9ULL;
        x = (x ^ (x >> 27u)) * 0x94D049BB133111EBULL;
        return x ^ (x >> 31u);
    };
    auto philox_u64 = [](uint64_t seed, uint64_t pos, uint32_t id, uint32_t dom) noexcept -> double {
        uint32_t k0 = static_cast<uint32_t>(seed), k1 = static_cast<uint32_t>(seed >> 32u);
        uint32_t c0 = id, c1 = static_cast<uint32_t>(pos), c2 = static_cast<uint32_t>(pos >> 32u), c3 = dom;
        for (int r = 0; r < 10; ++r) {
            const uint64_t p0 = static_cast<uint64_t>(0xD2511F53u) * c0;
            const uint64_t p1 = static_cast<uint64_t>(0xCD9E8D57u) * c2;
            c0 = static_cast<uint32_t>(p1 >> 32u) ^ c1 ^ k0;
            c1 = static_cast<uint32_t>(p1);
            c2 = static_cast<uint32_t>(p0 >> 32u) ^ c3 ^ k1;
            c3 = static_cast<uint32_t>(p0);
            k0 += 0x9E3779B9u;
            k1 += 0xBB67AE85u;
        }
        const uint64_t b52 = ((static_cast<uint64_t>(c0) << 20u) ^ (c1 & 0xFFFFFu)) & ((1ULL << 52u) - 1ULL);
        return (static_cast<double>(b52) + 0.5) * (1.0 / 4503599627370496.0);
    };
    auto build_probs = [&](const float* row, std::vector<double>& probs) -> double {
        probs.assign(vocab_size, 0.0);
        const double inv_t = 1.0 / static_cast<double>(tree_cmd.temperature);
        double mx = -std::numeric_limits<double>::infinity();
        for (uint32_t v = 0u; v < vocab_size; ++v) {
            if (std::isfinite(row[v])) mx = std::max(mx, static_cast<double>(row[v]) * inv_t);
        }
        if (!std::isfinite(mx)) {
            probs[0] = 1.0;
            return 1.0;
        }
        double se = 0.0;
        for (uint32_t v = 0u; v < vocab_size; ++v) {
            if (std::isfinite(row[v])) {
                probs[v] = std::exp(static_cast<double>(row[v]) * inv_t - mx);
                se += probs[v];
            }
        }
        double ns = 0.0;
        for (uint32_t v = 0u; v < vocab_size; ++v) {
            probs[v] /= se;
            ns += probs[v];
        }
        if (tree_cmd.top_p > 0.0f && tree_cmd.top_p < 1.0f) {
            std::vector<uint32_t> ord(vocab_size);
            std::iota(ord.begin(), ord.end(), 0u);
            std::sort(ord.begin(), ord.end(), [&](uint32_t a, uint32_t b) {
                return (probs[a] != probs[b]) ? (probs[a] > probs[b]) : (a < b);
            });
            double cum = 0.0;
            uint32_t keep = 0u;
            for (; keep < vocab_size; ++keep) {
                cum += probs[ord[keep]];
                if (cum >= static_cast<double>(tree_cmd.top_p)) { ++keep; break; }
            }
            if (keep == 0u) keep = 1u;
            for (uint32_t i = keep; i < vocab_size; ++i) probs[ord[i]] = 0.0;
            double ks = 0.0;
            for (uint32_t i = 0u; i < keep; ++i) ks += probs[ord[i]];
            ns = 0.0;
            for (uint32_t i = 0u; i < keep; ++i) {
                probs[ord[i]] /= ks;
                ns += probs[ord[i]];
            }
        }
        return ns;
    };
    auto gumbel_pick = [&](const std::vector<double>& p, uint64_t s_seed, uint64_t pos, uint32_t dom) -> int32_t {
        int32_t bv = 0;
        double bs = -1.0;
        for (uint32_t v = 0u; v < vocab_size; ++v) {
            if (p[v] <= 0.0) continue;
            const double sc = p[v] / (-std::log(philox_u64(s_seed, pos, v, dom)));
            if (sc > bs) { bs = sc; bv = static_cast<int32_t>(v); }
        }
        return bv;
    };

    const uint16_t W = tree_cmd.num_nodes;
    const auto mode = static_cast<s16::SpecVerifyMode>(tree_cmd.verify_mode);
    const uint64_t s_seed = mix64(tree_cmd.philox_seed) ^ mix64(tree_cmd.philox_step ^ 0xD1B54A32D192ED03ULL);
    uint16_t cur = 0u;
    int32_t bonus = 0;
    std::vector<double> probs, resid;

    uint16_t sub_sz[s16::kMaxWireTreeNodes]{};
    if (mode == s16::SpecVerifyMode::kBlockVerify) {
        for (int i = static_cast<int>(W) - 1; i >= 0; --i) {
            sub_sz[i] = static_cast<uint16_t>(sub_sz[i] + 1u);
            const int16_t p = tree_cmd.nodes[i].parent_idx;
            if (p >= 0 && static_cast<uint16_t>(p) < W) sub_sz[p] = static_cast<uint16_t>(sub_sz[p] + sub_sz[i]);
        }
    }

    while (true) {
        const double tot = build_probs(target_logits_f32 + static_cast<size_t>(cur) * vocab_size, probs);
        const uint64_t pos = static_cast<uint64_t>(tree_cmd.base_pos) + tree_cmd.nodes[cur].depth;
        if (mode == s16::SpecVerifyMode::kSharedGumbel) {
            const int32_t win = gumbel_pick(probs, s_seed, pos, 0x53313647u);
            int32_t m = -1;
            for (uint16_t c = static_cast<uint16_t>(cur + 1u); c < W; ++c) {
                if (tree_cmd.nodes[c].parent_idx == static_cast<int16_t>(cur) &&
                    tree_cmd.nodes[c].token_id == win) { m = c; break; }
            }
            if (m >= 0) { cur = static_cast<uint16_t>(m); continue; }
            bonus = win;
            break;
        }
        std::vector<uint16_t> ch;
        for (uint16_t c = static_cast<uint16_t>(cur + 1u); c < W; ++c) {
            if (tree_cmd.nodes[c].parent_idx == static_cast<int16_t>(cur)) ch.push_back(c);
        }
        if (ch.empty()) {
            bonus = gumbel_pick(probs, s_seed, pos, 0x42565231u);
            break;
        }
        if (mode == s16::SpecVerifyMode::kBlockVerify && ch.size() > 1u) {
            std::sort(ch.begin(), ch.end(), [&](uint16_t a, uint16_t b) {
                return (sub_sz[a] != sub_sz[b]) ? (sub_sz[a] > sub_sz[b]) : (a < b);
            });
        }
        const uint32_t c_dom = (mode == s16::SpecVerifyMode::kBlockVerify) ? 0x424C4B55u : 0x42565531u;
        double rem = tot;
        int32_t acc = -1, last_pos = -1;
        std::vector<int32_t> tested;
        for (uint16_t c : ch) {
            const int32_t tok = tree_cmd.nodes[c].token_id;
            if (std::find(tested.begin(), tested.end(), tok) != tested.end()) continue;
            tested.push_back(tok);
            const double pc = probs[static_cast<size_t>(tok)];
            if (pc <= 0.0) continue;
            last_pos = c;
            const double alpha = std::clamp(pc / rem, 0.0, 1.0);
            if (philox_u64(s_seed, pos, c, c_dom) < alpha) { acc = c; break; }
            rem = std::max(0.0, rem - pc);
        }
        if (acc >= 0) { cur = static_cast<uint16_t>(acc); continue; }
        resid = probs;
        for (int32_t t : tested) resid[static_cast<size_t>(t)] = 0.0;
        double rem_ex = 0.0;
        for (double rv : resid) rem_ex += rv;
        if (rem_ex <= 1e-300) {
            if (last_pos >= 0) { cur = static_cast<uint16_t>(last_pos); continue; }
            bonus = gumbel_pick(probs, s_seed, pos, 0x42565231u);
            break;
        }
        for (double& rv : resid) rv /= rem_ex;
        bonus = gumbel_pick(resid, s_seed, pos, 0x42565231u);
        break;
    }

    uint16_t path[s16::kMaxWireTreeNodes]{};
    const uint32_t tau = tree_cmd.extract_root_to_leaf_path(cur, path);
    out.accepted_leaf_idx  = cur;
    out.committed_count    = tau;
    out.accepted_path_mask = 0u;
    for (uint32_t s = 0u; s < tau; ++s) {
        out.accepted_path_mask |= (1u << path[s]);
        out.committed_tokens[s] = tree_cmd.nodes[path[s]].token_id;
    }
    out.bonus_token_id = bonus;
    return out;
}

void test_16way_sharded_gpu_sampling_and_tree_verify_parity() {
    auto eval_cpu_oracle = [&](const s16::WireTreeCmd& cmd, const float* logits, uint32_t V) {
        return local_oracle_verify_speculative_tree_ref(cmd, logits, V);
    };
    uint64_t rng = 0x516FA57121AULL;
    constexpr uint32_t V      = 512u; /* 16 shards x 32 local columns/rank */
    constexpr uint32_t W      = 9u;   /* Multi-branch tree depth 0..2 */
    constexpr uint32_t GWords = (V + 31u) / 32u;

    s16::WireTreeCmd tree{};
    tree.slot        = 3;
    tree.base_pos    = 40;
    tree.num_nodes   = W;
    tree.verify_mode = static_cast<uint8_t>(s16::SpecVerifyMode::kSharedGumbel);
    tree.temperature = 0.90f;
    tree.top_p       = 1.0f;
    tree.philox_seed = 0x123456789ABCDEF0ULL;

    /* Spanning multi-shard token IDs (across shards 0..15) + adversarial draft_prob */
    const int32_t  t_ids[W] = { 17,  5, 131, 277, 490,  64, 319, 412,  98};
    const int16_t  t_par[W] = { -1,  0,   0,   0,   0,   2,   2,   4,   1};
    const uint16_t t_dep[W] = {  0,  1,   1,   1,   1,   2,   2,   2,   2};
    const float    t_qad[W] = {1.0f, 0.96f, 0.04f, 0.95f, 0.05f, 0.03f, 0.97f, 0.05f, 0.95f};
    for (uint16_t i = 0u; i < W; ++i) {
        tree.nodes[i] = {t_ids[i], t_par[i], t_dep[i], t_qad[i], t_qad[i]};
    }

    std::vector<float> raw_logits(W * V);
    for (auto& lv : raw_logits) lv = rand_uniform(rng, -2.2f, 2.4f);
    /* Boost candidate branch tokens & ensure grammar allows them so multi-depth acceptances fire */
    for (uint16_t c = 1u; c < W; ++c) {
        const uint16_t p = static_cast<uint16_t>(tree.nodes[c].parent_idx);
        raw_logits[static_cast<size_t>(p) * V + static_cast<size_t>(tree.nodes[c].token_id)] += 5.2f;
    }

    std::vector<uint32_t> base_counts(V, 0u);
    for (uint32_t v = 0u; v < V; v += 7u) base_counts[v] = (v % 3u) + 1u;

    /* Distinct per-node grammar bitmasks across W=9 tree nodes */
    std::vector<uint32_t> grammar_bits(W * GWords, 0xFFFFFFFFu);
    std::vector<uint8_t>  grammar_armed(W, 1u);
    for (uint16_t u = 0u; u < W; ++u) {
        for (uint32_t w = 0u; w < GWords; ++w) {
            /* Deterministically mask ~35% of tokens differently at each tree node u */
            grammar_bits[static_cast<size_t>(u) * GWords + w] =
                0xDB6DB6DBu ^ (static_cast<uint32_t>(u * 0x11111111u) + w);
        }
    }
    for (uint16_t c = 1u; c < W; ++c) {
        const uint16_t p   = static_cast<uint16_t>(tree.nodes[c].parent_idx);
        const uint32_t tok = static_cast<uint32_t>(tree.nodes[c].token_id);
        grammar_bits[static_cast<size_t>(p) * GWords + (tok >> 5u)] |= (1u << (tok & 31u));
    }

    s16::kernels::ShardedGpuSamplingParams sparams{};
    sparams.frequency_penalty = 0.75f;
    sparams.presence_penalty  = 0.45f;
    sparams.top_k             = -1;
    sparams.eos_token_id      = 333; /* lives on shard 333 / 32 = 10! */
    sparams.world_size        = 16u;

    /* Helper building full-vocab oracle pre-transformed logits (ancestor penalty + grammar + top_k + /T) */
    auto build_oracle_logits = [&](const s16::WireTreeCmd& cmd_in,
                                   const uint32_t* g_bits,
                                   int32_t top_k_val,
                                   std::vector<float>& out_oracle) {
        out_oracle.assign(W * V, -std::numeric_limits<float>::infinity());
        const float inv_t = 1.0f / cmd_in.temperature;

        for (uint16_t u = 0u; u < W; ++u) {
            uint16_t path[s16::kMaxWireTreeNodes]{};
            const uint32_t plen = cmd_in.extract_root_to_leaf_path(u, path);

            uint32_t any_g = 0u;
            for (uint32_t w = 0u; w < GWords; ++w) any_g |= g_bits[static_cast<size_t>(u) * GWords + w];
            const bool dead_g = (any_g == 0u);

            float* dst = out_oracle.data() + static_cast<size_t>(u) * V;
            for (uint32_t v = 0u; v < V; ++v) {
                if (dead_g) {
                    if (static_cast<int32_t>(v) == sparams.eos_token_id) dst[v] = 0.0f;
                    continue;
                }
                if ((g_bits[static_cast<size_t>(u) * GWords + (v >> 5u)] & (1u << (v & 31u))) == 0u) {
                    continue;
                }
                float lv = raw_logits[static_cast<size_t>(u) * V + v];
                uint32_t cnt = base_counts[v];
                for (uint32_t a = 1u; a < plen; ++a) {
                    if (cmd_in.nodes[path[a]].token_id == static_cast<int32_t>(v)) ++cnt;
                }
                if (cnt > 0u) {
                    lv -= (sparams.frequency_penalty * static_cast<float>(cnt) + sparams.presence_penalty);
                }
                dst[v] = lv * inv_t;
            }

            if (top_k_val > 0 && static_cast<uint32_t>(top_k_val) < V) {
                std::vector<uint32_t> ord(V);
                std::iota(ord.begin(), ord.end(), 0u);
                std::sort(ord.begin(), ord.end(), [&](uint32_t a, uint32_t b) {
                    if (dst[a] != dst[b]) return dst[a] > dst[b];
                    return a < b;
                });
                for (uint32_t i = static_cast<uint32_t>(top_k_val); i < V; ++i) {
                    dst[ord[i]] = -std::numeric_limits<float>::infinity();
                }
            }
        }
    };

    /* 7A. Fast Path (top_p = 1.0, top_k = -1): Unnormalized 16-shard Philox Gumbel-Max (maximum + winner) */
    std::vector<float> oracle_logits_fast;
    build_oracle_logits(tree, grammar_bits.data(), -1, oracle_logits_fast);

    uint32_t multi_tok_accepts = 0u;
    for (uint32_t step = 1u; step <= 200u; ++step) {
        s16::WireTreeCmd t_sharded = tree;
        t_sharded.philox_step      = step;

        s16::WireTreeCmd t_oracle  = t_sharded;
        t_oracle.temperature       = 1.0f; /* already scaled by 1/T in oracle_logits_fast */
        t_oracle.top_p             = 1.0f;

        s16::kernels::GpuTreeVerifyOutcome gpu_out{};
        size_t ag16_bytes = 0u;
        s16::kernels::emulate_16way_sharded_gpu_gumbel_max(
            t_sharded, raw_logits.data(), V,
            base_counts.data(), grammar_bits.data(), grammar_armed.data(),
            sparams, gpu_out, &ag16_bytes);

        const auto cpu_out =
            eval_cpu_oracle(t_oracle, oracle_logits_fast.data(), V);

        S16_CHECK(ag16_bytes == W * 16u * (sizeof(float) + sizeof(s16::kernels::ShardedGumbelWinner)),
                  "Fast-path PAIR_AG16 payload must be 16 x (4 + 8) B/row");
        S16_CHECK(gpu_out.accepted_leaf_idx == cpu_out.accepted_leaf_idx,
                  "16-way sharded unnormalized Gumbel-Max leaf matches s16::cpu_ref");
        S16_CHECK(gpu_out.committed_count == cpu_out.committed_count,
                  "16-way sharded unnormalized Gumbel-Max tau matches s16::cpu_ref");
        S16_CHECK(gpu_out.accepted_path_mask == cpu_out.accepted_path_mask,
                  "16-way sharded unnormalized Gumbel-Max path_mask matches s16::cpu_ref");
        S16_CHECK(gpu_out.bonus_token_id == cpu_out.bonus_token_id,
                  "16-way sharded unnormalized Gumbel-Max bonus_token_id matches s16::cpu_ref");
        if (gpu_out.committed_count >= 2u) ++multi_tok_accepts;
    }
    S16_CHECK(multi_tok_accepts > 50u, "multi-token tree acceptances exercised on 16-shard Gumbel-Max");

    /* 7B. Dead-Grammar Fail-Closed Check (0 allowed bits across all 16 shards -> EOS on shard 10!) */
    {
        std::vector<uint32_t> zero_grammar(W * GWords, 0u);
        s16::WireTreeCmd t_dead = tree;
        t_dead.philox_step      = 777ULL;
        s16::kernels::GpuTreeVerifyOutcome dead_out{};
        s16::kernels::emulate_16way_sharded_gpu_gumbel_max(
            t_dead, raw_logits.data(), V,
            base_counts.data(), zero_grammar.data(), grammar_armed.data(),
            sparams, dead_out);
        S16_CHECK(dead_out.committed_count == 1u && dead_out.bonus_token_id == 333,
                  "0 allowed grammar bits must fail closed to eos_token_id (333 on shard 10)");
    }

    /* 7C. Distributed Nucleus (top_p = 0.78) + Top-K (top_k = 19) 64 B/row AR16 Dual-Pivot Path
     *     Across ALL 3 Stochastic Modes (kSharedGumbel, kBlockVerify, kOtFork)! */
    sparams.top_k = 19;
    s16::WireTreeCmd nuc_tree = tree;
    nuc_tree.top_p = 0.78f;

    std::vector<float> oracle_logits_nuc;
    build_oracle_logits(nuc_tree, grammar_bits.data(), sparams.top_k, oracle_logits_nuc);

    for (s16::SpecVerifyMode mode : {s16::SpecVerifyMode::kSharedGumbel,
                                     s16::SpecVerifyMode::kBlockVerify,
                                     s16::SpecVerifyMode::kOtFork}) {
        uint32_t mode_multi_accepts = 0u;
        for (uint32_t step = 1u; step <= 150u; ++step) {
            s16::WireTreeCmd t_sharded = nuc_tree;
            t_sharded.verify_mode      = static_cast<uint8_t>(mode);
            t_sharded.philox_step      = 5000ULL + step;

            s16::WireTreeCmd t_oracle  = t_sharded;
            t_oracle.temperature       = 1.0f; /* pre-scaled in oracle_logits_nuc */
            t_oracle.top_p             = 0.78f;

            s16::kernels::GpuTreeVerifyOutcome gpu_out{};
            size_t ar16_bytes = 0u;
            s16::kernels::emulate_16way_sharded_gpu_nucleus_tree_verify(
                t_sharded, raw_logits.data(), V,
                base_counts.data(), grammar_bits.data(), grammar_armed.data(),
                sparams, gpu_out, &ar16_bytes);

            const auto cpu_out =
                eval_cpu_oracle(t_oracle, oracle_logits_nuc.data(), V);

            S16_CHECK(sizeof(gpu_out) == 32u, "GpuTreeVerifyOutcome must be 32 B/slot");
            S16_CHECK(ar16_bytes > 0u && ar16_bytes < (W * V * sizeof(float)),
                      "Distributed 64 B/row AR16 summary avoids full-vocab AllGather");
            S16_CHECK(gpu_out.accepted_leaf_idx == cpu_out.accepted_leaf_idx,
                      "16-way distributed top_p/top_k tree leaf matches s16::cpu_ref");
            S16_CHECK(gpu_out.committed_count == cpu_out.committed_count,
                      "16-way distributed top_p/top_k tau matches s16::cpu_ref");
            S16_CHECK(gpu_out.accepted_path_mask == cpu_out.accepted_path_mask,
                      "16-way distributed top_p/top_k path_mask matches s16::cpu_ref");
            S16_CHECK(gpu_out.bonus_token_id == cpu_out.bonus_token_id,
                      "16-way distributed top_p/top_k bonus_token_id matches s16::cpu_ref");
            if (gpu_out.committed_count >= 2u) ++mode_multi_accepts;
        }
        S16_CHECK(mode_multi_accepts > 30u, "multi-token acceptances exercised on distributed nucleus path");
    }
}

void test_decode_invariants() {
    using namespace s16;
    using namespace s16::kernels;
    static_assert(decode_pool_rows(1u, 0u) == 1u && decode_pool_rows(3u, 4u) == 12u);
    static_assert(decode_pool_rows(2u, 99u) == 64u && decode_pool_rows(32u, 24u) == 256u);
    static_assert(router_shard(16, 896, true, true) == RouterShard::Mxfp8);
    static_assert(router_shard(16, 896, true, false) == RouterShard::Bf16);
    static_assert(router_shard(16, 896, false, false) == RouterShard::Bf16);
    static_assert(router_shard(8, 896, true, true) == RouterShard::None);
    static_assert(router_shard(16, 895, true, true) == RouterShard::None);
    static_assert(kda_verify_steps(0u) == 1u && kda_verify_steps(33u) == 32u);
    static_assert(sizeof(KdaStep) * kda_verify_steps(4u) == 6304u);
    {
        uint64_t rng = 0xc0da117u;
        std::vector<KdaStep> steps(S16_DSPARK_MAX_TREE_NODES);
        int32_t parents[S16_DSPARK_MAX_TREE_NODES];
        for (uint32_t n = 1; n <= steps.size(); ++n) {
            for (uint32_t trial = 0u; trial < 64u; ++trial) {
                // Deep chain, wide fork, then independently randomized branching.
                for (uint32_t u = 0u; u < n; ++u)
                    steps[u].parent = parents[u] = !u ? -1 : trial == 0u ? int32_t(u - 1u) :
                        trial == 1u ? 0 : int32_t(splitmix32(rng) % u);
                kda_prepare_ancestor_masks(steps.data(), n);
                for (uint32_t u = 0u; u < n; ++u) {
                    uint32_t path = 0u;
                    for (int32_t p = parents[u]; p >= 0; p = parents[p]) path |= 1u << p;
                    S16_CHECK(uint32_t(steps[u].parent) == path, "staged KDA ancestor set matches parent walk");
                    S16_CHECK(kda_mask_continues(path, u) == (parents[u] == int32_t(u) - 1),
                              "KDA mask selects the same state reuse at every fork");
                }
            }
        }
    }
    static_assert(kMaxCachedWholeGraphs > 88u);
    // Keep the difference before division, even near the bottom of FP32.
    WireTreeCmd tiny{};
    tiny.nodes[0].parent_idx = -1;
    tiny.num_nodes = 1;
    tiny.verify_mode = static_cast<uint8_t>(SpecVerifyMode::kSharedGumbel);
    tiny.top_p = 1.f;
    float logits[64]{};
    logits[49] = 0.001f;
    for (const float t : {1e-7f, 1e-9f, std::numeric_limits<float>::denorm_min()}) {
        tiny.temperature = t;
        GpuTreeVerifyOutcome outcome{};
        emulate_16way_sharded_gpu_gumbel_max(tiny, logits, 64u, nullptr, nullptr, nullptr, {}, outcome);
        S16_CHECK(outcome.bonus_token_id == 49, "tiny positive temperature uses centered logits");
    }
    // Equal maxima on different shards must follow Philox at T=2^-22.
    // Rounding uncentered scores at 64/T would instead favor the lower ID.
    tiny.temperature = 0x1p-22f;
    logits[3] = logits[49] = 64.f;
    unsigned high = 0;
    for (uint64_t seed = 1; seed <= 64; ++seed) {
        tiny.philox_seed = seed;
        GpuTreeVerifyOutcome outcome{};
        emulate_16way_sharded_gpu_gumbel_max(tiny, logits, 64u, nullptr, nullptr, nullptr, {}, outcome);
        const auto key = dev_derive_philox_step_seed(seed, tiny.philox_step);
        const bool pick_high = dev_philox4x32_uniform_f64(key, 0, 49, 0x53313647u) >
                               dev_philox4x32_uniform_f64(key, 0, 3, 0x53313647u);
        S16_CHECK(outcome.bonus_token_id == (pick_high ? 49 : 3), "tiny-T tie follows Philox");
        high += pick_high;
    }
    S16_CHECK(high > 0 && high < 64, "both tied shards win");
    static_assert(kPrewarmWidths == std::array<uint32_t, 23>{
        1, 2, 3, 4, 5, 6, 7, 8, 9, 10, 11, 12, 13, 14, 15, 16, 18, 20, 22, 24, 28, 32, 40});
    static_assert(kPrewarmLongWidths == std::array<uint32_t, 5>{1, 8, 12, 16, 24});
    static_assert(kPrewarmWidths.size() + kPrewarmLongWidths.size() == 28u);
    static_assert(prewarm_spans(40u, 8u, 8u) == 8u);
    static_assert(!distribute_dsa_scores(24, 16384, false) && distribute_dsa_scores(25, 16384, false));
    static_assert(distribute_dsa_scores(32, 4096, true) && !distribute_dsa_scores(32, 4096, false));
    static_assert(prewarm_spans(3u, 64u, 24u) == 1u && prewarm_spans(16u, 64u, 24u) == 1u);
    static_assert(prewarm_spans(22u, 8u, 24u) == 8u && prewarm_spans(32u, 64u, 24u) == 8u);
    static_assert(prewarm_spans(24u, 1u, 24u) == 1u && prewarm_spans(28u, 1u, 24u) == 0u);
    static_assert(prewarm_spans(32u, 8u, 4u) == 8u && prewarm_spans(32u, 8u, 3u) == 0u);
    for (uint32_t n = 1; n <= 32; ++n) {
        const auto capacity = kda_verify_steps(n);
        S16_CHECK(capacity == span_bucket(n) && n <= capacity && capacity <= 32u,
                  "KDA launch and graph use the same safe capacity");
        S16_CHECK(capacity == 1 || capacity == 4 || capacity == 8 || capacity == 16 ||
                  capacity == 24 || capacity == 32, "KDA span ceiling");
    }
    const WholePassKey even{64, 16, 4, 4096, false, false, false, false};
    auto ragged = even;
    ragged.span_capacity = span_bucket(5);
    auto equivalent = ragged;
    equivalent.span_capacity = span_bucket(8);
    S16_CHECK(!(equivalent < ragged) && !(ragged < equivalent), "ragged 5-8 share one graph");
    S16_CHECK(even < ragged && !(ragged < even), "KDA graphs distinguish 16x4 and ragged 64-row launches");
    auto local = even;
    local.use_mla_replica = true;
    S16_CHECK((local < even) != (even < local), "local and owner MLA require distinct collective schedules");

    // Each stripe consists of four consecutive K32 blocks. The third
    // stripe loses one unit in the two-way sum, but survives four-way.
    constexpr uint32_t k = S16_K31_HIDDEN_SIZE;
    static_assert(mx_projection_splits(224, k) == 8u && mx_projection_splits(512, 2048) == 8u);
    static_assert(mx_projection_splits(512, 2016) == 4u && mx_projection_splits(1024, 512) == 4u);
    static_assert(mx_projection_splits(1025, 1024) == 2u && mx_projection_splits(7168, k) == 2u);
    static_assert(mx_projection_splits(7168, 224) == 1u && mx_projection_splits(512, 128) == 1u);
    auto reduce = [](uint32_t cols) {
        const uint32_t splits = mx_projection_splits(cols, k);
        const float block[] = {16777216.f, 0.f, 1.f, 0.f, -16777216.f};
        float partial[8]{};
        for (size_t i = 0; i < std::size(block); ++i) partial[i % splits] += block[i];
        return std::accumulate(partial, partial + splits, 0.f);
    };
    const auto owner = mla_front_plan(1504, 1504, k);
    const auto peer = mla_front_plan(928, 1504, k);
    S16_CHECK(reduce(928) != reduce(1504), "old DSA projection diverged with rank ownership");
    S16_CHECK(!owner.separate_gate() && peer.separate_gate() &&
              reduce(peer.index_cols) == reduce(owner.index_cols) && reduce(peer.gate_cols) == reduce(928),
              "replicated DSA follows the owner's K order, while local gates keep their original order");
    static_assert(mx_projection_splits(1152, 1536) == mx_projection_splits(1408, 1536));

    // Place a 24-node fork after another slot, with the root on the last
    // token of a page and the leaf in a different DSA scoring slice.
    constexpr uint32_t base = 2047u, first = 3u, pages = 33u;
    WireRowMeta rows[first + 24]{};
    for (int i = 0; i < 24; ++i)
        rows[first + i] = {1, int(base) + i, i, i ? int(first) : -1};
    rows[first + 16].parent_row = first + 2;
    rows[first + 23].parent_row = first + 16;
    const uint32_t lengths[] = {7u, base};
    uint32_t pt[2 * pages]{};
    for (uint32_t i = 0; i < pages; ++i) pt[pages + i] = pages - 1u - i;
    const DsaPagedBatch batch{rows, nullptr, lengths, pages, first + 16};
    const auto physical = [&](uint32_t pos) { return pt[pages + pos / 64u] * 64u + pos % 64u; };
    const uint32_t visible = decode_visible_length(rows, first, 24, base);
    S16_CHECK(decode_visible_length(rows, first, 1, base) == 2048u && visible == 2051u,
              "DSA crossover counts ancestors and excludes siblings");
    const uint32_t path[] = {0u, 2u, 16u, 23u};
    for (uint32_t i = 0; i < visible; ++i) {
        const uint32_t pos = i < base ? i : base + path[i - base];
        S16_CHECK(dsa_physical_token(pt, batch, 7, visible, i) == physical(pos),
                  "paged DSA uses absolute parents across tiles and discontiguous pages");
    }
    rows[first + 16].parent_row = first - 1;
    S16_CHECK(!decode_visible_length(rows, first, 24, base), "reject cross-slot parent");
    rows[first + 16].parent_row = first + 2;
    rows[first + 23].pos = base + 3;
    S16_CHECK(!decode_visible_length(rows, first, 24, base), "reject aliased speculative KV write");
}

void test_mla_replica_coverage() {
    using namespace s16;
    MlaReplicaCoverage replica{};
    constexpr uint32_t hot = MlaReplicaCoverage::max_pages - 1u;
    constexpr uint32_t cold = hot + 1u;
    static_assert(cold * kKvPageTokens == 32768u);
    const uint32_t table[] = {hot, 2u, cold};
    S16_CHECK(!replica.covers(table, 3, 0, 1), "disabled replica forces owner MLA");
    replica.pages = cold;
    S16_CHECK(!replica.covers(nullptr, 3, 0, 1) && !replica.covers(table, 0, 0, 1) &&
              !replica.covers(table, 3, 0, 0), "missing table, empty table, and empty tree are ineligible");
    S16_CHECK(replica.covers(table, 3, 0, 1) && !replica.covers(table, 3, 1, 1),
              "fresh speculative writes need no prior contents, committed tokens do");

    for (uint32_t i = 0; i < 64u; ++i) replica.write(hot, i);
    S16_CHECK(replica.covers(table, 1, 63, 1) && !replica.covers(table, 1, 63, 2) &&
              replica.covers(table, 2, 63, 2), "storage for every branch must fit across page boundaries");
    replica.write(hot, 63, false);
    S16_CHECK(replica.covers(table, 2, 63, 2) && !replica.covers(table, 2, 64, 1),
              "a cold-to-hot tree commit leaves a hole until that token is rewritten");
    replica.write(hot, 63);
    for (uint32_t i = 64u; i < 128u; ++i) replica.write(2u, i);
    S16_CHECK(replica.covers(table, 3, 104, 24) && !replica.covers(table, 3, 105, 24),
              "ignore inactive pages, reject even one speculative sibling on page 512");
    replica.copy_page(cold, 2u);
    S16_CHECK(replica.covers(table, 2, 64, 1) && !replica.covers(table, 2, 65, 1),
              "COW from an unreplicated page invalidates a previously warm destination");
    replica.copy_page(hot, 2u);
    replica.write(hot, 1, false);
    S16_CHECK(replica.covers(table + 1, 1, 63, 1) && !replica.covers(table, 2, 65, 1),
              "COW preserves the copied prefix independently of later source writes");
    replica.copy_page(hot, 2u);
    S16_CHECK(!replica.covers(table + 1, 1, 2, 1), "COW propagates holes in a hot prefix");
    replica.write(cold, 1u);
    replica.copy_page(hot, cold);
    S16_CHECK(!replica.covers(table + 2, 1, 0, 1), "out-of-range writes never enable local reads");

    std::array<uint32_t, cold> full{};
    for (uint32_t page = 0; page < cold; ++page) {
        full[page] = hot - page;
        for (uint32_t i = 0; i < kKvPageTokens; ++i) replica.write(page, i);
    }
    for (uint32_t count : {83u, 141u}) {
        constexpr uint32_t prefix = 8192u;
        const uint32_t last = (prefix + count - 1u) / kKvPageTokens;
        S16_CHECK(replica.covers(full.data(), full.size(), prefix, count), "warm prefill covers prefix and new pages");
        replica.write(full[0], 13u, false);
        S16_CHECK(!replica.covers(full.data(), full.size(), prefix, count), "reject incomplete long prefix");
        replica.write(full[0], 13u);
        const auto page = full[last];
        full[last] = cold;
        S16_CHECK(!replica.covers(full.data(), full.size(), prefix, count), "reject cold final write page");
        full[last] = page;
        const WholePassKey warm{count, 1, 0, 16384, true, true, count >= sp16_min_rows(nullptr), true};
        auto owner = warm;
        owner.use_mla_replica = false;
        S16_CHECK((owner < warm) != (warm < owner), "warm local graph must not replay an owner exchange");
    }
    S16_CHECK(replica.covers(full.data(), full.size(), 32744u, 24u) &&
              !replica.covers(full.data(), full.size(), 32745u, 24u),
              "default hot pool includes exactly 32768 physical slots");
}

void test_ragged_prefill_plans() {
    using namespace s16;
    constexpr uint32_t automatic = UINT32_MAX;
    static_assert(prefill_rs_slices(511, automatic) == 1 && prefill_rs_slices(511, 4) == 1);
    static_assert(prefill_rs_slices(512, automatic) == 4 && prefill_rs_slices(1023, automatic) == 4);
    using s16::kernels::MoeTilePolicy;
    static_assert(!moe_mixed_tiles(MoeTilePolicy::Auto, 33u) && !moe_mixed_tiles(MoeTilePolicy::Auto, 63u));
    static_assert(moe_mixed_tiles(MoeTilePolicy::Auto, 64u) && moe_mixed_tiles(MoeTilePolicy::Auto, 996u));
    static_assert(!moe_mixed_tiles(MoeTilePolicy::Narrow, 996u));
    static_assert(prefill_rs_slices(1024, automatic) == 4 && prefill_rs_slices(4800, automatic) == 4);
    static_assert(prefill_rs_slices(4800, 0) == 1 && prefill_rs_slices(4800, 1) == 1);
    static_assert(prefill_rs_slices(4800, 2) == 2 && prefill_rs_slices(996, 4) == 4);
    static_assert(prefill_rs_slices(4800, 3) == 1 && prefill_rs_slices(4800, 8) == 1);
    for (uint32_t rows : {996u, 3395u, 3971u, 4800u}) {
        const uint32_t aligned = rows / 64u * 64u;
        const uint32_t snaps[] = {16u, aligned - 16u, aligned};
        const uint32_t bad[] = {16u, aligned - 1u, aligned};
        S16_CHECK(kda_wy_rows(rows, snaps) == aligned && kda_wy_rows(rows, bad) == 0u,
                  "WY requires 16-row checkpoints only inside the aligned prefix");
        if (aligned < rows) {
            const uint32_t tail[] = {aligned, aligned + 1u, rows};
            S16_CHECK(kda_wy_rows(rows, tail) == aligned,
                      "linear tail checkpoints leave the WY interior eligible");
        }
        const uint32_t width = S16_K31_HIDDEN_SIZE / prefill_rs_slices(rows, automatic);
        S16_CHECK(width % 128u == 0u && width * prefill_rs_slices(rows, automatic) == S16_K31_HIDDEN_SIZE,
                  "projection strips span H exactly in complete output tiles");
    }
    constexpr uint32_t no_snaps[3]{};
    static_assert(kda_wy_rows(63, no_snaps) == 0 && kda_wy_rows(4800, no_snaps) == 4800);
    static_assert(kda_wy_rows(3395, no_snaps) == 3392 && kda_wy_rows(996, no_snaps) == 960);
    static_assert(kda_wy_rows(3971, no_snaps) == 3968);
}

// Fold the local attention result, gather A and B in prompt order and
// exercise a small SiTU FFN with one intermediate channel per TP rank.
// Return the next attention's hidden rows and saved prefixes in prompt order.
std::vector<uint16_t> prefill_ffn_handoff(
    s16::PrefillMode mode, uint32_t m, uint32_t split,
    const std::vector<s16::bf16_t>& attention, std::vector<s16::bf16_t> bank,
    uint32_t requested_strips = UINT32_MAX)
{
    using namespace s16;
    constexpr uint32_t world = 16u, dim = 4u, blocks = 2u;
    const uint32_t local = sp_rows(0u, m, 0u).local;
    const uint32_t ffn_cut = mode == PrefillMode::Dual ? split : 0u;
    std::vector<bf16_t> running(attention.size()), result(attention.size()), next(attention.size());
    bf16_t norm[dim], proj[dim], weights[world][3][dim];
    uint64_t seed = 5611u;
    for (auto& x : norm) x = bf16_t::from_float(rand_uniform(seed, 0.7f, 1.2f));
    for (auto& x : proj) x = bf16_t::from_float(rand_uniform(seed, -0.25f, 0.25f));
    for (auto& tp : weights)
        for (auto& row : tp)
            for (auto& x : row) x = bf16_t::from_float(rand_uniform(seed, -0.5f, 0.5f));

    auto aggregate = [&](const SpRows& shard, uint32_t rank, bool snapshot, bf16_t* dst) {
        const size_t off = size_t(rank * local + shard.local_first) * dim;
        uint32_t nvb = 1u;
        kernels::emulate_attn_res_fused_aggregate(
            (snapshot ? result : attention).data() + off, running.data() + off, bank.data() + off * blocks,
            nvb, snapshot, norm, proj, norm, nullptr, dst, nullptr, nullptr, shard.valid, dim, blocks);
        S16_CHECK(nvb == (snapshot ? 2u : 1u), "both parts enter FFN with matching residual history");
    };
    for (uint32_t first = 0u; first < m;) {
        const uint32_t count = !first && ffn_cut ? ffn_cut : m - first;
        std::vector<bf16_t> hidden(count * dim), act(count * world);
        const uint32_t ffn_split = mode == PrefillMode::Hybrid ? split : 0u;
        for (uint32_t offset = 0; offset < count;) {
            const uint32_t part = !offset && ffn_split ? ffn_split : count - offset;
            for (uint32_t rank = 0; rank < world; ++rank) {
                const auto sh = sp_rows(first + offset, part, rank);
                aggregate(sh, rank, false, hidden.data() + (offset + sh.base) * dim);
                for (uint32_t i = 0; i < sh.valid; ++i) {
                    const auto dst = kernels::sp_ffn_output_row(offset + sh.base + i, count, ffn_split);
                    const auto expected = ffn_split ? rank * local + sh.local_first + i : sh.base + i;
                    S16_CHECK(dst == expected,
                              "projection returns each prompt row to its attention owner");
                }
            }
            offset += part;
        }
        for (uint32_t row = 0; row < count; ++row) {
            for (uint32_t rank = 0; rank < world; ++rank) {
                float gate = 0.0f, up = 0.0f;
                for (uint32_t d = 0; d < dim; ++d) {
                    const float x = hidden[row * dim + d].to_float();
                    gate += x * weights[rank][0][d].to_float();
                    up += x * weights[rank][1][d].to_float();
                }
                act[row * world + rank] = bf16_t::from_float(cpu_ref::situ_scalar_f32(
                    bf16_t::from_float(gate).to_float(), bf16_t::from_float(up).to_float()));
            }
        }
        const uint32_t strips = ffn_cut ? 1u : prefill_rs_slices(count, requested_strips);
        const uint32_t width = dim / strips;
        const uint32_t padded = sp_rows(first, count, 0u).local * world;
        std::vector<bf16_t> rx(padded * dim);
        for (uint32_t row = 0; row < count; ++row) {
            const auto packet = kernels::sp_ffn_output_row(row, count, ffn_split);
            S16_CHECK(packet < count, "only the end of the last strip shard may be padding");
            for (uint32_t s = 0; s < strips; ++s) {
                for (uint32_t d = 0; d < width; ++d) {
                    float partial[world];
                    for (uint32_t tp = 0; tp < world; ++tp)
                        partial[tp] = bf16_t::from_float(act[row * world + tp].to_float() *
                            weights[tp][2][s * width + d].to_float()).to_float();
                    rx[(s * padded + packet) * width + d] = bf16_t::from_float(canonical_tree_sum_f32_16(partial));
                }
            }
        }
        for (uint32_t rank = 0; rank < world; ++rank) {
            const auto sh = sp_rows(first, count, rank);
            for (uint32_t i = 0; i < sh.valid; ++i) {
                const auto dst = (rank * local + sh.local_first + i) * dim;
                for (uint32_t s = 0; s < strips; ++s)
                    std::copy_n(rx.data() + (s * padded + sh.base + i) * width, width, result.data() + dst + s * width);
            }
        }
        first += count;
    }
    std::vector<uint16_t> gathered(m * dim * 2u);
    for (uint32_t first = 0u; first < m;) {
        const uint32_t count = !first && split ? split : m - first;
        for (uint32_t rank = 0; rank < world; ++rank) {
            const auto sh = sp_rows(first, count, rank);
            aggregate(sh, rank, true, next.data() + (rank * local + sh.local_first) * dim);
        }
        for (uint32_t row = first; row < first + count; ++row) {
            const auto pos = sp_rows(first, count, 0u).packet_row(row, local);
            for (uint32_t d = 0; d < dim; ++d) {
                gathered[row * dim + d] = next[pos * dim + d].bits;
                gathered[(m + row) * dim + d] = bank[(pos * blocks + 1u) * dim + d].bits;
            }
        }
        first += count;
    }
    return gathered;
}

// Exercise the same partition, checkpoint mapping and row permutation used
// by the runner, with real host WY arithmetic on all 16 rank shards.
void test_dual_prefill_16rank() {
    using namespace s16;
    constexpr auto hybrid = PrefillMode::Hybrid;
    static_assert(sp16_min_rows(nullptr) == 64u && sp16_min_rows("96") == 96u);
    static_assert(sp16_min_rows("96x") == 64u && sp16_min_rows("513") == 64u);
    static_assert(sp16_min_rows("257") == 257u && sp16_min_rows("512") == 512u);
    static_assert(unsharded_rows(64, 128, 64) == 256u && unsharded_rows(512, 128, 64) == 511u);
    for (uint32_t rows = 1; rows <= 512; ++rows)
        S16_CHECK(sp16_min_rows(std::to_string(rows).c_str()) == rows, "every supported SP threshold parses");
    const auto parse = [](const char* setting) {
        return RuntimeModes::parse([&](const char* name) {
            return std::strcmp(name, "S16_PREFILL_DUAL_MB") == 0 ? setting : nullptr;
        });
    };
    S16_CHECK(parse(nullptr).prefill_dual_mb == hybrid && parse("1").prefill_dual_mb == hybrid,
              "hybrid is the default prefill mode");
    S16_CHECK(parse("0").prefill_dual_mb == PrefillMode::Unsplit && parse("2").prefill_dual_mb == PrefillMode::Dual,
              "explicit prefill modes match the dispatch policy");
    S16_CHECK(!parse("20").valid && !parse("").valid, "invalid prefill modes fail the startup vote");
    static_assert(!prefill_split_rows(1023, hybrid, true, false, false, 1));
    static_assert(!prefill_split_rows(1024, hybrid, true, false, true, 1));
    static_assert(!prefill_split_rows(1024, hybrid, true, true, false, 1));
    static_assert(!prefill_split_rows(1024, hybrid, true, false, false, 2));
    static_assert(!prefill_split_rows(1024, hybrid, false, false, false, 1));
    static_assert(prefill_split_rows(4800, hybrid, true, false, false, 1) == 2368u);
    static_assert(prefill_split_rows(3395, hybrid, true, false, false, 1) == 1664u);

    constexpr uint32_t world = 16u, dim = 4u;
    uint64_t seed = 4701u;
    for (uint32_t m : {1024u, 1025u, 3395u, 4800u}) {
        const auto cut = prefill_split_rows(m, hybrid, true, false, false, 1u);
        const uint32_t local = (m + 15u) / 16u;
        const PrefillSpan span{3u, 0u, m, {cut - 16u, cut, m}, {2u, 0u, 1u}};
        std::vector<float> q(m * dim), k(m * dim), v(m * dim), g(m * dim), beta(m, 0.25f);
        for (size_t i = 0; i < q.size(); ++i) {
            q[i] = rand_uniform(seed, -0.25f, 0.25f);
            k[i] = rand_uniform(seed, -0.25f, 0.25f);
            v[i] = rand_uniform(seed);
            g[i] = rand_uniform(seed, -0.25f, -0.01f);
        }
        // Each TP rank carries its own recurrent state between launches.
        auto run = [&](const char* setting) {
            const auto modes = parse(setting);
            S16_CHECK(modes.valid, "valid prefill mode");
            const auto mode = modes.prefill_dual_mb;
            const uint32_t a = prefill_split_rows(m, mode, true, false, false, 1u);
            S16_CHECK(a == (mode == PrefillMode::Unsplit ? 0u : cut), "attention partition matches mode");
            std::vector<float> state(world * dim * dim, 0.125f), output(world * m * dim);
            for (uint32_t rank = 0; rank < world; ++rank)
                state[rank * dim * dim] = float(rank + 1u) / 128.0f;
            std::array<uint32_t, 3> checkpoints{};
            std::vector<bf16_t> packets(local * world * dim, bf16_t::from_bits(0xffffu));
            std::vector<bf16_t> bank(packets.size() * 2u);
            for (uint32_t first = 0u; first < m;) {
                const auto count = !first && a ? a : m - first;
                const auto part = prefill_slice(span, first, count);
                for (uint32_t j = 0; j < 3u && part.snap_rows[j]; ++j)
                    checkpoints[part.snap_ids[j]] = first + part.snap_rows[j];
                for (uint32_t rank = 0; rank < world; ++rank) {
                    const size_t off = size_t(first) * dim;
                    kernels::emulate_kda_chunk_wy_prefill(q.data() + off, k.data() + off, v.data() + off,
                        g.data() + off, beta.data() + first, state.data() + rank * dim * dim,
                        output.data() + rank * m * dim + off, count, 1u, dim);
                }
                for (uint32_t rank = 0; rank < world; ++rank) {
                    const auto shard = sp_rows(first, count, rank);
                    S16_CHECK(shard.local_first + shard.local <= local, "no additional residual bank rows");
                    for (uint32_t i = 0; i < shard.valid; ++i) {
                        const auto row = first + shard.base + i;
                        const auto dest = rank * local + shard.local_first + i;
                        for (uint32_t d = 0; d < dim; ++d) {
                            float partial[world];
                            for (uint32_t src = 0; src < world; ++src)
                                partial[src] = bf16_t::from_float(output[(src * m + row) * dim + d]).to_float();
                            packets[dest * dim + d] = bf16_t::from_float(canonical_tree_sum_f32_16(partial));
                            bank[dest * dim * 2u + d] = bf16_t::from_float(v[row * dim + d]);
                        }
                    }
                }
                first += count;
            }
            auto gathered = prefill_ffn_handoff(mode, m, a, packets, bank);
            if (mode == PrefillMode::Hybrid) {
                for (const auto strips : {1u, 2u})
                    S16_CHECK(gathered == prefill_ffn_handoff(mode, m, a, packets, bank, strips),
                              "single RX and two or four projection strips preserve both attention inputs");
            }
            S16_CHECK((checkpoints == std::array<uint32_t, 3>{cut, m, cut - 16u}), "preserve snapshot ID and position");
            output.insert(output.end(), state.begin(), state.end());
            return std::make_pair(std::move(output), std::move(gathered));
        };
        const auto unsplit = run("0");
        for (const auto* setting : {"1", "2"}) {
            const auto split = run(setting);
            S16_CHECK(std::memcmp(unsplit.first.data(), split.first.data(), unsplit.first.size() * sizeof(float)) == 0,
                      "S16_PREFILL_DUAL_MB preserves all KDA rows and final state bits");
            S16_CHECK(unsplit.second == split.second, "SP16 preserves all BF16 FFN residuals, taps and next hidden rows");
        }
    }
}

void test_gpu_runtime_modes() {
    using namespace s16;
    constexpr RuntimeModes defaults{};
    static_assert(defaults.dsa_ways == 0 && defaults.dsa_q8 == 1 && defaults.dsa_radix11 == 1);
    static_assert(defaults.moe_w13_prefetch == 1 && defaults.kda_ancestor_masks == 1);
    static_assert(defaults.moe_w13_tile == 32 && defaults.rs16_registered_shard_elems == 163840 &&
                  defaults.rs16_switch_wave == 0 && defaults.reg_routed_gather == 0);
    const auto parse = [](const char* key, const char* value) {
        return RuntimeModes::parse([&](const char* name) {
            return std::strcmp(name, key) == 0 ? value : nullptr;
        });
    };
    S16_CHECK(parse("S16_DSA_WAYS", nullptr) == defaults && parse("S16_DSA_WAYS", "auto") == defaults,
              "unset and explicit auto have the same runtime vote");
    S16_CHECK(parse("S16_DSA_WAYS", "8").dsa_ways == 8 && parse("S16_DSA_WAYS", "16").dsa_ways == 16,
              "explicit scorer widths survive parsing");
    S16_CHECK(!parse("S16_DSA_WAYS", "0").valid, "auto requires its named setting");
    S16_CHECK(!parse("S16_DSA_SCORER", "legacy").dsa_q8 && !parse("S16_DSA_TOPK_MODE", "legacy").dsa_radix11,
              "legacy scoring and top-k remain available");
    S16_CHECK(!parse("S16_MOE_W13_PREFETCH", "0").moe_w13_prefetch &&
              !parse("S16_KDA_ANCESTOR_MASKS", "0").kda_ancestor_masks,
              "explicit zero disables prefetch and ancestor masks");
}

void test_dsa_radix11() {
    using namespace s16;
    using namespace s16::kernels;
    static_assert(dsa_radix11_stripes(1048576u) == 64u);
    static_assert(dsa_radix11_scratch_bytes(8u, 1048576u) ==
                  8u * (4u + 64u * 2048u) * sizeof(uint32_t));
    static_assert(dsa_radix11_row_words(16384u) >= 4u + 16u + 4096u);
    static_assert(dsa_radix11_row_words(32768u) >= 4u + 32u + 4096u);
    for (const uint32_t stride : {4096u, 65537u, 1048576u}) {
        for (const bool paged : {false, true}) {
            const test::DsaRadixCases data(stride, paged);
            const DsaPagedBatch batch = paged ?
                DsaPagedBatch{data.rows.data(), data.lengths.data(), nullptr, data.page_count, data.offset}
                : DsaPagedBatch{};
            std::vector<int32_t> got(data.expected.size(), data.untouched);
            constexpr uint32_t guard = 0xabcdef98u;
            const size_t words = dsa_radix11_scratch_bytes(data.size(), stride) / sizeof(uint32_t);
            std::vector<uint32_t> scratch(words + 2u, guard);
            emulate_dsa_topk2048_radix11(data.scores.data(), paged ? nullptr : data.query_pos.data(),
                got.data(), data.size(), stride, paged ? data.pages.data() : nullptr, batch, scratch.data() + 1u);
            S16_CHECK(got == data.expected,
                      "radix11 matches full-bit order, chronological ties and physical page remapping");
            S16_CHECK(scratch.front() == guard && scratch.back() == guard,
                      "radix11 stripe and compact storage fit the exact scratch bound");
            S16_CHECK(data.check_pivots(scratch.data() + 1u),
                      "exact buckets finish early, bounded buckets compact, larger ties use all 32 bits");
        }
    }
}

void test_dsa_q8() {
    using namespace s16;
    using namespace s16::kernels;
    static_assert(sizeof(DsaQ8ScorerSmem) <= 35u * 1024u);
    // Across each m16n8 write, each lane must have its own bank.
    for (uint32_t n : {0u, 8u}) for (uint32_t i : {0u, 1u}) {
        uint32_t banks = 0;
        for (uint32_t lane = 0; lane < 32u; ++lane) {
            const uint32_t h = lane / 4u, c = n + 2u * (lane % 4u) + i;
            banks |= 1u << ((h * 16u + (c ^ dsa_q8_swizzle(h))) & 31u);
        }
        S16_CHECK(banks == UINT32_MAX, "Q8 contribution stores have disjoint banks");
    }
    uint64_t rng = 0x81632a0u;
    constexpr uint32_t stride = 2057u, pages = 33u, first = 2u;
    const uint32_t lengths[] = {1, 1, 0, 65, 16, 15, 513, 0, 1025, 63, 2057, 0, 128};
    constexpr uint32_t rows = std::size(lengths) - first;
    WireRowMeta meta[first + rows]{};
    int32_t positions[rows];
    for (uint32_t q = 0; q < rows; ++q) {
        meta[q + first] = {int32_t(q % 2u), int32_t(lengths[q + first]) - 1, 0, -1};
        positions[q] = int32_t(lengths[q + first]) - 2;
    }
    uint32_t table[2u * pages];
    for (uint32_t i = 0; i < pages; ++i) {
        table[i] = 2u * (pages - i - 1u);
        table[pages + i] = 2u * i + 1u;
    }
    std::vector<DsaIndexKTokenEntry> pool(2u * pages * 64u);
    for (auto& key : pool) {
        for (auto& v : key.k_idx) v = fp8_e4m3_t::from_float_sat(rand_uniform(rng));
        key.k_idx_scale = rand_uniform(rng, 0.1f, 1.2f);
    }
    std::vector<bf16_t> queries(rows * 4096u), weights(rows * 32u);
    for (auto& v : queries) v = bf16_t::from_float(rand_uniform(rng));
    for (auto& v : weights) v = bf16_t::from_float(rand_uniform(rng));
    std::fill_n(queries.data() + 4096u, 128u, bf16_t::from_float(0.f));
    const auto score = [&](DsaPagedBatch batch) {
        std::vector<float> output(rows * stride, -9999.f);
        emulate_dsa_scores(queries.data(), weights.data(), pool.data(), table, positions,
                           batch, output.data(), rows, stride);
        return output;
    };
    DsaPagedBatch batch{meta, lengths, nullptr, pages, first};
    S16_CHECK(!dsa_q8_eligible(batch), "zero strip length selects the legacy scorer");
    const auto expected = score(batch);
    for (uint32_t q = 0; q < rows; ++q) {
        const uint32_t visible = lengths[q + first];
        const float* out = expected.data() + q * stride;
        if (visible) S16_CHECK(out[visible - 1] == -INFINITY && std::isfinite(out[0]), "causal mask");
        S16_CHECK(std::all_of(out + visible, out + stride, [](float v) { return v == -9999.f; }),
                  "short and trailing rows retain their existing scores");
    }
    for (uint32_t k : {8u, 16u, 32u}) {
        batch.q8_pages = k;
        S16_CHECK(dsa_q8_eligible(batch), "supported Q8 strip length");
        const auto output = score(batch);
        S16_CHECK(std::memcmp(output.data(), expected.data(), output.size() * sizeof(float)) == 0,
                  "Q8 warp fragments match scalar K32 scores across sparse mixed slots and strip tails");
    }
    batch.q8_pages = 15u;
    S16_CHECK(!dsa_q8_eligible(batch), "invalid strip length retains legacy scorer");
    batch.q8_pages = 16u;
    const uint32_t bases[] = {0, 0};
    batch.slot_seq_lens = bases;
    S16_CHECK(!dsa_q8_eligible(batch), "tree suffix always retains legacy scorer");
}

void test_long_prefill_workspace() {
    using namespace s16;
    // Short suffixes have no MoE tail. Scores and optional radix bins must
    // fit together in the slab reserved before the startup vote.
    for (uint32_t width : {2049u, 4096u, 16384u, 16385u, 49152u, 65536u, 131072u,
                           262144u, 524288u, S16_K31_MAX_POSITION_EMBEDDINGS, kDsaScratchFloats}) {
        for (size_t radix_words : {size_t(0), kernels::dsa_radix11_row_words(width)}) {
            for (uint32_t requested : {0u, 8u, 16u, 32u}) {
                for (uint32_t rows : {1u, 7u, 32u, 255u, 256u, 4800u}) {
                    const auto plan = dsa_scratch_plan(rows, width, 0u, radix_words * sizeof(uint32_t), requested);
                    S16_CHECK(!plan.reclaimed && plan.rows && plan.rows <= rows, "valid fallback tile");
                    S16_CHECK(plan.radix == (radix_words && width + radix_words <= kDsaScratchFloats),
                              "use radix only when a complete row fits");
                    const size_t words = width + (plan.radix ? radix_words : 0u);
                    S16_CHECK(plan.rows * words <= kDsaScratchFloats, "fallback never grows the startup slab");
                }
            }
        }
    }
    constexpr uint32_t stride = S16_K31_MAX_POSITION_EMBEDDINGS;
    constexpr size_t score = size_t(stride) * sizeof(float);
    constexpr size_t hist = kernels::dsa_radix11_scratch_bytes(1u, stride);
    static_assert(kDsaScratchFloats / stride == 4u);
    for (auto extra : {size_t(0), hist}) {
        const auto per = score + extra;
        for (auto requested : {0u, 8u, 16u, 32u}) {
            for (auto n : {8u, 16u, 32u}) {
                for (auto budget : {n * per - 1u, n * per}) {
                    const auto plan = dsa_scratch_plan(4800, stride, budget, extra, requested);
                    S16_CHECK(plan.radix == bool(extra), "radix and score buffers included together");
                    S16_CHECK(plan.reclaimed == (budget >= 8u * per), "reclaim only complete tiles");
                    const auto cap = plan.reclaimed ? budget : kDsaScratchFloats * sizeof(float);
                    S16_CHECK(plan.rows && plan.rows * per <= cap, "tile does not exceed phase span");
                    if (plan.reclaimed)
                        S16_CHECK(plan.rows == std::min(requested ? requested : 32u, budget == n * per ? n : n / 2u),
                                  "largest eligible tile within requested limit");
                }
            }
        }
    }
    constexpr size_t q = 6u * 576u * sizeof(bf16_t), o = 6u * 512u * sizeof(bf16_t);
    for (uint32_t rows : {2368u, 2432u, 3395u, 4800u}) {
        for (size_t limit : {1u, 47u, 127u, 2368u, rows - 1u, rows, rows * 2u}) {
            const size_t half = 8u * q * limit;
            const uint32_t tile = owner_mla_tile_rows(rows, half, q, o);
            S16_CHECK(tile && tile <= limit && tile <= rows, "owner tile uses smaller wire half");
            S16_CHECK((tile == rows) == (limit >= rows), "unnecessary tiling avoided");
            size_t total = 0u;
            for (uint32_t first = 0; first < rows; first += tile) {
                const auto count = std::min(tile, rows - first);
                S16_CHECK(count * 8u * q <= half && count * 8u * o <= half, "gather and scatter fit");
                total += count;
            }
            S16_CHECK(total == rows, "tile tail included exactly once");
        }
        const size_t padded = (rows + 15u) & ~15u;
        const uint32_t cut = prefill_split_rows(rows, PrefillMode::Hybrid, true, false, false, 1);
        const size_t a = routed_gather_offset(rows, 0, 7488, 3696);
        const size_t b = routed_gather_offset(rows, cut, 7488, 3696);
        S16_CHECK(a == 7488u * padded && b == a + cut * 3696u, "hidden and down regions disjoint");
        const auto layout = DirectSlabLayout::compute(16, 65536, padded * 14336u);
        S16_CHECK(layout.can_gather_sp((rows - cut) * 231u, b), "both gathered tiles fit");
        S16_CHECK(!DirectSlabLayout::compute(16, 65536, padded * 8192u).can_gather_sp(rows * 231u, a),
                  "undersized second plane must use staging");
    }
    static_assert(owner_mla_tile_rows(4800, 8u * q - 1u, q, o) == 0u);
}

void test_mla_broadcast_policy() {
    using namespace s16;
    constexpr uint32_t capacity = UINT16_MAX;
    for (uint32_t rows : {1u, 32u, 47u, 48u, 255u, 256u, 2368u, 4800u}) {
        for (uint32_t visible : {capacity - 1u, capacity, capacity + 1u}) {
            const auto requested = [=](MlaLongMode mode) {
                return mla_broadcast_requested(mode, rows >= 256u, rows >= S16_GB10_NUM_SMS,
                                               visible <= capacity);
            };
            S16_CHECK(requested(MlaLongMode::Auto) == (rows >= 256u && visible <= 65535u),
                      "auto broadcasts only large single-packet prefills");
            S16_CHECK(!requested(MlaLongMode::Owner), "forced owner always skips broadcast");
            S16_CHECK(requested(MlaLongMode::Broadcast) == (rows >= 48u),
                      "forced broadcast allows tiled dictionaries for unsplit prefills");
        }
    }
}

void test_owner_mla_wire_tiling() {
    using namespace s16;
    constexpr uint32_t ways = S16ClusterTopology::kOwnerCacheWays, rows = 83u, heads = 6u;
    constexpr size_t latent = S16_K31_KV_LORA_RANK, width = latent + S16_K31_QK_ROPE_HEAD_DIM;
    constexpr size_t q = heads * width, o = heads * latent;
    constexpr size_t half = ways * 17u * q * sizeof(bf16_t);
    constexpr uint32_t tile = owner_mla_tile_rows(rows, half, q * sizeof(bf16_t), o * sizeof(bf16_t));
    static_assert(tile == 17u && tile < rows && rows % tile != 0u);

    // Each row selects a unit latent key and its negative. The two-key
    // softmax gives tanh(score) in the selected channel, zero elsewhere.
    uint64_t rng = 0x83a1u;
    std::vector<bf16_t> queries(ways * rows * q);
    for (auto& x : queries) x = bf16_t::from_float(rand_uniform(rng));
    const auto attend = [](const bf16_t* query, bf16_t* context, uint32_t row) {
        const size_t channel = (37u * row) % latent;
        std::fill_n(context, o, bf16_t::from_bits(0));
        for (uint32_t h = 0; h < heads; ++h) {
            const float score = query[h * width + channel].to_float() / std::sqrt(192.0f);
            context[h * latent + channel] = bf16_t::from_float(std::tanh(score));
        }
    };
    std::vector<bf16_t> expected(ways * rows * o), actual(expected.size(), bf16_t::from_bits(0xffffu));
    for (uint32_t i = 0; i < ways * rows; ++i)
        attend(queries.data() + i * q, expected.data() + i * o, i % rows);

    std::vector<bf16_t> gathered(half / sizeof(bf16_t)), scattered(gathered.size());
    std::array<uint32_t, rows> visits{};
    uint32_t tiles = 0u;
    for (uint32_t first = 0; first < rows; first += tile) {
        const uint32_t count = std::min(tile, rows - first);
        ++tiles;
        for (uint32_t w = 0; w < ways; ++w)
            std::copy_n(queries.data() + (w * rows + first) * q, count * q, gathered.data() + w * count * q);
        for (uint32_t r = 0; r < count; ++r) {
            ++visits[first + r];
            for (uint32_t w = 0; w < ways; ++w) {
                const size_t i = w * count + r;
                attend(gathered.data() + i * q, scattered.data() + i * o, first + r);
            }
        }
        for (uint32_t w = 0; w < ways; ++w)
            std::copy_n(scattered.data() + w * count * o, count * o, actual.data() + (w * rows + first) * o);
    }
    S16_CHECK(tiles == 5u && std::all_of(visits.begin(), visits.end(), [](uint32_t n) { return n == 1u; }),
              "owner tiles cover every query row once, including the short tail");
    S16_CHECK(actual == expected, "constrained owner wire preserves untiled BF16 contexts on every way");
}

void test_dsa_scorer_routing() {
    using namespace s16;
    constexpr auto topo = S16ClusterTopology::default_spark16();
    constexpr uint64_t positions = dsa_query_positions(topo);
    const auto source = [](uint64_t map, uint32_t slice) { return (map >> (4u * slice)) & 15u; };
    static_assert(S16ClusterTopology::kOwnerCacheWays == 8u);
    for (const uint32_t n : {16u, 17u, 31u, 33u, 255u, 2368u, 2432u, 4800u}) {
        const auto chunk = (n + 15u) / 16u;
        const auto cap = size_t(chunk) * 8192u * 16u;
        for (bool replica : {false, true}) {
            std::vector<int32_t> rx(16u * chunk, -1);
            for (uint32_t rank = 0; rank < 16u; ++rank) {
                const uint32_t pos = topo.entry(rank).island_pos;
                auto plan = [&](bool prefill, size_t half, uint32_t width, uint32_t stride = 1048576u) {
                    return dsa_shard(width, 16u, rank, pos, n, stride, prefill, true,
                                     replica, pos == 0u, half, 512u, 8192u);
                };
                for (const auto stride : {32768u, 49152u, 49153u, 1048576u}) {
                    const auto ways = replica || stride > 49152u ? 16u : 8u;
                    S16_CHECK(plan(true, 2u * cap, 0, stride).ways == ways, "adaptive DSA scorer width");
                    for (const auto width : {8u, 16u})
                        S16_CHECK(plan(true, 2u * cap, width, stride).ways == width, "forced DSA scorer width");
                }
                const auto sh = plan(true, cap, 16);
                S16_CHECK(sh.ways == 16 && sh.routed && sh.chunk == chunk, "all ranks share slice size");
                S16_CHECK(sh.begin == std::min(rank * chunk, n) && sh.end == std::min(sh.begin + chunk, n),
                          "logical rank partition includes zero-row scorers");
                const auto base = source(kDsaLogicalRanks, rank) * chunk;
                for (auto i = sh.begin; i < sh.end; ++i)
                    rx[base + i - sh.begin] = int32_t(2368u + i);
                S16_CHECK(plan(true, cap - 1u, 16).ways != 16u, "reject short RX by one byte");
                S16_CHECK(plan(true, cap, 8).ways != 16u, "forced island routing never expands");
                S16_CHECK(plan(false, 2u * cap, 16).ways == 8u && plan(false, 2u * cap, 0).ways == 8u,
                          "decode stays on island");
            }
            for (uint32_t i = 0; i < rx.size(); ++i)
                S16_CHECK(rx[i] == (i < n ? int32_t(2368u + i) : -1), "single offset and padded index prefix");
        }
    }
    static_assert(dsa_shard(16, 16, 0, 0, 15, 1048576, true, true, false, true, SIZE_MAX, 512, 8192).ways == 8);
    static_assert(dsa_shard(16, 16, 0, 0, 16, 4096, true, true, false, true, SIZE_MAX, 512, 8192).ways == 1);
    static_assert(dsa_shard(16, 1, 0, 0, 16, 1048576, true, false, false, true, SIZE_MAX, 512, 8192).ways == 1);
    for (uint32_t rank = 0; rank < 16u; ++rank) {
        const auto group = topo.entry(rank).island_group;
        const auto scorers = dsa_scorer_ranks(topo, rank);
        S16_CHECK(source(positions, rank) == topo.entry(rank).island_pos,
                  "prefill sends each scorer only its own query rows");
        for (uint32_t pos = 0; pos < 8u; ++pos) {
            const auto scorer = source(scorers, pos);
            S16_CHECK(topo.entry(scorer).island_group == group && source(positions, scorer) == pos,
                      "each replica reads all eight top-k slices from its own island");
        }
    }
}

void test_sp_shard_layout() {
    using namespace s16::kernels;
    constexpr uint32_t h = S16_K31_HIDDEN_SIZE;
    constexpr uint32_t shard = 5u * h / 16u;
    static_assert(shard == 2240u && sp_latent_bytes(224u) == 232u);
    static_assert(sp_latent_bytes(224u) - 224u == 8u);
    for (uint32_t rows : {96u, 97u, 113u, 255u, 256u, 4800u}) {
        const uint32_t local = (rows + 15u) / 16u;
        // Follow the 224-column shard through the source/destination transpose.
        std::vector<size_t> records(size_t(16u) * local * 16u, SIZE_MAX);
        for (uint32_t r = 0; r < rows; ++r) {
            for (uint32_t d = 0; d < 16u; ++d) {
                const size_t packet = sp_packet_row(d, local, r % local);
                records[size_t(r / local) * 16u * local + packet] = size_t(r) * 3584u + d * 224u;
            }
        }
        for (uint32_t d = 0; d < 16u; ++d) {
            for (uint32_t r = 0; r < 16u * local; ++r) {
                const size_t index = (size_t(r / local) * 16u + d) * local + r % local;
                S16_CHECK(records[index] == (r < rows ? size_t(r) * 3584u + d * 224u : SIZE_MAX),
                          "SP receive preserves source rows and excludes padding");
            }
        }
        // Every vector of a tap must map to the same FC column even when
        // the shard crosses a plane boundary and the last rank is empty.
        for (uint32_t tap = 0; tap < 5u; ++tap) {
            for (uint32_t col = 0; col < h; col += 8u) {
                const uint32_t flat = tap * h + col;
                for (uint32_t row : {0u, local - 1u}) {
                    const size_t src = sp_tap_element(rows, row, h, flat);
                    S16_CHECK(src == (size_t(tap) * rows + row) * h + col,
                              "SP tap uses the full planar stride");
                    const size_t dst = sp_packet_row(flat / shard, local, row) * shard + flat % shard;
                    S16_CHECK(dst / (shard * local) == flat / shard && dst % shard == flat % shard,
                              "SP tap lands in its FC shard");
                }
            }
        }
    }
}

struct ProfileClock {
    static inline std::chrono::microseconds time{};
    static auto now() { return time; }
};

void test_boundary_profile() {
    using namespace std::chrono_literals;
    using namespace s16;
    S16_CHECK(!profile_rank(0, nullptr, "1") && !profile_rank(0, "0", "1") &&
              profile_rank(0, "1", nullptr) && !profile_rank(1, "1", "0") && profile_rank(15, "1", "1"),
              "boundary profiling is opt-in and rank selective");
    LongPrefillProfile<ProfileClock> profile;
    auto fence = [] { ProfileClock::time += 1us; return true; };
    S16_CHECK(profile.mark(false, nullptr, fence) && !ProfileClock::time.count(),
              "disabled long-context timing adds no fences");
    for (uint32_t bytes : {640u, 672u}) {
        S16_CHECK(profile.mark(true, nullptr, fence), "start after query exchange");
        ProfileClock::time += 7us;
        S16_CHECK(profile.mark(true, &profile.score_us, fence), "score stage");
        ProfileClock::time += 3us;
        S16_CHECK(profile.mark(true, &profile.index_us, fence), "index stage");
        profile.packet(&bytes, 2048u);
        ProfileClock::time += 19us;
        S16_CHECK(profile.mark(true, &profile.broadcast_us, fence), "broadcast stage");
    }
    S16_CHECK(profile.score_us == 16 && profile.index_us == 8 && profile.broadcast_us == 40 &&
              profile.owner_us == 0 && profile.packets == 2 && profile.broadcast_bytes == 1312 &&
              profile.unique_bound == 4096, "accumulate disjoint timings, bytes and unique-key bounds");
    S16_CHECK(!profile.mark(true, &profile.owner_us, [] { return false; }) && profile.owner_us == 0,
              "failed stream completion cannot publish timing");
    struct TestDoorbell {
        bool wait_ready() { ProfileClock::time += 2us; return true; }
        bool acknowledge() { ProfileClock::time += 3us; return true; }
        bool finish() { ProfileClock::time += 7us; return true; }
    } doorbell;
    const uint32_t steps[] = {4, 5};
    double stages = 0;
    BoundaryProfile result;
    const bool ok = result.measure<ProfileClock>(doorbell, steps,
        [](uint32_t delay) { ProfileClock::time += std::chrono::microseconds(delay); return true; },
        [&](uint32_t, double us) { stages += us; });
    S16_CHECK(ok && result.gpu_wait_us == 4 && result.coll_us == 9 && result.ack_us == 6 &&
              result.finish_us == 7 && stages == 19, "doorbell timers exclude the final signal from GPU wait");
}

/* 8. Run Static sm_121a SASS/PTX & Kernel Hygiene Auditor (+ Negative Selftests) */
void test_static_sm121_kernel_auditor() {
    const int rc = std::system("python3 tools/audit_sm121_kernels.py --selftest");
    S16_CHECK(rc == 0, "tools/audit_sm121_kernels.py --selftest must pass 100%");
}

} // namespace

int main() {
    test_sm121_hardware_planners_and_smem_bounds();
    test_m16n8k32_mxfp8_mxfp4_and_scale_swizzles();
    test_moe_rounding();
    test_wide_w13();
    test_dense_layout_and_grids();
    test_bf16_m16n8k16_and_mxfp8_dense_emul();
    test_kda_delta_log_tree_and_chunk_wy();
    test_certified_lmhead_4bit_exactness();
    test_moe_lpt_4bucket_scheduler();
    test_16way_sharded_gpu_sampling_and_tree_verify_parity();
    test_decode_invariants();
    test_mla_replica_coverage();
    test_ragged_prefill_plans();
    test_dual_prefill_16rank();
    test_gpu_runtime_modes();
    test_dsa_radix11();
    test_long_prefill_workspace();
    test_mla_broadcast_policy();
    test_owner_mla_wire_tiling();
    test_dsa_scorer_routing();
    test_dsa_q8();
    test_sp_shard_layout();
    test_boundary_profile();
    test_static_sm121_kernel_auditor();

    if (g_failures != 0) {
        std::fprintf(stderr, "test_cuda_host_launchers FAILED with %d failure(s)\n", g_failures);
        return 1;
    }
    std::printf("[PASS] test_cuda_host_launchers: all 24 sm_121a, decode, profiling and auditor suites green!\n");
    return 0;
}
