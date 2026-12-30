#include <cmath>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <dlfcn.h>
#include <limits>
#include <numeric>
#include <vector>

#include "s16_cpu_ref.hpp"
#include "s16_kernels.cuh"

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
            T, H, E, K_top, 0u, E, cfg.routed_scaling_factor);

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

    /* 7A. Fast Path (top_p = 1.0, top_k = -1): Unnormalized 16-shard Philox Gumbel-Max (8 B/row PAIR_AG16!) */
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

        S16_CHECK(ag16_bytes == W * 16u * sizeof(s16::kernels::ShardedGumbelWinner),
                  "Fast-path PAIR_AG16 payload must be strictly 16 x 8 B/row");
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

/* 8. Run Static sm_121a SASS/PTX & Kernel Hygiene Auditor (+ Negative Selftests) */
void test_static_sm121_kernel_auditor() {
    const int rc = std::system("python3 tools/audit_sm121_kernels.py --selftest");
    S16_CHECK(rc == 0, "tools/audit_sm121_kernels.py --selftest must pass 100%");
}

} // namespace

int main() {
    test_sm121_hardware_planners_and_smem_bounds();
    test_m16n8k32_mxfp8_mxfp4_and_scale_swizzles();
    test_bf16_m16n8k16_and_mxfp8_dense_emul();
    test_kda_delta_log_tree_and_chunk_wy();
    test_certified_lmhead_4bit_exactness();
    test_moe_lpt_4bucket_scheduler();
    test_16way_sharded_gpu_sampling_and_tree_verify_parity();
    test_static_sm121_kernel_auditor();

    if (g_failures != 0) {
        std::fprintf(stderr, "test_cuda_host_launchers FAILED with %d failure(s)\n", g_failures);
        return 1;
    }
    std::printf("[PASS] test_cuda_host_launchers: all 8 sm_121a tile/swizzle/KDA/LM-head/sharded-sampling/auditor suites green!\n");
    return 0;
}
