#include <algorithm>
#include <array>
#include <cmath>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <limits>
#include <set>
#include <string>
#include <vector>

#include "s16_config.h"
#include "s16_cpu_ref.hpp"
#include "s16_ctrl_wire.hpp"
#include "s16_fast.h"
#include "s16_kv_state.hpp"
#include "s16_pack.h"
#include "s16_rdma.hpp"
#include "s16_topo.hpp"
#include "s16_types.hpp"

namespace {

int g_tests_run = 0;

#define S16_CHECK(cond)                                                                       \
    do {                                                                                      \
        if (!(cond)) {                                                                        \
            std::fprintf(stderr, "[FAIL] %s:%d: assertion failed: %s\n", __FILE__, __LINE__,  \
                         #cond);                                                              \
            std::exit(1);                                                                     \
        }                                                                                     \
    } while (0)

#define S16_RUN_TEST(fn)                                  \
    do {                                                  \
        ++g_tests_run;                                    \
        fn();                                             \
        std::printf("  [PASS] %-44s\n", #fn);             \
    } while (0)

/* ============================================================================
 * 1. Public C ABI & Wire Protocol Layout Lock Verification
 * ============================================================================ */

void test_abi_and_wire_struct_layouts() {
    /* .s16p pack structs */
    S16_CHECK(sizeof(S16PackHeader) == 128);
    S16_CHECK(alignof(S16PackHeader) == 8);
    S16_CHECK(sizeof(S16TensorEntry) == 256);
    S16_CHECK(alignof(S16TensorEntry) == 8);
    S16_CHECK(s16_pack_compute_data_offset(0u) == 65536ULL);
    S16_CHECK((s16_pack_compute_data_offset(497340u) % 65536ULL) == 0ULL);

    /* Control & RDMA handshake wire structs */
    S16_CHECK(sizeof(s16::StartupAgreement) == 64);
    S16_CHECK(alignof(s16::StartupAgreement) == 8);
    S16_CHECK(sizeof(s16::DirectSlabMrInfo) == 32);
    S16_CHECK(alignof(s16::DirectSlabMrInfo) == 8);
    S16_CHECK(sizeof(s16::StepCmdHeader) == 24);
    S16_CHECK(sizeof(s16::WireRowMeta) == 16);
    S16_CHECK(sizeof(s16::WireTreeNode) == 16);
    S16_CHECK(sizeof(s16::WireTreeCmd) == 552);
    S16_CHECK(sizeof(s16::CoalescedTruncateItem) == 24);
    S16_CHECK(sizeof(s16::CompactPrefillBurstHeader) == 24);
    S16_CHECK(sizeof(s16::ThermalPaceState) == 24);

    /* Check little-endian magic constants "S16M" and "S16B" */
    s16::StepCmdHeader cmd{};
    cmd.magic = s16::kStepCmdMagic;
    S16_CHECK(cmd.valid_magic());
    char m4[4]{};
    std::memcpy(m4, &cmd.magic, 4);
    S16_CHECK(std::memcmp(m4, "S16M", 4) == 0);

    s16::CompactPrefillBurstHeader burst{};
    burst.magic = s16::kBurstCmdMagic;
    S16_CHECK(burst.valid_magic());
    std::memcpy(m4, &burst.magic, 4);
    S16_CHECK(std::memcmp(m4, "S16B", 4) == 0);

    /* Extern "C" s16_fast.h layout locks */
    S16_CHECK(S16_ABI_VERSION == 1u);
    static_assert(S16_OK == 0 && S16_ERR_ABI_MISMATCH == 1 && S16_ERR_INVALID_ARG == 2 &&
                  S16_ERR_IO == 3 && S16_ERR_PACK_CORRUPT == 4 && S16_ERR_STARTUP_DISAGREE == 5 &&
                  S16_ERR_OOM_UMA_FLOOR == 6 && S16_ERR_RDMA_FAULT == 7 && S16_ERR_THERMAL_TRIP == 8 &&
                  S16_ERR_SLOT_FULL == 9 && S16_ERR_NOT_FOUND == 10 && S16_ERR_INTERNAL == 11 &&
                  S16_ERR_KV_FULL == 12);
    S16_CHECK(sizeof(s16_init_cfg_t) == 128 && alignof(s16_init_cfg_t) == 8);
    S16_CHECK(sizeof(s16_engine_info_t) == 128 && alignof(s16_engine_info_t) == 8);
    S16_CHECK(sizeof(s16_submit_opts_t) == 80 && alignof(s16_submit_opts_t) == 8);
    S16_CHECK(sizeof(s16_step_token_t) == 40 && alignof(s16_step_token_t) == 8);
    S16_CHECK(sizeof(s16_metrics_t) == 128 && alignof(s16_metrics_t) == 8);
    S16_CHECK(sizeof(s16_image_ref_t) == 64 && alignof(s16_image_ref_t) == 8);
    S16_CHECK(sizeof(s16_parity_probe_t) == 64 && alignof(s16_parity_probe_t) == 8);
}

/* ============================================================================
 * 2. Numeric Types, Quantizers, Hybrid UE8M0 Scales, Inline W2 & SfAtom32x4
 * ============================================================================ */

void test_bf16_fp8_ue8m0_mxfp4_types() {
    using namespace s16;

    /* BF16 IEEE Round-to-Nearest-Even */
    S16_CHECK(bf16_t::from_float(0.0f).bits == 0x0000u);
    S16_CHECK(bf16_t::from_float(-0.0f).bits == 0x8000u);
    S16_CHECK(bf16_t::from_float(1.0f).bits == 0x3F80u);
    S16_CHECK(bf16_t::from_float(-2.0f).to_float() == -2.0f);

    /* Exact BF16 midpoint tie-to-even test:
     * 0x3F800000 (1.0, even LSB 0) + 0x00008000 -> rounds to 0x3F80 (tie to even!)
     * 0x3F810000 (odd LSB 1)       + 0x00008000 -> rounds to 0x3F82 (tie to even!) */
    const float tie_even = std::bit_cast<float>(0x3F808000u);
    const float tie_odd  = std::bit_cast<float>(0x3F818000u);
    S16_CHECK(bf16_t::from_float(tie_even).bits == 0x3F80u);
    S16_CHECK(bf16_t::from_float(tie_odd).bits  == 0x3F82u);
    S16_CHECK(std::isnan(bf16_t::from_float(std::numeric_limits<float>::quiet_NaN()).to_float()));

    /* OCP FP8 E4M3FN: verify all 256 codes round-trip losslessly (except 0x7F/0xFF NaN) */
    for (uint32_t b = 0u; b < 256u; ++b) {
        const fp8_e4m3_t code{static_cast<uint8_t>(b)};
        const float val = code.to_float();
        if ((b & 0x7Fu) == 0x7Fu) {
            S16_CHECK(code.is_nan());
            S16_CHECK(std::isnan(val));
            S16_CHECK(fp8_e4m3_t::from_float_sat(val).is_nan());
        } else {
            const fp8_e4m3_t rt = fp8_e4m3_t::from_float_sat(val);
            S16_CHECK(rt.bits == static_cast<uint8_t>(b));
        }
    }
    /* Saturation at +-448.0f and SiTU(4,25) strict bound < 100 < 448 */
    S16_CHECK(fp8_e4m3_t::from_float_sat(448.0f).to_float() == 448.0f);
    S16_CHECK(fp8_e4m3_t::from_float_sat(10000.0f).to_float() == 448.0f);
    S16_CHECK(fp8_e4m3_t::from_float_sat(-999.0f).to_float() == -448.0f);
    S16_CHECK(fp8_e4m3_t::from_float_sat(std::numeric_limits<float>::infinity()).to_float() == 448.0f);

    const float situ_hi = cpu_ref::situ_scalar_f32(100.0f, 100.0f);
    const float situ_lo = cpu_ref::situ_scalar_f32(100.0f, -100.0f);
    S16_CHECK(situ_hi > 99.9f && situ_hi <= 100.0f && situ_hi < fp8_e4m3_t::kMaxFinite);
    S16_CHECK(situ_lo < -99.9f && situ_lo >= -100.0f);

    /* UE8M0 power-of-two scale tests */
    S16_CHECK(ue8m0_t{0x00u}.to_float() == std::ldexp(1.0f, -127));
    S16_CHECK(ue8m0_t{0x7Fu}.to_float() == 1.0f);
    S16_CHECK(ue8m0_t{0x80u}.to_float() == 2.0f);
    S16_CHECK(ue8m0_t{0x7Eu}.to_float() == 0.5f);
    S16_CHECK(ue8m0_t{0xFEu}.to_float() == std::ldexp(1.0f, 127));
    S16_CHECK(std::isnan(ue8m0_t{0xFFu}.to_float()));
    S16_CHECK(ue8m0_t::from_amax_for_e4m3(448.0f).bits == 0x7Fu);  /* scale = 1.0 */
    S16_CHECK(ue8m0_t::from_amax_for_e4m3(449.0f).bits == 0x80u);  /* ceil pow2 -> 2.0 */
    S16_CHECK(ue8m0_t::from_amax_for_e2m1(6.0f).bits   == 0x7Fu);  /* scale = 1.0 */
    S16_CHECK(ue8m0_t::from_amax_for_e2m1(6.5f).bits   == 0x80u);  /* scale = 2.0 */

    /* MXFP4 E2M1 16-entry LUT & all 7 RNE midpoints */
    for (uint8_t nib = 0u; nib < 16u; ++nib) {
        const float v = mxfp4_e2m1x2_t::decode_nibble(nib);
        S16_CHECK(v == kE2M1Lut[nib]);
        if (nib != 8u) { /* skip -0.0 sign check */
            S16_CHECK(mxfp4_e2m1x2_t::encode_e2m1_rne(v) == nib);
        }
    }
    S16_CHECK(mxfp4_e2m1x2_t::decode_nibble(mxfp4_e2m1x2_t::encode_e2m1_rne(0.25f)) == 0.0f);
    S16_CHECK(mxfp4_e2m1x2_t::decode_nibble(mxfp4_e2m1x2_t::encode_e2m1_rne(0.75f)) == 1.0f);
    S16_CHECK(mxfp4_e2m1x2_t::decode_nibble(mxfp4_e2m1x2_t::encode_e2m1_rne(1.25f)) == 1.0f);
    S16_CHECK(mxfp4_e2m1x2_t::decode_nibble(mxfp4_e2m1x2_t::encode_e2m1_rne(1.75f)) == 2.0f);
    S16_CHECK(mxfp4_e2m1x2_t::decode_nibble(mxfp4_e2m1x2_t::encode_e2m1_rne(2.50f)) == 2.0f);
    S16_CHECK(mxfp4_e2m1x2_t::decode_nibble(mxfp4_e2m1x2_t::encode_e2m1_rne(3.50f)) == 4.0f);
    S16_CHECK(mxfp4_e2m1x2_t::decode_nibble(mxfp4_e2m1x2_t::encode_e2m1_rne(5.00f)) == 4.0f);

    /* Block-32 MXFP4 & MXFP8 quantize/dequantize + m16n8k32 dot reference */
    float w_src[32]{};
    float a_src[32]{};
    for (int i = 0; i < 32; ++i) {
        w_src[i] = kE2M1Lut[i & 15] * 0.25f; /* exact on scale 0.25 (2^-2 -> exp 125) */
        a_src[i] = static_cast<float>(i - 16) * 2.0f;
    }
    mxfp4_e2m1x2_t w_pk[16]{};
    ue8m0_t w_sc{};
    quantize_mxfp4_block32(w_src, w_pk, w_sc);
    float w_deq[32]{};
    dequantize_mxfp4_block32(w_pk, w_sc, w_deq);
    for (int i = 0; i < 32; ++i) {
        S16_CHECK(w_deq[i] == w_src[i]);
    }

    fp8_e4m3_t a_q[32]{};
    ue8m0_t a_sc{};
    quantize_mxfp8_block32(a_src, a_q, a_sc);
    float a_deq[32]{};
    dequantize_mxfp8_block32(a_q, a_sc, a_deq);

    float ref_dot = 0.0f;
    for (int i = 0; i < 32; ++i) {
        ref_dot += a_deq[i] * w_deq[i];
    }
    const float hw_dot = dot_mxfp8_mxfp4_block32(a_q, a_sc, w_pk, w_sc);
    S16_CHECK(std::fabs(hw_dot - ref_dot) <= 1e-5f);
}

void test_hybrid_scales_inline_w2_and_sfatom() {
    using namespace s16;

    /* 112 blocks = 3584 / 32 (exact Kimi K3.1 Pro routed w1/w3 scale width) */
    constexpr size_t kCols = 112u;
    std::vector<ue8m0_t> row_m1(kCols), row_m2(kCols), row_m0(kCols), decoded(kCols);
    for (size_t c = 0; c < kCols; ++c) {
        row_m1[c] = ue8m0_t{static_cast<uint8_t>(122u + (c & 1u))};      /* span = 1 */
        row_m2[c] = ue8m0_t{static_cast<uint8_t>(120u + (c & 3u))};      /* span = 3 */
        row_m0[c] = ue8m0_t{static_cast<uint8_t>(110u + (c % 9u))};      /* span = 8 */
    }

    std::vector<uint8_t> stream;
    const size_t sz1 = encode_ue8m0_row_hybrid(row_m1.data(), kCols, stream);
    const size_t sz2 = encode_ue8m0_row_hybrid(row_m2.data(), kCols, stream);
    const size_t sz0 = encode_ue8m0_row_hybrid(row_m0.data(), kCols, stream);

    S16_CHECK(sz1 == 2u + (kCols / 8u)); /* 16 bytes vs 112 bytes (85.7% savings!) */
    S16_CHECK(sz2 == 2u + (kCols / 4u)); /* 30 bytes vs 112 bytes (73.2% savings!) */
    S16_CHECK(sz0 == 1u + kCols);        /* 113 bytes raw fallback */

    size_t off = 0u;
    off += decode_ue8m0_row_hybrid(stream.data() + off, stream.size() - off, kCols, decoded.data());
    S16_CHECK(decoded == row_m1);
    off += decode_ue8m0_row_hybrid(stream.data() + off, stream.size() - off, kCols, decoded.data());
    S16_CHECK(decoded == row_m2);
    off += decode_ue8m0_row_hybrid(stream.data() + off, stream.size() - off, kCols, decoded.data());
    S16_CHECK(decoded == row_m0);
    S16_CHECK(off == stream.size());

    /* Inline 32-bit W2 scale descriptor (Mode 1 <= 22 blocks, Mode 2 <= 11 blocks) */
    InlineW2ScaleDesc d1{}, d2{}, d_fail{};
    S16_CHECK(InlineW2ScaleDesc::try_pack(row_m1.data(), 22u, d1));
    S16_CHECK(d1.mode() == 1u);
    for (uint32_t b = 0; b < 22u; ++b) {
        S16_CHECK(d1.unpack_at(b) == row_m1[b]);
    }
    S16_CHECK(InlineW2ScaleDesc::try_pack(row_m2.data(), 11u, d2));
    S16_CHECK(d2.mode() == 2u);
    for (uint32_t b = 0; b < 11u; ++b) {
        S16_CHECK(d2.unpack_at(b) == row_m2[b]);
    }
    S16_CHECK(!InlineW2ScaleDesc::try_pack(row_m0.data(), 11u, d_fail));

    /* SfAtom32x4 (128 rows x 4 K-blocks = 512-byte scale atom bijection & round-trip) */
    std::set<size_t> seen_offsets;
    for (size_t r = 0; r < SfAtom32x4::kAtomRows; ++r) {
        for (size_t k = 0; k < SfAtom32x4::kAtomKBlocks; ++k) {
            const size_t idx = SfAtom32x4::offset_in_atom(r, k);
            S16_CHECK(idx < SfAtom32x4::kAtomBytes);
            seen_offsets.insert(idx);
        }
    }
    S16_CHECK(seen_offsets.size() == SfAtom32x4::kAtomBytes);

    /* Test swizzle/unswizzle on non-power-of-two matrix [300, 96] */
    constexpr size_t kRows = 300u;
    constexpr size_t kKBlk = 96u; /* 3072 / 32 */
    std::vector<ue8m0_t> src_mat(kRows * kKBlk);
    for (size_t i = 0; i < src_mat.size(); ++i) {
        src_mat[i] = ue8m0_t{static_cast<uint8_t>((i * 37u + 13u) % 254u)};
    }
    std::vector<ue8m0_t> swz(SfAtom32x4::swizzled_size_bytes(kRows, kKBlk));
    std::vector<ue8m0_t> unswz(kRows * kKBlk);
    SfAtom32x4::swizzle_scales(src_mat.data(), kRows, kKBlk, swz.data());
    SfAtom32x4::unswizzle_scales(swz.data(), kRows, kKBlk, unswz.data());
    S16_CHECK(unswz == src_mat);
}

/* ============================================================================
 * 3. Kimi K3.1 Pro (93L), mini_golden & micro_16rank Schedule + Tensor Inventory
 * ============================================================================ */

void test_kimi_k31_pro_and_test_configs() {
    const S16ModelConfig k31 = S16ModelConfig::kimi_k31_pro();
    S16_CHECK(k31.validate(16u));
    S16_CHECK(k31.num_hidden_layers == 93u);
    S16_CHECK(k31.num_kda_layers == 69u);
    S16_CHECK(k31.num_mla_layers == 24u);
    S16_CHECK(k31.hidden_size == 7168u);
    S16_CHECK(k31.intermediate_size == 33792u);
    S16_CHECK(k31.vocab_size == 163840u);
    S16_CHECK(k31.num_experts == 896u);
    S16_CHECK(k31.num_experts_per_token == 16u); /* MUST be 16, NOT 10! */
    S16_CHECK(k31.routed_expert_hidden_size == 3584u);
    S16_CHECK(k31.moe_intermediate_size == 3072u);
    S16_CHECK(k31.shared_intermediate_size == 6144u);
    S16_CHECK(k31.mla_use_nope == 1u);
    S16_CHECK(k31.dsa_index_rope_dim == 0u);
    S16_CHECK(k31.dsa_index_topk == 2048u);

    /* Verify exact 24 0-indexed MLA layers: [3, 7, ..., 87, 91, 92] (back-to-back 91 & 92!) */
    const std::array<uint32_t, 24> expected_mla = {
        3, 7, 11, 15, 19, 23, 27, 31, 35, 39, 43, 47,
        51, 55, 59, 63, 67, 71, 75, 79, 83, 87, 91, 92
    };
    std::vector<uint32_t> actual_mla;
    for (uint32_t l = 0; l < 93u; ++l) {
        if (k31.is_mla_layer(l)) {
            S16_CHECK(s16_k31_is_mla_layer(l) == 1);
            actual_mla.push_back(l);
        } else {
            S16_CHECK(k31.is_kda_layer(l));
            S16_CHECK(s16_k31_is_kda_layer(l) == 1);
        }
        S16_CHECK(k31.is_dense_mlp_layer(l) == (l == 0u));
        S16_CHECK(k31.is_latent_moe_layer(l) == (l >= 1u));
    }
    S16_CHECK(actual_mla.size() == 24u);
    for (size_t i = 0; i < 24u; ++i) {
        S16_CHECK(actual_mla[i] == expected_mla[i]);
        S16_CHECK(k31.mla_ordinal(expected_mla[i]) == static_cast<int32_t>(i));
    }
    S16_CHECK(k31.is_mla_layer(91u) && k31.is_mla_layer(92u)); /* Consecutive MLA! */

    /* Verify AttnResidual (block=12, NB=8) bank writes & candidate read counts R = nvb + 1 */
    const std::array<uint32_t, 8> expected_bank_layers = {0, 12, 24, 36, 48, 60, 72, 84};
    std::vector<uint32_t> bank_layers;
    for (uint32_t l = 0; l < 93u; ++l) {
        if (k31.writes_attn_res_bank_pre_attn(l)) {
            bank_layers.push_back(l);
        }
    }
    S16_CHECK(bank_layers.size() == 8u);
    for (size_t b = 0; b < 8u; ++b) {
        S16_CHECK(bank_layers[b] == expected_bank_layers[b]);
    }
    S16_CHECK(k31.attn_res_read_count_pre_attn(0u)  == 1u);
    S16_CHECK(k31.attn_res_read_count_pre_ffn(0u)   == 2u);
    S16_CHECK(k31.attn_res_read_count_pre_attn(12u) == 2u); /* Reads R=2 BEFORE writing B[:,1]! */
    S16_CHECK(k31.attn_res_read_count_pre_ffn(12u)  == 3u); /* Reads R=3 AFTER writing B[:,1]! */
    S16_CHECK(k31.attn_res_read_count_pre_attn(84u) == 8u); /* Reads R=8 BEFORE writing B[:,7]! */
    S16_CHECK(k31.attn_res_read_count_pre_ffn(84u)  == 9u);
    S16_CHECK(k31.attn_res_read_count_pre_attn(91u) == 9u);
    S16_CHECK(k31.attn_res_read_count_pre_attn(92u) == 9u);
    S16_CHECK(k31.attn_res_read_count_final()       == 9u);

    // Checkpoint hidden state k is produced by zero-based layer k - 1.
    constexpr uint32_t outputs[] = {75u, 79u, 83u, 87u, 91u};
    S16_CHECK(k31.dspark_num_taps == std::size(outputs));
    for (uint32_t i = 0u; i < std::size(outputs); ++i) {
        S16_CHECK(k31.is_mla_layer(outputs[i]));
        S16_CHECK(k31.dspark_tap_index(outputs[i]) == static_cast<int32_t>(i));
        S16_CHECK(k31.dspark_tap_index(outputs[i] + 1u) == -1);
        S16_CHECK(k31.writes_attn_res_bank_pre_attn(outputs[i] + 1u) == (i == 2u));
    }
    S16_CHECK(k31.dspark_tap_index(k31.num_hidden_layers - 1u) == -1);

    /* Verify MoonViT3d expanded QKV width 1536 != 1024 */
    S16_CHECK(k31.vt_num_hidden_layers == 27u);
    S16_CHECK(k31.vt_hidden_size == 1024u);
    S16_CHECK(k31.vt_qkv_hidden_size == 1536u);

    /* Verify exact SafeTensors tensor count == 497,340 & canonical pattern builders */
    S16_CHECK(s16_count_checkpoint_tensors(&k31) == 497340ULL);
    for (int p = 0; p < static_cast<int>(S16_K31_PATTERN_COUNT); ++p) {
        const std::string nm = s16::pack::k31_tensor_name(
            static_cast<s16_k31_tensor_pattern_t>(p), 3, 7);
        S16_CHECK(!nm.empty());
    }
    S16_CHECK(s16::pack::k31_tensor_name(S16_PAT_MOE_EXPERT_W1_PACKED, 92, 895) ==
              "language_model.model.layers.92.block_sparse_moe.experts.895.w1.weight_packed");
    S16_CHECK(s16::pack::k31_tensor_name(S16_PAT_DSA_K_NORM_BIAS, 91, -1) ==
              "language_model.model.layers.91.self_attn.indexer.k_norm.bias");
    for (int p = 0; p < static_cast<int>(S16_DSPARK_PATTERN_COUNT); ++p) {
        const std::string nm = s16::pack::dspark_tensor_name(
            static_cast<s16_dspark_tensor_pattern_t>(p), 4, false);
        S16_CHECK(!nm.empty());
    }
    S16_CHECK(s16::pack::dspark_tensor_name(S16_DSPARK_PAT_CONFIDENCE_PROJ_WEIGHT, 0, false) ==
              "confidence_head.proj.weight");

    /* Verify mini_golden() and micro_16rank() divisibility by W=16 & full architectural coverage */
    const S16ModelConfig mini  = S16ModelConfig::mini_golden();
    const S16ModelConfig micro = S16ModelConfig::micro_16rank();
    S16_CHECK(mini.validate(16u));
    S16_CHECK(micro.validate(16u));
    S16_CHECK(mini.is_mla_layer(6u) && mini.is_mla_layer(7u));   /* back-to-back MLA */
    S16_CHECK(micro.is_mla_layer(9u) && micro.is_mla_layer(10u));/* back-to-back MLA */
    S16_CHECK(micro.num_mla_layers == 8u);                       /* 1 MLA layer per OwnerCache slot! */
}

/* ============================================================================
 * 4. 16-Node K_2 □ K_8 Topology, Non-Uniform Ports, 7-Phase XOR & RDMA Ring
 * ============================================================================ */

void test_k2k8_topology_and_rdma_schedules() {
    using namespace s16;

    const S16ClusterTopology topo = S16ClusterTopology::default_spark16();
    S16_CHECK(topo.validate_k2k8_invariants());
    S16_CHECK(topo.eth_mtu_bytes == 1500u);
    S16_CHECK(topo.path_mtu == S16IbvMtu::kMtu1024);
    S16_CHECK(topo.gid_index == 3u);
    S16_CHECK(topo.traffic_class == 0u);

    /* Exact canonical rank 0..15 <-> spark node mapping */
    const std::array<uint32_t, 16> expected_spark_idx = {
        7, 6, 9, 11, 15, 14, 13, 12, 10, 8, 4, 5, 3, 2, 1, 0
    };
    for (uint32_t r = 0; r < 16u; ++r) {
        const auto& e = topo.entry(r);
        S16_CHECK(e.logical_node_idx == expected_spark_idx[r]);
        S16_CHECK(topo.rank_for_spark_node(expected_spark_idx[r]) == r);
        S16_CHECK(e.sibling_rank == (r ^ 1u));

        /* Exact 4 non-uniform swapped nodes: spark-06 (R1), spark-08 (R9), spark-09 (R2), spark-10 (R8) */
        const bool expect_swapped =
            (e.logical_node_idx == 6u || e.logical_node_idx == 8u ||
             e.logical_node_idx == 9u || e.logical_node_idx == 10u);
        S16_CHECK(e.has_swapped_ports() == expect_swapped);
        if (expect_swapped) {
            S16_CHECK(std::string(e.hca(S16HcaRole::kSwitchRail0).hca_name) == "rocep1s0f1");
            S16_CHECK(std::string(e.hca(S16HcaRole::kSwitchRail1).hca_name) == "roceP2p1s0f1");
            S16_CHECK(std::string(e.hca(S16HcaRole::kDirectRail0).hca_name) == "rocep1s0f0");
            S16_CHECK(std::string(e.hca(S16HcaRole::kDirectRail1).hca_name) == "roceP2p1s0f0");
        } else {
            S16_CHECK(std::string(e.hca(S16HcaRole::kSwitchRail0).hca_name) == "rocep1s0f0");
            S16_CHECK(std::string(e.hca(S16HcaRole::kSwitchRail1).hca_name) == "roceP2p1s0f0");
            S16_CHECK(std::string(e.hca(S16HcaRole::kDirectRail0).hca_name) == "rocep1s0f1");
            S16_CHECK(std::string(e.hca(S16HcaRole::kDirectRail1).hca_name) == "roceP2p1s0f1");
        }

        /* Verify all 4 HCAs use sanitized RFC 2544 198.18.<subnet>.<host>/24 addresses */
        for (uint32_t h = 0; h < 4u; ++h) {
            const std::string cidr(e.hcas[h].ipv4_cidr);
            S16_CHECK(cidr.substr(0u, 7u) == "198.18.");
        }
    }

    /* Verify 7-phase K_8 XOR 1-factorization schedule: 0 switch port collisions, full K_8 coverage */
    for (uint8_t grp = 0u; grp < 2u; ++grp) {
        std::array<uint8_t, 8> peer_visit_mask{};
        for (uint32_t phase = 1u; phase <= 7u; ++phase) {
            uint8_t used_in_phase = 0u;
            for (uint8_t pos = 0u; pos < 8u; ++pos) {
                const uint32_t r = topo.rank_at(grp, pos);
                const uint32_t peer_r = topo.k8_xor_phase_peer_rank(r, phase);
                S16_CHECK(peer_r != r);
                S16_CHECK(topo.entry(peer_r).island_group == grp);
                /* Symmetry: peer's partner in the same phase MUST be r! */
                S16_CHECK(topo.k8_xor_phase_peer_rank(peer_r, phase) == r);
                const uint8_t p_pos = topo.entry(peer_r).island_pos;
                used_in_phase |= static_cast<uint8_t>(1u << p_pos);
                peer_visit_mask[pos] |= static_cast<uint8_t>(1u << p_pos);
            }
            S16_CHECK(used_in_phase == 0xFFu); /* Bijection on all 8 switch ports! */
        }
        for (uint8_t pos = 0u; pos < 8u; ++pos) {
            /* Across phases 1..7, pos visits every slot except itself */
            S16_CHECK(peer_visit_mask[pos] == static_cast<uint8_t>(0xFFu ^ (1u << pos)));
        }
    }

    /* Verify 8-way OwnerCache distributes 24 MLA layers as 3 layers/GPU with 0 cross-island hops */
    std::array<uint32_t, 16> owned_mla_count{};
    for (uint32_t ord = 0u; ord < 24u; ++ord) {
        for (uint32_t r = 0u; r < 16u; ++r) {
            if (topo.is_mla_owner(r, ord)) ++owned_mla_count[r];
            const uint32_t owner_r = topo.owner_cache_rank_for_caller(r, ord);
            S16_CHECK(topo.entry(owner_r).island_group == topo.entry(r).island_group);
        }
    }
    for (uint32_t r = 0u; r < 16u; ++r) {
        S16_CHECK(owned_mla_count[r] == 3u);
    }

    /* Verify 2-hop wired control tree reaches all 15 worker ranks exactly once */
    std::set<uint32_t> reached = {0u};
    uint32_t hop1[8]{};
    const size_t n1 = topo.ctrl_tree_children(0u, hop1);
    S16_CHECK(n1 == 8u);
    for (size_t i = 0; i < n1; ++i) {
        S16_CHECK(reached.insert(hop1[i]).second);
        uint32_t hop2[8]{};
        const size_t n2 = topo.ctrl_tree_children(hop1[i], hop2);
        for (size_t j = 0; j < n2; ++j) {
            S16_CHECK(reached.insert(hop2[j]).second);
        }
    }
    S16_CHECK(reached.size() == 16u);

    /* Verify cluster.conf round-trip serialization + parser + invalid config rejection */
    const std::string conf_txt = topo.serialize_cluster_conf();
    S16ClusterTopology parsed{};
    std::string err;
    S16_CHECK(S16ClusterTopology::parse_cluster_conf(conf_txt, parsed, &err));
    S16_CHECK(parsed.fnv1a64_digest() == topo.fnv1a64_digest());

    std::string bad_conf = conf_txt;
    const size_t p0_pos = bad_conf.find("P0 P1");
    S16_CHECK(p0_pos != std::string::npos);
    bad_conf.replace(p0_pos, 5u, "P0 P0"); /* duplicate physical port must fail closed */
    S16_CHECK(!S16ClusterTopology::parse_cluster_conf(bad_conf, parsed, &err));

    /* Verify DirectSlabLayout non-overlapping regions */
    const DirectSlabLayout slab = DirectSlabLayout::compute(16u, 1048576u);
    S16_CHECK(slab.tx_base_offset >= slab.control_bytes);
    S16_CHECK(slab.rx_base_offset >= slab.tx_base_offset + 3u * slab.tx_per_slot_bytes);
    S16_CHECK(slab.ctrl_ring_offset >= slab.rx_base_offset + 3u * slab.rx_per_slot_bytes);
    S16_CHECK((slab.total_slab_bytes % 2097152u) == 0u);

}

void test_cluster_thermal_pacing() {
    using namespace s16;
    const auto t_cool = ThermalPaceState::compute(74.0f, 68.0f, 2u, false);
    S16_CHECK(t_cool.pace_sleep_us == 0u && t_cool.chunk_max_tokens == 8192u);
    const auto t_warn = ThermalPaceState::compute(80.0f, 74.0f, 9u, false);
    S16_CHECK(t_warn.pace_sleep_us > 10000u && t_warn.in_cooldown_hold == 0u);
    static_assert(ThermalPaceState::kMaxPaceUs == 40000u);
    const auto hot = ThermalPaceState::compute(81.49f, 74.0f, 9u, false);
    S16_CHECK(hot.pace_sleep_us > 39000u && hot.pace_sleep_us <= ThermalPaceState::kMaxPaceUs);
    const auto t_hold = ThermalPaceState::compute(81.6f, 77.0f, 9u, false);
    S16_CHECK(t_hold.in_cooldown_hold == 1u);
    const auto t_hyst = ThermalPaceState::compute(80.2f, 75.0f, 9u, true);
    S16_CHECK(t_hyst.in_cooldown_hold == 1u); /* stays in hold until <= 79.5 C! */
    const auto t_res  = ThermalPaceState::compute(79.4f, 74.0f, 9u, true);
    S16_CHECK(t_res.in_cooldown_hold == 0u);

    // Ties for peak VRM use the lowest rank, independent of peak GPU rank.
    float pairs[2u * S16_DEFAULT_WORLD_SIZE]{};
    for (uint32_t i = 0; i < S16_DEFAULT_WORLD_SIZE; ++i) {
        pairs[2u * i] = 65.0f;
        pairs[2u * i + 1u] = 50.0f;
    }
    pairs[2u * 1u + 1u] = 76.0f;
    pairs[2u * 9u] = pairs[2u * 15u] = 80.0f;
    auto sample = [&](bool held, float cap) {
        return ThermalPaceState::from_rank_pairs(pairs, S16_DEFAULT_WORLD_SIZE, held, cap);
    };
    const auto warm = sample(false, 0.0f);
    S16_CHECK(warm.worst_vrm_rank == 9u && warm.max_vrm_acpitz_c == 80.0f);
    S16_CHECK(warm.max_gpu_temp_c == 76.0f && !warm.in_cooldown_hold);
    const auto lower = sample(false, 80.0f);
    S16_CHECK(lower.in_cooldown_hold && lower.pace_sleep_us == 100000u);
    S16_CHECK(lower.chunk_max_tokens == 0u);
    pairs[2u * 9u] = 77.0f;
    pairs[2u * 15u] = 78.1f;
    S16_CHECK(sample(true, 80.0f).in_cooldown_hold);
    pairs[2u * 15u] = 78.0f;
    S16_CHECK(!sample(true, 80.0f).in_cooldown_hold);
    S16_CHECK(sample(false, 78.0f).in_cooldown_hold);
    pairs[2u * 15u] = 81.5f;
    const auto capped = sample(false, 99.0f);
    S16_CHECK(capped.worst_vrm_rank == 15u && capped.in_cooldown_hold);
    S16_CHECK(sample(false, std::numeric_limits<float>::quiet_NaN()).in_cooldown_hold);
    pairs[2u * 15u] = 79.5f;
    S16_CHECK(!sample(true, 0.0f).in_cooldown_hold);
    pairs[2u * 15u] = 84.5f;
    const auto emergency = sample(true, 81.5f);
    S16_CHECK(emergency.throttle_level == static_cast<uint8_t>(ThermalThrottleLevel::kEmergencyAbort));
    S16_CHECK(emergency.chunk_max_tokens == 0u);
}

/* ============================================================================
 * 5. Hybrid KV State: OwnerCache 5200B/tok, Delta-Log Replay KDA (C<=256), & Radix
 * ============================================================================ */

void test_owner_cache_delta_log_kda_and_radix() {
    using namespace s16;

    const S16ModelConfig k31 = S16ModelConfig::kimi_k31_pro();
    const OwnerCacheGeometry kv_geom = OwnerCacheGeometry::from_config(k31, 8u);
    S16_CHECK(kv_geom.mla_entry_bytes == 656u);
    S16_CHECK(kv_geom.dsa_entry_bytes == 132u);
    S16_CHECK(kv_geom.max_owned_mla_per_gpu == 3u);
    S16_CHECK(kv_geom.bytes_per_token_per_gpu == 5200u);
    S16_CHECK(kv_geom.bytes_per_page_per_gpu == 332800u);

    /* Exact 1,049,600-token Spark16 KV pool = 16,400 pages = 5,457,920,000 B (5.083 GiB/GPU) */
    S16_CHECK((1049600ULL / 64ULL) * kv_geom.bytes_per_page_per_gpu == 5457920000ULL);

    /* Exact 69-layer KDA state geometry at TP=16 & C=256 UMA budget verification */
    const KdaStateGeometry kda_geom = KdaStateGeometry::from_config(k31, 16u);
    S16_CHECK(kda_geom.local_heads == 6u);
    S16_CHECK(kda_geom.ssm_state_bytes_per_slot_f32 == 27131904ULL);  /* 25.875 MiB/slot */
    S16_CHECK(kda_geom.conv_state_bytes_per_slot_bf16 == 953856ULL);  /* 0.910 MiB/slot */

    KdaDeltaLogSlotManager kda_mgr;
    kda_mgr.init(kda_geom, 256u, 2048u);
    const size_t total_kda_256_bytes =
        kda_mgr.total_committed_bytes() + kda_mgr.total_delta_pool_bytes();
    // 69 layers, six heads, three FP32 vectors plus beta and three BF16 conv inputs.
    S16_CHECK(kda_geom.delta_bytes_per_verify_node + kda_geom.conv_token_bytes_per_verify_node == 955512ULL);
    S16_CHECK(kda_mgr.total_delta_pool_bytes() == 2048ULL * 955512ULL);
    /* 256 slots, 2,048 pooled rows (width eight) */
    S16_CHECK(total_kda_256_bytes < (9ULL << 30));

    kda_mgr.begin_verify_step();
    uint32_t base_row0 = 0u, base_row1 = 0u;
    S16_CHECK(kda_mgr.allocate_tree_delta_slice(0u, 24u, base_row0));
    S16_CHECK(kda_mgr.allocate_tree_delta_slice(255u, 32u, base_row1));
    S16_CHECK(base_row0 == 0u && base_row1 == 24u);

    /* Prove 0-ULP mathematical exactness of Delta-Log Replay on a branching W=6 speculative tree:
     *   Tree topology: 0 (root) -> 1 -> 3 (branch A)
     *                           -> 2 -> 4 -> 5 (branch B = accepted leaf!) */
    WireTreeCmd tree{};
    tree.slot = 0;
    tree.base_pos = 128;
    tree.num_nodes = 6u;
    const int16_t parents[6] = {-1, 0, 0, 1, 2, 4};
    const uint16_t depths[6] = { 0, 1, 1, 2, 2, 3};
    for (uint16_t i = 0; i < 6u; ++i) {
        tree.nodes[i].token_id   = 100 + i;
        tree.nodes[i].parent_idx = parents[i];
        tree.nodes[i].depth      = depths[i];
        tree.nodes[i].draft_prob = 0.9f;
        tree.nodes[i].confidence = 0.85f;
    }
    S16_CHECK(tree.validate_topology());

    uint16_t path[kMaxWireTreeNodes]{};
    const uint32_t tau = tree.extract_root_to_leaf_path(5u, path);
    S16_CHECK(tau == 4u);
    S16_CHECK(path[0] == 0u && path[1] == 2u && path[2] == 4u && path[3] == 5u);

    constexpr uint32_t D = 16u;
    std::vector<float> ssm_delta_replay(D * D), ssm_direct_oracle(D * D);
    for (size_t i = 0; i < D * D; ++i) {
        const float init_v = static_cast<float>(static_cast<int>(i) - 128) * 0.01f;
        ssm_delta_replay[i]  = init_v;
        ssm_direct_oracle[i] = init_v;
    }
    std::vector<float> tree_k(6 * D), tree_v(6 * D), tree_g(6 * D), tree_beta(6);
    std::vector<bf16_t> conv_replay(3 * 3 * D, bf16_t::from_float(0.0f));
    std::vector<bf16_t> tree_qkv(6 * 3 * D);

    for (uint32_t n = 0; n < 6u; ++n) {
        tree_beta[n] = 0.2f + 0.1f * static_cast<float>(n);
        for (uint32_t d = 0; d < D; ++d) {
            tree_k[n * D + d] = 0.25f * std::sin(static_cast<float>(n * 7u + d));
            tree_v[n * D + d] = 0.50f * std::cos(static_cast<float>(n * 5u + d));
            tree_g[n * D + d] = -0.1f * static_cast<float>((d % 5u) + 1u);
            tree_qkv[(n * 3u + 0u) * D + d] = bf16_t::from_float(static_cast<float>(n * 10u + 1u));
            tree_qkv[(n * 3u + 1u) * D + d] = bf16_t::from_float(static_cast<float>(n * 10u + 2u));
            tree_qkv[(n * 3u + 2u) * D + d] = bf16_t::from_float(static_cast<float>(n * 10u + 3u));
        }
    }

    /* Method 1: Materialize all 6 tree branches and pick leaf 5 */
    std::vector<std::vector<float>> branch_states(6, std::vector<float>(D * D));
    for (uint32_t n = 0; n < 6u; ++n) {
        const float* src_s = (parents[n] < 0)
                                 ? ssm_direct_oracle.data()
                                 : branch_states[static_cast<size_t>(parents[n])].data();
        kda_apply_rank1_step_f32(
            src_s,
            branch_states[n].data(),
            tree_k.data() + n * D,
            tree_v.data() + n * D,
            tree_g.data() + n * D,
            tree_beta[n],
            D);
    }

    /* Method 2: In-place Delta-Log Replay of ONLY accepted path [0, 2, 4, 5] */
    KdaDeltaLogSlotManager::replay_accepted_path_single_head(
        ssm_delta_replay.data(),
        conv_replay.data(),
        D,
        3u,
        path,
        tau,
        tree_k.data(),
        tree_v.data(),
        tree_g.data(),
        tree_beta.data(),
        tree_qkv.data());

    /* Must match 0-ULP bit-for-bit! */
    S16_CHECK(ssm_delta_replay == branch_states[5]);
    /* Rolling 3-token conv history must hold the last 3 accepted nodes: [2, 4, 5] */
    S16_CHECK(conv_replay[(0u * 3u + 0u) * D].to_float() == 21.0f); /* node 2 q */
    S16_CHECK(conv_replay[(0u * 3u + 1u) * D].to_float() == 41.0f); /* node 4 q */
    S16_CHECK(conv_replay[(0u * 3u + 2u) * D].to_float() == 51.0f); /* node 5 q */

    /* Test OwnerCacheVmmPool COW + KdaSnapshotPool + HybridRadixPrefixCache co-snapshotting */
    OwnerCacheVmmPool kv_pool;
    kv_pool.init(kv_geom, 1024u); /* 16 pages */
    KdaSnapshotPool kda_snaps;
    S16_CHECK(KdaSnapshotPool::gpu_capacity(4u) == 16u);
    S16_CHECK(KdaSnapshotPool::gpu_capacity(48u) == 48u);
    S16_CHECK(KdaSnapshotPool::gpu_capacity(4096u) == 64u);
    S16_CHECK(64u * kda_geom.radix_snapshot_bytes_f32() == 1797488640ULL); // 1.674 GiB
    kda_snaps.init(16u, true);

    const uint32_t p0 = kv_pool.alloc_page();
    const uint32_t p1 = kv_pool.alloc_page();
    S16_CHECK(p0 == 0u && p1 == 1u); /* LowestFreeBitmap deterministic order */
    const uint32_t s_kda = kda_snaps.alloc_snapshot();
    S16_CHECK(s_kda == 0u);

    HybridRadixPrefixCache radix;
    radix.init(&kv_pool, &kda_snaps, 77ULL);

    std::vector<int32_t> prompt(140);
    for (size_t i = 0; i < prompt.size(); ++i) prompt[i] = static_cast<int32_t>(i + 10);
    const uint32_t pages[2] = {p0, p1};

    /* Insert 2-block (128-token) checkpoint with KDA snapshot at token 128 */
    S16_CHECK(radix.insert_checkpoint(0xABCDULL, prompt.data(), 2u, pages, s_kda));
    S16_CHECK(kv_pool.ref_count(p0) == 2u && kv_pool.ref_count(p1) == 2u);

    /* Release active slot's handles so only Radix cache holds COW refs */
    S16_CHECK(kv_pool.release_page(p0));
    S16_CHECK(kv_pool.release_page(p1));
    S16_CHECK(kda_snaps.release(s_kda));
    S16_CHECK(kv_pool.used_pages() == 2u && kda_snaps.used_snapshots() == 1u);

    /* 140-token query matches 128 tokens + KDA snapshot 0 (leaving 12 suffix tokens) */
    const auto hit = radix.match_longest_valid_prefix(0xABCDULL, prompt.data(), 140u);
    S16_CHECK(hit.matched_tokens == 128u);
    S16_CHECK(hit.kda_snapshot_id == s_kda);
    S16_CHECK(hit.mla_page_ids.size() == 2u && hit.mla_page_ids[0] == p0 && hit.mla_page_ids[1] == p1);

    /* Exact 128-token query must NOT match 128 tokens (must leave >=1 suffix token; block 1 has no KDA snap -> 0) */
    const auto hit_exact128 = radix.match_longest_valid_prefix(0xABCDULL, prompt.data(), 128u);
    S16_CHECK(hit_exact128.matched_tokens == 0u);

    /* Different cache_salt_hash must isolate completely */
    const auto miss_salt = radix.match_longest_valid_prefix(0x1234ULL, prompt.data(), 140u);
    S16_CHECK(miss_salt.matched_tokens == 0u);

    /* Evicting 2 LRU leaves must release BOTH OwnerCache pages and the KDA snapshot with 0 leaks! */
    S16_CHECK(radix.evict_lru_leaves(2u) == 2u);
    S16_CHECK(kv_pool.used_pages() == 0u);
    S16_CHECK(kda_snaps.used_snapshots() == 0u);

    // Partial siblings of the same full-page edge must match only the
    // bytes they own. Include a terminal on page zero and an exact-length
    // query which must fall back one checkpoint to emit logits.
    const uint32_t shared[] = {kv_pool.alloc_page(), kv_pool.alloc_page()};
    for (uint32_t len : {17u, 64u, 71u, 92u, 128u}) {
        const auto id = kda_snaps.alloc_snapshot();
        std::vector<int32_t> exact(prompt.begin(), prompt.begin() + len);
        S16_CHECK(radix.insert_exact_checkpoint(7u, exact.data(), len, shared, id));
        S16_CHECK(kda_snaps.release(id));
    }
    S16_CHECK(kv_pool.ref_count(shared[0]) == 3u && kv_pool.ref_count(shared[1]) == 4u);
    for (uint32_t pid : shared) S16_CHECK(kv_pool.release_page(pid));
    auto lookup = [&](uint32_t n) { return radix.match_longest_valid_prefix(7u, prompt.data(), n); };
    S16_CHECK(!lookup(17u).matched_tokens && lookup(18u).matched_tokens == 17u);
    S16_CHECK(lookup(71u).matched_tokens == 64u && lookup(72u).matched_tokens == 71u);
    S16_CHECK(lookup(92u).matched_tokens == 71u && lookup(128u).matched_tokens == 92u);
    S16_CHECK(lookup(129u).matched_tokens == 128u);
    prompt[91] ^= 1;
    const auto partial = lookup(140u);
    S16_CHECK(partial.matched_tokens == 71u && partial.mla_page_ids.size() == 2u &&
              partial.mla_page_ids.back() == shared[1] && partial.kda_snapshot_id == 2u);
    S16_CHECK(!radix.match_longest_valid_prefix(8u, prompt.data(), 140u).matched_tokens);
    S16_CHECK(radix.evict_lru_leaves(16u) == 5u);
    S16_CHECK(!kv_pool.used_pages() && !kda_snaps.used_snapshots());

    // A partial sibling sharing the slot's tail page is still a disposable
    // leaf. The full-page tip is the last resort when no internal IDs remain.
    kda_snaps.init(3u, false);
    const std::vector<uint32_t> slot_pages{kv_pool.alloc_page(), kv_pool.alloc_page()};
    for (uint32_t len : {64u, 128u, 92u}) {
        const auto id = radix.alloc_snapshot_for_slot(slot_pages);
        S16_CHECK(radix.insert_exact_checkpoint(7u, prompt.data(), len, slot_pages.data(), id));
        S16_CHECK(kda_snaps.release(id));
    }
    for (uint32_t id : {2u, 0u, 1u}) S16_CHECK(radix.alloc_snapshot_for_slot(slot_pages) == id);
    for (uint32_t id = 0; id < 3u; ++id) S16_CHECK(kda_snaps.release(id));
    for (auto pid : slot_pages) S16_CHECK(kv_pool.release_page(pid));
    S16_CHECK(radix.evict_lru_leaves(2u) == 1u);
    S16_CHECK(!kv_pool.used_pages() && !kda_snaps.used_snapshots());
}

void test_long_session_radix_snapshot_retention() {
    using namespace s16;
    constexpr uint32_t grid = kRadixCheckpointTokens;
    constexpr uint32_t length = 1024u * 1024u;
    OwnerCacheVmmPool kv;
    kv.init(OwnerCacheGeometry::from_config(S16ModelConfig::kimi_k31_pro()), 1049600u);
    S16_CHECK(kv.max_pages() == 16400u && KdaSnapshotPool::gpu_capacity(16400u) == 64u);
    KdaSnapshotPool snaps;
    snaps.init(KdaSnapshotPool::gpu_capacity(kv.max_pages()), false);
    HybridRadixPrefixCache radix;
    radix.init(&kv, &snaps);
    std::vector<int32_t> tokens(length + 1u, 42);
    std::vector<uint32_t> pages;
    std::array<uint32_t, length / grid + 1u> grid_ids{};
    auto match = [&](uint32_t len) {
        return radix.match_longest_valid_prefix(7u, tokens.data(), len);
    };
    auto checkpoint = [&](uint32_t len) {
        while (pages.size() * kKvPageTokens < len) {
            pages.push_back(kv.alloc_page());
            S16_CHECK(pages.back() != kInvalidPageId);
        }
        const auto id = radix.alloc_snapshot_for_slot(pages);
        S16_CHECK(id < 64u);
        S16_CHECK(radix.insert_exact_checkpoint(7u, tokens.data(), len, pages.data(), id));
        S16_CHECK(snaps.release(id));
        const auto tip = match(len + 1u);
        S16_CHECK(tip.matched_tokens == len && tip.kda_snapshot_id == id);
        return id;
    };
    auto check_grid = [&](uint32_t end, uint32_t stride) {
        S16_CHECK(!snaps.free_snapshots());
        for (uint32_t pos = stride; pos <= end; pos += stride) {
            const auto hit = match(pos + 1u);
            S16_CHECK(hit.matched_tokens == pos && hit.kda_snapshot_id == grid_ids[pos / grid]);
        }
    };

    // Alternate off-grid turn tips and 8K checkpoints through 512K. At the
    // boundary the final grid point is itself the exact turn tip.
    for (uint32_t pos = grid; pos <= length / 2u; pos += grid) {
        checkpoint(pos - grid / 2u);
        grid_ids[pos / grid] = checkpoint(pos);
    }
    check_grid(length / 2u, grid);

    // Keep inserting 8K checkpoints through 1M. Even the earliest 16K
    // anchor must survive when the previous 1016K tip is superseded.
    for (uint32_t pos = length / 2u + grid; pos <= length; pos += grid)
        grid_ids[pos / grid] = checkpoint(pos);
    check_grid(length, 2u * grid);

    // Reclaim the last 32K of cached pages, then fork at 992K. Two exact
    // partial-page turns fit alongside the remaining 62 grid checkpoints.
    // A third branch must displace the oldest tip without eroding the grid.
    constexpr uint32_t fork = length - 4u * grid;
    constexpr uint32_t trim = (length - fork) / kKvPageTokens;
    S16_CHECK(radix.evict_lru_leaves(trim) == trim && snaps.free_snapshots() == 2u);
    const auto main_pages = pages;
    pages.resize(fork / kKvPageTokens);
    for (uint32_t tail : {13u, 31u, 47u}) {
        tokens[fork] = static_cast<int32_t>(tail);
        checkpoint(fork + tail);
        S16_CHECK(kv.release_page(pages.back()));
        pages.pop_back();
    }
    check_grid(fork, 2u * grid);
    for (uint32_t tail : {13u, 31u, 47u}) {
        tokens[fork] = static_cast<int32_t>(tail);
        S16_CHECK(match(length).matched_tokens == (tail == 13u ? fork : fork + tail));
    }
    tokens[fork] = 42;
    pages = main_pages;
    for (uint32_t pos = fork + 2u * grid; pos <= length; pos += 2u * grid)
        grid_ids[pos / grid] = checkpoint(pos);
    check_grid(length, 2u * grid);

    // Pending packed-prefill reservations force the next two dyadic tiers.
    // Verify deterministic ID reuse within each tier on every rank.
    std::vector<uint32_t> pending;
    for (uint32_t stride : {2u * grid, 4u * grid}) {
        for (uint32_t pos = stride; pos < length; pos += 2u * stride) {
            const auto id = radix.alloc_snapshot_for_slot(pages);
            S16_CHECK(id == grid_ids[pos / grid]);
            pending.push_back(id);
        }
        check_grid(length, 2u * stride);
    }
    // Refresh through 896K. The stale 960K snapshot yields before a more
    // recent 64K checkpoint, while the full-page turn tip remains protected.
    S16_CHECK(match(896u * 1024u + 1u).matched_tokens == 896u * 1024u);
    const auto stale = radix.alloc_snapshot_for_slot(pages);
    S16_CHECK(stale == grid_ids[960u * 1024u / grid]);
    S16_CHECK(snaps.release(stale));
    S16_CHECK(match(length + 1u).matched_tokens == length);
    S16_CHECK(radix.live_cached_blocks() == pages.size());

    for (auto id : pending) S16_CHECK(snaps.release(id));
    for (auto pid : pages) S16_CHECK(kv.release_page(pid));
    S16_CHECK(radix.evict_lru_leaves(UINT32_MAX) == pages.size());
    S16_CHECK(!kv.used_pages() && !snaps.used_snapshots());
}

} // namespace

int main() {
    std::printf("=== spark16-fast Phase 2A Frozen Headers & ABI Verification ===\n");
    S16_RUN_TEST(test_abi_and_wire_struct_layouts);
    S16_RUN_TEST(test_bf16_fp8_ue8m0_mxfp4_types);
    S16_RUN_TEST(test_hybrid_scales_inline_w2_and_sfatom);
    S16_RUN_TEST(test_kimi_k31_pro_and_test_configs);
    S16_RUN_TEST(test_k2k8_topology_and_rdma_schedules);
    S16_RUN_TEST(test_cluster_thermal_pacing);
    S16_RUN_TEST(test_owner_cache_delta_log_kda_and_radix);
    S16_RUN_TEST(test_long_session_radix_snapshot_retention);
    std::printf("=== ALL %d TEST SUITES PASSED 100%% ===\n", g_tests_run);
    return 0;
}
