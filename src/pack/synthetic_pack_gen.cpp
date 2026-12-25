#include "s16_pack_loader.hpp"

#include <algorithm>
#include <cmath>
#include <cstddef>
#include <cstdint>
#include <cstdio>
#include <cstring>
#include <string>
#include <sys/stat.h>
#include <vector>

namespace s16::pack {

/* ============================================================================
 * 1. Deterministic Coordinate-Addressable Synthetic Master Tensor Generator
 *    (Guarantees 100% mathematical equivalence between 1-rank unsharded packs
 *     and 16-rank TP/EP-sharded packs generated independently per rank!)
 * ============================================================================ */

namespace {

inline uint64_t splitmix64_coord(uint64_t seed, uint64_t tag, uint32_t row, uint32_t col) noexcept {
    uint64_t x = seed ^ (tag * 0x9E3779B97F4A7C15ULL);
    x ^= (static_cast<uint64_t>(row) << 32u) | static_cast<uint64_t>(col);
    x += 0x9E3779B97F4A7C15ULL;
    x = (x ^ (x >> 30u)) * 0xBF58476D1CE4E5B9ULL;
    x = (x ^ (x >> 27u)) * 0x94D049BB133111EBULL;
    return x ^ (x >> 31u);
}

inline float coord_normal_approx(
    uint64_t seed,
    uint64_t tag,
    uint32_t row,
    uint32_t col,
    float scale) noexcept
{
    const uint64_t u = splitmix64_coord(seed, tag, row, col);
    /* Centered symmetric [-1, +1] Irwin-Hall 3-uniform sum for smooth non-saturating spectra */
    const float u0 = static_cast<float>(u & 0xFFFFu) * (1.0f / 65535.0f) - 0.5f;
    const float u1 = static_cast<float>((u >> 16u) & 0xFFFFu) * (1.0f / 65535.0f) - 0.5f;
    const float u2 = static_cast<float>((u >> 32u) & 0xFFFFu) * (1.0f / 65535.0f) - 0.5f;
    return (u0 + u1 + u2) * (2.0f * scale);
}

inline bf16_t coord_bf16(
    uint64_t seed,
    uint64_t tag,
    uint32_t global_row,
    uint32_t global_col,
    float scale) noexcept
{
    return bf16_t::from_float(coord_normal_approx(seed, tag, global_row, global_col, scale));
}

void gen_bf16_2d_slice(
    uint64_t seed,
    uint64_t tag,
    uint32_t row_off,
    uint32_t rows,
    uint32_t col_off,
    uint32_t cols,
    float scale,
    std::vector<bf16_t>& out)
{
    out.resize(static_cast<size_t>(rows) * cols);
    for (uint32_t r = 0u; r < rows; ++r) {
        bf16_t* dst = out.data() + static_cast<size_t>(r) * cols;
        for (uint32_t c = 0u; c < cols; ++c) {
            dst[c] = coord_bf16(seed, tag, row_off + r, col_off + c, scale);
        }
    }
}

void gen_norm_1d_bf16(
    uint64_t seed,
    uint64_t tag,
    uint32_t len,
    float base_val,
    float jitter,
    std::vector<bf16_t>& out)
{
    out.resize(len);
    for (uint32_t i = 0u; i < len; ++i) {
        out[i] = bf16_t::from_float(base_val + coord_normal_approx(seed, tag, 0u, i, jitter));
    }
}

void gen_mxfp4_2d_slice(
    uint64_t seed,
    uint64_t tag,
    uint32_t row_off,
    uint32_t rows,
    uint32_t col_off, /* MUST be multiple of 32! */
    uint32_t cols,    /* MUST be multiple of 32! */
    float base_scale,
    std::vector<mxfp4_e2m1x2_t>& out_packed,
    std::vector<ue8m0_t>& out_scales)
{
    const uint32_t k_pk  = cols / 2u;
    const uint32_t k_blk = cols / 32u;
    out_packed.resize(static_cast<size_t>(rows) * k_pk);
    out_scales.resize(static_cast<size_t>(rows) * k_blk);

    float blk_vals[32]{};
    for (uint32_t r = 0u; r < rows; ++r) {
        const uint32_t gr = row_off + r;
        /* Keep within-row UE8M0 exponent span <= 1..2 powers of two (realistic neural row scales!) */
        const float row_mag = base_scale * (1.0f + 0.25f * std::fabs(coord_normal_approx(seed, tag ^ 0x77ULL, gr, 0u, 1.0f)));
        for (uint32_t kb = 0u; kb < k_blk; ++kb) {
            const uint32_t gc0  = col_off + kb * 32u;
            const uint32_t g_kb = (col_off / 32u) + kb;
            for (uint32_t i = 0u; i < 32u; ++i) {
                blk_vals[i] = coord_normal_approx(seed, tag, gr, gc0 + i, row_mag);
            }
            /* Force deterministic non-zero anchor using global block index g_kb so column-sharded
             * slices (e.g. EP=8 x MoE-TP=2 w2) match the unsharded master 0-ULP! */
            blk_vals[0] = ((gr + g_kb) & 1u) ? (row_mag * 0.85f) : (-row_mag * 0.95f);
            quantize_mxfp4_block32(
                blk_vals,
                out_packed.data() + static_cast<size_t>(r) * k_pk + kb * 16u,
                out_scales[static_cast<size_t>(r) * k_blk + kb]);
        }
    }
}

bool emit_mxfp4_scale_tensor(
    PackWriter& writer,
    std::string_view name,
    int32_t layer_idx,
    int32_t expert_idx,
    uint64_t local_rows,
    uint64_t local_k_blocks,
    uint64_t global_rows,
    uint64_t global_k_blocks,
    uint32_t base_flags,
    const std::vector<ue8m0_t>& row_major_scales,
    bool swizzle_sfatom,
    bool hybrid_scales,
    bool try_inline_w2)
{
    uint32_t flags    = base_flags;
    uint64_t aux_meta = 0ULL;

    /* Check if every row fits in a 32-bit InlineW2ScaleDesc */
    if (try_inline_w2 && !swizzle_sfatom && !hybrid_scales &&
        local_k_blocks <= InlineW2ScaleDesc::kMaxBlocks1Bit) {
        std::vector<uint32_t> inline_words(static_cast<size_t>(local_rows));
        bool all_ok = true;
        for (size_t r = 0u; r < static_cast<size_t>(local_rows); ++r) {
            InlineW2ScaleDesc d{};
            if (!InlineW2ScaleDesc::try_pack(
                    row_major_scales.data() + r * static_cast<size_t>(local_k_blocks),
                    static_cast<uint32_t>(local_k_blocks),
                    d)) {
                all_ok = false;
                break;
            }
            inline_words[r] = d.word;
        }
        if (all_ok) {
            flags |= S16_TENSOR_FLAG_INLINE_W2_DESC;
            aux_meta = inline_words[0];
            const uint64_t shp[4]  = {local_rows, 1ULL, 0ULL, 0ULL};
            const uint64_t gshp[2] = {global_rows, global_k_blocks};
            return writer.add_tensor(
                name, S16_DTYPE_I32, S16_SEC_MOE_ROUTED_MXFP4,
                layer_idx, expert_idx, 2u, shp, gshp, flags,
                inline_words.data(), inline_words.size() * sizeof(uint32_t), aux_meta);
        }
    }

    const size_t rows = static_cast<size_t>(local_rows);
    const size_t cols = static_cast<size_t>(local_k_blocks);
    std::vector<ue8m0_t> work;
    size_t enc_rows = rows;
    size_t enc_cols = cols;

    if (swizzle_sfatom) {
        flags |= S16_TENSOR_FLAG_SFATOM_32X4;
        enc_rows = SfAtom32x4::padded_rows(rows);
        enc_cols = SfAtom32x4::padded_k_blocks(cols);
        work.resize(enc_rows * enc_cols);
        SfAtom32x4::swizzle_scales(row_major_scales.data(), rows, cols, work.data());
    }

    const ue8m0_t* src_ptr = swizzle_sfatom ? work.data() : row_major_scales.data();
    const uint64_t shp[4]  = {local_rows, local_k_blocks, 0ULL, 0ULL};
    const uint64_t gshp[2] = {global_rows, global_k_blocks};

    if (hybrid_scales) {
        std::vector<uint8_t> stream;
        stream.reserve(enc_rows * ((enc_cols / 4u) + 4u));
        for (size_t r = 0u; r < enc_rows; ++r) {
            encode_ue8m0_row_hybrid(src_ptr + r * enc_cols, enc_cols, stream);
        }
        aux_meta = enc_rows * enc_cols;
        return writer.add_tensor(
            name, S16_DTYPE_SCALE_HYBRID, S16_SEC_MOE_ROUTED_MXFP4,
            layer_idx, expert_idx, 2u, shp, gshp, flags,
            stream.data(), stream.size(), aux_meta);
    }

    const s16_dtype_t dt = swizzle_sfatom ? S16_DTYPE_UE8M0_SFATOM : S16_DTYPE_UE8M0;
    return writer.add_tensor(
        name, dt, S16_SEC_MOE_ROUTED_MXFP4,
        layer_idx, expert_idx, 2u, shp, gshp, flags,
        src_ptr, enc_rows * enc_cols * sizeof(ue8m0_t), aux_meta);
}

void compute_master_synthetic_checkpoint_sha256(
    const S16ModelConfig& cfg,
    uint64_t seed,
    bool include_dspark,
    bool include_vision,
    uint8_t out_sha[32]) noexcept
{
    Sha256 h;
    h.update(cfg.config_name, sizeof(cfg.config_name));
    h.update(&cfg.vocab_size, sizeof(cfg.vocab_size));
    h.update(&cfg.hidden_size, sizeof(cfg.hidden_size));
    h.update(&cfg.num_hidden_layers, sizeof(cfg.num_hidden_layers));
    h.update(&cfg.num_experts, sizeof(cfg.num_experts));
    h.update(&seed, sizeof(seed));
    const uint8_t flags[2] = {
        static_cast<uint8_t>(include_dspark ? 1u : 0u),
        static_cast<uint8_t>(include_vision ? 1u : 0u)
    };
    h.update(flags, sizeof(flags));
    h.finish(out_sha);
}

} // namespace

bool build_synthetic_rank_pack_bytes(
    const S16ModelConfig& cfg,
    uint32_t rank,
    const SyntheticPackOptions& opts,
    std::vector<uint8_t>& out_pack_bytes,
    std::string* out_err)
{
    const uint32_t W   = opts.world_size;
    const uint32_t EP  = opts.ep_size;
    const uint32_t MTP = opts.moe_tp_size;

    if (W == 0u || rank >= W || EP == 0u || MTP == 0u || (EP * MTP) != W) {
        if (out_err) *out_err = "Invalid world_size / (ep_size * moe_tp_size) in SyntheticPackOptions";
        return false;
    }
    if (!cfg.validate(W)) {
        if (out_err) *out_err = "S16ModelConfig failed validate(world_size)";
        return false;
    }
    if ((cfg.num_experts % EP) != 0u || (cfg.moe_intermediate_size % (MTP * 32u)) != 0u) {
        if (out_err) *out_err = "MoE experts/intermediate not divisible by ep_size / (moe_tp_size * 32)";
        return false;
    }

    const uint32_t ep_rank     = rank / MTP;
    const uint32_t moe_tp_rank = rank % MTP;

    uint32_t pack_flags = 0u;
    if (opts.swizzle_sfatom) pack_flags |= S16_PACK_FLAG_SFATOM_SWIZZLED;
    if (opts.stack_w13)      pack_flags |= S16_PACK_FLAG_W13_STACKED;
    if (opts.hybrid_scales)  pack_flags |= S16_PACK_FLAG_HYBRID_SCALES;
    if (opts.include_dspark && cfg.has_dspark) pack_flags |= S16_PACK_FLAG_HAS_DSPARK;
    if (opts.include_vision && cfg.has_vision) pack_flags |= S16_PACK_FLAG_HAS_VISION;
    if (W == 16u) pack_flags |= S16_PACK_FLAG_OWNER_CACHE_8;

    PackWriter writer;
    writer.reset(
        W, rank, EP, ep_rank, MTP, moe_tp_rank,
        cfg.num_hidden_layers, cfg.hidden_size, cfg.num_experts, pack_flags);

    uint8_t ckpt_sha[32]{};
    compute_master_synthetic_checkpoint_sha256(
        cfg, opts.seed,
        opts.include_dspark && (cfg.has_dspark != 0u),
        opts.include_vision && (cfg.has_vision != 0u),
        ckpt_sha);
    writer.set_checkpoint_sha256(ckpt_sha);

    const uint32_t H     = cfg.hidden_size;
    const uint32_t V     = cfg.vocab_size;
    const uint32_t V_loc = V / W;
    const float sc_h     = 0.35f / std::sqrt(static_cast<float>(H));

    auto add_bf16_2d = [&](std::string_view nm, s16_section_t sec, int32_t l,
                           uint64_t r_loc, uint64_t c_loc, uint64_t r_glob, uint64_t c_glob,
                           uint32_t flg, const std::vector<bf16_t>& vec) {
        const uint64_t shp[4]  = {r_loc, c_loc, 0ULL, 0ULL};
        const uint64_t gshp[2] = {r_glob, c_glob};
        return writer.add_tensor(
            nm, S16_DTYPE_BF16, sec, l, -1, 2u, shp, gshp,
            (W == 1u) ? S16_TENSOR_FLAG_REPLICATED : flg,
            vec.data(), vec.size() * sizeof(bf16_t));
    };
    auto add_bf16_1d = [&](std::string_view nm, s16_section_t sec, int32_t l,
                           uint64_t len, const std::vector<bf16_t>& vec) {
        const uint64_t shp[4]  = {len, 0ULL, 0ULL, 0ULL};
        const uint64_t gshp[2] = {len, 1ULL};
        return writer.add_tensor(
            nm, S16_DTYPE_BF16, sec, l, -1, 1u, shp, gshp,
            S16_TENSOR_FLAG_REPLICATED,
            vec.data(), vec.size() * sizeof(bf16_t));
    };
    auto add_f32_1d = [&](std::string_view nm, s16_section_t sec, int32_t l,
                          uint64_t len_loc, uint64_t len_glob, uint32_t flg,
                          const std::vector<float>& vec) {
        const uint64_t shp[4]  = {len_loc, 0ULL, 0ULL, 0ULL};
        const uint64_t gshp[2] = {len_glob, 1ULL};
        return writer.add_tensor(
            nm, S16_DTYPE_F32, sec, l, -1, 1u, shp, gshp,
            (W == 1u) ? S16_TENSOR_FLAG_REPLICATED : flg,
            vec.data(), vec.size() * sizeof(float));
    };

    /* 1. Global Embed, Output AttnResidual, Final Norm & LM Head */
    std::vector<bf16_t> buf_bf16;
    gen_bf16_2d_slice(opts.seed, 0x1001ULL, rank * V_loc, V_loc, 0u, H, 0.20f, buf_bf16);
    if (!add_bf16_2d(k31_tensor_name(S16_PAT_EMBED_TOKENS), S16_SEC_EMBED, -1,
                     V_loc, H, V, H, S16_TENSOR_FLAG_TP_ROW_SHARD, buf_bf16)) return false;

    gen_norm_1d_bf16(opts.seed, 0x1002ULL, H, 1.0f, 0.05f, buf_bf16);
    if (!add_bf16_1d(k31_tensor_name(S16_PAT_OUTPUT_ATTN_RES_NORM), S16_SEC_NORM_ATTNRES, -1, H, buf_bf16)) return false;

    gen_bf16_2d_slice(opts.seed, 0x1003ULL, 0u, 1u, 0u, H, sc_h, buf_bf16);
    if (!add_bf16_2d(k31_tensor_name(S16_PAT_OUTPUT_ATTN_RES_PROJ), S16_SEC_NORM_ATTNRES, -1,
                     1u, H, 1u, H, S16_TENSOR_FLAG_REPLICATED, buf_bf16)) return false;

    gen_norm_1d_bf16(opts.seed, 0x1004ULL, H, 1.0f, 0.05f, buf_bf16);
    if (!add_bf16_1d(k31_tensor_name(S16_PAT_FINAL_NORM), S16_SEC_NORM_ATTNRES, -1, H, buf_bf16)) return false;

    gen_bf16_2d_slice(opts.seed, 0x1005ULL, rank * V_loc, V_loc, 0u, H, sc_h, buf_bf16);
    if (!add_bf16_2d(k31_tensor_name(S16_PAT_LM_HEAD), S16_SEC_LM_HEAD, -1,
                     V_loc, H, V, H, S16_TENSOR_FLAG_TP_ROW_SHARD, buf_bf16)) return false;

    /* 2. Per-Layer Decoder Weights (L = 0 .. num_hidden_layers - 1) */
    for (uint32_t l = 0u; l < cfg.num_hidden_layers; ++l) {
        const int32_t li    = static_cast<int32_t>(l);
        const uint64_t ltag = 0x20000ULL + static_cast<uint64_t>(l) * 256ULL;

        gen_norm_1d_bf16(opts.seed, ltag + 1u, H, 1.0f, 0.05f, buf_bf16);
        if (!add_bf16_1d(k31_tensor_name(S16_PAT_LAYER_INPUT_LAYERNORM, li), S16_SEC_NORM_ATTNRES, li, H, buf_bf16)) return false;
        gen_norm_1d_bf16(opts.seed, ltag + 2u, H, 1.0f, 0.05f, buf_bf16);
        if (!add_bf16_1d(k31_tensor_name(S16_PAT_LAYER_POST_ATTN_LAYERNORM, li), S16_SEC_NORM_ATTNRES, li, H, buf_bf16)) return false;
        gen_norm_1d_bf16(opts.seed, ltag + 3u, H, 1.0f, 0.05f, buf_bf16);
        if (!add_bf16_1d(k31_tensor_name(S16_PAT_LAYER_SELF_ATTN_RES_NORM, li), S16_SEC_NORM_ATTNRES, li, H, buf_bf16)) return false;
        gen_bf16_2d_slice(opts.seed, ltag + 4u, 0u, 1u, 0u, H, sc_h, buf_bf16);
        if (!add_bf16_2d(k31_tensor_name(S16_PAT_LAYER_SELF_ATTN_RES_PROJ, li), S16_SEC_NORM_ATTNRES, li,
                         1u, H, 1u, H, S16_TENSOR_FLAG_REPLICATED, buf_bf16)) return false;
        gen_norm_1d_bf16(opts.seed, ltag + 5u, H, 1.0f, 0.05f, buf_bf16);
        if (!add_bf16_1d(k31_tensor_name(S16_PAT_LAYER_MLP_RES_NORM, li), S16_SEC_NORM_ATTNRES, li, H, buf_bf16)) return false;
        gen_bf16_2d_slice(opts.seed, ltag + 6u, 0u, 1u, 0u, H, sc_h, buf_bf16);
        if (!add_bf16_2d(k31_tensor_name(S16_PAT_LAYER_MLP_RES_PROJ, li), S16_SEC_NORM_ATTNRES, li,
                         1u, H, 1u, H, S16_TENSOR_FLAG_REPLICATED, buf_bf16)) return false;

        if (cfg.is_kda_layer(l)) {
            const uint32_t Nh_loc = cfg.kda_num_heads / W;
            const uint32_t D      = cfg.kda_head_dim;
            const uint32_t P      = cfg.kda_proj_dim();
            const uint32_t P_loc  = Nh_loc * D;
            const uint32_t Rf     = cfg.kda_forget_rank;
            const uint32_t Rf_loc = Rf / W;

            gen_bf16_2d_slice(opts.seed, ltag + 10u, rank * P_loc, P_loc, 0u, H, sc_h, buf_bf16);
            if (!add_bf16_2d(k31_tensor_name(S16_PAT_KDA_Q_PROJ, li), S16_SEC_ATTN_KDA, li, P_loc, H, P, H, S16_TENSOR_FLAG_TP_ROW_SHARD, buf_bf16)) return false;
            gen_bf16_2d_slice(opts.seed, ltag + 11u, rank * P_loc, P_loc, 0u, H, sc_h, buf_bf16);
            if (!add_bf16_2d(k31_tensor_name(S16_PAT_KDA_K_PROJ, li), S16_SEC_ATTN_KDA, li, P_loc, H, P, H, S16_TENSOR_FLAG_TP_ROW_SHARD, buf_bf16)) return false;
            gen_bf16_2d_slice(opts.seed, ltag + 12u, rank * P_loc, P_loc, 0u, H, sc_h, buf_bf16);
            if (!add_bf16_2d(k31_tensor_name(S16_PAT_KDA_V_PROJ, li), S16_SEC_ATTN_KDA, li, P_loc, H, P, H, S16_TENSOR_FLAG_TP_ROW_SHARD, buf_bf16)) return false;
            gen_bf16_2d_slice(opts.seed, ltag + 13u, rank * P_loc, P_loc, 0u, H, sc_h, buf_bf16);
            if (!add_bf16_2d(k31_tensor_name(S16_PAT_ATTN_G_PROJ, li), S16_SEC_ATTN_KDA, li, P_loc, H, P, H, S16_TENSOR_FLAG_TP_ROW_SHARD, buf_bf16)) return false;

            const float sc_o = 0.35f / std::sqrt(static_cast<float>(P));
            gen_bf16_2d_slice(opts.seed, ltag + 14u, 0u, H, rank * P_loc, P_loc, sc_o, buf_bf16);
            if (!add_bf16_2d(k31_tensor_name(S16_PAT_ATTN_O_PROJ, li), S16_SEC_ATTN_KDA, li, H, P_loc, H, P, S16_TENSOR_FLAG_TP_COL_SHARD, buf_bf16)) return false;

            /* FP32 short conv1d [P_loc, 1, 4] */
            const s16_k31_tensor_pattern_t conv_pats[3] = {S16_PAT_KDA_Q_CONV1D, S16_PAT_KDA_K_CONV1D, S16_PAT_KDA_V_CONV1D};
            for (uint32_t ci = 0u; ci < 3u; ++ci) {
                std::vector<float> conv_w(static_cast<size_t>(P_loc) * 4u);
                for (uint32_t r = 0u; r < P_loc; ++r) {
                    const uint32_t gr = rank * P_loc + r;
                    for (uint32_t k = 0u; k < 4u; ++k) {
                        const float base = (k == 3u) ? 0.65f : 0.12f;
                        conv_w[r * 4u + k] = base + coord_normal_approx(opts.seed, ltag + 15u + ci, gr, k, 0.08f);
                    }
                }
                const uint64_t c_shp[4]  = {P_loc, 1ULL, 4ULL, 0ULL};
                const uint64_t c_gshp[2] = {P, 4ULL};
                if (!writer.add_tensor(
                        k31_tensor_name(conv_pats[ci], li), S16_DTYPE_F32, S16_SEC_ATTN_KDA,
                        li, -1, 3u, c_shp, c_gshp,
                        (W == 1u) ? S16_TENSOR_FLAG_REPLICATED : S16_TENSOR_FLAG_TP_ROW_SHARD,
                        conv_w.data(), conv_w.size() * sizeof(float))) {
                    return false;
                }
            }

            gen_bf16_2d_slice(opts.seed, ltag + 18u, rank * Rf_loc, Rf_loc, 0u, H, sc_h, buf_bf16);
            if (!add_bf16_2d(k31_tensor_name(S16_PAT_KDA_F_A_PROJ, li), S16_SEC_ATTN_KDA, li, Rf_loc, H, Rf, H, S16_TENSOR_FLAG_TP_ROW_SHARD, buf_bf16)) return false;

            const float sc_rf = 0.35f / std::sqrt(static_cast<float>(Rf));
            gen_bf16_2d_slice(opts.seed, ltag + 19u, rank * P_loc, P_loc, 0u, Rf, sc_rf, buf_bf16);
            if (!add_bf16_2d(k31_tensor_name(S16_PAT_KDA_F_B_PROJ, li), S16_SEC_ATTN_KDA, li, P_loc, Rf, P, Rf, S16_TENSOR_FLAG_TP_ROW_SHARD, buf_bf16)) return false;

            gen_bf16_2d_slice(opts.seed, ltag + 20u, rank * Nh_loc, Nh_loc, 0u, H, sc_h, buf_bf16);
            if (!add_bf16_2d(k31_tensor_name(S16_PAT_KDA_B_PROJ, li), S16_SEC_ATTN_KDA, li, Nh_loc, H, cfg.kda_num_heads, H, S16_TENSOR_FLAG_TP_ROW_SHARD, buf_bf16)) return false;

            std::vector<float> alog(Nh_loc), dtb(P_loc);
            for (uint32_t h = 0u; h < Nh_loc; ++h) {
                alog[h] = -1.2f + coord_normal_approx(opts.seed, ltag + 21u, rank * Nh_loc + h, 0u, 0.25f);
            }
            for (uint32_t p = 0u; p < P_loc; ++p) {
                dtb[p] = -0.8f + coord_normal_approx(opts.seed, ltag + 22u, rank * P_loc + p, 0u, 0.20f);
            }
            if (!add_f32_1d(k31_tensor_name(S16_PAT_KDA_A_LOG, li), S16_SEC_ATTN_KDA, li, Nh_loc, cfg.kda_num_heads, S16_TENSOR_FLAG_TP_ROW_SHARD, alog)) return false;
            if (!add_f32_1d(k31_tensor_name(S16_PAT_KDA_DT_BIAS, li), S16_SEC_ATTN_KDA, li, P_loc, P, S16_TENSOR_FLAG_TP_ROW_SHARD, dtb)) return false;

            gen_norm_1d_bf16(opts.seed, ltag + 23u, D, 1.0f, 0.05f, buf_bf16);
            if (!add_bf16_1d(k31_tensor_name(S16_PAT_KDA_O_NORM, li), S16_SEC_ATTN_KDA, li, D, buf_bf16)) return false;
        } else {
            /* Sparse-MLA + Strict-NoPE DSA Indexer */
            const uint32_t Nh     = cfg.mla_num_heads;
            const uint32_t Nh_loc = Nh / W;
            const uint32_t R_q    = cfg.q_lora_rank;
            const uint32_t Rq_loc = R_q / W;
            const uint32_t R_kv   = cfg.kv_lora_rank;
            const uint32_t D_qk   = cfg.mla_qk_head_dim();
            const uint32_t D_kvb  = cfg.qk_nope_head_dim + cfg.v_head_dim;
            const uint32_t KV_a   = cfg.mla_kv_a_dim();
            const uint32_t O_dim  = cfg.mla_o_dim();
            const uint32_t O_loc  = Nh_loc * cfg.v_head_dim;

            gen_bf16_2d_slice(opts.seed, ltag + 30u, rank * Rq_loc, Rq_loc, 0u, H, sc_h, buf_bf16);
            if (!add_bf16_2d(k31_tensor_name(S16_PAT_MLA_Q_A_PROJ, li), S16_SEC_ATTN_MLA, li, Rq_loc, H, R_q, H, S16_TENSOR_FLAG_TP_ROW_SHARD, buf_bf16)) return false;
            gen_norm_1d_bf16(opts.seed, ltag + 31u, R_q, 1.0f, 0.05f, buf_bf16);
            if (!add_bf16_1d(k31_tensor_name(S16_PAT_MLA_Q_A_LAYERNORM, li), S16_SEC_ATTN_MLA, li, R_q, buf_bf16)) return false;

            const float sc_rq = 0.35f / std::sqrt(static_cast<float>(R_q));
            gen_bf16_2d_slice(opts.seed, ltag + 32u, rank * Nh_loc * D_qk, Nh_loc * D_qk, 0u, R_q, sc_rq, buf_bf16);
            if (!add_bf16_2d(k31_tensor_name(S16_PAT_MLA_Q_B_PROJ, li), S16_SEC_ATTN_MLA, li, Nh_loc * D_qk, R_q, Nh * D_qk, R_q, S16_TENSOR_FLAG_TP_ROW_SHARD, buf_bf16)) return false;

            gen_bf16_2d_slice(opts.seed, ltag + 33u, 0u, KV_a, 0u, H, sc_h, buf_bf16);
            if (!add_bf16_2d(k31_tensor_name(S16_PAT_MLA_KV_A_PROJ_WITH_MQA, li), S16_SEC_ATTN_MLA, li, KV_a, H, KV_a, H, S16_TENSOR_FLAG_REPLICATED, buf_bf16)) return false;
            gen_norm_1d_bf16(opts.seed, ltag + 34u, R_kv, 1.0f, 0.05f, buf_bf16);
            if (!add_bf16_1d(k31_tensor_name(S16_PAT_MLA_KV_A_LAYERNORM, li), S16_SEC_ATTN_MLA, li, R_kv, buf_bf16)) return false;

            const float sc_rkv = 0.35f / std::sqrt(static_cast<float>(R_kv));
            gen_bf16_2d_slice(opts.seed, ltag + 35u, rank * Nh_loc * D_kvb, Nh_loc * D_kvb, 0u, R_kv, sc_rkv, buf_bf16);
            if (!add_bf16_2d(k31_tensor_name(S16_PAT_MLA_KV_B_PROJ, li), S16_SEC_ATTN_MLA, li, Nh_loc * D_kvb, R_kv, Nh * D_kvb, R_kv, S16_TENSOR_FLAG_TP_ROW_SHARD, buf_bf16)) return false;

            gen_bf16_2d_slice(opts.seed, ltag + 36u, rank * O_loc, O_loc, 0u, H, sc_h, buf_bf16);
            if (!add_bf16_2d(k31_tensor_name(S16_PAT_ATTN_G_PROJ, li), S16_SEC_ATTN_MLA, li, O_loc, H, O_dim, H, S16_TENSOR_FLAG_TP_ROW_SHARD, buf_bf16)) return false;

            const float sc_omla = 0.35f / std::sqrt(static_cast<float>(O_dim));
            gen_bf16_2d_slice(opts.seed, ltag + 37u, 0u, H, rank * O_loc, O_loc, sc_omla, buf_bf16);
            if (!add_bf16_2d(k31_tensor_name(S16_PAT_ATTN_O_PROJ, li), S16_SEC_ATTN_MLA, li, H, O_loc, H, O_dim, S16_TENSOR_FLAG_TP_COL_SHARD, buf_bf16)) return false;

            /* DSA Indexer */
            const uint32_t H_idx     = cfg.dsa_index_num_heads;
            const uint32_t H_idx_loc = H_idx / W;
            const uint32_t D_idx     = cfg.dsa_index_head_dim;

            gen_bf16_2d_slice(opts.seed, ltag + 40u, rank * H_idx_loc * D_idx, H_idx_loc * D_idx, 0u, R_q, sc_rq, buf_bf16);
            if (!add_bf16_2d(k31_tensor_name(S16_PAT_DSA_WQ_B, li), S16_SEC_ATTN_DSA_INDEXER, li, H_idx_loc * D_idx, R_q, H_idx * D_idx, R_q, S16_TENSOR_FLAG_TP_ROW_SHARD, buf_bf16)) return false;

            gen_bf16_2d_slice(opts.seed, ltag + 41u, 0u, D_idx, 0u, H, sc_h, buf_bf16);
            if (!add_bf16_2d(k31_tensor_name(S16_PAT_DSA_WK, li), S16_SEC_ATTN_DSA_INDEXER, li, D_idx, H, D_idx, H, S16_TENSOR_FLAG_REPLICATED, buf_bf16)) return false;

            gen_bf16_2d_slice(opts.seed, ltag + 42u, 0u, H_idx, 0u, H, sc_h, buf_bf16);
            if (!add_bf16_2d(k31_tensor_name(S16_PAT_DSA_WEIGHTS_PROJ, li), S16_SEC_ATTN_DSA_INDEXER, li, H_idx, H, H_idx, H, S16_TENSOR_FLAG_REPLICATED, buf_bf16)) return false;

            std::vector<float> kn_w(D_idx), kn_b(D_idx);
            for (uint32_t d = 0u; d < D_idx; ++d) {
                kn_w[d] = 1.0f + coord_normal_approx(opts.seed, ltag + 43u, 0u, d, 0.05f);
                kn_b[d] = coord_normal_approx(opts.seed, ltag + 44u, 0u, d, 0.02f);
            }
            if (!add_f32_1d(k31_tensor_name(S16_PAT_DSA_K_NORM_WEIGHT, li), S16_SEC_ATTN_DSA_INDEXER, li, D_idx, D_idx, S16_TENSOR_FLAG_REPLICATED, kn_w)) return false;
            if (!add_f32_1d(k31_tensor_name(S16_PAT_DSA_K_NORM_BIAS, li), S16_SEC_ATTN_DSA_INDEXER, li, D_idx, D_idx, S16_TENSOR_FLAG_REPLICATED, kn_b)) return false;
        }

        /* FFN: L0 Dense SiTU MLP vs L1..L92 Latent MoE */
        if (cfg.is_dense_mlp_layer(l)) {
            const uint32_t I     = cfg.intermediate_size;
            const uint32_t I_loc = I / W;
            const float sc_i     = 0.30f / std::sqrt(static_cast<float>(I));

            gen_bf16_2d_slice(opts.seed, ltag + 50u, rank * I_loc, I_loc, 0u, H, sc_h, buf_bf16);
            if (!add_bf16_2d(k31_tensor_name(S16_PAT_DENSE_MLP_GATE_PROJ, li), S16_SEC_MLP_DENSE, li, I_loc, H, I, H, S16_TENSOR_FLAG_TP_ROW_SHARD, buf_bf16)) return false;
            gen_bf16_2d_slice(opts.seed, ltag + 51u, rank * I_loc, I_loc, 0u, H, sc_h, buf_bf16);
            if (!add_bf16_2d(k31_tensor_name(S16_PAT_DENSE_MLP_UP_PROJ, li), S16_SEC_MLP_DENSE, li, I_loc, H, I, H, S16_TENSOR_FLAG_TP_ROW_SHARD, buf_bf16)) return false;
            gen_bf16_2d_slice(opts.seed, ltag + 52u, 0u, H, rank * I_loc, I_loc, sc_i, buf_bf16);
            if (!add_bf16_2d(k31_tensor_name(S16_PAT_DENSE_MLP_DOWN_PROJ, li), S16_SEC_MLP_DENSE, li, H, I_loc, H, I, S16_TENSOR_FLAG_TP_COL_SHARD, buf_bf16)) return false;
        } else {
            const uint32_t E        = cfg.num_experts;
            const uint32_t H_lat    = cfg.routed_expert_hidden_size;
            const uint32_t Hlat_loc = H_lat / W;
            const uint32_t I_moe    = cfg.moe_intermediate_size;
            const uint32_t I_sh     = cfg.shared_intermediate_size;
            const uint32_t Ish_loc  = I_sh / W;
            const float sc_lat      = 0.30f / std::sqrt(static_cast<float>(H_lat));
            const float sc_sh       = 0.30f / std::sqrt(static_cast<float>(I_sh));

            const float sc_gate = 1.80f / std::sqrt(static_cast<float>(H));
            gen_bf16_2d_slice(opts.seed, ltag + 60u, 0u, E, 0u, H, sc_gate, buf_bf16);
            if (!add_bf16_2d(k31_tensor_name(S16_PAT_MOE_GATE_WEIGHT, li), S16_SEC_MOE_ROUTER_LATENT, li, E, H, E, H, S16_TENSOR_FLAG_REPLICATED, buf_bf16)) return false;

            std::vector<float> corr_bias(E);
            for (uint32_t e = 0u; e < E; ++e) {
                const uint32_t perm = ((e * 19u) + (l * 7u) + 3u) % E;
                const float stepped =
                    (E > 1u) ? ((static_cast<float>(perm) / static_cast<float>(E - 1u) - 0.5f) * 0.32f)
                             : 0.0f;
                corr_bias[e] = stepped + coord_normal_approx(opts.seed, ltag + 61u, e, 0u, 0.01f);
            }
            if (!add_f32_1d(k31_tensor_name(S16_PAT_MOE_E_SCORE_CORRECTION_BIAS, li), S16_SEC_MOE_ROUTER_LATENT, li, E, E, S16_TENSOR_FLAG_REPLICATED, corr_bias)) return false;

            gen_bf16_2d_slice(opts.seed, ltag + 62u, rank * Hlat_loc, Hlat_loc, 0u, H, sc_h, buf_bf16);
            if (!add_bf16_2d(k31_tensor_name(S16_PAT_MOE_ROUTED_DOWN_PROJ, li), S16_SEC_MOE_ROUTER_LATENT, li, Hlat_loc, H, H_lat, H, S16_TENSOR_FLAG_TP_ROW_SHARD, buf_bf16)) return false;

            gen_norm_1d_bf16(opts.seed, ltag + 63u, H_lat, 1.0f, 0.05f, buf_bf16);
            if (!add_bf16_1d(k31_tensor_name(S16_PAT_MOE_ROUTED_NORM, li), S16_SEC_MOE_ROUTER_LATENT, li, H_lat, buf_bf16)) return false;

            gen_bf16_2d_slice(opts.seed, ltag + 64u, 0u, H, rank * Hlat_loc, Hlat_loc, sc_lat, buf_bf16);
            if (!add_bf16_2d(k31_tensor_name(S16_PAT_MOE_ROUTED_UP_PROJ, li), S16_SEC_MOE_ROUTER_LATENT, li, H, Hlat_loc, H, H_lat, S16_TENSOR_FLAG_TP_COL_SHARD, buf_bf16)) return false;

            gen_bf16_2d_slice(opts.seed, ltag + 65u, rank * Ish_loc, Ish_loc, 0u, H, sc_h, buf_bf16);
            if (!add_bf16_2d(k31_tensor_name(S16_PAT_MOE_SHARED_GATE_PROJ, li), S16_SEC_MOE_SHARED, li, Ish_loc, H, I_sh, H, S16_TENSOR_FLAG_TP_ROW_SHARD, buf_bf16)) return false;
            gen_bf16_2d_slice(opts.seed, ltag + 66u, rank * Ish_loc, Ish_loc, 0u, H, sc_h, buf_bf16);
            if (!add_bf16_2d(k31_tensor_name(S16_PAT_MOE_SHARED_UP_PROJ, li), S16_SEC_MOE_SHARED, li, Ish_loc, H, I_sh, H, S16_TENSOR_FLAG_TP_ROW_SHARD, buf_bf16)) return false;
            gen_bf16_2d_slice(opts.seed, ltag + 67u, 0u, H, rank * Ish_loc, Ish_loc, sc_sh, buf_bf16);
            if (!add_bf16_2d(k31_tensor_name(S16_PAT_MOE_SHARED_DOWN_PROJ, li), S16_SEC_MOE_SHARED, li, H, Ish_loc, H, I_sh, S16_TENSOR_FLAG_TP_COL_SHARD, buf_bf16)) return false;

            /* Routed MXFP4 Experts assigned to this rank's EP group + MoE-TP slice */
            const uint32_t E_per_ep = E / EP;
            const uint32_t e_begin  = ep_rank * E_per_ep;
            const uint32_t e_end    = e_begin + E_per_ep;
            const uint32_t Imoe_loc = I_moe / MTP;
            const uint32_t i_off    = moe_tp_rank * Imoe_loc;
            const float sc_mxfp4_1  = 0.25f / std::sqrt(static_cast<float>(H_lat));
            const float sc_mxfp4_2  = 0.25f / std::sqrt(static_cast<float>(I_moe));

            uint32_t w13_flags = (EP > 1u) ? S16_TENSOR_FLAG_EP_SHARD : S16_TENSOR_FLAG_REPLICATED;
            uint32_t w2_flags  = w13_flags;
            if (MTP > 1u) {
                w13_flags |= S16_TENSOR_FLAG_TP_ROW_SHARD;
                w2_flags  |= S16_TENSOR_FLAG_TP_COL_SHARD;
            }

            std::vector<mxfp4_e2m1x2_t> w1_pk, w3_pk, w2_pk;
            std::vector<ue8m0_t> w1_sc, w3_sc, w2_sc;

            for (uint32_t e = e_begin; e < e_end; ++e) {
                const int32_t ei    = static_cast<int32_t>(e);
                const uint64_t etag = ltag + 0x1000ULL + static_cast<uint64_t>(e) * 8ULL;

                gen_mxfp4_2d_slice(opts.seed, etag + 1u, i_off, Imoe_loc, 0u, H_lat, sc_mxfp4_1, w1_pk, w1_sc);
                gen_mxfp4_2d_slice(opts.seed, etag + 3u, i_off, Imoe_loc, 0u, H_lat, sc_mxfp4_1, w3_pk, w3_sc);
                gen_mxfp4_2d_slice(opts.seed, etag + 2u, 0u, H_lat, i_off, Imoe_loc, sc_mxfp4_2, w2_pk, w2_sc);

                if (opts.stack_w13) {
                    std::vector<mxfp4_e2m1x2_t> w13_pk(w1_pk.size() + w3_pk.size());
                    std::memcpy(w13_pk.data(), w1_pk.data(), w1_pk.size());
                    std::memcpy(w13_pk.data() + w1_pk.size(), w3_pk.data(), w3_pk.size());

                    std::vector<ue8m0_t> w13_sc(w1_sc.size() + w3_sc.size());
                    std::memcpy(w13_sc.data(), w1_sc.data(), w1_sc.size());
                    std::memcpy(w13_sc.data() + w1_sc.size(), w3_sc.data(), w3_sc.size());

                    const uint64_t p_shp[4]  = {2ULL * Imoe_loc, H_lat / 2ULL, 0ULL, 0ULL};
                    const uint64_t p_gshp[2] = {2ULL * I_moe, H_lat / 2ULL};
                    if (!writer.add_tensor(
                            k31_stacked_w13_name(li, ei, false), S16_DTYPE_MXFP4_E2M1X2,
                            S16_SEC_MOE_ROUTED_MXFP4, li, ei, 2u, p_shp, p_gshp, w13_flags,
                            w13_pk.data(), w13_pk.size())) return false;

                    if (!emit_mxfp4_scale_tensor(
                            writer, k31_stacked_w13_name(li, ei, true), li, ei,
                            2ULL * Imoe_loc, H_lat / 32ULL, 2ULL * I_moe, H_lat / 32ULL,
                            w13_flags, w13_sc, opts.swizzle_sfatom, opts.hybrid_scales, false)) return false;
                } else {
                    const uint64_t p1_shp[4]  = {Imoe_loc, H_lat / 2ULL, 0ULL, 0ULL};
                    const uint64_t p1_gshp[2] = {I_moe, H_lat / 2ULL};
                    if (!writer.add_tensor(
                            k31_tensor_name(S16_PAT_MOE_EXPERT_W1_PACKED, li, ei), S16_DTYPE_MXFP4_E2M1X2,
                            S16_SEC_MOE_ROUTED_MXFP4, li, ei, 2u, p1_shp, p1_gshp, w13_flags,
                            w1_pk.data(), w1_pk.size())) return false;
                    if (!emit_mxfp4_scale_tensor(
                            writer, k31_tensor_name(S16_PAT_MOE_EXPERT_W1_SCALE, li, ei), li, ei,
                            Imoe_loc, H_lat / 32ULL, I_moe, H_lat / 32ULL,
                            w13_flags, w1_sc, opts.swizzle_sfatom, opts.hybrid_scales, false)) return false;

                    if (!writer.add_tensor(
                            k31_tensor_name(S16_PAT_MOE_EXPERT_W3_PACKED, li, ei), S16_DTYPE_MXFP4_E2M1X2,
                            S16_SEC_MOE_ROUTED_MXFP4, li, ei, 2u, p1_shp, p1_gshp, w13_flags,
                            w3_pk.data(), w3_pk.size())) return false;
                    if (!emit_mxfp4_scale_tensor(
                            writer, k31_tensor_name(S16_PAT_MOE_EXPERT_W3_SCALE, li, ei), li, ei,
                            Imoe_loc, H_lat / 32ULL, I_moe, H_lat / 32ULL,
                            w13_flags, w3_sc, opts.swizzle_sfatom, opts.hybrid_scales, false)) return false;
                }

                const uint64_t p2_shp[4]  = {H_lat, Imoe_loc / 2ULL, 0ULL, 0ULL};
                const uint64_t p2_gshp[2] = {H_lat, I_moe / 2ULL};
                if (!writer.add_tensor(
                        k31_tensor_name(S16_PAT_MOE_EXPERT_W2_PACKED, li, ei), S16_DTYPE_MXFP4_E2M1X2,
                        S16_SEC_MOE_ROUTED_MXFP4, li, ei, 2u, p2_shp, p2_gshp, w2_flags,
                        w2_pk.data(), w2_pk.size())) return false;
                if (!emit_mxfp4_scale_tensor(
                        writer, k31_tensor_name(S16_PAT_MOE_EXPERT_W2_SCALE, li, ei), li, ei,
                        H_lat, Imoe_loc / 32ULL, H_lat, I_moe / 32ULL,
                        w2_flags, w2_sc, opts.swizzle_sfatom, opts.hybrid_scales, opts.inline_w2_desc)) return false;
            }
        }
    }

    /* 3. Optional Companion DSpark Tensors (prefixed "dspark.", matching DSparkWeightShard) */
    if (opts.include_dspark && cfg.has_dspark) {
        const uint32_t H_d   = cfg.dspark_hidden_size;
        const uint32_t F_in  = cfg.dspark_fusion_in_dim();
        const uint32_t F_loc = F_in / W;
        const uint32_t QH    = cfg.dspark_num_q_heads;
        const uint32_t KVH   = cfg.dspark_num_kv_heads;
        const uint32_t HD    = cfg.dspark_head_dim;
        const uint32_t Q_loc = (QH / W) * HD;
        const uint32_t K_loc = (KVH / W) * HD;
        const uint32_t I_dsp = cfg.dspark_intermediate_size;
        const uint32_t I_loc = I_dsp / W;
        const uint32_t MR    = cfg.dspark_markov_rank;
        const uint32_t C_in  = cfg.dspark_conf_in_dim();
        const float sc_f     = 0.30f / std::sqrt(static_cast<float>(F_in));
        const float sc_dh    = 0.30f / std::sqrt(static_cast<float>(H_d));

        gen_bf16_2d_slice(opts.seed, 0xD5001ULL, 0u, H_d, rank * F_loc, F_loc, sc_f, buf_bf16);
        if (!add_bf16_2d(dspark_tensor_name(S16_DSPARK_PAT_FC_WEIGHT, -1, true), S16_SEC_DSPARK, -1,
                         H_d, F_loc, H_d, F_in, S16_TENSOR_FLAG_TP_COL_SHARD, buf_bf16)) return false;

        gen_norm_1d_bf16(opts.seed, 0xD5002ULL, H_d, 1.0f, 0.05f, buf_bf16);
        if (!add_bf16_1d(dspark_tensor_name(S16_DSPARK_PAT_HIDDEN_NORM_WEIGHT, -1, true), S16_SEC_DSPARK, -1, H_d, buf_bf16)) return false;

        for (uint32_t d = 0u; d < cfg.dspark_num_layers; ++d) {
            const int32_t di    = static_cast<int32_t>(d);
            const uint64_t dtag = 0xD5100ULL + static_cast<uint64_t>(d) * 32ULL;

            gen_norm_1d_bf16(opts.seed, dtag + 1u, H_d, 1.0f, 0.05f, buf_bf16);
            if (!add_bf16_1d(dspark_tensor_name(S16_DSPARK_PAT_LAYER_INPUT_LAYERNORM, di, true), S16_SEC_DSPARK, di, H_d, buf_bf16)) return false;
            gen_bf16_2d_slice(opts.seed, dtag + 2u, rank * Q_loc, Q_loc, 0u, H_d, sc_dh, buf_bf16);
            if (!add_bf16_2d(dspark_tensor_name(S16_DSPARK_PAT_LAYER_Q_PROJ, di, true), S16_SEC_DSPARK, di, Q_loc, H_d, QH * HD, H_d, S16_TENSOR_FLAG_TP_ROW_SHARD, buf_bf16)) return false;
            gen_bf16_2d_slice(opts.seed, dtag + 3u, rank * K_loc, K_loc, 0u, H_d, sc_dh, buf_bf16);
            if (!add_bf16_2d(dspark_tensor_name(S16_DSPARK_PAT_LAYER_K_PROJ, di, true), S16_SEC_DSPARK, di, K_loc, H_d, KVH * HD, H_d, S16_TENSOR_FLAG_TP_ROW_SHARD, buf_bf16)) return false;
            gen_bf16_2d_slice(opts.seed, dtag + 4u, rank * K_loc, K_loc, 0u, H_d, sc_dh, buf_bf16);
            if (!add_bf16_2d(dspark_tensor_name(S16_DSPARK_PAT_LAYER_V_PROJ, di, true), S16_SEC_DSPARK, di, K_loc, H_d, KVH * HD, H_d, S16_TENSOR_FLAG_TP_ROW_SHARD, buf_bf16)) return false;
            gen_norm_1d_bf16(opts.seed, dtag + 5u, HD, 1.0f, 0.05f, buf_bf16);
            if (!add_bf16_1d(dspark_tensor_name(S16_DSPARK_PAT_LAYER_Q_NORM, di, true), S16_SEC_DSPARK, di, HD, buf_bf16)) return false;
            gen_norm_1d_bf16(opts.seed, dtag + 6u, HD, 1.0f, 0.05f, buf_bf16);
            if (!add_bf16_1d(dspark_tensor_name(S16_DSPARK_PAT_LAYER_K_NORM, di, true), S16_SEC_DSPARK, di, HD, buf_bf16)) return false;
            gen_bf16_2d_slice(opts.seed, dtag + 7u, 0u, H_d, rank * Q_loc, Q_loc, sc_dh, buf_bf16);
            if (!add_bf16_2d(dspark_tensor_name(S16_DSPARK_PAT_LAYER_O_PROJ, di, true), S16_SEC_DSPARK, di, H_d, Q_loc, H_d, QH * HD, S16_TENSOR_FLAG_TP_COL_SHARD, buf_bf16)) return false;
            gen_norm_1d_bf16(opts.seed, dtag + 8u, H_d, 1.0f, 0.05f, buf_bf16);
            if (!add_bf16_1d(dspark_tensor_name(S16_DSPARK_PAT_LAYER_POST_ATTN_LAYERNORM, di, true), S16_SEC_DSPARK, di, H_d, buf_bf16)) return false;
            gen_bf16_2d_slice(opts.seed, dtag + 9u, rank * I_loc, I_loc, 0u, H_d, sc_dh, buf_bf16);
            if (!add_bf16_2d(dspark_tensor_name(S16_DSPARK_PAT_LAYER_MLP_GATE_PROJ, di, true), S16_SEC_DSPARK, di, I_loc, H_d, I_dsp, H_d, S16_TENSOR_FLAG_TP_ROW_SHARD, buf_bf16)) return false;
            gen_bf16_2d_slice(opts.seed, dtag + 10u, rank * I_loc, I_loc, 0u, H_d, sc_dh, buf_bf16);
            if (!add_bf16_2d(dspark_tensor_name(S16_DSPARK_PAT_LAYER_MLP_UP_PROJ, di, true), S16_SEC_DSPARK, di, I_loc, H_d, I_dsp, H_d, S16_TENSOR_FLAG_TP_ROW_SHARD, buf_bf16)) return false;
            gen_bf16_2d_slice(opts.seed, dtag + 11u, 0u, H_d, rank * I_loc, I_loc, sc_dh, buf_bf16);
            if (!add_bf16_2d(dspark_tensor_name(S16_DSPARK_PAT_LAYER_MLP_DOWN_PROJ, di, true), S16_SEC_DSPARK, di, H_d, I_loc, H_d, I_dsp, S16_TENSOR_FLAG_TP_COL_SHARD, buf_bf16)) return false;
        }

        gen_norm_1d_bf16(opts.seed, 0xD5800ULL, H_d, 1.0f, 0.05f, buf_bf16);
        if (!add_bf16_1d(dspark_tensor_name(S16_DSPARK_PAT_FINAL_NORM_WEIGHT, -1, true), S16_SEC_DSPARK, -1, H_d, buf_bf16)) return false;

        const float sc_mr = 0.25f / std::sqrt(static_cast<float>(MR));
        gen_bf16_2d_slice(opts.seed, 0xD5801ULL, rank * V_loc, V_loc, 0u, MR, sc_mr, buf_bf16);
        if (!add_bf16_2d(dspark_tensor_name(S16_DSPARK_PAT_MARKOV_W1_WEIGHT, -1, true), S16_SEC_DSPARK, -1, V_loc, MR, V, MR, S16_TENSOR_FLAG_TP_ROW_SHARD, buf_bf16)) return false;
        gen_bf16_2d_slice(opts.seed, 0xD5802ULL, rank * V_loc, V_loc, 0u, MR, sc_mr, buf_bf16);
        if (!add_bf16_2d(dspark_tensor_name(S16_DSPARK_PAT_MARKOV_W2_WEIGHT, -1, true), S16_SEC_DSPARK, -1, V_loc, MR, V, MR, S16_TENSOR_FLAG_TP_ROW_SHARD, buf_bf16)) return false;

        gen_bf16_2d_slice(opts.seed, 0xD5803ULL, 0u, 1u, 0u, C_in, 0.05f, buf_bf16);
        if (!add_bf16_2d(dspark_tensor_name(S16_DSPARK_PAT_CONFIDENCE_PROJ_WEIGHT, -1, true), S16_SEC_DSPARK, -1, 1u, C_in, 1u, C_in, S16_TENSOR_FLAG_REPLICATED, buf_bf16)) return false;

        buf_bf16.assign(1u, bf16_t::from_float(1.10f));
        if (!add_bf16_1d(dspark_tensor_name(S16_DSPARK_PAT_CONFIDENCE_PROJ_BIAS, -1, true), S16_SEC_DSPARK, -1, 1u, buf_bf16)) return false;
    }

    /* 4. Optional Multimodal MoonViT3d + PatchMergerMLPV2 Tensors (Replicated across ranks) */
    if (opts.include_vision && cfg.has_vision) {
        const uint32_t D_vt   = cfg.vt_hidden_size;
        const uint32_t I_vt   = cfg.vt_intermediate_size;
        const uint32_t QKV_vt = cfg.vt_qkv_hidden_size;
        const uint32_t P      = cfg.vt_patch_size;
        const uint32_t C_in   = cfg.vt_in_channels;
        const uint32_t D_mm   = cfg.mm_merged_in_dim();
        const float sc_vt     = 0.30f / std::sqrt(static_cast<float>(D_vt));
        const float sc_mm     = 0.30f / std::sqrt(static_cast<float>(D_mm));

        gen_bf16_2d_slice(opts.seed, 0xB1001ULL, 0u, D_mm, 0u, D_mm, sc_mm, buf_bf16);
        if (!add_bf16_2d(k31_tensor_name(S16_PAT_MM_PROJ_0_WEIGHT), S16_SEC_MM_PROJECTOR, -1, D_mm, D_mm, D_mm, D_mm, S16_TENSOR_FLAG_REPLICATED, buf_bf16)) return false;
        gen_bf16_2d_slice(opts.seed, 0xB1002ULL, 0u, H, 0u, D_mm, sc_mm, buf_bf16);
        if (!add_bf16_2d(k31_tensor_name(S16_PAT_MM_PROJ_2_WEIGHT), S16_SEC_MM_PROJECTOR, -1, H, D_mm, H, D_mm, S16_TENSOR_FLAG_REPLICATED, buf_bf16)) return false;
        gen_norm_1d_bf16(opts.seed, 0xB1003ULL, H, 1.0f, 0.05f, buf_bf16);
        if (!add_bf16_1d(k31_tensor_name(S16_PAT_MM_POST_NORM_WEIGHT), S16_SEC_MM_PROJECTOR, -1, H, buf_bf16)) return false;

        /* Conv2d patch_embed.proj.weight [D_vt, 3, P, P] */
        const uint32_t conv_cols = C_in * P * P;
        gen_bf16_2d_slice(opts.seed, 0xB2001ULL, 0u, D_vt, 0u, conv_cols, 0.20f / std::sqrt(static_cast<float>(conv_cols)), buf_bf16);
        const uint64_t conv_shp[4]  = {D_vt, C_in, P, P};
        const uint64_t conv_gshp[2] = {D_vt, conv_cols};
        if (!writer.add_tensor(
                k31_tensor_name(S16_PAT_VIT_PATCH_EMBED_PROJ), S16_DTYPE_BF16, S16_SEC_VISION_VIT,
                -1, -1, 4u, conv_shp, conv_gshp, S16_TENSOR_FLAG_REPLICATED,
                buf_bf16.data(), buf_bf16.size() * sizeof(bf16_t))) return false;

        /* 2D Pos Emb [pos_H, pos_W, D_vt] */
        const uint32_t pos_hw = cfg.vt_pos_height * cfg.vt_pos_width;
        gen_bf16_2d_slice(opts.seed, 0xB2002ULL, 0u, pos_hw, 0u, D_vt, 0.05f, buf_bf16);
        const uint64_t pos_shp[4]  = {cfg.vt_pos_height, cfg.vt_pos_width, D_vt, 0ULL};
        const uint64_t pos_gshp[2] = {pos_hw, D_vt};
        if (!writer.add_tensor(
                k31_tensor_name(S16_PAT_VIT_PATCH_EMBED_POS_EMB), S16_DTYPE_BF16, S16_SEC_VISION_VIT,
                -1, -1, 3u, pos_shp, pos_gshp, S16_TENSOR_FLAG_REPLICATED,
                buf_bf16.data(), buf_bf16.size() * sizeof(bf16_t))) return false;

        gen_norm_1d_bf16(opts.seed, 0xB2003ULL, D_vt, 1.0f, 0.05f, buf_bf16);
        if (!add_bf16_1d(k31_tensor_name(S16_PAT_VIT_FINAL_LAYERNORM), S16_SEC_VISION_VIT, -1, D_vt, buf_bf16)) return false;

        for (uint32_t b = 0u; b < cfg.vt_num_hidden_layers; ++b) {
            const int32_t bi    = static_cast<int32_t>(b);
            const uint64_t btag = 0xB3000ULL + static_cast<uint64_t>(b) * 16ULL;

            gen_norm_1d_bf16(opts.seed, btag + 1u, D_vt, 1.0f, 0.05f, buf_bf16);
            if (!add_bf16_1d(k31_tensor_name(S16_PAT_VIT_BLOCK_NORM0, bi), S16_SEC_VISION_VIT, bi, D_vt, buf_bf16)) return false;
            gen_norm_1d_bf16(opts.seed, btag + 2u, D_vt, 1.0f, 0.05f, buf_bf16);
            if (!add_bf16_1d(k31_tensor_name(S16_PAT_VIT_BLOCK_NORM1, bi), S16_SEC_VISION_VIT, bi, D_vt, buf_bf16)) return false;
            gen_bf16_2d_slice(opts.seed, btag + 3u, 0u, 3u * QKV_vt, 0u, D_vt, sc_vt, buf_bf16);
            if (!add_bf16_2d(k31_tensor_name(S16_PAT_VIT_BLOCK_WQKV, bi), S16_SEC_VISION_VIT, bi, 3u * QKV_vt, D_vt, 3u * QKV_vt, D_vt, S16_TENSOR_FLAG_REPLICATED, buf_bf16)) return false;
            gen_bf16_2d_slice(opts.seed, btag + 4u, 0u, D_vt, 0u, QKV_vt, 0.30f / std::sqrt(static_cast<float>(QKV_vt)), buf_bf16);
            if (!add_bf16_2d(k31_tensor_name(S16_PAT_VIT_BLOCK_WO, bi), S16_SEC_VISION_VIT, bi, D_vt, QKV_vt, D_vt, QKV_vt, S16_TENSOR_FLAG_REPLICATED, buf_bf16)) return false;
            gen_bf16_2d_slice(opts.seed, btag + 5u, 0u, I_vt, 0u, D_vt, sc_vt, buf_bf16);
            if (!add_bf16_2d(k31_tensor_name(S16_PAT_VIT_BLOCK_MLP_FC0, bi), S16_SEC_VISION_VIT, bi, I_vt, D_vt, I_vt, D_vt, S16_TENSOR_FLAG_REPLICATED, buf_bf16)) return false;
            gen_bf16_2d_slice(opts.seed, btag + 6u, 0u, D_vt, 0u, I_vt, 0.30f / std::sqrt(static_cast<float>(I_vt)), buf_bf16);
            if (!add_bf16_2d(k31_tensor_name(S16_PAT_VIT_BLOCK_MLP_FC1, bi), S16_SEC_VISION_VIT, bi, D_vt, I_vt, D_vt, I_vt, S16_TENSOR_FLAG_REPLICATED, buf_bf16)) return false;
        }
    }

    return writer.finalize_to_buffer(out_pack_bytes, out_err);
}

bool build_synthetic_rank_pack_in_memory(
    const S16ModelConfig& cfg,
    uint32_t rank,
    const SyntheticPackOptions& opts,
    PackVmmLoader& out_loader,
    const PackLoadOptions& load_opts,
    std::string* out_err)
{
    std::vector<uint8_t> bytes;
    if (!build_synthetic_rank_pack_bytes(cfg, rank, opts, bytes, out_err)) {
        return false;
    }
    return out_loader.init_from_buffer(bytes.data(), bytes.size(), load_opts, out_err) == S16_OK;
}

bool write_synthetic_s16p_shards(
    const S16ModelConfig& cfg,
    const std::string& out_dir,
    const std::string& filename_prefix,
    const SyntheticPackOptions& opts,
    std::vector<std::string>* out_paths,
    std::string* out_err)
{
    if (out_dir.empty()) {
        if (out_err) *out_err = "write_synthetic_s16p_shards: empty out_dir";
        return false;
    }
    (void)::mkdir(out_dir.c_str(), 0755);

    if (opts.min_free_disk_bytes > 0ULL &&
        !check_root_disk_free_space_guard(out_dir.c_str(), opts.min_free_disk_bytes, nullptr, out_err)) {
        return false;
    }

    if (out_paths) out_paths->clear();
    for (uint32_t r = 0u; r < opts.world_size; ++r) {
        std::vector<uint8_t> bytes;
        if (!build_synthetic_rank_pack_bytes(cfg, r, opts, bytes, out_err)) {
            return false;
        }
        char fname[256]{};
        std::snprintf(fname, sizeof(fname), "%s/%s_rank%02u.s16p", out_dir.c_str(), filename_prefix.c_str(), r);

        FILE* fp = std::fopen(fname, "wb");
        if (!fp) {
            if (out_err) *out_err = std::string("Failed opening shard for write: ") + fname;
            return false;
        }
        const size_t nw = std::fwrite(bytes.data(), 1u, bytes.size(), fp);
        std::fclose(fp);
        if (nw != bytes.size()) {
            if (out_err) *out_err = std::string("Short write on shard: ") + fname;
            return false;
        }
        if (out_paths) out_paths->emplace_back(fname);
    }
    return true;
}

} // namespace s16::pack

namespace s16::cpu_ref {

/* ============================================================================
 * 2. VisionWeightsView & DSparkWeightsView Binders
 * ============================================================================ */

bool bind_vision_weights(
    const pack::PackVmmLoader& loader,
    const S16ModelConfig& cfg,
    VisionWeightsView& out_view,
    std::string* out_err)
{
    out_view = VisionWeightsView{};
    if (!cfg.has_vision || !loader.is_loaded()) {
        if (out_err) *out_err = "bind_vision_weights: vision disabled or loader unloaded";
        return false;
    }

    out_view.patch_proj      = loader.tensor_bf16(pack::k31_tensor_name(S16_PAT_VIT_PATCH_EMBED_PROJ));
    out_view.patch_pos_emb   = loader.tensor_bf16(pack::k31_tensor_name(S16_PAT_VIT_PATCH_EMBED_POS_EMB));
    out_view.final_layernorm = loader.tensor_bf16(pack::k31_tensor_name(S16_PAT_VIT_FINAL_LAYERNORM));
    out_view.mm_proj_0       = loader.tensor_bf16(pack::k31_tensor_name(S16_PAT_MM_PROJ_0_WEIGHT));
    out_view.mm_proj_2       = loader.tensor_bf16(pack::k31_tensor_name(S16_PAT_MM_PROJ_2_WEIGHT));
    out_view.mm_post_norm    = loader.tensor_bf16(pack::k31_tensor_name(S16_PAT_MM_POST_NORM_WEIGHT));

    if (!out_view.patch_proj || !out_view.patch_pos_emb || !out_view.final_layernorm ||
        !out_view.mm_proj_0 || !out_view.mm_proj_2 || !out_view.mm_post_norm) {
        if (out_err) *out_err = "bind_vision_weights: missing global MoonViT3d / PatchMergerMLPV2 tensors";
        return false;
    }

    out_view.blocks.resize(cfg.vt_num_hidden_layers);
    for (uint32_t b = 0u; b < cfg.vt_num_hidden_layers; ++b) {
        const int32_t bi = static_cast<int32_t>(b);
        auto& blk        = out_view.blocks[b];
        blk.norm0        = loader.tensor_bf16(pack::k31_tensor_name(S16_PAT_VIT_BLOCK_NORM0, bi));
        blk.norm1        = loader.tensor_bf16(pack::k31_tensor_name(S16_PAT_VIT_BLOCK_NORM1, bi));
        blk.wqkv         = loader.tensor_bf16(pack::k31_tensor_name(S16_PAT_VIT_BLOCK_WQKV, bi));
        blk.wo           = loader.tensor_bf16(pack::k31_tensor_name(S16_PAT_VIT_BLOCK_WO, bi));
        blk.fc0          = loader.tensor_bf16(pack::k31_tensor_name(S16_PAT_VIT_BLOCK_MLP_FC0, bi));
        blk.fc1          = loader.tensor_bf16(pack::k31_tensor_name(S16_PAT_VIT_BLOCK_MLP_FC1, bi));
        if (!blk.norm0 || !blk.norm1 || !blk.wqkv || !blk.wo || !blk.fc0 || !blk.fc1) {
            if (out_err) *out_err = "bind_vision_weights: missing block " + std::to_string(b);
            return false;
        }
    }
    return true;
}

bool bind_dspark_weights(
    const pack::PackVmmLoader& loader,
    const S16ModelConfig& cfg,
    DSparkWeightsView& out_view,
    bool prefixed,
    std::string* out_err)
{
    out_view = DSparkWeightsView{};
    if (!cfg.has_dspark || !loader.is_loaded()) {
        if (out_err) *out_err = "bind_dspark_weights: dspark disabled or loader unloaded";
        return false;
    }

    out_view.fc_weight        = loader.tensor_bf16(pack::dspark_tensor_name(S16_DSPARK_PAT_FC_WEIGHT, -1, prefixed));
    out_view.hidden_norm      = loader.tensor_bf16(pack::dspark_tensor_name(S16_DSPARK_PAT_HIDDEN_NORM_WEIGHT, -1, prefixed));
    out_view.final_norm       = loader.tensor_bf16(pack::dspark_tensor_name(S16_DSPARK_PAT_FINAL_NORM_WEIGHT, -1, prefixed));
    out_view.markov_w1        = loader.tensor_bf16(pack::dspark_tensor_name(S16_DSPARK_PAT_MARKOV_W1_WEIGHT, -1, prefixed));
    out_view.markov_w2        = loader.tensor_bf16(pack::dspark_tensor_name(S16_DSPARK_PAT_MARKOV_W2_WEIGHT, -1, prefixed));
    out_view.conf_proj_weight = loader.tensor_bf16(pack::dspark_tensor_name(S16_DSPARK_PAT_CONFIDENCE_PROJ_WEIGHT, -1, prefixed));
    out_view.conf_proj_bias   = loader.tensor_bf16(pack::dspark_tensor_name(S16_DSPARK_PAT_CONFIDENCE_PROJ_BIAS, -1, prefixed));

    if (!out_view.fc_weight || !out_view.hidden_norm || !out_view.final_norm ||
        !out_view.markov_w1 || !out_view.markov_w2) {
        if (out_err) *out_err = "bind_dspark_weights: missing DSpark global tensors";
        return false;
    }

    out_view.layers.resize(cfg.dspark_num_layers);
    for (uint32_t d = 0u; d < cfg.dspark_num_layers; ++d) {
        const int32_t di = static_cast<int32_t>(d);
        auto& ly         = out_view.layers[d];
        ly.input_layernorm = loader.tensor_bf16(pack::dspark_tensor_name(S16_DSPARK_PAT_LAYER_INPUT_LAYERNORM, di, prefixed));
        ly.q_proj          = loader.tensor_bf16(pack::dspark_tensor_name(S16_DSPARK_PAT_LAYER_Q_PROJ, di, prefixed));
        ly.k_proj          = loader.tensor_bf16(pack::dspark_tensor_name(S16_DSPARK_PAT_LAYER_K_PROJ, di, prefixed));
        ly.v_proj          = loader.tensor_bf16(pack::dspark_tensor_name(S16_DSPARK_PAT_LAYER_V_PROJ, di, prefixed));
        ly.q_norm          = loader.tensor_bf16(pack::dspark_tensor_name(S16_DSPARK_PAT_LAYER_Q_NORM, di, prefixed));
        ly.k_norm          = loader.tensor_bf16(pack::dspark_tensor_name(S16_DSPARK_PAT_LAYER_K_NORM, di, prefixed));
        ly.o_proj          = loader.tensor_bf16(pack::dspark_tensor_name(S16_DSPARK_PAT_LAYER_O_PROJ, di, prefixed));
        ly.post_attn_ln    = loader.tensor_bf16(pack::dspark_tensor_name(S16_DSPARK_PAT_LAYER_POST_ATTN_LAYERNORM, di, prefixed));
        ly.gate_proj       = loader.tensor_bf16(pack::dspark_tensor_name(S16_DSPARK_PAT_LAYER_MLP_GATE_PROJ, di, prefixed));
        ly.up_proj         = loader.tensor_bf16(pack::dspark_tensor_name(S16_DSPARK_PAT_LAYER_MLP_UP_PROJ, di, prefixed));
        ly.down_proj       = loader.tensor_bf16(pack::dspark_tensor_name(S16_DSPARK_PAT_LAYER_MLP_DOWN_PROJ, di, prefixed));
        if (!ly.input_layernorm || !ly.q_proj || !ly.k_proj || !ly.v_proj ||
            !ly.q_norm || !ly.k_norm || !ly.o_proj || !ly.post_attn_ln ||
            !ly.gate_proj || !ly.up_proj || !ly.down_proj) {
            if (out_err) *out_err = "bind_dspark_weights: missing DSpark layer " + std::to_string(d);
            return false;
        }
    }
    return true;
}

} // namespace s16::cpu_ref
