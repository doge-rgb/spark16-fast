#ifndef S16_PACK_H_
#define S16_PACK_H_

#include <stddef.h>
#include <stdint.h>
#include <stdio.h>

#include "s16_config.h"

#ifdef __cplusplus
extern "C" {
#endif

/* ============================================================================
 * .s16p ("S16PACK1") Immutable Pre-Sharded Weight Pack Format
 *   - 128-byte S16PackHeader at offset 0
 *   - num_tensors * 256-byte S16TensorEntry directory at offset 128
 *   - 64 KiB O_DIRECT-aligned data slab (every tensor 256-byte TMA-aligned)
 * ============================================================================ */

#define S16_PACK_MAGIC_STR      "S16PACK1"
#define S16_PACK_VERSION        1u
#define S16_PACK_DATA_ALIGN     65536u /* 64 KiB O_DIRECT + io_uring READ_FIXED */
#define S16_PACK_TENSOR_ALIGN   256u   /* 256 B CUtensorMap TMA + v4.u32 align */
#define S16_PACK_NAME_CAP       128u

/* S16PackHeader::flags */
#define S16_PACK_FLAG_SFATOM_SWIZZLED  (1u << 0) /* MXFP4 weight_scale pre-swizzled in SfAtom32x4 */
#define S16_PACK_FLAG_W13_STACKED      (1u << 1) /* Routed w1+w3 stacked [2*I, K/2] */
#define S16_PACK_FLAG_HYBRID_SCALES    (1u << 2) /* Lossless 1b/2b/raw UE8M0 scale stream */
#define S16_PACK_FLAG_HAS_DSPARK       (1u << 3) /* Includes companion DSpark weights */
#define S16_PACK_FLAG_HAS_VISION       (1u << 4) /* Includes MoonViT3d + PatchMergerMLPV2 */
#define S16_PACK_FLAG_MXFP8_DENSE      (1u << 5) /* Optional MXFP8 dense projection pack */
#define S16_PACK_FLAG_OWNER_CACHE_8    (1u << 6) /* 8-way intra-switch OwnerCache layout */

/* S16TensorEntry::flags */
#define S16_TENSOR_FLAG_REPLICATED     (1u << 0)
#define S16_TENSOR_FLAG_TP_ROW_SHARD   (1u << 1) /* Sharded along dim 0 (output rows N) */
#define S16_TENSOR_FLAG_TP_COL_SHARD   (1u << 2) /* Sharded along dim 1 (reduction cols K) */
#define S16_TENSOR_FLAG_EP_SHARD       (1u << 3) /* Assigned to EP group */
#define S16_TENSOR_FLAG_SFATOM_32X4    (1u << 4) /* Swizzled in SfAtom32x4 layout */
#define S16_TENSOR_FLAG_INLINE_W2_DESC (1u << 5) /* aux_meta carries InlineW2ScaleDesc */

typedef enum s16_dtype_t {
    S16_DTYPE_INVALID       = 0,
    S16_DTYPE_BF16          = 1,
    S16_DTYPE_F32           = 2,
    S16_DTYPE_I32           = 3,
    S16_DTYPE_U8_RAW        = 4,
    S16_DTYPE_MXFP4_E2M1X2  = 5, /* Packed 2x E2M1 nibbles per byte [N, K/2] */
    S16_DTYPE_UE8M0         = 6, /* Unsigned power-of-two block-32 scale [N, K/32] */
    S16_DTYPE_FP8_E4M3      = 7, /* OCP E4M3FN saturating */
    S16_DTYPE_SCALE_HYBRID  = 8, /* Lossless 1b/2b/raw UE8M0 row scale stream */
    S16_DTYPE_UE8M0_SFATOM  = 9  /* Pre-swizzled SfAtom32x4 UE8M0 scale slab */
} s16_dtype_t;

typedef enum s16_section_t {
    S16_SEC_INVALID           = 0,
    S16_SEC_EMBED             = 1,
    S16_SEC_NORM_ATTNRES      = 2,
    S16_SEC_ATTN_KDA          = 3,
    S16_SEC_ATTN_MLA          = 4,
    S16_SEC_ATTN_DSA_INDEXER  = 5,
    S16_SEC_MLP_DENSE         = 6,
    S16_SEC_MOE_ROUTER_LATENT = 7,
    S16_SEC_MOE_SHARED        = 8,
    S16_SEC_MOE_ROUTED_MXFP4  = 9,
    S16_SEC_LM_HEAD           = 10,
    S16_SEC_DSPARK            = 11,
    S16_SEC_MM_PROJECTOR      = 12,
    S16_SEC_VISION_VIT        = 13
} s16_section_t;

typedef struct S16PackHeader {
    char     magic[8];            /*  0..8   : "S16PACK1" */
    uint32_t version;             /*  8..12  : S16_PACK_VERSION (1) */
    uint32_t world_size;          /* 12..16  : 1..16 */
    uint32_t rank;                /* 16..20  : 0..world_size-1 */
    uint32_t ep_size;             /* 20..24  : 8 or 16 */
    uint32_t ep_rank;             /* 24..28  : 0..ep_size-1 */
    uint32_t moe_tp_size;         /* 28..32  : 2 or 1 */
    uint32_t moe_tp_rank;         /* 32..36  : 0..moe_tp_size-1 */
    uint32_t num_layers;          /* 36..40  : 93 */
    uint32_t hidden_size;         /* 40..44  : 7168 */
    uint32_t num_experts;         /* 44..48  : 896 */
    uint32_t num_tensors;         /* 48..52  : number of S16TensorEntry records */
    uint32_t flags;               /* 52..56  : S16_PACK_FLAG_* */
    uint64_t directory_offset;    /* 56..64  : 128 */
    uint64_t data_offset;         /* 64..72  : multiple of 65536 (64 KiB) */
    uint64_t total_file_bytes;    /* 72..80  : exact .s16p file size */
    uint8_t  checkpoint_sha256[32];/* 80..112: master checkpoint SHA-256 */
    uint64_t layout_digest;       /* 112..120: 64-bit FNV-1a cross-rank layout digest */
    uint64_t reserved_zero;       /* 120..128: must be 0 */
} S16PackHeader;

typedef struct S16TensorEntry {
    char     name[128];           /*   0..128 : NUL-padded canonical tensor name */
    uint32_t dtype;               /* 128..132 : s16_dtype_t */
    uint32_t section;             /* 132..136 : s16_section_t */
    int32_t  layer_idx;           /* 136..140 : 0..92 (or 0..4 DSpark, 0..26 ViT, -1 global) */
    int32_t  expert_idx;          /* 140..144 : 0..895 (or -1 non-routed) */
    uint32_t ndim;                /* 144..148 : 1..4 */
    uint32_t flags;               /* 148..152 : S16_TENSOR_FLAG_* */
    uint64_t shape[4];            /* 152..184 : local shard dimensions */
    uint64_t global_shape[2];     /* 184..200 : unsharded [dim0, dim1] */
    uint64_t offset;              /* 200..208 : byte offset in .s16p (256B aligned) */
    uint64_t nbytes;              /* 208..216 : exact stored payload bytes */
    uint8_t  sha256[32];          /* 216..248 : SHA-256 of stored payload bytes */
    uint64_t aux_meta;            /* 248..256 : optional uncompressed size / inline desc */
} S16TensorEntry;

#ifdef __cplusplus
static_assert(sizeof(S16PackHeader) == 128, "S16PackHeader must be exactly 128 bytes");
static_assert(alignof(S16PackHeader) == 8, "S16PackHeader must be 8-byte aligned");
static_assert(sizeof(S16TensorEntry) == 256, "S16TensorEntry must be exactly 256 bytes");
static_assert(alignof(S16TensorEntry) == 8, "S16TensorEntry must be 8-byte aligned");
#else
_Static_assert(sizeof(S16PackHeader) == 128, "S16PackHeader must be exactly 128 bytes");
_Static_assert(sizeof(S16TensorEntry) == 256, "S16TensorEntry must be exactly 256 bytes");
#endif

S16_MAYBE_UNUSED static inline uint64_t s16_pack_align_up(uint64_t v, uint64_t align) {
    return ((v + align - 1ULL) / align) * align;
}

S16_MAYBE_UNUSED static inline uint64_t s16_pack_compute_data_offset(uint32_t num_tensors) {
    const uint64_t dir_end =
        (uint64_t)sizeof(S16PackHeader) + (uint64_t)num_tensors * (uint64_t)sizeof(S16TensorEntry);
    return s16_pack_align_up(dir_end, S16_PACK_DATA_ALIGN);
}

/* ============================================================================
 * Canonical SafeTensors Tensor Pattern Identifiers & Name Builders
 *
 * Covers 100% of:
 *  - All 65 tensor patterns in Kimi K3.1 Pro DERISKED-v2 (53 text + 12 MM/MoonViT3d
 *    summing to exact 497,340 tensors = 494,592 MXFP4 + 2,748 BF16/FP32)
 *  - All companion Inferact/Kimi-K3.1-Pro-DSpark tensor patterns (Table 4.2)
 * ============================================================================ */

typedef enum s16_k31_tensor_pattern_t {
    /* Global Embed / Final Output (5 patterns, Shard 00094) */
    S16_PAT_EMBED_TOKENS = 0,
    S16_PAT_OUTPUT_ATTN_RES_NORM,
    S16_PAT_OUTPUT_ATTN_RES_PROJ,
    S16_PAT_FINAL_NORM,
    S16_PAT_LM_HEAD,

    /* Per-Layer Norms & AttnResidual (6 patterns x 93 layers) */
    S16_PAT_LAYER_INPUT_LAYERNORM,
    S16_PAT_LAYER_POST_ATTN_LAYERNORM,
    S16_PAT_LAYER_SELF_ATTN_RES_NORM,
    S16_PAT_LAYER_SELF_ATTN_RES_PROJ,
    S16_PAT_LAYER_MLP_RES_NORM,
    S16_PAT_LAYER_MLP_RES_PROJ,

    /* Shared Attention Gate & Output Proj (2 patterns x 93 layers, KDA & MLA) */
    S16_PAT_ATTN_G_PROJ,
    S16_PAT_ATTN_O_PROJ,

    /* KDA Linear Delta Attention (12 patterns x 69 KDA layers) */
    S16_PAT_KDA_Q_PROJ,
    S16_PAT_KDA_K_PROJ,
    S16_PAT_KDA_V_PROJ,
    S16_PAT_KDA_Q_CONV1D,
    S16_PAT_KDA_K_CONV1D,
    S16_PAT_KDA_V_CONV1D,
    S16_PAT_KDA_F_A_PROJ,
    S16_PAT_KDA_F_B_PROJ,
    S16_PAT_KDA_B_PROJ,
    S16_PAT_KDA_A_LOG,
    S16_PAT_KDA_DT_BIAS,
    S16_PAT_KDA_O_NORM,

    /* Sparse-MLA + Strict-NoPE DSA Indexer (11 patterns x 24 MLA layers) */
    S16_PAT_MLA_Q_A_PROJ,
    S16_PAT_MLA_Q_A_LAYERNORM,
    S16_PAT_MLA_Q_B_PROJ,
    S16_PAT_MLA_KV_A_PROJ_WITH_MQA,
    S16_PAT_MLA_KV_A_LAYERNORM,
    S16_PAT_MLA_KV_B_PROJ,
    S16_PAT_DSA_WQ_B,
    S16_PAT_DSA_WK,
    S16_PAT_DSA_WEIGHTS_PROJ,
    S16_PAT_DSA_K_NORM_WEIGHT,
    S16_PAT_DSA_K_NORM_BIAS,

    /* Layer 0 Dense SiTU MLP (3 patterns x 1 layer, Shard 00001) */
    S16_PAT_DENSE_MLP_GATE_PROJ,
    S16_PAT_DENSE_MLP_UP_PROJ,
    S16_PAT_DENSE_MLP_DOWN_PROJ,

    /* Latent MoE Dense / Router / Shared (8 patterns x 92 layers) */
    S16_PAT_MOE_GATE_WEIGHT,
    S16_PAT_MOE_E_SCORE_CORRECTION_BIAS,
    S16_PAT_MOE_ROUTED_DOWN_PROJ,
    S16_PAT_MOE_ROUTED_NORM,
    S16_PAT_MOE_ROUTED_UP_PROJ,
    S16_PAT_MOE_SHARED_GATE_PROJ,
    S16_PAT_MOE_SHARED_UP_PROJ,
    S16_PAT_MOE_SHARED_DOWN_PROJ,

    /* Latent MoE Routed MXFP4 Experts (6 patterns x 92 layers x 896 experts) */
    S16_PAT_MOE_EXPERT_W1_PACKED,
    S16_PAT_MOE_EXPERT_W1_SCALE,
    S16_PAT_MOE_EXPERT_W3_PACKED,
    S16_PAT_MOE_EXPERT_W3_SCALE,
    S16_PAT_MOE_EXPERT_W2_PACKED,
    S16_PAT_MOE_EXPERT_W2_SCALE,

    /* Multimodal Projector PatchMergerMLPV2 (3 patterns, Shard 00095) */
    S16_PAT_MM_PROJ_0_WEIGHT,
    S16_PAT_MM_PROJ_2_WEIGHT,
    S16_PAT_MM_POST_NORM_WEIGHT,

    /* Vision Tower MoonViT3d (9 patterns: 3 global + 6 x 27 blocks, Shard 00096) */
    S16_PAT_VIT_PATCH_EMBED_PROJ,
    S16_PAT_VIT_PATCH_EMBED_POS_EMB,
    S16_PAT_VIT_FINAL_LAYERNORM,
    S16_PAT_VIT_BLOCK_NORM0,
    S16_PAT_VIT_BLOCK_NORM1,
    S16_PAT_VIT_BLOCK_WQKV,
    S16_PAT_VIT_BLOCK_WO,
    S16_PAT_VIT_BLOCK_MLP_FC0,
    S16_PAT_VIT_BLOCK_MLP_FC1,

    S16_K31_PATTERN_COUNT /* = 65 total Kimi K3.1 Pro SafeTensors patterns (53 text + 12 vision/mm) */
} s16_k31_tensor_pattern_t;

typedef enum s16_dspark_tensor_pattern_t {
    S16_DSPARK_PAT_FC_WEIGHT = 0,
    S16_DSPARK_PAT_HIDDEN_NORM_WEIGHT,
    S16_DSPARK_PAT_LAYER_INPUT_LAYERNORM,
    S16_DSPARK_PAT_LAYER_Q_PROJ,
    S16_DSPARK_PAT_LAYER_K_PROJ,
    S16_DSPARK_PAT_LAYER_V_PROJ,
    S16_DSPARK_PAT_LAYER_Q_NORM,
    S16_DSPARK_PAT_LAYER_K_NORM,
    S16_DSPARK_PAT_LAYER_O_PROJ,
    S16_DSPARK_PAT_LAYER_POST_ATTN_LAYERNORM,
    S16_DSPARK_PAT_LAYER_MLP_GATE_PROJ,
    S16_DSPARK_PAT_LAYER_MLP_UP_PROJ,
    S16_DSPARK_PAT_LAYER_MLP_DOWN_PROJ,
    S16_DSPARK_PAT_FINAL_NORM_WEIGHT,
    S16_DSPARK_PAT_MARKOV_W1_WEIGHT,
    S16_DSPARK_PAT_MARKOV_W2_WEIGHT,
    S16_DSPARK_PAT_CONFIDENCE_PROJ_WEIGHT,
    S16_DSPARK_PAT_CONFIDENCE_PROJ_BIAS,
    S16_DSPARK_PATTERN_COUNT
} s16_dspark_tensor_pattern_t;

/* Formats exact canonical SafeTensors tensor name into out_buf (returns length or <0 on invalid) */
S16_MAYBE_UNUSED static inline int s16_format_k31_tensor_name(
    s16_k31_tensor_pattern_t pat,
    int32_t layer_or_block_idx,
    int32_t expert_idx,
    char* out_buf,
    size_t cap)
{
    if (!out_buf || cap == 0u) return -1;
    const int L = (int)layer_or_block_idx;
    const int E = (int)expert_idx;
    switch (pat) {
        case S16_PAT_EMBED_TOKENS:
            return snprintf(out_buf, cap, "language_model.model.embed_tokens.weight");
        case S16_PAT_OUTPUT_ATTN_RES_NORM:
            return snprintf(out_buf, cap, "language_model.model.output_attn_res_norm.weight");
        case S16_PAT_OUTPUT_ATTN_RES_PROJ:
            return snprintf(out_buf, cap, "language_model.model.output_attn_res_proj.weight");
        case S16_PAT_FINAL_NORM:
            return snprintf(out_buf, cap, "language_model.model.norm.weight");
        case S16_PAT_LM_HEAD:
            return snprintf(out_buf, cap, "language_model.lm_head.weight");

        case S16_PAT_LAYER_INPUT_LAYERNORM:
            return snprintf(out_buf, cap, "language_model.model.layers.%d.input_layernorm.weight", L);
        case S16_PAT_LAYER_POST_ATTN_LAYERNORM:
            return snprintf(out_buf, cap, "language_model.model.layers.%d.post_attention_layernorm.weight", L);
        case S16_PAT_LAYER_SELF_ATTN_RES_NORM:
            return snprintf(out_buf, cap, "language_model.model.layers.%d.self_attention_res_norm.weight", L);
        case S16_PAT_LAYER_SELF_ATTN_RES_PROJ:
            return snprintf(out_buf, cap, "language_model.model.layers.%d.self_attention_res_proj.weight", L);
        case S16_PAT_LAYER_MLP_RES_NORM:
            return snprintf(out_buf, cap, "language_model.model.layers.%d.mlp_res_norm.weight", L);
        case S16_PAT_LAYER_MLP_RES_PROJ:
            return snprintf(out_buf, cap, "language_model.model.layers.%d.mlp_res_proj.weight", L);

        case S16_PAT_ATTN_G_PROJ:
            return snprintf(out_buf, cap, "language_model.model.layers.%d.self_attn.g_proj.weight", L);
        case S16_PAT_ATTN_O_PROJ:
            return snprintf(out_buf, cap, "language_model.model.layers.%d.self_attn.o_proj.weight", L);

        case S16_PAT_KDA_Q_PROJ:
            return snprintf(out_buf, cap, "language_model.model.layers.%d.self_attn.q_proj.weight", L);
        case S16_PAT_KDA_K_PROJ:
            return snprintf(out_buf, cap, "language_model.model.layers.%d.self_attn.k_proj.weight", L);
        case S16_PAT_KDA_V_PROJ:
            return snprintf(out_buf, cap, "language_model.model.layers.%d.self_attn.v_proj.weight", L);
        case S16_PAT_KDA_Q_CONV1D:
            return snprintf(out_buf, cap, "language_model.model.layers.%d.self_attn.q_conv1d.weight", L);
        case S16_PAT_KDA_K_CONV1D:
            return snprintf(out_buf, cap, "language_model.model.layers.%d.self_attn.k_conv1d.weight", L);
        case S16_PAT_KDA_V_CONV1D:
            return snprintf(out_buf, cap, "language_model.model.layers.%d.self_attn.v_conv1d.weight", L);
        case S16_PAT_KDA_F_A_PROJ:
            return snprintf(out_buf, cap, "language_model.model.layers.%d.self_attn.f_a_proj.weight", L);
        case S16_PAT_KDA_F_B_PROJ:
            return snprintf(out_buf, cap, "language_model.model.layers.%d.self_attn.f_b_proj.weight", L);
        case S16_PAT_KDA_B_PROJ:
            return snprintf(out_buf, cap, "language_model.model.layers.%d.self_attn.b_proj.weight", L);
        case S16_PAT_KDA_A_LOG:
            return snprintf(out_buf, cap, "language_model.model.layers.%d.self_attn.A_log", L);
        case S16_PAT_KDA_DT_BIAS:
            return snprintf(out_buf, cap, "language_model.model.layers.%d.self_attn.dt_bias", L);
        case S16_PAT_KDA_O_NORM:
            return snprintf(out_buf, cap, "language_model.model.layers.%d.self_attn.o_norm.weight", L);

        case S16_PAT_MLA_Q_A_PROJ:
            return snprintf(out_buf, cap, "language_model.model.layers.%d.self_attn.q_a_proj.weight", L);
        case S16_PAT_MLA_Q_A_LAYERNORM:
            return snprintf(out_buf, cap, "language_model.model.layers.%d.self_attn.q_a_layernorm.weight", L);
        case S16_PAT_MLA_Q_B_PROJ:
            return snprintf(out_buf, cap, "language_model.model.layers.%d.self_attn.q_b_proj.weight", L);
        case S16_PAT_MLA_KV_A_PROJ_WITH_MQA:
            return snprintf(out_buf, cap, "language_model.model.layers.%d.self_attn.kv_a_proj_with_mqa.weight", L);
        case S16_PAT_MLA_KV_A_LAYERNORM:
            return snprintf(out_buf, cap, "language_model.model.layers.%d.self_attn.kv_a_layernorm.weight", L);
        case S16_PAT_MLA_KV_B_PROJ:
            return snprintf(out_buf, cap, "language_model.model.layers.%d.self_attn.kv_b_proj.weight", L);
        case S16_PAT_DSA_WQ_B:
            return snprintf(out_buf, cap, "language_model.model.layers.%d.self_attn.indexer.wq_b.weight", L);
        case S16_PAT_DSA_WK:
            return snprintf(out_buf, cap, "language_model.model.layers.%d.self_attn.indexer.wk.weight", L);
        case S16_PAT_DSA_WEIGHTS_PROJ:
            return snprintf(out_buf, cap, "language_model.model.layers.%d.self_attn.indexer.weights_proj.weight", L);
        case S16_PAT_DSA_K_NORM_WEIGHT:
            return snprintf(out_buf, cap, "language_model.model.layers.%d.self_attn.indexer.k_norm.weight", L);
        case S16_PAT_DSA_K_NORM_BIAS:
            return snprintf(out_buf, cap, "language_model.model.layers.%d.self_attn.indexer.k_norm.bias", L);

        case S16_PAT_DENSE_MLP_GATE_PROJ:
            return snprintf(out_buf, cap, "language_model.model.layers.%d.mlp.gate_proj.weight", L);
        case S16_PAT_DENSE_MLP_UP_PROJ:
            return snprintf(out_buf, cap, "language_model.model.layers.%d.mlp.up_proj.weight", L);
        case S16_PAT_DENSE_MLP_DOWN_PROJ:
            return snprintf(out_buf, cap, "language_model.model.layers.%d.mlp.down_proj.weight", L);

        case S16_PAT_MOE_GATE_WEIGHT:
            return snprintf(out_buf, cap, "language_model.model.layers.%d.block_sparse_moe.gate.weight", L);
        case S16_PAT_MOE_E_SCORE_CORRECTION_BIAS:
            return snprintf(out_buf, cap, "language_model.model.layers.%d.block_sparse_moe.gate.e_score_correction_bias", L);
        case S16_PAT_MOE_ROUTED_DOWN_PROJ:
            return snprintf(out_buf, cap, "language_model.model.layers.%d.block_sparse_moe.routed_expert_down_proj.weight", L);
        case S16_PAT_MOE_ROUTED_NORM:
            return snprintf(out_buf, cap, "language_model.model.layers.%d.block_sparse_moe.routed_expert_norm.weight", L);
        case S16_PAT_MOE_ROUTED_UP_PROJ:
            return snprintf(out_buf, cap, "language_model.model.layers.%d.block_sparse_moe.routed_expert_up_proj.weight", L);
        case S16_PAT_MOE_SHARED_GATE_PROJ:
            return snprintf(out_buf, cap, "language_model.model.layers.%d.block_sparse_moe.shared_experts.gate_proj.weight", L);
        case S16_PAT_MOE_SHARED_UP_PROJ:
            return snprintf(out_buf, cap, "language_model.model.layers.%d.block_sparse_moe.shared_experts.up_proj.weight", L);
        case S16_PAT_MOE_SHARED_DOWN_PROJ:
            return snprintf(out_buf, cap, "language_model.model.layers.%d.block_sparse_moe.shared_experts.down_proj.weight", L);

        case S16_PAT_MOE_EXPERT_W1_PACKED:
            return snprintf(out_buf, cap, "language_model.model.layers.%d.block_sparse_moe.experts.%d.w1.weight_packed", L, E);
        case S16_PAT_MOE_EXPERT_W1_SCALE:
            return snprintf(out_buf, cap, "language_model.model.layers.%d.block_sparse_moe.experts.%d.w1.weight_scale", L, E);
        case S16_PAT_MOE_EXPERT_W3_PACKED:
            return snprintf(out_buf, cap, "language_model.model.layers.%d.block_sparse_moe.experts.%d.w3.weight_packed", L, E);
        case S16_PAT_MOE_EXPERT_W3_SCALE:
            return snprintf(out_buf, cap, "language_model.model.layers.%d.block_sparse_moe.experts.%d.w3.weight_scale", L, E);
        case S16_PAT_MOE_EXPERT_W2_PACKED:
            return snprintf(out_buf, cap, "language_model.model.layers.%d.block_sparse_moe.experts.%d.w2.weight_packed", L, E);
        case S16_PAT_MOE_EXPERT_W2_SCALE:
            return snprintf(out_buf, cap, "language_model.model.layers.%d.block_sparse_moe.experts.%d.w2.weight_scale", L, E);

        case S16_PAT_MM_PROJ_0_WEIGHT:
            return snprintf(out_buf, cap, "mm_projector.proj.0.weight");
        case S16_PAT_MM_PROJ_2_WEIGHT:
            return snprintf(out_buf, cap, "mm_projector.proj.2.weight");
        case S16_PAT_MM_POST_NORM_WEIGHT:
            return snprintf(out_buf, cap, "mm_projector.post_norm.weight");

        case S16_PAT_VIT_PATCH_EMBED_PROJ:
            return snprintf(out_buf, cap, "vision_tower.patch_embed.proj.weight");
        case S16_PAT_VIT_PATCH_EMBED_POS_EMB:
            return snprintf(out_buf, cap, "vision_tower.patch_embed.pos_emb.weight");
        case S16_PAT_VIT_FINAL_LAYERNORM:
            return snprintf(out_buf, cap, "vision_tower.encoder.final_layernorm.weight");
        case S16_PAT_VIT_BLOCK_NORM0:
            return snprintf(out_buf, cap, "vision_tower.encoder.blocks.%d.norm0.weight", L);
        case S16_PAT_VIT_BLOCK_NORM1:
            return snprintf(out_buf, cap, "vision_tower.encoder.blocks.%d.norm1.weight", L);
        case S16_PAT_VIT_BLOCK_WQKV:
            return snprintf(out_buf, cap, "vision_tower.encoder.blocks.%d.wqkv.weight", L);
        case S16_PAT_VIT_BLOCK_WO:
            return snprintf(out_buf, cap, "vision_tower.encoder.blocks.%d.wo.weight", L);
        case S16_PAT_VIT_BLOCK_MLP_FC0:
            return snprintf(out_buf, cap, "vision_tower.encoder.blocks.%d.mlp.fc0.weight", L);
        case S16_PAT_VIT_BLOCK_MLP_FC1:
            return snprintf(out_buf, cap, "vision_tower.encoder.blocks.%d.mlp.fc1.weight", L);

        default:
            return -1;
    }
}

/* Formats companion Inferact/Kimi-K3.1-Pro-DSpark SafeTensors name (optional "dspark." prefix if prefixed!=0) */
S16_MAYBE_UNUSED static inline int s16_format_dspark_tensor_name(
    s16_dspark_tensor_pattern_t pat,
    int32_t draft_layer_idx,
    int prefixed,
    char* out_buf,
    size_t cap)
{
    if (!out_buf || cap == 0u) return -1;
    const char* pfx = prefixed ? "dspark." : "";
    const int D = (int)draft_layer_idx;
    switch (pat) {
        case S16_DSPARK_PAT_FC_WEIGHT:
            return snprintf(out_buf, cap, "%sfc.weight", pfx);
        case S16_DSPARK_PAT_HIDDEN_NORM_WEIGHT:
            return snprintf(out_buf, cap, "%shidden_norm.weight", pfx);
        case S16_DSPARK_PAT_LAYER_INPUT_LAYERNORM:
            return snprintf(out_buf, cap, "%slayers.%d.input_layernorm.weight", pfx, D);
        case S16_DSPARK_PAT_LAYER_Q_PROJ:
            return snprintf(out_buf, cap, "%slayers.%d.self_attn.q_proj.weight", pfx, D);
        case S16_DSPARK_PAT_LAYER_K_PROJ:
            return snprintf(out_buf, cap, "%slayers.%d.self_attn.k_proj.weight", pfx, D);
        case S16_DSPARK_PAT_LAYER_V_PROJ:
            return snprintf(out_buf, cap, "%slayers.%d.self_attn.v_proj.weight", pfx, D);
        case S16_DSPARK_PAT_LAYER_Q_NORM:
            return snprintf(out_buf, cap, "%slayers.%d.self_attn.q_norm.weight", pfx, D);
        case S16_DSPARK_PAT_LAYER_K_NORM:
            return snprintf(out_buf, cap, "%slayers.%d.self_attn.k_norm.weight", pfx, D);
        case S16_DSPARK_PAT_LAYER_O_PROJ:
            return snprintf(out_buf, cap, "%slayers.%d.self_attn.o_proj.weight", pfx, D);
        case S16_DSPARK_PAT_LAYER_POST_ATTN_LAYERNORM:
            return snprintf(out_buf, cap, "%slayers.%d.post_attention_layernorm.weight", pfx, D);
        case S16_DSPARK_PAT_LAYER_MLP_GATE_PROJ:
            return snprintf(out_buf, cap, "%slayers.%d.mlp.gate_proj.weight", pfx, D);
        case S16_DSPARK_PAT_LAYER_MLP_UP_PROJ:
            return snprintf(out_buf, cap, "%slayers.%d.mlp.up_proj.weight", pfx, D);
        case S16_DSPARK_PAT_LAYER_MLP_DOWN_PROJ:
            return snprintf(out_buf, cap, "%slayers.%d.mlp.down_proj.weight", pfx, D);
        case S16_DSPARK_PAT_FINAL_NORM_WEIGHT:
            return snprintf(out_buf, cap, "%snorm.weight", pfx);
        case S16_DSPARK_PAT_MARKOV_W1_WEIGHT:
            return snprintf(out_buf, cap, "%smarkov_head.markov_w1.weight", pfx);
        case S16_DSPARK_PAT_MARKOV_W2_WEIGHT:
            return snprintf(out_buf, cap, "%smarkov_head.markov_w2.weight", pfx);
        case S16_DSPARK_PAT_CONFIDENCE_PROJ_WEIGHT:
            return snprintf(out_buf, cap, "%sconfidence_head.proj.weight", pfx);
        case S16_DSPARK_PAT_CONFIDENCE_PROJ_BIAS:
            return snprintf(out_buf, cap, "%sconfidence_head.proj.bias", pfx);
        default:
            return -1;
    }
}

/* Computes exact tensor count across a given S16ModelConfig checkpoint (497,340 for kimi_k31_pro) */
S16_MAYBE_UNUSED static inline uint64_t s16_count_checkpoint_tensors(const S16ModelConfig* cfg) {
    if (!cfg) return 0ULL;
    const uint64_t L = cfg->num_hidden_layers;
    const uint64_t L_kda = cfg->num_kda_layers;
    const uint64_t L_mla = cfg->num_mla_layers;
    const uint64_t L_dense = cfg->first_k_dense_replace;
    const uint64_t L_moe = (L >= L_dense) ? (L - L_dense) : 0ULL;
    const uint64_t E = cfg->num_experts;

    uint64_t total = 5ULL;              /* embed + output_attn_res_{norm,proj} + norm + lm_head */
    total += 6ULL * L;                  /* 6 layer norms & attn_res */
    total += 2ULL * L;                  /* g_proj + o_proj */
    total += 12ULL * L_kda;             /* 12 KDA tensors/layer */
    total += 11ULL * L_mla;             /* 11 MLA+DSA tensors/layer */
    total += 3ULL * L_dense;            /* gate/up/down dense MLP */
    total += 8ULL * L_moe;              /* router + latent + shared MoE dense */
    total += 6ULL * L_moe * E;          /* routed MXFP4 w1/w2/w3 packed+scale */
    if (cfg->has_vision) {
        total += 3ULL;                  /* mm_projector */
        total += 3ULL + 6ULL * (uint64_t)cfg->vt_num_hidden_layers;
    }
    return total;
}

#ifdef __cplusplus
} /* extern "C" */

#include <string>

namespace s16::pack {

inline std::string k31_tensor_name(
    s16_k31_tensor_pattern_t pat,
    int32_t layer_or_block_idx = -1,
    int32_t expert_idx = -1)
{
    char buf[S16_PACK_NAME_CAP]{};
    const int n = s16_format_k31_tensor_name(pat, layer_or_block_idx, expert_idx, buf, sizeof(buf));
    return (n > 0) ? std::string(buf, static_cast<size_t>(n)) : std::string{};
}

inline std::string dspark_tensor_name(
    s16_dspark_tensor_pattern_t pat,
    int32_t draft_layer_idx = -1,
    bool prefixed = false)
{
    char buf[S16_PACK_NAME_CAP]{};
    const int n = s16_format_dspark_tensor_name(pat, draft_layer_idx, prefixed ? 1 : 0, buf, sizeof(buf));
    return (n > 0) ? std::string(buf, static_cast<size_t>(n)) : std::string{};
}

} // namespace s16::pack
#endif

#endif /* S16_PACK_H_ */
