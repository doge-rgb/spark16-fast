#ifndef S16_CONFIG_H_
#define S16_CONFIG_H_

#include <stddef.h>
#include <stdint.h>

#ifdef __cplusplus
extern "C" {
#endif

/* ============================================================================
 * Checkpoint Provenance & Hardware Constants (NVIDIA GB10 sm_121a x 16)
 * ============================================================================ */

#define S16_KIMI_K31_REPO     "Blackfrost-Research/Kimi-K3.1-Pro-DERISKED-v2"
#define S16_KIMI_K31_REVISION "85018f0b8b8724ae033e283a58e4562b7b6e2584"
#define S16_DSPARK_REPO       "Inferact/Kimi-K3.1-Pro-DSpark"
#define S16_DSPARK_REVISION   "50f5a10c9385fb9a225c534dda8f7a1f5ae87110"

#define S16_DEFAULT_WORLD_SIZE             16u
#define S16_MAX_WORLD_SIZE                 64u
#define S16_DEFAULT_MAX_SLOTS              64u
#define S16_MAX_SLOTS                      256u
#define S16_SWITCH_ISLANDS                 2u
#define S16_NODES_PER_ISLAND               8u
#define S16_CROSS_ISLAND_LANES             8u
#define S16_PHYS_PORTS_PER_NODE            2u
#define S16_RAILS_PER_PORT                 2u
#define S16_HCAS_PER_NODE                  4u

#define S16_GB10_SM_ARCH                   121u
#define S16_GB10_NUM_SMS                   48u
#define S16_GB10_MAX_OPTIN_SMEM_BYTES      101376u      /* Hard 99.0 KiB opt-in ceiling/SM (< 128 KiB) */
#define S16_GB10_L2_CACHE_BYTES            25165824u    /* 24 MiB L2 cache */
#define S16_GB10_GPC_CLOCK_CAP_MHZ         2200u
#define S16_GB10_VRM_PACE_WARN_C           78.0f
#define S16_GB10_VRM_PACE_HOLD_C           81.5f
#define S16_GB10_VRM_COOLDOWN_RESUME_C     79.5f
#define S16_GB10_VRM_HARD_TRIP_C           85.5f
#define S16_GB10_UMA_SAFE_FLOOR_BYTES      (10ULL << 30) /* MemAvailable must exceed this after allocation */
#define S16_SPARK00_FREE_ROOT_GUARD_BYTES  (16ULL << 30)/* spark-00 ~24.4 GiB root disk guard */

/* ============================================================================
 * Kimi K3.1 Pro (DERISKED-v2) Ground-Truth Architectural Constants
 * ============================================================================ */

#define S16_K31_TOTAL_PARAMS               2780095495552ULL
#define S16_K31_ACTIVE_PARAMS              104352612352ULL
#define S16_K31_INDEXED_CHECKPOINT_BYTES   1561217377280ULL
#define S16_K31_SAFETENSORS_SHARDS         96u
#define S16_K31_TOTAL_TENSORS              497340u
#define S16_K31_MXFP4_TENSORS              494592u
#define S16_K31_DENSE_TENSORS              2748u

/* Vocabulary & XTML / Multimodal Special Token IDs (tiktoken.model) */
#define S16_K31_VOCAB_SIZE                 163840u
#define S16_K31_BASE_BPE_VOCAB             163584u
#define S16_TOK_BOS                        163584
#define S16_TOK_LEGACY_EOS                 163585
#define S16_TOK_EOS                        163586 /* <|end_of_msg|> */
#define S16_TOK_XTML_OPEN                  163587 /* <|open|> */
#define S16_TOK_XTML_CLOSE                 163588 /* <|close|> */
#define S16_TOK_XTML_SEP                   163589 /* <|sep|> */
#define S16_TOK_MEDIA_BEGIN                163602 /* <|media_begin|> */
#define S16_TOK_MEDIA_CONTENT              163603 /* <|media_content|> */
#define S16_TOK_MEDIA_END                  163604 /* <|media_end|> */
#define S16_TOK_MEDIA_PAD                  163605 /* <|media_pad|> (media_placeholder_token_id) */
#define S16_TOK_OSAGENT_MODE               163649 /* <osagent_mode> */
#define S16_TOK_UNK                        163838 /* [UNK] */
#define S16_TOK_PAD                        163839 /* pad_token_id AND DSpark mask_token_id */

/* Core Decoder Dimensions & 93-Layer Hybrid Schedule */
#define S16_K31_HIDDEN_SIZE                7168u
#define S16_K31_DENSE_INTERMEDIATE_SIZE    33792u /* Layer 0 Dense SiTU MLP */
#define S16_K31_NUM_LAYERS                 93u
#define S16_K31_NUM_KDA_LAYERS             69u
#define S16_K31_NUM_MLA_LAYERS             24u
#define S16_K31_FIRST_K_DENSE_REPLACE      1u     /* L0 Dense, L1..L92 (92 layers) Latent MoE */
#define S16_K31_MAX_POSITION_EMBEDDINGS    1048576u
#define S16_K31_VERIFIED_KV_POOL_TOKENS    1049600u
#define S16_K31_RMS_NORM_EPS               1e-5f
#define S16_K31_TIE_WORD_EMBEDDINGS        0u

/* SiTU (SoftCap-GLU) Activation: [4*tanh(g/4)*sigmoid(g)] * [25*tanh(u/25)] in (-100, +100) */
#define S16_K31_SITU_BETA                  4.0f
#define S16_K31_SITU_LINEAR_BETA           25.0f
#define S16_K31_SITU_ABS_BOUND             100.0f

/* Attention Residual Stream (AttnResidual, block=12, NB=8 snapshots, 187 sites) */
#define S16_K31_ATTN_RES_BLOCK_SIZE        12u
#define S16_K31_ATTN_RES_NUM_BLOCKS        8u
#define S16_K31_ATTN_RES_TOTAL_SITES       187u   /* 93 * 2 + 1 final output norm */

/* KDA (Kimi Delta Attention) — 69 Layers: {0..90} \ {3,7,...,87} */
#define S16_K31_KDA_NUM_HEADS              96u
#define S16_K31_KDA_HEAD_DIM               128u
#define S16_K31_KDA_PROJ_DIM               12288u
#define S16_K31_KDA_SHORT_CONV_KERNEL      4u
#define S16_K31_KDA_CONV_HISTORY_LEN       3u
#define S16_K31_KDA_FORGET_RANK            128u
#define S16_K31_KDA_GATE_LOWER_BOUND       (-5.0f)
#define S16_K31_KDA_L2_NORM_EPS            1e-6f
#define S16_K31_KDA_CHUNK_BT               64u
#define S16_K31_KDA_SUBCHUNK_BC            16u

/* Sparse-MLA + Strict-NoPE DSA Indexer — 24 Layers: [3,7,...,87, 91, 92] (consecutive 91 & 92!) */
#define S16_K31_MLA_NUM_HEADS              96u
#define S16_K31_MLA_NUM_KV_HEADS           96u
#define S16_K31_Q_LORA_RANK                1536u
#define S16_K31_KV_LORA_RANK               512u
#define S16_K31_QK_NOPE_HEAD_DIM           128u
#define S16_K31_QK_ROPE_HEAD_DIM           64u    /* Unrotated NoPE MQA channels! */
#define S16_K31_QK_HEAD_DIM                192u   /* Softmax scale = 1 / sqrt(192) */
#define S16_K31_V_HEAD_DIM                 128u
#define S16_K31_KV_A_PROJ_DIM              576u   /* 512 + 64 */
#define S16_K31_Q_B_PROJ_DIM               18432u /* 96 * 192 */
#define S16_K31_KV_B_PROJ_DIM              24576u /* 96 * (128 + 128) */
#define S16_K31_MLA_USE_NOPE               1u     /* Strict NoPE: zero RoPE, zero YaRN */
#define S16_K31_MLA_USE_OUTPUT_GATE        1u     /* Full-rank sigmoid g_proj [12288, 7168] */

#define S16_K31_DSA_INDEX_TOPK             2048u
#define S16_K31_DSA_INDEX_NUM_HEADS        32u
#define S16_K31_DSA_INDEX_HEAD_DIM         128u
#define S16_K31_DSA_INDEX_Q_DIM            4096u  /* 32 * 128 */
#define S16_K31_DSA_INDEX_ROPE_DIM         0u     /* Strict NoPE */
#define S16_K31_DSA_LAYERNORM_EPS          1e-5f  /* FP32 LayerNorm (mean+var, weight+bias) */

/* Latent Mixture-of-Experts — Layers 1..92 (92 Layers) */
#define S16_K31_NUM_EXPERTS                896u
#define S16_K31_NUM_EXPERTS_PER_TOKEN      16u    /* Exact ground truth: top_k = 16 (NOT 10!) */
#define S16_K31_NUM_SHARED_EXPERTS         2u
#define S16_K31_MOE_INTERMEDIATE_SIZE      3072u
#define S16_K31_SHARED_INTERMEDIATE_SIZE   6144u  /* 2 * 3072 */
#define S16_K31_ROUTED_EXPERT_HIDDEN_SIZE  3584u  /* Latent 3584-D routed space */
#define S16_K31_LATENT_MOE_USE_NORM        1u     /* RMSNorm(3584) AFTER cross-GPU reduction! */
#define S16_K31_MOE_RENORMALIZE            1u
#define S16_K31_ROUTED_SCALING_FACTOR      1.0f
#define S16_K31_MOE_RENORM_EPS             1e-20f
#define S16_K31_MXFP4_GROUP_SIZE           32u

/* Companion DSpark Draft Model (Inferact/Kimi-K3.1-Pro-DSpark, 62 BF16 Tensors) */
#define S16_DSPARK_NUM_TAPS                5u     /* 0-indexed target layers [75, 79, 83, 87, 91] */
#define S16_DSPARK_FUSION_IN_DIM           35840u /* 5 * 7168 */
#define S16_DSPARK_NUM_LAYERS              5u
#define S16_DSPARK_HIDDEN_SIZE             7168u
#define S16_DSPARK_INTERMEDIATE_SIZE       14336u
#define S16_DSPARK_NUM_Q_HEADS             96u
#define S16_DSPARK_NUM_KV_HEADS            16u
#define S16_DSPARK_HEAD_DIM                64u
#define S16_DSPARK_Q_PROJ_DIM              6144u  /* 96 * 64 */
#define S16_DSPARK_KV_PROJ_DIM             1024u  /* 16 * 64 */
#define S16_DSPARK_SLIDING_WINDOW          2048u
#define S16_DSPARK_ROPE_THETA              10000.0f
#define S16_DSPARK_BLOCK_SIZE              7u
#define S16_DSPARK_CHAIN_VERIFY_TOKENS     8u
#define S16_DSPARK_MAX_TREE_NODES          32u
#define S16_DSPARK_MARKOV_RANK             512u
#define S16_DSPARK_CONF_IN_DIM             7680u  /* 7168 + 512 */

/* Multimodal Vision Tower (MoonViT3d + PatchMergerMLPV2, Shards 00095..00096) */
#define S16_VIT_NUM_LAYERS                 27u
#define S16_VIT_HIDDEN_SIZE                1024u
#define S16_VIT_INTERMEDIATE_SIZE          4096u
#define S16_VIT_NUM_HEADS                  12u
#define S16_VIT_HEAD_DIM                   128u
#define S16_VIT_QKV_HIDDEN_SIZE            1536u  /* 12 * 128 != 1024: wqkv [4608, 1024], wo [1024, 1536] */
#define S16_VIT_WQKV_ROWS                  4608u  /* 3 * 1536 */
#define S16_VIT_PATCH_SIZE                 14u
#define S16_VIT_IN_CHANNELS                3u
#define S16_VIT_POS_HEIGHT                 64u
#define S16_VIT_POS_WIDTH                  64u
#define S16_VIT_POS_TIME                   4u
#define S16_VIT_NORM_EPS                   1e-6f
#define S16_VIT_ROPE_THETA                 10000.0f
#define S16_MM_MERGE_KERNEL                2u     /* 2x2 spatial merge -> 4 * vt_hidden_size */
#define S16_MM_HIDDEN_SIZE                 4096u
#define S16_MM_NORM_EPS                    1e-5f

#define S16_MAX_CONFIG_LAYERS              128u
#define S16_MAX_DSPARK_TAPS                8u

#ifdef __cplusplus
#define S16_MAYBE_UNUSED [[maybe_unused]]
#elif defined(__GNUC__) || defined(__clang__)
#define S16_MAYBE_UNUSED __attribute__((unused))
#else
#define S16_MAYBE_UNUSED
#endif

/* Exact 0-indexed MLA check for Kimi K3.1 Pro: {3, 7, ..., 87, 91, 92} */
S16_MAYBE_UNUSED static inline int s16_k31_is_mla_layer(uint32_t layer_idx) {
    if (layer_idx >= S16_K31_NUM_LAYERS) {
        return 0;
    }
    return ((layer_idx % 4u) == 3u) || (layer_idx == 92u);
}

S16_MAYBE_UNUSED static inline int s16_k31_is_kda_layer(uint32_t layer_idx) {
    if (layer_idx >= S16_K31_NUM_LAYERS) {
        return 0;
    }
    return !s16_k31_is_mla_layer(layer_idx);
}

/* ============================================================================
 * Runtime S16ModelConfig (Supports Full Kimi K3.1 Pro + mini_golden + micro_16rank)
 * ============================================================================ */

typedef struct S16ModelConfig {
    char     config_name[32];
    uint32_t vocab_size;
    uint32_t hidden_size;
    uint32_t intermediate_size;
    uint32_t num_hidden_layers;
    uint32_t num_kda_layers;
    uint32_t num_mla_layers;
    uint32_t first_k_dense_replace;
    uint32_t max_position_embeddings;

    int32_t  bos_token_id;
    int32_t  eos_token_id;
    int32_t  pad_token_id;
    int32_t  media_placeholder_token_id;
    int32_t  xtml_open_token_id;
    int32_t  xtml_close_token_id;
    int32_t  xtml_sep_token_id;
    uint32_t tie_word_embeddings;

    float    rms_norm_eps;
    float    situ_beta;
    float    situ_linear_beta;

    uint32_t attn_res_block_size;
    uint32_t attn_res_num_blocks;

    /* KDA parameters */
    uint32_t kda_num_heads;
    uint32_t kda_head_dim;
    uint32_t kda_short_conv_kernel;
    uint32_t kda_forget_rank;
    float    kda_gate_lower_bound;
    float    kda_l2_norm_eps;
    uint32_t kda_chunk_bt;
    uint32_t kda_subchunk_bc;

    /* Sparse-MLA + Strict-NoPE DSA Indexer parameters */
    uint32_t mla_num_heads;
    uint32_t mla_num_kv_heads;
    uint32_t q_lora_rank;
    uint32_t kv_lora_rank;
    uint32_t qk_nope_head_dim;
    uint32_t qk_rope_head_dim;
    uint32_t v_head_dim;
    uint32_t mla_use_nope;
    uint32_t mla_use_output_gate;

    uint32_t dsa_index_topk;
    uint32_t dsa_index_num_heads;
    uint32_t dsa_index_head_dim;
    uint32_t dsa_index_rope_dim;
    float    dsa_layernorm_eps;

    /* Latent MoE parameters */
    uint32_t num_experts;
    uint32_t num_experts_per_token;
    uint32_t num_shared_experts;
    uint32_t moe_intermediate_size;
    uint32_t shared_intermediate_size;
    uint32_t routed_expert_hidden_size;
    uint32_t latent_moe_use_norm;
    uint32_t moe_renormalize;
    float    routed_scaling_factor;
    uint32_t mxfp4_group_size;

    /* Companion DSpark parameters */
    uint32_t has_dspark;
    uint32_t dspark_num_taps;
    uint32_t dspark_tap_layers[S16_MAX_DSPARK_TAPS];
    uint32_t dspark_num_layers;
    uint32_t dspark_hidden_size;
    uint32_t dspark_intermediate_size;
    uint32_t dspark_num_q_heads;
    uint32_t dspark_num_kv_heads;
    uint32_t dspark_head_dim;
    uint32_t dspark_sliding_window;
    float    dspark_rope_theta;
    uint32_t dspark_block_size;
    uint32_t dspark_markov_rank;

    /* Multimodal MoonViT3d + PatchMergerMLPV2 parameters */
    uint32_t has_vision;
    uint32_t vt_num_hidden_layers;
    uint32_t vt_hidden_size;
    uint32_t vt_intermediate_size;
    uint32_t vt_num_attention_heads;
    uint32_t vt_qkv_hidden_size;
    uint32_t vt_patch_size;
    uint32_t vt_in_channels;
    uint32_t vt_pos_height;
    uint32_t vt_pos_width;
    uint32_t vt_pos_time;
    float    vt_norm_eps;
    float    vt_rope_theta;
    uint32_t mm_merge_kernel;
    uint32_t mm_hidden_size;
    float    mm_norm_eps;

    /* Per-layer schedule bitmap: 1 = Sparse-MLA+DSA, 0 = KDA */
    uint8_t  layer_is_mla[S16_MAX_CONFIG_LAYERS];

#ifdef __cplusplus
    constexpr bool is_mla_layer(uint32_t l) const noexcept {
        return (l < num_hidden_layers) && (layer_is_mla[l] != 0u);
    }
    constexpr bool is_kda_layer(uint32_t l) const noexcept {
        return (l < num_hidden_layers) && (layer_is_mla[l] == 0u);
    }
    constexpr bool is_dense_mlp_layer(uint32_t l) const noexcept {
        return (l < num_hidden_layers) && (l < first_k_dense_replace);
    }
    constexpr bool is_latent_moe_layer(uint32_t l) const noexcept {
        return (l < num_hidden_layers) && (l >= first_k_dense_replace);
    }
    constexpr int32_t mla_ordinal(uint32_t l) const noexcept {
        if (!is_mla_layer(l)) {
            return -1;
        }
        int32_t ord = 0;
        for (uint32_t i = 0; i < l; ++i) {
            if (layer_is_mla[i] != 0u) {
                ++ord;
            }
        }
        return ord;
    }
    constexpr int32_t kda_ordinal(uint32_t l) const noexcept {
        if (!is_kda_layer(l)) {
            return -1;
        }
        int32_t ord = 0;
        for (uint32_t i = 0; i < l; ++i) {
            if (layer_is_mla[i] == 0u) {
                ++ord;
            }
        }
        return ord;
    }
    /* AttnResidual bank snapshot rule:
     * - L=0 pre-attn initializes B[:,0] = p = x_embed (nvb: 0 -> 1).
     * - L in {block, 2*block, ...} pre-attn mixes with current nvb FIRST,
     *   then snapshots un-mixed p into B[:, nvb] and increments nvb! */
    constexpr bool writes_attn_res_bank_pre_attn(uint32_t l) const noexcept {
        return (l < num_hidden_layers) && (attn_res_block_size > 0u) &&
               ((l % attn_res_block_size) == 0u);
    }
    constexpr uint32_t attn_res_bank_slot_for_layer(uint32_t l) const noexcept {
        return (attn_res_block_size > 0u) ? (l / attn_res_block_size) : 0u;
    }
    /* Number of candidate vectors R = nvb + 1 read BEFORE any snapshot at pre-attn of layer l */
    constexpr uint32_t attn_res_read_count_pre_attn(uint32_t l) const noexcept {
        if (l == 0u || attn_res_block_size == 0u) {
            return 1u;
        }
        const uint32_t nvb_before = ((l - 1u) / attn_res_block_size) + 1u;
        return nvb_before + 1u;
    }
    /* Number of candidate vectors R = nvb + 1 read at pre-FFN of layer l */
    constexpr uint32_t attn_res_read_count_pre_ffn(uint32_t l) const noexcept {
        if (attn_res_block_size == 0u) {
            return 1u;
        }
        const uint32_t nvb_after_pre_attn = (l / attn_res_block_size) + 1u;
        return nvb_after_pre_attn + 1u;
    }
    /* Number of candidate vectors R = NB + 1 read at final output_attn_res */
    constexpr uint32_t attn_res_read_count_final() const noexcept {
        return attn_res_num_blocks + 1u;
    }
    constexpr int32_t dspark_tap_index(uint32_t l) const noexcept {
        if (!has_dspark) {
            return -1;
        }
        for (uint32_t t = 0; t < dspark_num_taps; ++t) {
            if (dspark_tap_layers[t] == l) {
                return static_cast<int32_t>(t);
            }
        }
        return -1;
    }
    constexpr uint32_t kda_proj_dim() const noexcept {
        return kda_num_heads * kda_head_dim;
    }
    constexpr uint32_t mla_qk_head_dim() const noexcept {
        return qk_nope_head_dim + qk_rope_head_dim;
    }
    constexpr uint32_t mla_kv_a_dim() const noexcept {
        return kv_lora_rank + qk_rope_head_dim;
    }
    constexpr uint32_t mla_q_b_dim() const noexcept {
        return mla_num_heads * (qk_nope_head_dim + qk_rope_head_dim);
    }
    constexpr uint32_t mla_kv_b_dim() const noexcept {
        return mla_num_heads * (qk_nope_head_dim + v_head_dim);
    }
    constexpr uint32_t mla_o_dim() const noexcept {
        return mla_num_heads * v_head_dim;
    }
    constexpr uint32_t dspark_fusion_in_dim() const noexcept {
        return dspark_num_taps * dspark_hidden_size;
    }
    constexpr uint32_t dspark_conf_in_dim() const noexcept {
        return dspark_hidden_size + dspark_markov_rank;
    }
    constexpr uint32_t mm_merged_in_dim() const noexcept {
        return vt_hidden_size * mm_merge_kernel * mm_merge_kernel;
    }

    /* Validates schedule integrity and TP/EP divisibility by world_size (e.g. W=16) */
    constexpr bool validate(uint32_t world_size) const noexcept {
        if (world_size == 0u || world_size > S16_MAX_WORLD_SIZE) return false;
        if (num_hidden_layers == 0u || num_hidden_layers > S16_MAX_CONFIG_LAYERS) return false;
        if (num_kda_layers + num_mla_layers != num_hidden_layers) return false;
        if (attn_res_block_size == 0u) return false;
        const uint32_t expected_nb =
            (num_hidden_layers + attn_res_block_size - 1u) / attn_res_block_size;
        if (attn_res_num_blocks != expected_nb) return false;

        uint32_t mla_cnt = 0u;
        for (uint32_t l = 0; l < num_hidden_layers; ++l) {
            if (layer_is_mla[l] != 0u) ++mla_cnt;
        }
        if (mla_cnt != num_mla_layers) return false;

        /* Strict NoPE invariants */
        if (mla_use_nope == 0u || dsa_index_rope_dim != 0u) return false;

        /* TP / EP divisibility checks */
        if ((vocab_size % world_size) != 0u) return false;
        if ((hidden_size % world_size) != 0u) return false;
        if ((intermediate_size % world_size) != 0u) return false;
        if ((kda_num_heads % world_size) != 0u) return false;
        if ((kda_forget_rank % world_size) != 0u) return false;
        if ((mla_num_heads % world_size) != 0u) return false;
        if ((q_lora_rank % world_size) != 0u) return false;
        if ((dsa_index_num_heads % world_size) != 0u) return false;
        if ((num_experts % world_size) != 0u) return false;
        if (world_size >= 8u && (num_experts % 8u) != 0u) return false;
        if ((shared_intermediate_size % world_size) != 0u) return false;
        if ((routed_expert_hidden_size % world_size) != 0u) return false;

        /* MXFP4 block-32 alignment (including under MoE-TP=2 half-intermediate split) */
        if (mxfp4_group_size != 32u) return false;
        if ((routed_expert_hidden_size % 32u) != 0u) return false;
        if ((moe_intermediate_size % 32u) != 0u) return false;
        if (world_size >= 2u && ((moe_intermediate_size / 2u) % 32u) != 0u) return false;

        if (has_dspark) {
            if (dspark_num_taps == 0u || dspark_num_taps > S16_MAX_DSPARK_TAPS) return false;
            for (uint32_t t = 0; t < dspark_num_taps; ++t) {
                if (dspark_tap_layers[t] >= num_hidden_layers) return false;
                if (t > 0u && dspark_tap_layers[t] <= dspark_tap_layers[t - 1u]) return false;
            }
            if ((dspark_num_q_heads % world_size) != 0u) return false;
            if ((dspark_num_kv_heads % world_size) != 0u) return false;
            if ((dspark_intermediate_size % world_size) != 0u) return false;
        }
        return true;
    }

    static constexpr S16ModelConfig kimi_k31_pro() noexcept {
        S16ModelConfig c{};
        const char nm[] = "kimi_k31_pro";
        for (size_t i = 0; i < sizeof(nm); ++i) c.config_name[i] = nm[i];

        c.vocab_size                 = S16_K31_VOCAB_SIZE;
        c.hidden_size                = S16_K31_HIDDEN_SIZE;
        c.intermediate_size          = S16_K31_DENSE_INTERMEDIATE_SIZE;
        c.num_hidden_layers          = S16_K31_NUM_LAYERS;
        c.num_kda_layers             = S16_K31_NUM_KDA_LAYERS;
        c.num_mla_layers             = S16_K31_NUM_MLA_LAYERS;
        c.first_k_dense_replace      = S16_K31_FIRST_K_DENSE_REPLACE;
        c.max_position_embeddings    = S16_K31_MAX_POSITION_EMBEDDINGS;

        c.bos_token_id               = S16_TOK_BOS;
        c.eos_token_id               = S16_TOK_EOS;
        c.pad_token_id               = S16_TOK_PAD;
        c.media_placeholder_token_id = S16_TOK_MEDIA_PAD;
        c.xtml_open_token_id         = S16_TOK_XTML_OPEN;
        c.xtml_close_token_id        = S16_TOK_XTML_CLOSE;
        c.xtml_sep_token_id          = S16_TOK_XTML_SEP;
        c.tie_word_embeddings        = S16_K31_TIE_WORD_EMBEDDINGS;

        c.rms_norm_eps               = S16_K31_RMS_NORM_EPS;
        c.situ_beta                  = S16_K31_SITU_BETA;
        c.situ_linear_beta           = S16_K31_SITU_LINEAR_BETA;

        c.attn_res_block_size        = S16_K31_ATTN_RES_BLOCK_SIZE;
        c.attn_res_num_blocks        = S16_K31_ATTN_RES_NUM_BLOCKS;

        c.kda_num_heads              = S16_K31_KDA_NUM_HEADS;
        c.kda_head_dim               = S16_K31_KDA_HEAD_DIM;
        c.kda_short_conv_kernel      = S16_K31_KDA_SHORT_CONV_KERNEL;
        c.kda_forget_rank            = S16_K31_KDA_FORGET_RANK;
        c.kda_gate_lower_bound       = S16_K31_KDA_GATE_LOWER_BOUND;
        c.kda_l2_norm_eps            = S16_K31_KDA_L2_NORM_EPS;
        c.kda_chunk_bt               = S16_K31_KDA_CHUNK_BT;
        c.kda_subchunk_bc            = S16_K31_KDA_SUBCHUNK_BC;

        c.mla_num_heads              = S16_K31_MLA_NUM_HEADS;
        c.mla_num_kv_heads           = S16_K31_MLA_NUM_KV_HEADS;
        c.q_lora_rank                = S16_K31_Q_LORA_RANK;
        c.kv_lora_rank               = S16_K31_KV_LORA_RANK;
        c.qk_nope_head_dim           = S16_K31_QK_NOPE_HEAD_DIM;
        c.qk_rope_head_dim           = S16_K31_QK_ROPE_HEAD_DIM;
        c.v_head_dim                 = S16_K31_V_HEAD_DIM;
        c.mla_use_nope               = S16_K31_MLA_USE_NOPE;
        c.mla_use_output_gate        = S16_K31_MLA_USE_OUTPUT_GATE;

        c.dsa_index_topk             = S16_K31_DSA_INDEX_TOPK;
        c.dsa_index_num_heads        = S16_K31_DSA_INDEX_NUM_HEADS;
        c.dsa_index_head_dim         = S16_K31_DSA_INDEX_HEAD_DIM;
        c.dsa_index_rope_dim         = S16_K31_DSA_INDEX_ROPE_DIM;
        c.dsa_layernorm_eps          = S16_K31_DSA_LAYERNORM_EPS;

        c.num_experts                = S16_K31_NUM_EXPERTS;
        c.num_experts_per_token      = S16_K31_NUM_EXPERTS_PER_TOKEN;
        c.num_shared_experts         = S16_K31_NUM_SHARED_EXPERTS;
        c.moe_intermediate_size      = S16_K31_MOE_INTERMEDIATE_SIZE;
        c.shared_intermediate_size   = S16_K31_SHARED_INTERMEDIATE_SIZE;
        c.routed_expert_hidden_size  = S16_K31_ROUTED_EXPERT_HIDDEN_SIZE;
        c.latent_moe_use_norm        = S16_K31_LATENT_MOE_USE_NORM;
        c.moe_renormalize            = S16_K31_MOE_RENORMALIZE;
        c.routed_scaling_factor      = S16_K31_ROUTED_SCALING_FACTOR;
        c.mxfp4_group_size           = S16_K31_MXFP4_GROUP_SIZE;

        c.has_dspark                 = 1u;
        c.dspark_num_taps            = S16_DSPARK_NUM_TAPS;
        c.dspark_tap_layers[0]       = 75u;
        c.dspark_tap_layers[1]       = 79u;
        c.dspark_tap_layers[2]       = 83u;
        c.dspark_tap_layers[3]       = 87u;
        c.dspark_tap_layers[4]       = 91u;
        c.dspark_num_layers          = S16_DSPARK_NUM_LAYERS;
        c.dspark_hidden_size         = S16_DSPARK_HIDDEN_SIZE;
        c.dspark_intermediate_size   = S16_DSPARK_INTERMEDIATE_SIZE;
        c.dspark_num_q_heads         = S16_DSPARK_NUM_Q_HEADS;
        c.dspark_num_kv_heads        = S16_DSPARK_NUM_KV_HEADS;
        c.dspark_head_dim            = S16_DSPARK_HEAD_DIM;
        c.dspark_sliding_window      = S16_DSPARK_SLIDING_WINDOW;
        c.dspark_rope_theta          = S16_DSPARK_ROPE_THETA;
        c.dspark_block_size          = S16_DSPARK_BLOCK_SIZE;
        c.dspark_markov_rank         = S16_DSPARK_MARKOV_RANK;

        c.has_vision                 = 1u;
        c.vt_num_hidden_layers       = S16_VIT_NUM_LAYERS;
        c.vt_hidden_size             = S16_VIT_HIDDEN_SIZE;
        c.vt_intermediate_size       = S16_VIT_INTERMEDIATE_SIZE;
        c.vt_num_attention_heads     = S16_VIT_NUM_HEADS;
        c.vt_qkv_hidden_size         = S16_VIT_QKV_HIDDEN_SIZE;
        c.vt_patch_size              = S16_VIT_PATCH_SIZE;
        c.vt_in_channels             = S16_VIT_IN_CHANNELS;
        c.vt_pos_height              = S16_VIT_POS_HEIGHT;
        c.vt_pos_width               = S16_VIT_POS_WIDTH;
        c.vt_pos_time                = S16_VIT_POS_TIME;
        c.vt_norm_eps                = S16_VIT_NORM_EPS;
        c.vt_rope_theta              = S16_VIT_ROPE_THETA;
        c.mm_merge_kernel            = S16_MM_MERGE_KERNEL;
        c.mm_hidden_size             = S16_MM_HIDDEN_SIZE;
        c.mm_norm_eps                = S16_MM_NORM_EPS;

        for (uint32_t l = 0; l < S16_K31_NUM_LAYERS; ++l) {
            c.layer_is_mla[l] = (((l % 4u) == 3u) || (l == 92u)) ? 1u : 0u;
        }
        return c;
    }

    /* Fast golden CPU-oracle config divisible by W=16, exercising every path:
     * - 8 layers: 5 KDA ([0,1,3,4,5]) + 3 Sparse-MLA+DSA ([2,6,7], back-to-back 6 & 7!)
     * - L0 Dense SiTU (I=1024), L1..L7 Latent MXFP4 MoE (32 experts, top-4, latent=256, inter=128)
     * - AttnRes block=3, NB=3 (bank snapshots at L0, L3, L6)
     * - DSpark 5 taps ([3,4,5,6,7]), 2 Qwen3-SWA layers, Markov(64), confidence_head
     * - MoonViT3d (2 layers, hidden=128, expanded qkv=256) + PatchMergerMLPV2 */
    static constexpr S16ModelConfig mini_golden() noexcept {
        S16ModelConfig c{};
        const char nm[] = "mini_golden";
        for (size_t i = 0; i < sizeof(nm); ++i) c.config_name[i] = nm[i];

        c.vocab_size                 = 1024u;
        c.hidden_size                = 512u;
        c.intermediate_size          = 1024u;
        c.num_hidden_layers          = 8u;
        c.num_kda_layers             = 5u;
        c.num_mla_layers             = 3u;
        c.first_k_dense_replace      = 1u;
        c.max_position_embeddings    = 4096u;

        c.bos_token_id               = 992;
        c.eos_token_id               = 994;
        c.pad_token_id               = 1023;
        c.media_placeholder_token_id = 1005;
        c.xtml_open_token_id         = 995;
        c.xtml_close_token_id        = 996;
        c.xtml_sep_token_id          = 997;
        c.tie_word_embeddings        = 0u;

        c.rms_norm_eps               = 1e-5f;
        c.situ_beta                  = 4.0f;
        c.situ_linear_beta           = 25.0f;

        c.attn_res_block_size        = 3u;
        c.attn_res_num_blocks        = 3u;

        c.kda_num_heads              = 16u;
        c.kda_head_dim               = 32u;
        c.kda_short_conv_kernel      = 4u;
        c.kda_forget_rank            = 32u;
        c.kda_gate_lower_bound       = -5.0f;
        c.kda_l2_norm_eps            = 1e-6f;
        c.kda_chunk_bt               = 64u;
        c.kda_subchunk_bc            = 16u;

        c.mla_num_heads              = 16u;
        c.mla_num_kv_heads           = 16u;
        c.q_lora_rank                = 128u;
        c.kv_lora_rank               = 64u;
        c.qk_nope_head_dim           = 32u;
        c.qk_rope_head_dim           = 16u;
        c.v_head_dim                 = 32u;
        c.mla_use_nope               = 1u;
        c.mla_use_output_gate        = 1u;

        c.dsa_index_topk             = 32u;
        c.dsa_index_num_heads        = 16u;
        c.dsa_index_head_dim         = 32u;
        c.dsa_index_rope_dim         = 0u;
        c.dsa_layernorm_eps          = 1e-5f;

        c.num_experts                = 32u;
        c.num_experts_per_token      = 4u;
        c.num_shared_experts         = 2u;
        c.moe_intermediate_size      = 128u;
        c.shared_intermediate_size   = 512u;
        c.routed_expert_hidden_size  = 256u;
        c.latent_moe_use_norm        = 1u;
        c.moe_renormalize            = 1u;
        c.routed_scaling_factor      = 1.0f;
        c.mxfp4_group_size           = 32u;

        c.has_dspark                 = 1u;
        c.dspark_num_taps            = 5u;
        c.dspark_tap_layers[0]       = 3u;
        c.dspark_tap_layers[1]       = 4u;
        c.dspark_tap_layers[2]       = 5u;
        c.dspark_tap_layers[3]       = 6u;
        c.dspark_tap_layers[4]       = 7u;
        c.dspark_num_layers          = 2u;
        c.dspark_hidden_size         = 512u;
        c.dspark_intermediate_size   = 1024u;
        c.dspark_num_q_heads         = 16u;
        c.dspark_num_kv_heads        = 16u;
        c.dspark_head_dim            = 32u;
        c.dspark_sliding_window      = 128u;
        c.dspark_rope_theta          = 10000.0f;
        c.dspark_block_size          = 7u;
        c.dspark_markov_rank         = 64u;

        c.has_vision                 = 1u;
        c.vt_num_hidden_layers       = 2u;
        c.vt_hidden_size             = 128u;
        c.vt_intermediate_size       = 512u;
        c.vt_num_attention_heads     = 16u;
        c.vt_qkv_hidden_size         = 256u;
        c.vt_patch_size              = 14u;
        c.vt_in_channels             = 3u;
        c.vt_pos_height              = 8u;
        c.vt_pos_width               = 8u;
        c.vt_pos_time                = 4u;
        c.vt_norm_eps                = 1e-6f;
        c.vt_rope_theta              = 10000.0f;
        c.mm_merge_kernel            = 2u;
        c.mm_hidden_size             = 512u;
        c.mm_norm_eps                = 1e-5f;

        c.layer_is_mla[2]            = 1u;
        c.layer_is_mla[6]            = 1u;
        c.layer_is_mla[7]            = 1u; /* back-to-back MLA */
        return c;
    }

    /* Ultra-fast 16-rank distributed simulation config divisible by W=16 AND 8-way OwnerCache:
     * - 11 layers: 3 KDA ([0, 3, 6]) + 8 Sparse-MLA+DSA ([1,2, 4,5, 7,8,9,10], consecutive!)
     *   Every one of the 8 intra-switch OwnerCache slots (pos 0..7) owns 1 MLA layer!
     * - L0 Dense SiTU, L1..L10 Latent MXFP4 MoE (16 experts, top-4, latent=64, inter=64)
     * - AttnRes block=3, NB=4 (bank snapshots at L0, L3, L6, L9)
     * - DSpark 5 taps ([6,7,8,9,10]), MoonViT3d (2 layers, patch=4) */
    static constexpr S16ModelConfig micro_16rank() noexcept {
        S16ModelConfig c{};
        const char nm[] = "micro_16rank";
        for (size_t i = 0; i < sizeof(nm); ++i) c.config_name[i] = nm[i];

        c.vocab_size                 = 512u;
        c.hidden_size                = 128u;
        c.intermediate_size          = 256u;
        c.num_hidden_layers          = 11u;
        c.num_kda_layers             = 3u;
        c.num_mla_layers             = 8u;
        c.first_k_dense_replace      = 1u;
        c.max_position_embeddings    = 2048u;

        c.bos_token_id               = 480;
        c.eos_token_id               = 482;
        c.pad_token_id               = 511;
        c.media_placeholder_token_id = 493;
        c.xtml_open_token_id         = 483;
        c.xtml_close_token_id        = 484;
        c.xtml_sep_token_id          = 485;
        c.tie_word_embeddings        = 0u;

        c.rms_norm_eps               = 1e-5f;
        c.situ_beta                  = 4.0f;
        c.situ_linear_beta           = 25.0f;

        c.attn_res_block_size        = 3u;
        c.attn_res_num_blocks        = 4u;

        c.kda_num_heads              = 16u;
        c.kda_head_dim               = 16u;
        c.kda_short_conv_kernel      = 4u;
        c.kda_forget_rank            = 16u;
        c.kda_gate_lower_bound       = -5.0f;
        c.kda_l2_norm_eps            = 1e-6f;
        c.kda_chunk_bt               = 64u;
        c.kda_subchunk_bc            = 16u;

        c.mla_num_heads              = 16u;
        c.mla_num_kv_heads           = 16u;
        c.q_lora_rank                = 64u;
        c.kv_lora_rank               = 64u;
        c.qk_nope_head_dim           = 16u;
        c.qk_rope_head_dim           = 16u;
        c.v_head_dim                 = 16u;
        c.mla_use_nope               = 1u;
        c.mla_use_output_gate        = 1u;

        c.dsa_index_topk             = 16u;
        c.dsa_index_num_heads        = 16u;
        c.dsa_index_head_dim         = 32u;
        c.dsa_index_rope_dim         = 0u;
        c.dsa_layernorm_eps          = 1e-5f;

        c.num_experts                = 16u;
        c.num_experts_per_token      = 4u;
        c.num_shared_experts         = 2u;
        c.moe_intermediate_size      = 64u;
        c.shared_intermediate_size   = 128u;
        c.routed_expert_hidden_size  = 64u;
        c.latent_moe_use_norm        = 1u;
        c.moe_renormalize            = 1u;
        c.routed_scaling_factor      = 1.0f;
        c.mxfp4_group_size           = 32u;

        c.has_dspark                 = 1u;
        c.dspark_num_taps            = 5u;
        c.dspark_tap_layers[0]       = 6u;
        c.dspark_tap_layers[1]       = 7u;
        c.dspark_tap_layers[2]       = 8u;
        c.dspark_tap_layers[3]       = 9u;
        c.dspark_tap_layers[4]       = 10u;
        c.dspark_num_layers          = 2u;
        c.dspark_hidden_size         = 128u;
        c.dspark_intermediate_size   = 256u;
        c.dspark_num_q_heads         = 16u;
        c.dspark_num_kv_heads        = 16u;
        c.dspark_head_dim            = 16u;
        c.dspark_sliding_window      = 64u;
        c.dspark_rope_theta          = 10000.0f;
        c.dspark_block_size          = 7u;
        c.dspark_markov_rank         = 32u;

        c.has_vision                 = 1u;
        c.vt_num_hidden_layers       = 2u;
        c.vt_hidden_size             = 64u;
        c.vt_intermediate_size       = 256u;
        c.vt_num_attention_heads     = 16u;
        c.vt_qkv_hidden_size         = 128u;
        c.vt_patch_size              = 4u;
        c.vt_in_channels             = 3u;
        c.vt_pos_height              = 4u;
        c.vt_pos_width               = 4u;
        c.vt_pos_time                = 2u;
        c.vt_norm_eps                = 1e-6f;
        c.vt_rope_theta              = 10000.0f;
        c.mm_merge_kernel            = 2u;
        c.mm_hidden_size             = 256u;
        c.mm_norm_eps                = 1e-5f;

        /* 8 MLA layers at [1,2, 4,5, 7,8,9,10], 3 KDA layers at [0, 3, 6] */
        c.layer_is_mla[1]            = 1u;
        c.layer_is_mla[2]            = 1u;
        c.layer_is_mla[4]            = 1u;
        c.layer_is_mla[5]            = 1u;
        c.layer_is_mla[7]            = 1u;
        c.layer_is_mla[8]            = 1u;
        c.layer_is_mla[9]            = 1u;
        c.layer_is_mla[10]           = 1u;
        return c;
    }
#endif
} S16ModelConfig;

#ifdef __cplusplus
} /* extern "C" */
#endif

#endif /* S16_CONFIG_H_ */
