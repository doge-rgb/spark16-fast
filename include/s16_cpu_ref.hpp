#ifndef S16_CPU_REF_HPP_
#define S16_CPU_REF_HPP_

#include <cstddef>
#include <cstdint>
#include <vector>

#include "s16_config.h"
#include "s16_ctrl_wire.hpp"
#include "s16_kv_state.hpp"
#include "s16_pack.h"
#include "s16_rdma.hpp"
#include "s16_types.hpp"

namespace s16::cpu_ref {

/* ============================================================================
 * Bit-Accurate / FP32-Oracle CPU Reference Kernel & Model Runner Declarations
 * (Implemented in src/cpu_ref/ — 100% pure C++20, zero GPU/NIC hardware needed)
 * ============================================================================ */

/* 1. Norms & SiTU(4.0, 25.0) SoftCap-GLU Activation */
void rmsnorm_f32(
    const float* x,
    const bf16_t* weight,
    float* out,
    uint32_t rows,
    uint32_t dim,
    float eps = S16_K31_RMS_NORM_EPS) noexcept;

void rmsnorm_bf16(
    const bf16_t* x,
    const bf16_t* weight,
    bf16_t* out,
    uint32_t rows,
    uint32_t dim,
    float eps = S16_K31_RMS_NORM_EPS) noexcept;

/* Exact FP32 LayerNorm (mean + variance, weight + bias, eps=1e-5) for DSA indexer.k_norm */
void layernorm_f32(
    const float* x,
    const float* gamma,
    const float* beta,
    float* out,
    uint32_t rows,
    uint32_t dim,
    float eps = S16_K31_DSA_LAYERNORM_EPS) noexcept;

void l2_norm_heads_f32(
    const float* x,
    float* out,
    uint32_t rows,
    uint32_t num_heads,
    uint32_t head_dim,
    float eps = S16_K31_KDA_L2_NORM_EPS) noexcept;

/* SiTU(g, u) = [beta * tanh(g / beta) * sigmoid(g)] * [linear_beta * tanh(u / linear_beta)] */
inline float situ_scalar_f32(
    float gate,
    float up,
    float beta = S16_K31_SITU_BETA,
    float linear_beta = S16_K31_SITU_LINEAR_BETA) noexcept
{
    const float sig_g = 1.0f / (1.0f + std::exp(-gate));
    const float lhs   = beta * std::tanh(gate / beta) * sig_g;
    const float rhs   = linear_beta * std::tanh(up / linear_beta);
    return lhs * rhs;
}

void situ_and_mul_bf16(
    const bf16_t* gate,
    const bf16_t* up,
    bf16_t* out,
    size_t num_elems,
    float beta = S16_K31_SITU_BETA,
    float linear_beta = S16_K31_SITU_LINEAR_BETA) noexcept;

/* 2. Attention Residual Stream (AttnResidual, block=12, NB=8)
 *    Snapshot rule: mix with current nvb FIRST, then if write_bank_snapshot==true
 *    move the un-mixed prefix into `bank[:, nvb, :]`, increment `nvb`, and clear `p`.
 *    Layer zero similarly banks the embedding and starts with an empty prefix. */
void attn_residual_init_l0_bf16(
    const bf16_t* x_embed,          /* [T, H] */
    const bf16_t* input_ln_weight,  /* [H] */
    bf16_t* out_running_prefix_p,   /* [T, H] */
    bf16_t* out_bank,               /* [T, NB, H] (writes slot 0) */
    uint32_t& out_nvb,              /* set to 1 */
    bf16_t* out_h_attn0,            /* [T, H] */
    uint32_t num_tokens,
    uint32_t hidden_size,
    uint32_t max_blocks,
    float eps = S16_K31_RMS_NORM_EPS) noexcept;

void attn_residual_aggregate_bf16(
    const bf16_t* prev_sublayer_out,/* [T, H] folded into p: p <- p + y_prev */
    bf16_t* inout_running_prefix_p, /* [T, H] */
    bf16_t* inout_bank,             /* [T, NB, H] */
    uint32_t& inout_nvb,            /* 1..NB */
    bool write_bank_snapshot_after_mix,
    const bf16_t* res_norm_weight,  /* [H] */
    const bf16_t* res_proj_weight,  /* [1, H] */
    const bf16_t* out_ln_weight,    /* [H] */
    bf16_t* out_unnormed_mixture_m, /* [T, H] optional probe, distinct from the DSpark prefix */
    bf16_t* out_normed_h_in,        /* [T, H] */
    uint32_t num_tokens,
    uint32_t hidden_size,
    uint32_t max_blocks,
    float eps = S16_K31_RMS_NORM_EPS) noexcept;

/* 3. BF16 & Block-Scaled MXFP8 x MXFP4 Reference GEMMs (Matches sm_121a m16n8k32) */
void gemm_bf16_f32(
    const bf16_t* a_row_major, /* [M, K] */
    const bf16_t* b_row_major, /* [N, K] (transposed weight W[N, K]) */
    float* c_out_f32,          /* [M, N] */
    uint32_t M,
    uint32_t N,
    uint32_t K) noexcept;

/* Column-parallel output projection. A full-width reference simulates
 * the same FP32 partials and reduction tree as TP=16. With local_shard
 * set, return the partial for a subsequent fabric reduction instead. */
void tp_output_projection_f32(
    const bf16_t* a, const bf16_t* weight, float* out,
    uint32_t rows, uint32_t cols, uint32_t width, bool local_shard,
    const bf16_t* shared_a = nullptr, const bf16_t* shared_weight = nullptr,
    uint32_t shared_width = 0u) noexcept;

void gemm_mxfp8_mxfp4_f32(
    const bf16_t* act_bf16,             /* [M, K], dynamically quantized per-32 to MXFP8 */
    const mxfp4_e2m1x2_t* wt_packed,    /* [N, K / 2] */
    const ue8m0_t* wt_scales_row_major, /* [N, K / 32] */
    float* c_out_f32,                   /* [M, N] */
    uint32_t M,
    uint32_t N,
    uint32_t K) noexcept;

/* 4. KDA (69-Layer Linear Delta Attention) Recurrent & Chunkwise WY Prefill */
void kda_short_conv1d_silu_step(
    const bf16_t* x_raw,       /* [num_nodes, P] */
    const int16_t* parent_idx, /* [num_nodes] (-1 for root reading base_conv_hist) */
    const float* conv_weight,  /* [P, 4] FP32 bias-free */
    const bf16_t* base_hist,   /* [3, P] rolling history prior to root */
    float* out_silu_f32,       /* [num_nodes, P] */
    uint32_t num_nodes,
    uint32_t proj_dim) noexcept;

/* Bounded sigmoid decay: g = -5.0 * sigmoid(exp(A_log[h]) * (a_raw[h,d] + dt_bias[h,d])) */
void kda_safe_gate_f32(
    const float* a_raw,        /* [T, H_local, D] */
    const float* a_log,        /* [H_local] FP32 */
    const float* dt_bias,      /* [H_local, D] FP32 */
    const float* b_raw,        /* [T, H_local] */
    float* out_g_log,          /* [T, H_local, D] in (-5.0, 0.0) */
    float* out_beta,           /* [T, H_local] in (0.0, 1.0) */
    uint32_t num_tokens,
    uint32_t local_heads,
    uint32_t head_dim,
    float gate_lower_bound = S16_K31_KDA_GATE_LOWER_BOUND) noexcept;

void kda_recurrent_tree_forward_f32(
    const float* q_hat,        /* [W, H_local, D] L2-normalized */
    const float* k_hat,        /* [W, H_local, D] L2-normalized */
    const float* v_conv,       /* [W, H_local, D] */
    const float* g_log,        /* [W, H_local, D] */
    const float* beta,         /* [W, H_local] */
    const int16_t* parent_idx, /* [W] (-1 = reads committed_ssm) */
    const float* committed_ssm,/* [H_local, D, D] FP32 (NOT mutated until delta-log commit!) */
    float* out_attn_f32,       /* [W, H_local, D] */
    uint32_t num_tree_nodes,
    uint32_t local_heads,
    uint32_t head_dim) noexcept;

/* Exact Chunkwise WY Parallel Prefill (B_T = 64, B_C = 16) matching recurrent step */
void kda_chunkwise_wy_prefill_f32(
    const float* q_hat,        /* [T, H_local, D] */
    const float* k_hat,        /* [T, H_local, D] */
    const float* v_conv,       /* [T, H_local, D] */
    const float* g_log,        /* [T, H_local, D] */
    const float* beta,         /* [T, H_local] */
    float* inout_ssm_state,    /* [H_local, D, D] FP32 updated across chunks */
    float* out_attn_f32,       /* [T, H_local, D] */
    uint32_t num_tokens,
    uint32_t local_heads,
    uint32_t head_dim) noexcept;

/* 5. Sparse-MLA + Strict-NoPE DSA Indexer (24 Layers, TopK = 2048, skip_rope = true) */
void dsa_indexer_nope_topk_ref(
    const bf16_t* h_in,              /* [T_q, H] */
    const bf16_t* c_q_normed,        /* [T_q, R_q] */
    const bf16_t* wq_b,              /* [H_idx * D_idx, R_q] */
    const bf16_t* wk,                /* [D_idx, H] */
    const bf16_t* weights_proj,      /* [H_idx, H] */
    const float* k_norm_gamma,       /* [D_idx] FP32 LayerNorm weight */
    const float* k_norm_beta,        /* [D_idx] FP32 LayerNorm bias */
    DsaIndexKTokenEntry* kv_index_k, /* [L_total] updated with new tokens & scanned */
    const int32_t* query_abs_pos,    /* [T_q] causal positions (or tree visibility mask) */
    int32_t* out_topk_indices,       /* [T_q, index_topk] (-1 padded when L <= index_topk) */
    uint32_t num_queries,
    uint32_t total_kv_len,
    const S16ModelConfig& cfg) noexcept;

void sparse_mla_nope_forward_ref(
    const bf16_t* h_in,              /* [T_q, H] */
    const bf16_t* q_a_proj,
    const bf16_t* q_a_ln,
    const bf16_t* q_b_proj,
    const bf16_t* kv_a_proj,
    const bf16_t* kv_a_ln,
    const bf16_t* kv_b_proj,
    const bf16_t* g_proj,
    const bf16_t* o_proj,
    MlaFp8TokenEntry* mla_kv_cache,  /* [L_total] fp8_ds_mla 656B entries */
    const int32_t* topk_indices,     /* [T_q, index_topk] */
    const int32_t* query_abs_pos,    /* [T_q] */
    bf16_t* out_attn_bf16,           /* [T_q, H] */
    uint32_t num_queries,
    const S16ModelConfig& cfg) noexcept;

/* 6. Latent MoE Router (sigmoid + noaux_tc e_score_correction_bias, Top-16, Unbiased Renorm)
 *    & Latent 3584-D MXFP8xMXFP4 Expert Execution (Reduce BEFORE routed_expert_norm!) */
struct RouterTopKSelection {
    uint16_t expert_ids[S16_K31_NUM_EXPERTS_PER_TOKEN];
    float    weights[S16_K31_NUM_EXPERTS_PER_TOKEN];
};

void moe_router_noaux_tc_ref(
    const bf16_t* h_in,              /* [T, H] */
    const bf16_t* gate_weight,       /* [E, H] BF16 */
    const float* e_score_corr_bias,  /* [E] FP32 */
    RouterTopKSelection* out_sel,    /* [T] sorted ascending expert_id after top-k tie-break */
    uint32_t num_tokens,
    const S16ModelConfig& cfg) noexcept;

/* 7. Companion DSpark Tree Drafter & Lossless Single-Pass Tree Verifiers */
struct TreeVerifyOutcome {
    uint16_t accepted_leaf_idx;
    uint32_t committed_count; /* tau in 1..W */
    uint32_t accepted_path_mask;
    int32_t  committed_tokens[kMaxWireTreeNodes];
    int32_t  bonus_token_id;
};

TreeVerifyOutcome verify_speculative_tree_ref(
    const WireTreeCmd& tree_cmd,
    const float* target_logits_f32, /* [num_nodes, vocab_size] */
    uint32_t vocab_size) noexcept;

/* 8. MoonViT3d + PatchMergerMLPV2 Vision Encoder Reference */
void moonvit3d_encode_image_ref(
    const float* rgb_norm_chw_t,     /* [T_frames, 3, H_px, W_px] */
    uint32_t temporal_frames,
    uint32_t height_px,
    uint32_t width_px,
    const void* vision_weights_view,
    bf16_t* out_visual_embeds_bf16,  /* [num_merged_tokens, hidden_size] */
    const S16ModelConfig& cfg) noexcept;

/* 9. End-to-End 1-Rank vs 16-Rank K2xK8 Distributed Lockstep Parity Harness */
struct DistributedParityReport {
    bool   passed;
    float  max_abs_logit_diff;
    float  mean_abs_logit_diff;
    bool   top1_token_exact_match;
    size_t total_rdma_bytes;
};

DistributedParityReport run_1rank_vs_16rank_parity_check(
    const S16ModelConfig& cfg,
    const int32_t* prompt_tokens,
    uint32_t prompt_len,
    uint64_t weight_init_seed = 42ULL);

} // namespace s16::cpu_ref

#endif /* S16_CPU_REF_HPP_ */
