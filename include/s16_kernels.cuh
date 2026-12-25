#ifndef S16_KERNELS_CUH_
#define S16_KERNELS_CUH_

#include <array>
#include <cstddef>
#include <cstdint>
#include <vector>

#include "s16_config.h"
#include "s16_ctrl_wire.hpp"
#include "s16_kv_state.hpp"
#include "s16_pack.h"
#include "s16_ptx_sm121.cuh"
#include "s16_rdma.hpp"
#include "s16_types.hpp"

namespace s16::kernels {

/* ============================================================================
 * 1. Shared-Memory Struct Definitions & Hard 99.0 KiB (101,376 B) Static Bounds
 *
 * Every sm_121a kernel SMEM struct is declared here so BOTH nvcc device TUs AND
 * macOS clang++ host unit tests verify `sizeof(...) <= 101,376` at compile time!
 * ============================================================================ */

inline constexpr uint32_t kMaxAttnResCandidates = 16u; /* Covers NB=8 -> R=9 with margin */
inline constexpr uint32_t kAttnResWarps         = 8u;  /* 256 threads/CTA */

struct alignas(128) AttnResFusedSmem {
    float   cand_dot[kMaxAttnResCandidates][kAttnResWarps];
    float   cand_sq[kMaxAttnResCandidates][kAttnResWarps];
    float   alpha[kMaxAttnResCandidates];
    float   norm_sq[kAttnResWarps];
    float   inv_rms;
    uint8_t pad[128 - ((sizeof(float) * (2u * kMaxAttnResCandidates * kAttnResWarps +
                                         kMaxAttnResCandidates + kAttnResWarps + 1u)) % 128u)];
};
static_assert(sizeof(AttnResFusedSmem) <= 101376, "GB10 sm_121a 99 KiB SMEM limit");

/* KDA short-conv1d + SiLU + L2Norm + kda_safe_gate SMEM */
struct alignas(128) KdaConvGateSmem {
    float warp_l2_sq[32];
    float head_inv_l2[32];
    float head_exp_alog[32];
};
static_assert(sizeof(KdaConvGateSmem) <= 101376, "GB10 sm_121a 99 KiB SMEM limit");

/* KDA Persistent Warp-Tiled FP32 [128, 128] Delta-Log Replay Tree-Verify SMEM:
 * Holds active [128, 128] FP32 state S (XOR-swizzled for 0 bank conflicts) + all W<=32
 * tree nodes' L2-normed k_hat and precomputed exp(g_log) for 0-DRAM fork replay! */
struct alignas(128) KdaTreeVerifySmem {
    float   sm_S[S16_K31_KDA_HEAD_DIM][S16_K31_KDA_HEAD_DIM];          /* 65,536 B */
    float   sm_k_hat[S16_DSPARK_MAX_TREE_NODES][S16_K31_KDA_HEAD_DIM]; /* 16,384 B */
    float   sm_exp_g[S16_DSPARK_MAX_TREE_NODES];                       /* per-step scratch hdr */
    float   sm_q_cur[S16_K31_KDA_HEAD_DIM];                            /*    512 B */
    float   sm_v_cur[S16_K31_KDA_HEAD_DIM];                            /*    512 B */
    float   sm_expg_cur[S16_K31_KDA_HEAD_DIM];                         /*    512 B */
    float   sm_beta[S16_DSPARK_MAX_TREE_NODES];                        /*    128 B */
    int16_t sm_parent[S16_DSPARK_MAX_TREE_NODES];                      /*     64 B */
};
static_assert(sizeof(KdaTreeVerifySmem) <= 101376, "GB10 sm_121a 99 KiB SMEM limit");

/* KDA Chunkwise WY Parallel Prefill (B_T = 64, B_C = 16) SMEM */
struct alignas(128) KdaChunkWySmem {
    float sm_gamma[S16_K31_KDA_CHUNK_BT][S16_K31_KDA_HEAD_DIM]; /* 32,768 B */
    float sm_A[S16_K31_KDA_CHUNK_BT][S16_K31_KDA_CHUNK_BT];     /* 16,384 B */
    float sm_Twy[S16_K31_KDA_CHUNK_BT][S16_K31_KDA_CHUNK_BT];   /* 16,384 B */
    float sm_Aqk[S16_K31_KDA_CHUNK_BT][S16_K31_KDA_CHUNK_BT];   /* 16,384 B */
    float sm_tile[S16_K31_KDA_CHUNK_BT][32];                    /*  8,192 B */
};
static_assert(sizeof(KdaChunkWySmem) <= 101376, "GB10 sm_121a 99 KiB SMEM limit");

/* Strict-NoPE DSA Indexer MQA m16n8k32 Scorer & 2-Pass Radix Top-2048 Selector SMEM */
struct alignas(128) DsaMqaScorerSmem {
    uint8_t q_fp8[S16_K31_DSA_INDEX_NUM_HEADS][S16_K31_DSA_INDEX_HEAD_DIM]; /* 4,096 B */
    float   q_scale[S16_K31_DSA_INDEX_NUM_HEADS];                           /*   128 B */
    float   w_head[S16_K31_DSA_INDEX_NUM_HEADS];                            /*   128 B */
    uint8_t k_fp8[64][S16_K31_DSA_INDEX_HEAD_DIM];                          /* 8,192 B */
    float   k_scale[64];                                                    /*   256 B */
    float   tile_scores[S16_K31_DSA_INDEX_NUM_HEADS][64];                   /* 8,192 B */
};
static_assert(sizeof(DsaMqaScorerSmem) <= 101376, "GB10 sm_121a 99 KiB SMEM limit");

struct alignas(128) DsaRadixTopKSmem {
    static constexpr uint32_t kRadixBins = 2048u;
    uint32_t hist[kRadixBins];     /* 8,192 B */
    uint32_t sub_hist[kRadixBins]; /* 8,192 B */
    uint32_t pivot_bin;
    uint32_t count_above;
    uint32_t pivot_key;
    uint32_t out_cursor;
};
static_assert(sizeof(DsaRadixTopKSmem) <= 101376, "GB10 sm_121a 99 KiB SMEM limit");

/* Matrix-Absorbed Strict-NoPE Sparse-MLA Split-K=8 FlashDecoding SMEM */
inline constexpr uint32_t kMlaSplitK = 8u;

struct alignas(128) SparseMlaSplitKSmem {
    float q_abs[8][S16_K31_KV_A_PROJ_DIM];      /* up to 8 local heads x 576 F32 = 18,432 B */
    float kv_lat[16][S16_K31_KV_A_PROJ_DIM];    /* 16 dequantized KV tokens x 576 = 36,864 B */
    float scores[8][16];                        /*   512 B */
    float m_max[8];                             /*    32 B */
    float l_sum[8];                             /*    32 B */
};
static_assert(sizeof(SparseMlaSplitKSmem) <= 101376, "GB10 sm_121a 99 KiB SMEM limit");

/* Single-CTA Canonical noaux_tc Top-16 Router + CSR + 4-Bucket LPT Sorter SMEM */
struct alignas(128) MoeRouterCsr1CtaSmem {
    float    probs[S16_K31_NUM_EXPERTS];          /* 3,584 B */
    float    biased_scores[S16_K31_NUM_EXPERTS];  /* 3,584 B */
    uint32_t expert_counts[S16_K31_NUM_EXPERTS];  /* 3,584 B */
    uint32_t expert_offsets[S16_K31_NUM_EXPERTS + 1u]; /* 3,588 B */
    uint32_t expert_cursors[S16_K31_NUM_EXPERTS]; /* 3,584 B */
    uint16_t bucket_lists[4][S16_K31_NUM_EXPERTS];/* 7,168 B */
    uint32_t bucket_counts[4];                    /*    16 B */
    float    warp_partial[32];                    /*   128 B */
};
static_assert(sizeof(MoeRouterCsr1CtaSmem) <= 101376, "GB10 sm_121a 99 KiB SMEM limit");

/* 144-CTA LPT Grouped MXFP8 x MXFP4 W13+SiTU+Quant & W2 SMEM (M_TILE = 32, K_STEP = 128) */
struct alignas(128) MoeLptMxfp4TileSmem {
    static constexpr uint32_t kMTile = 32u;
    static constexpr uint32_t kKStep = 128u;
    uint8_t  sm_act_fp8[kMTile][kKStep]; /* 4,096 B */
    uint8_t  sm_act_sfa[kMTile][4];      /*   128 B */
    int32_t  sm_token_rows[kMTile];      /*   128 B */
    int32_t  sm_topk_slots[kMTile];      /*   128 B */
    float    sm_weights[kMTile];         /*   128 B */
    float    sm_epi_situ[kMTile][32];    /* 4,096 B (for block-32 MXFP8 epilogue quant!) */
    uint32_t task_idx;
};
static_assert(sizeof(MoeLptMxfp4TileSmem) <= 101376, "GB10 sm_121a 99 KiB SMEM limit");

/* BF16 / MXFP8 2D-TMA Double-Buffered Dense & shared_experts GEMM SMEM (64x64x64 x 2 stages) */
struct alignas(128) DenseGemmTma2StageSmem {
    alignas(128) uint8_t stage_a[2][64 * 128]; /* 16,384 B (64x64 BF16 or 64x128 FP8) */
    alignas(128) uint8_t stage_b[2][64 * 128]; /* 16,384 B */
    uint32_t stage_sfa[2][64];                 /*    512 B */
    uint32_t stage_sfb[2][64];                 /*    512 B */
    uint64_t mbar_full[2];                     /*     16 B */
    uint64_t mbar_empty[2];                    /*     16 B */
};
static_assert(sizeof(DenseGemmTma2StageSmem) <= 101376, "GB10 sm_121a 99 KiB SMEM limit");

/* 2-Stage 4-Bit Cauchy-Schwarz Certified LM Head SMEM (M_TILE <= 16, K_CHUNK = 256) */
struct alignas(128) CertifiedLmHeadSmem {
    uint8_t  x_fp8[16][256];      /* 4,096 B */
    uint8_t  x_sfa[16][8];        /*   128 B */
    uint16_t x_bf16[16][256];     /* 8,192 B */
    float    best_scores[16][32]; /* 2,048 B */
    int32_t  best_ids[16][32];    /* 2,048 B */
};
static_assert(sizeof(CertifiedLmHeadSmem) <= 101376, "GB10 sm_121a 99 KiB SMEM limit");

/* DSpark 5-Layer Qwen3-SWA-2048 Block-7 GQA & MoonViT3d 2D-RoPE ViT SMEM */
struct alignas(128) DsparkSwaGqaSmem {
    float q_heads[6][7][S16_DSPARK_HEAD_DIM]; /* 6 Q heads/KV head x 7 block toks x 64 = 10,752 B */
    float k_tile[32][S16_DSPARK_HEAD_DIM];    /* 8,192 B */
    float v_tile[32][S16_DSPARK_HEAD_DIM];    /* 8,192 B */
    float scores[6][7][32];                   /* 5,376 B */
};
static_assert(sizeof(DsparkSwaGqaSmem) <= 101376, "GB10 sm_121a 99 KiB SMEM limit");

struct alignas(128) MoonVit2dRopeAttnSmem {
    float q_tile[16][S16_VIT_HEAD_DIM]; /* 8,192 B */
    float k_tile[16][S16_VIT_HEAD_DIM]; /* 8,192 B */
    float v_tile[16][S16_VIT_HEAD_DIM]; /* 8,192 B */
    float s_tile[16][16];               /* 1,024 B */
};
static_assert(sizeof(MoonVit2dRopeAttnSmem) <= 101376, "GB10 sm_121a 99 KiB SMEM limit");

/* ============================================================================
 * 2. Kernel SMEM Audit Descriptor & Launch / VMM / Graph Planners (Host + CUDA)
 * ============================================================================ */

struct KernelSmemSpec {
    const char* kernel_name;
    const char* source_file;
    size_t      smem_bytes;
    uint32_t    threads_per_cta;
    uint32_t    default_grid_ctas;
};

const std::vector<KernelSmemSpec>& query_all_sm121_kernel_smem_specs();

struct MoeLptSchedulePlan {
    uint32_t num_active_experts = 0u;
    uint32_t bucket_counts[4]{}; /* [0]: >=9, [1]: 5..8, [2]: 2..4, [3]: 1 */
    uint32_t persistent_ctas    = sm121::kLptPersistentMoeCtas; /* 144 */
    uint32_t total_w13_tiles    = 0u;
    uint32_t total_w2_tiles     = 0u;
};

MoeLptSchedulePlan plan_moe_lpt_schedule(
    const uint32_t* expert_token_counts,
    uint32_t num_local_experts,
    uint32_t moe_inter_local,
    uint32_t latent_dim,
    std::vector<uint16_t>* out_lpt_expert_order = nullptr);

struct VmmSlabPlan {
    size_t reserved_va_bytes;
    size_t mapped_physical_bytes;
    size_t num_2mb_slabs;
};

constexpr VmmSlabPlan plan_elastic_vmm_kv(
    const S16ModelConfig& cfg,
    uint32_t max_pool_tokens,
    uint32_t active_allocated_pages,
    uint32_t owner_ways = 8u) noexcept
{
    const auto geom = OwnerCacheGeometry::from_config(cfg, owner_ways);
    const size_t max_pages = (static_cast<size_t>(max_pool_tokens) + kKvPageTokens - 1u) / kKvPageTokens;
    const size_t raw_max = max_pages * geom.bytes_per_page_per_gpu;
    const size_t res_va =
        ((raw_max + kVmmGranularityBytes - 1u) / kVmmGranularityBytes) * kVmmGranularityBytes;
    const size_t raw_active = static_cast<size_t>(active_allocated_pages) * geom.bytes_per_page_per_gpu;
    const size_t mapped =
        ((raw_active + kVmmGranularityBytes - 1u) / kVmmGranularityBytes) * kVmmGranularityBytes;
    return VmmSlabPlan{res_va, mapped, mapped / kVmmGranularityBytes};
}

/* ============================================================================
 * 3. Host-Callable 4-Bit Cauchy-Schwarz Certified LM Head & Tile Emulators
 * ============================================================================ */

struct CertifiedLmHead4BitPack {
    uint32_t                   vocab_rows = 0u;
    uint32_t                   hidden_dim = 0u;
    std::vector<mxfp4_e2m1x2_t> wt_packed;      /* [V, H / 2] */
    std::vector<ue8m0_t>       wt_scales_rm;    /* [V, H / 32] */
    std::vector<ue8m0_t>       wt_scales_sf;    /* SfAtom32x4 swizzled */
    std::vector<float>         w_tilde_l2_up;   /* [V] upper-bounded ||w_tilde||_2 */
    std::vector<float>         w_resid_l2_up;   /* [V] upper-bounded ||w - w_tilde||_2 */
};

struct CertifiedLmHeadResult {
    int32_t  best_vocab_id  = -1;
    float    exact_logit    = -std::numeric_limits<float>::infinity();
    uint32_t survivors_eval = 0u; /* Stage-2 exact BF16 rows evaluated */
    uint32_t pruned_rows    = 0u; /* Provably pruned rows (0-ULP safe!) */
};

void build_certified_lmhead_4bit_pack(
    const bf16_t* lm_head_bf16, /* [V, H] */
    uint32_t vocab_rows,
    uint32_t hidden_dim,
    CertifiedLmHead4BitPack& out_pack);

void run_certified_lmhead_2stage_emul(
    const bf16_t* x_bf16,              /* [M, H] */
    const bf16_t* lm_head_bf16,        /* [V, H] exact weights for Stage-2 survivors */
    const CertifiedLmHead4BitPack& pack,
    uint32_t M,
    CertifiedLmHeadResult* out_results /* [M] */);

/* Tiled GEMM emulators exercising exact 32-lane m16n8k32 / m16n8k16 register packing */
void emulate_tiled_gemm_mxfp8_mxfp4_sfatom(
    const bf16_t* act_bf16,             /* [M, K] */
    const mxfp4_e2m1x2_t* wt_packed,    /* [N, K / 2] */
    const ue8m0_t* wt_scales_sfatom,    /* SfAtom32x4 swizzled [padded(N), padded(K/32)] */
    float* out_f32,                     /* [M, N] */
    uint32_t M,
    uint32_t N,
    uint32_t K);

void emulate_tiled_gemm_mxfp8_mxfp4_hybrid_inline(
    const bf16_t* act_bf16,                  /* [M, K] */
    const mxfp4_e2m1x2_t* wt_packed,         /* [N, K / 2] */
    const uint8_t* hybrid_scale_blob,        /* Hybrid 1b/2b/raw row stream */
    const uint32_t* hybrid_row_offsets,      /* [N] byte offsets into hybrid_scale_blob */
    const InlineW2ScaleDesc* inline_descs,   /* optional [N] 32-bit inline descriptors */
    float* out_f32,                          /* [M, N] */
    uint32_t M,
    uint32_t N,
    uint32_t K);

void emulate_tiled_gemm_mxfp8_mxfp8_sfatom(
    const bf16_t* a_bf16,               /* [M, K] dynamically quantized per-32 to MXFP8 */
    const bf16_t* b_bf16,               /* [N, K] quantized per-32 to MXFP8 + SfAtom32x4 */
    float* out_f32,                     /* [M, N] */
    uint32_t M,
    uint32_t N,
    uint32_t K);

void emulate_tiled_gemm_bf16_m16n8k16(
    const bf16_t* a_bf16,               /* [M, K] */
    const bf16_t* b_bf16,               /* [N, K] */
    float* out_f32,                     /* [M, N] */
    uint32_t M,
    uint32_t N,
    uint32_t K);

/* Host-emulated KDA Delta-Log Replay Tree-Verify + Accepted-Path Commit + Chunk-64 WY */
void emulate_kda_delta_log_tree_verify_and_commit(
    const float* q_hat,             /* [W, H_local, D] */
    const float* k_hat,             /* [W, H_local, D] */
    const float* v_conv,            /* [W, H_local, D] */
    const float* g_log,             /* [W, H_local, D] */
    const float* beta,              /* [W, H_local] */
    const bf16_t* raw_qkv,          /* [W, H_local, 3, D] */
    const int16_t* parent_idx,      /* [W] */
    float* inout_committed_ssm,     /* [H_local, D, D] mutated ONLY on commit! */
    bf16_t* inout_committed_conv,   /* [H_local, 3, 3, D] mutated ONLY on commit! */
    float* out_verify_attn_f32,     /* [W, H_local, D] */
    const uint16_t* accepted_path,  /* [tau] */
    uint32_t tau,
    uint32_t num_tree_nodes,
    uint32_t local_heads,
    uint32_t head_dim);

void emulate_kda_chunk_wy_prefill(
    const float* q_hat,        /* [T, H_local, D] */
    const float* k_hat,        /* [T, H_local, D] */
    const float* v_conv,       /* [T, H_local, D] */
    const float* g_log,        /* [T, H_local, D] */
    const float* beta,         /* [T, H_local] */
    float* inout_ssm_state,    /* [H_local, D, D] */
    float* out_attn_f32,       /* [T, H_local, D] */
    uint32_t num_tokens,
    uint32_t local_heads,
    uint32_t head_dim);

/* Host-emulated Fused 9-Candidate AttnResidual (Mix-BEFORE-Snapshot!) + RMSNorm + MXFP8 */
void emulate_attn_res_fused_aggregate(
    const bf16_t* prev_sublayer_out,
    bf16_t* inout_running_p,
    bf16_t* inout_bank,
    uint32_t& inout_nvb,
    bool write_bank_snapshot_after,
    const bf16_t* res_norm_weight,
    const bf16_t* res_proj_weight,
    const bf16_t* out_ln_weight,
    bf16_t* out_dspark_tap,
    bf16_t* out_normed_bf16,
    fp8_e4m3_t* out_normed_fp8,
    ue8m0_t* out_normed_sfatom,
    uint32_t num_tokens,
    uint32_t hidden_size,
    uint32_t max_blocks,
    float eps = S16_K31_RMS_NORM_EPS);

/* Host-emulated Single-CTA Canonical noaux_tc Top-16 Router + Unbiased Renorm + LPT CSR */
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
    uint32_t local_expert_begin,
    uint32_t num_local_experts,
    float routed_scaling_factor = S16_K31_ROUTED_SCALING_FACTOR);

/* ============================================================================
 * 4. Native CUDA sm_121a Kernel & Runtime Launchers
 *    Guarded by `#if S16_CUDA_DEVICE_COMPILATION` (`__CUDACC__` or host full-AST check)
 * ============================================================================ */

#if S16_CUDA_DEVICE_COMPILATION

/* 4.1 kernels/s16_attn_res_norm.cu */
cudaError_t launch_attn_res_init_l0(
    const bf16_t* d_x_embed,
    const bf16_t* d_input_ln_weight,
    bf16_t* d_out_running_p,
    bf16_t* d_out_bank,
    bf16_t* d_out_h_attn0_bf16,
    fp8_e4m3_t* d_out_h_attn0_fp8,    /* optional dynamic MXFP8 */
    ue8m0_t* d_out_h_attn0_sfatom,    /* optional SfAtom32x4 scales */
    uint32_t num_tokens,
    uint32_t hidden_size,
    uint32_t max_blocks,
    float eps,
    bool enable_pdl,
    cudaStream_t stream);

cudaError_t launch_attn_res_fused_aggregate(
    const bf16_t* d_prev_sublayer_out,
    bf16_t* d_inout_running_p,
    bf16_t* d_inout_bank,
    uint32_t current_nvb,             /* mix with current_nvb FIRST */
    bool write_bank_snapshot_after,   /* snapshot un-mixed p into bank[:, current_nvb] AFTER mix! */
    const bf16_t* d_res_norm_weight,
    const bf16_t* d_res_proj_weight,
    const bf16_t* d_out_ln_weight,
    bf16_t* d_out_dspark_tap,         /* optional un-normed mixture tap target [76,80,84,88,92] */
    bf16_t* d_out_normed_bf16,
    fp8_e4m3_t* d_out_normed_fp8,     /* optional block-32 dynamic MXFP8 */
    ue8m0_t* d_out_normed_scales_rm,  /* optional row-major UE8M0 scales */
    ue8m0_t* d_out_normed_sfatom,     /* optional SfAtom32x4 UE8M0 scales */
    uint32_t num_tokens,
    uint32_t hidden_size,
    uint32_t max_blocks,
    float eps,
    bool enable_pdl,
    cudaStream_t stream);

/* 4.2 kernels/s16_kda_sm121.cu */
cudaError_t launch_kda_fused_conv_silu_l2_gate(
    const bf16_t* d_q_raw,
    const bf16_t* d_k_raw,
    const bf16_t* d_v_raw,
    const int16_t* d_parent_idx,      /* nullptr for linear prefill, [W] for tree verify */
    const float* d_q_conv_w,          /* [P_local, 4] FP32 */
    const float* d_k_conv_w,          /* [P_local, 4] FP32 */
    const float* d_v_conv_w,          /* [P_local, 4] FP32 */
    const bf16_t* d_base_conv_hist,   /* [3 (q,k,v), 3, P_local] */
    const bf16_t* d_a_raw_bf16,
    const float* d_a_log_f32,         /* [H_local] FP32 */
    const float* d_dt_bias_f32,       /* [H_local, D] FP32 */
    const bf16_t* d_b_raw_bf16,       /* [T, H_local] */
    float* d_out_q_hat,
    float* d_out_k_hat,
    float* d_out_v_conv,
    float* d_out_g_log,
    float* d_out_beta,
    uint32_t num_nodes,
    uint32_t local_heads,
    uint32_t head_dim,
    float l2_eps,
    float gate_lower_bound,
    cudaStream_t stream);

cudaError_t launch_kda_delta_log_tree_verify(
    const float* d_q_hat,
    const float* d_k_hat,
    const float* d_v_conv,
    const float* d_g_log,
    const float* d_beta,
    const int16_t* d_parent_idx,      /* [num_slots, W] or [W] */
    const float* d_committed_ssm,     /* [num_slots, H_local, D, D] (READ-ONLY!) */
    float* d_out_attn_f32,            /* [num_slots * W, H_local, D] */
    bf16_t* d_out_delta_k_bf16,       /* compact delta log: k_hat BF16 */
    bf16_t* d_out_delta_v_bf16,       /* compact delta log: v BF16 */
    bf16_t* d_out_delta_g_bf16,       /* compact delta log: g BF16 */
    float* d_out_delta_beta_f32,      /* compact delta log: beta F32 */
    uint32_t num_active_slots,
    uint32_t num_tree_nodes,
    uint32_t local_heads,
    uint32_t head_dim,
    cudaStream_t stream);

cudaError_t launch_kda_delta_log_commit_69cta(
    float* d_inout_committed_ssm,     /* [69, max_slots, H_local, D, D] */
    bf16_t* d_inout_committed_conv,   /* [69, max_slots, 3, 3, H_local * D] */
    const bf16_t* d_delta_k_bf16,     /* [69, pool_rows, H_local, D] */
    const bf16_t* d_delta_v_bf16,
    const bf16_t* d_delta_g_bf16,
    const float* d_delta_beta_f32,    /* [69, pool_rows, H_local] */
    const bf16_t* d_raw_qkv_bf16,     /* [69, pool_rows, 3, H_local * D] */
    const int32_t* d_commit_slots,    /* [num_commits] */
    const uint32_t* d_base_rows,      /* [num_commits] */
    const uint16_t* d_accepted_paths, /* [num_commits, 32] */
    const uint32_t* d_accepted_taus,  /* [num_commits] */
    uint32_t num_kda_layers,
    uint32_t max_slots,
    uint32_t pool_rows,
    uint32_t num_commits,
    uint32_t local_heads,
    uint32_t head_dim,
    cudaStream_t stream);

cudaError_t launch_kda_chunk_wy_prefill(
    const float* d_q_hat,
    const float* d_k_hat,
    const float* d_v_conv,
    const float* d_g_log,
    const float* d_beta,
    float* d_inout_ssm_state,
    float* d_out_attn_f32,
    uint32_t num_tokens,
    uint32_t local_heads,
    uint32_t head_dim,
    cudaStream_t stream);

cudaError_t launch_kda_fused_rmsnorm_gated(
    const float* d_attn_f32,
    const bf16_t* d_g_out_bf16,
    const float* d_o_norm_weight_f32,
    bf16_t* d_out_bf16,
    uint32_t num_tokens,
    uint32_t local_heads,
    uint32_t head_dim,
    float eps,
    cudaStream_t stream);

/* 4.3 kernels/s16_sparse_mla_dsa_sm121.cu */
cudaError_t launch_dsa_indexer_strict_nope(
    const bf16_t* d_q_idx_bf16,       /* [T_q, H_idx, D_idx] */
    const bf16_t* d_k_raw_bf16,       /* [T_q, D_idx] */
    const bf16_t* d_w_raw_bf16,       /* [T_q, H_idx] */
    const float* d_k_norm_gamma,      /* [D_idx] FP32 LayerNorm weight */
    const float* d_k_norm_beta,       /* [D_idx] FP32 LayerNorm bias */
    DsaIndexKTokenEntry* d_index_k_pool,
    const int32_t* d_write_kv_slots,  /* [T_q] physical token indices to write */
    const uint32_t* d_page_table,     /* [num_pages] physical page IDs */
    const int32_t* d_query_abs_pos,   /* [T_q] */
    float* d_scores_scratch,          /* [T_q, total_kv_len] */
    int32_t* d_out_topk_indices,      /* [T_q, index_topk] */
    uint32_t num_queries,
    uint32_t total_kv_len,
    uint32_t index_num_heads,
    uint32_t index_head_dim,
    uint32_t index_topk,
    float layernorm_eps,
    cudaStream_t stream);

cudaError_t launch_sparse_mla_strict_nope_decode(
    const bf16_t* d_q_nope_pe_bf16,   /* [T_q, H_local, 192] */
    const bf16_t* d_kv_a_raw_bf16,    /* [T_q, 576] (nullptr if KV already written) */
    const bf16_t* d_kv_a_ln_weight,   /* [512] */
    const bf16_t* d_w_kc_bf16,        /* [H_local, 128, 512] */
    const bf16_t* d_w_vc_bf16,        /* [H_local, 128, 512] */
    const bf16_t* d_g_out_bf16,       /* [T_q, H_local, 128] */
    MlaFp8TokenEntry* d_mla_kv_pool,
    const int32_t* d_write_kv_slots,
    const int32_t* d_topk_indices,    /* [T_q, index_topk] */
    const int32_t* d_query_abs_pos,
    float* d_splitk_scratch,          /* [T_q, H_local, kMlaSplitK, 514] */
    bf16_t* d_out_gated_bf16,         /* [T_q, H_local, 128] */
    uint32_t num_queries,
    uint32_t local_heads,
    uint32_t kv_lora_rank,
    uint32_t qk_nope_dim,
    uint32_t qk_pe_dim,
    uint32_t v_head_dim,
    uint32_t index_topk,
    float rms_eps,
    cudaStream_t stream);

/* 4.4 kernels/s16_latent_moe_mxfp4_sm121.cu */
cudaError_t launch_moe_router_topk16_lpt_csr(
    const bf16_t* d_h_in,
    const bf16_t* d_gate_weight,
    const float* d_e_score_corr_bias,
    uint16_t* d_out_topk_ids,         /* [M, top_k] ascending expert_id */
    float* d_out_topk_weights,        /* [M, top_k] unbiased renormalized */
    int32_t* d_out_expert_offsets,    /* [E_local + 1] */
    int32_t* d_out_expert_rows,       /* [M * top_k] */
    int32_t* d_out_expert_kslots,     /* [M * top_k] */
    float* d_out_expert_rweights,     /* [M * top_k] */
    uint16_t* d_out_lpt_active_exps,  /* [E_local] LPT 4-bucket sorted */
    uint32_t* d_out_num_active_exps,  /* [1] */
    uint32_t num_tokens,
    uint32_t hidden_size,
    uint32_t num_experts,
    uint32_t top_k,
    uint32_t local_expert_begin,
    uint32_t num_local_experts,
    float routed_scaling_factor,
    cudaStream_t stream);

cudaError_t launch_moe_lpt144_mxfp8_mxfp4_grouped(
    const fp8_e4m3_t* d_z_in_fp8,     /* [M, 3584] */
    const ue8m0_t* d_z_in_scales_rm,  /* [M, 3584/32] */
    const int32_t* d_expert_offsets,
    const int32_t* d_expert_rows,
    const int32_t* d_expert_kslots,
    const float* d_expert_rweights,
    const uint16_t* d_lpt_active_exps,
    const uint32_t* d_num_active_exps,
    const mxfp4_e2m1x2_t* d_w13_packed,/* [E_local, 2*I_local, 3584/2] */
    const ue8m0_t* d_w13_sfatom,      /* SfAtom32x4 or nullptr if hybrid */
    const uint8_t* d_w13_hybrid_blob,
    const uint32_t* d_w13_hybrid_offs,
    const mxfp4_e2m1x2_t* d_w2_packed,/* [E_local, 3584, I_local/2] */
    const ue8m0_t* d_w2_sfatom,
    const uint8_t* d_w2_hybrid_blob,
    const uint32_t* d_w2_hybrid_offs,
    const InlineW2ScaleDesc* d_w2_inline_descs,
    fp8_e4m3_t* d_inter_fp8_scratch,  /* [M * top_k, I_local] */
    ue8m0_t* d_inter_scales_scratch,  /* [M * top_k, I_local/32] */
    bf16_t* d_pair_out_scratch,       /* [M, top_k, 3584] 128B aligned */
    uint32_t* d_work_counters,        /* [2] zeroed atomic counters for W13 & W2 */
    float* d_out_latent_partial_f32,  /* [M, 3584] reduced BEFORE routed_expert_norm! */
    uint32_t num_tokens,
    uint32_t top_k,
    uint32_t latent_dim,
    uint32_t moe_inter_local,
    cudaStream_t stream);

/* Strictly AFTER cross-GPU 3584-D latent reduction! */
cudaError_t launch_moe_post_combine_rmsnorm3584(
    const float* d_reduced_latent_f32,/* [M, 3584] */
    const bf16_t* d_routed_norm_weight,/* [3584] */
    bf16_t* d_out_normed_latent_bf16, /* [M, 3584] */
    uint32_t num_tokens,
    uint32_t latent_dim,
    float eps,
    cudaStream_t stream);

cudaError_t launch_dense_gemm_bf16_or_mxfp8_wormhole(
    const bf16_t* d_a_bf16,
    const fp8_e4m3_t* d_a_fp8,
    const ue8m0_t* d_a_sfatom,
    const bf16_t* d_w_bf16,
    const fp8_e4m3_t* d_w_fp8,
    const ue8m0_t* d_w_sfatom,
    bf16_t* d_out_bf16,               /* may point into coherent HOST_NUMA tx_buf! */
    uint32_t M,
    uint32_t N,
    uint32_t K,
    bool use_mxfp8,
    GpuDirectRingControl* d_ring_ctrl,/* optional 2-wave Wormhole HOST_NUMA doorbell */
    uint32_t* d_wave_cta_counters,    /* [2] wave arrival counters */
    uint64_t wormhole_seq,
    cudaStream_t stream);

/* 4.5 kernels/s16_dspark_lmhead_vision_sm121.cu */
cudaError_t launch_certified_lmhead_2stage(
    const bf16_t* d_x_bf16,           /* [M, H] */
    const bf16_t* d_lmhead_bf16,      /* [V_local, H] */
    const mxfp4_e2m1x2_t* d_wt_packed,/* [V_local, H/2] */
    const ue8m0_t* d_wt_scales_rm,    /* [V_local, H/32] */
    const float* d_w_tilde_l2_up,     /* [V_local] */
    const float* d_w_resid_l2_up,     /* [V_local] */
    float* d_scratch_ub,              /* [M, V_local] */
    int32_t* d_scratch_survivors,     /* [M, V_local] */
    uint32_t* d_scratch_surv_counts,  /* [M] */
    float* d_scratch_thresholds,      /* [M] */
    int32_t* d_out_best_ids,          /* [M] */
    float* d_out_best_scores,         /* [M] */
    uint32_t M,
    uint32_t V_local,
    uint32_t hidden_dim,
    uint32_t vocab_offset,
    cudaStream_t stream);

cudaError_t launch_dspark_swa_block7_and_markov(
    const bf16_t* d_q_bf16,
    const bf16_t* d_k_bf16,
    const bf16_t* d_v_bf16,
    const bf16_t* d_q_norm_w,
    const bf16_t* d_k_norm_w,
    bf16_t* d_k_cache,                /* [max_ctx, H_kv_local, 64] */
    bf16_t* d_v_cache,
    bf16_t* d_out_attn_bf16,          /* [7, H_q_local * 64] */
    uint32_t ctx_len,
    uint32_t local_q_heads,
    uint32_t local_kv_heads,
    uint32_t sliding_window,
    float rope_theta,
    float norm_eps,
    cudaStream_t stream);

cudaError_t launch_dspark_markov512_confidence(
    const float* d_base_logits,       /* [7, V_local] */
    const bf16_t* d_h_draft,          /* [7, 7168] */
    const bf16_t* d_markov_w1,        /* [V_global, 512] */
    const bf16_t* d_markov_w2,        /* [V_local, 512] */
    const bf16_t* d_conf_weight,      /* [7680] */
    const bf16_t* d_conf_bias,        /* [1] */
    int32_t anchor_token_id,
    int32_t* d_out_draft_tokens,      /* [7] */
    float* d_out_confidences,         /* [7] */
    uint32_t V_local,
    uint32_t vocab_offset,
    uint32_t hidden_dim,
    uint32_t markov_rank,
    cudaStream_t stream);

cudaError_t launch_moonvit3d_patch_and_2drope_attn(
    const float* d_rgb_chw_t,         /* [T_f, 3, H_px, W_px] */
    const bf16_t* d_patch_conv_w,     /* [1024, 3, 14, 14] */
    const bf16_t* d_pos_emb_2d,       /* [64, 64, 1024] */
    bf16_t* d_out_patches,            /* [T_f * H_grid * W_grid, 1024] */
    uint32_t temporal_frames,
    uint32_t height_px,
    uint32_t width_px,
    uint32_t patch_size,
    uint32_t hidden_dim,
    cudaStream_t stream);

cudaError_t launch_moonvit3d_2drope_mha(
    const bf16_t* d_qkv_bf16,         /* [N_patches, 3, H_heads, 128] */
    bf16_t* d_out_attn_bf16,          /* [N_patches, 1536] */
    uint32_t temporal_frames,
    uint32_t grid_h,
    uint32_t grid_w,
    uint32_t num_heads,
    uint32_t head_dim,
    float rope_theta,
    cudaStream_t stream);

cudaError_t launch_patch_merger_2x2_and_scatter(
    const bf16_t* d_vit_tokens,       /* [T_f, grid_h, grid_w, vt_hidden] */
    bf16_t* d_out_merged_4x,          /* [(grid_h/2)*(grid_w/2), 4 * vt_hidden] */
    uint32_t temporal_frames,
    uint32_t grid_h,
    uint32_t grid_w,
    uint32_t vt_hidden,
    cudaStream_t stream);

#endif /* S16_CUDA_DEVICE_COMPILATION */

} // namespace s16::kernels

#endif /* S16_KERNELS_CUH_ */
