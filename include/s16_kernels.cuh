#ifndef S16_KERNELS_CUH_
#define S16_KERNELS_CUH_

#include <algorithm>
#include <array>
#include <cstddef>
#include <cstdint>
#include <cstring>
#include <vector>

#include "s16_config.h"
#include "s16_ctrl_wire.hpp"
#include "s16_decode_limits.hpp"
#include "s16_ep2_shuffle.hpp"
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
    float head_inv_l2[2];
    alignas(4) fp8_e4m3_t fa[128];
    alignas(4) ue8m0_t fa_sc[4];
};
static_assert(sizeof(KdaConvGateSmem) <= 101376, "GB10 sm_121a 99 KiB SMEM limit");

// Path masks fit the 32-node tree limit. Parent IDs are topological, so
// consuming set bits from low to high reproduces the accepted path.
struct KdaCommit {
    uint32_t slot;
    uint32_t first;
    uint32_t path_mask;
};

// A commit owns exactly one slot. All accepted nodes are topologically
// ordered. Physical pages stay pinned until this grid has consumed the tree.
struct TreeCommit {
    KdaCommit kda;
    uint32_t base_pos, new_len, pending_offset;
};

struct TreeCommitBatch {
    const TreeCommit* items;
    const uint32_t* pages;
    uint32_t* seq_lens;
    MlaFp8TokenEntry* mla;
    DsaIndexKTokenEntry* dsa;
    const bf16_t* taps;
    bf16_t* pending;
    uint32_t count, page_stride, max_pages, owned, mla_layers;
    uint32_t tap_stride, local_width, col_offset;
    MlaFp8TokenEntry* replica = nullptr;
    uint32_t replica_tokens = 0u;
};

// One contiguous span of packed verify rows per active slot. The slot indexes
// the persistent state pool independently of the span's position in the batch.
struct KdaVerifySpan {
    uint32_t slot;
    uint32_t first;
    uint32_t count;
};

// One warp per independent S[v, :] row. Both launches give 16 CTAs per
// 128-D head, or two CTAs per SM for six local heads on GB10.
constexpr uint32_t kKdaValueRows = 8u;

struct KdaStep {
    float q[S16_K31_KDA_HEAD_DIM];
    float k[S16_K31_KDA_HEAD_DIM];
    float decay[S16_K31_KDA_HEAD_DIM];
    float v[kKdaValueRows];
    float beta;
    int32_t parent; // reused for the ancestor bitset after staging
};
static_assert(sizeof(KdaStep) * S16_DSPARK_MAX_TREE_NODES <= 101376u);

// Topological order lets one producer overwrite parent IDs in place.
// Even at 32 nodes the highest possible ancestor is node 30.
S16_HOST_DEVICE inline void kda_prepare_ancestor_masks(KdaStep* tile, uint32_t count) noexcept {
    static_assert(S16_DSPARK_MAX_TREE_NODES <= 32u);
    for (uint32_t u = 0u; u < count; ++u) {
        const uint32_t p = static_cast<uint32_t>(tile[u].parent);
        tile[u].parent = p < u ? static_cast<int32_t>(uint32_t(tile[p].parent) | (1u << p)) : 0;
    }
}

S16_HOST_DEVICE constexpr bool kda_mask_continues(uint32_t path, uint32_t u) noexcept {
    // A path can contain the preceding node only as its immediate parent.
    return u == 0u || (path & (1u << (u - 1u)));
}

constexpr uint32_t kda_verify_steps(uint32_t max_slot_span) noexcept {
    return span_bucket(max_slot_span);
}

// SP16 all-to-all sends one destination-major slice per rank. After the
// exchange the source-major records follow the original token order.
S16_HOST_DEVICE constexpr uint32_t sp_latent_bytes(uint32_t cols) noexcept {
    return cols + (((cols / 32u) + 3u) & ~3u);
}

S16_HOST_DEVICE constexpr size_t sp_packet_row(uint32_t dest, uint32_t local, uint32_t row) noexcept {
    return size_t(dest) * local + row;
}

// Hybrid FFN inputs are in prompt order. Its final projection writes the
// two slices back to [A_rank, B_rank] for the local residual bank. A is
// divisible by 16, so the only padding stays at the very end of B.
S16_HOST_DEVICE constexpr uint32_t sp_ffn_output_row(uint32_t row, uint32_t rows, uint32_t split) noexcept {
    if (!split) return row;
    const uint32_t local = (rows + 15u) / 16u;
    const uint32_t a = split / 16u;
    const uint32_t i = row < split ? row : row - split;
    const uint32_t n = row < split ? a : local - a;
    return (i / n) * local + (row < split ? 0u : a) + i % n;
}

S16_HOST_DEVICE constexpr size_t sp_tap_element(
    uint32_t rows, uint32_t row, uint32_t hidden, uint32_t col) noexcept {
    return (size_t(col / hidden) * rows + row) * hidden + col % hidden;
}

/* KDA Chunkwise WY Parallel Prefill (B_T = 64, B_C = 16) SMEM */
struct alignas(128) KdaChunkWySmem {
    float sm_gamma[S16_K31_KDA_CHUNK_BT][S16_K31_KDA_HEAD_DIM]; /* 32,768 B */
    float sm_A[S16_K31_KDA_CHUNK_BT][S16_K31_KDA_CHUNK_BT];     /* 16,384 B */
    float sm_Twy[S16_K31_KDA_CHUNK_BT][S16_K31_KDA_CHUNK_BT];   /* 16,384 B */
    float sm_Aqk[S16_K31_KDA_CHUNK_BT][S16_K31_KDA_CHUNK_BT];   /* 16,384 B */
    float sm_tile[S16_K31_KDA_CHUNK_BT][32];                    /*  8,192 B */
};
static_assert(sizeof(KdaChunkWySmem) <= 101376, "GB10 sm_121a 99 KiB SMEM limit");

/* Each long row addresses a compact causal prefix followed by its own
 * root-to-node path. A zero visible length leaves the short-path result intact.
 * Parent indices always refer to the full batch, even across scratch tiles. */
struct DsaPagedBatch {
    const WireRowMeta* rows;
    const uint32_t* long_lengths;
    const uint32_t* slot_seq_lens; // null for contiguous prefill, where all ancestors are consecutive
    uint32_t pages_per_slot;
    uint32_t row_offset;
    uint32_t q8_pages = 0u; // 0 keeps the single-query scorer
};

constexpr bool dsa_q8_eligible(const DsaPagedBatch& batch) noexcept {
    return !batch.slot_seq_lens &&
        (batch.q8_pages == 8u || batch.q8_pages == 16u || batch.q8_pages == 32u);
}

S16_HOST_DEVICE constexpr uint32_t dsa_q8_swizzle(uint32_t h) noexcept {
    // A 16-float pitch already assigns odd heads to the upper half of
    // the banks. Bits 3 and 0 distinguish the four heads in each half.
    return ((h & 2u) << 2u) | ((h & 4u) >> 2u);
}

/* Keep the tree path compact. Rank by position in that path, then use the
 * same lookup to gather the index key and to emit the selected MLA address.
 * No masked siblings are read or allocated score slots. */
#ifdef __CUDACC__
__host__ __device__ __forceinline__
#else
inline
#endif
uint32_t dsa_physical_token(
    const uint32_t* page_table, const DsaPagedBatch& batch,
    uint32_t q, uint32_t visible_len, uint32_t index)
{
    if (batch.rows != nullptr) {
        uint32_t row = batch.row_offset + q;
        const uint32_t slot = static_cast<uint32_t>(batch.rows[row].slot);
        page_table += static_cast<size_t>(slot) * batch.pages_per_slot;
        if (batch.slot_seq_lens && batch.rows[row].parent_row >= 0 &&
            index >= batch.slot_seq_lens[slot]) {
            for (uint32_t n = visible_len - 1u - index; n != 0u; --n) {
                row = static_cast<uint32_t>(batch.rows[row].parent_row);
            }
            index = static_cast<uint32_t>(batch.rows[row].pos);
        }
    }
    return page_table ? page_table[index / kKvPageTokens] * kKvPageTokens + index % kKvPageTokens
                      : index;
}

// The reduction belongs to the projection. Appending optional columns
// or packing additional slots must not change how a column is accumulated.
constexpr uint32_t mx_projection_splits(uint32_t cols, uint32_t k) noexcept {
    if (cols <= 512u && k >= 2048u) return 8u;
    if (cols <= 1024u && k >= 512u) return 4u;
    return k >= 1024u ? 2u : 1u;
}

// Within a K64 weight row, lane t consumes words t, 4+t, 8+t, 12+t.
// Only complete K64 groups are permuted. A trailing K32 stays row-major.
S16_HOST_DEVICE constexpr uint32_t mx_b_word(uint32_t word) noexcept {
    return (word & ~15u) | ((word & 3u) << 2u) | ((word >> 2u) & 3u);
}

constexpr uint32_t mx_decode_nwarps(uint32_t rows, uint32_t splits) noexcept {
    if (splits == 8u) return 1u;
    if (splits == 4u) return rows <= 16u ? 1u : 2u;
    if (splits == 2u && rows <= 16u) return 2u;
    return 4u;
}

struct MlaFrontPlan {
    uint32_t index_cols, gate_cols;

    constexpr bool separate_gate() const noexcept { return index_cols != gate_cols; }
};

// Return the column counts that select each split-K schedule, independently
// of the number of output columns actually materialized on this rank.
constexpr MlaFrontPlan mla_front_plan(uint32_t local_cols, uint32_t owner_cols, uint32_t k) noexcept {
    return {owner_cols, mx_projection_splits(local_cols, k) == mx_projection_splits(owner_cols, k)
                            ? owner_cols : local_cols};
}

/* Strict-NoPE DSA Indexer MQA m16n8k32 Scorer & Exact Radix Top-2048 Selector SMEM */
struct alignas(128) DsaMqaScorerSmem {
    uint8_t q_fp8[S16_K31_DSA_INDEX_NUM_HEADS][S16_K31_DSA_INDEX_HEAD_DIM]; /* 4,096 B */
    float   q_scale[S16_K31_DSA_INDEX_NUM_HEADS];                           /*   128 B */
    float   w_head[S16_K31_DSA_INDEX_NUM_HEADS];                            /*   128 B */
    uint8_t k_fp8[64][S16_K31_DSA_INDEX_HEAD_DIM];                          /* 8,192 B */
    float   k_scale[64];                                                    /*   256 B */
    float   tile_scores[S16_K31_DSA_INDEX_NUM_HEADS][64];                   /* 8,192 B */
};
static_assert(sizeof(DsaMqaScorerSmem) <= 101376, "GB10 sm_121a 99 KiB SMEM limit");

struct alignas(128) DsaQ8ScorerSmem {
    struct Page {
        uint32_t key[64][32];
        float scale[64];
        float contrib[8][32][16];
    };
    union {
        uint32_t query[8][32][32];
        Page page;
    };
};
static_assert(sizeof(DsaQ8ScorerSmem) == 32768u);

struct alignas(128) DsaRadixTopKSmem {
    uint32_t hist[256];
    uint32_t warp_above[8];
    uint32_t warp_equal[8];
    uint32_t count_above;
    uint32_t pivot_key;
};
static_assert(sizeof(DsaRadixTopKSmem) <= 101376, "GB10 sm_121a 99 KiB SMEM limit");

// A row owns four pivot words and a reusable histogram plane. After the
// last histogram, each stripe stores one (greater,equal) pair per warp.
// A compact finish also stashes up to 4096 chronological logical positions.
inline constexpr uint32_t kDsaRadixStripe = 16384u;
inline constexpr uint32_t kDsaRadixBins = 2048u;
inline constexpr uint32_t kDsaRadixCompact = 4096u;
inline constexpr uint32_t kDsaRadixWarps = 8u;

S16_HOST_DEVICE constexpr uint32_t dsa_radix11_stripes(uint32_t len) noexcept {
    return len / kDsaRadixStripe + (len % kDsaRadixStripe != 0u);
}

S16_HOST_DEVICE constexpr size_t dsa_radix11_row_words(uint32_t stride) noexcept {
    const size_t stripes = dsa_radix11_stripes(stride);
    const size_t hist = stripes * kDsaRadixBins;
    const size_t emit = stripes * 2u * kDsaRadixWarps + kDsaRadixCompact;
    return 4u + (hist > emit ? hist : emit);
}

constexpr size_t dsa_radix11_scratch_bytes(uint32_t rows, uint32_t stride) noexcept {
    return sizeof(uint32_t) * rows * dsa_radix11_row_words(stride);
}

struct DsaRadix11Pivot {
    uint32_t key, mask, above, covered;

    S16_HOST_DEVICE constexpr bool done() const noexcept {
        return covered == S16_K31_DSA_INDEX_TOPK || mask == UINT32_MAX;
    }
    S16_HOST_DEVICE constexpr bool compact_ready() const noexcept {
        return !done() && covered > S16_K31_DSA_INDEX_TOPK && covered <= kDsaRadixCompact;
    }
    S16_HOST_DEVICE constexpr uint32_t tie_budget() const noexcept {
        return (compact_ready() ? covered : S16_K31_DSA_INDEX_TOPK) - above;
    }
};

struct DsaRadix11CompactSmem {
    uint32_t keys[kDsaRadixCompact];
    uint32_t hist[kDsaRadixBins];
    uint32_t greater[kDsaRadixWarps], equal[kDsaRadixWarps];
    DsaRadix11Pivot pivot;
};
static_assert(sizeof(DsaRadix11CompactSmem) <= 49152u);

void emulate_dsa_topk2048_radix11(
    const float* scores, const int32_t* query_pos, int32_t* selected,
    uint32_t rows, uint32_t stride, const uint32_t* pages,
    DsaPagedBatch batch, uint32_t* scratch);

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
    uint16_t chosen_ids[S16_K31_NUM_EXPERTS_PER_TOKEN]; /* 32 B */
    float    warp_partial[32];                    /*   128 B */
};
static_assert(sizeof(MoeRouterCsr1CtaSmem) <= 101376, "GB10 sm_121a 99 KiB SMEM limit");

/* One CTA per token. Each thread keeps four biased scores in registers. */
inline constexpr uint32_t kRouterThreads = 256u;
inline constexpr uint32_t kRouterCapacity = 4u * kRouterThreads;
static_assert(kRouterCapacity >= ep1::kExperts && kRouterCapacity / 32u == 32u);
struct MoeRouterScoreMultiCtaSmem {
    struct alignas(8) Winner { uint32_t key, id; };
    float probs[kRouterCapacity];
    Winner warp_best[2][kRouterThreads / sm121::kWarpSize];
    uint16_t ordered[S16_K31_NUM_EXPERTS_PER_TOKEN];
};
static_assert(sizeof(MoeRouterScoreMultiCtaSmem) < 48000u);

struct MoeRouterParallelCsrSmem {
    uint32_t cursors[kRouterCapacity];
    uint32_t counts[kRouterCapacity];
};
static_assert(sizeof(MoeRouterParallelCsrSmem) < 48000u);

// Narrow CTAs retain both 16-row activation banks but only one 16-row
// epilogue. W2 has no second (up) accumulator to reduce.
template <uint32_t OutputRows, bool Gate>
struct alignas(128) MoeLptTileSmem {
    static constexpr uint32_t kMTile = 32u;
    static constexpr uint32_t kKStep = 256u;
    uint8_t  sm_act_fp8[kMTile][kKStep];
    uint8_t  sm_act_sfa[kMTile][8];
    int32_t  sm_token_rows[OutputRows];
    int32_t  sm_topk_slots[OutputRows];
    float    sm_weights[OutputRows];
    float    sm_epi_situ[OutputRows][32];
    float    sm_epi_up[Gate ? OutputRows : 1u][32];
    uint32_t task_idx;
};
using MoeLptMxfp4TileSmem = MoeLptTileSmem<32u, true>;
static_assert(sizeof(MoeLptMxfp4TileSmem) <= 101376, "GB10 sm_121a 99 KiB SMEM limit");
static_assert(sizeof(MoeLptTileSmem<16u, false>) * 8u <= 101376);

// Forced policies are for same-input qualification with identical work
// queues. The wide policy still requires the production full-K layout.
enum class MoeTilePolicy : uint8_t { Auto, Narrow, Wide };
// Bound the launch without synchronizing to read the GPU's active count.
// Excess tasks use the persistent grid stride, including skewed EP2 routes.
constexpr uint32_t moe_grid_experts(uint32_t tokens, uint32_t top_k,
                                     uint32_t local, bool ep2_k384) noexcept {
    if (tokens > 16u) return UINT32_MAX;
    uint32_t cap = tokens * top_k;
    if (local && local < cap) cap = local;
    return ep2_k384 && tokens == 1u && cap > 10u ? 10u : cap;
}

inline constexpr uint32_t kMoeWideMinRowsPerExpert = 33u;
inline constexpr uint32_t kMoeMixedMinTokens = 64u;
constexpr bool moe_mixed_tiles(MoeTilePolicy policy, uint32_t tokens) noexcept {
    return policy == MoeTilePolicy::Auto && tokens >= kMoeMixedMinTokens &&
           tokens >= kMoeWideMinRowsPerExpert;
}

// The two stages of 64x256 E4M3 are reused for both N32 SiTU panels.
// The work ticket reuses a dead scale word. Leave room for the 1 KiB
// reserved region included in the Direct image's .nv.shared size.
inline constexpr size_t kMoeWideW13SmemBytes = 2u * 64u * (256u + 8u);
static_assert(kMoeWideW13SmemBytes + 1024u <= 34u * 1024u);

// The K192 global scale stride is exactly 6 bytes. Only staged activations
// use a second word and a 16-vector shared pitch for the ldmatrix swizzle.
template <uint32_t Rows>
struct alignas(16) MoeW2K192Smem {
    uint8_t  act[Rows][256];
    uint32_t scales[2][Rows];
    uint32_t task_idx;
};
static_assert(2u * sizeof(MoeW2K192Smem<64u>) <= 49152u);

// K384 W2 alternates banks between row tiles. Each bank holds three
// complete 128-channel activation atoms and the matching output slots.
template <uint32_t Rows>
struct alignas(16) MoeW2K384Smem {
    uint8_t  act[Rows][384];
    uint32_t scales[Rows][3];
    size_t   slot[Rows];
    float    weight[Rows];
    uint32_t task_idx;
};
static_assert(2u * sizeof(MoeW2K384Smem<32u>) <= 49152u);

/* Narrow-M & Wave-Balanced BF16 / MXFP4 Fast-Path GEMM SMEM Structs (all <= 25 KiB << 101,376 B) */
template <uint32_t CTA_WARPS, uint32_t MAX_M>
struct alignas(128) Bf16NarrowMSubtileSmem {
    float sm_red[CTA_WARPS][MAX_M];
};
static_assert(sizeof(Bf16NarrowMSubtileSmem<8u, 8u>) <= 101376, "GB10 sm_121a 99 KiB SMEM limit");

template <uint32_t N_WARPS, uint32_t SK_WARPS>
struct alignas(128) Bf16TcRegBM32Smem {
    static constexpr uint32_t kNTile = N_WARPS * 8u;
    static constexpr uint32_t kKStep = SK_WARPS * 64u;
    uint16_t sm_a[32][kKStep + 8u];
    float    sm_red[(SK_WARPS > 1u) ? SK_WARPS : 1u][32][kNTile];
};
static_assert(sizeof(Bf16TcRegBM32Smem<1u, 4u>) <= 101376, "GB10 sm_121a 99 KiB SMEM limit");
static_assert(sizeof(Bf16TcRegBM32Smem<2u, 2u>) <= 101376, "GB10 sm_121a 99 KiB SMEM limit");
static_assert(sizeof(Bf16TcRegBM32Smem<4u, 1u>) <= 101376, "GB10 sm_121a 99 KiB SMEM limit");

struct alignas(128) Bf16Tc64x64SwizzleSmem {
    uint16_t sm_a[64][40]; /* 5,120 B */
    uint16_t sm_b[64][40]; /* 5,120 B */
};
static_assert(sizeof(Bf16Tc64x64SwizzleSmem) <= 101376, "GB10 sm_121a 99 KiB SMEM limit");

template <uint32_t MAX_M_ROWS, uint32_t N_WARPS, uint32_t SK_WARPS>
struct alignas(128) Mxfp8Mxfp4WaveBalSmem {
    static constexpr uint32_t kNTile  = N_WARPS * 8u;
    static constexpr uint32_t kKbStep = SK_WARPS * 8u;
    uint8_t sm_act_fp8[MAX_M_ROWS][kKbStep * 32u];
    uint8_t sm_act_sfa[MAX_M_ROWS][kKbStep];
    float   sm_red[(SK_WARPS > 1u) ? SK_WARPS : 1u][MAX_M_ROWS][kNTile];
};
static_assert(sizeof(Mxfp8Mxfp4WaveBalSmem<16u, 2u, 2u>) <= 101376, "GB10 sm_121a 99 KiB SMEM limit");
static_assert(sizeof(Mxfp8Mxfp4WaveBalSmem<32u, 2u, 2u>) <= 101376, "GB10 sm_121a 99 KiB SMEM limit");
static_assert(sizeof(Mxfp8Mxfp4WaveBalSmem<32u, 4u, 1u>) <= 101376, "GB10 sm_121a 99 KiB SMEM limit");

/* Each K warp owns four block scales and a 128-byte slice of each A row.
 * A 16-byte skew gives consecutive rows separate banks for m8n8 loads.
 * Only CTAs sharing A across N warps need ping-pong buffers. */
template <uint32_t MAX_M_ROWS, uint32_t N_WARPS, uint32_t SK_WARPS>
struct alignas(128) Mxfp8Mxfp8WaveBalSmem {
    static constexpr uint32_t kStages = N_WARPS == 1u ? 1u : 2u;
    uint32_t a[kStages][SK_WARPS][MAX_M_ROWS][36];
    uint8_t  sfa[kStages][SK_WARPS][MAX_M_ROWS][4];
    float    partial[SK_WARPS][SK_WARPS == 1u ? 1u : MAX_M_ROWS][N_WARPS * 8u];
};
static_assert(sizeof(Mxfp8Mxfp8WaveBalSmem<32u, 1u, 4u>) <= 101376, "GB10 sm_121a 99 KiB SMEM limit");
static_assert(sizeof(Mxfp8Mxfp8WaveBalSmem<32u, 2u, 2u>) <= 101376, "GB10 sm_121a 99 KiB SMEM limit");
static_assert(sizeof(Mxfp8Mxfp8WaveBalSmem<64u, 8u, 1u>) <= 101376, "GB10 sm_121a 99 KiB SMEM limit");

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

/* 16-Way Vocab-Sharded GPU Fused Stochastic Sampling & Tree Verification Wire & SMEM:
 *   - Fast Path (top_p >= 1.0 && top_k <= 0): 4 B maximum then 8 B winner per row per rank.
 *   - Nucleus / Top-K Path: distributed radix selection on normalized scores and global IDs.
 *     Each digit gathers 128 FP64 counts or masses per row, without gathering logits. */
struct alignas(8) ShardedGumbelWinner {
    float   best_gumbel; /* max_{v_loc} ((penalized_logit - global_max) / T - ln(-ln(U_philox))) */
    int32_t best_tok;    /* winning global token ID in [0, V_global), or -1 if shard empty */
};
static_assert(sizeof(ShardedGumbelWinner) == 8, "ShardedGumbelWinner must be 8 B/row");

struct alignas(64) ShardedNucleusAr16Summary {
    float bins[16]; /* 64 B/row AR16 summary: 16-bin exp-mass / count histogram or child mass */
};
static_assert(sizeof(ShardedNucleusAr16Summary) == 64, "ShardedNucleusAr16Summary must be 64 B/row");

inline constexpr uint32_t kNucleusDigitBits = 7u;
inline constexpr uint32_t kNucleusBins = 1u << kNucleusDigitBits;
struct NucleusRadixBins {
    double bins[kNucleusBins];
};

inline constexpr uint32_t kNucleusTileRows = 128u;
struct NucleusSampling {
    float temperature, top_p;
    int32_t top_k;
};

#ifdef __CUDACC__
__host__ __device__ __forceinline__
#else
inline
#endif
float centered_gumbel_score(float logit, float maximum, double inv_t, double noise) noexcept {
    return static_cast<float>((static_cast<double>(logit) - maximum) * inv_t + noise);
}

constexpr bool use_unfiltered_gumbel(float top_p, int32_t top_k, SpecVerifyMode mode) noexcept {
    return top_p >= 1.0f && top_k <= 0 && mode == SpecVerifyMode::kSharedGumbel;
}

struct NucleusRadixRow {
    uint64_t prefix; // Already selected digits, left in their original bit positions.
    uint64_t limit;  // Inclusive upper bound from the preceding top-k pass.
};

// Scores are max-centered and nonpositive. Sort their absolute FP32 bit patterns
// followed by global token ID, both ascending. The 163840-token vocabulary uses
// 31 + 18 bits. Each refinement visits only the selected prefix and subtracts
// the mass of earlier siblings once. Top-p starts with a fresh post-top-k sum.
// collect() fills rank-major [shards, rows] bins, also used by the parity test.
template <class Collect>
bool select_nucleus_cutoff(uint32_t rows, uint32_t shards, uint32_t vocab,
                           int32_t top_k, float top_p, NucleusRadixRow* state,
                           const NucleusRadixBins* gathered, Collect collect,
                           float* tau, int32_t* tie_id, const NucleusSampling* params = nullptr) {
    if (!rows || rows > kNucleusTileRows || !shards || !vocab || vocab > 0x7fffffffu)
        return false;
    uint32_t id_bits = 1u;
    while ((1ULL << id_bits) < vocab) ++id_bits;
    const uint32_t first_shift = ((30u + id_bits) / kNucleusDigitBits) * kNucleusDigitBits;
    for (uint32_t u = 0; u < rows; ++u) state[u] = {0, UINT64_MAX};
    for (int pass = 0; pass < 2; ++pass) {
        const bool mass = pass == 1;
        bool active[kNucleusTileRows]{};
        bool any = false;
        double remaining[kNucleusTileRows]{};
        for (uint32_t u = 0; u < rows; ++u) {
            const int32_t k = params ? params[u].top_k : top_k;
            const float p = params ? params[u].top_p : top_p;
            active[u] = mass ? p > 0 && p < 1 : k > 0 && static_cast<uint32_t>(k) < vocab;
            any |= active[u];
            state[u].prefix = 0;
        }
        if (!any) continue;
        for (uint32_t shift = first_shift; ; shift -= kNucleusDigitBits) {
            if (!collect(id_bits, shift, mass)) return false;
            for (uint32_t u = 0; u < rows; ++u) {
                if (!active[u]) continue;
                double hist[kNucleusBins]{};
                for (uint32_t r = 0; r < shards; ++r) {
                    const auto& part = gathered[r * rows + u];
                    for (uint32_t b = 0; b < kNucleusBins; ++b) hist[b] += part.bins[b];
                }
                double total = 0;
                for (double bin : hist) total += bin;
                if (!(total > 0)) return false;
                if (shift == first_shift) remaining[u] = mass
                    ? (params ? params[u].top_p : top_p) * total
                    : (params ? params[u].top_k : top_k);
                // The top-k request can exceed the number of eligible tokens.
                // Clamp again at each digit for the last bin's FP64 roundoff.
                if (remaining[u] > total) remaining[u] = total;
                double before = 0;
                uint32_t chosen = 0;
                for (uint32_t b = 0; b < kNucleusBins; ++b) {
                    if (hist[b] <= 0) continue;
                    chosen = b;
                    if (before + hist[b] >= remaining[u]) break;
                    before += hist[b];
                }
                remaining[u] -= before;
                state[u].prefix |= static_cast<uint64_t>(chosen) << shift;
            }
            if (!shift) break;
        }
        for (uint32_t u = 0; u < rows; ++u)
            if (active[u]) state[u].limit = state[u].prefix;
    }
    for (uint32_t u = 0; u < rows; ++u) {
        const uint64_t key = state[u].limit;
        const uint32_t mag = key == UINT64_MAX ? 0x7f800000u : static_cast<uint32_t>(key >> id_bits);
        float magnitude;
        std::memcpy(&magnitude, &mag, sizeof(float));
        tau[u] = -magnitude;
        tie_id[u] = static_cast<int32_t>(key & ((1ULL << id_bits) - 1u));
    }
    return true;
}

struct alignas(32) GpuTreeVerifyOutcome {
    uint16_t accepted_leaf_idx;  /*  0..2  : winning tree node index in 0..31 */
    uint16_t committed_count;    /*  2..4  : accepted path length tau in 1..32 */
    uint32_t accepted_path_mask; /*  4..8  : bitmask of accepted tree node indices */
    int32_t  bonus_token_id;     /*  8..12 : sampled bonus token in 0..V_global-1 */
    float    accepted_logprob;   /* 12..16 : target log-prob / score of bonus_token_id */
    uint64_t philox_step_used;   /* 16..24 : deterministic philox_step verified */
    int32_t  slot;               /* 24..28 : target request slot ID */
    uint32_t flags;              /* 28..32 : mode & status bitmask */
};
static_assert(sizeof(GpuTreeVerifyOutcome) == 32, "GpuTreeVerifyOutcome must be 32 B/slot");

struct alignas(128) ShardedGumbelMaxSmem {
    int32_t  anc_toks[32];         /* 128 B */
    float    warp_best_val[8];     /*  32 B */
    int32_t  warp_best_tok[8];     /*  32 B */
    uint32_t warp_any_allowed[8];  /*  32 B */
    uint32_t any_allowed;
};
static_assert(sizeof(ShardedGumbelMaxSmem) <= 101376, "GB10 sm_121a 99 KiB SMEM limit");

struct alignas(128) ShardedNucleusVerifySmem {
    int32_t  anc_toks[32];         /* 128 B */
    float    warp_max[8];          /*  32 B */
    float    warp_sum[8];          /*  32 B */
    float    bin_acc[16];          /*  64 B */
    float    child_probs[32];      /* 128 B */
    float    warp_best_sc[8];      /*  32 B */
    int32_t  warp_best_id[8];      /*  32 B */
    uint32_t warp_any_allowed[8];  /*  32 B */
    uint32_t any_allowed;
    float    row_max_logit;
    float    row_sum_exp;
    float    tau_threshold;
    int32_t  max_tie_global_v;
    uint16_t p1_subtree_sz[32];    /*  64 B */
    uint16_t p1_children[32];      /*  64 B */
    int32_t  p1_tested_toks[32];   /* 128 B */
    uint16_t p1_path[32];          /*  64 B */
};
static_assert(sizeof(ShardedNucleusVerifySmem) <= 101376, "GB10 sm_121a 99 KiB SMEM limit");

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

void emulate_dsa_scores(
    const bf16_t* queries, const bf16_t* weights, const DsaIndexKTokenEntry* keys,
    const uint32_t* pages, const int32_t* query_pos, DsaPagedBatch batch,
    float* scores, uint32_t rows, uint32_t stride);

void emulate_moe_wide_w13(
    const fp8_e4m3_t* input, const ue8m0_t* scales,
    const mxfp4_e2m1x2_t* packed, const ue8m0_t* sf,
    fp8_e4m3_t* inter, ue8m0_t* inter_scales,
    uint32_t rows, uint32_t K, uint32_t N, bool prefetch, uint32_t tile);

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
    uint32_t head_dim,
    bool ancestor_masks = false);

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
    bf16_t* out_mixture,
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
    MoeExpertRange experts,
    float routed_scaling_factor = S16_K31_ROUTED_SCALING_FACTOR);

/* Host-emulated 16-Way Vocab-Sharded GPU Fused Stochastic Sampling & Tree Verification
 * (Simulates 16 independent GPU vocab shards [W, V / 16] communicating 4 B/row maxima and 8 B/row
 *  ShardedGumbelWinner PAIR_AG16 packets or 64 B/row ShardedNucleusAr16Summary AR16 packets,
 *  with ZERO full-vocab AllGather, returning 32 B/slot GpuTreeVerifyOutcome!) */
struct ShardedGpuSamplingParams {
    float    frequency_penalty = 0.0f;
    float    presence_penalty  = 0.0f;
    int32_t  top_k             = -1;   /* <= 0 disables top_k */
    int32_t  eos_token_id      = 0;    /* fail-closed dead-grammar fallback */
    uint32_t world_size        = 16u;  /* 16-way sharded vocab across K2xK8 */
};

void emulate_16way_sharded_gpu_gumbel_max(
    const WireTreeCmd& tree_cmd,
    const float* full_raw_logits,            /* [W, V_global] partitioned across 16 shards */
    uint32_t vocab_size,
    const uint32_t* base_gen_counts,         /* optional [V_global] committed generated counts */
    const uint32_t* per_node_grammar_bits,   /* optional [W, ceil(V_global / 32)] allowed mask */
    const uint8_t* per_node_grammar_armed,   /* optional [W] 1 if grammar armed on node u */
    const ShardedGpuSamplingParams& params,
    GpuTreeVerifyOutcome& out_gpu_32b,
    size_t* out_pair_ag16_bytes = nullptr);

void emulate_16way_sharded_gpu_nucleus_tree_verify(
    const WireTreeCmd& tree_cmd,
    const float* full_raw_logits,            /* [W, V_global] partitioned across 16 shards */
    uint32_t vocab_size,
    const uint32_t* base_gen_counts,         /* optional [V_global] committed generated counts */
    const uint32_t* per_node_grammar_bits,   /* optional [W, ceil(V_global / 32)] allowed mask */
    const uint8_t* per_node_grammar_armed,   /* optional [W] 1 if grammar armed on node u */
    const ShardedGpuSamplingParams& params,
    GpuTreeVerifyOutcome& out_gpu_32b,
    size_t* out_ar16_collective_bytes = nullptr);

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
    cudaStream_t stream, uint32_t first = 0u, uint32_t count = UINT32_MAX);

cudaError_t launch_attn_res_fused_aggregate(
    const bf16_t* d_prev_sublayer_out,
    bf16_t* d_inout_running_p,
    bf16_t* d_inout_bank,
    uint32_t current_nvb,             /* mix with current_nvb FIRST */
    bool write_bank_snapshot_after,   /* after mixing, move p into bank[:, current_nvb] and clear p */
    const bf16_t* d_res_norm_weight,
    const bf16_t* d_res_proj_weight,
    const bf16_t* d_out_ln_weight,
    bf16_t* d_out_mixture,            /* optional un-normalized mixture for parity probes */
    bf16_t* d_out_normed_bf16,
    fp8_e4m3_t* d_out_normed_fp8,     /* optional block-32 dynamic MXFP8 */
    ue8m0_t* d_out_normed_scales_rm,  /* optional row-major UE8M0 scales */
    ue8m0_t* d_out_normed_sfatom,     /* optional SfAtom32x4 UE8M0 scales */
    uint32_t num_tokens,
    uint32_t hidden_size,
    uint32_t max_blocks,
    float eps,
    bool enable_pdl,
    cudaStream_t stream,
    bf16_t* d_out_prefix = nullptr, /* optional residual snapshot for DSpark */
    const PrefillSpan* tails = nullptr, uint32_t span_count = 0u, uint32_t row_base = 0u);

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
    cudaStream_t stream,
    const WireRowMeta* d_rows = nullptr, // optional packed global parents and physical slots
    bf16_t* d_out_raw_qkv = nullptr,     // [num_nodes, 3, local_heads * head_dim]
    const bf16_t* d_fa = nullptr,        // optional [num_nodes, 128] instead of d_a_raw_bf16
    const fp8_e4m3_t* d_fb = nullptr,    // row-major [local_heads * 128, 128]
    const ue8m0_t* d_fb_sc = nullptr,    // row-major [local_heads * 128, 4]
    bool fb_prepacked = false);

cudaError_t launch_kda_delta_log_tree_verify(
    const float* d_q_hat,
    const float* d_k_hat,
    const float* d_v_conv,
    const float* d_g_log,
    const float* d_beta,
    const int16_t* d_parent_idx,      /* [num_slots, W] or [W] */
    const float* d_committed_ssm,     /* [num_slots, H_local, D, D] (READ-ONLY!) */
    float* d_out_attn_f32,            /* [num_slots * W, H_local, D] */
    float* d_out_delta_k_f32,       /* lossless delta log: k_hat FP32 */
    float* d_out_delta_v_f32,       /* lossless delta log: v FP32 */
    float* d_out_delta_g_f32,       /* lossless delta log: g FP32 */
    float* d_out_delta_beta_f32,      /* compact delta log: beta F32 */
    uint32_t num_active_slots,
    uint32_t num_tree_nodes,
    uint32_t local_heads,
    uint32_t head_dim,
    cudaStream_t stream,
    const KdaVerifySpan* d_spans = nullptr,
    const WireRowMeta* d_rows = nullptr,
    uint32_t max_slot_span = S16_DSPARK_MAX_TREE_NODES,
    bool ancestor_masks = false);

cudaError_t launch_kda_delta_log_commit(
    float* d_inout_committed_ssm,     /* [69, max_slots, H_local, D, D] */
    bf16_t* d_inout_committed_conv,   /* [69, max_slots, 3, 3, H_local * D] */
    const float* d_delta_k_f32,     /* [69, pool_rows, H_local, D] */
    const float* d_delta_v_f32,
    const float* d_delta_g_f32,
    const float* d_delta_beta_f32,    /* [69, pool_rows, H_local] */
    const bf16_t* d_raw_qkv_bf16,     /* [69, pool_rows, 3, H_local * D] */
    KdaCommit commit,                 /* single-slot launch by value */
    uint32_t num_kda_layers,
    uint32_t max_slots,
    uint32_t pool_rows,
    uint32_t local_heads,
    uint32_t head_dim,
    cudaStream_t stream,
    float* d_probe_state = nullptr,  /* optional [L, H_local, D, D], leaves state unchanged */
    TreeCommitBatch batch = {});

cudaError_t launch_kda_linear_prefill(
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
    cudaStream_t stream,
    const PrefillSpan* d_spans = nullptr,
    uint32_t num_spans = 1u,
    float* d_snap_ssm = nullptr,
    uint32_t layers = 0u, uint32_t first_step = 0u);

// D=128, one contiguous slot, 64-token pages. Checkpoints must fall
// on 16-token boundaries. Scratch and state must be disjoint.
cudaError_t launch_kda_chunk64_sm121(
    const float* q, const float* k, const float* v, const float* g, const float* beta,
    float* ssm, float* output, uint32_t rows, uint32_t heads, cudaStream_t stream,
    float* scratch, size_t scratch_bytes, const PrefillSpan* span, float* snaps, uint32_t layers);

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
    cudaStream_t stream,
    fp8_e4m3_t* d_out_fp8 = nullptr,
    ue8m0_t* d_out_sc = nullptr);

/* 4.3 kernels/s16_sparse_mla_dsa_sm121.cu */
// Null scratch retains the original single-CTA selector. Otherwise supply
// dsa_radix11_scratch_bytes(rows, stride) bytes disjoint from scores/top-k.
cudaError_t launch_dsa_topk2048(
    const float* scores, const int32_t* query_pos, int32_t* selected,
    uint32_t rows, uint32_t stride, uint32_t index_topk, const uint32_t* pages,
    DsaPagedBatch batch, cudaStream_t stream, uint32_t* radix11_scratch = nullptr);

cudaError_t launch_dsa_paged_batch(
    const bf16_t* d_q_idx_bf16,
    const bf16_t* d_w_raw_bf16,
    const DsaIndexKTokenEntry* d_index_k_pool,
    const uint32_t* d_slot_page_tables,
    DsaPagedBatch batch,
    float* d_scores_scratch,
    int32_t* d_phys_topk,
    uint32_t num_queries,
    uint32_t score_stride,
    uint32_t index_num_heads,
    uint32_t index_head_dim,
    uint32_t index_topk,
    cudaStream_t stream,
    uint32_t* radix11_scratch = nullptr);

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
    cudaStream_t stream,
    uint32_t q8_pages = 0u);

// At load, split per-head [nope + v_dim, rank] into [nope, rank] and
// [rank, v_dim]. Both compute kernels then read contiguous weight columns.
cudaError_t launch_owner_mla_unpack_weights(
    const bf16_t* kvb, bf16_t* wkc, bf16_t* wvc_t, uint32_t heads, uint32_t nope,
    uint32_t v_dim, uint32_t rank, cudaStream_t stream);
// Absorb can emit the BF16 wire query directly, with or without an FP32 copy.
cudaError_t launch_owner_mla_absorb(
    const bf16_t* q, const bf16_t* wkc, float* query, uint32_t count, uint32_t heads,
    uint32_t nope, uint32_t pe, uint32_t rank, cudaStream_t stream, bf16_t* out_bf16 = nullptr);
// in_bf16 supersedes latent. MXFP8 output uses the rounded BF16 gate result
// and four-byte padded scale rows. output is optional when emitting MXFP8.
cudaError_t launch_owner_mla_project(
    const float* latent, const bf16_t* wvc_t, const bf16_t* gates, bf16_t* output,
    uint32_t count, uint32_t heads, uint32_t rank, uint32_t v_dim, cudaStream_t stream,
    const bf16_t* in_bf16 = nullptr, fp8_e4m3_t* out_fp8 = nullptr, ue8m0_t* out_sc = nullptr);

// Runner-owned storage is fixed for the lifetime of all captured graphs.
// Standalone callers may omit it outside capture.
struct OwnerMlaScratch {
    void* data = nullptr;
    size_t bytes = 0;
};
size_t owner_mla_scratch_bytes() noexcept;
cudaError_t prepare_owner_mla();

/* Queries and outputs are way-major. All ways of a given row share its
 * chronologically ordered, -1-padded physical KV list. */
cudaError_t launch_owner_sparse_mla(
    const float* d_joined_queries,
    const MlaFp8TokenEntry* d_mla_kv_pool,
    const int32_t* d_phys_topk,
    float* d_joined_outputs,
    uint32_t joined_ways,
    uint32_t num_queries,
    uint32_t local_heads,
    uint32_t kv_lora_rank,
    uint32_t qk_nope_dim,
    uint32_t qk_pe_dim,
    uint32_t index_topk,
    cudaStream_t stream, bool packed_decode = false,
    OwnerMlaScratch scratch = {});

// K3.1 owner wire format, eight ways of six heads. Only the input and final
// output use BF16. Split numerators and the merge stay in FP32.
// For wire tiling, full_rows fixes the reduction order independently of
// the number of query rows in this tile. Zero means an untiled call.
cudaError_t launch_owner_sparse_mla_bf16(
    const bf16_t* queries, const MlaFp8TokenEntry* pool, const int32_t* indices,
    bf16_t* output, uint32_t rows, uint32_t topk, cudaStream_t stream, bool packed_decode = false,
    OwnerMlaScratch scratch = {}, uint32_t full_rows = 0u);

// A single way of six heads. Decode uses the same interleaved split and
// merge order as the eight-way owner, including partial 32-row tiles.
cudaError_t launch_local_sparse_mla_bf16(
    const bf16_t* queries, const MlaFp8TokenEntry* pool, const int32_t* indices,
    bf16_t* output, uint32_t rows, uint32_t topk, cudaStream_t stream, bool packed_decode = true,
    OwnerMlaScratch scratch = {});

// Packet holds a 16-byte header, rows * 2048 uint16_t indices and at most
// capacity unique KV entries. Packing scratch needs slots + capacity + 1 words.
cudaError_t launch_mla_pack_packet(
    const MlaFp8TokenEntry* pool, const int32_t* indices, uint32_t rows,
    uint32_t slots, uint32_t capacity, uint32_t* scratch, uint8_t* packet, cudaStream_t stream);
cudaError_t launch_mla_local_prefill(
    const bf16_t* queries, const uint8_t* packet, int32_t* indices,
    MlaFp8TokenEntry* pool, bf16_t* output, uint32_t rows, cudaStream_t stream);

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
// Optional work_counters has five words. The CSR builder resets four
// independent W13/W2 tickets and records the length of the wide prefix.
// Short batches with paired W13 reuse the tickets as arrival bits.
inline constexpr uint32_t kMoeWideCount = 4u;
inline constexpr uint32_t kMoeWorkWords = kMoeWideCount + 1u;
// Sequence parallel prefill selects only the owned rows, then indexes all
// gathered (expert id, weight) pairs for the local TP/EP group.
cudaError_t launch_moe_router_select(
    const float* logits, const float* bias, uint16_t* ids, float* weights,
    uint32_t rows, uint32_t experts, uint32_t k, float scale, cudaStream_t stream);
// Each token has k distinct IDs. Disable compact_tiny for LPT qualification.
cudaError_t launch_moe_router_index(
    const uint16_t* ids, const float* weights, int32_t* offsets, int32_t* expert_rows,
    int32_t* kslots, float* rweights, uint16_t* active, uint32_t* count,
    uint32_t rows, uint32_t k, MoeExpertRange experts, cudaStream_t stream,
    uint32_t* work_counters = nullptr, bool compact_tiny = true);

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
    uint16_t* d_out_lpt_active_exps,  /* [E_local] ascending ID for M <= 16, otherwise LPT */
    uint32_t* d_out_num_active_exps,  /* [1] */
    uint32_t num_tokens,
    uint32_t hidden_size,
    uint32_t num_experts,
    uint32_t top_k,
    MoeExpertRange experts,
    float routed_scaling_factor,
    cudaStream_t stream,
    uint32_t* work_counters = nullptr);

cudaError_t launch_moe_router_topk16_from_logits_lpt_csr(
    const float* d_router_logits,    /* [M, E] merged projection, FP32 */
    const float* d_e_score_corr_bias,
    uint16_t* d_out_topk_ids,         /* [M, top_k] ascending expert_id */
    float* d_out_topk_weights,        /* [M, top_k] unbiased renormalized */
    int32_t* d_out_expert_offsets,    /* [E_local + 1] */
    int32_t* d_out_expert_rows,       /* [M * top_k] */
    int32_t* d_out_expert_kslots,     /* [M * top_k] */
    float* d_out_expert_rweights,     /* [M * top_k] */
    uint16_t* d_out_lpt_active_exps,  /* [E_local] ascending ID for M <= 16, otherwise LPT */
    uint32_t* d_out_num_active_exps,  /* [1] */
    uint32_t num_tokens,
    uint32_t num_experts,
    uint32_t top_k,
    MoeExpertRange experts,
    float routed_scaling_factor,
    cudaStream_t stream,
    uint32_t* work_counters = nullptr);

/* Supply either or both partial outputs, separate from pair scratch.
 * Reduce the partials across ranks before routed_expert_norm. */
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
    const ue8m0_t* d_w2_sfatom,        /* K192 uses compact [E_local, 3584, 6] row-major */
    const uint8_t* d_w2_hybrid_blob,
    const uint32_t* d_w2_hybrid_offs,
    const InlineW2ScaleDesc* d_w2_inline_descs,
    fp8_e4m3_t* d_inter_fp8_scratch,  /* [M * top_k, I_local] */
    ue8m0_t* d_inter_scales_scratch,  /* [M * top_k, I_local/32] */
    bf16_t* d_pair_out_scratch,       /* [M, top_k, 3584] 128B aligned */
    uint32_t* d_work_counters,        /* [2] or [kMoeWorkWords] if csr_prepared */
    float* d_out_latent_partial_f32,  /* [M, 3584] or nullptr for BF16 only */
    uint32_t num_tokens,
    uint32_t top_k,
    uint32_t latent_dim,
    uint32_t moe_inter_local,
    cudaStream_t stream,
    bf16_t* d_out_latent_partial_bf16 = nullptr, /* [M, 3584] */
    const uint16_t* d_topk_ids = nullptr,        /* [M, top_k] sorted global IDs */
    MoeExpertRange experts = {},
    MoeTilePolicy tile_policy = MoeTilePolicy::Auto,
    bool csr_prepared = false,        /* consume work_counters once after CSR */
    bool w13_prefetch = false,
    uint32_t w13_tile = 32u);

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
    cudaStream_t stream, uint32_t projection_cols = 0u);

// Contiguous output-column ranges, passed in the launch parameter buffer.
// A and W are both BF16 when the scale planes are null, otherwise both
// are MXFP8 with the padded row-major strides defined below.
struct FusedSplitOutDesc {
    void*    dst[6]{};
    uint32_t cols[6]{};
    uint32_t col_offs[6]{};
    uint8_t  dst_is_f32[6]{};
    bool prepacked = false; // Only MXFP8 B uses the K64 permutation.
    uint32_t num_outs = 0u;
    uint32_t total_cols = 0u;
    // Optional [M, total_cols] FP32 sum before splitting and rounding.
    // The caller orders the producer before this GEMM on the same queue.
    const float* add_f32 = nullptr;
    uint32_t add_stride = 0u;  // Zero selects total_cols. Strips retain the full row pitch.
    uint32_t sp_split_rows = 0u; // Hybrid prefill only. The FP32 addend stays in prompt order.
};

cudaError_t launch_dense_split_sm121(
    const void* a, const ue8m0_t* a_sc, const void* w, const ue8m0_t* w_sc,
    FusedSplitOutDesc out, uint32_t M, uint32_t K, cudaStream_t stream,
    bool packed_decode = false, uint32_t projection_cols = 0u);

/* Dense MXFP8. K is a multiple of 32. Weight and scale rows have independent
 * byte strides K and round_up(K / 32, 4), so any N-row slice can be passed
 * directly. With prepacked=true each full K64 uses mx_b_word and the K32
 * tail is unchanged. BF16 inputs and FP8 weights require 16-byte alignment, scales 4. */
cudaError_t launch_quantize_bf16_weight_to_mxfp8_rowmajor(
    const bf16_t* d_src_bf16,
    fp8_e4m3_t* d_dst_fp8,
    ue8m0_t* d_dst_scales_rm,
    uint32_t N,
    uint32_t K,
    cudaStream_t stream = nullptr, bool prepacked = false);

cudaError_t launch_gemm_dense_mxfp8_sm121_bf16(
    const bf16_t* d_act_bf16,
    const fp8_e4m3_t* d_wt_fp8,
    const ue8m0_t* d_wt_scales_rm,
    bf16_t* d_out_bf16,
    uint32_t M,
    uint32_t N,
    uint32_t K,
    cudaStream_t stream = nullptr, bool prepacked = false);

cudaError_t launch_gemm_dense_mxfp8_sm121_f32(
    const bf16_t* d_act_bf16,
    const fp8_e4m3_t* d_wt_fp8,
    const ue8m0_t* d_wt_scales_rm,
    float* d_out_f32,
    uint32_t M,
    uint32_t N,
    uint32_t K,
    cudaStream_t stream = nullptr, bool prepacked = false);

/* Exact FP32-output sm_121a Tensor-Core GEMM launchers (mxf8f6f4.m16n8k32 & m16n8k16.bf16) */
cudaError_t launch_gemm_mxfp8_mxfp4_sm121_f32(
    const bf16_t* d_act_bf16,                   /* [M, K], dynamically quantized per-32 to MXFP8 */
    const mxfp4_e2m1x2_t* d_wt_packed,          /* [N, K / 2] */
    const ue8m0_t* d_wt_sfatom,                 /* SfAtom32x4 swizzled scales (or nullptr if hybrid) */
    const uint8_t* d_wt_hybrid_blob,            /* optional Hybrid 1b/2b/raw row stream */
    const uint32_t* d_wt_hybrid_offs,           /* optional [N] byte offsets */
    const InlineW2ScaleDesc* d_wt_inline_descs, /* optional [N] 32-bit inline descriptors */
    float* d_out_f32,                           /* [M, N] exact FP32 Tensor-Core accumulator output */
    uint32_t M,
    uint32_t N,
    uint32_t K,
    cudaStream_t stream);

cudaError_t launch_gemm_bf16_sm121_f32(
    const bf16_t* d_a_bf16,                     /* [M, K] */
    const bf16_t* d_w_bf16,                     /* [N, K] */
    float* d_out_f32,                           /* [M, N] exact FP32 Tensor-Core accumulator output */
    uint32_t M,
    uint32_t N,
    uint32_t K,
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

/* Committed context is circular. Draft positions use a disjoint suffix so
 * rejected tokens can never overwrite live context in a full window. */
struct DsparkRow {
    uint32_t slot;
    uint32_t pos;
    uint32_t local_row;
    uint32_t request;
    uint32_t valid_from = 0u;
};

struct DsparkRingView {
    bf16_t* kv; // [window + draft_capacity, 2, kv_heads, head_dim]
    uint32_t window;
    uint32_t kv_heads;
    uint32_t head_dim;
    float theta;
    float eps;
    const DsparkRow* rows = nullptr;
    size_t slot_stride = 0u; // BF16 elements between slots
    // Nonzero only for a concatenated committed-row KV projection.
    size_t layer_stride = 0u;
    uint32_t layers = 1u;
    const float* inv_freq = nullptr; // GPU-computed [head_dim / 2], shared by all layers
    float* draft_rope = nullptr; // Optional paired store/attention scratch [rows, head_dim]
};

cudaError_t launch_dspark_ring_frequencies(
    float* freqs, uint32_t dim, float theta, cudaStream_t stream);

// At most one delta is present. Add and round to BF16 in residual before
// normalizing. The last layer can overwrite residual with the normalized row.
cudaError_t launch_dspark_add_rmsnorm(
    bf16_t* residual, const bf16_t* delta_bf16, const float* delta_f32,
    const bf16_t* weight, bf16_t* out_bf16, fp8_e4m3_t* out_fp8, ue8m0_t* out_sc,
    uint32_t rows, uint32_t dim, float eps, cudaStream_t stream);

cudaError_t launch_dspark_ring_store(
    const bf16_t* k_raw, const bf16_t* v_raw, const bf16_t* k_norm,
    DsparkRingView ring, uint32_t first_pos, uint32_t rows,
    uint32_t row_stride, bool draft, cudaStream_t stream);

cudaError_t launch_dspark_ring_attention(
    const bf16_t* q_raw, const bf16_t* q_norm, bf16_t* output,
    DsparkRingView ring, uint32_t anchor, uint32_t rows,
    uint32_t q_heads, cudaStream_t stream);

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

/* 16-Way Vocab-Sharded GPU Fused Ancestor-Penalty + Grammar + Philox Gumbel-Max & Nucleus Tree Verify */
cudaError_t launch_gpu_sharded_penalty_grammar_gumbel_max(
    const float* d_local_logits,           /* [M, V_local] (10,240 cols/GPU on K3.1 Pro) */
    const uint32_t* d_slot_gen_counts_loc, /* optional [num_slots, V_local] base counts */
    const int32_t* d_row_slot_ids,         /* optional [M] slot index per row */
    const int32_t* d_row_ancestor_tokens,  /* optional [M, 32] root->node draft ancestors */
    const uint32_t* d_row_ancestor_lens,   /* optional [M] ancestor count per row */
    const uint32_t* d_grammar_allowed_bits,/* optional [M, grammar_words_per_row] local bitmask */
    const uint8_t* d_row_grammar_armed,    /* optional [M] 1 if grammar armed on row m */
    const uint8_t* d_row_grammar_any_glob, /* optional [M] 0 triggers fail-closed EOS fallback */
    const uint64_t* d_row_philox_seeds,    /* [M] */
    const uint64_t* d_row_philox_steps,    /* [M] */
    const uint64_t* d_row_seq_positions,   /* [M] base_pos + depth */
    const float* d_row_temperatures,       /* [M] T > 0 */
    const float* d_row_maxima,             /* [M] global eligible, penalized maxima */
    const float* d_row_freq_penalties,     /* optional [M] */
    const float* d_row_pres_penalties,     /* optional [M] */
    ShardedGumbelWinner* d_out_winners,    /* [M] 8 B/row for 16x8 B PAIR_AG16 reduction */
    uint32_t M,
    uint32_t V_local,
    uint32_t vocab_offset,
    uint32_t grammar_words_per_row,
    int32_t eos_token_id,
    cudaStream_t stream);

cudaError_t launch_gpu_sharded_nucleus_radix(
    float* d_scores, const float* d_max, float temperature, const NucleusRadixRow* d_state,
    NucleusRadixBins* d_local, uint32_t rows, uint32_t vocab_local, uint32_t vocab_offset,
    uint32_t id_bits, uint32_t shift, bool mass, cudaStream_t stream,
    const NucleusSampling* d_params = nullptr);

cudaError_t launch_gpu_sharded_nucleus_tree_verify(
    const WireTreeCmd* d_tree_cmd,                   /* [1] device WireTreeCmd (W <= 32) */
    const float* d_local_logits,                     /* [W, V_local] */
    const uint32_t* d_base_gen_counts_loc,           /* optional [V_local] */
    const uint32_t* d_grammar_allowed_bits,          /* optional [W, grammar_words_per_row] */
    const uint8_t* d_node_grammar_armed,             /* optional [W] */
    const uint8_t* d_node_grammar_any_glob,          /* optional [W] */
    const float* d_pivot_lo,                         /* optional [W] current AR16 zoom lo */
    const float* d_pivot_hi,                         /* optional [W] current AR16 zoom hi */
    const float* d_global_tau_thresholds,            /* optional [W] resolved AR16 threshold tau */
    const int32_t* d_global_max_tie_ids,             /* optional [W] tie-break global token ceiling */
    const float* d_global_kept_sum_exp,              /* optional [W] reduced kept partition Z */
    const float* d_global_child_probs,               /* optional [W, 32] AR16-reduced child probs */
    const ShardedGumbelWinner* d_ag16_kept_winners,  /* optional [W, 16] kept Gumbel winners */
    const ShardedGumbelWinner* d_ag16_resid_winners, /* optional [W, 16] non-child residual winners */
    ShardedNucleusAr16Summary* d_out_ar16_summaries, /* [W] 64 B/row AR16 histogram/mass output */
    ShardedGumbelWinner* d_out_local_kept_winners,   /* [W] 8 B/row local kept Gumbel winner */
    ShardedGumbelWinner* d_out_local_resid_winners,  /* [W] 8 B/row local non-child winner */
    GpuTreeVerifyOutcome* d_out_outcome_32b,         /* [1] 32 B/slot final tree verify outcome */
    uint32_t num_nodes,
    uint32_t V_local,
    uint32_t vocab_offset,
    uint32_t grammar_words_per_row,
    int32_t top_k,
    int32_t eos_token_id,
    float frequency_penalty,
    float presence_penalty,
    uint32_t phase, /* 0 = local 64B/row summary & winners, 1 = device tree verify -> 32B outcome */
    cudaStream_t stream);

#endif /* S16_CUDA_DEVICE_COMPILATION */

} // namespace s16::kernels

#endif /* S16_KERNELS_CUH_ */
