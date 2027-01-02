#ifndef S16_KV_STATE_HPP_
#define S16_KV_STATE_HPP_

#include <algorithm>
#include <array>
#include <bit>
#include <cmath>
#include <cstddef>
#include <cstdint>
#include <cstring>
#include <tuple>
#include <unordered_map>
#include <vector>

#include "s16_config.h"
#include "s16_ctrl_wire.hpp"
#include "s16_types.hpp"

namespace s16 {

/* ============================================================================
 * 1. Exact Runtime KV & Indexer Per-Token Formats (Kimi K3.1 Pro DERISKED-v2)
 *
 *  - Sparse-MLA KV (`fp8_ds_mla`):
 *      512 B FP8 E4M3 `c_kv` + 16 B (4 x FP32 per-128 scales) + 128 B BF16 `k_pe`
 *      = 656 B / token / MLA layer.
 *  - Strict-NoPE DSA Indexer (`index_k`):
 *      128 B FP8 E4M3 LayerNormed `k_idx` + 4 B (1 x FP32 scale)
 *      = 132 B / token / MLA layer.
 *  - Intra-Switch 8-Way `OwnerCache` Partitioning (64-token physical pages):
 *      3 owned MLA layers (3 * 656 = 1,968 B/tok)
 *    + 24 replicated DSA `index_k` layers (24 * 132 = 3,168 B/tok)
 *    + 64 B TMA / scale alignment per token
 *    = 5,200 B / token / GPU = 332,800 B / 64-token page!
 *    (1,049,600 tokens = 16,400 pages = 5,457,920,000 B = 5.083 GiB / GPU!)
 * ============================================================================ */

inline constexpr uint32_t kKvPageTokens          = 64u;
inline constexpr uint32_t kRadixCheckpointTokens = 8192u;
inline constexpr uint32_t kInvalidPageId         = 0xFFFFFFFFu;
inline constexpr uint32_t kInvalidKdaSnapshotId  = 0xFFFFFFFFu;
inline constexpr size_t   kVmmGranularityBytes   = 2097152u; /* 2 MiB cuMemCreate slab */

struct MlaFp8TokenEntry {
    fp8_e4m3_t c_kv[S16_K31_KV_LORA_RANK];       /* 512 B */
    float      c_kv_scales[4];                   /*  16 B (4 x per-128 block FP32 scales) */
    bf16_t     k_pe[S16_K31_QK_ROPE_HEAD_DIM];   /* 128 B (unrotated NoPE MQA channels) */
};
static_assert(sizeof(MlaFp8TokenEntry) == 656, "MlaFp8TokenEntry must be exactly 656 bytes");

struct DsaIndexKTokenEntry {
    fp8_e4m3_t k_idx[S16_K31_DSA_INDEX_HEAD_DIM]; /* 128 B */
    float      k_idx_scale;                       /*   4 B */
};
static_assert(sizeof(DsaIndexKTokenEntry) == 132, "DsaIndexKTokenEntry must be exactly 132 bytes");

struct alignas(256) OwnerCachePage64 {
    /* 3 owned MLA layers x 64 tokens x 656 B = 125,952 B */
    MlaFp8TokenEntry    owned_mla[3][kKvPageTokens];
    /* 24 replicated DSA index_k layers x 64 tokens x 132 B = 202,752 B */
    DsaIndexKTokenEntry replicated_index_k[S16_K31_NUM_MLA_LAYERS][kKvPageTokens];
    /* 64 B/tok TMA & metadata alignment pad (64 * 64 = 4,096 B) */
    uint8_t             page_meta_align[kKvPageTokens * 64u];
};
static_assert(sizeof(OwnerCachePage64) == 332800, "OwnerCachePage64 must be 332,800 bytes");
static_assert((sizeof(OwnerCachePage64) / kKvPageTokens) == 5200,
              "OwnerCache must be exactly 5,200 bytes/token/GPU");

struct OwnerCacheGeometry {
    uint32_t page_tokens;
    uint32_t owner_ways;
    uint32_t num_mla_layers;
    uint32_t max_owned_mla_per_gpu;
    size_t   mla_entry_bytes;
    size_t   dsa_entry_bytes;
    size_t   bytes_per_token_per_gpu;
    size_t   bytes_per_page_per_gpu;

    static constexpr OwnerCacheGeometry from_config(
        const S16ModelConfig& cfg,
        uint32_t owner_ways = 8u) noexcept
    {
        OwnerCacheGeometry g{};
        g.page_tokens           = kKvPageTokens;
        g.owner_ways            = (owner_ways > 0u) ? owner_ways : 1u;
        g.num_mla_layers        = cfg.num_mla_layers;
        g.max_owned_mla_per_gpu = (cfg.num_mla_layers + g.owner_ways - 1u) / g.owner_ways;

        const size_t c_kv_scales_bytes = ((cfg.kv_lora_rank + 127u) / 128u) * sizeof(float);
        g.mla_entry_bytes =
            static_cast<size_t>(cfg.kv_lora_rank) +
            c_kv_scales_bytes +
            static_cast<size_t>(cfg.qk_rope_head_dim) * sizeof(bf16_t);

        g.dsa_entry_bytes =
            static_cast<size_t>(cfg.dsa_index_head_dim) + sizeof(float);

        const size_t raw_tok =
            static_cast<size_t>(g.max_owned_mla_per_gpu) * g.mla_entry_bytes +
            static_cast<size_t>(g.num_mla_layers) * g.dsa_entry_bytes;
        /* Add 64 B/tok TMA & page/scale metadata slot (matches OwnerCachePage64: 1968 + 3168 + 64 = 5200 B/tok) */
        g.bytes_per_token_per_gpu = raw_tok + 64u;
        g.bytes_per_page_per_gpu  = g.bytes_per_token_per_gpu * kKvPageTokens;
        return g;
    }
};

/* ============================================================================
 * 2. Deterministic LowestFreeBitmap & COW Elastic VMM Page Pool
 *    All 16 ranks allocate identical physical page_ids with ZERO network traffic!
 * ============================================================================ */

class LowestFreeBitmap {
public:
    explicit LowestFreeBitmap(uint32_t total_items = 0u) { reset(total_items); }

    void reset(uint32_t total_items) {
        capacity_   = total_items;
        free_count_ = total_items;
        const size_t num_words = (static_cast<size_t>(total_items) + 63u) / 64u;
        /* Bit = 1 means FREE, Bit = 0 means ALLOCATED */
        free_bits_.assign(num_words, ~0ULL);
        if (num_words > 0u && (total_items & 63u) != 0u) {
            const uint32_t valid_in_last = total_items & 63u;
            free_bits_.back() = (1ULL << valid_in_last) - 1ULL;
        }
    }

    uint32_t allocate_lowest() noexcept {
        if (free_count_ == 0u) return kInvalidPageId;
        for (size_t w = 0u; w < free_bits_.size(); ++w) {
            const uint64_t mask = free_bits_[w];
            if (mask != 0ULL) {
                const uint32_t bit = static_cast<uint32_t>(std::countr_zero(mask));
                free_bits_[w] &= ~(1ULL << bit);
                --free_count_;
                return static_cast<uint32_t>(w * 64u + bit);
            }
        }
        return kInvalidPageId;
    }

    bool free_item(uint32_t id) noexcept {
        if (id >= capacity_) return false;
        const size_t w = id / 64u;
        const uint64_t m = 1ULL << (id & 63u);
        if ((free_bits_[w] & m) != 0ULL) return false; /* double-free guard */
        free_bits_[w] |= m;
        ++free_count_;
        return true;
    }

    bool is_allocated(uint32_t id) const noexcept {
        if (id >= capacity_) return false;
        return (free_bits_[id / 64u] & (1ULL << (id & 63u))) == 0ULL;
    }

    uint32_t capacity() const noexcept { return capacity_; }
    uint32_t free_count() const noexcept { return free_count_; }
    uint32_t used_count() const noexcept { return capacity_ - free_count_; }

private:
    uint32_t              capacity_   = 0u;
    uint32_t              free_count_ = 0u;
    std::vector<uint64_t> free_bits_;
};

class OwnerCacheVmmPool {
public:
    OwnerCacheVmmPool() = default;

    void init(const OwnerCacheGeometry& geom, uint32_t max_tokens) {
        geom_       = geom;
        max_pages_  = (max_tokens + kKvPageTokens - 1u) / kKvPageTokens;
        bitmap_.reset(max_pages_);
        ref_counts_.assign(max_pages_, 0u);
        mapped_vmm_bytes_ = 0u;
    }

    uint32_t alloc_page() noexcept {
        const uint32_t pid = bitmap_.allocate_lowest();
        if (pid == kInvalidPageId) return kInvalidPageId;
        ref_counts_[pid] = 1u;
        const size_t required_bytes =
            static_cast<size_t>(pid + 1u) * geom_.bytes_per_page_per_gpu;
        if (required_bytes > mapped_vmm_bytes_) {
            mapped_vmm_bytes_ =
                ((required_bytes + kVmmGranularityBytes - 1u) / kVmmGranularityBytes) *
                kVmmGranularityBytes;
        }
        return pid;
    }

    bool retain_cow(uint32_t pid) noexcept {
        if (pid >= max_pages_ || ref_counts_[pid] == 0u) return false;
        ++ref_counts_[pid];
        return true;
    }

    bool release_page(uint32_t pid) noexcept {
        if (pid >= max_pages_ || ref_counts_[pid] == 0u) return false;
        --ref_counts_[pid];
        if (ref_counts_[pid] == 0u) {
            return bitmap_.free_item(pid);
        }
        return true;
    }

    /* Ensures page is exclusively writable (ref_count == 1); allocates new COW copy if shared */
    uint32_t ensure_writable_cow(uint32_t pid, bool& out_copied) noexcept {
        out_copied = false;
        if (pid >= max_pages_ || ref_counts_[pid] == 0u) return kInvalidPageId;
        if (ref_counts_[pid] == 1u) return pid;
        const uint32_t new_pid = alloc_page();
        if (new_pid == kInvalidPageId) return kInvalidPageId;
        --ref_counts_[pid];
        out_copied = true;
        return new_pid;
    }

    uint32_t ref_count(uint32_t pid) const noexcept {
        return (pid < max_pages_) ? ref_counts_[pid] : 0u;
    }
    uint32_t max_pages() const noexcept { return max_pages_; }
    uint32_t used_pages() const noexcept { return bitmap_.used_count(); }
    uint32_t free_pages() const noexcept { return bitmap_.free_count(); }
    size_t   mapped_vmm_bytes() const noexcept { return mapped_vmm_bytes_; }
    const OwnerCacheGeometry& geometry() const noexcept { return geom_; }

private:
    OwnerCacheGeometry    geom_{};
    uint32_t              max_pages_        = 0u;
    size_t                mapped_vmm_bytes_ = 0u;
    LowestFreeBitmap      bitmap_;
    std::vector<uint32_t> ref_counts_;
};

/* ============================================================================
 * 3. KDA Recurrent State & Delta-Log Replay Tree Commit (Prevents 828 MiB/slot OOM!)
 *
 * Per-Slot Committed KDA Footprint at TP=16 (69 KDA layers, 6 local heads, D=128):
 *   - FP32 `ssm_state`  : 69 * 6 * 128 * 128 * 4 B = 27,131,904 B (25.875 MiB / slot / GPU)
 *   - BF16 `conv_state` : 69 * 3 * (6 * 128) * 3 * 2 B = 953,856 B (0.910 MiB / slot / GPU)
 *
 * Why Delta-Log Replay Tree Commit:
 *   Materializing W=32 full tree branches of FP32 `ssm_state` would cost 828 MiB/slot
 *   (51.75 GiB at C=64, 207 GiB at C=256 -> immediate UMA OOM!).
 *   Instead, each slot owns ONE committed `(ssm_state, conv_state)` while verify steps
 *   write compact per-node rank-1 updates `(k_hat[D], v[D], g[D], beta)` + raw conv
 *   inputs into a pooled verify delta log (955,512 B per row at TP16). On verification,
 *   ONLY the `tau` accepted root-to-leaf path nodes (`1 <= tau <= 32`) are replayed
 *   onto the slot's committed `ssm_state` and 3-token `conv_state`.
 * ============================================================================ */

struct KdaStateGeometry {
    uint32_t num_kda_layers;
    uint32_t local_heads;
    uint32_t head_dim;
    uint32_t conv_history_len; /* W_conv - 1 = 3 */
    size_t   ssm_state_elems_per_slot;
    size_t   ssm_state_bytes_per_slot_f32;
    size_t   ssm_snapshot_bytes_per_slot_bf16;
    size_t   conv_state_elems_per_slot;
    size_t   conv_state_bytes_per_slot_bf16;
    size_t   delta_bytes_per_verify_node;       /* (k_hat, v, g and beta in FP32) across 69*local_heads */
    size_t   conv_token_bytes_per_verify_node;  /* (q_raw, k_raw, v_raw in BF16) across 69*local_heads */

    static constexpr KdaStateGeometry from_config(
        const S16ModelConfig& cfg,
        uint32_t tp_size = S16_DEFAULT_WORLD_SIZE) noexcept
    {
        KdaStateGeometry g{};
        const uint32_t tp = (tp_size > 0u) ? tp_size : 1u;
        g.num_kda_layers   = cfg.num_kda_layers;
        g.local_heads      = cfg.kda_num_heads / tp;
        g.head_dim         = cfg.kda_head_dim;
        g.conv_history_len = (cfg.kda_short_conv_kernel > 1u) ? (cfg.kda_short_conv_kernel - 1u) : 3u;

        const size_t layer_heads = static_cast<size_t>(g.num_kda_layers) * g.local_heads;
        g.ssm_state_elems_per_slot       = layer_heads * g.head_dim * g.head_dim;
        g.ssm_state_bytes_per_slot_f32   = g.ssm_state_elems_per_slot * sizeof(float);
        g.ssm_snapshot_bytes_per_slot_bf16 = g.ssm_state_elems_per_slot * sizeof(bf16_t);

        g.conv_state_elems_per_slot      =
            static_cast<size_t>(g.num_kda_layers) * 3u *
            (static_cast<size_t>(g.local_heads) * g.head_dim) * g.conv_history_len;
        g.conv_state_bytes_per_slot_bf16 = g.conv_state_elems_per_slot * sizeof(bf16_t);

        /* Rank-1 delta tuple per (layer, local_head): k_hat[D], v[D], g[D], beta, all FP32 */
        const size_t per_lh_delta = (3u * static_cast<size_t>(g.head_dim) + 1u) * sizeof(float);
        g.delta_bytes_per_verify_node = layer_heads * per_lh_delta;

        /* Pre-conv raw token (q_raw[D], k_raw[D], v_raw[D] BF16) for updating 3-tok rolling conv_state */
        g.conv_token_bytes_per_verify_node =
            layer_heads * 3u * static_cast<size_t>(g.head_dim) * sizeof(bf16_t);
        return g;
    }

    constexpr size_t committed_slot_bytes() const noexcept {
        return ssm_state_bytes_per_slot_f32 + conv_state_bytes_per_slot_bf16;
    }
    constexpr size_t radix_snapshot_bytes_bf16() const noexcept {
        return ssm_snapshot_bytes_per_slot_bf16 + conv_state_bytes_per_slot_bf16;
    }
    constexpr size_t radix_snapshot_bytes_f32() const noexcept {
        return ssm_state_bytes_per_slot_f32 + conv_state_bytes_per_slot_bf16;
    }
};

/* Exact FP32 rank-1 KDA step helper:
 *   S_tilde[v, d] = S_prev[v, d] * exp(g[d])
 *   delta[v]      = beta * (v_vec[v] - sum_d S_tilde[v, d] * k_hat[d])
 *   S_next[v, d]  = S_tilde[v, d] + delta[v] * k_hat[d] */
inline void kda_apply_rank1_step_f32(
    const float* s_prev, /* [D, D] row-major [v, d] */
    float* s_next,       /* [D, D] (may alias s_prev for in-place commit replay!) */
    const float* k_hat,  /* [D] */
    const float* v_vec,  /* [D] */
    const float* g_log,  /* [D] in (-5.0, 0.0) */
    float beta,          /* scalar in (0, 1) */
    uint32_t head_dim) noexcept
{
#if defined(__clang__)
#pragma clang fp contract(off)
#endif
    float exp_g[256]{};
    for (uint32_t d = 0u; d < head_dim; ++d) {
        exp_g[d] = std::exp(g_log[d]);
    }
    for (uint32_t v = 0u; v < head_dim; ++v) {
        const float* row_in = s_prev + static_cast<size_t>(v) * head_dim;
        float* row_out      = s_next + static_cast<size_t>(v) * head_dim;
        float st_row[256];
        float pred = 0.0f;
        for (uint32_t d = 0u; d < head_dim; ++d) {
            const float st = row_in[d] * exp_g[d];
            st_row[d] = st;
            pred += st * k_hat[d];
        }
        const float delta_v = beta * (v_vec[v] - pred);
        for (uint32_t d = 0u; d < head_dim; ++d) {
            row_out[d] = st_row[d] + delta_v * k_hat[d];
        }
    }
}

/* Pooled Delta-Log Replay KDA Tree Commit Manager (Supports C <= 256 slots, W <= 32 tree nodes) */
class KdaDeltaLogSlotManager {
public:
    struct SlotDeltaSlice {
        uint32_t base_verify_row = 0u;
        uint16_t num_tree_nodes  = 0u;
        bool     active          = false;
    };

    void init(
        const KdaStateGeometry& geom,
        uint32_t max_slots = S16_DEFAULT_MAX_SLOTS,
        uint32_t verify_row_pool_capacity = 2048u)
    {
        geom_         = geom;
        max_slots_    = std::min<uint32_t>(max_slots, S16_MAX_SLOTS);
        pool_rows_    = std::max<uint32_t>(verify_row_pool_capacity, kMaxWireTreeNodes);
        cursor_row_   = 0u;
        slot_slices_.assign(max_slots_, SlotDeltaSlice{});
    }

    void begin_verify_step() noexcept {
        cursor_row_ = 0u;
        for (auto& s : slot_slices_) s = SlotDeltaSlice{};
    }

    /* Reserves [base_row .. base_row + num_nodes) in the shared step delta log for W <= 32 tree nodes */
    bool allocate_tree_delta_slice(
        uint32_t slot,
        uint16_t num_tree_nodes,
        uint32_t& out_base_row) noexcept
    {
        if (slot >= max_slots_ || num_tree_nodes == 0u || num_tree_nodes > kMaxWireTreeNodes) {
            return false;
        }
        if (cursor_row_ + num_tree_nodes > pool_rows_) {
            return false;
        }
        out_base_row = cursor_row_;
        slot_slices_[slot] = SlotDeltaSlice{cursor_row_, num_tree_nodes, true};
        cursor_row_ += num_tree_nodes;
        return true;
    }

    const SlotDeltaSlice* slice_for_slot(uint32_t slot) const noexcept {
        if (slot >= max_slots_ || !slot_slices_[slot].active) return nullptr;
        return &slot_slices_[slot];
    }

    /* Exact host/oracle Delta-Log Replay for one (layer, head) over accepted root-to-leaf path:
     * Replays ONLY the `tau` accepted nodes (`accepted_path[0..tau-1]`) in-place onto `committed_ssm`
     * and shifts the last `<= 3` raw tokens into `committed_conv_hist`! */
    static void replay_accepted_path_single_head(
        float* committed_ssm,               /* [D, D] FP32 in-place */
        bf16_t* committed_conv_hist_qkv,    /* [3 (q,k,v), conv_hist_len, D] BF16 in-place */
        uint32_t head_dim,
        uint32_t conv_hist_len,
        const uint16_t* accepted_path,      /* [tau] node indices in 0..W-1 */
        uint32_t tau,
        const float* tree_k_hat,            /* [W, D] */
        const float* tree_v,                /* [W, D] */
        const float* tree_g,                /* [W, D] */
        const float* tree_beta,             /* [W] */
        const bf16_t* tree_raw_qkv          /* [W, 3, D] */) noexcept
    {
        for (uint32_t step = 0u; step < tau; ++step) {
            const uint32_t node = accepted_path[step];
            kda_apply_rank1_step_f32(
                committed_ssm,
                committed_ssm,
                tree_k_hat + static_cast<size_t>(node) * head_dim,
                tree_v     + static_cast<size_t>(node) * head_dim,
                tree_g     + static_cast<size_t>(node) * head_dim,
                tree_beta[node],
                head_dim);

            /* Advance rolling 3-token causal conv1d history for q, k, v */
            if (committed_conv_hist_qkv && tree_raw_qkv && conv_hist_len > 0u) {
                for (uint32_t ch = 0u; ch < 3u; ++ch) {
                    bf16_t* hist =
                        committed_conv_hist_qkv +
                        static_cast<size_t>(ch) * conv_hist_len * head_dim;
                    for (uint32_t h = 0u; h + 1u < conv_hist_len; ++h) {
                        std::memcpy(
                            hist + static_cast<size_t>(h) * head_dim,
                            hist + static_cast<size_t>(h + 1u) * head_dim,
                            static_cast<size_t>(head_dim) * sizeof(bf16_t));
                    }
                    const bf16_t* src_tok =
                        tree_raw_qkv + (static_cast<size_t>(node) * 3u + ch) * head_dim;
                    std::memcpy(
                        hist + static_cast<size_t>(conv_hist_len - 1u) * head_dim,
                        src_tok,
                        static_cast<size_t>(head_dim) * sizeof(bf16_t));
                }
            }
        }
    }

    size_t total_committed_bytes() const noexcept {
        return static_cast<size_t>(max_slots_) * geom_.committed_slot_bytes();
    }
    size_t total_delta_pool_bytes() const noexcept {
        return static_cast<size_t>(pool_rows_) *
               (geom_.delta_bytes_per_verify_node + geom_.conv_token_bytes_per_verify_node);
    }
    uint32_t max_slots() const noexcept { return max_slots_; }
    uint32_t pool_rows() const noexcept { return pool_rows_; }
    const KdaStateGeometry& geometry() const noexcept { return geom_; }

private:
    KdaStateGeometry            geom_{};
    uint32_t                    max_slots_  = 0u;
    uint32_t                    pool_rows_  = 0u;
    uint32_t                    cursor_row_ = 0u;
    std::vector<SlotDeltaSlice> slot_slices_;
};

/* Ref-counted pool for BF16-compressed (13.85 MiB) or FP32 (26.79 MiB) Radix KDA block snapshots */
class KdaSnapshotPool {
public:
    // The coordinator, worker metadata and device storage must allocate
    // exactly the same snapshot IDs, independently of the KV pool size.
    // At full KV expansion, 64 lossless snapshots leave 10.34 GiB on rank 0.
    static constexpr uint32_t gpu_capacity(uint32_t pages) noexcept {
        return pages < 16u ? 16u : (pages > 64u ? 64u : pages);
    }

    void init(uint32_t max_snapshots, bool compress_ssm_bf16 = true) {
        max_snapshots_     = max_snapshots;
        compress_ssm_bf16_ = compress_ssm_bf16;
        bitmap_.reset(max_snapshots);
        ref_counts_.assign(max_snapshots, 0u);
    }

    uint32_t alloc_snapshot() noexcept {
        const uint32_t sid = bitmap_.allocate_lowest();
        if (sid == kInvalidKdaSnapshotId) return kInvalidKdaSnapshotId;
        ref_counts_[sid] = 1u;
        return sid;
    }

    bool retain(uint32_t sid) noexcept {
        if (sid >= max_snapshots_ || ref_counts_[sid] == 0u) return false;
        ++ref_counts_[sid];
        return true;
    }

    bool release(uint32_t sid) noexcept {
        if (sid >= max_snapshots_ || ref_counts_[sid] == 0u) return false;
        --ref_counts_[sid];
        if (ref_counts_[sid] == 0u) {
            return bitmap_.free_item(sid);
        }
        return true;
    }

    static inline void pack_ssm_f32_to_bf16(const float* src, bf16_t* dst, size_t elems) noexcept {
        for (size_t i = 0u; i < elems; ++i) dst[i] = bf16_t::from_float(src[i]);
    }
    static inline void unpack_ssm_bf16_to_f32(const bf16_t* src, float* dst, size_t elems) noexcept {
        for (size_t i = 0u; i < elems; ++i) dst[i] = src[i].to_float();
    }

    uint32_t used_snapshots() const noexcept { return bitmap_.used_count(); }
    uint32_t free_snapshots() const noexcept { return bitmap_.free_count(); }
    bool     is_bf16_compressed() const noexcept { return compress_ssm_bf16_; }

private:
    uint32_t              max_snapshots_     = 0u;
    bool                  compress_ssm_bf16_ = true;
    LowestFreeBitmap      bitmap_;
    std::vector<uint32_t> ref_counts_;
};

/* ============================================================================
 * 4. Unified Hybrid Radix Prefix Cache (Co-Snapshots BOTH MLA/DSA Pages & KDA State!)
 *
 * CRITICAL HYBRID INVARIANT:
 *   In Kimi K3.1 Pro (69 KDA + 24 Sparse-MLA+DSA), a cached prefix of N tokens
 *   is ONLY mathematically resumable at a node that holds BOTH:
 *     (1) All complete OwnerCache pages and a CoW tail when N % 64 != 0, AND
 *     (2) A valid `kda_snapshot_id` capturing all 69 KDA layers' `ssm_state` + `conv_state`
 *         at exact token position N!
 *   `match_longest_valid_prefix()` NEVER returns an orphan MLA-only prefix without KDA state,
 *   and always leaves >= 1 uncached suffix token so the target forward pass emits next logits.
 * ============================================================================ */

struct RadixMatchResult {
    uint32_t              matched_tokens   = 0u; /* Strictly < prompt_len */
    uint32_t              kda_snapshot_id  = kInvalidKdaSnapshotId;
    std::vector<uint32_t> mla_page_ids;          /* Length = ceil(matched_tokens / 64) */
};

class HybridRadixPrefixCache {
public:
    void init(OwnerCacheVmmPool* kv_pool, KdaSnapshotPool* kda_pool, uint64_t cache_namespace_id = 1ULL) {
        kv_pool_      = kv_pool;
        kda_pool_     = kda_pool;
        namespace_id_ = cache_namespace_id;
        tick_         = 1ULL;
        nodes_.clear();
        recycled_.clear();
        nodes_.push_back(TrieNode{}); /* Node 0 = virtual root */
    }

    /* Inserts a prefix of `num_blocks` 64-token pages; attaches COW refs to MLA pages
     * and attaches a KDA recurrent/conv snapshot at the terminal block boundary! */
    bool insert_checkpoint(
        uint64_t cache_salt_hash,
        const int32_t* token_ids,
        uint32_t num_blocks,
        const uint32_t* mla_page_ids,
        uint32_t terminal_kda_snapshot_id)
    {
        return num_blocks <= UINT32_MAX / kKvPageTokens &&
               insert_exact_checkpoint(cache_salt_hash, token_ids, num_blocks * kKvPageTokens,
                                       mla_page_ids, terminal_kda_snapshot_id);
    }

    // A partial page is a terminal sibling of the full-page edge. Descendants
    // always use full edges, so branches can share the same physical page
    // without requiring the unused portion to contain identical tokens.
    bool insert_exact_checkpoint(
        uint64_t cache_salt_hash, const int32_t* token_ids, uint32_t exact_token_len,
        const uint32_t* mla_page_ids, uint32_t terminal_kda_snapshot_id)
    {
        if (!kv_pool_ || !kda_pool_ || !exact_token_len || !token_ids || !mla_page_ids) return false;
        const uint32_t num_blocks = (exact_token_len - 1u) / kKvPageTokens + 1u;
        for (uint32_t b = 0; b < num_blocks; ++b)
            if (!kv_pool_->ref_count(mla_page_ids[b])) return false;
        if (!kda_pool_->retain(terminal_kda_snapshot_id)) return false;
        const uint64_t now = ++tick_;
        uint32_t cur = 0u;

        for (uint32_t b = 0u; b < num_blocks; ++b) {
            const int32_t* blk_toks = token_ids + static_cast<size_t>(b) * kKvPageTokens;
            const uint32_t offset = b * kKvPageTokens;
            const uint32_t len = std::min(kKvPageTokens, exact_token_len - offset);
            const uint64_t h = hash_block(cache_salt_hash, blk_toks, len);

            uint32_t next_idx = find_child(cur, cache_salt_hash, h, blk_toks, len, offset + len);
            if (next_idx == 0u) {
                kv_pool_->retain_cow(mla_page_ids[b]);
                TrieNode child{};
                child.parent_idx      = cur;
                child.exact_token_len = offset + len;
                child.salt_hash       = cache_salt_hash;
                child.block_hash      = h;
                child.mla_page_id     = mla_page_ids[b];
                child.kda_snapshot_id = kInvalidKdaSnapshotId;
                child.last_access     = now;
                std::memcpy(child.tokens.data(), blk_toks, len * sizeof(int32_t));

                if (recycled_.empty()) {
                    next_idx = static_cast<uint32_t>(nodes_.size());
                    nodes_.push_back(child);
                } else {
                    next_idx = recycled_.back();
                    recycled_.pop_back();
                    nodes_[next_idx] = child;
                }
                nodes_[cur].children.push_back(next_idx);
            } else {
                nodes_[next_idx].last_access = now;
            }
            cur = next_idx;
        }

        /* Attach or replace the KDA recurrent/conv state snapshot at the terminal block */
        if (nodes_[cur].kda_snapshot_id != kInvalidKdaSnapshotId) {
            kda_pool_->release(nodes_[cur].kda_snapshot_id);
        }
        nodes_[cur].kda_snapshot_id = terminal_kda_snapshot_id;
        return true;
    }

    /* Always leave >= 1 uncached suffix token for target forward logit emission. */
    RadixMatchResult match_longest_valid_prefix(
        uint64_t cache_salt_hash,
        const int32_t* prompt_tokens,
        uint32_t prompt_len)
    {
        RadixMatchResult res{};
        if (!prompt_tokens || prompt_len <= 1u || nodes_.empty()) return res;
        uint32_t cur = 0u;
        uint32_t best_node = 0u;
        for (;;) {
            const uint32_t offset = nodes_[cur].exact_token_len;
            uint32_t next = 0u;
            for (const auto idx : nodes_[cur].children) {
                const auto& child = nodes_[idx];
                if (child.salt_hash != cache_salt_hash || child.exact_token_len >= prompt_len) continue;
                const uint32_t len = child.exact_token_len - offset;
                if (std::memcmp(child.tokens.data(), prompt_tokens + offset, len * sizeof(int32_t))) continue;
                if (child.kda_snapshot_id != kInvalidKdaSnapshotId &&
                    child.exact_token_len > nodes_[best_node].exact_token_len)
                    best_node = idx;
                if (len == kKvPageTokens) next = idx;
            }
            if (!next) break;
            cur = next;
        }

        // Only resumable hits are broadcast to workers. Touch exactly the
        // restored path so rank-only misses leave the LRU order unchanged.
        if (best_node) {
            res.matched_tokens  = nodes_[best_node].exact_token_len;
            const uint32_t best_blocks = (res.matched_tokens - 1u) / kKvPageTokens + 1u;
            res.kda_snapshot_id = nodes_[best_node].kda_snapshot_id;
            res.mla_page_ids.resize(best_blocks);
            const uint64_t now = ++tick_;
            for (uint32_t b = best_blocks; b > 0u; --b) {
                auto& node = nodes_[best_node];
                node.last_access = now;
                res.mla_page_ids[b - 1u] = node.mla_page_id;
                best_node = node.parent_idx;
            }
        }
        return res;
    }

    // Protect the extending slot's full-page path from leaf eviction.
    // If it is the only remaining checkpoint, the tip can also be recycled.
    uint32_t alloc_snapshot_for_slot(const std::vector<uint32_t>& slot_pages) {
        if (!kda_pool_) return kInvalidKdaSnapshotId;
        auto id = kda_pool_->alloc_snapshot();
        while (id == kInvalidKdaSnapshotId) {
            if (!evict_lru_leaves_impl(1u, slot_pages) && !evict_lru_leaves(1u)) break;
            id = kda_pool_->alloc_snapshot();
        }
        return id;
    }

    uint32_t evict_lru_leaves(uint32_t max_leaves_to_evict) {
        return evict_lru_leaves_impl(max_leaves_to_evict, {});
    }

    uint32_t live_cached_blocks() const noexcept {
        uint32_t c = 0u;
        for (size_t i = 1u; i < nodes_.size(); ++i) {
            if (nodes_[i].alive) ++c;
        }
        return c;
    }

private:
    static constexpr uint32_t snapshot_retention_tier(uint32_t exact_token_len) noexcept {
        if (!exact_token_len || exact_token_len % kRadixCheckpointTokens) return 0u;
        return 1u + std::countr_zero(exact_token_len / kRadixCheckpointTokens);
    }

    /* Prefer unpinned LRU leaves, then reclaim standalone internal KDA snapshots. */
    uint32_t evict_lru_leaves_impl(uint32_t max_leaves_to_evict,
                                   const std::vector<uint32_t>& slot_pages) {
        uint32_t evicted = 0u;
        while (evicted < max_leaves_to_evict) {
            uint32_t victim = 0u;
            uint64_t oldest = UINT64_MAX;
            for (uint32_t idx = 1u; idx < nodes_.size(); ++idx) {
                const auto& n = nodes_[idx];
                if (!n.alive || !n.children.empty() || n.active_pins > 0u) continue;
                // A shared full page is pinned for this allocation only. Partial
                // terminal siblings cannot become ancestors of a longer prompt.
                if (n.exact_token_len % kKvPageTokens == 0u) {
                    const auto block = n.exact_token_len / kKvPageTokens - 1u;
                    if (block < slot_pages.size() && slot_pages[block] == n.mla_page_id) continue;
                }
                if (n.last_access < oldest) {
                    oldest = n.last_access;
                    victim = idx;
                }
            }
            if (victim == 0u) {
                // Insertion touches every ancestor at the same tick. Keep the
                // coarser grids longest, breaking ties identically on all ranks.
                auto best = std::tuple{UINT64_MAX, UINT32_MAX, UINT32_MAX};
                for (uint32_t idx = 1u; idx < nodes_.size(); ++idx) {
                    const auto& n = nodes_[idx];
                    if (!n.alive || n.active_pins > 0u ||
                        n.kda_snapshot_id == kInvalidKdaSnapshotId) continue;
                    // Only shared full-page leaves remain. Once the slot
                    // extends past one, its old tip is effectively internal:
                    // keep the page but let e.g. 1016K yield its ID to 1M.
                    if (n.children.empty() && n.exact_token_len / kKvPageTokens >= slot_pages.size()) continue;
                    const auto key = std::tuple{n.last_access, snapshot_retention_tier(n.exact_token_len), idx};
                    if (key < best) {
                        best = key;
                        victim = idx;
                    }
                }
                if (victim == 0u || !kda_pool_) break;
                auto& vn = nodes_[victim];
                kda_pool_->release(vn.kda_snapshot_id);
                vn.kda_snapshot_id = kInvalidKdaSnapshotId;
                ++evicted;
                continue;
            }

            auto& vn = nodes_[victim];
            if (kv_pool_ && vn.mla_page_id != kInvalidPageId) {
                kv_pool_->release_page(vn.mla_page_id);
            }
            if (kda_pool_ && vn.kda_snapshot_id != kInvalidKdaSnapshotId) {
                kda_pool_->release(vn.kda_snapshot_id);
            }
            auto& p_children = nodes_[vn.parent_idx].children;
            p_children.erase(std::remove(p_children.begin(), p_children.end(), victim),
                             p_children.end());
            vn.alive           = false;
            vn.mla_page_id     = kInvalidPageId;
            vn.kda_snapshot_id = kInvalidKdaSnapshotId;
            recycled_.push_back(victim);
            ++evicted;
        }
        return evicted;
    }

    struct TrieNode {
        bool                                   alive           = true;
        uint32_t                               parent_idx      = 0u;
        uint32_t                               exact_token_len = 0u;
        uint32_t                               active_pins     = 0u;
        uint64_t                               salt_hash       = 0ULL;
        uint64_t                               block_hash      = 0ULL;
        uint64_t                               last_access     = 0ULL;
        uint32_t                               mla_page_id     = kInvalidPageId;
        uint32_t                               kda_snapshot_id = kInvalidKdaSnapshotId;
        std::array<int32_t, kKvPageTokens>     tokens{};
        std::vector<uint32_t>                  children;
    };

    uint64_t hash_block(uint64_t salt, const int32_t* toks, uint32_t len) const noexcept {
        uint64_t h = 14695981039346656037ULL ^ namespace_id_ ^ (salt * 1099511628211ULL);
        for (uint32_t i = 0u; i < len; ++i) {
            uint64_t v = static_cast<uint32_t>(toks[i]);
            h ^= v;
            h *= 1099511628211ULL;
        }
        return h;
    }

    uint32_t find_child(
        uint32_t parent_idx,
        uint64_t salt,
        uint64_t blk_hash,
        const int32_t* blk_toks, uint32_t len, uint32_t exact_token_len) const noexcept
    {
        for (uint32_t c_idx : nodes_[parent_idx].children) {
            const auto& c = nodes_[c_idx];
            if (!c.alive || c.salt_hash != salt || c.block_hash != blk_hash ||
                c.exact_token_len != exact_token_len) continue;
            if (std::memcmp(c.tokens.data(), blk_toks, len * sizeof(int32_t)) == 0) {
                return c_idx;
            }
        }
        return 0u;
    }

    OwnerCacheVmmPool*    kv_pool_      = nullptr;
    KdaSnapshotPool*      kda_pool_     = nullptr;
    uint64_t              namespace_id_ = 1ULL;
    uint64_t              tick_         = 0ULL;
    std::vector<TrieNode> nodes_;
    std::vector<uint32_t> recycled_;
};

} // namespace s16

#endif /* S16_KV_STATE_HPP_ */
