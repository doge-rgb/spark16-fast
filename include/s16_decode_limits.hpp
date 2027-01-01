#ifndef S16_DECODE_LIMITS_HPP_
#define S16_DECODE_LIMITS_HPP_

#include <algorithm>
#include <array>
#include <cstddef>
#include <cstdint>
#include <tuple>

#include "s16_config.h"
#include "s16_ctrl_wire.hpp"
#include "s16_kv_state.hpp"
#include "s16_topo.hpp"

namespace s16 {

inline constexpr uint32_t kMaxDecodeRows = 256u;
// The owner can score 24 rows at 16K without an extra index gather.
// Large prefills retain the existing 16 MiB device scratch tile.
inline constexpr uint32_t kDsaScoreBudget = 393216u;
inline constexpr uint32_t kDsaScratchFloats = (16u << 20u) / sizeof(float);
constexpr bool distribute_dsa_scores(uint32_t rows, uint32_t stride, bool prefill) noexcept {
    const size_t scores = size_t(rows) * stride;
    return prefill ? scores >= 131072u : scores > kDsaScoreBudget;
}

// One delta-log row per verified node, shared by all active slots. Prefill
// writes committed state directly and is independent of this limit.
constexpr uint32_t decode_pool_rows(uint32_t max_slots, uint32_t max_tree_nodes) noexcept {
    return std::min(kMaxDecodeRows, std::min(max_slots, kMaxDecodeRows) *
        std::clamp(max_tree_nodes, 1u, S16_DSPARK_MAX_TREE_NODES));
}

// Validate the storage positions separately from the depth used for
// visibility. Parents are global batch indices, including for a later slot.
inline uint32_t decode_visible_length(const WireRowMeta* rows, uint32_t first,
                                      uint32_t count, uint32_t prefix) noexcept {
    if (!count || count > S16_DSPARK_MAX_TREE_NODES) return 0u;
    uint32_t depth[S16_DSPARK_MAX_TREE_NODES]{};
    uint32_t longest = 0u;
    for (uint32_t i = 0; i < count; ++i) {
        const auto& row = rows[first + i];
        if (row.pos < 0 || static_cast<uint32_t>(row.pos) != prefix + i) return 0u;
        const uint32_t parent = static_cast<uint32_t>(row.parent_row) - first;
        if (!i ? row.parent_row != -1 : parent >= i) return 0u;
        depth[i] = i ? depth[parent] + 1u : 1u;
        longest = std::max(longest, depth[i]);
    }
    return prefix + longest;
}

enum class RouterShard { None, Bf16, Mxfp8 };

constexpr RouterShard router_shard(uint32_t world, uint32_t experts, bool dense_mx,
                                   bool routed_down_mx) noexcept {
    if (world != 16u || !experts || experts % world) return RouterShard::None;
    return dense_mx && routed_down_mx ? RouterShard::Mxfp8 : RouterShard::Bf16;
}

// Only the size of the KDA staging tile is captured. The device reads
// the exact span counts and parents from the replay metadata.
constexpr uint32_t span_bucket(uint32_t s) noexcept {
    return s <= 1u ? 1u : s <= 4u ? 4u : s <= 8u ? 8u :
           s <= 16u ? 16u : s <= 24u ? 24u : 32u;
}

// A cold page can be copied into the hot range by prefix COW or by a
// tree crossing a page boundary. Track only the committed tokens that are
// actually available on every peer. Speculative writes are checked by page.
struct MlaReplicaCoverage {
    static_assert(kKvPageTokens == 64u);
    static constexpr uint32_t max_pages = 512u;
    uint32_t pages = 0;
    std::array<uint64_t, max_pages> valid{};

    void copy_page(uint32_t src, uint32_t dst) noexcept {
        if (dst < pages) valid[dst] = src < pages ? valid[src] : 0u;
    }

    void write(uint32_t page, uint32_t pos, bool available = true) noexcept {
        if (page >= pages) return;
        const auto bit = uint64_t{1} << (pos % kKvPageTokens);
        if (available) valid[page] |= bit;
        else valid[page] &= ~bit;
    }

    bool covers(const uint32_t* table, size_t count, uint32_t prefix, uint32_t nodes) const noexcept {
        if (!pages || !table || !nodes) return false;
        const size_t need = (size_t(prefix) + nodes + kKvPageTokens - 1u) / kKvPageTokens;
        if (need > count) return false;
        for (size_t i = 0; i < need; ++i) {
            const auto page = table[i];
            if (page >= pages) return false;
            const auto n = std::min(prefix, kKvPageTokens);
            const auto mask = n == 64u ? UINT64_MAX : (uint64_t{1} << n) - 1u;
            if ((valid[page] & mask) != mask) return false;
            prefix -= n;
        }
        return true;
    }
};

constexpr uint64_t dsa_query_positions(const S16ClusterTopology& topo) noexcept {
    uint64_t positions = 0u;
    for (uint32_t dest = 0; dest < 16u; ++dest)
        positions |= uint64_t(topo.entry(dest).island_pos) << (4u * dest);
    return positions;
}

constexpr uint64_t dsa_scorer_ranks(const S16ClusterTopology& topo, uint32_t rank) noexcept {
    uint64_t ranks = 0u;
    for (uint32_t pos = 0; pos < S16ClusterTopology::kOwnerCacheWays; ++pos)
        ranks |= uint64_t(topo.rank_at(topo.entry(rank).island_group, pos)) << (4u * pos);
    return ranks;
}

constexpr uint32_t prefill_rs_slices(uint32_t rows, uint32_t requested) noexcept {
    if (rows < 512u) return 1u;
    if (requested == UINT32_MAX) return 4u;
    return requested == 2u || requested == 4u ? requested : 1u;
}

constexpr uint32_t kda_wy_rows(uint32_t rows, const uint32_t (&snap)[3]) noexcept {
    const uint32_t aligned = rows & ~63u;
    for (const auto s : snap) if (s <= aligned && (s & 15u)) return 0u;
    return aligned;
}

// The scheduler broadcasts this choice. The compact residual bank always
// accommodates at least 256 unsharded rows.
constexpr uint32_t sp16_min_rows(const char* value) noexcept {
    constexpr uint32_t default_rows = 64u;
    uint32_t rows = 0u;
    if (value) for (; *value; ++value) {
        if (*value < '0' || *value > '9') return default_rows;
        rows = 10u * rows + uint32_t(*value - '0');
        if (rows > 256u) return default_rows;
    }
    return rows ? rows : default_rows;
}

enum class PrefillMode : uint32_t { Unsplit = 0, Hybrid = 1, Dual = 2 };

constexpr PrefillMode prefill_mode(const char* value) noexcept {
    if (value && value[0] && !value[1]) {
        if (value[0] == '0') return PrefillMode::Unsplit;
        if (value[0] == '2') return PrefillMode::Dual;
    }
    return PrefillMode::Hybrid;
}

constexpr uint32_t prefill_split_rows(uint32_t rows, PrefillMode mode, bool sp,
                                      bool probes, bool visual, size_t spans) noexcept {
    return mode != PrefillMode::Unsplit && sp && rows >= 1024u && !probes && !visual && spans == 1u
        ? (rows / 2u) & ~63u : 0u;
}

// Keep the original span for the tail and the draft ring. Slice-local
// checkpoints must be dense, with an exact-boundary snapshot owned by A.
constexpr PrefillSpan prefill_slice(const PrefillSpan& span, uint32_t first, uint32_t count) noexcept {
    PrefillSpan part{span.slot, 0u, count, {}, {}};
    for (uint32_t j = 0, n = 0; j < 3u; ++j) {
        const auto snap = span.snap_rows[j];
        if (snap > first && snap <= first + count) {
            part.snap_rows[n] = snap - first;
            part.snap_ids[n++] = span.snap_ids[j];
        }
    }
    return part;
}

struct SpRows {
    uint32_t first, count, local_first, local, base, valid;

    constexpr uint32_t packet_row(uint32_t global, uint32_t stride) const noexcept {
        const uint32_t i = global - first;
        return (i / local) * stride + local_first + i % local;
    }
};

constexpr SpRows sp_rows(uint32_t first, uint32_t count, uint32_t rank) noexcept {
    const auto local = (count + 15u) / 16u;
    const auto base = std::min(count, rank * local);
    return {first, count, first / 16u, local, base, std::min(local, count - base)};
}

// The byte ceiling remains authoritative, including for large prefill graphs.
inline constexpr size_t kMaxCachedWholeGraphs = 96u;
inline constexpr std::array<uint32_t, 23> kPrewarmWidths{
    1u, 2u, 3u, 4u, 5u, 6u, 7u, 8u, 9u, 10u, 11u, 12u, 13u, 14u, 15u, 16u,
    18u, 20u, 22u, 24u, 28u, 32u, 40u};
inline constexpr std::array<uint32_t, 5> kPrewarmLongWidths{1u, 8u, 12u, 16u, 24u};

// The cache key includes the KDA grid depth. Warm the wider short-context
// batches with eight slots when possible. The tree limit is per slot.
constexpr uint32_t prewarm_spans(uint32_t rows, uint32_t slots, uint32_t tree_limit) noexcept {
    if (rows >= 22u && slots >= 8u && tree_limit >= (rows + 7u) / 8u) return 8u;
    return slots && rows <= tree_limit ? 1u : 0u;
}

struct WholePassKey {
    uint32_t rows, spans, span_capacity, score_stride;
    bool prefill, sample, sequence_parallel;
    bool use_mla_replica = false;

    bool operator<(const WholePassKey& other) const noexcept {
        return std::tie(rows, spans, span_capacity, score_stride, prefill, sample, sequence_parallel, use_mla_replica)
             < std::tie(other.rows, other.spans, other.span_capacity, other.score_stride,
                        other.prefill, other.sample, other.sequence_parallel, other.use_mla_replica);
    }
};

} // namespace s16

#endif
