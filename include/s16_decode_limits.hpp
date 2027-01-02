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
#include "s16_runtime_modes.hpp"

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
    static_assert(max_pages * kKvPageTokens == kMaxMlaReplicaTokens);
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

inline constexpr uint64_t kDsaLogicalRanks = 0xfedcba9876543210ULL;
inline constexpr uint32_t kDsaAuto16MinStride = 49152u;

struct DsaShard {
    uint32_t ways, chunk, begin, end;
    bool routed;
};

// Only the eight-way path duplicates query slices across islands. Empty
// shards still send a padded slice and participate in both exchanges.
constexpr DsaShard dsa_shard(uint32_t requested, uint32_t world, uint32_t rank, uint32_t pos,
                            uint32_t rows, uint32_t stride, bool prefill, bool owner_cache,
                            bool replica, bool owns_layer, size_t half, size_t q_bytes,
                            size_t row_bytes) noexcept {
    const bool distribute = world == 16u && distribute_dsa_scores(rows, stride, prefill);
    // Replicas already pay for PairGather. Otherwise stay within each
    // island until the scoring work outweighs the cross-island exchange.
    const uint32_t eff_ways = requested ? requested : ((replica || stride > kDsaAuto16MinStride) ? 16u : 8u);
    const auto can_route = [&](size_t n) {
        return prefill && q_bytes && q_bytes % 16u == 0 && n * q_bytes <= half / 16u;
    };
    const auto shard = [&](uint32_t ways, uint32_t index) {
        const uint32_t chunk = (rows + ways - 1u) / ways;
        const uint32_t begin = std::min(rows, index * chunk);
        return DsaShard{ways, chunk, begin, std::min(rows, begin + chunk), can_route(chunk)};
    };
    if (distribute && eff_ways == 16u && rows >= 16u) {
        const auto all = shard(16u, rank);
        if (all.routed && all.chunk * row_bytes <= half / 16u) return all;
    }
    constexpr auto ways = S16ClusterTopology::kOwnerCacheWays;
    if (distribute && owner_cache && rows >= ways) {
        const auto island = shard(ways, pos);
        if (island.chunk * row_bytes <= half / (replica ? 16u : ways)) return island;
    }
    return {1u, rows, 0u, owns_layer || replica ? rows : 0u, false};
}

struct DsaScratchPlan {
    uint32_t rows;
    bool reclaimed;
    bool radix;
};

constexpr DsaScratchPlan dsa_scratch_plan(uint32_t rows, uint32_t stride, size_t available,
                                         size_t radix_per_row, uint32_t requested) noexcept {
    const size_t score = size_t(stride) * sizeof(float);
    const size_t per_row = score + radix_per_row;
    for (uint32_t n : {32u, 16u, 8u}) {
        if ((!requested || n <= requested) && per_row <= available / n)
            return {std::min(rows, n), true, radix_per_row != 0};
    }
    // Small activation slabs may lack even eight rows. Partition the
    // original score budget between scores and histograms in that case.
    const size_t original = kDsaScratchFloats * sizeof(float);
    const bool radix = radix_per_row && per_row <= original;
    const size_t fit = original / (radix ? per_row : score);
    return {std::min({rows, requested ? requested : 32u, uint32_t(std::max(size_t(1), fit))}),
            false, radix};
}

// Auto avoids repeated dictionary broadcasts. Forced broadcast can tile
// the dictionary when the owner would already use an unsplit reduction.
constexpr bool mla_broadcast_requested(MlaLongMode mode, bool large, bool unsplit,
                                       bool fits_single_packet = true) noexcept {
    return mode == MlaLongMode::Auto ? (large && fits_single_packet)
                                     : (mode == MlaLongMode::Broadcast && unsplit);
}

// Balance the number of rows across the available wire tiles.
constexpr uint32_t owner_mla_tile_rows(uint32_t rows, size_t half, size_t query_row,
                                       size_t context_row) noexcept {
    const auto width = std::max(query_row, context_row);
    const auto cap = width ? half / S16ClusterTopology::kOwnerCacheWays / width : 0u;
    if (!cap || !rows) return 0;
    const auto tiles = 1u + (rows - 1u) / cap;
    return uint32_t(1u + (rows - 1u) / tiles);
}

// The SP hidden packet has one padded row per rank, while routed-down
// sends exactly the live rows. A and B share neither region.
constexpr size_t routed_gather_offset(uint32_t rows, uint32_t first, size_t hidden_row,
                                      size_t routed_row) noexcept {
    return size_t((rows + 15u) & ~15u) * hidden_row + size_t(first) * routed_row;
}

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

// Rank zero broadcasts the SP decision. Provision the unsharded prompt
// tail up to the same threshold on all workers.
constexpr uint32_t sp16_min_rows(const char* value) noexcept {
    const auto rows = parse_sp16_rows(value);
    return rows ? rows : 64u;
}

constexpr uint32_t unsharded_rows(uint32_t threshold, uint32_t delta, uint32_t drafts) noexcept {
    return std::max({256u, threshold - 1u, delta, drafts});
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

// The byte ceiling can limit the cache before it reaches the entry cap.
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
