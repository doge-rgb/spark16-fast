#ifndef S16_EP2_SHUFFLE_HPP_
#define S16_EP2_SHUFFLE_HPP_

#include <array>
#include <cstddef>
#include <cstdint>
#include <cstdlib>
#include <cstring>

#include "s16_ep16_repack.hpp"
#include "s16_topo.hpp"
#include "s16_types.hpp"

namespace s16 {

// Global IDs are sorted in both the router and the packed expert plane.
// UINT32_MAX compares above every local prefix, including the M=1 CSR scan.
struct MoeExpertRange {
    uint32_t begin0 = 0, count0 = 0, begin1 = 0, count1 = 0;

    S16_HOST_DEVICE constexpr uint32_t size() const noexcept { return count0 + count1; }
    S16_HOST_DEVICE constexpr uint32_t local(uint32_t id) const noexcept {
        const uint32_t a = id - begin0, b = id - begin1;
        return a < count0 ? a : (b < count1 ? count0 + b : UINT32_MAX);
    }
    constexpr bool valid(uint32_t experts) const noexcept {
        return begin0 <= experts && count0 <= experts - begin0 &&
               (!count1 || (begin1 >= begin0 + count0 && begin1 <= experts && count1 <= experts - begin1));
    }
};
static_assert(sizeof(MoeExpertRange) == 16);

namespace ep2 {

using ep16::Plane;
constexpr uint32_t kLocalExperts = 112u;
constexpr uint32_t kWidth = 384u;
constexpr uint32_t kLatent = 3584u;

inline bool enabled() noexcept {
    const char* value = std::getenv("S16_MOE_EP2_TP8");
    return !value || std::strcmp(value, "0") != 0;
}

struct Vote {
    uint32_t group, ep_rank, tp_rank, ready;
};

struct Plan {
    std::array<uint32_t, 4> peers{};
    uint32_t slot = 0;
    MoeExpertRange experts{};
};

// All ranks validate all four buckets before starting any pairwise exchange.
// Index by the source pack coordinates to sort without assuming a rank order.
inline bool make_plan(const S16ClusterTopology& topo, const std::array<Vote, 16>& votes,
                      uint32_t rank, Plan& plan) noexcept {
    if (rank >= votes.size()) return false;
    uint32_t source[8][2]{}; // rank + 1, zero denotes a missing source
    for (uint32_t r = 0; r < votes.size(); ++r) {
        const auto& v = votes[r];
        if (!v.ready || v.group >= 2u || v.group != topo.entry(r).island_group ||
            v.ep_rank >= 8u || v.tp_rank >= 2u || source[v.ep_rank][v.tp_rank]) return false;
        source[v.ep_rank][v.tp_rank] = r + 1u;
    }
    Plan groups[2][2]{};
    uint32_t counts[2]{};
    for (uint32_t ep = 0; ep < 8; ++ep) {
        const uint32_t group = votes[source[ep][0] - 1u].group;
        if (votes[source[ep][1] - 1u].group != group || counts[group] == 4u) return false;
        const uint32_t slot = counts[group]++;
        for (uint32_t tp = 0; tp < 2; ++tp) {
            auto& p = groups[group][tp];
            p.peers[slot] = source[ep][tp] - 1u;
            if (p.peers[slot] == rank) p.slot = slot;
            auto& range = p.experts;
            const uint32_t first = ep * kLocalExperts;
            if (!range.count0) range.begin0 = first;
            if (first == range.begin0 + range.count0) {
                range.count0 += kLocalExperts;
            } else {
                if (!range.count1) range.begin1 = first;
                if (first != range.begin1 + range.count1) return false;
                range.count1 += kLocalExperts;
            }
        }
    }
    plan = groups[votes[rank].group][votes[rank].tp_rank];
    return counts[0] == 4u && counts[1] == 4u;
}

// The same gather works for gate and up halves, packed W2 rows and whole
// SfAtom groups. Each source strip consists of four contiguous TP8 slices.
constexpr uint32_t slice_bytes(Plane p) noexcept {
    switch (p) {
        case Plane::W13:      return kWidth * (kLatent / 2u);
        case Plane::W13Scale: return (kWidth / 128u) * (kLatent / 128u) * 512u;
        case Plane::W2:       return kWidth / 2u;
        case Plane::W2Scale:  return (kWidth / 128u) * 512u;
    }
    return 0u;
}

// Vector index within one outgoing quarter -> vector index in the TP2 plane.
S16_HOST_DEVICE constexpr uint32_t source_vector(uint32_t slot, uint32_t i, uint32_t strip_vecs) noexcept {
    return (4u * (i / strip_vecs) + slot) * strip_vecs + i % strip_vecs;
}

// Quarter j initially contains the slice needed by peer j. After each swap
// it holds this rank's slice of that peer's 112 experts, already in EP order.
template <class Fabric>
bool exchange(Fabric& fabric, uint64_t& seq, const Plan& plan, uint8_t* stage, size_t quarter) {
    for (uint32_t round = 1; round <= 3; ++round) {
        const uint32_t j = plan.slot ^ round;
        auto* ptr = stage + j * quarter;
        if (!fabric.exchange_peer_bytes(seq++, plan.peers[j], ptr, ptr, quarter)) return false;
    }
    return true;
}

} // namespace ep2

namespace ep1 {
using ep16::Plane;
constexpr uint32_t kWidth = 192u;
constexpr uint32_t kBlocks = kWidth / 32u;
constexpr uint32_t kExperts = 896u;
constexpr uint32_t kLatent = ep2::kLatent;

constexpr uint32_t expert_bytes(Plane p) noexcept {
    switch (p) {
        case Plane::W13:      return kWidth * kLatent;
        case Plane::W13Scale: return SfAtom32x4::swizzled_size_bytes(2u * kWidth, kLatent / 32u);
        case Plane::W2:       return kLatent * kWidth / 2u;
        case Plane::W2Scale:  return kLatent * kBlocks;
    }
    return 0u;
}
static_assert(kExperts * expert_bytes(Plane::W13) == ep16::plane_bytes(Plane::W13));
static_assert(kExperts * expert_bytes(Plane::W13Scale) == ep16::plane_bytes(Plane::W13Scale));
static_assert(kExperts * expert_bytes(Plane::W2) == ep16::plane_bytes(Plane::W2));
static_assert(kExperts * expert_bytes(Plane::W2Scale) == ep16::plane_bytes(Plane::W2Scale));

// Address units are 16 B for weights, one complete scale quartet for
// W13 and one aligned pair for W2. The two 192-row W13 halves share a
// 128-row atom, so re-index the rows before swizzling the source address.
S16_HOST_DEVICE constexpr uint32_t unit_bytes(Plane p) noexcept {
    return p == Plane::W13Scale ? 4u : p == Plane::W2Scale ? 2u : 16u;
}

S16_HOST_DEVICE constexpr uint32_t source_unit(Plane p, uint32_t half, uint32_t i) noexcept {
    constexpr uint32_t blocks = kLatent / 32u;
    if (p == Plane::W13) {
        constexpr uint32_t strip = kWidth * blocks;
        return (2u * (i / strip) + half) * strip + i % strip;
    }
    if (p == Plane::W2) return (2u * (i / kBlocks) + half) * kBlocks + i % kBlocks;
    if (p == Plane::W2Scale) {
        const uint32_t row = i / 3u;
        return SfAtom32x4::swizzled_offset(row, half * kBlocks + 2u * (i % 3u), 12u) / 2u;
    }
    constexpr uint32_t stride = 2u * kWidth * blocks / 4u;
    const uint32_t atom = (i % stride) / 128u;
    const uint32_t row = atom / (blocks / 4u) * 128u + (i / 4u) % 32u + (i % 4u) * 32u;
    const uint32_t src = (row / kWidth * 2u + half) * kWidth + row % kWidth;
    return (i / stride) * (2u * stride) +
           SfAtom32x4::swizzled_offset(src, (atom % (blocks / 4u)) * 4u, blocks) / 4u;
}

// Island A keeps the lower channels, B the upper. The received half
// remains in the peer's sorted EP2 order until its one or two runs are
// copied into their global positions. DAC peers need not share TP indices.
template <class Fabric, class Copy>
bool exchange(Fabric& fabric, uint64_t& seq, uint32_t group, MoeExpertRange local,
              MoeExpertRange peer, uint8_t* stage, size_t stride, const Copy& copy) {
    const size_t half = local.size() * stride;
    auto* send = stage + (group ^ 1u) * half;
    if (!fabric.exchange_direct_bytes(seq++, send, send, half)) return false;
    const auto publish = [&](MoeExpertRange range, const uint8_t* src) {
        return copy(range.begin0 * stride, src, range.count0 * stride) &&
               (!range.count1 || copy(range.begin1 * stride, src + range.count0 * stride,
                                      range.count1 * stride));
    };
    return publish(local, stage + group * half) && publish(peer, send);
}
} // namespace ep1
} // namespace s16
#endif
