#ifndef S16_EP16_REPACK_HPP_
#define S16_EP16_REPACK_HPP_

#include <algorithm>
#include <cstddef>
#include <cstdint>
#include <cstring>

namespace s16::ep16 {

// Original TP=2 slabs, after exchanging 56 experts with the sibling.
// Both halves cover the same 56 experts in ascending order, TP0 then TP1.
// This layout is specific to 896 experts, D=3584, I=3072 and SfAtom32x4.
enum class Plane : std::uint8_t { W13, W13Scale, W2, W2Scale };

namespace detail {

constexpr std::size_t experts = 56;
constexpr std::size_t latent = 3584;
constexpr std::size_t half_width = 1536;
constexpr std::size_t atom_rows = 128;

struct Layout {
    std::size_t blocks_per_half;
    std::size_t block_bytes;
};

constexpr Layout layout(Plane plane) noexcept {
    // W13 interleaves one W1 or W3 matrix at a time. Its TP boundary
    // is also an SfAtom row boundary. W2 interleaves columns within each
    // packed row, and K atoms within each 128-row group of scale bytes.
    switch (plane) {
        case Plane::W13:      return {experts * 2, half_width * (latent / 2)};
        case Plane::W13Scale: return {experts * 2, half_width * (latent / 32)};
        case Plane::W2:       return {experts * latent, half_width / 2};
        case Plane::W2Scale:  return {experts * (latent / atom_rows), atom_rows * (half_width / 32)};
    }
    return {};
}

} // namespace detail

constexpr std::size_t plane_bytes(Plane plane) noexcept {
    const auto shape = detail::layout(plane);
    return 2 * shape.blocks_per_half * shape.block_bytes;
}

// One reusable workspace per caller, separate from the host staging plane.
struct Scratch {
    std::uint64_t visited[(2 * detail::experts * detail::latent + 63) / 64];
    std::uint8_t saved[64 * 1024];
};
static_assert(sizeof(Scratch) <= 128 * 1024);
static_assert(plane_bytes(Plane::W13) == 588u * 1024u * 1024u);

namespace detail {

template <bool Inverse>
inline bool interleave(Plane plane, void* data, std::size_t bytes, Scratch& scratch) noexcept {
    const auto [half, width] = layout(plane);
    if (!data || !half || bytes != plane_bytes(plane)) return false;
    const auto base = reinterpret_cast<std::uintptr_t>(data);
    const auto work = reinterpret_cast<std::uintptr_t>(&scratch);
    if (base <= work ? work - base < bytes : base - work < sizeof(scratch)) return false;

    auto* buf = static_cast<std::uint8_t*>(data);
    const auto source = [half](std::size_t dst) {
        if constexpr (Inverse) return dst < half ? dst * 2 : (dst - half) * 2 + 1;
        else return (dst & 1u) * half + dst / 2;
    };
    std::memset(scratch.visited, 0, ((2 * half + 63) / 64) * sizeof(std::uint64_t));
    for (std::size_t first = 0; first < 2 * half; ++first) {
        if (scratch.visited[first / 64] & (std::uint64_t{1} << (first % 64))) continue;
        if (source(first) == first) continue;
        // Move each nontrivial cycle once. A wide block is processed in
        // disjoint slices, so even W13 needs only a small temporary buffer.
        for (std::size_t off = 0; off < width; off += sizeof(scratch.saved)) {
            const auto size = std::min(width - off, sizeof(scratch.saved));
            std::memcpy(scratch.saved, buf + first * width + off, size);
            std::size_t dst = first;
            for (;;) {
                scratch.visited[dst / 64] |= std::uint64_t{1} << (dst % 64);
                const auto src = source(dst);
                if (src == first) break;
                std::memcpy(buf + dst * width + off, buf + src * width + off, size);
                dst = src;
            }
            std::memcpy(buf + dst * width + off, scratch.saved, size);
        }
    }
    return true;
}

} // namespace detail

// Repack a complete writable host plane in place, preserving all raw bits.
// Invalid inputs fail before modifying the plane. Neither call allocates.
inline bool repack(Plane plane, void* data, std::size_t bytes, Scratch& scratch) noexcept {
    return detail::interleave<false>(plane, data, bytes, scratch);
}

// Restore the TP-major order that existed immediately after the exchange.
inline bool unpack(Plane plane, void* data, std::size_t bytes, Scratch& scratch) noexcept {
    return detail::interleave<true>(plane, data, bytes, scratch);
}

} // namespace s16::ep16

#endif
