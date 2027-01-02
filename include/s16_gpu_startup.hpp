#ifndef S16_GPU_STARTUP_HPP_
#define S16_GPU_STARTUP_HPP_

#include <algorithm>
#include <array>
#include <cstddef>
#include <cstdint>
#include <cstring>

#include "s16_fast.h"

namespace s16::gpu_engine {

inline bool parity_probes_enabled(uint32_t flags, const char* env) noexcept {
    return (flags & (S16_INIT_FLAG_CPU_BACKEND | S16_INIT_FLAG_MICRO_16RANK |
                     S16_INIT_FLAG_MINI_GOLDEN)) != 0u ||
           (env && *env && std::strcmp(env, "0") != 0);
}

// The certificate has no consumers outside parity probes. Count only
// its four immutable tensors, independent of the shared verifier scratch.
struct CertifiedHeadSizes {
    size_t packed, scales, norms;
};

constexpr CertifiedHeadSizes certified_head_sizes(bool probes, size_t rows, size_t hidden) noexcept {
    if (!probes) return {};
    return {rows * (hidden / 2u), rows * (hidden / 32u), rows};
}

inline constexpr uint32_t kMinLogitTileRows = 8u;

struct WorkspaceVote {
    uint32_t prefill_rows;
    uint32_t full_logits_tile_rows;
    size_t collective_half_bytes = SIZE_MAX;
};

// Activation allocations may differ by rank. Neither value may subsequently
// grow on a single rank, since both determine collective byte counts.
inline WorkspaceVote agree_workspace(const std::array<WorkspaceVote, 16>& votes) noexcept {
    auto result = votes.front();
    for (const auto& v : votes) {
        result.collective_half_bytes = std::min(result.collective_half_bytes, v.collective_half_bytes);
        result.prefill_rows = std::min(result.prefill_rows, v.prefill_rows);
        result.full_logits_tile_rows = std::min(result.full_logits_tile_rows, v.full_logits_tile_rows);
    }
    if (result.full_logits_tile_rows < kMinLogitTileRows) return {};
    return result;
}

constexpr bool forward_scratch_fits(uint32_t rows, uint32_t decode_scratch_rows,
                                    bool sequence_parallel) noexcept {
    return sequence_parallel || rows <= decode_scratch_rows;
}

// A resource veto disables an optional optimization. A failed in-place
// conversion invalidates the weights on every rank and must survive the vote.
struct ConversionVote {
    uint32_t layout;
    uint32_t ok;
    uint32_t ready;
};

inline bool agree_conversion(const std::array<ConversionVote, 16>& votes,
                             bool& ok, bool& ready) noexcept {
    for (const auto& v : votes) {
        if (v.layout != votes.front().layout) return false;
        ok = ok && v.ok;
        ready = ready && v.ready && v.ok;
    }
    return true;
}

} // namespace s16::gpu_engine

#endif
