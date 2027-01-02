#ifndef S16_DECODE_SCHEDULER_HPP_
#define S16_DECODE_SCHEDULER_HPP_

#include <algorithm>
#include <array>
#include <cstdint>
#include <vector>

#include "s16_decode_limits.hpp"
#include "s16_spec_planner.hpp"

namespace s16::engine {

WirePrefillSlice plan_prefill_slice(const RequestSlotState& sl, uint32_t count,
                                   const S16ModelConfig& cfg, const EngineVocabTable& vocab);

// A verified copy of four draft tokens produces five outputs with the bonus.
constexpr uint32_t lexical_tree_cap(uint32_t limit, uint32_t previous_outputs) noexcept {
    return std::min(limit, previous_outputs >= 5u ? 24u : 8u);
}

constexpr uint32_t decode_batch_budget(uint32_t active, uint32_t max_out,
                                       uint32_t max_slots, uint32_t max_tree_nodes,
                                       bool exact_rows = false, const DecodeBudgetConfig& cfg = {}) noexcept {
    const uint32_t limit = std::min(max_out, decode_pool_rows(max_slots, max_tree_nodes));
    const uint32_t paced = active == 1u ? std::min(max_tree_nodes, 24u) :
        active <= 2u ? 24u : active <= 4u ? 32u : active <= 8u ? cfg.budget_8 :
        active <= 16u ? cfg.budget_16 : active <= 32u ? cfg.budget_32 : std::min(active * 4u, kMaxDecodeRows);
    const uint32_t cap = std::min(limit, exact_rows ? std::max(active, paced) : paced);
    // Never pad a tree or drop a mandatory root to reach a graph bucket.
    return exact_rows || cap <= 32u ? cap : std::min(cap, std::max(active, cap & ~7u));
}

using TreeSurvival = std::array<float, kMaxWireTreeNodes>;

// Merge the prefix-closed proposals in descending survival order. Scan beyond
// a local dip in yield because the verification slope falls at 32 and 64.
// Ties favor the shorter batch, then the shorter tree and stable slot order.
inline uint32_t trim_decode_batch(std::vector<WireTreeCmd>& trees,
                                  const std::vector<TreeSurvival>& survival,
                                  uint32_t budget, const TreeCostV2& cost, float draft_ms = 0.0f,
                                  bool exact_rows = false) {
    uint32_t rows = static_cast<uint32_t>(trees.size());
    if (!rows || rows > budget || rows > S16_MAX_SLOTS || survival.size() != rows) return 0u;
    for (const auto& tree : trees)
        if (!tree.num_nodes || tree.num_nodes > kMaxWireTreeNodes) return 0u;
    std::array<uint16_t, S16_MAX_SLOTS> keep{};
    std::fill_n(keep.begin(), rows, 1u);
    auto chosen = keep;
    uint32_t best_rows = rows;
    double expected = rows;
    const auto rate = [&] { return expected / (cost.predicted_step_ms(rows) + std::max(0.0f, draft_ms)); };
    double best_rate = rate();
    while (rows < budget) {
        size_t best = trees.size();
        float gain = -1.0f;
        for (size_t i = 0u; i < trees.size(); ++i) {
            if (keep[i] >= trees[i].num_nodes) continue;
            const float p = survival[i][keep[i]];
            if (p > gain || (p == gain && best < trees.size() && keep[i] < keep[best])) {
                best = i;
                gain = p;
            }
        }
        if (best == trees.size()) break;
        ++keep[best];
        ++rows;
        expected += gain;
        if (!exact_rows && rows > 32u && rows % 8u) continue;
        const double candidate = rate();
        if (candidate > best_rate) {
            best_rate = candidate;
            best_rows = rows;
            std::copy_n(keep.begin(), trees.size(), chosen.begin());
        }
    }
    for (size_t i = 0u; i < trees.size(); ++i) trees[i].num_nodes = chosen[i];
    return best_rows;
}

} // namespace s16::engine

#endif // S16_DECODE_SCHEDULER_HPP_
