#ifndef S16_GRAPH_CACHE_HPP_
#define S16_GRAPH_CACHE_HPP_

#include <algorithm>
#include <cstddef>
#include <cstdint>

namespace s16::gpu_engine {

inline constexpr size_t kPinnedGraphLimit = 320ULL << 20;

template<class... Maps>
size_t pinned_graph_bytes(const Maps&... maps) noexcept {
    size_t total = 0;
    auto count = [&](const auto& cache) {
        for (const auto& entry : cache) total += entry.second.pinned_bytes;
    };
    (count(maps), ...);
    return total;
}

// Executables share one clock across the target, draft block, Markov and
// Markov chain caches. Never evict an uncharged entry still being captured.
template<class... Maps>
bool reserve_graph_bytes(size_t bytes, Maps&... maps) {
    if (bytes > kPinnedGraphLimit) return false;
    size_t resident = pinned_graph_bytes(maps...);
    while (resident > kPinnedGraphLimit - bytes) {
        uint64_t oldest = UINT64_MAX;
        auto find_oldest = [&](const auto& cache) {
            for (const auto& entry : cache)
                if (entry.second.pinned_bytes) oldest = std::min(oldest, entry.second.last_use);
        };
        (find_oldest(maps), ...);
        auto evict = [&](auto& cache) {
            for (auto it = cache.begin(); it != cache.end(); ++it) {
                if (it->second.last_use == oldest && it->second.pinned_bytes) {
                    resident -= it->second.pinned_bytes;
                    cache.erase(it);
                    return true;
                }
            }
            return false;
        };
        if (!(evict(maps) || ...)) return false;
    }
    return true;
}

template<class Map, class Key, class Capture>
auto* lookup_or_capture(Map& cache, const Key& key, uint64_t& clock, Capture capture) {
    auto [it, fresh] = cache.try_emplace(key);
    auto& graph = it->second;
    graph.last_use = ++clock;
    if (fresh && !capture(graph)) {
        cache.erase(it);
        return static_cast<typename Map::mapped_type*>(nullptr);
    }
    return &graph;
}

} // namespace s16::gpu_engine

#endif
