#ifndef S16_BOUNDARY_PROFILE_HPP_
#define S16_BOUNDARY_PROFILE_HPP_

#include <chrono>
#include <cstddef>
#include <cstdint>
#include <cstring>

namespace s16 {

inline bool profile_rank(uint32_t rank, const char* profile, const char* all_ranks) noexcept {
    return profile && std::strcmp(profile, "1") == 0 &&
           (!rank || (all_ranks && std::strcmp(all_ranks, "1") == 0));
}

// Time completed compute-stream intervals. A null accumulator starts a
// fresh layer after its query exchange. Count payload bytes from the
// published header, since the reserved packet can be considerably larger.
template<class Clock = std::chrono::steady_clock>
struct LongPrefillProfile {
    decltype(Clock::now()) start{};
    double score_us = 0, index_us = 0, owner_us = 0, broadcast_us = 0, replica_us = 0;
    size_t packets = 0, broadcast_bytes = 0, unique_bound = 0;

    template<class Fence>
    bool mark(bool enabled, double* elapsed, Fence fence) {
        if (!enabled) return true;
        if (!fence()) return false;
        const auto now = Clock::now();
        if (elapsed) *elapsed += std::chrono::duration<double, std::micro>(now - start).count();
        start = now;
        return true;
    }

    void packet(const void* header, uint32_t limit) noexcept {
        uint32_t used;
        std::memcpy(&used, header, sizeof(used));
        ++packets;
        broadcast_bytes += used;
        unique_bound += limit;
    }
};

// The final ready signal has no collective or acknowledgement. Count it
// separately so the four intervals are disjoint even on the Direct queue.
struct BoundaryProfile {
    double gpu_wait_us = 0, coll_us = 0, ack_us = 0, finish_us = 0;

    template<class Clock = std::chrono::steady_clock, class Doorbell, class Steps, class Run, class Stage>
    bool measure(Doorbell& doorbell, const Steps& steps, Run run, Stage stage) {
        using Us = std::chrono::duration<double, std::micro>;
        for (const auto& step : steps) {
            const auto start = Clock::now();
            if (!doorbell.wait_ready()) return false;
            const auto ready = Clock::now();
            if (!run(step)) return false;
            const auto done = Clock::now();
            if (!doorbell.acknowledge()) return false;
            const auto end = Clock::now();
            gpu_wait_us += Us(ready - start).count();
            coll_us += Us(done - ready).count();
            ack_us += Us(end - done).count();
            stage(step, Us(end - start).count());
        }
        const auto start = Clock::now();
        if (!doorbell.finish()) return false;
        finish_us += Us(Clock::now() - start).count();
        return true;
    }
};

} // namespace s16

#endif
