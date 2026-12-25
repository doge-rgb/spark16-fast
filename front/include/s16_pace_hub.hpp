#ifndef S16_FRONT_PACE_HUB_HPP_
#define S16_FRONT_PACE_HUB_HPP_

#include <chrono>
#include <condition_variable>
#include <cstddef>
#include <cstdint>
#include <deque>
#include <memory>
#include <mutex>
#include <unordered_map>
#include <vector>

#include "s16_fast.h"

namespace s16::front {

/* ============================================================================
 * PaceHub: Adaptive Speculative Burst Smoother & SSE Starvation Deadline Tracker
 *
 * Smooths bursty speculative tree commits (`1..32` tokens emitted in a single
 * `s16_engine_step`) over a bounded per-stream FIFO reserve while guaranteeing:
 *   - 0 us added latency on TTFT (first token releases immediately!)
 *   - 0 us added latency on terminal tokens (`FINISHED_EOS|LENGTH|STOP`) or sync callers
 *   - Earliest client-starvation deadline (`earliest_starvation_deadline_us()`)
 *     reported back to `s16_engine_set_pace_deadline_us` before chunked prefills!
 * ============================================================================ */

struct PacedStreamConfig {
    bool     smooth_sse_bursts     = true;
    uint64_t target_burst_window_us = 12000ULL; /* Spread multi-token speculative burst across <=12ms */
    uint64_t max_inter_token_gap_us = 2500ULL;  /* Cap per-token pace delay at 2.5ms */
};

class PaceStreamHandle {
public:
    PaceStreamHandle(uint64_t req_id, const PacedStreamConfig& cfg) noexcept
        : request_id_(req_id), cfg_(cfg) {}

    uint64_t request_id() const noexcept { return request_id_; }

    /* Blocks until next paced token is due (or stream finishes / cancels / times out) */
    enum class PopStatus : uint8_t {
        kToken     = 0,
        kClosed    = 1,
        kCancelled = 2,
        kTimeout   = 3
    };

    PopStatus pop_next(s16_step_token_t& out_tok, uint32_t max_wait_ms = 500u);

    void mark_cancelled();
    void mark_closed();
    bool is_cancelled() const;

    /* Internal driver methods */
    void push_batch(const s16_step_token_t* toks, size_t count, uint64_t now_us);
    uint64_t starvation_deadline_us(uint64_t now_us) const;

private:
    struct QueuedItem {
        s16_step_token_t tok{};
        uint64_t         release_us = 0ULL;
    };

    uint64_t                      request_id_;
    PacedStreamConfig             cfg_;
    mutable std::mutex            mu_;
    std::condition_variable       cv_;
    std::deque<QueuedItem>        queue_;
    bool                          emitted_any_ = false;
    bool                          finished_    = false;
    bool                          cancelled_   = false;
    uint64_t                      last_release_us_ = 0ULL;
};

class PaceHub {
public:
    PaceHub() = default;

    static uint64_t monotonic_now_us() noexcept;

    std::shared_ptr<PaceStreamHandle> register_stream(
        uint64_t request_id,
        const PacedStreamConfig& cfg = {});

    void unregister_stream(uint64_t request_id);

    /* Called by Engine Driver Thread after `s16_engine_step` */
    void dispatch_step_tokens(const s16_step_token_t* tokens, uint32_t num_tokens);

    /* Marks a specific stream closed (e.g. if `s16_engine_submit` failed) */
    void close_stream(uint64_t request_id);

    /* Cancels stream and records request_id for driver `s16_engine_cancel` */
    void cancel_stream(uint64_t request_id);
    std::vector<uint64_t> drain_pending_cancellations();

    /* Earliest timestamp (monotonic us) when any active stream's reserve runs dry */
    uint64_t earliest_starvation_deadline_us() const;

    size_t active_stream_count() const;

private:
    mutable std::mutex mu_;
    std::unordered_map<uint64_t, std::shared_ptr<PaceStreamHandle>> streams_;
    std::vector<uint64_t> pending_cancels_;
};

} // namespace s16::front

#endif /* S16_FRONT_PACE_HUB_HPP_ */
