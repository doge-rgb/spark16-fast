#include "s16_pace_hub.hpp"

#include <algorithm>
#include <limits>

namespace s16::front {

namespace {

constexpr uint32_t kTerminalTokenFlags =
    S16_TOK_FLAG_FINISHED_EOS |
    S16_TOK_FLAG_FINISHED_LENGTH |
    S16_TOK_FLAG_FINISHED_STOP;

} // namespace

uint64_t PaceHub::monotonic_now_us() noexcept {
    const auto now = std::chrono::steady_clock::now().time_since_epoch();
    return static_cast<uint64_t>(
        std::chrono::duration_cast<std::chrono::microseconds>(now).count());
}

void PaceStreamHandle::push_batch(const s16_step_token_t* toks, size_t count, uint64_t now_us) {
    if (!toks || count == 0u) return;

    std::lock_guard<std::mutex> lk(mu_);
    if (cancelled_) return;

    bool batch_has_terminal = false;
    for (size_t i = 0u; i < count; ++i) {
        if ((toks[i].token_flags & kTerminalTokenFlags) != 0u) {
            batch_has_terminal = true;
            break;
        }
    }

    uint64_t gap_us = 0ULL;
    if (cfg_.smooth_sse_bursts && !batch_has_terminal && count > 1u) {
        gap_us = std::min(
            cfg_.max_inter_token_gap_us,
            cfg_.target_burst_window_us / static_cast<uint64_t>(count));
    }

    uint64_t cursor_us = std::max(now_us, last_release_us_);
    for (size_t i = 0u; i < count; ++i) {
        uint64_t rel = now_us;
        if (emitted_any_ && gap_us > 0ULL && i > 0u) {
            cursor_us += gap_us;
            rel = cursor_us;
        } else {
            cursor_us = now_us;
        }
        emitted_any_ = true;
        last_release_us_ = rel;
        queue_.push_back(QueuedItem{toks[i], rel});
        if ((toks[i].token_flags & kTerminalTokenFlags) != 0u) {
            finished_ = true;
        }
    }
    cv_.notify_all();
}

PaceStreamHandle::PopStatus PaceStreamHandle::pop_next(
    s16_step_token_t& out_tok,
    uint32_t max_wait_ms)
{
    const auto timeout_tp =
        std::chrono::steady_clock::now() + std::chrono::milliseconds(max_wait_ms);

    std::unique_lock<std::mutex> lk(mu_);
    while (true) {
        if (cancelled_) {
            return PopStatus::kCancelled;
        }
        if (!queue_.empty()) {
            const uint64_t now_us = PaceHub::monotonic_now_us();
            const QueuedItem& front = queue_.front();
            if (front.release_us <= now_us || finished_) {
                out_tok = front.tok;
                queue_.pop_front();
                return PopStatus::kToken;
            }
            const uint64_t wait_us = front.release_us - now_us;
            const auto rel_tp =
                std::chrono::steady_clock::now() + std::chrono::microseconds(wait_us);
            const auto wake_tp = (rel_tp < timeout_tp) ? rel_tp : timeout_tp;
            if (cv_.wait_until(lk, wake_tp) == std::cv_status::timeout) {
                if (std::chrono::steady_clock::now() >= timeout_tp &&
                    queue_.front().release_us > PaceHub::monotonic_now_us()) {
                    return PopStatus::kTimeout;
                }
            }
            continue;
        }
        if (finished_) {
            return PopStatus::kClosed;
        }
        if (cv_.wait_until(lk, timeout_tp) == std::cv_status::timeout) {
            if (cancelled_) return PopStatus::kCancelled;
            if (!queue_.empty()) continue;
            if (finished_) return PopStatus::kClosed;
            return PopStatus::kTimeout;
        }
    }
}

void PaceStreamHandle::mark_cancelled() {
    std::lock_guard<std::mutex> lk(mu_);
    cancelled_ = true;
    cv_.notify_all();
}

void PaceStreamHandle::mark_closed() {
    std::lock_guard<std::mutex> lk(mu_);
    finished_ = true;
    cv_.notify_all();
}

bool PaceStreamHandle::is_cancelled() const {
    std::lock_guard<std::mutex> lk(mu_);
    return cancelled_;
}

uint64_t PaceStreamHandle::starvation_deadline_us(uint64_t now_us) const {
    std::lock_guard<std::mutex> lk(mu_);
    if (cancelled_ || finished_) return std::numeric_limits<uint64_t>::max();
    if (queue_.empty()) return now_us;
    return std::max(now_us, queue_.back().release_us);
}

std::shared_ptr<PaceStreamHandle> PaceHub::register_stream(
    RequestInfo info,
    const PacedStreamConfig& cfg)
{
    auto handle = std::make_shared<PaceStreamHandle>(info.id, cfg);
    std::lock_guard<std::mutex> lk(mu_);
    streams_.emplace(handle->request_id(), Entry{std::move(info), handle});
    return handle;
}

std::vector<PaceHub::RequestInfo> PaceHub::requests() const {
    std::lock_guard<std::mutex> lk(mu_);
    std::vector<RequestInfo> snapshot;
    snapshot.reserve(streams_.size());
    for (const auto& kv : streams_) snapshot.push_back(kv.second.info);
    return snapshot;
}

bool PaceHub::mark_running(uint64_t request_id) {
    std::lock_guard<std::mutex> lk(mu_);
    auto it = streams_.find(request_id);
    if (it == streams_.end() || it->second.info.state == State::cancelling) return false;
    it->second.info.state = State::running;
    return true;
}

void PaceHub::dispatch_step_tokens(const s16_step_token_t* tokens, uint32_t num_tokens) {
    if (!tokens || num_tokens == 0u) return;
    const uint64_t now_us = monotonic_now_us();

    /* Group contiguous or same-request tokens in this step so burst pacing knows K */
    size_t i = 0u;
    while (i < num_tokens) {
        const uint64_t rid = tokens[i].request_id;
        size_t j = i + 1u;
        uint32_t flags = tokens[i].token_flags;
        while (j < num_tokens && tokens[j].request_id == rid) {
            flags |= tokens[j].token_flags;
            ++j;
        }
        std::shared_ptr<PaceStreamHandle> target;
        {
            std::lock_guard<std::mutex> lk(mu_);
            auto it = streams_.find(rid);
            if (it != streams_.end()) {
                target = it->second.handle;
                if (flags & kTerminalTokenFlags) streams_.erase(it);
            }
        }
        if (target) {
            target->push_batch(tokens + i, j - i, now_us);
        }
        i = j;
    }
}

void PaceHub::close_stream(uint64_t request_id) {
    std::shared_ptr<PaceStreamHandle> target;
    {
        std::lock_guard<std::mutex> lk(mu_);
        auto it = streams_.find(request_id);
        if (it != streams_.end()) {
            target = it->second.handle;
            streams_.erase(it);
        }
    }
    if (target) target->mark_closed();
}

void PaceHub::cancel_locked(Entry& entry) {
    if (entry.info.state == State::cancelling) return;
    // Queued requests check the handle before submit and again at promotion.
    // Only running requests need an asynchronous distributed reset.
    if (entry.info.state == State::running) pending_cancels_.push_back(entry.info.id);
    entry.info.state = State::cancelling;
    entry.handle->mark_cancelled();
}

bool PaceHub::cancel_stream(uint64_t request_id) {
    std::lock_guard<std::mutex> lk(mu_);
    auto it = streams_.find(request_id);
    if (it == streams_.end()) return false;
    cancel_locked(it->second);
    return true;
}

size_t PaceHub::cancel_all() {
    std::lock_guard<std::mutex> lk(mu_);
    for (auto& kv : streams_) cancel_locked(kv.second);
    return streams_.size();
}

std::vector<uint64_t> PaceHub::drain_pending_cancellations() {
    std::lock_guard<std::mutex> lk(mu_);
    std::vector<uint64_t> out;
    out.swap(pending_cancels_);
    return out;
}

uint64_t PaceHub::earliest_starvation_deadline_us() const {
    const uint64_t now_us = monotonic_now_us();
    uint64_t earliest = std::numeric_limits<uint64_t>::max();

    std::vector<std::shared_ptr<PaceStreamHandle>> snap;
    {
        std::lock_guard<std::mutex> lk(mu_);
        snap.reserve(streams_.size());
        for (const auto& kv : streams_) {
            snap.push_back(kv.second.handle);
        }
    }
    for (const auto& h : snap) {
        const uint64_t d = h->starvation_deadline_us(now_us);
        if (d < earliest) earliest = d;
    }
    return (earliest == std::numeric_limits<uint64_t>::max()) ? 0ULL : earliest;
}

size_t PaceHub::active_stream_count() const {
    std::lock_guard<std::mutex> lk(mu_);
    return streams_.size();
}

} // namespace s16::front
