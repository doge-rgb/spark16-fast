#pragma once
#include <cinttypes>
#include "qmd.hpp"
#include <utility>

namespace s16::direct {
using Clock = std::chrono::steady_clock;
struct Event {
    bool timing;
    u64 ticket = 0;
    Clock::time_point time{};
};
struct GraphNode {
    Launch launch;
    std::vector<unsigned char> args;
    std::vector<GraphNode *> parents;
    size_t ordinal, children = 0;
    size_t record_bytes() const { return round_up(512 + 0x380 + launch.kernel->arg_size, 256); }
};
struct Marker {
    size_t position;  // number of preceding QMDs
    u64 *word;
    const u64 *base;
    u32 offset;
    bool acquire;
};
struct Graph {
    static constexpr size_t pb_bytes = 256u;
    std::vector<Marker> markers;
    std::deque<GraphNode> nodes;
    std::vector<GraphNode *> tails;
    size_t segments() const {
        return 1u + std::count_if(markers.begin(), markers.end(), [](const Marker &m) { return m.acquire; });
    }
    size_t control_bytes() const { return 256u + pb_bytes * segments(); }
    void append(Launch l, const void *p) {
        auto bytes = static_cast<const unsigned char *>(p);
        auto &n = nodes.emplace_back(GraphNode{l, {bytes, bytes + l.kernel->arg_size}, tails, nodes.size()});
        for (auto parent : tails)
            ++parent->children;
        tails.assign(1, &n);
    }
};
struct Stream {
    std::unique_ptr<Graph> capture;
    bool invalid = false;
};
struct GraphExec {
    // Pinned, low-VA QMDs and pushbuffers. Only payload words change at
    // replay, after the preceding ticket has retired all hardware references.
    struct Patch {
        u32 *word, *acquire;
        u64 *ready, *done;
        u32 offset;
        bool overlap;
    };
    const u64 *sequence_base = nullptr;
    unsigned replays = 0;
    bool presubmit = false;
    std::vector<Patch> patches;
    std::vector<u64> entries;
    u64 base = 0, control = 0, last = 0;
    u32 *wait_ticket = nullptr, *signal_ticket = nullptr;
    const char *first = nullptr;
    size_t count = 0;
};
inline bool enabled(const char *name) {
    const char *v = getenv(name);
    return v && *v && strcmp(v, "0");
}

// Single physical queue for all logical streams. A completed ticket covers
// every preceding request, including references embedded in by-value PODs.
struct Queue : Device {
    static constexpr u64 scratch = endVA + 8 * MiB;
    static constexpr unsigned stride = 2560;
    static constexpr unsigned max_batch = 256;
    static constexpr unsigned pb_slots = 64, batches = 4;
    // A and B may each publish a producer signal followed by an independent
    // shared-expert chain before the host consumes the first ready word.
    static_assert(batches >= 4 && pb_slots >= batches);
    static constexpr u64 metadata = endVA + 16 * MiB;
    static constexpr size_t stage_bytes = 256 * 1024;
    static_assert(scratch + batches * stride * max_batch <= metadata);
    static_assert(metadata + batches * stage_bytes <= ctxVA);
    size_t stage_used = 0;
    static_assert(pb_slots < slots && pb_slots * 4096 + 0x2000 <= 2 * MiB);
    std::array<u64, batches> retired{};
    unsigned batch = 0;
    unsigned outstanding_entries = 0;
    // Keep the physical queue exclusive until the host has serviced the
    // graph's acknowledgements. cursor always follows the published prefix.
    GraphExec *active_graph = nullptr;
    size_t published = 0;
    u64 replay_base = 0;
    Clock::time_point submitted{};
    const bool full_invalidate = enabled("S16_DIRECT_FULL_INVALIDATE");
    const bool retain_data = !full_invalidate && [] {
        const char *v = getenv("S16_DIRECT_RETAIN_L1");
        return !v || strcmp(v, "0") != 0;
    }();
    u64 image = 0, ticket = 0;
    unsigned pending = 0;
    bool poisoned = false;
    const bool disable_pdl = enabled("S16_DISABLE_PDL");
    const bool trace = enabled("S16_DIRECT_TRACE");
    const bool profile = enabled("S16_PROFILE");
    const bool immediate = enabled("S16_DIRECT_SYNC");
    Stream legacy;
    const char *first = nullptr;
    const direct::Kernel *copy = nullptr;
    Queue() {
        initialize();
        allocate(batches * stride * max_batch, Kind::Pin, scratch);
        allocate(batches * stage_bytes, Kind::Pin, metadata);
        auto &code = allocate(round_up(direct::image_size, 2 * MiB), Kind::Cache);
        image = code.va;
        memcpy(code.cpu, direct::image, direct::image_size);
        copy = direct::lookup("s16_copy_bytes");
        if (!copy || copy->arg_size != 52)
            die("missing copy kernel");
        PB pb;
        setup(pb);
        pb.release(ticket + 1);
        wait(submit_async(pb, 0, "initialize"));
    }
    ~Queue() {
        if (!poisoned)
            try {
                flush();
            } catch (...) {
            }
    }
    u64 completed() const { return __atomic_load_n(seq, __ATOMIC_ACQUIRE); }
    void wait_for(const u64 *word, u64 target) {
        if (poisoned)
            throw cudaErrorLaunchFailure;
        auto ready = [&] {
            const auto value = __atomic_load_n(word, __ATOMIC_ACQUIRE);
            return word == seq ? value >= target : value == target;
        };
        if (ready())
            return;
        const auto start = Clock::now();
        for (u32 spins = 1; !ready(); ++spins) {
            if ((spins & 8191u) != 0)
                continue;
            auto elapsed = Clock::now() - start;
            if (errors->status || elapsed > std::chrono::seconds(10)) {
                poisoned = true;
                fprintf(stderr, "[direct] failed seq=%" PRIu64 " completed=%" PRIu64 " status=%#x info=%#x submitted=%" PRIu64 "\n",
                        target, *word, errors->status, errors->info32, ticket);
                throw errors->status ? cudaErrorLaunchFailure : cudaErrorLaunchTimeout;
            }
            if (elapsed > std::chrono::milliseconds(2))
                std::this_thread::yield();
        }
    }
    void wait(u64 target) {
        // A synchronous wait holding the queue mutex would prevent the
        // collective thread from advancing or aborting the active graph.
        if (target > ticket || (active_graph && target == ticket))
            throw cudaErrorIllegalState;
        wait_for(seq, target);
    }
    void reserve_entries(size_t count) {
        if (active_graph) throw cudaErrorIllegalState;
        if (poisoned || count >= slots) throw cudaErrorLaunchFailure;
        if (outstanding_entries + count >= slots) {
            wait(ticket);
            outstanding_entries = 0;
        }
        outstanding_entries += count;
    }
    void publish() {
        submitted = Clock::now();
        asm volatile("dsb sy" ::: "memory");
        *put = cursor;
        asm volatile("dsb sy" ::: "memory");
        *bell = token;
    }
    u64 submit_async(PB &p, size_t count, const char *label) {
        if (poisoned)
            throw cudaErrorLaunchFailure;
        if (!p.n || p.n > 1024 || u64(p.base) >> 40)
            die("bad GP entry");
        reserve_entries(1);
        const auto target = ++ticket;
        ring[cursor] = u64(p.base) | (u64(p.n) << 42);
        cursor = (cursor + 1) & (slots - 1);
        publish();
        if (trace)
            fprintf(stderr, "[direct] seq=%" PRIu64 " completed=%" PRIu64 " nodes=%zu first=%s\n", target, completed(), count,
                    label);
        if (immediate)
            wait(target);
        return target;
    }
    u64 run(u64 base, u64 tail, size_t n, const char *label) {
        if (ticket >= pb_slots)
            wait(ticket - pb_slots + 1);
        PB pb{reinterpret_cast<u32 *>(arenaVA + 0x2000 + (ticket % pb_slots) * 4096)};
        // Serialize independent PCAS roots on the GPU. Low-word equality
        // is unambiguous across wrap with at most 64 ordered entries.
        if (completed() < ticket)
            pb.method(0, NVC96F_SEM_ADDR_LO, {u32(arenaVA), u32(arenaVA >> 32), u32(ticket), 0, 0});
        start_grid(pb, base);
        auto next = ticket + 1;
        memcpy((void *)(tail + 68), &next, sizeof(next));
        return submit_async(pb, n, label);
    }
    u64 bank() const { return scratch + u64(batch) * stride * max_batch; }
    u64 kick() {
        if (poisoned)
            throw cudaErrorLaunchFailure;
        if (!pending)
            return ticket;
        const auto n = std::exchange(pending, 0u);
        stage_used = 0;
        auto last = bank() + (n - 1) * stride;
        release64(*reinterpret_cast<Qmd *>(last));
        retired[batch] = run(bank(), last, n, first);
        batch = (batch + 1) % batches;
        return ticket;
    }
    void flush() { wait(kick()); }
    // Staging follows the eager QMD bank lifetime, including eager signals.
    // Copy short-lived vectors before returning to the caller, then let the
    // same ordered submission consume all metadata for a batched pass.
    void *stage_metadata(const void *src, size_t bytes) {
        if (active_graph) throw cudaErrorIllegalState;
        if (bytes > stage_bytes) throw cudaErrorInvalidValue;
        if (stage_used + bytes > stage_bytes) kick();
        if (!pending) wait(retired[batch]);
        auto *p = reinterpret_cast<void *>(metadata + u64(batch) * stage_bytes + stage_used);
        memcpy(p, src, bytes);
        stage_used += round_up(bytes, 16);
        return p;
    }
    Stream &stream(Stream *s) { return s ? *s : legacy; }
    void enqueue(Stream *s, Launch l, const void *args) {
        if (poisoned)
            throw cudaErrorLaunchFailure;
        auto &st = stream(s);
        if (st.capture) {
            try {
                st.capture->append(l, args);
            } catch (...) {
                st.invalid = true;
                throw;
            }
            return;
        }
        if (active_graph) throw cudaErrorIllegalState;
        if (!pending)
            wait(retired[batch]);
        u64 va = bank() + pending * stride;
        grid(*reinterpret_cast<Qmd *>(va), va + 512, (void *)(va + 512), image, l, args);
        if (pending)
            chain(*reinterpret_cast<Qmd *>(va - stride), va);
        else
            first = l.kernel->name;
        if (++pending == max_batch || immediate)
            kick();
    }
    void marker(Stream *s, u64 *word, const u64 *base, u32 offset, bool acquire) {
        auto &st = stream(s);
        auto *m = find(u64(word), sizeof(u64));
        if (!base || !offset || (u64(word) & 7) || !m || m->kind != Kind::Pin)
            throw cudaErrorInvalidValue;
        if (st.capture) {
            st.capture->markers.push_back({st.capture->nodes.size(), word, base, offset, acquire});
            return;
        }
        if (acquire || active_graph) throw cudaErrorIllegalState;
        // Publish the outstanding eager chain and its signal with one MMIO
        // write. Wait on a private sequence, since the host can immediately
        // rebase its ready word after consuming a final or eager signal.
        if (ticket >= pb_slots) wait(ticket - pb_slots + 1);
        PB pb{reinterpret_cast<u32 *>(arenaVA + 0x2000 + (ticket % pb_slots) * 4096)};
        if (completed() < ticket) pb.acquire(arenaVA, u32(ticket));
        const u64 next = ticket + 1;
        const auto n = std::exchange(pending, 0u);
        stage_used = 0;
        if (n) {
            // enqueue() has retired this bank. Reset its completion word so
            // that a previous low 32-bit ticket cannot satisfy the new wait.
            const u64 tail_done = arenaVA + 128 + batch * 128;
            *reinterpret_cast<u64 *>(tail_done) = ticket;
            auto &tail = *reinterpret_cast<Qmd *>(bank() + (n - 1) * stride);
            memcpy(release64(tail, tail_done), &next, sizeof(next));
            start_grid(pb, bank());
            pb.acquire(tail_done, u32(next));
            retired[batch] = next;
            batch = (batch + 1) % batches;
        }
        pb.release(__atomic_load_n(base, __ATOMIC_ACQUIRE) + offset, u64(word));
        pb.release(next);
        submit_async(pb, n, n ? first : "eager signal");
    }
    void build(GraphExec &out, Graph &g, bool whole_pass) {
        const auto n = g.nodes.size();
        if ((!n && g.markers.empty()) || n > 1000000 || g.markers.size() > 2048)
            throw cudaErrorInvalidValue;
        out.count = n;
        out.first = n ? g.nodes.front().launch.kernel->name : "empty segment";
        // Pack each QMD (384 B) and its ABI parameter block into one aligned
        // record. Descriptors and payloads use coherent memory, not a cached
        // CPU alias of RM device memory.
        std::vector<size_t> offsets;
        offsets.reserve(n);
        size_t total = 0;
        for (auto &node : g.nodes) {
            offsets.push_back(total);
            total += node.record_bytes();
        }
        out.base = allocate(std::max<size_t>(4096, total), Kind::Pin).va;
        try {
            // The ack and independent-tail acquires fit in the original
            // 256-byte PB, including the final ready and ticket releases.
            constexpr size_t pb_bytes = Graph::pb_bytes;
            const size_t segments = g.segments();
            out.presubmit = whole_pass && segments > 1 && !enabled("S16_DIRECT_STEPPED");
            out.entries.reserve(segments);
            out.patches.reserve(segments);
            out.control = allocate(g.control_bytes(), Kind::Pin).va;
            auto addr = [&](size_t i) { return out.base + offsets.at(i); };
            auto desc = [&](size_t i) -> Qmd & { return *reinterpret_cast<Qmd *>(addr(i)); };
            u32 latch = 0x40;
            u32 preceding_tail = 0;
            size_t start = 0;
            const Marker *signal = nullptr;
            auto segment = [&](size_t end, const Marker *ack) {
                if (ack && (!signal || signal->offset != ack->offset || signal->base != ack->base))
                    throw cudaErrorInvalidValue;
                PB pb{reinterpret_cast<u32 *>(out.control + 256 + pb_bytes * out.entries.size())};
                if (out.entries.empty()) out.wait_ticket = pb.acquire(arenaVA, 0);
                else if (out.presubmit) {
                    auto &previous = out.patches.back();
                    previous.acquire = pb.acquire(u64(previous.done), 0, /*geq=*/true);
                }
                if (preceding_tail) pb.acquire(out.control, std::exchange(preceding_tail, 0u));
                // One doorbell, monotonically increasing offsets, and a
                // final unpaired signal. This makes the low-word waits and
                // prefix-drain index unambiguous even for empty segments.
                if (out.presubmit && (!signal || signal->word == signal->base ||
                    signal->offset != out.entries.size() + 1 ||
                    (ack && (ack->word == signal->word || ack->word == ack->base)) ||
                    (!out.patches.empty() && (signal->word != out.patches.front().ready ||
                        (ack && ack->word != out.patches.front().done)))))
                    throw cudaErrorInvalidValue;
                const bool final_signal = signal && !ack;
                if (final_signal && signal->position != end) throw cudaErrorInvalidValue;
                auto patch = [&](u32 *payload) {
                    if (out.sequence_base && out.sequence_base != signal->base) throw cudaErrorInvalidValue;
                    out.sequence_base = signal->base;
                    out.patches.push_back({payload, nullptr, signal->word, ack ? ack->word : nullptr,
                                           signal->offset, signal->position < end});
                };
                if (signal && !final_signal && signal->position == start)
                    patch(pb.release(0, u64(signal->word)));
                for (size_t i = start; i < end; ++i) {
                    auto &node = g.nodes[i];
                    auto &q = desc(i);
                    grid(q, addr(i) + 512, (void *)(addr(i) + 512), image, node.launch, node.args.data());
                    if (i && !full_invalidate) immutable_constants(q);
                    if (i + 1 < end) chain(q, addr(i + 1));
                    if (signal && !final_signal && i + 1 == signal->position)
                        patch(release64(q, u64(signal->word)));
                    if (i == start || (signal && i == signal->position)) continue;
                    auto &prev = g.nodes[i - 1];
                    if (!disable_pdl && latch <= 0x83e && node.launch.pdl && prev.launch.pdl &&
                        node.parents.size() == 1 && node.parents.front() == &prev && prev.children == 1) {
                        arrive_wait(desc(i - 1), q, latch++);
                        if (retain_data) retain_segment_data(q);
                    }
                }
                if (end != start) {
                    start_grid(pb, addr(start));
                    // The host observes the producer release before each
                    // ack. Only an independent tail can still be executing.
                    if (!ack || signal->position < end) {
                        const u64 id = out.entries.size() + 1;
                        memcpy(release64(desc(end - 1), out.control), &id, sizeof(id));
                        if (ack) preceding_tail = u32(id);
                        else pb.acquire(out.control, u32(id));
                    }
                }
                if (!ack) {
                    // A final signal has no acknowledgement. Never wait for
                    // equality on a word the host can immediately reset.
                    if (final_signal) patch(pb.release(0, u64(signal->word)));
                    out.signal_ticket = pb.release(0);
                }
                if (pb.n * 4 > pb_bytes) throw cudaErrorInvalidValue;
                out.entries.push_back(u64(pb.base) | (u64(pb.n) << 42));
                start = end;
                signal = nullptr;
            };
            for (const auto &m : g.markers) {
                if (m.acquire) segment(m.position, &m);
                else if (signal) throw cudaErrorInvalidValue;
                else signal = &m;
            }
            segment(n, nullptr);
            if (trace)
                fprintf(stderr, "[direct] graph nodes=%zu segments=%zu presubmit=%u pdl=%u retain_l1=%u first=%s\n",
                        n, out.entries.size(), unsigned(out.presubmit), latch - 0x40, unsigned(retain_data), out.first);
        } catch (...) {
            if (out.control) release(out.control);
            release(out.base);
            throw;
        }
    }
    void replay(GraphExec &x) {
        if (active_graph) throw cudaErrorIllegalState;
        const bool sample = profile && (x.replays++ % 128u == 0);
        const auto start = sample ? Clock::now() : Clock::time_point{};
        kick();
        wait(x.last);
        replay_base = x.sequence_base ? __atomic_load_n(x.sequence_base, __ATOMIC_ACQUIRE) : 0;
        if (x.presubmit && u32(replay_base) > UINT32_MAX - x.patches.back().offset)
            throw cudaErrorInvalidValue;
        reserve_entries(x.entries.size());
        const auto retired_at = sample ? Clock::now() : Clock::time_point{};
        *reinterpret_cast<u64 *>(x.control) = 0;
        *x.wait_ticket = u32(ticket);
        if (x.presubmit) {
            // Rebase before publication. The previous low word must never
            // unlock a pass just after the host wraps its sequence range.
            __atomic_store_n(x.patches.front().done, replay_base, __ATOMIC_RELEASE);
        }
        for (auto &p : x.patches) {
            const u64 value = replay_base + p.offset;
            memcpy(p.word, &value, sizeof(value));
            if (p.acquire) *p.acquire = u32(value);
        }
        x.last = ++ticket;
        memcpy(x.signal_ticket, &x.last, sizeof(u64));
        const auto patched_at = sample ? Clock::now() : Clock::time_point{};
        unsigned dst = cursor;
        for (u64 entry : x.entries) {
            ring[dst] = entry;
            dst = (dst + 1) & (slots - 1);
        }
        if (x.entries.size() > 1) active_graph = &x;
        published = x.presubmit ? x.entries.size() : 1;
        cursor = x.presubmit ? dst : (cursor + 1) & (slots - 1);
        // Never synchronously wait for this launch: the calling thread
        // services the collective acknowledgements after we return.
        publish();
        if (sample) {
            const auto end = Clock::now();
            auto us = [](auto delta) { return std::chrono::duration<double, std::micro>(delta).count(); };
            fprintf(stderr, "[direct-profile] nodes=%zu segments=%zu retire_us=%.1f patch_us=%.1f "
                            "submit_us=%.1f host_us=%.1f first=%s\n",
                    x.count, x.entries.size(), us(retired_at - start), us(patched_at - retired_at),
                    us(end - patched_at), us(end - start), x.first);
        }
        if (trace)
            fprintf(stderr, "[direct] replay seq=%" PRIu64 " segments=%zu nodes=%zu first=%s\n",
                    ticket, x.entries.size(), x.count, x.first);
    }
    void advance_segment(u64 *done, u64 target) {
        if (poisoned) throw cudaErrorLaunchFailure;
        if (!active_graph || active_graph->presubmit) throw cudaErrorIllegalState;
        const auto &step = active_graph->patches[published - 1];
        if (step.done != done || replay_base + step.offset != target ||
            __atomic_load_n(step.ready, __ATOMIC_ACQUIRE) != target)
            throw cudaErrorIllegalState;
        __atomic_store_n(done, target, __ATOMIC_RELEASE);
        if (++published == active_graph->entries.size()) active_graph = nullptr;
        cursor = (cursor + 1) & (slots - 1);
        publish();
    }
    void finish_segments(u64 *done) {
        if (!active_graph || !active_graph->presubmit) throw cudaErrorIllegalState;
        const auto &patches = active_graph->patches;
        if (done != patches.front().done ||
            __atomic_load_n(done, __ATOMIC_ACQUIRE) != replay_base + patches.size() - 1 ||
            __atomic_load_n(patches.back().ready, __ATOMIC_ACQUIRE) != replay_base + patches.size())
            throw cudaErrorIllegalState;
        active_graph = nullptr;
    }
    void abort_segments(u64 *done) {
        if (!active_graph) return; // Eager signal or final entry already submitted.
        auto &x = *active_graph;
        if (x.presubmit) {
            if (done != x.patches.front().done) throw cudaErrorIllegalState;
            const u64 accepted = __atomic_load_n(done, __ATOMIC_ACQUIRE) - replay_base;
            // A prefetched suffix cannot safely be revoked or rewritten.
            // Drain the issued prefix if possible and disable scheduling.
            // Keep every mapping until RM tears down the channel. Never
            // publish an ack for failed RDMA.
            if (!poisoned && accepted < x.patches.size()) {
                const auto &step = x.patches[accepted];
                try {
                    if (step.overlap) wait_for(reinterpret_cast<u64 *>(x.control), accepted + 1);
                    else wait_for(step.ready, replay_base + step.offset);
                } catch (cudaError_t) {
                    // A timeout or channel error still requires descheduling.
                }
            }
            poisoned = true;
            active_graph = nullptr;
            NVA06C_CTRL_GPFIFO_SCHEDULE_PARAMS stop{};
            control(tsg, NVA06C_CTRL_CMD_GPFIFO_SCHEDULE, stop);
            scheduled = false;
            throw cudaErrorLaunchFailure;
        }
        if (poisoned) throw cudaErrorLaunchFailure;
        const auto &step = x.patches[published - 1];
        if (step.done != done) throw cudaErrorIllegalState;
        // Abort can race even the first signal. Drain the current producer
        // (or its independent tail) and retire the ticket in the first
        // unsubmitted slot. The suffix never becomes visible to the GPU.
        PB pb{reinterpret_cast<u32 *>(x.control + 128)};
        if (step.overlap) pb.acquire(x.control, u32(published));
        else wait_for(step.ready, replay_base + step.offset);
        pb.release(x.last);
        ring[cursor] = u64(pb.base) | (u64(pb.n) << 42);
        cursor = (cursor + 1) & (slots - 1);
        outstanding_entries -= x.entries.size() - published - 1;
        active_graph = nullptr;
        publish();
    }
};
} // namespace s16::direct
