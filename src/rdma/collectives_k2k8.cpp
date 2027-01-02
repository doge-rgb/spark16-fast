/* ============================================================================
 * src/rdma/collectives_k2k8.cpp
 *
 * Complete 16-Node K_2 □ K_8 Hierarchical Collective & 1-Sided RDMA Control
 * Ring Engine (`K2K8BaseFabric`).
 *
 * Collectives & Invariants Implemented:
 *   1. 2-Hop 100%-Wired RDMA Control Ring (`bcast_ctrl_cmd` / `poll_ctrl_cmd`):
 *      `R0 -> Island-A` (7 switch peers) + `R0 -> R3 -> Island-B` (1 direct hop
 *      + 7 switch peers), `"S16M"` inline up to the capped QP grant, `"S16B"`
 *      multi-frame prefill and Radix bursts, 48-credit window replenished
 *      by child ACKs and completed nonempty 16-rank collectives.
 *   2. `pair_local_ar2_f32_to_bf16`: 1-hop intra-switch `pos ^ 1` sibling
 *      exchange (`0` cross-island bytes, `<=16 KiB` 1-rail vs `>16 KiB` 50/50).
 *   3. `pair_ag16`: 2-hop AllGather (`Hop 1` Direct DAC BlueFlame inline
 *      up to the capped QP grant, `Hop 2` intra-switch `AG8`). `alltoall_16` sends
 *      eight destination slices via DAC and one distinct pair to each K8 peer.
 *   4. `rs16_bf16`: 2-hop Reduce-Scatter (`Hop 1` intra-switch `RS8` -> `Hop 2`
 *      Direct DAC island sum -> 0-ULP `canonical_tree_sum_f32_16` -> BF16 RNE).
 *   5. `ar16_bf16` & `ar16_f32`:
 *      - Up to the configured cutoff (7168 bytes): DIRECT_AR2 -> SWITCH_FULL_AR8.
 *      - Larger inputs: SWITCH_RS8 -> DIRECT_AR2 -> SWITCH_AG8.
 *      - Hardware tiles up to 4 MiB. Passes above 512 KiB use seven XOR phases.
 *      - 100% 0-ULP bit-identical to `canonical_tree_sum_f32_16` across ALL modes!
 *   6. `ep16_dispatch_mxfp8` & `ep16_combine_latent_f32`: 2-hop hierarchical
 *      routing across Direct DAC + Switch, reducing latent outputs in canonical
 *      ascending `(src_expert_id, topk_slot)` FP32 order BEFORE `routed_expert_norm`.
 *   7. `owner_cache_gather_queries` & `owner_cache_scatter_outputs`: 1-hop
 *      intra-switch gather/scatter to `island_pos == mla_ordinal % 8` with
 *      strictly ZERO cross-island bytes!
 * ============================================================================ */

#include "s16_roce_td_verbs.hpp"
#include "s16_boundary_profile.hpp"
#include "s16_runtime_modes.hpp"

#include <algorithm>
#include <array>
#include <charconv>
#include <cstddef>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <mutex>
#include <string>
#include <type_traits>
#include <utility>
#include <vector>

#if defined(__ARM_NEON) || defined(__aarch64__)
#include <arm_neon.h>
#endif
#if defined(__linux__) && defined(__aarch64__)
#include <unistd.h>
#endif

namespace s16 {

namespace {

/* Reserved 64B cells in the [sizeof(GpuDirectRingControl) .. control_bytes) padding
 * of the 4096B-aligned control header page (16640 + 2048 = 18688 <= 20480):
 *   - 16 x 64B child control-ring credit ACK targets
 *   - 16 x 64B local control-ring zero/scratch cells */
static_assert(
    sizeof(GpuDirectRingControl) + 32u * sizeof(GpuDirectSeqCell) <=
        DirectSlabLayout::align_up(sizeof(GpuDirectRingControl), 4096u),
    "Control ACK cells must fit inside 4096B-aligned DirectSlabLayout::control_bytes");

constexpr size_t kCtrlSlotFlagTailBytes = 64u;
constexpr size_t kCtrlSlotUsableBytes =
    RdmaCtrlRingConfig::kSlotBytes - kCtrlSlotFlagTailBytes; /* 327,616 B */

enum class CtrlEnvelopeKind : uint32_t {
    kSingleS16M = 0x5331364Du, /* "M61S" / single S16M command */
    kBurstS16B  = 0x53313642u  /* "B61S" / multi-frame S16B burst */
};

struct alignas(8) WireCtrlEnvelope {
    uint32_t                   kind;          /* CtrlEnvelopeKind */
    uint32_t                   wire_bytes;    /* payload bytes following this envelope in slot */
    StepCmdHeader              cmd_hdr;       /* 24 B ("S16M") */
    CompactPrefillBurstHeader  burst_hdr;     /* 24 B ("S16B" when kind == kBurstS16B) */
};
static_assert(sizeof(WireCtrlEnvelope) == 56, "WireCtrlEnvelope must be 56 bytes");

constexpr size_t kMaxSingleCtrlPayloadBytes =
    kCtrlSlotUsableBytes - sizeof(WireCtrlEnvelope); /* 327,560 B */
static_assert(kMaxCtrlPayloadBytes == kMaxPrefillBurstFrames * kMaxSingleCtrlPayloadBytes);
static_assert(kMaxPrefillBurstFrames <= RdmaCtrlRingConfig::kCreditWindow);

struct alignas(16) SparsePacketWireHdr {
    uint32_t num_routes;
    uint32_t total_wire_bytes;
    uint32_t route_stride_bytes;
    uint32_t reserved;
};
static_assert(sizeof(SparsePacketWireHdr) == 16, "SparsePacketWireHdr must be 16 bytes");

/* ============================================================================
 * 0-ULP Bit-Exact ARM64 NEON BF16 <-> FP32 & Canonical Balanced-Tree Kernels
 * ============================================================================ */

#if defined(__ARM_NEON) || defined(__aarch64__)

inline void neon_bf16x8_to_f32x4x2(
    const bf16_t* src,
    float32x4_t& out_lo,
    float32x4_t& out_hi) noexcept
{
    uint16x8_t raw;
    std::memcpy(&raw, src, sizeof(raw));
    out_lo = vreinterpretq_f32_u32(vshll_n_u16(vget_low_u16(raw), 16));
    out_hi = vreinterpretq_f32_u32(vshll_n_u16(vget_high_u16(raw), 16));
}

/* 100% bit-identical to bf16_t::from_float() across all 2^32 IEEE-754 bit patterns
 * (exact Round-to-Nearest-Even + quiet-NaN bit 0x0040 preservation). */
inline uint16x4_t neon_f32x4_to_bf16x4_rne(float32x4_t v) noexcept {
    const uint32x4_t u      = vreinterpretq_u32_f32(v);
    const uint32x4_t abs_u  = vandq_u32(u, vdupq_n_u32(0x7FFFFFFFu));
    const uint32x4_t is_nan = vcgtq_u32(abs_u, vdupq_n_u32(0x7F800000u));
    const uint32x4_t lsb    = vandq_u32(vshrq_n_u32(u, 16), vdupq_n_u32(1u));
    const uint32x4_t bias   = vaddq_u32(vdupq_n_u32(0x00007FFFu), lsb);
    const uint32x4_t rne    = vshrq_n_u32(vaddq_u32(u, bias), 16);
    const uint32x4_t qnan   = vorrq_u32(vshrq_n_u32(u, 16), vdupq_n_u32(0x0040u));
    return vmovn_u32(vbslq_u32(is_nan, qnan, rne));
}

// Keep the two groups of four lanes independent. Sum adjacent ranks as
// they are loaded, avoiding sixteen expanded BF16 vectors per half.
inline float32x4x2_t neon_pair_sum(const float* a, const float* b) noexcept {
    return {{vaddq_f32(vld1q_f32(a),      vld1q_f32(b)),
             vaddq_f32(vld1q_f32(a + 4u), vld1q_f32(b + 4u))}};
}

inline float32x4x2_t neon_pair_sum(const bf16_t* a, const bf16_t* b) noexcept {
    float32x4_t a0, a1, b0, b1;
    neon_bf16x8_to_f32x4x2(a, a0, a1);
    neon_bf16x8_to_f32x4x2(b, b0, b1);
    return {{vaddq_f32(a0, b0), vaddq_f32(a1, b1)}};
}

inline float32x4x2_t neon_add(float32x4x2_t a, float32x4x2_t b) noexcept {
    return {{vaddq_f32(a.val[0], b.val[0]), vaddq_f32(a.val[1], b.val[1])}};
}

template <typename In>
inline float32x4x2_t neon_canonical_tree_sum_f32x4_8(const In* const* v, size_t i) noexcept {
    const auto q03 = neon_add(neon_pair_sum(v[0] + i, v[1] + i), neon_pair_sum(v[2] + i, v[3] + i));
    const auto q47 = neon_add(neon_pair_sum(v[4] + i, v[5] + i), neon_pair_sum(v[6] + i, v[7] + i));
    return neon_add(q03, q47);
}

template <typename In>
inline float32x4x2_t neon_canonical_tree_sum_f32x4_16(
    const std::array<const In*, 16>& v, size_t i) noexcept
{
    return neon_add(neon_canonical_tree_sum_f32x4_8(v.data(), i),
                    neon_canonical_tree_sum_f32x4_8(v.data() + 8u, i));
}

inline void neon_store_8(float* dst, float32x4x2_t v) noexcept {
    vst1q_f32(dst, v.val[0]);
    vst1q_f32(dst + 4u, v.val[1]);
}

inline void neon_store_8(bf16_t* dst, float32x4x2_t v) noexcept {
    const uint16x8_t packed = vcombine_u16(neon_f32x4_to_bf16x4_rne(v.val[0]),
                                           neon_f32x4_to_bf16x4_rne(v.val[1]));
    std::memcpy(dst, &packed, sizeof(packed));
}

#endif /* NEON */

inline void bf16_to_f32_span(const bf16_t* src, float* dst, size_t n) noexcept {
    size_t i = 0u;
#if defined(__ARM_NEON) || defined(__aarch64__)
    for (; i + 8u <= n; i += 8u) {
        float32x4_t lo, hi;
        neon_bf16x8_to_f32x4x2(src + i, lo, hi);
        vst1q_f32(dst + i,      lo);
        vst1q_f32(dst + i + 4u, hi);
    }
#endif
    for (; i < n; ++i) {
        dst[i] = src[i].to_float();
    }
}

inline void f32_to_bf16_span(const float* src, bf16_t* dst, size_t n) noexcept {
    // Load both vectors before writing, including for in-place compaction.
    size_t i = 0u;
#if defined(__ARM_NEON) || defined(__aarch64__)
    for (; i + 8u <= n; i += 8u) {
        neon_store_8(dst + i, {{vld1q_f32(src + i), vld1q_f32(src + i + 4u)}});
    }
#endif
    for (; i < n; ++i) {
        const bf16_t rounded = bf16_t::from_float(src[i]);
        std::memcpy(dst + i, &rounded, sizeof(rounded));
    }
}

inline void pair_add_f32_to_bf16_span(
    const float* lo,
    const float* hi,
    bf16_t* dst,
    size_t n) noexcept
{
#if defined(__clang__)
#pragma clang fp contract(off)
#endif
    size_t i = 0u;
#if defined(__ARM_NEON) || defined(__aarch64__)
    for (; i + 8u <= n; i += 8u) {
        neon_store_8(dst + i, neon_pair_sum(lo + i, hi + i));
    }
#endif
    for (; i < n; ++i) {
        dst[i] = bf16_t::from_float(lo[i] + hi[i]);
    }
}

template <typename Out>
inline Out final_round(float value) noexcept {
    if constexpr (std::is_same_v<Out, bf16_t>) return bf16_t::from_float(value);
    else return value;
}

inline float as_float(float v) noexcept { return v; }
inline float as_float(bf16_t v) noexcept { return v.to_float(); }

// Bound the footprint even for a full 14-shard receive. Hint only after
// the transport has observed every payload flag for this peer.
template <typename T>
inline void prefetch_rx_head(const T* src, size_t n) noexcept {
    constexpr size_t line = 64u / sizeof(T);
    const size_t end = std::min(n, 1024u / sizeof(T));
    for (size_t i = 0u; i < end; i += line) __builtin_prefetch(src + i, 0, 3);
}

// Fan out a tiny coherent shard in one read pass. Keep the contiguous
// switch pair in the TX slot so even a low inline grant needs no CQ drain.
inline void stage_tiny_shard(uint8_t* tx, uint8_t* dst, const uint8_t* src, size_t bytes) {
    if (dst == src) {
        std::memcpy(tx, src, bytes);
        return;
    }
#if defined(__ARM_NEON) || defined(__aarch64__)
    while (bytes >= 16u) {
        const auto v = vld1q_u8(src);
        vst1q_u8(tx, v);
        vst1q_u8(dst, v);
        src += 16u;
        tx += 16u;
        dst += 16u;
        bytes -= 16u;
    }
#endif
    for (size_t i = 0; i < bytes; ++i) tx[i] = dst[i] = src[i];
}

template <typename In>
inline float island_sum(const In* const* chunks, size_t i) noexcept {
    return canonical_island_sum_f32([&](size_t pos) { return as_float(chunks[pos][i]); });
}

// The two-hop gather sorts pointers once, in (island, position) order.
template <typename In, typename Out>
inline void reduce_16ranks_canonical(
    const std::array<const In*, 16>& ordered,
    Out* out_reduced,
    size_t begin, size_t end) noexcept
{
    size_t i = begin;
#if defined(__ARM_NEON) || defined(__aarch64__)
    constexpr size_t line = 64u / sizeof(In);
    for (; i + 8u <= end; i += 8u) {
        // Sixteen independent streams can exceed the hardware prefetcher.
        if ((i % line) == 0u && i + 2u * line < end) {
            for (const auto* src : ordered) __builtin_prefetch(src + i + 2u * line, 0, 1);
        }
        neon_store_8(out_reduced + i, neon_canonical_tree_sum_f32x4_16(ordered, i));
    }
#endif
    for (; i < end; ++i) {
        const float a = island_sum(ordered.data(), i);
        const float b = island_sum(ordered.data() + 8u, i);
        out_reduced[i] = final_round<Out>(a + b);
    }
}

// The switch receive stripes are already indexed by island position.
// Widen BF16 only in registers, then send one FP32 sum per element.
template <typename In>
inline void compute_island_subtrees(
    const std::array<const In*, 8>& chunks, float* dst, size_t begin, size_t end) noexcept
{
    size_t i = begin;
#if defined(__ARM_NEON) || defined(__aarch64__)
    for (; i + 8u <= end; i += 8u) {
        neon_store_8(dst + i, neon_canonical_tree_sum_f32x4_8(chunks.data(), i));
    }
#endif
    for (; i < end; ++i) dst[i] = island_sum(chunks.data(), i);
}

template <typename Out>
inline void combine_canonical_island_subtrees(
    const float* a, const float* b, Out* dst, size_t begin, size_t end) noexcept
{
    size_t i = begin;
#if defined(__ARM_NEON) || defined(__aarch64__)
    for (; i + 8u <= end; i += 8u) {
        neon_store_8(dst + i, neon_pair_sum(a + i, b + i));
    }
#endif
    for (; i < end; ++i) dst[i] = final_round<Out>(a[i] + b[i]);
}

inline void partition_8way_chunk(
    size_t total_elems,
    uint32_t part_idx,
    size_t& out_offset,
    size_t& out_count) noexcept
{
    const size_t base = total_elems / 8u;
    const size_t rem  = total_elems % 8u;
    out_offset = static_cast<size_t>(part_idx) * base + std::min<size_t>(part_idx, rem);
    out_count  = base + ((part_idx < rem) ? 1u : 0u);
}

// The proxy samples this counter concurrently for its idle policy. RX flags
// and slot credits provide the ordering for payload access.
inline uint64_t next_wire_seq(uint64_t& seq) noexcept {
    return __atomic_add_fetch(&seq, 1ULL, __ATOMIC_RELAXED);
}

constexpr size_t kOwnerCacheGatherWindow = 1u;
constexpr size_t kOwnerCacheScatterWindow = 2u;
static_assert(kOwnerCacheGatherWindow < kGpuDirectRingSlots);
static_assert(kOwnerCacheScatterWindow < kGpuDirectRingSlots);

// Alternate the data rail across chunks, starting on the usual parity rail.
// Credits stay on the parity rail to preserve ordering on a single QP.
inline S16HcaRole owner_cache_data_rail(S16HcaRole first, size_t chunk_idx) noexcept {
    if ((chunk_idx & 1u) == 0u) return first;
    return first == S16HcaRole::kSwitchRail0 ? S16HcaRole::kSwitchRail1 : S16HcaRole::kSwitchRail0;
}

// Poll the pending set before blocking on an individual XOR phase. The
// normal consume still performs the acquire, OSH barrier and credit logic.
// Bound speculative scans so a slow peer takes the usual relay/timeout path.
template <class Ready>
inline bool consume_k8(const S16ClusterTopology& topo, uint32_t rank, uint32_t first,
                       uint32_t end, const auto& consume, const Ready& ready) {
    uint32_t pending = (1u << end) - (1u << first);
    if constexpr (!std::is_same_v<Ready, std::nullptr_t>) {
        for (uint32_t scan = 0u; scan < 64u && (pending & (pending - 1u)); ++scan) {
            for (uint32_t bits = pending; bits; bits &= bits - 1u) {
                const uint32_t phase = __builtin_ctz(bits);
                const auto peer = topo.k8_xor_phase_peer_rank(rank, phase);
                if (!ready(peer)) continue;
                if (!consume(peer)) return false;
                pending &= ~(1u << phase);
            }
        }
    }
    for (; pending; pending &= pending - 1u)
        if (!consume(topo.k8_xor_phase_peer_rank(rank, __builtin_ctz(pending)))) return false;
    return true;
}

// Small exchanges post all seven peers before the first wait. For bulk,
// both endpoints finish the same bounded group of XOR phases before advancing.
template <class Ready = std::nullptr_t>
inline bool exchange_k8(
    const S16ClusterTopology& topo, uint32_t rank, bool bulk, std::atomic<uint64_t>& xor_schedules,
    const auto& post, const auto& consume, const auto& while_in_flight,
    uint32_t bulk_wave = 1u, const Ready& ready = nullptr)
{
    constexpr uint32_t phases = S16ClusterTopology::kK8XorPhases;
    if (bulk) xor_schedules.fetch_add(1ULL, std::memory_order_relaxed);
    const uint32_t wave = bulk ? bulk_wave : phases;
    for (uint32_t first = 1u; first <= phases; first += wave) {
        const uint32_t end = std::min(phases + 1u, first + wave);
        for (uint32_t phase = first; phase < end; ++phase) {
            if (!post(topo.k8_xor_phase_peer_rank(rank, phase))) return false;
        }
        if (!while_in_flight(first == 1u, end == phases + 1u)) return false;
        if (!consume_k8(topo, rank, first, end, consume, ready)) return false;
    }
    return true;
}

// Consecutive XOR phases select opposite parity rails. A 4 MiB tile
// carries 512 KiB per peer, permitting one such pair per wave.
constexpr uint32_t switch_wave(size_t pair_bytes) noexcept {
    const size_t budget = S16ClusterTopology::kXorPacingThresholdBytes;
    return pair_bytes <= budget / 2u ? 4u : 2u;
}
static_assert(switch_wave(4194304u / 8u) == 2u);

// RS8 stages all 16 BF16 shards in one TX slot. Each peer RX stripe holds
// two BF16 shards for the switch hop or one FP32 shard for the DAC hop.
constexpr size_t rs16_max_shard_elems(const DirectSlabLayout& layout) noexcept {
    const size_t max_chunk_by_tx = layout.tx_per_slot_bytes / (16u * sizeof(bf16_t));
    const size_t max_chunk_by_rx = layout.rx_per_peer_bytes / sizeof(float);
    return std::min({max_chunk_by_tx, max_chunk_by_rx, size_t(8388608u) / (16u * sizeof(bf16_t))});
}
static_assert(rs16_max_shard_elems(DirectSlabLayout::compute(
                  16u, S16_K31_VOCAB_SIZE * sizeof(float) * 8u)) == 163840u);
static_assert(rs16_max_shard_elems(DirectSlabLayout::compute(16u, 16u << 20)) == 262144u);

// Registered input bypasses switch TX staging. Each switch stripe must
// receive two BF16 slices. The DAC uses TX and two separate RX stripes
// (self scratch and partner) for one FP32 subtree each.
constexpr size_t rs16_registered_limit(const DirectSlabLayout& layout, size_t requested) noexcept {
    static_assert(2u * sizeof(bf16_t) == sizeof(float));
    return std::min({requested, layout.tx_per_slot_bytes / sizeof(float),
                     layout.rx_per_peer_bytes / sizeof(float),
                     layout.reduce_plane_bytes / (16u * sizeof(bf16_t))});
}
static_assert(rs16_registered_limit(DirectSlabLayout::compute(
                  16u, S16_K31_VOCAB_SIZE * sizeof(float) * 8u, 8u << 20), 262144u) == 262144u);
static_assert(rs16_registered_limit(DirectSlabLayout::compute(
                  16u, 512u << 10, 8u << 20), 262144u) == 131072u);

// Separate non-overlapping CPU intervals. A pipelined switch wave can
// encompass both subtree work and a DAC wait for the previous tile.
struct Rs16Profile {
    uint64_t start, prev;
    uint64_t stage = 0, sw = 0, remote = 0, local = 0, post = 0, wait = 0, combine = 0, credit = 0;
    size_t waves = 0, tiles = 0;

    explicit Rs16Profile(bool enabled) : start(enabled ? s16_steady_now_ns() : 0u), prev(start) {}

    void mark(uint64_t& elapsed) noexcept {
        if (!start) return;
        const uint64_t now = s16_steady_now_ns();
        elapsed += now - prev;
        prev = now;
    }

    void report(uint32_t rank, uint64_t seq, size_t shard, size_t limit, bool registered) const {
        std::fprintf(stderr,
            "[rs16_bf16] rank=%u seq=%llu shard=%zu registered=%u tile_limit=%zu tiles=%zu waves=%zu "
            "switch_bytes=%zu dac_bytes=%zu staged_bytes=%zu total_us=%.2f stage_us=%.2f switch_us=%.2f "
            "subtree_remote_us=%.2f subtree_local_us=%.2f dac_post_us=%.2f dac_wait_us=%.2f "
            "combine_us=%.2f credit_us=%.2f\n",
            rank, static_cast<unsigned long long>(seq), shard, unsigned(registered), limit, tiles, waves,
            shard * 14u * sizeof(bf16_t), shard * sizeof(float), registered ? 0u : shard * 14u * sizeof(bf16_t),
            (prev - start) * 1e-3, stage * 1e-3, sw * 1e-3, remote * 1e-3, local * 1e-3,
            post * 1e-3, wait * 1e-3, combine * 1e-3, credit * 1e-3);
    }
};

} // namespace

/* ============================================================================
 * 1. Base Slab Setup, Offsets, Fault Latch, Credit Backpressure & Proxy Thread
 * ============================================================================ */

bool K2K8BaseFabric::ReductionPool::start(bool enable_pcore_pinning, size_t helpers, std::string* out_err) {
    pinned = enable_pcore_pinning;
    worker_count = helpers;
    primary.generation.store(0u, std::memory_order_relaxed);
    bulk.generation.store(0u, std::memory_order_relaxed);
    caller_sleeping.store(false, std::memory_order_relaxed);
    const uint32_t worker_spins =
        enable_pcore_pinning ? kPinnedWorkerSpinIterations : kSpinIterations;
    try {
        for (size_t lane = 0u; lane < worker_count; ++lane) {
            workers[lane] = std::thread([this, lane, enable_pcore_pinning, worker_spins] {
                if (enable_pcore_pinning) {
                    (void)pin_current_thread_to_cpu(Gb10CpuAffinity::kGb10PcoreHelpers[lane]);
                }
                Group& group = lane < kDecodeHelpers ? primary : bulk;
                auto& generation = group.generation;
                auto& sleeping_workers = group.sleeping_workers;
                // Start at zero so a late-starting worker sees the first job.
                uint32_t seen = 0u;
                for (;;) {
                    for (uint32_t i = 0u; i < worker_spins; ++i) {
                        if (generation.load(std::memory_order_acquire) != seen) break;
                        s16_cpu_spin_pause();
                    }
                    if (generation.load(std::memory_order_acquire) == seen) {
                        // Register, then recheck in the same SC order as the
                        // dispatcher's increment and sleeper check. At least
                        // one side must observe the other's change.
                        sleeping_workers.fetch_add(1u, std::memory_order_seq_cst);
                        if (generation.load(std::memory_order_seq_cst) == seen) {
                            generation.wait(seen, std::memory_order_acquire);
                        }
                        sleeping_workers.fetch_sub(1u, std::memory_order_seq_cst);
                    }
                    seen = generation.load(std::memory_order_acquire);
                    if (!invoke) return;
                    invoke(context, lane);
                    if (remaining.fetch_sub(1u, std::memory_order_seq_cst) == 1u &&
                        caller_sleeping.load(std::memory_order_seq_cst)) {
                        remaining.notify_one();
                    }
                }
            });
        }
    } catch (...) {
        stop();
        if (out_err) *out_err = "K2K8BaseFabric: failed to start reduction workers";
        return false;
    }
    return true;
}

void K2K8BaseFabric::ReductionPool::stop() noexcept {
    std::lock_guard<std::mutex> lock(dispatch_mu);
    if (!worker_count) return;
    invoke = nullptr;
    primary.wake();
    bulk.wake();
    for (auto& worker : workers) {
        if (worker.joinable()) worker.join();
    }
    worker_count = 0u;
}

template <typename Fn>
void K2K8BaseFabric::ReductionPool::run(size_t len, const Fn& fn, size_t min_elems) {
    if (len < min_elems) {
        fn(0u, len);
        return;
    }
    // Serialize shutdown with dispatch. Workers only synchronize on the two
    // counters and never take the lock or call the transport.
    std::lock_guard<std::mutex> lock(dispatch_mu);
    const size_t active = len < kBulkMinElems ? std::min(worker_count, kDecodeHelpers) : worker_count;
    if (!active || len < 32u * (active + 1u)) {
        fn(0u, len);
        return;
    }
    // 32 elements align both BF16 and FP32 splits to 64-byte boundaries.
    // The caller handles the last range, including the only scalar tail.
    const size_t span = (len / (active + 1u) / 32u) * 32u;
    const auto run_lane = [&](size_t lane) { fn(lane * span, (lane + 1u) * span); };
    context = &run_lane;
    invoke = [](const void* arg, size_t lane) {
        (*static_cast<const decltype(run_lane)*>(arg))(lane);
    };
    remaining.store(static_cast<uint32_t>(active), std::memory_order_relaxed);
    primary.wake();
    if (active > kDecodeHelpers) bulk.wake();
    fn(active * span, len);
    // Acquire every helper's writes before releasing RX credits, posting TX,
    // or letting the stack-backed job go out of scope.
    const uint32_t caller_spins = pinned ? kPinnedCallerSpinIterations : kSpinIterations;
    for (uint32_t i = 0u; i < caller_spins; ++i) {
        if (remaining.load(std::memory_order_acquire) == 0u) return;
        s16_cpu_spin_pause();
    }
    // Mirror the worker handshake. If the last decrement misses the
    // registration, the SC recheck must already see zero.
    caller_sleeping.store(true, std::memory_order_seq_cst);
    uint32_t pending = remaining.load(std::memory_order_seq_cst);
    while (pending != 0u) {
        remaining.wait(pending, std::memory_order_acquire);
        pending = remaining.load(std::memory_order_acquire);
    }
    caller_sleeping.store(false, std::memory_order_seq_cst);
}

bool K2K8BaseFabric::init_base_slab_state(
    const S16ClusterTopology& topo,
    uint32_t my_rank,
    void* coherent_slab_base,
    const DirectSlabLayout& layout,
    const AdaptiveProxyNapConfig& nap_cfg,
    std::string* out_err,
    bool simulate_rdma_schedule)
{
    if (!coherent_slab_base) {
        if (out_err) *out_err = "K2K8BaseFabric: coherent_slab_base must not be null";
        return false;
    }
    if ((reinterpret_cast<uintptr_t>(coherent_slab_base) % alignof(GpuDirectRingControl)) != 0u) {
        if (out_err) *out_err = "K2K8BaseFabric: coherent_slab_base must be 64-byte aligned";
        return false;
    }
    if (topo.world_size == 0u || topo.world_size > kMaxFabricPeers || my_rank >= topo.world_size) {
        if (out_err) *out_err = "K2K8BaseFabric: invalid world_size or rank";
        return false;
    }
    if (topo.world_size == 16u && !topo.validate_k2k8_invariants()) {
        if (out_err) *out_err = "K2K8BaseFabric: invalid 16-node K2xK8 topology invariants";
        return false;
    }
    if (layout.control_bytes < sizeof(GpuDirectRingControl) + 32u * sizeof(GpuDirectSeqCell) ||
        layout.tx_per_slot_bytes < 4096u ||
        layout.rx_per_peer_bytes < 4096u ||
        layout.ctrl_ring_bytes < RdmaCtrlRingConfig::kTotalRingBytes ||
        layout.total_slab_bytes < layout.ctrl_ring_offset + layout.ctrl_ring_bytes) {
        if (out_err) *out_err = "K2K8BaseFabric: DirectSlabLayout regions invalid or undersized";
        return false;
    }

    // Resolve once for startup agreement. Switch peers must receive both
    // full inputs and the ordinary staging path must fit the same pair.
    size_t limit = S16ClusterTopology::kAr16TwoHopMaxBytes;
    if (const char* env = std::getenv("S16_AR16_TWOHOP_MAX_BYTES"); topo.world_size == 16u && env && *env) {
        const char* end = env + std::strlen(env);
        const auto parsed = std::from_chars(env, end, limit);
        if (parsed.ec != std::errc{} || parsed.ptr != end) {
            if (out_err) *out_err = "S16_AR16_TWOHOP_MAX_BYTES must be an unsigned decimal byte count";
            return false;
        }
    }
    ar16_two_hop_max_bytes_ = std::min({limit, S16ClusterTopology::kXorPacingThresholdBytes,
                                      layout.tx_per_slot_bytes / 2u, layout.rx_per_peer_bytes / 2u});
    const auto modes = RuntimeModes::from_env();
    rs16_registered_shard_elems_ = modes.rs16_registered_shard_elems;
    rs16_switch_wave_ = modes.rs16_switch_wave;
    profile_fabric_ = profile_rank(my_rank, std::getenv("S16_PROFILE"), std::getenv("S16_PROFILE_ALL_RANKS"));

    // This tuning changes only local work partitioning, never the wire plan.
#if defined(__linux__) && defined(__aarch64__)
    const bool enable_pcore_pinning = !simulate_rdma_schedule && ::sysconf(_SC_NPROCESSORS_ONLN) >= 20;
#else
    constexpr bool enable_pcore_pinning = false;
#endif
    size_t helpers = enable_pcore_pinning ? Gb10CpuAffinity::kDefaultReductionHelpers : ReductionPool::kDecodeHelpers;
    if (const char* env = std::getenv("S16_REDUCE_POOL_THREADS"); topo.world_size == 16u && env && *env) {
        const char* end = env + std::strlen(env);
        const auto parsed = std::from_chars(env, end, helpers);
        if (parsed.ec != std::errc{} || parsed.ptr != end || helpers > ReductionPool::kMaxHelpers) {
            if (out_err) *out_err = "S16_REDUCE_POOL_THREADS must be a helper count from 0 to 8";
            return false;
        }
    }
    // The legacy knob sets a common baseline. Per-stage overrides win.
    auto threshold = [&](const char* name, size_t& value) {
        const char* env = std::getenv(name);
        if (topo.world_size != 16u || !env || !*env) return true;
        const char* end = env + std::strlen(env);
        const auto parsed = std::from_chars(env, end, value);
        if (parsed.ec == std::errc{} && parsed.ptr == end) return true;
        if (out_err) *out_err = std::string(name) + " must be an unsigned decimal element count";
        return false;
    };
    auto& pool = reduction_pool_;
    pool.full_min_elems = 4096u;
    pool.subtree8_min_elems = 4096u;
    pool.final2_min_elems = 4096u;
    if (!threshold("S16_REDUCE_POOL_MIN_ELEMS", pool.full_min_elems)) return false;
    if (const char* env = std::getenv("S16_REDUCE_POOL_MIN_ELEMS"); env && *env)
        pool.subtree8_min_elems = pool.final2_min_elems = pool.full_min_elems;
    if (!threshold("S16_REDUCE_SUBTREE8_MIN_ELEMS", pool.subtree8_min_elems) ||
        !threshold("S16_REDUCE_FINAL2_MIN_ELEMS", pool.final2_min_elems)) return false;

    topo_       = topo;
    my_rank_    = my_rank;
    world_size_ = topo.world_size;
    slab_base_  = static_cast<uint8_t*>(coherent_slab_base);
    layout_     = layout;
    nap_cfg_    = nap_cfg;

    /* Zero-initialize control header page and control ring slot flags */
    std::memset(slab_base_ + layout_.control_offset, 0, layout_.control_bytes);
    for (uint32_t cs = 0u; cs < RdmaCtrlRingConfig::kNumSlots; ++cs) {
        std::memset(slab_base_ + ctrl_slot_flag_slab_offset(cs), 0, sizeof(uint64_t));
    }

    ring_ctrl_                     = reinterpret_cast<GpuDirectRingControl*>(slab_base_ + layout_.control_offset);
    ring_ctrl_->magic              = GpuDirectRingControl::kMagic;
    ring_ctrl_->world_size         = world_size_;
    ring_ctrl_->my_rank            = my_rank_;
    ring_ctrl_->slot_tx_bytes      = layout_.tx_per_slot_bytes;
    ring_ctrl_->slot_rx_peer_bytes = layout_.rx_per_peer_bytes;
    ring_ctrl_->fault.status       = static_cast<uint32_t>(RingFaultStatus::kOk);
    ring_ctrl_->fault.timeout_ns   = kDefaultRingTimeoutNs;

    local_mr_info_                 = DirectSlabMrInfo{};
    local_mr_info_.vaddr           = reinterpret_cast<uint64_t>(slab_base_);
    local_mr_info_.slab_bytes      = static_cast<uint32_t>(layout_.total_slab_bytes);
    local_mr_info_.layout_checksum = layout_.checksum_fnv1a32();

    wire_op_seq_ = 0ULL;
    rdma_schedule_ = world_size_ == 16u && (transport_is_hardware_rdma() || simulate_rdma_schedule);
    deferred_rx_credits_ = {};
    for (auto& slot_arr : last_sent_slot_seq_) {
        slot_arr.fill(0ULL);
    }
    for (auto& obs : max_observed_peer_seq_) {
        obs.store(0ULL, std::memory_order_relaxed);
    }

    {
        std::lock_guard<std::mutex> lk(ctrl_mu_);
        ctrl_credits_                 = RdmaCtrlCreditState{};
        next_ctrl_rx_seq_             = 1ULL;
        next_ctrl_relay_seq_          = 1ULL;
        ctrl_sync_floor_seq_          = 0ULL;
        last_forwarded_subtree_b_ack_ = 0ULL;
        next_burst_id_                = 1u;
        ctrl_dirty_since_sync_.store(false, std::memory_order_release);
        ctrl_next_relay_seq_hint_.store(1ULL, std::memory_order_release);
        single_rank_ctrl_queue_.clear();
        single_rank_ctrl_head_ = 0u;
    }
    {
        std::lock_guard<std::mutex> lk(proxy_mu_);
        armed_gpu_steps_.clear();
        armed_gpu_step_count_.store(0u, std::memory_order_release);
    }
    proxy_completed_steps_.store(0ULL, std::memory_order_relaxed);
    reset_local_traffic_counters();

    // Start before the verbs backend optionally pins the caller to one CPU.
    if (rdma_schedule_ && !reduction_pool_.start(enable_pcore_pinning, helpers, out_err)) return false;
    shutdown_flag_.store(false, std::memory_order_release);
    base_ready_.store(true, std::memory_order_release);
    return true;
}

size_t K2K8BaseFabric::peer_rx_flag_slab_offset(
    uint32_t slot_idx,
    uint32_t src_rank,
    S16HcaRole rail) const noexcept
{
    const uint8_t* cell = reinterpret_cast<const uint8_t*>(
        &ring_ctrl_->slots[slot_idx].peer_rx_flag[src_rank][static_cast<size_t>(rail)].seq);
    return static_cast<size_t>(cell - slab_base_);
}

size_t K2K8BaseFabric::rx_consumed_flag_slab_offset(
    uint32_t slot_idx,
    uint32_t consumer_rank) const noexcept
{
    const uint8_t* cell = reinterpret_cast<const uint8_t*>(
        &ring_ctrl_->slots[slot_idx].rx_consumed_seq[consumer_rank].seq);
    return static_cast<size_t>(cell - slab_base_);
}

size_t K2K8BaseFabric::ctrl_slot_flag_slab_offset(uint32_t ctrl_slot_idx) const noexcept {
    return layout_.ctrl_slot_offset(ctrl_slot_idx) + kCtrlSlotUsableBytes;
}

size_t K2K8BaseFabric::ctrl_ack_flag_slab_offset(uint32_t child_rank) const noexcept {
    return layout_.control_offset + sizeof(GpuDirectRingControl) +
           static_cast<size_t>(child_rank & 15u) * sizeof(GpuDirectSeqCell);
}

bool K2K8BaseFabric::check_fault_latched() const noexcept {
    if (!ring_ctrl_) return true;
    const uint32_t st = __atomic_load_n(&ring_ctrl_->fault.status, __ATOMIC_ACQUIRE);
    return st != static_cast<uint32_t>(RingFaultStatus::kOk);
}

void K2K8BaseFabric::latch_fault(
    RingFaultStatus status,
    uint32_t fault_rank,
    S16HcaRole fault_rail,
    uint64_t fault_seq,
    RoceWcError wc) noexcept
{
    if (!ring_ctrl_) return;
    auto& fault = ring_ctrl_->fault;
    uint32_t expected = 0u;
    if (!__atomic_compare_exchange_n(&fault.fault_claimed, &expected, 1u, false,
                                     __ATOMIC_ACQ_REL, __ATOMIC_RELAXED)) return;

    // Each rail's CQ is shared. Decode the failing WR, which can belong
    // to an earlier send or a different peer than the current operation.
    if (wc.status != 0u && wc.status != UINT32_MAX) {
        fault_rank = static_cast<uint32_t>(wc.wr_id >> 56u);
        fault_seq = wc.wr_id & ((1ULL << 56u) - 1ULL);
    }
    fault.fault_rank = fault_rank;
    fault.fault_rail = static_cast<uint32_t>(fault_rail);
    fault.vendor_err = wc.vendor_err;
    fault.fault_seq = fault_seq;
    fault.wc_status = wc.status;
    fault.wr_id = wc.wr_id;
    fault.qp_num = wc.qp_num;
    __atomic_store_n(&fault.status, static_cast<uint32_t>(status), __ATOMIC_RELEASE);
    std::fprintf(stderr, "[fabric] fault=%u peer=%u rail=%u seq=%llu wc_status=%u vendor_err=%u wr_id=%llu qp_num=%u\n",
                 static_cast<unsigned>(status), fault_rank, static_cast<unsigned>(fault_rail),
                 static_cast<unsigned long long>(fault_seq), wc.status, wc.vendor_err,
                 static_cast<unsigned long long>(wc.wr_id), wc.qp_num);
}

void K2K8BaseFabric::note_peer_wire_seq(uint32_t src_rank, uint64_t wseq) noexcept {
    if (src_rank >= kMaxFabricPeers) return;
    const uint64_t cur = max_observed_peer_seq_[src_rank].load(std::memory_order_relaxed);
    if (wseq > cur) {
        max_observed_peer_seq_[src_rank].store(wseq, std::memory_order_release);
    }
}

bool K2K8BaseFabric::wait_for_peer_rx_flag(
    uint32_t slot_idx,
    uint32_t src_rank,
    S16HcaRole rail,
    uint64_t expected_seq) noexcept
{
    if (check_fault_latched()) return false;
    const uint64_t* flag_ptr =
        &ring_ctrl_->slots[slot_idx].peer_rx_flag[src_rank][static_cast<size_t>(rail)].seq;

    if (__atomic_load_n(flag_ptr, __ATOMIC_ACQUIRE) >= expected_seq) {
        s16_host_osh_barrier();
        return true;
    }

    uint64_t timeout_ns = __atomic_load_n(&ring_ctrl_->fault.timeout_ns, __ATOMIC_RELAXED);
    if (timeout_ns == 0ULL) timeout_ns = kDefaultRingTimeoutNs;
    const uint64_t start_ns = s16_steady_now_ns();
    const bool hw_rdma = transport_is_hardware_rdma();
    const uint32_t check_mask = hw_rdma ? 2047u : 63u;

    uint32_t spins = 0u;
    while (true) {
        if (__atomic_load_n(flag_ptr, __ATOMIC_ACQUIRE) >= expected_seq) {
            s16_host_osh_barrier();
            return true;
        }
        if (((spins + 1u) & 15u) == 0u) {
            (void)transport_pump_relay();
        }
        if ((++spins & check_mask) == 0u) {
            if (shutdown_flag_.load(std::memory_order_acquire)) {
                latch_fault(RingFaultStatus::kShutdown, src_rank, rail, expected_seq);
                return false;
            }
            if (check_fault_latched()) return false;
            const uint64_t elapsed_ns = s16_steady_now_ns() - start_ns;
            if (!hw_rdma || elapsed_ns >= 250000ULL) {
                uint32_t reaped = 0u;
                if (!transport_poll_completions(reaped, nullptr)) {
                    return false;
                }
            }
            if (elapsed_ns >= timeout_ns) {
                latch_fault(RingFaultStatus::kTimeout, src_rank, rail, expected_seq);
                return false;
            }
            if (hw_rdma) {
                /* Pure userspace spin for first 500 us so sub-100 us RDMA hops never enter
                 * sched_yield() or ~70 us Linux nanosleep timer slack convoys! */
                if (elapsed_ns >= 2000000ULL) {
                    AdaptiveIdleNapController::sleep_us(15u);
                } else if (elapsed_ns >= 500000ULL) {
                    std::this_thread::yield();
                }
            } else {
                if ((spins & 2047u) == 0u) {
                    AdaptiveIdleNapController::sleep_us(15u);
                } else if ((spins & 255u) == 0u) {
                    std::this_thread::yield();
                }
            }
        }
        s16_cpu_spin_pause();
    }
}

bool K2K8BaseFabric::wait_for_tx_slot_credit(uint32_t slot_idx, uint32_t dst_rank) noexcept {
    const uint64_t prev_seq = last_sent_slot_seq_[slot_idx][dst_rank];
    if (prev_seq == 0ULL) return true;
    // A newer flag from the peer fences its previous DMA read of our TX.
    // Before reusing a remote RX stripe, schedules also finish the peer's
    // CPU reads or keep the new destination disjoint (pipelined RS16).
    if (max_observed_peer_seq_[dst_rank].load(std::memory_order_acquire) > prev_seq) {
        return true;
    }

    const uint64_t* ack_ptr = &ring_ctrl_->slots[slot_idx].rx_consumed_seq[dst_rank].seq;
    if (__atomic_load_n(ack_ptr, __ATOMIC_ACQUIRE) >= prev_seq) {
        return true;
    }

    uint64_t timeout_ns = __atomic_load_n(&ring_ctrl_->fault.timeout_ns, __ATOMIC_RELAXED);
    if (timeout_ns == 0ULL) timeout_ns = kDefaultRingTimeoutNs;
    const uint64_t start_ns = s16_steady_now_ns();
    const bool hw_rdma = transport_is_hardware_rdma();
    const uint32_t check_mask = hw_rdma ? 2047u : 63u;

    uint32_t spins = 0u;
    while (__atomic_load_n(ack_ptr, __ATOMIC_ACQUIRE) < prev_seq) {
        if (max_observed_peer_seq_[dst_rank].load(std::memory_order_acquire) > prev_seq) {
            return true;
        }
        if (((spins + 1u) & 15u) == 0u) {
            (void)transport_pump_relay();
        }
        if ((++spins & check_mask) == 0u) {
            if (shutdown_flag_.load(std::memory_order_acquire) || check_fault_latched()) {
                return false;
            }
            const uint64_t elapsed_ns = s16_steady_now_ns() - start_ns;
            if (!hw_rdma || elapsed_ns >= 250000ULL) {
                uint32_t reaped = 0u;
                if (!transport_poll_completions(reaped, nullptr)) return false;
            }
            if (elapsed_ns >= timeout_ns) {
                latch_fault(
                    RingFaultStatus::kTimeout,
                    dst_rank,
                    S16HcaRole::kSwitchRail0,
                    prev_seq);
                return false;
            }
            if (hw_rdma) {
                if (elapsed_ns >= 2000000ULL) {
                    AdaptiveIdleNapController::sleep_us(15u);
                } else if (elapsed_ns >= 500000ULL) {
                    std::this_thread::yield();
                }
            } else {
                if ((spins & 2047u) == 0u) {
                    AdaptiveIdleNapController::sleep_us(15u);
                } else if ((spins & 255u) == 0u) {
                    std::this_thread::yield();
                }
            }
        }
        s16_cpu_spin_pause();
    }
    return true;
}

bool K2K8BaseFabric::wait_for_local_tx_slot(uint32_t slot_idx) noexcept {
    // An unsignaled write may still be reading this local source after we
    // received the opposite direction. The next destination can be different
    // (notably in XOR phases), so retire every prior reader before staging.
    for (uint32_t peer = 0u; peer < world_size_; ++peer) {
        if (last_sent_slot_seq_[slot_idx][peer] != 0u) {
            if (!wait_for_tx_slot_credit(slot_idx, peer)) return false;
            last_sent_slot_seq_[slot_idx][peer] = 0u;
        }
    }
    return true;
}

bool K2K8BaseFabric::reserve_collective_tx_slot(uint64_t wire_seq) noexcept {
    // Flush before any wait, including the AG reservation overlapping a
    // direct receive. A credit from N expires at N+2, before reuse at N+3.
    return flush_expiring_rx_credits(wire_seq) &&
           wait_for_local_tx_slot(GpuDirectRingControl::slot_index_for_seq(wire_seq));
}

bool K2K8BaseFabric::release_rx_slot_credit(
    uint32_t slot_idx,
    uint32_t src_rank,
    S16HcaRole ack_rail,
    uint64_t consumed_seq) noexcept
{
    s16_host_osh_barrier();
    return transport_post_write_with_flag(
        src_rank,
        ack_rail,
        layout_.control_offset,
        rx_consumed_flag_slab_offset(slot_idx, my_rank_),
        0u,
        rx_consumed_flag_slab_offset(slot_idx, my_rank_),
        consumed_seq,
        false,
        nullptr);
}

bool K2K8BaseFabric::defer_or_release_rx_slot_credit(
    uint32_t slot_idx, uint32_t src_rank, S16HcaRole ack_rail, uint64_t consumed_seq) noexcept
{
    if (!rdma_schedule_) {
        return release_rx_slot_credit(slot_idx, src_rank, ack_rail, consumed_seq);
    }
    // Direct receives can stage a pair or AG shard for immediate posting.
    // Switch credits only record reads here. A later send to that peer
    // fences its TX staging (or release_rx_slot_credit fences the ACK).
    if (ack_rail == S16HcaRole::kDirectRail0) s16_host_osh_barrier();
    auto& ack = deferred_rx_credits_[slot_idx][src_rank];
    if (ack.seq != 0ULL && !release_rx_slot_credit(slot_idx, src_rank, ack.rail, ack.seq)) {
        return false;
    }
    ack = {consumed_seq, ack_rail};
    return true;
}

void K2K8BaseFabric::note_outbound_peer_flag_post(uint32_t dst_rank, uint64_t wire_seq) noexcept {
    last_sent_slot_seq_[GpuDirectRingControl::slot_index_for_seq(wire_seq)][dst_rank] = wire_seq;
    if (!rdma_schedule_) return;
    // Only successful collective posts count. The peer observes this flag
    // via note_peer_wire_seq before reusing the older slot. A same-sequence
    // flag (e.g. the two hops of PAIR_AG16) proves no such progress.
    for (auto& slot : deferred_rx_credits_) {
        auto& ack = slot[dst_rank];
        if (ack.seq != 0ULL && ack.seq < wire_seq) ack.seq = 0ULL;
    }
}

bool K2K8BaseFabric::flush_expiring_rx_credits(uint64_t upcoming_wseq, bool flush_all) noexcept {
    if (!rdma_schedule_) return true;
    // Reservations advance one sequence at a time. Paths that bypass
    // reservation flush all credits before advancing the wire sequence.
    constexpr uint32_t age = kGpuDirectRingSlots - 1u;
    if (!flush_all && upcoming_wseq <= age) return true;
    const uint32_t first = flush_all ? 0u : GpuDirectRingControl::slot_index_for_seq(upcoming_wseq - age);
    const uint32_t end = flush_all ? kGpuDirectRingSlots : first + 1u;
    for (uint32_t slot = first; slot < end; ++slot) {
        for (uint32_t peer = 0u; peer < world_size_; ++peer) {
            auto& ack = deferred_rx_credits_[slot][peer];
            if (ack.seq == 0ULL) continue;
            if (!release_rx_slot_credit(slot, peer, ack.rail, ack.seq)) return false;
            ack.seq = 0ULL;
        }
    }
    return true;
}

bool K2K8BaseFabric::post_one_to_one_striped(
    uint32_t slot_idx,
    uint64_t wire_seq,
    uint32_t dst_rank,
    bool is_switch_link,
    size_t local_tx_off,
    size_t remote_rx_off,
    size_t nbytes,
    bool track_completion)
{
    if (!wait_for_tx_slot_credit(slot_idx, dst_rank)) return false;
    const S16DualRailSplit plan =
        S16ClusterTopology::plan_one_to_one_striping(is_switch_link, nbytes);

    if (plan.use_dual_rail) {
        dual_rail_ops_.fetch_add(1ULL, std::memory_order_relaxed);
    }

    if (!transport_post_write_with_flag(
            dst_rank,
            plan.rail0_role,
            local_tx_off + plan.rail0_offset,
            remote_rx_off + plan.rail0_offset,
            plan.rail0_bytes,
            peer_rx_flag_slab_offset(slot_idx, my_rank_, plan.rail0_role),
            wire_seq,
            true,
            nullptr, {track_completion, 0u})) {
        return false;
    }
    if (plan.use_dual_rail && plan.rail1_bytes > 0u) {
        if (!transport_post_write_with_flag(
                dst_rank,
                plan.rail1_role,
                local_tx_off + plan.rail1_offset,
                remote_rx_off + plan.rail1_offset,
                plan.rail1_bytes,
                peer_rx_flag_slab_offset(slot_idx, my_rank_, plan.rail1_role),
                wire_seq,
                true,
                nullptr, {track_completion, 0u})) {
            return false;
        }
    }
    note_outbound_peer_flag_post(dst_rank, wire_seq);
    return true;
}

bool K2K8BaseFabric::wait_one_to_one_striped(
    uint32_t slot_idx,
    uint64_t wire_seq,
    uint32_t src_rank,
    bool is_switch_link,
    size_t nbytes)
{
    const S16DualRailSplit plan =
        S16ClusterTopology::plan_one_to_one_striping(is_switch_link, nbytes);

    if (!wait_for_peer_rx_flag(slot_idx, src_rank, plan.rail0_role, wire_seq)) {
        return false;
    }
    if (plan.use_dual_rail && plan.rail1_bytes > 0u) {
        if (!wait_for_peer_rx_flag(slot_idx, src_rank, plan.rail1_role, wire_seq)) {
            return false;
        }
    }
    note_peer_wire_seq(src_rank, wire_seq);
    return true;
}

bool K2K8BaseFabric::arm_gpu_doorbell_step(
    uint64_t doorbell_seq,
    const std::vector<GpuProxyPeerOp>& tx_ops,
    const std::vector<std::pair<uint32_t, S16HcaRole>>& expected_rx_flags)
{
    if (!base_ready_.load(std::memory_order_acquire) || doorbell_seq == 0ULL) {
        return false;
    }
    std::lock_guard<std::mutex> lk(proxy_mu_);
    armed_gpu_steps_.push_back(ArmedGpuStep{doorbell_seq, tx_ops, expected_rx_flags});
    armed_gpu_step_count_.fetch_add(1u, std::memory_order_release);
    return true;
}

void K2K8BaseFabric::start_proxy_thread() {
    if (proxy_thread_.joinable()) return;
    shutdown_flag_.store(false, std::memory_order_release);
    proxy_thread_ = std::thread([this]() { proxy_thread_loop(); });
}

void K2K8BaseFabric::stop_proxy_thread() noexcept {
    shutdown_flag_.store(true, std::memory_order_release);
    if (proxy_thread_.joinable()) {
        proxy_thread_.join();
    }
    reduction_pool_.stop();
}

void K2K8BaseFabric::proxy_thread_loop() {
    (void)pin_current_thread_to_cpu(nap_cfg_.sw_proxy_cpu);
    AdaptiveIdleNapController nap(nap_cfg_, s16_steady_now_ns());
    uint64_t last_seen_wire_seq = __atomic_load_n(&wire_op_seq_, __ATOMIC_RELAXED);

    while (!shutdown_flag_.load(std::memory_order_acquire)) {
        bool did_work = transport_pump_relay();
        const uint64_t cur_wire_seq = __atomic_load_n(&wire_op_seq_, __ATOMIC_RELAXED);
        if (cur_wire_seq != last_seen_wire_seq) {
            last_seen_wire_seq = cur_wire_seq;
            nap.note_activity(s16_steady_now_ns());
        }

        /* 1. On Rank 3 (Island-B wired control relay), locklessly peek at the next
         *    incoming control ring slot or dirty ACK state before acquiring ctrl_mu_. */
        if (world_size_ == 16u && my_rank_ == topo_.island_b_ctrl_relay_rank()) {
            const uint64_t hint_seq = ctrl_next_relay_seq_hint_.load(std::memory_order_acquire);
            const uint32_t hint_slot =
                static_cast<uint32_t>((hint_seq - 1ULL) % RdmaCtrlRingConfig::kNumSlots);
            const uint64_t* flag_ptr = reinterpret_cast<const uint64_t*>(
                slab_base_ + ctrl_slot_flag_slab_offset(hint_slot));
            if (__atomic_load_n(flag_ptr, __ATOMIC_ACQUIRE) >= hint_seq ||
                ctrl_dirty_since_sync_.load(std::memory_order_acquire)) {
                bool relayed = false;
                (void)try_relay_island_b_ctrl_frames(nullptr, &relayed);
                if (relayed) {
                    did_work = true;
                }
            }
        }

        /* 2. Lockless fast check for armed GPU-doorbell steps (`gpu_ready_seq >= step.seq`) */
        ArmedGpuStep ready_step{};
        bool have_gpu_step = false;
        if (armed_gpu_step_count_.load(std::memory_order_acquire) > 0u) {
            std::lock_guard<std::mutex> lk(proxy_mu_);
            if (!armed_gpu_steps_.empty()) {
                const uint64_t target_seq = armed_gpu_steps_.front().seq;
                const uint32_t slot_idx = GpuDirectRingControl::slot_index_for_seq(target_seq);
                const uint64_t gpu_seq = __atomic_load_n(
                    &ring_ctrl_->slots[slot_idx].gpu_ready_seq.seq,
                    __ATOMIC_ACQUIRE);
                if (gpu_seq >= target_seq) {
                    ready_step = std::move(armed_gpu_steps_.front());
                    armed_gpu_steps_.erase(armed_gpu_steps_.begin());
                    armed_gpu_step_count_.fetch_sub(1u, std::memory_order_release);
                    have_gpu_step = true;
                }
            }
        }

        if (have_gpu_step) {
            did_work = true;
            s16_host_osh_barrier();
            const uint32_t slot_idx = GpuDirectRingControl::slot_index_for_seq(ready_step.seq);
            bool ok = true;

            for (const auto& op : ready_step.tx_ops) {
                const size_t tx_off = layout_.tx_slot_offset(slot_idx) + op.tx_offset_in_slot;
                const size_t rx_off =
                    layout_.rx_peer_offset(slot_idx, my_rank_) + op.rx_offset_in_peer;
                if (!transport_post_write_with_flag(
                        op.dst_rank,
                        op.rail,
                        tx_off,
                        rx_off,
                        op.nbytes,
                        peer_rx_flag_slab_offset(slot_idx, my_rank_, op.rail),
                        ready_step.seq,
                        true,
                        nullptr)) {
                    ok = false;
                    break;
                }
            }
            if (ok) {
                for (const auto& rx_w : ready_step.rx_waits) {
                    if (!wait_for_peer_rx_flag(slot_idx, rx_w.first, rx_w.second, ready_step.seq)) {
                        ok = false;
                        break;
                    }
                }
            }
            if (ok) {
                s16_host_osh_barrier();
                __atomic_store_n(
                    &ring_ctrl_->slots[slot_idx].proxy_done_seq.seq,
                    ready_step.seq,
                    __ATOMIC_RELEASE);
                proxy_completed_steps_.fetch_add(1ULL, std::memory_order_release);
            }
        }

        /* 3. Only poll send CQ from proxy thread when proxy thread itself posted work,
         *    preventing rail_mu_ contention with synchronous host collectives on ibv_td QPs! */
        if (did_work) {
            uint32_t reaped = 0u;
            (void)transport_poll_completions(reaped, nullptr);
            nap.note_activity(s16_steady_now_ns());
        } else {
            const uint32_t sleep_us = nap.evaluate_sleep_us(s16_steady_now_ns(), 0u);
            AdaptiveIdleNapController::sleep_us(sleep_us);
        }
    }
}

/* ============================================================================
 * 2. 2-Hop Wired RDMA Control Ring (`bcast_ctrl_cmd` & `poll_ctrl_cmd`)
 *    Tree: Rank 0 -> 7 Island-A switch peers + Direct DAC relay Rank 3
 *          Rank 3 -> 7 Island-B switch peers
 * ============================================================================ */

// The synchronous engine has finished a nonempty all-rank exchange.
// Sibling, owner-cache and no-op calls cannot retire control credits.
void K2K8BaseFabric::note_data_plane_collective_sync() noexcept {
    if (world_size_ != 16u || !ctrl_dirty_since_sync_.load(std::memory_order_acquire)) {
        return;
    }
    std::lock_guard<std::mutex> lk(ctrl_mu_);
    ctrl_credits_.note_collective_sync();
    if (my_rank_ == 0u) {
        ctrl_sync_floor_seq_ = ctrl_credits_.acked_seq;
    } else {
        const uint64_t consumed = (next_ctrl_rx_seq_ > 1ULL) ? (next_ctrl_rx_seq_ - 1ULL) : 0ULL;
        if (consumed > ctrl_sync_floor_seq_) {
            ctrl_sync_floor_seq_ = consumed;
        }
    }
    ctrl_dirty_since_sync_.store(false, std::memory_order_release);
}

void K2K8BaseFabric::latch_ctrl_overrun(uint64_t expected, uint64_t observed, std::string* out_err) {
    const bool relay = world_size_ == 16u && my_rank_ == topo_.island_b_ctrl_relay_rank();
    const bool leaf_b = world_size_ == 16u && !relay &&
                        topo_.entry(my_rank_).island_group != topo_.entry(0u).island_group;
    const uint32_t parent = leaf_b ? topo_.island_b_ctrl_relay_rank() : 0u;
    const auto rail = relay ? S16HcaRole::kDirectRail0 : world_size_ == 16u
        ? topo_.select_switch_multi_peer_hca(parent, my_rank_) : S16HcaRole::kSwitchRail0;
    latch_fault(RingFaultStatus::kCtrlOverrun, parent, rail, expected);
    if (out_err) *out_err = "Control ring overrun, expected " + std::to_string(expected) +
                           ", observed " + std::to_string(observed);
}

bool K2K8BaseFabric::forward_island_b_subtree_ack_locked() noexcept {
    if (world_size_ != 16u || my_rank_ != topo_.island_b_ctrl_relay_rank()) {
        return false;
    }
    uint32_t children[8]{};
    const size_t n_children = topo_.ctrl_tree_children(my_rank_, children);

    const uint64_t r3_consumed = std::max<uint64_t>(
        (next_ctrl_rx_seq_ > 1ULL) ? (next_ctrl_rx_seq_ - 1ULL) : 0ULL,
        ctrl_sync_floor_seq_);
    uint64_t subtree_b_ack = r3_consumed;
    for (size_t i = 0u; i < n_children; ++i) {
        const uint64_t* leaf_cell = reinterpret_cast<const uint64_t*>(
            slab_base_ + ctrl_ack_flag_slab_offset(children[i]));
        const uint64_t leaf_v =
            std::max(__atomic_load_n(leaf_cell, __ATOMIC_ACQUIRE), ctrl_sync_floor_seq_);
        if (leaf_v < subtree_b_ack) {
            subtree_b_ack = leaf_v;
        }
    }
    if (subtree_b_ack > last_forwarded_subtree_b_ack_) {
        if (transport_post_write_with_flag(
                0u,
                S16HcaRole::kDirectRail0,
                layout_.control_offset,
                ctrl_ack_flag_slab_offset(my_rank_),
                0u,
                ctrl_ack_flag_slab_offset(my_rank_),
                subtree_b_ack,
                false,
                nullptr)) {
            last_forwarded_subtree_b_ack_ = subtree_b_ack;
            return true;
        }
    }
    return false;
}

bool K2K8BaseFabric::try_relay_island_b_ctrl_frames(
    std::string* out_err,
    bool* out_did_relay)
{
    if (out_did_relay) *out_did_relay = false;
    if (world_size_ != 16u || my_rank_ != topo_.island_b_ctrl_relay_rank()) {
        return true;
    }

    std::lock_guard<std::mutex> lk(ctrl_mu_);
    if (check_fault_latched()) return false;
    if (forward_island_b_subtree_ack_locked() && out_did_relay) {
        *out_did_relay = true;
    }

    uint32_t children[8]{};
    const size_t n_children = topo_.ctrl_tree_children(my_rank_, children);

    while (true) {
        const uint64_t cseq = next_ctrl_relay_seq_;
        const uint32_t cslot =
            static_cast<uint32_t>((cseq - 1ULL) % RdmaCtrlRingConfig::kNumSlots);
        const uint64_t* flag_ptr =
            reinterpret_cast<const uint64_t*>(slab_base_ + ctrl_slot_flag_slab_offset(cslot));

        const uint64_t flag = __atomic_load_n(flag_ptr, __ATOMIC_ACQUIRE);
        if (flag < cseq) break;
        if (flag > cseq) {
            latch_ctrl_overrun(cseq, flag, out_err);
            return false;
        }

        /* Enforce 48-credit window across all 7 Island-B leaf children before
         * relaying `cseq` so a stalled leaf's ring slot is NEVER overwritten! */
        uint64_t min_leaf_b_ack = UINT64_MAX;
        for (size_t i = 0u; i < n_children; ++i) {
            const uint64_t* leaf_cell = reinterpret_cast<const uint64_t*>(
                slab_base_ + ctrl_ack_flag_slab_offset(children[i]));
            const uint64_t leaf_v =
                std::max(__atomic_load_n(leaf_cell, __ATOMIC_ACQUIRE), ctrl_sync_floor_seq_);
            if (leaf_v < min_leaf_b_ack) min_leaf_b_ack = leaf_v;
        }
        if (n_children == 0u) min_leaf_b_ack = cseq;
        if ((cseq - min_leaf_b_ack) > RdmaCtrlRingConfig::kCreditWindow) {
            break;
        }

        s16_host_osh_barrier();

        const size_t slot_off = layout_.ctrl_slot_offset(cslot);
        WireCtrlEnvelope env{};
        std::memcpy(&env, slab_base_ + slot_off, sizeof(env));
        const size_t frame_bytes = sizeof(WireCtrlEnvelope) + env.wire_bytes;
        if (frame_bytes > kCtrlSlotUsableBytes) {
            if (out_err) *out_err = "K2K8BaseFabric: corrupted control frame size on relay rank 3";
            return false;
        }

        const size_t flag_off = ctrl_slot_flag_slab_offset(cslot);
        for (size_t i = 0u; i < n_children; ++i) {
            const uint32_t child = children[i];
            const S16HcaRole sw_rail = topo_.select_switch_multi_peer_hca(my_rank_, child);
            if (!transport_post_write_with_flag(
                    child,
                    sw_rail,
                    slot_off,
                    slot_off,
                    frame_bytes,
                    flag_off,
                    cseq,
                    true,
                    out_err)) {
                return false;
            }
        }
        ++next_ctrl_relay_seq_;
        ctrl_next_relay_seq_hint_.store(next_ctrl_relay_seq_, std::memory_order_release);
        ctrl_dirty_since_sync_.store(true, std::memory_order_release);
        if (out_did_relay) *out_did_relay = true;
    }

    if (forward_island_b_subtree_ack_locked() && out_did_relay) {
        *out_did_relay = true;
    }
    return true;
}

bool K2K8BaseFabric::bcast_ctrl_cmd(
    const StepCmdHeader& hdr,
    const void* payload,
    size_t payload_bytes,
    std::string* out_err)
{
    if (!base_ready_.load(std::memory_order_acquire) || check_fault_latched()) {
        if (out_err) *out_err = "K2K8BaseFabric::bcast_ctrl_cmd: fabric not healthy";
        return false;
    }
    if (my_rank_ != 0u) {
        if (out_err) *out_err = "K2K8BaseFabric::bcast_ctrl_cmd: only rank 0 may broadcast";
        return false;
    }
    if (!hdr.valid_magic()) {
        if (out_err) *out_err = "K2K8BaseFabric::bcast_ctrl_cmd: invalid StepCmdHeader magic";
        return false;
    }
    if (payload_bytes > 0u && payload == nullptr) {
        if (out_err) *out_err = "K2K8BaseFabric::bcast_ctrl_cmd: null payload with non-zero length";
        return false;
    }

    const size_t max_burst_total =
        static_cast<size_t>(kMaxPrefillBurstFrames) * kMaxSingleCtrlPayloadBytes;
    if (payload_bytes > max_burst_total) {
        if (out_err) *out_err = "K2K8BaseFabric::bcast_ctrl_cmd: payload exceeds S16B burst cap";
        return false;
    }

    std::unique_lock<std::mutex> lk(ctrl_mu_);
    ctrl_dirty_since_sync_.store(true, std::memory_order_release);

    /* Single-rank loopback mode (world_size == 1) */
    if (world_size_ == 1u) {
        LoopbackCtrlMsg msg{};
        msg.hdr = hdr;
        if (payload_bytes > 0u) {
            const uint8_t* p = static_cast<const uint8_t*>(payload);
            msg.payload.assign(p, p + payload_bytes);
        }
        single_rank_ctrl_queue_.push_back(std::move(msg));
        return true;
    }

    /* Enumerate Hop-1 children:
     *   - For K2xK8 (W=16): 7 Island-A switch peers + Direct DAC relay Rank 3 (8 children).
     *   - For W < 16: all W-1 peers. */
    uint32_t children[16]{};
    size_t n_children = 0u;
    if (world_size_ == 16u) {
        n_children = topo_.ctrl_tree_children(0u, children);
    } else {
        for (uint32_t r = 1u; r < world_size_; ++r) children[n_children++] = r;
    }

    const bool use_multi_frame_burst = (payload_bytes > kMaxSingleCtrlPayloadBytes);
    const size_t num_frames = use_multi_frame_burst
                                  ? ((payload_bytes + kMaxSingleCtrlPayloadBytes - 1u) /
                                     kMaxSingleCtrlPayloadBytes)
                                  : 1u;
    const uint16_t burst_id = use_multi_frame_burst ? next_burst_id_++ : 0u;
    const uint8_t* payload_bytes_ptr = static_cast<const uint8_t*>(payload);

    for (size_t f = 0u; f < num_frames; ++f) {
        /* Enforce 48-credit window (`RdmaCtrlRingConfig::kCreditWindow = 48`):
         * If no collective sync reset credits recently, wait on child ACK cells. */
        if (!ctrl_credits_.can_post()) {
            const uint64_t need_ack =
                ctrl_credits_.next_tx_seq - RdmaCtrlRingConfig::kCreditWindow;
            uint64_t timeout_ns = __atomic_load_n(&ring_ctrl_->fault.timeout_ns, __ATOMIC_RELAXED);
            if (timeout_ns == 0ULL) timeout_ns = kDefaultRingTimeoutNs;
            const uint64_t start_ns = s16_steady_now_ns();

            uint32_t ack_spins = 0u;
            while (true) {
                uint64_t min_child_ack = UINT64_MAX;
                for (size_t c = 0u; c < n_children; ++c) {
                    const uint64_t* ack_cell = reinterpret_cast<const uint64_t*>(
                        slab_base_ + ctrl_ack_flag_slab_offset(children[c]));
                    const uint64_t v =
                        std::max(__atomic_load_n(ack_cell, __ATOMIC_ACQUIRE), ctrl_sync_floor_seq_);
                    if (v < min_child_ack) min_child_ack = v;
                }
                if (min_child_ack != UINT64_MAX && min_child_ack >= need_ack) {
                    ctrl_credits_.acked_seq = min_child_ack;
                    break;
                }
                if (s16_steady_now_ns() - start_ns >= timeout_ns ||
                    shutdown_flag_.load(std::memory_order_acquire)) {
                    if (out_err) *out_err = "K2K8BaseFabric::bcast_ctrl_cmd: 48-credit window ACK timeout";
                    return false;
                }
                if ((++ack_spins & 255u) == 0u) {
                    std::this_thread::yield();
                } else {
                    s16_cpu_spin_pause();
                }
            }
        }

        uint64_t cseq = 0ULL;
        const uint32_t cslot = ctrl_credits_.allocate_slot(cseq);
        const size_t slot_off = layout_.ctrl_slot_offset(cslot);
        const size_t flag_off = ctrl_slot_flag_slab_offset(cslot);

        const size_t chunk_off = f * kMaxSingleCtrlPayloadBytes;
        const size_t chunk_len = use_multi_frame_burst
                                     ? std::min(kMaxSingleCtrlPayloadBytes, payload_bytes - chunk_off)
                                     : payload_bytes;

        WireCtrlEnvelope env{};
        env.kind       = static_cast<uint32_t>(
            use_multi_frame_burst ? CtrlEnvelopeKind::kBurstS16B : CtrlEnvelopeKind::kSingleS16M);
        env.wire_bytes = static_cast<uint32_t>(chunk_len);
        env.cmd_hdr    = hdr;
        if (use_multi_frame_burst) {
            env.burst_hdr.magic              = kBurstCmdMagic;
            env.burst_hdr.burst_id           = burst_id;
            env.burst_hdr.frame_idx          = static_cast<uint8_t>(f);
            env.burst_hdr.total_frames       = static_cast<uint8_t>(num_frames);
            env.burst_hdr.slot               = 0;
            env.burst_hdr.start_pos          = static_cast<int32_t>(chunk_off / 4u);
            env.burst_hdr.frame_tokens       = static_cast<uint32_t>(chunk_len / 4u);
            env.burst_hdr.total_burst_tokens = static_cast<uint32_t>(payload_bytes / 4u);
        }

        std::memcpy(slab_base_ + slot_off, &env, sizeof(env));
        if (chunk_len > 0u) {
            std::memcpy(slab_base_ + slot_off + sizeof(env), payload_bytes_ptr + chunk_off, chunk_len);
        }
        s16_host_osh_barrier();

        const size_t frame_bytes = sizeof(env) + chunk_len;
        for (size_t i = 0u; i < n_children; ++i) {
            const uint32_t child = children[i];
            S16HcaRole rail = S16HcaRole::kSwitchRail0;
            if (world_size_ == 16u) {
                if (child == topo_.entry(0u).direct_peer_rank) {
                    rail = S16HcaRole::kDirectRail0;
                } else {
                    rail = topo_.select_switch_multi_peer_hca(0u, child);
                }
            }
            if (!transport_post_write_with_flag(
                    child,
                    rail,
                    slot_off,
                    slot_off,
                    frame_bytes,
                    flag_off,
                    cseq,
                    true,
                    out_err)) {
                return false;
            }
        }
    }
    return true;
}

bool K2K8BaseFabric::poll_ctrl_cmd(
    StepCmdHeader& out_hdr,
    void* out_payload_buf,
    size_t max_payload_bytes,
    uint64_t timeout_us,
    bool& out_timed_out,
    std::string* out_err)
{
    out_timed_out = false;
    if (!base_ready_.load(std::memory_order_acquire) || check_fault_latched()) {
        if (out_err) *out_err = "K2K8BaseFabric::poll_ctrl_cmd: fabric not healthy";
        return false;
    }

    if (world_size_ == 1u) {
        std::lock_guard<std::mutex> lk(ctrl_mu_);
        if (single_rank_ctrl_head_ >= single_rank_ctrl_queue_.size()) {
            out_timed_out = true;
            return true;
        }
        const auto& msg = single_rank_ctrl_queue_[single_rank_ctrl_head_++];
        if (msg.payload.size() > max_payload_bytes ||
            (!msg.payload.empty() && out_payload_buf == nullptr)) {
            if (out_err) *out_err = "K2K8BaseFabric::poll_ctrl_cmd: output payload buffer too small";
            return false;
        }
        out_hdr = msg.hdr;
        if (!msg.payload.empty()) {
            std::memcpy(out_payload_buf, msg.payload.data(), msg.payload.size());
        }
        return true;
    }

    if (my_rank_ == 0u) {
        if (out_err) *out_err = "K2K8BaseFabric::poll_ctrl_cmd: rank 0 is broadcast root";
        return false;
    }

    const uint64_t timeout_ns = timeout_us * 1000ULL;
    uint64_t start_ns         = s16_steady_now_ns();

    auto wait_and_read_next_frame = [&](WireCtrlEnvelope& out_env,
                                        uint8_t* dst_chunk,
                                        size_t max_chunk,
                                        uint64_t& out_cseq) -> int {
        while (true) {
            if (world_size_ == 16u && my_rank_ == topo_.island_b_ctrl_relay_rank()) {
                if (!try_relay_island_b_ctrl_frames(out_err)) return -1;
            }

            uint64_t cseq = 0ULL;
            uint32_t cslot = 0u;
            {
                std::lock_guard<std::mutex> lk(ctrl_mu_);
                cseq  = next_ctrl_rx_seq_;
                cslot = static_cast<uint32_t>((cseq - 1ULL) % RdmaCtrlRingConfig::kNumSlots);
            }
            const uint64_t* flag_ptr =
                reinterpret_cast<const uint64_t*>(slab_base_ + ctrl_slot_flag_slab_offset(cslot));

            const uint64_t flag = __atomic_load_n(flag_ptr, __ATOMIC_ACQUIRE);
            if (flag > cseq) {
                latch_ctrl_overrun(cseq, flag, out_err);
                return -1;
            }
            if (flag == cseq) {
                s16_host_osh_barrier();
                /* Ensure Rank 3 has relayed this frame to Island B BEFORE consuming `cslot`!
                 * If an Island-B leaf is backpressured (>48 credits behind), wait here until
                 * `next_ctrl_relay_seq_ > cseq` so Rank 3 never advances `r3_consumed` or lets
                 * a slot wrap ahead of Hop-2 relay! */
                if (world_size_ == 16u && my_rank_ == topo_.island_b_ctrl_relay_rank()) {
                    while (true) {
                        if (!try_relay_island_b_ctrl_frames(out_err)) return -1;
                        bool relayed_this = false;
                        {
                            std::lock_guard<std::mutex> lk(ctrl_mu_);
                            relayed_this = (next_ctrl_relay_seq_ > cseq);
                        }
                        if (relayed_this) break;
                        if (shutdown_flag_.load(std::memory_order_acquire) || check_fault_latched()) {
                            return -1;
                        }
                        if (s16_steady_now_ns() - start_ns >= timeout_ns) {
                            return 0;
                        }
                        std::this_thread::yield();
                    }
                }

                const size_t slot_off = layout_.ctrl_slot_offset(cslot);
                std::memcpy(&out_env, slab_base_ + slot_off, sizeof(out_env));
                if (out_env.wire_bytes > kMaxSingleCtrlPayloadBytes ||
                    out_env.wire_bytes > max_chunk) {
                    if (out_err) *out_err = "K2K8BaseFabric::poll_ctrl_cmd: payload exceeds buffer";
                    return -1;
                }
                if (out_env.wire_bytes > 0u) {
                    if (!dst_chunk) {
                        if (out_err) *out_err = "K2K8BaseFabric::poll_ctrl_cmd: null out_payload_buf";
                        return -1;
                    }
                    std::memcpy(dst_chunk, slab_base_ + slot_off + sizeof(out_env), out_env.wire_bytes);
                }

                {
                    std::lock_guard<std::mutex> lk(ctrl_mu_);
                    ++next_ctrl_rx_seq_;
                    ctrl_dirty_since_sync_.store(true, std::memory_order_release);
                    if (world_size_ == 16u && my_rank_ == topo_.island_b_ctrl_relay_rank()) {
                        (void)forward_island_b_subtree_ack_locked();
                    }
                }
                out_cseq = cseq;

                /* Send lightweight 8B inline credit ACK back up the 2-hop control tree:
                 *   - Island-A leaves ACK Rank 0 directly.
                 *   - Island-B leaves ACK Relay Rank 3, which forwards `min(r3, all 7 Island-B leaves)`
                 *     to Rank 0 via `forward_island_b_subtree_ack_locked()`! */
                if ((cseq & 3ULL) == 0ULL) {
                    if (world_size_ == 16u) {
                        const uint32_t relay_r3 = topo_.island_b_ctrl_relay_rank();
                        if (topo_.entry(my_rank_).island_group == topo_.entry(0u).island_group) {
                            (void)transport_post_write_with_flag(
                                0u,
                                S16HcaRole::kSwitchRail0,
                                layout_.control_offset,
                                ctrl_ack_flag_slab_offset(my_rank_),
                                0u,
                                ctrl_ack_flag_slab_offset(my_rank_),
                                cseq,
                                false,
                                nullptr);
                        } else if (my_rank_ != relay_r3) {
                            (void)transport_post_write_with_flag(
                                relay_r3,
                                S16HcaRole::kSwitchRail0,
                                layout_.control_offset,
                                ctrl_ack_flag_slab_offset(my_rank_),
                                0u,
                                ctrl_ack_flag_slab_offset(my_rank_),
                                cseq,
                                false,
                                nullptr);
                        }
                    } else {
                        (void)transport_post_write_with_flag(
                            0u,
                            S16HcaRole::kSwitchRail0,
                            layout_.control_offset,
                            ctrl_ack_flag_slab_offset(my_rank_),
                            0u,
                            ctrl_ack_flag_slab_offset(my_rank_),
                            cseq,
                            false,
                            nullptr);
                    }
                }
                return 1;
            }

            if (shutdown_flag_.load(std::memory_order_acquire) || check_fault_latched()) {
                return -1;
            }
            if (s16_steady_now_ns() - start_ns >= timeout_ns) {
                return 0; /* timed out */
            }
            std::this_thread::yield();
        }
    };

    WireCtrlEnvelope first_env{};
    uint64_t first_seq = 0ULL;
    uint8_t* dst_bytes = static_cast<uint8_t*>(out_payload_buf);
    const int rc0 = wait_and_read_next_frame(first_env, dst_bytes, max_payload_bytes, first_seq);
    if (rc0 < 0) return false;
    if (rc0 == 0) {
        out_timed_out = true;
        return true;
    }

    if (first_env.kind == static_cast<uint32_t>(CtrlEnvelopeKind::kSingleS16M)) {
        out_hdr = first_env.cmd_hdr;
        return true;
    }

    if (first_env.kind != static_cast<uint32_t>(CtrlEnvelopeKind::kBurstS16B) ||
        !first_env.burst_hdr.valid_magic() ||
        first_env.burst_hdr.frame_idx != 0u ||
        first_env.burst_hdr.total_frames == 0u ||
        first_env.burst_hdr.total_frames > kMaxPrefillBurstFrames) {
        if (out_err) *out_err = "K2K8BaseFabric::poll_ctrl_cmd: invalid S16B burst header";
        return false;
    }

    // The first frame may have arrived at the end of an idle poll. Give
    // the rest of this burst one bounded assembly interval, shared by all
    // remaining frames. A partial command cannot be resumed by a later poll.
    start_ns = s16_steady_now_ns();
    const uint8_t total_frames = first_env.burst_hdr.total_frames;
    const uint16_t burst_id    = first_env.burst_hdr.burst_id;
    size_t assembled           = first_env.wire_bytes;

    for (uint8_t f = 1u; f < total_frames; ++f) {
        WireCtrlEnvelope f_env{};
        uint64_t f_seq = 0ULL;
        const int rcf = wait_and_read_next_frame(
            f_env,
            dst_bytes ? (dst_bytes + assembled) : nullptr,
            (max_payload_bytes >= assembled) ? (max_payload_bytes - assembled) : 0u,
            f_seq);
        if (rcf <= 0) {
            if (out_err) *out_err = "K2K8BaseFabric::poll_ctrl_cmd: incomplete multi-frame S16B burst";
            return false;
        }
        if (f_env.kind != static_cast<uint32_t>(CtrlEnvelopeKind::kBurstS16B) ||
            !f_env.burst_hdr.valid_magic() ||
            f_env.burst_hdr.burst_id != burst_id ||
            f_env.burst_hdr.frame_idx != f) {
            if (out_err) *out_err = "K2K8BaseFabric::poll_ctrl_cmd: out-of-sequence S16B burst frame";
            return false;
        }
        assembled += f_env.wire_bytes;
    }

    out_hdr = first_env.cmd_hdr;
    out_hdr.payload_bytes = static_cast<uint32_t>(assembled);
    return true;
}

/* ============================================================================
 * 3. `pair_local_ar2_f32_to_bf16` (1-Hop Intra-Switch `pos ^ 1` Sibling, 0 Cross-Island!)
 * ============================================================================ */

bool K2K8BaseFabric::exchange_sibling_bytes(
    uint64_t seq, const void* src, void* dst, size_t bytes)
{
    if (!base_ready_.load(std::memory_order_acquire) || check_fault_latched() ||
        world_size_ != 16u || my_rank_ >= world_size_) return false;
    const uint32_t sib = topo_.intra_switch_sibling_rank(my_rank_);
    if (sib >= world_size_ || sib == my_rank_ || topo_.intra_switch_sibling_rank(sib) != my_rank_)
        return false;

    return exchange_peer_bytes(seq, sib, src, dst, bytes);
}

bool K2K8BaseFabric::exchange_peer_bytes(
    uint64_t seq, uint32_t peer_rank, const void* src, void* dst, size_t bytes)
{
    if (!base_ready_.load(std::memory_order_acquire) || check_fault_latched() ||
        world_size_ != 16u || my_rank_ >= world_size_ || peer_rank >= world_size_ ||
        peer_rank == my_rank_ ||
        topo_.entry(peer_rank).island_group != topo_.entry(my_rank_).island_group) return false;
    return exchange_startup_bytes(seq, peer_rank, true, src, dst, bytes);
}

bool K2K8BaseFabric::exchange_direct_bytes(
    uint64_t seq, const void* src, void* dst, size_t bytes)
{
    if (!base_ready_.load(std::memory_order_acquire) || check_fault_latched() ||
        world_size_ != 16u || my_rank_ >= world_size_) return false;
    const uint32_t peer = topo_.cross_island_direct_partner_rank(my_rank_);
    if (peer >= world_size_ || peer == my_rank_ ||
        topo_.cross_island_direct_partner_rank(peer) != my_rank_) return false;
    return exchange_startup_bytes(seq, peer, false, src, dst, bytes);
}

bool K2K8BaseFabric::exchange_startup_bytes(
    uint64_t seq, uint32_t peer_rank, bool via_switch, const void* src, void* dst, size_t bytes)
{
    const auto from = reinterpret_cast<uintptr_t>(src);
    const auto to = reinterpret_cast<uintptr_t>(dst);
    const auto slab = reinterpret_cast<uintptr_t>(slab_base_);
    const auto external = [&](uintptr_t p) {
        return p && bytes <= UINTPTR_MAX - p &&
               (p < slab ? bytes <= slab - p : p - slab >= layout_.total_slab_bytes);
    };
    if (bytes && (!external(from) || !external(to) ||
                  (from != to && std::max(from, to) - std::min(from, to) < bytes))) return false;

    // Both endpoints must agree on the logical exchange and chunk count
    // before either overwrites weights. The transport's sequence is for slot
    // lifetime only and cannot detect a different layer or a shorter tail.
    const size_t capacity = std::min(layout_.tx_per_slot_bytes, layout_.rx_per_peer_bytes);
    const std::array<uint64_t, 4> header{0x5331364550313601ULL, seq, bytes, capacity};
    std::array<uint64_t, 4> peer{};
    if (capacity < sizeof(header) || !flush_expiring_rx_credits(0ULL, true)) return false;
    const auto ack_rail = via_switch ? topo_.select_switch_multi_peer_hca(peer_rank, my_rank_)
                                     : S16HcaRole::kDirectRail0;
    uint32_t slot = 0u;
    const auto exchange = [&](const void* input, void* output, size_t n) {
        const uint64_t wire = next_wire_seq(wire_op_seq_);
        slot = GpuDirectRingControl::slot_index_for_seq(wire);
        if (!wait_for_local_tx_slot(slot)) return false;
        const size_t tx = layout_.tx_slot_offset(slot);
        // Stage before copying the peer's bytes into the same caller buffer.
        // Only the slot remains exposed to delayed local NIC reads.
        std::memcpy(slab_base_ + tx, input, n);
        s16_host_osh_barrier();
        if (!post_one_to_one_striped(slot, wire, peer_rank, via_switch, tx,
                                     layout_.rx_peer_offset(slot, my_rank_), n) ||
            !wait_one_to_one_striped(slot, wire, peer_rank, via_switch, n)) return false;
        std::memcpy(output, slab_base_ + layout_.rx_peer_offset(slot, peer_rank), n);
        return release_rx_slot_credit(slot, peer_rank, ack_rail, wire);
    };
    if (!exchange(header.data(), peer.data(), sizeof(header)) || header != peer) return false;
    for (size_t done = 0u; done < bytes;) {
        const size_t n = std::min(capacity, bytes - done);
        if (!exchange(static_cast<const uint8_t*>(src) + done,
                      static_cast<uint8_t*>(dst) + done, n)) return false;
        done += n;
    }
    // The last ACK also covers all earlier chunks consumed in order.
    return wait_for_tx_slot_credit(slot, peer_rank) && !check_fault_latched();
}

bool K2K8BaseFabric::pair_local_ar2_f32_to_bf16(
    uint64_t seq,
    const float* local_partial_f32,
    bf16_t* out_reduced_bf16,
    size_t num_elems)
{
    (void)seq;
    if (!base_ready_.load(std::memory_order_acquire) || check_fault_latched()) return false;
    // Only siblings exchange flags here. Other peers may still need credits.
    if (!flush_expiring_rx_credits(0ULL, true)) return false;
    if (num_elems == 0u) return true;
    if (!local_partial_f32 || !out_reduced_bf16) return false;

    if (world_size_ == 1u) {
        f32_to_bf16_span(local_partial_f32, out_reduced_bf16, num_elems);
        return true;
    }

    const uint32_t sib = (world_size_ == 16u)
                             ? topo_.intra_switch_sibling_rank(my_rank_)
                             : (my_rank_ ^ 1u);
    if (sib >= world_size_) return false;

    const size_t max_chunk_elems =
        std::min(layout_.tx_per_slot_bytes, layout_.rx_per_peer_bytes) / sizeof(float);
    if (max_chunk_elems == 0u) return false;

    size_t done = 0u;
    while (done < num_elems) {
        const size_t chunk = std::min(max_chunk_elems, num_elems - done);
        const size_t nbytes = chunk * sizeof(float);

        const uint64_t wseq = next_wire_seq(wire_op_seq_);
        const uint32_t slot = GpuDirectRingControl::slot_index_for_seq(wseq);
        if (!wait_for_local_tx_slot(slot)) return false;
        const size_t tx_off = layout_.tx_slot_offset(slot);
        const size_t remote_rx_off = layout_.rx_peer_offset(slot, my_rank_);
        const size_t local_rx_off  = layout_.rx_peer_offset(slot, sib);

        std::memcpy(slab_base_ + tx_off, local_partial_f32 + done, nbytes);
        s16_host_osh_barrier();

        if (!post_one_to_one_striped(slot, wseq, sib, true, tx_off, remote_rx_off, nbytes)) {
            return false;
        }
        if (!wait_one_to_one_striped(slot, wseq, sib, true, nbytes)) {
            return false;
        }

        const float* peer_f32 = reinterpret_cast<const float*>(slab_base_ + local_rx_off);
        const float* local_f32 = reinterpret_cast<const float*>(slab_base_ + tx_off);
        const float* lo = (my_rank_ < sib) ? local_f32 : peer_f32;
        const float* hi = (my_rank_ < sib) ? peer_f32 : local_f32;
        pair_add_f32_to_bf16_span(lo, hi, out_reduced_bf16 + done, chunk);

        const S16HcaRole ack_rail =
            (world_size_ == 16u) ? topo_.select_switch_multi_peer_hca(sib, my_rank_)
                                 : S16HcaRole::kSwitchRail0;
        if (!release_rx_slot_credit(slot, sib, ack_rail, wseq)) {
            return false;
        }
        done += chunk;
    }
    return true;
}

/* ============================================================================
 * 4. `pair_ag16` (2-Hop AllGather: Hop 1 Direct DAC, Hop 2 Switch AG8)
 * ============================================================================ */

bool K2K8BaseFabric::pair_ag16(
    uint64_t seq,
    const void* local_shard,
    size_t shard_bytes,
    void* out_gathered_16x)
{
    (void)seq;
    if (!base_ready_.load(std::memory_order_acquire) || check_fault_latched()) return false;
    if (shard_bytes == 0u) return true;
    if (!local_shard || !out_gathered_16x) return false;

    uint8_t* out_bytes = static_cast<uint8_t*>(out_gathered_16x);
    const uint8_t* in_bytes = static_cast<const uint8_t*>(local_shard);

    if (world_size_ == 1u) {
        if (out_bytes != in_bytes) std::memmove(out_bytes, in_bytes, shard_bytes);
        return true;
    }
    if (world_size_ != 16u) {
        /* Fallback flat gather for non-16 simulated tests */
        const uint64_t wseq = next_wire_seq(wire_op_seq_);
        const uint32_t slot = GpuDirectRingControl::slot_index_for_seq(wseq);
        if (!wait_for_local_tx_slot(slot)) return false;
        const size_t tx_off = layout_.tx_slot_offset(slot);
        if (shard_bytes > layout_.tx_per_slot_bytes || shard_bytes > layout_.rx_per_peer_bytes) {
            return false;
        }
        std::memcpy(slab_base_ + tx_off, in_bytes, shard_bytes);
        uint8_t* local_dst = out_bytes + my_rank_ * shard_bytes;
        if (local_dst != in_bytes) std::memmove(local_dst, in_bytes, shard_bytes);
        s16_host_osh_barrier();
        for (uint32_t p = 0u; p < world_size_; ++p) {
            if (p == my_rank_) continue;
            if (!post_one_to_one_striped(
                    slot, wseq, p, true, tx_off, layout_.rx_peer_offset(slot, my_rank_), shard_bytes)) {
                return false;
            }
        }
        for (uint32_t p = 0u; p < world_size_; ++p) {
            if (p == my_rank_) continue;
            if (!wait_one_to_one_striped(slot, wseq, p, true, shard_bytes)) return false;
            std::memcpy(
                out_bytes + p * shard_bytes,
                slab_base_ + layout_.rx_peer_offset(slot, p),
                shard_bytes);
            if (!release_rx_slot_credit(slot, p, S16HcaRole::kSwitchRail0, wseq)) return false;
        }
        return true;
    }

    return exchange_slices_16<false>(in_bytes, shard_bytes, out_bytes);
}

bool K2K8BaseFabric::alltoall_16(
    uint64_t seq,
    const void* local_16_slices,
    size_t slice_bytes,
    void* out_16_slices)
{
    (void)seq;
    if (!base_ready_.load(std::memory_order_acquire) || check_fault_latched()) return false;
    if (world_size_ != 1u && world_size_ != 16u) return false;
    if (!slice_bytes) return true;
    if (!local_16_slices || !out_16_slices || slice_bytes > SIZE_MAX / world_size_) return false;
    const size_t bytes = world_size_ * slice_bytes;
    const auto from = reinterpret_cast<uintptr_t>(local_16_slices);
    const auto to = reinterpret_cast<uintptr_t>(out_16_slices);
    if (bytes > UINTPTR_MAX - std::max(from, to) ||
        (from != to && std::max(from, to) - std::min(from, to) < bytes)) return false;
    const auto slab = reinterpret_cast<uintptr_t>(slab_base_);
    const auto external = [&](uintptr_t p) {
        return p < slab ? bytes <= slab - p : p - slab >= layout_.total_slab_bytes;
    };
    // Only the post-RS RX window is a public destination in the slab.
    // Each switch peer writes its slices there before the local receive.
    if (!external(from) || (!external(to) &&
        !layout_.can_gather_sp(slice_bytes, to - slab - layout_.sp_gather_offset()))) return false;
    if (world_size_ == 1u) {
        if (from != to) std::memcpy(out_16_slices, local_16_slices, slice_bytes);
        return true;
    }
    return exchange_slices_16<true>(static_cast<const uint8_t*>(local_16_slices),
                                    slice_bytes, static_cast<uint8_t*>(out_16_slices));
}

// Both collectives deliver pairs in (switch peer, direct mate) order.
// All-gather reuses one pair, all-to-all builds a pair per switch position.
template <bool PerDestination>
bool K2K8BaseFabric::exchange_slices_16(
    const uint8_t* in_bytes, size_t shard_bytes, uint8_t* out_bytes)
{
    // All ranks select the same slice of the gather window. Keep both
    // local copies and incoming peer writes inside this microbatch.
    const size_t gather_offset = reinterpret_cast<uintptr_t>(out_bytes) - reinterpret_cast<uintptr_t>(slab_base_);
    const bool registered = gather_offset < layout_.total_slab_bytes;
    if (registered && !layout_.can_gather_sp(shard_bytes, gather_offset - layout_.sp_gather_offset())) return false;
    constexpr size_t destinations = PerDestination ? 8u : 1u;
    const size_t raw_max_pair_chunk = std::min(layout_.tx_per_slot_bytes / (2u * destinations),
                                              layout_.rx_per_peer_bytes / (PerDestination ? 8u : 2u));
    // Above 32 KiB per shard, stripe each pair across both switch rails
    // and group the same XOR partners on both ends of every hardware tile.
    constexpr size_t tile_limit = S16ClusterTopology::kXorPacingThresholdBytes / 16u;
    const bool hw_bulk = rdma_schedule_ && shard_bytes > tile_limit;
    const size_t max_pair_chunk = hw_bulk
        ? std::min(raw_max_pair_chunk, size_t(524288u)) : raw_max_pair_chunk;
    if (max_pair_chunk == 0u) return false;

    const uint32_t dp     = topo_.cross_island_direct_partner_rank(my_rank_);
    const uint8_t group   = topo_.entry(my_rank_).island_group;
    uint8_t* local_dst = out_bytes + static_cast<size_t>(my_rank_) * shard_bytes;

    // Each tile uses one slot, shared by the disjoint DAC and switch peers.
    // The next DAC can advance one sequence during this switch exchange.
    // No switch peer sees a newer flag until we have consumed its old pair.
    static_assert(kGpuDirectRingSlots == 3u);
    struct Tile {
        size_t done, chunk;
        uint64_t seq;
        uint32_t slot;
    } tiles[2]{};
    const auto stage = [&](size_t chunk, const auto& copy) {
        if (chunk >= 32768u) reduction_pool_.run(chunk, copy);
        else copy(0u, chunk);
    };
    const auto post_direct = [&](Tile& tile, size_t done) {
        tile.done = done;
        const size_t chunk = tile.chunk = std::min(max_pair_chunk, shard_bytes - done);
        const uint64_t wseq = tile.seq = next_wire_seq(wire_op_seq_);
        if (!reserve_collective_tx_slot(wseq)) return false;
        const uint32_t slot = tile.slot = GpuDirectRingControl::slot_index_for_seq(wseq);
        const size_t pairs = layout_.tx_slot_offset(slot);
        const size_t remote = layout_.rx_peer_offset(slot, my_rank_);
        // The local self RX stripe has no incoming writer. Use it for
        // the immutable eight-slice DAC packet while staging switch pairs.
        const size_t direct_tx = PerDestination ? remote : pairs;
        if (!PerDestination && shard_bytes <= 512u) {
            stage_tiny_shard(slab_base_ + pairs, local_dst + done, in_bytes + done, chunk);
        } else stage(chunk, [&](size_t begin, size_t end) {
            for (uint8_t pos = 0; pos < destinations; ++pos) {
                const uint32_t dst = PerDestination ? topo_.rank_at(group ^ 1u, pos) : 0u;
                std::memcpy(slab_base_ + direct_tx + pos * chunk + begin,
                            in_bytes + dst * shard_bytes + done + begin, end - begin);
            }
        });
        s16_host_osh_barrier();
        if (!post_one_to_one_striped(slot, wseq, dp, false, direct_tx, remote, destinations * chunk))
            return false;
        // Read every same-island destination before any in-place receive.
        stage(chunk, [&](size_t begin, size_t end) {
            if constexpr (PerDestination) {
                for (uint8_t pos = 0; pos < destinations; ++pos) {
                    const uint32_t dst = topo_.rank_at(group, pos);
                    const auto* src = in_bytes + dst * shard_bytes + done + begin;
                    auto* target = dst == my_rank_ ? local_dst + done + begin
                                                    : slab_base_ + pairs + pos * 2u * chunk + begin;
                    if (target != src) std::memcpy(target, src, end - begin);
                }
            } else if (shard_bytes > 512u && local_dst != in_bytes) {
                std::memcpy(local_dst + done + begin, in_bytes + done + begin, end - begin);
            }
        });
        return true;
    };
    const auto finish_direct = [&](const Tile& tile) {
        const auto& [done, chunk, wseq, slot] = tile;
        if (!wait_one_to_one_striped(slot, wseq, dp, false, destinations * chunk)) return false;
        const auto* direct_rx = slab_base_ + layout_.rx_peer_offset(slot, dp);
        auto* pairs = slab_base_ + layout_.tx_slot_offset(slot);
        auto* partner_dst = out_bytes + dp * shard_bytes + done;
        stage(chunk, [&](size_t begin, size_t end) {
            for (uint8_t pos = 0; pos < destinations; ++pos) {
                const auto* rx = direct_rx + pos * chunk + begin;
                if (!PerDestination && shard_bytes <= 512u) {
                    stage_tiny_shard(pairs + chunk, partner_dst, rx, chunk);
                } else if (PerDestination && pos == topo_.entry(my_rank_).island_pos) {
                    std::memcpy(partner_dst + begin, rx, end - begin);
                } else {
                    std::memcpy(pairs + (2u * pos + 1u) * chunk + begin, rx, end - begin);
                    if constexpr (!PerDestination) std::memcpy(partner_dst + begin, rx, end - begin);
                }
            }
        });
        // The credit release also fences the newly staged pairs.
        return defer_or_release_rx_slot_credit(slot, dp, S16HcaRole::kDirectRail0, wseq);
    };

    uint32_t active = 0u;
    if (!post_direct(tiles[active], 0u) || !finish_direct(tiles[active])) return false;
    for (;;) {
        const auto& [done, chunk, wseq, slot] = tiles[active];
        const bool chunk_bulk = hw_bulk || chunk > tile_limit;
        const size_t pair_bytes = 2u * chunk;
        const size_t pairs = layout_.tx_slot_offset(slot);
        const size_t remote = layout_.rx_peer_offset(slot, my_rank_);
        constexpr auto rail_a = S16HcaRole::kSwitchRail0;
        constexpr auto rail_b = S16HcaRole::kSwitchRail1;
        const auto post_pair = [&](uint32_t peer) {
            const size_t tx = pairs + (PerDestination ? topo_.entry(peer).island_pos * pair_bytes : 0u);
            if (registered) {
                // Two rank-major destination slices, usually non-contiguous.
                // Only the local and direct-partner slices need CPU copies.
                // Each remote GPU has already consumed the previous gather
                // before it contributed to the intervening RS16.
                const auto send = [&](uint32_t src, S16HcaRole rail, size_t offset) {
                    const size_t dst = gather_offset + src * shard_bytes + done;
                    return transport_post_write_with_flag(peer, rail, tx + offset, dst, chunk,
                        peer_rx_flag_slab_offset(slot, my_rank_, rail), wseq, true, nullptr);
                };
                if (!send(my_rank_, rail_a, 0u) || !send(dp, rail_b, chunk)) return false;
                dual_rail_ops_.fetch_add(1ULL, std::memory_order_relaxed);
                note_outbound_peer_flag_post(peer, wseq);
                return true;
            }
            if (chunk_bulk) {
                return post_one_to_one_striped(slot, wseq, peer, true, tx, remote, pair_bytes);
            }
            const S16HcaRole rail = topo_.select_switch_multi_peer_hca(my_rank_, peer);
            if (!transport_post_write_with_flag(
                    peer, rail, tx, remote, pair_bytes, peer_rx_flag_slab_offset(slot, my_rank_, rail),
                    wseq, true, nullptr)) return false;
            note_outbound_peer_flag_post(peer, wseq);
            return true;
        };
        const bool bulk_copy = !registered && rdma_schedule_ && chunk >= 65536u;
        const auto consume_pair = [&](uint32_t peer) {
            const auto rail = topo_.select_switch_multi_peer_hca(peer, my_rank_);
            if (registered) {
                if (!wait_for_peer_rx_flag(slot, peer, rail_a, wseq) ||
                    !wait_for_peer_rx_flag(slot, peer, rail_b, wseq)) return false;
                note_peer_wire_seq(peer, wseq);
                return defer_or_release_rx_slot_credit(slot, peer, rail, wseq);
            }
            if (chunk_bulk) {
                if (!wait_one_to_one_striped(slot, wseq, peer, true, pair_bytes)) return false;
            } else {
                if (!wait_for_peer_rx_flag(slot, peer, rail, wseq)) return false;
                note_peer_wire_seq(peer, wseq);
            }
            if (bulk_copy) return true; // Keep the RX credit until the pool joins.
            const uint8_t* rx = slab_base_ + layout_.rx_peer_offset(slot, peer);
            const uint32_t peer_dp = topo_.cross_island_direct_partner_rank(peer);
            std::memcpy(out_bytes + static_cast<size_t>(peer) * shard_bytes + done, rx, chunk);
            std::memcpy(out_bytes + static_cast<size_t>(peer_dp) * shard_bytes + done, rx + chunk, chunk);
            return defer_or_release_rx_slot_credit(slot, peer, rail, wseq);
        };
        const bool last = done + chunk == shard_bytes;
        const auto progress_direct = [&](bool first_wave, bool last_wave) {
            if (last) return true;
            auto& next = tiles[active ^ 1u];
            if (first_wave && !post_direct(next, done + chunk)) return false;
            return !last_wave || finish_direct(next);
        };
        const uint32_t wave = (PerDestination || hw_bulk) ? switch_wave(pair_bytes) : 1u;
        if (!exchange_k8(topo_, my_rank_, PerDestination || chunk_bulk, xor_7phase_ops_,
                         post_pair, consume_pair, progress_direct, wave)) {
            return false;
        }
        if (bulk_copy) {
            // Keep the seven receive waits on the transport thread. Copy
            // disjoint byte ranges from all 14 shards after the final flag.
            reduction_pool_.run(chunk, [&](size_t begin, size_t end) {
                for (uint32_t phase = 1; phase <= S16ClusterTopology::kK8XorPhases; ++phase) {
                    const auto peer = topo_.k8_xor_phase_peer_rank(my_rank_, phase);
                    const auto mate = topo_.cross_island_direct_partner_rank(peer);
                    const auto* rx = slab_base_ + layout_.rx_peer_offset(slot, peer) + begin;
                    std::memcpy(out_bytes + peer * shard_bytes + done + begin, rx, end - begin);
                    std::memcpy(out_bytes + mate * shard_bytes + done + begin, rx + chunk, end - begin);
                }
            });
            for (uint32_t phase = 1; phase <= S16ClusterTopology::kK8XorPhases; ++phase) {
                const auto peer = topo_.k8_xor_phase_peer_rank(my_rank_, phase);
                const auto rail = topo_.select_switch_multi_peer_hca(peer, my_rank_);
                if (!defer_or_release_rx_slot_credit(slot, peer, rail, wseq)) return false;
            }
        }
        if (last) {
            note_data_plane_collective_sync();
            return true;
        }
        active ^= 1u;
    }
}

/* ============================================================================
 * 5. `rs16_bf16` (2-Hop Reduce-Scatter: S -> S/16, 0-ULP Canonical FP32 -> BF16 RNE)
 * ============================================================================ */

bool K2K8BaseFabric::rs16_bf16(
    uint64_t seq,
    const bf16_t* local_full_in,
    bf16_t* out_local_shard,
    size_t total_elems,
    bool all_registered)
{
    if (!base_ready_.load(std::memory_order_acquire) || check_fault_latched()) return false;
    if (total_elems == 0u) return true;
    if (!local_full_in || !out_local_shard || (total_elems % world_size_) != 0u) {
        return false;
    }

    if (world_size_ == 1u) {
        if (out_local_shard != local_full_in) {
            std::memmove(out_local_shard, local_full_in, total_elems * sizeof(bf16_t));
        }
        return true;
    }
    if (world_size_ != 16u) {
        std::vector<bf16_t> full_reduced(total_elems);
        if (!ar16_bf16(seq, local_full_in, full_reduced.data(), total_elems)) return false;
        const size_t shard = total_elems / world_size_;
        std::memcpy(
            out_local_shard,
            full_reduced.data() + static_cast<size_t>(my_rank_) * shard,
            shard * sizeof(bf16_t));
        return true;
    }

    const size_t shard_elems = total_elems / 16u;
    Rs16Profile timing(profile_fabric_);
    // Projection strips can occupy disjoint subranges of the same registered
    // plane. Use unsigned address differences so unrelated host buffers never
    // participate in pointer subtraction. Stage in-place inputs for DMA safety.
    const auto src = reinterpret_cast<uintptr_t>(local_full_in);
    const auto dst = reinterpret_cast<uintptr_t>(out_local_shard);
    const size_t strip = src - reinterpret_cast<uintptr_t>(slab_base_ + layout_.reduce_tx_offset);
    const bool disjoint = src <= dst ? (dst - src) / sizeof(bf16_t) >= total_elems
                                     : (src - dst) / sizeof(bf16_t) >= shard_elems;
    const bool registered = disjoint && strip < layout_.reduce_plane_bytes &&
        total_elems <= (layout_.reduce_plane_bytes - strip) / sizeof(bf16_t);
    // Local registration alone cannot change the wire sequence. Mixed
    // senders always agree on the old common tile and pacing schedule.
    const bool uniform = all_registered && registered;
    const size_t max_chunk = uniform && rs16_registered_shard_elems_ == 262144u
        ? rs16_registered_limit(layout_, rs16_registered_shard_elems_)
        : rs16_max_shard_elems(layout_);
    if (max_chunk == 0u) return false;

    const uint8_t  my_grp = topo_.entry(my_rank_).island_group;
    const uint8_t  my_pos = topo_.entry(my_rank_).island_pos;
    const uint32_t dp     = topo_.cross_island_direct_partner_rank(my_rank_);
    const uint32_t rA     = topo_.rank_at(0u, my_pos);
    const uint32_t rB     = topo_.rank_at(1u, my_pos);

    // At most three live slots: switch i, direct i and switch i+1.
    // The two tile descriptors only retain pointers into those slots.
    static_assert(kGpuDirectRingSlots == 3u);
    struct Tile {
        size_t done, chunk;
        uint64_t seq;
        std::array<const bf16_t*, 8> chunks_a, chunks_b;
    } tiles[2]{};
    const auto switch_tile = [&](Tile& tile, size_t done, const auto& overlap) {
        tile.done = done;
        const size_t chunk = tile.chunk = std::min(max_chunk, shard_elems - done);
        const size_t two_shard_bf16_bytes = 2u * chunk * sizeof(bf16_t);
        const bool use_xor = two_shard_bf16_bytes > S16ClusterTopology::kXorPacingThresholdBytes / 8u;

        // Bulk phases 1..6 use one ordered QP per peer. Consecutive peers
        // occupy disjoint HCAs. Stripe the unpaired phase 7 and small tiles.
        const auto paired = [&](uint32_t peer) {
            return use_xor && peer != topo_.k8_xor_phase_peer_rank(my_rank_, S16ClusterTopology::kK8XorPhases);
        };
        const uint64_t wseq1 = tile.seq = next_wire_seq(wire_op_seq_);
        if (!reserve_collective_tx_slot(wseq1)) return false;
        timing.mark(timing.credit);
        const uint32_t slot1 = GpuDirectRingControl::slot_index_for_seq(wseq1);
        const size_t tx1 = layout_.tx_slot_offset(slot1);
        const size_t remote = layout_.rx_peer_offset(slot1, my_rank_);
        const size_t bytes = chunk * sizeof(bf16_t);
        const auto source = [&](uint32_t rank) { return rank * shard_elems + done; };
        if (!registered) {
            const auto stage = [&](size_t begin, size_t end) {
                for (uint32_t rank = 0; rank < 16u; ++rank) {
                    if (rank == rA || rank == rB) continue;
                    std::memcpy(slab_base_ + tx1 + rank * bytes + begin * sizeof(bf16_t),
                                local_full_in + source(rank) + begin, (end - begin) * sizeof(bf16_t));
                }
            };
            if (chunk >= 16384u) reduction_pool_.run(chunk, stage);
            else stage(0u, chunk);
            timing.mark(timing.stage);
        }
        s16_host_osh_barrier();
        constexpr auto rail_a = S16HcaRole::kSwitchRail0;
        constexpr auto rail_b = S16HcaRole::kSwitchRail1;
        const auto tx_offset = [&](uint32_t rank) {
            return registered ? layout_.reduce_tx_offset + strip + source(rank) * sizeof(bf16_t)
                              : tx1 + rank * bytes;
        };
        const auto post_pair = [&](uint32_t peer) {
            const uint8_t pos = topo_.entry(peer).island_pos;
            const size_t tx_a = tx_offset(topo_.rank_at(0u, pos));
            const size_t tx_b = tx_offset(topo_.rank_at(1u, pos));
            const auto send = [&](size_t tx, S16HcaRole rail, size_t offset, uint64_t flag) {
                return transport_post_write_with_flag(peer, rail, tx, remote + offset, bytes,
                    peer_rx_flag_slab_offset(slot1, my_rank_, rail), flag, true, nullptr);
            };
            if (paired(peer)) {
                const auto rail = topo_.select_switch_multi_peer_hca(my_rank_, peer);
                if (switch_pair_sge_) {
                    // One two-SGE write publishes both slices with a single
                    // flag. The final switch ACK protects both source spans.
                    if (!transport_post_write_with_flag(peer, rail, tx_a, remote, two_shard_bf16_bytes,
                            peer_rx_flag_slab_offset(slot1, my_rank_, rail), wseq1, true, nullptr,
                            {false, tx_b})) return false;
                } else if (!send(tx_a, rail, 0u, wseq1 - 1u) || !send(tx_b, rail, bytes, wseq1)) {
                    // Ordered fallback. Only the second write can satisfy the wait.
                    return false;
                }
            } else {
                if (!send(tx_a, rail_a, 0u, wseq1) || !send(tx_b, rail_b, bytes, wseq1)) return false;
                dual_rail_ops_.fetch_add(1ULL, std::memory_order_relaxed);
            }
            note_outbound_peer_flag_post(peer, wseq1);
            return true;
        };
        auto& chunks_a = tile.chunks_a;
        auto& chunks_b = tile.chunks_b;
        chunks_a[my_pos] = local_full_in + source(rA);
        chunks_b[my_pos] = local_full_in + source(rB);
        const auto receive_pair = [&](uint32_t peer) {
            if (paired(peer)) {
                const auto rail = topo_.select_switch_multi_peer_hca(peer, my_rank_);
                if (!wait_for_peer_rx_flag(slot1, peer, rail, wseq1)) return false;
            } else if (!wait_for_peer_rx_flag(slot1, peer, rail_a, wseq1) ||
                       !wait_for_peer_rx_flag(slot1, peer, rail_b, wseq1)) return false;
            note_peer_wire_seq(peer, wseq1);
            const uint8_t pos = topo_.entry(peer).island_pos;
            chunks_a[pos] = reinterpret_cast<const bf16_t*>(slab_base_ + layout_.rx_peer_offset(slot1, peer));
            chunks_b[pos] = chunks_a[pos] + chunk;
            if (!use_xor) {
                prefetch_rx_head(chunks_a[pos], chunk);
                prefetch_rx_head(chunks_b[pos], chunk);
            }
            return true;
        };
        const auto ready = [&](uint32_t peer) {
            const auto* flags = ring_ctrl_->slots[slot1].peer_rx_flag[peer];
            return use_xor || (__atomic_load_n(&flags[size_t(rail_a)].seq, __ATOMIC_RELAXED) >= wseq1 &&
                               __atomic_load_n(&flags[size_t(rail_b)].seq, __ATOMIC_RELAXED) >= wseq1);
        };
        const uint32_t wave = uniform && rs16_switch_wave_ ? rs16_switch_wave_ : switch_wave(two_shard_bf16_bytes);
        if (profile_fabric_) ++timing.tiles;
        const auto on_wave = [&](bool first, bool last) {
            if (profile_fabric_) ++timing.waves;
            return overlap(first, last);
        };
        const bool ok = exchange_k8(topo_, my_rank_, use_xor, xor_7phase_ops_, post_pair, receive_pair,
                                    on_wave, wave, ready);
        timing.mark(timing.sw);
        return ok;
    };

    uint32_t active = 0u;
    if (!switch_tile(tiles[active], 0u, [](bool, bool) { return true; })) return false;
    for (;;) {
        const auto& [done, chunk, wseq1, chunks_a, chunks_b] = tiles[active];
        const uint32_t slot1 = GpuDirectRingControl::slot_index_for_seq(wseq1);
        // Hop 2. Produce the partner's subtree directly in TX. Compute our
        // own in the unused self RX stripe while the direct exchange runs.
        const size_t direct_bytes = chunk * sizeof(float);
        const uint64_t wseq2 = next_wire_seq(wire_op_seq_);
        if (!reserve_collective_tx_slot(wseq2)) return false;
        timing.mark(timing.credit);
        const uint32_t slot2 = GpuDirectRingControl::slot_index_for_seq(wseq2);
        const size_t tx2 = layout_.tx_slot_offset(slot2);
        reduction_pool_.run(chunk, [&](size_t begin, size_t end) {
            compute_island_subtrees(my_grp == 0u ? chunks_b : chunks_a,
                                    reinterpret_cast<float*>(slab_base_ + tx2), begin, end);
        }, reduction_pool_.subtree8_min_elems);
        timing.mark(timing.remote);
        s16_host_osh_barrier();
        if (!post_one_to_one_striped(
                slot2, wseq2, dp, false, tx2, layout_.rx_peer_offset(slot2, my_rank_), direct_bytes)) {
            return false;
        }
        timing.mark(timing.post);
        const bool last = done + chunk == shard_elems;
        float* local = reinterpret_cast<float*>(slab_base_ + layout_.rx_peer_offset(slot2, my_rank_));
        // Post the next switch wave before doing CPU work. An incoming
        // switch i+1 flag proves all switch i DMA has completed. Even if a
        // peer still reads its switch i stripes, direct i+1 uses only the
        // disjoint self and DAC stripes in that slot. No switch can wrap
        // onto the same RX stripes until both peers finish this callback.
        const auto progress_direct = [&](bool first_wave, bool last_wave) {
            if (!last) timing.mark(timing.sw);
            if (first_wave) {
                reduction_pool_.run(chunk, [&](size_t begin, size_t end) {
                    compute_island_subtrees(my_grp == 0u ? chunks_a : chunks_b, local, begin, end);
                }, reduction_pool_.subtree8_min_elems);
                timing.mark(timing.local);
                // Hardware credits for intermediate tiles are implicit in
                // the next switch flags. The last tile always needs ACKs
                // from every rank, even if a sender used ring staging.
                if (last || !rdma_schedule_) {
                    for (uint32_t phase = 1u; phase <= S16ClusterTopology::kK8XorPhases; ++phase) {
                        const auto peer = topo_.k8_xor_phase_peer_rank(my_rank_, phase);
                        const auto rail = topo_.select_switch_multi_peer_hca(peer, my_rank_);
                        if (!release_rx_slot_credit(slot1, peer, rail, wseq1)) return false;
                    }
                    timing.mark(timing.credit);
                }
            }
            if (!last_wave) return true;
            if (!wait_one_to_one_striped(slot2, wseq2, dp, false, direct_bytes)) return false;
            timing.mark(timing.wait);
            const auto* other = reinterpret_cast<const float*>(slab_base_ + layout_.rx_peer_offset(slot2, dp));
            const float* a = my_grp == 0u ? local : other;
            const float* b = my_grp == 0u ? other : local;
            reduction_pool_.run(chunk, [&](size_t begin, size_t end) {
                combine_canonical_island_subtrees(a, b, out_local_shard + done, begin, end);
            }, reduction_pool_.final2_min_elems);
            timing.mark(timing.combine);
            const bool ok = defer_or_release_rx_slot_credit(slot2, dp, S16HcaRole::kDirectRail0, wseq2);
            timing.mark(timing.credit);
            return ok;
        };
        if (last) {
            if (!progress_direct(true, true) || (registered && !wait_for_local_tx_slot(slot1))) return false;
            note_data_plane_collective_sync();
            if (profile_fabric_) {
                timing.mark(timing.credit);
                rs16_waves_.fetch_add(timing.waves, std::memory_order_relaxed);
                timing.report(my_rank_, seq, shard_elems, max_chunk, registered);
            }
            return true;
        }
        active ^= 1u;
        if (!switch_tile(tiles[active], done + chunk, progress_direct)) return false;
    }
}

/* ============================================================================
 * 6. Adaptive 2-Hop / 3-Hop Canonical Balanced-Tree AllReduce
 * ============================================================================ */

namespace {

struct Ar16Hop {
    uint64_t seq;
    uint32_t slot;

    explicit Ar16Hop(uint64_t wire_seq) noexcept
        : seq(wire_seq), slot(GpuDirectRingControl::slot_index_for_seq(wire_seq)) {}
};

} // namespace

// The three input/output combinations share one wire schedule. In particular,
// mixed AR uses FP32 for sizing, reduction and the direct link. Only the final
// sums are narrowed, before the all-gather.
template <typename In, typename Out>
bool K2K8BaseFabric::allreduce_16(const In* input, Out* output, size_t n) {
    const uint32_t dp = topo_.cross_island_direct_partner_rank(my_rank_);
    const uint8_t group = topo_.entry(my_rank_).island_group;
    const uint8_t pos = topo_.entry(my_rank_).island_pos;
    constexpr uint32_t phases = S16ClusterTopology::kK8XorPhases;
    const auto peer_at = [&](uint32_t phase) { return topo_.k8_xor_phase_peer_rank(my_rank_, phase); };
    // Even and odd XOR partners use separate HCAs on both switch hops.
    // Phase seven has no partner, so it can occupy both rails alone.
    const auto stripe = [&](uint32_t peer, bool bulk) {
        return peer == dp || (bulk && peer == peer_at(phases));
    };

    const auto post = [&](Ar16Hop hop, uint32_t peer, size_t tx, size_t bytes, bool bulk,
                          size_t remote_override = 0u, RoceWriteOptions options = {}) {
        const size_t remote = remote_override ? remote_override : layout_.rx_peer_offset(hop.slot, my_rank_);
        if (stripe(peer, bulk)) {
            return post_one_to_one_striped(hop.slot, hop.seq, peer, peer != dp, tx, remote, bytes,
                                           options.track_completion);
        }
        const auto rail = topo_.select_switch_multi_peer_hca(my_rank_, peer);
        if (!transport_post_write_with_flag(peer, rail, tx, remote, bytes,
                peer_rx_flag_slab_offset(hop.slot, my_rank_, rail), hop.seq, true, nullptr, options)) return false;
        note_outbound_peer_flag_post(peer, hop.seq);
        return true;
    };
    const auto wait = [&](Ar16Hop hop, uint32_t peer, size_t bytes, bool bulk) {
        if (stripe(peer, bulk)) {
            return wait_one_to_one_striped(hop.slot, hop.seq, peer, peer != dp, bytes);
        }
        const auto rail = topo_.select_switch_multi_peer_hca(peer, my_rank_);
        if (!wait_for_peer_rx_flag(hop.slot, peer, rail, hop.seq)) return false;
        note_peer_wire_seq(peer, hop.seq);
        return true;
    };
    const auto switch_ready = [&](Ar16Hop hop, uint32_t peer) {
        const auto rail = topo_.select_switch_multi_peer_hca(peer, my_rank_);
        const auto& flag = ring_ctrl_->slots[hop.slot].peer_rx_flag[peer][size_t(rail)];
        return __atomic_load_n(&flag.seq, __ATOMIC_RELAXED) >= hop.seq;
    };
    const auto release = [&](Ar16Hop hop, uint32_t peer) {
        const auto rail = peer == dp ? S16HcaRole::kDirectRail0
                                     : topo_.select_switch_multi_peer_hca(peer, my_rank_);
        return defer_or_release_rx_slot_credit(hop.slot, peer, rail, hop.seq);
    };

    constexpr size_t wave_bytes = S16ClusterTopology::kXorPacingThresholdBytes;
    const bool registered_input = std::is_same_v<In, bf16_t> &&
        n <= layout_.reduce_plane_bytes / sizeof(In) &&
        reinterpret_cast<const uint8_t*>(input) == slab_base_ + layout_.reduce_tx_offset;
    if (n <= ar16_two_hop_max_bytes_ / sizeof(In)) {
        // DIRECT_AR2 -> SWITCH_FULL_AR8. The direct partner and the seven
        // switch peers have separate RX stripes, flags and credits. A single
        // slot therefore protects all eight readers of this immutable pair.
        const size_t bytes = n * sizeof(In);
        const Ar16Hop hop(next_wire_seq(wire_op_seq_));
        if (!reserve_collective_tx_slot(hop.seq)) return false;
        const bool gather = registered_input && switch_pair_sge_;
        const size_t tx = gather ? layout_.reduce_tx_offset : layout_.tx_slot_offset(hop.slot);
        const size_t direct_tx = registered_input ? layout_.reduce_tx_offset : tx;
        if (!registered_input) std::memcpy(slab_base_ + tx, input, bytes);
        s16_host_osh_barrier();
        if (!post(hop, dp, direct_tx, bytes, false, 0u, {registered_input, 0u})) return false;
        // Single-SGE fallback stages only the switch pair during the DAC exchange.
        if (registered_input && !gather) std::memcpy(slab_base_ + tx, input, bytes);
        if (!wait(hop, dp, bytes, false)) return false;
        const size_t partner = layout_.rx_peer_offset(hop.slot, dp);
        if (!gather) {
            std::memcpy(slab_base_ + tx + bytes, slab_base_ + partner, bytes);
            if (!release(hop, dp)) return false;
        }

        std::array<const In*, 16> ordered{};
        auto* local = ordered.data() + group * 8u;
        auto* other = ordered.data() + (group ^ 1u) * 8u;
        local[pos] = reinterpret_cast<const In*>(slab_base_ + tx);
        other[pos] = gather ? reinterpret_cast<const In*>(slab_base_ + partner) : local[pos] + n;
        const RoceWriteOptions pair{gather, gather ? partner : 0u};
        // XOR phase parity selects the same rail at both ends. Splitting
        // 1..4 and 5..7 limits the larger pairs to two peers per rail.
        const uint32_t phases_per_wave = rdma_schedule_ && bytes > 65536u ? 4u : phases;
        for (uint32_t first = 1u; first <= phases; first += phases_per_wave) {
            const uint32_t last = std::min(first + phases_per_wave - 1u, phases);
            for (uint32_t phase = first; phase <= last; ++phase) {
                if (!post(hop, peer_at(phase), tx, 2u * bytes, false, 0u, pair)) return false;
            }
            const auto receive = [&](uint32_t peer) {
                if (!wait(hop, peer, 2u * bytes, false)) return false;
                const auto* rx = reinterpret_cast<const In*>(slab_base_ + layout_.rx_peer_offset(hop.slot, peer));
                prefetch_rx_head(rx, n);
                prefetch_rx_head(rx + n, n);
                const auto peer_pos = topo_.entry(peer).island_pos;
                local[peer_pos] = rx;
                other[peer_pos] = rx + n;
                return true;
            };
            if (!consume_k8(topo_, my_rank_, first, last + 1u, receive,
                            [&](uint32_t peer) { return switch_ready(hop, peer); })) return false;
        }
        // Inbound flags only certify the opposite direction. Retire every
        // outgoing read before reusing reduce_tx or releasing the partner RX
        // stripe. Overlap send completion with reduction for disjoint output.
        const bool in_place = static_cast<const void*>(input) == static_cast<const void*>(output);
        if (registered_input && in_place && !transport_finish_tracked_writes()) return false;
        reduction_pool_.run(n, [&](size_t begin, size_t end) {
            reduce_16ranks_canonical(ordered, output, begin, end);
        }, reduction_pool_.full_min_elems);
        if (registered_input) {
            if (!in_place && !transport_finish_tracked_writes()) return false;
            if (gather && !release(hop, dp)) return false;
        }
        for (uint32_t phase = 1u; phase <= phases; ++phase) {
            if (!release(hop, peer_at(phase))) return false;
        }
        return true;
    }

    // When all ranks bind the dedicated GPU planes, every AG receipt
    // proves that peer has finished reading our corresponding RS input.
    // Conversely its next AG cannot start until we submit our next RS.
    // This excludes both a late TX read and an early RX overwrite, even
    // for multiple chunks. Keep flags, credits and AG source slots intact.
    const bool registered = registered_input && std::is_same_v<Out, bf16_t> &&
        reinterpret_cast<uint8_t*>(output) == slab_base_ + layout_.reduce_rx_offset;

    // SWITCH_RS8 -> DIRECT_AR2 -> SWITCH_AG8. All outgoing shards must
    // coexist in one TX slot, and each direct message has one FP32 plane.
    static_assert(kGpuDirectRingSlots >= 3u);
    const size_t direct_capacity = std::min(layout_.tx_per_slot_bytes, layout_.rx_per_peer_bytes);
    size_t max_pass = std::min(layout_.tx_per_slot_bytes / sizeof(In),
                               8u * (direct_capacity / sizeof(float)));
    // Limit the largest single-rail phase to 512 KiB.
    constexpr size_t hw_tile_max = 4194304u / sizeof(In);
    if (rdma_schedule_) max_pass = std::min(max_pass, hw_tile_max);
    if (max_pass == 0u) return false;
    for (size_t base = 0u; base < n; ) {
        const size_t count = std::min(n - base, max_pass);
        const bool pass_bulk = count * sizeof(In) > wave_bytes;
        // Use the maximum shard on every rank, including uneven tails.
        const size_t max_shard = ((count + 7u) / 8u) * std::max(sizeof(In), sizeof(Out));
        const uint32_t wave = switch_wave(max_shard);
        const bool parallel_copy = !registered && count * sizeof(In) >= 524288u;
        const In* src = input + base;
        Out* dst = output + base;
        size_t off = 0u, len = 0u;
        partition_8way_chunk(count, pos, off, len);

        // RS8. Stage the two runs around our own slice before the first
        // post. Each worker copies only its intersection with those runs.
        const Ar16Hop rs(next_wire_seq(wire_op_seq_));
        if (!reserve_collective_tx_slot(rs.seq)) return false;
        const size_t rs_tx = registered ? layout_.reduce_tx_offset + base * sizeof(In) :
                                          layout_.tx_slot_offset(rs.slot);
        const auto stage = [&](size_t begin, size_t end) {
            const size_t head_end = std::min(end, off);
            const size_t tail_begin = std::max(begin, off + len);
            if (begin < head_end) {
                std::memcpy(slab_base_ + rs_tx + begin * sizeof(In), src + begin,
                            (head_end - begin) * sizeof(In));
            }
            if (tail_begin < end) {
                std::memcpy(slab_base_ + rs_tx + tail_begin * sizeof(In), src + tail_begin,
                            (end - tail_begin) * sizeof(In));
            }
        };
        if (!registered) {
            if (parallel_copy) reduction_pool_.run(count, stage);
            else stage(0u, count);
        }
        s16_host_osh_barrier();
        const auto post_slice = [&](uint32_t peer) {
            size_t p_off = 0u, p_len = 0u;
            partition_8way_chunk(count, topo_.entry(peer).island_pos, p_off, p_len);
            const size_t tx = rs_tx + p_off * sizeof(In);
            // Even an empty tail exchanges flags with its XOR peer.
            return post(rs, peer, tx, p_len * sizeof(In), pass_bulk);
        };
        std::array<const In*, 8> chunks{};
        chunks[pos] = src + off;
        const auto receive_slice = [&](uint32_t peer) {
            if (!wait(rs, peer, len * sizeof(In), pass_bulk)) return false;
            const auto* rx = reinterpret_cast<const In*>(slab_base_ + layout_.rx_peer_offset(rs.slot, peer));
            if (!pass_bulk) prefetch_rx_head(rx, len);
            chunks[topo_.entry(peer).island_pos] = rx;
            return true;
        };
        if (!exchange_k8(topo_, my_rank_, pass_bulk, xor_7phase_ops_, post_slice, receive_slice,
                         [](bool, bool) { return true; }, wave,
                         [&](uint32_t peer) { return pass_bulk || switch_ready(rs, peer); })) {
            return false;
        }

        const Ar16Hop direct(next_wire_seq(wire_op_seq_));
        if (!reserve_collective_tx_slot(direct.seq)) return false;
        const size_t direct_tx = layout_.tx_slot_offset(direct.slot);
        const size_t direct_bytes = len * sizeof(float);
        float* local = reinterpret_cast<float*>(slab_base_ + direct_tx);
        reduction_pool_.run(len, [&](size_t begin, size_t end) {
            compute_island_subtrees(chunks, local, begin, end);
        }, reduction_pool_.subtree8_min_elems);
        s16_host_osh_barrier();
        if (!post(direct, dp, direct_tx, direct_bytes, false)) return false;
        // The barrier above completes every RS read. On hardware, AG posts
        // to exactly the same seven peers, in a different slot. Each peer
        // observes our newer AG flag before it can reuse the RS slot. Avoid
        // queuing seven ACKs that would expire at the AG reservation.
        if (!rdma_schedule_) {
            for (uint32_t phase = 1u; phase <= phases; ++phase) {
                if (!release(rs, peer_at(phase))) return false;
            }
        }

        // Reserve the third independent slot during the direct exchange.
        const Ar16Hop ag(next_wire_seq(wire_op_seq_));
        if (!reserve_collective_tx_slot(ag.seq)) return false;
        const size_t ag_tx = layout_.tx_slot_offset(ag.slot);
        if (!wait(direct, dp, direct_bytes, false)) return false;
        const float* other = reinterpret_cast<const float*>(slab_base_ + layout_.rx_peer_offset(direct.slot, dp));
        if (!pass_bulk) prefetch_rx_head(other, len);
        const float* a = group == 0u ? local : other;
        const float* b = group == 0u ? other : local;
        Out* shard = reinterpret_cast<Out*>(slab_base_ + ag_tx);
        reduction_pool_.run(len, [&](size_t begin, size_t end) {
            combine_canonical_island_subtrees(a, b, shard, begin, end);
        }, reduction_pool_.final2_min_elems);
        // The direct credit release publishes the staged AG shard once.
        if (!release(direct, dp)) return false;

        // AG8. The TX shard stays immutable across all seven phases.
        const auto post_shard = [&](uint32_t peer) {
            const size_t remote = registered ? layout_.reduce_rx_offset + (base + off) * sizeof(Out) : 0u;
            return post(ag, peer, ag_tx, len * sizeof(Out), pass_bulk, remote);
        };
        std::array<const Out*, 8> shards{};
        shards[pos] = shard;
        const auto consume_shard = [&](uint32_t peer) {
            size_t p_off = 0u, p_len = 0u;
            const uint8_t peer_pos = topo_.entry(peer).island_pos;
            partition_8way_chunk(count, peer_pos, p_off, p_len);
            if (!wait(ag, peer, p_len * sizeof(Out), pass_bulk)) return false;
            if (registered) return release(ag, peer);
            const auto* rx = reinterpret_cast<const Out*>(slab_base_ + layout_.rx_peer_offset(ag.slot, peer));
            if (parallel_copy) {
                shards[peer_pos] = rx;
                return true;
            }
            if (p_len) std::memcpy(dst + p_off, rx, p_len * sizeof(Out));
            return release(ag, peer);
        };
        const auto copy_local = [&](bool first, bool) {
            // All input reads are complete, including for in-place compaction.
            if (first && !parallel_copy && len) std::memcpy(dst + off, shard, len * sizeof(Out));
            return true;
        };
        if (!exchange_k8(topo_, my_rank_, pass_bulk, xor_7phase_ops_, post_shard, consume_shard, copy_local, wave)) {
            return false;
        }
        if (parallel_copy) {
            // The eight shards can have unequal lengths. Split the output
            // by element and retain every RX credit until all copies join.
            reduction_pool_.run(count, [&](size_t begin, size_t end) {
                for (uint32_t p = 0u; p < shards.size(); ++p) {
                    size_t p_off = 0u, p_len = 0u;
                    partition_8way_chunk(count, p, p_off, p_len);
                    const size_t lo = std::max(begin, p_off);
                    const size_t hi = std::min(end, p_off + p_len);
                    if (lo < hi) {
                        std::memcpy(dst + lo, shards[p] + (lo - p_off), (hi - lo) * sizeof(Out));
                    }
                }
            });
            for (uint32_t phase = 1u; phase <= phases; ++phase) {
                if (!release(ag, peer_at(phase))) return false;
            }
        }
        base += count;
    }
    return true;
}

bool K2K8BaseFabric::ar16_f32(
    uint64_t seq,
    const float* local_partial,
    float* out_reduced,
    size_t num_elems)
{
    (void)seq;
    return ar16_f32_impl(local_partial, out_reduced, num_elems);
}

bool K2K8BaseFabric::ar16_f32_to_bf16(
    uint64_t seq,
    const float* local_partial,
    bf16_t* out_reduced,
    size_t num_elems)
{
    (void)seq;
    return ar16_f32_impl(local_partial, out_reduced, num_elems);
}

template <typename Out>
bool K2K8BaseFabric::ar16_f32_impl(
    const float* local_partial,
    Out* out_reduced,
    size_t num_elems)
{
    static_assert(std::is_same_v<Out, float> || std::is_same_v<Out, bf16_t>);
    if (!base_ready_.load(std::memory_order_acquire) || check_fault_latched()) return false;
    if (num_elems == 0u) return true;
    if (!local_partial || !out_reduced) return false;

    if (world_size_ == 1u) {
        if constexpr (std::is_same_v<Out, float>) {
            if (out_reduced != local_partial) {
                std::memcpy(out_reduced, local_partial, num_elems * sizeof(float));
            }
        } else {
            f32_to_bf16_span(local_partial, out_reduced, num_elems);
        }
        return true;
    }
    if (world_size_ != 16u) {
        /* Canonical balanced tree fallback for W < 16 simulated tests */
        const size_t nbytes = num_elems * sizeof(float);
        if (nbytes > layout_.tx_per_slot_bytes || nbytes > layout_.rx_per_peer_bytes) return false;
        const uint64_t wseq = next_wire_seq(wire_op_seq_);
        const uint32_t slot = GpuDirectRingControl::slot_index_for_seq(wseq);
        if (!wait_for_local_tx_slot(slot)) return false;
        const size_t tx_off = layout_.tx_slot_offset(slot);
        std::memcpy(slab_base_ + tx_off, local_partial, nbytes);
        s16_host_osh_barrier();
        for (uint32_t p = 0u; p < world_size_; ++p) {
            if (p == my_rank_) continue;
            if (!post_one_to_one_striped(
                    slot, wseq, p, true, tx_off, layout_.rx_peer_offset(slot, my_rank_), nbytes)) {
                return false;
            }
        }
        std::array<const float*, kMaxFabricPeers> ptrs{};
        ptrs[my_rank_] = reinterpret_cast<const float*>(slab_base_ + tx_off);
        for (uint32_t p = 0u; p < world_size_; ++p) {
            if (p == my_rank_) continue;
            if (!wait_one_to_one_striped(slot, wseq, p, true, nbytes)) return false;
            ptrs[p] = reinterpret_cast<const float*>(slab_base_ + layout_.rx_peer_offset(slot, p));
        }
        size_t i = 0u;
#if defined(__ARM_NEON) || defined(__aarch64__)
        if (world_size_ == 8u) {
            for (; i + 8u <= num_elems; i += 8u) {
                neon_store_8(out_reduced + i, neon_canonical_tree_sum_f32x4_8(ptrs.data(), i));
            }
        }
#endif
        float vals[kMaxFabricPeers]{};
        for (; i < num_elems; ++i) {
            for (uint32_t p = 0u; p < world_size_; ++p) vals[p] = ptrs[p][i];
            out_reduced[i] = final_round<Out>(canonical_tree_sum_f32_n(vals, world_size_));
        }
        for (uint32_t p = 0u; p < world_size_; ++p) {
            if (p == my_rank_) continue;
            if (!release_rx_slot_credit(slot, p, S16HcaRole::kSwitchRail0, wseq)) return false;
        }
        return true;
    }

    if (!allreduce_16(local_partial, out_reduced, num_elems)) return false;
    note_data_plane_collective_sync();
    return true;
}

bool K2K8BaseFabric::ar16_bf16(
    uint64_t seq,
    const bf16_t* local_partial,
    bf16_t* out_reduced,
    size_t num_elems)
{
    (void)seq;
    if (!base_ready_.load(std::memory_order_acquire) || check_fault_latched()) return false;
    if (num_elems == 0u) return true;
    if (!local_partial || !out_reduced) return false;

    if (world_size_ == 1u) {
        if (out_reduced != local_partial) {
            std::memcpy(out_reduced, local_partial, num_elems * sizeof(bf16_t));
        }
        return true;
    }
    if (world_size_ != 16u) {
        std::vector<float> in_f32(num_elems);
        bf16_to_f32_span(local_partial, in_f32.data(), num_elems);
        return ar16_f32_to_bf16(seq, in_f32.data(), out_reduced, num_elems);
    }

    if (!allreduce_16(local_partial, out_reduced, num_elems)) return false;
    note_data_plane_collective_sync();
    return true;
}

/* ============================================================================
 * 7. 2-Hop Hierarchical `EP=16` Sparse MXFP8 Dispatch & Canonical FP32 Combine
 * ============================================================================ */

bool K2K8BaseFabric::ep16_dispatch_mxfp8(
    uint64_t seq,
    const Ep16DispatchTokenHeader* send_headers,
    const uint8_t* send_mxfp8_payloads,
    size_t num_send_routes,
    size_t bytes_per_route,
    Ep16DispatchTokenHeader* out_recv_headers,
    uint8_t* out_recv_mxfp8_payloads,
    size_t max_recv_routes,
    size_t& out_num_recv_routes)
{
    (void)seq;
    out_num_recv_routes = 0u;
    if (!base_ready_.load(std::memory_order_acquire) || check_fault_latched()) return false;
    if (!flush_expiring_rx_credits(0ULL, true)) return false;
    if (num_send_routes > 0u &&
        (!send_headers || (bytes_per_route > 0u && !send_mxfp8_payloads))) {
        return false;
    }

    if (world_size_ == 1u) {
        if (num_send_routes > max_recv_routes) return false;
        if (num_send_routes > 0u) {
            if (!out_recv_headers || (bytes_per_route > 0u && !out_recv_mxfp8_payloads)) {
                return false;
            }
            std::memcpy(
                out_recv_headers,
                send_headers,
                num_send_routes * sizeof(Ep16DispatchTokenHeader));
            if (bytes_per_route > 0u) {
                std::memcpy(
                    out_recv_mxfp8_payloads,
                    send_mxfp8_payloads,
                    num_send_routes * bytes_per_route);
            }
        }
        out_num_recv_routes = num_send_routes;
        return true;
    }

    /* Resolve `experts_per_rank` (`num_experts / world_size`):
     *   - Explicit `set_ep_num_experts(cfg.num_experts)` takes priority.
     *   - Otherwise auto-detects `micro_16rank` (64-D MXFP8 = 66B -> 16 experts),
     *     `mini_golden` (256-D MXFP8 = 264B -> 32 experts), or `kimi_k31_pro` (896 experts). */
    uint32_t num_experts = ep_num_experts_.load(std::memory_order_acquire);
    if (num_experts == 0u) {
        if (bytes_per_route == 66u || bytes_per_route == 64u) {
            num_experts = 16u;
        } else if (bytes_per_route == 264u || bytes_per_route == 256u) {
            num_experts = 32u;
        } else {
            num_experts = S16_K31_NUM_EXPERTS; /* 896 */
        }
    }
    if (num_experts < world_size_ || (num_experts % world_size_) != 0u) {
        return false;
    }
    const uint32_t experts_per_rank = num_experts / world_size_;
    const size_t route_stride = sizeof(Ep16DispatchTokenHeader) + bytes_per_route;

    struct PackedDispatchRoute {
        Ep16DispatchTokenHeader hdr{};
        std::vector<uint8_t>    payload;
    };

    auto wait_variable_one_to_one = [&](uint32_t slot,
                                        uint64_t wseq,
                                        uint32_t src_rank,
                                        bool is_switch,
                                        std::vector<PackedDispatchRoute>& out_list) -> bool {
        const S16HcaRole r0 = is_switch ? S16HcaRole::kSwitchRail0 : S16HcaRole::kDirectRail0;
        const S16HcaRole r1 = is_switch ? S16HcaRole::kSwitchRail1 : S16HcaRole::kDirectRail1;
        if (!wait_for_peer_rx_flag(slot, src_rank, r0, wseq)) return false;

        const uint8_t* rx_ptr = slab_base_ + layout_.rx_peer_offset(slot, src_rank);
        SparsePacketWireHdr phdr{};
        std::memcpy(&phdr, rx_ptr, sizeof(phdr));
        if (phdr.total_wire_bytes > layout_.rx_per_peer_bytes) return false;
        if (phdr.total_wire_bytes > S16ClusterTopology::kSingleRailThresholdBytes) {
            if (!wait_for_peer_rx_flag(slot, src_rank, r1, wseq)) return false;
        }
        const uint8_t* cur = rx_ptr + sizeof(SparsePacketWireHdr);
        for (uint32_t i = 0u; i < phdr.num_routes; ++i) {
            PackedDispatchRoute item{};
            std::memcpy(&item.hdr, cur, sizeof(Ep16DispatchTokenHeader));
            cur += sizeof(Ep16DispatchTokenHeader);
            if (bytes_per_route > 0u) {
                item.payload.assign(cur, cur + bytes_per_route);
                cur += bytes_per_route;
            }
            out_list.push_back(std::move(item));
        }
        return release_rx_slot_credit(slot, src_rank, r0, wseq);
    };

    if (world_size_ != 16u) return false;

    const uint8_t  my_grp = topo_.entry(my_rank_).island_group;
    const uint8_t  my_pos = topo_.entry(my_rank_).island_pos;
    const uint32_t dp     = topo_.cross_island_direct_partner_rank(my_rank_);

    std::vector<PackedDispatchRoute> same_island_routes;
    std::vector<PackedDispatchRoute> cross_island_routes;

    for (size_t i = 0u; i < num_send_routes; ++i) {
        const Ep16DispatchTokenHeader& h = send_headers[i];
        const uint32_t dst_rank = static_cast<uint32_t>(h.dst_expert_id) / experts_per_rank;
        if (dst_rank >= 16u) return false;

        PackedDispatchRoute item{};
        item.hdr = h;
        if (bytes_per_route > 0u) {
            const uint8_t* p = send_mxfp8_payloads + i * bytes_per_route;
            item.payload.assign(p, p + bytes_per_route);
        }
        if (topo_.entry(dst_rank).island_group == my_grp) {
            same_island_routes.push_back(std::move(item));
        } else {
            cross_island_routes.push_back(std::move(item));
        }
    }

    /* Hop 1: Cross-Island 1:1 Direct DAC exchange of opposite-island routes */
    const size_t hop1_bytes =
        sizeof(SparsePacketWireHdr) + cross_island_routes.size() * route_stride;
    if (hop1_bytes > layout_.tx_per_slot_bytes || hop1_bytes > layout_.rx_per_peer_bytes) {
        return false;
    }
    const uint64_t wseq1 = next_wire_seq(wire_op_seq_);
    const uint32_t slot1 = GpuDirectRingControl::slot_index_for_seq(wseq1);
    if (!wait_for_local_tx_slot(slot1)) return false;
    const size_t tx1_off = layout_.tx_slot_offset(slot1);
    {
        SparsePacketWireHdr phdr{};
        phdr.num_routes         = static_cast<uint32_t>(cross_island_routes.size());
        phdr.total_wire_bytes   = static_cast<uint32_t>(hop1_bytes);
        phdr.route_stride_bytes = static_cast<uint32_t>(route_stride);
        std::memcpy(slab_base_ + tx1_off, &phdr, sizeof(phdr));
        uint8_t* dst = slab_base_ + tx1_off + sizeof(phdr);
        for (const auto& r : cross_island_routes) {
            std::memcpy(dst, &r.hdr, sizeof(r.hdr));
            dst += sizeof(r.hdr);
            if (bytes_per_route > 0u) {
                std::memcpy(dst, r.payload.data(), bytes_per_route);
                dst += bytes_per_route;
            }
        }
    }
    s16_host_osh_barrier();

    if (!post_one_to_one_striped(
            slot1, wseq1, dp, false, tx1_off, layout_.rx_peer_offset(slot1, my_rank_), hop1_bytes)) {
        return false;
    }
    if (!wait_variable_one_to_one(slot1, wseq1, dp, false, same_island_routes)) {
        return false;
    }

    /* Bucket all `my_grp`-destined routes by `dst_pos in 0..7` for Hop 2 Switch Scatter */
    std::array<std::vector<PackedDispatchRoute>, 8> switch_buckets;
    for (auto& r : same_island_routes) {
        const uint32_t dst_rank = static_cast<uint32_t>(r.hdr.dst_expert_id) / experts_per_rank;
        const uint8_t dst_pos   = topo_.entry(dst_rank).island_pos;
        switch_buckets[dst_pos].push_back(std::move(r));
    }

    std::vector<PackedDispatchRoute> final_received = std::move(switch_buckets[my_pos]);

    /* Hop 2: 7-Phase K_8 XOR Intra-Switch Scatter (supports variable dual-rail per peer cleanly!) */
    for (uint32_t phase = 1u; phase <= S16ClusterTopology::kK8XorPhases; ++phase) {
        const uint32_t peer     = topo_.k8_xor_phase_peer_rank(my_rank_, phase);
        const uint8_t  peer_pos = topo_.entry(peer).island_pos;
        const auto&    bucket   = switch_buckets[peer_pos];

        const size_t pkt_bytes = sizeof(SparsePacketWireHdr) + bucket.size() * route_stride;
        if (pkt_bytes > layout_.tx_per_slot_bytes || pkt_bytes > layout_.rx_per_peer_bytes) {
            return false;
        }
        const uint64_t wseq_p = next_wire_seq(wire_op_seq_);
        const uint32_t slot_p = GpuDirectRingControl::slot_index_for_seq(wseq_p);
        if (!wait_for_local_tx_slot(slot_p)) return false;
        const size_t tx_p_off = layout_.tx_slot_offset(slot_p);

        SparsePacketWireHdr phdr{};
        phdr.num_routes         = static_cast<uint32_t>(bucket.size());
        phdr.total_wire_bytes   = static_cast<uint32_t>(pkt_bytes);
        phdr.route_stride_bytes = static_cast<uint32_t>(route_stride);
        std::memcpy(slab_base_ + tx_p_off, &phdr, sizeof(phdr));
        uint8_t* dst = slab_base_ + tx_p_off + sizeof(phdr);
        for (const auto& r : bucket) {
            std::memcpy(dst, &r.hdr, sizeof(r.hdr));
            dst += sizeof(r.hdr);
            if (bytes_per_route > 0u) {
                std::memcpy(dst, r.payload.data(), bytes_per_route);
                dst += bytes_per_route;
            }
        }
        s16_host_osh_barrier();

        if (!post_one_to_one_striped(
                slot_p,
                wseq_p,
                peer,
                true,
                tx_p_off,
                layout_.rx_peer_offset(slot_p, my_rank_),
                pkt_bytes)) {
            return false;
        }
        if (!wait_variable_one_to_one(slot_p, wseq_p, peer, true, final_received)) {
            return false;
        }
    }

    /* Deterministic canonical ordering on expert receiver:
     * `(dst_expert_id, src_rank, src_token_idx, topk_slot)` */
    std::sort(
        final_received.begin(),
        final_received.end(),
        [](const PackedDispatchRoute& a, const PackedDispatchRoute& b) noexcept {
            if (a.hdr.dst_expert_id != b.hdr.dst_expert_id)
                return a.hdr.dst_expert_id < b.hdr.dst_expert_id;
            if (a.hdr.src_rank != b.hdr.src_rank)
                return a.hdr.src_rank < b.hdr.src_rank;
            if (a.hdr.src_token_idx != b.hdr.src_token_idx)
                return a.hdr.src_token_idx < b.hdr.src_token_idx;
            return a.hdr.topk_slot < b.hdr.topk_slot;
        });

    if (final_received.size() > max_recv_routes) {
        return false;
    }
    if (!final_received.empty()) {
        if (!out_recv_headers || (bytes_per_route > 0u && !out_recv_mxfp8_payloads)) {
            return false;
        }
        for (size_t i = 0u; i < final_received.size(); ++i) {
            out_recv_headers[i] = final_received[i].hdr;
            if (bytes_per_route > 0u) {
                std::memcpy(
                    out_recv_mxfp8_payloads + i * bytes_per_route,
                    final_received[i].payload.data(),
                    bytes_per_route);
            }
        }
    }
    out_num_recv_routes = final_received.size();
    if (num_send_routes) note_data_plane_collective_sync();
    return true;
}

bool K2K8BaseFabric::ep16_combine_latent_f32(
    uint64_t seq,
    const Ep16CombineTokenHeader* send_headers,
    const bf16_t* send_expert_outs_bf16,
    size_t num_send_routes,
    uint32_t latent_dim,
    float* out_local_tokens_f32,
    size_t num_local_tokens)
{
#if defined(__clang__)
#pragma clang fp contract(off)
#endif
    (void)seq;
    if (!base_ready_.load(std::memory_order_acquire) || check_fault_latched()) return false;
    if (!flush_expiring_rx_credits(0ULL, true)) return false;
    if (num_local_tokens > 0u && latent_dim > 0u) {
        if (!out_local_tokens_f32) return false;
        std::fill(
            out_local_tokens_f32,
            out_local_tokens_f32 + num_local_tokens * static_cast<size_t>(latent_dim),
            0.0f);
    }
    if (num_send_routes > 0u &&
        (!send_headers || (latent_dim > 0u && !send_expert_outs_bf16))) {
        return false;
    }

    struct PackedCombineRoute {
        Ep16CombineTokenHeader hdr{};
        std::vector<bf16_t>    vec;
    };

    auto accumulate_canonical_f32 = [&](std::vector<PackedCombineRoute>& arrived) -> bool {
        /* Group by `dst_token_idx`, sort ascending by `(src_expert_id, topk_slot)`,
         * and accumulate in FP32 BEFORE `routed_expert_norm`! */
        std::sort(
            arrived.begin(),
            arrived.end(),
            [](const PackedCombineRoute& a, const PackedCombineRoute& b) noexcept {
                if (a.hdr.dst_token_idx != b.hdr.dst_token_idx)
                    return a.hdr.dst_token_idx < b.hdr.dst_token_idx;
                if (a.hdr.src_expert_id != b.hdr.src_expert_id)
                    return a.hdr.src_expert_id < b.hdr.src_expert_id;
                return a.hdr.topk_slot < b.hdr.topk_slot;
            });

        for (const auto& r : arrived) {
            if (r.hdr.dst_rank != my_rank_ || r.hdr.dst_token_idx >= num_local_tokens) {
                return false;
            }
            if (latent_dim == 0u) continue;
            float* dst_row =
                out_local_tokens_f32 + static_cast<size_t>(r.hdr.dst_token_idx) * latent_dim;
            const float w = r.hdr.router_weight;
            for (uint32_t d = 0u; d < latent_dim; ++d) {
                dst_row[d] = dst_row[d] + (w * r.vec[d].to_float());
            }
        }
        return true;
    };

    if (world_size_ == 1u) {
        std::vector<PackedCombineRoute> local_routes;
        local_routes.reserve(num_send_routes);
        for (size_t i = 0u; i < num_send_routes; ++i) {
            PackedCombineRoute r{};
            r.hdr = send_headers[i];
            if (latent_dim > 0u) {
                const bf16_t* p = send_expert_outs_bf16 + i * static_cast<size_t>(latent_dim);
                r.vec.assign(p, p + latent_dim);
            }
            local_routes.push_back(std::move(r));
        }
        return accumulate_canonical_f32(local_routes);
    }

    if (world_size_ != 16u) return false;

    const size_t vec_bytes    = static_cast<size_t>(latent_dim) * sizeof(bf16_t);
    const size_t route_stride = sizeof(Ep16CombineTokenHeader) + vec_bytes;

    auto wait_variable_combine = [&](uint32_t slot,
                                     uint64_t wseq,
                                     uint32_t src_rank,
                                     bool is_switch,
                                     std::vector<PackedCombineRoute>& out_list) -> bool {
        const S16HcaRole r0 = is_switch ? S16HcaRole::kSwitchRail0 : S16HcaRole::kDirectRail0;
        const S16HcaRole r1 = is_switch ? S16HcaRole::kSwitchRail1 : S16HcaRole::kDirectRail1;
        if (!wait_for_peer_rx_flag(slot, src_rank, r0, wseq)) return false;

        const uint8_t* rx_ptr = slab_base_ + layout_.rx_peer_offset(slot, src_rank);
        SparsePacketWireHdr phdr{};
        std::memcpy(&phdr, rx_ptr, sizeof(phdr));
        if (phdr.total_wire_bytes > layout_.rx_per_peer_bytes) return false;
        if (phdr.total_wire_bytes > S16ClusterTopology::kSingleRailThresholdBytes) {
            if (!wait_for_peer_rx_flag(slot, src_rank, r1, wseq)) return false;
        }
        const uint8_t* cur = rx_ptr + sizeof(SparsePacketWireHdr);
        for (uint32_t i = 0u; i < phdr.num_routes; ++i) {
            PackedCombineRoute item{};
            std::memcpy(&item.hdr, cur, sizeof(Ep16CombineTokenHeader));
            cur += sizeof(Ep16CombineTokenHeader);
            if (latent_dim > 0u) {
                item.vec.resize(latent_dim);
                std::memcpy(item.vec.data(), cur, vec_bytes);
                cur += vec_bytes;
            }
            out_list.push_back(std::move(item));
        }
        return release_rx_slot_credit(slot, src_rank, r0, wseq);
    };

    const uint8_t  my_pos = topo_.entry(my_rank_).island_pos;
    const uint32_t dp     = topo_.cross_island_direct_partner_rank(my_rank_);

    /* Reverse 2-Hop Hierarchical Routing:
     *   Hop 1 (Intra-Switch): Route every combine vector to `dst_pos = entry(dst_rank).island_pos`
     *                         on `my_grp` switch.
     *   Hop 2 (Cross-Island Direct DAC): Relay vectors with `entry(dst_rank).island_group != my_grp`
     *                         across the 1:1 Direct DAC cable `(my_grp, my_pos) -> (1 - my_grp, my_pos)`. */
    std::array<std::vector<PackedCombineRoute>, 8> switch_buckets;
    for (size_t i = 0u; i < num_send_routes; ++i) {
        const Ep16CombineTokenHeader& h = send_headers[i];
        if (h.dst_rank >= 16u) return false;
        const uint8_t dst_pos = topo_.entry(h.dst_rank).island_pos;

        PackedCombineRoute item{};
        item.hdr = h;
        if (latent_dim > 0u) {
            const bf16_t* p = send_expert_outs_bf16 + i * static_cast<size_t>(latent_dim);
            item.vec.assign(p, p + latent_dim);
        }
        switch_buckets[dst_pos].push_back(std::move(item));
    }

    std::vector<PackedCombineRoute> gathered_at_my_pos = std::move(switch_buckets[my_pos]);

    /* Hop 1: 7-Phase K_8 XOR Intra-Switch Gather to `dst_pos` */
    for (uint32_t phase = 1u; phase <= S16ClusterTopology::kK8XorPhases; ++phase) {
        const uint32_t peer     = topo_.k8_xor_phase_peer_rank(my_rank_, phase);
        const uint8_t  peer_pos = topo_.entry(peer).island_pos;
        const auto&    bucket   = switch_buckets[peer_pos];

        const size_t pkt_bytes = sizeof(SparsePacketWireHdr) + bucket.size() * route_stride;
        if (pkt_bytes > layout_.tx_per_slot_bytes || pkt_bytes > layout_.rx_per_peer_bytes) {
            return false;
        }
        const uint64_t wseq_p = next_wire_seq(wire_op_seq_);
        const uint32_t slot_p = GpuDirectRingControl::slot_index_for_seq(wseq_p);
        if (!wait_for_local_tx_slot(slot_p)) return false;
        const size_t tx_p_off = layout_.tx_slot_offset(slot_p);

        SparsePacketWireHdr phdr{};
        phdr.num_routes         = static_cast<uint32_t>(bucket.size());
        phdr.total_wire_bytes   = static_cast<uint32_t>(pkt_bytes);
        phdr.route_stride_bytes = static_cast<uint32_t>(route_stride);
        std::memcpy(slab_base_ + tx_p_off, &phdr, sizeof(phdr));
        uint8_t* dst = slab_base_ + tx_p_off + sizeof(phdr);
        for (const auto& r : bucket) {
            std::memcpy(dst, &r.hdr, sizeof(r.hdr));
            dst += sizeof(r.hdr);
            if (latent_dim > 0u) {
                std::memcpy(dst, r.vec.data(), vec_bytes);
                dst += vec_bytes;
            }
        }
        s16_host_osh_barrier();

        if (!post_one_to_one_striped(
                slot_p,
                wseq_p,
                peer,
                true,
                tx_p_off,
                layout_.rx_peer_offset(slot_p, my_rank_),
                pkt_bytes)) {
            return false;
        }
        if (!wait_variable_combine(slot_p, wseq_p, peer, true, gathered_at_my_pos)) {
            return false;
        }
    }

    /* Split `gathered_at_my_pos` into local arrivals (`dst_rank == my_rank_`) vs
     * cross-island returns (`dst_rank == dp`) */
    std::vector<PackedCombineRoute> local_arrivals;
    std::vector<PackedCombineRoute> to_direct_partner;
    for (auto& r : gathered_at_my_pos) {
        if (r.hdr.dst_rank == my_rank_) {
            local_arrivals.push_back(std::move(r));
        } else {
            to_direct_partner.push_back(std::move(r));
        }
    }

    /* Hop 2: Cross-Island 1:1 Direct DAC return */
    const size_t hop2_bytes =
        sizeof(SparsePacketWireHdr) + to_direct_partner.size() * route_stride;
    if (hop2_bytes > layout_.tx_per_slot_bytes || hop2_bytes > layout_.rx_per_peer_bytes) {
        return false;
    }
    const uint64_t wseq2 = next_wire_seq(wire_op_seq_);
    const uint32_t slot2 = GpuDirectRingControl::slot_index_for_seq(wseq2);
    if (!wait_for_local_tx_slot(slot2)) return false;
    const size_t tx2_off = layout_.tx_slot_offset(slot2);
    {
        SparsePacketWireHdr phdr{};
        phdr.num_routes         = static_cast<uint32_t>(to_direct_partner.size());
        phdr.total_wire_bytes   = static_cast<uint32_t>(hop2_bytes);
        phdr.route_stride_bytes = static_cast<uint32_t>(route_stride);
        std::memcpy(slab_base_ + tx2_off, &phdr, sizeof(phdr));
        uint8_t* dst = slab_base_ + tx2_off + sizeof(phdr);
        for (const auto& r : to_direct_partner) {
            std::memcpy(dst, &r.hdr, sizeof(r.hdr));
            dst += sizeof(r.hdr);
            if (latent_dim > 0u) {
                std::memcpy(dst, r.vec.data(), vec_bytes);
                dst += vec_bytes;
            }
        }
    }
    s16_host_osh_barrier();

    if (!post_one_to_one_striped(
            slot2, wseq2, dp, false, tx2_off, layout_.rx_peer_offset(slot2, my_rank_), hop2_bytes)) {
        return false;
    }
    if (!wait_variable_combine(slot2, wseq2, dp, false, local_arrivals)) {
        return false;
    }

    if (!accumulate_canonical_f32(local_arrivals)) return false;
    if (num_send_routes) note_data_plane_collective_sync();
    return true;
}

/* ============================================================================
 * 8. 1-Hop Intra-Switch 8-Way `OwnerCache` Gather & Scatter (0 Cross-Island Bytes!)
 *
 * Slot Ordering Convention:
 *   `out_owner_joined_8x` and `owner_out_8x` index the 8 intra-switch slices by
 *   `island_pos in 0..7` (`slice p` <-> `topo.rank_at(island_group, p)`).
 * ============================================================================ */

bool K2K8BaseFabric::publish_owner_cache_tx(uint64_t wseq, size_t chunk_idx) noexcept {
    // Scatter stages in the third slot before retiring the oldest of two sends.
    if (chunk_idx >= kOwnerCacheScatterWindow) {
        const uint32_t oldest = GpuDirectRingControl::slot_index_for_seq(wseq - kOwnerCacheScatterWindow);
        if (!wait_for_local_tx_slot(oldest)) return false;
    }
    s16_host_osh_barrier();
    return true;
}

bool K2K8BaseFabric::owner_cache_gather_queries(
    uint64_t seq,
    uint32_t mla_ordinal,
    const void* local_q_slice,
    size_t slice_bytes,
    void* out_owner_joined_8x)
{
    (void)seq;
    if (!base_ready_.load(std::memory_order_acquire) || check_fault_latched()) return false;
    if (!flush_expiring_rx_credits(0ULL, true)) return false;
    if (slice_bytes == 0u) return true;
    if (!local_q_slice) return false;

    if (world_size_ == 1u) {
        if (!out_owner_joined_8x) return false;
        if (out_owner_joined_8x != local_q_slice) std::memmove(out_owner_joined_8x, local_q_slice, slice_bytes);
        return true;
    }
    if (world_size_ != 16u) return false;

    const bool is_owner      = topo_.is_mla_owner(my_rank_, mla_ordinal);
    const uint32_t owner_rnk = topo_.owner_cache_rank_for_caller(my_rank_, mla_ordinal);
    const uint8_t my_grp     = topo_.entry(my_rank_).island_group;
    const uint8_t my_pos     = topo_.entry(my_rank_).island_pos;

    if (is_owner && !out_owner_joined_8x) return false;

    const uint8_t* src_bytes = static_cast<const uint8_t*>(local_q_slice);
    uint8_t* owner_dst = static_cast<uint8_t*>(out_owner_joined_8x);

    if (is_owner) {
        uint8_t* local_dst = owner_dst + static_cast<size_t>(my_pos) * slice_bytes;
        if (local_dst != src_bytes) std::memmove(local_dst, src_bytes, slice_bytes);
    }

    // Seven senders each stripe one 64 KiB chunk for 224 KiB per owner rail.
    // Keep short slices on a single QP.
    constexpr size_t chunk_limit = 65536u;
    const size_t max_chunk =
        std::min({chunk_limit, layout_.tx_per_slot_bytes, layout_.rx_per_peer_bytes});
    if (max_chunk == 0u) return false;

    for (size_t c = 0u, done = 0u; done < slice_bytes; ++c) {
        const size_t chunk = std::min(max_chunk, slice_bytes - done);
        const bool striped = chunk > chunk_limit / 2u;
        const uint64_t wseq = next_wire_seq(wire_op_seq_);
        const uint32_t slot = GpuDirectRingControl::slot_index_for_seq(wseq);

        if (!is_owner) {
            if (!wait_for_local_tx_slot(slot)) return false;
            const size_t tx_off = layout_.tx_slot_offset(slot);
            std::memcpy(slab_base_ + tx_off, src_bytes + done, chunk);
            // Overlap the staging copy with the previous send, then wait for its credit.
            if (c >= kOwnerCacheGatherWindow &&
                !wait_for_local_tx_slot(GpuDirectRingControl::slot_index_for_seq(wseq - kOwnerCacheGatherWindow))) {
                return false;
            }
            s16_host_osh_barrier();

            const size_t remote = layout_.rx_peer_offset(slot, my_rank_);
            if (striped) {
                if (!post_one_to_one_striped(slot, wseq, owner_rnk, true, tx_off, remote, chunk)) return false;
            } else {
                const auto rail = owner_cache_data_rail(topo_.select_switch_multi_peer_hca(my_rank_, owner_rnk), c);
                if (!transport_post_write_with_flag(
                        owner_rnk, rail, tx_off, remote, chunk,
                        peer_rx_flag_slab_offset(slot, my_rank_, rail), wseq, true, nullptr)) return false;
                note_outbound_peer_flag_post(owner_rnk, wseq);
            }
        } else {
            for (uint8_t step = 1u; step < 8u; ++step) {
                const uint8_t src_pos = (my_pos + step) & 7u;
                const uint32_t peer = topo_.rank_at(my_grp, src_pos);
                const auto ack_rail = topo_.select_switch_multi_peer_hca(peer, my_rank_);
                if (striped) {
                    if (!wait_one_to_one_striped(slot, wseq, peer, true, chunk)) return false;
                } else {
                    if (!wait_for_peer_rx_flag(slot, peer, owner_cache_data_rail(ack_rail, c), wseq)) return false;
                    note_peer_wire_seq(peer, wseq);
                }
                std::memcpy(
                    owner_dst + static_cast<size_t>(src_pos) * slice_bytes + done,
                    slab_base_ + layout_.rx_peer_offset(slot, peer),
                    chunk);
                if (!release_rx_slot_credit(slot, peer, ack_rail, wseq)) {
                    return false;
                }
            }
        }
        done += chunk;
    }
    return true;
}

// Pipelined SWITCH_BCAST8. One predecessor and one successor per island
// position. Relay from a TX slot, never from an RX slot returned to a peer.
// Each link carries the compact packet once, including its byte count.
bool K2K8BaseFabric::owner_cache_broadcast(
    uint64_t seq, uint32_t mla_ordinal, void* packet, size_t capacity)
{
    (void)seq;
    if (!base_ready_.load(std::memory_order_acquire) || check_fault_latched() ||
        !packet || capacity < sizeof(uint32_t) || capacity > UINT32_MAX ||
        (world_size_ != 16u && world_size_ != 1u)) return false;
    auto* data = static_cast<uint8_t*>(packet);
    uint32_t bytes = 0u;
    if (world_size_ == 1u) {
        std::memcpy(&bytes, data, sizeof(bytes));
        return bytes >= sizeof(bytes) && bytes <= capacity;
    }
    if (!flush_expiring_rx_credits(0ULL, true)) return false;
    const auto& me = topo_.entry(my_rank_);
    const uint32_t prev = topo_.rank_at(me.island_group, (me.island_pos + 7u) & 7u);
    const uint32_t next = topo_.rank_at(me.island_group, (me.island_pos + 1u) & 7u);
    const uint32_t owner = topo_.owner_cache_rank_for_caller(my_rank_, mla_ordinal);
    const auto ack = topo_.select_switch_multi_peer_hca(prev, my_rank_);
    const size_t tile = std::min({layout_.tx_per_slot_bytes, layout_.rx_per_peer_bytes, size_t{262144}});
    if (tile < sizeof(bytes)) return false;

    // Reserve equal sequence ranges even if DSA selects different numbers
    // of distinct rows on the two islands. Only used slots have readers.
    size_t done = 0;
    for (size_t off = 0; off < capacity; off += off ? tile : sizeof(bytes)) {
        const uint64_t wire = next_wire_seq(wire_op_seq_);
        if (off && done >= bytes) continue;
        const size_t chunk = off ? std::min(tile, bytes - done) : sizeof(bytes);
        const auto slot = GpuDirectRingControl::slot_index_for_seq(wire);
        const auto tx = layout_.tx_slot_offset(slot);
        if (next != owner && !wait_for_local_tx_slot(slot)) return false;
        if (my_rank_ != owner) {
            if (!wait_one_to_one_striped(slot, wire, prev, true, chunk)) return false;
            const auto* rx = slab_base_ + layout_.rx_peer_offset(slot, prev);
            if (next != owner) std::memcpy(slab_base_ + tx, rx, chunk);
            std::memcpy(data + done, rx, chunk);
            if (!release_rx_slot_credit(slot, prev, ack, wire)) return false;
        } else {
            std::memcpy(slab_base_ + tx, data + done, chunk);
            s16_host_osh_barrier();
        }
        if (next != owner && !post_one_to_one_striped(
                slot, wire, next, true, tx, layout_.rx_peer_offset(slot, my_rank_), chunk)) return false;
        if (!off) {
            std::memcpy(&bytes, data, sizeof(bytes));
            if (bytes < sizeof(bytes) || bytes > capacity) return false;
        }
        done += chunk;
    }
    return true;
}

bool K2K8BaseFabric::owner_cache_scatter_outputs(
    uint64_t seq,
    uint32_t mla_ordinal,
    const void* owner_out_8x,
    size_t slice_bytes,
    void* out_local_o_slice)
{
    (void)seq;
    if (!base_ready_.load(std::memory_order_acquire) || check_fault_latched()) return false;
    if (!flush_expiring_rx_credits(0ULL, true)) return false;
    if (slice_bytes == 0u) return true;
    if (!out_local_o_slice) return false;

    if (world_size_ == 1u) {
        if (!owner_out_8x) return false;
        if (out_local_o_slice != owner_out_8x) std::memmove(out_local_o_slice, owner_out_8x, slice_bytes);
        return true;
    }
    if (world_size_ != 16u) return false;

    const bool is_owner      = topo_.is_mla_owner(my_rank_, mla_ordinal);
    const uint32_t owner_rnk = topo_.owner_cache_rank_for_caller(my_rank_, mla_ordinal);
    const uint8_t my_grp     = topo_.entry(my_rank_).island_group;
    const uint8_t my_pos     = topo_.entry(my_rank_).island_pos;

    if (is_owner && !owner_out_8x) return false;

    const uint8_t* owner_src = static_cast<const uint8_t*>(owner_out_8x);
    uint8_t* local_dst = static_cast<uint8_t*>(out_local_o_slice);

    // One sender per destination. Stripe large hardware chunks so a full
    // 256 KiB transfer puts 128 KiB on each rail. Keep small sends on one QP.
    const bool hw_rdma = transport_is_hardware_rdma();
    const size_t chunk_limit = hw_rdma ? 262144u : 65536u;
    const size_t max_chunk =
        std::min({chunk_limit, layout_.tx_per_slot_bytes / 8u, layout_.rx_per_peer_bytes});
    if (max_chunk == 0u) return false;

    for (size_t c = 0u, done = 0u; done < slice_bytes; ++c) {
        const size_t chunk = std::min(max_chunk, slice_bytes - done);
        const bool striped = hw_rdma && chunk > 65536u;
        const uint64_t wseq = next_wire_seq(wire_op_seq_);
        const uint32_t slot = GpuDirectRingControl::slot_index_for_seq(wseq);

        if (is_owner) {
            if (!wait_for_local_tx_slot(slot)) return false;
            const size_t tx_base = layout_.tx_slot_offset(slot);
            uint8_t* stage = slab_base_ + tx_base;
            // A single slice fits the common verify shapes. Avoid waking
            // four sleeping reduction workers on each owner for that copy.
            if (chunk == slice_bytes) {
                const size_t head = my_pos * chunk;
                const size_t tail = (7u - my_pos) * chunk;
                if (head) std::memcpy(stage, owner_src, head);
                if (tail) std::memcpy(stage + head + chunk, owner_src + head + chunk, tail);
            } else {
                reduction_pool_.run(chunk, [&](size_t begin, size_t end) {
                    for (uint8_t step = 1u; step < 8u; ++step) {
                        const uint8_t dst_pos = (my_pos + step) & 7u;
                        std::memcpy(stage + dst_pos * chunk + begin,
                                    owner_src + dst_pos * slice_bytes + done + begin, end - begin);
                    }
                });
            }
            if (!publish_owner_cache_tx(wseq, c)) return false;

            for (uint8_t step = 1u; step < 8u; ++step) {
                const uint8_t dst_pos = (my_pos + step) & 7u;
                const uint32_t peer = topo_.rank_at(my_grp, dst_pos);
                const size_t tx = tx_base + static_cast<size_t>(dst_pos) * chunk;
                const size_t remote = layout_.rx_peer_offset(slot, my_rank_);
                if (striped) {
                    if (!post_one_to_one_striped(slot, wseq, peer, true, tx, remote, chunk)) return false;
                    continue;
                }
                const auto rail = owner_cache_data_rail(topo_.select_switch_multi_peer_hca(my_rank_, peer), c);
                if (!transport_post_write_with_flag(
                        peer,
                        rail,
                        tx,
                        remote,
                        chunk,
                        peer_rx_flag_slab_offset(slot, my_rank_, rail),
                        wseq,
                        true,
                        nullptr)) {
                    return false;
                }
                note_outbound_peer_flag_post(peer, wseq);
            }
        } else {
            const auto ack_rail = topo_.select_switch_multi_peer_hca(owner_rnk, my_rank_);
            if (striped) {
                if (!wait_one_to_one_striped(slot, wseq, owner_rnk, true, chunk)) return false;
            } else {
                if (!wait_for_peer_rx_flag(slot, owner_rnk, owner_cache_data_rail(ack_rail, c), wseq)) return false;
                note_peer_wire_seq(owner_rnk, wseq);
            }
            std::memcpy(
                local_dst + done,
                slab_base_ + layout_.rx_peer_offset(slot, owner_rnk),
                chunk);
            if (!release_rx_slot_credit(slot, owner_rnk, ack_rail, wseq)) {
                return false;
            }
        }
        done += chunk;
    }
    // The owner's destination may alias another slice. Stage all sends first.
    if (is_owner) {
        const uint8_t* own = owner_src + static_cast<size_t>(my_pos) * slice_bytes;
        if (local_dst != own) std::memmove(local_dst, own, slice_bytes);
    }
    return true;
}

} // namespace s16
