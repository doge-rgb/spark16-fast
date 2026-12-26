/* ============================================================================
 * src/rdma/collectives_k2k8.cpp
 *
 * Complete 16-Node K_2 □ K_8 Hierarchical Collective & 1-Sided RDMA Control
 * Ring Engine (`K2K8BaseFabric`).
 *
 * Collectives & Invariants Implemented:
 *   1. 2-Hop 100%-Wired RDMA Control Ring (`bcast_ctrl_cmd` / `poll_ctrl_cmd`):
 *      `R0 -> Island-A` (7 switch peers) + `R0 -> R3 -> Island-B` (1 direct hop
 *      + 7 switch peers), `"S16M"` BlueFlame inline (`<= 256..288 B`), `"S16B"`
 *      multi-frame prefill bursts (`<= 8` frames), 48-credit window resetting
 *      free on every data-plane collective (`note_collective_sync()`) plus
 *      child credit ACKs when >48 control commands fire back-to-back.
 *   2. `pair_local_ar2_f32_to_bf16`: 1-hop intra-switch `pos ^ 1` sibling
 *      exchange (`0` cross-island bytes, `<=16 KiB` 1-rail vs `>16 KiB` 50/50).
 *   3. `pair_ag16`: 2-hop AllGather (`Hop 1` Direct DAC BlueFlame inline
 *      `<= 256..288 B`, `Hop 2` intra-switch `AG8`).
 *   4. `rs16_bf16`: 2-hop Reduce-Scatter (`Hop 1` intra-switch `RS8` -> `Hop 2`
 *      Direct DAC 3-subtree combine -> 0-ULP `canonical_tree_sum_f32_16` -> BF16 RNE).
 *   5. `ar16_bf16` & `ar16_f32`:
 *      - `<= 64 KiB`: 2-hop `DIRECT_AR2 -> SWITCH_FULL_AR8`.
 *      - `> 64 KiB`:  3-hop `SWITCH_RS8 -> DIRECT_AR2 -> SWITCH_AG8`.
 *      - `> 512 KiB`: 7-phase K_8 XOR conflict-free 1-factorization schedule
 *                     (`peer = k8_xor_phase_peer_rank(my_rank, phase)`).
 *      - 100% 0-ULP bit-identical to `canonical_tree_sum_f32_16` across ALL modes!
 *   6. `ep16_dispatch_mxfp8` & `ep16_combine_latent_f32`: 2-hop hierarchical
 *      routing across Direct DAC + Switch, reducing latent outputs in canonical
 *      ascending `(src_expert_id, topk_slot)` FP32 order BEFORE `routed_expert_norm`.
 *   7. `owner_cache_gather_queries` & `owner_cache_scatter_outputs`: 1-hop
 *      intra-switch gather/scatter to `island_pos == mla_ordinal % 8` with
 *      strictly ZERO cross-island bytes!
 * ============================================================================ */

#include "s16_roce_td_verbs.hpp"

#include <algorithm>
#include <array>
#include <cstddef>
#include <cstdint>
#include <cstdio>
#include <cstring>
#include <mutex>
#include <string>
#include <type_traits>
#include <utility>
#include <vector>

#if defined(__aarch64__)
#include <arm_neon.h>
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

#if defined(__aarch64__)

inline void neon_bf16x8_to_f32x4x2(
    const bf16_t* src,
    float32x4_t& out_lo,
    float32x4_t& out_hi) noexcept
{
    const uint16x8_t raw = vld1q_u16(reinterpret_cast<const uint16_t*>(src));
    out_lo = vreinterpretq_f32_u32(vshll_n_u16(vget_low_u16(raw), 16));
    out_hi = vreinterpretq_f32_u32(vshll_high_n_u16(raw, 16));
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

inline float32x4_t neon_canonical_tree_sum_f32x4_16(const float32x4_t v[16]) noexcept {
    const float32x4_t p01   = vaddq_f32(v[0],  v[1]);
    const float32x4_t p23   = vaddq_f32(v[2],  v[3]);
    const float32x4_t p45   = vaddq_f32(v[4],  v[5]);
    const float32x4_t p67   = vaddq_f32(v[6],  v[7]);
    const float32x4_t p89   = vaddq_f32(v[8],  v[9]);
    const float32x4_t p1011 = vaddq_f32(v[10], v[11]);
    const float32x4_t p1213 = vaddq_f32(v[12], v[13]);
    const float32x4_t p1415 = vaddq_f32(v[14], v[15]);
    const float32x4_t q03   = vaddq_f32(p01,   p23);
    const float32x4_t q47   = vaddq_f32(p45,   p67);
    const float32x4_t q811  = vaddq_f32(p89,   p1011);
    const float32x4_t q1215 = vaddq_f32(p1213, p1415);
    return vaddq_f32(vaddq_f32(q03, q47), vaddq_f32(q811, q1215));
}

#endif /* __aarch64__ */

inline void bf16_to_f32_span(const bf16_t* src, float* dst, size_t n) noexcept {
    size_t i = 0u;
#if defined(__aarch64__)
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
#if defined(__aarch64__)
    for (; i + 8u <= n; i += 8u) {
        const float32x4_t s0 = vaddq_f32(vld1q_f32(lo + i),      vld1q_f32(hi + i));
        const float32x4_t s1 = vaddq_f32(vld1q_f32(lo + i + 4u), vld1q_f32(hi + i + 4u));
        const uint16x8_t packed =
            vcombine_u16(neon_f32x4_to_bf16x4_rne(s0), neon_f32x4_to_bf16x4_rne(s1));
        vst1q_u16(reinterpret_cast<uint16_t*>(dst + i), packed);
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

template <typename Out>
inline void reduce_16ranks_f32_canonical(
    const std::array<const float*, 16>& by_rank,
    Out* out_reduced,
    size_t n) noexcept
{
#if defined(__clang__)
#pragma clang fp contract(off)
#endif
    size_t i = 0u;
#if defined(__aarch64__)
    for (; i + 4u <= n; i += 4u) {
        float32x4_t v[16];
        for (uint32_t r = 0u; r < 16u; ++r) {
            v[r] = vld1q_f32(by_rank[r] + i);
        }
        const auto sum = neon_canonical_tree_sum_f32x4_16(v);
        if constexpr (std::is_same_v<Out, bf16_t>) {
            vst1_u16(reinterpret_cast<uint16_t*>(out_reduced + i), neon_f32x4_to_bf16x4_rne(sum));
        } else {
            vst1q_f32(out_reduced + i, sum);
        }
    }
#endif
    for (; i < n; ++i) {
        float vals[16];
        for (uint32_t r = 0u; r < 16u; ++r) vals[r] = by_rank[r][i];
        out_reduced[i] = final_round<Out>(canonical_tree_sum_f32_16(vals));
    }
}

inline void reduce_16ranks_bf16_canonical(
    const std::array<const bf16_t*, 16>& by_rank,
    bf16_t* out_reduced,
    size_t n) noexcept
{
#if defined(__clang__)
#pragma clang fp contract(off)
#endif
    size_t i = 0u;
#if defined(__aarch64__)
    for (; i + 8u <= n; i += 8u) {
        float32x4_t v_lo[16];
        float32x4_t v_hi[16];
        for (uint32_t r = 0u; r < 16u; ++r) {
            neon_bf16x8_to_f32x4x2(by_rank[r] + i, v_lo[r], v_hi[r]);
        }
        const float32x4_t sum_lo = neon_canonical_tree_sum_f32x4_16(v_lo);
        const float32x4_t sum_hi = neon_canonical_tree_sum_f32x4_16(v_hi);
        const uint16x8_t packed =
            vcombine_u16(neon_f32x4_to_bf16x4_rne(sum_lo), neon_f32x4_to_bf16x4_rne(sum_hi));
        vst1q_u16(reinterpret_cast<uint16_t*>(out_reduced + i), packed);
    }
#endif
    for (; i < n; ++i) {
        float vals[16];
        for (uint32_t r = 0u; r < 16u; ++r) vals[r] = by_rank[r][i].to_float();
        out_reduced[i] = bf16_t::from_float(canonical_tree_sum_f32_16(vals));
    }
}

/* Canonical balanced Island-A (`group=0`) and Island-B (`group=1`) 3-subtree helpers:
 *   Island A holds {R0,R1} -> p01, {R10,R11} -> p1011, {R12,R13,R14,R15} -> q1215.
 *   Island B holds {R2,R3} -> p23, {R8,R9}   -> p89,   {R4,R5,R6,R7}     -> q47.
 * Combining `((p01 + p23) + q47) + ((p89 + p1011) + q1215)` is 0-ULP identical to
 * `canonical_tree_sum_f32_16(vals_by_rank)` for EVERY IEEE-754 float input! */
inline void compute_island_a_canonical_subtrees(
    const float* r0,
    const float* r1,
    const float* r10,
    const float* r11,
    const float* r12,
    const float* r13,
    const float* r14,
    const float* r15,
    float* out_p01,
    float* out_p1011,
    float* out_q1215,
    size_t n) noexcept
{
#if defined(__clang__)
#pragma clang fp contract(off)
#endif
    size_t i = 0u;
#if defined(__aarch64__)
    for (; i + 4u <= n; i += 4u) {
        vst1q_f32(out_p01   + i, vaddq_f32(vld1q_f32(r0  + i), vld1q_f32(r1  + i)));
        vst1q_f32(out_p1011 + i, vaddq_f32(vld1q_f32(r10 + i), vld1q_f32(r11 + i)));
        vst1q_f32(
            out_q1215 + i,
            vaddq_f32(
                vaddq_f32(vld1q_f32(r12 + i), vld1q_f32(r13 + i)),
                vaddq_f32(vld1q_f32(r14 + i), vld1q_f32(r15 + i))));
    }
#endif
    for (; i < n; ++i) {
        out_p01[i]   = r0[i] + r1[i];
        out_p1011[i] = r10[i] + r11[i];
        out_q1215[i] = (r12[i] + r13[i]) + (r14[i] + r15[i]);
    }
}

inline void compute_island_b_canonical_subtrees(
    const float* r2,
    const float* r3,
    const float* r4,
    const float* r5,
    const float* r6,
    const float* r7,
    const float* r8,
    const float* r9,
    float* out_p23,
    float* out_p89,
    float* out_q47,
    size_t n) noexcept
{
#if defined(__clang__)
#pragma clang fp contract(off)
#endif
    size_t i = 0u;
#if defined(__aarch64__)
    for (; i + 4u <= n; i += 4u) {
        vst1q_f32(out_p23 + i, vaddq_f32(vld1q_f32(r2 + i), vld1q_f32(r3 + i)));
        vst1q_f32(out_p89 + i, vaddq_f32(vld1q_f32(r8 + i), vld1q_f32(r9 + i)));
        vst1q_f32(
            out_q47 + i,
            vaddq_f32(
                vaddq_f32(vld1q_f32(r4 + i), vld1q_f32(r5 + i)),
                vaddq_f32(vld1q_f32(r6 + i), vld1q_f32(r7 + i))));
    }
#endif
    for (; i < n; ++i) {
        out_p23[i] = r2[i] + r3[i];
        out_p89[i] = r8[i] + r9[i];
        out_q47[i] = (r4[i] + r5[i]) + (r6[i] + r7[i]);
    }
}

inline void combine_canonical_island_subtrees_f32(
    const float* p01,
    const float* p1011,
    const float* q1215,
    const float* p23,
    const float* p89,
    const float* q47,
    float* out_sum,
    size_t n) noexcept
{
#if defined(__clang__)
#pragma clang fp contract(off)
#endif
    size_t i = 0u;
#if defined(__aarch64__)
    for (; i + 4u <= n; i += 4u) {
        const float32x4_t q03  = vaddq_f32(vld1q_f32(p01 + i), vld1q_f32(p23   + i));
        const float32x4_t q811 = vaddq_f32(vld1q_f32(p89 + i), vld1q_f32(p1011 + i));
        const float32x4_t s    = vaddq_f32(
            vaddq_f32(q03,  vld1q_f32(q47   + i)),
            vaddq_f32(q811, vld1q_f32(q1215 + i)));
        vst1q_f32(out_sum + i, s);
    }
#endif
    for (; i < n; ++i) {
        const float q03   = p01[i] + p23[i];
        const float q811  = p89[i] + p1011[i];
        out_sum[i]        = (q03 + q47[i]) + (q811 + q1215[i]);
    }
}

inline void combine_canonical_island_subtrees_to_bf16(
    const float* p01,
    const float* p1011,
    const float* q1215,
    const float* p23,
    const float* p89,
    const float* q47,
    bf16_t* out_bf16,
    size_t n) noexcept
{
#if defined(__clang__)
#pragma clang fp contract(off)
#endif
    size_t i = 0u;
#if defined(__aarch64__)
    for (; i + 8u <= n; i += 8u) {
        const float32x4_t q03_0  = vaddq_f32(vld1q_f32(p01 + i),      vld1q_f32(p23   + i));
        const float32x4_t q811_0 = vaddq_f32(vld1q_f32(p89 + i),      vld1q_f32(p1011 + i));
        const float32x4_t s0     = vaddq_f32(
            vaddq_f32(q03_0,  vld1q_f32(q47   + i)),
            vaddq_f32(q811_0, vld1q_f32(q1215 + i)));

        const float32x4_t q03_1  = vaddq_f32(vld1q_f32(p01 + i + 4u), vld1q_f32(p23   + i + 4u));
        const float32x4_t q811_1 = vaddq_f32(vld1q_f32(p89 + i + 4u), vld1q_f32(p1011 + i + 4u));
        const float32x4_t s1     = vaddq_f32(
            vaddq_f32(q03_1,  vld1q_f32(q47   + i + 4u)),
            vaddq_f32(q811_1, vld1q_f32(q1215 + i + 4u)));

        const uint16x8_t packed =
            vcombine_u16(neon_f32x4_to_bf16x4_rne(s0), neon_f32x4_to_bf16x4_rne(s1));
        vst1q_u16(reinterpret_cast<uint16_t*>(out_bf16 + i), packed);
    }
#endif
    for (; i < n; ++i) {
        const float q03  = p01[i] + p23[i];
        const float q811 = p89[i] + p1011[i];
        out_bf16[i]      = bf16_t::from_float((q03 + q47[i]) + (q811 + q1215[i]));
    }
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

inline size_t resolve_ar16_two_hop_max_bytes(bool hw_rdma) noexcept {
    if (const char* env = std::getenv("S16_AR16_TWOHOP_MAX_BYTES"); env && env[0] != '\0') {
        char* end = nullptr;
        const unsigned long v = std::strtoul(env, &end, 10);
        if (end != env && *end == '\0') {
            return static_cast<size_t>(v);
        }
    }
    /* On live ConnectX-7 RoCEv2 (MTU 1024), 3-hop RS8->AR2->AG8 transmits 6x less switch
     * wire volume than 2-hop AR2->FULL_AR8 above 4 KiB (e.g. 35 KiB vs 210 KiB at 14 KiB). */
    return hw_rdma ? 4096u : S16ClusterTopology::kAr16TwoHopMaxBytes;
}

} // namespace

/* ============================================================================
 * 1. Base Slab Setup, Offsets, Fault Latch, Credit Backpressure & Proxy Thread
 * ============================================================================ */

bool K2K8BaseFabric::init_base_slab_state(
    const S16ClusterTopology& topo,
    uint32_t my_rank,
    void* coherent_slab_base,
    const DirectSlabLayout& layout,
    const AdaptiveProxyNapConfig& nap_cfg,
    std::string* out_err)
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
    uint32_t vendor_err) noexcept
{
    if (!ring_ctrl_) return;
    uint32_t expected = static_cast<uint32_t>(RingFaultStatus::kOk);
    /* Record detailed fields only for the first fault latched */
    if (__atomic_load_n(&ring_ctrl_->fault.status, __ATOMIC_ACQUIRE) == expected) {
        std::fprintf(stderr, "[fabric] fault=%u peer=%u rail=%u seq=%llu vendor=%u\n",
                     static_cast<unsigned>(status), fault_rank, static_cast<unsigned>(fault_rail),
                     static_cast<unsigned long long>(fault_seq), vendor_err);
        __atomic_store_n(&ring_ctrl_->fault.fault_rank, fault_rank, __ATOMIC_RELAXED);
        __atomic_store_n(
            &ring_ctrl_->fault.fault_rail,
            static_cast<uint32_t>(fault_rail),
            __ATOMIC_RELAXED);
        __atomic_store_n(&ring_ctrl_->fault.vendor_err, vendor_err, __ATOMIC_RELAXED);
        __atomic_store_n(&ring_ctrl_->fault.fault_seq, fault_seq, __ATOMIC_RELAXED);
        (void)__atomic_compare_exchange_n(
            &ring_ctrl_->fault.status,
            &expected,
            static_cast<uint32_t>(status),
            false,
            __ATOMIC_RELEASE,
            __ATOMIC_RELAXED);
    }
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
    /* Lockstep collective fast path: any packet received from dst_rank with wire_seq > prev_seq
     * proves dst_rank already completed all RX buffer reads for wire operations <= prev_seq! */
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

bool K2K8BaseFabric::reserve_xor_broadcast_source(size_t& local_tx_off) noexcept {
    // No peer can write our own rank's RX stripe. Use it as a registered
    // read-only source for the next seven sends, indexed by phase one's slot.
    // Every use of that stripe maps each XOR peer to the same wire slot.
    // Check all seven credits before writing it, including both rails' reads.
    // Normal per-post RX credit checks remain in post_one_to_one_striped.
    for (uint32_t phase = 1u; phase <= S16ClusterTopology::kK8XorPhases; ++phase) {
        const uint32_t peer = topo_.k8_xor_phase_peer_rank(my_rank_, phase);
        const uint32_t slot = GpuDirectRingControl::slot_index_for_seq(wire_op_seq_ + phase);
        if (!wait_for_tx_slot_credit(slot, peer)) return false;
    }
    const uint32_t first = GpuDirectRingControl::slot_index_for_seq(wire_op_seq_ + 1u);
    local_tx_off = layout_.rx_peer_offset(first, my_rank_);
    return true;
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

bool K2K8BaseFabric::post_one_to_one_striped(
    uint32_t slot_idx,
    uint64_t wire_seq,
    uint32_t dst_rank,
    bool is_switch_link,
    size_t local_tx_off,
    size_t remote_rx_off,
    size_t nbytes)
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
            nullptr)) {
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
                nullptr)) {
            return false;
        }
    }
    last_sent_slot_seq_[slot_idx][dst_rank] = wire_seq;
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
    stop_proxy_thread();
    shutdown_flag_.store(false, std::memory_order_release);
    proxy_thread_ = std::thread([this]() { proxy_thread_loop(); });
}

void K2K8BaseFabric::stop_proxy_thread() noexcept {
    shutdown_flag_.store(true, std::memory_order_release);
    if (proxy_thread_.joinable()) {
        proxy_thread_.join();
    }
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

void K2K8BaseFabric::note_data_plane_collective_sync() noexcept {
    if (!ctrl_dirty_since_sync_.load(std::memory_order_acquire)) {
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

        if (__atomic_load_n(flag_ptr, __ATOMIC_ACQUIRE) < cseq) {
            break;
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
        if (out_err) *out_err = "K2K8BaseFabric::bcast_ctrl_cmd: payload exceeds 8-frame S16B burst cap";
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
    const uint64_t start_ns   = s16_steady_now_ns();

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

            if (__atomic_load_n(flag_ptr, __ATOMIC_ACQUIRE) >= cseq) {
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

bool K2K8BaseFabric::pair_local_ar2_f32_to_bf16(
    uint64_t seq,
    const float* local_partial_f32,
    bf16_t* out_reduced_bf16,
    size_t num_elems)
{
    (void)seq;
    if (!base_ready_.load(std::memory_order_acquire) || check_fault_latched()) return false;
    note_data_plane_collective_sync();
    if (num_elems == 0u) return true;
    if (!local_partial_f32 || !out_reduced_bf16) return false;

    if (world_size_ == 1u) {
        for (size_t i = 0u; i < num_elems; ++i) {
            out_reduced_bf16[i] = bf16_t::from_float(local_partial_f32[i]);
        }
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

        const uint64_t wseq = ++wire_op_seq_;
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
        const float* lo = (my_rank_ < sib) ? (local_partial_f32 + done) : peer_f32;
        const float* hi = (my_rank_ < sib) ? peer_f32 : (local_partial_f32 + done);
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
 * 4. `pair_ag16` (2-Hop AllGather: Hop 1 Direct DAC <=256B Inline, Hop 2 Switch AG8)
 * ============================================================================ */

bool K2K8BaseFabric::pair_ag16(
    uint64_t seq,
    const void* local_shard,
    size_t shard_bytes,
    void* out_gathered_16x)
{
    (void)seq;
    if (!base_ready_.load(std::memory_order_acquire) || check_fault_latched()) return false;
    note_data_plane_collective_sync();
    if (shard_bytes == 0u) return true;
    if (!local_shard || !out_gathered_16x) return false;

    uint8_t* out_bytes = static_cast<uint8_t*>(out_gathered_16x);
    const uint8_t* in_bytes = static_cast<const uint8_t*>(local_shard);

    if (world_size_ == 1u) {
        std::memcpy(out_bytes, in_bytes, shard_bytes);
        return true;
    }
    if (world_size_ != 16u) {
        /* Fallback flat gather for non-16 simulated tests */
        const uint64_t wseq = ++wire_op_seq_;
        const uint32_t slot = GpuDirectRingControl::slot_index_for_seq(wseq);
        if (!wait_for_local_tx_slot(slot)) return false;
        const size_t tx_off = layout_.tx_slot_offset(slot);
        if (shard_bytes > layout_.tx_per_slot_bytes || shard_bytes > layout_.rx_per_peer_bytes) {
            return false;
        }
        std::memcpy(out_bytes + my_rank_ * shard_bytes, in_bytes, shard_bytes);
        std::memcpy(slab_base_ + tx_off, in_bytes, shard_bytes);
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

    /* Full 16-Node K_2 □ K_8 2-Hop PAIR_AG16 */
    const size_t max_pair_chunk =
        std::min(layout_.tx_per_slot_bytes, layout_.rx_per_peer_bytes) / 2u;
    if (max_pair_chunk == 0u) return false;

    const uint32_t dp     = topo_.cross_island_direct_partner_rank(my_rank_);
    const uint8_t  my_grp = topo_.entry(my_rank_).island_group;

    std::memcpy(out_bytes + static_cast<size_t>(my_rank_) * shard_bytes, in_bytes, shard_bytes);

    size_t done = 0u;
    while (done < shard_bytes) {
        const size_t chunk = std::min(max_pair_chunk, shard_bytes - done);
        const size_t pair_bytes = 2u * chunk;

        /* Hop 1: 1:1 Cross-Island Direct DAC exchange (`<= 288 B` uses BlueFlame inline!) */
        const uint64_t wseq1 = ++wire_op_seq_;
        const uint32_t slot1 = GpuDirectRingControl::slot_index_for_seq(wseq1);
        if (!wait_for_local_tx_slot(slot1)) return false;
        const size_t tx1_off = layout_.tx_slot_offset(slot1);
        std::memcpy(slab_base_ + tx1_off, in_bytes + done, chunk);
        s16_host_osh_barrier();

        if (!post_one_to_one_striped(
                slot1, wseq1, dp, false, tx1_off, layout_.rx_peer_offset(slot1, my_rank_), chunk)) {
            return false;
        }
        if (!wait_one_to_one_striped(slot1, wseq1, dp, false, chunk)) {
            return false;
        }

        const uint8_t* dp_chunk_ptr = slab_base_ + layout_.rx_peer_offset(slot1, dp);
        std::memcpy(
            out_bytes + static_cast<size_t>(dp) * shard_bytes + done,
            dp_chunk_ptr,
            chunk);

        /* Stage 2-rank bundle `[my_shard | dp_shard]` before releasing slot1 */
        const bool use_xor_pacing = (pair_bytes * 8u > S16ClusterTopology::kXorPacingThresholdBytes);
        if (!use_xor_pacing) {
            const uint64_t wseq2 = ++wire_op_seq_;
            const uint32_t slot2 = GpuDirectRingControl::slot_index_for_seq(wseq2);
            if (!wait_for_local_tx_slot(slot2)) return false;
            const size_t tx2_off = layout_.tx_slot_offset(slot2);
            std::memcpy(slab_base_ + tx2_off, in_bytes + done, chunk);
            std::memcpy(slab_base_ + tx2_off + chunk, dp_chunk_ptr, chunk);
            s16_host_osh_barrier();

            if (!release_rx_slot_credit(slot1, dp, S16HcaRole::kDirectRail0, wseq1)) {
                return false;
            }

            /* Hop 2a: Parallel 7-peer intra-switch AG8 sharded by (my_pos + peer_pos) & 1 */
            for (uint8_t pos = 0u; pos < 8u; ++pos) {
                const uint32_t peer = topo_.rank_at(my_grp, pos);
                if (peer == my_rank_) continue;
                if (!wait_for_tx_slot_credit(slot2, peer)) return false;
                const S16HcaRole rail = topo_.select_switch_multi_peer_hca(my_rank_, peer);
                if (!transport_post_write_with_flag(
                        peer,
                        rail,
                        tx2_off,
                        layout_.rx_peer_offset(slot2, my_rank_),
                        pair_bytes,
                        peer_rx_flag_slab_offset(slot2, my_rank_, rail),
                        wseq2,
                        true,
                        nullptr)) {
                    return false;
                }
                last_sent_slot_seq_[slot2][peer] = wseq2;
            }
            for (uint8_t pos = 0u; pos < 8u; ++pos) {
                const uint32_t peer = topo_.rank_at(my_grp, pos);
                if (peer == my_rank_) continue;
                const S16HcaRole expected_rail = topo_.select_switch_multi_peer_hca(peer, my_rank_);
                if (!wait_for_peer_rx_flag(slot2, peer, expected_rail, wseq2)) return false;
                note_peer_wire_seq(peer, wseq2);

                const uint8_t* rx_pair = slab_base_ + layout_.rx_peer_offset(slot2, peer);
                const uint32_t peer_dp = topo_.cross_island_direct_partner_rank(peer);
                std::memcpy(
                    out_bytes + static_cast<size_t>(peer) * shard_bytes + done,
                    rx_pair,
                    chunk);
                std::memcpy(
                    out_bytes + static_cast<size_t>(peer_dp) * shard_bytes + done,
                    rx_pair + chunk,
                    chunk);
                if (!release_rx_slot_credit(slot2, peer, expected_rail, wseq2)) {
                    return false;
                }
            }
        } else {
            /* Hop 2b (>512 KiB): 7-Phase K_8 XOR Conflict-Free Pairwise Schedule */
            size_t bundle_off = 0u;
            if (!reserve_xor_broadcast_source(bundle_off)) return false;
            uint8_t* bundle = slab_base_ + bundle_off;
            std::memcpy(bundle, in_bytes + done, chunk);
            std::memcpy(bundle + chunk, dp_chunk_ptr, chunk);
            if (!release_rx_slot_credit(slot1, dp, S16HcaRole::kDirectRail0, wseq1)) {
                return false;
            }
            xor_7phase_ops_.fetch_add(1ULL, std::memory_order_relaxed);

            for (uint32_t phase = 1u; phase <= S16ClusterTopology::kK8XorPhases; ++phase) {
                const uint32_t peer = topo_.k8_xor_phase_peer_rank(my_rank_, phase);
                const uint64_t wseq_p = ++wire_op_seq_;
                const uint32_t slot_p = GpuDirectRingControl::slot_index_for_seq(wseq_p);
                if (!post_one_to_one_striped(
                        slot_p,
                        wseq_p,
                        peer,
                        true,
                        bundle_off,
                        layout_.rx_peer_offset(slot_p, my_rank_),
                        pair_bytes)) {
                    return false;
                }
                if (!wait_one_to_one_striped(slot_p, wseq_p, peer, true, pair_bytes)) {
                    return false;
                }

                const uint8_t* rx_pair = slab_base_ + layout_.rx_peer_offset(slot_p, peer);
                const uint32_t peer_dp = topo_.cross_island_direct_partner_rank(peer);
                std::memcpy(
                    out_bytes + static_cast<size_t>(peer) * shard_bytes + done,
                    rx_pair,
                    chunk);
                std::memcpy(
                    out_bytes + static_cast<size_t>(peer_dp) * shard_bytes + done,
                    rx_pair + chunk,
                    chunk);
                if (!release_rx_slot_credit(slot_p, peer, S16HcaRole::kSwitchRail0, wseq_p)) {
                    return false;
                }
            }
        }
        done += chunk;
    }
    return true;
}

/* ============================================================================
 * 5. `rs16_bf16` (2-Hop Reduce-Scatter: S -> S/16, 0-ULP Canonical FP32 -> BF16 RNE)
 * ============================================================================ */

bool K2K8BaseFabric::rs16_bf16(
    uint64_t seq,
    const bf16_t* local_full_in,
    bf16_t* out_local_shard,
    size_t total_elems)
{
    (void)seq;
    if (!base_ready_.load(std::memory_order_acquire) || check_fault_latched()) return false;
    note_data_plane_collective_sync();
    if (total_elems == 0u) return true;
    if (!local_full_in || !out_local_shard || (total_elems % world_size_) != 0u) {
        return false;
    }

    if (world_size_ == 1u) {
        std::memcpy(out_local_shard, local_full_in, total_elems * sizeof(bf16_t));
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
    /* In Hop 1 (Switch RS8), each peer sends 2 target shards (rA, rB) of BF16 (`2 * chunk * 2B`),
     * and in Hop 2 (Direct DAC), each direct partner exchanges 3 FP32 canonical subtrees (`3 * chunk * 4B`). */
    const size_t max_chunk_by_tx = layout_.tx_per_slot_bytes / (16u * sizeof(bf16_t));
    const size_t max_chunk_by_rx = layout_.rx_per_peer_bytes / (3u * sizeof(float));
    const size_t max_chunk       = std::min(max_chunk_by_tx, max_chunk_by_rx);
    if (max_chunk == 0u) return false;

    const uint8_t  my_grp = topo_.entry(my_rank_).island_group;
    const uint8_t  my_pos = topo_.entry(my_rank_).island_pos;
    const uint32_t dp     = topo_.cross_island_direct_partner_rank(my_rank_);
    const uint32_t rA     = topo_.rank_at(0u, my_pos);
    const uint32_t rB     = topo_.rank_at(1u, my_pos);

    size_t done = 0u;
    while (done < shard_elems) {
        const size_t chunk = std::min(max_chunk, shard_elems - done);
        const size_t two_shard_bf16_bytes = 2u * chunk * sizeof(bf16_t);
        const bool use_xor =
            (total_elems * sizeof(bf16_t) > S16ClusterTopology::kXorPacingThresholdBytes) &&
            ((done == 0u && chunk == shard_elems) ||
             (two_shard_bf16_bytes * 8u > S16ClusterTopology::kXorPacingThresholdBytes));

        /* Collect all 8 same-island ranks' [rA_chunk | rB_chunk] BF16 slices at `my_pos` */
        auto& island_rA_f32 = scratch_island_a_f32_;
        auto& island_rB_f32 = scratch_island_b_f32_;
        for (uint8_t p = 0u; p < 8u; ++p) {
            if (island_rA_f32[p].size() < chunk) island_rA_f32[p].resize(chunk);
            if (island_rB_f32[p].size() < chunk) island_rB_f32[p].resize(chunk);
        }

        const bf16_t* my_rA_src = local_full_in + static_cast<size_t>(rA) * shard_elems + done;
        const bf16_t* my_rB_src = local_full_in + static_cast<size_t>(rB) * shard_elems + done;
        bf16_to_f32_span(my_rA_src, island_rA_f32[my_pos].data(), chunk);
        bf16_to_f32_span(my_rB_src, island_rB_f32[my_pos].data(), chunk);

        /* Hop 1: Intra-Switch RS8 */
        if (!use_xor) {
            const uint64_t wseq1 = ++wire_op_seq_;
            const uint32_t slot1 = GpuDirectRingControl::slot_index_for_seq(wseq1);
            if (!wait_for_local_tx_slot(slot1)) return false;
            const size_t tx1_base = layout_.tx_slot_offset(slot1);

            for (uint8_t dst_pos = 0u; dst_pos < 8u; ++dst_pos) {
                if (dst_pos == my_pos) continue;
                const uint32_t dst_rA = topo_.rank_at(0u, dst_pos);
                const uint32_t dst_rB = topo_.rank_at(1u, dst_pos);
                uint8_t* stage = slab_base_ + tx1_base + dst_pos * two_shard_bf16_bytes;
                std::memcpy(
                    stage,
                    local_full_in + static_cast<size_t>(dst_rA) * shard_elems + done,
                    chunk * sizeof(bf16_t));
                std::memcpy(
                    stage + chunk * sizeof(bf16_t),
                    local_full_in + static_cast<size_t>(dst_rB) * shard_elems + done,
                    chunk * sizeof(bf16_t));
            }
            s16_host_osh_barrier();

            for (uint8_t dst_pos = 0u; dst_pos < 8u; ++dst_pos) {
                if (dst_pos == my_pos) continue;
                const uint32_t peer = topo_.rank_at(my_grp, dst_pos);
                if (!wait_for_tx_slot_credit(slot1, peer)) return false;
                const S16HcaRole rail = topo_.select_switch_multi_peer_hca(my_rank_, peer);
                if (!transport_post_write_with_flag(
                        peer,
                        rail,
                        tx1_base + dst_pos * two_shard_bf16_bytes,
                        layout_.rx_peer_offset(slot1, my_rank_),
                        two_shard_bf16_bytes,
                        peer_rx_flag_slab_offset(slot1, my_rank_, rail),
                        wseq1,
                        true,
                        nullptr)) {
                    return false;
                }
                last_sent_slot_seq_[slot1][peer] = wseq1;
            }
            for (uint8_t src_pos = 0u; src_pos < 8u; ++src_pos) {
                if (src_pos == my_pos) continue;
                const uint32_t peer = topo_.rank_at(my_grp, src_pos);
                const S16HcaRole expected_rail = topo_.select_switch_multi_peer_hca(peer, my_rank_);
                if (!wait_for_peer_rx_flag(slot1, peer, expected_rail, wseq1)) return false;
                note_peer_wire_seq(peer, wseq1);
                const bf16_t* rx_bf16 =
                    reinterpret_cast<const bf16_t*>(slab_base_ + layout_.rx_peer_offset(slot1, peer));
                bf16_to_f32_span(rx_bf16,         island_rA_f32[src_pos].data(), chunk);
                bf16_to_f32_span(rx_bf16 + chunk, island_rB_f32[src_pos].data(), chunk);
                if (!release_rx_slot_credit(slot1, peer, expected_rail, wseq1)) {
                    return false;
                }
            }
        } else {
            xor_7phase_ops_.fetch_add(1ULL, std::memory_order_relaxed);
            for (uint32_t phase = 1u; phase <= S16ClusterTopology::kK8XorPhases; ++phase) {
                const uint32_t peer = topo_.k8_xor_phase_peer_rank(my_rank_, phase);
                const uint8_t peer_pos = topo_.entry(peer).island_pos;
                const uint32_t dst_rA = topo_.rank_at(0u, peer_pos);
                const uint32_t dst_rB = topo_.rank_at(1u, peer_pos);

                const uint64_t wseq_p = ++wire_op_seq_;
                const uint32_t slot_p = GpuDirectRingControl::slot_index_for_seq(wseq_p);
                if (!wait_for_local_tx_slot(slot_p)) return false;
                const size_t tx_p_off = layout_.tx_slot_offset(slot_p);

                std::memcpy(
                    slab_base_ + tx_p_off,
                    local_full_in + static_cast<size_t>(dst_rA) * shard_elems + done,
                    chunk * sizeof(bf16_t));
                std::memcpy(
                    slab_base_ + tx_p_off + chunk * sizeof(bf16_t),
                    local_full_in + static_cast<size_t>(dst_rB) * shard_elems + done,
                    chunk * sizeof(bf16_t));
                s16_host_osh_barrier();

                if (!post_one_to_one_striped(
                        slot_p,
                        wseq_p,
                        peer,
                        true,
                        tx_p_off,
                        layout_.rx_peer_offset(slot_p, my_rank_),
                        two_shard_bf16_bytes)) {
                    return false;
                }
                if (!wait_one_to_one_striped(slot_p, wseq_p, peer, true, two_shard_bf16_bytes)) {
                    return false;
                }
                const bf16_t* rx_bf16 =
                    reinterpret_cast<const bf16_t*>(slab_base_ + layout_.rx_peer_offset(slot_p, peer));
                bf16_to_f32_span(rx_bf16,         island_rA_f32[peer_pos].data(), chunk);
                bf16_to_f32_span(rx_bf16 + chunk, island_rB_f32[peer_pos].data(), chunk);
                if (!release_rx_slot_credit(
                        slot_p, peer, topo_.select_switch_multi_peer_hca(peer, my_rank_), wseq_p)) {
                    return false;
                }
            }
        }

        /* Compute local island's 3 canonical FP32 subtrees for BOTH rA (for group 0) & rB (for group 1),
         * send the partner's 3 subtrees across Hop 2 (1:1 Direct DAC), and finish my own shard! */
        for (size_t s = 0u; s < 6u; ++s) {
            if (scratch_sub_f32_[s].size() < chunk) scratch_sub_f32_[s].resize(chunk);
        }
        auto& my_sub0 = scratch_sub_f32_[0];
        auto& my_sub1 = scratch_sub_f32_[1];
        auto& my_sub2 = scratch_sub_f32_[2];
        auto& dp_sub0 = scratch_sub_f32_[3];
        auto& dp_sub1 = scratch_sub_f32_[4];
        auto& dp_sub2 = scratch_sub_f32_[5];

        if (my_grp == 0u) {
            /* Island A: pos mapping -> R15=0, R14=1, R13=2, R12=3, R10=4, R11=5, R1=6, R0=7 */
            compute_island_a_canonical_subtrees(
                island_rA_f32[7].data(), island_rA_f32[6].data(),
                island_rA_f32[4].data(), island_rA_f32[5].data(),
                island_rA_f32[3].data(), island_rA_f32[2].data(),
                island_rA_f32[1].data(), island_rA_f32[0].data(),
                my_sub0.data(), my_sub1.data(), my_sub2.data(), chunk);
            compute_island_a_canonical_subtrees(
                island_rB_f32[7].data(), island_rB_f32[6].data(),
                island_rB_f32[4].data(), island_rB_f32[5].data(),
                island_rB_f32[3].data(), island_rB_f32[2].data(),
                island_rB_f32[1].data(), island_rB_f32[0].data(),
                dp_sub0.data(), dp_sub1.data(), dp_sub2.data(), chunk);
        } else {
            /* Island B: pos mapping -> R4=0, R5=1, R6=2, R7=3, R9=4, R8=5, R2=6, R3=7 */
            compute_island_b_canonical_subtrees(
                island_rB_f32[6].data(), island_rB_f32[7].data(),
                island_rB_f32[0].data(), island_rB_f32[1].data(),
                island_rB_f32[2].data(), island_rB_f32[3].data(),
                island_rB_f32[5].data(), island_rB_f32[4].data(),
                my_sub0.data(), my_sub1.data(), my_sub2.data(), chunk);
            compute_island_b_canonical_subtrees(
                island_rA_f32[6].data(), island_rA_f32[7].data(),
                island_rA_f32[0].data(), island_rA_f32[1].data(),
                island_rA_f32[2].data(), island_rA_f32[3].data(),
                island_rA_f32[5].data(), island_rA_f32[4].data(),
                dp_sub0.data(), dp_sub1.data(), dp_sub2.data(), chunk);
        }

        /* Hop 2: 1:1 Cross-Island Direct DAC exchange of 3 canonical subtrees (`3 * chunk` floats) */
        const size_t direct_bytes = 3u * chunk * sizeof(float);
        const uint64_t wseq2 = ++wire_op_seq_;
        const uint32_t slot2 = GpuDirectRingControl::slot_index_for_seq(wseq2);
        if (!wait_for_local_tx_slot(slot2)) return false;
        const size_t tx2_off = layout_.tx_slot_offset(slot2);

        float* tx2_f32 = reinterpret_cast<float*>(slab_base_ + tx2_off);
        std::memcpy(tx2_f32,                 dp_sub0.data(), chunk * sizeof(float));
        std::memcpy(tx2_f32 + chunk,         dp_sub1.data(), chunk * sizeof(float));
        std::memcpy(tx2_f32 + 2u * chunk,    dp_sub2.data(), chunk * sizeof(float));
        s16_host_osh_barrier();

        if (!post_one_to_one_striped(
                slot2, wseq2, dp, false, tx2_off, layout_.rx_peer_offset(slot2, my_rank_), direct_bytes)) {
            return false;
        }
        if (!wait_one_to_one_striped(slot2, wseq2, dp, false, direct_bytes)) {
            return false;
        }

        const float* rx2_f32 =
            reinterpret_cast<const float*>(slab_base_ + layout_.rx_peer_offset(slot2, dp));
        if (my_grp == 0u) {
            combine_canonical_island_subtrees_to_bf16(
                my_sub0.data(), my_sub1.data(), my_sub2.data(),
                rx2_f32, rx2_f32 + chunk, rx2_f32 + 2u * chunk,
                out_local_shard + done, chunk);
        } else {
            combine_canonical_island_subtrees_to_bf16(
                rx2_f32, rx2_f32 + chunk, rx2_f32 + 2u * chunk,
                my_sub0.data(), my_sub1.data(), my_sub2.data(),
                out_local_shard + done, chunk);
        }

        if (!release_rx_slot_credit(slot2, dp, S16HcaRole::kDirectRail0, wseq2)) {
            return false;
        }
        done += chunk;
    }
    return true;
}

/* ============================================================================
 * 6. Adaptive 2-Hop (`<= 64 KiB`) / 3-Hop (`> 64 KiB`) / 7-Phase K_8 XOR (`> 512 KiB`)
 *    0-ULP Canonical Balanced-Tree AllReduce (`ar16_f32` & `ar16_bf16`)
 * ============================================================================ */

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
    note_data_plane_collective_sync();
    if (num_elems == 0u) return true;
    if (!local_partial || !out_reduced) return false;

    if (world_size_ == 1u) {
        if constexpr (std::is_same_v<Out, float>) {
            if (out_reduced != local_partial) {
                std::memcpy(out_reduced, local_partial, num_elems * sizeof(float));
            }
        } else {
            // Byte stores keep forward compaction valid when both pointers
            // refer to the same allocation with different element types.
            auto* dst = reinterpret_cast<uint8_t*>(out_reduced);
            for (size_t i = 0; i < num_elems; ++i) {
                const bf16_t rounded = bf16_t::from_float(local_partial[i]);
                std::memcpy(dst + i * sizeof(bf16_t), &rounded, sizeof(rounded));
            }
        }
        return true;
    }
    if (world_size_ != 16u) {
        /* Canonical balanced tree fallback for W < 16 simulated tests */
        const size_t nbytes = num_elems * sizeof(float);
        if (nbytes > layout_.tx_per_slot_bytes || nbytes > layout_.rx_per_peer_bytes) return false;
        const uint64_t wseq = ++wire_op_seq_;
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
        std::vector<const float*> ptrs(world_size_, nullptr);
        ptrs[my_rank_] = reinterpret_cast<const float*>(slab_base_ + tx_off);
        for (uint32_t p = 0u; p < world_size_; ++p) {
            if (p == my_rank_) continue;
            if (!wait_one_to_one_striped(slot, wseq, p, true, nbytes)) return false;
            ptrs[p] = reinterpret_cast<const float*>(slab_base_ + layout_.rx_peer_offset(slot, p));
        }
        float vals[S16_MAX_WORLD_SIZE]{};
        for (size_t i = 0u; i < num_elems; ++i) {
            for (uint32_t p = 0u; p < world_size_; ++p) vals[p] = ptrs[p][i];
            out_reduced[i] = final_round<Out>(canonical_tree_sum_f32_n(vals, world_size_));
        }
        for (uint32_t p = 0u; p < world_size_; ++p) {
            if (p == my_rank_) continue;
            if (!release_rx_slot_credit(slot, p, S16HcaRole::kSwitchRail0, wseq)) return false;
        }
        return true;
    }

    const size_t total_bytes = num_elems * sizeof(float);
    const uint32_t dp        = topo_.cross_island_direct_partner_rank(my_rank_);
    const uint8_t  my_grp    = topo_.entry(my_rank_).island_group;
    const uint8_t  my_pos    = topo_.entry(my_rank_).island_pos;

    /* ------------------------------------------------------------------------
     * Regime 1 (`total_bytes <= 64 KiB`):
     *   2-Hop `DIRECT_AR2 -> SWITCH_FULL_AR8` (0-ULP `canonical_tree_sum_f32_16`!)
     * ------------------------------------------------------------------------ */
    if (total_bytes <= resolve_ar16_two_hop_max_bytes(transport_is_hardware_rdma()) &&
        2u * total_bytes <= layout_.tx_per_slot_bytes &&
        2u * total_bytes <= layout_.rx_per_peer_bytes)
    {
        /* Hop 1: Exchange full FP32 vector across 1:1 cross-island Direct DAC */
        const uint64_t wseq1 = ++wire_op_seq_;
        const uint32_t slot1 = GpuDirectRingControl::slot_index_for_seq(wseq1);
        if (!wait_for_local_tx_slot(slot1)) return false;
        const size_t tx1_off = layout_.tx_slot_offset(slot1);
        std::memcpy(slab_base_ + tx1_off, local_partial, total_bytes);
        s16_host_osh_barrier();

        if (!post_one_to_one_striped(
                slot1, wseq1, dp, false, tx1_off, layout_.rx_peer_offset(slot1, my_rank_), total_bytes)) {
            return false;
        }
        if (!wait_one_to_one_striped(slot1, wseq1, dp, false, total_bytes)) {
            return false;
        }

        /* Stage `[my_vec | dp_vec]` for Hop 2 Switch broadcast */
        const uint64_t wseq2 = ++wire_op_seq_;
        const uint32_t slot2 = GpuDirectRingControl::slot_index_for_seq(wseq2);
        if (!wait_for_local_tx_slot(slot2)) return false;
        const size_t tx2_off = layout_.tx_slot_offset(slot2);
        const size_t pair_bytes = 2u * total_bytes;

        std::memcpy(slab_base_ + tx2_off, local_partial, total_bytes);
        std::memcpy(
            slab_base_ + tx2_off + total_bytes,
            slab_base_ + layout_.rx_peer_offset(slot1, dp),
            total_bytes);
        s16_host_osh_barrier();

        if (!release_rx_slot_credit(slot1, dp, S16HcaRole::kDirectRail0, wseq1)) {
            return false;
        }

        /* Hop 2: Intra-Switch 7-peer broadcast (sharded across sw_r0 & sw_r1) */
        for (uint8_t pos = 0u; pos < 8u; ++pos) {
            if (pos == my_pos) continue;
            const uint32_t peer = topo_.rank_at(my_grp, pos);
            if (!wait_for_tx_slot_credit(slot2, peer)) return false;
            const S16HcaRole rail = topo_.select_switch_multi_peer_hca(my_rank_, peer);
            if (!transport_post_write_with_flag(
                    peer,
                    rail,
                    tx2_off,
                    layout_.rx_peer_offset(slot2, my_rank_),
                    pair_bytes,
                    peer_rx_flag_slab_offset(slot2, my_rank_, rail),
                    wseq2,
                    true,
                    nullptr)) {
                return false;
            }
            last_sent_slot_seq_[slot2][peer] = wseq2;
        }

        std::array<const float*, 16> by_rank{};
        by_rank[my_rank_] = reinterpret_cast<const float*>(slab_base_ + tx2_off);
        by_rank[dp]       = reinterpret_cast<const float*>(slab_base_ + tx2_off + total_bytes);

        for (uint8_t pos = 0u; pos < 8u; ++pos) {
            if (pos == my_pos) continue;
            const uint32_t peer = topo_.rank_at(my_grp, pos);
            const S16HcaRole expected_rail = topo_.select_switch_multi_peer_hca(peer, my_rank_);
            if (!wait_for_peer_rx_flag(slot2, peer, expected_rail, wseq2)) return false;
            note_peer_wire_seq(peer, wseq2);

            const uint8_t* rx_pair = slab_base_ + layout_.rx_peer_offset(slot2, peer);
            const uint32_t peer_dp = topo_.cross_island_direct_partner_rank(peer);
            by_rank[peer]    = reinterpret_cast<const float*>(rx_pair);
            by_rank[peer_dp] = reinterpret_cast<const float*>(rx_pair + total_bytes);
        }

        reduce_16ranks_f32_canonical(by_rank, out_reduced, num_elems);

        for (uint8_t pos = 0u; pos < 8u; ++pos) {
            if (pos == my_pos) continue;
            const uint32_t peer = topo_.rank_at(my_grp, pos);
            const S16HcaRole expected_rail = topo_.select_switch_multi_peer_hca(peer, my_rank_);
            if (!release_rx_slot_credit(slot2, peer, expected_rail, wseq2)) {
                return false;
            }
        }
        return true;
    }

    /* ------------------------------------------------------------------------
     * Regime 2 & 3 (`total_bytes > 64 KiB`):
     *   3-Hop `SWITCH_RS8 -> DIRECT_AR2 -> SWITCH_AG8`
     *   with 7-Phase K_8 XOR Conflict-Free Schedule when `total_bytes > 512 KiB`!
     *   100% 0-ULP bit-identical to `canonical_tree_sum_f32_16`!
     * ------------------------------------------------------------------------ */
    const bool use_xor_schedule = (total_bytes > S16ClusterTopology::kXorPacingThresholdBytes);

    /* Ensure each pass fits inside Direct-MR TX & RX slot capacities:
     *   - Parallel RS8 stages full pass (`pass_elems * 4B`) in TX slot;
     *     XOR RS8 stages 1 shard (`ceil(pass_elems/8) * 4B`) per phase in TX slot.
     *   - Direct hop transfers `3 * ceil(pass_elems/8) * 4B` in TX & RX peer slots. */
    const size_t max_shard_by_direct_rx = layout_.rx_per_peer_bytes / (3u * sizeof(float));
    const size_t max_shard_by_direct_tx = layout_.tx_per_slot_bytes / (3u * sizeof(float));
    const size_t max_shard_elems        = std::min(max_shard_by_direct_rx, max_shard_by_direct_tx);
    if (max_shard_elems == 0u) return false;

    size_t max_pass_elems = max_shard_elems * 8u;
    if (!use_xor_schedule) {
        max_pass_elems = std::min(max_pass_elems, layout_.tx_per_slot_bytes / sizeof(float));
    } else {
        /* Align multi-pass boundaries to 8 elements when chunking huge tensors */
        if (max_pass_elems >= 8u) max_pass_elems = (max_pass_elems / 8u) * 8u;
    }
    if (max_pass_elems == 0u) return false;

    // Only completed sums may be narrowed. The size regime, pass boundaries,
    // switch RS and direct-hop transfers are always determined in FP32.
    constexpr auto combine = [] {
        if constexpr (std::is_same_v<Out, bf16_t>) return combine_canonical_island_subtrees_to_bf16;
        else return combine_canonical_island_subtrees_f32;
    }();
    // The first output write follows all input reads for this pass. When
    // compacting in place its end never reaches the next pass's FP32 input.
    size_t pass_base = 0u;
    while (pass_base < num_elems) {
        const size_t pass_elems = std::min(max_pass_elems, num_elems - pass_base);
        const float* pass_in = local_partial + pass_base;
        Out* pass_out        = out_reduced + pass_base;

        size_t my_chunk_off = 0u, my_chunk_len = 0u;
        partition_8way_chunk(pass_elems, my_pos, my_chunk_off, my_chunk_len);

        std::array<const float*, 8> island_chunks{};
        island_chunks[my_pos] = pass_in + my_chunk_off;

        /* Hop 1: SWITCH_RS8 */
        if (!use_xor_schedule) {
            const uint64_t wseq1 = ++wire_op_seq_;
            const uint32_t slot1 = GpuDirectRingControl::slot_index_for_seq(wseq1);
            if (!wait_for_local_tx_slot(slot1)) return false;
            const size_t tx1_off = layout_.tx_slot_offset(slot1);
            // The local shard never goes on the wire.
            const size_t tail = my_chunk_off + my_chunk_len;
            if (my_chunk_off > 0u) {
                std::memcpy(slab_base_ + tx1_off, pass_in, my_chunk_off * sizeof(float));
            }
            if (tail < pass_elems) {
                std::memcpy(slab_base_ + tx1_off + tail * sizeof(float), pass_in + tail,
                            (pass_elems - tail) * sizeof(float));
            }
            s16_host_osh_barrier();

            for (uint8_t dst_pos = 0u; dst_pos < 8u; ++dst_pos) {
                if (dst_pos == my_pos) continue;
                size_t c_off = 0u, c_len = 0u;
                partition_8way_chunk(pass_elems, dst_pos, c_off, c_len);
                const uint32_t peer = topo_.rank_at(my_grp, dst_pos);
                if (!wait_for_tx_slot_credit(slot1, peer)) return false;
                const S16HcaRole rail = topo_.select_switch_multi_peer_hca(my_rank_, peer);
                if (!transport_post_write_with_flag(
                        peer,
                        rail,
                        tx1_off + c_off * sizeof(float),
                        layout_.rx_peer_offset(slot1, my_rank_),
                        c_len * sizeof(float),
                        peer_rx_flag_slab_offset(slot1, my_rank_, rail),
                        wseq1,
                        true,
                        nullptr)) {
                    return false;
                }
                last_sent_slot_seq_[slot1][peer] = wseq1;
            }
            for (uint8_t src_pos = 0u; src_pos < 8u; ++src_pos) {
                if (src_pos == my_pos) continue;
                const uint32_t peer = topo_.rank_at(my_grp, src_pos);
                const S16HcaRole expected_rail = topo_.select_switch_multi_peer_hca(peer, my_rank_);
                if (!wait_for_peer_rx_flag(slot1, peer, expected_rail, wseq1)) return false;
                note_peer_wire_seq(peer, wseq1);
                // Keep the RX view until the direct-hop subtrees are formed.
                island_chunks[src_pos] = reinterpret_cast<const float*>(
                    slab_base_ + layout_.rx_peer_offset(slot1, peer));
                /* Hop 3 (wseq3 = wseq1 + 2) exchanges packets with all 7 switch peers before
                 * ar16_f32 returns, advancing max_observed_peer_seq_[peer] > wseq1 with 0 ACKs! */
            }
        } else {
            xor_7phase_ops_.fetch_add(1ULL, std::memory_order_relaxed);
            for (uint32_t phase = 1u; phase <= S16ClusterTopology::kK8XorPhases; ++phase) {
                const uint32_t peer = topo_.k8_xor_phase_peer_rank(my_rank_, phase);
                const uint8_t peer_pos = topo_.entry(peer).island_pos;
                size_t send_off = 0u, send_len = 0u;
                partition_8way_chunk(pass_elems, peer_pos, send_off, send_len);

                const uint64_t wseq_p = ++wire_op_seq_;
                const uint32_t slot_p = GpuDirectRingControl::slot_index_for_seq(wseq_p);
                if (!wait_for_local_tx_slot(slot_p)) return false;
                const size_t tx_p_off = layout_.tx_slot_offset(slot_p);
                if (send_len > 0u) {
                    std::memcpy(
                        slab_base_ + tx_p_off,
                        pass_in + send_off,
                        send_len * sizeof(float));
                }
                s16_host_osh_barrier();

                if (!post_one_to_one_striped(
                        slot_p,
                        wseq_p,
                        peer,
                        true,
                        tx_p_off,
                        layout_.rx_peer_offset(slot_p, my_rank_),
                        send_len * sizeof(float))) {
                    return false;
                }
                if (!wait_one_to_one_striped(
                        slot_p, wseq_p, peer, true, my_chunk_len * sizeof(float))) {
                    return false;
                }
                if (my_chunk_len > 0u) {
                    // XOR returns the credit immediately, so retain this shard.
                    auto& saved = scratch_island_a_f32_[peer_pos];
                    if (saved.size() < my_chunk_len) saved.resize(my_chunk_len);
                    std::memcpy(saved.data(), slab_base_ + layout_.rx_peer_offset(slot_p, peer),
                                my_chunk_len * sizeof(float));
                    island_chunks[peer_pos] = saved.data();
                }
                if (!release_rx_slot_credit(slot_p, peer, S16HcaRole::kSwitchRail0, wseq_p)) {
                    return false;
                }
            }
        }

        /* Hop 2: DIRECT_AR2 across 8 parallel 200GbE cross-island DAC links */
        const size_t direct_bytes = 3u * my_chunk_len * sizeof(float);
        const uint64_t wseq2 = ++wire_op_seq_;
        const uint32_t slot2 = GpuDirectRingControl::slot_index_for_seq(wseq2);
        if (!wait_for_local_tx_slot(slot2)) return false;
        const size_t tx2_off = layout_.tx_slot_offset(slot2);
        // Produce all three canonical subtrees directly in the registered TX slot.
        float* sub0 = reinterpret_cast<float*>(slab_base_ + tx2_off);
        float* sub1 = sub0 + my_chunk_len;
        float* sub2 = sub1 + my_chunk_len;
        if (my_chunk_len > 0u) {
            if (my_grp == 0u) {
                compute_island_a_canonical_subtrees(
                    island_chunks[7], island_chunks[6],
                    island_chunks[4], island_chunks[5],
                    island_chunks[3], island_chunks[2],
                    island_chunks[1], island_chunks[0],
                    sub0, sub1, sub2, my_chunk_len);
            } else {
                compute_island_b_canonical_subtrees(
                    island_chunks[6], island_chunks[7],
                    island_chunks[0], island_chunks[1],
                    island_chunks[2], island_chunks[3],
                    island_chunks[5], island_chunks[4],
                    sub0, sub1, sub2, my_chunk_len);
            }
        }

        s16_host_osh_barrier();

        if (!post_one_to_one_striped(
                slot2, wseq2, dp, false, tx2_off, layout_.rx_peer_offset(slot2, my_rank_), direct_bytes)) {
            return false;
        }
        if (!wait_one_to_one_striped(slot2, wseq2, dp, false, direct_bytes)) {
            return false;
        }

        if (my_chunk_len > 0u) {
            const float* rx2_f32 =
                reinterpret_cast<const float*>(slab_base_ + layout_.rx_peer_offset(slot2, dp));
            if (my_grp == 0u) {
                combine(
                    sub0, sub1, sub2,
                    rx2_f32, rx2_f32 + my_chunk_len, rx2_f32 + 2u * my_chunk_len,
                    pass_out + my_chunk_off, my_chunk_len);
            } else {
                combine(
                    rx2_f32, rx2_f32 + my_chunk_len, rx2_f32 + 2u * my_chunk_len,
                    sub0, sub1, sub2,
                    pass_out + my_chunk_off, my_chunk_len);
            }
        }
        if (!release_rx_slot_credit(slot2, dp, S16HcaRole::kDirectRail0, wseq2)) {
            return false;
        }

        /* Hop 3: SWITCH_AG8 */
        if (!use_xor_schedule) {
            const uint64_t wseq3 = ++wire_op_seq_;
            const uint32_t slot3 = GpuDirectRingControl::slot_index_for_seq(wseq3);
            if (!wait_for_local_tx_slot(slot3)) return false;
            const size_t tx3_off = layout_.tx_slot_offset(slot3);
            if (my_chunk_len > 0u) {
                std::memcpy(
                    slab_base_ + tx3_off,
                    pass_out + my_chunk_off,
                    my_chunk_len * sizeof(Out));
            }
            s16_host_osh_barrier();

            for (uint8_t dst_pos = 0u; dst_pos < 8u; ++dst_pos) {
                if (dst_pos == my_pos) continue;
                const uint32_t peer = topo_.rank_at(my_grp, dst_pos);
                if (!wait_for_tx_slot_credit(slot3, peer)) return false;
                const S16HcaRole rail = topo_.select_switch_multi_peer_hca(my_rank_, peer);
                if (!transport_post_write_with_flag(
                        peer,
                        rail,
                        tx3_off,
                        layout_.rx_peer_offset(slot3, my_rank_),
                        my_chunk_len * sizeof(Out),
                        peer_rx_flag_slab_offset(slot3, my_rank_, rail),
                        wseq3,
                        true,
                        nullptr)) {
                    return false;
                }
                last_sent_slot_seq_[slot3][peer] = wseq3;
            }
            for (uint8_t src_pos = 0u; src_pos < 8u; ++src_pos) {
                if (src_pos == my_pos) continue;
                size_t p_off = 0u, p_len = 0u;
                partition_8way_chunk(pass_elems, src_pos, p_off, p_len);
                const uint32_t peer = topo_.rank_at(my_grp, src_pos);
                const S16HcaRole expected_rail = topo_.select_switch_multi_peer_hca(peer, my_rank_);
                if (!wait_for_peer_rx_flag(slot3, peer, expected_rail, wseq3)) return false;
                note_peer_wire_seq(peer, wseq3);
                if (p_len > 0u) {
                    std::memcpy(
                        pass_out + p_off,
                        slab_base_ + layout_.rx_peer_offset(slot3, peer),
                        p_len * sizeof(Out));
                }
                if (!release_rx_slot_credit(slot3, peer, expected_rail, wseq3)) {
                    return false;
                }
            }
        } else {
            size_t shard_off = 0u;
            if (!reserve_xor_broadcast_source(shard_off)) return false;
            if (my_chunk_len > 0u) {
                std::memcpy(slab_base_ + shard_off, pass_out + my_chunk_off, my_chunk_len * sizeof(Out));
            }
            s16_host_osh_barrier();
            xor_7phase_ops_.fetch_add(1ULL, std::memory_order_relaxed);
            for (uint32_t phase = 1u; phase <= S16ClusterTopology::kK8XorPhases; ++phase) {
                const uint32_t peer = topo_.k8_xor_phase_peer_rank(my_rank_, phase);
                const uint8_t peer_pos = topo_.entry(peer).island_pos;
                size_t p_off = 0u, p_len = 0u;
                partition_8way_chunk(pass_elems, peer_pos, p_off, p_len);

                const uint64_t wseq_p = ++wire_op_seq_;
                const uint32_t slot_p = GpuDirectRingControl::slot_index_for_seq(wseq_p);
                if (!post_one_to_one_striped(
                        slot_p,
                        wseq_p,
                        peer,
                        true,
                        shard_off,
                        layout_.rx_peer_offset(slot_p, my_rank_),
                        my_chunk_len * sizeof(Out))) {
                    return false;
                }
                if (!wait_one_to_one_striped(
                        slot_p, wseq_p, peer, true, p_len * sizeof(Out))) {
                    return false;
                }
                if (p_len > 0u) {
                    std::memcpy(
                        pass_out + p_off,
                        slab_base_ + layout_.rx_peer_offset(slot_p, peer),
                        p_len * sizeof(Out));
                }
                if (!release_rx_slot_credit(slot_p, peer, S16HcaRole::kSwitchRail0, wseq_p)) {
                    return false;
                }
            }
        }

        pass_base += pass_elems;
    }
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
    note_data_plane_collective_sync();
    if (num_elems == 0u) return true;
    if (!local_partial || !out_reduced) return false;

    if (world_size_ == 1u) {
        if (out_reduced != local_partial) {
            std::memcpy(out_reduced, local_partial, num_elems * sizeof(bf16_t));
        }
        return true;
    }
    if (world_size_ != 16u) {
        std::vector<float> in_f32(num_elems), out_f32(num_elems);
        for (size_t i = 0u; i < num_elems; ++i) in_f32[i] = local_partial[i].to_float();
        if (!ar16_f32(seq, in_f32.data(), out_f32.data(), num_elems)) return false;
        for (size_t i = 0u; i < num_elems; ++i) out_reduced[i] = bf16_t::from_float(out_f32[i]);
        return true;
    }

    const size_t total_bf16_bytes = num_elems * sizeof(bf16_t);
    const uint32_t dp             = topo_.cross_island_direct_partner_rank(my_rank_);
    const uint8_t  my_grp         = topo_.entry(my_rank_).island_group;
    const uint8_t  my_pos         = topo_.entry(my_rank_).island_pos;

    /* ------------------------------------------------------------------------
     * Regime 1 (`total_bf16_bytes <= 64 KiB`, e.g. M=1..4 decode at H=7168 BF16):
     *   2-Hop `DIRECT_AR2 -> SWITCH_FULL_AR8` (transmits compact BF16 on wire,
     *   reduces all 16 ranks in FP32 via `canonical_tree_sum_f32_16` -> BF16 RNE!)
     * ------------------------------------------------------------------------ */
    if (total_bf16_bytes <= resolve_ar16_two_hop_max_bytes(transport_is_hardware_rdma()) &&
        2u * total_bf16_bytes <= layout_.tx_per_slot_bytes &&
        2u * total_bf16_bytes <= layout_.rx_per_peer_bytes)
    {
        const uint64_t wseq1 = ++wire_op_seq_;
        const uint32_t slot1 = GpuDirectRingControl::slot_index_for_seq(wseq1);
        if (!wait_for_local_tx_slot(slot1)) return false;
        const size_t tx1_off = layout_.tx_slot_offset(slot1);
        std::memcpy(slab_base_ + tx1_off, local_partial, total_bf16_bytes);
        s16_host_osh_barrier();

        if (!post_one_to_one_striped(
                slot1,
                wseq1,
                dp,
                false,
                tx1_off,
                layout_.rx_peer_offset(slot1, my_rank_),
                total_bf16_bytes)) {
            return false;
        }
        if (!wait_one_to_one_striped(slot1, wseq1, dp, false, total_bf16_bytes)) {
            return false;
        }

        const uint64_t wseq2 = ++wire_op_seq_;
        const uint32_t slot2 = GpuDirectRingControl::slot_index_for_seq(wseq2);
        if (!wait_for_local_tx_slot(slot2)) return false;
        const size_t tx2_off = layout_.tx_slot_offset(slot2);
        const size_t pair_bytes = 2u * total_bf16_bytes;

        std::memcpy(slab_base_ + tx2_off, local_partial, total_bf16_bytes);
        std::memcpy(
            slab_base_ + tx2_off + total_bf16_bytes,
            slab_base_ + layout_.rx_peer_offset(slot1, dp),
            total_bf16_bytes);
        s16_host_osh_barrier();

        if (!release_rx_slot_credit(slot1, dp, S16HcaRole::kDirectRail0, wseq1)) {
            return false;
        }

        for (uint8_t pos = 0u; pos < 8u; ++pos) {
            if (pos == my_pos) continue;
            const uint32_t peer = topo_.rank_at(my_grp, pos);
            if (!wait_for_tx_slot_credit(slot2, peer)) return false;
            const S16HcaRole rail = topo_.select_switch_multi_peer_hca(my_rank_, peer);
            if (!transport_post_write_with_flag(
                    peer,
                    rail,
                    tx2_off,
                    layout_.rx_peer_offset(slot2, my_rank_),
                    pair_bytes,
                    peer_rx_flag_slab_offset(slot2, my_rank_, rail),
                    wseq2,
                    true,
                    nullptr)) {
                return false;
            }
            last_sent_slot_seq_[slot2][peer] = wseq2;
        }

        std::array<const bf16_t*, 16> by_rank{};
        by_rank[my_rank_] = reinterpret_cast<const bf16_t*>(slab_base_ + tx2_off);
        by_rank[dp]       = reinterpret_cast<const bf16_t*>(slab_base_ + tx2_off + total_bf16_bytes);

        for (uint8_t pos = 0u; pos < 8u; ++pos) {
            if (pos == my_pos) continue;
            const uint32_t peer = topo_.rank_at(my_grp, pos);
            const S16HcaRole expected_rail = topo_.select_switch_multi_peer_hca(peer, my_rank_);
            if (!wait_for_peer_rx_flag(slot2, peer, expected_rail, wseq2)) return false;
            note_peer_wire_seq(peer, wseq2);

            const uint8_t* rx_pair = slab_base_ + layout_.rx_peer_offset(slot2, peer);
            const uint32_t peer_dp = topo_.cross_island_direct_partner_rank(peer);
            by_rank[peer]    = reinterpret_cast<const bf16_t*>(rx_pair);
            by_rank[peer_dp] = reinterpret_cast<const bf16_t*>(rx_pair + total_bf16_bytes);
        }

        reduce_16ranks_bf16_canonical(by_rank, out_reduced, num_elems);

        for (uint8_t pos = 0u; pos < 8u; ++pos) {
            if (pos == my_pos) continue;
            const uint32_t peer = topo_.rank_at(my_grp, pos);
            const S16HcaRole expected_rail = topo_.select_switch_multi_peer_hca(peer, my_rank_);
            if (!release_rx_slot_credit(slot2, peer, expected_rail, wseq2)) {
                return false;
            }
        }
        return true;
    }

    /* ------------------------------------------------------------------------
     * Regime 2 & 3 (`total_bf16_bytes > 64 KiB`):
     *   3-Hop `SWITCH_RS8 (BF16) -> DIRECT_AR2 (FP32 3-subtree) -> SWITCH_AG8 (BF16)`
     *   with 7-Phase K_8 XOR Conflict-Free Schedule when `total_bf16_bytes > 512 KiB`!
     *   Switch traffic = exact (7/4)*S BF16; output = 0-ULP `canonical_tree_sum_f32_16` -> BF16!
     * ------------------------------------------------------------------------ */
    const bool use_xor_schedule =
        (total_bf16_bytes > S16ClusterTopology::kXorPacingThresholdBytes);

    const size_t max_shard_by_direct =
        std::min(layout_.tx_per_slot_bytes, layout_.rx_per_peer_bytes) / (3u * sizeof(float));
    if (max_shard_by_direct == 0u) return false;
    size_t max_pass_elems = max_shard_by_direct * 8u;
    if (!use_xor_schedule) {
        max_pass_elems = std::min(max_pass_elems, layout_.tx_per_slot_bytes / sizeof(bf16_t));
    } else if (max_pass_elems >= 8u) {
        max_pass_elems = (max_pass_elems / 8u) * 8u;
    }
    if (max_pass_elems == 0u) return false;

    std::vector<bf16_t> alias_copy;
    const bf16_t* src_bf16 = local_partial;
    if (out_reduced == local_partial && num_elems > max_pass_elems) {
        alias_copy.assign(local_partial, local_partial + num_elems);
        src_bf16 = alias_copy.data();
    }

    size_t pass_base = 0u;
    while (pass_base < num_elems) {
        const size_t pass_elems = std::min(max_pass_elems, num_elems - pass_base);
        const bf16_t* pass_in   = src_bf16 + pass_base;
        bf16_t* pass_out        = out_reduced + pass_base;

        size_t my_chunk_off = 0u, my_chunk_len = 0u;
        partition_8way_chunk(pass_elems, my_pos, my_chunk_off, my_chunk_len);

        auto& island_chunks = scratch_island_a_f32_;
        for (uint8_t p = 0u; p < 8u; ++p) {
            if (island_chunks[p].size() < my_chunk_len) island_chunks[p].resize(my_chunk_len);
        }

        /* Hop 1: SWITCH_RS8 in BF16 (`7/8 * S` switch bytes!) */
        if (!use_xor_schedule) {
            const uint64_t wseq1 = ++wire_op_seq_;
            const uint32_t slot1 = GpuDirectRingControl::slot_index_for_seq(wseq1);
            if (!wait_for_local_tx_slot(slot1)) return false;
            const size_t tx1_off = layout_.tx_slot_offset(slot1);

            /* Stage and immediately post each peer's 1/8th shard (skipping my_pos!) so
             * PCIe DMA starts on peer 0 while remaining shards are staged. */
            for (uint8_t dst_pos = 0u; dst_pos < 8u; ++dst_pos) {
                if (dst_pos == my_pos) continue;
                size_t c_off = 0u, c_len = 0u;
                partition_8way_chunk(pass_elems, dst_pos, c_off, c_len);
                if (c_len > 0u) {
                    std::memcpy(
                        slab_base_ + tx1_off + c_off * sizeof(bf16_t),
                        pass_in + c_off,
                        c_len * sizeof(bf16_t));
                }
                s16_host_osh_barrier();
                const uint32_t peer = topo_.rank_at(my_grp, dst_pos);
                if (!wait_for_tx_slot_credit(slot1, peer)) return false;
                const S16HcaRole rail = topo_.select_switch_multi_peer_hca(my_rank_, peer);
                if (!transport_post_write_with_flag(
                        peer,
                        rail,
                        tx1_off + c_off * sizeof(bf16_t),
                        layout_.rx_peer_offset(slot1, my_rank_),
                        c_len * sizeof(bf16_t),
                        peer_rx_flag_slab_offset(slot1, my_rank_, rail),
                        wseq1,
                        true,
                        nullptr)) {
                    return false;
                }
                last_sent_slot_seq_[slot1][peer] = wseq1;
            }
            /* Overlap local BF16->FP32 conversion with Hop-1 RDMA switch flight */
            bf16_to_f32_span(pass_in + my_chunk_off, island_chunks[my_pos].data(), my_chunk_len);

            /* Convert each peer's BF16 shard as soon as its RDMA flag arrives (first-arrived order) */
            uint32_t rem_mask = static_cast<uint32_t>(0xFFu & ~(1u << my_pos));
            while (rem_mask != 0u) {
                bool progressed = false;
                for (uint8_t src_pos = 0u; src_pos < 8u; ++src_pos) {
                    if ((rem_mask & (1u << src_pos)) == 0u) continue;
                    const uint32_t peer = topo_.rank_at(my_grp, src_pos);
                    const S16HcaRole expected_rail = topo_.select_switch_multi_peer_hca(peer, my_rank_);
                    const uint64_t* flag_ptr = &ring_ctrl_->slots[slot1]
                        .peer_rx_flag[peer][static_cast<size_t>(expected_rail)].seq;
                    if (__atomic_load_n(flag_ptr, __ATOMIC_ACQUIRE) >= wseq1) {
                        s16_host_osh_barrier();
                        note_peer_wire_seq(peer, wseq1);
                        const bf16_t* rx_bf16 = reinterpret_cast<const bf16_t*>(
                            slab_base_ + layout_.rx_peer_offset(slot1, peer));
                        bf16_to_f32_span(rx_bf16, island_chunks[src_pos].data(), my_chunk_len);
                        rem_mask &= ~(1u << src_pos);
                        progressed = true;
                    }
                }
                if (!progressed) {
                    /* Fall back to bounded watchdog wait on the first still-pending peer */
                    const uint8_t first_pos = static_cast<uint8_t>(__builtin_ctz(rem_mask));
                    const uint32_t peer = topo_.rank_at(my_grp, first_pos);
                    const S16HcaRole expected_rail = topo_.select_switch_multi_peer_hca(peer, my_rank_);
                    if (!wait_for_peer_rx_flag(slot1, peer, expected_rail, wseq1)) return false;
                }
            }
        } else {
            /* 3-slot pipelined 7-phase K_8 XOR schedule: overlaps TX staging of phase p+1 and
             * BF16->FP32 conversion of phase p-1 with RDMA wire flight of phase p! */
            xor_7phase_ops_.fetch_add(1ULL, std::memory_order_relaxed);

            uint64_t wseq_cur = ++wire_op_seq_;
            uint32_t slot_cur = GpuDirectRingControl::slot_index_for_seq(wseq_cur);
            uint32_t peer_cur = topo_.k8_xor_phase_peer_rank(my_rank_, 1u);
            size_t send_off_cur = 0u, send_len_cur = 0u;
            partition_8way_chunk(pass_elems, topo_.entry(peer_cur).island_pos, send_off_cur, send_len_cur);
            if (!wait_for_local_tx_slot(slot_cur)) return false;
            if (send_len_cur > 0u) {
                std::memcpy(
                    slab_base_ + layout_.tx_slot_offset(slot_cur),
                    pass_in + send_off_cur,
                    send_len_cur * sizeof(bf16_t));
            }
            s16_host_osh_barrier();
            if (!post_one_to_one_striped(
                    slot_cur,
                    wseq_cur,
                    peer_cur,
                    true,
                    layout_.tx_slot_offset(slot_cur),
                    layout_.rx_peer_offset(slot_cur, my_rank_),
                    send_len_cur * sizeof(bf16_t))) {
                return false;
            }
            /* Convert local chunk while Phase 1 is in flight */
            bf16_to_f32_span(pass_in + my_chunk_off, island_chunks[my_pos].data(), my_chunk_len);

            uint64_t wseq_prev = 0ULL;
            uint32_t slot_prev = 0u;
            uint32_t peer_prev = 0u;

            for (uint32_t phase = 1u; phase <= S16ClusterTopology::kK8XorPhases; ++phase) {
                uint64_t wseq_nxt = 0ULL;
                uint32_t slot_nxt = 0u;
                uint32_t peer_nxt = 0u;
                size_t send_off_nxt = 0u, send_len_nxt = 0u;

                if (phase < S16ClusterTopology::kK8XorPhases) {
                    wseq_nxt = ++wire_op_seq_;
                    slot_nxt = GpuDirectRingControl::slot_index_for_seq(wseq_nxt);
                    peer_nxt = topo_.k8_xor_phase_peer_rank(my_rank_, phase + 1u);
                    partition_8way_chunk(
                        pass_elems, topo_.entry(peer_nxt).island_pos, send_off_nxt, send_len_nxt);
                    if (!wait_for_local_tx_slot(slot_nxt)) return false;
                    if (send_len_nxt > 0u) {
                        std::memcpy(
                            slab_base_ + layout_.tx_slot_offset(slot_nxt),
                            pass_in + send_off_nxt,
                            send_len_nxt * sizeof(bf16_t));
                    }
                    s16_host_osh_barrier();
                }

                if (phase > 1u) {
                    const uint8_t prev_pos = topo_.entry(peer_prev).island_pos;
                    const bf16_t* rx_bf16 = reinterpret_cast<const bf16_t*>(
                        slab_base_ + layout_.rx_peer_offset(slot_prev, peer_prev));
                    bf16_to_f32_span(rx_bf16, island_chunks[prev_pos].data(), my_chunk_len);
                    if (!release_rx_slot_credit(
                            slot_prev,
                            peer_prev,
                            topo_.select_switch_multi_peer_hca(peer_prev, my_rank_),
                            wseq_prev)) {
                        return false;
                    }
                }

                if (!wait_one_to_one_striped(
                        slot_cur, wseq_cur, peer_cur, true, my_chunk_len * sizeof(bf16_t))) {
                    return false;
                }

                if (phase < S16ClusterTopology::kK8XorPhases) {
                    if (!post_one_to_one_striped(
                            slot_nxt,
                            wseq_nxt,
                            peer_nxt,
                            true,
                            layout_.tx_slot_offset(slot_nxt),
                            layout_.rx_peer_offset(slot_nxt, my_rank_),
                            send_len_nxt * sizeof(bf16_t))) {
                        return false;
                    }
                }

                wseq_prev = wseq_cur;
                slot_prev = slot_cur;
                peer_prev = peer_cur;
                wseq_cur  = wseq_nxt;
                slot_cur  = slot_nxt;
                peer_cur  = peer_nxt;
            }

            const uint8_t last_pos = topo_.entry(peer_prev).island_pos;
            const bf16_t* rx_last = reinterpret_cast<const bf16_t*>(
                slab_base_ + layout_.rx_peer_offset(slot_prev, peer_prev));
            bf16_to_f32_span(rx_last, island_chunks[last_pos].data(), my_chunk_len);
            if (!release_rx_slot_credit(
                    slot_prev,
                    peer_prev,
                    topo_.select_switch_multi_peer_hca(peer_prev, my_rank_),
                    wseq_prev)) {
                return false;
            }
        }

        /* Hop 2: DIRECT_AR2 (0-ULP FP32 canonical subtree exchange -> BF16 RNE) */
        for (size_t s = 0u; s < 3u; ++s) {
            if (scratch_sub_f32_[s].size() < my_chunk_len) scratch_sub_f32_[s].resize(my_chunk_len);
        }
        auto& sub0 = scratch_sub_f32_[0];
        auto& sub1 = scratch_sub_f32_[1];
        auto& sub2 = scratch_sub_f32_[2];
        if (my_chunk_len > 0u) {
            if (my_grp == 0u) {
                compute_island_a_canonical_subtrees(
                    island_chunks[7].data(), island_chunks[6].data(),
                    island_chunks[4].data(), island_chunks[5].data(),
                    island_chunks[3].data(), island_chunks[2].data(),
                    island_chunks[1].data(), island_chunks[0].data(),
                    sub0.data(), sub1.data(), sub2.data(), my_chunk_len);
            } else {
                compute_island_b_canonical_subtrees(
                    island_chunks[6].data(), island_chunks[7].data(),
                    island_chunks[0].data(), island_chunks[1].data(),
                    island_chunks[2].data(), island_chunks[3].data(),
                    island_chunks[5].data(), island_chunks[4].data(),
                    sub0.data(), sub1.data(), sub2.data(), my_chunk_len);
            }
        }

        const size_t direct_bytes = 3u * my_chunk_len * sizeof(float);
        const uint64_t wseq2 = ++wire_op_seq_;
        const uint32_t slot2 = GpuDirectRingControl::slot_index_for_seq(wseq2);
        if (!wait_for_local_tx_slot(slot2)) return false;
        const size_t tx2_off = layout_.tx_slot_offset(slot2);
        if (my_chunk_len > 0u) {
            float* tx2_f32 = reinterpret_cast<float*>(slab_base_ + tx2_off);
            std::memcpy(tx2_f32,                     sub0.data(), my_chunk_len * sizeof(float));
            std::memcpy(tx2_f32 + my_chunk_len,      sub1.data(), my_chunk_len * sizeof(float));
            std::memcpy(tx2_f32 + 2u * my_chunk_len, sub2.data(), my_chunk_len * sizeof(float));
        }
        s16_host_osh_barrier();

        if (!post_one_to_one_striped(
                slot2, wseq2, dp, false, tx2_off, layout_.rx_peer_offset(slot2, my_rank_), direct_bytes)) {
            return false;
        }
        if (!wait_one_to_one_striped(slot2, wseq2, dp, false, direct_bytes)) {
            return false;
        }

        if (my_chunk_len > 0u) {
            const float* rx2_f32 =
                reinterpret_cast<const float*>(slab_base_ + layout_.rx_peer_offset(slot2, dp));
            if (my_grp == 0u) {
                combine_canonical_island_subtrees_to_bf16(
                    sub0.data(), sub1.data(), sub2.data(),
                    rx2_f32, rx2_f32 + my_chunk_len, rx2_f32 + 2u * my_chunk_len,
                    pass_out + my_chunk_off, my_chunk_len);
            } else {
                combine_canonical_island_subtrees_to_bf16(
                    rx2_f32, rx2_f32 + my_chunk_len, rx2_f32 + 2u * my_chunk_len,
                    sub0.data(), sub1.data(), sub2.data(),
                    pass_out + my_chunk_off, my_chunk_len);
            }
        }
        if (!release_rx_slot_credit(slot2, dp, S16HcaRole::kDirectRail0, wseq2)) {
            return false;
        }

        /* Hop 3: SWITCH_AG8 in BF16 (`7/8 * S` switch bytes!) */
        if (!use_xor_schedule) {
            const uint64_t wseq3 = ++wire_op_seq_;
            const uint32_t slot3 = GpuDirectRingControl::slot_index_for_seq(wseq3);
            if (!wait_for_local_tx_slot(slot3)) return false;
            const size_t tx3_off = layout_.tx_slot_offset(slot3);
            if (my_chunk_len > 0u) {
                std::memcpy(
                    slab_base_ + tx3_off,
                    pass_out + my_chunk_off,
                    my_chunk_len * sizeof(bf16_t));
            }
            s16_host_osh_barrier();

            for (uint8_t dst_pos = 0u; dst_pos < 8u; ++dst_pos) {
                if (dst_pos == my_pos) continue;
                const uint32_t peer = topo_.rank_at(my_grp, dst_pos);
                if (!wait_for_tx_slot_credit(slot3, peer)) return false;
                const S16HcaRole rail = topo_.select_switch_multi_peer_hca(my_rank_, peer);
                if (!transport_post_write_with_flag(
                        peer,
                        rail,
                        tx3_off,
                        layout_.rx_peer_offset(slot3, my_rank_),
                        my_chunk_len * sizeof(bf16_t),
                        peer_rx_flag_slab_offset(slot3, my_rank_, rail),
                        wseq3,
                        true,
                        nullptr)) {
                    return false;
                }
                last_sent_slot_seq_[slot3][peer] = wseq3;
            }
            uint32_t rem_mask = static_cast<uint32_t>(0xFFu & ~(1u << my_pos));
            while (rem_mask != 0u) {
                bool progressed = false;
                for (uint8_t src_pos = 0u; src_pos < 8u; ++src_pos) {
                    if ((rem_mask & (1u << src_pos)) == 0u) continue;
                    const uint32_t peer = topo_.rank_at(my_grp, src_pos);
                    const S16HcaRole expected_rail = topo_.select_switch_multi_peer_hca(peer, my_rank_);
                    const uint64_t* flag_ptr = &ring_ctrl_->slots[slot3]
                        .peer_rx_flag[peer][static_cast<size_t>(expected_rail)].seq;
                    if (__atomic_load_n(flag_ptr, __ATOMIC_ACQUIRE) >= wseq3) {
                        s16_host_osh_barrier();
                        note_peer_wire_seq(peer, wseq3);
                        size_t p_off = 0u, p_len = 0u;
                        partition_8way_chunk(pass_elems, src_pos, p_off, p_len);
                        if (p_len > 0u) {
                            std::memcpy(
                                pass_out + p_off,
                                slab_base_ + layout_.rx_peer_offset(slot3, peer),
                                p_len * sizeof(bf16_t));
                        }
                        if (!release_rx_slot_credit(slot3, peer, expected_rail, wseq3)) {
                            return false;
                        }
                        rem_mask &= ~(1u << src_pos);
                        progressed = true;
                    }
                }
                if (!progressed) {
                    const uint8_t first_pos = static_cast<uint8_t>(__builtin_ctz(rem_mask));
                    const uint32_t peer = topo_.rank_at(my_grp, first_pos);
                    const S16HcaRole expected_rail = topo_.select_switch_multi_peer_hca(peer, my_rank_);
                    if (!wait_for_peer_rx_flag(slot3, peer, expected_rail, wseq3)) return false;
                }
            }
        } else {
            /* 3-slot pipelined 7-phase K_8 XOR AG8: stage my_chunk into all 3 TX slots lazily
             * (identical payload across all 7 phases!) and overlap RX copy with next phase flight! */
            xor_7phase_ops_.fetch_add(1ULL, std::memory_order_relaxed);
            bool slot_staged[kGpuDirectRingSlots] = {false, false, false};

            uint64_t wseq_cur = ++wire_op_seq_;
            uint32_t slot_cur = GpuDirectRingControl::slot_index_for_seq(wseq_cur);
            uint32_t peer_cur = topo_.k8_xor_phase_peer_rank(my_rank_, 1u);
            if (!wait_for_local_tx_slot(slot_cur)) return false;
            if (my_chunk_len > 0u) {
                std::memcpy(
                    slab_base_ + layout_.tx_slot_offset(slot_cur),
                    pass_out + my_chunk_off,
                    my_chunk_len * sizeof(bf16_t));
            }
            slot_staged[slot_cur] = true;
            s16_host_osh_barrier();
            if (!post_one_to_one_striped(
                    slot_cur,
                    wseq_cur,
                    peer_cur,
                    true,
                    layout_.tx_slot_offset(slot_cur),
                    layout_.rx_peer_offset(slot_cur, my_rank_),
                    my_chunk_len * sizeof(bf16_t))) {
                return false;
            }

            uint64_t wseq_prev = 0ULL;
            uint32_t slot_prev = 0u;
            uint32_t peer_prev = 0u;

            for (uint32_t phase = 1u; phase <= S16ClusterTopology::kK8XorPhases; ++phase) {
                uint64_t wseq_nxt = 0ULL;
                uint32_t slot_nxt = 0u;
                uint32_t peer_nxt = 0u;

                if (phase < S16ClusterTopology::kK8XorPhases) {
                    wseq_nxt = ++wire_op_seq_;
                    slot_nxt = GpuDirectRingControl::slot_index_for_seq(wseq_nxt);
                    peer_nxt = topo_.k8_xor_phase_peer_rank(my_rank_, phase + 1u);
                    if (!slot_staged[slot_nxt]) {
                        if (!wait_for_local_tx_slot(slot_nxt)) return false;
                        if (my_chunk_len > 0u) {
                            std::memcpy(
                                slab_base_ + layout_.tx_slot_offset(slot_nxt),
                                pass_out + my_chunk_off,
                                my_chunk_len * sizeof(bf16_t));
                        }
                        slot_staged[slot_nxt] = true;
                        s16_host_osh_barrier();
                    }
                }

                if (phase > 1u) {
                    size_t prev_off = 0u, prev_len = 0u;
                    partition_8way_chunk(
                        pass_elems, topo_.entry(peer_prev).island_pos, prev_off, prev_len);
                    if (prev_len > 0u) {
                        std::memcpy(
                            pass_out + prev_off,
                            slab_base_ + layout_.rx_peer_offset(slot_prev, peer_prev),
                            prev_len * sizeof(bf16_t));
                    }
                    if (!release_rx_slot_credit(
                            slot_prev,
                            peer_prev,
                            topo_.select_switch_multi_peer_hca(peer_prev, my_rank_),
                            wseq_prev)) {
                        return false;
                    }
                }

                size_t cur_off = 0u, cur_len = 0u;
                partition_8way_chunk(
                    pass_elems, topo_.entry(peer_cur).island_pos, cur_off, cur_len);
                if (!wait_one_to_one_striped(
                        slot_cur, wseq_cur, peer_cur, true, cur_len * sizeof(bf16_t))) {
                    return false;
                }

                if (phase < S16ClusterTopology::kK8XorPhases) {
                    if (!post_one_to_one_striped(
                            slot_nxt,
                            wseq_nxt,
                            peer_nxt,
                            true,
                            layout_.tx_slot_offset(slot_nxt),
                            layout_.rx_peer_offset(slot_nxt, my_rank_),
                            my_chunk_len * sizeof(bf16_t))) {
                        return false;
                    }
                }

                wseq_prev = wseq_cur;
                slot_prev = slot_cur;
                peer_prev = peer_cur;
                wseq_cur  = wseq_nxt;
                slot_cur  = slot_nxt;
                peer_cur  = peer_nxt;
            }

            size_t last_off = 0u, last_len = 0u;
            partition_8way_chunk(
                pass_elems, topo_.entry(peer_prev).island_pos, last_off, last_len);
            if (last_len > 0u) {
                std::memcpy(
                    pass_out + last_off,
                    slab_base_ + layout_.rx_peer_offset(slot_prev, peer_prev),
                    last_len * sizeof(bf16_t));
            }
            if (!release_rx_slot_credit(
                    slot_prev,
                    peer_prev,
                    topo_.select_switch_multi_peer_hca(peer_prev, my_rank_),
                    wseq_prev)) {
                return false;
            }
        }

        pass_base += pass_elems;
    }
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
    note_data_plane_collective_sync();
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
    const uint64_t wseq1 = ++wire_op_seq_;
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
        const uint64_t wseq_p = ++wire_op_seq_;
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
    note_data_plane_collective_sync();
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
        const uint64_t wseq_p = ++wire_op_seq_;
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
    const uint64_t wseq2 = ++wire_op_seq_;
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

    return accumulate_canonical_f32(local_arrivals);
}

/* ============================================================================
 * 8. 1-Hop Intra-Switch 8-Way `OwnerCache` Gather & Scatter (0 Cross-Island Bytes!)
 *
 * Slot Ordering Convention:
 *   `out_owner_joined_8x` and `owner_out_8x` index the 8 intra-switch slices by
 *   `island_pos in 0..7` (`slice p` <-> `topo.rank_at(island_group, p)`).
 * ============================================================================ */

bool K2K8BaseFabric::owner_cache_gather_queries(
    uint64_t seq,
    uint32_t mla_ordinal,
    const void* local_q_slice,
    size_t slice_bytes,
    void* out_owner_joined_8x)
{
    (void)seq;
    if (!base_ready_.load(std::memory_order_acquire) || check_fault_latched()) return false;
    note_data_plane_collective_sync();
    if (slice_bytes == 0u) return true;
    if (!local_q_slice) return false;

    if (world_size_ == 1u) {
        if (!out_owner_joined_8x) return false;
        std::memcpy(out_owner_joined_8x, local_q_slice, slice_bytes);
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
        std::memcpy(owner_dst + static_cast<size_t>(my_pos) * slice_bytes, src_bytes, slice_bytes);
    }

    const size_t max_chunk = std::min(layout_.tx_per_slot_bytes, layout_.rx_per_peer_bytes);
    if (max_chunk == 0u) return false;

    size_t done = 0u;
    while (done < slice_bytes) {
        const size_t chunk = std::min(max_chunk, slice_bytes - done);
        const uint64_t wseq = ++wire_op_seq_;
        const uint32_t slot = GpuDirectRingControl::slot_index_for_seq(wseq);

        if (!is_owner) {
            if (!wait_for_local_tx_slot(slot)) return false;
            const size_t tx_off = layout_.tx_slot_offset(slot);
            std::memcpy(slab_base_ + tx_off, src_bytes + done, chunk);
            s16_host_osh_barrier();

            if (!wait_for_tx_slot_credit(slot, owner_rnk)) return false;
            const S16HcaRole rail = topo_.select_switch_multi_peer_hca(my_rank_, owner_rnk);
            if (!transport_post_write_with_flag(
                    owner_rnk,
                    rail,
                    tx_off,
                    layout_.rx_peer_offset(slot, my_rank_),
                    chunk,
                    peer_rx_flag_slab_offset(slot, my_rank_, rail),
                    wseq,
                    true,
                    nullptr)) {
                return false;
            }
            last_sent_slot_seq_[slot][owner_rnk] = wseq;
        } else {
            for (uint8_t src_pos = 0u; src_pos < 8u; ++src_pos) {
                if (src_pos == my_pos) continue;
                const uint32_t peer = topo_.rank_at(my_grp, src_pos);
                const S16HcaRole expected_rail =
                    topo_.select_switch_multi_peer_hca(peer, my_rank_);
                if (!wait_for_peer_rx_flag(slot, peer, expected_rail, wseq)) return false;
                note_peer_wire_seq(peer, wseq);
                std::memcpy(
                    owner_dst + static_cast<size_t>(src_pos) * slice_bytes + done,
                    slab_base_ + layout_.rx_peer_offset(slot, peer),
                    chunk);
                if (!release_rx_slot_credit(slot, peer, expected_rail, wseq)) {
                    return false;
                }
            }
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
    note_data_plane_collective_sync();
    if (slice_bytes == 0u) return true;
    if (!out_local_o_slice) return false;

    if (world_size_ == 1u) {
        if (!owner_out_8x) return false;
        std::memcpy(out_local_o_slice, owner_out_8x, slice_bytes);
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

    if (is_owner) {
        std::memcpy(local_dst, owner_src + static_cast<size_t>(my_pos) * slice_bytes, slice_bytes);
    }

    const size_t max_chunk =
        std::min(layout_.tx_per_slot_bytes / 8u, layout_.rx_per_peer_bytes);
    if (max_chunk == 0u) return false;

    size_t done = 0u;
    while (done < slice_bytes) {
        const size_t chunk = std::min(max_chunk, slice_bytes - done);
        const uint64_t wseq = ++wire_op_seq_;
        const uint32_t slot = GpuDirectRingControl::slot_index_for_seq(wseq);

        if (is_owner) {
            if (!wait_for_local_tx_slot(slot)) return false;
            const size_t tx_base = layout_.tx_slot_offset(slot);
            for (uint8_t dst_pos = 0u; dst_pos < 8u; ++dst_pos) {
                if (dst_pos == my_pos) continue;
                std::memcpy(
                    slab_base_ + tx_base + static_cast<size_t>(dst_pos) * chunk,
                    owner_src + static_cast<size_t>(dst_pos) * slice_bytes + done,
                    chunk);
            }
            s16_host_osh_barrier();

            for (uint8_t dst_pos = 0u; dst_pos < 8u; ++dst_pos) {
                if (dst_pos == my_pos) continue;
                const uint32_t peer = topo_.rank_at(my_grp, dst_pos);
                if (!wait_for_tx_slot_credit(slot, peer)) return false;
                const S16HcaRole rail = topo_.select_switch_multi_peer_hca(my_rank_, peer);
                if (!transport_post_write_with_flag(
                        peer,
                        rail,
                        tx_base + static_cast<size_t>(dst_pos) * chunk,
                        layout_.rx_peer_offset(slot, my_rank_),
                        chunk,
                        peer_rx_flag_slab_offset(slot, my_rank_, rail),
                        wseq,
                        true,
                        nullptr)) {
                    return false;
                }
                last_sent_slot_seq_[slot][peer] = wseq;
            }
        } else {
            const S16HcaRole expected_rail =
                topo_.select_switch_multi_peer_hca(owner_rnk, my_rank_);
            if (!wait_for_peer_rx_flag(slot, owner_rnk, expected_rail, wseq)) return false;
            note_peer_wire_seq(owner_rnk, wseq);
            std::memcpy(
                local_dst + done,
                slab_base_ + layout_.rx_peer_offset(slot, owner_rnk),
                chunk);
            if (!release_rx_slot_credit(slot, owner_rnk, expected_rail, wseq)) {
                return false;
            }
        }
        done += chunk;
    }
    return true;
}

} // namespace s16
