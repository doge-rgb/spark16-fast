#ifndef S16_RDMA_HPP_
#define S16_RDMA_HPP_

#include <array>
#include <cstddef>
#include <cstdint>
#include <memory>
#include <string>

#include "s16_config.h"
#include "s16_ctrl_wire.hpp"
#include "s16_topo.hpp"
#include "s16_types.hpp"

namespace s16 {

/* ============================================================================
 * 1. 3-Slot Coherent HOST_NUMA GpuDirectRingControl Layout (GB10 Direct-MR)
 *
 * GB10 Silicon Safety Rule:
 *   GPU kernels MUST NEVER write ConnectX-7 MMIO UAR doorbells directly inside
 *   captured CUDA Graphs. Instead:
 *   - Producer GPU kernel writes TX payload into coherent HOST_NUMA slab, then
 *     publishes gpu_ready_seq via __threadfence_system() + st.release.sys.global.u64.
 *   - Pinned Grace ARM64 CPU proxy polls gpu_ready_seq (__ATOMIC_ACQUIRE) and posts
 *     lockless Thread-Domain (ibv_alloc_td + ibv_create_qp_ex) chained WRs:
 *       WR#1: RDMA_WRITE payload -> remote rx_buf
 *       WR#2: RDMA_WRITE 8B seq (inline when supported) -> remote peer_rx_flag[src][rail]
 *   - Consumer GPU kernel polls peer_rx_flag (ld.acquire.sys.global.u64) with
 *     bounded timeout latch and reads payload via __ldcv (L1-bypass coherent load).
 * ============================================================================ */

inline constexpr uint32_t kGpuDirectRingSlots = 3u;
inline constexpr uint32_t kMaxFabricPeers     = 16u;
inline constexpr uint32_t kMaxHcaRails        = 4u; /* sw_r0, sw_r1, dr_r0, dr_r1 */
inline constexpr uint32_t kMaxWormholeWaves   = 4u;
inline constexpr uint64_t kDefaultRingTimeoutNs = 5000000000ULL; /* 5.0 s bounded watchdog */

/* Dedicated 64-byte cacheline-isolated 64-bit monotonic sequence flag cell */
struct alignas(64) GpuDirectSeqCell {
    uint64_t seq;
    uint8_t  pad[56];
};
static_assert(sizeof(GpuDirectSeqCell) == 64, "GpuDirectSeqCell must occupy one 64B cacheline");
static_assert(alignof(GpuDirectSeqCell) == 64, "GpuDirectSeqCell must be 64B aligned");

enum class RingFaultStatus : uint32_t {
    kOk             = 0u,
    kTimeout        = 1u,
    kIbvWcError     = 2u,
    kLinkDown       = 3u,
    kLayoutMismatch = 4u,
    kShutdown       = 5u,
    kCtrlOverrun    = 6u
};

struct alignas(64) GpuDirectFaultLatch {
    uint32_t status;       /* RingFaultStatus */
    uint32_t fault_rank;   /* Peer rank or local rank triggering latch */
    uint32_t fault_rail;   /* S16HcaRole 0..3 */
    uint32_t vendor_err;   /* mlx5 ibv_wc::vendor_err if applicable */
    uint64_t fault_seq;    /* Sequence number active at fault */
    uint64_t timeout_ns;   /* Configured GPU/CPU watchdog timeout in nanoseconds */
    uint32_t fault_claimed; /* Atomic ownership shared by CPU and GPU watchdogs */
    uint32_t wc_status;
    uint64_t wr_id;
    uint32_t qp_num;
    uint8_t  pad[12];
};
static_assert(sizeof(GpuDirectFaultLatch) == 64, "GpuDirectFaultLatch must be 64 bytes");

struct alignas(64) GpuDirectRingSlot {
    /* GPU -> local CPU proxy doorbells (full step + 2/4-wave Wormhole cut-through) */
    GpuDirectSeqCell gpu_ready_seq;
    GpuDirectSeqCell gpu_wave_ready_seq[kMaxWormholeWaves];

    /* Remote ConnectX-7 NIC -> local HOST_NUMA inline 8B RDMA_WRITE targets */
    GpuDirectSeqCell peer_rx_flag[kMaxFabricPeers][kMaxHcaRails];

    /* Local CPU proxy -> local GPU consumer aggregated completion flag */
    GpuDirectSeqCell proxy_done_seq;

    /* Local GPU consumer -> sender 3-slot backpressure release markers */
    GpuDirectSeqCell rx_consumed_seq[kMaxFabricPeers];
};
static_assert((sizeof(GpuDirectRingSlot) % 64u) == 0u, "GpuDirectRingSlot must be 64B multiple");

struct alignas(64) GpuDirectRingControl {
    uint64_t            magic;         /* 0x53313652494E4731ULL ("S16RING1") */
    uint32_t            world_size;
    uint32_t            my_rank;
    uint64_t            slot_tx_bytes;
    uint64_t            slot_rx_peer_bytes;
    uint8_t             hdr_pad[32];
    GpuDirectFaultLatch fault;
    GpuDirectRingSlot   slots[kGpuDirectRingSlots];

    static constexpr uint64_t kMagic = 0x53313652494E4731ULL;
    static constexpr uint32_t slot_index_for_seq(uint64_t seq) noexcept {
        return static_cast<uint32_t>((seq - 1ULL) % kGpuDirectRingSlots);
    }
};
static_assert((sizeof(GpuDirectRingControl) % 64u) == 0u, "GpuDirectRingControl must be 64B multiple");

/* ============================================================================
 * 2. One-Sided RDMA Control Ring & Deterministic Direct-MR Slab Offset Planner
 * ============================================================================ */

struct RdmaCtrlRingConfig {
    static constexpr uint32_t kNumSlots          = 64u;
    static constexpr size_t   kSlotBytes         = 327680u; /* 320 KiB per control slot */
    static constexpr size_t   kInlineMaxBytes    = S16ClusterTopology::kMaxBlueFlameInlineBytes;
    static constexpr uint32_t kCreditWindow      = 48u;     /* Replenished by ACKs or 16-rank sync */
    static constexpr size_t   kTotalRingBytes    = static_cast<size_t>(kNumSlots) * kSlotBytes; /* 20 MiB */
};

struct RdmaCtrlCreditState {
    uint64_t next_tx_seq = 1ULL;
    uint64_t acked_seq   = 0ULL;

    constexpr bool can_post() const noexcept {
        return (next_tx_seq - acked_seq) <= RdmaCtrlRingConfig::kCreditWindow;
    }
    constexpr uint32_t allocate_slot(uint64_t& out_seq) noexcept {
        out_seq = next_tx_seq++;
        return static_cast<uint32_t>((out_seq - 1ULL) % RdmaCtrlRingConfig::kNumSlots);
    }
    /* Only a successful, nonempty 16-rank exchange proves prior frames were consumed. */
    constexpr void note_collective_sync() noexcept {
        if (next_tx_seq > 1ULL) {
            acked_seq = next_tx_seq - 1ULL;
        }
    }
};

struct alignas(64) DirectRelayHeader {
    uint64_t remote_data_off;
    uint64_t data_bytes;
    uint64_t remote_flag_off;
    uint64_t flag_seq_val;
    uint32_t dst_final_rank;
    uint32_t rail_sub;
    uint64_t relay_seq;
    uint8_t  pad[16];
};
static_assert(sizeof(DirectRelayHeader) == 64u, "DirectRelayHeader must be 64B");

struct DirectRelayConfig {
    static constexpr uint32_t kRingSlots = 8u;
    static constexpr uint32_t kNumBanks  = 5u; /* 0:hop1_tx, 1:rx_sw, 2:hop2_tx, 3:rx_dr, 4:hop3_tx */
};

struct alignas(64) DirectRelayControl {
    GpuDirectSeqCell rx_from_sw_ready[DirectRelayConfig::kRingSlots];
    GpuDirectSeqCell rx_from_dr_ready[DirectRelayConfig::kRingSlots];
    GpuDirectSeqCell sw_hop1_acked_seq;
    GpuDirectSeqCell dr_hop2_acked_seq;
};
static_assert((sizeof(DirectRelayControl) % 64u) == 0u, "DirectRelayControl must be 64B multiple");

struct DirectSlabLayout {
    size_t control_offset;
    size_t control_bytes;
    size_t tx_base_offset;
    size_t tx_per_slot_bytes;
    size_t rx_base_offset;
    size_t rx_per_peer_bytes;
    size_t rx_per_slot_bytes;
    size_t ctrl_ring_offset;
    size_t ctrl_ring_bytes;
    size_t relay_ctrl_offset;
    size_t relay_ctrl_bytes;
    size_t relay_buf_offset;
    size_t relay_slot_stride;
    // GPU producers and consumers may exchange BF16 directly through
    // these disjoint registered planes. Ring and relay storage stays private.
    size_t reduce_tx_offset;
    size_t reduce_rx_offset;
    size_t reduce_plane_bytes;
    size_t total_slab_bytes;

    static constexpr size_t align_up(size_t v, size_t a) noexcept {
        return ((v + a - 1u) / a) * a;
    }

    static constexpr DirectSlabLayout compute(
        uint32_t world_size,
        size_t max_collective_payload_bytes,
        size_t reduce_bytes = 0u) noexcept
    {
        DirectSlabLayout L{};
        const size_t aligned_payload = align_up(max_collective_payload_bytes, 4096u);
        L.control_offset    = 0u;
        L.control_bytes     = align_up(sizeof(GpuDirectRingControl), 4096u);

        L.tx_base_offset    = L.control_offset + L.control_bytes;
        L.tx_per_slot_bytes = aligned_payload;
        const size_t tx_total = L.tx_per_slot_bytes * kGpuDirectRingSlots;

        L.rx_base_offset    = L.tx_base_offset + tx_total;
        L.rx_per_peer_bytes = aligned_payload;
        L.rx_per_slot_bytes = L.rx_per_peer_bytes * static_cast<size_t>(world_size);
        const size_t rx_total = L.rx_per_slot_bytes * kGpuDirectRingSlots;

        L.ctrl_ring_offset  = L.rx_base_offset + rx_total;
        L.ctrl_ring_bytes   = RdmaCtrlRingConfig::kTotalRingBytes;

        L.relay_ctrl_offset = align_up(L.ctrl_ring_offset + L.ctrl_ring_bytes, 4096u);
        L.relay_ctrl_bytes  = align_up(sizeof(DirectRelayControl), 4096u);
        L.relay_buf_offset  = L.relay_ctrl_offset + L.relay_ctrl_bytes;
        L.relay_slot_stride = align_up(aligned_payload + sizeof(DirectRelayHeader), 4096u);
        const size_t relay_total =
            static_cast<size_t>(DirectRelayConfig::kNumBanks) *
            static_cast<size_t>(DirectRelayConfig::kRingSlots) * L.relay_slot_stride;

        /* Align full slab to 2 MiB CUDA VMM HOST_NUMA granularity */
        L.reduce_tx_offset   = L.relay_buf_offset + relay_total;
        L.reduce_plane_bytes = align_up(reduce_bytes, 4096u);
        L.reduce_rx_offset   = L.reduce_tx_offset + L.reduce_plane_bytes;
        L.total_slab_bytes   = align_up(L.reduce_rx_offset + L.reduce_plane_bytes, 2097152u);
        return L;
    }

    constexpr size_t relay_bank_slot_offset(uint32_t bank, uint32_t slot_idx) const noexcept {
        return relay_buf_offset +
               (static_cast<size_t>(bank) * DirectRelayConfig::kRingSlots +
                static_cast<size_t>(slot_idx % DirectRelayConfig::kRingSlots)) *
                   relay_slot_stride;
    }

    constexpr size_t tx_slot_offset(uint32_t slot_idx) const noexcept {
        return tx_base_offset + static_cast<size_t>(slot_idx) * tx_per_slot_bytes;
    }

    constexpr size_t rx_peer_offset(uint32_t slot_idx, uint32_t src_peer_rank) const noexcept {
        return rx_base_offset +
               static_cast<size_t>(slot_idx) * rx_per_slot_bytes +
               static_cast<size_t>(src_peer_rank) * rx_per_peer_bytes;
    }

    // SP16 reserves the first 1/16 of RX for the local RS result. A
    // compressed gather can land directly in the remainder of that plane.
    constexpr size_t sp_gather_offset() const noexcept {
        return reduce_rx_offset + reduce_plane_bytes / 16u;
    }
    constexpr bool can_gather_sp(size_t shard_bytes, size_t byte_offset = 0u) const noexcept {
        const size_t capacity = reduce_plane_bytes - reduce_plane_bytes / 16u;
        return shard_bytes && byte_offset < capacity && shard_bytes <= (capacity - byte_offset) / 16u;
    }

    constexpr size_t ctrl_slot_offset(uint32_t ctrl_slot_idx) const noexcept {
        return ctrl_ring_offset +
               static_cast<size_t>(ctrl_slot_idx % RdmaCtrlRingConfig::kNumSlots) *
                   RdmaCtrlRingConfig::kSlotBytes;
    }

    constexpr uint32_t checksum_fnv1a32() const noexcept {
        uint32_t h = 2166136261u;
        auto mix = [&](size_t v) noexcept {
            for (unsigned i = 0; i < 8u; ++i) {
                h ^= static_cast<uint32_t>((v >> (i * 8u)) & 0xFFu);
                h *= 16777619u;
            }
        };
        mix(control_bytes);
        mix(tx_base_offset);
        mix(tx_per_slot_bytes);
        mix(rx_base_offset);
        mix(rx_per_peer_bytes);
        mix(ctrl_ring_offset);
        mix(relay_ctrl_offset);
        mix(relay_slot_stride);
        if (reduce_plane_bytes) {
            mix(reduce_tx_offset);
            mix(reduce_rx_offset);
            mix(reduce_plane_bytes);
        }
        mix(total_slab_bytes);
        return h;
    }
};

/* ============================================================================
 * 3. Canonical 0-ULP Balanced Binary FP32 Reduction Tree Across 16 Ranks
 *
 * Guarantees bit-identical FP32 sums across:
 *   - 2-Hop AR16 (DIRECT_FULL_AR2 -> SWITCH_FULL_AR8, up to 7168 bytes by default)
 *   - 3-Hop AR16 (SWITCH_RS8 -> DIRECT_AR2 -> SWITCH_AG8, larger inputs)
 *   - 1-Rank CPU reference oracle
 * ============================================================================ */

template <typename Load>
inline float canonical_island_sum_f32(const Load& at_pos) noexcept {
    const float lo = (at_pos(0) + at_pos(1)) + (at_pos(2) + at_pos(3));
    const float hi = (at_pos(4) + at_pos(5)) + (at_pos(6) + at_pos(7));
    return lo + hi;
}

// The CPU oracle receives rank-indexed values. Each island's inner tree
// follows physical switch position, even when its ranks are noncontiguous.
inline float canonical_tree_sum_f32_16(const float vals_by_rank[16],
                                       const S16ClusterTopology& topo) noexcept {
    const auto island = [&](uint8_t group) {
        return canonical_island_sum_f32([&](uint8_t pos) {
            return vals_by_rank[topo.rank_at(group, pos)];
        });
    };
    return island(0u) + island(1u);
}

inline float canonical_tree_sum_f32_16(const float vals_by_rank[16]) noexcept {
    static constexpr auto topo = S16ClusterTopology::default_spark16();
    return canonical_tree_sum_f32_16(vals_by_rank, topo);
}

inline float canonical_tree_sum_f32_n(const float* vals_by_rank, uint32_t world_size) noexcept {
    if (world_size == 16u) {
        return canonical_tree_sum_f32_16(vals_by_rank);
    }
    if (world_size == 0u) return 0.0f;
    float buf[S16_MAX_WORLD_SIZE]{};
    for (uint32_t i = 0u; i < world_size && i < S16_MAX_WORLD_SIZE; ++i) {
        buf[i] = vals_by_rank[i];
    }
    uint32_t n = (world_size <= S16_MAX_WORLD_SIZE) ? world_size : S16_MAX_WORLD_SIZE;
    while (n > 1u) {
        const uint32_t half = (n + 1u) / 2u;
        for (uint32_t i = 0u; i + 1u < n; i += 2u) {
            buf[i / 2u] = buf[i] + buf[i + 1u];
        }
        if ((n & 1u) != 0u) {
            buf[half - 1u] = buf[n - 1u];
        }
        n = half;
    }
    return buf[0];
}

/* ============================================================================
 * 4. CUDA System-Scope Coherency Primitives (Guarded by #ifdef __CUDACC__)
 * ============================================================================ */

#ifdef __CUDACC__
__device__ __forceinline__ void s16_sys_store_release_u64(uint64_t* addr, uint64_t val) {
    __threadfence_system();
    asm volatile("st.release.sys.global.u64 [%0], %1;" :: "l"(addr), "l"(val) : "memory");
}

__device__ __forceinline__ uint64_t s16_sys_load_acquire_u64(const uint64_t* addr) {
    uint64_t val = 0ULL;
    asm volatile("ld.acquire.sys.global.u64 %0, [%1];" : "=l"(val) : "l"(addr) : "memory");
    return val;
}

__device__ __forceinline__ uint32_t s16_ldcv_u32(const uint32_t* addr) {
    uint32_t val = 0u;
    asm volatile("ld.global.cv.u32 %0, [%1];" : "=r"(val) : "l"(addr));
    return val;
}
#endif

/* ============================================================================
 * 5. Sparse EP=16 Latent MXFP8 Dispatch & BF16 Combine Packet Descriptors
 * ============================================================================ */

/* Carries one routed [routed_expert_hidden_size=3584] latent token in MXFP8 (3584B + 112B UE8M0 + 16B hdr = 3712B) */
struct Ep16DispatchTokenHeader {
    uint32_t src_rank;       /* 0..15 */
    uint32_t src_token_idx;  /* 0..M_local-1 */
    uint16_t dst_expert_id;  /* 0..895 */
    uint16_t topk_slot;      /* 0..15 */
    float    router_weight;  /* Unbiased renormalized noaux_tc weight */
};
static_assert(sizeof(Ep16DispatchTokenHeader) == 16, "Ep16DispatchTokenHeader must be 16 bytes");

struct Ep16CombineTokenHeader {
    uint32_t dst_rank;       /* Origin rank 0..15 */
    uint32_t dst_token_idx;  /* 0..M_local-1 */
    uint16_t src_expert_id;  /* 0..895 (used for canonical ascending expert-ID FP32 sum!) */
    uint16_t topk_slot;      /* 0..15 */
    float    router_weight;
};
static_assert(sizeof(Ep16CombineTokenHeader) == 16, "Ep16CombineTokenHeader must be 16 bytes");

/* ============================================================================
 * 6. Unified S16Fabric Abstract Interface (IbverbsK2K8Fabric + SimulatedK2K8Fabric)
 * ============================================================================ */

struct AdaptiveProxyNapConfig {
    uint32_t hot_spin_ms    = 50u;   /* 0 ns wakeup penalty during active steps */
    uint32_t light_nap_us   = 50u;   /* 50 us nap between 50 ms and 2.0 s idle */
    uint32_t deep_idle_ms   = 2000u; /* Enter 1000 us cool idle after 2.0 s */
    uint32_t deep_nap_us    = 1000u;
    int32_t  sw_proxy_cpu   = static_cast<int32_t>(Gb10CpuAffinity::kDefaultX925SwitchProxyCpu);
    int32_t  dr_proxy_cpu   = static_cast<int32_t>(Gb10CpuAffinity::kDefaultX925DirectProxyCpu);
};

class S16Fabric {
public:
    virtual ~S16Fabric() = default;

    /* Lifecycle, 4-HCA Direct-MR registration, and 4-phase fail-closed startup */
    virtual bool init(
        const S16ClusterTopology& topo,
        uint32_t my_rank,
        void* coherent_slab_base,
        const DirectSlabLayout& layout,
        const AdaptiveProxyNapConfig& nap_cfg = {},
        std::string* out_err = nullptr) = 0;

    virtual void shutdown() noexcept = 0;

    virtual uint32_t rank() const noexcept = 0;
    virtual uint32_t world_size() const noexcept = 0;
    virtual size_t ar16_two_hop_max_bytes() const noexcept = 0;
    virtual uint32_t rs16_registered_shard_elems() const noexcept = 0;
    virtual uint32_t rs16_switch_wave() const noexcept = 0;
    virtual DirectSlabMrInfo local_mr_info() const noexcept = 0;
    virtual GpuDirectRingControl* ring_control() noexcept = 0;

    virtual bool exchange_startup_agreements(
        const StartupAgreement& local_agree,
        StartupAgreement out_all_peers[S16_DEFAULT_WORLD_SIZE],
        std::string* out_err = nullptr) = 0;

    /* 1-Sided RDMA Control Ring (2-Hop Wired Tree R0 -> Island-A + R3 -> Island-B) */
    virtual bool bcast_ctrl_cmd(
        const StepCmdHeader& hdr,
        const void* payload,
        size_t payload_bytes,
        std::string* out_err = nullptr) = 0;

    virtual bool poll_ctrl_cmd(
        StepCmdHeader& out_hdr,
        void* out_payload_buf,
        size_t max_payload_bytes,
        uint64_t timeout_us,
        bool& out_timed_out,
        std::string* out_err = nullptr) = 0;

    /* Data-Plane Collectives on K_2 □ K_8 */

    // Startup reshard. All 16 ranks call in the same order with the
    // same sequence and byte count. Buffers must be CPU-accessible outside
    // the fabric slab and either disjoint or exactly in-place. On failure
    // discard the destination and abort startup.
    // Each round must form disjoint, symmetric pairs within each island.
    virtual bool exchange_peer_bytes(uint64_t, uint32_t, const void*, void*, size_t) {
        return false;
    }
    // All eight DAC pairs, including logical links serviced by the relay.
    virtual bool exchange_direct_bytes(uint64_t, const void*, void*, size_t) {
        return false;
    }
    virtual bool exchange_sibling_bytes(uint64_t, const void*, void*, size_t) {
        return false;
    }

    /* 1-Hop Intra-Switch Sibling Exchange (pos ^ 1, EP=8 MoE-TP=2 PAIR_LOCAL) */
    virtual bool pair_local_ar2_f32_to_bf16(
        uint64_t seq,
        const float* local_partial_f32,
        bf16_t* out_reduced_bf16,
        size_t num_elems) = 0;

    /* 2-Hop AllGather (PAIR_AG16: S/16 -> S; Hop 1 Direct, Hop 2 Switch AG8)
     * For SP16, all ranks may use the same in-bounds byte offset relative
     * to sp_gather_offset(). Finish reading that range before entering the
     * RS that synchronizes every peer before reuse of the same range.
     * All other gathers must use ordinary caller-owned output storage. */
    virtual bool pair_ag16(
        uint64_t seq,
        const void* local_shard,
        size_t shard_bytes,
        void* out_gathered_16x) = 0;

    // Transpose rank-major slices. Rank d receives source s's slice d at
    // out_16_slices[s * slice_bytes]. Inputs and outputs are disjoint or
    // exactly in-place. The SP16 destination follows pair_ag16's RS rule.
    virtual bool alltoall_16(
        uint64_t seq,
        const void* local_16_slices,
        size_t slice_bytes,
        void* out_16_slices) = 0;

    /* 2-Hop Reduce-Scatter (RS16: S -> S/16; canonical balanced binary FP32 sum).
     * Any contiguous strip within the registered reduce TX plane can be sent
     * directly. Its producer may reuse the strip as soon as this call returns.
     * Pass all_registered only when the collective plan guarantees all ranks
     * use disjoint registered inputs. Mixed callers keep the staging geometry
     * even on ranks that can send directly. */
    virtual bool rs16_bf16(
        uint64_t seq,
        const bf16_t* local_full_in,
        bf16_t* out_local_shard,
        size_t total_elems,
        bool all_registered = false) = 0;

    /* Adaptive 2-Hop (DIRECT_AR2 -> SWITCH_FULL_AR8) /
     * 3-Hop (SWITCH_RS8 -> DIRECT_AR2 -> SWITCH_AG8 with 7-phase K8 XOR >512 KiB)
     * 0-ULP Canonical Balanced-Tree AllReduce.
     * For dedicated MR planes all ranks must pass their own reduce_tx_offset
     * and reduce_rx_offset bases together with the same in-bounds count.
     * Otherwise every rank uses the ordinary ring staging path. */
    virtual bool ar16_bf16(
        uint64_t seq,
        const bf16_t* local_partial,
        bf16_t* out_reduced,
        size_t num_elems) = 0;

    virtual bool ar16_f32(
        uint64_t seq,
        const float* local_partial,
        float* out_reduced,
        size_t num_elems) = 0;

    // Identical to ar16_f32 followed by BF16 RNE. Only the fully reduced
    // shard may be rounded before the final gather. Exact base alias is OK.
    virtual bool ar16_f32_to_bf16(
        uint64_t seq,
        const float* local_partial,
        bf16_t* out_reduced,
        size_t num_elems) = 0;

    /* 2-Hop Hierarchical EP=16 Sparse MXFP8 Latent Dispatch & BF16 Combine
     * NOTE: Combine reduces 3584-D latent outputs in FP32 BEFORE routed_expert_norm! */
    virtual bool ep16_dispatch_mxfp8(
        uint64_t seq,
        const Ep16DispatchTokenHeader* send_headers,
        const uint8_t* send_mxfp8_payloads,
        size_t num_send_routes,
        size_t bytes_per_route,
        Ep16DispatchTokenHeader* out_recv_headers,
        uint8_t* out_recv_mxfp8_payloads,
        size_t max_recv_routes,
        size_t& out_num_recv_routes) = 0;

    virtual bool ep16_combine_latent_f32(
        uint64_t seq,
        const Ep16CombineTokenHeader* send_headers,
        const bf16_t* send_expert_outs_bf16,
        size_t num_send_routes,
        uint32_t latent_dim,
        float* out_local_tokens_f32, /* [num_local_tokens, latent_dim], reduced BEFORE RMSNorm! */
        size_t num_local_tokens) = 0;

    /* 1-Hop Intra-Switch 8-Way OwnerCache Gather & Scatter (Zero Cross-Island Traffic!) */
    virtual bool owner_cache_gather_queries(
        uint64_t seq,
        uint32_t mla_ordinal,
        const void* local_q_slice,
        size_t slice_bytes,
        void* out_owner_joined_8x /* populated on rank where island_pos == mla_ordinal % 8 */) = 0;

    // In-place island broadcast. First uint32_t is total bytes including
    // the length field. All ranks must supply the same capacity.
    virtual bool owner_cache_broadcast(
        uint64_t seq, uint32_t mla_ordinal, void* packet, size_t capacity) = 0;

    virtual bool owner_cache_scatter_outputs(
        uint64_t seq,
        uint32_t mla_ordinal,
        const void* owner_out_8x, /* read on rank where island_pos == mla_ordinal % 8 */
        size_t slice_bytes,
        void* out_local_o_slice) = 0;

    virtual uint64_t total_tx_bytes() const noexcept = 0;
    virtual uint64_t total_rx_bytes() const noexcept = 0;
};

/* ============================================================================
 * 7. Transport Factory Declarations (Implemented in src/rdma/)
 * ============================================================================ */

struct SimFabricFaultConfig {
    bool     randomize_inter_qp_order = true;  /* Catches missing acquire/release fences under TSan */
    uint32_t synthetic_delay_us       = 0u;
    int32_t  inject_drop_on_rail      = -1;    /* -1 = healthy, 0..3 = simulate rail timeout */
    bool     defer_noninline_reads    = false; /* NIC worker reads the registered TX source after posting */
    bool     single_send_sge          = false; /* Model a switch HCA unable to gather pairs */
    bool     rdma_schedule            = false; /* Exercise hardware pacing, deferred credits and unpinned workers */
};

class SimulatedK2K8Hub;

std::shared_ptr<SimulatedK2K8Hub> create_simulated_k2k8_hub(
    uint32_t world_size = S16_DEFAULT_WORLD_SIZE,
    const SimFabricFaultConfig& fault_cfg = {});

std::unique_ptr<S16Fabric> create_simulated_k2k8_fabric(
    std::shared_ptr<SimulatedK2K8Hub> hub);

/* Linux rdma-core 50.0 lockless ibv_td / ibv_qp_ex 4-HCA ConnectX-7 RoCEv2 implementation */
std::unique_ptr<S16Fabric> create_ibverbs_k2k8_fabric();

} // namespace s16

#endif /* S16_RDMA_HPP_ */
