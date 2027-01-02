#ifndef S16_TOPO_HPP_
#define S16_TOPO_HPP_

#include <array>
#include <cctype>
#include <cstddef>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <sstream>
#include <string>
#include <string_view>
#include <vector>

#include "s16_config.h"

namespace s16 {

/* ============================================================================
 * 16-Node Spark16 K_2 □ K_8 Dual-Island + 8-Lane Bipartite Direct Fabric Engine
 *
 * Physical Hardware Invariants (Sanitized to spark-00..15 & RFC 2544 198.18.x.y/24):
 *  - Two uplink-free 8x200GbE switches: CRS804-A (group=0: spark-00..07) and
 *    CRS804-B (group=1: spark-08..15), bridged by 8 symmetric 1:1 200GbE DAC cables
 *    connecting (group=0, pos) <-> (group=1, pos) for pos in 0..7.
 *  - Each GB10 ConnectX-7 NIC sits across TWO PCIe Gen5 x4 root complexes (0000 & 0002),
 *    exposing 4 RoCEv2 HCAs per node:
 *      Physical Port P0: rail-0 = rocep1s0f0 (enp1s0f0np0), rail-1 = roceP2p1s0f0 (enP2p1s0f0np0)
 *      Physical Port P1: rail-0 = rocep1s0f1 (enp1s0f1np1), rail-1 = roceP2p1s0f1 (enP2p1s0f1np1)
 *  - NON-UNIFORM PHYSICAL CABLING:
 *      spark-06 (Rank 1), spark-08 (Rank 9), spark-09 (Rank 2), spark-10 (Rank 8)
 *      wire P1 = Switch and P0 = Direct!
 *      All other 12 nodes wire P0 = Switch and P1 = Direct.
 *  - Production RoCEv2 settings: Eth MTU 1500 -> IBV_MTU_1024 (enum val 3),
 *    gid_index = 3 (IPv4-mapped RoCEv2), hop_limit = 1, traffic_class = 0 (non-PFC).
 * ============================================================================ */

enum class S16IbvMtu : uint8_t {
    kMtu256  = 1u,
    kMtu512  = 2u,
    kMtu1024 = 3u, /* Production default for 1500-byte Ethernet bridge MTU */
    kMtu2048 = 4u,
    kMtu4096 = 5u  /* Only valid if all switches & netdevs raised to MTU 9000 */
};

constexpr uint32_t ibv_mtu_payload_bytes(S16IbvMtu m) noexcept {
    switch (m) {
        case S16IbvMtu::kMtu256:  return 256u;
        case S16IbvMtu::kMtu512:  return 512u;
        case S16IbvMtu::kMtu1024: return 1024u;
        case S16IbvMtu::kMtu2048: return 2048u;
        case S16IbvMtu::kMtu4096: return 4096u;
    }
    return 1024u;
}

/* Role-indexed 4-HCA ordering per node (matches multi-PD ibv_reg_mr layout):
 *   ports[0] = Switch Rail 0 (rocep1s0f{sw_port})
 *   ports[1] = Switch Rail 1 (roceP2p1s0f{sw_port})
 *   ports[2] = Direct Rail 0 (rocep1s0f{dr_port})
 *   ports[3] = Direct Rail 1 (roceP2p1s0f{dr_port}) */
enum class S16HcaRole : uint8_t {
    kSwitchRail0 = 0u,
    kSwitchRail1 = 1u,
    kDirectRail0 = 2u,
    kDirectRail1 = 3u
};

/* GB10 20-Core Interleaved ARMv9.2-A CPU Pinning Constants:
 *   Cortex-A725 (E/Mid @ 2.8 GHz): logical CPUs 0..4, 10..14
 *   Cortex-X925 (P-core @ 3.9 GHz): logical CPUs 5..9, 15..19 */
struct Gb10CpuAffinity {
    static constexpr uint32_t kDefaultA725ThermalProxyCpu = 4u;
    static constexpr uint32_t kDefaultX925SwitchProxyCpu  = 8u;
    static constexpr uint32_t kDefaultX925CtrlWorkerCpu   = 6u;
    static constexpr uint32_t kDefaultX925IoUringCpu0     = 7u;
    static constexpr uint32_t kDefaultX925IoUringCpu1     = 8u;
    static constexpr uint32_t kDefaultX925DirectProxyCpu  = 15u;
    // Engine and switch proxy use CPUs 9 and 8. Only an explicit pool
    // override may share the direct proxy (15) and control worker (6).
    static constexpr int32_t kGb10PcoreHelpers[8] = {19, 18, 17, 16, 5, 7, 15, 6};
    static constexpr size_t kDefaultReductionHelpers = 6u;

    static constexpr bool is_x925_pcore(uint32_t cpu_id) noexcept {
        return (cpu_id >= 5u && cpu_id <= 9u) || (cpu_id >= 15u && cpu_id <= 19u);
    }
    static constexpr bool is_a725_ecore(uint32_t cpu_id) noexcept {
        return (cpu_id <= 4u) || (cpu_id >= 10u && cpu_id <= 14u);
    }
};

struct S16HcaEndpoint {
    char    hca_name[16];    /* e.g. "rocep1s0f0" or "roceP2p1s0f1" */
    char    netdev_name[16]; /* e.g. "enp1s0f0np0" or "enP2p1s0f1np1" */
    char    pcie_bdf[16];    /* e.g. "0000:01:00.0" or "0002:01:00.1" */
    char    ipv4_cidr[24];   /* RFC 2544 logical CIDR e.g. "198.18.11.18/24" */
    uint8_t phys_port;       /* 0 (P0) or 1 (P1) */
    uint8_t pcie_rail;       /* 0 (domain 0000) or 1 (domain 0002) */
    uint8_t ib_port_num;     /* 1 */
    uint8_t is_switch_role;  /* 1 = switch, 0 = cross-island direct */
};

struct S16NodeRankEntry {
    uint32_t       rank;             /* Canonical TP/world rank 0..15 */
    uint32_t       logical_node_idx; /* 0..15 corresponding to spark-00..spark-15 */
    char           logical_name[16]; /* "spark-00" .. "spark-15" */
    uint8_t        island_group;     /* 0 = Island A (CRS804-A), 1 = Island B (CRS804-B) */
    uint8_t        island_pos;       /* 0..7 slot on that switch */
    uint8_t        switch_phys_port; /* 0 = P0, 1 = P1 (P1 on spark-06,08,09,10!) */
    uint8_t        direct_phys_port; /* 1 = P1, 0 = P0 (P0 on spark-06,08,09,10!) */
    uint32_t       sibling_rank;     /* Intra-switch pos^1 sibling (= rank ^ 1) */
    uint32_t       direct_peer_rank; /* Cross-island 1:1 DAC partner at (1-group, pos) */
    uint16_t       ctrl_tcp_port;    /* Wired RoCE/TCP bootstrap port (default 29500 + rank) */
    uint16_t       http_port;        /* 8199 on rank 0, 0 on worker ranks 1..15 */
    S16HcaEndpoint hcas[S16_HCAS_PER_NODE]; /* Indexed by S16HcaRole (sw_r0, sw_r1, dr_r0, dr_r1) */

    constexpr bool has_swapped_ports() const noexcept {
        return switch_phys_port == 1u && direct_phys_port == 0u;
    }
    constexpr const S16HcaEndpoint& hca(S16HcaRole role) const noexcept {
        return hcas[static_cast<size_t>(role)];
    }
};

struct S16DualRailSplit {
    S16HcaRole rail0_role;
    S16HcaRole rail1_role;
    size_t     rail0_offset;
    size_t     rail0_bytes;
    size_t     rail1_offset;
    size_t     rail1_bytes;
    bool       use_inline_blueflame;
    bool       use_dual_rail;
};

namespace detail {

constexpr void copy_str_fixed(char* dst, size_t cap, const char* src) noexcept {
    if (cap == 0u) return;
    size_t i = 0u;
    for (; i + 1u < cap && src[i] != '\0'; ++i) {
        dst[i] = src[i];
    }
    for (; i < cap; ++i) {
        dst[i] = '\0';
    }
}

constexpr S16HcaEndpoint make_hca_endpoint(
    uint8_t phys_port,
    uint8_t pcie_rail,
    bool is_switch,
    const char* ipv4_cidr) noexcept
{
    S16HcaEndpoint ep{};
    ep.phys_port      = phys_port;
    ep.pcie_rail      = pcie_rail;
    ep.ib_port_num    = 1u;
    ep.is_switch_role = is_switch ? 1u : 0u;

    if (phys_port == 0u && pcie_rail == 0u) {
        copy_str_fixed(ep.hca_name, sizeof(ep.hca_name), "rocep1s0f0");
        copy_str_fixed(ep.netdev_name, sizeof(ep.netdev_name), "enp1s0f0np0");
        copy_str_fixed(ep.pcie_bdf, sizeof(ep.pcie_bdf), "0000:01:00.0");
    } else if (phys_port == 0u && pcie_rail == 1u) {
        copy_str_fixed(ep.hca_name, sizeof(ep.hca_name), "roceP2p1s0f0");
        copy_str_fixed(ep.netdev_name, sizeof(ep.netdev_name), "enP2p1s0f0np0");
        copy_str_fixed(ep.pcie_bdf, sizeof(ep.pcie_bdf), "0002:01:00.0");
    } else if (phys_port == 1u && pcie_rail == 0u) {
        copy_str_fixed(ep.hca_name, sizeof(ep.hca_name), "rocep1s0f1");
        copy_str_fixed(ep.netdev_name, sizeof(ep.netdev_name), "enp1s0f1np1");
        copy_str_fixed(ep.pcie_bdf, sizeof(ep.pcie_bdf), "0000:01:00.1");
    } else {
        copy_str_fixed(ep.hca_name, sizeof(ep.hca_name), "roceP2p1s0f1");
        copy_str_fixed(ep.netdev_name, sizeof(ep.netdev_name), "enP2p1s0f1np1");
        copy_str_fixed(ep.pcie_bdf, sizeof(ep.pcie_bdf), "0002:01:00.1");
    }
    copy_str_fixed(ep.ipv4_cidr, sizeof(ep.ipv4_cidr), ipv4_cidr);
    return ep;
}

constexpr S16NodeRankEntry make_rank_entry(
    uint32_t rank,
    uint32_t node_idx,
    const char* name,
    uint8_t group,
    uint8_t pos,
    uint8_t sw_port,
    uint8_t dr_port,
    uint32_t sibling_rank,
    uint32_t direct_peer_rank,
    const char* sw_ip0,
    const char* sw_ip1,
    const char* dr_ip0,
    const char* dr_ip1) noexcept
{
    S16NodeRankEntry e{};
    e.rank             = rank;
    e.logical_node_idx = node_idx;
    copy_str_fixed(e.logical_name, sizeof(e.logical_name), name);
    e.island_group     = group;
    e.island_pos       = pos;
    e.switch_phys_port = sw_port;
    e.direct_phys_port = dr_port;
    e.sibling_rank     = sibling_rank;
    e.direct_peer_rank = direct_peer_rank;
    e.ctrl_tcp_port    = static_cast<uint16_t>(29500u + rank);
    e.http_port        = (rank == 0u) ? 8199u : 0u;
    e.hcas[0]          = make_hca_endpoint(sw_port, 0u, true,  sw_ip0);
    e.hcas[1]          = make_hca_endpoint(sw_port, 1u, true,  sw_ip1);
    e.hcas[2]          = make_hca_endpoint(dr_port, 0u, false, dr_ip0);
    e.hcas[3]          = make_hca_endpoint(dr_port, 1u, false, dr_ip1);
    return e;
}

} // namespace detail

struct S16ClusterTopology {
    static constexpr uint32_t kDefaultEthMtuBytes       = 1500u;
    static constexpr S16IbvMtu kDefaultPathMtu          = S16IbvMtu::kMtu1024;
    static constexpr uint8_t  kDefaultGidIndex          = 3u;
    static constexpr uint8_t  kDefaultHopLimit          = 1u;
    static constexpr uint8_t  kDefaultTrafficClass      = 0u;
    static constexpr uint8_t  kDefaultQpTimeout         = 10u; /* ~4.19 ms fast RoCE recovery */
    static constexpr uint8_t  kDefaultRetryCnt          = 7u;
    static constexpr uint8_t  kDefaultRnrRetry          = 7u;
    // ConnectX-7 RDMA_WRITE needs a 16-byte remote address/rkey segment
    // beyond the SEND layout. Cap both the probe and actual inline writes.
    static constexpr size_t   kMaxBlueFlameInlineBytes  = 512u;
    static constexpr size_t   kSingleRailThresholdBytes = 16384u;  /* <= 16 KiB: Rail 0 only */
    static constexpr size_t   kXorPacingThresholdBytes  = 524288u; /* > 512 KiB/peer: 7-phase K8 XOR */
    static constexpr size_t   kAr16TwoHopMaxBytes       = 7168u;   /* One 3584-element BF16 latent */
    static constexpr uint32_t kK8XorPhases              = 7u;      /* phases 1..7 */
    static constexpr uint32_t kOwnerCacheWays           = 8u;      /* mla_ordinal % 8 inside switch island */

    uint32_t  world_size;
    uint32_t  num_islands;
    uint32_t  nodes_per_island;
    uint32_t  eth_mtu_bytes;
    S16IbvMtu path_mtu;
    uint8_t   gid_index;
    uint8_t   hop_limit;
    uint8_t   traffic_class;
    uint8_t   qp_timeout;
    uint8_t   retry_cnt;
    uint8_t   rnr_retry;
    uint8_t   reserved_pad;

    std::array<S16NodeRankEntry, S16_DEFAULT_WORLD_SIZE> ranks;
    /* Fast inverse lookup tables: [group 0..1][pos 0..7] -> canonical rank, and spark_idx -> rank */
    std::array<std::array<uint32_t, S16_NODES_PER_ISLAND>, S16_SWITCH_ISLANDS> grid_to_rank;
    std::array<uint32_t, S16_DEFAULT_WORLD_SIZE> node_idx_to_rank;

    /* Ground-Truth 16-Node Spark16 K_2 □ K_8 Canonical Topology */
    static constexpr S16ClusterTopology default_spark16() noexcept {
        S16ClusterTopology t{};
        t.world_size       = 16u;
        t.num_islands      = 2u;
        t.nodes_per_island = 8u;
        t.eth_mtu_bytes    = kDefaultEthMtuBytes;
        t.path_mtu         = kDefaultPathMtu;
        t.gid_index        = kDefaultGidIndex;
        t.hop_limit        = kDefaultHopLimit;
        t.traffic_class    = kDefaultTrafficClass;
        t.qp_timeout       = kDefaultQpTimeout;
        t.retry_cnt        = kDefaultRetryCnt;
        t.rnr_retry        = kDefaultRnrRetry;
        t.reserved_pad     = 0u;

        /* Exact 16-Node Table (Non-uniform P1=SW/P0=DR on spark-06 [R1], spark-09 [R2], spark-10 [R8], spark-08 [R9]) */
        t.ranks[0]  = detail::make_rank_entry(0u,  7u,  "spark-07", 0u, 7u, 0u, 1u, 1u,  3u,  "198.18.11.18/24", "198.18.12.18/24", "198.18.45.8/24",  "198.18.46.8/24");
        t.ranks[1]  = detail::make_rank_entry(1u,  6u,  "spark-06", 0u, 6u, 1u, 0u, 0u,  2u,  "198.18.11.17/24", "198.18.12.17/24", "198.18.43.7/24",  "198.18.44.7/24");
        t.ranks[2]  = detail::make_rank_entry(2u,  9u,  "spark-09", 1u, 6u, 1u, 0u, 3u,  1u,  "198.18.21.20/24", "198.18.22.20/24", "198.18.43.10/24", "198.18.44.10/24");
        t.ranks[3]  = detail::make_rank_entry(3u,  11u, "spark-11", 1u, 7u, 0u, 1u, 2u,  0u,  "198.18.21.22/24", "198.18.22.22/24", "198.18.45.12/24", "198.18.46.12/24");
        t.ranks[4]  = detail::make_rank_entry(4u,  15u, "spark-15", 1u, 0u, 0u, 1u, 5u,  15u, "198.18.21.26/24", "198.18.22.26/24", "198.18.31.16/24", "198.18.32.16/24");
        t.ranks[5]  = detail::make_rank_entry(5u,  14u, "spark-14", 1u, 1u, 0u, 1u, 4u,  14u, "198.18.21.25/24", "198.18.22.25/24", "198.18.33.15/24", "198.18.34.15/24");
        t.ranks[6]  = detail::make_rank_entry(6u,  13u, "spark-13", 1u, 2u, 0u, 1u, 7u,  13u, "198.18.21.24/24", "198.18.22.24/24", "198.18.35.14/24", "198.18.36.14/24");
        t.ranks[7]  = detail::make_rank_entry(7u,  12u, "spark-12", 1u, 3u, 0u, 1u, 6u,  12u, "198.18.21.23/24", "198.18.22.23/24", "198.18.37.13/24", "198.18.38.13/24");
        t.ranks[8]  = detail::make_rank_entry(8u,  10u, "spark-10", 1u, 5u, 1u, 0u, 9u,  11u, "198.18.21.21/24", "198.18.22.21/24", "198.18.41.11/24", "198.18.42.11/24");
        t.ranks[9]  = detail::make_rank_entry(9u,  8u,  "spark-08", 1u, 4u, 1u, 0u, 8u,  10u, "198.18.21.19/24", "198.18.22.19/24", "198.18.39.9/24",  "198.18.40.9/24");
        t.ranks[10] = detail::make_rank_entry(10u, 4u,  "spark-04", 0u, 4u, 0u, 1u, 11u, 9u,  "198.18.11.15/24", "198.18.12.15/24", "198.18.39.5/24",  "198.18.40.5/24");
        t.ranks[11] = detail::make_rank_entry(11u, 5u,  "spark-05", 0u, 5u, 0u, 1u, 10u, 8u,  "198.18.11.16/24", "198.18.12.16/24", "198.18.41.6/24",  "198.18.42.6/24");
        t.ranks[12] = detail::make_rank_entry(12u, 3u,  "spark-03", 0u, 3u, 0u, 1u, 13u, 7u,  "198.18.11.14/24", "198.18.12.14/24", "198.18.37.4/24",  "198.18.38.4/24");
        t.ranks[13] = detail::make_rank_entry(13u, 2u,  "spark-02", 0u, 2u, 0u, 1u, 12u, 6u,  "198.18.11.13/24", "198.18.12.13/24", "198.18.35.3/24",  "198.18.36.3/24");
        t.ranks[14] = detail::make_rank_entry(14u, 1u,  "spark-01", 0u, 1u, 0u, 1u, 15u, 5u,  "198.18.11.12/24", "198.18.12.12/24", "198.18.33.2/24",  "198.18.34.2/24");
        t.ranks[15] = detail::make_rank_entry(15u, 0u,  "spark-00", 0u, 0u, 0u, 1u, 14u, 4u,  "198.18.11.11/24", "198.18.12.11/24", "198.18.31.1/24",  "198.18.32.1/24");

        for (uint32_t r = 0; r < 16u; ++r) {
            t.grid_to_rank[t.ranks[r].island_group][t.ranks[r].island_pos] = r;
            t.node_idx_to_rank[t.ranks[r].logical_node_idx] = r;
        }
        return t;
    }

    constexpr const S16NodeRankEntry& entry(uint32_t rank) const noexcept {
        return ranks[rank];
    }

    constexpr uint32_t rank_at(uint8_t group, uint8_t pos) const noexcept {
        return grid_to_rank[group & 1u][pos & 7u];
    }

    constexpr uint32_t rank_for_spark_node(uint32_t spark_node_idx) const noexcept {
        return node_idx_to_rank[spark_node_idx & 15u];
    }

    /* Intra-switch TP=2 / EP=8 sibling at (group, pos ^ 1) == (rank ^ 1) */
    constexpr uint32_t intra_switch_sibling_rank(uint32_t rank) const noexcept {
        const auto& e = ranks[rank];
        return rank_at(e.island_group, static_cast<uint8_t>(e.island_pos ^ 1u));
    }

    /* Cross-island 1:1 200GbE direct DAC partner at (1 - group, pos) */
    constexpr uint32_t cross_island_direct_partner_rank(uint32_t rank) const noexcept {
        const auto& e = ranks[rank];
        return rank_at(static_cast<uint8_t>(1u - e.island_group), e.island_pos);
    }

    /* 7-Phase K_8 XOR Conflict-Free 1-Factorization Schedule (phase in 1..7):
     * At phase k, slot pos exchanges full-duplex exclusively with peer_pos = pos ^ k.
     * Zero switch port collisions on non-PFC CRS804 bridges! */
    constexpr uint32_t k8_xor_phase_peer_rank(uint32_t rank, uint32_t phase_1_to_7) const noexcept {
        const auto& e = ranks[rank];
        const uint8_t peer_pos = static_cast<uint8_t>(e.island_pos ^ (phase_1_to_7 & 7u));
        return rank_at(e.island_group, peer_pos);
    }

    /* Multi-peer intra-switch HCA parity selection (<= 512 KiB/peer):
     * Shards the 7 intra-switch peers across sw_r0 and sw_r1 by (peer_pos + my_pos) & 1. */
    constexpr S16HcaRole select_switch_multi_peer_hca(uint32_t my_rank, uint32_t peer_rank) const noexcept {
        const uint8_t parity =
            static_cast<uint8_t>((ranks[my_rank].island_pos + ranks[peer_rank].island_pos) & 1u);
        return (parity == 0u) ? S16HcaRole::kSwitchRail0 : S16HcaRole::kSwitchRail1;
    }

    /* Thresholded 50/50 RSBAL dual-rail striping plan for 1:1 links (Direct, PAIR_LOCAL, XOR phase) */
    static constexpr S16DualRailSplit plan_one_to_one_striping(
        bool is_switch_link,
        size_t nbytes) noexcept
    {
        S16DualRailSplit plan{};
        plan.rail0_role = is_switch_link ? S16HcaRole::kSwitchRail0 : S16HcaRole::kDirectRail0;
        plan.rail1_role = is_switch_link ? S16HcaRole::kSwitchRail1 : S16HcaRole::kDirectRail1;
        plan.use_inline_blueflame = (nbytes <= kMaxBlueFlameInlineBytes);

        if (nbytes <= kSingleRailThresholdBytes) {
            plan.use_dual_rail = false;
            plan.rail0_offset  = 0u;
            plan.rail0_bytes   = nbytes;
            plan.rail1_offset  = nbytes;
            plan.rail1_bytes   = 0u;
            return plan;
        }
        /* Split 50/50 on a 64-byte cacheline boundary when possible */
        size_t half = (nbytes / 2u);
        if (half >= 64u) {
            half = (half / 64u) * 64u;
        }
        plan.use_dual_rail = true;
        plan.rail0_offset  = 0u;
        plan.rail0_bytes   = half;
        plan.rail1_offset  = half;
        plan.rail1_bytes   = nbytes - half;
        return plan;
    }

    /* Intra-Switch 8-Way OwnerCache Mapping:
     * Sparse-MLA layer ordinal (0..23) is owned by island_pos = mla_ordinal % 8
     * independently inside Island A (group=0) and Island B (group=1) -> 0 cross-island bytes! */
    static constexpr uint8_t owner_cache_island_pos(uint32_t mla_ordinal) noexcept {
        return static_cast<uint8_t>(mla_ordinal % kOwnerCacheWays);
    }

    constexpr uint32_t owner_cache_rank_for_caller(uint32_t caller_rank, uint32_t mla_ordinal) const noexcept {
        const uint8_t grp = ranks[caller_rank].island_group;
        return rank_at(grp, owner_cache_island_pos(mla_ordinal));
    }

    constexpr bool is_mla_owner(uint32_t rank, uint32_t mla_ordinal) const noexcept {
        return ranks[rank].island_pos == owner_cache_island_pos(mla_ordinal);
    }

    /* 2-Hop 100%-Wired Control Broadcast Tree (Zero Management-LAN / Wi-Fi Bytes):
     *  - Hop 1 from Rank 0 (spark-07, group=0, pos=7):
     *      sends to 7 Island-A switch peers + direct partner Rank 3 (spark-11, group=1, pos=7).
     *  - Hop 2 from Rank 3 (spark-11, group=1, pos=7):
     *      sends to 7 Island-B switch peers. */
    constexpr uint32_t island_b_ctrl_relay_rank() const noexcept {
        return ranks[0].direct_peer_rank; /* Rank 3 (spark-11) */
    }

    constexpr size_t ctrl_tree_children(uint32_t my_rank, uint32_t out_children[8]) const noexcept {
        size_t n = 0u;
        if (my_rank == 0u) {
            for (uint8_t p = 0u; p < 8u; ++p) {
                const uint32_t r = rank_at(ranks[0].island_group, p);
                if (r != 0u) out_children[n++] = r;
            }
            out_children[n++] = ranks[0].direct_peer_rank; /* cross-island relay */
        } else if (my_rank == ranks[0].direct_peer_rank) {
            const uint8_t grp_b = ranks[my_rank].island_group;
            for (uint8_t p = 0u; p < 8u; ++p) {
                const uint32_t r = rank_at(grp_b, p);
                if (r != my_rank) out_children[n++] = r;
            }
        }
        return n;
    }

    /* Deterministic 64-bit FNV-1a digest folded into StartupAgreement::topo_digest */
    constexpr uint64_t fnv1a64_digest() const noexcept {
        uint64_t h = 14695981039346656037ULL;
        auto mix_u8 = [&](uint8_t b) noexcept {
            h ^= static_cast<uint64_t>(b);
            h *= 1099511628211ULL;
        };
        auto mix_u32 = [&](uint32_t v) noexcept {
            mix_u8(static_cast<uint8_t>(v & 0xFFu));
            mix_u8(static_cast<uint8_t>((v >> 8u) & 0xFFu));
            mix_u8(static_cast<uint8_t>((v >> 16u) & 0xFFu));
            mix_u8(static_cast<uint8_t>((v >> 24u) & 0xFFu));
        };
        mix_u32(world_size);
        mix_u32(eth_mtu_bytes);
        mix_u8(static_cast<uint8_t>(path_mtu));
        mix_u8(gid_index);
        mix_u8(traffic_class);
        for (uint32_t r = 0; r < world_size && r < 16u; ++r) {
            const auto& e = ranks[r];
            mix_u32(e.rank);
            mix_u32(e.logical_node_idx);
            mix_u8(e.island_group);
            mix_u8(e.island_pos);
            mix_u8(e.switch_phys_port);
            mix_u8(e.direct_phys_port);
            mix_u32(e.sibling_rank);
            mix_u32(e.direct_peer_rank);
        }
        return h;
    }

    constexpr bool validate_k2k8_invariants() const noexcept {
        if (world_size != 16u || num_islands != 2u || nodes_per_island != 8u) return false;
        std::array<bool, 16> seen_node{};
        std::array<std::array<bool, 8>, 2> seen_slot{};

        for (uint32_t r = 0; r < 16u; ++r) {
            const auto& e = ranks[r];
            if (e.rank != r || e.logical_node_idx >= 16u) return false;
            if (e.island_group >= 2u || e.island_pos >= 8u) return false;
            if ((e.switch_phys_port + e.direct_phys_port) != 1u) return false;
            if (seen_node[e.logical_node_idx]) return false;
            if (seen_slot[e.island_group][e.island_pos]) return false;
            seen_node[e.logical_node_idx] = true;
            seen_slot[e.island_group][e.island_pos] = true;
        }
        for (uint32_t r = 0; r < 16u; ++r) {
            const auto& e = ranks[r];
            /* Canonical sibling invariant: {2g, 2g+1} sit at (group, pos ^ 1) */
            if (e.sibling_rank != (r ^ 1u)) return false;
            if (intra_switch_sibling_rank(r) != e.sibling_rank) return false;
            /* Symmetric 8-lane cross-island bipartite matching */
            const uint32_t dp = cross_island_direct_partner_rank(r);
            if (dp != e.direct_peer_rank || dp >= 16u) return false;
            if (ranks[dp].direct_peer_rank != r) return false;
            if (ranks[dp].island_pos != e.island_pos) return false;
            if (ranks[dp].island_group != (1u - e.island_group)) return false;
        }
        return true;
    }

    /* Serializes topology to clean human-readable cluster.conf text */
    inline std::string serialize_cluster_conf() const {
        std::ostringstream os;
        os << "# spark16-fast K2xK8 Logical Cluster Topology Configuration\n";
        os << "world_size=" << world_size << "\n";
        os << "eth_mtu=" << eth_mtu_bytes << "\n";
        os << "ibv_path_mtu=" << ibv_mtu_payload_bytes(path_mtu) << "\n";
        os << "gid_index=" << static_cast<uint32_t>(gid_index) << "\n";
        os << "hop_limit=" << static_cast<uint32_t>(hop_limit) << "\n";
        os << "traffic_class=" << static_cast<uint32_t>(traffic_class) << "\n";
        os << "qp_timeout=" << static_cast<uint32_t>(qp_timeout) << "\n";
        os << "# rank node_name group pos sw_port dr_port sw_ip0 sw_ip1 dr_ip0 dr_ip1 ctrl_port\n";
        for (uint32_t r = 0; r < world_size && r < 16u; ++r) {
            const auto& e = ranks[r];
            os << "rank " << e.rank << " " << e.logical_name << " "
               << static_cast<uint32_t>(e.island_group) << " "
               << static_cast<uint32_t>(e.island_pos) << " "
               << (e.switch_phys_port == 0u ? "P0" : "P1") << " "
               << (e.direct_phys_port == 0u ? "P0" : "P1") << " "
               << e.hcas[0].ipv4_cidr << " "
               << e.hcas[1].ipv4_cidr << " "
               << e.hcas[2].ipv4_cidr << " "
               << e.hcas[3].ipv4_cidr << " "
               << e.ctrl_tcp_port << "\n";
        }
        return os.str();
    }

    /* Parses cluster.conf text and validates all K_2 □ K_8 invariants */
    static inline bool parse_cluster_conf(
        std::string_view conf_text,
        S16ClusterTopology& out,
        std::string* out_err = nullptr)
    {
        S16ClusterTopology t = default_spark16();
        std::array<bool, 16> rank_defined{};

        size_t pos = 0u;
        uint32_t line_no = 0u;
        while (pos < conf_text.size()) {
            ++line_no;
            size_t eol = conf_text.find('\n', pos);
            if (eol == std::string_view::npos) eol = conf_text.size();
            std::string_view line = conf_text.substr(pos, eol - pos);
            pos = eol + 1u;

            const size_t hash_pos = line.find('#');
            if (hash_pos != std::string_view::npos) {
                line = line.substr(0u, hash_pos);
            }
            while (!line.empty() && std::isspace(static_cast<unsigned char>(line.front()))) {
                line.remove_prefix(1u);
            }
            while (!line.empty() && std::isspace(static_cast<unsigned char>(line.back()))) {
                line.remove_suffix(1u);
            }
            if (line.empty()) continue;

            if (line.find('=') != std::string_view::npos && line.substr(0u, 5u) != "rank ") {
                const size_t eq = line.find('=');
                const std::string key(line.substr(0u, eq));
                const uint32_t val = static_cast<uint32_t>(
                    std::strtoul(std::string(line.substr(eq + 1u)).c_str(), nullptr, 10));
                if (key == "world_size") {
                    if (val != 16u) {
                        if (out_err) *out_err = "cluster.conf: world_size must be 16 for K2xK8";
                        return false;
                    }
                    t.world_size = val;
                } else if (key == "eth_mtu") {
                    t.eth_mtu_bytes = val;
                } else if (key == "ibv_path_mtu") {
                    if (val == 1024u) t.path_mtu = S16IbvMtu::kMtu1024;
                    else if (val == 4096u) t.path_mtu = S16IbvMtu::kMtu4096;
                    else if (val == 2048u) t.path_mtu = S16IbvMtu::kMtu2048;
                    else if (val == 512u)  t.path_mtu = S16IbvMtu::kMtu512;
                    else if (val == 256u)  t.path_mtu = S16IbvMtu::kMtu256;
                    else {
                        if (out_err) *out_err = "cluster.conf: unsupported ibv_path_mtu";
                        return false;
                    }
                } else if (key == "gid_index") {
                    t.gid_index = static_cast<uint8_t>(val);
                } else if (key == "hop_limit") {
                    t.hop_limit = static_cast<uint8_t>(val);
                } else if (key == "traffic_class") {
                    t.traffic_class = static_cast<uint8_t>(val);
                } else if (key == "qp_timeout") {
                    t.qp_timeout = static_cast<uint8_t>(val);
                }
                continue;
            }

            std::istringstream iss{std::string(line)};
            std::string kw, node_name, sw_p_str, dr_p_str, sw_ip0, sw_ip1, dr_ip0, dr_ip1;
            uint32_t r = 0u, grp = 0u, slot = 0u, ctrl_port = 0u;
            if (!(iss >> kw >> r >> node_name >> grp >> slot >> sw_p_str >> dr_p_str
                      >> sw_ip0 >> sw_ip1 >> dr_ip0 >> dr_ip1) || kw != "rank") {
                if (out_err) *out_err = "cluster.conf: malformed rank row at line " + std::to_string(line_no);
                return false;
            }
            if (!(iss >> ctrl_port)) {
                ctrl_port = 29500u + r;
            }
            if (r >= 16u || rank_defined[r]) {
                if (out_err) *out_err = "cluster.conf: invalid or duplicate rank " + std::to_string(r);
                return false;
            }
            if (node_name.size() != 8u || node_name.substr(0u, 6u) != "spark-" ||
                !std::isdigit(static_cast<unsigned char>(node_name[6])) ||
                !std::isdigit(static_cast<unsigned char>(node_name[7]))) {
                if (out_err) *out_err = "cluster.conf: logical node name must be spark-00..spark-15";
                return false;
            }
            const uint32_t node_idx =
                static_cast<uint32_t>((node_name[6] - '0') * 10 + (node_name[7] - '0'));
            if (node_idx >= 16u || grp >= 2u || slot >= 8u) {
                if (out_err) *out_err = "cluster.conf: node_idx/group/pos out of bounds";
                return false;
            }
            if ((sw_p_str != "P0" && sw_p_str != "P1") ||
                (dr_p_str != "P0" && dr_p_str != "P1") ||
                (sw_p_str == dr_p_str)) {
                if (out_err) *out_err = "cluster.conf: switch and direct ports must be distinct P0/P1";
                return false;
            }
            const uint8_t sw_p = (sw_p_str == "P0") ? 0u : 1u;
            const uint8_t dr_p = (dr_p_str == "P0") ? 0u : 1u;

            t.ranks[r] = detail::make_rank_entry(
                r, node_idx, node_name.c_str(),
                static_cast<uint8_t>(grp), static_cast<uint8_t>(slot),
                sw_p, dr_p, 0u, 0u,
                sw_ip0.c_str(), sw_ip1.c_str(), dr_ip0.c_str(), dr_ip1.c_str());
            t.ranks[r].ctrl_tcp_port = static_cast<uint16_t>(ctrl_port);
            rank_defined[r] = true;
        }

        for (uint32_t r = 0; r < 16u; ++r) {
            if (!rank_defined[r]) {
                if (out_err) *out_err = "cluster.conf: missing rank " + std::to_string(r);
                return false;
            }
            t.grid_to_rank[t.ranks[r].island_group][t.ranks[r].island_pos] = r;
            t.node_idx_to_rank[t.ranks[r].logical_node_idx] = r;
        }
        for (uint32_t r = 0; r < 16u; ++r) {
            t.ranks[r].sibling_rank = t.intra_switch_sibling_rank(r);
            t.ranks[r].direct_peer_rank = t.cross_island_direct_partner_rank(r);
        }
        if (!t.validate_k2k8_invariants()) {
            if (out_err) *out_err = "cluster.conf: failed K2xK8 bipartite/sibling symmetry check";
            return false;
        }
        out = t;
        return true;
    }
};

} // namespace s16

#endif /* S16_TOPO_HPP_ */
