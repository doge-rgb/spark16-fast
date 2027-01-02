"""
Silicon-calibrated hardware, topology, checkpoint, and SGLang baseline specs.

Matches frozen C/C++ headers `include/s16_config.h`, `include/s16_topo.hpp`,
and `docs/roofline-and-targets.md` bit-for-bit. Zero private IPs or hostnames.
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import Dict, List, Optional, Tuple

BENCHMARK_STATUS_SPARK16_FAST = "not measured (cluster powered off for cooling)"

TARGET_PROVENANCE = (
    "Blackfrost-Research/Kimi-K3.1-Pro-DERISKED-v2"
    "@85018f0b8b8724ae033e283a58e4562b7b6e2584"
)
DSPARK_PROVENANCE = (
    "Inferact/Kimi-K3.1-Pro-DSpark"
    "@50f5a10c9385fb9a225c534dda8f7a1f5ae87110"
)
SGLANG_CONTAINER_DIGEST = (
    "lmsysorg/sglang:spark"
    "@sha256:7627fd3644f0fd606d3ca62fd294fe5f1501fa10ed3f33f3f6090264e4b10676"
)


@dataclass(frozen=True)
class Gb10NodeSpec:
    """Measured single-node NVIDIA GB10 Grace-Blackwell (sm_121a) specification."""

    sm_arch: str = "sm_121a"
    has_tcgen05: bool = False
    has_tmem: bool = False
    num_sms: int = 48
    max_optin_smem_bytes: int = 101_376  # Hard 99.0 KiB opt-in ceiling per SM
    l2_cache_bytes: int = 25_165_824     # 24 MiB L2 cache
    gpc_clock_cap_mhz: int = 2200

    # Measured Tensor Core throughput at 2,200 MHz production clock cap
    tflops_mxfp8_mxfp4: float = 214.00
    tflops_mxfp8_mxfp8: float = 213.68
    tflops_bf16: float = 107.06

    # Measured L2 and 256-bit LPDDR5x-8533 UMA bandwidths (decimal GB/s = 1e9 B/s)
    l2_hot_cuda_malloc_gbps: float = 1524.4
    l2_wait_prefetch_gbps: float = 1374.6
    l2_host_register_gbps: float = 438.6
    uma_peak_gbps: float = 273.0
    uma_sustained_gbps: float = 245.0
    uma_sustained_min_gbps: float = 235.0
    uma_sustained_max_gbps: float = 248.0

    # 128 GB UMA capacity and mandatory OS safety floor (binary GiB = 2^30 B)
    physical_ram_gib: float = 128.0
    linux_mem_total_gib: float = 121.63
    clean_mem_available_min_gib: float = 117.89
    clean_mem_available_max_gib: float = 118.62
    # Apply the same production reserve throughout the measured range.
    uma_safe_floor_min_gib: float = 10.0  # S16_GB10_UMA_SAFE_FLOOR_BYTES
    uma_safe_floor_default_gib: float = uma_safe_floor_min_gib
    uma_safe_floor_max_gib: float = uma_safe_floor_min_gib
    safe_envelope_min_gib: float = clean_mem_available_min_gib - uma_safe_floor_max_gib
    safe_envelope_max_gib: float = clean_mem_available_max_gib - uma_safe_floor_min_gib

    # Storage & spark-00 root filesystem guard
    nvme_seq_read_gbps: float = 13.0
    spark00_free_root_gib: float = 24.4
    spark00_root_guard_gib: float = 16.0

    # Compact-chassis motherboard VRM acpitz thermal thresholds (Celsius)
    vrm_pace_warn_c: float = 78.0
    vrm_cooldown_resume_c: float = 79.5
    vrm_pace_hold_c: float = 81.5
    vrm_emergency_abort_c: float = 84.5
    vrm_hard_trip_c: float = 85.5

    # Interleaved 20-core ARMv9.2-A logical CPU layout
    x925_pcores: Tuple[int, ...] = (5, 6, 7, 8, 9, 15, 16, 17, 18, 19)
    a725_ecores: Tuple[int, ...] = (0, 1, 2, 3, 4, 10, 11, 12, 13, 14)

    @property
    def bf16_ridge_flops_per_byte(self) -> float:
        return (self.tflops_bf16 * 1e3) / self.uma_sustained_gbps

    @property
    def bf16_ridge_tokens(self) -> float:
        # 2 FLOPs per MAC / 2 bytes per BF16 weight = 1.0 FLOP/B per active token
        return self.bf16_ridge_flops_per_byte

    @property
    def mxfp4_ridge_flops_per_byte(self) -> float:
        return (self.tflops_mxfp8_mxfp4 * 1e3) / self.uma_sustained_gbps

    @property
    def mxfp4_ridge_tokens_per_expert(self) -> float:
        # Matches docs/roofline-and-targets.md §1: 873.5 FLOP/B * 0.53125 B/param = 464.0
        bytes_per_param = 0.5 + (1.0 / 32.0)
        return self.mxfp4_ridge_flops_per_byte * bytes_per_param


@dataclass(frozen=True)
class HcaEndpointSpec:
    role: str          # "sw_r0", "sw_r1", "dr_r0", "dr_r1"
    hca_name: str      # e.g. "rocep1s0f0"
    netdev_name: str   # e.g. "enp1s0f0np0"
    pcie_bdf: str      # e.g. "0000:01:00.0"
    ipv4_cidr: str     # RFC 2544 logical subnet e.g. "198.18.11.18/24"
    phys_port: int     # 0 (P0) or 1 (P1)
    pcie_rail: int     # 0 (domain 0000) or 1 (domain 0002)
    is_switch: bool


@dataclass(frozen=True)
class NodeRankSpec:
    rank: int
    logical_node_idx: int
    logical_name: str
    island_group: int       # 0 = Island A (CRS804-A), 1 = Island B (CRS804-B)
    island_pos: int         # 0..7 slot on switch
    switch_phys_port: int   # 0 = P0, 1 = P1 (P1 on spark-06, 08, 09, 10)
    direct_phys_port: int   # 1 = P1, 0 = P0 (P0 on spark-06, 08, 09, 10)
    sibling_rank: int       # Intra-switch pos^1 sibling (= rank ^ 1)
    direct_peer_rank: int   # Cross-island 1:1 DAC partner at (1-group, pos)
    ctrl_tcp_port: int
    http_port: int          # 8199 on rank 0, 0 on worker ranks 1..15
    hcas: Tuple[HcaEndpointSpec, HcaEndpointSpec, HcaEndpointSpec, HcaEndpointSpec]

    @property
    def has_swapped_ports(self) -> bool:
        return self.switch_phys_port == 1 and self.direct_phys_port == 0


def _make_hca(role: str, phys_port: int, pcie_rail: int, is_switch: bool, cidr: str) -> HcaEndpointSpec:
    if phys_port == 0 and pcie_rail == 0:
        hca, netdev, bdf = "rocep1s0f0", "enp1s0f0np0", "0000:01:00.0"
    elif phys_port == 0 and pcie_rail == 1:
        hca, netdev, bdf = "roceP2p1s0f0", "enP2p1s0f0np0", "0002:01:00.0"
    elif phys_port == 1 and pcie_rail == 0:
        hca, netdev, bdf = "rocep1s0f1", "enp1s0f1np1", "0000:01:00.1"
    else:
        hca, netdev, bdf = "roceP2p1s0f1", "enP2p1s0f1np1", "0002:01:00.1"
    return HcaEndpointSpec(
        role=role,
        hca_name=hca,
        netdev_name=netdev,
        pcie_bdf=bdf,
        ipv4_cidr=cidr,
        phys_port=phys_port,
        pcie_rail=pcie_rail,
        is_switch=is_switch,
    )


def _make_rank(
    rank: int,
    node_idx: int,
    name: str,
    group: int,
    pos: int,
    sw_port: int,
    dr_port: int,
    sibling_rank: int,
    direct_peer_rank: int,
    sw_ip0: str,
    sw_ip1: str,
    dr_ip0: str,
    dr_ip1: str,
    ctrl_port: Optional[int] = None,
) -> NodeRankSpec:
    cp = (29500 + rank) if ctrl_port is None else ctrl_port
    return NodeRankSpec(
        rank=rank,
        logical_node_idx=node_idx,
        logical_name=name,
        island_group=group,
        island_pos=pos,
        switch_phys_port=sw_port,
        direct_phys_port=dr_port,
        sibling_rank=sibling_rank,
        direct_peer_rank=direct_peer_rank,
        ctrl_tcp_port=cp,
        http_port=8199 if rank == 0 else 0,
        hcas=(
            _make_hca("sw_r0", sw_port, 0, True, sw_ip0),
            _make_hca("sw_r1", sw_port, 1, True, sw_ip1),
            _make_hca("dr_r0", dr_port, 0, False, dr_ip0),
            _make_hca("dr_r1", dr_port, 1, False, dr_ip1),
        ),
    )


# Exact 16-node K_2 □ K_8 table matching S16ClusterTopology::default_spark16()
RANK_TABLE: Tuple[NodeRankSpec, ...] = (
    _make_rank(0,  7,  "spark-07", 0, 7, 0, 1, 1,  3,  "198.18.11.18/24", "198.18.12.18/24", "198.18.45.8/24",  "198.18.46.8/24"),
    _make_rank(1,  6,  "spark-06", 0, 6, 1, 0, 0,  2,  "198.18.11.17/24", "198.18.12.17/24", "198.18.43.7/24",  "198.18.44.7/24"),
    _make_rank(2,  9,  "spark-09", 1, 6, 1, 0, 3,  1,  "198.18.21.20/24", "198.18.22.20/24", "198.18.43.10/24", "198.18.44.10/24"),
    _make_rank(3,  11, "spark-11", 1, 7, 0, 1, 2,  0,  "198.18.21.22/24", "198.18.22.22/24", "198.18.45.12/24", "198.18.46.12/24"),
    _make_rank(4,  15, "spark-15", 1, 0, 0, 1, 5,  15, "198.18.21.26/24", "198.18.22.26/24", "198.18.31.16/24", "198.18.32.16/24"),
    _make_rank(5,  14, "spark-14", 1, 1, 0, 1, 4,  14, "198.18.21.25/24", "198.18.22.25/24", "198.18.33.15/24", "198.18.34.15/24"),
    _make_rank(6,  13, "spark-13", 1, 2, 0, 1, 7,  13, "198.18.21.24/24", "198.18.22.24/24", "198.18.35.14/24", "198.18.36.14/24"),
    _make_rank(7,  12, "spark-12", 1, 3, 0, 1, 6,  12, "198.18.21.23/24", "198.18.22.23/24", "198.18.37.13/24", "198.18.38.13/24"),
    _make_rank(8,  10, "spark-10", 1, 5, 1, 0, 9,  11, "198.18.21.21/24", "198.18.22.21/24", "198.18.41.11/24", "198.18.42.11/24"),
    _make_rank(9,  8,  "spark-08", 1, 4, 1, 0, 8,  10, "198.18.21.19/24", "198.18.22.19/24", "198.18.39.9/24",  "198.18.40.9/24"),
    _make_rank(10, 4,  "spark-04", 0, 4, 0, 1, 11, 9,  "198.18.11.15/24", "198.18.12.15/24", "198.18.39.5/24",  "198.18.40.5/24"),
    _make_rank(11, 5,  "spark-05", 0, 5, 0, 1, 10, 8,  "198.18.11.16/24", "198.18.12.16/24", "198.18.41.6/24",  "198.18.42.6/24"),
    _make_rank(12, 3,  "spark-03", 0, 3, 0, 1, 13, 7,  "198.18.11.14/24", "198.18.12.14/24", "198.18.37.4/24",  "198.18.38.4/24"),
    _make_rank(13, 2,  "spark-02", 0, 2, 0, 1, 12, 6,  "198.18.11.13/24", "198.18.12.13/24", "198.18.35.3/24",  "198.18.36.3/24"),
    _make_rank(14, 1,  "spark-01", 0, 1, 0, 1, 15, 5,  "198.18.11.12/24", "198.18.12.12/24", "198.18.33.2/24",  "198.18.34.2/24"),
    _make_rank(15, 0,  "spark-00", 0, 0, 0, 1, 14, 4,  "198.18.11.11/24", "198.18.12.11/24", "198.18.31.1/24",  "198.18.32.1/24"),
)


@dataclass(frozen=True)
class K2K8FabricSpec:
    """Measured 16-node K_2 □ K_8 4-HCA ConnectX-7 RoCEv2 fabric specification."""

    world_size: int = 16
    num_islands: int = 2
    nodes_per_island: int = 8
    cross_island_lanes: int = 8
    hcas_per_node: int = 4

    # RoCEv2 production configuration
    eth_mtu_bytes: int = 1500
    ibv_path_mtu_enum: int = 3       # S16IbvMtu::kMtu1024
    ibv_path_mtu_bytes: int = 1024
    gid_index: int = 3               # IPv4-mapped RoCE v2
    hop_limit: int = 1
    traffic_class: int = 0
    qp_timeout: int = 10
    retry_cnt: int = 7
    rnr_retry: int = 7

    # Measured wire rates and latencies
    single_rail_gbps_bits: float = 109.0
    single_rail_GBps: float = 13.6
    dual_rail_gbps_bits: float = 196.0
    dual_rail_GBps: float = 23.5
    chip_dual_port_unidir_GBps: float = 28.0
    bisection_unidir_tbps: float = 1.6
    bisection_bidir_tbps: float = 3.2

    rdma_write_16b_us: float = 1.43
    pair_local_4k_us: float = 13.87
    pair_local_24k_us: float = 15.74
    pair_local_128k_us: float = 25.43
    ar16_measured_10k_us: float = 44.34
    ar16_measured_60k_us: float = 49.32
    ar16_measured_320k_us: float = 86.50
    ar16_measured_10m_ms: float = 1.429
    ar16_measured_40m_ms: float = 4.964
    ar16_measured_80m_ms: float = 9.871
    nccl_ring16_small_us: float = 320.0

    # Thresholds matching include/s16_topo.hpp
    max_blueflame_inline_bytes: int = 512
    single_rail_threshold_bytes: int = 16_384
    ar16_two_hop_max_bytes: int = 7_168
    xor_pacing_threshold_bytes: int = 524_288
    k8_xor_phases: int = 7
    owner_cache_ways: int = 8


def compute_topo_fnv1a64(
    ranks: Tuple[NodeRankSpec, ...] = RANK_TABLE,
    world_size: int = 16,
    eth_mtu_bytes: int = 1500,
    path_mtu_enum: int = 3,
    gid_index: int = 3,
    traffic_class: int = 0,
) -> int:
    """Exact twin of `S16ClusterTopology::fnv1a64_digest()` in `include/s16_topo.hpp`."""
    h = 14695981039346656037
    prime = 1099511628211
    mask64 = 0xFFFFFFFFFFFFFFFF

    def mix_u8(b: int) -> None:
        nonlocal h
        h ^= (b & 0xFF)
        h = (h * prime) & mask64

    def mix_u32(v: int) -> None:
        mix_u8(v & 0xFF)
        mix_u8((v >> 8) & 0xFF)
        mix_u8((v >> 16) & 0xFF)
        mix_u8((v >> 24) & 0xFF)

    mix_u32(world_size)
    mix_u32(eth_mtu_bytes)
    mix_u8(path_mtu_enum)
    mix_u8(gid_index)
    mix_u8(traffic_class)
    for r in range(min(world_size, len(ranks))):
        e = ranks[r]
        mix_u32(e.rank)
        mix_u32(e.logical_node_idx)
        mix_u8(e.island_group)
        mix_u8(e.island_pos)
        mix_u8(e.switch_phys_port)
        mix_u8(e.direct_phys_port)
        mix_u32(e.sibling_rank)
        mix_u32(e.direct_peer_rank)
    return h


def validate_k2k8_topology(ranks: Tuple[NodeRankSpec, ...] = RANK_TABLE) -> Tuple[bool, str]:
    """Validates all K_2 □ K_8 bipartite, sibling, port, and RFC 2544 subnet invariants."""
    if len(ranks) != 16:
        return False, f"expected 16 ranks, got {len(ranks)}"

    seen_nodes = set()
    grid: Dict[Tuple[int, int], int] = {}
    subnets_by_domain: Dict[str, str] = {}

    for r_idx, e in enumerate(ranks):
        if e.rank != r_idx:
            return False, f"rank index mismatch at {r_idx}: {e.rank}"
        if not (0 <= e.logical_node_idx < 16):
            return False, f"node_idx out of range on rank {r_idx}"
        if e.logical_name != f"spark-{e.logical_node_idx:02d}":
            return False, f"invalid logical name {e.logical_name}"
        if e.island_group not in (0, 1) or not (0 <= e.island_pos < 8):
            return False, f"invalid island (group, pos) on rank {r_idx}"
        if e.switch_phys_port + e.direct_phys_port != 1:
            return False, f"switch/direct ports must be distinct P0/P1 on rank {r_idx}"
        if e.logical_node_idx in seen_nodes:
            return False, f"duplicate logical node {e.logical_name}"
        if (e.island_group, e.island_pos) in grid:
            return False, f"duplicate switch slot ({e.island_group}, {e.island_pos})"
        seen_nodes.add(e.logical_node_idx)
        grid[(e.island_group, e.island_pos)] = r_idx

        for hca in e.hcas:
            if not hca.ipv4_cidr.startswith("198.18.") or not hca.ipv4_cidr.endswith("/24"):
                return False, f"non-RFC2544 CIDR {hca.ipv4_cidr} on {e.logical_name}"
            prefix = ".".join(hca.ipv4_cidr.split("/")[0].split(".")[:3])
            domain = (
                f"sw_g{e.island_group}_r{hca.pcie_rail}"
                if hca.is_switch
                else f"dr_pos{e.island_pos}_r{hca.pcie_rail}"
            )
            prev_dom = subnets_by_domain.get(prefix)
            if prev_dom is not None and prev_dom != domain:
                return False, f"subnet /24 collision on {prefix}: {prev_dom} vs {domain}"
            subnets_by_domain[prefix] = domain

    for r_idx, e in enumerate(ranks):
        expected_sib = grid[(e.island_group, e.island_pos ^ 1)]
        if e.sibling_rank != (r_idx ^ 1) or e.sibling_rank != expected_sib:
            return False, f"sibling invariant broken on rank {r_idx}"
        expected_dp = grid[(1 - e.island_group, e.island_pos)]
        if e.direct_peer_rank != expected_dp:
            return False, f"direct partner invariant broken on rank {r_idx}"

    if len(subnets_by_domain) != 20:
        return False, f"expected 20 disjoint /24 subnets, got {len(subnets_by_domain)}"

    return True, "OK"


def parse_cluster_conf_text(conf_text: str) -> Tuple[Dict[str, str], Tuple[NodeRankSpec, ...]]:
    """
    Parses `scripts/cluster16.conf.example` using the exact grammar of
    `S16ClusterTopology::parse_cluster_conf()` in `include/s16_topo.hpp`.
    """
    kv: Dict[str, str] = {}
    raw_rows: Dict[int, Tuple[int, str, int, int, int, int, str, str, str, str, int]] = {}

    for line_no, raw in enumerate(conf_text.splitlines(), start=1):
        line = raw.split("#", 1)[0].strip()
        if not line:
            continue
        if "=" in line and not line.startswith("rank "):
            k, v = line.split("=", 1)
            kv[k.strip()] = v.strip()
            continue

        parts = line.split()
        if len(parts) not in (11, 12) or parts[0] != "rank":
            raise ValueError(f"cluster.conf:{line_no}: malformed rank row: {line!r}")
        r = int(parts[1])
        node_name = parts[2]
        grp = int(parts[3])
        slot = int(parts[4])
        sw_p_str, dr_p_str = parts[5], parts[6]
        sw_ip0, sw_ip1, dr_ip0, dr_ip1 = parts[7], parts[8], parts[9], parts[10]
        ctrl_port = int(parts[11]) if len(parts) == 12 else (29500 + r)

        if r in raw_rows or not (0 <= r < 16):
            raise ValueError(f"cluster.conf:{line_no}: invalid or duplicate rank {r}")
        if len(node_name) != 8 or not node_name.startswith("spark-") or not node_name[6:].isdigit():
            raise ValueError(f"cluster.conf:{line_no}: invalid logical node name {node_name!r}")
        node_idx = int(node_name[6:])
        if sw_p_str not in ("P0", "P1") or dr_p_str not in ("P0", "P1") or sw_p_str == dr_p_str:
            raise ValueError(f"cluster.conf:{line_no}: ports must be distinct P0/P1")
        sw_p = 0 if sw_p_str == "P0" else 1
        dr_p = 0 if dr_p_str == "P0" else 1
        raw_rows[r] = (
            node_idx,
            node_name,
            grp,
            slot,
            sw_p,
            dr_p,
            sw_ip0,
            sw_ip1,
            dr_ip0,
            dr_ip1,
            ctrl_port,
        )

    if kv.get("world_size", "16") != "16":
        raise ValueError("cluster.conf: world_size must be 16")
    if len(raw_rows) != 16:
        raise ValueError(f"cluster.conf: expected 16 ranks, found {len(raw_rows)}")

    grid: Dict[Tuple[int, int], int] = {}
    for r, row in raw_rows.items():
        grid[(row[2], row[3])] = r

    built: List[NodeRankSpec] = []
    for r in range(16):
        node_idx, name, grp, slot, sw_p, dr_p, sw0, sw1, dr0, dr1, cp = raw_rows[r]
        sib = grid[(grp, slot ^ 1)]
        dp = grid[(1 - grp, slot)]
        built.append(
            _make_rank(r, node_idx, name, grp, slot, sw_p, dr_p, sib, dp, sw0, sw1, dr0, dr1, cp)
        )

    ranks_tuple = tuple(built)
    ok, reason = validate_k2k8_topology(ranks_tuple)
    if not ok:
        raise ValueError(f"cluster.conf failed K2xK8 validation: {reason}")
    return kv, ranks_tuple


@dataclass(frozen=True)
class KimiK31ModelSpec:
    """Ground-truth Kimi K3.1 Pro (DERISKED-v2) + companion DSpark specification."""

    repo: str = "Blackfrost-Research/Kimi-K3.1-Pro-DERISKED-v2"
    revision: str = "85018f0b8b8724ae033e283a58e4562b7b6e2584"
    dspark_repo: str = "Inferact/Kimi-K3.1-Pro-DSpark"
    dspark_revision: str = "50f5a10c9385fb9a225c534dda8f7a1f5ae87110"

    total_params: int = 2_780_095_495_552
    active_params_per_token: int = 104_352_612_352
    active_bf16_dense_params: int = 55_732_000_000
    active_mxfp4_routed_params: int = 48_620_612_352
    checkpoint_bytes: int = 1_561_217_377_280      # 1,454.068 GiB across 96 shards
    routed_mxfp4_total_bytes: int = 1_446_456_066_048
    unquantized_dense_total_bytes: int = 114_761_311_232
    dspark_checkpoint_bytes: int = 4_959_959_810   # file size for the 62-tensor draft revision

    derisked_modified_bf16_tensors: int = 1048     # 120 DWM (L24..L83) + 928 ortho SFT
    derisked_modified_mxfp4_bytes: int = 0         # Mandatory lossless BF16 default reason

    vocab_size: int = 163_840
    hidden_size: int = 7168
    dense_intermediate_size: int = 33_792
    num_layers: int = 93
    num_kda_layers: int = 69
    num_mla_layers: int = 24
    num_dense_mlp_layers: int = 1
    num_moe_layers: int = 92
    max_position_embeddings: int = 1_048_576
    verified_kv_pool_tokens: int = 1_049_600

    # KDA & Sparse-MLA+DSA dimensions
    kda_num_heads: int = 96
    kda_head_dim: int = 128
    kda_short_conv_kernel: int = 4
    mla_num_heads: int = 96
    q_lora_rank: int = 1536
    kv_lora_rank: int = 512
    qk_nope_head_dim: int = 128
    qk_rope_head_dim: int = 64  # Strict NoPE unrotated MQA channels
    v_head_dim: int = 128
    dsa_index_topk: int = 2048
    dsa_index_num_heads: int = 32
    dsa_index_head_dim: int = 128

    # Latent MoE dimensions
    num_experts: int = 896
    num_experts_per_token: int = 16
    num_shared_experts: int = 2
    moe_intermediate_size: int = 3072
    shared_intermediate_size: int = 6144
    routed_expert_hidden_size: int = 3584
    mxfp4_group_size: int = 32

    # Companion DSpark drafter
    dspark_tap_layers: Tuple[int, ...] = (75, 79, 83, 87, 91)
    dspark_num_layers: int = 5
    dspark_num_kv_heads: int = 16
    dspark_head_dim: int = 64
    dspark_sliding_window: int = 2048
    dspark_block_size: int = 7
    dspark_markov_rank: int = 512
    dspark_max_tree_nodes: int = 32

    @property
    def active_gflops_bf16_per_token(self) -> float:
        return (2.0 * self.active_bf16_dense_params) / 1e9

    @property
    def active_gflops_mxfp4_per_token(self) -> float:
        return (2.0 * self.active_mxfp4_routed_params) / 1e9

    @property
    def active_gflops_total_per_token(self) -> float:
        return (2.0 * self.active_params_per_token) / 1e9

    @property
    def single_expert_mxfp4_bytes(self) -> int:
        # w1 + w3: 2 * ([3072, 1792] U8 + [3072, 112] UE8M0)
        # w2:      [3584, 1536] U8 + [3584, 96] UE8M0
        w13 = 2 * ((self.moe_intermediate_size * (self.routed_expert_hidden_size // 2)) +
                   (self.moe_intermediate_size * (self.routed_expert_hidden_size // 32)))
        w2 = ((self.routed_expert_hidden_size * (self.moe_intermediate_size // 2)) +
              (self.routed_expert_hidden_size * (self.moe_intermediate_size // 32)))
        return w13 + w2  # 17,551,360 B (~17.55 MB)

    def mla_layer_indices(self) -> Tuple[int, ...]:
        return tuple(
            l for l in range(self.num_layers) if (l % 4 == 3) or (l == 92)
        )


@dataclass(frozen=True)
class SglangBaselineEntry:
    test_date: str
    profile_id: str
    parallelism: str
    is_historical: bool
    c1_decode_tok_s: Optional[float]
    c8_agg_decode_tok_s: Optional[float]
    c16_plus_status: str
    cold_65k_ttft_s: Optional[float]
    cold_65k_tok_s: Optional[float]
    cold_65k_rdma_tb: Optional[float]
    warm_65k_ttft_s: Optional[float]
    cold_1m_status: str
    decode_status: str
    notes: str


# Strictly ordered NEWEST-FIRST per AGENTS.md and docs/roofline-and-targets.md
SGLANG_BASELINES_NEWEST_FIRST: Tuple[SglangBaselineEntry, ...] = (
    SglangBaselineEntry(
        test_date="2026-12-26",
        profile_id="R6v5",
        parallelism="TP=16, EP=8, MoE-TP=2, PP=1 (8-lane Verbs, OwnerCache, Situ, b12x KDA, BF16 DSpark8, VRM 25ms/chunk pace)",
        is_historical=False,
        c1_decode_tok_s=37.60,  # python_codegen committed (math 33.00, tools 26.59, zh_qa 16.16)
        c8_agg_decode_tok_s=None,
        c16_plus_status="not measured",
        cold_65k_ttft_s=None,
        cold_65k_tok_s=None,
        cold_65k_rdma_tb=None,
        warm_65k_ttft_s=None,
        cold_1m_status="not measured",
        decode_status="PASS",
        notes="4/4 quality gate PASS (mean accept_len=3.514); 1,049,600-tok pool allocated; 1M cold not measured (powered off for cooling)",
    ),
    SglangBaselineEntry(
        test_date="2026-12-26",
        profile_id="R6v4",
        parallelism="TP=16, EP=8, MoE-TP=2, PP=1 (8-lane Verbs, OwnerCache, Situ, b12x KDA, BF16 DSpark8, unpaced prefill)",
        is_historical=False,
        c1_decode_tok_s=28.15,  # 126.33 ms/step long-thinking mean (short C=1: 23.38, C=4 agg: 45.95)
        c8_agg_decode_tok_s=49.89,
        c16_plus_status="not measured",
        cold_65k_ttft_s=None,
        cold_65k_tok_s=None,
        cold_65k_rdma_tb=None,
        warm_65k_ttft_s=None,
        cold_1m_status="failed",
        decode_status="PASS",
        notes="Primary decode & concurrency anchor; near-1M cold prefill failed at 112,640 tok (190 s) on VRM acpitz=85.5 C cutoff",
    ),
    SglangBaselineEntry(
        test_date="2026-12-25",
        profile_id="R6v2",
        parallelism="TP=16, EP=8, MoE-TP=2, PP=1 (8-lane Verbs, OwnerCache, Situ, BF16 DSpark8, c2048)",
        is_historical=False,
        c1_decode_tok_s=30.68,  # 65K warm decode (25.94 cold; 8K: 31.28/32.89; 32K: 32.41)
        c8_agg_decode_tok_s=None,
        c16_plus_status="not measured",
        cold_65k_ttft_s=99.164,
        cold_65k_tok_s=660.87,
        cold_65k_rdma_tb=16.50,
        warm_65k_ttft_s=0.527,
        cold_1m_status="not measured",
        decode_status="PASS",
        notes="Primary 8K/32K/65K context anchor; exact needle match on all rungs; 16.50 TB switch RDMA measured at 65K cold",
    ),
    SglangBaselineEntry(
        test_date="2026-12-24",
        profile_id="R3",
        parallelism="TP=16, EP=8, MoE-TP=2, PP=1 (8-lane Verbs, Situ, OwnerCache, speculative OFF)",
        is_historical=False,
        c1_decode_tok_s=12.50,  # 79.96 ms/step non-speculative M=1 baseline
        c8_agg_decode_tok_s=None,
        c16_plus_status="not measured",
        cold_65k_ttft_s=None,
        cold_65k_tok_s=None,
        cold_65k_rdma_tb=None,
        warm_65k_ttft_s=None,
        cold_1m_status="not measured",
        decode_status="PASS",
        notes="Primary M=1 non-speculative target forward latency anchor (79.96 ms/step)",
    ),
    SglangBaselineEntry(
        test_date="2026-12-17",
        profile_id="Config C / D4",
        parallelism="[Historical] 7-Link TP=16, EP=2 (NCCL RoCE, Marlin, Triton DSA, DSpark8, thinking=False)",
        is_historical=True,
        c1_decode_tok_s=24.35,
        c8_agg_decode_tok_s=None,
        c16_plus_status="not measured",
        cold_65k_ttft_s=150.809,
        cold_65k_tok_s=436.3,
        cold_65k_rdma_tb=None,
        warm_65k_ttft_s=None,
        cold_1m_status="partial",
        decode_status="PASS",
        notes="Historical 7-link baseline; 1M cold (2,481.641 s, 421.3 tok/s) partial due to wrong needle under thinking=False",
    ),
    SglangBaselineEntry(
        test_date="2026-12-06",
        profile_id="PP=15",
        parallelism="[Historical] 15-Node PP=15, TP=1 (Marlin, Triton DSA, DSpark8, 3 cross-island links)",
        is_historical=True,
        c1_decode_tok_s=3.64,  # 2.68-4.60 tok/s C=1; 6.13 tok/s C=2 agg
        c8_agg_decode_tok_s=None,
        c16_plus_status="not measured",
        cold_65k_ttft_s=None,
        cold_65k_tok_s=None,
        cold_65k_rdma_tb=None,
        warm_65k_ttft_s=None,
        cold_1m_status="not measured",
        decode_status="PASS",
        notes="Superseded initial 15-node pipeline-parallel bringup baseline",
    ),
)

GB10_NODE = Gb10NodeSpec()
K2K8_FABRIC = K2K8FabricSpec()
KIMI_K31_MODEL = KimiK31ModelSpec()
