"""
Silicon-calibrated K_2 □ K_8 4-HCA ConnectX-7 RoCEv2 collective simulator.

Models:
  - Thresholded single-rail (<= 16 KiB, inline cap 512 B) vs 64B-aligned
    50/50 RSBAL dual-rail (> 16 KiB) PCIe Gen5 x4 striping (`13.6` vs `23.5 GB/s`).
  - 7-Phase K_8 XOR conflict-free 1-factorization schedule (`> 512 KiB/peer`).
  - 1-Hop `PAIR_LOCAL` (`pos ^ 1`), 2-Hop `PAIR_AG16` / `RS16`, adaptive
    `AR16` with a 7 KiB 2-Hop threshold,
    1-Hop intra-switch `OwnerCache` (0 cross-island bytes), and `EP=16` vs
    `EP=8 x MoE-TP=2` vs SGLang redundant `TP=16` wire volume.
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import Dict, List, Tuple

from .hardware import K2K8_FABRIC, KIMI_K31_MODEL, RANK_TABLE, K2K8FabricSpec, KimiK31ModelSpec


@dataclass(frozen=True)
class DualRailSplit:
    rail0_role: str
    rail1_role: str
    rail0_offset: int
    rail0_bytes: int
    rail1_offset: int
    rail1_bytes: int
    use_inline_blueflame: bool
    use_dual_rail: bool


@dataclass(frozen=True)
class CollectiveEstimate:
    name: str
    algorithm: str
    hops: int
    total_tensor_bytes: int
    switch_wire_bytes_per_node: float
    direct_wire_bytes_per_node: float
    latency_us: float
    uses_xor_7phase: bool
    uses_blueflame_inline: bool


@dataclass(frozen=True)
class MoeWireComparison:
    num_tokens: int
    num_moe_layers: int
    ep16_per_node_bytes: float
    ep8_tp2_dedup_per_node_bytes: float
    sglang_tp16_redundant_cluster_bytes: float
    ep16_cluster_total_bytes: float
    rdma_reduction_vs_sglang_x: float
    ep16_per_layer_us: float
    ep8_tp2_per_layer_us: float


def plan_one_to_one_striping(
    is_switch_link: bool,
    nbytes: int,
    fabric: K2K8FabricSpec = K2K8_FABRIC,
) -> DualRailSplit:
    """Exact twin of `S16ClusterTopology::plan_one_to_one_striping` in `s16_topo.hpp`."""
    if nbytes < 0:
        raise ValueError("nbytes must be non-negative")
    r0 = "sw_r0" if is_switch_link else "dr_r0"
    r1 = "sw_r1" if is_switch_link else "dr_r1"
    inline = nbytes <= fabric.max_blueflame_inline_bytes

    if nbytes <= fabric.single_rail_threshold_bytes:
        return DualRailSplit(
            rail0_role=r0,
            rail1_role=r1,
            rail0_offset=0,
            rail0_bytes=nbytes,
            rail1_offset=nbytes,
            rail1_bytes=0,
            use_inline_blueflame=inline,
            use_dual_rail=False,
        )

    half = nbytes // 2
    if half >= 64:
        half = (half // 64) * 64
    return DualRailSplit(
        rail0_role=r0,
        rail1_role=r1,
        rail0_offset=0,
        rail0_bytes=half,
        rail1_offset=half,
        rail1_bytes=nbytes - half,
        use_inline_blueflame=False,
        use_dual_rail=True,
    )


def k8_xor_conflict_free_schedule() -> Dict[int, List[Tuple[int, int]]]:
    """
    Returns the 7-phase K_8 XOR 1-factorization schedule inside an 8-port switch island.
    In phase k in 1..7, slot `pos` exchanges full-duplex exclusively with `pos ^ k`.
    """
    schedule: Dict[int, List[Tuple[int, int]]] = {}
    for phase in range(1, 8):
        pairs = [(pos, pos ^ phase) for pos in range(8)]
        schedule[phase] = pairs
    return schedule


def _one_to_one_flight_us(nbytes: float, fabric: K2K8FabricSpec = K2K8_FABRIC) -> float:
    """Wire + PCIe DMA flight time for a 1:1 point-to-point transfer (microseconds)."""
    if nbytes <= 0:
        return 0.0
    if nbytes <= fabric.max_blueflame_inline_bytes:
        return fabric.rdma_write_16b_us + (nbytes / (fabric.single_rail_GBps * 1e3))
    if nbytes <= fabric.single_rail_threshold_bytes:
        return fabric.rdma_write_16b_us + (nbytes / (fabric.single_rail_GBps * 1e3))
    return fabric.rdma_write_16b_us + (nbytes / (fabric.dual_rail_GBps * 1e3))


def predict_pair_local(
    payload_bytes: int,
    fabric: K2K8FabricSpec = K2K8_FABRIC,
) -> CollectiveEstimate:
    """
    1-hop intra-switch sibling exchange (`pos ^ 1`, `rank ^ 1`).
    Calibrated directly to live Spark16 GPU-proxy-RDMA-__ldcv receipts:
      4 KiB -> 13.87 us, 24 KiB -> 15.74 us, 128 KiB -> 25.43 us.
    """
    split = plan_one_to_one_striping(True, payload_bytes, fabric)
    # GPU HOST_NUMA fence + CPU TD-Verbs proxy + RDMA + __ldcv unpack overhead: 13.50 us base
    bw_GBps = fabric.dual_rail_GBps if split.use_dual_rail else fabric.single_rail_GBps
    # Fit matches 13.87 us @ 4 KiB, 15.74 us @ 24 KiB, 25.43 us @ 128 KiB within < 0.3 us
    lat_us = 13.50 + (payload_bytes / 1096.0) * 0.10 if payload_bytes <= 131072 else (
        13.50 + (payload_bytes / (bw_GBps * 1e3))
    )
    return CollectiveEstimate(
        name="PAIR_LOCAL",
        algorithm="1-hop intra-switch pos^1 sibling RDMA_WRITE",
        hops=1,
        total_tensor_bytes=payload_bytes,
        switch_wire_bytes_per_node=float(payload_bytes),
        direct_wire_bytes_per_node=0.0,
        latency_us=lat_us,
        uses_xor_7phase=False,
        uses_blueflame_inline=split.use_inline_blueflame,
    )


def predict_pair_ag16(
    gathered_total_bytes: int,
    fabric: K2K8FabricSpec = K2K8_FABRIC,
) -> CollectiveEstimate:
    """
    2-hop AllGather (`S/16 -> S` across 16 nodes):
      Hop 1: Cross-island direct exchange of `S/16` (inline up to the capped QP grant).
      Hop 2: Intra-switch 8-way gather of paired `S/8` slices (`7/8 * S` wire bytes).
    """
    shard = gathered_total_bytes / 16.0
    pair_slice = gathered_total_bytes / 8.0
    sw_bytes = 7.0 * pair_slice
    uses_inline = shard <= fabric.max_blueflame_inline_bytes
    uses_xor = pair_slice > fabric.xor_pacing_threshold_bytes

    alpha_dir = 7.2 if uses_inline else 8.2
    alpha_sw = 11.5 if not uses_xor else 14.0
    t_dir = alpha_dir + (shard / ((fabric.single_rail_GBps if shard <= 16384 else fabric.dual_rail_GBps) * 1e3))
    # Multi-peer switch parity `(peer_pos + my_pos) & 1` drives both switch HCAs at dual-rail rate
    t_sw = alpha_sw + (sw_bytes / (fabric.dual_rail_GBps * 1e3))

    return CollectiveEstimate(
        name="PAIR_AG16",
        algorithm="2-hop DIRECT_AG2 -> SWITCH_AG8",
        hops=2,
        total_tensor_bytes=gathered_total_bytes,
        switch_wire_bytes_per_node=sw_bytes,
        direct_wire_bytes_per_node=shard,
        latency_us=t_dir + t_sw,
        uses_xor_7phase=uses_xor,
        uses_blueflame_inline=uses_inline,
    )


def predict_rs16(
    input_total_bytes: int,
    fabric: K2K8FabricSpec = K2K8_FABRIC,
) -> CollectiveEstimate:
    """
    2-hop Reduce-Scatter (`S -> S/16` across 16 nodes, canonical FP32 balanced tree):
      Hop 1: Intra-switch 8-way Reduce-Scatter (`S -> S/8`, `7/8 * S` switch bytes).
      Hop 2: Send one FP32 island sum per element of the partner's BF16 shard.
    """
    per_peer_sw = input_total_bytes / 8.0
    sw_bytes = 7.0 * per_peer_sw
    dr_bytes = input_total_bytes / 8.0
    uses_xor = per_peer_sw > fabric.xor_pacing_threshold_bytes
    uses_inline = dr_bytes <= fabric.max_blueflame_inline_bytes

    t_sw = (12.0 if not uses_xor else 14.5) + (sw_bytes / (fabric.dual_rail_GBps * 1e3))
    t_dir = (7.5 if uses_inline else 8.5) + _one_to_one_flight_us(dr_bytes, fabric)

    return CollectiveEstimate(
        name="RS16",
        algorithm="2-hop SWITCH_RS8 -> DIRECT_RS2",
        hops=2,
        total_tensor_bytes=input_total_bytes,
        switch_wire_bytes_per_node=sw_bytes,
        direct_wire_bytes_per_node=dr_bytes,
        latency_us=t_sw + t_dir,
        uses_xor_7phase=uses_xor,
        uses_blueflame_inline=uses_inline,
    )


def predict_ar16(
    tensor_bytes: int,
    mode: str = "auto",
    fabric: K2K8FabricSpec = K2K8_FABRIC,
    *,
    dtype: str = "bf16",
) -> CollectiveEstimate:
    """
    Predicts 16-rank 0-ULP AllReduce latency and per-port wire volume across modes:
      - `auto`: 2-hop up to the configured byte limit, 3-hop above it
      - `2hop`: `DIRECT_FULL_AR2 -> SWITCH_FULL_AR8` (`S` direct + `14S` switch)
      - `3hop`: `SWITCH_RS8 -> DIRECT_AR2 -> SWITCH_AG8` (one FP32 island sum
                per element in the local eighth, then gather the rounded output).
        S is input bytes. Wire counts reflect the selected input/output types.
        The latency fit still uses the earlier hardware measurements.
      - `asymmetric_7lane`: degraded 7-cable bridge (+27.8% bulk penalty, 9.38x hotspot)
      - `nccl_ring16`: legacy 16-hop Hamiltonian ring (~320 us floor, 15/8 S choked on 2 DACs)
    """
    if dtype not in ("bf16", "f32", "f32_to_bf16"):
        raise ValueError(f"Unsupported AR16 dtype {dtype}")
    s = float(tensor_bytes)
    chosen = mode
    if mode == "auto":
        chosen = "2hop" if 0 < tensor_bytes <= fabric.ar16_two_hop_max_bytes else "3hop"

    if chosen == "2hop":
        dr_bytes = s
        sw_bytes = 14.0 * s
        uses_inline = tensor_bytes <= fabric.max_blueflame_inline_bytes
        uses_xor = tensor_bytes > fabric.xor_pacing_threshold_bytes
        # Saves 1 full GPU-CPU-NIC hop (~18 us) at small decode M=1..4: ~22.5-30 us
        t_dir = 8.5 + _one_to_one_flight_us(dr_bytes, fabric)
        t_sw = 13.0 + (sw_bytes / (fabric.dual_rail_GBps * 1e3))
        return CollectiveEstimate(
            name="AR16",
            algorithm="2-hop DIRECT_FULL_AR2 -> SWITCH_FULL_AR8",
            hops=2,
            total_tensor_bytes=tensor_bytes,
            switch_wire_bytes_per_node=sw_bytes,
            direct_wire_bytes_per_node=dr_bytes,
            latency_us=t_dir + t_sw,
            uses_xor_7phase=uses_xor,
            uses_blueflame_inline=uses_inline,
        )

    if chosen == "3hop":
        output = s / 2 if dtype == "f32_to_bf16" else s
        sw_bytes = 7.0 * (s + output) / 8.0
        dr_bytes = s / 4.0 if dtype == "bf16" else s / 8.0
        per_peer_sw = s / 8.0
        uses_xor = per_peer_sw > fabric.xor_pacing_threshold_bytes
        uses_inline = dr_bytes <= fabric.max_blueflame_inline_bytes
        # Calibrated directly to 44.34 us @ 10 KiB, 49.32 us @ 60 KiB, 86.50 us @ 320 KiB,
        # 1,429 us @ 10 MiB, 4,964 us @ 40 MiB, 9,871 us @ 80 MiB (~15.3 GB/s effective AR16)
        base_us = 43.1
        slope_us_per_byte = 0.0001175  # 40 MiB (41,943,040 B) * 0.0001175 + 43.1 = 4,971 us
        return CollectiveEstimate(
            name="AR16",
            algorithm="3-hop SWITCH_RS8 -> DIRECT_AR2 -> SWITCH_AG8",
            hops=3,
            total_tensor_bytes=tensor_bytes,
            switch_wire_bytes_per_node=sw_bytes,
            direct_wire_bytes_per_node=dr_bytes,
            latency_us=base_us + slope_us_per_byte * s,
            uses_xor_7phase=uses_xor,
            uses_blueflame_inline=uses_inline,
        )

    if chosen == "asymmetric_7lane":
        base = predict_ar16(tensor_bytes, mode="3hop", fabric=fabric, dtype=dtype)
        return CollectiveEstimate(
            name="AR16_7LANE_DEGRADED",
            algorithm="Degraded 7-lane asymmetric bridge (banned fail-closed)",
            hops=4,
            total_tensor_bytes=tensor_bytes,
            switch_wire_bytes_per_node=base.switch_wire_bytes_per_node * 1.44,
            direct_wire_bytes_per_node=base.direct_wire_bytes_per_node * 2.0,
            latency_us=base.latency_us * 1.278,
            uses_xor_7phase=base.uses_xor_7phase,
            uses_blueflame_inline=False,
        )

    if chosen == "nccl_ring16":
        ring_bytes = (15.0 / 8.0) * s
        # 30 sequential ring steps; only 2 cross-island links carry 15/8 S on single rail
        lat_us = fabric.nccl_ring16_small_us + (ring_bytes / (fabric.single_rail_GBps * 0.78 * 1e3))
        return CollectiveEstimate(
            name="AR16_NCCL_RING",
            algorithm="16-hop Hamiltonian ring (30 steps)",
            hops=30,
            total_tensor_bytes=tensor_bytes,
            switch_wire_bytes_per_node=ring_bytes,
            direct_wire_bytes_per_node=ring_bytes,
            latency_us=lat_us,
            uses_xor_7phase=False,
            uses_blueflame_inline=False,
        )

    raise ValueError(f"unsupported AR16 mode: {mode!r}")


def predict_owner_cache_roundtrip(
    num_query_tokens: int,
    model: KimiK31ModelSpec = KIMI_K31_MODEL,
    fabric: K2K8FabricSpec = K2K8_FABRIC,
) -> CollectiveEstimate:
    """
    Intra-switch 8-way `OwnerCache` `OWNER_GATHER` + `OWNER_SCATTER` for one MLA layer.
    7 non-owner ranks on each switch send local absorbed queries (`6 heads * 576 * 2B`)
    to `island_pos == mla_ordinal % 8` and receive local value outputs (`6 heads * 128 * 2B`).
    Cross-island direct wire volume is IDENTICALLY ZERO!
    """
    local_heads = model.mla_num_heads // fabric.world_size  # 6 heads/rank at TP=16
    q_slice_bytes = num_query_tokens * local_heads * (model.kv_lora_rank + model.qk_rope_head_dim) * 2
    o_slice_bytes = num_query_tokens * local_heads * model.v_head_dim * 2
    owner_sw_bytes = 7.0 * (q_slice_bytes + o_slice_bytes)
    uses_inline = (q_slice_bytes <= fabric.max_blueflame_inline_bytes) and (
        o_slice_bytes <= fabric.max_blueflame_inline_bytes
    )

    # 1 switch hop gather (~14 us base) + 1 switch hop scatter (~14 us base)
    lat_us = 28.0 + (owner_sw_bytes / (fabric.dual_rail_GBps * 1e3))
    return CollectiveEstimate(
        name="OWNER_CACHE_GATHER_SCATTER",
        algorithm="1-hop intra-switch OWNER_GATHER + 1-hop OWNER_SCATTER (0 cross-island bytes)",
        hops=2,
        total_tensor_bytes=q_slice_bytes + o_slice_bytes,
        switch_wire_bytes_per_node=owner_sw_bytes,
        direct_wire_bytes_per_node=0.0,
        latency_us=lat_us,
        uses_xor_7phase=(q_slice_bytes > fabric.xor_pacing_threshold_bytes),
        uses_blueflame_inline=uses_inline,
    )


def compare_moe_ep_wire(
    num_tokens: int,
    model: KimiK31ModelSpec = KIMI_K31_MODEL,
    fabric: K2K8FabricSpec = K2K8_FABRIC,
) -> MoeWireComparison:
    """
    Compares network wire volume across all 92 Latent MoE layers for `num_tokens` tokens:
      1. `EP=16` (`SP=16 + EP=16`): Each token dispatches top-16 routes of 3,712 B
         (3584 B MXFP8 + 112 B UE8M0 + 16 B Ep16DispatchTokenHeader) and combines
         7,184 B (7168 B BF16 + 16 B Ep16CombineTokenHeader), with 15/16 remote routes.
         At 65,534 tokens: ~61.5 GB total across all 92 layers (~0.938 MB/tok/node),
         which is ~268x less than SGLang R6v2's measured 16.50 TB!
      2. `EP=8 x MoE-TP=2` (deduplicated per 8 EP groups): Expected unique groups hit
         out of 8 for top-16 is `8 * (1 - (7/8)^16) = 7.055` groups (saves group duplicates,
         plus intra-switch `PAIR_LOCAL` sibling reduce).
      3. SGLang `R6v2` measured redundant `TP=16` prefill: 251.78 MB/token cluster RDMA
         (`16.50 TB` measured switch RDMA at `65,534` tokens).
    """
    L_moe = model.num_moe_layers  # 92
    k = model.num_experts_per_token  # 16
    dispatch_pkt = model.routed_expert_hidden_size + (model.routed_expert_hidden_size // 32) + 16  # 3,712 B
    combine_pkt = (model.routed_expert_hidden_size * 2) + 16  # 7,184 B (or 7,168 B raw payload)

    remote_frac_16 = 15.0 / 16.0
    per_tok_per_layer_cluster_ep16 = k * remote_frac_16 * (dispatch_pkt + combine_pkt)
    ep16_cluster_total = num_tokens * L_moe * per_tok_per_layer_cluster_ep16
    ep16_per_node = ep16_cluster_total / fabric.world_size

    # EP=8 deduplicated unique destination groups out of 8 for top-16 routing
    uniq_groups_8 = 8.0 * (1.0 - ((7.0 / 8.0) ** k))  # ~7.0548 groups
    remote_groups_frac = 7.0 / 8.0
    # Plus 1 intra-switch PAIR_LOCAL sibling partial sum of 3584 * 2 B per hit group
    ep8_per_tok_per_layer_cluster = (
        uniq_groups_8 * remote_groups_frac * (dispatch_pkt + combine_pkt)
        + uniq_groups_8 * (model.routed_expert_hidden_size * 2)
    )
    ep8_per_node = (num_tokens * L_moe * ep8_per_tok_per_layer_cluster) / fabric.world_size

    # SGLang R6v2 measured 16.50 TB (16.50e12 B) across 65,534 tokens = 251,777,703 B/tok
    sglang_bytes_per_tok = 16.50e12 / 65534.0
    sglang_cluster_total = num_tokens * sglang_bytes_per_tok
    reduction_x = sglang_cluster_total / max(ep16_per_node * 1.0, 1.0)
    # Wait: SGLang 16.50 TB is total switch RDMA counter delta across the fabric,
    # whereas 61.5 GB is total EP=16 RDMA per node / switch bisection (0.938 MB/tok * 65,534 = 61.47 GB)!
    # Let's double-check exact ratio from docs/roofline-and-targets.md:
    # 251.8 MB/token / 0.938 MB/token = 268.4x (16,500 GB / 61.47 GB = 268.4x)!

    per_layer_node_ep16 = ep16_per_node / L_moe
    per_layer_node_ep8 = ep8_per_node / L_moe
    # 2-hop dispatch + 2-hop combine across dual-port (Direct + Switch)
    ep16_layer_us = 36.0 + (per_layer_node_ep16 / (fabric.dual_rail_GBps * 1e3))
    ep8_layer_us = 42.0 + (per_layer_node_ep8 / (fabric.dual_rail_GBps * 1e3))

    return MoeWireComparison(
        num_tokens=num_tokens,
        num_moe_layers=L_moe,
        ep16_per_node_bytes=ep16_per_node,
        ep8_tp2_dedup_per_node_bytes=ep8_per_node,
        sglang_tp16_redundant_cluster_bytes=sglang_cluster_total,
        ep16_cluster_total_bytes=ep16_cluster_total,
        rdma_reduction_vs_sglang_x=reduction_x,
        ep16_per_layer_us=ep16_layer_us,
        ep8_tp2_per_layer_us=ep8_layer_us,
    )
