"""
Per-node 128 GB UMA planning estimates for `spark16-fast`.

KDA byte counts follow the runtime layout. Weight sharding and workspace
sizes are analytical estimates. Measure live MemAvailable before deployment.
  - Target weights (`1,454.068 GiB / 16` = `90.88 GiB`: `84.195 GiB` MXFP4 + `6.680 GiB` BF16/F32)
  - 16-way sharded `DSpark` weights (`0.29 GiB`)
  - 3-slot `HOST_NUMA` Direct-MR RDMA slab + fixed `cudaMalloc` workspace (`~0.80 GiB`)
  - 8-way intra-switch `OwnerCache` KV pool (`5,200 B/tok/GPU` = `5.083 GiB` @ `1,049,600` tokens)
  - 69-layer KDA recurrent state (`26.785 MiB/slot` committed) + **Delta-Log Replay KDA**
    (`955,512 B/row` rank-1 tree delta log) vs naive `W`-branch copies (`W * 25.875 MiB/slot` OOM!)
  - Native FP32/BF16 Radix KDA snapshots (`26.785 MiB/snapshot/node`)
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import List, Optional, Tuple

from .hardware import GB10_NODE, KIMI_K31_MODEL, Gb10NodeSpec, KimiK31ModelSpec

GIB = float(1 << 30)
MIB = float(1 << 20)
VMM_GRANULARITY_BYTES = 2 * (1 << 20)  # 2 MiB cuMemCreate slab alignment
KV_PAGE_TOKENS = 64
DSPARK_MAX_BLOCKS = 3  # kDsparkMaxBlocks proposal blocks per ring


def _align_up(val: int, align: int) -> int:
    return ((val + align - 1) // align) * align


def compute_direct_slab_bytes(world_size: int = 16, max_collective_payload_bytes: int = 2_097_152) -> int:
    """Exact twin of `DirectSlabLayout::compute()` in `include/s16_rdma.hpp`."""
    aligned_payload = _align_up(max_collective_payload_bytes, 4096)
    control_bytes = 24_576  # align_up(sizeof(GpuDirectRingControl), 4096)
    ring_slots = 3
    tx_total = aligned_payload * ring_slots
    rx_total = aligned_payload * world_size * ring_slots
    ctrl_ring_bytes = 64 * 327_680  # 20 MiB RdmaCtrlRingConfig::kTotalRingBytes
    return _align_up(control_bytes + tx_total + rx_total + ctrl_ring_bytes, VMM_GRANULARITY_BYTES)


@dataclass(frozen=True)
class UmaBudgetConfig:
    world_size: int = 16
    owner_cache_ways: int = 8  # 8-way intra-switch OwnerCache (set to 1 to model unsharded MLA KV)
    kv_pool_tokens: int = 1_049_600
    max_slots: int = 64
    max_tree_nodes: int = 32
    kda_tree_mode: str = "delta_log"  # "delta_log" | "naive_branch_copies"
    radix_kda_snapshots: int = 64     # KdaSnapshotPool::gpu_capacity upper bound
    compress_radix_kda_bf16: bool = False
    dense_mxfp8_opt_in: bool = False
    clean_mem_available_gib: float = 117.89  # Worst-node clean boot MemAvailable (spark-01..03)
    uma_safe_floor_gib: float = GB10_NODE.uma_safe_floor_default_gib


@dataclass(frozen=True)
class UmaBudgetReport:
    config: UmaBudgetConfig
    target_weights_gib: float
    dspark_weights_gib: float
    direct_mr_and_scratch_gib: float
    static_subtotal_gib: float
    owner_cache_bytes_per_token: int
    owner_cache_bytes_per_page: int
    owner_cache_kv_gib: float
    unsharded_kv_saved_gib: float
    mean_kv_tokens_per_slot: int
    kda_committed_mib_per_slot: float
    kda_tree_scratch_mib_per_slot: float
    kda_total_gib: float
    dspark_state_gib: float
    radix_snapshot_mib_each: float
    radix_snapshots_gib: float
    total_resident_gib: float
    remaining_mem_available_gib: float
    fits_safe_envelope: bool
    oom_reason: Optional[str]


def compute_uma_budget(
    cfg: UmaBudgetConfig = UmaBudgetConfig(),
    node: Gb10NodeSpec = GB10_NODE,
    model: KimiK31ModelSpec = KIMI_K31_MODEL,
) -> UmaBudgetReport:
    """Estimates resident memory for a configuration and checks its projected floor."""
    if cfg.world_size <= 0 or cfg.max_slots <= 0 or cfg.max_tree_nodes <= 0:
        raise ValueError("world_size, max_slots, and max_tree_nodes must be positive")
    if cfg.kda_tree_mode not in ("delta_log", "naive_branch_copies"):
        raise ValueError(f"unknown kda_tree_mode: {cfg.kda_tree_mode!r}")

    # 1. Static weights + DSpark + Direct-MR & compute workspace
    routed_bytes_per_node = model.routed_mxfp4_total_bytes / cfg.world_size
    dense_bytes_per_node = model.unquantized_dense_total_bytes / cfg.world_size
    if cfg.dense_mxfp8_opt_in:
        # Optional lossy --dense-mxfp8 compresses BF16 dense GEMM matrices (~1.03125 B vs 2 B)
        dense_bytes_per_node *= (1.03125 / 2.0)
    target_weights_gib = (routed_bytes_per_node + dense_bytes_per_node) / GIB

    # Ideal partition of the 62-tensor checkpoint. Replicated scales and padding are extra.
    dspark_weights_gib = (model.dspark_checkpoint_bytes / cfg.world_size) / GIB

    # 3-slot HOST_NUMA Direct-MR ring (<= 128 MiB) + fixed cudaMalloc compute workspace = 0.80 GiB
    direct_slab_bytes = compute_direct_slab_bytes(cfg.world_size, max_collective_payload_bytes=2_097_152)
    compute_scratch_bytes = int(0.80 * GIB) - min(direct_slab_bytes, int(0.25 * GIB))
    direct_mr_and_scratch_gib = (direct_slab_bytes + max(compute_scratch_bytes, 0)) / GIB
    # Normalize to exact 0.80 GiB fixed pool at 2 MiB payload slab
    direct_mr_and_scratch_gib = round(max(direct_mr_and_scratch_gib, 0.80), 4)

    static_subtotal_gib = target_weights_gib + dspark_weights_gib + direct_mr_and_scratch_gib

    # 2. OwnerCache MLA + Replicated DSA index_k geometry (exact match to OwnerCacheGeometry)
    mla_entry_bytes = model.kv_lora_rank + 16 + (model.qk_rope_head_dim * 2)  # 512 + 16 + 128 = 656 B
    dsa_entry_bytes = model.dsa_index_head_dim + 4                            # 128 + 4 = 132 B
    owned_mla_layers = (model.num_mla_layers + cfg.owner_cache_ways - 1) // cfg.owner_cache_ways
    bytes_per_tok = (owned_mla_layers * mla_entry_bytes) + (model.num_mla_layers * dsa_entry_bytes) + 64
    bytes_per_page = bytes_per_tok * KV_PAGE_TOKENS  # 5,200 * 64 = 332,800 B

    num_pages = (cfg.kv_pool_tokens + KV_PAGE_TOKENS - 1) // KV_PAGE_TOKENS
    kv_bytes = _align_up(num_pages * bytes_per_page, VMM_GRANULARITY_BYTES)
    owner_cache_kv_gib = kv_bytes / GIB

    unsharded_bytes_per_tok = (model.num_mla_layers * mla_entry_bytes) + (model.num_mla_layers * dsa_entry_bytes)
    unsharded_kv_gib = (num_pages * KV_PAGE_TOKENS * unsharded_bytes_per_tok) / GIB
    unsharded_kv_saved_gib = max(0.0, unsharded_kv_gib - owner_cache_kv_gib)
    mean_kv_tokens_per_slot = cfg.kv_pool_tokens // cfg.max_slots

    # 3. 69-Layer KDA Recurrent State & Delta-Log Replay vs Naive Branch Copies
    local_heads = model.kda_num_heads // cfg.world_size  # 6 at TP=16
    layer_heads = model.num_kda_layers * local_heads     # 69 * 6 = 414
    D = model.kda_head_dim                               # 128
    conv_hist = model.kda_short_conv_kernel - 1          # 3

    ssm_bytes_f32 = layer_heads * D * D * 4              # 27,131,904 B = 25.875 MiB
    ssm_bytes_bf16 = layer_heads * D * D * 2             # 13,565,952 B = 12.9375 MiB
    conv_bytes_bf16 = layer_heads * 3 * D * conv_hist * 2  # 953,856 B = 0.9097 MiB
    committed_slot_bytes = ssm_bytes_f32 + conv_bytes_bf16  # 28,085,760 B = 26.7847 MiB

    # Budget a full-width tree per slot for this comparison. The production
    # decode_pool_rows() caps the shared log at 256 rows.
    # The recurrence uses FP32 k, v, g, beta. Raw conv inputs are BF16.
    delta_per_node = layer_heads * ((3 * D + 1) * 4 + 3 * D * 2)
    if cfg.kda_tree_mode == "delta_log":
        tree_scratch_bytes_per_slot = cfg.max_tree_nodes * delta_per_node
        total_kda_bytes = cfg.max_slots * (committed_slot_bytes + tree_scratch_bytes_per_slot)
    else:
        # Naive branch materialization: W copies of 25.875 MiB FP32 ssm_state per slot!
        # At W=32: 32 * 25.875 MiB = 828.0 MiB/slot (+ 0.91 MiB conv_state) -> OOM at C >= 24!
        extra_branches = max(0, cfg.max_tree_nodes - 1)
        tree_scratch_bytes_per_slot = extra_branches * ssm_bytes_f32
        total_kda_bytes = cfg.max_slots * (committed_slot_bytes + tree_scratch_bytes_per_slot)

    kda_committed_mib = committed_slot_bytes / MIB
    kda_scratch_mib = tree_scratch_bytes_per_slot / MIB
    kda_total_gib = total_kda_bytes / GIB

    # 4. Radix KDA Block Snapshots (13.847 MiB BF16-compressed vs 26.785 MiB FP32)
    snap_bytes_each = (ssm_bytes_bf16 if cfg.compress_radix_kda_bf16 else ssm_bytes_f32) + conv_bytes_bf16
    radix_snap_mib = snap_bytes_each / MIB
    radix_snapshots_gib = (cfg.radix_kda_snapshots * snap_bytes_each) / GIB

    # 5. The draft stores one BF16 K/V ring per slot and prefix snapshot.
    # Each slot also keeps the rank-local FC columns of up to 32 accepted rows.
    dspark_state_gib = 0.0
    if cfg.max_tree_nodes > 1:
        positions = model.dspark_sliding_window + DSPARK_MAX_BLOCKS * model.dspark_block_size
        kv_dim = (model.dspark_num_kv_heads // cfg.world_size) * model.dspark_head_dim
        ring_bytes = positions * 2 * kv_dim * 2 * model.dspark_num_layers
        fc_cols = (len(model.dspark_tap_layers) * model.hidden_size) // cfg.world_size
        pending_bytes = cfg.max_slots * model.dspark_max_tree_nodes * fc_cols * 2
        dspark_state_gib = ((cfg.max_slots + cfg.radix_kda_snapshots) * ring_bytes + pending_bytes) / GIB

    total_resident_gib = (
        static_subtotal_gib + owner_cache_kv_gib + kda_total_gib + radix_snapshots_gib + dspark_state_gib
    )
    remaining_gib = cfg.clean_mem_available_gib - total_resident_gib
    # verify_uma_allocation_headroom requires strictly more than the floor.
    fits = (remaining_gib > cfg.uma_safe_floor_gib) and (total_resident_gib <= node.safe_envelope_max_gib)

    oom_reason: Optional[str] = None
    if not fits:
        if remaining_gib < 0:
            oom_reason = (
                f"HARD UMA OOM: requires {total_resident_gib:.2f} GiB > "
                f"{cfg.clean_mem_available_gib:.2f} GiB clean MemAvailable "
                f"({cfg.kda_tree_mode}, C={cfg.max_slots}, W={cfg.max_tree_nodes})"
            )
        elif remaining_gib <= cfg.uma_safe_floor_gib:
            oom_reason = (
                f"VIOLATES UMA SAFETY FLOOR: leaves {remaining_gib:.2f} GiB <= "
                f"{cfg.uma_safe_floor_gib:.2f} GiB floor (total {total_resident_gib:.2f} GiB)"
            )
        else:
            oom_reason = (
                f"EXCEEDS UMA ENVELOPE: requires {total_resident_gib:.2f} GiB > "
                f"{node.safe_envelope_max_gib:.2f} GiB limit"
            )

    return UmaBudgetReport(
        config=cfg,
        target_weights_gib=target_weights_gib,
        dspark_weights_gib=dspark_weights_gib,
        direct_mr_and_scratch_gib=direct_mr_and_scratch_gib,
        static_subtotal_gib=static_subtotal_gib,
        owner_cache_bytes_per_token=bytes_per_tok,
        owner_cache_bytes_per_page=bytes_per_page,
        owner_cache_kv_gib=owner_cache_kv_gib,
        unsharded_kv_saved_gib=unsharded_kv_saved_gib,
        mean_kv_tokens_per_slot=mean_kv_tokens_per_slot,
        kda_committed_mib_per_slot=kda_committed_mib,
        kda_tree_scratch_mib_per_slot=kda_scratch_mib,
        kda_total_gib=kda_total_gib,
        dspark_state_gib=dspark_state_gib,
        radix_snapshot_mib_each=radix_snap_mib,
        radix_snapshots_gib=radix_snapshots_gib,
        total_resident_gib=total_resident_gib,
        remaining_mem_available_gib=remaining_gib,
        fits_safe_envelope=fits,
        oom_reason=oom_reason,
    )


def compare_delta_log_vs_naive_sweep(
    slot_counts: Tuple[int, ...] = (1, 8, 16, 24, 32, 64, 128, 256),
    tree_width: int = 32,
    kv_pool_tokens: int = 1_049_600,
    radix_snapshots: int = UmaBudgetConfig.radix_kda_snapshots,
) -> List[Tuple[UmaBudgetReport, UmaBudgetReport]]:
    """Returns paired `(delta_log_report, naive_branch_report)` across `C = 1..256`."""
    pairs: List[Tuple[UmaBudgetReport, UmaBudgetReport]] = []
    for c in slot_counts:
        dl = compute_uma_budget(
            UmaBudgetConfig(
                max_slots=c,
                max_tree_nodes=tree_width,
                kv_pool_tokens=kv_pool_tokens,
                radix_kda_snapshots=radix_snapshots,
                kda_tree_mode="delta_log",
            )
        )
        nv = compute_uma_budget(
            UmaBudgetConfig(
                max_slots=c,
                max_tree_nodes=tree_width,
                kv_pool_tokens=kv_pool_tokens,
                radix_kda_snapshots=radix_snapshots,
                kda_tree_mode="naive_branch_copies",
            )
        )
        pairs.append((dl, nv))
    return pairs
