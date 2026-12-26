"""
Command-line interface for `sim/s16sim` (`python3 -m sim.s16sim.cli`).

Supports subcommands:
  - `summary` (default): 5-regime roofline, newest-first SGLang ledger, matched C=8
    & ridge C=1..256 sweep, E[tau] sensitivity table, UMA budget, and 1M VRM pacing.
  - `uma`: Per-node 128 GB UMA planner & Delta-Log KDA vs naive branch OOM sweep.
  - `decode`: Step-time & throughput across C=1..256, W=1..32, and E[tau] sensitivity.
  - `prefill`: SP=16+EP=16 cold prefill (`61.5 GB` vs `16.50 TB` RDMA) & warm Radix TTFT.
  - `collectives`: K_2 □ K_8 2-hop/3-hop collectives & 7-phase XOR schedule.
  - `thermal`: Compact-chassis VRM `acpitz` RC transient prefill pacing simulator.
"""

from __future__ import annotations

import argparse
import dataclasses
import json
import sys
from typing import Any, List, Optional

from .collectives import (
    compare_moe_ep_wire,
    k8_xor_conflict_free_schedule,
    predict_ar16,
    predict_owner_cache_roundtrip,
    predict_pair_ag16,
    predict_pair_local,
    predict_rs16,
)
from .hardware import (
    BENCHMARK_STATUS_SPARK16_FAST,
    DSPARK_PROVENANCE,
    GB10_NODE,
    K2K8_FABRIC,
    KIMI_K31_MODEL,
    SGLANG_BASELINES_NEWEST_FIRST,
    SGLANG_CONTAINER_DIGEST,
    TARGET_PROVENANCE,
    compute_topo_fnv1a64,
)
from .roofline import (
    PREDICTION_METHOD_LABEL,
    acceptance_sensitivity_table,
    predict_cold_prefill,
    predict_decode_step,
    predict_warm_ttft,
    run_sglang_hindcast_check,
    sweep_decode_concurrency,
    sweep_tree_widths,
)
from .thermal import ThermalSimConfig, simulate_prefill_thermal_rc
from .uma_budget import UmaBudgetConfig, compare_delta_log_vs_naive_sweep, compute_uma_budget


def _to_jsonable(obj: Any) -> Any:
    if dataclasses.is_dataclass(obj):
        return {k: _to_jsonable(v) for k, v in dataclasses.asdict(obj).items()}
    if isinstance(obj, (list, tuple)):
        return [_to_jsonable(x) for x in obj]
    if isinstance(obj, dict):
        return {str(k): _to_jsonable(v) for k, v in obj.items()}
    return obj


def _cmd_uma(args: argparse.Namespace) -> int:
    cfg = UmaBudgetConfig(
        max_slots=args.slots,
        max_tree_nodes=args.tree_width,
        kv_pool_tokens=args.kv_tokens,
        radix_kda_snapshots=args.snapshots,
        dense_mxfp8_opt_in=args.dense_mxfp8,
    )
    rep = compute_uma_budget(cfg)
    sweep = compare_delta_log_vs_naive_sweep(
        tree_width=args.tree_width,
        kv_pool_tokens=args.kv_tokens,
        radix_snapshots=args.snapshots,
    )
    if args.json:
        print(
            json.dumps(
                {
                    "status": BENCHMARK_STATUS_SPARK16_FAST,
                    "budget": _to_jsonable(rep),
                    "delta_log_vs_naive_sweep": [
                        {"slots": dl.config.max_slots, "delta_log": _to_jsonable(dl), "naive": _to_jsonable(nv)}
                        for dl, nv in sweep
                    ],
                },
                indent=2,
            )
        )
        return 0

    print("=== spark16-fast per-node UMA planning estimate ===")
    print("Weight sharding and workspace are estimates. Check live MemAvailable before deployment.")
    print(f"Target Checkpoint : {TARGET_PROVENANCE}")
    print(f"Draft Checkpoint  : {DSPARK_PROVENANCE}")
    print(f"Target Weights    : {rep.target_weights_gib:6.2f} GiB / node")
    print(f"DSpark Weights    : {rep.dspark_weights_gib:6.2f} GiB / node (16-way sharded)")
    print(f"Direct-MR+Scratch : {rep.direct_mr_and_scratch_gib:6.2f} GiB / node (3-slot HOST_NUMA)")
    print(f"Static Subtotal   : {rep.static_subtotal_gib:6.2f} GiB / node")
    print(
        f"OwnerCache KV     : {rep.owner_cache_kv_gib:6.2f} GiB / node "
        f"({rep.owner_cache_bytes_per_token:,} B/tok, {cfg.kv_pool_tokens:,} tok, "
        f"saves {rep.unsharded_kv_saved_gib:.2f} GiB vs unsharded; "
        f"<={rep.mean_kv_tokens_per_slot:,} mean tok/slot @ C={cfg.max_slots})"
    )
    print(
        f"KDA Delta-Log     : {rep.kda_total_gib:6.2f} GiB / node "
        f"(C={cfg.max_slots}, {rep.kda_committed_mib_per_slot:.2f} MiB committed + "
        f"{rep.kda_tree_scratch_mib_per_slot:.2f} MiB delta-log)"
    )
    print(
        f"Radix KDA Snaps   : {rep.radix_snapshots_gib:6.2f} GiB / node "
        f"({cfg.radix_kda_snapshots} x {rep.radix_snapshot_mib_each:.2f} MiB)"
    )
    print(
        f"DSpark State      : {rep.dspark_state_gib:6.2f} GiB / node (KV rings and pending FC inputs)"
    )
    print(
        f"Projected Resident: {rep.total_resident_gib:6.2f} GiB / node "
        f"(MemAvailable left: {rep.remaining_mem_available_gib:.2f} GiB -> "
        f"{'FITS SAFE ENVELOPE' if rep.fits_safe_envelope else rep.oom_reason})"
    )
    print("\n--- Delta-Log Replay KDA vs Naive W-Branch Copies Sweep ---")
    print(f"{'Slots C':>7} | {'Mean KV/Slot':>12} | {'Delta-Log Total':>15} | {'DL Safe?':>8} | {'Naive W-Branch':>15} | {'Naive Safe?':>11}")
    print("-" * 82)
    for dl, nv in sweep:
        print(
            f"{dl.config.max_slots:7d} | {dl.mean_kv_tokens_per_slot:12,d} | "
            f"{dl.total_resident_gib:11.2f} GiB | {'PASS' if dl.fits_safe_envelope else 'UNSAFE':>8} | "
            f"{nv.total_resident_gib:11.2f} GiB | {'PASS' if nv.fits_safe_envelope else 'UNSAFE':>11}"
        )
    return 0


def _cmd_decode(args: argparse.Namespace) -> int:
    pred = predict_decode_step(
        slots_c=args.slots,
        tree_width_w=args.tree_width,
        context_len_per_slot=args.context,
        dense_mxfp8=args.dense_mxfp8,
        eta_imbalance=args.eta_imb,
    )
    conc_sweep = sweep_decode_concurrency(dense_mxfp8=args.dense_mxfp8)
    width_sweep = sweep_tree_widths(slots_c=1, dense_mxfp8=args.dense_mxfp8)
    sens = acceptance_sensitivity_table(dense_mxfp8=args.dense_mxfp8)

    if args.json:
        print(
            json.dumps(
                {
                    "status": BENCHMARK_STATUS_SPARK16_FAST,
                    "point": _to_jsonable(pred),
                    "concurrency_sweep": _to_jsonable(conc_sweep),
                    "tree_width_sweep": _to_jsonable(width_sweep),
                    "acceptance_sensitivity": _to_jsonable(sens),
                },
                indent=2,
            )
        )
        return 0

    mode_banner = (
        "OPT-IN LOSSY --dense-mxfp8 (requires 4/4 DERISKED-v2 quality gate)"
        if args.dense_mxfp8
        else "DEFAULT LOSSLESS BF16 Dense + MXFP4 Routed"
    )
    print(f"=== spark16-fast Decode Predictor ({mode_banner}) [{BENCHMARK_STATUS_SPARK16_FAST}] ===")
    print(
        f"Point C={pred.slots_c}, W={pred.tree_width_w} (M={pred.active_tokens_m}): "
        f"T_step={pred.step_time_ms:.2f} ms (DRAM {pred.dram_time_ms:.2f} ms, "
        f"TC {pred.tensor_core_compute_ms:.2f} ms, Comm {pred.exposed_comm_and_graph_ms:.2f} ms), "
        f"E[tau]={pred.expected_accept_len:.2f} -> {pred.committed_tok_s:.1f} tok/s "
        f"({pred.speedup_vs_r6v4_anchor_x:.2f}x vs {pred.sglang_anchor_profile})"
    )
    print("\n--- Concurrency Sweep (Matched C=8 + High-Batch Ridge C=64..256) ---")
    print(
        f"{'C':>4} | {'W':>3} | {'M':>5} | {'MaxKV/Slot':>10} | {'T_step(ms)':>10} | "
        f"{'E[tau]':>6} | {'Pred tok/s':>10} | {'vs R6v4':>8} | {'SGLang @ C Status':<32}"
    )
    print("-" * 108)
    for row in conc_sweep:
        print(
            f"{row.slots_c:4d} | {row.tree_width_w:3d} | {row.active_tokens_m:5d} | "
            f"{row.mean_kv_cap_tokens_per_slot:10,d} | {row.step_time_ms:10.2f} | "
            f"{row.expected_accept_len:6.2f} | {row.committed_tok_s:10.1f} | "
            f"{row.speedup_vs_r6v4_anchor_x:7.2f}x | {row.sglang_matched_c_status:<32}"
        )

    print("\n--- Speculative Acceptance Sensitivity Table (E[tau] = 3.514 [R6v5 linear] .. 8.0) ---")
    print(f"{'Regime':<44} | {'E[tau]':>6} | {'T_step(ms)':>10} | {'Pred tok/s':>10} | {'vs R6v4':>8}")
    print("-" * 90)
    for srow in sens:
        print(
            f"{srow.regime_label:<44} | {srow.expected_accept_len:6.3f} | "
            f"{srow.step_time_ms:10.2f} | {srow.committed_tok_s:10.1f} | "
            f"{srow.speedup_vs_r6v4_anchor_x:7.2f}x"
        )
    return 0


def _cmd_prefill(args: argparse.Namespace) -> int:
    cold = predict_cold_prefill(context_tokens=args.tokens, dense_mxfp8=args.dense_mxfp8)
    warm_suffix = predict_warm_ttft(
        context_tokens=args.tokens,
        uncached_suffix_tokens=2,
        exact_deterministic_output_replay=False,
        dense_mxfp8=args.dense_mxfp8,
    )
    warm_replay = predict_warm_ttft(
        context_tokens=args.tokens,
        uncached_suffix_tokens=0,
        exact_deterministic_output_replay=True,
        dense_mxfp8=args.dense_mxfp8,
    )
    if args.json:
        print(
            json.dumps(
                {
                    "status": BENCHMARK_STATUS_SPARK16_FAST,
                    "cold_sp16_ep16": _to_jsonable(cold),
                    "warm_radix_suffix_forward": _to_jsonable(warm_suffix),
                    "warm_exact_output_replay_non_comparable": _to_jsonable(warm_replay),
                },
                indent=2,
            )
        )
        return 0

    print(f"=== spark16-fast SP=16+EP=16 Prefill & Warm Radix TTFT [{BENCHMARK_STATUS_SPARK16_FAST}] ===")
    print(
        f"Cold {cold.context_tokens:,} tok ({cold.dense_precision}): "
        f"TTFT={cold.total_ttft_s:.2f} s ({cold.throughput_tok_s:,.0f} tok/s), "
        f"RDMA={cold.rdma_volume_gb:.2f} GB ({cold.rdma_reduction_vs_r6v2_x:.1f}x less than SGLang R6v2)"
    )
    if cold.speedup_vs_r6v2_x is not None:
        print(f"  -> Speedup vs SGLang R6v2 ({cold.sglang_r6v2_ttft_s:.3f} s, 16.50 TB RDMA): {cold.speedup_vs_r6v2_x:.2f}x")
    print(
        f"Warm Suffix Hit (>=1 new tok, {warm_suffix.classification}): "
        f"{warm_suffix.total_ttft_ms:.1f} ms ({warm_suffix.comparable_speedup_vs_r6v2_x:.1f}x vs R6v2 527 ms)"
    )
    print(
        f"Exact T=0 Output Replay ({warm_replay.classification}): "
        f"{warm_replay.total_ttft_ms:.2f} ms [excluded from inference speedup multipliers]"
    )
    print(f"Isolation Rule: {warm_suffix.isolation_requirement}")
    return 0


def _cmd_collectives(args: argparse.Namespace) -> int:
    b = args.bytes
    ests = [
        predict_pair_local(b),
        predict_pair_ag16(b),
        predict_rs16(b),
        predict_ar16(b, mode="auto"),
        predict_ar16(b, mode="2hop"),
        predict_ar16(b, mode="3hop"),
        predict_ar16(b, mode="nccl_ring16"),
        predict_owner_cache_roundtrip(max(1, b // 14336)),
    ]
    wire65k = compare_moe_ep_wire(65_534)
    xor_sched = k8_xor_conflict_free_schedule()

    if args.json:
        print(
            json.dumps(
                {
                    "topo_fnv1a64": hex(compute_topo_fnv1a64()),
                    "estimates": _to_jsonable(ests),
                    "moe_wire_65k": _to_jsonable(wire65k),
                    "k8_xor_7phase": _to_jsonable(xor_sched),
                },
                indent=2,
            )
        )
        return 0

    print(f"=== K_2 □ K_8 4-HCA ConnectX-7 Collectives (Payload = {b:,} B, topo={compute_topo_fnv1a64():#018x}) ===")
    for e in ests:
        print(
            f"  {e.name:<26} | {e.hops:2d} hops | {e.latency_us:9.2f} us | "
            f"SW={e.switch_wire_bytes_per_node/1024.0:9.2f} KiB | "
            f"DR={e.direct_wire_bytes_per_node/1024.0:9.2f} KiB | {e.algorithm}"
        )
    print(
        f"\n65K Prefill MoE Wire: EP=16 = {wire65k.ep16_per_node_bytes/1e9:.2f} GB/node "
        f"vs SGLang R6v2 = {wire65k.sglang_tp16_redundant_cluster_bytes/1e12:.2f} TB "
        f"({wire65k.rdma_reduction_vs_sglang_x:.1f}x reduction)"
    )
    return 0


def _cmd_thermal(args: argparse.Namespace) -> int:
    paced = simulate_prefill_thermal_rc(
        ThermalSimConfig(
            total_tokens=args.tokens,
            pacing_enabled=not args.unpaced,
            gpc_clock_capped_2200=True,
            dense_mxfp8=args.dense_mxfp8,
            ambient_c=args.ambient_c,
            initial_vrm_acpitz_c=args.start_vrm_c,
        )
    )
    r6v4_repro = simulate_prefill_thermal_rc(
        ThermalSimConfig(
            total_tokens=args.tokens,
            pacing_enabled=False,
            gpc_clock_capped_2200=True,
            sglang_redundant_rate=True,
            ambient_c=args.ambient_c,
            initial_vrm_acpitz_c=args.start_vrm_c,
        )
    )
    if args.json:
        print(
            json.dumps(
                {
                    "status": BENCHMARK_STATUS_SPARK16_FAST,
                    "spark16_fast_paced": _to_jsonable(paced),
                    "sglang_r6v4_unpaced_repro": _to_jsonable(r6v4_repro),
                },
                indent=2,
            )
        )
        return 0

    print(f"=== GB10 Compact-Chassis VRM acpitz Thermal Simulator [{BENCHMARK_STATUS_SPARK16_FAST}] ===")
    print(
        f"SGLang R6v4 Unpaced Repro : {r6v4_repro.outcome_tag} at {r6v4_repro.processed_tokens:,} tok "
        f"({r6v4_repro.elapsed_time_s:.1f} s), peak VRM={r6v4_repro.peak_vrm_acpitz_c:.2f} C "
        f"(GPU={r6v4_repro.peak_gpu_temp_c:.1f} C)"
    )
    print(
        f"spark16-fast VRM-Paced    : {paced.outcome_tag} at {paced.processed_tokens:,} tok "
        f"({paced.elapsed_time_s:.1f} s = {paced.elapsed_time_s/60.0:.2f} min, "
        f"{paced.effective_tok_s:,.0f} eff tok/s), peak VRM={paced.peak_vrm_acpitz_c:.2f} C "
        f"(headroom {paced.headroom_to_85_5c_trip:.2f} C below 85.5 C trip)"
    )
    return 0


def _cmd_hindcast(args: argparse.Namespace) -> int:
    rows = run_sglang_hindcast_check()
    all_ok = all(r.within_tolerance for r in rows)
    if args.json:
        print(
            json.dumps(
                {
                    "prediction_method": PREDICTION_METHOD_LABEL,
                    "all_within_tolerance": all_ok,
                    "hindcast_rows": _to_jsonable(rows),
                },
                indent=2,
            )
        )
        return 0 if all_ok else 1

    print("=== s16sim SGLang Spark16 Hindcast Calibration Check ===")
    print(f"Methodology : {PREDICTION_METHOD_LABEL}")
    print(
        f"{'Baseline':<18} | {'Workload':<56} | {'Measured':>10} | {'Hindcast':>10} | {'Err %':>6} | {'Check':>5}"
    )
    print("-" * 118)
    for r in rows:
        print(
            f"{r.profile_id:<18} | {r.workload_desc:<56} | "
            f"{r.measured_value:7.2f} {r.metric_unit:<2} | {r.hindcast_predicted_value:7.2f} {r.metric_unit:<2} | "
            f"{r.relative_error_pct:5.2f}% | {'PASS' if r.within_tolerance else 'FAIL':>5}"
        )
    return 0 if all_ok else 1


def _cmd_summary(args: argparse.Namespace) -> int:
    c1_nospec = predict_decode_step(slots_c=1, tree_width_w=1)
    c1_tree = predict_decode_step(slots_c=1, tree_width_w=24)
    c8_matched = predict_decode_step(slots_c=8, tree_width_w=12, override_accept_len=5.6)
    c32_med = predict_decode_step(slots_c=32, tree_width_w=8, override_accept_len=5.0)
    c256_ridge = predict_decode_step(slots_c=256, tree_width_w=8, override_accept_len=5.2)
    c256_mxfp8 = predict_decode_step(slots_c=256, tree_width_w=12, dense_mxfp8=True, override_accept_len=7.6)
    cold65k = predict_cold_prefill(65_534)
    warm65k = predict_warm_ttft(65_534, uncached_suffix_tokens=2)
    uma256 = compute_uma_budget(UmaBudgetConfig(max_slots=256, max_tree_nodes=32))
    therm1m = simulate_prefill_thermal_rc(ThermalSimConfig(total_tokens=1_048_576, pacing_enabled=True))
    sens = acceptance_sensitivity_table()
    hindcast = run_sglang_hindcast_check()

    if args.json:
        print(
            json.dumps(
                {
                    "spark16_fast_live_status": BENCHMARK_STATUS_SPARK16_FAST,
                    "prediction_method": PREDICTION_METHOD_LABEL,
                    "target_checkpoint": TARGET_PROVENANCE,
                    "draft_checkpoint": DSPARK_PROVENANCE,
                    "baseline_container": SGLANG_CONTAINER_DIGEST,
                    "default_precision_policy": "Lossless BF16 Dense + MXFP4 Routed (--dense-mxfp8 opt-in lossy)",
                    "hardware": _to_jsonable(GB10_NODE),
                    "fabric": _to_jsonable(K2K8_FABRIC),
                    "sglang_baselines_newest_first": _to_jsonable(SGLANG_BASELINES_NEWEST_FIRST),
                    "sglang_hindcast_calibration": _to_jsonable(hindcast),
                    "regimes": {
                        "c1_nospec_bf16": _to_jsonable(c1_nospec),
                        "c1_tree_w24_bf16": _to_jsonable(c1_tree),
                        "c8_matched_bf16": _to_jsonable(c8_matched),
                        "c32_medium_bf16": _to_jsonable(c32_med),
                        "c256_ridge_bf16": _to_jsonable(c256_ridge),
                        "c256_ridge_mxfp8_opt_in": _to_jsonable(c256_mxfp8),
                        "cold_65k_sp16_ep16_bf16": _to_jsonable(cold65k),
                        "warm_65k_suffix_bf16": _to_jsonable(warm65k),
                        "paced_1m_cold_bf16": _to_jsonable(therm1m),
                    },
                    "uma_c256_delta_log": _to_jsonable(uma256),
                    "acceptance_sensitivity": _to_jsonable(sens),
                },
                indent=2,
            )
        )
        return 0

    print("================================================================================")
    print("  spark16-fast Silicon-Calibrated 16-Spark Simulator Summary")
    print(f"  Live Cluster Benchmark Status : {BENCHMARK_STATUS_SPARK16_FAST}")
    print(f"  Simulator Methodology         : {PREDICTION_METHOD_LABEL}")
    print(f"  Target Checkpoint             : {TARGET_PROVENANCE}")
    print(f"  Companion DSpark Checkpoint   : {DSPARK_PROVENANCE}")
    print("  Default Precision Policy      : Lossless BF16 Dense + MXFP4 Routed")
    print("================================================================================\n")

    print("1. Measured SGLang Baselines on Spark16 (Ordered Newest-First):")
    for b in SGLANG_BASELINES_NEWEST_FIRST:
        tag = "[Historical] " if b.is_historical else ""
        print(f"  - {b.test_date} | {tag}{b.profile_id:<14} | Decode={b.decode_status}, 1M={b.cold_1m_status} | {b.notes}")

    print(f"\n2. Five-Regime Analytical Targets (Default Lossless BF16 Dense) [{BENCHMARK_STATUS_SPARK16_FAST}]:")
    print(f"  - C=1 Non-Spec (M=1)             : {c1_nospec.committed_tok_s:7.1f} tok/s ({c1_nospec.step_time_ms:.1f} ms) -> {c1_nospec.speedup_vs_r6v4_anchor_x:.2f}x vs R3 (12.50)")
    print(f"  - C=1 Tree-DSpark (W=24)         : {c1_tree.committed_tok_s:7.1f} tok/s ({c1_tree.step_time_ms:.1f} ms) -> {c1_tree.speedup_vs_r6v4_anchor_x:.2f}x vs R6v4 (28.15)")
    print(f"  - C=8 Matched-Concurrency (W=12) : {c8_matched.committed_tok_s:7.1f} tok/s ({c8_matched.step_time_ms:.1f} ms) -> {c8_matched.speedup_vs_r6v4_anchor_x:.2f}x vs R6v4 C=8 (49.89)")
    print(f"  - C=32 Medium-Batch (W=8)        : {c32_med.committed_tok_s:7.1f} tok/s [SGLang C>=16 not measured]")
    print(f"  - C=256 Ridge-Batch (W=8, <=4.1K): {c256_ridge.committed_tok_s:7.1f} tok/s -> {c256_ridge.speedup_vs_r6v4_anchor_x:.1f}x vs R6v4 peak (opt-in MXFP8: {c256_mxfp8.committed_tok_s:.0f} tok/s = {c256_mxfp8.speedup_vs_r6v4_anchor_x:.1f}x)")
    print(f"  - 65K Cold SP=16+EP=16 Prefill   : {cold65k.throughput_tok_s:7.0f} tok/s ({cold65k.total_ttft_s:.2f} s, {cold65k.rdma_volume_gb:.1f} GB RDMA) -> {cold65k.speedup_vs_r6v2_x:.2f}x vs R6v2 ({cold65k.rdma_reduction_vs_r6v2_x:.0f}x less RDMA)")
    print(f"  - 65K Warm Radix+KDA Suffix TTFT : {warm65k.total_ttft_ms:7.1f} ms (>=1 new tok) -> {warm65k.comparable_speedup_vs_r6v2_x:.1f}x vs R6v2 (527 ms) [<5 ms T=0 replay is response-cache / non-comparable]")
    print(f"  - 1M VRM-Paced Cold Prefill      : {therm1m.elapsed_time_s:7.1f} s ({therm1m.elapsed_time_s/60.0:.2f} min), peak acpitz={therm1m.peak_vrm_acpitz_c:.2f} C <= 81.5 C (vs R6v4 failed @ 112.6K)")
    print(f"  - UMA @ C=256 (Delta-Log KDA)    : {uma256.total_resident_gib:7.2f} GiB / node (leaves {uma256.remaining_mem_available_gib:.2f} GiB estimated free, {uma256.config.uma_safe_floor_gib:g} GiB floor, {'PASS' if uma256.fits_safe_envelope else 'UNSAFE'})")
    return 0


def build_parser() -> argparse.ArgumentParser:
    p = argparse.ArgumentParser(
        prog="python3 -m sim.s16sim.cli",
        description="Silicon-calibrated 16-Spark GB10 (sm_121a) + K2xK8 RoCEv2 performance & thermal simulator",
    )
    p.add_argument("--json", action="store_true", help="Emit structured JSON output")
    sub = p.add_subparsers(dest="subcommand")

    p_sum = sub.add_parser("summary", help="Full 5-regime roofline, SGLang ledger, UMA, and thermal summary")
    p_sum.add_argument("--json", action="store_true", help="Emit structured JSON output")

    p_uma = sub.add_parser("uma", help="Per-node 128 GB UMA memory budget & Delta-Log KDA sweep")
    p_uma.add_argument("--slots", type=int, default=256)
    p_uma.add_argument("--tree-width", type=int, default=32)
    p_uma.add_argument("--kv-tokens", type=int, default=1_049_600)
    p_uma.add_argument("--snapshots", type=int, default=UmaBudgetConfig.radix_kda_snapshots)
    p_uma.add_argument("--dense-mxfp8", action="store_true")
    p_uma.add_argument("--json", action="store_true")

    p_dec = sub.add_parser("decode", help="Decode step-time, concurrency sweep, and E[tau] sensitivity")
    p_dec.add_argument("--slots", type=int, default=1)
    p_dec.add_argument("--tree-width", type=int, default=24)
    p_dec.add_argument("--context", type=int, default=8192)
    p_dec.add_argument("--eta-imb", type=float, default=None)
    p_dec.add_argument("--dense-mxfp8", action="store_true")
    p_dec.add_argument("--json", action="store_true")

    p_pre = sub.add_parser("prefill", help="SP=16+EP=16 cold prefill & HybridRadixPrefixCache warm TTFT")
    p_pre.add_argument("--tokens", type=int, default=65_534)
    p_pre.add_argument("--dense-mxfp8", action="store_true")
    p_pre.add_argument("--json", action="store_true")

    p_col = sub.add_parser("collectives", help="K_2 □ K_8 4-HCA RoCEv2 collective latency & wire model")
    p_col.add_argument("--bytes", type=int, default=65_536)
    p_col.add_argument("--json", action="store_true")

    p_thm = sub.add_parser("thermal", help="Compact-chassis VRM acpitz RC transient prefill simulator")
    p_thm.add_argument("--tokens", type=int, default=1_048_576)
    p_thm.add_argument("--unpaced", action="store_true")
    p_thm.add_argument("--dense-mxfp8", action="store_true")
    p_thm.add_argument("--ambient-c", type=float, default=26.0)
    p_thm.add_argument("--start-vrm-c", type=float, default=64.5)
    p_thm.add_argument("--json", action="store_true")

    p_hnd = sub.add_parser("hindcast", help="SGLang R3/R6v4/R6v2 hindcast calibration check")
    p_hnd.add_argument("--json", action="store_true")

    return p


def main(argv: Optional[List[str]] = None) -> int:
    parser = build_parser()
    args = parser.parse_args(argv)
    cmd = args.subcommand or "summary"
    if cmd == "summary":
        return _cmd_summary(args)
    if cmd == "uma":
        return _cmd_uma(args)
    if cmd == "decode":
        return _cmd_decode(args)
    if cmd == "prefill":
        return _cmd_prefill(args)
    if cmd == "collectives":
        return _cmd_collectives(args)
    if cmd == "thermal":
        return _cmd_thermal(args)
    if cmd == "hindcast":
        return _cmd_hindcast(args)
    parser.error(f"unknown subcommand: {cmd}")
    return 2


if __name__ == "__main__":
    sys.exit(main())
