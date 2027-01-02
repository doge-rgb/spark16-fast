#!/usr/bin/env python3
"""
Automated verification suite for Track 6 (`sim/`, `scripts/`, `README.md`, `docs/*.md`).

Verifies:
  1. Silicon hardware, topology (`0..15 <-> spark-07..00`, swapped ports on
     `spark-06, 08, 09, 10`, RFC 2544 `198.18.*` `/24` subnets, FNV-1a64 digest),
     and `scripts/cluster16.conf.example` bit-exact equivalence to `s16_topo.hpp`.
  2. Collective physics: dual-rail 16 KiB/512 B striping, conflict-free 7-phase
     K_8 XOR 1-factorization schedule, 2-hop and 3-hop AR16 crossover,
     island FP32 traffic, 0-cross-island `OwnerCache`, and ~268x 65K prefill
     RDMA reduction (`~61.5 GB` vs SGLang `16.50 TB`).
  3. Per-node 128 GB UMA budget: `5,200 B/tok` (`332,800 B/page`) `OwnerCache`,
     `<=4,100` tok/slot KV capacity at `C=256`, and FP32 delta-log sizing
     against the 10 GiB memory floor at different tree widths.
  4. Roofline & VRM RC thermal physics: lossless BF16 default, `C=1 M=1` DRAM floor,
     matched-concurrency `C=8` & ridge `C=128..256` scaling, `E[tau] = 3.514..8.0`
     sensitivity monotonicity, `<5 ms` exact replay classified as
     `response-cache / non-comparable`, R6v4 unpaced `85.5 C` VRM cutoff reproduction,
     and thermally safe `<= 81.5 C` 1M cold prefill completion in `230..290 s`.
  5. Subprocess execution of `python3 -m sim.s16sim.cli`, `bash -n scripts/*.sh`,
     `fleet_preflight.py --offline-selftest`, `qualify_spark16.py --offline-selftest`,
     and `cluster_start.sh` / `cluster_stop.sh` / `pack_and_distribute.sh --dry-run`.
  6. Documentation integrity & repository hygiene: Markdown links, images and
     `#anchor` headings across both READMEs and `docs/*.md`, Mermaid diagram rules,
     newest-first SGLang baseline ordering, `not measured` status compliance, zero
     mutable container tags, zero persistent daemons/timers/swap/cache-drop loops, and zero
     private IPs, forbidden real hostnames, secrets, or deferred work markers.
"""

from __future__ import annotations

import hashlib
import json
import os
import re
import subprocess
import sys
import tempfile
import unittest
from dataclasses import replace
from pathlib import Path
from typing import Dict, List, Set
from urllib.parse import unquote

REPO_ROOT = Path(__file__).resolve().parents[1]
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

from sim.s16sim import (  # noqa: E402
    BENCHMARK_STATUS_SPARK16_FAST,
    GB10_NODE,
    K2K8_FABRIC,
    KIMI_K31_MODEL,
    PREDICTION_METHOD_LABEL,
    RANK_TABLE,
    SGLANG_BASELINES_NEWEST_FIRST,
    ThermalSimConfig,
    UmaBudgetConfig,
    acceptance_sensitivity_table,
    compare_delta_log_vs_naive_sweep,
    compare_moe_ep_wire,
    compute_thermal_pace_state,
    compute_topo_fnv1a64,
    compute_uma_budget,
    k8_xor_conflict_free_schedule,
    parse_cluster_conf_text,
    plan_one_to_one_striping,
    predict_ar16,
    predict_cold_prefill,
    predict_decode_step,
    predict_owner_cache_roundtrip,
    predict_pair_ag16,
    predict_pair_local,
    predict_rs16,
    predict_warm_ttft,
    run_sglang_hindcast_check,
    simulate_prefill_thermal_rc,
    sweep_decode_concurrency,
    sweep_tree_widths,
    validate_k2k8_topology,
)


def _documented_defaults(filename: str) -> Dict[str, str]:
    text = (REPO_ROOT / "docs" / filename).read_text(encoding="utf-8")
    return dict(re.findall(r"^\| `(S16_\w+)` \| `(\w+)`", text, re.MULTILINE))


def _github_slugify(heading: str) -> str:
    """Approximates GitHub Flavored Markdown heading anchor generation."""
    txt = heading.strip()
    txt = re.sub(r"`([^`]*)`", r"\1", txt)
    txt = re.sub(r"\[([^\]]+)\]\([^)]+\)", r"\1", txt)
    txt = txt.lower()
    txt = re.sub(r"[^\w\s-]", "", txt)
    txt = re.sub(r"\s", "-", txt)
    return txt


def _collect_markdown_anchors(md_text: str) -> Set[str]:
    anchors: Set[str] = set()
    counts: Dict[str, int] = {}
    in_fence = False
    for line in md_text.splitlines():
        stripped = line.strip()
        if stripped.startswith("```") or stripped.startswith("~~~~"):
            in_fence = not in_fence
            continue
        if in_fence:
            continue
        m = re.match(r"^#{1,6}\s+(.*)$", stripped)
        if m:
            raw = re.sub(r"\s+#+\s*$", "", m.group(1))
            slug = _github_slugify(raw)
            if slug in counts:
                counts[slug] += 1
                anchors.add(f"{slug}-{counts[slug]}")
            else:
                counts[slug] = 0
                anchors.add(slug)
    return anchors


class TestSimPhysicsAndTopology(unittest.TestCase):
    def test_gb10_and_model_constants(self) -> None:
        self.assertEqual(GB10_NODE.num_sms, 48)
        self.assertEqual(GB10_NODE.max_optin_smem_bytes, 101_376)
        self.assertEqual(GB10_NODE.l2_cache_bytes, 25_165_824)
        self.assertAlmostEqual(GB10_NODE.l2_hot_cuda_malloc_gbps, 1524.4)
        self.assertAlmostEqual(GB10_NODE.uma_sustained_gbps, 245.0)
        self.assertAlmostEqual(GB10_NODE.tflops_mxfp8_mxfp4, 214.00)
        self.assertAlmostEqual(GB10_NODE.tflops_bf16, 107.06)
        self.assertEqual(GB10_NODE.gpc_clock_cap_mhz, 2200)
        self.assertFalse(GB10_NODE.has_tcgen05)
        self.assertFalse(GB10_NODE.has_tmem)

        self.assertTrue(435.0 <= GB10_NODE.bf16_ridge_tokens <= 439.0)
        self.assertTrue(454.0 <= GB10_NODE.mxfp4_ridge_tokens_per_expert <= 466.0)

        self.assertEqual(KIMI_K31_MODEL.total_params, 2_780_095_495_552)
        self.assertEqual(KIMI_K31_MODEL.active_params_per_token, 104_352_612_352)
        self.assertEqual(KIMI_K31_MODEL.checkpoint_bytes, 1_561_217_377_280)
        self.assertEqual(KIMI_K31_MODEL.num_layers, 93)
        self.assertEqual(KIMI_K31_MODEL.num_kda_layers, 69)
        self.assertEqual(KIMI_K31_MODEL.num_mla_layers, 24)
        self.assertEqual(KIMI_K31_MODEL.num_experts, 896)
        self.assertEqual(KIMI_K31_MODEL.num_experts_per_token, 16)
        self.assertEqual(KIMI_K31_MODEL.routed_expert_hidden_size, 3584)
        self.assertEqual(KIMI_K31_MODEL.derisked_modified_bf16_tensors, 1048)
        self.assertEqual(KIMI_K31_MODEL.derisked_modified_mxfp4_bytes, 0)

        mla_layers = KIMI_K31_MODEL.mla_layer_indices()
        self.assertEqual(len(mla_layers), 24)
        self.assertEqual(KIMI_K31_MODEL.dspark_tap_layers, (75, 79, 83, 87, 91))
        self.assertEqual(KIMI_K31_MODEL.dspark_tap_layers, mla_layers[-6:-1])
        self.assertEqual(mla_layers[-2:], (91, 92))  # Back-to-back MLA layers L91 & L92

    def test_k2k8_topology_and_cluster16_conf_parity(self) -> None:
        ok, msg = validate_k2k8_topology(RANK_TABLE)
        self.assertTrue(ok, msg)

        swapped_names = {e.logical_name for e in RANK_TABLE if e.has_swapped_ports}
        self.assertEqual(swapped_names, {"spark-06", "spark-08", "spark-09", "spark-10"})
        self.assertEqual(RANK_TABLE[0].logical_name, "spark-07")
        self.assertEqual(RANK_TABLE[15].logical_name, "spark-00")
        self.assertEqual(RANK_TABLE[0].http_port, 8199)
        for r in range(1, 16):
            self.assertEqual(RANK_TABLE[r].http_port, 0)

        conf_path = REPO_ROOT / "scripts" / "cluster16.conf.example"
        kv, parsed_ranks = parse_cluster_conf_text(conf_path.read_text(encoding="utf-8"))
        self.assertEqual(parsed_ranks, RANK_TABLE)
        self.assertEqual(kv["eth_mtu"], "1500")
        self.assertEqual(kv["ibv_path_mtu"], "1024")
        self.assertEqual(kv["gid_index"], "3")
        self.assertEqual(kv["traffic_class"], "0")
        self.assertEqual(kv["gpc_clock_mhz"], "2200")
        self.assertEqual(kv["vrm_pace_c"], "81.5")
        self.assertEqual(compute_topo_fnv1a64(parsed_ranks), compute_topo_fnv1a64(RANK_TABLE))

    def test_collectives_striping_xor_and_wire_reduction(self) -> None:
        s_inline = plan_one_to_one_striping(False, 80)
        self.assertTrue(s_inline.use_inline_blueflame)
        self.assertFalse(s_inline.use_dual_rail)
        self.assertEqual(s_inline.rail0_bytes, 80)
        self.assertEqual(s_inline.rail1_bytes, 0)
        for n in (448, 455, 512):
            self.assertTrue(plan_one_to_one_striping(False, n).use_inline_blueflame)
        for n in (513, 910, 948, 956):
            self.assertFalse(plan_one_to_one_striping(False, n).use_inline_blueflame)

        s_1rail = plan_one_to_one_striping(True, 16_384)
        self.assertFalse(s_1rail.use_inline_blueflame)
        self.assertFalse(s_1rail.use_dual_rail)

        s_2rail = plan_one_to_one_striping(False, 65_536)
        self.assertTrue(s_2rail.use_dual_rail)
        self.assertEqual(s_2rail.rail0_bytes % 64, 0)
        self.assertEqual(s_2rail.rail0_bytes + s_2rail.rail1_bytes, 65_536)

        # Verify 7-phase K_8 XOR schedule is an exact conflict-free 1-factorization
        sched = k8_xor_conflict_free_schedule()
        self.assertEqual(len(sched), 7)
        all_directed = set()
        for phase, pairs in sched.items():
            senders = [a for a, _ in pairs]
            receivers = [b for _, b in pairs]
            self.assertEqual(sorted(senders), list(range(8)), f"phase {phase} sender collision")
            self.assertEqual(sorted(receivers), list(range(8)), f"phase {phase} receiver collision")
            for a, b in pairs:
                self.assertNotEqual(a, b)
                all_directed.add((a, b))
        self.assertEqual(len(all_directed), 8 * 7)

        # AR16 crossover, island FP32 transport and the historical latency fit
        self.assertEqual(K2K8_FABRIC.ar16_two_hop_max_bytes, 7_168)
        self.assertEqual(predict_ar16(7_168).hops, 2)
        self.assertEqual(predict_ar16(7_169).hops, 3)
        self.assertEqual(predict_ar16(14_336), predict_ar16(14_336, mode="3hop"))
        two_hop = replace(K2K8_FABRIC, ar16_two_hop_max_bytes=28_672)
        self.assertEqual(predict_ar16(28_672, fabric=two_hop).hops, 2)
        self.assertEqual(predict_ar16(28_673, fabric=two_hop).hops, 3)
        ar_small = predict_ar16(14_336, mode="2hop")
        self.assertEqual(ar_small.hops, 2)
        self.assertEqual(ar_small.switch_wire_bytes_per_node, 14 * 14_336)
        self.assertAlmostEqual(ar_small.latency_us, 8.5 + K2K8_FABRIC.rdma_write_16b_us
                               + 14_336 / (1e3 * K2K8_FABRIC.single_rail_GBps) + 13.0
                               + 14 * 14_336 / (1e3 * K2K8_FABRIC.dual_rail_GBps))

        ar_bulk = predict_ar16(40 * 1024 * 1024, mode="auto")
        self.assertEqual(ar_bulk.hops, 3)
        self.assertTrue(ar_bulk.uses_xor_7phase)
        self.assertTrue(4500.0 <= ar_bulk.latency_us <= 5400.0)  # Calibrated to 4.964 ms @ 40 MiB
        ar_ring = predict_ar16(40 * 1024 * 1024, mode="nccl_ring16")
        self.assertEqual(ar_ring.direct_wire_bytes_per_node / ar_bulk.direct_wire_bytes_per_node, 7.5)
        for dtype, size_in, size_out in (("bf16", 2, 2), ("f32", 4, 4), ("f32_to_bf16", 4, 2)):
            ar = predict_ar16(8192 * size_in, dtype=dtype)
            self.assertEqual(ar.direct_wire_bytes_per_node, 1024 * 4)
            self.assertEqual(ar.switch_wire_bytes_per_node, 7 * 1024 * (size_in + size_out))

        # OwnerCache 0 cross-island bytes
        oc = predict_owner_cache_roundtrip(8)
        self.assertEqual(oc.direct_wire_bytes_per_node, 0.0)
        self.assertGreater(oc.switch_wire_bytes_per_node, 0.0)

        # 65K prefill wire volume: ~61.5 GB vs SGLang 16.50 TB (~268x reduction)
        wire65k = compare_moe_ep_wire(65_534)
        ep16_gb = wire65k.ep16_per_node_bytes / 1e9
        self.assertTrue(60.5 <= ep16_gb <= 62.5, f"expected ~61.5 GB, got {ep16_gb:.2f} GB")
        self.assertTrue(264.0 <= wire65k.rdma_reduction_vs_sglang_x <= 272.0)

        # Pair-local, AG16, RS16 sanity
        self.assertAlmostEqual(predict_pair_local(4096).latency_us, 13.87, delta=0.5)
        self.assertTrue(predict_pair_ag16(1280).uses_blueflame_inline)
        self.assertEqual(predict_rs16(131072).hops, 2)
        self.assertEqual(predict_rs16(131072).direct_wire_bytes_per_node, 4 * 4096)

    def test_radix_snapshot_budget_at_full_kv_capacity(self) -> None:
        budget = compute_uma_budget()
        self.assertEqual(budget.config.kv_pool_tokens, 1_049_600)
        self.assertEqual(budget.config.radix_kda_snapshots, 64)
        self.assertEqual(budget.config.uma_safe_floor_gib, 10.0)
        self.assertAlmostEqual(GB10_NODE.safe_envelope_min_gib, 107.89)
        self.assertAlmostEqual(GB10_NODE.safe_envelope_max_gib, 108.62)
        self.assertEqual(budget.radix_snapshot_mib_each, budget.kda_committed_mib_per_slot)
        self.assertEqual(budget.radix_snapshots_gib, 64 * 28_085_760 / (1 << 30))
        self.assertEqual(budget.dspark_state_gib, ((64 + 64) * 2_648_320 + 64 * 143_360) / (1 << 30))
        at_floor = compute_uma_budget(replace(budget.config, clean_mem_available_gib=budget.total_resident_gib + 10.0))
        self.assertFalse(at_floor.fits_safe_envelope)

        # Apply only the additional payload to the measured rank-0 headroom.
        # The planning model omits alignment and some runtime allocations.
        doubled = compute_uma_budget(replace(budget.config, radix_kda_snapshots=128))
        extra_gib = doubled.total_resident_gib - budget.total_resident_gib
        self.assertAlmostEqual(extra_gib, 64 * (28_085_760 + 2_648_320) / (1 << 30))
        self.assertLess(10.34 - extra_gib, budget.config.uma_safe_floor_gib)

    def test_uma_budget_and_delta_log_vs_naive_oom(self) -> None:
        dl64 = compute_uma_budget(UmaBudgetConfig(max_slots=64, max_tree_nodes=32))
        self.assertEqual(dl64.owner_cache_bytes_per_token, 5200)
        self.assertEqual(dl64.owner_cache_bytes_per_page, 332_800)
        self.assertAlmostEqual(dl64.owner_cache_kv_gib, 5.083, delta=0.02)
        self.assertAlmostEqual(dl64.unsharded_kv_saved_gib, 13.40, delta=0.05)
        self.assertAlmostEqual(dl64.static_subtotal_gib, 91.96, delta=0.05)
        self.assertTrue(dl64.fits_safe_envelope)
        self.assertEqual(dl64.dspark_weights_gib, 4_959_959_810 / 16 / (1 << 30))
        single = compute_uma_budget(UmaBudgetConfig(max_slots=64, max_tree_nodes=1))
        self.assertEqual(single.dspark_state_gib, 0.0)
        self.assertEqual(single.kda_tree_scratch_mib_per_slot, 955_512 / (1 << 20))

        dl256 = compute_uma_budget(UmaBudgetConfig(max_slots=256, max_tree_nodes=32))
        self.assertEqual(dl256.mean_kv_tokens_per_slot, 4100)
        self.assertEqual(dl256.kda_tree_scratch_mib_per_slot, 32 * 955_512 / (1 << 20))
        self.assertFalse(dl256.fits_safe_envelope)
        self.assertLess(dl256.remaining_mem_available_gib, 10.0)
        # W=8 would pass the old 8 GiB check but falls below the runtime floor.
        dl256_w8 = compute_uma_budget(UmaBudgetConfig(max_slots=256, max_tree_nodes=8))
        self.assertEqual(dl256_w8.kda_tree_scratch_mib_per_slot, 8 * 955_512 / (1 << 20))
        self.assertFalse(dl256_w8.fits_safe_envelope)
        self.assertGreater(dl256_w8.remaining_mem_available_gib, 8.0)
        self.assertLess(dl256_w8.remaining_mem_available_gib, 10.0)

        nv24 = compute_uma_budget(
            UmaBudgetConfig(max_slots=24, max_tree_nodes=32, kda_tree_mode="naive_branch_copies")
        )
        self.assertFalse(nv24.fits_safe_envelope)
        nv256 = compute_uma_budget(
            UmaBudgetConfig(max_slots=256, max_tree_nodes=32, kda_tree_mode="naive_branch_copies")
        )
        self.assertFalse(nv256.fits_safe_envelope)
        self.assertGreater(nv256.total_resident_gib, 250.0)

        sweep = compare_delta_log_vs_naive_sweep()
        self.assertEqual([dl.config.max_slots for dl, _ in sweep if not dl.fits_safe_envelope], [256])
        self.assertTrue(any(not nv.fits_safe_envelope for _, nv in sweep))

    def test_roofline_sensitivity_and_thermal_rc(self) -> None:
        # 1. C=1 M=1 lossless BF16 DRAM bandwidth physics ceiling + T=0 vs T=1.0, top_p=0.95 delta
        c1_m1 = predict_decode_step(slots_c=1, tree_width_w=1)
        self.assertEqual(c1_m1.dense_precision, "bf16_lossless_default")
        self.assertEqual(c1_m1.status, BENCHMARK_STATUS_SPARK16_FAST)
        self.assertEqual(c1_m1.sampling_regime, "gpu_sharded_nucleus_top_p")
        self.assertTrue(36.3 <= c1_m1.step_time_ms <= 40.5)
        self.assertTrue(24.8 <= c1_m1.committed_tok_s <= 27.5)

        c1_m1_greedy = predict_decode_step(slots_c=1, tree_width_w=1, temperature=0.0)
        self.assertEqual(c1_m1_greedy.sampling_regime, "greedy_cauchy_schwarz_pruned")
        self.assertLess(c1_m1_greedy.dense_bytes_gb, c1_m1.dense_bytes_gb)
        self.assertLess(c1_m1_greedy.step_time_ms, c1_m1.step_time_ms)

        c1_m1_gumbel_fast = predict_decode_step(slots_c=1, tree_width_w=1, temperature=1.0, top_p=1.0)
        self.assertEqual(c1_m1_gumbel_fast.sampling_regime, "gpu_sharded_gumbel_max_fast")

        # High-batch M=4096 (C=256, W=16): sharded sm_121a GPU verify saves >300 ms/step vs full-vocab host PAIR_AG16!
        m4096_gpu = predict_decode_step(slots_c=256, tree_width_w=16, temperature=1.0, top_p=0.95)
        m4096_cpu = predict_decode_step(
            slots_c=256, tree_width_w=16, temperature=1.0, top_p=0.95, naive_cpu_full_vocab_verify=True
        )
        self.assertLessEqual(m4096_gpu.lm_head_verify_overhead_ms, 3.0)
        self.assertGreater(m4096_cpu.lm_head_verify_overhead_ms, 300.0)
        self.assertGreater(m4096_gpu.naive_cpu_ag16_avoided_ms, 300.0)

        # 2. C=1 Tree-DSpark W=24
        c1_w24 = predict_decode_step(slots_c=1, tree_width_w=24)
        self.assertTrue(64.0 <= c1_w24.step_time_ms <= 76.0)
        self.assertTrue(85.0 <= c1_w24.committed_tok_s <= 135.0)

        # 3. Monotonic concurrency scaling C=1..256 & matched C=8
        conc = sweep_decode_concurrency(dense_mxfp8=False)
        tps_list = [r.committed_tok_s for r in conc]
        self.assertEqual(tps_list, sorted(tps_list))
        c8 = [r for r in conc if r.slots_c == 8][0]
        self.assertGreater(c8.speedup_vs_r6v4_anchor_x, 3.0)
        c256 = [r for r in conc if r.slots_c == 256][0]
        self.assertGreaterEqual(c256.committed_tok_s, 2400.0)
        self.assertIn("not measured", c256.sglang_matched_c_status)

        conc_mxfp8 = sweep_decode_concurrency(dense_mxfp8=True)
        c256_mxfp8 = [r for r in conc_mxfp8 if r.slots_c == 256][0]
        self.assertGreaterEqual(c256_mxfp8.committed_tok_s, 3500.0)

        # 4. Tree width sweep & E[tau] acceptance sensitivity monotonicity
        widths = sweep_tree_widths(slots_c=1)
        self.assertGreater(widths[-1].committed_tok_s, widths[0].committed_tok_s * 3.0)

        sens = acceptance_sensitivity_table()
        c1_sens = [r.committed_tok_s for r in sens if r.slots_c == 1]
        self.assertEqual(c1_sens, sorted(c1_sens))
        self.assertAlmostEqual(sens[0].expected_accept_len, 3.514, places=3)

        # 5. Cold SP=16+EP=16 & Warm Radix+KDA TTFT (including non-comparable T=0 replay separation)
        pf65 = predict_cold_prefill(65_534)
        self.assertTrue(6000.0 <= pf65.throughput_tok_s <= 6800.0)
        self.assertTrue(60.5 <= pf65.rdma_volume_gb <= 62.5)
        self.assertGreater(pf65.rdma_reduction_vs_r6v2_x or 0.0, 260.0)

        warm_suffix = predict_warm_ttft(65_534, uncached_suffix_tokens=2)
        self.assertEqual(warm_suffix.classification, "inference_warm_suffix")
        self.assertTrue(40.0 <= warm_suffix.total_ttft_ms <= 50.0)
        self.assertIsNotNone(warm_suffix.comparable_speedup_vs_r6v2_x)

        warm_replay = predict_warm_ttft(65_534, uncached_suffix_tokens=0, exact_deterministic_output_replay=True)
        self.assertEqual(warm_replay.classification, "response-cache / non-comparable")
        self.assertLess(warm_replay.total_ttft_ms, 5.0)
        self.assertIsNone(warm_replay.comparable_speedup_vs_r6v2_x)

        # 6. ThermalPaceState hysteresis & 1M prefill RC transient simulation
        self.assertEqual(compute_thermal_pace_state(76.0, 65.0).throttle_level, 0)
        self.assertEqual(compute_thermal_pace_state(79.5, 70.0).throttle_level, 1)
        self.assertEqual(compute_thermal_pace_state(81.6, 73.0).throttle_level, 2)
        # Hysteresis hold stays at level 2 at 80.2 C when prev_in_cooldown=True, releases at <=79.5 C
        self.assertEqual(compute_thermal_pace_state(80.2, 72.0, prev_in_cooldown=True).throttle_level, 2)
        self.assertEqual(compute_thermal_pace_state(79.4, 71.0, prev_in_cooldown=True).throttle_level, 1)
        self.assertEqual(compute_thermal_pace_state(84.6, 78.0).throttle_level, 3)

        r6v4_fail = simulate_prefill_thermal_rc(
            ThermalSimConfig(total_tokens=1_032_192, pacing_enabled=False, sglang_redundant_rate=True)
        )
        self.assertFalse(r6v4_fail.completed)
        self.assertTrue(r6v4_fail.tripped_hardware_cutoff)
        self.assertEqual(r6v4_fail.outcome_tag, "failed")
        self.assertTrue(100_000 <= r6v4_fail.processed_tokens <= 125_000)

        paced_1m = simulate_prefill_thermal_rc(
            ThermalSimConfig(total_tokens=1_048_576, pacing_enabled=True)
        )
        self.assertTrue(paced_1m.completed)
        self.assertFalse(paced_1m.tripped_hardware_cutoff)
        self.assertLessEqual(paced_1m.peak_vrm_acpitz_c, 81.55)
        self.assertTrue(230.0 <= paced_1m.elapsed_time_s <= 290.0)

    def test_sglang_hindcast_calibration(self) -> None:
        rows = run_sglang_hindcast_check()
        self.assertEqual(len(rows), 5)
        for r in rows:
            self.assertTrue(
                r.within_tolerance,
                f"SGLang hindcast failed on {r.profile_id} ({r.workload_desc}): "
                f"measured={r.measured_value} vs pred={r.hindcast_predicted_value:.2f} "
                f"(err={r.relative_error_pct:.2f}% > {r.tolerated_max_err_pct}%)",
            )


class TestCliScriptsAndDocsAudit(unittest.TestCase):
    def test_cli_subcommands_json(self) -> None:
        for subcmd in ("summary", "uma", "decode", "prefill", "collectives", "thermal", "hindcast"):
            proc = subprocess.run(
                [sys.executable, "-m", "sim.s16sim.cli", subcmd, "--json"],
                cwd=REPO_ROOT,
                capture_output=True,
                text=True,
                timeout=20,
                check=True,
            )
            data = json.loads(proc.stdout)
            self.assertIsInstance(data, dict)

    def test_bash_syntax_and_dry_runs(self) -> None:
        sh_files = [
            REPO_ROOT / "scripts" / "bringup_sm121_kernels.sh",
            REPO_ROOT / "scripts" / "cluster_start.sh",
            REPO_ROOT / "scripts" / "cluster_stop.sh",
            REPO_ROOT / "scripts" / "pack_and_distribute.sh",
        ]
        for sh in sh_files:
            self.assertTrue(sh.is_file(), f"missing script: {sh}")
            subprocess.run(["bash", "-n", str(sh)], cwd=REPO_ROOT, check=True, timeout=10)
            dry_cmd = [str(sh), "--dry-run"]
            if sh.name != "bringup_sm121_kernels.sh":
                dry_cmd = [str(sh), "--config", str(REPO_ROOT / "scripts" / "cluster16.conf.example"), "--dry-run"]
            proc = subprocess.run(
                dry_cmd,
                cwd=REPO_ROOT,
                capture_output=True,
                text=True,
                timeout=20,
                check=True,
            )
            self.assertIn("[dry-run]", proc.stdout)

        # Verify cluster_start.sh defaults to authenticated LAN on port 8199 on Rank 0 and --worker on Ranks 1..15
        start_out = subprocess.run(
            [
                str(REPO_ROOT / "scripts" / "cluster_start.sh"),
                "--config",
                str(REPO_ROOT / "scripts" / "cluster16.conf.example"),
                "--dry-run",
            ],
            cwd=REPO_ROOT,
            capture_output=True,
            text=True,
            timeout=20,
            check=True,
        ).stdout
        self.assertIn("http=0.0.0.0:8199", start_out)
        self.assertEqual(start_out.count("--allow-remote-bind"), 1)
        self.assertEqual(start_out.count("--api-key-env S16_KEY"), 1)
        self.assertIn("--worker", start_out)
        self.assertIn("lossless-bf16", start_out)

        start = [str(REPO_ROOT / "scripts" / "cluster_start.sh"), "--config",
                 str(REPO_ROOT / "scripts" / "cluster16.conf.example"), "--dry-run"]
        local = subprocess.run(start + ["--loopback-only"], env={**os.environ, "S16_KEY": "dry-run-marker"},
                               capture_output=True, text=True, check=True, timeout=20).stdout
        self.assertIn("http=127.0.0.1:8199", local)
        self.assertNotIn("--allow-remote-bind", local)
        self.assertNotIn("dry-run-marker", local)
        self.assertIn("--api-key-env S16_KEY", local)
        defaults = {"S16_MOE_EP1_TP16": "0", "S16_MLA_QA_SHARD": "1", "S16_LMHEAD_BF16": "1"}
        plan = subprocess.run(start, env={k: v for k, v in os.environ.items() if k not in defaults},
                              cwd=REPO_ROOT, capture_output=True, text=True, timeout=20, check=True).stdout
        self.assertEqual(plan.count("--ep-size 8 --moe-tp-size 2"), 16)
        self.assertIn("--http-threads 72", plan)
        self.assertEqual(plan.count("|| exit 1; nohup env"), 16)
        self.assertEqual(plan.count("</dev/null & echo"), 16)
        for name, value in defaults.items():
            self.assertEqual(plan.count(f"{name}={value} "), 16)
        for name in [*defaults, "S16_DSPARK_CONF_MODE", "S16_DSPARK_MAX_BLOCKS"]:
            empty = subprocess.run(start, env={**os.environ, name: ""}, cwd=REPO_ROOT,
                                   capture_output=True, text=True, timeout=20)
            self.assertEqual(empty.returncode, 2)
            self.assertIn(name, empty.stderr)
        original = subprocess.run(start, env={**os.environ, "S16_MOE_EP2_TP8": "0", "S16_MOE_EP1_TP16": "0"},
                                  cwd=REPO_ROOT, capture_output=True, text=True, timeout=20, check=True).stdout
        self.assertEqual(original.count("S16_MOE_EP2_TP8=0 "), 16)
        overrides = {"S16_MOE_EP2_TP8": "1", "S16_PREFILL_DUAL_MB": "2", "S16_SP16_MIN_ROWS": "64",
                     "S16_PREFILL_RS_SLICES": "4", "S16_MOE_TILE_POLICY": "auto", "S16_DSPARK_GUMBEL_DRAFT": "0",
                     "S16_AR16_TWOHOP_MAX_BYTES": "7168", "S16_REDUCE_POOL_THREADS": "6",
                     "S16_MLA_QA_SHARD": "0", "S16_REDUCE_POOL_MIN_ELEMS": "512",
                     "S16_REDUCE_SUBTREE8_MIN_ELEMS": "1024", "S16_REDUCE_FINAL2_MIN_ELEMS": "4096",
                     "S16_MOE_EP1_TP16": "1", "S16_LMHEAD_BF16": "0",
                     "S16_DSPARK_CONF_MODE": "raw_q", "S16_DSPARK_MAX_BLOCKS": "2"}
        overrides["S16_ENABLE_PARITY_PROBES"] = "0"
        plan = subprocess.run(start + ["--dense-mxfp8"], env={**os.environ, **overrides}, cwd=REPO_ROOT,
                              capture_output=True, text=True, timeout=20, check=True).stdout
        for name, value in overrides.items():
            self.assertEqual(plan.count(f"{name}={value} "), 16)
        probes = subprocess.run(start, env={**os.environ, "S16_ENABLE_PARITY_PROBES": "yes"}, cwd=REPO_ROOT,
                                capture_output=True, text=True, timeout=20, check=True).stdout
        self.assertEqual(probes.count("S16_ENABLE_PARITY_PROBES=1 "), 16)
        for name, bad in zip(overrides, ("2", "3", "513", "3", "invalid", "2", "-1", "9",
                                         "2", "-1", "1K", "4.0", "2", "2", "bad", "4")):
            proc = subprocess.run(start, env={**os.environ, **overrides, name: bad}, cwd=REPO_ROOT,
                                  capture_output=True, text=True, timeout=20)
            self.assertEqual(proc.returncode, 2)
            self.assertIn(name, proc.stderr)

        # Cross-track CLI flag verification against pack/*.py and mk/cpu_pack.mk
        pack_dry_ep16 = subprocess.run(
            [
                str(REPO_ROOT / "scripts" / "pack_and_distribute.sh"),
                "--config",
                str(REPO_ROOT / "scripts" / "cluster16.conf.example"),
                "--ep-size",
                "16",
                "--dry-run",
            ],
            cwd=REPO_ROOT,
            capture_output=True,
            text=True,
            timeout=20,
            check=True,
        ).stdout
        self.assertIn("--checkpoint-dir", pack_dry_ep16)
        self.assertIn("--output-dir", pack_dry_ep16)
        self.assertIn("--moe-tp-size 1", pack_dry_ep16)
        self.assertIn("kimi_k31_rank00.s16p", pack_dry_ep16)
        self.assertIn("/rank00.s16p", pack_dry_ep16)
        self.assertNotIn("--dense-mxfp8", pack_dry_ep16)

        pack_dry_ep8 = subprocess.run(
            [
                str(REPO_ROOT / "scripts" / "pack_and_distribute.sh"),
                "--config",
                str(REPO_ROOT / "scripts" / "cluster16.conf.example"),
                "--dry-run",
            ],
            cwd=REPO_ROOT,
            capture_output=True,
            text=True,
            timeout=20,
            check=True,
        ).stdout
        self.assertIn("--ep-size 8 --moe-tp-size 2", pack_dry_ep8)

        bringup_dry = subprocess.run(
            [str(REPO_ROOT / "scripts" / "bringup_sm121_kernels.sh"), "--dry-run"],
            cwd=REPO_ROOT,
            capture_output=True,
            text=True,
            timeout=20,
            check=True,
        ).stdout
        self.assertIn("s16-parity-harness", bringup_dry)
        self.assertIn("--dlopen", bringup_dry)

    def test_rank0_scheduler_and_http_launcher(self) -> None:
        start = [str(REPO_ROOT / "scripts" / "cluster_start.sh"), "--dry-run"]
        # Default, minimum, maximum and invalid values for each coordinator setting.
        settings = {
            "S16_DECODE_EXACT_ROWS": ("1", "0", "1", "2"),
            "S16_DECODE_BUDGET_8": ("40", "8", "256", "7", "257"),
            "S16_DECODE_BUDGET_16": ("64", "16", "256", "15", "257"),
            "S16_DECODE_BUDGET_32": ("128", "32", "256", "31", "257"),
            "S16_DECODE_SLOT_CAP": ("auto", "1", "24", "0", "25", "abc", "01", "-1"),
            "S16_PER_SLOT_LEXICAL_BYPASS": ("1", "0", "1", "2"),
            "S16_PREFILL_FAIR_SCHED": ("1", "0", "1", "2"),
            "S16_SSE_PING_SECONDS": ("10", "0", "300", "-1", "301"),
            "S16_LOOP_GUARD": ("1", "0", "1", "2"),
            "S16_ALLOW_EMPTY_THINK": ("0", "0", "1", "2"),
            "S16_TOOL_RESULT_LRU_MB": ("64", "0", "64", "-1", "65"),
            "S16_SYSTEM_MESSAGE_POLICY": ("chronological", "fold", "chronological", "other"),
        }
        for doc in ("wave10-pass-b.md", "running-spark16.md"):
            table = _documented_defaults(doc)
            for name, choices in settings.items():
                self.assertEqual(table.get(name), choices[0], (doc, name))
        flags = {"S16_PRESERVE_CLEARED_TOOL_RESULTS": "FaLsE", "CIS_PRESERVE_CLEARED_TOOL_RESULTS": "OFF"}
        base = {k: v for k, v in os.environ.items() if k not in settings and k not in flags}
        base.pop("S16_SYSTEM_MESSAGES", None)
        keys = {"S16_KEY": "endpoint-private-marker", "S16_ADMIN_KEY": "management-private-marker"}
        # Exercise both unset and explicitly specified defaults.
        for i, slots, explicit in ((0, 64, False), (0, 64, True), (1, 1, True), (2, 256, True)):
            expected = {name: values[i] for name, values in settings.items()}
            env = {**base, **keys, **(expected if explicit else {})}
            proc = subprocess.run(start + ["--max-slots", str(slots)], env=env,
                                  capture_output=True, text=True, check=True, timeout=20)
            for key in keys.values():
                self.assertNotIn(key, proc.stdout + proc.stderr)
            rank0 = next(line for line in proc.stdout.splitlines() if "--rank 0 " in line)
            self.assertIn(f"--http-threads {slots + 8} ", rank0)
            for name, value in expected.items():
                self.assertEqual(proc.stdout.count(f"{name}="), 1)
                self.assertIn(f"{name}={value} ", rank0)
        for policy in ("fold", "chronological"):
            env = {**base, **keys, **flags, "S16_SYSTEM_MESSAGES": "fold"}
            if policy == "chronological":
                env["S16_SYSTEM_MESSAGE_POLICY"] = policy
            plan = subprocess.run(start, env=env, capture_output=True, text=True, check=True, timeout=20).stdout
            rank0 = next(line for line in plan.splitlines() if "--rank 0 " in line)
            self.assertIn(f"S16_SYSTEM_MESSAGE_POLICY={policy} ", rank0)
            for flag in flags:
                self.assertIn(f"{flag}=0 ", rank0)
                self.assertEqual(plan.count(f"{flag}="), 1)
        for name, values in settings.items():
            for bad in ("", values[0] + "x", *values[3:]):
                proc = subprocess.run(start, env={**base, name: bad}, capture_output=True, text=True, timeout=20)
                self.assertEqual(proc.returncode, 2, (name, bad))
                self.assertIn(name, proc.stderr)
        for bad in (" ", "secret-marker\nsecond", "secret-marker\r"):
            proc = subprocess.run(start, env={**base, "S16_ADMIN_KEY": bad},
                                  capture_output=True, text=True, timeout=20)
            self.assertEqual(proc.returncode, 2)
            self.assertIn("S16_ADMIN_KEY", proc.stderr)
            self.assertNotIn("secret-marker", proc.stdout + proc.stderr)

    def test_long_prefill_consensus_launcher(self) -> None:
        start = [str(REPO_ROOT / "scripts" / "cluster_start.sh"), "--dry-run"]
        settings = {
            "S16_DSA_WAYS": ("auto", "8", "16"), "S16_DSA_SCORER": ("q8", "legacy"),
            "S16_DSA_K_PAGES": ("16", "8", "32"), "S16_DSA_TOPK_MODE": ("radix11", "legacy"),
            "S16_DSA_SCORE_ROWS": ("auto", "8", "16", "32"),
            "S16_MLA_LONG_MODE": ("auto", "owner", "broadcast"),
            "S16_REG_ROUTED_GATHER": ("0", "1"), "S16_MOE_W13_PREFETCH": ("1", "0"),
            "S16_MOE_W13_TILE": ("32", "64"), "S16_KDA_ANCESTOR_MASKS": ("1", "0"),
            "S16_RS16_REGISTERED_SHARD_ELEMS": ("163840", "262144"),
            "S16_RS16_SWITCH_WAVE": ("auto", "2", "4"), "S16_SP16_MIN_ROWS": ("64", "257", "512"),
            "S16_MOE_EP2_TP8": ("1", "0"), "S16_PREFILL_DUAL_MB": ("1", "0", "2"),
            "S16_PREFILL_RS_SLICES": ("4", "0", "1", "2"), "S16_MOE_TILE_POLICY": ("auto", "narrow", "wide"),
        }
        replica = "S16_MLA_REPLICA_TOKENS"
        base = {k: v for k, v in os.environ.items() if k not in settings}
        base.pop(replica, None)
        plan = subprocess.run(start, env=base, capture_output=True, text=True, check=True, timeout=20).stdout
        self.assertEqual(plan.count("--prefill-chunk 4800 "), 16)
        self.assertNotIn(f"{replica}=", plan)
        distributed = _documented_defaults("wave10-pass-a.md")
        operations = _documented_defaults("running-spark16.md")
        self.assertEqual(distributed[replica], "32768")
        self.assertEqual(operations[replica], distributed[replica])
        for name, choices in settings.items():
            self.assertEqual(plan.count(f"{name}={choices[0]} "), 16)
            self.assertEqual(distributed.get(name), choices[0], name)
            if name in operations:
                self.assertEqual(operations[name], choices[0], name)
        settings.update({"S16_PROFILE": ("0", "1"), "S16_PROFILE_ALL_RANKS": ("0", "1")})
        for i, chunk in enumerate(("2368", "8192", "1"), 1):
            env = {name: choices[i % len(choices)] for name, choices in settings.items()}
            env[replica] = ("0", "00089", "32768")[i - 1]
            plan = subprocess.run(start + ["--prefill-chunk", chunk], env={**base, **env},
                                  capture_output=True, text=True, check=True, timeout=20).stdout
            self.assertEqual(plan.count(f"--prefill-chunk {chunk} "), 16)
            for name, value in env.items():
                self.assertEqual(plan.count(f"{name}={value} "), 16)
        for name, choices in settings.items():
            invalid = ("0", "08") if name == "S16_DSA_WAYS" else ()
            for bad in ("", choices[0] + "x", "999", *invalid):
                proc = subprocess.run(start, env={**base, name: bad}, capture_output=True, text=True, timeout=20)
                self.assertEqual(proc.returncode, 2, (name, bad))
                self.assertIn(name, proc.stderr)
        for bad in ("", "abc", "-1", "+1", " 1", "1x", "32769", "18446744073709551616"):
            proc = subprocess.run(start, env={**base, replica: bad}, capture_output=True, text=True, timeout=20)
            self.assertEqual(proc.returncode, 2, (replica, bad))
            self.assertIn(replica, proc.stderr)
        for args in ([], [""], ["0"], ["-1"], ["8193"], ["012"], ["48k"], ["1 2"]):
            proc = subprocess.run(start + ["--prefill-chunk", *args], env=base,
                                  capture_output=True, text=True, timeout=20)
            self.assertEqual(proc.returncode, 2, args)
            self.assertIn("--prefill-chunk", proc.stderr)

    def test_preflight_and_qualification_offline_selftests(self) -> None:
        pf = subprocess.run(
            [
                sys.executable,
                str(REPO_ROOT / "scripts" / "fleet_preflight.py"),
                "--config",
                str(REPO_ROOT / "scripts" / "cluster16.conf.example"),
                "--offline-selftest",
                "--json",
            ],
            cwd=REPO_ROOT,
            capture_output=True,
            text=True,
            timeout=20,
            check=True,
        )
        pf_json = json.loads(pf.stdout)
        self.assertTrue(pf_json["healthy_16_nodes_passed"])
        self.assertTrue(pf_json["all_faults_rejected_fail_closed"])
        self.assertGreaterEqual(pf_json["fault_injections_tested"], 10)

        qf = subprocess.run(
            [
                sys.executable,
                str(REPO_ROOT / "scripts" / "qualify_spark16.py"),
                "--offline-selftest",
            ],
            cwd=REPO_ROOT,
            capture_output=True,
            text=True,
            timeout=20,
            check=True,
        )
        self.assertIn("PASS", qf.stdout)

        # Verify bringup_sm121_kernels.sh --offline-selftest AND explicit --audit-ptxas-log
        # fail-closed rejection on CUDA 13 `used 1 barriers, 110000 bytes smem`, spills, and 0-entry logs
        bringup = REPO_ROOT / "scripts" / "bringup_sm121_kernels.sh"
        bu_st = subprocess.run(
            [str(bringup), "--offline-selftest"],
            cwd=REPO_ROOT,
            capture_output=True,
            text=True,
            timeout=20,
            check=True,
        )
        self.assertIn("PASS", bu_st.stdout)

        with tempfile.TemporaryDirectory() as tmpd:
            tdir = Path(tmpd)
            good_log = tdir / "good.log"
            good_log.write_text(
                "ptxas info : Compiling entry function 'k_ok' for 'sm_121a'\n"
                "    0 bytes stack frame, 0 bytes spill stores, 0 bytes spill loads\n"
                "ptxas info : Used 96 registers, used 2 barriers, 101376 bytes smem, 384 bytes cmem[0]\n",
                encoding="utf-8",
            )
            subprocess.run(
                [str(bringup), "--audit-ptxas-log", str(good_log)],
                cwd=REPO_ROOT,
                capture_output=True,
                text=True,
                timeout=10,
                check=True,
            )

            for bad_name, bad_body in (
                (
                    "barrier_smem_overflow.log",
                    "ptxas info : Compiling entry function 'k_bad_smem' for 'sm_121a'\n"
                    "    0 bytes stack frame, 0 bytes spill stores, 0 bytes spill loads\n"
                    "ptxas info : Used 72 registers, used 1 barriers, 110000 bytes smem, 384 bytes cmem[0]\n",
                ),
                (
                    "spill.log",
                    "ptxas info : Compiling entry function 'k_spill' for 'sm_121a'\n"
                    "    0 bytes stack frame, 4 bytes spill stores, 4 bytes spill loads\n"
                    "ptxas info : Used 128 registers, used 1 barriers, 32768 bytes smem\n",
                ),
                ("empty_cached.log", "nvcc: nothing compiled\n"),
            ):
                bad_log = tdir / bad_name
                bad_log.write_text(bad_body, encoding="utf-8")
                bad_res = subprocess.run(
                    [str(bringup), "--audit-ptxas-log", str(bad_log)],
                    cwd=REPO_ROOT,
                    capture_output=True,
                    text=True,
                    timeout=10,
                )
                self.assertNotEqual(
                    bad_res.returncode,
                    0,
                    f"expected fail-closed rejection on {bad_name}",
                )

    def test_documentation_completeness_links_and_mermaid(self) -> None:
        required_docs = [
            REPO_ROOT / "README.md",
            REPO_ROOT / "README.zh-CN.md",
            REPO_ROOT / "docs" / "roofline-and-targets.md",
            REPO_ROOT / "docs" / "proven-ops-lessons.md",
            REPO_ROOT / "docs" / "architecture.md",
            REPO_ROOT / "docs" / "kimi-k31-math.md",
            REPO_ROOT / "docs" / "k2k8-roce-collectives.md",
            REPO_ROOT / "docs" / "speculative-tree-dspark.md",
            REPO_ROOT / "docs" / "running-spark16.md",
            REPO_ROOT / "docs" / "wave10-pass-a.md",
            REPO_ROOT / "docs" / "wave10-pass-b.md",
            REPO_ROOT / "docs" / "parity-and-qualification.md",
        ]
        anchors_cache: Dict[Path, Set[str]] = {}
        for doc in required_docs:
            self.assertTrue(doc.is_file(), f"missing required documentation file: {doc}")
            txt = doc.read_text(encoding="utf-8")
            self.assertGreater(len(txt), 1500, f"doc unexpectedly short: {doc}")
            anchors_cache[doc.resolve()] = _collect_markdown_anchors(txt)

        link_pat = re.compile(r"(!?)\[[^\]]*\]\(([^)]+)\)")
        supported_mermaid = {
            "flowchart",
            "graph",
            "sequenceDiagram",
            "stateDiagram-v2",
            "stateDiagram",
            "classDiagram",
            "erDiagram",
            "xychart-beta",
        }

        for doc in required_docs:
            txt = doc.read_text(encoding="utf-8")
            in_fence = False
            in_mermaid = False
            mermaid_first_line_checked = False

            for line_no, line in enumerate(txt.splitlines(), start=1):
                stripped = line.strip()
                if stripped.startswith("```"):
                    if not in_fence:
                        in_fence = True
                        in_mermaid = stripped.startswith("```mermaid")
                        mermaid_first_line_checked = False
                    else:
                        in_fence = False
                        in_mermaid = False
                    continue

                if in_mermaid:
                    if not stripped or stripped.startswith("%%"):
                        continue
                    if not mermaid_first_line_checked:
                        first_tok = stripped.split()[0]
                        self.assertIn(
                            first_tok,
                            supported_mermaid,
                            f"{doc.name}:{line_no}: unsupported Mermaid diagram type {first_tok!r}",
                        )
                        mermaid_first_line_checked = True
                    # Check unquoted parentheses inside node_id[Unquoted (Parens)]
                    bad_unquoted = re.search(r"\b[A-Za-z0-9_]+\[(?!\")[^\"\]]*\([^\"\]]*\]", stripped)
                    self.assertIsNone(
                        bad_unquoted,
                        f"{doc.name}:{line_no}: unquoted parentheses in Mermaid label: {stripped}",
                    )
                    continue

                if in_fence:
                    continue

                for image, target in link_pat.findall(line):
                    target_raw = target.strip().split()[0]
                    if target_raw.startswith(("http://", "https://", "mailto:", "conversation://")):
                        continue
                    check_target = Path.is_file if image else Path.exists
                    if target_raw.startswith("file://"):
                        file_part = unquote(target_raw[len("file://") :]).split("#", 1)[0]
                        self.assertTrue(
                            check_target(Path(file_part)),
                            f"{doc.name}:{line_no}: broken file:// link {target_raw}",
                        )
                        continue

                    path_part, _, frag = target_raw.partition("#")
                    path_part = unquote(path_part)
                    target_path = (doc.parent / path_part).resolve() if path_part else doc.resolve()
                    self.assertTrue(
                        check_target(target_path),
                        f"{doc.name}:{line_no}: broken Markdown link {target_raw!r} -> {target_path}",
                    )
                    if frag and target_path.suffix.lower() == ".md":
                        target_anchors = anchors_cache.get(target_path)
                        if target_anchors is None:
                            target_anchors = _collect_markdown_anchors(
                                target_path.read_text(encoding="utf-8")
                            )
                            anchors_cache[target_path] = target_anchors
                        self.assertIn(
                            frag.lower(),
                            target_anchors,
                            f"{doc.name}:{line_no}: broken Markdown #anchor #{frag} in {target_path.name}",
                        )

            self.assertFalse(in_fence, f"unclosed fenced code block in {doc.name}")

    def test_baseline_ordering_not_measured_and_hygiene(self) -> None:
        # 1. Verify SGLang baseline ledger in simulator is strictly newest-first
        dates = [b.test_date for b in SGLANG_BASELINES_NEWEST_FIRST]
        self.assertEqual(dates, sorted(dates, reverse=True))
        self.assertEqual(SGLANG_BASELINES_NEWEST_FIRST[0].profile_id, "R6v5")
        self.assertEqual(SGLANG_BASELINES_NEWEST_FIRST[1].profile_id, "R6v4")
        self.assertEqual(SGLANG_BASELINES_NEWEST_FIRST[-1].profile_id, "PP=15")

        # 2. Verify README.md (English) + README.zh-CN.md (Chinese) & roofline-and-targets.md ordering
        readme_txt = (REPO_ROOT / "README.md").read_text(encoding="utf-8")
        readme_zh_txt = (REPO_ROOT / "README.zh-CN.md").read_text(encoding="utf-8")
        parity_txt = (REPO_ROOT / "docs" / "parity-and-qualification.md").read_text(encoding="utf-8")
        roofline_txt = (REPO_ROOT / "docs" / "roofline-and-targets.md").read_text(encoding="utf-8")
        self.assertIn(PREDICTION_METHOD_LABEL, parity_txt)
        self.assertIn("host-compiled & unit/E2E tested on ARM64", parity_txt)
        for txt in (readme_txt, readme_zh_txt, parity_txt, roofline_txt):
            self.assertIn("CUDA", txt)
            self.assertIn("13.0.88", txt)
            self.assertIn("sm_121a", txt)
            self.assertNotIn("cubin uncompiled", txt)
        self.assertIn("README.zh-CN.md", readme_txt)
        self.assertIn("README.md", readme_zh_txt)
        self.assertIn("SGLang", readme_txt)
        self.assertIn("SGLang", readme_zh_txt)
        self.assertIn("cache_salt", readme_txt)
        self.assertIn("cache_salt", readme_zh_txt)
        self.assertIn("Lossless `BF16` Dense + `MXFP4` Routed", roofline_txt)
        self.assertIn("2026-12-26 live measurements", roofline_txt)

        for txt in (readme_txt, readme_zh_txt, roofline_txt):
            self.assertIn("580.196.07", txt)
            self.assertIn("620.73.04", txt)
            self.assertIn("85018f0b8b8724ae033e283a58e4562b7b6e2584", txt)
            self.assertIn("50f5a10c9385fb9a225c534dda8f7a1f5ae87110", txt)
        self.assertIn("10,240", roofline_txt)
        self.assertIn("2.68 GB", roofline_txt)
        self.assertIn("300 ms/step", roofline_txt)
        self.assertIn("0.9990", parity_txt)
        self.assertIn("0.9995", parity_txt)
        self.assertIn("0.15", parity_txt)
        self.assertIn("99.0%", parity_txt)
        self.assertIn("synthetic data solely to validate the comparison harness", parity_txt)

        idx_26 = roofline_txt.index("| **2026-12-26** |")
        idx_25 = roofline_txt.index("| **2026-12-25** |")
        idx_24 = roofline_txt.index("| **2026-12-24** |")
        idx_17 = roofline_txt.index("| **2026-12-17** |")
        idx_06 = roofline_txt.index("| **2026-12-06** |")
        self.assertTrue(idx_26 < idx_25 < idx_24 < idx_17 < idx_06, "Roofline baselines must be newest-first")

        # 3. Hygiene scan across all repository text files (salted SHA-256 + S16_HYGIENE_DENYLIST, zero plaintext!)
        hygiene_salt = "s16-hygiene-8f3c91a4e7b2d056"
        banned_sha256 = frozenset({
            "3b8c23aa0d44d97b20ede4f99eb1cbde971749206db95c23fb03d26ac8269639",
            "a618f4d5aafa1a82339e624407a9a7fa4afe3ceccdbe4fc80d9a24270e89a584",
            "82934dac4e2a53d52c48106091463fd2e3a275c7b8b4dd7cde50227bb48ca3e5",
        })
        extra_deny = {
            t.strip().lower()
            for t in os.environ.get("S16_HYGIENE_DENYLIST", "").split(",")
            if t.strip()
        }
        word_re = re.compile(r"[A-Za-z0-9][A-Za-z0-9_-]{3,}")
        banned_host_pat = re.compile(r"\b[d]gx-[a-z0-9_-]+\b|\b[d]gx[0-9]+\b", re.IGNORECASE)
        private_path_pat = re.compile(
            r"(?:/(?:Users|home|root)/[\w.-]+|[A-Za-z]:\\Users\\[\w.-]+)", re.IGNORECASE
        )
        private_ip_pat = re.compile(
            r"\b(?:10\.\d{1,3}\.\d{1,3}\.\d{1,3}|"
            r"192\.168\.\d{1,3}\.\d{1,3}|"
            r"172\.(?:1[6-9]|2\d|3[01])\.\d{1,3}\.\d{1,3}|"
            r"100\.(?:6[4-9]|[7-9]\d|1[01]\d|12[0-7])\.\d{1,3}\.\d{1,3})\b"
        )
        secret_pat = re.compile(r"\b(?:hf_[A-Za-z0-9]{16,}|[s]k-[A-Za-z0-9]{20,}|ghp_[A-Za-z0-9]{20,})\b")
        deferred_marker_pat = re.compile(
            r"\b(?:" + "TO" + "DO" + r"|" + "FIX" + "ME" + r"|" + "XX" + "X" + r")\b"
        )
        latest_tag_pat = re.compile(r":[ \t]*" + "lat" + r"est\b")

        scan_paths: List[Path] = [REPO_ROOT / "README.md", REPO_ROOT / "mk" / "sim.mk"]
        scan_paths.extend(sorted((REPO_ROOT / "sim").rglob("*.py")))
        scan_paths.extend(sorted((REPO_ROOT / "scripts").iterdir()))
        scan_paths.extend(sorted((REPO_ROOT / "docs").glob("*.md")))
        for directory in ("include", "src", "kernels", "front", "tests"):
            scan_paths.extend(sorted(p for p in (REPO_ROOT / directory).rglob("*")
                                     if "__pycache__" not in p.parts and p.suffix != ".pyc"))

        token_ok_cache: set[str] = set()
        for p in scan_paths:
            if not p.is_file():
                continue
            content = p.read_text(encoding="utf-8")
            self.assertIsNone(banned_host_pat.search(content), f"forbidden physical hostname in {p}")
            self.assertIsNone(private_ip_pat.search(content), f"private/CGNAT IP found in {p}")
            self.assertIsNone(private_path_pat.search(content), f"private filesystem path found in {p}")
            self.assertIsNone(secret_pat.search(content), f"secret token pattern found in {p}")
            self.assertIsNone(deferred_marker_pat.search(content), f"unfinished marker found in {p}")
            self.assertIsNone(latest_tag_pat.search(content), f"mutable container tag found in {p}")
            for wm in word_re.finditer(content):
                cand = wm.group(0).lower()
                if cand in token_ok_cache:
                    continue
                self.assertNotIn(cand, extra_deny, f"env-denylisted identifier in {p}")
                h = hashlib.sha256(f"{hygiene_salt}:{cand}".encode("utf-8")).hexdigest()
                self.assertNotIn(h, banned_sha256, f"hashed-denylisted hostname in {p}")
                token_ok_cache.add(cand)

        # 4. Verify scripts install ZERO persistent daemons, systemd timers, swap mutators, or drop_caches loops
        for sp in sorted((REPO_ROOT / "scripts").iterdir()):
            if not sp.is_file():
                continue
            stxt = sp.read_text(encoding="utf-8")
            self.assertNotIn("systemctl enable", stxt)
            self.assertNotIn("drop_caches", stxt)
            self.assertNotIn("swapon", stxt)
            self.assertNotIn("swapoff", stxt)


if __name__ == "__main__":
    unittest.main()
