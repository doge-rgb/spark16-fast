"""
spark16-fast Silicon-Calibrated 16-Spark Performance, Memory & Thermal Simulator.

Pure Python 3 standard-library analytical and discrete-time simulator calibrated
against measured NVIDIA GB10 (sm_121a) microbenchmarks, ConnectX-7 4-HCA RoCEv2
K_2 □ K_8 fabric latencies, and chronological SGLang Spark16 baselines.

Live 16-Spark cluster benchmarks for spark16-fast are strictly marked:
    not measured (cluster powered off for cooling)
"""

from .hardware import (
    BENCHMARK_STATUS_SPARK16_FAST,
    DSPARK_PROVENANCE,
    GB10_NODE,
    K2K8_FABRIC,
    KIMI_K31_MODEL,
    RANK_TABLE,
    SGLANG_BASELINES_NEWEST_FIRST,
    SGLANG_CONTAINER_DIGEST,
    TARGET_PROVENANCE,
    Gb10NodeSpec,
    HcaEndpointSpec,
    K2K8FabricSpec,
    KimiK31ModelSpec,
    NodeRankSpec,
    SglangBaselineEntry,
    compute_topo_fnv1a64,
    parse_cluster_conf_text,
    validate_k2k8_topology,
)
from .collectives import (
    CollectiveEstimate,
    DualRailSplit,
    MoeWireComparison,
    compare_moe_ep_wire,
    k8_xor_conflict_free_schedule,
    plan_one_to_one_striping,
    predict_ar16,
    predict_owner_cache_roundtrip,
    predict_pair_ag16,
    predict_pair_local,
    predict_rs16,
)
from .uma_budget import (
    UmaBudgetConfig,
    UmaBudgetReport,
    compare_delta_log_vs_naive_sweep,
    compute_uma_budget,
)
from .roofline import (
    AcceptanceSensitivityRow,
    DecodePrediction,
    PrefillPrediction,
    WarmTtftPrediction,
    acceptance_sensitivity_table,
    expected_tree_acceptance,
    predict_cold_prefill,
    predict_decode_step,
    predict_warm_ttft,
    sweep_decode_concurrency,
    sweep_tree_widths,
)
from .thermal import (
    ThermalPaceDecision,
    ThermalSimConfig,
    ThermalSimPoint,
    ThermalSimResult,
    compute_thermal_pace_state,
    simulate_prefill_thermal_rc,
)

__all__ = [
    "BENCHMARK_STATUS_SPARK16_FAST",
    "TARGET_PROVENANCE",
    "DSPARK_PROVENANCE",
    "SGLANG_CONTAINER_DIGEST",
    "GB10_NODE",
    "K2K8_FABRIC",
    "KIMI_K31_MODEL",
    "RANK_TABLE",
    "SGLANG_BASELINES_NEWEST_FIRST",
    "Gb10NodeSpec",
    "HcaEndpointSpec",
    "NodeRankSpec",
    "K2K8FabricSpec",
    "KimiK31ModelSpec",
    "SglangBaselineEntry",
    "compute_topo_fnv1a64",
    "parse_cluster_conf_text",
    "validate_k2k8_topology",
    "DualRailSplit",
    "CollectiveEstimate",
    "MoeWireComparison",
    "plan_one_to_one_striping",
    "k8_xor_conflict_free_schedule",
    "predict_pair_local",
    "predict_pair_ag16",
    "predict_rs16",
    "predict_ar16",
    "predict_owner_cache_roundtrip",
    "compare_moe_ep_wire",
    "UmaBudgetConfig",
    "UmaBudgetReport",
    "compute_uma_budget",
    "compare_delta_log_vs_naive_sweep",
    "DecodePrediction",
    "PrefillPrediction",
    "WarmTtftPrediction",
    "AcceptanceSensitivityRow",
    "expected_tree_acceptance",
    "predict_decode_step",
    "sweep_decode_concurrency",
    "sweep_tree_widths",
    "acceptance_sensitivity_table",
    "predict_cold_prefill",
    "predict_warm_ttft",
    "ThermalPaceDecision",
    "ThermalSimConfig",
    "ThermalSimPoint",
    "ThermalSimResult",
    "compute_thermal_pace_state",
    "simulate_prefill_thermal_rc",
]
