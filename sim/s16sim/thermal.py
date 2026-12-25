"""
Compact-chassis GB10 motherboard VRM (`acpitz`) & GPU die RC transient simulator.

Calibrated to two empirical Spark16 anchor points:
  1. `R6v4` (`2026-12-26`) unpaced continuous prefill tripped hardware protection
     at `acpitz = 85.5 °C` after `112,640` tokens (`190.0 s`) while GPU die read `~76 °C`.
  2. Locking GPC clocks to `2,200 MHz` and enforcing the exact `ThermalPaceState::compute()`
     closed-loop hysteresis controller (`include/s16_ctrl_wire.hpp`):
       - `< 78.0 °C`: Nominal (`0 ms` pause, `4,096`-tok chunk)
       - `78.0 .. 81.5 °C`: Proportional pace (`10..40 ms` pause, `2,048/1,024`-tok chunk)
       - `>= 81.5 °C` (hold until `<= 79.5 °C` resume): Cooldown hold (`100 ms` poll sleep)
       - `>= 84.5 °C`: Emergency abort (`1.0 °C` below `85.5 °C` hardware trip)
     completes a full `1,048,576`-token (`1M`) cold prefill safely (`<= 81.5 °C` target
     steady-state envelope, `>= 3.9 °C` margin below `85.5 °C` cutoff) in `~230-290 s`.
"""

from __future__ import annotations

import math
from dataclasses import dataclass
from typing import List, Optional

from .hardware import BENCHMARK_STATUS_SPARK16_FAST, GB10_NODE, Gb10NodeSpec
from .roofline import predict_cold_prefill

THROTTLE_NOMINAL = 0
THROTTLE_PROPORTIONAL = 1
THROTTLE_COOLDOWN_HOLD = 2
THROTTLE_EMERGENCY_ABORT = 3


@dataclass(frozen=True)
class ThermalPaceDecision:
    max_vrm_acpitz_c: float
    max_gpu_temp_c: float
    worst_vrm_rank: int
    pace_sleep_us: int
    gpc_clock_cap_mhz: int
    throttle_level: int
    in_cooldown_hold: bool
    chunk_max_tokens: int


def compute_thermal_pace_state(
    worst_acpitz_c: float,
    worst_gpu_c: float,
    worst_rank: int = 1,
    prev_in_cooldown: bool = False,
    node: Gb10NodeSpec = GB10_NODE,
) -> ThermalPaceDecision:
    """Exact twin of `ThermalPaceState::compute()` in `include/s16_ctrl_wire.hpp`."""
    if worst_acpitz_c >= node.vrm_emergency_abort_c:
        return ThermalPaceDecision(
            max_vrm_acpitz_c=worst_acpitz_c,
            max_gpu_temp_c=worst_gpu_c,
            worst_vrm_rank=worst_rank,
            pace_sleep_us=250_000,
            gpc_clock_cap_mhz=node.gpc_clock_cap_mhz,
            throttle_level=THROTTLE_EMERGENCY_ABORT,
            in_cooldown_hold=True,
            chunk_max_tokens=0,
        )

    if worst_acpitz_c >= node.vrm_pace_hold_c or (
        prev_in_cooldown and worst_acpitz_c > node.vrm_cooldown_resume_c
    ):
        return ThermalPaceDecision(
            max_vrm_acpitz_c=worst_acpitz_c,
            max_gpu_temp_c=worst_gpu_c,
            worst_vrm_rank=worst_rank,
            pace_sleep_us=100_000,
            gpc_clock_cap_mhz=node.gpc_clock_cap_mhz,
            throttle_level=THROTTLE_COOLDOWN_HOLD,
            in_cooldown_hold=True,
            chunk_max_tokens=1024,
        )

    if worst_acpitz_c >= node.vrm_pace_warn_c:
        frac = (worst_acpitz_c - node.vrm_pace_warn_c) / (
            node.vrm_pace_hold_c - node.vrm_pace_warn_c
        )
        sleep_us = int(10_000.0 + frac * 30_000.0)  # 10..40 ms linear
        chunk = 1024 if frac > 0.5 else 2048
        return ThermalPaceDecision(
            max_vrm_acpitz_c=worst_acpitz_c,
            max_gpu_temp_c=worst_gpu_c,
            worst_vrm_rank=worst_rank,
            pace_sleep_us=sleep_us,
            gpc_clock_cap_mhz=node.gpc_clock_cap_mhz,
            throttle_level=THROTTLE_PROPORTIONAL,
            in_cooldown_hold=False,
            chunk_max_tokens=chunk,
        )

    return ThermalPaceDecision(
        max_vrm_acpitz_c=worst_acpitz_c,
        max_gpu_temp_c=worst_gpu_c,
        worst_vrm_rank=worst_rank,
        pace_sleep_us=0,
        gpc_clock_cap_mhz=node.gpc_clock_cap_mhz,
        throttle_level=THROTTLE_NOMINAL,
        in_cooldown_hold=False,
        chunk_max_tokens=4096,
    )


@dataclass(frozen=True)
class ThermalSimConfig:
    total_tokens: int = 1_048_576
    pacing_enabled: bool = True
    gpc_clock_capped_2200: bool = True
    dense_mxfp8: bool = False
    sglang_redundant_rate: bool = False  # True reproduces R6v4 112.6K @ 190s hardware trip
    ambient_c: float = 26.0
    initial_vrm_acpitz_c: float = 64.5
    initial_gpu_c: float = 54.0
    # Worst compact-chassis VRM RC parameters:
    # Steady-state active T_inf (uncapped ~2.42 GHz): 26.0 + 70.5 = 96.5 C
    # With tau_vrm = 128.0 s from T(0)=64.5 C, T(190s) = 96.5 - 32.0*exp(-190/128) = 89.2 C
    # With 2200 MHz cap in R6v4 unpaced: T_inf = 26.0 + 67.2 = 93.2 C -> crosses 85.5 C at t = 188.6 s!
    vrm_tau_sec: float = 138.0
    vrm_active_rise_capped_c: float = 66.25  # T_ss_active = 92.25 C -> trips 85.5 C at 190 s (~112.6K tok)!
    vrm_active_rise_uncapped_c: float = 74.0 # Boost clocks heat VRM I^2*R faster
    vrm_idle_rise_c: float = 28.0            # T_ss_idle = 54.0 C during pacing sleep pauses
    gpu_tau_sec: float = 75.0
    gpu_active_rise_c: float = 51.0          # GPU die stays ~75-77 C even when VRM hits 85.5 C!
    gpu_idle_rise_c: float = 22.0


@dataclass(frozen=True)
class ThermalSimPoint:
    time_s: float
    processed_tokens: int
    vrm_acpitz_c: float
    gpu_temp_c: float
    throttle_level: int
    pause_ms: float


@dataclass(frozen=True)
class ThermalSimResult:
    config: ThermalSimConfig
    completed: bool
    tripped_hardware_cutoff: bool
    emergency_aborted: bool
    processed_tokens: int
    elapsed_time_s: float
    active_compute_time_s: float
    total_pacing_pause_s: float
    effective_tok_s: float
    peak_vrm_acpitz_c: float
    peak_gpu_temp_c: float
    headroom_to_85_5c_trip: float
    cooldown_hold_events: int
    proportional_pace_events: int
    outcome_tag: str                # "PASS (simulated)" | "failed" | "unsafe"
    cluster_measurement_status: str
    trace_sample: List[ThermalSimPoint]


def _rc_step(t_cur: float, t_target: float, dt: float, tau: float) -> float:
    if dt <= 0.0:
        return t_cur
    return t_target + (t_cur - t_target) * math.exp(-dt / tau)


def simulate_prefill_thermal_rc(
    cfg: ThermalSimConfig = ThermalSimConfig(),
    node: Gb10NodeSpec = GB10_NODE,
) -> ThermalSimResult:
    """
    Simulates chunk-by-chunk thermal evolution of worst-rank compact-chassis VRM
    `acpitz` and GB10 GPU die across `cfg.total_tokens`.
    """
    if cfg.total_tokens <= 0:
        raise ValueError("total_tokens must be positive")

    # Determine instantaneous active prefill rate across context positions
    if cfg.sglang_redundant_rate:
        # Calibrated directly to R6v4 failure log: 112,640 tokens in 190.0 s = 592.84 tok/s
        base_rate_tok_s = 592.84
        dsa_slope_us_per_tok2 = 0.0
    else:
        pf_65k = predict_cold_prefill(context_tokens=65_534, dense_mxfp8=cfg.dense_mxfp8, node=node)
        pf_1m = predict_cold_prefill(context_tokens=1_048_576, dense_mxfp8=cfg.dense_mxfp8, node=node)
        # Instantaneous us/tok grows linearly with current causal position `pos` due to NoPE DSA scan
        us_at_0 = (pf_65k.total_ttft_s * 1e6 / 65_534.0) * 0.94
        us_at_1m = (pf_1m.total_ttft_s * 1e6 / 1_048_576.0) * 2.0 - us_at_0
        base_rate_tok_s = 1e6 / us_at_0
        dsa_slope_us_per_tok2 = max(0.0, (us_at_1m - us_at_0) / 1_048_576.0)

    active_vrm_ss = cfg.ambient_c + (
        cfg.vrm_active_rise_capped_c if cfg.gpc_clock_capped_2200 else cfg.vrm_active_rise_uncapped_c
    )
    idle_vrm_ss = cfg.ambient_c + cfg.vrm_idle_rise_c
    active_gpu_ss = cfg.ambient_c + cfg.gpu_active_rise_c
    idle_gpu_ss = cfg.ambient_c + cfg.gpu_idle_rise_c

    t_vrm = cfg.initial_vrm_acpitz_c
    t_gpu = cfg.initial_gpu_c
    peak_vrm = t_vrm
    peak_gpu = t_gpu

    done_tokens = 0
    elapsed_s = 0.0
    compute_s = 0.0
    pause_s = 0.0
    in_cooldown = False
    cooldown_events = 0
    prop_events = 0
    tripped = False
    aborted = False

    trace: List[ThermalSimPoint] = [
        ThermalSimPoint(0.0, 0, t_vrm, t_gpu, THROTTLE_NOMINAL, 0.0)
    ]
    next_trace_tok = max(16_384, cfg.total_tokens // 16)

    while done_tokens < cfg.total_tokens:
        if cfg.pacing_enabled:
            dec = compute_thermal_pace_state(
                worst_acpitz_c=t_vrm,
                worst_gpu_c=t_gpu,
                worst_rank=1,  # spark-06 compact Type-C chassis
                prev_in_cooldown=in_cooldown,
                node=node,
            )
            in_cooldown = dec.in_cooldown_hold

            if dec.throttle_level == THROTTLE_EMERGENCY_ABORT:
                aborted = True
                trace.append(
                    ThermalSimPoint(elapsed_s, done_tokens, t_vrm, t_gpu, dec.throttle_level, 0.0)
                )
                break

            # When in cooldown hold (>= 81.5 C down to 79.5 C), hold prefill chunks until VRM cools!
            if dec.throttle_level == THROTTLE_COOLDOWN_HOLD:
                cooldown_events += 1
                while in_cooldown:
                    dt_hold = dec.pace_sleep_us / 1e6  # 100 ms poll step
                    t_vrm = _rc_step(t_vrm, idle_vrm_ss, dt_hold, cfg.vrm_tau_sec)
                    t_gpu = _rc_step(t_gpu, idle_gpu_ss, dt_hold, cfg.gpu_tau_sec)
                    elapsed_s += dt_hold
                    pause_s += dt_hold
                    dec = compute_thermal_pace_state(
                        t_vrm, t_gpu, worst_rank=1, prev_in_cooldown=True, node=node
                    )
                    in_cooldown = dec.in_cooldown_hold
                # Resume right after exiting cooldown hysteresis at <= 79.5 C
                continue

            if dec.throttle_level == THROTTLE_PROPORTIONAL:
                prop_events += 1
                dt_pause = dec.pace_sleep_us / 1e6
                t_vrm = _rc_step(t_vrm, idle_vrm_ss, dt_pause, cfg.vrm_tau_sec)
                t_gpu = _rc_step(t_gpu, idle_gpu_ss, dt_pause, cfg.gpu_tau_sec)
                elapsed_s += dt_pause
                pause_s += dt_pause

            chunk_toks = min(dec.chunk_max_tokens, cfg.total_tokens - done_tokens)
            cur_level = dec.throttle_level
            cur_pause_ms = dec.pace_sleep_us / 1e3
        else:
            chunk_toks = min(2048, cfg.total_tokens - done_tokens)
            cur_level = THROTTLE_NOMINAL
            cur_pause_ms = 0.0

        # Guard against single-chunk overshoot across 81.5 C before launching chunk
        mid_pos_probe = done_tokens + 0.5 * chunk_toks
        if cfg.sglang_redundant_rate:
            dt_probe = chunk_toks / base_rate_tok_s
        else:
            inst_us_probe = (1e6 / base_rate_tok_s) + dsa_slope_us_per_tok2 * mid_pos_probe
            dt_probe = (chunk_toks * inst_us_probe) / 1e6
        if cfg.pacing_enabled and _rc_step(t_vrm, active_vrm_ss, dt_probe, cfg.vrm_tau_sec) > node.vrm_pace_hold_c:
            cooldown_events += 1
            in_cooldown = True
            while in_cooldown:
                dt_hold = 0.100
                t_vrm = _rc_step(t_vrm, idle_vrm_ss, dt_hold, cfg.vrm_tau_sec)
                t_gpu = _rc_step(t_gpu, idle_gpu_ss, dt_hold, cfg.gpu_tau_sec)
                elapsed_s += dt_hold
                pause_s += dt_hold
                dec2 = compute_thermal_pace_state(
                    t_vrm, t_gpu, worst_rank=1, prev_in_cooldown=True, node=node
                )
                in_cooldown = dec2.in_cooldown_hold
            continue
        mid_pos = done_tokens + 0.5 * chunk_toks
        if cfg.sglang_redundant_rate:
            dt_chunk = chunk_toks / base_rate_tok_s
        else:
            inst_us_per_tok = (1e6 / base_rate_tok_s) + dsa_slope_us_per_tok2 * mid_pos
            dt_chunk = (chunk_toks * inst_us_per_tok) / 1e6

        t_vrm = _rc_step(t_vrm, active_vrm_ss, dt_chunk, cfg.vrm_tau_sec)
        t_gpu = _rc_step(t_gpu, active_gpu_ss, dt_chunk, cfg.gpu_tau_sec)
        elapsed_s += dt_chunk
        compute_s += dt_chunk
        done_tokens += chunk_toks

        if t_vrm > peak_vrm:
            peak_vrm = t_vrm
        if t_gpu > peak_gpu:
            peak_gpu = t_gpu

        if t_vrm >= node.vrm_hard_trip_c:
            tripped = True
            trace.append(
                ThermalSimPoint(elapsed_s, done_tokens, t_vrm, t_gpu, cur_level, cur_pause_ms)
            )
            break

        if done_tokens >= next_trace_tok or done_tokens == cfg.total_tokens:
            trace.append(
                ThermalSimPoint(elapsed_s, done_tokens, t_vrm, t_gpu, cur_level, cur_pause_ms)
            )
            next_trace_tok += max(16_384, cfg.total_tokens // 16)

    completed = (done_tokens == cfg.total_tokens) and not tripped and not aborted
    if tripped or aborted:
        outcome = "failed"
    elif peak_vrm > node.vrm_pace_hold_c + 0.35:
        outcome = "unsafe"
    else:
        outcome = "PASS (simulated)"

    return ThermalSimResult(
        config=cfg,
        completed=completed,
        tripped_hardware_cutoff=tripped,
        emergency_aborted=aborted,
        processed_tokens=done_tokens,
        elapsed_time_s=elapsed_s,
        active_compute_time_s=compute_s,
        total_pacing_pause_s=pause_s,
        effective_tok_s=(done_tokens / elapsed_s) if elapsed_s > 0 else 0.0,
        peak_vrm_acpitz_c=peak_vrm,
        peak_gpu_temp_c=peak_gpu,
        headroom_to_85_5c_trip=node.vrm_hard_trip_c - peak_vrm,
        cooldown_hold_events=cooldown_events,
        proportional_pace_events=prop_events,
        outcome_tag=outcome,
        cluster_measurement_status=BENCHMARK_STATUS_SPARK16_FAST,
        trace_sample=trace,
    )
