#!/usr/bin/env python3
"""
One-shot fail-closed 16-Spark pre-launch hardware & fabric audit (`fleet_preflight.py`).

Enforces every guardrail from `docs/proven-ops-lessons.md` and `include/s16_*.{h,hpp}`
with ZERO persistent daemons, timers, cache-drop loops, swap mutators, or route reconcilers:
  1. Linux kernel `7.0.0-1027` (or explicit `kho=off` in `/proc/cmdline`, `MemTotal >= 121.0 GiB`).
  2. Clean pre-launch `MemAvailable >= 110.0 GiB` (preserving `>= 4.5-8.0 GiB` safety floor).
  3. `/proc/sys/vm/watermark_boost_factor == 0` (prevents spurious UMA `kswapd` stalls).
  4. All 4 ConnectX-7 RoCEv2 HCAs per node (`64/64` cluster-wide, resolving non-uniform
     `P1=Switch, P0=Direct` on `spark-06, 08, 09, 10`):
       - `state == "4: ACTIVE"` (`IBV_PORT_ACTIVE`)
       - Ethernet `speed == 200000` (`200000Mb/s`), `duplex == "full"`, `carrier == 1`
         (fails closed on 7-lane asymmetric bridge degradation!)
       - `gid_attrs/types/3 == "RoCE v2"` and IPv4-mapped GID matching `cluster16.conf`
       - Ethernet `mtu == 1500` matching `IBV_MTU_1024` (or `9000` if `ibv_path_mtu == 4096`)
  5. GB10 GPC clock locked to `2,200 MHz` (`S16_GB10_GPC_CLOCK_CAP_MHZ`).
  6. Motherboard VRM sensor `acpitz < 80.0 C` pre-launch (`81.5 C` hold, `85.5 C` cutoff).
  7. Root filesystem `/` free space `>= 16.0 GiB` (`spark-00` `24.4 GiB` root disk guard).

Supports `--offline-selftest` for deterministic macOS/CI verification without remote SSH.
"""

from __future__ import annotations

import argparse
import concurrent.futures
import copy
import json
import os
import subprocess
import sys
from dataclasses import dataclass, field
from pathlib import Path
from typing import Dict, List, Optional, Tuple

REPO_ROOT = Path(__file__).resolve().parents[1]
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

from sim.s16sim.hardware import (  # noqa: E402
    GB10_NODE,
    RANK_TABLE,
    NodeRankSpec,
    compute_topo_fnv1a64,
    parse_cluster_conf_text,
)

GIB_BYTES = 1 << 30


@dataclass
class HcaTelemetry:
    hca_name: str
    netdev_name: str
    ib_state: str          # e.g. "4: ACTIVE"
    speed_mbps: int        # 200000
    duplex: str            # "full"
    carrier: int           # 1
    eth_mtu: int           # 1500
    gid3_type: str         # "RoCE v2"
    gid3_ipv4: str         # e.g. "198.18.11.18"
    ipv4_cidr: str         # e.g. "198.18.11.18/24"


@dataclass
class NodeTelemetry:
    rank: int
    logical_name: str
    kernel_release: str
    cmdline: str
    mem_total_bytes: int
    mem_available_bytes: int
    watermark_boost_factor: int
    gpc_clock_max_mhz: int
    vrm_acpitz_c: float
    gpu_temp_c: float
    root_free_bytes: int
    hcas: Dict[str, HcaTelemetry] = field(default_factory=dict)


@dataclass
class NodeAuditVerdict:
    rank: int
    logical_name: str
    passed: bool
    errors: List[str]
    warnings: List[str]


def audit_single_node(
    spec: NodeRankSpec,
    tel: NodeTelemetry,
    expected_eth_mtu: int = 1500,
    expected_ibv_mtu: int = 1024,
    expected_gid_index: int = 3,
    expected_gpc_mhz: int = 2200,
    min_mem_avail_gib: float = 110.0,
    max_prelaunch_acpitz_c: float = 80.0,
    min_root_free_gib: float = 16.0,
) -> NodeAuditVerdict:
    """Evaluates all fail-closed preflight invariants for one Spark node."""
    errs: List[str] = []
    warns: List[str] = []

    # 1. Kernel KHO check (7.0.0-1027-nvidia disables KHO; older kernels require kho=off)
    has_1027_or_newer = "7.0.0-1027" in tel.kernel_release or "7.0.0-1028" in tel.kernel_release
    has_kho_off = "kho=off" in tel.cmdline.split()
    if not (has_1027_or_newer or has_kho_off):
        errs.append(
            f"kernel {tel.kernel_release!r} missing 7.0.0-1027+ KHO fix and 'kho=off' absent from cmdline"
        )
    if tel.mem_total_bytes < int(121.0 * GIB_BYTES):
        errs.append(
            f"MemTotal {tel.mem_total_bytes / GIB_BYTES:.2f} GiB < 121.0 GiB (suspected KHO carveout leak)"
        )

    # 2. UMA MemAvailable check
    avail_gib = tel.mem_available_bytes / GIB_BYTES
    if avail_gib < min_mem_avail_gib:
        errs.append(
            f"MemAvailable {avail_gib:.2f} GiB < {min_mem_avail_gib:.2f} GiB required pre-launch envelope"
        )

    # 3. vm.watermark_boost_factor == 0
    if tel.watermark_boost_factor != 0:
        errs.append(
            f"vm.watermark_boost_factor={tel.watermark_boost_factor} (must be 0 on GB10 UMA)"
        )

    # 4. MTU consistency check
    if expected_ibv_mtu == 1024 and expected_eth_mtu < 1500:
        errs.append(f"eth_mtu {expected_eth_mtu} too small for IBV_MTU_1024")
    if expected_ibv_mtu == 4096 and expected_eth_mtu < 9000:
        errs.append(
            f"IBV_MTU_4096 configured but expected_eth_mtu={expected_eth_mtu} (< 9000 drops packets > 1500B)"
        )

    # 5. All 4 role-bound ConnectX-7 HCAs (sw_r0, sw_r1, dr_r0, dr_r1)
    if expected_gid_index != 3:
        warns.append(f"non-default gid_index={expected_gid_index} (production standard is 3)")

    for hca_spec in spec.hcas:
        ht = tel.hcas.get(hca_spec.hca_name)
        if ht is None:
            errs.append(f"missing HCA {hca_spec.hca_name} ({hca_spec.role} / {hca_spec.netdev_name})")
            continue
        if ht.netdev_name != hca_spec.netdev_name:
            errs.append(
                f"{hca_spec.hca_name}: netdev mismatch {ht.netdev_name!r} != {hca_spec.netdev_name!r}"
            )
        if "ACTIVE" not in ht.ib_state.upper():
            errs.append(f"{hca_spec.hca_name} ({hca_spec.role}): IB port not ACTIVE ({ht.ib_state!r})")
        if ht.carrier != 1 or ht.speed_mbps != 200_000 or ht.duplex.lower() != "full":
            errs.append(
                f"{hca_spec.hca_name} ({hca_spec.role}): link {ht.speed_mbps}Mb/s {ht.duplex} "
                f"carrier={ht.carrier} (mandatory 200000Mb/s full; 7-lane fallback banned)"
            )
        if ht.gid3_type.strip() != "RoCE v2":
            errs.append(
                f"{hca_spec.hca_name} ({hca_spec.role}): gid_attrs/types/3 is {ht.gid3_type!r} != 'RoCE v2'"
            )
        expected_ip = hca_spec.ipv4_cidr.split("/")[0]
        if ht.ipv4_cidr != hca_spec.ipv4_cidr or ht.gid3_ipv4 != expected_ip:
            errs.append(
                f"{hca_spec.hca_name} ({hca_spec.role}): IP/GID mismatch {ht.ipv4_cidr!r} "
                f"(gid={ht.gid3_ipv4!r}) != expected {hca_spec.ipv4_cidr!r} "
                f"(check non-uniform P0/P1 port mapping on {spec.logical_name})"
            )
        if ht.eth_mtu != expected_eth_mtu:
            errs.append(
                f"{hca_spec.hca_name} ({ht.netdev_name}): MTU {ht.eth_mtu} != {expected_eth_mtu}"
            )
        if expected_ibv_mtu == 4096 and ht.eth_mtu < 9000:
            errs.append(
                f"{hca_spec.hca_name}: IBV_MTU_4096 requires netdev MTU >= 9000, found {ht.eth_mtu}"
            )

    # 6. 2,200 MHz GPC clock cap
    if tel.gpc_clock_max_mhz != expected_gpc_mhz:
        errs.append(
            f"GPC max clock {tel.gpc_clock_max_mhz} MHz != mandatory {expected_gpc_mhz} MHz cap "
            f"(run: nvidia-smi -lgc {expected_gpc_mhz},{expected_gpc_mhz})"
        )

    # 7. VRM acpitz pre-launch thermal ceiling (< 80.0 C)
    if tel.vrm_acpitz_c >= max_prelaunch_acpitz_c:
        errs.append(
            f"VRM acpitz {tel.vrm_acpitz_c:.1f} C >= {max_prelaunch_acpitz_c:.1f} C pre-launch limit "
            f"(81.5 C hold / 85.5 C hardware cutoff)"
        )

    # 8. Root filesystem free space guard (spark-00 ~24.4 GiB root disk margin -> >= 16 GiB guard)
    root_free_gib = tel.root_free_bytes / GIB_BYTES
    if root_free_gib < min_root_free_gib:
        errs.append(
            f"root '/' free disk {root_free_gib:.2f} GiB < {min_root_free_gib:.2f} GiB safety guard"
        )

    return NodeAuditVerdict(
        rank=spec.rank,
        logical_name=spec.logical_name,
        passed=(len(errs) == 0),
        errors=errs,
        warnings=warns,
    )


def _synthesize_healthy_fleet(ranks: Tuple[NodeRankSpec, ...] = RANK_TABLE) -> List[NodeTelemetry]:
    """Generates a realistic healthy 16-node GB10 telemetry snapshot matching live receipts."""
    fleet: List[NodeTelemetry] = []
    for spec in ranks:
        # spark-00 has ~24.4 GiB free on '/'; spark-01..15 have 286..3011 GiB free
        root_free_gib = 24.4 if spec.logical_name == "spark-00" else 640.0
        mem_avail_gib = 117.89 if spec.logical_node_idx in (1, 2, 3) else 118.15
        hcas: Dict[str, HcaTelemetry] = {}
        for h in spec.hcas:
            ip = h.ipv4_cidr.split("/")[0]
            hcas[h.hca_name] = HcaTelemetry(
                hca_name=h.hca_name,
                netdev_name=h.netdev_name,
                ib_state="4: ACTIVE",
                speed_mbps=200_000,
                duplex="full",
                carrier=1,
                eth_mtu=1500,
                gid3_type="RoCE v2",
                gid3_ipv4=ip,
                ipv4_cidr=h.ipv4_cidr,
            )
        fleet.append(
            NodeTelemetry(
                rank=spec.rank,
                logical_name=spec.logical_name,
                kernel_release="7.0.0-1027-nvidia",
                cmdline="BOOT_IMAGE=/vmlinuz-7.0.0-1027-nvidia ro quiet",
                mem_total_bytes=int(121.63 * GIB_BYTES),
                mem_available_bytes=int(mem_avail_gib * GIB_BYTES),
                watermark_boost_factor=0,
                gpc_clock_max_mhz=2200,
                vrm_acpitz_c=61.5 + (spec.rank % 5) * 1.1,
                gpu_temp_c=49.0 + (spec.rank % 4) * 1.0,
                root_free_bytes=int(root_free_gib * GIB_BYTES),
                hcas=hcas,
            )
        )
    return fleet


def run_offline_selftest(conf_path: Path) -> Tuple[bool, Dict[str, object]]:
    """
    Deterministic macOS/CI self-test exercising config parsing, topology FNV-1a64,
    healthy 16-node pass, and 10 distinct fail-closed fault injections.
    """
    kv, ranks = parse_cluster_conf_text(conf_path.read_text(encoding="utf-8"))
    eth_mtu = int(kv.get("eth_mtu", "1500"))
    ibv_mtu = int(kv.get("ibv_path_mtu", "1024"))
    gid_idx = int(kv.get("gid_index", "3"))
    gpc_mhz = int(kv.get("gpc_clock_mhz", "2200"))

    healthy = _synthesize_healthy_fleet(ranks)
    verdicts = [
        audit_single_node(ranks[i], healthy[i], eth_mtu, ibv_mtu, gid_idx, gpc_mhz)
        for i in range(16)
    ]
    if not all(v.passed for v in verdicts):
        return False, {"stage": "healthy_baseline", "verdicts": [v.__dict__ for v in verdicts]}

    # 10 fail-closed negative fault injection tests
    fault_cases = []

    def check_fault(name: str, rank_idx: int, mutator) -> None:
        sample = copy.deepcopy(healthy[rank_idx])
        mutator(sample)
        res = audit_single_node(ranks[rank_idx], sample, eth_mtu, ibv_mtu, gid_idx, gpc_mhz)
        fault_cases.append({"fault": name, "rejected": (not res.passed), "errors": res.errors})

    check_fault(
        "kho_kernel_1019_leak",
        0,
        lambda t: (
            setattr(t, "kernel_release", "7.0.0-1019-nvidia"),
            setattr(t, "mem_total_bytes", int(113.5 * GIB_BYTES)),
        ),
    )
    check_fault("low_mem_available_104gib", 2, lambda t: setattr(t, "mem_available_bytes", int(104.0 * GIB_BYTES)))
    check_fault("watermark_boost_nonzero", 3, lambda t: setattr(t, "watermark_boost_factor", 15000))
    check_fault(
        "asymmetric_7lane_dac_link_down",
        4,
        lambda t: setattr(t.hcas["rocep1s0f1"], "speed_mbps", 0),
    )
    check_fault(
        "swapped_port_misroute_spark06",
        1,  # Rank 1 = spark-06 (P1=Switch, P0=Direct)
        lambda t: setattr(t.hcas["rocep1s0f1"], "ipv4_cidr", "198.18.43.7/24"),
    )
    check_fault(
        "wrong_gid3_roce_v1",
        5,
        lambda t: setattr(t.hcas["rocep1s0f0"], "gid3_type", "IB/RoCE v1"),
    )
    check_fault(
        "eth_mtu_mismatch_9000_vs_1500",
        6,
        lambda t: setattr(t.hcas["roceP2p1s0f0"], "eth_mtu", 9000),
    )
    check_fault("uncapped_gpc_boost_2458mhz", 7, lambda t: setattr(t, "gpc_clock_max_mhz", 2458))
    check_fault("hot_vrm_acpitz_82c", 8, lambda t: setattr(t, "vrm_acpitz_c", 82.0))
    check_fault(
        "spark00_root_disk_exhausted_11gib",
        15,  # Rank 15 = spark-00
        lambda t: setattr(t, "root_free_bytes", int(11.5 * GIB_BYTES)),
    )

    all_rejected = all(fc["rejected"] for fc in fault_cases)
    report = {
        "mode": "offline-selftest",
        "config_path": str(conf_path),
        "world_size": len(ranks),
        "topo_fnv1a64": hex(compute_topo_fnv1a64(ranks)),
        "healthy_16_nodes_passed": True,
        "fault_injections_tested": len(fault_cases),
        "all_faults_rejected_fail_closed": all_rejected,
        "fault_results": fault_cases,
    }
    return all_rejected, report


REMOTE_PROBE_SNIPPET = r"""
python3 - <<'PY'
import glob, json, os, subprocess

def read_txt(p, default=""):
    try:
        with open(p, "r", encoding="utf-8") as f:
            return f.read().strip()
    except OSError:
        return default

mem_tot, mem_avail = 0, 0
for line in read_txt("/proc/meminfo").splitlines():
    if line.startswith("MemTotal:"):
        mem_tot = int(line.split()[1]) * 1024
    elif line.startswith("MemAvailable:"):
        mem_avail = int(line.split()[1]) * 1024

vrm_c = 0.0
for tz in glob.glob("/sys/class/thermal/thermal_zone*"):
    if "acpitz" in read_txt(tz + "/type"):
        raw = read_txt(tz + "/temp", "0")
        if raw.lstrip("-").isdigit():
            vrm_c = max(vrm_c, int(raw) / 1000.0)

gpc_mhz, gpu_c = 0, 0.0
try:
    out = subprocess.check_output(
        ["nvidia-smi", "--query-gpu=clocks.max.graphics,temperature.gpu", "--format=csv,noheader,nounits"],
        text=True, timeout=5
    ).strip().splitlines()[0]
    parts = [x.strip() for x in out.split(",")]
    gpc_mhz, gpu_c = int(float(parts[0])), float(parts[1])
except Exception:
    pass

st = os.statvfs("/")
root_free = st.f_bavail * st.f_frsize

ip_map = {}
try:
    ip_out = json.loads(subprocess.check_output(["ip", "-4", "-j", "addr"], text=True, timeout=5))
    for iface in ip_out:
        ai = iface.get("addr_info", [])
        if ai:
            ip_map[iface["ifname"]] = f"{ai[0]['local']}/{ai[0]['prefixlen']}"
except Exception:
    pass

hcas = {}
for ib_dir in sorted(glob.glob("/sys/class/infiniband/*")):
    hca = os.path.basename(ib_dir)
    ndevs = glob.glob(f"{ib_dir}/device/net/*")
    ndev = os.path.basename(ndevs[0]) if ndevs else ""
    gid_raw = read_txt(f"{ib_dir}/ports/1/gids/3")
    gid_ip = ""
    if ":" in gid_raw:
        tail = gid_raw.split(":")[-2:]
        try:
            b0 = int(tail[0], 16)
            b1 = int(tail[1], 16)
            gid_ip = f"{(b0>>8)&255}.{b0&255}.{(b1>>8)&255}.{b1&255}"
        except ValueError:
            gid_ip = ""
    hcas[hca] = {
        "hca_name": hca,
        "netdev_name": ndev,
        "ib_state": read_txt(f"{ib_dir}/ports/1/state"),
        "speed_mbps": int(read_txt(f"/sys/class/net/{ndev}/speed", "0") or "0") if ndev else 0,
        "duplex": read_txt(f"/sys/class/net/{ndev}/duplex") if ndev else "",
        "carrier": int(read_txt(f"/sys/class/net/{ndev}/carrier", "0") or "0") if ndev else 0,
        "eth_mtu": int(read_txt(f"/sys/class/net/{ndev}/mtu", "0") or "0") if ndev else 0,
        "gid3_type": read_txt(f"{ib_dir}/ports/1/gid_attrs/types/3"),
        "gid3_ipv4": gid_ip,
        "ipv4_cidr": ip_map.get(ndev, ""),
    }

print(json.dumps({
    "kernel_release": os.uname().release,
    "cmdline": read_txt("/proc/cmdline"),
    "mem_total_bytes": mem_tot,
    "mem_available_bytes": mem_avail,
    "watermark_boost_factor": int(read_txt("/proc/sys/vm/watermark_boost_factor", "-1") or "-1"),
    "gpc_clock_max_mhz": gpc_mhz,
    "vrm_acpitz_c": vrm_c,
    "gpu_temp_c": gpu_c,
    "root_free_bytes": root_free,
    "hcas": hcas,
}))
PY
"""


def _probe_node_ssh(spec: NodeRankSpec, ssh_timeout_s: int = 10) -> NodeTelemetry:
    # Connect strictly via wired data-plane IP (sw_r0) or logical SSH host alias
    target_host = spec.logical_name
    proc = subprocess.run(
        [
            "ssh",
            "-o",
            "BatchMode=yes",
            "-o",
            f"ConnectTimeout={ssh_timeout_s}",
            target_host,
            REMOTE_PROBE_SNIPPET,
        ],
        capture_output=True,
        text=True,
        timeout=ssh_timeout_s + 5,
        check=True,
    )
    payload = json.loads(proc.stdout.strip())
    hcas = {
        k: HcaTelemetry(**v) for k, v in payload.get("hcas", {}).items()
    }
    return NodeTelemetry(
        rank=spec.rank,
        logical_name=spec.logical_name,
        kernel_release=payload["kernel_release"],
        cmdline=payload["cmdline"],
        mem_total_bytes=int(payload["mem_total_bytes"]),
        mem_available_bytes=int(payload["mem_available_bytes"]),
        watermark_boost_factor=int(payload["watermark_boost_factor"]),
        gpc_clock_max_mhz=int(payload["gpc_clock_max_mhz"]),
        vrm_acpitz_c=float(payload["vrm_acpitz_c"]),
        gpu_temp_c=float(payload["gpu_temp_c"]),
        root_free_bytes=int(payload["root_free_bytes"]),
        hcas=hcas,
    )


def main(argv: Optional[List[str]] = None) -> int:
    p = argparse.ArgumentParser(
        description="One-shot fail-closed 16-Spark GB10 + ConnectX-7 K2xK8 pre-launch audit"
    )
    p.add_argument(
        "--config",
        type=Path,
        default=REPO_ROOT / "scripts" / "cluster16.conf.example",
        help="Path to cluster16.conf",
    )
    p.add_argument(
        "--offline-selftest",
        action="store_true",
        help="Run deterministic 16-node + 10-fault fail-closed self-test without SSH",
    )
    p.add_argument("--min-mem-avail-gib", type=float, default=110.0)
    p.add_argument("--max-acpitz-c", type=float, default=80.0)
    p.add_argument("--min-root-free-gib", type=float, default=16.0)
    p.add_argument("--ssh-timeout", type=int, default=10)
    p.add_argument("--json", action="store_true", help="Emit JSON verdict")
    args = p.parse_args(argv)

    if not args.config.is_file():
        print(f"ERROR: cluster config not found: {args.config}", file=sys.stderr)
        return 2

    if args.offline_selftest:
        ok, rep = run_offline_selftest(args.config)
        if args.json:
            print(json.dumps(rep, indent=2))
        else:
            print(
                f"[fleet_preflight --offline-selftest] PASS={ok} | "
                f"16/16 healthy nodes verified | "
                f"{rep['fault_injections_tested']}/{rep['fault_injections_tested']} fault injections rejected fail-closed | "
                f"topo_digest={rep['topo_fnv1a64']}"
            )
        return 0 if ok else 1

    kv, ranks = parse_cluster_conf_text(args.config.read_text(encoding="utf-8"))
    eth_mtu = int(kv.get("eth_mtu", "1500"))
    ibv_mtu = int(kv.get("ibv_path_mtu", "1024"))
    gid_idx = int(kv.get("gid_index", "3"))
    gpc_mhz = int(kv.get("gpc_clock_mhz", str(GB10_NODE.gpc_clock_cap_mhz)))

    verdicts: List[NodeAuditVerdict] = []
    with concurrent.futures.ThreadPoolExecutor(max_workers=16) as pool:
        fut_map = {pool.submit(_probe_node_ssh, spec, args.ssh_timeout): spec for spec in ranks}
        for fut in concurrent.futures.as_completed(fut_map):
            spec = fut_map[fut]
            try:
                tel = fut.result()
                verdicts.append(
                    audit_single_node(
                        spec,
                        tel,
                        expected_eth_mtu=eth_mtu,
                        expected_ibv_mtu=ibv_mtu,
                        expected_gid_index=gid_idx,
                        expected_gpc_mhz=gpc_mhz,
                        min_mem_avail_gib=args.min_mem_avail_gib,
                        max_prelaunch_acpitz_c=args.max_acpitz_c,
                        min_root_free_gib=args.min_root_free_gib,
                    )
                )
            except Exception as exc:
                verdicts.append(
                    NodeAuditVerdict(
                        rank=spec.rank,
                        logical_name=spec.logical_name,
                        passed=False,
                        errors=[f"SSH probe failed: {exc}"],
                        warnings=[],
                    )
                )

    verdicts.sort(key=lambda v: v.rank)
    overall_ok = all(v.passed for v in verdicts)

    if args.json:
        print(
            json.dumps(
                {
                    "passed": overall_ok,
                    "topo_fnv1a64": hex(compute_topo_fnv1a64(ranks)),
                    "nodes": [v.__dict__ for v in verdicts],
                },
                indent=2,
            )
        )
    else:
        for v in verdicts:
            tag = "PASS" if v.passed else "FAIL"
            detail = "OK" if v.passed else "; ".join(v.errors)
            print(f"[Rank {v.rank:2d} | {v.logical_name}] {tag}: {detail}")
        print(f"\nCluster Preflight Verdict: {'PASS (16/16 nodes ready)' if overall_ok else 'FAIL-CLOSED ABORT'}")

    return 0 if overall_ok else 1


if __name__ == "__main__":
    sys.exit(main())
