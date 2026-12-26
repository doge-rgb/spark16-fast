#!/usr/bin/env python3
"""
verify_sglang_parity.py — Layer-by-layer real-weight & synthetic harness parity
comparator between spark16-fast (`build/s16-parity-harness`) and SGLang / PyTorch
FP32 reference dumps (`Blackfrost-Research/Kimi-K3.1-Pro-DERISKED-v2`).

IMPORTANT SCOPE DISTINCTION:
  1. Real-Weight Power-On Qualification (`--cand-dir <dir> --ref-dir <sglang_dir>`):
     Enforces the four pre-committed real-weight pass thresholds locked prior to
     cluster boot (`docs/parity-and-qualification.md` Stage 2, lossless BF16 Dense +
     MXFP4 Routed):
       * Per-layer hidden cosine similarity (`L0..L92`):  `--min-hidden-cos 0.9990`
       * Final output logit cosine similarity:            `--min-logit-cos  0.9995`
       * Maximum absolute final logit difference:         `--max-logit-abs  0.15`
       * Greedy token-level Top-1 agreement (suite):      `--min-top1-match 0.990`
  2. Offline Synthetic Harness Selftest (`--selftest --harness build/s16-parity-harness`):
     Uses synthetic `mini_golden` dumps (`chunkwise_wy` vs `recurrent` KDA + negative
     perturbation injection) SOLELY to validate the comparison harness and fail-closed
     diff machinery offline; never treated as real-weight checkpoint qualification.
"""

from __future__ import annotations

import argparse
import json
import math
import shutil
import struct
import subprocess
import sys
import tempfile
from pathlib import Path
from typing import Dict, List, Optional, Sequence, Tuple

# Pre-committed real-weight power-on qualification thresholds (locked before cluster boot)
LOCKED_MIN_HIDDEN_COS: float = 0.9990
LOCKED_MIN_LOGIT_COS: float = 0.9995
LOCKED_MAX_LOGIT_ABS: float = 0.15
LOCKED_MIN_TOP1_MATCH: float = 0.990


def load_f32_bin(path: Path) -> Tuple[float, ...]:
    raw = path.read_bytes()
    if len(raw) % 4 != 0:
        raise ValueError(f"Non-FP32 byte length in {path}: {len(raw)}")
    count = len(raw) // 4
    return struct.unpack(f"<{count}f", raw)


def compare_f32_vectors(a: Sequence[float], b: Sequence[float]) -> Dict[str, float]:
    if len(a) != len(b):
        raise ValueError(f"Length mismatch: {len(a)} != {len(b)}")
    if not a:
        return {"max_abs": 0.0, "mean_abs": 0.0, "cosine": 1.0, "rel_l2": 0.0}

    max_abs = 0.0
    sum_abs = 0.0
    dot = 0.0
    na = 0.0
    nb = 0.0
    diff_sq = 0.0
    for xa, xb in zip(a, b):
        d = abs(xa - xb)
        if d > max_abs:
            max_abs = d
        sum_abs += d
        diff_sq += (xa - xb) * (xa - xb)
        dot += xa * xb
        na += xa * xa
        nb += xb * xb

    denom = math.sqrt(na) * math.sqrt(nb)
    cos = (dot / denom) if denom > 1e-20 else 1.0
    rel_l2 = (math.sqrt(diff_sq) / math.sqrt(nb)) if nb > 1e-20 else 0.0
    return {
        "max_abs": max_abs,
        "mean_abs": sum_abs / len(a),
        "cosine": cos,
        "rel_l2": rel_l2,
    }


def topk_indices(vals: Sequence[float], k: int = 5) -> List[int]:
    indexed = sorted(range(len(vals)), key=lambda i: (-vals[i], i))
    return indexed[: min(k, len(vals))]


def compute_top1_agreement(
    cand_logits: Sequence[float],
    ref_logits: Sequence[float],
    vocab_size: int,
) -> Tuple[float, int, int]:
    """Compute greedy Top-1 token agreement across 1 or more [T, vocab_size] rows."""
    if vocab_size <= 0 or len(cand_logits) != len(ref_logits) or (len(cand_logits) % vocab_size) != 0:
        c_top = topk_indices(cand_logits, 1)[0] if cand_logits else 0
        r_top = topk_indices(ref_logits, 1)[0] if ref_logits else 0
        hit = 1 if (c_top == r_top) else 0
        return float(hit), hit, 1

    num_rows = max(1, len(cand_logits) // vocab_size)
    matches = 0
    for r in range(num_rows):
        off = r * vocab_size
        c_row = cand_logits[off : off + vocab_size]
        r_row = ref_logits[off : off + vocab_size]
        c_best = max(range(vocab_size), key=lambda i: (c_row[i], -i))
        r_best = max(range(vocab_size), key=lambda i: (r_row[i], -i))
        if c_best == r_best:
            matches += 1
    return matches / float(num_rows), matches, num_rows


def _compare_single_case(
    cand_dir: Path,
    ref_dir: Path,
    min_hidden_cos: float,
    min_logit_cos: float,
    max_logit_abs: float,
    layer_atol: float,
    min_top1_match: float,
) -> Tuple[bool, Dict[str, object]]:
    cand_manifest = json.loads((cand_dir / "manifest.json").read_text(encoding="utf-8"))
    ref_manifest = json.loads((ref_dir / "manifest.json").read_text(encoding="utf-8"))

    num_layers = int(cand_manifest["num_layers"])
    if num_layers != int(ref_manifest["num_layers"]):
        raise ValueError("Layer count mismatch between candidate and reference dumps")
    vocab_size = int(cand_manifest.get("vocab_size", 0))

    layer_reports: List[Dict[str, object]] = []
    all_passed = True
    worst_hidden_cos = 1.0

    for l in range(num_layers):
        ca = load_f32_bin(cand_dir / f"layer_{l:02d}_attn.bin")
        ra = load_f32_bin(ref_dir / f"layer_{l:02d}_attn.bin")
        ma = compare_f32_vectors(ca, ra)
        ra_rms = math.sqrt(sum(x * x for x in ra) / max(1, len(ra)))

        cf = load_f32_bin(cand_dir / f"layer_{l:02d}_ffn.bin")
        rf = load_f32_bin(ref_dir / f"layer_{l:02d}_ffn.bin")
        mf = compare_f32_vectors(cf, rf)
        rf_rms = math.sqrt(sum(x * x for x in rf) / max(1, len(rf)))

        if ra_rms >= 5.0 * layer_atol:
            worst_hidden_cos = min(worst_hidden_cos, ma["cosine"])
        if rf_rms >= 5.0 * layer_atol:
            worst_hidden_cos = min(worst_hidden_cos, mf["cosine"])

        ok_l = (
            ma["max_abs"] <= layer_atol
            and mf["max_abs"] <= layer_atol
            and (ma["cosine"] >= min_hidden_cos or ra_rms < 5.0 * layer_atol)
            and (mf["cosine"] >= min_hidden_cos or rf_rms < 5.0 * layer_atol)
        )
        if not ok_l:
            all_passed = False
        layer_reports.append(
            {
                "layer": l,
                "type": cand_manifest["layers"][l]["type"],
                "attn": ma,
                "ffn": mf,
                "passed": ok_l,
            }
        )

    cand_logits = load_f32_bin(cand_dir / "final_logits.bin")
    ref_logits = load_f32_bin(ref_dir / "final_logits.bin")
    mlog = compare_f32_vectors(cand_logits, ref_logits)

    last_cand = cand_logits[-vocab_size:] if (vocab_size > 0 and len(cand_logits) >= vocab_size) else cand_logits
    last_ref = ref_logits[-vocab_size:] if (vocab_size > 0 and len(ref_logits) >= vocab_size) else ref_logits
    cand_top5 = topk_indices(last_cand, 5)
    ref_top5 = topk_indices(last_ref, 5)

    top1_rate, top1_hits, top1_total = compute_top1_agreement(
        cand_logits, ref_logits, vocab_size if vocab_size > 0 else len(cand_logits)
    )
    top1_match = (cand_top5[0] == ref_top5[0]) and (top1_rate >= min_top1_match)

    if (
        mlog["max_abs"] > max_logit_abs
        or mlog["cosine"] < min_logit_cos
        or top1_rate < min_top1_match
    ):
        all_passed = False

    report: Dict[str, object] = {
        "passed": all_passed,
        "num_layers": num_layers,
        "top1_match": top1_match,
        "top1_agreement": top1_rate,
        "top1_hits": top1_hits,
        "top1_total": top1_total,
        "min_hidden_cosine_observed": worst_hidden_cos,
        "cand_top5": cand_top5,
        "ref_top5": ref_top5,
        "final_logits": mlog,
        "thresholds": {
            "min_hidden_cos": min_hidden_cos,
            "min_logit_cos": min_logit_cos,
            "max_logit_abs": max_logit_abs,
            "layer_atol": layer_atol,
            "min_top1_match": min_top1_match,
        },
        "layers": layer_reports,
    }
    return all_passed, report


def compare_dump_directories(
    cand_dir: Path,
    ref_dir: Path,
    layer_atol: float = LOCKED_MAX_LOGIT_ABS,
    logit_atol: Optional[float] = None,
    min_cosine: Optional[float] = None,
    *,
    min_hidden_cos: float = LOCKED_MIN_HIDDEN_COS,
    min_logit_cos: float = LOCKED_MIN_LOGIT_COS,
    max_logit_abs: float = LOCKED_MAX_LOGIT_ABS,
    min_top1_match: float = LOCKED_MIN_TOP1_MATCH,
    qualification_scope: str = "real_weight_power_on_qualification",
) -> Tuple[bool, Dict[str, object]]:
    eff_max_logit_abs = logit_atol if (logit_atol is not None) else max_logit_abs
    eff_min_logit_cos = min_cosine if (min_cosine is not None) else min_logit_cos
    eff_min_hidden_cos = min_cosine if (min_cosine is not None) else min_hidden_cos

    # Multi-case suite directory support (e.g. 4-case qualification suite subdirectories)
    if not (cand_dir / "manifest.json").exists():
        sub_cases = sorted(
            p.name
            for p in cand_dir.iterdir()
            if p.is_dir() and (p / "manifest.json").exists() and (ref_dir / p.name / "manifest.json").exists()
        )
        if not sub_cases:
            raise FileNotFoundError(f"No manifest.json found in {cand_dir} or matching subdirectories")

        case_reports: Dict[str, object] = {}
        total_hits = 0
        total_pos = 0
        worst_h_cos = 1.0
        worst_l_cos = 1.0
        worst_l_abs = 0.0
        num_layers_val = 0
        suite_ok = True

        for cname in sub_cases:
            _, crep = _compare_single_case(
                cand_dir / cname,
                ref_dir / cname,
                min_hidden_cos=eff_min_hidden_cos,
                min_logit_cos=eff_min_logit_cos,
                max_logit_abs=eff_max_logit_abs,
                layer_atol=layer_atol,
                min_top1_match=0.0,  # enforced across aggregate suite below
            )
            case_reports[cname] = crep
            total_hits += int(crep["top1_hits"])  # type: ignore[arg-type]
            total_pos += int(crep["top1_total"])  # type: ignore[arg-type]
            worst_h_cos = min(worst_h_cos, float(crep["min_hidden_cosine_observed"]))  # type: ignore[arg-type]
            fl = crep["final_logits"]
            assert isinstance(fl, dict)
            worst_l_cos = min(worst_l_cos, float(fl["cosine"]))
            worst_l_abs = max(worst_l_abs, float(fl["max_abs"]))
            num_layers_val = int(crep["num_layers"])  # type: ignore[arg-type]
            for lrep in crep["layers"]:  # type: ignore[attr-defined]
                if not lrep["passed"]:
                    suite_ok = False

        agg_top1 = total_hits / float(max(1, total_pos))
        if worst_l_abs > eff_max_logit_abs or worst_l_cos < eff_min_logit_cos or agg_top1 < min_top1_match:
            suite_ok = False

        suite_report: Dict[str, object] = {
            "passed": suite_ok,
            "qualification_scope": qualification_scope,
            "real_weight_qualified": (qualification_scope == "real_weight_power_on_qualification") and suite_ok,
            "num_cases": len(sub_cases),
            "num_layers": num_layers_val,
            "top1_match": agg_top1 >= min_top1_match,
            "top1_agreement": agg_top1,
            "min_hidden_cosine_observed": worst_h_cos,
            "final_logits": {
                "max_abs": worst_l_abs,
                "cosine": worst_l_cos,
            },
            "thresholds": {
                "min_hidden_cos": eff_min_hidden_cos,
                "min_logit_cos": eff_min_logit_cos,
                "max_logit_abs": eff_max_logit_abs,
                "min_top1_match": min_top1_match,
            },
            "cases": case_reports,
        }
        return suite_ok, suite_report

    ok, rep = _compare_single_case(
        cand_dir,
        ref_dir,
        min_hidden_cos=eff_min_hidden_cos,
        min_logit_cos=eff_min_logit_cos,
        max_logit_abs=eff_max_logit_abs,
        layer_atol=layer_atol,
        min_top1_match=min_top1_match,
    )
    rep["qualification_scope"] = qualification_scope
    rep["real_weight_qualified"] = (qualification_scope == "real_weight_power_on_qualification") and ok
    return ok, rep


def run_selftest(harness_bin: Path) -> int:
    """Offline synthetic harness validation ONLY (not real-weight qualification)."""
    if not harness_bin.exists():
        raise FileNotFoundError(f"Missing parity harness binary: {harness_bin}")

    # 140-token prompt (> 2 * B_T=64 chunks) exercises multi-chunk WY KDA + DSA > TopK(32)
    tokens_140 = ",".join(str((i * 13 + 7) % 900) for i in range(140))

    with tempfile.TemporaryDirectory(prefix="s16_parity_selftest_") as td:
        tdir = Path(td)
        wy_dir = tdir / "wy"
        rec_dir = tdir / "rec"
        bad_dir = tdir / "bad_perturbed"

        subprocess.run(
            [
                str(harness_bin),
                "--preset",
                "mini_golden",
                "--tokens",
                tokens_140,
                "--chunkwise-wy-kda",
                "--dump-dir",
                str(wy_dir),
            ],
            check=True,
        )
        subprocess.run(
            [
                str(harness_bin),
                "--preset",
                "mini_golden",
                "--tokens",
                tokens_140,
                "--recurrent-kda",
                "--dump-dir",
                str(rec_dir),
                "--compare-dir",
                str(wy_dir),
                "--max-atol",
                "2.5e-2",
            ],
            check=True,
        )
        passed, rep = compare_dump_directories(
            wy_dir,
            rec_dir,
            layer_atol=2.5e-2,
            min_hidden_cos=LOCKED_MIN_HIDDEN_COS,
            min_logit_cos=LOCKED_MIN_LOGIT_COS,
            max_logit_abs=2.5e-2,
            min_top1_match=1.0,
            qualification_scope="synthetic_harness_selftest_only",
        )
        if not passed or rep["real_weight_qualified"] is not False:
            print(json.dumps(rep, indent=2), file=sys.stderr)
            return 1

        # Negative fail-closed validation: inject >0.15 logit error and assert rejection
        shutil.copytree(wy_dir, bad_dir)
        orig_logits = list(load_f32_bin(bad_dir / "final_logits.bin"))
        orig_logits[0] += 0.35  # exceeds locked --max-logit-abs 0.15
        (bad_dir / "final_logits.bin").write_bytes(
            struct.pack(f"<{len(orig_logits)}f", *orig_logits)
        )
        neg_passed, _ = compare_dump_directories(
            bad_dir,
            rec_dir,
            min_hidden_cos=LOCKED_MIN_HIDDEN_COS,
            min_logit_cos=LOCKED_MIN_LOGIT_COS,
            max_logit_abs=LOCKED_MAX_LOGIT_ABS,
            min_top1_match=LOCKED_MIN_TOP1_MATCH,
            qualification_scope="synthetic_harness_selftest_only",
        )
        if neg_passed:
            print("[FAIL] Negative selftest failed to reject >0.15 logit drift!", file=sys.stderr)
            return 1

        fl = rep["final_logits"]
        assert isinstance(fl, dict)
        print(
            f"[PASS] verify_sglang_parity selftest (SYNTHETIC HARNESS VALIDATION ONLY): "
            f"8 layers x 140 tokens (max_abs={fl['max_abs']:.3e}, cos={fl['cosine']:.9f}, "
            f"top1={rep['cand_top5'][0]}, neg_reject=OK)"
        )
    return 0


def main(argv: Optional[Sequence[str]] = None) -> int:
    ap = argparse.ArgumentParser(
        description=(
            "Verify layer-by-layer real-weight parity against SGLang/PyTorch DERISKED-v2 dumps "
            "using pre-committed power-on pass thresholds (--selftest validates synthetic harness only)."
        )
    )
    ap.add_argument("--cand-dir", type=Path, help="spark16-fast dump directory (single case or suite)")
    ap.add_argument("--ref-dir", type=Path, help="SGLang/PyTorch golden reference dump directory")
    ap.add_argument(
        "--min-hidden-cos",
        type=float,
        default=LOCKED_MIN_HIDDEN_COS,
        help=f"Locked per-layer hidden cosine threshold (default: {LOCKED_MIN_HIDDEN_COS})",
    )
    ap.add_argument(
        "--min-logit-cos",
        type=float,
        default=LOCKED_MIN_LOGIT_COS,
        help=f"Locked final-logit cosine threshold (default: {LOCKED_MIN_LOGIT_COS})",
    )
    ap.add_argument(
        "--max-logit-abs",
        type=float,
        default=LOCKED_MAX_LOGIT_ABS,
        help=f"Locked max_abs_logit_diff threshold for lossless BF16+MXFP4 (default: {LOCKED_MAX_LOGIT_ABS})",
    )
    ap.add_argument(
        "--min-top1-match",
        type=float,
        default=LOCKED_MIN_TOP1_MATCH,
        help=f"Locked greedy Top-1 agreement threshold across suite (default: {LOCKED_MIN_TOP1_MATCH})",
    )
    ap.add_argument("--layer-atol", type=float, default=LOCKED_MAX_LOGIT_ABS)
    ap.add_argument("--logit-atol", type=float, default=None, help="Alias override for --max-logit-abs")
    ap.add_argument("--min-cosine", type=float, default=None, help="Alias override for --min-hidden/logit-cos")
    ap.add_argument("--json-out", type=Path, default=None)
    ap.add_argument(
        "--selftest",
        action="store_true",
        help="Validate comparison harness on synthetic WY-vs-Recurrent dumps (NOT real-weight qualification)",
    )
    ap.add_argument("--harness", type=Path, default=Path("build/s16-parity-harness"))

    args = ap.parse_args(argv)
    if args.selftest:
        return run_selftest(args.harness)

    if not args.cand_dir or not args.ref_dir:
        ap.error("--cand-dir and --ref-dir are required unless --selftest is specified")

    passed, report = compare_dump_directories(
        args.cand_dir,
        args.ref_dir,
        layer_atol=args.layer_atol,
        logit_atol=args.logit_atol,
        min_cosine=args.min_cosine,
        min_hidden_cos=args.min_hidden_cos,
        min_logit_cos=args.min_logit_cos,
        max_logit_abs=args.max_logit_abs,
        min_top1_match=args.min_top1_match,
        qualification_scope="real_weight_power_on_qualification",
    )
    if args.json_out:
        args.json_out.write_text(json.dumps(report, indent=2), encoding="utf-8")

    fl = report["final_logits"]
    assert isinstance(fl, dict)
    status = "PASS" if passed else "FAIL"
    print(
        f"[{status}] SGLang real-weight parity check: layers={report['num_layers']} "
        f"top1_agreement={float(report['top1_agreement']):.4f} "
        f"min_hidden_cos={float(report['min_hidden_cosine_observed']):.6f} "
        f"max_logit_abs={fl['max_abs']:.4e} logit_cos={fl['cosine']:.8f}"
    )
    return 0 if passed else 1


if __name__ == "__main__":
    raise SystemExit(main())
