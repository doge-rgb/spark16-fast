#!/usr/bin/env python3
"""
verify_sglang_parity.py — Layer-by-layer parity comparator between spark16-fast
(`build/s16-parity-harness`) and SGLang / PyTorch FP32 reference dumps.

Supports:
  1. Direct dump-directory comparison (`--cand-dir <dir> --ref-dir <sglang_dir>`):
     checks every `layer_XX_attn.bin`, `layer_XX_ffn.bin`, and `final_logits.bin`
     for max_abs_diff, mean_abs_diff, cosine similarity, and Top-1/Top-5 token parity.
  2. Offline standalone selftest (`--selftest --harness build/s16-parity-harness`):
     drives `s16-parity-harness` across multi-chunk prompts comparing `chunkwise_wy` KDA
     vs sequential `recurrent` KDA layer-by-layer across all KDA, Sparse-MLA+DSA,
     Dense SiTU, and Latent MXFP4 MoE layers!
"""

from __future__ import annotations

import argparse
import json
import math
import struct
import subprocess
import sys
import tempfile
from pathlib import Path
from typing import Dict, List, Optional, Sequence, Tuple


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


def compare_dump_directories(
    cand_dir: Path,
    ref_dir: Path,
    layer_atol: float = 2e-2,
    logit_atol: float = 2e-2,
    min_cosine: float = 0.9999,
) -> Tuple[bool, Dict[str, object]]:
    cand_manifest = json.loads((cand_dir / "manifest.json").read_text(encoding="utf-8"))
    ref_manifest = json.loads((ref_dir / "manifest.json").read_text(encoding="utf-8"))

    num_layers = int(cand_manifest["num_layers"])
    if num_layers != int(ref_manifest["num_layers"]):
        raise ValueError("Layer count mismatch between candidate and reference dumps")

    layer_reports: List[Dict[str, object]] = []
    all_passed = True

    for l in range(num_layers):
        ca = load_f32_bin(cand_dir / f"layer_{l:02d}_attn.bin")
        ra = load_f32_bin(ref_dir / f"layer_{l:02d}_attn.bin")
        ma = compare_f32_vectors(ca, ra)
        ra_rms = math.sqrt(sum(x * x for x in ra) / max(1, len(ra)))

        cf = load_f32_bin(cand_dir / f"layer_{l:02d}_ffn.bin")
        rf = load_f32_bin(ref_dir / f"layer_{l:02d}_ffn.bin")
        mf = compare_f32_vectors(cf, rf)
        rf_rms = math.sqrt(sum(x * x for x in rf) / max(1, len(rf)))

        ok_l = (
            ma["max_abs"] <= layer_atol
            and mf["max_abs"] <= layer_atol
            and (ma["cosine"] >= min_cosine or ra_rms < 5.0 * layer_atol)
            and (mf["cosine"] >= min_cosine or rf_rms < 5.0 * layer_atol)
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
    cand_top5 = topk_indices(cand_logits, 5)
    ref_top5 = topk_indices(ref_logits, 5)
    top1_match = cand_top5[0] == ref_top5[0]

    if mlog["max_abs"] > logit_atol or mlog["cosine"] < min_cosine or (not top1_match):
        all_passed = False

    report: Dict[str, object] = {
        "passed": all_passed,
        "num_layers": num_layers,
        "top1_match": top1_match,
        "cand_top5": cand_top5,
        "ref_top5": ref_top5,
        "final_logits": mlog,
        "layers": layer_reports,
    }
    return all_passed, report


def run_selftest(harness_bin: Path) -> int:
    if not harness_bin.exists():
        raise FileNotFoundError(f"Missing parity harness binary: {harness_bin}")

    # 140-token prompt (> 2 * B_T=64 chunks) exercises multi-chunk WY KDA + DSA > TopK(32)
    tokens_140 = ",".join(str((i * 13 + 7) % 900) for i in range(140))

    with tempfile.TemporaryDirectory(prefix="s16_parity_selftest_") as td:
        tdir = Path(td)
        wy_dir = tdir / "wy"
        rec_dir = tdir / "rec"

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
            wy_dir, rec_dir, layer_atol=2.5e-2, logit_atol=2.5e-2, min_cosine=0.9995
        )
        if not passed:
            print(json.dumps(rep, indent=2), file=sys.stderr)
            return 1
        fl = rep["final_logits"]
        assert isinstance(fl, dict)
        print(
            f"[PASS] verify_sglang_parity selftest: 8 layers x 140 tokens "
            f"(max_abs={fl['max_abs']:.3e}, cos={fl['cosine']:.9f}, top1={rep['cand_top5'][0]})"
        )
    return 0


def main(argv: Optional[Sequence[str]] = None) -> int:
    ap = argparse.ArgumentParser(description="Verify layer-by-layer parity against SGLang/PyTorch dumps.")
    ap.add_argument("--cand-dir", type=Path, help="spark16-fast dump directory")
    ap.add_argument("--ref-dir", type=Path, help="SGLang/PyTorch reference dump directory")
    ap.add_argument("--layer-atol", type=float, default=2e-2)
    ap.add_argument("--logit-atol", type=float, default=2e-2)
    ap.add_argument("--min-cosine", type=float, default=0.9999)
    ap.add_argument("--json-out", type=Path, default=None)
    ap.add_argument("--selftest", action="store_true", help="Run multi-chunk WY vs Recurrent KDA parity selftest")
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
    )
    if args.json_out:
        args.json_out.write_text(json.dumps(report, indent=2), encoding="utf-8")

    fl = report["final_logits"]
    assert isinstance(fl, dict)
    status = "PASS" if passed else "FAIL"
    print(
        f"[{status}] SGLang parity check: layers={report['num_layers']} "
        f"top1_match={report['top1_match']} max_abs={fl['max_abs']:.4e} cos={fl['cosine']:.8f}"
    )
    return 0 if passed else 1


if __name__ == "__main__":
    raise SystemExit(main())
