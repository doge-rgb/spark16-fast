#!/usr/bin/env python3
"""
pack_dspark.py — Offline SafeTensors -> 16-rank .s16p weight packer for
Inferact/Kimi-K3.1-Pro-DSpark (65 BF16 tensors: 5-tap fc fusion, 5 Qwen3-SWA-2048 GQA layers,
VanillaMarkov(512), and [1, 7680] confidence_head).
"""

from __future__ import annotations

import argparse
import hashlib
import json
import re
import sys
from dataclasses import dataclass
from pathlib import Path
from typing import Dict, List, Optional, Sequence, Tuple

sys.path.insert(0, str(Path(__file__).resolve().parent))
import s16_pack as sp  # noqa: E402
from pack_kimi_k31 import _det_bf16_bytes  # noqa: E402

_DSPARK_LAYER_RE = re.compile(r"^(?:dspark\.)?layers\.(\d+)\.(.+)$")


@dataclass(frozen=True)
class DSparkPackGeometry:
    name: str
    vocab_size: int
    num_taps: int
    num_layers: int
    hidden_size: int
    intermediate_size: int
    num_q_heads: int
    num_kv_heads: int
    head_dim: int
    markov_rank: int

    @staticmethod
    def kimi_k31_dspark() -> "DSparkPackGeometry":
        return DSparkPackGeometry(
            name="kimi_k31_dspark",
            vocab_size=163840,
            num_taps=5,
            num_layers=5,
            hidden_size=7168,
            intermediate_size=14336,
            num_q_heads=96,
            num_kv_heads=16,
            head_dim=64,
            markov_rank=512,
        )

    @staticmethod
    def mini_golden() -> "DSparkPackGeometry":
        return DSparkPackGeometry(
            name="mini_golden",
            vocab_size=1024,
            num_taps=5,
            num_layers=2,
            hidden_size=512,
            intermediate_size=1024,
            num_q_heads=16,
            num_kv_heads=16,
            head_dim=32,
            markov_rank=64,
        )

    @staticmethod
    def micro_16rank() -> "DSparkPackGeometry":
        return DSparkPackGeometry(
            name="micro_16rank",
            vocab_size=512,
            num_taps=5,
            num_layers=2,
            hidden_size=128,
            intermediate_size=256,
            num_q_heads=16,
            num_kv_heads=16,
            head_dim=16,
            markov_rank=32,
        )


def classify_dspark_tensor(name: str) -> Tuple[int, str]:
    """Returns (draft_layer_idx, shard_mode in {'REPL', 'TP_ROW', 'TP_COL'})."""
    clean = name.removeprefix("dspark.").removeprefix("model.")
    if clean == "fc.weight":
        return -1, "TP_COL"
    if clean in (
        "hidden_norm.weight",
        "norm.weight",
        "confidence_head.proj.weight",
        "confidence_head.proj.bias",
    ):
        return -1, "REPL"
    if clean in ("markov_head.markov_w1.weight", "markov_head.markov_w2.weight"):
        return -1, "TP_ROW"

    m = _DSPARK_LAYER_RE.match(clean)
    if not m:
        raise ValueError(f"Unrecognized DSpark tensor name: {name}")
    d_idx = int(m.group(1))
    sfx = m.group(2)
    if sfx in (
        "input_layernorm.weight",
        "post_attention_layernorm.weight",
        "self_attn.q_norm.weight",
        "self_attn.k_norm.weight",
    ):
        return d_idx, "REPL"
    if sfx in (
        "self_attn.q_proj.weight",
        "self_attn.k_proj.weight",
        "self_attn.v_proj.weight",
        "mlp.gate_proj.weight",
        "mlp.up_proj.weight",
    ):
        return d_idx, "TP_ROW"
    if sfx in ("self_attn.o_proj.weight", "mlp.down_proj.weight"):
        return d_idx, "TP_COL"
    raise ValueError(f"Unrecognized DSpark layer suffix: {sfx}")


def generate_synthetic_dspark_safetensors(out_dir: Path, geom: DSparkPackGeometry) -> Path:
    """Generates a 65-pattern BF16 model.safetensors fixture for DSpark testing."""
    out_dir.mkdir(parents=True, exist_ok=True)
    H = geom.hidden_size
    Fin = geom.num_taps * H
    Qdim = geom.num_q_heads * geom.head_dim
    KVdim = geom.num_kv_heads * geom.head_dim
    HD = geom.head_dim
    I = geom.intermediate_size
    V = geom.vocab_size
    MR = geom.markov_rank
    Cin = H + MR

    tensors: List[Tuple[str, str, Sequence[int], bytes]] = [
        ("fc.weight", "BF16", (H, Fin), _det_bf16_bytes("dfc", H * Fin)),
        ("hidden_norm.weight", "BF16", (H,), _det_bf16_bytes("dhn", H, 0.05, 1.0)),
    ]
    for d in range(geom.num_layers):
        p = f"layers.{d}"
        tensors.extend([
            (f"{p}.input_layernorm.weight", "BF16", (H,), _det_bf16_bytes(f"diln_{d}", H, 0.05, 1.0)),
            (f"{p}.self_attn.q_proj.weight", "BF16", (Qdim, H), _det_bf16_bytes(f"dq_{d}", Qdim * H)),
            (f"{p}.self_attn.k_proj.weight", "BF16", (KVdim, H), _det_bf16_bytes(f"dk_{d}", KVdim * H)),
            (f"{p}.self_attn.v_proj.weight", "BF16", (KVdim, H), _det_bf16_bytes(f"dv_{d}", KVdim * H)),
            (f"{p}.self_attn.q_norm.weight", "BF16", (HD,), _det_bf16_bytes(f"dqn_{d}", HD, 0.05, 1.0)),
            (f"{p}.self_attn.k_norm.weight", "BF16", (HD,), _det_bf16_bytes(f"dkn_{d}", HD, 0.05, 1.0)),
            (f"{p}.self_attn.o_proj.weight", "BF16", (H, Qdim), _det_bf16_bytes(f"do_{d}", H * Qdim)),
            (f"{p}.post_attention_layernorm.weight", "BF16", (H,), _det_bf16_bytes(f"dpaln_{d}", H, 0.05, 1.0)),
            (f"{p}.mlp.gate_proj.weight", "BF16", (I, H), _det_bf16_bytes(f"dg_{d}", I * H)),
            (f"{p}.mlp.up_proj.weight", "BF16", (I, H), _det_bf16_bytes(f"du_{d}", I * H)),
            (f"{p}.mlp.down_proj.weight", "BF16", (H, I), _det_bf16_bytes(f"dd_{d}", H * I)),
        ])
    tensors.extend([
        ("norm.weight", "BF16", (H,), _det_bf16_bytes("dfn", H, 0.05, 1.0)),
        ("markov_head.markov_w1.weight", "BF16", (V, MR), _det_bf16_bytes("dm1", V * MR)),
        ("markov_head.markov_w2.weight", "BF16", (V, MR), _det_bf16_bytes("dm2", V * MR)),
        ("confidence_head.proj.weight", "BF16", (1, Cin), _det_bf16_bytes("dcw", Cin)),
        ("confidence_head.proj.bias", "BF16", (1,), _det_bf16_bytes("dcb", 1, 0.01, 1.1)),
    ])

    sp.write_safetensors_file(out_dir / "model.safetensors", tensors)
    (out_dir / "config.json").write_text(
        json.dumps(
            {
                "num_hidden_layers": geom.num_layers,
                "hidden_size": geom.hidden_size,
                "vocab_size": geom.vocab_size,
                "markov_rank": geom.markov_rank,
            },
            indent=2,
        ),
        encoding="utf-8",
    )
    return out_dir


def pack_dspark_checkpoint(
    checkpoint_dir: Path,
    output_dir: Path,
    world_size: int = 16,
    ranks_to_emit: Optional[Sequence[int]] = None,
    prefix_tensor_names: bool = True,
    min_free_disk_bytes: int = sp.S16_SPARK00_FREE_ROOT_GUARD_BYTES,
    file_prefix: str = "dspark",
) -> List[Path]:
    if world_size < 1:
        raise ValueError(f"Invalid world_size={world_size}")
    if min_free_disk_bytes > 0:
        sp.check_root_disk_guard(output_dir, min_free_disk_bytes)

    st_path = checkpoint_dir / "model.safetensors"
    if not st_path.exists():
        raise FileNotFoundError(f"Missing {st_path}")

    cfg_path = checkpoint_dir / "config.json"
    if cfg_path.exists():
        cfg = json.loads(cfg_path.read_text(encoding="utf-8"))
        num_layers = int(cfg.get("num_hidden_layers", 5))
        hidden_size = int(cfg.get("hidden_size", 7168))
    else:
        num_layers = 5
        hidden_size = 7168

    target_ranks = list(range(world_size)) if ranks_to_emit is None else [int(r) for r in ranks_to_emit]
    ckpt_sha = hashlib.sha256(st_path.read_bytes()).digest()

    writers: Dict[int, sp.S16PackWriter] = {}
    for r in target_ranks:
        writers[r] = sp.S16PackWriter(
            world_size=world_size,
            rank=r,
            ep_size=world_size,
            ep_rank=r,
            moe_tp_size=1,
            moe_tp_rank=0,
            num_layers=num_layers,
            hidden_size=hidden_size,
            num_experts=0,
            pack_flags=sp.S16_PACK_FLAG_HAS_DSPARK,
            checkpoint_sha256=ckpt_sha,
        )

    with sp.SafeTensorsFile(st_path) as st:
        for orig_name in sorted(st.tensors.keys()):
            clean = orig_name.removeprefix("model.").removeprefix("dspark.")
            if clean.startswith("lm_head.") or clean.startswith("embed_tokens.") or clean.startswith("rotary_emb."):
                continue
            d_idx, mode = classify_dspark_tensor(clean)
            info, raw = st.read_tensor_bytes(orig_name)
            if info.dtype != "BF16":
                raise ValueError(f"Expected BF16 DSpark tensor (FP8 degrades Markov accept_len!): {orig_name}")
            elem_b = 2
            ndim = len(info.shape)
            g0 = info.shape[0]
            g1 = info.shape[1] if ndim > 1 else 1
            out_name = f"dspark.{clean}" if prefix_tensor_names else clean

            for r in target_ranks:
                if world_size == 1 or mode == "REPL":
                    writers[r].add_tensor(
                        name=out_name,
                        dtype=sp.S16_DTYPE_BF16,
                        section=sp.S16_SEC_DSPARK,
                        layer_idx=d_idx,
                        expert_idx=-1,
                        ndim=ndim,
                        shape=info.shape,
                        global_shape=(g0, g1),
                        flags=sp.S16_TENSOR_FLAG_REPLICATED,
                        payload=raw,
                    )
                elif mode == "TP_ROW":
                    assert g0 % world_size == 0
                    loc_r = g0 // world_size
                    sliced = sp.slice_2d_rows(raw, g0, g1 * elem_b, r * loc_r, loc_r)
                    writers[r].add_tensor(
                        name=out_name,
                        dtype=sp.S16_DTYPE_BF16,
                        section=sp.S16_SEC_DSPARK,
                        layer_idx=d_idx,
                        expert_idx=-1,
                        ndim=2,
                        shape=(loc_r, g1),
                        global_shape=(g0, g1),
                        flags=sp.S16_TENSOR_FLAG_TP_ROW_SHARD,
                        payload=sliced,
                    )
                elif mode == "TP_COL":
                    assert ndim == 2 and g1 % world_size == 0
                    loc_c = g1 // world_size
                    sliced = sp.slice_2d_cols(raw, g0, g1 * elem_b, r * loc_c * elem_b, loc_c * elem_b)
                    writers[r].add_tensor(
                        name=out_name,
                        dtype=sp.S16_DTYPE_BF16,
                        section=sp.S16_SEC_DSPARK,
                        layer_idx=d_idx,
                        expert_idx=-1,
                        ndim=2,
                        shape=(g0, loc_c),
                        global_shape=(g0, g1),
                        flags=sp.S16_TENSOR_FLAG_TP_COL_SHARD,
                        payload=sliced,
                    )

    output_dir.mkdir(parents=True, exist_ok=True)
    emitted: List[Path] = []
    for r in target_ranks:
        out_p = output_dir / f"{file_prefix}_rank{r:02d}.s16p"
        writers[r].write(out_p, min_free_disk_bytes=min_free_disk_bytes)
        emitted.append(out_p)
    return emitted


def main(argv: Optional[Sequence[str]] = None) -> int:
    ap = argparse.ArgumentParser(description="Pack Inferact/Kimi-K3.1-Pro-DSpark SafeTensors into .s16p shards.")
    ap.add_argument("--checkpoint-dir", type=Path, required=True)
    ap.add_argument("--output-dir", type=Path, required=True)
    ap.add_argument("--world-size", type=int, default=16)
    ap.add_argument("--rank", type=int, default=-1)
    ap.add_argument("--prefix", type=str, default="dspark")
    ap.add_argument("--unprefixed-names", action="store_true", help="Omit 'dspark.' tensor name prefix")
    ap.add_argument("--min-free-gib", type=float, default=16.0)
    ap.add_argument(
        "--generate-synthetic-safetensors",
        choices=["kimi_k31_dspark_mini", "micro_16rank"],
        default=None,
    )
    ap.add_argument("--verify", action="store_true")

    args = ap.parse_args(argv)
    if args.generate_synthetic_safetensors == "kimi_k31_dspark_mini":
        generate_synthetic_dspark_safetensors(args.checkpoint_dir, DSparkPackGeometry.mini_golden())
    elif args.generate_synthetic_safetensors == "micro_16rank":
        generate_synthetic_dspark_safetensors(args.checkpoint_dir, DSparkPackGeometry.micro_16rank())

    ranks = [args.rank] if args.rank >= 0 else None
    min_free_bytes = int(args.min_free_gib * (1 << 30))
    paths = pack_dspark_checkpoint(
        checkpoint_dir=args.checkpoint_dir,
        output_dir=args.output_dir,
        world_size=args.world_size,
        ranks_to_emit=ranks,
        prefix_tensor_names=not args.unprefixed_names,
        min_free_disk_bytes=min_free_bytes,
        file_prefix=args.prefix,
    )
    if args.verify:
        for p in paths:
            sp.inspect_and_verify_s16p(p)
    print(f"Packed {len(paths)} DSpark .s16p shard(s) into {args.output_dir}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
