#!/usr/bin/env python3
"""
pack_kimi_k31.py — Offline SafeTensors -> 16-rank .s16p weight packer for
Blackfrost-Research/Kimi-K3.1-Pro-DERISKED-v2 (96 SafeTensors shards, 497,340 tensors).

Features:
  - Streams SafeTensors shards directly via read-only mmap (zero duplicate staging on /).
  - Enforces spark-00 root-disk free-space preflight guard (default 16 GiB).
  - Supports EP=16 whole-expert (--ep-size 16 --moe-tp-size 1) and
    EP=8 x MoE-TP=2 half-expert (--ep-size 8 --moe-tp-size 2) sharding, plus 1-rank unsharded.
  - Supports stacked w13 (--stack-w13), pre-swizzled SfAtom32x4 UE8M0 scales (--swizzle-sfatom),
    lossless Hybrid 1b/2b/raw UE8M0 scale compression (--hybrid-scales), and 32-bit inline W2
    scale descriptors (--inline-w2-desc).
  - Includes --generate-synthetic-safetensors for standalone offline unit/integration testing
    on mini_golden, micro_16rank, or custom configs without 1.45 TiB model weights.
"""

from __future__ import annotations

import argparse
import hashlib
import json
import math
import os
import re
import struct
import sys
from dataclasses import dataclass
from pathlib import Path
from typing import Dict, List, Optional, Sequence, Tuple

sys.path.insert(0, str(Path(__file__).resolve().parent))
import s16_pack as sp  # noqa: E402


# ============================================================================
# 1. Model Geometry Presets & config.json Loader
# ============================================================================


@dataclass(frozen=True)
class K31PackGeometry:
    name: str
    vocab_size: int
    hidden_size: int
    intermediate_size: int
    num_hidden_layers: int
    first_k_dense_replace: int
    kda_num_heads: int
    kda_head_dim: int
    kda_forget_rank: int
    mla_num_heads: int
    q_lora_rank: int
    kv_lora_rank: int
    qk_nope_head_dim: int
    qk_rope_head_dim: int
    v_head_dim: int
    dsa_index_num_heads: int
    dsa_index_head_dim: int
    num_experts: int
    moe_intermediate_size: int
    shared_intermediate_size: int
    routed_expert_hidden_size: int
    has_vision: bool
    vt_num_hidden_layers: int
    vt_hidden_size: int
    vt_intermediate_size: int
    vt_qkv_hidden_size: int
    vt_patch_size: int
    vt_pos_height: int
    vt_pos_width: int
    mm_merge_kernel: int
    mla_layers: Tuple[int, ...]

    def is_mla_layer(self, l: int) -> bool:
        return l in self.mla_layers

    @staticmethod
    def kimi_k31_pro() -> "K31PackGeometry":
        mla = tuple(l for l in range(93) if (l % 4 == 3) or (l == 92))
        return K31PackGeometry(
            name="kimi_k31_pro",
            vocab_size=163840,
            hidden_size=7168,
            intermediate_size=33792,
            num_hidden_layers=93,
            first_k_dense_replace=1,
            kda_num_heads=96,
            kda_head_dim=128,
            kda_forget_rank=128,
            mla_num_heads=96,
            q_lora_rank=1536,
            kv_lora_rank=512,
            qk_nope_head_dim=128,
            qk_rope_head_dim=64,
            v_head_dim=128,
            dsa_index_num_heads=32,
            dsa_index_head_dim=128,
            num_experts=896,
            moe_intermediate_size=3072,
            shared_intermediate_size=6144,
            routed_expert_hidden_size=3584,
            has_vision=True,
            vt_num_hidden_layers=27,
            vt_hidden_size=1024,
            vt_intermediate_size=4096,
            vt_qkv_hidden_size=1536,
            vt_patch_size=14,
            vt_pos_height=64,
            vt_pos_width=64,
            mm_merge_kernel=2,
            mla_layers=mla,
        )

    @staticmethod
    def mini_golden() -> "K31PackGeometry":
        return K31PackGeometry(
            name="mini_golden",
            vocab_size=1024,
            hidden_size=512,
            intermediate_size=1024,
            num_hidden_layers=8,
            first_k_dense_replace=1,
            kda_num_heads=16,
            kda_head_dim=32,
            kda_forget_rank=32,
            mla_num_heads=16,
            q_lora_rank=128,
            kv_lora_rank=64,
            qk_nope_head_dim=32,
            qk_rope_head_dim=16,
            v_head_dim=32,
            dsa_index_num_heads=16,
            dsa_index_head_dim=32,
            num_experts=32,
            moe_intermediate_size=128,
            shared_intermediate_size=512,
            routed_expert_hidden_size=256,
            has_vision=True,
            vt_num_hidden_layers=2,
            vt_hidden_size=128,
            vt_intermediate_size=512,
            vt_qkv_hidden_size=256,
            vt_patch_size=14,
            vt_pos_height=8,
            vt_pos_width=8,
            mm_merge_kernel=2,
            mla_layers=(2, 6, 7),
        )

    @staticmethod
    def micro_16rank() -> "K31PackGeometry":
        return K31PackGeometry(
            name="micro_16rank",
            vocab_size=512,
            hidden_size=128,
            intermediate_size=256,
            num_hidden_layers=11,
            first_k_dense_replace=1,
            kda_num_heads=16,
            kda_head_dim=16,
            kda_forget_rank=16,
            mla_num_heads=16,
            q_lora_rank=64,
            kv_lora_rank=64,
            qk_nope_head_dim=16,
            qk_rope_head_dim=16,
            v_head_dim=16,
            dsa_index_num_heads=16,
            dsa_index_head_dim=32,
            num_experts=16,
            moe_intermediate_size=64,
            shared_intermediate_size=128,
            routed_expert_hidden_size=64,
            has_vision=True,
            vt_num_hidden_layers=2,
            vt_hidden_size=64,
            vt_intermediate_size=256,
            vt_qkv_hidden_size=128,
            vt_patch_size=4,
            vt_pos_height=4,
            vt_pos_width=4,
            mm_merge_kernel=2,
            mla_layers=(1, 2, 4, 5, 7, 8, 9, 10),
        )

    @staticmethod
    def from_config_json(cfg_path: Path) -> "K31PackGeometry":
        raw = json.loads(cfg_path.read_text(encoding="utf-8"))
        if "preset" in raw:
            preset = raw["preset"]
            if preset == "mini_golden":
                return K31PackGeometry.mini_golden()
            if preset == "micro_16rank":
                return K31PackGeometry.micro_16rank()
        tc = raw.get("text_config", raw)
        vc = raw.get("vision_config", {})
        la = tc.get("linear_attn_config", {})
        dc = tc.get("dsa_config", {})
        full_1idx = tc.get("full_attn_layers") or la.get("full_attn_layers")
        num_layers = int(tc["num_hidden_layers"])
        if full_1idx:
            mla = tuple(int(x) - 1 for x in full_1idx)
        else:
            mla = tuple(l for l in range(num_layers) if (l % 4 == 3) or (l == num_layers - 1))
        moe_inter = int(tc["moe_intermediate_size"])
        n_sh = int(tc.get("num_shared_experts", 2))
        return K31PackGeometry(
            name=str(raw.get("model_type", "kimi_k31")),
            vocab_size=int(tc["vocab_size"]),
            hidden_size=int(tc["hidden_size"]),
            intermediate_size=int(tc["intermediate_size"]),
            num_hidden_layers=num_layers,
            first_k_dense_replace=int(tc.get("first_k_dense_replace", 1)),
            kda_num_heads=int(la.get("num_heads", tc["num_attention_heads"])),
            kda_head_dim=int(la.get("head_dim", 128)),
            kda_forget_rank=int(la.get("forget_rank", 128)),
            mla_num_heads=int(tc["num_attention_heads"]),
            q_lora_rank=int(tc["q_lora_rank"]),
            kv_lora_rank=int(tc["kv_lora_rank"]),
            qk_nope_head_dim=int(tc["qk_nope_head_dim"]),
            qk_rope_head_dim=int(tc["qk_rope_head_dim"]),
            v_head_dim=int(tc["v_head_dim"]),
            dsa_index_num_heads=int(dc.get("index_num_heads", 32)),
            dsa_index_head_dim=int(dc.get("index_head_dim", 128)),
            num_experts=int(tc["num_experts"]),
            moe_intermediate_size=moe_inter,
            shared_intermediate_size=int(tc.get("shared_intermediate_size", n_sh * moe_inter)),
            routed_expert_hidden_size=int(tc["routed_expert_hidden_size"]),
            has_vision=bool(vc),
            vt_num_hidden_layers=int(vc.get("vt_num_hidden_layers", 27)),
            vt_hidden_size=int(vc.get("vt_hidden_size", 1024)),
            vt_intermediate_size=int(vc.get("vt_intermediate_size", 4096)),
            vt_qkv_hidden_size=int(vc.get("qkv_hidden_size", 1536)),
            vt_patch_size=int(vc.get("patch_size", 14)),
            vt_pos_height=int(vc.get("init_pos_emb_height", 64)),
            vt_pos_width=int(vc.get("init_pos_emb_width", 64)),
            mm_merge_kernel=int(vc.get("merge_kernel_size", [2, 2])[0]),
            mla_layers=mla,
        )


# ============================================================================
# 2. Canonical Tensor Classifier & Sharding Rule Table (All 65 Patterns!)
# ============================================================================

_LAYER_RE = re.compile(r"^language_model\.model\.layers\.(\d+)\.(.+)$")
_EXPERT_RE = re.compile(r"^block_sparse_moe\.experts\.(\d+)\.(w1|w2|w3)\.(weight_packed|weight_scale)$")
_VIT_BLK_RE = re.compile(r"^vision_tower\.encoder\.blocks\.(\d+)\.(.+)$")

_TP_ROW_SUFFIXES = {
    "self_attn.q_proj.weight",
    "self_attn.k_proj.weight",
    "self_attn.v_proj.weight",
    "self_attn.g_proj.weight",
    "self_attn.q_conv1d.weight",
    "self_attn.k_conv1d.weight",
    "self_attn.v_conv1d.weight",
    "self_attn.f_a_proj.weight",
    "self_attn.f_b_proj.weight",
    "self_attn.b_proj.weight",
    "self_attn.A_log",
    "self_attn.dt_bias",
    "self_attn.q_a_proj.weight",
    "self_attn.q_b_proj.weight",
    "self_attn.kv_b_proj.weight",
    "self_attn.indexer.wq_b.weight",
    "mlp.gate_proj.weight",
    "mlp.up_proj.weight",
    "block_sparse_moe.routed_expert_down_proj.weight",
    "block_sparse_moe.shared_experts.gate_proj.weight",
    "block_sparse_moe.shared_experts.up_proj.weight",
}

_TP_COL_SUFFIXES = {
    "self_attn.o_proj.weight",
    "mlp.down_proj.weight",
    "block_sparse_moe.routed_expert_up_proj.weight",
    "block_sparse_moe.shared_experts.down_proj.weight",
}


def map_st_dtype(st_dtype: str) -> int:
    if st_dtype == "BF16":
        return sp.S16_DTYPE_BF16
    if st_dtype == "F32":
        return sp.S16_DTYPE_F32
    if st_dtype == "I32":
        return sp.S16_DTYPE_I32
    if st_dtype == "F8_E4M3":
        return sp.S16_DTYPE_FP8_E4M3
    if st_dtype == "U8":
        return sp.S16_DTYPE_U8_RAW
    raise ValueError(f"Unsupported SafeTensors dtype: {st_dtype}")


def classify_non_expert_tensor(name: str, geom: K31PackGeometry) -> Tuple[int, int, str]:
    """Returns (section, layer_idx, shard_mode in {'REPL', 'TP_ROW', 'TP_COL'})."""
    if name == "language_model.model.embed_tokens.weight":
        return sp.S16_SEC_EMBED, -1, "TP_ROW"
    if name == "language_model.lm_head.weight":
        return sp.S16_SEC_LM_HEAD, -1, "TP_ROW"
    if name in (
        "language_model.model.output_attn_res_norm.weight",
        "language_model.model.output_attn_res_proj.weight",
        "language_model.model.norm.weight",
    ):
        return sp.S16_SEC_NORM_ATTNRES, -1, "REPL"
    if name.startswith("mm_projector."):
        return sp.S16_SEC_MM_PROJECTOR, -1, "REPL"
    if name.startswith("vision_tower."):
        m_vb = _VIT_BLK_RE.match(name)
        b_idx = int(m_vb.group(1)) if m_vb else -1
        return sp.S16_SEC_VISION_VIT, b_idx, "REPL"

    m = _LAYER_RE.match(name)
    if not m:
        raise ValueError(f"Unrecognized Kimi K3.1 Pro tensor name: {name}")
    layer_idx = int(m.group(1))
    suffix = m.group(2)

    if suffix in (
        "input_layernorm.weight",
        "post_attention_layernorm.weight",
        "self_attention_res_norm.weight",
        "self_attention_res_proj.weight",
        "mlp_res_norm.weight",
        "mlp_res_proj.weight",
    ):
        sec = sp.S16_SEC_NORM_ATTNRES
    elif suffix.startswith("self_attn.indexer."):
        sec = sp.S16_SEC_ATTN_DSA_INDEXER
    elif suffix.startswith("self_attn."):
        sec = sp.S16_SEC_ATTN_MLA if geom.is_mla_layer(layer_idx) else sp.S16_SEC_ATTN_KDA
    elif suffix.startswith("mlp."):
        sec = sp.S16_SEC_MLP_DENSE
    elif suffix.startswith("block_sparse_moe.shared_experts."):
        sec = sp.S16_SEC_MOE_SHARED
    elif suffix.startswith("block_sparse_moe."):
        sec = sp.S16_SEC_MOE_ROUTER_LATENT
    else:
        raise ValueError(f"Unrecognized layer suffix: {suffix}")

    if suffix in _TP_ROW_SUFFIXES:
        mode = "TP_ROW"
    elif suffix in _TP_COL_SUFFIXES:
        mode = "TP_COL"
    else:
        mode = "REPL"
    return sec, layer_idx, mode


# ============================================================================
# 3. Synthetic Multi-Shard SafeTensors Fixture Generator (for Standalone Tests!)
# ============================================================================


def _f32_to_bf16_rne_u16(val: float) -> int:
    (u,) = struct.unpack("<I", struct.pack("<f", val))
    if ((u & 0x7F800000) == 0x7F800000) and ((u & 0x007FFFFF) != 0):
        return ((u >> 16) | 0x0040) & 0xFFFF
    lsb = (u >> 16) & 1
    return ((u + 0x7FFF + lsb) >> 16) & 0xFFFF


def _det_bf16_bytes(seed_str: str, count: int, scale: float = 0.05, bias: float = 0.0) -> bytes:
    h = hashlib.sha256(seed_str.encode("utf-8")).digest()
    out = bytearray(count * 2)
    for i in range(count):
        b0 = h[(2 * i) % 32]
        b1 = h[(2 * i + 1 + (i // 16)) % 32]
        raw = (((b0 << 8) | b1) ^ ((i * 2654435761) & 0xFFFF)) & 0xFFFF
        val = bias + ((raw / 65535.0) * 2.0 - 1.0) * scale
        u16 = _f32_to_bf16_rne_u16(val)
        out[2 * i] = u16 & 0xFF
        out[2 * i + 1] = (u16 >> 8) & 0xFF
    return bytes(out)


def _det_f32_bytes(seed_str: str, count: int, scale: float = 0.05, bias: float = 0.0) -> bytes:
    h = hashlib.sha256(seed_str.encode("utf-8")).digest()
    vals = []
    for i in range(count):
        b = h[i % 32] ^ ((i * 97) & 0xFF)
        vals.append(bias + ((b / 255.0) * 2.0 - 1.0) * scale)
    return struct.pack(f"<{count}f", *vals)


def _det_mxfp4_packed_and_scale(seed_str: str, rows: int, cols: int) -> Tuple[bytes, bytes]:
    assert cols % 32 == 0
    h = hashlib.sha256(seed_str.encode("utf-8")).digest()
    pk_cols = cols // 2
    sc_cols = cols // 32
    pk = bytearray(rows * pk_cols)
    sc = bytearray(rows * sc_cols)
    for r in range(rows):
        base_exp = 123 + (h[r % 32] & 1)
        for kb in range(sc_cols):
            # Span <= 1 across row -> exercises Hybrid Mode-1 & InlineW2ScaleDesc!
            sc[r * sc_cols + kb] = base_exp + ((r + kb) & 1)
        for j in range(pk_cols):
            nib0 = (h[(r + j) % 32] + j) & 0x07
            nib1 = ((h[(r + j + 7) % 32] >> 3) + r) & 0x0F
            pk[r * pk_cols + j] = nib0 | (nib1 << 4)
    return bytes(pk), bytes(sc)


def generate_synthetic_k31_safetensors(out_dir: Path, geom: K31PackGeometry) -> Path:
    """Generates a multi-shard SafeTensors checkpoint + model.safetensors.index.json + config.json."""
    out_dir.mkdir(parents=True, exist_ok=True)
    H = geom.hidden_size
    V = geom.vocab_size
    weight_map: Dict[str, str] = {}
    total_size = 0
    num_shards = geom.num_hidden_layers + (3 if geom.has_vision else 1)

    def shard_filename(idx1: int) -> str:
        return f"model-{idx1:05d}-of-{num_shards:05d}.safetensors"

    # Shards 1..L: one decoder layer per shard (mirrors real 96-shard DERISKED-v2 layout!)
    for l in range(geom.num_hidden_layers):
        sname = shard_filename(l + 1)
        tensors: List[Tuple[str, str, Sequence[int], bytes]] = []

        def add(nm: str, dt: str, shp: Sequence[int], raw: bytes) -> None:
            nonlocal total_size
            tensors.append((nm, dt, shp, raw))
            weight_map[nm] = sname
            total_size += len(raw)

        pfx = f"language_model.model.layers.{l}"
        add(f"{pfx}.input_layernorm.weight", "BF16", (H,), _det_bf16_bytes(f"ln_in_{l}", H, 0.05, 1.0))
        add(f"{pfx}.post_attention_layernorm.weight", "BF16", (H,), _det_bf16_bytes(f"ln_pa_{l}", H, 0.05, 1.0))
        add(f"{pfx}.self_attention_res_norm.weight", "BF16", (H,), _det_bf16_bytes(f"srn_{l}", H, 0.05, 1.0))
        add(f"{pfx}.self_attention_res_proj.weight", "BF16", (1, H), _det_bf16_bytes(f"srp_{l}", H, 0.05))
        add(f"{pfx}.mlp_res_norm.weight", "BF16", (H,), _det_bf16_bytes(f"mrn_{l}", H, 0.05, 1.0))
        add(f"{pfx}.mlp_res_proj.weight", "BF16", (1, H), _det_bf16_bytes(f"mrp_{l}", H, 0.05))

        if not geom.is_mla_layer(l):
            P = geom.kda_num_heads * geom.kda_head_dim
            Rf = geom.kda_forget_rank
            add(f"{pfx}.self_attn.q_proj.weight", "BF16", (P, H), _det_bf16_bytes(f"kq_{l}", P * H))
            add(f"{pfx}.self_attn.k_proj.weight", "BF16", (P, H), _det_bf16_bytes(f"kk_{l}", P * H))
            add(f"{pfx}.self_attn.v_proj.weight", "BF16", (P, H), _det_bf16_bytes(f"kv_{l}", P * H))
            add(f"{pfx}.self_attn.g_proj.weight", "BF16", (P, H), _det_bf16_bytes(f"kg_{l}", P * H))
            add(f"{pfx}.self_attn.o_proj.weight", "BF16", (H, P), _det_bf16_bytes(f"ko_{l}", H * P))
            add(f"{pfx}.self_attn.q_conv1d.weight", "F32", (P, 1, 4), _det_f32_bytes(f"kqc_{l}", P * 4, 0.1, 0.25))
            add(f"{pfx}.self_attn.k_conv1d.weight", "F32", (P, 1, 4), _det_f32_bytes(f"kkc_{l}", P * 4, 0.1, 0.25))
            add(f"{pfx}.self_attn.v_conv1d.weight", "F32", (P, 1, 4), _det_f32_bytes(f"kvc_{l}", P * 4, 0.1, 0.25))
            add(f"{pfx}.self_attn.f_a_proj.weight", "BF16", (Rf, H), _det_bf16_bytes(f"kfa_{l}", Rf * H))
            add(f"{pfx}.self_attn.f_b_proj.weight", "BF16", (P, Rf), _det_bf16_bytes(f"kfb_{l}", P * Rf))
            add(f"{pfx}.self_attn.b_proj.weight", "BF16", (geom.kda_num_heads, H), _det_bf16_bytes(f"kb_{l}", geom.kda_num_heads * H))
            add(f"{pfx}.self_attn.A_log", "F32", (geom.kda_num_heads,), _det_f32_bytes(f"kal_{l}", geom.kda_num_heads, 0.2, -1.0))
            add(f"{pfx}.self_attn.dt_bias", "F32", (P,), _det_f32_bytes(f"kdt_{l}", P, 0.2, -0.5))
            add(f"{pfx}.self_attn.o_norm.weight", "BF16", (geom.kda_head_dim,), _det_bf16_bytes(f"kon_{l}", geom.kda_head_dim, 0.05, 1.0))
        else:
            Rq = geom.q_lora_rank
            Rkv = geom.kv_lora_rank
            Dqk = geom.qk_nope_head_dim + geom.qk_rope_head_dim
            Dkvb = geom.qk_nope_head_dim + geom.v_head_dim
            Odim = geom.mla_num_heads * geom.v_head_dim
            Qidx = geom.dsa_index_num_heads * geom.dsa_index_head_dim
            Didx = geom.dsa_index_head_dim
            add(f"{pfx}.self_attn.q_a_proj.weight", "BF16", (Rq, H), _det_bf16_bytes(f"mqa_{l}", Rq * H))
            add(f"{pfx}.self_attn.q_a_layernorm.weight", "BF16", (Rq,), _det_bf16_bytes(f"mqln_{l}", Rq, 0.05, 1.0))
            add(f"{pfx}.self_attn.q_b_proj.weight", "BF16", (geom.mla_num_heads * Dqk, Rq), _det_bf16_bytes(f"mqb_{l}", geom.mla_num_heads * Dqk * Rq))
            add(f"{pfx}.self_attn.kv_a_proj_with_mqa.weight", "BF16", (Rkv + geom.qk_rope_head_dim, H), _det_bf16_bytes(f"mkva_{l}", (Rkv + geom.qk_rope_head_dim) * H))
            add(f"{pfx}.self_attn.kv_a_layernorm.weight", "BF16", (Rkv,), _det_bf16_bytes(f"mkvln_{l}", Rkv, 0.05, 1.0))
            add(f"{pfx}.self_attn.kv_b_proj.weight", "BF16", (geom.mla_num_heads * Dkvb, Rkv), _det_bf16_bytes(f"mkvb_{l}", geom.mla_num_heads * Dkvb * Rkv))
            add(f"{pfx}.self_attn.g_proj.weight", "BF16", (Odim, H), _det_bf16_bytes(f"mg_{l}", Odim * H))
            add(f"{pfx}.self_attn.o_proj.weight", "BF16", (H, Odim), _det_bf16_bytes(f"mo_{l}", H * Odim))
            add(f"{pfx}.self_attn.indexer.wq_b.weight", "BF16", (Qidx, Rq), _det_bf16_bytes(f"dwq_{l}", Qidx * Rq))
            add(f"{pfx}.self_attn.indexer.wk.weight", "BF16", (Didx, H), _det_bf16_bytes(f"dwk_{l}", Didx * H))
            add(f"{pfx}.self_attn.indexer.weights_proj.weight", "BF16", (geom.dsa_index_num_heads, H), _det_bf16_bytes(f"dwp_{l}", geom.dsa_index_num_heads * H))
            add(f"{pfx}.self_attn.indexer.k_norm.weight", "F32", (Didx,), _det_f32_bytes(f"dknw_{l}", Didx, 0.05, 1.0))
            add(f"{pfx}.self_attn.indexer.k_norm.bias", "F32", (Didx,), _det_f32_bytes(f"dknb_{l}", Didx, 0.02, 0.0))

        if l < geom.first_k_dense_replace:
            I = geom.intermediate_size
            add(f"{pfx}.mlp.gate_proj.weight", "BF16", (I, H), _det_bf16_bytes(f"dg_{l}", I * H))
            add(f"{pfx}.mlp.up_proj.weight", "BF16", (I, H), _det_bf16_bytes(f"du_{l}", I * H))
            add(f"{pfx}.mlp.down_proj.weight", "BF16", (H, I), _det_bf16_bytes(f"dd_{l}", H * I))
        else:
            E = geom.num_experts
            Hlat = geom.routed_expert_hidden_size
            Imoe = geom.moe_intermediate_size
            Ish = geom.shared_intermediate_size
            add(f"{pfx}.block_sparse_moe.gate.weight", "BF16", (E, H), _det_bf16_bytes(f"rg_{l}", E * H))
            add(f"{pfx}.block_sparse_moe.gate.e_score_correction_bias", "F32", (E,), _det_f32_bytes(f"rb_{l}", E, 0.03))
            add(f"{pfx}.block_sparse_moe.routed_expert_down_proj.weight", "BF16", (Hlat, H), _det_bf16_bytes(f"rdn_{l}", Hlat * H))
            add(f"{pfx}.block_sparse_moe.routed_expert_norm.weight", "BF16", (Hlat,), _det_bf16_bytes(f"rnm_{l}", Hlat, 0.05, 1.0))
            add(f"{pfx}.block_sparse_moe.routed_expert_up_proj.weight", "BF16", (H, Hlat), _det_bf16_bytes(f"rup_{l}", H * Hlat))
            add(f"{pfx}.block_sparse_moe.shared_experts.gate_proj.weight", "BF16", (Ish, H), _det_bf16_bytes(f"sg_{l}", Ish * H))
            add(f"{pfx}.block_sparse_moe.shared_experts.up_proj.weight", "BF16", (Ish, H), _det_bf16_bytes(f"su_{l}", Ish * H))
            add(f"{pfx}.block_sparse_moe.shared_experts.down_proj.weight", "BF16", (H, Ish), _det_bf16_bytes(f"sd_{l}", H * Ish))
            for e in range(E):
                w1_p, w1_s = _det_mxfp4_packed_and_scale(f"w1_{l}_{e}", Imoe, Hlat)
                w3_p, w3_s = _det_mxfp4_packed_and_scale(f"w3_{l}_{e}", Imoe, Hlat)
                w2_p, w2_s = _det_mxfp4_packed_and_scale(f"w2_{l}_{e}", Hlat, Imoe)
                add(f"{pfx}.block_sparse_moe.experts.{e}.w1.weight_packed", "U8", (Imoe, Hlat // 2), w1_p)
                add(f"{pfx}.block_sparse_moe.experts.{e}.w1.weight_scale", "U8", (Imoe, Hlat // 32), w1_s)
                add(f"{pfx}.block_sparse_moe.experts.{e}.w3.weight_packed", "U8", (Imoe, Hlat // 2), w3_p)
                add(f"{pfx}.block_sparse_moe.experts.{e}.w3.weight_scale", "U8", (Imoe, Hlat // 32), w3_s)
                add(f"{pfx}.block_sparse_moe.experts.{e}.w2.weight_packed", "U8", (Hlat, Imoe // 2), w2_p)
                add(f"{pfx}.block_sparse_moe.experts.{e}.w2.weight_scale", "U8", (Hlat, Imoe // 32), w2_s)

        sp.write_safetensors_file(out_dir / sname, tensors)

    # Embed / Final Norm / LM Head shard
    s_head = shard_filename(geom.num_hidden_layers + 1)
    head_tensors: List[Tuple[str, str, Sequence[int], bytes]] = [
        ("language_model.model.embed_tokens.weight", "BF16", (V, H), _det_bf16_bytes("emb", V * H)),
        ("language_model.model.output_attn_res_norm.weight", "BF16", (H,), _det_bf16_bytes("orn", H, 0.05, 1.0)),
        ("language_model.model.output_attn_res_proj.weight", "BF16", (1, H), _det_bf16_bytes("orp", H, 0.05)),
        ("language_model.model.norm.weight", "BF16", (H,), _det_bf16_bytes("fn", H, 0.05, 1.0)),
        ("language_model.lm_head.weight", "BF16", (V, H), _det_bf16_bytes("lmh", V * H)),
    ]
    for nm, _, _, raw in head_tensors:
        weight_map[nm] = s_head
        total_size += len(raw)
    sp.write_safetensors_file(out_dir / s_head, head_tensors)

    if geom.has_vision:
        s_mm = shard_filename(geom.num_hidden_layers + 2)
        Dmm = geom.vt_hidden_size * geom.mm_merge_kernel * geom.mm_merge_kernel
        mm_tensors: List[Tuple[str, str, Sequence[int], bytes]] = [
            ("mm_projector.proj.0.weight", "BF16", (Dmm, Dmm), _det_bf16_bytes("mmp0", Dmm * Dmm)),
            ("mm_projector.proj.2.weight", "BF16", (H, Dmm), _det_bf16_bytes("mmp2", H * Dmm)),
            ("mm_projector.post_norm.weight", "BF16", (H,), _det_bf16_bytes("mmpn", H, 0.05, 1.0)),
        ]
        for nm, _, _, raw in mm_tensors:
            weight_map[nm] = s_mm
            total_size += len(raw)
        sp.write_safetensors_file(out_dir / s_mm, mm_tensors)

        s_vit = shard_filename(geom.num_hidden_layers + 3)
        Dvt = geom.vt_hidden_size
        Ivt = geom.vt_intermediate_size
        Qvt = geom.vt_qkv_hidden_size
        P = geom.vt_patch_size
        vit_tensors: List[Tuple[str, str, Sequence[int], bytes]] = [
            ("vision_tower.patch_embed.proj.weight", "BF16", (Dvt, 3, P, P), _det_bf16_bytes("vpp", Dvt * 3 * P * P)),
            ("vision_tower.patch_embed.pos_emb.weight", "BF16", (geom.vt_pos_height, geom.vt_pos_width, Dvt), _det_bf16_bytes("vpe", geom.vt_pos_height * geom.vt_pos_width * Dvt)),
            ("vision_tower.encoder.final_layernorm.weight", "BF16", (Dvt,), _det_bf16_bytes("vfln", Dvt, 0.05, 1.0)),
        ]
        for b in range(geom.vt_num_hidden_layers):
            bpfx = f"vision_tower.encoder.blocks.{b}"
            vit_tensors.extend([
                (f"{bpfx}.norm0.weight", "BF16", (Dvt,), _det_bf16_bytes(f"vn0_{b}", Dvt, 0.05, 1.0)),
                (f"{bpfx}.norm1.weight", "BF16", (Dvt,), _det_bf16_bytes(f"vn1_{b}", Dvt, 0.05, 1.0)),
                (f"{bpfx}.wqkv.weight", "BF16", (3 * Qvt, Dvt), _det_bf16_bytes(f"vwqkv_{b}", 3 * Qvt * Dvt)),
                (f"{bpfx}.wo.weight", "BF16", (Dvt, Qvt), _det_bf16_bytes(f"vwo_{b}", Dvt * Qvt)),
                (f"{bpfx}.mlp.fc0.weight", "BF16", (Ivt, Dvt), _det_bf16_bytes(f"vfc0_{b}", Ivt * Dvt)),
                (f"{bpfx}.mlp.fc1.weight", "BF16", (Dvt, Ivt), _det_bf16_bytes(f"vfc1_{b}", Dvt * Ivt)),
            ])
        for nm, _, _, raw in vit_tensors:
            weight_map[nm] = s_vit
            total_size += len(raw)
        sp.write_safetensors_file(out_dir / s_vit, vit_tensors)

    index_obj = {"metadata": {"total_size": total_size}, "weight_map": weight_map}
    (out_dir / "model.safetensors.index.json").write_text(json.dumps(index_obj, indent=2), encoding="utf-8")
    (out_dir / "config.json").write_text(json.dumps({"preset": geom.name}, indent=2), encoding="utf-8")
    return out_dir


# ============================================================================
# 4. SafeTensors Checkpoint -> N-Rank .s16p Packer Engine
# ============================================================================


def pack_kimi_k31_checkpoint(
    checkpoint_dir: Path,
    output_dir: Path,
    world_size: int = 16,
    ep_size: int = 16,
    moe_tp_size: int = 1,
    ranks_to_emit: Optional[Sequence[int]] = None,
    stack_w13: bool = True,
    swizzle_sfatom: bool = True,
    hybrid_scales: bool = True,
    inline_w2_desc: bool = False,
    include_vision: bool = True,
    min_free_disk_bytes: int = sp.S16_SPARK00_FREE_ROOT_GUARD_BYTES,
    prefix: str = "kimi_k31",
) -> List[Path]:
    if world_size < 1 or ep_size < 1 or moe_tp_size < 1 or (ep_size * moe_tp_size) != world_size:
        raise ValueError(f"Invalid world_size={world_size} vs ep_size={ep_size} * moe_tp_size={moe_tp_size}")

    if min_free_disk_bytes > 0:
        sp.check_root_disk_guard(output_dir, min_free_disk_bytes)

    cfg_path = checkpoint_dir / "config.json"
    geom = K31PackGeometry.from_config_json(cfg_path) if cfg_path.exists() else K31PackGeometry.kimi_k31_pro()

    idx_path = checkpoint_dir / "model.safetensors.index.json"
    if idx_path.exists():
        idx_data = json.loads(idx_path.read_text(encoding="utf-8"))
        weight_map: Dict[str, str] = idx_data["weight_map"]
        ckpt_sha = hashlib.sha256(idx_path.read_bytes()).digest()
    else:
        single = checkpoint_dir / "model.safetensors"
        if not single.exists():
            raise FileNotFoundError(f"No model.safetensors.index.json or model.safetensors in {checkpoint_dir}")
        with sp.SafeTensorsFile(single) as st:
            weight_map = {k: "model.safetensors" for k in st.tensors}
        ckpt_sha = hashlib.sha256(json.dumps(sorted(weight_map.keys())).encode("utf-8")).digest()

    target_ranks = list(range(world_size)) if ranks_to_emit is None else [int(r) for r in ranks_to_emit]
    pack_flags = 0
    if swizzle_sfatom:
        pack_flags |= sp.S16_PACK_FLAG_SFATOM_SWIZZLED
    if stack_w13:
        pack_flags |= sp.S16_PACK_FLAG_W13_STACKED
    if hybrid_scales:
        pack_flags |= sp.S16_PACK_FLAG_HYBRID_SCALES
    if include_vision and geom.has_vision:
        pack_flags |= sp.S16_PACK_FLAG_HAS_VISION
    if world_size == 16:
        pack_flags |= sp.S16_PACK_FLAG_OWNER_CACHE_8

    writers: Dict[int, sp.S16PackWriter] = {}
    for r in target_ranks:
        writers[r] = sp.S16PackWriter(
            world_size=world_size,
            rank=r,
            ep_size=ep_size,
            ep_rank=r // moe_tp_size,
            moe_tp_size=moe_tp_size,
            moe_tp_rank=r % moe_tp_size,
            num_layers=geom.num_hidden_layers,
            hidden_size=geom.hidden_size,
            num_experts=geom.num_experts,
            pack_flags=pack_flags,
            checkpoint_sha256=ckpt_sha,
        )

    # Group tensor names by shard file so each SafeTensors shard is opened & unmapped ONCE!
    by_shard: Dict[str, List[str]] = {}
    for tname, sfile in weight_map.items():
        if (not include_vision) and (tname.startswith("vision_tower.") or tname.startswith("mm_projector.")):
            continue
        by_shard.setdefault(sfile, []).append(tname)

    experts_per_ep = geom.num_experts // ep_size

    for sfile in sorted(by_shard.keys()):
        names_in_shard = sorted(by_shard[sfile])
        with sp.SafeTensorsFile(checkpoint_dir / sfile) as st:
            # Buffer routed expert components per (layer, expert) inside this shard for w13 stacking
            expert_parts: Dict[Tuple[int, int], Dict[str, Tuple[sp.SafeTensorInfo, bytes]]] = {}

            for tname in names_in_shard:
                m_layer = _LAYER_RE.match(tname)
                if m_layer:
                    m_exp = _EXPERT_RE.match(m_layer.group(2))
                    if m_exp:
                        l_idx = int(m_layer.group(1))
                        e_idx = int(m_exp.group(1))
                        key = f"{m_exp.group(2)}.{m_exp.group(3)}"
                        expert_parts.setdefault((l_idx, e_idx), {})[key] = st.read_tensor_bytes(tname)
                        continue

                # Non-routed tensor: slice/replicate across target_ranks
                info, raw = st.read_tensor_bytes(tname)
                elem_b = sp.SAFETENSORS_DTYPE_BYTES[info.dtype]
                dt = map_st_dtype(info.dtype)
                sec, layer_idx, mode = classify_non_expert_tensor(tname, geom)
                ndim = len(info.shape)
                g0 = info.shape[0]
                g1 = math.prod(info.shape[1:]) if ndim > 1 else 1

                for r in target_ranks:
                    if world_size == 1 or mode == "REPL":
                        writers[r].add_tensor(
                            name=tname,
                            dtype=dt,
                            section=sec,
                            layer_idx=layer_idx,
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
                        row_bytes = g1 * elem_b
                        sliced = sp.slice_2d_rows(raw, g0, row_bytes, r * loc_r, loc_r)
                        loc_shape = (loc_r,) + info.shape[1:]
                        writers[r].add_tensor(
                            name=tname,
                            dtype=dt,
                            section=sec,
                            layer_idx=layer_idx,
                            expert_idx=-1,
                            ndim=ndim,
                            shape=loc_shape,
                            global_shape=(g0, g1),
                            flags=sp.S16_TENSOR_FLAG_TP_ROW_SHARD,
                            payload=sliced,
                        )
                    elif mode == "TP_COL":
                        assert ndim == 2 and info.shape[1] % world_size == 0
                        loc_c = info.shape[1] // world_size
                        sliced = sp.slice_2d_cols(
                            raw,
                            g0,
                            info.shape[1] * elem_b,
                            r * loc_c * elem_b,
                            loc_c * elem_b,
                        )
                        writers[r].add_tensor(
                            name=tname,
                            dtype=dt,
                            section=sec,
                            layer_idx=layer_idx,
                            expert_idx=-1,
                            ndim=2,
                            shape=(g0, loc_c),
                            global_shape=(g0, info.shape[1]),
                            flags=sp.S16_TENSOR_FLAG_TP_COL_SHARD,
                            payload=sliced,
                        )

            # Process routed MXFP4 experts buffered in this shard
            for (l_idx, e_idx) in sorted(expert_parts.keys()):
                parts = expert_parts[(l_idx, e_idx)]
                owner_ep = e_idx // experts_per_ep

                w1_info, w1_pk = parts["w1.weight_packed"]
                s1_info, w1_sc = parts["w1.weight_scale"]
                w3_info, w3_pk = parts["w3.weight_packed"]
                s3_info, w3_sc = parts["w3.weight_scale"]
                w2_info, w2_pk = parts["w2.weight_packed"]
                s2_info, w2_sc = parts["w2.weight_scale"]

                Imoe, hlat_pk = w1_info.shape
                hlat_sc = s1_info.shape[1]
                Hlat, imoe_pk = w2_info.shape
                imoe_sc = s2_info.shape[1]
                assert Imoe % moe_tp_size == 0
                imoe_loc = Imoe // moe_tp_size
                imoe_pk_loc = imoe_pk // moe_tp_size
                imoe_sc_loc = imoe_sc // moe_tp_size

                for r in target_ranks:
                    if (r // moe_tp_size) != owner_ep:
                        continue
                    mtp_r = r % moe_tp_size
                    base_w13_f = sp.S16_TENSOR_FLAG_EP_SHARD if ep_size > 1 else sp.S16_TENSOR_FLAG_REPLICATED
                    base_w2_f = base_w13_f
                    if moe_tp_size > 1:
                        base_w13_f |= sp.S16_TENSOR_FLAG_TP_ROW_SHARD
                        base_w2_f |= sp.S16_TENSOR_FLAG_TP_COL_SHARD

                    w1_pk_loc = sp.slice_2d_rows(w1_pk, Imoe, hlat_pk, mtp_r * imoe_loc, imoe_loc)
                    w1_sc_loc = sp.slice_2d_rows(w1_sc, Imoe, hlat_sc, mtp_r * imoe_loc, imoe_loc)
                    w3_pk_loc = sp.slice_2d_rows(w3_pk, Imoe, hlat_pk, mtp_r * imoe_loc, imoe_loc)
                    w3_sc_loc = sp.slice_2d_rows(w3_sc, Imoe, hlat_sc, mtp_r * imoe_loc, imoe_loc)
                    w2_pk_loc = sp.slice_2d_cols(w2_pk, Hlat, imoe_pk, mtp_r * imoe_pk_loc, imoe_pk_loc)
                    w2_sc_loc = sp.slice_2d_cols(w2_sc, Hlat, imoe_sc, mtp_r * imoe_sc_loc, imoe_sc_loc)

                    epfx = f"language_model.model.layers.{l_idx}.block_sparse_moe.experts.{e_idx}"
                    if stack_w13:
                        w13_pk_loc = w1_pk_loc + w3_pk_loc
                        w13_sc_loc = w1_sc_loc + w3_sc_loc
                        writers[r].add_tensor(
                            name=f"{epfx}.w13.weight_packed",
                            dtype=sp.S16_DTYPE_MXFP4_E2M1X2,
                            section=sp.S16_SEC_MOE_ROUTED_MXFP4,
                            layer_idx=l_idx,
                            expert_idx=e_idx,
                            ndim=2,
                            shape=(2 * imoe_loc, hlat_pk),
                            global_shape=(2 * Imoe, hlat_pk),
                            flags=base_w13_f,
                            payload=w13_pk_loc,
                        )
                        sdt, sflg, sshp, spay, saux = sp.encode_mxfp4_scale_payload(
                            w13_sc_loc, 2 * imoe_loc, hlat_sc, base_w13_f, swizzle_sfatom, hybrid_scales, False
                        )
                        writers[r].add_tensor(
                            name=f"{epfx}.w13.weight_scale",
                            dtype=sdt,
                            section=sp.S16_SEC_MOE_ROUTED_MXFP4,
                            layer_idx=l_idx,
                            expert_idx=e_idx,
                            ndim=2,
                            shape=sshp[:2],
                            global_shape=(2 * Imoe, hlat_sc),
                            flags=sflg,
                            payload=spay,
                            aux_meta=saux,
                        )
                    else:
                        writers[r].add_tensor(
                            name=f"{epfx}.w1.weight_packed",
                            dtype=sp.S16_DTYPE_MXFP4_E2M1X2,
                            section=sp.S16_SEC_MOE_ROUTED_MXFP4,
                            layer_idx=l_idx,
                            expert_idx=e_idx,
                            ndim=2,
                            shape=(imoe_loc, hlat_pk),
                            global_shape=(Imoe, hlat_pk),
                            flags=base_w13_f,
                            payload=w1_pk_loc,
                        )
                        sdt, sflg, sshp, spay, saux = sp.encode_mxfp4_scale_payload(
                            w1_sc_loc, imoe_loc, hlat_sc, base_w13_f, swizzle_sfatom, hybrid_scales, False
                        )
                        writers[r].add_tensor(
                            name=f"{epfx}.w1.weight_scale",
                            dtype=sdt,
                            section=sp.S16_SEC_MOE_ROUTED_MXFP4,
                            layer_idx=l_idx,
                            expert_idx=e_idx,
                            ndim=2,
                            shape=sshp[:2],
                            global_shape=(Imoe, hlat_sc),
                            flags=sflg,
                            payload=spay,
                            aux_meta=saux,
                        )
                        writers[r].add_tensor(
                            name=f"{epfx}.w3.weight_packed",
                            dtype=sp.S16_DTYPE_MXFP4_E2M1X2,
                            section=sp.S16_SEC_MOE_ROUTED_MXFP4,
                            layer_idx=l_idx,
                            expert_idx=e_idx,
                            ndim=2,
                            shape=(imoe_loc, hlat_pk),
                            global_shape=(Imoe, hlat_pk),
                            flags=base_w13_f,
                            payload=w3_pk_loc,
                        )
                        sdt, sflg, sshp, spay, saux = sp.encode_mxfp4_scale_payload(
                            w3_sc_loc, imoe_loc, hlat_sc, base_w13_f, swizzle_sfatom, hybrid_scales, False
                        )
                        writers[r].add_tensor(
                            name=f"{epfx}.w3.weight_scale",
                            dtype=sdt,
                            section=sp.S16_SEC_MOE_ROUTED_MXFP4,
                            layer_idx=l_idx,
                            expert_idx=e_idx,
                            ndim=2,
                            shape=sshp[:2],
                            global_shape=(Imoe, hlat_sc),
                            flags=sflg,
                            payload=spay,
                            aux_meta=saux,
                        )

                    writers[r].add_tensor(
                        name=f"{epfx}.w2.weight_packed",
                        dtype=sp.S16_DTYPE_MXFP4_E2M1X2,
                        section=sp.S16_SEC_MOE_ROUTED_MXFP4,
                        layer_idx=l_idx,
                        expert_idx=e_idx,
                        ndim=2,
                        shape=(Hlat, imoe_pk_loc),
                        global_shape=(Hlat, imoe_pk),
                        flags=base_w2_f,
                        payload=w2_pk_loc,
                    )
                    sdt, sflg, sshp, spay, saux = sp.encode_mxfp4_scale_payload(
                        w2_sc_loc, Hlat, imoe_sc_loc, base_w2_f, swizzle_sfatom, hybrid_scales, inline_w2_desc
                    )
                    writers[r].add_tensor(
                        name=f"{epfx}.w2.weight_scale",
                        dtype=sdt,
                        section=sp.S16_SEC_MOE_ROUTED_MXFP4,
                        layer_idx=l_idx,
                        expert_idx=e_idx,
                        ndim=2,
                        shape=sshp[:2],
                        global_shape=(Hlat, imoe_sc),
                        flags=sflg,
                        payload=spay,
                        aux_meta=saux,
                    )

    output_dir.mkdir(parents=True, exist_ok=True)
    emitted: List[Path] = []
    for r in target_ranks:
        out_p = output_dir / f"{prefix}_rank{r:02d}.s16p"
        writers[r].write(out_p, min_free_disk_bytes=min_free_disk_bytes)
        emitted.append(out_p)
    return emitted


def main(argv: Optional[Sequence[str]] = None) -> int:
    ap = argparse.ArgumentParser(description="Pack Kimi K3.1 Pro DERISKED-v2 SafeTensors into .s16p shards.")
    ap.add_argument("--checkpoint-dir", type=Path, required=True, help="Input SafeTensors checkpoint directory")
    ap.add_argument("--output-dir", type=Path, required=True, help="Destination directory for .s16p shards")
    ap.add_argument("--world-size", type=int, default=16)
    ap.add_argument("--ep-size", type=int, default=16)
    ap.add_argument("--moe-tp-size", type=int, default=1)
    ap.add_argument("--rank", type=int, default=-1, help="Emit only one rank (default -1 = all ranks)")
    ap.add_argument("--prefix", type=str, default="kimi_k31")
    ap.add_argument("--no-stack-w13", action="store_true", help="Keep w1 and w3 unstacked")
    ap.add_argument("--no-swizzle-sfatom", action="store_true", help="Keep UE8M0 scales row-major")
    ap.add_argument("--no-hybrid-scales", action="store_true", help="Disable lossless 1b/2b hybrid scale stream")
    ap.add_argument("--inline-w2-desc", action="store_true", help="Pack InlineW2ScaleDesc where eligible")
    ap.add_argument("--disable-vision", action="store_true", help="Omit MoonViT3d + PatchMergerMLPV2")
    ap.add_argument("--min-free-gib", type=float, default=16.0, help="Root disk free-space guard in GiB")
    ap.add_argument(
        "--generate-synthetic-safetensors",
        choices=["mini_golden", "micro_16rank"],
        default=None,
        help="Generate synthetic SafeTensors fixture into --checkpoint-dir before packing",
    )
    ap.add_argument("--verify", action="store_true", help="Verify all output .s16p SHA-256 digests")

    args = ap.parse_args(argv)
    if args.generate_synthetic_safetensors == "mini_golden":
        generate_synthetic_k31_safetensors(args.checkpoint_dir, K31PackGeometry.mini_golden())
    elif args.generate_synthetic_safetensors == "micro_16rank":
        generate_synthetic_k31_safetensors(args.checkpoint_dir, K31PackGeometry.micro_16rank())

    ranks = [args.rank] if args.rank >= 0 else None
    min_free_bytes = int(args.min_free_gib * (1 << 30))

    paths = pack_kimi_k31_checkpoint(
        checkpoint_dir=args.checkpoint_dir,
        output_dir=args.output_dir,
        world_size=args.world_size,
        ep_size=args.ep_size,
        moe_tp_size=args.moe_tp_size,
        ranks_to_emit=ranks,
        stack_w13=not args.no_stack_w13,
        swizzle_sfatom=not args.no_swizzle_sfatom,
        hybrid_scales=not args.no_hybrid_scales,
        inline_w2_desc=args.inline_w2_desc,
        include_vision=not args.disable_vision,
        min_free_disk_bytes=min_free_bytes,
        prefix=args.prefix,
    )
    if args.verify:
        digests = set()
        for p in paths:
            hdr, _ = sp.inspect_and_verify_s16p(p)
            digests.add(hdr.layout_digest)
        if len(digests) != 1:
            raise RuntimeError("Cross-rank layout_digest mismatch across .s16p shards!")
    print(f"Packed {len(paths)} .s16p shard(s) into {args.output_dir}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
