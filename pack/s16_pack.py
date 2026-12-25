#!/usr/bin/env python3
"""
s16_pack.py — Pure-stdlib .s16p ("S16PACK1") binary packer, SafeTensors reader/writer,
SfAtom32x4 scale swizzler, Hybrid 1b/2b/raw UE8M0 codec, and spark-00 disk guard.

Matches include/s16_pack.h and include/s16_types.hpp bit-for-bit.
"""

from __future__ import annotations

import hashlib
import json
import mmap
import os
import struct
from dataclasses import dataclass, field
from pathlib import Path
from typing import BinaryIO, Dict, Iterable, List, Optional, Sequence, Tuple

# ============================================================================
# 1. .s16p Layout Constants, Flags, Dtypes & Sections (include/s16_pack.h)
# ============================================================================

S16_PACK_MAGIC = b"S16PACK1"
S16_PACK_VERSION = 1
S16_PACK_HEADER_BYTES = 128
S16_TENSOR_ENTRY_BYTES = 256
S16_PACK_DATA_ALIGN = 65536
S16_PACK_TENSOR_ALIGN = 256
S16_PACK_NAME_CAP = 128

S16_SPARK00_FREE_ROOT_GUARD_BYTES = 16 << 30  # 16 GiB safety margin on spark-00 (~24.4 GiB /)

# S16PackHeader.flags
S16_PACK_FLAG_SFATOM_SWIZZLED = 1 << 0
S16_PACK_FLAG_W13_STACKED = 1 << 1
S16_PACK_FLAG_HYBRID_SCALES = 1 << 2
S16_PACK_FLAG_HAS_DSPARK = 1 << 3
S16_PACK_FLAG_HAS_VISION = 1 << 4
S16_PACK_FLAG_MXFP8_DENSE = 1 << 5
S16_PACK_FLAG_OWNER_CACHE_8 = 1 << 6

# S16TensorEntry.flags
S16_TENSOR_FLAG_REPLICATED = 1 << 0
S16_TENSOR_FLAG_TP_ROW_SHARD = 1 << 1
S16_TENSOR_FLAG_TP_COL_SHARD = 1 << 2
S16_TENSOR_FLAG_EP_SHARD = 1 << 3
S16_TENSOR_FLAG_SFATOM_32X4 = 1 << 4
S16_TENSOR_FLAG_INLINE_W2_DESC = 1 << 5

# s16_dtype_t
S16_DTYPE_INVALID = 0
S16_DTYPE_BF16 = 1
S16_DTYPE_F32 = 2
S16_DTYPE_I32 = 3
S16_DTYPE_U8_RAW = 4
S16_DTYPE_MXFP4_E2M1X2 = 5
S16_DTYPE_UE8M0 = 6
S16_DTYPE_FP8_E4M3 = 7
S16_DTYPE_SCALE_HYBRID = 8
S16_DTYPE_UE8M0_SFATOM = 9

# s16_section_t
S16_SEC_INVALID = 0
S16_SEC_EMBED = 1
S16_SEC_NORM_ATTNRES = 2
S16_SEC_ATTN_KDA = 3
S16_SEC_ATTN_MLA = 4
S16_SEC_ATTN_DSA_INDEXER = 5
S16_SEC_MLP_DENSE = 6
S16_SEC_MOE_ROUTER_LATENT = 7
S16_SEC_MOE_SHARED = 8
S16_SEC_MOE_ROUTED_MXFP4 = 9
S16_SEC_LM_HEAD = 10
S16_SEC_DSPARK = 11
S16_SEC_MM_PROJECTOR = 12
S16_SEC_VISION_VIT = 13

# Exact binary struct formats (128B header, 256B entry)
HEADER_STRUCT = struct.Struct("<8s12I3Q32s2Q")
ENTRY_STRUCT = struct.Struct("<128s2I2i2I4Q2Q2Q32sQ")
assert HEADER_STRUCT.size == S16_PACK_HEADER_BYTES
assert ENTRY_STRUCT.size == S16_TENSOR_ENTRY_BYTES

SAFETENSORS_DTYPE_BYTES: Dict[str, int] = {
    "BF16": 2,
    "F16": 2,
    "F32": 4,
    "I32": 4,
    "U8": 1,
    "I8": 1,
    "F8_E4M3": 1,
}


def align_up(v: int, align: int) -> int:
    return ((v + align - 1) // align) * align


def compute_data_offset(num_tensors: int) -> int:
    dir_end = S16_PACK_HEADER_BYTES + num_tensors * S16_TENSOR_ENTRY_BYTES
    return align_up(dir_end, S16_PACK_DATA_ALIGN)


def check_root_disk_guard(
    target_path: os.PathLike[str] | str,
    min_free_bytes: int = S16_SPARK00_FREE_ROOT_GUARD_BYTES,
) -> int:
    """Checks POSIX statvfs available space to protect spark-00's ~24.4 GiB root disk."""
    p = Path(target_path)
    probe = p if p.exists() else p.parent
    if not probe.exists():
        probe = Path(".")
    st = os.statvfs(str(probe))
    block_sz = st.f_frsize if st.f_frsize > 0 else st.f_bsize
    avail = int(st.f_bavail) * int(block_sz)
    if avail < min_free_bytes:
        raise RuntimeError(
            f"Disk free-space guard tripped on '{probe}': available {avail} B "
            f"< required {min_free_bytes} B (spark-00 24.4 GiB root disk guard)"
        )
    return avail


# ============================================================================
# 2. SfAtom32x4 Swizzler, Hybrid 1b/2b/Raw UE8M0 Codec & InlineW2ScaleDesc
# ============================================================================

SFATOM_WARP_ROWS = 32
SFATOM_ROW_GROUPS = 4
SFATOM_ROWS = 128
SFATOM_K_BLOCKS = 4
SFATOM_BYTES = 512


def sfatom_padded_rows(rows: int) -> int:
    return align_up(rows, SFATOM_ROWS)


def sfatom_padded_k_blocks(k_blocks: int) -> int:
    return align_up(k_blocks, SFATOM_K_BLOCKS)


def sfatom_offset_in_atom(row_in_128: int, k_in_4: int) -> int:
    lane32 = row_in_128 & 31
    r_grp4 = (row_in_128 >> 5) & 3
    k4 = k_in_4 & 3
    return (lane32 * 16) + (r_grp4 * 4) + k4


def sfatom_swizzled_offset(row: int, k_block: int, padded_k_blocks: int) -> int:
    atom_row_idx = row // SFATOM_ROWS
    atom_k_idx = k_block // SFATOM_K_BLOCKS
    k_atoms_per_row = padded_k_blocks // SFATOM_K_BLOCKS
    atom_base = ((atom_row_idx * k_atoms_per_row) + atom_k_idx) * SFATOM_BYTES
    return atom_base + sfatom_offset_in_atom(row % SFATOM_ROWS, k_block % SFATOM_K_BLOCKS)


def sfatom_swizzle_scales(row_major: bytes, rows: int, k_blocks: int) -> bytes:
    assert len(row_major) == rows * k_blocks
    p_rows = sfatom_padded_rows(rows)
    p_k = sfatom_padded_k_blocks(k_blocks)
    dst = bytearray(b"\x7f" * (p_rows * p_k))
    for r in range(rows):
        base = r * k_blocks
        for kb in range(k_blocks):
            dst[sfatom_swizzled_offset(r, kb, p_k)] = row_major[base + kb]
    return bytes(dst)


def sfatom_unswizzle_scales(swizzled: bytes, rows: int, k_blocks: int) -> bytes:
    p_k = sfatom_padded_k_blocks(k_blocks)
    out = bytearray(rows * k_blocks)
    for r in range(rows):
        base = r * k_blocks
        for kb in range(k_blocks):
            out[base + kb] = swizzled[sfatom_swizzled_offset(r, kb, p_k)]
    return bytes(out)


def encode_ue8m0_row_hybrid(row_bytes: bytes) -> bytes:
    """Lossless Hybrid 1b/2b/raw UE8M0 row encoder matching s16::encode_ue8m0_row_hybrid."""
    cols = len(row_bytes)
    if cols == 0:
        return b"\x00"
    if 0xFF in row_bytes:
        return b"\x00" + row_bytes
    min_e = min(row_bytes)
    max_e = max(row_bytes)
    span = max_e - min_e
    if span <= 1:
        payload = bytearray((cols + 7) // 8)
        for c, val in enumerate(row_bytes):
            d = (val - min_e) & 0x01
            payload[c >> 3] |= d << (c & 7)
        return bytes([0x01, min_e]) + bytes(payload)
    if span <= 3:
        payload = bytearray((cols + 3) // 4)
        for c, val in enumerate(row_bytes):
            d = (val - min_e) & 0x03
            payload[c >> 2] |= d << ((c & 3) * 2)
        return bytes([0x02, min_e]) + bytes(payload)
    return b"\x00" + row_bytes


def decode_ue8m0_row_hybrid(stream: memoryview | bytes, offset: int, cols: int) -> Tuple[bytes, int]:
    """Decodes one Hybrid UE8M0 row from stream[offset:], returning (row_bytes, new_offset)."""
    mode = stream[offset]
    if mode == 0x01:
        pbytes = (cols + 7) // 8
        min_e = stream[offset + 1]
        src = stream[offset + 2 : offset + 2 + pbytes]
        if len(src) != pbytes:
            raise ValueError("Truncated Mode-1 hybrid scale row")
        out = bytearray(cols)
        for c in range(cols):
            d = (src[c >> 3] >> (c & 7)) & 0x01
            out[c] = (min_e + d) & 0xFF
        return bytes(out), offset + 2 + pbytes
    if mode == 0x02:
        pbytes = (cols + 3) // 4
        min_e = stream[offset + 1]
        src = stream[offset + 2 : offset + 2 + pbytes]
        if len(src) != pbytes:
            raise ValueError("Truncated Mode-2 hybrid scale row")
        out = bytearray(cols)
        for c in range(cols):
            d = (src[c >> 2] >> ((c & 3) * 2)) & 0x03
            out[c] = (min_e + d) & 0xFF
        return bytes(out), offset + 2 + pbytes
    if mode == 0x00:
        src = stream[offset + 1 : offset + 1 + cols]
        if len(src) != cols:
            raise ValueError("Truncated Mode-0 raw scale row")
        return bytes(src), offset + 1 + cols
    raise ValueError(f"Invalid HybridScaleMode {mode:#x}")


def encode_ue8m0_matrix_hybrid(mat_bytes: bytes, rows: int, cols: int) -> bytes:
    assert len(mat_bytes) == rows * cols
    parts = [encode_ue8m0_row_hybrid(mat_bytes[r * cols : (r + 1) * cols]) for r in range(rows)]
    return b"".join(parts)


def try_pack_inline_w2_row(row_bytes: bytes) -> Optional[int]:
    """Matches s16::InlineW2ScaleDesc::try_pack (Mode 1 <= 22 blocks, Mode 2 <= 11 blocks)."""
    n = len(row_bytes)
    if n == 0 or n > 22 or (0xFF in row_bytes):
        return None
    min_e = min(row_bytes)
    span = max(row_bytes) - min_e
    if span <= 1 and n <= 22:
        payload = 0
        for b, v in enumerate(row_bytes):
            payload |= ((v - min_e) & 1) << b
        return 1 | (min_e << 2) | (payload << 10)
    if span <= 3 and n <= 11:
        payload = 0
        for b, v in enumerate(row_bytes):
            payload |= ((v - min_e) & 3) << (2 * b)
        return 2 | (min_e << 2) | (payload << 10)
    return None


def encode_mxfp4_scale_payload(
    row_major_scales: bytes,
    local_rows: int,
    local_k_blocks: int,
    base_flags: int,
    swizzle_sfatom: bool,
    hybrid_scales: bool,
    try_inline_w2: bool = False,
) -> Tuple[int, int, Tuple[int, int, int, int], bytes, int]:
    """Returns (dtype, flags, local_shape4, payload_bytes, aux_meta)."""
    assert len(row_major_scales) == local_rows * local_k_blocks
    flags = base_flags

    if try_inline_w2 and (not swizzle_sfatom) and (not hybrid_scales) and local_k_blocks <= 22:
        words: List[int] = []
        ok = True
        for r in range(local_rows):
            w = try_pack_inline_w2_row(
                row_major_scales[r * local_k_blocks : (r + 1) * local_k_blocks]
            )
            if w is None:
                ok = False
                break
            words.append(w)
        if ok and words:
            flags |= S16_TENSOR_FLAG_INLINE_W2_DESC
            payload = struct.pack(f"<{len(words)}I", *words)
            return S16_DTYPE_I32, flags, (local_rows, 1, 0, 0), payload, words[0]

    enc_rows = local_rows
    enc_cols = local_k_blocks
    src = row_major_scales
    if swizzle_sfatom:
        flags |= S16_TENSOR_FLAG_SFATOM_32X4
        enc_rows = sfatom_padded_rows(local_rows)
        enc_cols = sfatom_padded_k_blocks(local_k_blocks)
        src = sfatom_swizzle_scales(row_major_scales, local_rows, local_k_blocks)

    shape4 = (local_rows, local_k_blocks, 0, 0)
    if hybrid_scales:
        hyb = encode_ue8m0_matrix_hybrid(src, enc_rows, enc_cols)
        return S16_DTYPE_SCALE_HYBRID, flags, shape4, hyb, enc_rows * enc_cols

    dt = S16_DTYPE_UE8M0_SFATOM if swizzle_sfatom else S16_DTYPE_UE8M0
    return dt, flags, shape4, src, 0


# ============================================================================
# 3. 2D Row/Column Slicing Helpers on Raw Byte Buffers
# ============================================================================


def slice_2d_rows(raw: bytes, total_rows: int, row_bytes: int, row_start: int, row_count: int) -> bytes:
    assert len(raw) == total_rows * row_bytes
    lo = row_start * row_bytes
    hi = (row_start + row_count) * row_bytes
    return raw[lo:hi]


def slice_2d_cols(
    raw: bytes,
    rows: int,
    total_col_bytes: int,
    col_byte_start: int,
    col_byte_count: int,
) -> bytes:
    assert len(raw) == rows * total_col_bytes
    if col_byte_start == 0 and col_byte_count == total_col_bytes:
        return raw
    mv = memoryview(raw)
    chunks = [
        mv[r * total_col_bytes + col_byte_start : r * total_col_bytes + col_byte_start + col_byte_count]
        for r in range(rows)
    ]
    return b"".join(chunks)


# ============================================================================
# 4. SafeTensors Zero-Dependency Reader & Writer
# ============================================================================


@dataclass(frozen=True)
class SafeTensorInfo:
    name: str
    dtype: str
    shape: Tuple[int, ...]
    data_start: int
    data_end: int


class SafeTensorsFile:
    """Memory-mapped zero-copy SafeTensors shard reader using pure Python stdlib."""

    def __init__(self, path: os.PathLike[str] | str) -> None:
        self.path = Path(path)
        self._fd = os.open(str(self.path), os.O_RDONLY)
        self._size = os.fstat(self._fd).st_size
        self._mm = mmap.mmap(self._fd, self._size, access=mmap.ACCESS_READ)
        if self._size < 8:
            raise ValueError(f"SafeTensors file too small: {self.path}")
        (hdr_len,) = struct.unpack_from("<Q", self._mm, 0)
        if 8 + hdr_len > self._size:
            raise ValueError(f"Invalid SafeTensors header length in {self.path}")
        hdr_json = json.loads(bytes(self._mm[8 : 8 + hdr_len]).decode("utf-8"))
        self._payload_base = 8 + hdr_len
        self.metadata: Dict[str, str] = hdr_json.get("__metadata__", {})
        self.tensors: Dict[str, SafeTensorInfo] = {}
        for k, v in hdr_json.items():
            if k == "__metadata__":
                continue
            s_off, e_off = int(v["data_offsets"][0]), int(v["data_offsets"][1])
            self.tensors[k] = SafeTensorInfo(
                name=k,
                dtype=str(v["dtype"]),
                shape=tuple(int(d) for d in v["shape"]),
                data_start=self._payload_base + s_off,
                data_end=self._payload_base + e_off,
            )

    def read_tensor_bytes(self, name: str) -> Tuple[SafeTensorInfo, bytes]:
        info = self.tensors[name]
        return info, bytes(self._mm[info.data_start : info.data_end])

    def close(self) -> None:
        if getattr(self, "_mm", None) is not None:
            self._mm.close()
            self._mm = None  # type: ignore[assignment]
        if getattr(self, "_fd", -1) >= 0:
            os.close(self._fd)
            self._fd = -1

    def __enter__(self) -> "SafeTensorsFile":
        return self

    def __exit__(self, exc_type, exc, tb) -> None:
        self.close()


def write_safetensors_file(
    path: os.PathLike[str] | str,
    tensors: Sequence[Tuple[str, str, Sequence[int], bytes]],
    metadata: Optional[Dict[str, str]] = None,
) -> None:
    """Writes a standard HuggingFace .safetensors file (8B header size + UTF-8 JSON + aligned raw bytes)."""
    header_obj: Dict[str, object] = {}
    if metadata:
        header_obj["__metadata__"] = metadata
    cursor = 0
    for name, dtype, shape, raw in tensors:
        header_obj[name] = {
            "dtype": dtype,
            "shape": list(shape),
            "data_offsets": [cursor, cursor + len(raw)],
        }
        cursor += len(raw)

    hdr_bytes = json.dumps(header_obj, separators=(",", ":"), sort_keys=True).encode("utf-8")
    pad = (8 - (len(hdr_bytes) % 8)) % 8
    if pad:
        hdr_bytes += b" " * pad

    out_path = Path(path)
    out_path.parent.mkdir(parents=True, exist_ok=True)
    with open(out_path, "wb") as f:
        f.write(struct.pack("<Q", len(hdr_bytes)))
        f.write(hdr_bytes)
        for _, _, _, raw in tensors:
            f.write(raw)


# ============================================================================
# 5. .s16p Streaming / Buffered Binary Writer & Reader (Exact FNV-1a Digest!)
# ============================================================================


@dataclass
class S16TensorRecord:
    name: str
    dtype: int
    section: int
    layer_idx: int
    expert_idx: int
    ndim: int
    flags: int
    shape: Tuple[int, int, int, int]
    global_shape: Tuple[int, int]
    offset: int = 0
    nbytes: int = 0
    sha256: bytes = b"\x00" * 32
    aux_meta: int = 0


def compute_layout_fnv1a64(
    version: int,
    world_size: int,
    ep_size: int,
    moe_tp_size: int,
    num_layers: int,
    hidden_size: int,
    num_experts: int,
    num_tensors: int,
    pack_flags: int,
    entries: Sequence[S16TensorRecord],
) -> int:
    """Bit-identical 64-bit FNV-1a cross-rank layout digest matching C++ PackVmmLoader."""
    h = 14695981039346656037
    prime = 1099511628211
    mask64 = 0xFFFFFFFFFFFFFFFF

    def mix_bytes(b: bytes) -> None:
        nonlocal h
        for byte in b:
            h ^= byte
            h = (h * prime) & mask64

    mix_bytes(
        struct.pack(
            "<9I",
            version,
            world_size,
            ep_size,
            moe_tp_size,
            num_layers,
            hidden_size,
            num_experts,
            num_tensors,
            pack_flags,
        )
    )
    for e in entries:
        layer_u32 = e.layer_idx & 0xFFFFFFFF
        masked_flags = e.flags & (~S16_TENSOR_FLAG_INLINE_W2_DESC & 0xFFFFFFFF)
        mix_bytes(struct.pack("<5I", e.dtype, e.section, layer_u32, e.ndim, masked_flags))
        mix_bytes(struct.pack("<4Q2Q", *e.shape, *e.global_shape))
        if e.expert_idx < 0:
            mix_bytes(e.name.encode("utf-8"))
    return h


class S16PackWriter:
    """Builds a 64 KiB O_DIRECT-aligned, 256B TMA-aligned .s16p shard."""

    def __init__(
        self,
        world_size: int,
        rank: int,
        ep_size: int,
        ep_rank: int,
        moe_tp_size: int,
        moe_tp_rank: int,
        num_layers: int,
        hidden_size: int,
        num_experts: int,
        pack_flags: int,
        checkpoint_sha256: Optional[bytes] = None,
    ) -> None:
        self.world_size = world_size
        self.rank = rank
        self.ep_size = ep_size
        self.ep_rank = ep_rank
        self.moe_tp_size = moe_tp_size
        self.moe_tp_rank = moe_tp_rank
        self.num_layers = num_layers
        self.hidden_size = hidden_size
        self.num_experts = num_experts
        self.pack_flags = pack_flags
        self.checkpoint_sha256 = checkpoint_sha256
        self._records: List[S16TensorRecord] = []
        self._payloads: List[bytes] = []

    def add_tensor(
        self,
        name: str,
        dtype: int,
        section: int,
        layer_idx: int,
        expert_idx: int,
        ndim: int,
        shape: Sequence[int],
        global_shape: Tuple[int, int],
        flags: int,
        payload: bytes,
        aux_meta: int = 0,
    ) -> None:
        name_b = name.encode("utf-8")
        if len(name_b) == 0 or len(name_b) >= S16_PACK_NAME_CAP:
            raise ValueError(f"Invalid tensor name length: {name!r}")
        shp4 = (
            int(shape[0]) if len(shape) > 0 else 0,
            int(shape[1]) if len(shape) > 1 else 0,
            int(shape[2]) if len(shape) > 2 else 0,
            int(shape[3]) if len(shape) > 3 else 0,
        )
        sha = hashlib.sha256(payload).digest()
        rec = S16TensorRecord(
            name=name,
            dtype=dtype,
            section=section,
            layer_idx=layer_idx,
            expert_idx=expert_idx,
            ndim=ndim,
            flags=flags,
            shape=shp4,
            global_shape=(int(global_shape[0]), int(global_shape[1])),
            offset=0,
            nbytes=len(payload),
            sha256=sha,
            aux_meta=aux_meta,
        )
        self._records.append(rec)
        self._payloads.append(payload)

    def write(
        self,
        out_path: os.PathLike[str] | str,
        min_free_disk_bytes: int = S16_SPARK00_FREE_ROOT_GUARD_BYTES,
    ) -> int:
        if min_free_disk_bytes > 0:
            check_root_disk_guard(out_path, min_free_disk_bytes)

        num_tensors = len(self._records)
        data_offset = compute_data_offset(num_tensors)
        cursor = data_offset
        for rec in self._records:
            cursor = align_up(cursor, S16_PACK_TENSOR_ALIGN)
            rec.offset = cursor
            cursor += rec.nbytes
        total_file_bytes = align_up(cursor, S16_PACK_TENSOR_ALIGN)

        layout_digest = compute_layout_fnv1a64(
            S16_PACK_VERSION,
            self.world_size,
            self.ep_size,
            self.moe_tp_size,
            self.num_layers,
            self.hidden_size,
            self.num_experts,
            num_tensors,
            self.pack_flags,
            self._records,
        )

        if self.checkpoint_sha256 is not None:
            assert len(self.checkpoint_sha256) == 32
            ckpt_sha = self.checkpoint_sha256
        else:
            h = hashlib.sha256()
            for rec in self._records:
                h.update(rec.name.encode("utf-8"))
                h.update(rec.sha256)
            ckpt_sha = h.digest()

        hdr_bytes = HEADER_STRUCT.pack(
            S16_PACK_MAGIC,
            S16_PACK_VERSION,
            self.world_size,
            self.rank,
            self.ep_size,
            self.ep_rank,
            self.moe_tp_size,
            self.moe_tp_rank,
            self.num_layers,
            self.hidden_size,
            self.num_experts,
            num_tensors,
            self.pack_flags,
            S16_PACK_HEADER_BYTES,
            data_offset,
            total_file_bytes,
            ckpt_sha,
            layout_digest,
            0,
        )

        p = Path(out_path)
        p.parent.mkdir(parents=True, exist_ok=True)
        with open(p, "wb") as f:
            f.write(hdr_bytes)
            for rec in self._records:
                name_raw = rec.name.encode("utf-8").ljust(S16_PACK_NAME_CAP, b"\x00")
                f.write(
                    ENTRY_STRUCT.pack(
                        name_raw,
                        rec.dtype,
                        rec.section,
                        rec.layer_idx,
                        rec.expert_idx,
                        rec.ndim,
                        rec.flags,
                        *rec.shape,
                        *rec.global_shape,
                        rec.offset,
                        rec.nbytes,
                        rec.sha256,
                        rec.aux_meta,
                    )
                )
            pos = f.tell()
            if pos < data_offset:
                f.write(b"\x00" * (data_offset - pos))
            for rec, payload in zip(self._records, self._payloads):
                pos = f.tell()
                if pos < rec.offset:
                    f.write(b"\x00" * (rec.offset - pos))
                f.write(payload)
            pos = f.tell()
            if pos < total_file_bytes:
                f.write(b"\x00" * (total_file_bytes - pos))

        return total_file_bytes


@dataclass
class ParsedS16PackHeader:
    magic: bytes
    version: int
    world_size: int
    rank: int
    ep_size: int
    ep_rank: int
    moe_tp_size: int
    moe_tp_rank: int
    num_layers: int
    hidden_size: int
    num_experts: int
    num_tensors: int
    flags: int
    directory_offset: int
    data_offset: int
    total_file_bytes: int
    checkpoint_sha256: bytes
    layout_digest: int


def inspect_and_verify_s16p(path: os.PathLike[str] | str) -> Tuple[ParsedS16PackHeader, List[S16TensorRecord]]:
    """Reads and cryptographically verifies every tensor SHA-256 in a .s16p shard."""
    p = Path(path)
    actual_sz = p.stat().st_size
    with open(p, "rb") as f:
        hdr_tup = HEADER_STRUCT.unpack(f.read(S16_PACK_HEADER_BYTES))
        hdr = ParsedS16PackHeader(*hdr_tup[:18])
        if hdr.magic != S16_PACK_MAGIC or hdr.version != S16_PACK_VERSION:
            raise ValueError(f"Invalid .s16p header magic/version in {p}")
        if hdr.total_file_bytes != actual_sz:
            raise ValueError(f"Size mismatch in {p}: {actual_sz} != {hdr.total_file_bytes}")
        f.seek(hdr.directory_offset)
        entries: List[S16TensorRecord] = []
        for _ in range(hdr.num_tensors):
            etup = ENTRY_STRUCT.unpack(f.read(S16_TENSOR_ENTRY_BYTES))
            nm = etup[0].split(b"\x00", 1)[0].decode("utf-8")
            entries.append(
                S16TensorRecord(
                    name=nm,
                    dtype=etup[1],
                    section=etup[2],
                    layer_idx=etup[3],
                    expert_idx=etup[4],
                    ndim=etup[5],
                    flags=etup[6],
                    shape=(etup[7], etup[8], etup[9], etup[10]),
                    global_shape=(etup[11], etup[12]),
                    offset=etup[13],
                    nbytes=etup[14],
                    sha256=etup[15],
                    aux_meta=etup[16],
                )
            )
        for rec in entries:
            f.seek(rec.offset)
            data = f.read(rec.nbytes)
            if hashlib.sha256(data).digest() != rec.sha256:
                raise ValueError(f"SHA-256 mismatch on tensor {rec.name} in {p}")
    return hdr, entries
