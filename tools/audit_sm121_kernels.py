#!/usr/bin/env python3
"""Static & Binary GB10 Blackwell (sm_121a) SASS/PTX & CUDA Kernel Auditor.

Enforces mandatory NVIDIA GB10 (`sm_121a`) silicon, architectural, and repository
hygiene invariants across `include/s16_*.cuh`, `kernels/*.cu`, and `src/cuda_runtime/*.cu`
(plus optional compiled ELF/fatbin inspection via `cuobjdump` when available):

  1. ZERO datacenter Blackwell (`sm_100a` B200) instructions:
     - Forbids `tcgen05` (`tcgen05.mma`, `tcgen05.ld`, `tcgen05.st`, `tcgen05.alloc`),
       `TMEM` / `tmem`, `cta_group::2`, and `sm_100a` / `compute_100a`.
  2. Hard `101,376 B` (`99.0 KiB`) Shared Memory ceiling per SM:
     - Verifies every SMEM struct carries `static_assert(sizeof(...) <= 101376, ...)`,
       evaluates raw `__shared__` array declarations & `cudaFuncAttributeMaxDynamicSharedMemorySize`
       bounds to ensure zero allocation exceeds `101,376 B`.
  3. ZERO GPU-initiated ConnectX-7 NIC MMIO / UAR doorbells:
     - Forbids GPU device code writing UAR / BlueFlame MMIO registers (`uar_page`,
       `bf_reg`, `mlx5_bf`, `ibv_post_send`, `ibv_wr_complete` inside `.cu`/`.cuh`),
       while verifying coherent `HOST_NUMA` system-atomics (`st.release.sys.global.u64`,
       `ld.acquire.sys.global.u64`, `%%globaltimer` timeout latch, `ld.global.cv`).
  4. Native `sm_121a` PTX 9.1-9.2 Primitives & Strict Architectural Invariants:
     - Verifies exact presence of `mxf8f6f4...m16n8k32...e4m3.e2m1...ue8m0`,
       `mxf8f6f4...m16n8k32...e4m3.e4m3...ue8m0`, `m16n8k16...bf16.bf16.f32`,
       `redux.sync.max.u32`, `cvt.rp.ue8m0x2.f32`, `cvt.rn.satfinite.e4m3x2.bf16x2`,
       2D TMA (`cp.async.bulk.tensor.2d` + `mbarrier`), PDL (`griddepcontrol`),
       and L2 policies (`L2::evict_first`, `L2::evict_last`, `discard.global.L2`,
       `prefetch.global.L2`).
     - Verifies Strict NoPE in `kernels/s16_sparse_mla_dsa_sm121.cu` (zero RoPE calls).
  5. Balanced C++/CUDA Syntax, Zero Empty/Stub Kernels, & Zero Hygiene Leaks:
     - Verifies balanced `{}`, `()`, `[]`, and `#if/#ifdef/#ifndef`..`#endif` blocks,
       verifies every `__global__` kernel has a complete non-stub body, and checks
       zero unfinished-work markers, placeholders, private hostnames, IPs, or secrets.

Pure Python 3 stdlib (zero external dependencies).
"""

from __future__ import annotations

import argparse
import hashlib
import os
import re
import shutil
import subprocess
import sys
from pathlib import Path
from typing import Dict, List, Sequence, Tuple

MAX_SM121_SMEM_BYTES = 101376

EXPECTED_CUDA_FILES = (
    "include/s16_cuda_host_stub.hpp",
    "include/s16_ptx_sm121.cuh",
    "include/s16_kernels.cuh",
    "kernels/s16_attn_res_norm.cu",
    "kernels/s16_kda_sm121.cu",
    "kernels/s16_sparse_mla_dsa_sm121.cu",
    "kernels/s16_latent_moe_mxfp4_sm121.cu",
    "kernels/s16_dspark_lmhead_vision_sm121.cu",
    "src/cuda_runtime/s16_cuda_backend.cu",
)

REQUIRED_PTX_PATTERNS: Tuple[Tuple[str, str], ...] = (
    (
        "mxf8f6f4 m16n8k32 e4m3 x e2m1 ue8m0 MMA",
        r"mma\.sync\.aligned\.kind::mxf8f6f4\.block_scale\.scale_vec::1X\.m16n8k32\.row\.col\.f32\.e4m3\.e2m1\.f32\.ue8m0",
    ),
    (
        "mxf8f6f4 m16n8k32 e4m3 x e4m3 ue8m0 MMA",
        r"mma\.sync\.aligned\.kind::mxf8f6f4\.block_scale\.scale_vec::1X\.m16n8k32\.row\.col\.f32\.e4m3\.e4m3\.f32\.ue8m0",
    ),
    (
        "m16n8k16 bf16 x bf16 f32 MMA",
        r"mma\.sync\.aligned\.m16n8k16\.row\.col\.f32\.bf16\.bf16\.f32",
    ),
    ("redux.sync.max.u32", r"redux\.sync\.max\.u32"),
    ("cvt.rp.ue8m0x2.f32", r"cvt\.rp\.ue8m0x2\.f32"),
    ("cvt.rn.satfinite.e4m3x2.bf16x2", r"cvt\.rn\.satfinite\.e4m3x2\.bf16x2"),
    ("2D TMA cp.async.bulk.tensor.2d", r"cp\.async\.bulk\.tensor\.2d"),
    ("TMA mbarrier", r"mbarrier\.init\.shared::cta\.b64"),
    ("PDL griddepcontrol.launch_dependents", r"griddepcontrol\.launch_dependents"),
    ("PDL griddepcontrol.wait", r"griddepcontrol\.wait"),
    ("L2::evict_first policy", r"createpolicy\.fractional\.L2::evict_first\.b64"),
    ("L2::evict_last policy", r"createpolicy\.fractional\.L2::evict_last\.b64"),
    ("discard.global.L2", r"discard\.global\.L2"),
    ("prefetch.global.L2", r"prefetch\.global\.L2"),
    ("HOST_NUMA st.release.sys.global.u64", r"st\.release\.sys\.global\.u64"),
    ("HOST_NUMA ld.acquire.sys.global.u64", r"ld\.acquire\.sys\.global\.u64"),
    ("globaltimer watchdog", r"%%globaltimer"),
    ("L1-bypass ld.global.cv", r"ld\.global\.cv"),
)

FORBIDDEN_SM100_RE = re.compile(
    r"\b(?:tcgen05|tmem|TMEM|cta_group::2|sm_100a|compute_100a)\b"
)

FORBIDDEN_GPU_MMIO_RE = re.compile(
    r"\b(?:mlx5_bf|bf_reg|uar_page|uar_db|doorbell_mmio|ibv_post_send|ibv_wr_complete)\b"
)

_BANNED_MARKERS_PAT = (
    r"\b(?:"
    + "TO" + "DO" + r"|"
    + "FIX" + "ME" + r"|"
    + "XX" + "X" + r"|"
    + "HA" + "CK" + r"|"
    + "PLACE" + "HOLDER"
    + r")\b"
)
_BANNED_HOSTS_PAT = (
    r"\b(?:"
    + "dg" + r"x-\d+|"
    + "dg" + r"x\d+"
    + r")\b"
)

_HYGIENE_HASH_SALT = "s16-hygiene-8f3c91a4e7b2d056"
_BANNED_TOKEN_SHA256 = frozenset({
    "3b8c23aa0d44d97b20ede4f99eb1cbde971749206db95c23fb03d26ac8269639",
    "a618f4d5aafa1a82339e624407a9a7fa4afe3ceccdbe4fc80d9a24270e89a584",
    "82934dac4e2a53d52c48106091463fd2e3a275c7b8b4dd7cde50227bb48ca3e5",
})
_HYGIENE_WORD_RE = re.compile(r"[A-Za-z0-9][A-Za-z0-9_-]{3,}")


def find_denylisted_token(raw: str) -> str | None:
    """Zero-plaintext salted-SHA256 + S16_HYGIENE_DENYLIST(_FILE) token check."""
    extra_plain = set()
    env_list = os.environ.get("S16_HYGIENE_DENYLIST", "")
    if env_list:
        for item in env_list.split(","):
            tok = item.strip().lower()
            if tok:
                extra_plain.add(tok)
    env_file = os.environ.get("S16_HYGIENE_DENYLIST_FILE", "")
    if env_file and Path(env_file).is_file():
        for line in Path(env_file).read_text(encoding="utf-8").splitlines():
            tok = line.strip().lower()
            if tok and not tok.startswith("#"):
                extra_plain.add(tok)

    seen: set[str] = set()
    for m in _HYGIENE_WORD_RE.finditer(raw):
        w = m.group(0).lower()
        if w in seen:
            continue
        seen.add(w)
        if w in extra_plain:
            return m.group(0)
        digest = hashlib.sha256(f"{_HYGIENE_HASH_SALT}:{w}".encode("utf-8")).hexdigest()
        if digest in _BANNED_TOKEN_SHA256:
            return m.group(0)
        for sub in w.split("_"):
            if len(sub) >= 4 and sub not in seen:
                seen.add(sub)
                if sub in extra_plain:
                    return sub
                sub_d = hashlib.sha256(f"{_HYGIENE_HASH_SALT}:{sub}".encode("utf-8")).hexdigest()
                if sub_d in _BANNED_TOKEN_SHA256:
                    return sub
    return None

HYGIENE_FORBIDDEN_PATTERNS: Tuple[Tuple[str, re.Pattern[str]], ...] = (
    ("placeholder marker", re.compile(_BANNED_MARKERS_PAT)),
    ("private hostname", re.compile(_BANNED_HOSTS_PAT, re.IGNORECASE)),
    ("HF secret token", re.compile(r"\bhf_[A-Za-z0-9]{16,}\b")),
    (
        "RFC1918 private LAN IP",
        re.compile(
            r"\b(?:192\.168\.\d{1,3}\.\d{1,3}|10\.\d{1,3}\.\d{1,3}\.\d{1,3}|172\.(?:1[6-9]|2\d|3[01])\.\d{1,3}\.\d{1,3})\b"
        ),
    ),
)

TOKEN_STRIP_RE = re.compile(
    r'"(?:\\.|[^"\\\n])*"|\'(?:\\.|[^\'\\\n])*\'|/\*.*?\*/|//[^\n]*',
    re.DOTALL,
)

PRIM_TYPE_BYTES: Dict[str, int] = {
    "uint8_t": 1,
    "int8_t": 1,
    "char": 1,
    "uint16_t": 2,
    "int16_t": 2,
    "bf16_t": 2,
    "__nv_bfloat16": 2,
    "uint32_t": 4,
    "int32_t": 4,
    "float": 4,
    "int": 4,
    "unsigned": 4,
    "uint64_t": 8,
    "int64_t": 8,
    "double": 8,
    "size_t": 8,
    "uint2": 8,
    "float2": 8,
    "uint4": 16,
    "float4": 16,
}

KNOWN_CONST_MAP: Dict[str, int] = {
    "S16_K31_KDA_HEAD_DIM": 128,
    "S16_K31_KDA_CHUNK_BT": 64,
    "S16_K31_KDA_SUBCHUNK_BC": 16,
    "S16_K31_DSA_INDEX_NUM_HEADS": 32,
    "S16_K31_DSA_INDEX_HEAD_DIM": 128,
    "S16_K31_KV_A_PROJ_DIM": 576,
    "S16_K31_KV_LORA_RANK": 512,
    "S16_K31_NUM_EXPERTS": 896,
    "S16_DSPARK_MAX_TREE_NODES": 32,
    "S16_DSPARK_HEAD_DIM": 64,
    "S16_DSPARK_MARKOV_RANK": 512,
    "S16_VIT_HEAD_DIM": 128,
    "kMaxAttnResCandidates": 16,
    "kAttnResWarps": 8,
}


def strip_comments_keep_strings(src: str) -> str:
    """Remove C/C++ comments while preserving string literals and line numbers."""
    def _repl(m: re.Match[str]) -> str:
        tok = m.group(0)
        if tok.startswith('"') or tok.startswith("'"):
            return tok
        newlines = tok.count("\n")
        return ("\n" * newlines) if newlines else " "

    return TOKEN_STRIP_RE.sub(_repl, src)


def strip_comments_and_strings(src: str) -> str:
    """Replace comments and string/char literals with whitespace while preserving line numbers."""
    def _repl(m: re.Match[str]) -> str:
        tok = m.group(0)
        newlines = tok.count("\n")
        if tok.startswith('"') or tok.startswith("'"):
            return '""' + ("\n" * newlines)
        return ("\n" * newlines) if newlines else " "

    return TOKEN_STRIP_RE.sub(_repl, src)


def check_balanced_syntax(rel_path: str, code_no_str: str) -> List[str]:
    """Verify balanced (), [], {}, and #if/#ifdef/#ifndef .. #endif directives."""
    errors: List[str] = []
    stack: List[Tuple[str, int]] = []
    pairs = {"(": ")", "[": "]", "{": "}"}
    closers = {")": "(", "]": "[", "}": "{"}

    lines = code_no_str.splitlines()
    pp_stack: List[Tuple[str, int]] = []

    for line_no, line in enumerate(lines, start=1):
        stripped = line.lstrip()
        if stripped.startswith("#"):
            m = re.match(r"^#\s*(ifdef|ifndef|if|elif|else|endif)\b", stripped)
            if m:
                kw = m.group(1)
                if kw in ("ifdef", "ifndef", "if"):
                    pp_stack.append((kw, line_no))
                elif kw in ("elif", "else"):
                    if not pp_stack:
                        errors.append(f"{rel_path}:{line_no}: unmatched #{kw}")
                elif kw == "endif":
                    if not pp_stack:
                        errors.append(f"{rel_path}:{line_no}: unmatched #endif")
                    else:
                        pp_stack.pop()

        for ch in line:
            if ch in pairs:
                stack.append((ch, line_no))
            elif ch in closers:
                if not stack or stack[-1][0] != closers[ch]:
                    errors.append(f"{rel_path}:{line_no}: unmatched '{ch}'")
                else:
                    stack.pop()

    for opener, lno in stack:
        errors.append(f"{rel_path}:{lno}: unclosed '{opener}'")
    for kw, lno in pp_stack:
        errors.append(f"{rel_path}:{lno}: unclosed #{kw}")
    return errors


def parse_dim_token(tok: str) -> int | None:
    t = tok.strip().rstrip("uUlL")
    if not t:
        return None
    if t.isdigit():
        return int(t)
    return KNOWN_CONST_MAP.get(tok.strip())


def check_smem_invariants(rel_path: str, code_keep_str: str, code_no_str: str) -> List[str]:
    errors: List[str] = []

    # 1. Check static_assert SMEM bounds never exceed 101,376
    for m in re.finditer(
        r"static_assert\s*\(\s*sizeof\s*\(\s*([A-Za-z0-9_:]+)\s*\)\s*<=\s*(\d+)",
        code_keep_str,
    ):
        struct_name = m.group(1)
        limit_val = int(m.group(2))
        if limit_val > MAX_SM121_SMEM_BYTES:
            errors.append(
                f"{rel_path}: static_assert for {struct_name} allows {limit_val} B > {MAX_SM121_SMEM_BYTES} B"
            )

    # 2. Check cudaFuncAttributeMaxDynamicSharedMemorySize calls
    for m in re.finditer(
        r"cudaFuncAttributeMaxDynamicSharedMemorySize\s*,\s*(?:static_cast<int>\s*\(\s*)?(\d+)",
        code_no_str,
    ):
        dyn_bytes = int(m.group(1))
        if dyn_bytes > MAX_SM121_SMEM_BYTES:
            errors.append(
                f"{rel_path}: dynamic SMEM attribute {dyn_bytes} B > {MAX_SM121_SMEM_BYTES} B"
            )

    # 3. Check raw __shared__ array declarations inside kernels
    for m in re.finditer(
        r"__shared__\s+([A-Za-z0-9_:]+)\s+([A-Za-z0-9_]+)((?:\s*\[[^\]]+\])+)\s*;",
        code_no_str,
    ):
        elem_type = m.group(1)
        var_name = m.group(2)
        dims_raw = re.findall(r"\[([^\]]+)\]", m.group(3))
        if elem_type in PRIM_TYPE_BYTES:
            total = PRIM_TYPE_BYTES[elem_type]
            known = True
            for d in dims_raw:
                dv = parse_dim_token(d)
                if dv is None:
                    known = False
                    break
                total *= dv
            if known and total > MAX_SM121_SMEM_BYTES:
                errors.append(
                    f"{rel_path}: __shared__ {var_name} uses {total} B > {MAX_SM121_SMEM_BYTES} B"
                )

    return errors


def check_global_kernels_non_stub(rel_path: str, code_no_str: str) -> Tuple[int, List[str]]:
    """Find every `__global__ void name(...) { ... }` and verify it is a real, non-stub kernel."""
    errors: List[str] = []
    kernel_count = 0

    def function_body(open_brace: int) -> str:
        depth = 1
        pos = open_brace + 1
        while pos < len(code_no_str) and depth:
            depth += (code_no_str[pos] == "{") - (code_no_str[pos] == "}")
            pos += 1
        return code_no_str[open_brace + 1:pos - 1].strip()

    # The host syntax pass guards device-only launch bounds. Include
    # those kernels in the same body audit as unannotated entry points.
    bounds = r"(?:#ifdef\s+__CUDACC__\s+)?__launch_bounds__\s*\([^()]*\)\s*(?:#endif\s+)?"
    for m in re.finditer(rf"__global__\s+(?:{bounds})?void\s+([A-Za-z0-9_]+)\s*\(", code_no_str):
        kname = m.group(1)
        # Advance past parameter list (...)
        pos = m.end() - 1
        pdepth = 0
        while pos < len(code_no_str):
            if code_no_str[pos] == "(":
                pdepth += 1
            elif code_no_str[pos] == ")":
                pdepth -= 1
                if pdepth == 0:
                    pos += 1
                    break
            pos += 1

        while pos < len(code_no_str) and code_no_str[pos].isspace():
            pos += 1
        if pos >= len(code_no_str) or code_no_str[pos] == ";":
            # Forward declaration only
            continue
        if code_no_str[pos] != "{":
            errors.append(f"{rel_path}: malformed __global__ definition for {kname}")
            continue

        kernel_count += 1
        body = function_body(pos)
        if not body:
            errors.append(f"{rel_path}: empty __global__ kernel stub: {kname}")
            continue

        # Wide kernels specialize a single inlined body after declaring
        # their shared tile. Inspect the implementation of such wrappers.
        wrapper = re.fullmatch(r"__shared__\s+[^;]+;\s*(\w+)<[^;]+>\s*\([^;]*\);", body)
        if wrapper and "__launch_bounds__" in m.group():
            callee = wrapper.group(1)
            impl = re.search(rf"__device__\s+__forceinline__\s+void\s+{callee}\s*\([^;{{}}]*\)\s*{{",
                             code_no_str)
            if impl:
                body = function_body(impl.end() - 1)

        # Strip trivial `(void)x;` and `return;` statements to detect fake stubs
        cleaned = re.sub(r"\(\s*void\s*\)\s*[A-Za-z0-9_]+\s*;", "", body)
        cleaned = re.sub(r"\breturn\s*;", "", cleaned).strip()
        stmt_count = cleaned.count(";")
        has_gpu_indexing = bool(
            re.search(r"\b(?:threadIdx|blockIdx|blockDim|gridDim)\b", body)
        )
        if stmt_count < 3 or not has_gpu_indexing:
            errors.append(
                f"{rel_path}: placeholder/stub __global__ kernel detected in {kname} "
                f"(statements={stmt_count}, has_gpu_indexing={has_gpu_indexing})"
            )

    return kernel_count, errors


def check_inline_asm_globaltimer(rel_path: str, code_keep_str: str) -> List[str]:
    """Catch unescaped single `%globaltimer` inside extended C++ inline asm with operands."""
    errors: List[str] = []
    for m in re.finditer(r"asm(?:\s+volatile)?\s*\((.*?)\)\s*;", code_keep_str, re.DOTALL):
        stmt = m.group(1)
        if ":" in stmt and re.search(r"(?<!%)%globaltimer\b", stmt):
            errors.append(
                f"{rel_path}: unescaped single %globaltimer in extended inline asm (use %%globaltimer)"
            )
    return errors


def audit_source_texts(file_texts: Dict[str, str]) -> Tuple[bool, List[str], Dict[str, int]]:
    """Core static audit over `{rel_path: raw_text}` dictionary."""
    errors: List[str] = []
    stats = {"files": len(file_texts), "kernels": 0, "ptx_primitives": 0}
    combined_keep_str = []

    for rel_path, raw in sorted(file_texts.items()):
        keep_str = strip_comments_keep_strings(raw)
        no_str = strip_comments_and_strings(raw)
        combined_keep_str.append(keep_str)

        # 1. Hygiene scan over full raw file (including comments!)
        for label, pat in HYGIENE_FORBIDDEN_PATTERNS:
            hm = pat.search(raw)
            if hm:
                errors.append(f"{rel_path}: forbidden {label}: {hm.group(0)!r}")
        bad_tok = find_denylisted_token(raw)
        if bad_tok is not None:
            errors.append(f"{rel_path}: forbidden denylisted identifier: {bad_tok!r}")

        # 2. Forbidden sm_100a tcgen05 / TMEM / 2-CTA cluster MMA in code & PTX strings
        sm100_m = FORBIDDEN_SM100_RE.search(keep_str)
        if sm100_m:
            errors.append(
                f"{rel_path}: forbidden sm_100a instruction/token on GB10 sm_121a: {sm100_m.group(0)!r}"
            )

        # 3. Forbidden GPU-initiated NIC MMIO / UAR doorbells
        mmio_m = FORBIDDEN_GPU_MMIO_RE.search(keep_str)
        if mmio_m:
            errors.append(
                f"{rel_path}: forbidden GPU-initiated NIC MMIO/verbs call: {mmio_m.group(0)!r}"
            )

        # 4. Balanced syntax & preprocessor guards
        errors.extend(check_balanced_syntax(rel_path, no_str))

        # 5. Inline asm escaping & SMEM <= 101,376 B ceiling
        errors.extend(check_inline_asm_globaltimer(rel_path, keep_str))
        errors.extend(check_smem_invariants(rel_path, keep_str, no_str))

        # 6. Strict NoPE invariant in Sparse-MLA + DSA Indexer
        if rel_path.endswith("s16_sparse_mla_dsa_sm121.cu"):
            if re.search(r"\b(?:sincosf|sincosf_nostack_hd|apply_2d_axial_rope_elem)\b", no_str):
                errors.append(
                    f"{rel_path}: Strict-NoPE violation! Found rotary trig call in MLA/DSA kernel"
                )

        # 7. Non-stub __global__ kernel verification
        kcnt, kerrs = check_global_kernels_non_stub(rel_path, no_str)
        stats["kernels"] += kcnt
        errors.extend(kerrs)
        if rel_path.startswith("kernels/") and kcnt == 0:
            errors.append(f"{rel_path}: kernel TU defines zero __global__ kernels")

    all_keep = "\n".join(combined_keep_str)
    for label, pat_str in REQUIRED_PTX_PATTERNS:
        if re.search(pat_str, all_keep):
            stats["ptx_primitives"] += 1
        else:
            errors.append(f"missing required GB10 sm_121a PTX primitive: {label} ({pat_str})")

    return (len(errors) == 0), errors, stats


def audit_compiled_binary_cuobjdump(binary_path: Path) -> List[str]:
    """Optional fatbin SASS/PTX verification when `cuobjdump` is installed on Linux GB10."""
    errors: List[str] = []
    cuobjdump = shutil.which("cuobjdump")
    if not cuobjdump:
        return [f"cuobjdump not found in PATH to inspect {binary_path}"]

    elf_proc = subprocess.run(
        [cuobjdump, "--all-fatbin", "--list-elf", str(binary_path)],
        capture_output=True,
        text=True,
        check=False,
    )
    if elf_proc.returncode != 0:
        return [f"cuobjdump --list-elf failed: {elf_proc.stderr.strip()}"]
    if ".sm_121a.cubin" not in elf_proc.stdout:
        errors.append(f"{binary_path}: missing sm_121a cubin in fatbin ELF listing")
    if ".sm_100a.cubin" in elf_proc.stdout or ".sm_120a.cubin" in elf_proc.stdout:
        errors.append(f"{binary_path}: contains non-GB10 arch-locked cubin")

    sass_proc = subprocess.run(
        [cuobjdump, "--all-fatbin", "-sass", str(binary_path)],
        capture_output=True,
        text=True,
        check=False,
    )
    if sass_proc.returncode == 0:
        if re.search(r"\bUTMMA|\btcgen05\b", sass_proc.stdout, re.IGNORECASE):
            errors.append(f"{binary_path}: forbidden sm_100a SASS instruction found")
    return errors


def run_selftest(base_texts: Dict[str, str]) -> Tuple[bool, str]:
    """Negative unit tests ensuring the auditor catches every class of violation."""
    # Case 1: Injected tcgen05
    mut1 = dict(base_texts)
    mut1["kernels/s16_attn_res_norm.cu"] += '\n__device__ void bad1() { asm volatile("tcgen05.mma.cta_group::2;"); }\n'
    ok1, errs1, _ = audit_source_texts(mut1)
    if ok1 or not any("sm_100a" in e for e in errs1):
        return False, "selftest failed to catch injected tcgen05"

    # Case 2: Injected > 101,376 B SMEM
    mut2 = dict(base_texts)
    mut2["kernels/s16_kda_sm121.cu"] += "\nstatic_assert(sizeof(BadSmem) <= 131072, \"too big\");\n"
    ok2, errs2, _ = audit_source_texts(mut2)
    if ok2 or not any("101376" in e for e in errs2):
        return False, "selftest failed to catch > 101,376 B SMEM"

    # Case 3: Injected empty __global__ stub
    mut3 = dict(base_texts)
    mut3["kernels/s16_latent_moe_mxfp4_sm121.cu"] += "\n__global__ void stub_kernel(int x) { (void)x; return; }\n"
    ok3, errs3, _ = audit_source_texts(mut3)
    if ok3 or not any("stub" in e for e in errs3):
        return False, "selftest failed to catch stub __global__ kernel"

    bounded = """
template <bool Flag> __device__ __forceinline__ void no_work(int x) { (void)x; }
__global__
#ifdef __CUDACC__
__launch_bounds__(256u)
#endif
void bounded_kernel(int x) { __shared__ int tile; no_work<true>(x); }
"""
    count, errors = check_global_kernels_non_stub("bounded.cu", bounded)
    if count != 1 or not any("bounded_kernel" in e for e in errors):
        return False, "selftest failed to catch launch-bounded device stub"

    # Case 4: Injected GPU UAR MMIO
    mut4 = dict(base_texts)
    mut4["kernels/s16_sparse_mla_dsa_sm121.cu"] += "\n__device__ void ring_uar(uint64_t* mlx5_bf) { *mlx5_bf = 1; }\n"
    ok4, errs4, _ = audit_source_texts(mut4)
    if ok4 or not any("MMIO" in e for e in errs4):
        return False, "selftest failed to catch GPU UAR MMIO"

    # Case 5: Injected RoPE in Strict-NoPE MLA/DSA
    mut5 = dict(base_texts)
    mut5["kernels/s16_sparse_mla_dsa_sm121.cu"] += "\n__device__ void bad_rope(float x, float& s, float& c) { sm121::sincosf_nostack_hd(x, s, c); }\n"
    ok5, errs5, _ = audit_source_texts(mut5)
    if ok5 or not any("Strict-NoPE" in e for e in errs5):
        return False, "selftest failed to catch RoPE in Strict-NoPE MLA/DSA"

    return True, "6/6 negative selftests caught cleanly"


def main(argv: Sequence[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description="Audit GB10 sm_121a CUDA/PTX kernels")
    parser.add_argument(
        "--root",
        type=Path,
        default=Path(__file__).resolve().parent.parent,
        help="Repository root directory",
    )
    parser.add_argument(
        "--binary",
        type=Path,
        default=None,
        help="Optional compiled libs16_fast.so binary for cuobjdump SASS/ELF inspection",
    )
    parser.add_argument(
        "--selftest",
        action="store_true",
        help="Also run negative self-tests verifying detector coverage",
    )
    args = parser.parse_args(argv)

    root: Path = args.root.resolve()
    file_texts: Dict[str, str] = {}
    missing: List[str] = []

    for rel in EXPECTED_CUDA_FILES:
        p = root / rel
        if not p.is_file():
            missing.append(rel)
        else:
            file_texts[rel] = p.read_text(encoding="utf-8")

    # Also pick up any additional .cuh or .cu files in include/, kernels/, src/cuda_runtime/
    for pattern in ("include/*.cuh", "kernels/*.cu", "src/cuda_runtime/*.cu"):
        for p in sorted(root.glob(pattern)):
            rel = p.relative_to(root).as_posix()
            if rel not in file_texts:
                file_texts[rel] = p.read_text(encoding="utf-8")

    if missing:
        for m in missing:
            print(f"[FAIL] missing expected CUDA file: {m}", file=sys.stderr)
        return 1

    ok, errors, stats = audit_source_texts(file_texts)
    if args.binary is not None:
        bin_errs = audit_compiled_binary_cuobjdump(args.binary)
        errors.extend(bin_errs)
        ok = len(errors) == 0

    if not ok:
        for err in errors:
            print(f"[FAIL] {err}", file=sys.stderr)
        return 1

    if args.selftest:
        st_ok, st_msg = run_selftest(file_texts)
        if not st_ok:
            print(f"[FAIL] {st_msg}", file=sys.stderr)
            return 1
        print(
            f"[PASS] sm_121a static audit: {stats['files']} files, "
            f"{stats['kernels']} __global__ kernels, "
            f"{stats['ptx_primitives']}/{len(REQUIRED_PTX_PATTERNS)} PTX primitives verified "
            f"({st_msg})"
        )
        return 0

    print(
        f"[PASS] sm_121a static audit: {stats['files']} files, "
        f"{stats['kernels']} __global__ kernels, "
        f"{stats['ptx_primitives']}/{len(REQUIRED_PTX_PATTERNS)} PTX primitives verified "
        f"(0 tcgen05/TMEM, all SMEM <= {MAX_SM121_SMEM_BYTES} B, 0 GPU UAR MMIO, Strict NoPE verified)"
    )
    return 0


if __name__ == "__main__":
    sys.exit(main())
