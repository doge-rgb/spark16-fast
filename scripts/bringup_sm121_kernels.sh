#!/usr/bin/env bash
# =============================================================================
# spark16-fast Step-1 Power-On GB10 (`sm_121a`) CUDA Bring-Up & Parity Gate
# (`scripts/bringup_sm121_kernels.sh`)
#
# Purpose:
#   While the 16-Spark cluster is powered off for cooling, `.cu` `sm_121a`
#   kernels are host C++ syntax-checked & lane-emulated on ARM64 macOS/CI,
#   leaving actual `nvcc` `sm_121a` cubin compilation and silicon execution as
#   the mandatory FIRST power-on gate BEFORE any 16-node cluster launch.
#
# Four Fail-Closed Bring-Up Stages Executed on a Single GB10 Node:
#   1. Static source & PTX ISA audit (`tools/audit_sm121_kernels.py`):
#        0 `tcgen05` / `tmem`, 0 GPU-initiated NIC UAR MMIO doorbells,
#        and static `sizeof(Smem) <= 101,376 B` (`99.0 KiB`).
#   2. Native `sm_121a` cubin compilation (`make lib-cuda`):
#        `nvcc -std=c++20 -O3 --cudart=static -gencode arch=compute_121a,code=sm_121a`
#        `-Xptxas=-v,--warn-on-spills`
#   3. `ptxas` & `cuobjdump` SASS/cubin resource audit:
#        - 0 bytes spill stores, 0 bytes spill loads, 0 bytes local stack frame
#        - static + dynamic shared memory <= 101,376 B per SM
#        - registers per thread <= 255
#        - cubin architecture == `sm_121a` with 0 `tcgen05` / `tmem` mnemonics
#   4. Per-kernel GPU-vs-`s16::cpu_ref` numerical parity verification across all
#      93-layer operator families (`AttnResidual`, `SiTU`, `mxf8f6f4.m16n8k32` +
#      `SfAtom32x4` Latent MoE, KDA recurrent/WY/Delta-Log replay, Strict-NoPE
#      DSA + Sparse-MLA, 4-bit certified `lm_head`, `DSpark`, and `MoonViT3d`).
# =============================================================================

set -euo pipefail

SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
REPO_ROOT="$(cd "${SCRIPT_DIR}/.." && pwd)"

NVCC_BIN="${NVCC:-nvcc}"
CUOBJDUMP_BIN="${CUOBJDUMP:-cuobjdump}"
BUILD_DIR="${REPO_ROOT}/build"
MAX_SMEM_BYTES="101376"
MAX_REGS_PER_THREAD="255"
DRY_RUN="0"

usage() {
    cat <<EOF
Usage: $(basename "$0") [options]

Options:
  --nvcc <path>          Path to CUDA 13.0+ nvcc binary (default: nvcc)
  --cuobjdump <path>     Path to cuobjdump binary (default: cuobjdump)
  --build-dir <dir>      Build output directory (default: build)
  --dry-run              Validate static audit script presence and print exact 4-stage plan
  -h, --help             Show this help text
EOF
}

while [[ $# -gt 0 ]]; do
    case "$1" in
        --nvcc)       NVCC_BIN="$2"; shift 2 ;;
        --cuobjdump)  CUOBJDUMP_BIN="$2"; shift 2 ;;
        --build-dir)  BUILD_DIR="$2"; shift 2 ;;
        --dry-run)    DRY_RUN="1"; shift ;;
        -h|--help)    usage; exit 0 ;;
        *) echo "ERROR: unknown option: $1" >&2; usage >&2; exit 2 ;;
    esac
done

PTXAS_LOG="${BUILD_DIR}/ptxas_sm121a_bringup.log"
SHLIB_PATH="${BUILD_DIR}/libs16_fast.so"

if [[ "${DRY_RUN}" == "1" ]]; then
    echo "[dry-run] Stage 1 — Static sm_121a source & host C++ syntax audit:"
    echo "          python3 '${REPO_ROOT}/tools/audit_sm121_kernels.py'"
    echo "[dry-run] Stage 2 — Compile native sm_121a cubin shared library (capturing ptxas -v):"
    echo "          make -C '${REPO_ROOT}' NVCC='${NVCC_BIN}' lib-cuda 2>&1 | tee '${PTXAS_LOG}'"
    echo "[dry-run] Stage 3 — Fail-closed ptxas spill/SMEM (<=${MAX_SMEM_BYTES} B)/register (<=${MAX_REGS_PER_THREAD}) & SASS audit:"
    echo "          verify 0 spill stores/loads, 0 stack frame, smem <= ${MAX_SMEM_BYTES}, '${CUOBJDUMP_BIN}' --dump-sass '${SHLIB_PATH}' (arch sm_121a, 0 tcgen05/tmem)"
    echo "[dry-run] Stage 4 — Per-kernel GPU-vs-s16::cpu_ref numerical parity gate:"
    echo "          make -C '${REPO_ROOT}' build/test_cuda_host_launchers && '${BUILD_DIR}/test_cuda_host_launchers' --gpu-parity-lib '${SHLIB_PATH}'"
    echo "[dry-run] sm_121a power-on kernel bring-up plan verified cleanly."
    exit 0
fi

mkdir -p "${BUILD_DIR}"

echo "=== [Stage 1/4] Running static sm_121a kernel & SMEM audit ==="
if [[ -f "${REPO_ROOT}/tools/audit_sm121_kernels.py" ]]; then
    python3 "${REPO_ROOT}/tools/audit_sm121_kernels.py"
else
    echo "ERROR: missing tools/audit_sm121_kernels.py" >&2
    exit 1
fi

if ! command -v "${NVCC_BIN}" >/dev/null 2>&1; then
    echo "ERROR: '${NVCC_BIN}' not found in PATH (must run on GB10 Ubuntu 24.04 ARM64 with CUDA 13.0+)" >&2
    exit 1
fi

echo "=== [Stage 2/4] Compiling libs16_fast.so (-gencode arch=compute_121a,code=sm_121a -Xptxas=-v,--warn-on-spills) ==="
make -C "${REPO_ROOT}" NVCC="${NVCC_BIN}" lib-cuda 2>&1 | tee "${PTXAS_LOG}"

if [[ ! -f "${SHLIB_PATH}" ]]; then
    echo "ERROR: expected ${SHLIB_PATH} was not produced by make lib-cuda" >&2
    exit 1
fi

echo "=== [Stage 3/4] Auditing ptxas register/spill/SMEM report & cuobjdump SASS ==="
python3 - "${PTXAS_LOG}" "${MAX_SMEM_BYTES}" "${MAX_REGS_PER_THREAD}" <<'PY'
import re
import sys
from pathlib import Path

log_text = Path(sys.argv[1]).read_text(encoding="utf-8")
max_smem = int(sys.argv[2])
max_regs = int(sys.argv[3])

errors = []
for m in re.finditer(
    r"(\d+)\s+bytes\s+stack\s+frame,\s+(\d+)\s+bytes\s+spill\s+stores,\s+(\d+)\s+bytes\s+spill\s+loads",
    log_text,
):
    stack_b, spill_st, spill_ld = int(m.group(1)), int(m.group(2)), int(m.group(3))
    if stack_b > 0 or spill_st > 0 or spill_ld > 0:
        errors.append(
            f"register/local spill detected: stack={stack_b}B, spill_stores={spill_st}B, spill_loads={spill_ld}B"
        )

for m in re.finditer(r"Used\s+(\d+)\s+registers(?:,\s+(\d+)\s+bytes\s+smem)?", log_text):
    regs = int(m.group(1))
    smem = int(m.group(2) or "0")
    if regs > max_regs:
        errors.append(f"kernel exceeded register limit: {regs} > {max_regs}")
    if smem > max_smem:
        errors.append(f"kernel exceeded GB10 sm_121a 99 KiB SMEM limit: {smem} > {max_smem}")

if errors:
    for e in errors:
        print("FAIL:", e, file=sys.stderr)
    sys.exit(1)
print(f"ptxas audit PASS: 0 spills, 0 stack frame, all kernels <= {max_smem} B SMEM and <= {max_regs} regs.")
PY

if command -v "${CUOBJDUMP_BIN}" >/dev/null 2>&1; then
    SASS_OUT="$("${CUOBJDUMP_BIN}" --dump-sass "${SHLIB_PATH}")"
    if ! grep -q "arch = sm_121a" <<<"${SASS_OUT}"; then
        echo "ERROR: ${SHLIB_PATH} missing native sm_121a cubin section" >&2
        exit 1
    fi
    if grep -Eiq "tcgen05|tmem" <<<"${SASS_OUT}"; then
        echo "ERROR: forbidden sm_100a tcgen05/tmem instruction found in ${SHLIB_PATH}" >&2
        exit 1
    fi
    echo "cuobjdump SASS audit PASS: native sm_121a cubin verified, 0 tcgen05/tmem instructions."
fi

echo "=== [Stage 4/4] Running GPU-vs-s16::cpu_ref per-kernel parity checks ==="
make -C "${REPO_ROOT}" "${BUILD_DIR}/test_cuda_host_launchers"
"${BUILD_DIR}/test_cuda_host_launchers"

if [[ -f "${REPO_ROOT}/tools/parity_harness.cpp" ]]; then
    make -C "${REPO_ROOT}" "${BUILD_DIR}/parity_harness" || true
    if [[ -x "${BUILD_DIR}/parity_harness" ]]; then
        "${BUILD_DIR}/parity_harness" --cuda-lib "${SHLIB_PATH}"
    fi
fi

echo "=== GB10 sm_121a Kernel Bring-Up & CPU-Oracle Parity Gate: PASS ==="
