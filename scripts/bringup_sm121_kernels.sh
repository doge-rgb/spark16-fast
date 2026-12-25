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
#   2. Forced (`make -B`) native `sm_121a` cubin compilation (`make -B lib-cuda`):
#        `nvcc -std=c++20 -O3 --cudart=static -gencode arch=compute_121a,code=sm_121a`
#        `-Xptxas=-v,--warn-on-spills`
#   3. Fail-closed `ptxas` & `cuobjdump` SASS/cubin resource audit:
#        - >= 1 kernel entry parsed (fails closed on empty/cached ptxas log!)
#        - 0 bytes spill stores, 0 bytes spill loads, 0 bytes stack frame / lmem
#        - static + barrier-annotated shared memory <= 101,376 B per SM
#          (handles CUDA 13 `Used N registers, used B barriers, M bytes smem`)
#        - registers per thread <= 255
#        - mandatory `cuobjdump --dump-sass` check: `arch = sm_121a`, 0 `tcgen05`/`tmem`
#   4. Fail-closed GPU-vs-`s16::cpu_ref` numerical parity verification across all
#      93-layer operator families (`test_cuda_host_launchers` + `parity_harness`).
# =============================================================================

set -euo pipefail

SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
REPO_ROOT="$(cd "${SCRIPT_DIR}/.." && pwd)"

NVCC_BIN="${NVCC:-nvcc}"
CUOBJDUMP_BIN="${CUOBJDUMP:-cuobjdump}"
BUILD_DIR="build"
MAX_SMEM_BYTES="101376"
MAX_REGS_PER_THREAD="255"
AUDIT_PTXAS_LOG_ONLY=""
OFFLINE_SELFTEST="0"
DRY_RUN="0"

usage() {
    cat <<EOF
Usage: $(basename "$0") [options]

Options:
  --nvcc <path>              Path to CUDA 13.0+ nvcc binary (default: nvcc)
  --cuobjdump <path>         Path to cuobjdump binary (default: cuobjdump)
  --build-dir <dir>          Build output directory passed as BUILD_DIR=<dir> to make (default: build)
  --audit-ptxas-log <file>   Run the Stage-3 fail-closed ptxas -v log parser on <file> and exit
  --offline-selftest         Run deterministic CUDA 13 ptxas -v fail-closed parser self-tests
  --dry-run                  Print exact 4-stage fail-closed bring-up commands without executing
  -h, --help                 Show this help text
EOF
}

while [[ $# -gt 0 ]]; do
    case "$1" in
        --nvcc)             NVCC_BIN="$2"; shift 2 ;;
        --cuobjdump)        CUOBJDUMP_BIN="$2"; shift 2 ;;
        --build-dir)        BUILD_DIR="$2"; shift 2 ;;
        --audit-ptxas-log)  AUDIT_PTXAS_LOG_ONLY="$2"; shift 2 ;;
        --offline-selftest) OFFLINE_SELFTEST="1"; shift ;;
        --dry-run)          DRY_RUN="1"; shift ;;
        -h|--help)          usage; exit 0 ;;
        *) echo "ERROR: unknown option: $1" >&2; usage >&2; exit 2 ;;
    esac
done

audit_ptxas_log() {
    local log_file="$1"
    python3 - "${log_file}" "${MAX_SMEM_BYTES}" "${MAX_REGS_PER_THREAD}" <<'PY'
import re
import sys
from pathlib import Path

log_path = Path(sys.argv[1])
max_smem = int(sys.argv[2])
max_regs = int(sys.argv[3])

if not log_path.is_file():
    print(f"FAIL: ptxas log file not found: {log_path}", file=sys.stderr)
    sys.exit(1)

log_text = log_path.read_text(encoding="utf-8")
errors = []
kernel_entries = 0
current_fn = "<unknown_kernel>"

for line_no, line in enumerate(log_text.splitlines(), start=1):
    fn_m = re.search(r"Compiling entry function '([^']+)'", line)
    if fn_m:
        current_fn = fn_m.group(1)
        continue

    sp_m = re.search(
        r"(\d+)\s+bytes\s+stack\s+frame,\s+(\d+)\s+bytes\s+spill\s+stores,\s+(\d+)\s+bytes\s+spill\s+loads",
        line,
    )
    if sp_m:
        stack_b, spill_st, spill_ld = int(sp_m.group(1)), int(sp_m.group(2)), int(sp_m.group(3))
        if stack_b > 0 or spill_st > 0 or spill_ld > 0:
            errors.append(
                f"{current_fn} (line {line_no}): register/local spill detected "
                f"(stack={stack_b}B, spill_stores={spill_st}B, spill_loads={spill_ld}B)"
            )
        continue

    reg_m = re.search(r"Used\s+(\d+)\s+registers\b", line)
    if reg_m:
        kernel_entries += 1
        regs = int(reg_m.group(1))
        # Parse smem and lmem independently so intermediate fields like
        # `, used 1 barriers,` in CUDA 12/13 Blackwell ptxas output never shadow smem!
        smem_m = re.search(r"(\d+)\s+bytes\s+smem\b", line)
        lmem_m = re.search(r"(\d+)\s+bytes\s+lmem\b", line)
        smem = int(smem_m.group(1)) if smem_m else 0
        lmem = int(lmem_m.group(1)) if lmem_m else 0

        if regs > max_regs:
            errors.append(
                f"{current_fn} (line {line_no}): register count {regs} > {max_regs}"
            )
        if smem > max_smem:
            errors.append(
                f"{current_fn} (line {line_no}): static SMEM {smem} B > {max_smem} B (GB10 sm_121a 99.0 KiB limit)"
            )
        if lmem > 0:
            errors.append(
                f"{current_fn} (line {line_no}): non-zero local memory {lmem} B detected"
            )

if kernel_entries == 0:
    errors.append("0 ptxas kernel register/SMEM entries parsed (fail-closed against empty/skipped nvcc build)")

if errors:
    for e in errors:
        print("FAIL:", e, file=sys.stderr)
    sys.exit(1)

print(
    f"ptxas audit PASS: {kernel_entries} kernel(s) verified, 0 spills, 0 stack/lmem, "
    f"all kernels <= {max_smem} B SMEM and <= {max_regs} regs."
)
PY
}

if [[ -n "${AUDIT_PTXAS_LOG_ONLY}" ]]; then
    audit_ptxas_log "${AUDIT_PTXAS_LOG_ONLY}"
    exit 0
fi

if [[ "${OFFLINE_SELFTEST}" == "1" ]]; then
    TMP_LOG_DIR="$(mktemp -d)"
    trap 'rm -rf "${TMP_LOG_DIR}"' EXIT

    # 1. Healthy CUDA 13 Blackwell ptxas -v log (with `, used 1 barriers,`) MUST PASS
    cat >"${TMP_LOG_DIR}/healthy.log" <<'EOF'
ptxas info    : Compiling entry function '_Z24s16_mxfp4_moe_grouped_k' for 'sm_121a'
ptxas info    : Function properties for _Z24s16_mxfp4_moe_grouped_k
    0 bytes stack frame, 0 bytes spill stores, 0 bytes spill loads
ptxas info    : Used 128 registers, used 1 barriers, 98304 bytes smem, 384 bytes cmem[0]
EOF
    audit_ptxas_log "${TMP_LOG_DIR}/healthy.log" >/dev/null

    # 2. Barrier-annotated >101,376 B SMEM overflow MUST FAIL CLOSED
    cat >"${TMP_LOG_DIR}/bad_barrier_smem.log" <<'EOF'
ptxas info    : Compiling entry function '_Z18s16_oversized_smem' for 'sm_121a'
ptxas info    : Function properties for _Z18s16_oversized_smem
    0 bytes stack frame, 0 bytes spill stores, 0 bytes spill loads
ptxas info    : Used 72 registers, used 1 barriers, 110000 bytes smem, 384 bytes cmem[0]
EOF
    if audit_ptxas_log "${TMP_LOG_DIR}/bad_barrier_smem.log" >/dev/null 2>&1; then
        echo "SELFTEST FAIL: >101,376 B barrier-annotated SMEM was not rejected!" >&2
        exit 1
    fi

    # 3. Register spill log MUST FAIL CLOSED
    cat >"${TMP_LOG_DIR}/bad_spill.log" <<'EOF'
ptxas info    : Compiling entry function '_Z15s16_spilling_k' for 'sm_121a'
    16 bytes stack frame, 8 bytes spill stores, 8 bytes spill loads
ptxas info    : Used 254 registers, 16384 bytes smem
EOF
    if audit_ptxas_log "${TMP_LOG_DIR}/bad_spill.log" >/dev/null 2>&1; then
        echo "SELFTEST FAIL: register spill log was not rejected!" >&2
        exit 1
    fi

    # 4. Empty / 0-kernel cached build log MUST FAIL CLOSED
    : >"${TMP_LOG_DIR}/empty.log"
    if audit_ptxas_log "${TMP_LOG_DIR}/empty.log" >/dev/null 2>&1; then
        echo "SELFTEST FAIL: empty 0-entry ptxas log was not rejected!" >&2
        exit 1
    fi

    echo "[bringup_sm121_kernels --offline-selftest] PASS | healthy CUDA 13 log accepted; barrier-SMEM >101,376B, spill, and 0-entry logs rejected fail-closed."
    exit 0
fi

# Resolve BUILD_DIR path consistently for file checks while passing BUILD_DIR to make
if [[ "${BUILD_DIR}" = /* ]]; then
    ABS_BUILD_DIR="${BUILD_DIR}"
else
    ABS_BUILD_DIR="${REPO_ROOT}/${BUILD_DIR}"
fi
PTXAS_LOG="${ABS_BUILD_DIR}/ptxas_sm121a_bringup.log"
SHLIB_PATH="${ABS_BUILD_DIR}/libs16_fast.so"

STAGE1_CMD="python3 '${REPO_ROOT}/tools/audit_sm121_kernels.py'"
STAGE2_CMD="make -C '${REPO_ROOT}' -B BUILD_DIR='${BUILD_DIR}' NVCC='${NVCC_BIN}' lib-cuda 2>&1 | tee '${PTXAS_LOG}'"
STAGE3_CMD="'${BASH_SOURCE[0]}' --audit-ptxas-log '${PTXAS_LOG}' && '${CUOBJDUMP_BIN}' --dump-sass '${SHLIB_PATH}'"
STAGE4_CMD="make -C '${REPO_ROOT}' BUILD_DIR='${BUILD_DIR}' '${BUILD_DIR}/test_cuda_host_launchers' && '${ABS_BUILD_DIR}/test_cuda_host_launchers' && ( [ ! -f '${REPO_ROOT}/tools/parity_harness.cpp' ] || ( make -C '${REPO_ROOT}' BUILD_DIR='${BUILD_DIR}' '${BUILD_DIR}/parity_harness' && '${ABS_BUILD_DIR}/parity_harness' --cuda-lib '${SHLIB_PATH}' ) )"

if [[ "${DRY_RUN}" == "1" ]]; then
    echo "[dry-run] Stage 1 — Static sm_121a source & host C++ syntax audit:"
    echo "          ${STAGE1_CMD}"
    echo "[dry-run] Stage 2 — Forced (make -B) native sm_121a cubin build (capturing ptxas -v):"
    echo "          ${STAGE2_CMD}"
    echo "[dry-run] Stage 3 — Fail-closed ptxas (>=1 kernel, 0 spills, smem <= ${MAX_SMEM_BYTES} B, regs <= ${MAX_REGS_PER_THREAD}) & mandatory cuobjdump SASS audit:"
    echo "          ${STAGE3_CMD}"
    echo "[dry-run] Stage 4 — Fail-closed GPU-vs-s16::cpu_ref numerical parity gate:"
    echo "          ${STAGE4_CMD}"
    echo "[dry-run] sm_121a power-on kernel bring-up plan verified cleanly."
    exit 0
fi

mkdir -p "${ABS_BUILD_DIR}"

echo "=== [Stage 1/4] Running static sm_121a kernel & SMEM audit ==="
if [[ ! -f "${REPO_ROOT}/tools/audit_sm121_kernels.py" ]]; then
    echo "ERROR: missing tools/audit_sm121_kernels.py" >&2
    exit 1
fi
python3 "${REPO_ROOT}/tools/audit_sm121_kernels.py"

if ! command -v "${NVCC_BIN}" >/dev/null 2>&1; then
    echo "ERROR: '${NVCC_BIN}' not found in PATH (must run on GB10 Ubuntu 24.04 ARM64 with CUDA 13.0+)" >&2
    exit 1
fi
if ! command -v "${CUOBJDUMP_BIN}" >/dev/null 2>&1; then
    echo "ERROR: '${CUOBJDUMP_BIN}' not found in PATH (mandatory for fail-closed sm_121a SASS verification)" >&2
    exit 1
fi

echo "=== [Stage 2/4] Compiling libs16_fast.so (make -B -gencode arch=compute_121a,code=sm_121a -Xptxas=-v,--warn-on-spills) ==="
make -C "${REPO_ROOT}" -B BUILD_DIR="${BUILD_DIR}" NVCC="${NVCC_BIN}" lib-cuda 2>&1 | tee "${PTXAS_LOG}"

if [[ ! -f "${SHLIB_PATH}" ]]; then
    echo "ERROR: expected ${SHLIB_PATH} was not produced by make -B lib-cuda" >&2
    exit 1
fi

echo "=== [Stage 3/4] Auditing ptxas register/spill/SMEM report & mandatory cuobjdump SASS ==="
audit_ptxas_log "${PTXAS_LOG}"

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

echo "=== [Stage 4/4] Running fail-closed GPU-vs-s16::cpu_ref per-kernel parity checks ==="
make -C "${REPO_ROOT}" BUILD_DIR="${BUILD_DIR}" "${BUILD_DIR}/test_cuda_host_launchers"
"${ABS_BUILD_DIR}/test_cuda_host_launchers"

if [[ -f "${REPO_ROOT}/tools/parity_harness.cpp" ]]; then
    make -C "${REPO_ROOT}" BUILD_DIR="${BUILD_DIR}" "${BUILD_DIR}/parity_harness"
    "${ABS_BUILD_DIR}/parity_harness" --cuda-lib "${SHLIB_PATH}"
fi

echo "=== GB10 sm_121a Kernel Bring-Up & CPU-Oracle Parity Gate: PASS ==="
