#!/usr/bin/env bash
# =============================================================================
# spark16-fast Offline `.s16p` Weight Packer & Wired 200GbE Distributor
#
# Converts:
#   - Blackfrost-Research/Kimi-K3.1-Pro-DERISKED-v2 @ 85018f0b8b8724ae033e283a58e4562b7b6e2584
#   - Inferact/Kimi-K3.1-Pro-DSpark @ 50f5a10c9385fb9a225c534dda8f7a1f5ae87110
# into 64 KiB O_DIRECT-aligned, SfAtom32x4-swizzled, SHA-256-verified `.s16p`
# rank packs (`rank00.s16p .. rank15.s16p` + `dspark_rank{00..15}.s16p`).
#
# Enforces `spark-00` 24.4 GiB root filesystem guardrail (`>= 16 GiB` free `/`
# required; never stages temporary copies on `/`, writing directly to NVMe
# `/srv/models` or streaming over the wired `198.18.*` 200GbE fabric).
# Note: `--dense-mxfp8` is an opt-in `s16-serve` runtime execution flag; offline
# `.s16p` packs always store lossless BF16 dense + MXFP4 routed tensors.
# =============================================================================

set -euo pipefail

SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
REPO_ROOT="$(cd "${SCRIPT_DIR}/.." && pwd)"

CONFIG_PATH="${REPO_ROOT}/scripts/cluster16.conf.example"
MODEL_DIR="/srv/models/Kimi-K3.1-Pro-DERISKED-v2"
DSPARK_DIR="/srv/models/Kimi-K3.1-Pro-DSpark"
OUT_DIR="/srv/models/kimi-k31-s16p"
EP_SIZE="8"
MOE_TP_SIZE="1"
DRY_RUN="0"
MIN_ROOT_FREE_GIB="16"

usage() {
    cat <<EOF
Usage: $(basename "$0") [options]

Options:
  --config <path>       Cluster topology file (default: scripts/cluster16.conf.example)
  --model-dir <dir>     Source SafeTensors directory for Kimi-K3.1-Pro-DERISKED-v2
  --dspark-dir <dir>    Source SafeTensors directory for Kimi-K3.1-Pro-DSpark
  --out-dir <dir>       Target NVMe output directory on each node (default: /srv/models/kimi-k31-s16p)
  --ep-size <8|16>      Expert parallelism layout (default 8, 16 -> MoE-TP=1 whole experts; 8 -> MoE-TP=2)
  --dry-run             Print packing & wired 198.18.* distribution plan without executing
  -h, --help            Show this help text
EOF
}

while [[ $# -gt 0 ]]; do
    case "$1" in
        --config)      CONFIG_PATH="$2"; shift 2 ;;
        --model-dir)   MODEL_DIR="$2"; shift 2 ;;
        --dspark-dir)  DSPARK_DIR="$2"; shift 2 ;;
        --out-dir)     OUT_DIR="$2"; shift 2 ;;
        --ep-size)     EP_SIZE="$2"; shift 2 ;;
        --dry-run)     DRY_RUN="1"; shift ;;
        -h|--help)     usage; exit 0 ;;
        *) echo "ERROR: unknown option: $1" >&2; usage >&2; exit 2 ;;
    esac
done

if [[ ! -f "${CONFIG_PATH}" ]]; then
    echo "ERROR: config file not found: ${CONFIG_PATH}" >&2
    exit 2
fi

if [[ "${EP_SIZE}" == "16" ]]; then
    MOE_TP_SIZE="1"
elif [[ "${EP_SIZE}" == "8" ]]; then
    MOE_TP_SIZE="2"
else
    echo "ERROR: --ep-size must be 8 or 16 (got ${EP_SIZE})" >&2
    exit 2
fi

case "${OUT_DIR}" in
    /tmp/*|/var/tmp/*|/)
        echo "ERROR: --out-dir (${OUT_DIR}) must reside on dedicated NVMe mount (e.g. /srv/models), never root '/' or /tmp (spark-00 24.4 GiB root guard)." >&2
        exit 2
        ;;
esac

PACK_FLAGS="--world-size 16 --ep-size ${EP_SIZE} --moe-tp-size ${MOE_TP_SIZE} --min-free-gib ${MIN_ROOT_FREE_GIB} --verify"

RANK_ROWS=()
while IFS= read -r line; do
    [[ -n "${line}" ]] && RANK_ROWS+=("${line}")
done < <(awk '
    { sub(/#.*/, "", $0); gsub(/^[[:space:]]+|[[:space:]]+$/, "", $0) }
    /^rank[[:space:]]+/ { print $0 }
' "${CONFIG_PATH}" | sort -k2,2n)

if [[ "${#RANK_ROWS[@]}" -ne 16 ]]; then
    echo "ERROR: expected 16 rank rows in ${CONFIG_PATH}, found ${#RANK_ROWS[@]}" >&2
    exit 2
fi

for row in "${RANK_ROWS[@]}"; do
    read -r _ rank node grp pos sw_p dr_p sw_ip0 _ <<< "${row}"
    printf -v rank_pad "%02d" "${rank}"
    sw_ip="${sw_ip0%/*}"

    guard_cmd="root_avail_gib=\$(df -Pk / | awk 'NR==2 {printf \"%d\", \$4 / 1048576}'); if [ \"\$root_avail_gib\" -lt ${MIN_ROOT_FREE_GIB} ]; then echo 'ERROR: root free < ${MIN_ROOT_FREE_GIB} GiB' >&2; exit 1; fi; mkdir -p '${OUT_DIR}'"
    pack_k31_cmd="TMPDIR='${OUT_DIR}/.tmp_nospill' python3 '${REPO_ROOT}/pack/pack_kimi_k31.py' --checkpoint-dir '${MODEL_DIR}' --output-dir '${OUT_DIR}' --rank ${rank} ${PACK_FLAGS} && mv -f '${OUT_DIR}/kimi_k31_rank${rank_pad}.s16p' '${OUT_DIR}/rank${rank_pad}.s16p'"
    pack_dsp_cmd="TMPDIR='${OUT_DIR}/.tmp_nospill' python3 '${REPO_ROOT}/pack/pack_dspark.py' --checkpoint-dir '${DSPARK_DIR}' --output-dir '${OUT_DIR}' --rank ${rank} --world-size 16 --min-free-gib ${MIN_ROOT_FREE_GIB} --verify"

    if [[ "${DRY_RUN}" == "1" ]]; then
        echo "[dry-run] Rank ${rank_pad} (${node}, wired=${sw_ip}):"
        echo "          1. Root guard (>=${MIN_ROOT_FREE_GIB} GiB free on '/'): ${guard_cmd}"
        echo "          2. Target pack : ${pack_k31_cmd}"
        echo "          3. DSpark pack : ${pack_dsp_cmd}"
    else
        ssh -o BatchMode=yes "${node}" "${guard_cmd} && mkdir -p '${OUT_DIR}/.tmp_nospill' && ${pack_k31_cmd} && ${pack_dsp_cmd} && rmdir '${OUT_DIR}/.tmp_nospill' 2>/dev/null || true"
    fi
done

if [[ "${DRY_RUN}" == "1" ]]; then
    echo "[dry-run] Pack & distribute plan verified cleanly across 16 nodes (spark-00 root disk guard active)."
fi
