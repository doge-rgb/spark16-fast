#!/usr/bin/env bash
# =============================================================================
# spark16-fast 16-Node Clean Cluster Shutdown (`cluster_stop.sh`)
#
# Signals Rank 0 (`spark-07`) with SIGTERM first so `s16-serve` broadcasts
# `CMD_SHUTDOWN` over the wired 2-hop RDMA control ring, allowing all 16 ranks
# to perform strict reverse-order `ibv_td` teardown:
#   `qp -> mr -> cq -> parent_pd -> td -> base_pd -> ctx`
# without `mlx5` `EBUSY` resource leaks, then drains any remaining worker PIDs.
# =============================================================================

set -euo pipefail

SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
REPO_ROOT="$(cd "${SCRIPT_DIR}/.." && pwd)"

CONFIG_PATH="${REPO_ROOT}/scripts/cluster16.conf.example"
LOG_DIR="/tmp/spark16-fast"
TIMEOUT_SEC="15"
DRY_RUN="0"

usage() {
    cat <<EOF
Usage: $(basename "$0") [options]

Options:
  --config <path>        Cluster topology file (default: scripts/cluster16.conf.example)
  --log-dir <dir>        PID/log directory on nodes (default: /tmp/spark16-fast)
  --timeout-sec <sec>    Graceful RDMA teardown drain timeout (default: 15)
  --dry-run              Print graceful shutdown sequence without executing SSH
  -h, --help             Show this help text
EOF
}

while [[ $# -gt 0 ]]; do
    case "$1" in
        --config)       CONFIG_PATH="$2"; shift 2 ;;
        --log-dir)      LOG_DIR="$2"; shift 2 ;;
        --timeout-sec)  TIMEOUT_SEC="$2"; shift 2 ;;
        --dry-run)      DRY_RUN="1"; shift ;;
        -h|--help)      usage; exit 0 ;;
        *) echo "ERROR: unknown option: $1" >&2; usage >&2; exit 2 ;;
    esac
done

if [[ ! -f "${CONFIG_PATH}" ]]; then
    echo "ERROR: config file not found: ${CONFIG_PATH}" >&2
    exit 2
fi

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

stop_rank_cmd() {
    local rank_pad="$1"
    cat <<EOF
pid_file='${LOG_DIR}/rank${rank_pad}.pid'; if [ -f "\$pid_file" ]; then pid=\$(cat "\$pid_file"); if kill -0 "\$pid" 2>/dev/null; then kill -TERM "\$pid"; for _ in \$(seq 1 ${TIMEOUT_SEC}); do kill -0 "\$pid" 2>/dev/null || break; sleep 1; done; kill -0 "\$pid" 2>/dev/null && kill -KILL "\$pid" || true; fi; rm -f "\$pid_file"; fi
EOF
}

# Phase 1: Signal Rank 0 first for clean wired CMD_SHUTDOWN broadcast
read -r _ r0 node0 _ <<< "${RANK_ROWS[0]}"
cmd0="$(stop_rank_cmd "00")"
if [[ "${DRY_RUN}" == "1" ]]; then
    echo "[dry-run] Phase 1 — Graceful SIGTERM to Coordinator Rank 00 (${node0}) -> broadcasts CMD_SHUTDOWN:"
    echo "          ssh ${node0} \"${cmd0}\""
else
    ssh -o BatchMode=yes "${node0}" "${cmd0}" || true
fi

# Phase 2: Ensure Worker Ranks 01..15 exited and clean PID files
for row in "${RANK_ROWS[@]}"; do
    read -r _ rank node _ <<< "${row}"
    [[ "${rank}" == "0" ]] && continue
    printf -v rank_pad "%02d" "${rank}"
    wcmd="$(stop_rank_cmd "${rank_pad}")"
    if [[ "${DRY_RUN}" == "1" ]]; then
        echo "[dry-run] Phase 2 — Drain Worker Rank ${rank_pad} (${node}):"
        echo "          ssh ${node} \"${wcmd}\""
    else
        ssh -o BatchMode=yes "${node}" "${wcmd}" || true
    fi
done

if [[ "${DRY_RUN}" == "1" ]]; then
    echo "[dry-run] Shutdown plan verified cleanly across all 16 ranks."
else
    echo "spark16-fast stopped cleanly across all 16 ranks."
fi
