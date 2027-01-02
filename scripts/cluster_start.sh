#!/usr/bin/env bash
# =============================================================================
# spark16-fast 16-Node Lockstep Cluster Launcher (`cluster_start.sh`)
#
# Architecture & Safety Rules:
#   - Runs one-shot fail-closed `fleet_preflight.py` audit BEFORE launching.
#   - Default precision is Lossless BF16 Dense + MXFP4 Routed (`DERISKED-v2`);
#     `--dense-mxfp8` is strictly opt-in lossy and requires 4/4 quality gate.
#   - Rank 0 (`spark-07`) binds authenticated HTTP to `0.0.0.0:8199` by default;
#     Workers (`ranks 1..15`) run `--worker` with ZERO open HTTP ports.
#   - 100% of rank control & data-plane traffic traverses the wired 200GbE
#     ConnectX-7 K_2 □ K_8 fabric (RFC 2544 `198.18.*` logical subnets).
#   - Zero persistent daemons, systemd timers, cache-drop loops, swap scripts,
#     or route reconcilers.
# =============================================================================

set -euo pipefail

# Only the coordinator receives credentials, over SSH stdin.
endpoint_key="${S16_KEY:-}"
admin_key="${S16_ADMIN_KEY:-}"
export -n endpoint_key admin_key
unset S16_KEY S16_ADMIN_KEY

SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
REPO_ROOT="$(cd "${SCRIPT_DIR}/.." && pwd)"

CONFIG_PATH="${REPO_ROOT}/scripts/cluster16.conf.example"
PACK_DIR="/srv/models/kimi-k31-s16p"
BACKEND="${S16_BACKEND:-direct}"
SERVE_BIN=""
ENGINE_LIB=""
TOKENIZER_PATH="/srv/models/kimi-k31-s16p/tiktoken.model"
LOG_DIR="/tmp/spark16-fast"
HTTP_BIND="0.0.0.0"
HTTP_PORT="8199"
MAX_SLOTS="64"
MAX_TREE_NODES="24"
PREFILL_CHUNK="4800"
EP_SIZE="8"
MOE_TP_SIZE="2"
KV_POOL_TOKENS="1049600"
VRM_PACE_C="81.5"
GPC_CLOCK_MHZ="2200"
S16_DENSE_PRECISION="${S16_DENSE_PRECISION:-bf16}"
ALLOW_REMOTE_BIND="1"
APPLY_GPC_CAP="0"
DRY_RUN="0"

usage() {
    cat <<EOF
Usage: $(basename "$0") [options]

Options:
  --config <path>          Cluster topology file (default: scripts/cluster16.conf.example)
  --pack-dir <dir>         Directory containing rank{00..15}.s16p & dspark_rank{00..15}.s16p
  --backend <direct|cuda>  GPU runtime (default: direct)
  --bin <path>             Path to s16-serve binary (default: build/s16-serve)
  --lib <path>             Path to libs16_fast.so / libs16_cpu.so
  --tokenizer <path>       Path to tiktoken.model
  --max-slots <1..256>     Concurrent sequence slots C (default: 64, scales to 256)
  --max-tree-nodes <1..32> Tree-DSpark verify node budget W (default: 24)
  --prefill-chunk <1..8192> Requested prefill rows per step (default: 4800)
  --ep-size <8|16>         Source layout (default 8 for EP8/TP2 packs)
  --bf16-dense             Use lossless BF16 dense projections (default)
  --dense-mxfp8            Opt in to lossy MXFP8 block-32 E4M3+UE8M0 dense projections
  --allow-remote-bind      Bind Rank 0 HTTP to 0.0.0.0 (default, requires S16_KEY)
  --loopback-only          Bind Rank 0 HTTP to 127.0.0.1
  --apply-gpc-cap          Apply one-shot nvidia-smi -lgc 2200,2200 before preflight
  --dry-run                Validate config & preflight selftest and print launch plan (no SSH)
  -h, --help               Show this help text

Set S16_DENSE_PRECISION to bf16 or mxfp8. The last precision flag overrides the environment.
EP8/TP2 inputs default to EP2/TP8. Set S16_MOE_EP1_TP16=1 for experimental EP1/TP16
or S16_MOE_EP2_TP8=0 to retain EP8/TP2. The target head stays BF16 with
--dense-mxfp8 unless S16_LMHEAD_BF16=0.
The following overrides also reach all ranks:
  S16_PREFILL_DUAL_MB (0, 1, 2), S16_PREFILL_RS_SLICES (0, 1, 2, 4)
  S16_SP16_MIN_ROWS (1–512), S16_MOE_TILE_POLICY (auto, narrow, wide)
  S16_DSPARK_CONF_MODE (cond, raw_conf, raw_q, legacy_cum), S16_DSPARK_MAX_BLOCKS (1–3)
  S16_DSPARK_GUMBEL_DRAFT (0, 1), S16_ENABLE_PARITY_PROBES (0 disables)
  S16_AR16_TWOHOP_MAX_BYTES (unsigned bytes), S16_REDUCE_POOL_THREADS (0–8)
  S16_DSA_WAYS (auto, 8, 16, default auto), S16_DSA_SCORER (legacy, q8, default q8)
  S16_DSA_K_PAGES (8, 16, 32), S16_DSA_SCORE_ROWS (auto, 8, 16, 32)
  S16_DSA_TOPK_MODE (legacy, radix11, default radix11)
  S16_MLA_LONG_MODE (auto, broadcast, owner), S16_REG_ROUTED_GATHER (0, 1)
  S16_MOE_W13_PREFETCH, S16_KDA_ANCESTOR_MASKS (0 or 1, default 1), S16_MOE_W13_TILE (32, 64)
  S16_RS16_REGISTERED_SHARD_ELEMS (163840, 262144), S16_RS16_SWITCH_WAVE (auto, 2, 4)
  S16_PROFILE (0, 1), S16_PROFILE_ALL_RANKS (0, 1)
  S16_MLA_QA_SHARD (0 replicates, 1 gathers sharded Q-A by default)
  S16_MLA_REPLICA_TOKENS (0–32768, rounded down to 64-token pages)
  S16_REDUCE_POOL_MIN_ELEMS, S16_REDUCE_SUBTREE8_MIN_ELEMS, S16_REDUCE_FINAL2_MIN_ELEMS
Rank 0 only:
  S16_DECODE_EXACT_ROWS, S16_PER_SLOT_LEXICAL_BYPASS, S16_PREFILL_FAIR_SCHED (0 or 1, default 1)
  S16_DECODE_BUDGET_8 (8–256, default 40), S16_DECODE_BUDGET_16 (16–256, default 64)
  S16_DECODE_BUDGET_32 (32–256, default 128), S16_DECODE_SLOT_CAP (auto or 1–24, default auto)
  S16_SSE_PING_SECONDS (0–300, default 10, 0 disables)
  S16_LOOP_GUARD (0 or 1, default 1), S16_ALLOW_EMPTY_THINK (0 or 1, default 0)
  S16_TOOL_RESULT_LRU_MB (0–64 MiB, default 64, 0 disables)
  S16_PRESERVE_CLEARED_TOOL_RESULTS or CIS_PRESERVE_CLEARED_TOOL_RESULTS
    (0, false, no or off disables tool result caching)
  S16_SYSTEM_MESSAGE_POLICY (chronological or fold, default chronological)
    S16_SYSTEM_MESSAGES is an alias when the policy is unset.
  S16_ADMIN_KEY optionally replaces S16_KEY for /v1/requests and /v1/cancel.
EOF
}

while [[ $# -gt 0 ]]; do
    case "$1" in
        --config)           CONFIG_PATH="$2"; shift 2 ;;
        --pack-dir)         PACK_DIR="$2"; shift 2 ;;
        --backend)          BACKEND="$2"; shift 2 ;;
        --bin)              SERVE_BIN="$2"; shift 2 ;;
        --lib)              ENGINE_LIB="$2"; shift 2 ;;
        --tokenizer)        TOKENIZER_PATH="$2"; shift 2 ;;
        --max-slots)        MAX_SLOTS="$2"; shift 2 ;;
        --max-tree-nodes)   MAX_TREE_NODES="$2"; shift 2 ;;
        --prefill-chunk)
            PREFILL_CHUNK="${2:-}"
            if [[ ! "$PREFILL_CHUNK" =~ ^[1-9][0-9]{0,3}$ ]] || ((PREFILL_CHUNK > 8192)); then
                echo "ERROR: --prefill-chunk must be in 1..8192" >&2
                exit 2
            fi
            shift 2 ;;
        --ep-size)          EP_SIZE="$2"; shift 2 ;;
        --bf16-dense)       S16_DENSE_PRECISION="bf16"; shift ;;
        --dense-mxfp8)      S16_DENSE_PRECISION="mxfp8"; shift ;;
        --allow-remote-bind) ALLOW_REMOTE_BIND="1"; HTTP_BIND="0.0.0.0"; shift ;;
        --loopback-only)    ALLOW_REMOTE_BIND="0"; HTTP_BIND="127.0.0.1"; shift ;;
        --apply-gpc-cap)    APPLY_GPC_CAP="1"; shift ;;
        --dry-run)          DRY_RUN="1"; shift ;;
        -h|--help)          usage; exit 0 ;;
        *) echo "ERROR: unknown option: $1" >&2; usage >&2; exit 2 ;;
    esac
done

case "$BACKEND" in
    direct) BUILD_DIR="$REPO_ROOT/build" ;;
    cuda) BUILD_DIR="$REPO_ROOT/build/cuda-ref" ;;
    *) echo "ERROR: --backend must be direct or cuda" >&2; exit 2 ;;
esac
SERVE_BIN="${SERVE_BIN:-$BUILD_DIR/s16-serve}"
ENGINE_LIB="${ENGINE_LIB:-$BUILD_DIR/libs16_fast.so}"
echo "[spark16-fast] Backend = $BACKEND"

if [[ ! -f "${CONFIG_PATH}" ]]; then
    echo "ERROR: config file not found: ${CONFIG_PATH}" >&2
    exit 2
fi

if [[ ! "$MAX_SLOTS" =~ ^[1-9][0-9]{0,2}$ ]] || ((MAX_SLOTS > 256)); then
    echo "ERROR: --max-slots must be in 1..256" >&2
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

# Only Rank 0 builds decode trees, schedules prefills and handles HTTP.
RANK0_ENV=""
forward_rank0_range() {
    local name="$1" default="$2" minimum="$3" limit="$4" value
    value="${!name-$default}"
    if [[ "$default" == auto && "$value" == auto ]]; then
        : # Keep the symbolic default distinct from a numeric zero.
    elif [[ ! "$value" =~ ^(0|[1-9][0-9]{0,2})$ ]] || ((value < minimum || value > limit)); then
        echo "ERROR: $name must be in $minimum..$limit (default $default)" >&2
        exit 2
    fi
    RANK0_ENV+=" $name=$value"
    unset "$name"
}
forward_rank0_range S16_DECODE_EXACT_ROWS 1 0 1
forward_rank0_range S16_DECODE_BUDGET_8 40 8 256
forward_rank0_range S16_DECODE_BUDGET_16 64 16 256
forward_rank0_range S16_DECODE_BUDGET_32 128 32 256
forward_rank0_range S16_DECODE_SLOT_CAP auto 1 24
forward_rank0_range S16_PER_SLOT_LEXICAL_BYPASS 1 0 1
forward_rank0_range S16_PREFILL_FAIR_SCHED 1 0 1
forward_rank0_range S16_SSE_PING_SECONDS 10 0 300
forward_rank0_range S16_LOOP_GUARD 1 0 1
forward_rank0_range S16_ALLOW_EMPTY_THINK 0 0 1
forward_rank0_range S16_TOOL_RESULT_LRU_MB 64 0 64
for name in S16_PRESERVE_CLEARED_TOOL_RESULTS CIS_PRESERVE_CLEARED_TOOL_RESULTS; do
    case "${!name-}" in
        0|[Ff][Aa][Ll][Ss][Ee]|[Nn][Oo]|[Oo][Ff][Ff]) RANK0_ENV+=" $name=0" ;;
    esac
    unset "$name"
done
: "${S16_SYSTEM_MESSAGE_POLICY=${S16_SYSTEM_MESSAGES-chronological}}"
case "$S16_SYSTEM_MESSAGE_POLICY" in
    chronological|fold) RANK0_ENV+=" S16_SYSTEM_MESSAGE_POLICY=$S16_SYSTEM_MESSAGE_POLICY" ;;
    *) echo "ERROR: S16_SYSTEM_MESSAGE_POLICY must be chronological or fold" >&2; exit 2 ;;
esac
unset S16_SYSTEM_MESSAGE_POLICY S16_SYSTEM_MESSAGES

# Make the consensus defaults explicit on every SSH command line.
: "${S16_MOE_EP1_TP16=0}" "${S16_MLA_QA_SHARD=1}" "${S16_LMHEAD_BF16=1}" "${S16_SP16_MIN_ROWS=64}"
# Forward only validated values, leaving other defaults to the engine.
RANK_ENV=""
forward_choice() {
    local name="$1" default="$2" pattern="^($3)$" value
    value="${!name-$default}"
    if [[ ! "$value" =~ $pattern ]]; then
        echo "ERROR: $name must match $3" >&2
        exit 2
    fi
    RANK_ENV+=" $name=$value"
}
forward_choice S16_DSA_WAYS auto 'auto|8|16'
forward_choice S16_DSA_SCORER q8 'legacy|q8'
forward_choice S16_DSA_K_PAGES 16 '8|16|32'
forward_choice S16_DSA_TOPK_MODE radix11 'legacy|radix11'
forward_choice S16_DSA_SCORE_ROWS auto 'auto|8|16|32'
forward_choice S16_MLA_LONG_MODE auto 'auto|broadcast|owner'
forward_choice S16_REG_ROUTED_GATHER 0 '0|1'
forward_choice S16_MOE_W13_PREFETCH 1 '0|1'
forward_choice S16_MOE_W13_TILE 32 '32|64'
forward_choice S16_RS16_REGISTERED_SHARD_ELEMS 163840 '163840|262144'
forward_choice S16_RS16_SWITCH_WAVE auto 'auto|2|4'
forward_choice S16_KDA_ANCESTOR_MASKS 1 '0|1'
forward_choice S16_MOE_EP2_TP8 1 '0|1'
forward_choice S16_PREFILL_DUAL_MB 1 '0|1|2'
forward_choice S16_PREFILL_RS_SLICES 4 '0|1|2|4'
forward_choice S16_MOE_TILE_POLICY auto 'auto|narrow|wide'
if [[ -n "${S16_MLA_REPLICA_TOKENS+x}" ]]; then
    value="$S16_MLA_REPLICA_TOKENS"
    # Bound the significant digits before arithmetic and force decimal even with leading zeros.
    if [[ ! "$value" =~ ^0*[0-9]{1,5}$ ]] || ((10#$value > 32768)); then
        echo "ERROR: S16_MLA_REPLICA_TOKENS must be in 0..32768" >&2
        exit 2
    fi
    RANK_ENV+=" S16_MLA_REPLICA_TOKENS=$value"
fi
for name in S16_PROFILE S16_PROFILE_ALL_RANKS; do
    if [[ -n "${!name+x}" ]]; then forward_choice "$name" 0 '0|1'; fi
done

for name in S16_MOE_EP1_TP16 S16_LMHEAD_BF16 S16_SP16_MIN_ROWS \
            S16_DSPARK_CONF_MODE S16_DSPARK_MAX_BLOCKS S16_DSPARK_GUMBEL_DRAFT S16_ENABLE_PARITY_PROBES \
            S16_AR16_TWOHOP_MAX_BYTES S16_REDUCE_POOL_THREADS S16_MLA_QA_SHARD \
            S16_REDUCE_POOL_MIN_ELEMS S16_REDUCE_SUBTREE8_MIN_ELEMS S16_REDUCE_FINAL2_MIN_ELEMS; do
    value="${!name:-}"
    if [[ -z "$value" ]]; then
        case "$name" in
            S16_DSPARK_CONF_MODE|S16_DSPARK_MAX_BLOCKS|S16_SP16_MIN_ROWS)
                if [[ -n "${!name+x}" ]]; then
                    echo "ERROR: $name must not be empty" >&2
                    exit 2
                fi
                continue ;;
            S16_MOE_EP1_TP16|S16_LMHEAD_BF16|S16_MLA_QA_SHARD)
                echo "ERROR: $name must be 0 or 1" >&2
                exit 2 ;;
            *) continue ;;
        esac
    fi
    case "$name" in
        S16_MOE_EP1_TP16|S16_LMHEAD_BF16|S16_DSPARK_GUMBEL_DRAFT|S16_MLA_QA_SHARD) limit=1; minimum=0 ;;
        S16_ENABLE_PARITY_PROBES)
            # Match the runner's nonempty, nonzero boolean without passing
            # arbitrary environment text through the remote shell.
            [[ "$value" == 0 ]] || value=1
            limit=1; minimum=0 ;;
        S16_REDUCE_POOL_THREADS) limit=8; minimum=0 ;;
        S16_AR16_TWOHOP_MAX_BYTES|S16_REDUCE_*_MIN_ELEMS)
            if [[ ! "$value" =~ ^[0-9]+$ ]]; then
                echo "ERROR: $name must be an unsigned decimal count" >&2
                exit 2
            fi
            RANK_ENV+=" $name=$value"
            continue ;;
        S16_SP16_MIN_ROWS)   limit=512; minimum=1 ;;
        S16_DSPARK_MAX_BLOCKS) limit=3; minimum=1 ;;
        S16_DSPARK_CONF_MODE)
            if [[ ! "$value" =~ ^(cond|raw_conf|raw_q|legacy_cum)$ ]]; then
                echo "ERROR: $name must be cond, raw_conf, raw_q or legacy_cum" >&2
                exit 2
            fi
            RANK_ENV+=" $name=$value"
            continue ;;
    esac
    if [[ ! "$value" =~ ^(0|[1-9][0-9]{0,2})$ ]] || ((value < minimum || value > limit)); then
        echo "ERROR: $name must be in $minimum..$limit" >&2
        exit 2
    fi
    RANK_ENV+=" $name=$value"
done

# Read key=value overrides from cluster16.conf when present
CONF_PORT="$(awk -F= '/^[[:space:]]*http_port[[:space:]]*=/ {gsub(/[[:space:]]/, "", $2); print $2}' "${CONFIG_PATH}" | tail -n1)"
CONF_GPC="$(awk -F= '/^[[:space:]]*gpc_clock_mhz[[:space:]]*=/ {gsub(/[[:space:]]/, "", $2); print $2}' "${CONFIG_PATH}" | tail -n1)"
CONF_VRM="$(awk -F= '/^[[:space:]]*vrm_pace_c[[:space:]]*=/ {gsub(/[[:space:]]/, "", $2); print $2}' "${CONFIG_PATH}" | tail -n1)"
[[ -n "${CONF_PORT}" ]] && HTTP_PORT="${CONF_PORT}"
[[ -n "${CONF_GPC}" ]] && GPC_CLOCK_MHZ="${CONF_GPC}"
[[ -n "${CONF_VRM}" ]] && VRM_PACE_C="${CONF_VRM}"

EXTRA_FLAGS="--prefill-chunk ${PREFILL_CHUNK} --vrm-pace-c ${VRM_PACE_C} --gpc-clock-mhz ${GPC_CLOCK_MHZ}"
case "${S16_DENSE_PRECISION}" in
    bf16)
        DENSE_LABEL="BF16 lossless"
        DENSE_MODE="lossless-bf16"
        ;;
    mxfp8)
        DENSE_LABEL="MXFP8 block-32 E4M3+UE8M0"
        DENSE_MODE="opt-in-mxfp8"
        EXTRA_FLAGS="${EXTRA_FLAGS} --dense-mxfp8"
        echo "WARNING: Lossy MXFP8 must pass the 4/4 DERISKED-v2 quality gate before serving." >&2
        ;;
    *)
        echo "ERROR: S16_DENSE_PRECISION must be bf16 or mxfp8 (got ${S16_DENSE_PRECISION})" >&2
        exit 2
        ;;
esac
echo "[spark16-fast] Dense precision = ${DENSE_LABEL}"

# Extract sorted rank rows: rank node_name group pos sw_port dr_port sw_ip0 sw_ip1 dr_ip0 dr_ip1 ctrl_port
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

valid_key() {
    [[ "$1" == *[![:space:]]* && "$1" != *$'\n'* && "$1" != *$'\r'* ]]
}
if [[ "$DRY_RUN" == 0 ]] && ! valid_key "$endpoint_key"; then
    echo "ERROR: export a nonempty single-line S16_KEY before launch" >&2
    exit 2
fi
if [[ -n "$admin_key" ]] && ! valid_key "$admin_key"; then
    echo "ERROR: S16_ADMIN_KEY must be a nonempty single line when provided" >&2
    exit 2
fi

# Step 1: Fail-closed preflight audit
if [[ "${DRY_RUN}" == "1" ]]; then
    echo "[dry-run] Validating topology & fail-closed preflight logic via offline selftest..."
    python3 "${SCRIPT_DIR}/fleet_preflight.py" --config "${CONFIG_PATH}" --offline-selftest
else
    if [[ "${APPLY_GPC_CAP}" == "1" ]]; then
        for row in "${RANK_ROWS[@]}"; do
            read -r _ r node _ <<< "${row}"
            ssh -o BatchMode=yes "${node}" "sudo -n nvidia-smi -lgc ${GPC_CLOCK_MHZ},${GPC_CLOCK_MHZ}"
        done
    fi
    python3 "${SCRIPT_DIR}/fleet_preflight.py" --config "${CONFIG_PATH}"
fi

# Step 2: Launch Worker Ranks 1..15 first (zero HTTP ports), then the authenticated Rank 0 endpoint
RANK0_ROW=""
for row in "${RANK_ROWS[@]}"; do
    read -r _ rank node grp pos sw_p dr_p sw_ip0 sw_ip1 dr_ip0 dr_ip1 ctrl_port <<< "${row}"
    printf -v rank_pad "%02d" "${rank}"
    rank_pack="${PACK_DIR}/rank${rank_pad}.s16p"
    dspark_pack="${PACK_DIR}/dspark_rank${rank_pad}.s16p"

    if [[ "${rank}" == "0" ]]; then
        RANK0_ROW="${row}"
        continue
    fi

    worker_cmd="ulimit -l unlimited || exit 1; mkdir -p '${LOG_DIR}' || exit 1; nohup env${RANK_ENV} '${SERVE_BIN}' --worker --lib '${ENGINE_LIB}' --cluster-conf '${CONFIG_PATH}' --rank ${rank} --world-size 16 --ep-size ${EP_SIZE} --moe-tp-size ${MOE_TP_SIZE} --pack '${rank_pack}' --dspark-pack '${dspark_pack}' --tokenizer '${TOKENIZER_PATH}' --max-slots ${MAX_SLOTS} --max-tree-nodes ${MAX_TREE_NODES} --kv-pool-tokens ${KV_POOL_TOKENS} ${EXTRA_FLAGS} >'${LOG_DIR}/rank${rank_pad}.log' 2>&1 </dev/null & echo \$! >'${LOG_DIR}/rank${rank_pad}.pid'"

    if [[ "${DRY_RUN}" == "1" ]]; then
        echo "[dry-run] Worker Rank ${rank_pad} (${node}, group=${grp}, pos=${pos}, sw=${sw_p}, dr=${dr_p}, http=NONE):"
        echo "          ssh ${node} \"${worker_cmd}\""
    else
        ssh -o BatchMode=yes "${node}" "${worker_cmd}"
    fi
done

if [[ -z "${RANK0_ROW}" ]]; then
    echo "ERROR: rank 0 missing from ${CONFIG_PATH}" >&2
    exit 2
fi

read -r _ r0 node0 grp0 pos0 sw0 dr0 _ <<< "${RANK0_ROW}"
HTTP_THREADS=$((MAX_SLOTS + 8))
BIND_FLAG="--host ${HTTP_BIND} --port ${HTTP_PORT} --http-threads ${HTTP_THREADS}"
if [[ "${ALLOW_REMOTE_BIND}" == "1" ]]; then
    BIND_FLAG="${BIND_FLAG} --allow-remote-bind"
fi

rank0_cmd="ulimit -l unlimited || exit 1; mkdir -p '${LOG_DIR}' || exit 1; nohup env${RANK_ENV}${RANK0_ENV} '${SERVE_BIN}' --lib '${ENGINE_LIB}' --cluster-conf '${CONFIG_PATH}' --rank 0 --world-size 16 --ep-size ${EP_SIZE} --moe-tp-size ${MOE_TP_SIZE} --pack '${PACK_DIR}/rank00.s16p' --dspark-pack '${PACK_DIR}/dspark_rank00.s16p' --tokenizer '${TOKENIZER_PATH}' --max-slots ${MAX_SLOTS} --max-tree-nodes ${MAX_TREE_NODES} --kv-pool-tokens ${KV_POOL_TOKENS} ${BIND_FLAG} --api-key-env S16_KEY ${EXTRA_FLAGS} >'${LOG_DIR}/rank00.log' 2>&1 </dev/null & echo \$! >'${LOG_DIR}/rank00.pid'"

if [[ "${DRY_RUN}" == "1" ]]; then
    echo "[dry-run] Coordinator Rank 00 (${node0}, group=${grp0}, pos=${pos0}, sw=${sw0}, dr=${dr0}, http=${HTTP_BIND}:${HTTP_PORT}):"
    echo "          ssh ${node0} \"${rank0_cmd}\""
    echo "[dry-run] Launch plan verified cleanly (16/16 ranks, dense precision=${DENSE_MODE})."
else
    read_keys='IFS= read -r S16_KEY && IFS= read -r S16_ADMIN_KEY && export S16_KEY S16_ADMIN_KEY || exit 1'
    printf '%s\n' "$endpoint_key" "$admin_key" | ssh -T -o BatchMode=yes "${node0}" "${read_keys}; ${rank0_cmd}"
    unset endpoint_key admin_key
    echo "spark16-fast launched across 16 nodes. Rank 0 (${node0}) HTTP listener: ${HTTP_BIND}:${HTTP_PORT}"
fi
