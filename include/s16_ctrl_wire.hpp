#ifndef S16_CTRL_WIRE_HPP_
#define S16_CTRL_WIRE_HPP_

#include <algorithm>
#include <cstddef>
#include <cstdint>
#include <string>

#include "s16_config.h"

namespace s16 {

/* ============================================================================
 * 1. 64-Byte Fail-Closed Cluster StartupAgreement + Worst-Rank UMA Voter
 * ============================================================================ */

inline constexpr uint16_t kStartupProtocolRev = 11u; // Voted prefill, scorer and fabric settings

enum StartupFlags : uint16_t {
    kStartupFlagOwnerCache8   = (1u << 0), /* 8-way intra-switch MLA OwnerCache */
    kStartupFlagDsparkEnabled = (1u << 1), /* Companion DSpark drafter requested */
    kStartupFlagTreeSpec      = (1u << 2), /* Multi-branch W<=32 tree verification */
    kStartupFlagVisionEnabled = (1u << 3), /* MoonViT3d + PatchMergerMLPV2 active */
    kStartupFlagMxfp8Dense    = (1u << 4), /* Opt-in lossy --dense-mxfp8 (default OFF = lossless BF16) */
    kStartupFlagVrmPacing     = (1u << 5), /* Closed-loop acpitz <= 81.5 C prefill guard */
    kStartupFlagRadixKdaSnap  = (1u << 6), /* Co-snapshotted MLA/DSA + KDA Radix cache */
    kStartupFlagStrictNope    = (1u << 7), /* Strict NoPE verified in MLA & DSA */
    kStartupFlagDeltaLogKda   = (1u << 8), /* Delta-Log Replay KDA tree commit */
    kStartupFlagMoeEp2Tp8     = (1u << 9), /* Bind EP8/TP2 disk shards as EP2/TP8 */
    kStartupFlagParityProbes  = (1u << 10),
    kStartupFlagDsparkLoaded  = (1u << 11),
    kStartupFlagMarkovW1Repl  = (1u << 12),
    kStartupFlagPackFailed    = (1u << 13),
    kStartupFlagMoeEp1Tp16    = (1u << 14),
    kStartupFlagMxfp8Head     = (1u << 15)
};

struct StartupAgreement {
    uint16_t protocol_rev;        /*  0..2  : kStartupProtocolRev */
    uint8_t  abi_version;         /*  2..3  : S16_ABI_VERSION (1) */
    uint8_t  world_size;          /*  3..4  : 1..64 (16 on Spark16) */
    uint8_t  ep_size;             /*  4..5  : 2, 8 or 16 */
    uint8_t  moe_tp_size;         /*  5..6  : 8, 2 or 1 */
    uint8_t  active_ibv_mtu;      /*  6..7  : S16IbvMtu (3 = IBV_MTU_1024) */
    uint8_t  gid_index;           /*  7..8  : 3 */
    uint16_t flags;               /*  8..10 : StartupFlags bitmask */
    uint16_t max_slots;           /* 10..12 : 1..256 (S16_MAX_SLOTS) */
    uint16_t max_graph_m;         /* 12..14 : e.g. 192 */
    uint16_t max_tree_nodes;      /* 14..16 : 1..32 */
    uint32_t max_model_len;       /* 16..20 : 1048576 */
    uint32_t kv_pool_tokens;      /* 20..24 : 1049600 */
    uint64_t min_avail_ram_bytes; /* 24..32 : local MemAvailable for cluster min() vote */
    uint64_t pack_digest;         /* 32..40 : FNV-1a cross-rank .s16p SHA-256 + layout digest */
    uint64_t model_cfg_digest;    /* 40..48 : FNV-1a S16ModelConfig digest */
    uint64_t runtime_env_digest;  /* 48..56 : FNV-1a wire/accuracy env flags digest */
    uint64_t topo_digest;         /* 56..64 : FNV-1a S16ClusterTopology digest */
};
static_assert(sizeof(StartupAgreement) == 64, "StartupAgreement must be exactly 64 bytes");
static_assert(alignof(StartupAgreement) == 8, "StartupAgreement must be 8-byte aligned");

inline bool verify_startup_agreement(
    const StartupAgreement& rank0,
    const StartupAgreement& peer,
    uint32_t peer_rank,
    std::string* out_err = nullptr)
{
    auto fail = [&](const char* field) -> bool {
        if (out_err) {
            *out_err = "StartupAgreement mismatch on rank " + std::to_string(peer_rank) +
                       " field: " + field;
        }
        return false;
    };
    if (rank0.protocol_rev       != peer.protocol_rev)       return fail("protocol_rev");
    if ((rank0.flags | peer.flags) & kStartupFlagPackFailed) return fail("pack_load");
    if (rank0.abi_version        != peer.abi_version)        return fail("abi_version");
    if (rank0.world_size         != peer.world_size)         return fail("world_size");
    if (rank0.ep_size            != peer.ep_size)            return fail("ep_size");
    if (rank0.moe_tp_size        != peer.moe_tp_size)        return fail("moe_tp_size");
    if (rank0.active_ibv_mtu     != peer.active_ibv_mtu)     return fail("active_ibv_mtu");
    if (rank0.gid_index          != peer.gid_index)          return fail("gid_index");
    if (rank0.flags              != peer.flags)              return fail("flags");
    if (rank0.max_slots          != peer.max_slots)          return fail("max_slots");
    if (rank0.max_graph_m        != peer.max_graph_m)        return fail("max_graph_m");
    if (rank0.max_tree_nodes     != peer.max_tree_nodes)     return fail("max_tree_nodes");
    if (rank0.max_model_len      != peer.max_model_len)      return fail("max_model_len");
    if (rank0.kv_pool_tokens     != peer.kv_pool_tokens)     return fail("kv_pool_tokens");
    if (rank0.pack_digest        != peer.pack_digest)        return fail("pack_digest");
    if (rank0.model_cfg_digest   != peer.model_cfg_digest)   return fail("model_cfg_digest");
    if (rank0.runtime_env_digest != peer.runtime_env_digest) return fail("runtime_env_digest");
    if (rank0.topo_digest        != peer.topo_digest)        return fail("topo_digest");
    if (rank0.max_slots == 0u || rank0.max_slots > S16_MAX_SLOTS) return fail("max_slots_bounds");
    return true;
}

inline uint64_t agree_cluster_min_avail_ram(
    const StartupAgreement* peers,
    size_t count) noexcept
{
    if (!peers || count == 0u) return 0ULL;
    uint64_t m = peers[0].min_avail_ram_bytes;
    for (size_t i = 1u; i < count; ++i) {
        if (peers[i].min_avail_ram_bytes < m) {
            m = peers[i].min_avail_ram_bytes;
        }
    }
    return m;
}

/* ============================================================================
 * 2. 32-Byte Coherent HOST_NUMA Direct-MR Registration Descriptor (4 HCAs)
 * ============================================================================ */

struct DirectSlabMrInfo {
    uint64_t vaddr;           /*  0..8  : coherent HOST_NUMA virtual base address */
    uint32_t slab_bytes;      /*  8..12 : total registered Direct-MR byte size */
    uint32_t rkey_sw[2];      /* 12..20 : remote keys for sw_r0 and sw_r1 */
    uint32_t rkey_dr[2];      /* 20..28 : remote keys for dr_r0 and dr_r1 */
    uint32_t layout_checksum; /* 28..32 : FNV-1a32 checksum of DirectSlabLayout */
};
static_assert(sizeof(DirectSlabMrInfo) == 32, "DirectSlabMrInfo must be exactly 32 bytes");
static_assert(alignof(DirectSlabMrInfo) == 8, "DirectSlabMrInfo must be 8-byte aligned");

/* ============================================================================
 * 3. 24-Byte Lockstep StepCmdHeader ("S16M") & Deterministic Opcodes
 * ============================================================================ */

inline constexpr uint32_t kStepCmdMagic   = 0x4D363153u; /* "S16M" little-endian */
inline constexpr uint32_t kBurstCmdMagic  = 0x42363153u; /* "S16B" little-endian */

enum class StepOpcode : uint16_t {
    CMD_NOP                 = 0,
    CMD_SHUTDOWN            = 1,
    CMD_RESET_SLOT          = 2,
    CMD_TRUNCATE_SLOT       = 3,
    CMD_FORWARD_DECODE      = 4,
    CMD_FORWARD_PREFILL     = 5,
    CMD_DRAFT_DSPARK        = 6,
    CMD_TREE_VERIFY         = 7,
    CMD_SAMPLE_SYNC         = 8,
    CMD_SET_SLOT_SEED       = 9,
    CMD_PARK_SLOT_RADIX     = 10, /* Snapshots OwnerCache MLA/DSA pages + KDA state */
    CMD_RESUME_SLOT_RADIX   = 11, /* Attaches COW pages + restores KDA state */
    CMD_KV_VMM_OP           = 12, /* Two-vote elastic 2 MiB VMM slab grow/shrink */
    CMD_CTRL_TCP_SYNC       = 13, /* FIFO barrier between RDMA ctrl ring & TCP fallback */
    CMD_PREFIX_SHARE        = 14, /* Cross-slot shared system prompt COW attach */
    CMD_VISION_ENCODE       = 15, /* MoonViT3d + PatchMergerMLPV2 encode */
    CMD_VISION_BCAST        = 16, /* Broadcast encoded visual tokens */
    CMD_SET_GRAMMAR_MASK    = 17, /* Constrained JSON Schema state transition */
    CMD_THERMAL_PACE_SYNC   = 18, /* Cluster-max acpitz VRM thermal pacing state */
    CMD_HEALTH_PING         = 19,
    CMD_FORWARD_PREFILL_BATCH = 20
};

enum StepCmdFlags : uint16_t {
    kStepFlagCoalescedTrunc = (1u << 0), /* Prepends step t CoalescedTruncateItem(s) */
    kStepFlagCompactPrefill = (1u << 1), /* Uses CompactPrefillBurst 4B/tok encoding */
    kStepFlagThermalPace    = (1u << 2), /* Reserved. Thermal sync precedes work admission. */
    kStepFlagTreeVerify     = (1u << 3), /* Carries WireTreeCmd payload(s) */
    kStepFlagSp16Ep16       = (1u << 4), /* Sequence-parallel SP=16 + EP=16 prefill mode */
    kStepFlagGrammarActive  = (1u << 5)  /* Vocabulary bitmask armed on verify rows */
};

struct StepCmdHeader {
    uint32_t magic;         /*  0..4  : kStepCmdMagic ("S16M") */
    uint16_t opcode;        /*  4..6  : StepOpcode */
    uint16_t flags;         /*  6..8  : StepCmdFlags */
    uint32_t count;         /*  8..12 : row count M or item count */
    uint32_t payload_bytes; /* 12..16 : byte length immediately following header */
    uint64_t step_seq;      /* 16..24 : 64-bit monotonic lockstep command sequence */

    constexpr bool valid_magic() const noexcept { return magic == kStepCmdMagic; }
};
static_assert(sizeof(StepCmdHeader) == 24, "StepCmdHeader must be exactly 24 bytes");
static_assert(alignof(StepCmdHeader) == 8, "StepCmdHeader must be 8-byte aligned");

/* ============================================================================
 * 4. Wire Payloads: Row Metadata, W<=32 Speculative Tree, Coalesced Truncate,
 *    Multi-Frame Prefill Burst ("S16B"), and Closed-Loop VRM Thermal Pacing
 * ============================================================================ */

struct WireRowMeta {
    int32_t slot;       /* 0 .. S16_MAX_SLOTS-1 (0..255) */
    int32_t pos;        /* 0 .. max_model_len-1 */
    int32_t token_id;   /* 0 .. vocab_size-1 */
    int32_t parent_row; /* -1 for slot root, else batch index of predecessor or tree parent */
};
static_assert(sizeof(WireRowMeta) == 16, "WireRowMeta must be 16 bytes");

// Tokens follow each descriptor in input order. Snapshot offsets count
// rows from the start of this slice. Zero terminates the ordered list.
struct WirePrefillSlice {
    uint64_t salt;
    uint64_t seed;
    uint32_t slot, start_pos, count;
    uint32_t snap_rows[3];
    float temperature, top_p;
    int32_t top_k;
    uint32_t reserved;
};
static_assert(sizeof(WirePrefillSlice) == 56);

// Device spans reference the packed row array. Each rank allocates its own
// snapshot IDs before launch, then publishes the completed states together.
struct PrefillSpan {
    uint32_t slot, first, count;
    uint32_t snap_rows[3], snap_ids[3];
};
static_assert(sizeof(PrefillSpan) == 36);

// CMD_DRAFT_DSPARK carries count descriptors in active-slot order.
// Each GPU owns its tap history. The CPU simulator sends one descriptor
// followed by its reference prefix tensor.
struct WireDsparkDraft {
    uint32_t slot;
    int32_t anchor_pos;
    int32_t anchor_token;
    uint32_t depth;
    uint32_t proposal_offset = 0u; // Prior rows in the uncommitted draft suffix.
    float temperature = 0.0f; // Driver sets zero to disable proposal coupling.
    float top_p = 1.0f;
    uint32_t reserved_zero = 0u;
    uint64_t philox_seed = 0u;
    uint64_t philox_step = 0u;
};
static_assert(sizeof(WireDsparkDraft) == 48 && offsetof(WireDsparkDraft, philox_seed) == 32);

inline constexpr uint32_t kMaxWireTreeNodes = 32u;

enum class SpecVerifyMode : uint8_t {
    kGreedy      = 0u, /* T == 0 exact longest matching root-to-leaf walk + bonus argmax */
    kSharedGumbel= 1u, /* Deterministic Philox4x32 Gumbel-Max coupling */
    kBlockVerify = 2u, /* Sun et al. sequence-level optimal block verification */
    kOtFork      = 3u  /* Exact multi-branch Optimal-Transport residual mass coupling */
};

struct WireTreeNode {
    int32_t  token_id;   /*  0..4  : candidate token ID (node 0 = accepted anchor token) */
    int16_t  parent_idx; /*  4..6  : -1 for root node 0; 0..i-1 for child node i */
    uint16_t depth;      /*  6..8  : 0 for root node 0; parent.depth + 1 for child */
    float    draft_prob; /*  8..12 : proposal q(token_id | prefix) in [0, 1] */
    float    confidence; /* 12..16 : DSpark confidence_head score in [0, 1] */
};
static_assert(sizeof(WireTreeNode) == 16, "WireTreeNode must be 16 bytes");

struct WireTreeCmd {
    int32_t      slot;             /*   0..4   : target request slot (0..255) */
    int32_t      base_pos;         /*   4..8   : sequence position of root node 0 */
    uint16_t     num_nodes;        /*   8..10  : active tree node count W in 1..32 */
    uint8_t      verify_mode;      /*  10..11  : SpecVerifyMode */
    uint8_t      grammar_armed;    /*  11..12  : 1 if post-</think> JSON schema active */
    float        temperature;      /*  12..16  : sampling temperature (0.0f = greedy) */
    float        top_p;            /*  16..20  : nucleus threshold in (0, 1] */
    uint32_t     reserved_zero;    /*  20..24  : 0 */
    uint64_t     philox_seed;      /*  24..32  : deterministic request RNG seed */
    uint64_t     philox_step;      /*  32..40  : step counter for Philox4x32 */
    WireTreeNode nodes[kMaxWireTreeNodes]; /* 40..552 : topological order tree nodes */

    constexpr bool validate_topology() const noexcept {
        if (slot < 0 || static_cast<uint32_t>(slot) >= S16_MAX_SLOTS) return false;
        if (base_pos < 0) return false;
        if (num_nodes == 0u || num_nodes > kMaxWireTreeNodes) return false;
        if (nodes[0].parent_idx != -1 || nodes[0].depth != 0u) return false;
        for (uint16_t i = 1u; i < num_nodes; ++i) {
            const int16_t p = nodes[i].parent_idx;
            if (p < 0 || static_cast<uint16_t>(p) >= i) return false;
            if (nodes[i].depth != static_cast<uint16_t>(nodes[p].depth + 1u)) return false;
            if (nodes[i].draft_prob < 0.0f || nodes[i].draft_prob > 1.0001f) return false;
        }
        return true;
    }

    /* Reconstructs root-to-leaf node index path [0, ..., leaf_idx] into out_path (returns length tau) */
    constexpr uint32_t extract_root_to_leaf_path(
        uint16_t leaf_idx,
        uint16_t out_path[kMaxWireTreeNodes]) const noexcept
    {
        if (leaf_idx >= num_nodes) return 0u;
        uint16_t rev[kMaxWireTreeNodes]{};
        uint32_t len = 0u;
        int16_t cur = static_cast<int16_t>(leaf_idx);
        while (cur >= 0 && len < kMaxWireTreeNodes) {
            rev[len++] = static_cast<uint16_t>(cur);
            cur = nodes[cur].parent_idx;
        }
        for (uint32_t i = 0u; i < len; ++i) {
            out_path[i] = rev[len - 1u - i];
        }
        return len;
    }
};
static_assert(sizeof(WireTreeCmd) == 552, "WireTreeCmd must be exactly 552 bytes");
static_assert(alignof(WireTreeCmd) == 8, "WireTreeCmd must be 8-byte aligned");

enum CoalescedTruncateFlags : uint16_t {
    kTruncFlagCommitRadixSnap = (1u << 0), /* Snapshot MLA/DSA page + KDA state into Radix cache */
    kTruncFlagFinishedEos     = (1u << 1), /* Slot hit EOS / stop token after commit */
    kTruncFlagReplayDeltaLog  = (1u << 2)  /* Replay accepted_path_mask on KDA ssm_state + conv_state */
};

struct CoalescedTruncateItem {
    int32_t  slot;               /*  0..4  : 0..255 */
    int32_t  new_seq_len;        /*  4..8  : logical sequence length after commit */
    int32_t  committed_count;    /*  8..12 : number of accepted tokens tau (1..32) */
    int32_t  bonus_token_id;     /* 12..16 : bonus token sampled from accepted leaf */
    int16_t  accepted_tree_leaf; /* 16..18 : winning leaf node index in 0..31 */
    uint16_t flags;              /* 18..20 : CoalescedTruncateFlags */
    uint32_t accepted_path_mask; /* 20..24 : bitmask of accepted node indices (0..31) */
};
static_assert(sizeof(CoalescedTruncateItem) == 24, "CoalescedTruncateItem must be 24 bytes");

// A full Radix resume sends 4 MiB of token IDs plus slot metadata and
// optional accepted paths. Keep the entire burst inside the 48-credit window.
inline constexpr uint8_t kMaxPrefillBurstFrames = 16u;
inline constexpr size_t kMaxCtrlPayloadBytes = kMaxPrefillBurstFrames * 327560u;

struct CompactPrefillBurstHeader {
    uint32_t magic;              /*  0..4  : kBurstCmdMagic ("S16B") */
    uint16_t burst_id;           /*  4..6  : monotonic burst identifier */
    uint8_t  frame_idx;          /*  6..7  : 0 .. total_frames-1 */
    uint8_t  total_frames;       /*  7..8  : 1 .. kMaxPrefillBurstFrames */
    int32_t  slot;               /*  8..12 : target request slot (0..255) */
    int32_t  start_pos;          /* 12..16 : starting token position of this frame */
    uint32_t frame_tokens;       /* 16..20 : int32_t token IDs following this header */
    uint32_t total_burst_tokens; /* 20..24 : total tokens across all frames of burst */

    constexpr bool valid_magic() const noexcept { return magic == kBurstCmdMagic; }
};
static_assert(sizeof(CompactPrefillBurstHeader) == 24, "CompactPrefillBurstHeader must be 24 bytes");

enum class ThermalThrottleLevel : uint8_t {
    kNominal          = 0u, /* max_acpitz < 78.0 C: 0 us pause, full 4096-tok chunks */
    kProportionalPace = 1u, /* 78.0 C <= max_acpitz < 81.5 C: linear 10..40 ms pause */
    kCooldownHold     = 2u, /* 81.5 C <= max_acpitz < 84.5 C: hold until <= 79.5 C */
    kEmergencyAbort   = 3u  /* >= 84.5 C (1.0 C below 85.5 C hardware cutoff): abort prefill */
};

struct ThermalPaceState {
    static constexpr uint32_t kDecodeInterval = 16u;
    static constexpr uint32_t kCooldownPollUs = 100000u;
    static constexpr uint32_t kMaxPaceUs = 40000u;
    static constexpr uint32_t kCooldownTimeoutSeconds = 60u;

    float    max_vrm_acpitz_c;  /*  0..4  : cluster worst-rank motherboard VRM acpitz (C) */
    float    max_gpu_temp_c;    /*  4..8  : cluster worst-rank GPU die temperature (C) */
    uint32_t worst_vrm_rank;    /*  8..12 : rank 0..15 reporting max_vrm_acpitz_c */
    uint32_t pace_sleep_us;     /* 12..16 : mandatory inter-chunk pause in microseconds */
    uint16_t gpc_clock_cap_mhz; /* 16..18 : 2200 MHz locked GPC cap */
    uint8_t  throttle_level;    /* 18..19 : ThermalThrottleLevel */
    uint8_t  in_cooldown_hold;  /* 19..20 : hysteresis latch until 2 C below the hold threshold */
    uint32_t chunk_max_tokens;  /* 20..24 : dynamically scaled prefill chunk (512..8192) */

    // A zero-initialized config uses the hardware guard. Callers may lower it.
    static constexpr float hold_threshold(float requested_c) noexcept {
        return requested_c > 0.0f && requested_c < S16_GB10_VRM_PACE_HOLD_C
            ? requested_c : S16_GB10_VRM_PACE_HOLD_C;
    }

    static constexpr ThermalPaceState compute(
        float worst_acpitz_c,
        float worst_gpu_c,
        uint32_t worst_rank,
        bool prev_in_cooldown = false,
        float requested_hold_c = S16_GB10_VRM_PACE_HOLD_C) noexcept
    {
        ThermalPaceState s{};
        s.max_vrm_acpitz_c  = worst_acpitz_c;
        s.max_gpu_temp_c    = worst_gpu_c;
        s.worst_vrm_rank    = worst_rank;
        s.gpc_clock_cap_mhz = S16_GB10_GPC_CLOCK_CAP_MHZ;

        const float hold_c = hold_threshold(requested_hold_c);
        const float resume_c = hold_c - (S16_GB10_VRM_PACE_HOLD_C - S16_GB10_VRM_COOLDOWN_RESUME_C);
        if (worst_acpitz_c >= S16_GB10_VRM_HARD_TRIP_C - 1.0f) {
            s.throttle_level   = static_cast<uint8_t>(ThermalThrottleLevel::kEmergencyAbort);
            s.in_cooldown_hold = 1u;
            s.pace_sleep_us    = 250000u;
            s.chunk_max_tokens = 0u;
            return s;
        }
        if (worst_acpitz_c >= hold_c || (prev_in_cooldown && worst_acpitz_c > resume_c)) {
            s.throttle_level   = static_cast<uint8_t>(ThermalThrottleLevel::kCooldownHold);
            s.in_cooldown_hold = 1u;
            s.pace_sleep_us    = kCooldownPollUs;
            s.chunk_max_tokens = 0u;
            return s;
        }
        if (worst_acpitz_c >= S16_GB10_VRM_PACE_WARN_C) {
            const float frac =
                (worst_acpitz_c - S16_GB10_VRM_PACE_WARN_C) /
                (hold_c - S16_GB10_VRM_PACE_WARN_C);
            s.throttle_level   = static_cast<uint8_t>(ThermalThrottleLevel::kProportionalPace);
            s.in_cooldown_hold = 0u;
            s.pace_sleep_us    = static_cast<uint32_t>(10000.0f + frac * (kMaxPaceUs - 10000u));
            s.chunk_max_tokens = (frac > 0.5f) ? 1024u : 2048u;
            return s;
        }
        s.throttle_level   = static_cast<uint8_t>(ThermalThrottleLevel::kNominal);
        s.in_cooldown_hold = 0u;
        s.pace_sleep_us    = 0u;
        s.chunk_max_tokens = 8192u;
        return s;
    }

    // PAIR_AG16 returns interleaved (VRM, GPU) pairs in rank order. Always
    // start at rank zero so all ranks report the same winner on exact ties.
    static constexpr ThermalPaceState from_rank_pairs(
        const float* pairs, uint32_t count, bool prev_in_cooldown, float requested_hold_c) noexcept
    {
        uint32_t worst = 0u;
        float gpu = pairs[1];
        for (uint32_t r = 1u; r < count; ++r) {
            if (pairs[2u * r] > pairs[2u * worst]) worst = r;
            if (pairs[2u * r + 1u] > gpu) gpu = pairs[2u * r + 1u];
        }
        return compute(pairs[2u * worst], gpu, worst, prev_in_cooldown, requested_hold_c);
    }
};
static_assert(sizeof(ThermalPaceState) == 24, "ThermalPaceState must be 24 bytes");

} // namespace s16

#endif /* S16_CTRL_WIRE_HPP_ */
