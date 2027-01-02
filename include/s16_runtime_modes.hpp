#ifndef S16_RUNTIME_MODES_HPP_
#define S16_RUNTIME_MODES_HPP_

#include <array>
#include <cstdint>
#include <cstdlib>
#include <cstring>
#include <initializer_list>
#include <utility>

namespace s16 {

enum class MlaLongMode : uint32_t { Auto, Broadcast, Owner };
enum class PrefillMode : uint32_t { Unsplit = 0, Hybrid = 1, Dual = 2 };
inline constexpr uint32_t kMaxMlaReplicaTokens = 32768u;

constexpr bool parse_bounded_decimal(const char* value, uint32_t limit, uint32_t& out) noexcept {
    if (!value || !*value) return false;
    uint64_t n = 0;
    for (; *value; ++value) {
        if (*value < '0' || *value > '9') return false;
        n = 10u * n + uint32_t(*value - '0');
        if (n > limit) return false;
    }
    out = static_cast<uint32_t>(n);
    return true;
}

constexpr uint32_t parse_sp16_rows(const char* value) noexcept {
    uint32_t rows = 0u;
    return parse_bounded_decimal(value, 512u, rows) ? rows : 0u;
}

// Fixed-width canonical values for both the control-plane digest and the
// runner vote. Unset and explicitly defaulted options are interchangeable.
// Keep invalid overrides in the vote so every peer exits the same phase.
struct RuntimeModes {
    uint32_t dsa_ways = 0; // auto, resolved per prefill
    uint32_t dsa_q8 = 1;
    uint32_t dsa_k_pages = 16;
    uint32_t dsa_radix11 = 1;
    uint32_t dsa_score_rows = 0;
    MlaLongMode mla_long = MlaLongMode::Auto;
    uint32_t reg_routed_gather = 0;
    uint32_t moe_w13_prefetch = 1;
    uint32_t moe_w13_tile = 32;
    uint32_t rs16_registered_shard_elems = 163840;
    uint32_t rs16_switch_wave = 0;
    uint32_t kda_ancestor_masks = 1;
    uint32_t sp16_rows = 64;
    uint32_t profile = 0;
    uint32_t profile_all_ranks = 0;
    uint32_t moe_ep2_tp8 = 1;
    PrefillMode prefill_dual_mb = PrefillMode::Hybrid;
    uint32_t prefill_rs_slices = 4;
    uint32_t moe_tile_policy = 0;
    uint32_t mla_replica_tokens = kMaxMlaReplicaTokens;
    uint32_t valid = 1;

    bool operator==(const RuntimeModes&) const = default;

    template<class Get>
    static RuntimeModes parse(Get get) noexcept {
        RuntimeModes m;
        using Choice = std::pair<const char*, uint32_t>;
        auto option = [&](const char* name, uint32_t fallback, std::initializer_list<Choice> choices) {
            const char* value = get(name);
            if (!value) return fallback;
            for (auto [text, code] : choices)
                if (std::strcmp(value, text) == 0) return code;
            m.valid = 0;
            return fallback;
        };
        auto flag = [&](const char* name, uint32_t fallback = 0) {
            return option(name, fallback, {{"0", 0}, {"1", 1}});
        };
        m.dsa_ways = option("S16_DSA_WAYS", m.dsa_ways, {{"auto", 0}, {"8", 8}, {"16", 16}});
        m.dsa_q8 = option("S16_DSA_SCORER", m.dsa_q8, {{"legacy", 0}, {"q8", 1}});
        m.dsa_k_pages = option("S16_DSA_K_PAGES", 16, {{"8", 8}, {"16", 16}, {"32", 32}});
        m.dsa_radix11 = option("S16_DSA_TOPK_MODE", m.dsa_radix11, {{"legacy", 0}, {"radix11", 1}});
        m.dsa_score_rows = option("S16_DSA_SCORE_ROWS", 0, {{"auto", 0}, {"8", 8}, {"16", 16}, {"32", 32}});
        m.mla_long = static_cast<MlaLongMode>(option("S16_MLA_LONG_MODE", 0,
            {{"auto", 0}, {"broadcast", 1}, {"owner", 2}}));
        m.reg_routed_gather = flag("S16_REG_ROUTED_GATHER");
        m.moe_w13_prefetch = flag("S16_MOE_W13_PREFETCH", m.moe_w13_prefetch);
        m.moe_w13_tile = option("S16_MOE_W13_TILE", 32, {{"32", 32}, {"64", 64}});
        m.rs16_registered_shard_elems = option("S16_RS16_REGISTERED_SHARD_ELEMS", 163840,
            {{"163840", 163840}, {"262144", 262144}});
        m.rs16_switch_wave = option("S16_RS16_SWITCH_WAVE", 0, {{"auto", 0}, {"2", 2}, {"4", 4}});
        m.kda_ancestor_masks = flag("S16_KDA_ANCESTOR_MASKS", m.kda_ancestor_masks);
        m.profile = flag("S16_PROFILE");
        m.profile_all_ranks = flag("S16_PROFILE_ALL_RANKS");
        m.moe_ep2_tp8 = option("S16_MOE_EP2_TP8", 1, {{"0", 0}, {"1", 1}});
        m.prefill_dual_mb = static_cast<PrefillMode>(option("S16_PREFILL_DUAL_MB", 1,
            {{"0", 0}, {"1", 1}, {"2", 2}}));
        m.prefill_rs_slices = option("S16_PREFILL_RS_SLICES", 4,
            {{"0", 0}, {"1", 1}, {"2", 2}, {"4", 4}});
        m.moe_tile_policy = option("S16_MOE_TILE_POLICY", 0, {{"auto", 0}, {"narrow", 1}, {"wide", 2}});
        if (const char* value = get("S16_MLA_REPLICA_TOKENS")) {
            if (!parse_bounded_decimal(value, kMaxMlaReplicaTokens, m.mla_replica_tokens)) m.valid = 0;
        }
        if (const char* value = get("S16_SP16_MIN_ROWS")) {
            if (auto n = parse_sp16_rows(value)) m.sp16_rows = n;
            else m.valid = 0;
        }
        return m;
    }

    static RuntimeModes from_env() noexcept {
        return parse([](const char* name) { return std::getenv(name); });
    }
};
static_assert(sizeof(RuntimeModes) == 21u * sizeof(uint32_t));

inline bool agree_runtime_modes(const std::array<RuntimeModes, 16>& votes) noexcept {
    for (const auto& vote : votes)
        if (!vote.valid || vote != votes.front()) return false;
    return true;
}

} // namespace s16
#endif
