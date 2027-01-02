#include "s16_decode_scheduler.hpp"

#include <algorithm>
#include <chrono>
#include <cmath>
#include <cstdlib>
#include <cstring>
#include <iterator>
#include <limits>
#include <thread>

#if defined(__linux__) && defined(__aarch64__)
#include <pthread.h>
#include <sched.h>
#include <unistd.h>
#endif

#include "s16_cpu_ref.hpp"
#include "s16_gpu_engine.cuh"

namespace s16::engine {

SchedulerConfig SchedulerConfig::from_env() noexcept {
    auto bounded = [](const char* name, uint32_t fallback, uint32_t low, uint32_t high) {
        const char* value = std::getenv(name);
        if (!value || !*value) return fallback;
        char* end = nullptr;
        const long n = std::strtol(value, &end, 10);
        return *end ? fallback : static_cast<uint32_t>(std::clamp<long>(n, low, high));
    };
    auto enabled = [](const char* name, bool fallback) {
        const char* value = std::getenv(name);
        return value ? std::strcmp(value, "1") == 0 : fallback;
    };
    SchedulerConfig cfg;
    auto& d = cfg.decode;
    d.budget_8  = bounded("S16_DECODE_BUDGET_8", d.budget_8, 8u, kMaxDecodeRows);
    d.budget_16 = bounded("S16_DECODE_BUDGET_16", d.budget_16, 16u, kMaxDecodeRows);
    d.budget_32 = bounded("S16_DECODE_BUDGET_32", d.budget_32, 32u, kMaxDecodeRows);
    // Only canonical 1..24 overrides the automatic tiers, as in the launcher.
    if (const char* cap = std::getenv("S16_DECODE_SLOT_CAP"); cap && *cap != '0')
        parse_bounded_decimal(cap, 24u, d.slot_cap);
    cfg.sp16_min_rows = s16::sp16_min_rows(std::getenv("S16_SP16_MIN_ROWS"));
    cfg.exact_rows = enabled("S16_DECODE_EXACT_ROWS", cfg.exact_rows);
    cfg.per_slot_lexical_bypass = enabled("S16_PER_SLOT_LEXICAL_BYPASS", cfg.per_slot_lexical_bypass);
    cfg.fair_prefill = enabled("S16_PREFILL_FAIR_SCHED", cfg.fair_prefill);
    cfg.allow_empty_think = enabled("S16_ALLOW_EMPTY_THINK", cfg.allow_empty_think);
    cfg.profile = enabled("S16_PROFILE", cfg.profile);
    return cfg;
}

namespace {

#if defined(__linux__) && defined(__aarch64__)
inline void pin_gb10_engine_thread(const s16_engine_s* eng) noexcept {
    thread_local const s16_engine_s* s_pinned_eng = nullptr;
    if (s_pinned_eng == eng || eng->init_cfg.world_size != 16u ||
        (eng->init_cfg.init_flags & (S16_INIT_FLAG_CPU_BACKEND | S16_INIT_FLAG_SIM_FABRIC)) != 0u ||
        eng->init_cfg.external_fabric_hub || !gpu_engine::lookup_engine_gpu_runner(eng) ||
        ::sysconf(_SC_NPROCESSORS_ONLN) < 20) return;

    // GB10 core 9 is an X925 outside the RDMA and reduction pools.
    cpu_set_t cpus;
    CPU_ZERO(&cpus);
    CPU_SET(9, &cpus);
    // Attempt once per engine thread even if its cpuset excludes core 9.
    (void)::pthread_setaffinity_np(::pthread_self(), sizeof(cpus), &cpus);
    s_pinned_eng = eng;
}
#endif

inline void update_xtml_think_tracking(
    const S16ModelConfig& cfg,
    const EngineVocabTable& vocab,
    RequestSlotState& sl,
    int32_t tok)
{
    /* Advance per-slot `</think>`-deferred JSON Schema grammar state if active! */
    if (sl.has_grammar && sl.grammar_state.grammar != nullptr) {
        (void)sl.grammar_state.advance_token(cfg, vocab, tok);
        sl.in_think_channel =
            (sl.grammar_state.phase == EngineDeferredGrammarState::Phase::kDormantInThink);
        sl.grammar_armed =
            (sl.grammar_state.phase == EngineDeferredGrammarState::Phase::kActiveInResponse);
        return;
    }

    /* Tag-name-verified `<|open|>think ... <|close|>think<|sep|>` channel tracker */
    if (tok == cfg.xtml_open_token_id) {
        if (sl.saw_xtml_close && sl.xtml_close_hdr_buf == "think" && sl.in_think_channel) {
            sl.in_think_channel = false;
            if (sl.has_grammar) sl.grammar_armed = true;
        }
        sl.saw_xtml_open  = true;
        sl.saw_xtml_close = false;
        sl.xtml_close_hdr_buf.clear();
        return;
    }
    if (tok == cfg.xtml_close_token_id) {
        sl.saw_xtml_close = true;
        sl.saw_xtml_open  = false;
        sl.xtml_close_hdr_buf.clear();
        return;
    }
    if (tok == cfg.xtml_sep_token_id) {
        if (sl.saw_xtml_close && sl.xtml_close_hdr_buf == "think" && sl.in_think_channel) {
            sl.in_think_channel = false;
            if (sl.has_grammar) sl.grammar_armed = true;
        }
        sl.saw_xtml_open  = false;
        sl.saw_xtml_close = false;
        sl.xtml_close_hdr_buf.clear();
        return;
    }
    if (sl.saw_xtml_close && vocab.is_valid_ordinary_token(tok)) {
        sl.xtml_close_hdr_buf.append(vocab.token_bytes(tok));
        if (sl.xtml_close_hdr_buf.size() > 16u) {
            sl.saw_xtml_close = false;
            sl.xtml_close_hdr_buf.clear();
        }
    }
}

inline bool is_stop_token(
    const S16ModelConfig& cfg,
    const RequestSlotState& sl,
    int32_t tok,
    uint32_t& out_finish_flag) noexcept
{
    out_finish_flag = 0u;
    /* Note: when grammar reaches kCompletedResponse or fails closed to EOS, always allow EOS stop
     * so JSON-constrained responses terminate cleanly even if caller set IGNORE_EOS; while inside
     * <think>, block premature EOS. */
    const bool grammar_completed_or_dead =
        sl.has_grammar &&
        (sl.grammar_state.phase == EngineDeferredGrammarState::Phase::kCompletedResponse ||
         sl.grammar_state.phase == EngineDeferredGrammarState::Phase::kDead);
    if (grammar_completed_or_dead && tok == cfg.eos_token_id) {
        out_finish_flag = S16_TOK_FLAG_FINISHED_EOS;
        return true;
    }
    if ((sl.req_flags & S16_REQ_FLAG_IGNORE_EOS) == 0u &&
        !(sl.has_grammar && sl.in_think_channel)) {
        if (tok == cfg.eos_token_id || tok == S16_TOK_LEGACY_EOS) {
            out_finish_flag = S16_TOK_FLAG_FINISHED_EOS;
            return true;
        }
    }
    for (uint8_t i = 0u; i < sl.num_stop_tokens && i < 4u; ++i) {
        if (tok == sl.stop_token_ids[i]) {
            out_finish_flag = S16_TOK_FLAG_FINISHED_STOP;
            return true;
        }
    }
    return false;
}

inline float compute_selected_token_logprob(
    const float* row_logits,
    uint32_t vocab_size,
    int32_t selected_tok) noexcept
{
    if (!row_logits || vocab_size == 0u || selected_tok < 0 ||
        static_cast<uint32_t>(selected_tok) >= vocab_size) {
        return 0.0f;
    }
    const float sel_l = row_logits[selected_tok];
    if (!std::isfinite(sel_l)) {
        return -100.0f;
    }
    double max_l = -std::numeric_limits<double>::infinity();
    for (uint32_t v = 0u; v < vocab_size; ++v) {
        if (std::isfinite(row_logits[v]) && static_cast<double>(row_logits[v]) > max_l) {
            max_l = static_cast<double>(row_logits[v]);
        }
    }
    if (!std::isfinite(max_l)) return -100.0f;
    double sum_exp = 0.0;
    for (uint32_t v = 0u; v < vocab_size; ++v) {
        if (std::isfinite(row_logits[v])) {
            sum_exp += std::exp(static_cast<double>(row_logits[v]) - max_l);
        }
    }
    if (!(sum_exp > 0.0)) return -100.0f;
    return static_cast<float>((static_cast<double>(sel_l) - max_l) - std::log(sum_exp));
}

inline void fail_closed_row_to_eos(
    float* row,
    uint32_t vocab_size,
    int32_t eos_tok) noexcept
{
    const float neg_inf = -std::numeric_limits<float>::infinity();
    const uint32_t safe_eos =
        (eos_tok >= 0 && static_cast<uint32_t>(eos_tok) < vocab_size)
            ? static_cast<uint32_t>(eos_tok)
            : (vocab_size - 1u);
    const float saved = std::isfinite(row[safe_eos]) ? row[safe_eos] : 0.0f;
    for (uint32_t v = 0u; v < vocab_size; ++v) {
        row[v] = neg_inf;
    }
    row[safe_eos] = saved;
}

// Look up each local source once, before deciding which slots need a
// neural draft. A structural or edited match remains a proposal, but
// only a literal match covering the requested neural block permits bypass.
bool append_lexical_proposals(const RequestSlotState& sl, uint32_t max_tokens, uint32_t depth,
                              std::vector<DraftCandidateBranch>& candidates) {
    if (!max_tokens) return false;
    using Source = DraftCandidateBranch::Source;
    int32_t tokens[kMaxWireTreeNodes];
    float confidence[kMaxWireTreeNodes];
    bool covered = false;
    auto append = [&](uint32_t count, Source source, bool strong_exact) {
        if (!count) return;
        if (strong_exact && count >= depth && confidence[0] >= 0.92f) covered = true;
        auto& b = candidates.emplace_back();
        b.source = source;
        b.tokens.assign(tokens, tokens + count);
        b.probs.assign(confidence, confidence + count);
        b.confidences = b.probs;
    };

    uint32_t match = 0u;
    bool exact = false;
    const uint32_t sam_n = sl.sam_index.propose_continuation(
        sl.tokens.data(), sl.tokens.size(), max_tokens, tokens, confidence, &match, 2u, &exact);
    if (sam_n && !exact && match < 5u) {
        for (uint32_t j = 0u; j < sam_n; ++j) confidence[j] *= 0.78f;
    } else if (sam_n && exact && match >= 6u) {
        for (uint32_t j = 1u; j < sam_n; ++j) confidence[j] = confidence[j - 1u] * 0.95f;
    }
    append(sam_n, exact ? Source::kSam : Source::kStructuralSam, exact && match >= 6u);

    bool strong_exact = false;
    const uint32_t pld_n = sl.prompt_lookup.propose_suffix(
        sl.tokens.data(), sl.tokens.size(), max_tokens, tokens, confidence, &strong_exact);
    append(pld_n, Source::kPromptLookup, strong_exact);
    return covered;
}

uint32_t dspark_block_limit() noexcept {
    const char* value = std::getenv("S16_DSPARK_MAX_BLOCKS");
    if (value && value[0] >= '1' && value[0] <= '3' && !value[1])
        return static_cast<uint32_t>(value[0] - '0');
    return kDsparkMaxBlocks;
}

// Look past the primary draft without inserting speculative tokens into either index.
void extend_dspark_backbone(const RequestSlotState& sl, uint32_t tree_cap, DraftCandidateBranch& b0) {
    const size_t depth = b0.tokens.size();
    if (tree_cap < 10u || b0.source != DraftCandidateBranch::Source::kDSpark ||
        depth < kDsparkMinLeafDepth || depth > S16_DSPARK_BLOCK_SIZE || b0.probs.size() != depth ||
        b0.confidences.size() != depth || !(b0.probs.back() >= 0.35f)) return;

    int32_t tail_ctx[24];
    static_assert(16u + S16_DSPARK_BLOCK_SIZE <= std::size(tail_ctx));
    const size_t history = std::min<size_t>(16u, sl.tokens.size());
    std::copy(sl.tokens.end() - history, sl.tokens.end(), tail_ctx);
    std::copy(b0.tokens.begin(), b0.tokens.end(), tail_ctx + history);
    const size_t tail_n = history + depth;
    const uint32_t max_ext = std::min(kDsparkMaxLeafExtension, tree_cap - 1u - static_cast<uint32_t>(depth));
    int32_t ext_toks[kDsparkMaxLeafExtension];
    float ext_conf[kDsparkMaxLeafExtension];
    uint32_t n = sl.prompt_lookup.propose_suffix(tail_ctx, tail_n, max_ext, ext_toks, ext_conf);
    if (!n) {
        uint32_t mlen = 0u;
        bool exact = false;
        n = sl.sam_index.propose_continuation(
            tail_ctx, tail_n, max_ext, ext_toks, ext_conf, &mlen, 4u, &exact);
        if (!exact || mlen < 4u) return;
    }

    if (!n) return;
    b0.lexical_start_idx = depth;
    for (uint32_t k = 0u; k < n; ++k) {
        b0.tokens.push_back(ext_toks[k]);
        b0.probs.push_back(ext_conf[k]);
        b0.confidences.push_back(ext_conf[k]);
    }
}

// Break ties in rotating slot order. A tail that fits the configured
// chunk gets first choice until another slot has waited two batches.
// After that, serve the oldest waiter first even under continuous arrivals.
size_t first_prefill_slot(const s16_engine_s& eng) noexcept {
    const size_t n = eng.slots.size();
    size_t first = n;
    uint32_t priority = 0u;
    for (size_t j = 0; j < n; ++j) {
        const size_t i = (eng.next_prefill_slot + j) % n;
        const auto& sl = eng.slots[i];
        if (sl.lifecycle != SlotLifecycle::kPrefilling) continue;
        if (!eng.scheduler_config.fair_prefill) return i;
        const bool short_tail = sl.prompt_len - sl.prefill_cursor <= eng.init_cfg.prefill_chunk_tokens;
        const auto score = sl.prefill_wait_steps >= 2u ? sl.prefill_wait_steps : uint32_t(short_tail);
        if (first == n || score > priority) {
            priority = score;
            first = i;
        }
    }
    return first;
}

} // namespace

// A hit always leaves one row to produce logits.
WirePrefillSlice plan_prefill_slice(const RequestSlotState& sl, uint32_t count,
                                   const S16ModelConfig& cfg, const EngineVocabTable& vocab) {
    WirePrefillSlice s{};
    s.slot = sl.slot_idx;
    s.start_pos = sl.prefill_cursor;
    s.count = count;
    s.salt = sl.cache_salt_hash;
    s.seed = sl.rng_seed;
    s.temperature = sl.temperature;
    s.top_p = sl.top_p;
    s.top_k = sl.top_k;
    if (sl.req_flags & S16_REQ_FLAG_NO_PREFIX_CACHE) return s;

    constexpr uint32_t interval = kRadixCheckpointTokens;
    // The whole slice reserves IDs before publishing any of them. Leave
    // room for the prefix grid even when several editable suffixes compete
    // for the last ID. The final turn tip can recycle a suffix after prefill.
    constexpr uint32_t capacity = KdaSnapshotPool::gpu_capacity(UINT32_MAX);
    uint32_t stride = interval;
    while (uint64_t{capacity} * stride < sl.prompt_len) stride *= 2u;
    const uint32_t available = capacity - s.start_pos / stride;
    const uint32_t stop = s.start_pos + count;
    uint32_t n = 0u;
    auto add = [&](uint32_t pos) {
        if (n >= available || n >= std::size(s.snap_rows) ||
            pos <= s.start_pos || pos > stop || pos >= sl.prompt_len) return;
        // Prefer WY-aligned suffixes, but never shift an absolute grid point
        // when resuming from an unaligned turn tip.
        if (pos % interval && count > 256u && !(count % kKvPageTokens)) {
            pos -= (pos - s.start_pos) % 16u;
            if (pos == s.start_pos) return;
        }
        const uint32_t offset = pos - s.start_pos;
        if (std::find(s.snap_rows, s.snap_rows + n, offset) == s.snap_rows + n)
            s.snap_rows[n++] = offset;
    };
    add((s.start_pos / interval + 1u) * interval);
    // Keep a small editable suffix. On a short request a second checkpoint
    // is available for the common system/template prefix, even on page 0.
    const uint32_t tail = sl.prompt_len >= 512u ? 16u : 1u;
    const uint32_t last = (sl.prompt_len - tail) / 16u * 16u;
    add(last);
    if (sl.prompt_len >= 512u) {
        // Prefer a paragraph break ahead of the question, then keep an
        // earlier checkpoint for longer edits without a structural marker.
        for (uint32_t pos = last; pos > sl.prompt_len - 256u; --pos) {
            const auto piece = vocab.token_bytes(sl.tokens[pos - 1u]);
            if (!piece.ends_with("\n\n") && !(piece.ends_with('\n') &&
                vocab.token_bytes(sl.tokens[pos - 2u]).ends_with('\n'))) continue;
            add(pos);
            break;
        }
        add(last - kKvPageTokens);
    }
    // Seed the request's own salted XTML preamble on its first prefill.
    // This skips the user's content and never shares across cache salts.
    if (!s.start_pos) {
        const uint32_t limit = std::min(stop, 2048u);
        for (uint32_t i = 0; i < limit; ++i) {
            if (sl.tokens[i] != cfg.xtml_open_token_id) continue;
            std::string header;
            uint32_t j = i + 1u;
            while (j < limit && header.size() < 128u && vocab.is_valid_ordinary_token(sl.tokens[j]))
                header += vocab.token_bytes(sl.tokens[j++]);
            if (j < limit && sl.tokens[j] == cfg.xtml_sep_token_id && header.starts_with("message role=\"user\"")) {
                add(j + 1u);
                break;
            }
        }
    }
    if (sl.prompt_len >= 512u) {
        const uint32_t begin = sl.prompt_len > 2048u ? sl.prompt_len - 2048u : 0u;
        for (uint32_t pos = last - kKvPageTokens; pos > begin; --pos) {
            if (sl.tokens[pos - 1u] != cfg.xtml_open_token_id) continue;
            add(pos - 1u);
            break;
        }
        add((sl.prompt_len - 2u * kKvPageTokens) / 16u * 16u);
    }
    std::sort(s.snap_rows, s.snap_rows + n);
    return s;
}

namespace {

// Both commands carry any pending truncations. The first one commits all
// accepted rows on every rank before a snapshot can observe the slot.
bool finish_slot(s16_engine_s* eng, RequestSlotState& sl, uint32_t committed_len) {
    if (committed_len > sl.tokens.size()) return false;
    if (!(sl.req_flags & S16_REQ_FLAG_NO_PREFIX_CACHE) && committed_len &&
        !cluster_bcast_park_radix(eng, sl.slot_idx, sl.cache_salt_hash, sl.tokens.data(),
                                  committed_len)) return false;
    if (!cluster_bcast_reset_slot(eng, sl.slot_idx)) return false;
    sl.reserved_kv_pages = 0u;
    sl.lifecycle = SlotLifecycle::kFree;
    return true;
}

} // namespace

/* ============================================================================
 * 0. Causal Ancestor-Aware Target Logit Transformer (Grammar + Penalties + T/top_k/top_p)
 * ============================================================================ */

void prepare_penalized_filtered_tree_logits(
    const WireTreeCmd& tree_cmd,
    const uint32_t* base_generated_counts,
    uint32_t vocab_size,
    float temperature,
    int32_t top_k,
    float top_p,
    float presence_penalty,
    float frequency_penalty,
    const uint8_t* static_grammar_allowed_mask,
    float* inout_tree_logits_f32,
    WireTreeCmd& out_verify_cmd,
    const S16ModelConfig* grammar_cfg,
    const EngineVocabTable* grammar_vocab,
    const EngineDeferredGrammarState* base_grammar_state,
    int32_t suppress_root_token)
{
    const bool is_greedy =
        !std::isfinite(temperature) || (temperature <= 0.0f) || (top_k == 1);

    out_verify_cmd = tree_cmd;
    if (is_greedy) {
        out_verify_cmd.verify_mode = static_cast<uint8_t>(SpecVerifyMode::kGreedy);
        out_verify_cmd.temperature = 0.0f;
        out_verify_cmd.top_p       = 1.0f;
    } else {
        if (out_verify_cmd.verify_mode == static_cast<uint8_t>(SpecVerifyMode::kGreedy)) {
            out_verify_cmd.verify_mode = static_cast<uint8_t>(SpecVerifyMode::kSharedGumbel);
        }
        /* Temperature scaling, top_k, and top_p are applied directly below so
         * verify_speculative_tree_ref draws from the exact pre-transformed softmax! */
        out_verify_cmd.temperature = 1.0f;
        out_verify_cmd.top_p       = 1.0f;
    }

    if (!inout_tree_logits_f32 || vocab_size == 0u || tree_cmd.num_nodes == 0u) {
        return;
    }

    const float neg_inf = -std::numeric_limits<float>::infinity();
    const int32_t eos_tok =
        grammar_cfg ? grammar_cfg->eos_token_id : static_cast<int32_t>(vocab_size - 1u);

    /* 1. Propagate per-node `</think>`-deferred JSON Schema grammar states along `0 -> u` */
    const bool use_pda_grammar =
        (base_grammar_state != nullptr && grammar_cfg != nullptr && grammar_vocab != nullptr &&
         base_grammar_state->grammar != nullptr);

    std::vector<EngineDeferredGrammarState> node_gstates;
    std::vector<uint8_t>                    node_gmask;
    if (use_pda_grammar) {
        node_gstates.resize(tree_cmd.num_nodes);
        node_gstates[0] = base_grammar_state->clone();
        for (uint16_t u = 1u; u < tree_cmd.num_nodes; ++u) {
            const int16_t p = tree_cmd.nodes[u].parent_idx;
            if (p < 0 || static_cast<uint16_t>(p) >= u ||
                node_gstates[static_cast<size_t>(p)].phase ==
                    EngineDeferredGrammarState::Phase::kDead) {
                node_gstates[u].phase = EngineDeferredGrammarState::Phase::kDead;
            } else {
                node_gstates[u] = node_gstates[static_cast<size_t>(p)].clone();
                (void)node_gstates[u].advance_token(
                    *grammar_cfg, *grammar_vocab, tree_cmd.nodes[u].token_id);
            }
        }
    }

    bool static_mask_any_allowed = false;
    if (!use_pda_grammar && static_grammar_allowed_mask != nullptr) {
        for (uint32_t v = 0u; v < vocab_size; ++v) {
            if (static_grammar_allowed_mask[v] != 0u) {
                static_mask_any_allowed = true;
                break;
            }
        }
    }

    const bool has_penalties =
        (std::isfinite(presence_penalty) && presence_penalty != 0.0f) ||
        (std::isfinite(frequency_penalty) && frequency_penalty != 0.0f);

    std::vector<uint32_t> counts;
    if (has_penalties) {
        counts.resize(vocab_size);
        if (base_generated_counts) std::copy_n(base_generated_counts, vocab_size, counts.begin());
    }

    std::vector<uint32_t> cand_ids;
    if (!is_greedy &&
        ((top_k > 0 && static_cast<uint32_t>(top_k) < vocab_size) ||
         (top_p > 0.0f && top_p < 1.0f))) {
        cand_ids.reserve(vocab_size);
    }

    for (uint16_t u = 0u; u < tree_cmd.num_nodes; ++u) {
        float* row = inout_tree_logits_f32 + static_cast<size_t>(u) * vocab_size;

        /* Step A: Apply per-node grammar mask (fail-closed to EOS on dead states!) */
        if (use_pda_grammar) {
            const uint32_t n_ok =
                node_gstates[u].compute_allowed_mask(*grammar_cfg, *grammar_vocab, node_gmask);
            if (n_ok == 0u) {
                fail_closed_row_to_eos(row, vocab_size, eos_tok);
            } else {
                int32_t first_allowed = -1;
                bool    any_finite    = false;
                for (uint32_t v = 0u; v < vocab_size; ++v) {
                    if (node_gmask[v] == 0u) {
                        row[v] = neg_inf;
                    } else {
                        if (first_allowed < 0) first_allowed = static_cast<int32_t>(v);
                        if (std::isfinite(row[v])) any_finite = true;
                    }
                }
                if (!any_finite && first_allowed >= 0) {
                    row[static_cast<size_t>(first_allowed)] = 0.0f;
                }
            }
        } else if (static_grammar_allowed_mask != nullptr) {
            if (!static_mask_any_allowed) {
                fail_closed_row_to_eos(row, vocab_size, eos_tok);
            } else {
                int32_t first_allowed = -1;
                bool    any_finite    = false;
                for (uint32_t v = 0u; v < vocab_size; ++v) {
                    if (static_grammar_allowed_mask[v] == 0u) {
                        row[v] = neg_inf;
                    } else {
                        if (first_allowed < 0) first_allowed = static_cast<int32_t>(v);
                        if (std::isfinite(row[v])) any_finite = true;
                    }
                }
                if (!any_finite && first_allowed >= 0) {
                    row[static_cast<size_t>(first_allowed)] = 0.0f;
                }
            }
        }

        // Add the uncommitted path to the histogram, excluding the already
        // counted root. Apply one FP32 subtraction exactly as a W=1 replay
        // would. Subtracting base and draft penalties separately rounds twice.
        if (has_penalties) {
            uint16_t path[kMaxWireTreeNodes]{};
            const uint32_t n = tree_cmd.extract_root_to_leaf_path(u, path);
            for (uint32_t j = 1u; j < n; ++j) {
                const auto v = static_cast<uint32_t>(tree_cmd.nodes[path[j]].token_id);
                if (v < vocab_size) ++counts[v];
            }
            for (uint32_t v = 0u; v < vocab_size; ++v) {
                if (counts[v] && std::isfinite(row[v]))
                    row[v] -= frequency_penalty * static_cast<float>(counts[v]) + presence_penalty;
            }
            for (uint32_t j = 1u; j < n; ++j) {
                const auto v = static_cast<uint32_t>(tree_cmd.nodes[path[j]].token_id);
                if (v < vocab_size) --counts[v];
            }
        }

        // Apply the first-token guard after grammar filtering, before even
        // greedy selection or nucleus truncation. Keep a sole legal token.
        if (u == 0u && static_cast<uint32_t>(suppress_root_token) < vocab_size) {
            for (uint32_t v = 0u; v < vocab_size; ++v) {
                if (v != static_cast<uint32_t>(suppress_root_token) && std::isfinite(row[v])) {
                    row[suppress_root_token] = neg_inf;
                    break;
                }
            }
        }

        if (is_greedy) {
            continue;
        }

        /* Step C: Overflow-immune temperature scaling ((logit - max_l) / temperature) */
        float max_l = neg_inf;
        uint32_t best_finite_id = 0u;
        for (uint32_t v = 0u; v < vocab_size; ++v) {
            if (std::isfinite(row[v]) && row[v] > max_l) {
                max_l          = row[v];
                best_finite_id = v;
            }
        }
        if (!std::isfinite(max_l)) {
            row[0]         = 0.0f;
            max_l          = 0.0f;
            best_finite_id = 0u;
        }

        const double inv_temp = 1.0 / static_cast<double>(temperature);
        for (uint32_t v = 0u; v < vocab_size; ++v) {
            if (std::isfinite(row[v])) {
                const double scaled = (static_cast<double>(row[v]) - static_cast<double>(max_l)) * inv_temp;
                row[v] = (scaled < -87.0) ? neg_inf : static_cast<float>(scaled);
            } else {
                row[v] = neg_inf;
            }
        }
        /* Ensure at least the top-1 token remains finite (0.0f) even for tiny T -> 0+ */
        if (!std::isfinite(row[best_finite_id])) {
            row[best_finite_id] = 0.0f;
        }

        /* Step D: Exact top_k filtering (deterministic descending logit, ascending ID tie-break) */
        const bool need_topk = (top_k > 0 && static_cast<uint32_t>(top_k) < vocab_size);
        const bool need_topp = (top_p > 0.0f && top_p < 1.0f);
        if (!need_topk && !need_topp) {
            continue;
        }

        cand_ids.clear();
        for (uint32_t v = 0u; v < vocab_size; ++v) {
            if (std::isfinite(row[v])) {
                cand_ids.push_back(v);
            }
        }
        if (cand_ids.empty()) {
            row[best_finite_id] = 0.0f;
            cand_ids.push_back(best_finite_id);
        }

        auto logit_better = [&](uint32_t a, uint32_t b) noexcept {
            if (row[a] != row[b]) return row[a] > row[b];
            return a < b;
        };

        if (need_topk && cand_ids.size() > static_cast<size_t>(top_k)) {
            const size_t k = static_cast<size_t>(top_k);
            std::nth_element(cand_ids.begin(),
                             cand_ids.begin() + static_cast<std::ptrdiff_t>(k),
                             cand_ids.end(),
                             logit_better);
            for (size_t i = k; i < cand_ids.size(); ++i) {
                row[cand_ids[i]] = neg_inf;
            }
            cand_ids.resize(k);
        }

        /* Step E: Exact top_p nucleus filtering over the post-top_k softmax distribution */
        if (need_topp && cand_ids.size() > 1u) {
            std::sort(cand_ids.begin(), cand_ids.end(), logit_better);
            const double top_l = static_cast<double>(row[cand_ids[0]]);
            double sum_exp = 0.0;
            for (uint32_t id : cand_ids) {
                sum_exp += std::exp(static_cast<double>(row[id]) - top_l);
            }
            if (sum_exp > 0.0) {
                double cum = 0.0;
                size_t keep = 0u;
                for (; keep < cand_ids.size(); ++keep) {
                    cum += std::exp(static_cast<double>(row[cand_ids[keep]]) - top_l) / sum_exp;
                    if (cum >= static_cast<double>(top_p)) {
                        ++keep;
                        break;
                    }
                }
                if (keep == 0u) keep = 1u;
                for (size_t i = keep; i < cand_ids.size(); ++i) {
                    row[cand_ids[i]] = neg_inf;
                }
            }
        }
    }
}

/* ============================================================================
 * 1. Request Submission, Cancellation & </think>-Deferred JSON Grammar Binding
 * ============================================================================ */

s16_status_t scheduler_submit_request(
    s16_engine_s* eng,
    const int32_t* token_ids,
    uint32_t num_tokens,
    const s16_image_ref_t* images,
    uint32_t num_images,
    const s16_submit_opts_t* opts)
{
    if (!eng || eng->is_worker || !token_ids || num_tokens == 0u || !opts) {
        return S16_ERR_INVALID_ARG;
    }
    if (num_tokens >= eng->init_cfg.max_model_len) {
        return S16_ERR_INVALID_ARG;
    }
    if (!std::isfinite(opts->temperature) || opts->temperature < 0.0f ||
        !std::isfinite(opts->top_p) || opts->top_p < 0.0f || opts->top_p > 1.0f ||
        opts->top_k < -1 ||
        !std::isfinite(opts->presence_penalty) || std::fabs(opts->presence_penalty) > 2.0f ||
        !std::isfinite(opts->frequency_penalty) || std::fabs(opts->frequency_penalty) > 2.0f ||
        opts->verify_mode > static_cast<uint8_t>(SpecVerifyMode::kOtFork)) {
        return S16_ERR_INVALID_ARG;
    }
    for (uint32_t i = 0u; i < num_tokens; ++i) {
        if (token_ids[i] < 0 || static_cast<uint32_t>(token_ids[i]) >= eng->model_cfg.vocab_size) {
            return S16_ERR_INVALID_ARG;
        }
    }

    if (!cluster_submit_fits(eng, num_tokens, images, num_images)) return S16_ERR_INVALID_ARG;
    if (num_images) {
        const auto& cfg = eng->model_cfg;
        const uint32_t unit = cfg.vt_patch_size * cfg.mm_merge_kernel;
        if (!cfg.has_vision || !unit) return S16_ERR_INVALID_ARG;
        for (uint32_t i = 0; i < num_images; ++i) {
            const auto& im = images[i];
            // Bound the materialized tensor as well as the packed command.
            const uint32_t frames = std::max(1u, im.temporal_frames);
            if (im.width < unit || im.height < unit || frames > cfg.vt_pos_time ||
                im.pixel_format > 1u || uint64_t(im.width) * im.height >
                    im.byte_len / (3u * frames * (im.pixel_format == 1u ? sizeof(float) : 1u)))
                return S16_ERR_INVALID_ARG;
        }
    }

    // Reserve the peak live page table, including speculative rows. Decode
    // caps every tree by rem_gen and never evaluates the final bonus token.
    // Radix-only pages are evictable. Counting each active table in full
    // also budgets for any shared tail that later needs copy-on-write.
    const uint32_t generation = std::min(opts->max_new_tokens, eng->init_cfg.max_model_len - num_tokens);
    const uint32_t last_pos = num_tokens - 1u + (generation ? generation - 1u : 0u);
    const uint32_t pages = last_pos / kKvPageTokens + 1u;
    uint64_t required = pages;
    for (const auto& active : eng->slots) required += active.reserved_kv_pages;
    if (required > eng->kv_kda.kv_vmm.max_pages()) return S16_ERR_KV_FULL;

    int32_t free_idx = -1;
    for (size_t s = 0u; s < eng->slots.size(); ++s) {
        if (eng->slots[s].lifecycle == SlotLifecycle::kFree) {
            free_idx = static_cast<int32_t>(s);
            break;
        }
    }
    if (free_idx < 0) {
        return S16_ERR_SLOT_FULL;
    }

    const uint32_t slot = static_cast<uint32_t>(free_idx);
    // Creation zeroes the state slab, and finish/cancel reset a slot before
    // marking it free. Avoid a second global reset for every short prompt.
    // The next resume, image or forward command carries pending truncations.
    if (eng->kv_kda.slot_seq_lens[slot] || !eng->kv_kda.slot_page_tables[slot].empty())
        return S16_ERR_INTERNAL;

    // Keep the public slot free until all ranks can start prefill.
    RequestSlotState sl{};
    sl.reserved_kv_pages  = pages;
    sl.request_id         = opts->request_id;
    sl.slot_idx           = slot;
    sl.prompt_len         = num_tokens;
    sl.tokens.assign(token_ids, token_ids + num_tokens);
    sl.submit_opts_req_id = opts->request_id;
    sl.cache_salt_hash    = opts->cache_salt_hash;
    sl.rng_seed           = (opts->seed != 0ULL || (opts->req_flags & S16_REQ_FLAG_SEED_SET))
                            ? opts->seed : (opts->request_id ^ 0x533136ULL);
    sl.max_new_tokens     = generation;
    sl.temperature        = opts->temperature;
    sl.top_p              = (opts->top_p > 0.0f && opts->top_p <= 1.0f) ? opts->top_p : 1.0f;
    sl.top_k              = (opts->top_k == 0) ? -1 : opts->top_k;
    sl.presence_penalty   = opts->presence_penalty;
    sl.frequency_penalty  = opts->frequency_penalty;
    sl.req_flags          = opts->req_flags;
    // Radix keys contain token IDs only. Image-dependent states cannot be shared.
    if (num_images) sl.req_flags |= S16_REQ_FLAG_NO_PREFIX_CACHE;
    const bool req_greedy = (sl.temperature <= 0.0f) || (sl.top_k == 1);
    sl.verify_mode        = req_greedy
                                ? static_cast<uint8_t>(SpecVerifyMode::kGreedy)
                                : ((opts->verify_mode == static_cast<uint8_t>(SpecVerifyMode::kGreedy))
                                       ? static_cast<uint8_t>(SpecVerifyMode::kSharedGumbel)
                                       : opts->verify_mode);
    sl.max_spec_tree_nodes= opts->max_spec_tree_nodes;
    sl.generated_tok_counts.assign(eng->model_cfg.vocab_size, 0u);
    if (sl.req_flags & S16_REQ_FLAG_PENALIZE_RECENT_TAIL) {
        // BOS starts the entire special-token range, including both EOS
        // variants, XTML delimiters and media markers on all model sizes.
        const uint32_t start = num_tokens - std::min(num_tokens, 512u);
        for (uint32_t i = start; i < num_tokens; ++i) {
            const int32_t tok = token_ids[i];
            if (tok < eng->model_cfg.bos_token_id) sl.generated_tok_counts[tok] = 1u;
        }
    }
    sl.num_stop_tokens    = std::min<uint8_t>(opts->num_stop_tokens, 4u);
    for (uint8_t i = 0u; i < sl.num_stop_tokens; ++i) {
        sl.stop_token_ids[i] = opts->stop_token_ids[i];
    }

    sl.in_think_channel = ((opts->req_flags & S16_REQ_FLAG_THINKING_ON) != 0u);
    sl.thinking_effort  = opts->thinking_effort;
    sl.has_grammar      = ((opts->req_flags & S16_REQ_FLAG_GRAMMAR_ACTIVE) != 0u);
    sl.grammar_armed    = sl.has_grammar && !sl.in_think_channel;
    if (sl.has_grammar) {
        /* Default permissive RFC-8259 JSON value grammar until s16_engine_set_request_grammar binds schema */
        auto any_json = EngineJsonSchemaGrammar::compile_utf8("true", nullptr);
        sl.grammar_state = EngineDeferredGrammarState::make(std::move(any_json), sl.in_think_channel);
    }

    // Seed both fresh indexes from the prompt, including any cached prefix.
    sl.sam_index.extend_span(token_ids, num_tokens);
    sl.prompt_lookup.ingest_tokens(token_ids, num_tokens);

    uint32_t matched_toks = 0u;
    s16_status_t status = S16_OK;
    if (num_images) {
        status = cluster_bcast_vision_encode(eng, slot, images, num_images);
    } else if (!(sl.req_flags & S16_REQ_FLAG_NO_PREFIX_CACHE) &&
               !cluster_bcast_resume_radix(eng, slot, opts->cache_salt_hash, token_ids, num_tokens, matched_toks)) {
        status = eng->fatal_status != S16_OK ? eng->fatal_status : S16_ERR_INTERNAL;
    }
    if (status != S16_OK) {
        // A negative vote leaves all workers ready for reset. Never send
        // another command after a partial broadcast or a failed collective.
        if (status == S16_ERR_RDMA_FAULT || !cluster_bcast_reset_slot(eng, slot))
            return eng->fatal_status = S16_ERR_RDMA_FAULT;
        return status;
    }
    sl.cached_prefix_tokens = matched_toks;
    sl.prefill_cursor       = matched_toks;
    sl.lifecycle            = SlotLifecycle::kPrefilling;
    eng->slots[slot]        = std::move(sl);
    eng->metrics.prefix_cache_hit_tokens  += matched_toks;
    eng->metrics.prefix_cache_miss_tokens += (num_tokens - matched_toks);

    scheduler_refresh_metrics(eng);
    return S16_OK;
}

s16_status_t scheduler_cancel_request(s16_engine_s* eng, uint64_t request_id) {
    if (!eng || eng->is_worker) return S16_ERR_INVALID_ARG;
    for (auto& sl : eng->slots) {
        if (sl.lifecycle != SlotLifecycle::kFree && sl.request_id == request_id) {
            /* Remove any queued pending truncate for this slot */
            eng->pending_truncates.erase(
                std::remove_if(eng->pending_truncates.begin(), eng->pending_truncates.end(),
                               [&](const PendingTruncateBundle& b) {
                                   return b.item.slot == static_cast<int32_t>(sl.slot_idx);
                               }),
                eng->pending_truncates.end());
            if (!cluster_bcast_reset_slot(eng, sl.slot_idx)) return S16_ERR_RDMA_FAULT;
            sl.reserved_kv_pages = 0u;
            sl.lifecycle = SlotLifecycle::kFree;
            scheduler_refresh_metrics(eng);
            return S16_OK;
        }
    }
    return S16_ERR_NOT_FOUND;
}

s16_status_t scheduler_set_grammar(
    s16_engine_s* eng,
    uint64_t request_id,
    const char* schema_utf8,
    uint32_t schema_len)
{
    if (!eng || eng->is_worker || !schema_utf8 || schema_len == 0u) {
        return S16_ERR_INVALID_ARG;
    }
    for (auto& sl : eng->slots) {
        if (sl.lifecycle != SlotLifecycle::kFree && sl.request_id == request_id) {
            std::string comp_err;
            auto compiled = EngineJsonSchemaGrammar::compile_utf8(
                std::string_view(schema_utf8, schema_len), &comp_err);
            if (!compiled || !compiled->valid()) {
                return S16_ERR_INVALID_ARG;
            }
            sl.has_grammar = true;
            sl.grammar_schema.assign(schema_utf8, schema_len);
            /* Defer JSON Schema arming until `<|close|>think<|sep|><|open|>response<|sep|>` if thinking! */
            sl.grammar_state =
                EngineDeferredGrammarState::make(std::move(compiled), sl.in_think_channel);
            sl.grammar_armed =
                (sl.grammar_state.phase == EngineDeferredGrammarState::Phase::kActiveInResponse);
            sl.grammar_allowed_vocab.clear();
            return S16_OK;
        }
    }
    return S16_ERR_NOT_FOUND;
}

/* ============================================================================
 * 2. Main Rank-0 Lockstep Engine Step (Interleaved SP=16+EP=16 Prefill + Tree Decode)
 * ============================================================================ */

s16_status_t scheduler_driver_step(
    s16_engine_s* eng,
    s16_step_token_t* out_tokens,
    uint32_t max_out,
    uint32_t* out_count)
{
    if (!eng || !out_count) return S16_ERR_INVALID_ARG;
    *out_count = 0u;

#if defined(__linux__) && defined(__aarch64__)
    pin_gb10_engine_thread(eng);
#endif

    /* Worker ranks (1..15) execute one polled lockstep command from the wired RDMA control ring */
    if (eng->is_worker) {
        const bool alive = cluster_worker_step_once(eng);
        if (eng->shutdown_done.load()) return S16_ERR_NOT_FOUND;
        return alive ? S16_OK : S16_ERR_RDMA_FAULT;
    }
    if (max_out && !out_tokens) return S16_ERR_INVALID_ARG;

    const auto t_step_start = std::chrono::steady_clock::now();
    if (const auto st = cluster_wait_thermal_ready(eng); st != S16_OK) return st;
    uint32_t emitted = 0u;

    auto emit_tok = [&](RequestSlotState& sl, int32_t tok_id, int32_t pos, float lp,
                        uint16_t tree_sz, uint16_t acc_cnt, uint32_t extra_flags) {
        if (!out_tokens || emitted >= max_out) return;
        uint32_t tf = extra_flags;
        if (tok_id >= eng->model_cfg.bos_token_id) tf |= S16_TOK_FLAG_IS_SPECIAL;
        if (sl.in_think_channel) tf |= S16_TOK_FLAG_IN_THINK;

        s16_step_token_t rec{};
        rec.request_id           = sl.request_id;
        rec.slot                 = static_cast<int32_t>(sl.slot_idx);
        rec.seq_pos              = pos;
        rec.token_id             = tok_id;
        rec.token_flags          = tf;
        rec.logprob              = lp;
        rec.draft_tree_size      = tree_sz;
        rec.accepted_in_step     = acc_cnt;
        rec.prompt_tokens        = sl.prompt_len;
        rec.cached_prefix_tokens = sl.cached_prefix_tokens;
        out_tokens[emitted++]    = rec;
    };

    // A prefilling slot either contributes a complete tail, or owns a
    // full long-context slice. Never consume more final rows than fit in
    // the caller's output buffer, including during a warm cache resume.
    const auto& config = eng->scheduler_config;
    const size_t first = first_prefill_slot(*eng);
    if (first < eng->slots.size()) {
        if (!out_tokens || !max_out) return S16_ERR_INVALID_ARG;
        /* Closed-loop VRM acpitz thermal guard */
        if (eng->thermal_state.throttle_level == static_cast<uint8_t>(ThermalThrottleLevel::kEmergencyAbort)) {
            return S16_ERR_THERMAL_TRIP;
        }
        if ((eng->init_cfg.init_flags & S16_INIT_FLAG_VRM_PACE) != 0u &&
            eng->thermal_state.pace_sleep_us > 0u) {
            std::this_thread::sleep_for(std::chrono::microseconds(
                std::min<uint32_t>(eng->thermal_state.pace_sleep_us, ThermalPaceState::kMaxPaceUs)));
        }

        const uint32_t cfg_chunk = eng->init_cfg.prefill_chunk_tokens;
        const uint32_t thermal = eng->thermal_state.chunk_max_tokens;
        const uint32_t max_slice = thermal ? std::min(cfg_chunk, thermal) : cfg_chunk;
        const uint32_t rem = eng->slots[first].prompt_len - eng->slots[first].prefill_cursor;
        const bool sample = rem <= max_slice;
        const bool gpu = gpu_engine::lookup_engine_gpu_runner(eng) != nullptr;
        const auto forbid_empty_think_first_tok = [&config](const RequestSlotState& sl) {
            return !config.allow_empty_think && sl.in_think_channel && sl.generated_tokens == 0u &&
                   sl.thinking_effort >= 2u && sl.max_new_tokens > 2u;
        };
        bool sharded = sample && gpu && !eng->record_probes;
        std::vector<WirePrefillSlice> slices;
        uint32_t rows = 0u;
        const size_t span = config.fair_prefill ? eng->slots.size() : eng->slots.size() - first;
        for (size_t j = 0; j < span && slices.size() < std::min(32u, max_out); ++j) {
            const auto& sl = eng->slots[(first + j) % eng->slots.size()];
            if (sl.lifecycle != SlotLifecycle::kPrefilling) continue;
            uint32_t count = sl.prompt_len - sl.prefill_cursor;
            if (!sample) {
                count = std::min(max_slice, 8192u);
                // End on a page boundary so subsequent WY slices stay aligned
                // even if this one started at a partial-page cache hit.
                if (count >= kKvPageTokens) count -= (sl.prefill_cursor + count) % kKvPageTokens;
            } else if (count > max_slice - rows || (j && count > 512u)) {
                continue;
            }
            slices.push_back(plan_prefill_slice(sl, count, eng->model_cfg, eng->vocab_table));
            rows += count;
            sharded &= !forbid_empty_think_first_tok(sl) &&
                       !sl.has_grammar && !(sl.req_flags & S16_REQ_FLAG_RETURN_LOGPROBS) &&
                       sl.presence_penalty == 0.0f && sl.frequency_penalty == 0.0f &&
                       sl.verify_mode <= static_cast<uint8_t>(SpecVerifyMode::kSharedGumbel);
            if (!sample || rem > 512u || rows == max_slice) break;
        }
        const uint32_t world = eng->init_cfg.world_size;
        // The driver selects SP16 for the whole packed batch and broadcasts
        // the decision so worker environments cannot change the wire plan.
        const bool use_sp16 = world == 16u && rows >= config.sp16_min_rows &&
            ((eng->init_cfg.ep_size == world && eng->init_cfg.moe_tp_size == 1u) ||
             (gpu && eng->init_cfg.ep_size == 8u && eng->init_cfg.moe_tp_size == 2u) ||
             (gpu && eng->init_cfg.ep_size == 2u && eng->init_cfg.moe_tp_size == 8u) ||
             (gpu && eng->init_cfg.ep_size == 1u && eng->init_cfg.moe_tp_size == 16u));
        if (!cluster_bcast_prefill_batch(eng, slices, use_sp16, sample, sharded))
            return S16_ERR_RDMA_FAULT;

        if (config.fair_prefill) {
            eng->next_prefill_slot = (first + 1u) % eng->slots.size();
            for (auto& sl : eng->slots)
                if (sl.lifecycle == SlotLifecycle::kPrefilling) ++sl.prefill_wait_steps;
            for (const auto& slice : slices) eng->slots[slice.slot].prefill_wait_steps = 0u;
        }
        eng->metrics.prefill_tokens_total += rows;
        ++eng->metrics.steps_total;
        for (size_t i = 0u; i < slices.size(); ++i) {
            auto& sl = eng->slots[slices[i].slot];
            sl.prefill_cursor += slices[i].count;
            if (!sample) continue;
            const auto& fwd = eng->last_fwd;
            const auto& span = fwd.prefill_spans[i];
            const size_t tail = span.first + span.count - 1u;
            const size_t logit_row = gpu && !eng->record_probes ? i : tail;
            const size_t tap_dim = eng->model_cfg.dspark_fusion_in_dim();
            if (tap_dim && fwd.dspark_row_taps.size() >= (tail + 1u) * tap_dim) {
                const auto begin = fwd.dspark_row_taps.begin() + tail * tap_dim;
                sl.last_dspark_taps.assign(begin, begin + tap_dim);
            }
            const uint32_t V = eng->model_cfg.vocab_size;
            if (logit_row >= fwd.certified_argmax_ids.size() ||
                (!sharded && fwd.full_logits_f32.size() < (logit_row + 1u) * V))
                return S16_ERR_RDMA_FAULT;
            float* last_logits = sharded ? nullptr : eng->last_fwd.full_logits_f32.data() + logit_row * V;
            int32_t first_tok = fwd.certified_argmax_ids[logit_row];
            if (sharded && sl.temperature > 0.0f && sl.top_k != 1) ++sl.step_counter;
            const bool guard_think = forbid_empty_think_first_tok(sl);
            const bool need_logit_transform =
                guard_think || (sl.temperature > 0.0f && sl.top_k != 1) ||
                sl.has_grammar ||
                sl.presence_penalty != 0.0f ||
                sl.frequency_penalty != 0.0f;

            std::vector<float> filtered;
            if (last_logits && need_logit_transform) {
                filtered.assign(last_logits, last_logits + V);
                WireTreeCmd single_node{};
                single_node.slot        = static_cast<int32_t>(sl.slot_idx);
                single_node.base_pos    = static_cast<int32_t>(sl.prompt_len - 1u);
                single_node.num_nodes   = 1u;
                single_node.verify_mode = sl.verify_mode;
                single_node.temperature = sl.temperature;
                single_node.top_p       = sl.top_p;
                single_node.philox_seed = sl.rng_seed;
                single_node.philox_step = ++sl.step_counter;
                single_node.nodes[0]    = {sl.tokens.back(), -1, 0u, 1.0f, 1.0f};

                const uint8_t* static_gmask =
                    (sl.has_grammar && sl.grammar_state.grammar == nullptr &&
                     sl.grammar_allowed_vocab.size() == V)
                        ? sl.grammar_allowed_vocab.data()
                        : nullptr;
                const EngineDeferredGrammarState* pda_gstate =
                    (sl.has_grammar && sl.grammar_state.grammar != nullptr)
                        ? &sl.grammar_state
                        : nullptr;
                const uint32_t* base_counts =
                    (sl.generated_tok_counts.size() == V) ? sl.generated_tok_counts.data() : nullptr;

                WireTreeCmd verify_cmd{};
                prepare_penalized_filtered_tree_logits(
                    single_node,
                    base_counts,
                    V,
                    sl.temperature,
                    sl.top_k,
                    sl.top_p,
                    sl.presence_penalty,
                    sl.frequency_penalty,
                    static_gmask,
                    filtered.data(),
                    verify_cmd,
                    &eng->model_cfg,
                    &eng->vocab_table,
                    pda_gstate,
                    guard_think ? eng->model_cfg.xtml_close_token_id : -1);

                const auto vo = cpu_ref::verify_speculative_tree_ref(verify_cmd, filtered.data(), V);
                first_tok = vo.bonus_token_id;
            }

            const float lp = compute_selected_token_logprob(last_logits, V, first_tok);
            const int32_t emit_pos = static_cast<int32_t>(sl.tokens.size());
            sl.tokens.push_back(first_tok);
            if (first_tok >= 0 && static_cast<uint32_t>(first_tok) < V &&
                sl.generated_tok_counts.size() == V) {
                ++sl.generated_tok_counts[static_cast<size_t>(first_tok)];
            }
            sl.sam_index.extend_token(first_tok);
            sl.prompt_lookup.ingest_one(first_tok);
            ++sl.generated_tokens;
            ++eng->metrics.emitted_tokens_total;
            update_xtml_think_tracking(eng->model_cfg, eng->vocab_table, sl, first_tok);

            uint32_t fin_flag = 0u;
            const bool hit_stop = is_stop_token(eng->model_cfg, sl, first_tok, fin_flag);
            const bool hit_len  = (sl.max_new_tokens > 0u && sl.generated_tokens >= sl.max_new_tokens);
            if (!hit_stop && hit_len) fin_flag = S16_TOK_FLAG_FINISHED_LENGTH;

            emit_tok(sl, first_tok, emit_pos, lp, 1u, 1u, S16_TOK_FLAG_PREFILL_DONE | fin_flag);

            if (hit_stop || hit_len || sl.max_new_tokens == 0u) {
                if (!finish_slot(eng, sl, sl.prefill_cursor)) return S16_ERR_RDMA_FAULT;
            } else {
                sl.lifecycle = SlotLifecycle::kDecoding;
            }
        }

        const auto t_end = std::chrono::steady_clock::now();
        eng->metrics.last_step_ms =
            std::chrono::duration<float, std::milli>(t_end - t_step_start).count();
        scheduler_refresh_metrics(eng);
        *out_count = emitted;
        return S16_OK;
    }

    /* Phase B: Active Decode + Multi-Source Speculative Tree Verification (`Tree-DSpark + SAM + PLD`) */
    std::vector<uint32_t> active_decode_slots;
    for (auto& sl : eng->slots) {
        if (sl.lifecycle == SlotLifecycle::kDecoding && active_decode_slots.size() < max_out) {
            active_decode_slots.push_back(sl.slot_idx);
        }
    }
    if (active_decode_slots.empty()) {
        if (!cluster_flush_pending_truncates(eng)) return S16_ERR_RDMA_FAULT;
        scheduler_refresh_metrics(eng);
        return S16_OK;
    }

    const uint32_t num_active = static_cast<uint32_t>(active_decode_slots.size());
    std::vector<WireTreeCmd> verify_trees;
    verify_trees.reserve(num_active);

    auto* gpu_runner = gpu_engine::lookup_engine_gpu_runner(eng);
    const uint32_t budget = decode_batch_budget(num_active, max_out, eng->init_cfg.max_slots,
                                                eng->init_cfg.max_tree_nodes, config.exact_rows, config.decode);
    if (budget < num_active) return S16_ERR_INTERNAL;
    const bool dspark = (eng->init_cfg.init_flags & S16_INIT_FLAG_DSPARK) &&
                        eng->model_cfg.has_dspark && eng->init_cfg.max_tree_nodes > 1u;
    const char* draft_toggle = std::getenv("S16_DSPARK_GUMBEL_DRAFT");
    const bool couple_draft = !draft_toggle || std::strcmp(draft_toggle, "0") != 0;
    std::vector<WireDsparkDraft> drafts;
    std::vector<uint32_t> tree_caps;
    std::vector<std::vector<DraftCandidateBranch>> local(num_active);
    std::array<bool, S16_MAX_SLOTS> bypass{};
    bool all_covered = true;
    for (uint32_t i = 0u; i < num_active; ++i) {
        const auto& sl = eng->slots[active_decode_slots[i]];
        const bool want_spec = (eng->init_cfg.init_flags & S16_INIT_FLAG_DSPARK) ||
                               (sl.req_flags & S16_REQ_FLAG_SPEC_TREE);
        uint32_t req_cap = eng->init_cfg.max_tree_nodes;
        if (sl.max_spec_tree_nodes) req_cap = std::min(sl.max_spec_tree_nodes, req_cap);
        if (num_active > 1u || eng->model_cfg.num_hidden_layers >= 60u)
            req_cap = std::min(req_cap, gb10_tree_cap(num_active, config.decode.slot_cap));
        const uint32_t rem_gen =
            (sl.max_new_tokens > sl.generated_tokens) ? (sl.max_new_tokens - sl.generated_tokens) : 1u;
        // The prefill output can be a hidden think opener. Verify its anchor
        // alone for first-visible latency, then resume drafting with its taps.
        const bool first_think_step = num_active == 1u && sl.generated_tokens == 1u &&
                                      sl.in_think_channel && sl.prompt_len >= 64u;
        // Other slots must retain at least one root even for a short output buffer.
        const uint32_t tree_cap = req_cap > 1u && want_spec && !first_think_step
            ? std::min({req_cap, rem_gen, budget - num_active + 1u, kMaxWireTreeNodes}) : 1u;
        tree_caps.push_back(tree_cap);

        const uint32_t depth = std::min(eng->model_cfg.dspark_block_size, tree_cap - 1u);
        const uint32_t copy_cap = lexical_tree_cap(tree_cap, sl.prev_lexical_accepted);
        const bool covered = append_lexical_proposals(sl, copy_cap - 1u, depth, local[i]);
        // A full eight-row hit leaves exactly 24 rows for the next copy.
        const bool pressure = sl.dspark_pending_rows + copy_cap > kMaxWireTreeNodes;
        bypass[i] = covered && !pressure;
        all_covered &= bypass[i];
        if (config.per_slot_lexical_bypass && bypass[i]) continue;
        if (depth && dspark &&
            (gpu_runner || sl.last_dspark_taps.size() == eng->model_cfg.dspark_fusion_in_dim())) {
            drafts.push_back({sl.slot_idx, static_cast<int32_t>(sl.tokens.size() - 1u),
                              sl.tokens.back(), depth});
            auto& draft = drafts.back();
            if (couple_draft && sl.temperature > 1e-6f && sl.top_k != 1 &&
                sl.verify_mode <= static_cast<uint8_t>(SpecVerifyMode::kSharedGumbel)) {
                draft.temperature = sl.temperature;
                draft.top_p = sl.top_p;
                draft.philox_seed = sl.rng_seed;
                draft.philox_step = 1u; // Same stream as the absolute-position target.
            }
        }
    }

    if (!config.per_slot_lexical_bypass) {
        std::fill_n(bypass.begin(), num_active, all_covered);
        if (all_covered) drafts.clear();
    }
    std::vector<std::vector<DraftCandidateBranch>> draft_branches(drafts.size());
    float draft_ms = 0.0f;
    if (!drafts.empty()) {
        const auto draft_start = std::chrono::steady_clock::now();
        const auto elapsed_draft_ms = [&] {
            return std::chrono::duration<float, std::milli>(
                std::chrono::steady_clock::now() - draft_start).count();
        };
        // A run of local copies can leave many slots' pending taps queued.
        // Keep the next projection within the compact decode workspace.
        for (size_t begin = 0u; begin < drafts.size();) {
            size_t end = begin;
            uint32_t pending = 0u;
            while (end < drafts.size()) {
                const auto n = eng->slots[drafts[end].slot].dspark_pending_rows;
                if (pending + n > kMaxDecodeRows) break;
                pending += n;
                ++end;
            }
            if (end == begin || !cluster_bcast_dspark_draft(
                    eng, drafts.data() + begin, static_cast<uint32_t>(end - begin),
                    draft_branches.data() + begin)) return S16_ERR_RDMA_FAULT;
            for (size_t j = begin; j < end; ++j) eng->slots[drafts[j].slot].dspark_pending_rows = 0u;
            begin = end;
        }
        // Only the driver makes this decision. Workers follow the broadcast
        // descriptors and never consult clocks, environment or draft scores.
        if (num_active == 1u && !draft_branches.front().empty()) {
            const auto& first = drafts.front();
            auto& primary = draft_branches.front().front();
            extend_dspark_backbone(eng->slots[first.slot], tree_caps.front(), primary);
            const auto limit = dspark_block_limit();
            WireDsparkDraft next{};
            while (plan_dspark_continuation(first, primary, tree_caps.front(), next,
                                            num_active, limit, eng->tree_cost, elapsed_draft_ms())) {
                // Keep a competing short copy when the neural path continues.
                if (primary.lexical_start_idx < primary.tokens.size()) local.front().push_back(primary);
                std::vector<DraftCandidateBranch> continuation;
                const auto start = std::chrono::steady_clock::now();
                if (!cluster_bcast_dspark_draft(eng, &next, 1u, &continuation) ||
                    continuation.empty() || !join_dspark_continuation(primary, continuation.front()))
                    return S16_ERR_RDMA_FAULT;
                eng->tree_cost.observe_continuation(std::chrono::duration<float, std::milli>(
                    std::chrono::steady_clock::now() - start).count());
            }
        }
        draft_ms = elapsed_draft_ms();
    }

    std::vector<TreeSurvival> survival(num_active > 1u ? num_active : 0u);
    uint32_t draft_idx = 0u;
    for (uint32_t i = 0u; i < num_active; ++i) {
        const uint32_t s_idx = active_decode_slots[i];
        auto& sl = eng->slots[s_idx];
        const int32_t anchor_tok = sl.tokens.back();
        const int32_t anchor_pos = static_cast<int32_t>(sl.tokens.size() - 1u);
        uint32_t tree_cap = tree_caps[i];
        auto candidates = std::move(local[i]);
        if (bypass[i]) {
            // Limit the entire tree, even when SAM and lookup disagree.
            // Only a literal continuation can establish the next streak.
            tree_cap = lexical_tree_cap(tree_cap, sl.prev_lexical_accepted);
            std::erase_if(candidates, [](const DraftCandidateBranch& b) {
                return b.source == DraftCandidateBranch::Source::kStructuralSam ||
                       b.confidences.front() < 0.92f;
            });
        }
        if (draft_idx < drafts.size() && drafts[draft_idx].slot == s_idx) {
            auto& neural = draft_branches[draft_idx++];
            if (num_active > 1u && !neural.empty()) extend_dspark_backbone(sl, tree_cap, neural.front());
            neural.insert(neural.end(), std::make_move_iterator(candidates.begin()),
                          std::make_move_iterator(candidates.end()));
            candidates = std::move(neural);
        }

        const bool slot_greedy = (sl.temperature <= 0.0f) || (sl.top_k == 1);
        const auto vmode = slot_greedy
                               ? SpecVerifyMode::kGreedy
                               : ((sl.verify_mode == static_cast<uint8_t>(SpecVerifyMode::kGreedy))
                                      ? SpecVerifyMode::kSharedGumbel
                                      : static_cast<SpecVerifyMode>(sl.verify_mode));
        // Shared Gumbel already keys the counter by absolute prefix position
        // (base_pos + depth). Varying its seed with the number of previous
        // tree launches makes the same seeded request depend on the batch.
        const uint64_t stream_id = (vmode == SpecVerifyMode::kSharedGumbel) ? 1ULL : sl.step_counter + 1ULL;
        WireTreeCmd tcmd = DSparkTreePlanner::assemble_speculative_tree(
            static_cast<int32_t>(s_idx),
            anchor_pos,
            anchor_tok,
            tree_cap,
            num_active,
            vmode,
            sl.temperature,
            sl.top_p,
            sl.rng_seed,
            stream_id,
            sl.has_grammar && sl.grammar_armed,
            eng->tree_cost,
            candidates,
            num_active > 1u ? survival[i].data() : nullptr, draft_ms);
        verify_trees.push_back(tcmd);
    }
    const uint32_t total_verify_rows = num_active > 1u
        ? trim_decode_batch(verify_trees, survival, budget, eng->tree_cost, draft_ms, config.exact_rows)
        : verify_trees.front().num_nodes;
    if (total_verify_rows < num_active || total_verify_rows > budget) return S16_ERR_INTERNAL;
    eng->metrics.draft_tokens_total += total_verify_rows - num_active;

    /* Execute single-pass target tree verification across all 16 ranks (piggybacking prior CoalescedTruncates!) */
    const uint32_t V = eng->model_cfg.vocab_size;
    std::vector<gpu_engine::GpuVerifyTreeSamplingMeta> gpu_metas;
    std::vector<gpu_engine::GpuVerifiedTreeResult>     gpu_outcomes(verify_trees.size());
    bool used_sharded_gpu_verify = false;

    if (gpu_runner != nullptr) {
        const uint32_t glob_words = (V + 31u) / 32u;
        gpu_metas.resize(verify_trees.size());
        for (size_t t = 0u; t < verify_trees.size(); ++t) {
            const auto& tr = verify_trees[t];
            const auto& sl = eng->slots[static_cast<size_t>(tr.slot)];
            auto& mt       = gpu_metas[t];
            mt.return_logprobs   = (sl.req_flags & S16_REQ_FLAG_RETURN_LOGPROBS) != 0;
            mt.top_k             = sl.top_k;
            mt.presence_penalty  = sl.presence_penalty;
            mt.frequency_penalty = sl.frequency_penalty;

            if ((sl.presence_penalty != 0.0f || sl.frequency_penalty != 0.0f) &&
                sl.generated_tok_counts.size() == V) {
                for (uint32_t v = 0u; v < V; ++v) {
                    const uint32_t c = sl.generated_tok_counts[v];
                    if (c > 0u) mt.sparse_gen_counts.emplace_back(static_cast<int32_t>(v), c);
                }
            }

            if (sl.has_grammar) {
                mt.has_grammar = 1u;
                mt.node_grammar_armed.assign(tr.num_nodes, 0u);
                mt.node_grammar_any_allowed.assign(tr.num_nodes, 1u);
                mt.global_grammar_bits.assign(static_cast<size_t>(tr.num_nodes) * glob_words, 0u);

                if (sl.grammar_state.grammar != nullptr) {
                    std::vector<EngineDeferredGrammarState> ng(tr.num_nodes);
                    std::vector<uint8_t> gmask;
                    ng[0] = sl.grammar_state.clone();
                    for (uint16_t u = 1u; u < tr.num_nodes; ++u) {
                        const int16_t p = tr.nodes[u].parent_idx;
                        if (p < 0 || static_cast<uint16_t>(p) >= u ||
                            ng[static_cast<size_t>(p)].phase == EngineDeferredGrammarState::Phase::kDead) {
                            ng[u].phase = EngineDeferredGrammarState::Phase::kDead;
                        } else {
                            ng[u] = ng[static_cast<size_t>(p)].clone();
                            (void)ng[u].advance_token(eng->model_cfg, eng->vocab_table, tr.nodes[u].token_id);
                        }
                    }
                    for (uint16_t u = 0u; u < tr.num_nodes; ++u) {
                        // The dormant mask permits free-form BPE text and the think
                        // terminator. Do not let a GPU sibling bypass that boundary.
                        mt.node_grammar_armed[u] = 1u;
                        const uint32_t n_ok =
                            ng[u].compute_allowed_mask(eng->model_cfg, eng->vocab_table, gmask);
                        mt.node_grammar_any_allowed[u] = (n_ok > 0u) ? 1u : 0u;
                        uint32_t* dst_b = mt.global_grammar_bits.data() + static_cast<size_t>(u) * glob_words;
                        for (uint32_t v = 0u; v < V && v < gmask.size(); ++v) {
                            if (gmask[v] != 0u) dst_b[v >> 5u] |= (1u << (v & 31u));
                        }
                    }
                } else if (sl.grammar_allowed_vocab.size() == V) {
                    bool any_ok = false;
                    std::vector<uint32_t> one_row(glob_words, 0u);
                    for (uint32_t v = 0u; v < V; ++v) {
                        if (sl.grammar_allowed_vocab[v] != 0u) {
                            any_ok = true;
                            one_row[v >> 5u] |= (1u << (v & 31u));
                        }
                    }
                    for (uint16_t u = 0u; u < tr.num_nodes; ++u) {
                        mt.node_grammar_armed[u]       = 1u;
                        mt.node_grammar_any_allowed[u] = any_ok ? 1u : 0u;
                        std::memcpy(
                            mt.global_grammar_bits.data() + static_cast<size_t>(u) * glob_words,
                            one_row.data(),
                            glob_words * sizeof(uint32_t));
                    }
                }
            }
        }
    }

    const auto verify_start = std::chrono::steady_clock::now();
    if (!gpu_engine::cluster_bcast_tree_verify_gpu(
            eng,
            verify_trees.data(),
            gpu_runner ? gpu_metas.data() : nullptr,
            static_cast<uint32_t>(verify_trees.size()),
            eng->record_probes,
            gpu_runner ? gpu_outcomes.data() : nullptr,
            used_sharded_gpu_verify)) {
        return S16_ERR_RDMA_FAULT;
    }
    const float verify_ms = std::chrono::duration<float, std::milli>(
        std::chrono::steady_clock::now() - verify_start).count();
    ++eng->metrics.steps_total;

    /* Verify each slot's tree losslessly and queue CoalescedTruncate + Delta-Log Replay KDA Commit */
    size_t row_cursor = 0u;
    std::vector<std::pair<uint32_t, uint32_t>> finished;

    for (size_t t_idx = 0u; t_idx < verify_trees.size(); ++t_idx) {
        const auto& tr = verify_trees[t_idx];
        auto& sl = eng->slots[static_cast<size_t>(tr.slot)];
        const size_t tree_row_base = row_cursor;
        row_cursor += tr.num_nodes;

        uint16_t accepted_leaf_idx = 0u;
        int32_t  bonus_token_id    = 0;
        float*   tree_logits       = nullptr;

        if (used_sharded_gpu_verify) {
            accepted_leaf_idx = gpu_outcomes[t_idx].accepted_leaf_idx;
            bonus_token_id    = gpu_outcomes[t_idx].bonus_token_id;
        } else {
            tree_logits = eng->last_fwd.full_logits_f32.data() + tree_row_base * V;

            const uint8_t* static_gmask =
                (sl.has_grammar && sl.grammar_state.grammar == nullptr &&
                 sl.grammar_allowed_vocab.size() == V)
                    ? sl.grammar_allowed_vocab.data()
                    : nullptr;
            const EngineDeferredGrammarState* pda_gstate =
                (sl.has_grammar && sl.grammar_state.grammar != nullptr)
                    ? &sl.grammar_state
                    : nullptr;
            const uint32_t* base_counts =
                (sl.generated_tok_counts.size() == V) ? sl.generated_tok_counts.data() : nullptr;

            // Keep the raw target rows intact for returned token logprobs.
            std::vector<float> filtered(tree_logits, tree_logits + size_t(tr.num_nodes) * V);
            WireTreeCmd verify_cmd{};
            prepare_penalized_filtered_tree_logits(
                tr,
                base_counts,
                V,
                sl.temperature,
                sl.top_k,
                sl.top_p,
                sl.presence_penalty,
                sl.frequency_penalty,
                static_gmask,
                filtered.data(),
                verify_cmd,
                &eng->model_cfg,
                &eng->vocab_table,
                pda_gstate);

            const auto outcome = cpu_ref::verify_speculative_tree_ref(verify_cmd, filtered.data(), V);
            accepted_leaf_idx = outcome.accepted_leaf_idx;
            bonus_token_id    = outcome.bonus_token_id;
        }

        uint16_t path_indices[kMaxWireTreeNodes]{};
        const uint32_t tau = tr.extract_root_to_leaf_path(accepted_leaf_idx, path_indices);

        /* Collect the newly accepted tokens: path_indices[1 .. tau-1] + bonus_token_id */
        std::vector<int32_t> new_toks;
        std::vector<uint16_t> logit_src_nodes;
        for (uint32_t k = 1u; k < tau; ++k) {
            new_toks.push_back(tr.nodes[path_indices[k]].token_id);
            logit_src_nodes.push_back(path_indices[k - 1u]);
        }
        new_toks.push_back(bonus_token_id);
        logit_src_nodes.push_back(accepted_leaf_idx);

        /* Truncate if stop/EOS/max_new_tokens is reached midway along the accepted speculative burst! */
        uint32_t actually_committed_path_nodes = 0u;
        uint32_t accepted_mask = 0u;
        uint16_t effective_leaf = 0u;
        bool slot_finished = false;
        const uint32_t slot_begin = emitted;

        for (size_t i = 0u; i < new_toks.size(); ++i) {
            /* Node path_indices[i] was evaluated in the target pass and produced new_toks[i]! */
            const uint16_t src_node = logit_src_nodes[i];
            accepted_mask |= (1u << src_node);
            effective_leaf = src_node;
            ++actually_committed_path_nodes;

            const int32_t emit_t   = new_toks[i];
            const int32_t emit_pos = static_cast<int32_t>(sl.tokens.size());
            const float lp = used_sharded_gpu_verify
                                 ? gpu_outcomes[t_idx].emitted_token_logprobs[std::min<size_t>(i, kMaxWireTreeNodes - 1u)]
                                 : compute_selected_token_logprob(
                                       tree_logits + static_cast<size_t>(src_node) * V, V, emit_t);

            sl.tokens.push_back(emit_t);
            if (emit_t >= 0 && static_cast<uint32_t>(emit_t) < V &&
                sl.generated_tok_counts.size() == V) {
                ++sl.generated_tok_counts[static_cast<size_t>(emit_t)];
            }
            sl.sam_index.extend_token(emit_t);
            sl.prompt_lookup.ingest_one(emit_t);
            ++sl.generated_tokens;
            ++eng->metrics.emitted_tokens_total;
            update_xtml_think_tracking(eng->model_cfg, eng->vocab_table, sl, emit_t);

            uint32_t fin_flag = 0u;
            const bool hit_stop = is_stop_token(eng->model_cfg, sl, emit_t, fin_flag);
            const bool hit_len  = (sl.max_new_tokens > 0u && sl.generated_tokens >= sl.max_new_tokens);
            if (!hit_stop && hit_len) fin_flag = S16_TOK_FLAG_FINISHED_LENGTH;

            const uint32_t spec_flag = (i + 1u < new_toks.size()) ? S16_TOK_FLAG_SPEC_ACCEPTED : 0u;
            if (spec_flag) ++eng->metrics.accepted_tokens_total;
            emit_tok(sl, emit_t, emit_pos, lp, tr.num_nodes,
                     static_cast<uint16_t>(new_toks.size()), spec_flag | fin_flag);

            if (hit_stop || hit_len || emitted >= max_out) {
                if (hit_stop || hit_len) slot_finished = true;
                break;
            }
        }
        if (emitted - slot_begin < new_toks.size()) {
            for (uint32_t i = slot_begin; i < emitted; ++i)
                out_tokens[i].accepted_in_step = static_cast<uint16_t>(emitted - slot_begin);
        }

        sl.prev_lexical_accepted = bypass[t_idx] ? actually_committed_path_nodes : 0u;
        const auto mode = static_cast<SpecVerifyMode>(tr.verify_mode);
        sl.step_counter += (mode == SpecVerifyMode::kGreedy || mode == SpecVerifyMode::kSharedGumbel)
                            ? actually_committed_path_nodes : 1u;
        if (dspark) {
            // Mirror the drain before a verification that could exceed the
            // pending ring. Include queued truncations in the next decision.
            if (sl.dspark_pending_rows + tr.num_nodes > kMaxWireTreeNodes)
                sl.dspark_pending_rows = 0u;
            sl.dspark_pending_rows += actually_committed_path_nodes;
        }

        /* Capture DSpark 5-layer AttnResidual taps from the exact accepted effective_leaf row! */
        const size_t tap_dim = eng->model_cfg.dspark_fusion_in_dim();
        if (tap_dim > 0u &&
            (tree_row_base + static_cast<size_t>(effective_leaf) + 1u) * tap_dim <=
                eng->last_fwd.dspark_row_taps.size()) {
            const bf16_t* tap_row =
                eng->last_fwd.dspark_row_taps.data() +
                (tree_row_base + static_cast<size_t>(effective_leaf)) * tap_dim;
            sl.last_dspark_taps.assign(tap_row, tap_row + tap_dim);
        } else {
            sl.last_dspark_taps = eng->last_fwd.dspark_last_row_taps;
        }

        /* Queue CoalescedTruncate + Delta-Log Replay KDA Commit for step t+1!
         * Notice: after committing `actually_committed_path_nodes` (root .. effective_leaf),
         * the KV/KDA state includes positions [0 .. base_pos + actually_committed_path_nodes - 1],
         * while `sl.tokens.back()` (at position `base_pos + actually_committed_path_nodes`) is the
         * un-evaluated anchor token for step t+1! */
        PendingTruncateBundle pb{};
        pb.item.slot               = tr.slot;
        pb.item.new_seq_len        = tr.base_pos + static_cast<int32_t>(actually_committed_path_nodes);
        pb.item.committed_count    = static_cast<int32_t>(actually_committed_path_nodes);
        pb.item.bonus_token_id     = sl.tokens.back();
        pb.item.accepted_tree_leaf = static_cast<int16_t>(effective_leaf);
        pb.item.flags              = static_cast<uint16_t>(kTruncFlagReplayDeltaLog) |
                                     (slot_finished ? static_cast<uint16_t>(kTruncFlagFinishedEos) : 0u);
        pb.item.accepted_path_mask = accepted_mask;
        pb.has_tree                = true;
        pb.tree                    = tr;
        eng->pending_truncates.push_back(pb);
        if (slot_finished) finished.emplace_back(sl.slot_idx, pb.item.new_seq_len);
    }

    // Gather the whole batch before resetting even the first finishing slot.
    // The accepted prefix ends just before the latest, unevaluated token.
    for (const auto& [slot, length] : finished) {
        if (!finish_slot(eng, eng->slots[slot], length)) return S16_ERR_RDMA_FAULT;
    }

    // Train once per physical batch, excluding drafting and host bookkeeping.
    eng->tree_cost.observe_step(total_verify_rows, emitted, verify_ms, num_active);
    // Acceptance is measured per verified slot, excluding prefill outputs.
    eng->verified_slot_steps_total += num_active;
    eng->decode_tokens_total += emitted;
    scheduler_refresh_metrics(eng);
    eng->metrics.last_step_ms = std::chrono::duration<float, std::milli>(
        std::chrono::steady_clock::now() - t_step_start).count();
    if (config.profile) {
        static thread_local unsigned s_prof_steps = 0u;
        if (++s_prof_steps <= 24u || (s_prof_steps % 64u) == 0u) {
            std::fprintf(stderr,
                         "[step] active=%u rows=%u emitted=%u draft_ms=%.2f verify_ms=%.2f total_ms=%.2f\n",
                         num_active, total_verify_rows, emitted, draft_ms, verify_ms,
                         eng->metrics.last_step_ms);
        }
    }
    *out_count = emitted;
    return S16_OK;
}

s16_status_t scheduler_idle_tick(s16_engine_s* eng, uint32_t /*budget_us*/) {
    if (!eng) return S16_ERR_INVALID_ARG;
    if (!eng->is_worker) {
        if (!cluster_flush_pending_truncates(eng)) return S16_ERR_RDMA_FAULT;
        scheduler_refresh_metrics(eng);
    }
    return S16_OK;
}

void scheduler_refresh_metrics(s16_engine_s* eng) noexcept {
    if (!eng) return;
    uint32_t act = 0u;
    for (const auto& sl : eng->slots) {
        if (sl.lifecycle != SlotLifecycle::kFree) ++act;
    }
    eng->metrics.active_slots  = act;
    eng->metrics.kv_used_pages = eng->kv_kda.kv_vmm.used_pages();
    eng->metrics.kv_free_pages = eng->kv_kda.kv_vmm.free_pages();

    const auto* gpu = gpu_engine::lookup_engine_gpu_runner(eng);
    const auto* vt  = gpu_engine::query_gpu_backend_vtable();
    if (gpu && vt && vt->allocated_device_bytes) {
        eng->metrics.uma_allocated_bytes =
            eng->slab_layout.total_slab_bytes + vt->allocated_device_bytes(gpu);
    } else {
        eng->metrics.uma_allocated_bytes =
            eng->slab_layout.total_slab_bytes + eng->kv_kda.kv_vmm.mapped_vmm_bytes() +
            eng->kv_kda.kda_delta_mgr.total_committed_bytes();
    }
    const auto available = gpu_engine::query_host_mem_available_bytes_c();
    const uint64_t cluster = eng->cluster_uma_available_bytes;
    eng->metrics.uma_available_bytes = available && cluster ? std::min(cluster, available)
                                                          : (available ? available : cluster);
    eng->metrics.rdma_fault_code =
        (eng->coherent_slab != nullptr)
            ? static_cast<const GpuDirectRingControl*>(eng->coherent_slab)->fault.status
            : 0u;
    eng->metrics.max_vrm_acpitz_c = eng->thermal_state.max_vrm_acpitz_c;
    eng->metrics.max_gpu_temp_c   = eng->thermal_state.max_gpu_temp_c;
    if (eng->fabric) {
        eng->metrics.rdma_bytes_tx_total = eng->fabric->total_tx_bytes();
        eng->metrics.rdma_bytes_rx_total = eng->fabric->total_rx_bytes();
    }
    if (eng->verified_slot_steps_total > 0ULL) {
        eng->metrics.mean_accept_len =
            static_cast<float>(eng->decode_tokens_total) /
            static_cast<float>(eng->verified_slot_steps_total);
    }
}

} // namespace s16::engine
