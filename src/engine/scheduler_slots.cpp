#include "s16_spec_planner.hpp"

#include <algorithm>
#include <chrono>
#include <cmath>
#include <cstring>
#include <limits>
#include <thread>

#include "s16_cpu_ref.hpp"

namespace s16::engine {

namespace {

inline void update_xtml_think_tracking(
    const S16ModelConfig& cfg,
    RequestSlotState& sl,
    int32_t tok) noexcept
{
    /* Tracks <|open|>think...<|close|>think transitions & </think>-deferred JSON grammar arming! */
    if (tok == cfg.xtml_open_token_id) {
        sl.saw_xtml_open  = true;
        sl.saw_xtml_close = false;
        return;
    }
    if (tok == cfg.xtml_close_token_id) {
        sl.saw_xtml_close = true;
        sl.saw_xtml_open  = false;
        if (sl.in_think_channel) {
            sl.in_think_channel = false;
            if (sl.has_grammar) {
                sl.grammar_armed = true;
            }
        }
        return;
    }
    if (tok == cfg.xtml_sep_token_id) {
        sl.saw_xtml_open  = false;
        sl.saw_xtml_close = false;
    }
}

inline bool is_stop_token(
    const S16ModelConfig& cfg,
    const RequestSlotState& sl,
    int32_t tok,
    uint32_t& out_finish_flag) noexcept
{
    out_finish_flag = 0u;
    /* When </think>-deferred grammar is active inside <think>, block premature EOS */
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
    float max_l = row_logits[0];
    for (uint32_t v = 1u; v < vocab_size; ++v) {
        if (row_logits[v] > max_l) max_l = row_logits[v];
    }
    double sum_exp = 0.0;
    for (uint32_t v = 0u; v < vocab_size; ++v) {
        sum_exp += std::exp(static_cast<double>(row_logits[v] - max_l));
    }
    return static_cast<float>(static_cast<double>(row_logits[selected_tok] - max_l) - std::log(sum_exp));
}

inline void apply_grammar_mask_to_logits(
    const RequestSlotState& sl,
    float* logits_buf,
    uint32_t num_nodes,
    uint32_t vocab_size) noexcept
{
    if (!sl.has_grammar || !sl.grammar_armed || sl.grammar_allowed_vocab.size() != vocab_size) {
        return;
    }
    for (uint32_t n = 0u; n < num_nodes; ++n) {
        float* row = logits_buf + static_cast<size_t>(n) * vocab_size;
        bool any_allowed = false;
        for (uint32_t v = 0u; v < vocab_size; ++v) {
            if (sl.grammar_allowed_vocab[v] != 0u) {
                any_allowed = true;
                break;
            }
        }
        if (!any_allowed) continue;
        for (uint32_t v = 0u; v < vocab_size; ++v) {
            if (sl.grammar_allowed_vocab[v] == 0u) {
                row[v] = -1e30f;
            }
        }
    }
}

inline void park_slot_into_radix_if_eligible(s16_engine_s* eng, RequestSlotState& sl) {
    if ((sl.req_flags & S16_REQ_FLAG_NO_PREFIX_CACHE) != 0u) return;
    /* Ensure any pending Delta-Log KDA commit is flushed before snapshotting KDA state! */
    (void)cluster_flush_pending_truncates(eng);
    const uint32_t committed_len = eng->kv_kda.slot_seq_lens[sl.slot_idx];
    const uint32_t full_blocks   = std::min<uint32_t>(
        committed_len / kKvPageTokens,
        static_cast<uint32_t>(sl.tokens.size() / kKvPageTokens));
    if (full_blocks > 0u) {
        /* Note: only snapshot if committed_len sits cleanly on full_blocks * 64 */
        if (committed_len == full_blocks * kKvPageTokens) {
            (void)cluster_bcast_park_radix(
                eng, sl.slot_idx, sl.cache_salt_hash, sl.tokens.data(), full_blocks);
        }
    }
}

} // namespace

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
    for (uint32_t i = 0u; i < num_tokens; ++i) {
        if (token_ids[i] < 0 || static_cast<uint32_t>(token_ids[i]) >= eng->model_cfg.vocab_size) {
            return S16_ERR_INVALID_ARG;
        }
    }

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
    (void)cluster_flush_pending_truncates(eng);
    if (!cluster_bcast_reset_slot(eng, slot)) {
        return S16_ERR_RDMA_FAULT;
    }

    auto& sl = eng->slots[slot];
    sl = RequestSlotState{};
    sl.lifecycle          = SlotLifecycle::kPrefilling;
    sl.request_id         = opts->request_id;
    sl.slot_idx           = slot;
    sl.prompt_len         = num_tokens;
    sl.tokens.assign(token_ids, token_ids + num_tokens);
    sl.submit_opts_req_id = opts->request_id;
    sl.cache_salt_hash    = opts->cache_salt_hash;
    sl.rng_seed           = (opts->seed != 0ULL) ? opts->seed : (opts->request_id ^ 0x533136ULL);
    sl.max_new_tokens     = opts->max_new_tokens;
    sl.temperature        = opts->temperature;
    sl.top_p              = (opts->top_p > 0.0f && opts->top_p <= 1.0f) ? opts->top_p : 1.0f;
    sl.top_k              = opts->top_k;
    sl.req_flags          = opts->req_flags;
    sl.verify_mode        = opts->verify_mode;
    sl.max_spec_tree_nodes= opts->max_spec_tree_nodes;
    sl.num_stop_tokens    = std::min<uint8_t>(opts->num_stop_tokens, 4u);
    for (uint8_t i = 0u; i < sl.num_stop_tokens; ++i) {
        sl.stop_token_ids[i] = opts->stop_token_ids[i];
    }

    sl.in_think_channel = ((opts->req_flags & S16_REQ_FLAG_THINKING_ON) != 0u);
    sl.has_grammar      = ((opts->req_flags & S16_REQ_FLAG_GRAMMAR_ACTIVE) != 0u);
    sl.grammar_armed    = sl.has_grammar && !sl.in_think_channel;

    sl.sam_index.reset();
    sl.sam_index.extend_span(token_ids, num_tokens);
    sl.prompt_lookup.reset();
    sl.prompt_lookup.ingest_tokens(token_ids, num_tokens);

    if (images && num_images > 0u) {
        if (!cluster_bcast_vision_encode(eng, slot, images, num_images)) {
            return S16_ERR_RDMA_FAULT;
        }
    }

    /* Check co-snapshotting HybridRadixPrefixCache (attaches COW OwnerCache pages + restores KDA state!) */
    uint32_t matched_toks = 0u;
    if ((opts->req_flags & S16_REQ_FLAG_NO_PREFIX_CACHE) == 0u && num_images == 0u) {
        if (!cluster_bcast_resume_radix(eng, slot, opts->cache_salt_hash, token_ids, num_tokens, matched_toks)) {
            return S16_ERR_RDMA_FAULT;
        }
    }
    sl.cached_prefix_tokens = matched_toks;
    sl.prefill_cursor       = matched_toks;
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
            (void)cluster_bcast_reset_slot(eng, sl.slot_idx);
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
            sl.has_grammar    = true;
            sl.grammar_schema.assign(schema_utf8, schema_len);
            /* Defer grammar arming until </think> if currently thinking! */
            sl.grammar_armed  = !sl.in_think_channel;
            sl.grammar_allowed_vocab.assign(eng->model_cfg.vocab_size, 1u);
            /* Block raw special XTML opener inside structured JSON body except <|close|>response / EOS */
            if (eng->model_cfg.xtml_open_token_id >= 0 &&
                static_cast<uint32_t>(eng->model_cfg.xtml_open_token_id) < eng->model_cfg.vocab_size) {
                sl.grammar_allowed_vocab[static_cast<size_t>(eng->model_cfg.xtml_open_token_id)] = 0u;
            }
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

    /* Worker ranks (1..15) execute one polled lockstep command from the wired RDMA control ring */
    if (eng->is_worker) {
        const bool alive = cluster_worker_step_once(eng);
        return (alive || eng->shutdown_done.load()) ? S16_OK : S16_ERR_RDMA_FAULT;
    }

    const auto t_step_start = std::chrono::steady_clock::now();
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

    /* Phase A: Service 1 Adaptive Sliced Prefill Chunk (Interleaved with Active Decode + VRM Pacing) */
    for (auto& sl : eng->slots) {
        if (sl.lifecycle != SlotLifecycle::kPrefilling) continue;

        /* Closed-loop VRM acpitz thermal guard */
        if (eng->thermal_state.throttle_level == static_cast<uint8_t>(ThermalThrottleLevel::kEmergencyAbort)) {
            return S16_ERR_THERMAL_TRIP;
        }
        if ((eng->init_cfg.init_flags & S16_INIT_FLAG_VRM_PACE) != 0u &&
            eng->thermal_state.pace_sleep_us > 0u) {
            std::this_thread::sleep_for(std::chrono::microseconds(
                std::min<uint32_t>(eng->thermal_state.pace_sleep_us, 25000u)));
        }

        const uint32_t rem = sl.prompt_len - sl.prefill_cursor;
        const uint32_t cfg_chunk =
            (eng->init_cfg.prefill_chunk_tokens > 0u) ? eng->init_cfg.prefill_chunk_tokens : 2048u;
        const uint32_t therm_cap =
            (eng->thermal_state.chunk_max_tokens > 0u) ? eng->thermal_state.chunk_max_tokens : cfg_chunk;
        uint32_t max_slice = std::min<uint32_t>(cfg_chunk, therm_cap);

        /* Align prefill slice to 64-token Radix block boundary (and multiple of W=16 for SP=16+EP=16!) */
        uint32_t chunk = std::min<uint32_t>(rem, max_slice);
        const uint32_t next_page_rem = kKvPageTokens - (sl.prefill_cursor % kKvPageTokens);
        if (rem > next_page_rem && chunk > next_page_rem && (sl.prefill_cursor % kKvPageTokens) != 0u) {
            chunk = next_page_rem;
        } else if (chunk < rem && eng->init_cfg.world_size > 1u && chunk >= eng->init_cfg.world_size) {
            chunk = (chunk / eng->init_cfg.world_size) * eng->init_cfg.world_size;
        }

        const bool is_final_chunk = (sl.prefill_cursor + chunk == sl.prompt_len);
        const bool use_sp16 =
            (eng->init_cfg.world_size > 1u) &&
            (eng->init_cfg.ep_size == eng->init_cfg.world_size) &&
            (eng->init_cfg.moe_tp_size == 1u) &&
            (chunk >= eng->init_cfg.world_size) &&
            ((chunk % eng->init_cfg.world_size) == 0u);

        if (!cluster_bcast_prefill_step(
                eng, sl.slot_idx, static_cast<int32_t>(sl.prefill_cursor),
                sl.tokens.data() + sl.prefill_cursor, chunk, use_sp16, is_final_chunk)) {
            return S16_ERR_RDMA_FAULT;
        }

        sl.prefill_cursor += chunk;
        eng->metrics.prefill_tokens_total += chunk;
        ++eng->metrics.steps_total;

        /* Co-snapshot completed 64-token block boundaries (BOTH OwnerCache pages & KDA state!) into Radix cache */
        if ((sl.req_flags & S16_REQ_FLAG_NO_PREFIX_CACHE) == 0u &&
            (sl.prefill_cursor % kKvPageTokens) == 0u &&
            sl.prefill_cursor < sl.prompt_len) {
            const uint32_t blks = sl.prefill_cursor / kKvPageTokens;
            if (cluster_bcast_park_radix(eng, sl.slot_idx, sl.cache_salt_hash, sl.tokens.data(), blks)) {
                ++eng->metrics.kda_snapshots_stored;
            }
        }

        if (is_final_chunk) {
            sl.last_dspark_taps = eng->last_fwd.dspark_last_row_taps;
            const uint32_t V = eng->model_cfg.vocab_size;
            float* last_logits =
                eng->last_fwd.full_logits_f32.empty()
                    ? nullptr
                    : (eng->last_fwd.full_logits_f32.data() + static_cast<size_t>(chunk - 1u) * V);
            if (last_logits) {
                apply_grammar_mask_to_logits(sl, last_logits, 1u, V);
            }

            int32_t first_tok = eng->last_fwd.certified_argmax_ids.back();
            if (last_logits && (sl.temperature > 0.0f || (sl.has_grammar && sl.grammar_armed))) {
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
                const auto vo = cpu_ref::verify_speculative_tree_ref(single_node, last_logits, V);
                first_tok = vo.bonus_token_id;
            }

            const float lp = compute_selected_token_logprob(last_logits, V, first_tok);
            const int32_t emit_pos = static_cast<int32_t>(sl.tokens.size());
            sl.tokens.push_back(first_tok);
            sl.sam_index.extend_token(first_tok);
            sl.prompt_lookup.ingest_one(first_tok);
            ++sl.generated_tokens;
            ++eng->metrics.emitted_tokens_total;
            update_xtml_think_tracking(eng->model_cfg, sl, first_tok);

            uint32_t fin_flag = 0u;
            const bool hit_stop = is_stop_token(eng->model_cfg, sl, first_tok, fin_flag);
            const bool hit_len  = (sl.max_new_tokens > 0u && sl.generated_tokens >= sl.max_new_tokens);
            if (!hit_stop && hit_len) fin_flag = S16_TOK_FLAG_FINISHED_LENGTH;

            emit_tok(sl, first_tok, emit_pos, lp, 1u, 1u, S16_TOK_FLAG_PREFILL_DONE | fin_flag);

            if (hit_stop || hit_len || sl.max_new_tokens == 0u) {
                park_slot_into_radix_if_eligible(eng, sl);
                (void)cluster_bcast_reset_slot(eng, sl.slot_idx);
                sl.lifecycle = SlotLifecycle::kFree;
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
        if (sl.lifecycle == SlotLifecycle::kDecoding && emitted < max_out) {
            active_decode_slots.push_back(sl.slot_idx);
        }
    }
    if (active_decode_slots.empty()) {
        (void)cluster_flush_pending_truncates(eng);
        scheduler_refresh_metrics(eng);
        return S16_OK;
    }

    const uint32_t num_active = static_cast<uint32_t>(active_decode_slots.size());
    std::vector<WireTreeCmd> verify_trees;
    verify_trees.reserve(num_active);

    for (uint32_t s_idx : active_decode_slots) {
        auto& sl = eng->slots[s_idx];
        const int32_t anchor_tok = sl.tokens.back();
        const int32_t anchor_pos = static_cast<int32_t>(sl.tokens.size() - 1u);

        const bool want_spec =
            ((eng->init_cfg.init_flags & S16_INIT_FLAG_DSPARK) != 0u ||
             (sl.req_flags & S16_REQ_FLAG_SPEC_TREE) != 0u) &&
            (eng->init_cfg.max_tree_nodes > 1u);

        const uint32_t req_cap =
            (sl.max_spec_tree_nodes > 0u)
                ? std::min<uint32_t>(sl.max_spec_tree_nodes, eng->init_cfg.max_tree_nodes)
                : eng->init_cfg.max_tree_nodes;
        const uint32_t rem_gen =
            (sl.max_new_tokens > sl.generated_tokens) ? (sl.max_new_tokens - sl.generated_tokens) : 1u;
        const uint32_t tree_cap = want_spec ? std::clamp<uint32_t>( std::min<uint32_t>(req_cap, rem_gen), 1u, kMaxWireTreeNodes) : 1u;

        std::vector<DraftCandidateBranch> candidates;
        if (tree_cap > 1u) {
            /* Lane 1: 16-way sharded 5-layer Qwen3-SWA DSpark + BF16 VanillaMarkov + confidence_head */
            if ((eng->init_cfg.init_flags & S16_INIT_FLAG_DSPARK) != 0u &&
                eng->model_cfg.has_dspark &&
                sl.last_dspark_taps.size() == eng->model_cfg.dspark_fusion_in_dim()) {
                (void)cluster_bcast_dspark_draft(
                    eng, s_idx, anchor_pos, anchor_tok,
                    std::min<uint32_t>(eng->model_cfg.dspark_block_size, tree_cap - 1u),
                    candidates);
            }

            /* Lane 2: Online Baker Parameterized Suffix Automaton (`SkeletonSamIndex`, 0 RoCE bytes!) */
            int32_t sam_toks[8]{};
            float   sam_conf[8]{};
            const uint32_t sam_n = sl.sam_index.propose_continuation(
                sl.tokens.data(), sl.tokens.size(),
                std::min<uint32_t>(7u, tree_cap - 1u), sam_toks, sam_conf);
            if (sam_n > 0u) {
                DraftCandidateBranch b_sam{};
                b_sam.tokens.assign(sam_toks, sam_toks + sam_n);
                b_sam.probs.assign(sam_conf, sam_conf + sam_n);
                b_sam.confidences.assign(sam_conf, sam_conf + sam_n);
                candidates.push_back(std::move(b_sam));
            }

            /* Lane 3: Allocation-Free 4-Gram Ring `PromptLookup` (0 RoCE bytes!) */
            if (sl.tokens.size() >= 3u) {
                int32_t pld_toks[8]{};
                float   pld_conf[8]{};
                const size_t tsz = sl.tokens.size();
                const uint32_t pld_n = sl.prompt_lookup.propose_chain(
                    sl.tokens[tsz - 3u], sl.tokens[tsz - 2u], sl.tokens[tsz - 1u],
                    std::min<uint32_t>(6u, tree_cap - 1u), pld_toks, pld_conf);
                if (pld_n > 0u) {
                    DraftCandidateBranch b_pld{};
                    b_pld.tokens.assign(pld_toks, pld_toks + pld_n);
                    b_pld.probs.assign(pld_conf, pld_conf + pld_n);
                    b_pld.confidences.assign(pld_conf, pld_conf + pld_n);
                    candidates.push_back(std::move(b_pld));
                }
            }
        }

        const auto vmode = (sl.temperature <= 0.0f)
                               ? SpecVerifyMode::kGreedy
                               : static_cast<SpecVerifyMode>(sl.verify_mode);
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
            ++sl.step_counter,
            sl.has_grammar && sl.grammar_armed,
            eng->tree_cost,
            candidates);
        verify_trees.push_back(tcmd);
        eng->metrics.draft_tokens_total += (tcmd.num_nodes - 1u);
    }

    /* Execute single-pass target tree verification across all 16 ranks (piggybacking prior CoalescedTruncates!) */
    if (!cluster_bcast_tree_verify(eng, verify_trees.data(), static_cast<uint32_t>(verify_trees.size()), true)) {
        return S16_ERR_RDMA_FAULT;
    }
    ++eng->metrics.steps_total;

    const auto t_after_fwd = std::chrono::steady_clock::now();
    const float step_ms = std::chrono::duration<float, std::milli>(t_after_fwd - t_step_start).count();
    eng->metrics.last_step_ms = step_ms;

    /* Verify each slot's tree losslessly and queue CoalescedTruncate + Delta-Log Replay KDA Commit */
    const uint32_t V = eng->model_cfg.vocab_size;
    size_t row_cursor = 0u;
    uint32_t total_verify_rows = 0u;
    for (const auto& tr : verify_trees) total_verify_rows += tr.num_nodes;

    for (const auto& tr : verify_trees) {
        auto& sl = eng->slots[static_cast<size_t>(tr.slot)];
        const size_t tree_row_base = row_cursor;

        float* tree_logits = eng->last_fwd.full_logits_f32.data() + row_cursor * V;
        row_cursor += tr.num_nodes;
        apply_grammar_mask_to_logits(sl, tree_logits, tr.num_nodes, V);

        const auto outcome = cpu_ref::verify_speculative_tree_ref(tr, tree_logits, V);
        /* Number of newly generated tokens accepted from draft + 1 bonus token:
         * outcome.committed_count is path length tau (root + tau-1 draft tokens), plus bonus_token_id!
         * Total new tokens emitted in this step = (tau - 1) draft tokens + 1 bonus token = tau! */
        uint16_t path_indices[kMaxWireTreeNodes]{};
        const uint32_t tau = tr.extract_root_to_leaf_path(outcome.accepted_leaf_idx, path_indices);

        eng->metrics.accepted_tokens_total += (tau > 0u ? (tau - 1u) : 0u);
        eng->tree_cost.observe_step(total_verify_rows, std::max<uint32_t>(1u, tau), step_ms / static_cast<float>(num_active));

        /* Collect the newly accepted tokens: path_indices[1 .. tau-1] + bonus_token_id */
        std::vector<int32_t> new_toks;
        std::vector<uint16_t> logit_src_nodes;
        for (uint32_t k = 1u; k < tau; ++k) {
            new_toks.push_back(tr.nodes[path_indices[k]].token_id);
            logit_src_nodes.push_back(path_indices[k - 1u]);
        }
        new_toks.push_back(outcome.bonus_token_id);
        logit_src_nodes.push_back(outcome.accepted_leaf_idx);

        /* Truncate if stop/EOS/max_new_tokens is reached midway along the accepted speculative burst! */
        uint32_t actually_committed_path_nodes = 0u;
        uint32_t accepted_mask = 0u;
        uint16_t effective_leaf = 0u;
        bool slot_finished = false;

        for (size_t i = 0u; i < new_toks.size(); ++i) {
            /* Node path_indices[i] was evaluated in the target pass and produced new_toks[i]! */
            const uint16_t src_node = logit_src_nodes[i];
            accepted_mask |= (1u << src_node);
            effective_leaf = src_node;
            ++actually_committed_path_nodes;

            const int32_t emit_t   = new_toks[i];
            const int32_t emit_pos = static_cast<int32_t>(sl.tokens.size());
            const float lp = compute_selected_token_logprob(
                tree_logits + static_cast<size_t>(src_node) * V, V, emit_t);

            sl.tokens.push_back(emit_t);
            sl.sam_index.extend_token(emit_t);
            sl.prompt_lookup.ingest_one(emit_t);
            ++sl.generated_tokens;
            ++eng->metrics.emitted_tokens_total;
            update_xtml_think_tracking(eng->model_cfg, sl, emit_t);

            uint32_t fin_flag = 0u;
            const bool hit_stop = is_stop_token(eng->model_cfg, sl, emit_t, fin_flag);
            const bool hit_len  = (sl.max_new_tokens > 0u && sl.generated_tokens >= sl.max_new_tokens);
            if (!hit_stop && hit_len) fin_flag = S16_TOK_FLAG_FINISHED_LENGTH;

            const uint32_t spec_flag = (i + 1u < new_toks.size()) ? S16_TOK_FLAG_SPEC_ACCEPTED : 0u;
            emit_tok(sl, emit_t, emit_pos, lp, tr.num_nodes,
                     static_cast<uint16_t>(new_toks.size()), spec_flag | fin_flag);

            if (hit_stop || hit_len || emitted >= max_out) {
                if (hit_stop || hit_len) slot_finished = true;
                break;
            }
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
        pb.item.flags              = kTruncFlagReplayDeltaLog | (slot_finished ? kTruncFlagFinishedEos : 0u);
        pb.item.accepted_path_mask = accepted_mask;
        pb.has_tree                = true;
        pb.tree                    = tr;
        eng->pending_truncates.push_back(pb);

        if (slot_finished) {
            park_slot_into_radix_if_eligible(eng, sl);
            (void)cluster_bcast_reset_slot(eng, sl.slot_idx);
            sl.lifecycle = SlotLifecycle::kFree;
        }
    }

    scheduler_refresh_metrics(eng);
    *out_count = emitted;
    return S16_OK;
}

s16_status_t scheduler_idle_tick(s16_engine_s* eng, uint32_t /*budget_us*/) {
    if (!eng) return S16_ERR_INVALID_ARG;
    if (!eng->is_worker) {
        (void)cluster_flush_pending_truncates(eng);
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
    eng->metrics.active_slots        = act;
    eng->metrics.kv_used_pages       = eng->kv_kda.kv_vmm.used_pages();
    eng->metrics.kv_free_pages       = eng->kv_kda.kv_vmm.free_pages();
    eng->metrics.uma_allocated_bytes =
        eng->slab_layout.total_slab_bytes + eng->kv_kda.kv_vmm.mapped_vmm_bytes() +
        eng->kv_kda.kda_delta_mgr.total_committed_bytes();
    eng->metrics.uma_available_bytes = eng->startup_agree.min_avail_ram_bytes;
    eng->metrics.max_vrm_acpitz_c    = eng->thermal_state.max_vrm_acpitz_c;
    eng->metrics.max_gpu_temp_c      = eng->thermal_state.max_gpu_temp_c;
    if (eng->fabric) {
        eng->metrics.rdma_bytes_tx_total = eng->fabric->total_tx_bytes();
        eng->metrics.rdma_bytes_rx_total = eng->fabric->total_rx_bytes();
    }
    if (eng->metrics.steps_total > 0ULL) {
        eng->metrics.mean_accept_len =
            static_cast<float>(eng->metrics.emitted_tokens_total) /
            static_cast<float>(eng->metrics.steps_total);
    }
}

} // namespace s16::engine
