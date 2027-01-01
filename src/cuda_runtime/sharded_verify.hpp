#pragma once
// Private runner implementation. Included after the local launchers so
// the same batch orchestration can run against the host test transport.

// Every tile contains whole trees. Slots can be noncontiguous in the original
// forward, and a tree keeps its own causal indices and Philox coordinates.
struct VerifySpan {
    uint32_t tree, source, first;
};

struct VerifyMask {
    const uint32_t* counts = nullptr;
    const uint32_t* bits = nullptr;
    const uint8_t* armed = nullptr;
    const uint8_t* any = nullptr;
};

// Reuse the per-tree mask scratch in stream order. Only the first scoring
// kernel consumes this metadata. Later passes read the packed masked scores.
static bool stage_verify_mask(GpuRunnerHandle* r, const GpuVerifyTreeSamplingMeta& mt,
                              uint32_t rows, uint32_t width, uint32_t offset, VerifyMask& mask) {
    const auto stream = r->streams.compute_stream();
    if ((mt.frequency_penalty != 0 || mt.presence_penalty != 0) && !mt.sparse_gen_counts.empty()) {
        std::vector<uint32_t> counts(width);
        for (const auto& [token, n] : mt.sparse_gen_counts) {
            const uint32_t local = static_cast<uint32_t>(token) - offset;
            if (local < width) counts[local] = n;
        }
        if (rt::memcpy_h2d_async(r->d_verify_gen_counts, counts.data(),
                                  width * sizeof(uint32_t), stream) != cudaSuccess) return false;
        mask.counts = r->d_verify_gen_counts;
    }
    if (!mt.has_grammar) return true;
    const uint32_t words = (width + 31u) / 32u;
    const uint32_t global_words = (r->cfg.vocab_size + 31u) / 32u;
    if (mt.global_grammar_bits.size() < size_t(rows) * global_words ||
        mt.node_grammar_armed.size() < rows || mt.node_grammar_any_allowed.size() < rows) return false;
    std::vector<uint32_t> bits(size_t(rows) * words);
    for (uint32_t u = 0; u < rows; ++u) {
        const auto* src = mt.global_grammar_bits.data() + size_t(u) * global_words;
        auto* dst = bits.data() + size_t(u) * words;
        if (!(offset % 32u)) {
            std::copy_n(src + offset / 32u, words, dst);
        } else {
            for (uint32_t v = 0; v < width; ++v) {
                const uint32_t id = v + offset;
                if (src[id >> 5u] & (1u << (id & 31u))) dst[v >> 5u] |= 1u << (v & 31u);
            }
        }
    }
    if (rt::memcpy_h2d_async(r->d_verify_gram_bits, bits.data(), bits.size() * sizeof(uint32_t),
                             stream) != cudaSuccess ||
        rt::memcpy_h2d_async(r->d_verify_gram_armed, mt.node_grammar_armed.data(), rows,
                             stream) != cudaSuccess ||
        rt::memcpy_h2d_async(r->d_verify_gram_any, mt.node_grammar_any_allowed.data(), rows,
                             stream) != cudaSuccess) return false;
    mask.bits = r->d_verify_gram_bits;
    mask.armed = r->d_verify_gram_armed;
    mask.any = r->d_verify_gram_any;
    return true;
}

// Mapped TX staging. RX is rank-major and reused only after consuming each
// gather. The 128-row histogram gather needs at most 2 MiB on 16 ranks.
struct NucleusTile {
    static constexpr uint32_t capacity = kernels::kNucleusTileRows;
    kernels::NucleusRadixBins bins[capacity];
    kernels::NucleusRadixRow state[capacity];
    kernels::NucleusSampling params[capacity];
    float maxima[capacity], tau[capacity];
    int32_t tie[capacity];
    float child_mass[capacity * 33u], child_prob[capacity * 32u];
    kernels::ShardedGumbelWinner local[capacity * 2u], kept[capacity * 16u], residual[capacity * 16u];
    kernels::GpuTreeVerifyOutcome outcomes[capacity];
};
static_assert(sizeof(NucleusTile) <= (4u << 20));

struct ArgmaxTile {
    kernels::ShardedGumbelWinner local[kMaxDecodeRows];
    float maxima[kMaxDecodeRows];
    uint64_t seeds[kMaxDecodeRows], steps[kMaxDecodeRows], positions[kMaxDecodeRows];
    float temperatures[kMaxDecodeRows];
};

bool vt_verify_trees_sharded_gpu(
    GpuRunnerHandle* r,
    uint64_t& inout_rdma_seq,
    const WireTreeCmd* trees,
    const GpuVerifyTreeSamplingMeta* metas,
    uint32_t num_trees,
    GpuVerifiedTreeResult* out_results)
{
    if (!r || !trees || !metas || !num_trees || num_trees > S16_MAX_SLOTS || !out_results ||
        cudaSetDevice(r->device_ordinal) != cudaSuccess) return false;
    const uint32_t W = r->init_cfg.world_size;
    if (!W || W > 16u || (W > 1u && !r->fabric) || r->last_forward_rows > kMaxDecodeRows ||
        r->coll_half_bytes < (4u << 20)) return false;
    const uint32_t V_loc = r->cfg.vocab_size / W;
    const uint32_t V_off = r->init_cfg.rank * V_loc;
    const uint32_t gram_words = (V_loc + 31u) / 32u;
    const auto cstream = r->streams.compute_stream();
    const auto eos = r->cfg.eos_token_id;
    auto gather = [&](const void* src, size_t bytes) {
        if (bytes > r->coll_half_bytes / W || rt::stream_sync(cstream) != cudaSuccess) return false;
        if (W > 1u) return r->fabric->pair_ag16(inout_rdma_seq++, src, bytes, r->h_coll_rx);
        std::memcpy(r->h_coll_rx, src, bytes);
        return true;
    };

    std::vector<WireTreeCmd> commands(trees, trees + num_trees);
    std::vector<GpuVerifiedTreeResult> results(num_trees);
    std::vector<VerifySpan> argmax, nucleus;
    uint32_t source = 0, argmax_rows = 0;
    bool batch_greedy = true, has_gumbel = false;
    for (uint32_t t = 0; t < num_trees; ++t) {
        auto& cmd = commands[t];
        const auto& mt = metas[t];
        if (!cmd.validate_topology() || source + cmd.num_nodes > r->last_forward_rows) return false;
        const bool greedy = !std::isfinite(cmd.temperature) || cmd.temperature <= 0 || mt.top_k == 1;
        if (greedy) {
            cmd.verify_mode = static_cast<uint8_t>(SpecVerifyMode::kGreedy);
            cmd.temperature = 0;
        } else if (cmd.verify_mode == static_cast<uint8_t>(SpecVerifyMode::kGreedy)) {
            cmd.verify_mode = static_cast<uint8_t>(SpecVerifyMode::kSharedGumbel);
        }
        batch_greedy &= greedy && !mt.has_grammar && !mt.frequency_penalty && !mt.presence_penalty;
        if (greedy || kernels::use_unfiltered_gumbel(cmd.top_p, mt.top_k,
                                                    static_cast<SpecVerifyMode>(cmd.verify_mode))) {
            has_gumbel |= !greedy;
            argmax.push_back({t, source, argmax_rows});
            argmax_rows += cmd.num_nodes;
        } else {
            // Center before scaling, including tiny positive T with no cutoff.
            // The winner kernel receives already normalized scores.
            cmd.temperature = 1.0f;
            nucleus.push_back({t, source, 0u});
        }
        source += cmd.num_nodes;
    }
    if (!batch_greedy && rt::memcpy_h2d_async(r->d_verify_cmd, commands.data(),
            num_trees * sizeof(WireTreeCmd), cstream) != cudaSuccess) return false;

    using Winner = kernels::ShardedGumbelWinner;
    if (argmax_rows) {
        auto* tile = new (r->h_coll_tx) ArgmaxTile;
        if (has_gumbel) std::fill_n(tile->maxima, argmax_rows, -INFINITY);
        if (batch_greedy) {
            S16_LAUNCH_KERNEL(s16_gpu_sharded_greedy_argmax_kernel, argmax_rows, 256u, 0u, cstream,
                nullptr, r->d_local_logits, nullptr, nullptr, nullptr, nullptr,
                tile->local, argmax_rows, V_loc, V_off, gram_words, eos, 0.0f, 0.0f);
            if (cudaGetLastError() != cudaSuccess) return false;
        } else for (const auto& [t, src, base] : argmax) {
            const auto& cmd = commands[t];
            const auto& mt = metas[t];
            const auto n = cmd.num_nodes;
            const float* logits = r->d_local_logits + size_t(src) * V_loc;
            VerifyMask mask;
            if (!stage_verify_mask(r, mt, n, V_loc, V_off, mask)) return false;
            if (!cmd.temperature) {
                S16_LAUNCH_KERNEL(s16_gpu_sharded_greedy_argmax_kernel, n, 256u, 0u, cstream,
                    r->d_verify_cmd + t, logits, mask.counts, mask.bits, mask.armed, mask.any,
                    tile->local + base, n, V_loc, V_off, gram_words, eos,
                    mt.frequency_penalty, mt.presence_penalty);
                if (cudaGetLastError() != cudaSuccess) return false;
                continue;
            }
            // Materialize the eligible penalized rows once, before sharing
            // maxima. The raw target buffer remains intact for logprobs.
            S16_LAUNCH_KERNEL(s16_sharded_nucleus_max_and_child_prob_kernel, n, 256u, 0u, cstream,
                r->d_verify_cmd + t, logits, mask.counts, mask.bits, mask.armed, mask.any,
                r->d_cert_ub_scratch + size_t(base) * V_loc, nullptr, nullptr, tile->maxima + base,
                nullptr, n, V_loc, V_off, gram_words, eos, mt.frequency_penalty, mt.presence_penalty, 0u);
            if (cudaGetLastError() != cudaSuccess) return false;
            for (uint16_t u = 0; u < n; ++u) {
                const uint32_t j = base + u;
                tile->seeds[j] = cmd.philox_seed;
                tile->steps[j] = cmd.philox_step;
                tile->positions[j] = uint64_t(cmd.base_pos) + cmd.nodes[u].depth;
                tile->temperatures[j] = cmd.temperature;
            }
        }
        if (has_gumbel) {
            if (!gather(tile->maxima, argmax_rows * sizeof(float))) return false;
            const auto* maxima = reinterpret_cast<const float*>(r->h_coll_rx);
            for (uint32_t u = 0; u < argmax_rows; ++u)
                for (uint32_t rk = 0; rk < W; ++rk)
                    tile->maxima[u] = std::max(tile->maxima[u], maxima[rk * argmax_rows + u]);
            for (const auto& span : argmax) {
                const auto& cmd = commands[span.tree];
                if (!cmd.temperature) continue;
                const auto base = span.first;
                if (kernels::launch_gpu_sharded_penalty_grammar_gumbel_max(
                        r->d_cert_ub_scratch + size_t(base) * V_loc, nullptr, nullptr, nullptr, nullptr,
                        nullptr, nullptr, nullptr, tile->seeds + base, tile->steps + base,
                        tile->positions + base, tile->temperatures + base, tile->maxima + base,
                        nullptr, nullptr, tile->local + base, cmd.num_nodes, V_loc, V_off, gram_words, eos,
                        cstream) != cudaSuccess) return false;
            }
        }
        if (!gather(tile->local, argmax_rows * sizeof(Winner))) return false;
        const auto* gathered = reinterpret_cast<const Winner*>(r->h_coll_rx);
        for (const auto& span : argmax) {
            const auto& cmd = commands[span.tree];
            auto& result = results[span.tree];
            uint16_t u = 0;
            while (true) {
                Winner best{-INFINITY, -1};
                for (uint32_t rank = 0; rank < W; ++rank) {
                    const auto w = gathered[rank * argmax_rows + span.first + u];
                    if (w.best_tok >= 0 && (w.best_gumbel > best.best_gumbel ||
                        (w.best_gumbel == best.best_gumbel && (best.best_tok < 0 || w.best_tok < best.best_tok))))
                        best = w;
                }
                result.bonus_token_id = best.best_tok >= 0 ? best.best_tok : eos;
                result.accepted_path_mask |= 1u << u;
                uint16_t next = u + 1u;
                while (next < cmd.num_nodes && (cmd.nodes[next].parent_idx != static_cast<int16_t>(u) ||
                       cmd.nodes[next].token_id != result.bonus_token_id)) ++next;
                if (next >= cmd.num_nodes) break;
                u = next;
            }
            result.accepted_leaf_idx = u;
            result.committed_count = cmd.nodes[u].depth + 1u;
        }
    }

    for (size_t begin = 0; begin < nucleus.size();) {
        auto* tile = new (r->h_coll_tx) NucleusTile;
        // The forward has finished using certification scratch. Preserve
        // d_local_logits for exact, untransformed log probabilities below.
        float* scores = r->d_cert_ub_scratch;
        uint32_t rows = 0u;
        bool residual = false;
        size_t end = begin;
        for (; end < nucleus.size(); ++end) {
            auto& span = nucleus[end];
            const auto t = span.tree;
            const auto& cmd = commands[t];
            const auto& mt = metas[t];
            const uint32_t n = cmd.num_nodes;
            if (rows + n > NucleusTile::capacity) break;
            span.first = rows;
            residual |= cmd.verify_mode != static_cast<uint8_t>(SpecVerifyMode::kSharedGumbel);
            std::fill_n(tile->params + rows, n,
                        kernels::NucleusSampling{trees[t].temperature, cmd.top_p, mt.top_k});
            VerifyMask mask;
            if (!stage_verify_mask(r, mt, n, V_loc, V_off, mask)) return false;
            S16_LAUNCH_KERNEL(s16_sharded_nucleus_max_and_child_prob_kernel, n, 256u, 0u, cstream,
                r->d_verify_cmd + t, r->d_local_logits + size_t(span.source) * V_loc,
                mask.counts, mask.bits, mask.armed, mask.any, scores + size_t(rows) * V_loc,
                nullptr, nullptr, tile->maxima + rows, nullptr, n, V_loc, V_off, gram_words,
                eos, mt.frequency_penalty, mt.presence_penalty, 0u);
            if (cudaGetLastError() != cudaSuccess) return false;
            rows += n;
        }
        if (!rows || !gather(tile->maxima, rows * sizeof(float))) return false;
        const auto* maxima = reinterpret_cast<const float*>(r->h_coll_rx);
        for (uint32_t u = 0; u < rows; ++u) {
            tile->maxima[u] = maxima[u];
            for (uint32_t rk = 1; rk < W; ++rk)
                tile->maxima[u] = std::max(tile->maxima[u], maxima[rk * rows + u]);
        }
        bool normalized = false;
        auto collect = [&](uint32_t id_bits, uint32_t shift, bool mass) {
            if (kernels::launch_gpu_sharded_nucleus_radix(
                    scores, normalized ? nullptr : tile->maxima, 1.0f, tile->state, tile->bins,
                    rows, V_loc, V_off, id_bits, shift, mass, cstream, tile->params) != cudaSuccess)
                return false;
            normalized = true;
            return gather(tile->bins, rows * sizeof(*tile->bins));
        };
        const auto* bins = reinterpret_cast<const kernels::NucleusRadixBins*>(r->h_coll_rx);
        if (!kernels::select_nucleus_cutoff(rows, W, r->cfg.vocab_size, -1, 1.0f, tile->state,
                bins, collect, tile->tau, tile->tie, tile->params)) return false;
        if (!normalized && kernels::launch_gpu_sharded_nucleus_radix(
                scores, tile->maxima, 1.0f, tile->state, nullptr, rows, V_loc, V_off,
                0u, 0u, false, cstream, tile->params) != cudaSuccess) return false;

        if (residual) {
            for (size_t i = begin; i < end; ++i) {
                const auto& span = nucleus[i];
                const auto base = span.first;
                const auto n = commands[span.tree].num_nodes;
                S16_LAUNCH_KERNEL(s16_sharded_nucleus_max_and_child_prob_kernel, n, 256u, 0u, cstream,
                    r->d_verify_cmd + span.tree, scores + size_t(base) * V_loc, nullptr, nullptr, nullptr, nullptr,
                    nullptr, tile->tau + base, tile->tie + base, nullptr, tile->child_mass + 33u * base,
                    n, V_loc, V_off, gram_words, eos, 0.0f, 0.0f, 1u);
                if (cudaGetLastError() != cudaSuccess) return false;
            }
            if (rt::stream_sync(cstream) != cudaSuccess) return false;
            auto* sums = reinterpret_cast<float*>(r->h_coll_rx);
            if (W > 1u) {
                if (!r->fabric->ar16_f32(inout_rdma_seq++, tile->child_mass, sums, rows * 33u)) return false;
            } else std::copy_n(tile->child_mass, rows * 33u, sums);
            for (uint32_t u = 0; u < rows; ++u) {
                const float z = std::max(sums[u * 33u], 1e-12f);
                for (uint32_t c = 0; c < 32u; ++c)
                    tile->child_prob[u * 32u + c] = sums[u * 33u + 1u + c] / z;
            }
        }

        for (size_t i = begin; i < end; ++i) {
            const auto& span = nucleus[i];
            const auto t = span.tree, base = span.first;
            if (kernels::launch_gpu_sharded_nucleus_tree_verify(
                    r->d_verify_cmd + t, scores + size_t(base) * V_loc, nullptr, nullptr, nullptr, nullptr,
                    nullptr, nullptr, tile->tau + base, tile->tie + base, nullptr, nullptr, nullptr, nullptr,
                    nullptr, tile->local + base, residual ? tile->local + rows + base : nullptr, nullptr,
                    commands[t].num_nodes, V_loc, V_off, gram_words, metas[t].top_k, eos,
                    0.0f, 0.0f, 0u, cstream) != cudaSuccess) return false;
        }
        const uint32_t stride = residual ? rows * 2u : rows;
        if (!gather(tile->local, stride * sizeof(Winner))) return false;
        const auto* raw = reinterpret_cast<const Winner*>(r->h_coll_rx);
        for (uint32_t u = 0; u < rows; ++u) {
            for (uint32_t rk = 0; rk < 16u; ++rk) {
                const uint32_t idx = rk * stride + u;
                tile->kept[u * 16u + rk] = rk < W ? raw[idx] : Winner{-INFINITY, -1};
                if (residual)
                    tile->residual[u * 16u + rk] = rk < W ? raw[idx + rows] : Winner{-INFINITY, -1};
            }
        }
        for (size_t i = begin; i < end; ++i) {
            const auto& span = nucleus[i];
            const auto t = span.tree, base = span.first;
            if (kernels::launch_gpu_sharded_nucleus_tree_verify(
                    r->d_verify_cmd + t, nullptr, nullptr, nullptr, nullptr, nullptr,
                    nullptr, nullptr, nullptr, nullptr, nullptr, residual ? tile->child_prob + 32u * base : nullptr,
                    tile->kept + 16u * base, residual ? tile->residual + 16u * base : nullptr,
                    nullptr, nullptr, nullptr, tile->outcomes + (i - begin),
                    commands[t].num_nodes, V_loc, V_off, gram_words, metas[t].top_k, eos,
                    0.0f, 0.0f, 1u, cstream) != cudaSuccess) return false;
        }
        if (rt::stream_sync(cstream) != cudaSuccess) return false;
        for (size_t i = begin; i < end; ++i) {
            const auto t = nucleus[i].tree;
            const auto& out = tile->outcomes[i - begin];
            if (out.slot != commands[t].slot || out.philox_step_used != commands[t].philox_step ||
                out.accepted_leaf_idx >= commands[t].num_nodes || !out.committed_count) return false;
            auto& result = results[t];
            result.accepted_leaf_idx = out.accepted_leaf_idx;
            result.committed_count = out.committed_count;
            result.accepted_path_mask = out.accepted_path_mask;
            result.bonus_token_id = out.bonus_token_id >= 0 ? out.bonus_token_id : eos;
        }
        begin = end;
    }

    size_t row_cursor = 0;
    for (uint32_t t = 0; t < num_trees; ++t) {
        const auto& mt = metas[t];
        const auto& norm_cmd = commands[t];
        auto& vres = results[t];
        const uint32_t N = norm_cmd.num_nodes;
        const float* d_tree_logits = r->d_local_logits + row_cursor * V_loc;
        row_cursor += N;
        if (!mt.return_logprobs) continue;
        /* Compute exact raw target logprobs along accepted path (`tau` tokens, `<= 32` floats!) */
        uint16_t path[kMaxWireTreeNodes]{};
        const uint32_t tau = norm_cmd.extract_root_to_leaf_path(vres.accepted_leaf_idx, path);
        if (tau > 0u) {
            auto* h_sel_toks = reinterpret_cast<int32_t*>(r->h_coll_tx);
            auto* h_loc_max  = reinterpret_cast<float*>(r->h_coll_tx + 256u);
            auto* h_loc_sel  = reinterpret_cast<float*>(r->h_coll_tx + 512u);
            auto* h_loc_sum  = reinterpret_cast<float*>(r->h_coll_tx + 768u);
            auto* h_ag_max   = reinterpret_cast<float*>(r->h_coll_rx);

            /* Gather the `tau` source rows' local logits into contiguous rows if needed, or index per-node */
            int32_t all_node_sel[kMaxWireTreeNodes]{};
            for (uint32_t u = 0u; u < N; ++u) all_node_sel[u] = vres.bonus_token_id;
            for (uint32_t k = 1u; k < tau; ++k) {
                all_node_sel[path[k - 1u]] = norm_cmd.nodes[path[k]].token_id;
            }
            all_node_sel[vres.accepted_leaf_idx] = vres.bonus_token_id;
            std::memcpy(h_sel_toks, all_node_sel, N * sizeof(int32_t));

            S16_LAUNCH_KERNEL(
                s16_sharded_logprob_stats_pass1_kernel, N, 256u, 0u, cstream,
                d_tree_logits, h_sel_toks, h_loc_max, h_loc_sel, N, V_loc, V_off);
            if (cudaGetLastError() != cudaSuccess || rt::stream_sync(cstream) != cudaSuccess) return false;

            if (r->fabric && W > 1u) {
                if (!r->fabric->pair_ag16(inout_rdma_seq++, h_loc_max, N * sizeof(float), h_ag_max)) return false;
            } else {
                std::memcpy(h_ag_max, h_loc_max, N * sizeof(float));
            }
            for (uint32_t u = 0u; u < N; ++u) {
                float mx = -std::numeric_limits<float>::infinity();
                for (uint32_t rk = 0u; rk < W; ++rk) {
                    const float v = h_ag_max[static_cast<size_t>(rk) * N + u];
                    if (v > mx) mx = v;
                }
                h_loc_max[u] = std::isfinite(mx) ? mx : 0.0f;
            }

            S16_LAUNCH_KERNEL(
                s16_sharded_logprob_stats_pass2_kernel, N, 256u, 0u, cstream,
                d_tree_logits, h_loc_max, h_loc_sum, N, V_loc);
            if (cudaGetLastError() != cudaSuccess || rt::stream_sync(cstream) != cudaSuccess) return false;

            /* Pack `[h_loc_sel(N) | h_loc_sum(N)]` into 1 tiny `2*N` float `AR16`! */
            std::memcpy(h_loc_sel + N, h_loc_sum, N * sizeof(float));
            if (r->fabric && W > 1u) {
                if (!r->fabric->ar16_f32(inout_rdma_seq++, h_loc_sel, h_ag_max, 2u * N)) return false;
            } else {
                std::memcpy(h_ag_max, h_loc_sel, 2u * N * sizeof(float));
            }

            for (uint32_t i = 0u; i < tau; ++i) {
                const uint16_t src_u = (i + 1u < tau) ? path[i] : vres.accepted_leaf_idx;
                const float sel_l    = h_ag_max[src_u];
                const float sum_e    = std::max<float>(h_ag_max[N + src_u], 1e-12f);
                vres.emitted_token_logprobs[i] = (sel_l - h_loc_max[src_u]) - std::log(sum_e);
            }
        }
    }
    // A failed launch or copy must never expose stale or partial outcomes.
    std::copy(results.begin(), results.end(), out_results);
    return true;
}
