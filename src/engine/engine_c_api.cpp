#include "s16_spec_planner.hpp"

#include <array>
#include <atomic>
#include <cmath>
#include <condition_variable>
#include <cstring>
#include <memory>
#include <mutex>
#include <new>
#include <thread>
#include <vector>

#include "s16_cpu_ref.hpp"
#include "s16_fast.h"

namespace {

inline uint64_t fnv1a64_floats(const float* data, size_t count) noexcept {
    uint64_t h = 14695981039346656037ULL;
    const auto* bytes = reinterpret_cast<const uint8_t*>(data);
    const size_t nbytes = count * sizeof(float);
    for (size_t i = 0u; i < nbytes; ++i) {
        h ^= static_cast<uint64_t>(bytes[i]);
        h *= 1099511628211ULL;
    }
    return h;
}

s16_status_t init_single_rank_instance(
    const s16_init_cfg_t* cfg,
    std::shared_ptr<s16::SimulatedK2K8Hub>* shared_hub_ptr,
    s16_engine_t** out_engine)
{
    if (!cfg || !out_engine) return S16_ERR_INVALID_ARG;
    if (cfg->abi_version != S16_ABI_VERSION || cfg->struct_size != sizeof(s16_init_cfg_t)) {
        return S16_ERR_ABI_MISMATCH;
    }
    if (cfg->world_size == 0u || cfg->world_size > S16_DEFAULT_WORLD_SIZE ||
        cfg->rank >= cfg->world_size) {
        return S16_ERR_INVALID_ARG;
    }

    auto eng = std::unique_ptr<s16_engine_s>(new (std::nothrow) s16_engine_s());
    if (!eng) return S16_ERR_OOM_UMA_FLOOR;

    eng->init_cfg = *cfg;
    if (eng->init_cfg.ep_size == 0u)     eng->init_cfg.ep_size     = eng->init_cfg.world_size;
    if (eng->init_cfg.moe_tp_size == 0u) eng->init_cfg.moe_tp_size = 1u;
    if (eng->init_cfg.ep_size * eng->init_cfg.moe_tp_size != eng->init_cfg.world_size) {
        return S16_ERR_INVALID_ARG;
    }
    if (eng->init_cfg.max_slots == 0u)   eng->init_cfg.max_slots   = S16_DEFAULT_MAX_SLOTS;
    if (eng->init_cfg.max_slots > S16_MAX_SLOTS) return S16_ERR_INVALID_ARG;
    if (eng->init_cfg.max_tree_nodes == 0u) eng->init_cfg.max_tree_nodes = 16u;
    if (eng->init_cfg.max_tree_nodes > s16::kMaxWireTreeNodes) {
        eng->init_cfg.max_tree_nodes = s16::kMaxWireTreeNodes;
    }
    if (eng->init_cfg.prefill_chunk_tokens == 0u) eng->init_cfg.prefill_chunk_tokens = 2048u;
    if (shared_hub_ptr != nullptr) {
        eng->init_cfg.external_fabric_hub = shared_hub_ptr;
    }

    if ((cfg->init_flags & S16_INIT_FLAG_MICRO_16RANK) != 0u) {
        eng->model_cfg = S16ModelConfig::micro_16rank();
    } else if ((cfg->init_flags & S16_INIT_FLAG_MINI_GOLDEN) != 0u) {
        eng->model_cfg = S16ModelConfig::mini_golden();
    } else {
        /* If no pack_path is supplied on host CPU backend, default to micro_16rank so embedded runs fit RAM cleanly */
        if ((!cfg->pack_path || cfg->pack_path[0] == '\0') &&
            (cfg->init_flags & S16_INIT_FLAG_CPU_BACKEND) != 0u) {
            eng->model_cfg = S16ModelConfig::micro_16rank();
        } else {
            eng->model_cfg = S16ModelConfig::kimi_k31_pro();
        }
    }

    if (!eng->model_cfg.validate(eng->init_cfg.world_size)) {
        return S16_ERR_INVALID_ARG;
    }

    if (eng->init_cfg.max_model_len == 0u) {
        eng->init_cfg.max_model_len = eng->model_cfg.max_position_embeddings;
    }
    if (eng->init_cfg.kv_pool_tokens == 0u) {
        eng->init_cfg.kv_pool_tokens = std::min<uint32_t>(eng->init_cfg.max_model_len, 4096u);
    }

    eng->is_worker = ((eng->init_cfg.init_flags & S16_INIT_FLAG_WORKER) != 0u) || (eng->init_cfg.rank > 0u);
    eng->record_probes = true;
    if (!eng->is_worker) {
        eng->vocab_table.init_for_model(eng->model_cfg, cfg->pack_path);
    }

    if (cfg->pack_path && cfg->pack_path[0] != '\0') {
        if (!eng->weights.load_from_s16p_file(
                cfg->pack_path, eng->model_cfg,
                eng->init_cfg.rank, eng->init_cfg.world_size,
                eng->init_cfg.ep_size, eng->init_cfg.moe_tp_size,
                nullptr, cfg->dspark_pack_path)) {
            return S16_ERR_PACK_CORRUPT;
        }
    } else {
        eng->weights.init_from_seed(
            eng->model_cfg,
            eng->init_cfg.rank, eng->init_cfg.world_size,
            eng->init_cfg.ep_size, eng->init_cfg.moe_tp_size,
            42ULL);
    }

    const s16_status_t hs = s16::engine::cluster_init_and_handshake(eng.get(), nullptr);
    if (hs != S16_OK) {
        s16::engine::cluster_shutdown(eng.get());
        return hs;
    }

    eng->kv_kda.init(
        eng->model_cfg, eng->topo,
        eng->init_cfg.rank, eng->init_cfg.world_size,
        eng->init_cfg.max_slots, eng->init_cfg.kv_pool_tokens,
        false);

    eng->slots.resize(eng->init_cfg.max_slots);
    for (uint32_t s = 0u; s < eng->init_cfg.max_slots; ++s) {
        eng->slots[s].slot_idx = s;
    }
    s16::engine::scheduler_refresh_metrics(eng.get());

    *out_engine = eng.release();
    return S16_OK;
}

} // namespace

/* ============================================================================
 * 1. Extern "C" Layout-Locked ABI v1 Entrypoints (`include/s16_fast.h`)
 * ============================================================================ */

extern "C" {

uint32_t s16_abi_version(void) {
    return S16_ABI_VERSION;
}

const char* s16_status_str(s16_status_t status) {
    switch (status) {
        case S16_OK:                   return "S16_OK";
        case S16_ERR_ABI_MISMATCH:     return "S16_ERR_ABI_MISMATCH";
        case S16_ERR_INVALID_ARG:      return "S16_ERR_INVALID_ARG";
        case S16_ERR_IO:               return "S16_ERR_IO";
        case S16_ERR_PACK_CORRUPT:     return "S16_ERR_PACK_CORRUPT";
        case S16_ERR_STARTUP_DISAGREE: return "S16_ERR_STARTUP_DISAGREE";
        case S16_ERR_OOM_UMA_FLOOR:    return "S16_ERR_OOM_UMA_FLOOR";
        case S16_ERR_RDMA_FAULT:       return "S16_ERR_RDMA_FAULT";
        case S16_ERR_THERMAL_TRIP:     return "S16_ERR_THERMAL_TRIP";
        case S16_ERR_SLOT_FULL:        return "S16_ERR_SLOT_FULL";
        case S16_ERR_NOT_FOUND:        return "S16_ERR_NOT_FOUND";
        case S16_ERR_INTERNAL:         return "S16_ERR_INTERNAL";
    }
    return "S16_ERR_UNKNOWN";
}

s16_status_t s16_engine_create(const s16_init_cfg_t* cfg, s16_engine_t** out_engine) {
    if (!cfg || !out_engine) return S16_ERR_INVALID_ARG;
    *out_engine = nullptr;

    /* Embedded Multi-Rank Convenience Mode:
     * When Rank 0 is created with world_size > 1, S16_INIT_FLAG_SIM_FABRIC, and
     * external_fabric_hub == nullptr (e.g. s16-serve dlopen E2E tests!), automatically
     * create an internal SimulatedK2K8Hub and spawn background worker threads 1..W-1! */
    if (cfg->world_size > 1u &&
        cfg->rank == 0u &&
        (cfg->init_flags & S16_INIT_FLAG_WORKER) == 0u &&
        (cfg->init_flags & S16_INIT_FLAG_SIM_FABRIC) != 0u &&
        cfg->external_fabric_hub == nullptr)
    {
        auto hub = s16::create_simulated_k2k8_hub(cfg->world_size);
        const uint32_t W = cfg->world_size;
        std::vector<s16_engine_t*> workers(W - 1u, nullptr);
        std::vector<s16_status_t>  w_status(W - 1u, S16_ERR_INTERNAL);
        std::vector<std::thread>   init_threads;
        init_threads.reserve(W - 1u);

        auto derive_worker_pack_path = [](const char* rank0_path, uint32_t r) -> std::string {
            if (!rank0_path || rank0_path[0] == '\0') return {};
            std::string s(rank0_path);
            const std::string needle = "rank00.s16p";
            const size_t pos = s.rfind(needle);
            if (pos != std::string::npos) {
                char rep[32]{};
                std::snprintf(rep, sizeof(rep), "rank%02u.s16p", r);
                s.replace(pos, needle.size(), rep);
            }
            return s;
        };

        std::vector<std::string> worker_pack_paths(W - 1u);
        std::vector<std::string> worker_dspark_paths(W - 1u);
        for (uint32_t r = 1u; r < W; ++r) {
            worker_pack_paths[r - 1u]   = derive_worker_pack_path(cfg->pack_path, r);
            worker_dspark_paths[r - 1u] = derive_worker_pack_path(cfg->dspark_pack_path, r);
        }

        for (uint32_t r = 1u; r < W; ++r) {
            init_threads.emplace_back([&, r]() {
                s16_init_cfg_t wcfg = *cfg;
                wcfg.rank       = r;
                wcfg.init_flags |= S16_INIT_FLAG_WORKER;
                if (!worker_pack_paths[r - 1u].empty()) {
                    wcfg.pack_path = worker_pack_paths[r - 1u].c_str();
                }
                if (!worker_dspark_paths[r - 1u].empty()) {
                    wcfg.dspark_pack_path = worker_dspark_paths[r - 1u].c_str();
                }
                w_status[r - 1u] = init_single_rank_instance(&wcfg, &hub, &workers[r - 1u]);
            });
        }

        s16_engine_t* rank0 = nullptr;
        const s16_status_t st0 = init_single_rank_instance(cfg, &hub, &rank0);
        for (auto& th : init_threads) th.join();

        bool all_ok = (st0 == S16_OK && rank0 != nullptr);
        for (uint32_t r = 1u; r < W; ++r) {
            if (w_status[r - 1u] != S16_OK || !workers[r - 1u]) all_ok = false;
        }
        if (!all_ok) {
            if (rank0) s16_engine_destroy(rank0);
            for (auto* w : workers) {
                if (w) s16_engine_destroy(w);
            }
            return (st0 != S16_OK) ? st0 : S16_ERR_STARTUP_DISAGREE;
        }

        rank0->owned_sim_hub = hub;
        rank0->owned_workers = workers;
        rank0->owned_worker_threads.reserve(W - 1u);
        for (uint32_t r = 1u; r < W; ++r) {
            s16_engine_t* w_eng = workers[r - 1u];
            rank0->owned_worker_threads.emplace_back([w_eng]() {
                while (!w_eng->shutdown_done.load()) {
                    uint32_t dummy = 0u;
                    if (s16_engine_step(w_eng, nullptr, 0u, &dummy) != S16_OK) {
                        break;
                    }
                }
            });
        }
        *out_engine = rank0;
        return S16_OK;
    }

    return init_single_rank_instance(cfg, nullptr, out_engine);
}

void s16_engine_destroy(s16_engine_t* engine) {
    if (!engine) return;
    s16::engine::cluster_shutdown(engine);
    delete engine;
}

s16_status_t s16_engine_info(const s16_engine_t* engine, s16_engine_info_t* out_info) {
    if (!engine || !out_info) return S16_ERR_INVALID_ARG;
    std::lock_guard<std::mutex> lk(engine->api_mu);
    std::memset(out_info, 0, sizeof(*out_info));

    out_info->abi_version        = S16_ABI_VERSION;
    out_info->world_size         = engine->init_cfg.world_size;
    out_info->rank               = engine->init_cfg.rank;
    out_info->ep_size            = engine->init_cfg.ep_size;
    out_info->moe_tp_size        = engine->init_cfg.moe_tp_size;
    out_info->num_layers         = engine->model_cfg.num_hidden_layers;
    out_info->hidden_size        = engine->model_cfg.hidden_size;
    out_info->vocab_size         = engine->model_cfg.vocab_size;
    out_info->max_model_len      = engine->init_cfg.max_model_len;
    out_info->kv_pool_tokens     = engine->init_cfg.kv_pool_tokens;
    out_info->max_slots          = engine->init_cfg.max_slots;
    out_info->max_tree_nodes     = engine->init_cfg.max_tree_nodes;

    uint64_t caps = S16_CAP_DELTA_LOG_KDA | S16_CAP_RADIX_KDA_SNAP |
                    S16_CAP_JSON_GRAMMAR | S16_CAP_VRM_THERMAL_PACE | S16_CAP_CPU_PARITY_PROBE;
    if ((engine->init_cfg.init_flags & S16_INIT_FLAG_SIM_FABRIC) != 0u ||
        engine->init_cfg.external_fabric_hub != nullptr) {
        caps |= S16_CAP_SIM_FABRIC;
    } else if (engine->init_cfg.world_size > 1u) {
        caps |= S16_CAP_K2K8_RDMA;
    }
    if (engine->init_cfg.world_size == 16u) caps |= S16_CAP_OWNER_CACHE_8;
    if (engine->model_cfg.has_dspark)       caps |= S16_CAP_DSPARK_TREE;
    if (engine->model_cfg.has_vision)       caps |= S16_CAP_MOONVIT3D;

    out_info->capabilities       = caps;
    out_info->startup_digest     = engine->startup_digest;
    out_info->pack_digest        = engine->weights.pack_digest;
    out_info->cache_namespace_id = 0x533136ULL;
    std::snprintf(out_info->model_id, sizeof(out_info->model_id), "%s", engine->model_cfg.config_name);
    return S16_OK;
}

s16_status_t s16_engine_submit(
    s16_engine_t* engine,
    const int32_t* token_ids,
    uint32_t num_tokens,
    const s16_submit_opts_t* opts)
{
    if (!engine) return S16_ERR_INVALID_ARG;
    std::lock_guard<std::mutex> lk(engine->api_mu);
    return s16::engine::scheduler_submit_request(engine, token_ids, num_tokens, nullptr, 0u, opts);
}

s16_status_t s16_engine_submit_multimodal(
    s16_engine_t* engine,
    const int32_t* token_ids,
    uint32_t num_tokens,
    const s16_image_ref_t* images,
    uint32_t num_images,
    const s16_submit_opts_t* opts)
{
    if (!engine) return S16_ERR_INVALID_ARG;
    std::lock_guard<std::mutex> lk(engine->api_mu);
    return s16::engine::scheduler_submit_request(engine, token_ids, num_tokens, images, num_images, opts);
}

s16_status_t s16_engine_step(
    s16_engine_t* engine,
    s16_step_token_t* out_tokens,
    uint32_t max_out_tokens,
    uint32_t* out_num_tokens)
{
    if (!engine) return S16_ERR_INVALID_ARG;
    std::lock_guard<std::mutex> lk(engine->api_mu);
    return s16::engine::scheduler_driver_step(engine, out_tokens, max_out_tokens, out_num_tokens);
}

s16_status_t s16_engine_idle_tick(s16_engine_t* engine, uint32_t budget_us) {
    if (!engine) return S16_ERR_INVALID_ARG;
    std::lock_guard<std::mutex> lk(engine->api_mu);
    return s16::engine::scheduler_idle_tick(engine, budget_us);
}

s16_status_t s16_engine_cancel(s16_engine_t* engine, uint64_t request_id) {
    if (!engine) return S16_ERR_INVALID_ARG;
    std::lock_guard<std::mutex> lk(engine->api_mu);
    return s16::engine::scheduler_cancel_request(engine, request_id);
}

s16_status_t s16_engine_metrics(const s16_engine_t* engine, s16_metrics_t* out_metrics) {
    if (!engine || !out_metrics) return S16_ERR_INVALID_ARG;
    std::lock_guard<std::mutex> lk(engine->api_mu);
    *out_metrics = engine->metrics;
    return S16_OK;
}

s16_status_t s16_engine_set_pace_deadline_us(s16_engine_t* engine, uint64_t earliest_deadline_us) {
    if (!engine) return S16_ERR_INVALID_ARG;
    std::lock_guard<std::mutex> lk(engine->api_mu);
    engine->pace_deadline_us = earliest_deadline_us;
    return S16_OK;
}

s16_status_t s16_engine_set_request_grammar(
    s16_engine_t* engine,
    uint64_t request_id,
    const char* json_schema_utf8,
    uint32_t schema_len)
{
    if (!engine) return S16_ERR_INVALID_ARG;
    std::lock_guard<std::mutex> lk(engine->api_mu);
    return s16::engine::scheduler_set_grammar(engine, request_id, json_schema_utf8, schema_len);
}

s16_status_t s16_engine_parity_probe(s16_engine_t* engine, s16_parity_probe_t* inout_probe) {
    if (!engine || !inout_probe) return S16_ERR_INVALID_ARG;
    std::lock_guard<std::mutex> lk(engine->api_mu);

    /* Ensure any queued CoalescedTruncate + Delta-Log Replay KDA Commit has executed! */
    if (!engine->is_worker) {
        (void)s16::engine::cluster_flush_pending_truncates(engine);
    }

    const float* src = nullptr;
    size_t count = 0u;
    uint32_t nvb = 0u;

    const auto kind = static_cast<s16_probe_kind_t>(inout_probe->probe_kind);
    if (kind == S16_PROBE_FINAL_LOGITS) {
        const uint32_t V = engine->model_cfg.vocab_size;
        if (engine->last_fwd.full_logits_f32.empty()) return S16_ERR_NOT_FOUND;
        const size_t total_rows = engine->last_fwd.full_logits_f32.size() / V;
        const size_t row = (inout_probe->token_pos >= 0 &&
                            static_cast<size_t>(inout_probe->token_pos) < total_rows)
                               ? static_cast<size_t>(inout_probe->token_pos)
                               : (total_rows - 1u);
        src   = engine->last_fwd.full_logits_f32.data() + row * V;
        count = V;
    } else if (kind == S16_PROBE_KDA_SSM_STATE) {
        const uint32_t sl = static_cast<uint32_t>(std::max<int32_t>(0, inout_probe->slot));
        if (sl >= engine->kv_kda.slot_kda_ssm.size()) return S16_ERR_NOT_FOUND;
        /* If token_pos == -2, return verify-stage in-flight leaf state for leaf = layer_idx! */
        if (inout_probe->token_pos == -2) {
            const uint32_t leaf = static_cast<uint32_t>(std::max<int32_t>(0, inout_probe->layer_idx));
            const auto& dl = engine->kv_kda.slot_inflight_deltas[sl];
            if (leaf >= dl.verify_inflight_ssm.size()) return S16_ERR_NOT_FOUND;
            src   = dl.verify_inflight_ssm[leaf].data();
            count = dl.verify_inflight_ssm[leaf].size();
        } else {
            src   = engine->kv_kda.slot_kda_ssm[sl].data();
            count = engine->kv_kda.slot_kda_ssm[sl].size();
        }
    } else {
        const int32_t L = inout_probe->layer_idx;
        if (L < 0 || static_cast<uint32_t>(L) >= engine->model_cfg.num_hidden_layers) {
            return S16_ERR_INVALID_ARG;
        }
        const size_t lu = static_cast<size_t>(L);
        if (kind == S16_PROBE_LAYER_ATTN_OUT && lu < engine->last_fwd.probe_attn_out.size()) {
            src   = engine->last_fwd.probe_attn_out[lu].data();
            count = engine->last_fwd.probe_attn_out[lu].size();
        } else if (kind == S16_PROBE_LAYER_FFN_OUT && lu < engine->last_fwd.probe_ffn_out.size()) {
            src   = engine->last_fwd.probe_ffn_out[lu].data();
            count = engine->last_fwd.probe_ffn_out[lu].size();
        } else if (kind == S16_PROBE_ATTNRES_MIXTURE && lu < engine->last_fwd.probe_attnres_mix.size()) {
            src   = engine->last_fwd.probe_attnres_mix[lu].data();
            count = engine->last_fwd.probe_attnres_mix[lu].size();
            nvb   = engine->last_fwd.probe_attnres_nvb[lu];
        } else {
            return S16_ERR_NOT_FOUND;
        }
    }

    if (!src || count == 0u) return S16_ERR_NOT_FOUND;

    double sq = 0.0;
    float max_a = 0.0f;
    for (size_t i = 0u; i < count; ++i) {
        const float v = src[i];
        sq += static_cast<double>(v) * static_cast<double>(v);
        const float a = std::fabs(v);
        if (a > max_a) max_a = a;
    }

    const size_t to_copy = (inout_probe->out_f32_buf != nullptr)
                               ? std::min<size_t>(count, static_cast<size_t>(inout_probe->out_buf_elems))
                               : 0u;
    if (to_copy > 0u) {
        std::memcpy(inout_probe->out_f32_buf, src, to_copy * sizeof(float));
    }
    inout_probe->written_elems = count;
    inout_probe->l2_norm       = std::sqrt(sq);
    inout_probe->max_abs_val   = max_a;
    inout_probe->attn_res_nvb  = nvb;
    inout_probe->state_fnv1a64 = fnv1a64_floats(src, count);
    return S16_OK;
}

} // extern "C"

/* ============================================================================
 * 2. 1-Rank Golden CPU Oracle vs 16-Rank K2xK8 Distributed Parity Harness
 *    (`s16::cpu_ref::run_1rank_vs_16rank_parity_check` declared in s16_cpu_ref.hpp)
 * ============================================================================ */

namespace s16::cpu_ref {

DistributedParityReport run_1rank_vs_16rank_parity_check(
    const S16ModelConfig& cfg,
    const int32_t* prompt_tokens,
    uint32_t prompt_len,
    uint64_t weight_init_seed)
{
    DistributedParityReport rep{};
    if (!prompt_tokens || prompt_len == 0u || !cfg.validate(16u)) {
        rep.passed = false;
        return rep;
    }

    const S16ClusterTopology topo = S16ClusterTopology::default_spark16();

    /* 1. Run 1-Rank Unsharded Golden Oracle (W = 1, zero RDMA collectives) */
    engine::ShardedModelWeights w1;
    w1.init_from_seed(cfg, 0u, 1u, 1u, 1u, weight_init_seed);

    engine::DistributedKvKdaStore st1;
    st1.init(cfg, topo, 0u, 1u, 4u, std::max<uint32_t>(512u, prompt_len + 128u), false);

    std::vector<WireRowMeta> rows(prompt_len);
    for (uint32_t i = 0u; i < prompt_len; ++i) {
        rows[i].slot       = 0;
        rows[i].pos        = static_cast<int32_t>(i);
        rows[i].token_id   = prompt_tokens[i];
        rows[i].parent_row = -1;
    }
    uint64_t seq1 = 1ULL;
    engine::StepForwardResult res1;
    if (!engine::execute_distributed_forward(
            cfg, topo, w1, st1, nullptr, seq1,
            rows.data(), prompt_len, false, true, true, res1, true)) {
        rep.passed = false;
        return rep;
    }

    /* 2. Run 16-Rank K_2 □ K_8 Distributed Execution Across 16 Concurrent Threads over SimulatedK2K8Fabric! */
    auto hub = create_simulated_k2k8_hub(16u);
    std::vector<engine::StepForwardResult> res16(16u);
    std::array<uint64_t, 16> tx_bytes{};
    std::array<uint8_t, 16>  ok16{};
    std::vector<std::thread> threads;
    threads.reserve(16u);

    std::mutex              bar_mu;
    std::condition_variable bar_cv;
    uint32_t                init_ready = 0u;
    uint32_t                fwd_done   = 0u;
    bool                    init_abort = false;

    const bool use_sp16 = ((prompt_len % 16u) == 0u);

    for (uint32_t r = 0u; r < 16u; ++r) {
        threads.emplace_back([&, r]() {
            engine::ShardedModelWeights wr;
            wr.init_from_seed(cfg, r, 16u, 16u, 1u, weight_init_seed);

            const DirectSlabLayout layout =
                DirectSlabLayout::compute(16u, std::max<size_t>(262144u, cfg.vocab_size * sizeof(float) * 8u));
            void* slab = nullptr;
            if (::posix_memalign(&slab, 4096u, layout.total_slab_bytes) != 0 || !slab) {
                std::lock_guard<std::mutex> lk(bar_mu);
                init_abort = true;
                bar_cv.notify_all();
                return;
            }
            std::memset(slab, 0, layout.total_slab_bytes);

            auto fab = create_simulated_k2k8_fabric(hub);
            if (!fab || !fab->init(topo, r, slab, layout)) {
                std::free(slab);
                std::lock_guard<std::mutex> lk(bar_mu);
                init_abort = true;
                bar_cv.notify_all();
                return;
            }

            /* Barrier 1: Ensure all 16 ranks have registered Direct-MR slabs before collectives start */
            {
                std::unique_lock<std::mutex> lk(bar_mu);
                ++init_ready;
                if (init_ready == 16u) {
                    bar_cv.notify_all();
                } else {
                    bar_cv.wait(lk, [&]() { return init_abort || init_ready == 16u; });
                }
                if (init_abort) {
                    lk.unlock();
                    fab->shutdown();
                    std::free(slab);
                    return;
                }
            }

            engine::DistributedKvKdaStore str;
            str.init(cfg, topo, r, 16u, 4u, std::max<uint32_t>(512u, prompt_len + 128u), false);

            uint64_t seqr = 1ULL;
            const bool fwd_ok = engine::execute_distributed_forward(
                cfg, topo, wr, str, fab.get(), seqr,
                rows.data(), prompt_len, use_sp16, true, true, res16[r], true);
            ok16[r]     = fwd_ok ? 1u : 0u;
            tx_bytes[r] = fab->total_tx_bytes();

            /* Barrier 2: Ensure all 16 ranks finish receiving final collectives before any rank unregisters QPs! */
            {
                std::unique_lock<std::mutex> lk(bar_mu);
                ++fwd_done;
                if (fwd_done == 16u) {
                    bar_cv.notify_all();
                } else {
                    bar_cv.wait(lk, [&]() { return fwd_done == 16u; });
                }
            }

            fab->shutdown();
            std::free(slab);
        });
    }
    for (auto& th : threads) th.join();

    for (uint32_t r = 0u; r < 16u; ++r) {
        if (ok16[r] == 0u) {
            rep.passed = false;
            return rep;
        }
        rep.total_rdma_bytes += static_cast<size_t>(tx_bytes[r]);
    }

    /* Compare Rank 0's final logits against 1-Rank Golden Oracle across all prompt positions */
    if (res16[0].full_logits_f32.size() != res1.full_logits_f32.size()) {
        rep.passed = false;
        return rep;
    }
    double sum_diff = 0.0;
    float max_diff  = 0.0f;
    const size_t N  = res1.full_logits_f32.size();
    for (size_t i = 0u; i < N; ++i) {
        const float d = std::fabs(res16[0].full_logits_f32[i] - res1.full_logits_f32[i]);
        sum_diff += static_cast<double>(d);
        if (d > max_diff) max_diff = d;
    }

    rep.max_abs_logit_diff     = max_diff;
    rep.mean_abs_logit_diff    = static_cast<float>(sum_diff / static_cast<double>(N));
    rep.top1_token_exact_match = (res16[0].certified_argmax_ids.back() == res1.certified_argmax_ids.back());
    rep.passed                 = (max_diff < 5e-2f) && rep.top1_token_exact_match;
    return rep;
}

} // namespace s16::cpu_ref
