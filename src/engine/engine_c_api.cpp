#include "s16_spec_planner.hpp"

#include <array>
#include <atomic>
#include <chrono>
#include <cmath>
#include <condition_variable>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <exception>
#include <memory>
#include <mutex>
#include <new>
#include <string>
#include <thread>
#include <unordered_map>
#include <vector>

#if defined(__linux__) || defined(__APPLE__)
#include <dirent.h>
#include <dlfcn.h>
#include <sys/stat.h>
#endif

#include "s16_cpu_ref.hpp"
#include "s16_direct.hpp"
#include "s16_fast.h"
#include "s16_gpu_engine.cuh"
#include "s16_gpu_startup.hpp"
#include "s16_pack_loader.hpp"

namespace s16::gpu_engine {

namespace {

std::atomic<const GpuBackendVtable*> g_gpu_vtable{nullptr};

struct EngineGpuBinding {
    GpuRunnerHandle* runner           = nullptr;
    void*            direct_mr_handle = nullptr;
};

std::mutex& gpu_binding_mutex() noexcept {
    static std::mutex mu;
    return mu;
}

std::unordered_map<const s16_engine_s*, EngineGpuBinding>& gpu_binding_map() noexcept {
    static std::unordered_map<const s16_engine_s*, EngineGpuBinding> mp;
    return mp;
}

} // namespace

void register_gpu_backend_vtable(const GpuBackendVtable* vtable) noexcept {
    if (vtable && vtable->abi_magic == GpuBackendVtable::kAbiMagic) {
        g_gpu_vtable.store(vtable, std::memory_order_release);
    }
}

const GpuBackendVtable* query_gpu_backend_vtable() noexcept {
    const GpuBackendVtable* vt = g_gpu_vtable.load(std::memory_order_acquire);
    if (vt) return vt;
#if defined(__linux__) || defined(__APPLE__)
    using GetterFn = const GpuBackendVtable* (*)(void);
    void* sym = ::dlsym(RTLD_DEFAULT, "s16_get_cuda_gpu_backend_vtable");
    if (sym != nullptr) {
        GetterFn fn = nullptr;
        std::memcpy(&fn, &sym, sizeof(fn));
        if (fn) {
            vt = fn();
            if (vt && vt->abi_magic == GpuBackendVtable::kAbiMagic) {
                g_gpu_vtable.store(vt, std::memory_order_release);
                return vt;
            }
        }
    }
#endif
    return nullptr;
}

void bind_engine_gpu_runner(
    const s16_engine_s* eng,
    GpuRunnerHandle* runner,
    void* direct_mr_alloc_handle) noexcept
{
    if (!eng) return;
    std::lock_guard<std::mutex> lk(gpu_binding_mutex());
    auto& slot = gpu_binding_map()[eng];
    if (runner != nullptr) slot.runner = runner;
    if (direct_mr_alloc_handle != nullptr) slot.direct_mr_handle = direct_mr_alloc_handle;
}

GpuRunnerHandle* lookup_engine_gpu_runner(const s16_engine_s* eng) noexcept {
    if (!eng) return nullptr;
    std::lock_guard<std::mutex> lk(gpu_binding_mutex());
    const auto& mp = gpu_binding_map();
    const auto it  = mp.find(eng);
    return (it != mp.end()) ? it->second.runner : nullptr;
}

void* lookup_engine_direct_mr_handle(const s16_engine_s* eng) noexcept {
    if (!eng) return nullptr;
    std::lock_guard<std::mutex> lk(gpu_binding_mutex());
    const auto& mp = gpu_binding_map();
    const auto it  = mp.find(eng);
    return (it != mp.end()) ? it->second.direct_mr_handle : nullptr;
}

void unbind_engine_gpu_runner(const s16_engine_s* eng) noexcept {
    if (!eng) return;
    std::lock_guard<std::mutex> lk(gpu_binding_mutex());
    gpu_binding_map().erase(eng);
}

uint64_t query_host_mem_available_bytes_c(uint64_t* sample_ms) noexcept {
#if defined(__linux__)
    static std::mutex              s_mu;
    static uint64_t                s_last_tick_ms = 0ULL;
    static uint64_t                s_cached_bytes = 0u;

    const uint64_t now_ms = static_cast<uint64_t>(
        std::chrono::duration_cast<std::chrono::milliseconds>(
            std::chrono::steady_clock::now().time_since_epoch())
            .count());
    {
        std::lock_guard<std::mutex> lk(s_mu);
        if (s_last_tick_ms != 0ULL && (now_ms - s_last_tick_ms) < 100ULL) {
            if (sample_ms) *sample_ms = s_last_tick_ms;
            return s_cached_bytes;
        }
        if (sample_ms) *sample_ms = now_ms;
        FILE* fp = std::fopen("/proc/meminfo", "r");
        if (fp) {
            char line[256]{};
            while (std::fgets(line, sizeof(line), fp)) {
                unsigned long long kb = 0ULL;
                if (std::sscanf(line, "MemAvailable: %llu kB", &kb) == 1) {
                    s_cached_bytes = static_cast<uint64_t>(kb) * 1024ULL;
                    s_last_tick_ms = now_ms;
                    std::fclose(fp);
                    return s_cached_bytes;
                }
            }
            std::fclose(fp);
        }
        s_last_tick_ms = now_ms;
        s_cached_bytes = 0u;
        return 0u;
    }
#else
    if (sample_ms) *sample_ms = 1;
    return (64ULL << 30);
#endif
}

bool poll_local_thermal_sensors_c(float& out_vrm_acpitz_c, float& out_gpu_temp_c) noexcept {
#if defined(__linux__)
    static std::mutex s_mu;
    static uint64_t   s_last_ms = 0ULL;
    static float      s_vrm_c   = 55.0f;
    static float      s_gpu_c   = 52.0f;
    static bool       s_valid   = false;

    const uint64_t now_ms = static_cast<uint64_t>(
        std::chrono::duration_cast<std::chrono::milliseconds>(
            std::chrono::steady_clock::now().time_since_epoch())
            .count());
    std::lock_guard<std::mutex> lk(s_mu);
    if (s_last_ms != 0ULL && (now_ms - s_last_ms) < 100ULL) {
        out_vrm_acpitz_c = s_vrm_c;
        out_gpu_temp_c   = s_gpu_c;
        return s_valid;
    }

    static const bool s_is_founders_240w = []() noexcept {
        FILE* pf = std::fopen("/sys/devices/virtual/dmi/id/product_name", "r");
        if (!pf) return false;
        char prod[128]{};
        const bool ok = (std::fgets(prod, sizeof(prod), pf) != nullptr);
        std::fclose(pf);
        return ok && (std::strstr(prod, "NVIDIA_DGX_Spark") != nullptr);
    }();

    float best_vrm        = -1.0f;
    float best_board_vrm  = -1.0f;
    float best_gpu        = -1.0f;
    float max_any         = -1.0f;

    DIR* dir = ::opendir("/sys/class/thermal");
    if (dir) {
        while (const dirent* ent = ::readdir(dir)) {
            if (std::strncmp(ent->d_name, "thermal_zone", 12) != 0) continue;
            const long zone_idx = std::strtol(ent->d_name + 12, nullptr, 10);
            char type_path[512]{};
            char temp_path[512]{};
            std::snprintf(type_path, sizeof(type_path), "/sys/class/thermal/%s/type", ent->d_name);
            std::snprintf(temp_path, sizeof(temp_path), "/sys/class/thermal/%s/temp", ent->d_name);

            char ztype[64]{};
            FILE* tf = std::fopen(type_path, "r");
            if (!tf) continue;
            const bool got_type = (std::fgets(ztype, sizeof(ztype), tf) != nullptr);
            std::fclose(tf);
            if (!got_type) continue;

            FILE* vf = std::fopen(temp_path, "r");
            if (!vf) continue;
            long milli_c = 0L;
            const int got = std::fscanf(vf, "%ld", &milli_c);
            std::fclose(vf);
            if (got != 1 || milli_c <= 0L) continue;

            const float deg_c = (milli_c > 250L)
                                    ? (static_cast<float>(milli_c) * 0.001f)
                                    : static_cast<float>(milli_c);
            if (deg_c <= 1.0f || deg_c >= 150.0f) continue;

            if (deg_c > max_any) max_any = deg_c;
            if (std::strstr(ztype, "acpitz") != nullptr || std::strstr(ztype, "vrm") != nullptr ||
                std::strstr(ztype, "tj") != nullptr) {
                if (deg_c > best_vrm) best_vrm = deg_c;
                if ((zone_idx == 1L || zone_idx == 3L) && deg_c > best_board_vrm) {
                    best_board_vrm = deg_c;
                }
            }
            if (std::strstr(ztype, "gpu") != nullptr || std::strstr(ztype, "GPU") != nullptr ||
                std::strstr(ztype, "soc") != nullptr) {
                if (deg_c > best_gpu) best_gpu = deg_c;
            }
        }
        ::closedir(dir);
    }

    if (best_board_vrm > 0.0f && best_vrm > 0.0f) {
        /* All GB10 boards (Founders NVIDIA_DGX_Spark, GX10, AI TOP ATOM, HP ZGX)
         * expose board/VRM thermistors on thermal_zone1 & thermal_zone3 (85 C target)
         * and Cortex-X925 CPU/SoC die thermistors on thermal_zone0 & thermal_zone2
         * (104.8 C trip). Normalize die headroom (-18 C) alongside board VRM. */
        (void)s_is_founders_240w;
        const float die_margin_equiv = std::max(0.0f, best_vrm - 18.0f);
        best_vrm = std::max(best_board_vrm, die_margin_equiv);
    }

    if (best_vrm > 0.0f) s_vrm_c = best_vrm;
    else if (max_any > 0.0f) s_vrm_c = max_any;

    if (best_gpu > 0.0f) s_gpu_c = best_gpu;
    else if (max_any > 0.0f) s_gpu_c = max_any;

    s_last_ms        = now_ms;
    // Fallback values remain available for pacing, but cannot qualify a run.
    s_valid = best_board_vrm > 0.0f && best_gpu > 0.0f;
    out_vrm_acpitz_c = s_vrm_c;
    out_gpu_temp_c   = s_gpu_c;
    return s_valid;
#else
    out_vrm_acpitz_c = 55.0f;
    out_gpu_temp_c   = 52.0f;
    return false;
#endif
}

} // namespace s16::gpu_engine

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
    if (eng->init_cfg.prefill_chunk_tokens == 0u) eng->init_cfg.prefill_chunk_tokens = 4800u;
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

    if ((eng->init_cfg.init_flags & S16_INIT_FLAG_REQUIRE_EP16) &&
        (eng->init_cfg.world_size != 16u || eng->init_cfg.ep_size != 16u ||
         eng->init_cfg.moe_tp_size != 1u)) return S16_ERR_INVALID_ARG;

    /* Auto-adopt pre-sharded SafeTensors directory topology (e.g. `part16`: EP=8 x MoE-TP=2)
     * BEFORE weight loading and cluster StartupAgreement verification! */
    if (cfg->pack_path && cfg->pack_path[0] != '\0' &&
        s16::pack::is_safetensors_path(cfg->pack_path)) {
        if (!s16::pack::probe_safetensors_pack_topology(
                cfg->pack_path,
                eng->model_cfg,
                eng->init_cfg.rank,
                eng->init_cfg.world_size,
                eng->init_cfg.ep_size,
                eng->init_cfg.moe_tp_size,
                nullptr)) {
            return S16_ERR_PACK_CORRUPT;
        }
        if (eng->init_cfg.ep_size * eng->init_cfg.moe_tp_size != eng->init_cfg.world_size) {
            return S16_ERR_INVALID_ARG;
        }
    }

    eng->is_worker = ((eng->init_cfg.init_flags & S16_INIT_FLAG_WORKER) != 0u) || (eng->init_cfg.rank > 0u);
    eng->record_probes = s16::gpu_engine::parity_probes_enabled(
        cfg->init_flags, std::getenv("S16_ENABLE_PARITY_PROBES"));

    if (!eng->is_worker) {
        eng->scheduler_config = s16::engine::SchedulerConfig::from_env();
        std::string tok_hint;
        if (cfg->tokenizer_path && cfg->tokenizer_path[0] != '\0') {
            tok_hint = cfg->tokenizer_path;
        } else if (cfg->pack_path && cfg->pack_path[0] != '\0') {
            tok_hint = cfg->pack_path;
#if defined(__linux__) || defined(__APPLE__)
            struct stat st{};
            if (::stat(cfg->pack_path, &st) == 0 && S_ISDIR(st.st_mode)) {
                if (!tok_hint.empty() && tok_hint.back() != '/') tok_hint.push_back('/');
                tok_hint += "tiktoken.model";
            }
#endif
        }
        eng->vocab_table.init_for_model(
            eng->model_cfg, tok_hint.empty() ? nullptr : tok_hint.c_str());
    }

    const auto* gpu_vt =
        ((cfg->init_flags & S16_INIT_FLAG_CPU_BACKEND) == 0u)
            ? s16::gpu_engine::query_gpu_backend_vtable()
            : nullptr;

    if (gpu_vt && cfg->world_size == 16u) {
        eng->init_cfg.uma_free_floor_bytes = std::max<uint64_t>(
            eng->init_cfg.uma_free_floor_bytes, S16_GB10_UMA_SAFE_FLOOR_BYTES);
    }

    // Bind and authenticate the source layout first. The GPU runner converts
    // the expert planes only after rank agreement and fabric initialization.
    const bool reshard = (eng->init_cfg.init_flags & S16_INIT_FLAG_REQUIRE_EP16) &&
                         eng->init_cfg.ep_size != 16u;
    if (reshard && (!gpu_vt || !gpu_vt->create_runner_and_load_weights ||
                    !gpu_vt->bind_fabric_and_alloc_state ||
                    eng->init_cfg.ep_size != 8u || eng->init_cfg.moe_tp_size != 2u)) {
        return S16_ERR_INVALID_ARG;
    }

    if (gpu_vt && gpu_vt->create_runner_and_load_weights && gpu_vt->bind_fabric_and_alloc_state) {
        /* 100% Native sm_121a GPU Execution Path (0 CPU weight duplicate, 0 mmap, full 24 MiB L2!) */
        s16::gpu_engine::GpuRunnerHandle* gpu_runner = nullptr;
        uint16_t gpu_flags = 0u;
        const s16_status_t wst = gpu_vt->create_runner_and_load_weights(
            eng->init_cfg, eng->model_cfg, &eng->weights.pack_digest, gpu_flags, &gpu_runner, nullptr);
        if (wst != S16_OK || !gpu_runner) {
            if (eng->init_cfg.world_size == 1u) return wst != S16_OK ? wst : S16_ERR_INTERNAL;
            gpu_flags |= s16::kStartupFlagPackFailed;
        }
        s16::gpu_engine::bind_engine_gpu_runner(eng.get(), gpu_runner, nullptr);

        const s16_status_t hs = s16::engine::cluster_init_and_handshake(eng.get(), nullptr, gpu_flags);
        if (hs != S16_OK || (gpu_flags & s16::kStartupFlagPackFailed) || (reshard && eng->record_probes)) {
            s16::engine::cluster_shutdown(eng.get());
            if (hs == S16_OK && reshard && eng->record_probes) return S16_ERR_INVALID_ARG;
            return wst != S16_OK ? wst : (hs != S16_OK ? hs : S16_ERR_INTERNAL);
        }

        s16::gpu_engine::init_kv_kda_metadata_only_for_gpu(
            eng->kv_kda, eng->model_cfg, eng->topo,
            eng->init_cfg.rank, eng->init_cfg.world_size,
            eng->init_cfg.max_slots, eng->init_cfg.kv_pool_tokens);

        const s16_status_t bst = gpu_vt->bind_fabric_and_alloc_state(
            gpu_runner, eng->topo, eng->fabric.get(), eng->coherent_slab, eng->slab_layout,
            eng->startup_agree.flags, eng->init_cfg, nullptr);
        // /health publishes the effective layout only after a successful bind.
        const bool tp16 = (eng->startup_agree.flags & s16::kStartupFlagMoeEp1Tp16) != 0u;
        const bool ep2 = (eng->startup_agree.flags & s16::kStartupFlagMoeEp2Tp8) != 0u;
        const uint32_t expected_ep = tp16 ? 1u : 2u;
        if (bst != S16_OK || ((tp16 || ep2) &&
            (eng->init_cfg.ep_size != expected_ep || eng->init_cfg.moe_tp_size != 16u / expected_ep))) {
            s16::engine::cluster_shutdown(eng.get());
            return bst != S16_OK ? bst : S16_ERR_STARTUP_DISAGREE;
        }
    } else {
        uint16_t weight_flags = 0u;
        if (cfg->pack_path && cfg->pack_path[0] != '\0') {
            if (!eng->weights.load_from_s16p_file(
                    cfg->pack_path, eng->model_cfg,
                    eng->init_cfg.rank, eng->init_cfg.world_size,
                    eng->init_cfg.ep_size, eng->init_cfg.moe_tp_size,
                    nullptr, cfg->dspark_pack_path)) {
                // A bad companion must veto startup on every peer, even
                // when only one rank received the wrong local shard.
                if (eng->init_cfg.world_size == 1u || !cfg->dspark_pack_path || !*cfg->dspark_pack_path)
                    return S16_ERR_PACK_CORRUPT;
                weight_flags |= s16::kStartupFlagPackFailed;
            }
        } else {
            eng->weights.init_from_seed(
                eng->model_cfg,
                eng->init_cfg.rank, eng->init_cfg.world_size,
                eng->init_cfg.ep_size, eng->init_cfg.moe_tp_size,
                42ULL);
        }

        if (!eng->weights.dspark.fc_col_shard.empty()) weight_flags |= s16::kStartupFlagDsparkLoaded;
        const s16_status_t hs = s16::engine::cluster_init_and_handshake(eng.get(), nullptr, weight_flags);
        if (hs != S16_OK || (weight_flags & s16::kStartupFlagPackFailed)) {
            s16::engine::cluster_shutdown(eng.get());
            return weight_flags & s16::kStartupFlagPackFailed ? S16_ERR_PACK_CORRUPT : hs;
        }

        eng->kv_kda.init(
            eng->model_cfg, eng->topo,
            eng->init_cfg.rank, eng->init_cfg.world_size,
            eng->init_cfg.max_slots, eng->init_cfg.kv_pool_tokens,
            false);
    }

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
        case S16_ERR_KV_FULL:          return "S16_ERR_KV_FULL";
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

    if (s16::gpu_engine::lookup_engine_gpu_runner(engine)) {
#ifdef S16_DIRECT
        caps |= S16_CAP_GPU_DIRECT;
#else
        caps |= S16_CAP_GPU_CUDA;
#endif
    }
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
    return s16_engine_submit_multimodal(engine, token_ids, num_tokens, nullptr, 0u, opts);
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
    if (engine->fatal_status != S16_OK) return engine->fatal_status;
    const auto seq = engine->ctrl_seq;
    try {
        return s16::engine::scheduler_submit_request(engine, token_ids, num_tokens, images, num_images, opts);
    } catch (const std::exception&) {
        // Local staging has no published state. Once a command starts,
        // the driver cannot know how many ranks have committed it.
        if (engine->ctrl_seq != seq) return engine->fatal_status = S16_ERR_RDMA_FAULT;
        return S16_ERR_INTERNAL;
    }
}

s16_status_t s16_engine_step(
    s16_engine_t* engine,
    s16_step_token_t* out_tokens,
    uint32_t max_out_tokens,
    uint32_t* out_num_tokens)
{
    if (!engine) return S16_ERR_INVALID_ARG;
    std::lock_guard<std::mutex> lk(engine->api_mu);
    if (out_num_tokens) *out_num_tokens = 0u;
    if (engine->fatal_status != S16_OK) return engine->fatal_status;
    const auto st = s16::engine::scheduler_driver_step(engine, out_tokens, max_out_tokens, out_num_tokens);
    // Invalid caller buffers and normal worker shutdown leave the engine usable.
    if (st != S16_OK && st != S16_ERR_INVALID_ARG && st != S16_ERR_NOT_FOUND)
        engine->fatal_status = st;
    return st;
}

s16_status_t s16_engine_idle_tick(s16_engine_t* engine, uint32_t budget_us) {
    if (!engine) return S16_ERR_INVALID_ARG;
    std::lock_guard<std::mutex> lk(engine->api_mu);
    if (engine->fatal_status != S16_OK) return engine->fatal_status;
    engine->fatal_status = s16::engine::scheduler_idle_tick(engine, budget_us);
    return engine->fatal_status;
}

s16_status_t s16_engine_cancel(s16_engine_t* engine, uint64_t request_id) {
    if (!engine) return S16_ERR_INVALID_ARG;
    std::lock_guard<std::mutex> lk(engine->api_mu);
    if (engine->fatal_status != S16_OK) return engine->fatal_status;
    try {
        const auto status = s16::engine::scheduler_cancel_request(engine, request_id);
        if (status == S16_ERR_RDMA_FAULT || status == S16_ERR_INTERNAL) engine->fatal_status = status;
        return status;
    } catch (const std::exception&) {
        return engine->fatal_status = S16_ERR_RDMA_FAULT;
    }
}

s16_status_t s16_engine_metrics(const s16_engine_t* engine, s16_metrics_t* out_metrics) {
    if (!engine || !out_metrics) return S16_ERR_INVALID_ARG;
    std::lock_guard<std::mutex> lk(engine->api_mu);
    *out_metrics = engine->metrics;
    return S16_OK;
}

s16_status_t s16_engine_health(const s16_engine_t* engine, uint64_t* out_sensor_monotonic_ms) {
    if (!engine || !out_sensor_monotonic_ms) return S16_ERR_INVALID_ARG;
    std::lock_guard<std::mutex> lk(engine->api_mu);
    *out_sensor_monotonic_ms = engine->sensor_monotonic_ms;
    if (engine->fatal_status != S16_OK) return engine->fatal_status;
#ifdef S16_DIRECT
    if (s16::gpu_engine::lookup_engine_gpu_runner(engine) && s16::direct::queue_poisoned())
        return S16_ERR_INTERNAL;
#endif
    return engine->thermal_status;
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

    const auto kind = static_cast<s16_probe_kind_t>(inout_probe->probe_kind);
    /* Ensure any queued CoalescedTruncate + Delta-Log Replay KDA Commit has executed
     * (except when querying `token_pos == -2` pre-commit verify-stage in-flight leaf state!) */
    if (!engine->is_worker &&
        !(kind == S16_PROBE_KDA_SSM_STATE && inout_probe->token_pos == -2)) {
        if (!s16::engine::cluster_flush_pending_truncates(engine)) return S16_ERR_RDMA_FAULT;
    }

    std::vector<float> gpu_ssm_buf;
    const float* src = nullptr;
    size_t count = 0u;
    uint32_t nvb = 0u;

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
        auto* gpu         = s16::gpu_engine::lookup_engine_gpu_runner(engine);
        const auto* vt    = s16::gpu_engine::query_gpu_backend_vtable();
        if (gpu && vt && vt->read_kda_ssm_probe) {
            if (!vt->read_kda_ssm_probe(
                    gpu, sl, inout_probe->token_pos, inout_probe->layer_idx, gpu_ssm_buf) ||
                gpu_ssm_buf.empty()) {
                return S16_ERR_NOT_FOUND;
            }
            src   = gpu_ssm_buf.data();
            count = gpu_ssm_buf.size();
        } else {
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
