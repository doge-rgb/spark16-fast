#include "s16_spec_planner.hpp"

#include <algorithm>
#include <chrono>
#include <cstdlib>
#include <cstdio>
#include <cstring>
#include <exception>
#include <thread>

#include "s16_gpu_engine.cuh"
#include "s16_ep2_shuffle.hpp"
#include "s16_runtime_modes.hpp"

namespace s16::engine {

namespace {

inline uint64_t fnv1a64_bytes(const void* data, size_t len, uint64_t seed = 14695981039346656037ULL) noexcept {
    const auto* p = static_cast<const uint8_t*>(data);
    uint64_t h = seed;
    for (size_t i = 0u; i < len; ++i) {
        h ^= static_cast<uint64_t>(p[i]);
        h *= 1099511628211ULL;
    }
    return h;
}

inline void append_bytes(std::vector<uint8_t>& buf, const void* src, size_t n) {
    if (n == 0u) return;
    const size_t old = buf.size();
    buf.resize(old + n);
    std::memcpy(buf.data() + old, src, n);
}

inline bool read_bytes(const uint8_t* buf, size_t cap, size_t& cursor, void* dst, size_t n) noexcept {
    if (cursor > cap || n > cap - cursor) return false;
    if (n > 0u) std::memcpy(dst, buf + cursor, n);
    cursor += n;
    return true;
}

inline uint32_t highest_page_id_in_table(const std::vector<uint32_t>& pt) noexcept {
    uint32_t mx = 0u;
    for (uint32_t pid : pt) {
        if (pid != kInvalidPageId && pid > mx) mx = pid;
    }
    return mx;
}

inline bool sync_gpu_slot_pages_for_range(
    s16_engine_s* eng,
    gpu_engine::GpuRunnerHandle* gpu,
    const gpu_engine::GpuBackendVtable* vt,
    uint32_t slot,
    uint32_t start_pos,
    uint32_t end_pos_inclusive)
{
    if (!eng || !gpu || !vt || slot >= eng->kv_kda.slot_page_tables.size()) return false;
    const uint32_t first_blk = start_pos / kKvPageTokens;
    const uint32_t last_blk  = end_pos_inclusive / kKvPageTokens;
    for (uint32_t blk = first_blk; blk <= last_blk; ++blk) {
        const uint32_t probe_pos = std::min<uint32_t>(end_pos_inclusive, blk * kKvPageTokens + (kKvPageTokens - 1u));
        int32_t cow_src = -1;
        int32_t cow_dst = -1;
        if (!gpu_engine::ensure_slot_pages_for_pos_ex(eng->kv_kda, slot, probe_pos, cow_src, cow_dst)) {
            return false;
        }
        if (cow_src >= 0 && cow_dst >= 0) {
            const auto& pt = eng->kv_kda.slot_page_tables[slot];
            if (!vt->sync_slot_pages_and_cow(
                    gpu, slot, pt.data(), static_cast<uint32_t>(pt.size()),
                    highest_page_id_in_table(pt), cow_src, cow_dst)) {
                return false;
            }
        }
    }
    const auto& pt = eng->kv_kda.slot_page_tables[slot];
    return vt->sync_slot_pages_and_cow(
        gpu, slot, pt.data(), static_cast<uint32_t>(pt.size()),
        highest_page_id_in_table(pt), -1, -1);
}

inline bool apply_truncates_local(s16_engine_s* eng, const PendingTruncateBundle* items, uint32_t count) {
    if (!count) return true;
    if (count > eng->kv_kda.slot_page_tables.size()) return false;
    // Verification has already installed every tree page (including CoW).
    // Queue all reads of rejected pages before the host recycles any page.
    if (auto* gpu = gpu_engine::lookup_engine_gpu_runner(eng)) {
        const auto* vt = gpu_engine::query_gpu_backend_vtable();
        if (!vt || !vt->commit_tree_batch || !vt->commit_tree_batch(gpu, items, count)) return false;
    }
    for (uint32_t i = 0; i < count; ++i) {
        const auto& b = items[i];
        eng->kv_kda.commit_tree_truncation(eng->model_cfg, eng->init_cfg.world_size,
                                           b.item, b.has_tree ? &b.tree : nullptr);
    }
    return true;
}

inline size_t pending_wire_bytes(const s16_engine_s* eng) noexcept {
    size_t bytes = eng->pending_truncates.empty() ? 0u : sizeof(uint32_t);
    for (const auto& b : eng->pending_truncates)
        bytes += sizeof(b.item) + sizeof(uint8_t) + (b.has_tree ? sizeof(b.tree) : 0u);
    return bytes;
}

inline void serialize_pending_truncates(
    const s16_engine_s* eng,
    std::vector<uint8_t>& payload,
    uint16_t& inout_flags)
{
    if (eng->pending_truncates.empty()) return;
    inout_flags |= kStepFlagCoalescedTrunc;
    const uint32_t cnt = static_cast<uint32_t>(eng->pending_truncates.size());
    append_bytes(payload, &cnt, sizeof(cnt));
    for (const auto& b : eng->pending_truncates) {
        append_bytes(payload, &b.item, sizeof(b.item));
        const uint8_t ht = b.has_tree ? 1u : 0u;
        append_bytes(payload, &ht, sizeof(ht));
        if (b.has_tree) {
            append_bytes(payload, &b.tree, sizeof(b.tree));
        }
    }
}

inline bool apply_deserialized_truncates(
    s16_engine_s* eng,
    const uint8_t* payload,
    size_t cap,
    size_t& cursor,
    uint16_t flags)
{
    if ((flags & kStepFlagCoalescedTrunc) == 0u) return true;
    uint32_t cnt = 0u;
    if (!read_bytes(payload, cap, cursor, &cnt, sizeof(cnt))) return false;
    if (cnt > eng->kv_kda.slot_page_tables.size()) return false;
    auto& batch = eng->pending_truncates;
    batch.resize(cnt);
    for (auto& b : batch) {
        uint8_t ht = 0u;
        if (!read_bytes(payload, cap, cursor, &b.item, sizeof(b.item)) ||
            !read_bytes(payload, cap, cursor, &ht, sizeof(ht)) || ht > 1u) return false;
        b.has_tree = ht != 0u;
        if (b.has_tree && !read_bytes(payload, cap, cursor, &b.tree, sizeof(b.tree))) return false;
    }
    const bool ok = apply_truncates_local(eng, batch.data(), cnt);
    batch.clear();
    return ok;
}

// Protocol 4. Each armed row starts with a 2-bit reference and a 14-bit
// exception count. Exceptions are ordered (uint16 word index, uint32 word)
// pairs. The previous row is always the last *armed* row of this same tree.
// Arbitrary high-entropy masks use the original raw representation.
constexpr uint16_t kMaskOnes     = 0x4000u;
constexpr uint16_t kMaskPrevious = 0x8000u;
constexpr uint16_t kMaskRaw      = 0xc000u;
constexpr uint16_t kMaskCount    = 0x3fffu;
constexpr size_t kExceptionBytes = sizeof(uint16_t) + sizeof(uint32_t);

void append_mask_row(std::vector<uint8_t>& out, const uint32_t* row,
                     const uint32_t* previous, uint32_t words) {
    const size_t bytes = size_t(words) * sizeof(uint32_t);
    if (previous && std::memcmp(row, previous, bytes) == 0) {
        append_bytes(out, &kMaskPrevious, sizeof(kMaskPrevious));
        return;
    }
    uint32_t changed = 0, nonzero = 0, nonfull = 0;
    for (uint32_t i = 0; i < words; ++i) {
        nonzero += row[i] != 0u;
        nonfull += row[i] != UINT32_MAX;
        changed += previous && row[i] != previous[i];
    }
    uint16_t base = nonfull < nonzero ? kMaskOnes : 0u;
    uint32_t count = std::min(nonzero, nonfull);
    if (previous && changed < count) {
        base = kMaskPrevious;
        count = changed;
    }
    if (words > UINT16_MAX || count > kMaskCount || count * kExceptionBytes >= bytes) {
        append_bytes(out, &kMaskRaw, sizeof(kMaskRaw));
        append_bytes(out, row, bytes);
        return;
    }
    const uint16_t header = static_cast<uint16_t>(base | count);
    append_bytes(out, &header, sizeof(header));
    if (!count) return;
    const size_t start = out.size();
    out.resize(start + count * kExceptionBytes);
    uint8_t* dst = out.data() + start;
    for (uint16_t i = 0; i < words; ++i) {
        const auto ref = base == kMaskPrevious ? previous[i] : (base == kMaskOnes ? UINT32_MAX : 0u);
        if (row[i] == ref) continue;
        std::memcpy(dst, &i, sizeof(i));
        std::memcpy(dst + sizeof(i), &row[i], sizeof(row[i]));
        dst += kExceptionBytes;
    }
}

bool read_mask_row(const uint8_t* data, size_t cap, size_t& cursor,
                   uint32_t* row, const uint32_t* previous, uint32_t words) {
    uint16_t header = 0;
    if (!read_bytes(data, cap, cursor, &header, sizeof(header))) return false;
    const uint16_t base = header & kMaskRaw;
    const uint16_t count = header & kMaskCount;
    const size_t bytes = size_t(words) * sizeof(uint32_t);
    if (base == kMaskRaw) return !count && read_bytes(data, cap, cursor, row, bytes);
    if (count > words || count * kExceptionBytes > cap - cursor) return false;
    if (base == kMaskPrevious) {
        if (!previous) return false;
        std::memcpy(row, previous, bytes);
    } else {
        std::fill_n(row, words, base == kMaskOnes ? UINT32_MAX : 0u);
    }
    uint16_t last = 0;
    for (uint16_t i = 0; i < count; ++i) {
        uint16_t index = 0;
        if (!read_bytes(data, cap, cursor, &index, sizeof(index)) ||
            index >= words || (i && index <= last) ||
            !read_bytes(data, cap, cursor, &row[index], sizeof(row[index]))) return false;
        last = index;
    }
    return true;
}

} // namespace

bool serialize_gpu_verify_metas(
    const WireTreeCmd* trees,
    const gpu_engine::GpuVerifyTreeSamplingMeta* metas,
    uint32_t num_trees,
    uint32_t vocab_size,
    std::vector<uint8_t>& out,
    size_t budget)
{
    if (!trees || !metas || !num_trees || num_trees > S16_MAX_SLOTS || !vocab_size) return false;
    const uint32_t glob_words = 1u + (vocab_size - 1u) / 32u;
    for (uint32_t t = 0u; t < num_trees; ++t) {
        const auto& tr = trees[t];
        const auto& mt = metas[t];
        if (!tr.num_nodes || tr.num_nodes > kMaxWireTreeNodes || mt.has_grammar > 1u ||
            mt.sparse_gen_counts.size() > vocab_size) return false;
        append_bytes(out, &mt.top_k, sizeof(mt.top_k));
        append_bytes(out, &mt.presence_penalty, sizeof(mt.presence_penalty));
        append_bytes(out, &mt.frequency_penalty, sizeof(mt.frequency_penalty));
        append_bytes(out, &mt.return_logprobs, sizeof(mt.return_logprobs));
        append_bytes(out, &mt.has_grammar, sizeof(mt.has_grammar));

        const uint32_t ncnt = static_cast<uint32_t>(mt.sparse_gen_counts.size());
        append_bytes(out, &ncnt, sizeof(ncnt));
        for (const auto& kv : mt.sparse_gen_counts) {
            append_bytes(out, &kv.first, sizeof(kv.first));
            append_bytes(out, &kv.second, sizeof(kv.second));
        }

        if (out.size() > budget) return false;
        if (!mt.has_grammar) continue;
        if (mt.node_grammar_armed.size() < tr.num_nodes ||
            mt.node_grammar_any_allowed.size() < tr.num_nodes ||
            mt.global_grammar_bits.size() < static_cast<size_t>(tr.num_nodes) * glob_words) return false;
        append_bytes(out, mt.node_grammar_armed.data(), tr.num_nodes);
        append_bytes(out, mt.node_grammar_any_allowed.data(), tr.num_nodes);
        const uint32_t* previous = nullptr;
        for (uint16_t u = 0; u < tr.num_nodes; ++u) {
            if (mt.node_grammar_armed[u] > 1u || mt.node_grammar_any_allowed[u] > 1u) return false;
            if (!mt.node_grammar_armed[u]) continue;
            const auto* row = mt.global_grammar_bits.data() + size_t(u) * glob_words;
            append_mask_row(out, row, previous, glob_words);
            if (out.size() > budget) return false;
            previous = row;
        }
    }
    return out.size() <= budget;
}

bool deserialize_gpu_verify_metas(
    const uint8_t* payload,
    size_t cap,
    size_t& cursor,
    const WireTreeCmd* trees,
    uint32_t num_trees,
    uint32_t vocab_size,
    std::vector<gpu_engine::GpuVerifyTreeSamplingMeta>& out_metas)
{
    if (!payload || !trees || !num_trees || num_trees > S16_MAX_SLOTS || !vocab_size) return false;
    const uint32_t glob_words = 1u + (vocab_size - 1u) / 32u;
    out_metas.assign(num_trees, gpu_engine::GpuVerifyTreeSamplingMeta{});
    for (uint32_t t = 0u; t < num_trees; ++t) {
        const auto& tr = trees[t];
        auto& mt       = out_metas[t];
        uint32_t ncnt  = 0u;
        if (!read_bytes(payload, cap, cursor, &mt.top_k, sizeof(mt.top_k)) ||
            !read_bytes(payload, cap, cursor, &mt.presence_penalty, sizeof(mt.presence_penalty)) ||
            !read_bytes(payload, cap, cursor, &mt.frequency_penalty, sizeof(mt.frequency_penalty)) ||
            !read_bytes(payload, cap, cursor, &mt.return_logprobs, sizeof(mt.return_logprobs)) ||
            !read_bytes(payload, cap, cursor, &mt.has_grammar, sizeof(mt.has_grammar)) ||
            !read_bytes(payload, cap, cursor, &ncnt, sizeof(ncnt))) {
            return false;
        }
        if (!tr.num_nodes || tr.num_nodes > kMaxWireTreeNodes || mt.has_grammar > 1u ||
            ncnt > vocab_size || ncnt > (cap - cursor) / (sizeof(int32_t) + sizeof(uint32_t))) return false;
        mt.sparse_gen_counts.resize(ncnt);
        for (uint32_t i = 0u; i < ncnt; ++i) {
            if (!read_bytes(payload, cap, cursor, &mt.sparse_gen_counts[i].first, sizeof(int32_t)) ||
                !read_bytes(payload, cap, cursor, &mt.sparse_gen_counts[i].second, sizeof(uint32_t))) {
                return false;
            }
        }
        if (mt.has_grammar != 0u) {
            mt.node_grammar_armed.resize(tr.num_nodes, 0u);
            mt.node_grammar_any_allowed.resize(tr.num_nodes, 1u);
            mt.global_grammar_bits.assign(static_cast<size_t>(tr.num_nodes) * glob_words, 0xFFFFFFFFu);
            if (!read_bytes(payload, cap, cursor, mt.node_grammar_armed.data(), tr.num_nodes * sizeof(uint8_t)) ||
                !read_bytes(payload, cap, cursor, mt.node_grammar_any_allowed.data(), tr.num_nodes * sizeof(uint8_t))) {
                return false;
            }
            const uint32_t* previous = nullptr;
            for (uint16_t u = 0; u < tr.num_nodes; ++u) {
                if (mt.node_grammar_armed[u] > 1u || mt.node_grammar_any_allowed[u] > 1u) return false;
                if (!mt.node_grammar_armed[u]) continue;
                auto* row = mt.global_grammar_bits.data() + size_t(u) * glob_words;
                if (!read_mask_row(payload, cap, cursor, row, previous, glob_words)) return false;
                previous = row;
            }
        }
    }
    return cursor == cap;
}

/* ============================================================================
 * 1. Four-Phase Fail-Closed Cluster Startup Handshake
 * ============================================================================ */

s16_status_t cluster_init_and_handshake(s16_engine_s* eng, std::string* out_err, uint16_t weight_flags) {
    if (!eng) return S16_ERR_INVALID_ARG;

    const uint32_t W = eng->init_cfg.world_size;
    const uint32_t R = eng->init_cfg.rank;

    eng->topo = S16ClusterTopology::default_spark16();
    if (eng->init_cfg.cluster_conf_path && eng->init_cfg.cluster_conf_path[0] != '\0') {
        FILE* fp = std::fopen(eng->init_cfg.cluster_conf_path, "rb");
        if (!fp) {
            if (out_err) *out_err = "failed to open cluster_conf_path";
            return S16_ERR_IO;
        }
        std::fseek(fp, 0, SEEK_END);
        const long fsz = std::ftell(fp);
        std::fseek(fp, 0, SEEK_SET);
        std::string txt(static_cast<size_t>(std::max<long>(0, fsz)), '\0');
        if (fsz > 0 && std::fread(txt.data(), 1u, txt.size(), fp) != txt.size()) {
            std::fclose(fp);
            return S16_ERR_IO;
        }
        std::fclose(fp);
        if (!S16ClusterTopology::parse_cluster_conf(txt, eng->topo, out_err)) {
            return S16_ERR_INVALID_ARG;
        }
    } else {
        eng->topo.world_size = W;
    }

    /* Allocate 4096B/2MiB-aligned coherent Direct-MR ring + control slab */
    const size_t max_coll_bytes =
        std::max<size_t>(262144u, static_cast<size_t>(eng->model_cfg.vocab_size) * sizeof(float) * 8u);
    auto* gpu = gpu_engine::lookup_engine_gpu_runner(eng);
    // Even a failed load participates in registration and the fatal vote.
    const bool gpu_rank = gpu || ((weight_flags & kStartupFlagPackFailed) &&
                                  !(eng->init_cfg.init_flags & S16_INIT_FLAG_CPU_BACKEND));
    const size_t reduce_bytes = gpu_rank && W == 16u && eng->model_cfg.hidden_size >= 4096u
        ? static_cast<size_t>((std::clamp(eng->init_cfg.prefill_chunk_tokens, 256u, 8192u) + 15u) & ~15u) *
          eng->model_cfg.hidden_size * sizeof(bf16_t) : 0u;
    eng->slab_layout = DirectSlabLayout::compute(W, max_coll_bytes, reduce_bytes);
    const auto* vt = gpu_engine::query_gpu_backend_vtable();
    if (gpu_rank && vt && vt->alloc_coherent_direct_mr_slab) {
        int dev_ord = 0;
        if (const char* dev_env = std::getenv("S16_CUDA_DEVICE")) {
            dev_ord = std::max(0, std::atoi(dev_env));
        }
        void* mr_hdl = nullptr;
        eng->coherent_slab = vt->alloc_coherent_direct_mr_slab(
            eng->slab_layout, W, R, dev_ord, &mr_hdl);
        if (!eng->coherent_slab || !mr_hdl) {
            return S16_ERR_OOM_UMA_FLOOR;
        }
        gpu_engine::bind_engine_gpu_runner(eng, gpu, mr_hdl);
    } else {
        if (::posix_memalign(&eng->coherent_slab, 4096u, eng->slab_layout.total_slab_bytes) != 0 ||
            !eng->coherent_slab) {
            return S16_ERR_OOM_UMA_FLOOR;
        }
        std::memset(eng->coherent_slab, 0, eng->slab_layout.total_slab_bytes);
    }

    auto* ring_ctrl = static_cast<GpuDirectRingControl*>(eng->coherent_slab);
    ring_ctrl->magic              = GpuDirectRingControl::kMagic;
    ring_ctrl->world_size         = W;
    ring_ctrl->my_rank            = R;
    ring_ctrl->slot_tx_bytes      = eng->slab_layout.tx_per_slot_bytes;
    ring_ctrl->slot_rx_peer_bytes = eng->slab_layout.rx_per_peer_bytes;
    ring_ctrl->fault.status       = static_cast<uint32_t>(RingFaultStatus::kOk);
    ring_ctrl->fault.timeout_ns   = kDefaultRingTimeoutNs;

    /* Construct S16Fabric when W > 1 (or when external_fabric_hub is explicitly injected) */
    if (W > 1u || eng->init_cfg.external_fabric_hub != nullptr) {
        if (eng->init_cfg.external_fabric_hub != nullptr) {
            auto* hub_sp = static_cast<std::shared_ptr<SimulatedK2K8Hub>*>(
                eng->init_cfg.external_fabric_hub);
            eng->fabric = create_simulated_k2k8_fabric(*hub_sp);
        } else if ((eng->init_cfg.init_flags & S16_INIT_FLAG_SIM_FABRIC) != 0u) {
            if (!eng->owned_sim_hub) {
                eng->owned_sim_hub = create_simulated_k2k8_hub(W);
            }
            eng->fabric = create_simulated_k2k8_fabric(eng->owned_sim_hub);
        } else {
            eng->fabric = create_ibverbs_k2k8_fabric();
        }

        if (!eng->fabric) {
            if (out_err) *out_err = "failed to instantiate S16Fabric transport";
            return S16_ERR_RDMA_FAULT;
        }
        if (!eng->fabric->init(eng->topo, R, eng->coherent_slab, eng->slab_layout, {}, out_err)) {
            return S16_ERR_RDMA_FAULT;
        }
    }

    /* Build 64-byte StartupAgreement */
    StartupAgreement sa{};
    sa.protocol_rev    = kStartupProtocolRev;
    sa.abi_version     = S16_ABI_VERSION;
    sa.world_size      = static_cast<uint8_t>(W);
    sa.ep_size         = static_cast<uint8_t>(eng->init_cfg.ep_size);
    sa.moe_tp_size     = static_cast<uint8_t>(eng->init_cfg.moe_tp_size);
    sa.active_ibv_mtu  = static_cast<uint8_t>(eng->topo.path_mtu);
    sa.gid_index       = eng->topo.gid_index;

    uint16_t sflags = weight_flags | kStartupFlagStrictNope | kStartupFlagDeltaLogKda | kStartupFlagRadixKdaSnap;
    if (eng->record_probes) sflags |= kStartupFlagParityProbes;
    if (W == 16u && !(eng->init_cfg.init_flags & S16_INIT_FLAG_REPLICATE_MLA)) {
        sflags |= kStartupFlagOwnerCache8;
    }
    if ((eng->init_cfg.init_flags & S16_INIT_FLAG_DSPARK) != 0u) sflags |= (kStartupFlagDsparkEnabled | kStartupFlagTreeSpec);
    if ((eng->init_cfg.init_flags & S16_INIT_FLAG_VISION) != 0u) sflags |= kStartupFlagVisionEnabled;
    if ((eng->init_cfg.init_flags & S16_INIT_FLAG_DENSE_MXFP8) != 0u) sflags |= kStartupFlagMxfp8Dense;
    if ((eng->init_cfg.init_flags & S16_INIT_FLAG_VRM_PACE) != 0u) sflags |= kStartupFlagVrmPacing;

    // Reject malformed overrides collectively, even if every rank passed
    // the same invalid value. Freeze precision before overwriting BF16.
    const auto modes = RuntimeModes::from_env();
    bool valid_modes = modes.valid;
    if (W == 16u && (eng->fabric->rs16_registered_shard_elems() != modes.rs16_registered_shard_elems ||
                     eng->fabric->rs16_switch_wave() != modes.rs16_switch_wave)) valid_modes = false;
    const auto binary = [&](const char* name, bool fallback) {
        const char* value = std::getenv(name);
        if (!value) return fallback;
        if (!std::strcmp(value, "0")) return false;
        if (!std::strcmp(value, "1")) return true;
        valid_modes = false;
        return false;
    };
    const bool tp16 = gpu && binary("S16_MOE_EP1_TP16", false);
    if (gpu && !binary("S16_LMHEAD_BF16", true) && (sflags & kStartupFlagMxfp8Dense) &&
        !eng->record_probes) sflags |= kStartupFlagMxfp8Head;

    // Authenticate the source pack layout and freeze the bind-time
    // conversion separately. An explicit EP16 request takes precedence.
    if (gpu && eng->fabric && W == 16u && !(eng->init_cfg.init_flags & S16_INIT_FLAG_REQUIRE_EP16) &&
        eng->init_cfg.ep_size == 8u && eng->init_cfg.moe_tp_size == 2u &&
        eng->model_cfg.num_experts == 896u && eng->model_cfg.moe_intermediate_size == 3072u &&
        eng->model_cfg.routed_expert_hidden_size == ep2::kLatent && modes.moe_ep2_tp8) {
        sflags |= kStartupFlagMoeEp2Tp8;
        if (tp16) sflags |= kStartupFlagMoeEp1Tp16;
    }

    sa.flags               = sflags;
    sa.max_slots           = static_cast<uint16_t>(eng->init_cfg.max_slots);
    sa.max_graph_m         = 256u;
    sa.max_tree_nodes      = static_cast<uint16_t>(eng->init_cfg.max_tree_nodes);
    sa.max_model_len       = eng->init_cfg.max_model_len;
    sa.kv_pool_tokens      = eng->init_cfg.kv_pool_tokens;
    sa.min_avail_ram_bytes = gpu_engine::query_host_mem_available_bytes_c();
    sa.pack_digest         = eng->weights.pack_digest;
    sa.model_cfg_digest    = fnv1a64_bytes(&eng->model_cfg, sizeof(S16ModelConfig));
    sa.runtime_env_digest  = static_cast<uint64_t>(sflags) * 0x9E3779B97F4A7C15ULL;
    sa.runtime_env_digest = fnv1a64_bytes(&modes, sizeof(modes), sa.runtime_env_digest);
    sa.runtime_env_digest = fnv1a64_bytes(&valid_modes, sizeof(valid_modes), sa.runtime_env_digest);
    const uint64_t allocation_floor = eng->init_cfg.uma_free_floor_bytes;
    sa.runtime_env_digest = fnv1a64_bytes(&allocation_floor, sizeof(allocation_floor), sa.runtime_env_digest);
    // Every worker validates this bound before entering a prefill collective.
    const auto chunk = eng->init_cfg.prefill_chunk_tokens;
    sa.runtime_env_digest = fnv1a64_bytes(&chunk, sizeof(chunk), sa.runtime_env_digest);
    const uint32_t require_ep16 = eng->init_cfg.init_flags & S16_INIT_FLAG_REQUIRE_EP16;
    sa.runtime_env_digest = fnv1a64_bytes(&require_ep16, sizeof(require_ep16), sa.runtime_env_digest);
    const auto layout_digest = eng->slab_layout.checksum_fnv1a32();
    sa.runtime_env_digest = fnv1a64_bytes(&layout_digest, sizeof(layout_digest), sa.runtime_env_digest);
    if (W == 16u) {
        // Hash the exact, frozen threshold used by the fabric. A mismatch
        // would otherwise select different wire sequences on different ranks.
        const uint64_t two_hop = eng->fabric->ar16_two_hop_max_bytes();
        sa.runtime_env_digest = fnv1a64_bytes(&two_hop, sizeof(two_hop), sa.runtime_env_digest);
    }
    if (sflags & kStartupFlagVrmPacing) {
        const float hold_c = ThermalPaceState::hold_threshold(eng->init_cfg.vrm_pace_hold_c);
        sa.runtime_env_digest = fnv1a64_bytes(&hold_c, sizeof(hold_c), sa.runtime_env_digest);
    }
    sa.topo_digest         = eng->topo.fnv1a64_digest();
    eng->startup_agree     = sa;

    if (eng->fabric && W > 1u) {
        StartupAgreement peers[S16_DEFAULT_WORLD_SIZE]{};
        if (!eng->fabric->exchange_startup_agreements(sa, peers, out_err)) {
            return S16_ERR_STARTUP_DISAGREE;
        }
        for (uint32_t p = 0u; p < W; ++p) {
            if (!verify_startup_agreement(peers[0], peers[p], p, out_err)) {
                return S16_ERR_STARTUP_DISAGREE;
            }
        }
        const uint64_t worst_ram = agree_cluster_min_avail_ram(peers, W);
        eng->startup_agree.min_avail_ram_bytes = worst_ram;
        if (gpu && !worst_ram) return S16_ERR_IO; // No valid admission reading.
        if (worst_ram < eng->init_cfg.uma_free_floor_bytes || (gpu && worst_ram == eng->init_cfg.uma_free_floor_bytes)) {
            return S16_ERR_OOM_UMA_FLOOR;
        }
    }

    if (!valid_modes) {
        if (out_err) *out_err = "Invalid distributed runtime option (including S16_MOE_EP1_TP16 or S16_LMHEAD_BF16)";
        return S16_ERR_INVALID_ARG;
    }
    eng->startup_digest = fnv1a64_bytes(&eng->startup_agree, sizeof(StartupAgreement));
    gpu_engine::refresh_cluster_thermal_state(eng, eng->fabric != nullptr && W > 1u);
    return eng->thermal_status;
}

void cluster_shutdown(s16_engine_s* eng) noexcept {
    if (!eng) return;

    /* If Rank 0 owns embedded simulated worker threads, broadcast CMD_SHUTDOWN and join them cleanly */
    if (!eng->is_worker && eng->fabric && eng->init_cfg.world_size > 1u && !eng->shutdown_done.load()) {
        StepCmdHeader hdr{};
        hdr.magic         = kStepCmdMagic;
        hdr.opcode        = static_cast<uint16_t>(StepOpcode::CMD_SHUTDOWN);
        hdr.flags         = 0u;
        hdr.count         = 0u;
        hdr.payload_bytes = 0u;
        hdr.step_seq      = eng->ctrl_seq++;
        (void)eng->fabric->bcast_ctrl_cmd(hdr, nullptr, 0u, nullptr);
        for (s16_engine_s* w : eng->owned_workers) {
            if (w) w->shutdown_done.store(true);
        }
        if (eng->owned_worker_threads.empty()) {
            /* Allow async NIC DMA threads to deliver CMD_SHUTDOWN before Rank 0 unregisters QPs */
            std::this_thread::sleep_for(std::chrono::milliseconds(25));
        }
    }
    eng->shutdown_done.store(true);

    for (auto& th : eng->owned_worker_threads) {
        if (th.joinable()) th.join();
    }
    eng->owned_worker_threads.clear();

    const auto* vt = gpu_engine::query_gpu_backend_vtable();

    auto teardown_rank_resources = [&](s16_engine_s* inst) noexcept {
        if (!inst) return;
        auto* gpu    = gpu_engine::lookup_engine_gpu_runner(inst);
        void* mr_hdl = gpu_engine::lookup_engine_direct_mr_handle(inst);
        gpu_engine::unbind_engine_gpu_runner(inst);

        if (gpu && vt && vt->destroy_runner) {
            vt->destroy_runner(gpu);
        }
        if (inst->fabric) {
            inst->fabric->shutdown();
            inst->fabric.reset();
        }
        if (mr_hdl && vt && vt->free_coherent_direct_mr_slab) {
            vt->free_coherent_direct_mr_slab(mr_hdl);
            inst->coherent_slab = nullptr;
        } else if (inst->coherent_slab) {
            std::free(inst->coherent_slab);
            inst->coherent_slab = nullptr;
        }
    };

    for (s16_engine_s* w : eng->owned_workers) {
        if (w) {
            teardown_rank_resources(w);
            delete w;
        }
    }
    eng->owned_workers.clear();

    teardown_rank_resources(eng);
}

/* ============================================================================
 * 2. Rank-0 Lockstep Broadcast Commands & Worker Poll Dispatcher
 * ============================================================================ */

// The transport limit excludes the per-frame envelope and flag tail. Account
// for the exact serialized paths before reading pixels or touching any slot.
bool cluster_submit_fits(const s16_engine_s* eng, uint32_t num_tokens,
                         const s16_image_ref_t* imgs, uint32_t num_imgs) {
    const size_t pending = pending_wire_bytes(eng);
    if (pending > kMaxCtrlPayloadBytes) return false;
    size_t left = kMaxCtrlPayloadBytes - pending;
    if (!num_imgs) {
        // Radix resume carries slot, salt, length and the full prompt.
        return sizeof(uint32_t) * 2u + sizeof(uint64_t) + sizeof(int32_t) * size_t(num_tokens) <= left;
    }
    if (!imgs || left < 2u * sizeof(uint32_t)) return false;
    left -= 2u * sizeof(uint32_t);
    if (num_imgs > left / sizeof(*imgs)) return false;
    left -= num_imgs * sizeof(*imgs);
    for (uint32_t i = 0; i < num_imgs; ++i) {
        if (!imgs[i].pixels_or_bytes || !imgs[i].byte_len || imgs[i].byte_len > left) return false;
        left -= imgs[i].byte_len;
    }
    return true;
}

static bool send_ctrl_with_truncates(
    s16_engine_s* eng,
    StepOpcode op,
    uint16_t extra_flags,
    uint32_t count,
    const std::vector<uint8_t>& body)
{
    uint16_t flags = extra_flags;
    std::vector<uint8_t> full_payload;
    serialize_pending_truncates(eng, full_payload, flags);
    if (full_payload.size() > kMaxCtrlPayloadBytes ||
        body.size() > kMaxCtrlPayloadBytes - full_payload.size()) return false;
    append_bytes(full_payload, body.data(), body.size());

    // Reserve the sequence only after validating and staging every byte.
    // From here a commit or transport error can leave peers out of sync.
    if (eng->init_cfg.world_size > 1u && !eng->fabric) {
        eng->fatal_status = S16_ERR_RDMA_FAULT;
        return false;
    }
    const uint64_t seq = eng->ctrl_seq++;
    auto& pending = eng->pending_truncates;
    if (!pending.empty()) {
        if (!apply_truncates_local(eng, pending.data(), static_cast<uint32_t>(pending.size()))) {
            eng->fatal_status = S16_ERR_RDMA_FAULT;
            return false;
        }
        pending.clear();
    }

    if (eng->init_cfg.world_size <= 1u) return true;
    StepCmdHeader hdr{};
    hdr.magic         = kStepCmdMagic;
    hdr.opcode        = static_cast<uint16_t>(op);
    hdr.flags         = flags;
    hdr.count         = count;
    hdr.payload_bytes = static_cast<uint32_t>(full_payload.size());
    hdr.step_seq      = seq;
    if (eng->fabric->bcast_ctrl_cmd(hdr, full_payload.data(), full_payload.size(), nullptr)) return true;
    eng->fatal_status = S16_ERR_RDMA_FAULT;
    return false;
}

bool cluster_flush_pending_truncates(s16_engine_s* eng) {
    if (eng->pending_truncates.empty()) return true;
    std::vector<uint8_t> empty;
    return send_ctrl_with_truncates(eng, StepOpcode::CMD_TRUNCATE_SLOT, 0u, 0u, empty);
}

s16_status_t cluster_wait_thermal_ready(s16_engine_s* eng) {
    if (!eng || eng->is_worker) return S16_ERR_INVALID_ARG;
    if (eng->thermal_status != S16_OK) return eng->thermal_status;
    if (!(eng->init_cfg.init_flags & S16_INIT_FLAG_VRM_PACE)) return S16_OK;

    // Decide admission before broadcasting a forward or draft. Once such a
    // command has been sent, a coordinator-only wait would strand the workers.
    const bool prefill = std::any_of(eng->slots.begin(), eng->slots.end(), [](const auto& slot) {
        return slot.lifecycle == SlotLifecycle::kPrefilling;
    });
    const bool due = prefill || eng->decode_steps_since_thermal >= ThermalPaceState::kDecodeInterval;
    if (!due && !eng->thermal_state.in_cooldown_hold) return S16_OK;

    using Clock = std::chrono::steady_clock;
    const auto deadline = Clock::now() + std::chrono::seconds(ThermalPaceState::kCooldownTimeoutSeconds);
    do {
        if (eng->thermal_state.in_cooldown_hold) {
            if (eng->thermal_state.throttle_level == static_cast<uint8_t>(ThermalThrottleLevel::kEmergencyAbort) ||
                Clock::now() >= deadline) {
                return S16_ERR_THERMAL_TRIP;
            }
            std::this_thread::sleep_for(std::chrono::microseconds(ThermalPaceState::kCooldownPollUs));
        }
        if (eng->shutdown_done.load()) return S16_ERR_NOT_FOUND;
        if (!send_ctrl_with_truncates(eng, StepOpcode::CMD_THERMAL_PACE_SYNC, 0u, 0u, {})) {
            return S16_ERR_RDMA_FAULT;
        }
        gpu_engine::refresh_cluster_thermal_state(eng, true);
        if (eng->thermal_status != S16_OK) return eng->thermal_status;
    } while (eng->thermal_state.in_cooldown_hold);

    // A long prefill can heat the board before the first decode batch.
    eng->decode_steps_since_thermal = prefill ? ThermalPaceState::kDecodeInterval : 0u;
    return S16_OK;
}

// A negative vote is recoverable for submission. Workers wait for the
// coordinator's reset. Transport failure has no such recovery protocol.
static s16_status_t agree_slot_status(s16_engine_s* eng, bool ok) {
    if (eng->init_cfg.world_size == 1u) return ok ? S16_OK : S16_ERR_INTERNAL;
    const uint32_t local = ok;
    uint32_t votes[S16_DEFAULT_WORLD_SIZE]{};
    if (!eng->fabric || !eng->fabric->pair_ag16(eng->rdma_seq++, &local, sizeof(local), votes))
        return S16_ERR_RDMA_FAULT;
    for (uint32_t i = 0; i < eng->init_cfg.world_size; ++i)
        if (!votes[i]) return S16_ERR_INTERNAL;
    return S16_OK;
}

static bool reset_local_slot(s16_engine_s* eng, uint32_t slot) {
    if (auto* gpu = gpu_engine::lookup_engine_gpu_runner(eng)) {
        const auto* vt = gpu_engine::query_gpu_backend_vtable();
        if (agree_slot_status(eng, vt && vt->reset_slot && vt->reset_slot(gpu, slot)) != S16_OK)
            return false;
    }
    eng->kv_kda.reset_slot(slot);
    return true;
}

bool cluster_bcast_reset_slot(s16_engine_s* eng, uint32_t slot) {
    std::vector<uint8_t> body;
    append_bytes(body, &slot, sizeof(slot));
    if (!send_ctrl_with_truncates(eng, StepOpcode::CMD_RESET_SLOT, 0u, 1u, body)) return false;
    return reset_local_slot(eng, slot);
}

static uint32_t capture_slot_kda_snapshot_any_backend(s16_engine_s* eng, uint32_t slot) {
    auto* gpu      = gpu_engine::lookup_engine_gpu_runner(eng);
    const auto* vt = gpu_engine::query_gpu_backend_vtable();
    if (gpu && vt && vt->capture_kda_snapshot) {
        uint32_t sid = eng->kv_kda.kda_snap_pool.alloc_snapshot();
        while (sid == kInvalidKdaSnapshotId) {
            if (!eng->kv_kda.radix_cache.evict_lru_leaves(1u)) return kInvalidKdaSnapshotId;
            sid = eng->kv_kda.kda_snap_pool.alloc_snapshot();
        }
        if (!vt->capture_kda_snapshot(gpu, eng->rdma_seq, slot, sid)) {
            eng->kv_kda.kda_snap_pool.release(sid);
            return kInvalidKdaSnapshotId;
        }
        return sid;
    }
    return eng->kv_kda.capture_kda_snapshot(slot, false);
}

static bool park_committed_prefix(s16_engine_s* eng, uint32_t slot, uint64_t salt,
                                  const int32_t* tokens, uint32_t num_tokens) {
    if (slot >= eng->slots.size() || !num_tokens || !tokens ||
        num_tokens > eng->kv_kda.slot_page_tables[slot].size() * kKvPageTokens ||
        num_tokens != eng->kv_kda.slot_seq_lens[slot]) return false;
    const uint32_t sid = capture_slot_kda_snapshot_any_backend(eng, slot);
    if (sid == kInvalidKdaSnapshotId) return false;
    const bool ok = eng->kv_kda.radix_cache.insert_exact_checkpoint(
        salt, tokens, num_tokens, eng->kv_kda.slot_page_tables[slot].data(), sid);
    eng->kv_kda.kda_snap_pool.release(sid);
    return ok;
}

static bool restore_slot_radix_hit_any_backend(
    s16_engine_s* eng,
    uint32_t slot,
    const std::vector<uint32_t>& page_ids,
    uint32_t matched_tokens,
    uint32_t kda_snapshot_id)
{
    // Resume is only issued for a freshly admitted slot. Do not clear a
    // second time just before restoring all recurrent state from a hit.
    if (slot >= eng->slots.size() || !matched_tokens ||
        page_ids.size() != (matched_tokens - 1u) / kKvPageTokens + 1u ||
        eng->kv_kda.slot_seq_lens[slot] || !eng->kv_kda.slot_page_tables[slot].empty())
        return false;
    eng->kv_kda.slot_page_tables[slot].reserve(page_ids.size());
    for (uint32_t pid : page_ids) {
        if (!eng->kv_kda.kv_vmm.retain_cow(pid)) {
            eng->kv_kda.reset_slot(slot);
            return false;
        }
        eng->kv_kda.slot_page_tables[slot].push_back(pid);
    }
    auto* gpu      = gpu_engine::lookup_engine_gpu_runner(eng);
    const auto* vt = gpu_engine::query_gpu_backend_vtable();
    // Restore before allocating: under memory pressure a tail clone can
    // evict this very checkpoint. GPU restore and subsequent reuse of its
    // storage are ordered on the compute stream. All pages are now pinned.
    bool ok = gpu ? vt && vt->restore_kda_snapshot && vt->restore_kda_snapshot(gpu, slot, kda_snapshot_id)
                  : eng->kv_kda.restore_kda_snapshot(slot, kda_snapshot_id);
    int32_t src = -1, dst = -1;
    if (ok && matched_tokens % kKvPageTokens)
        ok = gpu_engine::ensure_slot_pages_for_pos_ex(eng->kv_kda, slot, matched_tokens, src, dst);
    if (ok && gpu) {
        const auto& pt = eng->kv_kda.slot_page_tables[slot];
        ok = vt->sync_slot_pages_and_cow && vt->update_slot_seq_len &&
             vt->sync_slot_pages_and_cow(gpu, slot, pt.data(), static_cast<uint32_t>(pt.size()),
                                         highest_page_id_in_table(pt), src, dst) &&
             vt->update_slot_seq_len(gpu, slot, matched_tokens);
    }
    if (ok) eng->kv_kda.slot_seq_lens[slot] = matched_tokens;
    else eng->kv_kda.reset_slot(slot);
    return ok;
}

bool cluster_bcast_park_radix(
    s16_engine_s* eng,
    uint32_t slot,
    uint64_t salt,
    const int32_t* toks,
    uint32_t num_tokens)
{
    if (!num_tokens || !toks || num_tokens > eng->init_cfg.max_model_len) return false;
    std::vector<uint8_t> body;
    append_bytes(body, &slot, sizeof(slot));
    append_bytes(body, &salt, sizeof(salt));
    append_bytes(body, &num_tokens, sizeof(num_tokens));
    append_bytes(body, toks, static_cast<size_t>(num_tokens) * sizeof(int32_t));
    if (!send_ctrl_with_truncates(eng, StepOpcode::CMD_PARK_SLOT_RADIX, 0u, num_tokens, body)) {
        return false;
    }

    return park_committed_prefix(eng, slot, salt, toks, num_tokens);
}

bool cluster_bcast_resume_radix(
    s16_engine_s* eng,
    uint32_t slot,
    uint64_t salt,
    const int32_t* toks,
    uint32_t prompt_len,
    uint32_t& out_matched_tokens)
{
    out_matched_tokens = 0u;
    if (prompt_len <= 1u) return true;

    const auto local_hit = eng->kv_kda.radix_cache.match_longest_valid_prefix(salt, toks, prompt_len);
    if (local_hit.matched_tokens == 0u || local_hit.kda_snapshot_id == kInvalidKdaSnapshotId) {
        return true;
    }

    std::vector<uint8_t> body;
    append_bytes(body, &slot, sizeof(slot));
    append_bytes(body, &salt, sizeof(salt));
    append_bytes(body, &prompt_len, sizeof(prompt_len));
    append_bytes(body, toks, static_cast<size_t>(prompt_len) * sizeof(int32_t));
    if (!send_ctrl_with_truncates(eng, StepOpcode::CMD_RESUME_SLOT_RADIX, 0u, prompt_len, body)) {
        return false;
    }

    const bool restored = restore_slot_radix_hit_any_backend(
        eng, slot, local_hit.mla_page_ids, local_hit.matched_tokens, local_hit.kda_snapshot_id);
    const auto status = agree_slot_status(eng, restored);
    if (status == S16_ERR_RDMA_FAULT) eng->fatal_status = status;
    if (status != S16_OK) return false;
    out_matched_tokens = local_hit.matched_tokens;
    return true;
}

static s16_status_t encode_and_vote(s16_engine_s* eng, uint32_t slot,
                                     const s16_image_ref_t* imgs, uint32_t num_imgs) {
    auto* gpu = gpu_engine::lookup_engine_gpu_runner(eng);
    const auto* vt = gpu_engine::query_gpu_backend_vtable();
    bool ok = false;
    try {
        ok = gpu ? vt && vt->encode_vision_into_slot && vt->encode_vision_into_slot(gpu, slot, imgs, num_imgs)
                 : encode_multimodal_images_into_slot(eng->model_cfg, eng->weights, eng->kv_kda, slot, imgs, num_imgs);
    } catch (const std::exception&) {
        ok = false;
    }
    return agree_slot_status(eng, ok);
}

s16_status_t cluster_bcast_vision_encode(
    s16_engine_s* eng,
    uint32_t slot,
    const s16_image_ref_t* imgs,
    uint32_t num_imgs)
{
    if (!num_imgs || !cluster_submit_fits(eng, 0u, imgs, num_imgs)) return S16_ERR_INVALID_ARG;
    std::vector<uint8_t> body;
    append_bytes(body, &slot, sizeof(slot));
    append_bytes(body, &num_imgs, sizeof(num_imgs));
    for (uint32_t i = 0u; i < num_imgs; ++i) {
        s16_image_ref_t meta = imgs[i];
        meta.pixels_or_bytes = nullptr;
        append_bytes(body, &meta, sizeof(meta));
        if (imgs[i].pixels_or_bytes && imgs[i].byte_len > 0u) {
            append_bytes(body, imgs[i].pixels_or_bytes, imgs[i].byte_len);
        }
    }
    if (!send_ctrl_with_truncates(eng, StepOpcode::CMD_VISION_ENCODE, 0u, num_imgs, body)) {
        return S16_ERR_RDMA_FAULT;
    }
    return encode_and_vote(eng, slot, imgs, num_imgs);
}

namespace {

// All ranks decode exactly the same prefill command. Keep one copy of the
// current prompt on each worker, so even a 32K checkpoint needs no second
// control transfer. Only an existing Radix hit can supply a nonzero start.
constexpr uint16_t kPrefillSample = 1u << 7;
constexpr uint16_t kPrefillProbes = 1u << 8;

bool execute_prefill_batch(s16_engine_s* eng, uint16_t flags, uint32_t n,
                           const uint8_t* data, size_t bytes) {
    if (!n || n > eng->slots.size()) return false;
    auto* gpu = gpu_engine::lookup_engine_gpu_runner(eng);
    const auto* vt = gpu_engine::query_gpu_backend_vtable();
    auto& result = eng->last_fwd;
    const bool sp16 = flags & kStepFlagSp16Ep16;
    const bool sample = flags & kPrefillSample;
    const bool probes = flags & kPrefillProbes;
    const bool sharded = flags & gpu_engine::kStepFlagGpuShardedVerify;
    if (probes != eng->record_probes || (gpu && (!vt || !vt->execute_forward)) ||
        (sharded && (!sample || probes || !gpu || !vt->verify_trees_sharded_gpu))) return false;

    size_t cursor = 0u;
    std::vector<WirePrefillSlice> slices(n);
    std::vector<WireRowMeta> rows;
    std::array<bool, S16_MAX_SLOTS> seen{};
    result.prefill_sample = sample;
    result.prefill_spans.assign(n, PrefillSpan{});
    for (uint32_t i = 0; i < n; ++i) {
        auto& s = slices[i];
        if (!read_bytes(data, bytes, cursor, &s, sizeof(s)) || s.slot >= eng->slots.size() ||
            seen[s.slot] || !s.count || s.start_pos != eng->kv_kda.slot_seq_lens[s.slot] ||
            s.start_pos >= eng->init_cfg.max_model_len ||
            s.count > eng->init_cfg.max_model_len - s.start_pos ||
            rows.size() + s.count > eng->init_cfg.prefill_chunk_tokens ||
            s.count > (bytes - cursor) / sizeof(int32_t)) return false;
        seen[s.slot] = true;
        auto& span = result.prefill_spans[i];
        span.slot = s.slot;
        span.first = static_cast<uint32_t>(rows.size());
        span.count = s.count;
        auto& prefix = eng->slots[s.slot].tokens;
        if (eng->is_worker) {
            if (prefix.size() != s.start_pos) return false;
            prefix.resize(s.start_pos + s.count);
            if (!read_bytes(data, bytes, cursor, prefix.data() + s.start_pos,
                            s.count * sizeof(int32_t))) return false;
        } else {
            if (prefix.size() < s.start_pos + s.count) return false;
            cursor += s.count * sizeof(int32_t);
        }
        for (uint32_t j = 0; j < s.count; ++j) {
            const uint32_t pos = s.start_pos + j;
            // Global parents let the packed conv kernel read each slot's
            // own history on the first three tokens of a slice.
            rows.push_back({static_cast<int32_t>(s.slot), static_cast<int32_t>(pos), prefix[pos],
                            j ? static_cast<int32_t>(rows.size() - 1u) : -1});
        }
        if (gpu && !sync_gpu_slot_pages_for_range(eng, gpu, vt, s.slot, s.start_pos,
                                                   s.start_pos + s.count - 1u)) return false;
    }
    if (cursor != bytes) return false;
    eng->last_active_slot = static_cast<int32_t>(slices.front().slot);

    // Keep reservations private until the whole forward (including the
    // DSpark ring update) has succeeded. Never publish a partially filled ID.
    struct Reservations {
        KdaSnapshotPool& pool;
        std::vector<uint32_t> ids{};
        ~Reservations() { for (const auto id : ids) pool.release(id); }
    } reserved{eng->kv_kda.kda_snap_pool};
    for (uint32_t i = 0; i < n; ++i) {
        auto& span = result.prefill_spans[i];
        const auto& s = slices[i];
        for (uint32_t j = 0; j < 3u && s.snap_rows[j]; ++j) {
            const uint32_t r = s.snap_rows[j];
            if (r > s.count || (j && r <= s.snap_rows[j - 1u])) return false;
            auto id = reserved.pool.alloc_snapshot();
            while (id == kInvalidKdaSnapshotId && eng->kv_kda.radix_cache.evict_lru_leaves(1u))
                id = reserved.pool.alloc_snapshot();
            if (id == kInvalidKdaSnapshotId) break;
            reserved.ids.push_back(id);
            span.snap_ids[j] = id;
            span.snap_rows[j] = r;
            if (!gpu) {
                auto& dst = eng->kv_kda.saved_kda_snapshots[id];
                dst.compressed_bf16 = false;
                dst.ssm_f32.resize(eng->kv_kda.slot_kda_ssm[s.slot].size());
                dst.conv_bf16.resize(eng->kv_kda.slot_kda_conv[s.slot].size());
            }
        }
    }

    const uint32_t count = static_cast<uint32_t>(rows.size());
    if (gpu) {
        if (!vt->execute_forward(gpu, eng->rdma_seq, rows.data(), count,
                                 sp16, sample && !sharded, probes, true, result)) return false;
    } else if (!execute_distributed_forward(
            eng->model_cfg, eng->topo, eng->weights, eng->kv_kda,
            eng->fabric.get(), eng->rdma_seq,
            rows.data(), count, sp16, sample, probes, result, true)) return false;

    if (sharded) {
        std::vector<WireTreeCmd> trees(n);
        std::vector<gpu_engine::GpuVerifyTreeSamplingMeta> metas(n);
        std::vector<gpu_engine::GpuVerifiedTreeResult> winners(n);
        for (uint32_t i = 0; i < n; ++i) {
            const auto& s = slices[i];
            auto& t = trees[i];
            t.slot = static_cast<int32_t>(s.slot);
            t.base_pos = static_cast<int32_t>(s.start_pos + s.count - 1u);
            t.num_nodes = 1u;
            t.temperature = s.temperature;
            t.top_p = s.top_p;
            t.verify_mode = static_cast<uint8_t>(s.temperature <= 0 || s.top_k == 1
                ? SpecVerifyMode::kGreedy : SpecVerifyMode::kSharedGumbel);
            t.philox_seed = s.seed;
            t.philox_step = 1u;
            t.nodes[0] = {eng->slots[s.slot].tokens[t.base_pos], -1, 0u, 1.0f, 1.0f};
            metas[i].top_k = s.top_k;
        }
        if (!vt->verify_trees_sharded_gpu(gpu, eng->rdma_seq, trees.data(),
                                          metas.data(), n, winners.data())) return false;
        result.certified_argmax_ids.resize(n);
        for (uint32_t i = 0; i < n; ++i) result.certified_argmax_ids[i] = winners[i].bonus_token_id;
    }

    for (uint32_t i = 0; i < n; ++i) {
        const auto& s = slices[i];
        const auto& span = result.prefill_spans[i];
        eng->kv_kda.slot_seq_lens[s.slot] = s.start_pos + s.count;
        for (uint32_t j = 0; j < 3u && span.snap_rows[j]; ++j) {
            const uint32_t tokens = s.start_pos + span.snap_rows[j];
            const auto& pages = eng->kv_kda.slot_page_tables[s.slot];
            if (tokens > pages.size() * kKvPageTokens || !eng->kv_kda.radix_cache.insert_exact_checkpoint(
                    s.salt, eng->slots[s.slot].tokens.data(), tokens, pages.data(), span.snap_ids[j]))
                return false;
            ++eng->metrics.kda_snapshots_stored;
        }
    }
    return true;
}
} // namespace

bool cluster_bcast_prefill_batch(s16_engine_s* eng, const std::vector<WirePrefillSlice>& slices,
                                 bool sp16, bool sample, bool sharded) {
    uint16_t flags = kStepFlagCompactPrefill;
    if (sp16) flags |= kStepFlagSp16Ep16;
    if (sample) flags |= kPrefillSample;
    if (eng->record_probes) flags |= kPrefillProbes;
    if (sharded) flags |= gpu_engine::kStepFlagGpuShardedVerify;
    std::vector<uint8_t> body;
    for (const auto& s : slices) {
        if (s.slot >= eng->slots.size() ||
            static_cast<size_t>(s.start_pos) + s.count > eng->slots[s.slot].tokens.size()) return false;
        append_bytes(body, &s, sizeof(s));
        append_bytes(body, eng->slots[s.slot].tokens.data() + s.start_pos, s.count * sizeof(int32_t));
    }
    const auto n = static_cast<uint32_t>(slices.size());
    return send_ctrl_with_truncates(eng, StepOpcode::CMD_FORWARD_PREFILL_BATCH, flags, n, body) &&
           execute_prefill_batch(eng, flags, n, body.data(), body.size());
}

bool cluster_bcast_dspark_draft(
    s16_engine_s* eng, const WireDsparkDraft* drafts, uint32_t count,
    std::vector<DraftCandidateBranch>* branches)
{
    if (!count) return true;
    if (!drafts || !branches || count > eng->slots.size()) return false;
    auto* gpu = gpu_engine::lookup_engine_gpu_runner(eng);
    const auto* vt = gpu_engine::query_gpu_backend_vtable();
    std::vector<uint8_t> body;
    if (gpu && vt && vt->run_dspark_draft_gpu) {
        append_bytes(body, drafts, count * sizeof(WireDsparkDraft));
        if (!send_ctrl_with_truncates(eng, StepOpcode::CMD_DRAFT_DSPARK, 0u, count, body)) return false;
        return vt->run_dspark_draft_gpu(gpu, eng->rdma_seq, drafts, count, branches);
    }

    const uint32_t tap_elems = eng->model_cfg.dspark_fusion_in_dim();
    for (uint32_t i = 0; i < count; ++i) {
        const auto& d = drafts[i];
        if (d.slot >= eng->slots.size()) return false;
        const auto& taps = eng->slots[d.slot].last_dspark_taps;
        if (taps.size() != tap_elems) return false;
        body.clear();
        append_bytes(body, &d, sizeof(d));
        append_bytes(body, taps.data(), tap_elems * sizeof(bf16_t));
        if (!send_ctrl_with_truncates(eng, StepOpcode::CMD_DRAFT_DSPARK, 0u, 1u, body)) return false;
        DSparkTreePlanner::run_dspark_sharded_rollout(
            eng->model_cfg, eng->weights.dspark, eng->weights.embed_vocab_shard.data(), eng->weights.lm_head_vocab_shard.data(),
            eng->init_cfg.rank, eng->init_cfg.world_size,
            eng->fabric.get(), eng->rdma_seq,
            d.anchor_token, d.anchor_pos, taps.data(), d.depth, branches[i], d.proposal_offset, &d);
    }
    return true;
}

bool cluster_bcast_tree_verify(
    s16_engine_s* eng,
    const WireTreeCmd* trees,
    uint32_t num_trees,
    bool need_full_logits)
{
    bool used_sharded = false;
    return gpu_engine::cluster_bcast_tree_verify_gpu(
        eng, trees, nullptr, num_trees, need_full_logits, nullptr, used_sharded);
}

bool cluster_worker_step_once(s16_engine_s* eng) {
    if (!eng || !eng->fabric || eng->shutdown_done.load()) return false;

    StepCmdHeader hdr{};
    thread_local std::vector<uint8_t> payload(
        static_cast<size_t>(kMaxPrefillBurstFrames) * RdmaCtrlRingConfig::kSlotBytes);
    bool timed_out = false;
    auto fail = [&](const char* phase) {
        std::fprintf(stderr, "[worker] rank=%u op=%u phase=%s seq=%llu\n",
            eng->init_cfg.rank, static_cast<unsigned>(hdr.opcode), phase,
            static_cast<unsigned long long>(eng->rdma_seq));
        return false;
    };
    if (!eng->fabric->poll_ctrl_cmd(hdr, payload.data(), payload.size(), 50000ULL, timed_out, nullptr)) {
        return fail("poll");
    }
    if (timed_out) return true;
    if (!hdr.valid_magic()) return fail("command");

    size_t cursor = 0u;
    const size_t cap = std::min<size_t>(hdr.payload_bytes, payload.size());
    if (!apply_deserialized_truncates(eng, payload.data(), cap, cursor, hdr.flags)) {
        return fail("truncate");
    }

    auto* gpu      = gpu_engine::lookup_engine_gpu_runner(eng);
    const auto* vt = gpu_engine::query_gpu_backend_vtable();

    const auto op = static_cast<StepOpcode>(hdr.opcode);
    switch (op) {
        case StepOpcode::CMD_NOP:
        case StepOpcode::CMD_TRUNCATE_SLOT:
        case StepOpcode::CMD_HEALTH_PING:
            return true;

        case StepOpcode::CMD_THERMAL_PACE_SYNC:
            gpu_engine::refresh_cluster_thermal_state(eng, true);
            // The coordinator reports a thermal trip. Workers remain available for shutdown.
            return eng->thermal_status != S16_ERR_RDMA_FAULT || fail("thermal");

        case StepOpcode::CMD_SHUTDOWN:
            eng->shutdown_done.store(true);
            return false;

        case StepOpcode::CMD_RESET_SLOT: {
            uint32_t sl = 0u;
            if (!read_bytes(payload.data(), cap, cursor, &sl, sizeof(sl))) return fail("command");
            if (sl >= eng->slots.size()) return fail("slot");
            eng->slots[sl].tokens.clear();
            return reset_local_slot(eng, sl) || fail("reset");
        }

        case StepOpcode::CMD_PARK_SLOT_RADIX: {
            uint32_t sl = 0u, ntok = 0u;
            uint64_t salt = 0ULL;
            if (!read_bytes(payload.data(), cap, cursor, &sl, sizeof(sl)) ||
                !read_bytes(payload.data(), cap, cursor, &salt, sizeof(salt)) ||
                !read_bytes(payload.data(), cap, cursor, &ntok, sizeof(ntok))) {
                return fail("command");
            }
            if (!ntok || ntok != hdr.count || ntok > eng->init_cfg.max_model_len ||
                ntok * sizeof(int32_t) != cap - cursor) return fail("park");
            std::vector<int32_t> toks(ntok);
            if (!read_bytes(payload.data(), cap, cursor, toks.data(), ntok * sizeof(int32_t))) {
                return fail("command");
            }
            return park_committed_prefix(eng, sl, salt, toks.data(), ntok) || fail("park");
        }

        case StepOpcode::CMD_RESUME_SLOT_RADIX: {
            uint32_t sl = 0u, plen = 0u;
            uint64_t salt = 0ULL;
            if (!read_bytes(payload.data(), cap, cursor, &sl, sizeof(sl)) ||
                !read_bytes(payload.data(), cap, cursor, &salt, sizeof(salt)) ||
                !read_bytes(payload.data(), cap, cursor, &plen, sizeof(plen))) {
                return fail("command");
            }
            if (plen != hdr.count || plen > (cap - cursor) / sizeof(int32_t)) return fail("resume");
            std::vector<int32_t> toks(plen);
            if (!read_bytes(payload.data(), cap, cursor, toks.data(), static_cast<size_t>(plen) * sizeof(int32_t))) {
                return fail("command");
            }
            if (sl >= eng->slots.size()) return fail("slot");
            const auto hit = eng->kv_kda.radix_cache.match_longest_valid_prefix(salt, toks.data(), plen);
            eng->slots[sl].tokens.assign(toks.begin(), toks.begin() + hit.matched_tokens);
            const bool restored = hit.matched_tokens && hit.kda_snapshot_id != kInvalidKdaSnapshotId &&
                restore_slot_radix_hit_any_backend(
                    eng, sl, hit.mla_page_ids, hit.matched_tokens, hit.kda_snapshot_id);
            return agree_slot_status(eng, restored) != S16_ERR_RDMA_FAULT || fail("restore");
        }

        case StepOpcode::CMD_VISION_ENCODE: {
            uint32_t sl = 0u, nimg = 0u;
            if (!read_bytes(payload.data(), cap, cursor, &sl, sizeof(sl)) ||
                !read_bytes(payload.data(), cap, cursor, &nimg, sizeof(nimg))) {
                return fail("command");
            }
            if (sl >= eng->slots.size() || !nimg || nimg != hdr.count ||
                nimg > (cap - cursor) / sizeof(s16_image_ref_t)) return fail("vision");
            std::vector<s16_image_ref_t> imgs(nimg);
            for (uint32_t i = 0u; i < nimg; ++i) {
                if (!read_bytes(payload.data(), cap, cursor, &imgs[i], sizeof(s16_image_ref_t))) return fail("command");
                if (!imgs[i].byte_len || imgs[i].byte_len > cap - cursor) return fail("vision");
                imgs[i].pixels_or_bytes = payload.data() + cursor;
                cursor += imgs[i].byte_len;
            }
            return cursor == cap && encode_and_vote(eng, sl, imgs.data(), nimg) != S16_ERR_RDMA_FAULT;
        }

        case StepOpcode::CMD_FORWARD_PREFILL_BATCH:
            return execute_prefill_batch(eng, hdr.flags, hdr.count, payload.data() + cursor,
                                         cap - cursor) || fail("prefill");

        case StepOpcode::CMD_DRAFT_DSPARK: {
            if (!hdr.count || hdr.count > S16_MAX_SLOTS) return fail("draft_count");
            std::vector<WireDsparkDraft> drafts(hdr.count);
            if (!read_bytes(payload.data(), cap, cursor, drafts.data(), hdr.count * sizeof(WireDsparkDraft)))
                return fail("draft_rows");
            std::vector<std::vector<DraftCandidateBranch>> dummy(hdr.count);
            if (gpu && vt && vt->run_dspark_draft_gpu) {
                return (cursor == cap && vt->run_dspark_draft_gpu(
                    gpu, eng->rdma_seq, drafts.data(), hdr.count, dummy.data())) || fail("draft");
            }
            if (hdr.count != 1u) return fail("draft_sim_count");
            const auto& d = drafts.front();
            const uint32_t tap_elems = eng->model_cfg.dspark_fusion_in_dim();
            std::vector<bf16_t> taps(tap_elems);
            if (!read_bytes(payload.data(), cap, cursor, taps.data(), tap_elems * sizeof(bf16_t))) {
                return fail("command");
            }
            DSparkTreePlanner::run_dspark_sharded_rollout(
                eng->model_cfg, eng->weights.dspark, eng->weights.embed_vocab_shard.data(), eng->weights.lm_head_vocab_shard.data(),
                eng->init_cfg.rank, eng->init_cfg.world_size,
                eng->fabric.get(), eng->rdma_seq,
                d.anchor_token, d.anchor_pos, taps.data(), d.depth, dummy.front(), d.proposal_offset, &d);
            return true;
        }

        case StepOpcode::CMD_TREE_VERIFY:
        case StepOpcode::CMD_FORWARD_DECODE: {
            uint32_t ntrees = 0u;
            uint8_t nl = 0u, pr = 0u;
            if (!read_bytes(payload.data(), cap, cursor, &ntrees, sizeof(ntrees)) ||
                !read_bytes(payload.data(), cap, cursor, &nl, sizeof(nl)) ||
                !read_bytes(payload.data(), cap, cursor, &pr, sizeof(pr))) {
                return fail("command");
            }
            if (!ntrees || ntrees != hdr.count || ntrees > eng->slots.size()) return fail("tree_count");
            std::vector<WireTreeCmd> trees(ntrees);
            if (!read_bytes(payload.data(), cap, cursor, trees.data(),
                            static_cast<size_t>(ntrees) * sizeof(WireTreeCmd))) {
                return fail("command");
            }
            for (const auto& tree : trees) {
                if (!tree.num_nodes || tree.num_nodes > kMaxWireTreeNodes) return fail("tree_size");
            }
            std::vector<gpu_engine::GpuVerifyTreeSamplingMeta> metas;
            const bool do_sharded_verify = ((hdr.flags & gpu_engine::kStepFlagGpuShardedVerify) != 0u);
            if (do_sharded_verify) {
                if (!deserialize_gpu_verify_metas(
                        payload.data(), cap, cursor, trees.data(), ntrees,
                        eng->model_cfg.vocab_size, metas)) {
                    return fail("command");
                }
            }
            std::vector<WireRowMeta> rows;
            for (uint32_t t = 0u; t < ntrees; ++t) {
                const auto& tr = trees[t];
                const int32_t base_batch_row = static_cast<int32_t>(rows.size());
                for (uint16_t n = 0u; n < tr.num_nodes; ++n) {
                    WireRowMeta rm{};
                    rm.slot       = tr.slot;
                    rm.pos        = tr.base_pos + static_cast<int32_t>(n);
                    rm.token_id   = tr.nodes[n].token_id;
                    rm.parent_row = (tr.nodes[n].parent_idx < 0)
                                        ? -1
                                        : (base_batch_row + static_cast<int32_t>(tr.nodes[n].parent_idx));
                    rows.push_back(rm);
                }
            }
            if (pr != static_cast<uint8_t>(eng->record_probes)) return fail("probe_mode");

            if (gpu && vt && vt->execute_forward) {
                for (uint32_t t = 0u; t < ntrees; ++t) {
                    const auto& tr = trees[t];
                    const uint32_t sl   = static_cast<uint32_t>(std::max<int32_t>(0, tr.slot));
                    const uint32_t bpos = static_cast<uint32_t>(std::max<int32_t>(0, tr.base_pos));
                    if (!sync_gpu_slot_pages_for_range(
                            eng, gpu, vt, sl, bpos, bpos + std::max<uint16_t>(1u, tr.num_nodes) - 1u)) {
                        return fail("command");
                    }
                }
                if (!vt->execute_forward(
                        gpu, eng->rdma_seq, rows.data(), static_cast<uint32_t>(rows.size()),
                        false, nl != 0u, pr != 0u, false, eng->last_fwd)) {
                    return fail("decode");
                }
                if (do_sharded_verify && vt->verify_trees_sharded_gpu) {
                    std::vector<gpu_engine::GpuVerifiedTreeResult> dummy_out(ntrees);
                    if (!vt->verify_trees_sharded_gpu(
                            gpu, eng->rdma_seq, trees.data(), metas.data(), ntrees, dummy_out.data())) {
                        return fail("sampler");
                    }
                }
                return true;
            }

            return execute_distributed_forward(
                eng->model_cfg, eng->topo, eng->weights, eng->kv_kda,
                eng->fabric.get(), eng->rdma_seq,
                rows.data(), static_cast<uint32_t>(rows.size()),
                false, nl != 0u, pr != 0u, eng->last_fwd);
        }

        default:
            return true;
    }
}

} // namespace s16::engine

namespace s16::gpu_engine {

void refresh_cluster_thermal_state(
    s16_engine_s* eng,
    bool reduce_across_fabric) noexcept
{
    if (!eng) return;
    // Both local readers may reuse a sample for at most 100 ms. Mark the
    // oldest possible acquisition time before the collective, never on GET.
    const auto sample_ms = std::chrono::duration_cast<std::chrono::milliseconds>(
        std::chrono::steady_clock::now().time_since_epoch()).count() - 100;
    eng->sensor_monotonic_ms = 0u;
    struct Reading {
        float vrm, gpu;
        uint64_t available;
        uint32_t valid, uma_trip;
    };
    Reading local{};
    local.valid = poll_local_thermal_sensors_c(local.vrm, local.gpu);
    uint64_t memory_sample = 0;
    local.available = query_host_mem_available_bytes_c(&memory_sample);
    local.uma_trip = eng->uma_guard.observe(memory_sample, local.available, eng->init_cfg.uma_free_floor_bytes);
    bool trip = local.uma_trip;
    bool complete = local.valid && local.available;
    uint64_t minimum = local.available ? local.available : UINT64_MAX;

    const bool was_held = eng->thermal_state.in_cooldown_hold != 0u;
    const float hold_c = eng->init_cfg.vrm_pace_hold_c;
    const uint32_t world = eng->init_cfg.world_size;
    if (reduce_across_fabric && world > 1u) {
        Reading gathered[S16_DEFAULT_WORLD_SIZE]{};
        if (world > S16_DEFAULT_WORLD_SIZE || !eng->fabric ||
            !eng->fabric->pair_ag16(eng->rdma_seq++, &local, sizeof(local), gathered)) {
            eng->thermal_status = S16_ERR_RDMA_FAULT;
            return;
        }
        float pairs[S16_DEFAULT_WORLD_SIZE * 2u]{};
        for (uint32_t i = 0; i < world; ++i) {
            const auto& r = gathered[i];
            pairs[i * 2u] = r.vrm;
            pairs[i * 2u + 1u] = r.gpu;
            complete = complete && r.valid && r.available;
            if (r.available) minimum = std::min(minimum, r.available);
            trip |= r.uma_trip != 0;
        }
        eng->thermal_state = ThermalPaceState::from_rank_pairs(pairs, world, was_held, hold_c);
    } else {
        eng->thermal_state = ThermalPaceState::compute(
            local.vrm, local.gpu, eng->init_cfg.rank, was_held, hold_c);
    }
    // A failed read leaves the sample stale. Preserve the last valid
    // minimum if no rank could read MemAvailable.
    if (minimum != UINT64_MAX) eng->cluster_uma_available_bytes = minimum;
    if (complete && sample_ms > 0) eng->sensor_monotonic_ms = static_cast<uint64_t>(sample_ms);
    eng->metrics.uma_available_bytes = eng->cluster_uma_available_bytes;
    eng->metrics.max_vrm_acpitz_c = eng->thermal_state.max_vrm_acpitz_c;
    eng->metrics.max_gpu_temp_c   = eng->thermal_state.max_gpu_temp_c;
    if (eng->thermal_state.throttle_level == static_cast<uint8_t>(ThermalThrottleLevel::kEmergencyAbort)) {
        eng->thermal_status = S16_ERR_THERMAL_TRIP;
    } else if (world == 16u && trip &&
               lookup_engine_gpu_runner(eng)) {
        eng->thermal_status = S16_ERR_OOM_UMA_FLOOR;
    }
}

bool cluster_bcast_tree_verify_gpu(
    s16_engine_s* eng,
    const WireTreeCmd* trees,
    const GpuVerifyTreeSamplingMeta* metas,
    uint32_t num_trees,
    bool need_full_logits,
    GpuVerifiedTreeResult* out_gpu_results,
    bool& out_used_sharded_gpu)
{
    out_used_sharded_gpu = false;
    if (!eng || !trees || num_trees == 0u) return false;

    auto* gpu      = lookup_engine_gpu_runner(eng);
    const auto* vt = query_gpu_backend_vtable();

    std::vector<uint8_t> meta_bytes;
    bool can_use_sharded =
        (gpu != nullptr) && (vt != nullptr) && (vt->verify_trees_sharded_gpu != nullptr) &&
        (metas != nullptr) && (out_gpu_results != nullptr);

    if (can_use_sharded) {
        /* Keep total control frame strictly within a single 320 KiB RDMA control slot */
        const size_t est_hdr =
            64u + eng->pending_truncates.size() * (sizeof(CoalescedTruncateItem) + sizeof(WireTreeCmd) + 8u) +
            static_cast<size_t>(num_trees) * sizeof(WireTreeCmd);
        constexpr size_t limit = RdmaCtrlRingConfig::kSlotBytes - 8192u;
        // Very large penalty lists or many distinct high-entropy rows can
        // still overflow the budget. Preserve the exact full-logit fallback.
        if (est_hdr >= limit || !engine::serialize_gpu_verify_metas(
                trees, metas, num_trees, eng->model_cfg.vocab_size, meta_bytes, limit - est_hdr)) {
            can_use_sharded = false;
            meta_bytes.clear();
        }
    }

    const bool effective_full_logits = need_full_logits || !can_use_sharded;
    const uint8_t nl = effective_full_logits ? 1u : 0u;
    const uint8_t pr = eng->record_probes ? 1u : 0u;

    uint16_t flags = kStepFlagTreeVerify;
    if (can_use_sharded) flags |= kStepFlagGpuShardedVerify;

    std::vector<uint8_t> body;
    engine::append_bytes(body, &num_trees, sizeof(num_trees));
    engine::append_bytes(body, &nl, sizeof(nl));
    engine::append_bytes(body, &pr, sizeof(pr));
    engine::append_bytes(body, trees, static_cast<size_t>(num_trees) * sizeof(WireTreeCmd));
    if (can_use_sharded && !meta_bytes.empty()) {
        engine::append_bytes(body, meta_bytes.data(), meta_bytes.size());
    }

    if (!engine::send_ctrl_with_truncates(eng, StepOpcode::CMD_TREE_VERIFY, flags, num_trees, body)) {
        return false;
    }

    // One tick per packed decode batch, regardless of draft, truncate and slot commands.
    ++eng->decode_steps_since_thermal;

    std::vector<WireRowMeta> rows;
    for (uint32_t t = 0u; t < num_trees; ++t) {
        const auto& tr = trees[t];
        const int32_t base_batch_row = static_cast<int32_t>(rows.size());
        for (uint16_t n = 0u; n < tr.num_nodes; ++n) {
            WireRowMeta rm{};
            rm.slot       = tr.slot;
            rm.pos        = tr.base_pos + static_cast<int32_t>(n);
            rm.token_id   = tr.nodes[n].token_id;
            rm.parent_row = (tr.nodes[n].parent_idx < 0)
                                ? -1
                                : (base_batch_row + static_cast<int32_t>(tr.nodes[n].parent_idx));
            rows.push_back(rm);
        }
    }
    eng->last_active_slot = trees[0].slot;

    if (gpu && vt && vt->execute_forward) {
        for (uint32_t t = 0u; t < num_trees; ++t) {
            const auto& tr = trees[t];
            const uint32_t sl   = static_cast<uint32_t>(std::max<int32_t>(0, tr.slot));
            const uint32_t bpos = static_cast<uint32_t>(std::max<int32_t>(0, tr.base_pos));
            if (!engine::sync_gpu_slot_pages_for_range(
                    eng, gpu, vt, sl, bpos, bpos + std::max<uint16_t>(1u, tr.num_nodes) - 1u)) {
                return false;
            }
        }
        if (!vt->execute_forward(
                gpu, eng->rdma_seq, rows.data(), static_cast<uint32_t>(rows.size()),
                false, effective_full_logits, eng->record_probes, false, eng->last_fwd)) {
            return false;
        }
        if (can_use_sharded) {
            if (!vt->verify_trees_sharded_gpu(
                    gpu, eng->rdma_seq, trees, metas, num_trees, out_gpu_results)) {
                return false;
            }
            out_used_sharded_gpu = true;
        }
        return true;
    }

    return engine::execute_distributed_forward(
        eng->model_cfg, eng->topo, eng->weights, eng->kv_kda,
        eng->fabric.get(), eng->rdma_seq,
        rows.data(), static_cast<uint32_t>(rows.size()),
        false, effective_full_logits, eng->record_probes, eng->last_fwd);
}

} // namespace s16::gpu_engine
