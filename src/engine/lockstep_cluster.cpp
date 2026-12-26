#include "s16_spec_planner.hpp"

#include <algorithm>
#include <chrono>
#include <cstdlib>
#include <cstring>
#include <thread>

#include "s16_gpu_engine.cuh"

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
    if (cursor + n > cap) return false;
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

inline void apply_single_truncate_local(
    s16_engine_s* eng,
    const CoalescedTruncateItem& item,
    const WireTreeCmd* tree_ptr)
{
    auto* gpu       = gpu_engine::lookup_engine_gpu_runner(eng);
    const auto* vt  = gpu_engine::query_gpu_backend_vtable();
    const uint32_t slot = static_cast<uint32_t>(item.slot);

    if (gpu && vt && vt->commit_tree_truncation && slot < eng->kv_kda.slot_page_tables.size()) {
        const uint32_t new_len = static_cast<uint32_t>(std::max<int32_t>(0, item.new_seq_len));
        if (new_len > 0u && tree_ptr && (item.flags & kTruncFlagReplayDeltaLog) != 0u) {
            const uint32_t bpos = static_cast<uint32_t>(std::max<int32_t>(0, tree_ptr->base_pos));
            if (new_len > bpos) {
                (void)sync_gpu_slot_pages_for_range(eng, gpu, vt, slot, bpos, new_len - 1u);
            }
        }
        const uint32_t keep_pages =
            (new_len == 0u) ? 0u : ((new_len + kKvPageTokens - 1u) / kKvPageTokens);
        const auto& pt = eng->kv_kda.slot_page_tables[slot];
        const uint32_t post_pages = std::min<uint32_t>(keep_pages, static_cast<uint32_t>(pt.size()));
        (void)vt->commit_tree_truncation(
            gpu, item, tree_ptr, post_pages > 0u ? pt.data() : nullptr, post_pages);
    }

    eng->kv_kda.commit_tree_truncation(
        eng->model_cfg, eng->init_cfg.world_size, item, tree_ptr);
}

inline void serialize_pending_truncates(
    s16_engine_s* eng,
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
        /* Apply locally on Rank 0 simultaneously with worker serialization! */
        apply_single_truncate_local(eng, b.item, b.has_tree ? &b.tree : nullptr);
    }
    eng->pending_truncates.clear();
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
    for (uint32_t i = 0u; i < cnt; ++i) {
        CoalescedTruncateItem item{};
        uint8_t ht = 0u;
        WireTreeCmd tree{};
        if (!read_bytes(payload, cap, cursor, &item, sizeof(item))) return false;
        if (!read_bytes(payload, cap, cursor, &ht, sizeof(ht))) return false;
        if (ht != 0u && !read_bytes(payload, cap, cursor, &tree, sizeof(tree))) return false;
        apply_single_truncate_local(eng, item, (ht != 0u) ? &tree : nullptr);
    }
    return true;
}

inline void serialize_gpu_verify_metas(
    const WireTreeCmd* trees,
    const gpu_engine::GpuVerifyTreeSamplingMeta* metas,
    uint32_t num_trees,
    uint32_t vocab_size,
    std::vector<uint8_t>& out)
{
    const uint32_t glob_words = (vocab_size + 31u) / 32u;
    for (uint32_t t = 0u; t < num_trees; ++t) {
        const auto& tr = trees[t];
        const auto& mt = metas[t];
        append_bytes(out, &mt.top_k, sizeof(mt.top_k));
        append_bytes(out, &mt.presence_penalty, sizeof(mt.presence_penalty));
        append_bytes(out, &mt.frequency_penalty, sizeof(mt.frequency_penalty));
        append_bytes(out, &mt.has_grammar, sizeof(mt.has_grammar));

        const uint32_t ncnt = static_cast<uint32_t>(mt.sparse_gen_counts.size());
        append_bytes(out, &ncnt, sizeof(ncnt));
        for (const auto& kv : mt.sparse_gen_counts) {
            append_bytes(out, &kv.first, sizeof(kv.first));
            append_bytes(out, &kv.second, sizeof(kv.second));
        }

        if (mt.has_grammar != 0u &&
            mt.node_grammar_armed.size() >= tr.num_nodes &&
            mt.node_grammar_any_allowed.size() >= tr.num_nodes &&
            mt.global_grammar_bits.size() >= static_cast<size_t>(tr.num_nodes) * glob_words) {
            append_bytes(out, mt.node_grammar_armed.data(), tr.num_nodes * sizeof(uint8_t));
            append_bytes(out, mt.node_grammar_any_allowed.data(), tr.num_nodes * sizeof(uint8_t));
            /* Serialize full bitmask ONLY for nodes where grammar is armed (dormant <think> nodes take 0 B!) */
            for (uint16_t u = 0u; u < tr.num_nodes; ++u) {
                if (mt.node_grammar_armed[u] != 0u) {
                    append_bytes(out,
                                 mt.global_grammar_bits.data() + static_cast<size_t>(u) * glob_words,
                                 glob_words * sizeof(uint32_t));
                }
            }
        }
    }
}

inline bool deserialize_gpu_verify_metas(
    const uint8_t* payload,
    size_t cap,
    size_t& cursor,
    const WireTreeCmd* trees,
    uint32_t num_trees,
    uint32_t vocab_size,
    std::vector<gpu_engine::GpuVerifyTreeSamplingMeta>& out_metas)
{
    const uint32_t glob_words = (vocab_size + 31u) / 32u;
    out_metas.assign(num_trees, gpu_engine::GpuVerifyTreeSamplingMeta{});
    for (uint32_t t = 0u; t < num_trees; ++t) {
        const auto& tr = trees[t];
        auto& mt       = out_metas[t];
        uint32_t ncnt  = 0u;
        if (!read_bytes(payload, cap, cursor, &mt.top_k, sizeof(mt.top_k)) ||
            !read_bytes(payload, cap, cursor, &mt.presence_penalty, sizeof(mt.presence_penalty)) ||
            !read_bytes(payload, cap, cursor, &mt.frequency_penalty, sizeof(mt.frequency_penalty)) ||
            !read_bytes(payload, cap, cursor, &mt.has_grammar, sizeof(mt.has_grammar)) ||
            !read_bytes(payload, cap, cursor, &ncnt, sizeof(ncnt))) {
            return false;
        }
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
            for (uint16_t u = 0u; u < tr.num_nodes; ++u) {
                if (mt.node_grammar_armed[u] != 0u) {
                    if (!read_bytes(payload, cap, cursor,
                                    mt.global_grammar_bits.data() + static_cast<size_t>(u) * glob_words,
                                    glob_words * sizeof(uint32_t))) {
                        return false;
                    }
                }
            }
        }
    }
    return true;
}

} // namespace

/* ============================================================================
 * 1. Four-Phase Fail-Closed Cluster Startup Handshake
 * ============================================================================ */

s16_status_t cluster_init_and_handshake(s16_engine_s* eng, std::string* out_err) {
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
    eng->slab_layout = DirectSlabLayout::compute(W, max_coll_bytes);

    auto* gpu      = gpu_engine::lookup_engine_gpu_runner(eng);
    const auto* vt = gpu_engine::query_gpu_backend_vtable();
    if (gpu && vt && vt->alloc_coherent_direct_mr_slab) {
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

    uint16_t sflags = kStartupFlagStrictNope | kStartupFlagDeltaLogKda | kStartupFlagRadixKdaSnap;
    if (W == 16u) sflags |= kStartupFlagOwnerCache8;
    if ((eng->init_cfg.init_flags & S16_INIT_FLAG_DSPARK) != 0u) sflags |= (kStartupFlagDsparkEnabled | kStartupFlagTreeSpec);
    if ((eng->init_cfg.init_flags & S16_INIT_FLAG_VISION) != 0u) sflags |= kStartupFlagVisionEnabled;
    if ((eng->init_cfg.init_flags & S16_INIT_FLAG_DENSE_MXFP8) != 0u) sflags |= kStartupFlagMxfp8Dense;
    if ((eng->init_cfg.init_flags & S16_INIT_FLAG_VRM_PACE) != 0u) sflags |= kStartupFlagVrmPacing;

    sa.flags               = sflags;
    sa.max_slots           = static_cast<uint16_t>(eng->init_cfg.max_slots);
    sa.max_graph_m         = 192u;
    sa.max_tree_nodes      = static_cast<uint16_t>(eng->init_cfg.max_tree_nodes);
    sa.max_model_len       = eng->init_cfg.max_model_len;
    sa.kv_pool_tokens      = eng->init_cfg.kv_pool_tokens;
    sa.min_avail_ram_bytes = gpu_engine::query_host_mem_available_bytes_c();
    sa.pack_digest         = eng->weights.pack_digest;
    sa.model_cfg_digest    = fnv1a64_bytes(&eng->model_cfg, sizeof(S16ModelConfig));
    sa.runtime_env_digest  = static_cast<uint64_t>(sflags) * 0x9E3779B97F4A7C15ULL;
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
        if (worst_ram < eng->init_cfg.uma_free_floor_bytes) {
            return S16_ERR_OOM_UMA_FLOOR;
        }
    }

    eng->startup_digest = fnv1a64_bytes(&eng->startup_agree, sizeof(StartupAgreement));
    gpu_engine::refresh_cluster_thermal_state(eng, eng->fabric != nullptr && W > 1u);
    return S16_OK;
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
    append_bytes(full_payload, body.data(), body.size());

    if (!eng->fabric || eng->init_cfg.world_size <= 1u) {
        ++eng->ctrl_seq;
        return true;
    }
    StepCmdHeader hdr{};
    hdr.magic         = kStepCmdMagic;
    hdr.opcode        = static_cast<uint16_t>(op);
    hdr.flags         = flags;
    hdr.count         = count;
    hdr.payload_bytes = static_cast<uint32_t>(full_payload.size());
    hdr.step_seq      = eng->ctrl_seq++;
    return eng->fabric->bcast_ctrl_cmd(hdr, full_payload.data(), full_payload.size(), nullptr);
}

bool cluster_flush_pending_truncates(s16_engine_s* eng) {
    if (eng->pending_truncates.empty()) return true;
    std::vector<uint8_t> empty;
    return send_ctrl_with_truncates(eng, StepOpcode::CMD_TRUNCATE_SLOT, 0u, 0u, empty);
}

bool cluster_bcast_reset_slot(s16_engine_s* eng, uint32_t slot) {
    std::vector<uint8_t> body;
    append_bytes(body, &slot, sizeof(slot));
    if (!send_ctrl_with_truncates(eng, StepOpcode::CMD_RESET_SLOT, 0u, 1u, body)) return false;
    eng->kv_kda.reset_slot(slot);
    auto* gpu      = gpu_engine::lookup_engine_gpu_runner(eng);
    const auto* vt = gpu_engine::query_gpu_backend_vtable();
    if (gpu && vt && vt->reset_slot) {
        vt->reset_slot(gpu, slot);
    }
    return true;
}

static uint32_t capture_slot_kda_snapshot_any_backend(s16_engine_s* eng, uint32_t slot) {
    auto* gpu      = gpu_engine::lookup_engine_gpu_runner(eng);
    const auto* vt = gpu_engine::query_gpu_backend_vtable();
    if (gpu && vt && vt->capture_kda_snapshot) {
        uint32_t sid = eng->kv_kda.kda_snap_pool.alloc_snapshot();
        if (sid == kInvalidKdaSnapshotId) {
            eng->kv_kda.radix_cache.evict_lru_leaves(4u);
            sid = eng->kv_kda.kda_snap_pool.alloc_snapshot();
            if (sid == kInvalidKdaSnapshotId) return kInvalidKdaSnapshotId;
        }
        if (!vt->capture_kda_snapshot(gpu, slot, sid)) {
            eng->kv_kda.kda_snap_pool.release(sid);
            return kInvalidKdaSnapshotId;
        }
        return sid;
    }
    return eng->kv_kda.capture_kda_snapshot(slot, false);
}

static void restore_slot_radix_hit_any_backend(
    s16_engine_s* eng,
    uint32_t slot,
    const std::vector<uint32_t>& page_ids,
    uint32_t matched_tokens,
    uint32_t kda_snapshot_id)
{
    eng->kv_kda.reset_slot(slot);
    for (uint32_t pid : page_ids) {
        (void)eng->kv_kda.kv_vmm.retain_cow(pid);
        eng->kv_kda.slot_page_tables[slot].push_back(pid);
    }
    eng->kv_kda.slot_seq_lens[slot] = matched_tokens;

    auto* gpu      = gpu_engine::lookup_engine_gpu_runner(eng);
    const auto* vt = gpu_engine::query_gpu_backend_vtable();
    if (gpu && vt) {
        if (vt->reset_slot) vt->reset_slot(gpu, slot);
        const auto& pt = eng->kv_kda.slot_page_tables[slot];
        if (vt->sync_slot_pages_and_cow) {
            (void)vt->sync_slot_pages_and_cow(
                gpu, slot, pt.data(), static_cast<uint32_t>(pt.size()),
                highest_page_id_in_table(pt), -1, -1);
        }
        if (vt->update_slot_seq_len) {
            (void)vt->update_slot_seq_len(gpu, slot, matched_tokens);
        }
        if (vt->restore_kda_snapshot) {
            (void)vt->restore_kda_snapshot(gpu, slot, kda_snapshot_id);
        }
    } else {
        (void)eng->kv_kda.restore_kda_snapshot(slot, kda_snapshot_id);
    }
}

bool cluster_bcast_park_radix(
    s16_engine_s* eng,
    uint32_t slot,
    uint64_t salt,
    const int32_t* toks,
    uint32_t num_blocks)
{
    if (num_blocks == 0u || !toks) return false;
    std::vector<uint8_t> body;
    append_bytes(body, &slot, sizeof(slot));
    append_bytes(body, &salt, sizeof(salt));
    append_bytes(body, &num_blocks, sizeof(num_blocks));
    append_bytes(body, toks, static_cast<size_t>(num_blocks) * kKvPageTokens * sizeof(int32_t));
    if (!send_ctrl_with_truncates(eng, StepOpcode::CMD_PARK_SLOT_RADIX, 0u, num_blocks, body)) {
        return false;
    }

    const uint32_t kda_sid = capture_slot_kda_snapshot_any_backend(eng, slot);
    if (kda_sid == kInvalidKdaSnapshotId) return false;
    const bool ok = eng->kv_kda.radix_cache.insert_checkpoint(
        salt, toks, num_blocks, eng->kv_kda.slot_page_tables[slot].data(), kda_sid);
    eng->kv_kda.kda_snap_pool.release(kda_sid); /* Radix cache now owns its COW ref */
    return ok;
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
    if (prompt_len <= kKvPageTokens) return true;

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

    restore_slot_radix_hit_any_backend(
        eng, slot, local_hit.mla_page_ids, local_hit.matched_tokens, local_hit.kda_snapshot_id);
    out_matched_tokens = local_hit.matched_tokens;
    return true;
}

bool cluster_bcast_vision_encode(
    s16_engine_s* eng,
    uint32_t slot,
    const s16_image_ref_t* imgs,
    uint32_t num_imgs)
{
    if (!imgs || num_imgs == 0u) return true;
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
        return false;
    }
    auto* gpu      = gpu_engine::lookup_engine_gpu_runner(eng);
    const auto* vt = gpu_engine::query_gpu_backend_vtable();
    if (gpu && vt && vt->encode_vision_into_slot) {
        return vt->encode_vision_into_slot(gpu, slot, imgs, num_imgs);
    }
    encode_multimodal_images_into_slot(eng->model_cfg, eng->weights, eng->kv_kda, slot, imgs, num_imgs);
    return true;
}

bool cluster_bcast_prefill_step(
    s16_engine_s* eng,
    uint32_t slot,
    int32_t start_pos,
    const int32_t* toks,
    uint32_t count,
    bool sp16_ep16,
    bool need_logits)
{
    if (!toks || count == 0u) return false;
    gpu_engine::refresh_cluster_thermal_state(eng, false);

    uint16_t flags = kStepFlagCompactPrefill;
    if (sp16_ep16) flags |= kStepFlagSp16Ep16;
    if ((eng->init_cfg.init_flags & S16_INIT_FLAG_VRM_PACE) != 0u) flags |= kStepFlagThermalPace;

    CompactPrefillBurstHeader bh{};
    bh.magic              = kBurstCmdMagic;
    bh.burst_id           = static_cast<uint16_t>(eng->ctrl_seq & 0xFFFFu);
    bh.frame_idx          = 0u;
    bh.total_frames       = 1u;
    bh.slot               = static_cast<int32_t>(slot);
    bh.start_pos          = start_pos;
    bh.frame_tokens       = count;
    bh.total_burst_tokens = count;

    const uint8_t nl = need_logits ? 1u : 0u;
    const uint8_t pr = eng->record_probes ? 1u : 0u;
    std::vector<uint8_t> body;
    append_bytes(body, &bh, sizeof(bh));
    append_bytes(body, &nl, sizeof(nl));
    append_bytes(body, &pr, sizeof(pr));
    append_bytes(body, toks, static_cast<size_t>(count) * sizeof(int32_t));
    if ((flags & kStepFlagThermalPace) != 0u) {
        append_bytes(body, &eng->thermal_state, sizeof(eng->thermal_state));
    }

    if (!send_ctrl_with_truncates(eng, StepOpcode::CMD_FORWARD_PREFILL, flags, count, body)) {
        return false;
    }

    if ((flags & kStepFlagThermalPace) != 0u && eng->fabric && eng->init_cfg.world_size > 1u) {
        gpu_engine::refresh_cluster_thermal_state(eng, true);
    }

    std::vector<WireRowMeta> rows(count);
    for (uint32_t i = 0u; i < count; ++i) {
        rows[i].slot       = static_cast<int32_t>(slot);
        rows[i].pos        = start_pos + static_cast<int32_t>(i);
        rows[i].token_id   = toks[i];
        rows[i].parent_row = -1;
    }
    eng->last_active_slot = static_cast<int32_t>(slot);

    auto* gpu      = gpu_engine::lookup_engine_gpu_runner(eng);
    const auto* vt = gpu_engine::query_gpu_backend_vtable();
    if (gpu && vt && vt->execute_forward) {
        const uint32_t s_pos = static_cast<uint32_t>(std::max<int32_t>(0, start_pos));
        if (!sync_gpu_slot_pages_for_range(eng, gpu, vt, slot, s_pos, s_pos + count - 1u)) {
            return false;
        }
        if (!vt->execute_forward(
                gpu, eng->rdma_seq, rows.data(), count,
                sp16_ep16, need_logits, eng->record_probes, true, eng->last_fwd)) {
            return false;
        }
        eng->kv_kda.slot_seq_lens[slot] = s_pos + count;
        return true;
    }

    return execute_distributed_forward(
        eng->model_cfg, eng->topo, eng->weights, eng->kv_kda,
        eng->fabric.get(), eng->rdma_seq,
        rows.data(), count, sp16_ep16, need_logits, eng->record_probes, eng->last_fwd, true);
}

bool cluster_bcast_dspark_draft(
    s16_engine_s* eng,
    uint32_t slot,
    int32_t anchor_pos,
    int32_t anchor_tok,
    uint32_t max_depth,
    std::vector<DraftCandidateBranch>& out_branches)
{
    const uint32_t tap_elems = eng->model_cfg.dspark_fusion_in_dim();
    const auto& taps = eng->slots[slot].last_dspark_taps;
    if (taps.size() < tap_elems) return false;

    std::vector<uint8_t> body;
    append_bytes(body, &slot, sizeof(slot));
    append_bytes(body, &anchor_pos, sizeof(anchor_pos));
    append_bytes(body, &anchor_tok, sizeof(anchor_tok));
    append_bytes(body, &max_depth, sizeof(max_depth));
    append_bytes(body, taps.data(), tap_elems * sizeof(bf16_t));

    if (!send_ctrl_with_truncates(eng, StepOpcode::CMD_DRAFT_DSPARK, 0u, 1u, body)) {
        return false;
    }

    auto* gpu      = gpu_engine::lookup_engine_gpu_runner(eng);
    const auto* vt = gpu_engine::query_gpu_backend_vtable();
    if (gpu && vt && vt->run_dspark_draft_gpu) {
        return vt->run_dspark_draft_gpu(
            gpu, eng->rdma_seq, anchor_tok, anchor_pos, taps.data(), max_depth, out_branches);
    }

    DSparkTreePlanner::run_dspark_sharded_rollout(
        eng->model_cfg, eng->weights.dspark, eng->weights.lm_head_vocab_shard.data(),
        eng->init_cfg.rank, eng->init_cfg.world_size,
        eng->fabric.get(), eng->rdma_seq,
        anchor_tok, anchor_pos, taps.data(), max_depth, out_branches);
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
    std::vector<uint8_t> payload(
        static_cast<size_t>(kMaxPrefillBurstFrames) * RdmaCtrlRingConfig::kSlotBytes);
    bool timed_out = false;
    if (!eng->fabric->poll_ctrl_cmd(hdr, payload.data(), payload.size(), 50000ULL, timed_out, nullptr)) {
        return false;
    }
    if (timed_out) return true;
    if (!hdr.valid_magic()) return false;

    size_t cursor = 0u;
    const size_t cap = std::min<size_t>(hdr.payload_bytes, payload.size());
    if (!apply_deserialized_truncates(eng, payload.data(), cap, cursor, hdr.flags)) {
        return false;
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
            gpu_engine::refresh_cluster_thermal_state(eng, eng->fabric != nullptr && eng->init_cfg.world_size > 1u);
            return true;

        case StepOpcode::CMD_SHUTDOWN:
            eng->shutdown_done.store(true);
            return false;

        case StepOpcode::CMD_RESET_SLOT: {
            uint32_t sl = 0u;
            if (!read_bytes(payload.data(), cap, cursor, &sl, sizeof(sl))) return false;
            eng->kv_kda.reset_slot(sl);
            if (gpu && vt && vt->reset_slot) {
                vt->reset_slot(gpu, sl);
            }
            return true;
        }

        case StepOpcode::CMD_PARK_SLOT_RADIX: {
            uint32_t sl = 0u, nblks = 0u;
            uint64_t salt = 0ULL;
            if (!read_bytes(payload.data(), cap, cursor, &sl, sizeof(sl)) ||
                !read_bytes(payload.data(), cap, cursor, &salt, sizeof(salt)) ||
                !read_bytes(payload.data(), cap, cursor, &nblks, sizeof(nblks))) {
                return false;
            }
            const size_t ntok = static_cast<size_t>(nblks) * kKvPageTokens;
            std::vector<int32_t> toks(ntok);
            if (!read_bytes(payload.data(), cap, cursor, toks.data(), ntok * sizeof(int32_t))) {
                return false;
            }
            const uint32_t kda_sid = capture_slot_kda_snapshot_any_backend(eng, sl);
            if (kda_sid != kInvalidKdaSnapshotId) {
                (void)eng->kv_kda.radix_cache.insert_checkpoint(
                    salt, toks.data(), nblks, eng->kv_kda.slot_page_tables[sl].data(), kda_sid);
                eng->kv_kda.kda_snap_pool.release(kda_sid);
            }
            return true;
        }

        case StepOpcode::CMD_RESUME_SLOT_RADIX: {
            uint32_t sl = 0u, plen = 0u;
            uint64_t salt = 0ULL;
            if (!read_bytes(payload.data(), cap, cursor, &sl, sizeof(sl)) ||
                !read_bytes(payload.data(), cap, cursor, &salt, sizeof(salt)) ||
                !read_bytes(payload.data(), cap, cursor, &plen, sizeof(plen))) {
                return false;
            }
            std::vector<int32_t> toks(plen);
            if (!read_bytes(payload.data(), cap, cursor, toks.data(), static_cast<size_t>(plen) * sizeof(int32_t))) {
                return false;
            }
            const auto hit = eng->kv_kda.radix_cache.match_longest_valid_prefix(salt, toks.data(), plen);
            if (hit.matched_tokens > 0u && hit.kda_snapshot_id != kInvalidKdaSnapshotId) {
                restore_slot_radix_hit_any_backend(
                    eng, sl, hit.mla_page_ids, hit.matched_tokens, hit.kda_snapshot_id);
            }
            return true;
        }

        case StepOpcode::CMD_VISION_ENCODE: {
            uint32_t sl = 0u, nimg = 0u;
            if (!read_bytes(payload.data(), cap, cursor, &sl, sizeof(sl)) ||
                !read_bytes(payload.data(), cap, cursor, &nimg, sizeof(nimg))) {
                return false;
            }
            std::vector<s16_image_ref_t> imgs(nimg);
            std::vector<std::vector<uint8_t>> pix_bufs(nimg);
            for (uint32_t i = 0u; i < nimg; ++i) {
                if (!read_bytes(payload.data(), cap, cursor, &imgs[i], sizeof(s16_image_ref_t))) return false;
                if (imgs[i].byte_len > 0u) {
                    pix_bufs[i].resize(imgs[i].byte_len);
                    if (!read_bytes(payload.data(), cap, cursor, pix_bufs[i].data(), imgs[i].byte_len)) return false;
                    imgs[i].pixels_or_bytes = pix_bufs[i].data();
                }
            }
            if (gpu && vt && vt->encode_vision_into_slot) {
                return vt->encode_vision_into_slot(gpu, sl, imgs.data(), nimg);
            }
            encode_multimodal_images_into_slot(eng->model_cfg, eng->weights, eng->kv_kda, sl, imgs.data(), nimg);
            return true;
        }

        case StepOpcode::CMD_FORWARD_PREFILL: {
            CompactPrefillBurstHeader bh{};
            uint8_t nl = 0u, pr = 0u;
            if (!read_bytes(payload.data(), cap, cursor, &bh, sizeof(bh)) || !bh.valid_magic() ||
                !read_bytes(payload.data(), cap, cursor, &nl, sizeof(nl)) ||
                !read_bytes(payload.data(), cap, cursor, &pr, sizeof(pr))) {
                return false;
            }
            std::vector<int32_t> toks(bh.frame_tokens);
            if (!read_bytes(payload.data(), cap, cursor, toks.data(),
                            static_cast<size_t>(bh.frame_tokens) * sizeof(int32_t))) {
                return false;
            }
            if ((hdr.flags & kStepFlagThermalPace) != 0u) {
                (void)read_bytes(payload.data(), cap, cursor, &eng->thermal_state, sizeof(eng->thermal_state));
                if (eng->fabric && eng->init_cfg.world_size > 1u) {
                    gpu_engine::refresh_cluster_thermal_state(eng, true);
                }
            }
            std::vector<WireRowMeta> rows(bh.frame_tokens);
            for (uint32_t i = 0u; i < bh.frame_tokens; ++i) {
                rows[i].slot       = bh.slot;
                rows[i].pos        = bh.start_pos + static_cast<int32_t>(i);
                rows[i].token_id   = toks[i];
                rows[i].parent_row = -1;
            }
            eng->record_probes = (pr != 0u);

            if (gpu && vt && vt->execute_forward) {
                const uint32_t sl    = static_cast<uint32_t>(std::max<int32_t>(0, bh.slot));
                const uint32_t s_pos = static_cast<uint32_t>(std::max<int32_t>(0, bh.start_pos));
                if (!sync_gpu_slot_pages_for_range(eng, gpu, vt, sl, s_pos, s_pos + bh.frame_tokens - 1u)) {
                    return false;
                }
                if (!vt->execute_forward(
                        gpu, eng->rdma_seq, rows.data(), bh.frame_tokens,
                        (hdr.flags & kStepFlagSp16Ep16) != 0u,
                        nl != 0u, pr != 0u, true, eng->last_fwd)) {
                    return false;
                }
                eng->kv_kda.slot_seq_lens[sl] = s_pos + bh.frame_tokens;
                return true;
            }

            return execute_distributed_forward(
                eng->model_cfg, eng->topo, eng->weights, eng->kv_kda,
                eng->fabric.get(), eng->rdma_seq,
                rows.data(), bh.frame_tokens,
                (hdr.flags & kStepFlagSp16Ep16) != 0u,
                nl != 0u, pr != 0u, eng->last_fwd, true);
        }

        case StepOpcode::CMD_DRAFT_DSPARK: {
            uint32_t sl = 0u, max_d = 0u;
            int32_t apos = 0, atok = 0;
            if (!read_bytes(payload.data(), cap, cursor, &sl, sizeof(sl)) ||
                !read_bytes(payload.data(), cap, cursor, &apos, sizeof(apos)) ||
                !read_bytes(payload.data(), cap, cursor, &atok, sizeof(atok)) ||
                !read_bytes(payload.data(), cap, cursor, &max_d, sizeof(max_d))) {
                return false;
            }
            const uint32_t tap_elems = eng->model_cfg.dspark_fusion_in_dim();
            std::vector<bf16_t> taps(tap_elems);
            if (!read_bytes(payload.data(), cap, cursor, taps.data(), tap_elems * sizeof(bf16_t))) {
                return false;
            }
            std::vector<DraftCandidateBranch> dummy_branches;
            if (gpu && vt && vt->run_dspark_draft_gpu) {
                return vt->run_dspark_draft_gpu(
                    gpu, eng->rdma_seq, atok, apos, taps.data(), max_d, dummy_branches);
            }
            DSparkTreePlanner::run_dspark_sharded_rollout(
                eng->model_cfg, eng->weights.dspark, eng->weights.lm_head_vocab_shard.data(),
                eng->init_cfg.rank, eng->init_cfg.world_size,
                eng->fabric.get(), eng->rdma_seq,
                atok, apos, taps.data(), max_d, dummy_branches);
            return true;
        }

        case StepOpcode::CMD_TREE_VERIFY:
        case StepOpcode::CMD_FORWARD_DECODE: {
            uint32_t ntrees = 0u;
            uint8_t nl = 0u, pr = 0u;
            if (!read_bytes(payload.data(), cap, cursor, &ntrees, sizeof(ntrees)) ||
                !read_bytes(payload.data(), cap, cursor, &nl, sizeof(nl)) ||
                !read_bytes(payload.data(), cap, cursor, &pr, sizeof(pr))) {
                return false;
            }
            std::vector<WireTreeCmd> trees(ntrees);
            if (!read_bytes(payload.data(), cap, cursor, trees.data(),
                            static_cast<size_t>(ntrees) * sizeof(WireTreeCmd))) {
                return false;
            }
            std::vector<gpu_engine::GpuVerifyTreeSamplingMeta> metas;
            const bool do_sharded_verify = ((hdr.flags & gpu_engine::kStepFlagGpuShardedVerify) != 0u);
            if (do_sharded_verify) {
                if (!deserialize_gpu_verify_metas(
                        payload.data(), cap, cursor, trees.data(), ntrees,
                        eng->model_cfg.vocab_size, metas)) {
                    return false;
                }
            }
            if ((hdr.flags & kStepFlagThermalPace) != 0u && eng->fabric && eng->init_cfg.world_size > 1u) {
                gpu_engine::refresh_cluster_thermal_state(eng, true);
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
            eng->record_probes = (pr != 0u);

            if (gpu && vt && vt->execute_forward) {
                for (uint32_t t = 0u; t < ntrees; ++t) {
                    const auto& tr = trees[t];
                    const uint32_t sl   = static_cast<uint32_t>(std::max<int32_t>(0, tr.slot));
                    const uint32_t bpos = static_cast<uint32_t>(std::max<int32_t>(0, tr.base_pos));
                    if (!sync_gpu_slot_pages_for_range(
                            eng, gpu, vt, sl, bpos, bpos + std::max<uint16_t>(1u, tr.num_nodes) - 1u)) {
                        return false;
                    }
                }
                if (!vt->execute_forward(
                        gpu, eng->rdma_seq, rows.data(), static_cast<uint32_t>(rows.size()),
                        false, nl != 0u, pr != 0u, false, eng->last_fwd)) {
                    return false;
                }
                if (do_sharded_verify && vt->verify_trees_sharded_gpu) {
                    std::vector<gpu_engine::GpuVerifiedTreeResult> dummy_out(ntrees);
                    if (!vt->verify_trees_sharded_gpu(
                            gpu, eng->rdma_seq, trees.data(), metas.data(), ntrees, dummy_out.data())) {
                        return false;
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
    float local_pair[2]{55.0f, 52.0f};
    poll_local_thermal_sensors_c(local_pair[0], local_pair[1]);

    float max_vrm = local_pair[0];
    float max_gpu = local_pair[1];
    if (reduce_across_fabric && eng->fabric && eng->init_cfg.world_size > 1u) {
        float gathered[S16_DEFAULT_WORLD_SIZE * 2u]{};
        if (eng->fabric->pair_ag16(eng->rdma_seq++, local_pair, sizeof(local_pair), gathered)) {
            for (uint32_t r = 0u; r < eng->init_cfg.world_size && r < S16_DEFAULT_WORLD_SIZE; ++r) {
                if (gathered[r * 2u] > max_vrm) max_vrm = gathered[r * 2u];
                if (gathered[r * 2u + 1u] > max_gpu) max_gpu = gathered[r * 2u + 1u];
            }
        }
    }

    const bool pace_enabled = ((eng->init_cfg.init_flags & S16_INIT_FLAG_VRM_PACE) != 0u);
    eng->thermal_state = ThermalPaceState::compute(
        max_vrm, max_gpu, eng->thermal_state.throttle_level, pace_enabled);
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
        engine::serialize_gpu_verify_metas(
            trees, metas, num_trees, eng->model_cfg.vocab_size, meta_bytes);
        /* Keep total control frame strictly within a single 320 KiB RDMA control slot */
        const size_t est_hdr =
            64u + eng->pending_truncates.size() * (sizeof(CoalescedTruncateItem) + sizeof(WireTreeCmd) + 8u) +
            static_cast<size_t>(num_trees) * sizeof(WireTreeCmd);
        if (est_hdr + meta_bytes.size() > RdmaCtrlRingConfig::kSlotBytes - 8192u) {
            can_use_sharded = false;
            meta_bytes.clear();
        }
    }

    const bool effective_full_logits = need_full_logits || !can_use_sharded;
    const uint8_t nl = effective_full_logits ? 1u : 0u;
    const uint8_t pr = eng->record_probes ? 1u : 0u;

    uint16_t flags = kStepFlagTreeVerify;
    if (can_use_sharded) flags |= kStepFlagGpuShardedVerify;
    if ((eng->init_cfg.init_flags & S16_INIT_FLAG_VRM_PACE) != 0u &&
        ((eng->ctrl_seq & 31ULL) == 0ULL)) {
        flags |= kStepFlagThermalPace;
    }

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

    if ((flags & kStepFlagThermalPace) != 0u && eng->fabric && eng->init_cfg.world_size > 1u) {
        refresh_cluster_thermal_state(eng, true);
    }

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
