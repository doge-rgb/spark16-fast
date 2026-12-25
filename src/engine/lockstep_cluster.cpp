#include "s16_spec_planner.hpp"

#include <chrono>
#include <cstdlib>
#include <cstring>
#include <thread>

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
        eng->kv_kda.commit_tree_truncation(
            eng->model_cfg, eng->init_cfg.world_size, b.item, b.has_tree ? &b.tree : nullptr);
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
        eng->kv_kda.commit_tree_truncation(
            eng->model_cfg, eng->init_cfg.world_size, item, (ht != 0u) ? &tree : nullptr);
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

    /* Allocate 4096B-aligned coherent Direct-MR ring + control slab */
    const size_t max_coll_bytes =
        std::max<size_t>(262144u, static_cast<size_t>(eng->model_cfg.vocab_size) * sizeof(float) * 8u);
    eng->slab_layout = DirectSlabLayout::compute(W, max_coll_bytes);
    if (::posix_memalign(&eng->coherent_slab, 4096u, eng->slab_layout.total_slab_bytes) != 0 ||
        !eng->coherent_slab) {
        return S16_ERR_OOM_UMA_FLOOR;
    }
    std::memset(eng->coherent_slab, 0, eng->slab_layout.total_slab_bytes);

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
    sa.min_avail_ram_bytes = (16ULL << 30); /* >= 16 GiB healthy host margin */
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
        if (worst_ram < eng->init_cfg.uma_free_floor_bytes) {
            return S16_ERR_OOM_UMA_FLOOR;
        }
    }

    eng->startup_digest = fnv1a64_bytes(&eng->startup_agree, sizeof(StartupAgreement));
    eng->thermal_state  = ThermalPaceState::compute(55.0f, 52.0f, 0u, false);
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

    for (s16_engine_s* w : eng->owned_workers) {
        if (w) {
            if (w->fabric) w->fabric->shutdown();
            std::free(w->coherent_slab);
            w->coherent_slab = nullptr;
            delete w;
        }
    }
    eng->owned_workers.clear();

    if (eng->fabric) {
        eng->fabric->shutdown();
        eng->fabric.reset();
    }
    if (eng->coherent_slab) {
        std::free(eng->coherent_slab);
        eng->coherent_slab = nullptr;
    }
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
    return true;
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

    const uint32_t kda_sid = eng->kv_kda.capture_kda_snapshot(slot, false);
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

    eng->kv_kda.reset_slot(slot);
    for (uint32_t pid : local_hit.mla_page_ids) {
        (void)eng->kv_kda.kv_vmm.retain_cow(pid);
        eng->kv_kda.slot_page_tables[slot].push_back(pid);
    }
    eng->kv_kda.slot_seq_lens[slot] = local_hit.matched_tokens;
    (void)eng->kv_kda.restore_kda_snapshot(slot, local_hit.kda_snapshot_id);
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

    std::vector<WireRowMeta> rows(count);
    for (uint32_t i = 0u; i < count; ++i) {
        rows[i].slot       = static_cast<int32_t>(slot);
        rows[i].pos        = start_pos + static_cast<int32_t>(i);
        rows[i].token_id   = toks[i];
        rows[i].parent_row = -1;
    }
    eng->last_active_slot = static_cast<int32_t>(slot);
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
    if (!trees || num_trees == 0u) return false;
    const uint8_t nl = need_full_logits ? 1u : 0u;
    const uint8_t pr = eng->record_probes ? 1u : 0u;

    std::vector<uint8_t> body;
    append_bytes(body, &num_trees, sizeof(num_trees));
    append_bytes(body, &nl, sizeof(nl));
    append_bytes(body, &pr, sizeof(pr));
    append_bytes(body, trees, static_cast<size_t>(num_trees) * sizeof(WireTreeCmd));

    if (!send_ctrl_with_truncates(eng, StepOpcode::CMD_TREE_VERIFY, kStepFlagTreeVerify, num_trees, body)) {
        return false;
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
    return execute_distributed_forward(
        eng->model_cfg, eng->topo, eng->weights, eng->kv_kda,
        eng->fabric.get(), eng->rdma_seq,
        rows.data(), static_cast<uint32_t>(rows.size()),
        false, need_full_logits, eng->record_probes, eng->last_fwd);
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

    const auto op = static_cast<StepOpcode>(hdr.opcode);
    switch (op) {
        case StepOpcode::CMD_NOP:
        case StepOpcode::CMD_TRUNCATE_SLOT:
        case StepOpcode::CMD_HEALTH_PING:
            return true;

        case StepOpcode::CMD_SHUTDOWN:
            eng->shutdown_done.store(true);
            return false;

        case StepOpcode::CMD_RESET_SLOT: {
            uint32_t sl = 0u;
            if (!read_bytes(payload.data(), cap, cursor, &sl, sizeof(sl))) return false;
            eng->kv_kda.reset_slot(sl);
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
            const uint32_t kda_sid = eng->kv_kda.capture_kda_snapshot(sl, false);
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
                eng->kv_kda.reset_slot(sl);
                for (uint32_t pid : hit.mla_page_ids) {
                    (void)eng->kv_kda.kv_vmm.retain_cow(pid);
                    eng->kv_kda.slot_page_tables[sl].push_back(pid);
                }
                eng->kv_kda.slot_seq_lens[sl] = hit.matched_tokens;
                (void)eng->kv_kda.restore_kda_snapshot(sl, hit.kda_snapshot_id);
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
            }
            std::vector<WireRowMeta> rows(bh.frame_tokens);
            for (uint32_t i = 0u; i < bh.frame_tokens; ++i) {
                rows[i].slot       = bh.slot;
                rows[i].pos        = bh.start_pos + static_cast<int32_t>(i);
                rows[i].token_id   = toks[i];
                rows[i].parent_row = -1;
            }
            eng->record_probes = (pr != 0u);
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
