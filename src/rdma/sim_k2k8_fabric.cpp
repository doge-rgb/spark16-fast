/* ============================================================================
 * src/rdma/sim_k2k8_fabric.cpp
 *
 * 16-Rank Multi-Threaded Out-of-Order Multi-QP K_2 □ K_8 RoCEv2 Simulator
 * (`SimulatedK2K8Hub` + `SimulatedK2K8Fabric`).
 *
 * Hardware Semantics Modeled:
 *   - All 16 nodes x 4 virtual ConnectX-7 HCAs (`sw_r0, sw_r1, dr_r0, dr_r1`),
 *     physically enforcing the 256 valid directed K_2 □ K_8 QP channels
 *     (7 intra-switch peers x 2 switch rails + 1 direct DAC partner x 2 direct
 *     rails = 16 QPs/node x 16 nodes = 256 directed QPs; illegal cross-island
 *     switch writes are rejected fail-closed!).
 *   - Strict intra-QP FIFO ordering: payload bytes are written into remote
 *     `HOST_NUMA` slab memory strictly BEFORE the trailing inline 8B `seq` flag
 *     is published via `__ATOMIC_RELEASE` (simulating PCIe posted-write order).
 *   - Randomized inter-QP delivery (`randomize_inter_qp_order = true`) across
 *     asynchronous NIC DMA worker threads to expose any missing acquire/release
 *     fences or dual-rail race conditions under ThreadSanitizer (`-fsanitize=thread`).
 *   - Rail drop fault injection (`inject_drop_on_rail` in 0..3) verifying
 *     bounded watchdog timeout & `RingFaultStatus::kTimeout` latch.
 * ============================================================================ */

#include "s16_roce_td_verbs.hpp"

#include <algorithm>
#include <array>
#include <atomic>
#include <chrono>
#include <condition_variable>
#include <cstddef>
#include <cstdint>
#include <cstring>
#include <deque>
#include <memory>
#include <mutex>
#include <string>
#include <thread>
#include <utility>
#include <vector>

namespace s16 {

class SimulatedK2K8Fabric;

class SimulatedK2K8Hub {
public:
    static constexpr size_t kNumNicDmaThreads = 4u;

    SimulatedK2K8Hub(uint32_t world_size, const SimFabricFaultConfig& fault_cfg)
        : world_size_(std::clamp<uint32_t>(world_size, 1u, kMaxFabricPeers)),
          fault_cfg_(fault_cfg),
          drop_rail_(fault_cfg.inject_drop_on_rail)
    {
        for (size_t t = 0u; t < kNumNicDmaThreads; ++t) {
            const uint64_t seed = 0x9E3779B97F4A7C15ULL ^ (static_cast<uint64_t>(t + 1u) * 0xBF58476D1CE4E5B9ULL);
            nic_workers_.emplace_back([this, seed]() { nic_worker_loop(seed); });
        }
    }

    ~SimulatedK2K8Hub() {
        {
            std::lock_guard<std::mutex> lk(mu_);
            stop_ = true;
        }
        cv_.notify_all();
        startup_cv_.notify_all();
        for (auto& th : nic_workers_) {
            if (th.joinable()) th.join();
        }
    }

    SimulatedK2K8Hub(const SimulatedK2K8Hub&) = delete;
    SimulatedK2K8Hub& operator=(const SimulatedK2K8Hub&) = delete;

    uint32_t world_size() const noexcept { return world_size_; }
    bool supports_pair_sge() const noexcept { return !fault_cfg_.single_send_sge; }
    bool rdma_schedule() const noexcept { return fault_cfg_.rdma_schedule; }

    void set_drop_rail(int32_t rail) noexcept {
        drop_rail_.store(rail, std::memory_order_release);
    }

    bool register_rank(
        uint32_t rank,
        const S16ClusterTopology& topo,
        uint8_t* slab_base,
        size_t slab_bytes,
        const DirectSlabMrInfo& mr_info,
        SimulatedK2K8Fabric* fabric_ptr,
        std::string* out_err)
    {
        if (rank >= world_size_) {
            if (out_err) *out_err = "SimulatedK2K8Hub: rank >= hub world_size";
            return false;
        }
        std::lock_guard<std::mutex> lk(mu_);
        if (ranks_[rank].registered) {
            if (out_err) *out_err = "SimulatedK2K8Hub: duplicate active registration for rank " +
                                    std::to_string(rank);
            return false;
        }
        ranks_[rank].registered = true;
        ranks_[rank].topo       = topo;
        ranks_[rank].slab_base  = slab_base;
        ranks_[rank].slab_bytes = slab_bytes;
        ranks_[rank].mr_info    = mr_info;
        ranks_[rank].fabric     = fabric_ptr;
        cv_.notify_all();
        return true;
    }

    void unregister_rank(uint32_t rank) noexcept {
        if (rank >= kMaxFabricPeers) return;
        std::unique_lock<std::mutex> lk(mu_);
        ranks_[rank].registered = false;

        /* Purge queued WQEs from or to this rank */
        for (uint32_t peer = 0u; peer < kMaxFabricPeers; ++peer) {
            for (uint32_t rl = 0u; rl < kMaxHcaRails; ++rl) {
                qps_[rank][peer][rl].fifo.clear();
                qps_[peer][rank][rl].fifo.clear();
            }
        }
        /* A deferred non-inline read also pins the sender's slab. */
        drain_cv_.wait(lk, [&]() { return active_slab_users_[rank] == 0u; });
        pending_reads_[rank] = 0u;
        ranks_[rank].slab_base  = nullptr;
        ranks_[rank].slab_bytes = 0u;
        ranks_[rank].fabric     = nullptr;
        startup_cv_.notify_all();
    }

    bool finish_tracked_writes(uint32_t rank, uint64_t timeout_ns) {
        std::unique_lock<std::mutex> lk(mu_);
        return drain_cv_.wait_for(lk, std::chrono::nanoseconds(timeout_ns),
                                  [&] { return pending_reads_[rank] == 0u; });
    }

    bool post_chained_write_with_flag(
        uint32_t src_rank,
        uint32_t dst_rank,
        S16HcaRole rail,
        const S16ClusterTopology& topo,
        const uint8_t* src_slab,
        size_t src_slab_bytes,
        size_t local_data_off,
        size_t remote_data_off,
        size_t data_bytes,
        size_t remote_flag_off,
        uint64_t flag_seq_val,
        bool count_traffic,
        std::string* out_err,
        RoceWriteOptions options)
    {
        if (src_rank >= world_size_ || dst_rank >= world_size_ || src_rank == dst_rank) {
            if (out_err) *out_err = "SimulatedK2K8Hub: invalid src/dst rank on QP post";
            return false;
        }
        const size_t span = options.pair_offset ? data_bytes / 2u : data_bytes;
        if (span > src_slab_bytes || local_data_off > src_slab_bytes - span ||
            (options.pair_offset && (!supports_pair_sge() || !span || (data_bytes & 1u) ||
                options.pair_offset > src_slab_bytes - span || static_cast<uint32_t>(rail) >= 2u))) {
            if (out_err) *out_err = "SimulatedK2K8Hub: local TX offset out of Direct-MR bounds";
            return false;
        }

        /* Enforce physical 256-QP K_2 □ K_8 cabling topology when world_size == 16 */
        if (world_size_ == S16_DEFAULT_WORLD_SIZE && topo.world_size == S16_DEFAULT_WORLD_SIZE) {
            const bool is_sw_rail =
                (rail == S16HcaRole::kSwitchRail0 || rail == S16HcaRole::kSwitchRail1);
            if (is_sw_rail) {
                if (topo.entry(src_rank).island_group != topo.entry(dst_rank).island_group) {
                    if (out_err) {
                        *out_err = "SimulatedK2K8Hub: illegal cross-island RDMA write on switch HCA";
                    }
                    return false;
                }
            } else {
                if (topo.entry(src_rank).direct_peer_rank != dst_rank) {
                    if (out_err) {
                        *out_err = "SimulatedK2K8Hub: illegal non-partner RDMA write on direct DAC HCA";
                    }
                    return false;
                }
            }
        }

        /* Fault injection: simulate silent wire/PCIe rail drop */
        const int32_t dropped = drop_rail_.load(std::memory_order_acquire);
        if (dropped >= 0 && static_cast<uint32_t>(dropped) == static_cast<uint32_t>(rail)) {
            dropped_wqes_.fetch_add(1ULL, std::memory_order_relaxed);
            return true;
        }

        SimWqe wqe{};
        wqe.src_rank        = src_rank;
        wqe.dst_rank        = dst_rank;
        wqe.rail            = rail;
        wqe.remote_data_off = remote_data_off;
        wqe.remote_flag_off = remote_flag_off;
        wqe.flag_seq_val    = flag_seq_val;
        wqe.count_traffic   = count_traffic;
        wqe.data_bytes = data_bytes;
        if (fault_cfg_.defer_noninline_reads &&
            (options.pair_offset || data_bytes > S16ClusterTopology::kMaxBlueFlameInlineBytes)) {
            wqe.dma_src = src_slab + local_data_off;
            if (options.pair_offset) wqe.dma_pair = src_slab + options.pair_offset;
            wqe.tracked = options.track_completion;
        } else if (data_bytes > 0u) {
            wqe.payload.resize(data_bytes);
            std::memcpy(wqe.payload.data(), src_slab + local_data_off, span);
            if (options.pair_offset) {
                std::memcpy(wqe.payload.data() + span, src_slab + options.pair_offset, span);
            }
        }

        {
            std::lock_guard<std::mutex> lk(mu_);
            if (stop_) return false;
            if (wqe.dma_src && !ranks_[src_rank].registered) return false;
            if (wqe.tracked) ++pending_reads_[src_rank];
            if (count_traffic && data_bytes && static_cast<uint32_t>(rail) < 2u) {
                ++switch_payload_posts_;
                if (options.pair_offset) ++switch_two_sge_posts_;
            }
            VirtualQp& qp = qps_[src_rank][dst_rank][static_cast<size_t>(rail)];
            qp.fifo.push_back(std::move(wqe));
            if (!qp.in_flight && !qp.queued_in_ready_list) {
                qp.queued_in_ready_list = true;
                ready_qps_.push_back(QpKey{
                    static_cast<uint8_t>(src_rank),
                    static_cast<uint8_t>(dst_rank),
                    static_cast<uint8_t>(rail)});
            }
        }
        cv_.notify_one();
        return true;
    }

    bool exchange_startup_agreements(
        uint32_t caller_rank,
        const StartupAgreement& local_agree,
        StartupAgreement out_all_peers[S16_DEFAULT_WORLD_SIZE],
        std::string* out_err)
    {
        if (caller_rank >= world_size_) {
            if (out_err) *out_err = "SimulatedK2K8Hub: caller_rank out of bounds";
            return false;
        }

        std::unique_lock<std::mutex> lk(mu_);
        const uint64_t gen = startup_gen_;
        startup_buf_[caller_rank] = local_agree;
        startup_arrived_mask_ |= (1ULL << caller_rank);

        const uint64_t full_mask =
            (world_size_ == 64u) ? ~0ULL : ((1ULL << world_size_) - 1ULL);

        if (startup_arrived_mask_ == full_mask) {
            startup_snapshot_ = startup_buf_;
            startup_arrived_mask_ = 0ULL;
            ++startup_gen_;
            startup_cv_.notify_all();
        } else {
            const bool ok = startup_cv_.wait_for(
                lk,
                std::chrono::seconds(30),
                [&]() { return stop_ || startup_gen_ > gen; });
            if (!ok || stop_) {
                if (out_err) *out_err = "SimulatedK2K8Hub: timed out waiting for StartupAgreement barrier";
                return false;
            }
        }

        for (uint32_t r = 0u; r < S16_DEFAULT_WORLD_SIZE; ++r) {
            out_all_peers[r] = (r < world_size_) ? startup_snapshot_[r] : StartupAgreement{};
        }
        lk.unlock();

        for (uint32_t r = 1u; r < world_size_; ++r) {
            if (!verify_startup_agreement(out_all_peers[0], out_all_peers[r], r, out_err)) {
                return false;
            }
        }
        return true;
    }

    SimHubTrafficSnapshot snapshot_traffic() const noexcept;
    void reset_traffic() noexcept;

private:
    struct QpKey {
        uint8_t src;
        uint8_t dst;
        uint8_t rail;
    };

    struct SimWqe {
        uint32_t             src_rank        = 0u;
        uint32_t             dst_rank        = 0u;
        S16HcaRole           rail            = S16HcaRole::kSwitchRail0;
        size_t               remote_data_off = 0u;
        size_t               data_bytes      = 0u;
        const uint8_t*       dma_src         = nullptr;
        const uint8_t*       dma_pair        = nullptr;
        bool                 tracked         = false;
        std::vector<uint8_t> payload{};
        size_t               remote_flag_off = 0u;
        uint64_t             flag_seq_val    = 0ULL;
        bool                 count_traffic   = false;
    };

    struct VirtualQp {
        std::deque<SimWqe> fifo{};
        bool               in_flight            = false;
        bool               queued_in_ready_list = false;
    };

    struct RankRegistration {
        bool                  registered = false;
        S16ClusterTopology    topo{};
        uint8_t*              slab_base  = nullptr;
        size_t                slab_bytes = 0u;
        DirectSlabMrInfo      mr_info{};
        SimulatedK2K8Fabric*  fabric     = nullptr;
    };

    static inline uint64_t splitmix64_next(uint64_t& state) noexcept {
        uint64_t z = (state += 0x9E3779B97F4A7C15ULL);
        z = (z ^ (z >> 30u)) * 0xBF58476D1CE4E5B9ULL;
        z = (z ^ (z >> 27u)) * 0x94D049BB133111EBULL;
        return z ^ (z >> 31u);
    }

    void nic_worker_loop(uint64_t rng_seed) noexcept;

    uint32_t              world_size_ = S16_DEFAULT_WORLD_SIZE;
    SimFabricFaultConfig  fault_cfg_{};
    std::atomic<int32_t>  drop_rail_{-1};

    mutable std::mutex      mu_;
    std::condition_variable cv_;
    std::condition_variable drain_cv_;
    bool                    stop_ = false;

    std::array<RankRegistration, kMaxFabricPeers> ranks_{};
    std::array<uint32_t, kMaxFabricPeers>         active_slab_users_{};
    std::array<uint32_t, kMaxFabricPeers>         pending_reads_{};
    uint64_t switch_payload_posts_ = 0u;
    uint64_t switch_two_sge_posts_ = 0u;
    VirtualQp qps_[kMaxFabricPeers][kMaxFabricPeers][kMaxHcaRails]{};
    std::vector<QpKey> ready_qps_{};

    /* StartupAgreement barrier state */
    std::condition_variable                        startup_cv_;
    uint64_t                                       startup_gen_          = 0ULL;
    uint64_t                                       startup_arrived_mask_ = 0ULL;
    std::array<StartupAgreement, kMaxFabricPeers>  startup_buf_{};
    std::array<StartupAgreement, kMaxFabricPeers>  startup_snapshot_{};

    std::atomic<uint64_t>     ooo_deliveries_{0ULL};
    std::atomic<uint64_t>     dropped_wqes_{0ULL};
    std::vector<std::thread>  nic_workers_{};
};

class SimulatedK2K8Fabric final : public K2K8BaseFabric {
public:
    explicit SimulatedK2K8Fabric(std::shared_ptr<SimulatedK2K8Hub> hub) noexcept
        : hub_(std::move(hub)) {}

    ~SimulatedK2K8Fabric() override {
        shutdown();
    }

    bool init(
        const S16ClusterTopology& topo,
        uint32_t my_rank,
        void* coherent_slab_base,
        const DirectSlabLayout& layout,
        const AdaptiveProxyNapConfig& nap_cfg,
        std::string* out_err) override
    {
        shutdown();
        if (!hub_) {
            if (out_err) *out_err = "SimulatedK2K8Fabric: null SimulatedK2K8Hub";
            return false;
        }
        if (topo.world_size != hub_->world_size()) {
            if (out_err) {
                *out_err = "SimulatedK2K8Fabric: topo.world_size (" +
                           std::to_string(topo.world_size) + ") != hub->world_size() (" +
                           std::to_string(hub_->world_size()) + ")";
            }
            return false;
        }
        if (!init_base_slab_state(topo, my_rank, coherent_slab_base, layout, nap_cfg, out_err,
                                  hub_->rdma_schedule())) {
            return false;
        }
        switch_pair_sge_ = hub_->supports_pair_sge();
        /* Use generous 60.0s watchdog default on host CPU simulation so heavy parallel
         * `make -j8` + TSan oversubscription never falsely trips timeout on healthy runs;
         * explicit rail-drop fault tests override `ring_control()->fault.timeout_ns`. */
        ring_ctrl_->fault.timeout_ns = 60000000000ULL;

        /* Assign deterministic simulated 4-HCA rkeys (`sw_r0, sw_r1, dr_r0, dr_r1`) */
        local_mr_info_.rkey_sw[0] = 0x51600000u | (my_rank << 4u) | 0u;
        local_mr_info_.rkey_sw[1] = 0x51600000u | (my_rank << 4u) | 1u;
        local_mr_info_.rkey_dr[0] = 0x51600000u | (my_rank << 4u) | 2u;
        local_mr_info_.rkey_dr[1] = 0x51600000u | (my_rank << 4u) | 3u;

        if (!hub_->register_rank(
                my_rank, topo_, slab_base_, layout_.total_slab_bytes, local_mr_info_, this, out_err)) {
            base_ready_.store(false, std::memory_order_release);
            return false;
        }
        registered_in_hub_ = true;
        start_proxy_thread();
        return true;
    }

    void shutdown() noexcept override {
        stop_proxy_thread();
        if (registered_in_hub_ && hub_) {
            hub_->unregister_rank(my_rank_);
            registered_in_hub_ = false;
        }
        base_ready_.store(false, std::memory_order_release);
    }

    bool exchange_startup_agreements(
        const StartupAgreement& local_agree,
        StartupAgreement out_all_peers[S16_DEFAULT_WORLD_SIZE],
        std::string* out_err) override
    {
        if (!hub_ || !registered_in_hub_) {
            if (out_err) *out_err = "SimulatedK2K8Fabric: not initialized";
            return false;
        }
        return hub_->exchange_startup_agreements(my_rank_, local_agree, out_all_peers, out_err);
    }

    void record_hub_rx_bytes(S16HcaRole rail, size_t nbytes) noexcept {
        note_rx_accounting(rail, nbytes);
    }

protected:
    bool transport_finish_tracked_writes() noexcept override {
        const auto timeout = __atomic_load_n(&ring_ctrl_->fault.timeout_ns, __ATOMIC_RELAXED);
        if (hub_->finish_tracked_writes(my_rank_, timeout ? timeout : kDefaultRingTimeoutNs)) return true;
        latch_fault(RingFaultStatus::kTimeout, my_rank_, S16HcaRole::kSwitchRail0, wire_op_seq_);
        return false;
    }

    bool transport_post_write_with_flag(
        uint32_t dst_rank,
        S16HcaRole rail,
        size_t local_data_off,
        size_t remote_data_off,
        size_t data_bytes,
        size_t remote_flag_off,
        uint64_t flag_seq_val,
        bool count_payload_traffic,
        std::string* out_err,
        RoceWriteOptions options) override
    {
        if (!hub_ || !registered_in_hub_) {
            if (out_err) *out_err = "SimulatedK2K8Fabric: transport not active";
            return false;
        }
        const bool ok = hub_->post_chained_write_with_flag(
            my_rank_,
            dst_rank,
            rail,
            topo_,
            slab_base_,
            layout_.total_slab_bytes,
            local_data_off,
            remote_data_off,
            data_bytes,
            remote_flag_off,
            flag_seq_val,
            count_payload_traffic,
            out_err,
            options);
        if (ok && count_payload_traffic && data_bytes > 0u) {
            note_tx_accounting(rail, data_bytes, !options.pair_offset);
        }
        return ok;
    }

private:
    std::shared_ptr<SimulatedK2K8Hub> hub_;
    bool                              registered_in_hub_ = false;
};

void SimulatedK2K8Hub::nic_worker_loop(uint64_t rng_seed) noexcept {
    uint64_t rng = rng_seed;

    while (true) {
        /* If randomizing inter-QP order, brief yield every 4th WQE lets dual-rail
         * posts (`rail0` + `rail1`) coalesce in `ready_qps_` so `rail1` frequently
         * delivers ahead of `rail0` under TSan! */
        if (fault_cfg_.randomize_inter_qp_order && ((splitmix64_next(rng) & 3ULL) == 0ULL)) {
            std::this_thread::yield();
        }

        SimWqe wqe{};
        QpKey chosen{};
        uint8_t* dst_slab = nullptr;
        size_t dst_slab_bytes = 0u;
        SimulatedK2K8Fabric* dst_fabric = nullptr;
        bool found = false;

        {
            std::unique_lock<std::mutex> lk(mu_);
            while (!stop_) {
                /* Collect indices in `ready_qps_` whose destination rank is registered */
                size_t eligible_cnt = 0u;
                size_t first_eligible = 0u;
                for (size_t i = 0u; i < ready_qps_.size(); ++i) {
                    const QpKey k = ready_qps_[i];
                    VirtualQp& q = qps_[k.src][k.dst][k.rail];
                    if (!q.in_flight && !q.fifo.empty() && ranks_[k.dst].registered) {
                        if (eligible_cnt == 0u) first_eligible = i;
                        ++eligible_cnt;
                    }
                }

                if (eligible_cnt > 0u) {
                    size_t pick_pos = first_eligible;
                    if (fault_cfg_.randomize_inter_qp_order && eligible_cnt > 1u) {
                        size_t target_k = static_cast<size_t>(splitmix64_next(rng) % eligible_cnt);
                        if (target_k > 0u) {
                            ooo_deliveries_.fetch_add(1ULL, std::memory_order_relaxed);
                        }
                        for (size_t i = 0u; i < ready_qps_.size(); ++i) {
                            const QpKey k = ready_qps_[i];
                            VirtualQp& q = qps_[k.src][k.dst][k.rail];
                            if (!q.in_flight && !q.fifo.empty() && ranks_[k.dst].registered) {
                                if (target_k == 0u) {
                                    pick_pos = i;
                                    break;
                                }
                                --target_k;
                            }
                        }
                    }

                    chosen = ready_qps_[pick_pos];
                    ready_qps_[pick_pos] = ready_qps_.back();
                    ready_qps_.pop_back();

                    VirtualQp& qp = qps_[chosen.src][chosen.dst][chosen.rail];
                    qp.queued_in_ready_list = false;
                    qp.in_flight = true;
                    wqe = std::move(qp.fifo.front());
                    qp.fifo.pop_front();

                    dst_slab       = ranks_[chosen.dst].slab_base;
                    dst_slab_bytes = ranks_[chosen.dst].slab_bytes;
                    dst_fabric     = ranks_[chosen.dst].fabric;
                    ++active_slab_users_[chosen.dst];
                    if (wqe.dma_src) ++active_slab_users_[chosen.src];
                    found = true;
                    break;
                }

                cv_.wait_for(lk, std::chrono::milliseconds(5));
            }
            if (stop_ && !found) {
                return;
            }
        }

        if (fault_cfg_.synthetic_delay_us > 0u) {
            AdaptiveIdleNapController::sleep_us(fault_cfg_.synthetic_delay_us);
        }

        /* Execute PCIe posted-write-ordered RDMA WRITE:
         *   1. Plain DMA write of payload bytes into destination coherent slab.
         *   2. Outer-shareable barrier + __ATOMIC_RELEASE write of 8B inline seq flag. */
        if (dst_slab != nullptr) {
            const bool data_ok = !wqe.data_bytes || wqe.remote_data_off + wqe.data_bytes <= dst_slab_bytes;
            const bool flag_ok =
                (wqe.remote_flag_off + sizeof(uint64_t) <= dst_slab_bytes) &&
                ((reinterpret_cast<uintptr_t>(dst_slab + wqe.remote_flag_off) % alignof(uint64_t)) == 0u);

            if (data_ok && flag_ok) {
                if (wqe.dma_pair) {
                    const size_t half = wqe.data_bytes / 2u;
                    std::memcpy(dst_slab + wqe.remote_data_off, wqe.dma_src, half);
                    std::memcpy(dst_slab + wqe.remote_data_off + half, wqe.dma_pair, half);
                } else if (wqe.data_bytes) {
                    std::memcpy(
                        dst_slab + wqe.remote_data_off,
                        wqe.dma_src ? wqe.dma_src : wqe.payload.data(),
                        wqe.data_bytes);
                }
                if (wqe.count_traffic && wqe.data_bytes && dst_fabric != nullptr) {
                    dst_fabric->record_hub_rx_bytes(wqe.rail, wqe.data_bytes);
                }
                s16_host_osh_barrier();
                uint64_t* remote_flag_ptr =
                    reinterpret_cast<uint64_t*>(dst_slab + wqe.remote_flag_off);
                __atomic_store_n(remote_flag_ptr, wqe.flag_seq_val, __ATOMIC_RELEASE);
            }
        }

        {
            std::lock_guard<std::mutex> lk(mu_);
            VirtualQp& qp = qps_[chosen.src][chosen.dst][chosen.rail];
            qp.in_flight = false;
            if (!qp.fifo.empty() && !qp.queued_in_ready_list) {
                qp.queued_in_ready_list = true;
                ready_qps_.push_back(chosen);
                cv_.notify_one();
            }
            const bool src_idle = wqe.dma_src && --active_slab_users_[chosen.src] == 0u;
            const bool sent = wqe.tracked && --pending_reads_[chosen.src] == 0u;
            if (--active_slab_users_[chosen.dst] == 0u || src_idle || sent) {
                drain_cv_.notify_all();
            }
        }
    }
}

SimHubTrafficSnapshot SimulatedK2K8Hub::snapshot_traffic() const noexcept {
    SimHubTrafficSnapshot snap{};
    snap.out_of_order_deliveries = ooo_deliveries_.load(std::memory_order_relaxed);
    snap.dropped_rail_wqes       = dropped_wqes_.load(std::memory_order_relaxed);

    std::lock_guard<std::mutex> lk(mu_);
    snap.switch_payload_posts = switch_payload_posts_;
    snap.switch_two_sge_posts = switch_two_sge_posts_;
    for (uint32_t r = 0u; r < world_size_; ++r) {
        if (ranks_[r].registered && ranks_[r].fabric != nullptr) {
            const auto* f = ranks_[r].fabric;
            snap.total_tx_bytes        += f->total_tx_bytes();
            snap.total_rx_bytes        += f->total_rx_bytes();
            snap.intra_switch_tx_bytes += f->intra_switch_tx_bytes();
            snap.cross_island_tx_bytes += f->cross_island_tx_bytes();
            snap.inline_blueflame_posts+= f->inline_blueflame_posts();
            snap.dual_rail_striped_ops += f->dual_rail_striped_ops();
            snap.xor_7phase_schedules  += f->xor_7phase_schedules();
        }
    }
    return snap;
}

void SimulatedK2K8Hub::reset_traffic() noexcept {
    ooo_deliveries_.store(0ULL, std::memory_order_relaxed);
    dropped_wqes_.store(0ULL, std::memory_order_relaxed);
    std::lock_guard<std::mutex> lk(mu_);
    switch_payload_posts_ = 0u;
    switch_two_sge_posts_ = 0u;
    for (uint32_t r = 0u; r < world_size_; ++r) {
        if (ranks_[r].registered && ranks_[r].fabric != nullptr) {
            ranks_[r].fabric->reset_local_traffic_counters();
        }
    }
}

SimHubTrafficSnapshot query_simulated_hub_traffic(const SimulatedK2K8Hub& hub) noexcept {
    return hub.snapshot_traffic();
}

void reset_simulated_hub_traffic(SimulatedK2K8Hub& hub) noexcept {
    hub.reset_traffic();
}

void set_simulated_hub_drop_rail(SimulatedK2K8Hub& hub, int32_t drop_rail) noexcept {
    hub.set_drop_rail(drop_rail);
}

std::shared_ptr<SimulatedK2K8Hub> create_simulated_k2k8_hub(
    uint32_t world_size,
    const SimFabricFaultConfig& fault_cfg)
{
    return std::make_shared<SimulatedK2K8Hub>(world_size, fault_cfg);
}

std::unique_ptr<S16Fabric> create_simulated_k2k8_fabric(
    std::shared_ptr<SimulatedK2K8Hub> hub)
{
    return std::make_unique<SimulatedK2K8Fabric>(std::move(hub));
}

} // namespace s16
