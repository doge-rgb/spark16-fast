#ifndef S16_ROCE_TD_VERBS_HPP_
#define S16_ROCE_TD_VERBS_HPP_

/* ============================================================================
 * include/s16_roce_td_verbs.hpp
 *
 * Lockless RoCEv2 Thread-Domain Extended Verbs (`ibv_alloc_td` + `ibv_qp_ex`),
 * Strict Reverse-Order `mlx5` Teardown, BlueFlame Inline Probing, Grace ARM64
 * Adaptive Idle Proxy Nap & CPU Affinity, Wired 8-Neighbor K2xK8 TCP Bootstrap,
 * and Shared K_2 □ K_8 Collective Transport Engine.
 *
 * Portability:
 *   - Compiles cleanly on macOS / non-ibverbs hosts (`Apple clang++ -std=c++20
 *     -Wall -Wextra -Werror -pedantic`, ASan/UBSan, TSan) so 100% of TD verbs
 *     fallback state machines, teardown ordering, wired bootstrap framing, and
 *     16-rank multi-QP collectives are verified without NIC hardware.
 *   - Activates full Linux `rdma-core` 50.0 ConnectX-7 4-HCA RoCEv2 verbs when
 *     compiled with `-DS16_HAS_IBVERBS=1` (`<infiniband/verbs.h>`).
 * ============================================================================ */

#include <algorithm>
#include <array>
#include <atomic>
#include <cerrno>
#include <chrono>
#include <condition_variable>
#include <cstddef>
#include <cstdint>
#include <cstdlib>
#include <cstring>
#include <ctime>
#include <iterator>
#include <memory>
#include <mutex>
#include <string>
#include <string_view>
#include <thread>
#include <vector>

#if defined(__linux__) || defined(__APPLE__)
#include <time.h>
#endif

#if defined(S16_HAS_IBVERBS)
#include <infiniband/verbs.h>
#endif

#include "s16_config.h"
#include "s16_ctrl_wire.hpp"
#include "s16_rdma.hpp"
#include "s16_topo.hpp"
#include "s16_types.hpp"

namespace s16 {

/* ============================================================================
 * 1. Grace ARM64 Memory Barriers, Spin Hints, Monotonic Clock & CPU Pinning
 * ============================================================================ */

inline void s16_host_osh_barrier() noexcept {
#if defined(__aarch64__)
    asm volatile("dmb osh" ::: "memory");
#else
    std::atomic_thread_fence(std::memory_order_seq_cst);
#endif
}

inline void s16_cpu_spin_pause() noexcept {
#if defined(__aarch64__)
    asm volatile("yield" ::: "memory");
#elif defined(__x86_64__) || defined(_M_X64)
    __builtin_ia32_pause();
#else
    std::atomic_signal_fence(std::memory_order_seq_cst);
#endif
}

inline uint64_t s16_steady_now_ns() noexcept {
    const auto now = std::chrono::steady_clock::now().time_since_epoch();
    return static_cast<uint64_t>(
        std::chrono::duration_cast<std::chrono::nanoseconds>(now).count());
}

/* Parses proxy CPU core spec:
 *   - Integer core ID in [0..4095] (e.g. "5" = Cortex-X925, "15" = Cortex-X925, "4" = Cortex-A725)
 *   - "a725" / "A725" / "thermal" / "auto" -> Cortex-A725 core 4
 *   - "x925_sw" -> Cortex-X925 core 8
 *   - "x925_ctrl" -> Cortex-X925 core 6
 *   - "x925_dr" -> Cortex-X925 core 15
 *   - Empty / negative / invalid -> -1 (unpinned) */
inline int32_t parse_proxy_cpu_spec(const char* spec) noexcept {
    if (spec == nullptr || spec[0] == '\0') return -1;
    if (std::strcmp(spec, "a725") == 0 || std::strcmp(spec, "A725") == 0 ||
        std::strcmp(spec, "thermal") == 0 || std::strcmp(spec, "auto") == 0 ||
        std::strcmp(spec, "AUTO") == 0) {
        return static_cast<int32_t>(Gb10CpuAffinity::kDefaultA725ThermalProxyCpu);
    }
    if (std::strcmp(spec, "x925_sw") == 0) {
        return static_cast<int32_t>(Gb10CpuAffinity::kDefaultX925SwitchProxyCpu);
    }
    if (std::strcmp(spec, "x925_ctrl") == 0) {
        return static_cast<int32_t>(Gb10CpuAffinity::kDefaultX925CtrlWorkerCpu);
    }
    if (std::strcmp(spec, "x925_dr") == 0) {
        return static_cast<int32_t>(Gb10CpuAffinity::kDefaultX925DirectProxyCpu);
    }
    char* end = nullptr;
    const long val = std::strtol(spec, &end, 10);
    if (end == spec || *end != '\0' || val < 0L || val >= 4096L) return -1;
    return static_cast<int32_t>(val);
}

inline AdaptiveProxyNapConfig resolve_proxy_nap_config_env(
    const AdaptiveProxyNapConfig& base = {}) noexcept
{
    AdaptiveProxyNapConfig cfg = base;
    if (const char* sw = std::getenv("S16_RDMA_SW_PROXY_CPU"); sw && sw[0] != '\0') {
        const int32_t parsed = parse_proxy_cpu_spec(sw);
        if (parsed >= 0) cfg.sw_proxy_cpu = parsed;
    } else if (const char* any = std::getenv("S16_RDMA_PROXY_CPU"); any && any[0] != '\0') {
        const int32_t parsed = parse_proxy_cpu_spec(any);
        if (parsed >= 0) cfg.sw_proxy_cpu = parsed;
    }
    if (const char* dr = std::getenv("S16_RDMA_DR_PROXY_CPU"); dr && dr[0] != '\0') {
        const int32_t parsed = parse_proxy_cpu_spec(dr);
        if (parsed >= 0) cfg.dr_proxy_cpu = parsed;
    }
    if (const char* spin_ms = std::getenv("S16_ROCE_HOT_SPIN_MS"); spin_ms && spin_ms[0] != '\0') {
        char* end = nullptr;
        const long v = std::strtol(spin_ms, &end, 10);
        if (end != spin_ms && *end == '\0' && v >= 0L && v <= 10000L) {
            cfg.hot_spin_ms = static_cast<uint32_t>(v);
        }
    }
    if (const char* l_us = std::getenv("S16_ROCE_LIGHT_NAP_US"); l_us && l_us[0] != '\0') {
        char* end = nullptr;
        const long v = std::strtol(l_us, &end, 10);
        if (end != l_us && *end == '\0' && v >= 0L && v <= 50000L) {
            cfg.light_nap_us = static_cast<uint32_t>(v);
        }
    }
    if (const char* d_us = std::getenv("S16_ROCE_DEEP_NAP_US"); d_us && d_us[0] != '\0') {
        char* end = nullptr;
        const long v = std::strtol(d_us, &end, 10);
        if (end != d_us && *end == '\0' && v >= 0L && v <= 100000L) {
            cfg.deep_nap_us = static_cast<uint32_t>(v);
        }
    }
    return cfg;
}

/* Pins calling thread to logical CPU `cpu_id` on Linux; safe no-op validation on Darwin */
bool pin_current_thread_to_cpu(int32_t cpu_id) noexcept;

/* ============================================================================
 * 2. Adaptive Idle Proxy Nap State Machine (`50 ms` Spin -> `50 us` -> `1000 us`)
 * ============================================================================ */

enum class ProxyNapPhase : uint8_t {
    kHotSpin  = 0u, /* 0 .. hot_spin_ms (50 ms): 0 ns wakeup penalty */
    kLightNap = 1u, /* hot_spin_ms .. deep_idle_ms (50 ms .. 2000 ms): 50 us nap */
    kDeepNap  = 2u  /* >= deep_idle_ms (>= 2000 ms): 1000 us cool-idle nap */
};

class AdaptiveIdleNapController {
public:
    explicit AdaptiveIdleNapController(
        const AdaptiveProxyNapConfig& cfg = {},
        uint64_t init_now_ns = 0ULL) noexcept
        : cfg_(cfg), last_activity_ns_(init_now_ns) {}

    void reset(uint64_t now_ns) noexcept {
        last_activity_ns_ = now_ns;
        phase_            = ProxyNapPhase::kHotSpin;
        consecutive_naps_ = 0ULL;
    }

    void note_activity(uint64_t now_ns) noexcept {
        if (phase_ != ProxyNapPhase::kHotSpin) {
            ++wakeups_from_nap_;
        }
        last_activity_ns_ = now_ns;
        phase_            = ProxyNapPhase::kHotSpin;
        consecutive_naps_ = 0ULL;
    }

    /* Returns 0 us while in hot spin or while sends are still in flight on CQ */
    uint32_t evaluate_sleep_us(uint64_t now_ns, uint32_t pending_sends = 0u) noexcept {
        if (pending_sends > 0u) {
            phase_ = ProxyNapPhase::kHotSpin;
            return 0u;
        }
        if (now_ns <= last_activity_ns_) {
            last_activity_ns_ = now_ns;
            phase_ = ProxyNapPhase::kHotSpin;
            return 0u;
        }
        const uint64_t idle_ns = now_ns - last_activity_ns_;
        const uint64_t hot_ns  = static_cast<uint64_t>(cfg_.hot_spin_ms) * 1000000ULL;
        const uint64_t deep_ns = static_cast<uint64_t>(cfg_.deep_idle_ms) * 1000000ULL;

        if (idle_ns < hot_ns) {
            phase_ = ProxyNapPhase::kHotSpin;
            return 0u;
        }
        ++consecutive_naps_;
        ++total_naps_;
        if (idle_ns >= deep_ns && cfg_.deep_nap_us > 0u) {
            phase_ = ProxyNapPhase::kDeepNap;
            return cfg_.deep_nap_us;
        }
        phase_ = ProxyNapPhase::kLightNap;
        return cfg_.light_nap_us;
    }

    static void sleep_us(uint32_t us) noexcept {
        if (us == 0u) {
            s16_cpu_spin_pause();
            return;
        }
#if defined(__linux__) || defined(__APPLE__)
        struct timespec req{};
        req.tv_sec  = static_cast<time_t>(us / 1000000u);
        req.tv_nsec = static_cast<long>((us % 1000000u) * 1000u);
        (void)::nanosleep(&req, nullptr);
#else
        std::this_thread::sleep_for(std::chrono::microseconds(us));
#endif
    }

    ProxyNapPhase phase() const noexcept { return phase_; }
    uint64_t total_naps() const noexcept { return total_naps_; }
    uint64_t consecutive_naps() const noexcept { return consecutive_naps_; }
    uint64_t wakeups_from_nap() const noexcept { return wakeups_from_nap_; }
    const AdaptiveProxyNapConfig& config() const noexcept { return cfg_; }

private:
    AdaptiveProxyNapConfig cfg_{};
    uint64_t               last_activity_ns_ = 0ULL;
    ProxyNapPhase          phase_            = ProxyNapPhase::kHotSpin;
    uint64_t               consecutive_naps_ = 0ULL;
    uint64_t               total_naps_       = 0ULL;
    uint64_t               wakeups_from_nap_ = 0ULL;
};

/* ============================================================================
 * 3. RoCEv2 GID / MTU / Subnet Policy Helpers
 * ============================================================================ */

/* Resolves active RoCEv2 QP path MTU:
 *   Defaults to topo.path_mtu (IBV_MTU_1024 for 1500B Ethernet CRS804 bridge),
 *   with explicit S16_IBV_PATH_MTU={4096,2048,1024,512,256} environment override. */
inline S16IbvMtu resolve_roce_path_mtu(const S16ClusterTopology& topo) noexcept {
    if (const char* env = std::getenv("S16_IBV_PATH_MTU"); env && env[0] != '\0') {
        const long v = std::strtol(env, nullptr, 10);
        if (v == 4096L) return S16IbvMtu::kMtu4096;
        if (v == 2048L) return S16IbvMtu::kMtu2048;
        if (v == 1024L) return S16IbvMtu::kMtu1024;
        if (v == 512L)  return S16IbvMtu::kMtu512;
        if (v == 256L)  return S16IbvMtu::kMtu256;
    }
    return topo.path_mtu;
}

/* Validates sysfs `/sys/class/infiniband/<hca>/ports/1/gid_attrs/types/3` content == "RoCE v2" */
inline bool is_roce_v2_gid_type_string(std::string_view raw_sysfs_text) noexcept {
    while (!raw_sysfs_text.empty() &&
           (raw_sysfs_text.front() == ' ' || raw_sysfs_text.front() == '\t')) {
        raw_sysfs_text.remove_prefix(1u);
    }
    while (!raw_sysfs_text.empty() &&
           (raw_sysfs_text.back() == '\n' || raw_sysfs_text.back() == '\r' ||
            raw_sysfs_text.back() == ' '  || raw_sysfs_text.back() == '\t')) {
        raw_sysfs_text.remove_suffix(1u);
    }
    return raw_sysfs_text == "RoCE v2";
}

/* Strips "/24" CIDR suffix from logical HCA IPv4 string, e.g. "198.18.11.18/24" -> "198.18.11.18" */
inline std::string strip_ipv4_cidr_prefix(const char* ipv4_cidr) {
    if (!ipv4_cidr) return {};
    std::string s(ipv4_cidr);
    const size_t slash = s.find('/');
    if (slash != std::string::npos) {
        s.resize(slash);
    }
    return s;
}

/* ============================================================================
 * 4. Lockless Thread-Domain Extended Verbs Engine (`RoceTdContextT<Ops>` &
 *    `RoceHcaDomainT<Ops>`)
 *
 * Enforces:
 *   - Probe ConnectX-7 `max_inline_data` and honor each QP's actual grant.
 *   - Single-owner `ibv_alloc_td` + `ibv_alloc_parent_domain` + `ibv_create_qp_ex`
 *     (`ibv_qp_to_qp_ex`), with automatic `EOPNOTSUPP` / `ENOSYS` fallback to
 *     legacy `ibv_create_qp` / `ibv_post_send`.
 *   - Single-doorbell chained `[RDMA_WRITE(payload), RDMA_WRITE(8B seq)]`.
 *   - Strict reverse-order teardown:
 *       `qp -> mr -> cq -> parent_pd -> td -> base_pd -> ctx`
 *     preventing `mlx5` `EBUSY` resource-leak errors.
 * ============================================================================ */

inline constexpr std::array<uint32_t, 4> kBlueFlameInlineProbeOrder = {
    S16ClusterTopology::kMaxBlueFlameInlineBytes, 256u, 64u, 0u
};
inline constexpr uint32_t kRoceMinInlineBytes       = 0u;
inline constexpr uint32_t kRoceDefaultSendWrDepth   = 128u;
inline constexpr uint32_t kRoceDefaultRecvWrDepth   = 4u;
inline constexpr uint32_t kRoceDefaultCqEntries     = 256u;
inline constexpr uint32_t kRoceDefaultEnomemRetries = 64u;

// Keep the first failed completion intact even when a CQ serves several QPs.
struct RoceWcError {
    uint32_t status = 0u;
    uint32_t vendor_err = 0u;
    uint64_t wr_id = 0u;
    uint32_t qp_num = 0u;
};

template <typename Wc>
inline int roce_check_wc_batch(const Wc* wcs, int n, RoceWcError& error) noexcept {
    if (n < 0) {
        error = {UINT32_MAX, 0xFFFFu, 0u, 0u}; // Poll failed without a WC.
        return -1;
    }
    for (int i = 0; i < n; ++i) {
        const auto& wc = wcs[i];
        if (wc.status != 0) {
            error = {static_cast<uint32_t>(wc.status), wc.vendor_err, wc.wr_id, wc.qp_num};
            return -1;
        }
    }
    return n;
}

// Legacy post_send can accept the payload and reject just the flag. WRs
// live on the stack, so retain the failed WR's position across CQ drains.
struct RoceLegacyRetry {
    bool flag_only = false;

    template <typename Wr, typename Post>
    int post(Wr* head, Wr* flag, const Post& issue) noexcept {
        Wr* first = flag_only ? flag : head;
        Wr* bad_wr = nullptr;
        const int rc = issue(first, &bad_wr);
        if (rc == ENOMEM) {
            if (bad_wr != first && bad_wr != flag) return EIO;
            flag_only = bad_wr == flag;
        }
        return rc;
    }
};

inline constexpr bool roce_should_inline(size_t nbytes, uint32_t max_inline_data) noexcept {
    // mlx5 may return a larger SEND grant than the requested inline size.
    return nbytes > 0u && nbytes <= std::min<uint32_t>(
        max_inline_data, S16ClusterTopology::kMaxBlueFlameInlineBytes);
}

enum class RoceTdFallbackReason : uint8_t {
    kNone            = 0u,
    kDisabledByEnv   = 1u,
    kTdUnsupported   = 2u,
    kParentPdFailed  = 3u,
    kQpExUnsupported = 4u
};

struct RoceQpInitConfig {
    uint32_t max_send_wr        = kRoceDefaultSendWrDepth;
    uint32_t max_recv_wr        = kRoceDefaultRecvWrDepth;
    uint32_t max_send_sge       = 2u;
    uint32_t max_recv_sge       = 1u;
    uint32_t preferred_inline   = kBlueFlameInlineProbeOrder.front();
    uint32_t min_inline         = kRoceMinInlineBytes;
    bool     sq_sig_all         = false;
    bool     enable_rdma_write  = true;
    bool     enable_write_imm   = true;
    bool     enable_send_imm    = true;
    uint32_t max_enomem_retries = kRoceDefaultEnomemRetries;
};

struct RoceChainedWriteFlagReq {
    uint64_t local_data_addr  = 0ULL;
    // If nonzero, the two addresses supply equal halves of data_bytes
    // from the same registered slab. One data WR still precedes the flag.
    uint64_t local_pair_addr  = 0ULL;
    uint32_t local_data_lkey  = 0u;
    uint64_t remote_data_addr = 0ULL;
    size_t   data_bytes       = 0u;
    uint64_t remote_flag_addr = 0ULL;
    uint64_t flag_seq_val     = 0ULL;
    // On QPs without 8-byte inline support, use one registered source
    // cell per locked rail and wait for its signaled send before reuse.
    uint64_t* flag_source     = nullptr;
    uint32_t remote_rkey      = 0u;
    uint64_t wr_id            = 0ULL;
    bool     signal_flag      = true;
};

struct RoceDomainStats {
    bool                 td_active           = false;
    RoceTdFallbackReason fallback_reason     = RoceTdFallbackReason::kNone;
    uint32_t             probed_inline_bytes = 0u;
    uint64_t             posts_td_ex         = 0ULL;
    uint64_t             posts_legacy        = 0ULL;
    uint64_t             inline_payloads     = 0ULL;
    uint64_t             enomem_retries      = 0ULL;
    uint64_t             cq_reaped           = 0ULL;
    uint64_t             post_failures       = 0ULL;
};

template <typename Ops>
class RoceHcaDomainT {
public:
    using ContextPtr = typename Ops::ContextPtr;
    using PdPtr      = typename Ops::PdPtr;
    using TdPtr      = typename Ops::TdPtr;
    using CqPtr      = typename Ops::CqPtr;
    using MrPtr      = typename Ops::MrPtr;
    using QpPtr      = typename Ops::QpPtr;
    using QpExPtr    = typename Ops::QpExPtr;

    struct PeerQpSlot {
        uint32_t peer_rank       = 0u;
        QpPtr    qp              = nullptr;
        QpExPtr  qp_ex           = nullptr;
        uint32_t max_inline_data = 0u;
        uint32_t max_send_sge    = 0u;
        bool     uses_qp_ex      = false;
    };

    RoceHcaDomainT() noexcept = default;
    explicit RoceHcaDomainT(Ops ops) noexcept : ops_(std::move(ops)) {}

    ~RoceHcaDomainT() {
        teardown_reverse_order();
    }

    RoceHcaDomainT(const RoceHcaDomainT&) = delete;
    RoceHcaDomainT& operator=(const RoceHcaDomainT&) = delete;
    RoceHcaDomainT(RoceHcaDomainT&&) noexcept = default;
    RoceHcaDomainT& operator=(RoceHcaDomainT&&) noexcept = default;

    /* Opens HCA device, allocates base_pd -> td -> parent_pd -> cq -> Direct-MR */
    bool init_hca_and_direct_mr(
        const char* hca_name,
        void* slab_base,
        size_t slab_bytes,
        uint32_t cq_entries = kRoceDefaultCqEntries,
        bool allow_td = true,
        std::string* out_err = nullptr) noexcept
    {
        teardown_reverse_order();
        if (!hca_name || !slab_base || slab_bytes == 0u) {
            if (out_err) *out_err = "RoceHcaDomain: invalid HCA name or Direct-MR slab";
            return false;
        }

        ctx_ = ops_.open_device(hca_name);
        if (!ctx_) {
            if (out_err) *out_err = std::string("RoceHcaDomain: failed to open HCA ") + hca_name;
            return false;
        }

        base_pd_ = ops_.alloc_pd(ctx_);
        if (!base_pd_) {
            if (out_err) *out_err = std::string("RoceHcaDomain: ibv_alloc_pd failed on ") + hca_name;
            teardown_reverse_order();
            return false;
        }

        if (!allow_td) {
            stats_.td_active = false;
            stats_.fallback_reason = RoceTdFallbackReason::kDisabledByEnv;
        } else {
            int td_err = 0;
            td_ = ops_.alloc_td(ctx_, td_err);
            if (!td_) {
                stats_.td_active = false;
                stats_.fallback_reason = RoceTdFallbackReason::kTdUnsupported;
            } else {
                int ppd_err = 0;
                parent_pd_ = ops_.alloc_parent_domain(ctx_, base_pd_, td_, ppd_err);
                if (!parent_pd_) {
                    ops_.dealloc_td(td_);
                    td_ = nullptr;
                    stats_.td_active = false;
                    stats_.fallback_reason = RoceTdFallbackReason::kParentPdFailed;
                } else {
                    stats_.td_active = true;
                    stats_.fallback_reason = RoceTdFallbackReason::kNone;
                }
            }
        }

        cq_ = ops_.create_cq(ctx_, cq_entries);
        if (!cq_) {
            if (out_err) *out_err = std::string("RoceHcaDomain: ibv_create_cq failed on ") + hca_name;
            teardown_reverse_order();
            return false;
        }

        /* Register single contiguous coherent HOST_NUMA Direct-MR on base_pd */
        mr_ = ops_.reg_direct_mr(base_pd_, slab_base, slab_bytes);
        if (!mr_) {
            if (out_err) *out_err = std::string("RoceHcaDomain: ibv_reg_mr failed on ") + hca_name;
            teardown_reverse_order();
            return false;
        }

        return true;
    }

    /* Probe descending inline sizes before falling back to legacy ibv_create_qp. */
    bool create_peer_qp(
        uint32_t peer_rank,
        const RoceQpInitConfig& qp_cfg,
        uint32_t& out_qp_slot_idx,
        std::string* out_err = nullptr) noexcept
    {
        if (!ctx_ || !base_pd_ || !cq_ || !mr_) {
            if (out_err) *out_err = "RoceHcaDomain: HCA not initialized before create_peer_qp";
            return false;
        }
        qp_cfg_ = qp_cfg;

        QpPtr    created_qp     = nullptr;
        QpExPtr  created_qp_ex  = nullptr;
        uint32_t granted_inline = 0u;
        bool     used_ex        = false;

        if (stats_.td_active && parent_pd_) {
            for (uint32_t cand : kBlueFlameInlineProbeOrder) {
                if (cand > qp_cfg.preferred_inline || cand < qp_cfg.min_inline) continue;
                uint32_t try_inl = cand;
                int qp_err = 0;
                QpPtr q = ops_.create_qp_ex(ctx_, parent_pd_, cq_, cq_, qp_cfg, try_inl, qp_err);
                if (q) {
                    QpExPtr qx = ops_.qp_to_qp_ex(q);
                    if (qx && try_inl >= qp_cfg.min_inline) {
                        created_qp     = q;
                        created_qp_ex  = qx;
                        granted_inline = try_inl;
                        used_ex        = true;
                        break;
                    }
                    ops_.destroy_qp(q);
                } else if (qp_err == ENOSYS) {
                    // EOPNOTSUPP can refer to the inline size alone.
                    break;
                }
            }

            if (!created_qp) {
                /* Cleanly downgrade from TD/QP_EX to legacy QP if no QPs were created yet */
                if (qps_.empty()) {
                    ops_.dealloc_parent_pd(parent_pd_);
                    parent_pd_ = nullptr;
                    ops_.dealloc_td(td_);
                    td_ = nullptr;
                }
                stats_.td_active = false;
                stats_.fallback_reason = RoceTdFallbackReason::kQpExUnsupported;
            }
        }

        if (!created_qp) {
            for (uint32_t cand : kBlueFlameInlineProbeOrder) {
                if (cand > qp_cfg.preferred_inline || cand < qp_cfg.min_inline) continue;
                uint32_t try_inl = cand;
                QpPtr q = ops_.create_qp_legacy(base_pd_, cq_, cq_, qp_cfg, try_inl);
                if (q) {
                    if (try_inl >= qp_cfg.min_inline) {
                        created_qp     = q;
                        granted_inline = try_inl;
                        used_ex        = false;
                        break;
                    }
                    ops_.destroy_qp(q);
                }
            }
        }

        if (!created_qp) {
            if (out_err) {
                *out_err = "RoceHcaDomain: failed to create RC QP for peer " +
                           std::to_string(peer_rank);
            }
            return false;
        }

        if (qps_.empty() || granted_inline < stats_.probed_inline_bytes) {
            stats_.probed_inline_bytes = granted_inline;
        }

        PeerQpSlot slot{};
        slot.peer_rank       = peer_rank;
        slot.qp              = created_qp;
        slot.qp_ex           = created_qp_ex;
        slot.max_inline_data = granted_inline;
        slot.max_send_sge    = qp_cfg.max_send_sge;
        slot.uses_qp_ex      = used_ex;

        out_qp_slot_idx = static_cast<uint32_t>(qps_.size());
        qps_.push_back(slot);
        return true;
    }

    /* Posts single-doorbell chained `[RDMA_WRITE(payload), RDMA_WRITE(8B flag)]`
     * with bounded ENOMEM send-CQ drain retry and abort_flag support. */
    bool post_chained_write_with_flag(
        uint32_t qp_slot_idx,
        const RoceChainedWriteFlagReq& req,
        const std::atomic<bool>* abort_flag = nullptr,
        RoceWcError* out_error = nullptr) noexcept
    {
        if (qp_slot_idx >= qps_.size() || !qps_[qp_slot_idx].qp) {
            ++stats_.post_failures;
            return false;
        }
        // Short RX waits can finish before the periodic CQ poll runs.
        if (pending_signaled_sends() >= std::max<uint32_t>(32u, qp_cfg_.max_send_wr / 2u) &&
            poll_send_cq(32u, out_error) < 0) {
            ++stats_.post_failures;
            return false;
        }
        const PeerQpSlot& slot = qps_[qp_slot_idx];
        if (slot.max_inline_data < sizeof(uint64_t) && !req.flag_source) {
            ++stats_.post_failures;
            return false;
        }
        if (req.flag_source) {
            if (!req.signal_flag) {
                ++stats_.post_failures;
                return false;
            }
            *req.flag_source = req.flag_seq_val;
            s16_host_osh_barrier();
        }
        if (req.local_pair_addr && (slot.max_send_sge < 2u || !req.data_bytes || (req.data_bytes & 1u))) {
            ++stats_.post_failures;
            return false;
        }
        const bool inline_payload = !req.local_pair_addr && roce_should_inline(req.data_bytes, slot.max_inline_data);
        const uint32_t max_tries = qp_cfg_.max_enomem_retries + 1u;
        RoceLegacyRetry retry{};

        for (uint32_t attempt = 0u; attempt < max_tries; ++attempt) {
            if (abort_flag && abort_flag->load(std::memory_order_acquire)) {
                ++stats_.post_failures;
                return false;
            }
            int rc = 0;
            if (slot.uses_qp_ex && slot.qp_ex) {
                rc = ops_.post_write_with_flag_ex(slot.qp_ex, req, inline_payload);
            } else {
                rc = ops_.post_write_with_flag_legacy(slot.qp, req, inline_payload, retry);
            }
            if (rc == 0) {
                if (slot.uses_qp_ex) ++stats_.posts_td_ex;
                else                 ++stats_.posts_legacy;
                if (inline_payload)  ++stats_.inline_payloads;
                if (req.signal_flag) {
                    const auto pending = pending_signaled_sends_.load(std::memory_order_relaxed);
                    pending_signaled_sends_.store(pending + 1u, std::memory_order_release);
                }
                if (req.flag_source) {
                    // The CQ is shared by all QPs on this rail. Wait for
                    // every outstanding signaled write, including this flag.
                    const uint64_t start = s16_steady_now_ns();
                    while (pending_signaled_sends()) {
                        if ((abort_flag && abort_flag->load(std::memory_order_acquire)) ||
                            s16_steady_now_ns() - start >= kDefaultRingTimeoutNs ||
                            poll_send_cq(32u, out_error) < 0) {
                            ++stats_.post_failures;
                            return false;
                        }
                        s16_cpu_spin_pause();
                    }
                }
                return true;
            }
            if (rc == ENOMEM && attempt + 1u < max_tries) {
                ++stats_.enomem_retries;
                const int reaped = poll_send_cq(16u, out_error);
                if (reaped < 0) {
                    ++stats_.post_failures;
                    return false;
                }
                if (reaped == 0) {
                    s16_cpu_spin_pause();
                }
                continue;
            }
            ++stats_.post_failures;
            return false;
        }
        ++stats_.post_failures;
        return false;
    }

    /* Polls up to `max_wcs` send completions; returns >=0 count or -1 on WC error */
    int poll_send_cq(uint32_t max_wcs = 16u, RoceWcError* out_error = nullptr) noexcept {
        if (!cq_) return 0;
        RoceWcError error{};
        const int n = ops_.poll_cq_batch(cq_, max_wcs, error);
        if (n < 0) {
            if (out_error) *out_error = error;
            return -1;
        }
        if (n > 0) {
            const uint32_t u = static_cast<uint32_t>(n);
            const auto pending = pending_signaled_sends_.load(std::memory_order_relaxed);
            pending_signaled_sends_.store(pending >= u ? pending - u : 0u, std::memory_order_release);
            stats_.cq_reaped += u;
        }
        return n;
    }

    /* STRICT REVERSE-ORDER TEARDOWN:
     *   1. qp -> 2. mr -> 3. cq -> 4. parent_pd -> 5. td -> 6. base_pd -> 7. ctx
     * Prevents mlx5 EBUSY errors on ConnectX-7 teardown! */
    void teardown_reverse_order() noexcept {
        /* 1. Destroy all QPs in reverse creation order */
        for (size_t i = qps_.size(); i > 0u; --i) {
            auto& slot = qps_[i - 1u];
            slot.qp_ex = nullptr;
            if (slot.qp) {
                ops_.destroy_qp(slot.qp);
                slot.qp = nullptr;
            }
        }
        qps_.clear();
        pending_signaled_sends_ = 0u;

        /* 2. Deregister Direct-MR */
        if (mr_) {
            ops_.dereg_mr(mr_);
            mr_ = nullptr;
        }

        /* 3. Destroy CQ */
        if (cq_) {
            ops_.destroy_cq(cq_);
            cq_ = nullptr;
        }

        /* 4. Deallocate Parent Domain */
        if (parent_pd_) {
            ops_.dealloc_parent_pd(parent_pd_);
            parent_pd_ = nullptr;
        }

        /* 5. Deallocate Thread Domain */
        if (td_) {
            ops_.dealloc_td(td_);
            td_ = nullptr;
        }

        /* 6. Deallocate Base Protection Domain */
        if (base_pd_) {
            ops_.dealloc_base_pd(base_pd_);
            base_pd_ = nullptr;
        }

        /* 7. Close ibv_context */
        if (ctx_) {
            ops_.close_device(ctx_);
            ctx_ = nullptr;
        }

        stats_.td_active = false;
    }

    ContextPtr ctx() const noexcept { return ctx_; }
    PdPtr      base_pd() const noexcept { return base_pd_; }
    TdPtr      td() const noexcept { return td_; }
    PdPtr      parent_pd() const noexcept { return parent_pd_; }
    CqPtr      cq() const noexcept { return cq_; }
    MrPtr      mr() const noexcept { return mr_; }
    uint32_t   lkey() const noexcept { return mr_ ? ops_.mr_lkey(mr_) : 0u; }
    uint32_t   rkey() const noexcept { return mr_ ? ops_.mr_rkey(mr_) : 0u; }
    size_t     num_qps() const noexcept { return qps_.size(); }
    const PeerQpSlot& qp_slot(size_t idx) const noexcept { return qps_[idx]; }
    uint32_t   pending_signaled_sends() const noexcept { return pending_signaled_sends_.load(std::memory_order_acquire); }
    const RoceDomainStats& stats() const noexcept { return stats_; }
    Ops&       ops() noexcept { return ops_; }
    const Ops& ops() const noexcept { return ops_; }

private:
    Ops                      ops_{};
    RoceQpInitConfig         qp_cfg_{};
    ContextPtr               ctx_                    = nullptr;
    PdPtr                    base_pd_                = nullptr;
    TdPtr                    td_                     = nullptr;
    PdPtr                    parent_pd_              = nullptr;
    CqPtr                    cq_                     = nullptr;
    MrPtr                    mr_                     = nullptr;
    std::vector<PeerQpSlot>  qps_{};
    // Rail mutex serializes writers. A drain may check for zero without it.
    std::atomic<uint32_t>    pending_signaled_sends_{0u};
    RoceDomainStats          stats_{};
};

/* ============================================================================
 * 5. Linux `rdma-core` 50.0 `LibibverbsOps` Backend (`#ifdef S16_HAS_IBVERBS`)
 * ============================================================================ */

#if defined(S16_HAS_IBVERBS)

struct LibibverbsOps {
    using ContextPtr = ibv_context*;
    using PdPtr      = ibv_pd*;
    using TdPtr      = ibv_td*;
    using CqPtr      = ibv_cq*;
    using MrPtr      = ibv_mr*;
    using QpPtr      = ibv_qp*;
    using QpExPtr    = ibv_qp_ex*;

    ContextPtr open_device(const char* hca_name) const noexcept {
        if (!hca_name) return nullptr;
        int num_devs = 0;
        ibv_device** dev_list = ibv_get_device_list(&num_devs);
        if (!dev_list) return nullptr;
        ibv_context* opened = nullptr;
        for (int i = 0; i < num_devs; ++i) {
            const char* nm = ibv_get_device_name(dev_list[i]);
            if (nm && std::strcmp(nm, hca_name) == 0) {
                opened = ibv_open_device(dev_list[i]);
                break;
            }
        }
        ibv_free_device_list(dev_list);
        return opened;
    }

    void close_device(ContextPtr ctx) const noexcept {
        if (ctx) (void)ibv_close_device(ctx);
    }

    PdPtr alloc_pd(ContextPtr ctx) const noexcept {
        return ctx ? ibv_alloc_pd(ctx) : nullptr;
    }

    void dealloc_base_pd(PdPtr pd) const noexcept {
        if (pd) (void)ibv_dealloc_pd(pd);
    }

    TdPtr alloc_td(ContextPtr ctx, int& err_out) const noexcept {
        ibv_td_init_attr attr{};
        attr.comp_mask = 0u;
        errno = 0;
        ibv_td* td = ibv_alloc_td(ctx, &attr);
        err_out = td ? 0 : (errno != 0 ? errno : EOPNOTSUPP);
        return td;
    }

    void dealloc_td(TdPtr td) const noexcept {
        if (td) (void)ibv_dealloc_td(td);
    }

    PdPtr alloc_parent_domain(ContextPtr ctx, PdPtr base_pd, TdPtr td, int& err_out) const noexcept {
        ibv_parent_domain_init_attr attr{};
        attr.pd        = base_pd;
        attr.td        = td;
        attr.comp_mask = 0u;
        errno = 0;
        ibv_pd* ppd = ibv_alloc_parent_domain(ctx, &attr);
        err_out = ppd ? 0 : (errno != 0 ? errno : EOPNOTSUPP);
        return ppd;
    }

    void dealloc_parent_pd(PdPtr ppd) const noexcept {
        if (ppd) (void)ibv_dealloc_pd(ppd);
    }

    CqPtr create_cq(ContextPtr ctx, uint32_t cqe) const noexcept {
        return ctx ? ibv_create_cq(ctx, static_cast<int>(cqe), nullptr, nullptr, 0) : nullptr;
    }

    void destroy_cq(CqPtr cq) const noexcept {
        if (cq) (void)ibv_destroy_cq(cq);
    }

    MrPtr reg_direct_mr(PdPtr base_pd, void* addr, size_t len) const noexcept {
        if (!base_pd || !addr || len == 0u) return nullptr;
        const int access =
            static_cast<int>(IBV_ACCESS_LOCAL_WRITE) | static_cast<int>(IBV_ACCESS_REMOTE_WRITE);
        return ibv_reg_mr(base_pd, addr, len, access);
    }

    void dereg_mr(MrPtr mr) const noexcept {
        if (mr) (void)ibv_dereg_mr(mr);
    }

    uint32_t mr_lkey(MrPtr mr) const noexcept { return mr ? mr->lkey : 0u; }
    uint32_t mr_rkey(MrPtr mr) const noexcept { return mr ? mr->rkey : 0u; }

    // Creation also returns the granted capabilities. Keep that result
    // when the provider cannot query a QP while it is still in RESET.
    static uint32_t query_inline_grant(ibv_qp* qp, uint32_t created) noexcept {
        ibv_qp_attr actual{};
        ibv_qp_init_attr init{};
        return ibv_query_qp(qp, &actual, IBV_QP_CAP, &init) == 0
            ? actual.cap.max_inline_data : created;
    }

    QpPtr create_qp_ex(
        ContextPtr ctx,
        PdPtr parent_pd,
        CqPtr send_cq,
        CqPtr recv_cq,
        const RoceQpInitConfig& cfg,
        uint32_t& inout_inline,
        int& err_out) const noexcept
    {
        ibv_qp_init_attr_ex attr{};
        attr.send_cq             = send_cq;
        attr.recv_cq             = recv_cq;
        attr.qp_type             = IBV_QPT_RC;
        attr.sq_sig_all          = cfg.sq_sig_all ? 1 : 0;
        attr.cap.max_send_wr     = cfg.max_send_wr;
        attr.cap.max_recv_wr     = cfg.max_recv_wr;
        attr.cap.max_send_sge    = cfg.max_send_sge;
        attr.cap.max_recv_sge    = cfg.max_recv_sge;
        attr.cap.max_inline_data = inout_inline;
        attr.pd                  = parent_pd;
        attr.comp_mask           = IBV_QP_INIT_ATTR_PD | IBV_QP_INIT_ATTR_SEND_OPS_FLAGS;
        attr.send_ops_flags      = 0u;
        if (cfg.enable_rdma_write) attr.send_ops_flags |= IBV_QP_EX_WITH_RDMA_WRITE;
        if (cfg.enable_write_imm)  attr.send_ops_flags |= IBV_QP_EX_WITH_RDMA_WRITE_WITH_IMM;
        if (cfg.enable_send_imm)   attr.send_ops_flags |= IBV_QP_EX_WITH_SEND_WITH_IMM;
        errno = 0;
        ibv_qp* qp = ibv_create_qp_ex(ctx, &attr);
        err_out = qp ? 0 : (errno != 0 ? errno : EOPNOTSUPP);
        if (qp) inout_inline = query_inline_grant(qp, attr.cap.max_inline_data);
        return qp;
    }

    QpExPtr qp_to_qp_ex(QpPtr qp) const noexcept {
        return qp ? ibv_qp_to_qp_ex(qp) : nullptr;
    }

    QpPtr create_qp_legacy(
        PdPtr base_pd,
        CqPtr send_cq,
        CqPtr recv_cq,
        const RoceQpInitConfig& cfg,
        uint32_t& inout_inline) const noexcept
    {
        ibv_qp_init_attr attr{};
        attr.send_cq             = send_cq;
        attr.recv_cq             = recv_cq;
        attr.qp_type             = IBV_QPT_RC;
        attr.sq_sig_all          = cfg.sq_sig_all ? 1 : 0;
        attr.cap.max_send_wr     = cfg.max_send_wr;
        attr.cap.max_recv_wr     = cfg.max_recv_wr;
        attr.cap.max_send_sge    = cfg.max_send_sge;
        attr.cap.max_recv_sge    = cfg.max_recv_sge;
        attr.cap.max_inline_data = inout_inline;
        ibv_qp* qp = ibv_create_qp(base_pd, &attr);
        if (qp) inout_inline = query_inline_grant(qp, attr.cap.max_inline_data);
        return qp;
    }

    void destroy_qp(QpPtr qp) const noexcept {
        if (qp) (void)ibv_destroy_qp(qp);
    }

    int post_write_with_flag_ex(
        QpExPtr qp_ex,
        const RoceChainedWriteFlagReq& r,
        bool inline_payload) const noexcept
    {
        ibv_wr_start(qp_ex);
        if (r.data_bytes > 0u) {
            qp_ex->wr_id    = r.wr_id;
            qp_ex->wr_flags = inline_payload ? static_cast<unsigned int>(IBV_SEND_INLINE) : 0u;
            ibv_wr_rdma_write(qp_ex, r.remote_rkey, r.remote_data_addr);
            if (r.local_pair_addr) {
                const auto half = static_cast<uint32_t>(r.data_bytes / 2u);
                ibv_sge pair[2]{{r.local_data_addr, half, r.local_data_lkey},
                                {r.local_pair_addr, half, r.local_data_lkey}};
                ibv_wr_set_sge_list(qp_ex, 2u, pair);
            } else if (inline_payload) {
                ibv_wr_set_inline_data(
                    qp_ex,
                    reinterpret_cast<void*>(static_cast<uintptr_t>(r.local_data_addr)),
                    r.data_bytes);
            } else {
                ibv_wr_set_sge(
                    qp_ex,
                    r.local_data_lkey,
                    r.local_data_addr,
                    static_cast<uint32_t>(r.data_bytes));
            }
        }
        uint64_t seq_copy = r.flag_seq_val;
        qp_ex->wr_id    = r.wr_id;
        qp_ex->wr_flags = (r.flag_source ? 0u : static_cast<unsigned int>(IBV_SEND_INLINE)) |
                          (r.signal_flag ? static_cast<unsigned int>(IBV_SEND_SIGNALED) : 0u);
        ibv_wr_rdma_write(qp_ex, r.remote_rkey, r.remote_flag_addr);
        if (r.flag_source) {
            ibv_wr_set_sge(qp_ex, r.local_data_lkey, reinterpret_cast<uint64_t>(r.flag_source), sizeof(uint64_t));
        } else {
            ibv_wr_set_inline_data(qp_ex, &seq_copy, sizeof(uint64_t));
        }
        return ibv_wr_complete(qp_ex);
    }

    int post_write_with_flag_legacy(
        QpPtr qp,
        const RoceChainedWriteFlagReq& r,
        bool inline_payload,
        RoceLegacyRetry& retry) const noexcept
    {
        uint64_t seq_copy = r.flag_seq_val;
        ibv_sge sge_flag{};
        sge_flag.addr   = reinterpret_cast<uint64_t>(r.flag_source ? r.flag_source : &seq_copy);
        sge_flag.length = static_cast<uint32_t>(sizeof(uint64_t));
        sge_flag.lkey   = r.flag_source ? r.local_data_lkey : 0u;

        ibv_send_wr wr_flag{};
        wr_flag.wr_id               = r.wr_id;
        wr_flag.next                = nullptr;
        wr_flag.sg_list             = &sge_flag;
        wr_flag.num_sge             = 1;
        wr_flag.opcode              = IBV_WR_RDMA_WRITE;
        wr_flag.send_flags          = (r.flag_source ? 0u : static_cast<unsigned int>(IBV_SEND_INLINE)) |
                             (r.signal_flag ? static_cast<unsigned int>(IBV_SEND_SIGNALED) : 0u);
        wr_flag.wr.rdma.remote_addr = r.remote_flag_addr;
        wr_flag.wr.rdma.rkey        = r.remote_rkey;

        ibv_send_wr* head = &wr_flag;
        ibv_sge sge_data[2]{};
        ibv_send_wr wr_data{};
        if (r.data_bytes > 0u) {
            const auto length = static_cast<uint32_t>(r.local_pair_addr ? r.data_bytes / 2u : r.data_bytes);
            sge_data[0] = {r.local_data_addr, length, inline_payload ? 0u : r.local_data_lkey};
            if (r.local_pair_addr) sge_data[1] = {r.local_pair_addr, length, r.local_data_lkey};

            wr_data.wr_id               = r.wr_id;
            wr_data.next                = &wr_flag;
            wr_data.sg_list             = sge_data;
            wr_data.num_sge             = r.local_pair_addr ? 2 : 1;
            wr_data.opcode              = IBV_WR_RDMA_WRITE;
            wr_data.send_flags          =
                inline_payload ? static_cast<unsigned int>(IBV_SEND_INLINE) : 0u;
            wr_data.wr.rdma.remote_addr = r.remote_data_addr;
            wr_data.wr.rdma.rkey        = r.remote_rkey;
            head = &wr_data;
        }
        return retry.post(head, &wr_flag, [qp](ibv_send_wr* first, ibv_send_wr** bad_wr) {
            return ibv_post_send(qp, first, bad_wr);
        });
    }

    int poll_cq_batch(CqPtr cq, uint32_t max_wcs, RoceWcError& error) const noexcept {
        ibv_wc wcs[64];
        const int cap = static_cast<int>(std::min<uint32_t>(max_wcs, std::size(wcs)));
        const int n = ibv_poll_cq(cq, cap, wcs);
        static_assert(IBV_WC_SUCCESS == 0);
        return roce_check_wc_batch(wcs, n, error);
    }
};

#endif /* S16_HAS_IBVERBS */

/* ============================================================================
 * 6. Skew-Tolerant (180s) Wired 8-Neighbor K_2 □ K_8 TCP Bootstrap Mesh
 *
 * Connects ONLY over wired 200GbE ConnectX-7 subnets (7 intra-switch peers +
 * 1 cross-island direct partner = 8 neighbors/node, ZERO management-LAN bytes!)
 * and supports loopback `127.0.0.1` port overrides for multi-thread host tests.
 * ============================================================================ */

inline constexpr uint32_t kBootstrapWireMagic       = 0x384B324Bu; /* "K2K8" LE */
inline constexpr uint32_t kBootstrapSkewTimeoutSecs = 180u;

struct RoceQpWireEndpoint {
    uint32_t qpn;
    uint32_t psn;
    uint16_t lid;
    uint8_t  port_num;
    uint8_t  mtu_enum;
    uint8_t  gid[16];
    uint32_t reserved;
};
static_assert(sizeof(RoceQpWireEndpoint) == 32, "RoceQpWireEndpoint must be 32 bytes");

struct RoceNeighborWireBundle {
    uint32_t           magic;       /* kBootstrapWireMagic */
    uint32_t           src_rank;
    uint32_t           dst_rank;
    uint32_t           world_size;
    DirectSlabMrInfo   mr_info;     /* 32 B */
    RoceQpWireEndpoint rail_qp[2];  /* rail 0 and rail 1 QPs toward dst_rank (64 B) */
};
static_assert(sizeof(RoceNeighborWireBundle) == 112, "RoceNeighborWireBundle must be 112 bytes");

class K2K8WiredBootstrapMesh {
public:
    K2K8WiredBootstrapMesh() = default;
    ~K2K8WiredBootstrapMesh() { close_all(); }

    K2K8WiredBootstrapMesh(const K2K8WiredBootstrapMesh&) = delete;
    K2K8WiredBootstrapMesh& operator=(const K2K8WiredBootstrapMesh&) = delete;

    /* Establishes 8-neighbor K_2 □ K_8 wired TCP mesh (`sw_r0` subnet for 7 switch
     * peers + `dr_r0` subnet for 1 cross-island direct peer; or `127.0.0.1` with
     * custom `port_base` when `use_loopback == true`). */
    bool connect_8neighbor_mesh(
        const S16ClusterTopology& topo,
        uint32_t my_rank,
        uint32_t timeout_ms = kBootstrapSkewTimeoutSecs * 1000u,
        bool use_loopback = false,
        uint16_t loopback_port_base = 0u,
        std::string* out_err = nullptr);

    bool connect_mesh_with_direct_state(
        const S16ClusterTopology& topo,
        uint32_t my_rank,
        bool local_direct_up,
        uint8_t& out_active_direct_mask,
        uint32_t timeout_ms = kBootstrapSkewTimeoutSecs * 1000u,
        bool use_loopback = false,
        uint16_t loopback_port_base = 0u,
        std::string* out_err = nullptr);

    bool allgather_16_fixed_blobs(
        const void* local_blob,
        void* out_all_16_blobs,
        size_t blob_bytes,
        std::string* out_err = nullptr);

    uint8_t active_direct_mask() const noexcept { return active_direct_mask_; }

    bool exchange_neighbor_qp_bundles(
        const RoceNeighborWireBundle outgoing_by_peer[S16_DEFAULT_WORLD_SIZE],
        RoceNeighborWireBundle out_incoming_by_peer[S16_DEFAULT_WORLD_SIZE],
        std::string* out_err = nullptr);

    /* 2-Hop Wired AllGather (Hop 1 Direct Partner -> Hop 2 7 Switch Peers) */
    bool allgather_startup_agreements_2hop(
        const StartupAgreement& local_agree,
        StartupAgreement out_all_peers[S16_DEFAULT_WORLD_SIZE],
        std::string* out_err = nullptr);

    bool barrier_2hop(std::string* out_err = nullptr);

    void close_all() noexcept;

    bool is_connected_neighbor(uint32_t peer_rank) const noexcept {
        return peer_rank < S16_DEFAULT_WORLD_SIZE && peer_fds_[peer_rank] >= 0;
    }

private:
    S16ClusterTopology        topo_{};
    uint32_t                  my_rank_    = 0u;
    bool                      initialized_ = false;
    std::array<int, 16>       peer_fds_{
        -1, -1, -1, -1, -1, -1, -1, -1, -1, -1, -1, -1, -1, -1, -1, -1};
    std::vector<uint32_t>     neighbors_;
    uint8_t                   active_direct_mask_ = 0xFFu;
};

/* ============================================================================
 * 7. GPU-Doorbell CPU Proxy Collective Descriptor & Shared `K2K8BaseFabric`
 *
 * Unifies `SimulatedK2K8Fabric` (`sim_k2k8_fabric.cpp`) and `IbverbsK2K8Fabric`
 * (`roce_ibverbs_k2k8.cpp`) on top of the exact same `DirectSlabLayout`,
 * `GpuDirectRingControl` 3-slot coherent ring, 2-hop `"S16M"`/`"S16B"` control
 * tree, and 0-ULP K_2 □ K_8 collective implementations (`collectives_k2k8.cpp`).
 * ============================================================================ */

struct GpuProxyPeerOp {
    uint32_t   dst_rank         = 0u;
    S16HcaRole rail             = S16HcaRole::kSwitchRail0;
    size_t     tx_offset_in_slot= 0u;
    size_t     rx_offset_in_peer= 0u;
    size_t     nbytes           = 0u;
};

struct RoceWriteOptions {
    bool track_completion = false;
    size_t pair_offset = 0u;  // Optional second SGE for the second half of a switch write.
};

class K2K8BaseFabric : public S16Fabric {
public:
    K2K8BaseFabric() = default;
    ~K2K8BaseFabric() override = default;

    uint32_t rank() const noexcept override { return my_rank_; }
    uint32_t world_size() const noexcept override { return world_size_; }
    size_t ar16_two_hop_max_bytes() const noexcept override { return ar16_two_hop_max_bytes_; }
    uint32_t rs16_registered_shard_elems() const noexcept override { return rs16_registered_shard_elems_; }
    uint32_t rs16_switch_wave() const noexcept override { return rs16_switch_wave_; }
    DirectSlabMrInfo local_mr_info() const noexcept override { return local_mr_info_; }
    GpuDirectRingControl* ring_control() noexcept override { return ring_ctrl_; }

    uint64_t total_tx_bytes() const noexcept override {
        return total_tx_bytes_.load(std::memory_order_relaxed);
    }
    uint64_t total_rx_bytes() const noexcept override {
        return total_rx_bytes_.load(std::memory_order_relaxed);
    }

    /* Extended K2xK8 telemetry & configuration accessors */
    uint64_t rail_tx_bytes(S16HcaRole role) const noexcept {
        return rail_tx_bytes_[static_cast<size_t>(role)].load(std::memory_order_relaxed);
    }
    uint64_t rail_rx_bytes(S16HcaRole role) const noexcept {
        return rail_rx_bytes_[static_cast<size_t>(role)].load(std::memory_order_relaxed);
    }
    uint64_t cross_island_tx_bytes() const noexcept {
        return rail_tx_bytes(S16HcaRole::kDirectRail0) +
               rail_tx_bytes(S16HcaRole::kDirectRail1);
    }
    uint64_t intra_switch_tx_bytes() const noexcept {
        return rail_tx_bytes(S16HcaRole::kSwitchRail0) +
               rail_tx_bytes(S16HcaRole::kSwitchRail1);
    }
    uint64_t inline_blueflame_posts() const noexcept {
        return inline_posts_.load(std::memory_order_relaxed);
    }
    uint64_t dual_rail_striped_ops() const noexcept {
        return dual_rail_ops_.load(std::memory_order_relaxed);
    }
    uint64_t xor_7phase_schedules() const noexcept {
        return xor_7phase_ops_.load(std::memory_order_relaxed);
    }
    uint64_t profiled_rs16_waves() const noexcept {
        return rs16_waves_.load(std::memory_order_relaxed);
    }

    void reset_local_traffic_counters() noexcept {
        total_tx_bytes_.store(0ULL, std::memory_order_relaxed);
        total_rx_bytes_.store(0ULL, std::memory_order_relaxed);
        for (auto& c : rail_tx_bytes_) c.store(0ULL, std::memory_order_relaxed);
        for (auto& c : rail_rx_bytes_) c.store(0ULL, std::memory_order_relaxed);
        inline_posts_.store(0ULL, std::memory_order_relaxed);
        dual_rail_ops_.store(0ULL, std::memory_order_relaxed);
        xor_7phase_ops_.store(0ULL, std::memory_order_relaxed);
        rs16_waves_.store(0ULL, std::memory_order_relaxed);
    }

    void set_ep_num_experts(uint32_t num_experts) noexcept {
        ep_num_experts_.store(num_experts, std::memory_order_release);
    }

    /* Arms a GPU-doorbell-triggered step (`gpu_ready_seq` == `doorbell_seq`) for
     * the pinned ARM64 CPU proxy thread to post locklessly and complete `proxy_done_seq`. */
    bool arm_gpu_doorbell_step(
        uint64_t doorbell_seq,
        const std::vector<GpuProxyPeerOp>& tx_ops,
        const std::vector<std::pair<uint32_t, S16HcaRole>>& expected_rx_flags);

    /* 1-Sided RDMA Control Ring (2-Hop Wired Tree R0 -> Island-A + R3 -> Island-B) */
    bool bcast_ctrl_cmd(
        const StepCmdHeader& hdr,
        const void* payload,
        size_t payload_bytes,
        std::string* out_err = nullptr) override;

    bool poll_ctrl_cmd(
        StepCmdHeader& out_hdr,
        void* out_payload_buf,
        size_t max_payload_bytes,
        uint64_t timeout_us,
        bool& out_timed_out,
        std::string* out_err = nullptr) override;

    /* Data-Plane Collectives on K_2 □ K_8 (implemented in src/rdma/collectives_k2k8.cpp) */
    bool exchange_peer_bytes(
        uint64_t seq, uint32_t peer_rank, const void* src, void* dst, size_t bytes) override;

    bool exchange_direct_bytes(uint64_t seq, const void* src, void* dst, size_t bytes) override;
    bool exchange_sibling_bytes(
        uint64_t seq, const void* src, void* dst, size_t bytes) override;

    bool pair_local_ar2_f32_to_bf16(
        uint64_t seq,
        const float* local_partial_f32,
        bf16_t* out_reduced_bf16,
        size_t num_elems) override;

    bool pair_ag16(
        uint64_t seq,
        const void* local_shard,
        size_t shard_bytes,
        void* out_gathered_16x) override;

    bool alltoall_16(
        uint64_t seq,
        const void* local_16_slices,
        size_t slice_bytes,
        void* out_16_slices) override;

    bool rs16_bf16(
        uint64_t seq,
        const bf16_t* local_full_in,
        bf16_t* out_local_shard,
        size_t total_elems,
        bool all_registered = false) override;

    bool ar16_bf16(
        uint64_t seq,
        const bf16_t* local_partial,
        bf16_t* out_reduced,
        size_t num_elems) override;

    bool ar16_f32(
        uint64_t seq,
        const float* local_partial,
        float* out_reduced,
        size_t num_elems) override;

    bool ar16_f32_to_bf16(
        uint64_t seq,
        const float* local_partial,
        bf16_t* out_reduced,
        size_t num_elems) override;

    bool ep16_dispatch_mxfp8(
        uint64_t seq,
        const Ep16DispatchTokenHeader* send_headers,
        const uint8_t* send_mxfp8_payloads,
        size_t num_send_routes,
        size_t bytes_per_route,
        Ep16DispatchTokenHeader* out_recv_headers,
        uint8_t* out_recv_mxfp8_payloads,
        size_t max_recv_routes,
        size_t& out_num_recv_routes) override;

    bool ep16_combine_latent_f32(
        uint64_t seq,
        const Ep16CombineTokenHeader* send_headers,
        const bf16_t* send_expert_outs_bf16,
        size_t num_send_routes,
        uint32_t latent_dim,
        float* out_local_tokens_f32,
        size_t num_local_tokens) override;

    bool owner_cache_gather_queries(
        uint64_t seq,
        uint32_t mla_ordinal,
        const void* local_q_slice,
        size_t slice_bytes,
        void* out_owner_joined_8x) override;

    bool owner_cache_broadcast(
        uint64_t seq, uint32_t mla_ordinal, void* packet, size_t capacity) override;

    bool owner_cache_scatter_outputs(
        uint64_t seq,
        uint32_t mla_ordinal,
        const void* owner_out_8x,
        size_t slice_bytes,
        void* out_local_o_slice) override;

protected:
    template <typename Out>
    bool ar16_f32_impl(const float* local_partial, Out* out_reduced, size_t num_elems);

    bool init_base_slab_state(
        const S16ClusterTopology& topo,
        uint32_t my_rank,
        void* coherent_slab_base,
        const DirectSlabLayout& layout,
        const AdaptiveProxyNapConfig& nap_cfg,
        std::string* out_err,
        bool simulate_rdma_schedule = false);

    void start_proxy_thread();
    void stop_proxy_thread() noexcept;

    /* Transport-specific one-sided chained RDMA write primitive:
     *   WR#1: RDMA_WRITE [local_slab + local_data_off, +data_bytes) ->
     *                    [dst_slab   + remote_data_off, +data_bytes)
     *   WR#2: RDMA_WRITE (INLINE 8B) flag_seq_val ->
     *                    [dst_slab   + remote_flag_off]
     * When `count_payload_traffic == true`, increments TX/RX payload counters. */
    virtual bool transport_post_write_with_flag(
        uint32_t dst_rank,
        S16HcaRole rail,
        size_t local_data_off,
        size_t remote_data_off,
        size_t data_bytes,
        size_t remote_flag_off,
        uint64_t flag_seq_val,
        bool count_payload_traffic,
        std::string* out_err = nullptr,
        RoceWriteOptions options = {}) = 0;

    // Protect registered sources that can be reused immediately on return.
    virtual bool transport_finish_tracked_writes() noexcept = 0;

    virtual bool transport_poll_completions(uint32_t& out_reaped, std::string* out_err = nullptr) {
        out_reaped = 0u;
        (void)out_err;
        return true;
    }

    virtual bool transport_pump_relay() noexcept {
        return false;
    }

    virtual uint32_t transport_max_inline_bytes() const noexcept {
        return static_cast<uint32_t>(S16ClusterTopology::kMaxBlueFlameInlineBytes);
    }

    virtual bool transport_is_hardware_rdma() const noexcept {
        return false;
    }

    /* Byte offsets of control cells inside coherent_slab_base */
    size_t peer_rx_flag_slab_offset(uint32_t slot_idx, uint32_t src_rank, S16HcaRole rail) const noexcept;
    size_t rx_consumed_flag_slab_offset(uint32_t slot_idx, uint32_t consumer_rank) const noexcept;
    size_t ctrl_slot_flag_slab_offset(uint32_t ctrl_slot_idx) const noexcept;
    size_t ctrl_ack_flag_slab_offset(uint32_t child_rank) const noexcept;

    void note_tx_accounting(S16HcaRole rail, size_t data_bytes, bool allow_inline = true) noexcept {
        if (data_bytes == 0u) return;
        total_tx_bytes_.fetch_add(data_bytes, std::memory_order_relaxed);
        rail_tx_bytes_[static_cast<size_t>(rail)].fetch_add(data_bytes, std::memory_order_relaxed);
        if (allow_inline && data_bytes <= transport_max_inline_bytes()) {
            inline_posts_.fetch_add(1ULL, std::memory_order_relaxed);
        }
    }

    void note_rx_accounting(S16HcaRole rail, size_t data_bytes) noexcept {
        if (data_bytes == 0u) return;
        total_rx_bytes_.fetch_add(data_bytes, std::memory_order_relaxed);
        rail_rx_bytes_[static_cast<size_t>(rail)].fetch_add(data_bytes, std::memory_order_relaxed);
    }

    bool check_fault_latched() const noexcept;
    void latch_fault(
        RingFaultStatus status,
        uint32_t fault_rank,
        S16HcaRole fault_rail,
        uint64_t fault_seq,
        RoceWcError wc = {}) noexcept;

    bool exchange_startup_bytes(uint64_t seq, uint32_t peer, bool via_switch,
                                const void* src, void* dst, size_t bytes);

    bool wait_for_peer_rx_flag(
        uint32_t slot_idx,
        uint32_t src_rank,
        S16HcaRole rail,
        uint64_t expected_seq) noexcept;

    void note_peer_wire_seq(uint32_t src_rank, uint64_t wseq) noexcept;
    bool wait_for_tx_slot_credit(uint32_t slot_idx, uint32_t dst_rank) noexcept;
    bool wait_for_local_tx_slot(uint32_t slot_idx) noexcept;
    bool release_rx_slot_credit(
        uint32_t slot_idx,
        uint32_t src_rank,
        S16HcaRole ack_rail,
        uint64_t consumed_seq) noexcept;

    /* Helper for 1:1 link transfer (single-rail <=16 KiB vs 64B-aligned 50/50 dual-rail >16 KiB) */
    bool post_one_to_one_striped(
        uint32_t slot_idx,
        uint64_t wire_seq,
        uint32_t dst_rank,
        bool is_switch_link,
        size_t local_tx_off,
        size_t remote_rx_off,
        size_t nbytes,
        bool track_completion = false);

    bool wait_one_to_one_striped(
        uint32_t slot_idx,
        uint64_t wire_seq,
        uint32_t src_rank,
        bool is_switch_link,
        size_t nbytes);

    /* Relays pending Hop-1 control frames on Rank 3 (spark-11) to Island-B switch peers */
    bool try_relay_island_b_ctrl_frames(
        std::string* out_err = nullptr,
        bool* out_did_relay = nullptr);
    bool forward_island_b_subtree_ack_locked() noexcept;
    void latch_ctrl_overrun(uint64_t expected, uint64_t observed, std::string* out_err);
    void note_data_plane_collective_sync() noexcept;

    void proxy_thread_loop();

    S16ClusterTopology     topo_{};
    uint32_t               my_rank_       = 0u;
    uint32_t               world_size_    = 0u;
    uint8_t*               slab_base_     = nullptr;
    DirectSlabLayout       layout_{};
    size_t                 ar16_two_hop_max_bytes_ = 0u;
    uint32_t               rs16_registered_shard_elems_ = 163840u;
    uint32_t               rs16_switch_wave_ = 0u;
    bool                   profile_fabric_ = false;
    bool                   switch_pair_sge_ = false;
    DirectSlabMrInfo       local_mr_info_{};
    GpuDirectRingControl*  ring_ctrl_     = nullptr;
    AdaptiveProxyNapConfig nap_cfg_{};
    std::atomic<bool>      base_ready_{false};
    std::atomic<bool>      shutdown_flag_{false};

    /* Data-plane monotonic sequence & per-slot/peer backpressure tracking */
    uint64_t wire_op_seq_ = 0ULL;
    std::array<std::array<uint64_t, kMaxFabricPeers>, kGpuDirectRingSlots> last_sent_slot_seq_{};
    std::array<std::atomic<uint64_t>, kMaxFabricPeers> max_observed_peer_seq_{};
    std::atomic<uint32_t> ep_num_experts_{0u};

    /* Reusable collective scratch buffers (eliminates per-call heap allocations) */
    std::array<std::vector<float>, 8> scratch_island_a_f32_{};
    std::array<std::vector<float>, 8> scratch_island_b_f32_{};
    std::array<std::vector<float>, 6> scratch_sub_f32_{};

    /* 1-Sided RDMA Control Ring state (protected against concurrent proxy relay on Rank 3) */
    std::mutex            ctrl_mu_;
    RdmaCtrlCreditState   ctrl_credits_{};
    uint64_t              next_ctrl_rx_seq_             = 1ULL;
    uint64_t              next_ctrl_relay_seq_          = 1ULL;
    uint64_t              ctrl_sync_floor_seq_          = 0ULL;
    uint64_t              last_forwarded_subtree_b_ack_ = 0ULL;
    uint16_t              next_burst_id_                = 1u;
    std::atomic<bool>     ctrl_dirty_since_sync_{false};
    std::atomic<uint64_t> ctrl_next_relay_seq_hint_{1ULL};

    struct LoopbackCtrlMsg {
        StepCmdHeader        hdr{};
        std::vector<uint8_t> payload;
    };
    std::vector<LoopbackCtrlMsg> single_rank_ctrl_queue_;
    size_t                       single_rank_ctrl_head_ = 0u;

    /* Armed GPU-doorbell step queue for pinned ARM64 CPU proxy thread */
    struct ArmedGpuStep {
        uint64_t                                      seq = 0ULL;
        std::vector<GpuProxyPeerOp>                   tx_ops;
        std::vector<std::pair<uint32_t, S16HcaRole>>  rx_waits;
    };
    std::mutex                proxy_mu_;
    std::vector<ArmedGpuStep> armed_gpu_steps_;
    std::atomic<uint32_t>     armed_gpu_step_count_{0u};
    std::thread               proxy_thread_;
    std::atomic<uint64_t>     proxy_completed_steps_{0ULL};

    /* Atomic byte & hardware-path telemetry counters */
    std::atomic<uint64_t> total_tx_bytes_{0ULL};
    std::atomic<uint64_t> total_rx_bytes_{0ULL};
    std::array<std::atomic<uint64_t>, kMaxHcaRails> rail_tx_bytes_{};
    std::array<std::atomic<uint64_t>, kMaxHcaRails> rail_rx_bytes_{};
    std::atomic<uint64_t> inline_posts_{0ULL};
    std::atomic<uint64_t> dual_rail_ops_{0ULL};
    std::atomic<uint64_t> xor_7phase_ops_{0ULL};
    std::atomic<uint64_t> rs16_waves_{0ULL};

private:
    template <bool PerDestination>
    bool exchange_slices_16(const uint8_t* in_bytes, size_t shard_bytes, uint8_t* out_bytes);

    template <typename In, typename Out>
    bool allreduce_16(const In* input, Out* output, size_t n);

    bool reserve_collective_tx_slot(uint64_t wire_seq) noexcept;
    bool publish_owner_cache_tx(uint64_t wseq, size_t chunk_idx) noexcept;
    bool defer_or_release_rx_slot_credit(
        uint32_t slot_idx, uint32_t src_rank, S16HcaRole ack_rail, uint64_t consumed_seq) noexcept;
    void note_outbound_peer_flag_post(uint32_t dst_rank, uint64_t wire_seq) noexcept;
    bool flush_expiring_rx_credits(uint64_t upcoming_wseq, bool flush_all = false) noexcept;

    // Owned by the synchronous collective caller, like last_sent_slot_seq_.
    struct DeferredRxCredit {
        uint64_t seq = 0ULL;
        S16HcaRole rail = S16HcaRole::kSwitchRail0;
    };
    bool rdma_schedule_ = false; // Hardware pacing, deferred credits and pooled copies
    std::array<std::array<DeferredRxCredit, kMaxFabricPeers>, kGpuDirectRingSlots> deferred_rx_credits_{};

    struct ReductionPool {
        bool start(bool enable_pcore_pinning, size_t helpers, std::string* out_err);
        void stop() noexcept;
        template <typename Fn>
        void run(size_t len, const Fn& fn, size_t min_elems = 30721u);

        size_t full_min_elems{};
        size_t subtree8_min_elems{};
        size_t final2_min_elems{};

        static constexpr uint32_t kSpinIterations = 4096u;
        static constexpr uint32_t kPinnedWorkerSpinIterations = 16000000u;
        static constexpr uint32_t kPinnedCallerSpinIterations = 1048576u;
        static constexpr size_t kDecodeHelpers = 3u;
        static constexpr size_t kBulkMinElems = 32768u;
        static constexpr size_t kMaxHelpers = std::size(Gb10CpuAffinity::kGb10PcoreHelpers);
        // Separate generations let the additional workers sleep through
        // every decode dispatch without touching the completion counter.
        struct alignas(64) Group {
            std::atomic<uint32_t> generation{0u};
            std::atomic<uint32_t> sleeping_workers{0u};
            void wake() noexcept {
                generation.fetch_add(1u, std::memory_order_seq_cst);
                if (sleeping_workers.load(std::memory_order_seq_cst)) generation.notify_all();
            }
        } primary, bulk;
        bool pinned = false;
        size_t worker_count = 0u;
        std::array<std::thread, kMaxHelpers> workers;
        std::mutex dispatch_mu;
        std::atomic<uint32_t> remaining{0u};
        std::atomic<bool> caller_sleeping{false};
        const void* context = nullptr;
        void (*invoke)(const void*, size_t) = nullptr;
    } reduction_pool_;
};

/* Convenience helper to bind `cfg.num_experts` (16 / 32 / 896) onto an S16Fabric instance */
inline void set_fabric_ep_num_experts(S16Fabric* fabric, uint32_t num_experts) noexcept {
    if (auto* k2k8 = dynamic_cast<K2K8BaseFabric*>(fabric)) {
        k2k8->set_ep_num_experts(num_experts);
    }
}

/* ============================================================================
 * 8. `SimulatedK2K8Hub` Inspection & Fault-Control Extensions
 *    (Forward-declared in `include/s16_rdma.hpp`, implemented in `sim_k2k8_fabric.cpp`)
 * ============================================================================ */

struct SimHubTrafficSnapshot {
    uint64_t total_tx_bytes          = 0ULL;
    uint64_t total_rx_bytes          = 0ULL;
    uint64_t intra_switch_tx_bytes   = 0ULL;
    uint64_t cross_island_tx_bytes   = 0ULL;
    uint64_t inline_blueflame_posts  = 0ULL;
    uint64_t dual_rail_striped_ops   = 0ULL;
    uint64_t xor_7phase_schedules    = 0ULL;
    uint64_t switch_payload_posts    = 0ULL;
    uint64_t switch_two_sge_posts    = 0ULL;
    uint64_t out_of_order_deliveries = 0ULL;
    uint64_t dropped_rail_wqes       = 0ULL;
};

SimHubTrafficSnapshot query_simulated_hub_traffic(const SimulatedK2K8Hub& hub) noexcept;
void reset_simulated_hub_traffic(SimulatedK2K8Hub& hub) noexcept;
void set_simulated_hub_drop_rail(SimulatedK2K8Hub& hub, int32_t drop_rail) noexcept;

} // namespace s16

#endif /* S16_ROCE_TD_VERBS_HPP_ */
