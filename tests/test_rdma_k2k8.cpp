/* ============================================================================
 * tests/test_rdma_k2k8.cpp
 *
 * Phase 2B Track 2 Unit & Integration Verification Suite:
 *   1. Lockless Thread-Domain Extended Verbs (`RoceHcaDomainT<MockOps>`):
 *      - BlueFlame `max_inline_data` probing `{512, 256, 64, 0}`
 *      - Single-doorbell chained `[RDMA_WRITE(payload), RDMA_WRITE(8B seq)]`
 *      - Bounded `ENOMEM` CQ-draining retry + `abort_flag`
 *      - Automatic `EOPNOTSUPP` / `ENOSYS` fallback to legacy `ibv_create_qp`
 *      - Strict reverse-order teardown (`qp -> mr -> cq -> parent_pd -> td -> base_pd -> ctx`)
 *   2. RoCEv2 GID / MTU / Non-Uniform 4-HCA Resolution / Grace ARM64 Affinity /
 *      Adaptive Idle Nap (`50 ms` hot spin -> `50 us` light nap -> `1000 us` deep nap)
 *   3. 16-Thread Skew-Tolerant Wired 8-Neighbor K_2 □ K_8 TCP Bootstrap Mesh &
 *      2-Hop `StartupAgreement` + Worst-Rank UMA Voter
 *   4. 16-Thread 2-Hop Wired RDMA Control Ring (`R0 -> Island-A` + `R0 -> R3 -> Island-B`):
 *      - `"S16M"` BlueFlame inline commands
 *      - `"S16B"` multi-frame prefill bursts (>320 KiB)
 *      - >48 consecutive broadcasts exercising the 48-credit window & child ACKs
 *   5. 16-Thread GPU-Doorbell -> Pinned CPU Proxy -> Out-of-Order RDMA Ring
 *   6. Rail-Drop Fault Injection & `RingFaultStatus::kTimeout` Watchdog Latch
 * ============================================================================ */

#include "s16_roce_td_verbs.hpp"

#include <algorithm>
#include <array>
#include <atomic>
#include <chrono>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <memory>
#include <string>
#include <thread>
#include <vector>

#if defined(__linux__) || defined(__APPLE__)
#include <arpa/inet.h>
#include <netinet/in.h>
#include <sys/socket.h>
#include <unistd.h>
#endif

namespace {

int g_tests_run = 0;

#define S16_CHECK(cond)                                                                       \
    do {                                                                                      \
        if (!(cond)) {                                                                        \
            std::fprintf(stderr, "[FAIL] %s:%d: assertion failed: %s\n", __FILE__, __LINE__,  \
                         #cond);                                                              \
            std::exit(1);                                                                     \
        }                                                                                     \
    } while (0)

#define S16_RUN_TEST(fn)                                        \
    do {                                                        \
        ++g_tests_run;                                          \
        fn();                                                   \
        std::printf("  [PASS] %-48s\n", #fn);                   \
    } while (0)

struct AlignedSlab {
    void*  ptr  = nullptr;
    size_t size = 0u;

    explicit AlignedSlab(size_t nbytes) : size(nbytes) {
        if (posix_memalign(&ptr, 4096u, nbytes) != 0 || ptr == nullptr) {
            std::fprintf(stderr, "posix_memalign failed for %zu bytes\n", nbytes);
            std::exit(1);
        }
        std::memset(ptr, 0, nbytes);
    }
    ~AlignedSlab() {
        std::free(ptr);
    }
    AlignedSlab(const AlignedSlab&) = delete;
    AlignedSlab& operator=(const AlignedSlab&) = delete;
};

/* ============================================================================
 * 1. Mock Verbs Ops Verifying TD/QP_EX, EOPNOTSUPP Fallback, BlueFlame Inline
 *    Probing, ENOMEM CQ Drain, and Strict Reverse-Order mlx5 Teardown
 * ============================================================================ */

struct MockVerbsState {
    bool                     fail_td_eopnotsupp    = false;
    bool                     fail_parent_pd        = false;
    bool                     fail_qp_ex_eopnotsupp = false;
    uint32_t                 max_supported_inline  = 512u;
    uint32_t                 queried_inline        = UINT32_MAX;
    std::vector<uint32_t>    probes;
    uint64_t                 last_flag             = 0u;
    bool                     last_inline_payload   = false;
    uint32_t                 inject_enomem_count   = 0u;
    bool                     inject_partial        = false;
    uint32_t                 payload_writes        = 0u;
    uint32_t                 flag_writes           = 0u;
    s16::RoceWcError         wc_error{};
    uint32_t                 cqe_available         = 0u;
    uint32_t                 live_qps              = 0u;
    uint32_t                 live_mrs              = 0u;
    uint32_t                 live_cqs              = 0u;
    uint32_t                 live_parent_pds       = 0u;
    uint32_t                 live_tds              = 0u;
    uint32_t                 live_base_pds         = 0u;
    uint32_t                 live_ctxs             = 0u;
    bool                     ebusy_order_violation = false;
    std::vector<std::string> lifecycle_log;
};

struct MockHandle {
    uint32_t tag = 0u;
};

struct MockVerbsOps {
    using ContextPtr = MockHandle*;
    using PdPtr      = MockHandle*;
    using TdPtr      = MockHandle*;
    using CqPtr      = MockHandle*;
    using MrPtr      = MockHandle*;
    using QpPtr      = MockHandle*;
    using QpExPtr    = MockHandle*;

    MockVerbsState* st = nullptr;

    ContextPtr open_device(const char* name) const noexcept {
        if (!st || !name) return nullptr;
        ++st->live_ctxs;
        st->lifecycle_log.emplace_back("open_device");
        return new MockHandle{1u};
    }
    void close_device(ContextPtr p) const noexcept {
        if (!p || !st) return;
        if (st->live_base_pds != 0u || st->live_tds != 0u || st->live_parent_pds != 0u ||
            st->live_cqs != 0u || st->live_mrs != 0u || st->live_qps != 0u) {
            st->ebusy_order_violation = true;
        }
        --st->live_ctxs;
        st->lifecycle_log.emplace_back("close_device");
        delete p;
    }

    PdPtr alloc_pd(ContextPtr) const noexcept {
        ++st->live_base_pds;
        st->lifecycle_log.emplace_back("alloc_base_pd");
        return new MockHandle{2u};
    }
    void dealloc_base_pd(PdPtr p) const noexcept {
        if (!p) return;
        if (st->live_parent_pds != 0u || st->live_tds != 0u ||
            st->live_mrs != 0u || st->live_qps != 0u) {
            st->ebusy_order_violation = true;
        }
        --st->live_base_pds;
        st->lifecycle_log.emplace_back("dealloc_base_pd");
        delete p;
    }

    TdPtr alloc_td(ContextPtr, int& err_out) const noexcept {
        if (st->fail_td_eopnotsupp) {
            err_out = EOPNOTSUPP;
            return nullptr;
        }
        err_out = 0;
        ++st->live_tds;
        st->lifecycle_log.emplace_back("alloc_td");
        return new MockHandle{3u};
    }
    void dealloc_td(TdPtr p) const noexcept {
        if (!p) return;
        if (st->live_parent_pds != 0u || st->live_qps != 0u) {
            st->ebusy_order_violation = true;
        }
        --st->live_tds;
        st->lifecycle_log.emplace_back("dealloc_td");
        delete p;
    }

    PdPtr alloc_parent_domain(ContextPtr, PdPtr, TdPtr, int& err_out) const noexcept {
        if (st->fail_parent_pd) {
            err_out = EOPNOTSUPP;
            return nullptr;
        }
        err_out = 0;
        ++st->live_parent_pds;
        st->lifecycle_log.emplace_back("alloc_parent_pd");
        return new MockHandle{4u};
    }
    void dealloc_parent_pd(PdPtr p) const noexcept {
        if (!p) return;
        if (st->live_qps != 0u) {
            st->ebusy_order_violation = true;
        }
        --st->live_parent_pds;
        st->lifecycle_log.emplace_back("dealloc_parent_pd");
        delete p;
    }

    CqPtr create_cq(ContextPtr, uint32_t) const noexcept {
        ++st->live_cqs;
        st->lifecycle_log.emplace_back("create_cq");
        return new MockHandle{5u};
    }
    void destroy_cq(CqPtr p) const noexcept {
        if (!p) return;
        if (st->live_qps != 0u) {
            st->ebusy_order_violation = true;
        }
        --st->live_cqs;
        st->lifecycle_log.emplace_back("destroy_cq");
        delete p;
    }

    MrPtr reg_direct_mr(PdPtr, void*, size_t) const noexcept {
        ++st->live_mrs;
        st->lifecycle_log.emplace_back("reg_mr");
        return new MockHandle{6u};
    }
    void dereg_mr(MrPtr p) const noexcept {
        if (!p) return;
        if (st->live_qps != 0u) {
            st->ebusy_order_violation = true;
        }
        --st->live_mrs;
        st->lifecycle_log.emplace_back("dereg_mr");
        delete p;
    }
    uint32_t mr_lkey(MrPtr) const noexcept { return 0x11112222u; }
    uint32_t mr_rkey(MrPtr) const noexcept { return 0x33334444u; }

    QpPtr create_qp_ex(
        ContextPtr, PdPtr, CqPtr, CqPtr,
        const s16::RoceQpInitConfig&,
        uint32_t& inout_inline,
        int& err_out) const noexcept
    {
        st->probes.push_back(inout_inline);
        if (st->fail_qp_ex_eopnotsupp) {
            err_out = EOPNOTSUPP;
            return nullptr;
        }
        if (inout_inline > st->max_supported_inline) {
            err_out = inout_inline == 512u ? EOPNOTSUPP : EINVAL;
            return nullptr;
        }
        if (st->queried_inline != UINT32_MAX) inout_inline = st->queried_inline;
        err_out = 0;
        ++st->live_qps;
        st->lifecycle_log.emplace_back("create_qp_ex");
        return new MockHandle{7u};
    }
    QpExPtr qp_to_qp_ex(QpPtr q) const noexcept { return q; }

    QpPtr create_qp_legacy(
        PdPtr, CqPtr, CqPtr,
        const s16::RoceQpInitConfig&,
        uint32_t& inout_inline) const noexcept
    {
        st->probes.push_back(inout_inline);
        if (inout_inline > st->max_supported_inline) {
            return nullptr;
        }
        if (st->queried_inline != UINT32_MAX) inout_inline = st->queried_inline;
        ++st->live_qps;
        st->lifecycle_log.emplace_back("create_qp_legacy");
        return new MockHandle{8u};
    }

    void destroy_qp(QpPtr p) const noexcept {
        if (!p) return;
        --st->live_qps;
        st->lifecycle_log.emplace_back("destroy_qp");
        delete p;
    }

    int post_write_with_flag_ex(
        QpExPtr, const s16::RoceChainedWriteFlagReq& r, bool inline_payload) const noexcept
    {
        if (st->inject_enomem_count > 0u) {
            --st->inject_enomem_count;
            return ENOMEM;
        }
        st->last_inline_payload = inline_payload;
        st->last_flag = r.flag_source ? *r.flag_source : r.flag_seq_val;
        if (r.signal_flag) ++st->cqe_available;
        return 0;
    }

    int post_write_with_flag_legacy(
        QpPtr, const s16::RoceChainedWriteFlagReq& r, bool inline_payload,
        s16::RoceLegacyRetry& retry) const noexcept
    {
        MockHandle data{}, flag{};
        return retry.post(r.data_bytes ? &data : &flag, &flag, [&](MockHandle* first, MockHandle** bad) {
            if (st->inject_enomem_count) {
                --st->inject_enomem_count;
                if (first == &data && st->inject_partial) ++st->payload_writes;
                *bad = st->inject_partial ? &flag : first;
                return ENOMEM;
            }
            if (first == &data) ++st->payload_writes;
            ++st->flag_writes;
            st->last_inline_payload = inline_payload;
            st->last_flag = r.flag_source ? *r.flag_source : r.flag_seq_val;
            if (r.signal_flag) ++st->cqe_available;
            return 0;
        });
    }

    int poll_cq_batch(CqPtr, uint32_t max_wcs, s16::RoceWcError& error) const noexcept {
        if (st->wc_error.status) {
            const s16::RoceWcError batch[] = {{}, st->wc_error, {9u, 0xacu, 999u, 33u}};
            return s16::roce_check_wc_batch(batch, 3, error);
        }
        const uint32_t n = std::min(st->cqe_available, max_wcs);
        st->cqe_available -= n;
        return static_cast<int>(n);
    }
};

void test_legacy_bad_wr_and_completion_provenance() {
    using namespace s16;
    alignas(64) uint8_t slab[1024]{};
    for (bool partial : {false, true}) {
        MockVerbsState st{};
        RoceHcaDomainT<MockVerbsOps> dom(MockVerbsOps{&st});
        S16_CHECK(dom.init_hca_and_direct_mr("mock", slab, sizeof(slab), 256u, false));
        uint32_t qp = 0u;
        S16_CHECK(dom.create_peer_qp(1u, {}, qp));
        S16_CHECK(!dom.qp_slot(qp).uses_qp_ex);
        RoceChainedWriteFlagReq req{};
        req.local_data_addr = reinterpret_cast<uint64_t>(slab);
        req.data_bytes = sizeof(slab);
        req.flag_seq_val = 19u;
        req.signal_flag = true;
        st.inject_partial = partial;
        st.inject_enomem_count = 3u;
        S16_CHECK(dom.post_chained_write_with_flag(qp, req));
        S16_CHECK(dom.stats().enomem_retries == 3u && dom.stats().posts_legacy == 1u);
        S16_CHECK(st.payload_writes == 1u && st.flag_writes == 1u && st.last_flag == 19u);
        S16_CHECK(dom.poll_send_cq() == 1 && dom.pending_signaled_sends() == 0u);

        st.wc_error = {12u, 0x68u, (7ULL << 56u) | 123u, 47u};
        for (bool from_post : {false, true}) {
            RoceWcError error{};
            if (from_post) {
                st.inject_enomem_count = 1u;
                S16_CHECK(!dom.post_chained_write_with_flag(qp, req, nullptr, &error));
            } else {
                S16_CHECK(dom.poll_send_cq(8u, &error) == -1);
            }
            S16_CHECK(error.status == 12u && error.vendor_err == 0x68u);
            S16_CHECK(error.wr_id == st.wc_error.wr_id && error.qp_num == 47u);
        }
    }
    RoceLegacyRetry retry{};
    MockHandle head{}, flag{};
    // Missing bad_wr gives no safe retry boundary.
    S16_CHECK(retry.post(&head, &flag, [](auto*, auto**) { return ENOMEM; }) == EIO);
}

void test_td_verbs_probing_fallback_and_reverse_teardown() {
    using namespace s16;

    alignas(64) uint8_t dummy_slab[4096]{};

    /* Case A: Full TD + QP_EX path, inline cap 256, ENOMEM retry,
     * and strict reverse-order teardown verification (`qp -> mr -> cq -> parent_pd -> td -> base_pd -> ctx`) */
    {
        MockVerbsState st{};
        st.max_supported_inline = 256u;
        st.inject_enomem_count  = 3u;
        st.cqe_available        = 2u;

        RoceHcaDomainT<MockVerbsOps> dom(MockVerbsOps{&st});
        std::string err;
        S16_CHECK(dom.init_hca_and_direct_mr("rocep1s0f0", dummy_slab, sizeof(dummy_slab), 256u, true, &err));
        S16_CHECK(dom.stats().td_active);
        S16_CHECK(dom.lkey() == 0x11112222u && dom.rkey() == 0x33334444u);

        RoceQpInitConfig qcfg{};
        uint32_t qp0 = 0u, qp1 = 0u;
        S16_CHECK(dom.create_peer_qp(1u, qcfg, qp0, &err));
        S16_CHECK(dom.create_peer_qp(3u, qcfg, qp1, &err));
        S16_CHECK(dom.stats().probed_inline_bytes == 256u);

        /* Post inline <= 256B with 3 transient ENOMEM retries */
        RoceChainedWriteFlagReq req{};
        req.local_data_addr  = reinterpret_cast<uint64_t>(dummy_slab);
        req.local_data_lkey  = dom.lkey();
        req.remote_data_addr = 0x100000ULL;
        req.data_bytes       = 128u;
        req.remote_flag_addr = 0x100F00ULL;
        req.flag_seq_val     = 1ULL;
        req.remote_rkey      = 0x33334444u;
        S16_CHECK(dom.post_chained_write_with_flag(qp0, req));
        S16_CHECK(dom.stats().posts_td_ex == 1u);
        S16_CHECK(dom.stats().inline_payloads == 1u);
        S16_CHECK(dom.stats().enomem_retries == 3u);

        /* Post > 256B (SGE non-inline path) */
        req.data_bytes   = 1024u;
        req.flag_seq_val = 2ULL;
        S16_CHECK(dom.post_chained_write_with_flag(qp1, req));
        S16_CHECK(dom.stats().posts_td_ex == 2u);
        S16_CHECK(dom.stats().inline_payloads == 1u);

        // A local pair must stay a single, non-inline payload WR even
        // when the two fragments are individually small enough to inline.
        req.local_pair_addr = reinterpret_cast<uint64_t>(dummy_slab + 2048);
        req.data_bytes = 127u;
        S16_CHECK(!dom.post_chained_write_with_flag(qp1, req));
        req.data_bytes = 128u;
        S16_CHECK(dom.post_chained_write_with_flag(qp1, req));
        S16_CHECK(dom.stats().posts_td_ex == 3u && dom.stats().inline_payloads == 1u);

        /* Abort-flag short-circuit during ENOMEM */
        st.inject_enomem_count = 10u;
        std::atomic<bool> abort_now{true};
        S16_CHECK(!dom.post_chained_write_with_flag(qp0, req, &abort_now));

        st.lifecycle_log.clear();
        dom.teardown_reverse_order();

        S16_CHECK(!st.ebusy_order_violation);
        S16_CHECK(st.live_qps == 0u && st.live_mrs == 0u && st.live_cqs == 0u &&
                  st.live_parent_pds == 0u && st.live_tds == 0u &&
                  st.live_base_pds == 0u && st.live_ctxs == 0u);

        const std::vector<std::string> expected_teardown = {
            "destroy_qp",
            "destroy_qp",
            "dereg_mr",
            "destroy_cq",
            "dealloc_parent_pd",
            "dealloc_td",
            "dealloc_base_pd",
            "close_device"
        };
        S16_CHECK(st.lifecycle_log == expected_teardown);
    }

    /* Case B: EOPNOTSUPP fallback on alloc_td and create_qp_ex. */
    for (int mode = 0; mode < 3; ++mode) {
        MockVerbsState st{};
        st.max_supported_inline  = 128u;
        st.fail_td_eopnotsupp    = (mode == 0);
        st.fail_parent_pd        = (mode == 1);
        st.fail_qp_ex_eopnotsupp = (mode == 2);

        RoceHcaDomainT<MockVerbsOps> dom(MockVerbsOps{&st});
        S16_CHECK(dom.init_hca_and_direct_mr("roceP2p1s0f1", dummy_slab, sizeof(dummy_slab)));
        uint32_t qp0 = 0u;
        S16_CHECK(dom.create_peer_qp(2u, RoceQpInitConfig{}, qp0));
        S16_CHECK(!dom.stats().td_active);
        S16_CHECK(dom.stats().probed_inline_bytes == 64u);

        RoceChainedWriteFlagReq req{};
        req.local_data_addr = reinterpret_cast<uint64_t>(dummy_slab);
        req.data_bytes      = 64u;
        req.flag_seq_val    = 7ULL;
        S16_CHECK(dom.post_chained_write_with_flag(qp0, req));
        S16_CHECK(dom.stats().posts_legacy == 1u);
        req.local_pair_addr = reinterpret_cast<uint64_t>(dummy_slab + 2048);
        S16_CHECK(dom.post_chained_write_with_flag(qp0, req));
        S16_CHECK(dom.stats().posts_legacy == 2u && dom.stats().inline_payloads == 1u);
        RoceQpInitConfig single{};
        single.max_send_sge = 1u;
        uint32_t qp1 = 0u;
        S16_CHECK(dom.create_peer_qp(3u, single, qp1));
        S16_CHECK(!dom.post_chained_write_with_flag(qp1, req));
        S16_CHECK(dom.post_chained_write_with_flag(qp0, req));
        dom.teardown_reverse_order();
        S16_CHECK(!st.ebusy_order_violation);
        S16_CHECK(st.live_ctxs == 0u && st.live_tds == 0u && st.live_parent_pds == 0u);
    }

    // Exercise every rung on both verbs paths. A zero grant still carries
    // the sequence through a registered SGE, even for credit-only posts.
    constexpr std::array<uint32_t, 4> caps{512u, 256u, 64u, 0u};
    for (const bool extended : {false, true}) {
        for (size_t i = 0; i < caps.size(); ++i) {
            MockVerbsState st{};
            st.max_supported_inline = caps[i];
            RoceHcaDomainT<MockVerbsOps> dom(MockVerbsOps{&st});
            S16_CHECK(dom.init_hca_and_direct_mr("mock", dummy_slab, sizeof(dummy_slab), 256u, extended));
            uint32_t qp = 0u;
            S16_CHECK(dom.create_peer_qp(1u, {}, qp));
            S16_CHECK(st.probes.size() == i + 1u && std::equal(st.probes.begin(), st.probes.end(), caps.begin()));
            S16_CHECK(dom.qp_slot(qp).uses_qp_ex == extended);
            S16_CHECK(dom.qp_slot(qp).max_inline_data == caps[i]);
            RoceChainedWriteFlagReq req{};
            req.local_data_addr = reinterpret_cast<uint64_t>(dummy_slab);
            req.local_data_lkey = dom.lkey();
            if (!caps[i]) {
                S16_CHECK(!dom.post_chained_write_with_flag(qp, req));
                req.flag_source = reinterpret_cast<uint64_t*>(dummy_slab + 2048);
            }
            uint32_t inline_count = 0u;
            for (uint32_t n : {0u, 64u, 448u, 455u, 512u, 513u, 910u}) {
                req.data_bytes = n;
                ++req.flag_seq_val;
                S16_CHECK(dom.post_chained_write_with_flag(qp, req));
                S16_CHECK(st.last_flag == req.flag_seq_val);
                if (n && n <= caps[i]) ++inline_count;
                S16_CHECK(dom.stats().inline_payloads == inline_count);
                if (!caps[i]) S16_CHECK(!st.cqe_available && !dom.pending_signaled_sends());
            }
            // A later QP can have a different grant. In particular, zero
            // on the first QP must remain the conservative domain minimum.
            st.max_supported_inline = 512u;
            st.queried_inline = 480u;
            S16_CHECK(dom.create_peer_qp(3u, {}, qp));
            S16_CHECK(dom.qp_slot(qp).max_inline_data == 480u);
            S16_CHECK(dom.stats().probed_inline_bytes == std::min(480u, caps[i]));
            req.flag_source = nullptr;
            for (uint32_t bytes : {455u, 480u, 481u, 512u}) {
                req.data_bytes = bytes;
                S16_CHECK(dom.post_chained_write_with_flag(qp, req));
                S16_CHECK(st.last_inline_payload == (bytes <= 480u));
            }
        }
    }
}

void test_connectx7_rdma_write_inline_limit() {
    using namespace s16;
    alignas(64) uint8_t slab[1024]{};
    for (bool extended : {false, true}) {
        MockVerbsState st{};
        st.queried_inline = 956u; // mlx5 reports the larger SEND capability.
        RoceHcaDomainT<MockVerbsOps> dom(MockVerbsOps{&st});
        S16_CHECK(dom.init_hca_and_direct_mr("mock", slab, sizeof(slab), 256u, extended));
        uint32_t qp = 0u;
        S16_CHECK(dom.create_peer_qp(1u, {}, qp));
        S16_CHECK(st.probes.size() == 1u && st.probes.front() == 512u);
        S16_CHECK(dom.qp_slot(qp).max_inline_data == 956u);
        S16_CHECK(dom.qp_slot(qp).uses_qp_ex == extended);
        RoceChainedWriteFlagReq req{};
        req.local_data_addr = reinterpret_cast<uint64_t>(slab);
        req.local_data_lkey = dom.lkey();
        // Both verbs paths use inline_payload to set IBV_SEND_INLINE.
        // A 217-token command occupies 948–956 bytes including the envelope.
        for (uint32_t n : {448u, 948u, 512u, 956u, 8u, 513u}) {
            req.data_bytes = n;
            ++req.flag_seq_val;
            S16_CHECK(dom.post_chained_write_with_flag(qp, req));
            S16_CHECK(st.last_inline_payload == (n <= 512u));
            S16_CHECK(st.last_flag == req.flag_seq_val);
        }
    }
}

/* ============================================================================
 * 2. RoCEv2 GID, MTU Override, CPU Affinity, Adaptive Idle Nap & Host Guard
 * ============================================================================ */

void test_roce_policy_affinity_and_adaptive_nap() {
    using namespace s16;

    constexpr int32_t order[] = {19, 18, 17, 16, 5, 7, 15, 6};
    S16_CHECK(Gb10CpuAffinity::kDefaultReductionHelpers == 6u);
    static_assert(std::size(order) == std::size(Gb10CpuAffinity::kGb10PcoreHelpers));
    uint32_t busy = (1u << Gb10CpuAffinity::kDefaultX925SwitchProxyCpu) | (1u << 9u);
    for (size_t lane = 0u; lane < std::size(order); ++lane) {
        const auto core = Gb10CpuAffinity::kGb10PcoreHelpers[lane];
        S16_CHECK(core == order[lane] && Gb10CpuAffinity::is_x925_pcore(core));
        S16_CHECK(!(busy & (1u << core)));
        busy |= 1u << core;
        if (lane < Gb10CpuAffinity::kDefaultReductionHelpers) {
            S16_CHECK(uint32_t(core) != Gb10CpuAffinity::kDefaultX925DirectProxyCpu);
            S16_CHECK(uint32_t(core) != Gb10CpuAffinity::kDefaultX925CtrlWorkerCpu);
        }
    }
    S16_CHECK(is_roce_v2_gid_type_string("RoCE v2"));
    S16_CHECK(is_roce_v2_gid_type_string("RoCE v2\n"));
    S16_CHECK(!is_roce_v2_gid_type_string("IB/RoCE v1\n"));
    S16_CHECK(strip_ipv4_cidr_prefix("198.18.11.18/24") == "198.18.11.18");

    const S16ClusterTopology topo = S16ClusterTopology::default_spark16();
    ::unsetenv("S16_IBV_PATH_MTU");
    S16_CHECK(resolve_roce_path_mtu(topo) == S16IbvMtu::kMtu1024);
    ::setenv("S16_IBV_PATH_MTU", "4096", 1);
    S16_CHECK(resolve_roce_path_mtu(topo) == S16IbvMtu::kMtu4096);
    ::unsetenv("S16_IBV_PATH_MTU");

    /* CPU affinity spec parser for Cortex-A725 (core 4) & Cortex-X925 (cores 8, 6, 15) */
    S16_CHECK(parse_proxy_cpu_spec("a725") == 4);
    S16_CHECK(parse_proxy_cpu_spec("auto") == 4);
    S16_CHECK(parse_proxy_cpu_spec("x925_sw") == 8);
    S16_CHECK(AdaptiveProxyNapConfig{}.sw_proxy_cpu == 8);
    S16_CHECK(parse_proxy_cpu_spec("x925_ctrl") == 6);
    S16_CHECK(parse_proxy_cpu_spec("x925_dr") == 15);
    S16_CHECK(parse_proxy_cpu_spec("19") == 19);
    S16_CHECK(parse_proxy_cpu_spec("-1") == -1);
    S16_CHECK(Gb10CpuAffinity::is_a725_ecore(4u));
    S16_CHECK(Gb10CpuAffinity::is_x925_pcore(5u) && Gb10CpuAffinity::is_x925_pcore(15u));
    S16_CHECK(pin_current_thread_to_cpu(5));

    /* AdaptiveIdleNapController: 50ms hot spin -> 50us light nap -> 1000us deep nap @ 2000ms */
    AdaptiveProxyNapConfig ncfg{};
    AdaptiveIdleNapController nap(ncfg, 1000ULL);
    S16_CHECK(nap.evaluate_sleep_us(1000ULL + 10000000ULL) == 0u);   /* 10 ms -> HotSpin */
    S16_CHECK(nap.phase() == ProxyNapPhase::kHotSpin);
    S16_CHECK(nap.evaluate_sleep_us(1000ULL + 49999999ULL) == 0u);   /* 49.999 ms -> HotSpin */
    S16_CHECK(nap.evaluate_sleep_us(1000ULL + 50000000ULL) == 50u);  /* 50.0 ms -> LightNap */
    S16_CHECK(nap.phase() == ProxyNapPhase::kLightNap);
    S16_CHECK(nap.evaluate_sleep_us(1000ULL + 50000000ULL, 1u) == 0u);/* pending send -> 0 us! */
    S16_CHECK(nap.evaluate_sleep_us(1000ULL + 2000000000ULL) == 1000u);/* 2.0 s -> DeepNap */
    S16_CHECK(nap.phase() == ProxyNapPhase::kDeepNap);

    nap.note_activity(2005000000ULL);
    S16_CHECK(nap.phase() == ProxyNapPhase::kHotSpin);
    S16_CHECK(nap.wakeups_from_nap() == 1ULL);
    S16_CHECK(nap.evaluate_sleep_us(2010000000ULL) == 0u);

#if !defined(S16_HAS_IBVERBS)
    /* On macOS / non-ibverbs hosts, IbverbsK2K8Fabric fails closed cleanly without crashing */
    const DirectSlabLayout layout = DirectSlabLayout::compute(16u, 65536u);
    AlignedSlab slab(layout.total_slab_bytes);
    auto ibv_fab = create_ibverbs_k2k8_fabric();
    std::string err;
    S16_CHECK(!ibv_fab->init(topo, 0u, slab.ptr, layout, {}, &err));
    S16_CHECK(!err.empty());
#endif
}

/* ============================================================================
 * 3. Live 16-Thread Skew-Tolerant Wired 8-Neighbor K_2 □ K_8 TCP Bootstrap Mesh
 * ============================================================================ */

uint16_t find_ephemeral_port_block_16() {
#if defined(__linux__) || defined(__APPLE__)
    const uint32_t pid_jitter = ((static_cast<uint32_t>(::getpid()) * 37u) % 15000u) & ~31u;
    for (uint32_t step = 0u; step < 600u; ++step) {
        const uint16_t base = static_cast<uint16_t>(35000u + ((pid_jitter + step * 32u) % 22000u));
        bool all_free = true;
        std::vector<int> fds;
        for (uint16_t r = 0u; r < 16u; ++r) {
            const int fd = ::socket(AF_INET, SOCK_STREAM, 0);
            if (fd < 0) { all_free = false; break; }
            int one = 1;
            (void)::setsockopt(fd, SOL_SOCKET, SO_REUSEADDR, &one, sizeof(one));
            struct sockaddr_in addr{};
            addr.sin_family      = AF_INET;
            addr.sin_port        = htons(static_cast<uint16_t>(base + r));
            addr.sin_addr.s_addr = htonl(INADDR_LOOPBACK);
            if (::bind(fd, reinterpret_cast<struct sockaddr*>(&addr), sizeof(addr)) != 0) {
                ::close(fd);
                all_free = false;
                break;
            }
            fds.push_back(fd);
        }
        for (int fd : fds) ::close(fd);
        if (all_free) return base;
    }
#endif
    return 42500u;
}

void test_16rank_wired_8neighbor_tcp_bootstrap_mesh() {
    using namespace s16;

    const S16ClusterTopology topo = S16ClusterTopology::default_spark16();
    const uint16_t port_base = find_ephemeral_port_block_16();

    std::atomic<uint32_t> failures{0u};
    std::array<uint64_t, 16> voted_min_ram{};
    std::vector<std::thread> threads;
    threads.reserve(16u);

    for (uint32_t r = 0u; r < 16u; ++r) {
        threads.emplace_back([&, r]() {
            /* Inject staggered startup skew (0..24 ms) across ranks */
            AdaptiveIdleNapController::sleep_us((r % 6u) * 4000u);

            K2K8WiredBootstrapMesh mesh;
            std::string err;
            if (!mesh.connect_8neighbor_mesh(topo, r, 60000u, true, port_base, &err)) {
                std::fprintf(stderr, "Rank %u bootstrap connect failed: %s\n", r, err.c_str());
                failures.fetch_add(1u);
                return;
            }

            /* Verify ONLY the 8 physical K2xK8 wired neighbors have open TCP sockets! */
            uint32_t connected = 0u;
            for (uint32_t p = 0u; p < 16u; ++p) {
                const bool expect_neighbor =
                    (p != r) &&
                    ((topo.entry(p).island_group == topo.entry(r).island_group) ||
                     (p == topo.entry(r).direct_peer_rank));
                if (mesh.is_connected_neighbor(p) != expect_neighbor) {
                    failures.fetch_add(1u);
                    return;
                }
                if (expect_neighbor) ++connected;
            }
            if (connected != 8u) {
                failures.fetch_add(1u);
                return;
            }

            /* Exchange 112B QP/Direct-MR bundles across all 8 wired neighbors */
            RoceNeighborWireBundle out_b[16]{};
            RoceNeighborWireBundle in_b[16]{};
            for (uint32_t p = 0u; p < 16u; ++p) {
                if (!mesh.is_connected_neighbor(p)) continue;
                out_b[p].magic                   = kBootstrapWireMagic;
                out_b[p].src_rank                = r;
                out_b[p].dst_rank                = p;
                out_b[p].world_size              = 16u;
                out_b[p].mr_info.vaddr           = 0x700000000000ULL + (static_cast<uint64_t>(r) << 32u);
                out_b[p].mr_info.slab_bytes      = 33554432u;
                out_b[p].mr_info.layout_checksum = 0xCAFEBABEu;
                out_b[p].rail_qp[0].qpn          = 1000u + r * 10u + 0u;
                out_b[p].rail_qp[1].qpn          = 1000u + r * 10u + 1u;
            }
            if (!mesh.exchange_neighbor_qp_bundles(out_b, in_b, &err)) {
                failures.fetch_add(1u);
                return;
            }
            for (uint32_t p = 0u; p < 16u; ++p) {
                if (!mesh.is_connected_neighbor(p)) continue;
                if (in_b[p].rail_qp[0].qpn != 1000u + p * 10u ||
                    in_b[p].mr_info.layout_checksum != 0xCAFEBABEu) {
                    failures.fetch_add(1u);
                    return;
                }
            }

            /* 2-Hop wired StartupAgreement AllGather + worst-rank MemAvailable vote */
            StartupAgreement agree{};
            agree.protocol_rev       = kStartupProtocolRev;
            agree.abi_version        = 1u;
            agree.world_size         = 16u;
            agree.ep_size            = 16u;
            agree.moe_tp_size        = 1u;
            agree.active_ibv_mtu     = static_cast<uint8_t>(S16IbvMtu::kMtu1024);
            agree.gid_index          = 3u;
            agree.flags              = kStartupFlagOwnerCache8 | kStartupFlagDeltaLogKda;
            agree.max_slots          = 64u;
            agree.max_graph_m        = 192u;
            agree.max_tree_nodes     = 24u;
            agree.max_model_len      = S16_K31_MAX_POSITION_EMBEDDINGS;
            agree.kv_pool_tokens     = S16_K31_VERIFIED_KV_POOL_TOKENS;
            agree.min_avail_ram_bytes= (114ULL << 30) + static_cast<uint64_t>(r) * (256ULL << 20);
            agree.pack_digest        = 0x1122334455667788ULL;
            agree.model_cfg_digest   = 0x99AABBCCDDEEFF00ULL;
            agree.runtime_env_digest = 0x123456789ABCDEF0ULL;
            agree.topo_digest        = topo.fnv1a64_digest();

            StartupAgreement all_peers[16]{};
            if (!mesh.allgather_startup_agreements_2hop(agree, all_peers, &err)) {
                std::fprintf(stderr, "Rank %u StartupAgreement failed: %s\n", r, err.c_str());
                failures.fetch_add(1u);
                return;
            }
            voted_min_ram[r] = agree_cluster_min_avail_ram(all_peers, 16u);

            if (!mesh.barrier_2hop(&err)) {
                failures.fetch_add(1u);
                return;
            }
        });
    }
    for (auto& th : threads) th.join();

    S16_CHECK(failures.load() == 0u);
    for (uint32_t r = 0u; r < 16u; ++r) {
        S16_CHECK(voted_min_ram[r] == (114ULL << 30));
    }
}

/* ============================================================================
 * 4. 16-Thread 2-Hop Wired RDMA Control Ring ("S16M", "S16B" Bursts, >48 Credits)
 *    & GPU-Doorbell CPU Proxy Execution
 * ============================================================================ */

// No background proxy. Tests control exactly when a slot arrives or a post fails.
struct ControlTestFabric final : s16::K2K8BaseFabric {
    using K2K8BaseFabric::latch_fault;
    bool fail_post = false;
    uint32_t posts = 0;
    bool init(const s16::S16ClusterTopology& topo, uint32_t rank, void* slab,
              const s16::DirectSlabLayout& layout, const s16::AdaptiveProxyNapConfig& nap = {},
              std::string* error = nullptr) override {
        return init_base_slab_state(topo, rank, slab, layout, nap, error);
    }
    void shutdown() noexcept override {}
    bool exchange_startup_agreements(const s16::StartupAgreement&, s16::StartupAgreement*,
                                     std::string*) override { return false; }
    bool transport_post_write_with_flag(uint32_t, s16::S16HcaRole, size_t, size_t, size_t, size_t,
                                        uint64_t, bool, std::string*, s16::RoceWriteOptions) override {
        ++posts;
        return !fail_post;
    }
    bool transport_finish_tracked_writes() noexcept override { return true; }
    void inject_first_flag(uint64_t seq) {
        auto* flag = reinterpret_cast<uint64_t*>(slab_base_ + ctrl_slot_flag_slab_offset(0u));
        __atomic_store_n(flag, seq, __ATOMIC_RELEASE);
    }
    bool credits_exhausted() const {
        return !ctrl_credits_.can_post() && !ctrl_sync_floor_seq_ && !ctrl_credits_.acked_seq;
    }
};

void test_control_credits_and_overrun() {
    using namespace s16;
    const auto topo = S16ClusterTopology::default_spark16();
    const auto layout = DirectSlabLayout::compute(16u, 16384u);
    AlignedSlab slab(layout.total_slab_bytes);
    ControlTestFabric root;
    S16_CHECK(root.init(topo, 0u, slab.ptr, layout));
    StepCmdHeader hdr{};
    hdr.magic = kStepCmdMagic;
    for (uint32_t i = 1u; i <= RdmaCtrlRingConfig::kCreditWindow; ++i) {
        hdr.step_seq = i;
        S16_CHECK(root.bcast_ctrl_cmd(hdr, nullptr, 0u));
    }
    S16_CHECK(root.credits_exhausted());
    S16_CHECK(root.pair_ag16(1, nullptr, 0, nullptr));
    S16_CHECK(root.alltoall_16(2, nullptr, 0, nullptr));
    S16_CHECK(root.rs16_bf16(3, nullptr, nullptr, 0));
    S16_CHECK(root.ar16_bf16(4, nullptr, nullptr, 0));
    S16_CHECK(root.ar16_f32(5, nullptr, nullptr, 0));
    S16_CHECK(root.ar16_f32_to_bf16(6, nullptr, nullptr, 0));
    S16_CHECK(root.pair_local_ar2_f32_to_bf16(7, nullptr, nullptr, 0));
    S16_CHECK(root.owner_cache_gather_queries(8, 0, nullptr, 0, nullptr));
    S16_CHECK(root.owner_cache_scatter_outputs(9, 0, nullptr, 0, nullptr));
    S16_CHECK(root.credits_exhausted());
    // Only the sibling participates, even though this rank is in a 16-rank world.
    const uint32_t sibling = topo.intra_switch_sibling_rank(0u);
    const auto slot = GpuDirectRingControl::slot_index_for_seq(1u);
    root.ring_control()->slots[slot].peer_rx_flag[sibling][0].seq = 1u;
    float in = 1.f;
    bf16_t out[16]{};
    S16_CHECK(root.pair_local_ar2_f32_to_bf16(10, &in, out, 1));
    S16_CHECK(root.credits_exhausted());
    root.fail_post = true;
    float gathered[16]{};
    S16_CHECK(!root.pair_ag16(11, &in, sizeof(in), gathered));
    S16_CHECK(root.credits_exhausted());
    root.fail_post = false;
    root.ring_control()->fault.timeout_ns = 1000000u;
    std::string error;
    S16_CHECK(!root.bcast_ctrl_cmd(hdr, nullptr, 0u, &error));
    S16_CHECK(error.find("ACK timeout") != std::string::npos);

    for (const uint32_t rank : {1u, topo.island_b_ctrl_relay_rank(), 4u}) {
        ControlTestFabric worker;
        S16_CHECK(worker.init(topo, rank, slab.ptr, layout));
        worker.inject_first_flag(RdmaCtrlRingConfig::kNumSlots + 1u);
        bool timed_out = false;
        S16_CHECK(!worker.poll_ctrl_cmd(hdr, nullptr, 0u, 5000u, timed_out, &error));
        S16_CHECK(!timed_out && worker.posts == 0u && error.find("overrun") != std::string::npos);
        const auto& fault = worker.ring_control()->fault;
        S16_CHECK(fault.status == static_cast<uint32_t>(RingFaultStatus::kCtrlOverrun));
        S16_CHECK(fault.fault_seq == 1u);
    }
}

void test_first_fault_ownership() {
    using namespace s16;
    const auto topo = S16ClusterTopology::default_spark16();
    const auto layout = DirectSlabLayout::compute(16u, 16384u);
    AlignedSlab slab(layout.total_slab_bytes);
    ControlTestFabric fabric;
    S16_CHECK(fabric.init(topo, 0u, slab.ptr, layout));
    std::atomic<bool> go{false};
    std::vector<std::thread> pollers;
    for (uint32_t r = 1; r < 16u; ++r) {
        pollers.emplace_back([&, r] {
            while (!go.load(std::memory_order_acquire)) std::this_thread::yield();
            const RoceWcError wc{r + 1u, r + 2u, (static_cast<uint64_t>(r) << 56u) | (r + 3u), r + 4u};
            fabric.latch_fault(RingFaultStatus::kIbvWcError, 0u, static_cast<S16HcaRole>(r % 4u), 0u, wc);
        });
    }
    go.store(true, std::memory_order_release);
    for (auto& t : pollers) t.join();
    fabric.latch_fault(RingFaultStatus::kTimeout, 0u, S16HcaRole::kSwitchRail0, 0u);
    const auto& f = fabric.ring_control()->fault;
    S16_CHECK(f.fault_claimed && f.status == static_cast<uint32_t>(RingFaultStatus::kIbvWcError));
    const auto winner = f.fault_rank;
    S16_CHECK(winner > 0u && winner < 16u && f.fault_rail == winner % 4u);
    S16_CHECK(f.wc_status == winner + 1u && f.vendor_err == winner + 2u);
    S16_CHECK(f.fault_seq == winner + 3u && f.qp_num == winner + 4u);
    S16_CHECK(f.wr_id == ((static_cast<uint64_t>(winner) << 56u) | (winner + 3u)));
}

void test_ctrl_burst_completion_interval() {
    using namespace s16;

    // Two frames on the same simulated queue pair arrive 200 ms apart.
    // Either frame fits a 300 ms poll, but both together exceed it.
    S16ClusterTopology topo = S16ClusterTopology::default_spark16();
    topo.world_size = 2u;
    const auto layout = DirectSlabLayout::compute(topo.world_size, 65536u);
    SimFabricFaultConfig cfg{};
    cfg.synthetic_delay_us = 200000u;
    auto hub = create_simulated_k2k8_hub(topo.world_size, cfg);
    AlignedSlab tx_slab(layout.total_slab_bytes), rx_slab(layout.total_slab_bytes);
    auto sender = create_simulated_k2k8_fabric(hub);
    auto receiver = create_simulated_k2k8_fabric(hub);
    S16_CHECK(sender->init(topo, 0u, tx_slab.ptr, layout));
    S16_CHECK(receiver->init(topo, 1u, rx_slab.ptr, layout));

    constexpr uint32_t bytes = RdmaCtrlRingConfig::kSlotBytes;
    std::vector<int32_t> tx(bytes / sizeof(int32_t), 17), rx(tx.size());
    tx.back() = 23;
    StepCmdHeader hdr{};
    hdr.magic = kStepCmdMagic;
    hdr.opcode = static_cast<uint16_t>(StepOpcode::CMD_FORWARD_PREFILL);
    hdr.flags = kStepFlagCompactPrefill;
    hdr.count = static_cast<uint32_t>(tx.size());
    hdr.payload_bytes = bytes;
    hdr.step_seq = 1u;
    S16_CHECK(sender->bcast_ctrl_cmd(hdr, tx.data(), bytes));
    StepCmdHeader received{};
    bool timed_out = false;
    S16_CHECK(receiver->poll_ctrl_cmd(received, rx.data(), bytes, 300000ULL, timed_out));
    S16_CHECK(!timed_out && received.step_seq == hdr.step_seq && rx == tx);
    receiver->shutdown();
    sender->shutdown();
}

void test_16rank_ctrl_ring_bursts_credits_and_gpu_proxy() {
    using namespace s16;

    const S16ClusterTopology topo = S16ClusterTopology::default_spark16();
    const DirectSlabLayout layout = DirectSlabLayout::compute(16u, 65536u);

    SimFabricFaultConfig fcfg{};
    fcfg.randomize_inter_qp_order = true;
    auto hub = create_simulated_k2k8_hub(16u, fcfg);

    std::vector<std::unique_ptr<AlignedSlab>> slabs;
    std::vector<std::unique_ptr<S16Fabric>> fabrics;
    for (uint32_t r = 0u; r < 16u; ++r) {
        slabs.push_back(std::make_unique<AlignedSlab>(layout.total_slab_bytes));
        fabrics.push_back(create_simulated_k2k8_fabric(hub));
        std::string err;
        S16_CHECK(fabrics[r]->init(topo, r, slabs[r]->ptr, layout, {}, &err));
    }

    /* Prepare a 900 KiB multi-frame "S16B" prefill burst (> 320 KiB single-slot limit -> 3 frames) */
    constexpr size_t kBurstElems = 230400u; /* 900 KiB of int32 token IDs */
    std::vector<int32_t> golden_burst(kBurstElems);
    for (size_t i = 0u; i < kBurstElems; ++i) {
        golden_burst[i] = static_cast<int32_t>((i * 73u + 19u) % S16_K31_VOCAB_SIZE);
    }

    // A resume carries the whole prompt. A park carries all committed
    // tokens, including a partial page. Both can exceed the old 8-frame cap.
    constexpr uint32_t prompt = S16_K31_MAX_POSITION_EMBEDDINGS - 1u;
    auto radix_payload = [](uint32_t num_tokens) {
        // slot, 64-bit salt, count, packed token IDs (no struct padding)
        std::vector<uint32_t> body{2u, 17u, 0u, num_tokens};
        body.reserve(body.size() + num_tokens);
        for (uint32_t i = 0; i < num_tokens; ++i)
            body.push_back((i * 31u + 5u) % S16_K31_VOCAB_SIZE);
        return body;
    };
    const auto resume = radix_payload(prompt);
    const auto park = radix_payload(prompt - 16u);

    std::atomic<uint32_t> worker_errors{0u};
    std::vector<std::thread> threads;
    threads.reserve(16u);

    for (uint32_t r = 0u; r < 16u; ++r) {
        threads.emplace_back([&, r]() {
            S16Fabric* fab = fabrics[r].get();
            std::string err;

            /* A. StartupAgreement verification over SimulatedK2K8Hub */
            StartupAgreement loc{};
            loc.protocol_rev   = kStartupProtocolRev;
            loc.abi_version    = 1u;
            loc.world_size     = 16u;
            loc.ep_size        = 16u;
            loc.moe_tp_size    = 1u;
            loc.active_ibv_mtu = static_cast<uint8_t>(S16IbvMtu::kMtu1024);
            loc.gid_index      = 3u;
            loc.max_slots      = 64u;
            loc.topo_digest    = topo.fnv1a64_digest();
            StartupAgreement peers[16]{};
            if (!fab->exchange_startup_agreements(loc, peers, &err)) {
                worker_errors.fetch_add(1u);
                return;
            }

            /* B. 60 back-to-back inline "S16M" commands (> 48-credit window WITHOUT collectives!) */
            constexpr uint32_t kInlineCmds = 60u;
            if (r == 0u) {
                for (uint32_t step = 1u; step <= kInlineCmds; ++step) {
                    WireRowMeta row{static_cast<int32_t>(step & 63u),
                                    static_cast<int32_t>(step * 10u),
                                    static_cast<int32_t>(step + 100u),
                                    -1};
                    StepCmdHeader hdr{};
                    hdr.magic         = kStepCmdMagic;
                    hdr.opcode        = static_cast<uint16_t>(StepOpcode::CMD_FORWARD_DECODE);
                    hdr.count         = 1u;
                    hdr.payload_bytes = sizeof(row);
                    hdr.step_seq      = step;
                    if (!fab->bcast_ctrl_cmd(hdr, &row, sizeof(row), &err)) {
                        worker_errors.fetch_add(1u);
                        return;
                    }
                }

                /* C. Broadcast 900 KiB multi-frame "S16B" prefill burst */
                StepCmdHeader bhdr{};
                bhdr.magic         = kStepCmdMagic;
                bhdr.opcode        = static_cast<uint16_t>(StepOpcode::CMD_FORWARD_PREFILL);
                bhdr.flags         = kStepFlagCompactPrefill;
                bhdr.count         = static_cast<uint32_t>(kBurstElems);
                bhdr.payload_bytes = static_cast<uint32_t>(kBurstElems * sizeof(int32_t));
                bhdr.step_seq      = kInlineCmds + 1u;
                if (!fab->bcast_ctrl_cmd(
                        bhdr, golden_burst.data(), kBurstElems * sizeof(int32_t), &err)) {
                    worker_errors.fetch_add(1u);
                    return;
                }
            } else {
                for (uint32_t step = 1u; step <= kInlineCmds; ++step) {
                    StepCmdHeader rx_hdr{};
                    WireRowMeta rx_row{};
                    bool timed_out = false;
                    if (!fab->poll_ctrl_cmd(rx_hdr, &rx_row, sizeof(rx_row), 60000000ULL, timed_out, &err) ||
                        timed_out ||
                        rx_hdr.step_seq != step ||
                        rx_row.token_id != static_cast<int32_t>(step + 100u)) {
                        worker_errors.fetch_add(1u);
                        return;
                    }
                }

                StepCmdHeader rx_bhdr{};
                std::vector<int32_t> rx_burst(kBurstElems, -1);
                bool timed_out = false;
                if (!fab->poll_ctrl_cmd(
                        rx_bhdr,
                        rx_burst.data(),
                        rx_burst.size() * sizeof(int32_t),
                        60000000ULL,
                        timed_out,
                        &err) ||
                    timed_out ||
                    rx_bhdr.payload_bytes != kBurstElems * sizeof(int32_t) ||
                    rx_burst != golden_burst) {
                    worker_errors.fetch_add(1u);
                    return;
                }
            }

            // The first full-context message wraps the 64-slot ring.
            auto radix_roundtrip = [&](StepOpcode op, uint64_t seq, const std::vector<uint32_t>& data) {
                const auto bytes = data.size() * sizeof(uint32_t);
                StepCmdHeader hdr{};
                if (r == 0u) {
                    hdr.magic = kStepCmdMagic;
                    hdr.opcode = static_cast<uint16_t>(op);
                    hdr.count = data[3];
                    hdr.payload_bytes = static_cast<uint32_t>(bytes);
                    hdr.step_seq = seq;
                    return fab->bcast_ctrl_cmd(hdr, data.data(), bytes, &err);
                }
                std::vector<uint32_t> received(data.size());
                bool timed_out = false;
                return fab->poll_ctrl_cmd(hdr, received.data(), bytes, 60000000ULL, timed_out, &err) &&
                       !timed_out && hdr.valid_magic() && hdr.opcode == static_cast<uint16_t>(op) &&
                       hdr.count == data[3] && hdr.step_seq == seq && hdr.payload_bytes == bytes &&
                       received == data;
            };
            if (!radix_roundtrip(StepOpcode::CMD_RESUME_SLOT_RADIX, kInlineCmds + 2u, resume) ||
                !radix_roundtrip(StepOpcode::CMD_PARK_SLOT_RADIX, kInlineCmds + 3u, park)) {
                worker_errors.fetch_add(1u);
                return;
            }

            /* D. Exercise GPU-doorbell -> Pinned CPU Proxy -> Out-of-Order RDMA Ring (`seq = 1`) */
            auto* k2k8 = dynamic_cast<K2K8BaseFabric*>(fab);
            const uint32_t sib = topo.intra_switch_sibling_rank(r);
            const uint64_t gseq = 1ULL;
            const uint32_t gslot = GpuDirectRingControl::slot_index_for_seq(gseq);

            uint64_t* my_tx_word = reinterpret_cast<uint64_t*>(
                static_cast<uint8_t*>(slabs[r]->ptr) + layout.tx_slot_offset(gslot));
            *my_tx_word = 0xA5A5000000000000ULL | r;

            std::vector<GpuProxyPeerOp> tx_ops = {
                GpuProxyPeerOp{sib, S16HcaRole::kSwitchRail0, 0u, 0u, sizeof(uint64_t)}
            };
            std::vector<std::pair<uint32_t, S16HcaRole>> rx_waits = {
                {sib, S16HcaRole::kSwitchRail0}
            };
            if (!k2k8->arm_gpu_doorbell_step(gseq, tx_ops, rx_waits)) {
                worker_errors.fetch_add(1u);
                return;
            }

            /* Ring GPU system-release doorbell (`gpu_ready_seq = 1`) */
            s16_host_osh_barrier();
            __atomic_store_n(&fab->ring_control()->slots[gslot].gpu_ready_seq.seq, gseq, __ATOMIC_RELEASE);

            /* Poll `proxy_done_seq` just like consumer GPU kernel */
            const auto deadline = std::chrono::steady_clock::now() + std::chrono::seconds(60);
            uint32_t g_spins = 0u;
            while (__atomic_load_n(
                       &fab->ring_control()->slots[gslot].proxy_done_seq.seq,
                       __ATOMIC_ACQUIRE) < gseq) {
                if (std::chrono::steady_clock::now() >= deadline) {
                    worker_errors.fetch_add(1u);
                    return;
                }
                if ((++g_spins & 255u) == 0u) {
                    std::this_thread::yield();
                } else {
                    s16_cpu_spin_pause();
                }
            }
            s16_host_osh_barrier();
            const uint64_t* rx_word = reinterpret_cast<const uint64_t*>(
                static_cast<uint8_t*>(slabs[r]->ptr) + layout.rx_peer_offset(gslot, sib));
            if (*rx_word != (0xA5A5000000000000ULL | sib)) {
                worker_errors.fetch_add(1u);
                return;
            }
        });
    }

    for (auto& th : threads) th.join();
    S16_CHECK(worker_errors.load() == 0u);

    const SimHubTrafficSnapshot snap = query_simulated_hub_traffic(*hub);
    S16_CHECK(snap.inline_blueflame_posts >= 60u * 15u);

    for (auto& f : fabrics) f->shutdown();
}

/* ============================================================================
 * 5. 2-Hop Island-B Stalled Leaf Credit Backpressure Regression (>2x64 Slot Wrap)
 * ============================================================================ */

void test_16rank_ctrl_ring_slow_island_b_leaf_140_wrap() {
    using namespace s16;

    const S16ClusterTopology topo = S16ClusterTopology::default_spark16();
    const DirectSlabLayout layout = DirectSlabLayout::compute(16u, 65536u);

    SimFabricFaultConfig fcfg{};
    fcfg.randomize_inter_qp_order = true;
    auto hub = create_simulated_k2k8_hub(16u, fcfg);

    std::vector<std::unique_ptr<AlignedSlab>> slabs;
    std::vector<std::unique_ptr<S16Fabric>> fabrics;
    for (uint32_t r = 0u; r < 16u; ++r) {
        slabs.push_back(std::make_unique<AlignedSlab>(layout.total_slab_bytes));
        fabrics.push_back(create_simulated_k2k8_fabric(hub));
        S16_CHECK(fabrics[r]->init(topo, r, slabs[r]->ptr, layout));
    }

    /* Phase 1: Rank 4 (Island-B leaf relayed through Rank 3) stalls 25 ms before polling
     * while Rank 0 blasts 140 (> 2 * 64) consecutive "S16M" commands without collectives.
     * Phase 2: Send 3 more commands (141..143), run a synchronous `ar16_f32` collective
     * (`note_collective_sync()`), then stall Island-B leaf Rank 8 for 20 ms while Rank 0
     * blasts 100 more commands (144..243). Every worker MUST observe 1..243 intact! */
    constexpr uint32_t kPhase1Cmds = 143u; /* >= 140 (> 2 * 64) and % 4 != 0 */
    constexpr uint32_t kPhase2Cmds = 100u;
    std::atomic<uint32_t> errs{0u};
    std::vector<std::thread> threads;
    threads.reserve(16u);

    for (uint32_t r = 0u; r < 16u; ++r) {
        threads.emplace_back([&, r]() {
            S16Fabric* fab = fabrics[r].get();
            std::string err;

            if (r == 4u) {
                /* Island-B leaf Rank 4 stalls 25 ms while Rank 0 & Rank 3 race ahead */
                AdaptiveIdleNapController::sleep_us(25000u);
            }

            if (r == 0u) {
                for (uint32_t seq = 1u; seq <= kPhase1Cmds; ++seq) {
                    WireRowMeta row{static_cast<int32_t>(seq & 63u),
                                    static_cast<int32_t>(seq * 7u),
                                    static_cast<int32_t>(seq ^ 0x5A5Au),
                                    -1};
                    StepCmdHeader hdr{kStepCmdMagic,
                                      static_cast<uint16_t>(StepOpcode::CMD_FORWARD_DECODE),
                                      0u,
                                      1u,
                                      sizeof(row),
                                      seq};
                    if (!fab->bcast_ctrl_cmd(hdr, &row, sizeof(row), &err)) {
                        errs.fetch_add(1u);
                        return;
                    }
                }
            } else {
                for (uint32_t seq = 1u; seq <= kPhase1Cmds; ++seq) {
                    StepCmdHeader rx_hdr{};
                    WireRowMeta rx_row{};
                    bool timed_out = false;
                    if (!fab->poll_ctrl_cmd(rx_hdr, &rx_row, sizeof(rx_row), 60000000ULL, timed_out, &err) ||
                        timed_out ||
                        rx_hdr.step_seq != seq ||
                        rx_row.pos != static_cast<int32_t>(seq * 7u) ||
                        rx_row.token_id != static_cast<int32_t>(seq ^ 0x5A5Au)) {
                        errs.fetch_add(1u);
                        return;
                    }
                }
            }

            /* Interleaved collective sync resetting the 48-credit window at seq = 143 */
            float in_val = 1.0f;
            float out_val = 0.0f;
            if (!fab->ar16_f32(1ULL, &in_val, &out_val, 1u) || out_val != 16.0f) {
                errs.fetch_add(1u);
                return;
            }

            if (r == 8u) {
                /* Island-B leaf Rank 8 stalls 20 ms after collective sync */
                AdaptiveIdleNapController::sleep_us(20000u);
            }

            if (r == 0u) {
                for (uint32_t i = 1u; i <= kPhase2Cmds; ++i) {
                    const uint32_t seq = kPhase1Cmds + i;
                    WireRowMeta row{0, static_cast<int32_t>(seq), static_cast<int32_t>(seq * 3u), -1};
                    StepCmdHeader hdr{kStepCmdMagic,
                                      static_cast<uint16_t>(StepOpcode::CMD_FORWARD_DECODE),
                                      0u,
                                      1u,
                                      sizeof(row),
                                      seq};
                    if (!fab->bcast_ctrl_cmd(hdr, &row, sizeof(row), &err)) {
                        errs.fetch_add(1u);
                        return;
                    }
                }
            } else {
                for (uint32_t i = 1u; i <= kPhase2Cmds; ++i) {
                    const uint32_t seq = kPhase1Cmds + i;
                    StepCmdHeader rx_hdr{};
                    WireRowMeta rx_row{};
                    bool timed_out = false;
                    if (!fab->poll_ctrl_cmd(rx_hdr, &rx_row, sizeof(rx_row), 60000000ULL, timed_out, &err) ||
                        timed_out ||
                        rx_hdr.step_seq != seq ||
                        rx_row.token_id != static_cast<int32_t>(seq * 3u)) {
                        errs.fetch_add(1u);
                        return;
                    }
                }
            }
        });
    }

    for (auto& th : threads) th.join();
    S16_CHECK(errs.load() == 0u);

    for (auto& f : fabrics) f->shutdown();
}

/* ============================================================================
 * 6. Rail-Drop Fault Injection & Bounded `RingFaultStatus::kTimeout` Latch
 * ============================================================================ */

void test_rail_drop_fault_injection_and_timeout_latch() {
    using namespace s16;

    const S16ClusterTopology topo = S16ClusterTopology::default_spark16();
    const DirectSlabLayout layout = DirectSlabLayout::compute(16u, 131072u);

    SimFabricFaultConfig fcfg{};
    fcfg.randomize_inter_qp_order = true;
    fcfg.inject_drop_on_rail      = static_cast<int32_t>(S16HcaRole::kSwitchRail1); /* Drop sw_r1! */
    auto hub = create_simulated_k2k8_hub(16u, fcfg);

    std::vector<std::unique_ptr<AlignedSlab>> slabs;
    std::vector<std::unique_ptr<S16Fabric>> fabrics;
    for (uint32_t r = 0u; r < 16u; ++r) {
        slabs.push_back(std::make_unique<AlignedSlab>(layout.total_slab_bytes));
        fabrics.push_back(create_simulated_k2k8_fabric(hub));
        S16_CHECK(fabrics[r]->init(topo, r, slabs[r]->ptr, layout));
        /* Configure bounded 120 ms watchdog timeout for deterministic fault test */
        fabrics[r]->ring_control()->fault.timeout_ns = 120000000ULL;
    }

    /* 32 KiB (> 16 KiB single-rail threshold) triggers 50/50 striping across sw_r0 + sw_r1;
     * since sw_r1 is dropped, all 16 ranks MUST time out cleanly and latch kTimeout! */
    constexpr size_t kElems = 8192u; /* 32 KiB FP32 */
    std::atomic<uint32_t> start_ready{0u};
    std::atomic<uint32_t> clean_timeouts{0u};
    std::vector<std::thread> threads;
    threads.reserve(16u);

    for (uint32_t r = 0u; r < 16u; ++r) {
        threads.emplace_back([&, r]() {
            /* Align thread start so sw_r0 posts arrive well before watchdog while sw_r1 drops */
            start_ready.fetch_add(1u, std::memory_order_acq_rel);
            while (start_ready.load(std::memory_order_acquire) < 16u) {
                s16_cpu_spin_pause();
            }

            std::vector<float> in(kElems, 1.0f);
            std::vector<bf16_t> out(kElems);
            const bool ok = fabrics[r]->pair_local_ar2_f32_to_bf16(1ULL, in.data(), out.data(), kElems);
            if (!ok &&
                fabrics[r]->ring_control()->fault.status ==
                    static_cast<uint32_t>(RingFaultStatus::kTimeout) &&
                fabrics[r]->ring_control()->fault.fault_rail ==
                    static_cast<uint32_t>(S16HcaRole::kSwitchRail1)) {
                /* Verify subsequent calls short-circuit immediately with 0 new TX bytes */
                const uint64_t tx_before = fabrics[r]->total_tx_bytes();
                const bool ok2 =
                    fabrics[r]->pair_local_ar2_f32_to_bf16(2ULL, in.data(), out.data(), 16u);
                if (!ok2 && fabrics[r]->total_tx_bytes() == tx_before) {
                    clean_timeouts.fetch_add(1u);
                }
            }
        });
    }
    for (auto& th : threads) th.join();

    S16_CHECK(clean_timeouts.load() == 16u);
    const SimHubTrafficSnapshot snap = query_simulated_hub_traffic(*hub);
    S16_CHECK(snap.dropped_rail_wqes >= 16u);

    for (auto& f : fabrics) f->shutdown();
}

} // namespace

int main(int argc, char** argv) {
    const bool no_sockets = argc == 2 && std::strcmp(argv[1], "--no-sockets") == 0;
    if (argc != 1 && !no_sockets) return 2;
    std::printf("=== spark16-fast Phase 2B Track 2: K2xK8 RoCEv2 Transport & TD Verbs Tests ===\n");
    S16_RUN_TEST(test_td_verbs_probing_fallback_and_reverse_teardown);
    S16_RUN_TEST(test_legacy_bad_wr_and_completion_provenance);
    S16_RUN_TEST(test_connectx7_rdma_write_inline_limit);
    S16_RUN_TEST(test_roce_policy_affinity_and_adaptive_nap);
    if (no_sockets) std::puts("  [SKIP] TCP bootstrap mesh (--no-sockets)");
    else S16_RUN_TEST(test_16rank_wired_8neighbor_tcp_bootstrap_mesh);
    S16_RUN_TEST(test_control_credits_and_overrun);
    S16_RUN_TEST(test_first_fault_ownership);
    S16_RUN_TEST(test_ctrl_burst_completion_interval);
    S16_RUN_TEST(test_16rank_ctrl_ring_bursts_credits_and_gpu_proxy);
    S16_RUN_TEST(test_16rank_ctrl_ring_slow_island_b_leaf_140_wrap);
    S16_RUN_TEST(test_rail_drop_fault_injection_and_timeout_latch);
    std::printf("=== ALL %d RDMA TRANSPORT TEST SUITES PASSED 100%% ===\n", g_tests_run);
    return 0;
}
