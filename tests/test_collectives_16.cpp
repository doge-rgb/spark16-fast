/* ============================================================================
 * tests/test_collectives_16.cpp
 *
 * Phase 2B Track 2 16-Rank Concurrent K_2 □ K_8 Collectives & TSan Stress Suite:
 *   1. `pair_local_ar2_f32_to_bf16`: 1-hop `pos ^ 1` sibling (`<=16 KiB` 1-rail
 *      & `>16 KiB` 50/50 2-rail) + strict 0 cross-island bytes verification.
 *   2. `pair_ag16`: 2-hop AllGather (`<=256 B` BlueFlame inline Direct + Switch
 *      AG8, `32 KiB` dual-rail, and `>512 KiB` 7-phase K_8 XOR schedule).
 *   3. `rs16_bf16`: 2-hop Reduce-Scatter (`S -> S/16`), proving 0-ULP bit-exact
 *      `canonical_tree_sum_f32_16` -> BF16 RNE parity on ill-conditioned sums.
 *   4. `ar16_f32` & `ar16_bf16`:
 *      - `<= 64 KiB` 2-hop `DIRECT_AR2 -> SWITCH_FULL_AR8`
 *      - `64..512 KiB` 3-hop `SWITCH_RS8 -> DIRECT_AR2 -> SWITCH_AG8`
 *      - `> 512 KiB` 3-hop with 7-Phase K_8 XOR Conflict-Free Schedule
 *      - Adversarial dynamic-range cancellation inputs proving 0-ULP bit-identical
 *        IEEE-754 output to `canonical_tree_sum_f32_16` across ALL 3 regimes!
 *   5. `ep16_dispatch_mxfp8` & `ep16_combine_latent_f32`:
 *      - Full Kimi K3.1 Pro `3584`-D latent MoE (`896` experts, `top_k=16`,
 *        `3696 B` MXFP8 payload) + `mini_golden` (`32` experts) + `micro_16rank`
 *      - Proves 0-ULP canonical ascending `src_expert_id` FP32 reduction BEFORE
 *        `routed_expert_norm` under randomized route & inter-QP arrival order!
 *   6. `owner_cache_gather_queries` & `owner_cache_scatter_outputs`:
 *      - All 24 Sparse-MLA layer ordinals (`0..23` -> `island_pos = ord % 8`),
 *        proving strictly 0 cross-island bytes!
 *   7. Multi-iteration 16-thread 3-slot ring wraparound TSan stress test with
 *      `randomize_inter_qp_order = true`.
 * ============================================================================ */

#include "s16_roce_td_verbs.hpp"

#include <algorithm>
#include <array>
#include <atomic>
#include <bit>
#include <cmath>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <memory>
#include <thread>
#include <vector>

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

struct Cluster16Fixture {
    s16::S16ClusterTopology                        topo;
    s16::DirectSlabLayout                          layout;
    std::shared_ptr<s16::SimulatedK2K8Hub>         hub;
    std::vector<std::unique_ptr<AlignedSlab>>      slabs;
    std::vector<std::unique_ptr<s16::S16Fabric>>   fabrics;

    explicit Cluster16Fixture(size_t per_peer_slab_bytes = 2097152u, uint32_t delay_us = 0u,
                              size_t reduce_plane_bytes = 0u)
        : topo(s16::S16ClusterTopology::default_spark16()),
          layout(s16::DirectSlabLayout::compute(16u, per_peer_slab_bytes, reduce_plane_bytes))
    {
        s16::SimFabricFaultConfig fcfg{};
        fcfg.randomize_inter_qp_order = true;
        fcfg.synthetic_delay_us = delay_us;
        // Exercise local TX lifetime across three-slot wrap and phase changes.
        fcfg.defer_noninline_reads = true;
        hub = s16::create_simulated_k2k8_hub(16u, fcfg);

        slabs.reserve(16u);
        fabrics.reserve(16u);
        for (uint32_t r = 0u; r < 16u; ++r) {
            slabs.push_back(std::make_unique<AlignedSlab>(layout.total_slab_bytes));
            fabrics.push_back(s16::create_simulated_k2k8_fabric(hub));
            S16_CHECK(fabrics[r]->init(topo, r, slabs[r]->ptr, layout));
        }
    }

    ~Cluster16Fixture() {
        for (auto& f : fabrics) {
            if (f) f->shutdown();
        }
    }

    template <typename Fn>
    void run_16_threads(Fn&& fn) {
        std::atomic<uint32_t> errs{0u};
        std::vector<std::thread> ths;
        ths.reserve(16u);
        for (uint32_t r = 0u; r < 16u; ++r) {
            ths.emplace_back([&, r]() {
                if (!fn(r, fabrics[r].get())) {
                    errs.fetch_add(1u);
                }
            });
        }
        for (auto& t : ths) t.join();
        S16_CHECK(errs.load() == 0u);
    }
};

/* Adversarial float generator where non-canonical summation order differs by 1..8 ULPs */
float adversarial_val(uint32_t rank, size_t idx) noexcept {
    constexpr float kScales[16] = {
         16777216.0f, -16777216.0f,  0.12345679f,  1048576.0f,
        -1048576.0f,   0.98765432f, -0.33333334f,  65536.0f,
        -65536.0f,     0.001953125f, 4096.0f,     -4096.0f,
         0.70710678f, -0.27182818f,  0.31415927f, -0.04159265f
    };
    const uint32_t perm = static_cast<uint32_t>((rank + idx * 5u) & 15u);
    const float jitter = static_cast<float>(static_cast<int>((idx * 13u + rank * 7u) % 29u) - 14) * 1e-4f;
    return kScales[perm] + jitter;
}

/* ============================================================================
 * 1. `pair_local_ar2_f32_to_bf16` (1-Rail <=16 KiB + 2-Rail >16 KiB, 0 Cross-Island)
 * ============================================================================ */

void test_exchange_sibling_bytes() {
    using namespace s16;
    // 36 two-rail chunks, a short inline tail and repeated slot reuse.
    // The simulated NIC reads the registered source after the post returns.
    constexpr size_t bytes = (9u << 20) + 53u;
    Cluster16Fixture fx(256u << 10, 3u);
    auto fill = [](uint8_t* p, size_t n, uint32_t rank) {
        for (size_t i = 0; i < n; i += 4093u) {
            std::memset(p + i, static_cast<uint8_t>(rank * 17u + i / 4093u),
                        std::min<size_t>(4093u, n - i));
        }
    };
    fx.run_16_threads([&](uint32_t r, S16Fabric* fab) {
        const uint32_t sibling = fx.topo.intra_switch_sibling_rank(r);
        if (!fab->exchange_sibling_bytes(0, nullptr, nullptr, 0)) return false;
        std::vector<uint8_t> buf(bytes + 2u, 0xcf), expected(bytes);
        auto* p = buf.data() + 1u;
        fill(p, bytes, r);
        for (uint64_t pass = 1; pass <= 2; ++pass) {
            if (!fab->exchange_sibling_bytes(pass, p, p, bytes)) return false;
            fill(expected.data(), bytes, pass == 1 ? sibling : r);
            if (buf.front() != 0xcf || buf.back() != 0xcf ||
                std::memcmp(p, expected.data(), bytes)) return false;
        }
        // A separate destination and a split just above the one-rail limit.
        constexpr size_t short_bytes = 16385u;
        std::array<uint8_t, short_bytes> out{};
        if (!fab->exchange_sibling_bytes(3, p, out.data(), out.size()) ||
            std::memcmp(p, expected.data(), bytes)) return false;
        fill(expected.data(), out.size(), sibling);
        if (std::memcmp(out.data(), expected.data(), out.size())) return false;

        // Invalid ranges cannot touch ring state. Disagreements must be
        // detected before either endpoint overwrites any packed weights.
        if (fab->exchange_sibling_bytes(4, nullptr, p, 1u) ||
            fab->exchange_sibling_bytes(4, p, p + 1u, 2u) ||
            fab->exchange_sibling_bytes(4, p, fab->ring_control(), 1u)) return false;
        fill(expected.data(), bytes, r);
        if (fab->exchange_sibling_bytes(5, p, p, bytes - (r & 1u)) ||
            fab->exchange_sibling_bytes(6 + (r & 1u), p, p, bytes)) return false;
        return std::memcmp(p, expected.data(), bytes) == 0;
    });
    const auto traffic = query_simulated_hub_traffic(*fx.hub);
    S16_CHECK(traffic.cross_island_tx_bytes == 0u);
    S16_CHECK(traffic.intra_switch_tx_bytes >= 16u * (2u * bytes + 16385u));
    S16_CHECK(traffic.dual_rail_striped_ops >= 16u * 2u * 36u);
}

void test_pair_local_ar2_zero_cross_island() {
    using namespace s16;
    Cluster16Fixture fx(262144u);
    reset_simulated_hub_traffic(*fx.hub);

    for (size_t elems : {512u /* 2 KiB 1-rail */, 16384u /* 64 KiB 2-rail 50/50 */}) {
        fx.run_16_threads([&](uint32_t r, S16Fabric* fab) -> bool {
            std::vector<float> in(elems);
            for (size_t i = 0u; i < elems; ++i) {
                in[i] = adversarial_val(r, i);
            }
            std::vector<bf16_t> out(elems);
            if (!fab->pair_local_ar2_f32_to_bf16(1ULL, in.data(), out.data(), elems)) {
                return false;
            }
            const uint32_t sib = r ^ 1u;
            const uint32_t lo = std::min(r, sib);
            const uint32_t hi = std::max(r, sib);
            for (size_t i = 0u; i < elems; ++i) {
                const bf16_t expect =
                    bf16_t::from_float(adversarial_val(lo, i) + adversarial_val(hi, i));
                if (out[i].bits != expect.bits) return false;
            }
            return true;
        });
    }

    const SimHubTrafficSnapshot snap = query_simulated_hub_traffic(*fx.hub);
    S16_CHECK(snap.cross_island_tx_bytes == 0ULL); /* 100% intra-switch! */
    S16_CHECK(snap.intra_switch_tx_bytes == 16ULL * (512ULL * 4ULL + 16384ULL * 4ULL));
    S16_CHECK(snap.dual_rail_striped_ops >= 16ULL);
}

/* ============================================================================
 * 2. `pair_ag16` (Inline <=256B, Dual-Rail 32 KiB, & >512 KiB 7-Phase XOR)
 * ============================================================================ */

void test_pair_ag16_inline_and_bulk_xor() {
    using namespace s16;
    Cluster16Fixture fx(524288u);

    for (size_t shard_bytes : {128u /* BlueFlame inline */, 24576u /* Dual-rail */,
                               40960u /* AG8 XOR */, 4u * 262144u + 53u /* ring wrap + short tail */}) {
        reset_simulated_hub_traffic(*fx.hub);

        fx.run_16_threads([&](uint32_t r, S16Fabric* fab) -> bool {
            std::vector<uint8_t> my_shard(shard_bytes);
            for (size_t i = 0u; i < shard_bytes; ++i) {
                my_shard[i] = static_cast<uint8_t>((r * 37u + i * 13u + (i >> 18) + 7u) & 0xFFu);
            }
            std::vector<uint8_t> gathered(16u * shard_bytes, 0u);
            if (!fab->pair_ag16(1ULL, my_shard.data(), shard_bytes, gathered.data())) {
                return false;
            }
            for (uint32_t src_r = 0u; src_r < 16u; ++src_r) {
                const uint8_t* slice = gathered.data() + src_r * shard_bytes;
                for (size_t i = 0u; i < shard_bytes; ++i) {
                    const uint8_t exp = static_cast<uint8_t>((src_r * 37u + i * 13u + (i >> 18) + 7u) & 0xFFu);
                    if (slice[i] != exp) return false;
                }
            }
            return true;
        });

        const SimHubTrafficSnapshot snap = query_simulated_hub_traffic(*fx.hub);
        /* Exact 2-hop PAIR_AG16 wire volume: 1*shard_bytes Direct + 14*shard_bytes Switch per rank */
        S16_CHECK(snap.cross_island_tx_bytes == 16ULL * shard_bytes);
        S16_CHECK(snap.intra_switch_tx_bytes == 16ULL * 14ULL * shard_bytes);
        if (shard_bytes <= 256u) {
            S16_CHECK(snap.inline_blueflame_posts >= 16ULL);
        }
        if (shard_bytes * 16u > S16ClusterTopology::kXorPacingThresholdBytes) {
            S16_CHECK(snap.xor_7phase_schedules >= 16ULL);
        }
    }
}

void test_sp_gather_registered_after_rs() {
    using namespace s16;
    // 32 KiB pair chunks exercise both rails, slot wrap and an uneven tail.
    Cluster16Fixture fx(65536u, 3u, 3u << 20);
    constexpr size_t max_bytes = (3u << 20) / 16u * 15u / 16u;
    S16_CHECK(fx.layout.can_gather_sp(max_bytes));
    S16_CHECK(!fx.layout.can_gather_sp(max_bytes + 1));
    S16_CHECK(!DirectSlabLayout::compute(16u, 65536u).can_gather_sp(1u));
    fx.run_16_threads([&](uint32_t rank, S16Fabric* fab) {
        auto* base = static_cast<uint8_t*>(fx.slabs[rank]->ptr);
        auto* tx = reinterpret_cast<bf16_t*>(base + fx.layout.reduce_tx_offset);
        auto* rx = reinterpret_cast<bf16_t*>(base + fx.layout.reduce_rx_offset);
        auto* out = base + fx.layout.sp_gather_offset();
        constexpr size_t n = 16384u;
        std::fill_n(tx, n, bf16_t::from_float(float(rank)));
        std::vector<uint8_t> shard(max_bytes + 1u);
        if (fab->pair_ag16(0, shard.data(), max_bytes + 1u, out)) return false;
        uint64_t seq = 1;
        // Each RS starts only after this rank consumed the previous gather.
        // Do not barrier between iterations or clear peers' destinations.
        for (size_t bytes : {6u * 3696u, 7u * 7488u, 19u * 7392u, 4u * 32768u + 53u,
                             6u * 3696u, 19u * 7392u}) {
            if (!fab->rs16_bf16(seq++, tx, rx, n)) return false;
            const auto value = [round = seq](uint32_t r, size_t i) {
                return static_cast<uint8_t>(r * 29u + i * 13u + (i >> 13) + round * 37u);
            };
            for (size_t i = 0; i < bytes; ++i) shard[i] = value(rank, i);
            if (!fab->pair_ag16(seq++, shard.data(), bytes, out)) return false;
            if (rank == seq % 16u) std::this_thread::yield();
            for (size_t i = 0; i < n / 16u; ++i)
                if (rx[i] != bf16_t::from_float(120.f)) return false;
            for (uint32_t src = 0; src < 16u; ++src)
                for (size_t i = 0; i < bytes; ++i)
                    if (out[src * bytes + i] != value(src, i)) return false;
        }
        return true;
    });
}

/* ============================================================================
 * 3. `rs16_bf16` (2-Hop Reduce-Scatter, 0-ULP `canonical_tree_sum_f32_16` -> BF16)
 * ============================================================================ */

void test_rs16_bf16_zero_ulp_canonical() {
    using namespace s16;
    // A 512 KiB TX slot would split every input at the XOR threshold.
    Cluster16Fixture fx(655360u, 3u, 1u << 20);

    for (size_t total_elems : {4096u, 262160u, 327680u /* 640 KiB -> triggers 7-phase K8 XOR */}) {
        std::vector<bf16_t> oracle_full(total_elems);
        for (size_t i = 0u; i < total_elems; ++i) {
            float vals[16];
            for (uint32_t r = 0u; r < 16u; ++r) {
                vals[r] = bf16_t::from_float(adversarial_val(r, i)).to_float();
            }
            oracle_full[i] = bf16_t::from_float(canonical_tree_sum_f32_16(vals));
        }

        const size_t shard_elems = total_elems / 16u;
        fx.run_16_threads([&](uint32_t r, S16Fabric* fab) -> bool {
            std::vector<bf16_t> local_in(total_elems);
            for (size_t i = 0u; i < total_elems; ++i) {
                local_in[i] = bf16_t::from_float(adversarial_val(r, i));
            }
            std::vector<bf16_t> out_shard(shard_elems);
            if (!fab->rs16_bf16(1ULL, local_in.data(), out_shard.data(), total_elems)) {
                return false;
            }
            const bf16_t* exp_ptr = oracle_full.data() + static_cast<size_t>(r) * shard_elems;
            if (std::memcmp(out_shard.data(), exp_ptr, shard_elems * sizeof(bf16_t))) return false;
            auto* base = static_cast<uint8_t*>(fx.slabs[r]->ptr);
            auto* tx = reinterpret_cast<bf16_t*>(base + fx.layout.reduce_tx_offset);
            auto* rx = reinterpret_cast<bf16_t*>(base + fx.layout.reduce_rx_offset);
            for (uint64_t n = 0; n < 4u; ++n) {
                const bool staged = n == 1u && r % 3u == 0u;
                std::copy(local_in.begin(), local_in.end(), tx);
                if (!fab->rs16_bf16(2u + n, staged ? local_in.data() : tx, rx, total_elems)) return false;
                // Force reuse while delayed peers may still be in the direct hop.
                std::fill_n(tx, total_elems, bf16_t::from_bits(0x7fc1));
                if (std::memcmp(rx, exp_ptr, shard_elems * sizeof(bf16_t))) return false;
            }
            return true;
        });
    }
}

void test_paired_xor_rail_completions() {
    using namespace s16;
    // The first six phases each use a single parity QP. Only phase seven
    // needs flags on both rails. Check the actual delivery cells after all
    // ranks join, including ring reuse for RS8 -> DIRECT_AR2 -> AG8.
    constexpr size_t n = 327680u;
    Cluster16Fixture fx(n * sizeof(bf16_t), 3u);
    const auto check_flags = [&](uint64_t seq) {
        const uint32_t slot = GpuDirectRingControl::slot_index_for_seq(seq);
        for (uint32_t r = 0u; r < 16u; ++r) {
            const auto& rx = fx.fabrics[r]->ring_control()->slots[slot].peer_rx_flag;
            for (uint32_t p = 1u; p <= 7u; ++p) {
                const auto peer = fx.topo.k8_xor_phase_peer_rank(r, p);
                S16_CHECK((rx[peer][0].seq == seq) == (p == 7u || !(p & 1u)));
                S16_CHECK((rx[peer][1].seq == seq) == (p == 7u || (p & 1u)));
            }
        }
    };
    fx.run_16_threads([&](uint32_t r, S16Fabric* fab) {
        std::vector<bf16_t> in(n, bf16_t::from_float(float(r))), out(n / 16u);
        return fab->rs16_bf16(1u, in.data(), out.data(), n) &&
            std::all_of(out.begin(), out.end(), [](bf16_t v) { return v.to_float() == 120.f; });
    });
    check_flags(1u);
    fx.run_16_threads([&](uint32_t r, S16Fabric* fab) {
        std::vector<float> in(n / 2u, float(r));
        return fab->ar16_f32(2u, in.data(), in.data(), in.size()) &&
            std::all_of(in.begin(), in.end(), [](float v) { return v == 120.f; });
    });
    check_flags(3u);
    check_flags(5u);
}

/* ============================================================================
 * 4. `ar16_f32` & `ar16_bf16`: 0-ULP Bit-Identical Across 2-Hop, 3-Hop & 7-Phase XOR
 * ============================================================================ */

void test_ar16_f32_and_bf16_all_regimes_zero_ulp() {
    using namespace s16;
    /* Use 1 MiB/peer slab so even >4 MiB tensors test both single-pass XOR and multi-pass chunking! */
    Cluster16Fixture fx(1048576u, 0u, 3u << 20);

    /* Test sizes spanning:
     *   - 3,584 elems  (14 KiB F32 / 7 KiB BF16)   -> 2-hop <= 64 KiB
     *   - 7,171 elems  (prime! 28.7 KiB F32)       -> 2-hop non-multiple-of-8
     *   - 49,152 elems (192 KiB F32 / 96 KiB BF16) -> 3-hop (64..512 KiB)
     *   - 50,021 elems (prime! ~195 KiB F32)       -> 3-hop non-multiple-of-8
     *   - 262,144 elems(1.0 MiB F32 / 512 KiB BF16)-> 3-hop + 7-phase K8 XOR (>512 KiB)
     *   - 1,179,648 elems (4.5 MiB F32 / 2.25 MiB BF16) -> >512 KiB/peer XOR + multi-pass slab chunking! */
    const std::array<size_t, 6> kSizes = {
        3584u, 7171u, 49152u, 50021u, 262144u, 1179648u
    };

    for (size_t n : kSizes) {
        std::vector<float> oracle_f32(n);
        std::vector<bf16_t> oracle_bf16(n);
        for (size_t i = 0u; i < n; ++i) {
            float f_vals[16];
            float b_vals[16];
            for (uint32_t r = 0u; r < 16u; ++r) {
                const float v = adversarial_val(r, i);
                f_vals[r] = v;
                b_vals[r] = bf16_t::from_float(v).to_float();
            }
            oracle_f32[i]  = canonical_tree_sum_f32_16(f_vals);
            oracle_bf16[i] = bf16_t::from_float(canonical_tree_sum_f32_16(b_vals));
        }

        reset_simulated_hub_traffic(*fx.hub);
        fx.run_16_threads([&](uint32_t r, S16Fabric* fab) -> bool {
            std::vector<float> in_f32(n), out_f32(n);
            for (size_t i = 0u; i < n; ++i) in_f32[i] = adversarial_val(r, i);
            if (!fab->ar16_f32(1ULL, in_f32.data(), out_f32.data(), n)) return false;

            /* 0-ULP bit-for-bit IEEE-754 uint32_t check! */
            for (size_t i = 0u; i < n; ++i) {
                if (std::bit_cast<uint32_t>(out_f32[i]) !=
                    std::bit_cast<uint32_t>(oracle_f32[i])) {
                    return false;
                }
            }
            return true;
        });

        const SimHubTrafficSnapshot snap_f32 = query_simulated_hub_traffic(*fx.hub);
        if (n * sizeof(float) > S16ClusterTopology::kXorPacingThresholdBytes) {
            S16_CHECK(snap_f32.xor_7phase_schedules >= 32ULL); /* RS8 + AG8 */
            S16_CHECK(snap_f32.dual_rail_striped_ops > 0ULL);
        }
        // Reuse the same slabs immediately with in-place inputs, including
        // the multi-pass case. All wire payload lengths must be unchanged.
        reset_simulated_hub_traffic(*fx.hub);
        fx.run_16_threads([&](uint32_t r, S16Fabric* fab) -> bool {
            std::vector<float> values(n);
            for (size_t i = 0u; i < n; ++i) values[i] = adversarial_val(r, i);
            if (!fab->ar16_f32(2ULL, values.data(), values.data(), n)) return false;
            return std::memcmp(values.data(), oracle_f32.data(), n * sizeof(float)) == 0;
        });
        const SimHubTrafficSnapshot in_place = query_simulated_hub_traffic(*fx.hub);
        S16_CHECK(in_place.cross_island_tx_bytes == snap_f32.cross_island_tx_bytes);
        S16_CHECK(in_place.intra_switch_tx_bytes == snap_f32.intra_switch_tx_bytes);

        fx.run_16_threads([&](uint32_t r, S16Fabric* fab) -> bool {
            std::vector<bf16_t> in_bf16(n), out_bf16(n);
            for (size_t i = 0u; i < n; ++i) in_bf16[i] = bf16_t::from_float(adversarial_val(r, i));
            if (!fab->ar16_bf16(3ULL, in_bf16.data(), out_bf16.data(), n)) return false;
            if (std::memcmp(out_bf16.data(), oracle_bf16.data(), n * sizeof(bf16_t))) return false;
            auto* base = reinterpret_cast<uint8_t*>(fx.slabs[r]->ptr);
            auto* tx = reinterpret_cast<bf16_t*>(base + fx.layout.reduce_tx_offset);
            auto* rx = reinterpret_cast<bf16_t*>(base + fx.layout.reduce_rx_offset);
            for (uint64_t pass = 0; pass < 3; ++pass) {
                // Force immediate reuse with different contents, including
                // odd tails, ring wrap and multiple registered chunks.
                for (size_t i = 0; i < n; ++i) tx[i] = pass == 1 ? bf16_t::from_float(1.f) : in_bf16[i];
                if (!fab->ar16_bf16(4 + pass, tx, rx, n)) return false;
                if (pass == 1) {
                    for (size_t i = 0; i < n; ++i) if (rx[i].to_float() != 16.f) return false;
                } else if (std::memcmp(rx, oracle_bf16.data(), n * sizeof(bf16_t))) return false;
            }
            return true;
        });
    }
}

void test_ar16_f32_to_bf16_round_once() {
    using namespace s16;
    Cluster16Fixture fx(196608u, 3u);
    // Exercise both sides of the two-hop and XOR thresholds, including
    // one-element tails after one or two complete 131072-element XOR passes.
    for (size_t n : {7u, 3584u, 16384u, 16385u, 50021u, 131072u, 131073u, 262145u}) {
        constexpr uint32_t edges[] = {
            0x3f808000u, 0x3f818000u, 0xbf808000u, 0xbf818000u, 0x7f7fffffu, 0xff7fffffu,
            0x00008000u, 0x00008001u, 0x80000000u, 0x7f800000u, 0xff800000u, 0x7fc12345u
        };
        reset_simulated_hub_traffic(*fx.hub);
        fx.run_16_threads([&](uint32_t rank, S16Fabric* fab) -> bool {
            std::vector<float> src(n), sums(n);
            for (size_t i = 0; i < n; ++i) {
                if ((i % 257u) < std::size(edges)) {
                    const uint32_t bits = edges[i % 257u];
                    src[i] = rank == 0u || bits == 0x80000000u ? std::bit_cast<float>(bits) : 0.0f;
                } else {
                    src[i] = adversarial_val(rank, i);
                }
            }
            if (!fab->ar16_f32(1u, src.data(), sums.data(), n)) return false;
            std::vector<bf16_t> narrow(n + 1u, bf16_t::from_bits(0xdeadu));
            if (!fab->ar16_f32_to_bf16(2u, src.data(), narrow.data(), n)) return false;
            if (narrow.back().bits != 0xdeadu) return false;
            for (size_t i = 0; i < n; ++i) {
                if (narrow[i].bits != bf16_t::from_float(sums[i]).bits) return false;
            }
            auto* packed = reinterpret_cast<bf16_t*>(src.data());
            if (!fab->ar16_f32_to_bf16(3u, src.data(), packed, n)) return false;
            return std::memcmp(narrow.data(), packed, n * sizeof(bf16_t)) == 0;
        });
        const auto traffic = query_simulated_hub_traffic(*fx.hub);
        // One FP32 and two mixed calls. RS8 and the direct hop remain FP32.
        if (traffic.cross_island_tx_bytes == 3u * 24u * n) {
            S16_CHECK(traffic.intra_switch_tx_bytes == (112u + 2u * 84u) * n);
        } else {
            S16_CHECK(traffic.cross_island_tx_bytes == 3u * 64u * n);
            S16_CHECK(traffic.intra_switch_tx_bytes == 3u * 896u * n);
        }
    }
}

void test_xor_mixed_collective_dma_lifetime() {
    using namespace s16;
    // Three complete 65,536-element passes and a tail shorter than one
    // element per peer. Alternate different TX layouts across ring wraps.
    Cluster16Fixture fx(98304u, 5u);
    fx.run_16_threads([&](uint32_t rank, S16Fabric* fab) -> bool {
        for (uint32_t it = 1u; it <= 4u; ++it) {
            std::vector<float> values(3u * 65536u + it, static_cast<float>((rank + 1u) * it));
            if (!fab->ar16_f32(2u * it - 1u, values.data(), values.data(), values.size())) return false;
            for (float value : values) {
                if (value != static_cast<float>(136u * it)) return false;
            }
            const size_t bytes = 64000u + it;
            std::vector<uint8_t> shard(bytes, static_cast<uint8_t>(rank + it)), gathered(16u * bytes);
            if (!fab->pair_ag16(2u * it, shard.data(), bytes, gathered.data())) return false;
            for (size_t i = 0; i < gathered.size(); ++i) {
                if (gathered[i] != i / bytes + it) return false;
            }
        }
        return true;
    });
}

/* ============================================================================
 * 5. `ep16_dispatch_mxfp8` & `ep16_combine_latent_f32` (3584-D Ascending Expert-ID FP32)
 * ============================================================================ */

void test_ep16_dispatch_and_canonical_latent_combine() {
#if defined(__clang__)
#pragma clang fp contract(off)
#endif
    using namespace s16;
    Cluster16Fixture fx(2097152u);

    struct EpCase {
        uint32_t num_experts;
        uint32_t top_k;
        uint32_t latent_dim;
        uint32_t local_tokens;
    };
    /* Covers full Kimi K3.1 Pro (896 experts, top-16, 3584-D), mini_golden (32, top-4, 256-D),
     * and micro_16rank (16, top-4, 64-D)! */
    const std::array<EpCase, 3> kCases = {{
        {896u, 16u, 3584u, 2u},
        {32u,  4u,  256u,  4u},
        {16u,  4u,  64u,   5u}
    }};

    for (const auto& tc : kCases) {
        for (uint32_t r = 0u; r < 16u; ++r) {
            set_fabric_ep_num_experts(fx.fabrics[r].get(), tc.num_experts);
        }
        const size_t mxfp8_bytes = tc.latent_dim + (tc.latent_dim / 32u);
        const uint32_t experts_per_rank = tc.num_experts / 16u;

        /* Precompute deterministic 1-rank golden FP32 combine oracle BEFORE RMSNorm */
        std::array<std::vector<float>, 16> golden_out;
        for (uint32_t r = 0u; r < 16u; ++r) {
            golden_out[r].assign(static_cast<size_t>(tc.local_tokens) * tc.latent_dim, 0.0f);
            for (uint32_t tok = 0u; tok < tc.local_tokens; ++tok) {
                struct SelectedExp {
                    uint16_t exp_id;
                    uint16_t slot;
                    float    weight;
                };
                std::vector<SelectedExp> sel;
                for (uint32_t k = 0u; k < tc.top_k; ++k) {
                    const uint16_t eid = static_cast<uint16_t>(
                        ((r * 53u + tok * 19u) + k * ((tc.num_experts / tc.top_k) | 1u)) % tc.num_experts);
                    const float w = 1.0f / static_cast<float>(tc.top_k) +
                                    0.01f * static_cast<float>(static_cast<int>(k) - 2);
                    sel.push_back(SelectedExp{eid, static_cast<uint16_t>(k), w});
                }
                std::sort(sel.begin(), sel.end(), [](const auto& a, const auto& b) {
                    if (a.exp_id != b.exp_id) return a.exp_id < b.exp_id;
                    return a.slot < b.slot;
                });
                float* row = golden_out[r].data() + static_cast<size_t>(tok) * tc.latent_dim;
                for (const auto& s : sel) {
                    const uint8_t tag = static_cast<uint8_t>((r * 17u + tok * 7u + 3u) & 0x7Fu);
                    for (uint32_t d = 0u; d < tc.latent_dim; ++d) {
                        const bf16_t expert_y = bf16_t::from_float(
                            0.01f * static_cast<float>(tag) +
                            adversarial_val(s.exp_id & 15u, d + s.exp_id));
                        row[d] = row[d] + (s.weight * expert_y.to_float());
                    }
                }
            }
        }

        fx.run_16_threads([&](uint32_t r, S16Fabric* fab) -> bool {
            std::vector<Ep16DispatchTokenHeader> send_hdrs;
            std::vector<uint8_t> send_payloads;

            /* Emit routes in REVERSE k order so out-of-order dispatch/combine must canonicalize! */
            for (uint32_t tok = 0u; tok < tc.local_tokens; ++tok) {
                const uint8_t tag = static_cast<uint8_t>((r * 17u + tok * 7u + 3u) & 0x7Fu);
                for (int k = static_cast<int>(tc.top_k) - 1; k >= 0; --k) {
                    const uint32_t ku = static_cast<uint32_t>(k);
                    const uint16_t eid = static_cast<uint16_t>(
                        ((r * 53u + tok * 19u) + ku * ((tc.num_experts / tc.top_k) | 1u)) % tc.num_experts);
                    const float w = 1.0f / static_cast<float>(tc.top_k) +
                                    0.01f * static_cast<float>(k - 2);
                    send_hdrs.push_back(Ep16DispatchTokenHeader{
                        r, tok, eid, static_cast<uint16_t>(ku), w});
                    const size_t base = send_payloads.size();
                    send_payloads.resize(base + mxfp8_bytes, tag);
                }
            }

            constexpr size_t kMaxRecv = 512u;
            std::vector<Ep16DispatchTokenHeader> recv_hdrs(kMaxRecv);
            std::vector<uint8_t> recv_payloads(kMaxRecv * mxfp8_bytes);
            size_t num_recv = 0u;

            if (!fab->ep16_dispatch_mxfp8(
                    1ULL,
                    send_hdrs.data(),
                    send_payloads.data(),
                    send_hdrs.size(),
                    mxfp8_bytes,
                    recv_hdrs.data(),
                    recv_payloads.data(),
                    kMaxRecv,
                    num_recv)) {
                return false;
            }

            /* Execute mock local expert output for every received token route */
            std::vector<Ep16CombineTokenHeader> comb_hdrs(num_recv);
            std::vector<bf16_t> comb_outs(num_recv * tc.latent_dim);
            for (size_t i = 0u; i < num_recv; ++i) {
                const auto& dh = recv_hdrs[i];
                if ((dh.dst_expert_id / experts_per_rank) != r) return false;
                const uint8_t tag = recv_payloads[i * mxfp8_bytes];
                comb_hdrs[i] = Ep16CombineTokenHeader{
                    dh.src_rank, dh.src_token_idx, dh.dst_expert_id, dh.topk_slot, dh.router_weight};
                bf16_t* y = comb_outs.data() + i * tc.latent_dim;
                for (uint32_t d = 0u; d < tc.latent_dim; ++d) {
                    y[d] = bf16_t::from_float(
                        0.01f * static_cast<float>(tag) +
                        adversarial_val(dh.dst_expert_id & 15u, d + dh.dst_expert_id));
                }
            }

            std::vector<float> reduced_latent(static_cast<size_t>(tc.local_tokens) * tc.latent_dim);
            if (!fab->ep16_combine_latent_f32(
                    2ULL,
                    comb_hdrs.data(),
                    comb_outs.data(),
                    num_recv,
                    tc.latent_dim,
                    reduced_latent.data(),
                    tc.local_tokens)) {
                return false;
            }

            /* Must match 1-rank canonical ascending src_expert_id FP32 sum 0-ULP bit-for-bit! */
            for (size_t i = 0u; i < reduced_latent.size(); ++i) {
                if (std::bit_cast<uint32_t>(reduced_latent[i]) !=
                    std::bit_cast<uint32_t>(golden_out[r][i])) {
                    return false;
                }
            }
            return true;
        });
    }
}

/* ============================================================================
 * 6. `owner_cache_gather_queries` & `owner_cache_scatter_outputs` (0 Cross-Island!)
 * ============================================================================ */

void test_owner_cache_compact_broadcast() {
    using namespace s16;
    Cluster16Fixture fx(64u << 10, 3u);
    reset_simulated_hub_traffic(*fx.hub);
    constexpr size_t cap = (9u << 16) + 37u;
    fx.run_16_threads([&](uint32_t r, S16Fabric* fab) {
        std::vector<uint8_t> packet(cap);
        for (uint32_t ord = 0; ord < 8u; ++ord) {
            const uint32_t root = fx.topo.owner_cache_rank_for_caller(r, ord);
            const uint32_t n = fx.topo.entry(r).island_group ? cap : (ord ? 65541u : 4u);
            const uint8_t value = static_cast<uint8_t>(root + 16u * ord);
            std::fill(packet.begin(), packet.end(), 0xfe);
            if (r == root) {
                std::memcpy(packet.data(), &n, sizeof(n));
                std::fill(packet.begin() + sizeof(n), packet.begin() + n, value);
            }
            if (!fab->owner_cache_broadcast(ord, ord, packet.data(), cap) ||
                std::memcmp(packet.data(), &n, sizeof(n))) return false;
            for (size_t i = sizeof(n); i < cap; ++i)
                if (packet[i] != (i < n ? value : 0xfe)) return false;
        }
        return true;
    });
    const auto traffic = query_simulated_hub_traffic(*fx.hub);
    S16_CHECK(traffic.cross_island_tx_bytes == 0u);
    S16_CHECK(traffic.intra_switch_tx_bytes == 7u * (8u * cap + 7u * 65541u + 4u));
    // A different number of chunks on each island must not desynchronize
    // the next operation on the direct links.
    fx.run_16_threads([](uint32_t r, S16Fabric* fab) {
        float x = static_cast<float>(r), sum = 0;
        return fab->ar16_f32(9u, &x, &sum, 1u) && sum == 120.0f;
    });
}

void test_owner_cache_24_mla_layers_zero_cross_island() {
    using namespace s16;
    Cluster16Fixture fx(262144u);
    reset_simulated_hub_traffic(*fx.hub);

    constexpr size_t kSliceFloats = 192u; /* e.g. M=1, 6 local heads x 32 */
    constexpr size_t kSliceBytes  = kSliceFloats * sizeof(float);

    for (uint32_t ord = 0u; ord < S16_K31_NUM_MLA_LAYERS; ++ord) {
        fx.run_16_threads([&](uint32_t r, S16Fabric* fab) -> bool {
            const bool is_owner = fx.topo.is_mla_owner(r, ord);
            const uint8_t my_grp = fx.topo.entry(r).island_group;

            std::vector<float> q_local(kSliceFloats);
            for (size_t i = 0u; i < kSliceFloats; ++i) {
                q_local[i] = static_cast<float>(ord * 10000u + r * 100u + (i & 63u));
            }

            std::vector<float> joined_8x;
            if (is_owner) joined_8x.resize(8u * kSliceFloats, -1.0f);

            /* Non-owners pass nullptr for out_owner_joined_8x to verify null safety! */
            if (!fab->owner_cache_gather_queries(
                    ord * 2u + 1u,
                    ord,
                    q_local.data(),
                    kSliceBytes,
                    is_owner ? joined_8x.data() : nullptr)) {
                return false;
            }

            std::vector<float> owner_out_8x;
            if (is_owner) {
                owner_out_8x.resize(8u * kSliceFloats);
                for (uint8_t pos = 0u; pos < 8u; ++pos) {
                    const uint32_t peer_r = fx.topo.rank_at(my_grp, pos);
                    for (size_t i = 0u; i < kSliceFloats; ++i) {
                        const float exp_q =
                            static_cast<float>(ord * 10000u + peer_r * 100u + (i & 63u));
                        if (joined_8x[pos * kSliceFloats + i] != exp_q) return false;
                        owner_out_8x[pos * kSliceFloats + i] = exp_q * 2.0f + 7.0f;
                    }
                }
            }

            std::vector<float> o_local(kSliceFloats, 0.0f);
            if (!fab->owner_cache_scatter_outputs(
                    ord * 2u + 2u,
                    ord,
                    is_owner ? owner_out_8x.data() : nullptr,
                    kSliceBytes,
                    o_local.data())) {
                return false;
            }

            for (size_t i = 0u; i < kSliceFloats; ++i) {
                const float exp_o =
                    static_cast<float>(ord * 10000u + r * 100u + (i & 63u)) * 2.0f + 7.0f;
                if (o_local[i] != exp_o) return false;
            }
            return true;
        });
    }

    const SimHubTrafficSnapshot snap = query_simulated_hub_traffic(*fx.hub);
    /* STRICT INVARIANT: 100% of all 24 MLA layers' OwnerCache gather+scatter stays intra-switch! */
    S16_CHECK(snap.cross_island_tx_bytes == 0ULL);
    /* 2 islands x 24 layers x (7 gathers + 7 scatters) = 672 intra-switch transfers */
    S16_CHECK(snap.intra_switch_tx_bytes == 2ULL * 24ULL * 14ULL * kSliceBytes);
}

/* ============================================================================
 * 7. Multi-Iteration 16-Thread 3-Slot Ring Wraparound + Out-of-Order TSan Stress
 * ============================================================================ */

void test_16thread_ring_wraparound_tsan_stress() {
    using namespace s16;
    Cluster16Fixture fx(262144u);
    reset_simulated_hub_traffic(*fx.hub);

    constexpr uint32_t kIters = 18u; /* Wraps 3-slot ring > 30 times across mixed hops */

    fx.run_16_threads([&](uint32_t r, S16Fabric* fab) -> bool {
        for (uint32_t it = 1u; it <= kIters; ++it) {
            /* 1. Wired 2-hop control step command */
            if (r == 0u) {
                StepCmdHeader hdr{kStepCmdMagic,
                                  static_cast<uint16_t>(StepOpcode::CMD_FORWARD_DECODE),
                                  0u,
                                  it,
                                  sizeof(uint32_t),
                                  it};
                if (!fab->bcast_ctrl_cmd(hdr, &it, sizeof(it))) return false;
            } else {
                StepCmdHeader rx_hdr{};
                uint32_t payload = 0u;
                bool timed_out = false;
                if (!fab->poll_ctrl_cmd(rx_hdr, &payload, sizeof(payload), 60000000ULL, timed_out) ||
                    timed_out || payload != it) {
                    return false;
                }
            }

            /* 2. OwnerCache gather + scatter (varying mla_ordinal -> asymmetric 1-way bursts!) */
            const uint32_t ord = it % 24u;
            std::array<uint64_t, 64> q_slice{};
            q_slice.fill((static_cast<uint64_t>(it) << 16u) | r);
            std::array<uint64_t, 512> joined{};
            if (!fab->owner_cache_gather_queries(
                    it, ord, q_slice.data(), sizeof(q_slice),
                    fx.topo.is_mla_owner(r, ord) ? joined.data() : nullptr)) {
                return false;
            }
            std::array<uint64_t, 64> o_slice{};
            if (!fab->owner_cache_scatter_outputs(
                    it, ord, fx.topo.is_mla_owner(r, ord) ? joined.data() : nullptr,
                    sizeof(o_slice), o_slice.data())) {
                return false;
            }
            if (o_slice[0] != ((static_cast<uint64_t>(it) << 16u) | r)) return false;

            /* 3. Dual-rail >16 KiB AllReduce */
            std::vector<float> vec(6144u, static_cast<float>(r + 1u) * 0.25f);
            std::vector<float> out(6144u, 0.0f);
            if (!fab->ar16_f32(it, vec.data(), out.data(), vec.size())) return false;
            /* Sum_{r=1..16} r * 0.25 = 136 * 0.25 = 34.0f (exact power-of-two fraction!) */
            if (out[0] != 34.0f || out.back() != 34.0f) return false;
        }
        return true;
    });

    const SimHubTrafficSnapshot snap = query_simulated_hub_traffic(*fx.hub);
    S16_CHECK(snap.total_tx_bytes == snap.total_rx_bytes);
    S16_CHECK(snap.out_of_order_deliveries > 0ULL);
}

} // namespace

int main() {
    std::printf("=== spark16-fast Phase 2B Track 2: 16-Rank K2xK8 Collectives & TSan Suite ===\n");
    S16_RUN_TEST(test_pair_local_ar2_zero_cross_island);
    S16_RUN_TEST(test_exchange_sibling_bytes);
    S16_RUN_TEST(test_pair_ag16_inline_and_bulk_xor);
    S16_RUN_TEST(test_sp_gather_registered_after_rs);
    S16_RUN_TEST(test_rs16_bf16_zero_ulp_canonical);
    S16_RUN_TEST(test_paired_xor_rail_completions);
    S16_RUN_TEST(test_ar16_f32_and_bf16_all_regimes_zero_ulp);
    S16_RUN_TEST(test_ar16_f32_to_bf16_round_once);
    S16_RUN_TEST(test_xor_mixed_collective_dma_lifetime);
    S16_RUN_TEST(test_ep16_dispatch_and_canonical_latent_combine);
    S16_RUN_TEST(test_owner_cache_compact_broadcast);
    S16_RUN_TEST(test_owner_cache_24_mla_layers_zero_cross_island);
    S16_RUN_TEST(test_16thread_ring_wraparound_tsan_stress);
    std::printf("=== ALL %d 16-RANK COLLECTIVE TEST SUITES PASSED 100%% ===\n", g_tests_run);
    return 0;
}
