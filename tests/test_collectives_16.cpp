/* ============================================================================
 * tests/test_collectives_16.cpp
 *
 * Phase 2B Track 2 16-Rank Concurrent K_2 □ K_8 Collectives & TSan Stress Suite:
 *   1. `pair_local_ar2_f32_to_bf16`: 1-hop `pos ^ 1` sibling (`<=16 KiB` 1-rail
 *      & `>16 KiB` 50/50 2-rail) + strict 0 cross-island bytes verification.
 *   2. `pair_ag16`: 2-hop AllGather (`<=512 B` inline Direct + Switch
 *      AG8, `32 KiB` dual-rail, and `>512 KiB` 7-phase K_8 XOR schedule).
 *      `alltoall_16`: rank-major transpose, exact wire bytes and RX placement.
 *   3. `rs16_bf16`: 2-hop Reduce-Scatter (`S -> S/16`), proving 0-ULP bit-exact
 *      `canonical_tree_sum_f32_16` -> BF16 RNE parity on ill-conditioned sums.
 *   4. `ar16_f32` & `ar16_bf16`:
 *      - Opt-in `<= 28 KiB` 2-hop `DIRECT_AR2 -> SWITCH_FULL_AR8`
 *      - 2-hop up to 7168 bytes, then 3-hop `SWITCH_RS8 -> DIRECT_AR2 -> SWITCH_AG8`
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
#include "s16_cpu_ref.hpp"
#include "s16_decode_limits.hpp"
#include "s16_ep2_shuffle.hpp"

#include <algorithm>
#include <array>
#include <atomic>
#include <bit>
#include <cmath>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <memory>
#include <string>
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
                              size_t reduce_plane_bytes = 0u, bool single_send_sge = false,
                              bool rdma_schedule = false)
        : topo(s16::S16ClusterTopology::default_spark16()),
          layout(s16::DirectSlabLayout::compute(16u, per_peer_slab_bytes, reduce_plane_bytes))
    {
        s16::SimFabricFaultConfig fcfg{};
        fcfg.randomize_inter_qp_order = true;
        fcfg.synthetic_delay_us = delay_us;
        // Exercise local TX lifetime across three-slot wrap and phase changes.
        fcfg.defer_noninline_reads = true;
        fcfg.single_send_sge = single_send_sge;
        fcfg.rdma_schedule = rdma_schedule;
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

// Independent oracle. Place the rank partials in switch order, then compact
// adjacent pairs in four FP32 passes. The final pass joins the two islands.
float island_tree_reference(const float* values) {
    static constexpr auto topo = s16::S16ClusterTopology::default_spark16();
    float tmp[16];
    for (uint32_t rank = 0; rank < 16u; ++rank) {
        const auto& e = topo.entry(rank);
        tmp[8u * e.island_group + e.island_pos] = values[rank];
    }
    for (size_t count = 16u; count > 1u; count /= 2u)
        for (size_t i = 0u; i < count / 2u; ++i)
            tmp[i] = tmp[2u * i] + tmp[2u * i + 1u];
    return tmp[0];
}

/* ============================================================================
 * 1. `pair_local_ar2_f32_to_bf16` (1-Rail <=16 KiB + 2-Rail >16 KiB, 0 Cross-Island)
 * ============================================================================ */

// Select the first and last expert of each EP8 shard for a full Top-16
// forward. Keep the production 3584 x 3072 geometry and every scale atom.
void test_ep2_shuffle_forward() {
    using namespace s16;
    using ep2::Plane;
    constexpr uint32_t D = 3584u, I = 3072u;
    constexpr uint32_t per_shard = 2u, top_k = 8u * per_shard;
    static_assert(top_k == S16_K31_NUM_EXPERTS_PER_TOKEN);
    Cluster16Fixture fx(256u << 10, 0u, 0u, false, true);
    std::array<ep2::Plan, 16> plans;
    fx.run_16_threads([&](uint32_t rank, S16Fabric* fab) {
        ep2::Vote local{fx.topo.entry(rank).island_group, rank / 2u, rank % 2u, 1u};
        std::array<ep2::Vote, 16> votes{};
        if (!fab->pair_ag16(1, &local, sizeof(local), votes.data()) ||
            !ep2::make_plan(fx.topo, votes, rank, plans[rank])) return false;
        const auto& plan = plans[rank];
        if (plan.peers[plan.slot] != rank || plan.experts.size() != 448u) return false;
        for (uint32_t j = 0; j < 4; ++j) {
            const uint32_t peer = plan.peers[j];
            if (votes[peer].group != local.group || votes[peer].tp_rank != local.tp_rank ||
                plan.experts.local(votes[peer].ep_rank * 112u) != 112u * j) return false;
        }
        auto bad = votes;
        bad[0].ready = 0;
        ep2::Plan tmp;
        if (ep2::make_plan(fx.topo, bad, rank, tmp)) return false;
        bad = votes;
        std::swap(bad[0].ep_rank, bad[2].ep_rank); // TP halves on opposite islands
        if (ep2::make_plan(fx.topo, bad, rank, tmp)) return false;
        votes[10].ep_rank = votes[0].ep_rank;
        return !ep2::make_plan(fx.topo, votes, rank, tmp);
    });

    // Independent direct TP2 and TP8 packers use global row/column
    // coordinates and swizzle individual scale bytes from row major.
    using Packed = std::array<std::vector<uint8_t>, 4>;
    const auto pack = [&](uint32_t ep, uint32_t start, uint32_t width) {
        Packed out;
        for (bool w13 : {true, false}) {
            auto& w = out[w13 ? 0 : 2];
            auto& s = out[w13 ? 1 : 3];
            const uint32_t rows = w13 ? 2u * width : D;
            const uint32_t blocks = (w13 ? D : width) / 32u;
            const auto scale_stride = SfAtom32x4::swizzled_size_bytes(rows, blocks);
            w.resize(per_shard * rows * blocks * 16u);
            s.resize(per_shard * scale_stride);
            for (uint32_t n = 0; n < per_shard * rows; ++n) {
                const uint32_t r = n % rows, local = n / rows;
                const uint32_t expert = ep * 112u + local * 111u;
                const uint32_t row = w13 ? (r / width) * I + start + r % width : r;
                for (uint32_t b = 0; b < blocks; ++b) {
                    const uint32_t block = w13 ? b : start / 32u + b;
                    uint32_t seed = (expert * 1543u + row * 97u + block) * 2654435761u;
                    s[local * scale_stride + SfAtom32x4::swizzled_offset(r, b, blocks)] = 121u + (seed >> 30u);
                    // Even output rows have one nonzero TP8 slice per
                    // TP2 shard. Odd rows exercise all four BF16 partials.
                    const bool live = w13 || (row & 1u) || (block / 12u) % 4u == (row / 2u) % 4u;
                    for (uint32_t i = 0; i < 16; ++i) {
                        seed = seed * 1664525u + 1013904223u;
                        w[(n * blocks + b) * 16u + i] = live ? ((seed >> 24u) & 0x77u) : 0u;
                    }
                }
            }
        }
        return out;
    };

    // A latent with just the last K32 block active still exercises every
    // W13 output row. Quantize each SiTU block before computing all W2 rows.
    using Latent = std::array<float, D>;
    using Reference = std::array<double, D>;
    const auto forward = [](const Packed& packed, uint32_t e, uint32_t width,
                            Latent& out, Reference& unrounded) {
        auto dot = [&](uint32_t plane, uint32_t row, uint32_t block,
                       const fp8_e4m3_t* x, ue8m0_t scale) {
            const uint32_t kb = (plane ? width : D) / 32u;
            const uint32_t rows = plane ? D : 2u * width;
            mxfp4_e2m1x2_t w[16];
            std::memcpy(w, packed[plane].data() + ((e * rows + row) * kb + block) * 16u, 16);
            const auto off = e * rows * kb + SfAtom32x4::swizzled_offset(row, block, kb);
            return dot_mxfp8_mxfp4_block32(x, scale, w, ue8m0_t{packed[plane + 1u][off]});
        };
        fp8_e4m3_t x[32];
        std::fill_n(x, 32, fp8_e4m3_t::from_float_sat(0.25f));
        std::vector<fp8_e4m3_t> a(width);
        std::vector<ue8m0_t> scales(width / 32u);
        for (uint32_t i = 0; i < width; i += 32u) {
            float z[32];
            for (uint32_t j = 0; j < 32u; ++j)
                z[j] = cpu_ref::situ_scalar_f32(dot(0, i + j, 111, x, ue8m0_t{127}),
                                                dot(0, width + i + j, 111, x, ue8m0_t{127}));
            quantize_mxfp8_block32(z, a.data() + i, scales[i / 32u]);
        }
        for (uint32_t d = 0; d < D; ++d) {
            float halves[2]{};
            for (uint32_t b = 0; b < width / 32u; ++b) {
                const float block = dot(2, d, b, a.data() + 32u * b, scales[b]);
                halves[(b / 4u) % 2u] += block;
                unrounded[d] += double(block) / top_k;
            }
            out[d] += bf16_t::from_float((halves[0] + halves[1]) / top_k).to_float();
        }
    };

    std::array<Latent, 16> old_partial{}, new_partial{};
    std::vector<Reference> old_ref(16), new_ref(16);
    reset_simulated_hub_traffic(*fx.hub);
    fx.run_16_threads([&](uint32_t rank, S16Fabric* fab) {
        const auto& plan = plans[rank];
        const uint32_t first = (rank % 2u) * 1536u;
        const auto src = pack(rank / 2u, first, 1536u);
        for (uint32_t e = 0; e < per_shard; ++e)
            forward(src, e, 1536u, old_partial[rank], old_ref[rank]);
        Packed stage;
        uint64_t seq = 2u;
        for (size_t i = 0; i < 4u; ++i) {
            const Plane p = static_cast<Plane>(i);
            const uint32_t strip = ep2::slice_bytes(p) / 16u;
            const uint32_t quarter = src[i].size() / 4u;
            if (quarter * 4u * (112u / per_shard) != ep16::plane_bytes(p)) return false;
            stage[i].resize(4u * quarter);
            for (uint32_t j = 0; j < 4u; ++j)
                for (uint32_t v = 0; v < quarter / 16u; ++v)
                    std::memcpy(stage[i].data() + j * quarter + v * 16u,
                                src[i].data() + ep2::source_vector(j, v, strip) * 16u, 16u);
            if (!ep2::exchange(*fab, seq, plan, stage[i].data(), quarter)) return false;
        }
        for (uint32_t e = 0; e < 4; ++e) {
            const auto direct = pack(plan.peers[e] / 2u, first + plan.slot * 384u, 384u);
            for (uint32_t p = 0; p < 4; ++p)
                if (std::memcmp(stage[p].data() + e * direct[p].size(),
                                direct[p].data(), direct[p].size()) != 0) return false;
            for (uint32_t j = 0; j < per_shard; ++j)
                forward(stage, e * per_shard + j, 384u, new_partial[rank], new_ref[rank]);
        }
        return seq == 14;
    });
    const auto traffic = query_simulated_hub_traffic(*fx.hub);
    S16_CHECK(traffic.cross_island_tx_bytes == 0 && traffic.dual_rail_striped_ops > 0);
    // Dyadic block products in this fixture sum exactly in FP64. Test the
    // underlying dense forward separately from the TP-dependent BF16 casts.
    for (uint32_t d = 0; d < D; ++d) {
        double a = 0, b = 0;
        for (uint32_t r = 0; r < 16; ++r) {
            a += old_ref[r][d];
            b += new_ref[r][d];
        }
        S16_CHECK(a > 0 && a == b);
    }
    fx.run_16_threads([&](uint32_t rank, S16Fabric* fab) {
        Latent a{}, b{};
        if (!fab->ar16_f32(14, old_partial[rank].data(), a.data(), D) ||
            !fab->ar16_f32(15, new_partial[rank].data(), b.data(), D)) return false;
        for (uint32_t d = 0; d < D; ++d) {
            // BF16 rounding precedes the collective, so changing TP can
            // change a dense dot by up to two BF16 rounding errors.
            if (!(a[d] > 0 && b[d] > 0) || (!(d & 1u) && a[d] != b[d]) ||
                std::abs(a[d] - b[d]) > 0.008f * a[d]) return false;
        }
        return true;
    });
}

// Use one complete expert from every EP8 shard. Compare the device
// permutation's address map with independent row/column coordinates,
// including W13 rows 191/192 and both six-scale W2 tails.
void test_ep1_dac_shuffle() {
    using namespace s16;
    using ep1::Plane;
    Cluster16Fixture fx(256u << 10, 3u);
    std::array<ep2::Vote, 16> votes{};
    std::array<ep2::Plan, 16> plans{};
    for (uint32_t r = 0; r < 16u; ++r)
        votes[r] = {fx.topo.entry(r).island_group, r / 2u, r % 2u, 1u};
    for (uint32_t r = 0; r < 16u; ++r)
        S16_CHECK(ep2::make_plan(fx.topo, votes, r, plans[r]));
    const auto compact = [](MoeExpertRange e) {
        return MoeExpertRange{e.begin0 / 112u, e.count0 / 112u, e.begin1 / 112u, e.count1 / 112u};
    };
    const auto pack = [&](uint8_t* dst, Plane p, uint32_t shard, uint32_t rank, uint32_t width, uint32_t half) {
        const bool gate = p == Plane::W13 || p == Plane::W13Scale;
        const bool scale = p == Plane::W13Scale || p == Plane::W2Scale;
        const uint32_t first = (rank % 2u) * 1536u + plans[rank].slot * 384u + half * 192u;
        const uint32_t blocks = (gate ? 3584u : width) / 32u;
        for (uint32_t row = 0; row < (gate ? 2u * width : 3584u); ++row) {
            const uint32_t global = gate ? row / width * 3072u + first + row % width : row;
            for (uint32_t b = 0; b < blocks; ++b) {
                const uint32_t kb = gate ? b : first / 32u + b;
                uint32_t v = ((shard * 6144u + global) * 112u + kb) * 2654435761u;
                if (scale) {
                    const size_t off = blocks == 6u ? row * blocks + b :
                        SfAtom32x4::swizzled_offset(row, b, blocks);
                    dst[off] = static_cast<uint8_t>(v >> 24u);
                } else {
                    for (uint32_t j = 0; j < 16u; j += 4u) {
                        std::memcpy(dst + (row * blocks + b) * 16u + j, &v, 4u);
                        v = v * 1664525u + 1013904223u;
                    }
                }
            }
        }
    };
    fx.run_16_threads([&](uint32_t rank, S16Fabric* fab) {
        const auto peer = fx.topo.cross_island_direct_partner_rank(rank);
        const auto group = fx.topo.entry(rank).island_group;
        const auto local = compact(plans[rank].experts), remote = compact(plans[peer].experts);
        uint64_t seq = 1u;
        for (size_t i = 0; i < 4u; ++i) {
            const auto p = static_cast<Plane>(i);
            const uint32_t stride = ep1::expert_bytes(p), unit = ep1::unit_bytes(p);
            std::vector<uint8_t> src(8u * stride), stage(src.size()), out(src.size()), expected(stride);
            for (uint32_t j = 0; j < 4u; ++j)
                pack(src.data() + 2u * j * stride, p, plans[rank].peers[j] / 2u, rank, 384u, 0u);
            for (uint32_t h = 0; h < 2u; ++h) {
                for (uint32_t v = 0; v < 4u * stride / unit; ++v) {
                    const auto index = ep1::source_unit(p, h, v);
                    if (index >= src.size() / unit) return false;
                    std::memcpy(stage.data() + h * 4u * stride + v * unit, src.data() + index * unit, unit);
                }
            }
            if (!ep1::exchange(*fab, seq, group, local, remote, stage.data(), stride,
                [&](size_t off, const uint8_t* data, size_t n) {
                    if (off + n > out.size()) return false;
                    std::memcpy(out.data() + off, data, n);
                    return true;
                })) return false;
            for (uint32_t j = 0; j < 8u; ++j) {
                pack(expected.data(), p, j, local.local(j) < 4u ? rank : peer, 192u, group);
                if (std::memcmp(out.data() + stride * j, expected.data(), stride)) return false;
            }
        }
        return seq == 5u;
    });
    const auto traffic = query_simulated_hub_traffic(*fx.hub);
    S16_CHECK(traffic.cross_island_tx_bytes > 0 && traffic.dual_rail_striped_ops > 0);
}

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
        if (fab->exchange_peer_bytes(4, r, p, p, 1u) ||
            fab->exchange_peer_bytes(4, 16u, p, p, 1u) ||
            fab->exchange_peer_bytes(4, fx.topo.cross_island_direct_partner_rank(r), p, p, 1u) ||
            fab->exchange_sibling_bytes(4, nullptr, p, 1u) ||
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
 * 2. `pair_ag16` (Inline <=512B, Dual-Rail 32 KiB, & >512 KiB 7-Phase XOR)
 * ============================================================================ */

void test_pair_ag16_inline_and_bulk_xor() {
    using namespace s16;
    Cluster16Fixture fx(1u << 20, 3u, 0u, false, true);

    for (size_t shard_bytes : {128u, 192u, 256u, 257u, 448u, 455u, 512u, 513u, 24576u /* Dual-rail */,
                               40960u /* AG8 XOR */, 4u * 524288u + 53u /* ring wrap + short tail */}) {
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
        // The switch hop writes two shards per peer, the direct hop just one.
        if (shard_bytes <= 256u) S16_CHECK(snap.inline_blueflame_posts == 16u * 8u);
        else if (shard_bytes <= 512u) S16_CHECK(snap.inline_blueflame_posts == 16u);
        else if (shard_bytes == 513u) S16_CHECK(snap.inline_blueflame_posts == 0u);
        if (shard_bytes * 16u > S16ClusterTopology::kXorPacingThresholdBytes) {
            S16_CHECK(snap.xor_7phase_schedules == 16u * ((shard_bytes + 524287u) / 524288u));
        }
    }
}

void test_alltoall_16_rank_major_and_traffic() {
    using namespace s16;
    // 36 KiB slices force both the switch stripes and three-slot wrap.
    constexpr size_t tile = 36u << 10;
    Cluster16Fixture fx(16u * tile, 3u, 0u, false, true);
    fx.run_16_threads([](uint32_t, S16Fabric* fab) {
        std::array<uint8_t, 33> buf{};
        return fab->alltoall_16(0u, nullptr, 0u, nullptr) &&
            !fab->alltoall_16(0u, nullptr, 1u, buf.data()) &&
            !fab->alltoall_16(0u, buf.data(), 1u, nullptr) &&
            !fab->alltoall_16(0u, buf.data(), SIZE_MAX, buf.data()) &&
            !fab->alltoall_16(0u, buf.data(), 2u, buf.data() + 1u) &&
            !fab->alltoall_16(0u, buf.data(), 1u, fab->ring_control());
    });

    // Inline, direct striping boundary, MXFP8 latent and BF16 tap shards.
    for (size_t bytes : {1u, 232u, 2048u, 2049u, 300u * 232u, 60u * 2240u * 2u}) {
        reset_simulated_hub_traffic(*fx.hub);
        fx.run_16_threads([&](uint32_t rank, S16Fabric* fab) {
            const auto value = [](uint32_t src, uint32_t dst, size_t i) {
                return static_cast<uint8_t>((16u * src + dst) ^ (i * 17u + (i >> 12)));
            };
            std::vector<uint8_t> in(16u * bytes + 2u, 0xb3), out(in.size(), 0x6a);
            for (uint32_t dst = 0; dst < 16u; ++dst)
                for (size_t i = 0; i < bytes; ++i)
                    in[1u + dst * bytes + i] = value(rank, dst, i);
            // The input may be reused as soon as the operation returns.
            auto* src = in.data() + 1u;
            auto* dst = rank & 1u ? src : out.data() + 1u;
            if (!fab->alltoall_16(1u, src, bytes, dst)) return false;
            for (uint32_t peer = 0; peer < 16u; ++peer) {
                for (size_t i = 0; i < bytes; ++i) {
                    if (dst[peer * bytes + i] != value(peer, rank, i)) return false;
                    if (src != dst && src[peer * bytes + i] != value(rank, peer, i)) return false;
                }
            }
            return in.front() == 0xb3 && in.back() == 0xb3 &&
                   out.front() == 0x6a && out.back() == 0x6a;
        });
        const auto snap = query_simulated_hub_traffic(*fx.hub);
        S16_CHECK(snap.cross_island_tx_bytes == 16u * 8u * bytes);
        S16_CHECK(snap.intra_switch_tx_bytes == 16u * 14u * bytes);
        S16_CHECK(snap.total_tx_bytes == snap.total_rx_bytes);
        S16_CHECK(snap.xor_7phase_schedules == 16u * ((bytes + tile - 1u) / tile));
        S16_CHECK((snap.dual_rail_striped_ops > 0u) == (bytes > 2048u));
    }
}

void test_dsa_logical_rank_exchange() {
    using namespace s16;
    Cluster16Fixture fx(256u << 10, 2u, 0u, false, true);
    constexpr size_t q_bytes = S16_K31_DSA_INDEX_Q_DIM / 16u * sizeof(bf16_t);
    constexpr size_t words = q_bytes / sizeof(uint32_t);
    constexpr size_t k = S16_K31_DSA_INDEX_TOPK;
    constexpr size_t row_bytes = k * sizeof(int32_t);
    static_assert(q_bytes == 512u && row_bytes == 8192u);
    // Exercise a full chunk, partial chunks and up to seven empty ranks.
    // The last case also wraps the pair-gather slot during index exchange.
    for (uint32_t rows : {16u, 17u, 31u, 65u, 257u}) {
        const size_t chunk = (rows + 15u) / 16u;
        const size_t half = 16u * chunk * row_bytes;
        const bool weight_gather = rows & 1u;
        const uint32_t first = weight_gather ? 512u : 0u;
        reset_simulated_hub_traffic(*fx.hub);
        fx.run_16_threads([&](uint32_t rank, S16Fabric* fab) {
            const auto pos = fx.topo.entry(rank).island_pos;
            const auto plan = dsa_shard(16u, 16u, rank, pos, rows, 1u << 20, true, true,
                                        rows == 17u, pos == 3u, half, q_bytes, row_bytes);
            if (!plan.routed || plan.ways != 16u || plan.chunk != chunk ||
                plan.begin != std::min<size_t>(rows, rank * chunk) ||
                plan.end != std::min<size_t>(rows, (rank + 1u) * chunk)) return false;
            // Emulate the uint4 slice routing, including zero padded rows.
            const auto query = [rows, first](uint32_t src, size_t row, size_t word) -> uint32_t {
                return row < rows ? ((1u + src) << 24u) | ((first + row) << 8u) | word : 0u;
            };
            std::vector<uint32_t> tx(16u * chunk * words), rx(tx.size(), UINT32_MAX);
            for (uint32_t dst = 0; dst < 16u; ++dst) {
                const auto slice = (kDsaLogicalRanks >> (dst * 4u)) & 15u;
                for (size_t i = 0; i < chunk * words; ++i)
                    tx[dst * chunk * words + i] = query(rank, slice * chunk + i / words, i % words);
            }
            if (!fab->alltoall_16(1u, tx.data(), chunk * q_bytes, rx.data())) return false;
            for (uint32_t src = 0; src < 16u; ++src)
                for (size_t i = 0; i < chunk * words; ++i)
                    if (rx[src * chunk * words + i] != query(src, rank * chunk + i / words, i % words))
                        return false;
            if (weight_gather) {
                // Two BF16 heads per rank. Every rank contributes all rows.
                for (uint32_t i = 0; i < rows; ++i) tx[i] = (rank << 16u) | (first + i);
                if (!fab->pair_ag16(2u, tx.data(), rows * sizeof(uint32_t), rx.data())) return false;
                for (uint32_t src = 0u; src < 16u; ++src)
                    for (uint32_t i = plan.begin; i < plan.end; ++i)
                        if (rx[src * rows + i] != ((src << 16u) | (first + i))) return false;
            }
            std::vector<int32_t> topk(chunk * k, -1), gathered(16u * chunk * k, -2);
            for (uint32_t i = plan.begin; i < plan.end; ++i)
                for (size_t j = 0; j < k; ++j) topk[(i - plan.begin) * k + j] = (first + i) * k + j;
            // Even an empty owner sends a full -1 slice. Logical rank order
            // must make the prefix directly usable without a permutation.
            if (!fab->pair_ag16(3u, topk.data(), chunk * row_bytes, gathered.data())) return false;
            for (size_t i = 0; i < gathered.size(); ++i)
                if (gathered[i] != (i < rows * k ? int32_t(first * k + i) : -1)) return false;
            return true;
        });
        const auto traffic = query_simulated_hub_traffic(*fx.hub);
        const size_t pair = chunk * row_bytes + (weight_gather ? rows * sizeof(uint32_t) : 0u);
        S16_CHECK(traffic.cross_island_tx_bytes == 16u * (8u * chunk * q_bytes + pair));
        S16_CHECK(traffic.intra_switch_tx_bytes == 16u * 14u * (chunk * q_bytes + pair));
        S16_CHECK(traffic.total_tx_bytes == traffic.total_rx_bytes);
    }
}

void test_sp_gather_registered_after_rs() {
    using namespace s16;
    // 32 KiB pair chunks exercise both rails, slot wrap and an uneven tail.
    Cluster16Fixture fx(65536u, 3u, 3u << 20, false, true);
    constexpr size_t max_bytes = (3u << 20) / 16u * 15u / 16u;
    S16_CHECK(fx.layout.can_gather_sp(max_bytes));
    S16_CHECK(!fx.layout.can_gather_sp(max_bytes + 1));
    S16_CHECK(fx.layout.can_gather_sp(max_bytes - 3u, 48u));
    S16_CHECK(!fx.layout.can_gather_sp(max_bytes - 3u, 49u));
    S16_CHECK(!fx.layout.can_gather_sp(1u, SIZE_MAX));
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
        if (fab->alltoall_16(0, shard.data(), max_bytes + 1u, out)) return false;
        if (fab->pair_ag16(0, shard.data(), max_bytes, out + 1u)) return false;
        if (fab->alltoall_16(0, shard.data(), max_bytes, out + 1u)) return false;
        uint64_t seq = 1;
        // Keep the lower microbatch live during peer writes to the upper
        // subrange. The second gather must honor the same byte offset on
        // all 16 ranks for both protocols.
        constexpr size_t a = 4u * 7392u, b = 5u * 7392u;
        for (bool transpose : {false, true}) {
            if (!fab->rs16_bf16(seq++, tx, rx, n) ||
                !fab->rs16_bf16(seq++, tx + n, rx + n / 16u, n)) return false;
            std::fill_n(shard.begin(), a, static_cast<uint8_t>(rank));
            if (!fab->pair_ag16(seq++, shard.data(), a, out)) return false;
            shard.resize(16u * b);
            for (uint32_t i = 0u; i < 16u; ++i)
                std::fill_n(shard.data() + i * b, b, static_cast<uint8_t>(32u + rank + i));
            auto* upper = out + 16u * a;
            if (transpose) {
                if (!fab->alltoall_16(seq++, shard.data(), b, upper)) return false;
            } else if (!fab->pair_ag16(seq++, shard.data(), b, upper)) return false;
            for (size_t i = 0u; i < 16u * a; ++i)
                if (out[i] != i / a) return false;
            for (size_t i = 0u; i < 16u * b; ++i)
                if (upper[i] != 32u + i / b + (transpose ? rank : 0u)) return false;
        }
        // Each RS starts only after this rank consumed the previous gather.
        // Do not barrier between iterations or clear peers' destinations.
        for (size_t bytes : {6u * 3696u, 7u * 7488u, 19u * 7392u, 4u * 32768u + 53u,
                             6u * 3696u, 19u * 7392u, 300u * 232u, 300u * 232u + 53u}) {
            if (!fab->rs16_bf16(seq++, tx, rx, n)) return false;
            const bool transpose = bytes == 300u * 232u || bytes == 300u * 232u + 53u;
            const auto value = [round = seq](uint32_t r, uint32_t dst, size_t i) {
                return static_cast<uint8_t>(r * 29u + i * 13u + (i >> 13) + round * 37u + dst * 11u);
            };
            shard.resize((transpose ? 16u : 1u) * bytes);
            for (uint32_t dst = 0; dst < (transpose ? 16u : 1u); ++dst)
                for (size_t i = 0; i < bytes; ++i)
                    shard[dst * bytes + i] = value(rank, dst, i);
            if (transpose) {
                if (!fab->alltoall_16(seq++, shard.data(), bytes, out)) return false;
            } else if (!fab->pair_ag16(seq++, shard.data(), bytes, out)) return false;
            if (rank == seq % 16u) std::this_thread::yield();
            for (size_t i = 0; i < n / 16u; ++i)
                if (rx[i] != bf16_t::from_float(120.f)) return false;
            for (uint32_t src = 0; src < 16u; ++src)
                for (size_t i = 0; i < bytes; ++i)
                    if (out[src * bytes + i] != value(src, transpose ? rank : 0u, i)) return false;
        }
        return true;
    });
}

void test_sp_routed_gathers_preserve_both_microbatches() {
    using namespace s16;
    constexpr uint32_t rows = 1025u;
    constexpr uint32_t split = prefill_split_rows(rows, PrefillMode::Hybrid, true, false, false, 1u);
    constexpr size_t h = S16_K31_HIDDEN_SIZE, latent = S16_K31_ROUTED_EXPERT_HIDDEN_SIZE;
    constexpr size_t hidden = h + h / 32u + 6u * S16_K31_NUM_EXPERTS_PER_TOKEN;
    constexpr size_t down = latent + latent / 32u;
    constexpr size_t padded = (rows + 15u) & ~15u;
    constexpr size_t full = padded * h * sizeof(bf16_t);
    static_assert(split == 512u && hidden == 7488u && down == 3696u);
    for (const bool fits : {true, false}) {
        Cluster16Fixture fx(128u << 10, 2u, fits ? full : (9u << 20), false, true);
        const size_t start = routed_gather_offset(rows, 0u, hidden, down);
        S16_CHECK(start == padded * hidden && fx.layout.can_gather_sp(start / 16u));
        S16_CHECK(fx.layout.can_gather_sp(rows * down / 16u, start) == fits);
        fx.run_16_threads([&](uint32_t rank, S16Fabric* fab) {
            auto* base = static_cast<uint8_t*>(fx.slabs[rank]->ptr);
            auto* plane = base + fx.layout.sp_gather_offset();
            auto* tx = reinterpret_cast<bf16_t*>(base + fx.layout.reduce_tx_offset);
            auto* rx = reinterpret_cast<bf16_t*>(base + fx.layout.reduce_rx_offset);
            constexpr size_t n = 16u * 256u;
            std::fill_n(tx, n, bf16_t::from_float(float(rank)));
            if (!fab->rs16_bf16(1u, tx, rx, n, true)) return false;
            std::vector<uint8_t> staged(rows * down + 1u, 0xaa), packet;
            const auto parts = {sp_rows(0u, split, rank), sp_rows(split, rows - split, rank)};
            // Publish both hidden gathers and both down gathers before
            // unpack. B has padding only in its hidden packet.
            uint64_t seq = 2u;
            for (bool verify : {false, true}) {
                for (bool routed : {false, true}) {
                    for (const auto part : parts) {
                        const size_t bytes = routed ? part.count * down / 16u : part.local * hidden;
                        const size_t offset = routed ? routed_gather_offset(rows, part.first, hidden, down)
                                                     : part.first * hidden;
                        auto* out = routed && !fits ? staged.data() + part.first * down : plane + offset;
                        if (!(routed && !fits) && !fx.layout.can_gather_sp(bytes, offset)) return false;
                        const auto payload = [&](uint32_t src) {
                            const uint8_t tag = 1u + src + (routed ? 64u : 0u) + (part.first ? 32u : 0u);
                            packet.assign(bytes, tag);
                            if (!routed) {
                                const auto valid = sp_rows(part.first, part.count, src).valid;
                                std::fill(packet.begin() + valid * hidden, packet.end(), 0u);
                            }
                        };
                        if (!verify) {
                            payload(rank);
                            if (!fab->pair_ag16(seq++, packet.data(), bytes, out)) return false;
                        } else {
                            for (uint32_t src = 0u; src < 16u; ++src) {
                                payload(src);
                                if (std::memcmp(out + src * bytes, packet.data(), bytes)) return false;
                            }
                        }
                    }
                }
            }
            return staged.back() == 0xaa && std::all_of(rx, rx + n / 16u,
                [](bf16_t v) { return v.to_float() == 120.f; });
        });
    }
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
            oracle_full[i] = bf16_t::from_float(island_tree_reference(vals));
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

void test_rs16_two_sge_and_fallback() {
    using namespace s16;
    // One bulk tile and a short tail. Reuse the registered producer
    // immediately to expose late reads from either SGE on a delayed NIC.
    constexpr size_t tile_elems = 327680u;
    constexpr size_t n = tile_elems + 16u * 37u;
    constexpr size_t shard = n / 16u;
    std::vector<bf16_t> expected(n);
    for (size_t i = 0; i < n; ++i) {
        float vals[16];
        for (uint32_t rank = 0; rank < 16u; ++rank)
            vals[rank] = bf16_t::from_float(adversarial_val(rank, i)).to_float();
        expected[i] = bf16_t::from_float(island_tree_reference(vals));
    }
    for (const bool single : {false, true}) {
        Cluster16Fixture fx(tile_elems * sizeof(bf16_t), 5u, n * sizeof(bf16_t), single);
        fx.run_16_threads([&](uint32_t rank, S16Fabric* fab) {
            auto* base = static_cast<uint8_t*>(fx.slabs[rank]->ptr);
            auto* tx = reinterpret_cast<bf16_t*>(base + fx.layout.reduce_tx_offset);
            auto* rx = reinterpret_cast<bf16_t*>(base + fx.layout.reduce_rx_offset);
            std::vector<bf16_t> local(n);
            for (size_t i = 0; i < n; ++i)
                local[i] = bf16_t::from_float(adversarial_val(rank, i));
            for (uint32_t pass = 0; pass < 2u; ++pass) {
                std::copy(local.begin(), local.end(), tx);
                if (!fab->rs16_bf16(pass + 1u, pass ? tx : local.data(), rx, n)) return false;
                std::fill_n(tx, n, bf16_t::from_bits(0x7fc1));
                if (std::memcmp(rx, expected.data() + rank * shard, shard * sizeof(bf16_t))) return false;
            }
            return true;
        });
        const auto snap = query_simulated_hub_traffic(*fx.hub);
        constexpr size_t calls = 16u * 2u;
        S16_CHECK(snap.switch_two_sge_posts == calls * (single ? 0u : 6u));
        // Phase 7 stays striped. All seven peers stripe the small tail.
        S16_CHECK(snap.switch_payload_posts == calls * ((single ? 12u : 6u) + 2u + 14u));
        S16_CHECK(snap.intra_switch_tx_bytes == calls * 14u * shard * sizeof(bf16_t));
        S16_CHECK(snap.cross_island_tx_bytes == calls * shard * sizeof(float));
        S16_CHECK(snap.total_tx_bytes == snap.total_rx_bytes);
    }
}

void test_rs16_pipelined_strips_and_ring_wrap() {
    using namespace s16;
    // 33 rows per rank, so neither slicing scheme can divide rows evenly.
    // A reduced ring slot exercises many bulk tiles and a short final tile
    // even for a single strip. The NIC reads both SGEs after each post.
    constexpr size_t rows = 528u, h = 7168u, n = rows * h, shard = n / 16u;
    constexpr size_t tile_bytes = 544u << 10;
    static_assert(n * sizeof(bf16_t) / 4u > 3u * tile_bytes);
    Cluster16Fixture fx(tile_bytes, 3u, n * sizeof(bf16_t), false, true);
    fx.run_16_threads([&](uint32_t rank, S16Fabric* fab) {
        auto* base = static_cast<uint8_t*>(fx.slabs[rank]->ptr);
        auto* tx = reinterpret_cast<bf16_t*>(base + fx.layout.reduce_tx_offset);
        auto* rx = reinterpret_cast<bf16_t*>(base + fx.layout.reduce_rx_offset);
        std::vector<bf16_t> expected(shard);
        for (size_t i = 0u; i < shard; ++i) {
            float values[16];
            for (uint32_t src = 0u; src < 16u; ++src)
                values[src] = bf16_t::from_float(adversarial_val(src, rank * shard + i)).to_float();
            expected[i] = bf16_t::from_float(island_tree_reference(values));
        }
        uint64_t seq = 1u;
        for (size_t strips : {1u, 2u, 4u}) {
            const size_t width = h / strips;
            const size_t count = n / strips;
            for (size_t s = 0u; s < strips; ++s) {
                auto* in = tx + s * count;
                for (size_t row = 0u; row < rows; ++row) {
                    for (size_t j = 0u; j < width; ++j) {
                        in[row * width + j] = bf16_t::from_float(adversarial_val(rank, row * h + s * width + j));
                    }
                }
                // Mix staging and registration on the same ring rotation.
                std::vector<bf16_t> staged;
                if (strips == 2u && rank % 3u == 0u) staged.assign(in, in + count);
                if (!fab->rs16_bf16(seq++, staged.empty() ? in : staged.data(), rx + s * count / 16u, count))
                    return false;
                std::fill_n(in, count, bf16_t::from_bits(0x7fc1));
            }
            for (size_t s = 0u; s < strips; ++s) {
                for (size_t row = 0u; row < rows / 16u; ++row) {
                    if (std::memcmp(rx + s * count / 16u + row * width,
                                    expected.data() + row * h + s * width, width * sizeof(bf16_t))) return false;
                }
            }
        }
        return true;
    });
    const auto traffic = query_simulated_hub_traffic(*fx.hub);
    S16_CHECK(traffic.intra_switch_tx_bytes == 3u * 16u * 14u * shard * sizeof(bf16_t));
    S16_CHECK(traffic.cross_island_tx_bytes == 3u * 16u * shard * sizeof(float));
    S16_CHECK(traffic.total_tx_bytes == traffic.total_rx_bytes);
    S16_CHECK(traffic.switch_two_sge_posts > 0u);
    S16_CHECK(traffic.out_of_order_deliveries > 0u);
}

void test_rs16_registered_shard_and_wave() {
    using namespace s16;
    constexpr const char* tile_env = "S16_RS16_REGISTERED_SHARD_ELEMS";
    constexpr const char* wave_env = "S16_RS16_SWITCH_WAVE";
    constexpr const char* profile_env = "S16_PROFILE";
    const auto save = [](const char* name) {
        const char* old = std::getenv(name);
        return [name, value = std::string(old ? old : ""), had = old != nullptr]() {
            S16_CHECK((had ? ::setenv(name, value.c_str(), 1) : ::unsetenv(name)) == 0);
        };
    };
    const auto restore_tile = save(tile_env), restore_wave = save(wave_env), restore_profile = save(profile_env);
    // An odd, non-period-aligned tail catches accidental shard rounding.
    // The registered case must fit a 1 MiB peer stripe exactly.
    constexpr size_t shard = 262144u + 37u, n = 16u * shard, offset = 256u, period = 509u;
    std::array<std::array<bf16_t, period>, 16> input{};
    std::array<bf16_t, period> expected{};
    for (size_t i = 0u; i < period; ++i) {
        float values[16];
        for (uint32_t r = 0u; r < 16u; ++r) {
            input[r][i] = bf16_t::from_float(adversarial_val(r, i));
            values[r] = input[r][i].to_float();
        }
        expected[i] = bf16_t::from_float(island_tree_reference(values));
    }
    struct Case {
        const char* shard_env;
        const char* wave_env;
        size_t slot_bytes, limit;
        uint32_t voted, wave;
    };
    for (const Case cfg : {
            Case{"163840", "auto", 1u << 20, 32768u, 163840u, 0u},
            Case{"262144", "4", 1u << 20, 262144u, 262144u, 4u},
            Case{"262144", "2", 512u << 10, 131072u, 262144u, 2u}}) {
        S16_CHECK(::setenv(tile_env, cfg.shard_env, 1) == 0);
        S16_CHECK(::setenv(wave_env, cfg.wave_env, 1) == 0);
        S16_CHECK(::setenv(profile_env, "1", 1) == 0);
        Cluster16Fixture fx(cfg.slot_bytes, 2u, (n + 2u * offset) * sizeof(bf16_t), false, true);
        // Frozen at fabric startup, including auto. A later override must
        // not change the switch plan after ranks have already voted.
        S16_CHECK(::setenv(tile_env, "163840", 1) == 0);
        S16_CHECK(::setenv(wave_env, "auto", 1) == 0);
        for (bool mixed : {false, true}) {
            reset_simulated_hub_traffic(*fx.hub);
            fx.run_16_threads([&](uint32_t rank, S16Fabric* fab) {
                if (fab->rs16_registered_shard_elems() != cfg.voted || fab->rs16_switch_wave() != cfg.wave)
                    return false;
                auto* base = static_cast<uint8_t*>(fx.slabs[rank]->ptr);
                auto* tx = reinterpret_cast<bf16_t*>(base + fx.layout.reduce_tx_offset) + offset;
                auto* rx = reinterpret_cast<bf16_t*>(base + fx.layout.reduce_rx_offset) + offset / 16u;
                const auto guard = bf16_t::from_bits(0x7fc1u);
                rx[-1] = rx[shard] = tx[-1] = tx[n] = guard;
                for (size_t i = 0u; i < n; i += period)
                    std::copy_n(input[rank].data(), std::min(period, n - i), tx + i);
                std::vector<bf16_t> staged;
                if (mixed && rank % 3u == 0u) staged.assign(tx, tx + n);
                if (!fab->rs16_bf16(mixed ? 2u : 1u, staged.empty() ? tx : staged.data(), rx, n, !mixed))
                    return false;
                std::memset(tx, 0xff, n * sizeof(bf16_t));
                for (size_t i = 0u; i < shard; ) {
                    const size_t phase = (rank * shard + i) % period;
                    const size_t span = std::min(period - phase, shard - i);
                    if (std::memcmp(rx + i, expected.data() + phase, span * sizeof(bf16_t))) return false;
                    i += span;
                }
                return rx[-1] == guard && rx[shard] == guard && tx[-1] == guard && tx[n] == guard;
            });
            const auto traffic = query_simulated_hub_traffic(*fx.hub);
            const size_t limit = mixed ? cfg.slot_bytes / (16u * sizeof(bf16_t)) : cfg.limit;
            const size_t full = shard / limit;
            const bool bulk = limit * sizeof(float) > S16ClusterTopology::kXorPacingThresholdBytes / 8u;
            S16_CHECK(shard % limit == 37u);
            // All staged or mixed tiles retain the automatic pacing. A
            // short tail adds exactly one wave regardless of the override.
            const auto wave = !mixed && cfg.wave ? cfg.wave : limit <= 65536u ? 4u : 2u;
            const size_t waves = full * (bulk ? (7u + wave - 1u) / wave : 1u) + 1u;
            const auto* k2k8 = dynamic_cast<K2K8BaseFabric*>(fx.fabrics.front().get());
            S16_CHECK(k2k8 && k2k8->profiled_rs16_waves() == waves);
            S16_CHECK(traffic.switch_two_sge_posts == 16u * full * (bulk ? 6u : 0u));
            S16_CHECK(traffic.switch_payload_posts == 16u * (full * (bulk ? 8u : 14u) + 14u));
            S16_CHECK(traffic.intra_switch_tx_bytes == 16u * 14u * shard * sizeof(bf16_t));
            S16_CHECK(traffic.cross_island_tx_bytes == 16u * shard * sizeof(float));
            S16_CHECK(traffic.total_tx_bytes == traffic.total_rx_bytes);
        }
    }
    restore_tile();
    restore_wave();
    restore_profile();
}

void test_paired_xor_rail_completions() {
    using namespace s16;
    // The first six phases each use a single parity QP. Only phase seven
    // needs flags on both rails. Check the actual delivery cells after all
    // ranks join, including ring reuse for RS8 -> DIRECT_AR2 -> AG8.
    constexpr size_t n = 16u * 32768u;
    // Exercise the bulk helper group at the exact dispatch boundary.
    constexpr const char* pool = "S16_REDUCE_POOL_THREADS";
    const char* previous = std::getenv(pool);
    const std::string saved = previous ? previous : "";
    S16_CHECK(::setenv(pool, "6", 1) == 0);
    Cluster16Fixture fx(n * sizeof(bf16_t), 3u, 0u, false, true);
    S16_CHECK((previous ? ::setenv(pool, saved.c_str(), 1) : ::unsetenv(pool)) == 0);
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
    // Alternate the primary-only and combined groups, including a tail
    // that the calling thread must finish after the aligned spans.
    fx.run_16_threads([&](uint32_t r, S16Fabric* fab) {
        for (size_t shard : {3584u, 32768u, 32767u, 32768u, 3585u}) {
            std::vector<bf16_t> in(16u * shard, bf16_t::from_float(float(r))), out(shard);
            if (!fab->rs16_bf16(shard, in.data(), out.data(), in.size()) ||
                !std::all_of(out.begin(), out.end(), [](bf16_t v) { return v.to_float() == 120.f; })) return false;
        }
        return true;
    });
}

/* ============================================================================
 * 4. `ar16_f32` & `ar16_bf16`: 0-ULP Bit-Identical Across 2-Hop, 3-Hop & 7-Phase XOR
 * ============================================================================ */

void test_registered_ar16_pair_and_startup_limit() {
    using namespace s16;
    constexpr const char* name = "S16_AR16_TWOHOP_MAX_BYTES";
    const char* old = std::getenv(name);
    const std::string original = old ? old : "";
    const bool had_env = old != nullptr;
    S16_CHECK(::unsetenv(name) == 0);
    {
        Cluster16Fixture fx(65536u, 5u, 65536u, false, true);
        for (size_t n : {3584u, 3585u, 7168u}) {
            reset_simulated_hub_traffic(*fx.hub);
            fx.run_16_threads([&](uint32_t r, S16Fabric* fab) {
                auto* base = static_cast<uint8_t*>(fx.slabs[r]->ptr);
                auto* tx = reinterpret_cast<bf16_t*>(base + fx.layout.reduce_tx_offset);
                auto* rx = reinterpret_cast<bf16_t*>(base + fx.layout.reduce_rx_offset);
                std::fill_n(tx, n, bf16_t::from_float(float(r)));
                return fab->ar16_two_hop_max_bytes() == 7168u && fab->ar16_bf16(n, tx, rx, n) &&
                       std::all_of(rx, rx + n, [](bf16_t v) { return v.to_float() == 120.f; });
            });
            const auto traffic = query_simulated_hub_traffic(*fx.hub);
            const auto expected = n == 3584u ? 16u * sizeof(bf16_t) : 2u * sizeof(float);
            S16_CHECK(traffic.cross_island_tx_bytes == expected * n);
        }
    }
    S16_CHECK(::setenv(name, "0", 1) == 0);
    {
        Cluster16Fixture fx(65536u, 5u, 65536u, false, true);
        constexpr size_t n = 1792u; // 448-byte shards for RS8 and AG8
        fx.run_16_threads([&](uint32_t r, S16Fabric* fab) {
            auto* base = static_cast<uint8_t*>(fx.slabs[r]->ptr);
            auto* tx = reinterpret_cast<bf16_t*>(base + fx.layout.reduce_tx_offset);
            auto* rx = reinterpret_cast<bf16_t*>(base + fx.layout.reduce_rx_offset);
            std::fill_n(tx, n, bf16_t::from_float(float(r)));
            return fab->ar16_two_hop_max_bytes() == 0u && fab->ar16_bf16(1u, tx, rx, n) &&
                std::all_of(rx, rx + n, [](bf16_t v) { return v.to_float() == 120.f; });
        });
        const auto traffic = query_simulated_hub_traffic(*fx.hub);
        S16_CHECK(traffic.cross_island_tx_bytes == 2u * sizeof(float) * n);
        // Only the 448-byte switch shards fit. The direct shard is 896 bytes.
        S16_CHECK(traffic.inline_blueflame_posts == 16u * 14u);
    }
    S16_CHECK(::setenv(name, "28672", 1) == 0);
    for (const bool single : {false, true}) {
        Cluster16Fixture fx(65536u, 5u, 65536u, single, true);
        // The exact cutoff includes a dual-rail direct write. Also exercise
        // tiny payloads, odd tails and in-place reuse across multiple wraps.
        constexpr size_t sizes[] = {7u, 4095u, 4096u, 4097u, 7169u, 14336u, 7168u, 14335u, 14336u, 8193u};
        fx.run_16_threads([&](uint32_t r, S16Fabric* fab) {
            if (fab->ar16_two_hop_max_bytes() != 28672u) return false;
            auto* base = static_cast<uint8_t*>(fx.slabs[r]->ptr);
            auto* tx = reinterpret_cast<bf16_t*>(base + fx.layout.reduce_tx_offset);
            auto* rx = reinterpret_cast<bf16_t*>(base + fx.layout.reduce_rx_offset);
            auto* staging = base + fx.layout.tx_base_offset;
            const size_t staged = kGpuDirectRingSlots * fx.layout.tx_per_slot_bytes;
            std::memset(staging, 0xa5, staged);
            for (size_t pass = 0u; pass < std::size(sizes); ++pass) {
                const size_t n = sizes[pass];
                const float bias = static_cast<float>(pass * 2u);
                for (size_t i = 0u; i < n; ++i) {
                    tx[i] = bf16_t::from_float(static_cast<float>(r + (i % 3u)) + bias);
                }
                bf16_t* out = (pass & 1u) ? tx : rx;
                if (!fab->ar16_bf16(pass + 1u, tx, out, n)) return false;
                if (out != tx) std::fill_n(tx, n, bf16_t::from_bits(0xdead));
                for (size_t i = 0u; i < n; ++i) {
                    const float sum = 120.0f + 16.0f * (bias + static_cast<float>(i % 3u));
                    if (out[i].bits != bf16_t::from_float(sum).bits) return false;
                }
            }
            const bool untouched = std::all_of(staging, staging + staged, [](uint8_t v) { return v == 0xa5; });
            return untouched == !single;
        });
        const auto traffic = query_simulated_hub_traffic(*fx.hub);
        size_t total = 0;
        for (auto n : sizes) total += 16u * n * sizeof(bf16_t);
        S16_CHECK(traffic.cross_island_tx_bytes == total);
        S16_CHECK(traffic.intra_switch_tx_bytes == 14u * total);
        S16_CHECK(traffic.switch_two_sge_posts == (single ? 0u : 16u * 7u * std::size(sizes)));
        // One BF16 above the two-hop cutoff and the three-hop pool boundary.
        for (size_t above : {14337u, 28671u, 28672u, 28673u}) {
            reset_simulated_hub_traffic(*fx.hub);
            fx.run_16_threads([&](uint32_t r, S16Fabric* fab) {
                auto* base = static_cast<uint8_t*>(fx.slabs[r]->ptr);
                auto* tx = reinterpret_cast<bf16_t*>(base + fx.layout.reduce_tx_offset);
                auto* rx = reinterpret_cast<bf16_t*>(base + fx.layout.reduce_rx_offset);
                std::fill_n(tx, above, bf16_t::from_float(static_cast<float>(r)));
                return fab->ar16_bf16(above, tx, rx, above) &&
                       std::all_of(rx, rx + above, [](bf16_t v) { return v.to_float() == 120.f; });
            });
            S16_CHECK(query_simulated_hub_traffic(*fx.hub).cross_island_tx_bytes == 2u * sizeof(float) * above);
        }
    }

    const auto topo = S16ClusterTopology::default_spark16();
    const auto layout = DirectSlabLayout::compute(16u, 65536u);
    AlignedSlab slab(layout.total_slab_bytes);
    auto hub = create_simulated_k2k8_hub(16u);
    auto fab = create_simulated_k2k8_fabric(hub);
    for (const char* invalid : {"-1", "2x", "18446744073709551616"}) {
        S16_CHECK(::setenv(name, invalid, 1) == 0);
        S16_CHECK(!fab->init(topo, 0u, slab.ptr, layout));
    }
    S16_CHECK(::setenv(name, "0", 1) == 0);
    S16_CHECK(fab->init(topo, 0u, slab.ptr, layout));
    S16_CHECK(::setenv(name, "65536", 1) == 0);
    S16_CHECK(fab->ar16_two_hop_max_bytes() == 0u);  // Frozen until next init.
    fab->shutdown();
    S16_CHECK(fab->init(topo, 0u, slab.ptr, layout));
    S16_CHECK(fab->ar16_two_hop_max_bytes() == 32768u);  // Pair must fit.
    fab->shutdown();
    S16_CHECK((had_env ? ::setenv(name, original.c_str(), 1) : ::unsetenv(name)) == 0);

    for (const char* pool : {"S16_REDUCE_POOL_MIN_ELEMS", "S16_REDUCE_SUBTREE8_MIN_ELEMS",
                             "S16_REDUCE_FINAL2_MIN_ELEMS"}) {
        const char* previous = std::getenv(pool);
        const std::string saved = previous ? previous : "";
        for (const char* invalid : {"-1", "3KiB", "18446744073709551616"}) {
            S16_CHECK(::setenv(pool, invalid, 1) == 0);
            S16_CHECK(!fab->init(topo, 0u, slab.ptr, layout));
        }
        for (const char* valid : {"0", "30721"}) {
            S16_CHECK(::setenv(pool, valid, 1) == 0);
            S16_CHECK(fab->init(topo, 0u, slab.ptr, layout));
            fab->shutdown();
        }
        S16_CHECK((previous ? ::setenv(pool, saved.c_str(), 1) : ::unsetenv(pool)) == 0);
    }
    constexpr const char* helpers = "S16_REDUCE_POOL_THREADS";
    const char* prior = std::getenv(helpers);
    const std::string value = prior ? prior : "";
    for (const char* invalid : {"-1", "9", "6threads", "18446744073709551616"}) {
        S16_CHECK(::setenv(helpers, invalid, 1) == 0);
        S16_CHECK(!fab->init(topo, 0u, slab.ptr, layout));
    }
    for (const char* valid : {"0", "3", "6", "7", "8"}) {
        S16_CHECK(::setenv(helpers, valid, 1) == 0);
        S16_CHECK(fab->init(topo, 0u, slab.ptr, layout));
        fab->shutdown();
    }
    S16_CHECK((prior ? ::setenv(helpers, value.c_str(), 1) : ::unsetenv(helpers)) == 0);
}

// Exercise the actual eight-lane loops and scalar tails in both wire schedules.
// Use one NaN per lane to avoid implementation-defined choices between payloads.
void test_canonical_bf16_edge_bits() {
    using namespace s16;
    constexpr size_t n = 14343u; // 1792 per island shard plus a ragged tail
    std::array<std::vector<bf16_t>, 16> inputs;
    for (auto& rank : inputs) rank.resize(n);
    std::vector<bf16_t> expected(n);
    constexpr uint16_t edge[] = {0u, 0x8000u, 1u, 0x8001u, 0x007fu, 0x0080u,
        0x7f7fu, 0xff7fu, 0x7f80u, 0xff80u, 0x7f81u, 0xffd5u, 0x3f80u, 0x3f81u};
    uint32_t rng = 0x42ab731du;
    for (size_t i = 0; i < n; ++i) {
        float values[16]{};
        const size_t j = i % 64u;
        for (uint32_t rank = 0; rank < 16u; ++rank) {
            rng = rng * 1664525u + 1013904223u;
            uint16_t bits = rng >> 16u;
            if ((bits & 0x7f80u) == 0x7f80u) bits ^= 0x0080u;
            if (j < std::size(edge)) {
                bits = rank == 0u || j == 1u ? edge[j] : 0u;
                if (rank == 2u && j >= 12u) bits = 0x3b80u; // 2^-8, both tie directions
            }
            inputs[rank][i] = bf16_t::from_bits(bits);
            values[rank] = inputs[rank][i].to_float();
        }
        expected[i] = bf16_t::from_float(island_tree_reference(values));
    }
    S16_CHECK(expected[12].bits == 0x3f80u && expected[13].bits == 0x3f82u);
    constexpr const char* name = "S16_AR16_TWOHOP_MAX_BYTES";
    const char* old = std::getenv(name);
    const std::string saved = old ? old : "";
    for (const char* limit : {"131072", "0"}) {
        S16_CHECK(::setenv(name, limit, 1) == 0);
        Cluster16Fixture fx(262144u, 3u, 0u, false, true);
        fx.run_16_threads([&](uint32_t r, S16Fabric* fab) {
            std::vector<bf16_t> out(n);
            return fab->ar16_bf16(1u, inputs[r].data(), out.data(), n) && out == expected;
        });
    }
    S16_CHECK((old ? ::setenv(name, saved.c_str(), 1) : ::unsetenv(name)) == 0);
}

void test_island_canonical_two_and_three_hop() {
    using namespace s16;
    // Ascending rank order would retain the unit at rank 10. The new
    // tree absorbs it into rank 0's island before the root cancellation.
    float probe[16]{};
    probe[0] = 0x1p30f;
    probe[2] = -probe[0];
    probe[10] = 1.f;
    S16_CHECK(canonical_tree_sum_f32_16(probe) == 0.f);
    S16_CHECK(canonical_tree_sum_f32_n(probe, 16u) == 0.f);

    constexpr const char* name = "S16_AR16_TWOHOP_MAX_BYTES";
    const char* old = std::getenv(name);
    const std::string saved = old ? old : "";
    const bool had_env = old != nullptr;
    for (bool two_hop : {false, true}) {
        S16_CHECK(::setenv(name, two_hop ? "131072" : "0", 1) == 0);
        Cluster16Fixture fx(262144u, 3u, 0u, false, true);
        for (size_t n : {7u, 3584u, 7169u, 32768u}) {
            std::vector<float> ref(n);
            std::vector<bf16_t> bf_ref(n), mixed_ref(n);
            for (size_t i = 0; i < n; ++i) {
                float vals[16], bf_vals[16];
                for (uint32_t r = 0; r < 16u; ++r) {
                    vals[r] = i == 0u ? probe[r] : adversarial_val(r, i);
                    bf_vals[r] = bf16_t::from_float(vals[r]).to_float();
                }
                ref[i] = island_tree_reference(vals);
                bf_ref[i] = bf16_t::from_float(island_tree_reference(bf_vals));
                mixed_ref[i] = bf16_t::from_float(ref[i]);
                S16_CHECK(std::bit_cast<uint32_t>(ref[i]) ==
                          std::bit_cast<uint32_t>(canonical_tree_sum_f32_16(vals)));
            }
            reset_simulated_hub_traffic(*fx.hub);
            fx.run_16_threads([&](uint32_t r, S16Fabric* fab) {
                std::vector<float> in(n), out(n);
                std::vector<bf16_t> bf(n), mixed(n);
                for (size_t i = 0; i < n; ++i) {
                    in[i] = i == 0u ? probe[r] : adversarial_val(r, i);
                    bf[i] = bf16_t::from_float(in[i]);
                }
                return fab->ar16_f32(1u, in.data(), out.data(), n) &&
                       fab->ar16_f32_to_bf16(2u, in.data(), mixed.data(), n) &&
                       fab->ar16_bf16(3u, bf.data(), bf.data(), n) &&
                       !std::memcmp(out.data(), ref.data(), n * sizeof(float)) &&
                       !std::memcmp(mixed.data(), mixed_ref.data(), n * sizeof(bf16_t)) &&
                       !std::memcmp(bf.data(), bf_ref.data(), n * sizeof(bf16_t));
            });
            const auto traffic = query_simulated_hub_traffic(*fx.hub);
            const size_t bytes = two_hop ? 16u * n * (2u * sizeof(float) + sizeof(bf16_t))
                                         : 3u * 2u * n * sizeof(float);
            S16_CHECK(traffic.cross_island_tx_bytes == bytes);
        }
    }
    S16_CHECK((had_env ? ::setenv(name, saved.c_str(), 1) : ::unsetenv(name)) == 0);
}

void test_ar16_f32_and_bf16_all_regimes_zero_ulp() {
    using namespace s16;
    /* Use 1 MiB/peer slab so even >4 MiB tensors test both single-pass XOR and multi-pass chunking! */
    Cluster16Fixture fx(1048576u, 0u, 3u << 20);

    /* Test sizes spanning:
     *   - 3,584 elems  (14 KiB F32 / 7 KiB BF16)   -> 3-hop F32 / 2-hop BF16
     *   - 7,171 elems  (prime! >28 KiB F32)        -> uneven 3-hop
     *   - 49,152 elems (192 KiB F32 / 96 KiB BF16) -> 3-hop (28..512 KiB)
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
        if (traffic.cross_island_tx_bytes == 3u * 2u * sizeof(float) * n) {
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
    S16_RUN_TEST(test_ep2_shuffle_forward);
    S16_RUN_TEST(test_ep1_dac_shuffle);
    S16_RUN_TEST(test_exchange_sibling_bytes);
    S16_RUN_TEST(test_pair_ag16_inline_and_bulk_xor);
    S16_RUN_TEST(test_alltoall_16_rank_major_and_traffic);
    S16_RUN_TEST(test_dsa_logical_rank_exchange);
    S16_RUN_TEST(test_sp_gather_registered_after_rs);
    S16_RUN_TEST(test_sp_routed_gathers_preserve_both_microbatches);
    S16_RUN_TEST(test_rs16_bf16_zero_ulp_canonical);
    S16_RUN_TEST(test_rs16_two_sge_and_fallback);
    S16_RUN_TEST(test_rs16_pipelined_strips_and_ring_wrap);
    S16_RUN_TEST(test_rs16_registered_shard_and_wave);
    S16_RUN_TEST(test_paired_xor_rail_completions);
    S16_RUN_TEST(test_registered_ar16_pair_and_startup_limit);
    S16_RUN_TEST(test_canonical_bf16_edge_bits);
    S16_RUN_TEST(test_island_canonical_two_and_three_hop);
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
