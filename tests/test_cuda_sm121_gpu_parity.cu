#include <algorithm>
#include <array>
#include <bit>
#include <cmath>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <fcntl.h>
#include <limits>
#include <numeric>
#include <string>
#include <unistd.h>
#include <unordered_map>
#include <vector>

#ifdef S16_DIRECT
#include "s16_direct.hpp"
#include "s16_gpu_engine.cuh"
#else
#include <cuda_runtime.h>
#endif

#include "s16_cpu_ref.hpp"
#include "moe_rounding.hpp"
#include "s16_decode_limits.hpp"
#include "s16_kernels.cuh"
#include "dsa_radix_cases.hpp"

namespace {

int g_failures = 0;

#define S16_GPU_CHECK(cond, msg)                                                    \
    do {                                                                            \
        if (!(cond)) {                                                              \
            std::fprintf(stderr, "[FAIL] %s:%d: %s\n", __FILE__, __LINE__, (msg));  \
            ++g_failures;                                                           \
        }                                                                           \
    } while (0)

#define S16_CUDA_OK(expr)                                                           \
    do {                                                                            \
        const cudaError_t _err = (expr);                                            \
        if (_err != cudaSuccess) {                                                  \
            std::fprintf(stderr, "[CUDA FAIL] %s:%d: %s -> %s\n",                   \
                         __FILE__, __LINE__, #expr, cudaGetErrorString(_err));      \
            std::exit(1);                                                           \
        }                                                                           \
    } while (0)

uint32_t splitmix32(uint64_t& state) noexcept {
    uint64_t z = (state += 0x9E3779B97F4A7C15ULL);
    z = (z ^ (z >> 30u)) * 0xBF58476D1CE4E5B9ULL;
    z = (z ^ (z >> 27u)) * 0x94D049BB133111EBULL;
    return static_cast<uint32_t>(z ^ (z >> 31u));
}

float rand_uniform(uint64_t& state, float lo = -1.5f, float hi = 1.5f) noexcept {
    const float u =
        static_cast<float>(splitmix32(state) & 0x00FFFFFFu) / static_cast<float>(0x01000000u);
    return lo + u * (hi - lo);
}

uint32_t f32_ulp_distance(float a, float b) noexcept {
    if (a == b) return 0u;
    if (std::isnan(a) || std::isnan(b)) return 0xFFFFFFFFu;
    const auto to_ord = [](float v) -> int32_t {
        const uint32_t u = std::bit_cast<uint32_t>(v);
        return (u & 0x80000000u) ? static_cast<int32_t>(0x80000000u - (u & 0x7FFFFFFFu))
                                 : static_cast<int32_t>(u);
    };
    const int64_t diff = static_cast<int64_t>(to_ord(a)) - static_cast<int64_t>(to_ord(b));
    return static_cast<uint32_t>(diff < 0 ? -diff : diff);
}

/* Self-contained single-rank CPU reference oracle identical to s16::cpu_ref::verify_speculative_tree_ref
 * (decouples GPU kernel parity test binary from src/pack/ link dependencies) */
s16::cpu_ref::TreeVerifyOutcome oracle_verify_speculative_tree_ref(
    const s16::WireTreeCmd& tree_cmd,
    const float* target_logits_f32,
    uint32_t vocab_size) noexcept
{
    s16::cpu_ref::TreeVerifyOutcome out{};
    if (!target_logits_f32 || vocab_size == 0u || !tree_cmd.validate_topology()) return out;

    auto mix64 = [](uint64_t x) noexcept -> uint64_t {
        x += 0x9E3779B97F4A7C15ULL;
        x = (x ^ (x >> 30u)) * 0xBF58476D1CE4E5B9ULL;
        x = (x ^ (x >> 27u)) * 0x94D049BB133111EBULL;
        return x ^ (x >> 31u);
    };
    auto philox_u64 = [](uint64_t seed, uint64_t pos, uint32_t id, uint32_t dom) noexcept -> double {
        uint32_t k0 = static_cast<uint32_t>(seed), k1 = static_cast<uint32_t>(seed >> 32u);
        uint32_t c0 = id, c1 = static_cast<uint32_t>(pos), c2 = static_cast<uint32_t>(pos >> 32u), c3 = dom;
        for (int r = 0; r < 10; ++r) {
            const uint64_t p0 = static_cast<uint64_t>(0xD2511F53u) * c0;
            const uint64_t p1 = static_cast<uint64_t>(0xCD9E8D57u) * c2;
            c0 = static_cast<uint32_t>(p1 >> 32u) ^ c1 ^ k0;
            c1 = static_cast<uint32_t>(p1);
            c2 = static_cast<uint32_t>(p0 >> 32u) ^ c3 ^ k1;
            c3 = static_cast<uint32_t>(p0);
            k0 += 0x9E3779B9u;
            k1 += 0xBB67AE85u;
        }
        const uint64_t b52 =
            ((static_cast<uint64_t>(c0) << 20u) ^ (c1 & 0xFFFFFu)) & ((1ULL << 52u) - 1ULL);
        return (static_cast<double>(b52) + 0.5) * (1.0 / 4503599627370496.0);
    };
    auto build_probs = [&](const float* row, std::vector<double>& probs) -> double {
        probs.assign(vocab_size, 0.0);
        const double inv_t = 1.0 / static_cast<double>(tree_cmd.temperature);
        double mx = -std::numeric_limits<double>::infinity();
        for (uint32_t v = 0u; v < vocab_size; ++v) {
            if (std::isfinite(row[v])) mx = std::max(mx, static_cast<double>(row[v]) * inv_t);
        }
        if (!std::isfinite(mx)) {
            probs[0] = 1.0;
            return 1.0;
        }
        double se = 0.0;
        for (uint32_t v = 0u; v < vocab_size; ++v) {
            if (std::isfinite(row[v])) {
                probs[v] = std::exp(static_cast<double>(row[v]) * inv_t - mx);
                se += probs[v];
            }
        }
        double ns = 0.0;
        for (uint32_t v = 0u; v < vocab_size; ++v) {
            probs[v] /= se;
            ns += probs[v];
        }
        if (tree_cmd.top_p > 0.0f && tree_cmd.top_p < 1.0f) {
            std::vector<uint32_t> ord(vocab_size);
            std::iota(ord.begin(), ord.end(), 0u);
            std::sort(ord.begin(), ord.end(), [&](uint32_t a, uint32_t b) {
                return (probs[a] != probs[b]) ? (probs[a] > probs[b]) : (a < b);
            });
            double cum = 0.0;
            uint32_t keep = 0u;
            for (; keep < vocab_size; ++keep) {
                cum += probs[ord[keep]];
                if (cum >= static_cast<double>(tree_cmd.top_p)) { ++keep; break; }
            }
            if (keep == 0u) keep = 1u;
            for (uint32_t i = keep; i < vocab_size; ++i) probs[ord[i]] = 0.0;
            double ks = 0.0;
            for (uint32_t i = 0u; i < keep; ++i) ks += probs[ord[i]];
            ns = 0.0;
            for (uint32_t i = 0u; i < keep; ++i) {
                probs[ord[i]] /= ks;
                ns += probs[ord[i]];
            }
        }
        return ns;
    };
    auto gumbel_pick = [&](const std::vector<double>& p, uint64_t s_seed, uint64_t pos, uint32_t dom) -> int32_t {
        int32_t bv = 0;
        double bs = -1.0;
        for (uint32_t v = 0u; v < vocab_size; ++v) {
            if (p[v] <= 0.0) continue;
            const double sc = p[v] / (-std::log(philox_u64(s_seed, pos, v, dom)));
            if (sc > bs) { bs = sc; bv = static_cast<int32_t>(v); }
        }
        return bv;
    };

    const uint16_t W = tree_cmd.num_nodes;
    const auto mode = static_cast<s16::SpecVerifyMode>(tree_cmd.verify_mode);
    const uint64_t s_seed = mix64(tree_cmd.philox_seed) ^ mix64(tree_cmd.philox_step ^ 0xD1B54A32D192ED03ULL);
    uint16_t cur = 0u;
    int32_t bonus = 0;
    std::vector<double> probs, resid;

    uint16_t sub_sz[s16::kMaxWireTreeNodes]{};
    if (mode == s16::SpecVerifyMode::kBlockVerify) {
        for (int i = static_cast<int>(W) - 1; i >= 0; --i) {
            sub_sz[i] = static_cast<uint16_t>(sub_sz[i] + 1u);
            const int16_t p = tree_cmd.nodes[i].parent_idx;
            if (p >= 0 && static_cast<uint16_t>(p) < W) {
                sub_sz[p] = static_cast<uint16_t>(sub_sz[p] + sub_sz[i]);
            }
        }
    }

    while (true) {
        const double tot = build_probs(target_logits_f32 + static_cast<size_t>(cur) * vocab_size, probs);
        const uint64_t pos = static_cast<uint64_t>(tree_cmd.base_pos) + tree_cmd.nodes[cur].depth;
        if (mode == s16::SpecVerifyMode::kSharedGumbel) {
            const int32_t win = gumbel_pick(probs, s_seed, pos, 0x53313647u);
            int32_t m = -1;
            for (uint16_t c = static_cast<uint16_t>(cur + 1u); c < W; ++c) {
                if (tree_cmd.nodes[c].parent_idx == static_cast<int16_t>(cur) &&
                    tree_cmd.nodes[c].token_id == win) { m = c; break; }
            }
            if (m >= 0) { cur = static_cast<uint16_t>(m); continue; }
            bonus = win;
            break;
        }
        std::vector<uint16_t> ch;
        for (uint16_t c = static_cast<uint16_t>(cur + 1u); c < W; ++c) {
            if (tree_cmd.nodes[c].parent_idx == static_cast<int16_t>(cur)) ch.push_back(c);
        }
        if (ch.empty()) {
            bonus = gumbel_pick(probs, s_seed, pos, 0x42565231u);
            break;
        }
        if (mode == s16::SpecVerifyMode::kBlockVerify && ch.size() > 1u) {
            std::sort(ch.begin(), ch.end(), [&](uint16_t a, uint16_t b) {
                return (sub_sz[a] != sub_sz[b]) ? (sub_sz[a] > sub_sz[b]) : (a < b);
            });
        }
        const uint32_t c_dom = (mode == s16::SpecVerifyMode::kBlockVerify) ? 0x424C4B55u : 0x42565531u;
        double rem = tot;
        int32_t acc = -1, last_pos = -1;
        std::vector<int32_t> tested;
        for (uint16_t c : ch) {
            const int32_t tok = tree_cmd.nodes[c].token_id;
            if (std::find(tested.begin(), tested.end(), tok) != tested.end()) continue;
            tested.push_back(tok);
            const double pc = probs[static_cast<size_t>(tok)];
            if (pc <= 0.0) continue;
            last_pos = c;
            const double alpha = std::clamp(pc / rem, 0.0, 1.0);
            if (philox_u64(s_seed, pos, c, c_dom) < alpha) { acc = c; break; }
            rem = std::max(0.0, rem - pc);
        }
        if (acc >= 0) { cur = static_cast<uint16_t>(acc); continue; }
        resid = probs;
        for (int32_t t : tested) resid[static_cast<size_t>(t)] = 0.0;
        double rem_ex = 0.0;
        for (double rv : resid) rem_ex += rv;
        if (rem_ex <= 1e-300) {
            if (last_pos >= 0) { cur = static_cast<uint16_t>(last_pos); continue; }
            bonus = gumbel_pick(probs, s_seed, pos, 0x42565231u);
            break;
        }
        for (double& rv : resid) rv /= rem_ex;
        bonus = gumbel_pick(resid, s_seed, pos, 0x42565231u);
        break;
    }

    uint16_t path[s16::kMaxWireTreeNodes]{};
    const uint32_t tau = tree_cmd.extract_root_to_leaf_path(cur, path);
    out.accepted_leaf_idx  = cur;
    out.committed_count    = tau;
    out.accepted_path_mask = 0u;
    for (uint32_t s = 0u; s < tau; ++s) {
        out.accepted_path_mask |= (1u << path[s]);
        out.committed_tokens[s] = tree_cmd.nodes[path[s]].token_id;
    }
    out.bonus_token_id = bonus;
    return out;
}

template <typename T>
struct DevBuf {
    T*     ptr   = nullptr;
    size_t count = 0u;

    explicit DevBuf(size_t n = 0u) : count(n) {
        if (n > 0u) {
            S16_CUDA_OK(cudaMalloc(reinterpret_cast<void**>(&ptr), n * sizeof(T)));
            S16_CUDA_OK(cudaMemset(ptr, 0, n * sizeof(T)));
        }
    }

    DevBuf(const std::vector<T>& host_vec) : DevBuf(host_vec.size()) {
        upload(host_vec);
    }

    ~DevBuf() {
        if (ptr != nullptr) {
            (void)cudaFree(ptr);
        }
    }

    DevBuf(const DevBuf&)            = delete;
    DevBuf& operator=(const DevBuf&) = delete;

    void upload(const std::vector<T>& h) {
        if (h.empty()) return;
        S16_CUDA_OK(cudaMemcpy(ptr, h.data(), h.size() * sizeof(T), cudaMemcpyHostToDevice));
    }

    void download(std::vector<T>& h) const {
        h.resize(count);
        if (count == 0u) return;
        S16_CUDA_OK(cudaMemcpy(h.data(), ptr, count * sizeof(T), cudaMemcpyDeviceToHost));
    }
};

/* 0. Verify GB10 Blackwell sm_121a Silicon Properties */
void test_00_gb10_sm121_device_properties() {
#ifndef S16_DIRECT
    int dev_count = 0;
    S16_CUDA_OK(cudaGetDeviceCount(&dev_count));
    S16_GPU_CHECK(dev_count >= 1, "expected at least 1 CUDA GPU");
#endif
    S16_CUDA_OK(cudaSetDevice(0));

    cudaDeviceProp prop{};
    S16_CUDA_OK(cudaGetDeviceProperties(&prop, 0));
#ifdef S16_DIRECT
    // OpenRM opens one device. The image loader checks the SMEM ceiling.
    std::printf("  [GPU] Direct device 0: %s\n", prop.name);
#else
    std::printf("  [GPU] Device 0: %s | sm_%d%d | %d SMs | OptIn SMEM=%zu B | L2=%d B\n",
                prop.name,
                prop.major,
                prop.minor,
                prop.multiProcessorCount,
                prop.sharedMemPerBlockOptin,
                prop.l2CacheSize);
    S16_GPU_CHECK(prop.sharedMemPerBlockOptin >= S16_GB10_MAX_OPTIN_SMEM_BYTES,
                  "expected >= 101,376 B opt-in SMEM per SM");
#endif

    S16_GPU_CHECK(prop.major == 12 && prop.minor == 1, "expected NVIDIA GB10 sm_121 silicon");
    S16_GPU_CHECK(static_cast<uint32_t>(prop.multiProcessorCount) == S16_GB10_NUM_SMS,
                  "expected 48 SMs on GB10");
}

/* 1. AttnResidual 9-Candidate Mix-Before-Snapshot + RMSNorm + Block-32 MXFP8 + SfAtom32x4 + PDL */
void test_01_attn_residual_9cand_rmsnorm_mxfp8_pdl() {
    uint64_t rng      = 0xA779121AULL;
    const uint32_t T  = 4u;
    const uint32_t H  = 512u; /* 16 blocks of 32 */
    const uint32_t NB = 8u;   /* Full NB=8 -> R=9 candidates when current_nvb == 8! */
    const uint32_t kb = H >> 5u;

    std::vector<s16::bf16_t> x_embed(T * H), in_ln_w(H);
    for (auto& v : x_embed) v = s16::bf16_t::from_float(rand_uniform(rng, -1.8f, 1.8f));
    for (auto& v : in_ln_w) v = s16::bf16_t::from_float(rand_uniform(rng, 0.5f, 1.5f));

    /* CPU oracle for L0 init */
    std::vector<s16::bf16_t> ref_p(T * H), ref_bank(T * NB * H, s16::bf16_t::from_bits(0u));
    std::vector<s16::bf16_t> ref_h0(T * H);
    uint32_t ref_nvb = 0u;
    s16::cpu_ref::attn_residual_init_l0_bf16(
        x_embed.data(), in_ln_w.data(),
        ref_p.data(), ref_bank.data(), ref_nvb, ref_h0.data(),
        T, H, NB, S16_K31_RMS_NORM_EPS);

    DevBuf<s16::bf16_t>     d_x(x_embed), d_in_ln(in_ln_w);
    DevBuf<s16::bf16_t>     d_p(T * H), d_bank(T * NB * H), d_h0(T * H);
    DevBuf<s16::fp8_e4m3_t> d_h0_fp8(T * H);
    DevBuf<s16::ue8m0_t>    d_h0_sf(s16::SfAtom32x4::swizzled_size_bytes(T, kb));

    /* Test BOTH enable_pdl=false and enable_pdl=true (griddepcontrol on real sm_121a!) */
    for (bool pdl : {false, true}) {
        S16_CUDA_OK(s16::kernels::launch_attn_res_init_l0(
            d_x.ptr, d_in_ln.ptr, d_p.ptr, d_bank.ptr,
            d_h0.ptr, d_h0_fp8.ptr, d_h0_sf.ptr,
            T, H, NB, S16_K31_RMS_NORM_EPS, pdl, nullptr));
        S16_CUDA_OK(cudaDeviceSynchronize());
    }

    std::vector<s16::bf16_t>     gpu_p, gpu_bank, gpu_h0;
    std::vector<s16::fp8_e4m3_t> gpu_h0_fp8;
    std::vector<s16::ue8m0_t>    gpu_h0_sf;
    d_p.download(gpu_p);
    d_bank.download(gpu_bank);
    d_h0.download(gpu_h0);
    d_h0_fp8.download(gpu_h0_fp8);
    d_h0_sf.download(gpu_h0_sf);

    S16_GPU_CHECK(gpu_p == ref_p, "L0 running_p 0-bit match");
    S16_GPU_CHECK(gpu_bank == ref_bank, "L0 bank slot-0 snapshot 0-bit match");

    float max_l0_diff = 0.0f;
    for (size_t i = 0u; i < ref_h0.size(); ++i) {
        max_l0_diff = std::max(max_l0_diff, std::fabs(gpu_h0[i].to_float() - ref_h0[i].to_float()));
    }
    S16_GPU_CHECK(max_l0_diff <= 1e-2f, "L0 RMSNorm BF16 matches s16::cpu_ref");

    /* Verify dynamic MXFP8 + SfAtom32x4 against CPU block-32 MXFP8 quant of gpu_h0 */
    std::vector<s16::fp8_e4m3_t> exp_fp8(T * H);
    std::vector<s16::ue8m0_t>    exp_sc_rm(T * kb);
    for (uint32_t t = 0u; t < T; ++t) {
        for (uint32_t b = 0u; b < kb; ++b) {
            s16::quantize_mxfp8_block32_bf16(
                gpu_h0.data() + static_cast<size_t>(t) * H + b * 32u,
                exp_fp8.data() + static_cast<size_t>(t) * H + b * 32u,
                exp_sc_rm[static_cast<size_t>(t) * kb + b]);
        }
    }
    std::vector<s16::ue8m0_t> exp_sf(gpu_h0_sf.size());
    s16::SfAtom32x4::swizzle_scales(exp_sc_rm.data(), T, kb, exp_sf.data());
    S16_GPU_CHECK(gpu_h0_fp8 == exp_fp8, "L0 redux.sync.max.u32 block-32 MXFP8 E4M3 0-bit match");
    S16_GPU_CHECK(gpu_h0_sf == exp_sf, "L0 SfAtom32x4 UE8M0 swizzle 0-bit match");

    /* Test 9-candidate mix-BEFORE-snapshot (nvb=5 with post-mix snapshot -> nvb=6, then full nvb=8 -> R=9!) */
    std::vector<s16::bf16_t> prev_y(T * H), rn_w(H), rp_w(H), ln_w(H);
    for (auto& v : prev_y)   v = s16::bf16_t::from_float(rand_uniform(rng, -0.7f, 0.7f));
    for (auto& v : rn_w)     v = s16::bf16_t::from_float(rand_uniform(rng, 0.5f, 1.5f));
    for (auto& v : rp_w)     v = s16::bf16_t::from_float(rand_uniform(rng, -0.6f, 0.6f));
    for (auto& v : ln_w)     v = s16::bf16_t::from_float(rand_uniform(rng, 0.5f, 1.5f));
    for (auto& v : ref_bank) v = s16::bf16_t::from_float(rand_uniform(rng, -1.0f, 1.0f));
    for (auto& v : ref_p)    v = s16::bf16_t::from_float(rand_uniform(rng, -1.0f, 1.0f));

    float max_agg_diff = 0.0f;
    for (uint32_t test_nvb : {5u, 7u, 8u}) {
        const bool snap_after = (test_nvb < NB);
        std::vector<s16::bf16_t> cpu_p = ref_p, cpu_bank = ref_bank;
        std::vector<s16::bf16_t> cpu_tap(T * H), cpu_norm(T * H);
        uint32_t cpu_nvb = test_nvb;
        s16::cpu_ref::attn_residual_aggregate_bf16(
            prev_y.data(), cpu_p.data(), cpu_bank.data(), cpu_nvb, snap_after,
            rn_w.data(), rp_w.data(), ln_w.data(),
            cpu_tap.data(), cpu_norm.data(),
            T, H, NB, S16_K31_RMS_NORM_EPS);

        d_p.upload(ref_p);
        d_bank.upload(ref_bank);
        DevBuf<s16::bf16_t>     d_prev(prev_y), d_rn(rn_w), d_rp(rp_w), d_ln(ln_w);
        DevBuf<s16::bf16_t>     d_tap(T * H), d_norm(T * H), d_prefix(T * H);
        DevBuf<s16::fp8_e4m3_t> d_fp8(T * H);
        DevBuf<s16::ue8m0_t>    d_sc_rm(T * kb);
        DevBuf<s16::ue8m0_t>    d_sf(s16::SfAtom32x4::swizzled_size_bytes(T, kb));

        S16_CUDA_OK(s16::kernels::launch_attn_res_fused_aggregate(
            d_prev.ptr, d_p.ptr, d_bank.ptr, test_nvb, snap_after,
            d_rn.ptr, d_rp.ptr, d_ln.ptr,
            d_tap.ptr, d_norm.ptr, d_fp8.ptr, d_sc_rm.ptr, d_sf.ptr,
            T, H, NB, S16_K31_RMS_NORM_EPS, true, nullptr, d_prefix.ptr));
        S16_CUDA_OK(cudaDeviceSynchronize());

        std::vector<s16::bf16_t> g_p, g_bank, g_tap, g_norm, g_prefix;
        std::vector<s16::fp8_e4m3_t> g_fp8;
        std::vector<s16::ue8m0_t> g_sc_rm, g_sf;
        d_p.download(g_p);
        d_bank.download(g_bank);
        d_tap.download(g_tap);
        d_prefix.download(g_prefix);
        d_norm.download(g_norm);
        d_fp8.download(g_fp8);
        d_sc_rm.download(g_sc_rm);
        d_sf.download(g_sf);

        S16_GPU_CHECK(g_p == cpu_p, "AttnResidual folded running_p 0-bit match");
        S16_GPU_CHECK(g_bank == cpu_bank, "AttnResidual post-mix bank snapshot 0-bit match");
        std::vector<s16::bf16_t> expected_prefix(T * H);
        for (size_t i = 0; i < expected_prefix.size(); ++i) {
            expected_prefix[i] = s16::bf16_t::from_float(ref_p[i].to_float() + prev_y[i].to_float());
        }
        S16_GPU_CHECK(g_prefix == expected_prefix, "DSpark captures the folded prefix before block reset");

        for (size_t i = 0u; i < cpu_norm.size(); ++i) {
            max_agg_diff = std::max(max_agg_diff, std::fabs(g_tap[i].to_float() - cpu_tap[i].to_float()));
            max_agg_diff = std::max(max_agg_diff, std::fabs(g_norm[i].to_float() - cpu_norm[i].to_float()));
        }

        for (uint32_t t = 0u; t < T; ++t) {
            for (uint32_t b = 0u; b < kb; ++b) {
                s16::quantize_mxfp8_block32_bf16(
                    g_norm.data() + static_cast<size_t>(t) * H + b * 32u,
                    exp_fp8.data() + static_cast<size_t>(t) * H + b * 32u,
                    exp_sc_rm[static_cast<size_t>(t) * kb + b]);
            }
        }
        s16::SfAtom32x4::swizzle_scales(exp_sc_rm.data(), T, kb, exp_sf.data());
        S16_GPU_CHECK(g_fp8 == exp_fp8, "AttnResidual fused MXFP8 E4M3 0-bit match");
        S16_GPU_CHECK(g_sc_rm == exp_sc_rm, "AttnResidual fused UE8M0 row-major 0-bit match");
        S16_GPU_CHECK(g_sf == exp_sf, "AttnResidual fused SfAtom32x4 0-bit match");
    }
    S16_GPU_CHECK(max_agg_diff <= 1.6e-2f, "9-candidate AttnResidual matches s16::cpu_ref");
    std::printf("  [PASS] AttnResidual (L0 + 9-cand Mix-Before-Snapshot + MXFP8 + PDL): max_bf16_diff=%.3e\n",
                max_agg_diff);
}

// The row-major production path must quantize exactly the rounded BF16
// activations used by the unquantized router, including the last block.
void test_attn_res_packed_7168() {
    constexpr uint32_t M = 17u, H = S16_K31_HIDDEN_SIZE, NB = 8u;
    uint64_t rng = 7168u;
    auto random = [&](size_t count) {
        std::vector<s16::bf16_t> v(count);
        for (auto& x : v) x = s16::bf16_t::from_float(rand_uniform(rng, -1.0f, 1.0f));
        return v;
    };
    const auto p = random(M * H), bank = random(M * NB * H), y = random(M * H);
    const auto rn = random(H), rp = random(H), lw = random(H);
    DevBuf<s16::bf16_t> prev(y), running(p), blocks(bank), norm(rn), proj(rp), ln(lw), out(M * H);
    DevBuf<s16::fp8_e4m3_t> fp8(M * H);
    DevBuf<s16::ue8m0_t> scales(M * H / 32u);
    std::vector<s16::bf16_t> ref, result;
    for (bool pack : {false, true}) {
        running.upload(p);
        blocks.upload(bank);
        S16_CUDA_OK(s16::kernels::launch_attn_res_fused_aggregate(
            prev.ptr, running.ptr, blocks.ptr, NB, false, norm.ptr, proj.ptr, ln.ptr,
            nullptr, out.ptr, pack ? fp8.ptr : nullptr, pack ? scales.ptr : nullptr,
            nullptr, M, H, NB, S16_K31_RMS_NORM_EPS, false, nullptr));
        out.download(pack ? result : ref);
    }
    S16_GPU_CHECK(ref == result, "fused activation quantization preserves BF16 router input");
    std::vector<s16::fp8_e4m3_t> expected(M * H), actual;
    std::vector<s16::ue8m0_t> expected_scales(M * H / 32u), actual_scales;
    for (uint32_t b = 0u; b < M * H / 32u; ++b) {
        s16::quantize_mxfp8_block32_bf16(ref.data() + b * 32u, expected.data() + b * 32u,
                                         expected_scales[b]);
    }
    fp8.download(actual);
    scales.download(actual_scales);
    S16_GPU_CHECK(actual == expected && actual_scales == expected_scales,
                  "fused packed H=7168 activations match CPU quantization");

    // Production vector path at pre-attention L84, including the SP packed output.
    constexpr auto model = S16ModelConfig::kimi_k31_pro();
    constexpr uint32_t slot = model.attn_res_bank_slot_for_layer(84u);
    static_assert(slot == NB - 1u && model.dspark_tap_index(83u) == 2 &&
                  model.writes_attn_res_bank_pre_attn(84u));
    auto cpu_p = p, cpu_bank = bank;
    uint32_t nvb = slot;
    s16::cpu_ref::attn_residual_aggregate_bf16(
        y.data(), cpu_p.data(), cpu_bank.data(), nvb, true, rn.data(), rp.data(), lw.data(),
        ref.data(), result.data(), M, H, NB, S16_K31_RMS_NORM_EPS);
    DevBuf<s16::bf16_t> prefix(M * H);
    running.upload(p);
    blocks.upload(bank);
    S16_CUDA_OK(s16::kernels::launch_attn_res_fused_aggregate(
        prev.ptr, running.ptr, blocks.ptr, slot, true, norm.ptr, proj.ptr, ln.ptr, nullptr,
        out.ptr, fp8.ptr, scales.ptr, nullptr, M, H, NB, S16_K31_RMS_NORM_EPS, false, nullptr, prefix.ptr));
    prefix.download(ref);
    running.download(result);
    S16_GPU_CHECK(nvb == NB && result == cpu_p, "L84 resets running prefix");
    for (size_t r = 0u; r < M; ++r)
        S16_GPU_CHECK(std::equal(ref.begin() + r * H, ref.begin() + (r + 1u) * H,
                                 cpu_bank.begin() + (r * NB + slot) * H),
                      "L83 DSpark tap matches CPU pre-reset snapshot");
}

/* 2. Native sm_121a mxf8f6f4.m16n8k32 MXFP8xMXFP4 (0-ULP Proof!) & m16n8k16 BF16 & 2D-TMA MXFP8 GEMMs */
// Use dyadic, E4M3-exact data and vary scales across both K blocks and
// rows. The uneven split checks the two-column epilogue on a boundary.
void test_dense_split() {
    struct Shape { uint32_t m, n, k; };
    for (auto [M, N, K] : {Shape{1u, 127u, 2080u}, {24u, 71u, 2080u}, {13u, 1703u, 672u},
                           {24u, 383u, 672u}, {17u, 1025u, 1056u}, {16u, 7168u, 224u}, {65u, 97u, 160u}, {137u, 299u, 160u},
                           {783u, 1013u, 160u}}) {
        const uint32_t stride = ((K / 32u) + 3u) & ~3u;
        std::vector<s16::bf16_t> a(M * K), w(N * K);
        auto fill = [K](auto& x, uint32_t p) {
            for (size_t i = 0; i < x.size(); ++i) {
                const int v = static_cast<int>(i % p) - int(p / 2u);
                const float scale = float(1u << ((i / 32u + i / K) % 4u));
                x[i] = s16::bf16_t::from_float(v * scale / 16.0f);
            }
        };
        fill(a, 11u);
        fill(w, 13u);
        const uint32_t left = 19u, right = N - left;
        DevBuf<s16::bf16_t> da(a), dw(w), db(M * left);
        DevBuf<s16::fp8_e4m3_t> qa(M * K), qw(N * K), packed(N * K);
        DevBuf<s16::ue8m0_t> sa(M * stride), sw(N * stride), packed_sc(N * stride);
        DevBuf<float> df(M * right);
        S16_CUDA_OK(s16::kernels::launch_quantize_bf16_weight_to_mxfp8_rowmajor(
            da.ptr, qa.ptr, sa.ptr, M, K));
        S16_CUDA_OK(s16::kernels::launch_quantize_bf16_weight_to_mxfp8_rowmajor(
            dw.ptr, qw.ptr, sw.ptr, N, K));
        S16_CUDA_OK(s16::kernels::launch_quantize_bf16_weight_to_mxfp8_rowmajor(
            dw.ptr, packed.ptr, packed_sc.ptr, N, K, nullptr, true));
        s16::kernels::FusedSplitOutDesc out{};
        out.num_outs = 2u;
        out.total_cols = N;
        out.dst[0] = db.ptr; out.cols[0] = left;
        out.dst[1] = df.ptr; out.cols[1] = right; out.col_offs[1] = left; out.dst_is_f32[1] = 1u;
        std::vector<float> shared(M * N);
        for (size_t i = 0; i < shared.size(); ++i)
            shared[i] = (static_cast<int>(i % 103u) - 51) * 0.000371f;
        DevBuf<float> da_f32(shared);
        for (bool add : {false, true}) {
            for (bool mx : {false, true}) {
                out.add_f32 = add ? da_f32.ptr : nullptr;
                const void* x = mx ? static_cast<const void*>(qa.ptr) : da.ptr;
                const void* y = mx ? static_cast<const void*>(qw.ptr) : dw.ptr;
                S16_CUDA_OK(s16::kernels::launch_dense_split_sm121(
                    x, mx ? sa.ptr : nullptr, y, mx ? sw.ptr : nullptr, out, M, K, nullptr));
                std::vector<s16::bf16_t> b;
                std::vector<float> f;
                db.download(b);
                df.download(f);
                if (mx) {
                    auto native = out;
                    native.prepacked = true;
                    S16_CUDA_OK(cudaMemset(db.ptr, 0xff, M * left * sizeof(s16::bf16_t)));
                    S16_CUDA_OK(cudaMemset(df.ptr, 0xff, M * right * sizeof(float)));
                    S16_CUDA_OK(s16::kernels::launch_dense_split_sm121(
                        qa.ptr, sa.ptr, packed.ptr, packed_sc.ptr, native, M, K, nullptr));
                    std::vector<s16::bf16_t> bb;
                    std::vector<float> ff;
                    db.download(bb);
                    df.download(ff);
                    S16_GPU_CHECK(bb == b && !std::memcmp(ff.data(), f.data(), f.size() * sizeof(float)),
                                  "native B preserves mixed split outputs and FP32 addends");
                }
                bool exact = true;
                for (uint32_t m = 0; m < M; ++m) {
                    for (uint32_t n = 0; n < N; ++n) {
                        float sum = 0.0f;
                        for (uint32_t k = 0; k < K; ++k)
                            sum += a[m * K + k].to_float() * w[n * K + k].to_float();
                        if (add) sum += shared[m * N + n];
                        if (n < left) exact &= b[m * left + n] == s16::bf16_t::from_float(sum);
                        else exact &= f[m * right + n - left] == sum;
                    }
                }
                S16_GPU_CHECK(exact, "split BF16 / MXFP8 GEMM must match dyadic CPU product");
            }
        }
    }
}

// Run the actual projection with padded MX scale rows. Check every rank's
// contiguous RS input against its own slice of the unsplit wire, including
// the zero rows on the last rank of a ragged batch.
void test_prefill_projection_strips() {
    constexpr uint32_t H = 7168u, ranks = 16u;
    uint64_t rng = 0x121a7168u;
    const auto random = [&](size_t n) {
        std::vector<s16::bf16_t> x(n);
        for (auto& v : x) v = s16::bf16_t::from_float(rand_uniform(rng, -0.1f, 0.1f));
        return x;
    };
    for (auto [rows, k] : {std::pair{513u, 768u}, {1025u, 224u}, {1024u, 1536u}}) {
        const uint32_t local = (rows + ranks - 1u) / ranks, wire = ranks * local;
        const uint32_t stride = ((k / 32u) + 3u) & ~3u;
        DevBuf<s16::bf16_t> a(random(rows * k)), w(random(H * k)), result(wire * H);
        DevBuf<s16::fp8_e4m3_t> qa(rows * k), qw(H * k);
        DevBuf<s16::ue8m0_t> sa(rows * stride), sw(H * stride);
        S16_CUDA_OK(s16::kernels::launch_quantize_bf16_weight_to_mxfp8_rowmajor(
            a.ptr, qa.ptr, sa.ptr, rows, k));
        S16_CUDA_OK(s16::kernels::launch_quantize_bf16_weight_to_mxfp8_rowmajor(
            w.ptr, qw.ptr, sw.ptr, H, k));
        std::vector<float> shared(k == 224u ? rows * H : 0u);
        for (float& v : shared) v = rand_uniform(rng, -0.5f, 0.5f);
        DevBuf<float> add(shared);
        std::vector<s16::bf16_t> ref, got;
        const uint32_t cut = s16::prefill_split_rows(rows, s16::PrefillMode::Hybrid, true, false, false, 1u);
        for (uint32_t run = 0u; run < (cut ? 6u : 3u); ++run) {
            const uint32_t slices = 1u << (run % 3u);
            const uint32_t split = run < 3u ? 0u : cut;
            const uint32_t width = H / slices;
            S16_CUDA_OK(cudaMemset(result.ptr, 0xff, result.count * sizeof(s16::bf16_t)));
            for (uint32_t s = 0; s < slices; ++s) {
                const size_t first = s * width;
                auto* dst = result.ptr + first * wire;
                s16::kernels::FusedSplitOutDesc out{};
                out.num_outs = 1u;
                out.total_cols = out.cols[0] = width;
                out.dst[0] = dst;
                out.add_f32 = add.ptr ? add.ptr + first : nullptr;
                out.add_stride = slices == 1u ? 0u : H;
                out.sp_split_rows = split;
                S16_CUDA_OK(s16::kernels::launch_dense_split_sm121(qa.ptr, sa.ptr,
                    qw.ptr + first * k, sw.ptr + first * stride, out, rows, k, nullptr, false, H));
                if (wire > rows)
                    S16_CUDA_OK(cudaMemsetAsync(dst + rows * width, 0,
                        (wire - rows) * width * sizeof(s16::bf16_t), nullptr));
            }
            result.download(got);
            if (!run) {
                ref.swap(got);
                continue;
            }
            bool exact = true;
            for (uint32_t rank = 0; rank < ranks; ++rank)
                for (uint32_t s = 0; s < slices; ++s)
                    for (uint32_t row = 0; row < local; ++row) {
                        const size_t src = ((s * ranks + rank) * local + row) * width;
                        // The strip must land on the rank that owns the
                        // attention residual, including the padding after B.
                        const uint32_t a = split / ranks;
                        const uint32_t prompt_row = row < a ? rank * a + row :
                            split + rank * (local - a) + row - a;
                        const size_t dst = prompt_row * H + s * width;
                        exact &= std::memcmp(got.data() + src, ref.data() + dst,
                                             width * sizeof(s16::bf16_t)) == 0;
                    }
            S16_GPU_CHECK(exact, "SP16 MX projection strips preserve BF16 wire bytes and row order");
        }
    }
}

// Compare each shape to its own original schedule. Decode and prefill
// deliberately have different K reduction trees for long projections.
void test_prepacked_dense() {
    using namespace s16;
    using namespace s16::kernels;
    constexpr uint32_t rows = 128u;
    uint64_t seed = 0x8b121au;
    for (auto [n, k] : {std::pair{224u, 7168u}, {768u, 7168u}, {1152u, 1536u},
                        {1504u, 7168u}, {1536u, 7168u}, {3206u, 7168u},
                        {7168u, 224u}, {7168u, 1536u}, {10240u, 7168u}, {9u, 96u}}) {
        const uint32_t stride = (k / 32u + 3u) & ~3u;
        const auto input = [&](uint32_t count) {
            std::vector<bf16_t> v(size_t(count) * k);
            for (size_t i = 0; i < v.size(); ++i)
                v[i] = bf16_t::from_float(std::ldexp(rand_uniform(seed), int((i / 32u) % 13u) - 9));
            return v;
        };
        DevBuf<bf16_t> a(input(rows)), w(input(n));
        DevBuf<fp8_e4m3_t> qa(rows * k), plain(n * k), packed(n * k);
        DevBuf<ue8m0_t> sa(rows * stride), sw(n * stride), sp(n * stride);
        DevBuf<float> output(rows * n);
        S16_CUDA_OK(launch_quantize_bf16_weight_to_mxfp8_rowmajor(a.ptr, qa.ptr, sa.ptr, rows, k));
        S16_CUDA_OK(launch_quantize_bf16_weight_to_mxfp8_rowmajor(w.ptr, plain.ptr, sw.ptr, n, k));
        S16_CUDA_OK(launch_quantize_bf16_weight_to_mxfp8_rowmajor(w.ptr, packed.ptr, sp.ptr, n, k, nullptr, true));
        std::vector<ue8m0_t> scales, original;
        sp.download(scales);
        sw.download(original);
        S16_GPU_CHECK(!std::memcmp(scales.data(), original.data(), scales.size()), "B scales unchanged");
        // Rows=32 keeps the original CTA shape. Compare every common row
        // against that plain-B reference across the narrower decode tiles.
        std::vector<float> decode32;
        for (uint32_t m : {32u, 1u, 4u, 8u, 16u, 17u, 24u, 64u, 128u}) {
            const auto project = [&](bool native, bool wavebal) {
                const auto* b = native ? packed.ptr : plain.ptr;
                const auto* sb = native ? sp.ptr : sw.ptr;
                std::vector<float> values(m * n);
                const size_t bytes = values.size() * sizeof(float);
                S16_CUDA_OK(cudaMemset(output.ptr, native ? 0xff : 0, bytes));
                if (wavebal) {
                    S16_CUDA_OK(launch_gemm_dense_mxfp8_sm121_f32(
                        a.ptr, b, sb, output.ptr, m, n, k, nullptr, native));
                } else {
                    FusedSplitOutDesc out{};
                    out.num_outs = 1u;
                    out.total_cols = out.cols[0] = n;
                    out.dst[0] = output.ptr;
                    out.dst_is_f32[0] = 1u;
                    out.prepacked = native;
                    S16_CUDA_OK(launch_dense_split_sm121(qa.ptr, sa.ptr, b, sb, out, m, k, nullptr));
                }
                S16_CUDA_OK(cudaMemcpy(values.data(), output.ptr, bytes, cudaMemcpyDeviceToHost));
                return values;
            };
            for (bool wavebal : {false, true}) {
                const auto ref = project(false, wavebal), got = project(true, wavebal);
                S16_GPU_CHECK(!std::memcmp(ref.data(), got.data(), ref.size() * sizeof(float)),
                              "native B must preserve every decode, draft and prefill FP32 bit");
                if (!wavebal && m <= 32u) {
                    if (m == 32u) decode32 = ref;
                    S16_GPU_CHECK(!std::memcmp(decode32.data(), got.data(), got.size() * sizeof(float)),
                                  "narrow prepacked decode preserves the full-width reduction tree");
                }
            }
            if (n == 1536u) {
                const auto ref = project(false, false);
                for (uint32_t rank = 0; rank < 16u; ++rank) {
                    constexpr uint32_t width = 96u;
                    const uint32_t first = rank * width;
                    FusedSplitOutDesc out{};
                    out.num_outs = 1u;
                    out.total_cols = out.cols[0] = width;
                    out.dst[0] = output.ptr;
                    out.dst_is_f32[0] = 1u;
                    out.prepacked = true;
                    S16_CUDA_OK(launch_dense_split_sm121(qa.ptr, sa.ptr, packed.ptr + first * k,
                        sp.ptr + first * stride, out, m, k, nullptr, false, n));
                    std::vector<float> shard(m * width);
                    S16_CUDA_OK(cudaMemcpy(shard.data(), output.ptr, shard.size() * sizeof(float), cudaMemcpyDeviceToHost));
                    for (uint32_t r = 0; r < m; ++r)
                        S16_GPU_CHECK(!std::memcmp(ref.data() + r * n + first, shard.data() + r * width,
                                                  width * sizeof(float)), "Q-A shard preserves full projection tree");
                }
            }
        }
    }
}

// Check the same first row through different m16 fragments and split-K
// paths using nonuniform exponents, where a changed sum order is visible.
void test_dense_verify_widths() {
    uint64_t rng = 0x121a030f;
    constexpr uint32_t rows = 65u;
    for (auto [n, k] : {std::pair{224u, 7168u}, {768u, 1536u}, {1536u, 7168u},
                         {1504u, 7168u}, {1408u, 1536u}, {3462u, 7168u}, {7168u, 224u}}) {
        auto inputs = [&](size_t size) {
            std::vector<s16::bf16_t> v(size);
            for (size_t i = 0; i < size; ++i) {
                const float scale = float(1u << ((i / 32u) % 11u)) * (1.f / 1024.f);
                v[i] = s16::bf16_t::from_float(rand_uniform(rng, -scale, scale));
            }
            return v;
        };
        auto acts = inputs(rows * k);
        for (uint32_t row : {16u, 32u, 64u})
            std::copy_n(acts.begin(), k, acts.begin() + row * k);
        DevBuf<s16::bf16_t> a(acts), w(inputs(n * k)), rounded(rows * n);
        DevBuf<s16::fp8_e4m3_t> qa(rows * k), qw(n * k);
        const uint32_t stride = ((k / 32u) + 3u) & ~3u;
        DevBuf<s16::ue8m0_t> sa(rows * stride), sw(n * stride);
        DevBuf<float> output(rows * n), residual(rows * n);
        S16_CUDA_OK(s16::kernels::launch_quantize_bf16_weight_to_mxfp8_rowmajor(
            a.ptr, qa.ptr, sa.ptr, rows, k));
        S16_CUDA_OK(s16::kernels::launch_quantize_bf16_weight_to_mxfp8_rowmajor(
            w.ptr, qw.ptr, sw.ptr, n, k));
        std::vector<float> shared(rows * n);
        for (auto& x : shared) x = rand_uniform(rng, -0.25f, 0.25f);
        residual.upload(shared);
        for (bool mx : {false, true}) {
            std::vector<float> ref;
            for (uint32_t m : {1u, 4u, 8u, 12u, 16u, 17u, 24u, 32u, 33u, 65u}) {
                s16::kernels::FusedSplitOutDesc out{};
                out.num_outs = 1u;
                out.total_cols = out.cols[0] = n;
                out.dst[0] = output.ptr;
                out.dst_is_f32[0] = 1u;
                const auto run = [&]() {
                    return s16::kernels::launch_dense_split_sm121(
                        mx ? static_cast<const void*>(qa.ptr) : a.ptr, mx ? sa.ptr : nullptr,
                        mx ? static_cast<const void*>(qw.ptr) : w.ptr, mx ? sw.ptr : nullptr,
                        out, m, k, nullptr, true);
                };
                S16_CUDA_OK(run());
                std::vector<float> values(n);
                S16_CUDA_OK(cudaMemcpy(values.data(), output.ptr, n * sizeof(float), cudaMemcpyDeviceToHost));
                if (m == 1u) ref = values;
                S16_GPU_CHECK(std::memcmp(values.data(), ref.data(), n * sizeof(float)) == 0,
                              "first dense row must be invariant across tree widths");
                if (m == 17u || m == 33u || m == 65u) {
                    S16_CUDA_OK(cudaMemcpy(values.data(), output.ptr + (m - 1u) * n,
                                           n * sizeof(float), cudaMemcpyDeviceToHost));
                    S16_GPU_CHECK(std::memcmp(values.data(), ref.data(), n * sizeof(float)) == 0,
                                  "the last decode tile must retain the W=1 reduction order");
                }
                // Compare the actual owner's [index,gate,KV-A] schedule
                // with a scoring peer's [index] slice. Check short Q-B
                // against the long fused Q-B and WQ-B projection as well.
                if (mx && (n == 1504u || n == 1408u)) {
                    const auto plan = s16::kernels::mla_front_plan(928u, 1504u, k);
                    auto slice = out;
                    slice.total_cols = slice.cols[0] = n == 1504u ? 160u : 1152u;
                    S16_CUDA_OK(s16::kernels::launch_dense_split_sm121(
                        qa.ptr, sa.ptr, qw.ptr, sw.ptr, slice, m, k, nullptr, true,
                        n == 1504u ? plan.index_cols : 1152u));
                    const size_t bytes = slice.total_cols * sizeof(float);
                    S16_CUDA_OK(cudaMemcpy(values.data(), output.ptr, bytes, cudaMemcpyDeviceToHost));
                    S16_GPU_CHECK(std::memcmp(values.data(), ref.data(), bytes) == 0,
                                  "DSA replica and short Q-B projections match the fused owner bitwise");
                }
                out.dst[0] = rounded.ptr;
                out.dst_is_f32[0] = 0u;
                out.add_f32 = residual.ptr;
                S16_CUDA_OK(run());
                std::vector<s16::bf16_t> got(n);
                S16_CUDA_OK(cudaMemcpy(got.data(), rounded.ptr, n * sizeof(s16::bf16_t), cudaMemcpyDeviceToHost));
                for (uint32_t i = 0u; i < n; ++i)
                    S16_GPU_CHECK(got[i] == s16::bf16_t::from_float(ref[i] + shared[i]),
                                  "routed and shared contributions must sum before BF16 rounding");
            }
        }
    }
}

void test_02_sm121_mxf8f4_m16n8k32_and_bf16_m16n8k16_gemms() {
    uint64_t rng = 0x121A316832ULL;

    /* 2A-1: Exact dyadic inputs (powers/half-integers) -> 0-ULP (0.000000e+00) hardware identity proof! */
    {
        const uint32_t M = 32u, N = 32u, K = 128u; /* 4 K-blocks -> exercises BYTE_ID = 0, 1, 2, 3! */
        const uint32_t kb = K >> 5u;
        std::vector<s16::bf16_t> act(M * K);
        std::vector<s16::mxfp4_e2m1x2_t> wt_pk(N * (K >> 1u));
        std::vector<s16::ue8m0_t> wt_sc_rm(N * kb);

        constexpr float kExactVals[8] = {-2.0f, -1.5f, -1.0f, -0.5f, 0.5f, 1.0f, 1.5f, 2.0f};
        for (auto& v : act) {
            v = s16::bf16_t::from_float(kExactVals[splitmix32(rng) & 7u]);
        }
        for (uint32_t n = 0u; n < N; ++n) {
            for (uint32_t b = 0u; b < kb; ++b) {
                float w32[32];
                const float scale_pow2 = static_cast<float>(1u << ((n + b) & 3u)) * 0.25f;
                for (int j = 0; j < 32; ++j) {
                    w32[j] = kExactVals[splitmix32(rng) & 7u] * scale_pow2;
                }
                s16::quantize_mxfp4_block32(
                    w32,
                    wt_pk.data() + static_cast<size_t>(n) * (K >> 1u) + b * 16u,
                    wt_sc_rm[static_cast<size_t>(n) * kb + b]);
            }
        }
        std::vector<s16::ue8m0_t> wt_sf(s16::SfAtom32x4::swizzled_size_bytes(N, kb));
        s16::SfAtom32x4::swizzle_scales(wt_sc_rm.data(), N, kb, wt_sf.data());

        std::vector<float> ref_f32(M * N, 0.0f);
        s16::cpu_ref::gemm_mxfp8_mxfp4_f32(
            act.data(), wt_pk.data(), wt_sc_rm.data(), ref_f32.data(), M, N, K);

        DevBuf<s16::bf16_t>         d_act(act);
        DevBuf<s16::mxfp4_e2m1x2_t> d_wt(wt_pk);
        DevBuf<s16::ue8m0_t>        d_sf(wt_sf);
        DevBuf<float>               d_out(M * N);

        S16_CUDA_OK(s16::kernels::launch_gemm_mxfp8_mxfp4_sm121_f32(
            d_act.ptr, d_wt.ptr, d_sf.ptr, nullptr, nullptr, nullptr,
            d_out.ptr, M, N, K, nullptr));
        S16_CUDA_OK(cudaDeviceSynchronize());

        std::vector<float> gpu_f32;
        d_out.download(gpu_f32);
        uint32_t max_ulp = 0u;
        float max_diff   = 0.0f;
        for (size_t i = 0u; i < ref_f32.size(); ++i) {
            max_ulp  = std::max(max_ulp, f32_ulp_distance(gpu_f32[i], ref_f32[i]));
            max_diff = std::max(max_diff, std::fabs(gpu_f32[i] - ref_f32[i]));
        }
        S16_GPU_CHECK(max_ulp == 0u && max_diff == 0.0f,
                      "dyadic mxf8f6f4.m16n8k32 hardware PTX must be 0-ULP identical to s16::cpu_ref");
        std::printf("  [PASS] mxf8f6f4.m16n8k32 Dyadic Silicon Identity: max_ulp=%u, max_abs_diff=%.3e\n",
                    max_ulp, max_diff);
    }

    /* 2A-2: Full-range arbitrary non-multiple boundary (M=37, N=53, K=3584 = 112 blocks!) with
     * BOTH SfAtom32x4 AND Hybrid 1b/2b/raw + InlineW2ScaleDesc vs s16::cpu_ref::gemm_mxfp8_mxfp4_f32! */
    for (uint32_t K : {384u, 3584u}) {
        const uint32_t M = 37u, N = 53u;
        const uint32_t kb = K >> 5u;
        std::vector<s16::bf16_t> act(static_cast<size_t>(M) * K);
        for (auto& x : act) x = s16::bf16_t::from_float(rand_uniform(rng, -2.5f, 2.5f));

        std::vector<s16::mxfp4_e2m1x2_t> wt_pk(static_cast<size_t>(N) * (K >> 1u));
        std::vector<s16::ue8m0_t> wt_sc_rm(static_cast<size_t>(N) * kb);
        std::vector<uint8_t> hybrid_blob;
        std::vector<uint32_t> hybrid_offs(N);
        std::vector<s16::InlineW2ScaleDesc> inline_descs(N);

        for (uint32_t n = 0u; n < N; ++n) {
            const float row_mag = (n % 3u == 0u) ? 0.8f : (n % 3u == 1u) ? 2.5f : 9.0f;
            for (uint32_t b = 0u; b < kb; ++b) {
                float w32[32];
                const float b_mult = (n % 3u == 0u)
                                         ? ((b & 1u) ? 1.0f : 1.7f)
                                         : ((n % 3u == 1u) ? static_cast<float>(1u << (b % 3u))
                                                           : static_cast<float>(1u << (b % 5u)));
                for (int j = 0; j < 32; ++j) {
                    w32[j] = rand_uniform(rng, -row_mag, row_mag) * b_mult;
                }
                s16::quantize_mxfp4_block32(
                    w32,
                    wt_pk.data() + static_cast<size_t>(n) * (K >> 1u) + b * 16u,
                    wt_sc_rm[static_cast<size_t>(n) * kb + b]);
            }
            hybrid_offs[n] = static_cast<uint32_t>(hybrid_blob.size());
            const s16::ue8m0_t* rsc = wt_sc_rm.data() + static_cast<size_t>(n) * kb;
            s16::encode_ue8m0_row_hybrid(rsc, kb, hybrid_blob);
            (void)s16::InlineW2ScaleDesc::try_pack(rsc, kb, inline_descs[n]);
        }

        std::vector<s16::ue8m0_t> wt_sf(s16::SfAtom32x4::swizzled_size_bytes(N, kb));
        s16::SfAtom32x4::swizzle_scales(wt_sc_rm.data(), N, kb, wt_sf.data());

        std::vector<float> cpu_ref_out(static_cast<size_t>(M) * N, 0.0f);
        s16::cpu_ref::gemm_mxfp8_mxfp4_f32(
            act.data(), wt_pk.data(), wt_sc_rm.data(), cpu_ref_out.data(), M, N, K);

        DevBuf<s16::bf16_t>            d_act(act);
        DevBuf<s16::mxfp4_e2m1x2_t>    d_wt(wt_pk);
        DevBuf<s16::ue8m0_t>           d_sf(wt_sf);
        DevBuf<uint8_t>                d_hyb(hybrid_blob);
        DevBuf<uint32_t>               d_offs(hybrid_offs);
        DevBuf<s16::InlineW2ScaleDesc> d_inl(inline_descs);
        DevBuf<float>                  d_out_sf(static_cast<size_t>(M) * N);
        DevBuf<float>                  d_out_hyb(static_cast<size_t>(M) * N);

        S16_CUDA_OK(s16::kernels::launch_gemm_mxfp8_mxfp4_sm121_f32(
            d_act.ptr, d_wt.ptr, d_sf.ptr, nullptr, nullptr, nullptr,
            d_out_sf.ptr, M, N, K, nullptr));
        S16_CUDA_OK(s16::kernels::launch_gemm_mxfp8_mxfp4_sm121_f32(
            d_act.ptr, d_wt.ptr, nullptr, d_hyb.ptr, d_offs.ptr, d_inl.ptr,
            d_out_hyb.ptr, M, N, K, nullptr));
        S16_CUDA_OK(cudaDeviceSynchronize());

        std::vector<float> g_sf, g_hyb;
        d_out_sf.download(g_sf);
        d_out_hyb.download(g_hyb);

        std::vector<float> emu_sf_out(static_cast<size_t>(M) * N, 0.0f);
        s16::kernels::emulate_tiled_gemm_mxfp8_mxfp4_sfatom(
            act.data(), wt_pk.data(), wt_sf.data(), emu_sf_out.data(), M, N, K);

        /* SfAtom32x4 vs Hybrid/InlineW2ScaleDesc on real silicon MUST be 0-ULP identical! */
        S16_GPU_CHECK(g_sf == g_hyb,
                      "sm_121a SfAtom32x4 vs Hybrid/InlineW2ScaleDesc must produce 0-ULP identical FP32 outputs");

        float max_abs     = 0.0f;
        float max_abs_emu = 0.0f;
        double ref_sq_sum = 0.0;
        for (size_t i = 0u; i < cpu_ref_out.size(); ++i) {
            max_abs     = std::max(max_abs, std::fabs(g_sf[i] - cpu_ref_out[i]));
            max_abs_emu = std::max(max_abs_emu, std::fabs(g_sf[i] - emu_sf_out[i]));
            ref_sq_sum += static_cast<double>(cpu_ref_out[i]) * static_cast<double>(cpu_ref_out[i]);
        }
        const float rms_ref = static_cast<float>(
            std::sqrt(ref_sq_sum / static_cast<double>(cpu_ref_out.size())));
        const float rel_vs_rms = max_abs / std::max(1.0f, rms_ref);
        S16_GPU_CHECK(rel_vs_rms <= 1e-5f,
                      "sm_121a mxf8f6f4.m16n8k32 matches s16::cpu_ref::gemm_mxfp8_mxfp4_f32 to FP32 summation tolerance");
        std::printf("  [PASS] mxf8f6f4.m16n8k32 (M=%u,N=%u,K=%u, SfAtom+Hybrid/Inline): max_abs=%.3e, rel_rms=%.3e, vs_emu=%.3e\n",
                    M, N, K, max_abs, rel_vs_rms, max_abs_emu);
    }

    /* Rectangular, exact dyadic inputs distinguish transpose and stride
     * errors across both output types and independent streams. */
    {
        constexpr uint32_t M = 65u, N = 97u, K = 128u;
        std::vector<s16::bf16_t> a(M * K), w(N * K);
        for (size_t i = 0; i < a.size(); ++i)
            a[i] = s16::bf16_t::from_float((static_cast<int>(i % 11) - 5) / 8.0f);
        for (size_t i = 0; i < w.size(); ++i)
            w[i] = s16::bf16_t::from_float((static_cast<int>(i % 13) - 6) / 8.0f);
        std::vector<float> ref(M * N);
        s16::cpu_ref::gemm_bf16_f32(a.data(), w.data(), ref.data(), M, N, K);
        DevBuf<s16::bf16_t> d_a(a), d_w(w), d_b(M * N);
        DevBuf<float> d_f(M * N);
        cudaStream_t st[2]{};
        for (auto& stream : st) S16_CUDA_OK(cudaStreamCreateWithFlags(&stream, cudaStreamNonBlocking));
        S16_CUDA_OK(s16::kernels::launch_gemm_bf16_sm121_f32(
            d_a.ptr, d_w.ptr, d_f.ptr, M, N, K, st[0]));
        S16_CUDA_OK(s16::kernels::launch_dense_gemm_bf16_or_mxfp8_wormhole(
            d_a.ptr, nullptr, nullptr, d_w.ptr, nullptr, nullptr, d_b.ptr,
            M, N, K, false, nullptr, nullptr, 0, st[1]));
        for (auto stream : st) {
            S16_CUDA_OK(cudaStreamSynchronize(stream));
            S16_CUDA_OK(cudaStreamDestroy(stream));
        }
        std::vector<float> f;
        std::vector<s16::bf16_t> b;
        d_f.download(f);
        d_b.download(b);
        bool exact = f == ref;
        for (size_t i = 0; i < ref.size(); ++i)
            exact &= b[i].bits == s16::bf16_t::from_float(ref[i]).bits;
        S16_GPU_CHECK(exact, "Batched BF16 GEMMs must preserve row-major dimensions across streams");
    }

    /* 2B: m16n8k16 BF16 x BF16 -> FP32 vs s16::cpu_ref::gemm_bf16_f32 + 2D-TMA MXFP8 Wormhole doorbell */
    {
        const uint32_t M = 64u, N = 64u, K = 256u;
        const uint32_t kb = K >> 5u;
        std::vector<s16::bf16_t> a(M * K), w(N * K);
        for (auto& v : a) v = s16::bf16_t::from_float(rand_uniform(rng, -1.2f, 1.2f));
        for (auto& v : w) v = s16::bf16_t::from_float(rand_uniform(rng, -1.2f, 1.2f));

        std::vector<float> ref_bf16(M * N, 0.0f);
        s16::cpu_ref::gemm_bf16_f32(a.data(), w.data(), ref_bf16.data(), M, N, K);

        DevBuf<s16::bf16_t> d_a(a), d_w(w);
        DevBuf<float>       d_out_f32(M * N);
        S16_CUDA_OK(s16::kernels::launch_gemm_bf16_sm121_f32(
            d_a.ptr, d_w.ptr, d_out_f32.ptr, M, N, K, nullptr));
        S16_CUDA_OK(cudaDeviceSynchronize());

        std::vector<float> gpu_bf16_f32;
        d_out_f32.download(gpu_bf16_f32);
        float max_bf16_rel = 0.0f;
        for (size_t i = 0u; i < ref_bf16.size(); ++i) {
            const float d = std::fabs(gpu_bf16_f32[i] - ref_bf16[i]);
            max_bf16_rel = std::max(max_bf16_rel, d / std::max(1.0f, std::fabs(ref_bf16[i])));
        }
        S16_GPU_CHECK(max_bf16_rel <= 1e-5f, "m16n8k16 BF16 GEMM matches s16::cpu_ref::gemm_bf16_f32");

        /* Test 2D-TMA m16n8k32.e4m3.e4m3 + coherent HOST_NUMA 2-wave Wormhole doorbell! */
        std::vector<s16::fp8_e4m3_t> a_f8(M * K), w_f8(N * K);
        std::vector<s16::ue8m0_t>    a_sc(M * kb), w_sc(N * kb);
        for (uint32_t r = 0u; r < M; ++r) {
            for (uint32_t b = 0u; b < kb; ++b) {
                s16::quantize_mxfp8_block32_bf16(
                    a.data() + r * K + b * 32u, a_f8.data() + r * K + b * 32u, a_sc[r * kb + b]);
            }
        }
        for (uint32_t r = 0u; r < N; ++r) {
            for (uint32_t b = 0u; b < kb; ++b) {
                s16::quantize_mxfp8_block32_bf16(
                    w.data() + r * K + b * 32u, w_f8.data() + r * K + b * 32u, w_sc[r * kb + b]);
            }
        }
        std::vector<s16::ue8m0_t> a_sf(s16::SfAtom32x4::swizzled_size_bytes(M, kb));
        std::vector<s16::ue8m0_t> w_sf(s16::SfAtom32x4::swizzled_size_bytes(N, kb));
        s16::SfAtom32x4::swizzle_scales(a_sc.data(), M, kb, a_sf.data());
        s16::SfAtom32x4::swizzle_scales(w_sc.data(), N, kb, w_sf.data());

        std::vector<float> emu_f8(M * N, 0.0f);
        s16::kernels::emulate_tiled_gemm_mxfp8_mxfp8_sfatom(
            a.data(), w.data(), emu_f8.data(), M, N, K);

        s16::GpuDirectRingControl* h_ring = nullptr;
        S16_CUDA_OK(cudaHostAlloc(reinterpret_cast<void**>(&h_ring),
                                  sizeof(s16::GpuDirectRingControl),
                                  cudaHostAllocPortable | cudaHostAllocMapped));
        std::memset(h_ring, 0, sizeof(s16::GpuDirectRingControl));

        DevBuf<s16::fp8_e4m3_t> d_af8(a_f8), d_wf8(w_f8);
        DevBuf<s16::ue8m0_t>    d_asf(a_sf), d_wsf(w_sf);
        DevBuf<s16::bf16_t>     d_out_tma(M * N);
        DevBuf<uint32_t>        d_wave_cnt(2u);

        S16_CUDA_OK(s16::kernels::launch_dense_gemm_bf16_or_mxfp8_wormhole(
            nullptr, d_af8.ptr, d_asf.ptr, nullptr, d_wf8.ptr, d_wsf.ptr,
            d_out_tma.ptr, M, N, K, true, h_ring, d_wave_cnt.ptr, 1ULL, nullptr));
        S16_CUDA_OK(cudaDeviceSynchronize());

        S16_GPU_CHECK(h_ring->slots[0].gpu_wave_ready_seq[0].seq == 1ULL &&
                      h_ring->slots[0].gpu_wave_ready_seq[1].seq == 1ULL &&
                      h_ring->slots[0].gpu_ready_seq.seq == 1ULL,
                      "2-wave Wormhole HOST_NUMA st.release.sys.global.u64 doorbells rang cleanly");

        std::vector<s16::bf16_t> gpu_tma_bf16;
        d_out_tma.download(gpu_tma_bf16);
        float max_tma_diff = 0.0f;
        for (size_t i = 0u; i < emu_f8.size(); ++i) {
            const float exp_b = s16::bf16_t::from_float(emu_f8[i]).to_float();
            max_tma_diff = std::max(max_tma_diff, std::fabs(gpu_tma_bf16[i].to_float() - exp_b));
        }
        S16_GPU_CHECK(max_tma_diff <= 0.125f,
                      "2D-TMA cp.async.bulk.tensor.2d + m16n8k32.e4m3.e4m3 matches host emulator");
        S16_CUDA_OK(cudaFreeHost(h_ring));
        std::printf("  [PASS] m16n8k16 BF16 (rel=%.3e) & 2D-TMA MXFP8xMXFP8 Wormhole (diff=%.3e)\n",
                    max_bf16_rel, max_tma_diff);
    }
}

/* 3. KDA Conv1d+SiLU+L2Norm+Gate, Delta-Log Replay Tree-Verify + 69-layer Commit, & Chunk-64 WY */
void test_03_kda_conv_tree_verify_commit_and_chunk_wy() {
    uint64_t rng         = 0x4DA69121ULL;
    const uint32_t W     = 9u;
    const int16_t par[9] = {-1, 0, 1, 2, 1, 4, 0, 6, 7};
    const uint32_t H_loc = 6u;   /* Exact Kimi K3.1 Pro local KDA heads per GPU (96 / 16 = 6)! */
    const uint32_t D     = 128u; /* Exact Kimi K3.1 Pro KDA head_dim = 128! */
    const uint32_t P     = H_loc * D;

    /* 3A: Fused causal tree conv1d(W=4) + SiLU + per-head L2Norm + kda_safe_gate */
    std::vector<s16::bf16_t> q_raw(W * P), k_raw(W * P), v_raw(W * P);
    std::vector<float>       q_cw(P * 4u), k_cw(P * 4u), v_cw(P * 4u);
    std::vector<s16::bf16_t> base_hist(3u * 3u * P);
    std::vector<s16::bf16_t> a_raw_b(W * P), b_raw_b(W * H_loc);
    std::vector<float>       a_log(H_loc), dt_bias(P);

    for (auto& v : q_raw)     v = s16::bf16_t::from_float(rand_uniform(rng, -1.2f, 1.2f));
    for (auto& v : k_raw)     v = s16::bf16_t::from_float(rand_uniform(rng, -1.2f, 1.2f));
    for (auto& v : v_raw)     v = s16::bf16_t::from_float(rand_uniform(rng, -1.2f, 1.2f));
    for (auto& v : q_cw)      v = rand_uniform(rng, -0.5f, 0.5f);
    for (auto& v : k_cw)      v = rand_uniform(rng, -0.5f, 0.5f);
    for (auto& v : v_cw)      v = rand_uniform(rng, -0.5f, 0.5f);
    for (auto& v : base_hist) v = s16::bf16_t::from_float(rand_uniform(rng, -0.8f, 0.8f));
    for (auto& v : a_raw_b)   v = s16::bf16_t::from_float(rand_uniform(rng, -1.5f, 1.5f));
    for (auto& v : b_raw_b)   v = s16::bf16_t::from_float(rand_uniform(rng, -1.5f, 1.5f));
    for (auto& v : a_log)     v = rand_uniform(rng, -1.0f, 0.4f);
    for (auto& v : dt_bias)   v = rand_uniform(rng, -0.5f, 0.5f);

    std::vector<float> ref_q_silu(W * P), ref_k_silu(W * P), ref_v_conv(W * P);
    std::vector<float> ref_q_hat(W * P), ref_k_hat(W * P);
    std::vector<float> a_raw_f(W * P), b_raw_f(W * H_loc);
    std::vector<float> ref_g_log(W * P), ref_beta(W * H_loc);

    s16::cpu_ref::kda_short_conv1d_silu_step(
        q_raw.data(), par, q_cw.data(), base_hist.data() + 0u * 3u * P, ref_q_silu.data(), W, P);
    s16::cpu_ref::kda_short_conv1d_silu_step(
        k_raw.data(), par, k_cw.data(), base_hist.data() + 1u * 3u * P, ref_k_silu.data(), W, P);
    s16::cpu_ref::kda_short_conv1d_silu_step(
        v_raw.data(), par, v_cw.data(), base_hist.data() + 2u * 3u * P, ref_v_conv.data(), W, P);
    s16::cpu_ref::l2_norm_heads_f32(ref_q_silu.data(), ref_q_hat.data(), W, H_loc, D);
    s16::cpu_ref::l2_norm_heads_f32(ref_k_silu.data(), ref_k_hat.data(), W, H_loc, D);

    for (size_t i = 0u; i < a_raw_b.size(); ++i) a_raw_f[i] = a_raw_b[i].to_float();
    for (size_t i = 0u; i < b_raw_b.size(); ++i) b_raw_f[i] = b_raw_b[i].to_float();
    s16::cpu_ref::kda_safe_gate_f32(
        a_raw_f.data(), a_log.data(), dt_bias.data(), b_raw_f.data(),
        ref_g_log.data(), ref_beta.data(), W, H_loc, D);

    std::vector<int16_t> par_vec(par, par + W);
    DevBuf<s16::bf16_t> d_qr(q_raw), d_kr(k_raw), d_vr(v_raw), d_hist(base_hist);
    DevBuf<s16::bf16_t> d_ar(a_raw_b), d_br(b_raw_b);
    DevBuf<int16_t>     d_par(par_vec);
    DevBuf<float>       d_qcw(q_cw), d_kcw(k_cw), d_vcw(v_cw), d_alog(a_log), d_dtb(dt_bias);
    DevBuf<float>       d_qh(W * P), d_kh(W * P), d_vc(W * P), d_gl(W * P), d_bt(W * H_loc);

    // Compare the fused gate against the actual row-major K128 GEMM,
    // including its BF16 output rounding and distinct block-32 scales.
    {
        uint64_t seed = 0xfa00fb00u;
        const auto values = [&](uint32_t rows) {
            std::vector<s16::bf16_t> x(rows * D);
            for (size_t i = 0; i < x.size(); ++i) {
                const float scale = float(1u << ((i / 32u + i / D) % 4u)) / 16.0f;
                x[i] = s16::bf16_t::from_float(rand_uniform(seed) * scale);
            }
            return x;
        };
        DevBuf<s16::bf16_t> fa(values(W)), fb(values(P)), projected(W * P);
        DevBuf<s16::fp8_e4m3_t> qa(W * D), qb(P * D), packed(P * D);
        DevBuf<s16::ue8m0_t> sa(W * 4u), sb(P * 4u);
        S16_CUDA_OK(s16::kernels::launch_quantize_bf16_weight_to_mxfp8_rowmajor(fa.ptr, qa.ptr, sa.ptr, W, D));
        S16_CUDA_OK(s16::kernels::launch_quantize_bf16_weight_to_mxfp8_rowmajor(fb.ptr, qb.ptr, sb.ptr, P, D));
        S16_CUDA_OK(s16::kernels::launch_quantize_bf16_weight_to_mxfp8_rowmajor(
            fb.ptr, packed.ptr, sb.ptr, P, D, nullptr, true));
        s16::kernels::FusedSplitOutDesc out{};
        out.num_outs = 1u;
        out.total_cols = out.cols[0] = P;
        out.dst[0] = projected.ptr;
        for (uint32_t rows : {1u, W}) {
            S16_CUDA_OK(s16::kernels::launch_dense_split_sm121(
                qa.ptr, sa.ptr, qb.ptr, sb.ptr, out, rows, D, nullptr, true));
            const auto gate = [&](bool fused, bool native = false) {
                S16_CUDA_OK(s16::kernels::launch_kda_fused_conv_silu_l2_gate(
                    d_qr.ptr, d_kr.ptr, d_vr.ptr, d_par.ptr,
                    d_qcw.ptr, d_kcw.ptr, d_vcw.ptr, d_hist.ptr,
                    fused ? nullptr : projected.ptr, d_alog.ptr, d_dtb.ptr, d_br.ptr,
                    d_qh.ptr, d_kh.ptr, d_vc.ptr, d_gl.ptr, d_bt.ptr,
                    rows, H_loc, D, S16_K31_KDA_L2_NORM_EPS, S16_K31_KDA_GATE_LOWER_BOUND,
                    nullptr, nullptr, nullptr, fused ? fa.ptr : nullptr,
                    native ? packed.ptr : fused ? qb.ptr : nullptr, fused ? sb.ptr : nullptr, native));
                std::vector<float> g(rows * P);
                S16_CUDA_OK(cudaMemcpy(g.data(), d_gl.ptr, g.size() * sizeof(float), cudaMemcpyDeviceToHost));
                return g;
            };
            const auto separate = gate(false);
            const auto fused = gate(true);
            const auto native = gate(true, true);
            S16_GPU_CHECK(!std::memcmp(native.data(), fused.data(), native.size() * sizeof(float)),
                          "packed KDA f_b must match the original fused gate");
            S16_GPU_CHECK(std::memcmp(separate.data(), fused.data(), separate.size() * sizeof(float)) == 0,
                          "fused KDA f_b must reproduce all 768 gate channels bitwise");
        }
    }

    S16_CUDA_OK(s16::kernels::launch_kda_fused_conv_silu_l2_gate(
        d_qr.ptr, d_kr.ptr, d_vr.ptr, d_par.ptr,
        d_qcw.ptr, d_kcw.ptr, d_vcw.ptr, d_hist.ptr,
        d_ar.ptr, d_alog.ptr, d_dtb.ptr, d_br.ptr,
        d_qh.ptr, d_kh.ptr, d_vc.ptr, d_gl.ptr, d_bt.ptr,
        W, H_loc, D, S16_K31_KDA_L2_NORM_EPS, S16_K31_KDA_GATE_LOWER_BOUND, nullptr));
    S16_CUDA_OK(cudaDeviceSynchronize());

    std::vector<float> g_qh, g_kh, g_vc, g_gl, g_bt;
    d_qh.download(g_qh);
    d_kh.download(g_kh);
    d_vc.download(g_vc);
    d_gl.download(g_gl);
    d_bt.download(g_bt);

    float max_conv_diff = 0.0f;
    for (size_t i = 0u; i < ref_q_hat.size(); ++i) {
        max_conv_diff = std::max(max_conv_diff, std::fabs(g_qh[i] - ref_q_hat[i]));
        max_conv_diff = std::max(max_conv_diff, std::fabs(g_kh[i] - ref_k_hat[i]));
        max_conv_diff = std::max(max_conv_diff, std::fabs(g_vc[i] - ref_v_conv[i]));
        max_conv_diff = std::max(max_conv_diff, std::fabs(g_gl[i] - ref_g_log[i]));
    }
    for (size_t i = 0u; i < ref_beta.size(); ++i) {
        max_conv_diff = std::max(max_conv_diff, std::fabs(g_bt[i] - ref_beta[i]));
    }
    S16_GPU_CHECK(max_conv_diff <= 2e-6f, "KDA fused conv1d+SiLU+L2Norm+kda_safe_gate matches s16::cpu_ref");

    /* 3B: Persistent [128, 128] FP32 Delta-Log Replay Tree-Verify + 69-layer Commit! */
    std::vector<float> ssm_init(H_loc * D * D);
    for (auto& s : ssm_init) s = rand_uniform(rng, -0.35f, 0.35f);

    std::vector<float> ref_tree_out(W * P, 0.0f);
    s16::cpu_ref::kda_recurrent_tree_forward_f32(
        g_qh.data(), g_kh.data(), g_vc.data(), g_gl.data(), g_bt.data(),
        par, ssm_init.data(), ref_tree_out.data(), W, H_loc, D);

    DevBuf<float>       d_ssm(ssm_init);
    DevBuf<float>       d_tree_out(W * P);
    DevBuf<float>       d_dk(W * P), d_dv(W * P), d_dg(W * P);
    DevBuf<float>       d_db(W * H_loc);

    S16_CUDA_OK(s16::kernels::launch_kda_delta_log_tree_verify(
        d_qh.ptr, d_kh.ptr, d_vc.ptr, d_gl.ptr, d_bt.ptr, d_par.ptr,
        d_ssm.ptr, d_tree_out.ptr,
        d_dk.ptr, d_dv.ptr, d_dg.ptr, d_db.ptr,
        1u, W, H_loc, D, nullptr));
    S16_CUDA_OK(cudaDeviceSynchronize());

    std::vector<float> g_ssm_after_verify, g_tree_out;
    d_ssm.download(g_ssm_after_verify);
    d_tree_out.download(g_tree_out);
    S16_GPU_CHECK(g_ssm_after_verify == ssm_init,
                  "committed_ssm must remain 0-bit untouched during speculative tree verify!");

    float max_tree_diff = 0.0f;
    for (size_t i = 0u; i < ref_tree_out.size(); ++i) {
        max_tree_diff = std::max(max_tree_diff, std::fabs(g_tree_out[i] - ref_tree_out[i]));
    }
    S16_GPU_CHECK(max_tree_diff <= 2e-6f, "KDA Delta-Log Tree-Verify matches s16::cpu_ref");

    /* 69-layer Commit across all 69 KDA layers on accepted fork path [0, 1, 4, 5] (tau = 4) */
    constexpr uint32_t kNumKda = 69u;
    std::vector<float>       h_dk, h_dv, h_dg;
    std::vector<float>       h_db;
    d_dk.download(h_dk);
    d_dv.download(h_dv);
    d_dg.download(h_dg);
    d_db.download(h_db);
    S16_GPU_CHECK(h_dk == g_kh && h_dv == g_vc && h_dg == g_gl && h_db == g_bt,
                  "FP32 replay log must preserve every verify operand");
    {
        DevBuf<float> masked(W * P);
        S16_CUDA_OK(s16::kernels::launch_kda_delta_log_tree_verify(
            d_qh.ptr, d_kh.ptr, d_vc.ptr, d_gl.ptr, d_bt.ptr, d_par.ptr,
            d_ssm.ptr, masked.ptr, d_dk.ptr, d_dv.ptr, d_dg.ptr, d_db.ptr,
            1u, W, H_loc, D, nullptr, nullptr, nullptr, W, true));
        const auto same = [](auto& buf, const std::vector<float>& ref) {
            std::vector<float> actual;
            buf.download(actual);
            return actual.size() == ref.size() &&
                   !std::memcmp(actual.data(), ref.data(), ref.size() * sizeof(float));
        };
        S16_GPU_CHECK(same(masked, g_tree_out) && same(d_ssm, ssm_init) && same(d_dk, h_dk) &&
                      same(d_dv, h_dv) && same(d_dg, h_dg) && same(d_db, h_db),
                      "KDA ancestor masks preserve all attention, state and replay bits");
    }

    std::vector<float>       all69_ssm(kNumKda * H_loc * D * D);
    std::vector<s16::bf16_t> all69_conv(kNumKda * 9u * P);
    std::vector<float>       all69_dk(kNumKda * W * P), all69_dv(kNumKda * W * P), all69_dg(kNumKda * W * P);
    std::vector<float>       all69_db(kNumKda * W * H_loc);
    std::vector<s16::bf16_t> all69_qkv(kNumKda * W * 3u * P);

    for (uint32_t l = 0u; l < kNumKda; ++l) {
        std::memcpy(all69_ssm.data() + l * H_loc * D * D, ssm_init.data(), H_loc * D * D * sizeof(float));
        std::memcpy(all69_conv.data() + l * 9u * P, base_hist.data(), 9u * P * sizeof(s16::bf16_t));
        std::memcpy(all69_dk.data() + l * W * P, h_dk.data(), W * P * sizeof(float));
        std::memcpy(all69_dv.data() + l * W * P, h_dv.data(), W * P * sizeof(float));
        std::memcpy(all69_dg.data() + l * W * P, h_dg.data(), W * P * sizeof(float));
        std::memcpy(all69_db.data() + l * W * H_loc, h_db.data(), W * H_loc * sizeof(float));
        for (uint32_t u = 0u; u < W; ++u) {
            s16::bf16_t* dst = all69_qkv.data() + (static_cast<size_t>(l) * W + u) * 3u * P;
            std::memcpy(dst + 0u * P, q_raw.data() + u * P, P * sizeof(s16::bf16_t));
            std::memcpy(dst + 1u * P, k_raw.data() + u * P, P * sizeof(s16::bf16_t));
            std::memcpy(dst + 2u * P, v_raw.data() + u * P, P * sizeof(s16::bf16_t));
        }
    }

    DevBuf<float> d_69_ssm(all69_ssm), d_69_db(all69_db);
    DevBuf<float> d_69_dk(all69_dk), d_69_dv(all69_dv), d_69_dg(all69_dg);
    DevBuf<s16::bf16_t> d_69_conv(all69_conv), d_69_qkv(all69_qkv);
    const s16::kernels::KdaCommit commit{0u, 0u, 0x33u}; // accepted nodes 0,1,4,5
    S16_CUDA_OK(s16::kernels::launch_kda_delta_log_commit(
        d_69_ssm.ptr, d_69_conv.ptr,
        d_69_dk.ptr, d_69_dv.ptr, d_69_dg.ptr, d_69_db.ptr, d_69_qkv.ptr,
        commit, kNumKda, 1u, W, H_loc, D, nullptr));
    S16_CUDA_OK(cudaDeviceSynchronize());

    std::vector<float> ref_comm_ssm = ssm_init;
    const uint16_t path4[4] = {0u, 1u, 4u, 5u};
    for (uint32_t h = 0u; h < H_loc; ++h) {
        float* st = ref_comm_ssm.data() + static_cast<size_t>(h) * D * D;
        for (uint32_t s = 0u; s < 4u; ++s) {
            const uint32_t u = path4[s];
            const size_t off = (static_cast<size_t>(u) * H_loc + h) * D;
            s16::kda_apply_rank1_step_f32(st, st, h_dk.data() + off, h_dv.data() + off,
                                         h_dg.data() + off, h_db[u * H_loc + h], D);
        }
    }

    std::vector<float> g_69_ssm;
    std::vector<s16::bf16_t> g_69_conv;
    d_69_ssm.download(g_69_ssm);
    d_69_conv.download(g_69_conv);

    float max_comm_diff = 0.0f;
    for (uint32_t l : {0u, 34u, 68u}) {
        const float* ls = g_69_ssm.data() + static_cast<size_t>(l) * H_loc * D * D;
        for (size_t i = 0u; i < ref_comm_ssm.size(); ++i) {
            max_comm_diff = std::max(max_comm_diff, std::fabs(ls[i] - ref_comm_ssm[i]));
        }
        /* Last 3 accepted nodes are [1, 4, 5] -> conv_state[0..2] must equal q_raw[1], q_raw[4], q_raw[5] */
        const s16::bf16_t* qh_c = g_69_conv.data() + static_cast<size_t>(l) * 9u * P;
        S16_GPU_CHECK(std::memcmp(qh_c + 0u * P, q_raw.data() + 1u * P, P * sizeof(s16::bf16_t)) == 0 &&
                      std::memcmp(qh_c + 1u * P, q_raw.data() + 4u * P, P * sizeof(s16::bf16_t)) == 0 &&
                      std::memcmp(qh_c + 2u * P, q_raw.data() + 5u * P, P * sizeof(s16::bf16_t)) == 0,
                      "69-layer commit shifted rolling 3-step conv1d history to [node1, node4, node5]");
    }
    S16_GPU_CHECK(max_comm_diff <= 2e-6f, "69-layer Delta-Log commit matches CPU reference across all 69 layers");

    // Two independently sized trees in nonconsecutive, reversed slots.
    // Compare the packed convolution and verify outputs to isolated launches.
    {
        const std::vector<s16::kernels::KdaVerifySpan> spans = {{2u, 0u, 3u}, {0u, 3u, 6u}};
        const int16_t local[9] = {-1, 0, 0, -1, 0, 0, 1, 2, 4};
        std::vector<s16::WireRowMeta> rows(W);
        std::vector<float> state(3u * H_loc * D * D, 0.0f);
        std::vector<s16::bf16_t> hist(3u * 9u * P, s16::bf16_t::from_bits(0u));
        std::copy(ssm_init.begin(), ssm_init.end(), state.begin() + 2u * ssm_init.size());
        std::copy(base_hist.begin(), base_hist.end(), hist.begin());
        for (const auto& span : spans) {
            for (uint32_t j = span.first; j < span.first + span.count; ++j) {
                rows[j].slot = static_cast<int32_t>(span.slot);
                rows[j].parent_row = local[j] < 0 ? -1 : static_cast<int32_t>(span.first) + local[j];
            }
        }
        DevBuf<s16::kernels::KdaVerifySpan> d_spans(spans);
        DevBuf<s16::WireRowMeta> d_rows(rows);
        DevBuf<int16_t> d_local(std::vector<int16_t>(local, local + W));
        DevBuf<float> d_state(state), d_packed(W * P), d_isolated(W * P);
        DevBuf<s16::bf16_t> d_history(hist), d_raw_qkv(W * 3u * P);
        auto run = [&](uint32_t rb, uint32_t n, uint32_t slot, bool packed, bool masks = false) {
            const size_t vo = rb * P, so = rb * H_loc;
            const auto* meta = packed ? d_rows.ptr : nullptr;
            const auto* parent = packed ? nullptr : d_local.ptr + rb;
            S16_CUDA_OK(s16::kernels::launch_kda_fused_conv_silu_l2_gate(
                d_qr.ptr + vo, d_kr.ptr + vo, d_vr.ptr + vo, parent,
                d_qcw.ptr, d_kcw.ptr, d_vcw.ptr, d_history.ptr + slot * 9u * P,
                d_ar.ptr + vo, d_alog.ptr, d_dtb.ptr, d_br.ptr + so,
                d_qh.ptr + vo, d_kh.ptr + vo, d_vc.ptr + vo, d_gl.ptr + vo, d_bt.ptr + so,
                n, H_loc, D, S16_K31_KDA_L2_NORM_EPS, S16_K31_KDA_GATE_LOWER_BOUND, nullptr,
                meta, packed ? d_raw_qkv.ptr : nullptr));
            S16_CUDA_OK(s16::kernels::launch_kda_delta_log_tree_verify(
                d_qh.ptr + vo, d_kh.ptr + vo, d_vc.ptr + vo, d_gl.ptr + vo, d_bt.ptr + so, parent,
                d_state.ptr + slot * H_loc * D * D, packed ? d_packed.ptr : d_isolated.ptr + vo,
                packed ? d_dk.ptr : nullptr, packed ? d_dv.ptr : nullptr,
                packed ? d_dg.ptr : nullptr, packed ? d_db.ptr : nullptr,
                packed ? 2u : 1u, n, H_loc, D, nullptr,
                packed ? d_spans.ptr : nullptr, meta, packed ? 6u : n, masks));
        };
        run(0u, W, 0u, true);
        std::vector<s16::bf16_t> packed_qkv;
        d_raw_qkv.download(packed_qkv);
        S16_GPU_CHECK(std::equal(packed_qkv.begin(), packed_qkv.end(), all69_qkv.begin()),
                      "fused verify packing retains raw Q,K,V in packed row order");
        for (const auto& span : spans) run(span.first, span.count, span.slot, false);
        std::vector<float> packed, isolated, after;
        d_packed.download(packed);
        d_isolated.download(isolated);
        d_state.download(after);
        S16_GPU_CHECK(packed == isolated && after == state, "ragged verification must isolate slot histories");
        run(0u, W, 0u, true, true);
        std::vector<float> masked_packed;
        d_packed.download(masked_packed);
        d_state.download(after);
        S16_GPU_CHECK(!std::memcmp(packed.data(), masked_packed.data(), packed.size() * sizeof(float)) &&
                      after == state, "packed KDA masks use slot-local ancestors and preserve attention bits");

        // The second tree begins at packed row 3 but belongs to physical slot 0.
        // Its accepted path [0,2,4,5] is packed at rows [3,5,7,8].
        const s16::kernels::KdaCommit ragged{0u, 3u, 0x35u};
        const size_t state_elems = ssm_init.size();
        DevBuf<float> d_probe(state_elems), d_one(std::vector<float>(state_elems, 0.0f)), d_one_out(P);
        S16_CUDA_OK(s16::kernels::launch_kda_delta_log_commit(
            d_state.ptr, nullptr, d_dk.ptr, d_dv.ptr, d_dg.ptr, d_db.ptr, nullptr,
            ragged, 1u, 3u, W, H_loc, D, nullptr, d_probe.ptr));
        d_state.download(after);
        S16_GPU_CHECK(after == state, "probe replay must leave every committed slot unchanged");
        for (uint32_t u : {3u, 5u, 7u, 8u}) {
            S16_CUDA_OK(s16::kernels::launch_kda_linear_prefill(
                d_qh.ptr + u * P, d_kh.ptr + u * P, d_vc.ptr + u * P, d_gl.ptr + u * P,
                d_bt.ptr + u * H_loc, d_one.ptr, d_one_out.ptr, 1u, H_loc, D, nullptr));
            std::vector<float> out;
            d_one_out.download(out);
            S16_GPU_CHECK(std::equal(out.begin(), out.end(), packed.begin() + u * P),
                          "packed tree readout must match the sequential path");
        }
        S16_CUDA_OK(s16::kernels::launch_kda_delta_log_commit(
            d_state.ptr, d_history.ptr, d_dk.ptr, d_dv.ptr, d_dg.ptr, d_db.ptr, d_69_qkv.ptr,
            ragged, 1u, 3u, W, H_loc, D, nullptr));
        std::vector<float> probe, expected;
        d_probe.download(probe);
        d_one.download(expected);
        d_state.download(after);
        std::copy(expected.begin(), expected.end(), state.begin());
        S16_GPU_CHECK(probe == expected && after == state,
                      "probe and committed FP32 state must match sequential replay in one slot");
        const uint32_t last[3] = {5u, 7u, 8u};
        for (uint32_t kind = 0; kind < 3u; ++kind) {
            const auto& src = kind == 0u ? q_raw : (kind == 1u ? k_raw : v_raw);
            for (uint32_t i = 0; i < 3u; ++i) {
                std::copy_n(src.begin() + last[i] * P, P, hist.begin() + (kind * 3u + i) * P);
            }
        }
        std::vector<s16::bf16_t> committed_history;
        d_history.download(committed_history);
        S16_GPU_CHECK(std::memcmp(committed_history.data(), hist.data(), hist.size() * sizeof(s16::bf16_t)) == 0,
                      "only the selected slot may advance its three convolution histories");

        // The same reversed slots commit different accepted paths while
        // one CTA per layer compacts non-contiguous, cross-page KV and
        // another set gathers the local columns of DSpark taps.
        constexpr uint32_t page_count = 6u, layer_size = page_count * s16::kKvPageTokens;
        constexpr uint32_t width = 173u, tap_stride = width * 3u;
        const std::vector<s16::kernels::TreeCommit> items = {
            {{2u, 0u, 0x5u}, 63u, 65u, 2u}, {ragged, 62u, 66u, 1u}
        };
        // Slot 0 crosses from hot into cold, slot 2 crosses two hot
        // pages. Keep guard entries beyond the two dense replica planes.
        const std::vector<uint32_t> pages{1u, 4u, 3u, 5u, 0u, 2u};
        constexpr uint32_t hot = 3u * s16::kKvPageTokens;
        DevBuf<s16::kernels::TreeCommit> d_items(items);
        DevBuf<uint32_t> d_pages(pages), d_lengths(std::vector<uint32_t>{62u, 19u, 63u});
        DevBuf<float> d_batch_state(state);
        DevBuf<s16::bf16_t> d_batch_hist(hist);
        std::vector<s16::MlaFp8TokenEntry> mla(2u * layer_size);
        std::vector<s16::DsaIndexKTokenEntry> dsa(4u * layer_size);
        std::vector<s16::bf16_t> taps(W * tap_stride), pending(3u * s16::kMaxWireTreeNodes * width);
        for (size_t i = 0; i < mla.size(); ++i) {
            mla[i].c_kv[0].bits = static_cast<uint8_t>(i);
            mla[i].c_kv_scales[3] = static_cast<float>(i);
            mla[i].k_pe[63].bits = static_cast<uint16_t>(i);
        }
        for (size_t i = 0; i < dsa.size(); ++i) {
            dsa[i].k_idx[0].bits = static_cast<uint8_t>(i);
            dsa[i].k_idx_scale = static_cast<float>(i);
        }
        for (size_t i = 0; i < taps.size(); ++i) taps[i].bits = static_cast<uint16_t>(i);
        std::vector<s16::MlaFp8TokenEntry> replica = mla;
        DevBuf<s16::MlaFp8TokenEntry> d_mla(mla), d_replica(replica);
        DevBuf<s16::DsaIndexKTokenEntry> d_dsa(dsa);
        DevBuf<s16::bf16_t> d_taps(taps), d_pending(pending);
        const s16::kernels::TreeCommitBatch batch{
            d_items.ptr, d_pages.ptr, d_lengths.ptr, d_mla.ptr, d_dsa.ptr, d_taps.ptr, d_pending.ptr,
            2u, 2u, page_count, 2u, 4u, tap_stride, width, width, d_replica.ptr, hot};
        S16_CUDA_OK(s16::kernels::launch_kda_delta_log_commit(
            d_batch_state.ptr, d_batch_hist.ptr, d_dk.ptr, d_dv.ptr, d_dg.ptr, d_db.ptr, d_69_qkv.ptr,
            {}, 1u, 3u, W, H_loc, D, nullptr, nullptr, batch));
        for (const auto& item : items) {
            S16_CUDA_OK(s16::kernels::launch_kda_delta_log_commit(
                d_state.ptr, d_history.ptr, d_dk.ptr, d_dv.ptr, d_dg.ptr, d_db.ptr, d_69_qkv.ptr,
                item.kda, 1u, 3u, W, H_loc, D, nullptr));
            const auto index = [&](uint32_t n) {
                const uint32_t p = item.base_pos + n;
                return pages[item.kda.slot * 2u + p / s16::kKvPageTokens] * s16::kKvPageTokens +
                       p % s16::kKvPageTokens;
            };
            uint32_t accepted = 0u;
            for (uint32_t path = item.kda.path_mask; path; path &= path - 1u) {
                const uint32_t node = std::countr_zero(path);
                const uint32_t src = index(node), dst = index(accepted);
                for (uint32_t l = 0; l < 2u; ++l) mla[l * layer_size + dst] = mla[l * layer_size + src];
                for (uint32_t l = 0; l < 4u; ++l) dsa[l * layer_size + dst] = dsa[l * layer_size + src];
                if (src < hot && dst < hot)
                    for (uint32_t l = 0; l < 2u; ++l) replica[l * hot + dst] = replica[l * hot + src];
                const size_t pos = item.kda.slot * s16::kMaxWireTreeNodes + item.pending_offset + accepted;
                std::copy_n(taps.begin() + (item.kda.first + node) * tap_stride + width,
                            width, pending.begin() + pos * width);
                ++accepted;
            }
        }
        std::vector<uint32_t> lengths;
        std::vector<s16::MlaFp8TokenEntry> got_mla;
        std::vector<s16::DsaIndexKTokenEntry> got_dsa;
        std::vector<s16::bf16_t> got_pending;
        d_state.download(state);
        d_history.download(hist);
        d_batch_state.download(after);
        d_batch_hist.download(committed_history);
        d_lengths.download(lengths);
        d_mla.download(got_mla);
        d_dsa.download(got_dsa);
        d_pending.download(got_pending);
        S16_GPU_CHECK(after == state && committed_history == hist, "batch matches isolated KDA commits");
        S16_GPU_CHECK((lengths == std::vector<uint32_t>{66u, 19u, 65u}), "batch updates only active lengths");
        S16_GPU_CHECK(got_pending == pending, "batch appends accepted DSpark columns in order");
        S16_GPU_CHECK(std::memcmp(mla.data(), got_mla.data(), mla.size() * sizeof(mla[0])) == 0,
                      "batched MLA page compaction preserves source order");
        d_replica.download(got_mla);
        S16_GPU_CHECK(std::memcmp(replica.data(), got_mla.data(), replica.size() * sizeof(replica[0])) == 0,
                      "only hot-to-hot MLA moves touch the dense replica planes");
        S16_GPU_CHECK(std::memcmp(dsa.data(), got_dsa.data(), dsa.size() * sizeof(dsa[0])) == 0,
                      "batched DSA page compaction preserves source order");
    }

    /* 3C: Chunkwise WY Parallel Prefill (B_T = 64, B_C = 16) across T = 150 tokens + FusedRMSNormGated */
    const uint32_t T_wy = 150u;
    std::vector<float> wy_q(T_wy * P), wy_k(T_wy * P), wy_v(T_wy * P), wy_g(T_wy * P), wy_b(T_wy * H_loc);
    for (uint32_t t = 0u; t < T_wy; ++t) {
        for (uint32_t h = 0u; h < H_loc; ++h) {
            const size_t off = (static_cast<size_t>(t) * H_loc + h) * D;
            float q2 = 1e-6f, k2 = 1e-6f;
            for (uint32_t d = 0u; d < D; ++d) {
                wy_q[off + d] = rand_uniform(rng, -1.0f, 1.0f);
                wy_k[off + d] = rand_uniform(rng, -1.0f, 1.0f);
                wy_v[off + d] = rand_uniform(rng, -1.0f, 1.0f);
                wy_g[off + d] = rand_uniform(rng, -4.6f, -0.05f);
                q2 += wy_q[off + d] * wy_q[off + d];
                k2 += wy_k[off + d] * wy_k[off + d];
            }
            for (uint32_t d = 0u; d < D; ++d) {
                wy_q[off + d] /= std::sqrt(q2);
                wy_k[off + d] /= std::sqrt(k2);
            }
            wy_b[t * H_loc + h] = rand_uniform(rng, 0.05f, 0.95f);
        }
    }

    std::vector<float> cpu_wy_ssm = ssm_init;
    std::vector<float> cpu_wy_out(T_wy * P, 0.0f);
    s16::cpu_ref::kda_chunkwise_wy_prefill_f32(
        wy_q.data(), wy_k.data(), wy_v.data(), wy_g.data(), wy_b.data(),
        cpu_wy_ssm.data(), cpu_wy_out.data(), T_wy, H_loc, D);

    DevBuf<float> d_wq(wy_q), d_wk(wy_k), d_wv(wy_v), d_wg(wy_g), d_wb(wy_b);
    DevBuf<float> d_wy_ssm(ssm_init), d_wy_out(T_wy * P);
    S16_CUDA_OK(s16::kernels::launch_kda_chunk_wy_prefill(
        d_wq.ptr, d_wk.ptr, d_wv.ptr, d_wg.ptr, d_wb.ptr,
        d_wy_ssm.ptr, d_wy_out.ptr, T_wy, H_loc, D, nullptr));
    S16_CUDA_OK(cudaDeviceSynchronize());

    std::vector<float> g_wy_ssm, g_wy_out;
    d_wy_ssm.download(g_wy_ssm);
    d_wy_out.download(g_wy_out);

    float max_wy_diff = 0.0f;
    for (size_t i = 0u; i < cpu_wy_out.size(); ++i) {
        S16_GPU_CHECK(std::isfinite(g_wy_out[i]), "chunk_kda WY output must be finite");
        max_wy_diff = std::max(max_wy_diff, std::fabs(g_wy_out[i] - cpu_wy_out[i]));
    }
    for (size_t i = 0u; i < cpu_wy_ssm.size(); ++i) {
        max_wy_diff = std::max(max_wy_diff, std::fabs(g_wy_ssm[i] - cpu_wy_ssm[i]));
    }
    S16_GPU_CHECK(max_wy_diff <= 1e-4f, "chunk_kda (B_T=64, B_C=16) WY matches s16::cpu_ref");

    DevBuf<float> d_linear_ssm(ssm_init), d_linear_out(T_wy * P);
    S16_CUDA_OK(s16::kernels::launch_kda_linear_prefill(
        d_wq.ptr, d_wk.ptr, d_wv.ptr, d_wg.ptr, d_wb.ptr,
        d_linear_ssm.ptr, d_linear_out.ptr, T_wy, H_loc, D, nullptr));
    std::vector<float> linear_ssm, linear_out;
    d_linear_ssm.download(linear_ssm);
    d_linear_out.download(linear_out);
    for (size_t i = 0; i < linear_out.size(); ++i) {
        S16_GPU_CHECK(std::fabs(linear_out[i] - cpu_wy_out[i]) <= 2e-6f, "KDA register prefill readout");
    }
    for (size_t i = 0; i < linear_ssm.size(); ++i) {
        S16_GPU_CHECK(std::fabs(linear_ssm[i] - cpu_wy_ssm[i]) <= 2e-6f, "KDA register prefill state");
    }

    // Compare in-flight page checkpoints and the final state of a
    // nonzero slot to register scans stopping at the same boundaries.
    {
        constexpr uint32_t rows = 128u;
        const size_t stride = ssm_init.size();
        DevBuf<s16::PrefillSpan> span(std::vector<s16::PrefillSpan>{
            {1u, 0u, rows, {64u, rows}, {1u, 0u}}});
        DevBuf<float> slots(2u * stride), refs(ssm_init), snaps(4u * stride), output(rows * P);
        DevBuf<float> scratch(rows * 7168u);
        S16_CUDA_OK(cudaMemcpy(slots.ptr + stride, ssm_init.data(), stride * sizeof(float),
                               cudaMemcpyHostToDevice));
        S16_CUDA_OK(s16::kernels::launch_kda_chunk64_sm121(
            d_wq.ptr, d_wk.ptr, d_wv.ptr, d_wg.ptr, d_wb.ptr, slots.ptr, output.ptr,
            rows, H_loc, nullptr, scratch.ptr, scratch.count * sizeof(float),
            span.ptr, snaps.ptr + stride, 2u));
        std::vector<float> state, check, readout, expected;
        slots.download(state);
        snaps.download(check);
        output.download(readout);
        for (uint32_t page = 0u; page < 2u; ++page) {
            const size_t offset = page * 64u * P;
            S16_CUDA_OK(s16::kernels::launch_kda_linear_prefill(
                d_wq.ptr + offset, d_wk.ptr + offset, d_wv.ptr + offset, d_wg.ptr + offset,
                d_wb.ptr + page * 64u * H_loc, refs.ptr, d_linear_out.ptr, 64u, H_loc, D, nullptr));
            refs.download(expected);
            const size_t base = (3u - page * 2u) * stride;
            for (size_t i = 0; i < stride; ++i) {
                S16_GPU_CHECK(std::fabs(check[base + i] - expected[i]) <= 2e-6f,
                              "WY checkpoint matches register scan");
                S16_GPU_CHECK(check[base - stride + i] == 0.0f && state[i] == 0.0f,
                              "WY preserves adjacent layers and slots");
            }
        }
        for (size_t i = 0; i < stride; ++i)
            S16_GPU_CHECK(state[stride + i] == check[stride + i], "WY final checkpoint");
        for (size_t i = 0; i < readout.size(); ++i)
            S16_GPU_CHECK(std::fabs(readout[i] - linear_out[i]) <= 2e-6f, "WY readout");
    }

    // Use the production ragged lengths and repeat the normalized fixture
    // to cover many pages. Check the WY checkpoint, a checkpoint one token
    // into the suffix, and the final state in disjoint snapshot slots.
    for (uint32_t rows : {3395u, 996u, 3971u}) {
        const uint32_t aligned = rows & ~63u;
        const s16::PrefillSpan desc{1u, 0u, rows, {aligned, aligned + 1u, rows}, {2u, 0u, 1u}};
        const uint32_t interior = s16::kda_wy_rows(rows, desc.snap_rows);
        S16_GPU_CHECK(interior == aligned, "ragged WY consumes every complete page");
        const auto repeat = [&](const std::vector<float>& data) {
            std::vector<float> result(size_t(rows) * (data.size() / T_wy));
            for (size_t i = 0; i < result.size(); i += data.size())
                std::copy_n(data.begin(), std::min(data.size(), result.size() - i), result.begin() + i);
            return result;
        };
        const size_t stride = ssm_init.size();
        DevBuf<float> q(repeat(wy_q)), k(repeat(wy_k)), v(repeat(wy_v)), g(repeat(wy_g)), beta(repeat(wy_b));
        DevBuf<s16::PrefillSpan> span(std::vector<s16::PrefillSpan>{desc});
        DevBuf<float> scratch(rows * 7168u), output(rows * P), ref_out(rows * P);
        DevBuf<float> slots(2u * stride), state(stride), snaps(6u * stride), expected(6u * stride);
        S16_CUDA_OK(cudaMemcpy(slots.ptr + stride, ssm_init.data(), stride * sizeof(float),
                               cudaMemcpyHostToDevice));
        S16_CUDA_OK(s16::kernels::launch_kda_chunk64_sm121(q.ptr, k.ptr, v.ptr, g.ptr, beta.ptr,
            slots.ptr, output.ptr, interior, H_loc, nullptr, scratch.ptr, scratch.count * sizeof(float),
            span.ptr, snaps.ptr + stride, 2u));
        // Preserve the actual WY prefix, then compute a reference suffix
        // with two independent register scans using explicit row offsets.
        S16_CUDA_OK(cudaMemcpy(state.ptr, slots.ptr + stride, stride * sizeof(float), cudaMemcpyDeviceToDevice));
        S16_CUDA_OK(cudaMemcpy(ref_out.ptr, output.ptr, interior * P * sizeof(float), cudaMemcpyDeviceToDevice));
        uint32_t begin = interior;
        for (uint32_t i = 0; i < 3u; ++i) {
            const uint32_t end = desc.snap_rows[i];
            if (end > begin) {
                const size_t off = begin * P;
                S16_CUDA_OK(s16::kernels::launch_kda_linear_prefill(q.ptr + off, k.ptr + off, v.ptr + off,
                    g.ptr + off, beta.ptr + begin * H_loc, state.ptr, ref_out.ptr + off,
                    end - begin, H_loc, D, nullptr));
            }
            S16_CUDA_OK(cudaMemcpy(expected.ptr + (2u * desc.snap_ids[i] + 1u) * stride, state.ptr,
                                   stride * sizeof(float), cudaMemcpyDeviceToDevice));
            begin = end;
        }
        S16_CUDA_OK(s16::kernels::launch_kda_linear_prefill(q.ptr, k.ptr, v.ptr, g.ptr, beta.ptr,
            slots.ptr, output.ptr, rows, H_loc, D, nullptr, span.ptr, 1u, snaps.ptr + stride, 2u, interior));
        std::vector<float> got, wanted;
        snaps.download(got);
        expected.download(wanted);
        S16_GPU_CHECK(std::memcmp(got.data(), wanted.data(), got.size() * sizeof(float)) == 0,
                      "resumed KDA preserves WY snapshots and takes exact suffix snapshots");
        slots.download(got);
        state.download(wanted);
        S16_GPU_CHECK(std::all_of(got.begin(), got.begin() + stride, [](float x) { return x == 0.f; }) &&
                      std::memcmp(got.data() + stride, wanted.data(), stride * sizeof(float)) == 0,
                      "resumed KDA updates only its slot and matches independent suffix scans");
        output.download(got);
        ref_out.download(wanted);
        S16_GPU_CHECK(std::memcmp(got.data(), wanted.data(), got.size() * sizeof(float)) == 0,
                      "resumed KDA leaves the WY readout intact and appends the exact linear tail");
        // WY and the register scan use different FP32 reduction orders.
        // Apply the same tolerance as the aligned-page test above.
        S16_CUDA_OK(cudaMemcpy(slots.ptr + stride, ssm_init.data(), stride * sizeof(float),
                               cudaMemcpyHostToDevice));
        S16_CUDA_OK(cudaMemset(snaps.ptr, 0, snaps.count * sizeof(float)));
        S16_CUDA_OK(s16::kernels::launch_kda_linear_prefill(q.ptr, k.ptr, v.ptr, g.ptr, beta.ptr,
            slots.ptr, ref_out.ptr, rows, H_loc, D, nullptr, span.ptr, 1u, snaps.ptr + stride, 2u));
        ref_out.download(wanted);
        const auto close = [](float x, float y) { return std::fabs(x - y) <= 2e-6f; };
        S16_GPU_CHECK(std::equal(got.begin(), got.end(), wanted.begin(), close), "ragged WY readout vs register scan");
        expected.download(got);
        snaps.download(wanted);
        S16_GPU_CHECK(std::equal(got.begin(), got.end(), wanted.begin(), close),
                      "ragged WY boundary, tail and final snapshots vs register scan");

        if (rows != 3395u) continue;
        const auto split = [&](bool enabled) {
            const auto mode = enabled ? s16::PrefillMode::Hybrid : s16::PrefillMode::Unsplit;
            return s16::prefill_split_rows(rows, mode, true, false, false, 1u);
        };
        S16_GPU_CHECK(!split(false) && split(true) == 1664u, "production ragged KDA split");
        // Snapshot A's last state, a WY block in B and B's linear tail.
        // Moving the first checkpoint back one step must disable WY on
        // both slices, including the one with only aligned checkpoints.
        for (uint32_t checkpoint : {1664u, 1663u}) {
            const s16::PrefillSpan whole{1u, 0u, rows, {checkpoint, 1728u, rows}, {2u, 0u, 1u}};
            const uint32_t wy_end = s16::kda_wy_rows(rows, whole.snap_rows);
            const auto run = [&](bool enabled, DevBuf<float>& out, DevBuf<float>& saved,
                                 std::vector<float>& final_slots) {
                const uint32_t cut = split(enabled);
                std::vector<s16::PrefillSpan> parts{whole};
                if (cut) parts = {s16::prefill_slice(whole, 0u, cut),
                                  s16::prefill_slice(whole, cut, rows - cut)};
                DevBuf<s16::PrefillSpan> metadata(parts);
                S16_CUDA_OK(cudaMemcpy(slots.ptr + stride, ssm_init.data(), stride * sizeof(float),
                                       cudaMemcpyHostToDevice));
                S16_CUDA_OK(cudaMemset(out.ptr, enabled ? 0xff : 0, out.count * sizeof(float)));
                S16_CUDA_OK(cudaMemset(saved.ptr, 0, saved.count * sizeof(float)));
                // No synchronization or state reset between A and B.
                for (size_t i = 0; i < parts.size(); ++i) {
                    const uint32_t first = i ? cut : 0u, count = parts[i].count;
                    const uint32_t wy = wy_end > first ? std::min(count, wy_end - first) : 0u;
                    const size_t off = size_t(first) * P;
                    if (wy) S16_CUDA_OK(s16::kernels::launch_kda_chunk64_sm121(
                        q.ptr + off, k.ptr + off, v.ptr + off, g.ptr + off, beta.ptr + first * H_loc,
                        slots.ptr, out.ptr + off, wy, H_loc, nullptr, scratch.ptr,
                        size_t(count) * 7168u * sizeof(float), metadata.ptr + i, saved.ptr + stride, 2u));
                    if (wy < count) S16_CUDA_OK(s16::kernels::launch_kda_linear_prefill(
                        q.ptr + off, k.ptr + off, v.ptr + off, g.ptr + off, beta.ptr + first * H_loc,
                        slots.ptr, out.ptr + off, count, H_loc, D, nullptr,
                        metadata.ptr + i, 1u, saved.ptr + stride, 2u, wy));
                }
                slots.download(final_slots);
            };
            run(false, ref_out, expected, wanted);
            run(true, output, snaps, got);
            S16_GPU_CHECK(std::memcmp(got.data(), wanted.data(), got.size() * sizeof(float)) == 0,
                          "dual KDA retains bitwise state across the split and leaves other slots untouched");
            output.download(got);
            ref_out.download(wanted);
            S16_GPU_CHECK(std::memcmp(got.data(), wanted.data(), got.size() * sizeof(float)) == 0,
                          "dual KDA matches all 3395 unsplit readouts bitwise");
            snaps.download(got);
            expected.download(wanted);
            S16_GPU_CHECK(std::memcmp(got.data(), wanted.data(), got.size() * sizeof(float)) == 0,
                          "dual KDA matches snapshots from A and B bitwise");
        }
    }

    // Compare a single packed launch to independent row ranges. Each
    // snapshot allocation also contains an untouched sentinel layer.
    auto verify_packed = [&](const std::vector<s16::PrefillSpan>& spans) {
        const size_t stride = ssm_init.size();
        std::vector<float> states(4u * stride, 0.0f);
        for (const auto& span : spans)
            std::copy(ssm_init.begin(), ssm_init.end(), states.begin() + span.slot * stride);
        DevBuf<s16::PrefillSpan> d_spans(spans);
        DevBuf<float> d_slots(states), d_ref(states), d_snaps(8u * stride), d_expected(8u * stride);
        DevBuf<float> d_packed_out(T_wy * P), d_ref_out(T_wy * P);
        S16_CUDA_OK(s16::kernels::launch_kda_linear_prefill(
            d_wq.ptr, d_wk.ptr, d_wv.ptr, d_wg.ptr, d_wb.ptr, d_slots.ptr, d_packed_out.ptr,
            T_wy, H_loc, D, nullptr, d_spans.ptr, static_cast<uint32_t>(spans.size()), d_snaps.ptr + stride, 2u));
        for (const auto& span : spans) {
            float* state = d_ref.ptr + span.slot * stride;
            uint32_t done = 0u;
            for (uint32_t i = 0; done < span.count; ++i) {
                const uint32_t snap = i < 3u ? span.snap_rows[i] : 0u;
                const uint32_t end = snap ? snap : span.count;
                const uint32_t row = span.first + done;
                S16_CUDA_OK(s16::kernels::launch_kda_linear_prefill(
                    d_wq.ptr + row * P, d_wk.ptr + row * P, d_wv.ptr + row * P, d_wg.ptr + row * P,
                    d_wb.ptr + row * H_loc, state, d_ref_out.ptr + row * P, end - done, H_loc, D, nullptr));
                if (snap) S16_CUDA_OK(cudaMemcpy(d_expected.ptr + (2u * span.snap_ids[i] + 1u) * stride,
                    state, stride * sizeof(float), cudaMemcpyDeviceToDevice));
                done = end;
            }
        }
        std::vector<float> got, expected;
        d_slots.download(got);
        d_ref.download(expected);
        S16_GPU_CHECK(got == expected, "KDA packed final states must match per-slot prefill");
        d_packed_out.download(got);
        d_ref_out.download(expected);
        S16_GPU_CHECK(got == expected, "KDA packed outputs must match per-slot prefill");
        d_snaps.download(got);
        d_expected.download(expected);
        S16_GPU_CHECK(got == expected, "KDA in-flight checkpoints must match exact prefix states");
    };
    verify_packed({{2u, 0u, 73u, {9u, 64u, 73u}, {1u, 3u, 0u}},
                   {0u, 73u, 77u, {64u}, {2u}}});
    verify_packed({{1u, 0u, 150u, {17u, 80u, 131u}, {3u, 0u, 1u}}});
    // Warm one- and two-token tails beside complete and partial tiles.
    verify_packed({{3u, 0u, 1u, {}, {}}, {1u, 1u, 2u, {}, {}},
                   {2u, 3u, 64u, {64u}, {2u}}, {0u, 67u, 83u, {64u}, {1u}}});

    /* 3D: FusedRMSNormGated */
    std::vector<s16::bf16_t> g_gate(W * P);
    std::vector<float>       o_norm_w(D);
    for (auto& v : g_gate)   v = s16::bf16_t::from_float(rand_uniform(rng, -2.0f, 2.0f));
    for (auto& v : o_norm_w) v = rand_uniform(rng, 0.5f, 1.5f);

    DevBuf<s16::bf16_t> d_ggate(g_gate), d_gnorm_out(W * P);
    DevBuf<float>       d_onw(o_norm_w);
    S16_CUDA_OK(s16::kernels::launch_kda_fused_rmsnorm_gated(
        d_tree_out.ptr, d_ggate.ptr, d_onw.ptr, d_gnorm_out.ptr,
        W, H_loc, D, S16_K31_RMS_NORM_EPS, nullptr));
    S16_CUDA_OK(cudaDeviceSynchronize());

    std::vector<s16::bf16_t> h_gnorm_out;
    d_gnorm_out.download(h_gnorm_out);
    float max_gnorm_diff = 0.0f;
    for (uint32_t rh = 0u; rh < W * H_loc; ++rh) {
        const float* xh = g_tree_out.data() + rh * D;
        float sq = 0.0f;
        for (uint32_t d = 0u; d < D; ++d) sq += xh[d] * xh[d];
        const float inv = 1.0f / std::sqrt(sq / static_cast<float>(D) + S16_K31_RMS_NORM_EPS);
        for (uint32_t d = 0u; d < D; ++d) {
            const float gv = g_gate[rh * D + d].to_float();
            const float ref_v = s16::bf16_t::from_float(
                xh[d] * inv * o_norm_w[d] / (1.0f + std::exp(-gv))).to_float();
            max_gnorm_diff = std::max(max_gnorm_diff, std::fabs(h_gnorm_out[rh * D + d].to_float() - ref_v));
        }
    }
    S16_GPU_CHECK(max_gnorm_diff <= 1e-2f, "KDA FusedRMSNormGated matches reference");
    // Compare both fused output modes to the original two launches. The
    // narrower case covers scale padding, a mixed NaN block and an all-NaN block.
    for (uint32_t dim : {D, 96u}) {
        const uint32_t width = H_loc * dim;
        const uint32_t stride = (width / 32u + 3u) & ~3u;
        if (dim != D) {
            g_gate[0] = s16::bf16_t::from_bits(0x7fc0u);
            std::fill_n(g_gate.begin() + 32, 32, s16::bf16_t::from_bits(0x7fc0u));
            d_ggate.upload(g_gate);
            S16_CUDA_OK(s16::kernels::launch_kda_fused_rmsnorm_gated(
                d_tree_out.ptr, d_ggate.ptr, d_onw.ptr, d_gnorm_out.ptr,
                W, H_loc, dim, S16_K31_RMS_NORM_EPS, nullptr));
            d_gnorm_out.download(h_gnorm_out);
        }
        DevBuf<s16::fp8_e4m3_t> ref_q(W * width);
        DevBuf<s16::ue8m0_t> ref_sc(W * stride);
        S16_CUDA_OK(s16::kernels::launch_quantize_bf16_weight_to_mxfp8_rowmajor(
            d_gnorm_out.ptr, ref_q.ptr, ref_sc.ptr, W, width, nullptr));
        std::vector<s16::fp8_e4m3_t> expected_q;
        std::vector<s16::ue8m0_t> expected_sc;
        ref_q.download(expected_q);
        ref_sc.download(expected_sc);
        for (bool keep_bf16 : {false, true}) {
            DevBuf<s16::bf16_t> bf(W * width);
            DevBuf<s16::fp8_e4m3_t> mx(W * width);
            DevBuf<s16::ue8m0_t> sc(W * stride);
            S16_CUDA_OK(s16::kernels::launch_kda_fused_rmsnorm_gated(
                d_tree_out.ptr, d_ggate.ptr, d_onw.ptr, keep_bf16 ? bf.ptr : nullptr,
                W, H_loc, dim, S16_K31_RMS_NORM_EPS, nullptr, mx.ptr, sc.ptr));
            std::vector<s16::fp8_e4m3_t> got_q;
            std::vector<s16::ue8m0_t> got_sc;
            mx.download(got_q);
            sc.download(got_sc);
            S16_GPU_CHECK(got_q == expected_q && got_sc == expected_sc,
                          "KDA gated RMSNorm MXFP8 and padded scales match standalone quantization");
            if (keep_bf16) {
                std::vector<s16::bf16_t> got_bf;
                bf.download(got_bf);
                S16_GPU_CHECK(std::equal(got_bf.begin(), got_bf.end(), h_gnorm_out.begin()),
                              "KDA gated RMSNorm retains the BF16 output when emitting MXFP8");
            }
        }
    }
    std::printf("  [PASS] KDA (Conv+Gate=%.2e, TreeVerify=%.2e, Commit=%.2e, ChunkWY=%.2e)\n",
                max_conv_diff, max_tree_diff, max_comm_diff, max_wy_diff);
}

void check_local_mla(const s16::bf16_t* queries, const s16::MlaFp8TokenEntry* pool,
                     const int32_t* indices, uint32_t rows, uint32_t topk,
                     const s16::bf16_t* expected, bool packed_decode) {
    constexpr uint32_t ways = 8u, heads = 6u, rank = 512u, guard = 16u;
    const size_t q_stride = rows * heads * (rank + 64u), out_stride = rows * heads * rank;
    const auto sentinel = s16::bf16_t::from_bits(0x7fc1u);
    std::vector<s16::bf16_t> result(ways * (out_stride + guard), sentinel);
    DevBuf<s16::bf16_t> output(result);
    for (uint32_t way = 0; way < ways; ++way) {
        S16_CUDA_OK(s16::kernels::launch_local_sparse_mla_bf16(
            queries + way * q_stride, pool, indices, output.ptr + way * (out_stride + guard),
            rows, topk, nullptr, packed_decode));
    }
    output.download(result);
    for (uint32_t way = 0; way < ways; ++way) {
        auto* got = result.data() + way * (out_stride + guard);
        S16_GPU_CHECK(std::memcmp(got, expected + way * out_stride, out_stride * sizeof(*got)) == 0,
                      "replica sparse MLA matches the BF16 owner on every way");
        for (uint32_t i = 0; i < guard; ++i)
            S16_GPU_CHECK(got[out_stride + i].bits == sentinel.bits, "masked heads leave guard bytes intact");
    }
}

// An exactly widened finite BF16 query makes every Q residual zero in
// the FP32 kernel. Exercise direct output and two different split merges.
void test_owner_mla_finite_bf16_queries(const s16::MlaFp8TokenEntry* pool) {
    constexpr uint32_t ways = 8u, heads = 6u, rows = 2u, rank = 512u;
    constexpr size_t n = ways * heads * rows;
    std::vector<s16::bf16_t> q(n * (rank + 64u));
    std::vector<float> expanded(q.size());
    uint64_t rng = 0xbf160121u;
    constexpr uint16_t edges[] = {0x0000, 0x8000, 0x0001, 0x807f, 0x0080, 0x8080};
    for (size_t i = 0; i < q.size(); ++i) {
        q[i] = i % 32u < 6u ? s16::bf16_t::from_bits(edges[i % 32u])
                            : s16::bf16_t::from_float(rand_uniform(rng, -0.5f, 0.5f));
        expanded[i] = q[i].to_float();
    }
    DevBuf<s16::bf16_t> wire(q), got(n * rank);
    DevBuf<float> full(expanded), ref(n * rank);
    for (uint32_t topk : {1u, 16u, 17u, 129u}) {
        std::vector<int32_t> indices(rows * topk);
        std::iota(indices.begin(), indices.end(), 0);
        if (topk == 1u) indices.back() = -1;
        DevBuf<int32_t> ids(indices);
        S16_CUDA_OK(s16::kernels::launch_owner_sparse_mla(
            full.ptr, pool, ids.ptr, ref.ptr, ways, rows, heads, rank, 128u, 64u, topk, nullptr));
        S16_CUDA_OK(s16::kernels::launch_owner_sparse_mla_bf16(
            wire.ptr, pool, ids.ptr, got.ptr, rows, topk, nullptr, true));
        std::vector<float> latent;
        std::vector<s16::bf16_t> result, expected(n * rank);
        ref.download(latent);
        got.download(result);
        std::transform(latent.begin(), latent.end(), expected.begin(), s16::bf16_t::from_float);
        S16_GPU_CHECK(std::memcmp(result.data(), expected.data(), n * rank * sizeof(s16::bf16_t)) == 0,
                      "finite BF16 Q gives byte-identical MLA with and without Q residuals");
        check_local_mla(wire.ptr, pool, ids.ptr, rows, topk, result.data(), true);
    }
}

void test_dsa_radix11_gpu() {
    using namespace s16;
    using namespace s16::kernels;
    for (const uint32_t stride : {4096u, 65537u, 1048576u}) {
        for (const bool paged : {false, true}) {
            const test::DsaRadixCases data(stride, paged);
            DevBuf<float> scores(data.scores);
            DevBuf<int32_t> pos(data.query_pos);
            DevBuf<WireRowMeta> rows(data.rows);
            DevBuf<uint32_t> lengths(data.lengths), pages(data.pages);
            const DsaPagedBatch batch = paged ?
                DsaPagedBatch{rows.ptr, lengths.ptr, nullptr, data.page_count, data.offset} : DsaPagedBatch{};
            const std::vector<int32_t> blank(data.expected.size(), data.untouched);
            DevBuf<int32_t> legacy(blank), radix(blank);
            const size_t words = dsa_radix11_scratch_bytes(data.size(), stride) / sizeof(uint32_t);
            constexpr uint32_t guard = 0xabcdef98u;
            DevBuf<uint32_t> scratch(std::vector<uint32_t>(words + 2u, guard));
            S16_CUDA_OK(launch_dsa_topk2048(scores.ptr, paged ? nullptr : pos.ptr, legacy.ptr,
                data.size(), stride, data.k, paged ? pages.ptr : nullptr, batch, nullptr));
            S16_CUDA_OK(launch_dsa_topk2048(scores.ptr, paged ? nullptr : pos.ptr, radix.ptr,
                data.size(), stride, data.k, paged ? pages.ptr : nullptr, batch, nullptr, scratch.ptr + 1u));
            std::vector<int32_t> old, got;
            legacy.download(old);
            radix.download(got);
            S16_GPU_CHECK(old == data.expected, "legacy radix agrees with full-bit chronological oracle");
            S16_GPU_CHECK(std::memcmp(got.data(), old.data(), got.size() * sizeof(int32_t)) == 0,
                          "parallel 11/11/10 and legacy DSA winners are bit-identical through 1M");
            std::vector<uint32_t> check;
            scratch.download(check);
            S16_GPU_CHECK(check.front() == guard && check.back() == guard &&
                          data.check_pivots(check.data() + 1u),
                          "radix11 early exit, compact and full-depth paths respect scratch bounds");
            const size_t row_words = dsa_radix11_row_words(stride);
            for (uint32_t q = 0u; q < data.size(); ++q) {
                if (data.lengths[data.offset + q] > data.k) continue;
                const uint32_t* row = check.data() + 1u + q * row_words;
                S16_GPU_CHECK(std::all_of(row, row + row_words, [](uint32_t v) { return v == guard; }),
                              "mixed-length radix11 leaves short-row scratch untouched");
            }
        }
    }
}

/* 4. Strict-NoPE DsaIndexer (LayerNorm(128), MQA m16n8k32 FP8 ReLU, Radix Top-2048) & Sparse-MLA Split-K=8 */
void test_04_strict_nope_dsa_indexer_and_sparse_mla_splitk8(bool profile = false) {
    test_dsa_radix11_gpu();
    uint64_t rng = 0xD5A2048121ULL;
    const uint32_t T_q    = 2u;
    const uint32_t L_kv   = 2560u; /* > 2048: exercises full MQA m16n8k32 scorer + exact Radix Top-2048! */
    const uint32_t H_idx  = S16_K31_DSA_INDEX_NUM_HEADS; /* 32 */
    const uint32_t D_idx  = S16_K31_DSA_INDEX_HEAD_DIM;  /* 128 */
    const uint32_t TopK   = S16_K31_DSA_INDEX_TOPK;      /* 2048 */

    std::vector<s16::bf16_t> q_idx(T_q * H_idx * D_idx);
    std::vector<s16::bf16_t> k_raw(T_q * D_idx);
    std::vector<s16::bf16_t> w_raw(T_q * H_idx);
    std::vector<float>       kn_gamma(D_idx), kn_beta(D_idx);
    for (auto& v : q_idx)    v = s16::bf16_t::from_float(rand_uniform(rng, -1.5f, 1.5f));
    for (auto& v : k_raw)    v = s16::bf16_t::from_float(rand_uniform(rng, -1.5f, 1.5f));
    for (auto& v : w_raw)    v = s16::bf16_t::from_float(rand_uniform(rng, 0.2f, 1.4f));
    for (auto& v : kn_gamma) v = rand_uniform(rng, 0.6f, 1.4f);
    for (auto& v : kn_beta)  v = rand_uniform(rng, -0.3f, 0.3f);

    /* Populate existing L_kv - T_q DsaIndexKTokenEntry entries and write last T_q via LayerNorm(128) */
    std::vector<s16::DsaIndexKTokenEntry> k_pool(L_kv);
    for (uint32_t s = 0u; s < L_kv - T_q; ++s) {
        float row[128], amax = 0.0f;
        for (uint32_t d = 0u; d < D_idx; ++d) {
            row[d] = rand_uniform(rng, -2.0f, 2.0f);
            amax   = std::max(amax, std::fabs(row[d]));
        }
        const float sc = (amax > 0.0f) ? (amax / s16::fp8_e4m3_t::kMaxFinite) : 1.0f;
        k_pool[s].k_idx_scale = sc;
        for (uint32_t d = 0u; d < D_idx; ++d) {
            k_pool[s].k_idx[d] = s16::fp8_e4m3_t::from_float_sat(row[d] / sc);
        }
    }
    const std::vector<int32_t> write_slots = {static_cast<int32_t>(L_kv - 2u),
                                              static_cast<int32_t>(L_kv - 1u)};
    const std::vector<int32_t> q_abs_pos   = {static_cast<int32_t>(L_kv - 2u),
                                              static_cast<int32_t>(L_kv - 1u)};

    DevBuf<s16::bf16_t>              d_qidx(q_idx), d_kraw(k_raw), d_wraw(w_raw);
    DevBuf<float>                    d_gamma(kn_gamma), d_beta(kn_beta);
    DevBuf<s16::DsaIndexKTokenEntry> d_kpool(k_pool);
    DevBuf<int32_t>                  d_wslots(write_slots), d_qpos(q_abs_pos);
    DevBuf<float>                    d_scores(static_cast<size_t>(T_q) * L_kv);
    DevBuf<int32_t>                  d_topk(static_cast<size_t>(T_q) * TopK);

    S16_CUDA_OK(s16::kernels::launch_dsa_indexer_strict_nope(
        d_qidx.ptr, d_kraw.ptr, d_wraw.ptr, d_gamma.ptr, d_beta.ptr,
        d_kpool.ptr, d_wslots.ptr, nullptr, d_qpos.ptr,
        d_scores.ptr, d_topk.ptr,
        T_q, L_kv, H_idx, D_idx, TopK, S16_K31_DSA_LAYERNORM_EPS, nullptr));
    S16_CUDA_OK(cudaDeviceSynchronize());

    /* Verify LayerNorm(128) + FP8 132B write against s16::cpu_ref::layernorm_f32 */
    std::vector<s16::DsaIndexKTokenEntry> g_kpool;
    std::vector<float>                    g_scores;
    std::vector<int32_t>                  g_topk;
    d_kpool.download(g_kpool);
    d_scores.download(g_scores);
    d_topk.download(g_topk);

    for (uint32_t q = 0u; q < T_q; ++q) {
        float x_in[128], ln_out[128];
        for (uint32_t d = 0u; d < D_idx; ++d) x_in[d] = k_raw[q * D_idx + d].to_float();
        s16::cpu_ref::layernorm_f32(x_in, kn_gamma.data(), kn_beta.data(), ln_out, 1u, D_idx,
                                    S16_K31_DSA_LAYERNORM_EPS);
        float amax = 0.0f;
        for (uint32_t d = 0u; d < D_idx; ++d) amax = std::max(amax, std::fabs(ln_out[d]));
        const float exp_sc = (amax > 0.0f) ? (amax / s16::fp8_e4m3_t::kMaxFinite) : 1.0f;
        const auto& ge = g_kpool[static_cast<size_t>(write_slots[q])];
        S16_GPU_CHECK(std::fabs(ge.k_idx_scale - exp_sc) <= 1e-6f, "DSA LayerNorm(128) FP32 scale match");
    }

    /* Verify MQA m16n8k32.e4m3.e4m3 ReLU scores & Top-2048 overlap (>= 99.9% set recall!) */
    const float gate_sc = 1.0f / std::sqrt(static_cast<float>(D_idx * H_idx));
    float max_mqa_score_diff = 0.0f;
    for (uint32_t q = 0u; q < T_q; ++q) {
        std::vector<float> ref_sc(L_kv, -std::numeric_limits<float>::infinity());
        /* Quantize q per head identically to kernel */
        uint8_t q_f8[32][128]{};
        float   q_s[32]{};
        for (uint32_t h = 0u; h < H_idx; ++h) {
            float am = 0.0f;
            for (uint32_t d = 0u; d < D_idx; ++d) {
                am = std::max(am, std::fabs(q_idx[(q * H_idx + h) * D_idx + d].to_float()));
            }
            q_s[h] = (am > 0.0f) ? (am / s16::fp8_e4m3_t::kMaxFinite) : 1.0f;
            for (uint32_t d = 0u; d < D_idx; ++d) {
                q_f8[h][d] = s16::fp8_e4m3_t::from_float_sat(
                    q_idx[(q * H_idx + h) * D_idx + d].to_float() / q_s[h]).bits;
            }
        }
        for (uint32_t s = 0u; s <= static_cast<uint32_t>(q_abs_pos[q]); ++s) {
            float tot = 0.0f;
            for (uint32_t h = 0u; h < H_idx; ++h) {
                float dot = 0.0f;
                for (uint32_t d = 0u; d < D_idx; ++d) {
                    dot += s16::fp8_e4m3_t::from_bits(q_f8[h][d]).to_float() *
                           g_kpool[s].k_idx[d].to_float();
                }
                const float wh = w_raw[q * H_idx + h].to_float() * gate_sc;
                tot += wh * std::max(0.0f, dot * q_s[h] * g_kpool[s].k_idx_scale);
            }
            ref_sc[s] = tot;
            max_mqa_score_diff = std::max(max_mqa_score_diff, std::fabs(g_scores[q * L_kv + s] - tot));
        }

        /* Verify all 2048 selected indices are unique, valid causal indices, and match Top-2048 threshold */
        std::vector<float> sorted_sc(ref_sc.begin(), ref_sc.begin() + q_abs_pos[q] + 1);
        std::sort(sorted_sc.begin(), sorted_sc.end(), std::greater<float>());
        const float cutoff = sorted_sc[TopK - 1u];

        std::vector<uint8_t> seen(L_kv, 0u);
        for (uint32_t k = 0u; k < TopK; ++k) {
            const int32_t idx = g_topk[q * TopK + k];
            S16_GPU_CHECK(idx >= 0 && idx <= q_abs_pos[q] && seen[static_cast<size_t>(idx)] == 0u,
                          "Radix Top-2048 index must be unique and causally valid");
            seen[static_cast<size_t>(idx)] = 1u;
            S16_GPU_CHECK(g_scores[q * L_kv + static_cast<size_t>(idx)] + 1e-4f >= cutoff,
                          "Radix Top-2048 selected score meets exact Top-2048 cutoff");
        }
    }
    S16_GPU_CHECK(max_mqa_score_diff <= 1e-4f, "DSA m16n8k32.e4m3.e4m3 MQA ReLU scores match CPU oracle");

    // Reuse the exact same cache bytes, including the two freshly written
    // keys. Poison both output planes on every run to catch missed stores.
    for (uint32_t strip : {8u, 16u, 32u}) {
        S16_CUDA_OK(cudaMemset(d_scores.ptr, 0xff, g_scores.size() * sizeof(float)));
        S16_CUDA_OK(cudaMemset(d_topk.ptr, 0xff, g_topk.size() * sizeof(int32_t)));
        S16_CUDA_OK(s16::kernels::launch_dsa_indexer_strict_nope(
            d_qidx.ptr, nullptr, d_wraw.ptr, nullptr, nullptr,
            d_kpool.ptr, nullptr, nullptr, d_qpos.ptr, d_scores.ptr, d_topk.ptr,
            T_q, L_kv, H_idx, D_idx, TopK, S16_K31_DSA_LAYERNORM_EPS, nullptr, strip));
        std::vector<float> scores;
        std::vector<int32_t> ids;
        d_scores.download(scores);
        d_topk.download(ids);
        S16_GPU_CHECK(std::memcmp(scores.data(), g_scores.data(), g_scores.size() * sizeof(float)) == 0 &&
                      scores[L_kv - 1u] == -INFINITY && ids == g_topk,
                      "Q8 and legacy scores, masked suffix and indices match bitwise");
    }

    {
        // The first group shares a slot. The second one straddles a slot
        // boundary, contains a bypass row, and has fewer than eight queries.
        constexpr uint32_t n = 13u, first = 2u, pages = L_kv / 64u;
        std::vector<s16::WireRowMeta> meta(first + n);
        std::vector<uint32_t> lengths(first + n), table(2u * pages);
        for (uint32_t q = 0; q < n; ++q) {
            lengths[first + q] = q == 9u ? 0u : 2049u + 39u * q;
            meta[first + q] = {int32_t(q >= 10u), int32_t(lengths[first + q]) - 1, 0, -1};
        }
        std::iota(table.begin(), table.begin() + pages, 0u);
        std::iota(table.rbegin(), table.rbegin() + pages, 0u);
        std::vector<s16::bf16_t> query(n * H_idx * D_idx), gates(n * H_idx);
        uint64_t seed = 0xa83d5au;
        for (auto& v : query) v = s16::bf16_t::from_float(rand_uniform(seed, -1.5f, 1.5f));
        for (auto& v : gates) v = s16::bf16_t::from_float(rand_uniform(seed, -1.5f, 1.5f));
        DevBuf<s16::WireRowMeta> d_meta(meta);
        DevBuf<uint32_t> d_lengths(lengths), d_table(table);
        DevBuf<s16::bf16_t> d_query(query), d_gates(gates);
        DevBuf<float> scores(n * L_kv);
        DevBuf<int32_t> ids(n * TopK);
        DevBuf<uint32_t> scratch(s16::kernels::dsa_radix11_scratch_bytes(n, L_kv) / sizeof(uint32_t));
        std::vector<float> expected, got;
        std::vector<int32_t> expected_ids, got_ids;
        const auto run = [&](uint32_t strip, bool radix) {
            S16_CUDA_OK(cudaMemset(scores.ptr, 0xff, n * L_kv * sizeof(float)));
            S16_CUDA_OK(cudaMemset(ids.ptr, 0xff, n * TopK * sizeof(int32_t)));
            const s16::kernels::DsaPagedBatch batch{d_meta.ptr, d_lengths.ptr, nullptr, pages, first, strip};
            S16_CUDA_OK(s16::kernels::launch_dsa_paged_batch(
                d_query.ptr, d_gates.ptr, d_kpool.ptr, d_table.ptr, batch, scores.ptr, ids.ptr,
                n, L_kv, H_idx, D_idx, TopK, nullptr, radix ? scratch.ptr : nullptr));
            scores.download(got);
            ids.download(got_ids);
        };
        run(0u, false);
        expected = got;
        expected_ids = got_ids;
        S16_GPU_CHECK(std::all_of(expected_ids.begin() + 9u * TopK, expected_ids.begin() + 10u * TopK,
                                  [](int32_t id) { return id == -1; }), "DSA preserves bypass rows");
        for (uint32_t strip : {8u, 16u, 32u}) for (bool radix : {false, true}) {
            run(strip, radix);
            S16_GPU_CHECK(std::memcmp(expected.data(), got.data(), expected.size() * sizeof(float)) == 0 &&
                          got_ids == expected_ids, "Q8 and radix11 preserve mixed-slot DSA scores and physical IDs");
        }
    }

    /* A tile beginning mid-tree must follow absolute parents through its
     * earlier rows. Query 0 sees {0..6, 8}, excluding the sibling at 7.
     * Query 1 sees another slot's page with tied scores. Query 2 already
     * has a short-path answer and must not be touched by the paged scan. */
    {
        constexpr uint32_t N = 3u, K = 4u, stride = 8u;
        const std::vector<s16::WireRowMeta> rows = {
            {0, 6, 0, -1}, {0, 7, 0, 0}, {0, 8, 0, 0}, {1, 6, 0, -1}, {2, 1, 0, -1}};
        DevBuf<s16::WireRowMeta> d_rows(rows);
        DevBuf<uint32_t> d_lens(std::vector<uint32_t>{7, 8, 8, 7, 0});
        DevBuf<uint32_t> d_bases(std::vector<uint32_t>{6, 6, 1});
        DevBuf<uint32_t> d_pt(std::vector<uint32_t>{1, 0, 2});
        std::vector<s16::DsaIndexKTokenEntry> keys(3 * s16::kKvPageTokens);
        for (uint32_t i = 0; i < keys.size(); ++i) {
            keys[i].k_idx[0] = s16::fp8_e4m3_t::from_float_sat(1.0f);
            keys[i].k_idx_scale = (i < 64u) ? 1.0f : (1.0f + 1e-6f * static_cast<float>(i));
        }
        DevBuf<s16::DsaIndexKTokenEntry> d_keys(keys);
        DevBuf<s16::bf16_t> d_query(std::vector<s16::bf16_t>(N * H_idx * D_idx, s16::bf16_t::from_float(1.0f)));
        DevBuf<s16::bf16_t> d_gates(std::vector<s16::bf16_t>(N * H_idx, s16::bf16_t::from_float(1.0f)));
        DevBuf<int32_t> d_selected(std::vector<int32_t>(N * K, -7));
        DevBuf<float> d_score(N * stride);
        const s16::kernels::DsaPagedBatch batch{d_rows.ptr, d_lens.ptr, d_bases.ptr, 1u, 2u};
        S16_CUDA_OK(s16::kernels::launch_dsa_paged_batch(
            d_query.ptr, d_gates.ptr, d_keys.ptr, d_pt.ptr, batch, d_score.ptr,
            d_selected.ptr, N, stride, H_idx, D_idx, K, nullptr));
        std::vector<int32_t> got;
        d_selected.download(got);
        const std::vector<int32_t> want{68, 69, 70, 72, 0, 1, 2, 3, -7, -7, -7, -7};
        S16_GPU_CHECK(got == want, "DSA paged batch, exact cutoff, tree and tie order");

        // A packed prefill carries parent links for the conv stage, but
        // every visible KV index is already a contiguous logical position.
        auto linear = rows;
        linear[0] = {0, 5, 0, -1};
        linear[1] = {0, 6, 0, 0};
        linear[2] = {0, 7, 0, 1};
        DevBuf<s16::WireRowMeta> d_linear(linear);
        const s16::kernels::DsaPagedBatch prefill{d_linear.ptr, d_lens.ptr, nullptr, 1u, 2u};
        S16_CUDA_OK(s16::kernels::launch_dsa_paged_batch(
            d_query.ptr, d_gates.ptr, d_keys.ptr, d_pt.ptr, prefill, d_score.ptr,
            d_selected.ptr, N, stride, H_idx, D_idx, K, nullptr));
        d_selected.download(got);
        const std::vector<int32_t> contiguous{68, 69, 70, 71, 0, 1, 2, 3, -7, -7, -7, -7};
        S16_GPU_CHECK(got == contiguous, "DSA packed prefill keeps every contiguous prefix key");
    }

    // Cross the real short/long boundary on a fork. Monotonically
    // increasing scores make a leaked sibling beat almost every prefix
    // token. Reverse the page order so raw positions cannot pass as IDs.
    {
        constexpr uint32_t n = 24u, prefix = 2047u, pages = 33u, stride = 4096u;
        std::vector<s16::WireRowMeta> rows(n);
        std::vector<uint32_t> lens(n), table(pages);
        for (uint32_t i = 0; i < n; ++i) {
            const int32_t parent = !i ? -1 : i == 16u ? 2 : i == 23u ? 16 : 0;
            rows[i] = {0, static_cast<int32_t>(prefix + i), 0, parent};
            lens[i] = parent < 0 ? prefix + 1u : lens[parent] + 1u;
        }
        lens[0] = 0; // Short-path output must survive both pack and select.
        std::iota(table.rbegin(), table.rend(), 0u);
        auto physical = [&](uint32_t i) { return table[i / 64u] * 64u + i % 64u; };
        std::vector<s16::DsaIndexKTokenEntry> keys(pages * 64u);
        for (uint32_t i = 0; i < keys.size(); ++i) {
            auto& key = keys[physical(i)];
            key.k_idx[0] = s16::fp8_e4m3_t::from_float_sat(1.f);
            key.k_idx_scale = static_cast<float>(i + 1u);
        }
        DevBuf<s16::WireRowMeta> meta(rows);
        DevBuf<uint32_t> lengths(lens), bases(std::vector<uint32_t>{prefix}), pt(table);
        DevBuf<s16::DsaIndexKTokenEntry> pool(keys);
        DevBuf<s16::bf16_t> queries(std::vector<s16::bf16_t>(n * H_idx * D_idx, s16::bf16_t::from_float(1.f)));
        DevBuf<s16::bf16_t> gates(std::vector<s16::bf16_t>(n * H_idx, s16::bf16_t::from_float(1.f)));
        DevBuf<int32_t> selected(std::vector<int32_t>(n * TopK, -7));
        DevBuf<float> scores(n * stride);
        auto scan = [&](uint32_t first, uint32_t strip = 0u) {
            const s16::kernels::DsaPagedBatch batch{meta.ptr, lengths.ptr, bases.ptr, pages, first, strip};
            S16_CUDA_OK(s16::kernels::launch_dsa_paged_batch(
                queries.ptr + first * H_idx * D_idx, gates.ptr + first * H_idx, pool.ptr, pt.ptr,
                batch, scores.ptr, selected.ptr, n - first, stride, H_idx, D_idx, TopK, nullptr));
        };
        scan(0);
        std::vector<int32_t> ids;
        std::vector<float> packed_scores, single_scores;
        selected.download(ids);
        scores.download(packed_scores);
        S16_GPU_CHECK(std::all_of(ids.begin(), ids.begin() + TopK, [](int32_t x) { return x == -7; }),
                      "2048-token root retains its short selection");
        std::vector<int32_t> want;
        for (uint32_t i = lens.back() - TopK; i < prefix; ++i) want.push_back(physical(i));
        for (uint32_t i : {0u, 2u, 16u, 23u}) want.push_back(physical(prefix + i));
        S16_GPU_CHECK(std::equal(want.begin(), want.end(), ids.end() - TopK),
                      "long DSA emits only the accepted branch in chronological order");
        scan(n - 1u);
        selected.download(ids);
        scores.download(single_scores);
        S16_GPU_CHECK(std::equal(want.begin(), want.end(), ids.begin()) &&
                      std::memcmp(single_scores.data(), packed_scores.data() + (n - 1u) * stride,
                                  lens.back() * sizeof(float)) == 0,
                      "one-row DSA tile and full W=24 tree agree on scores and addresses");
        S16_CUDA_OK(cudaMemset(scores.ptr, 0xff, stride * sizeof(float)));
        S16_CUDA_OK(cudaMemset(selected.ptr, 0xff, TopK * sizeof(int32_t)));
        scan(n - 1u, 16u);
        selected.download(ids);
        scores.download(single_scores);
        S16_GPU_CHECK(std::equal(want.begin(), want.end(), ids.begin()) &&
                      std::memcmp(single_scores.data(), packed_scores.data() + (n - 1u) * stride,
                                  lens.back() * sizeof(float)) == 0,
                      "Q8 request preserves tree suffix lookup via fallback");
    }

    /* 4B: Matrix-Absorbed Strict-NoPE Sparse-MLA Split-K=8 (656B fp8_ds_mla + sigmoid(g_proj)) */
    const uint32_t H_loc = 6u; /* 96 MLA heads / 16 GPUs */
    const uint32_t R_kv  = S16_K31_KV_LORA_RANK;     /* 512 */
    const uint32_t D_no  = S16_K31_QK_NOPE_HEAD_DIM; /* 128 */
    const uint32_t D_pe  = S16_K31_QK_ROPE_HEAD_DIM; /* 64 */
    const uint32_t D_v   = S16_K31_V_HEAD_DIM;       /* 128 */
    const uint32_t D_qk  = D_no + D_pe;              /* 192 */
    const uint32_t D_kva = R_kv + D_pe;              /* 576 */

    std::vector<s16::bf16_t> q_nope_pe(T_q * H_loc * D_qk);
    std::vector<s16::bf16_t> kv_a_raw(T_q * D_kva);
    std::vector<s16::bf16_t> kv_a_ln(R_kv);
    std::vector<s16::bf16_t> w_kc(H_loc * D_no * R_kv);
    std::vector<s16::bf16_t> w_vc(H_loc * D_v * R_kv);
    std::vector<s16::bf16_t> g_out(T_q * H_loc * D_v);

    for (auto& v : q_nope_pe) v = s16::bf16_t::from_float(rand_uniform(rng, -0.8f, 0.8f));
    for (auto& v : kv_a_raw)  v = s16::bf16_t::from_float(rand_uniform(rng, -1.0f, 1.0f));
    for (auto& v : kv_a_ln)   v = s16::bf16_t::from_float(rand_uniform(rng, 0.6f, 1.4f));
    for (auto& v : w_kc)      v = s16::bf16_t::from_float(rand_uniform(rng, -0.2f, 0.2f));
    for (auto& v : w_vc)      v = s16::bf16_t::from_float(rand_uniform(rng, -0.2f, 0.2f));
    for (auto& v : g_out)     v = s16::bf16_t::from_float(rand_uniform(rng, -1.5f, 1.5f));

    std::vector<s16::MlaFp8TokenEntry> mla_pool(L_kv);
    for (uint32_t s = 0u; s < L_kv - T_q; ++s) {
        for (uint32_t b = 0u; b < 4u; ++b) {
            float blk[128], am = 0.0f;
            for (uint32_t i = 0u; i < 128u; ++i) {
                blk[i] = rand_uniform(rng, -1.5f, 1.5f);
                am     = std::max(am, std::fabs(blk[i]));
            }
            const float sc = (am > 0.0f) ? (am / s16::fp8_e4m3_t::kMaxFinite) : 1.0f;
            mla_pool[s].c_kv_scales[b] = sc;
            for (uint32_t i = 0u; i < 128u; ++i) {
                mla_pool[s].c_kv[b * 128u + i] = s16::fp8_e4m3_t::from_float_sat(blk[i] / sc);
            }
        }
        for (uint32_t d = 0u; d < D_pe; ++d) {
            mla_pool[s].k_pe[d] = s16::bf16_t::from_float(rand_uniform(rng, -0.8f, 0.8f));
        }
    }

    DevBuf<s16::bf16_t>           d_qnp(q_nope_pe), d_kva(kv_a_raw), d_kvaln(kv_a_ln);
    DevBuf<s16::bf16_t>           d_wkc(w_kc), d_wvc(w_vc), d_gout(g_out);
    DevBuf<s16::MlaFp8TokenEntry> d_mlapool(mla_pool);
    DevBuf<float>                 d_splitk(static_cast<size_t>(T_q) * H_loc * s16::kernels::kMlaSplitK * (R_kv + 2u));
    DevBuf<s16::bf16_t>           d_mla_out(T_q * H_loc * D_v);

    S16_CUDA_OK(s16::kernels::launch_sparse_mla_strict_nope_decode(
        d_qnp.ptr, d_kva.ptr, d_kvaln.ptr, d_wkc.ptr, d_wvc.ptr, d_gout.ptr,
        d_mlapool.ptr, d_wslots.ptr, d_topk.ptr, d_qpos.ptr,
        d_splitk.ptr, d_mla_out.ptr,
        T_q, H_loc, R_kv, D_no, D_pe, D_v, TopK, S16_K31_RMS_NORM_EPS, nullptr));
    S16_CUDA_OK(cudaDeviceSynchronize());

    std::vector<s16::MlaFp8TokenEntry> g_mlapool;
    std::vector<s16::bf16_t>           g_mla_out;
    d_mlapool.download(g_mlapool);
    d_mla_out.download(g_mla_out);

    /* Exact CPU reference for absorbed Strict-NoPE Sparse-MLA over the same 2048 selected KV tokens */
    const float s_mla = 1.0f / std::sqrt(static_cast<float>(D_qk));
    std::vector<float> owner_queries(T_q * H_loc * D_kva);
    std::vector<float> owner_expected(T_q * H_loc * R_kv);
    std::vector<float> owner_projected(T_q * H_loc * D_v);
    float max_mla_diff = 0.0f;
    for (uint32_t q = 0u; q < T_q; ++q) {
        for (uint32_t h = 0u; h < H_loc; ++h) {
            const s16::bf16_t* qh = q_nope_pe.data() + (q * H_loc + h) * D_qk;
            const s16::bf16_t* kc = w_kc.data() + static_cast<size_t>(h) * D_no * R_kv;
            std::vector<float> q_abs(D_kva, 0.0f);
            for (uint32_t c = 0u; c < R_kv; ++c) {
                float acc = 0.0f;
                for (uint32_t d = 0u; d < D_no; ++d) {
                    acc += qh[d].to_float() * kc[static_cast<size_t>(d) * R_kv + c].to_float();
                }
                q_abs[c] = acc;
            }
            for (uint32_t c = 0u; c < D_pe; ++c) q_abs[R_kv + c] = qh[D_no + c].to_float();

            std::vector<float> logits(TopK, -std::numeric_limits<float>::infinity());
            float m_max = -std::numeric_limits<float>::infinity();
            for (uint32_t ki = 0u; ki < TopK; ++ki) {
                const int32_t kv_i = g_topk[q * TopK + ki];
                if (kv_i < 0 || kv_i > q_abs_pos[q]) continue;
                const auto& ke = g_mlapool[static_cast<size_t>(kv_i)];
                float dot = 0.0f;
                for (uint32_t c = 0u; c < R_kv; ++c) {
                    dot += q_abs[c] * (ke.c_kv[c].to_float() * ke.c_kv_scales[c >> 7u]);
                }
                for (uint32_t c = 0u; c < D_pe; ++c) {
                    dot += q_abs[R_kv + c] * ke.k_pe[c].to_float();
                }
                logits[ki] = dot * s_mla;
                m_max      = std::max(m_max, logits[ki]);
            }
            float l_sum = 0.0f;
            std::vector<float> merged(R_kv, 0.0f);
            for (uint32_t ki = 0u; ki < TopK; ++ki) {
                if (!std::isfinite(logits[ki])) continue;
                const float p = std::exp(logits[ki] - m_max);
                l_sum += p;
                const auto& ke = g_mlapool[static_cast<size_t>(g_topk[q * TopK + ki])];
                for (uint32_t c = 0u; c < R_kv; ++c) {
                    merged[c] += p * (ke.c_kv[c].to_float() * ke.c_kv_scales[c >> 7u]);
                }
            }
            for (float& mv : merged) mv /= l_sum;
            std::copy(q_abs.begin(), q_abs.end(), owner_queries.begin() + (q * H_loc + h) * D_kva);
            std::copy(merged.begin(), merged.end(), owner_expected.begin() + (q * H_loc + h) * R_kv);

            const s16::bf16_t* vc = w_vc.data() + static_cast<size_t>(h) * D_v * R_kv;
            for (uint32_t dv = 0u; dv < D_v; ++dv) {
                float u_val = 0.0f;
                for (uint32_t c = 0u; c < R_kv; ++c) {
                    u_val += merged[c] * vc[static_cast<size_t>(dv) * R_kv + c].to_float();
                }
                const size_t o_idx = (q * H_loc + h) * D_v + dv;
                const float gate   = 1.0f / (1.0f + std::exp(-g_out[o_idx].to_float()));
                const float ref_b  = s16::bf16_t::from_float(u_val * gate).to_float();
                owner_projected[o_idx] = ref_b;
                max_mla_diff = std::max(max_mla_diff, std::fabs(g_mla_out[o_idx].to_float() - ref_b));
            }
        }
    }
    {
        std::vector<s16::bf16_t> kvb(w_kc.size() + w_vc.size());
        for (uint32_t h = 0; h < H_loc; ++h) {
            auto* dst = kvb.data() + h * (D_no + D_v) * R_kv;
            std::copy_n(w_kc.data() + h * D_no * R_kv, D_no * R_kv, dst);
            std::copy_n(w_vc.data() + h * D_v * R_kv, D_v * R_kv, dst + D_no * R_kv);
        }
        DevBuf<s16::bf16_t> d_packed(kvb), d_wc(w_kc.size()), d_vt(w_vc.size());
        S16_CUDA_OK(s16::kernels::launch_owner_mla_unpack_weights(
            d_packed.ptr, d_wc.ptr, d_vt.ptr, H_loc, D_no, D_v, R_kv, nullptr));
        std::vector<s16::bf16_t> first_tile;
        for (uint32_t count : {T_q, 1u, 6u, 65u}) {
            std::vector<s16::bf16_t> raw(count * H_loc * D_qk), gates(count * H_loc * D_v);
            std::vector<float> context(count * H_loc * R_kv);
            for (size_t i = 0; i < raw.size(); ++i) raw[i] = q_nope_pe[i % q_nope_pe.size()];
            for (size_t i = 0; i < gates.size(); ++i) gates[i] = g_out[i % g_out.size()];
            for (size_t i = 0; i < context.size(); ++i) context[i] = owner_expected[i % owner_expected.size()];
            DevBuf<s16::bf16_t> d_raw(raw), d_gates(gates), d_gated(gates.size());
            DevBuf<float> d_context(context), d_abs(count * H_loc * D_kva);
            auto launch_pair = [&]() {
                S16_CUDA_OK(s16::kernels::launch_owner_mla_absorb(
                    d_raw.ptr, d_wc.ptr, d_abs.ptr, count, H_loc, D_no, D_pe, R_kv, nullptr));
                S16_CUDA_OK(s16::kernels::launch_owner_mla_project(
                    d_context.ptr, d_vt.ptr, d_gates.ptr, d_gated.ptr, count, H_loc, R_kv, D_v, nullptr));
            };
            launch_pair();
            std::vector<float> absorbed;
            std::vector<s16::bf16_t> gated;
            d_abs.download(absorbed);
            d_gated.download(gated);
            if (first_tile.empty()) first_tile = gated;
            for (size_t i = 0; i < absorbed.size(); ++i) {
                S16_GPU_CHECK(absorbed[i] == owner_queries[i % owner_queries.size()],
                              "OwnerCache absorbed Q and untouched PE match CPU in channel order");
            }
            for (size_t i = 0; i < gated.size(); ++i) {
                S16_GPU_CHECK(gated[i] == first_tile[i % first_tile.size()],
                              "OwnerCache V output is bit-identical across decode and prefill tiles");
                S16_GPU_CHECK(std::fabs(gated[i].to_float() - owner_projected[i % owner_projected.size()]) <= 1e-2f,
                              "OwnerCache transposed V projection and sigmoid gate match CPU");
            }
            DevBuf<s16::bf16_t> d_wire_q(absorbed.size());
            S16_CUDA_OK(s16::kernels::launch_owner_mla_absorb(
                d_raw.ptr, d_wc.ptr, nullptr, count, H_loc, D_no, D_pe, R_kv, nullptr, d_wire_q.ptr));
            std::vector<s16::bf16_t> wire_q;
            d_wire_q.download(wire_q);
            S16_GPU_CHECK(std::equal(wire_q.begin(), wire_q.end(), absorbed.begin(),
                          [](s16::bf16_t q, float x) { return q == s16::bf16_t::from_float(x); }),
                          "fused BF16 absorb preserves the query and PE bytes");

            // Compare against round-trip BF16 inputs and a separate row quantizer.
            // A smaller V dimension exercises scale padding in the last warp.
            std::vector<s16::bf16_t> wire_ctx(context.size());
            for (size_t i = 0; i < context.size(); ++i) {
                wire_ctx[i] = s16::bf16_t::from_float(context[i]);
                context[i] = wire_ctx[i].to_float();
            }
            DevBuf<s16::bf16_t> d_wire_ctx(wire_ctx);
            DevBuf<float> d_expanded_ctx(context);
            for (uint32_t v : {D_v, 96u}) {
                const uint32_t width = H_loc * v;
                const uint32_t stride = (width / 32u + 3u) & ~3u;
                DevBuf<s16::fp8_e4m3_t> mx(count * width), mx_ref(count * width);
                DevBuf<s16::ue8m0_t> sc(count * stride), sc_ref(count * stride);
                S16_CUDA_OK(s16::kernels::launch_owner_mla_project(
                    d_expanded_ctx.ptr, d_vt.ptr, d_gates.ptr, d_gated.ptr, count, H_loc, R_kv, v, nullptr));
                S16_CUDA_OK(s16::kernels::launch_quantize_bf16_weight_to_mxfp8_rowmajor(
                    d_gated.ptr, mx_ref.ptr, sc_ref.ptr, count, width, nullptr));
                S16_CUDA_OK(s16::kernels::launch_owner_mla_project(
                    nullptr, d_vt.ptr, d_gates.ptr, nullptr, count, H_loc, R_kv, v,
                    nullptr, d_wire_ctx.ptr, mx.ptr, sc.ptr));
                std::vector<s16::fp8_e4m3_t> actual, expected;
                std::vector<s16::ue8m0_t> scales, expected_scales;
                mx.download(actual);
                mx_ref.download(expected);
                sc.download(scales);
                sc_ref.download(expected_scales);
                S16_GPU_CHECK(actual == expected && scales == expected_scales,
                              "fused BF16 input and quantized MLA projection match standalone casts and MX");
            }
            if (profile) {
                cudaEvent_t begin, end;
                S16_CUDA_OK(cudaEventCreate(&begin));
                S16_CUDA_OK(cudaEventCreate(&end));
                S16_CUDA_OK(cudaEventRecord(begin));
                for (uint32_t i = 0; i < 32u; ++i) launch_pair();
                S16_CUDA_OK(cudaEventRecord(end));
                S16_CUDA_OK(cudaEventSynchronize(end));
                float ms = 0.0f;
                S16_CUDA_OK(cudaEventElapsedTime(&ms, begin, end));
                std::printf("  [MLA] Absorbed Q and projected V, 6 heads M=%u %.2f us/pair\n",
                            count, ms * 1000.0f / 32.0f);
                S16_CUDA_OK(cudaEventDestroy(begin));
                S16_CUDA_OK(cudaEventDestroy(end));
            }
        }
    }
    {
        DevBuf<float> d_joined(owner_queries);
        DevBuf<float> d_merged(owner_expected.size());
        S16_CUDA_OK(s16::kernels::launch_owner_sparse_mla(
            d_joined.ptr, d_mlapool.ptr, d_topk.ptr, d_merged.ptr,
            1u, T_q, H_loc, R_kv, D_no, D_pe, TopK, nullptr));
        std::vector<float> got;
        d_merged.download(got);
        float max_diff = 0.0f;
        for (size_t i = 0; i < got.size(); ++i) {
            S16_GPU_CHECK(std::isfinite(got[i]), "OwnerCache latent output finite");
            max_diff = std::max(max_diff, std::fabs(got[i] - owner_expected[i]));
        }
        S16_GPU_CHECK(max_diff <= 5e-5f, "OwnerCache latent output matches independent CPU attention");
        std::printf("  [MLA] OwnerCache full selection, max latent diff %.2e\n", max_diff);
    }
    test_owner_mla_finite_bf16_queries(d_mlapool.ptr);
    // Compare the mapped owner wire against the original expanded-query
    // and rounded-result path, including split merges and single-key rows.
    for (uint32_t rows : {1u, 8u, 32u, 33u, 83u, 96u, 141u, 256u}) {
        constexpr uint32_t ways = 8u;
        const size_t n = static_cast<size_t>(ways) * rows * H_loc;
        const size_t qn = n * D_kva, on = n * R_kv;
        void *host = nullptr, *device = nullptr;
        S16_CUDA_OK(cudaHostAlloc(&host, (qn + on) * sizeof(s16::bf16_t), cudaHostAllocMapped));
        S16_CUDA_OK(cudaHostGetDevicePointer(&device, host, 0));
        auto* q = static_cast<s16::bf16_t*>(host);
        auto* out = q + qn;
        auto* d_q = static_cast<s16::bf16_t*>(device);
        std::vector<float> expanded(qn);
        for (size_t i = 0; i < qn; ++i) {
            const size_t idx = (i + 13u * (i / D_kva)) % owner_queries.size();
            q[i] = s16::bf16_t::from_float(owner_queries[idx]);
            expanded[i] = q[i].to_float();
        }
        std::fill_n(out, on, s16::bf16_t::from_bits(0x7fc1u));
        std::vector<int32_t> indices(rows * TopK, -1);
        const uint32_t lengths[] = {TopK, 1u, 0u, 15u, 16u, 17u, 129u, 2047u};
        for (uint32_t r = 0; r < rows; ++r)
            for (uint32_t k = 0; k < lengths[r % 8u]; ++k)
                indices[r * TopK + k] = static_cast<int32_t>((k + 19u * r) % (L_kv - 27u));
        DevBuf<float> d_expanded(expanded), d_ref(on);
        DevBuf<int32_t> d_indices(indices);
        S16_CUDA_OK(s16::kernels::launch_owner_sparse_mla(
            d_expanded.ptr, d_mlapool.ptr, d_indices.ptr, d_ref.ptr, ways, rows,
            H_loc, R_kv, D_no, D_pe, TopK, nullptr));
        S16_CUDA_OK(s16::kernels::launch_owner_sparse_mla_bf16(
            d_q, d_mlapool.ptr, d_indices.ptr, d_q + qn, rows, TopK, nullptr));
        S16_CUDA_OK(cudaDeviceSynchronize());
        std::vector<float> ref;
        d_ref.download(ref);
        for (size_t i = 0; i < on; ++i) {
            const auto want = s16::bf16_t::from_float(ref[i]);
            if (out[i] == want && std::isfinite(ref[i])) continue;
            std::fprintf(stderr, "OwnerCache wire M=%u i=%zu got=%04x want=%04x\n",
                         rows, i, out[i].bits, want.bits);
            S16_GPU_CHECK(false, "OwnerCache BF16 wire matches FP32 path rounded to BF16");
            break;
        }
        if (rows == 33u || rows == 83u || rows == 256u) {
            // Exercise the balanced wire plan at 83 rows. Keep the forced
            // one-row tails to check the original full-prefill split count.
            const size_t query_row = H_loc * D_kva * sizeof(s16::bf16_t);
            const size_t context_row = H_loc * R_kv * sizeof(s16::bf16_t);
            constexpr uint32_t balanced = s16::owner_mla_tile_rows(
                83u, 17u * ways * query_row, query_row, context_row);
            static_assert(balanced > 0u && balanced <= 17u);
            const uint32_t tile = rows == 83u ? balanced : rows == 33u ? 16u : 17u;
            for (uint32_t first = 0; first < rows; first += tile) {
                const auto count = std::min(tile, rows - first);
                const size_t nq = size_t(count) * H_loc * D_kva, no = size_t(count) * H_loc * R_kv;
                std::vector<s16::bf16_t> joined(ways * nq), scattered;
                for (uint32_t w = 0; w < ways; ++w)
                    std::copy_n(q + (w * rows + first) * H_loc * D_kva, nq, joined.data() + w * nq);
                DevBuf<s16::bf16_t> d_joined(joined), d_tile(ways * no);
                S16_CUDA_OK(s16::kernels::launch_owner_sparse_mla_bf16(
                    d_joined.ptr, d_mlapool.ptr, d_indices.ptr + first * TopK, d_tile.ptr,
                    count, TopK, nullptr, false, {}, rows));
                d_tile.download(scattered);
                for (uint32_t w = 0; w < ways; ++w)
                    S16_GPU_CHECK(std::memcmp(scattered.data() + w * no,
                        out + (w * rows + first) * H_loc * R_kv, no * sizeof(s16::bf16_t)) == 0,
                        "wire tiling preserves BF16 owner results and head order on every rank");
            }
        }
        if (rows == 33u) {
            // The one-row tail must still load all eight ways using
            // the full packed stride and merge the same eight splits.
            std::vector<s16::bf16_t> last(ways * H_loc * D_kva), expected;
            for (uint32_t w = 0; w < ways; ++w)
                std::copy_n(q + (w * rows + rows - 1u) * H_loc * D_kva, H_loc * D_kva,
                            last.data() + w * H_loc * D_kva);
            DevBuf<s16::bf16_t> single(last), result(ways * H_loc * R_kv);
            S16_CUDA_OK(s16::kernels::launch_owner_sparse_mla_bf16(
                single.ptr, d_mlapool.ptr, d_indices.ptr + (rows - 1u) * TopK,
                result.ptr, 1u, TopK, nullptr, true));
            result.download(expected);
            S16_CUDA_OK(s16::kernels::launch_owner_sparse_mla_bf16(
                d_q, d_mlapool.ptr, d_indices.ptr, d_q + qn, rows, TopK, nullptr, true));
            S16_CUDA_OK(cudaDeviceSynchronize());
            for (uint32_t w = 0; w < ways; ++w)
                S16_GPU_CHECK(std::memcmp(out + (w * rows + rows - 1u) * H_loc * R_kv,
                                          expected.data() + w * H_loc * R_kv,
                                          H_loc * R_kv * sizeof(s16::bf16_t)) == 0,
                              "packed owner MLA tail matches W=1 on every way");
        }
        // The 33-row case just switched to the packed owner path for
        // its final partial tile. Warm 83/141-row prefills must keep
        // the owner's prefill split order for both full and masked top-k.
        if (rows < 256u)
            check_local_mla(d_q, d_mlapool.ptr, d_indices.ptr, rows, TopK, out, rows <= 33u);
        if (rows == 256u) {
            // Exercise sparse physical slots, repeated references, masks,
            // exact packet length, and all eight independently projected ways.
            const size_t packet_bytes = 16u + indices.size() * sizeof(uint16_t)
                                      + L_kv * sizeof(s16::MlaFp8TokenEntry);
            DevBuf<uint8_t> packet(packet_bytes);
            DevBuf<uint32_t> map(2u * L_kv + 1u);
            DevBuf<int32_t> remap(indices.size());
            DevBuf<s16::MlaFp8TokenEntry> local_pool(L_kv);
            DevBuf<s16::bf16_t> local(on / ways);
            S16_CUDA_OK(s16::kernels::launch_mla_pack_packet(
                d_mlapool.ptr, d_indices.ptr, rows, L_kv, L_kv, map.ptr, packet.ptr, nullptr));
            std::vector<uint8_t> packed;
            packet.download(packed);
            uint32_t used;
            std::memcpy(&used, packed.data(), sizeof(used));
            std::vector<bool> unique(L_kv);
            for (int32_t slot : indices) if (slot >= 0) unique[slot] = true;
            const size_t distinct = std::count(unique.begin(), unique.end(), true);
            S16_GPU_CHECK(used == 16u + indices.size() * sizeof(uint16_t) +
                          distinct * sizeof(s16::MlaFp8TokenEntry), "only distinct KV entries transmitted");
            for (uint32_t way = 0; way < ways; ++way) {
                S16_CUDA_OK(s16::kernels::launch_mla_local_prefill(
                    d_q + way * (qn / ways), packet.ptr, remap.ptr, local_pool.ptr,
                    local.ptr, rows, nullptr));
                std::vector<s16::bf16_t> got_local;
                local.download(got_local);
                S16_GPU_CHECK(std::equal(got_local.begin(), got_local.end(), out + way * (on / ways)),
                              "six local MLA heads identical to BF16 owner result");
            }
            std::printf("  [MLA] BF16 wire and local prefill M=%u, %zu distinct slots, 8 ways bit-exact\n",
                        rows, distinct);
        }
        S16_CUDA_OK(cudaFreeHost(host));
    }
    if (profile) {
        constexpr uint32_t ways = 8u, heads = 6u, repeats = 8u;
        cudaEvent_t begin, end;
        S16_CUDA_OK(cudaEventCreate(&begin));
        S16_CUDA_OK(cudaEventCreate(&end));
        for (uint32_t count : {1u, 6u, 64u}) {
            std::vector<float> q(ways * count * heads * D_kva);
            for (size_t i = 0; i < q.size(); ++i) q[i] = owner_queries[i % owner_queries.size()];
            DevBuf<float> d_q(q);
            DevBuf<float> d_out(ways * count * heads * R_kv);
            for (uint32_t visible : {1u, 128u, TopK}) {
                std::vector<int32_t> indices(count * TopK, -1);
                for (uint32_t r = 0; r < count; ++r)
                    for (uint32_t k = 0; k < visible; ++k) indices[r * TopK + k] = (k + r) % L_kv;
                DevBuf<int32_t> d_indices(indices);
                auto launch = [&]() {
                    return s16::kernels::launch_owner_sparse_mla(d_q.ptr, d_mlapool.ptr,
                        d_indices.ptr, d_out.ptr, ways, count, heads, R_kv, D_no, D_pe, TopK, nullptr);
                };
                S16_CUDA_OK(launch());
                S16_CUDA_OK(cudaEventRecord(begin));
                for (uint32_t i = 0; i < repeats; ++i) S16_CUDA_OK(launch());
                S16_CUDA_OK(cudaEventRecord(end));
                S16_CUDA_OK(cudaEventSynchronize(end));
                float ms = 0.0f;
                S16_CUDA_OK(cudaEventElapsedTime(&ms, begin, end));
                std::printf("  [MLA] OwnerCache 48 heads M=%u KV=%u %.2f us/launch\n",
                            count, visible, ms * 1000.0f / repeats);
                if (visible == 1u) {
                    std::vector<float> got;
                    d_out.download(got);
                    float diff = 0.0f;
                    for (size_t i = 0; i < got.size(); ++i) {
                        const auto& e = g_mlapool[(i / (heads * R_kv)) % count];
                        const uint32_t c = i % R_kv;
                        diff = std::max(diff, std::fabs(got[i] - e.c_kv[c].to_float() * e.c_kv_scales[c / 128u]));
                    }
                    S16_GPU_CHECK(diff == 0.0f, "OwnerCache single-key short path, all ways and rows");
                }
            }
        }
        S16_CUDA_OK(cudaEventDestroy(begin));
        S16_CUDA_OK(cudaEventDestroy(end));
    }
    S16_GPU_CHECK(max_mla_diff <= 1e-2f, "Sparse-MLA Split-K=8 fp8_ds_mla + sigmoid(g_proj) matches CPU oracle");
    std::printf("  [PASS] Strict-NoPE DSA (L=%u, Top-2048, MQA diff=%.2e) & Sparse-MLA Split-K=8 (diff=%.2e)\n",
                L_kv, max_mqa_score_diff, max_mla_diff);
}

/* 5. Latent MoE noaux_tc Top-16 Router (896 Experts) + LPT-144 W13->SiTU(4,25)->W2 + RMSNorm(3584) */
void test_05_latent_moe_router896_lpt144_mxfp4_and_rmsnorm3584() {
    uint64_t rng = 0x89616144ULL;

    /* 5A: Full 896-expert Top-16 noaux_tc router vs s16::cpu_ref::moe_router_noaux_tc_ref */
    {
        auto cfg          = S16ModelConfig::kimi_k31_pro();
        cfg.hidden_size   = 512u; /* test 896 experts x Top-16 with fast H=512 */
        const uint32_t M  = 6u;
        const uint32_t E  = cfg.num_experts;           /* 896 */
        const uint32_t K  = cfg.num_experts_per_token; /* 16 */
        const uint32_t H  = cfg.hidden_size;

        std::vector<s16::bf16_t> h_in(M * H), gate_w(E * H);
        std::vector<float>       bias(E);
        for (auto& v : h_in)   v = s16::bf16_t::from_float(rand_uniform(rng, -1.0f, 1.0f));
        for (auto& v : gate_w) v = s16::bf16_t::from_float(rand_uniform(rng, -0.4f, 0.4f));
        for (auto& v : bias)   v = rand_uniform(rng, -0.15f, 0.15f);

        std::vector<s16::cpu_ref::RouterTopKSelection> ref_sel(M);
        s16::cpu_ref::moe_router_noaux_tc_ref(h_in.data(), gate_w.data(), bias.data(), ref_sel.data(), M, cfg);

        DevBuf<s16::bf16_t> d_hin(h_in), d_gw(gate_w);
        DevBuf<float>       d_bias(bias);
        DevBuf<uint16_t>    d_ids(M * K), d_lpt(112u);
        DevBuf<float>       d_ws(M * K), d_csr_rw(M * K);
        DevBuf<int32_t>     d_offs(113u), d_rows(M * K), d_kslots(M * K);
        DevBuf<uint32_t>    d_nact(1u);

        S16_CUDA_OK(s16::kernels::launch_moe_router_topk16_lpt_csr(
            d_hin.ptr, d_gw.ptr, d_bias.ptr,
            d_ids.ptr, d_ws.ptr,
            d_offs.ptr, d_rows.ptr, d_kslots.ptr, d_csr_rw.ptr,
            d_lpt.ptr, d_nact.ptr,
            M, H, E, K, {0u, 112u}, cfg.routed_scaling_factor, nullptr));
        S16_CUDA_OK(cudaDeviceSynchronize());

        std::vector<uint16_t> g_ids;
        std::vector<float>    g_ws;
        d_ids.download(g_ids);
        d_ws.download(g_ws);

        float max_rw_diff = 0.0f;
        for (uint32_t m = 0u; m < M; ++m) {
            for (uint32_t k = 0u; k < K; ++k) {
                S16_GPU_CHECK(g_ids[m * K + k] == ref_sel[m].expert_ids[k],
                              "896-expert Top-16 router expert IDs must match s16::cpu_ref 100%");
                max_rw_diff = std::max(max_rw_diff, std::fabs(g_ws[m * K + k] - ref_sel[m].weights[k]));
            }
        }
        S16_GPU_CHECK(max_rw_diff <= 1e-6f, "896-expert Top-16 unbiased weights match s16::cpu_ref");
        std::printf("  [PASS] Latent MoE Router (E=896, Top-16 noaux_tc + CSR + LPT): max_weight_diff=%.2e\n",
                    max_rw_diff);
    }

    /* Merged projection, full prefill, and an EP group with no work.
     * The bias promotes one otherwise losing expert. It must never enter
     * the renormalized weights. Tied candidates resolve by ascending ID. */
    {
        constexpr uint32_t M = 2048u, E = 896u, K = 16u, L = 112u;
        std::vector<float> logits(M * E, -2.0f), bias(E, 0.0f);
        bias[265] = 1.0f;
        for (uint32_t m = 0u; m < M; ++m) {
            for (uint32_t i = 0u; i < 8u; ++i) {
                logits[m * E + i] = 0.0f;
                logits[m * E + L + m % 96u + i] = 0.0f;
            }
        }
        DevBuf<float> d_logits(logits), d_bias(bias), d_w(M * K), d_rw(M * K);
        DevBuf<uint16_t> d_ids(M * K), d_lpt(L);
        DevBuf<int32_t> d_offsets(L + 1u), d_rows(M * K), d_slots(M * K);
        DevBuf<uint32_t> d_nact(1u);
        auto run = [&](uint32_t begin) {
            S16_CUDA_OK(s16::kernels::launch_moe_router_topk16_from_logits_lpt_csr(
                d_logits.ptr, d_bias.ptr, d_ids.ptr, d_w.ptr, d_offsets.ptr,
                d_rows.ptr, d_slots.ptr, d_rw.ptr, d_lpt.ptr, d_nact.ptr,
                M, E, K, {begin, L}, 1.0f, nullptr));
        };
        run(L);
        std::vector<float> w, rw;
        std::vector<int32_t> offsets, rows, slots;
        std::vector<uint16_t> ids, lpt;
        std::vector<uint32_t> nact;
        d_ids.download(ids);
        d_w.download(w);
        d_rw.download(rw);
        d_offsets.download(offsets);
        d_rows.download(rows);
        d_slots.download(slots);
        d_lpt.download(lpt);
        d_nact.download(nact);
        const float promoted = 1.0f / (1.0f + std::exp(2.0f));
        bool ok = nact[0] == 102u && offsets[0] == 0 && offsets[L] == 7 * static_cast<int32_t>(M);
        std::vector<uint8_t> seen(M * K), active(L);
        for (uint32_t m = 0u; ok && m < M; ++m) {
            for (uint32_t k = 0u; k < K; ++k) {
                const auto i = m * K + k;
                const uint32_t expect = k < 8u ? k : (k < 15u ? L + m % 96u + k - 8u : 265u);
                const float p = k == 15u ? promoted : 0.5f;
                ok &= ids[i] == expect && std::fabs(w[i] - p / (7.5f + promoted)) < 1e-6f;
            }
        }
        for (uint32_t i = 0u; ok && i < nact[0]; ++i)
            ok = lpt[i] < L && !active[lpt[i]]++;
        for (uint32_t e = 0u; ok && e < L; ++e) {
            ok = offsets[e] <= offsets[e + 1u] && offsets[e + 1u] <= offsets[L] &&
                 (active[e] != 0u) == (offsets[e] < offsets[e + 1u]);
            for (int32_t j = offsets[e]; ok && j < offsets[e + 1u]; ++j) {
                const uint32_t m = rows[j], k = slots[j], i = m * K + k;
                ok = m < M && k < K && !seen[i]++ && ids[i] == L + e && rw[j] == w[i];
            }
        }
        S16_GPU_CHECK(ok, "Batched Top-16 must assign every local pair once and skip empty experts");
        run(E - L);
        d_nact.download(nact);
        d_offsets.download(offsets);
        S16_GPU_CHECK(nact[0] == 0u && offsets[L] == 0, "No stale local routes after an empty batch");
    }

    /* 5B: 144-CTA LPT Grouped MXFP8xMXFP4 W13 -> SiTU(4,25) -> W2 + Combine + RMSNorm(3584) */
    {
        const uint32_t M       = 4u;
        const uint32_t E_loc   = 8u;
        const uint32_t TopK    = 4u;
        const uint32_t D_lat   = 256u; /* 8 K-blocks */
        const uint32_t I_loc   = 128u; /* 4 K-blocks */
        const uint32_t kb_lat  = D_lat >> 5u;
        const uint32_t kb_int  = I_loc >> 5u;

        std::vector<s16::bf16_t>     z_bf16(M * D_lat);
        std::vector<s16::fp8_e4m3_t> z_fp8(M * D_lat);
        std::vector<s16::ue8m0_t>    z_sc_rm(M * kb_lat);
        for (auto& v : z_bf16) v = s16::bf16_t::from_float(rand_uniform(rng, -1.5f, 1.5f));
        for (uint32_t m = 0u; m < M; ++m) {
            for (uint32_t b = 0u; b < kb_lat; ++b) {
                s16::quantize_mxfp8_block32_bf16(
                    z_bf16.data() + m * D_lat + b * 32u,
                    z_fp8.data() + m * D_lat + b * 32u,
                    z_sc_rm[m * kb_lat + b]);
            }
        }

        /* Route tokens across E_loc experts */
        std::vector<s16::bf16_t> h_in(M * 128u), gate_w(E_loc * 128u);
        std::vector<float>       bias(E_loc, 0.0f);
        for (auto& v : h_in)   v = s16::bf16_t::from_float(rand_uniform(rng, -1.0f, 1.0f));
        for (auto& v : gate_w) v = s16::bf16_t::from_float(rand_uniform(rng, -0.5f, 0.5f));

        /* Build stacked W13 [E_loc, 2*I_loc, D_lat/2] & W2 [E_loc, D_lat, I_loc/2] */
        const size_t w13_rows = static_cast<size_t>(E_loc) * 2u * I_loc;
        const size_t w2_rows  = static_cast<size_t>(E_loc) * D_lat;
        std::vector<s16::mxfp4_e2m1x2_t> w13_pk(w13_rows * (D_lat >> 1u));
        std::vector<s16::ue8m0_t>        w13_sc_rm(w13_rows * kb_lat);
        std::vector<s16::mxfp4_e2m1x2_t> w2_pk(w2_rows * (I_loc >> 1u));
        std::vector<s16::ue8m0_t>        w2_sc_rm(w2_rows * kb_int);
        std::vector<s16::InlineW2ScaleDesc> w2_inl(w2_rows);

        for (size_t r = 0u; r < w13_rows; ++r) {
            for (uint32_t b = 0u; b < kb_lat; ++b) {
                float w32[32];
                for (int j = 0; j < 32; ++j) w32[j] = rand_uniform(rng, -0.6f, 0.6f);
                s16::quantize_mxfp4_block32(
                    w32, w13_pk.data() + r * (D_lat >> 1u) + b * 16u, w13_sc_rm[r * kb_lat + b]);
            }
        }
        for (size_t r = 0u; r < w2_rows; ++r) {
            for (uint32_t b = 0u; b < kb_int; ++b) {
                float w32[32];
                for (int j = 0; j < 32; ++j) w32[j] = rand_uniform(rng, -0.6f, 0.6f);
                s16::quantize_mxfp4_block32(
                    w32, w2_pk.data() + r * (I_loc >> 1u) + b * 16u, w2_sc_rm[r * kb_int + b]);
            }
            (void)s16::InlineW2ScaleDesc::try_pack(w2_sc_rm.data() + r * kb_int, kb_int, w2_inl[r]);
        }

        const size_t sf13_exp_sz = s16::SfAtom32x4::swizzled_size_bytes(2u * I_loc, kb_lat);
        const size_t sf2_exp_sz  = s16::SfAtom32x4::swizzled_size_bytes(D_lat, kb_int);
        std::vector<s16::ue8m0_t> w13_sf(E_loc * sf13_exp_sz);
        std::vector<s16::ue8m0_t> w2_sf(E_loc * sf2_exp_sz);
        for (uint32_t e = 0u; e < E_loc; ++e) {
            s16::SfAtom32x4::swizzle_scales(
                w13_sc_rm.data() + static_cast<size_t>(e) * 2u * I_loc * kb_lat,
                2u * I_loc, kb_lat, w13_sf.data() + e * sf13_exp_sz);
            s16::SfAtom32x4::swizzle_scales(
                w2_sc_rm.data() + static_cast<size_t>(e) * D_lat * kb_int,
                D_lat, kb_int, w2_sf.data() + e * sf2_exp_sz);
        }

        DevBuf<s16::bf16_t>            d_hin(h_in), d_gw(gate_w);
        DevBuf<float>                  d_bias(bias);
        DevBuf<uint16_t>               d_ids(M * TopK), d_lpt(E_loc);
        DevBuf<float>                  d_ws(M * TopK), d_csr_rw(M * TopK);
        DevBuf<int32_t>                d_offs(E_loc + 1u), d_rows(M * TopK), d_kslots(M * TopK);
        DevBuf<uint32_t>               d_nact(1u), d_wcnt(2u);
        DevBuf<s16::fp8_e4m3_t>        d_zfp8(z_fp8), d_ifp8(M * TopK * I_loc);
        DevBuf<s16::ue8m0_t>           d_zsc(z_sc_rm), d_isc(M * TopK * kb_int);
        DevBuf<s16::mxfp4_e2m1x2_t>    d_w13(w13_pk), d_w2(w2_pk);
        DevBuf<s16::ue8m0_t>           d_w13sf(w13_sf), d_w2sf(w2_sf);
        DevBuf<s16::InlineW2ScaleDesc> d_w2inl(w2_inl);
        DevBuf<s16::bf16_t>            d_pair(M * TopK * D_lat);
        DevBuf<float>                  d_lat_f32(M * D_lat);

        S16_CUDA_OK(s16::kernels::launch_moe_router_topk16_lpt_csr(
            d_hin.ptr, d_gw.ptr, d_bias.ptr,
            d_ids.ptr, d_ws.ptr,
            d_offs.ptr, d_rows.ptr, d_kslots.ptr, d_csr_rw.ptr,
            d_lpt.ptr, d_nact.ptr,
            M, 128u, E_loc, TopK, {0u, E_loc}, S16_K31_ROUTED_SCALING_FACTOR, nullptr));

        S16_CUDA_OK(s16::kernels::launch_moe_lpt144_mxfp8_mxfp4_grouped(
            d_zfp8.ptr, d_zsc.ptr,
            d_offs.ptr, d_rows.ptr, d_kslots.ptr, d_csr_rw.ptr,
            d_lpt.ptr, d_nact.ptr,
            d_w13.ptr, d_w13sf.ptr, nullptr, nullptr,
            d_w2.ptr, d_w2sf.ptr, nullptr, nullptr, d_w2inl.ptr,
            d_ifp8.ptr, d_isc.ptr, d_pair.ptr, d_wcnt.ptr, d_lat_f32.ptr,
            M, TopK, D_lat, I_loc, nullptr));
        S16_CUDA_OK(cudaDeviceSynchronize());

        std::vector<uint16_t> g_ids;
        std::vector<float>    g_ws, g_lat;
        d_ids.download(g_ids);
        d_ws.download(g_ws);
        d_lat_f32.download(g_lat);

        /* Exact CPU reference using s16::cpu_ref::gemm_mxfp8_mxfp4_f32 + situ_scalar_f32 */
        std::vector<float> ref_lat(M * D_lat, 0.0f);
        for (uint32_t m = 0u; m < M; ++m) {
            for (uint32_t k = 0u; k < TopK; ++k) {
                const uint16_t eid = g_ids[m * TopK + k];
                const float    rw  = g_ws[m * TopK + k];
                std::vector<float> gu(2u * I_loc, 0.0f);
                s16::cpu_ref::gemm_mxfp8_mxfp4_f32(
                    z_bf16.data() + m * D_lat,
                    w13_pk.data() + static_cast<size_t>(eid) * 2u * I_loc * (D_lat >> 1u),
                    w13_sc_rm.data() + static_cast<size_t>(eid) * 2u * I_loc * kb_lat,
                    gu.data(), 1u, 2u * I_loc, D_lat);

                std::vector<s16::fp8_e4m3_t> inter_q(I_loc);
                std::vector<s16::ue8m0_t>    inter_s(kb_int);
                for (uint32_t b = 0u; b < kb_int; ++b) {
                    float s32[32];
                    for (uint32_t j = 0u; j < 32u; ++j) {
                        const uint32_t idx = b * 32u + j;
                        s32[j] = s16::cpu_ref::situ_scalar_f32(gu[idx], gu[I_loc + idx]);
                    }
                    s16::quantize_mxfp8_block32(s32, inter_q.data() + b * 32u, inter_s[b]);
                }

                for (uint32_t d = 0u; d < D_lat; ++d) {
                    const size_t w2_r = static_cast<size_t>(eid) * D_lat + d;
                    float acc = 0.0f;
                    for (uint32_t b = 0u; b < kb_int; ++b) {
                        acc += s16::dot_mxfp8_mxfp4_block32(
                            inter_q.data() + b * 32u, inter_s[b],
                            w2_pk.data() + w2_r * (I_loc >> 1u) + b * 16u,
                            w2_sc_rm[w2_r * kb_int + b]);
                    }
                    ref_lat[m * D_lat + d] += s16::bf16_t::from_float(acc * rw).to_float();
                }
            }
        }

        float max_moe_diff = 0.0f;
        for (size_t i = 0u; i < ref_lat.size(); ++i) {
            max_moe_diff = std::max(max_moe_diff, std::fabs(g_lat[i] - ref_lat[i]));
        }
        S16_GPU_CHECK(max_moe_diff <= 1e-3f,
                      "144-CTA LPT W13->SiTU(4,25)->W2 + ascending combine matches s16::cpu_ref");

        /* Test post-combine RMSNorm(3584) */
        const uint32_t D_full = 3584u;
        std::vector<float>       red_3584(M * D_full);
        std::vector<s16::bf16_t> norm_w(D_full);
        for (auto& v : red_3584) v = rand_uniform(rng, -2.0f, 2.0f);
        for (auto& v : norm_w)   v = s16::bf16_t::from_float(rand_uniform(rng, 0.5f, 1.5f));

        std::vector<float> ref_n3584_f(M * D_full);
        s16::cpu_ref::rmsnorm_f32(red_3584.data(), norm_w.data(), ref_n3584_f.data(), M, D_full);

        DevBuf<float>       d_red(red_3584);
        DevBuf<s16::bf16_t> d_nw(norm_w), d_nout(M * D_full);
        S16_CUDA_OK(s16::kernels::launch_moe_post_combine_rmsnorm3584(
            d_red.ptr, d_nw.ptr, d_nout.ptr, M, D_full, S16_K31_RMS_NORM_EPS, nullptr));
        S16_CUDA_OK(cudaDeviceSynchronize());

        std::vector<s16::bf16_t> g_nout;
        d_nout.download(g_nout);
        float max_n3584_diff = 0.0f;
        for (size_t i = 0u; i < g_nout.size(); ++i) {
            max_n3584_diff = std::max(
                max_n3584_diff,
                std::fabs(g_nout[i].to_float() - s16::bf16_t::from_float(ref_n3584_f[i]).to_float()));
        }
        S16_GPU_CHECK(max_n3584_diff <= 1e-2f, "Post-combine RMSNorm(3584) matches s16::cpu_ref");
        std::printf("  [PASS] Latent MoE LPT-144 W13->SiTU->W2 (diff=%.2e) & RMSNorm3584 (diff=%.2e)\n",
                    max_moe_diff, max_n3584_diff);
    }
}

/* 6. Certified 4-Bit LM Head, DSpark SWA-2048 + Markov(512), MoonViT3d, & 16-Way Sharded GPU Verify */
void test_06_certified_lmhead_dspark_moonvit_and_16way_sharded_verify() {
    uint64_t rng = 0xC40C516121ULL;

    /* 6A: 2-Stage 4-Bit Cauchy-Schwarz Certified LM Head on real sm_121a silicon! */
    {
        const uint32_t V = 1024u, H = 512u, M = 16u, v_off = 10000u;
        std::vector<s16::bf16_t> lm_w(static_cast<size_t>(V) * H);
        for (auto& w : lm_w) w = s16::bf16_t::from_float(rand_uniform(rng, -0.8f, 0.8f));

        /* Adversarial near-tie pair on rows 211 and 733 */
        std::memcpy(lm_w.data() + 733ULL * H, lm_w.data() + 211ULL * H, H * sizeof(s16::bf16_t));
        lm_w[733ULL * H + 9u] = s16::bf16_t::from_float(lm_w[211ULL * H + 9u].to_float() + 0.015f);

        s16::kernels::CertifiedLmHead4BitPack pack{};
        s16::kernels::build_certified_lmhead_4bit_pack(lm_w.data(), V, H, pack);

        std::vector<s16::bf16_t> x(static_cast<size_t>(M) * H);
        for (auto& xv : x) xv = s16::bf16_t::from_float(rand_uniform(rng, -1.4f, 1.4f));
        std::memcpy(x.data(), lm_w.data() + 733ULL * H, H * sizeof(s16::bf16_t));

        std::vector<float> exact_logits(static_cast<size_t>(M) * V);
        s16::cpu_ref::gemm_bf16_f32(x.data(), lm_w.data(), exact_logits.data(), M, V, H);

        DevBuf<s16::bf16_t>         d_x(x), d_lmw(lm_w);
        DevBuf<s16::mxfp4_e2m1x2_t> d_wpk(pack.wt_packed);
        DevBuf<s16::ue8m0_t>        d_wsc(pack.wt_scales_rm);
        DevBuf<float>               d_wtl2(pack.w_tilde_l2_up), d_wrl2(pack.w_resid_l2_up);
        DevBuf<float>               d_ub(M * V), d_thresh(M), d_best_sc(M);
        DevBuf<int32_t>             d_surv(M * V), d_best_id(M);
        DevBuf<uint32_t>            d_scnt(M);

        S16_CUDA_OK(s16::kernels::launch_certified_lmhead_2stage(
            d_x.ptr, d_lmw.ptr, d_wpk.ptr, d_wsc.ptr, d_wtl2.ptr, d_wrl2.ptr,
            d_ub.ptr, d_surv.ptr, d_scnt.ptr, d_thresh.ptr,
            d_best_id.ptr, d_best_sc.ptr, M, V, H, v_off, nullptr));
        S16_CUDA_OK(cudaDeviceSynchronize());

        std::vector<int32_t>  g_ids;
        std::vector<float>    g_scs;
        std::vector<uint32_t> g_scnt;
        d_best_id.download(g_ids);
        d_best_sc.download(g_scs);
        d_scnt.download(g_scnt);

        uint32_t total_pruned = 0u;
        float max_sc_diff     = 0.0f;
        for (uint32_t m = 0u; m < M; ++m) {
            float best_ref = -std::numeric_limits<float>::infinity();
            int32_t best_v = 0;
            for (uint32_t v = 0u; v < V; ++v) {
                const float sc = exact_logits[static_cast<size_t>(m) * V + v];
                if (sc > best_ref) {
                    best_ref = sc;
                    best_v   = static_cast<int32_t>(v_off + v);
                }
            }
            S16_GPU_CHECK(g_ids[m] == best_v,
                          "GPU 2-stage 4-bit Cauchy-Schwarz certified lm_head must match exact BF16 argmax 100%");
            max_sc_diff   = std::max(max_sc_diff, std::fabs(g_scs[m] - best_ref));
            total_pruned += (V - g_scnt[m]);
        }
        S16_GPU_CHECK(total_pruned > 0u && max_sc_diff <= 1e-4f,
                      "certified lm_head prunes dominated rows safely");
        std::printf("  [PASS] 4-Bit Cauchy-Schwarz Certified LM Head (16/16 exact argmax, pruned=%u/%u, diff=%.2e)\n",
                    total_pruned, M * V, max_sc_diff);
    }

    /* 6B: DSpark SWA-2048 Block-7 GQA + BF16 VanillaMarkov(512) + confidence_head + MoonViT3d */
    {
        const uint32_t Hq = 6u, Hkv = 1u, D = 64u, ctx_base = 12u, B = 7u, max_ctx = 32u;
        std::vector<s16::bf16_t> q(B * Hq * D), k(B * Hkv * D), v(B * Hkv * D);
        std::vector<s16::bf16_t> qnw(D), knw(D);
        std::vector<s16::bf16_t> kc(max_ctx * Hkv * D), vc(max_ctx * Hkv * D);
        for (auto& x : q)   x = s16::bf16_t::from_float(rand_uniform(rng, -1.0f, 1.0f));
        for (auto& x : k)   x = s16::bf16_t::from_float(rand_uniform(rng, -1.0f, 1.0f));
        for (auto& x : v)   x = s16::bf16_t::from_float(rand_uniform(rng, -1.0f, 1.0f));
        for (auto& x : qnw) x = s16::bf16_t::from_float(rand_uniform(rng, 0.7f, 1.3f));
        for (auto& x : knw) x = s16::bf16_t::from_float(rand_uniform(rng, 0.7f, 1.3f));
        for (auto& x : kc)  x = s16::bf16_t::from_float(rand_uniform(rng, -0.8f, 0.8f));
        for (auto& x : vc)  x = s16::bf16_t::from_float(rand_uniform(rng, -0.8f, 0.8f));

        DevBuf<s16::bf16_t> d_q(q), d_k(k), d_v(v), d_qnw(qnw), d_knw(knw);
        DevBuf<s16::bf16_t> d_kc(kc), d_vc(vc), d_swa_out(B * Hq * D);
        S16_CUDA_OK(s16::kernels::launch_dspark_swa_block7_and_markov(
            d_q.ptr, d_k.ptr, d_v.ptr, d_qnw.ptr, d_knw.ptr,
            d_kc.ptr, d_vc.ptr, d_swa_out.ptr,
            ctx_base, Hq, Hkv, 2048u, 1000000.0f, 1e-6f, nullptr));
        S16_CUDA_OK(cudaDeviceSynchronize());

        std::vector<s16::bf16_t> g_swa, g_kc, g_vc;
        d_swa_out.download(g_swa);
        d_kc.download(g_kc);
        d_vc.download(g_vc);

        /* Verify DSpark SWA-2048 GQA against CPU reference using updated KV cache */
        float max_swa_diff = 0.0f;
        for (uint32_t s = 0u; s < B; ++s) {
            const uint32_t pos = ctx_base + s;
            for (uint32_t hq = 0u; hq < Hq; ++hq) {
                const size_t q_off = (s * Hq + hq) * D;
                float q_rot[64];
                float sq = 0.0f;
                for (uint32_t i = 0u; i < D; ++i) {
                    const float fv = q[q_off + i].to_float();
                    sq += fv * fv;
                }
                const float inv = 1.0f / std::sqrt(sq / 64.0f + 1e-6f);
                for (uint32_t lane = 0u; lane < 32u; ++lane) {
                    const float ang = static_cast<float>(pos) * std::pow(1000000.0f, -static_cast<float>(2u * lane) / 64.0f);
                    const float cs  = std::cos(ang), sn = std::sin(ang);
                    const float n0  = q[q_off + lane].to_float() * inv * qnw[lane].to_float();
                    const float n1  = q[q_off + 32u + lane].to_float() * inv * qnw[32u + lane].to_float();
                    q_rot[lane]       = s16::bf16_t::from_float(n0 * cs - n1 * sn).to_float();
                    q_rot[32u + lane] = s16::bf16_t::from_float(n1 * cs + n0 * sn).to_float();
                }
                float logits[32], m_max = -1e30f;
                for (uint32_t tk = 0u; tk <= pos; ++tk) {
                    float dot = 0.0f;
                    for (uint32_t i = 0u; i < D; ++i) dot += q_rot[i] * g_kc[tk * D + i].to_float();
                    logits[tk] = dot * 0.125f;
                    m_max      = std::max(m_max, logits[tk]);
                }
                float l_sum = 0.0f, out_v[64]{};
                for (uint32_t tk = 0u; tk <= pos; ++tk) {
                    const float p = std::exp(logits[tk] - m_max);
                    l_sum += p;
                    for (uint32_t i = 0u; i < D; ++i) out_v[i] += p * g_vc[tk * D + i].to_float();
                }
                for (uint32_t i = 0u; i < D; ++i) {
                    const float ref_b = s16::bf16_t::from_float(out_v[i] / l_sum).to_float();
                    max_swa_diff = std::max(max_swa_diff, std::fabs(g_swa[q_off + i].to_float() - ref_b));
                }
            }
        }
        S16_GPU_CHECK(max_swa_diff <= 1e-2f, "DSpark SWA-2048 Block-7 GQA matches CPU reference");

        // Reuse the independent, pre-rotated history. Ring writes for the
        // speculative rows must preserve every committed entry.
        {
            std::vector<s16::bf16_t> storage((max_ctx + B) * 2u * D);
            for (uint32_t t = 0; t < ctx_base; ++t) {
                std::copy_n(kc.data() + t * D, D, storage.data() + t * 2u * D);
                std::copy_n(vc.data() + t * D, D, storage.data() + t * 2u * D + D);
            }
            DevBuf<s16::bf16_t> d_storage(storage);
            const s16::kernels::DsparkRingView ring{d_storage.ptr, max_ctx, Hkv, D, 1000000.0f, 1e-6f};
            S16_CUDA_OK(s16::kernels::launch_dspark_ring_store(
                d_k.ptr, d_v.ptr, d_knw.ptr, ring, ctx_base, B, D, true, nullptr));
            S16_CUDA_OK(s16::kernels::launch_dspark_ring_attention(
                d_q.ptr, d_qnw.ptr, d_swa_out.ptr, ring, ctx_base, B, Hq, nullptr));
            std::vector<s16::bf16_t> via_ring, after;
            d_swa_out.download(via_ring);
            d_storage.download(after);
            for (size_t i = 0; i < g_swa.size(); ++i) {
                S16_GPU_CHECK(std::fabs(g_swa[i].to_float() - via_ring[i].to_float()) <= 1e-2f,
                              "DSpark online softmax matches contiguous KV reference");
            }
            S16_GPU_CHECK(std::equal(storage.begin(), storage.begin() + max_ctx * 2u * D, after.begin()),
                          "DSpark draft suffix preserves committed history");
        }
        // Exercise four-line loads, scalar tails, wraparound and the
        // large-angle branch of the exact device sincos implementation.
        for (const uint32_t anchor : {31u, 2048u, 131071u}) {
            constexpr uint32_t window = 2048u;
            std::vector<s16::bf16_t> history((window + B) * 2u * D);
            for (auto& x : history) x = s16::bf16_t::from_float(rand_uniform(rng));
            DevBuf<s16::bf16_t> storage(history);
            DevBuf<float> inv(D / 2u), angles(B * D);
            S16_CUDA_OK(s16::kernels::launch_dspark_ring_frequencies(inv.ptr, D, 1000000.f, nullptr));
            const auto run = [&](bool cached) {
                storage.upload(history);
                s16::kernels::DsparkRingView ring{storage.ptr, window, Hkv, D, 1000000.f, 1e-6f};
                if (cached) {
                    ring.inv_freq = inv.ptr;
                    ring.draft_rope = angles.ptr;
                }
                S16_CUDA_OK(s16::kernels::launch_dspark_ring_store(
                    d_k.ptr, d_v.ptr, d_knw.ptr, ring, anchor, B, D, true, nullptr));
                S16_CUDA_OK(s16::kernels::launch_dspark_ring_attention(
                    d_q.ptr, d_qnw.ptr, d_swa_out.ptr, ring, anchor, B, Hq, nullptr));
                std::vector<s16::bf16_t> kv, out;
                storage.download(kv);
                d_swa_out.download(out);
                return std::pair{kv, out};
            };
            S16_GPU_CHECK(run(false) == run(true), "cached RoPE and vector KV preserve ring and output bits");
        }
        // Equal logits give a closed-form mean for each causal window. Use
        // fused [K|V] stride and wrap around the committed ring mid-chunk.
        {
            constexpr uint32_t window = 16u, anchor = 21u;
            std::vector<s16::bf16_t> fused((window + 3u * B) * 2u * D, s16::bf16_t::from_float(0.0f));
            for (uint32_t t = 0; t < window + 3u * B; ++t) {
                std::fill_n(fused.data() + t * 2u * D + D, D,
                            s16::bf16_t::from_float(static_cast<float>(anchor - window + t)));
            }
            DevBuf<s16::bf16_t> d_fused(fused), d_storage(fused.size());
            const s16::kernels::DsparkRingView ring{d_storage.ptr, window, Hkv, D, 10000.0f, 1e-5f};
            S16_CUDA_OK(s16::kernels::launch_dspark_ring_store(
                d_fused.ptr, d_fused.ptr + D, d_knw.ptr, ring, anchor - window, window, 2u * D, false, nullptr));
            std::vector<s16::bf16_t> committed;
            d_storage.download(committed);
            const auto* draft = d_fused.ptr + window * 2u * D;
            S16_CUDA_OK(s16::kernels::launch_dspark_ring_store(
                draft, draft + D, d_knw.ptr, ring, anchor, B, 2u * D, true, nullptr));
            S16_CUDA_OK(s16::kernels::launch_dspark_ring_attention(
                d_q.ptr, d_qnw.ptr, d_swa_out.ptr, ring, anchor, B, Hq, nullptr));
            std::vector<s16::bf16_t> via_ring;
            d_swa_out.download(via_ring);
            for (uint32_t t = 0; t < B; ++t) {
                const float expected = static_cast<float>(anchor + t) - 0.5f * (window - 1u);
                for (uint32_t i = 0; i < Hq * D; ++i) {
                    S16_GPU_CHECK(via_ring[t * Hq * D + i].to_float() == expected,
                                  "DSpark wraparound excludes evicted context and future draft keys");
                }
            }
            // Each continuation must see exactly the preceding suffixes,
            // even once the proposal span exceeds the committed window.
            for (uint32_t offset : {B, 2u * B}) {
                std::vector<s16::kernels::DsparkRow> rows;
                for (uint32_t t = 0; t < B; ++t)
                    rows.push_back({0u, anchor + offset + t, offset + t, 0u});
                DevBuf<s16::kernels::DsparkRow> d_rows(rows);
                auto next = ring;
                next.rows = d_rows.ptr;
                next.slot_stride = fused.size();
                draft += B * 2u * D;
                S16_CUDA_OK(s16::kernels::launch_dspark_ring_store(
                    draft, draft + D, d_knw.ptr, next, 0u, B, 2u * D, true, nullptr));
                S16_CUDA_OK(s16::kernels::launch_dspark_ring_attention(
                    d_q.ptr, d_qnw.ptr, d_swa_out.ptr, next, 0u, B, Hq, nullptr));
                d_swa_out.download(via_ring);
                for (uint32_t t = 0; t < B; ++t) {
                    const float expected = static_cast<float>(anchor + offset + t) - 0.5f * (window - 1u);
                    for (uint32_t i = 0; i < Hq * D; ++i)
                        S16_GPU_CHECK(via_ring[t * Hq * D + i].to_float() == expected,
                                      "DSpark continuation reads all visible draft suffixes");
                }
            }
            std::vector<s16::bf16_t> after;
            d_storage.download(after);
            S16_GPU_CHECK(std::equal(committed.begin(), committed.begin() + window * 2u * D, after.begin()),
                          "three DSpark proposal blocks preserve all committed ring positions");
        }

        // Slots arrive out of order and own different context lengths,
        // absolute positions and draft depths. Use a sentinel in the unused slot.
        {
            using Row = s16::kernels::DsparkRow;
            constexpr uint32_t window = 16u;
            constexpr size_t stride = (window + B) * 2u * D;
            std::vector<Row> context, draft;
            for (uint32_t t = 0u; t < window; ++t) context.push_back({2u, 2u + t, t, 0u});
            context.push_back({0u, 0u, 0u, 1u});
            draft.push_back({2u, 18u, 0u, 0u, 13u}); // only positions 13..18 are current
            for (uint32_t t = 0u; t < B; ++t) draft.push_back({0u, 1u + t, t, 1u});
            std::vector<s16::bf16_t> values;
            for (const auto* rows : {&context, &draft}) {
                for (const auto& row : *rows) {
                    const float v = (row.slot == 0u ? 32.0f : 0.0f) + row.pos;
                    values.insert(values.end(), D, s16::bf16_t::from_float(v));
                }
            }
            DevBuf<s16::bf16_t> d_values(values), d_keys(values.size());
            DevBuf<s16::bf16_t> d_store(3u * stride), d_query(draft.size() * Hq * D), d_out(draft.size() * Hq * D);
            DevBuf<Row> d_context(context), d_draft(draft);
            s16::kernels::DsparkRingView ring{d_store.ptr, window, Hkv, D, 10000.0f, 1e-5f, d_context.ptr, stride};
            S16_CUDA_OK(s16::kernels::launch_dspark_ring_store(
                d_keys.ptr, d_values.ptr, d_knw.ptr, ring, 0u, static_cast<uint32_t>(context.size()),
                D, false, nullptr));
            ring.rows = d_draft.ptr;
            S16_CUDA_OK(s16::kernels::launch_dspark_ring_store(
                d_keys.ptr, d_values.ptr + context.size() * D, d_knw.ptr, ring, 0u,
                static_cast<uint32_t>(draft.size()), D, true, nullptr));
            S16_CUDA_OK(s16::kernels::launch_dspark_ring_attention(
                d_query.ptr, d_qnw.ptr, d_out.ptr, ring, 0u, static_cast<uint32_t>(draft.size()), Hq, nullptr));
            std::vector<s16::bf16_t> got, stored;
            d_out.download(got);
            d_store.download(stored);
            for (size_t i = stride; i < 2u * stride; ++i)
                S16_GPU_CHECK(stored[i].to_float() == 0.0f, "DSpark unused slot unchanged");
            for (size_t i = 0; i < got.size(); ++i) {
                const auto& row = draft[i / (Hq * D)];
                const float expected = row.slot == 0u ? 32.0f + row.pos * 0.5f : 15.5f;
                S16_GPU_CHECK(got[i].to_float() == expected, "DSpark ragged batch uses each slot's own history");
            }
        }

        /* VanillaMarkov(512) + confidence_head */
        const uint32_t V_loc = 256u, H_d = 256u, R_m = 512u;
        std::vector<float>       base_l(B * V_loc);
        std::vector<s16::bf16_t> h_dr(B * H_d), mw1(V_loc * R_m), mw2(V_loc * R_m);
        std::vector<s16::bf16_t> cw(H_d + R_m), cb = {s16::bf16_t::from_float(0.15f)};
        for (auto& x : base_l) x = rand_uniform(rng, -2.0f, 2.0f);
        for (auto& x : h_dr)   x = s16::bf16_t::from_float(rand_uniform(rng, -0.5f, 0.5f));
        for (auto& x : mw1)    x = s16::bf16_t::from_float(rand_uniform(rng, -0.25f, 0.25f));
        for (auto& x : mw2)    x = s16::bf16_t::from_float(rand_uniform(rng, -0.25f, 0.25f));
        for (auto& x : cw)     x = s16::bf16_t::from_float(rand_uniform(rng, -0.2f, 0.2f));

        DevBuf<float>       d_bl(base_l), d_conf_out(B);
        DevBuf<s16::bf16_t> d_hdr(h_dr), d_mw1(mw1), d_mw2(mw2), d_cw(cw), d_cb(cb);
        DevBuf<int32_t>     d_dtoks(B);

        S16_CUDA_OK(s16::kernels::launch_dspark_markov512_confidence(
            d_bl.ptr, d_hdr.ptr, d_mw1.ptr, d_mw2.ptr, d_cw.ptr, d_cb.ptr,
            7, d_dtoks.ptr, d_conf_out.ptr, V_loc, 0u, H_d, R_m, nullptr));
        S16_CUDA_OK(cudaDeviceSynchronize());

        std::vector<int32_t> g_dtoks;
        std::vector<float>   g_confs;
        d_dtoks.download(g_dtoks);
        d_conf_out.download(g_confs);

        int32_t prev = 7;
        float max_conf_diff = 0.0f;
        for (uint32_t step = 0u; step < B; ++step) {
            float c_dot = cb[0].to_float();
            for (uint32_t d = 0u; d < H_d; ++d) {
                c_dot += h_dr[step * H_d + d].to_float() * cw[d].to_float();
            }
            for (uint32_t r = 0u; r < R_m; ++r) {
                c_dot += mw1[static_cast<size_t>(prev) * R_m + r].to_float() * cw[H_d + r].to_float();
            }
            const float ref_conf = 1.0f / (1.0f + std::exp(-c_dot));
            max_conf_diff = std::max(max_conf_diff, std::fabs(g_confs[step] - ref_conf));

            float best_l = -1e30f;
            int32_t best_v = 0;
            for (uint32_t vv = 0u; vv < V_loc; ++vv) {
                float lv = base_l[step * V_loc + vv];
                for (uint32_t r = 0u; r < R_m; ++r) {
                    lv += mw1[static_cast<size_t>(prev) * R_m + r].to_float() *
                          mw2[static_cast<size_t>(vv) * R_m + r].to_float();
                }
                if (lv > best_l) { best_l = lv; best_v = static_cast<int32_t>(vv); }
            }
            S16_GPU_CHECK(g_dtoks[step] == best_v, "DSpark BF16 VanillaMarkov(512) 7-token chain exact match");
            prev = best_v;
        }
        S16_GPU_CHECK(max_conf_diff <= 1e-5f, "DSpark confidence_head matches CPU reference");

        /* Smoke-verify MoonViT3d patch + 2D-RoPE MHA + 2x2 PatchMerger execution on silicon */
        DevBuf<float>       d_rgb(1u * 3u * 28u * 28u);
        DevBuf<s16::bf16_t> d_pconv(64u * 3u * 14u * 14u), d_pemb(64u * 64u * 64u), d_patches(4u * 64u);
        DevBuf<s16::bf16_t> d_qkv(4u * 3u * 2u * 128u), d_vit_attn(4u * 256u), d_merged(1u * 256u);
        S16_CUDA_OK(s16::kernels::launch_moonvit3d_patch_and_2drope_attn(
            d_rgb.ptr, d_pconv.ptr, d_pemb.ptr, d_patches.ptr, 1u, 28u, 28u, 14u, 64u, nullptr));
        S16_CUDA_OK(s16::kernels::launch_moonvit3d_2drope_mha(
            d_qkv.ptr, d_vit_attn.ptr, 1u, 2u, 2u, 2u, 128u, 10000.0f, nullptr));
        S16_CUDA_OK(s16::kernels::launch_patch_merger_2x2_and_scatter(
            d_patches.ptr, d_merged.ptr, 1u, 2u, 2u, 64u, nullptr));
        S16_CUDA_OK(cudaDeviceSynchronize());
        std::printf("  [PASS] DSpark (SWA-2048 diff=%.2e, Markov512 7/7 exact, conf=%.2e) & MoonViT3d\n",
                    max_swa_diff, max_conf_diff);
    }

    /* 6C: 16-Way Vocab-Sharded GPU Gumbel-Max & Nucleus Tree-Verify vs s16::cpu_ref::verify_speculative_tree_ref! */
    {
        constexpr uint32_t V       = 512u; /* 16 GPU shards x 32 cols/shard */
        constexpr uint32_t V_loc   = V / 16u;
        constexpr uint32_t W       = 9u;
        constexpr uint32_t GWordsL = (V_loc + 31u) / 32u;

        s16::WireTreeCmd tree{};
        tree.slot        = 2;
        tree.base_pos    = 20;
        tree.num_nodes   = W;
        tree.temperature = 0.85f;
        tree.philox_seed = 0xCAFEBABE121A516FULL;

        const int32_t  t_ids[W] = { 17,  5, 131, 277, 490,  64, 319, 412,  98};
        const int16_t  t_par[W] = { -1,  0,   0,   0,   0,   2,   2,   4,   1};
        const uint16_t t_dep[W] = {  0,  1,   1,   1,   1,   2,   2,   2,   2};
        for (uint16_t i = 0u; i < W; ++i) {
            tree.nodes[i] = {t_ids[i], t_par[i], t_dep[i], 0.5f, 0.9f};
        }

        std::vector<float> full_logits(W * V);
        for (auto& lv : full_logits) lv = rand_uniform(rng, -2.0f, 2.2f);
        for (uint16_t c = 1u; c < W; ++c) {
            const uint16_t p = static_cast<uint16_t>(tree.nodes[c].parent_idx);
            full_logits[static_cast<size_t>(p) * V + static_cast<size_t>(tree.nodes[c].token_id)] += 4.6f;
        }

        /* Part 1: Fast-Path 16-Shard GPU Gumbel-Max (top_p = 1.0, 8 B/row PAIR_AG16) */
        tree.top_p       = 1.0f;
        tree.verify_mode = static_cast<uint8_t>(s16::SpecVerifyMode::kSharedGumbel);
        uint32_t gumbel_matches = 0u;

        for (uint64_t step = 0ULL; step < 12ULL; ++step) {
            tree.philox_step = step;
            const auto cpu_out = oracle_verify_speculative_tree_ref(tree, full_logits.data(), V);

            std::vector<uint64_t> seeds(W, tree.philox_seed), steps(W, tree.philox_step), pos(W);
            std::vector<float>    temps(W, tree.temperature);
            for (uint16_t u = 0u; u < W; ++u) {
                pos[u] = static_cast<uint64_t>(tree.base_pos) + tree.nodes[u].depth;
            }
            DevBuf<uint64_t> d_seeds(seeds), d_steps(steps), d_pos(pos);
            DevBuf<float>    d_temps(temps);
            std::vector<float> maxima(W);
            for (uint32_t u = 0; u < W; ++u) {
                const auto* row = full_logits.data() + size_t(u) * V;
                maxima[u] = *std::max_element(row, row + V);
            }
            DevBuf<float> d_maxima(maxima);

            std::vector<s16::kernels::ShardedGumbelWinner> ag16(W * 16u);
            for (uint32_t r = 0u; r < 16u; ++r) {
                std::vector<float> loc_l(W * V_loc);
                for (uint32_t u = 0u; u < W; ++u) {
                    std::memcpy(loc_l.data() + u * V_loc,
                                full_logits.data() + u * V + r * V_loc,
                                V_loc * sizeof(float));
                }
                DevBuf<float>                             d_loc(loc_l);
                DevBuf<s16::kernels::ShardedGumbelWinner> d_win(W);
                S16_CUDA_OK(s16::kernels::launch_gpu_sharded_penalty_grammar_gumbel_max(
                    d_loc.ptr, nullptr, nullptr, nullptr, nullptr,
                    nullptr, nullptr, nullptr,
                    d_seeds.ptr, d_steps.ptr, d_pos.ptr, d_temps.ptr, d_maxima.ptr, nullptr, nullptr,
                    d_win.ptr, W, V_loc, r * V_loc, GWordsL, 0, nullptr));
                std::vector<s16::kernels::ShardedGumbelWinner> rw;
                d_win.download(rw);
                for (uint32_t u = 0u; u < W; ++u) ag16[u * 16u + r] = rw[u];
            }

            /* Run Phase 1 GPU speculative tree walk over the 16x8 B PAIR_AG16 winners! */
            std::vector<s16::WireTreeCmd> h_cmd = {tree};
            DevBuf<s16::WireTreeCmd>                   d_cmd(h_cmd);
            DevBuf<s16::kernels::ShardedGumbelWinner>  d_ag16(ag16);
            DevBuf<s16::kernels::GpuTreeVerifyOutcome> d_out32(1u);
            S16_CUDA_OK(s16::kernels::launch_gpu_sharded_nucleus_tree_verify(
                d_cmd.ptr, nullptr, nullptr, nullptr, nullptr, nullptr,
                nullptr, nullptr, nullptr, nullptr, nullptr, nullptr,
                d_ag16.ptr, nullptr, nullptr, nullptr, nullptr, d_out32.ptr,
                W, V_loc, 0u, GWordsL, -1, 0, 0.0f, 0.0f, 1u, nullptr));
            S16_CUDA_OK(cudaDeviceSynchronize());

            std::vector<s16::kernels::GpuTreeVerifyOutcome> g_out;
            d_out32.download(g_out);
            if (g_out[0].accepted_leaf_idx == cpu_out.accepted_leaf_idx &&
                g_out[0].committed_count == cpu_out.committed_count &&
                g_out[0].accepted_path_mask == cpu_out.accepted_path_mask &&
                g_out[0].bonus_token_id == cpu_out.bonus_token_id) {
                ++gumbel_matches;
            }
        }
        S16_GPU_CHECK(gumbel_matches == 12u,
                      "16-shard GPU Gumbel-Max + Phase-1 GPU tree walk matches s16::cpu_ref 12/12");

        // Exercise the actual distributed cutoff search. The tree-walk test
        // below supplies oracle cutoffs and cannot detect a bad refinement.
        {
            using namespace s16::kernels;
            constexpr uint32_t rows = 5, shards = 16, width = 10240, vocab = shards * width;
            constexpr float temp = 0.85f;
            std::vector<float> scores(shards * rows * width), maxima(rows, -INFINITY);
            std::vector<std::vector<std::pair<float, int32_t>>> sorted(rows);
            for (uint32_t u = 0; u < rows; ++u) {
                for (uint32_t id = 0; id < vocab; ++id) {
                    float z = 0;
                    switch (u) {
                        case 0: z = 7.0f; break; // one tie spanning every rank
                        case 1: z = id == 13 ? 8.0f : (id % 97 == 0 ? 2.0f : -INFINITY); break;
                        case 2: z = id % 997 == 5 ? 33.0f - (id % 19) * 0.001f : -INFINITY; break;
                        case 3: z = id == vocab - 1 ? -1.0f : -100.0f; break;
                        default: z = id % 1024 == 7 ? -3.0f : -INFINITY; break;
                    }
                    scores[((id / width) * rows + u) * width + id % width] = z;
                    maxima[u] = std::max(maxima[u], z);
                    if (std::isfinite(z)) sorted[u].emplace_back(z, static_cast<int32_t>(id));
                }
                for (auto& [z, token] : sorted[u]) {
                    (void)token;
                    const double scaled = (static_cast<double>(z) - maxima[u]) / temp;
                    z = scaled < -87.0 ? -INFINITY : static_cast<float>(scaled);
                }
                std::erase_if(sorted[u], [](const auto& item) { return !std::isfinite(item.first); });
                std::sort(sorted[u].begin(), sorted[u].end(), [](const auto& a, const auto& b) {
                    return a.first != b.first ? a.first > b.first : a.second < b.second;
                });
            }
            DevBuf<float> d_scores(scores), d_max(maxima);
            DevBuf<NucleusRadixBins> d_bins(rows * shards);
            DevBuf<NucleusRadixRow> d_state(rows);
            std::vector<NucleusRadixBins> bins(rows * shards);
            std::vector<NucleusRadixRow> state(rows);
            bool normalized = false;
            auto collect = [&](uint32_t bits, uint32_t shift, bool mass) {
                d_state.upload(state);
                for (uint32_t r = 0; r < shards; ++r) {
                    S16_CUDA_OK(launch_gpu_sharded_nucleus_radix(
                        d_scores.ptr + r * width * rows, normalized ? nullptr : d_max.ptr,
                        temp, d_state.ptr, d_bins.ptr + r * rows, rows, width,
                        r * width, bits, shift, mass, nullptr));
                }
                normalized = true;
                S16_CUDA_OK(cudaMemcpy(bins.data(), d_bins.ptr, bins.size() * sizeof(NucleusRadixBins),
                                       cudaMemcpyDeviceToHost));
                return true;
            };
            for (const auto& [k, p] : {std::pair{-1, 0.95f}, {12001, 0.5f}, {37, 1.0f}}) {
                float tau[rows]{};
                int32_t tie[rows]{};
                S16_GPU_CHECK(select_nucleus_cutoff(rows, shards, vocab, k, p, state.data(),
                              bins.data(), collect, tau, tie), "sharded radix search returned a cutoff");
                for (uint32_t u = 0; u < rows; ++u) {
                    const size_t n = k > 0 ? std::min<size_t>(k, sorted[u].size()) : sorted[u].size();
                    double total = 0, cumulative = 0;
                    for (size_t i = 0; i < n; ++i) total += std::exp(double(sorted[u][i].first));
                    size_t last = 0;
                    for (; last + 1 < n; ++last) {
                        cumulative += std::exp(double(sorted[u][last].first));
                        if (cumulative >= p * total) break;
                    }
                    S16_GPU_CHECK(tau[u] == sorted[u][last].first && tie[u] == sorted[u][last].second,
                                  "sharded post-top-k nucleus includes crossing token in global ID order");
                }
            }
            std::printf("  [PASS] Sharded radix nucleus and top-k, 15 exact production-width cutoffs\n");
        }

        /* Part 2: 16-Shard GPU Nucleus (top_p = 0.85) across kSharedGumbel, kBlockVerify, kOtFork! */
        tree.top_p = 0.85f;
        uint32_t nucleus_matches = 0u;
        const std::array<s16::SpecVerifyMode, 3> modes = {
            s16::SpecVerifyMode::kSharedGumbel,
            s16::SpecVerifyMode::kBlockVerify,
            s16::SpecVerifyMode::kOtFork
        };

        for (auto mode : modes) {
            tree.verify_mode = static_cast<uint8_t>(mode);
            for (uint64_t step = 0ULL; step < 4ULL; ++step) {
                tree.philox_step = 100ULL + step;
                const auto cpu_out = oracle_verify_speculative_tree_ref(tree, full_logits.data(), V);

                /* Resolve exact nucleus threshold tau & kept sum_exp Z across the 16 shards, then run
                 * live GPU Phase 0 across all 16 shards + live GPU Phase 1 tree walk! */
                std::vector<float>   tau_vec(W), z_sum_vec(W), child_probs(W * 32u, 0.0f);
                std::vector<int32_t> tie_vec(W);
                std::vector<float>   piv_lo(W), piv_hi(W);
                const float inv_t = 1.0f / tree.temperature;

                for (uint32_t u = 0u; u < W; ++u) {
                    struct Item { float z; int32_t v; };
                    std::vector<Item> items(V);
                    float mx = -1e30f;
                    for (uint32_t v = 0u; v < V; ++v) {
                        items[v] = {full_logits[u * V + v] * inv_t, static_cast<int32_t>(v)};
                        mx       = std::max(mx, items[v].z);
                    }
                    piv_hi[u] = mx;
                    piv_lo[u] = mx - 24.0f;
                    std::sort(items.begin(), items.end(), [](const Item& a, const Item& b) {
                        return (a.z != b.z) ? (a.z > b.z) : (a.v < b.v);
                    });
                    double tot_e = 0.0;
                    for (const auto& it : items) tot_e += std::exp(static_cast<double>(it.z - mx));
                    double cum = 0.0;
                    size_t keep = 0u;
                    for (; keep < V; ++keep) {
                        cum += std::exp(static_cast<double>(items[keep].z - mx)) / tot_e;
                        if (cum >= static_cast<double>(tree.top_p)) { ++keep; break; }
                    }
                    if (keep == 0u) keep = 1u;
                    tau_vec[u] = items[keep - 1u].z;
                    tie_vec[u] = items[keep - 1u].v;
                    double kept_e = 0.0;
                    for (size_t i = 0u; i < keep; ++i) {
                        kept_e += std::exp(static_cast<double>(items[i].z - mx));
                    }
                    z_sum_vec[u] = static_cast<float>(kept_e);
                    for (uint16_t c = static_cast<uint16_t>(u + 1u); c < W; ++c) {
                        if (tree.nodes[c].parent_idx == static_cast<int16_t>(u)) {
                            const int32_t ctok = tree.nodes[c].token_id;
                            const float cz = full_logits[u * V + static_cast<size_t>(ctok)] * inv_t;
                            if (cz > tau_vec[u] || (cz == tau_vec[u] && ctok <= tie_vec[u])) {
                                child_probs[u * 32u + c] =
                                    static_cast<float>(std::exp(static_cast<double>(cz - mx)) / kept_e);
                            }
                        }
                    }
                }

                std::vector<s16::WireTreeCmd> h_cmd = {tree};
                DevBuf<s16::WireTreeCmd> d_cmd(h_cmd);
                DevBuf<float>            d_plo(piv_lo), d_phi(piv_hi), d_tau(tau_vec), d_z(z_sum_vec);
                DevBuf<float>            d_cprobs(child_probs);
                DevBuf<int32_t>          d_tie(tie_vec);

                std::vector<s16::kernels::ShardedGumbelWinner> ag16_kept(W * 16u), ag16_resid(W * 16u);
                for (uint32_t r = 0u; r < 16u; ++r) {
                    std::vector<float> loc_l(W * V_loc);
                    for (uint32_t u = 0u; u < W; ++u) {
                        std::memcpy(loc_l.data() + u * V_loc,
                                    full_logits.data() + u * V + r * V_loc,
                                    V_loc * sizeof(float));
                    }
                    DevBuf<float>                                   d_loc(loc_l);
                    DevBuf<s16::kernels::ShardedNucleusAr16Summary> d_sum64(W);
                    DevBuf<s16::kernels::ShardedGumbelWinner>       d_kw(W), d_rw(W);
                    S16_CUDA_OK(s16::kernels::launch_gpu_sharded_nucleus_tree_verify(
                        d_cmd.ptr, d_loc.ptr, nullptr, nullptr, nullptr, nullptr,
                        d_plo.ptr, d_phi.ptr, d_tau.ptr, d_tie.ptr, d_z.ptr, nullptr,
                        nullptr, nullptr, d_sum64.ptr, d_kw.ptr, d_rw.ptr, nullptr,
                        W, V_loc, r * V_loc, GWordsL, -1, 0, 0.0f, 0.0f, 0u, nullptr));
                    std::vector<s16::kernels::ShardedGumbelWinner> hkw, hrw;
                    d_kw.download(hkw);
                    d_rw.download(hrw);
                    for (uint32_t u = 0u; u < W; ++u) {
                        ag16_kept[u * 16u + r]  = hkw[u];
                        ag16_resid[u * 16u + r] = hrw[u];
                    }
                }

                DevBuf<s16::kernels::ShardedGumbelWinner>  d_ak(ag16_kept), d_ar(ag16_resid);
                DevBuf<s16::kernels::GpuTreeVerifyOutcome> d_out32(1u);
                S16_CUDA_OK(s16::kernels::launch_gpu_sharded_nucleus_tree_verify(
                    d_cmd.ptr, nullptr, nullptr, nullptr, nullptr, nullptr,
                    nullptr, nullptr, nullptr, nullptr, nullptr, d_cprobs.ptr,
                    d_ak.ptr, d_ar.ptr, nullptr, nullptr, nullptr, d_out32.ptr,
                    W, V_loc, 0u, GWordsL, -1, 0, 0.0f, 0.0f, 1u, nullptr));
                S16_CUDA_OK(cudaDeviceSynchronize());

                std::vector<s16::kernels::GpuTreeVerifyOutcome> g_out;
                d_out32.download(g_out);
                if (g_out[0].accepted_leaf_idx == cpu_out.accepted_leaf_idx &&
                    g_out[0].committed_count == cpu_out.committed_count &&
                    g_out[0].accepted_path_mask == cpu_out.accepted_path_mask &&
                    g_out[0].bonus_token_id == cpu_out.bonus_token_id) {
                    ++nucleus_matches;
                }
            }
        }
        S16_GPU_CHECK(nucleus_matches == 12u,
                      "16-shard GPU Nucleus Tree-Verify (kSharedGumbel/kBlockVerify/kOtFork) matches s16::cpu_ref 12/12");
        std::printf("  [PASS] 16-Way Sharded GPU Gumbel-Max (12/12) & Nucleus Tree-Verify (12/12 exact match!)\n");
    }
}

void test_batched_stochastic_tree_verify() {
    using namespace s16;
    using namespace s16::kernels;
    using Winner = ShardedGumbelWinner;
    constexpr uint32_t rows = 128, shards = 16, width = 10240, vocab = shards * width;
    constexpr uint16_t widths[] = {1, 3, 8, 12, 16, 24, 32, 32};
    for (uint32_t count : {8u, 32u}) {
        std::vector<WireTreeCmd> trees(count);
        std::vector<uint32_t> starts(count + 1u);
        std::vector<NucleusSampling> params(rows);
        std::vector<float> logits(rows * vocab, -INFINITY), maxima(rows, -INFINITY);
        for (uint32_t t = 0; t < count; ++t) {
            auto& tree = trees[t];
            tree.slot = static_cast<int32_t>(count - t - 1u);
            tree.base_pos = 4093 + 97 * t;
            tree.num_nodes = count == 8 ? widths[t] : static_cast<uint16_t>(1 + 2 * (t % 4));
            tree.verify_mode = static_cast<uint8_t>(SpecVerifyMode::kSharedGumbel);
            tree.philox_seed = 0x124acefe998a00ffULL + t;
            tree.philox_step = (1ULL << 33u) + 7u * t;
            starts[t + 1u] = starts[t] + tree.num_nodes;
            const float temp = t == 1 ? 1e-8f : 0.45f + 0.15f * (t % 6);
            const int k = count == 32 && t % 3 != 1 ? 11 + int(t) : -1;
            const float p = t == 1 || (k > 0 && !(t % 2)) ? 1.f : 0.61f + 0.07f * (t % 5);
            tree.temperature = 1.f; // The radix kernel already centers and scales each row.
            tree.top_p = p;
            for (uint16_t i = 0; i < tree.num_nodes; ++i) {
                const auto tok = static_cast<int32_t>((t * 3119u + i * 12347u) % vocab);
                tree.nodes[i] = {tok, static_cast<int16_t>(i - 1), i, 0.7f, 0.8f};
            }
            S16_GPU_CHECK(tree.validate_topology(), "batched verification input tree");
            for (uint16_t i = 0; i < tree.num_nodes; ++i) {
                const uint32_t u = starts[t] + i;
                params[u] = {temp, p, k};
                // Input to the radix step is already masked and penalized. Include
                // empty shards, score ties spanning ranks and forced accepted edges.
                auto put = [&](uint32_t id, float z) {
                    logits[((id / width) * rows + u) * width + id % width] = z;
                    maxima[u] = std::max(maxima[u], z);
                };
                for (uint32_t j = 0; j < 137; ++j) {
                    if ((j + u) % 5 == 0) continue;
                    const auto id = (j * 11237u + 673u * u) % vocab;
                    const float penalty = (id + t) % 7 == 0 ? 0.25f * (1u + (t % 3)) : 0.f;
                    put(id, 0.125f * ((j + u) % 23) - penalty);
                }
                if (i < 2 && i + 1 < tree.num_nodes) put(tree.nodes[i + 1].token_id, 45.f);
            }
        }
        S16_GPU_CHECK(starts.back() == rows, "batched trees fill the 128-row tile");

        DevBuf<WireTreeCmd> d_cmd(trees);
        DevBuf<NucleusSampling> d_params(params);
        DevBuf<NucleusRadixBins> d_bins(shards * rows);
        DevBuf<NucleusRadixRow> d_state(rows);
        DevBuf<float> d_max(maxima), d_scores(logits.size()), d_tau(rows);
        DevBuf<int32_t> d_tie(rows);
        DevBuf<Winner> d_local(shards * rows), d_gathered(shards * rows);
        DevBuf<GpuTreeVerifyOutcome> d_out(count);
        struct Results {
            std::vector<float> tau;
            std::vector<int32_t> tie;
            std::vector<Winner> winners;
            std::vector<GpuTreeVerifyOutcome> outcomes;
        };
        auto verify = [&](bool packed) {
            Results result;
            result.tau.resize(rows);
            result.tie.resize(rows);
            result.winners.resize(shards * rows);
            d_scores.upload(logits);
            S16_CUDA_OK(cudaMemset(d_out.ptr, packed ? 0xff : 0, count * sizeof(GpuTreeVerifyOutcome)));
            S16_CUDA_OK(cudaMemset(d_local.ptr, packed ? 0xff : 0, rows * shards * sizeof(Winner)));
            const uint32_t group = packed ? count : 1u;
            for (uint32_t begin = 0; begin < count; begin += group) {
                const uint32_t base = starts[begin], n = starts[begin + group] - base;
                std::vector<NucleusRadixBins> bins(shards * n);
                std::vector<NucleusRadixRow> state(n);
                const auto cfg = params[base];
                uint32_t rounds = 0;
                auto launch = [&](uint32_t bits, uint32_t shift, bool mass, bool histogram) {
                    d_state.upload(state);
                    for (uint32_t r = 0; r < shards; ++r) {
                        S16_CUDA_OK(launch_gpu_sharded_nucleus_radix(
                            d_scores.ptr + (r * rows + base) * width, rounds ? nullptr : d_max.ptr + base,
                            cfg.temperature, d_state.ptr, histogram ? d_bins.ptr + r * n : nullptr,
                            n, width, r * width, bits, shift, mass, nullptr,
                            packed ? d_params.ptr + base : nullptr));
                    }
                };
                auto collect = [&](uint32_t bits, uint32_t shift, bool mass) {
                    launch(bits, shift, mass, true);
                    ++rounds;
                    S16_CUDA_OK(cudaMemcpy(bins.data(), d_bins.ptr, bins.size() * sizeof(bins[0]),
                                           cudaMemcpyDeviceToHost));
                    return true;
                };
                S16_GPU_CHECK(select_nucleus_cutoff(n, shards, vocab, cfg.top_k, cfg.top_p,
                              state.data(), bins.data(), collect, result.tau.data() + base,
                              result.tie.data() + base, packed ? params.data() + base : nullptr),
                              "GPU distributed nucleus selection");
                if (!rounds) launch(0u, 0u, false, false); // Untruncated tiny temperature.
                if (packed) {
                    S16_GPU_CHECK(rounds == (count == 8 ? 7u : 14u), "one radix pass per active cutoff");
                }
                d_tau.upload(result.tau);
                d_tie.upload(result.tie);
                for (uint32_t t = begin; t < begin + group; ++t) {
                    const uint32_t u = starts[t];
                    for (uint32_t r = 0; r < shards; ++r) {
                        S16_CUDA_OK(launch_gpu_sharded_nucleus_tree_verify(
                            d_cmd.ptr + t, d_scores.ptr + (r * rows + u) * width, nullptr, nullptr,
                            nullptr, nullptr, nullptr, nullptr, d_tau.ptr + u, d_tie.ptr + u,
                            nullptr, nullptr, nullptr, nullptr, nullptr,
                            d_local.ptr + r * n + (u - base), nullptr, nullptr,
                            trees[t].num_nodes, width, r * width, width / 32, params[u].top_k,
                            0, 0.f, 0.f, 0u, nullptr));
                    }
                }
                std::vector<Winner> raw(shards * n);
                S16_CUDA_OK(cudaMemcpy(raw.data(), d_local.ptr, raw.size() * sizeof(Winner),
                                       cudaMemcpyDeviceToHost));
                for (uint32_t u = 0; u < n; ++u)
                    for (uint32_t r = 0; r < shards; ++r)
                        result.winners[(base + u) * shards + r] = raw[r * n + u];
                d_gathered.upload(result.winners);
                for (uint32_t t = begin; t < begin + group; ++t) {
                    const uint32_t u = starts[t];
                    S16_CUDA_OK(launch_gpu_sharded_nucleus_tree_verify(
                        d_cmd.ptr + t, nullptr, nullptr, nullptr, nullptr, nullptr,
                        nullptr, nullptr, nullptr, nullptr, nullptr, nullptr,
                        d_gathered.ptr + u * shards, nullptr, nullptr, nullptr, nullptr, d_out.ptr + t,
                        trees[t].num_nodes, width, 0u, width / 32, params[u].top_k, 0, 0.f, 0.f, 1u, nullptr));
                }
            }
            d_out.download(result.outcomes);
            return result;
        };
        const auto serial = verify(false);
        const auto batch = verify(true);
        const auto same = [](const auto& a, const auto& b) {
            return a.size() == b.size() && !std::memcmp(a.data(), b.data(), a.size() * sizeof(a[0]));
        };
        S16_GPU_CHECK(same(serial.tau, batch.tau) && same(serial.tie, batch.tie),
                      "packed 128-row nucleus cutoffs equal per-tree cutoffs bit for bit");
        S16_GPU_CHECK(same(serial.winners, batch.winners), "packed per-shard Philox winners match");
        S16_GPU_CHECK(same(serial.outcomes, batch.outcomes), "packed GPU tree walks match per-tree walks");
        for (uint32_t t = 0; t < count; ++t) {
            const auto& out = batch.outcomes[t];
            S16_GPU_CHECK(out.slot == trees[t].slot && out.philox_step_used == trees[t].philox_step &&
                          out.committed_count >= std::min<uint16_t>(trees[t].num_nodes, 3u) &&
                          out.bonus_token_id >= 0 && out.bonus_token_id < static_cast<int32_t>(vocab),
                          "packed tree retains metadata and traverses forced edges");
        }
    }
}

double cosine_similarity_f32(const float* a, const float* b, size_t n) noexcept {
    double dot = 0.0, na = 0.0, nb = 0.0;
    for (size_t i = 0u; i < n; ++i) {
        const double va = static_cast<double>(a[i]);
        const double vb = static_cast<double>(b[i]);
        dot += va * vb;
        na  += va * va;
        nb  += vb * vb;
    }
    if (na <= 1e-30 || nb <= 1e-30) return (na == nb) ? 1.0 : 0.0;
    return dot / (std::sqrt(na) * std::sqrt(nb));
}

/* 7. Production Kimi K3.1 Pro TP=16 BF16 Dense Projections Across M in {1, 8, 24, 128, 2048} */
void test_07_production_tp16_bf16_shapes() {
    uint64_t rng = 0x716810240ULL;
    constexpr uint32_t kMaxM = 2048u;
    constexpr uint32_t kMaxN = 10240u;
    constexpr uint32_t kMaxK = 7168u;

    std::vector<s16::bf16_t> h_a(static_cast<size_t>(kMaxM) * kMaxK);
    std::vector<s16::bf16_t> h_w(static_cast<size_t>(kMaxN) * kMaxK);
    for (auto& v : h_a) v = s16::bf16_t::from_float(rand_uniform(rng, -0.85f, 0.85f));
    for (auto& v : h_w) v = s16::bf16_t::from_float(rand_uniform(rng, -0.45f, 0.45f));

    DevBuf<s16::bf16_t> d_a(h_a), d_w(h_w);
    DevBuf<float>       d_out_f32(static_cast<size_t>(kMaxM) * kMaxN);
    DevBuf<s16::bf16_t> d_out_bf16(static_cast<size_t>(kMaxM) * kMaxN);

    const std::array<uint32_t, 7> kNs = {56u, 224u, 384u, 768u, 1536u, 7168u, 10240u};
    const std::array<uint32_t, 5> kKs = {384u, 768u, 1536u, 3584u, 7168u};
    const std::array<uint32_t, 8> kMs = {1u, 4u, 8u, 16u, 24u, 32u, 128u, 2048u};

    float max_f32_rel  = 0.0f;
    float max_bf16_rel = 0.0f;
    uint32_t total_runs = 0u;

    std::vector<float>       gpu_row_f32;
    std::vector<s16::bf16_t> gpu_row_bf16;
    std::vector<float>       ref_row_f32;

    for (uint32_t N : kNs) {
        for (uint32_t K : kKs) {
            std::vector<float> greedy_f32;
            std::vector<s16::bf16_t> greedy_bf16;
            for (uint32_t M : kMs) {
                S16_CUDA_OK(s16::kernels::launch_gemm_bf16_sm121_f32(
                    d_a.ptr, d_w.ptr, d_out_f32.ptr, M, N, K, nullptr));
                S16_CUDA_OK(s16::kernels::launch_dense_gemm_bf16_or_mxfp8_wormhole(
                    d_a.ptr, nullptr, nullptr, d_w.ptr, nullptr, nullptr,
                    d_out_bf16.ptr, M, N, K, false, nullptr, nullptr, 0ULL, nullptr));
                ++total_runs;

                /* Sample interior + tile-boundary + final rows across full N columns */
                const uint32_t cand_rows[9] = {0u, 3u, 7u, 15u, 16u, 23u, 31u, 64u, M - 1u};
                gpu_row_f32.resize(N);
                gpu_row_bf16.resize(N);
                ref_row_f32.resize(N);

                uint32_t prev_r = 0xFFFFFFFFu;
                for (uint32_t r : cand_rows) {
                    if (r >= M || r == prev_r) continue;
                    prev_r = r;
                    S16_CUDA_OK(cudaMemcpy(
                        gpu_row_f32.data(),
                        d_out_f32.ptr + static_cast<size_t>(r) * N,
                        N * sizeof(float),
                        cudaMemcpyDeviceToHost));
                    S16_CUDA_OK(cudaMemcpy(
                        gpu_row_bf16.data(),
                        d_out_bf16.ptr + static_cast<size_t>(r) * N,
                        N * sizeof(s16::bf16_t),
                        cudaMemcpyDeviceToHost));

                    if (r == 0u && M == 1u) {
                        greedy_f32 = gpu_row_f32;
                        greedy_bf16 = gpu_row_bf16;
                    } else if (r == 0u && M <= 32u) {
                        S16_GPU_CHECK(greedy_f32 == gpu_row_f32 &&
                            std::memcmp(greedy_bf16.data(), gpu_row_bf16.data(), N * sizeof(s16::bf16_t)) == 0,
                            "BF16 projection differs between single and tree rows");
                    }

                    s16::cpu_ref::gemm_bf16_f32(
                        h_a.data() + static_cast<size_t>(r) * K,
                        h_w.data(),
                        ref_row_f32.data(),
                        1u, N, K);

                    double row_sq = 0.0;
                    for (uint32_t c = 0u; c < N; ++c) {
                        row_sq += static_cast<double>(ref_row_f32[c]) * static_cast<double>(ref_row_f32[c]);
                    }
                    const float row_rms = std::max(1.0f, static_cast<float>(std::sqrt(row_sq / static_cast<double>(N))));

                    for (uint32_t c = 0u; c < N; ++c) {
                        const float ref_v  = ref_row_f32[c];
                        max_f32_rel = std::max(max_f32_rel, std::fabs(gpu_row_f32[c] - ref_v) / row_rms);
                        const float ref_bf = s16::bf16_t::from_float(ref_v).to_float();
                        max_bf16_rel = std::max(
                            max_bf16_rel,
                            std::fabs(gpu_row_bf16[c].to_float() - ref_bf) / std::max(row_rms, std::fabs(ref_bf)));
                    }
                }
            }
        }
    }
    S16_GPU_CHECK(max_f32_rel <= 5e-5f,
                  "production TP=16 BF16 FP32-out GEMMs (M=1..2048) match s16::cpu_ref");
    S16_GPU_CHECK(max_bf16_rel <= 1.2e-2f,
                  "production TP=16 BF16 BF16-out GEMMs (M=1..2048) match s16::cpu_ref");
    std::printf("  [PASS] Production TP=16 BF16 Sweep (%u full GPU runs, N=56..10240, K=384..7168, M=1..2048): f32_rel=%.2e, bf16_rel=%.2e\n",
                total_runs, max_f32_rel, max_bf16_rel);
}

// Compare the same BF16 projection and router before and after partitioning
// rows. Include empty ranks, one valid row on the last rank and M_loc > 32.
void test_sp16_router(const s16::bf16_t* hidden, const s16::bf16_t* gate, const float* bias) {
    constexpr uint32_t W = 16u, E = 896u, H = 7168u, K = 16u, first = 224u;
    // The TP16 decode router owns 56 experts. Compare every output,
    // including partial row tiles, with 32 independent W=1 launches.
    {
        constexpr uint32_t cols = E / W;
        DevBuf<float> logits(32u * cols);
        for (uint32_t row = 0; row < 32u; ++row)
            S16_CUDA_OK(s16::kernels::launch_gemm_bf16_sm121_f32(hidden + row * H,
                gate + first * H, logits.ptr + row * cols, 1u, cols, H, nullptr));
        std::vector<float> ref, got;
        logits.download(ref);
        for (uint32_t rows = 2; rows <= 32u; ++rows) {
            S16_CUDA_OK(cudaMemset(logits.ptr, 0xff, logits.count * sizeof(float)));
            S16_CUDA_OK(s16::kernels::launch_gemm_bf16_sm121_f32(
                hidden, gate + first * H, logits.ptr, rows, cols, H, nullptr));
            logits.download(got);
            S16_GPU_CHECK(std::memcmp(ref.data(), got.data(), rows * cols * sizeof(float)) == 0,
                          "56-column router logits match W=1 bitwise for every tree width");
        }
    }
    constexpr s16::MoeExpertRange ranges[] = {{first, 112u}, {0u, 112u, 560u, 336u}, {112u, 448u}};
    const auto check_range = [&](s16::MoeExpertRange range, uint32_t m) {
        const uint32_t L = range.size();
        DevBuf<float> logits(m * E), weights(m * K), rw(m * K);
        DevBuf<uint16_t> ids(m * K), active(L);
        DevBuf<int32_t> offsets(L + 1u), rows(m * K), slots(m * K);
        DevBuf<uint32_t> count(1u);
        S16_CUDA_OK(s16::kernels::launch_gemm_bf16_sm121_f32(hidden, gate, logits.ptr, m, E, H, nullptr));
        S16_CUDA_OK(s16::kernels::launch_moe_router_topk16_from_logits_lpt_csr(
            logits.ptr, bias, ids.ptr, weights.ptr, offsets.ptr, rows.ptr, slots.ptr, rw.ptr,
            active.ptr, count.ptr, m, E, K, range, S16_K31_ROUTED_SCALING_FACTOR, nullptr));
        std::vector<float> ref_logits, ref_weights, got;
        std::vector<uint16_t> ref_ids, got_ids;
        std::vector<int32_t> ref_offsets, got_offsets, got_rows, got_slots;
        logits.download(ref_logits);
        weights.download(ref_weights);
        ids.download(ref_ids);
        offsets.download(ref_offsets);
        S16_CUDA_OK(cudaMemset(logits.ptr, 0xff, m * E * sizeof(float)));
        S16_CUDA_OK(cudaMemset(ids.ptr, 0xff, m * K * sizeof(uint16_t)));
        S16_CUDA_OK(cudaMemset(weights.ptr, 0xff, m * K * sizeof(float)));
        const uint32_t local = (m + W - 1u) / W;
        for (uint32_t base = 0; base < m; base += local) {
            const uint32_t valid = std::min(local, m - base);
            s16::kernels::FusedSplitOutDesc out{};
            out.num_outs = 1u;
            out.total_cols = out.cols[0] = E;
            out.dst_is_f32[0] = 1u;
            out.dst[0] = logits.ptr + base * E;
            S16_CUDA_OK(s16::kernels::launch_dense_split_sm121(
                hidden + base * H, nullptr, gate, nullptr, out, valid, H, nullptr));
            S16_CUDA_OK(s16::kernels::launch_moe_router_select(
                logits.ptr + base * E, bias, ids.ptr + base * K, weights.ptr + base * K,
                valid, E, K, S16_K31_ROUTED_SCALING_FACTOR, nullptr));
        }
        S16_CUDA_OK(s16::kernels::launch_moe_router_index(ids.ptr, weights.ptr, offsets.ptr, rows.ptr,
            slots.ptr, rw.ptr, active.ptr, count.ptr, m, K, range, nullptr));
        logits.download(got);
        ids.download(got_ids);
        bool ok = std::memcmp(got.data(), ref_logits.data(), got.size() * sizeof(float)) == 0 && got_ids == ref_ids;
        weights.download(got);
        ok &= std::memcmp(got.data(), ref_weights.data(), got.size() * sizeof(float)) == 0;
        offsets.download(got_offsets);
        rows.download(got_rows);
        slots.download(got_slots);
        rw.download(got);
        ok &= got_offsets == ref_offsets && got_offsets[L] > 0 && got_offsets[L] <= static_cast<int32_t>(m * K);
        // Atomic insertion into a bucket need not preserve CSR row order.
        std::vector<uint8_t> seen(m * K);
        for (uint32_t e = 0; ok && e < L; ++e) {
            for (int32_t p = got_offsets[e]; ok && p < got_offsets[e + 1u]; ++p) {
                const uint32_t row = got_rows[p], slot = got_slots[p], i = row * K + slot;
                const auto gid = e < range.count0 ? range.begin0 + e : range.begin1 + e - range.count0;
                ok = row < m && slot < K && !seen[i]++ && ref_ids[i] == gid && ref_weights[i] == got[p];
            }
        }
        for (uint32_t i = 0; ok && i < m * K; ++i) {
            const uint32_t id = ref_ids[i];
            const bool local_id = (id >= range.begin0 && id < range.begin0 + range.count0) ||
                                  (id >= range.begin1 && id < range.begin1 + range.count1);
            ok = seen[i] == local_id;
        }
        S16_GPU_CHECK(ok, "SP16 router retains BF16 projection logits, exact Top-16 IDs, weights and CSR membership");
        std::printf("  [%s] SP16 router M=%u local=%u experts=%u+%u\n", ok ? "PASS" : "FAIL", m,
                    local, range.count0, range.count1);
    };
    for (const auto range : ranges)
        for (uint32_t m : {64u, 65u, 96u, 97u, 121u, 128u, 141u, 255u, 256u, 513u, 2048u, 4800u})
            check_range(range, m);
}

// A split that accumulates atoms 0 and 2 before adding atom 1 loses the
// small final term. Make this visible even after the BF16 pair rounding.
template <uint32_t K>
void test_nosplit_w2_order() {
    using namespace s16;
    static_assert(K == 192u || K == 384u);
    constexpr uint32_t D = 3584u, blocks = K / 32u, M = 97u;
    constexpr MoeExpertRange experts{0u, 2u};
    constexpr ue8m0_t one{127u};

    // Each W13 row selects the first input, so all intermediate blocks
    // contain the same quantized SiTU(1,1). Rotate through all scale bytes.
    DevBuf<fp8_e4m3_t> z(std::vector<fp8_e4m3_t>(M * D, fp8_e4m3_t::from_float_sat(1.0f)));
    DevBuf<ue8m0_t> zsc(std::vector<ue8m0_t>(M * D / 32u, one));
    std::vector<mxfp4_e2m1x2_t> w13(2u * 2u * K * (D / 2u));
    for (size_t i = 0; i < w13.size(); i += D / 2u) w13[i] = mxfp4_e2m1x2_t::pack_pair_rne(1.f, 0.f);
    DevBuf<mxfp4_e2m1x2_t> d_w13(w13);
    DevBuf<ue8m0_t> d_w13sf(std::vector<ue8m0_t>(2u * 2u * K * (D / 32u), one));
    std::array<float, 32> situ;
    situ.fill(cpu_ref::situ_scalar_f32(1.f, 1.f));
    fp8_e4m3_t iq[32];
    ue8m0_t isc;
    quantize_mxfp8_block32(situ.data(), iq, isc);

    std::vector<mxfp4_e2m1x2_t> w2(2u * D * (K / 2u));
    std::vector<ue8m0_t> scales(2u * D * blocks, one), sf(scales.size());
    std::vector<float> ref(2u * D);
    for (uint32_t d = 0; d < 2u * D; ++d) {
        const size_t b = d * blocks + d % 4u;
        w2[b * 16u] = mxfp4_e2m1x2_t::pack_pair_rne(1.f, 0.f);
        // At K192 a split after block 3 would lose the last term
        // when adding it to the large negative value in block 4.
        const size_t cancel = K == 192u ? d * blocks + 4u : b + 4u;
        const size_t tail = K == 192u ? d * blocks + 5u : b + 8u;
        w2[cancel * 16u] = mxfp4_e2m1x2_t::pack_pair_rne(-1.f, 0.f);
        // Opposite signs in the two halves of each N128 tile catch a
        // duplicated x panel as well as an omitted or misaddressed y store.
        const bool negative = (d >= D) != ((d & 64u) != 0u);
        w2[tail * 16u] = mxfp4_e2m1x2_t::pack_pair_rne(negative ? -1.f : 1.f, 0.f);
        scales[b] = scales[cancel] = ue8m0_t{127u + 30u};
        scales[tail].bits = static_cast<uint8_t>(123u + d % 9u);
        for (uint32_t kb = 0; kb < blocks; ++kb) {
            const size_t i = d * blocks + kb;
            ref[d] += dot_mxfp8_mxfp4_block32(iq, isc, w2.data() + i * 16u, scales[i]);
        }
    }
    if constexpr (K == 192u) sf = scales;
    else SfAtom32x4::swizzle_scales(scales.data(), 2u * D, blocks, sf.data());
    DevBuf<mxfp4_e2m1x2_t> d_w2(w2);
    DevBuf<ue8m0_t> d_w2sf(sf), inter_sc(M * blocks);
    DevBuf<fp8_e4m3_t> inter(M * K);
    DevBuf<bf16_t> pairs(M * D);
    DevBuf<float> out(M * D), rw(M);
    DevBuf<int32_t> offsets(3u), rows(M), slots(M);
    DevBuf<uint32_t> active(1u), work(kernels::kMoeWorkWords);
    std::vector<uint16_t> ids(M);
    std::vector<float> weights(M), expected(M * D);
    for (uint32_t m = 0; m < M; ++m) {
        ids[m] = m < 32u ? 0u : 1u;
        weights[m] = (m + 1u) / 128.f;
        for (uint32_t d = 0; d < D; ++d)
            expected[m * D + d] = bf16_t::from_float(ref[ids[m] * D + d] * weights[m]).to_float();
    }
    DevBuf<uint16_t> d_ids(ids), lpt(2u);
    DevBuf<float> d_weights(weights);
    // At M=17 auto changes the row tile from 16 to 32. At M=97
    // the 65-row wide expert runs beside a 32-row tail.
    for (uint32_t m : {1u, 16u, 17u, 32u, 33u, 63u, 64u, 65u, 96u, M}) {
        S16_CUDA_OK(kernels::launch_moe_router_index(
            d_ids.ptr, d_weights.ptr, offsets.ptr, rows.ptr, slots.ptr, rw.ptr,
            lpt.ptr, active.ptr, m, 1u, experts, nullptr, work.ptr));
        S16_CUDA_OK(cudaMemset(inter.ptr, 0xff, m * K));
        S16_CUDA_OK(cudaMemset(inter_sc.ptr, 0xff, m * blocks));
        S16_CUDA_OK(cudaMemset(pairs.ptr, 0xff, m * D * sizeof(bf16_t)));
        S16_CUDA_OK(cudaMemset(out.ptr, 0xff, m * D * sizeof(float)));
        S16_CUDA_OK(kernels::launch_moe_lpt144_mxfp8_mxfp4_grouped(
            z.ptr, zsc.ptr, offsets.ptr, rows.ptr, slots.ptr, rw.ptr, lpt.ptr, active.ptr,
            d_w13.ptr, d_w13sf.ptr, nullptr, nullptr, d_w2.ptr, d_w2sf.ptr, nullptr, nullptr, nullptr,
            inter.ptr, inter_sc.ptr, pairs.ptr, work.ptr, out.ptr, m, 1u, D, K, nullptr,
            nullptr, d_ids.ptr, experts, kernels::MoeTilePolicy::Auto, true));
        std::vector<float> got(m * D);
        S16_CUDA_OK(cudaMemcpy(got.data(), out.ptr, got.size() * sizeof(float), cudaMemcpyDeviceToHost));
        S16_GPU_CHECK(std::memcmp(got.data(), expected.data(), got.size() * sizeof(float)) == 0,
                      "K192/K384 W2 must accumulate all K32 blocks in CPU order for decode and mixed prefill");
    }
}

/* 8. Production TopK=16, E=896 Latent MoE across all four layouts. */
void test_08_production_topk16_moe896() {
    test_nosplit_w2_order<192u>();
    test_nosplit_w2_order<384u>();
    uint64_t rng = 0x896163584ULL;
    constexpr uint32_t E_glob = S16_K31_NUM_EXPERTS;           /* 896 */
    constexpr uint32_t TopK   = S16_K31_NUM_EXPERTS_PER_TOKEN; /* 16 (NEVER 4 or 10!) */
    constexpr uint32_t H      = S16_K31_HIDDEN_SIZE;           /* 7168 */
    constexpr uint32_t D_lat  = 3584u;                      /* 3584 */
    constexpr uint32_t kb_lat = D_lat >> 5u;                   /* 112 */
    constexpr uint32_t kMaxM  = 4800u;

    auto cfg = S16ModelConfig::kimi_k31_pro();

    std::vector<s16::bf16_t> h_in(static_cast<size_t>(kMaxM) * H);
    std::vector<s16::bf16_t> gate_w(static_cast<size_t>(E_glob) * H);
    std::vector<float>       corr_bias(E_glob);
    std::vector<s16::bf16_t> z_bf16(static_cast<size_t>(kMaxM) * D_lat);
    std::vector<s16::fp8_e4m3_t> z_fp8(static_cast<size_t>(kMaxM) * D_lat);
    std::vector<s16::ue8m0_t>    z_sc_rm(static_cast<size_t>(kMaxM) * kb_lat);
    std::vector<s16::bf16_t> norm_w(D_lat);

    for (auto& v : h_in)      v = s16::bf16_t::from_float(rand_uniform(rng, -0.7f, 0.7f));
    for (auto& v : gate_w)    v = s16::bf16_t::from_float(rand_uniform(rng, -0.15f, 0.15f));
    for (auto& v : corr_bias) v = rand_uniform(rng, -0.05f, 0.05f);
    for (auto& v : z_bf16)    v = s16::bf16_t::from_float(rand_uniform(rng, -0.9f, 0.9f));
    for (auto& v : norm_w)    v = s16::bf16_t::from_float(rand_uniform(rng, 0.6f, 1.4f));

    for (uint32_t m = 0u; m < kMaxM; ++m) {
        for (uint32_t b = 0u; b < kb_lat; ++b) {
            s16::quantize_mxfp8_block32_bf16(
                z_bf16.data() + static_cast<size_t>(m) * D_lat + b * 32u,
                z_fp8.data() + static_cast<size_t>(m) * D_lat + b * 32u,
                z_sc_rm[static_cast<size_t>(m) * kb_lat + b]);
        }
    }

    DevBuf<s16::bf16_t>     d_hin(h_in), d_gw(gate_w), d_nw(norm_w);
    DevBuf<float>           d_bias(corr_bias);
    DevBuf<s16::fp8_e4m3_t> d_zfp8(z_fp8);
    DevBuf<s16::ue8m0_t>    d_zsc(z_sc_rm);

    test_sp16_router(d_hin.ptr, d_gw.ptr, d_bias.ptr);

    struct ShardingCase {
        const char* label;
        s16::MoeExpertRange experts;
        uint32_t i_local;
    };
    constexpr ShardingCase cases[] = {
        {"EP8/TP2",   {0u, 112u},            1536u},
        {"EP16",      {0u, 56u},             3072u},
        {"EP2/TP8 A", {0u, 112u, 560u, 336u}, 384u},
        {"EP2/TP8 B", {112u, 448u},           384u},
        {"EP1/TP16",  {0u, 896u},             192u},
    };
    constexpr uint32_t kMs[] = {1u, 4u, 8u, 12u, 16u, 17u, 24u, 32u, 33u, 64u, 96u, 128u, 141u,
                                256u, 512u, 1024u, 2048u, kMaxM};

    for (const auto& sc : cases) {
        const auto experts = sc.experts;
        const uint32_t E_loc = experts.size();
        // Cover both endpoints and the discontinuity at local IDs 111/112.
        const auto local_test_id = [&](uint32_t e) {
            return e < 2u ? e : e < 6u ? (experts.count1 ? experts.count0 : E_loc / 2u) + e - 4u
                                       : E_loc - 8u + e;
        };
        const auto global_id = [&](uint32_t lid) -> uint16_t {
            return lid < experts.count0 ? experts.begin0 + lid : experts.begin1 + lid - experts.count0;
        };
        // EP1 has no remote slots. Use distinct filler IDs below the
        // midpoint group and include them in both CSR oracles.
        const uint16_t remote = E_loc == E_glob ? 32u : experts.begin0 + experts.count0;
        const auto finish_row = [&](uint16_t* dst, uint32_t k) {
            for (; k < TopK; ++k) dst[k] = static_cast<uint16_t>(remote + k);
            std::sort(dst, dst + TopK);
        };
        const uint32_t I_loc  = sc.i_local;
        const uint32_t kb_int = I_loc >> 5u;

        /* Build 4 canonical quantized expert templates on host, then tile across E_loc experts
         * with per-expert UE8M0 scale perturbation so all 982 MiB of weights are populated fast! */
        constexpr uint32_t kNumTpls = 4u;
        const size_t w13_exp_pk_sz = static_cast<size_t>(2u * I_loc) * (D_lat >> 1u);
        const size_t w13_exp_sc_sz = static_cast<size_t>(2u * I_loc) * kb_lat;
        const size_t w13_exp_sf_sz = s16::SfAtom32x4::swizzled_size_bytes(2u * I_loc, kb_lat);

        const size_t w2_exp_pk_sz  = static_cast<size_t>(D_lat) * (I_loc >> 1u);
        const size_t w2_exp_sc_sz  = static_cast<size_t>(D_lat) * kb_int;
        const size_t w2_exp_sf_sz  = I_loc == 192u ? w2_exp_sc_sz :
            s16::SfAtom32x4::swizzled_size_bytes(D_lat, kb_int);

        std::vector<s16::mxfp4_e2m1x2_t> tpl_w13_pk(kNumTpls * w13_exp_pk_sz);
        std::vector<s16::ue8m0_t>        tpl_w13_sc(kNumTpls * w13_exp_sc_sz);
        std::vector<s16::ue8m0_t>        tpl_w13_sf(kNumTpls * w13_exp_sf_sz);

        std::vector<s16::mxfp4_e2m1x2_t> tpl_w2_pk(kNumTpls * w2_exp_pk_sz);
        std::vector<s16::ue8m0_t>        tpl_w2_sc(kNumTpls * w2_exp_sc_sz);
        std::vector<s16::ue8m0_t>        tpl_w2_sf(kNumTpls * w2_exp_sf_sz);

        for (uint32_t t = 0u; t < kNumTpls; ++t) {
            for (size_t i = 0u; i < w13_exp_pk_sz; ++i) {
                const uint8_t lo = static_cast<uint8_t>((splitmix32(rng) % 7u) + 1u);
                const uint8_t hi = static_cast<uint8_t>(((splitmix32(rng) % 7u) + 1u) | 8u);
                tpl_w13_pk[t * w13_exp_pk_sz + i].bits = static_cast<uint8_t>(lo | (hi << 4u));
            }
            for (size_t i = 0u; i < w13_exp_sc_sz; ++i) {
                tpl_w13_sc[t * w13_exp_sc_sz + i].bits = static_cast<uint8_t>(120u + (splitmix32(rng) % 4u));
            }
            s16::SfAtom32x4::swizzle_scales(
                tpl_w13_sc.data() + t * w13_exp_sc_sz, 2u * I_loc, kb_lat,
                tpl_w13_sf.data() + t * w13_exp_sf_sz);

            for (size_t i = 0u; i < w2_exp_pk_sz; ++i) {
                const uint8_t lo = static_cast<uint8_t>((splitmix32(rng) % 7u) + 1u);
                const uint8_t hi = static_cast<uint8_t>(((splitmix32(rng) % 7u) + 1u) | 8u);
                tpl_w2_pk[t * w2_exp_pk_sz + i].bits = static_cast<uint8_t>(lo | (hi << 4u));
            }
            for (size_t i = 0u; i < w2_exp_sc_sz; ++i) {
                tpl_w2_sc[t * w2_exp_sc_sz + i].bits = static_cast<uint8_t>(120u + (splitmix32(rng) % 4u));
            }
            const auto* raw = tpl_w2_sc.data() + t * w2_exp_sc_sz;
            auto* dst = tpl_w2_sf.data() + t * w2_exp_sf_sz;
            if (I_loc == 192u) std::copy_n(raw, w2_exp_sc_sz, dst);
            else s16::SfAtom32x4::swizzle_scales(raw, D_lat, kb_int, dst);
        }

        DevBuf<s16::mxfp4_e2m1x2_t> d_w13(E_loc * w13_exp_pk_sz);
        DevBuf<s16::ue8m0_t>        d_w13sf(E_loc * w13_exp_sf_sz);
        DevBuf<s16::mxfp4_e2m1x2_t> d_w2(E_loc * w2_exp_pk_sz);
        DevBuf<s16::ue8m0_t>        d_w2sf(E_loc * w2_exp_sf_sz);

        for (uint32_t e = 0u; e < E_loc; ++e) {
            const uint32_t t = e % kNumTpls;
            S16_CUDA_OK(cudaMemcpy(
                d_w13.ptr + e * w13_exp_pk_sz, tpl_w13_pk.data() + t * w13_exp_pk_sz,
                w13_exp_pk_sz, cudaMemcpyHostToDevice));
            S16_CUDA_OK(cudaMemcpy(
                d_w13sf.ptr + e * w13_exp_sf_sz, tpl_w13_sf.data() + t * w13_exp_sf_sz,
                w13_exp_sf_sz, cudaMemcpyHostToDevice));
            S16_CUDA_OK(cudaMemcpy(
                d_w2.ptr + e * w2_exp_pk_sz, tpl_w2_pk.data() + t * w2_exp_pk_sz,
                w2_exp_pk_sz, cudaMemcpyHostToDevice));
            S16_CUDA_OK(cudaMemcpy(
                d_w2sf.ptr + e * w2_exp_sf_sz, tpl_w2_sf.data() + t * w2_exp_sf_sz,
                w2_exp_sf_sz, cudaMemcpyHostToDevice));
        }

        DevBuf<uint16_t>        d_ids(kMaxM * TopK), d_lpt(E_loc);
        DevBuf<float>           d_ws(kMaxM * TopK), d_csr_rw(kMaxM * TopK);
        DevBuf<int32_t>         d_offs(E_loc + 1u), d_rows(kMaxM * TopK), d_kslots(kMaxM * TopK);
        // Production keeps the queues in its GPU-cached activation slab.
        // Direct maps isolated sub-64 KiB allocations for host access,
        // which would time uncached atomic operations on every task.
        DevBuf<uint32_t>        d_nact(1u), d_wcnt(65536u / sizeof(uint32_t));
        DevBuf<s16::fp8_e4m3_t> d_ifp8(static_cast<size_t>(kMaxM) * TopK * I_loc);
        DevBuf<s16::ue8m0_t>    d_isc(static_cast<size_t>(kMaxM) * TopK * kb_int);
        DevBuf<s16::bf16_t>     d_pair(static_cast<size_t>(kMaxM) * TopK * D_lat);
        DevBuf<float>           d_lat_f32(static_cast<size_t>(kMaxM) * D_lat);
        DevBuf<s16::bf16_t>     d_norm_out(static_cast<size_t>(kMaxM) * D_lat);

        const int failures_before = g_failures;
        double min_cos = 1.0;
        size_t scale_ties = 0, lane_ties = 0, bf16_ties = 0;
        uint32_t worst_row = 0, worst_col = 0;
        float  max_lat_rel = 0.0f;
        std::vector<float> prefix;

        using Policy = s16::kernels::MoeTilePolicy;
        const auto grouped = [&](uint32_t M, Policy policy, bool prepared = false,
                                 bool prefetch = false, uint32_t tile = 32u) {
            S16_CUDA_OK(s16::kernels::launch_moe_lpt144_mxfp8_mxfp4_grouped(
                d_zfp8.ptr, d_zsc.ptr, d_offs.ptr, d_rows.ptr, d_kslots.ptr, d_csr_rw.ptr,
                d_lpt.ptr, d_nact.ptr, d_w13.ptr, d_w13sf.ptr, nullptr, nullptr,
                d_w2.ptr, d_w2sf.ptr, nullptr, nullptr, nullptr,
                d_ifp8.ptr, d_isc.ptr, d_pair.ptr, d_wcnt.ptr, d_lat_f32.ptr,
                M, TopK, D_lat, I_loc, nullptr, nullptr, d_ids.ptr, experts, policy, prepared, prefetch, tile));
        };
        const auto check_remote_slots = [&](const std::vector<uint16_t>& ids) {
            std::vector<s16::bf16_t> pairs(ids.size() * D_lat);
            S16_CUDA_OK(cudaMemcpy(pairs.data(), d_pair.ptr, pairs.size() * sizeof(s16::bf16_t),
                                   cudaMemcpyDeviceToHost));
            for (size_t i = 0; i < ids.size(); ++i) {
                if (experts.local(ids[i]) != UINT32_MAX) continue;
                const auto* slot = pairs.data() + i * D_lat;
                S16_GPU_CHECK(std::all_of(slot, slot + D_lat, [](s16::bf16_t v) { return v.bits == 0xffffu; }),
                              "W13, W2 and combine must leave nonlocal pair slots untouched");
            }
        };

        // Compare the actual block-32 bytes and W2 outputs for paired
        // EP8 decode and EP2's unpaired W13 with 128-column W2.
        if (I_loc <= 1536u) for (uint32_t rows : {1u, 4u, 8u, 9u, 12u, 16u}) {
            constexpr uint32_t counts[] = {16u, 9u, 8u, 5u, 4u, 3u, 2u, 1u};
            std::vector<uint16_t> ids(rows * TopK);
            size_t pairs = 0u;
            for (uint32_t m = 0; m < rows; ++m) {
                auto* dst = ids.data() + m * TopK;
                uint32_t k = 0u;
                for (uint32_t e = 0; e < (rows == 1u && I_loc == 1536u ? 1u : std::size(counts)); ++e)
                    if (m < counts[e]) dst[k++] = global_id(local_test_id(e));
                // Force a second persistent iteration on the capped singleton grid.
                if (rows == 1u && I_loc == 384u)
                    for (k = 0u; k < TopK; ++k) dst[k] = global_id(k);
                pairs += E_loc == E_glob ? TopK : k;
                finish_row(dst, k);
            }
            d_ids.upload(ids);
            std::vector<float> weights(ids.size());
            for (size_t i = 0; i < ids.size(); ++i) weights[i] = (1u + i % 37u) / 512.f;
            d_ws.upload(weights);
            uint32_t tickets[s16::kernels::kMoeWorkWords];
            const auto index = [&](bool compact) {
                S16_CUDA_OK(cudaMemset(d_wcnt.ptr, 0xff, sizeof(tickets)));
                S16_CUDA_OK(s16::kernels::launch_moe_router_index(
                    d_ids.ptr, d_ws.ptr, d_offs.ptr, d_rows.ptr, d_kslots.ptr, d_csr_rw.ptr,
                    d_lpt.ptr, d_nact.ptr, rows, TopK, experts, nullptr, d_wcnt.ptr, compact));
                std::vector<int32_t> offsets, tokens, slots;
                std::vector<float> routed;
                std::vector<uint32_t> count;
                std::vector<uint16_t> active;
                d_offs.download(offsets);
                d_rows.download(tokens);
                d_kslots.download(slots);
                d_csr_rw.download(routed);
                d_lpt.download(active);
                d_nact.download(count);
                std::vector<uint16_t> expected;
                bool exact = offsets[0] == 0 && size_t(offsets.back()) == pairs;
                for (uint32_t e = 0; exact && e < E_loc; ++e) {
                    if (offsets[e] != offsets[e + 1u]) expected.push_back(e);
                    int32_t prev = -1;
                    for (int32_t i = offsets[e]; i < offsets[e + 1u]; ++i) {
                        const size_t slot = size_t(tokens[i]) * TopK + slots[i];
                        exact &= slot < ids.size() && experts.local(ids[slot]) == e && routed[i] == weights[slot];
                        if (compact) exact &= tokens[i] > prev;
                        prev = tokens[i];
                    }
                }
                if (!compact) std::sort(active.begin(), active.begin() + expected.size());
                S16_GPU_CHECK(exact && count[0] == expected.size() &&
                              std::equal(expected.begin(), expected.end(), active.begin()),
                              "CSR retains local IDs, weights, slots and stable tiny row order");
                return offsets;
            };
            const auto tiny_offsets = index(true);
            const auto run = [&](Policy policy) {
                S16_CUDA_OK(cudaMemset(d_pair.ptr, 0xff, rows * TopK * D_lat * sizeof(s16::bf16_t)));
                S16_CUDA_OK(cudaMemset(d_ifp8.ptr, 0xff, pairs * I_loc));
                S16_CUDA_OK(cudaMemset(d_isc.ptr, 0xff, pairs * kb_int));
                grouped(rows, policy, policy == Policy::Auto);
                check_remote_slots(ids);
                const size_t pair_bytes = ids.size() * D_lat * sizeof(s16::bf16_t);
                const size_t combined = rows * D_lat * sizeof(float);
                std::vector<uint8_t> bytes(pairs * (I_loc + kb_int) + combined + pair_bytes);
                S16_CUDA_OK(cudaMemcpy(bytes.data(), d_ifp8.ptr, pairs * I_loc, cudaMemcpyDeviceToHost));
                S16_CUDA_OK(cudaMemcpy(bytes.data() + pairs * I_loc, d_isc.ptr, pairs * kb_int, cudaMemcpyDeviceToHost));
                auto* dst = bytes.data() + pairs * (I_loc + kb_int);
                S16_CUDA_OK(cudaMemcpy(dst, d_lat_f32.ptr, combined, cudaMemcpyDeviceToHost));
                S16_CUDA_OK(cudaMemcpy(dst + combined, d_pair.ptr, pair_bytes, cudaMemcpyDeviceToHost));
                return bytes;
            };
            const auto narrow = run(Policy::Auto);
            S16_CUDA_OK(cudaMemcpy(tickets, d_wcnt.ptr, sizeof(tickets), cudaMemcpyDeviceToHost));
            S16_GPU_CHECK(std::all_of(std::begin(tickets), std::end(tickets), [](uint32_t x) { return x == 0u; }),
                          "decode must leave all work counters and W13 arrival bits clear");
            S16_GPU_CHECK(narrow == run(Policy::Narrow), "prepared decode preserves FP8 blocks and scales");
            S16_GPU_CHECK(narrow == run(Policy::Wide), "decode W13 and W2 match the wide path bitwise");
            S16_GPU_CHECK(index(false) == tiny_offsets, "tiny and general CSR offsets match");
            // The original atomic scatter can permute rows inside a bucket.
            // Pair slots and the final ascending combine must still match.
            const auto general = run(Policy::Narrow);
            const size_t skip = pairs * (I_loc + kb_int);
            S16_GPU_CHECK(std::equal(narrow.begin() + skip, narrow.end(), general.begin() + skip),
                          "tiny CSR plus singleton paths preserve weighted pairs and FP32 combine");
        }

        // Force both sides of the cut even on small test batches. Each
        // expert gets a different prefix of the 65 tokens. Other slots
        // route off-rank, keeping the Top-16 inputs in ascending ID order.
        {
            constexpr uint32_t m = 65u;
            constexpr uint32_t counts[] = {1u, 33u, 32u, 0u, 65u, 16u, 17u, 33u};
            std::vector<uint32_t> hits(E_loc);
            std::vector<uint16_t> order;
            std::vector<uint16_t> ids(m * TopK);
            for (uint32_t row = 0; row < m; ++row) {
                auto* dst = ids.data() + row * TopK;
                uint32_t k = 0u;
                for (uint32_t e = 0; e < std::size(counts); ++e)
                    if (row < counts[e]) dst[k++] = global_id(local_test_id(e));
                finish_row(dst, k);
            }
            for (uint16_t id : ids)
                if (auto lid = experts.local(id); lid < E_loc) ++hits[lid];
            for (uint32_t e = 0; e < E_loc; ++e)
                if (hits[e]) order.push_back(static_cast<uint16_t>(e));
            std::stable_sort(order.begin(), order.end(), [&](auto a, auto b) { return hits[a] > hits[b]; });
            const auto wide_experts = std::count_if(hits.begin(), hits.end(),
                [](uint32_t n) { return n >= 33u; });
            d_ids.upload(ids);
            d_ws.upload(std::vector<float>(ids.size(), 1.0f / TopK));
            uint32_t tickets[s16::kernels::kMoeWorkWords];
            S16_CUDA_OK(cudaMemset(d_wcnt.ptr, 0xff, sizeof(tickets)));
            S16_CUDA_OK(s16::kernels::launch_moe_router_index(
                d_ids.ptr, d_ws.ptr, d_offs.ptr, d_rows.ptr, d_kslots.ptr, d_csr_rw.ptr,
                d_lpt.ptr, d_nact.ptr, m, TopK, experts, nullptr, d_wcnt.ptr));
            std::vector<uint16_t> active;
            std::vector<uint32_t> nact;
            d_lpt.download(active);
            d_nact.download(nact);
            S16_CUDA_OK(cudaMemcpy(tickets, d_wcnt.ptr, sizeof(tickets), cudaMemcpyDeviceToHost));
            S16_GPU_CHECK(nact[0] == order.size() &&
                          std::equal(order.begin(), order.end(), active.begin()),
                          "mixed LPT order resolves tied counts by ascending expert ID");
            S16_GPU_CHECK(tickets[0] == 0u && tickets[1] == 0u && tickets[2] == 0u && tickets[3] == 0u &&
                          tickets[s16::kernels::kMoeWideCount] == uint32_t(wide_experts), "CSR resets all tickets and splits at 33 rows");
            const size_t elems = m * D_lat;
            std::vector<float> expected(elems), actual(elems);
            for (const auto policy : {Policy::Auto, Policy::Wide, Policy::Narrow}) {
                S16_CUDA_OK(cudaMemset(d_pair.ptr, 0xff, elems * TopK * sizeof(s16::bf16_t)));
                S16_CUDA_OK(cudaMemset(d_ifp8.ptr, 0xff, m * TopK * I_loc));
                S16_CUDA_OK(cudaMemset(d_isc.ptr, 0xff, m * TopK * kb_int));
                grouped(m, policy, policy == Policy::Auto);
                check_remote_slots(ids);
                S16_CUDA_OK(cudaMemcpy(actual.data(), d_lat_f32.ptr, elems * sizeof(float), cudaMemcpyDeviceToHost));
                if (policy == Policy::Auto) {
                    S16_GPU_CHECK(std::all_of(actual.begin(), actual.end(), [](float x) { return std::isfinite(x); }),
                                  "both density queues overwrite their poisoned destinations");
                    expected = actual;
                } else {
                    S16_GPU_CHECK(std::memcmp(expected.data(), actual.data(), elems * sizeof(float)) == 0,
                                  "mixed, narrow and wide MoE agree on 1/16/17/32/33/65-row experts");
                }
            }
            // The prebuilt CSR preserves row order. Compare all intermediate
            // bytes, including the last row of a second 64-row tile.
            const size_t bytes = m * TopK * I_loc, scales = m * TopK * kb_int;
            std::vector<uint8_t> baseline(bytes + scales), observed(bytes + scales);
            const auto capture = [&](std::vector<uint8_t>& out) {
                S16_CUDA_OK(cudaMemcpy(out.data(), d_ifp8.ptr, bytes, cudaMemcpyDeviceToHost));
                S16_CUDA_OK(cudaMemcpy(out.data() + bytes, d_isc.ptr, scales, cudaMemcpyDeviceToHost));
            };
            capture(baseline);
            static_assert(s16::kernels::moe_mixed_tiles(Policy::Auto, m));
            for (const auto policy : {Policy::Wide, Policy::Auto}) {
                const bool prepared = policy == Policy::Auto;
                for (bool prefetch : {false, true}) for (uint32_t tile : {32u, 64u}) {
                    // Restore the CSR builder's four tickets and wide count
                    // without rerunning its potentially unordered scatter.
                    if (prepared)
                        S16_CUDA_OK(cudaMemcpy(d_wcnt.ptr, tickets, sizeof(tickets), cudaMemcpyHostToDevice));
                    S16_CUDA_OK(cudaMemset(d_pair.ptr, 0xff, elems * TopK * sizeof(s16::bf16_t)));
                    S16_CUDA_OK(cudaMemset(d_ifp8.ptr, 0xff, bytes));
                    S16_CUDA_OK(cudaMemset(d_isc.ptr, 0xff, scales));
                    S16_CUDA_OK(cudaMemset(d_lat_f32.ptr, 0xff, elems * sizeof(float)));
                    grouped(m, policy, prepared, prefetch, tile);
                    capture(observed);
                    check_remote_slots(ids);
                    S16_CUDA_OK(cudaMemcpy(actual.data(), d_lat_f32.ptr, elems * sizeof(float), cudaMemcpyDeviceToHost));
                    S16_GPU_CHECK(observed == baseline &&
                                  std::memcmp(expected.data(), actual.data(), elems * sizeof(float)) == 0,
                                  "mixed and wide W13 prefetch and N64 preserve E4M3, UE8M0 and combined output bits");
                }
            }
        }

        for (uint32_t M : kMs) {
            S16_CUDA_OK(s16::kernels::launch_moe_router_topk16_lpt_csr(
                d_hin.ptr, d_gw.ptr, d_bias.ptr,
                d_ids.ptr, d_ws.ptr,
                d_offs.ptr, d_rows.ptr, d_kslots.ptr, d_csr_rw.ptr,
                d_lpt.ptr, d_nact.ptr,
                M, H, E_glob, TopK, experts, S16_K31_ROUTED_SCALING_FACTOR, nullptr, d_wcnt.ptr));

            grouped(M, Policy::Auto, true);

            if (M <= 128u) {
                // A single row can miss every local expert. Compare the
                // entire overlap across the 16/17 boundary in each layout.
                std::vector<float> got(std::min(M, 16u) * D_lat);
                S16_CUDA_OK(cudaMemcpy(got.data(), d_lat_f32.ptr, got.size() * sizeof(float), cudaMemcpyDeviceToHost));
                if (M == 16u)
                    S16_GPU_CHECK(std::any_of(got.begin(), got.end(), [](float x) { return x != 0.f; }),
                                  "MoE width regression must include a local expert contribution");
                S16_GPU_CHECK(prefix.empty() ||
                              std::memcmp(prefix.data(), got.data(), prefix.size() * sizeof(float)) == 0,
                              "grouped MoE shared rows must match bitwise across narrow and wide tiles");
                prefix.swap(got);
            }

            if (M >= 64u || I_loc <= 384u) {
                // Poison every destination before each forced path so a
                // skipped task cannot inherit a previous launch's outputs.
                const size_t elems = static_cast<size_t>(M) * D_lat;
                std::vector<float> expected(elems), got(elems);
                S16_CUDA_OK(cudaMemcpy(expected.data(), d_lat_f32.ptr, elems * sizeof(float), cudaMemcpyDeviceToHost));
                for (auto policy : {Policy::Narrow, Policy::Wide}) {
                    S16_CUDA_OK(cudaMemset(d_lat_f32.ptr, 0xff, elems * sizeof(float)));
                    S16_CUDA_OK(cudaMemset(d_pair.ptr, 0xff, elems * TopK * sizeof(s16::bf16_t)));
                    S16_CUDA_OK(cudaMemset(d_ifp8.ptr, 0xff, static_cast<size_t>(M) * TopK * I_loc));
                    S16_CUDA_OK(cudaMemset(d_isc.ptr, 0xff, static_cast<size_t>(M) * TopK * kb_int));
                    grouped(M, policy);
                    S16_CUDA_OK(cudaMemcpy(got.data(), d_lat_f32.ptr, elems * sizeof(float), cudaMemcpyDeviceToHost));
                    S16_GPU_CHECK(std::memcmp(expected.data(), got.data(), elems * sizeof(float)) == 0,
                                  "adaptive and forced MoE outputs match bitwise for the same CSR");
                }
                if (E_loc == E_glob || E_loc == 112u || experts.count1) {
                    // Rotate the order across rounds. Include queue resets,
                    // W13, W2 and combine, excluding input creation and router.
                    constexpr uint32_t rounds = 6u, reps = 4u;
                    constexpr Policy modes[] = {Policy::Narrow, Policy::Wide, Policy::Auto};
                    cudaEvent_t start{}, stop{};
                    S16_CUDA_OK(cudaEventCreate(&start));
                    S16_CUDA_OK(cudaEventCreate(&stop));
                    // Auto reuses the prepared CSR at decode widths.
                    const auto measure = [&](Policy mode) {
                        grouped(M, mode, M <= 16u && mode == Policy::Auto);
                    };
                    for (uint32_t i = 0u; i < 3u; ++i)
                        for (auto mode : modes) measure(mode);
                    float total_ms[3]{};
                    for (uint32_t round = 0u; round < rounds; ++round) {
                        for (uint32_t i = 0u; i < 3u; ++i) {
                            const uint32_t mode = (round + i) % 3u;
                            S16_CUDA_OK(cudaEventRecord(start));
                            for (uint32_t j = 0u; j < reps; ++j) measure(modes[mode]);
                            S16_CUDA_OK(cudaEventRecord(stop));
                            S16_CUDA_OK(cudaEventSynchronize(stop));
                            float ms = 0.0f;
                            S16_CUDA_OK(cudaEventElapsedTime(&ms, start, stop));
                            total_ms[mode] += ms;
                        }
                    }
                    S16_CUDA_OK(cudaEventDestroy(start));
                    S16_CUDA_OK(cudaEventDestroy(stop));
                    uint32_t active = 0u;
                    int32_t pairs = 0;
                    S16_CUDA_OK(cudaMemcpy(&active, d_nact.ptr, sizeof(active), cudaMemcpyDeviceToHost));
                    S16_CUDA_OK(cudaMemcpy(&pairs, d_offs.ptr + E_loc, sizeof(pairs), cudaMemcpyDeviceToHost));
                    constexpr float us = 1000.0f / (rounds * reps);
                    std::printf("  [MoE] %s M=%u active=%u pairs=%d reps=%u "
                                "narrow_queue_us=%.2f wide_queue_us=%.2f auto_queue_us=%.2f\n",
                                sc.label, M, active, pairs, rounds * reps, total_ms[0] * us, total_ms[1] * us, total_ms[2] * us);
                }
                grouped(M, Policy::Auto);
            }

            S16_CUDA_OK(s16::kernels::launch_moe_post_combine_rmsnorm3584(
                d_lat_f32.ptr, d_nw.ptr, d_norm_out.ptr, M, D_lat, S16_K31_RMS_NORM_EPS, nullptr));
            S16_CUDA_OK(cudaDeviceSynchronize());

            /* Verify compact IDs for tiny batches and LPT order through M=4800. */
            std::vector<int32_t>  h_offs(E_loc + 1u);
            std::vector<uint16_t> h_lpt(E_loc);
            uint32_t              h_nact = 0u;
            S16_CUDA_OK(cudaMemcpy(h_offs.data(), d_offs.ptr, (E_loc + 1u) * sizeof(int32_t), cudaMemcpyDeviceToHost));
            S16_CUDA_OK(cudaMemcpy(h_lpt.data(), d_lpt.ptr, E_loc * sizeof(uint16_t), cudaMemcpyDeviceToHost));
            S16_CUDA_OK(cudaMemcpy(&h_nact, d_nact.ptr, sizeof(uint32_t), cudaMemcpyDeviceToHost));

            S16_GPU_CHECK(h_offs[0] == 0 && h_offs[E_loc] >= 0 &&
                          static_cast<uint32_t>(h_offs[E_loc]) <= M * TopK,
                          "MoE TopK=16 CSR total pairs within M*16 bound");
            if (E_loc == E_glob)
                S16_GPU_CHECK(h_offs[E_loc] == int32_t(M * TopK), "EP1 must retain all 16 expert slots");
            int32_t prev_cnt = static_cast<int32_t>(M);
            for (uint32_t a = 0u; a < h_nact; ++a) {
                const uint16_t lid = h_lpt[a];
                const int32_t cnt = h_offs[lid + 1u] - h_offs[lid];
                if (M <= 16u) {
                    S16_GPU_CHECK(cnt > 0 && cnt <= int32_t(M) && (!a || h_lpt[a - 1u] < lid),
                                  "tiny CSR compacts active IDs in ascending order");
                } else {
                    S16_GPU_CHECK(cnt > 0 && cnt <= prev_cnt, "LPT counts must be positive and descending");
                }
                prev_cnt = cnt;
            }

            // General CSR scatter may permute tokens within an expert. Fused
            // combine leaves the FP8 intermediate intact but discards pair scratch.
            std::vector<int32_t> tokens, slots;
            d_rows.download(tokens);
            d_kslots.download(slots);
            if (!std::is_sorted(h_offs.begin(), h_offs.end()) || h_offs.front() != 0 ||
                size_t(h_offs.back()) > M * TopK) {
                S16_GPU_CHECK(false, "invalid MoE CSR offsets");
                continue;
            }

            /* Verify router Top-16 IDs + grouped expert output on sampled & boundary rows vs s16::cpu_ref */
            const uint32_t sample_rows[5] = {0u, 7u, 23u, 127u, M - 1u};
            uint32_t prev_m = 0xFFFFFFFFu;
            for (uint32_t m : sample_rows) {
                if (m >= M || m == prev_m) continue;
                prev_m = m;

                s16::cpu_ref::RouterTopKSelection ref_sel{};
                s16::cpu_ref::moe_router_noaux_tc_ref(
                    h_in.data() + static_cast<size_t>(m) * H,
                    gate_w.data(), corr_bias.data(), &ref_sel, 1u, cfg);

                uint16_t g_row_ids[TopK]{};
                float    g_row_ws[TopK]{};
                S16_CUDA_OK(cudaMemcpy(g_row_ids, d_ids.ptr + static_cast<size_t>(m) * TopK,
                                       TopK * sizeof(uint16_t), cudaMemcpyDeviceToHost));
                S16_CUDA_OK(cudaMemcpy(g_row_ws, d_ws.ptr + static_cast<size_t>(m) * TopK,
                                       TopK * sizeof(float), cudaMemcpyDeviceToHost));

                for (uint32_t k = 0u; k < TopK; ++k) {
                    S16_GPU_CHECK(g_row_ids[k] == ref_sel.expert_ids[k],
                                  "896-expert Top-16 router ID exact match vs s16::cpu_ref");
                }

                std::vector<s16::test::MoeChannel> channels(D_lat);
                for (uint32_t k = 0u; k < TopK; ++k) {
                    const uint16_t gid = g_row_ids[k];
                    const uint32_t lid = experts.local(gid);
                    if (lid == UINT32_MAX) continue;
                    const uint32_t t  = lid % kNumTpls;
                    const float    rw = g_row_ws[k];

                    std::vector<float> gu(2u * I_loc, 0.0f);
                    s16::cpu_ref::gemm_mxfp8_mxfp4_f32(
                        z_bf16.data() + static_cast<size_t>(m) * D_lat,
                        tpl_w13_pk.data() + t * w13_exp_pk_sz,
                        tpl_w13_sc.data() + t * w13_exp_sc_sz,
                        gu.data(), 1u, 2u * I_loc, D_lat);

                    int32_t p = h_offs[lid];
                    const int32_t end = h_offs[lid + 1u];
                    while (p < end && (tokens[p] != int32_t(m) || slots[p] != int32_t(k))) ++p;
                    S16_GPU_CHECK(p < end, "sampled top-k slot must have a CSR row");
                    if (p == end) continue;
                    std::vector<s16::fp8_e4m3_t> iq(I_loc);
                    std::vector<s16::ue8m0_t> isc(kb_int);
                    S16_CUDA_OK(cudaMemcpy(iq.data(), d_ifp8.ptr + size_t(p) * I_loc, I_loc, cudaMemcpyDeviceToHost));
                    S16_CUDA_OK(cudaMemcpy(isc.data(), d_isc.ptr + size_t(p) * kb_int, kb_int, cudaMemcpyDeviceToHost));
                    for (uint32_t b = 0u; b < kb_int; ++b) {
                        float s32[32];
                        for (uint32_t j = 0u; j < 32u; ++j) {
                            s32[j] = s16::cpu_ref::situ_scalar_f32(gu[b * 32u + j], gu[I_loc + b * 32u + j]);
                        }
                        // Check the actual W13 result before using it as W2's
                        // input. Permit a different code only at a rounding
                        // boundary reachable by a small FP32 SiTU perturbation.
                        float amax = 0.f;
                        for (float v : s32) amax = std::max(amax, std::fabs(v));
                        constexpr float eps = 32.f * std::numeric_limits<float>::epsilon();
                        const auto scale = [](float v) { return s16::ue8m0_t::from_amax_for_e4m3(v).bits; };
                        if (isc[b].bits != scale(amax)) {
                            ++scale_ties;
                            S16_GPU_CHECK(isc[b].bits == scale(amax * (1.f - eps)) ||
                                          isc[b].bits == scale(amax * (1.f + eps)), "W13 UE8M0 scale mismatch");
                        }
                        const auto encode = [&](float v) {
                            return s16::fp8_e4m3_t::from_float_sat(v / isc[b].to_float()).bits;
                        };
                        for (uint32_t j = 0; j < 32u; ++j) {
                            const uint8_t got = iq[b * 32u + j].bits;
                            if (got == encode(s32[j])) continue;
                            ++lane_ties;
                            const float err = eps * std::max(1.f, std::fabs(s32[j]));
                            S16_GPU_CHECK(got == encode(s32[j] - err) || got == encode(s32[j] + err),
                                          "W13 SiTU E4M3 value outside FP32 rounding boundary");
                        }
                    }

                    const auto* w2p = tpl_w2_pk.data() + t * w2_exp_pk_sz;
                    const auto* w2s = tpl_w2_sc.data() + t * w2_exp_sc_sz;
                    for (uint32_t d = 0u; d < D_lat; ++d) {
                        // Bound the FP32 accumulation error *before* BF16.
                        // Away from a midpoint both bounds round to the same
                        // bits. A fixed RMS-relative cutoff can reject a single
                        // valid BF16 rounding or hide many wrong small values.
                        float acc[2]{}, magnitude = 0.f;
                        for (uint32_t b = 0u; b < kb_int; ++b) {
                            const float dot = s16::dot_mxfp8_mxfp4_block32(
                                iq.data() + b * 32u, isc[b],
                                w2p + static_cast<size_t>(d) * (I_loc >> 1u) + b * 16u,
                                w2s[static_cast<size_t>(d) * kb_int + b]);
                            // The larger split-K layouts alternate K128 stripes.
                            float& partial = acc[I_loc <= 384u ? 0u : (b / 4u) % 2u];
                            partial += dot;
                            magnitude += std::fabs(partial) + std::fabs(dot);
                        }
                        channels[d].add((acc[0] + acc[1]) * rw, magnitude * std::fabs(rw));
                    }
                }

                std::vector<float> g_lat_row(D_lat);
                S16_CUDA_OK(cudaMemcpy(g_lat_row.data(), d_lat_f32.ptr + static_cast<size_t>(m) * D_lat,
                                       D_lat * sizeof(float), cudaMemcpyDeviceToHost));

                double ref_rms_sq = 0.0;
                std::vector<float> ref_lat_row(D_lat);
                bool in_bounds = true;
                for (uint32_t d = 0u; d < D_lat; ++d) {
                    const float got = g_lat_row[d];
                    ref_lat_row[d] = channels[d].ref;
                    if (in_bounds && !channels[d].contains(got)) {
                        std::fprintf(stderr, "%s M=%u row=%u d=%u W2=%a expected [%a, %a]\n",
                                     sc.label, M, m, d, got, channels[d].lo, channels[d].hi);
                        in_bounds = false;
                    }
                    bf16_ties += got != ref_lat_row[d];
                    ref_rms_sq += static_cast<double>(ref_lat_row[d]) * static_cast<double>(ref_lat_row[d]);
                }
                S16_GPU_CHECK(in_bounds, "W2 and ascending top-k combine outside per-element BF16 bounds");
                if (ref_rms_sq > 1e-12) {
                    min_cos = std::min(min_cos, cosine_similarity_f32(g_lat_row.data(), ref_lat_row.data(), D_lat));
                    const float rms = static_cast<float>(std::sqrt(ref_rms_sq / static_cast<double>(D_lat)));
                    for (uint32_t d = 0u; d < D_lat; ++d) {
                        const float rel = std::fabs(g_lat_row[d] - ref_lat_row[d]) / std::max(1.0f, rms);
                        if (rel > max_lat_rel) {
                            max_lat_rel = rel;
                            worst_row = m;
                            worst_col = d;
                        }
                    }
                } else {
                    for (uint32_t d = 0u; d < D_lat; ++d) {
                        S16_GPU_CHECK(g_lat_row[d] == 0.0f, "zero local expert hits must yield exact 0.0f");
                    }
                }
            }
        }
        // Stress the same local expert across many full tiles and a tail.
        // Varying the winning slot exercises every bit of the combine mask.
        constexpr uint32_t kHot = 1089u, kFirst = 23u;
        std::vector<uint16_t> hot_ids(kHot * TopK, 0u);
        std::vector<int32_t> hot_rows(kHot), hot_slots(kHot);
        for (uint32_t i = 0u; i < kHot; ++i) {
            hot_rows[i] = i;
            hot_slots[i] = i % TopK;
            hot_ids[i * TopK + i % TopK] = kFirst;
        }
        d_ids.upload(hot_ids);
        d_rows.upload(hot_rows);
        d_kslots.upload(hot_slots);
        d_csr_rw.upload(std::vector<float>(kHot, 1.0f));
        d_lpt.upload({0u});
        d_nact.upload({1u});
        std::vector<float> ref_hot;
        for (uint32_t M : {kHot, 4u, 8u, 12u, 16u, 24u, 32u, 33u, 63u, 64u, 65u, 96u, 128u, 141u, 256u}) {
            d_offs.upload({0, static_cast<int32_t>(M)});
            S16_CUDA_OK(cudaMemset(d_pair.ptr, 0xff, M * TopK * D_lat * sizeof(s16::bf16_t)));
            S16_CUDA_OK(s16::kernels::launch_moe_lpt144_mxfp8_mxfp4_grouped(
                d_zfp8.ptr, d_zsc.ptr, d_offs.ptr, d_rows.ptr, d_kslots.ptr, d_csr_rw.ptr,
                d_lpt.ptr, d_nact.ptr, d_w13.ptr, d_w13sf.ptr, nullptr, nullptr,
                d_w2.ptr, d_w2sf.ptr, nullptr, nullptr, nullptr,
                d_ifp8.ptr, d_isc.ptr, d_pair.ptr, d_wcnt.ptr, d_lat_f32.ptr,
                M, TopK, D_lat, I_loc, nullptr, nullptr, d_ids.ptr, {kFirst, 1u}));
            std::vector<float> result(M * D_lat);
            S16_CUDA_OK(cudaMemcpy(result.data(), d_lat_f32.ptr, result.size() * sizeof(float),
                                   cudaMemcpyDeviceToHost));
            if (M == kHot) {
                ref_hot = result;
                S16_GPU_CHECK(std::any_of(result.begin(), result.end(),
                                          [](float x) { return std::isfinite(x) && x != 0.0f; }),
                              "hot expert must contribute nonzero output");
            }
            S16_GPU_CHECK(std::equal(result.begin(), result.end(), ref_hot.begin()),
                          "hot expert output must be identical across M tiles");
        }
        S16_GPU_CHECK(min_cos >= 0.99999, "production TopK=16 E=896 Latent MoE cosine vs CPU across M=1..4800");
        std::printf("  [%s] Production Latent MoE %s (TopK=16, E=896, M=1..4800): min_cos=%.7f, rel=%.2e "
                    "worst=(%u,%u) scale_diffs=%zu fp8_diffs=%zu weighted_sum_diffs=%zu\n",
                    failures_before == g_failures ? "PASS" : "FAIL", sc.label, min_cos, max_lat_rel,
                    worst_row, worst_col, scale_ties, lane_ties, bf16_ties);
    }
}

/* ============================================================================
 * Minimal Strictly-Read-Only (O_RDONLY + pread + DONTNEED) SafeTensors Reader
 * for Optional `--real-part16 <dir>` Live Layer-1 Silicon Parity Verification
 * ============================================================================ */

struct StEntry {
    uint64_t begin = 0ULL;
    uint64_t end   = 0ULL;
};

class ReadOnlySafetensorsFile {
public:
    int      fd          = -1;
    uint64_t data_base   = 0ULL;
    std::unordered_map<std::string, StEntry> entries;

    explicit ReadOnlySafetensorsFile(const std::string& path) {
        fd = ::open(path.c_str(), O_RDONLY);
        if (fd < 0) {
            std::fprintf(stderr, "[ERROR] cannot open O_RDONLY: %s\n", path.c_str());
            std::exit(1);
        }
        uint64_t hdr_len = 0ULL;
        if (::pread(fd, &hdr_len, 8, 0) != 8 || hdr_len == 0ULL || hdr_len > (128ULL << 20)) {
            std::fprintf(stderr, "[ERROR] invalid safetensors header length in %s\n", path.c_str());
            std::exit(1);
        }
        std::string json_hdr(static_cast<size_t>(hdr_len), '\0');
        size_t got = 0u;
        while (got < hdr_len) {
            const ssize_t r = ::pread(fd, json_hdr.data() + got, hdr_len - got, static_cast<off_t>(8ULL + got));
            if (r <= 0) break;
            got += static_cast<size_t>(r);
        }
        data_base = 8ULL + hdr_len;
        parse_header(json_hdr);
    }

    ~ReadOnlySafetensorsFile() {
        if (fd >= 0) ::close(fd);
    }

    ReadOnlySafetensorsFile(const ReadOnlySafetensorsFile&)            = delete;
    ReadOnlySafetensorsFile& operator=(const ReadOnlySafetensorsFile&) = delete;

    void read_slice(const std::string& name, size_t byte_off_in_tensor, void* dst, size_t num_bytes) const {
        const auto it = entries.find(name);
        if (it == entries.end()) {
            std::fprintf(stderr, "[ERROR] missing tensor '%s'\n", name.c_str());
            std::exit(1);
        }
        const uint64_t t_size = it->second.end - it->second.begin;
        if (byte_off_in_tensor + num_bytes > t_size) {
            std::fprintf(stderr, "[ERROR] slice OOB on tensor '%s' (%zu + %zu > %llu)\n",
                         name.c_str(), byte_off_in_tensor, num_bytes,
                         static_cast<unsigned long long>(t_size));
            std::exit(1);
        }
        const off_t file_off = static_cast<off_t>(data_base + it->second.begin + byte_off_in_tensor);
        uint8_t* out = static_cast<uint8_t*>(dst);
        size_t done = 0u;
        while (done < num_bytes) {
            const ssize_t r = ::pread(fd, out + done, num_bytes - done, file_off + static_cast<off_t>(done));
            if (r <= 0) {
                std::fprintf(stderr, "[ERROR] pread failed on tensor '%s'\n", name.c_str());
                std::exit(1);
            }
            done += static_cast<size_t>(r);
        }
#ifdef POSIX_FADV_DONTNEED
        (void)::posix_fadvise(fd, file_off, static_cast<off_t>(num_bytes), POSIX_FADV_DONTNEED);
#endif
    }

private:
    void parse_header(const std::string& s) {
        size_t pos = 0u;
        while (pos < s.size()) {
            const size_t q0 = s.find('"', pos);
            if (q0 == std::string::npos) break;
            const size_t q1 = s.find('"', q0 + 1u);
            if (q1 == std::string::npos) break;
            const std::string key = s.substr(q0 + 1u, q1 - q0 - 1u);
            const size_t brace0 = s.find('{', q1 + 1u);
            if (brace0 == std::string::npos) break;
            int depth = 1;
            size_t p = brace0 + 1u;
            while (p < s.size() && depth > 0) {
                if (s[p] == '{') ++depth;
                else if (s[p] == '}') --depth;
                ++p;
            }
            if (key != "__metadata__") {
                const std::string obj = s.substr(brace0, p - brace0);
                const size_t doff = obj.find("\"data_offsets\"");
                if (doff != std::string::npos) {
                    const size_t b0 = obj.find('[', doff);
                    const size_t cm = (b0 != std::string::npos) ? obj.find(',', b0) : std::string::npos;
                    const size_t b1 = (cm != std::string::npos) ? obj.find(']', cm) : std::string::npos;
                    if (b0 != std::string::npos && cm != std::string::npos && b1 != std::string::npos) {
                        const uint64_t bg = std::strtoull(obj.c_str() + b0 + 1u, nullptr, 10);
                        const uint64_t ed = std::strtoull(obj.c_str() + cm + 1u, nullptr, 10);
                        entries.emplace(key, StEntry{bg, ed});
                    }
                }
            }
            pos = p;
        }
    }
};

/* 9. Real Trained Checkpoint Layer-1 (KDA + AttnResidual + 112-Expert Top-16 Latent MoE) Parity */
void run_real_part16_layer1_parity(const std::string& part16_dir) {
    std::printf("=== Suite 9: Live O_RDONLY Real Checkpoint Layer-1 (KDA + Latent MoE) GPU vs s16::cpu_ref ===\n");
    ReadOnlySafetensorsFile st_dense(part16_dir + "/dense-n01.safetensors");
    ReadOnlySafetensorsFile st_exp(part16_dir + "/exp-n01-r00.safetensors");

    constexpr uint32_t H      = 7168u;
    constexpr uint32_t H_loc  = 6u;    /* TP=16 KDA rank-0 heads (96 / 16 = 6) */
    constexpr uint32_t D_kda  = 128u;
    constexpr uint32_t P_loc  = H_loc * D_kda; /* 768 */
    constexpr uint32_t Rf     = 128u;
    constexpr uint32_t E_glob = 896u;
    constexpr uint32_t E_loc  = 112u;  /* Rank-0 local experts in exp-n01-r00.safetensors */
    constexpr uint32_t TopK   = 16u;
    constexpr uint32_t D_lat  = 3584u;
    constexpr uint32_t I_loc  = 1536u;
    constexpr uint32_t S_loc  = 384u;  /* TP=16 shared_experts shard (6144 / 16 = 384) */
    constexpr uint32_t kb_lat = D_lat >> 5u;
    constexpr uint32_t kb_int = I_loc >> 5u;

    const std::string pfx = "language_model.model.layers.1.";

    /* Load Rank-0 Layer-1 norms & KDA weights strictly O_RDONLY */
    std::vector<s16::bf16_t> in_ln(H), sa_rn(H), sa_rp(H), post_ln(H);
    st_dense.read_slice(pfx + "input_layernorm.weight",          0u, in_ln.data(),   H * 2u);
    st_dense.read_slice(pfx + "self_attention_res_norm.weight",  0u, sa_rn.data(),   H * 2u);
    st_dense.read_slice(pfx + "self_attention_res_proj.weight",  0u, sa_rp.data(),   H * 2u);
    st_dense.read_slice(pfx + "post_attention_layernorm.weight", 0u, post_ln.data(), H * 2u);

    std::vector<s16::bf16_t> w_q(P_loc * H), w_k(P_loc * H), w_v(P_loc * H), w_g(P_loc * H);
    std::vector<s16::bf16_t> w_b(H_loc * H), w_fa(Rf * H), w_fb(P_loc * Rf), w_o(H * P_loc);
    std::vector<float>       a_log(H_loc), dt_bias(P_loc), q_cw(P_loc * 4u), k_cw(P_loc * 4u), v_cw(P_loc * 4u), o_norm(D_kda);

    st_dense.read_slice(pfx + "self_attn.q_proj.weight",   0u, w_q.data(),  w_q.size() * 2u);
    st_dense.read_slice(pfx + "self_attn.k_proj.weight",   0u, w_k.data(),  w_k.size() * 2u);
    st_dense.read_slice(pfx + "self_attn.v_proj.weight",   0u, w_v.data(),  w_v.size() * 2u);
    st_dense.read_slice(pfx + "self_attn.g_proj.weight",   0u, w_g.data(),  w_g.size() * 2u);
    st_dense.read_slice(pfx + "self_attn.b_proj.weight",   0u, w_b.data(),  w_b.size() * 2u);
    st_dense.read_slice(pfx + "self_attn.f_a_proj.weight", 0u, w_fa.data(), w_fa.size() * 2u);
    st_dense.read_slice(pfx + "self_attn.f_b_proj.weight", 0u, w_fb.data(), w_fb.size() * 2u);
    st_dense.read_slice(pfx + "self_attn.A_log",           0u, a_log.data(),   H_loc * 4u);
    st_dense.read_slice(pfx + "self_attn.dt_bias",         0u, dt_bias.data(), P_loc * 4u);
    st_dense.read_slice(pfx + "self_attn.q_conv1d.weight", 0u, q_cw.data(),    P_loc * 16u);
    st_dense.read_slice(pfx + "self_attn.k_conv1d.weight", 0u, k_cw.data(),    P_loc * 16u);
    st_dense.read_slice(pfx + "self_attn.v_conv1d.weight", 0u, v_cw.data(),    P_loc * 16u);
    st_dense.read_slice(pfx + "self_attn.o_norm.weight",   0u, o_norm.data(),  D_kda * 4u);

    /* Read full o_proj [7168, 12288] and slice Rank-0 columns [:, 0:768] */
    {
        std::vector<s16::bf16_t> full_o(static_cast<size_t>(H) * 12288u);
        st_dense.read_slice(pfx + "self_attn.o_proj.weight", 0u, full_o.data(), full_o.size() * 2u);
        for (uint32_t r = 0u; r < H; ++r) {
            std::memcpy(w_o.data() + static_cast<size_t>(r) * P_loc,
                        full_o.data() + static_cast<size_t>(r) * 12288u,
                        P_loc * sizeof(s16::bf16_t));
        }
    }

    /* Load Latent MoE router + latent projections + shared_experts + all 112 real MXFP4 experts! */
    std::vector<s16::bf16_t> gate_w(E_glob * H), lat_down(D_lat * H), lat_up(H * D_lat), lat_norm(D_lat);
    std::vector<float>       corr_bias(E_glob);
    std::vector<s16::bf16_t> sh_gate(S_loc * H), sh_up(S_loc * H), sh_down(H * S_loc);

    st_dense.read_slice(pfx + "block_sparse_moe.gate.weight",                  0u, gate_w.data(),    gate_w.size() * 2u);
    st_dense.read_slice(pfx + "block_sparse_moe.gate.e_score_correction_bias", 0u, corr_bias.data(), corr_bias.size() * 4u);
    st_dense.read_slice(pfx + "block_sparse_moe.routed_expert_down_proj.weight", 0u, lat_down.data(), lat_down.size() * 2u);
    st_dense.read_slice(pfx + "block_sparse_moe.routed_expert_up_proj.weight",   0u, lat_up.data(),   lat_up.size() * 2u);
    st_dense.read_slice(pfx + "block_sparse_moe.routed_expert_norm.weight",      0u, lat_norm.data(), lat_norm.size() * 2u);
    st_dense.read_slice(pfx + "block_sparse_moe.shared_experts.gate_proj.weight", 0u, sh_gate.data(), sh_gate.size() * 2u);
    st_dense.read_slice(pfx + "block_sparse_moe.shared_experts.up_proj.weight",   0u, sh_up.data(),   sh_up.size() * 2u);
    {
        std::vector<s16::bf16_t> full_sd(static_cast<size_t>(H) * 6144u);
        st_dense.read_slice(pfx + "block_sparse_moe.shared_experts.down_proj.weight", 0u, full_sd.data(), full_sd.size() * 2u);
        for (uint32_t r = 0u; r < H; ++r) {
            std::memcpy(sh_down.data() + static_cast<size_t>(r) * S_loc,
                        full_sd.data() + static_cast<size_t>(r) * 6144u,
                        S_loc * sizeof(s16::bf16_t));
        }
    }

    const size_t w1_pk_sz  = static_cast<size_t>(I_loc) * (D_lat >> 1u); /* 2,752,512 B */
    const size_t w1_sc_sz  = static_cast<size_t>(I_loc) * kb_lat;        /*   172,032 B */
    const size_t w13_pk_sz = 2u * w1_pk_sz;
    const size_t w13_sc_sz = 2u * w1_sc_sz;
    const size_t w13_sf_sz = s16::SfAtom32x4::swizzled_size_bytes(2u * I_loc, kb_lat);

    const size_t w2_pk_sz  = static_cast<size_t>(D_lat) * (I_loc >> 1u); /* 2,752,512 B */
    const size_t w2_sc_sz  = static_cast<size_t>(D_lat) * kb_int;        /*   172,032 B */
    const size_t w2_sf_sz  = s16::SfAtom32x4::swizzled_size_bytes(D_lat, kb_int);

    std::vector<s16::mxfp4_e2m1x2_t> w13_pk(E_loc * w13_pk_sz);
    std::vector<s16::ue8m0_t>        w13_sc_rm(E_loc * w13_sc_sz);
    std::vector<s16::ue8m0_t>        w13_sf(E_loc * w13_sf_sz);

    std::vector<s16::mxfp4_e2m1x2_t> w2_pk(E_loc * w2_pk_sz);
    std::vector<s16::ue8m0_t>        w2_sc_rm(E_loc * w2_sc_sz);
    std::vector<s16::ue8m0_t>        w2_sf(E_loc * w2_sf_sz);

    for (uint32_t e = 0u; e < E_loc; ++e) {
        const std::string ep = pfx + "block_sparse_moe.experts." + std::to_string(e) + ".";
        st_exp.read_slice(ep + "w1.weight_packed", 0u, w13_pk.data() + e * w13_pk_sz, w1_pk_sz);
        st_exp.read_slice(ep + "w3.weight_packed", 0u, w13_pk.data() + e * w13_pk_sz + w1_pk_sz, w1_pk_sz);
        st_exp.read_slice(ep + "w1.weight_scale",  0u, w13_sc_rm.data() + e * w13_sc_sz, w1_sc_sz);
        st_exp.read_slice(ep + "w3.weight_scale",  0u, w13_sc_rm.data() + e * w13_sc_sz + w1_sc_sz, w1_sc_sz);
        s16::SfAtom32x4::swizzle_scales(
            w13_sc_rm.data() + e * w13_sc_sz, 2u * I_loc, kb_lat, w13_sf.data() + e * w13_sf_sz);

        st_exp.read_slice(ep + "w2.weight_packed", 0u, w2_pk.data() + e * w2_pk_sz, w2_pk_sz);
        st_exp.read_slice(ep + "w2.weight_scale",  0u, w2_sc_rm.data() + e * w2_sc_sz, w2_sc_sz);
        s16::SfAtom32x4::swizzle_scales(
            w2_sc_rm.data() + e * w2_sc_sz, D_lat, kb_int, w2_sf.data() + e * w2_sf_sz);
    }

    /* Upload real trained Layer-1 weights to GB10 GPU */
    DevBuf<s16::bf16_t> d_in_ln(in_ln), d_sa_rn(sa_rn), d_sa_rp(sa_rp), d_post_ln(post_ln);
    DevBuf<s16::bf16_t> d_wq(w_q), d_wk(w_k), d_wv(w_v), d_wg(w_g), d_wb(w_b), d_wfa(w_fa), d_wfb(w_fb), d_wo(w_o);
    DevBuf<float>       d_alog(a_log), d_dtb(dt_bias), d_qcw(q_cw), d_kcw(k_cw), d_vcw(v_cw), d_onorm(o_norm);
    DevBuf<s16::bf16_t> d_gw(gate_w), d_ldown(lat_down), d_lup(lat_up), d_lnorm(lat_norm);
    DevBuf<float>       d_cbias(corr_bias);
    DevBuf<s16::bf16_t> d_shg(sh_gate), d_shu(sh_up), d_shd(sh_down);
    DevBuf<s16::mxfp4_e2m1x2_t> d_w13(w13_pk), d_w2(w2_pk);
    DevBuf<s16::ue8m0_t>        d_w13sf(w13_sf), d_w2sf(w2_sf);

    uint64_t rng = 0x20261226ULL;
    auto cfg = S16ModelConfig::kimi_k31_pro();

    for (uint32_t M : {1u, 8u, 24u}) {
        std::vector<s16::bf16_t> x_in(static_cast<size_t>(M) * H);
        for (auto& v : x_in) v = s16::bf16_t::from_float(rand_uniform(rng, -0.35f, 0.35f));

        /* --- A. Real Trained Layer-1 KDA Forward (GPU vs s16::cpu_ref) --- */
        std::vector<s16::bf16_t> ref_p(M * H), ref_bank(M * 8u * H, s16::bf16_t::from_bits(0u)), ref_h0(M * H);
        uint32_t ref_nvb = 0u;
        s16::cpu_ref::attn_residual_init_l0_bf16(
            x_in.data(), in_ln.data(), ref_p.data(), ref_bank.data(), ref_nvb, ref_h0.data(),
            M, H, 8u, S16_K31_RMS_NORM_EPS);

        std::vector<float> cq_f(M * P_loc), ck_f(M * P_loc), cv_f(M * P_loc), cg_f(M * P_loc);
        std::vector<float> cb_f(M * H_loc), cfa_f(M * Rf), ca_f(M * P_loc);
        s16::cpu_ref::gemm_bf16_f32(ref_h0.data(), w_q.data(),  cq_f.data(),  M, P_loc, H);
        s16::cpu_ref::gemm_bf16_f32(ref_h0.data(), w_k.data(),  ck_f.data(),  M, P_loc, H);
        s16::cpu_ref::gemm_bf16_f32(ref_h0.data(), w_v.data(),  cv_f.data(),  M, P_loc, H);
        s16::cpu_ref::gemm_bf16_f32(ref_h0.data(), w_g.data(),  cg_f.data(),  M, P_loc, H);
        s16::cpu_ref::gemm_bf16_f32(ref_h0.data(), w_b.data(),  cb_f.data(),  M, H_loc, H);
        s16::cpu_ref::gemm_bf16_f32(ref_h0.data(), w_fa.data(), cfa_f.data(), M, Rf,    H);

        std::vector<s16::bf16_t> cfa_b(M * Rf), cq_b(M * P_loc), ck_b(M * P_loc), cv_b(M * P_loc), cg_b(M * P_loc), ca_b(M * P_loc), cb_b(M * H_loc);
        for (size_t i = 0u; i < cfa_f.size(); ++i) cfa_b[i] = s16::bf16_t::from_float(cfa_f[i]);
        s16::cpu_ref::gemm_bf16_f32(cfa_b.data(), w_fb.data(), ca_f.data(), M, P_loc, Rf);
        for (size_t i = 0u; i < cq_f.size(); ++i) {
            cq_b[i] = s16::bf16_t::from_float(cq_f[i]);
            ck_b[i] = s16::bf16_t::from_float(ck_f[i]);
            cv_b[i] = s16::bf16_t::from_float(cv_f[i]);
            cg_b[i] = s16::bf16_t::from_float(cg_f[i]);
            ca_b[i] = s16::bf16_t::from_float(ca_f[i]);
            ca_f[i] = ca_b[i].to_float();
        }
        for (size_t i = 0u; i < cb_f.size(); ++i) {
            cb_b[i] = s16::bf16_t::from_float(cb_f[i]);
            cb_f[i] = cb_b[i].to_float();
        }

        std::vector<s16::bf16_t> zero_hist(3u * 3u * P_loc, s16::bf16_t::from_bits(0u));
        std::vector<float> cqs(M * P_loc), cks(M * P_loc), cvc(M * P_loc), cqh(M * P_loc), ckh(M * P_loc), cgl(M * P_loc), cbt(M * H_loc);
        s16::cpu_ref::kda_short_conv1d_silu_step(cq_b.data(), nullptr, q_cw.data(), zero_hist.data(), cqs.data(), M, P_loc);
        s16::cpu_ref::kda_short_conv1d_silu_step(ck_b.data(), nullptr, k_cw.data(), zero_hist.data(), cks.data(), M, P_loc);
        s16::cpu_ref::kda_short_conv1d_silu_step(cv_b.data(), nullptr, v_cw.data(), zero_hist.data(), cvc.data(), M, P_loc);
        s16::cpu_ref::l2_norm_heads_f32(cqs.data(), cqh.data(), M, H_loc, D_kda);
        s16::cpu_ref::l2_norm_heads_f32(cks.data(), ckh.data(), M, H_loc, D_kda);
        s16::cpu_ref::kda_safe_gate_f32(ca_f.data(), a_log.data(), dt_bias.data(), cb_f.data(), cgl.data(), cbt.data(), M, H_loc, D_kda);

        std::vector<float> cssm(H_loc * D_kda * D_kda, 0.0f), c_attn(M * P_loc, 0.0f);
        s16::cpu_ref::kda_chunkwise_wy_prefill_f32(
            cqh.data(), ckh.data(), cvc.data(), cgl.data(), cbt.data(), cssm.data(), c_attn.data(), M, H_loc, D_kda);

        std::vector<s16::bf16_t> c_gated(M * P_loc);
        for (size_t th = 0u; th < static_cast<size_t>(M) * H_loc; ++th) {
            const float* oh = c_attn.data() + th * D_kda;
            const s16::bf16_t* gh = cg_b.data() + th * D_kda;
            float sq = 0.0f;
            for (uint32_t d = 0u; d < D_kda; ++d) sq += oh[d] * oh[d];
            const float inv_rms = 1.0f / std::sqrt(sq / 128.0f + S16_K31_RMS_NORM_EPS);
            for (uint32_t d = 0u; d < D_kda; ++d) {
                const float sig = 1.0f / (1.0f + std::exp(-gh[d].to_float()));
                c_gated[th * D_kda + d] = s16::bf16_t::from_float((oh[d] * inv_rms) * o_norm[d] * sig);
            }
        }
        std::vector<float> ref_kda_out_f32(M * H, 0.0f);
        s16::cpu_ref::gemm_bf16_f32(c_gated.data(), w_o.data(), ref_kda_out_f32.data(), M, H, P_loc);

        /* Execute identical KDA pipeline on live GB10 GPU! */
        DevBuf<s16::bf16_t> d_xin(x_in), d_p(M * H), d_bank(M * 8u * H), d_h0(M * H);
        S16_CUDA_OK(s16::kernels::launch_attn_res_init_l0(
            d_xin.ptr, d_in_ln.ptr, d_p.ptr, d_bank.ptr, d_h0.ptr, nullptr, nullptr,
            M, H, 8u, S16_K31_RMS_NORM_EPS, false, nullptr));

        DevBuf<s16::bf16_t> d_qb(M * P_loc), d_kb(M * P_loc), d_vb(M * P_loc), d_gb(M * P_loc);
        DevBuf<s16::bf16_t> d_bb(M * H_loc), d_fab(M * Rf), d_ab(M * P_loc), d_zhist(zero_hist);
        S16_CUDA_OK(s16::kernels::launch_dense_gemm_bf16_or_mxfp8_wormhole(d_h0.ptr, nullptr, nullptr, d_wq.ptr,  nullptr, nullptr, d_qb.ptr,  M, P_loc, H,  false, nullptr, nullptr, 0ULL, nullptr));
        S16_CUDA_OK(s16::kernels::launch_dense_gemm_bf16_or_mxfp8_wormhole(d_h0.ptr, nullptr, nullptr, d_wk.ptr,  nullptr, nullptr, d_kb.ptr,  M, P_loc, H,  false, nullptr, nullptr, 0ULL, nullptr));
        S16_CUDA_OK(s16::kernels::launch_dense_gemm_bf16_or_mxfp8_wormhole(d_h0.ptr, nullptr, nullptr, d_wv.ptr,  nullptr, nullptr, d_vb.ptr,  M, P_loc, H,  false, nullptr, nullptr, 0ULL, nullptr));
        S16_CUDA_OK(s16::kernels::launch_dense_gemm_bf16_or_mxfp8_wormhole(d_h0.ptr, nullptr, nullptr, d_wg.ptr,  nullptr, nullptr, d_gb.ptr,  M, P_loc, H,  false, nullptr, nullptr, 0ULL, nullptr));
        S16_CUDA_OK(s16::kernels::launch_dense_gemm_bf16_or_mxfp8_wormhole(d_h0.ptr, nullptr, nullptr, d_wb.ptr,  nullptr, nullptr, d_bb.ptr,  M, H_loc, H,  false, nullptr, nullptr, 0ULL, nullptr));
        S16_CUDA_OK(s16::kernels::launch_dense_gemm_bf16_or_mxfp8_wormhole(d_h0.ptr, nullptr, nullptr, d_wfa.ptr, nullptr, nullptr, d_fab.ptr, M, Rf,    H,  false, nullptr, nullptr, 0ULL, nullptr));
        S16_CUDA_OK(s16::kernels::launch_dense_gemm_bf16_or_mxfp8_wormhole(d_fab.ptr,nullptr, nullptr, d_wfb.ptr, nullptr, nullptr, d_ab.ptr,  M, P_loc, Rf, false, nullptr, nullptr, 0ULL, nullptr));

        DevBuf<float> d_qh(M * P_loc), d_kh(M * P_loc), d_vc(M * P_loc), d_gl(M * P_loc), d_bt(M * H_loc);
        S16_CUDA_OK(s16::kernels::launch_kda_fused_conv_silu_l2_gate(
            d_qb.ptr, d_kb.ptr, d_vb.ptr, nullptr,
            d_qcw.ptr, d_kcw.ptr, d_vcw.ptr, d_zhist.ptr,
            d_ab.ptr, d_alog.ptr, d_dtb.ptr, d_bb.ptr,
            d_qh.ptr, d_kh.ptr, d_vc.ptr, d_gl.ptr, d_bt.ptr,
            M, H_loc, D_kda, S16_K31_KDA_L2_NORM_EPS, S16_K31_KDA_GATE_LOWER_BOUND, nullptr));

        DevBuf<float> d_ssm(H_loc * D_kda * D_kda), d_attn_f32(M * P_loc), d_kda_out_f32(M * H);
        S16_CUDA_OK(s16::kernels::launch_kda_chunk_wy_prefill(
            d_qh.ptr, d_kh.ptr, d_vc.ptr, d_gl.ptr, d_bt.ptr, d_ssm.ptr, d_attn_f32.ptr,
            M, H_loc, D_kda, nullptr));

        DevBuf<s16::bf16_t> d_gated(M * P_loc), d_kda_out_bf16(M * H);
        S16_CUDA_OK(s16::kernels::launch_kda_fused_rmsnorm_gated(
            d_attn_f32.ptr, d_gb.ptr, d_onorm.ptr, d_gated.ptr, M, H_loc, D_kda, S16_K31_RMS_NORM_EPS, nullptr));
        S16_CUDA_OK(s16::kernels::launch_gemm_bf16_sm121_f32(
            d_gated.ptr, d_wo.ptr, d_kda_out_f32.ptr, M, H, P_loc, nullptr));
        S16_CUDA_OK(s16::kernels::launch_dense_gemm_bf16_or_mxfp8_wormhole(
            d_gated.ptr, nullptr, nullptr, d_wo.ptr, nullptr, nullptr, d_kda_out_bf16.ptr,
            M, H, P_loc, false, nullptr, nullptr, 0ULL, nullptr));

        /* --- B. Real Trained Layer-1 AttnResidual + 112-Expert Top-16 Latent MoE Forward --- */
        std::vector<s16::bf16_t> ref_kda_bf16(M * H), ref_h_mlp(M * H);
        for (size_t i = 0u; i < ref_kda_out_f32.size(); ++i) {
            ref_kda_bf16[i] = s16::bf16_t::from_float(ref_kda_out_f32[i]);
        }
        s16::cpu_ref::attn_residual_aggregate_bf16(
            ref_kda_bf16.data(), ref_p.data(), ref_bank.data(), ref_nvb, false,
            sa_rn.data(), sa_rp.data(), post_ln.data(), nullptr, ref_h_mlp.data(),
            M, H, 8u, S16_K31_RMS_NORM_EPS);

        DevBuf<s16::bf16_t> d_h_mlp(M * H);
        S16_CUDA_OK(s16::kernels::launch_attn_res_fused_aggregate(
            d_kda_out_bf16.ptr, d_p.ptr, d_bank.ptr, 1u, false,
            d_sa_rn.ptr, d_sa_rp.ptr, d_post_ln.ptr,
            nullptr, d_h_mlp.ptr, nullptr, nullptr, nullptr,
            M, H, 8u, S16_K31_RMS_NORM_EPS, false, nullptr));

        DevBuf<s16::bf16_t> d_z_lat(M * D_lat);
        S16_CUDA_OK(s16::kernels::launch_dense_gemm_bf16_or_mxfp8_wormhole(
            d_h_mlp.ptr, nullptr, nullptr, d_ldown.ptr, nullptr, nullptr, d_z_lat.ptr,
            M, D_lat, H, false, nullptr, nullptr, 0ULL, nullptr));
        S16_CUDA_OK(cudaDeviceSynchronize());

        std::vector<float> gpu_kda_f32;
        std::vector<s16::bf16_t> gpu_h_mlp, gpu_z_lat;
        d_kda_out_f32.download(gpu_kda_f32);
        d_h_mlp.download(gpu_h_mlp);
        d_z_lat.download(gpu_z_lat);

        const double kda_cos = cosine_similarity_f32(gpu_kda_f32.data(), ref_kda_out_f32.data(), M * H);

        /* Quantize z_lat to block-32 MXFP8 and run real 112-expert LPT MoE on GPU vs s16::cpu_ref! */
        std::vector<s16::fp8_e4m3_t> z_fp8(M * D_lat);
        std::vector<s16::ue8m0_t>    z_sc(M * kb_lat);
        for (uint32_t m = 0u; m < M; ++m) {
            for (uint32_t b = 0u; b < kb_lat; ++b) {
                s16::quantize_mxfp8_block32_bf16(
                    gpu_z_lat.data() + static_cast<size_t>(m) * D_lat + b * 32u,
                    z_fp8.data() + static_cast<size_t>(m) * D_lat + b * 32u,
                    z_sc[static_cast<size_t>(m) * kb_lat + b]);
            }
        }
        DevBuf<s16::fp8_e4m3_t> d_zfp8(z_fp8), d_ifp8(static_cast<size_t>(M) * TopK * I_loc);
        DevBuf<s16::ue8m0_t>    d_zsc(z_sc),   d_isc(static_cast<size_t>(M) * TopK * kb_int);
        DevBuf<uint16_t>        d_ids(M * TopK), d_lpt(E_loc);
        DevBuf<float>           d_ws(M * TopK), d_csr_rw(M * TopK), d_lat_partial(M * D_lat);
        DevBuf<int32_t>         d_offs(E_loc + 1u), d_rows(M * TopK), d_kslots(M * TopK);
        DevBuf<uint32_t>        d_nact(1u), d_wcnt(2u);
        DevBuf<s16::bf16_t>     d_pair(static_cast<size_t>(M) * TopK * D_lat), d_znorm(M * D_lat);
        DevBuf<float>           d_moe_up_f32(M * H);

        S16_CUDA_OK(s16::kernels::launch_moe_router_topk16_lpt_csr(
            d_h_mlp.ptr, d_gw.ptr, d_cbias.ptr,
            d_ids.ptr, d_ws.ptr,
            d_offs.ptr, d_rows.ptr, d_kslots.ptr, d_csr_rw.ptr,
            d_lpt.ptr, d_nact.ptr,
            M, H, E_glob, TopK, {0u, E_loc}, S16_K31_ROUTED_SCALING_FACTOR, nullptr));

        S16_CUDA_OK(s16::kernels::launch_moe_lpt144_mxfp8_mxfp4_grouped(
            d_zfp8.ptr, d_zsc.ptr,
            d_offs.ptr, d_rows.ptr, d_kslots.ptr, d_csr_rw.ptr,
            d_lpt.ptr, d_nact.ptr,
            d_w13.ptr, d_w13sf.ptr, nullptr, nullptr,
            d_w2.ptr, d_w2sf.ptr, nullptr, nullptr, nullptr,
            d_ifp8.ptr, d_isc.ptr, d_pair.ptr, d_wcnt.ptr, d_lat_partial.ptr,
            M, TopK, D_lat, I_loc, nullptr));

        S16_CUDA_OK(s16::kernels::launch_moe_post_combine_rmsnorm3584(
            d_lat_partial.ptr, d_lnorm.ptr, d_znorm.ptr, M, D_lat, S16_K31_RMS_NORM_EPS, nullptr));
        S16_CUDA_OK(s16::kernels::launch_gemm_bf16_sm121_f32(
            d_znorm.ptr, d_lup.ptr, d_moe_up_f32.ptr, M, H, D_lat, nullptr));
        S16_CUDA_OK(cudaDeviceSynchronize());

        /* CPU reference on the exact same real trained Layer-1 Latent MoE weights! */
        std::vector<float> ref_lat_down_f(M * D_lat);
        s16::cpu_ref::gemm_bf16_f32(ref_h_mlp.data(), lat_down.data(), ref_lat_down_f.data(), M, D_lat, H);
        std::vector<s16::bf16_t> ref_z_lat(M * D_lat);
        for (size_t i = 0u; i < ref_lat_down_f.size(); ++i) ref_z_lat[i] = s16::bf16_t::from_float(ref_lat_down_f[i]);

        std::vector<s16::cpu_ref::RouterTopKSelection> ref_sels(M);
        s16::cpu_ref::moe_router_noaux_tc_ref(ref_h_mlp.data(), gate_w.data(), corr_bias.data(), ref_sels.data(), M, cfg);

        std::vector<float> ref_lat_partial(M * D_lat, 0.0f);
        uint32_t local_hits = 0u;
        for (uint32_t m = 0u; m < M; ++m) {
            for (uint32_t k = 0u; k < TopK; ++k) {
                const uint16_t gid = ref_sels[m].expert_ids[k];
                if (gid >= E_loc) continue;
                ++local_hits;
                const float rw = ref_sels[m].weights[k];
                std::vector<float> gu(2u * I_loc, 0.0f);
                s16::cpu_ref::gemm_mxfp8_mxfp4_f32(
                    ref_z_lat.data() + static_cast<size_t>(m) * D_lat,
                    w13_pk.data() + static_cast<size_t>(gid) * w13_pk_sz,
                    w13_sc_rm.data() + static_cast<size_t>(gid) * w13_sc_sz,
                    gu.data(), 1u, 2u * I_loc, D_lat);

                std::vector<s16::fp8_e4m3_t> iq(I_loc);
                std::vector<s16::ue8m0_t>    isc(kb_int);
                for (uint32_t b = 0u; b < kb_int; ++b) {
                    float s32[32];
                    for (uint32_t j = 0u; j < 32u; ++j) {
                        s32[j] = s16::cpu_ref::situ_scalar_f32(gu[b * 32u + j], gu[I_loc + b * 32u + j]);
                    }
                    s16::quantize_mxfp8_block32(s32, iq.data() + b * 32u, isc[b]);
                }
                const auto* w2p = w2_pk.data() + static_cast<size_t>(gid) * w2_pk_sz;
                const auto* w2s = w2_sc_rm.data() + static_cast<size_t>(gid) * w2_sc_sz;
                for (uint32_t d = 0u; d < D_lat; ++d) {
                    float acc = 0.0f;
                    for (uint32_t b = 0u; b < kb_int; ++b) {
                        acc += s16::dot_mxfp8_mxfp4_block32(
                            iq.data() + b * 32u, isc[b],
                            w2p + static_cast<size_t>(d) * (I_loc >> 1u) + b * 16u,
                            w2s[static_cast<size_t>(d) * kb_int + b]);
                    }
                    ref_lat_partial[static_cast<size_t>(m) * D_lat + d] +=
                        s16::bf16_t::from_float(acc * rw).to_float();
                }
            }
        }

        std::vector<float> ref_znorm_f(M * D_lat), ref_moe_up_f(M * H);
        s16::cpu_ref::rmsnorm_f32(ref_lat_partial.data(), lat_norm.data(), ref_znorm_f.data(), M, D_lat, S16_K31_RMS_NORM_EPS);
        std::vector<s16::bf16_t> ref_znorm_b(M * D_lat);
        for (size_t i = 0u; i < ref_znorm_f.size(); ++i) ref_znorm_b[i] = s16::bf16_t::from_float(ref_znorm_f[i]);
        s16::cpu_ref::gemm_bf16_f32(ref_znorm_b.data(), lat_up.data(), ref_moe_up_f.data(), M, H, D_lat);

        std::vector<float> gpu_lat_partial, gpu_moe_up_f;
        d_lat_partial.download(gpu_lat_partial);
        d_moe_up_f32.download(gpu_moe_up_f);

        const double moe_lat_cos = (local_hits > 0u)
            ? cosine_similarity_f32(gpu_lat_partial.data(), ref_lat_partial.data(), M * D_lat)
            : 1.0;
        const double moe_up_cos  = (local_hits > 0u)
            ? cosine_similarity_f32(gpu_moe_up_f.data(), ref_moe_up_f.data(), M * H)
            : 1.0;

        /* Also verify shared_experts shard [384, 7168] -> SiTU -> [7168, 384] */
        DevBuf<float> d_sh_g(M * S_loc), d_sh_u(M * S_loc), d_sh_out(M * H);
        S16_CUDA_OK(s16::kernels::launch_gemm_bf16_sm121_f32(d_h_mlp.ptr, d_shg.ptr, d_sh_g.ptr, M, S_loc, H, nullptr));
        S16_CUDA_OK(s16::kernels::launch_gemm_bf16_sm121_f32(d_h_mlp.ptr, d_shu.ptr, d_sh_u.ptr, M, S_loc, H, nullptr));
        std::vector<float> g_shg, g_shu, c_shg(M * S_loc), c_shu(M * S_loc), c_shout(M * H);
        d_sh_g.download(g_shg);
        d_sh_u.download(g_shu);
        s16::cpu_ref::gemm_bf16_f32(ref_h_mlp.data(), sh_gate.data(), c_shg.data(), M, S_loc, H);
        s16::cpu_ref::gemm_bf16_f32(ref_h_mlp.data(), sh_up.data(),   c_shu.data(), M, S_loc, H);

        std::vector<s16::bf16_t> g_sh_inter(M * S_loc), c_sh_inter(M * S_loc);
        for (size_t i = 0u; i < g_sh_inter.size(); ++i) {
            g_sh_inter[i] = s16::bf16_t::from_float(s16::cpu_ref::situ_scalar_f32(g_shg[i], g_shu[i]));
            c_sh_inter[i] = s16::bf16_t::from_float(s16::cpu_ref::situ_scalar_f32(c_shg[i], c_shu[i]));
        }
        DevBuf<s16::bf16_t> d_sh_inter(g_sh_inter);
        S16_CUDA_OK(s16::kernels::launch_gemm_bf16_sm121_f32(d_sh_inter.ptr, d_shd.ptr, d_sh_out.ptr, M, H, S_loc, nullptr));
        std::vector<float> g_shout;
        d_sh_out.download(g_shout);
        s16::cpu_ref::gemm_bf16_f32(c_sh_inter.data(), sh_down.data(), c_shout.data(), M, H, S_loc);
        const double sh_cos = cosine_similarity_f32(g_shout.data(), c_shout.data(), M * H);

        S16_GPU_CHECK(kda_cos >= 0.9995 && moe_lat_cos >= 0.9995 && moe_up_cos >= 0.9995 && sh_cos >= 0.9995,
                      "real part16 Layer-1 KDA + Latent MoE + shared_experts cos_sim >= 0.9995 vs s16::cpu_ref");
        std::printf("  [PASS] Real Layer-1 (M=%-2u, local_moe_hits=%-3u): KDA cos=%.6f | MoE_lat cos=%.6f | MoE_up cos=%.6f | Shared cos=%.6f\n",
                    M, local_hits, kda_cos, moe_lat_cos, moe_up_cos, sh_cos);
    }
}

/* 10. Cold-DRAM Bandwidth (256 MiB Rotating Pool >> 24 MiB L2) Benchmark */
void run_cold_dram_bandwidth_benchmark() {
    std::printf("=== Cold-DRAM Bandwidth Benchmark (256 MiB Rotating Pool >> 24 MiB L2) ===\n");
    constexpr size_t kPoolBytes = 256ULL * 1024ULL * 1024ULL;
    uint8_t* d_pool = nullptr;
    S16_CUDA_OK(cudaMalloc(reinterpret_cast<void**>(&d_pool), kPoolBytes));
    S16_CUDA_OK(cudaMemset(d_pool, 0x3C, kPoolBytes));

    DevBuf<s16::bf16_t> d_a(2048ULL * 7168ULL);
    DevBuf<float>       d_c(2048ULL * 10240ULL);
    S16_CUDA_OK(cudaMemset(d_a.ptr, 0x3C, d_a.count * sizeof(s16::bf16_t)));

    cudaEvent_t ev0{}, ev1{};
    S16_CUDA_OK(cudaEventCreate(&ev0));
    S16_CUDA_OK(cudaEventCreate(&ev1));

    struct Shape { const char* name; uint32_t N; uint32_t K; };
    const Shape bf16_shapes[] = {
        {"latent_down [224, 7168]",   224u,  7168u},
        {"shared_gu   [384, 7168]",   384u,  7168u},
        {"kda_qkvg    [768, 7168]",   768u,  7168u},
        {"mla_qa     [1536, 7168]",  1536u,  7168u},
        {"shared_dn  [7168,  384]",  7168u,   384u},
        {"kda_oproj  [7168,  768]",  7168u,   768u},
        {"mla_oproj  [7168, 1536]",  7168u,  1536u},
        {"moe_up     [7168, 3584]",  7168u,  3584u},
        {"lm_head   [10240, 7168]", 10240u,  7168u},
    };

    std::printf("--- 1. launch_gemm_bf16_sm121_f32 Cold-DRAM GB/s (%% of 245 GB/s, TFLOPS) ---\n");
    for (const auto& s : bf16_shapes) {
        const size_t w_bytes = ((static_cast<size_t>(s.N) * s.K * 2ULL) + 255ULL) & ~255ULL;
        const size_t slots   = std::max<size_t>(1u, kPoolBytes / w_bytes);
        const int    iters   = std::max<int>(64, static_cast<int>(slots * 2u));

        std::printf("  %-25s:", s.name);
        for (uint32_t M : {1u, 8u, 24u, 128u}) {
            for (int i = 0; i < 8; ++i) {
                const auto* w_ptr = reinterpret_cast<const s16::bf16_t*>(d_pool + (static_cast<size_t>(i) % slots) * w_bytes);
                S16_CUDA_OK(s16::kernels::launch_gemm_bf16_sm121_f32(d_a.ptr, w_ptr, d_c.ptr, M, s.N, s.K, nullptr));
            }
            S16_CUDA_OK(cudaDeviceSynchronize());
            S16_CUDA_OK(cudaEventRecord(ev0));
            for (int i = 0; i < iters; ++i) {
                const auto* w_ptr = reinterpret_cast<const s16::bf16_t*>(d_pool + (static_cast<size_t>(i) % slots) * w_bytes);
                S16_CUDA_OK(s16::kernels::launch_gemm_bf16_sm121_f32(d_a.ptr, w_ptr, d_c.ptr, M, s.N, s.K, nullptr));
            }
            S16_CUDA_OK(cudaEventRecord(ev1));
            S16_CUDA_OK(cudaEventSynchronize(ev1));
            float ms = 0.0f;
            S16_CUDA_OK(cudaEventElapsedTime(&ms, ev0, ev1));
            const double bytes  = static_cast<double>(s.N) * s.K * 2.0 + static_cast<double>(M) * s.K * 2.0 + static_cast<double>(M) * s.N * 4.0;
            const double gbs    = (bytes * iters) / (ms * 1e6);
            const double tflops = (2.0 * M * s.N * s.K * iters) / (ms * 1e9);
            std::printf("  M=%-3u %5.1f GB/s (%5.1f%%, %4.1f TF)", M, gbs, gbs / 2.45, tflops);
        }
        std::printf("\n");
    }

    const Shape fp4_shapes[] = {
        {"moe_w13_ep8  [3072, 3584]",  3072u, 3584u},
        {"moe_w2_ep8   [3584, 1536]",  3584u, 1536u},
        {"moe_w13_ep16 [6144, 3584]",  6144u, 3584u},
        {"moe_w2_ep16  [3584, 3072]",  3584u, 3072u},
        {"lmhead_fp4  [10240, 7168]", 10240u, 7168u},
    };
    std::printf("--- 2. launch_gemm_mxfp8_mxfp4_sm121_f32 Cold-DRAM GB/s (%% of 245 GB/s, TFLOPS) ---\n");
    for (const auto& s : fp4_shapes) {
        const uint32_t kb        = s.K >> 5u;
        const size_t pk_bytes    = static_cast<size_t>(s.N) * (s.K >> 1u);
        const size_t sf_bytes    = s16::SfAtom32x4::swizzled_size_bytes(s.N, kb);
        const size_t slot_stride = (pk_bytes + sf_bytes + 255ULL) & ~255ULL;
        const size_t slots       = std::max<size_t>(1u, kPoolBytes / slot_stride);
        const int    iters       = std::max<int>(64, static_cast<int>(slots * 2u));

        std::printf("  %-25s:", s.name);
        for (uint32_t M : {1u, 8u, 24u, 128u}) {
            for (int i = 0; i < 8; ++i) {
                uint8_t* base = d_pool + (static_cast<size_t>(i) % slots) * slot_stride;
                S16_CUDA_OK(s16::kernels::launch_gemm_mxfp8_mxfp4_sm121_f32(
                    d_a.ptr, reinterpret_cast<const s16::mxfp4_e2m1x2_t*>(base),
                    reinterpret_cast<const s16::ue8m0_t*>(base + pk_bytes),
                    nullptr, nullptr, nullptr, d_c.ptr, M, s.N, s.K, nullptr));
            }
            S16_CUDA_OK(cudaDeviceSynchronize());
            S16_CUDA_OK(cudaEventRecord(ev0));
            for (int i = 0; i < iters; ++i) {
                uint8_t* base = d_pool + (static_cast<size_t>(i) % slots) * slot_stride;
                S16_CUDA_OK(s16::kernels::launch_gemm_mxfp8_mxfp4_sm121_f32(
                    d_a.ptr, reinterpret_cast<const s16::mxfp4_e2m1x2_t*>(base),
                    reinterpret_cast<const s16::ue8m0_t*>(base + pk_bytes),
                    nullptr, nullptr, nullptr, d_c.ptr, M, s.N, s.K, nullptr));
            }
            S16_CUDA_OK(cudaEventRecord(ev1));
            S16_CUDA_OK(cudaEventSynchronize(ev1));
            float ms = 0.0f;
            S16_CUDA_OK(cudaEventElapsedTime(&ms, ev0, ev1));
            const double bytes  = static_cast<double>(pk_bytes + static_cast<size_t>(s.N) * kb) +
                                  static_cast<double>(M) * s.K * 2.0 + static_cast<double>(M) * s.N * 4.0;
            const double gbs    = (bytes * iters) / (ms * 1e6);
            const double tflops = (2.0 * M * s.N * s.K * iters) / (ms * 1e9);
            std::printf("  M=%-3u %5.1f GB/s (%5.1f%%, %4.1f TF)", M, gbs, gbs / 2.45, tflops);
        }
        std::printf("\n");
    }

    /* 3. Grouped LPT MoE (TopK = 16, E = 896) rotating across cold 982 MiB expert slab! */
    std::printf("--- 3. launch_moe_lpt144_mxfp8_mxfp4_grouped (TopK=16, E=896, 982 MiB Cold Slab) ---\n");
    const Shape layouts[] = {
        {"GroupedMoE EP8/TP2 (112e)", 112u, 1536u},
        {"GroupedMoE EP16 (56e)", 56u, 3072u},
        {"GroupedMoE EP2/TP8 (448e)", 448u, 384u},
        {"GroupedMoE EP1/TP16 (896e)", 896u, 192u},
    };
    for (const auto& [label, E_loc, I_loc] : layouts) {
        const uint32_t D_lat  = 3584u;
        const uint32_t TopK   = 16u;
        const uint32_t kb_lat = D_lat >> 5u;
        const uint32_t kb_int = I_loc >> 5u;

        const size_t w13_exp_pk = static_cast<size_t>(2u * I_loc) * (D_lat >> 1u);
        const size_t w13_exp_sf = s16::SfAtom32x4::swizzled_size_bytes(2u * I_loc, kb_lat);
        const size_t w2_exp_pk  = static_cast<size_t>(D_lat) * (I_loc >> 1u);
        const size_t w2_exp_sf = I_loc == 192u ? D_lat * kb_int :
            s16::SfAtom32x4::swizzled_size_bytes(D_lat, kb_int);
        const double bytes_per_active_exp =
            static_cast<double>(w13_exp_pk + static_cast<size_t>(2u * I_loc) * kb_lat +
                                w2_exp_pk  + static_cast<size_t>(D_lat) * kb_int);

        DevBuf<s16::mxfp4_e2m1x2_t> d_w13(E_loc * w13_exp_pk), d_w2(E_loc * w2_exp_pk);
        DevBuf<s16::ue8m0_t>        d_w13sf(E_loc * w13_exp_sf), d_w2sf(E_loc * w2_exp_sf);
        S16_CUDA_OK(cudaMemset(d_w13.ptr,   0x24, d_w13.count));
        S16_CUDA_OK(cudaMemset(d_w13sf.ptr, 0x7F, d_w13sf.count));
        S16_CUDA_OK(cudaMemset(d_w2.ptr,    0x24, d_w2.count));
        S16_CUDA_OK(cudaMemset(d_w2sf.ptr,  0x7F, d_w2sf.count));

        DevBuf<s16::fp8_e4m3_t> d_zfp8(24u * D_lat), d_ifp8(24u * TopK * I_loc);
        DevBuf<s16::ue8m0_t>    d_zsc(24u * kb_lat), d_isc(24u * TopK * kb_int);
        DevBuf<s16::bf16_t>     d_pair(24u * TopK * D_lat);
        DevBuf<uint32_t>        d_wcnt(2u);
        DevBuf<float>           d_lat_out(24u * D_lat);

        S16_CUDA_OK(cudaMemset(d_zfp8.ptr, 0x38, d_zfp8.count));
        S16_CUDA_OK(cudaMemset(d_zsc.ptr, 0x7f, d_zsc.count));
        std::printf("  %-27s:", label);
        for (uint32_t M : {1u, 8u, 24u}) {
            /* Rotate distinct local active experts across steps so every step streams cold experts from 982 MiB! */
            const uint32_t active_per_step =
                std::min<uint32_t>(E_loc, std::max<uint32_t>(1u, (M * TopK * E_loc + 448u) / 896u));
            const uint32_t num_rot = std::max<uint32_t>(8u, E_loc / std::max<uint32_t>(1u, active_per_step));

            std::vector<DevBuf<int32_t>>  rot_offs(num_rot), rot_rows(num_rot), rot_kslots(num_rot);
            std::vector<DevBuf<float>>    rot_rw(num_rot);
            std::vector<DevBuf<uint16_t>> rot_lpt(num_rot), rot_ids(num_rot);
            std::vector<DevBuf<uint32_t>> rot_nact(num_rot);

            for (uint32_t r = 0u; r < num_rot; ++r) {
                std::vector<int32_t>  h_cnt(E_loc, 0), h_offs(E_loc + 1u, 0);
                std::vector<int32_t>  h_rows, h_kslots;
                std::vector<float>    h_rw;
                std::vector<uint16_t> h_lpt;
                const uint32_t base_e = (r * active_per_step) % E_loc;
                const uint32_t local_pairs = active_per_step;
                for (uint32_t p = 0u; p < local_pairs; ++p) {
                    const uint32_t lid = (base_e + (p % active_per_step)) % E_loc;
                    h_cnt[lid] += 1;
                }
                int32_t pref = 0;
                for (uint32_t e = 0u; e < E_loc; ++e) {
                    h_offs[e] = pref;
                    if (h_cnt[e] > 0) h_lpt.push_back(static_cast<uint16_t>(e));
                    pref += h_cnt[e];
                }
                h_offs[E_loc] = pref;
                h_rows.resize(static_cast<size_t>(pref));
                h_kslots.resize(static_cast<size_t>(pref));
                h_rw.assign(static_cast<size_t>(pref), 0.125f);
                for (int32_t p = 0; p < pref; ++p) {
                    h_rows[static_cast<size_t>(p)]   = p % static_cast<int32_t>(M);
                    h_kslots[static_cast<size_t>(p)] = (p / static_cast<int32_t>(M)) % static_cast<int32_t>(TopK);
                }
                // Exercise the same fused combine as the runner. Remote
                // IDs map outside [0,E_loc). EP1 fills all sixteen slots.
                std::vector<uint16_t> ids(M * TopK, static_cast<uint16_t>(E_loc));
                for (int32_t p = 0; p < pref; ++p)
                    ids[h_rows[p] * TopK + h_kslots[p]] = h_lpt[p];
                rot_ids[r].count = ids.size();
                S16_CUDA_OK(cudaMalloc(reinterpret_cast<void**>(&rot_ids[r].ptr), ids.size() * sizeof(uint16_t)));
                rot_ids[r].upload(ids);
                std::vector<uint32_t> h_na = {static_cast<uint32_t>(h_lpt.size())};
                h_lpt.resize(E_loc, 0u);

                rot_offs[r].count = E_loc + 1u; S16_CUDA_OK(cudaMalloc(reinterpret_cast<void**>(&rot_offs[r].ptr), (E_loc + 1u) * 4u)); rot_offs[r].upload(h_offs);
                rot_rows[r].count = h_rows.size(); S16_CUDA_OK(cudaMalloc(reinterpret_cast<void**>(&rot_rows[r].ptr), h_rows.size() * 4u)); rot_rows[r].upload(h_rows);
                rot_kslots[r].count = h_kslots.size(); S16_CUDA_OK(cudaMalloc(reinterpret_cast<void**>(&rot_kslots[r].ptr), h_kslots.size() * 4u)); rot_kslots[r].upload(h_kslots);
                rot_rw[r].count = h_rw.size(); S16_CUDA_OK(cudaMalloc(reinterpret_cast<void**>(&rot_rw[r].ptr), h_rw.size() * 4u)); rot_rw[r].upload(h_rw);
                rot_lpt[r].count = E_loc; S16_CUDA_OK(cudaMalloc(reinterpret_cast<void**>(&rot_lpt[r].ptr), E_loc * 2u)); rot_lpt[r].upload(h_lpt);
                rot_nact[r].count = 1u; S16_CUDA_OK(cudaMalloc(reinterpret_cast<void**>(&rot_nact[r].ptr), 4u)); rot_nact[r].upload(h_na);
            }

            const int iters = static_cast<int>(num_rot * 4u);
            for (int i = 0; i < 4; ++i) {
                const uint32_t r = static_cast<uint32_t>(i) % num_rot;
                S16_CUDA_OK(s16::kernels::launch_moe_lpt144_mxfp8_mxfp4_grouped(
                    d_zfp8.ptr, d_zsc.ptr, rot_offs[r].ptr, rot_rows[r].ptr, rot_kslots[r].ptr, rot_rw[r].ptr,
                    rot_lpt[r].ptr, rot_nact[r].ptr, d_w13.ptr, d_w13sf.ptr, nullptr, nullptr,
                    d_w2.ptr, d_w2sf.ptr, nullptr, nullptr, nullptr,
                    d_ifp8.ptr, d_isc.ptr, d_pair.ptr, d_wcnt.ptr, d_lat_out.ptr,
                    M, TopK, D_lat, I_loc, nullptr, nullptr, rot_ids[r].ptr, {0u, E_loc}));
            }
            S16_CUDA_OK(cudaDeviceSynchronize());
            S16_CUDA_OK(cudaEventRecord(ev0));
            for (int i = 0; i < iters; ++i) {
                const uint32_t r = static_cast<uint32_t>(i) % num_rot;
                S16_CUDA_OK(s16::kernels::launch_moe_lpt144_mxfp8_mxfp4_grouped(
                    d_zfp8.ptr, d_zsc.ptr, rot_offs[r].ptr, rot_rows[r].ptr, rot_kslots[r].ptr, rot_rw[r].ptr,
                    rot_lpt[r].ptr, rot_nact[r].ptr, d_w13.ptr, d_w13sf.ptr, nullptr, nullptr,
                    d_w2.ptr, d_w2sf.ptr, nullptr, nullptr, nullptr,
                    d_ifp8.ptr, d_isc.ptr, d_pair.ptr, d_wcnt.ptr, d_lat_out.ptr,
                    M, TopK, D_lat, I_loc, nullptr, nullptr, rot_ids[r].ptr, {0u, E_loc}));
            }
            S16_CUDA_OK(cudaEventRecord(ev1));
            S16_CUDA_OK(cudaEventSynchronize(ev1));
            float ms = 0.0f;
            S16_CUDA_OK(cudaEventElapsedTime(&ms, ev0, ev1));
            // Each active expert in this fixture owns one routed row.
            const double step_bytes = active_per_step * bytes_per_active_exp;
            const double gbs = (step_bytes * iters) / (ms * 1e6);
            std::printf("  M=%-2u (%2ue) %5.1f GB/s (%5.1f%%)", M, active_per_step, gbs, gbs / 2.45);
        }
        std::printf("\n");
    }

    // Count unique streamed B data and scale bytes per call. The pool
    // rotates both planes together, including for the 10,240-row head.
    std::printf("--- 4. launch_dense_split_sm121 MXFP8 (cold weight + scale GB/s) ---\n");
    const Shape mx_shapes[] = {
        {"kda_qkvg", 3206u, 7168u}, {"kda_proj", 768u, 7168u},
        {"kda_out", 7168u, 768u}, {"mla_front", 1152u, 7168u},
        {"latent_down", 224u, 7168u}, {"shared_gu", 448u, 3584u},
        {"lm_head", 10240u, 7168u},
    };
    DevBuf<s16::fp8_e4m3_t> act(128u * 7168u);
    DevBuf<s16::ue8m0_t> act_sc(128u * 224u);
    for (const auto& [name, n, k] : mx_shapes) {
        const size_t data_bytes = size_t(n) * k;
        const size_t scale_bytes = size_t(n) * ((k / 32u + 3u) & ~3u);
        const size_t stride = (data_bytes + scale_bytes + 255u) & ~size_t(255u);
        const size_t slots = kPoolBytes / stride;
        const size_t iters = std::max<size_t>(64u, slots * 2u);
        S16_CUDA_OK(s16::kernels::launch_quantize_bf16_weight_to_mxfp8_rowmajor(
            d_a.ptr, act.ptr, act_sc.ptr, 128u, k));
        S16_CUDA_OK(cudaMemset(d_pool, 0x38, kPoolBytes));
        for (size_t slot = 0u; slot < slots; ++slot)
            S16_CUDA_OK(cudaMemset(d_pool + slot * stride + data_bytes, 0x7f, scale_bytes));
        s16::kernels::FusedSplitOutDesc out{};
        out.num_outs = 1u;
        out.total_cols = out.cols[0] = n;
        out.dst[0] = d_c.ptr;
        out.dst_is_f32[0] = 1u;
        out.prepacked = true;
        std::printf("  %-12s [%5u,%4u]", name, n, k);
        for (uint32_t m : {1u, 8u, 24u, 128u}) {
            const auto run = [&](size_t i) {
                const auto* wt = d_pool + (i % slots) * stride;
                const auto* sc = reinterpret_cast<const s16::ue8m0_t*>(wt + data_bytes);
                S16_CUDA_OK(s16::kernels::launch_dense_split_sm121(
                    act.ptr, act_sc.ptr, wt, sc, out, m, k, nullptr));
            };
            for (size_t i = 0; i < 8u; ++i) run(i);
            S16_CUDA_OK(cudaEventRecord(ev0));
            for (size_t i = 0; i < iters; ++i) run(i + 8u);
            S16_CUDA_OK(cudaEventRecord(ev1));
            S16_CUDA_OK(cudaEventSynchronize(ev1));
            float ms = 0.f;
            S16_CUDA_OK(cudaEventElapsedTime(&ms, ev0, ev1));
            const double gbs = double(data_bytes + scale_bytes) * iters / (ms * 1e6);
            std::printf("  M=%-3u %5.1f GB/s (%5.1f us)", m, gbs, 1000.0 * ms / iters);
        }
        std::printf("\n");
    }
    S16_CUDA_OK(cudaEventDestroy(ev0));
    S16_CUDA_OK(cudaEventDestroy(ev1));
    S16_CUDA_OK(cudaFree(d_pool));
}

#ifdef S16_DIRECT
// The Direct harness links the production runner. Replay the same graph
// with changed inputs and compare against the original 256-lane reduction.
void test_dspark_markov_tiles() {
    using namespace s16;
    constexpr uint32_t V = 10240u, off = 3u * V, H = 7168u, R = 512u, n = 3u;
    std::vector<DsparkTransition> active{{1, 7}, {0, 8}, {1, 9}};
    std::vector<kernels::DsparkRow> rows{{0, 121, 0, 0}, {1, 456, 0, 1}};
    std::vector<WireDsparkDraft> drafts{{0, 121, 7, 1}, {1, 456, 8, 1}};
    drafts[0].temperature = 1.0f;
    drafts[0].philox_seed = 123456789u;
    std::vector<float> base(2 * V, 1.0f), delta(n * V), mvec(n * R, -1.0f);
    std::vector<bf16_t> hidden(2 * H, bf16_t::from_float(1.f)), weight(H + R, bf16_t::from_float(1.f));
    // 7168 - 512 * 14 + bias = 0.
    std::fill(weight.begin() + H, weight.end(), bf16_t::from_float(14.f));
    DevBuf<DsparkTransition> da(active);
    DevBuf<kernels::DsparkRow> dr(rows);
    DevBuf<WireDsparkDraft> dd(drafts);
    DevBuf<float> db(base), dl(delta), dm(mvec);
    DevBuf<bf16_t> dh(hidden), dw(weight), scratch(n * H);
    DevBuf<DsparkInlineTop2Pkt> packets(n);
    cudaStream_t stream{};
    cudaGraph_t graph{};
    cudaGraphExec_t exec{};
    S16_CUDA_OK(cudaStreamCreateWithFlags(&stream, cudaStreamNonBlocking));
    S16_CUDA_OK(cudaStreamBeginCapture(stream, cudaStreamCaptureModeThreadLocal));
    S16_CUDA_OK(gpu_engine::launch_dspark_markov_top2(
        da.ptr, dr.ptr, dd.ptr, db.ptr, dl.ptr, dh.ptr, dm.ptr, dw.ptr, nullptr,
        scratch.ptr, scratch.count * sizeof(bf16_t), packets.ptr, n, V, off, H, R, stream));
    S16_CUDA_OK(cudaStreamEndCapture(stream, &graph));
    S16_CUDA_OK(cudaGraphInstantiate(&exec, graph, 0ULL));
    for (uint32_t replay = 0; replay < 2u; ++replay) {
        // Cross-tile ties, an inclusive 4.5 cutoff with all other tiles
        // just outside it, and an unfiltered shared-Gumbel replay.
        const uint32_t first = 37u + 256u * replay;
        std::fill(delta.begin(), delta.end(), 0.0f);
        delta[first] = delta[4096] = delta[V - 1] = 3.0f;
        delta[V + 31] = 5.0f;
        delta[V + 1023] = 0.5f;
        drafts[0].top_p = replay ? 1.f : 0.95f;
        dd.upload(drafts);
        dl.upload(delta);
        S16_CUDA_OK(cudaGraphLaunch(exec, stream));
        S16_CUDA_OK(cudaStreamSynchronize(stream));
        std::vector<DsparkInlineTop2Pkt> got;
        packets.download(got);
        for (uint32_t t = 0; t < n; ++t) {
            const auto& row = rows[active[t].row];
            const auto raw = [&](uint32_t v) { return delta[t * V + v] + base[active[t].row * V + v]; };
            const float mx = t == 0u ? 4.f : t == 1u ? 6.f : 1.f;
            float lanes[256]{};
            int32_t id0 = -1, id1 = -1;
            float best = -INFINITY, second = -INFINITY;
            for (uint32_t v = 0; v < V; ++v) {
                const float score = dspark_rank_logit(drafts[row.request], row.pos, off + v, raw(v), mx);
                if (score > best) {
                    id1 = id0; second = best;
                    id0 = v; best = score;
                } else if (score > second) {
                    id1 = v; second = score;
                }
                lanes[v % 256u] += std::exp(raw(v) - mx);
            }
            float total = 0.0f;
            for (uint32_t w = 0; w < 256u; w += 32u) {
                for (uint32_t step = 16; step; step >>= 1)
                    for (uint32_t i = 0; i < step; ++i) lanes[w + i] += lanes[w + i + step];
                total += lanes[w];
            }
            const auto& p = got[t];
            S16_GPU_CHECK(p.id0 == int32_t(off) + id0 && p.id1 == int32_t(off) + id1 &&
                          p.raw0 == raw(id0) && p.raw1 == raw(id1), "Markov tile winners and raw logits");
            S16_GPU_CHECK(p.conf == 0.5f && p.local_max == mx && f32_ulp_distance(p.local_exp_sum, total) <= 1u,
                          "Markov tile confidence and unperturbed normalizer");
        }
    }
    S16_CUDA_OK(cudaGraphExecDestroy(exec));
    S16_CUDA_OK(cudaGraphDestroy(graph));
    S16_CUDA_OK(cudaStreamDestroy(stream));
}
#endif

// Reproduce the original aligned-vector or scalar RMSNorm reduction on
// host. Sign-flipped rows have identical sums. Choose eps so the inverse
// RMS is exactly 2, avoiding any host/device rsqrt approximation tolerance.
void test_dspark_add_rmsnorm() {
    using namespace s16;
    constexpr uint32_t rows = 3u;
    uint64_t rng = 20270101u;
    for (uint32_t dim : {257u, 224u, S16_DSPARK_HIDDEN_SIZE}) {
        const size_t count = rows * dim;
        const bool mx = !(dim & 31u);
        const uint32_t scale_stride = ((dim / 32u) + 3u) & ~3u;
        std::vector<bf16_t> x(count), delta_b(count), w(dim);
        std::vector<float> delta_f(count);
        for (uint32_t c = 0; c < dim; ++c) {
            w[c] = bf16_t::from_float(rand_uniform(rng));
            const float a = rand_uniform(rng, -0.25f, 0.25f);
            const float b = rand_uniform(rng, -0.25f, 0.25f);
            for (uint32_t r = 0; r < rows; ++r) {
                const float sign = ((c >> r) & 1u) ? -1.f : 1.f;
                x[r * dim + c] = bf16_t::from_float(sign * a);
                delta_b[r * dim + c] = bf16_t::from_float(sign * b);
                delta_f[r * dim + c] = sign * b;
            }
        }
        DevBuf<bf16_t> residual(count), weight(w), db(delta_b), norm(count);
        DevBuf<float> df(delta_f);
        for (uint32_t mode = 0; mode < 3u; ++mode) {
            std::vector<bf16_t> added = x, expected(count), actual;
            for (size_t i = 0; mode && i < count; ++i) {
                const float delta = mode == 1u ? delta_b[i].to_float() : delta_f[i];
                added[i] = bf16_t::from_float(x[i].to_float() + delta);
            }
            std::array<float, 256> sq{};
            const uint32_t width = (dim & 7u) ? 1u : 8u;
            for (uint32_t c = 0; c < dim; ++c) {
                const float v = added[c].to_float();
                sq[(c / width) & 255u] += v * v;
            }
            for (uint32_t step : {16u, 8u, 4u, 2u, 1u})
                for (uint32_t warp = 0; warp < 256u; warp += 32u)
                    for (uint32_t lane = 0; lane < step; ++lane)
                        sq[warp + lane] += sq[warp + lane + step];
            for (uint32_t step : {128u, 64u, 32u})
                for (uint32_t i = 0; i < step; i += 32u) sq[i] += sq[i + step];
            const float eps = 0.25f - sq[0] / dim;
            for (size_t i = 0; i < count; ++i)
                expected[i] = bf16_t::from_float(added[i].to_float() * 2.f * w[i % dim].to_float());

            // Check the seed, MX-only projection input, and in-place final norm.
            const bool inplace = mode == 2u;
            const bool mx_only = mode == 1u && mx;
            auto* out = inplace ? residual.ptr : mx_only ? nullptr : norm.ptr;
            DevBuf<fp8_e4m3_t> fp8(mx ? count : 0u);
            DevBuf<ue8m0_t> scales(mx ? rows * scale_stride : 0u);
            residual.upload(x);
            S16_CUDA_OK(kernels::launch_dspark_add_rmsnorm(residual.ptr, mode == 1u ? db.ptr : nullptr,
                mode == 2u ? df.ptr : nullptr, weight.ptr, out, fp8.ptr, scales.ptr, rows, dim, eps, nullptr));
            residual.download(actual);
            S16_GPU_CHECK(actual == (inplace ? expected : added), "DSpark BF16 residual rounding or alias");
            if (!inplace && !mx_only) {
                norm.download(actual);
                S16_GPU_CHECK(actual == expected, "DSpark normalized BF16 bytes");
            }
            if (mx) {
                std::vector<fp8_e4m3_t> q, ref_q(count);
                std::vector<ue8m0_t> sc, ref_sc(rows * scale_stride, ue8m0_t{0x7fu});
                for (uint32_t r = 0; r < rows; ++r)
                    for (uint32_t c = 0; c < dim; c += 32u)
                        quantize_mxfp8_block32_bf16(expected.data() + r * dim + c, ref_q.data() + r * dim + c,
                                                     ref_sc[r * scale_stride + c / 32u]);
                fp8.download(q);
                scales.download(sc);
                S16_GPU_CHECK(q == ref_q && sc == ref_sc, "DSpark MXFP8 bytes and padded scales");
            }
        }
    }
}

} // namespace

int main(int argc, char** argv) {
    std::setvbuf(stdout, nullptr, _IONBF, 0);
    std::string real_part16_dir;
    bool run_bench_bw = false;
    bool mla_only = false;
    bool moe_only = false;
    for (int i = 1; i < argc; ++i) {
        if (std::strcmp(argv[i], "--real-part16") == 0 && (i + 1) < argc) {
            real_part16_dir = argv[++i];
        } else if (std::strcmp(argv[i], "--bench-bw") == 0) {
            run_bench_bw = true;
        } else if (std::strcmp(argv[i], "--mla-only") == 0) {
            mla_only = true;
        } else if (std::strcmp(argv[i], "--moe-only") == 0) {
            moe_only = true;
        }
    }

    std::printf("=== spark16-fast Live GB10 Blackwell (sm_121a) Silicon vs s16::cpu_ref Parity ===\n");
    test_00_gb10_sm121_device_properties();
    if (mla_only) {
        test_04_strict_nope_dsa_indexer_and_sparse_mla_splitk8(true);
        return g_failures != 0;
    }
    if (moe_only) {
        test_08_production_topk16_moe896();
        return g_failures != 0;
    }
    test_01_attn_residual_9cand_rmsnorm_mxfp8_pdl();
    test_attn_res_packed_7168();
    test_dense_split();
    test_prepacked_dense();
    test_prefill_projection_strips();
    test_dense_verify_widths();
    test_02_sm121_mxf8f4_m16n8k32_and_bf16_m16n8k16_gemms();
    test_03_kda_conv_tree_verify_commit_and_chunk_wy();
    test_04_strict_nope_dsa_indexer_and_sparse_mla_splitk8();
    test_05_latent_moe_router896_lpt144_mxfp4_and_rmsnorm3584();
    test_06_certified_lmhead_dspark_moonvit_and_16way_sharded_verify();
    test_batched_stochastic_tree_verify();
    test_dspark_add_rmsnorm();
#ifdef S16_DIRECT
    test_dspark_markov_tiles();
#endif
    test_07_production_tp16_bf16_shapes();
    test_08_production_topk16_moe896();

    if (!real_part16_dir.empty()) {
        run_real_part16_layer1_parity(real_part16_dir);
    }
    if (run_bench_bw) {
        run_cold_dram_bandwidth_benchmark();
    }

    if (g_failures != 0) {
        std::fprintf(stderr, "=== FAILED with %d failure(s) ===\n", g_failures);
        return 1;
    }
    std::printf("=== ALL LIVE GB10 (sm_121a) GPU KERNEL PARITY SUITES PASSED 100%% ===\n");
    return 0;
}
