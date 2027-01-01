// Run the production verifier's dispatch, staging, radix selection and
// rank-major packet layout without a GPU. The silicon suite separately
// compares the real radix, winner and tree walk kernels against serial runs.
#include "s16_gpu_engine.cuh"
#include <cassert>
#include <cstdio>
#include <new>

namespace {
using namespace s16;
using gpu_engine::GpuVerifiedTreeResult;
using gpu_engine::GpuVerifyTreeSamplingMeta;
using namespace s16::kernels;

constexpr int cudaSuccess = 0;
unsigned calls, fail_at;
bool fail_gumbel;
int status() { return ++calls == fail_at ? 1 : cudaSuccess; }
int cudaSetDevice(int) { return status(); }
int cudaGetLastError() { return status(); }
namespace rt {
int stream_sync(int) { return status(); }
int memcpy_h2d_async(void* dst, const void* src, size_t bytes, int) {
    if (status()) return 1;
    std::memcpy(dst, src, bytes);
    return cudaSuccess;
}
}

struct TestFabric {
    // Each shard contributes the same histogram. Absolute IDs are owned by
    // rank zero in this fixture. Duplicate packets leave the cutoff unchanged.
    bool pair_ag16(uint64_t, const void* src, size_t bytes, void* dst) {
        if (status()) return false;
        for (unsigned i = 0; i < 16; ++i)
            std::memcpy(static_cast<uint8_t*>(dst) + i * bytes, src, bytes);
        return true;
    }
    bool ar16_f32(uint64_t, const float*, float*, size_t) { std::abort(); }
};

struct GpuRunnerHandle {
    struct { unsigned world_size = 16, rank = 0; } init_cfg;
    struct { unsigned vocab_size = 163840; int eos_token_id = 2; } cfg;
    struct { int compute_stream() const { return 0; } } streams;
    TestFabric fabric_storage, *fabric = &fabric_storage;
    int device_ordinal = 0;
    uint32_t last_forward_rows = 0;
    static constexpr size_t coll_half_bytes = 4u << 20;
    alignas(128) uint8_t h_coll_tx[coll_half_bytes], h_coll_rx[coll_half_bytes];
    WireTreeCmd d_verify_cmd[S16_MAX_SLOTS];
    uint32_t d_verify_gen_counts[10240], d_verify_gram_bits[32 * 320];
    uint8_t d_verify_gram_armed[32], d_verify_gram_any[32];
    float storage[kMaxDecodeRows * 10240], *d_local_logits = storage;
    float d_cert_ub_scratch[kMaxDecodeRows * 10240];
};

#define S16_LAUNCH_KERNEL(fn, grid, block, shared, stream, ...) fn(__VA_ARGS__)
template<class... A> void s16_gpu_sharded_greedy_argmax_kernel(A...) { std::abort(); }
template<class... A> void s16_sharded_logprob_stats_pass1_kernel(A...) { std::abort(); }
template<class... A> void s16_sharded_logprob_stats_pass2_kernel(A...) { std::abort(); }

void s16_sharded_nucleus_max_and_child_prob_kernel(
    const WireTreeCmd* cmd, const float* logits, const uint32_t* counts, const uint32_t* bits,
    const uint8_t* armed, const uint8_t* any, float* scores, const float*, const int32_t*,
    float* maxima, float*, unsigned n, unsigned width, unsigned, unsigned words, int,
    float frequency, float presence, unsigned mode) {
    assert(!mode && n == cmd->num_nodes);
    if (!bits) {
        assert(!counts && !armed && !any && !frequency && !presence);
        for (unsigned i = 0; i < n; ++i) {
            const auto* row = logits + i * width;
            std::copy_n(row, width, scores + i * width);
            maxima[i] = *std::max_element(row, row + width);
        }
        return;
    }
    assert(counts && armed && any);
    const unsigned token = 1u + cmd->slot;
    assert(counts[token] == token && presence == 0.1f * token && frequency == 0.01f * token);
    for (unsigned i = 0; i < n; ++i) {
        assert(armed[i] && any[i] && bits[i * words + token / 32] == (1u << (token % 32)));
        assert(logits[i * width] == static_cast<float>(100u * token + i));
        maxima[i] = scores[i * width] = logits[i * width];
    }
}

// Use a one-token distribution for each row. This makes exact cutoffs
// predictable, including across ragged trees, different seeds and temperatures.
namespace kernels {
using namespace s16::kernels;
int launch_gpu_sharded_penalty_grammar_gumbel_max(
    const float* scores, const uint32_t*, const int32_t*, const int32_t*, const uint32_t*,
    const uint32_t*, const uint8_t*, const uint8_t*, const uint64_t* seeds, const uint64_t* steps,
    const uint64_t* positions, const float* temperatures, const float* maxima, const float*, const float*,
    ShardedGumbelWinner* local, unsigned n, unsigned width, unsigned, unsigned, int, int) {
    if (status() || fail_gumbel) return 1;
    for (unsigned i = 0; i < n; ++i) {
        assert(temperatures[i] == 0x1p-22f && maxima[i] == 64.f);
        const auto seed = dev_derive_philox_step_seed(seeds[i], steps[i]);
        local[i] = {-INFINITY, -1};
        for (int id : {3, 49}) {
            const double u = dev_philox4x32_uniform_f64(seed, positions[i], id, 0x53313647u);
            const float score = centered_gumbel_score(scores[i * width + id], maxima[i],
                                                       1.0 / temperatures[i], -std::log(-std::log(u)));
            if (score > local[i].best_gumbel) local[i] = {score, id};
        }
    }
    return cudaSuccess;
}
int launch_gpu_sharded_nucleus_radix(
    float* scores, const float* maxima, float, const NucleusRadixRow* state,
    NucleusRadixBins* local, unsigned n, unsigned width, unsigned, unsigned,
    unsigned shift, bool mass, int, const NucleusSampling* params) {
    if (status()) return 1;
    for (unsigned i = 0; i < n; ++i) {
        const auto token = static_cast<unsigned>(scores[i * width]) / 100u;
        assert(params[i].temperature == 0.25f * token && params[i].top_p == 0.50f + 0.01f * token);
        assert(mass && (!maxima || maxima[i] == scores[i * width]));
        assert(state[i].prefix == ((uint64_t(token) >> (shift + 7u)) << (shift + 7u)));
        local[i] = {};
        local[i].bins[(uint64_t(token) >> shift) & 127u] = 1.0;
    }
    return cudaSuccess;
}

int launch_gpu_sharded_nucleus_tree_verify(
    const WireTreeCmd* cmd, const float*, const uint32_t*, const uint32_t*, const uint8_t*, const uint8_t*,
    const float*, const float*, const float* tau, const int32_t* tie, const float*, const float*,
    const ShardedGumbelWinner* gathered, const ShardedGumbelWinner*, ShardedNucleusAr16Summary*,
    ShardedGumbelWinner* local, ShardedGumbelWinner*, GpuTreeVerifyOutcome* out, unsigned n,
    unsigned, unsigned, unsigned, int, int, float, float, unsigned phase, int) {
    if (status()) return 1;
    assert(cmd->temperature == 1.0f && cmd->num_nodes == n);
    for (unsigned i = 0; i < n; ++i) {
        const auto token = cmd->slot + 1;
        const auto seed = dev_derive_philox_step_seed(cmd->philox_seed, cmd->philox_step);
        const auto score = float(dev_philox4x32_uniform_f64(seed, cmd->base_pos + i, token, 0x53313647u));
        if (!phase) {
            assert(tau[i] == 0.0f && tie[i] == token);
            local[i] = {score, token};
        } else {
            for (unsigned rank = 0; rank < 16u; ++rank) {
                const auto& winner = gathered[16u * i + rank];
                assert(winner.best_tok == token && winner.best_gumbel == score);
            }
        }
    }
    if (phase) {
        *out = {};
        out->slot = cmd->slot;
        out->philox_step_used = cmd->philox_step;
        out->bonus_token_id = gathered[0].best_tok;
        out->committed_count = 1;
        out->accepted_path_mask = 1;
    }
    return cudaSuccess;
}
} // namespace kernels

#include "../src/cuda_runtime/sharded_verify.hpp"

void test_tiny_temperature(GpuRunnerHandle& runner) {
    // Compare two serial draws with a tree whose child is the first draw.
    // The full logits and Philox position must survive both gather rounds.
    runner.last_forward_rows = 2;
    std::fill_n(runner.storage, 2 * 10240u, -INFINITY);
    for (unsigned row : {0u, 10240u})
        runner.storage[row + 3] = runner.storage[row + 49] = 64.f;
    WireTreeCmd cmd{};
    cmd.temperature = 0x1p-22f;
    cmd.top_p = 1.f;
    cmd.verify_mode = static_cast<uint8_t>(SpecVerifyMode::kSharedGumbel);
    cmd.nodes[0] = {7, -1, 0, 1.f, 1.f};
    GpuVerifyTreeSamplingMeta mt{};
    auto draw = [&](uint16_t width, unsigned pos) {
        cmd.num_nodes = width;
        cmd.base_pos = pos;
        uint64_t seq = 0;
        GpuVerifiedTreeResult result{};
        assert(vt_verify_trees_sharded_gpu(&runner, seq, &cmd, &mt, 1, &result) && seq == 2);
        return result;
    };
    unsigned left = 0;
    for (cmd.philox_seed = 1; cmd.philox_seed <= 64; ++cmd.philox_seed) {
        const int first = draw(1, 700).bonus_token_id;
        assert(first == 3 || first == 49);
        left += first == 3;
        const int second = draw(1, 701).bonus_token_id;
        cmd.nodes[1] = {first, 0, 1, 1.f, 1.f};
        const auto tree = draw(2, 700);
        assert(tree.committed_count == 2 && tree.bonus_token_id == second);
    }
    assert(left && left < 64);
}

void test_verification(unsigned count) {
    static GpuRunnerHandle runner;
    std::vector<WireTreeCmd> trees(count);
    std::vector<GpuVerifyTreeSamplingMeta> metas(count);
    std::vector<GpuVerifiedTreeResult> out(count), serial(count);
    unsigned rows = 0;
    for (unsigned t = 0; t < count; ++t) {
        auto& cmd = trees[t];
        const unsigned token = count - t;
        cmd.slot = token - 1;
        cmd.num_nodes = 1u + 2u * (t % 4u);
        cmd.temperature = 0.25f * token;
        cmd.top_p = 0.50f + 0.01f * token;
        cmd.base_pos = 700 + t;
        cmd.philox_seed = (1ULL << 40) + t;
        cmd.philox_step = token;
        cmd.verify_mode = static_cast<uint8_t>(SpecVerifyMode::kSharedGumbel);
        auto& mt = metas[t];
        mt.has_grammar = 1;
        mt.frequency_penalty = 0.01f * token;
        mt.presence_penalty = 0.1f * token;
        mt.sparse_gen_counts.emplace_back(token, token);
        mt.node_grammar_armed.assign(cmd.num_nodes, 1);
        mt.node_grammar_any_allowed.assign(cmd.num_nodes, 1);
        mt.global_grammar_bits.resize(cmd.num_nodes * 5120);
        for (uint16_t u = 0; u < cmd.num_nodes; ++u) {
            cmd.nodes[u] = {7, int16_t(u - 1), u, 0.9f, 0.9f};
            mt.global_grammar_bits[u * 5120 + token / 32u] = 1u << (token % 32u);
            runner.storage[(rows + u) * 10240u] = float(100u * token + u);
        }
        runner.d_local_logits = runner.storage + rows * 10240u;
        runner.last_forward_rows = cmd.num_nodes;
        uint64_t seq = 0;
        assert(vt_verify_trees_sharded_gpu(&runner, seq, &cmd, &mt, 1, &serial[t]) && seq == 9);
        rows += cmd.num_nodes;
    }
    runner.d_local_logits = runner.storage;
    runner.last_forward_rows = rows;
    uint64_t seq = 0;
    calls = 0;
    assert(vt_verify_trees_sharded_gpu(&runner, seq, trees.data(), metas.data(), count, out.data()));
    assert(seq == 9 && rows == count * 4);
    assert(!std::memcmp(out.data(), serial.data(), out.size() * sizeof(out[0])));
    if (count == 8) {
        // Fail each metadata transfer, launch, sync and gather in turn.
        // A previous successful step has already populated all scratch.
        const unsigned total = calls;
        for (fail_at = 1; fail_at <= total; ++fail_at) {
            for (auto& v : out) v.bonus_token_id = -77;
            calls = 0;
            assert(!vt_verify_trees_sharded_gpu(&runner, seq, trees.data(), metas.data(), count, out.data()));
            for (const auto& v : out) assert(v.bonus_token_id == -77);
        }
        fail_at = 0;
        trees[0].top_p = 1.0f;
        fail_gumbel = true;
        assert(!vt_verify_trees_sharded_gpu(&runner, seq, trees.data(), metas.data(), count, out.data()));
        for (const auto& v : out) assert(v.bonus_token_id == -77);
        fail_gumbel = false;
        test_tiny_temperature(runner);
    }
}
} // namespace

int main() {
    using s16::SpecVerifyMode;
    using s16::kernels::use_unfiltered_gumbel;
    static_assert(!use_unfiltered_gumbel(0.95f, -1, SpecVerifyMode::kSharedGumbel));
    static_assert(use_unfiltered_gumbel(1.f, -1, SpecVerifyMode::kSharedGumbel));
    using s16::kernels::centered_gumbel_score;
    constexpr double inv_t = 0x1p22;
    assert(centered_gumbel_score(64.f, 64.f, inv_t, 0.1) <
           centered_gumbel_score(64.f, 64.f, inv_t, 0.2));
    test_verification(8);
    test_verification(32);
    std::puts("[PASS] Packed sharded verification, 9 rounds at C=8 and C=32, tiny-T parity, failure injection");
}
