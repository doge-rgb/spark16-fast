#include "s16_pack_loader.hpp"

#include <algorithm>
#include <array>
#include <atomic>
#include <cmath>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <string>
#include <unistd.h>
#include <vector>

namespace {

int g_suites_passed = 0;

#define S16_PACK_ASSERT(cond)                                                                   \
    do {                                                                                        \
        if (!(cond)) {                                                                          \
            std::fprintf(stderr, "[FAIL] %s:%d: %s\n", __FILE__, __LINE__, #cond);              \
            std::exit(1);                                                                       \
        }                                                                                       \
    } while (0)

#define S16_RUN_SUITE(fn)                                     \
    do {                                                      \
        fn();                                                 \
        ++g_suites_passed;                                    \
        std::printf("  [PASS] %-48s\n", #fn);                 \
    } while (0)

using namespace s16;
using namespace s16::pack;

std::string make_temp_test_dir(const char* tag) {
    char tmpl[256]{};
    std::snprintf(tmpl, sizeof(tmpl), "/tmp/s16_test_%s_XXXXXX", tag);
    char* res = ::mkdtemp(tmpl);
    S16_PACK_ASSERT(res != nullptr);
    return std::string(res);
}

void remove_dir_recursive(const std::string& dir) {
    if (dir.rfind("/tmp/s16_test_", 0) == 0) {
        const std::string cmd = "rm -rf '" + dir + "'";
        (void)std::system(cmd.c_str());
    }
}

/* ============================================================================
 * 1. FIPS 180-4 SHA-256 Vectors & spark-00 Root-Disk Free-Space Preflight Guard
 * ============================================================================ */

void test_sha256_and_root_disk_guard() {
    uint8_t dig[32]{};
    Sha256::hash_bytes("", 0u, dig);
    S16_PACK_ASSERT(Sha256::to_hex(dig) ==
                    "e3b0c44298fc1c149afbf4c8996fb92427ae41e4649b934ca495991b7852b855");

    Sha256::hash_bytes("abc", 3u, dig);
    S16_PACK_ASSERT(Sha256::to_hex(dig) ==
                    "ba7816bf8f01cfea414140de5dae2223b00361a396177a9cb410ff61f20015ad");

    const char msg56[] = "abcdbcdecdefdefgefghfghighijhijkijkljklmklmnlmnomnopnopq";
    Sha256::hash_bytes(msg56, std::strlen(msg56), dig);
    S16_PACK_ASSERT(Sha256::to_hex(dig) ==
                    "248d6a61d20638b8e5c026930c3e6039a33ce45964ff2167f6ecedd419db06c1");

    /* Disk preflight guard: passes on normal threshold, fails closed when free < required */
    uint64_t avail = 0ULL;
    std::string err;
    S16_PACK_ASSERT(check_root_disk_free_space_guard("/tmp", 1024ULL * 1024ULL, &avail, &err));
    S16_PACK_ASSERT(avail > 0ULL);

    /* Simulate exhausted root disk (< 1 EiB threshold) -> must fail closed! */
    err.clear();
    S16_PACK_ASSERT(!check_root_disk_free_space_guard("/tmp/nonexistent_shard.s16p", (1ULL << 60), nullptr, &err));
    S16_PACK_ASSERT(err.find("guard tripped") != std::string::npos);
}

/* ============================================================================
 * 2. PackVmmLoader Multi-Window O_DIRECT/F_NOCACHE Streaming, cudaMalloc Hook,
 *    Multi-Threaded SHA-256 Verification, & Single-Bit Corruption Detection
 * ============================================================================ */

struct MockCudaSlabCtx {
    std::atomic<uint32_t> alloc_calls{0u};
    std::atomic<uint32_t> copy_calls{0u};
    std::atomic<uint32_t> sync_calls{0u};
    std::atomic<uint32_t> free_calls{0u};
    size_t                bytes_copied = 0u;
};

void test_pack_vmm_loader_streaming_hooks_and_corruption() {
    const std::string tdir = make_temp_test_dir("vmm");
    const S16ModelConfig cfg = S16ModelConfig::mini_golden();

    SyntheticPackOptions sopts{};
    sopts.world_size     = 1u;
    sopts.ep_size        = 1u;
    sopts.moe_tp_size    = 1u;
    sopts.seed           = 77ULL;
    sopts.stack_w13      = true;
    sopts.swizzle_sfatom = true;
    sopts.hybrid_scales  = true;

    std::vector<std::string> paths;
    std::string err;
    S16_PACK_ASSERT(write_synthetic_s16p_shards(cfg, tdir, "mini", sopts, &paths, &err));
    S16_PACK_ASSERT(paths.size() == 1u);

    /* Load with 64 KiB windows (forcing multi-window double-buffered streaming) + 8 SHA-256 threads */
    MockCudaSlabCtx hook_ctx{};
    PackLoadOptions lopts{};
    lopts.window_bytes       = 65536u;
    lopts.sha256_threads     = 8u;
    lopts.verify_sha256      = true;
    lopts.use_direct_io      = true;
    lopts.host_readable_slab = false; /* Exercise device-only cudaMalloc streaming SHA-256 path! */
    lopts.allocator.user_ctx = &hook_ctx;
    lopts.allocator.alloc_fn = [](size_t bytes, size_t align, void* u) -> void* {
        static_cast<MockCudaSlabCtx*>(u)->alloc_calls.fetch_add(1u);
        void* p = nullptr;
        return (::posix_memalign(&p, align, bytes) == 0) ? p : nullptr;
    };
    lopts.allocator.copy_fn = [](void* dst, const void* src, size_t bytes, void* u) -> bool {
        auto* c = static_cast<MockCudaSlabCtx*>(u);
        c->copy_calls.fetch_add(1u);
        c->bytes_copied += bytes;
        std::memcpy(dst, src, bytes);
        return true;
    };
    lopts.allocator.sync_fn = [](void* u) -> bool {
        static_cast<MockCudaSlabCtx*>(u)->sync_calls.fetch_add(1u);
        return true;
    };
    lopts.allocator.free_fn = [](void* ptr, size_t, void* u) {
        static_cast<MockCudaSlabCtx*>(u)->free_calls.fetch_add(1u);
        std::free(ptr);
    };

    {
        PackVmmLoader loader;
        S16_PACK_ASSERT(loader.load_file(paths[0].c_str(), lopts, &err) == S16_OK);
        S16_PACK_ASSERT(loader.windows_streamed() > 4ULL); /* Multiple 64 KiB windows streamed! */
        S16_PACK_ASSERT(hook_ctx.alloc_calls.load() == 1u);
        S16_PACK_ASSERT(hook_ctx.copy_calls.load() == loader.windows_streamed());
        S16_PACK_ASSERT(hook_ctx.sync_calls.load() == 1u);
        S16_PACK_ASSERT(hook_ctx.bytes_copied == loader.slab_bytes());
    }
    S16_PACK_ASSERT(hook_ctx.free_calls.load() == 1u);

    /* Also test host_readable_slab = true parallel 8-thread slab SHA-256 verification */
    PackLoadOptions host_opts{};
    host_opts.window_bytes       = 131072u;
    host_opts.sha256_threads     = 8u;
    host_opts.host_readable_slab = true;
    PackVmmLoader clean_loader;
    S16_PACK_ASSERT(clean_loader.load_file(paths[0].c_str(), host_opts, &err) == S16_OK);

    /* Flip a single bit in the last tensor's payload on disk -> MUST fail with S16_ERR_PACK_CORRUPT! */
    const auto& last_e = clean_loader.entry(clean_loader.num_tensors() - 1u);
    {
        FILE* fp = std::fopen(paths[0].c_str(), "r+b");
        S16_PACK_ASSERT(fp != nullptr);
        std::fseek(fp, static_cast<long>(last_e.offset), SEEK_SET);
        uint8_t b = 0u;
        S16_PACK_ASSERT(std::fread(&b, 1u, 1u, fp) == 1u);
        b ^= 0x01u;
        std::fseek(fp, static_cast<long>(last_e.offset), SEEK_SET);
        S16_PACK_ASSERT(std::fwrite(&b, 1u, 1u, fp) == 1u);
        std::fclose(fp);
    }

    PackVmmLoader corrupt_loader;
    err.clear();
    S16_PACK_ASSERT(corrupt_loader.load_file(paths[0].c_str(), host_opts, &err) == S16_ERR_PACK_CORRUPT);
    S16_PACK_ASSERT(err.find("SHA-256") != std::string::npos);

    PackVmmLoader corrupt_dev_loader;
    err.clear();
    S16_PACK_ASSERT(corrupt_dev_loader.load_file(paths[0].c_str(), lopts, &err) == S16_ERR_PACK_CORRUPT);

    remove_dir_recursive(tdir);
}

/* ============================================================================
 * 3. 0-ULP Equivalence Across Raw UE8M0 vs Stacked-W13 + SfAtom32x4 + Hybrid
 *    + InlineW2ScaleDesc, AND 1-Rank vs 16-Rank (EP=16 & EP=8xTP=2) Shards!
 * ============================================================================ */

void test_device_pack_layout_validation() {
    const auto cfg = S16ModelConfig::micro_16rank();
    SyntheticPackOptions options{};
    options.world_size = 16;
    options.ep_size = 8;
    options.moe_tp_size = 2;
    options.stack_w13 = true;
    options.swizzle_sfatom = true;
    PackVmmLoader loader;
    S16_PACK_ASSERT(build_synthetic_rank_pack_in_memory(cfg, 0u, options, loader));
    bool replicated = false;
    S16_PACK_ASSERT(loader.validate_dspark_layout(cfg, 0u, 16u, true, replicated) && !replicated);
    S16_PACK_ASSERT(!loader.validate_dspark_layout(cfg, 1u, 16u, true, replicated));
    S16_PACK_ASSERT(!loader.validate_dspark_layout(cfg, 0u, 1u, true, replicated));
    auto wrong = cfg;
    ++wrong.num_hidden_layers;
    S16_PACK_ASSERT(!loader.validate_dspark_layout(wrong, 0u, 16u, true, replicated));
    bool direct = false;
    S16_PACK_ASSERT(loader.validate_gpu_experts(cfg, 1, direct));

    // Adopt a modified directory while borrowing the valid payload. This
    // exercises binding independently of file hashing and directory order.
    auto modified = [&](const std::string& name, auto mutate) {
        auto entries = loader.entries();
        const auto it = std::find_if(entries.begin(), entries.end(),
            [&](const auto& e) { return name == e.name; });
        S16_PACK_ASSERT(it != entries.end());
        mutate(*it);
        SlabAllocatorHooks hooks{};
        hooks.free_fn = [](void*, size_t, void*) {};
        PackVmmLoader bad;
        bad.adopt_loaded_slab(loader.header(), std::move(entries),
                              const_cast<void*>(loader.slab_base()), loader.slab_bytes(), hooks);
        return bad;
    };
    const auto w1 = dspark_tensor_name(S16_DSPARK_PAT_MARKOV_W1_WEIGHT, -1, true);
    S16_PACK_ASSERT(!modified(w1, [](auto& e) { e.flags = S16_TENSOR_FLAG_REPLICATED; })
        .validate_dspark_layout(cfg, 0u, 16u, true, replicated));
    S16_PACK_ASSERT(!modified(w1, [](auto& e) { e.shape[0] *= 2; e.shape[1] /= 2; })
        .validate_dspark_layout(cfg, 0u, 16u, true, replicated));
    auto header = loader.header();
    const auto digest = include_companion_digest(12, header);
    ++header.layout_digest;
    S16_PACK_ASSERT(include_companion_digest(12, header) != digest);
    --header.layout_digest;
    ++header.checkpoint_sha256[0];
    S16_PACK_ASSERT(include_companion_digest(12, header) != digest);

    // All corruptions are in expert one. Expert zero remains byte-for-byte valid.
    const auto w13 = k31_stacked_w13_name(1, 1, false);
    const auto s13 = k31_stacked_w13_name(1, 1, true);
    const auto w2 = k31_tensor_name(S16_PAT_MOE_EXPERT_W2_PACKED, 1, 1);
    const auto s2 = k31_tensor_name(S16_PAT_MOE_EXPERT_W2_SCALE, 1, 1);
    S16_PACK_ASSERT(!modified(w13, [](auto& e) { e.dtype = S16_DTYPE_BF16; })
        .validate_gpu_experts(cfg, 1, direct));
    S16_PACK_ASSERT(!modified(s13, [](auto& e) { e.flags &= ~S16_TENSOR_FLAG_SFATOM_32X4; })
        .validate_gpu_experts(cfg, 1, direct));
    S16_PACK_ASSERT(!modified(w2, [](auto& e) { --e.nbytes; }).validate_gpu_experts(cfg, 1, direct));
    S16_PACK_ASSERT(!modified(w2, [](auto& e) { ++e.global_shape[1]; }).validate_gpu_experts(cfg, 1, direct));
    S16_PACK_ASSERT(!modified(s2, [](auto& e) { ++e.shape[1]; }).validate_gpu_experts(cfg, 1, direct));
    S16_PACK_ASSERT(!modified(s2, [](auto& e) { e.dtype = S16_DTYPE_UE8M0; })
        .validate_gpu_experts(cfg, 1, direct));
    options.stack_w13 = options.swizzle_sfatom = false;
    S16_PACK_ASSERT(build_synthetic_rank_pack_in_memory(cfg, 0u, options, loader));
    S16_PACK_ASSERT(loader.validate_gpu_experts(cfg, 1, direct) && !direct);
    S16_PACK_ASSERT(!modified(k31_tensor_name(S16_PAT_MOE_EXPERT_W3_SCALE, 1, 1),
        [](auto& e) { ++e.nbytes; }).validate_gpu_experts(cfg, 1, direct));
}

void test_scale_codecs_and_16rank_shard_reconstruction() {
    const S16ModelConfig cfg = S16ModelConfig::micro_16rank();

    /* 3A. Prove 0-ULP identical model logits across ALL pack format combinations! */
    SyntheticPackOptions opt_plain{};
    opt_plain.world_size     = 1u;
    opt_plain.ep_size        = 1u;
    opt_plain.moe_tp_size    = 1u;
    opt_plain.seed           = 123ULL;
    opt_plain.stack_w13      = false;
    opt_plain.swizzle_sfatom = false;
    opt_plain.hybrid_scales  = false;
    opt_plain.inline_w2_desc = false;

    SyntheticPackOptions opt_swz_hyb = opt_plain;
    opt_swz_hyb.stack_w13      = true;
    opt_swz_hyb.swizzle_sfatom = true;
    opt_swz_hyb.hybrid_scales  = true;

    SyntheticPackOptions opt_inline_w2 = opt_plain;
    opt_inline_w2.stack_w13      = true;
    opt_inline_w2.inline_w2_desc = true; /* micro_16rank I_moe=64 -> 2 scale blocks <= 22! */

    PackVmmLoader ldr_plain, ldr_swz_hyb, ldr_inline;
    S16_PACK_ASSERT(build_synthetic_rank_pack_in_memory(cfg, 0u, opt_plain, ldr_plain));
    S16_PACK_ASSERT(build_synthetic_rank_pack_in_memory(cfg, 0u, opt_swz_hyb, ldr_swz_hyb));
    S16_PACK_ASSERT(build_synthetic_rank_pack_in_memory(cfg, 0u, opt_inline_w2, ldr_inline));

    /* Verify InlineW2ScaleDesc flag was actually activated on w2.weight_scale! */
    const auto* w2_s_ent = ldr_inline.find_entry(k31_tensor_name(S16_PAT_MOE_EXPERT_W2_SCALE, 1, 0));
    S16_PACK_ASSERT(w2_s_ent != nullptr);
    S16_PACK_ASSERT((w2_s_ent->flags & S16_TENSOR_FLAG_INLINE_W2_DESC) != 0u);

    cpu_ref::CpuRefModelRunner run_plain, run_swz_hyb, run_inline;
    S16_PACK_ASSERT(run_plain.init(cfg, &ldr_plain));
    S16_PACK_ASSERT(run_swz_hyb.init(cfg, &ldr_swz_hyb));
    S16_PACK_ASSERT(run_inline.init(cfg, &ldr_inline));

    const int32_t toks[10] = {5, 19, 33, 47, 61, 75, 89, 103, 117, 131};
    std::vector<float> log_plain, log_swz_hyb, log_inline;
    S16_PACK_ASSERT(run_plain.forward_tokens(toks, 10u, true, log_plain));
    S16_PACK_ASSERT(run_swz_hyb.forward_tokens(toks, 10u, true, log_swz_hyb));
    S16_PACK_ASSERT(run_inline.forward_tokens(toks, 10u, true, log_inline));

    S16_PACK_ASSERT(log_plain == log_swz_hyb); /* 0-ULP bit-for-bit identical! */
    S16_PACK_ASSERT(log_plain == log_inline);  /* 0-ULP bit-for-bit identical! */

    /* 3B. Generate all 16 rank shards for BOTH EP=16 (moe_tp=1) AND EP=8 (moe_tp=2),
     *     verify cross-rank digest equality, and verify 0-ULP stitching back to 1-rank master! */
    for (uint32_t ep_mode : {16u, 8u}) {
        const uint32_t mtp = 16u / ep_mode;
        SyntheticPackOptions opt16{};
        opt16.world_size     = 16u;
        opt16.ep_size        = ep_mode;
        opt16.moe_tp_size    = mtp;
        opt16.seed           = 123ULL;
        opt16.stack_w13      = true;
        opt16.swizzle_sfatom = true;
        opt16.hybrid_scales  = true;

        std::vector<PackVmmLoader> shards(16u);
        for (uint32_t r = 0u; r < 16u; ++r) {
            S16_PACK_ASSERT(build_synthetic_rank_pack_in_memory(cfg, r, opt16, shards[r]));
            if (r > 0u) {
                S16_PACK_ASSERT(shards[r].header().layout_digest == shards[0].header().layout_digest);
                S16_PACK_ASSERT(std::memcmp(
                                    shards[r].header().checkpoint_sha256,
                                    shards[0].header().checkpoint_sha256,
                                    32u) == 0);
                S16_PACK_ASSERT(compute_pack_startup_digest(shards[r].header()) ==
                                compute_pack_startup_digest(shards[0].header()));
            }
        }

        /* Reconstruct TP-row-sharded lm_head [V, H] from 16 shards -> must match 1-rank master bit-for-bit! */
        const uint32_t V_loc = cfg.vocab_size / 16u;
        const bf16_t* master_lm = ldr_plain.tensor_bf16(k31_tensor_name(S16_PAT_LM_HEAD));
        for (uint32_t r = 0u; r < 16u; ++r) {
            const bf16_t* shard_lm = shards[r].tensor_bf16(k31_tensor_name(S16_PAT_LM_HEAD));
            S16_PACK_ASSERT(shard_lm != nullptr);
            S16_PACK_ASSERT(std::memcmp(
                                shard_lm,
                                master_lm + static_cast<size_t>(r) * V_loc * cfg.hidden_size,
                                static_cast<size_t>(V_loc) * cfg.hidden_size * sizeof(bf16_t)) == 0);
        }

        /* Reconstruct TP-col-sharded L0 o_proj [H, P] from 16 shards -> must match 1-rank master bit-for-bit! */
        const uint32_t P     = cfg.kda_proj_dim();
        const uint32_t P_loc = P / 16u;
        const bf16_t* master_o = ldr_plain.tensor_bf16(k31_tensor_name(S16_PAT_ATTN_O_PROJ, 0));
        for (uint32_t r = 0u; r < 16u; ++r) {
            const bf16_t* shard_o = shards[r].tensor_bf16(k31_tensor_name(S16_PAT_ATTN_O_PROJ, 0));
            S16_PACK_ASSERT(shard_o != nullptr);
            for (uint32_t row = 0u; row < cfg.hidden_size; ++row) {
                S16_PACK_ASSERT(std::memcmp(
                                    shard_o + static_cast<size_t>(row) * P_loc,
                                    master_o + static_cast<size_t>(row) * P + static_cast<size_t>(r) * P_loc,
                                    P_loc * sizeof(bf16_t)) == 0);
            }
        }

        /* Reconstruct Routed Expert 5 on Layer 1 from its owning EP group (1 rank for EP=16, 2 ranks for EP=8xTP=2) */
        const uint32_t e_per_ep = cfg.num_experts / ep_mode;
        const uint32_t ep_grp   = 5u / e_per_ep;
        const auto* master_w2   = ldr_plain.tensor_mxfp4(k31_tensor_name(S16_PAT_MOE_EXPERT_W2_PACKED, 1, 5));
        const uint32_t w2_pk_cols = cfg.moe_intermediate_size / 2u;
        const uint32_t w2_pk_loc  = w2_pk_cols / mtp;
        for (uint32_t tp_r = 0u; tp_r < mtp; ++tp_r) {
            const uint32_t rank = ep_grp * mtp + tp_r;
            const auto* shard_w2 = shards[rank].tensor_mxfp4(k31_tensor_name(S16_PAT_MOE_EXPERT_W2_PACKED, 1, 5));
            S16_PACK_ASSERT(shard_w2 != nullptr);
            for (uint32_t row = 0u; row < cfg.routed_expert_hidden_size; ++row) {
                S16_PACK_ASSERT(std::memcmp(
                                    shard_w2 + static_cast<size_t>(row) * w2_pk_loc,
                                    master_w2 + static_cast<size_t>(row) * w2_pk_cols + static_cast<size_t>(tp_r) * w2_pk_loc,
                                    w2_pk_loc) == 0);
            }
        }
    }
}

/* ============================================================================
 * 4. End-to-End Offline Python SafeTensors Packers (`pack_kimi_k31.py` &
 *    `pack_dspark.py`) -> C++ `PackVmmLoader` & `CpuRefModelRunner` Verification!
 * ============================================================================ */

void test_python_safetensors_packer_interop() {
    const std::string tdir      = make_temp_test_dir("py_pack");
    const std::string st_k31    = tdir + "/st_k31";
    const std::string st_dsp    = tdir + "/st_dspark";
    const std::string out_1r    = tdir + "/out_1r";
    const std::string out_16r   = tdir + "/out_16r_ep8_tp2";
    const std::string out_dsp16 = tdir + "/out_dsp16";

    /* 1. Generate synthetic SafeTensors fixture & pack 1-rank .s16p via pack_kimi_k31.py */
    const std::string cmd_1r =
        "python3 pack/pack_kimi_k31.py --checkpoint-dir '" + st_k31 +
        "' --output-dir '" + out_1r +
        "' --generate-synthetic-safetensors micro_16rank --world-size 1 --ep-size 1 --moe-tp-size 1"
        " --min-free-gib 0.01 --verify >/dev/null";
    S16_PACK_ASSERT(std::system(cmd_1r.c_str()) == 0);

    /* 2. Pack the SAME SafeTensors fixture into 16-rank EP=8 x MoE-TP=2 shards! */
    const std::string cmd_16r =
        "python3 pack/pack_kimi_k31.py --checkpoint-dir '" + st_k31 +
        "' --output-dir '" + out_16r +
        "' --world-size 16 --ep-size 8 --moe-tp-size 2 --inline-w2-desc --min-free-gib 0.01 --verify >/dev/null";
    S16_PACK_ASSERT(std::system(cmd_16r.c_str()) == 0);

    /* 3. Generate & pack DSpark SafeTensors fixture into 1-rank & 16-rank .s16p shards */
    const std::string cmd_dsp1 =
        "python3 pack/pack_dspark.py --checkpoint-dir '" + st_dsp +
        "' --output-dir '" + out_1r +
        "' --generate-synthetic-safetensors micro_16rank --world-size 1 --min-free-gib 0.01 --verify >/dev/null";
    S16_PACK_ASSERT(std::system(cmd_dsp1.c_str()) == 0);

    const std::string cmd_dsp16 =
        "python3 pack/pack_dspark.py --checkpoint-dir '" + st_dsp +
        "' --output-dir '" + out_dsp16 +
        "' --world-size 16 --min-free-gib 0.01 --verify >/dev/null";
    S16_PACK_ASSERT(std::system(cmd_dsp16.c_str()) == 0);

    /* 4. Load Python-generated 1-rank K3.1 + DSpark .s16p files into C++ PackVmmLoader & run full forward! */
    const S16ModelConfig cfg = S16ModelConfig::micro_16rank();
    PackVmmLoader py_main, py_dspark;
    std::string err;
    S16_PACK_ASSERT(py_main.load_file((out_1r + "/kimi_k31_rank00.s16p").c_str(), {}, &err) == S16_OK);
    S16_PACK_ASSERT(py_dspark.load_file((out_1r + "/dspark_rank00.s16p").c_str(), {}, &err) == S16_OK);
    bool replicated = false;
    S16_PACK_ASSERT(py_dspark.validate_dspark_layout(cfg, 0u, 1u, true, replicated) && replicated);

    cpu_ref::CpuRefModelRunner runner;
    S16_PACK_ASSERT(runner.init(cfg, &py_main, &py_dspark, &py_main, &err));

    const int32_t prompt[8] = {3, 14, 15, 92, 65, 35, 89, 79};
    std::vector<float> logits;
    S16_PACK_ASSERT(runner.forward_tokens(prompt, 8u, true, logits, nullptr, 0u, &err));
    S16_PACK_ASSERT(logits.size() == 8u * cfg.vocab_size);
    for (float v : logits) S16_PACK_ASSERT(std::isfinite(v));

    cpu_ref::DSparkDraftOutput draft{};
    S16_PACK_ASSERT(runner.draft_with_dspark(42, 4u, draft));
    S16_PACK_ASSERT(draft.draft_tokens.size() == 4u);

    /* 5. Load all 16 Python-generated EP=8 x MoE-TP=2 .s16p shards in C++ PackVmmLoader */
    const std::string part16 = tdir + "/part16";
    const std::string split = "python3 -B tests/make_part16_fixture.py '" + st_k31 + "' '" + part16 + "'";
    S16_PACK_ASSERT(std::system(split.c_str()) == 0);
    SafetensorsLoadOptions opts{};
    opts.worker_threads = 2u;
    opts.drop_page_cache = false;
    {
        auto device_opts = opts;
        device_opts.pack_opts.host_readable_slab = false;
        PackVmmLoader device_draft;
        S16_PACK_ASSERT(load_dspark_safetensors_into_pack_loader(
            st_dsp.c_str(), cfg, 7u, 16u, device_draft, device_opts, &err) == S16_OK);
        S16_PACK_ASSERT(device_draft.validate_dspark_layout(cfg, 7u, 16u, true, replicated) && replicated);
    }
    uint64_t ref_digest = 0ULL;
    for (uint32_t r = 0u; r < 16u; ++r) {
        char pbuf[512]{};
        std::snprintf(pbuf, sizeof(pbuf), "%s/kimi_k31_rank%02u.s16p", out_16r.c_str(), r);
        PackVmmLoader shard;
        S16_PACK_ASSERT(shard.load_file(pbuf, {}, &err) == S16_OK);
        S16_PACK_ASSERT(shard.header().world_size == 16u);
        S16_PACK_ASSERT(shard.header().ep_size == 8u);
        S16_PACK_ASSERT(shard.header().moe_tp_size == 2u);
        S16_PACK_ASSERT(shard.header().rank == r);
        std::snprintf(pbuf, sizeof(pbuf), "%s/dspark_rank%02u.s16p", out_dsp16.c_str(), r);
        PackVmmLoader companion;
        S16_PACK_ASSERT(companion.load_file(pbuf, {}, &err) == S16_OK);
        S16_PACK_ASSERT(companion.validate_dspark_layout(cfg, r, 16u, true, replicated) && !replicated);
        if (r == 0u) ref_digest = shard.header().layout_digest;
        else         S16_PACK_ASSERT(shard.header().layout_digest == ref_digest);

        // Compare pre-sharded SafeTensors streaming with independent Python
        // slicing of the unsharded checkpoint, including the padded A_log.
        uint32_t ep = 16u, tp = 1u;
        S16_PACK_ASSERT(probe_safetensors_pack_topology(part16.c_str(), cfg, r, 16u, ep, tp, &err));
        S16_PACK_ASSERT(ep == 8u && tp == 2u);
        PackVmmLoader live;
        S16_PACK_ASSERT(load_safetensors_into_pack_loader(
            part16.c_str(), nullptr, cfg, r, 16u, ep, tp, live, opts, &err) == S16_OK);
        bool zero_copy = false;
        S16_PACK_ASSERT(live.validate_gpu_experts(cfg, 1, zero_copy) && zero_copy);
        auto compare = [&](const std::string& name, bool scale = false) {
            const auto* a = live.find_entry(name);
            const auto* b = shard.find_entry(name);
            S16_PACK_ASSERT(a && b);
            if (scale) {
                std::vector<ue8m0_t> lhs, rhs;
                S16_PACK_ASSERT(live.decode_scales_row_major(*a, a->shape[0], a->shape[1], lhs));
                S16_PACK_ASSERT(shard.decode_scales_row_major(*b, a->shape[0], a->shape[1], rhs));
                S16_PACK_ASSERT(lhs.size() == rhs.size() && !lhs.empty());
                S16_PACK_ASSERT(std::memcmp(lhs.data(), rhs.data(), lhs.size()) == 0);
            } else {
                S16_PACK_ASSERT(a->dtype == b->dtype && a->nbytes == b->nbytes);
                S16_PACK_ASSERT(std::memcmp(live.tensor_ptr(*a), shard.tensor_ptr(*b), a->nbytes) == 0);
            }
        };
        compare(k31_tensor_name(S16_PAT_LM_HEAD));
        compare(k31_tensor_name(S16_PAT_KDA_A_LOG, 0));
        // The streamed forget projection is replicated. Compare every rank
        // with the full one-rank Python tensor, not its historical TP slice.
        const auto fa_name = k31_tensor_name(S16_PAT_KDA_F_A_PROJ, 0);
        const auto* fa = live.find_entry(fa_name);
        S16_PACK_ASSERT(fa && (fa->flags & S16_TENSOR_FLAG_REPLICATED));
        S16_PACK_ASSERT(fa->shape[0] == cfg.kda_forget_rank && fa->shape[1] == cfg.hidden_size);
        S16_PACK_ASSERT(fa->nbytes == cfg.kda_forget_rank * cfg.hidden_size * sizeof(bf16_t));
        S16_PACK_ASSERT(live.tensor_bf16(fa_name) && py_main.tensor_bf16(fa_name));
        S16_PACK_ASSERT(std::memcmp(live.tensor_bf16(fa_name), py_main.tensor_bf16(fa_name), fa->nbytes) == 0);
        compare(k31_tensor_name(S16_PAT_DENSE_MLP_DOWN_PROJ, 0));
        compare(k31_tensor_name(S16_PAT_MOE_GATE_WEIGHT, 1));
        compare(k31_tensor_name(S16_PAT_MOE_ROUTED_DOWN_PROJ, 1));
        compare(k31_tensor_name(S16_PAT_MOE_ROUTED_UP_PROJ, 1));
        compare(k31_tensor_name(S16_PAT_MOE_SHARED_DOWN_PROJ, 1));
        for (int32_t e = (r / tp) * 2u; e < static_cast<int32_t>((r / tp + 1u) * 2u); ++e) {
            compare(k31_stacked_w13_name(1, e, false));
            compare(k31_stacked_w13_name(1, e, true), true);
            compare(k31_tensor_name(S16_PAT_MOE_EXPERT_W2_PACKED, 1, e));
            compare(k31_tensor_name(S16_PAT_MOE_EXPERT_W2_SCALE, 1, e), true);
        }
    }
    PackVmmLoader bad;
    S16_PACK_ASSERT(load_safetensors_into_pack_loader(
        (part16 + "/malformed").c_str(), nullptr, cfg, 0u, 16u, 8u, 2u, bad, opts, &err) == S16_ERR_PACK_CORRUPT);
    S16_PACK_ASSERT(err.find("Incompatible MXFP4 expert shape") != std::string::npos);

    remove_dir_recursive(tdir);
}

} // namespace

int main() {
    std::printf("=== spark16-fast Phase 2B Track 1: .s16p Pack & VMM Loader Test Suite ===\n");
    S16_RUN_SUITE(test_sha256_and_root_disk_guard);
    S16_RUN_SUITE(test_pack_vmm_loader_streaming_hooks_and_corruption);
    S16_RUN_SUITE(test_device_pack_layout_validation);
    S16_RUN_SUITE(test_scale_codecs_and_16rank_shard_reconstruction);
    S16_RUN_SUITE(test_python_safetensors_packer_interop);
    std::printf("=== ALL %d PACK TEST SUITES PASSED 100%% ===\n", g_suites_passed);
    return 0;
}
