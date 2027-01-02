#include <dlfcn.h>
#include <sys/stat.h>
#include <unistd.h>

#include <algorithm>
#include <cmath>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <map>
#include <string>
#include <thread>
#include <vector>

#include "s16_cpu_ref.hpp"
#include "s16_decode_scheduler.hpp"
#include "s16_fast.h"
#include "s16_gpu_engine.cuh"
#include "s16_gpu_startup.hpp"
#include "s16_runtime_modes.hpp"
#include "s16_graph_cache.hpp"
#include "s16_pack_loader.hpp"
#include "s16_rdma.hpp"
#include "s16_spec_planner.hpp"

namespace {

int g_tests_run = 0;

#define S16_CHECK(cond)                                                                      \
    do {                                                                                     \
        if (!(cond)) {                                                                       \
            std::fprintf(stderr, "[FAIL] %s:%d: assertion failed: %s\n", __FILE__, __LINE__, \
                         #cond);                                                             \
            std::exit(1);                                                                    \
        }                                                                                    \
    } while (0)

#define S16_RUN_TEST(fn)                                  \
    do {                                                  \
        ++g_tests_run;                                    \
        fn();                                             \
        std::printf("  [PASS] %-50s\n", #fn);             \
    } while (0)

struct ScopedSetting {
    const char* name;
    bool present;
    std::string old;

    ScopedSetting(const char* key, const char* value) : name(key), present(std::getenv(key) != nullptr) {
        if (present) old = std::getenv(key);
        set(value);
    }
    void set(const char* value) const {
        S16_CHECK((value ? ::setenv(name, value, 1) : ::unsetenv(name)) == 0);
    }
    ~ScopedSetting() { set(present ? old.c_str() : nullptr); }
};

/* ============================================================================
 * 1. 1-Rank Golden CPU Oracle vs 16-Rank K_2 □ K_8 Parity (EP=16, SP=16+EP=16, EP=8xTP=2)
 * ============================================================================ */

// Exercise production pool geometry without allocating model or KV tensors.
void test_kv_admission_headroom() {
    static_assert(S16_ERR_KV_FULL == 12 && S16_ERR_SLOT_FULL == 9);
    S16_CHECK(std::strcmp(s16_status_str(S16_ERR_KV_FULL), "S16_ERR_KV_FULL") == 0);
    s16_engine_t eng{};
    eng.model_cfg = S16ModelConfig::micro_16rank();
    eng.init_cfg.world_size = 1u;
    eng.init_cfg.max_model_len = 65536u;
    eng.slots.resize(32u);
    s16::gpu_engine::init_kv_kda_metadata_only_for_gpu(
        eng.kv_kda, eng.model_cfg, eng.topo, 0u, 1u, 32u, 16400u * 64u);
    S16_CHECK(eng.kv_kda.kv_vmm.max_pages() == 16400u);
    const std::vector<int32_t> prompt(32768u, 42);
    s16_submit_opts_t opts{};
    opts.req_flags = S16_REQ_FLAG_SPEC_TREE | S16_REQ_FLAG_NO_PREFIX_CACHE;
    opts.max_new_tokens = 512u;
    for (uint32_t i = 0; i < 32u; ++i) {
        opts.request_id = i + 1u;
        S16_CHECK(s16_engine_submit(&eng, prompt.data(), 8192u, &opts) == S16_OK);
        S16_CHECK(eng.slots[i].reserved_kv_pages == 136u);
    }
    opts.request_id = 33u;
    S16_CHECK(s16_engine_submit(&eng, prompt.data(), 8192u, &opts) == S16_ERR_SLOT_FULL);
    for (uint32_t i = 0; i < 32u; ++i)
        S16_CHECK(s16_engine_cancel(&eng, i + 1u) == S16_OK);
    S16_CHECK(s16_engine_submit(&eng, prompt.data(), 32768u, &opts) == S16_OK);
    S16_CHECK(eng.slots[0].reserved_kv_pages == 520u);
    S16_CHECK(s16_engine_cancel(&eng, opts.request_id) == S16_OK);
    for (const auto& slot : eng.slots) S16_CHECK(!slot.reserved_kv_pages);

    // A distributed reset with a missing transport must never free the
    // reservation or report successful cancellation to the HTTP driver.
    S16_CHECK(s16_engine_submit(&eng, prompt.data(), 32u, &opts) == S16_OK);
    eng.init_cfg.world_size = 16u;
    S16_CHECK(s16_engine_cancel(&eng, opts.request_id) == S16_ERR_RDMA_FAULT);
    S16_CHECK(eng.slots[0].reserved_kv_pages && eng.fatal_status == S16_ERR_RDMA_FAULT);
    S16_CHECK(s16_engine_submit(&eng, prompt.data(), 32u, &opts) == S16_ERR_RDMA_FAULT);
}

void test_fatal_step_health() {
    s16::engine::UmaTripGuard guard;
    constexpr uint64_t gib = 1ULL << 30;
    S16_CHECK(!guard.observe(1, 9 * gib, 10 * gib));
    S16_CHECK(!guard.observe(2, 8 * gib, 10 * gib));
    S16_CHECK(!guard.observe(2, 8 * gib, 10 * gib) && guard.lows == 1u);
    S16_CHECK(!guard.observe(3, 0, 10 * gib) && guard.lows == 0u);
    S16_CHECK(!guard.observe(4, 7 * gib, 10 * gib));
    S16_CHECK(!guard.observe(5, 8 * gib, 10 * gib));
    S16_CHECK(guard.observe(6, 7 * gib, 10 * gib));
    s16_engine_s engine{};
    uint64_t sample = 1u;
    uint32_t n = 123u;
    S16_CHECK(s16_engine_step(&engine, nullptr, 1u, &n) == S16_ERR_INVALID_ARG);
    S16_CHECK(s16_engine_health(&engine, &sample) == S16_OK && sample == 0u);
    engine.thermal_status = S16_ERR_THERMAL_TRIP;
    S16_CHECK(s16_engine_step(&engine, nullptr, 0u, &n) == S16_ERR_THERMAL_TRIP);
    engine.thermal_status = S16_OK;
    engine.sensor_monotonic_ms = 1234u;
    S16_CHECK(s16_engine_health(&engine, &sample) == S16_ERR_THERMAL_TRIP && sample == 1234u);
    S16_CHECK(s16_engine_idle_tick(&engine, 500u) == S16_ERR_THERMAL_TRIP);
    S16_CHECK(s16_engine_step(&engine, nullptr, 0u, &n) == S16_ERR_THERMAL_TRIP && n == 0u);
}

void test_long_prefill_checkpoint_reservations() {
    using namespace s16;
    const auto cfg = S16ModelConfig::kimi_k31_pro();
    engine::EngineVocabTable vocab;
    engine::RequestSlotState slot;
    slot.tokens.assign(1024u * 1024u, 42);
    constexpr uint32_t chunk = 4800u;
    for (const uint32_t stride : {8192u, 16384u}) {
        // At 512K and 1M the 63 preceding grid points leave one suffix
        // reservation. Parking the exact tip will recycle that reservation.
        slot.prompt_len = 64u * stride;
        slot.prefill_cursor = slot.prompt_len - chunk;
        auto slice = engine::plan_prefill_slice(slot, chunk, cfg, vocab);
        S16_CHECK(slice.snap_rows[0] == chunk - 16u);
        S16_CHECK(!slice.snap_rows[1] && !slice.snap_rows[2]);

        // A warm resume can start on a partial page. The next absolute
        // grid point takes priority over a second editable suffix.
        slot.prefill_cursor = 63u * stride - 705u;
        slot.prompt_len = slot.prefill_cursor + chunk;
        slice = engine::plan_prefill_slice(slot, chunk, cfg, vocab);
        S16_CHECK(slice.snap_rows[0] == 705u);
        S16_CHECK(slice.snap_rows[1] > 705u && !slice.snap_rows[2]);
    }
}

void test_1rank_vs_16rank_oracle_parity() {
    /* A. micro_16rank(): 16-token SP=16 + EP=16 prefill (exercises all 8 OwnerCache slots, KDA,
     *    back-to-back MLA+DSA, L0 Dense SiTU, Latent MXFP4 MoE ep16_dispatch/combine, AttnRes) */
    const S16ModelConfig micro = S16ModelConfig::micro_16rank();
    int32_t prompt16[16];
    for (int i = 0; i < 16; ++i) prompt16[i] = 10 + i * 3;

    const auto rep_micro_sp16 =
        s16::cpu_ref::run_1rank_vs_16rank_parity_check(micro, prompt16, 16u, 42ULL);
    std::printf("    micro_16rank SP=16+EP=16 (16 tok): max_diff=%.6f mean_diff=%.6f top1_match=%d rdma=%zu B\n",
                rep_micro_sp16.max_abs_logit_diff, rep_micro_sp16.mean_abs_logit_diff,
                rep_micro_sp16.top1_token_exact_match ? 1 : 0, rep_micro_sp16.total_rdma_bytes);
    S16_CHECK(rep_micro_sp16.passed);
    S16_CHECK(rep_micro_sp16.top1_token_exact_match);
    S16_CHECK(rep_micro_sp16.total_rdma_bytes > 0u);

    /* B. mini_golden(): 7-token non-multiple-of-16 forward + 16-token SP=16+EP=16 forward */
    const S16ModelConfig mini = S16ModelConfig::mini_golden();
    const int32_t prompt7[7] = {12, 45, 78, 103, 211, 309, 412};
    const auto rep_mini =
        s16::cpu_ref::run_1rank_vs_16rank_parity_check(mini, prompt7, 7u, 99ULL);
    std::printf("    mini_golden TP=16+EP=16 (7 tok) : max_diff=%.6f mean_diff=%.6f top1_match=%d rdma=%zu B\n",
                rep_mini.max_abs_logit_diff, rep_mini.mean_abs_logit_diff,
                rep_mini.top1_token_exact_match ? 1 : 0, rep_mini.total_rdma_bytes);
    S16_CHECK(rep_mini.passed);
    S16_CHECK(rep_mini.top1_token_exact_match);

    /* C. Verify 16-Rank EP=8 x MoE-TP=2 (intra-switch pos^1 PAIR_LOCAL) matches 1-Rank & EP=16! */
    std::vector<s16::engine::StepForwardResult> reference;
    auto run_c_api_greedy = [&](uint32_t world_sz, uint32_t ep_sz, uint32_t moe_tp_sz) -> std::vector<int32_t> {
        s16_init_cfg_t cfg{};
        cfg.abi_version    = S16_ABI_VERSION;
        cfg.struct_size    = sizeof(cfg);
        cfg.rank           = 0u;
        cfg.world_size     = world_sz;
        cfg.ep_size        = ep_sz;
        cfg.moe_tp_size    = moe_tp_sz;
        cfg.max_slots      = 8u;
        cfg.kv_pool_tokens = 512u;
        cfg.max_tree_nodes = 1u; /* non-spec M=1 baseline */
        cfg.init_flags     = S16_INIT_FLAG_CPU_BACKEND | S16_INIT_FLAG_MICRO_16RANK |
                             ((world_sz > 1u) ? S16_INIT_FLAG_SIM_FABRIC : 0u);

        s16_engine_t* eng = nullptr;
        S16_CHECK(s16_engine_create(&cfg, &eng) == S16_OK && eng != nullptr);
        eng->record_probes = true;

        const int32_t p[6] = {15, 29, 43, 57, 71, 85};
        s16_submit_opts_t opts{};
        opts.request_id     = 1001ULL;
        opts.max_new_tokens = 5u;
        opts.temperature    = 0.0f;
        opts.req_flags      = S16_REQ_FLAG_IGNORE_EOS;
        S16_CHECK(s16_engine_submit(eng, p, 6u, &opts) == S16_OK);

        std::vector<int32_t> out;
        size_t step = 0u;
        while (out.size() < 5u) {
            s16_step_token_t step_toks[16]{};
            uint32_t n = 0u;
            S16_CHECK(s16_engine_step(eng, step_toks, 16u, &n) == S16_OK);
            // A single BF16 midpoint can change a later decode token.
            // Check each sublayer before the error propagates through the cache.
            const auto& fwd = eng->last_fwd;
            S16_CHECK(fwd.probe_attn_out.size() == micro.num_hidden_layers);
            // Micro L8 -> L9 crosses the same bank boundary as K3.1 L83 -> L84.
            // Rebuild the un-mixed BF16 prefix independently from sublayer probes.
            constexpr uint32_t boundary = 9u;
            const auto tap = micro.dspark_tap_index(boundary - 1u);
            S16_CHECK(tap == 2 && micro.writes_attn_res_bank_pre_attn(boundary));
            const size_t H = micro.hidden_size;
            const size_t rows = fwd.probe_ffn_out[boundary - 1u].size() / H;
            S16_CHECK(rows && fwd.dspark_row_taps.size() == rows * micro.dspark_fusion_in_dim());
            for (size_t i = 0u; i < rows * H; ++i) {
                auto prefix = s16::bf16_t::from_float(0.0f);
                for (uint32_t l = boundary - micro.attn_res_block_size; l < boundary; ++l) {
                    prefix = s16::bf16_t::from_float(prefix.to_float() + fwd.probe_attn_out[l][i]);
                    prefix = s16::bf16_t::from_float(prefix.to_float() + fwd.probe_ffn_out[l][i]);
                }
                const size_t col = tap * H + i % H;
                S16_CHECK(fwd.dspark_row_taps[i / H * micro.dspark_fusion_in_dim() + col] == prefix);
                if (i / H == rows - 1u) S16_CHECK(fwd.dspark_last_row_taps[col] == prefix);
            }
            if (world_sz == 1u) {
                reference.push_back(fwd);
            } else {
                S16_CHECK(step < reference.size());
                S16_CHECK(fwd.probe_attnres_mix == reference[step].probe_attnres_mix);
                S16_CHECK(fwd.probe_attn_out == reference[step].probe_attn_out);
                S16_CHECK(fwd.probe_ffn_out == reference[step].probe_ffn_out);
                S16_CHECK(fwd.dspark_row_taps == reference[step].dspark_row_taps);
            }
            ++step;
            for (uint32_t i = 0u; i < n; ++i) out.push_back(step_toks[i].token_id);
        }
        S16_CHECK(step == reference.size());
        s16_engine_destroy(eng);
        return out;
    };

    const auto seq_1rank    = run_c_api_greedy(1u,  1u,  1u);
    const auto seq_16_ep16  = run_c_api_greedy(16u, 16u, 1u);
    const auto seq_16_ep8tp2= run_c_api_greedy(16u, 8u,  2u);
    S16_CHECK(seq_1rank == seq_16_ep16);
    S16_CHECK(seq_1rank == seq_16_ep8tp2);
}

/* ============================================================================
 * 2. Explicit 16-Thread Lockstep + Speculative Tree Parity + 0-ULP Delta-Log Replay Audit
 * ============================================================================ */

void test_16thread_spec_tree_and_delta_log_kda_exactness() {
    /* Spawn ALL 16 ranks explicitly on 16 threads sharing an external SimulatedK2K8Hub! */
    auto hub = s16::create_simulated_k2k8_hub(16u);
    std::vector<s16_engine_t*> engines(16u, nullptr);

    auto make_cfg = [&](uint32_t rank, uint32_t max_tree) {
        s16_init_cfg_t c{};
        c.abi_version         = S16_ABI_VERSION;
        c.struct_size         = sizeof(c);
        c.rank                = rank;
        c.world_size          = 16u;
        c.ep_size             = 16u;
        c.moe_tp_size         = 1u;
        c.max_slots           = 16u;
        c.kv_pool_tokens      = 1024u;
        c.max_tree_nodes      = max_tree;
        c.external_fabric_hub = &hub;
        c.init_flags          = S16_INIT_FLAG_SIM_FABRIC | S16_INIT_FLAG_CPU_BACKEND |
                                S16_INIT_FLAG_MICRO_16RANK | S16_INIT_FLAG_DSPARK |
                                ((rank > 0u) ? S16_INIT_FLAG_WORKER : 0u);
        return c;
    };

    std::vector<std::thread> create_threads;
    for (uint32_t r = 0u; r < 16u; ++r) {
        create_threads.emplace_back([&, r]() {
            const s16_init_cfg_t c = make_cfg(r, 16u);
            S16_CHECK(s16_engine_create(&c, &engines[r]) == S16_OK && engines[r] != nullptr);
        });
    }
    for (auto& th : create_threads) th.join();
    // Only one worker is missing vision weights. Other ranks must discard
    // their successful encodes when they see its negative vote.
    engines[15]->weights.vision.patch_embed_proj.clear();

    /* Start worker loops on ranks 1..15 */
    std::vector<std::thread> worker_loops;
    for (uint32_t r = 1u; r < 16u; ++r) {
        worker_loops.emplace_back([eng = engines[r]]() {
            while (!eng->shutdown_done.load()) {
                uint32_t dummy = 0u;
                if (s16_engine_step(eng, nullptr, 0u, &dummy) != S16_OK) break;
            }
        });
    }

    /* Prompt with repeated ngram structure so SAM/PLD + DSpark exercise multi-branch tree verification */
    const int32_t prompt[16] = {20, 21, 22, 23, 24, 25, 20, 21, 22, 23, 24, 25, 20, 21, 22, 23};

    s16_submit_opts_t opts{};
    opts.request_id     = 2001ULL;
    opts.max_new_tokens = 12u;
    opts.temperature    = 0.0f;
    opts.req_flags      = S16_REQ_FLAG_IGNORE_EOS | S16_REQ_FLAG_SPEC_TREE;
    uint8_t image_pixels[8 * 8 * 3]{};
    s16_image_ref_t image{};
    image.width = image.height = 8u;
    image.temporal_frames = 1u;
    image.pixels_or_bytes = image_pixels;
    image.byte_len = sizeof(image_pixels);
    S16_CHECK(s16_engine_submit_multimodal(engines[0], prompt, 16u, &image, 1u, &opts) == S16_ERR_INTERNAL);
    S16_CHECK(engines[0]->fatal_status == S16_OK && engines[0]->kv_kda.slot_visual_embeds[0].empty());
    S16_CHECK(engines[0]->slots[0].lifecycle == s16::engine::SlotLifecycle::kFree &&
              engines[0]->slots[0].reserved_kv_pages == 0u);
    S16_CHECK(s16_engine_submit(engines[0], prompt, 16u, &opts) == S16_OK);

    // The simulator has 16 pages. Reserve the other 15 before either
    // prompt has advanced and verify cancellation returns the reservation.
    auto extra = opts;
    extra.req_flags |= S16_REQ_FLAG_NO_PREFIX_CACHE;
    extra.max_new_tokens = 64u;
    for (unsigned i = 0; i < 7; ++i) {
        extra.request_id = 3000u + i;
        S16_CHECK(s16_engine_submit(engines[0], prompt, 16u, &extra) == S16_OK);
    }
    extra.request_id = 3007u;
    S16_CHECK(s16_engine_submit(engines[0], prompt, 16u, &extra) == S16_ERR_KV_FULL);
    S16_CHECK(engines[0]->slots[8].reserved_kv_pages == 0u);
    extra.max_new_tokens = 1u;
    S16_CHECK(s16_engine_submit(engines[0], prompt, 16u, &extra) == S16_OK);
    for (unsigned i = 0; i < 8; ++i)
        S16_CHECK(s16_engine_cancel(engines[0], 3000u + i) == S16_OK);

    std::vector<int32_t> spec_tokens;
    bool audited_delta_log_0ulp = false;
    uint32_t verified_slots = 0u;

    while (spec_tokens.size() < 12u) {
        s16_step_token_t out[32]{};
        uint32_t n = 0u;
        S16_CHECK(s16_engine_step(engines[0], out, 32u, &n) == S16_OK);
        if (n && !(out[0].token_flags & S16_TOK_FLAG_PREFILL_DONE)) ++verified_slots;
        if (n && (out[0].token_flags & S16_TOK_FLAG_PREFILL_DONE)) {
            uint32_t invalid_count = 1u;
            S16_CHECK(s16_engine_step(engines[0], nullptr, 1u, &invalid_count) == S16_ERR_INVALID_ARG);
            S16_CHECK(invalid_count == 0u && engines[0]->slots[0].generated_tokens == 1u);
        }

        /* Audit Delta-Log Replay KDA Tree Commit vs Verify-Stage In-Flight Leaf State!
         * Before flushing pending_truncates, engines[0]->pending_truncates[0] holds accepted_tree_leaf,
         * and token_pos == -2 on S16_PROBE_KDA_SSM_STATE reads the verify-stage in-flight leaf state! */
        if (!audited_delta_log_0ulp && !engines[0]->pending_truncates.empty() &&
            spec_tokens.size() + n < 12u) {
            // Two prepared images fit by themselves, but their command
            // overflows the final frame when it carries the pending tree.
            auto* root = engines[0];
            const auto seq = root->ctrl_seq, rdma = root->rdma_seq;
            const auto lens = root->kv_kda.slot_seq_lens;
            const auto pages = root->kv_kda.slot_page_tables;
            const auto ssm = root->kv_kda.slot_kda_ssm;
            const auto pending = root->pending_truncates;
            const auto before = root->metrics;
            s16_image_ref_t imgs[2]{};
            constexpr size_t pixels = (s16::kMaxCtrlPayloadBytes - sizeof(imgs) - 8u) / 2u;
            std::vector<uint8_t> rgb(pixels + 1u, 128);
            for (auto& img : imgs) {
                img.width = img.height = 8u;
                img.temporal_frames = 1u;
                img.byte_len = pixels;
                img.pixels_or_bytes = rgb.data();
            }
            for (uint64_t size : {uint64_t(pixels), uint64_t(pixels + 1u), uint64_t(UINT64_MAX)}) {
                imgs[1].byte_len = size;
                S16_CHECK(s16_engine_submit_multimodal(root, prompt, 16u, imgs, 2u, &extra) == S16_ERR_INVALID_ARG);
                S16_CHECK(root->ctrl_seq == seq && root->rdma_seq == rdma && root->fatal_status == S16_OK);
                S16_CHECK(root->pending_truncates.size() == pending.size());
                S16_CHECK(!std::memcmp(&pending.front().tree, &root->pending_truncates.front().tree,
                                       sizeof(pending.front().tree)));
                S16_CHECK(root->kv_kda.slot_seq_lens == lens && root->kv_kda.slot_page_tables == pages);
                S16_CHECK(root->kv_kda.slot_kda_ssm == ssm);
                S16_CHECK(!std::memcmp(&before, &root->metrics, sizeof(before)));
                S16_CHECK(root->slots[1].lifecycle == s16::engine::SlotLifecycle::kFree &&
                          root->slots[1].reserved_kv_pages == 0u);
            }
            const int16_t leaf = engines[0]->pending_truncates.back().item.accepted_tree_leaf;
            const auto& dl = engines[0]->kv_kda.slot_inflight_deltas[0];
            if (leaf >= 0 && static_cast<size_t>(leaf) < dl.verify_inflight_ssm.size()) {
                /* Copy verify-stage in-flight FP32 ssm_state BEFORE commit */
                const std::vector<float> expected_inflight_ssm =
                    dl.verify_inflight_ssm[static_cast<size_t>(leaf)];

                /* Flush CoalescedTruncate -> triggers Delta-Log Replay KDA Tree Commit across all 16 ranks! */
                S16_CHECK(s16_engine_idle_tick(engines[0], 100u) == S16_OK);

                std::vector<float> committed_ssm(expected_inflight_ssm.size(), -1.0f);
                s16_parity_probe_t probe{};
                probe.slot          = 0;
                probe.layer_idx     = 0;
                probe.token_pos     = 0;
                probe.probe_kind    = S16_PROBE_KDA_SSM_STATE;
                probe.out_f32_buf   = committed_ssm.data();
                probe.out_buf_elems = committed_ssm.size();
                S16_CHECK(s16_engine_parity_probe(engines[0], &probe) == S16_OK);

                /* 0-ULP bit-for-bit equality between verify-stage leaf state and Delta-Log Replay committed state! */
                S16_CHECK(committed_ssm == expected_inflight_ssm);
                audited_delta_log_0ulp = true;
            }
        }

        for (uint32_t i = 0u; i < n; ++i) {
            spec_tokens.push_back(out[i].token_id);
        }
    }
    S16_CHECK(audited_delta_log_0ulp);
    S16_CHECK(spec_tokens.size() == 12u);

    s16_metrics_t spec_metrics{};
    S16_CHECK(s16_engine_metrics(engines[0], &spec_metrics) == S16_OK);
    S16_CHECK(spec_metrics.draft_tokens_total > 0ULL);
    S16_CHECK(verified_slots > 0u);
    S16_CHECK(std::fabs(spec_metrics.mean_accept_len - 11.0f / verified_slots) < 1e-6f);

    /* Compare against W=1 non-speculative greedy run on the exact same 16-rank cluster! */
    s16_submit_opts_t nonspec_opts{};
    nonspec_opts.request_id          = 2002ULL;
    nonspec_opts.max_new_tokens      = 12u;
    nonspec_opts.temperature         = 0.0f;
    nonspec_opts.max_spec_tree_nodes = 1u; /* force M=1 non-spec */
    nonspec_opts.req_flags           = S16_REQ_FLAG_IGNORE_EOS | S16_REQ_FLAG_NO_PREFIX_CACHE;
    S16_CHECK(s16_engine_submit(engines[0], prompt, 16u, &nonspec_opts) == S16_OK);

    std::vector<int32_t> nonspec_tokens;
    while (nonspec_tokens.size() < 12u) {
        s16_step_token_t out[16]{};
        uint32_t n = 0u;
        S16_CHECK(s16_engine_step(engines[0], out, 16u, &n) == S16_OK);
        for (uint32_t i = 0u; i < n; ++i) nonspec_tokens.push_back(out[i].token_id);
    }

    /* Lossless invariant: W=16 Tree-DSpark + SAM + PLD greedy sequence MUST equal W=1 non-spec 100%! */
    S16_CHECK(spec_tokens == nonspec_tokens);
    verified_slots += 11u; // W=1 verifies every token after the prefill output.
    uint32_t decoded = 22u;

    // Interleave one-node and multi-node requests, then temporarily
    // restrict every slot to a single emitted token before resuming.
    const uint32_t widths[] = {1u, 2u, 8u, 4u};
    std::vector<std::vector<int32_t>> batch_tokens(4u);
    for (uint32_t i = 0u; i < 4u; ++i) {
        auto batch_opts = nonspec_opts;
        batch_opts.request_id = 2010u + i;
        batch_opts.max_new_tokens = 4u + i;
        batch_opts.max_spec_tree_nodes = widths[i];
        S16_CHECK(s16_engine_submit(engines[0], prompt, 16u, &batch_opts) == S16_OK);
    }
    uint32_t produced = 0u;
    for (uint32_t iter = 0u; produced < 22u && iter < 30u; ++iter) {
        s16_step_token_t out[32]{};
        uint32_t n = 0u;
        const uint32_t budget = (iter == 1u || iter == 2u) ? 4u : 32u;
        const uint64_t before = engines[0]->tree_cost.observations();
        const uint64_t accepted = engines[0]->metrics.accepted_tokens_total;
        S16_CHECK(s16_engine_step(engines[0], out, budget, &n) == S16_OK);
        S16_CHECK(n <= budget);
        S16_CHECK(engines[0]->tree_cost.observations() == before + (iter ? 1u : 0u));
        if (!iter) {
            S16_CHECK(n == 4u);
            S16_CHECK(engines[0]->last_fwd.prefill_spans.size() == 4u);
            for (uint32_t j = 0; j < n; ++j) {
                S16_CHECK((out[j].token_flags & S16_TOK_FLAG_PREFILL_DONE) != 0u);
                const auto slot = engines[0]->last_fwd.prefill_spans[j].slot;
                S16_CHECK(out[j].slot == static_cast<int32_t>(slot) && out[j].request_id == 2010u + slot);
            }
        }
        uint32_t accepted_in_batch = 0u;
        bool seen[4]{};
        for (uint32_t j = 0; j < n; ++j) {
            const size_t i = out[j].request_id - 2010u;
            S16_CHECK(i < 4u && out[j].draft_tree_size <= widths[i]);
            if (!(out[j].token_flags & S16_TOK_FLAG_PREFILL_DONE)) {
                ++decoded;
                if (!seen[i]) ++verified_slots;
                seen[i] = true;
            }
            if (budget == 4u || widths[i] == 1u) S16_CHECK(out[j].draft_tree_size == 1u);
            const auto reported = std::count_if(out, out + n, [&](const s16_step_token_t& other) {
                return other.request_id == out[j].request_id;
            });
            S16_CHECK(out[j].accepted_in_step == reported);
            if (out[j].token_flags & S16_TOK_FLAG_SPEC_ACCEPTED) ++accepted_in_batch;
            S16_CHECK(out[j].seq_pos == static_cast<int32_t>(16u + batch_tokens[i].size()));
            batch_tokens[i].push_back(out[j].token_id);
        }
        S16_CHECK(engines[0]->metrics.accepted_tokens_total == accepted + accepted_in_batch);
        S16_CHECK(std::fabs(engines[0]->metrics.mean_accept_len -
                            static_cast<float>(decoded) / verified_slots) < 1e-6f);
        produced += n;
    }
    S16_CHECK(produced == 22u);
    for (size_t i = 0; i < batch_tokens.size(); ++i) {
        S16_CHECK(batch_tokens[i].size() == 4u + i);
        S16_CHECK(std::equal(batch_tokens[i].begin(), batch_tokens[i].end(), nonspec_tokens.begin()));
    }

    // Same seeded target sample for W=1 and a speculative sibling, even
    // when one batch advances more than one token in a single step.
    for (uint32_t i = 0; i < 2; ++i) {
        auto sample = nonspec_opts;
        sample.request_id = 2050u + i;
        sample.max_new_tokens = 12u;
        sample.max_spec_tree_nodes = i ? 8u : 1u;
        sample.temperature = 1.0f;
        sample.top_p = 0.95f;
        sample.req_flags |= S16_REQ_FLAG_RETURN_LOGPROBS;
        sample.seed = 42u;
        S16_CHECK(s16_engine_submit(engines[0], prompt, 16u, &sample) == S16_OK);
    }
    std::vector<int32_t> draws[2];
    std::vector<float> logprobs[2];
    for (unsigned it = 0; it < 16 && draws[0].size() + draws[1].size() < 24u; ++it) {
        s16_step_token_t out[16]{};
        uint32_t n = 0;
        S16_CHECK(s16_engine_step(engines[0], out, 16u, &n) == S16_OK);
        for (uint32_t j = 0; j < n; ++j) {
            const auto i = out[j].request_id - 2050u;
            S16_CHECK(i < 2u);
            draws[i].push_back(out[j].token_id);
            logprobs[i].push_back(out[j].logprob);
        }
    }
    S16_CHECK(draws[0].size() == 12u && draws[0] == draws[1]);
    S16_CHECK(logprobs[0] == logprobs[1]);
    for (const auto& slot : engines[0]->slots) S16_CHECK(!slot.reserved_kv_pages);

    /* Flush final truncate & shut down Rank 0 -> broadcasts CMD_SHUTDOWN to workers 1..15 */
    S16_CHECK(s16_engine_idle_tick(engines[0], 100u) == S16_OK);
    for (uint32_t r = 1u; r < 16u; ++r) {
        engines[r]->shutdown_done.store(true);
    }
    s16_engine_destroy(engines[0]);
    for (auto& th : worker_loops) th.join();
    for (uint32_t r = 1u; r < 16u; ++r) {
        s16_engine_destroy(engines[r]);
    }
}

/* ============================================================================
 * 3. Co-Snapshotting HybridRadixPrefixCache (OwnerCache Pages + KDA State) & dlopen ABI
 * ============================================================================ */

void test_hybrid_radix_kda_snapshot_parity_and_dlopen() {
    s16_init_cfg_t cfg{};
    cfg.abi_version          = S16_ABI_VERSION;
    cfg.struct_size          = sizeof(cfg);
    cfg.rank                 = 0u;
    cfg.world_size           = 16u;
    cfg.ep_size              = 16u;
    cfg.moe_tp_size          = 1u;
    cfg.max_slots            = 16u;
    cfg.kv_pool_tokens       = 2048u;
    cfg.max_tree_nodes       = 8u;
    cfg.prefill_chunk_tokens = 64u; /* Slices at 64-tok page boundaries & co-snapshots KDA state! */
    cfg.init_flags           = S16_INIT_FLAG_SIM_FABRIC | S16_INIT_FLAG_CPU_BACKEND |
                               S16_INIT_FLAG_MICRO_16RANK | S16_INIT_FLAG_VRM_PACE;

    s16_engine_t* eng = nullptr;
    S16_CHECK(s16_engine_create(&cfg, &eng) == S16_OK && eng != nullptr);

    s16_engine_info_t info{};
    S16_CHECK(s16_engine_info(eng, &info) == S16_OK);
    S16_CHECK(info.world_size == 16u);
    S16_CHECK((info.capabilities & S16_CAP_OWNER_CACHE_8) != 0ULL);
    S16_CHECK((info.capabilities & S16_CAP_DELTA_LOG_KDA) != 0ULL);
    S16_CHECK((info.capabilities & S16_CAP_RADIX_KDA_SNAP) != 0ULL);

    /* 140-token prompt: blocks 0..63 and 64..127 get co-snapshotted (MLA/DSA pages + KDA recurrent state!) */
    std::vector<int32_t> prompt_a(140), prompt_b(140);
    for (size_t i = 0u; i < 140u; ++i) {
        const int32_t t = static_cast<int32_t>((i * 7u + 11u) % 400u);
        prompt_a[i] = t;
        prompt_b[i] = (i < 128u) ? t : static_cast<int32_t>((i * 13u + 5u) % 400u);
    }

    /* Request 1: Populates Radix + KDA snapshot cache under tenant salt 0xCAFEULL */
    s16_submit_opts_t opts_a{};
    opts_a.request_id      = 3001ULL;
    opts_a.cache_salt_hash = 0xCAFEULL;
    opts_a.max_new_tokens  = 4u;
    opts_a.temperature     = 0.0f;
    opts_a.req_flags       = S16_REQ_FLAG_IGNORE_EOS;
    S16_CHECK(s16_engine_submit(eng, prompt_a.data(), 140u, &opts_a) == S16_OK);

    uint32_t got_a = 0u;
    while (got_a < 4u) {
        s16_step_token_t out[8]{};
        uint32_t n = 0u;
        S16_CHECK(s16_engine_step(eng, out, 8u, &n) == S16_OK);
        got_a += n;
    }

    /* Request 2: Warm Radix + KDA resume on prompt_b (shares 128-token prefix, differs on last 12 tokens!) */
    s16_submit_opts_t opts_b_warm{};
    opts_b_warm.request_id      = 3002ULL;
    opts_b_warm.cache_salt_hash = 0xCAFEULL;
    opts_b_warm.max_new_tokens  = 6u;
    opts_b_warm.temperature     = 0.0f;
    opts_b_warm.req_flags       = S16_REQ_FLAG_IGNORE_EOS;
    S16_CHECK(s16_engine_submit(eng, prompt_b.data(), 140u, &opts_b_warm) == S16_OK);

    std::vector<int32_t> warm_tokens;
    uint32_t reported_cached = 0u;
    while (warm_tokens.size() < 6u) {
        s16_step_token_t out[8]{};
        uint32_t n = 0u;
        S16_CHECK(s16_engine_step(eng, out, 8u, &n) == S16_OK);
        for (uint32_t i = 0u; i < n; ++i) {
            reported_cached = out[i].cached_prefix_tokens;
            warm_tokens.push_back(out[i].token_id);
        }
    }
    S16_CHECK(reported_cached == 128u);

    /* Request 3: Cold run on prompt_b (`S16_REQ_FLAG_NO_PREFIX_CACHE`) -> MUST match warm_tokens 100%! */
    s16_submit_opts_t opts_b_cold{};
    opts_b_cold.request_id      = 3003ULL;
    opts_b_cold.cache_salt_hash = 0xCAFEULL;
    opts_b_cold.max_new_tokens  = 6u;
    opts_b_cold.temperature     = 0.0f;
    opts_b_cold.req_flags       = S16_REQ_FLAG_IGNORE_EOS | S16_REQ_FLAG_NO_PREFIX_CACHE;
    S16_CHECK(s16_engine_submit(eng, prompt_b.data(), 140u, &opts_b_cold) == S16_OK);

    std::vector<int32_t> cold_tokens;
    while (cold_tokens.size() < 6u) {
        s16_step_token_t out[8]{};
        uint32_t n = 0u;
        S16_CHECK(s16_engine_step(eng, out, 8u, &n) == S16_OK);
        for (uint32_t i = 0u; i < n; ++i) cold_tokens.push_back(out[i].token_id);
    }
    S16_CHECK(warm_tokens == cold_tokens);

    /* Request 3B (Regression #45-2): 129-token prompt (128 cached + 1 single suffix prefill token!)
     * Verifies 1-token prefill chunk commits BOTH KDA state and slot_seq_lens identically to cold 129-tok prefill! */
    std::vector<int32_t> prompt_129(129);
    for (size_t i = 0u; i < 128u; ++i) prompt_129[i] = prompt_a[i];
    prompt_129[128] = 333;

    s16_submit_opts_t opts_129_warm{};
    opts_129_warm.request_id      = 3012ULL;
    opts_129_warm.cache_salt_hash = 0xCAFEULL;
    opts_129_warm.max_new_tokens  = 6u;
    opts_129_warm.temperature     = 0.0f;
    opts_129_warm.req_flags       = S16_REQ_FLAG_IGNORE_EOS;
    S16_CHECK(s16_engine_submit(eng, prompt_129.data(), 129u, &opts_129_warm) == S16_OK);

    std::vector<int32_t> warm_129;
    uint32_t cached_129 = 0u;
    while (warm_129.size() < 6u) {
        s16_step_token_t out[8]{};
        uint32_t n = 0u;
        S16_CHECK(s16_engine_step(eng, out, 8u, &n) == S16_OK);
        for (uint32_t i = 0u; i < n; ++i) {
            cached_129 = out[i].cached_prefix_tokens;
            warm_129.push_back(out[i].token_id);
        }
    }
    S16_CHECK(cached_129 == 128u);

    s16_submit_opts_t opts_129_cold = opts_129_warm;
    opts_129_cold.request_id = 3013ULL;
    opts_129_cold.req_flags  = S16_REQ_FLAG_IGNORE_EOS | S16_REQ_FLAG_NO_PREFIX_CACHE;
    S16_CHECK(s16_engine_submit(eng, prompt_129.data(), 129u, &opts_129_cold) == S16_OK);

    std::vector<int32_t> cold_129;
    while (cold_129.size() < 6u) {
        s16_step_token_t out[8]{};
        uint32_t n = 0u;
        S16_CHECK(s16_engine_step(eng, out, 8u, &n) == S16_OK);
        for (uint32_t i = 0u; i < n; ++i) cold_129.push_back(out[i].token_id);
    }
    S16_CHECK(warm_129 == cold_129);

    /* Request 3C: Single-token cold prompt (prompt_len == 1) */
    const int32_t prompt_1[1] = {77};
    s16_submit_opts_t opts_1{};
    opts_1.request_id     = 3014ULL;
    opts_1.max_new_tokens = 4u;
    opts_1.temperature    = 0.0f;
    opts_1.req_flags      = S16_REQ_FLAG_IGNORE_EOS | S16_REQ_FLAG_NO_PREFIX_CACHE;
    S16_CHECK(s16_engine_submit(eng, prompt_1, 1u, &opts_1) == S16_OK);
    std::vector<int32_t> out_1;
    while (out_1.size() < 4u) {
        s16_step_token_t out[8]{};
        uint32_t n = 0u;
        S16_CHECK(s16_engine_step(eng, out, 8u, &n) == S16_OK);
        for (uint32_t i = 0u; i < n; ++i) out_1.push_back(out[i].token_id);
    }
    S16_CHECK(out_1.size() == 4u);

    /* Multimodal MoonViT3d submission + </think>-deferred JSON grammar + pace deadline test */
    S16_CHECK(s16_engine_set_pace_deadline_us(eng, 250000ULL) == S16_OK);
    std::vector<uint8_t> fake_rgb(3u * 8u * 8u, 180u);
    s16_image_ref_t img{};
    img.pixels_or_bytes      = fake_rgb.data();
    img.byte_len             = fake_rgb.size();
    img.width                = 8u;
    img.height               = 8u;
    img.temporal_frames      = 1u;
    img.media_token_offset   = 1u;
    img.num_media_pad_tokens = 1u;
    img.pixel_format         = 0u;

    const int32_t mm_prompt[4] = {10, 493 /* micro_16rank <|media_pad|> */, 11, 12};
    s16_submit_opts_t mm_opts{};
    mm_opts.request_id     = 3004ULL;
    mm_opts.max_new_tokens = 2u;
    mm_opts.req_flags      = S16_REQ_FLAG_IGNORE_EOS | S16_REQ_FLAG_THINKING_ON | S16_REQ_FLAG_GRAMMAR_ACTIVE;
    S16_CHECK(s16_engine_submit_multimodal(eng, mm_prompt, 4u, &img, 1u, &mm_opts) == S16_OK);
    const char schema[] = "{\"type\":\"object\"}";
    S16_CHECK(s16_engine_set_request_grammar(eng, 3004ULL, schema, sizeof(schema) - 1u) == S16_OK);

    uint32_t mm_got = 0u;
    while (mm_got < 2u) {
        s16_step_token_t out[8]{};
        uint32_t n = 0u;
        S16_CHECK(s16_engine_step(eng, out, 8u, &n) == S16_OK);
        for (uint32_t i = 0u; i < n; ++i) {
            S16_CHECK((out[i].token_flags & S16_TOK_FLAG_IN_THINK) != 0u);
        }
        mm_got += n;
    }

    s16_engine_destroy(eng);

    /* Verify dlopen + s16_bind_api_table dynamic symbol binding on libs16_cpu */
#if defined(__APPLE__)
    const char* lib_path = "build/libs16_cpu.dylib";
#else
    const char* lib_path = "build/libs16_cpu.so";
#endif
    void* dlh = ::dlopen(lib_path, RTLD_NOW | RTLD_LOCAL);
    if (dlh != nullptr) {
        s16_api_table_t api{};
        S16_CHECK(s16_bind_api_table(dlh, ::dlsym, &api) == S16_OK);
        S16_CHECK(api.abi_version() == S16_ABI_VERSION);
        S16_CHECK(api.parity_probe != nullptr);
        ::dlclose(dlh);
    }
}

void test_fair_prefill() {
    auto run = [](bool fair) {
        ScopedSetting toggle("S16_PREFILL_FAIR_SCHED", fair ? nullptr : "0");
        s16_init_cfg_t cfg{};
        cfg.abi_version = S16_ABI_VERSION;
        cfg.struct_size = sizeof(cfg);
        cfg.world_size = cfg.ep_size = cfg.moe_tp_size = 1u;
        cfg.max_slots = 3u;
        cfg.prefill_chunk_tokens = 64u;
        cfg.kv_pool_tokens = 512u;
        cfg.init_flags = S16_INIT_FLAG_CPU_BACKEND | S16_INIT_FLAG_MICRO_16RANK;
        s16_engine_t* eng = nullptr;
        S16_CHECK(s16_engine_create(&cfg, &eng) == S16_OK && eng);
        eng->thermal_state.chunk_max_tokens = 32u;
        std::vector<int32_t> prompt(129u);
        for (size_t i = 0; i < prompt.size(); ++i) prompt[i] = 10 + i;
        auto submit = [&](uint64_t id, bool long_prompt) {
            s16_submit_opts_t opts{};
            opts.request_id = id;
            opts.req_flags = S16_REQ_FLAG_IGNORE_EOS | (long_prompt ? 0u : S16_REQ_FLAG_NO_PREFIX_CACHE);
            opts.max_new_tokens = long_prompt ? 2u : 1u;
            S16_CHECK(s16_engine_submit(eng, prompt.data(), long_prompt ? 129u : 7u, &opts) == S16_OK);
        };
        submit(1u, true);
        submit(2u, false);
        submit(3u, false);
        // Keep both short slots occupied. With one output at a time,
        // rotating ties and aging yield 1,2,0 until slot 0 has a short tail.
        for (uint32_t step = 0; step < 20u; ++step) {
            s16_step_token_t out{};
            uint32_t n = 0;
            S16_CHECK(s16_engine_step(eng, &out, 1u, &n) == S16_OK);
            const auto& span = eng->last_fwd.prefill_spans.front();
            S16_CHECK(span.count <= 32u);
            if (!fair) S16_CHECK(span.slot == 0u);
            if (fair && step < 9u) S16_CHECK(span.slot == (step + 1u) % 3u);
            const auto& sl = eng->slots[0];
            S16_CHECK(eng->kv_kda.slot_seq_lens[0] == sl.prefill_cursor);
            if (!span.slot && sl.prefill_cursor == 128u) S16_CHECK(span.snap_rows[0] == 32u);
            if (!n) continue;
            S16_CHECK(out.seq_pos == (out.slot ? 7 : 129));
            if (!out.slot) break;
            submit(4u + step, false);
        }
        S16_CHECK(eng->slots[0].generated_tokens == 1u);
        auto result = std::make_tuple(eng->slots[0].tokens, eng->kv_kda.slot_kda_ssm[0],
                                      eng->kv_kda.slot_kda_conv[0]);
        s16_engine_destroy(eng);
        return result;
    };
    S16_CHECK(run(true) == run(false));
}

void test_ragged_prefill_and_salted_snapshots() {
    s16_init_cfg_t cfg{};
    cfg.abi_version = S16_ABI_VERSION;
    cfg.struct_size = sizeof(cfg);
    cfg.world_size = cfg.ep_size = 16u;
    cfg.moe_tp_size = 1u;
    cfg.max_slots = 4u;
    cfg.max_tree_nodes = 24u;
    cfg.prefill_chunk_tokens = 1024u;
    cfg.kv_pool_tokens = 2048u;
    cfg.init_flags = S16_INIT_FLAG_SIM_FABRIC | S16_INIT_FLAG_CPU_BACKEND |
                     S16_INIT_FLAG_MICRO_16RANK | S16_INIT_FLAG_DSPARK;
    s16_engine_t* eng = nullptr;
    S16_CHECK(s16_engine_create(&cfg, &eng) == S16_OK && eng);
    std::vector<int32_t> prompt(538u);
    for (size_t i = 0; i < prompt.size(); ++i) prompt[i] = static_cast<int32_t>((i * 7u + 3u) % 400u);
    prompt[355] = eng->model_cfg.xtml_open_token_id;
    auto submit = [&](uint32_t id, uint32_t len, uint64_t salt, bool cache = true) {
        s16_submit_opts_t opts{};
        opts.request_id = id;
        opts.cache_salt_hash = salt;
        opts.max_new_tokens = 1u;
        opts.req_flags = S16_REQ_FLAG_IGNORE_EOS | (cache ? 0u : S16_REQ_FLAG_NO_PREFIX_CACHE);
        S16_CHECK(s16_engine_submit(eng, prompt.data(), len, &opts) == S16_OK);
    };
    s16_step_token_t out[4]{};
    auto step = [&](uint32_t budget, uint32_t expected) {
        uint32_t n = 0u;
        const auto before = eng->metrics.steps_total;
        S16_CHECK(s16_engine_step(eng, out, budget, &n) == S16_OK);
        S16_CHECK(n == expected && eng->metrics.steps_total == before + 1u);
        for (uint32_t i = 0; i < n; ++i) {
            S16_CHECK(out[i].token_flags & S16_TOK_FLAG_PREFILL_DONE);
            S16_CHECK(out[i].token_flags & S16_TOK_FLAG_FINISHED_LENGTH);
        }
        // Fair prefill rotates the first slot. Compare snapshots in submission order.
        std::sort(out, out + n, [](const auto& a, const auto& b) { return a.request_id < b.request_id; });
    };

    // The third slot must remain queued when only two outputs fit.
    submit(1u, 140u, 91u);
    submit(2u, 75u, 92u);
    submit(3u, 129u, 93u);
    step(2u, 2u);
    S16_CHECK(out[0].request_id == 1u && out[1].request_id == 2u);
    S16_CHECK(eng->last_fwd.prefill_spans[0].snap_rows[0] == 128u);
    S16_CHECK(eng->last_fwd.prefill_spans[1].snap_rows[0] == 64u);
    step(4u, 1u);
    S16_CHECK(out[0].request_id == 3u && !out[0].cached_prefix_tokens);

    prompt[138] = 271;
    submit(4u, 140u, 91u);
    submit(5u, 75u, 92u);
    submit(6u, 129u, 93u);
    submit(7u, 140u, 94u);
    step(4u, 4u);
    const uint32_t expected[] = {128u, 64u, 128u, 0u};
    for (uint32_t i = 0; i < 4; ++i) S16_CHECK(out[i].cached_prefix_tokens == expected[i]);
    S16_CHECK(out[0].token_id == out[3].token_id);
    for (uint32_t i = 0; i < 3; ++i) {
        const int32_t warm = out[i].token_id;
        const uint32_t len = out[i].prompt_tokens;
        submit(10u + i, len, 0u, false);
        step(1u, 1u);
        S16_CHECK(!out[0].cached_prefix_tokens && out[0].token_id == warm);
    }

    submit(20u, 538u, 95u);
    step(1u, 1u);
    const auto span = eng->last_fwd.prefill_spans.front();
    S16_CHECK(span.snap_rows[0] == 355u && span.snap_rows[1] == 448u && span.snap_rows[2] == 512u);
    prompt[490] = 319;
    submit(21u, 538u, 95u);
    step(1u, 1u);
    S16_CHECK(out[0].cached_prefix_tokens == 448u);
    prompt[362] = 212;
    submit(22u, 538u, 95u);
    step(1u, 1u);
    S16_CHECK(out[0].cached_prefix_tokens == 355u);

    // Without a structural marker an unaligned final 128-token question
    // can reach a third page. Reuse its preceding checkpoint.
    prompt[355] = 72;
    submit(23u, 538u, 96u);
    step(1u, 1u);
    prompt[410] = 88;
    submit(24u, 538u, 96u);
    step(1u, 1u);
    S16_CHECK(out[0].cached_prefix_tokens == 400u);

    // A completed 83-token turn parks a 19-token partial page. Two
    // continuations must receive independent, byte-identical copies and
    // leave the parked page untouched when their suffixes diverge.
    submit(25u, 83u, 97u);
    step(1u, 1u);
    submit(26u, 101u, 97u);
    prompt[83] = 242;
    submit(27u, 101u, 97u);
    const auto& kv = eng->kv_kda;
    const auto& a = kv.slot_page_tables[0];
    const auto& b = kv.slot_page_tables[1];
    S16_CHECK(a.size() == 2u && b.size() == 2u && a[0] == b[0] && a[1] != b[1]);
    S16_CHECK(kv.kv_vmm.ref_count(a[1]) == 1u && kv.kv_vmm.ref_count(b[1]) == 1u);
    const size_t stride = eng->model_cfg.num_mla_layers * s16::kKvPageTokens;
    S16_CHECK(!std::memcmp(kv.dsa_pages.data() + a[1] * stride, kv.dsa_pages.data() + b[1] * stride,
                           stride * sizeof(s16::DsaIndexKTokenEntry)));
    S16_CHECK(kv.slot_kda_ssm[0] == kv.slot_kda_ssm[1] && kv.slot_kda_conv[0] == kv.slot_kda_conv[1]);
    step(2u, 2u);
    S16_CHECK(out[0].cached_prefix_tokens == 83u && out[1].cached_prefix_tokens == 83u);
    const auto warm_b = out[1].token_id;
    submit(28u, 101u, 97u, false);
    step(1u, 1u);
    S16_CHECK(out[0].token_id == warm_b && !out[0].cached_prefix_tokens);
    prompt[83] = 187;
    submit(29u, 101u, 97u);
    submit(30u, 101u, 97u, false);
    step(2u, 2u);
    S16_CHECK(out[0].cached_prefix_tokens == 83u && !out[1].cached_prefix_tokens);
    S16_CHECK(out[0].token_id == out[1].token_id);
    s16_engine_destroy(eng);
}

/* ============================================================================
 * 4. Real 16-Rank `.s16p` Shard Loading (`EP=16` & `EP=8 x MoE-TP=2`, Stacked w13,
 *    SfAtom32x4, Hybrid 1b/2b, DSpark & MoonViT3d) vs 1-Rank `CpuRefModelRunner`
 * ============================================================================ */

void test_s16p_16rank_pack_path_and_moonvit_parity() {
    const S16ModelConfig mcfg = S16ModelConfig::micro_16rank();

    char base_dir[128]{};
    std::snprintf(base_dir, sizeof(base_dir), "/tmp/s16_eng16_pack_%d", static_cast<int>(::getpid()));
    (void)::mkdir(base_dir, 0755);
    const std::string dir_1r    = std::string(base_dir) + "/w1";
    const std::string dir_ep16  = std::string(base_dir) + "/ep16";
    const std::string dir_ep8tp2= std::string(base_dir) + "/ep8tp2";

    /* Write 1-rank unsharded .s16p + 16-rank EP=16 .s16p + 16-rank EP=8xTP=2 .s16p
     * ALL with stack_w13=true, swizzle_sfatom=true, hybrid_scales=true, DSpark & Vision! */
    s16::pack::SyntheticPackOptions p1{};
    p1.world_size     = 1u;
    p1.ep_size        = 1u;
    p1.moe_tp_size    = 1u;
    p1.seed           = 20261226ULL;
    p1.stack_w13      = true;
    p1.swizzle_sfatom = true;
    p1.hybrid_scales  = true;
    p1.include_dspark = true;
    p1.include_vision = true;

    std::vector<std::string> paths_1r, paths_ep16, paths_ep8tp2;
    std::string err;
    S16_CHECK(s16::pack::write_synthetic_s16p_shards(mcfg, dir_1r, "k31", p1, &paths_1r, &err));

    s16::pack::SyntheticPackOptions p16 = p1;
    p16.world_size  = 16u;
    p16.ep_size     = 16u;
    p16.moe_tp_size = 1u;
    S16_CHECK(s16::pack::write_synthetic_s16p_shards(mcfg, dir_ep16, "k31", p16, &paths_ep16, &err));

    s16::pack::SyntheticPackOptions p8x2 = p1;
    p8x2.world_size  = 16u;
    p8x2.ep_size     = 8u;
    p8x2.moe_tp_size = 2u;
    S16_CHECK(s16::pack::write_synthetic_s16p_shards(mcfg, dir_ep8tp2, "k31", p8x2, &paths_ep8tp2, &err));

    // A single misrouted companion reports corruption locally and casts a
    // failed startup vote. Peers must return disagreement without serving.
    {
        auto hub = s16::create_simulated_k2k8_hub(16u);
        std::vector<std::thread> ranks;
        for (uint32_t rank = 0; rank < 16u; ++rank) {
            ranks.emplace_back([&, rank] {
                s16_init_cfg_t c{};
                c.abi_version = S16_ABI_VERSION;
                c.struct_size = sizeof(c);
                c.rank = rank;
                c.world_size = c.ep_size = 16u;
                c.moe_tp_size = 1u;
                c.pack_path = paths_ep16[rank].c_str();
                c.dspark_pack_path = paths_ep16[rank == 15u ? 14u : rank].c_str();
                c.init_flags = S16_INIT_FLAG_CPU_BACKEND | S16_INIT_FLAG_MICRO_16RANK | S16_INIT_FLAG_DSPARK;
                c.external_fabric_hub = &hub;
                s16_engine_t* engine = nullptr;
                S16_CHECK(s16_engine_create(&c, &engine) ==
                          (rank == 15u ? S16_ERR_PACK_CORRUPT : S16_ERR_STARTUP_DISAGREE));
                S16_CHECK(!engine);
            });
        }
        for (auto& thread : ranks) thread.join();
    }

    /* Fail-closed guard: passing rank03.s16p to rank 0 must return S16_ERR_PACK_CORRUPT */
    {
        s16_init_cfg_t bad_cfg{};
        bad_cfg.abi_version   = S16_ABI_VERSION;
        bad_cfg.struct_size   = sizeof(bad_cfg);
        bad_cfg.rank          = 0u;
        bad_cfg.world_size    = 16u;
        bad_cfg.ep_size       = 16u;
        bad_cfg.moe_tp_size   = 1u;
        bad_cfg.pack_path     = paths_ep16[3].c_str();
        bad_cfg.init_flags    = S16_INIT_FLAG_CPU_BACKEND | S16_INIT_FLAG_MICRO_16RANK;
        auto bad_hub          = s16::create_simulated_k2k8_hub(16u);
        bad_cfg.external_fabric_hub = &bad_hub;
        s16_engine_t* bad_eng = nullptr;
        S16_CHECK(s16_engine_create(&bad_cfg, &bad_eng) == S16_ERR_PACK_CORRUPT && bad_eng == nullptr);
    }

    /* 1-Rank Golden Oracle (`CpuRefModelRunner`) loaded directly from paths_1r[0] */
    s16::pack::PackVmmLoader ref_loader;
    S16_CHECK(ref_loader.load_file(paths_1r[0].c_str(), {}, &err) == S16_OK);
    s16::cpu_ref::CpuRefModelRunner ref_runner;
    S16_CHECK(ref_runner.init(mcfg, &ref_loader, nullptr, nullptr, &err));

    const int32_t text_prompt[16] = {11, 22, 33, 44, 55, 66, 77, 88, 11, 22, 33, 44, 55, 66, 77, 88};
    std::vector<int32_t> ref_text_gen;
    {
        std::vector<float> logits;
        S16_CHECK(ref_runner.forward_tokens(text_prompt, 16u, true, logits, nullptr, 0u, &err));
        const uint32_t V = mcfg.vocab_size;
        const float* last_row = logits.data() + 15u * V;
        int32_t next_tok = static_cast<int32_t>(std::max_element(last_row, last_row + V) - last_row);
        ref_text_gen.push_back(next_tok);
        for (uint32_t step = 1u; step < 7u; ++step) {
            S16_CHECK(ref_runner.forward_tokens(&next_tok, 1u, false, logits, nullptr, 0u, &err));
            next_tok = static_cast<int32_t>(std::max_element(logits.begin(), logits.end()) - logits.begin());
            ref_text_gen.push_back(next_tok);
        }
    }

    /* Multimodal 1-Rank Golden Oracle (`MoonViT3d` + `PatchMergerMLPV2` on 8x8 normalized CHW image) */
    std::vector<float> norm_rgb_chw(3u * 8u * 8u);
    for (size_t i = 0u; i < norm_rgb_chw.size(); ++i) {
        norm_rgb_chw[i] = 0.65f * std::cos(static_cast<float>(i) * 0.19f);
    }
    const int32_t mm_prompt[4] = {14, mcfg.media_placeholder_token_id /* 493 */, 27, 39};
    std::vector<int32_t> ref_mm_gen;
    {
        ref_runner.reset_state(512u);
        std::vector<s16::bf16_t> vis_emb;
        S16_CHECK(ref_runner.encode_vision(norm_rgb_chw.data(), 1u, 8u, 8u, vis_emb));
        S16_CHECK(vis_emb.size() == mcfg.hidden_size); /* (8/4)/2 x (8/4)/2 = 1 merged token */

        std::vector<float> logits;
        S16_CHECK(ref_runner.forward_tokens(mm_prompt, 4u, true, logits, vis_emb.data(), 1u, &err));
        const uint32_t V = mcfg.vocab_size;
        const float* last_row = logits.data() + 3u * V;
        int32_t next_tok = static_cast<int32_t>(std::max_element(last_row, last_row + V) - last_row);
        ref_mm_gen.push_back(next_tok);
        for (uint32_t step = 1u; step < 4u; ++step) {
            S16_CHECK(ref_runner.forward_tokens(&next_tok, 1u, false, logits, nullptr, 0u, &err));
            next_tok = static_cast<int32_t>(std::max_element(logits.begin(), logits.end()) - logits.begin());
            ref_mm_gen.push_back(next_tok);
        }
    }

    /* Run 16-Rank .s16p Engine for BOTH EP=16 (with DSpark speculative tree!) AND EP=8 x MoE-TP=2 */
    auto run_16rank_from_s16p = [&](const std::string& rank0_s16p,
                                    uint32_t ep_sz,
                                    uint32_t moe_tp_sz,
                                    uint32_t max_tree,
                                    std::vector<int32_t>& out_text,
                                    std::vector<int32_t>& out_mm) {
        s16_init_cfg_t ic{};
        ic.abi_version    = S16_ABI_VERSION;
        ic.struct_size    = sizeof(ic);
        ic.rank           = 0u;
        ic.world_size     = 16u;
        ic.ep_size        = ep_sz;
        ic.moe_tp_size    = moe_tp_sz;
        ic.max_slots      = 8u;
        ic.kv_pool_tokens = 512u;
        ic.max_tree_nodes = max_tree;
        ic.pack_path      = rank0_s16p.c_str();
        ic.init_flags     = S16_INIT_FLAG_SIM_FABRIC | S16_INIT_FLAG_CPU_BACKEND |
                            S16_INIT_FLAG_MICRO_16RANK | S16_INIT_FLAG_DSPARK | S16_INIT_FLAG_VISION;

        s16_engine_t* eng = nullptr;
        S16_CHECK(s16_engine_create(&ic, &eng) == S16_OK && eng != nullptr);

        s16_submit_opts_t topts{};
        topts.request_id     = 4001ULL;
        topts.max_new_tokens = 7u;
        topts.temperature    = 0.0f;
        topts.req_flags      = S16_REQ_FLAG_IGNORE_EOS | S16_REQ_FLAG_SPEC_TREE;
        S16_CHECK(s16_engine_submit(eng, text_prompt, 16u, &topts) == S16_OK);

        out_text.clear();
        while (out_text.size() < 7u) {
            s16_step_token_t st[16]{};
            uint32_t n = 0u;
            S16_CHECK(s16_engine_step(eng, st, 16u, &n) == S16_OK);
            for (uint32_t i = 0u; i < n; ++i) out_text.push_back(st[i].token_id);
        }

        s16_image_ref_t img{};
        img.pixels_or_bytes      = reinterpret_cast<const uint8_t*>(norm_rgb_chw.data());
        img.byte_len             = norm_rgb_chw.size() * sizeof(float);
        img.width                = 8u;
        img.height               = 8u;
        img.temporal_frames      = 1u;
        img.media_token_offset   = 1u;
        img.num_media_pad_tokens = 1u;
        img.pixel_format         = 1u; /* pre-normalized float CHW_T */

        s16_submit_opts_t mopts{};
        mopts.request_id     = 4002ULL;
        mopts.max_new_tokens = 4u;
        mopts.temperature    = 0.0f;
        mopts.req_flags      = S16_REQ_FLAG_IGNORE_EOS | S16_REQ_FLAG_NO_PREFIX_CACHE;
        S16_CHECK(s16_engine_submit_multimodal(eng, mm_prompt, 4u, &img, 1u, &mopts) == S16_OK);

        out_mm.clear();
        while (out_mm.size() < 4u) {
            s16_step_token_t st[16]{};
            uint32_t n = 0u;
            S16_CHECK(s16_engine_step(eng, st, 16u, &n) == S16_OK);
            for (uint32_t i = 0u; i < n; ++i) out_mm.push_back(st[i].token_id);
        }

        s16_engine_destroy(eng);
    };

    std::vector<int32_t> ep16_text, ep16_mm, ep8tp2_text, ep8tp2_mm;
    run_16rank_from_s16p(paths_ep16[0],   16u, 1u, 12u, ep16_text,   ep16_mm);
    run_16rank_from_s16p(paths_ep8tp2[0], 8u,  2u, 12u, ep8tp2_text, ep8tp2_mm);

    S16_CHECK(ep16_text   == ref_text_gen);
    S16_CHECK(ep8tp2_text == ref_text_gen);
    S16_CHECK(ep16_mm     == ref_mm_gen);
    S16_CHECK(ep8tp2_mm   == ref_mm_gen);

    /* Clean up temporary .s16p shards */
    for (const auto& p : paths_1r)     (void)::unlink(p.c_str());
    for (const auto& p : paths_ep16)   (void)::unlink(p.c_str());
    for (const auto& p : paths_ep8tp2) (void)::unlink(p.c_str());
    (void)::rmdir(dir_1r.c_str());
    (void)::rmdir(dir_ep16.c_str());
    (void)::rmdir(dir_ep8tp2.c_str());
    (void)::rmdir(base_dir);
}

void test_shared_decode_budget() {
    using namespace s16;
    using namespace s16::engine;
    static_assert(lexical_tree_cap(24, 4) == 8 && lexical_tree_cap(24, 5) == 24);
    static_assert(lexical_tree_cap(32, 8) == 24 && lexical_tree_cap(3, 8) == 3);
    static_assert(decode_batch_budget(1, 32, 1, 3) == 3);
    static_assert(decode_batch_budget(2, 32, 2, 2) == 4);
    static_assert(decode_batch_budget(1, 32, 1, 32) == 24);
    static_assert(decode_batch_budget(2, 32, 2, 24) == 24);
    static_assert(decode_batch_budget(3, 32, 3, 24) == 32);
    static_assert(decode_batch_budget(4, 32, 4, 24) == 32);
    static_assert(decode_batch_budget(5, 80, 5, 24) == 40);
    static_assert(decode_batch_budget(16, 63, 16, 24) == 56);
    static_assert(decode_batch_budget(8, 128, 8, 24) == 40);
    static_assert(decode_batch_budget(16, 128, 16, 24) == 64);
    static_assert(decode_batch_budget(32, 256, 32, 24) == 128);
    static_assert(decode_batch_budget(128, 512, 256, 24) == 256);
    static_assert(decode_batch_budget(2, 3, 32, 8) == 3);
    static_assert(kMaxDecodeRows == 256u);
    static_assert(decode_batch_budget(16, 63, 16, 24, true) == 63);
    static_assert(decode_batch_budget(8, 128, 8, 4, true) == 32);
    static_assert(decode_batch_budget(40, 41, 40, 8, true) == 41);
    constexpr DecodeBudgetConfig tuning{43u, 97u, 256u, 16u};
    static_assert(decode_batch_budget(8, 128, 8, 24, true, tuning) == 43);
    static_assert(decode_batch_budget(8, 128, 8, 24, false, tuning) == 40);
    static_assert(decode_batch_budget(9, 128, 16, 24, true, tuning) == 97);
    static_assert(decode_batch_budget(17, 512, 32, 24, true, tuning) == 256);
    static_assert(gb10_tree_cap(3, tuning.slot_cap) == 12 && gb10_tree_cap(4, tuning.slot_cap) == 16);
    TreeCostV2 cost;
    uint32_t previous = 0u;
    for (uint32_t n = 2u; n <= S16_MAX_SLOTS; ++n) {
        const uint32_t budget = decode_batch_budget(n, 1024u, n, 24u);
        S16_CHECK(budget >= previous && budget >= n && budget <= decode_pool_rows(n, 24u));
        previous = budget;
        std::vector<WireTreeCmd> trees(n);
        std::vector<TreeSurvival> survival(n);
        for (uint32_t i = 0; i < n; ++i) {
            trees[i].slot = i;
            // Supply enough proposals to exercise the entire budget even at high concurrency.
            trees[i].num_nodes = gb10_tree_cap(n, 8u);
            trees[i].nodes[0] = {0, -1, 0u, 1.0f, 1.0f};
            for (uint16_t j = 1u; j < trees[i].num_nodes; ++j)
                trees[i].nodes[j] = {j, static_cast<int16_t>(j - 1), j, 0.95f, 0.95f};
            survival[i].fill(0.95f);
        }
        const auto original = trees;
        S16_CHECK(trim_decode_batch(trees, survival, budget, cost) == budget);
        // Deterministic ties distribute identical proposals evenly in slot order.
        for (uint32_t i = 0u; i < n; ++i) {
            S16_CHECK(trees[i].validate_topology());
            S16_CHECK(trees[i].num_nodes == budget / n + (i < budget % n));
        }
        if (n == 24u) {
            // A 0.55 gain fails the immediate 0.596 hurdle. The lower slopes
            // after 32 and 64 make the 128-row prefix optimal.
            trees = original;
            for (auto& scores : survival) scores.fill(0.55f);
            S16_CHECK(cost.batch_survival_hurdle(n, float(n)) > 0.55f);
            S16_CHECK(trim_decode_batch(trees, survival, budget, cost) == 128u);
        }
        if (n != 4u) continue;
        trees = original;
        survival[1].fill(0.03f);
        survival[2].fill(0.03f);
        survival[2][1] = 0.96f;
        S16_CHECK(trim_decode_batch(trees, survival, budget, cost) == 19u);
        S16_CHECK(trees[0].num_nodes == 8u && trees[1].num_nodes == 1u);
        S16_CHECK(trees[2].num_nodes == 2u && trees[3].num_nodes == 8u);
        trees = original;
        for (auto& scores : survival) scores.fill(0.16f);
        S16_CHECK(trim_decode_batch(trees, survival, budget, cost, 64.0f) == budget);
        trees = original;
        S16_CHECK(trim_decode_batch(trees, survival, budget, cost) == n);
        S16_CHECK(!trim_decode_batch(trees, survival, n - 1u, cost));
    }
}

void test_sp16_threshold_frozen_at_init() {
    ScopedSetting threshold("S16_SP16_MIN_ROWS", nullptr);
    ScopedSetting profile("S16_PROFILE", "0");
    S16_CHECK(s16::engine::SchedulerConfig::from_env().sp16_min_rows == 64u);
    const auto run = [&](uint32_t initial, const char* changed) {
        threshold.set(std::to_string(initial).c_str());
        s16_init_cfg_t cfg{};
        cfg.abi_version = S16_ABI_VERSION;
        cfg.struct_size = sizeof(cfg);
        cfg.world_size = cfg.ep_size = 16u;
        cfg.moe_tp_size = cfg.max_slots = cfg.max_tree_nodes = 1u;
        cfg.kv_pool_tokens = 512u;
        cfg.init_flags = S16_INIT_FLAG_CPU_BACKEND | S16_INIT_FLAG_MICRO_16RANK | S16_INIT_FLAG_SIM_FABRIC;
        s16_engine_t* eng = nullptr;
        S16_CHECK(s16_engine_create(&cfg, &eng) == S16_OK && eng);
        threshold.set(changed);
        S16_CHECK(eng->scheduler_config.sp16_min_rows == initial && !eng->scheduler_config.profile);

        const std::vector<int32_t> prompt(16u, 42);
        s16_submit_opts_t opts{};
        opts.request_id = 1u;
        opts.max_new_tokens = 2u;
        opts.req_flags = S16_REQ_FLAG_IGNORE_EOS | S16_REQ_FLAG_NO_PREFIX_CACHE;
        S16_CHECK(s16_engine_submit(eng, prompt.data(), prompt.size(), &opts) == S16_OK);
        s16_step_token_t token{};
        uint32_t n = 0u;
        const auto before = eng->rdma_seq;
        S16_CHECK(s16_engine_step(eng, &token, 1u, &n) == S16_OK && n == 1u);
        const auto collectives = eng->rdma_seq - before;
        s16_engine_destroy(eng);
        return collectives;
    };
    // SP16 dispatch, combine and gather replace one all-reduce per MoE layer.
    // A live environment read would reverse these two paths.
    const auto sp16 = run(16u, "512");
    const auto replicated = run(17u, "1");
    const auto model = S16ModelConfig::micro_16rank();
    S16_CHECK(sp16 == replicated + 2u * (model.num_hidden_layers - model.first_k_dense_replace));
}

void test_scheduler_config_and_limits() {
    using namespace s16::engine;
    ScopedSetting cap("S16_DECODE_SLOT_CAP", nullptr), exact("S16_DECODE_EXACT_ROWS", nullptr);
    ScopedSetting bypass("S16_PER_SLOT_LEXICAL_BYPASS", nullptr), fair("S16_PREFILL_FAIR_SCHED", nullptr);
    const auto defaults = SchedulerConfig::from_env();
    S16_CHECK(defaults.decode.slot_cap == 0u && defaults.exact_rows &&
              defaults.per_slot_lexical_bypass && defaults.fair_prefill);
    for (const char* value : {"auto", "", "0", "-1", "+1", "01", " 8", "8x", "abc", "25", "999999999999999999999"}) {
        cap.set(value);
        S16_CHECK(SchedulerConfig::from_env().decode.slot_cap == 0u);
    }
    for (uint32_t width = 1u; width <= 24u; ++width) {
        cap.set(std::to_string(width).c_str());
        S16_CHECK(SchedulerConfig::from_env().decode.slot_cap == width);
    }
    for (const char* value : {"0", "1"}) {
        exact.set(value);
        bypass.set(value);
        fair.set(value);
        const auto cfg = SchedulerConfig::from_env();
        const bool enabled = *value == '1';
        S16_CHECK(cfg.exact_rows == enabled && cfg.per_slot_lexical_bypass == enabled && cfg.fair_prefill == enabled);
    }
    ScopedSetting b8("S16_DECODE_BUDGET_8", "-1"), b16("S16_DECODE_BUDGET_16", "9999");
    ScopedSetting b32("S16_DECODE_BUDGET_32", "33bad");
    exact.set("yes");
    const auto config = SchedulerConfig::from_env();
    S16_CHECK(config.decode.budget_8 == 8u && config.decode.budget_16 == 256u);
    S16_CHECK(config.decode.budget_32 == 128u && !config.exact_rows);
    cap.set("7");
    b8.set("43");
    exact.set("1");

    s16_init_cfg_t cfg{};
    cfg.abi_version = S16_ABI_VERSION;
    cfg.struct_size = sizeof(cfg);
    cfg.world_size = cfg.ep_size = cfg.moe_tp_size = 1u;
    cfg.max_slots = 8u;
    cfg.max_tree_nodes = 16u;
    cfg.kv_pool_tokens = 1024u;
    cfg.init_flags = S16_INIT_FLAG_CPU_BACKEND | S16_INIT_FLAG_MICRO_16RANK;
    s16_engine_t* eng = nullptr;
    S16_CHECK(s16_engine_create(&cfg, &eng) == S16_OK && eng);
    b8.set("8"); // Settings are fixed at creation.
    exact.set("0");
    std::vector<int32_t> prompt(63u, 7);
    for (int32_t i = 0; i < 7; ++i) prompt[i] = prompt[56 + i] = 20 + i;
    for (uint32_t i = 0; i < cfg.max_slots; ++i) {
        s16_submit_opts_t opts{};
        opts.request_id = i + 1u;
        opts.max_new_tokens = i == 7 ? 2u : 24u;
        opts.max_spec_tree_nodes = i == 6 ? 3u : 0u;
        opts.req_flags = S16_REQ_FLAG_SPEC_TREE | S16_REQ_FLAG_IGNORE_EOS | S16_REQ_FLAG_NO_PREFIX_CACHE;
        S16_CHECK(s16_engine_submit(eng, prompt.data(), prompt.size(), &opts) == S16_OK);
        auto& sl = eng->slots[i];
        sl.has_grammar = true;
        sl.grammar_allowed_vocab.resize(eng->model_cfg.vocab_size);
        sl.grammar_allowed_vocab[7] = 1u;
    }
    s16_step_token_t out[64]{};
    uint32_t n = 0;
    S16_CHECK(s16_engine_step(eng, out, 64u, &n) == S16_OK && n == 8u);
    S16_CHECK(s16_engine_step(eng, out, 64u, &n) == S16_OK && n == 43u);
    for (uint32_t i = 0; i < n; ++i) {
        S16_CHECK(out[i].draft_tree_size <= 7u);
        if (out[i].slot == 6) S16_CHECK(out[i].draft_tree_size <= 3u);
        if (out[i].slot == 7) S16_CHECK(out[i].draft_tree_size == 1u);
    }
    S16_CHECK(s16_engine_step(eng, out, 35u, &n) == S16_OK && n == 35u);
    s16_engine_destroy(eng);
}

void test_forked_dsa_crossover_and_compaction() {
    using namespace s16;
    s16_init_cfg_t cfg{};
    cfg.abi_version = S16_ABI_VERSION;
    cfg.struct_size = sizeof(cfg);
    cfg.world_size = cfg.ep_size = cfg.moe_tp_size = 1u;
    cfg.max_slots = 2u;
    cfg.max_tree_nodes = 24u;
    cfg.max_model_len = 4096u;
    cfg.kv_pool_tokens = 8192u;
    cfg.init_flags = S16_INIT_FLAG_CPU_BACKEND | S16_INIT_FLAG_MICRO_16RANK | S16_INIT_FLAG_DSPARK;
    s16_engine_t* eng = nullptr;
    S16_CHECK(s16_engine_create(&cfg, &eng) == S16_OK && eng);
    // Use the production DSA threshold with small model dimensions. Start
    // both slots from identical zero-valued KV and recurrent states to avoid
    // a quadratic prefill and to exercise deterministic ties at the cutoff.
    constexpr int32_t base = 2047;
    auto& model = eng->model_cfg;
    model.max_position_embeddings = cfg.max_model_len;
    model.dsa_index_topk = 2048u;
    auto& kv = eng->kv_kda;
    for (uint32_t slot = 0; slot < 2u; ++slot) {
        S16_CHECK(kv.ensure_slot_pages_for_pos(slot, base - 1));
        kv.slot_seq_lens[slot] = base;
    }
    WireTreeCmd tree{};
    tree.base_pos = base;
    tree.num_nodes = 24u;
    tree.nodes[0] = {11, -1, 0u, 1.f, 1.f};
    for (uint16_t i = 1; i < tree.num_nodes; ++i)
        tree.nodes[i] = {11 + i, 0, 1u, 0.05f, 0.05f};
    // Include gaps crossing the physical page and the 16th row, and
    // re-use a source row as a later destination during compaction.
    constexpr uint16_t path[] = {0, 2, 15, 16, 23};
    for (uint16_t i = 1; i < std::size(path); ++i) {
        tree.nodes[path[i]].parent_idx = path[i - 1u];
        tree.nodes[path[i]].depth = i;
    }
    S16_CHECK(tree.validate_topology());
    auto verify_commit = [&](const WireTreeCmd& t, uint16_t leaf) {
        S16_CHECK(engine::cluster_bcast_tree_verify(eng, &t, 1u, true));
        CoalescedTruncateItem item{};
        item.slot = t.slot;
        item.accepted_tree_leaf = leaf;
        item.flags = kTruncFlagReplayDeltaLog;
        item.committed_count = t.nodes[leaf].depth + 1;
        item.new_seq_len = t.base_pos + item.committed_count;
        kv.commit_tree_truncation(model, 1u, item, &t);
        S16_CHECK(kv.slot_seq_lens[t.slot] == static_cast<uint32_t>(item.new_seq_len));
    };
    verify_commit(tree, path[std::size(path) - 1u]);
    const auto packed = eng->last_fwd;
    WireTreeCmd single{};
    single.slot = 1;
    single.num_nodes = 1u;
    const size_t taps = model.dspark_fusion_in_dim();
    for (uint32_t i = 0; i < std::size(path); ++i) {
        single.base_pos = base + i;
        single.nodes[0] = {tree.nodes[path[i]].token_id, -1, 0u, 1.f, 1.f};
        verify_commit(single, 0u);
        const auto& serial = eng->last_fwd;
        S16_CHECK(!std::memcmp(serial.full_logits_f32.data(),
            packed.full_logits_f32.data() + path[i] * model.vocab_size, model.vocab_size * sizeof(float)));
        S16_CHECK(!std::memcmp(serial.dspark_row_taps.data(),
            packed.dspark_row_taps.data() + path[i] * taps, taps * sizeof(bf16_t)));
        const uint32_t pos = base + i;
        for (uint32_t layer = 0u; layer < model.num_mla_layers; ++layer) {
            auto entry = [&](uint32_t slot) {
                const auto page = kv.slot_page_tables[slot][pos / kKvPageTokens];
                return (page * model.num_mla_layers + layer) * kKvPageTokens + pos % kKvPageTokens;
            };
            S16_CHECK(!std::memcmp(&kv.mla_pages[entry(0)], &kv.mla_pages[entry(1)], sizeof(MlaFp8TokenEntry)));
            S16_CHECK(!std::memcmp(&kv.dsa_pages[entry(0)], &kv.dsa_pages[entry(1)], sizeof(DsaIndexKTokenEntry)));
        }
    }
    S16_CHECK(kv.slot_seq_lens[0] == kv.slot_seq_lens[1]);
    S16_CHECK(kv.slot_kda_ssm[0] == kv.slot_kda_ssm[1] && kv.slot_kda_conv[0] == kv.slot_kda_conv[1]);
    s16_engine_destroy(eng);
}

void test_recent_tail_penalty_seed() {
    s16_engine_t eng{};
    eng.model_cfg = S16ModelConfig::kimi_k31_pro();
    eng.init_cfg.world_size = 1u;
    eng.init_cfg.max_model_len = 1024u;
    eng.slots.resize(1u);
    s16::gpu_engine::init_kv_kda_metadata_only_for_gpu(
        eng.kv_kda, eng.model_cfg, eng.topo, 0u, 1u, 1u, 1024u);

    std::vector<int32_t> prompt = {7, 8, S16_TOK_BOS, S16_TOK_LEGACY_EOS, S16_TOK_EOS,
        S16_TOK_XTML_OPEN, S16_TOK_XTML_CLOSE, S16_TOK_XTML_SEP, S16_TOK_MEDIA_BEGIN,
        S16_TOK_MEDIA_CONTENT, S16_TOK_MEDIA_PAD, S16_TOK_MEDIA_END};
    prompt.resize(513u, 23);  // 7 is outside the window. Repeated 23 receives a single penalty.
    s16_submit_opts_t opts{};
    opts.request_id = 1u;
    opts.max_new_tokens = 4u;
    opts.req_flags = S16_REQ_FLAG_NO_PREFIX_CACHE | S16_REQ_FLAG_PENALIZE_RECENT_TAIL;
    S16_CHECK(s16_engine_submit(&eng, prompt.data(), prompt.size(), &opts) == S16_OK);
    std::vector<uint32_t> expected(eng.model_cfg.vocab_size);
    expected[8] = expected[23] = 1u;
    S16_CHECK(eng.slots[0].generated_tok_counts == expected);
    S16_CHECK(s16_engine_cancel(&eng, opts.request_id) == S16_OK);

    opts.req_flags = S16_REQ_FLAG_NO_PREFIX_CACHE;
    S16_CHECK(s16_engine_submit(&eng, prompt.data(), prompt.size(), &opts) == S16_OK);
    expected[8] = expected[23] = 0u;
    S16_CHECK(eng.slots[0].generated_tok_counts == expected);
    S16_CHECK(s16_engine_cancel(&eng, opts.request_id) == S16_OK);
}

void test_initial_think_token() {
    ScopedSetting allow_empty("S16_ALLOW_EMPTY_THINK", nullptr);
    s16_init_cfg_t cfg{};
    cfg.abi_version = S16_ABI_VERSION;
    cfg.struct_size = sizeof(cfg);
    cfg.world_size = cfg.ep_size = cfg.moe_tp_size = cfg.max_slots = cfg.max_tree_nodes = 1u;
    cfg.kv_pool_tokens = 256u;
    cfg.init_flags = S16_INIT_FLAG_CPU_BACKEND | S16_INIT_FLAG_MICRO_16RANK;
    for (bool opt_out : {false, true}) {
        if (opt_out) allow_empty.set("1");
        s16_engine_t* eng = nullptr;
        S16_CHECK(s16_engine_create(&cfg, &eng) == S16_OK && eng);
        const auto& model = eng->model_cfg;
        const int32_t close = model.xtml_close_token_id;
        const int32_t prompt[] = {model.xtml_open_token_id, 't', 'h', 'i', 'n', 'k', model.xtml_sep_token_id};
        s16_submit_opts_t opts{};
        opts.req_flags = S16_REQ_FLAG_THINKING_ON | S16_REQ_FLAG_NO_PREFIX_CACHE | S16_REQ_FLAG_IGNORE_EOS;
        opts.max_new_tokens = 3u;
        auto submit = [&] {
            ++opts.request_id;
            S16_CHECK(s16_engine_submit(eng, prompt, std::size(prompt), &opts) == S16_OK);
        };
        auto step = [&] {
            s16_step_token_t out{};
            uint32_t n = 0u;
            S16_CHECK(s16_engine_step(eng, &out, 1u, &n) == S16_OK && n == 1u);
            return out.token_id;
        };
        auto cancel = [&] { S16_CHECK(s16_engine_cancel(eng, opts.request_id) == S16_OK); };
        auto only_close = [&] {
            auto& sl = eng->slots[0];
            sl.has_grammar = true;
            sl.grammar_allowed_vocab.assign(model.vocab_size, 0u);
            sl.grammar_allowed_vocab[close] = 1u;
        };

        // Move the winning LM head row to <|close|> so the unfiltered
        // greedy path will deterministically produce an empty thought.
        submit();
        const int32_t winner = step();
        cancel();
        auto& head = eng->weights.lm_head_vocab_shard;
        auto win = head.begin() + winner * model.hidden_size;
        if (winner != close)
            std::swap_ranges(win, win + model.hidden_size, head.begin() + close * model.hidden_size);
        eng->weights.build_certified_lm_head(model);

        opts.thinking_effort = 3u;
        submit();
        S16_CHECK((step() == close) == opt_out);
        S16_CHECK(eng->last_fwd.certified_argmax_ids.back() == close);
        if (!opt_out) {
            only_close();
            S16_CHECK(step() == close);  // Token 1 may close normally.
        }
        cancel();
        if (!opt_out) {
            submit();
            only_close();
            S16_CHECK(step() == close);  // Never suppress the last legal token.
            cancel();
            opts.max_new_tokens = 2u;
            submit();
            S16_CHECK(step() == close);
            cancel();
            opts.max_new_tokens = 3u;
            opts.thinking_effort = 1u;
            submit();
            S16_CHECK(step() == close);
            cancel();
            opts.thinking_effort = 4u;
            opts.temperature = 0.7f;
            opts.top_p = 0.00001f;
            opts.req_flags |= S16_REQ_FLAG_GRAMMAR_ACTIVE;
            submit();
            S16_CHECK(eng->vocab_table.is_valid_ordinary_token(step()));
            cancel();
        }
        s16_engine_destroy(eng);
    }
}

void test_tree_penalty_bit_exact() {
    using namespace s16;
    // The draft repeats an already-counted token. Rounding the base and
    // draft penalties separately used to differ from the one-row result.
    WireTreeCmd t{}, verify{};
    t.num_nodes = 4u;
    t.nodes[0] = {0, -1, 0u, 1.0f, 1.0f};
    t.nodes[1] = {1, 0, 1u, 0.5f, 0.5f};
    t.nodes[2] = {2, 0, 1u, 0.5f, 0.5f};
    t.nodes[3] = {1, 1, 2u, 1.0f, 1.0f};
    const uint32_t counts[][3] = {{1, 1, 0}, {1, 2, 0}, {1, 1, 1}, {1, 3, 0}};
    auto transform = [&](const WireTreeCmd& tree, const uint32_t* histogram, float* logits) {
        engine::prepare_penalized_filtered_tree_logits(
            tree, histogram, 3u, 0.0f, -1, 1.0f, 0.3f, 0.2f, nullptr, logits, verify);
    };
    float packed[12];
    std::fill_n(packed, 12, 0.7f);
    transform(t, counts[0], packed);
    t.num_nodes = 1u;
    for (uint32_t i = 0u; i < 4u; ++i) {
        float serial[] = {0.7f, 0.7f, 0.7f};
        transform(t, counts[i], serial);
        S16_CHECK(!std::memcmp(packed + i * 3u, serial, sizeof(serial)));
    }
}

void test_lexical_first_draft_bypass() {
    using namespace s16;
    ScopedSetting toggle("S16_PER_SLOT_LEXICAL_BYPASS", "0");
    s16_init_cfg_t cfg{};
    cfg.abi_version = S16_ABI_VERSION;
    cfg.struct_size = sizeof(cfg);
    cfg.world_size = cfg.ep_size = cfg.moe_tp_size = 1u;
    cfg.max_slots = 2u;
    cfg.max_tree_nodes = 8u;
    cfg.kv_pool_tokens = 384u; // Two slots, each with 63 prompt + 96 generation tokens.
    cfg.init_flags = S16_INIT_FLAG_CPU_BACKEND | S16_INIT_FLAG_MICRO_16RANK | S16_INIT_FLAG_DSPARK;
    s16_engine_t* eng = nullptr;
    S16_CHECK(s16_engine_create(&cfg, &eng) == S16_OK && eng);
    // Force an exact seven-token continuation through a static grammar.
    // Position 63 is the first anchor. The accepted path crosses a KV page.
    std::vector<int32_t> prompt(63u, 7);
    for (int32_t i = 0; i < 7; ++i) prompt[i] = prompt[56 + i] = 20 + i;
    for (uint32_t i = 0; i < 2; ++i) {
        s16_submit_opts_t opts{};
        opts.request_id = 200u + i;
        opts.max_new_tokens = 96u;
        opts.temperature = 0.7f;
        opts.seed = 42u;
        opts.req_flags = S16_REQ_FLAG_IGNORE_EOS | S16_REQ_FLAG_NO_PREFIX_CACHE | S16_REQ_FLAG_RETURN_LOGPROBS;
        S16_CHECK(s16_engine_submit(eng, prompt.data(), 63u, &opts) == S16_OK);
        auto& sl = eng->slots[i];
        sl.has_grammar = true;
        sl.grammar_allowed_vocab.resize(eng->model_cfg.vocab_size);
        sl.grammar_allowed_vocab[7] = 1u;
    }
    s16_step_token_t out[16]{};
    uint32_t n = 0;
    S16_CHECK(s16_engine_step(eng, out, 16u, &n) == S16_OK && n == 2u);
    // Only one token is allowed, so filtered logprobs would be exactly zero.
    for (uint32_t i = 0; i < n; ++i) S16_CHECK(out[i].logprob < 0.0f);
    // Verify each source suffices independently.
    eng->slots[0].sam_index.reset();
    eng->slots[1].prompt_lookup.reset();
    const auto start = eng->ctrl_seq;
    S16_CHECK(s16_engine_step(eng, out, 16u, &n) == S16_OK && n == 16u);
    S16_CHECK(eng->ctrl_seq == start + 1u); // verify only
    int32_t emitted[2]{};
    for (uint32_t i = 0u; i < n; ++i) {
        S16_CHECK(out[i].slot == 0 || out[i].slot == 1);
        S16_CHECK(out[i].token_id == 7 && out[i].seq_pos == 64 + emitted[out[i].slot]);
        S16_CHECK(out[i].logprob < 0.0f);
        S16_CHECK(out[i].draft_tree_size > 1u && out[i].accepted_in_step == out[i].draft_tree_size);
        ++emitted[out[i].slot];
    }
    for (const auto& slot : eng->slots) {
        const auto rows = static_cast<uint32_t>(emitted[slot.slot_idx]);
        S16_CHECK(slot.generated_tokens == rows + 1u && slot.step_counter == rows + 1u);
        S16_CHECK(slot.dspark_pending_rows == rows);
    }
    for (const auto& pending : eng->pending_truncates) {
        S16_CHECK(pending.tree.philox_step == 1u);
        S16_CHECK(pending.item.new_seq_len == 63 + emitted[pending.tree.slot]);
    }
    // At the pending-tap limit the whole batch must draft even if both
    // slots have a complete literal hit. CPU drafts send one command per slot.
    for (auto& slot : eng->slots) {
        slot.sam_index.reset();
        slot.sam_index.extend_span(slot.tokens.data(), slot.tokens.size());
        slot.dspark_pending_rows = kMaxWireTreeNodes - cfg.max_tree_nodes + 1u;
    }
    const auto pressure = eng->ctrl_seq;
    S16_CHECK(s16_engine_step(eng, out, 16u, &n) == S16_OK);
    S16_CHECK(eng->ctrl_seq == pressure + 3u);
    for (const auto& slot : eng->slots) {
        S16_CHECK(slot.dspark_pending_rows > 0u && slot.dspark_pending_rows <= cfg.max_tree_nodes);
        S16_CHECK(slot.prev_lexical_accepted == 0u);
        S16_CHECK(slot.step_counter == slot.generated_tokens);
    }
    // No complete copy in one slot. Draft for both again.
    eng->slots[1].sam_index.reset();
    eng->slots[1].prompt_lookup.reset();
    const auto mixed = eng->ctrl_seq;
    S16_CHECK(s16_engine_step(eng, out, 16u, &n) == S16_OK);
    S16_CHECK(eng->ctrl_seq == mixed + 3u);
    S16_CHECK(s16_engine_idle_tick(eng, 100u) == S16_OK);
    for (const auto& slot : eng->slots) {
        S16_CHECK(eng->kv_kda.slot_seq_lens[slot.slot_idx] + 1u == slot.tokens.size());
        S16_CHECK(slot.step_counter == slot.generated_tokens);
    }
    s16_engine_destroy(eng);

    // A fresh slot has a long literal hit. Only the next step can use the
    // full 24 rows. Replacing the grammar then forces a miss and resets it.
    cfg.max_slots = 1u;
    cfg.max_tree_nodes = 24u;
    S16_CHECK(s16_engine_create(&cfg, &eng) == S16_OK && eng);
    s16_submit_opts_t opts{};
    opts.request_id = 301u;
    opts.max_new_tokens = 96u;
    opts.req_flags = S16_REQ_FLAG_IGNORE_EOS | S16_REQ_FLAG_NO_PREFIX_CACHE;
    S16_CHECK(s16_engine_submit(eng, prompt.data(), 63u, &opts) == S16_OK);
    auto& slot = eng->slots[0];
    slot.has_grammar = true;
    slot.grammar_allowed_vocab.resize(eng->model_cfg.vocab_size);
    slot.grammar_allowed_vocab[7] = 1u;
    s16_step_token_t burst[24]{};
    S16_CHECK(s16_engine_step(eng, burst, 24u, &n) == S16_OK && n == 1u);
    const auto first = eng->ctrl_seq;
    S16_CHECK(s16_engine_step(eng, burst, 24u, &n) == S16_OK && n == 8u);
    S16_CHECK(eng->ctrl_seq == first + 1u && slot.prev_lexical_accepted == 8u);
    S16_CHECK(s16_engine_step(eng, burst, 24u, &n) == S16_OK && n >= 17u && n <= 24u);
    S16_CHECK(eng->ctrl_seq == first + 2u && slot.prev_lexical_accepted == n);
    slot.grammar_allowed_vocab[7] = 0u;
    slot.grammar_allowed_vocab[8] = 1u;
    S16_CHECK(s16_engine_step(eng, burst, 24u, &n) == S16_OK);
    S16_CHECK(slot.prev_lexical_accepted < 5u);
    s16_engine_destroy(eng);
}

void test_per_slot_lexical_parity() {
    using namespace s16;
    ScopedSetting toggle("S16_PER_SLOT_LEXICAL_BYPASS", nullptr);
    auto run = [](uint32_t width) {
        s16_init_cfg_t cfg{};
        cfg.abi_version = S16_ABI_VERSION;
        cfg.struct_size = sizeof(cfg);
        cfg.world_size = cfg.ep_size = cfg.moe_tp_size = 1u;
        cfg.max_slots = 3u;
        cfg.max_tree_nodes = width;
        cfg.kv_pool_tokens = 384u;
        cfg.init_flags = S16_INIT_FLAG_CPU_BACKEND | S16_INIT_FLAG_MICRO_16RANK | S16_INIT_FLAG_DSPARK;
        s16_engine_t* eng = nullptr;
        S16_CHECK(s16_engine_create(&cfg, &eng) == S16_OK && eng);
        std::vector<int32_t> prompt(63u, 7);
        for (int32_t i = 0; i < 7; ++i) prompt[i] = prompt[56 + i] = 20 + i;
        for (uint32_t i = 0; i < 3u; ++i) {
            s16_submit_opts_t opts{};
            opts.request_id = i + 1u;
            opts.max_new_tokens = 18u;
            opts.temperature = 0.7f;
            opts.seed = 0x100000029ULL + i;
            opts.req_flags = S16_REQ_FLAG_IGNORE_EOS | S16_REQ_FLAG_NO_PREFIX_CACHE;
            S16_CHECK(s16_engine_submit(eng, prompt.data(), i == 1 ? 4u : 63u, &opts) == S16_OK);
            if (i == 1) continue; // Independent, unconstrained stochastic stream.
            auto& sl = eng->slots[i];
            sl.has_grammar = true;
            sl.grammar_allowed_vocab.resize(eng->model_cfg.vocab_size);
            sl.grammar_allowed_vocab[7] = 1u;
        }
        std::array<std::vector<int32_t>, 3> tokens;
        for (uint32_t step = 0; eng->metrics.active_slots; ++step) {
            if (step == 1u && width > 1u) {
                // Same lexical match in slots 0 and 2. Only the first fits.
                eng->slots[0].dspark_pending_rows = 24u;
                eng->slots[2].dspark_pending_rows = 25u;
            }
            const auto before = eng->ctrl_seq;
            s16_step_token_t out[24]{};
            uint32_t n = 0;
            S16_CHECK(s16_engine_step(eng, out, 24u, &n) == S16_OK && n);
            for (uint32_t i = 0; i < n; ++i) tokens[out[i].slot].push_back(out[i].token_id);
            if (step == 1u && width > 1u) {
                S16_CHECK(eng->ctrl_seq == before + 3u); // Two CPU drafts and one verify.
                const auto& copy = eng->slots[0];
                S16_CHECK(copy.prev_lexical_accepted == 8u && copy.dspark_pending_rows == 32u);
                for (size_t i : {1u, 2u}) {
                    const auto& sl = eng->slots[i];
                    S16_CHECK(!sl.prev_lexical_accepted && sl.dspark_pending_rows == tokens[i].size() - 1u);
                }
                for (const auto& pending : eng->pending_truncates) S16_CHECK(pending.tree.philox_step == 1u);
            }
        }
        for (const auto& stream : tokens) S16_CHECK(stream.size() == 18u);
        s16_engine_destroy(eng);
        return tokens;
    };
    S16_CHECK(run(8u) == run(1u));
}

void test_dspark_gumbel_engine_parity() {
    using namespace s16;
    constexpr auto toggle = "S16_DSPARK_GUMBEL_DRAFT";
    const char* saved = std::getenv(toggle);
    const std::string old = saved ? saved : "";
    auto generate = [&](uint32_t width, const char* value) {
        S16_CHECK((value ? ::setenv(toggle, value, 1) : ::unsetenv(toggle)) == 0);
        s16_init_cfg_t cfg{};
        cfg.abi_version = S16_ABI_VERSION;
        cfg.struct_size = sizeof(cfg);
        cfg.world_size = cfg.ep_size = cfg.moe_tp_size = cfg.max_slots = 1u;
        cfg.max_tree_nodes = width;
        cfg.kv_pool_tokens = 256u;
        cfg.init_flags = S16_INIT_FLAG_CPU_BACKEND | S16_INIT_FLAG_MICRO_16RANK | S16_INIT_FLAG_DSPARK;
        s16_engine_t* eng = nullptr;
        S16_CHECK(s16_engine_create(&cfg, &eng) == S16_OK && eng);

        // Uniform target and proposal logits make acceptance depend on
        // sharing the exact seed, stream and absolute position.
        auto& head = eng->weights.lm_head_vocab_shard;
        auto& draft = eng->weights.dspark;
        const auto zero = bf16_t::from_float(0.0f);
        std::fill(head.begin(), head.end(), zero);
        eng->weights.build_certified_lm_head(eng->model_cfg);
        std::fill(draft.markov_w2_vocab.begin(), draft.markov_w2_vocab.end(), zero);
        std::fill(draft.conf_proj_weight.begin(), draft.conf_proj_weight.end(), zero);
        draft.conf_proj_bias = bf16_t::from_float(10.0f);

        const int32_t prompt[] = {51, 14, 33, 19};
        s16_submit_opts_t opts{};
        opts.request_id = 123u;
        opts.seed = 0x100000029ULL;
        opts.temperature = 0.75f;
        opts.top_p = 1.0f;
        opts.max_new_tokens = 24u;
        opts.req_flags = S16_REQ_FLAG_IGNORE_EOS | S16_REQ_FLAG_NO_PREFIX_CACHE;
        S16_CHECK(s16_engine_submit(eng, prompt, 4u, &opts) == S16_OK);
        std::vector<int32_t> tokens;
        uint32_t steps = 0;
        while (tokens.size() < opts.max_new_tokens) {
            s16_step_token_t out[24]{};
            uint32_t n = 0;
            S16_CHECK(s16_engine_step(eng, out, 24u, &n) == S16_OK && n && n <= width);
            for (uint32_t i = 0; i < n; ++i) tokens.push_back(out[i].token_id);
            ++steps;
        }
        S16_CHECK(tokens.size() == opts.max_new_tokens);
        S16_CHECK((eng->metrics.draft_tokens_total != 0) == (width > 1u));
        s16_engine_destroy(eng);
        return std::make_pair(tokens, steps);
    };
    const auto serial = generate(1u, nullptr);
    const auto disabled = generate(24u, "0");
    const auto enabled = generate(24u, "1");
    const auto default_mode = generate(24u, nullptr);
    S16_CHECK(serial.first == disabled.first && serial.first == enabled.first &&
              serial.first == default_mode.first);
    S16_CHECK(enabled.second < disabled.second && default_mode.second < disabled.second);
    S16_CHECK((saved ? ::setenv(toggle, old.c_str(), 1) : ::unsetenv(toggle)) == 0);
}

void test_dspark_continuation_lockstep() {
    using namespace s16;
    constexpr auto setting = "S16_DSPARK_MAX_BLOCKS";
    const char* saved = std::getenv(setting);
    const std::string old = saved ? saved : "";
    auto run = [&](uint32_t width, const char* blocks, bool confident, uint32_t expected_blocks,
                   float temperature = 1.0f) {
        S16_CHECK((blocks ? ::setenv(setting, blocks, 1) : ::unsetenv(setting)) == 0);
        s16_init_cfg_t cfg{};
        cfg.abi_version = S16_ABI_VERSION;
        cfg.struct_size = sizeof(cfg);
        cfg.world_size = cfg.ep_size = 16u;
        cfg.moe_tp_size = cfg.max_slots = 1u;
        cfg.max_tree_nodes = width;
        cfg.kv_pool_tokens = 256u;
        cfg.init_flags = S16_INIT_FLAG_CPU_BACKEND | S16_INIT_FLAG_MICRO_16RANK |
                         S16_INIT_FLAG_DSPARK | S16_INIT_FLAG_SIM_FABRIC;
        s16_engine_t* eng = nullptr;
        S16_CHECK(s16_engine_create(&cfg, &eng) == S16_OK && eng && eng->owned_workers.size() == 15u);

        // Synthesize an unambiguous Markov projection on all 16 shards.
        // Only the confidence head changes between the strong and weak runs.
        auto set_draft = [&](s16_engine_t* rank) {
            auto& w = rank->weights.dspark;
            const auto zero = bf16_t::from_float(0.0f);
            std::fill(w.markov_w1_vocab.begin(), w.markov_w1_vocab.end(), bf16_t::from_float(1.0f));
            std::fill(w.markov_w2_vocab.begin(), w.markov_w2_vocab.end(), zero);
            if (rank->init_cfg.rank == 0u)
                w.markov_w2_vocab[7u * rank->model_cfg.dspark_markov_rank] = bf16_t::from_float(256.0f);
            std::fill(w.conf_proj_weight.begin(), w.conf_proj_weight.end(), zero);
            w.conf_proj_bias = bf16_t::from_float(confident ? 10.0f : -2.0f);
        };
        if (width > 1u) {
            set_draft(eng);
            for (auto* worker : eng->owned_workers) set_draft(worker);
        }
        std::vector<int32_t> prompt(49u);
        for (uint32_t i = 0; i < prompt.size(); ++i) prompt[i] = 100 + i;
        s16_submit_opts_t opts{};
        opts.request_id = 19u;
        opts.max_new_tokens = 64u;
        opts.temperature = temperature;
        opts.top_p = 0.95f;
        opts.seed = 77u;
        opts.req_flags = S16_REQ_FLAG_IGNORE_EOS | S16_REQ_FLAG_NO_PREFIX_CACHE;
        S16_CHECK(s16_engine_submit(eng, prompt.data(), prompt.size(), &opts) == S16_OK);
        auto& slot = eng->slots[0];
        slot.has_grammar = slot.grammar_armed = true;
        slot.grammar_allowed_vocab.assign(eng->model_cfg.vocab_size, 0u);
        slot.grammar_allowed_vocab[7] = 1u;

        s16_step_token_t out[24]{};
        uint32_t n = 0u;
        S16_CHECK(s16_engine_step(eng, out, 24u, &n) == S16_OK && n == 1u);
        const auto before = eng->ctrl_seq;
        S16_CHECK(s16_engine_step(eng, out, 24u, &n) == S16_OK);
        S16_CHECK(eng->ctrl_seq == before + expected_blocks + 1u); // draft commands plus one verify
        if (confident) S16_CHECK(n == 1u + expected_blocks * S16_DSPARK_BLOCK_SIZE);
        else S16_CHECK(n > 1u && n < 1u + S16_DSPARK_BLOCK_SIZE);
        for (uint32_t i = 0; i < n; ++i)
            S16_CHECK(out[i].token_id == 7 && out[i].draft_tree_size == n && out[i].seq_pos == 50 + int32_t(i));

        // Compare the accepted tokens and replayed recurrent state across a KV page.
        for (uint32_t left = 22u - n; left; left -= n)
            S16_CHECK(s16_engine_step(eng, out, left, &n) == S16_OK && n && n <= left);
        S16_CHECK(s16_engine_idle_tick(eng, 100u) == S16_OK);
        S16_CHECK(slot.tokens.size() == prompt.size() + 23u && eng->kv_kda.slot_seq_lens[0] == 71u);
        auto accepted = std::make_tuple(slot.tokens, eng->kv_kda.slot_kda_ssm[0], eng->kv_kda.slot_kda_conv[0]);
        // The first unrestricted target sample after accepting the path must
        // agree too, including the absolute-position random counter.
        slot.has_grammar = slot.grammar_armed = false;
        S16_CHECK(s16_engine_step(eng, out, 24u, &n) == S16_OK && n);
        s16_engine_destroy(eng);
        return std::make_pair(std::move(accepted), out[0].token_id);
    };
    const auto serial = run(1u, "3", true, 0u);
    S16_CHECK(run(24u, "1", true, 1u) == serial);
    S16_CHECK(run(24u, "2", true, 2u) == serial);
    S16_CHECK(run(24u, nullptr, true, 3u) == serial);
    S16_CHECK(run(24u, "3", true, 3u) == serial);
    S16_CHECK(run(24u, "3", false, 1u) == serial);
    const auto greedy = run(1u, "3", true, 0u, 0.0f);
    S16_CHECK(run(24u, "3", true, 3u, 0.0f) == greedy);
    S16_CHECK((saved ? ::setenv(setting, old.c_str(), 1) : ::unsetenv(setting)) == 0);
}

void test_runtime_mode_agreement() {
    using namespace s16;
    struct Setting { const char *name, *standard, *alternate; };
    const Setting settings[] = {
        {"S16_DSA_WAYS", "auto", "8"}, {"S16_DSA_SCORER", "q8", "legacy"},
        {"S16_DSA_K_PAGES", "16", "32"}, {"S16_DSA_TOPK_MODE", "radix11", "legacy"},
        {"S16_DSA_SCORE_ROWS", "auto", "8"}, {"S16_MLA_LONG_MODE", "auto", "owner"},
        {"S16_REG_ROUTED_GATHER", "0", "1"}, {"S16_MOE_W13_PREFETCH", "1", "0"},
        {"S16_MOE_W13_TILE", "32", "64"}, {"S16_RS16_REGISTERED_SHARD_ELEMS", "163840", "262144"},
        {"S16_RS16_SWITCH_WAVE", "auto", "4"}, {"S16_KDA_ANCESTOR_MASKS", "1", "0"},
        {"S16_SP16_MIN_ROWS", "64", "512"}, {"S16_PROFILE", "0", "1"},
        {"S16_PROFILE_ALL_RANKS", "0", "1"},
        {"S16_MOE_EP2_TP8", "1", "0"}, {"S16_PREFILL_DUAL_MB", "1", "2"},
        {"S16_PREFILL_RS_SLICES", "4", "0"}, {"S16_MOE_TILE_POLICY", "auto", "narrow"},
        {"S16_MLA_REPLICA_TOKENS", "32768", "0"},
    };
    const auto handshake = [](s16_status_t expected) {
        s16_engine_s e{};
        e.model_cfg = S16ModelConfig::micro_16rank();
        e.init_cfg.init_flags = S16_INIT_FLAG_CPU_BACKEND;
        e.init_cfg.world_size = e.init_cfg.max_slots = e.init_cfg.ep_size = e.init_cfg.moe_tp_size = 1;
        S16_CHECK(engine::cluster_init_and_handshake(&e) == expected);
        const auto agreement = e.startup_agree;
        engine::cluster_shutdown(&e);
        return agreement;
    };
    std::map<std::string, std::string> restore;
    for (const auto& setting : settings) {
        if (const char* old = std::getenv(setting.name)) restore[setting.name] = old;
        S16_CHECK(::unsetenv(setting.name) == 0);
    }
    const auto standard = RuntimeModes::from_env();
    S16_CHECK(standard == RuntimeModes{});
    const auto driver = handshake(S16_OK);
    for (const auto& setting : settings) {
        S16_CHECK(::setenv(setting.name, setting.standard, 1) == 0);
        S16_CHECK(RuntimeModes::from_env() == standard);
        S16_CHECK(::setenv(setting.name, setting.alternate, 1) == 0);
        const auto alternate = RuntimeModes::from_env();
        S16_CHECK(alternate.valid && alternate != standard);
        const auto peer = handshake(S16_OK);
        std::string reason;
        S16_CHECK(!verify_startup_agreement(driver, peer, 15, &reason));
        S16_CHECK(reason.find("runtime_env_digest") != std::string::npos);
        std::array<RuntimeModes, 16> votes{};
        votes.fill(alternate);
        S16_CHECK(agree_runtime_modes(votes));
        for (auto& vote : votes) {
            vote = standard;
            S16_CHECK(!agree_runtime_modes(votes));
            vote = alternate;
        }
        for (const char* bad : {"", "-1", "+1", " 1", "other", "512x", "32769", "18446744073709551616"}) {
            S16_CHECK(::setenv(setting.name, bad, 1) == 0);
            votes.fill(RuntimeModes::from_env());
            S16_CHECK(!votes.front().valid);
            S16_CHECK(!agree_runtime_modes(votes));
        }
        (void)handshake(S16_ERR_INVALID_ARG);
        S16_CHECK(::setenv(setting.name, setting.standard, 1) == 0);
    }
    S16_CHECK(verify_startup_agreement(driver, handshake(S16_OK), 1));
    // Vote on the exact token limit before page rounding or the UMA resource vote.
    std::array<RuntimeModes, 16> replicas{};
    S16_CHECK(::setenv("S16_MLA_REPLICA_TOKENS", "00064", 1) == 0);
    replicas.fill(RuntimeModes::from_env());
    S16_CHECK(replicas.front().mla_replica_tokens == 64u && agree_runtime_modes(replicas));
    S16_CHECK(::setenv("S16_MLA_REPLICA_TOKENS", "65", 1) == 0);
    replicas.back() = RuntimeModes::from_env();
    S16_CHECK(replicas.back().valid && !agree_runtime_modes(replicas));
    for (const auto& setting : settings) {
        const auto it = restore.find(setting.name);
        S16_CHECK((it == restore.end() ? ::unsetenv(setting.name) :
                   ::setenv(setting.name, it->second.c_str(), 1)) == 0);
    }
}

void test_gpu_startup_consensus() {
    using namespace s16;
    using namespace s16::gpu_engine;
    constexpr auto off = certified_head_sizes(false, S16_K31_VOCAB_SIZE / 16u, S16_K31_HIDDEN_SIZE);
    constexpr auto on = certified_head_sizes(true, S16_K31_VOCAB_SIZE / 16u, S16_K31_HIDDEN_SIZE);
    static_assert(!off.packed && !off.scales && !off.norms);
    static_assert(on.packed + on.scales + 2u * on.norms * sizeof(float) == 39075840u);
    S16_CHECK(!parity_probes_enabled(0, nullptr));
    S16_CHECK(!parity_probes_enabled(0, ""));
    S16_CHECK(!parity_probes_enabled(0, "0"));
    S16_CHECK(parity_probes_enabled(0, "1"));
    S16_CHECK(parity_probes_enabled(S16_INIT_FLAG_MICRO_16RANK, "0"));
    StartupAgreement driver{};
    driver.protocol_rev = kStartupProtocolRev;
    driver.max_slots = 32;
    driver.flags = kStartupFlagDsparkLoaded | kStartupFlagParityProbes;
    for (auto flag : {kStartupFlagParityProbes, kStartupFlagDsparkLoaded, kStartupFlagMarkovW1Repl,
                      kStartupFlagMoeEp2Tp8, kStartupFlagMoeEp1Tp16, kStartupFlagMxfp8Head,
                      kStartupFlagPackFailed}) {
        auto peer = driver;
        peer.flags ^= flag;
        S16_CHECK(!verify_startup_agreement(driver, peer, 15));
    }
    driver.flags |= kStartupFlagPackFailed;
    S16_CHECK(!verify_startup_agreement(driver, driver, 0));
    S16_CHECK(forward_scratch_fits(256, 256, false));
    S16_CHECK(!forward_scratch_fits(257, 256, false));
    S16_CHECK(forward_scratch_fits(4096, 256, true));

    std::array<WorkspaceVote, 16> capacities{};
    for (uint32_t i = 0; i < capacities.size(); ++i) capacities[i] = {8192u, 24u + 4u * i};
    capacities[1].prefill_rows = 4800;
    capacities[4].collective_half_bytes = 4800u * 110592u;
    capacities[15].full_logits_tile_rows = 8;
    for (uint32_t i = 0; i < capacities.size(); ++i) {
        std::rotate(capacities.begin(), capacities.begin() + 1, capacities.end());
        const auto common = agree_workspace(capacities);
        S16_CHECK(common.prefill_rows == 4800 && common.full_logits_tile_rows == 8);
        S16_CHECK(common.collective_half_bytes == 4800u * 110592u);
        std::vector<uint32_t> tile_rows;
        for (uint32_t row = 0; row < 37; row += common.full_logits_tile_rows)
            tile_rows.push_back(std::min(37u - row, common.full_logits_tile_rows));
        S16_CHECK((tile_rows == std::vector<uint32_t>{8, 8, 8, 8, 5}));
    }
    capacities[5].full_logits_tile_rows = 7;
    S16_CHECK(!agree_workspace(capacities).prefill_rows);

    std::array<ConversionVote, 16> votes{};
    votes.fill({1u, 1u, 1u});
    votes[14].ready = 0;
    bool ok = true, ready = true;
    S16_CHECK(agree_conversion(votes, ok, ready) && ok && !ready);
    // One failed target conversion vetoes fusion and fails every rank,
    // including the fifteen ranks with successful CUDA work.
    votes[14] = {1u, 0u, 1u};
    for (auto local : votes) {
        ok = local.ok;
        ready = local.ready;
        S16_CHECK(agree_conversion(votes, ok, ready) && !ok && !ready);
    }
    votes[14] = {0u, 1u, 1u};
    S16_CHECK(!agree_conversion(votes, ok, ready));
}

void test_unified_graph_budget() {
    using namespace s16::gpu_engine;
    constexpr size_t mib = 1ULL << 20;
    struct Entry { uint64_t last_use = 0; size_t pinned_bytes = 0; };
    std::map<unsigned, Entry> target, block, markov, chain;
    uint64_t clock = 0;
    auto admit = [&](auto& cache, unsigned key, size_t bytes, bool success = true) {
        return lookup_or_capture(cache, key, clock, [&](auto& graph) {
            if (!reserve_graph_bytes(bytes, target, block, markov, chain)) return false;
            graph.pinned_bytes = bytes;
            return success;
        });
    };
    S16_CHECK(admit(target, 1, 160 * mib) && admit(block, 2, 64 * mib));
    S16_CHECK(admit(markov, 3, 64 * mib) && admit(chain, 4, 32 * mib));
    S16_CHECK(pinned_graph_bytes(target, block, markov, chain) == kPinnedGraphLimit);
    S16_CHECK(admit(target, 1, 160 * mib)); // Touch target and evict the older draft block.
    S16_CHECK(admit(chain, 5, 64 * mib));
    S16_CHECK(block.empty() && target.size() == 1 && chain.size() == 2);
    S16_CHECK(!admit(target, 6, kPinnedGraphLimit + 1u) && !target.contains(6));
    S16_CHECK(!admit(target, 6, 40 * mib, false) && !target.contains(6));
    S16_CHECK(admit(target, 6, 40 * mib) && markov.empty());
    S16_CHECK(!admit(block, 7, 8 * mib, false) && !block.contains(7));
    S16_CHECK(admit(block, 7, 8 * mib));
    S16_CHECK(pinned_graph_bytes(target, block, markov, chain) <= kPinnedGraphLimit);
}

void test_verify_metadata_wire() {
    using namespace s16;
    using Meta = gpu_engine::GpuVerifyTreeSamplingMeta;
    constexpr uint32_t vocab = S16_K31_VOCAB_SIZE;
    constexpr uint32_t words = (vocab + 31u) / 32u;
    constexpr size_t budget = RdmaCtrlRingConfig::kSlotBytes - 8192u;
    static_assert(16u * words * sizeof(uint32_t) > budget);

    StartupAgreement current{};
    current.protocol_rev = kStartupProtocolRev;
    current.max_slots = 1;
    auto old = current;
    old.protocol_rev = 4;
    S16_CHECK(!verify_startup_agreement(current, old, 1));

    // Three slots, including a non-grammar slot. Masks cover dense free
    // text, sparse control tags, dead branches, raw data and previous-row
    // exceptions across an unarmed node. A new tree resets the reference.
    constexpr uint32_t ntrees = 3;
    WireTreeCmd trees[ntrees]{};
    Meta meta[ntrees];
    for (uint32_t t = 0; t < ntrees; ++t) {
        trees[t].num_nodes = t == 0 ? 32 : 16;
        auto& m = meta[t];
        m.top_k = 3 + t;
        m.return_logprobs = t % 2;
        m.frequency_penalty = 0.25f;
        m.presence_penalty = -0.5f;
        m.sparse_gen_counts = {{1, 3}, {int32_t(vocab - 1), 2}};
        if (t == 1) continue;
        m.has_grammar = 1;
        m.node_grammar_armed.assign(trees[t].num_nodes, 1);
        m.node_grammar_any_allowed.assign(trees[t].num_nodes, 1);
        m.global_grammar_bits.assign(size_t(trees[t].num_nodes) * words, UINT32_MAX);
        auto row = [&](unsigned u) { return m.global_grammar_bits.data() + size_t(u) * words; };
        for (uint32_t i = 0; i < words; ++i) row(0)[i] = 0x9e3779b9u * (i + 1);
        m.node_grammar_armed[1] = 0;
        std::copy_n(row(0), words, row(2));
        row(2)[words - 1] ^= 0xffu;
        std::copy_n(row(2), words, row(3));
        std::fill_n(row(4), words, 0u);
        m.node_grammar_any_allowed[4] = 0;
        for (unsigned u = 5; u < trees[t].num_nodes; ++u) {
            if (u % 2) std::fill_n(row(u), words, 0u);
            row(u)[u] = 1u << (u % 32);
        }
    }
    // Use a nonaligned prefix to model a coalesced truncate frame.
    std::vector<uint8_t> bytes(7, 0u);
    S16_CHECK(engine::serialize_gpu_verify_metas(trees, meta, ntrees, vocab, bytes, budget));
    S16_CHECK(bytes.size() < 3u * words * sizeof(uint32_t));
    std::vector<Meta> decoded;
    auto decode = [&](size_t cap) {
        size_t pos = 7;
        return engine::deserialize_gpu_verify_metas(bytes.data(), cap, pos, trees, ntrees, vocab, decoded);
    };
    S16_CHECK(decode(bytes.size()));
    for (unsigned t = 0; t < ntrees; ++t) {
        const auto& a = meta[t];
        const auto& b = decoded[t];
        S16_CHECK(a.top_k == b.top_k && a.has_grammar == b.has_grammar);
        S16_CHECK(a.return_logprobs == b.return_logprobs);
        S16_CHECK(a.frequency_penalty == b.frequency_penalty && a.presence_penalty == b.presence_penalty);
        S16_CHECK(a.sparse_gen_counts == b.sparse_gen_counts);
        S16_CHECK(a.node_grammar_armed == b.node_grammar_armed);
        S16_CHECK(a.node_grammar_any_allowed == b.node_grammar_any_allowed);
        S16_CHECK(a.global_grammar_bits == b.global_grammar_bits);
    }
    S16_CHECK(!decode(bytes.size() - 1));
    bytes.push_back(0);
    S16_CHECK(!decode(bytes.size()));

    // Distinct incompressible masks must fall back at the slot boundary.
    auto& big = meta[0];
    for (size_t i = 0; i < big.global_grammar_bits.size(); ++i) {
        big.global_grammar_bits[i] = static_cast<uint32_t>(i + 1u);
    }
    bytes.clear();
    S16_CHECK(!engine::serialize_gpu_verify_metas(trees, meta, 1, vocab, bytes, budget));

    // Reject corrupt sparse records: previous at row zero, index past
    // the end and duplicate index. The final two exceptions cost 12 B.
    trees[0].num_nodes = 1;
    std::fill_n(big.global_grammar_bits.data(), words, 0u);
    big.global_grammar_bits[1] = 1u;
    big.global_grammar_bits[words - 1u] = 8u;
    bytes.assign(7, 0u);
    S16_CHECK(engine::serialize_gpu_verify_metas(trees, meta, 1, vocab, bytes, budget));
    auto single = [&]() {
        size_t pos = 7;
        return engine::deserialize_gpu_verify_metas(bytes.data(), bytes.size(), pos, trees, 1, vocab, decoded);
    };
    S16_CHECK(single());
    for (const uint16_t invalid : {uint16_t(1), static_cast<uint16_t>(words)}) {
        std::memcpy(bytes.data() + bytes.size() - 6u, &invalid, sizeof(invalid));
        S16_CHECK(!single());
    }
    const uint16_t previous = 0x8000u;
    bytes.resize(bytes.size() - 12u);
    std::memcpy(bytes.data() + bytes.size() - 2u, &previous, sizeof(previous));
    S16_CHECK(!single());
}

} // namespace

int main() {
    std::printf("=== spark16-fast Phase 2B 16-Rank Lockstep Engine Verification ===\n");
    S16_RUN_TEST(test_shared_decode_budget);
    S16_RUN_TEST(test_scheduler_config_and_limits);
    S16_RUN_TEST(test_sp16_threshold_frozen_at_init);
    S16_RUN_TEST(test_fair_prefill);
    S16_RUN_TEST(test_per_slot_lexical_parity);
    S16_RUN_TEST(test_recent_tail_penalty_seed);
    S16_RUN_TEST(test_initial_think_token);
    S16_RUN_TEST(test_tree_penalty_bit_exact);
    S16_RUN_TEST(test_forked_dsa_crossover_and_compaction);
    S16_RUN_TEST(test_lexical_first_draft_bypass);
    S16_RUN_TEST(test_dspark_gumbel_engine_parity);
    S16_RUN_TEST(test_dspark_continuation_lockstep);
    S16_RUN_TEST(test_verify_metadata_wire);
    S16_RUN_TEST(test_runtime_mode_agreement);
    S16_RUN_TEST(test_gpu_startup_consensus);
    S16_RUN_TEST(test_unified_graph_budget);
    S16_RUN_TEST(test_1rank_vs_16rank_oracle_parity);
    S16_RUN_TEST(test_kv_admission_headroom);
    S16_RUN_TEST(test_long_prefill_checkpoint_reservations);
    S16_RUN_TEST(test_fatal_step_health);
    S16_RUN_TEST(test_16thread_spec_tree_and_delta_log_kda_exactness);
    S16_RUN_TEST(test_hybrid_radix_kda_snapshot_parity_and_dlopen);
    S16_RUN_TEST(test_ragged_prefill_and_salted_snapshots);
    S16_RUN_TEST(test_s16p_16rank_pack_path_and_moonvit_parity);
    std::printf("=== ALL %d 16-RANK ENGINE SUITES PASSED 100%% ===\n", g_tests_run);
    return 0;
}
