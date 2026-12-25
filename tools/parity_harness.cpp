#include "s16_pack_loader.hpp"

#include <algorithm>
#include <cmath>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <dlfcn.h>
#include <sstream>
#include <string>
#include <sys/stat.h>
#include <vector>

namespace {

struct HarnessArgs {
    std::string preset       = "mini_golden";
    std::string pack_path;
    std::string dlopen_path;
    std::string dump_dir;
    std::string compare_dir;
    std::string tokens_csv   = "11,27,43,59,75,91,107,123";
    uint64_t    seed         = 42ULL;
    bool        use_wy_kda   = true;
    float       max_atol     = 1e-3f;
};

bool parse_tokens_csv(const std::string& csv, std::vector<int32_t>& out) {
    out.clear();
    std::stringstream ss(csv);
    std::string item;
    while (std::getline(ss, item, ',')) {
        if (item.empty()) continue;
        out.push_back(static_cast<int32_t>(std::strtol(item.c_str(), nullptr, 10)));
    }
    return !out.empty();
}

bool write_f32_bin(const std::string& path, const float* data, size_t count) {
    FILE* fp = std::fopen(path.c_str(), "wb");
    if (!fp) return false;
    const size_t nw = std::fwrite(data, sizeof(float), count, fp);
    std::fclose(fp);
    return nw == count;
}

bool read_f32_bin(const std::string& path, std::vector<float>& out) {
    FILE* fp = std::fopen(path.c_str(), "rb");
    if (!fp) return false;
    std::fseek(fp, 0, SEEK_END);
    const long sz = std::ftell(fp);
    std::fseek(fp, 0, SEEK_SET);
    if (sz < 0 || (sz % static_cast<long>(sizeof(float))) != 0) {
        std::fclose(fp);
        return false;
    }
    out.resize(static_cast<size_t>(sz) / sizeof(float));
    const size_t nr = std::fread(out.data(), sizeof(float), out.size(), fp);
    std::fclose(fp);
    return nr == out.size();
}

struct TensorDiffMetrics {
    float  max_abs_diff = 0.0f;
    float  mean_abs_diff = 0.0f;
    double cosine_sim = 1.0;
};

TensorDiffMetrics compute_diff(const std::vector<float>& a, const std::vector<float>& b) {
    TensorDiffMetrics m{};
    const size_t n = std::min(a.size(), b.size());
    if (n == 0u) return m;
    double sum_abs = 0.0, dot = 0.0, na = 0.0, nb = 0.0;
    for (size_t i = 0u; i < n; ++i) {
        const float d = std::fabs(a[i] - b[i]);
        if (d > m.max_abs_diff) m.max_abs_diff = d;
        sum_abs += d;
        dot += static_cast<double>(a[i]) * static_cast<double>(b[i]);
        na  += static_cast<double>(a[i]) * static_cast<double>(a[i]);
        nb  += static_cast<double>(b[i]) * static_cast<double>(b[i]);
    }
    m.mean_abs_diff = static_cast<float>(sum_abs / static_cast<double>(n));
    const double denom = std::sqrt(na) * std::sqrt(nb);
    m.cosine_sim = (denom > 1e-20) ? (dot / denom) : 1.0;
    return m;
}

int run_dlopen_probe_mode(const HarnessArgs& args, const std::vector<int32_t>& prompt) {
    void* h = ::dlopen(args.dlopen_path.c_str(), RTLD_NOW | RTLD_NODELETE);
    if (!h) {
        std::fprintf(stderr, "dlopen failed on %s: %s\n", args.dlopen_path.c_str(), ::dlerror());
        return 1;
    }
    s16_api_table_t api{};
    const s16_status_t bst = s16_bind_api_table(
        h, [](void* hdl, const char* sym) -> void* { return ::dlsym(hdl, sym); }, &api);
    if (bst != S16_OK) {
        std::fprintf(stderr, "s16_bind_api_table failed: status=%d\n", static_cast<int>(bst));
        return 1;
    }

    s16_init_cfg_t icfg{};
    icfg.abi_version   = S16_ABI_VERSION;
    icfg.struct_size   = sizeof(s16_init_cfg_t);
    icfg.rank          = 0u;
    icfg.world_size    = 1u;
    icfg.ep_size       = 1u;
    icfg.moe_tp_size   = 1u;
    icfg.max_slots     = 4u;
    icfg.max_model_len = 2048u;
    icfg.kv_pool_tokens = 2048u;
    icfg.max_tree_nodes = 8u;
    icfg.prefill_chunk_tokens = 256u;
    icfg.init_flags    = S16_INIT_FLAG_CPU_BACKEND | S16_INIT_FLAG_SIM_FABRIC |
                         (args.preset == "micro_16rank" ? S16_INIT_FLAG_MICRO_16RANK : S16_INIT_FLAG_MINI_GOLDEN);
    icfg.pack_path     = args.pack_path.empty() ? nullptr : args.pack_path.c_str();

    s16_engine_t* eng = nullptr;
    if (api.engine_create(&icfg, &eng) != S16_OK || !eng) {
        std::fprintf(stderr, "s16_engine_create failed\n");
        return 1;
    }

    s16_submit_opts_t sopts{};
    sopts.request_id     = 1ULL;
    sopts.max_new_tokens = 1u;
    sopts.temperature    = 0.0f;
    if (api.engine_submit(eng, prompt.data(), static_cast<uint32_t>(prompt.size()), &sopts) != S16_OK) {
        api.engine_destroy(eng);
        return 1;
    }
    s16_step_token_t out_tok{};
    uint32_t n_out = 0u;
    (void)api.engine_step(eng, &out_tok, 1u, &n_out);

    s16_engine_info_t info{};
    (void)api.engine_info(eng, &info);
    if (api.parity_probe && !args.dump_dir.empty()) {
        (void)::mkdir(args.dump_dir.c_str(), 0755);
        std::vector<float> logits(info.vocab_size, 0.0f);
        s16_parity_probe_t pr{};
        pr.slot          = 0;
        pr.layer_idx     = -1;
        pr.token_pos     = -1;
        pr.probe_kind    = S16_PROBE_FINAL_LOGITS;
        pr.out_f32_buf   = logits.data();
        pr.out_buf_elems = logits.size();
        if (api.parity_probe(eng, &pr) == S16_OK && pr.written_elems > 0u) {
            write_f32_bin(args.dump_dir + "/final_logits.bin", logits.data(), pr.written_elems);
        }
    }
    std::printf("dlopen engine step ok: emitted=%u tok=%d\n", n_out, out_tok.token_id);
    api.engine_destroy(eng);
    return 0;
}

} // namespace

int main(int argc, char** argv) {
    HarnessArgs args{};
    for (int i = 1; i < argc; ++i) {
        const std::string a(argv[i]);
        auto next_val = [&]() -> std::string {
            return (i + 1 < argc) ? std::string(argv[++i]) : std::string{};
        };
        if (a == "--preset") args.preset = next_val();
        else if (a == "--pack") args.pack_path = next_val();
        else if (a == "--dlopen") args.dlopen_path = next_val();
        else if (a == "--dump-dir") args.dump_dir = next_val();
        else if (a == "--compare-dir") args.compare_dir = next_val();
        else if (a == "--tokens") args.tokens_csv = next_val();
        else if (a == "--seed") args.seed = std::strtoull(next_val().c_str(), nullptr, 10);
        else if (a == "--recurrent-kda") args.use_wy_kda = false;
        else if (a == "--chunkwise-wy-kda") args.use_wy_kda = true;
        else if (a == "--max-atol") args.max_atol = std::strtof(next_val().c_str(), nullptr);
        else if (a == "--help" || a == "-h") {
            std::printf(
                "Usage: s16-parity-harness [--preset mini_golden|micro_16rank] [--pack rank00.s16p]\n"
                "                          [--tokens 11,27,...] [--dump-dir DIR] [--compare-dir REF_DIR]\n"
                "                          [--chunkwise-wy-kda|--recurrent-kda] [--max-atol 1e-3]\n");
            return 0;
        }
    }

    std::vector<int32_t> prompt;
    if (!parse_tokens_csv(args.tokens_csv, prompt)) {
        std::fprintf(stderr, "Invalid --tokens CSV\n");
        return 1;
    }

    if (!args.dlopen_path.empty()) {
        return run_dlopen_probe_mode(args, prompt);
    }

    S16ModelConfig cfg = (args.preset == "micro_16rank")
                             ? S16ModelConfig::micro_16rank()
                             : S16ModelConfig::mini_golden();

    s16::pack::PackVmmLoader loader;
    std::string err;
    if (!args.pack_path.empty()) {
        if (loader.load_file(args.pack_path.c_str(), {}, &err) != S16_OK) {
            std::fprintf(stderr, "Failed loading .s16p pack '%s': %s\n", args.pack_path.c_str(), err.c_str());
            return 1;
        }
        cfg.num_hidden_layers = loader.header().num_layers;
        cfg.hidden_size       = loader.header().hidden_size;
    } else {
        s16::pack::SyntheticPackOptions sopts{};
        sopts.world_size     = 1u;
        sopts.ep_size        = 1u;
        sopts.moe_tp_size    = 1u;
        sopts.seed           = args.seed;
        sopts.stack_w13      = true;
        sopts.swizzle_sfatom = true;
        sopts.hybrid_scales  = true;
        if (!s16::pack::build_synthetic_rank_pack_in_memory(cfg, 0u, sopts, loader, {}, &err)) {
            std::fprintf(stderr, "Failed generating synthetic pack: %s\n", err.c_str());
            return 1;
        }
    }

    s16::cpu_ref::CpuRefModelRunner runner;
    if (!runner.init(cfg, &loader, nullptr, nullptr, &err)) {
        std::fprintf(stderr, "CpuRefModelRunner::init failed: %s\n", err.c_str());
        return 1;
    }

    std::vector<float> logits;
    if (!runner.forward_tokens(
            prompt.data(), static_cast<uint32_t>(prompt.size()),
            args.use_wy_kda, logits, nullptr, 0u, &err)) {
        std::fprintf(stderr, "forward_tokens failed: %s\n", err.c_str());
        return 1;
    }

    const float* last_logits =
        logits.data() + static_cast<size_t>(prompt.size() - 1u) * cfg.vocab_size;
    int32_t best_tok = 0;
    float best_logit = last_logits[0];
    for (uint32_t v = 1u; v < cfg.vocab_size; ++v) {
        if (last_logits[v] > best_logit) {
            best_logit = last_logits[v];
            best_tok   = static_cast<int32_t>(v);
        }
    }

    if (!args.dump_dir.empty()) {
        (void)::mkdir(args.dump_dir.c_str(), 0755);
        write_f32_bin(args.dump_dir + "/final_logits.bin", last_logits, cfg.vocab_size);

        FILE* mf = std::fopen((args.dump_dir + "/manifest.json").c_str(), "wb");
        if (!mf) {
            std::fprintf(stderr, "Failed opening manifest.json in %s\n", args.dump_dir.c_str());
            return 1;
        }
        std::fprintf(mf, "{\n");
        std::fprintf(mf, "  \"config_name\": \"%s\",\n", cfg.config_name);
        std::fprintf(mf, "  \"num_layers\": %u,\n", cfg.num_hidden_layers);
        std::fprintf(mf, "  \"hidden_size\": %u,\n", cfg.hidden_size);
        std::fprintf(mf, "  \"vocab_size\": %u,\n", cfg.vocab_size);
        std::fprintf(mf, "  \"prompt_len\": %zu,\n", prompt.size());
        std::fprintf(mf, "  \"kda_mode\": \"%s\",\n", args.use_wy_kda ? "chunkwise_wy" : "recurrent");
        std::fprintf(mf, "  \"top1_token_id\": %d,\n", best_tok);
        std::fprintf(mf, "  \"top1_logit\": %.8f,\n", static_cast<double>(best_logit));
        std::fprintf(mf, "  \"layers\": [\n");

        std::vector<float> buf(cfg.hidden_size);
        for (uint32_t l = 0u; l < cfg.num_hidden_layers; ++l) {
            s16_parity_probe_t p_attn{}, p_ffn{};
            p_attn.layer_idx     = static_cast<int32_t>(l);
            p_attn.token_pos     = static_cast<int32_t>(prompt.size() - 1u);
            p_attn.probe_kind    = S16_PROBE_LAYER_ATTN_OUT;
            p_attn.out_f32_buf   = buf.data();
            p_attn.out_buf_elems = buf.size();
            runner.query_parity_probe(p_attn);
            char abin[128]{};
            std::snprintf(abin, sizeof(abin), "layer_%02u_attn.bin", l);
            write_f32_bin(args.dump_dir + "/" + abin, buf.data(), cfg.hidden_size);

            p_ffn.layer_idx     = static_cast<int32_t>(l);
            p_ffn.token_pos     = static_cast<int32_t>(prompt.size() - 1u);
            p_ffn.probe_kind    = S16_PROBE_LAYER_FFN_OUT;
            p_ffn.out_f32_buf   = buf.data();
            p_ffn.out_buf_elems = buf.size();
            runner.query_parity_probe(p_ffn);
            char fbin[128]{};
            std::snprintf(fbin, sizeof(fbin), "layer_%02u_ffn.bin", l);
            write_f32_bin(args.dump_dir + "/" + fbin, buf.data(), cfg.hidden_size);

            std::fprintf(
                mf,
                "    {\"layer\": %u, \"type\": \"%s\", \"attn_l2\": %.8f, \"ffn_l2\": %.8f, "
                "\"attn_res_nvb\": %u, \"attn_file\": \"%s\", \"ffn_file\": \"%s\"}%s\n",
                l,
                cfg.is_mla_layer(l) ? "mla_dsa" : "kda",
                p_attn.l2_norm,
                p_ffn.l2_norm,
                p_attn.attn_res_nvb,
                abin,
                fbin,
                (l + 1u < cfg.num_hidden_layers) ? "," : "");
        }
        std::fprintf(mf, "  ]\n}\n");
        std::fclose(mf);
    }

    if (!args.compare_dir.empty()) {
        std::vector<float> ref_logits;
        if (!read_f32_bin(args.compare_dir + "/final_logits.bin", ref_logits) ||
            ref_logits.size() != cfg.vocab_size) {
            std::fprintf(stderr, "Failed reading reference final_logits.bin from %s\n", args.compare_dir.c_str());
            return 1;
        }
        std::vector<float> cur_last(last_logits, last_logits + cfg.vocab_size);
        const TensorDiffMetrics dm = compute_diff(cur_last, ref_logits);

        int32_t ref_best_tok = 0;
        float ref_best_val   = ref_logits[0];
        for (uint32_t v = 1u; v < cfg.vocab_size; ++v) {
            if (ref_logits[v] > ref_best_val) {
                ref_best_val = ref_logits[v];
                ref_best_tok = static_cast<int32_t>(v);
            }
        }

        std::printf(
            "[PARITY] final_logits max_abs=%.6e mean_abs=%.6e cos=%.9f top1=%d (ref=%d)\n",
            static_cast<double>(dm.max_abs_diff),
            static_cast<double>(dm.mean_abs_diff),
            dm.cosine_sim,
            best_tok,
            ref_best_tok);

        if (dm.max_abs_diff > args.max_atol || best_tok != ref_best_tok) {
            std::fprintf(stderr, "[FAIL] Parity threshold exceeded (max_atol=%.6e)\n", static_cast<double>(args.max_atol));
            return 1;
        }
    } else {
        std::printf(
            "[OK] s16-parity-harness config=%s layers=%u prompt=%zu top1=%d logit=%.6f\n",
            cfg.config_name, cfg.num_hidden_layers, prompt.size(), best_tok, static_cast<double>(best_logit));
    }

    return 0;
}
