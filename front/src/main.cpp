#include "s16_http_server.hpp"

#include <algorithm>
#include <atomic>
#include <chrono>
#include <csignal>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <string>
#include <thread>

namespace {

std::atomic<bool> g_shutdown_signal{false};

extern "C" void handle_term_signal(int /*signum*/) {
    g_shutdown_signal.store(true, std::memory_order_relaxed);
}

void print_usage(const char* prog) {
    std::fprintf(
        stdout,
        "Usage: %s [options]\n"
        "\n"
        "spark16-fast Zero-Dependency C++20 HTTP/1.1 + SSE & Lockstep Worker Frontend\n"
        "\n"
        "Cluster & Engine Options:\n"
        "  --lib <path>              Path to libs16_fast.{so,dylib} or libs16_cpu.{so,dylib}\n"
        "  --worker                  Run worker rank (1..W-1) lockstep loop (ZERO HTTP ports)\n"
        "  --rank <0..15>            Cluster canonical rank (default: 0)\n"
        "  --world-size <1..16>      Cluster world size W (default: 16)\n"
        "  --ep-size <8|16>          Source EP size or explicit EP16 conversion\n"
        "  --moe-tp-size <1|2>       Source MoE TP size. Eligible EP8/TP2 shards run as EP2/TP8\n"
        "                            Set S16_MOE_EP1_TP16=1 for experimental TP16 or S16_MOE_EP2_TP8=0 for EP8/TP2\n"
        "  --pack <path>             Path to rank{r}.s16p weight shard\n"
        "  --dspark-pack <path>      Optional Inferact/Kimi-K3.1-Pro-DSpark pack path\n"
        "  --vision-pack <path>      Optional MoonViT3d + PatchMergerMLPV2 pack path\n"
        "  --cluster-conf <path>     Path to cluster16.conf topology file\n"
        "  --tokenizer <path>        Path to tiktoken.model vocabulary file\n"
        "  --max-slots <1..256>      Concurrent request slot ceiling (default: 64)\n"
        "  --max-model-len <tokens>  Maximum sequence length (default: 1048576)\n"
        "  --kv-pool-tokens <tokens> OwnerCache MLA/DSA pool size (default: 1049600)\n"
        "  --replicate-mla           Store all MLA pages per GPU (extra 13,776 bytes per pool token)\n"
        "  --max-tree-nodes <1..32>  Tree-DSpark speculative node cap (default: 24)\n"
        "  --prefill-chunk <tokens>  SP=16 prefill slice for EP1, EP2, EP8 or EP16 (default: 4800)\n"
        "  --sim-fabric              Use in-process SimulatedK2K8Fabric (host testing)\n"
        "  --cpu-backend             Execute layers via CPU reference oracle\n"
        "  --micro-16rank            Use synthetic micro_16rank() model geometry\n"
        "  --mini-golden             Use synthetic mini_golden() model geometry\n"
        "  --dense-mxfp8             Opt-in lossy MXFP8 dense projections (default: lossless BF16)\n"
        "                            Target LM head stays BF16 unless S16_LMHEAD_BF16=0\n"
        "  --bf16-dense              Explicitly select lossless BF16 dense projections (default)\n"
        "  --vrm-pace-c <celsius>    Closed-loop acpitz hold ceiling (default: 81.5)\n"
        "  --gpc-clock-mhz <mhz>     GB10 GPC locked clock cap (default: 2200)\n"
        "\n"
        "Rank-0 HTTP/SSE Server Options:\n"
        "  --host <ip>               Bind IPv4 address (default: 127.0.0.1)\n"
        "  --port <port>             Bind TCP port (default: 8199)\n"
        "  --allow-remote-bind       Explicitly permit non-loopback bind (e.g. 0.0.0.0)\n"
        "  --http-threads <N>        HTTP/SSE workers (minimum: max slots + 8)\n"
        "  --api-key-env <name>      Read the required bearer token from the environment\n"
        "  --api-key <token>         Require Authorization: Bearer <token>\n"
        "                            S16_ADMIN_KEY overrides this key for /v1/requests and /v1/cancel\n"
        "                            S16_SSE_PING_SECONDS sets the heartbeat (0 disables, default 10)\n"
        "  --no-prefix-cache         Disable prefix sharing and tool result caching\n"
        "  --no-sse-pace             Disable adaptive speculative burst SSE smoothing\n"
        "  --help, -h                Show this help message and exit\n",
        prog);
}

} // namespace

int main(int argc, char** argv) {
    using namespace s16::front;

    s16_init_cfg_t init_cfg{};
    init_cfg.abi_version          = S16_ABI_VERSION;
    init_cfg.struct_size          = sizeof(s16_init_cfg_t);
    init_cfg.rank                 = 0u;
    init_cfg.world_size           = S16_DEFAULT_WORLD_SIZE;
    init_cfg.ep_size              = 0u;
    init_cfg.moe_tp_size          = 0u;
    init_cfg.max_slots            = S16_DEFAULT_MAX_SLOTS;
    init_cfg.max_model_len        = S16_K31_MAX_POSITION_EMBEDDINGS;
    init_cfg.kv_pool_tokens       = S16_K31_VERIFIED_KV_POOL_TOKENS;
    init_cfg.max_tree_nodes       = 24u;
    init_cfg.prefill_chunk_tokens = 4800u;
    init_cfg.init_flags           = S16_INIT_FLAG_DSPARK | S16_INIT_FLAG_VISION | S16_INIT_FLAG_VRM_PACE;
    init_cfg.uma_free_floor_bytes = S16_GB10_UMA_SAFE_FLOOR_BYTES;
    init_cfg.vrm_pace_hold_c      = S16_GB10_VRM_PACE_HOLD_C;
    init_cfg.gpc_clock_cap_mhz    = S16_GB10_GPC_CLOCK_CAP_MHZ;

    HttpServerConfig http_cfg{};
    std::string lib_path;
    std::string pack_path;
    std::string dspark_pack_path;
    std::string vision_pack_path;
    std::string cluster_conf_path;
    std::string tokenizer_path;
    bool worker_mode = false;
    bool explicit_model_len = false;
    bool explicit_kv_tokens = false;

    for (int i = 1; i < argc; ++i) {
        const std::string arg = argv[i];
        auto need_val = [&](const char* flag) -> const char* {
            if (i + 1 >= argc) {
                std::fprintf(stderr, "Error: %s requires an argument\n", flag);
                std::exit(2);
            }
            return argv[++i];
        };

        if (arg == "--help" || arg == "-h") {
            print_usage(argv[0]);
            return 0;
        } else if (arg == "--lib") {
            lib_path = need_val("--lib");
        } else if (arg == "--worker") {
            worker_mode = true;
            init_cfg.init_flags |= S16_INIT_FLAG_WORKER;
        } else if (arg == "--rank") {
            init_cfg.rank = static_cast<uint32_t>(std::strtoul(need_val("--rank"), nullptr, 10));
        } else if (arg == "--world-size") {
            init_cfg.world_size =
                static_cast<uint32_t>(std::strtoul(need_val("--world-size"), nullptr, 10));
        } else if (arg == "--ep-size") {
            init_cfg.ep_size =
                static_cast<uint32_t>(std::strtoul(need_val("--ep-size"), nullptr, 10));
        } else if (arg == "--moe-tp-size") {
            init_cfg.moe_tp_size =
                static_cast<uint32_t>(std::strtoul(need_val("--moe-tp-size"), nullptr, 10));
        } else if (arg == "--pack") {
            pack_path = need_val("--pack");
        } else if (arg == "--dspark-pack") {
            dspark_pack_path = need_val("--dspark-pack");
        } else if (arg == "--vision-pack") {
            vision_pack_path = need_val("--vision-pack");
        } else if (arg == "--cluster-conf") {
            cluster_conf_path = need_val("--cluster-conf");
        } else if (arg == "--tokenizer") {
            tokenizer_path = need_val("--tokenizer");
        } else if (arg == "--max-slots") {
            init_cfg.max_slots =
                static_cast<uint32_t>(std::strtoul(need_val("--max-slots"), nullptr, 10));
        } else if (arg == "--max-model-len") {
            init_cfg.max_model_len =
                static_cast<uint32_t>(std::strtoul(need_val("--max-model-len"), nullptr, 10));
            explicit_model_len = true;
        } else if (arg == "--replicate-mla") {
            init_cfg.init_flags |= S16_INIT_FLAG_REPLICATE_MLA;
        } else if (arg == "--kv-pool-tokens") {
            init_cfg.kv_pool_tokens =
                static_cast<uint32_t>(std::strtoul(need_val("--kv-pool-tokens"), nullptr, 10));
            explicit_kv_tokens = true;
        } else if (arg == "--max-tree-nodes") {
            init_cfg.max_tree_nodes =
                static_cast<uint32_t>(std::strtoul(need_val("--max-tree-nodes"), nullptr, 10));
        } else if (arg == "--prefill-chunk") {
            init_cfg.prefill_chunk_tokens =
                static_cast<uint32_t>(std::strtoul(need_val("--prefill-chunk"), nullptr, 10));
        } else if (arg == "--sim-fabric") {
            init_cfg.init_flags |= S16_INIT_FLAG_SIM_FABRIC;
        } else if (arg == "--cpu-backend") {
            init_cfg.init_flags |= S16_INIT_FLAG_CPU_BACKEND;
        } else if (arg == "--micro-16rank") {
            init_cfg.init_flags |= S16_INIT_FLAG_MICRO_16RANK;
            if (!explicit_model_len) init_cfg.max_model_len  = 2048u;
            if (!explicit_kv_tokens) init_cfg.kv_pool_tokens = 2048u;
        } else if (arg == "--mini-golden") {
            init_cfg.init_flags |= S16_INIT_FLAG_MINI_GOLDEN;
            if (!explicit_model_len) init_cfg.max_model_len  = 4096u;
            if (!explicit_kv_tokens) init_cfg.kv_pool_tokens = 4096u;
        } else if (arg == "--dense-mxfp8") {
            init_cfg.init_flags |= S16_INIT_FLAG_DENSE_MXFP8;
        } else if (arg == "--bf16-dense") {
            init_cfg.init_flags &= ~static_cast<uint32_t>(S16_INIT_FLAG_DENSE_MXFP8);
        } else if (arg == "--vrm-pace-c") {
            init_cfg.vrm_pace_hold_c = std::strtof(need_val("--vrm-pace-c"), nullptr);
        } else if (arg == "--gpc-clock-mhz") {
            init_cfg.gpc_clock_cap_mhz =
                static_cast<uint32_t>(std::strtoul(need_val("--gpc-clock-mhz"), nullptr, 10));
        } else if (arg == "--host") {
            http_cfg.host = need_val("--host");
        } else if (arg == "--port") {
            http_cfg.port = static_cast<uint16_t>(std::strtoul(need_val("--port"), nullptr, 10));
        } else if (arg == "--allow-remote-bind") {
            http_cfg.allow_remote_bind = true;
        } else if (arg == "--http-threads") {
            http_cfg.http_threads =
                static_cast<uint32_t>(std::strtoul(need_val("--http-threads"), nullptr, 10));
        } else if (arg == "--api-key-env") {
            const char* value = std::getenv(need_val("--api-key-env"));
            if (!value || !*value) {
                std::fprintf(stderr, "Missing endpoint credential in environment\n");
                return 2;
            }
            http_cfg.api_key = value;
        } else if (arg == "--api-key") {
            http_cfg.api_key = need_val("--api-key");
        } else if (arg == "--no-prefix-cache") {
            http_cfg.disable_prefix_cache = true;
        } else if (arg == "--no-sse-pace") {
            http_cfg.smooth_sse_pacing = false;
        } else {
            std::fprintf(stderr, "Error: Unknown CLI argument '%s'\n", arg.c_str());
            print_usage(argv[0]);
            return 2;
        }
    }

    if (init_cfg.rank > 0u) {
        worker_mode = true;
        init_cfg.init_flags |= S16_INIT_FLAG_WORKER;
    }
    // An omitted group size accepts the checkpoint topology.
    if (init_cfg.ep_size == 16u) init_cfg.init_flags |= S16_INIT_FLAG_REQUIRE_EP16;
    if (init_cfg.ep_size == 0u && init_cfg.moe_tp_size == 0u) {
        init_cfg.ep_size     = init_cfg.world_size;
        init_cfg.moe_tp_size = 1u;
    } else if (init_cfg.ep_size == 0u) {
        init_cfg.ep_size = std::max(1u, init_cfg.world_size / init_cfg.moe_tp_size);
    } else if (init_cfg.moe_tp_size == 0u) {
        init_cfg.moe_tp_size = std::max(1u, init_cfg.world_size / init_cfg.ep_size);
    }

    /* Fail-closed remote bind guardrail BEFORE loading weights if Rank 0 HTTP mode */
    if (!worker_mode && !is_loopback_bind_host(http_cfg.host) && !http_cfg.allow_remote_bind) {
        std::fprintf(
            stderr,
            "Error: Refusing non-loopback bind host '%s' without --allow-remote-bind.\n",
            http_cfg.host.c_str());
        return 2;
    }

    if (!pack_path.empty())         init_cfg.pack_path         = pack_path.c_str();
    if (!dspark_pack_path.empty())  init_cfg.dspark_pack_path  = dspark_pack_path.c_str();
    if (!vision_pack_path.empty())  init_cfg.vision_pack_path  = vision_pack_path.c_str();
    if (!cluster_conf_path.empty()) init_cfg.cluster_conf_path = cluster_conf_path.c_str();
    if (!tokenizer_path.empty()) {
        init_cfg.tokenizer_path = tokenizer_path.c_str();
        http_cfg.tokenizer_path = tokenizer_path;
    }

    (void)std::signal(SIGINT,  handle_term_signal);
    (void)std::signal(SIGTERM, handle_term_signal);
    (void)std::signal(SIGPIPE, SIG_IGN);

    EngineLibraryLoader loader;
    std::string err;
    std::string resolved_lib = lib_path;
    const bool loaded = !lib_path.empty() ? loader.load(lib_path, &err)
                                          : loader.auto_load(&resolved_lib, &err);
    if (!loaded) {
        std::fprintf(stderr, "Error loading spark16 engine library: %s\n", err.c_str());
        return 1;
    }

    s16_engine_t* engine = nullptr;
    const s16_status_t create_st = loader.api().engine_create(&init_cfg, &engine);
    if (create_st != S16_OK || !engine) {
        std::fprintf(
            stderr,
            "Error: s16_engine_create(rank=%u, world=%u) failed: %s (%d)\n",
            init_cfg.rank, init_cfg.world_size,
            loader.api().status_str ? loader.api().status_str(create_st) : "unknown",
            static_cast<int>(create_st));
        return 1;
    }

    /* Worker ranks 1..15 open ZERO HTTP ports and run tight lockstep step loop */
    if (worker_mode) {
        std::fprintf(
            stdout,
            "[s16-serve] Worker rank %u/%u active in lockstep mode (0 HTTP ports open, lib=%s)\n",
            init_cfg.rank, init_cfg.world_size, resolved_lib.c_str());
        std::fflush(stdout);
        const int rc = run_worker_lockstep_loop(loader.api(), engine, &g_shutdown_signal);
        loader.api().engine_destroy(engine);
        return rc;
    }

    http_cfg.http_threads = std::max(http_cfg.http_threads, init_cfg.max_slots + HttpServerConfig::worker_headroom);
    http_cfg.max_model_len = init_cfg.max_model_len;
    HttpServer server(loader.api(), engine, http_cfg);
    if (!server.start(&err)) {
        std::fprintf(stderr, "Error starting HTTP/SSE server: %s\n", err.c_str());
        loader.api().engine_destroy(engine);
        return 1;
    }

    std::fprintf(
        stdout,
        "[s16-serve] Rank 0/%u serving '%s' on http://%s:%u (lib=%s)\n",
        init_cfg.world_size,
        server.engine_info().model_id,
        http_cfg.host.c_str(),
        static_cast<unsigned>(server.bound_port()),
        resolved_lib.c_str());
    std::fflush(stdout);

    while (!g_shutdown_signal.load(std::memory_order_relaxed)) {
        std::this_thread::sleep_for(std::chrono::milliseconds(50));
    }

    std::fprintf(stdout, "\n[s16-serve] Shutting down HTTP/SSE frontend and engine...\n");
    server.stop();
    loader.api().engine_destroy(engine);
    return 0;
}
