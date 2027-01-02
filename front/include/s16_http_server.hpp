#ifndef S16_FRONT_HTTP_SERVER_HPP_
#define S16_FRONT_HTTP_SERVER_HPP_

#include <atomic>
#include <chrono>
#include <condition_variable>
#include <cstddef>
#include <cstdint>
#include <deque>
#include <future>
#include <memory>
#include <mutex>
#include <string>
#include <string_view>
#include <thread>
#include <unordered_map>
#include <unordered_set>
#include <vector>

#include "s16_fast.h"
#include "s16_grammar.hpp"
#include "s16_image.hpp"
#include "s16_json.hpp"
#include "s16_pace_hub.hpp"
#include "s16_response_store.hpp"
#include "s16_tiktoken.hpp"
#include "s16_xtml.hpp"

namespace s16::front {

/* ============================================================================
 * 1. Dynamic Shared-Library ABI Loader (`dlopen(..., RTLD_NOW | RTLD_NODELETE)`)
 * ============================================================================ */

class EngineLibraryLoader {
public:
    EngineLibraryLoader() = default;
    ~EngineLibraryLoader();

    EngineLibraryLoader(const EngineLibraryLoader&) = delete;
    EngineLibraryLoader& operator=(const EngineLibraryLoader&) = delete;

    bool load(const std::string& lib_path, std::string* out_err = nullptr);
    bool auto_load(std::string* out_loaded_path = nullptr, std::string* out_err = nullptr);

    bool is_loaded() const noexcept { return handle_ != nullptr; }
    const s16_api_table_t& api() const noexcept { return api_; }
    const std::string& loaded_path() const noexcept { return path_; }

private:
    void*           handle_ = nullptr;
    s16_api_table_t api_{};
    std::string     path_{};
};

/* Tight lockstep worker execution loop for Ranks 1..15 (`--worker --rank r`):
 * Opens ZERO HTTP sockets and drives `s16_engine_step` until `CMD_SHUTDOWN` or signal. */
int run_worker_lockstep_loop(
    const s16_api_table_t& api,
    s16_engine_t* engine,
    const std::atomic<bool>* stop_flag = nullptr);

/* Checks whether `host` is a local loopback address (`127.0.0.1`, `localhost`, `::1`) */
bool is_loopback_bind_host(std::string_view host) noexcept;

/* ============================================================================
 * 2. Rank-0 POSIX HTTP/1.1 + Chunked SSE Server + Engine Driver Thread
 * ============================================================================ */

struct HttpServerConfig {
    static uint32_t ping_seconds_from_env() noexcept;
    static std::string admin_key_from_env();
    static constexpr uint32_t worker_headroom = 8u;
    std::string host                    = "127.0.0.1";
    uint16_t    port                    = 8199u; /* 0 = ephemeral OS-assigned port */
    bool        allow_remote_bind       = false; /* Required for 0.0.0.0 / non-loopback */
    uint32_t    http_threads            = 8u;
    std::string api_key                 = "";    /* Optional Bearer token */
    std::string tokenizer_path          = "";    /* Optional tiktoken.model path */
    bool        smooth_sse_pacing       = true;
    bool        disable_prefix_cache    = false; /* Multi-tenant --no-prefix-cache guard */
    size_t      think_lru_capacity      = ThinkLruCache::kDefaultMaxEntries;
    size_t      response_store_capacity = 4096u;
    uint32_t    sse_ping_seconds        = ping_seconds_from_env();
    std::string admin_key               = admin_key_from_env();
    uint32_t    request_read_timeout_ms = 60000u; /* Total for headers and body */
    uint32_t    max_model_len           = S16_K31_MAX_POSITION_EMBEDDINGS; /* Fallback if engine_info omits it */
};

struct HttpRequest {
    std::string method{};
    std::string raw_target{};
    std::string path{};
    std::string query{};
    std::string http_version{};
    std::vector<std::pair<std::string, std::string>> headers{};
    std::string body{};

    std::string header(std::string_view lower_name) const;
};

namespace detail {

// Anchor both idle deadlines at the first ready submission, including time
// spent in engine_submit. Only the quiet interval slides with new arrivals.
inline std::chrono::steady_clock::time_point idle_prefill_deadline(
    std::chrono::steady_clock::time_point first_ready,
    std::chrono::steady_clock::time_point last_arrival,
    size_t batch_size, bool still_parsing)
{
    using namespace std::chrono_literals;
    const auto cutoff = first_ready + 22ms;
    if (still_parsing) return cutoff;
    if (batch_size == 1 && last_arrival <= first_ready) return first_ready + 2ms;
    const auto quiet = last_arrival + 2500us;
    return quiet < cutoff ? quiet : cutoff;
}

} // namespace detail

class HttpServer {
public:
    HttpServer(
        const s16_api_table_t& api,
        s16_engine_t* engine,
        const HttpServerConfig& cfg = {},
        const TiktokenTokenizer* custom_tokenizer = nullptr);

    ~HttpServer();

    HttpServer(const HttpServer&) = delete;
    HttpServer& operator=(const HttpServer&) = delete;

    bool start(std::string* out_err = nullptr);
    void stop() noexcept;

    bool is_running() const noexcept { return running_.load(std::memory_order_acquire); }
    uint16_t bound_port() const noexcept { return bound_port_; }
    const s16_engine_info_t& engine_info() const noexcept { return engine_info_; }
    const TiktokenTokenizer& tokenizer() const noexcept { return tokenizer_; }
    ThinkLruCache& think_cache() noexcept { return think_cache_; }
    ResponseStore& response_store() noexcept { return response_store_; }

private:
    struct ParsingConnection;

    struct DriverSubmission {
        std::chrono::steady_clock::time_point ready_at{};
        int                          client_fd = -1;
        std::shared_ptr<PaceStreamHandle> stream;
        uint64_t                     request_id = 0ULL;
        std::vector<int32_t>         token_ids{};
        std::vector<PreparedImage>   prepared_images{};
        std::vector<s16_image_ref_t> image_refs{};
        s16_submit_opts_t            opts{};
        std::string                  grammar_schema_utf8{};
        std::promise<s16_status_t>   submit_promise{};
    };

    struct CollectedGeneration {
        std::string               reasoning_content{};
        std::string               content{};
        std::vector<XtmlToolCall> tool_calls{};
        uint32_t                  prompt_tokens        = 0u;
        uint32_t                  cached_prefix_tokens = 0u;
        uint32_t                  completion_tokens    = 0u;
        uint32_t                  reasoning_tokens     = 0u;
        bool                      hit_length_limit     = false;
        bool                      hit_stop_token       = false;
        bool                      grammar_violated     = false;
    };

    void driver_thread_main();
    void accept_thread_main();
    void begin_parsing();
    void http_worker_main();
    void handle_client_connection(int client_fd);
    bool dispatch_http_request(int client_fd, const HttpRequest& req, bool& inout_keep_alive,
                               ParsingConnection& parsing);

    /* Endpoint handlers */
    bool handle_get_health(int client_fd, bool keep_alive);
    bool handle_get_models(int client_fd, bool keep_alive);
    bool handle_get_metrics(int client_fd, const HttpRequest& req, bool keep_alive);
    bool handle_get_requests(int client_fd, bool keep_alive);
    bool handle_post_cancel(int client_fd, const HttpRequest& req, bool keep_alive);
    bool handle_post_chat_completions(int client_fd, const HttpRequest& req, bool& keep_alive, ParsingConnection& parsing);
    bool handle_post_responses(int client_fd, const HttpRequest& req, bool& keep_alive, ParsingConnection& parsing);
    bool handle_get_or_delete_response(int client_fd, const HttpRequest& req, bool keep_alive);
    bool handle_post_anthropic_messages(int client_fd, const HttpRequest& req, bool& keep_alive, ParsingConnection& parsing);
    bool handle_post_anthropic_count_tokens(int client_fd, const HttpRequest& req, bool keep_alive);

    uint32_t context_limit() const noexcept {
        return engine_info_.max_model_len > 0 ? engine_info_.max_model_len : cfg_.max_model_len;
    }
    // Returns whether any cleared tool results were restored.
    bool normalize_messages(const JsonValue& body, std::vector<ChatMessage>& messages,
                            size_t history_size = 0u);
    enum class LoopTier : uint8_t { kNone, kL1, kL2 };
    LoopTier apply_loop_guard(const JsonValue& body, const std::vector<ChatMessage>& messages,
                              XtmlEncodeOptions& opts) const;
    void set_generation_options(s16_submit_opts_t& opts, LoopTier tier, bool has_grammar);
    bool encode_anthropic_prompt(const JsonValue& body, XtmlEncodeOptions& opts,
                                 XtmlEncodedPrompt& encoded, std::string& err,
                                 LoopTier* generation_tier = nullptr);

    /* Submits encoded prompt to Engine Driver Thread and registers PaceHub stream */
    s16_status_t submit_to_driver(
        ParsingConnection& preparing,
        int client_fd,
        const std::string& endpoint,
        uint64_t req_id,
        XtmlEncodedPrompt&& encoded,
        const s16_submit_opts_t& opts,
        std::string grammar_schema_utf8,
        bool smooth_sse,
        std::shared_ptr<PaceStreamHandle>& out_stream);

    void refresh_metrics();
    void latch_failure(s16_status_t status);
    s16_metrics_t snapshot_metrics(uint64_t* sensor_ms = nullptr) const;
    uint64_t pending_requests();

    s16_api_table_t     api_{};
    s16_engine_t*       engine_ = nullptr;
    HttpServerConfig    cfg_{};
    s16_engine_info_t   engine_info_{};
    TiktokenTokenizer   tokenizer_{};
    bool tokenizer_load_failed_ = false;
    bool chronological_system_messages_ = true;
    bool loop_guard_enabled_ = true;
    ThinkLruCache       think_cache_;
    ToolResultLruCache  tool_result_cache_;
    ResponseStore       response_store_;
    PaceHub             pace_hub_{};

    int                 listen_fd_  = -1;
    uint16_t            bound_port_ = 0u;
    std::atomic<bool>   running_{false};
    std::atomic<bool>   stop_flag_{false};
    std::atomic<s16_status_t> fatal_status_{S16_OK};

    /* Engine Driver queue */
    mutable std::mutex                             driver_mu_;
    std::condition_variable                        driver_cv_;
    size_t                                        in_flight_parsing_connections_ = 0u;
    std::chrono::steady_clock::time_point          last_arrival_{};
    uint64_t                                      prefill_waits_total_ = 0u;
    std::deque<std::unique_ptr<DriverSubmission>>  driver_queue_;
    std::thread                                    driver_thread_;

    /* Cached engine metrics refreshed exclusively by driver thread (0 TSan races!) */
    mutable std::mutex                             metrics_mu_;
    s16_metrics_t                                  cached_metrics_{};
    uint64_t                                       cached_sensor_ms_ = 0u;

    /* Accept & HTTP worker pool */
    std::mutex                                     conn_mu_;
    std::condition_variable                        conn_cv_;
    std::deque<int>                                conn_queue_;
    std::thread                                    accept_thread_;
    std::vector<std::thread>                       worker_threads_;
    std::atomic<uint32_t>                          generation_workers_{0u};

    /* Atomic telemetry counters */
    std::atomic<uint64_t> next_request_id_{1ULL};
    std::atomic<uint64_t> unfinished_posts_{0ULL};
    std::atomic<uint64_t> http_requests_total_{0ULL};
    std::atomic<uint64_t> grammar_requests_total_{0ULL};
    std::atomic<uint64_t> loop_guard_l1_total_{0ULL};
    std::atomic<uint64_t> loop_guard_l2_total_{0ULL};
};

} // namespace s16::front

#endif /* S16_FRONT_HTTP_SERVER_HPP_ */
