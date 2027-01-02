#include "s16_grammar.hpp"
#include "s16_http_server.hpp"
#include "s16_image.hpp"
#include "s16_json.hpp"
#include "s16_sha256.hpp"
#include "s16_tiktoken.hpp"
#include "s16_xtml.hpp"

#include <algorithm>
#include <atomic>
#include <chrono>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <deque>
#include <future>
#include <iterator>
#include <mutex>
#include <set>
#include <sstream>
#include <string>
#include <string_view>
#include <thread>
#include <unordered_map>
#include <vector>

#include <arpa/inet.h>
#include <netinet/in.h>
#include <poll.h>
#include <sys/socket.h>
#include <unistd.h>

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

#define S16_RUN_TEST(fn)                                  \
    do {                                                  \
        ++g_tests_run;                                    \
        fn();                                             \
        std::printf("  [PASS] %-56s\n", #fn);             \
    } while (0)

using namespace s16::front;

/* ============================================================================
 * 1. Minimal Raw TCP HTTP/1.1 & Chunked SSE Test Client
 * ============================================================================ */

struct ClientHttpResponse {
    int         status_code = 0;
    std::string raw_headers{};
    std::string body{}; /* De-chunked if Transfer-Encoding: chunked */
};

int connect_local(uint16_t port) {
    const int fd = ::socket(AF_INET, SOCK_STREAM, 0);
    S16_CHECK(fd >= 0);
    struct sockaddr_in addr{};
    addr.sin_family = AF_INET;
    addr.sin_port   = htons(port);
    S16_CHECK(::inet_pton(AF_INET, "127.0.0.1", &addr.sin_addr) == 1);
    S16_CHECK(::connect(fd, reinterpret_cast<struct sockaddr*>(&addr), sizeof(addr)) == 0);
    return fd;
}

void wait_for_response(int fd) {
    pollfd ready{fd, POLLIN, 0};
    S16_CHECK(::poll(&ready, 1u, 5000) == 1 && (ready.revents & POLLIN));
}

void expect_continue(int fd) {
    constexpr std::string_view ready = "HTTP/1.1 100 Continue\r\n\r\n";
    char interim[ready.size()];
    wait_for_response(fd);
    S16_CHECK(::recv(fd, interim, sizeof(interim), MSG_WAITALL) == static_cast<ssize_t>(sizeof(interim)));
    S16_CHECK(std::string_view(interim, sizeof(interim)) == ready);
}

using HttpHeaders = std::vector<std::pair<std::string, std::string>>;

int open_http_request(
    uint16_t port,
    std::string_view method,
    std::string_view target,
    std::string_view body = {},
    std::string_view content_type = "application/json",
    const HttpHeaders& extra_headers = {})
{
    const int fd = connect_local(port);

    std::string req;
    req.append(method);
    req.push_back(' ');
    req.append(target);
    req.append(" HTTP/1.1\r\nHost: 127.0.0.1\r\nConnection: close\r\n");
    if (!body.empty() || method == "POST") {
        req.append("Content-Type: ");
        req.append(content_type);
        req.append("\r\nContent-Length: " + std::to_string(body.size()) + "\r\n");
    }
    for (const auto& kv : extra_headers) {
        req.append(kv.first + ": " + kv.second + "\r\n");
    }
    req.append("\r\n");
    req.append(body);

    size_t sent = 0u;
    while (sent < req.size()) {
        const ssize_t n = ::send(fd, req.data() + sent, req.size() - sent, 0);
        S16_CHECK(n > 0);
        sent += static_cast<size_t>(n);
    }
    return fd;
}

ClientHttpResponse read_http_response(int fd, int timeout_ms = 180000) {
    std::string raw;
    char buf[8192];
    while (true) {
        struct pollfd pfd{};
        pfd.fd     = fd;
        pfd.events = POLLIN;
        const int pr = ::poll(&pfd, 1u, timeout_ms);
        S16_CHECK(pr > 0);
        const ssize_t n = ::recv(fd, buf, sizeof(buf), 0);
        if (n <= 0) break;
        raw.append(buf, static_cast<size_t>(n));
    }
    ::close(fd);

    ClientHttpResponse out;
    const size_t hend = raw.find("\r\n\r\n");
    S16_CHECK(hend != std::string::npos);
    out.raw_headers = raw.substr(0u, hend);
    const std::string raw_body = raw.substr(hend + 4u);

    const size_t sp1 = out.raw_headers.find(' ');
    S16_CHECK(sp1 != std::string::npos);
    out.status_code = static_cast<int>(std::strtol(out.raw_headers.c_str() + sp1 + 1u, nullptr, 10));

    std::string lower_hdr = out.raw_headers;
    for (char& c : lower_hdr) {
        if (c >= 'A' && c <= 'Z') c = static_cast<char>(c - 'A' + 'a');
    }

    if (lower_hdr.find("transfer-encoding: chunked") != std::string::npos) {
        S16_CHECK(raw_body.ends_with("0\r\n\r\n"));
        size_t pos = 0u;
        while (pos < raw_body.size()) {
            const size_t crlf = raw_body.find("\r\n", pos);
            S16_CHECK(crlf != std::string::npos);
            const std::string hex_sz = raw_body.substr(pos, crlf - pos);
            const unsigned long csz = std::strtoul(hex_sz.c_str(), nullptr, 16);
            pos = crlf + 2u;
            if (csz == 0ul) break;
            S16_CHECK(pos + csz + 2u <= raw_body.size());
            out.body.append(raw_body.data() + pos, csz);
            pos += csz + 2u;
        }
    } else {
        out.body = raw_body;
    }
    return out;
}

ClientHttpResponse http_request_raw(
    uint16_t port, std::string_view method, std::string_view target, std::string_view body = {},
    std::string_view content_type = "application/json", const HttpHeaders& extra_headers = {})
{
    return read_http_response(open_http_request(port, method, target, body, content_type, extra_headers));
}

struct ParsedSseEvent {
    std::string event_type{};
    std::string data{};
};

std::vector<ParsedSseEvent> parse_sse_stream(std::string_view sse_text) {
    std::vector<ParsedSseEvent> events;
    size_t pos = 0u;
    while (pos < sse_text.size()) {
        size_t sep = sse_text.find("\n\n", pos);
        if (sep == std::string_view::npos) sep = sse_text.size();
        std::string_view block = sse_text.substr(pos, sep - pos);
        pos = sep + 2u;
        if (block.empty()) continue;

        ParsedSseEvent ev;
        size_t lpos = 0u;
        while (lpos < block.size()) {
            size_t nl = block.find('\n', lpos);
            if (nl == std::string_view::npos) nl = block.size();
            std::string_view line = block.substr(lpos, nl - lpos);
            lpos = nl + 1u;
            if (!line.empty() && line.back() == '\r') line.remove_suffix(1u);
            if (line.substr(0u, 7u) == "event: ") {
                ev.event_type = std::string(line.substr(7u));
            } else if (line.substr(0u, 6u) == "data: ") {
                ev.data = std::string(line.substr(6u));
            }
        }
        if (!ev.data.empty() || !ev.event_type.empty()) {
            events.push_back(std::move(ev));
        }
    }
    return events;
}

/* ============================================================================
 * 2. Scriptable In-Process C ABI v1 Test Double (`s16_engine_s`)
 * ============================================================================ */

} // namespace

struct s16_engine_s {
    TiktokenTokenizer tok = TiktokenTokenizer::build_synthetic();
    std::mutex        mu;

    struct ActiveSlot {
        uint64_t                 req_id = 0ULL;
        std::deque<MarkedToken>  planned{};
        uint32_t                 prompt_len  = 0u;
        uint32_t                 cached_toks = 0u;
        uint32_t                 emitted     = 0u;
        uint32_t                 max_toks    = 256u;
    };

    std::vector<ActiveSlot>            active;
    std::vector<std::vector<int32_t>>  submitted_prompts;
    std::vector<s16_submit_opts_t>     submitted_opts;
    std::vector<std::string>           registered_grammars;
    std::vector<s16_image_ref_t>       submitted_images;
    std::atomic<uint64_t>              cancelled_count{0};
    std::atomic<uint64_t>              steps_count{0};
    std::atomic<uint64_t>              emitted_total{0};
    std::atomic<int>                   worker_steps_before_shutdown{-1};
    uint16_t                           max_step_burst = 3u;

    /* Next scripted XTML token stream (or default reasoning + response + tool call) */
    std::deque<std::vector<MarkedToken>> scripted_queue;

    void enqueue_xtml_reply(
        std::string_view reasoning,
        std::string_view content,
        std::string_view tool_name = {},
        std::string_view str_arg_key = {},
        std::string_view str_arg_val = {},
        std::string_view num_arg_key = {},
        std::string_view num_arg_lit = {},
        const std::vector<std::pair<std::string, std::string>>& additional_calls = {})
    {
        std::lock_guard<std::mutex> lk(mu);
        const auto& sp = tok.specials();
        std::vector<MarkedToken> seq;

        auto ord = [&](std::string_view s) {
            for (int32_t id : tok.encode_ordinary(s, 1u)) {
                seq.push_back(MarkedToken{id, 0u});
            }
        };
        auto spec = [&](int32_t id) {
            seq.push_back(MarkedToken{id, S16_TOK_FLAG_IS_SPECIAL});
        };

        if (!reasoning.empty()) {
            ord(reasoning);
        }
        spec(sp.xtml_close); ord("think"); spec(sp.xtml_sep);
        spec(sp.xtml_open);  ord("response"); spec(sp.xtml_sep);
        if (!content.empty()) {
            ord(content);
        }
        spec(sp.xtml_close); ord("response"); spec(sp.xtml_sep);

        if (!tool_name.empty()) {
            spec(sp.xtml_open); ord("tools"); spec(sp.xtml_sep);
            spec(sp.xtml_open);
            ord("call tool=\"" + escape_xtml_attr(tool_name) + "\" index=\"1\"");
            spec(sp.xtml_sep);

            if (!str_arg_key.empty()) {
                spec(sp.xtml_open);
                ord("argument key=\"" + escape_xtml_attr(str_arg_key) + "\" type=\"string\"");
                spec(sp.xtml_sep);
                ord(str_arg_val);
                spec(sp.xtml_close); ord("argument"); spec(sp.xtml_sep);
            }
            if (!num_arg_key.empty()) {
                spec(sp.xtml_open);
                ord("argument key=\"" + escape_xtml_attr(num_arg_key) + "\" type=\"number\"");
                spec(sp.xtml_sep);
                ord(num_arg_lit);
                spec(sp.xtml_close); ord("argument"); spec(sp.xtml_sep);
            }

            spec(sp.xtml_close); ord("call"); spec(sp.xtml_sep);
            int next = 2;
            for (const auto& [name, json] : additional_calls) {
                spec(sp.xtml_open);
                ord("call tool=\"" + escape_xtml_attr(name) + "\" index=\"" + std::to_string(next++) + "\"");
                spec(sp.xtml_sep);
                if (!json.empty()) {
                    spec(sp.xtml_open); ord("json"); spec(sp.xtml_sep);
                    ord(json);
                    spec(sp.xtml_close); ord("json"); spec(sp.xtml_sep);
                }
                spec(sp.xtml_close); ord("call"); spec(sp.xtml_sep);
            }
            spec(sp.xtml_close); ord("tools"); spec(sp.xtml_sep);
        }

        spec(sp.xtml_close); ord("message"); spec(sp.xtml_sep);
        spec(sp.eos);
        scripted_queue.push_back(std::move(seq));
    }
};

namespace {

uint32_t mock_abi_version() { return S16_ABI_VERSION; }
const char* mock_status_str(s16_status_t st) {
    return (st == S16_OK) ? "S16_OK" : "S16_ERR";
}
s16_status_t mock_create(const s16_init_cfg_t*, s16_engine_t** out) {
    *out = new s16_engine_s();
    return S16_OK;
}
void mock_destroy(s16_engine_t* e) { delete e; }

s16_status_t mock_info(const s16_engine_t*, s16_engine_info_t* out) {
    std::memset(out, 0, sizeof(*out));
    out->abi_version   = S16_ABI_VERSION;
    out->world_size    = 16u;
    out->rank          = 0u;
    out->ep_size       = 2u;
    out->moe_tp_size   = 8u;
    out->num_layers    = 93u;
    out->hidden_size   = 7168u;
    out->vocab_size    = S16_K31_VOCAB_SIZE;
    out->max_model_len = S16_K31_MAX_POSITION_EMBEDDINGS;
    out->kv_pool_tokens= S16_K31_VERIFIED_KV_POOL_TOKENS;
    out->max_slots     = 64u;
    out->max_tree_nodes= 24u;
    out->capabilities  = S16_CAP_SIM_FABRIC | S16_CAP_OWNER_CACHE_8 |
                         S16_CAP_DELTA_LOG_KDA | S16_CAP_DSPARK_TREE |
                         S16_CAP_RADIX_KDA_SNAP | S16_CAP_MOONVIT3D |
                         S16_CAP_JSON_GRAMMAR;
    std::snprintf(out->model_id, sizeof(out->model_id), "kimi_k31_pro");
    return S16_OK;
}

s16_status_t mock_submit_mm(
    s16_engine_t* e,
    const int32_t* token_ids,
    uint32_t num_tokens,
    const s16_image_ref_t* images,
    uint32_t num_images,
    const s16_submit_opts_t* opts)
{
    std::lock_guard<std::mutex> lk(e->mu);
    std::vector<int32_t> prompt(token_ids, token_ids + num_tokens);

    /* Simulate Longest-Common-Prefix cache hit against prior submitted prompts */
    uint32_t best_lcp = 0u;
    for (size_t i = 0; i < e->submitted_prompts.size(); ++i) {
        const auto& prior = e->submitted_opts[i];
        if (((opts->req_flags | prior.req_flags) & S16_REQ_FLAG_NO_PREFIX_CACHE) ||
            prior.cache_salt_hash != opts->cache_salt_hash) continue;
        const auto& prev = e->submitted_prompts[i];
        uint32_t lcp = 0u;
        const size_t lim = std::min(prev.size(), prompt.size());
        while (lcp < lim && prev[lcp] == prompt[lcp]) ++lcp;
        if (lcp > best_lcp) best_lcp = lcp;
    }
    e->submitted_prompts.push_back(prompt);
    e->submitted_opts.push_back(*opts);

    for (uint32_t i = 0u; i < num_images; ++i) {
        e->submitted_images.push_back(images[i]);
    }

    s16_engine_s::ActiveSlot slot{};
    slot.req_id      = opts->request_id;
    slot.prompt_len  = num_tokens;
    slot.cached_toks = best_lcp;
    slot.max_toks    = (opts->max_new_tokens > 0u) ? opts->max_new_tokens : 256u;

    if (!e->scripted_queue.empty()) {
        auto vec = std::move(e->scripted_queue.front());
        e->scripted_queue.pop_front();
        for (const auto& mt : vec) slot.planned.push_back(mt);
    } else {
        const auto& sp = e->tok.specials();
        if ((opts->req_flags & S16_REQ_FLAG_THINKING_ON) != 0u) {
            for (int32_t id : e->tok.encode_ordinary("quick thought", 1u)) {
                slot.planned.push_back(MarkedToken{id, 0u});
            }
            slot.planned.push_back(MarkedToken{sp.xtml_close, S16_TOK_FLAG_IS_SPECIAL});
            for (int32_t id : e->tok.encode_ordinary("think", 1u)) {
                slot.planned.push_back(MarkedToken{id, 0u});
            }
            slot.planned.push_back(MarkedToken{sp.xtml_sep, S16_TOK_FLAG_IS_SPECIAL});
            slot.planned.push_back(MarkedToken{sp.xtml_open, S16_TOK_FLAG_IS_SPECIAL});
            for (int32_t id : e->tok.encode_ordinary("response", 1u)) {
                slot.planned.push_back(MarkedToken{id, 0u});
            }
            slot.planned.push_back(MarkedToken{sp.xtml_sep, S16_TOK_FLAG_IS_SPECIAL});
        }
        for (int32_t id : e->tok.encode_ordinary("ok from spark16", 1u)) {
            slot.planned.push_back(MarkedToken{id, 0u});
        }
        slot.planned.push_back(MarkedToken{sp.xtml_close, S16_TOK_FLAG_IS_SPECIAL});
        for (int32_t id : e->tok.encode_ordinary("response", 1u)) {
            slot.planned.push_back(MarkedToken{id, 0u});
        }
        slot.planned.push_back(MarkedToken{sp.xtml_sep, S16_TOK_FLAG_IS_SPECIAL});
        slot.planned.push_back(MarkedToken{sp.eos, S16_TOK_FLAG_IS_SPECIAL});
    }

    e->active.push_back(std::move(slot));
    return S16_OK;
}

s16_status_t mock_submit(
    s16_engine_t* e,
    const int32_t* token_ids,
    uint32_t num_tokens,
    const s16_submit_opts_t* opts)
{
    return mock_submit_mm(e, token_ids, num_tokens, nullptr, 0u, opts);
}

s16_status_t mock_step(
    s16_engine_t* e,
    s16_step_token_t* out_tokens,
    uint32_t max_out_tokens,
    uint32_t* out_num_tokens)
{
    const int rem = e->worker_steps_before_shutdown.load();
    if (rem >= 0) {
        if (rem == 0) return S16_ERR_NOT_FOUND; /* Simulated CMD_SHUTDOWN */
        e->worker_steps_before_shutdown.fetch_sub(1);
        if (out_num_tokens) *out_num_tokens = 0u;
        return S16_OK;
    }

    std::this_thread::sleep_for(std::chrono::microseconds(400));
    std::lock_guard<std::mutex> lk(e->mu);
    e->steps_count.fetch_add(1ULL);

    uint32_t written = 0u;
    for (size_t si = 0u; si < e->active.size() && written < max_out_tokens;) {
        auto& sl = e->active[si];
        /* Emit up to max_step_burst speculative tree-accepted tokens per step. */
        uint16_t burst = 0u;
        bool finished = false;
        while (!sl.planned.empty() && burst < e->max_step_burst && written < max_out_tokens) {
            const MarkedToken mt = sl.planned.front();
            sl.planned.pop_front();
            ++sl.emitted;
            ++burst;

            s16_step_token_t st{};
            st.request_id           = sl.req_id;
            st.slot                 = static_cast<int32_t>(si);
            st.seq_pos              = static_cast<int32_t>(sl.prompt_len + sl.emitted - 1u);
            st.token_id             = mt.token_id;
            st.token_flags          = mt.token_flags | S16_TOK_FLAG_SPEC_ACCEPTED;
            st.draft_tree_size      = 8u;
            st.accepted_in_step     = burst;
            st.prompt_tokens        = sl.prompt_len;
            st.cached_prefix_tokens = sl.cached_toks;

            if (mt.is_genuine_special() && mt.token_id == S16_TOK_EOS) {
                st.token_flags |= S16_TOK_FLAG_FINISHED_EOS;
                finished = true;
            } else if (sl.emitted >= sl.max_toks || sl.planned.empty()) {
                st.token_flags |= S16_TOK_FLAG_FINISHED_LENGTH;
                finished = true;
            }

            out_tokens[written++] = st;
            e->emitted_total.fetch_add(1ULL);
            if (finished) break;
        }
        if (finished) {
            e->active.erase(e->active.begin() + static_cast<std::ptrdiff_t>(si));
        } else {
            ++si;
        }
    }

    if (out_num_tokens) *out_num_tokens = written;
    return S16_OK;
}

s16_status_t mock_idle_tick(s16_engine_t*, uint32_t) { return S16_OK; }

s16_status_t mock_cancel(s16_engine_t* e, uint64_t req_id) {
    std::lock_guard<std::mutex> lk(e->mu);
    for (auto it = e->active.begin(); it != e->active.end(); ++it) {
        if (it->req_id == req_id) {
            e->active.erase(it);
            e->cancelled_count.fetch_add(1ULL);
            return S16_OK;
        }
    }
    return S16_ERR_NOT_FOUND;
}

s16_status_t mock_metrics(const s16_engine_t* e, s16_metrics_t* out) {
    std::memset(out, 0, sizeof(*out));
    out->steps_total          = e->steps_count.load();
    out->emitted_tokens_total = e->emitted_total.load();
    out->mean_accept_len      = 3.0f;
    out->max_vrm_acpitz_c     = 72.5f;
    return S16_OK;
}

s16_status_t mock_set_pace(s16_engine_t*, uint64_t) { return S16_OK; }

s16_status_t mock_set_grammar(
    s16_engine_t* e,
    uint64_t,
    const char* schema_utf8,
    uint32_t schema_len)
{
    std::lock_guard<std::mutex> lk(e->mu);
    e->registered_grammars.emplace_back(schema_utf8, schema_len);
    return S16_OK;
}

s16_api_table_t make_mock_api_table() {
    s16_api_table_t t{};
    t.abi_version              = &mock_abi_version;
    t.status_str               = &mock_status_str;
    t.engine_create            = &mock_create;
    t.engine_destroy           = &mock_destroy;
    t.engine_info              = &mock_info;
    t.engine_submit            = &mock_submit;
    t.engine_submit_multimodal = &mock_submit_mm;
    t.engine_step              = &mock_step;
    t.engine_idle_tick         = &mock_idle_tick;
    t.engine_cancel            = &mock_cancel;
    t.engine_metrics           = &mock_metrics;
    t.set_pace_deadline_us     = &mock_set_pace;
    t.set_request_grammar      = &mock_set_grammar;
    return t;
}

/* ============================================================================
 * 3. Part A: In-Process ABI Double Live TCP HTTP/1.1 & SSE End-to-End Tests
 * ============================================================================ */

void test_remote_bind_guardrail_and_worker_mode() {
    const s16_api_table_t api = make_mock_api_table();
    s16_engine_s eng;

    /* 1. Attempting 0.0.0.0 without allow_remote_bind MUST fail closed! */
    HttpServerConfig bad_cfg{};
    bad_cfg.host              = "0.0.0.0";
    bad_cfg.port              = 0u;
    bad_cfg.allow_remote_bind = false;

    HttpServer bad_srv(api, &eng, bad_cfg);
    std::string err;
    S16_CHECK(!bad_srv.start(&err));
    S16_CHECK(err.find("--allow-remote-bind") != std::string::npos);

    /* 2. Worker lockstep loop opens ZERO ports and exits cleanly on CMD_SHUTDOWN */
    eng.worker_steps_before_shutdown.store(5);
    const int wrc = run_worker_lockstep_loop(api, &eng, nullptr);
    S16_CHECK(wrc == 0);
    S16_CHECK(eng.worker_steps_before_shutdown.load() == 0);
}

void test_openai_chat_sync_sse_lru_grammar_and_vision() {
    const s16_api_table_t api = make_mock_api_table();
    s16_engine_s eng;

    HttpServerConfig cfg{};
    cfg.host              = "127.0.0.1";
    cfg.port              = 0u; /* Ephemeral OS port */
    cfg.http_threads      = 6u;
    cfg.smooth_sse_pacing = true;

    HttpServer srv(api, &eng, cfg);
    std::string err;
    S16_CHECK(srv.start(&err));
    const uint16_t port = srv.bound_port();
    S16_CHECK(port > 0u);

    /* 1. GET /health & GET /v1/models */
    const auto h_res = http_request_raw(port, "GET", "/health");
    S16_CHECK(h_res.status_code == 200);
    JsonValue hj;
    S16_CHECK(JsonValue::parse(h_res.body, hj));
    S16_CHECK(hj.get_or_null("status").as_string() == "ok");
    S16_CHECK(hj.get_or_null("world_size").as_int64() == 16);
    S16_CHECK(hj.get_or_null("ep_size").as_int64() == 2);
    S16_CHECK(hj.get_or_null("moe_tp_size").as_int64() == 8);

    const auto m_res = http_request_raw(port, "GET", "/v1/models");
    S16_CHECK(m_res.status_code == 200);
    JsonValue mj;
    S16_CHECK(JsonValue::parse(m_res.body, mj));
    S16_CHECK(mj.get_or_null("data").as_array()[0].get_or_null("id").as_string() == "kimi_k31_pro");

    /* 2. Turn 1: Streaming SSE `/v1/chat/completions` with reasoning + reply + tool_calls */
    eng.enqueue_xtml_reply(
        "Need to query weather API for Tokyo.",
        "Checking Tokyo weather now.",
        "get_weather",
        "city", "Tokyo \"JP\"",
        "days", "3");

    const std::string req1_body = R"({
        "model": "kimi_k31_pro",
        "stream": true,
        "stream_options": {"include_usage": true},
        "logprobs": true,
        "reasoning_effort": "high",
        "tools": [{"type": "function", "function": {"name": "get_weather", "parameters": {"type": "object"}}}],
        "messages": [{"role": "user", "content": "Weather in Tokyo?"}]
    })";

    const auto sse_res = http_request_raw(port, "POST", "/v1/chat/completions", req1_body);
    S16_CHECK(sse_res.status_code == 200);
    const auto events = parse_sse_stream(sse_res.body);
    S16_CHECK(events.size() >= 4u);
    S16_CHECK(events.back().data == "[DONE]");

    size_t logprob_count = 0u;
    std::string sse_reasoning;
    std::string sse_content;
    std::string sse_tool_name;
    std::string sse_tool_id;
    std::string sse_tool_args;
    std::string sse_finish;
    int64_t     sse_prompt_toks = -1;

    for (const auto& ev : events) {
        if (ev.data == "[DONE]") break;
        JsonValue chunk;
        S16_CHECK(JsonValue::parse(ev.data, chunk));
        const auto& choices = chunk.get_or_null("choices").as_array();
        if (!choices.empty()) {
            const JsonValue& ch0 = choices[0];
            if (const auto* lp = ch0.find("logprobs"))
                logprob_count += lp->get_or_null("content").as_array().size();
            if (ch0.get_or_null("finish_reason").is_string()) {
                sse_finish = ch0.get_or_null("finish_reason").as_string();
            }
            const JsonValue& delta = ch0.get_or_null("delta");
            sse_reasoning += delta.get_or_null("reasoning_content").as_string();
            sse_content   += delta.get_or_null("content").as_string();
            const auto& tcs = delta.get_or_null("tool_calls").as_array();
            for (const auto& tc : tcs) {
                if (tc.get_or_null("id").is_string()) sse_tool_id = tc.get_or_null("id").as_string();
                const JsonValue& fn = tc.get_or_null("function");
                if (fn.get_or_null("name").is_string()) {
                    sse_tool_name = fn.get_or_null("name").as_string();
                }
                sse_tool_args += fn.get_or_null("arguments").as_string();
            }
        }
        if (chunk.contains("usage") && chunk.get_or_null("usage").is_object()) {
            sse_prompt_toks = chunk.get_or_null("usage").get_or_null("prompt_tokens").as_int64();
        }
    }

    S16_CHECK(sse_reasoning == "Need to query weather API for Tokyo.");
    S16_CHECK(sse_content   == "Checking Tokyo weather now.");
    S16_CHECK(sse_tool_name == "get_weather");
    S16_CHECK(sse_finish    == "tool_calls");
    S16_CHECK(sse_prompt_toks > 0);

    /* Verify prompt_tokens == submitted_len - 3 (exact 3-token generation prompt stub subtracted!) */
    {
        std::lock_guard<std::mutex> lk(eng.mu);
        S16_CHECK(eng.submitted_prompts.size() == 1u);
        S16_CHECK(static_cast<size_t>(sse_prompt_toks) + 3u == eng.submitted_prompts[0].size());
    }

    S16_CHECK(logprob_count > 0u);
    JsonValue parsed_targs;
    S16_CHECK(JsonValue::parse(sse_tool_args, parsed_targs));
    S16_CHECK(parsed_targs.get_or_null("city").as_string() == "Tokyo \"JP\"");
    S16_CHECK(parsed_targs.get_or_null("days").as_int64() == 3);

    /* 3. Turn 2 (Sync): Client strips `reasoning_content` when sending tool result!
     *    Verify SHA-256 <think> LRU transparently re-attaches Turn-1 reasoning AND hits prefix cache! */
    eng.enqueue_xtml_reply("Synthesizing 3-day forecast.", "Sunny and 22C in Tokyo!");

    JsonValue turn2_req = JsonValue::make_object();
    turn2_req.set("model", "kimi_k31_pro");
    turn2_req.set("stream", false);
    turn2_req.set("reasoning_effort", "high");
    JsonValue t1_tools;
    S16_CHECK(JsonValue::parse(
        R"([{"type":"function","function":{"name":"get_weather","parameters":{"type":"object"}}}])",
        t1_tools));
    turn2_req.set("tools", t1_tools);

    JsonValue m0 = JsonValue::make_object();
    m0.set("role", "user");
    m0.set("content", "Weather in Tokyo?");

    JsonValue m1 = JsonValue::make_object();
    m1.set("role", "assistant");
    m1.set("content", sse_content);
    /* Deliberately OMIT `reasoning_content`! */
    JsonValue fn_obj = JsonValue::make_object();
    fn_obj.set("name", sse_tool_name);
    fn_obj.set("arguments", sse_tool_args);
    JsonValue tc_item = JsonValue::make_object();
    tc_item.set("id", sse_tool_id);
    tc_item.set("type", "function");
    tc_item.set("function", std::move(fn_obj));
    m1.set("tool_calls", JsonValue::Array{std::move(tc_item)});

    JsonValue m2 = JsonValue::make_object();
    m2.set("role", "tool");
    m2.set("tool_call_id", sse_tool_id);
    m2.set("content", "{\"temp_c\": 22, \"sky\": \"sunny\"}");

    turn2_req.set("messages", JsonValue::Array{std::move(m0), std::move(m1), std::move(m2)});

    turn2_req.set("return_token_ids", true);
    JsonValue invalid_req;
    S16_CHECK(JsonValue::parse(req1_body, invalid_req));
    for (double width : {0.0, 1.5, 33.0}) {
        invalid_req.set("max_spec_tree_nodes", width);
        S16_CHECK(http_request_raw(port, "POST", "/v1/chat/completions",
                                   invalid_req.dump_compact()).status_code == 400);
    }
    turn2_req.set("max_spec_tree_nodes", 1.0);
    const auto sync_res =
        http_request_raw(port, "POST", "/v1/chat/completions", turn2_req.dump_compact());
    S16_CHECK(sync_res.status_code == 200);
    JsonValue sync_j;
    S16_CHECK(JsonValue::parse(sync_res.body, sync_j));
    S16_CHECK(sync_j.get_or_null("choices").as_array()[0].get_or_null("token_ids").as_array().size()
              == sync_j.get_or_null("usage").get_or_null("completion_tokens").as_uint64());
    const JsonValue& msg2 =
        sync_j.get_or_null("choices").as_array()[0].get_or_null("message");
    S16_CHECK(msg2.get_or_null("reasoning_content").as_string() == "Synthesizing 3-day forecast.");
    S16_CHECK(msg2.get_or_null("content").as_string() == "Sunny and 22C in Tokyo!");
    S16_CHECK(sync_j.get_or_null("usage")
                    .get_or_null("prompt_tokens_details")
                    .get_or_null("cached_tokens").as_int64() > 20);
    S16_CHECK(srv.think_cache().hits() >= 1ULL);

    /* Verify Turn 2's submitted tokens literally contain the restored Turn-1 <think> text! */
    {
        std::lock_guard<std::mutex> lk(eng.mu);
        S16_CHECK(eng.submitted_prompts.size() == 2u);
        const std::string decoded_t2 = srv.tokenizer().decode(eng.submitted_prompts[1]);
        S16_CHECK(decoded_t2.find("<|open|>think<|sep|>Need to query weather API for Tokyo.<|close|>think<|sep|>")
                  != std::string::npos);
    }

    /* 4. JSON Schema (`response_format`) + Multimodal PNG (`image_url`) submission */
    DecodedImage tiny_img;
    tiny_img.width  = 28u;
    tiny_img.height = 28u;
    tiny_img.rgb_hwc.assign(28u * 28u * 3u, 128u);
    const auto png_vec = encode_rgb_to_png(tiny_img);
    const std::string png_uri =
        "data:image/png;base64," + base64_encode(png_vec.data(), png_vec.size());

    eng.enqueue_xtml_reply("Analyzing 28x28 patch.", R"({"label":"gray_square"})");

    const std::string mm_body =
        R"({"model":"kimi_k31_pro","response_format":{"type":"json_schema","json_schema":{"schema":{"type":"object","properties":{"label":{"type":"string"}},"required":["label"],"additionalProperties":false}}},"messages":[{"role":"user","content":[{"type":"text","text":"Classify:"},{"type":"image_url","image_url":{"url":")" +
        png_uri + R"("}}]}]})";

    const auto mm_res = http_request_raw(port, "POST", "/v1/chat/completions", mm_body);
    S16_CHECK(mm_res.status_code == 200);
    {
        std::lock_guard<std::mutex> lk(eng.mu);
        S16_CHECK(eng.registered_grammars.size() == 3u);
        S16_CHECK(eng.registered_grammars.front().find("s16_tool_choice") != std::string::npos);
        S16_CHECK(eng.registered_grammars.back().find("s16_tool_choice") == std::string::npos);
        S16_CHECK(eng.submitted_images.size() == 1u);
        S16_CHECK(eng.submitted_images[0].width == 28u &&
                  eng.submitted_images[0].height == 28u &&
                  eng.submitted_images[0].num_media_pad_tokens == 1u);
    }

    /* 5. GET /metrics (Prometheus + JSON) */
    const auto prom_res = http_request_raw(port, "GET", "/metrics");
    S16_CHECK(prom_res.status_code == 200);
    S16_CHECK(prom_res.body.find("s16_ep_size 2\n") != std::string::npos);
    S16_CHECK(prom_res.body.find("s16_moe_tp_size 8\n") != std::string::npos);
    S16_CHECK(prom_res.body.find("s16_think_lru_hits_total 1") != std::string::npos);
    S16_CHECK(prom_res.body.find("s16_grammar_requests_total 3") != std::string::npos);

    const auto mjson_res = http_request_raw(port, "GET", "/metrics?format=json");
    S16_CHECK(mjson_res.status_code == 200);
    JsonValue met_j;
    S16_CHECK(JsonValue::parse(mjson_res.body, met_j));
    S16_CHECK(met_j.get_or_null("ep_size").as_int64() == 2);
    S16_CHECK(met_j.get_or_null("moe_tp_size").as_int64() == 8);
    S16_CHECK(met_j.get_or_null("think_lru_hits_total").as_int64() == 1);

    srv.stop();
}

void test_openai_responses_and_anthropic_messages_e2e() {
    const s16_api_table_t api = make_mock_api_table();
    s16_engine_s eng;

    HttpServerConfig cfg{};
    cfg.host = "127.0.0.1";
    cfg.port = 0u;
    HttpServer srv(api, &eng, cfg);
    S16_CHECK(srv.start());
    const uint16_t port = srv.bound_port();

    /* 1. OpenAI Responses API Turn 1 + `previous_response_id` Turn 2 SSE + GET + DELETE */
    eng.enqueue_xtml_reply("Remembering code 7391.", "Stored secret code 7391.");
    const auto r1 = http_request_raw(
        port, "POST", "/v1/responses",
        R"({"model":"kimi_k31_pro","instructions":"Be concise.","input":"Remember 7391"})");
    S16_CHECK(r1.status_code == 200);
    JsonValue r1j;
    S16_CHECK(JsonValue::parse(r1.body, r1j));
    const std::string resp1_id = r1j.get_or_null("id").as_string();
    S16_CHECK(!resp1_id.empty());
    S16_CHECK(r1j.get_or_null("output_text").as_string() == "Stored secret code 7391.");

    const auto r1_get = http_request_raw(port, "GET", "/v1/responses/" + resp1_id);
    S16_CHECK(r1_get.status_code == 200);

    eng.enqueue_xtml_reply("Recalling from Turn 1.", "The code was 7391.");
    const std::string r2_body =
        R"({"model":"kimi_k31_pro","stream":true,"previous_response_id":")" + resp1_id +
        R"(","input":"What was the code?"})";
    const auto r2_sse = http_request_raw(port, "POST", "/v1/responses", r2_body);
    S16_CHECK(r2_sse.status_code == 200);
    const auto r2_evs = parse_sse_stream(r2_sse.body);
    bool saw_created = false, saw_completed = false;
    std::string r2_stream_txt;
    for (const auto& ev : r2_evs) {
        if (ev.event_type == "response.created") saw_created = true;
        if (ev.event_type == "response.output_text.delta") {
            JsonValue dj;
            S16_CHECK(JsonValue::parse(ev.data, dj));
            r2_stream_txt += dj.get_or_null("delta").as_string();
        }
        if (ev.event_type == "response.completed") saw_completed = true;
    }
    S16_CHECK(saw_created && saw_completed);
    S16_CHECK(r2_stream_txt == "The code was 7391.");

    const auto r1_del = http_request_raw(port, "DELETE", "/v1/responses/" + resp1_id);
    S16_CHECK(r1_del.status_code == 200);
    const auto r1_gone = http_request_raw(port, "GET", "/v1/responses/" + resp1_id);
    S16_CHECK(r1_gone.status_code == 404);

    /* 2. Anthropic `/v1/messages` & `/v1/messages/count_tokens` (Claude Code SSE protocol!) */
    const std::string anth_req = R"({
        "model": "kimi_k31_pro",
        "max_tokens": 512,
        "stream": true,
        "system": [{"type": "text", "text": "You are Claude Code powered by spark16-fast."}],
        "thinking": {"type": "enabled", "budget_tokens": 16000},
        "tools": [{"name": "bash", "description": "Run shell", "input_schema": {"type": "object", "properties": {"cmd": {"type": "string"}}}}],
        "messages": [
            {"role": "user", "content": "List files"},
            {"role": "assistant", "content": [
                {"type": "thinking", "thinking": "Run ls and pwd."},
                {"type": "tool_use", "id": "toolu_1", "name": "bash", "input": {"cmd": "ls"}},
                {"type": "tool_use", "id": "toolu_2", "name": "bash", "input": {"cmd": "pwd"}}
            ]},
            {"role": "user", "content": [
                {"type": "tool_result", "tool_use_id": "toolu_2", "content": "/workspace"},
                {"type": "tool_result", "tool_use_id": "toolu_1", "content": "Makefile"},
                {"type": "text", "text": "Now run tests"}
            ]}
        ]
    })";

    const auto cnt_res = http_request_raw(port, "POST", "/v1/messages/count_tokens", anth_req);
    S16_CHECK(cnt_res.status_code == 200);
    JsonValue cnt_j;
    S16_CHECK(JsonValue::parse(cnt_res.body, cnt_j));
    S16_CHECK(cnt_j.get_or_null("input_tokens").as_int64() > 20);

    eng.enqueue_xtml_reply(
        "Executing make test-all.",
        "Running test suite.",
        "bash",
        "cmd", "make test-all");

    const auto anth_sse = http_request_raw(port, "POST", "/v1/messages", anth_req);
    S16_CHECK(anth_sse.status_code == 200);
    const auto a_evs = parse_sse_stream(anth_sse.body);

    std::string a_thinking, a_text, a_tool_json, a_stop_reason;
    bool saw_msg_start = false, saw_sig = false, saw_msg_stop = false;
    for (const auto& ev : a_evs) {
        JsonValue j;
        S16_CHECK(JsonValue::parse(ev.data, j));
        if (ev.event_type == "message_start") saw_msg_start = true;
        if (ev.event_type == "message_stop")  saw_msg_stop  = true;
        if (ev.event_type == "content_block_delta") {
            const JsonValue& d = j.get_or_null("delta");
            const std::string dt = d.get_or_null("type").as_string();
            if (dt == "thinking_delta")   a_thinking  += d.get_or_null("thinking").as_string();
            if (dt == "signature_delta")  saw_sig      = true;
            if (dt == "text_delta")       a_text      += d.get_or_null("text").as_string();
            if (dt == "input_json_delta") a_tool_json += d.get_or_null("partial_json").as_string();
        }
        if (ev.event_type == "message_delta") {
            a_stop_reason = j.get_or_null("delta").get_or_null("stop_reason").as_string();
        }
    }

    S16_CHECK(saw_msg_start && saw_sig && saw_msg_stop);
    S16_CHECK(a_thinking    == "Executing make test-all.");
    S16_CHECK(a_text        == "Running test suite.");
    S16_CHECK(a_stop_reason == "tool_use");
    JsonValue parsed_cmd;
    S16_CHECK(JsonValue::parse(a_tool_json, parsed_cmd));
    S16_CHECK(parsed_cmd.get_or_null("cmd").as_string() == "make test-all");

    /* 3. Concurrent multi-client stress (8 parallel threads) */
    std::vector<std::thread> clients;
    std::atomic<int> ok_clients{0};
    for (int c = 0; c < 8; ++c) {
        clients.emplace_back([&, c]() {
            const std::string b =
                R"({"model":"kimi_k31_pro","stream":true,"messages":[{"role":"user","content":"concurrent )" +
                std::to_string(c) + R"("}]})";
            const auto r = http_request_raw(port, "POST", "/v1/chat/completions", b);
            if (r.status_code == 200 && r.body.find("[DONE]") != std::string::npos) {
                ok_clients.fetch_add(1);
            }
        });
    }
    for (auto& th : clients) th.join();
    S16_CHECK(ok_clients.load() == 8);

    srv.stop();
}

JsonValue json(std::string_view text) {
    JsonValue value;
    S16_CHECK(JsonValue::parse(text, value));
    return value;
}

struct ScopedEnv {
    const char* name;
    bool present;
    std::string saved;

    ScopedEnv(const char* name, const char* value = nullptr) : name(name) {
        const char* old = std::getenv(name);
        present = old != nullptr;
        if (old) saved = old;
        S16_CHECK((value ? ::setenv(name, value, 1) : ::unsetenv(name)) == 0);
    }
    ~ScopedEnv() {
        S16_CHECK((present ? ::setenv(name, saved.c_str(), 1) : ::unsetenv(name)) == 0);
    }
};

void test_result_aware_loop_guard() {
    ScopedEnv guard("S16_LOOP_GUARD");
    s16_engine_s eng;
    HttpServerConfig cfg{};
    cfg.port = 0u;
    cfg.smooth_sse_pacing = false;
    HttpServer srv(make_mock_api_table(), &eng, cfg);
    S16_CHECK(srv.start());
    const auto port = srv.bound_port();
    auto post = [&](std::string_view path, const JsonValue& body) {
        const auto reply = http_request_raw(port, "POST", path, body.dump_compact());
        S16_CHECK(reply.status_code == 200);
        return json(reply.body);
    };
    auto counters = [&](uint64_t l1, uint64_t l2) {
        const auto metrics = json(http_request_raw(port, "GET", "/metrics?format=json").body);
        const auto prom = http_request_raw(port, "GET", "/metrics").body;
        auto check = [&](const std::string& key, uint64_t expected) {
            S16_CHECK(metrics.get_or_null(key).as_uint64(UINT64_MAX) == expected);
            S16_CHECK(prom.find("s16_" + key + " " + std::to_string(expected) + "\n") != std::string::npos);
        };
        check("loop_guard_l1_total", l1);
        check("loop_guard_l2_total", l2);
    };
    auto submitted = [&](float presence, float frequency, std::string_view choice = "auto") {
        std::lock_guard<std::mutex> lk(eng.mu);
        S16_CHECK(!eng.submitted_opts.empty() && eng.registered_grammars.size() == eng.submitted_opts.size());
        const auto& opts = eng.submitted_opts.back();
        S16_CHECK(opts.presence_penalty == presence && opts.frequency_penalty == frequency);
        S16_CHECK(((opts.req_flags & S16_REQ_FLAG_PENALIZE_RECENT_TAIL) != 0u) == (presence > 0.f));
        S16_CHECK(json(eng.registered_grammars.back()).get_or_null("s16_tool_choice").as_string() == choice);
        return srv.tokenizer().decode(eng.submitted_prompts.back());
    };
    auto check_notice = [](std::string_view prompt, std::string_view last_result) {
        const auto tail = prompt.rfind(last_result);
        S16_CHECK(tail != std::string_view::npos);
        const auto notice = prompt.find("\n[Loop guard:");
        S16_CHECK(notice == tail + last_result.size() && notice == prompt.rfind("\n[Loop guard:"));
    };
    auto turn = [](JsonValue& body, std::string_view tool, JsonValue args, JsonValue output, bool failed = false) {
        auto& history = *body.find_mut("messages");
        const std::string id = "toolu_" + std::to_string(history.size());
        auto call = JsonValue::make_object({{"type","tool_use"}, {"name",tool}, {"id",id}, {"input",args}});
        auto result = JsonValue::make_object({{"type","tool_result"}, {"tool_use_id",id},
                                              {"content",output}, {"is_error",failed}});
        history.push_back(JsonValue::make_object({{"role","assistant"}, {"content",JsonValue::Array{call}}}));
        history.push_back(JsonValue::make_object({{"role","user"}, {"content",JsonValue::Array{result}}}));
    };

    const auto base = json(R"({
        "messages":[{"role":"user","content":"Fix the build"}],
        "tools":[{"name":"Read","input_schema":{}},{"name":"Edit","input_schema":{}},
                 {"name":"Bash","input_schema":{}}]
    })");
    const auto path = json(R"({"path":"Makefile"})");
    for (const auto* action : {"Edit", "Bash"}) {
        auto work = base;
        turn(work, "Read", path, "build: test");
        turn(work, action, std::string_view(action) == "Edit" ? path : json(R"({"command":"make clean"})"), "ok");
        turn(work, "Read", path, "build: test");
        post("/v1/messages", work);
        S16_CHECK(submitted(0.f, 0.f).find("[Loop guard") == std::string::npos);
    }
    counters(0, 0);

    auto failed = base;
    const auto cmd = json(R"({"command":"make","timeout":10})");
    turn(failed, "Bash", cmd, "missing target", true);
    post("/v1/messages", failed);
    const auto prefix = submitted(0.f, 0.f);
    // A different call ID, key order and text-block representation describe the same failure.
    turn(failed, "Bash", json(R"({"timeout":10,"command":"make"})"),
         json(R"([{"type":"text","text":"missing target"}])"), true);
    const auto count = post("/v1/messages/count_tokens", failed).get_or_null("input_tokens");
    S16_CHECK(count == post("/v1/tokenize", failed).get_or_null("count"));
    auto bypass = failed;
    bypass.set("no_prefix_cache", true);
    S16_CHECK(count == post("/v1/messages", bypass).get_or_null("usage").get_or_null("input_tokens"));
    S16_CHECK(submitted(0.f, 0.f).find("[Loop guard") == std::string::npos);
    counters(0, 0);

    const auto retry = post("/v1/messages", failed);
    S16_CHECK(retry.get_or_null("usage").get_or_null("cache_read_input_tokens").as_uint64() > 0u);
    const auto first = submitted(0.45f, 0.35f);
    S16_CHECK(first.starts_with(prefix));
    check_notice(first, "missing target");
    S16_CHECK(first.find("[Loop guard: identical tool call/result") != std::string::npos);
    counters(1, 0);

    // The double ignores grammar constraints and tries another tool call anyway.
    turn(failed, "Bash", cmd, "missing target", true);
    eng.enqueue_xtml_reply("pivot", "The target is missing.", "Bash", "command", "make");
    const auto pivot = post("/v1/messages", failed);
    const auto second = submitted(0.60f, 0.45f, "none");
    S16_CHECK(second.find("tool_choice=none") != std::string::npos);
    check_notice(second, "missing target");
    S16_CHECK(pivot.get_or_null("stop_reason").as_string() == "end_turn");
    for (const auto& block : pivot.get_or_null("content").as_array()) {
        S16_CHECK(block.get_or_null("type").as_string() != "tool_use");
    }
    counters(1, 1);

    auto resume = failed;
    resume.find_mut("messages")->push_back(json(R"({"role":"user","content":"Try again now"})"));
    turn(resume, "Bash", cmd, "missing target", true);
    post("/v1/messages", resume);
    S16_CHECK(submitted(0.f, 0.f).find("[Loop guard") == std::string::npos);
    counters(1, 1);

    // Distinct calls and results leave repeated status prose as the only signal.
    auto chat = json(R"({
        "tools":[{"type":"function","function":{"name":"Read","parameters":{}}}],
        "messages":[
            {"role":"user","content":"check files"},
            {"role":"assistant","content":"I am reviewing the build scripts to find the missing target.",
             "tool_calls":[{"id":"a","function":{"name":"Read","arguments":{"path":"a"}}}]},
            {"role":"tool","tool_call_id":"a","content":"foo"},
            {"role":"assistant","content":"  I am reviewing the build scripts to find the missing target.\n",
             "tool_calls":[{"id":"b","function":{"name":"Read","arguments":{"path":"b"}}}]},
            {"role":"tool","tool_call_id":"b","content":"bar"}
        ]
    })");
    post("/v1/chat/completions", chat);
    check_notice(submitted(0.45f, 0.35f), "bar");
    chat.find_mut("messages")->push_back(json(R"({"role":"assistant",
        "content":"I am reviewing the build scripts to find the missing target."})"));
    post("/v1/chat/completions", chat);
    S16_CHECK(submitted(0.60f, 0.45f, "none").find("[Loop guard") == std::string::npos);
    counters(2, 2);

    // Responses must not persist a temporary notice as part of a previous tool result.
    auto responses = json(R"({
        "tools":[{"type":"function","name":"Bash","parameters":{}}],
        "input":[{"role":"user","content":"test"},
            {"type":"function_call","call_id":"a","name":"Bash","arguments":{"command":"test"}},
            {"type":"function_call_output","call_id":"a","output":"oops","is_error":true},
            {"type":"function_call","call_id":"b","name":"Bash","arguments":{"command":"test"}},
            {"type":"function_call_output","call_id":"b","output":"oops","is_error":true}]
    })");
    eng.enqueue_xtml_reply("retry", "", "Bash", "command", "test");
    const auto next = post("/v1/responses", responses);
    check_notice(submitted(0.45f, 0.35f), "oops");
    const auto& output = next.get_or_null("output").as_array();
    S16_CHECK(!output.empty() && output.back().get_or_null("type").as_string() == "function_call");
    responses.set("previous_response_id", next.get_or_null("id"));
    responses.set("input", JsonValue::Array{JsonValue::make_object({
        {"type","function_call_output"}, {"call_id",output.back().get_or_null("call_id")},
        {"output","oops"}, {"is_error",true}})});
    post("/v1/responses", responses);
    check_notice(submitted(0.60f, 0.45f, "none"), "oops");
    counters(3, 3);

    // A failed edit leaves the earlier observation relevant.
    auto unchanged = base;
    turn(unchanged, "Read", path, "build: test");
    turn(unchanged, "Edit", path, "permission denied", true);
    turn(unchanged, "Read", path, "build: test");
    post("/v1/messages", unchanged);
    check_notice(submitted(0.45f, 0.35f), "build: test");

    // A changed error bit or output delays escalation until the call-only thresholds.
    auto changing = base;
    turn(changing, "Read", path, "busy", true);
    turn(changing, "Read", path, "busy");
    post("/v1/messages", changing);
    submitted(0.f, 0.f);
    turn(changing, "Read", path, "ready");
    post("/v1/messages", changing);
    submitted(0.45f, 0.35f);
    turn(changing, "Read", path, "done");
    changing.set("tool_choice", json(R"({"type":"any"})"));
    changing.set("presence_penalty", 0.8);
    eng.enqueue_xtml_reply("next", "", "Read", "path", "other");
    post("/v1/messages", changing);
    submitted(0.80f, 0.45f, "required");
    counters(5, 4);

    // Parallel results may arrive in a different order. Match each by ID
    // before comparing outputs, and ignore an incomplete or mismatched run.
    auto parallel = base;
    parallel.set("messages", json(R"([
        {"role":"user","content":"Check both files"},
        {"role":"assistant","tool_calls":[{"id":"p1","name":"Read","arguments":{"path":"a"}},
                                          {"id":"p2","name":"Read","arguments":{"path":"b"}}]},
        {"role":"tool","tool_call_id":"p2","content":"second"},
        {"role":"tool","tool_call_id":"p1","content":"first"},
        {"role":"assistant","tool_calls":[{"id":"p3","name":"Read","arguments":{"path":"a"}},
                                          {"id":"p4","name":"Read","arguments":{"path":"b"}}]},
        {"role":"tool","tool_call_id":"p3","content":"first"},
        {"role":"tool","tool_call_id":"p4","content":"second"}
    ])"));
    post("/v1/chat/completions", parallel);
    check_notice(submitted(0.45f, 0.35f), "second");
    parallel.find_mut("messages")->mutable_array().back().set("tool_call_id", "other");
    post("/v1/chat/completions", parallel);
    submitted(0.f, 0.f);
    counters(6, 4);
    srv.stop();

    for (bool disable_cache : {false, true}) {
        ScopedEnv mode("S16_LOOP_GUARD", disable_cache ? "1" : "0");
        cfg.disable_prefix_cache = disable_cache;
        s16_engine_s isolated;
        HttpServer disabled(make_mock_api_table(), &isolated, cfg);
        S16_CHECK(disabled.start());
        const auto reply = http_request_raw(disabled.bound_port(), "POST", "/v1/messages", failed.dump_compact());
        S16_CHECK(reply.status_code == 200);
        disabled.stop();
        S16_CHECK(isolated.submitted_opts.size() == 1u);
        S16_CHECK(!(isolated.submitted_opts.back().req_flags & S16_REQ_FLAG_PENALIZE_RECENT_TAIL));
        S16_CHECK(isolated.tok.decode(isolated.submitted_prompts.back()).find("[Loop guard") == std::string::npos);
    }
}

void test_cleared_tool_result_prefix_reuse() {
    ScopedEnv policy("S16_SYSTEM_MESSAGE_POLICY"), alias("S16_SYSTEM_MESSAGES");
    const std::string output = "  diagnostic\n" + std::string(16384u, 'x') + "\n";
    constexpr auto marker = "[Old tool result content cleared]";
    auto request = [](JsonValue content, bool failed = false) {
        auto history = json(R"([
            {"role":"system","content":"base"},
            {"role":"user","content":"read the log"},
            {"role":"assistant","content":[
                {"type":"tool_use","id":"toolu_abc123","name":"Read","input":{"path":"log"}}]}
        ])");
        auto result = JsonValue::make_object({{"type", "tool_result"}, {"tool_use_id", "toolu_abc123"},
                                              {"content", std::move(content)}, {"is_error", failed}});
        history.push_back(JsonValue::make_object({{"role", "user"}, {"content", JsonValue::Array{result}}}));
        return JsonValue::make_object({{"messages", std::move(history)}});
    };

    constexpr struct {
        const char *budget, *cis, *s16;
        bool no_prefix_cache;
    } modes[] = {
        {nullptr, nullptr, nullptr, false},
        {nullptr, nullptr, nullptr, true},
        {"0", nullptr, nullptr, false},
        {nullptr, "0", nullptr, false},
        {nullptr, nullptr, "FaLsE", false},
        {nullptr, "NO", "1", false},
        {nullptr, "1", "Off", false},
    };
    for (const auto& [budget, cis, s16, no_prefix_cache] : modes) {
        ScopedEnv mb("S16_TOOL_RESULT_LRU_MB", budget);
        ScopedEnv cis_flag("CIS_PRESERVE_CLEARED_TOOL_RESULTS", cis);
        ScopedEnv s16_flag("S16_PRESERVE_CLEARED_TOOL_RESULTS", s16);
        s16_engine_s eng;
        HttpServerConfig cfg{};
        cfg.port = 0u;
        cfg.smooth_sse_pacing = false;
        cfg.disable_prefix_cache = no_prefix_cache;
        HttpServer srv(make_mock_api_table(), &eng, cfg);
        S16_CHECK(srv.start());
        auto post = [&](std::string_view path, const JsonValue& body) {
            const auto reply = http_request_raw(srv.bound_port(), "POST", path, body.dump_compact());
            S16_CHECK(reply.status_code == 200);
            return json(reply.body);
        };
        auto last_prompt = [&]() {
            std::lock_guard<std::mutex> lk(eng.mu);
            return eng.submitted_prompts.back();
        };
        auto cached = [](const JsonValue& reply) {
            return reply.get_or_null("usage").get_or_null("cache_read_input_tokens").as_uint64(UINT64_MAX);
        };

        const auto first = post("/v1/messages", request(output, true));
        const auto prefix = last_prompt();
        S16_CHECK(cached(first) == 0u);
        S16_CHECK(srv.tokenizer().decode(prefix).find("Error: " + output) != std::string::npos);
        auto turn = request(json(R"([{"type":"text","text":" [Old tool result content cleared]\n"}])"));
        auto& messages = *turn.find_mut("messages");
        messages.push_back(JsonValue::make_object({{"role","assistant"}, {"content", first.get_or_null("content")}}));
        messages.push_back(json(R"({"role":"system","content":"new instructions"})"));
        messages.push_back(json(R"({"role":"user","content":"what changed?"})"));
        const auto second = post("/v1/messages", turn);
        const auto prompt = last_prompt();
        const bool disabled = budget || cis || s16 || no_prefix_cache;
        const auto metrics = json(http_request_raw(srv.bound_port(), "GET", "/metrics?format=json").body);
        const auto prom = http_request_raw(srv.bound_port(), "GET", "/metrics");
        S16_CHECK(prom.status_code == 200);
        S16_CHECK(metrics.contains("think_lru_stores_total") && metrics.contains("think_lru_entries"));
        S16_CHECK(prom.body.find("s16_think_lru_stores_total ") != std::string::npos);
        S16_CHECK(prom.body.find("s16_think_lru_entries ") != std::string::npos);
        for (const auto* key : {"tool_result_lru_hits_total", "tool_result_lru_stores_total", "tool_result_lru_entries"}) {
            const uint64_t expected = disabled ? 0u : 1u;
            S16_CHECK(metrics.get_or_null(key).as_uint64(UINT64_MAX) == expected);
            const auto sample = std::string("s16_") + key + " " + std::to_string(expected) + "\n";
            S16_CHECK(prom.body.find(sample) != std::string::npos);
        }
        if (disabled) {
            S16_CHECK(srv.tokenizer().decode(prompt).find(marker) != std::string::npos);
            if (no_prefix_cache) S16_CHECK(cached(second) == 0u);
            srv.stop();
            continue;
        }
        S16_CHECK(cached(second) == prefix.size());
        S16_CHECK(prompt.size() > prefix.size() && std::equal(prefix.begin(), prefix.end(), prompt.begin()));

        // A plain-string marker must produce the very same tokens across adapters.
        const auto cleared = request(marker);
        const auto count = first.get_or_null("usage").get_or_null("input_tokens").as_uint64();
        S16_CHECK(post("/v1/messages/count_tokens", cleared).get_or_null("input_tokens").as_uint64() == count);
        S16_CHECK(post("/v1/tokenize", cleared).get_or_null("count").as_uint64() == count);
        post("/v1/chat/completions", cleared);
        S16_CHECK(last_prompt() == prefix);
        post("/v1/responses", JsonValue::make_object({{"input", cleared.get_or_null("messages")}}));
        S16_CHECK(last_prompt() == prefix);

        // Anonymous sessions include the leading system and first user prompt only.
        auto different = turn;
        different.set("system", "another project");
        post("/v1/messages", different);
        S16_CHECK(srv.tokenizer().decode(last_prompt()).find(marker) != std::string::npos);
        different = turn;
        different.find_mut("messages")->mutable_array()[1].set("content", "read the other log");
        post("/v1/messages", different);
        S16_CHECK(srv.tokenizer().decode(last_prompt()).find(marker) != std::string::npos);

        // Both clients used the same tool_use_id and first prompt. Empty salt
        // must still select the metadata scope on the second turn.
        auto session = request("sess-a private result");
        session.set("metadata", JsonValue::make_object({{"user_id", "sess-a"}}));
        post("/v1/messages", session);
        const auto session_prefix = last_prompt();
        auto followup = turn;
        followup.set("cache_salt", "");
        followup.set("metadata", JsonValue::make_object({{"user_id", "sess-b"}}));
        post("/v1/messages", followup);
        S16_CHECK(srv.tokenizer().decode(last_prompt()).find(marker) != std::string::npos);
        followup.set("metadata", session.get_or_null("metadata"));
        S16_CHECK(cached(post("/v1/messages", followup)) == session_prefix.size());
        const auto restored = last_prompt();
        S16_CHECK(restored.size() > session_prefix.size() &&
                  std::equal(session_prefix.begin(), session_prefix.end(), restored.begin()));

        auto tenant = cleared;
        tenant.set("cache_salt", "one");
        tenant.set("metadata", session.get_or_null("metadata"));
        S16_CHECK(cached(post("/v1/messages", tenant)) == 0u);
        S16_CHECK(srv.tokenizer().decode(last_prompt()).find(marker) != std::string::npos);
        auto private_result = request("tenant one only");
        private_result.set("cache_salt", "one");
        post("/v1/tokenize", private_result);
        post("/v1/messages", tenant);
        S16_CHECK(srv.tokenizer().decode(last_prompt()).find("tenant one only") != std::string::npos);
        tenant.set("cache_salt", "two");
        S16_CHECK(cached(post("/v1/messages", tenant)) == 0u);
        S16_CHECK(srv.tokenizer().decode(last_prompt()).find(marker) != std::string::npos);

        for (const auto& name : {"no_prefix_cache", "cache_control"}) {
            const JsonValue flag = std::string_view(name) == "cache_control" ? JsonValue("no-cache") : JsonValue(true);
            auto bypass = cleared;
            bypass.set(name, flag);
            S16_CHECK(cached(post("/v1/messages", bypass)) == 0u);
            S16_CHECK(srv.tokenizer().decode(last_prompt()).find(marker) != std::string::npos);
            auto replacement = request("private replacement");
            replacement.set(name, flag);
            post("/v1/messages/count_tokens", replacement);
            post("/v1/messages", cleared);
            S16_CHECK(last_prompt() == prefix);
        }
        srv.stop();
    }
}

void test_cleared_tool_result_headroom() {
    ScopedEnv budget("S16_TOOL_RESULT_LRU_MB"), cis("CIS_PRESERVE_CLEARED_TOOL_RESULTS");
    ScopedEnv s16_flag("S16_PRESERVE_CLEARED_TOOL_RESULTS");
    constexpr uint32_t context = 38u * 1024u;
    constexpr auto marker = "[Old tool result content cleared]";
    const std::string first(10240u, 'x'), second(10240u, 'y');
    auto request = [&](bool cleared, size_t padding) {
        auto body = json(R"({"messages":[
            {"role":"user","content":"read both logs"},
            {"role":"assistant","content":[
                {"type":"tool_use","id":"one","name":"Read","input":{}},
                {"type":"tool_use","id":"two","name":"Read","input":{}}]},
            {"role":"user","content":[
                {"type":"tool_result","tool_use_id":"one"},
                {"type":"tool_result","tool_use_id":"two"}]}
        ]})");
        auto& results = body.find_mut("messages")->mutable_array().back().find_mut("content")->mutable_array();
        results[0].set("content", cleared ? marker : first);
        results[1].set("content", cleared ? marker : second);
        if (padding) results.push_back(JsonValue::make_object({{"type", "text"}, {"text", std::string(padding, 'p')}}));
        return body.dump_compact();
    };
    for (bool use_config : {false, true}) {
        struct Engine : s16_engine_s { uint32_t reported_context; } eng;
        eng.reported_context = use_config ? 0u : context;
        auto api = make_mock_api_table();
        api.engine_info = [](const s16_engine_t* e, s16_engine_info_t* info) {
            const auto status = mock_info(e, info);
            info->max_model_len = static_cast<const Engine*>(e)->reported_context;
            return status;
        };
        api.engine_submit = [](s16_engine_t* e, const int32_t* toks, uint32_t n, const s16_submit_opts_t* opts) {
            if (n + opts->max_new_tokens > context) return S16_ERR_INVALID_ARG;
            return mock_submit(e, toks, n, opts);
        };
        HttpServerConfig cfg{};
        cfg.port = 0;
        cfg.smooth_sse_pacing = false;
        if (use_config) cfg.max_model_len = context;
        HttpServer srv(api, &eng, cfg);
        S16_CHECK(srv.start());
        const auto port = srv.bound_port();
        auto last_prompt = [&]() {
            std::lock_guard<std::mutex> lk(eng.mu);
            return srv.tokenizer().decode(eng.submitted_prompts.back());
        };
        S16_CHECK(http_request_raw(port, "POST", "/v1/messages", request(false, 0)).status_code == 200);
        // 38K minus 32K allows one 10 KiB result at three bytes/token, never both.
        S16_CHECK(http_request_raw(port, "POST", "/v1/messages", request(true, 0)).status_code == 200);
        const auto partial = last_prompt();
        S16_CHECK(partial.find(first) != std::string::npos && partial.find(second) == std::string::npos);
        S16_CHECK(partial.find(marker) != std::string::npos);
        // With 30 KiB of trailing text even one result would overflow the mock engine.
        constexpr size_t padding = 30u * 1024u;
        S16_CHECK(http_request_raw(port, "POST", "/v1/messages", request(false, padding)).status_code == 400);
        S16_CHECK(http_request_raw(port, "POST", "/v1/messages", request(true, padding)).status_code == 200);
        const auto guarded = last_prompt();
        S16_CHECK(guarded.find(marker) != guarded.rfind(marker));
        const auto metrics = json(http_request_raw(port, "GET", "/metrics?format=json").body);
        S16_CHECK(metrics.get_or_null("tool_result_lru_hits_total").as_uint64() == 1u);

        // The message-only estimate allows the first result, but the tool
        // declaration fills the remaining context after tokenization.
        auto large_schema = json(request(true, 0));
        auto tool = json(R"({"name":"Read","input_schema":{"type":"object"}})");
        tool.set("description", std::string(padding, 'd'));
        large_schema.set("tools", JsonValue::Array{tool});
        const auto wire = large_schema.dump_compact();
        const auto reply = http_request_raw(port, "POST", "/v1/messages", wire);
        S16_CHECK(reply.status_code == 200);
        const auto fallback = last_prompt();
        S16_CHECK(fallback.find(marker) != fallback.rfind(marker));
        const auto count = http_request_raw(port, "POST", "/v1/messages/count_tokens", wire);
        S16_CHECK(count.status_code == 200);
        const auto usage = json(reply.body).get_or_null("usage");
        S16_CHECK(json(count.body).get_or_null("input_tokens").as_uint64() ==
                  usage.get_or_null("input_tokens").as_uint64() +
                  usage.get_or_null("cache_read_input_tokens").as_uint64());
        srv.stop();
    }
}

void test_system_message_policy() {
    const auto history = json(R"([
        {"role":"system","content":"base"},
        {"role":"developer","content":"more"},
        {"role":"user","content":"first request"},
        {"role":"assistant","content":"checking","tool_calls":[
            {"id":"one","name":"FetchOne","arguments":{}},
            {"id":"two","name":"FetchTwo","arguments":{}}]},
        {"role":"system","content":"update_a"},
        {"role":"tool","tool_call_id":"two","content":"second result"},
        {"role":"developer","content":"update_b"},
        {"role":"tool","tool_call_id":"one","content":"first result"},
        {"role":"system","name":"notice","content":"preserve name"},
        {"role":"system","tools":[{"name":"ExtraTool","input_schema":{}}]},
        {"role":"user","content":"next request"},
        {"role":"system","content":"update_c"}
    ])");
    constexpr struct {
        const char *policy, *alias;
        bool chronological;
    } policies[] = {
        {nullptr, nullptr, true}, {"", nullptr, true}, {"other", nullptr, true},
        {nullptr, "chronological", true}, {nullptr, "fold", false}, {"", "fold", false},
        {"chronological", "fold", true}, {"fold", "chronological", false}
    };
    for (const auto& [policy, alias, chronological] : policies) {
        ScopedEnv primary("S16_SYSTEM_MESSAGE_POLICY", policy), fallback("S16_SYSTEM_MESSAGES", alias);
        s16_engine_s eng;
        HttpServerConfig cfg{};
        cfg.port = 0u;
        cfg.smooth_sse_pacing = false;
        HttpServer srv(make_mock_api_table(), &eng, cfg);
        S16_CHECK(srv.start());
        auto post = [&](std::string_view path, const JsonValue& body) {
            const auto reply = http_request_raw(srv.bound_port(), "POST", path, body.dump_compact());
            S16_CHECK(reply.status_code == 200);
            return json(reply.body);
        };
        auto last_prompt = [&]() {
            std::lock_guard<std::mutex> lk(eng.mu);
            return eng.submitted_prompts.back();
        };
        constexpr auto chat = "/v1/chat/completions";
        auto initial = history;
        initial.mutable_array().resize(3u);
        post(chat, JsonValue::make_object({{"messages", initial}}));
        const auto prefix = last_prompt();
        const auto body = JsonValue::make_object({{"messages", history}});
        post(chat, body);
        const auto prompt = last_prompt();
        S16_CHECK(prefix.size() < prompt.size());
        S16_CHECK(std::equal(prefix.begin(), prefix.end(), prompt.begin()) == chronological);

        // Compare every submitted token to the intended XTML, with contiguous
        // results in call order even when updates split out-of-order replies.
        std::vector<ChatMessage> m;
        S16_CHECK(parse_openai_chat_messages(history, m));
        m[0].content = chronological ? "base\nmore" : "base\nmore\nupdate_a\nupdate_b\nupdate_c";
        const std::vector<ChatMessage> expected = chronological
            ? std::vector<ChatMessage>{m[0], m[2], m[3], m[7], m[5], m[4], m[6], m[8], m[9], m[10], m[11]}
            : std::vector<ChatMessage>{m[0], m[2], m[3], m[7], m[5], m[8], m[9], m[10]};
        XtmlEncodedPrompt encoded;
        S16_CHECK(encode_xtml_prompt(srv.tokenizer(), expected, {}, nullptr, encoded));
        S16_CHECK(prompt == encoded.token_ids);
        const auto count = post("/v1/messages/count_tokens", body);
        S16_CHECK(count.get_or_null("input_tokens").as_uint64() == encoded.reported_prompt_tokens);
        post("/v1/messages", body);
        S16_CHECK(last_prompt() == prompt);
        auto response = JsonValue::make_object({{"input", history}});
        post("/v1/responses", response);
        S16_CHECK(last_prompt() == prompt);
        if (chronological) {
            auto anthropic = body;
            anthropic.set("system", json(R"([{"type":"text","text":"top level"}])"));
            auto ordered = expected;
            ordered.front().content = "top level\nbase\nmore";
            XtmlEncodedPrompt anth_prompt;
            S16_CHECK(encode_xtml_prompt(srv.tokenizer(), ordered, {}, nullptr, anth_prompt));
            const auto anth_count = post("/v1/messages/count_tokens", anthropic);
            S16_CHECK(anth_count.get_or_null("input_tokens").as_uint64() == anth_prompt.reported_prompt_tokens);
            post("/v1/messages", anthropic);
            S16_CHECK(last_prompt() == anth_prompt.token_ids);

            response.set("instructions", "one turn");
            const auto turn = post("/v1/responses", response);
            S16_CHECK(srv.tokenizer().decode(last_prompt()).find("one turn\nbase\nmore") != std::string::npos);
            post("/v1/responses", JsonValue::make_object({
                {"previous_response_id", turn.get_or_null("id")}, {"input", "continue"}}));
            const auto next = last_prompt();
            S16_CHECK(next.size() > prompt.size() && std::equal(prompt.begin(), prompt.end(), next.begin()));
        }
        srv.stop();
    }
}

constexpr std::string_view kChatPath = "/v1/chat/completions";
constexpr std::string_view kStreamPaths[] = {kChatPath, "/v1/responses", "/v1/messages"};
constexpr std::string_view kStreamBody = R"({
    "stream":true,"stream_options":{"include_usage":true},"max_tokens":256,
    "input":"private prompt","messages":[{"role":"user","content":"private prompt"}]})";
const HttpHeaders kBearer{{"Authorization", "Bearer private-key"}};
const HttpHeaders kApiKey{{"x-api-key", "private-key"}};

ClientHttpResponse cancel_request(uint16_t port, std::string_view body) {
    return read_http_response(open_http_request(port, "POST", "/v1/cancel", body, "application/json", kApiKey), 5000);
}

JsonValue::Array list_requests(uint16_t port) {
    const int fd = open_http_request(port, "GET", "/v1/requests", {}, "application/json", kBearer);
    const auto res = read_http_response(fd, 5000);
    S16_CHECK(res.status_code == 200);
    S16_CHECK(res.body.find("private prompt") == std::string::npos);
    S16_CHECK(res.body.find("private output") == std::string::npos);
    const auto obj = json(res.body);
    S16_CHECK(obj.size() == 1u && obj.get_or_null("requests").is_array());
    return obj.get_or_null("requests").as_array();
}

template<class Predicate>
void await_condition(Predicate ready) {
    using namespace std::chrono_literals;
    const auto deadline = std::chrono::steady_clock::now() + 5s;
    while (!ready()) {
        S16_CHECK(std::chrono::steady_clock::now() < deadline);
        std::this_thread::sleep_for(5ms);
    }
}

void test_http_capacity_errors_and_management_auth() {
    struct Engine : s16_engine_s {
        std::atomic<s16_status_t> reject{S16_ERR_KV_FULL};
    } eng;
    auto api = make_mock_api_table();
    api.engine_submit = [](s16_engine_t* e, const int32_t*, uint32_t, const s16_submit_opts_t*) {
        return static_cast<Engine*>(e)->reject.load();
    };
    HttpServerConfig cfg{};
    cfg.port = 0;
    cfg.admin_key.clear();
    HttpServer srv(api, &eng, cfg);
    S16_CHECK(srv.start());
    const auto port = srv.bound_port();
    for (const auto& res : {http_request_raw(port, "GET", "/v1/requests"),
                            cancel_request(port, R"({"all":true})")}) {
        S16_CHECK(res.status_code == 403);
        S16_CHECK(res.body.find("Management endpoints require API key authentication") != std::string::npos);
    }
    for (const auto st : {S16_ERR_KV_FULL, S16_ERR_SLOT_FULL}) {
        eng.reject.store(st);
        for (auto path : kStreamPaths) {
            const auto res = http_request_raw(port, "POST", path, kStreamBody);
            S16_CHECK(res.status_code == 503);
            const auto error = json(res.body).get_or_null("error");
            const auto& type = error.get_or_null("type").as_string();
            const auto& message = error.get_or_null("message").as_string();
            if (path != "/v1/messages") S16_CHECK(error.get_or_null("code").as_string() == type);
            if (st == S16_ERR_KV_FULL) {
                S16_CHECK(type == "kv_pool_full" && message.find("KV") != std::string::npos);
            } else {
                S16_CHECK(type == (path == "/v1/messages" ? "overloaded_error" : "slots_full"));
                S16_CHECK(message.find("slot") != std::string::npos);
            }
        }
    }
    S16_CHECK(http_request_raw(port, "GET", "/health").status_code == 200);
    srv.stop();

    cfg.api_key = "private-key";
    cfg.admin_key = "admin-key";
    HttpServer secured(api, &eng, cfg);
    S16_CHECK(secured.start());
    const auto secure_port = secured.bound_port();
    S16_CHECK(http_request_raw(secure_port, "GET", "/v1/requests").status_code == 401);
    S16_CHECK(http_request_raw(secure_port, "GET", "/v1/requests", {}, "application/json", kApiKey).status_code == 401);
    S16_CHECK(cancel_request(secure_port, R"({"all":true})").status_code == 401);
    const HttpHeaders admin_key{{"x-api-key", "admin-key"}};
    S16_CHECK(http_request_raw(secure_port, "GET", "/v1/requests", {}, "application/json", admin_key).status_code == 200);
    S16_CHECK(http_request_raw(secure_port, "POST", "/v1/cancel", R"({"all":true})",
                               "application/json", admin_key).status_code == 202);
    const HttpHeaders admin{{"Authorization", "Bearer admin-key"}};
    S16_CHECK(http_request_raw(secure_port, "GET", "/v1/requests", {}, "application/json", admin).status_code == 200);
    auto cancel = [&](std::string_view body) {
        return http_request_raw(secure_port, "POST", "/v1/cancel", body, "application/json", admin).status_code;
    };
    S16_CHECK(cancel(R"({"request_id":"req_123"})") == 404);
    for (auto body : {"{", "{}", R"({"all":false})", R"({"request_id":"req_12x"})",
                      R"({"request_id":-1})", R"({"request_id":1.5})", R"({"request_id":true})",
                      R"({"request_id":1,"all":true})"}) {
        S16_CHECK(cancel(body) == 400);
    }
    secured.stop();
}

void test_sse_idle_heartbeats() {
    using namespace std::chrono_literals;
    struct Engine : s16_engine_s {
        std::atomic<bool> idle{true};
    };
    constexpr auto key = "S16_SSE_PING_SECONDS";
    const char* old = std::getenv(key);
    const std::string saved = old ? old : "";
    S16_CHECK(::unsetenv(key) == 0 && HttpServerConfig{}.sse_ping_seconds == 10u);
    S16_CHECK(::setenv(key, "301", 1) == 0 && HttpServerConfig{}.sse_ping_seconds == 300u);
    S16_CHECK(::setenv(key, "-1", 1) == 0 && HttpServerConfig{}.sse_ping_seconds == 0u);
    S16_CHECK(::setenv(key, "0", 1) == 0 && HttpServerConfig{}.sse_ping_seconds == 0u);
    S16_CHECK((old ? ::setenv(key, saved.c_str(), 1) : ::unsetenv(key)) == 0);
    JsonValue::Array baseline_usage;
    for (const auto seconds : {0u, 1u}) {
        Engine eng;
        auto api = make_mock_api_table();
        api.engine_step = [](s16_engine_t* e, s16_step_token_t* tokens, uint32_t cap, uint32_t* n) {
            if (!static_cast<Engine*>(e)->idle.load()) return mock_step(e, tokens, cap, n);
            *n = 0;
            std::this_thread::sleep_for(1ms);
            return S16_OK;
        };
        HttpServerConfig cfg{};
        cfg.port = 0;
        cfg.sse_ping_seconds = seconds;
        HttpServer srv(api, &eng, cfg);
        S16_CHECK(srv.start());
        std::vector<int> clients;
        for (auto path : kStreamPaths) {
            const int fd = open_http_request(srv.bound_port(), "POST", path, kStreamBody);
            wait_for_response(fd); // Start the idle period after the stream's headers.
            clients.push_back(fd);
        }
        std::this_thread::sleep_for(1400ms);
        eng.idle.store(false);
        uint64_t reported_tokens = 0;
        for (size_t i = 0; i < clients.size(); ++i) {
            const auto res = read_http_response(clients[i]);
            S16_CHECK(res.status_code == 200);
            const auto path = kStreamPaths[i];
            const auto comment = res.body.rfind(": ping\n\n");
            const auto typed = res.body.rfind("event: ping\ndata: {\"type\":\"ping\"}\n\n");
            S16_CHECK((comment != std::string::npos) == (seconds && path != "/v1/messages"));
            S16_CHECK((typed != std::string::npos) == (seconds && path == "/v1/messages"));
            const auto events = parse_sse_stream(res.body);
            S16_CHECK(events.size() >= 2u);
            JsonValue usage;
            if (path == kChatPath) {
                S16_CHECK(res.body.ends_with("data: [DONE]\n\n"));
                usage = json(events[events.size() - 2].data).get_or_null("usage");
            } else if (path == "/v1/responses") {
                uint64_t seq = 0;
                for (const auto& ev : events) {
                    S16_CHECK(json(ev.data).get_or_null("sequence_number").as_uint64(UINT64_MAX) == seq++);
                }
                S16_CHECK(events.back().event_type == "response.completed");
                S16_CHECK(!seconds || comment < res.body.find("event: response.completed"));
                usage = json(events.back().data).get_or_null("response").get_or_null("usage");
            } else {
                S16_CHECK(events.back().event_type == "message_stop");
                usage = json(events[events.size() - 2].data).get_or_null("usage");
            }
            reported_tokens += usage.get_or_null(path == kChatPath ? "completion_tokens" : "output_tokens").as_uint64();
            if (seconds) S16_CHECK(usage == baseline_usage[i]); // Includes cached, prompt and generated tokens.
            else baseline_usage.push_back(std::move(usage));
        }
        S16_CHECK(reported_tokens && reported_tokens == eng.emitted_total.load());
        if (seconds) {
            eng.idle.store(true);
            for (auto path : kStreamPaths) {
                const int fd = open_http_request(srv.bound_port(), "POST", path, kStreamBody);
                pollfd pfd{fd, POLLIN, 0};
                S16_CHECK(::poll(&pfd, 1u, 5000) == 1);
                // A reset during a live stream must release its engine slot.
                linger reset{1, 0};
                S16_CHECK(::setsockopt(fd, SOL_SOCKET, SO_LINGER, &reset, sizeof(reset)) == 0);
                ::close(fd);
            }
            await_condition([&] { return eng.cancelled_count.load() == 3u; });
        }
        srv.stop();
    }
}

void test_sse_buffered_heartbeats() {
    using namespace std::chrono_literals;
    s16_engine_s eng;
    eng.max_step_burst = 1u;
    const auto& sp = eng.tok.specials();
    // Use the synthetic tokenizer's single-byte roots to keep a valid XTML
    // opener incomplete for over a second, with no 200 ms gap between tokens.
    std::vector<MarkedToken> reply{{sp.xtml_open, S16_TOK_FLAG_IS_SPECIAL}};
    for (char c : std::string_view(R"(response name="buffered")")) reply.push_back({c, 0u});
    reply.push_back({sp.xtml_sep, S16_TOK_FLAG_IS_SPECIAL});
    reply.push_back({'Z', 0u});
    reply.push_back({sp.eos, S16_TOK_FLAG_IS_SPECIAL});
    for (size_t i = 0; i < std::size(kStreamPaths); ++i) eng.scripted_queue.push_back(reply);
    auto api = make_mock_api_table();
    api.engine_step = [](s16_engine_t* e, s16_step_token_t* tokens, uint32_t cap, uint32_t* n) {
        std::this_thread::sleep_for(60ms);
        return mock_step(e, tokens, cap, n);
    };
    HttpServerConfig cfg{};
    cfg.port = 0;
    cfg.sse_ping_seconds = 1;
    HttpServer srv(api, &eng, cfg);
    S16_CHECK(srv.start());
    std::vector<int> clients;
    for (auto path : kStreamPaths) {
        clients.push_back(open_http_request(srv.bound_port(), "POST", path, kStreamBody));
    }
    for (size_t i = 0; i < clients.size(); ++i) {
        const auto path = kStreamPaths[i];
        const auto res = read_http_response(clients[i], 5000);
        S16_CHECK(res.status_code == 200);
        const auto ping = res.body.find(path == "/v1/messages"
            ? "event: ping\ndata: {\"type\":\"ping\"}\n\n" : ": ping\n\n");
        const auto content = res.body.find("\"Z\"");
        S16_CHECK(content != std::string::npos && ping < content);
        const auto events = parse_sse_stream(res.body);
        S16_CHECK(events.size() >= 2u);
        uint64_t seq = 0;
        std::string output;
        for (const auto& ev : events) {
            if (ev.data == "[DONE]") continue;
            const auto row = json(ev.data);
            if (path == kChatPath) {
                for (const auto& choice : row.get_or_null("choices").as_array())
                    output += choice.get_or_null("delta").get_or_null("content").as_string();
            } else if (path == "/v1/responses") {
                S16_CHECK(row.get_or_null("sequence_number").as_uint64(UINT64_MAX) == seq++);
                if (ev.event_type == "response.output_text.delta") output += row.get_or_null("delta").as_string();
            } else if (ev.event_type == "content_block_delta") {
                output += row.get_or_null("delta").get_or_null("text").as_string();
            }
        }
        S16_CHECK(output == "Z");
        if (path == "/v1/responses") {
            S16_CHECK(events.back().event_type == "response.completed");
            const auto response = json(events.back().data).get_or_null("response");
            S16_CHECK(response.get_or_null("output_text").as_string() == output);
            S16_CHECK(response.get_or_null("usage").get_or_null("output_tokens").as_uint64() == reply.size());
        } else {
            S16_CHECK(path == kChatPath ? events.back().data == "[DONE]" : events.back().event_type == "message_stop");
            const auto usage = json(events[events.size() - 2].data).get_or_null("usage");
            const auto key = path == kChatPath ? "completion_tokens" : "output_tokens";
            S16_CHECK(usage.get_or_null(key).as_uint64() == reply.size());
        }
    }
    srv.stop();
}

void exercise_cancel_during_admission(bool during_submit) {
    using namespace std::chrono_literals;
    struct Engine : s16_engine_s {
        std::promise<void> stepping, resume_step, admitting, resume_admission;
        void pause_admission() {
            admitting.set_value();
            S16_CHECK(resume_admission.get_future().wait_for(10s) == std::future_status::ready);
        }
    } eng;
    auto api = make_mock_api_table();
    api.engine_step = [](s16_engine_t* e, s16_step_token_t*, uint32_t, uint32_t* n) {
        auto& engine = *static_cast<Engine*>(e);
        S16_CHECK(engine.steps_count.fetch_add(1) == 0u);
        engine.stepping.set_value();
        S16_CHECK(engine.resume_step.get_future().wait_for(10s) == std::future_status::ready);
        *n = 0;
        return S16_OK;
    };
    if (during_submit) {
        api.engine_submit = [](s16_engine_t* e, const int32_t* tokens, uint32_t count, const s16_submit_opts_t* opts) {
            const auto st = mock_submit(e, tokens, count, opts);
            if (opts->request_id == 2u) static_cast<Engine*>(e)->pause_admission();
            return st;
        };
    } else {
        api.set_request_grammar = [](s16_engine_t* e, uint64_t id, const char* schema, uint32_t len) {
            static_cast<Engine*>(e)->pause_admission();
            return mock_set_grammar(e, id, schema, len);
        };
    }
    HttpServerConfig cfg{};
    cfg.port = 0;
    cfg.api_key = "private-key";
    cfg.admin_key.clear();
    HttpServer srv(api, &eng, cfg);
    S16_CHECK(srv.start());
    const auto port = srv.bound_port();
    auto start = [&](std::string_view body) {
        return open_http_request(port, "POST", kChatPath, body, "application/json", kBearer);
    };
    auto state = [&](uint64_t id) -> std::string {
        for (const auto& row : list_requests(port)) {
            if (row.get_or_null("id").as_uint64() == id) return row.get_or_null("state").as_string();
        }
        return {};
    };
    const int running = start(kStreamBody);
    S16_CHECK(eng.stepping.get_future().wait_for(5s) == std::future_status::ready);
    wait_for_response(running);
    S16_CHECK(state(1) == "running");
    const int binding = start(R"({"response_format":{"type":"json_object"},
        "messages":[{"role":"user","content":"private prompt"}]})");
    await_condition([&] { return state(2) == "queued"; });
    const int pending = start(kStreamBody);
    await_condition([&] { return state(3) == "queued"; });
    const int lost = start(kStreamBody);
    await_condition([&] { return state(4) == "queued"; });
    ::close(lost);
    // The driver is still blocked. Only the admission waiter can notice the FIN.
    await_condition([&] { return state(4) != "queued"; });
    const int queued = start(kStreamBody);
    await_condition([&] { return state(5) == "queued"; });
    S16_CHECK(cancel_request(port, R"({"request_id":5})").status_code == 202);
    // Allow the 200 ms admission poll plus scheduling overhead. The driver
    // cannot resume or drain the queue until the waiter has replied.
    const auto cancelled = read_http_response(queued, 500);
    S16_CHECK(cancelled.status_code == 503);
    S16_CHECK(json(cancelled.body).get_or_null("error").get_or_null("code").as_string() == "request_cancelled");
    S16_CHECK(state(5).empty());
    const auto stats = json(http_request_raw(port, "GET", "/metrics?format=json", {}, "application/json", kBearer).body);
    S16_CHECK(stats.get_or_null("queued_generations").as_uint64() == 2u);
    S16_CHECK(stats.get_or_null("in_flight_parsing_connections").as_uint64() == 2u);
    eng.resume_step.set_value();
    S16_CHECK(eng.admitting.get_future().wait_for(5s) == std::future_status::ready);
    // Request 3 is now in the driver's local batch, outside the shared FIFO.
    S16_CHECK(state(3) == "queued");
    for (auto body : {R"({"request_id":"req_3"})", R"({"request_id":3})"}) {
        const auto reply = cancel_request(port, body);
        S16_CHECK(reply.status_code == 202 && reply.raw_headers.starts_with("HTTP/1.1 202 Accepted"));
        const auto result = json(reply.body);
        S16_CHECK(result.get_or_null("status").as_string() == "cancelling");
        S16_CHECK(result.get_or_null("request_id").as_string() == "req_3");
    }
    S16_CHECK(state(3) == "cancelling");
    S16_CHECK(cancel_request(port, R"({"all":true})").status_code == 202);
    eng.resume_admission.set_value();
    S16_CHECK(read_http_response(running).status_code == 200);
    S16_CHECK(read_http_response(binding).status_code == 503);
    S16_CHECK(read_http_response(pending).status_code == 503);
    await_condition([&] { return list_requests(port).empty(); });
    S16_CHECK(cancel_request(port, R"({"request_id":3})").status_code == 404);
    srv.stop();
    S16_CHECK(eng.submitted_prompts.size() == 2u);
    S16_CHECK(eng.registered_grammars.size() == (during_submit ? 0u : 1u));
    S16_CHECK(eng.cancelled_count.load() == 2u && eng.active.empty());
    S16_CHECK(eng.emitted_total.load() == 0u);
}

void test_cancel_swapped_queue_and_admission_disconnect() {
    exercise_cancel_during_admission(true);
    exercise_cancel_during_admission(false);
}

s16_status_t idle_mock_step(s16_engine_t*, s16_step_token_t*, uint32_t, uint32_t* n) {
    *n = 0;
    std::this_thread::sleep_for(std::chrono::milliseconds(1));
    return S16_OK;
}

void test_stalled_sse_reader() {
    using namespace std::chrono_literals;
    s16_engine_s eng;
    auto api = make_mock_api_table();
    api.engine_step = &idle_mock_step;
    HttpServerConfig cfg{};
    cfg.port = 0;
    HttpServer srv(api, &eng, cfg);
    S16_CHECK(srv.start());
    // The first SSE chunk echoes the model name. Make it larger than both
    // socket buffers and leave the connection open without reading any bytes.
    auto body = json(kStreamBody);
    body.set("model", std::string(8u << 20, 'm'));
    const int fd = open_http_request(srv.bound_port(), "POST", kChatPath, body.dump_compact());
    int small = 4096;
    S16_CHECK(::setsockopt(fd, SOL_SOCKET, SO_RCVBUF, &small, sizeof(small)) == 0);
    pollfd ready{fd, POLLIN, 0};
    S16_CHECK(::poll(&ready, 1u, 10000) == 1);
    const auto deadline = std::chrono::steady_clock::now() + 25s;
    while (!eng.cancelled_count.load()) {
        S16_CHECK(std::chrono::steady_clock::now() < deadline);
        std::this_thread::sleep_for(50ms);
    }
    ::close(fd);
    srv.stop();
    S16_CHECK(eng.cancelled_count.load() == 1u && eng.active.empty());
}

void test_absolute_request_read_deadline() {
    using namespace std::chrono_literals;
    s16_engine_s eng;
    HttpServerConfig cfg{};
    cfg.port = 0;
    S16_CHECK(cfg.request_read_timeout_ms == 60000u);
    cfg.request_read_timeout_ms = 300u;
    HttpServer srv(make_mock_api_table(), &eng, cfg);
    S16_CHECK(srv.start());
    for (auto tail : {"Host: local", "Content-Length: 1024\r\n\r\n",
                      "Transfer-Encoding: chunked\r\n\r\n400\r\n"}) {
        const int fd = connect_local(srv.bound_port());
        const auto partial = std::string("POST /v1/messages HTTP/1.1\r\n") + tail;
        S16_CHECK(::send(fd, partial.data(), partial.size(), 0) == static_cast<ssize_t>(partial.size()));
        // Make progress well inside every idle timeout. Only the total
        // deadline can end these partial headers and incomplete bodies.
        const auto cutoff = std::chrono::steady_clock::now() + 2s;
        pollfd ready{fd, POLLIN, 0};
        while (::poll(&ready, 1u, 40) == 0) {
            S16_CHECK(std::chrono::steady_clock::now() < cutoff);
            if (::send(fd, "x", 1, 0) != 1) break;
        }
        const auto res = read_http_response(fd, 2000);
        S16_CHECK(res.status_code == 408 && res.raw_headers.find("Connection: close") != std::string::npos);
    }
    srv.stop();
    S16_CHECK(eng.submitted_prompts.empty());
}

void test_management_under_stream_saturation() {
    s16_engine_s eng;
    auto api = make_mock_api_table();
    api.engine_step = &idle_mock_step;
    HttpServerConfig cfg{};
    cfg.http_threads = 64; // The server must reserve additional management capacity.
    cfg.port = 0;
    cfg.api_key = "private-key";
    cfg.admin_key.clear();
    HttpServer srv(api, &eng, cfg);
    S16_CHECK(srv.start());
    const auto port = srv.bound_port();
    std::vector<int> clients;
    for (size_t i = 0; i < 64; ++i) {
        clients.push_back(open_http_request(port, "POST", kStreamPaths[i % 3], kStreamBody, "application/json", kApiKey));
    }
    await_condition([&] {
        const auto requests = list_requests(port);
        if (requests.size() != clients.size()) return false;
        for (const auto& row : requests) if (row.get_or_null("state").as_string() != "running") return false;
        std::set<uint64_t> ids;
        std::set<std::string> paths;
        for (const auto& row : requests) {
            const auto id = row.get_or_null("id").as_uint64();
            S16_CHECK(id && ids.insert(id).second);
            S16_CHECK(row.size() == 7u && row.get_or_null("request_id").as_string() == "req_" + std::to_string(id));
            S16_CHECK(row.get_or_null("stream").as_bool() && row.get_or_null("elapsed_ms").is_int());
            S16_CHECK(row.get_or_null("prompt_tokens").as_uint64() > 0);
            paths.insert(row.get_or_null("endpoint").as_string());
        }
        S16_CHECK(paths.size() == 3u);
        for (auto path : kStreamPaths) S16_CHECK(paths.contains(std::string(path)));
        return true;
    });
    for (int fd : clients) wait_for_response(fd);
    auto start_upload = [&](std::string_view path) {
        const int fd = connect_local(port);
        const std::string headers = "POST " + std::string(path) + " HTTP/1.1\r\nHost: localhost\r\n" +
            "x-api-key: " + cfg.api_key + "\r\nExpect: 100-continue\r\n" +
            (path == "/v1/messages" ? "Transfer-Encoding: chunked\r\n\r\n" : "Content-Length: 1048576\r\n\r\n");
        S16_CHECK(::send(fd, headers.data(), headers.size(), 0) == static_cast<ssize_t>(headers.size()));
        return fd;
    };
    // Fill the four remaining generation workers with unfinished uploads.
    // Four more uploads would starve management if the body were read first.
    std::vector<int> uploads, excess;
    for (size_t i = 0; i < 4; ++i) {
        uploads.push_back(start_upload(kStreamPaths[i % 3]));
        expect_continue(uploads.back());
    }
    for (size_t i = 0; i < 4; ++i) excess.push_back(start_upload(kStreamPaths[i % 3]));
    S16_CHECK(list_requests(port).size() == clients.size());
    for (size_t i = 0; i < excess.size(); ++i) {
        const auto res = read_http_response(excess[i], 5000);
        S16_CHECK(res.status_code == 503 && res.raw_headers.find("Connection: close") != std::string::npos);
        const bool anthropic = kStreamPaths[i % 3] == "/v1/messages";
        const auto error = json(res.body).get_or_null("error");
        S16_CHECK(error.get_or_null("type").as_string() == (anthropic ? "overloaded_error" : "slots_full"));
        if (!anthropic) S16_CHECK(error.get_or_null("code").as_string() == "slots_full");
    }
    S16_CHECK(http_request_raw(port, "GET", "/health").status_code == 200);
    S16_CHECK(http_request_raw(port, "GET", "/metrics", {}, "application/json", kBearer).status_code == 200);
    const auto reply = cancel_request(port, R"({"all":true})");
    S16_CHECK(reply.status_code == 202);
    S16_CHECK(json(reply.body).get_or_null("count").as_uint64() == clients.size());
    for (int fd : uploads) ::close(fd);
    for (size_t i = 0; i < clients.size(); ++i) {
        const auto path = kStreamPaths[i % 3];
        const auto res = read_http_response(clients[i], 5000);
        S16_CHECK(res.status_code == 200);
        const auto events = parse_sse_stream(res.body);
        S16_CHECK(events.size() >= 2u);
        const auto& last = events.back();
        const auto frame = json(last.data);
        if (path == kChatPath) {
            S16_CHECK(last.event_type.empty());
            S16_CHECK(frame.get_or_null("error").get_or_null("code").as_string() == "request_cancelled");
        } else {
            S16_CHECK(last.event_type == "error" && frame.get_or_null("type").as_string() == "error");
            if (path == "/v1/messages") {
                S16_CHECK(frame.get_or_null("error").get_or_null("type").as_string() == "request_cancelled");
            } else {
                S16_CHECK(frame.get_or_null("code").as_string() == "request_cancelled");
                S16_CHECK(frame.get_or_null("sequence_number").as_uint64() == events.size() - 1u);
            }
        }
    }
    await_condition([&] { return list_requests(port).empty(); });
    srv.stop();
    S16_CHECK(eng.cancelled_count.load() == clients.size() && eng.active.empty());
}

void test_active_nonstream_cancellation() {
    s16_engine_s eng;
    auto api = make_mock_api_table();
    api.engine_step = &idle_mock_step;
    HttpServerConfig cfg{};
    cfg.port = 0;
    cfg.api_key = "private-key";
    cfg.admin_key.clear();
    HttpServer srv(api, &eng, cfg);
    S16_CHECK(srv.start());
    const auto port = srv.bound_port();
    auto body = json(kStreamBody);
    body.set("stream", false);
    for (auto path : kStreamPaths) {
        const int fd = open_http_request(port, "POST", path, body.dump_compact(), "application/json", kBearer);
        await_condition([&] {
            const auto rows = list_requests(port);
            return rows.size() == 1 && rows.front().get_or_null("state").as_string() == "running";
        });
        S16_CHECK(cancel_request(port, R"({"all":true})").status_code == 202);
        const auto res = read_http_response(fd, 5000);
        S16_CHECK(res.status_code == 503);
        const auto error = json(res.body).get_or_null("error");
        S16_CHECK(error.get_or_null("type").as_string() == "request_cancelled");
        if (path != "/v1/messages") S16_CHECK(error.get_or_null("code").as_string() == "request_cancelled");
        await_condition([&] { return list_requests(port).empty(); });
    }
    srv.stop();
    S16_CHECK(eng.cancelled_count.load() == std::size(kStreamPaths) && eng.active.empty());
}

void test_management_cancel_faults() {
    struct Engine : s16_engine_s {
        s16_status_t result = S16_OK;
        std::atomic<unsigned> attempts{0};
    };
    for (const auto st : {S16_ERR_NOT_FOUND, S16_ERR_RDMA_FAULT, S16_ERR_INTERNAL}) {
        Engine eng;
        eng.result = st;
        eng.enqueue_xtml_reply("", "private output");
        const auto before_eos = eng.scripted_queue.front().size() - 1u;
        auto api = make_mock_api_table();
        api.engine_step = [](s16_engine_t* e, s16_step_token_t* tokens, uint32_t cap, uint32_t* n) {
            // Leave the last token pending so management sees a stream with generated text.
            S16_CHECK(e->active.size() == 1u && cap > 0u);
            if (e->active.front().planned.size() == 1u) return idle_mock_step(e, tokens, cap, n);
            return mock_step(e, tokens, 1u, n);
        };
        api.engine_cancel = [](s16_engine_t* e, uint64_t id) {
            auto& engine = *static_cast<Engine*>(e);
            if (engine.result == S16_ERR_NOT_FOUND) (void)mock_cancel(e, id); // Finished concurrently.
            engine.attempts.fetch_add(1);
            return engine.result;
        };
        HttpServerConfig cfg{};
        cfg.port = 0;
        cfg.api_key = "private-key";
        cfg.admin_key.clear();
        HttpServer srv(api, &eng, cfg);
        S16_CHECK(srv.start());
        const auto port = srv.bound_port();
        const int fd = open_http_request(port, "POST", kChatPath, kStreamBody, "application/json", kBearer);
        await_condition([&] {
            if (eng.emitted_total.load() != before_eos) return false;
            const auto rows = list_requests(port);
            return rows.size() == 1 && rows.front().get_or_null("state").as_string() == "running";
        });
        wait_for_response(fd);
        S16_CHECK(cancel_request(port, R"({"request_id":1})").status_code == 202);
        S16_CHECK(read_http_response(fd).status_code == 200);
        await_condition([&] { return eng.attempts.load() != 0; });
        const bool stale = st == S16_ERR_NOT_FOUND;
        await_condition([&] {
            const auto res = http_request_raw(port, "GET", "/health");
            if (res.status_code != (stale ? 200 : 503)) return false;
            return json(res.body).get_or_null("engine_fault_code").as_uint64(UINT64_MAX) == (stale ? S16_OK : st);
        });
        srv.stop();
        S16_CHECK(eng.attempts.load() == 1u && eng.active.empty() == stale);
    }
}

void test_health_latches_fatal_step_and_queue() {
    for (const bool poison : {false, true}) {
        struct Engine : s16_engine_s {
            std::atomic<bool> poisoned{false};
        } eng;
        auto api = make_mock_api_table();
        api.engine_health = [](const s16_engine_t* e, uint64_t* sample) {
            *sample = static_cast<uint64_t>(std::chrono::duration_cast<std::chrono::milliseconds>(
                std::chrono::steady_clock::now().time_since_epoch()).count()) - 20000u;
            return static_cast<const Engine*>(e)->poisoned.load() ? S16_ERR_INTERNAL : S16_OK;
        };
        api.engine_step = [](s16_engine_t*, s16_step_token_t*, uint32_t, uint32_t*) {
            return S16_ERR_THERMAL_TRIP;
        };
        HttpServerConfig cfg{};
        cfg.port = 0;
        HttpServer srv(api, &eng, cfg);
        S16_CHECK(srv.start());
        const auto port = srv.bound_port();
        auto health = [&]() { return http_request_raw(port, "GET", "/health"); };
        S16_CHECK(health().status_code == 200);
        const auto metrics = json(http_request_raw(port, "GET", "/metrics?format=json").body);
        S16_CHECK(metrics.get_or_null("sensor_age_ms").as_uint64() >= 20000u);
        const std::string body = R"({"max_tokens":1,"messages":[{"role":"user","content":"ok"}]})";
        if (poison) eng.poisoned.store(true);
        else (void)http_request_raw(port, "POST", "/v1/chat/completions", body);
        const auto deadline = std::chrono::steady_clock::now() + std::chrono::seconds(5);
        while (health().status_code != 503) S16_CHECK(std::chrono::steady_clock::now() < deadline);
        eng.poisoned.store(false);
        S16_CHECK(http_request_raw(port, "POST", "/v1/chat/completions", body).status_code == 503);
        const auto after = health();
        S16_CHECK(after.status_code == 503);
        const auto info = json(after.body);
        S16_CHECK(info.get_or_null("rdma_fault_code").as_uint64() == 0u);
        S16_CHECK(info.get_or_null("engine_fault_code").as_uint64() ==
                  (poison ? S16_ERR_INTERNAL : S16_ERR_THERMAL_TRIP));
        srv.stop();
    }
}

void test_idle_prefill_redrain() {
    using namespace std::chrono_literals;
    struct Engine : s16_engine_s {
        bool decoding = false;
        std::promise<void> submitted, resume_submit, stepping, resume_step;
    };
    for (bool decoding : {false, true}) {
        Engine eng;
        eng.decoding = decoding;
        auto api = make_mock_api_table();
        // Hold a submit while the other clients enter the FIFO. Synchronize
        // on actual queue depth so this test doesn't depend on sleep timing.
        api.engine_submit = [](s16_engine_t* e, const int32_t* toks, uint32_t n, const s16_submit_opts_t* opts) {
            auto& engine = *static_cast<Engine*>(e);
            const auto st = mock_submit(e, toks, n, opts);
            if (engine.submitted_prompts.size() == (engine.decoding ? 2u : 1u)) {
                engine.submitted.set_value();
                S16_CHECK(engine.resume_submit.get_future().wait_for(5s) == std::future_status::ready);
            }
            return st;
        };
        api.engine_step = [](s16_engine_t* e, s16_step_token_t* tokens, uint32_t cap, uint32_t* n) {
            auto& engine = *static_cast<Engine*>(e);
            if (engine.decoding && !engine.steps_count.load()) {
                engine.stepping.set_value();
                S16_CHECK(engine.resume_step.get_future().wait_for(5s) == std::future_status::ready);
            }
            return mock_step(e, tokens, cap, n);
        };
        HttpServerConfig cfg{};
        cfg.port = 0;
        const unsigned batch = decoding ? 4u : 32u;
        cfg.http_threads = batch + 2u;
        HttpServer srv(api, &eng, cfg);
        S16_CHECK(srv.start());
        const auto port = srv.bound_port();
        std::vector<std::future<int>> clients;
        auto start = [&](unsigned count) {
            clients.push_back(std::async(std::launch::async, [=] {
                const std::string body = R"({"thinking":false,"max_tokens":)" + std::to_string(count) +
                    R"(,"messages":[{"role":"user","content":"ok"}]})";
                return http_request_raw(port, "POST", "/v1/chat/completions", body).status_code;
            }));
        };
        auto await_queue = [&](uint64_t count) {
            const auto deadline = std::chrono::steady_clock::now() + 5s;
            while (true) {
                const auto stats = json(http_request_raw(port, "GET", "/metrics?format=json").body);
                if (stats.get_or_null("queued_generations").as_uint64() == count) break;
                S16_CHECK(std::chrono::steady_clock::now() < deadline);
            }
        };
        if (decoding) {
            start(6); // Two three-token decode steps.
            S16_CHECK(eng.stepping.get_future().wait_for(5s) == std::future_status::ready);
        }
        start(1);
        if (decoding) {
            await_queue(1);
            eng.resume_step.set_value();
        }
        S16_CHECK(eng.submitted.get_future().wait_for(5s) == std::future_status::ready);
        for (unsigned i = 1; i < batch; ++i) start(1);
        await_queue(batch - 1u);
        eng.resume_submit.set_value();
        for (auto& client : clients) S16_CHECK(client.get() == 200);
        srv.stop();
        // All short prefills arrive before the next engine step,
        // including when an older stream has one more decode step.
        S16_CHECK(eng.steps_count.load() == (decoding ? 2u : 1u));
        S16_CHECK(eng.emitted_total.load() == batch + (decoding ? 6u : 0u));
    }
}

void test_prefill_debounce_deadlines() {
    using namespace std::chrono_literals;
    using detail::idle_prefill_deadline;
    const auto first = std::chrono::steady_clock::time_point{} + 1s;
    S16_CHECK(idle_prefill_deadline(first, first - 100us, 1, false) == first + 2ms);
    // No parser remains between successive SSH channel opens. Each
    // completed request still leaves a fresh 2.5 ms quiet interval.
    for (unsigned i = 1; i <= 31; ++i) {
        const auto arrival = first + i * 500us;
        S16_CHECK(idle_prefill_deadline(first, arrival, i, true) == first + 22ms);
        S16_CHECK(idle_prefill_deadline(first, arrival, i + 1, false) == arrival + 2500us);
    }
    S16_CHECK(idle_prefill_deadline(first, first + 21ms, 4, false) == first + 22ms);
    S16_CHECK(idle_prefill_deadline(first, first + 21ms, 4, true) == first + 22ms);
    S16_CHECK(idle_prefill_deadline(first, first + 1ms, 1, false) == first + 3500us);
}

void test_prefill_wait_and_parser_accounting() {
    using namespace std::chrono_literals;
    s16_engine_s eng;
    HttpServerConfig cfg{};
    cfg.port = 0;
    HttpServer srv(make_mock_api_table(), &eng, cfg);
    S16_CHECK(srv.start());
    const auto port = srv.bound_port();
    auto observe = [&](uint64_t parsing, uint64_t waits) {
        const auto deadline = std::chrono::steady_clock::now() + 5s;
        for (;;) {
            const auto m = json(http_request_raw(port, "GET", "/metrics?format=json").body);
            S16_CHECK(m.get_or_null("prefill_waits_total").as_uint64(UINT64_MAX) == waits);
            if (m.get_or_null("in_flight_parsing_connections").as_uint64(UINT64_MAX) == parsing) break;
            S16_CHECK(std::chrono::steady_clock::now() < deadline);
        }
    };
    auto generate = [&] {
        const auto body = R"({"thinking":false,"max_tokens":1,"messages":[{"role":"user","content":"ok"}]})";
        S16_CHECK(http_request_raw(port, "POST", "/v1/chat/completions", body).status_code == 200);
    };
    generate();
    observe(0u, 1u); // Idle peek, no sibling.

    // An accepted connection may precede its first byte. While it is
    // stalled, the other request must still complete after just one wait.
    const int sibling = connect_local(port);
    observe(1u, 1u);
    generate();
    observe(1u, 2u);
    const std::string headers = "GET /health HTTP/1.1\r\nHost: localhost\r\n\r\n";
    S16_CHECK(::send(sibling, headers.data(), headers.size(), 0) == static_cast<ssize_t>(headers.size()));
    observe(0u, 2u);
    generate(); // Idle keep-alive does not count as a parser.
    observe(0u, 3u);
    S16_CHECK(::send(sibling, "P", 1, 0) == 1);
    observe(1u, 3u);
    generate();
    observe(1u, 4u);
    ::close(sibling); // Partial request disconnect must drop its count.
    observe(0u, 4u);
    S16_CHECK(http_request_raw(port, "POST", "/v1/messages", "{").status_code == 400);
    generate();
    observe(0u, 5u);
    srv.stop();

    auto api = make_mock_api_table();
    api.engine_info = [](const s16_engine_t* e, s16_engine_info_t* info) {
        const auto st = mock_info(e, info);
        info->max_slots = 1;
        return st;
    };
    HttpServer single(api, &eng, cfg);
    S16_CHECK(single.start());
    const auto body = R"({"thinking":false,"max_tokens":1,"messages":[{"role":"user","content":"ok"}]})";
    S16_CHECK(http_request_raw(single.bound_port(), "POST", "/v1/chat/completions", body).status_code == 200);
    const auto stats = json(http_request_raw(single.bound_port(), "GET", "/metrics?format=json").body);
    S16_CHECK(stats.get_or_null("prefill_waits_total").as_uint64(UINT64_MAX) == 0u);
    single.stop();
}

void test_agent_tool_policy_streams_and_history() {
    s16_engine_s eng;
    HttpServerConfig cfg{};
    cfg.port = 0u;
    cfg.smooth_sse_pacing = false;
    HttpServer srv(make_mock_api_table(), &eng, cfg);
    S16_CHECK(srv.start());
    const auto port = srv.bound_port();
    constexpr auto chat = "/v1/chat/completions";
    constexpr auto messages = "/v1/messages";
    constexpr auto responses = "/v1/responses";
    auto post = [&](std::string_view path, const JsonValue& body, int expected = 200) {
        const auto reply = http_request_raw(port, "POST", path, body.dump_compact());
        S16_CHECK(reply.status_code == expected);
        S16_CHECK(reply.body.find("<|") == std::string::npos);
        return reply.body;
    };
    auto last_prompt = [&]() {
        std::lock_guard<std::mutex> lk(eng.mu);
        return srv.tokenizer().decode(eng.submitted_prompts.back());
    };
    auto policy = [&]() {
        std::lock_guard<std::mutex> lk(eng.mu);
        return json(eng.registered_grammars.back());
    };
    // Mid-turn instruction updates, client-side discovery, redaction and
    // hosted descriptors must work on every endpoint, including token counts.
    auto body = json(R"({
        "messages":[
            {"role":"user","content":"initial"},
            {"role":"assistant","content":[{"type":"redacted_thinking","data":"opaque_bytes"},
                {"type":"tool_use","name":"ToolSearch","id":"lookup","input":{}}]},
            {"role":"system","content":[{"type":"text","text":"change_a"}]},
            {"role":"user","content":[{"type":"tool_result","tool_use_id":"lookup",
                "content":[{"type":"tool_reference","tool_name":"Read"}]}]},
            {"role":"developer","content":"change_b"}
        ],
        "tools":[
            {"name":"ToolSearch","input_schema":{}},
            {"name":"Read","defer_loading":true,"input_schema":{"type":"object",
                "properties":{"path":{"type":"string"}},"required":["path"]}},
            {"name":"Deferred","defer_loading":true,"input_schema":{}},
            {"name":"Edit","input_schema":{"type":"object"}},
            {"name":"Ping","input_schema":{}},
            {"type":"web_search_1","name":"hosted_search"},
            {"type":"web_fetch_1","name":"hosted_fetch"},
            {"type":"tool_search_tool_regex","name":"hosted_discovery"}
        ]
    })");
    const auto count = json(post("/v1/messages/count_tokens", body));
    const auto translated = json(post("/v1/tokenize", body));
    S16_CHECK(count.get_or_null("input_tokens") == translated.get_or_null("count"));
    {
        std::lock_guard<std::mutex> lk(eng.mu);
        S16_CHECK(eng.submitted_prompts.empty());
    }
    const std::string path = "src/测试 \"A\".cpp";
    const std::string nested = R"json({"config":{"items":[true,2,null]},"code":"print(\"你好\")\n"})json";
    auto parallel = [&]() {
        eng.enqueue_xtml_reply("reason", "preamble", "Read", "path", path, {}, {},
                               {{"Edit", nested}, {"Ping", ""}});
    };
    auto check_args = [&](const std::vector<std::string>& args) {
        S16_CHECK(args.size() == 3u);
        S16_CHECK(json(args[0]).get_or_null("path").as_string() == path);
        S16_CHECK(json(args[1]) == json(nested));
        S16_CHECK(json(args[2]) == JsonValue::make_object());
    };
    auto check_prompt = [&]() {
        const auto text = last_prompt();
        const auto initial = text.find("initial");
        const auto result = text.find("Tool reference: Read");
        const auto first_update = text.find("change_a");
        const auto second_update = text.find("change_b");
        S16_CHECK(initial < result && result != std::string::npos);
        S16_CHECK(first_update < second_update && second_update != std::string::npos);
        const char* mode = std::getenv("S16_SYSTEM_MESSAGE_POLICY");
        if (!mode || !*mode) mode = std::getenv("S16_SYSTEM_MESSAGES");
        if (mode && std::string_view(mode) == "fold") {
            S16_CHECK(second_update < initial);
        } else {
            S16_CHECK(result < first_update);
        }
        S16_CHECK(text.find("opaque_bytes") == std::string::npos);
        S16_CHECK(text.find("hosted_") == std::string::npos);
        S16_CHECK(text.find("Deferred") == std::string::npos);
        S16_CHECK(policy().get_or_null("tools").size() == 4u);
    };

    body.set("stream", true);
    body.set("stream_options", json(R"({"include_usage":true})"));
    body.set("tool_choice", "auto");
    parallel();
    auto chunks = parse_sse_stream(post(chat, body));
    check_prompt();
    S16_CHECK(chunks.back().data == "[DONE]");
    std::vector<std::string> args;
    std::set<std::string> ids;
    std::string finish;
    for (const auto& chunk : chunks) {
        if (chunk.data == "[DONE]") break;
        const auto row = json(chunk.data);
        const auto& choices = row.get_or_null("choices").as_array();
        if (choices.empty()) {
            S16_CHECK(row.get_or_null("usage").get_or_null("prompt_tokens") == translated.get_or_null("count"));
            continue;
        }
        S16_CHECK(row.contains("usage") && row.get_or_null("usage").is_null());
        const auto& choice = choices[0];
        finish += choice.get_or_null("finish_reason").as_string();
        for (const auto& call : choice.get_or_null("delta").get_or_null("tool_calls").as_array()) {
            auto i = call.get_or_null("index").as_uint64(99u);
            if (call.contains("id")) {
                S16_CHECK(i == args.size());
                S16_CHECK(call.get_or_null("type").as_string() == "function");
                S16_CHECK(ids.insert(call.get_or_null("id").as_string()).second);
                args.emplace_back();
            }
            S16_CHECK(i < args.size());
            args[i] += call.get_or_null("function").get_or_null("arguments").as_string();
        }
    }
    S16_CHECK(finish == "tool_calls");
    check_args(args);

    auto anthropic = body;
    anthropic.set("tool_choice", json(R"({"type":"any"})"));
    parallel();
    const auto blocks = parse_sse_stream(post(messages, anthropic));
    check_prompt();
    S16_CHECK(policy().get_or_null("s16_tool_choice").as_string() == "required");
    args.clear();
    ids.clear();
    unsigned index = 0u;
    bool open = false;
    for (const auto& block : blocks) {
        const auto row = json(block.data);
        if (block.event_type.starts_with("content_block_")) S16_CHECK(row.get_or_null("index").as_uint64(99u) == index);
        if (block.event_type == "content_block_start") {
            S16_CHECK(!open);
            open = true;
            const auto& cb = row.get_or_null("content_block");
            if (cb.get_or_null("type").as_string() == "tool_use") {
                S16_CHECK(ids.insert(cb.get_or_null("id").as_string()).second);
                args.emplace_back();
            }
        } else if (block.event_type == "content_block_stop") {
            S16_CHECK(open);
            open = false;
            ++index;
        } else if (block.event_type == "content_block_delta") {
            S16_CHECK(open);
            const auto& d = row.get_or_null("delta");
            if (d.get_or_null("type").as_string() == "input_json_delta") {
                S16_CHECK(!args.empty());
                args.back() += d.get_or_null("partial_json").as_string();
            }
        } else if (block.event_type == "message_delta") {
            S16_CHECK(row.get_or_null("delta").get_or_null("stop_reason").as_string() == "tool_use");
        }
    }
    S16_CHECK(!open && index == 5u && blocks.back().event_type == "message_stop");
    check_args(args);

    auto response = body;
    response.set("input", body.get_or_null("messages"));
    response.erase("messages");
    response.set("tools", json(R"([
        {"type":"function","name":"Read","defer_loading":true,"parameters":{"type":"object"}},
        {"type":"function","name":"Deferred","defer_loading":true,"parameters":{}},
        {"type":"function","name":"Edit","parameters":{"type":"object"}},
        {"type":"function","name":"Ping","parameters":{}},
        {"type":"function","name":"ToolSearch","parameters":{}},
        {"type":"web_search_preview","name":"hosted_search"}
    ])"));
    parallel();
    auto events = parse_sse_stream(post(responses, response));
    check_prompt();
    args.clear();
    ids.clear();
    JsonValue::Array items;
    JsonValue completed;
    uint64_t seq = 0u;
    for (const auto& event : events) {
        const auto row = json(event.data);
        S16_CHECK(row.get_or_null("sequence_number").as_int64(-1) == static_cast<int64_t>(seq++));
        if (event.event_type == "response.output_item.added") {
            S16_CHECK(row.get_or_null("output_index").as_uint64(99u) == items.size());
            items.push_back(row.get_or_null("item"));
            if (items.back().get_or_null("type").as_string() == "function_call") {
                S16_CHECK(ids.insert(items.back().get_or_null("call_id").as_string()).second);
                args.emplace_back();
            }
        } else if (event.event_type.starts_with("response.function_call_arguments.")) {
            S16_CHECK(!args.empty() && !items.empty());
            S16_CHECK(row.get_or_null("output_index").as_uint64(99u) == items.size() - 1u);
            S16_CHECK(row.get_or_null("item_id") == items.back().get_or_null("id"));
            if (event.event_type.ends_with(".delta")) args.back() += row.get_or_null("delta").as_string();
            else S16_CHECK(row.get_or_null("arguments").as_string() == args.back());
        } else if (event.event_type == "response.output_item.done") {
            S16_CHECK(!items.empty() && items.back().get_or_null("id") == row.get_or_null("item").get_or_null("id"));
            items.back() = row.get_or_null("item");
        } else if (event.event_type == "response.completed") completed = row.get_or_null("response");
    }
    S16_CHECK(items.size() == 5u && completed.get_or_null("output") == JsonValue(items));
    check_args(args);

    // Replay the complete response, including reasoning, returned call IDs and out-of-order results.
    response.set("stream", false);
    response.set("tool_choice", json(R"({"type":"function","name":"Read"})"));
    auto input = body.get_or_null("messages");
    for (const auto& item : items) input.push_back(item);
    for (unsigned i : {4u, 3u, 2u}) {
        input.push_back(JsonValue::make_object({
            {"type", "function_call_output"}, {"call_id", items[i].get_or_null("call_id")},
            {"output", i == 2u ? json(R"([{"type":"input_text","text":"retry_file"}])")
                              : json(R"({"ok":true})")}, {"is_error", i == 2u}}));
    }
    response.set("input", input);
    for (int turn = 0; turn < 6; ++turn) {
        eng.enqueue_xtml_reply("plan", "", "Read", "path", "item_" + std::to_string(turn));
        const auto r = json(post(responses, response));
        S16_CHECK(policy().get_or_null("name").as_string() == "Read");
        S16_CHECK(last_prompt().find("Error: retry_file") != std::string::npos);
        for (int i = 0; i < turn; ++i) {
            S16_CHECK(last_prompt().find("item_" + std::to_string(i)) != std::string::npos);
            S16_CHECK(last_prompt().find("result_" + std::to_string(i)) != std::string::npos);
        }
        const auto& output = r.get_or_null("output").as_array();
        S16_CHECK(output.size() == 2u && output.back().get_or_null("name").as_string() == "Read");
        response.set("previous_response_id", r.get_or_null("id"));
        response.set("input", JsonValue::Array{JsonValue::make_object({
            {"type","function_call_output"}, {"call_id", output.back().get_or_null("call_id")},
            {"output", "result_" + std::to_string(turn)}})});
    }

    // A plain string resembling a reference cannot enable a deferred tool.
    auto discovery = json(R"({
        "messages":[{"role":"user","content":"probe"},
            {"role":"assistant","content":[{"type":"tool_use","id":"t","name":"ToolSearch","input":{}}]},
            {"role":"user","content":[{"type":"tool_result","tool_use_id":"t","content":[
                {"type":"tool_reference","tool_name":"Unknown"},
                {"type":"text","text":"Tool reference: Deferred"}]}]}],
        "tools":[{"name":"ToolSearch","input_schema":{}},
                 {"name":"Deferred","defer_loading":true,"input_schema":{}}]
    })");
    post(messages, discovery);
    S16_CHECK(policy().get_or_null("tools").size() == 1u);
    S16_CHECK(policy().dump_compact().find("Unknown") == std::string::npos);
    discovery.set("tool_choice", json(R"({"type":"tool","name":"Deferred"})"));
    eng.enqueue_xtml_reply("plan", "", "Deferred");
    post(messages, discovery);
    S16_CHECK(policy().get_or_null("tools").size() == 2u);
    discovery.erase("tool_choice");
    discovery.find_mut("messages")->push_back(json(R"({"role":"assistant",
        "tool_calls":[{"id":"prior","type":"function","function":{"name":"Deferred","arguments":"{}"}}]})"));
    discovery.find_mut("messages")->push_back(json(R"({"role":"tool","tool_call_id":"prior","content":"ok"})"));
    post(chat, discovery);
    S16_CHECK(policy().get_or_null("tools").size() == 2u);
    discovery.set("messages", json(R"([{"role":"user","content":"probe"}])"));
    discovery.set("tools", json(R"([{"name":"Deferred","defer_loading":true,"input_schema":{}}])"));
    post(messages, discovery);
    S16_CHECK(policy().get_or_null("tools").size() == 1u);
    discovery.erase("tools");
    discovery.set("tool_choice", "none");
    post(chat, discovery);
    S16_CHECK(policy().get_or_null("tools").is_array() && !policy().get_or_null("tools").size());

    body.set("stream", false);
    body.set("parallel_tool_calls", false);
    body.set("tool_choice", "required");
    parallel();
    const auto single = json(post(chat, body));
    S16_CHECK(single.get_or_null("choices").as_array()[0].get_or_null("message").get_or_null("tool_calls").size() == 1u);
    S16_CHECK(!policy().get_or_null("parallel_tool_calls").as_bool(true));
    body.set("tool_choice", "none");
    parallel();
    const auto suppressed = json(post(chat, body));
    S16_CHECK(suppressed.get_or_null("choices").as_array()[0].get_or_null("finish_reason").as_string() == "stop");
    S16_CHECK(!suppressed.get_or_null("choices").as_array()[0].get_or_null("message").contains("tool_calls"));
    body.set("tool_choice", json(R"({"type":"tool","name":"Ping","disable_parallel_tool_use":true})"));
    eng.enqueue_xtml_reply("go", "", "Ping");
    const auto pong = json(post(messages, body));
    S16_CHECK(pong.get_or_null("stop_reason").as_string() == "tool_use");
    S16_CHECK(pong.get_or_null("content").as_array().back().get_or_null("input") == JsonValue::make_object());
    body.set("tool_choice", json(R"({"type":"function","function":{"name":"Read"}})"));
    eng.enqueue_xtml_reply("", "", "Read", "path", "sample");
    S16_CHECK(json(post(chat, body)).get_or_null("choices").as_array()[0].get_or_null("finish_reason").as_string() == "tool_calls");
    eng.enqueue_xtml_reply("", "", "Read"); // missing required parameter
    post(chat, body, 500);
    eng.enqueue_xtml_reply("", "", "Ping"); // wrong tool
    post(chat, body, 500);
    eng.enqueue_xtml_reply("", "no calls"); // missing forced tool
    post(chat, body, 500);
    body.set("tool_choice", json(R"({"type":"tool","name":"hosted_fetch"})"));
    post(messages, body, 400);
    body.set("tool_choice", "required");
    body.set("tools", JsonValue::make_array());
    post(chat, body, 400);
    // A request being uploaded is work even before an engine slot exists.
    const int uploading = connect_local(port);
    const std::string headers = "POST /v1/tokenize HTTP/1.1\r\nHost: localhost\r\n"
                                "Expect: 100-continue\r\nContent-Length: 2\r\nConnection: close\r\n\r\n";
    S16_CHECK(::send(uploading, headers.data(), headers.size(), 0) == static_cast<ssize_t>(headers.size()));
    expect_continue(uploading);
    auto pending = [&]() {
        const auto stats = json(http_request_raw(port, "GET", "/metrics?format=json").body);
        return stats.get_or_null("pending_requests").as_int64(-1);
    };
    S16_CHECK(pending() == 1);
    ::close(uploading);
    for (int i = 0; i < 50 && pending(); ++i) std::this_thread::sleep_for(std::chrono::milliseconds(2));
    S16_CHECK(pending() == 0);
    srv.stop();
}

/* ============================================================================
 * 4. Part B: Live `dlopen("build/libs16_cpu.{dylib,so}")` 16-Rank Cluster E2E!
 * ============================================================================ */

std::string find_cpu_engine_shlib() {
    if (const char* env_p = std::getenv("S16_E2E_CPU_LIB")) {
        S16_CHECK(env_p[0] != '\0');
        return env_p;
    }
#if defined(__APPLE__)
    static constexpr const char* kPaths[] = {
        "build/libs16_cpu.dylib",
        "./libs16_cpu.dylib"
    };
#else
    static constexpr const char* kPaths[] = {
        "build/libs16_cpu.so",
        "./libs16_cpu.so"
    };
#endif
    for (const char* p : kPaths) {
        if (::access(p, R_OK) == 0) return std::string(p);
    }
    return {};
}

void test_live_dlopen_16rank_cluster_http_sse_e2e() {
    const std::string shlib_path = find_cpu_engine_shlib();
    if (shlib_path.empty()) {
        std::printf("    [INFO] libs16_cpu shared library not built yet; skipping dlopen 16-rank E2E.\n");
        return;
    }

    EngineLibraryLoader loader;
    std::string err;
    if (!loader.load(shlib_path, &err)) {
        std::fprintf(stderr, "[FAIL] %s\n", err.c_str());
        std::exit(1);
    }

    /* Boot a REAL 16-rank simulated Kimi K3.1 Pro (`micro_16rank`) cluster over SimulatedK2K8Fabric! */
    s16_init_cfg_t init_cfg{};
    init_cfg.abi_version          = S16_ABI_VERSION;
    init_cfg.struct_size          = sizeof(s16_init_cfg_t);
    init_cfg.rank                 = 0u;
    init_cfg.world_size           = 16u;
    init_cfg.ep_size              = 16u;
    init_cfg.moe_tp_size          = 1u;
    init_cfg.max_slots            = 16u;
    init_cfg.max_model_len        = 1024u;
    init_cfg.kv_pool_tokens       = 1024u;
    init_cfg.max_tree_nodes       = 8u;
    init_cfg.prefill_chunk_tokens = 256u;
    init_cfg.init_flags           = S16_INIT_FLAG_SIM_FABRIC |
                                    S16_INIT_FLAG_CPU_BACKEND |
                                    S16_INIT_FLAG_MICRO_16RANK |
                                    S16_INIT_FLAG_DSPARK |
                                    S16_INIT_FLAG_VISION |
                                    S16_INIT_FLAG_VRM_PACE;
    init_cfg.vrm_pace_hold_c      = 81.5f;
    init_cfg.gpc_clock_cap_mhz    = 2200u;

    s16_engine_t* engine = nullptr;
    const s16_status_t cst = loader.api().engine_create(&init_cfg, &engine);
    S16_CHECK(cst == S16_OK && engine != nullptr);

    HttpServerConfig hcfg{};
    hcfg.host              = "127.0.0.1";
    hcfg.port              = 0u;
    hcfg.http_threads      = 4u;
    hcfg.smooth_sse_pacing = false;

    {
        HttpServer srv(loader.api(), engine, hcfg);
        S16_CHECK(srv.start(&err));
        const uint16_t port = srv.bound_port();
        S16_CHECK(port > 0u);
        S16_CHECK(srv.engine_info().world_size == 16u);
        S16_CHECK(srv.engine_info().vocab_size == 512u);

        /* 1. GET /health & /v1/models on live 16-rank cluster */
        const auto health = http_request_raw(port, "GET", "/health");
        S16_CHECK(health.status_code == 200);
        JsonValue hj;
        S16_CHECK(JsonValue::parse(health.body, hj));
        S16_CHECK(hj.get_or_null("status").as_string() == "ok");
        S16_CHECK(hj.get_or_null("world_size").as_int64() == 16);

        /* 2. Live OpenAI `/v1/chat/completions` SSE streaming across all 16 simulated Sparks! */
        const std::string chat_sse_req = R"({
            "model": "micro_16rank",
            "stream": true,
            "stream_options": {"include_usage": true},
            "max_tokens": 6,
            "temperature": 0.0,
            "chat_template_kwargs": {"thinking": false},
            "messages": [{"role": "user", "content": "Hello 16-Spark cluster!"}]
        })";
        const auto chat_sse = http_request_raw(port, "POST", "/v1/chat/completions", chat_sse_req);
        S16_CHECK(chat_sse.status_code == 200);
        const auto evs = parse_sse_stream(chat_sse.body);
        S16_CHECK(evs.size() >= 3u && evs.back().data == "[DONE]");

        int64_t completion_toks = 0;
        for (const auto& ev : evs) {
            if (ev.data == "[DONE]") break;
            JsonValue cj;
            S16_CHECK(JsonValue::parse(ev.data, cj));
            if (cj.contains("usage") && cj.get_or_null("usage").is_object()) {
                completion_toks = cj.get_or_null("usage").get_or_null("completion_tokens").as_int64();
            }
        }
        S16_CHECK(completion_toks >= 1 && completion_toks <= 6);

        /* 3. Warm Prefix Cache Hit on Turn 2 over the 16-rank HybridRadixPrefixCache! */
        /* Send >64 tokens (`OwnerCachePage64` boundary!) on Turn 1, then extend on Turn 2 */
        const std::string long_sys(220u, 'A');
        const std::string warm_req1 =
            R"({"model":"micro_16rank","stream":false,"max_tokens":3,"temperature":0.0,"chat_template_kwargs":{"thinking":false},"messages":[{"role":"system","content":")" +
            long_sys + R"("},{"role":"user","content":"Turn 1 query"}]})";
        const auto w1_res = http_request_raw(port, "POST", "/v1/chat/completions", warm_req1);
        S16_CHECK(w1_res.status_code == 200);

        const std::string warm_req2 =
            R"({"model":"micro_16rank","stream":false,"max_tokens":3,"temperature":0.0,"chat_template_kwargs":{"thinking":false},"messages":[{"role":"system","content":")" +
            long_sys + R"("},{"role":"user","content":"Turn 2 extended follow-up"}]})";
        const auto w2_res = http_request_raw(port, "POST", "/v1/chat/completions", warm_req2);
        S16_CHECK(w2_res.status_code == 200);

        /* 4. Live OpenAI `/v1/responses` + Anthropic `/v1/messages` SSE over 16-rank engine */
        const auto resp_api = http_request_raw(
            port, "POST", "/v1/responses",
            R"({"model":"micro_16rank","max_output_tokens":4,"input":"Ping 16 ranks"})");
        S16_CHECK(resp_api.status_code == 200);

        const auto anth_api = http_request_raw(
            port, "POST", "/v1/messages",
            R"({"model":"micro_16rank","max_tokens":4,"stream":true,"thinking":{"type":"disabled"},"messages":[{"role":"user","content":"Anthropic 16-rank check"}]})");
        S16_CHECK(anth_api.status_code == 200);
        S16_CHECK(anth_api.body.find("event: message_stop") != std::string::npos);

        /* 5. Multimodal PNG `image_url` over 16-rank MoonViT3d (`patch_size=4, merge=2 -> 8x8`) */
        DecodedImage img8;
        img8.width  = 8u;
        img8.height = 8u;
        img8.rgb_hwc.assign(8u * 8u * 3u, 200u);
        const auto png8 = encode_rgb_to_png(img8);
        const std::string uri8 =
            "data:image/png;base64," + base64_encode(png8.data(), png8.size());
        const std::string mm16_req =
            R"({"model":"micro_16rank","max_tokens":3,"chat_template_kwargs":{"thinking":false},"messages":[{"role":"user","content":[{"type":"text","text":"Img:"},{"type":"image_url","image_url":{"url":")" +
            uri8 + R"("}}]}]})";
        const auto mm16_res = http_request_raw(port, "POST", "/v1/chat/completions", mm16_req);
        if (mm16_res.status_code != 200) {
            std::fprintf(stderr, "mm16_res failed (%d): %s\n",
                         mm16_res.status_code, mm16_res.body.c_str());
        }
        S16_CHECK(mm16_res.status_code == 200);

        /* 6. Stochastic Sampling (`temperature=1.0` & omitted K3.1 default), Seed Determinism,
         *    `presence_penalty`/`frequency_penalty`, Out-of-Range HTTP 400, & W=8 JSON Schema! */
        auto chat_completion_content = [&](const std::string& req_json) -> std::string {
            const auto res = http_request_raw(port, "POST", "/v1/chat/completions", req_json);
            if (res.status_code != 200) {
                std::fprintf(stderr, "chat_completion_content failed (%d): %s\n",
                             res.status_code, res.body.c_str());
            }
            S16_CHECK(res.status_code == 200);
            JsonValue j;
            S16_CHECK(JsonValue::parse(res.body, j));
            return j.get_or_null("choices").as_array()[0]
                    .get_or_null("message")
                    .get_or_null("content").as_string();
        };

        /* (a) Omitted temperature uses Kimi K3.1 Pro default (T=1.0, top_p=0.95 -> kSharedGumbel)
         *     and explicit temperature=1.0 with distinct seeds produces distinct non-greedy outputs! */
        const std::string out_default_s101 = chat_completion_content(
            R"({"model":"micro_16rank","max_tokens":10,"seed":101,"ignore_eos":true,"chat_template_kwargs":{"thinking":false},"messages":[{"role":"user","content":"Stochastic probe"}]})");
        const std::string out_default_s202 = chat_completion_content(
            R"({"model":"micro_16rank","max_tokens":10,"seed":202,"ignore_eos":true,"chat_template_kwargs":{"thinking":false},"messages":[{"role":"user","content":"Stochastic probe"}]})");
        S16_CHECK(out_default_s101 != out_default_s202);

        constexpr const char* zero_seed =
            R"({"model":"micro_16rank","temperature":1.0,"max_tokens":10,"seed":0,"ignore_eos":true,"chat_template_kwargs":{"thinking":false},"messages":[{"role":"user","content":"Stochastic probe"}]})";
        const auto seeded_zero = chat_completion_content(zero_seed);
        S16_CHECK(!seeded_zero.empty() && seeded_zero == chat_completion_content(zero_seed));

        const std::string out_t1_s101 = chat_completion_content(
            R"({"model":"micro_16rank","temperature":1.0,"top_p":0.95,"max_tokens":10,"seed":101,"ignore_eos":true,"chat_template_kwargs":{"thinking":false},"messages":[{"role":"user","content":"Stochastic probe"}]})");
        const std::string out_t1_s202 = chat_completion_content(
            R"({"model":"micro_16rank","temperature":1.0,"top_p":0.95,"max_tokens":10,"seed":202,"ignore_eos":true,"chat_template_kwargs":{"thinking":false},"messages":[{"role":"user","content":"Stochastic probe"}]})");
        S16_CHECK(out_t1_s101 != out_t1_s202);

        /* (b) Identical seed=101 (and omitted vs explicit K3.1 defaults T=1.0, top_p=0.95) is 100% deterministic! */
        const std::string out_t1_s101_repeat = chat_completion_content(
            R"({"model":"micro_16rank","temperature":1.0,"top_p":0.95,"max_tokens":10,"seed":101,"ignore_eos":true,"no_prefix_cache":true,"chat_template_kwargs":{"thinking":false},"messages":[{"role":"user","content":"Stochastic probe"}]})");
        S16_CHECK(out_t1_s101 == out_default_s101);
        S16_CHECK(out_t1_s101 == out_t1_s101_repeat);

        /* (c) frequency_penalty=2.0 + presence_penalty=2.0 alters token selection vs 0.0 */
        const std::string out_pen0 = chat_completion_content(
            R"({"model":"micro_16rank","temperature":0.8,"top_k":4,"presence_penalty":0.0,"frequency_penalty":0.0,"max_tokens":48,"seed":101,"ignore_eos":true,"chat_template_kwargs":{"thinking":false},"messages":[{"role":"user","content":"Penalty probe"}]})");
        const std::string out_pen2 = chat_completion_content(
            R"({"model":"micro_16rank","temperature":0.8,"top_k":4,"presence_penalty":2.0,"frequency_penalty":2.0,"max_tokens":48,"seed":101,"ignore_eos":true,"chat_template_kwargs":{"thinking":false},"messages":[{"role":"user","content":"Penalty probe"}]})");
        S16_CHECK(!out_pen0.empty() && !out_pen2.empty() && out_pen0 != out_pen2);

        /* (d) Out-of-range sampling parameters return clean HTTP 400 Bad Request JSON errors */
        const auto bad_temp = http_request_raw(
            port, "POST", "/v1/chat/completions",
            R"({"model":"micro_16rank","temperature":-0.5,"messages":[{"role":"user","content":"x"}]})");
        S16_CHECK(bad_temp.status_code == 400);

        const auto bad_topp_hi = http_request_raw(
            port, "POST", "/v1/chat/completions",
            R"({"model":"micro_16rank","top_p":1.5,"messages":[{"role":"user","content":"x"}]})");
        S16_CHECK(bad_topp_hi.status_code == 400);

        const auto bad_topp_zero = http_request_raw(
            port, "POST", "/v1/responses",
            R"({"model":"micro_16rank","top_p":0.0,"input":"x"})");
        S16_CHECK(bad_topp_zero.status_code == 400);

        const auto bad_topk = http_request_raw(
            port, "POST", "/v1/chat/completions",
            R"({"model":"micro_16rank","top_k":-2,"messages":[{"role":"user","content":"x"}]})");
        S16_CHECK(bad_topk.status_code == 400);

        const auto bad_pres = http_request_raw(
            port, "POST", "/v1/chat/completions",
            R"({"model":"micro_16rank","presence_penalty":2.5,"messages":[{"role":"user","content":"x"}]})");
        S16_CHECK(bad_pres.status_code == 400);

        const auto bad_freq = http_request_raw(
            port, "POST", "/v1/messages",
            R"({"model":"micro_16rank","max_tokens":8,"frequency_penalty":-2.5,"messages":[{"role":"user","content":"x"}]})");
        S16_CHECK(bad_freq.status_code == 400);

        /* (e) Live 16-Rank W=8 Speculative Tree + temperature=1.0 + response_format: json_schema across 8 seeds! */
        const std::string live_schema_json =
            R"({"type":"object","properties":{"status":{"type":"string","enum":["ready","running","done"]},"count":{"type":"integer","minimum":1,"maximum":9},"ok":{"type":"boolean"}},"required":["status","count","ok"],"additionalProperties":false})";
        JsonSchemaGrammar validator;
        S16_CHECK(JsonSchemaGrammar::compile_str(live_schema_json, validator));

#if defined(__SANITIZE_THREAD__) || defined(__SANITIZE_ADDRESS__)
        constexpr int kLiveSchemaSeeds = 4;
#elif defined(__has_feature)
#if __has_feature(thread_sanitizer) || __has_feature(address_sanitizer)
        constexpr int kLiveSchemaSeeds = 4;
#else
        constexpr int kLiveSchemaSeeds = 8;
#endif
#else
        constexpr int kLiveSchemaSeeds = 8;
#endif
        std::set<std::string> distinct_schema_outputs;
        for (int s = 0; s < kLiveSchemaSeeds; ++s) {
            const std::string req_schema =
                R"({"model":"micro_16rank","temperature":1.0,"top_p":0.95,"max_tokens":96,"no_prefix_cache":)" +
                std::string(s == 0 ? "true" : "false") +
                R"(,"seed":)" +
                std::to_string(1001 + s * 97) +
                R"(,"chat_template_kwargs":{"thinking":false},"response_format":{"type":"json_schema","json_schema":{"name":"cluster_state","schema":)" +
                live_schema_json +
                R"(}},"messages":[{"role":"user","content":"Emit cluster_state JSON"}]})";
            const std::string jtxt = chat_completion_content(req_schema);

            JsonValue parsed_out;
            S16_CHECK(JsonValue::parse(jtxt, parsed_out) && parsed_out.is_object());
            std::string verr;
            if (!validator.validate_document(jtxt, &verr)) {
                std::fprintf(stderr, "Live HTTP JSON schema failed on seed idx %d: '%s' (%s)\n",
                             s, jtxt.c_str(), verr.c_str());
            }
            S16_CHECK(validator.validate_document(jtxt, &verr));
            const int64_t cnt_v = parsed_out.get_or_null("count").as_int64(-1);
            S16_CHECK(cnt_v >= 1 && cnt_v <= 9);
            S16_CHECK(parsed_out.get_or_null("ok").is_bool());
            distinct_schema_outputs.insert(jtxt);
        }
        S16_CHECK(distinct_schema_outputs.size() >= 2u);

        /* 7. Verify 16-rank RDMA / Step / Emitted telemetry via GET /metrics */
        const auto met = http_request_raw(port, "GET", "/metrics?format=json");
        S16_CHECK(met.status_code == 200);
        JsonValue met_j;
        S16_CHECK(JsonValue::parse(met.body, met_j));
        S16_CHECK(met_j.get_or_null("steps_total").as_uint64() > 0ULL);
        S16_CHECK(met_j.get_or_null("ep_size").as_int64() == 16);
        S16_CHECK(met_j.get_or_null("moe_tp_size").as_int64() == 1);
        S16_CHECK(met_j.get_or_null("emitted_tokens_total").as_uint64() >= 10ULL);
        S16_CHECK(met_j.get_or_null("rdma_bytes_tx_total").as_uint64() > 0ULL);

        std::printf(
            "    [16-RANK LIVE E2E] lib=%s steps=%llu emitted=%llu rdma_tx=%llu B\n",
            shlib_path.c_str(),
            static_cast<unsigned long long>(met_j.get_or_null("steps_total").as_uint64()),
            static_cast<unsigned long long>(met_j.get_or_null("emitted_tokens_total").as_uint64()),
            static_cast<unsigned long long>(met_j.get_or_null("rdma_bytes_tx_total").as_uint64()));

        srv.stop();
    }

    loader.api().engine_destroy(engine);
}

} // namespace

int main() {
    std::printf("=== spark16-fast Live HTTP/1.1 + Chunked SSE E2E Test Suite ===\n");
    S16_RUN_TEST(test_remote_bind_guardrail_and_worker_mode);
    S16_RUN_TEST(test_openai_chat_sync_sse_lru_grammar_and_vision);
    S16_RUN_TEST(test_openai_responses_and_anthropic_messages_e2e);
    S16_RUN_TEST(test_idle_prefill_redrain);
    S16_RUN_TEST(test_health_latches_fatal_step_and_queue);
    S16_RUN_TEST(test_http_capacity_errors_and_management_auth);
    S16_RUN_TEST(test_sse_idle_heartbeats);
    S16_RUN_TEST(test_sse_buffered_heartbeats);
    S16_RUN_TEST(test_cancel_swapped_queue_and_admission_disconnect);
    S16_RUN_TEST(test_absolute_request_read_deadline);
    S16_RUN_TEST(test_management_under_stream_saturation);
    S16_RUN_TEST(test_active_nonstream_cancellation);
    S16_RUN_TEST(test_stalled_sse_reader);
    S16_RUN_TEST(test_management_cancel_faults);
    S16_RUN_TEST(test_prefill_debounce_deadlines);
    S16_RUN_TEST(test_prefill_wait_and_parser_accounting);
    S16_RUN_TEST(test_agent_tool_policy_streams_and_history);
    S16_RUN_TEST(test_result_aware_loop_guard);
    S16_RUN_TEST(test_system_message_policy);
    S16_RUN_TEST(test_cleared_tool_result_prefix_reuse);
    S16_RUN_TEST(test_cleared_tool_result_headroom);
    S16_RUN_TEST(test_live_dlopen_16rank_cluster_http_sse_e2e);
    std::printf("=== ALL %d LIVE HTTP/SSE E2E TESTS PASSED ===\n", g_tests_run);
    return 0;
}
