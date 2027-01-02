#include "s16_http_server.hpp"
#include "s16_sha256.hpp"

#include <algorithm>
#include <cctype>
#include <cerrno>
#include <charconv>
#include <chrono>
#include <cmath>
#include <csignal>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <exception>
#include <ctime>
#include <sstream>

#include <arpa/inet.h>
#include <dlfcn.h>
#include <fcntl.h>
#include <netdb.h>
#include <netinet/in.h>
#include <netinet/tcp.h>
#include <poll.h>
#include <sys/socket.h>
#include <unistd.h>

namespace s16::front {

namespace {

#ifdef MSG_NOSIGNAL
constexpr int kSendNoSigFlags = MSG_NOSIGNAL;
#else
constexpr int kSendNoSigFlags = 0;
#endif

constexpr size_t kMaxHttpHeaderBytes = 65536u;
constexpr size_t kMaxHttpBodyBytes   = 64u * 1024u * 1024u; /* 64 MiB multimodal cap */
constexpr size_t kToolRestoreHeadroomTokens = 32768u;
constexpr uint32_t kTerminalTokFlags =
    S16_TOK_FLAG_FINISHED_EOS |
    S16_TOK_FLAG_FINISHED_LENGTH |
    S16_TOK_FLAG_FINISHED_STOP;

void* dlsym_lookup_cb(void* handle, const char* symbol_name) {
    return ::dlsym(handle, symbol_name);
}

inline std::string to_lower(std::string_view sv) {
    std::string out(sv);
    for (char& c : out) {
        if (c >= 'A' && c <= 'Z') c = static_cast<char>(c - 'A' + 'a');
    }
    return out;
}

inline std::string_view trim_sv(std::string_view sv) noexcept {
    while (!sv.empty() && (sv.front() == ' ' || sv.front() == '\t' ||
                           sv.front() == '\r' || sv.front() == '\n')) {
        sv.remove_prefix(1u);
    }
    while (!sv.empty() && (sv.back() == ' ' || sv.back() == '\t' ||
                           sv.back() == '\r' || sv.back() == '\n')) {
        sv.remove_suffix(1u);
    }
    return sv;
}

uint64_t unix_epoch_seconds() noexcept {
    return static_cast<uint64_t>(std::time(nullptr));
}

bool configure_accepted_socket(int fd) noexcept {
    // Darwin can block inside a large send despite MSG_DONTWAIT. Both the
    // request reader and response writer poll before accessing this socket.
    const int flags = ::fcntl(fd, F_GETFL);
    if (flags < 0 || ::fcntl(fd, F_SETFL, flags | O_NONBLOCK) < 0) return false;
    int one = 1;
#ifdef SO_NOSIGPIPE
    (void)::setsockopt(fd, SOL_SOCKET, SO_NOSIGPIPE, &one, sizeof(one));
#endif
    (void)::setsockopt(fd, IPPROTO_TCP, TCP_NODELAY, &one, sizeof(one));
    return true;
}

bool send_all_bytes(int fd, const char* data, size_t len) noexcept {
    using namespace std::chrono;
    const auto deadline = steady_clock::now() + seconds(15);
    size_t sent = 0u;
    while (sent < len) {
        struct pollfd pfd{};
        pfd.fd     = fd;
        pfd.events = POLLOUT;
        const auto left = ceil<milliseconds>(deadline - steady_clock::now()).count();
        if (left <= 0) return false;
        const int pr = ::poll(&pfd, 1u, static_cast<int>(left));
        if (pr < 0 && errno == EINTR) continue;
        if (pr <= 0) return false;
        if ((pfd.revents & (POLLERR | POLLHUP | POLLNVAL)) != 0) return false;

        // Readiness only promises some space. A blocking send of the full
        // frame can otherwise wait indefinitely, even after a successful poll.
        const ssize_t n = ::send(fd, data + sent, len - sent, kSendNoSigFlags | MSG_DONTWAIT);
        if (n < 0) {
            if (errno == EINTR || errno == EAGAIN || errno == EWOULDBLOCK) continue;
            return false;
        }
        if (n == 0) return false;
        sent += static_cast<size_t>(n);
    }
    return true;
}

bool send_all_str(int fd, std::string_view sv) noexcept {
    return send_all_bytes(fd, sv.data(), sv.size());
}

bool is_client_socket_disconnected(int fd) noexcept {
    struct pollfd pfd{};
    pfd.fd     = fd;
    pfd.events = POLLIN;
    const int pr = ::poll(&pfd, 1u, 0);
    if (pr <= 0) return false;
    if ((pfd.revents & (POLLERR | POLLHUP | POLLNVAL)) != 0) return true;
    if ((pfd.revents & POLLIN) != 0) {
        char peek_byte = 0;
        const ssize_t n = ::recv(fd, &peek_byte, 1u, MSG_PEEK | MSG_DONTWAIT);
        if (n == 0 || (n < 0 && errno != EAGAIN && errno != EWOULDBLOCK && errno != EINTR))
            return true;
    }
    return false;
}

const char* http_status_reason(int code) noexcept {
    switch (code) {
        case 200: return "OK";
        case 202: return "Accepted";
        case 400: return "Bad Request";
        case 401: return "Unauthorized";
        case 403: return "Forbidden";
        case 404: return "Not Found";
        case 405: return "Method Not Allowed";
        case 408: return "Request Timeout";
        case 413: return "Payload Too Large";
        case 500: return "Internal Server Error";
        case 503: return "Service Unavailable";
        default:  return "OK";
    }
}

bool send_http_response(
    int fd,
    int status_code,
    std::string_view content_type,
    std::string_view body,
    bool keep_alive)
{
    std::string hdr = "HTTP/1.1 " + std::to_string(status_code) + " " +
                      http_status_reason(status_code) + "\r\n";
    hdr += "Content-Type: ";
    hdr.append(content_type);
    hdr += "\r\nContent-Length: " + std::to_string(body.size()) + "\r\n";
    hdr += keep_alive ? "Connection: keep-alive\r\n\r\n" : "Connection: close\r\n\r\n";
    if (!send_all_str(fd, hdr)) return false;
    if (!body.empty() && !send_all_str(fd, body)) return false;
    return true;
}

bool send_json_error(
    int fd,
    int status_code,
    std::string_view err_type,
    std::string_view message,
    bool keep_alive,
    bool anthropic_style = false,
    std::string_view code = {})
{
    JsonValue root = JsonValue::make_object();
    if (anthropic_style) {
        root.set("type", "error");
        JsonValue e = JsonValue::make_object();
        e.set("type", std::string(err_type));
        e.set("message", std::string(message));
        root.set("error", std::move(e));
    } else {
        JsonValue e = JsonValue::make_object();
        e.set("message", std::string(message));
        e.set("type", std::string(err_type));
        e.set("code", code.empty() ? JsonValue(status_code) : JsonValue(code));
        root.set("error", std::move(e));
    }
    return send_http_response(
        fd, status_code, "application/json; charset=utf-8", root.dump_compact(), keep_alive);
}

bool send_request_cancelled(int fd, bool keep_alive, bool anthropic = false) {
    return send_json_error(fd, 503, "request_cancelled", "Request cancelled.",
                           keep_alive, anthropic, "request_cancelled");
}

bool send_submit_error(int fd, s16_status_t st, const s16_api_table_t& api,
                       bool keep_alive, bool anthropic = false) {
    if (st == S16_ERR_KV_FULL)
        return send_json_error(fd, 503, "kv_pool_full",
            "KV pool capacity is insufficient for the prompt and requested maximum output.",
            keep_alive, anthropic, "kv_pool_full");
    if (st == S16_ERR_SLOT_FULL)
        return send_json_error(fd, 503, anthropic ? "overloaded_error" : "slots_full",
            "All request slots are occupied. Retry when a slot is free.",
            keep_alive, anthropic, "slots_full");
    if (st == S16_ERR_NOT_FOUND) return send_request_cancelled(fd, keep_alive, anthropic);
    return send_json_error(fd, st == S16_ERR_INVALID_ARG ? 400 : 503,
        anthropic ? "overloaded_error" : "engine_error",
        std::string("Engine rejected request: ") + (api.status_str ? api.status_str(st) : "error"),
        keep_alive, anthropic);
}

class ChunkedSseWriter {
public:
    ChunkedSseWriter(int fd, uint64_t id, PaceHub& hub, std::condition_variable& cv,
                     uint32_t ping_seconds) noexcept
        : fd_(fd), id_(id), hub_(hub), cv_(cv), interval_(ping_seconds) {}

    bool cancel() {
        hub_.cancel_stream(id_);
        cv_.notify_one();
        return false;
    }

    bool begin_headers() {
        static constexpr std::string_view kHdr =
            "HTTP/1.1 200 OK\r\n"
            "Content-Type: text/event-stream; charset=utf-8\r\n"
            "Cache-Control: no-cache\r\n"
            "Transfer-Encoding: chunked\r\n"
            "Connection: close\r\n"
            "X-Accel-Buffering: no\r\n"
            "\r\n";
        started_ = write_frame(kHdr);
        return started_;
    }

    bool write_comment(std::string_view comment) {
        std::string payload = ": ";
        payload.append(comment);
        payload.append("\n\n");
        return write_raw_chunk(payload);
    }

    bool ping_if_due(bool anthropic = false) {
        if (!started_ || finished_ || !interval_.count() ||
            std::chrono::steady_clock::now() - last_write_tp_ < interval_) return true;
        return anthropic ? write_typed_event("ping", R"({"type":"ping"})") : write_comment("ping");
    }

    bool write_data_only(std::string_view data_line) {
        std::string payload = "data: ";
        payload.append(data_line);
        payload.append("\n\n");
        return write_raw_chunk(payload);
    }

    bool write_typed_event(std::string_view event_name, std::string_view data_line) {
        std::string payload = "event: ";
        payload.append(event_name);
        payload.append("\ndata: ");
        payload.append(data_line);
        payload.append("\n\n");
        return write_raw_chunk(payload);
    }

    bool finish() {
        if (!started_ || finished_) return true;
        finished_ = true;
        return write_frame("0\r\n\r\n");
    }

private:
    bool write_frame(std::string_view bytes) {
        if (!send_all_str(fd_, bytes)) return cancel();
        last_write_tp_ = std::chrono::steady_clock::now();
        return true;
    }

    bool write_raw_chunk(std::string_view payload) {
        if (payload.empty()) return true;
        char hex_buf[32];
        const int n = std::snprintf(hex_buf, sizeof(hex_buf), "%zx\r\n", payload.size());
        if (n <= 0) return cancel();
        std::string frame;
        frame.reserve(static_cast<size_t>(n) + payload.size() + 2u);
        frame.append(hex_buf, static_cast<size_t>(n));
        frame.append(payload);
        frame.append("\r\n");
        return write_frame(frame);
    }

    int  fd_;
    uint64_t id_;
    PaceHub& hub_;
    std::condition_variable& cv_;
    std::chrono::seconds interval_;
    std::chrono::steady_clock::time_point last_write_tp_{};
    bool started_  = false;
    bool finished_ = false;
};

// The driver retires completed requests before publishing the last token.
// If a handler exits early (including an exception), request a reset.
struct StreamCleanup {
    PaceHub& hub;
    std::condition_variable& cv;
    uint64_t id;
    ~StreamCleanup() noexcept {
        try {
            if (hub.cancel_stream(id)) cv.notify_one();
        } catch (...) {
            // Enqueuing the reset may allocate while unwinding a handler.
        }
    }
};

bool is_generation_request(const HttpRequest& req) {
    return req.method == "POST" && (req.path == "/v1/chat/completions" ||
           req.path == "/v1/responses" || req.path == "/v1/messages");
}

// Hold the reservation from the end of headers through the response, including
// uploads, admission and SSE. Release it on every exit, even on a partial read.
struct PendingPost {
    std::atomic<uint64_t>& count;
    std::atomic<uint32_t>& workers;
    uint32_t max_generation_workers;
    bool active = false;
    bool generation = false;

    bool begin(const HttpRequest& req) {
        if (req.method != "POST") return true;
        if (is_generation_request(req)) {
            auto n = workers.load();
            do {
                if (n >= max_generation_workers) return false;
            } while (!workers.compare_exchange_weak(n, n + 1u));
            generation = true;
        }
        ++count;
        active = true;
        return true;
    }
    ~PendingPost() {
        if (generation) --workers;
        if (active) --count;
    }
};

/* Reads one complete HTTP/1.1 request (supports Content-Length and Transfer-Encoding: chunked) */
template <typename OnData>
bool read_http_request(int fd, std::string& rx_buf, HttpRequest& out_req, int header_idle_ms,
                       uint32_t read_timeout_ms, PendingPost& post, OnData on_data) {
    using namespace std::chrono;
    const auto deadline = steady_clock::now() + milliseconds(read_timeout_ms);
    bool received_data = !rx_buf.empty();
    if (received_data) on_data(); // Pipelined request already buffered.
    out_req = HttpRequest{};

    auto timeout = [&] {
        // An idle keep-alive socket has no request to answer.
        if (received_data) (void)send_http_response(fd, 408, "text/plain", "Request timeout", false);
        return false;
    };
    auto recv_more = [&](int wait_ms) -> bool {
        const auto until = std::min(deadline, steady_clock::now() + milliseconds(wait_ms));
        for (;;) {
            const auto left = ceil<milliseconds>(until - steady_clock::now()).count();
            if (left <= 0) return timeout();
            pollfd pfd{fd, POLLIN, 0};
            const int pr = ::poll(&pfd, 1u, static_cast<int>(left));
            if (pr < 0 && errno == EINTR) continue;
            if (pr == 0 || steady_clock::now() >= deadline) return timeout();
            if (pr < 0) return false;
            char tmp[8192];
            const ssize_t n = ::recv(fd, tmp, sizeof(tmp), 0);
            if (n < 0 && (errno == EINTR || errno == EAGAIN || errno == EWOULDBLOCK)) continue;
            if (n <= 0) return false;
            received_data = true;
            on_data();
            rx_buf.append(tmp, static_cast<size_t>(n));
            return true;
        }
    };

    size_t hdr_end = rx_buf.find("\r\n\r\n");
    while (hdr_end == std::string::npos) {
        if (rx_buf.size() > kMaxHttpHeaderBytes) return false;
        if (!recv_more(header_idle_ms)) return false;
        hdr_end = rx_buf.find("\r\n\r\n");
    }
    if (hdr_end > kMaxHttpHeaderBytes) return false;

    const std::string_view header_block(rx_buf.data(), hdr_end);
    const size_t line1_end = header_block.find("\r\n");
    const std::string_view req_line =
        (line1_end == std::string_view::npos) ? header_block : header_block.substr(0u, line1_end);

    const size_t sp1 = req_line.find(' ');
    if (sp1 == std::string_view::npos) return false;
    const size_t sp2 = req_line.find(' ', sp1 + 1u);
    if (sp2 == std::string_view::npos) return false;

    out_req.method       = std::string(req_line.substr(0u, sp1));
    out_req.raw_target   = std::string(req_line.substr(sp1 + 1u, sp2 - sp1 - 1u));
    out_req.http_version = std::string(trim_sv(req_line.substr(sp2 + 1u)));

    const size_t qpos = out_req.raw_target.find('?');
    if (qpos == std::string::npos) {
        out_req.path = out_req.raw_target;
    } else {
        out_req.path  = out_req.raw_target.substr(0u, qpos);
        out_req.query = out_req.raw_target.substr(qpos + 1u);
    }

    if (line1_end != std::string_view::npos) {
        size_t cur = line1_end + 2u;
        while (cur < header_block.size()) {
            size_t next = header_block.find("\r\n", cur);
            if (next == std::string_view::npos) next = header_block.size();
            const std::string_view hline = header_block.substr(cur, next - cur);
            cur = next + 2u;
            const size_t colon = hline.find(':');
            if (colon == std::string_view::npos) continue;
            std::string hname = to_lower(trim_sv(hline.substr(0u, colon)));
            std::string hval(trim_sv(hline.substr(colon + 1u)));
            out_req.headers.emplace_back(std::move(hname), std::move(hval));
        }
    }

    rx_buf.erase(0u, hdr_end + 4u);

    if (!post.begin(out_req)) {
        // Never invite an upload or reuse the socket with an unread body.
        const bool anthropic = out_req.path == "/v1/messages";
        (void)send_json_error(fd, 503, anthropic ? "overloaded_error" : "slots_full",
            "HTTP generation workers are busy. Retry later.", false, anthropic, "slots_full");
        return false;
    }
    if (to_lower(out_req.header("expect")) == "100-continue") {
        if (!send_all_str(fd, "HTTP/1.1 100 Continue\r\n\r\n")) return false;
    }

    const std::string te = to_lower(out_req.header("transfer-encoding"));
    if (te.find("chunked") != std::string::npos) {
        while (true) {
            size_t crlf = rx_buf.find("\r\n");
            while (crlf == std::string::npos) {
                if (rx_buf.size() > kMaxHttpHeaderBytes) return false;
                if (!recv_more(15000)) return false;
                crlf = rx_buf.find("\r\n");
            }
            if (crlf > kMaxHttpHeaderBytes) return false;
            std::string size_line = rx_buf.substr(0u, crlf);
            const size_t semi = size_line.find(';');
            if (semi != std::string::npos) size_line.resize(semi);
            char* endp = nullptr;
            const unsigned long chunk_sz = std::strtoul(size_line.c_str(), &endp, 16);
            if (endp == size_line.c_str() || endp != size_line.c_str() + size_line.size() ||
                size_line.front() == '-' || size_line.front() == '+') {
                (void)send_http_response(fd, 400, "text/plain", "Invalid chunk size", false);
                return false;
            }
            if (chunk_sz > kMaxHttpBodyBytes - out_req.body.size()) {
                (void)send_http_response(fd, 413, "text/plain", "Request body too large", false);
                return false;
            }
            rx_buf.erase(0u, crlf + 2u);

            while (rx_buf.size() < chunk_sz + 2u) {
                if (!recv_more(15000)) return false;
            }
            if (rx_buf[chunk_sz] != '\r' || rx_buf[chunk_sz + 1u] != '\n') return false;
            if (chunk_sz == 0ul) {
                rx_buf.erase(0u, 2u);
                break;
            }
            out_req.body.append(rx_buf.data(), chunk_sz);
            rx_buf.erase(0u, chunk_sz + 2u);
        }
        return steady_clock::now() < deadline || timeout();
    }

    const std::string cl_str = out_req.header("content-length");
    if (!cl_str.empty()) {
        char* endp = nullptr;
        const unsigned long cl = std::strtoul(cl_str.c_str(), &endp, 10);
        if (endp != cl_str.c_str() + cl_str.size() || cl > kMaxHttpBodyBytes) {
            return false;
        }
        while (rx_buf.size() < cl) {
            if (!recv_more(15000)) return false;
        }
        out_req.body.assign(rx_buf.data(), cl);
        rx_buf.erase(0u, cl);
    }
    return steady_clock::now() < deadline || timeout();
}

/* Extracts thinking & effort settings from OpenAI / SGLang / vLLM request body fields */
void extract_openai_thinking_controls(
    const JsonValue& body,
    bool& out_thinking,
    std::string& out_effort)
{
    out_thinking = true;
    out_effort.clear();

    if (const JsonValue* ctk = body.find("chat_template_kwargs"); ctk && ctk->is_object()) {
        if (const JsonValue* th = ctk->find("thinking"); th && th->is_bool()) {
            out_thinking = th->as_bool();
        }
        if (const JsonValue* te = ctk->find("thinking_effort"); te && te->is_string()) {
            out_effort = te->as_string();
        }
    }
    if (const JsonValue* th = body.find("thinking"); th != nullptr) {
        if (th->is_bool()) {
            out_thinking = th->as_bool();
        } else if (th->is_object()) {
            const std::string tp = th->get_or_null("type").as_string();
            if (tp == "disabled") out_thinking = false;
            else if (tp == "enabled") out_thinking = true;
        }
    }
    if (const JsonValue* re = body.find("reasoning_effort"); re && re->is_string()) {
        out_effort = re->as_string();
    }
    if (const JsonValue* te = body.find("thinking_effort"); te && te->is_string()) {
        out_effort = te->as_string();
    }
    if (const JsonValue* r_obj = body.find("reasoning"); r_obj && r_obj->is_object()) {
        if (const JsonValue* ef = r_obj->find("effort"); ef && ef->is_string()) {
            out_effort = ef->as_string();
        }
    }
}

/* All three wire formats share one declaration and one generation policy. */
bool parse_tool_options(const JsonValue& body, const std::vector<ChatMessage>& history,
                        XtmlEncodeOptions& opts, std::string* err) {
    auto fail = [&](const char* what) {
        if (err) *err = what;
        return false;
    };
    const auto& tools = body.get_or_null("tools");
    if (!tools.is_null() && !tools.is_array()) return fail("Expected a tools array");
    opts.tools = JsonValue::make_array();
    std::unordered_set<std::string> declared, deferred;
    for (const auto& item : tools.as_array()) {
        const auto& kind = item.get_or_null("type");
        // Hosted services are unavailable locally. Only the client's functions
        // confer capabilities, never a discovery result in message history.
        if (kind.as_string().starts_with("web_search") ||
            kind.as_string().starts_with("web_fetch") ||
            kind.as_string().starts_with("tool_search_tool_")) continue;
        if (!item.is_object() || (!kind.is_null() && kind.as_string() != "function" &&
                                  kind.as_string() != "custom")) {
            return fail("Expected a function tool declaration");
        }
        JsonValue fn = item.contains("function") ? item.get_or_null("function") : item;
        const auto name = fn.get_or_null("name").as_string();
        if (trim_sv(name).empty() || !declared.insert(name).second) {
            return fail("Each tool must have a distinct, nonempty name");
        }
        if (fn.get_or_null("defer_loading").as_bool() || item.get_or_null("defer_loading").as_bool()) {
            deferred.insert(name);
        }
        fn.erase("defer_loading");
        fn.erase("type");
        fn.erase("cache_control");
        if (fn.contains("input_schema")) {
            fn.set("parameters", fn.get_or_null("input_schema"));
            fn.erase("input_schema");
        }
        if (fn.get_or_null("parameters").is_null()) {
            fn.set("parameters", JsonValue::make_object({{"type", "object"}}));
        }
        if (!fn.get_or_null("parameters").is_object()) return fail("Expected a tool schema object");
        opts.tools.push_back(JsonValue::make_object({
            {"type", "function"}, {"function", std::move(fn)}}));
    }

    const auto& choice = body.get_or_null("tool_choice");
    const auto& parallel = body.get_or_null("parallel_tool_calls");
    const auto& disable = choice.get_or_null("disable_parallel_tool_use");
    if ((!parallel.is_null() && !parallel.is_bool()) || (!disable.is_null() && !disable.is_bool())) {
        return fail("Parallel tool controls must be boolean");
    }
    opts.parallel_tool_calls = parallel.as_bool(true) && !disable.as_bool();
    const auto mode = choice.is_null() ? "auto" : choice.is_string() ?
                      choice.as_string() : choice.get_or_null("type").as_string();
    if (mode == "auto" || mode == "none") {
        opts.tool_choice_mode = mode;
    } else if (mode == "any" || mode == "required") {
        if (declared.empty()) return fail("Required tool choice needs at least one tool");
        opts.tool_choice_mode = "required";
    } else if (mode == "function" || mode == "tool") {
        const auto& fn = choice.contains("function") ? choice.get_or_null("function") : choice;
        opts.named_tool_choice = fn.get_or_null("name").as_string();
        if (!declared.count(opts.named_tool_choice)) return fail("Named tool is not declared");
        opts.tool_choice_mode = "named";
    } else {
        return fail("Invalid tool_choice");
    }

    // Discovery narrows an existing client allowlist. Plain clients without a
    // callable ToolSearch must still see every declared function.
    if (declared.contains("ToolSearch") && !deferred.contains("ToolSearch") && !deferred.empty()) {
        deferred.erase(opts.named_tool_choice);
        for (const auto& message : history) {
            if (message.role == "assistant") {
                for (const auto& call : message.tool_calls) deferred.erase(call.name);
            } else if (message.role == "tool") {
                for (const auto& name : message.tool_references) deferred.erase(name);
            }
        }
        std::erase_if(opts.tools.mutable_array(), [&](const JsonValue& item) {
            return deferred.contains(item.get_or_null("function").get_or_null("name").as_string());
        });
    }
    return true;
}

bool ordinary_system(const ChatMessage& message) {
    return message.role == "system" && !message.dynamic_tools.size() && message.name.empty();
}

void apply_system_message_policy(std::vector<ChatMessage>& messages, bool chronological) {
    const auto fold_end = chronological
        ? std::find_if_not(messages.begin(), messages.end(), ordinary_system)
        : messages.end();
    std::string instructions;
    messages.erase(std::remove_if(messages.begin(), fold_end, [&](const ChatMessage& message) {
        if (!ordinary_system(message)) return false;
        if (!instructions.empty()) instructions += '\n';
        instructions += message.flattened_text();
        return true;
    }), fold_end);
    if (!instructions.empty()) {
        ChatMessage system;
        system.role = "system";
        system.content = std::move(instructions);
        messages.insert(messages.begin(), std::move(system));
    }
    if (!chronological) return;

    // XTML sorts only contiguous tool results by call ID. Defer intervening
    // updates in order, stopping at named systems and dynamic declarations.
    auto it = messages.begin();
    while (it != messages.end()) {
        const auto& turn = *it++;
        if (turn.role != "assistant" || turn.tool_calls.empty()) continue;
        const auto first = it;
        while (it != messages.end() && (it->role == "tool" || ordinary_system(*it))) ++it;
        std::stable_partition(first, it, [](const ChatMessage& m) { return m.role == "tool"; });
    }
}

bool requires_call(const XtmlEncodeOptions& opts) {
    return opts.tool_choice_mode == "required" || opts.tool_choice_mode == "named";
}

bool invalid_tool_turn(const XtmlEncodeOptions& opts, const XtmlStreamParser& parser, bool length) {
    return parser.tool_violation() ||
           (!length && requires_call(opts) && parser.completed_tool_calls().empty());
}

bool request_grammar(const XtmlEncodeOptions& opts, std::string& grammar, std::string& err) {
    if (opts.response_format_type == "json_schema" || opts.response_format_type == "json_object") {
        if (requires_call(opts)) {
            err = "Cannot force a tool and a structured response in the same turn";
            return false;
        }
        JsonSchemaGrammar compiled;
        JsonValue schema = opts.response_format_type == "json_object"
                         ? JsonValue::make_object({{"type", "object"}}) : opts.response_json_schema;
        if (!JsonSchemaGrammar::compile(schema, compiled, &err)) return false;
        grammar = compiled.canonical_schema_json();
    } else if (opts.tools.size() || opts.tool_choice_mode != "auto") {
        grammar = JsonValue::make_object({
            {"s16_tool_choice", opts.tool_choice_mode},
            {"name", opts.named_tool_choice},
            {"tools", opts.tools},
            {"parallel_tool_calls", opts.parallel_tool_calls},
            {"response_schema", nullptr}
        }).dump_compact();
    }
    return true;
}

// Count-only endpoints normalize messages too, before any submit flags exist.
bool request_disables_prefix_cache(const JsonValue& body) {
    const auto& control = body.get_or_null("cache_control");
    return body.get_or_null("no_prefix_cache").as_bool() || control.as_string() == "no-cache" ||
           control.get_or_null("type").as_string() == "no-cache";
}

bool edits_files(std::string_view name) {
    return name == "Edit" || name == "Write" || name == "MultiEdit" || name == "NotebookEdit" ||
           name == "apply_patch" || name == "str_replace_editor" || name == "str_replace_based_edit_tool";
}

// Match only the immediately following result run. Parallel results can arrive
// out of order, and a missing or unrelated result cannot complete a call.
std::vector<const ChatMessage*> matched_results(const std::vector<ChatMessage>& messages, size_t turn) {
    const auto& calls = messages[turn].tool_calls;
    const size_t first = turn + 1u;
    size_t end = first;
    while (end < messages.size() && messages[end].role == "tool") ++end;
    if (calls.empty() || end - first != calls.size()) return {};
    if (calls.size() == 1u) {
        const auto& result = messages[first];
        if (!result.tool_call_id.empty() && result.tool_call_id != calls.front().id) return {};
        return {&result};
    }

    std::vector<const ChatMessage*> results;
    results.reserve(calls.size());
    // Use positional order for ID-less runs. Otherwise require a one-to-one match.
    if (messages[first].tool_call_id.empty()) {
        for (size_t i = first; i < end; ++i) {
            if (!messages[i].tool_call_id.empty()) return {};
            results.push_back(&messages[i]);
        }
        return results;
    }
    std::unordered_map<std::string_view, const ChatMessage*> by_id;
    for (size_t i = first; i < end; ++i) {
        const auto& id = messages[i].tool_call_id;
        if (id.empty() || !by_id.emplace(id, &messages[i]).second) return {};
    }
    for (const auto& call : calls) {
        auto match = by_id.extract(call.id);
        if (match.empty()) return {};
        results.push_back(match.mapped());
    }
    return results;
}

Sha256::Digest tool_io_signature(std::string_view call_sig, const std::vector<const ChatMessage*>& results) {
    Sha256 hash;
    hash.update(call_sig);
    auto field = [&](std::string_view text) {
        hash.update_u64_le(text.size());
        hash.update(text);
    };
    for (const auto* result : results) {
        hash.update_u8(result->is_error);
        if (result->parts.empty()) field(result->content);
        else field(result->flattened_text());
    }
    return hash.finalize();
}

size_t tool_result_cache_bytes_from_env() {
    for (const char* name : {"CIS_PRESERVE_CLEARED_TOOL_RESULTS", "S16_PRESERVE_CLEARED_TOOL_RESULTS"}) {
        if (const char* value = std::getenv(name)) {
            const auto flag = to_lower(value);
            if (flag == "0" || flag == "false" || flag == "no" || flag == "off") return 0u;
        }
    }
    const char* raw = std::getenv("S16_TOOL_RESULT_LRU_MB");
    if (!raw || !*raw) return ToolResultLruCache::kMaxBytes;
    const char* end = raw + std::strlen(raw);
    size_t mib = 0u;
    const auto [ptr, ec] = std::from_chars(raw, end, mib);
    if (ec != std::errc{} || ptr != end) return ToolResultLruCache::kMaxBytes;
    return std::min(mib, ToolResultLruCache::kMaxBytes >> 20) << 20;
}

std::string tool_result_scope(const JsonValue& body, const std::vector<ChatMessage>& messages) {
    // Keep explicit salts distinct even when they look like generated scopes.
    const auto& salt = body.get_or_null("cache_salt").as_string();
    if (!salt.empty()) return "salt:" + salt;
    const auto& uid = body.get_or_null("metadata").get_or_null("user_id").as_string();
    if (!uid.empty()) return "uid:" + uid;

    // FNV-1a over the stable opening of the conversation. Frame text fields
    // by role and length so different splits cannot alias by concatenation.
    uint64_t hash = 14695981039346656037ULL;
    auto mix = [&](uint8_t byte) { hash = (hash ^ byte) * 1099511628211ULL; };
    auto field = [&](std::string_view text) {
        const uint64_t len = text.size();
        for (unsigned shift = 0; shift < 64; shift += 8) mix(static_cast<uint8_t>(len >> shift));
        for (unsigned char c : text) mix(c);
    };
    bool leading = true;
    for (const auto& message : messages) {
        if (message.role != "system") leading = false;
        if (!leading && message.role != "user") continue;
        mix(leading ? 'S' : 'U');
        if (message.parts.empty()) field(message.content);
        for (const auto& part : message.parts) field(part.text_or_uri);
        if (!leading) break;
    }
    char scope[sizeof("auto:") + 16u];
    std::snprintf(scope, sizeof(scope), "auto:%016llx", static_cast<unsigned long long>(hash));
    return scope;
}

bool populate_common_submit_opts(
    uint64_t req_id,
    const JsonValue& body,
    const TiktokenTokenizer& tokenizer,
    const XtmlEncodedPrompt& encoded,
    uint32_t default_max_tokens,
    s16_submit_opts_t& out_opts,
    std::string* out_err)
{
    std::memset(&out_opts, 0, sizeof(out_opts));
    out_opts.request_id = req_id;

    if (const JsonValue* cs = body.find("cache_salt"); cs && cs->is_string() &&
        !cs->as_string().empty()) {
        out_opts.cache_salt_hash = Sha256::hash_u64(cs->as_string());
    }
    if (const JsonValue* sd = body.find("seed"); sd && !sd->is_null()) {
        if (!sd->is_number()) {
            if (out_err) *out_err = "Invalid 'seed': expected integer";
            return false;
        }
        out_opts.seed = sd->as_uint64(0ULL);
        out_opts.req_flags |= S16_REQ_FLAG_SEED_SET;
    }

    uint32_t max_toks = default_max_tokens;
    for (const char* k : {"max_completion_tokens", "max_output_tokens", "max_tokens"}) {
        if (const JsonValue* mv = body.find(k); mv && !mv->is_null()) {
            if (!mv->is_number()) {
                if (out_err) *out_err = std::string("Invalid '") + k + "': expected positive integer";
                return false;
            }
            const double v = mv->as_double();
            if (!(v >= 1 && v <= UINT32_MAX) || std::floor(v) != v) {
                if (out_err) *out_err = std::string("Invalid '") + k + "': expected integer in [1, 4294967295]";
                return false;
            }
            max_toks = static_cast<uint32_t>(v);
            break;
        }
    }
    out_opts.max_new_tokens = max_toks;

    if (const auto* cap = body.find("max_spec_tree_nodes"); cap && !cap->is_null()) {
        const double n = cap->as_double(-1.0);
        if (!cap->is_number() || !(n >= 1 && n <= S16_DSPARK_MAX_TREE_NODES) || std::floor(n) != n) {
            if (out_err) *out_err = "Invalid 'max_spec_tree_nodes': expected an integer in [1, 32]";
            return false;
        }
        out_opts.max_spec_tree_nodes = static_cast<uint32_t>(n);
    }

    /* Kimi K3.1 Pro generation_config.json & ops/kimi/deploy.sh defaults:
     *   omitted temperature -> 1.0f, omitted top_p -> 0.95f (explicit temperature: 0 -> greedy). */
    float temperature = 1.0f;
    if (const JsonValue* tv = body.find("temperature"); tv && !tv->is_null()) {
        if (!tv->is_number()) {
            if (out_err) *out_err = "Invalid 'temperature': expected number >= 0";
            return false;
        }
        const double td = tv->as_double();
        if (!std::isfinite(td) || td < 0.0) {
            if (out_err) *out_err = "Invalid 'temperature': must be finite and >= 0";
            return false;
        }
        temperature = static_cast<float>(td);
    }

    float top_p = 0.95f;
    if (const JsonValue* pv = body.find("top_p"); pv && !pv->is_null()) {
        if (!pv->is_number()) {
            if (out_err) *out_err = "Invalid 'top_p': expected number in (0, 1]";
            return false;
        }
        const double pd = pv->as_double();
        if (!std::isfinite(pd) || pd <= 0.0 || pd > 1.0) {
            if (out_err) *out_err = "Invalid 'top_p': must be in (0, 1]";
            return false;
        }
        top_p = static_cast<float>(pd);
    }

    int32_t top_k = -1;
    if (const JsonValue* kv = body.find("top_k"); kv && !kv->is_null()) {
        if (!kv->is_number()) {
            if (out_err) *out_err = "Invalid 'top_k': expected integer >= -1";
            return false;
        }
        const double kd = kv->as_double();
        if (!std::isfinite(kd) || kd < -1.0 || kd > static_cast<double>(INT32_MAX) ||
            std::floor(kd) != kd) {
            if (out_err) *out_err = "Invalid 'top_k': must be an integer >= -1";
            return false;
        }
        const int32_t ki = static_cast<int32_t>(kd);
        top_k = (ki == 0) ? -1 : ki;
    }

    float presence_penalty = 0.0f;
    if (const JsonValue* ppv = body.find("presence_penalty"); ppv && !ppv->is_null()) {
        if (!ppv->is_number()) {
            if (out_err) *out_err = "Invalid 'presence_penalty': expected number in [-2.0, 2.0]";
            return false;
        }
        const double ppd = ppv->as_double();
        if (!std::isfinite(ppd) || std::fabs(ppd) > 2.0) {
            if (out_err) *out_err = "Invalid 'presence_penalty': must be in [-2.0, 2.0]";
            return false;
        }
        presence_penalty = static_cast<float>(ppd);
    }

    float frequency_penalty = 0.0f;
    if (const JsonValue* fpv = body.find("frequency_penalty"); fpv && !fpv->is_null()) {
        if (!fpv->is_number()) {
            if (out_err) *out_err = "Invalid 'frequency_penalty': expected number in [-2.0, 2.0]";
            return false;
        }
        const double fpd = fpv->as_double();
        if (!std::isfinite(fpd) || std::fabs(fpd) > 2.0) {
            if (out_err) *out_err = "Invalid 'frequency_penalty': must be in [-2.0, 2.0]";
            return false;
        }
        frequency_penalty = static_cast<float>(fpd);
    }

    uint8_t verify_mode = 0u; /* 0 = kGreedy, 1 = kSharedGumbel, 2 = kBlockVerify, 3 = kOtFork */
    if (const JsonValue* vmv = body.find("verify_mode"); vmv && !vmv->is_null()) {
        if (vmv->is_string()) {
            const std::string& s = vmv->as_string();
            if (s == "greedy")             verify_mode = 0u;
            else if (s == "shared_gumbel") verify_mode = 1u;
            else if (s == "block_verify")  verify_mode = 2u;
            else if (s == "ot_fork")       verify_mode = 3u;
            else {
                if (out_err) *out_err = "Invalid 'verify_mode': unknown mode '" + s + "'";
                return false;
            }
        } else if (vmv->is_number()) {
            const int64_t vm = vmv->as_int64(-1);
            if (vm < 0 || vm > 3) {
                if (out_err) *out_err = "Invalid 'verify_mode': must be in 0..3";
                return false;
            }
            verify_mode = static_cast<uint8_t>(vm);
        } else {
            if (out_err) *out_err = "Invalid 'verify_mode'";
            return false;
        }
    }

    /* Automatic lossless verify_mode promotion:
     *   temperature == 0 or top_k == 1 -> kGreedy (0);
     *   temperature > 0 and top_k != 1 -> upgrade kGreedy (0) to kSharedGumbel (1)! */
    if (temperature <= 0.0f || top_k == 1) {
        verify_mode = 0u;
    } else if (verify_mode == 0u) {
        verify_mode = 1u;
    }

    out_opts.temperature       = temperature;
    out_opts.top_p             = top_p;
    out_opts.top_k             = top_k;
    out_opts.presence_penalty  = presence_penalty;
    out_opts.frequency_penalty = frequency_penalty;
    out_opts.verify_mode       = verify_mode;

    uint32_t rflags = out_opts.req_flags | S16_REQ_FLAG_SPEC_TREE;
    if (body.get_or_null("ignore_eos").as_bool(false)) {
        rflags |= S16_REQ_FLAG_IGNORE_EOS;
    }
    if (encoded.effective_thinking) {
        rflags |= S16_REQ_FLAG_THINKING_ON;
    }
    if (body.get_or_null("logprobs").as_bool(false)) {
        rflags |= S16_REQ_FLAG_RETURN_LOGPROBS;
        const int64_t tlp = body.get_or_null("top_logprobs").as_int64(1);
        out_opts.top_logprobs = static_cast<uint8_t>(std::clamp<int64_t>(tlp, 0, 20));
    }
    if (request_disables_prefix_cache(body)) {
        rflags |= S16_REQ_FLAG_NO_PREFIX_CACHE;
    }
    out_opts.req_flags       = rflags;
    out_opts.thinking_effort =
        thinking_effort_to_abi_code(encoded.normalized_effort, encoded.effective_thinking);

    /* Extract up to 4 single-token stop sequences (`stop` or `stop_sequences`) */
    auto add_stop_str = [&](std::string_view s) {
        if (s.empty() || out_opts.num_stop_tokens >= 4u) return;
        const auto ids = tokenizer.encode_ordinary(s, 1u);
        if (ids.size() == 1u) {
            out_opts.stop_token_ids[out_opts.num_stop_tokens++] = ids[0];
        }
    };
    for (const char* sk : {"stop", "stop_sequences"}) {
        if (const JsonValue* sv = body.find(sk); sv != nullptr) {
            if (sv->is_string()) {
                add_stop_str(sv->as_string());
            } else if (sv->is_array()) {
                for (const auto& item : sv->as_array()) {
                    if (item.is_string()) add_stop_str(item.as_string());
                }
            }
        }
    }
    return true;
}

} // namespace

/* ============================================================================
 * 1. EngineLibraryLoader, Bind Validation & Worker Loop
 * ============================================================================ */

EngineLibraryLoader::~EngineLibraryLoader() {
    /* Note: RTLD_NODELETE keeps CUDA/C++ runtime statics resident cleanly */
    if (handle_) {
        (void)::dlclose(handle_);
        handle_ = nullptr;
    }
}

bool EngineLibraryLoader::load(const std::string& lib_path, std::string* out_err) {
    if (handle_) {
        (void)::dlclose(handle_);
        handle_ = nullptr;
    }
    (void)::dlerror();
    void* h = ::dlopen(lib_path.c_str(), RTLD_NOW | RTLD_NODELETE);
    if (!h) {
        const char* dl_msg = ::dlerror();
        if (out_err) {
            *out_err = "dlopen(" + lib_path + ") failed: " + (dl_msg ? dl_msg : "unknown error");
        }
        return false;
    }

    s16_api_table_t tbl{};
    const s16_status_t st = s16_bind_api_table(h, &dlsym_lookup_cb, &tbl);
    if (st != S16_OK) {
        (void)::dlclose(h);
        if (out_err) {
            *out_err = "s16_bind_api_table(" + lib_path + ") failed with code " +
                       std::to_string(static_cast<int>(st));
        }
        return false;
    }

    handle_ = h;
    api_    = tbl;
    path_   = lib_path;
    return true;
}

bool EngineLibraryLoader::auto_load(std::string* out_loaded_path, std::string* out_err) {
#if defined(__APPLE__)
    static constexpr const char* kCandidates[] = {
        "build/libs16_fast.dylib",
        "./libs16_fast.dylib",
        "build/libs16_cpu.dylib",
        "./libs16_cpu.dylib"
    };
#else
    static constexpr const char* kCandidates[] = {
        "build/libs16_fast.so",
        "./libs16_fast.so",
        "build/libs16_cpu.so",
        "./libs16_cpu.so"
    };
#endif
    std::string last_err;
    for (const char* cand : kCandidates) {
        if (::access(cand, R_OK) == 0 && load(cand, &last_err)) {
            if (out_loaded_path) *out_loaded_path = cand;
            return true;
        }
    }
    if (out_err) {
        *out_err = last_err.empty()
                       ? "No libs16_fast or libs16_cpu shared library found in build/ or ./"
                       : last_err;
    }
    return false;
}

bool is_loopback_bind_host(std::string_view host) noexcept {
    const std::string_view h = trim_sv(host);
    return h == "127.0.0.1" || h == "localhost" || h == "::1" || h == "[::1]";
}

int run_worker_lockstep_loop(
    const s16_api_table_t& api,
    s16_engine_t* engine,
    const std::atomic<bool>* stop_flag)
{
    if (!engine || !api.engine_step) return 1;
    while (!stop_flag || !stop_flag->load(std::memory_order_relaxed)) {
        uint32_t emitted = 0u;
        const s16_status_t st = api.engine_step(engine, nullptr, 0u, &emitted);
        if (st != S16_OK) {
            /* Clean termination when Rank 0 broadcasts CMD_SHUTDOWN (S16_ERR_NOT_FOUND) */
            return (st == S16_ERR_NOT_FOUND) ? 0 : static_cast<int>(st);
        }
    }
    return 0;
}

std::string HttpRequest::header(std::string_view lower_name) const {
    for (const auto& kv : headers) {
        if (kv.first == lower_name) return kv.second;
    }
    return {};
}

/* ============================================================================
 * 2. HttpServer Lifecycle, Engine Driver Thread & POSIX Socket Pool
 * ============================================================================ */

uint32_t HttpServerConfig::ping_seconds_from_env() noexcept {
    const char* raw = std::getenv("S16_SSE_PING_SECONDS");
    if (!raw || !*raw) return 10u;
    char* end = nullptr;
    const long seconds = std::strtol(raw, &end, 10);
    if (*end || end == raw) return 10u;
    return static_cast<uint32_t>(std::clamp(seconds, 0L, 300L));
}

std::string HttpServerConfig::admin_key_from_env() {
    const char* value = std::getenv("S16_ADMIN_KEY");
    return value ? value : "";
}

HttpServer::HttpServer(
    const s16_api_table_t& api,
    s16_engine_t* engine,
    const HttpServerConfig& cfg,
    const TiktokenTokenizer* custom_tokenizer)
    : api_(api),
      engine_(engine),
      cfg_(cfg),
      think_cache_(cfg.think_lru_capacity),
      tool_result_cache_(ToolResultLruCache::kMaxEntries, tool_result_cache_bytes_from_env()),
      response_store_(cfg.response_store_capacity)
{
    const char* policy = std::getenv("S16_SYSTEM_MESSAGE_POLICY");
    if (!policy || !*policy) policy = std::getenv("S16_SYSTEM_MESSAGES");
    if (policy) chronological_system_messages_ = std::string_view(policy) != "fold";
    if (const char* guard = std::getenv("S16_LOOP_GUARD")) loop_guard_enabled_ = std::string_view(guard) != "0";
    std::memset(&engine_info_, 0, sizeof(engine_info_));
    if (engine_ && api_.engine_info) {
        (void)api_.engine_info(engine_, &engine_info_);
    }
    cfg_.sse_ping_seconds = std::min(cfg_.sse_ping_seconds, 300u);
    const uint32_t slots = std::clamp(engine_info_.max_slots, 1u, S16_MAX_SLOTS);
    cfg_.http_threads = std::clamp(cfg_.http_threads, slots + HttpServerConfig::worker_headroom,
                                   S16_MAX_SLOTS + HttpServerConfig::worker_headroom);
    if (engine_info_.vocab_size == 0u) {
        engine_info_.vocab_size = S16_K31_VOCAB_SIZE;
    }
    if (engine_info_.model_id[0] == '\0') {
        std::snprintf(engine_info_.model_id, sizeof(engine_info_.model_id), "kimi_k31_pro");
    }

    if (custom_tokenizer != nullptr) {
        tokenizer_ = *custom_tokenizer;
    } else if (!cfg_.tokenizer_path.empty()) {
        const auto sp = SpecialTokenConfig::from_model_vocab(engine_info_.vocab_size);
        if (!tokenizer_.load_tiktoken_file(cfg_.tokenizer_path, sp, nullptr)) {
            tokenizer_load_failed_ = true;
        }
    } else {
        const auto sp = SpecialTokenConfig::from_model_vocab(engine_info_.vocab_size);
        tokenizer_ = TiktokenTokenizer::build_synthetic(sp);
    }

    refresh_metrics();
}

HttpServer::~HttpServer() {
    stop();
}

bool HttpServer::start(std::string* out_err) {
    if (tokenizer_load_failed_) {
        if (out_err) *out_err = "Could not load the configured tokenizer";
        return false;
    }
    if (running_.load(std::memory_order_acquire)) {
        return true;
    }
    if (!engine_ || !api_.engine_submit || !api_.engine_step) {
        if (out_err) *out_err = "HttpServer requires valid bound s16_api_table_t and s16_engine_t*";
        return false;
    }
    if (!is_loopback_bind_host(cfg_.host) && !cfg_.allow_remote_bind) {
        if (out_err) {
            *out_err = "Refusing non-loopback bind host '" + cfg_.host +
                       "' without --allow-remote-bind (default is 127.0.0.1:8199)";
        }
        return false;
    }

    (void)std::signal(SIGPIPE, SIG_IGN);

    const int fd = ::socket(AF_INET, SOCK_STREAM, 0);
    if (fd < 0) {
        if (out_err) *out_err = std::string("socket() failed: ") + std::strerror(errno);
        return false;
    }

    int reuse = 1;
    (void)::setsockopt(fd, SOL_SOCKET, SO_REUSEADDR, &reuse, sizeof(reuse));

    struct sockaddr_in addr{};
    addr.sin_family = AF_INET;
    addr.sin_port   = htons(cfg_.port);
    const std::string bind_ip = (cfg_.host == "localhost") ? "127.0.0.1" : cfg_.host;
    if (::inet_pton(AF_INET, bind_ip.c_str(), &addr.sin_addr) != 1) {
        ::close(fd);
        if (out_err) *out_err = "Invalid IPv4 bind address: " + cfg_.host;
        return false;
    }

    if (::bind(fd, reinterpret_cast<struct sockaddr*>(&addr), sizeof(addr)) != 0) {
        const std::string msg = std::strerror(errno);
        ::close(fd);
        if (out_err) *out_err = "bind(" + bind_ip + ":" + std::to_string(cfg_.port) + ") failed: " + msg;
        return false;
    }

    if (::listen(fd, 128) != 0) {
        const std::string msg = std::strerror(errno);
        ::close(fd);
        if (out_err) *out_err = "listen() failed: " + msg;
        return false;
    }

    struct sockaddr_in actual{};
    socklen_t alen = sizeof(actual);
    if (::getsockname(fd, reinterpret_cast<struct sockaddr*>(&actual), &alen) == 0) {
        bound_port_ = ntohs(actual.sin_port);
    } else {
        bound_port_ = cfg_.port;
    }

    listen_fd_ = fd;
    stop_flag_.store(false, std::memory_order_release);
    running_.store(true, std::memory_order_release);

    driver_thread_ = std::thread(&HttpServer::driver_thread_main, this);
    const uint32_t nworkers = cfg_.http_threads;
    worker_threads_.reserve(nworkers);
    for (uint32_t i = 0u; i < nworkers; ++i) {
        worker_threads_.emplace_back(&HttpServer::http_worker_main, this);
    }
    accept_thread_ = std::thread(&HttpServer::accept_thread_main, this);
    return true;
}

void HttpServer::stop() noexcept {
    if (!running_.exchange(false, std::memory_order_acq_rel)) {
        return;
    }
    stop_flag_.store(true, std::memory_order_release);

    if (listen_fd_ >= 0) {
        (void)::shutdown(listen_fd_, SHUT_RDWR);
    }

    driver_cv_.notify_all();
    conn_cv_.notify_all();

    if (accept_thread_.joinable()) {
        accept_thread_.join();
    }
    if (listen_fd_ >= 0) {
        ::close(listen_fd_);
        listen_fd_ = -1;
    }

    for (auto& wt : worker_threads_) {
        if (wt.joinable()) wt.join();
    }
    worker_threads_.clear();

    /* Close any queued unaccepted sockets */
    {
        std::lock_guard<std::mutex> lk(conn_mu_);
        while (!conn_queue_.empty()) {
            ::close(conn_queue_.front());
            conn_queue_.pop_front();
        }
    }

    if (driver_thread_.joinable()) {
        driver_thread_.join();
    }
}

void HttpServer::begin_parsing() {
    {
        std::lock_guard lk(driver_mu_);
        ++in_flight_parsing_connections_;
        last_arrival_ = std::chrono::steady_clock::now();
    }
    driver_cv_.notify_one();
}

// The first request inherits the count acquired by accept(). Later
// requests only count from their first byte, never during idle keep-alive.
// A successful enqueue transfers the count to the driver until submit.
struct HttpServer::ParsingConnection {
    HttpServer& server;
    bool active = true;

    explicit ParsingConnection(HttpServer& owner) : server(owner) {}
    ParsingConnection(const ParsingConnection&) = delete;
    void begin() {
        if (active) return;
        server.begin_parsing();
        active = true;
    }
    void finish() {
        if (!active) return;
        {
            std::lock_guard lk(server.driver_mu_);
            --server.in_flight_parsing_connections_;
            active = false;
        }
        server.driver_cv_.notify_one();
    }
    ~ParsingConnection() { finish(); }
};

void HttpServer::driver_thread_main() {
    std::unordered_set<uint64_t> in_flight;
    auto cancel_active = [&](uint64_t id) {
        const auto status = api_.engine_cancel ? api_.engine_cancel(engine_, id) : S16_ERR_INTERNAL;
        if (status == S16_ERR_NOT_FOUND) return S16_OK; // Completed in a concurrent step.
        latch_failure(status);
        return status;
    };
    auto drain_cancellations = [&] {
        // A distributed reset can take long enough for more cancels to arrive.
        while (fatal_status_.load() == S16_OK) {
            const auto ids = pace_hub_.drain_pending_cancellations();
            if (ids.empty()) break;
            for (const auto id : ids) {
                if (!in_flight.contains(id)) continue;
                if (cancel_active(id) != S16_OK) return;
                in_flight.erase(id);
                pace_hub_.close_stream(id);
            }
        }
    };
    // Each slot can accept its entire verify path in the same step.
    const uint32_t slots = std::clamp(engine_info_.max_slots, 1u, S16_MAX_SLOTS);
    std::vector<s16_step_token_t> step_buf(static_cast<size_t>(slots) * S16_DSPARK_MAX_TREE_NODES);

    while (!stop_flag_.load(std::memory_order_acquire)) {
        /* 1. Drain newly submitted requests */
        std::deque<std::unique_ptr<DriverSubmission>> pending;
        {
            std::unique_lock<std::mutex> lk(driver_mu_);
            if (in_flight.empty() && driver_queue_.empty()) {
                driver_cv_.wait_for(lk, std::chrono::milliseconds(4), [&] {
                    return !driver_queue_.empty() || stop_flag_.load(std::memory_order_acquire);
                });
            }
            pending.swap(driver_queue_);
        }
        drain_cancellations();

        // Re-drain a short prefill burst once, including when other slots
        // are decoding. Bound the window by available slots on this step.
        const size_t initial = pending.size();
        const size_t decoding = in_flight.size();
        const size_t limit = std::min<size_t>(slots - std::min<size_t>(slots, decoding), 32u);
        auto short_text = [](const auto& sub) {
            return sub && sub->image_refs.empty() && sub->token_ids.size() <= 512u;
        };
        const bool coalesce = initial && initial < limit &&
                              std::all_of(pending.begin(), pending.end(), short_text);
        for (size_t index = 0; index < pending.size(); ++index) {
            auto& sub = pending[index];
            if (!sub) continue;

            /* Repoint pixels_or_bytes to owned PreparedImage buffers right before submit */
            for (size_t i = 0u; i < sub->image_refs.size() && i < sub->prepared_images.size(); ++i) {
                sub->image_refs[i].pixels_or_bytes =
                    sub->prepared_images[i].resized_rgb_hwc.data();
                sub->image_refs[i].byte_len =
                    sub->prepared_images[i].resized_rgb_hwc.size();
            }

            s16_status_t st = fatal_status_.load();
            if (st == S16_OK) {
                // A reader may time out and leave while we hold this batch.
                // Serialize the final socket check with that reader detaching,
                // and never touch its fd again after this point.
                std::lock_guard lk(driver_mu_);
                if (sub->stream->is_cancelled() || is_client_socket_disconnected(sub->client_fd))
                    st = S16_ERR_NOT_FOUND;
            }
            if (st == S16_OK && !sub->image_refs.empty() &&
                (!api_.engine_submit_multimodal || sub->image_refs.size() != sub->prepared_images.size()))
                st = S16_ERR_INVALID_ARG;
            if (st == S16_OK && !sub->image_refs.empty()) {
                st = api_.engine_submit_multimodal(
                    engine_,
                    sub->token_ids.data(),
                    static_cast<uint32_t>(sub->token_ids.size()),
                    sub->image_refs.data(),
                    static_cast<uint32_t>(sub->image_refs.size()),
                    &sub->opts);
            } else if (st == S16_OK) {
                st = api_.engine_submit(
                    engine_,
                    sub->token_ids.data(),
                    static_cast<uint32_t>(sub->token_ids.size()),
                    &sub->opts);
            }

            const bool admitted = st == S16_OK;
            if (admitted && sub->stream->is_cancelled()) st = S16_ERR_NOT_FOUND;
            {
                std::lock_guard lk(driver_mu_);
                --in_flight_parsing_connections_;
            }

            /* Bind per-request JSON Schema grammar immediately AFTER slot allocation and BEFORE engine_step! */
            if (st == S16_OK &&
                !sub->grammar_schema_utf8.empty() &&
                api_.set_request_grammar != nullptr &&
                (engine_info_.capabilities & S16_CAP_JSON_GRAMMAR) != 0ULL) {
                st = api_.set_request_grammar(
                    engine_,
                    sub->request_id,
                    sub->grammar_schema_utf8.data(),
                    static_cast<uint32_t>(sub->grammar_schema_utf8.size()));
            }

            // Atomically publish admission only if no cancellation overtook
            // submit or grammar binding. Roll back allocated slots on the
            // driver thread, using the same distributed reset as live cancels.
            if (st == S16_OK && !pace_hub_.mark_running(sub->request_id)) st = S16_ERR_NOT_FOUND;
            // A failed local staging operation or rolled-back vision vote
            // can return INTERNAL without poisoning the cluster. Reset faults
            // always latch, as do internal failures after slot allocation.
            if (st == S16_ERR_RDMA_FAULT || (admitted && st == S16_ERR_INTERNAL)) latch_failure(st);
            if (!admitted && st == S16_ERR_INTERNAL) refresh_metrics();
            if (admitted && st != S16_OK && fatal_status_.load() == S16_OK) {
                const auto reset = cancel_active(sub->request_id);
                if (reset != S16_OK) st = reset;
            }
            if (st == S16_OK) {
                in_flight.insert(sub->request_id);
            } else {
                pace_hub_.close_stream(sub->request_id);
            }
            sub->submit_promise.set_value(st);

            if (coalesce && index + 1u == initial && in_flight.size() > decoding) {
                std::unique_lock lk(driver_mu_);
                // SSH may deliver a burst one accept at a time, with no
                // parser left between arrivals. While decoding, retain
                // only the short wait for parsers already in progress.
                using Clock = std::chrono::steady_clock;
                const auto busy_cutoff = Clock::now() + std::chrono::microseconds(1500);
                bool waited = false;
                while (!stop_flag_.load(std::memory_order_acquire) &&
                       driver_queue_.size() < limit - initial &&
                       (driver_queue_.empty() || short_text(driver_queue_.front()))) {
                    // Queued submissions hold their count until engine_submit.
                    const bool parsing = in_flight_parsing_connections_ > driver_queue_.size();
                    if (decoding && !parsing) break;
                    const auto deadline = decoding ? busy_cutoff :
                        detail::idle_prefill_deadline(pending.front()->ready_at, last_arrival_,
                                                     initial + driver_queue_.size(), parsing);
                    if (Clock::now() >= deadline) break;
                    if (!waited) ++prefill_waits_total_;
                    waited = true;
                    driver_cv_.wait_until(lk, deadline);
                }
                // Preserve arrival order even when the next request needs
                // a separate long or multimodal forward pass.
                while (pending.size() < limit && !driver_queue_.empty() && short_text(driver_queue_.front())) {
                    pending.push_back(std::move(driver_queue_.front()));
                    driver_queue_.pop_front();
                }
            }
        }

        if (stop_flag_.load(std::memory_order_acquire)) break;
        if (!in_flight.empty() && api_.set_pace_deadline_us && fatal_status_.load() == S16_OK) {
            const uint64_t dl = pace_hub_.earliest_starvation_deadline_us();
            (void)api_.set_pace_deadline_us(engine_, dl);
        }

        // A cancellation may also arrive during coalescing or pace setup.
        drain_cancellations();
        if (fatal_status_.load() != S16_OK) {
            for (uint64_t rid : in_flight) pace_hub_.close_stream(rid);
            in_flight.clear();
            continue;
        }
        if (!in_flight.empty()) {
            uint32_t num_out = 0u;
            latch_failure(api_.engine_step(
                engine_,
                step_buf.data(),
                static_cast<uint32_t>(step_buf.size()),
                &num_out));
            // Publish the matching sensor sample and check for a poisoned
            // queue before the last token can wake a waiting HTTP client.
            refresh_metrics();
            const auto st = fatal_status_.load();

            if (st == S16_OK && num_out > 0u) {
                pace_hub_.dispatch_step_tokens(step_buf.data(), num_out);
                for (uint32_t i = 0u; i < num_out; ++i) {
                    if ((step_buf[i].token_flags & kTerminalTokFlags) != 0u) {
                        in_flight.erase(step_buf[i].request_id);
                    }
                }
            } else if (st != S16_OK) {
                std::fprintf(stderr, "[driver] step failed, status=%d\n", static_cast<int>(st));
                /* Engine fault: unblock all waiting streams cleanly */
                for (uint64_t rid : in_flight) {
                    pace_hub_.close_stream(rid);
                }
                in_flight.clear();
            }
        } else {
            if (api_.engine_idle_tick != nullptr && fatal_status_.load() == S16_OK) {
                latch_failure(api_.engine_idle_tick(engine_, 500u));
            }
            refresh_metrics();
        }
    }

    // A stop during debounce can leave submitted streams waiting for
    // their first token. Release them as well as the queued submissions.
    for (uint64_t rid : in_flight) pace_hub_.close_stream(rid);
    std::deque<std::unique_ptr<DriverSubmission>> leftover;
    {
        std::lock_guard<std::mutex> lk(driver_mu_);
        leftover.swap(driver_queue_);
        in_flight_parsing_connections_ -= leftover.size();
    }
    for (auto& sub : leftover) {
        if (sub) {
            pace_hub_.close_stream(sub->request_id);
            sub->submit_promise.set_value(S16_ERR_INTERNAL);
        }
    }
}

void HttpServer::accept_thread_main() {
    while (!stop_flag_.load(std::memory_order_acquire)) {
        struct pollfd pfd{};
        pfd.fd     = listen_fd_;
        pfd.events = POLLIN;
        const int pr = ::poll(&pfd, 1u, 40);
        if (pr <= 0) continue;
        if ((pfd.revents & POLLIN) == 0) continue;

        struct sockaddr_in caddr{};
        socklen_t clen = sizeof(caddr);
        const int cfd = ::accept(listen_fd_, reinterpret_cast<struct sockaddr*>(&caddr), &clen);
        if (cfd < 0) {
            if (errno == EINTR || errno == EAGAIN || errno == EWOULDBLOCK) continue;
            if (stop_flag_.load(std::memory_order_acquire)) break;
            continue;
        }
        if (!configure_accepted_socket(cfd)) {
            ::close(cfd);
            continue;
        }
        begin_parsing();

        {
            std::lock_guard<std::mutex> lk(conn_mu_);
            conn_queue_.push_back(cfd);
        }
        conn_cv_.notify_one();
    }
}

void HttpServer::http_worker_main() {
    while (true) {
        int cfd = -1;
        {
            std::unique_lock<std::mutex> lk(conn_mu_);
            conn_cv_.wait(lk, [&]() {
                return stop_flag_.load(std::memory_order_acquire) || !conn_queue_.empty();
            });
            if (conn_queue_.empty()) {
                if (stop_flag_.load(std::memory_order_acquire)) break;
                continue;
            }
            cfd = conn_queue_.front();
            conn_queue_.pop_front();
        }
        if (cfd >= 0) {
            try {
                handle_client_connection(cfd);
            } catch (const std::exception&) {
                // Keep the failure path allocation-free even on bad_alloc.
                (void)send_all_str(cfd, "HTTP/1.1 500 Internal Server Error\r\n"
                                       "Connection: close\r\nContent-Length: 0\r\n\r\n");
            }
            ::close(cfd);
        }
    }
}

void HttpServer::handle_client_connection(int client_fd) {
    std::string rx_buf;
    bool keep_alive = true;
    uint32_t reqs_on_conn = 0u;
    ParsingConnection parsing(*this);

    while (keep_alive && !stop_flag_.load(std::memory_order_acquire)) {
        HttpRequest req;
        const int wait_ms = (reqs_on_conn == 0u) ? 10000 : 2000;
        // Keep four workers available for probes and management even during uploads.
        PendingPost post{unfinished_posts_, generation_workers_, cfg_.http_threads - 4u};
        try {
            if (!read_http_request(client_fd, rx_buf, req, wait_ms, cfg_.request_read_timeout_ms,
                                   post, [&] { parsing.begin(); })) break;
        } catch (const std::exception&) {
            (void)send_all_str(client_fd, "HTTP/1.1 400 Bad Request\r\n"
                                          "Connection: close\r\nContent-Length: 0\r\n\r\n");
            break;
        }
        ++reqs_on_conn;
        http_requests_total_.fetch_add(1ULL, std::memory_order_relaxed);

        const std::string conn_hdr = to_lower(req.header("connection"));
        if (conn_hdr == "close" || req.http_version == "HTTP/1.0") {
            keep_alive = false;
        }
        if (!post.generation) parsing.finish();
        if (!dispatch_http_request(client_fd, req, keep_alive, parsing)) break;
        parsing.finish(); // Validation/authentication failure on a persistent connection.
    }
}

bool HttpServer::dispatch_http_request(
    int client_fd,
    const HttpRequest& req,
    bool& inout_keep_alive,
    ParsingConnection& parsing)
{
    const bool is_anthropic = (req.path.substr(0u, 12u) == "/v1/messages");

    const bool management = req.path == "/v1/requests" || req.path == "/v1/cancel";
    const auto& key = management && !cfg_.admin_key.empty() ? cfg_.admin_key : cfg_.api_key;
    if (management && key.empty()) {
        return send_json_error(client_fd, 403, "permission_error",
            "Management endpoints require API key authentication", inout_keep_alive);
    }
    if (!key.empty() && req.path != "/health") {
        bool authed = false;
        const std::string auth = req.header("authorization");
        if (auth.size() > 7u && to_lower(std::string_view(auth).substr(0u, 7u)) == "bearer ") {
            if (trim_sv(std::string_view(auth).substr(7u)) == key) {
                authed = true;
            }
        }
        if (!authed && req.header("x-api-key") == key) {
            authed = true;
        }
        if (!authed) {
            return send_json_error(
                client_fd, 401, "authentication_error",
                "Invalid or missing API key", inout_keep_alive, is_anthropic);
        }
    }

    if (req.method == "GET" && req.path == "/health") {
        return handle_get_health(client_fd, inout_keep_alive);
    }
    if (req.method == "GET" && req.path == "/v1/models") {
        return handle_get_models(client_fd, inout_keep_alive);
    }
    if (req.method == "GET" && req.path == "/metrics") {
        return handle_get_metrics(client_fd, req, inout_keep_alive);
    }
    if (req.method == "GET" && req.path == "/v1/requests") {
        return handle_get_requests(client_fd, inout_keep_alive);
    }
    if (req.method == "POST" && req.path == "/v1/cancel") {
        return handle_post_cancel(client_fd, req, inout_keep_alive);
    }
    if (req.method == "POST" && req.path == "/v1/tokenize") {
        return handle_post_chat_completions(client_fd, req, inout_keep_alive, parsing);
    }
    if (is_generation_request(req)) {
        if (req.path == "/v1/responses")
            return handle_post_responses(client_fd, req, inout_keep_alive, parsing);
        if (req.path == "/v1/messages")
            return handle_post_anthropic_messages(client_fd, req, inout_keep_alive, parsing);
        return handle_post_chat_completions(client_fd, req, inout_keep_alive, parsing);
    }
    if ((req.method == "GET" || req.method == "DELETE") &&
        req.path.substr(0u, 14u) == "/v1/responses/" && req.path.size() > 14u) {
        return handle_get_or_delete_response(client_fd, req, inout_keep_alive);
    }
    if (req.method == "POST" && req.path == "/v1/messages/count_tokens") {
        return handle_post_anthropic_count_tokens(client_fd, req, inout_keep_alive);
    }

    return send_json_error(
        client_fd, 404, "not_found_error",
        "Unknown endpoint: " + req.method + " " + req.path,
        inout_keep_alive, is_anthropic);
}

bool HttpServer::handle_get_requests(int client_fd, bool keep_alive) {
    auto requests = pace_hub_.requests();
    std::sort(requests.begin(), requests.end(), [](const auto& a, const auto& b) { return a.id < b.id; });
    const auto now = std::chrono::steady_clock::now();
    JsonValue rows = JsonValue::make_array();
    for (const auto& r : requests) {
        const char* state = r.state == PaceHub::State::queued ? "queued" :
                            r.state == PaceHub::State::running ? "running" : "cancelling";
        const auto elapsed = std::chrono::duration_cast<std::chrono::milliseconds>(now - r.ready_at);
        rows.push_back(JsonValue::make_object({
            {"request_id", "req_" + std::to_string(r.id)}, {"id", r.id}, {"state", state},
            {"endpoint", r.endpoint}, {"elapsed_ms", static_cast<uint64_t>(elapsed.count())},
            {"prompt_tokens", r.prompt_tokens}, {"stream", r.stream}}));
    }
    const auto body = JsonValue::make_object({{"requests", std::move(rows)}});
    return send_http_response(client_fd, 200, "application/json; charset=utf-8", body.dump_compact(), keep_alive);
}

bool HttpServer::handle_post_cancel(int client_fd, const HttpRequest& req, bool keep_alive) {
    auto invalid = [&] {
        return send_json_error(client_fd, 400, "invalid_request_error",
            "Supply a positive request_id (integer or req_<id>) or all=true.", keep_alive);
    };
    JsonValue body;
    if (!JsonValue::parse(req.body, body) || !body.is_object() || body.size() != 1u) return invalid();
    JsonValue reply = JsonValue::make_object({{"status", "cancelling"}});
    if (body.get_or_null("all").as_bool()) {
        reply.set("all", true);
        reply.set("count", static_cast<uint64_t>(pace_hub_.cancel_all()));
    } else {
        const auto& value = body.get_or_null("request_id");
        uint64_t id = 0;
        if (value.is_int()) {
            id = value.as_uint64();
        } else if (value.is_string()) {
            std::string_view raw = value.as_string();
            if (!raw.starts_with("req_")) return invalid();
            raw.remove_prefix(4u);
            const auto [ptr, ec] = std::from_chars(raw.data(), raw.data() + raw.size(), id);
            if (ec != std::errc{} || ptr != raw.data() + raw.size()) return invalid();
        }
        if (!id) return invalid();
        if (!pace_hub_.cancel_stream(id))
            return send_json_error(client_fd, 404, "not_found_error", "Request is not active.", keep_alive);
        reply.set("request_id", "req_" + std::to_string(id));
    }
    driver_cv_.notify_one();
    return send_http_response(client_fd, 202, "application/json; charset=utf-8", reply.dump_compact(), keep_alive);
}

uint64_t HttpServer::pending_requests() {
    // Include unclaimed sockets and the entire POST lifecycle, from parsing
    // through the final SSE write. A slot may be idle during either boundary.
    std::lock_guard<std::mutex> lk(conn_mu_);
    return conn_queue_.size() + unfinished_posts_.load();
}

void HttpServer::latch_failure(s16_status_t status) {
    s16_status_t expected = S16_OK;
    if (status != S16_OK) fatal_status_.compare_exchange_strong(expected, status);
}

void HttpServer::refresh_metrics() {
    if (!engine_) return;
    uint64_t sample_ms = 0;
    if (api_.engine_health) latch_failure(api_.engine_health(engine_, &sample_ms));
    if (!api_.engine_metrics) return;
    s16_metrics_t m{};
    const auto status = api_.engine_metrics(engine_, &m);
    latch_failure(status);
    if (status == S16_OK) {
        std::lock_guard<std::mutex> lk(metrics_mu_);
        cached_metrics_ = m;
        cached_sensor_ms_ = sample_ms;
    }
}

s16_metrics_t HttpServer::snapshot_metrics(uint64_t* sensor_ms) const {
    std::lock_guard<std::mutex> lk(metrics_mu_);
    if (sensor_ms) *sensor_ms = cached_sensor_ms_;
    return cached_metrics_;
}

s16_status_t HttpServer::submit_to_driver(
    ParsingConnection& preparing,
    int client_fd,
    const std::string& endpoint,
    uint64_t req_id,
    XtmlEncodedPrompt&& encoded,
    const s16_submit_opts_t& opts,
    std::string grammar_schema_utf8,
    bool smooth_sse,
    std::shared_ptr<PaceStreamHandle>& out_stream)
{
    if (!grammar_schema_utf8.empty() && (!api_.set_request_grammar ||
        (engine_info_.capabilities & S16_CAP_JSON_GRAMMAR) == 0ULL)) {
        return S16_ERR_INVALID_ARG;
    }
    PacedStreamConfig pcfg{};
    pcfg.smooth_sse_bursts = smooth_sse && cfg_.smooth_sse_pacing;
    auto sub = std::make_unique<DriverSubmission>();
    sub->client_fd           = client_fd;
    sub->request_id          = req_id;
    sub->token_ids           = std::move(encoded.token_ids);
    sub->prepared_images     = std::move(encoded.prepared_images);
    sub->image_refs          = std::move(encoded.abi_image_refs);
    sub->opts                = opts;
    if (cfg_.disable_prefix_cache) {
        sub->opts.req_flags |= S16_REQ_FLAG_NO_PREFIX_CACHE;
    }
    sub->grammar_schema_utf8 = std::move(grammar_schema_utf8);

    std::future<s16_status_t> fut = sub->submit_promise.get_future();
    {
        std::lock_guard<std::mutex> lk(driver_mu_);
        if (stop_flag_.load(std::memory_order_acquire)) return S16_ERR_INTERNAL;
        sub->ready_at = std::chrono::steady_clock::now();
        const PaceHub::RequestInfo info{req_id, sub->ready_at, endpoint,
                                        encoded.reported_prompt_tokens, smooth_sse};
        driver_queue_.push_back(std::move(sub));
        try {
            out_stream = pace_hub_.register_stream(info, pcfg);
            driver_queue_.back()->stream = out_stream;
        } catch (...) {
            driver_queue_.pop_back();
            throw;
        }
        preparing.active = false;
    }
    driver_cv_.notify_one();

    while (fut.wait_for(std::chrono::milliseconds(200)) != std::future_status::ready) {
        if (out_stream->is_cancelled() || is_client_socket_disconnected(client_fd)) {
            std::unique_ptr<DriverSubmission> dropped;
            {
                std::lock_guard lk(driver_mu_);
                pace_hub_.cancel_stream(req_id);
                // Reclaim queued payloads even during a long engine step.
                // After a swap the driver owns both the payload and the count.
                const auto it = std::find_if(driver_queue_.begin(), driver_queue_.end(),
                    [&](const auto& queued) { return queued->request_id == req_id; });
                if (it != driver_queue_.end()) {
                    dropped = std::move(*it);
                    driver_queue_.erase(it);
                    --in_flight_parsing_connections_;
                    pace_hub_.close_stream(req_id);
                }
            }
            driver_cv_.notify_one();
            return S16_ERR_NOT_FOUND;
        }
    }
    return fut.get();
}

/* ============================================================================
 * 3. GET /health, GET /v1/models, GET /metrics
 * ============================================================================ */

static const char* backend_name(uint64_t caps) {
    if (caps & S16_CAP_GPU_DIRECT) return "direct";
    if (caps & S16_CAP_GPU_CUDA) return "cuda";
    return "cpu";
}

bool HttpServer::handle_get_health(int client_fd, bool keep_alive) {
    const s16_metrics_t m = snapshot_metrics();
    const auto fatal = fatal_status_.load();
    const bool healthy = m.rdma_fault_code == 0u && fatal == S16_OK;

    JsonValue obj = JsonValue::make_object();
    obj.set("status", healthy ? "ok" : "degraded");
    obj.set("backend", backend_name(engine_info_.capabilities));
    obj.set("ep_size", static_cast<uint64_t>(engine_info_.ep_size));
    obj.set("moe_tp_size", static_cast<uint64_t>(engine_info_.moe_tp_size));
    obj.set("abi_version", static_cast<uint64_t>(engine_info_.abi_version));
    obj.set("model", std::string(engine_info_.model_id));
    obj.set("world_size", static_cast<uint64_t>(engine_info_.world_size));
    obj.set("rank", static_cast<uint64_t>(engine_info_.rank));
    obj.set("pending_requests", pending_requests());
    obj.set("active_slots", static_cast<uint64_t>(m.active_slots));
    obj.set("rdma_fault_code", static_cast<uint64_t>(m.rdma_fault_code));
    obj.set("engine_fault_code", static_cast<uint64_t>(fatal));
    obj.set("max_vrm_acpitz_c", static_cast<double>(m.max_vrm_acpitz_c));

    return send_http_response(
        client_fd, healthy ? 200 : 503,
        "application/json; charset=utf-8", obj.dump_compact(), keep_alive);
}

bool HttpServer::handle_get_models(int client_fd, bool keep_alive) {
    JsonValue model_card = JsonValue::make_object();
    model_card.set("id", std::string(engine_info_.model_id));
    model_card.set("object", "model");
    model_card.set("created", static_cast<uint64_t>(1766707200ULL));
    model_card.set("owned_by", "spark16-fast");
    model_card.set("max_model_len", static_cast<uint64_t>(engine_info_.max_model_len));
    model_card.set("vocab_size", static_cast<uint64_t>(engine_info_.vocab_size));
    model_card.set("world_size", static_cast<uint64_t>(engine_info_.world_size));

    JsonValue list = JsonValue::make_object();
    list.set("object", "list");
    list.set("data", JsonValue::Array{std::move(model_card)});

    return send_http_response(
        client_fd, 200, "application/json; charset=utf-8", list.dump_compact(), keep_alive);
}

bool HttpServer::handle_get_metrics(
    int client_fd,
    const HttpRequest& req,
    bool keep_alive)
{
    uint64_t sample_ms = 0;
    const s16_metrics_t m = snapshot_metrics(&sample_ms);
    const bool want_json =
        (req.query.find("format=json") != std::string::npos) ||
        (to_lower(req.header("accept")).find("application/json") != std::string::npos);
    uint64_t queued, parsing, waits;
    {
        std::lock_guard lk(driver_mu_);
        queued = driver_queue_.size();
        parsing = in_flight_parsing_connections_;
        waits = prefill_waits_total_;
    }

    if (want_json) {
        JsonValue j = JsonValue::make_object();
        j.set("backend", backend_name(engine_info_.capabilities));
        j.set("ep_size", static_cast<uint64_t>(engine_info_.ep_size));
        j.set("moe_tp_size", static_cast<uint64_t>(engine_info_.moe_tp_size));
        j.set("steps_total", m.steps_total);
        j.set("prefill_tokens_total", m.prefill_tokens_total);
        j.set("emitted_tokens_total", m.emitted_tokens_total);
        j.set("draft_tokens_total", m.draft_tokens_total);
        j.set("accepted_tokens_total", m.accepted_tokens_total);
        j.set("prefix_cache_hit_tokens", m.prefix_cache_hit_tokens);
        j.set("prefix_cache_miss_tokens", m.prefix_cache_miss_tokens);
        j.set("kda_snapshots_stored", m.kda_snapshots_stored);
        j.set("rdma_bytes_tx_total", m.rdma_bytes_tx_total);
        j.set("rdma_bytes_rx_total", m.rdma_bytes_rx_total);
        j.set("uma_allocated_bytes", m.uma_allocated_bytes);
        j.set("uma_available_bytes", m.uma_available_bytes);
        j.set("pending_requests", pending_requests());
        j.set("queued_generations", queued);
        j.set("in_flight_parsing_connections", parsing);
        j.set("prefill_waits_total", waits);
        j.set("active_slots", static_cast<uint64_t>(m.active_slots));
        j.set("kv_used_pages", static_cast<uint64_t>(m.kv_used_pages));
        j.set("kv_free_pages", static_cast<uint64_t>(m.kv_free_pages));
        j.set("rdma_fault_code", static_cast<uint64_t>(m.rdma_fault_code));
        j.set("engine_fault_code", static_cast<uint64_t>(fatal_status_.load()));
        const auto now_ms = static_cast<uint64_t>(std::chrono::duration_cast<std::chrono::milliseconds>(
            std::chrono::steady_clock::now().time_since_epoch()).count());
        if (sample_ms && sample_ms <= now_ms) j.set("sensor_age_ms", now_ms - sample_ms);
        j.set("last_step_ms", static_cast<double>(m.last_step_ms));
        j.set("mean_accept_len", static_cast<double>(m.mean_accept_len));
        j.set("max_vrm_acpitz_c", static_cast<double>(m.max_vrm_acpitz_c));
        j.set("max_gpu_temp_c", static_cast<double>(m.max_gpu_temp_c));
        j.set("http_requests_total", http_requests_total_.load(std::memory_order_relaxed));
        j.set("think_lru_hits_total", think_cache_.hits());
        j.set("think_lru_stores_total", think_cache_.stores());
        j.set("think_lru_entries", static_cast<uint64_t>(think_cache_.size()));
        j.set("tool_result_lru_hits_total", tool_result_cache_.hits());
        j.set("tool_result_lru_stores_total", tool_result_cache_.stores());
        j.set("tool_result_lru_entries", static_cast<uint64_t>(tool_result_cache_.size()));
        j.set("response_store_entries", static_cast<uint64_t>(response_store_.size()));
        j.set("grammar_requests_total", grammar_requests_total_.load(std::memory_order_relaxed));
        j.set("loop_guard_l1_total", loop_guard_l1_total_.load(std::memory_order_relaxed));
        j.set("loop_guard_l2_total", loop_guard_l2_total_.load(std::memory_order_relaxed));
        return send_http_response(
            client_fd, 200, "application/json; charset=utf-8", j.dump_compact(), keep_alive);
    }

    std::ostringstream prom;
    auto gauge_u64 = [&](const char* name, const char* type, uint64_t val) {
        prom << "# TYPE " << name << " " << type << "\n"
             << name << " " << val << "\n";
    };
    auto gauge_f32 = [&](const char* name, float val) {
        char buf[64];
        std::snprintf(buf, sizeof(buf), "%.4f", static_cast<double>(val));
        prom << "# TYPE " << name << " gauge\n"
             << name << " " << buf << "\n";
    };

    prom << "# TYPE s16_backend_info gauge\ns16_backend_info{backend=\""
         << backend_name(engine_info_.capabilities) << "\"} 1\n";
    gauge_u64("s16_ep_size",                   "gauge",   engine_info_.ep_size);
    gauge_u64("s16_moe_tp_size",               "gauge",   engine_info_.moe_tp_size);
    gauge_u64("s16_steps_total",               "counter", m.steps_total);
    gauge_u64("s16_prefill_tokens_total",      "counter", m.prefill_tokens_total);
    gauge_u64("s16_emitted_tokens_total",      "counter", m.emitted_tokens_total);
    gauge_u64("s16_draft_tokens_total",        "counter", m.draft_tokens_total);
    gauge_u64("s16_accepted_tokens_total",     "counter", m.accepted_tokens_total);
    gauge_u64("s16_prefix_cache_hit_tokens",   "counter", m.prefix_cache_hit_tokens);
    gauge_u64("s16_prefix_cache_miss_tokens",  "counter", m.prefix_cache_miss_tokens);
    gauge_u64("s16_kda_snapshots_stored",      "gauge",   m.kda_snapshots_stored);
    gauge_u64("s16_rdma_bytes_tx_total",       "counter", m.rdma_bytes_tx_total);
    gauge_u64("s16_rdma_bytes_rx_total",       "counter", m.rdma_bytes_rx_total);
    gauge_u64("s16_uma_allocated_bytes",       "gauge",   m.uma_allocated_bytes);
    gauge_u64("s16_uma_available_bytes",       "gauge",   m.uma_available_bytes);
    gauge_u64("s16_engine_fault_code",         "gauge",   static_cast<uint64_t>(fatal_status_.load()));
    gauge_u64("s16_pending_requests",          "gauge",   pending_requests());
    gauge_u64("s16_queued_generations",        "gauge",   queued);
    gauge_u64("s16_in_flight_parsing_connections", "gauge", parsing);
    gauge_u64("s16_prefill_waits_total",       "counter", waits);
    gauge_u64("s16_active_slots",              "gauge",   m.active_slots);
    gauge_u64("s16_kv_used_pages",             "gauge",   m.kv_used_pages);
    gauge_u64("s16_kv_free_pages",             "gauge",   m.kv_free_pages);
    gauge_u64("s16_rdma_fault_code",           "gauge",   m.rdma_fault_code);
    gauge_f32("s16_last_step_ms",              m.last_step_ms);
    gauge_f32("s16_mean_accept_len",           m.mean_accept_len);
    gauge_f32("s16_max_vrm_acpitz_c",          m.max_vrm_acpitz_c);
    gauge_f32("s16_max_gpu_temp_c",            m.max_gpu_temp_c);
    gauge_u64("s16_http_requests_total",       "counter",
              http_requests_total_.load(std::memory_order_relaxed));
    gauge_u64("s16_think_lru_hits_total",      "counter", think_cache_.hits());
    gauge_u64("s16_think_lru_stores_total",    "counter", think_cache_.stores());
    gauge_u64("s16_think_lru_entries",         "gauge",   think_cache_.size());
    gauge_u64("s16_tool_result_lru_hits_total",   "counter", tool_result_cache_.hits());
    gauge_u64("s16_tool_result_lru_stores_total", "counter", tool_result_cache_.stores());
    gauge_u64("s16_tool_result_lru_entries",      "gauge",   tool_result_cache_.size());
    gauge_u64("s16_grammar_requests_total",    "counter",
              grammar_requests_total_.load(std::memory_order_relaxed));
    gauge_u64("s16_loop_guard_l1_total", "counter", loop_guard_l1_total_.load(std::memory_order_relaxed));
    gauge_u64("s16_loop_guard_l2_total", "counter", loop_guard_l2_total_.load(std::memory_order_relaxed));

    return send_http_response(
        client_fd, 200, "text/plain; version=0.0.4; charset=utf-8", prom.str(), keep_alive);
}

/* ============================================================================
 * 4. POST /v1/chat/completions (OpenAI Sync + Chunked SSE Streaming)
 * ============================================================================ */

bool HttpServer::normalize_messages(const JsonValue& body, std::vector<ChatMessage>& messages,
                                    size_t history_size) {
    bool restored_any = false;
    // The engine also forces NO_PREFIX_CACHE on multimodal submissions.
    const auto has_image = [](const ChatMessage& message) {
        return std::any_of(message.parts.begin(), message.parts.end(), [](const ContentPart& part) {
            return part.kind == ContentPart::Kind::kImageUri;
        });
    };
    if (tool_result_cache_.enabled() && !cfg_.disable_prefix_cache && !request_disables_prefix_cache(body) &&
        std::any_of(messages.begin() + history_size, messages.end(),
                    [](const ChatMessage& m) { return m.role == "tool"; }) &&
        std::none_of(messages.begin(), messages.end(), has_image)) {
        const auto salt = tool_result_scope(body, messages);
        const size_t max_ctx = context_limit();
        const size_t limit = max_ctx > kToolRestoreHeadroomTokens ? max_ctx - kToolRestoreHeadroomTokens : max_ctx;
        size_t text_bytes = body.get_or_null("instructions").as_string().size();
        for (const auto& message : messages) {
            text_bytes += message.content.size() + message.reasoning_content.size();
            for (const auto& part : message.parts) text_bytes += part.text_or_uri.size();
            for (const auto& call : message.tool_calls) {
                text_bytes += call.arguments_json.empty() && call.arguments_obj.is_object()
                    ? call.arguments_obj.dump_compact().size() : call.arguments_json.size();
            }
        }
        size_t est_tokens = (text_bytes + 2u) / 3u;
        // Never reinsert a stored Responses history under a new request's salt.
        for (size_t i = history_size; i < messages.size(); ++i) {
            // Charge each restored body separately, keeping the marker in the
            // estimate. A skipped result must leave room for smaller ones.
            const size_t remaining = est_tokens < limit ? limit - est_tokens : 0u;
            const size_t restored = tool_result_cache_.normalize(salt, messages[i], remaining * 3u);
            if (restored) restored_any = true;
            est_tokens += (restored + 2u) / 3u;
        }
    }
    apply_system_message_policy(messages, chronological_system_messages_);
    return restored_any;
}

HttpServer::LoopTier HttpServer::apply_loop_guard(const JsonValue& body,
        const std::vector<ChatMessage>& messages, XtmlEncodeOptions& opts) const {
    if (!loop_guard_enabled_ || cfg_.disable_prefix_cache || request_disables_prefix_cache(body))
        return LoopTier::kNone;

    size_t same_prose = 0, same_call = 0, same_io = 0;
    std::string latest_prose;
    for (auto it = messages.rbegin(); it != messages.rend() && it->role != "user"; ++it) {
        if (it->role != "assistant") continue;
        const auto text = it->flattened_text();
        const auto prose = trim_sv(text);
        if (prose.size() < 48u || (same_prose && prose != latest_prose)) break;
        if (!same_prose) latest_prose = prose;
        if (++same_prose == 3u) break;
    }

    // Scan backwards so we only need counts for the latest completed turn.
    // A successful edit or a different successful Bash call can change the
    // state being inspected, so observations before it no longer count.
    std::string latest_call;
    std::vector<const ChatMessage*> latest_results;
    Sha256::Digest latest_io{};
    for (size_t i = messages.size(); i > 0 && same_prose < 3u; ) {
        const auto& turn = messages[--i];
        if (turn.role == "user") break;
        if (turn.role != "assistant" || turn.tool_calls.empty()) continue;
        auto results = matched_results(messages, i);
        if (results.empty()) continue;
        // The primary key canonicalizes the ordered calls and ignores opaque IDs.
        const auto call_sig = ThinkLruCache::compute_primary_key("assistant", {}, turn.tool_calls);
        if (latest_call.empty()) latest_call = call_sig;
        bool reset = false;
        for (size_t j = 0; j < results.size(); ++j) {
            const auto& name = turn.tool_calls[j].name;
            if (!results[j]->is_error && (edits_files(name) || (name == "Bash" && call_sig != latest_call))) {
                reset = true;
                break;
            }
        }
        if (reset) break;
        if (call_sig != latest_call) continue;
        // A single Read can return megabytes. Hash results only for repeated calls.
        if (++same_call == 1u) {
            latest_results = std::move(results);
            same_io = 1u;
            continue;
        }
        if (same_call >= 4u) break;
        if (same_call == 2u) latest_io = tool_io_signature(latest_call, latest_results);
        if (tool_io_signature(call_sig, results) == latest_io) ++same_io;
        if (same_io >= 3u) break;
    }

    if (same_io < 2u && same_call < 3u && same_prose < 2u) return LoopTier::kNone;
    const bool l2 = same_io >= 3u || same_call >= 4u || same_prose >= 3u;
    if (l2 && opts.tool_choice_mode == "auto") opts.tool_choice_mode = "none";
    // Render the notice only on the final tool result, after sorting parallel
    // results. Keep it out of the result cache and previous_response_id history.
    if (messages.back().role == "tool") {
        opts.final_tool_notice = l2
            ? "\n[Loop guard: repeated attempts detected. Stop retrying, summarize the blocker "
              "and choose a different approach.]"
            : "\n[Loop guard: identical tool call/result or repeated status output detected. "
              "Do not repeat your previous status paragraph or re-run the same failing command; "
              "diagnose the error or switch approach.]";
    }
    return l2 ? LoopTier::kL2 : LoopTier::kL1;
}

void HttpServer::set_generation_options(s16_submit_opts_t& opts, LoopTier tier, bool has_grammar) {
    if (has_grammar) {
        grammar_requests_total_.fetch_add(1ULL, std::memory_order_relaxed);
        opts.req_flags |= S16_REQ_FLAG_GRAMMAR_ACTIVE;
    }
    if (tier == LoopTier::kNone) return;
    const bool l2 = tier == LoopTier::kL2;
    opts.presence_penalty = std::max(opts.presence_penalty, l2 ? 0.60f : 0.45f);
    opts.frequency_penalty = std::max(opts.frequency_penalty, l2 ? 0.45f : 0.35f);
    opts.req_flags |= S16_REQ_FLAG_PENALIZE_RECENT_TAIL;
    (l2 ? loop_guard_l2_total_ : loop_guard_l1_total_).fetch_add(1ULL, std::memory_order_relaxed);
}

bool HttpServer::handle_post_chat_completions(
    int client_fd,
    const HttpRequest& req,
    bool& keep_alive,
    ParsingConnection& preparing)
{
    JsonValue body;
    std::string parse_err;
    if (!JsonValue::parse(req.body, body, &parse_err) || !body.is_object()) {
        return send_json_error(
            client_fd, 400, "invalid_request_error",
            "Malformed JSON request body: " + parse_err, keep_alive);
    }

    std::vector<ChatMessage> messages;
    if (!parse_openai_chat_messages(body.get_or_null("messages"), messages, &parse_err)) {
        return send_json_error(client_fd, 400, "invalid_request_error", parse_err, keep_alive);
    }

    XtmlEncodeOptions xopts{};
    extract_openai_thinking_controls(body, xopts.thinking, xopts.thinking_effort);
    if (!parse_tool_options(body, messages, xopts, &parse_err)) {
        return send_json_error(client_fd, 400, "invalid_request_error", parse_err, keep_alive);
    }
    if (const JsonValue* rf = body.find("response_format"); rf != nullptr) {
        if (!extract_json_schema_from_format(
                *rf, xopts.response_format_type, xopts.response_json_schema, &parse_err)) {
            return send_json_error(client_fd, 400, "invalid_request_error", parse_err, keep_alive);
        }
    }

    normalize_messages(body, messages);
    const auto tier = is_generation_request(req) ? apply_loop_guard(body, messages, xopts) : LoopTier::kNone;
    std::string grammar_schema_str;
    if (!request_grammar(xopts, grammar_schema_str, parse_err)) {
        return send_json_error(client_fd, 400, "invalid_request_error", parse_err, keep_alive);
    }

    XtmlEncodedPrompt encoded;
    if (!encode_xtml_prompt(tokenizer_, messages, xopts, &think_cache_, encoded, &parse_err)) {
        return send_json_error(client_fd, 400, "invalid_request_error", parse_err, keep_alive);
    }

    /* Token counting on the adapter's translated Chat request uses the exact
     * same prompt and never submits an inference job. */
    if (req.path == "/v1/tokenize") {
        auto count = JsonValue::make_object({{"count", encoded.reported_prompt_tokens}});
        return send_http_response(client_fd, 200, "application/json; charset=utf-8",
                                  count.dump_compact(), keep_alive);
    }

    const uint64_t req_id = next_request_id_.fetch_add(1ULL, std::memory_order_relaxed);
    const std::string cmpl_id = "chatcmpl-s16-" + std::to_string(req_id);
    const std::string model_name =
        body.get_or_null("model").as_string_or(engine_info_.model_id);
    const uint64_t created_ts = unix_epoch_seconds();
    const bool is_stream = body.get_or_null("stream").as_bool(false);
    const bool include_usage =
        body.get_or_null("stream_options").get_or_null("include_usage").as_bool(false);

    s16_submit_opts_t sopts{};
    if (!populate_common_submit_opts(req_id, body, tokenizer_, encoded, 1024u, sopts, &parse_err)) {
        return send_json_error(client_fd, 400, "invalid_request_error", parse_err, keep_alive);
    }
    set_generation_options(sopts, tier, !grammar_schema_str.empty());

    const uint32_t reported_prompt_toks = encoded.reported_prompt_tokens;
    std::shared_ptr<PaceStreamHandle> stream;
    const s16_status_t sub_st = submit_to_driver(
        preparing, client_fd, req.path, req_id, std::move(encoded), sopts,
        std::move(grammar_schema_str), is_stream, stream);
    if (sub_st != S16_OK) return send_submit_error(client_fd, sub_st, api_, keep_alive);
    StreamCleanup cleanup{pace_hub_, driver_cv_, req_id};

    XtmlStreamParser xparser(
        tokenizer_,
        (sopts.req_flags & S16_REQ_FLAG_THINKING_ON) != 0u,
        "call_s16_" + std::to_string(req_id) + "_", &xopts);

    uint32_t completion_toks = 0u;
    uint32_t reasoning_toks  = 0u;
    uint32_t cached_toks     = 0u;
    bool     hit_length      = false;

    auto build_usage_json = [&]() -> JsonValue {
        JsonValue u = JsonValue::make_object();
        u.set("prompt_tokens", static_cast<uint64_t>(reported_prompt_toks));
        u.set("completion_tokens", static_cast<uint64_t>(completion_toks));
        u.set("total_tokens", static_cast<uint64_t>(reported_prompt_toks + completion_toks));

        JsonValue pd = JsonValue::make_object();
        pd.set("cached_tokens",
               static_cast<uint64_t>(std::min(cached_toks, reported_prompt_toks)));
        u.set("prompt_tokens_details", std::move(pd));

        JsonValue cd = JsonValue::make_object();
        cd.set("reasoning_tokens", static_cast<uint64_t>(reasoning_toks));
        u.set("completion_tokens_details", std::move(cd));
        return u;
    };

    const bool include_lp = (sopts.req_flags & S16_REQ_FLAG_RETURN_LOGPROBS) != 0u;
    JsonValue::Array logprobs;
    auto save_logprob = [&](const s16_step_token_t& tok) {
        if (!include_lp) return;
        JsonValue lp = JsonValue::make_object();
        lp.set("token_id", static_cast<int64_t>(tok.token_id));
        lp.set("logprob", static_cast<double>(tok.logprob));
        logprobs.push_back(std::move(lp));
    };
    auto attach_logprobs = [&](JsonValue& choice) {
        if (logprobs.empty()) return;
        JsonValue lp = JsonValue::make_object();
        lp.set("content", JsonValue(std::move(logprobs)));
        logprobs.clear();
        choice.set("logprobs", std::move(lp));
    };

    if (!is_stream) {
        const bool include_ids = body.get_or_null("return_token_ids").as_bool(false);
        JsonValue::Array generated_ids;
        while (true) {
            if (is_client_socket_disconnected(client_fd)) {
                pace_hub_.cancel_stream(req_id);
                driver_cv_.notify_one();
                return false;
            }
            s16_step_token_t st_tok{};
            const auto pop_res = stream->pop_next(st_tok, 200u);
            if (pop_res == PaceStreamHandle::PopStatus::kTimeout) continue;
            if (pop_res == PaceStreamHandle::PopStatus::kCancelled)
                return send_request_cancelled(client_fd, keep_alive);
            if (pop_res != PaceStreamHandle::PopStatus::kToken)
                return send_json_error(client_fd, 500, "engine_error", "Engine stream closed before completion", keep_alive);

            if (st_tok.cached_prefix_tokens > cached_toks) {
                cached_toks = st_tok.cached_prefix_tokens;
            }
            save_logprob(st_tok);
            if (include_ids) generated_ids.emplace_back(static_cast<int64_t>(st_tok.token_id));
            ++completion_toks;
            if (xparser.current_channel() == XtmlStreamParser::Channel::kThink) {
                ++reasoning_toks;
            }
            (void)xparser.push_token(st_tok.token_id, st_tok.token_flags);

            if ((st_tok.token_flags & S16_TOK_FLAG_FINISHED_LENGTH) != 0u) {
                hit_length = true;
            }
            if ((st_tok.token_flags & kTerminalTokFlags) != 0u) {
                break;
            }
        }
        (void)xparser.finish();
        if (invalid_tool_turn(xopts, xparser, hit_length)) {
            return send_json_error(client_fd, 500, "engine_error", "Invalid tool turn", keep_alive);
        }

        /* Remember assistant reasoning in SHA-256 ThinkLruCache for Turn 2+! */
        think_cache_.remember(
            xparser.accumulated_content(),
            xparser.completed_tool_calls(),
            xparser.accumulated_reasoning());

        JsonValue msg = JsonValue::make_object();
        msg.set("role", "assistant");
        if (xparser.accumulated_content().empty() && !xparser.completed_tool_calls().empty()) {
            msg.set("content", nullptr);
        } else {
            msg.set("content", xparser.accumulated_content());
        }
        if (!xparser.accumulated_reasoning().empty()) {
            msg.set("reasoning_content", xparser.accumulated_reasoning());
        }
        if (!xparser.completed_tool_calls().empty()) {
            JsonValue::Array tcs;
            for (const auto& tc : xparser.completed_tool_calls()) {
                JsonValue fn = JsonValue::make_object();
                fn.set("name", tc.name);
                fn.set("arguments", tc.arguments_json);

                JsonValue item = JsonValue::make_object();
                item.set("id", tc.id);
                item.set("type", "function");
                item.set("function", std::move(fn));
                tcs.push_back(std::move(item));
            }
            msg.set("tool_calls", JsonValue(std::move(tcs)));
        }

        const char* finish_reason =
            !xparser.completed_tool_calls().empty() ? "tool_calls" : (hit_length ? "length" : "stop");

        JsonValue choice = JsonValue::make_object();
        choice.set("index", static_cast<int64_t>(0));
        attach_logprobs(choice);
        if (include_ids) choice.set("token_ids", JsonValue(std::move(generated_ids)));
        choice.set("message", std::move(msg));
        choice.set("finish_reason", finish_reason);

        JsonValue resp = JsonValue::make_object();
        resp.set("id", cmpl_id);
        resp.set("object", "chat.completion");
        resp.set("created", created_ts);
        resp.set("model", model_name);
        resp.set("choices", JsonValue::Array{std::move(choice)});
        resp.set("usage", build_usage_json());

        return send_http_response(
            client_fd, 200, "application/json; charset=utf-8", resp.dump_compact(), keep_alive);
    }

    /* Streaming SSE (`stream: true`) */
    keep_alive = false;
    ChunkedSseWriter sse(client_fd, req_id, pace_hub_, driver_cv_, cfg_.sse_ping_seconds);
    if (stream->is_cancelled()) return send_request_cancelled(client_fd, keep_alive);
    if (!sse.begin_headers()) return false;

    auto make_chunk_envelope = [&](JsonValue delta, const char* finish_reason) -> std::string {
        JsonValue ch = JsonValue::make_object();
        ch.set("index", static_cast<int64_t>(0));
        ch.set("delta", std::move(delta));
        attach_logprobs(ch);
        if (finish_reason) {
            ch.set("finish_reason", finish_reason);
        } else {
            ch.set("finish_reason", nullptr);
        }
        JsonValue env = JsonValue::make_object();
        env.set("id", cmpl_id);
        env.set("object", "chat.completion.chunk");
        env.set("created", created_ts);
        env.set("model", model_name);
        env.set("choices", JsonValue::Array{std::move(ch)});
        if (include_usage) env.set("usage", nullptr);
        return env.dump_compact();
    };

    /* Initial assistant role chunk */
    {
        JsonValue role_delta = JsonValue::make_object();
        role_delta.set("role", "assistant");
        role_delta.set("content", "");
        if (!sse.write_data_only(make_chunk_envelope(std::move(role_delta), nullptr))) return false;
    }

    auto emit_step_out = [&](const XtmlStreamStepOutput& step_out) -> bool {
        if (!step_out.reasoning_delta.empty()) {
            JsonValue d = JsonValue::make_object();
            d.set("reasoning_content", step_out.reasoning_delta);
            if (!sse.write_data_only(make_chunk_envelope(std::move(d), nullptr))) return false;
        }
        if (!step_out.content_delta.empty()) {
            JsonValue d = JsonValue::make_object();
            d.set("content", step_out.content_delta);
            if (!sse.write_data_only(make_chunk_envelope(std::move(d), nullptr))) return false;
        }
        for (const auto& td : step_out.tool_deltas) {
            JsonValue fn = JsonValue::make_object();
            if (td.is_call_start && !td.name.empty()) {
                fn.set("name", td.name);
            }
            if (!td.arguments_delta.empty()) {
                fn.set("arguments", td.arguments_delta);
            }

            JsonValue tc_obj = JsonValue::make_object();
            tc_obj.set("index", static_cast<uint64_t>(td.tool_index));
            if (td.is_call_start) {
                tc_obj.set("id", td.call_id);
                tc_obj.set("type", "function");
            }
            tc_obj.set("function", std::move(fn));

            JsonValue d = JsonValue::make_object();
            d.set("tool_calls", JsonValue::Array{std::move(tc_obj)});
            if (!sse.write_data_only(make_chunk_envelope(std::move(d), nullptr))) return false;
        }
        return true;
    };

    while (true) {
        if (is_client_socket_disconnected(client_fd)) return sse.cancel();
        s16_step_token_t st_tok{};
        const auto pop_res = stream->pop_next(st_tok, 200u);
        if (pop_res == PaceStreamHandle::PopStatus::kTimeout) {
            if (!sse.ping_if_due()) return false;
            continue;
        }
        if (pop_res == PaceStreamHandle::PopStatus::kCancelled) {
            return sse.write_data_only(
                R"({"error":{"type":"request_cancelled","code":"request_cancelled","message":"Request cancelled."}})") &&
                sse.finish();
        }
        if (pop_res != PaceStreamHandle::PopStatus::kToken) {
            return sse.write_data_only(R"({"error":{"message":"Engine stream closed before completion"}})") &&
                   sse.finish();
        }
        save_logprob(st_tok);

        if (st_tok.cached_prefix_tokens > cached_toks) {
            cached_toks = st_tok.cached_prefix_tokens;
        }
        ++completion_toks;
        if (xparser.current_channel() == XtmlStreamParser::Channel::kThink) {
            ++reasoning_toks;
        }
        const XtmlStreamStepOutput step_out = xparser.push_token(st_tok.token_id, st_tok.token_flags);
        if (!emit_step_out(step_out)) return false;

        if ((st_tok.token_flags & S16_TOK_FLAG_FINISHED_LENGTH) != 0u) {
            hit_length = true;
        }
        if ((st_tok.token_flags & kTerminalTokFlags) != 0u) {
            break;
        }
        // XTML may consume tokens continuously without writing any frames.
        if (!sse.ping_if_due()) return false;
    }

    const XtmlStreamStepOutput final_out = xparser.finish();
    if (invalid_tool_turn(xopts, xparser, hit_length)) {
        return sse.write_data_only(R"({"error":{"message":"Invalid tool turn"}})") && sse.finish();
    }
    if (!emit_step_out(final_out)) return false;

    think_cache_.remember(
        xparser.accumulated_content(),
        xparser.completed_tool_calls(),
        xparser.accumulated_reasoning());

    const char* finish_reason =
        !xparser.completed_tool_calls().empty() ? "tool_calls" : (hit_length ? "length" : "stop");
    if (!sse.write_data_only(make_chunk_envelope(JsonValue::make_object(), finish_reason))) {
        return false;
    }

    if (include_usage) {
        JsonValue env = JsonValue::make_object();
        env.set("id", cmpl_id);
        env.set("object", "chat.completion.chunk");
        env.set("created", created_ts);
        env.set("model", model_name);
        env.set("choices", JsonValue::make_array());
        env.set("usage", build_usage_json());
        if (!sse.write_data_only(env.dump_compact())) return false;
    }

    if (!sse.write_data_only("[DONE]")) return false;
    return sse.finish();
}

/* ============================================================================
 * 5. POST /v1/responses + GET/DELETE /v1/responses/{id} (OpenAI Responses API)
 * ============================================================================ */

bool HttpServer::handle_get_or_delete_response(
    int client_fd,
    const HttpRequest& req,
    bool keep_alive)
{
    const std::string resp_id = req.path.substr(14u);
    if (req.method == "GET") {
        StoredResponseEntry entry;
        if (!response_store_.get(resp_id, entry)) {
            return send_json_error(
                client_fd, 404, "not_found_error",
                "Response ID not found: " + resp_id, keep_alive);
        }
        return send_http_response(
            client_fd, 200, "application/json; charset=utf-8",
            entry.response_json.dump_compact(), keep_alive);
    }

    const bool deleted = response_store_.erase(resp_id);
    if (!deleted) {
        return send_json_error(
            client_fd, 404, "not_found_error",
            "Response ID not found: " + resp_id, keep_alive);
    }
    JsonValue ack = JsonValue::make_object();
    ack.set("id", resp_id);
    ack.set("object", "response.deleted");
    ack.set("deleted", true);
    return send_http_response(
        client_fd, 200, "application/json; charset=utf-8", ack.dump_compact(), keep_alive);
}

bool HttpServer::handle_post_responses(
    int client_fd,
    const HttpRequest& req,
    bool& keep_alive,
    ParsingConnection& preparing)
{
    JsonValue body;
    std::string parse_err;
    if (!JsonValue::parse(req.body, body, &parse_err) || !body.is_object()) {
        return send_json_error(
            client_fd, 400, "invalid_request_error",
            "Malformed JSON request body: " + parse_err, keep_alive);
    }

    std::vector<ChatMessage> history;
    const std::string prev_id = body.get_or_null("previous_response_id").as_string();
    if (!prev_id.empty()) {
        StoredResponseEntry prev;
        if (!response_store_.get(prev_id, prev)) {
            return send_json_error(
                client_fd, 404, "not_found_error",
                "previous_response_id not found: " + prev_id, keep_alive);
        }
        history = std::move(prev.conversation_history);
    }

    const size_t history_size = history.size();
    /* Parse `input`: string or array of Responses API items */
    const JsonValue& input = body.get_or_null("input");
    if (input.is_string()) {
        ChatMessage um;
        um.role    = "user";
        um.content = input.as_string();
        history.push_back(std::move(um));
    } else if (input.is_array()) {
        for (const auto& item : input.as_array()) {
            if (item.is_string()) {
                ChatMessage um;
                um.role    = "user";
                um.content = item.as_string();
                history.push_back(std::move(um));
                continue;
            }
            if (!item.is_object()) {
                return send_json_error(client_fd, 400, "invalid_request_error",
                                       "Invalid response input item", keep_alive);
            }
            const std::string itype = item.get_or_null("type").as_string();
            if (itype == "reasoning") {
                const auto& parts = item.get_or_null("content").size()
                    ? item.get_or_null("content") : item.get_or_null("summary");
                std::string reasoning;
                for (const auto& part : parts.as_array()) reasoning += part.get_or_null("text").as_string();
                if (!reasoning.empty()) {
                    if (history.empty() || history.back().role != "assistant") {
                        history.emplace_back().role = "assistant";
                    }
                    history.back().reasoning_content += reasoning;
                }
            } else if (itype == "function_call_output") {
                ChatMessage tm;
                tm.role         = "tool";
                tm.tool_call_id = item.get_or_null("call_id").as_string();
                tm.is_error = item.get_or_null("is_error").as_bool() ||
                              item.get_or_null("status").as_string() == "failed";
                if (tm.tool_call_id.empty() || !item.contains("output") ||
                    !parse_message_content(item.get_or_null("output"), tm, &parse_err)) {
                    return send_json_error(client_fd, 400, "invalid_request_error",
                                           "Invalid function_call_output", keep_alive);
                }
                history.push_back(std::move(tm));
            } else if (itype == "function_call") {
                XtmlToolCall tc;
                tc.id             = item.get_or_null("call_id").as_string();
                tc.name           = item.get_or_null("name").as_string();
                const auto& args = item.get_or_null("arguments");
                if (tc.id.empty() || tc.name.empty() || (!args.is_string() && !args.is_object())) {
                    return send_json_error(client_fd, 400, "invalid_request_error",
                                           "Invalid function_call", keep_alive);
                }
                tc.arguments_json = args.is_string() ? args.as_string() : args.dump_compact();
                if (!history.empty() && history.back().role == "assistant") {
                    tc.index_1based = static_cast<int32_t>(history.back().tool_calls.size() + 1u);
                    history.back().tool_calls.push_back(std::move(tc));
                } else {
                    ChatMessage am;
                    am.role = "assistant";
                    tc.index_1based = 1;
                    am.tool_calls.push_back(std::move(tc));
                    history.push_back(std::move(am));
                }
            } else {
                /* Message item (`role` + `content`) */
                std::vector<ChatMessage> sub;
                JsonValue single_arr = JsonValue::Array{item};
                if (!parse_openai_chat_messages(single_arr, sub, &parse_err)) {
                    return send_json_error(
                        client_fd, 400, "invalid_request_error", parse_err, keep_alive);
                }
                for (auto& sm : sub) {
                    if (sm.role.empty()) sm.role = "user";
                    // A returned reasoning item and following message are one assistant turn.
                    if (sm.role == "assistant" && !history.empty() && history.back().role == "assistant" &&
                        !history.back().reasoning_content.empty() && history.back().content.empty() &&
                        history.back().parts.empty() && history.back().tool_calls.empty()) {
                        sm.reasoning_content = history.back().reasoning_content + sm.reasoning_content;
                        history.pop_back();
                    }
                    history.push_back(std::move(sm));
                }
            }
        }
    } else {
        return send_json_error(
            client_fd, 400, "invalid_request_error",
            "Responses API requires 'input' (string or array)", keep_alive);
    }

    XtmlEncodeOptions xopts{};
    extract_openai_thinking_controls(body, xopts.thinking, xopts.thinking_effort);
    if (!parse_tool_options(body, history, xopts, &parse_err)) {
        return send_json_error(client_fd, 400, "invalid_request_error", parse_err, keep_alive);
    }
    if (const JsonValue* txt = body.find("text"); txt && txt->is_object()) {
        if (const JsonValue* fmt = txt->find("format"); fmt != nullptr) {
            if (!extract_json_schema_from_format(
                    *fmt, xopts.response_format_type, xopts.response_json_schema, &parse_err)) {
                return send_json_error(
                    client_fd, 400, "invalid_request_error", parse_err, keep_alive);
            }
        }
    }

    normalize_messages(body, history, history_size);
    const auto tier = apply_loop_guard(body, history, xopts);
    std::string grammar_schema_str;
    if (!request_grammar(xopts, grammar_schema_str, parse_err)) {
        return send_json_error(client_fd, 400, "invalid_request_error", parse_err, keep_alive);
    }

    // Responses instructions apply only to this request, even when a caller
    // later links to it using previous_response_id.
    const auto& instructions = body.get_or_null("instructions").as_string();
    const bool merge_instructions = chronological_system_messages_ && !instructions.empty() &&
                                    !history.empty() && ordinary_system(history.front());
    if (merge_instructions) {
        history.front().content.insert(0u, instructions + '\n');
    } else if (!instructions.empty()) {
        ChatMessage system;
        system.role = "system";
        system.content = instructions;
        history.insert(history.begin(), std::move(system));
    }
    XtmlEncodedPrompt encoded;
    if (!encode_xtml_prompt(tokenizer_, history, xopts, &think_cache_, encoded, &parse_err)) {
        return send_json_error(client_fd, 400, "invalid_request_error", parse_err, keep_alive);
    }

    if (merge_instructions) history.front().content.erase(0u, instructions.size() + 1u);
    else if (!instructions.empty()) history.erase(history.begin());

    const uint64_t req_id = next_request_id_.fetch_add(1ULL, std::memory_order_relaxed);
    const std::string resp_id  = "resp_s16_" + std::to_string(req_id);
    const std::string model_nm = body.get_or_null("model").as_string_or(engine_info_.model_id);
    const uint64_t created_ts  = unix_epoch_seconds();
    const bool is_stream       = body.get_or_null("stream").as_bool(false);
    const bool should_store    = body.get_or_null("store").as_bool(true);
    const uint32_t prompt_toks = encoded.reported_prompt_tokens;

    s16_submit_opts_t sopts{};
    if (!populate_common_submit_opts(req_id, body, tokenizer_, encoded, 1024u, sopts, &parse_err)) {
        return send_json_error(client_fd, 400, "invalid_request_error", parse_err, keep_alive);
    }
    set_generation_options(sopts, tier, !grammar_schema_str.empty());

    std::shared_ptr<PaceStreamHandle> stream;
    const s16_status_t sub_st = submit_to_driver(
        preparing, client_fd, req.path, req_id, std::move(encoded), sopts,
        std::move(grammar_schema_str), is_stream, stream);
    if (sub_st != S16_OK) return send_submit_error(client_fd, sub_st, api_, keep_alive);
    StreamCleanup cleanup{pace_hub_, driver_cv_, req_id};

    XtmlStreamParser xparser(
        tokenizer_,
        (sopts.req_flags & S16_REQ_FLAG_THINKING_ON) != 0u,
        "call_s16_" + std::to_string(req_id) + "_", &xopts);

    uint32_t completion_toks = 0u;
    uint32_t reasoning_toks  = 0u;
    uint32_t cached_toks     = 0u;

    // One ordered item list backs both incremental SSE and the final response.
    // In particular, function indices are not output indices when a turn has
    // reasoning or a visible preamble.
    ChunkedSseWriter sse(client_fd, req_id, pace_hub_, driver_cv_, cfg_.sse_ping_seconds);
    uint64_t sequence = 0;
    auto event = [&](std::string_view type, JsonValue fields) {
        if (!is_stream) return true;
        fields.set("type", type);
        fields.set("sequence_number", sequence++);
        return sse.write_typed_event(type, fields.dump_compact());
    };
    JsonValue resp = JsonValue::make_object({
        {"id", resp_id}, {"object", "response"}, {"created_at", created_ts},
        {"status", "in_progress"}, {"model", model_nm}, {"output", JsonValue::make_array()},
        {"previous_response_id", body.get_or_null("previous_response_id")},
        {"parallel_tool_calls", xopts.parallel_tool_calls}, {"error", nullptr},
        {"incomplete_details", nullptr}, {"usage", nullptr}});
    if (is_stream) {
        keep_alive = false;
        if (stream->is_cancelled()) return send_request_cancelled(client_fd, keep_alive);
        if (!sse.begin_headers() ||
            !event("response.created", JsonValue::make_object({{"response", resp}})) ||
            !event("response.in_progress", JsonValue::make_object({{"response", resp}}))) {
            return false;
        }
    }
    auto fail = [&](const char* message) {
        if (!is_stream) {
            return send_json_error(client_fd, 500, "engine_error", message, keep_alive);
        }
        return event("error", JsonValue::make_object({
            {"code", "engine_error"}, {"message", message}, {"param", nullptr}})) && sse.finish();
    };

    JsonValue::Array output;
    std::string kind, item_id, buffer;
    JsonValue item, part;
    auto item_event = [&](std::string_view type) {
        return event(type, JsonValue::make_object({
            {"output_index", static_cast<uint64_t>(output.size())}, {"item", item}}));
    };
    auto detail_event = [&](std::string_view type, std::string_view key, const JsonValue& value) {
        if (!is_stream) return true;
        auto fields = JsonValue::make_object({
            {"output_index", static_cast<uint64_t>(output.size())}, {"item_id", item_id}, {std::string(key), value}});
        if (kind == "function_call") {
            fields.set("call_id", item.get_or_null("call_id"));
            fields.set("name", item.get_or_null("name"));
        } else {
            fields.set("content_index", 0u);
        }
        return event(type, std::move(fields));
    };
    auto close_item = [&](bool incomplete = false) {
        if (kind.empty()) return true;
        if (kind == "function_call") {
            item.set("arguments", buffer);
            if (!detail_event("response.function_call_arguments.done", "arguments", buffer)) return false;
        } else {
            const bool text = kind == "message";
            part.set("text", buffer);
            item.set("content", JsonValue::Array{part});
            if (!detail_event(text ? "response.output_text.done" : "response.reasoning_text.done",
                              "text", buffer)) return false;
            if (text && !detail_event("response.content_part.done", "part", part)) return false;
        }
        item.set("status", incomplete ? "incomplete" : "completed");
        if (!item_event("response.output_item.done")) return false;
        output.push_back(std::move(item));
        buffer.clear();
        kind.clear();
        return true;
    };
    auto start_item = [&](std::string_view type, const ToolCallStreamDelta* tool) {
        if (!close_item()) return false;
        kind = type;
        const bool text = kind == "message";
        item_id = (tool ? "fc_s16_" : text ? "msg_s16_" : "rs_s16_") +
                  std::to_string(req_id) + "_" + std::to_string(output.size());
        item = JsonValue::make_object({{"type", type}, {"id", item_id}, {"status", "in_progress"}});
        if (tool) {
            item.set("name", tool->name);
            item.set("call_id", tool->call_id);
            item.set("arguments", "");
        } else {
            item.set("content", JsonValue::make_array());
            if (text) item.set("role", "assistant");
            else item.set("summary", JsonValue::make_array());
            part = JsonValue::make_object({{"type", text ? "output_text" : "reasoning_text"}, {"text", ""}});
            if (text) part.set("annotations", JsonValue::make_array());
        }
        return item_event("response.output_item.added") &&
               (!text || detail_event("response.content_part.added", "part", part));
    };
    auto emit = [&](const XtmlStreamStepOutput& step) {
        if (!step.reasoning_delta.empty()) {
            if (kind != "reasoning" && !start_item("reasoning", nullptr)) return false;
            buffer += step.reasoning_delta;
            if (!detail_event("response.reasoning_text.delta", "delta", step.reasoning_delta)) return false;
        }
        if (!step.content_delta.empty()) {
            if (kind != "message" && !start_item("message", nullptr)) return false;
            buffer += step.content_delta;
            if (!detail_event("response.output_text.delta", "delta", step.content_delta)) return false;
        }
        for (const auto& td : step.tool_deltas) {
            if (td.is_call_start && !start_item("function_call", &td)) return false;
            if (!td.arguments_delta.empty()) {
                buffer += td.arguments_delta;
                if (!detail_event("response.function_call_arguments.delta", "delta", td.arguments_delta)) {
                    return false;
                }
            }
            if (td.is_call_end && !close_item()) return false;
        }
        return true;
    };

    bool hit_length = false;
    while (true) {
        if (is_client_socket_disconnected(client_fd)) return sse.cancel();
        s16_step_token_t tok{};
        const auto pop = stream->pop_next(tok, 200u);
        if (pop == PaceStreamHandle::PopStatus::kTimeout) {
            if (!sse.ping_if_due()) return false;
            continue;
        }
        if (pop == PaceStreamHandle::PopStatus::kCancelled) {
            if (!is_stream) return send_request_cancelled(client_fd, keep_alive);
            return event("error", JsonValue::make_object({
                {"code", "request_cancelled"}, {"message", "Request cancelled."}, {"param", nullptr}})) &&
                sse.finish();
        }
        if (pop != PaceStreamHandle::PopStatus::kToken) return fail("Engine stream closed early");
        cached_toks = std::max(cached_toks, tok.cached_prefix_tokens);
        ++completion_toks;
        if (xparser.current_channel() == XtmlStreamParser::Channel::kThink) ++reasoning_toks;
        if (!emit(xparser.push_token(tok.token_id, tok.token_flags))) return sse.cancel();
        hit_length = (tok.token_flags & S16_TOK_FLAG_FINISHED_LENGTH) != 0u;
        if ((tok.token_flags & kTerminalTokFlags) != 0u) break;
        if (!sse.ping_if_due()) return false;
    }
    const auto tail = xparser.finish();
    if (invalid_tool_turn(xopts, xparser, hit_length)) return fail("Invalid tool turn");
    if (!emit(tail)) return false;
    const bool incomplete = hit_length && xparser.completed_tool_calls().empty();
    if (kind == "function_call") return fail("Incomplete function call");
    if (!close_item(incomplete)) return false;

    resp.set("status", incomplete ? "incomplete" : "completed");
    if (incomplete) resp.set("incomplete_details", JsonValue::make_object({{"reason", "max_output_tokens"}}));
    resp.set("output", JsonValue(std::move(output)));
    resp.set("output_text", xparser.accumulated_content());
    resp.set("usage", JsonValue::make_object({
        {"input_tokens", prompt_toks},
        {"input_tokens_details", JsonValue::make_object({{"cached_tokens", std::min(cached_toks, prompt_toks)}})},
        {"output_tokens", completion_toks},
        {"output_tokens_details", JsonValue::make_object({{"reasoning_tokens", reasoning_toks}})},
        {"total_tokens", prompt_toks + completion_toks}}));

    think_cache_.remember(xparser.accumulated_content(), xparser.completed_tool_calls(),
                          xparser.accumulated_reasoning());
    if (should_store) {
        ChatMessage assistant;
        assistant.role = "assistant";
        assistant.content = xparser.accumulated_content();
        assistant.reasoning_content = xparser.accumulated_reasoning();
        assistant.tool_calls = xparser.completed_tool_calls();
        history.push_back(std::move(assistant));
        response_store_.store({resp_id, created_ts, model_nm, std::move(history), resp});
    }
    if (!is_stream) {
        return send_http_response(client_fd, 200, "application/json; charset=utf-8",
                                  resp.dump_compact(), keep_alive);
    }
    return event(incomplete ? "response.incomplete" : "response.completed",
                 JsonValue::make_object({{"response", std::move(resp)}})) && sse.finish();
}

/* ============================================================================
 * 6. POST /v1/messages & /v1/messages/count_tokens (Anthropic / Claude Code API)
 * ============================================================================ */

namespace {

bool convert_anthropic_request_to_xtml(
    const JsonValue& body,
    std::vector<ChatMessage>& out_messages,
    XtmlEncodeOptions& out_xopts,
    std::string* out_err)
{
    out_messages.clear();
    out_xopts = XtmlEncodeOptions{};

    /* 1. Optional top-level `system` (string or array of `{type:"text", text:"..."}`) */
    if (const JsonValue* sys = body.find("system"); sys != nullptr && !sys->is_null()) {
        std::string sys_text;
        if (sys->is_string()) {
            sys_text = sys->as_string();
        } else if (sys->is_array()) {
            for (const auto& blk : sys->as_array()) {
                if (blk.is_object() && blk.get_or_null("type").as_string() == "text") {
                    if (!sys_text.empty()) sys_text.push_back('\n');
                    sys_text.append(blk.get_or_null("text").as_string());
                }
            }
        }
        if (!sys_text.empty()) {
            ChatMessage sm;
            sm.role    = "system";
            sm.content = std::move(sys_text);
            out_messages.push_back(std::move(sm));
        }
    }

    /* 2. Thinking configuration (`thinking: {type: "enabled"|"disabled", budget_tokens: N}`) */
    if (const JsonValue* th = body.find("thinking"); th && th->is_object()) {
        const std::string tp = th->get_or_null("type").as_string();
        if (tp == "disabled") {
            out_xopts.thinking = false;
        } else if (tp == "enabled") {
            out_xopts.thinking = true;
            const int64_t budget = th->get_or_null("budget_tokens").as_int64(0);
            if (budget > 0) {
                if (budget <= 2048)       out_xopts.thinking_effort = "low";
                else if (budget <= 8192)  out_xopts.thinking_effort = "medium";
                else if (budget <= 24576) out_xopts.thinking_effort = "high";
                else                      out_xopts.thinking_effort = "max";
            }
        }
    }

    /* 3. Tools (`[{name, description, input_schema}]`) & `tool_choice` */
    const auto& output_config = body.get_or_null("output_config");
    if (const auto* effort = output_config.find("effort"); effort && effort->is_string()) {
        out_xopts.thinking_effort = effort->as_string();
    }
    if (!extract_json_schema_from_format(output_config.get_or_null("format"),
            out_xopts.response_format_type, out_xopts.response_json_schema, out_err)) return false;

    // Share all history decoding with Chat and Responses. This includes
    // system/developer updates, redacted thinking and ToolSearch references.
    std::vector<ChatMessage> messages;
    if (!parse_openai_chat_messages(body.get_or_null("messages"), messages, out_err)) return false;
    for (auto& message : messages) out_messages.push_back(std::move(message));
    return parse_tool_options(body, out_messages, out_xopts, out_err);
}

} // namespace

bool HttpServer::encode_anthropic_prompt(const JsonValue& body, XtmlEncodeOptions& opts,
                                         XtmlEncodedPrompt& encoded, std::string& err,
                                         LoopTier* generation_tier) {
    std::vector<ChatMessage> messages;
    if (!convert_anthropic_request_to_xtml(body, messages, opts, &err)) return false;
    const bool restored = normalize_messages(body, messages);
    if (generation_tier) *generation_tier = apply_loop_guard(body, messages, opts);
    if (!encode_xtml_prompt(tokenizer_, messages, opts, &think_cache_, encoded, &err)) return false;
    if (!restored || encoded.token_ids.size() < context_limit()) return true;

    // Dense text or a large tool declaration can defeat the byte estimate.
    // The scheduler needs one free token. Retry with the original markers
    // before submission, using the same fallback for count_tokens.
    // Keep the policy derived from actual outputs, even when we have to
    // render the smaller tombstones instead.
    XtmlEncodeOptions original_opts;
    if (!convert_anthropic_request_to_xtml(body, messages, original_opts, &err)) return false;
    apply_system_message_policy(messages, chronological_system_messages_);
    return encode_xtml_prompt(tokenizer_, messages, opts, &think_cache_, encoded, &err);
}

bool HttpServer::handle_post_anthropic_count_tokens(
    int client_fd,
    const HttpRequest& req,
    bool keep_alive)
{
    JsonValue body;
    std::string err;
    if (!JsonValue::parse(req.body, body, &err) || !body.is_object()) {
        return send_json_error(
            client_fd, 400, "invalid_request_error", err, keep_alive, true);
    }

    XtmlEncodeOptions xopts{};
    XtmlEncodedPrompt encoded;
    if (!encode_anthropic_prompt(body, xopts, encoded, err)) {
        return send_json_error(
            client_fd, 400, "invalid_request_error", err, keep_alive, true);
    }

    JsonValue resp = JsonValue::make_object();
    resp.set("input_tokens", static_cast<uint64_t>(encoded.reported_prompt_tokens));
    return send_http_response(
        client_fd, 200, "application/json; charset=utf-8", resp.dump_compact(), keep_alive);
}

bool HttpServer::handle_post_anthropic_messages(
    int client_fd,
    const HttpRequest& req,
    bool& keep_alive,
    ParsingConnection& preparing)
{
    JsonValue body;
    std::string err;
    if (!JsonValue::parse(req.body, body, &err) || !body.is_object()) {
        return send_json_error(
            client_fd, 400, "invalid_request_error", err, keep_alive, true);
    }

    XtmlEncodeOptions xopts{};
    XtmlEncodedPrompt encoded;
    LoopTier tier;
    if (!encode_anthropic_prompt(body, xopts, encoded, err, &tier)) {
        return send_json_error(
            client_fd, 400, "invalid_request_error", err, keep_alive, true);
    }

    const uint64_t req_id = next_request_id_.fetch_add(1ULL, std::memory_order_relaxed);
    const std::string msg_id   = "msg_s16_" + std::to_string(req_id);
    const std::string model_nm = body.get_or_null("model").as_string_or(engine_info_.model_id);
    const bool is_stream       = body.get_or_null("stream").as_bool(false);
    const uint32_t input_toks  = encoded.reported_prompt_tokens;

    s16_submit_opts_t sopts{};
    if (!populate_common_submit_opts(req_id, body, tokenizer_, encoded, 1024u, sopts, &err)) {
        return send_json_error(
            client_fd, 400, "invalid_request_error", err, keep_alive, true);
    }

    std::string grammar_schema_str;
    if (!request_grammar(xopts, grammar_schema_str, err)) {
        return send_json_error(client_fd, 400, "invalid_request_error", err, keep_alive, true);
    }
    set_generation_options(sopts, tier, !grammar_schema_str.empty());

    std::shared_ptr<PaceStreamHandle> stream;
    const s16_status_t sub_st = submit_to_driver(
        preparing, client_fd, req.path, req_id, std::move(encoded), sopts,
        std::move(grammar_schema_str), is_stream, stream);
    if (sub_st != S16_OK) return send_submit_error(client_fd, sub_st, api_, keep_alive, true);
    StreamCleanup cleanup{pace_hub_, driver_cv_, req_id};

    XtmlStreamParser xparser(
        tokenizer_,
        (sopts.req_flags & S16_REQ_FLAG_THINKING_ON) != 0u,
        "toolu_s16_" + std::to_string(req_id) + "_", &xopts);

    uint32_t output_toks = 0u;
    uint32_t cached_toks = 0u;
    bool     hit_length  = false;
    bool     hit_stop    = false;

    auto anthropic_stop_reason = [&]() -> const char* {
        if (!xparser.completed_tool_calls().empty()) return "tool_use";
        if (hit_length) return "max_tokens";
        if (hit_stop) return "stop_sequence";
        return "end_turn";
    };

    if (!is_stream) {
        while (true) {
            if (is_client_socket_disconnected(client_fd)) {
                pace_hub_.cancel_stream(req_id);
                driver_cv_.notify_one();
                return false;
            }
            s16_step_token_t st_tok{};
            const auto pop_res = stream->pop_next(st_tok, 200u);
            if (pop_res == PaceStreamHandle::PopStatus::kTimeout) continue;
            if (pop_res == PaceStreamHandle::PopStatus::kCancelled)
                return send_request_cancelled(client_fd, keep_alive, true);
            if (pop_res != PaceStreamHandle::PopStatus::kToken) {
                return send_json_error(client_fd, 500, "api_error", "Engine stream closed early", keep_alive, true);
            }

            if (st_tok.cached_prefix_tokens > cached_toks) {
                cached_toks = st_tok.cached_prefix_tokens;
            }
            ++output_toks;
            (void)xparser.push_token(st_tok.token_id, st_tok.token_flags);

            if ((st_tok.token_flags & S16_TOK_FLAG_FINISHED_LENGTH) != 0u) hit_length = true;
            if ((st_tok.token_flags & S16_TOK_FLAG_FINISHED_STOP) != 0u)   hit_stop   = true;
            if ((st_tok.token_flags & kTerminalTokFlags) != 0u) break;
        }
        (void)xparser.finish();
        if (invalid_tool_turn(xopts, xparser, hit_length)) {
            return send_json_error(client_fd, 500, "api_error", "Invalid tool turn", keep_alive, true);
        }

        think_cache_.remember(
            xparser.accumulated_content(),
            xparser.completed_tool_calls(),
            xparser.accumulated_reasoning());

        JsonValue::Array blocks;
        if (!xparser.accumulated_reasoning().empty()) {
            JsonValue tb = JsonValue::make_object();
            tb.set("type", "thinking");
            tb.set("thinking", xparser.accumulated_reasoning());
            tb.set("signature",
                   "s16-sha256-" + Sha256::hash_hex(xparser.accumulated_reasoning()).substr(0u, 32u));
            blocks.push_back(std::move(tb));
        }
        if (!xparser.accumulated_content().empty() || xparser.completed_tool_calls().empty()) {
            JsonValue xb = JsonValue::make_object();
            xb.set("type", "text");
            xb.set("text", xparser.accumulated_content());
            blocks.push_back(std::move(xb));
        }
        for (const auto& tc : xparser.completed_tool_calls()) {
            JsonValue ub = JsonValue::make_object();
            ub.set("type", "tool_use");
            ub.set("id", tc.id);
            ub.set("name", tc.name);
            if (tc.arguments_obj.is_object()) {
                ub.set("input", tc.arguments_obj);
            } else {
                JsonValue parsed_in;
                if (JsonValue::parse(tc.arguments_json, parsed_in) && parsed_in.is_object()) {
                    ub.set("input", std::move(parsed_in));
                } else {
                    ub.set("input", JsonValue::make_object());
                }
            }
            blocks.push_back(std::move(ub));
        }

        JsonValue usage = JsonValue::make_object();
        usage.set("input_tokens", input_toks - std::min(cached_toks, input_toks));
        usage.set("cache_creation_input_tokens", static_cast<uint64_t>(0));
        usage.set("cache_read_input_tokens",
                  static_cast<uint64_t>(std::min(cached_toks, input_toks)));
        usage.set("output_tokens", static_cast<uint64_t>(output_toks));

        JsonValue resp = JsonValue::make_object();
        resp.set("id", msg_id);
        resp.set("type", "message");
        resp.set("role", "assistant");
        resp.set("model", model_nm);
        resp.set("content", JsonValue(std::move(blocks)));
        resp.set("stop_reason", anthropic_stop_reason());
        resp.set("stop_sequence", nullptr);
        resp.set("usage", std::move(usage));

        return send_http_response(
            client_fd, 200, "application/json; charset=utf-8", resp.dump_compact(), keep_alive);
    }

    /* Anthropic Streaming SSE (`message_start` -> `content_block_*` -> `message_delta` -> `message_stop`) */
    keep_alive = false;
    ChunkedSseWriter sse(client_fd, req_id, pace_hub_, driver_cv_, cfg_.sse_ping_seconds);
    if (stream->is_cancelled()) return send_request_cancelled(client_fd, keep_alive, true);
    if (!sse.begin_headers()) return false;

    {
        JsonValue u = JsonValue::make_object();
        u.set("input_tokens", static_cast<uint64_t>(input_toks));
        u.set("cache_creation_input_tokens", static_cast<uint64_t>(0));
        u.set("cache_read_input_tokens", static_cast<uint64_t>(0));
        u.set("output_tokens", static_cast<uint64_t>(0));

        JsonValue m = JsonValue::make_object();
        m.set("id", msg_id);
        m.set("type", "message");
        m.set("role", "assistant");
        m.set("model", model_nm);
        m.set("content", JsonValue::make_array());
        m.set("stop_reason", nullptr);
        m.set("stop_sequence", nullptr);
        m.set("usage", std::move(u));

        JsonValue ev = JsonValue::make_object();
        ev.set("type", "message_start");
        ev.set("message", std::move(m));
        if (!sse.write_typed_event("message_start", ev.dump_compact())) return false;
    }

    enum class OpenBlockKind : uint8_t {
        kNone     = 0,
        kThinking = 1,
        kText     = 2,
        kToolUse  = 3
    };
    OpenBlockKind open_kind = OpenBlockKind::kNone;
    uint32_t next_block_idx = 0u;
    uint32_t cur_block_idx  = 0u;

    auto close_active_block = [&]() -> bool {
        if (open_kind == OpenBlockKind::kNone) return true;
        if (open_kind == OpenBlockKind::kThinking) {
            JsonValue sig_d = JsonValue::make_object();
            sig_d.set("type", "signature_delta");
            sig_d.set("signature",
                      "s16-sha256-" +
                          Sha256::hash_hex(xparser.accumulated_reasoning()).substr(0u, 32u));
            JsonValue sig_ev = JsonValue::make_object();
            sig_ev.set("type", "content_block_delta");
            sig_ev.set("index", static_cast<uint64_t>(cur_block_idx));
            sig_ev.set("delta", std::move(sig_d));
            if (!sse.write_typed_event("content_block_delta", sig_ev.dump_compact())) {
                return false;
            }
        }
        JsonValue st_ev = JsonValue::make_object();
        st_ev.set("type", "content_block_stop");
        st_ev.set("index", static_cast<uint64_t>(cur_block_idx));
        open_kind = OpenBlockKind::kNone;
        return sse.write_typed_event("content_block_stop", st_ev.dump_compact());
    };

    auto ensure_block_open = [&](OpenBlockKind kind,
                                 const std::string& tool_id = {},
                                 const std::string& tool_nm = {}) -> bool {
        if (open_kind == kind && kind != OpenBlockKind::kToolUse) return true;
        if (!close_active_block()) return false;

        cur_block_idx = next_block_idx++;
        open_kind     = kind;

        JsonValue cb = JsonValue::make_object();
        if (kind == OpenBlockKind::kThinking) {
            cb.set("type", "thinking");
            cb.set("thinking", "");
            cb.set("signature", "");
        } else if (kind == OpenBlockKind::kText) {
            cb.set("type", "text");
            cb.set("text", "");
        } else {
            cb.set("type", "tool_use");
            cb.set("id", tool_id);
            cb.set("name", tool_nm);
            cb.set("input", JsonValue::make_object());
        }

        JsonValue ev = JsonValue::make_object();
        ev.set("type", "content_block_start");
        ev.set("index", static_cast<uint64_t>(cur_block_idx));
        ev.set("content_block", std::move(cb));
        return sse.write_typed_event("content_block_start", ev.dump_compact());
    };

    auto emit_anth_step = [&](const XtmlStreamStepOutput& step_out) -> bool {
        if (!step_out.reasoning_delta.empty()) {
            if (!ensure_block_open(OpenBlockKind::kThinking)) return false;
            JsonValue d = JsonValue::make_object();
            d.set("type", "thinking_delta");
            d.set("thinking", step_out.reasoning_delta);

            JsonValue ev = JsonValue::make_object();
            ev.set("type", "content_block_delta");
            ev.set("index", static_cast<uint64_t>(cur_block_idx));
            ev.set("delta", std::move(d));
            if (!sse.write_typed_event("content_block_delta", ev.dump_compact())) return false;
        }
        if (step_out.exited_think_channel && open_kind == OpenBlockKind::kThinking) {
            if (!close_active_block()) return false;
        }
        if (!step_out.content_delta.empty()) {
            if (!ensure_block_open(OpenBlockKind::kText)) return false;
            JsonValue d = JsonValue::make_object();
            d.set("type", "text_delta");
            d.set("text", step_out.content_delta);

            JsonValue ev = JsonValue::make_object();
            ev.set("type", "content_block_delta");
            ev.set("index", static_cast<uint64_t>(cur_block_idx));
            ev.set("delta", std::move(d));
            if (!sse.write_typed_event("content_block_delta", ev.dump_compact())) return false;
        }
        for (const auto& td : step_out.tool_deltas) {
            if (td.is_call_start) {
                if (!ensure_block_open(OpenBlockKind::kToolUse, td.call_id, td.name)) {
                    return false;
                }
            }
            if (!td.arguments_delta.empty() && open_kind == OpenBlockKind::kToolUse) {
                JsonValue d = JsonValue::make_object();
                d.set("type", "input_json_delta");
                d.set("partial_json", td.arguments_delta);

                JsonValue ev = JsonValue::make_object();
                ev.set("type", "content_block_delta");
                ev.set("index", static_cast<uint64_t>(cur_block_idx));
                ev.set("delta", std::move(d));
                if (!sse.write_typed_event("content_block_delta", ev.dump_compact())) return false;
            }
            if (td.is_call_end && open_kind == OpenBlockKind::kToolUse) {
                if (!close_active_block()) return false;
            }
        }
        return true;
    };

    while (true) {
        if (is_client_socket_disconnected(client_fd)) return sse.cancel();
        s16_step_token_t st_tok{};
        const auto pop_res = stream->pop_next(st_tok, 200u);
        if (pop_res == PaceStreamHandle::PopStatus::kTimeout) {
            if (!sse.ping_if_due(true)) return false;
            continue;
        }
        if (pop_res == PaceStreamHandle::PopStatus::kCancelled) {
            return sse.write_typed_event("error",
                R"({"type":"error","error":{"type":"request_cancelled","message":"Request cancelled."}})") && sse.finish();
        }
        if (pop_res != PaceStreamHandle::PopStatus::kToken) {
            return sse.write_typed_event("error",
                R"({"type":"error","error":{"type":"api_error","message":"Engine stream closed early"}})") && sse.finish();
        }

        if (st_tok.cached_prefix_tokens > cached_toks) {
            cached_toks = st_tok.cached_prefix_tokens;
        }
        ++output_toks;
        const XtmlStreamStepOutput step_out = xparser.push_token(st_tok.token_id, st_tok.token_flags);
        if (!emit_anth_step(step_out)) return false;
        if ((st_tok.token_flags & S16_TOK_FLAG_FINISHED_LENGTH) != 0u) hit_length = true;
        if ((st_tok.token_flags & S16_TOK_FLAG_FINISHED_STOP) != 0u)   hit_stop   = true;
        if ((st_tok.token_flags & kTerminalTokFlags) != 0u) break;
        if (!sse.ping_if_due(true)) return false;
    }

    const XtmlStreamStepOutput tail = xparser.finish();
    if (invalid_tool_turn(xopts, xparser, hit_length)) {
        return sse.write_typed_event("error",
            R"({"type":"error","error":{"type":"api_error","message":"Invalid tool turn"}})") && sse.finish();
    }
    if (!emit_anth_step(tail)) return false;
    if (!close_active_block()) return false;

    think_cache_.remember(
        xparser.accumulated_content(),
        xparser.completed_tool_calls(),
        xparser.accumulated_reasoning());

    {
        JsonValue delta = JsonValue::make_object();
        delta.set("stop_reason", anthropic_stop_reason());
        delta.set("stop_sequence", nullptr);

        JsonValue u = JsonValue::make_object();
        u.set("input_tokens", input_toks - std::min(cached_toks, input_toks));
        u.set("output_tokens", static_cast<uint64_t>(output_toks));
        u.set("cache_read_input_tokens",
              static_cast<uint64_t>(std::min(cached_toks, input_toks)));

        JsonValue md = JsonValue::make_object();
        md.set("type", "message_delta");
        md.set("delta", std::move(delta));
        md.set("usage", std::move(u));
        if (!sse.write_typed_event("message_delta", md.dump_compact())) return false;
    }
    {
        JsonValue ms = JsonValue::make_object();
        ms.set("type", "message_stop");
        if (!sse.write_typed_event("message_stop", ms.dump_compact())) return false;
    }
    return sse.finish();
}

} // namespace s16::front
