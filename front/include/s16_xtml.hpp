#ifndef S16_FRONT_XTML_HPP_
#define S16_FRONT_XTML_HPP_

#include <atomic>
#include <cstddef>
#include <cstdint>
#include <list>
#include <mutex>
#include <string>
#include <string_view>
#include <unordered_map>
#include <utility>
#include <vector>

#include "s16_fast.h"
#include "s16_image.hpp"
#include "s16_json.hpp"
#include "s16_tiktoken.hpp"

namespace s16::front {

/* ============================================================================
 * 1. Exact Kimi K3.1 Pro XTML Data Model & Attribute Escaping
 * ============================================================================ */

/* Escapes `& -> &amp;` and `" -> &quot;` (XTML attributes ONLY; bodies stay raw!) */
std::string escape_xtml_attr(std::string_view val);

/* Single-pass unescaper reversing `&quot; -> "` and `&amp; -> &` without double-unescaping */
std::string unescape_xtml_attr(std::string_view val);

/* Normalizes thinking effort strings to Kimi K3.1 Pro tiers:
 *   "minimal" -> "low"
 *   "low"     -> "low"
 *   "medium"  -> "medium"
 *   "high"    -> "high"
 *   "xhigh" / "ultra" / "max" -> "max"
 *   "none" / "disabled" -> "" (sets out_thinking_enabled = false) */
std::string normalize_thinking_effort(
    std::string_view raw_effort,
    bool& inout_thinking_enabled);

uint8_t thinking_effort_to_abi_code(std::string_view normalized_effort, bool thinking_enabled) noexcept;

struct ContentPart {
    enum class Kind : uint8_t {
        kText     = 0,
        kImageUri = 1 /* data:image/...;base64,... or raw base64 */
    };
    Kind        kind = Kind::kText;
    std::string text_or_uri{};

    static ContentPart text(std::string s) { return ContentPart{Kind::kText, std::move(s)}; }
    static ContentPart image(std::string uri) { return ContentPart{Kind::kImageUri, std::move(uri)}; }
};

struct XtmlToolCall {
    std::string id{};             /* OpenAI call_... / Anthropic toolu_... */
    std::string name{};           /* Function name */
    std::string arguments_json{}; /* Raw JSON object string (or serialized object) */
    JsonValue   arguments_obj{};  /* Optional direct JSON object */
    int32_t     index_1based = 0; /* 1..N in XTML */
};

struct ChatMessage {
    std::string               role{};              /* "system" | "user" | "assistant" | "tool" */
    std::string               name{};              /* Optional user/system/tool name */
    std::string               content{};           /* Plain text content (when parts is empty) */
    std::vector<ContentPart>  parts{};             /* Multimodal content parts (text + images) */
    std::string               reasoning_content{}; /* Assistant <think> content */
    std::vector<XtmlToolCall> tool_calls{};        /* Assistant tool calls */
    std::string               tool_call_id{};      /* Tool result matching ID */
    std::string               tool_name{};         /* Explicit tool name on role=="tool" */
    JsonValue                 dynamic_tools{};     /* Optional dynamic system tools */

    bool                      is_error = false;    /* Failed tool result, distinct from plain text */
    std::vector<std::string>  tool_references{};   /* Structured ToolSearch results only */

    std::string flattened_text() const;
};

/* ============================================================================
 * 2. In-RAM SHA-256 `<think>` LRU Cache (Turn-2+ Reasoning & Prefix Preservation)
 *
 * Keys assistant turns by `SHA256(role, content, canonical_tool_calls)` and
 * transparently re-attaches stripped `reasoning_content` when clients echo prior
 * turns without reasoning, preventing K3.1 Pro `rt == 0` collapse AND keeping
 * `HybridRadixPrefixCache` token prefixes 100% intact.
 * ============================================================================ */

class ThinkLruCache {
public:
    static constexpr size_t kDefaultMaxEntries = 16384u; // Two keys per assistant tool turn.
    explicit ThinkLruCache(size_t max_entries = kDefaultMaxEntries) noexcept
        : max_entries_(max_entries) {}

    /* Computes primary canonical key: SHA256(role + "\0" + trimmed_content + "\0" + canon_tools) */
    static std::string compute_primary_key(
        std::string_view role,
        std::string_view content,
        const std::vector<XtmlToolCall>& tool_calls);

    /* Computes tool-calls-only fallback key when client reformats assistant prose */
    static std::string compute_tools_fallback_key(
        const std::vector<XtmlToolCall>& tool_calls);

    void remember(const ChatMessage& assistant_msg);
    void remember(
        std::string_view content,
        const std::vector<XtmlToolCall>& tool_calls,
        std::string_view reasoning_content);

    bool lookup(const ChatMessage& assistant_msg, std::string& out_reasoning);

    size_t size() const;
    uint64_t hits() const noexcept { return hits_.load(std::memory_order_relaxed); }
    uint64_t stores() const noexcept { return stores_.load(std::memory_order_relaxed); }

private:
    void put_locked(const std::string& key, std::string_view reasoning);
    bool get_locked(const std::string& key, std::string& out_reasoning);

    size_t max_entries_;
    mutable std::mutex mu_;
    using ListType = std::list<std::pair<std::string, std::string>>;
    ListType lru_list_;
    std::unordered_map<std::string, ListType::iterator> map_;
    std::atomic<uint64_t> hits_{0};
    std::atomic<uint64_t> stores_{0};
};

bool is_cleared_tool_result_tombstone(std::string_view text) noexcept;

// Recover plain tool outputs that Claude Code clears between turns. The
// byte budget includes the salt and call ID as well as the original body.
class ToolResultLruCache {
public:
    static constexpr size_t kMaxEntries = 4096u;
    static constexpr size_t kMaxBytes = 64u << 20;
    static constexpr size_t kMaxEntryBytes = 2u << 20;

    explicit ToolResultLruCache(size_t max_entries = kMaxEntries, size_t max_bytes = kMaxBytes) noexcept;

    bool enabled() const noexcept { return max_entries_ && max_bytes_; }
    void remember(std::string_view salt, std::string_view call_id, std::string_view text, bool is_error);
    bool lookup(std::string_view salt, std::string_view call_id, std::string& text, bool& is_error,
                size_t max_restore_bytes = kMaxEntryBytes);
    // Return bytes restored, or zero for a store, miss or skipped restoration.
    size_t normalize(std::string_view salt, ChatMessage& message, size_t max_restore_bytes = kMaxEntryBytes);

    size_t size() const;
    uint64_t hits() const noexcept { return hits_.load(std::memory_order_relaxed); }
    uint64_t stores() const noexcept { return stores_.load(std::memory_order_relaxed); }

private:
    struct Entry {
        std::string key;
        std::string text;
        bool is_error;
        size_t bytes() const noexcept { return key.size() + text.size(); }
    };
    std::string make_key(std::string_view salt, std::string_view call_id) const;

    const size_t max_entries_;
    const size_t max_bytes_;
    mutable std::mutex mu_;
    size_t total_bytes_ = 0u;
    std::list<Entry> lru_;
    // Views reference immutable list keys, stable across splice. Erase the
    // view before removing its entry from the list.
    std::unordered_map<std::string_view, std::list<Entry>::iterator> index_;
    std::atomic<uint64_t> hits_{0};
    std::atomic<uint64_t> stores_{0};
};

/* ============================================================================
 * 3. XTML Wire Encoder (`build_xtml_prompt`)
 * ============================================================================ */

struct XtmlEncodeOptions {
    bool        thinking              = true;
    std::string thinking_effort       = "";      /* "", "low", "medium", "high", "max", ... */
    bool        add_generation_prompt = true;
    JsonValue   tools                 = nullptr; /* Array of OpenAI/unwrapped tool specs */
    std::string tool_choice_mode      = "auto";  /* "auto" | "none" | "required" | "named" */
    std::string named_tool_choice     = "";
    std::string final_tool_notice{};  /* Request-local suffix, excluded from stored history. */
    std::string response_format_type  = "text";  /* "text" | "json_object" | "json_schema" */
    JsonValue   response_json_schema  = nullptr;
    bool        parallel_tool_calls   = true;
};

struct XtmlEncodedPrompt {
    std::vector<EncodeSegment>   segments{};
    std::vector<int32_t>         token_ids{};
    std::vector<MarkedToken>     marked_tokens{};
    std::string                  wire_debug_str{};
    std::vector<PreparedImage>   prepared_images{};
    std::vector<s16_image_ref_t> abi_image_refs{};
    uint32_t                     stub_tokens        = 0u; /* 3 when add_generation_prompt==true */
    uint32_t                     reported_prompt_tokens = 0u; /* max(0, token_ids.size() - 3) */
    uint32_t                     think_lru_restored = 0u;
    bool                         effective_thinking = true;
    std::string                  normalized_effort{};
};

bool encode_xtml_prompt(
    const TiktokenTokenizer& tokenizer,
    const std::vector<ChatMessage>& messages,
    const XtmlEncodeOptions& opts,
    ThinkLruCache* think_cache,
    XtmlEncodedPrompt& out_prompt,
    std::string* out_err = nullptr);

/* Shared chat, Messages and Responses content decoder. Tool output can also
 * be a JSON value instead of a string or multimodal block list. */
bool parse_message_content(
    const JsonValue& content,
    ChatMessage& message,
    std::string* out_err = nullptr);

/* Helper parsing OpenAI /v1/chat/completions JSON request messages & tools into ChatMessage */
bool parse_openai_chat_messages(
    const JsonValue& messages_arr,
    std::vector<ChatMessage>& out_messages,
    std::string* out_err = nullptr);

/* ============================================================================
 * 4. Incremental Token-by-Token XTML Streaming State Machine (`XtmlStreamParser`)
 *
 * Processes generated tokens one-by-one (`token_id` + `token_flags`) checking
 * `S16_TOK_FLAG_IS_SPECIAL` provenance on `163586..163589` (`eos`, `open`, `close`, `sep`):
 *   - Streams `reasoning_delta` live inside `<|open|>think...<|close|>think<|sep|>`.
 *   - Signals `entered_response_channel` strictly upon `<|open|>response<|sep|>`.
 *   - Streams `content_delta` live inside `<|open|>response...<|close|>response<|sep|>`.
 *   - Streams structured `ToolCallDelta`s (`index`, `id`, `name`, valid JSON `arguments_delta`)
 *     live inside `<|open|>tools<|sep|><|open|>call...` without buffering whole response!
 * ============================================================================ */

struct ToolCallStreamDelta {
    size_t      tool_index      = 0u;   /* 0-based index for OpenAI / Anthropic deltas */
    int32_t     xtml_index_1b   = 1;    /* 1-based XTML index="1..N" */
    bool        is_call_start   = false;
    bool        is_call_end     = false;
    std::string call_id{};
    std::string name{};                 /* Populated on `is_call_start == true` */
    std::string arguments_delta{};      /* Incremental valid JSON object fragment */
};

struct XtmlStreamStepOutput {
    std::string                      reasoning_delta{};
    std::string                      content_delta{};
    std::vector<ToolCallStreamDelta> tool_deltas{};
    bool                             entered_response_channel = false;
    bool                             exited_think_channel     = false;
    bool                             reached_message_end      = false;
};

class XtmlStreamParser {
public:
    enum class Channel : uint8_t {
        kThink           = 0,
        kBetweenChannels = 1,
        kResponse        = 2,
        kTools           = 3,
        kInCall          = 4,
        kInArgument      = 5,
        kInRawJsonBlock  = 6,
        kDone            = 7
    };

    XtmlStreamParser(
        const TiktokenTokenizer& tokenizer,
        bool prompt_opened_think = true,
        std::string call_id_prefix = "call_",
        const XtmlEncodeOptions* opts = nullptr);

    /* Feeds a single generated token with its `s16_step_token_t::token_flags` */
    XtmlStreamStepOutput push_token(int32_t token_id, uint32_t token_flags);

    /* Finalizes stream at EOS / max_tokens (flushing UTF-8 buffers & discarding incomplete calls) */
    XtmlStreamStepOutput finish();

    Channel current_channel() const noexcept { return channel_; }
    bool is_in_response_channel() const noexcept { return channel_ == Channel::kResponse; }
    bool has_entered_response() const noexcept { return has_entered_response_; }

    /* Malformed or undeclared calls fail closed. A suppressed call (none,
     * parallel_tool_calls=false) is distinct from a decoding failure. */
    bool tool_violation() const noexcept { return tool_violation_; }

    const std::string& accumulated_reasoning() const noexcept { return full_reasoning_; }
    const std::string& accumulated_content() const noexcept { return full_content_; }
    const std::vector<XtmlToolCall>& completed_tool_calls() const noexcept {
        return completed_calls_;
    }

private:
    enum class TagReadMode : uint8_t {
        kNone      = 0,
        kOpenTag   = 1, /* Reading `<|open|>{tag_and_attrs}` until `<|sep|>` */
        kCloseTag  = 2  /* Reading `<|close|>{tag}` until `<|sep|>` */
    };

    void handle_completed_open_tag(std::string_view header, XtmlStreamStepOutput& out);
    void handle_completed_close_tag(std::string_view tag_name, XtmlStreamStepOutput& out);
    void emit_ordinary_bytes(std::string_view bytes, XtmlStreamStepOutput& out);
    void append_argument_fragment(std::string_view fragment, XtmlStreamStepOutput& out);
    void end_call(XtmlStreamStepOutput& out);
    void abort_call();
    void emit_text(std::string_view bytes, bool flush, XtmlStreamStepOutput& out);

    const TiktokenTokenizer&  tokenizer_;
    SpecialTokenConfig        specials_;
    std::string               call_id_prefix_;
    Channel                   channel_;
    TagReadMode               tag_mode_ = TagReadMode::kNone;
    std::string               tag_buf_{};
    bool                      has_entered_response_ = false;
    bool                      enforce_http_policy_ = false;
    std::string               marker_prefix_{};
    bool                      tool_violation_ = false;
    bool                      suppress_tools_ = false;
    bool                      parallel_tools_ = true;
    bool                      force_tools_ = false;
    std::string               required_name_{};
    std::unordered_map<std::string, JsonValue> tool_schemas_{};

    Utf8StreamBuffer          think_utf8_{};
    Utf8StreamBuffer          resp_utf8_{};
    Utf8StreamBuffer          arg_utf8_{};

    std::string               full_reasoning_{};
    std::string               full_content_{};

    /* Active tool call state */
    struct InFlightCall {
        size_t      tool_index    = 0u;
        int32_t     xtml_index_1b = 1;
        std::string id{};
        std::string name{};
        std::string json_accum{};
        uint32_t    arg_count     = 0u;
        bool        suppressed    = false;
        bool        raw_json      = false;
    };
    bool                      has_active_call_ = false;
    InFlightCall              active_call_{};
    std::string               active_arg_type_{};
    std::string               non_string_arg_buf_{};
    std::vector<XtmlToolCall> completed_calls_{};
};

} // namespace s16::front

#endif /* S16_FRONT_XTML_HPP_ */
