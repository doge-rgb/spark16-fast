#include "s16_xtml.hpp"
#include "s16_grammar.hpp"
#include "s16_sha256.hpp"

#include <algorithm>
#include <cctype>
#include <cstdlib>
#include <cstring>

namespace s16::front {

namespace {

inline std::string_view trim_ascii(std::string_view sv) noexcept {
    while (!sv.empty() &&
           (sv.front() == ' ' || sv.front() == '\t' || sv.front() == '\r' || sv.front() == '\n')) {
        sv.remove_prefix(1u);
    }
    while (!sv.empty() &&
           (sv.back() == ' ' || sv.back() == '\t' || sv.back() == '\r' || sv.back() == '\n')) {
        sv.remove_suffix(1u);
    }
    return sv;
}

inline std::string to_lower_ascii(std::string_view sv) {
    std::string out(sv);
    for (char& c : out) {
        if (c >= 'A' && c <= 'Z') {
            c = static_cast<char>(c - 'A' + 'a');
        }
    }
    return out;
}

/* Parses XTML tag header: `tag_name[ k1="v1" k2="v2"]` */
bool parse_xtml_tag_header(
    std::string_view header,
    std::string& out_tag,
    std::vector<std::pair<std::string, std::string>>& out_attrs)
{
    out_tag.clear();
    out_attrs.clear();

    header = trim_ascii(header);
    size_t i = 0u;
    while (i < header.size() && header[i] != ' ' && header[i] != '\t' &&
           header[i] != '\r' && header[i] != '\n') {
        out_tag.push_back(header[i++]);
    }

    while (i < header.size()) {
        while (i < header.size() &&
               (header[i] == ' ' || header[i] == '\t' || header[i] == '\r' || header[i] == '\n')) {
            ++i;
        }
        if (i >= header.size()) break;

        const size_t k_start = i;
        while (i < header.size() && header[i] != '=' && header[i] != ' ' && header[i] != '\t') {
            ++i;
        }
        if (i >= header.size() || header[i] != '=' || i == k_start) return false;
        std::string key(header.substr(k_start, i - k_start));
        ++i; /* '=' */
        if (i >= header.size() || header[i] != '"') return false;
        ++i; /* opening '"' */
        const size_t v_start = i;
        while (i < header.size() && header[i] != '"') {
            ++i;
        }
        std::string val = unescape_xtml_attr(header.substr(v_start, i - v_start));
        if (i >= header.size()) return false;
        ++i;
        out_attrs.emplace_back(std::move(key), std::move(val));
    }
    return !out_tag.empty();
}

std::string find_attr(
    const std::vector<std::pair<std::string, std::string>>& attrs,
    std::string_view key,
    std::string_view def = {})
{
    for (const auto& kv : attrs) {
        if (kv.first == key) return kv.second;
    }
    return std::string(def);
}

std::string canonicalize_tool_args_for_hash(const XtmlToolCall& tc) {
    if (!tc.arguments_obj.is_null()) {
        return tc.arguments_obj.dump_sorted_compact();
    }
    JsonValue parsed;
    if (!tc.arguments_json.empty() && JsonValue::parse(tc.arguments_json, parsed)) {
        return parsed.dump_sorted_compact();
    }
    return std::string(trim_ascii(tc.arguments_json));
}

/* Keep the original OpenAI envelope in the sorted declaration. */
JsonValue normalize_tools_for_declare(const JsonValue& tools) {
    if (!tools.is_array()) return tools;
    JsonValue::Array out;
    out.reserve(tools.size());
    for (const auto& item : tools.as_array()) {
        if (item.is_object()) {
            const std::string_view type = item.get_or_null("type").as_string();
            if (type.starts_with("web_search") || type.starts_with("web_fetch") ||
                type.starts_with("tool_search_tool_")) continue;
            /* Anthropic `{name, description, input_schema}` -> `{name, description, parameters}` */
            const JsonValue* in_schema = item.find("input_schema");
            if (in_schema && !item.contains("parameters")) {
                JsonValue converted = item;
                converted.erase("input_schema");
                converted.set("parameters", *in_schema);
                out.push_back(std::move(converted));
                continue;
            }
        }
        out.push_back(item);
    }
    return JsonValue(std::move(out));
}

} // namespace

/* ============================================================================
 * 1. Attribute Escaping & Thinking Effort Normalization
 * ============================================================================ */

std::string escape_xtml_attr(std::string_view val) {
    std::string out;
    out.reserve(val.size() + 8u);
    for (char c : val) {
        if (c == '&') {
            out.append("&amp;");
        } else if (c == '"') {
            out.append("&quot;");
        } else {
            out.push_back(c);
        }
    }
    return out;
}

std::string unescape_xtml_attr(std::string_view val) {
    std::string out;
    out.reserve(val.size());
    size_t i = 0u;
    while (i < val.size()) {
        if (val[i] == '&') {
            if (val.substr(i, 6u) == "&quot;") {
                out.push_back('"');
                i += 6u;
                continue;
            }
            if (val.substr(i, 5u) == "&amp;") {
                out.push_back('&');
                i += 5u;
                continue;
            }
        }
        out.push_back(val[i++]);
    }
    return out;
}

std::string normalize_thinking_effort(
    std::string_view raw_effort,
    bool& inout_thinking_enabled)
{
    const std::string low = to_lower_ascii(trim_ascii(raw_effort));
    if (low.empty()) return {};
    if (low == "none" || low == "disabled" || low == "off" || low == "false") {
        inout_thinking_enabled = false;
        return {};
    }
    if (low == "minimal" || low == "min" || low == "low") {
        return "low";
    }
    if (low == "medium" || low == "med") {
        return "medium";
    }
    if (low == "high") {
        return "high";
    }
    if (low == "xhigh" || low == "ultra" || low == "max" || low == "maximum") {
        return "max";
    }
    return "high";
}

uint8_t thinking_effort_to_abi_code(
    std::string_view normalized_effort,
    bool thinking_enabled) noexcept
{
    if (!thinking_enabled) return 0u;
    if (normalized_effort == "low")    return 1u;
    if (normalized_effort == "medium") return 2u;
    if (normalized_effort == "max")    return 4u;
    return 3u; /* default high when thinking is enabled */
}

std::string ChatMessage::flattened_text() const {
    if (parts.empty()) return content;
    std::string joined;
    for (const auto& p : parts) {
        if (p.kind == ContentPart::Kind::kText) {
            if (!joined.empty() && !p.text_or_uri.empty()) joined.push_back('\n');
            joined.append(p.text_or_uri);
        }
    }
    return joined;
}

/* ============================================================================
 * 2. ThinkLruCache Implementation
 * ============================================================================ */

std::string ThinkLruCache::compute_primary_key(
    std::string_view role,
    std::string_view content,
    const std::vector<XtmlToolCall>& tool_calls)
{
    Sha256 sha;
    sha.update(role);
    sha.update_u8(0u);
    sha.update(trim_ascii(content));
    sha.update_u8(0u);
    for (const auto& tc : tool_calls) {
        sha.update(tc.name);
        sha.update_u8(0x1Fu);
        sha.update(canonicalize_tool_args_for_hash(tc));
        sha.update_u8(0x1Eu);
    }
    return "sig:" + Sha256::to_hex(sha.finalize());
}

std::string ThinkLruCache::compute_tools_fallback_key(
    const std::vector<XtmlToolCall>& tool_calls)
{
    if (tool_calls.empty()) return {};
    Sha256 sha;
    for (const auto& tc : tool_calls) {
        if (!tc.id.empty()) {
            sha.update(tc.id);
            sha.update_u8(0x1Du);
        }
        sha.update(tc.name);
        sha.update_u8(0x1Fu);
        sha.update(canonicalize_tool_args_for_hash(tc));
        sha.update_u8(0x1Eu);
    }
    return "tc:" + Sha256::to_hex(sha.finalize());
}

void ThinkLruCache::put_locked(const std::string& key, std::string_view reasoning) {
    if (key.empty() || max_entries_ == 0u) return;
    auto it = map_.find(key);
    if (it != map_.end()) {
        lru_list_.splice(lru_list_.begin(), lru_list_, it->second);
        if (it->second->second == reasoning) return;
        it->second->second = reasoning;
    } else {
        if (lru_list_.size() >= max_entries_) {
            const std::string& victim = lru_list_.back().first;
            map_.erase(victim);
            lru_list_.pop_back();
        }
        lru_list_.emplace_front(key, reasoning);
        map_[lru_list_.front().first] = lru_list_.begin();
    }
    stores_.fetch_add(1u, std::memory_order_relaxed);
}

bool ThinkLruCache::get_locked(const std::string& key, std::string& out_reasoning) {
    if (key.empty()) return false;
    auto it = map_.find(key);
    if (it == map_.end()) return false;
    lru_list_.splice(lru_list_.begin(), lru_list_, it->second);
    out_reasoning = it->second->second;
    return true;
}

void ThinkLruCache::remember(
    std::string_view content,
    const std::vector<XtmlToolCall>& tool_calls,
    std::string_view reasoning_content)
{
    if (trim_ascii(reasoning_content).empty()) return;
    if (trim_ascii(content).empty() && tool_calls.empty()) return;

    const std::string k1 = compute_primary_key("assistant", content, tool_calls);
    const std::string k2 = compute_tools_fallback_key(tool_calls);
    std::lock_guard<std::mutex> lk(mu_);
    put_locked(k1, reasoning_content);
    put_locked(k2, reasoning_content);
}

void ThinkLruCache::remember(const ChatMessage& assistant_msg) {
    if (assistant_msg.role != "assistant") return;
    remember(
        assistant_msg.flattened_text(),
        assistant_msg.tool_calls,
        assistant_msg.reasoning_content);
}

bool ThinkLruCache::lookup(const ChatMessage& assistant_msg, std::string& out_reasoning) {
    if (assistant_msg.role != "assistant") return false;
    const std::string flat = assistant_msg.flattened_text();
    if (trim_ascii(flat).empty() && assistant_msg.tool_calls.empty()) {
        return false;
    }

    const std::string k1 = compute_primary_key("assistant", flat, assistant_msg.tool_calls);
    const std::string k2 = compute_tools_fallback_key(assistant_msg.tool_calls);

    std::lock_guard<std::mutex> lk(mu_);
    // Multiple turns can have identical assistant text and arguments but
    // different results. Prefer the opaque call ID before matching by value.
    if ((!k2.empty() && get_locked(k2, out_reasoning)) || get_locked(k1, out_reasoning)) {
        hits_.fetch_add(1u, std::memory_order_relaxed);
        return true;
    }
    return false;
}

size_t ThinkLruCache::size() const {
    std::lock_guard<std::mutex> lk(mu_);
    return lru_list_.size();
}

bool is_cleared_tool_result_tombstone(std::string_view text) noexcept {
    return trim_ascii(text) == "[Old tool result content cleared]";
}

ToolResultLruCache::ToolResultLruCache(size_t max_entries, size_t max_bytes) noexcept
    : max_entries_(std::min(max_entries, kMaxEntries)),
      max_bytes_(std::min(max_bytes, kMaxBytes)) {}

std::string ToolResultLruCache::make_key(std::string_view salt, std::string_view call_id) const {
    // JSON strings can contain NUL. Never let either field spoof the separator.
    if (!max_entries_ || call_id.empty() || salt.size() >= max_bytes_ ||
        call_id.size() >= max_bytes_ - salt.size() ||
        salt.find('\0') != salt.npos || call_id.find('\0') != call_id.npos) return {};
    std::string key(salt);
    key.push_back('\0');
    key.append(call_id);
    return key;
}

void ToolResultLruCache::remember(std::string_view salt, std::string_view call_id,
                                  std::string_view text, bool is_error) {
    if (text.empty() || text.size() > kMaxEntryBytes || is_cleared_tool_result_tombstone(text)) return;
    auto key = make_key(salt, call_id);
    if (key.empty() || key.size() + text.size() > max_bytes_) return;

    std::lock_guard<std::mutex> lk(mu_);
    if (auto it = index_.find(key); it != index_.end()) {
        auto& entry = *it->second;
        const auto old_bytes = entry.bytes();
        if (entry.text != text) entry.text = std::string(text);
        entry.is_error = is_error;
        total_bytes_ -= old_bytes;
        lru_.splice(lru_.begin(), lru_, it->second);
    } else {
        lru_.push_front({std::move(key), std::string(text), is_error});
        try {
            index_.emplace(lru_.front().key, lru_.begin());
        } catch (...) {
            lru_.pop_front();
            throw;
        }
    }
    total_bytes_ += lru_.front().bytes();
    while (total_bytes_ > max_bytes_ || lru_.size() > max_entries_) {
        total_bytes_ -= lru_.back().bytes();
        index_.erase(lru_.back().key);
        lru_.pop_back();
    }
    stores_.fetch_add(1u, std::memory_order_relaxed);
}

bool ToolResultLruCache::lookup(std::string_view salt, std::string_view call_id,
                                std::string& text, bool& is_error, size_t max_restore_bytes) {
    const auto key = make_key(salt, call_id);
    if (key.empty()) return false;
    std::lock_guard<std::mutex> lk(mu_);
    auto it = index_.find(key);
    // Check under the lock before copying or promoting a potentially large result.
    if (it == index_.end() || it->second->text.size() > max_restore_bytes) return false;
    lru_.splice(lru_.begin(), lru_, it->second);
    text = it->second->text;
    is_error = it->second->is_error;
    hits_.fetch_add(1u, std::memory_order_relaxed);
    return true;
}

size_t ToolResultLruCache::size() const {
    std::lock_guard<std::mutex> lk(mu_);
    return lru_.size();
}

size_t ToolResultLruCache::normalize(std::string_view salt, ChatMessage& message, size_t max_restore_bytes) {
    if (!enabled() || message.role != "tool" || message.tool_call_id.empty()) return 0u;
    if (!message.parts.empty() &&
        (message.parts.size() != 1u || message.parts.front().kind != ContentPart::Kind::kText)) return 0u;

    const auto& text = message.parts.empty() ? message.content : message.parts.front().text_or_uri;
    if (is_cleared_tool_result_tombstone(text)) {
        if (max_restore_bytes && lookup(salt, message.tool_call_id, message.content, message.is_error,
                                        max_restore_bytes)) {
            message.parts.clear();
            return message.content.size();
        }
    } else if (!text.empty()) {
        remember(salt, message.tool_call_id, text, message.is_error);
    }
    return 0u;
}

/* ============================================================================
 * 3. Exact Kimi K3.1 Pro XTML Wire Encoder
 * ============================================================================ */

namespace {

/* Re-orders consecutive `role == "tool"` runs into ascending 1-based assistant `tool_calls`
 * index order by matching `tool_call_id == tool_calls[].id` and authoritatively aligns
 * `tool_name` to the matched call (matching `normalize_xtml_tool_result_messages` in encoding_k3.py). */
std::vector<ChatMessage> sort_tool_result_runs(const std::vector<ChatMessage>& msgs) {
    std::vector<ChatMessage> out;
    out.reserve(msgs.size());

    struct CallMeta {
        size_t      pos_1based;
        std::string fn_name;
    };
    std::unordered_map<std::string, CallMeta> id_map;

    size_t i = 0u;
    while (i < msgs.size()) {
        const ChatMessage& m = msgs[i];
        if (m.role == "assistant") {
            id_map.clear();
            for (size_t idx = 0u; idx < m.tool_calls.size(); ++idx) {
                const auto& tc = m.tool_calls[idx];
                if (!tc.id.empty() && id_map.find(tc.id) == id_map.end()) {
                    id_map[tc.id] = CallMeta{idx + 1u, tc.name};
                }
            }
            out.push_back(m);
            ++i;
            continue;
        }
        if (m.role != "tool") {
            out.push_back(m);
            ++i;
            continue;
        }

        struct RunItem {
            size_t      pos_1based;
            size_t      orig_off;
            ChatMessage msg;
            std::string matched_name;
        };
        std::vector<RunItem> run;
        bool unresolved = false;
        size_t off = 0u;

        while (i < msgs.size() && msgs[i].role == "tool") {
            const ChatMessage& tm = msgs[i];
            auto it = (!tm.tool_call_id.empty()) ? id_map.find(tm.tool_call_id) : id_map.end();
            if (it == id_map.end()) {
                unresolved = true;
                run.push_back(RunItem{0u, off, tm, {}});
            } else {
                run.push_back(RunItem{it->second.pos_1based, off, tm, it->second.fn_name});
            }
            ++off;
            ++i;
        }

        if (unresolved) {
            for (auto& r : run) {
                out.push_back(std::move(r.msg));
            }
        } else {
            std::sort(run.begin(), run.end(), [](const RunItem& a, const RunItem& b) {
                if (a.pos_1based != b.pos_1based) return a.pos_1based < b.pos_1based;
                return a.orig_off < b.orig_off;
            });
            for (auto& r : run) {
                if (!r.matched_name.empty()) {
                    r.msg.tool_name = r.matched_name;
                }
                out.push_back(std::move(r.msg));
            }
        }
    }
    return out;
}

} // namespace

bool encode_xtml_prompt(
    const TiktokenTokenizer& tokenizer,
    const std::vector<ChatMessage>& raw_messages,
    const XtmlEncodeOptions& opts,
    ThinkLruCache* think_cache,
    XtmlEncodedPrompt& out_prompt,
    std::string* out_err)
{
    out_prompt = XtmlEncodedPrompt{};
    const SpecialTokenConfig& sp = tokenizer.specials();
    const VisionPatchConfig vcfg = VisionPatchConfig::from_model_vocab(sp.vocab_size);

    bool thinking = opts.thinking;
    const std::string effort = normalize_thinking_effort(
        (thinking && opts.thinking_effort.empty() && sp.vocab_size == S16_K31_VOCAB_SIZE)
            ? "max" : opts.thinking_effort, thinking);
    out_prompt.effective_thinking = thinking;
    out_prompt.normalized_effort  = effort;

    auto& segs = out_prompt.segments;
    std::string& dbg = out_prompt.wire_debug_str;

    auto push_special = [&](int32_t id, std::string_view lit) {
        segs.push_back(EncodeSegment::special(id, std::string(lit)));
        dbg.append(lit);
    };
    auto push_ordinary = [&](std::string_view txt) {
        if (txt.empty()) return;
        segs.push_back(EncodeSegment::ordinary(std::string(txt)));
        dbg.append(txt);
    };

    auto open_tag = [&](std::string_view tag,
                        std::initializer_list<std::pair<std::string_view, std::string>> attrs = {}) {
        push_special(sp.xtml_open, "<|open|>");
        // Attributes are separate BPE segments in the checkpoint renderer.
        push_ordinary(tag);
        for (const auto& kv : attrs) {
            push_ordinary(" " + std::string(kv.first));
            push_ordinary("=\"");
            push_ordinary(escape_xtml_attr(kv.second));
            push_ordinary("\"");
        }
        push_special(sp.xtml_sep, "<|sep|>");
    };

    auto close_tag = [&](std::string_view tag) {
        push_special(sp.xtml_close, "<|close|>");
        push_ordinary(tag);
        push_special(sp.xtml_sep, "<|sep|>");
    };

    auto end_of_msg = [&]() {
        push_special(sp.eos, "<|end_of_msg|>");
    };

    auto emit_internal_system = [&](std::string_view msg_type, std::string_view body) {
        open_tag("message", {{"role", "system"}, {"type", std::string(msg_type)}});
        push_ordinary(trim_ascii(body));
        close_tag("message");
        end_of_msg();
    };

    auto emit_tool_declare = [&](const JsonValue& tools_val, bool dynamic) {
        const JsonValue unwrapped = normalize_tools_for_declare(tools_val);
        if (unwrapped.size() == 0u) return;
        const std::string json_str = unwrapped.dump_sorted_compact();
        std::string body;
        if (dynamic) {
            body = "## New Tools Available\n"
                   "The system dynamically extends the toolset via lazy-loading.\n"
                   "You have access to all existing and extended tools.\n"
                   "Here are the specs for the extended tools.\n\n"
                   "```json\n" + json_str + "\n```";
        } else {
            body = "# Tools\n"
                   "Here are the available tools, described in JSONSchema.\n\n"
                   "```json\n" + json_str + "\n```";
        }
        open_tag("message", {{"role", "system"}, {"type", "tool-declare"}});
        push_ordinary(body);
        close_tag("message");
        end_of_msg();
    };

    struct PendingImageSpan {
        size_t segment_index_of_first_pad;
        size_t image_index;
    };
    std::vector<PendingImageSpan> pending_image_spans;

    auto emit_content = [&](const ChatMessage& m) -> bool {
        if (m.parts.empty()) {
            push_ordinary(m.content);
            return true;
        }
        for (const auto& part : m.parts) {
            if (part.kind == ContentPart::Kind::kText) {
                push_ordinary(part.text_or_uri);
            } else {
                PreparedImage prep;
                if (!load_and_prepare_image(part.text_or_uri, prep, vcfg, out_err)) {
                    return false;
                }
                const uint32_t npad = prep.num_media_pad_tokens;
                const size_t img_idx = out_prompt.prepared_images.size();
                out_prompt.prepared_images.push_back(std::move(prep));

                push_special(sp.media_begin, "<|media_begin|>");
                push_special(sp.media_content, "<|media_content|>");
                const size_t first_pad_seg = segs.size();
                for (uint32_t p = 0u; p < npad; ++p) {
                    push_special(sp.media_pad, "<|media_pad|>");
                }
                push_special(sp.media_end, "<|media_end|>");
                pending_image_spans.push_back(PendingImageSpan{first_pad_seg, img_idx});
            }
        }
        return true;
    };

    /* 1. Tool Declaration Block (prepended first when tools is non-empty) */
    if (opts.tools.is_array() && opts.tools.size() > 0u) {
        emit_tool_declare(opts.tools, false);
    }

    /* 2. Thinking Effort Block (injected when thinking == true and effort is set) */
    if (thinking && !effort.empty()) {
        const std::string body =
            "`thinking_effort` guides on how much to think in your thinking channel "
            "(not including the response channel), supported values include "
            "`low`, `medium`, `high`, and `max`.\n"
            "Now the system is invoked with `thinking_effort=" + effort + "`.";
        emit_internal_system("thinking-effort", body);
    }

    /* 3. Normalize & re-sort tool result turns + re-attach stripped Turn-2+ <think> via SHA-256 LRU */
    std::vector<ChatMessage> messages = sort_tool_result_runs(raw_messages);

    const std::vector<XtmlToolCall>* prev_assistant_calls = nullptr;
    size_t tool_index = 0u;

    for (size_t mi = 0u; mi < messages.size(); ++mi) {
        ChatMessage& m = messages[mi];

        if (m.role == "user") {
            if (m.name.empty()) {
                open_tag("message", {{"role", "user"}});
            } else {
                open_tag("message", {{"role", "user"}, {"name", m.name}});
            }
            if (!emit_content(m)) return false;
            close_tag("message");
            end_of_msg();
        } else if (m.role == "system") {
            if (m.dynamic_tools.is_array() && m.dynamic_tools.size() > 0u) {
                emit_tool_declare(m.dynamic_tools, true);
                if (m.content.empty() && m.parts.empty()) continue;
            }
            if (m.name.empty()) {
                open_tag("message", {{"role", "system"}});
            } else {
                open_tag("message", {{"role", "system"}, {"name", m.name}});
            }
            if (!emit_content(m)) return false;
            close_tag("message");
            end_of_msg();
        } else if (m.role == "assistant") {
            /* Turn-2+ SHA-256 <think> LRU restoration or caching */
            if (think_cache) {
                if (!m.reasoning_content.empty()) {
                    think_cache->remember(m);
                } else if (thinking) {
                    std::string restored;
                    if (think_cache->lookup(m, restored)) {
                        m.reasoning_content = std::move(restored);
                        ++out_prompt.think_lru_restored;
                    }
                }
            }

            prev_assistant_calls = &m.tool_calls;
            tool_index = 0u;

            if (m.name.empty()) {
                open_tag("message", {{"role", "assistant"}});
            } else {
                open_tag("message", {{"role", "assistant"}, {"name", m.name}});
            }

            if (thinking) {
                open_tag("think");
                if (!m.reasoning_content.empty()) {
                    push_ordinary(m.reasoning_content);
                }
                close_tag("think");
            }

            open_tag("response");
            if (!emit_content(m)) return false;
            close_tag("response");

            if (!m.tool_calls.empty()) {
                open_tag("tools");
                for (size_t ci = 0u; ci < m.tool_calls.size(); ++ci) {
                    const XtmlToolCall& tc = m.tool_calls[ci];
                    // The template numbers positions within this turn. An opaque ID
                    // matches results, never an index provided by the caller.
                    open_tag("call", {{"tool", tc.name}, {"index", std::to_string(ci + 1u)}});

                    if (tc.arguments_obj.is_object()) {
                        for (const auto& kv : tc.arguments_obj.as_object()) {
                            const char* atype = kv.second.xtml_type_name();
                            open_tag("argument", {{"key", kv.first}, {"type", atype}});
                            if (kv.second.is_string()) {
                                /* String argument body is RAW UNQUOTED text! */
                                push_ordinary(kv.second.as_string());
                            } else {
                                // Object inputs use json.dumps' default separators. String
                                // inputs below preserve the original literal byte-for-byte.
                                push_ordinary(kv.second.dump(JsonDumpOptions{false, false, false}));
                            }
                            close_tag("argument");
                        }
                    } else if (!tc.arguments_json.empty()) {
                        std::vector<ParsedJsonObjectArg> parsed_args;
                        if (parse_json_arguments_one_level(tc.arguments_json, parsed_args)) {
                            for (const auto& pa : parsed_args) {
                                open_tag("argument", {{"key", pa.key}, {"type", pa.xtml_type}});
                                push_ordinary(pa.rendered_text);
                                close_tag("argument");
                            }
                        } else {
                            /* Malformed non-object JSON fallback matching encoding_k3.py */
                            open_tag("json", {{"type", "object"}});
                            push_ordinary(tc.arguments_json);
                            close_tag("json");
                        }
                    }

                    close_tag("call");
                }
                close_tag("tools");
            }

            close_tag("message");
            end_of_msg();
        } else if (m.role == "tool") {
            ++tool_index;
            std::string tname = !m.tool_name.empty() ? m.tool_name : m.name;
            if (tname.empty() && prev_assistant_calls &&
                tool_index <= prev_assistant_calls->size()) {
                tname = (*prev_assistant_calls)[tool_index - 1u].name;
            }
            if (tname.empty()) {
                if (out_err) {
                    *out_err = "Tool result message missing resolvable tool name at index " +
                               std::to_string(mi);
                }
                return false;
            }
            open_tag("message", {
                {"role", "tool"},
                {"tool", tname},
                {"index", std::to_string(tool_index)}
            });
            if (m.is_error) push_ordinary("Error: ");
            if (!emit_content(m)) return false;
            if (mi + 1u == messages.size()) push_ordinary(opts.final_tool_notice);
            close_tag("message");
            end_of_msg();
        } else {
            if (out_err) *out_err = "Unsupported XTML message role: " + m.role;
            return false;
        }
    }

    /* 4. Optional tool-choice internal system directive */
    if (opts.tool_choice_mode == "required" || opts.tool_choice_mode == "any") {
        emit_internal_system(
            "tool-choice",
            "The system is invoked with `tool_choice=required`.\n"
            "You MUST call tools in the next message.");
    } else if (opts.tool_choice_mode == "none") {
        emit_internal_system(
            "tool-choice",
            "The system is invoked with `tool_choice=none`.\n"
            "You MUST NOT call any tools in the next message.");
    } else if (opts.tool_choice_mode == "named" && !opts.named_tool_choice.empty()) {
        emit_internal_system(
            "tool-choice",
            "The system is invoked with `tool_choice=required`.\n"
            "You MUST call tool `" + opts.named_tool_choice + "` in the next message.");
    }

    /* 5. Optional response-format internal system directive */
    if (opts.response_format_type == "json_object") {
        emit_internal_system(
            "response-format",
            "The system is invoked with `response_format=json_object`.\n"
            "Your response must be raw JSON data without markdown code blocks (```json) "
            "or any additional formatting.");
    } else if (opts.response_format_type == "json_schema" &&
               !opts.response_json_schema.is_null()) {
        const std::string schema_str = opts.response_json_schema.dump_sorted_compact();
        emit_internal_system(
            "response-format",
            "The system is invoked with `response_format=json_schema`.\n"
            "Your response must be raw JSON data without markdown code blocks (```json) "
            "or any additional formatting.\n"
            "The JSON data must match the following schema:\n"
            "```json\n" + schema_str + "\n```");
    }

    /* 6. Generation prompt stub (3-token `<|open|>{think|response}<|sep|>` channel opener) */
    if (opts.add_generation_prompt) {
        open_tag("message", {{"role", "assistant"}});
        open_tag(thinking ? "think" : "response");
        out_prompt.stub_tokens = 3u;
    }

    /* 7. Provenance-preserving tokenization + exact media_token_offset tracking */
    out_prompt.token_ids.reserve(segs.size() * 4u);
    out_prompt.marked_tokens.reserve(segs.size() * 4u);

    size_t next_img_span = 0u;
    for (size_t si = 0u; si < segs.size(); ++si) {
        if (next_img_span < pending_image_spans.size() &&
            pending_image_spans[next_img_span].segment_index_of_first_pad == si) {
            const size_t img_i = pending_image_spans[next_img_span].image_index;
            const uint32_t tok_off = static_cast<uint32_t>(out_prompt.token_ids.size());
            out_prompt.abi_image_refs.push_back(
                out_prompt.prepared_images[img_i].to_abi_ref(tok_off));
            ++next_img_span;
        }
        const auto& seg = segs[si];
        if (seg.is_special) {
            out_prompt.token_ids.push_back(seg.special_token_id);
            out_prompt.marked_tokens.push_back(
                MarkedToken{seg.special_token_id, S16_TOK_FLAG_IS_SPECIAL});
        } else if (!seg.text.empty()) {
            const auto sub = tokenizer.encode_ordinary(seg.text);
            for (int32_t tid : sub) {
                out_prompt.token_ids.push_back(tid);
                out_prompt.marked_tokens.push_back(MarkedToken{tid, 0u});
            }
        }
    }

    const uint32_t raw_len = static_cast<uint32_t>(out_prompt.token_ids.size());
    out_prompt.reported_prompt_tokens =
        (raw_len > out_prompt.stub_tokens) ? (raw_len - out_prompt.stub_tokens) : 0u;
    return true;
}

bool parse_message_content(
    const JsonValue& content,
    ChatMessage& message,
    std::string* out_err)
{
    message.content.clear();
    message.parts.clear();
    message.tool_references.clear();
    if (content.is_null()) return true;
    if (content.is_string()) {
        message.content = content.as_string();
        return true;
    }
    auto json_output = [&]() {
        if (message.role != "tool") {
            if (out_err) *out_err = "Expected text or supported content blocks";
            return false;
        }
        // Arrays of objects, numbers etc. may be a JSON result rather than
        // content blocks. Preserve the entire value, including array boundaries.
        message.parts.clear();
        message.tool_references.clear();
        message.content = content.dump_compact();
        return true;
    };
    if (!content.is_array()) return json_output();
    if (message.role == "tool" && std::any_of(content.as_array().begin(), content.as_array().end(),
            [](const auto& value) { return !value.is_object(); })) return json_output();
    for (const auto& part : content.as_array()) {
        if (part.is_string()) {
            message.parts.push_back(ContentPart::text(part.as_string()));
            continue;
        }
        const auto& type = part.get_or_null("type").as_string();
        if (type == "redacted_thinking") {
            // Opaque data from a different provider is not model-visible.
            continue;
        } else if (type == "thinking" && message.role == "assistant") {
            message.reasoning_content.append(part.get_or_null("thinking").as_string());
        } else if (type == "tool_use" && message.role == "assistant") {
            XtmlToolCall call;
            call.id = part.get_or_null("id").as_string();
            call.name = part.get_or_null("name").as_string();
            call.arguments_obj = part.get_or_null("input");
            if (call.name.empty() || !call.arguments_obj.is_object()) {
                if (out_err) *out_err = "Invalid tool_use block";
                return false;
            }
            call.index_1based = static_cast<int32_t>(message.tool_calls.size() + 1u);
            message.tool_calls.push_back(std::move(call));
        } else if (type == "text" || type == "input_text" || type == "output_text") {
            const auto& text = part.get_or_null("text");
            if (!text.is_string()) return json_output();
            message.parts.push_back(ContentPart::text(text.as_string()));
        } else if (type == "image_url" || type == "input_image" || type == "image") {
            const auto& image = part.get_or_null("image_url");
            std::string url = image.is_string() ? image.as_string() : image.get_or_null("url").as_string();
            if (url.empty()) url = part.get_or_null("url").as_string();
            const auto& source = part.get_or_null("source");
            if (url.empty() && source.get_or_null("type").as_string() == "base64") {
                url = source.get_or_null("data").as_string();
            }
            if (url.empty()) {
                if (out_err) *out_err = "Image part missing base64 data";
                return false;
            }
            message.parts.push_back(ContentPart::image(std::move(url)));
        } else if (message.role == "tool" && type == "tool_reference") {
            const auto& name = part.get_or_null("tool_name");
            if (!name.is_string() || name.as_string().empty()) return json_output();
            message.tool_references.push_back(name.as_string());
            message.parts.push_back(ContentPart::text("Tool reference: " + name.as_string()));
        } else {
            return json_output();
        }
    }
    return true;
}

bool parse_openai_chat_messages(
    const JsonValue& messages_arr,
    std::vector<ChatMessage>& out_messages,
    std::string* out_err)
{
    out_messages.clear();
    if (!messages_arr.is_array()) {
        if (out_err) *out_err = "'messages' must be a JSON array";
        return false;
    }

    for (size_t i = 0u; i < messages_arr.size(); ++i) {
        const JsonValue& jm = messages_arr.as_array()[i];
        if (!jm.is_object()) {
            if (out_err) *out_err = "Message entry must be a JSON object";
            return false;
        }
        ChatMessage cm;
        cm.role = jm.get_or_null("role").as_string();
        if (cm.role == "developer") cm.role = "system";
        cm.name = jm.get_or_null("name").as_string();
        cm.tool_call_id = jm.get_or_null("tool_call_id").as_string();
        if (cm.tool_call_id.empty()) {
            cm.tool_call_id = jm.get_or_null("id").as_string();
        }
        cm.tool_name = jm.get_or_null("tool").as_string();

        const JsonValue& rc = jm.get_or_null("reasoning_content");
        if (rc.is_string()) {
            cm.reasoning_content = rc.as_string();
        } else if (jm.get_or_null("reasoning").is_string()) {
            cm.reasoning_content = jm.get_or_null("reasoning").as_string();
        }

        if (const JsonValue* dtools = jm.find("tools"); dtools && dtools->is_array()) {
            cm.dynamic_tools = *dtools;
        }

        cm.is_error = jm.get_or_null("is_error").as_bool();
        const auto& content = jm.get_or_null("content");
        if (cm.role == "user" && content.is_array()) {
            JsonValue::Array other;
            for (const auto& block : content.as_array()) {
                if (block.get_or_null("type").as_string() != "tool_result") {
                    other.push_back(block);
                    continue;
                }
                ChatMessage result;
                result.role = "tool";
                result.tool_call_id = block.get_or_null("tool_use_id").as_string();
                result.is_error = block.get_or_null("is_error").as_bool();
                if (!parse_message_content(block.get_or_null("content"), result, out_err)) return false;
                out_messages.push_back(std::move(result));
            }
            if (other.empty() && content.size()) continue;
            if (!parse_message_content(JsonValue(std::move(other)), cm, out_err)) return false;
        } else if (!parse_message_content(content, cm, out_err)) {
            return false;
        }

        const JsonValue& tcs = jm.get_or_null("tool_calls");
        if (tcs.is_array()) {
            for (size_t ti = 0u; ti < tcs.size(); ++ti) {
                const JsonValue& tc = tcs.as_array()[ti];
                XtmlToolCall xtc;
                xtc.id = tc.get_or_null("id").as_string();
                if (xtc.id.empty()) xtc.id = tc.get_or_null("call_id").as_string();
                xtc.index_1based = static_cast<int32_t>(cm.tool_calls.size() + 1u);
                const JsonValue& fn = tc.get_or_null("function");
                const JsonValue& src = fn.is_object() ? fn : tc;
                xtc.name = src.get_or_null("name").as_string();
                if (xtc.name.empty()) {
                    if (out_err) *out_err = "Assistant tool call missing function name";
                    return false;
                }
                const JsonValue& args = src.get_or_null("arguments");
                if (args.is_string()) {
                    xtc.arguments_json = args.as_string();
                } else if (args.is_object()) {
                    xtc.arguments_obj  = args;
                    xtc.arguments_json = args.dump_compact();
                } else if (!args.is_null()) {
                    if (out_err) *out_err = "Assistant arguments must be an object or JSON string";
                    return false;
                }
                cm.tool_calls.push_back(std::move(xtc));
            }
        }

        out_messages.push_back(std::move(cm));
    }
    return true;
}

/* ============================================================================
 * 4. Incremental Token-by-Token XTML Streaming State Machine
 * ============================================================================ */

XtmlStreamParser::XtmlStreamParser(
    const TiktokenTokenizer& tokenizer,
    bool prompt_opened_think,
    std::string call_id_prefix,
    const XtmlEncodeOptions* opts)
    : tokenizer_(tokenizer),
      specials_(tokenizer.specials()),
      call_id_prefix_(std::move(call_id_prefix)),
      channel_(prompt_opened_think ? Channel::kThink : Channel::kResponse),
      has_entered_response_(!prompt_opened_think)
{
    if (!opts) return;
    enforce_http_policy_ = true;
    suppress_tools_ = opts->tool_choice_mode == "none";
    parallel_tools_ = opts->parallel_tool_calls;
    force_tools_ = opts->tool_choice_mode == "required" || opts->tool_choice_mode == "any" ||
                   opts->tool_choice_mode == "named";
    if (opts->tool_choice_mode == "named") required_name_ = opts->named_tool_choice;
    const auto tools = normalize_tools_for_declare(opts->tools);
    for (const auto& tool : tools.as_array()) {
        const auto& fn = tool.contains("function") ? tool.get_or_null("function") : tool;
        const auto& name = fn.get_or_null("name").as_string();
        if (name.empty()) continue;
        const auto& schema = fn.get_or_null("parameters");
        tool_schemas_.emplace(name, force_tools_ && !schema.is_null() ? schema : JsonValue::make_object());
    }
    if (!force_tools_ && tool_schemas_.empty()) suppress_tools_ = true;
}

void XtmlStreamParser::emit_text(std::string_view bytes, bool flush, XtmlStreamStepOutput& out) {
    if (channel_ != Channel::kThink && channel_ != Channel::kResponse) return;
    const bool thinking = channel_ == Channel::kThink;
    auto& decoder = thinking ? think_utf8_ : resp_utf8_;
    auto& full = thinking ? full_reasoning_ : full_content_;
    auto& delta = thinking ? out.reasoning_delta : out.content_delta;
    const auto ready = flush ? decoder.flush_final() : decoder.push_bytes(bytes);
    const size_t prior = delta.size();
    if (!enforce_http_policy_) {
        delta.append(ready);
    } else {
        // With an HTTP policy even ordinary BPE spellings of reserved markers
        // must stay off the wire. They never change channels or create calls.
        // Hold only a possible marker prefix, including across token boundaries.
        static constexpr std::string_view markers[] = {
            "<|open|>", "<|close|>", "<|sep|>", "<|end_of_msg|>",
            "<|media_begin|>", "<|media_content|>", "<|media_pad|>", "<|media_end|>"
        };
        for (char c : ready) {
            if (marker_prefix_.empty() && c != '<') {
                delta.push_back(c);
                continue;
            }
            marker_prefix_.push_back(c);
            bool prefix = false;
            for (auto marker : markers) {
                if (marker.starts_with(marker_prefix_)) {
                    prefix = true;
                    if (marker.size() == marker_prefix_.size()) marker_prefix_.clear();
                    break;
                }
            }
            if (!prefix) {
                delta.append(marker_prefix_, 0, marker_prefix_.size() - (c == '<' ? 1u : 0u));
                marker_prefix_ = c == '<' ? "<" : "";
            }
        }
        if (flush) {
            delta.append(marker_prefix_);
            marker_prefix_.clear();
        }
    }
    full.append(delta, prior);
}

void XtmlStreamParser::append_argument_fragment(std::string_view fragment, XtmlStreamStepOutput& out) {
    auto& call = active_call_;
    if (call.suppressed || fragment.empty()) return;
    call.json_accum.append(fragment);
    if (!force_tools_) {
        out.tool_deltas.push_back({call.tool_index, call.xtml_index_1b, false, false,
                                   call.id, {}, std::string(fragment)});
    }
}

void XtmlStreamParser::abort_call() {
    if (has_active_call_ && !active_call_.suppressed) tool_violation_ = true;
    has_active_call_ = false;
    channel_ = Channel::kTools;
}

void XtmlStreamParser::end_call(XtmlStreamStepOutput& out) {
    auto& call = active_call_;
    has_active_call_ = false;
    channel_ = Channel::kTools;
    if (call.suppressed) return;
    call.json_accum.push_back('}');
    JsonValue obj;
    if (!JsonValue::parse(call.json_accum, obj) || !obj.is_object() || obj.size() != call.arg_count) {
        tool_violation_ = true;
        return;
    }
    if (force_tools_) {
        // Validate a complete forced call before sending any executable arguments.
        // An invalid call cannot be retracted once an SSE client has received it.
        JsonSchemaGrammar grammar;
        const auto schema = tool_schemas_.find(call.name);
        if (schema == tool_schemas_.end() || !JsonSchemaGrammar::compile(schema->second, grammar) ||
            !grammar.validate_document(call.json_accum)) {
            tool_violation_ = true;
            return;
        }
        out.tool_deltas.push_back({call.tool_index, call.xtml_index_1b, true, false,
                                   call.id, call.name, "{"});
        if (call.json_accum.size() > 2u) {
            out.tool_deltas.push_back({call.tool_index, call.xtml_index_1b, false, false,
                                       call.id, {}, call.json_accum.substr(1u, call.json_accum.size() - 2u)});
        }
    }
    out.tool_deltas.push_back({call.tool_index, call.xtml_index_1b, false, true, call.id, {}, "}"});
    completed_calls_.push_back({std::move(call.id), std::move(call.name), std::move(call.json_accum),
                                std::move(obj), call.xtml_index_1b});
}

void XtmlStreamParser::emit_ordinary_bytes(std::string_view bytes, XtmlStreamStepOutput& out) {
    if (bytes.empty()) return;
    if (!has_active_call_) {
        emit_text(bytes, false, out);
        return;
    }
    if (active_call_.suppressed) return;
    if (channel_ == Channel::kInArgument && active_arg_type_ == "string") {
        std::string escaped;
        JsonValue::append_escaped_string(arg_utf8_.push_bytes(bytes), escaped, false, false);
        append_argument_fragment(escaped, out);
    } else if (channel_ == Channel::kInArgument || channel_ == Channel::kInRawJsonBlock) {
        non_string_arg_buf_.append(bytes);
    } else if (!trim_ascii(bytes).empty()) {
        // Never silently convert unframed argument bytes to an empty call.
        abort_call();
    }
}

void XtmlStreamParser::handle_completed_open_tag(std::string_view header, XtmlStreamStepOutput& out) {
    std::string tag;
    std::vector<std::pair<std::string, std::string>> attrs;
    if (!parse_xtml_tag_header(header, tag, attrs)) {
        if (has_active_call_) abort_call();
        if (tag == "call" && !suppress_tools_) tool_violation_ = true;
        return;
    }

    if (has_active_call_) {
        if (channel_ != Channel::kInCall || active_call_.raw_json) {
            abort_call();
            return;
        }
        non_string_arg_buf_.clear();
        if (tag == "json" && active_call_.arg_count == 0u) {
            active_call_.raw_json = true;
            channel_ = Channel::kInRawJsonBlock;
            return;
        }
        if (tag != "argument" || std::none_of(attrs.begin(), attrs.end(),
                [](const auto& attribute) { return attribute.first == "key"; })) {
            abort_call();
            return;
        }
        active_arg_type_ = find_attr(attrs, "type", "string");
        arg_utf8_.clear();
        channel_ = Channel::kInArgument;
        std::string prefix = active_call_.arg_count++ ? ", " : "";
        JsonValue::append_escaped_string(find_attr(attrs, "key"), prefix);
        prefix.append(": ");
        if (active_arg_type_ == "string") prefix.push_back('"');
        append_argument_fragment(prefix, out);
        return;
    }

    if (tag == "think") {
        channel_ = Channel::kThink;
    } else if (tag == "response") {
        out.exited_think_channel = channel_ == Channel::kThink;
        channel_ = Channel::kResponse;
        out.entered_response_channel = !has_entered_response_;
        has_entered_response_ = true;
    } else if (tag == "tools") {
        out.exited_think_channel = channel_ == Channel::kThink;
        channel_ = Channel::kTools;
    } else if (tag == "call" && channel_ == Channel::kTools) {
        has_active_call_ = true;
        channel_ = Channel::kInCall;
        active_call_ = InFlightCall{};
        auto& call = active_call_;
        call.suppressed = suppress_tools_ || (!parallel_tools_ && !completed_calls_.empty());
        if (call.suppressed) return;
        call.name = find_attr(attrs, "tool");
        if (call.name.empty() || (!required_name_.empty() && call.name != required_name_) ||
            (enforce_http_policy_ && !tool_schemas_.contains(call.name))) {
            tool_violation_ = true;
            call.suppressed = true;
            return;
        }
        call.tool_index = completed_calls_.size();
        call.xtml_index_1b = static_cast<int32_t>(call.tool_index + 1u);
        call.id = call_id_prefix_ + std::to_string(call.xtml_index_1b);
        call.json_accum = "{";
        if (!force_tools_) {
            out.tool_deltas.push_back({call.tool_index, call.xtml_index_1b, true, false,
                                       call.id, call.name, "{"});
        }
    }
}

void XtmlStreamParser::handle_completed_close_tag(std::string_view raw_tag, XtmlStreamStepOutput& out) {
    const auto tag = trim_ascii(raw_tag);
    if (has_active_call_) {
        if (tag == "call" && channel_ == Channel::kInCall) {
            end_call(out);
            return;
        }
        if (tag == "argument" && channel_ == Channel::kInArgument) {
            if (!active_call_.suppressed) {
                if (active_arg_type_ == "string") {
                    std::string tail;
                    JsonValue::append_escaped_string(arg_utf8_.flush_final(), tail, false, false);
                    tail.push_back('"');
                    append_argument_fragment(tail, out);
                } else {
                    JsonValue value;
                    if (!JsonValue::parse(non_string_arg_buf_, value)) {
                        abort_call();
                        return;
                    }
                    append_argument_fragment(trim_ascii(non_string_arg_buf_), out);
                }
            }
            channel_ = Channel::kInCall;
            return;
        }
        if (tag == "json" && channel_ == Channel::kInRawJsonBlock) {
            if (!active_call_.suppressed) {
                JsonValue value;
                const auto raw = trim_ascii(non_string_arg_buf_);
                if (!JsonValue::parse(raw, value) || !value.is_object()) {
                    abort_call();
                    return;
                }
                active_call_.arg_count = static_cast<uint32_t>(value.size());
                append_argument_fragment(raw.substr(1u, raw.size() - 2u), out);
            }
            channel_ = Channel::kInCall;
            return;
        }
        abort_call();
    }
    if (tag == "think" && channel_ == Channel::kThink) {
        out.exited_think_channel = true;
        channel_ = Channel::kBetweenChannels;
    } else if (tag == "response" || tag == "tools") {
        channel_ = Channel::kBetweenChannels;
    } else if (tag == "message") {
        channel_ = Channel::kDone;
        out.reached_message_end = true;
    }
}

XtmlStreamStepOutput XtmlStreamParser::push_token(int32_t token_id, uint32_t token_flags) {
    XtmlStreamStepOutput out{};
    if (channel_ == Channel::kDone) return out;
    if ((token_flags & S16_TOK_FLAG_IS_SPECIAL) != 0u) {
        if (token_id == specials_.eos || token_id == specials_.legacy_eos) {
            out = finish();
            out.reached_message_end = true;
            return out;
        }
        if (token_id == specials_.xtml_open || token_id == specials_.xtml_close) {
            emit_text({}, true, out);
            if (tag_mode_ == TagReadMode::kCloseTag) {
                // Some checkpoints omit the separator between adjacent tags.
                handle_completed_close_tag(tag_buf_, out);
            }
            tag_mode_ = token_id == specials_.xtml_open ? TagReadMode::kOpenTag : TagReadMode::kCloseTag;
            tag_buf_.clear();
            return out;
        }
        if (token_id == specials_.xtml_sep) {
            if (tag_mode_ == TagReadMode::kOpenTag) handle_completed_open_tag(tag_buf_, out);
            if (tag_mode_ == TagReadMode::kCloseTag) handle_completed_close_tag(tag_buf_, out);
            tag_mode_ = TagReadMode::kNone;
            tag_buf_.clear();
            return out;
        }
        if (specials_.is_control_or_special_id(token_id)) return out;
    }
    // Unmarked IDs cannot induce a structural transition.
    if (enforce_http_policy_ && specials_.is_control_or_special_id(token_id)) return out;
    const auto bytes = tokenizer_.token_bytes(token_id);
    if (tag_mode_ != TagReadMode::kNone) tag_buf_.append(bytes);
    else emit_ordinary_bytes(bytes, out);
    return out;
}

XtmlStreamStepOutput XtmlStreamParser::finish() {
    XtmlStreamStepOutput out{};
    emit_text({}, true, out);
    if (has_active_call_) abort_call();
    tag_mode_ = TagReadMode::kNone;
    tag_buf_.clear();
    channel_ = Channel::kDone;
    return out;
}

} // namespace s16::front
