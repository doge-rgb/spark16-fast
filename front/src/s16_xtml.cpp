#include "s16_xtml.hpp"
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
void parse_xtml_tag_header(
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
        if (i >= header.size() || header[i] != '=' || i == k_start) {
            break;
        }
        std::string key(header.substr(k_start, i - k_start));
        ++i; /* '=' */
        if (i >= header.size() || header[i] != '"') {
            break;
        }
        ++i; /* opening '"' */
        const size_t v_start = i;
        while (i < header.size() && header[i] != '"') {
            ++i;
        }
        std::string val = unescape_xtml_attr(header.substr(v_start, i - v_start));
        if (i < header.size() && header[i] == '"') {
            ++i;
        }
        out_attrs.emplace_back(std::move(key), std::move(val));
    }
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

/* Normalizes OpenAI `{type:"function", function:{...}}` array to Kimi `[fn_spec, ...]` */
JsonValue unwrap_tools_for_declare(const JsonValue& tools) {
    if (!tools.is_array()) return tools;
    JsonValue::Array out;
    out.reserve(tools.size());
    for (const auto& item : tools.as_array()) {
        if (item.is_object()) {
            const JsonValue* fn = item.find("function");
            const JsonValue* tp = item.find("type");
            if (fn && fn->is_object() && (!tp || tp->as_string() == "function")) {
                out.push_back(*fn);
                continue;
            }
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

void ThinkLruCache::put_locked(const std::string& key, const std::string& reasoning) {
    if (key.empty() || max_entries_ == 0u) return;
    auto it = map_.find(key);
    if (it != map_.end()) {
        it->second->second = reasoning;
        lru_list_.splice(lru_list_.begin(), lru_list_, it->second);
        return;
    }
    if (lru_list_.size() >= max_entries_) {
        const std::string& victim = lru_list_.back().first;
        map_.erase(victim);
        lru_list_.pop_back();
    }
    lru_list_.emplace_front(key, reasoning);
    map_[lru_list_.front().first] = lru_list_.begin();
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
    const std::string rc(reasoning_content);

    std::lock_guard<std::mutex> lk(mu_);
    put_locked(k1, rc);
    if (!k2.empty()) {
        put_locked(k2, rc);
    }
    stores_.fetch_add(1u, std::memory_order_relaxed);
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
    if (get_locked(k1, out_reasoning)) {
        hits_.fetch_add(1u, std::memory_order_relaxed);
        return true;
    }
    if (!k2.empty() && get_locked(k2, out_reasoning)) {
        hits_.fetch_add(1u, std::memory_order_relaxed);
        return true;
    }
    return false;
}

size_t ThinkLruCache::size() const {
    std::lock_guard<std::mutex> lk(mu_);
    return lru_list_.size();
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
    const std::string effort = normalize_thinking_effort(opts.thinking_effort, thinking);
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
        std::string hdr(tag);
        for (const auto& kv : attrs) {
            hdr.push_back(' ');
            hdr.append(kv.first);
            hdr.append("=\"");
            hdr.append(escape_xtml_attr(kv.second));
            hdr.push_back('"');
        }
        push_ordinary(hdr);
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
        const JsonValue unwrapped = unwrap_tools_for_declare(tools_val);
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
            } else {
                if (m.name.empty()) {
                    open_tag("message", {{"role", "system"}});
                } else {
                    open_tag("message", {{"role", "system"}, {"name", m.name}});
                }
                if (!emit_content(m)) return false;
                close_tag("message");
                end_of_msg();
            }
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
                    const int32_t idx_1b =
                        (tc.index_1based > 0) ? tc.index_1based : static_cast<int32_t>(ci + 1u);
                    open_tag("call", {{"tool", tc.name}, {"index", std::to_string(idx_1b)}});

                    if (tc.arguments_obj.is_object()) {
                        for (const auto& kv : tc.arguments_obj.as_object()) {
                            const char* atype = kv.second.xtml_type_name();
                            open_tag("argument", {{"key", kv.first}, {"type", atype}});
                            if (kv.second.is_string()) {
                                /* String argument body is RAW UNQUOTED text! */
                                push_ordinary(kv.second.as_string());
                            } else {
                                /* Non-string argument body is JSON literal! */
                                push_ordinary(kv.second.dump_compact());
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
            if (!emit_content(m)) return false;
            close_tag("message");
            end_of_msg();
        } else {
            if (out_err) *out_err = "Unsupported XTML message role: " + m.role;
            return false;
        }
    }

    /* 4. Optional tool-choice internal system directive */
    if (opts.tool_choice_mode == "required") {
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

        const JsonValue& content = jm.get_or_null("content");
        if (content.is_string()) {
            cm.content = content.as_string();
        } else if (content.is_array()) {
            for (const auto& part : content.as_array()) {
                if (part.is_string()) {
                    cm.parts.push_back(ContentPart::text(part.as_string()));
                } else if (part.is_object()) {
                    const std::string ptype = part.get_or_null("type").as_string();
                    if (ptype == "text" || ptype == "input_text" || ptype == "output_text") {
                        cm.parts.push_back(
                            ContentPart::text(part.get_or_null("text").as_string()));
                    } else if (ptype == "image_url" || ptype == "input_image" || ptype == "image") {
                        const JsonValue& iu = part.get_or_null("image_url");
                        std::string url;
                        if (iu.is_string()) {
                            url = iu.as_string();
                        } else if (iu.is_object()) {
                            url = iu.get_or_null("url").as_string();
                        } else if (part.get_or_null("url").is_string()) {
                            url = part.get_or_null("url").as_string();
                        }
                        if (url.empty()) {
                            if (out_err) *out_err = "image_url part missing base64 data URI";
                            return false;
                        }
                        cm.parts.push_back(ContentPart::image(std::move(url)));
                    }
                }
            }
        }

        const JsonValue& tcs = jm.get_or_null("tool_calls");
        if (tcs.is_array()) {
            for (size_t ti = 0u; ti < tcs.size(); ++ti) {
                const JsonValue& tc = tcs.as_array()[ti];
                if (!tc.is_object()) continue;
                XtmlToolCall xtc;
                xtc.id = tc.get_or_null("id").as_string();
                xtc.index_1based = static_cast<int32_t>(ti + 1u);
                const JsonValue& fn = tc.get_or_null("function");
                const JsonValue& src = fn.is_object() ? fn : tc;
                xtc.name = src.get_or_null("name").as_string();
                const JsonValue& args = src.get_or_null("arguments");
                if (args.is_string()) {
                    xtc.arguments_json = args.as_string();
                } else if (args.is_object()) {
                    xtc.arguments_obj  = args;
                    xtc.arguments_json = args.dump_compact();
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
    std::string call_id_prefix)
    : tokenizer_(tokenizer),
      specials_(tokenizer.specials()),
      call_id_prefix_(std::move(call_id_prefix)),
      channel_(prompt_opened_think ? Channel::kThink : Channel::kResponse),
      has_entered_response_(!prompt_opened_think)
{}

void XtmlStreamParser::emit_ordinary_bytes(
    std::string_view bytes,
    XtmlStreamStepOutput& out)
{
    if (bytes.empty()) return;

    switch (channel_) {
        case Channel::kThink: {
            const std::string ready = think_utf8_.push_bytes(bytes);
            if (!ready.empty()) {
                out.reasoning_delta.append(ready);
                full_reasoning_.append(ready);
            }
            return;
        }
        case Channel::kResponse: {
            const std::string ready = resp_utf8_.push_bytes(bytes);
            if (!ready.empty()) {
                out.content_delta.append(ready);
                full_content_.append(ready);
            }
            return;
        }
        case Channel::kInArgument: {
            if (!has_active_call_ || active_call_.skip_nameless) return;
            if (active_arg_type_ == "string") {
                /* Live incremental JSON string escaping without buffering full value! */
                const std::string ready = arg_utf8_.push_bytes(bytes);
                if (!ready.empty()) {
                    std::string escaped;
                    JsonValue::append_escaped_string(ready, escaped, false, false);
                    active_call_.json_accum.append(escaped);
                    ToolCallStreamDelta d;
                    d.tool_index      = active_call_.tool_index;
                    d.xtml_index_1b   = active_call_.xtml_index_1b;
                    d.call_id         = active_call_.id;
                    d.arguments_delta = std::move(escaped);
                    out.tool_deltas.push_back(std::move(d));
                }
            } else {
                /* Non-string JSON literal waits for `<|close|>argument<|sep|>` validation */
                non_string_arg_buf_.append(bytes);
            }
            return;
        }
        case Channel::kInRawJsonBlock: {
            if (has_active_call_ && !active_call_.skip_nameless) {
                non_string_arg_buf_.append(bytes);
            }
            return;
        }
        default:
            /* Whitespace between structural XTML tags is ignored */
            return;
    }
}

void XtmlStreamParser::handle_completed_open_tag(
    std::string_view header,
    XtmlStreamStepOutput& out)
{
    std::string tag;
    std::vector<std::pair<std::string, std::string>> attrs;
    parse_xtml_tag_header(header, tag, attrs);

    if (tag == "think") {
        channel_ = Channel::kThink;
        return;
    }

    if (tag == "response") {
        if (channel_ == Channel::kThink) {
            out.exited_think_channel = true;
        }
        channel_ = Channel::kResponse;
        if (!has_entered_response_) {
            has_entered_response_ = true;
            out.entered_response_channel = true;
        }
        return;
    }

    if (tag == "tools") {
        if (channel_ == Channel::kThink) {
            out.exited_think_channel = true;
        }
        channel_ = Channel::kTools;
        return;
    }

    if (tag == "call" && (channel_ == Channel::kTools || channel_ == Channel::kInCall)) {
        const std::string tool_name = find_attr(attrs, "tool");
        const std::string idx_str   = find_attr(attrs, "index", "1");
        int32_t idx_1b = static_cast<int32_t>(std::strtol(idx_str.c_str(), nullptr, 10));
        if (idx_1b <= 0) idx_1b = static_cast<int32_t>(next_tool_idx_ + 1u);

        active_call_ = InFlightCall{};
        active_call_.xtml_index_1b = idx_1b;
        if (tool_name.empty()) {
            /* Nameless tool call skipped cleanly like SGLang KimiK3Detector */
            active_call_.skip_nameless = true;
            has_active_call_ = true;
            channel_ = Channel::kInCall;
            return;
        }

        const size_t tidx = next_tool_idx_++;
        active_call_.tool_index = tidx;
        active_call_.id         = call_id_prefix_ + std::to_string(tidx + 1u);
        active_call_.name       = tool_name;
        active_call_.json_accum = "{";
        active_call_.arg_count  = 0u;
        has_active_call_        = true;
        channel_                = Channel::kInCall;

        ToolCallStreamDelta d;
        d.tool_index      = tidx;
        d.xtml_index_1b   = idx_1b;
        d.is_call_start   = true;
        d.call_id         = active_call_.id;
        d.name            = active_call_.name;
        d.arguments_delta = "{";
        out.tool_deltas.push_back(std::move(d));
        return;
    }

    if (tag == "argument" && channel_ == Channel::kInCall && has_active_call_) {
        active_arg_key_  = find_attr(attrs, "key");
        active_arg_type_ = find_attr(attrs, "type", "string");
        arg_utf8_.clear();
        non_string_arg_buf_.clear();
        channel_ = Channel::kInArgument;

        if (!active_call_.skip_nameless) {
            std::string prefix = (active_call_.arg_count > 0u) ? ", " : "";
            JsonValue::append_escaped_string(active_arg_key_, prefix, true, false);
            prefix.append(": ");
            if (active_arg_type_ == "string") {
                prefix.push_back('"');
            }
            ++active_call_.arg_count;
            active_call_.json_accum.append(prefix);

            ToolCallStreamDelta d;
            d.tool_index      = active_call_.tool_index;
            d.xtml_index_1b   = active_call_.xtml_index_1b;
            d.call_id         = active_call_.id;
            d.arguments_delta = std::move(prefix);
            out.tool_deltas.push_back(std::move(d));
        }
        return;
    }

    if (tag == "json" && channel_ == Channel::kInCall && has_active_call_) {
        non_string_arg_buf_.clear();
        channel_ = Channel::kInRawJsonBlock;
        return;
    }
}

void XtmlStreamParser::handle_completed_close_tag(
    std::string_view raw_tag_name,
    XtmlStreamStepOutput& out)
{
    const std::string_view tag = trim_ascii(raw_tag_name);

    if (tag == "think") {
        if (channel_ == Channel::kThink) {
            const std::string tail = think_utf8_.flush_final();
            if (!tail.empty()) {
                out.reasoning_delta.append(tail);
                full_reasoning_.append(tail);
            }
            out.exited_think_channel = true;
            channel_ = Channel::kBetweenChannels;
        }
        return;
    }

    if (tag == "response") {
        /* Note: If prompt opened `<|open|>think<|sep|>` and model skipped `<think>` directly into
         * reply followed by `<|close|>response<|sep|>`, reclassify skipped-think reply cleanly
         * when nothing entered response yet, or close response channel normally. */
        if (channel_ == Channel::kResponse) {
            const std::string tail = resp_utf8_.flush_final();
            if (!tail.empty()) {
                out.content_delta.append(tail);
                full_content_.append(tail);
            }
            channel_ = Channel::kBetweenChannels;
        } else if (channel_ == Channel::kThink && !has_entered_response_) {
            const std::string tail = think_utf8_.flush_final();
            if (!tail.empty()) {
                out.reasoning_delta.append(tail);
                full_reasoning_.append(tail);
            }
            has_entered_response_ = true;
            channel_ = Channel::kBetweenChannels;
        }
        return;
    }

    if (tag == "argument" && channel_ == Channel::kInArgument && has_active_call_) {
        if (!active_call_.skip_nameless) {
            std::string frag;
            if (active_arg_type_ == "string") {
                const std::string tail = arg_utf8_.flush_final();
                if (!tail.empty()) {
                    JsonValue::append_escaped_string(tail, frag, false, false);
                }
                frag.push_back('"');
            } else {
                JsonValue parsed;
                if (JsonValue::parse(non_string_arg_buf_, parsed)) {
                    frag = parsed.dump_compact();
                } else {
                    /* Malformed non-string JSON literal safely falls back to quoted string */
                    JsonValue::append_escaped_string(non_string_arg_buf_, frag, true, false);
                }
            }
            active_call_.json_accum.append(frag);
            ToolCallStreamDelta d;
            d.tool_index      = active_call_.tool_index;
            d.xtml_index_1b   = active_call_.xtml_index_1b;
            d.call_id         = active_call_.id;
            d.arguments_delta = std::move(frag);
            out.tool_deltas.push_back(std::move(d));
        }
        non_string_arg_buf_.clear();
        channel_ = Channel::kInCall;
        return;
    }

    if (tag == "json" && channel_ == Channel::kInRawJsonBlock && has_active_call_) {
        if (!active_call_.skip_nameless) {
            JsonValue parsed;
            if (JsonValue::parse(non_string_arg_buf_, parsed) && parsed.is_object()) {
                /* Active call already emitted "{", so append body inside braces */
                const std::string dumped = parsed.dump_compact();
                if (dumped.size() >= 2u) {
                    const std::string inner = dumped.substr(1u, dumped.size() - 2u);
                    if (!inner.empty()) {
                        active_call_.json_accum.append(inner);
                        ToolCallStreamDelta d;
                        d.tool_index      = active_call_.tool_index;
                        d.xtml_index_1b   = active_call_.xtml_index_1b;
                        d.call_id         = active_call_.id;
                        d.arguments_delta = inner;
                        out.tool_deltas.push_back(std::move(d));
                    }
                }
            }
        }
        non_string_arg_buf_.clear();
        channel_ = Channel::kInCall;
        return;
    }

    if (tag == "call" && (channel_ == Channel::kInCall || channel_ == Channel::kInArgument)) {
        if (has_active_call_ && !active_call_.skip_nameless) {
            active_call_.json_accum.push_back('}');

            ToolCallStreamDelta d;
            d.tool_index      = active_call_.tool_index;
            d.xtml_index_1b   = active_call_.xtml_index_1b;
            d.is_call_end     = true;
            d.call_id         = active_call_.id;
            d.arguments_delta = "}";
            out.tool_deltas.push_back(std::move(d));

            XtmlToolCall finalized;
            finalized.id             = std::move(active_call_.id);
            finalized.name           = std::move(active_call_.name);
            finalized.arguments_json = std::move(active_call_.json_accum);
            finalized.index_1based   = active_call_.xtml_index_1b;
            JsonValue::parse(finalized.arguments_json, finalized.arguments_obj);
            completed_calls_.push_back(std::move(finalized));
        }
        has_active_call_ = false;
        channel_ = Channel::kTools;
        return;
    }

    if (tag == "tools") {
        has_active_call_ = false;
        channel_ = Channel::kBetweenChannels;
        return;
    }

    if (tag == "message") {
        channel_ = Channel::kDone;
        out.reached_message_end = true;
        return;
    }
}

XtmlStreamStepOutput XtmlStreamParser::push_token(int32_t token_id, uint32_t token_flags) {
    XtmlStreamStepOutput out{};
    if (channel_ == Channel::kDone) {
        return out;
    }

    const bool is_special = (token_flags & S16_TOK_FLAG_IS_SPECIAL) != 0u;

    /* Provenance-verified XTML control token checks */
    if (is_special) {
        if (token_id == specials_.eos || token_id == specials_.legacy_eos) {
            out = finish();
            out.reached_message_end = true;
            channel_ = Channel::kDone;
            return out;
        }
        if (token_id == specials_.xtml_open) {
            /* Recover if a prior close tag (e.g. `<|close|>think`) omitted `<|sep|>` */
            if (tag_mode_ == TagReadMode::kCloseTag) {
                const std::string prev_tag = std::move(tag_buf_);
                tag_buf_.clear();
                handle_completed_close_tag(prev_tag, out);
            }
            tag_mode_ = TagReadMode::kOpenTag;
            tag_buf_.clear();
            return out;
        }
        if (token_id == specials_.xtml_close) {
            tag_mode_ = TagReadMode::kCloseTag;
            tag_buf_.clear();
            return out;
        }
        if (token_id == specials_.xtml_sep) {
            if (tag_mode_ == TagReadMode::kOpenTag) {
                const std::string hdr = std::move(tag_buf_);
                tag_buf_.clear();
                tag_mode_ = TagReadMode::kNone;
                handle_completed_open_tag(hdr, out);
                return out;
            }
            if (tag_mode_ == TagReadMode::kCloseTag) {
                const std::string cname = std::move(tag_buf_);
                tag_buf_.clear();
                tag_mode_ = TagReadMode::kNone;
                handle_completed_close_tag(cname, out);
                return out;
            }
            /* Stray <|sep|> outside a tag header is ignored */
            return out;
        }
        if (specials_.is_control_or_special_id(token_id)) {
            /* Other control tokens (e.g. PAD/BOS) emit no text */
            return out;
        }
    }

    /* Non-special token (or forged special ID lacking S16_TOK_FLAG_IS_SPECIAL provenance!) */
    const std::string_view raw_bytes = tokenizer_.token_bytes(token_id);
    if (tag_mode_ != TagReadMode::kNone) {
        tag_buf_.append(raw_bytes);
        return out;
    }

    emit_ordinary_bytes(raw_bytes, out);
    return out;
}

XtmlStreamStepOutput XtmlStreamParser::finish() {
    XtmlStreamStepOutput out{};
    const std::string t_tail = think_utf8_.flush_final();
    if (!t_tail.empty() && channel_ == Channel::kThink) {
        out.reasoning_delta.append(t_tail);
        full_reasoning_.append(t_tail);
    }
    const std::string r_tail = resp_utf8_.flush_final();
    if (!r_tail.empty() && channel_ == Channel::kResponse) {
        out.content_delta.append(r_tail);
        full_content_.append(r_tail);
    }
    /* Any unclosed active_call_ is deliberately NOT pushed to completed_calls_ */
    has_active_call_ = false;
    tag_mode_ = TagReadMode::kNone;
    tag_buf_.clear();
    return out;
}

} // namespace s16::front
