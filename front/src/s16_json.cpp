#include "s16_json.hpp"

#include <algorithm>
#include <cerrno>
#include <cmath>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <limits>

namespace s16::front {

namespace {

constexpr uint32_t kMaxJsonNestingDepth = 256u;

inline bool is_json_ws(char c) noexcept {
    return c == ' ' || c == '\t' || c == '\n' || c == '\r';
}

inline void encode_utf8_codepoint(uint32_t cp, std::string& out) {
    if (cp <= 0x7Fu) {
        out.push_back(static_cast<char>(cp));
    } else if (cp <= 0x7FFu) {
        out.push_back(static_cast<char>(0xC0u | (cp >> 6u)));
        out.push_back(static_cast<char>(0x80u | (cp & 0x3Fu)));
    } else if (cp <= 0xFFFFu) {
        out.push_back(static_cast<char>(0xE0u | (cp >> 12u)));
        out.push_back(static_cast<char>(0x80u | ((cp >> 6u) & 0x3Fu)));
        out.push_back(static_cast<char>(0x80u | (cp & 0x3Fu)));
    } else if (cp <= 0x10FFFFu) {
        out.push_back(static_cast<char>(0xF0u | (cp >> 18u)));
        out.push_back(static_cast<char>(0x80u | ((cp >> 12u) & 0x3Fu)));
        out.push_back(static_cast<char>(0x80u | ((cp >> 6u) & 0x3Fu)));
        out.push_back(static_cast<char>(0x80u | (cp & 0x3Fu)));
    }
}

inline int hex_digit(char c) noexcept {
    if (c >= '0' && c <= '9') return c - '0';
    if (c >= 'a' && c <= 'f') return c - 'a' + 10;
    if (c >= 'A' && c <= 'F') return c - 'A' + 10;
    return -1;
}

/* Validates a single UTF-8 sequence starting at sv[pos], advancing pos and returning codepoint */
bool decode_utf8_char(std::string_view sv, size_t& pos, uint32_t& out_cp) noexcept {
    if (pos >= sv.size()) return false;
    const uint8_t b0 = static_cast<uint8_t>(sv[pos]);
    if (b0 < 0x80u) {
        out_cp = b0;
        ++pos;
        return true;
    }
    if ((b0 & 0xE0u) == 0xC0u) {
        if (pos + 2u > sv.size()) return false;
        const uint8_t b1 = static_cast<uint8_t>(sv[pos + 1u]);
        if ((b1 & 0xC0u) != 0x80u) return false;
        out_cp = ((static_cast<uint32_t>(b0 & 0x1Fu) << 6u) |
                   static_cast<uint32_t>(b1 & 0x3Fu));
        if (out_cp < 0x80u) return false; /* overlong */
        pos += 2u;
        return true;
    }
    if ((b0 & 0xF0u) == 0xE0u) {
        if (pos + 3u > sv.size()) return false;
        const uint8_t b1 = static_cast<uint8_t>(sv[pos + 1u]);
        const uint8_t b2 = static_cast<uint8_t>(sv[pos + 2u]);
        if ((b1 & 0xC0u) != 0x80u || (b2 & 0xC0u) != 0x80u) return false;
        out_cp = ((static_cast<uint32_t>(b0 & 0x0Fu) << 12u) |
                  (static_cast<uint32_t>(b1 & 0x3Fu) << 6u) |
                   static_cast<uint32_t>(b2 & 0x3Fu));
        if (out_cp < 0x800u || (out_cp >= 0xD800u && out_cp <= 0xDFFFu)) return false;
        pos += 3u;
        return true;
    }
    if ((b0 & 0xF8u) == 0xF0u) {
        if (pos + 4u > sv.size()) return false;
        const uint8_t b1 = static_cast<uint8_t>(sv[pos + 1u]);
        const uint8_t b2 = static_cast<uint8_t>(sv[pos + 2u]);
        const uint8_t b3 = static_cast<uint8_t>(sv[pos + 3u]);
        if ((b1 & 0xC0u) != 0x80u || (b2 & 0xC0u) != 0x80u || (b3 & 0xC0u) != 0x80u) {
            return false;
        }
        out_cp = ((static_cast<uint32_t>(b0 & 0x07u) << 18u) |
                  (static_cast<uint32_t>(b1 & 0x3Fu) << 12u) |
                  (static_cast<uint32_t>(b2 & 0x3Fu) << 6u) |
                   static_cast<uint32_t>(b3 & 0x3Fu));
        if (out_cp < 0x10000u || out_cp > 0x10FFFFu) return false;
        pos += 4u;
        return true;
    }
    return false;
}

class Parser {
public:
    Parser(std::string_view src, size_t start, std::string* err)
        : src_(src), pos_(start), err_(err) {}

    size_t pos() const noexcept { return pos_; }

    void skip_ws() noexcept {
        while (pos_ < src_.size() && is_json_ws(src_[pos_])) {
            ++pos_;
        }
    }

    bool parse_value(JsonValue& out, uint32_t depth) {
        if (depth > kMaxJsonNestingDepth) {
            return fail("JSON maximum nesting depth exceeded");
        }
        skip_ws();
        if (pos_ >= src_.size()) {
            return fail("Unexpected end of JSON input");
        }

        const char c = src_[pos_];
        switch (c) {
            case 'n': return parse_null(out);
            case 't': return parse_true(out);
            case 'f': return parse_false(out);
            case '"': {
                std::string s;
                if (!parse_string(s)) return false;
                out = JsonValue(std::move(s));
                return true;
            }
            case '[': return parse_array(out, depth + 1u);
            case '{': return parse_object(out, depth + 1u);
            default:
                if (c == '-' || (c >= '0' && c <= '9')) {
                    return parse_number(out);
                }
                return fail("Unexpected character in JSON value");
        }
    }

    bool parse_string(std::string& out) {
        if (pos_ >= src_.size() || src_[pos_] != '"') {
            return fail("Expected '\"' to start JSON string");
        }
        ++pos_;
        out.clear();

        while (pos_ < src_.size()) {
            const uint8_t uc = static_cast<uint8_t>(src_[pos_]);
            if (uc == '"') {
                ++pos_;
                return true;
            }
            if (uc < 0x20u) {
                return fail("Unescaped control character (< 0x20) in JSON string");
            }
            if (uc != '\\') {
                if (uc < 0x80u) {
                    out.push_back(static_cast<char>(uc));
                    ++pos_;
                } else {
                    const size_t start = pos_;
                    uint32_t cp = 0u;
                    if (!decode_utf8_char(src_, pos_, cp)) {
                        return fail("Invalid UTF-8 byte sequence in JSON string");
                    }
                    out.append(src_.data() + start, pos_ - start);
                }
                continue;
            }

            /* Escape sequence */
            ++pos_;
            if (pos_ >= src_.size()) {
                return fail("Unterminated escape sequence in JSON string");
            }
            const char esc = src_[pos_++];
            switch (esc) {
                case '"':  out.push_back('"');  break;
                case '\\': out.push_back('\\'); break;
                case '/':  out.push_back('/');  break;
                case 'b':  out.push_back('\b'); break;
                case 'f':  out.push_back('\f'); break;
                case 'n':  out.push_back('\n'); break;
                case 'r':  out.push_back('\r'); break;
                case 't':  out.push_back('\t'); break;
                case 'u': {
                    uint32_t u1 = 0u;
                    if (!read_hex4(u1)) return false;
                    if (u1 >= 0xDC00u && u1 <= 0xDFFFu) {
                        return fail("Unpaired low UTF-16 surrogate in JSON string");
                    }
                    if (u1 >= 0xD800u && u1 <= 0xDBFFu) {
                        if (pos_ + 2u > src_.size() || src_[pos_] != '\\' ||
                            src_[pos_ + 1u] != 'u') {
                            return fail("Missing low surrogate after high UTF-16 surrogate");
                        }
                        pos_ += 2u;
                        uint32_t u2 = 0u;
                        if (!read_hex4(u2)) return false;
                        if (u2 < 0xDC00u || u2 > 0xDFFFu) {
                            return fail("Invalid low UTF-16 surrogate in JSON string");
                        }
                        const uint32_t full_cp =
                            0x10000u + (((u1 - 0xD800u) << 10u) | (u2 - 0xDC00u));
                        encode_utf8_codepoint(full_cp, out);
                    } else {
                        encode_utf8_codepoint(u1, out);
                    }
                    break;
                }
                default:
                    return fail("Invalid escape character in JSON string");
            }
        }
        return fail("Unterminated JSON string");
    }

private:
    bool fail(const char* msg) {
        if (err_) {
            *err_ = std::string(msg) + " at byte offset " + std::to_string(pos_);
        }
        return false;
    }

    bool read_hex4(uint32_t& out_u16) {
        if (pos_ + 4u > src_.size()) {
            return fail("Truncated \\uHHHH escape in JSON string");
        }
        uint32_t v = 0u;
        for (unsigned i = 0u; i < 4u; ++i) {
            const int d = hex_digit(src_[pos_++]);
            if (d < 0) return fail("Invalid hex digit in \\uHHHH escape");
            v = (v << 4u) | static_cast<uint32_t>(d);
        }
        out_u16 = v;
        return true;
    }

    bool parse_null(JsonValue& out) {
        if (src_.substr(pos_, 4u) != "null") return fail("Invalid 'null' literal");
        pos_ += 4u;
        out = JsonValue(nullptr);
        return true;
    }

    bool parse_true(JsonValue& out) {
        if (src_.substr(pos_, 4u) != "true") return fail("Invalid 'true' literal");
        pos_ += 4u;
        out = JsonValue(true);
        return true;
    }

    bool parse_false(JsonValue& out) {
        if (src_.substr(pos_, 5u) != "false") return fail("Invalid 'false' literal");
        pos_ += 5u;
        out = JsonValue(false);
        return true;
    }

    bool parse_number(JsonValue& out) {
        const size_t start = pos_;
        bool neg = false;
        if (src_[pos_] == '-') {
            neg = true;
            ++pos_;
            if (pos_ >= src_.size()) return fail("Bare '-' is not a valid JSON number");
        }

        if (src_[pos_] == '0') {
            ++pos_;
            if (pos_ < src_.size() && src_[pos_] >= '0' && src_[pos_] <= '9') {
                return fail("Leading zeros are forbidden in RFC-8259 JSON numbers");
            }
        } else if (src_[pos_] >= '1' && src_[pos_] <= '9') {
            while (pos_ < src_.size() && src_[pos_] >= '0' && src_[pos_] <= '9') {
                ++pos_;
            }
        } else {
            return fail("Expected digit in JSON number");
        }

        bool is_floating = false;
        if (pos_ < src_.size() && src_[pos_] == '.') {
            is_floating = true;
            ++pos_;
            if (pos_ >= src_.size() || src_[pos_] < '0' || src_[pos_] > '9') {
                return fail("Expected digit after decimal point in JSON number");
            }
            while (pos_ < src_.size() && src_[pos_] >= '0' && src_[pos_] <= '9') {
                ++pos_;
            }
        }

        if (pos_ < src_.size() && (src_[pos_] == 'e' || src_[pos_] == 'E')) {
            is_floating = true;
            ++pos_;
            if (pos_ < src_.size() && (src_[pos_] == '+' || src_[pos_] == '-')) {
                ++pos_;
            }
            if (pos_ >= src_.size() || src_[pos_] < '0' || src_[pos_] > '9') {
                return fail("Expected digit in JSON number exponent");
            }
            while (pos_ < src_.size() && src_[pos_] >= '0' && src_[pos_] <= '9') {
                ++pos_;
            }
        }

        std::string raw(src_.substr(start, pos_ - start));
        if (!is_floating) {
            errno = 0;
            if (neg) {
                if (raw == "-0") {
                    out = JsonValue(static_cast<int64_t>(0));
                    out.set_raw_number_literal(std::move(raw));
                    return true;
                }
                char* endp = nullptr;
                const long long iv = std::strtoll(raw.c_str(), &endp, 10);
                if (errno != ERANGE && endp == raw.c_str() + raw.size()) {
                    out = JsonValue(static_cast<int64_t>(iv));
                    out.set_raw_number_literal(std::move(raw));
                    return true;
                }
            } else {
                char* endp = nullptr;
                const unsigned long long uv = std::strtoull(raw.c_str(), &endp, 10);
                if (errno != ERANGE && endp == raw.c_str() + raw.size()) {
                    if (uv <= static_cast<unsigned long long>(std::numeric_limits<int64_t>::max())) {
                        out = JsonValue(static_cast<int64_t>(uv));
                    } else {
                        out = JsonValue(static_cast<uint64_t>(uv));
                    }
                    out.set_raw_number_literal(std::move(raw));
                    return true;
                }
            }
        }

        errno = 0;
        char* endp = nullptr;
        const double dv = std::strtod(raw.c_str(), &endp);
        if (endp != raw.c_str() + raw.size() || !std::isfinite(dv)) {
            return fail("JSON number out of finite IEEE-754 double range");
        }
        out = JsonValue(dv);
        out.set_raw_number_literal(std::move(raw));
        return true;
    }

    bool parse_array(JsonValue& out, uint32_t depth) {
        ++pos_; /* '[' */
        JsonValue::Array arr;
        skip_ws();
        if (pos_ >= src_.size()) return fail("Unterminated JSON array");
        if (src_[pos_] == ']') {
            ++pos_;
            out = JsonValue(std::move(arr));
            return true;
        }
        while (true) {
            JsonValue elem;
            if (!parse_value(elem, depth)) return false;
            arr.push_back(std::move(elem));
            skip_ws();
            if (pos_ >= src_.size()) return fail("Unterminated JSON array");
            if (src_[pos_] == ']') {
                ++pos_;
                out = JsonValue(std::move(arr));
                return true;
            }
            if (src_[pos_] != ',') {
                return fail("Expected ',' or ']' in JSON array");
            }
            ++pos_;
        }
    }

    bool parse_object(JsonValue& out, uint32_t depth) {
        ++pos_; /* '{' */
        JsonValue::Object obj;
        skip_ws();
        if (pos_ >= src_.size()) return fail("Unterminated JSON object");
        if (src_[pos_] == '}') {
            ++pos_;
            out = JsonValue(std::move(obj));
            return true;
        }
        while (true) {
            skip_ws();
            std::string key;
            if (!parse_string(key)) return false;
            skip_ws();
            if (pos_ >= src_.size() || src_[pos_] != ':') {
                return fail("Expected ':' after JSON object key");
            }
            ++pos_;
            JsonValue val;
            if (!parse_value(val, depth)) return false;
            /* Deduplicate if same key appears twice (RFC-8259 last-wins convention) */
            bool replaced = false;
            for (auto& kv : obj) {
                if (kv.first == key) {
                    kv.second = std::move(val);
                    replaced = true;
                    break;
                }
            }
            if (!replaced) {
                obj.emplace_back(std::move(key), std::move(val));
            }
            skip_ws();
            if (pos_ >= src_.size()) return fail("Unterminated JSON object");
            if (src_[pos_] == '}') {
                ++pos_;
                out = JsonValue(std::move(obj));
                return true;
            }
            if (src_[pos_] != ',') {
                return fail("Expected ',' or '}' in JSON object");
            }
            ++pos_;
        }
    }

    std::string_view src_;
    size_t           pos_;
    std::string*     err_;
};

void dump_impl(const JsonValue& val, const JsonDumpOptions& opts, std::string& out) {
    switch (val.type()) {
        case JsonType::kNull:
            out.append("null");
            return;
        case JsonType::kBool:
            out.append(val.as_bool() ? "true" : "false");
            return;
        case JsonType::kInt:
            if (!val.raw_number_literal().empty()) {
                out.append(val.raw_number_literal());
            } else {
                out.append(std::to_string(val.as_int64()));
            }
            return;
        case JsonType::kUint:
            if (!val.raw_number_literal().empty()) {
                out.append(val.raw_number_literal());
            } else {
                out.append(std::to_string(val.as_uint64()));
            }
            return;
        case JsonType::kFloat: {
            if (!val.raw_number_literal().empty()) {
                out.append(val.raw_number_literal());
                return;
            }
            const double d = val.as_double();
            if (!std::isfinite(d)) {
                out.append("null");
                return;
            }
            char buf[64];
            std::snprintf(buf, sizeof(buf), "%.17g", d);
            /* Preserve float distinction (e.g. 1.0 -> 1.0 if integer-like) */
            if (std::strchr(buf, '.') == nullptr && std::strchr(buf, 'e') == nullptr &&
                std::strchr(buf, 'E') == nullptr) {
                out.append(buf);
                out.append(".0");
            } else {
                out.append(buf);
            }
            return;
        }
        case JsonType::kString:
            JsonValue::append_escaped_string(val.as_string(), out, true, opts.ensure_ascii);
            return;
        case JsonType::kArray: {
            out.push_back('[');
            const auto& arr = val.as_array();
            for (size_t i = 0u; i < arr.size(); ++i) {
                if (i > 0u) {
                    out.append(opts.compact ? "," : ", ");
                }
                dump_impl(arr[i], opts, out);
            }
            out.push_back(']');
            return;
        }
        case JsonType::kObject: {
            out.push_back('{');
            const auto& obj = val.as_object();
            if (opts.sort_keys && obj.size() > 1u) {
                std::vector<size_t> order(obj.size());
                for (size_t i = 0u; i < obj.size(); ++i) order[i] = i;
                std::sort(order.begin(), order.end(), [&](size_t a, size_t b) {
                    return obj[a].first < obj[b].first;
                });
                for (size_t i = 0u; i < order.size(); ++i) {
                    if (i > 0u) {
                        out.append(opts.compact ? "," : ", ");
                    }
                    const auto& kv = obj[order[i]];
                    JsonValue::append_escaped_string(kv.first, out, true, opts.ensure_ascii);
                    out.append(opts.compact ? ":" : ": ");
                    dump_impl(kv.second, opts, out);
                }
            } else {
                for (size_t i = 0u; i < obj.size(); ++i) {
                    if (i > 0u) {
                        out.append(opts.compact ? "," : ", ");
                    }
                    JsonValue::append_escaped_string(obj[i].first, out, true, opts.ensure_ascii);
                    out.append(opts.compact ? ":" : ": ");
                    dump_impl(obj[i].second, opts, out);
                }
            }
            out.push_back('}');
            return;
        }
    }
}

} // namespace

bool JsonValue::operator==(const JsonValue& other) const noexcept {
    if (is_number() && other.is_number()) {
        if (type_ == JsonType::kInt && other.type_ == JsonType::kInt) {
            return int_val_ == other.int_val_;
        }
        if (type_ == JsonType::kUint && other.type_ == JsonType::kUint) {
            return uint_val_ == other.uint_val_;
        }
        return as_double() == other.as_double();
    }
    if (type_ != other.type_) return false;
    switch (type_) {
        case JsonType::kNull:   return true;
        case JsonType::kBool:   return bool_val_ == other.bool_val_;
        case JsonType::kString: return str_val_ == other.str_val_;
        case JsonType::kArray:  return arr_val_ == other.arr_val_;
        case JsonType::kObject: {
            if (obj_val_.size() != other.obj_val_.size()) return false;
            for (const auto& kv : obj_val_) {
                const JsonValue* p = other.find(kv.first);
                if (!p || !(*p == kv.second)) return false;
            }
            return true;
        }
        default:
            return false;
    }
}

bool JsonValue::parse_prefix(
    std::string_view input,
    size_t start_idx,
    JsonValue& out_val,
    size_t& out_end_idx,
    std::string* out_err)
{
    Parser p(input, start_idx, out_err);
    if (!p.parse_value(out_val, 0u)) {
        return false;
    }
    out_end_idx = p.pos();
    return true;
}

bool JsonValue::parse(std::string_view input, JsonValue& out_val, std::string* out_err) {
    size_t end_idx = 0u;
    if (!parse_prefix(input, 0u, out_val, end_idx, out_err)) {
        return false;
    }
    while (end_idx < input.size() && is_json_ws(input[end_idx])) {
        ++end_idx;
    }
    if (end_idx != input.size()) {
        if (out_err) {
            *out_err = "Trailing non-whitespace characters after JSON value at offset " +
                       std::to_string(end_idx);
        }
        return false;
    }
    return true;
}

void JsonValue::append_escaped_string(
    std::string_view raw,
    std::string& out,
    bool include_quotes,
    bool ensure_ascii)
{
    static constexpr char kHex[] = "0123456789abcdef";
    if (include_quotes) out.push_back('"');

    size_t i = 0u;
    while (i < raw.size()) {
        const uint8_t uc = static_cast<uint8_t>(raw[i]);
        switch (uc) {
            case '"':  out.append("\\\""); ++i; continue;
            case '\\': out.append("\\\\"); ++i; continue;
            case '\b': out.append("\\b");  ++i; continue;
            case '\f': out.append("\\f");  ++i; continue;
            case '\n': out.append("\\n");  ++i; continue;
            case '\r': out.append("\\r");  ++i; continue;
            case '\t': out.append("\\t");  ++i; continue;
            default: break;
        }
        if (uc < 0x20u) {
            char esc[6] = {'\\', 'u', '0', '0', kHex[(uc >> 4u) & 0x0Fu], kHex[uc & 0x0Fu]};
            out.append(esc, 6u);
            ++i;
            continue;
        }
        if (uc < 0x80u) {
            out.push_back(static_cast<char>(uc));
            ++i;
            continue;
        }
        const size_t start = i;
        uint32_t cp = 0u;
        if (!decode_utf8_char(raw, i, cp)) {
            /* Invalid byte fallback -> U+FFFD so output is always valid UTF-8 JSON */
            if (ensure_ascii) {
                out.append("\\ufffd");
            } else {
                encode_utf8_codepoint(0xFFFDu, out);
            }
            i = start + 1u;
            continue;
        }
        if (!ensure_ascii) {
            out.append(raw.data() + start, i - start);
        } else if (cp <= 0xFFFFu) {
            char esc[6] = {
                '\\', 'u',
                kHex[(cp >> 12u) & 0x0Fu],
                kHex[(cp >> 8u) & 0x0Fu],
                kHex[(cp >> 4u) & 0x0Fu],
                kHex[cp & 0x0Fu]
            };
            out.append(esc, 6u);
        } else {
            const uint32_t adj = cp - 0x10000u;
            const uint32_t hi  = 0xD800u + (adj >> 10u);
            const uint32_t lo  = 0xDC00u + (adj & 0x3FFu);
            char esc[12] = {
                '\\', 'u',
                kHex[(hi >> 12u) & 0x0Fu], kHex[(hi >> 8u) & 0x0Fu],
                kHex[(hi >> 4u) & 0x0Fu],  kHex[hi & 0x0Fu],
                '\\', 'u',
                kHex[(lo >> 12u) & 0x0Fu], kHex[(lo >> 8u) & 0x0Fu],
                kHex[(lo >> 4u) & 0x0Fu],  kHex[lo & 0x0Fu]
            };
            out.append(esc, 12u);
        }
    }

    if (include_quotes) out.push_back('"');
}

std::string JsonValue::dump(const JsonDumpOptions& opts) const {
    std::string out;
    out.reserve(64u);
    dump_impl(*this, opts, out);
    return out;
}

bool parse_json_arguments_one_level(
    std::string_view s,
    std::vector<ParsedJsonObjectArg>& out_args,
    std::string* out_err)
{
    out_args.clear();
    size_t idx = 0u;
    auto skip_ws = [&]() noexcept {
        while (idx < s.size() && is_json_ws(s[idx])) {
            ++idx;
        }
    };

    skip_ws();
    if (idx >= s.size() || s[idx] != '{') {
        if (out_err) *out_err = "JSON arguments must be an object";
        return false;
    }
    ++idx;
    skip_ws();
    if (idx >= s.size()) {
        if (out_err) *out_err = "Unexpected end of JSON object";
        return false;
    }
    if (s[idx] == '}') {
        return true;
    }

    while (true) {
        JsonValue key_val;
        size_t next_idx = 0u;
        if (!JsonValue::parse_prefix(s, idx, key_val, next_idx, out_err) ||
            !key_val.is_string()) {
            if (out_err && out_err->empty()) *out_err = "JSON object key must be a string";
            return false;
        }
        idx = next_idx;
        skip_ws();
        if (idx >= s.size() || s[idx] != ':') {
            if (out_err) *out_err = "Expected ':' after JSON object key";
            return false;
        }
        ++idx;
        skip_ws();

        const size_t val_start = idx;
        JsonValue val;
        if (!JsonValue::parse_prefix(s, val_start, val, next_idx, out_err)) {
            return false;
        }
        const size_t val_end = next_idx;
        idx = next_idx;

        ParsedJsonObjectArg arg;
        arg.key = key_val.as_string();
        arg.xtml_type = val.xtml_type_name();
        arg.rendered_text = val.is_string()
                                ? val.as_string()
                                : std::string(s.substr(val_start, val_end - val_start));
        arg.parsed_value = std::move(val);
        out_args.push_back(std::move(arg));

        skip_ws();
        if (idx >= s.size()) {
            if (out_err) *out_err = "Unexpected end of JSON arguments object";
            return false;
        }
        const char delim = s[idx++];
        skip_ws();
        if (delim == '}') {
            return true;
        }
        if (delim != ',') {
            if (out_err) *out_err = "Expected ',' or '}' in JSON arguments object";
            return false;
        }
    }
}

} // namespace s16::front
