#include "s16_spec_planner.hpp"

#include <algorithm>
#include <cmath>
#include <cstdlib>
#include <cstring>
#include <fstream>
#include <limits>
#include <sstream>
#include <string>
#include <string_view>
#include <unordered_map>
#include <utility>
#include <vector>

namespace s16::engine {

/* ============================================================================
 * 1. Minimal Self-Contained RFC-8259 JSON DOM for Schema Compilation
 * ============================================================================ */

namespace {

struct SchemaJson {
    enum class Type : uint8_t {
        kNull   = 0u,
        kBool   = 1u,
        kNumber = 2u,
        kString = 3u,
        kArray  = 4u,
        kObject = 5u
    };

    Type                                            type    = Type::kNull;
    bool                                            b_val   = false;
    double                                          num_val = 0.0;
    std::string                                     str_val{};
    std::vector<SchemaJson>                         arr_val{};
    std::vector<std::pair<std::string, SchemaJson>> obj_val{};

    bool is_null() const noexcept   { return type == Type::kNull; }
    bool is_bool() const noexcept   { return type == Type::kBool; }
    bool is_number() const noexcept { return type == Type::kNumber; }
    bool is_string() const noexcept { return type == Type::kString; }
    bool is_array() const noexcept  { return type == Type::kArray; }
    bool is_object() const noexcept { return type == Type::kObject; }

    const SchemaJson* find(std::string_view key) const noexcept {
        if (type != Type::kObject) return nullptr;
        for (const auto& kv : obj_val) {
            if (kv.first == key) return &kv.second;
        }
        return nullptr;
    }

    bool contains(std::string_view key) const noexcept { return find(key) != nullptr; }

    void set(std::string_view key, SchemaJson val) {
        type = Type::kObject;
        for (auto& kv : obj_val) {
            if (kv.first == key) {
                kv.second = std::move(val);
                return;
            }
        }
        obj_val.emplace_back(std::string(key), std::move(val));
    }

    void erase(std::string_view key) {
        if (type != Type::kObject) return;
        obj_val.erase(
            std::remove_if(obj_val.begin(), obj_val.end(),
                           [&](const auto& kv) { return kv.first == key; }),
            obj_val.end());
    }

    std::string dump_sorted_compact() const {
        std::string out;
        dump_into(out);
        return out;
    }

private:
    static void append_escaped_str(std::string_view s, std::string& dst) {
        dst.push_back('"');
        for (unsigned char c : s) {
            switch (c) {
                case '"':  dst.append("\\\""); break;
                case '\\': dst.append("\\\\"); break;
                case '\b': dst.append("\\b");  break;
                case '\f': dst.append("\\f");  break;
                case '\n': dst.append("\\n");  break;
                case '\r': dst.append("\\r");  break;
                case '\t': dst.append("\\t");  break;
                default:
                    if (c < 0x20u) {
                        char hex[8];
                        std::snprintf(hex, sizeof(hex), "\\u%04x", static_cast<unsigned>(c));
                        dst.append(hex);
                    } else {
                        dst.push_back(static_cast<char>(c));
                    }
                    break;
            }
        }
        dst.push_back('"');
    }

    void dump_into(std::string& dst) const {
        switch (type) {
            case Type::kNull:
                dst.append("null");
                return;
            case Type::kBool:
                dst.append(b_val ? "true" : "false");
                return;
            case Type::kNumber: {
                if (!str_val.empty()) {
                    dst.append(str_val);
                } else {
                    char buf[64];
                    std::snprintf(buf, sizeof(buf), "%.17g", num_val);
                    dst.append(buf);
                }
                return;
            }
            case Type::kString:
                append_escaped_str(str_val, dst);
                return;
            case Type::kArray:
                dst.push_back('[');
                for (size_t i = 0u; i < arr_val.size(); ++i) {
                    if (i > 0u) dst.push_back(',');
                    arr_val[i].dump_into(dst);
                }
                dst.push_back(']');
                return;
            case Type::kObject: {
                std::vector<size_t> order(obj_val.size());
                for (size_t i = 0u; i < obj_val.size(); ++i) order[i] = i;
                std::sort(order.begin(), order.end(), [&](size_t a, size_t b) {
                    return obj_val[a].first < obj_val[b].first;
                });
                dst.push_back('{');
                for (size_t i = 0u; i < order.size(); ++i) {
                    if (i > 0u) dst.push_back(',');
                    append_escaped_str(obj_val[order[i]].first, dst);
                    dst.push_back(':');
                    obj_val[order[i]].second.dump_into(dst);
                }
                dst.push_back('}');
                return;
            }
        }
    }
};

inline bool is_ws(uint8_t b) noexcept {
    return b == ' ' || b == '\t' || b == '\n' || b == '\r';
}

inline int hex_nib(uint8_t b) noexcept {
    if (b >= '0' && b <= '9') return static_cast<int>(b - '0');
    if (b >= 'a' && b <= 'f') return static_cast<int>(b - 'a' + 10);
    if (b >= 'A' && b <= 'F') return static_cast<int>(b - 'A' + 10);
    return -1;
}

inline void append_utf8_cp(uint32_t cp, std::string& dst) {
    if (cp <= 0x7Fu) {
        dst.push_back(static_cast<char>(cp));
    } else if (cp <= 0x7FFu) {
        dst.push_back(static_cast<char>(0xC0u | (cp >> 6u)));
        dst.push_back(static_cast<char>(0x80u | (cp & 0x3Fu)));
    } else if (cp <= 0xFFFFu) {
        dst.push_back(static_cast<char>(0xE0u | (cp >> 12u)));
        dst.push_back(static_cast<char>(0x80u | ((cp >> 6u) & 0x3Fu)));
        dst.push_back(static_cast<char>(0x80u | (cp & 0x3Fu)));
    } else if (cp <= 0x10FFFFu) {
        dst.push_back(static_cast<char>(0xF0u | (cp >> 18u)));
        dst.push_back(static_cast<char>(0x80u | ((cp >> 12u) & 0x3Fu)));
        dst.push_back(static_cast<char>(0x80u | ((cp >> 6u) & 0x3Fu)));
        dst.push_back(static_cast<char>(0x80u | (cp & 0x3Fu)));
    }
}

struct MiniJsonParser {
    std::string_view src;
    size_t           pos = 0u;

    void skip_ws() noexcept {
        while (pos < src.size() && is_ws(static_cast<uint8_t>(src[pos]))) ++pos;
    }

    bool parse_string(std::string& out) {
        if (pos >= src.size() || src[pos] != '"') return false;
        ++pos;
        out.clear();
        while (pos < src.size()) {
            const uint8_t c = static_cast<uint8_t>(src[pos++]);
            if (c == '"') return true;
            if (c < 0x20u) return false;
            if (c != '\\') {
                out.push_back(static_cast<char>(c));
                continue;
            }
            if (pos >= src.size()) return false;
            const char esc = src[pos++];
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
                    if (pos + 4u > src.size()) return false;
                    uint32_t cp = 0u;
                    for (int k = 0; k < 4; ++k) {
                        const int n = hex_nib(static_cast<uint8_t>(src[pos++]));
                        if (n < 0) return false;
                        cp = (cp << 4u) | static_cast<uint32_t>(n);
                    }
                    append_utf8_cp(cp, out);
                    break;
                }
                default:
                    return false;
            }
        }
        return false;
    }

    bool parse_value(SchemaJson& out, uint32_t depth = 0u) {
        if (depth > 64u) return false;
        skip_ws();
        if (pos >= src.size()) return false;
        const char ch = src[pos];

        if (ch == 'n') {
            if (src.substr(pos, 4u) != "null") return false;
            pos += 4u;
            out = SchemaJson{};
            out.type = SchemaJson::Type::kNull;
            return true;
        }
        if (ch == 't') {
            if (src.substr(pos, 4u) != "true") return false;
            pos += 4u;
            out = SchemaJson{};
            out.type  = SchemaJson::Type::kBool;
            out.b_val = true;
            return true;
        }
        if (ch == 'f') {
            if (src.substr(pos, 5u) != "false") return false;
            pos += 5u;
            out = SchemaJson{};
            out.type  = SchemaJson::Type::kBool;
            out.b_val = false;
            return true;
        }
        if (ch == '"') {
            out = SchemaJson{};
            out.type = SchemaJson::Type::kString;
            return parse_string(out.str_val);
        }
        if (ch == '[') {
            ++pos;
            out = SchemaJson{};
            out.type = SchemaJson::Type::kArray;
            skip_ws();
            if (pos < src.size() && src[pos] == ']') {
                ++pos;
                return true;
            }
            while (pos < src.size()) {
                SchemaJson el;
                if (!parse_value(el, depth + 1u)) return false;
                out.arr_val.push_back(std::move(el));
                skip_ws();
                if (pos >= src.size()) return false;
                if (src[pos] == ']') {
                    ++pos;
                    return true;
                }
                if (src[pos] != ',') return false;
                ++pos;
            }
            return false;
        }
        if (ch == '{') {
            ++pos;
            out = SchemaJson{};
            out.type = SchemaJson::Type::kObject;
            skip_ws();
            if (pos < src.size() && src[pos] == '}') {
                ++pos;
                return true;
            }
            while (pos < src.size()) {
                skip_ws();
                std::string k;
                if (!parse_string(k)) return false;
                skip_ws();
                if (pos >= src.size() || src[pos] != ':') return false;
                ++pos;
                SchemaJson v;
                if (!parse_value(v, depth + 1u)) return false;
                out.set(k, std::move(v));
                skip_ws();
                if (pos >= src.size()) return false;
                if (src[pos] == '}') {
                    ++pos;
                    return true;
                }
                if (src[pos] != ',') return false;
                ++pos;
            }
            return false;
        }
        if (ch == '-' || (ch >= '0' && ch <= '9')) {
            const size_t start = pos;
            if (src[pos] == '-') ++pos;
            if (pos >= src.size()) return false;
            if (src[pos] == '0') {
                ++pos;
            } else if (src[pos] >= '1' && src[pos] <= '9') {
                while (pos < src.size() && src[pos] >= '0' && src[pos] <= '9') ++pos;
            } else {
                return false;
            }
            if (pos < src.size() && src[pos] == '.') {
                ++pos;
                if (pos >= src.size() || src[pos] < '0' || src[pos] > '9') return false;
                while (pos < src.size() && src[pos] >= '0' && src[pos] <= '9') ++pos;
            }
            if (pos < src.size() && (src[pos] == 'e' || src[pos] == 'E')) {
                ++pos;
                if (pos < src.size() && (src[pos] == '+' || src[pos] == '-')) ++pos;
                if (pos >= src.size() || src[pos] < '0' || src[pos] > '9') return false;
                while (pos < src.size() && src[pos] >= '0' && src[pos] <= '9') ++pos;
            }
            const std::string raw(src.substr(start, pos - start));
            char* endp = nullptr;
            const double dv = std::strtod(raw.c_str(), &endp);
            if (endp != raw.c_str() + raw.size() || !std::isfinite(dv)) return false;
            out = SchemaJson{};
            out.type    = SchemaJson::Type::kNumber;
            out.num_val = dv;
            out.str_val = raw;
            return true;
        }
        return false;
    }
};

bool parse_schema_json(std::string_view text, SchemaJson& out, std::string* out_err) {
    MiniJsonParser p{text, 0u};
    if (!p.parse_value(out, 0u)) {
        if (out_err) *out_err = "Malformed JSON Schema document";
        return false;
    }
    p.skip_ws();
    if (p.pos != text.size()) {
        if (out_err) *out_err = "Trailing characters in JSON Schema document";
        return false;
    }
    return true;
}

/* ============================================================================
 * 2. Compiled JSON Schema Nodes & Byte-Level Pushdown Automaton
 * ============================================================================ */

struct CompiledProp {
    std::string name;
    int32_t     schema_idx = -1;
    bool        required   = false;
};

struct SchemaNode {
    enum class Kind : uint8_t {
        kAny     = 0u,
        kObject  = 1u,
        kArray   = 2u,
        kString  = 3u,
        kNumber  = 4u,
        kInteger = 5u,
        kBoolean = 6u,
        kNull    = 7u,
        kEnum    = 8u,
        kAnyOf   = 9u,
        kOneOf   = 10u
    };

    Kind kind = Kind::kAny;

    std::vector<CompiledProp> properties{};
    uint64_t                  required_mask         = 0ULL;
    bool                      allow_additional      = true;
    int32_t                   additional_schema_idx = -1;
    uint32_t                  min_properties        = 0u;
    uint32_t                  max_properties        = std::numeric_limits<uint32_t>::max();

    std::vector<int32_t> prefix_items{};
    int32_t              items_schema_idx  = -1;
    bool                 allow_extra_items = true;
    uint32_t             min_items         = 0u;
    uint32_t             max_items         = std::numeric_limits<uint32_t>::max();

    uint32_t                 min_length       = 0u;
    uint32_t                 max_length       = std::numeric_limits<uint32_t>::max();
    bool                     has_enum_strings = false;
    std::vector<std::string> enum_strings{};

    bool   has_minimum     = false;
    bool   exclusive_min   = false;
    double minimum         = 0.0;
    bool   has_maximum     = false;
    bool   exclusive_max   = false;
    double maximum         = 0.0;
    bool   has_multiple_of = false;
    double multiple_of     = 0.0;

    std::vector<std::string> enum_literals{};
    std::vector<int32_t>     branch_indices{};
};

struct PdaFrame {
    enum class Kind : uint8_t {
        kDispatch = 0u,
        kObject   = 1u,
        kArray    = 2u,
        kString   = 3u,
        kNumber   = 4u,
        kLiteral  = 5u
    };

    Kind    kind     = Kind::kDispatch;
    int32_t node_idx = -1;

    enum class ObjPhase : uint8_t {
        kAfterOpen  = 0u,
        kInKey      = 1u,
        kAfterKey   = 2u,
        kAfterValue = 3u,
        kAfterComma = 4u
    };
    ObjPhase    obj_phase       = ObjPhase::kAfterOpen;
    uint64_t    seen_props_mask = 0ULL;
    uint32_t    prop_count      = 0u;
    std::string key_accum{};
    bool        key_in_escape   = false;
    uint8_t     key_unicode_rem = 0u;

    enum class ArrPhase : uint8_t {
        kAfterOpen  = 0u,
        kAfterElem  = 1u,
        kExpectElem = 2u
    };
    ArrPhase arr_phase  = ArrPhase::kAfterOpen;
    uint32_t elem_count = 0u;

    enum class StrEsc : uint8_t {
        kNormal  = 0u,
        kSlash   = 1u,
        kUnicode = 2u
    };
    StrEsc      str_esc       = StrEsc::kNormal;
    bool        unrestricted_string = false;
    uint8_t     utf8_cont_rem = 0u;
    uint32_t    char_len      = 0u;
    std::string str_decoded{};
    uint8_t     esc_hex_cnt   = 0u;
    uint32_t    esc_hex_val   = 0u;

    enum class NumPhase : uint8_t {
        kAfterMinus  = 0u,
        kLeadingZero = 1u,
        kIntDigits   = 2u,
        kAfterDot    = 3u,
        kFracDigits  = 4u,
        kAfterExp    = 5u,
        kAfterExpSgn = 6u,
        kExpDigits   = 7u
    };
    NumPhase    num_phase   = NumPhase::kIntDigits;
    bool        is_int_only = false;
    std::string num_buf{};

    std::string target_literal{};
    size_t      lit_pos = 0u;
};

struct PdaThread {
    std::vector<PdaFrame> stack{};
    bool                  root_finished = false;
    uint8_t               ws_run        = 0u;
};

const SchemaJson* resolve_ref(std::string_view ref, const SchemaJson& root) {
    if (ref == "#") return &root;
    if (ref.substr(0u, 2u) != "#/") return nullptr;
    std::string_view path = ref.substr(2u);
    const SchemaJson* cur = &root;
    while (!path.empty() && cur) {
        const size_t slash = path.find('/');
        const std::string seg(path.substr(0u, slash));
        cur = cur->find(seg);
        if (slash == std::string_view::npos) break;
        path.remove_prefix(slash + 1u);
    }
    return cur;
}

bool check_num_bounds(const SchemaNode& node, std::string_view num_str) noexcept {
    char buf[128];
    if (num_str.empty() || num_str.size() >= sizeof(buf)) return false;
    std::memcpy(buf, num_str.data(), num_str.size());
    buf[num_str.size()] = '\0';
    char* endp = nullptr;
    const double val = std::strtod(buf, &endp);
    if (endp != buf + num_str.size() || !std::isfinite(val)) return false;

    if (node.has_minimum) {
        if (node.exclusive_min ? !(val > node.minimum) : !(val >= node.minimum)) return false;
    }
    if (node.has_maximum) {
        if (node.exclusive_max ? !(val < node.maximum) : !(val <= node.maximum)) return false;
    }
    if (node.has_multiple_of && node.multiple_of > 0.0) {
        const double q = val / node.multiple_of;
        const double nearest = std::round(q);
        if (std::fabs(q - nearest) > 1e-9 * std::max(1.0, std::fabs(nearest))) {
            return false;
        }
    }
    return true;
}

/* Prevents dead-end integer/number digit prefixes during constrained generation! */
bool is_num_prefix_completable(const SchemaNode* nd, std::string_view num_buf, bool is_int_only) noexcept {
    static constexpr size_t kMaxNumChars = 18u;
    if (num_buf.empty() || num_buf.size() > kMaxNumChars) return false;
    if (!nd) return true;

    const bool neg = (num_buf[0] == '-');
    if (neg && num_buf.size() == 1u) {
        if (nd->has_minimum) {
            if (is_int_only) {
                const double hi = nd->has_maximum
                                      ? (nd->exclusive_max ? std::ceil(nd->maximum - 1.0) : std::floor(nd->maximum))
                                      : -1.0;
                const double lo = nd->exclusive_min ? std::floor(nd->minimum + 1.0) : std::ceil(nd->minimum);
                if (lo > -1.0 || lo > hi) return false;
            } else if (nd->minimum > 0.0 || (nd->minimum >= 0.0 && nd->exclusive_min)) {
                return false;
            }
        }
        return true;
    }

    if (is_int_only) {
        /* Exact interval overlap check: can integer prefix `num_buf` reach [lo, hi] in <= 15 digits? */
        int64_t lo = -999999999999999LL;
        int64_t hi =  999999999999999LL;
        if (nd->has_minimum) {
            const double dlo = nd->exclusive_min ? (std::floor(nd->minimum) + 1.0) : std::ceil(nd->minimum);
            if (dlo > static_cast<double>(hi)) return false;
            if (dlo > static_cast<double>(lo)) lo = static_cast<int64_t>(dlo);
        }
        if (nd->has_maximum) {
            const double dhi = nd->exclusive_max ? (std::ceil(nd->maximum) - 1.0) : std::floor(nd->maximum);
            if (dhi < static_cast<double>(lo)) return false;
            if (dhi < static_cast<double>(hi)) hi = static_cast<int64_t>(dhi);
        }
        if (lo > hi) return false;

        if (num_buf == "0" || num_buf == "-0") {
            return (0 >= lo && 0 <= hi) && check_num_bounds(*nd, "0");
        }

        const size_t dstart = neg ? 1u : 0u;
        const size_t ndig   = num_buf.size() - dstart;
        if (ndig > 15u) return false;
        int64_t mag = 0;
        for (size_t i = dstart; i < num_buf.size(); ++i) {
            if (num_buf[i] < '0' || num_buf[i] > '9') return false;
            mag = mag * 10 + static_cast<int64_t>(num_buf[i] - '0');
        }

        int64_t pow10 = 1;
        for (size_t extra = 0u; ndig + extra <= 15u; ++extra) {
            const int64_t min_mag = mag * pow10;
            const int64_t max_mag = min_mag + (pow10 - 1);
            const int64_t int_lo  = neg ? -max_mag : min_mag;
            const int64_t int_hi  = neg ? -min_mag : max_mag;
            if (int_lo <= hi && int_hi >= lo) {
                /* If exact 0 extra digits and multipleOf is set, verify check_num_bounds when extra==0 */
                if (extra > 0u || !nd->has_multiple_of ||
                    check_num_bounds(*nd, num_buf)) {
                    return true;
                }
            }
            if (!neg && int_lo > hi) break;
            if (neg && int_hi < lo) break;
            pow10 *= 10;
        }
        return false;
    }

    /* Floating-point kNumber prefix pruning: non-negative integer prefix > maximum cannot decrease */
    const bool has_exp =
        (num_buf.find('e') != std::string_view::npos) ||
        (num_buf.find('E') != std::string_view::npos);
    if (!has_exp) {
        char buf[64];
        if (num_buf.size() < sizeof(buf)) {
            std::memcpy(buf, num_buf.data(), num_buf.size());
            buf[num_buf.size()] = '\0';
            char* endp = nullptr;
            const double cur = std::strtod(buf, &endp);
            if (std::isfinite(cur)) {
                if (!neg && nd->has_maximum && cur > nd->maximum) return false;
                if (neg && nd->has_minimum && cur < nd->minimum) return false;
            }
        }
    }
    return true;
}

bool is_num_accepting(PdaFrame::NumPhase p) noexcept {
    return p == PdaFrame::NumPhase::kLeadingZero ||
           p == PdaFrame::NumPhase::kIntDigits ||
           p == PdaFrame::NumPhase::kFracDigits ||
           p == PdaFrame::NumPhase::kExpDigits;
}

void expand_top_choices(
    const std::vector<SchemaNode>& nodes,
    std::vector<PdaThread>& threads)
{
    static constexpr int32_t kAnyMarker = -2;
    bool changed = true;
    while (changed) {
        changed = false;
        std::vector<PdaThread> next;
        next.reserve(threads.size() * 2u);
        for (auto& th : threads) {
            if (th.root_finished || th.stack.empty()) {
                next.push_back(std::move(th));
                continue;
            }
            const PdaFrame& top = th.stack.back();
            if (top.kind != PdaFrame::Kind::kDispatch ||
                top.node_idx == kAnyMarker || top.node_idx < 0) {
                next.push_back(std::move(th));
                continue;
            }
            const SchemaNode& nd = nodes[static_cast<size_t>(top.node_idx)];
            if (nd.kind == SchemaNode::Kind::kAnyOf || nd.kind == SchemaNode::Kind::kOneOf) {
                changed = true;
                for (int32_t cidx : nd.branch_indices) {
                    PdaThread cp = th;
                    cp.stack.back().node_idx = cidx;
                    next.push_back(std::move(cp));
                }
            } else if (nd.kind == SchemaNode::Kind::kEnum) {
                changed = true;
                for (const std::string& lit : nd.enum_literals) {
                    PdaThread cp = th;
                    PdaFrame& f = cp.stack.back();
                    f.kind           = PdaFrame::Kind::kLiteral;
                    f.target_literal = lit;
                    f.lit_pos        = 0u;
                    next.push_back(std::move(cp));
                }
            } else {
                next.push_back(std::move(th));
            }
        }
        threads = std::move(next);
    }
}

void step_pda_byte(
    const std::vector<SchemaNode>& nodes,
    PdaThread th,
    uint8_t b,
    bool cap_gen_ws,
    std::vector<PdaThread>& out)
{
    static constexpr int32_t kAnyMarker = -2;

    auto accept_ws = [&](PdaThread& t) -> bool {
        if (cap_gen_ws && t.ws_run >= 2u) return false;
        if (t.ws_run < 250u) ++t.ws_run;
        return true;
    };

    auto complete_top = [](PdaThread& t) -> bool {
        t.stack.pop_back();
        if (t.stack.empty()) {
            t.root_finished = true;
            return true;
        }
        PdaFrame& parent = t.stack.back();
        if (parent.kind == PdaFrame::Kind::kObject) {
            parent.obj_phase = PdaFrame::ObjPhase::kAfterValue;
            return true;
        }
        if (parent.kind == PdaFrame::Kind::kArray) {
            parent.arr_phase = PdaFrame::ArrPhase::kAfterElem;
            ++parent.elem_count;
            return true;
        }
        return false;
    };

    for (unsigned iter = 0u; iter < 4u; ++iter) {
        if (th.root_finished) {
            if (!cap_gen_ws && is_ws(b)) {
                out.push_back(std::move(th));
            }
            return;
        }
        if (th.stack.empty()) return;

        PdaFrame& f = th.stack.back();

        /* 1. Dispatch frame */
        if (f.kind == PdaFrame::Kind::kDispatch) {
            if (is_ws(b)) {
                if (accept_ws(th)) out.push_back(std::move(th));
                return;
            }
            th.ws_run = 0u;
            const bool is_any =
                (f.node_idx == kAnyMarker) ||
                (nodes[static_cast<size_t>(f.node_idx)].kind == SchemaNode::Kind::kAny);
            const SchemaNode* nd =
                (f.node_idx >= 0) ? &nodes[static_cast<size_t>(f.node_idx)] : nullptr;

            if (b == '{') {
                if (!is_any && (!nd || nd->kind != SchemaNode::Kind::kObject)) return;
                f.kind      = PdaFrame::Kind::kObject;
                f.obj_phase = PdaFrame::ObjPhase::kAfterOpen;
                out.push_back(std::move(th));
                return;
            }
            if (b == '[') {
                if (!is_any && (!nd || nd->kind != SchemaNode::Kind::kArray)) return;
                f.kind      = PdaFrame::Kind::kArray;
                f.arr_phase = PdaFrame::ArrPhase::kAfterOpen;
                out.push_back(std::move(th));
                return;
            }
            if (b == '"') {
                if (!is_any && (!nd || nd->kind != SchemaNode::Kind::kString)) return;
                if (nd && nd->has_enum_strings && nd->enum_strings.empty()) return;
                f.kind = PdaFrame::Kind::kString;
                f.unrestricted_string = !nd || (!nd->has_enum_strings && nd->max_length == UINT32_MAX);
                out.push_back(std::move(th));
                return;
            }
            if (b == 't' || b == 'f') {
                if (!is_any && (!nd || nd->kind != SchemaNode::Kind::kBoolean)) return;
                f.kind           = PdaFrame::Kind::kLiteral;
                f.target_literal = (b == 't') ? "true" : "false";
                f.lit_pos        = 1u;
                out.push_back(std::move(th));
                return;
            }
            if (b == 'n') {
                if (!is_any && (!nd || nd->kind != SchemaNode::Kind::kNull)) return;
                f.kind           = PdaFrame::Kind::kLiteral;
                f.target_literal = "null";
                f.lit_pos        = 1u;
                out.push_back(std::move(th));
                return;
            }
            if (b == '-' || (b >= '0' && b <= '9')) {
                const bool ok_num =
                    is_any ||
                    (nd && (nd->kind == SchemaNode::Kind::kNumber ||
                            nd->kind == SchemaNode::Kind::kInteger));
                if (!ok_num) return;
                const bool int_only = (nd && nd->kind == SchemaNode::Kind::kInteger);
                const char c1 = static_cast<char>(b);
                if (!is_num_prefix_completable(nd, std::string_view(&c1, 1u), int_only)) {
                    return;
                }
                f.kind        = PdaFrame::Kind::kNumber;
                f.is_int_only = int_only;
                f.num_buf.assign(1u, c1);
                f.num_phase = (b == '-')   ? PdaFrame::NumPhase::kAfterMinus
                              : (b == '0') ? PdaFrame::NumPhase::kLeadingZero
                                           : PdaFrame::NumPhase::kIntDigits;
                out.push_back(std::move(th));
                return;
            }
            return;
        }

        /* 2. Exact literal */
        if (f.kind == PdaFrame::Kind::kLiteral) {
            if (f.lit_pos == 0u && is_ws(b)) {
                if (accept_ws(th)) out.push_back(std::move(th));
                return;
            }
            th.ws_run = 0u;
            if (f.lit_pos >= f.target_literal.size() ||
                static_cast<uint8_t>(f.target_literal[f.lit_pos]) != b) {
                return;
            }
            ++f.lit_pos;
            if (f.lit_pos == f.target_literal.size()) {
                if (!complete_top(th)) return;
            }
            out.push_back(std::move(th));
            return;
        }

        /* 3. JSON string */
        if (f.kind == PdaFrame::Kind::kString) {
            th.ws_run = 0u;
            const SchemaNode* nd =
                (f.node_idx >= 0) ? &nodes[static_cast<size_t>(f.node_idx)] : nullptr;

            auto check_enum_pfx = [&](const std::string& dec, bool exact) -> bool {
                if (!nd || !nd->has_enum_strings) return true;
                for (const std::string& cand : nd->enum_strings) {
                    if (exact) {
                        if (cand == dec) return true;
                    } else if (cand.size() >= dec.size() &&
                               std::memcmp(cand.data(), dec.data(), dec.size()) == 0) {
                        return true;
                    }
                }
                return false;
            };

            if (f.utf8_cont_rem > 0u) {
                if ((b & 0xC0u) != 0x80u) return;
                --f.utf8_cont_rem;
                if (nd && nd->has_enum_strings) {
                    f.str_decoded.push_back(static_cast<char>(b));
                    if (!check_enum_pfx(f.str_decoded, false)) return;
                }
                out.push_back(std::move(th));
                return;
            }

            if (f.str_esc == PdaFrame::StrEsc::kNormal) {
                if (b < 0x20u) return;
                if (b == '"') {
                    if (nd && (f.char_len < nd->min_length || f.char_len > nd->max_length)) {
                        return;
                    }
                    if (!check_enum_pfx(f.str_decoded, true)) return;
                    if (!complete_top(th)) return;
                    out.push_back(std::move(th));
                    return;
                }
                if (b == '\\') {
                    if (nd && f.char_len >= nd->max_length) return;
                    if (nd && nd->has_enum_strings) {
                        static constexpr char kEscOut[8] = {'"', '\\', '/', '\b', '\f', '\n', '\r', '\t'};
                        bool any_esc_ok = false;
                        for (char ec : kEscOut) {
                            std::string tmp = f.str_decoded;
                            tmp.push_back(ec);
                            if (check_enum_pfx(tmp, false)) {
                                any_esc_ok = true;
                                break;
                            }
                        }
                        if (!any_esc_ok) return;
                    }
                    f.str_esc = PdaFrame::StrEsc::kSlash;
                    out.push_back(std::move(th));
                    return;
                }
                if (nd && f.char_len >= nd->max_length) return;
                if (b < 0x80u) {
                    ++f.char_len;
                    if (nd && nd->has_enum_strings) {
                        f.str_decoded.push_back(static_cast<char>(b));
                        if (!check_enum_pfx(f.str_decoded, false)) return;
                    }
                } else if ((b & 0xE0u) == 0xC0u && b >= 0xC2u) {
                    f.utf8_cont_rem = 1u;
                    ++f.char_len;
                    if (nd && nd->has_enum_strings) {
                        f.str_decoded.push_back(static_cast<char>(b));
                        if (!check_enum_pfx(f.str_decoded, false)) return;
                    }
                } else if ((b & 0xF0u) == 0xE0u) {
                    f.utf8_cont_rem = 2u;
                    ++f.char_len;
                    if (nd && nd->has_enum_strings) {
                        f.str_decoded.push_back(static_cast<char>(b));
                        if (!check_enum_pfx(f.str_decoded, false)) return;
                    }
                } else if ((b & 0xF8u) == 0xF0u && b <= 0xF4u) {
                    f.utf8_cont_rem = 3u;
                    ++f.char_len;
                    if (nd && nd->has_enum_strings) {
                        f.str_decoded.push_back(static_cast<char>(b));
                        if (!check_enum_pfx(f.str_decoded, false)) return;
                    }
                } else {
                    return;
                }
                out.push_back(std::move(th));
                return;
            }

            if (f.str_esc == PdaFrame::StrEsc::kSlash) {
                char unesc = 0;
                switch (b) {
                    case '"':  unesc = '"';  break;
                    case '\\': unesc = '\\'; break;
                    case '/':  unesc = '/';  break;
                    case 'b':  unesc = '\b'; break;
                    case 'f':  unesc = '\f'; break;
                    case 'n':  unesc = '\n'; break;
                    case 'r':  unesc = '\r'; break;
                    case 't':  unesc = '\t'; break;
                    case 'u':
                        if (nd && nd->has_enum_strings) return;
                        f.str_esc     = PdaFrame::StrEsc::kUnicode;
                        f.esc_hex_cnt = 0u;
                        f.esc_hex_val = 0u;
                        out.push_back(std::move(th));
                        return;
                    default:
                        return;
                }
                f.str_esc = PdaFrame::StrEsc::kNormal;
                ++f.char_len;
                if (nd && nd->has_enum_strings) {
                    f.str_decoded.push_back(unesc);
                    if (!check_enum_pfx(f.str_decoded, false)) return;
                }
                out.push_back(std::move(th));
                return;
            }

            if (f.str_esc == PdaFrame::StrEsc::kUnicode) {
                const int nib = hex_nib(b);
                if (nib < 0) return;
                f.esc_hex_val = (f.esc_hex_val << 4u) | static_cast<uint32_t>(nib);
                ++f.esc_hex_cnt;
                if (f.esc_hex_cnt == 4u) {
                    f.str_esc = PdaFrame::StrEsc::kNormal;
                    ++f.char_len;
                    if (nd && nd->has_enum_strings) {
                        append_utf8_cp(f.esc_hex_val, f.str_decoded);
                        if (!check_enum_pfx(f.str_decoded, false)) return;
                    }
                }
                out.push_back(std::move(th));
                return;
            }
            return;
        }

        /* 4. JSON Number / Integer */
        if (f.kind == PdaFrame::Kind::kNumber) {
            const SchemaNode* nd =
                (f.node_idx >= 0) ? &nodes[static_cast<size_t>(f.node_idx)] : nullptr;
            bool consumed = false;
            PdaFrame::NumPhase next_phase = f.num_phase;

            switch (f.num_phase) {
                case PdaFrame::NumPhase::kAfterMinus:
                    if (b == '0') {
                        next_phase = PdaFrame::NumPhase::kLeadingZero;
                        consumed = true;
                    } else if (b >= '1' && b <= '9') {
                        next_phase = PdaFrame::NumPhase::kIntDigits;
                        consumed = true;
                    } else {
                        return;
                    }
                    break;
                case PdaFrame::NumPhase::kLeadingZero:
                    if (b >= '0' && b <= '9') return;
                    if (!f.is_int_only && b == '.') {
                        next_phase = PdaFrame::NumPhase::kAfterDot;
                        consumed = true;
                    } else if (!f.is_int_only && (b == 'e' || b == 'E')) {
                        next_phase = PdaFrame::NumPhase::kAfterExp;
                        consumed = true;
                    }
                    break;
                case PdaFrame::NumPhase::kIntDigits:
                    if (b >= '0' && b <= '9') {
                        consumed = true;
                    } else if (!f.is_int_only && b == '.') {
                        next_phase = PdaFrame::NumPhase::kAfterDot;
                        consumed = true;
                    } else if (!f.is_int_only && (b == 'e' || b == 'E')) {
                        next_phase = PdaFrame::NumPhase::kAfterExp;
                        consumed = true;
                    }
                    break;
                case PdaFrame::NumPhase::kAfterDot:
                    if (b >= '0' && b <= '9') {
                        next_phase = PdaFrame::NumPhase::kFracDigits;
                        consumed = true;
                    } else {
                        return;
                    }
                    break;
                case PdaFrame::NumPhase::kFracDigits:
                    if (b >= '0' && b <= '9') {
                        consumed = true;
                    } else if (b == 'e' || b == 'E') {
                        next_phase = PdaFrame::NumPhase::kAfterExp;
                        consumed = true;
                    }
                    break;
                case PdaFrame::NumPhase::kAfterExp:
                    if (b == '+' || b == '-') {
                        next_phase = PdaFrame::NumPhase::kAfterExpSgn;
                        consumed = true;
                    } else if (b >= '0' && b <= '9') {
                        next_phase = PdaFrame::NumPhase::kExpDigits;
                        consumed = true;
                    } else {
                        return;
                    }
                    break;
                case PdaFrame::NumPhase::kAfterExpSgn:
                    if (b >= '0' && b <= '9') {
                        next_phase = PdaFrame::NumPhase::kExpDigits;
                        consumed = true;
                    } else {
                        return;
                    }
                    break;
                case PdaFrame::NumPhase::kExpDigits:
                    if (b >= '0' && b <= '9') {
                        consumed = true;
                    }
                    break;
            }

            if (consumed) {
                std::string cand = f.num_buf;
                cand.push_back(static_cast<char>(b));
                if (!is_num_prefix_completable(nd, cand, f.is_int_only)) return;
                f.num_buf   = std::move(cand);
                f.num_phase = next_phase;
                th.ws_run   = 0u;
                out.push_back(std::move(th));
                return;
            }

            if (!is_num_accepting(f.num_phase)) return;
            if (nd && !check_num_bounds(*nd, f.num_buf)) return;
            if (!complete_top(th)) return;
            continue;
        }

        /* 5. JSON Array */
        if (f.kind == PdaFrame::Kind::kArray) {
            const SchemaNode* nd =
                (f.node_idx >= 0 &&
                 nodes[static_cast<size_t>(f.node_idx)].kind == SchemaNode::Kind::kArray)
                    ? &nodes[static_cast<size_t>(f.node_idx)]
                    : nullptr;

            auto elem_schema = [&](uint32_t idx) -> int32_t {
                if (!nd) return kAnyMarker;
                if (idx < nd->prefix_items.size()) return nd->prefix_items[idx];
                if (!nd->allow_extra_items) return -3;
                return (nd->items_schema_idx >= 0) ? nd->items_schema_idx : kAnyMarker;
            };

            if (f.arr_phase == PdaFrame::ArrPhase::kAfterOpen) {
                if (is_ws(b)) {
                    if (accept_ws(th)) out.push_back(std::move(th));
                    return;
                }
                th.ws_run = 0u;
                if (b == ']') {
                    if (nd && nd->min_items > 0u) return;
                    if (!complete_top(th)) return;
                    out.push_back(std::move(th));
                    return;
                }
                if (nd && nd->max_items == 0u) return;
                const int32_t cidx = elem_schema(0u);
                if (cidx == -3) return;
                PdaFrame child{};
                child.kind     = PdaFrame::Kind::kDispatch;
                child.node_idx = cidx;
                th.stack.push_back(std::move(child));
                std::vector<PdaThread> sub{std::move(th)};
                expand_top_choices(nodes, sub);
                for (auto& sth : sub) step_pda_byte(nodes, std::move(sth), b, cap_gen_ws, out);
                return;
            }

            if (f.arr_phase == PdaFrame::ArrPhase::kAfterElem) {
                if (is_ws(b)) {
                    if (accept_ws(th)) out.push_back(std::move(th));
                    return;
                }
                th.ws_run = 0u;
                if (b == ']') {
                    if (nd && f.elem_count < nd->min_items) return;
                    if (!complete_top(th)) return;
                    out.push_back(std::move(th));
                    return;
                }
                if (b == ',') {
                    if (nd && f.elem_count >= nd->max_items) return;
                    if (elem_schema(f.elem_count) == -3) return;
                    f.arr_phase = PdaFrame::ArrPhase::kExpectElem;
                    out.push_back(std::move(th));
                    return;
                }
                return;
            }

            if (f.arr_phase == PdaFrame::ArrPhase::kExpectElem) {
                if (is_ws(b)) {
                    if (accept_ws(th)) out.push_back(std::move(th));
                    return;
                }
                th.ws_run = 0u;
                const int32_t cidx = elem_schema(f.elem_count);
                if (cidx == -3) return;
                PdaFrame child{};
                child.kind     = PdaFrame::Kind::kDispatch;
                child.node_idx = cidx;
                th.stack.push_back(std::move(child));
                std::vector<PdaThread> sub{std::move(th)};
                expand_top_choices(nodes, sub);
                for (auto& sth : sub) step_pda_byte(nodes, std::move(sth), b, cap_gen_ws, out);
                return;
            }
            return;
        }

        /* 6. JSON Object */
        if (f.kind == PdaFrame::Kind::kObject) {
            const SchemaNode* nd =
                (f.node_idx >= 0 &&
                 nodes[static_cast<size_t>(f.node_idx)].kind == SchemaNode::Kind::kObject)
                    ? &nodes[static_cast<size_t>(f.node_idx)]
                    : nullptr;

            auto can_close = [&]() noexcept -> bool {
                if (!nd) return true;
                if ((f.seen_props_mask & nd->required_mask) != nd->required_mask) return false;
                if (f.prop_count < nd->min_properties || f.prop_count > nd->max_properties) {
                    return false;
                }
                return true;
            };

            auto key_pfx_ok = [&](const std::string& key, bool exact) -> bool {
                if (!nd || nd->allow_additional) return true;
                for (size_t pi = 0u; pi < nd->properties.size(); ++pi) {
                    if (pi < 64u && ((f.seen_props_mask >> pi) & 1ULL) != 0ULL) continue;
                    const std::string& pn = nd->properties[pi].name;
                    if (exact) {
                        if (pn == key) return true;
                    } else if (pn.size() >= key.size() &&
                               std::memcmp(pn.data(), key.data(), key.size()) == 0) {
                        return true;
                    }
                }
                return false;
            };

            if (f.obj_phase == PdaFrame::ObjPhase::kAfterOpen ||
                f.obj_phase == PdaFrame::ObjPhase::kAfterComma) {
                const bool allow_close = (f.obj_phase == PdaFrame::ObjPhase::kAfterOpen);
                if (is_ws(b)) {
                    if (accept_ws(th)) out.push_back(std::move(th));
                    return;
                }
                th.ws_run = 0u;
                if (allow_close && b == '}') {
                    if (!can_close()) return;
                    if (!complete_top(th)) return;
                    out.push_back(std::move(th));
                    return;
                }
                if (b == '"') {
                    if (nd && f.prop_count >= nd->max_properties) return;
                    if (!key_pfx_ok("", false)) return;
                    f.obj_phase       = PdaFrame::ObjPhase::kInKey;
                    f.key_accum.clear();
                    f.key_in_escape   = false;
                    f.key_unicode_rem = 0u;
                    out.push_back(std::move(th));
                    return;
                }
                return;
            }

            if (f.obj_phase == PdaFrame::ObjPhase::kInKey) {
                th.ws_run = 0u;
                if (f.key_unicode_rem > 0u) {
                    if (hex_nib(b) < 0) return;
                    --f.key_unicode_rem;
                    out.push_back(std::move(th));
                    return;
                }
                if (f.key_in_escape) {
                    f.key_in_escape = false;
                    switch (b) {
                        case '"':  f.key_accum.push_back('"');  break;
                        case '\\': f.key_accum.push_back('\\'); break;
                        case '/':  f.key_accum.push_back('/');  break;
                        case 'b':  f.key_accum.push_back('\b'); break;
                        case 'f':  f.key_accum.push_back('\f'); break;
                        case 'n':  f.key_accum.push_back('\n'); break;
                        case 'r':  f.key_accum.push_back('\r'); break;
                        case 't':  f.key_accum.push_back('\t'); break;
                        case 'u':
                            if (nd && !nd->allow_additional) return;
                            f.key_unicode_rem = 4u;
                            out.push_back(std::move(th));
                            return;
                        default:   return;
                    }
                    if (!key_pfx_ok(f.key_accum, false)) return;
                    out.push_back(std::move(th));
                    return;
                }
                if (b < 0x20u) return;
                if (b == '\\') {
                    if (nd && !nd->allow_additional) {
                        static constexpr char kEscOut[8] = {'"', '\\', '/', '\b', '\f', '\n', '\r', '\t'};
                        bool any_esc_ok = false;
                        for (char ec : kEscOut) {
                            std::string tmp = f.key_accum;
                            tmp.push_back(ec);
                            if (key_pfx_ok(tmp, false)) {
                                any_esc_ok = true;
                                break;
                            }
                        }
                        if (!any_esc_ok) return;
                    }
                    f.key_in_escape = true;
                    out.push_back(std::move(th));
                    return;
                }
                if (b == '"') {
                    if (!key_pfx_ok(f.key_accum, true)) return;
                    f.obj_phase = PdaFrame::ObjPhase::kAfterKey;
                    out.push_back(std::move(th));
                    return;
                }
                if (f.key_accum.size() >= 256u) return;
                f.key_accum.push_back(static_cast<char>(b));
                if (!key_pfx_ok(f.key_accum, false)) return;
                out.push_back(std::move(th));
                return;
            }

            if (f.obj_phase == PdaFrame::ObjPhase::kAfterKey) {
                if (is_ws(b)) {
                    if (accept_ws(th)) out.push_back(std::move(th));
                    return;
                }
                th.ws_run = 0u;
                if (b != ':') return;

                int32_t prop_schema = kAnyMarker;
                if (nd) {
                    bool found = false;
                    for (size_t pi = 0u; pi < nd->properties.size(); ++pi) {
                        if (nd->properties[pi].name == f.key_accum) {
                            if (pi < 64u) {
                                if (((f.seen_props_mask >> pi) & 1ULL) != 0ULL) return;
                                f.seen_props_mask |= (1ULL << pi);
                            }
                            prop_schema = nd->properties[pi].schema_idx;
                            found = true;
                            break;
                        }
                    }
                    if (!found) {
                        if (!nd->allow_additional) return;
                        prop_schema = (nd->additional_schema_idx >= 0)
                                          ? nd->additional_schema_idx
                                          : kAnyMarker;
                    }
                }
                ++f.prop_count;
                f.key_accum.clear();

                PdaFrame child{};
                child.kind     = PdaFrame::Kind::kDispatch;
                child.node_idx = prop_schema;
                th.stack.push_back(std::move(child));

                std::vector<PdaThread> sub{std::move(th)};
                expand_top_choices(nodes, sub);
                out.insert(out.end(),
                           std::make_move_iterator(sub.begin()),
                           std::make_move_iterator(sub.end()));
                return;
            }

            if (f.obj_phase == PdaFrame::ObjPhase::kAfterValue) {
                if (is_ws(b)) {
                    if (accept_ws(th)) out.push_back(std::move(th));
                    return;
                }
                th.ws_run = 0u;
                if (b == '}') {
                    if (!can_close()) return;
                    if (!complete_top(th)) return;
                    out.push_back(std::move(th));
                    return;
                }
                if (b == ',') {
                    if (nd && f.prop_count >= nd->max_properties) return;
                    if (nd && !nd->allow_additional &&
                        nd->properties.size() <= 64u &&
                        f.prop_count >= nd->properties.size()) {
                        return;
                    }
                    f.obj_phase = PdaFrame::ObjPhase::kAfterComma;
                    out.push_back(std::move(th));
                    return;
                }
                return;
            }
            return;
        }
        return;
    }
}

bool is_pda_thread_complete(
    const std::vector<SchemaNode>& nodes,
    const PdaThread& th) noexcept
{
    if (th.root_finished) return true;
    if (th.stack.size() == 1u && th.stack[0].kind == PdaFrame::Kind::kNumber) {
        const PdaFrame& f = th.stack[0];
        if (!is_num_accepting(f.num_phase)) return false;
        if (f.node_idx >= 0) {
            return check_num_bounds(nodes[static_cast<size_t>(f.node_idx)], f.num_buf);
        }
        return true;
    }
    return false;
}

bool base64_decode_piece(std::string_view b64, std::string& out) {
    static constexpr int8_t kLut[256] = {
        -1,-1,-1,-1,-1,-1,-1,-1,-1,-1,-1,-1,-1,-1,-1,-1,
        -1,-1,-1,-1,-1,-1,-1,-1,-1,-1,-1,-1,-1,-1,-1,-1,
        -1,-1,-1,-1,-1,-1,-1,-1,-1,-1,-1,62,-1,-1,-1,63,
        52,53,54,55,56,57,58,59,60,61,-1,-1,-1,-2,-1,-1,
        -1, 0, 1, 2, 3, 4, 5, 6, 7, 8, 9,10,11,12,13,14,
        15,16,17,18,19,20,21,22,23,24,25,-1,-1,-1,-1,-1,
        -1,26,27,28,29,30,31,32,33,34,35,36,37,38,39,40,
        41,42,43,44,45,46,47,48,49,50,51,-1,-1,-1,-1,-1,
        -1,-1,-1,-1,-1,-1,-1,-1,-1,-1,-1,-1,-1,-1,-1,-1,
        -1,-1,-1,-1,-1,-1,-1,-1,-1,-1,-1,-1,-1,-1,-1,-1,
        -1,-1,-1,-1,-1,-1,-1,-1,-1,-1,-1,-1,-1,-1,-1,-1,
        -1,-1,-1,-1,-1,-1,-1,-1,-1,-1,-1,-1,-1,-1,-1,-1,
        -1,-1,-1,-1,-1,-1,-1,-1,-1,-1,-1,-1,-1,-1,-1,-1,
        -1,-1,-1,-1,-1,-1,-1,-1,-1,-1,-1,-1,-1,-1,-1,-1,
        -1,-1,-1,-1,-1,-1,-1,-1,-1,-1,-1,-1,-1,-1,-1,-1,
        -1,-1,-1,-1,-1,-1,-1,-1,-1,-1,-1,-1,-1,-1,-1,-1
    };
    out.clear();
    uint32_t acc = 0u;
    int bits = 0;
    for (unsigned char c : b64) {
        const int8_t v = kLut[c];
        if (v == -2) break;
        if (v < 0) return false;
        acc = (acc << 6u) | static_cast<uint32_t>(v);
        bits += 6;
        if (bits >= 8) {
            bits -= 8;
            out.push_back(static_cast<char>((acc >> bits) & 0xFFu));
        }
    }
    return true;
}

} // namespace

/* ============================================================================
 * 3. EngineVocabTable Implementation (Matches TiktokenTokenizer::build_synthetic 1:1)
 * ============================================================================ */

inline uint32_t model_base_bpe_vocab(const S16ModelConfig& cfg) noexcept {
    return (cfg.bos_token_id > 0 && static_cast<uint32_t>(cfg.bos_token_id) <= cfg.vocab_size)
               ? static_cast<uint32_t>(cfg.bos_token_id)
               : cfg.vocab_size;
}

void EngineVocabTable::register_specials(const S16ModelConfig& cfg) {
    auto reg = [&](int32_t id, const char* lit) {
        if (id >= 0 && static_cast<uint32_t>(id) < id_to_bytes_.size()) {
            id_to_bytes_[static_cast<size_t>(id)]   = lit;
            token_defined_[static_cast<size_t>(id)] = 1u;
        }
    };
    reg(cfg.bos_token_id,               "[BOS]");
    reg(S16_TOK_LEGACY_EOS < static_cast<int32_t>(cfg.vocab_size) ? S16_TOK_LEGACY_EOS
                                                                   : (cfg.bos_token_id + 1),
        "[EOS]");
    reg(cfg.eos_token_id,               "<|end_of_msg|>");
    reg(cfg.xtml_open_token_id,         "<|open|>");
    reg(cfg.xtml_close_token_id,        "<|close|>");
    reg(cfg.xtml_sep_token_id,          "<|sep|>");
    if (cfg.media_placeholder_token_id >= 3) {
        reg(cfg.media_placeholder_token_id - 3, "<|media_begin|>");
        reg(cfg.media_placeholder_token_id - 2, "<|media_content|>");
        reg(cfg.media_placeholder_token_id - 1, "<|media_end|>");
    }
    reg(cfg.media_placeholder_token_id, "<|media_pad|>");
    reg(cfg.pad_token_id,               "");
}

void EngineVocabTable::init_synthetic_for_model(
    const S16ModelConfig& cfg,
    uint32_t active_merges)
{
    vocab_size_     = cfg.vocab_size;
    base_bpe_vocab_ = model_base_bpe_vocab(cfg);
    id_to_bytes_.assign(vocab_size_, std::string{});
    token_defined_.assign(vocab_size_, 0u);

    const uint32_t max_bpe      = base_bpe_vocab_;
    const uint32_t target_vocab = std::min<uint32_t>(max_bpe, 256u + active_merges);

    std::unordered_map<std::string, uint32_t> seen;
    seen.reserve(target_vocab + 64u);

    for (uint32_t b = 0u; b < 256u && b < max_bpe; ++b) {
        std::string s(1u, static_cast<char>(b));
        seen.emplace(s, b);
        id_to_bytes_[b]   = std::move(s);
        token_defined_[b] = 1u;
    }

    uint32_t next_rank = 256u;
    auto add_word_chain = [&](std::string_view word) {
        if (word.size() < 2u || next_rank >= target_vocab) return;
        std::string cur_bytes(1u, word[0]);
        for (size_t i = 1u; i < word.size() && next_rank < target_vocab; ++i) {
            cur_bytes.push_back(word[i]);
            if (seen.find(cur_bytes) == seen.end()) {
                const uint32_t assigned = next_rank++;
                seen.emplace(cur_bytes, assigned);
                id_to_bytes_[assigned]   = cur_bytes;
                token_defined_[assigned] = 1u;
            }
        }
    };

    static constexpr std::string_view kPriorityWords[] = {
        "think", "response", "message", "system", "user", "assistant",
        "tools", "tool", "call", "argument", "json",
        " role", " type", " key", " index", " name",
        "=\"", "\"\n", "```", "json\n",
        "string", "number", "boolean", "object", "array", "null",
        "true", "false", "low", "medium", "high", "max",
        "tool-declare", "thinking-effort", "tool-choice", "response-format",
        " the", " and", " for", " with", " that", " this", " from", " have",
        " return", " def", " class", " import", " const", " int", " float",
        " print", " function", " description", " parameters", " properties",
        " required", " schema", " result", " value", " error", " status",
        "  ", "    ", "\n\n", "{\"", "\":", "\",\"", "\"}", "]}", ": "
    };

    for (std::string_view w : kPriorityWords) {
        if (next_rank >= target_vocab) break;
        add_word_chain(w);
    }

    for (uint32_t a = 32u; a < 127u && next_rank < target_vocab; ++a) {
        for (uint32_t b = 32u; b < 127u && next_rank < target_vocab; ++b) {
            char pair_ch[2] = {static_cast<char>(a), static_cast<char>(b)};
            std::string s(pair_ch, 2u);
            if (seen.find(s) == seen.end()) {
                const uint32_t assigned = next_rank++;
                seen.emplace(s, assigned);
                id_to_bytes_[assigned]   = std::move(s);
                token_defined_[assigned] = 1u;
            }
        }
    }

    register_specials(cfg);
}

void EngineVocabTable::init_for_model(
    const S16ModelConfig& cfg,
    const char* optional_pack_path)
{
    if (optional_pack_path && optional_pack_path[0] != '\0') {
        std::string p(optional_pack_path);
        const size_t sl = p.find_last_of("/\\");
        const std::string cand =
            (sl != std::string::npos) ? (p.substr(0u, sl + 1u) + "tiktoken.model")
                                      : std::string("tiktoken.model");
        std::ifstream ifs(cand, std::ios::binary);
        if (ifs) {
            vocab_size_     = cfg.vocab_size;
            base_bpe_vocab_ = model_base_bpe_vocab(cfg);
            id_to_bytes_.assign(vocab_size_, std::string{});
            token_defined_.assign(vocab_size_, 0u);
            std::string line;
            std::string decoded;
            size_t loaded = 0u;
            while (std::getline(ifs, line)) {
                if (!line.empty() && line.back() == '\r') line.pop_back();
                if (line.empty()) continue;
                const size_t sp = line.find(' ');
                if (sp == std::string::npos || sp == 0u || sp + 1u >= line.size()) continue;
                if (!base64_decode_piece(std::string_view(line).substr(0u, sp), decoded)) continue;
                char* endp = nullptr;
                const unsigned long r = std::strtoul(line.c_str() + sp + 1u, &endp, 10);
                if (r < base_bpe_vocab_) {
                    id_to_bytes_[r]   = decoded;
                    token_defined_[r] = 1u;
                    ++loaded;
                }
            }
            if (loaded > 0u) {
                register_specials(cfg);
                return;
            }
        }
    }
    init_synthetic_for_model(cfg, 2048u);
}

/* ============================================================================
 * 4. EngineJsonSchemaGrammar & EngineDeferredGrammarState Implementation
 * ============================================================================ */

// The HTTP layer supplies the same normalized function descriptors for all APIs.
// A call is a sequence of XTML headers and separately constrained JSON values.
// Branch-local cursors share this immutable plan across speculative siblings.
using SchemaPtr = std::shared_ptr<const EngineJsonSchemaGrammar>;

struct ToolPlan {
    struct Field {
        std::string attr;
        bool required;
        SchemaPtr schema;
        std::vector<std::string> types;
    };
    struct Function {
        std::string attr;
        std::vector<Field> fields;
        SchemaPtr object;
        bool raw_object = false;
        size_t min_fields = 0;
        size_t max_fields = SIZE_MAX;
    };
    std::vector<Function> functions;
    bool required = false;
    bool parallel = true;
};

static std::string tool_attr(std::string_view name) {
    std::string out;
    for (char c : name) {
        if (c == '&') out += "&amp;";
        else if (c == '"') out += "&quot;";
        else out += c;
    }
    return out;
}

struct ToolCursor {
    enum class Step { Text, AfterText, Calls, Fields, Value, AfterObject, AfterTools, Done };
    struct Tag {
        std::string header;
        Step next;
        size_t index = 0;
        std::string type{};
    };
    std::shared_ptr<const ToolPlan> plan;
    Step step = Step::Text;
    size_t calls = 0, function = 0;
    std::vector<bool> used;
    std::vector<Tag> headers;
    std::string prefix, type;
    SchemaPtr schema;
    std::shared_ptr<EngineJsonSchemaGrammar::PdaState> value;
    bool started = false;

    bool can_close_value() const;
    std::vector<Tag> tags(bool open) const;
    bool consume(const S16ModelConfig&, const EngineVocabTable&, int32_t);
    uint32_t mask(const S16ModelConfig&, const EngineVocabTable&, std::vector<uint8_t>&) const;
};

struct EngineJsonSchemaGrammar::PdaState {
    ToolCursor tool{};
    std::vector<PdaThread> threads{};
    bool                   is_root_one_of = false;
};

struct EngineJsonSchemaGrammar::Impl {
    std::shared_ptr<const ToolPlan> tools;
    std::vector<SchemaNode> nodes{};
    int32_t                 root_idx = -1;

    int32_t compile_node(
        const SchemaJson& nj,
        const SchemaJson& root,
        uint32_t depth,
        std::string* out_err)
    {
        if (depth > 64u) {
            if (out_err) *out_err = "JSON Schema depth exceeded 64";
            return -1;
        }
        if (nj.is_bool()) {
            if (!nj.b_val) {
                if (out_err) *out_err = "Unsatisfiable `false` JSON Schema";
                return -1;
            }
            SchemaNode any_nd{};
            any_nd.kind = SchemaNode::Kind::kAny;
            const int32_t idx = static_cast<int32_t>(nodes.size());
            nodes.push_back(std::move(any_nd));
            return idx;
        }
        if (!nj.is_object()) {
            if (out_err) *out_err = "JSON Schema node must be object or boolean";
            return -1;
        }

        if (const SchemaJson* rv = nj.find("$ref"); rv && rv->is_string()) {
            const SchemaJson* target = resolve_ref(rv->str_val, root);
            if (!target) {
                if (out_err) *out_err = "Unresolvable JSON Schema $ref";
                return -1;
            }
            return compile_node(*target, root, depth + 1u, out_err);
        }

        for (const char* kw : {"anyOf", "oneOf"}) {
            if (const SchemaJson* opts = nj.find(kw); opts && opts->is_array()) {
                if (opts->arr_val.empty()) {
                    if (out_err) *out_err = "Empty anyOf/oneOf";
                    return -1;
                }
                const int32_t my_idx = static_cast<int32_t>(nodes.size());
                SchemaNode ch{};
                ch.kind = (std::strcmp(kw, "oneOf") == 0)
                              ? SchemaNode::Kind::kOneOf
                              : SchemaNode::Kind::kAnyOf;
                nodes.push_back(std::move(ch));
                std::vector<int32_t> br;
                // Match the HTTP validator. An object union's alternatives
                // inherit the common property schemas and required keys.
                const auto* type = nj.find("type");
                const bool object_type = type && type->is_string() && type->str_val == "object";
                const bool object_union = object_type || nj.contains("properties") ||
                    nj.contains("required") || nj.contains("additionalProperties");
                SchemaJson common;
                if (object_union) {
                    common = nj;
                    common.erase(kw);
                }
                for (const auto& opt : opts->arr_val) {
                    const SchemaJson* arm = &opt;
                    SchemaJson merged;
                    if (object_union) {
                        if (const auto* ref = opt.find("$ref"); ref && ref->is_string()) {
                            arm = resolve_ref(ref->str_val, root);
                            if (!arm) {
                                if (out_err) *out_err = "Unresolvable object union reference";
                                return -1;
                            }
                        }
                        if (arm->is_bool() && !arm->b_val) continue;
                        const auto* branch_type = arm->find("type");
                        if (object_type && branch_type && branch_type->is_string() &&
                            branch_type->str_val != "object") continue;
                        if (!arm->is_object() && !arm->is_bool()) {
                            if (out_err) *out_err = "Invalid object union branch";
                            return -1;
                        }
                        merged = common;
                        SchemaJson all;
                        if (const auto* prev = merged.find("allOf")) all = *prev;
                        all.type = SchemaJson::Type::kArray;
                        all.arr_val.push_back(*arm);
                        merged.set("allOf", std::move(all));
                        arm = &merged;
                    }
                    const int32_t ci = compile_node(*arm, root, depth + 1u, out_err);
                    if (ci < 0) return -1;
                    br.push_back(ci);
                }
                if (br.empty()) {
                    if (out_err) *out_err = "No compatible object union branch";
                    return -1;
                }
                nodes[static_cast<size_t>(my_idx)].branch_indices = std::move(br);
                return my_idx;
            }
        }

        if (const SchemaJson* all_of = nj.find("allOf"); all_of && all_of->is_array()) {
            SchemaJson merged = nj;
            merged.erase("allOf");
            for (const auto& sub : all_of->arr_val) {
                const SchemaJson* res = &sub;
                if (sub.is_object()) {
                    if (const SchemaJson* r = sub.find("$ref"); r && r->is_string()) {
                        if (const SchemaJson* t = resolve_ref(r->str_val, root)) res = t;
                    }
                }
                if (res->is_object()) {
                    for (const auto& kv : res->obj_val) {
                        if (kv.first == "properties" && merged.contains("properties")) {
                            SchemaJson props = *merged.find("properties");
                            for (const auto& [name, value] : kv.second.obj_val) {
                                const auto* prior = props.find(name);
                                if (prior && prior->is_object() && value.is_object()) {
                                    SchemaJson all, refinement;
                                    all.type = SchemaJson::Type::kArray;
                                    all.arr_val = {*prior, value};
                                    refinement.set("allOf", std::move(all));
                                    props.set(name, std::move(refinement));
                                } else {
                                    props.set(name, value);
                                }
                            }
                            merged.set("properties", std::move(props));
                        } else if (kv.first == "required" && merged.contains("required")) {
                            SchemaJson reqs = *merged.find("required");
                            for (const auto& rv : kv.second.arr_val) reqs.arr_val.push_back(rv);
                            merged.set("required", std::move(reqs));
                        } else if (!merged.contains(kv.first) ||
                                   (kv.first == "additionalProperties" && kv.second.is_bool() && !kv.second.b_val)) {
                            merged.set(kv.first, kv.second);
                        } else if (kv.second.is_number()) {
                            const double before = merged.find(kv.first)->num_val;
                            const double after = kv.second.num_val;
                            if ((kv.first.starts_with("min") && after > before) ||
                                (kv.first.starts_with("max") && after < before)) merged.set(kv.first, kv.second);
                        }
                    }
                }
            }
            return compile_node(merged, root, depth + 1u, out_err);
        }

        if (const SchemaJson* cv = nj.find("const"); cv != nullptr) {
            SchemaNode nd{};
            if (cv->is_string()) {
                nd.kind = SchemaNode::Kind::kString;
                nd.has_enum_strings = true;
                nd.enum_strings.push_back(cv->str_val);
            } else {
                nd.kind = SchemaNode::Kind::kEnum;
                nd.enum_literals.push_back(cv->dump_sorted_compact());
            }
            const int32_t idx = static_cast<int32_t>(nodes.size());
            nodes.push_back(std::move(nd));
            return idx;
        }

        if (const SchemaJson* ev = nj.find("enum"); ev && ev->is_array()) {
            if (ev->arr_val.empty()) {
                if (out_err) *out_err = "Empty enum";
                return -1;
            }
            bool all_str = true;
            for (const auto& it : ev->arr_val) {
                if (!it.is_string()) { all_str = false; break; }
            }
            SchemaNode nd{};
            if (all_str) {
                nd.kind = SchemaNode::Kind::kString;
                nd.has_enum_strings = true;
                for (const auto& it : ev->arr_val) nd.enum_strings.push_back(it.str_val);
            } else {
                nd.kind = SchemaNode::Kind::kEnum;
                for (const auto& it : ev->arr_val) nd.enum_literals.push_back(it.dump_sorted_compact());
            }
            const int32_t idx = static_cast<int32_t>(nodes.size());
            nodes.push_back(std::move(nd));
            return idx;
        }

        const SchemaJson* tf = nj.find("type");
        if (tf && tf->is_array()) {
            if (tf->arr_val.empty()) return -1;
            const int32_t my_idx = static_cast<int32_t>(nodes.size());
            SchemaNode ch{};
            ch.kind = SchemaNode::Kind::kAnyOf;
            nodes.push_back(std::move(ch));
            std::vector<int32_t> br;
            for (const auto& tv : tf->arr_val) {
                if (!tv.is_string()) continue;
                SchemaJson sub = nj;
                sub.set("type", tv);
                const int32_t bi = compile_node(sub, root, depth + 1u, out_err);
                if (bi < 0) return -1;
                br.push_back(bi);
            }
            nodes[static_cast<size_t>(my_idx)].branch_indices = std::move(br);
            return my_idx;
        }

        std::string tname = (tf && tf->is_string()) ? tf->str_val : "";
        if (tname.empty()) {
            if (nj.contains("properties") || nj.contains("required") || nj.contains("additionalProperties")) {
                tname = "object";
            } else if (nj.contains("items") || nj.contains("prefixItems")) {
                tname = "array";
            } else if (nj.contains("minLength") || nj.contains("maxLength")) {
                tname = "string";
            } else if (nj.contains("minimum") || nj.contains("maximum") ||
                       nj.contains("exclusiveMinimum") || nj.contains("exclusiveMaximum")) {
                tname = "number";
            }
        }

        const int32_t my_idx = static_cast<int32_t>(nodes.size());
        nodes.emplace_back();

        if (tname == "object") {
            nodes[static_cast<size_t>(my_idx)].kind = SchemaNode::Kind::kObject;
            if (const SchemaJson* mp = nj.find("minProperties"); mp && mp->is_number()) {
                nodes[static_cast<size_t>(my_idx)].min_properties =
                    static_cast<uint32_t>(std::max<double>(0.0, mp->num_val));
            }
            if (const SchemaJson* xp = nj.find("maxProperties"); xp && xp->is_number()) {
                nodes[static_cast<size_t>(my_idx)].max_properties =
                    static_cast<uint32_t>(std::max<double>(0.0, xp->num_val));
            }

            std::vector<std::string> req_names;
            if (const SchemaJson* rq = nj.find("required"); rq && rq->is_array()) {
                for (const auto& r : rq->arr_val) {
                    if (r.is_string()) req_names.push_back(r.str_val);
                }
            }

            std::vector<CompiledProp> cprops;
            uint64_t rmask = 0ULL;
            if (const SchemaJson* pr = nj.find("properties"); pr && pr->is_object()) {
                for (const auto& kv : pr->obj_val) {
                    const int32_t pi = compile_node(kv.second, root, depth + 1u, out_err);
                    if (pi < 0) return -1;
                    const bool is_req =
                        std::find(req_names.begin(), req_names.end(), kv.first) != req_names.end();
                    const size_t slot = cprops.size();
                    if (is_req && slot < 64u) rmask |= (1ULL << slot);
                    cprops.push_back(CompiledProp{kv.first, pi, is_req});
                }
            }
            for (const auto& rn : req_names) {
                bool ex = false;
                for (const auto& cp : cprops) {
                    if (cp.name == rn) { ex = true; break; }
                }
                if (!ex) {
                    SchemaJson true_j;
                    true_j.type  = SchemaJson::Type::kBool;
                    true_j.b_val = true;
                    const int32_t ai = compile_node(true_j, root, depth + 1u, out_err);
                    const size_t slot = cprops.size();
                    if (slot < 64u) rmask |= (1ULL << slot);
                    cprops.push_back(CompiledProp{rn, ai, true});
                }
            }

            bool allow_add = true;
            int32_t add_idx = -1;
            if (const SchemaJson* ap = nj.find("additionalProperties"); ap != nullptr) {
                if (ap->is_bool()) {
                    allow_add = ap->b_val;
                } else if (ap->is_object()) {
                    allow_add = true;
                    add_idx   = compile_node(*ap, root, depth + 1u, out_err);
                    if (add_idx < 0) return -1;
                }
            }

            auto& self = nodes[static_cast<size_t>(my_idx)];
            self.properties            = std::move(cprops);
            self.required_mask         = rmask;
            self.allow_additional      = allow_add;
            self.additional_schema_idx = add_idx;
            return my_idx;
        }

        if (tname == "array") {
            nodes[static_cast<size_t>(my_idx)].kind = SchemaNode::Kind::kArray;
            if (const SchemaJson* mi = nj.find("minItems"); mi && mi->is_number()) {
                nodes[static_cast<size_t>(my_idx)].min_items =
                    static_cast<uint32_t>(std::max<double>(0.0, mi->num_val));
            }
            if (const SchemaJson* xi = nj.find("maxItems"); xi && xi->is_number()) {
                nodes[static_cast<size_t>(my_idx)].max_items =
                    static_cast<uint32_t>(std::max<double>(0.0, xi->num_val));
            }
            std::vector<int32_t> pitems;
            if (const SchemaJson* pfx = nj.find("prefixItems"); pfx && pfx->is_array()) {
                for (const auto& el : pfx->arr_val) {
                    const int32_t ei = compile_node(el, root, depth + 1u, out_err);
                    if (ei < 0) return -1;
                    pitems.push_back(ei);
                }
            }
            int32_t items_idx = -1;
            bool allow_extra  = true;
            if (const SchemaJson* it = nj.find("items"); it != nullptr) {
                if (it->is_bool()) {
                    allow_extra = it->b_val;
                } else if (it->is_object()) {
                    items_idx = compile_node(*it, root, depth + 1u, out_err);
                    if (items_idx < 0) return -1;
                }
            }
            auto& self = nodes[static_cast<size_t>(my_idx)];
            self.prefix_items      = std::move(pitems);
            self.items_schema_idx  = items_idx;
            self.allow_extra_items = allow_extra;
            return my_idx;
        }

        if (tname == "string") {
            auto& self = nodes[static_cast<size_t>(my_idx)];
            self.kind = SchemaNode::Kind::kString;
            if (const SchemaJson* ml = nj.find("minLength"); ml && ml->is_number()) {
                self.min_length = static_cast<uint32_t>(std::max<double>(0.0, ml->num_val));
            }
            if (const SchemaJson* xl = nj.find("maxLength"); xl && xl->is_number()) {
                self.max_length = static_cast<uint32_t>(std::max<double>(0.0, xl->num_val));
            }
            return my_idx;
        }

        if (tname == "number" || tname == "integer") {
            auto& self = nodes[static_cast<size_t>(my_idx)];
            self.kind = (tname == "integer") ? SchemaNode::Kind::kInteger : SchemaNode::Kind::kNumber;
            if (const SchemaJson* mv = nj.find("minimum"); mv && mv->is_number()) {
                self.has_minimum   = true;
                self.exclusive_min = false;
                self.minimum       = mv->num_val;
            }
            if (const SchemaJson* em = nj.find("exclusiveMinimum"); em != nullptr) {
                if (em->is_number()) {
                    self.has_minimum   = true;
                    self.exclusive_min = true;
                    self.minimum       = em->num_val;
                } else if (em->is_bool() && em->b_val && self.has_minimum) {
                    self.exclusive_min = true;
                }
            }
            if (const SchemaJson* xv = nj.find("maximum"); xv && xv->is_number()) {
                self.has_maximum   = true;
                self.exclusive_max = false;
                self.maximum       = xv->num_val;
            }
            if (const SchemaJson* ex = nj.find("exclusiveMaximum"); ex != nullptr) {
                if (ex->is_number()) {
                    self.has_maximum   = true;
                    self.exclusive_max = true;
                    self.maximum       = ex->num_val;
                } else if (ex->is_bool() && ex->b_val && self.has_maximum) {
                    self.exclusive_max = true;
                }
            }
            if (const SchemaJson* mu = nj.find("multipleOf"); mu && mu->is_number()) {
                self.has_multiple_of = true;
                self.multiple_of     = mu->num_val;
            }
            return my_idx;
        }

        if (tname == "boolean") {
            nodes[static_cast<size_t>(my_idx)].kind = SchemaNode::Kind::kBoolean;
            return my_idx;
        }
        if (tname == "null") {
            nodes[static_cast<size_t>(my_idx)].kind = SchemaNode::Kind::kNull;
            return my_idx;
        }
        if (tname.empty()) {
            nodes[static_cast<size_t>(my_idx)].kind = SchemaNode::Kind::kAny;
            return my_idx;
        }
        if (out_err) *out_err = "Unsupported JSON Schema type: " + tname;
        return -1;
    }
};

EngineJsonSchemaGrammar::EngineJsonSchemaGrammar(std::shared_ptr<Impl> impl) noexcept
    : impl_(std::move(impl)), root_(impl_ ? impl_->root_idx : -1)
{}

std::shared_ptr<const EngineJsonSchemaGrammar> EngineJsonSchemaGrammar::compile_utf8(
    std::string_view schema_utf8,
    std::string* out_err)
{
    SchemaJson parsed;
    if (!parse_schema_json(schema_utf8, parsed, out_err)) {
        return nullptr;
    }
    auto impl = std::make_shared<Impl>();
    if (const auto* mode = parsed.find("s16_tool_choice"); mode && mode->is_string()) {
        const auto* functions = parsed.find("tools");
        if (!functions || !functions->is_array()) return nullptr;
        auto policy = std::make_shared<ToolPlan>();
        const auto* name = parsed.find("name");
        const auto* parallel = parsed.find("parallel_tool_calls");
        policy->required = mode->str_val == "named" || mode->str_val == "required";
        policy->parallel = !parallel || !parallel->is_bool() || parallel->b_val;
        for (const auto& entry : functions->arr_val) {
            if (mode->str_val == "none") break;
            const auto* fn = entry.find("function");
            const auto* id = fn ? fn->find("name") : nullptr;
            if (!id || !id->is_string() || id->str_val.empty()) return nullptr;
            if (mode->str_val == "named" && (!name || name->str_val != id->str_val)) continue;
            auto& spec = policy->functions.emplace_back();
            spec.attr = tool_attr(id->str_val);
            const auto* params = fn->find("parameters");
            if (!params || params->is_null()) continue;
            auto obj = std::make_shared<Impl>();
            obj->root_idx = obj->compile_node(*params, *params, 0u, out_err);
            if (obj->root_idx < 0) return nullptr;
            spec.object = std::make_shared<EngineJsonSchemaGrammar>(obj);
            const auto& root = obj->nodes[obj->root_idx];
            // Union roots and open dictionaries need a whole-object PDA.
            spec.raw_object = (root.kind != SchemaNode::Kind::kObject &&
                               root.kind != SchemaNode::Kind::kAny) ||
                              (root.allow_additional && root.min_properties > root.properties.size()) ||
                              (root.properties.empty() && (root.min_properties ||
                                 root.additional_schema_idx >= 0 || (root.allow_additional && params->find("additionalProperties"))));
            spec.min_fields = root.min_properties;
            spec.max_fields = root.max_properties;
            for (const auto& prop : root.properties) {
                auto schema = std::make_shared<EngineJsonSchemaGrammar>(obj);
                schema->root_ = prop.schema_idx;
                ToolPlan::Field field{tool_attr(prop.name), prop.required, schema, {}};
                const auto initial = schema->initial_state();
                auto add = [&](const char* type, std::string_view starters) {
                    for (auto c : starters) {
                        if (schema->can_accept_byte(*initial, c)) {
                            field.types.emplace_back(type);
                            break;
                        }
                    }
                };
                add("string", "\"");
                add("number", "-0123456789");
                add("boolean", "tf");
                add("null", "n");
                add("array", "[");
                add("object", "{");
                spec.fields.push_back(std::move(field));
            }
        }
        if (policy->required && policy->functions.empty()) return nullptr;
        impl->tools = std::move(policy);
        impl->nodes.emplace_back();
        impl->root_idx = 0;
        return std::make_shared<EngineJsonSchemaGrammar>(std::move(impl));
    }
    impl->root_idx = impl->compile_node(parsed, parsed, 0u, out_err);
    if (impl->root_idx < 0) {
        return nullptr;
    }
    return std::make_shared<EngineJsonSchemaGrammar>(std::move(impl));
}

bool EngineJsonSchemaGrammar::valid() const noexcept {
    return impl_ && root_ >= 0 && static_cast<size_t>(root_) < impl_->nodes.size();
}

std::shared_ptr<EngineJsonSchemaGrammar::PdaState> EngineJsonSchemaGrammar::initial_state() const {
    auto st = std::make_shared<PdaState>();
    if (!valid()) return st;

    st->tool.plan = impl_->tools;
    st->is_root_one_of =
        (impl_->nodes[static_cast<size_t>(root_)].kind == SchemaNode::Kind::kOneOf);

    PdaThread init{};
    PdaFrame rf{};
    rf.kind     = PdaFrame::Kind::kDispatch;
    rf.node_idx = root_;
    init.stack.push_back(std::move(rf));
    st->threads.push_back(std::move(init));
    expand_top_choices(impl_->nodes, st->threads);
    return st;
}

std::shared_ptr<EngineJsonSchemaGrammar::PdaState> EngineJsonSchemaGrammar::clone_state(
    const PdaState& s) const
{
    return std::make_shared<PdaState>(s);
}

static bool advance_pda_one_byte(
    const std::vector<SchemaNode>& nodes,
    EngineJsonSchemaGrammar::PdaState& st,
    uint8_t byte,
    bool cap_gen_ws)
{
    if (st.threads.empty()) return false;
    std::vector<PdaThread> next;
    next.reserve(st.threads.size() * 2u);
    for (auto& th : st.threads) {
        step_pda_byte(nodes, std::move(th), byte, cap_gen_ws, next);
    }
    if (next.empty()) {
        st.threads.clear();
        return false;
    }
    expand_top_choices(nodes, next);
    if (next.size() > 64u) next.resize(64u);
    st.threads = std::move(next);
    return true;
}

bool EngineJsonSchemaGrammar::can_accept_byte(
    const PdaState& s,
    uint8_t b,
    bool cap_gen_ws) const
{
    if (!valid()) return false;
    PdaState tmp = s;
    return advance_pda_one_byte(impl_->nodes, tmp, b, cap_gen_ws);
}

bool EngineJsonSchemaGrammar::advance_bytes(
    PdaState& inout_state,
    std::string_view bytes,
    bool cap_gen_ws) const
{
    if (!valid()) return false;
    if (bytes.empty()) return !inout_state.threads.empty();
    PdaState tmp = inout_state;
    for (char c : bytes) {
        if (!advance_pda_one_byte(impl_->nodes, tmp, static_cast<uint8_t>(c), cap_gen_ws)) {
            return false;
        }
    }
    inout_state = std::move(tmp);
    return true;
}

bool EngineJsonSchemaGrammar::can_accept_bytes(
    const PdaState& s,
    std::string_view bytes,
    bool cap_gen_ws) const
{
    PdaState tmp = s;
    return advance_bytes(tmp, bytes, cap_gen_ws);
}

bool EngineJsonSchemaGrammar::is_complete(const PdaState& s) const {
    if (!valid()) return false;
    size_t completed = 0u;
    for (const auto& th : s.threads) {
        if (is_pda_thread_complete(impl_->nodes, th)) ++completed;
    }
    if (s.is_root_one_of) return completed == 1u;
    return completed >= 1u;
}

bool EngineJsonSchemaGrammar::validate_document(
    std::string_view json_doc,
    std::string* out_err) const
{
    if (!valid()) {
        if (out_err) *out_err = "Grammar is not compiled";
        return false;
    }
    auto st = initial_state();
    for (size_t i = 0u; i < json_doc.size(); ++i) {
        if (!advance_pda_one_byte(impl_->nodes, *st, static_cast<uint8_t>(json_doc[i]), false)) {
            if (out_err) *out_err = "Schema rejected byte at offset " + std::to_string(i);
            return false;
        }
    }
    if (!is_complete(*st)) {
        if (out_err) *out_err = "JSON document ended before satisfying schema completeness";
        return false;
    }
    return true;
}

static std::string string_body(std::string_view raw) {
    SchemaJson j;
    j.type = SchemaJson::Type::kString;
    j.str_val = raw;
    std::string quoted = j.dump_sorted_compact();
    return quoted.substr(1, quoted.size() - 2);
}

bool ToolCursor::can_close_value() const {
    if (!schema || !value) return false;
    if (type != "string") return schema->is_complete(*value);
    auto end = schema->clone_state(*value);
    return schema->advance_bytes(*end, "\"", true) && schema->is_complete(*end);
}

std::vector<ToolCursor::Tag> ToolCursor::tags(bool open) const {
    std::vector<Tag> out;
    switch (step) {
        case Step::Text:
            if (!open) out.push_back({"response", Step::AfterText});
            break;
        case Step::AfterText:
            if (open && !plan->functions.empty()) out.push_back({"tools", Step::Calls});
            if (!open && !plan->required) out.push_back({"message", Step::Done});
            break;
        case Step::Calls:
            if (open && (!calls || plan->parallel)) {
                for (size_t i = 0; i < plan->functions.size(); ++i)
                    out.push_back({"call tool=\"" + plan->functions[i].attr + "\" index=\"" +
                                    std::to_string(calls + 1) + "\"", Step::Fields, i});
            }
            if (!open && calls) out.push_back({"tools", Step::AfterTools});
            break;
        case Step::Fields: {
            const auto& fn = plan->functions[function];
            if (fn.raw_object) {
                if (open) out.push_back({"json type=\"object\"", Step::Value, 0, "json"});
                break;
            }
            const size_t count = std::count(used.begin(), used.end(), true);
            size_t missing = 0;
            for (size_t i = 0; i < fn.fields.size(); ++i)
                if (!used[i] && fn.fields[i].required) ++missing;
            const bool can_close = !missing && count >= fn.min_fields;
            for (size_t i = 0; i < fn.fields.size(); ++i) {
                if (used[i]) continue;
                const auto& f = fn.fields[i];
                // Optional arguments must leave room for every required argument.
                if (open && count < fn.max_fields && (f.required || count + missing < fn.max_fields)) {
                    for (const auto& t : f.types)
                        out.push_back({"argument key=\"" + f.attr + "\" type=\"" + t + "\"",
                                       Step::Value, i, t});
                }
            }
            if (!open && can_close) out.push_back({"call", Step::Calls});
            break;
        }
        case Step::Value:
            if (!open && can_close_value()) {
                if (type == "json") out.push_back({"json", Step::AfterObject});
                else out.push_back({"argument", Step::Fields});
            }
            break;
        case Step::AfterObject:
            if (!open) out.push_back({"call", Step::Calls});
            break;
        case Step::AfterTools:
            if (!open) out.push_back({"message", Step::Done});
            break;
        case Step::Done: break;
    }
    return out;
}

static bool value_start(std::string_view type, char c) {
    if (type == "json" || type == "object") return c == '{';
    if (type == "array") return c == '[';
    if (type == "number") return c == '-' || (c >= '0' && c <= '9');
    if (type == "boolean") return c == 't' || c == 'f';
    if (type == "null") return c == 'n';
    return type == "string";
}

bool ToolCursor::consume(const S16ModelConfig& cfg, const EngineVocabTable& vocab, int32_t id) {
    if (headers.empty()) {
        if (id == cfg.xtml_open_token_id || id == cfg.xtml_close_token_id) {
            headers = tags(id == cfg.xtml_open_token_id);
            return !headers.empty();
        }
        if (id == cfg.eos_token_id)
            return step == Step::Done || (step == Step::AfterText && !plan->required)
                   || step == Step::AfterTools;
        if (!vocab.is_valid_ordinary_token(id)) return false;
        if (step == Step::Text) return true;
        if (step != Step::Value) return false;
        auto bytes = vocab.token_bytes(id);
        if (bytes.empty() || (!started && !value_start(type, bytes[0]))) return false;
        started = true;
        if (value.use_count() > 1) value = schema->clone_state(*value);
        if (type == "string") return schema->advance_bytes(*value, string_body(bytes), true);
        return schema->advance_bytes(*value, bytes, true);
    }

    if (id != cfg.xtml_sep_token_id) {
        if (!vocab.is_valid_ordinary_token(id)) return false;
        prefix += vocab.token_bytes(id);
        std::erase_if(headers, [&](const Tag& t) { return !t.header.starts_with(prefix); });
        return !headers.empty();
    }
    for (const auto& tag : headers) {
        if (tag.header != prefix) continue;
        if (step == Step::Calls && tag.next == Step::Fields) {
            function = tag.index;
            used.assign(plan->functions[function].fields.size(), false);
            ++calls;
        } else if (tag.next == Step::Value) {
            const auto& fn = plan->functions[function];
            type = tag.type;
            started = false;
            if (type == "json") schema = fn.object;
            else {
                used[tag.index] = true;
                schema = fn.fields[tag.index].schema;
            }
            value = schema->initial_state();
            if (type == "string" && !schema->advance_bytes(*value, "\"", true)) return false;
        } else if (step == Step::Value) {
            value.reset();
            schema.reset();
        }
        step = tag.next;
        prefix.clear();
        headers.clear();
        return true;
    }
    return false;
}

// Unquoted XTML string bodies are escaped before PDA ingestion. For unrestricted
// strings only UTF-8 continuation state varies, even across BPE boundaries.
static bool utf8_prefix(std::string_view piece, unsigned left) {
    for (unsigned char c : piece) {
        if (left) {
            if ((c & 0xc0) != 0x80) return false;
            --left;
        } else if (c >= 0x80) {
            if (c < 0xc2 || c > 0xf4) return false;
            left = c < 0xe0 ? 1 : (c < 0xf0 ? 2 : 3);
        }
    }
    return true;
}

uint32_t ToolCursor::mask(const S16ModelConfig& cfg, const EngineVocabTable& vocab,
                          std::vector<uint8_t>& allowed) const {
    uint32_t count = 0;
    auto allow = [&](int32_t id) {
        if (id >= 0 && size_t(id) < allowed.size() && !allowed[id]) {
            allowed[id] = 1;
            ++count;
        }
    };
    bool first[256]{};
    // Inspect the surviving PDA branch after dispatch. A nullable string, or
    // a string nested in an array/object, can now take the same fast path.
    const PdaFrame* plain = nullptr;
    if (headers.empty() && step == Step::Value && value->threads.size() == 1) {
        const auto& stack = value->threads.front().stack;
        if (!stack.empty() && stack.back().kind == PdaFrame::Kind::kString &&
            stack.back().unrestricted_string && stack.back().str_esc == PdaFrame::StrEsc::kNormal)
            plain = &stack.back();
    }
    if (!headers.empty()) {
        for (const auto& tag : headers) {
            if (prefix == tag.header) allow(cfg.xtml_sep_token_id);
            else first[uint8_t(tag.header[prefix.size()])] = true;
        }
    } else {
        if (!tags(true).empty()) allow(cfg.xtml_open_token_id);
        if (!tags(false).empty()) allow(cfg.xtml_close_token_id);
        if (step == Step::Done || (step == Step::AfterText && !plan->required)
                || step == Step::AfterTools) allow(cfg.eos_token_id);
        if (step != Step::Text && step != Step::Value) return count;
        if (step == Step::Value && (!plain || type != "string")) {
            for (unsigned b = 0; b < 256; ++b) {
                const char c = static_cast<char>(b);
                if (!started && !value_start(type, c)) continue;
                first[b] = type == "string"
                    ? schema->can_accept_bytes(*value, string_body({&c, 1}), true)
                    : schema->can_accept_byte(*value, b, true);
            }
        }
    }
    for (uint32_t i = 0; i < vocab.base_bpe_vocab(); ++i) {
        if (!vocab.is_valid_ordinary_token(i)) continue;
        auto piece = vocab.token_bytes(i);
        if (piece.empty()) continue;
        if (!headers.empty()) {
            if (!first[uint8_t(piece[0])]) continue;
            for (const auto& t : headers) {
                if (std::string_view(t.header).substr(prefix.size()).starts_with(piece)) {
                    allow(i);
                    break;
                }
            }
        } else if (step == Step::Text) allow(i);
        else if (plain && (type == "string" ||
                 std::none_of(piece.begin(), piece.end(), [](unsigned char b) {
                     return b < 0x20 || b == '"' || b == '\\';
                 }))) {
            if (utf8_prefix(piece, plain->utf8_cont_rem)) allow(i);
        } else if (first[uint8_t(piece[0])] && (piece.size() == 1 ||
                    (type == "string" ? schema->can_accept_bytes(*value, string_body(piece), true)
                                      : schema->can_accept_bytes(*value, piece, true)))) allow(i);
    }
    return count;
}

/* ============================================================================
 * 5. EngineDeferredGrammarState (Per-Slot & Per-Speculative-Tree-Node Lifecycle)
 * ============================================================================ */

EngineDeferredGrammarState EngineDeferredGrammarState::make(
    std::shared_ptr<const EngineJsonSchemaGrammar> compiled,
    bool thinking_enabled)
{
    EngineDeferredGrammarState st{};
    st.grammar   = std::move(compiled);
    st.pda_state = st.grammar ? st.grammar->initial_state() : nullptr;
    if (!st.grammar || !st.grammar->valid() || !st.pda_state || st.pda_state->threads.empty()) {
        st.phase = Phase::kDead;
    } else {
        st.phase = thinking_enabled ? Phase::kDormantInThink : Phase::kActiveInResponse;
    }
    st.hdr_state = TagHdrState::kNone;
    return st;
}

EngineDeferredGrammarState EngineDeferredGrammarState::clone() const {
    EngineDeferredGrammarState cp = *this;
    if (grammar && pda_state) {
        cp.pda_state = grammar->clone_state(*pda_state);
    }
    return cp;
}

bool EngineDeferredGrammarState::advance_token(
    const S16ModelConfig& cfg,
    const EngineVocabTable& vocab,
    int32_t token_id)
{
    if (phase == Phase::kDead || token_id < 0 ||
        static_cast<uint32_t>(token_id) >= cfg.vocab_size) {
        phase = Phase::kDead;
        return false;
    }

    const uint32_t base_v = model_base_bpe_vocab(cfg);
    const bool is_special =
        (static_cast<uint32_t>(token_id) >= base_v);
    // The channel is unconstrained text. Only a complete close tag can
    // transition to the response, even halfway down a speculative branch.
    if (phase == Phase::kDormantInThink) {
        if (hdr_state == TagHdrState::kNone) {
            if (vocab.is_valid_ordinary_token(token_id)) return true;
            if (token_id == cfg.xtml_close_token_id) {
                hdr_state = TagHdrState::kInClose;
                hdr_buf.clear();
                return true;
            }
        } else if (token_id == cfg.xtml_sep_token_id && hdr_buf == "think") {
            phase = Phase::kAwaitingResponseOpen;
            hdr_state = TagHdrState::kNone;
            hdr_buf.clear();
            return true;
        } else if (vocab.is_valid_ordinary_token(token_id)) {
            hdr_buf.append(vocab.token_bytes(token_id));
            if (std::string_view("think").starts_with(hdr_buf)) return true;
        }
        phase = Phase::kDead;
        return false;
    }

    /* 2. Awaiting `<|open|>response<|sep|>` after `</think>` to strictly arm JSON Schema! */
    if (phase == Phase::kAwaitingResponseOpen) {
        if (is_special) {
            if (token_id == cfg.xtml_open_token_id && hdr_state == TagHdrState::kNone) {
                hdr_state = TagHdrState::kInOpen;
                hdr_buf.clear();
                return true;
            }
            if (token_id == cfg.xtml_sep_token_id &&
                hdr_state == TagHdrState::kInOpen && hdr_buf == "response") {
                phase     = Phase::kActiveInResponse;
                hdr_state = TagHdrState::kNone;
                hdr_buf.clear();
                pda_state = grammar ? grammar->initial_state() : nullptr;
                if (!pda_state || pda_state->threads.empty()) {
                    phase = Phase::kDead;
                    return false;
                }
                return true;
            }
            phase = Phase::kDead;
            return false;
        }

        if (!vocab.is_valid_ordinary_token(token_id)) {
            phase = Phase::kDead;
            return false;
        }
        const std::string_view piece = vocab.token_bytes(token_id);
        if (hdr_state == TagHdrState::kInOpen) {
            if (piece.empty()) {
                phase = Phase::kDead;
                return false;
            }
            const std::string cand = hdr_buf + std::string(piece);
            static constexpr std::string_view kResp = "response";
            if (cand.size() > kResp.size() || kResp.substr(0u, cand.size()) != cand) {
                phase = Phase::kDead;
                return false;
            }
            hdr_buf = cand;
            return true;
        }
        phase = Phase::kDead;
        return false;
    }

    if (pda_state && pda_state->tool.plan) {
        auto& cursor = pda_state->tool;
        if (!cursor.consume(cfg, vocab, token_id)) {
            phase = Phase::kDead;
            return false;
        }
        if (cursor.step == ToolCursor::Step::Done || token_id == cfg.eos_token_id)
            phase = Phase::kCompletedResponse;
        return true;
    }

    /* 3. Active inside `<|open|>response<|sep|>`: strict JSON Schema PDA enforcement! */
    if (phase == Phase::kActiveInResponse) {
        if (hdr_state == TagHdrState::kInClose) {
            if (is_special) {
                if (token_id == cfg.xtml_sep_token_id && hdr_buf == "response") {
                    phase     = Phase::kCompletedResponse;
                    hdr_state = TagHdrState::kNone;
                    hdr_buf.clear();
                    return true;
                }
                phase = Phase::kDead;
                return false;
            }
            if (!vocab.is_valid_ordinary_token(token_id)) {
                phase = Phase::kDead;
                return false;
            }
            const std::string_view piece = vocab.token_bytes(token_id);
            if (piece.empty()) {
                phase = Phase::kDead;
                return false;
            }
            const std::string cand = hdr_buf + std::string(piece);
            static constexpr std::string_view kResp = "response";
            if (cand.size() > kResp.size() || kResp.substr(0u, cand.size()) != cand) {
                phase = Phase::kDead;
                return false;
            }
            hdr_buf = cand;
            return true;
        }

        if (is_special) {
            if (token_id == cfg.xtml_close_token_id &&
                grammar && pda_state && grammar->is_complete(*pda_state)) {
                hdr_state = TagHdrState::kInClose;
                hdr_buf.clear();
                return true;
            }
            phase = Phase::kDead;
            return false;
        }

        if (!vocab.is_valid_ordinary_token(token_id) || !grammar || !pda_state) {
            phase = Phase::kDead;
            return false;
        }
        const std::string_view piece = vocab.token_bytes(token_id);
        if (piece.empty() || !grammar->advance_bytes(*pda_state, piece, /*cap_gen_ws=*/true)) {
            phase = Phase::kDead;
            return false;
        }
        return true;
    }

    /* 4. Completed response: admit `<|close|>message<|sep|>` or `<|end_of_msg|>` */
    if (phase == Phase::kCompletedResponse) {
        if (is_special) {
            if (token_id == cfg.eos_token_id && hdr_state == TagHdrState::kNone) {
                return true;
            }
            if (token_id == cfg.xtml_close_token_id && hdr_state == TagHdrState::kNone) {
                hdr_state = TagHdrState::kInClose;
                hdr_buf.clear();
                return true;
            }
            if (token_id == cfg.xtml_sep_token_id &&
                hdr_state == TagHdrState::kInClose && hdr_buf == "message") {
                hdr_state = TagHdrState::kNone;
                hdr_buf.clear();
                return true;
            }
            phase = Phase::kDead;
            return false;
        }

        if (!vocab.is_valid_ordinary_token(token_id) || hdr_state != TagHdrState::kInClose) {
            phase = Phase::kDead;
            return false;
        }
        const std::string_view piece = vocab.token_bytes(token_id);
        if (piece.empty()) {
            phase = Phase::kDead;
            return false;
        }
        const std::string cand = hdr_buf + std::string(piece);
        static constexpr std::string_view kMsg = "message";
        if (cand.size() > kMsg.size() || kMsg.substr(0u, cand.size()) != cand) {
            phase = Phase::kDead;
            return false;
        }
        hdr_buf = cand;
        return true;
    }

    phase = Phase::kDead;
    return false;
}

uint32_t EngineDeferredGrammarState::compute_allowed_mask(
    const S16ModelConfig& cfg,
    const EngineVocabTable& vocab,
    std::vector<uint8_t>& out_allowed) const
{
    const uint32_t V = cfg.vocab_size;
    out_allowed.assign(V, 0u);
    if (phase == Phase::kDead) return 0u;

    uint32_t count = 0u;
    auto allow_id = [&](int32_t tid) {
        if (tid >= 0 && static_cast<uint32_t>(tid) < V &&
            out_allowed[static_cast<size_t>(tid)] == 0u) {
            out_allowed[static_cast<size_t>(tid)] = 1u;
            ++count;
        }
    };

    const uint32_t base_v = std::min<uint32_t>(model_base_bpe_vocab(cfg), V);
    if (phase == Phase::kDormantInThink || phase == Phase::kAwaitingResponseOpen) {
        const bool thinking = phase == Phase::kDormantInThink;
        if (hdr_state == TagHdrState::kNone) {
            if (thinking) {
                for (uint32_t i = 0; i < base_v; ++i)
                    if (vocab.is_valid_ordinary_token(i)) allow_id(i);
            }
            allow_id(thinking ? cfg.xtml_close_token_id : cfg.xtml_open_token_id);
        } else {
            const std::string_view target = thinking ? "think" : "response";
            if (hdr_buf == target) allow_id(cfg.xtml_sep_token_id);
            else if (target.starts_with(hdr_buf)) {
                const auto suffix = target.substr(hdr_buf.size());
                for (uint32_t i = 0; i < base_v; ++i)
                    if (vocab.is_valid_ordinary_token(i) && suffix.starts_with(vocab.token_bytes(i)))
                        allow_id(i);
            }
        }
        return count;
    }

    if (pda_state && pda_state->tool.plan)
        return pda_state->tool.mask(cfg, vocab, out_allowed);

    if (phase == Phase::kActiveInResponse && hdr_state == TagHdrState::kNone) {
        if (!grammar || !pda_state || pda_state->threads.empty()) return 0u;

        uint8_t first_byte_ok[256]{};
        for (uint32_t b = 0u; b < 256u; ++b) {
            if (grammar->can_accept_byte(*pda_state, static_cast<uint8_t>(b), /*cap_gen_ws=*/true)) {
                first_byte_ok[b] = 1u;
            }
        }

        for (uint32_t tid = 0u; tid < base_v; ++tid) {
            if (!vocab.is_valid_ordinary_token(static_cast<int32_t>(tid))) continue;
            const std::string_view piece = vocab.token_bytes(static_cast<int32_t>(tid));
            if (piece.empty()) continue;
            if (first_byte_ok[static_cast<uint8_t>(piece[0])] == 0u) continue;
            if (piece.size() == 1u ||
                grammar->can_accept_bytes(*pda_state, piece, /*cap_gen_ws=*/true)) {
                allow_id(static_cast<int32_t>(tid));
            }
        }

        if (grammar->is_complete(*pda_state)) {
            allow_id(cfg.xtml_close_token_id);
        }
        return count;
    }

    /* Structural XTML transition phases (`kAwaitingResponseOpen`, closing headers, `kCompletedResponse`) */
    for (uint32_t tid = 0u; tid < base_v; ++tid) {
        if (!vocab.is_valid_ordinary_token(static_cast<int32_t>(tid))) continue;
        EngineDeferredGrammarState probe = clone();
        if (probe.advance_token(cfg, vocab, static_cast<int32_t>(tid))) {
            allow_id(static_cast<int32_t>(tid));
        }
    }
    for (int32_t sp : {cfg.xtml_open_token_id, cfg.xtml_close_token_id,
                       cfg.xtml_sep_token_id, cfg.eos_token_id}) {
        EngineDeferredGrammarState probe = clone();
        if (probe.advance_token(cfg, vocab, sp)) {
            allow_id(sp);
        }
    }
    return count;
}

} // namespace s16::engine
