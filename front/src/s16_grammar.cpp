#include "s16_grammar.hpp"

#include <algorithm>
#include <cctype>
#include <cmath>
#include <cstdlib>
#include <cstring>
#include <limits>

namespace s16::front {

/* ============================================================================
 * Internal Pushdown Automaton Definitions
 * ============================================================================ */

namespace {

inline bool is_ws_byte(uint8_t b) noexcept {
    return b == ' ' || b == '\t' || b == '\n' || b == '\r';
}

struct ParseFrame {
    enum class FrameKind : uint8_t {
        kDispatch = 0, /* Waiting for leading non-ws byte of node_idx */
        kObject   = 1,
        kArray    = 2,
        kString   = 3,
        kNumber   = 4,
        kLiteral  = 5
    };

    FrameKind kind     = FrameKind::kDispatch;
    int32_t   node_idx = -1;

    /* Object state */
    enum class ObjPhase : uint8_t {
        kAfterOpen      = 0, /* Expecting `"` or `}` */
        kInKey          = 1, /* Reading key characters */
        kAfterKey       = 2, /* Expecting `:` */
        kAfterValue     = 3  /* Expecting `,` or `}` */
    };
    ObjPhase    obj_phase       = ObjPhase::kAfterOpen;
    uint64_t    seen_props_mask = 0ULL;
    uint32_t    prop_count      = 0u;
    std::string key_accum{};
    bool        key_in_escape   = false;
    uint8_t     key_unicode_rem = 0u;

    /* Array state */
    enum class ArrPhase : uint8_t {
        kAfterOpen  = 0, /* Expecting element or `]` */
        kAfterElem  = 1, /* Expecting `,` or `]` */
        kExpectElem = 2  /* After `,`, expecting element */
    };
    ArrPhase arr_phase  = ArrPhase::kAfterOpen;
    uint32_t elem_count = 0u;

    /* String state (after opening `"`) */
    enum class StrEsc : uint8_t {
        kNormal  = 0,
        kSlash   = 1,
        kUnicode = 2
    };
    StrEsc      str_esc         = StrEsc::kNormal;
    uint8_t     str_unicode_rem = 0u;
    uint8_t     utf8_cont_rem   = 0u;
    uint32_t    char_len        = 0u;
    std::string str_decoded{}; /* Maintained when string enum/key prefix checking is active */
    uint8_t     esc_hex_cnt     = 0u;
    uint32_t    esc_hex_val     = 0u;

    /* Number lexer DFA */
    enum class NumPhase : uint8_t {
        kAfterMinus = 0,
        kLeadingZero= 1,
        kIntDigits  = 2,
        kAfterDot   = 3,
        kFracDigits = 4,
        kAfterExp   = 5,
        kAfterExpSgn= 6,
        kExpDigits  = 7
    };
    NumPhase    num_phase = NumPhase::kIntDigits;
    bool        is_int_only = false;
    std::string num_buf{};

    /* Exact literal state (`true`, `false`, `null`, or `enum` literal) */
    std::string target_literal{};
    size_t      lit_pos = 0u;
};

struct BranchThread {
    std::vector<ParseFrame> stack{};
    bool                    root_finished = false;
};

const JsonValue* resolve_json_pointer_ref(std::string_view ref, const JsonValue& root) {
    if (ref == "#") return &root;
    if (ref.substr(0u, 2u) != "#/") return nullptr;
    std::string_view path = ref.substr(2u);
    const JsonValue* cur = &root;
    while (!path.empty() && cur) {
        const size_t slash = path.find('/');
        const std::string seg(path.substr(0u, slash));
        cur = cur->find(seg);
        if (slash == std::string_view::npos) break;
        path.remove_prefix(slash + 1u);
    }
    return cur;
}

bool check_number_bounds(const CompiledSchemaNode& node, std::string_view num_str) noexcept {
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

bool is_num_phase_accepting(ParseFrame::NumPhase p) noexcept {
    return p == ParseFrame::NumPhase::kLeadingZero ||
           p == ParseFrame::NumPhase::kIntDigits ||
           p == ParseFrame::NumPhase::kFracDigits ||
           p == ParseFrame::NumPhase::kExpDigits;
}

inline int hex_nibble(uint8_t b) noexcept {
    if (b >= '0' && b <= '9') return static_cast<int>(b - '0');
    if (b >= 'a' && b <= 'f') return static_cast<int>(b - 'a' + 10);
    if (b >= 'A' && b <= 'F') return static_cast<int>(b - 'A' + 10);
    return -1;
}

inline void append_cp_utf8(uint32_t cp, std::string& dst) {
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

/* Expands choice/any nodes at stack top into concrete branches before consuming byte */
void expand_choices_at_top(
    const std::vector<CompiledSchemaNode>& nodes,
    std::vector<BranchThread>& threads)
{
    static constexpr int32_t kAnyDynamicMarker = -2;
    bool changed = true;
    while (changed) {
        changed = false;
        std::vector<BranchThread> next;
        next.reserve(threads.size() * 2u);

        for (auto& th : threads) {
            if (th.root_finished || th.stack.empty()) {
                next.push_back(std::move(th));
                continue;
            }
            const ParseFrame& top = th.stack.back();
            if (top.kind != ParseFrame::FrameKind::kDispatch ||
                top.node_idx == kAnyDynamicMarker || top.node_idx < 0) {
                next.push_back(std::move(th));
                continue;
            }

            const CompiledSchemaNode& nd = nodes[static_cast<size_t>(top.node_idx)];
            if (nd.kind == CompiledSchemaNode::Kind::kAnyOf ||
                nd.kind == CompiledSchemaNode::Kind::kOneOf) {
                changed = true;
                for (int32_t child_idx : nd.branch_indices) {
                    BranchThread copy = th;
                    copy.stack.back().node_idx = child_idx;
                    next.push_back(std::move(copy));
                }
            } else if (nd.kind == CompiledSchemaNode::Kind::kEnum) {
                changed = true;
                for (const std::string& lit : nd.enum_literals) {
                    BranchThread copy = th;
                    ParseFrame& f = copy.stack.back();
                    f.kind = ParseFrame::FrameKind::kLiteral;
                    f.target_literal = lit;
                    f.lit_pos = 0u;
                    next.push_back(std::move(copy));
                }
            } else {
                next.push_back(std::move(th));
            }
        }
        threads = std::move(next);
    }
}

/* Steps a single deterministic BranchThread by one byte; appends surviving thread(s) to out */
void step_thread_one_byte(
    const std::vector<CompiledSchemaNode>& nodes,
    BranchThread th,
    uint8_t b,
    std::vector<BranchThread>& out)
{
    static constexpr int32_t kAnyDynamicMarker = -2;

    /* Helper invoked when top-of-stack value completes cleanly without consuming current byte `b`
     * (used by self-delimited JSON numbers) or WITH consuming `b` (`consumed == true`). */
    auto complete_top_value = [](BranchThread& t) -> bool {
        t.stack.pop_back();
        if (t.stack.empty()) {
            t.root_finished = true;
            return true;
        }
        ParseFrame& parent = t.stack.back();
        if (parent.kind == ParseFrame::FrameKind::kObject) {
            parent.obj_phase = ParseFrame::ObjPhase::kAfterValue;
            return true;
        }
        if (parent.kind == ParseFrame::FrameKind::kArray) {
            parent.arr_phase = ParseFrame::ArrPhase::kAfterElem;
            ++parent.elem_count;
            return true;
        }
        return false;
    };

    /* Loop handles lookahead re-consumption when a JSON number terminates on delimiter `,`/`}`/`]`/ws */
    for (unsigned iter = 0u; iter < 4u; ++iter) {
        if (th.root_finished) {
            if (is_ws_byte(b)) {
                out.push_back(std::move(th));
            }
            return;
        }
        if (th.stack.empty()) return;

        ParseFrame& f = th.stack.back();

        /* 1. Dispatch frame: skip leading whitespace and start concrete JSON value */
        if (f.kind == ParseFrame::FrameKind::kDispatch) {
            if (is_ws_byte(b)) {
                out.push_back(std::move(th));
                return;
            }
            const bool is_any =
                (f.node_idx == kAnyDynamicMarker) ||
                (nodes[static_cast<size_t>(f.node_idx)].kind == CompiledSchemaNode::Kind::kAny);
            const CompiledSchemaNode* nd =
                (f.node_idx >= 0) ? &nodes[static_cast<size_t>(f.node_idx)] : nullptr;

            if (b == '{') {
                if (!is_any && (!nd || nd->kind != CompiledSchemaNode::Kind::kObject)) return;
                f.kind      = ParseFrame::FrameKind::kObject;
                f.obj_phase = ParseFrame::ObjPhase::kAfterOpen;
                out.push_back(std::move(th));
                return;
            }
            if (b == '[') {
                if (!is_any && (!nd || nd->kind != CompiledSchemaNode::Kind::kArray)) return;
                f.kind      = ParseFrame::FrameKind::kArray;
                f.arr_phase = ParseFrame::ArrPhase::kAfterOpen;
                out.push_back(std::move(th));
                return;
            }
            if (b == '"') {
                if (!is_any && (!nd || nd->kind != CompiledSchemaNode::Kind::kString)) return;
                if (nd && nd->has_enum_strings && nd->enum_strings.empty()) return;
                f.kind = ParseFrame::FrameKind::kString;
                out.push_back(std::move(th));
                return;
            }
            if (b == 't' || b == 'f') {
                if (!is_any && (!nd || nd->kind != CompiledSchemaNode::Kind::kBoolean)) return;
                f.kind           = ParseFrame::FrameKind::kLiteral;
                f.target_literal = (b == 't') ? "true" : "false";
                f.lit_pos        = 1u;
                out.push_back(std::move(th));
                return;
            }
            if (b == 'n') {
                if (!is_any && (!nd || nd->kind != CompiledSchemaNode::Kind::kNull)) return;
                f.kind           = ParseFrame::FrameKind::kLiteral;
                f.target_literal = "null";
                f.lit_pos        = 1u;
                out.push_back(std::move(th));
                return;
            }
            if (b == '-' || (b >= '0' && b <= '9')) {
                const bool ok_num =
                    is_any ||
                    (nd && (nd->kind == CompiledSchemaNode::Kind::kNumber ||
                            nd->kind == CompiledSchemaNode::Kind::kInteger));
                if (!ok_num) return;
                /* Early sign prune: disallow `-` when minimum > 0 (or >= 0 with exclusiveMinimum) */
                if (b == '-' && nd && nd->has_minimum) {
                    if (nd->minimum > 0.0 || (nd->minimum >= 0.0 && nd->exclusive_min)) {
                        return;
                    }
                }
                f.kind        = ParseFrame::FrameKind::kNumber;
                f.is_int_only = (nd && nd->kind == CompiledSchemaNode::Kind::kInteger);
                f.num_buf.assign(1u, static_cast<char>(b));
                if (b == '-') {
                    f.num_phase = ParseFrame::NumPhase::kAfterMinus;
                } else if (b == '0') {
                    f.num_phase = ParseFrame::NumPhase::kLeadingZero;
                } else {
                    f.num_phase = ParseFrame::NumPhase::kIntDigits;
                }
                out.push_back(std::move(th));
                return;
            }
            return;
        }

        /* 2. Exact Literal (`true`, `false`, `null`, or `enum`/`const` JSON literal) */
        if (f.kind == ParseFrame::FrameKind::kLiteral) {
            if (f.lit_pos == 0u && is_ws_byte(b)) {
                out.push_back(std::move(th));
                return;
            }
            if (f.lit_pos >= f.target_literal.size() ||
                static_cast<uint8_t>(f.target_literal[f.lit_pos]) != b) {
                return;
            }
            ++f.lit_pos;
            if (f.lit_pos == f.target_literal.size()) {
                if (!complete_top_value(th)) return;
            }
            out.push_back(std::move(th));
            return;
        }

        /* 3. JSON String value */
        if (f.kind == ParseFrame::FrameKind::kString) {
            const CompiledSchemaNode* nd =
                (f.node_idx >= 0) ? &nodes[static_cast<size_t>(f.node_idx)] : nullptr;

            auto check_enum_prefix = [&](const std::string& decoded, bool exact) -> bool {
                if (!nd || !nd->has_enum_strings) return true;
                for (const std::string& cand : nd->enum_strings) {
                    if (exact) {
                        if (cand == decoded) return true;
                    } else if (cand.size() >= decoded.size() &&
                               std::memcmp(cand.data(), decoded.data(), decoded.size()) == 0) {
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
                    if (f.utf8_cont_rem == 0u && !check_enum_prefix(f.str_decoded, false)) return;
                }
                out.push_back(std::move(th));
                return;
            }

            if (f.str_esc == ParseFrame::StrEsc::kNormal) {
                if (b < 0x20u) return; /* Unescaped control chars forbidden by RFC-8259 */
                if (b == '"') {
                    if (nd && (f.char_len < nd->min_length || f.char_len > nd->max_length)) {
                        return;
                    }
                    if (!check_enum_prefix(f.str_decoded, true)) return;
                    if (!complete_top_value(th)) return;
                    out.push_back(std::move(th));
                    return;
                }
                if (b == '\\') {
                    if (nd && f.char_len >= nd->max_length) return;
                    f.str_esc = ParseFrame::StrEsc::kSlash;
                    out.push_back(std::move(th));
                    return;
                }
                if (nd && f.char_len >= nd->max_length) return;
                if (b < 0x80u) {
                    ++f.char_len;
                    if (nd && nd->has_enum_strings) {
                        f.str_decoded.push_back(static_cast<char>(b));
                        if (!check_enum_prefix(f.str_decoded, false)) return;
                    }
                } else if ((b & 0xE0u) == 0xC0u && b >= 0xC2u) {
                    f.utf8_cont_rem = 1u;
                    ++f.char_len;
                    if (nd && nd->has_enum_strings) f.str_decoded.push_back(static_cast<char>(b));
                } else if ((b & 0xF0u) == 0xE0u) {
                    f.utf8_cont_rem = 2u;
                    ++f.char_len;
                    if (nd && nd->has_enum_strings) f.str_decoded.push_back(static_cast<char>(b));
                } else if ((b & 0xF8u) == 0xF0u && b <= 0xF4u) {
                    f.utf8_cont_rem = 3u;
                    ++f.char_len;
                    if (nd && nd->has_enum_strings) f.str_decoded.push_back(static_cast<char>(b));
                } else {
                    return;
                }
                out.push_back(std::move(th));
                return;
            }

            if (f.str_esc == ParseFrame::StrEsc::kSlash) {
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
                        f.str_esc     = ParseFrame::StrEsc::kUnicode;
                        f.esc_hex_cnt = 0u;
                        f.esc_hex_val = 0u;
                        out.push_back(std::move(th));
                        return;
                    default:
                        return;
                }
                f.str_esc = ParseFrame::StrEsc::kNormal;
                ++f.char_len;
                if (nd && nd->has_enum_strings) {
                    f.str_decoded.push_back(unesc);
                    if (!check_enum_prefix(f.str_decoded, false)) return;
                }
                out.push_back(std::move(th));
                return;
            }

            if (f.str_esc == ParseFrame::StrEsc::kUnicode) {
                const int nib = hex_nibble(b);
                if (nib < 0) return;
                f.esc_hex_val = (f.esc_hex_val << 4u) | static_cast<uint32_t>(nib);
                ++f.esc_hex_cnt;
                if (f.esc_hex_cnt == 4u) {
                    f.str_esc = ParseFrame::StrEsc::kNormal;
                    ++f.char_len;
                    if (nd && nd->has_enum_strings) {
                        append_cp_utf8(f.esc_hex_val, f.str_decoded);
                        if (!check_enum_prefix(f.str_decoded, false)) return;
                    }
                }
                out.push_back(std::move(th));
                return;
            }
            return;
        }

        /* 4. JSON Number / Integer */
        if (f.kind == ParseFrame::FrameKind::kNumber) {
            bool consumed = false;
            switch (f.num_phase) {
                case ParseFrame::NumPhase::kAfterMinus:
                    if (b == '0') {
                        f.num_phase = ParseFrame::NumPhase::kLeadingZero;
                        consumed = true;
                    } else if (b >= '1' && b <= '9') {
                        f.num_phase = ParseFrame::NumPhase::kIntDigits;
                        consumed = true;
                    } else {
                        return;
                    }
                    break;
                case ParseFrame::NumPhase::kLeadingZero:
                    if (b >= '0' && b <= '9') return; /* Leading zero followed by digit invalid */
                    if (!f.is_int_only && b == '.') {
                        f.num_phase = ParseFrame::NumPhase::kAfterDot;
                        consumed = true;
                    } else if (!f.is_int_only && (b == 'e' || b == 'E')) {
                        f.num_phase = ParseFrame::NumPhase::kAfterExp;
                        consumed = true;
                    }
                    break;
                case ParseFrame::NumPhase::kIntDigits:
                    if (b >= '0' && b <= '9') {
                        consumed = true;
                    } else if (!f.is_int_only && b == '.') {
                        f.num_phase = ParseFrame::NumPhase::kAfterDot;
                        consumed = true;
                    } else if (!f.is_int_only && (b == 'e' || b == 'E')) {
                        f.num_phase = ParseFrame::NumPhase::kAfterExp;
                        consumed = true;
                    }
                    break;
                case ParseFrame::NumPhase::kAfterDot:
                    if (b >= '0' && b <= '9') {
                        f.num_phase = ParseFrame::NumPhase::kFracDigits;
                        consumed = true;
                    } else {
                        return;
                    }
                    break;
                case ParseFrame::NumPhase::kFracDigits:
                    if (b >= '0' && b <= '9') {
                        consumed = true;
                    } else if (b == 'e' || b == 'E') {
                        f.num_phase = ParseFrame::NumPhase::kAfterExp;
                        consumed = true;
                    }
                    break;
                case ParseFrame::NumPhase::kAfterExp:
                    if (b == '+' || b == '-') {
                        f.num_phase = ParseFrame::NumPhase::kAfterExpSgn;
                        consumed = true;
                    } else if (b >= '0' && b <= '9') {
                        f.num_phase = ParseFrame::NumPhase::kExpDigits;
                        consumed = true;
                    } else {
                        return;
                    }
                    break;
                case ParseFrame::NumPhase::kAfterExpSgn:
                    if (b >= '0' && b <= '9') {
                        f.num_phase = ParseFrame::NumPhase::kExpDigits;
                        consumed = true;
                    } else {
                        return;
                    }
                    break;
                case ParseFrame::NumPhase::kExpDigits:
                    if (b >= '0' && b <= '9') {
                        consumed = true;
                    }
                    break;
            }

            if (consumed) {
                f.num_buf.push_back(static_cast<char>(b));
                out.push_back(std::move(th));
                return;
            }

            /* Delimiter byte encountered: verify number completeness + numeric bounds, pop, and
             * re-run loop iteration so parent frame consumes `b`! */
            if (!is_num_phase_accepting(f.num_phase)) return;
            if (f.node_idx >= 0) {
                const CompiledSchemaNode& nd = nodes[static_cast<size_t>(f.node_idx)];
                if (!check_number_bounds(nd, f.num_buf)) return;
            }
            if (!complete_top_value(th)) return;
            continue;
        }

        /* 5. JSON Array */
        if (f.kind == ParseFrame::FrameKind::kArray) {
            const CompiledSchemaNode* nd =
                (f.node_idx >= 0 &&
                 nodes[static_cast<size_t>(f.node_idx)].kind == CompiledSchemaNode::Kind::kArray)
                    ? &nodes[static_cast<size_t>(f.node_idx)]
                    : nullptr;

            auto elem_schema_for = [&](uint32_t idx) -> int32_t {
                if (!nd) return kAnyDynamicMarker;
                if (idx < nd->prefix_items.size()) {
                    return nd->prefix_items[idx];
                }
                if (!nd->allow_extra_items) return -3; /* forbidden */
                return (nd->items_schema_idx >= 0) ? nd->items_schema_idx : kAnyDynamicMarker;
            };

            if (f.arr_phase == ParseFrame::ArrPhase::kAfterOpen) {
                if (is_ws_byte(b)) {
                    out.push_back(std::move(th));
                    return;
                }
                if (b == ']') {
                    if (nd && nd->min_items > 0u) return;
                    if (!complete_top_value(th)) return;
                    out.push_back(std::move(th));
                    return;
                }
                if (nd && nd->max_items == 0u) return;
                const int32_t child_idx = elem_schema_for(0u);
                if (child_idx == -3) return;
                ParseFrame child{};
                child.kind     = ParseFrame::FrameKind::kDispatch;
                child.node_idx = child_idx;
                th.stack.push_back(std::move(child));

                std::vector<BranchThread> sub{std::move(th)};
                expand_choices_at_top(nodes, sub);
                for (auto& sth : sub) {
                    step_thread_one_byte(nodes, std::move(sth), b, out);
                }
                return;
            }

            if (f.arr_phase == ParseFrame::ArrPhase::kAfterElem) {
                if (is_ws_byte(b)) {
                    out.push_back(std::move(th));
                    return;
                }
                if (b == ']') {
                    if (nd && f.elem_count < nd->min_items) return;
                    if (!complete_top_value(th)) return;
                    out.push_back(std::move(th));
                    return;
                }
                if (b == ',') {
                    if (nd && f.elem_count >= nd->max_items) return;
                    if (elem_schema_for(f.elem_count) == -3) return;
                    f.arr_phase = ParseFrame::ArrPhase::kExpectElem;
                    out.push_back(std::move(th));
                    return;
                }
                return;
            }

            if (f.arr_phase == ParseFrame::ArrPhase::kExpectElem) {
                if (is_ws_byte(b)) {
                    out.push_back(std::move(th));
                    return;
                }
                const int32_t child_idx = elem_schema_for(f.elem_count);
                if (child_idx == -3) return;
                ParseFrame child{};
                child.kind     = ParseFrame::FrameKind::kDispatch;
                child.node_idx = child_idx;
                th.stack.push_back(std::move(child));

                std::vector<BranchThread> sub{std::move(th)};
                expand_choices_at_top(nodes, sub);
                for (auto& sth : sub) {
                    step_thread_one_byte(nodes, std::move(sth), b, out);
                }
                return;
            }
            return;
        }

        /* 6. JSON Object */
        if (f.kind == ParseFrame::FrameKind::kObject) {
            const CompiledSchemaNode* nd =
                (f.node_idx >= 0 &&
                 nodes[static_cast<size_t>(f.node_idx)].kind == CompiledSchemaNode::Kind::kObject)
                    ? &nodes[static_cast<size_t>(f.node_idx)]
                    : nullptr;

            auto can_close_obj = [&]() noexcept -> bool {
                if (!nd) return true;
                if ((f.seen_props_mask & nd->required_mask) != nd->required_mask) return false;
                if (f.prop_count < nd->min_properties || f.prop_count > nd->max_properties) {
                    return false;
                }
                return true;
            };

            auto key_prefix_admissible = [&](const std::string& key, bool exact) -> bool {
                if (!nd || nd->allow_additional) return true;
                for (size_t pi = 0u; pi < nd->properties.size(); ++pi) {
                    if (pi < 64u && ((f.seen_props_mask >> pi) & 1ULL) != 0ULL) {
                        continue; /* Reject duplicate known keys */
                    }
                    const std::string& pname = nd->properties[pi].name;
                    if (exact) {
                        if (pname == key) return true;
                    } else if (pname.size() >= key.size() &&
                               std::memcmp(pname.data(), key.data(), key.size()) == 0) {
                        return true;
                    }
                }
                return false;
            };

            if (f.obj_phase == ParseFrame::ObjPhase::kAfterOpen) {
                if (is_ws_byte(b)) {
                    out.push_back(std::move(th));
                    return;
                }
                if (b == '}') {
                    if (!can_close_obj()) return;
                    if (!complete_top_value(th)) return;
                    out.push_back(std::move(th));
                    return;
                }
                if (b == '"') {
                    if (nd && f.prop_count >= nd->max_properties) return;
                    if (!key_prefix_admissible("", false)) return;
                    f.obj_phase       = ParseFrame::ObjPhase::kInKey;
                    f.key_accum.clear();
                    f.key_in_escape   = false;
                    f.key_unicode_rem = 0u;
                    out.push_back(std::move(th));
                    return;
                }
                return;
            }

            if (f.obj_phase == ParseFrame::ObjPhase::kInKey) {
                if (f.key_unicode_rem > 0u) {
                    if (hex_nibble(b) < 0) return;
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
                        case 'u':  f.key_unicode_rem = 4u; out.push_back(std::move(th)); return;
                        default:   return;
                    }
                    if (!key_prefix_admissible(f.key_accum, false)) return;
                    out.push_back(std::move(th));
                    return;
                }
                if (b < 0x20u) return;
                if (b == '\\') {
                    f.key_in_escape = true;
                    out.push_back(std::move(th));
                    return;
                }
                if (b == '"') {
                    if (!key_prefix_admissible(f.key_accum, true)) return;
                    f.obj_phase = ParseFrame::ObjPhase::kAfterKey;
                    out.push_back(std::move(th));
                    return;
                }
                f.key_accum.push_back(static_cast<char>(b));
                if (!key_prefix_admissible(f.key_accum, false)) return;
                out.push_back(std::move(th));
                return;
            }

            if (f.obj_phase == ParseFrame::ObjPhase::kAfterKey) {
                if (is_ws_byte(b)) {
                    out.push_back(std::move(th));
                    return;
                }
                if (b != ':') return;

                int32_t prop_schema = kAnyDynamicMarker;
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
                                          : kAnyDynamicMarker;
                    }
                }
                ++f.prop_count;
                f.key_accum.clear();

                ParseFrame child{};
                child.kind     = ParseFrame::FrameKind::kDispatch;
                child.node_idx = prop_schema;
                th.stack.push_back(std::move(child));

                std::vector<BranchThread> sub{std::move(th)};
                expand_choices_at_top(nodes, sub);
                out.insert(out.end(),
                           std::make_move_iterator(sub.begin()),
                           std::make_move_iterator(sub.end()));
                return;
            }

            if (f.obj_phase == ParseFrame::ObjPhase::kAfterValue) {
                if (is_ws_byte(b)) {
                    out.push_back(std::move(th));
                    return;
                }
                if (b == '}') {
                    if (!can_close_obj()) return;
                    if (!complete_top_value(th)) return;
                    out.push_back(std::move(th));
                    return;
                }
                if (b == ',') {
                    if (nd && f.prop_count >= nd->max_properties) return;
                    if (nd && !nd->allow_additional &&
                        nd->properties.size() <= 64u &&
                        f.prop_count >= nd->properties.size()) {
                        return; /* All known properties already emitted */
                    }
                    /* Transition to expecting next `"key"` (reuse kAfterOpen except disallow `}`) */
                    f.obj_phase = ParseFrame::ObjPhase::kInKey;
                    /* Wait for opening `"` of next key via a dedicated marker: */
                    /* Actually handle trailing whitespace after `,` cleanly by requiring `"`! */
                    f.key_accum = "\x01"; /* Sentinel: awaiting opening `"` after comma */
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

void step_thread_with_comma_key_fix(
    const std::vector<CompiledSchemaNode>& nodes,
    BranchThread th,
    uint8_t b,
    std::vector<BranchThread>& out)
{
    if (!th.root_finished && !th.stack.empty()) {
        ParseFrame& f = th.stack.back();
        if (f.kind == ParseFrame::FrameKind::kObject &&
            f.obj_phase == ParseFrame::ObjPhase::kInKey &&
            f.key_accum == "\x01") {
            if (is_ws_byte(b)) {
                out.push_back(std::move(th));
                return;
            }
            if (b != '"') return;
            f.key_accum.clear();
            f.key_in_escape   = false;
            f.key_unicode_rem = 0u;
            out.push_back(std::move(th));
            return;
        }
    }
    step_thread_one_byte(nodes, std::move(th), b, out);
}

bool is_thread_complete(
    const std::vector<CompiledSchemaNode>& nodes,
    const BranchThread& th) noexcept
{
    if (th.root_finished) return true;
    /* Top-level standalone number completes at EOF without needing trailing delimiter */
    if (th.stack.size() == 1u && th.stack[0].kind == ParseFrame::FrameKind::kNumber) {
        const ParseFrame& f = th.stack[0];
        if (!is_num_phase_accepting(f.num_phase)) return false;
        if (f.node_idx >= 0) {
            return check_number_bounds(nodes[static_cast<size_t>(f.node_idx)], f.num_buf);
        }
        return true;
    }
    return false;
}

} // namespace

/* ============================================================================
 * JsonSchemaGrammar::State & Public Methods
 * ============================================================================ */

struct JsonSchemaGrammar::State {
    std::vector<BranchThread> threads{};
    bool                      is_root_one_of = false;
};

int32_t JsonSchemaGrammar::compile_node_recursive(
    const JsonValue& node_json,
    const JsonValue& root_json,
    uint32_t depth,
    std::string* out_err)
{
    if (depth > 64u) {
        if (out_err) *out_err = "JSON Schema compilation exceeded maximum depth (64)";
        return -1;
    }

    if (node_json.is_bool()) {
        if (!node_json.as_bool()) {
            if (out_err) *out_err = "Unsatisfiable `false` JSON Schema";
            return -1;
        }
        CompiledSchemaNode any_nd{};
        any_nd.kind = CompiledSchemaNode::Kind::kAny;
        const int32_t idx = static_cast<int32_t>(nodes_.size());
        nodes_.push_back(std::move(any_nd));
        return idx;
    }

    if (!node_json.is_object()) {
        if (out_err) *out_err = "JSON Schema node must be an object or boolean";
        return -1;
    }

    /* 1. Local `$ref` resolution (`#/$defs/...`, `#/definitions/...`, `#`) */
    if (const JsonValue* ref_v = node_json.find("$ref"); ref_v && ref_v->is_string()) {
        const JsonValue* target = resolve_json_pointer_ref(ref_v->as_string(), root_json);
        if (!target) {
            if (out_err) *out_err = "Unresolvable JSON Schema $ref: " + ref_v->as_string();
            return -1;
        }
        return compile_node_recursive(*target, root_json, depth + 1u, out_err);
    }

    /* 2. `anyOf` / `oneOf` */
    for (const char* kw : {"anyOf", "oneOf"}) {
        if (const JsonValue* opts = node_json.find(kw); opts && opts->is_array()) {
            if (opts->size() == 0u) {
                if (out_err) *out_err = std::string(kw) + " array must not be empty";
                return -1;
            }
            const int32_t my_idx = static_cast<int32_t>(nodes_.size());
            CompiledSchemaNode choice{};
            choice.kind = (std::strcmp(kw, "oneOf") == 0)
                              ? CompiledSchemaNode::Kind::kOneOf
                              : CompiledSchemaNode::Kind::kAnyOf;
            nodes_.push_back(std::move(choice));

            std::vector<int32_t> branches;
            branches.reserve(opts->size());
            // Tool inputs often use anyOf/oneOf only to select required
            // keys. Each alternative must also satisfy the enclosing object.
            const bool object_type = node_json.get_or_null("type").as_string() == "object";
            const bool object_union = object_type || node_json.contains("properties") ||
                node_json.contains("required") || node_json.contains("additionalProperties");
            JsonValue common;
            if (object_union) {
                common = node_json;
                common.erase(kw);
            }
            for (const auto& opt : opts->as_array()) {
                const JsonValue* arm = &opt;
                JsonValue merged;
                if (object_union) {
                    if (const auto* ref = opt.find("$ref"); ref && ref->is_string()) {
                        arm = resolve_json_pointer_ref(ref->as_string(), root_json);
                        if (!arm) {
                            if (out_err) *out_err = "Unresolvable object union reference";
                            return -1;
                        }
                    }
                    if (arm->is_bool() && !arm->as_bool()) continue;
                    const auto& branch_type = arm->get_or_null("type");
                    if (object_type && branch_type.is_string() && branch_type.as_string() != "object") continue;
                    if (!arm->is_object() && !arm->is_bool()) {
                        if (out_err) *out_err = "Invalid object union branch";
                        return -1;
                    }
                    merged = common;
                    JsonValue all = merged.get_or_null("allOf");
                    all.push_back(*arm);
                    merged.set("allOf", std::move(all));
                    arm = &merged;
                }
                const int32_t cidx = compile_node_recursive(*arm, root_json, depth + 1u, out_err);
                if (cidx < 0) return -1;
                branches.push_back(cidx);
            }
            if (branches.empty()) {
                if (out_err) *out_err = "No compatible object union branch";
                return -1;
            }
            nodes_[static_cast<size_t>(my_idx)].branch_indices = std::move(branches);
            return my_idx;
        }
    }

    /* 3. `allOf` single/merged object flattening */
    if (const JsonValue* all_of = node_json.find("allOf"); all_of && all_of->is_array()) {
        JsonValue merged = node_json;
        merged.erase("allOf");
        for (const auto& sub : all_of->as_array()) {
            const JsonValue* resolved = &sub;
            if (sub.is_object()) {
                if (const JsonValue* r = sub.find("$ref"); r && r->is_string()) {
                    const JsonValue* t = resolve_json_pointer_ref(r->as_string(), root_json);
                    if (t) resolved = t;
                }
            }
            if (resolved->is_object()) {
                for (const auto& kv : resolved->as_object()) {
                    if (kv.first == "properties" && merged.contains("properties")) {
                        JsonValue props = merged.get_or_null("properties");
                        for (const auto& [name, value] : kv.second.as_object()) {
                            if (const auto* prior = props.find(name); prior && prior->is_object() && value.is_object()) {
                                // Refine overlapping properties recursively, preserving the outer type.
                                props.set(name, JsonValue::make_object({{"allOf", JsonValue::Array{*prior, value}}}));
                            } else {
                                props.set(name, value);
                            }
                        }
                        merged.set("properties", std::move(props));
                    } else if (kv.first == "required" && merged.contains("required")) {
                        JsonValue reqs = merged.get_or_null("required");
                        for (const auto& rv : kv.second.as_array()) {
                            reqs.push_back(rv);
                        }
                        merged.set("required", std::move(reqs));
                    } else if (!merged.contains(kv.first) ||
                               (kv.first == "additionalProperties" && kv.second.is_bool() && !kv.second.as_bool())) {
                        merged.set(kv.first, kv.second);
                    } else if (kv.second.is_number()) {
                        const double before = merged.get_or_null(kv.first).as_double();
                        const double after = kv.second.as_double();
                        if ((kv.first.starts_with("min") && after > before) ||
                            (kv.first.starts_with("max") && after < before)) merged.set(kv.first, kv.second);
                    }
                }
            }
        }
        return compile_node_recursive(merged, root_json, depth + 1u, out_err);
    }

    /* 4. `const` or non-string `enum` */
    if (const JsonValue* cval = node_json.find("const"); cval != nullptr) {
        CompiledSchemaNode nd{};
        if (cval->is_string()) {
            nd.kind = CompiledSchemaNode::Kind::kString;
            nd.has_enum_strings = true;
            nd.enum_strings.push_back(cval->as_string());
        } else {
            nd.kind = CompiledSchemaNode::Kind::kEnum;
            nd.enum_literals.push_back(cval->dump_sorted_compact());
        }
        const int32_t idx = static_cast<int32_t>(nodes_.size());
        nodes_.push_back(std::move(nd));
        return idx;
    }

    if (const JsonValue* eval = node_json.find("enum"); eval && eval->is_array()) {
        if (eval->size() == 0u) {
            if (out_err) *out_err = "JSON Schema `enum` must not be empty";
            return -1;
        }
        bool all_strings = true;
        for (const auto& item : eval->as_array()) {
            if (!item.is_string()) {
                all_strings = false;
                break;
            }
        }
        CompiledSchemaNode nd{};
        if (all_strings) {
            nd.kind = CompiledSchemaNode::Kind::kString;
            nd.has_enum_strings = true;
            for (const auto& item : eval->as_array()) {
                nd.enum_strings.push_back(item.as_string());
            }
        } else {
            nd.kind = CompiledSchemaNode::Kind::kEnum;
            for (const auto& item : eval->as_array()) {
                nd.enum_literals.push_back(item.dump_sorted_compact());
            }
        }
        const int32_t idx = static_cast<int32_t>(nodes_.size());
        nodes_.push_back(std::move(nd));
        return idx;
    }

    /* 5. Multi-type union `type: ["string", "null"]` */
    const JsonValue* type_field = node_json.find("type");
    if (type_field && type_field->is_array()) {
        if (type_field->size() == 0u) {
            if (out_err) *out_err = "JSON Schema `type` array must not be empty";
            return -1;
        }
        const int32_t my_idx = static_cast<int32_t>(nodes_.size());
        CompiledSchemaNode choice{};
        choice.kind = CompiledSchemaNode::Kind::kAnyOf;
        nodes_.push_back(std::move(choice));

        std::vector<int32_t> branches;
        for (const auto& tv : type_field->as_array()) {
            if (!tv.is_string()) continue;
            JsonValue sub = node_json;
            sub.set("type", tv);
            const int32_t bidx = compile_node_recursive(sub, root_json, depth + 1u, out_err);
            if (bidx < 0) return -1;
            branches.push_back(bidx);
        }
        nodes_[static_cast<size_t>(my_idx)].branch_indices = std::move(branches);
        return my_idx;
    }

    std::string tname = (type_field && type_field->is_string()) ? type_field->as_string() : "";
    if (tname.empty()) {
        if (node_json.contains("properties") || node_json.contains("required") ||
            node_json.contains("additionalProperties")) {
            tname = "object";
        } else if (node_json.contains("items") || node_json.contains("prefixItems")) {
            tname = "array";
        } else if (node_json.contains("minLength") || node_json.contains("maxLength")) {
            tname = "string";
        } else if (node_json.contains("minimum") || node_json.contains("maximum") ||
                   node_json.contains("exclusiveMinimum") ||
                   node_json.contains("exclusiveMaximum")) {
            tname = "number";
        }
    }

    const int32_t my_idx = static_cast<int32_t>(nodes_.size());
    nodes_.emplace_back();

    if (tname == "object") {
        nodes_[static_cast<size_t>(my_idx)].kind = CompiledSchemaNode::Kind::kObject;
        if (const JsonValue* minp = node_json.find("minProperties"); minp && minp->is_number()) {
            nodes_[static_cast<size_t>(my_idx)].min_properties =
                static_cast<uint32_t>(std::max<int64_t>(0, minp->as_int64()));
        }
        if (const JsonValue* maxp = node_json.find("maxProperties"); maxp && maxp->is_number()) {
            nodes_[static_cast<size_t>(my_idx)].max_properties =
                static_cast<uint32_t>(std::max<int64_t>(0, maxp->as_int64()));
        }

        std::vector<std::string> req_names;
        if (const JsonValue* req = node_json.find("required"); req && req->is_array()) {
            for (const auto& r : req->as_array()) {
                if (r.is_string()) req_names.push_back(r.as_string());
            }
        }

        std::vector<SchemaProperty> compiled_props;
        uint64_t req_mask = 0ULL;

        if (const JsonValue* props = node_json.find("properties"); props && props->is_object()) {
            for (const auto& kv : props->as_object()) {
                const int32_t p_idx =
                    compile_node_recursive(kv.second, root_json, depth + 1u, out_err);
                if (p_idx < 0) return -1;
                const bool is_req =
                    std::find(req_names.begin(), req_names.end(), kv.first) != req_names.end();
                const size_t slot = compiled_props.size();
                if (is_req && slot < 64u) {
                    req_mask |= (1ULL << slot);
                }
                compiled_props.push_back(SchemaProperty{kv.first, p_idx, is_req});
            }
        }

        /* Ensure any required key missing from `properties` still gets registered */
        for (const auto& rn : req_names) {
            bool exists = false;
            for (const auto& cp : compiled_props) {
                if (cp.name == rn) {
                    exists = true;
                    break;
                }
            }
            if (!exists) {
                const int32_t any_idx =
                    compile_node_recursive(JsonValue(true), root_json, depth + 1u, out_err);
                const size_t slot = compiled_props.size();
                if (slot < 64u) req_mask |= (1ULL << slot);
                compiled_props.push_back(SchemaProperty{rn, any_idx, true});
            }
        }

        bool allow_add = true;
        int32_t add_idx = -1;
        if (const JsonValue* addp = node_json.find("additionalProperties"); addp != nullptr) {
            if (addp->is_bool()) {
                allow_add = addp->as_bool();
            } else if (addp->is_object()) {
                allow_add = true;
                add_idx = compile_node_recursive(*addp, root_json, depth + 1u, out_err);
                if (add_idx < 0) return -1;
            }
        }

        auto& self = nodes_[static_cast<size_t>(my_idx)];
        self.properties            = std::move(compiled_props);
        self.required_mask         = req_mask;
        self.allow_additional      = allow_add;
        self.additional_schema_idx = add_idx;
        return my_idx;
    }

    if (tname == "array") {
        nodes_[static_cast<size_t>(my_idx)].kind = CompiledSchemaNode::Kind::kArray;
        if (const JsonValue* mini = node_json.find("minItems"); mini && mini->is_number()) {
            nodes_[static_cast<size_t>(my_idx)].min_items =
                static_cast<uint32_t>(std::max<int64_t>(0, mini->as_int64()));
        }
        if (const JsonValue* maxi = node_json.find("maxItems"); maxi && maxi->is_number()) {
            nodes_[static_cast<size_t>(my_idx)].max_items =
                static_cast<uint32_t>(std::max<int64_t>(0, maxi->as_int64()));
        }

        std::vector<int32_t> pitems;
        if (const JsonValue* pfx = node_json.find("prefixItems"); pfx && pfx->is_array()) {
            for (const auto& el : pfx->as_array()) {
                const int32_t eidx = compile_node_recursive(el, root_json, depth + 1u, out_err);
                if (eidx < 0) return -1;
                pitems.push_back(eidx);
            }
        }

        int32_t items_idx = -1;
        bool allow_extra = true;
        if (const JsonValue* it = node_json.find("items"); it != nullptr) {
            if (it->is_bool()) {
                allow_extra = it->as_bool();
            } else if (it->is_object()) {
                items_idx = compile_node_recursive(*it, root_json, depth + 1u, out_err);
                if (items_idx < 0) return -1;
            }
        }

        auto& self = nodes_[static_cast<size_t>(my_idx)];
        self.prefix_items      = std::move(pitems);
        self.items_schema_idx  = items_idx;
        self.allow_extra_items = allow_extra;
        return my_idx;
    }

    if (tname == "string") {
        auto& self = nodes_[static_cast<size_t>(my_idx)];
        self.kind = CompiledSchemaNode::Kind::kString;
        if (const JsonValue* minl = node_json.find("minLength"); minl && minl->is_number()) {
            self.min_length = static_cast<uint32_t>(std::max<int64_t>(0, minl->as_int64()));
        }
        if (const JsonValue* maxl = node_json.find("maxLength"); maxl && maxl->is_number()) {
            self.max_length = static_cast<uint32_t>(std::max<int64_t>(0, maxl->as_int64()));
        }
        return my_idx;
    }

    if (tname == "number" || tname == "integer") {
        auto& self = nodes_[static_cast<size_t>(my_idx)];
        self.kind = (tname == "integer")
                        ? CompiledSchemaNode::Kind::kInteger
                        : CompiledSchemaNode::Kind::kNumber;
        if (const JsonValue* minv = node_json.find("minimum"); minv && minv->is_number()) {
            self.has_minimum   = true;
            self.exclusive_min = false;
            self.minimum       = minv->as_double();
        }
        if (const JsonValue* emin = node_json.find("exclusiveMinimum"); emin != nullptr) {
            if (emin->is_number()) {
                self.has_minimum   = true;
                self.exclusive_min = true;
                self.minimum       = emin->as_double();
            } else if (emin->is_bool() && emin->as_bool() && self.has_minimum) {
                self.exclusive_min = true;
            }
        }
        if (const JsonValue* maxv = node_json.find("maximum"); maxv && maxv->is_number()) {
            self.has_maximum   = true;
            self.exclusive_max = false;
            self.maximum       = maxv->as_double();
        }
        if (const JsonValue* emax = node_json.find("exclusiveMaximum"); emax != nullptr) {
            if (emax->is_number()) {
                self.has_maximum   = true;
                self.exclusive_max = true;
                self.maximum       = emax->as_double();
            } else if (emax->is_bool() && emax->as_bool() && self.has_maximum) {
                self.exclusive_max = true;
            }
        }
        if (const JsonValue* mult = node_json.find("multipleOf"); mult && mult->is_number()) {
            self.has_multiple_of = true;
            self.multiple_of     = mult->as_double();
        }
        return my_idx;
    }

    if (tname == "boolean") {
        nodes_[static_cast<size_t>(my_idx)].kind = CompiledSchemaNode::Kind::kBoolean;
        return my_idx;
    }

    if (tname == "null") {
        nodes_[static_cast<size_t>(my_idx)].kind = CompiledSchemaNode::Kind::kNull;
        return my_idx;
    }

    if (tname.empty()) {
        nodes_[static_cast<size_t>(my_idx)].kind = CompiledSchemaNode::Kind::kAny;
        return my_idx;
    }

    if (out_err) *out_err = "Unsupported JSON Schema `type`: " + tname;
    return -1;
}

bool JsonSchemaGrammar::compile(
    const JsonValue& schema,
    JsonSchemaGrammar& out_grammar,
    std::string* out_err)
{
    out_grammar = JsonSchemaGrammar{};
    out_grammar.canonical_json_ = schema.dump_sorted_compact();
    out_grammar.root_idx_ = out_grammar.compile_node_recursive(schema, schema, 0u, out_err);
    return out_grammar.root_idx_ >= 0;
}

bool JsonSchemaGrammar::compile_str(
    std::string_view schema_utf8,
    JsonSchemaGrammar& out_grammar,
    std::string* out_err)
{
    JsonValue parsed;
    if (!JsonValue::parse(schema_utf8, parsed, out_err)) {
        return false;
    }
    return compile(parsed, out_grammar, out_err);
}

std::shared_ptr<JsonSchemaGrammar::State> JsonSchemaGrammar::initial_state() const {
    auto st = std::make_shared<State>();
    if (!valid()) return st;

    st->is_root_one_of =
        (nodes_[static_cast<size_t>(root_idx_)].kind == CompiledSchemaNode::Kind::kOneOf);

    BranchThread init{};
    ParseFrame root_frame{};
    root_frame.kind     = ParseFrame::FrameKind::kDispatch;
    root_frame.node_idx = root_idx_;
    init.stack.push_back(std::move(root_frame));
    st->threads.push_back(std::move(init));
    expand_choices_at_top(nodes_, st->threads);
    return st;
}

std::shared_ptr<JsonSchemaGrammar::State> JsonSchemaGrammar::clone_state(const State& s) const {
    return std::make_shared<State>(s);
}

bool JsonSchemaGrammar::advance_byte(State& inout_state, uint8_t byte) const {
    if (inout_state.threads.empty()) return false;
    std::vector<BranchThread> next;
    next.reserve(inout_state.threads.size() * 2u);
    for (auto& th : inout_state.threads) {
        step_thread_with_comma_key_fix(nodes_, std::move(th), byte, next);
    }
    if (next.empty()) {
        inout_state.threads.clear();
        return false;
    }
    expand_choices_at_top(nodes_, next);
    /* Bound parallel NFA subset size cleanly on deeply ambiguous `anyOf` unions */
    if (next.size() > 64u) {
        next.resize(64u);
    }
    inout_state.threads = std::move(next);
    return true;
}

bool JsonSchemaGrammar::advance_bytes(State& inout_state, std::string_view bytes) const {
    if (bytes.empty()) return !inout_state.threads.empty();
    State tmp = inout_state;
    for (char c : bytes) {
        if (!advance_byte(tmp, static_cast<uint8_t>(c))) {
            return false;
        }
    }
    inout_state = std::move(tmp);
    return true;
}

bool JsonSchemaGrammar::can_accept_byte(const State& s, uint8_t byte) const {
    State tmp = s;
    return advance_byte(tmp, byte);
}

bool JsonSchemaGrammar::can_accept_bytes(const State& s, std::string_view bytes) const {
    State tmp = s;
    return advance_bytes(tmp, bytes);
}

bool JsonSchemaGrammar::is_complete(const State& s) const {
    size_t completed = 0u;
    for (const auto& th : s.threads) {
        if (is_thread_complete(nodes_, th)) {
            ++completed;
        }
    }
    if (s.is_root_one_of) {
        return completed == 1u;
    }
    return completed >= 1u;
}

bool JsonSchemaGrammar::validate_document(
    std::string_view json_doc,
    std::string* out_err) const
{
    if (!valid()) {
        if (out_err) *out_err = "Grammar is not compiled";
        return false;
    }
    auto st = initial_state();
    for (size_t i = 0u; i < json_doc.size(); ++i) {
        if (!advance_byte(*st, static_cast<uint8_t>(json_doc[i]))) {
            if (out_err) {
                *out_err = "JSON Schema constraint rejected byte at offset " + std::to_string(i);
            }
            return false;
        }
    }
    if (!is_complete(*st)) {
        if (out_err) *out_err = "JSON document ended before satisfying schema completeness";
        return false;
    }
    return true;
}

void JsonSchemaGrammar::compute_vocab_bitmask(
    const State& s,
    const TiktokenTokenizer& tokenizer,
    bool allow_close_response_token,
    std::vector<uint32_t>& out_bitmask) const
{
    const uint32_t V = tokenizer.vocab_size();
    const size_t words = (static_cast<size_t>(V) + 31u) / 32u;
    out_bitmask.assign(words, 0u);

    auto set_bit = [&](int32_t tid) {
        if (tid >= 0 && static_cast<uint32_t>(tid) < V) {
            const uint32_t u = static_cast<uint32_t>(tid);
            out_bitmask[u >> 5u] |= (1u << (u & 31u));
        }
    };

    /* Precompute 256-entry first-byte filter so 95%+ of tokens reject in 1 cycle! */
    uint8_t first_byte_ok[256]{};
    for (uint32_t b = 0u; b < 256u; ++b) {
        if (can_accept_byte(s, static_cast<uint8_t>(b))) {
            first_byte_ok[b] = 1u;
        }
    }

    const uint32_t base_v = tokenizer.base_bpe_vocab();
    for (uint32_t tid = 0u; tid < base_v; ++tid) {
        if (!tokenizer.is_valid_ordinary_token(static_cast<int32_t>(tid))) continue;
        const std::string_view piece = tokenizer.token_bytes(static_cast<int32_t>(tid));
        if (piece.empty()) continue;
        if (first_byte_ok[static_cast<uint8_t>(piece[0])] == 0u) continue;
        if (piece.size() == 1u || can_accept_bytes(s, piece)) {
            set_bit(static_cast<int32_t>(tid));
        }
    }

    if (allow_close_response_token && is_complete(s)) {
        set_bit(tokenizer.specials().xtml_close);
    }
}

/* ============================================================================
 * 2. DeferredGrammarController Implementation (`</think>` -> `<|open|>response<|sep|>`)
 * ============================================================================ */

DeferredGrammarController::DeferredGrammarController(
    const TiktokenTokenizer& tokenizer,
    JsonSchemaGrammar grammar,
    bool thinking_enabled)
    : tokenizer_(tokenizer),
      specials_(tokenizer.specials()),
      grammar_(std::move(grammar)),
      gstate_(grammar_.initial_state()),
      phase_(thinking_enabled ? Phase::kDormantInThink : Phase::kActiveInResponse)
{}

bool DeferredGrammarController::is_json_complete() const noexcept {
    if (phase_ == Phase::kCompletedResponse) return true;
    if (phase_ == Phase::kActiveInResponse && gstate_) {
        return grammar_.is_complete(*gstate_);
    }
    return false;
}

bool DeferredGrammarController::can_accept_token(int32_t token_id, uint32_t token_flags) const {
    DeferredGrammarController copy = *this;
    if (gstate_) {
        copy.gstate_ = grammar_.clone_state(*gstate_);
    }
    return copy.accept_token(token_id, token_flags);
}

bool DeferredGrammarController::accept_token(int32_t token_id, uint32_t token_flags) {
    const bool is_special = (token_flags & S16_TOK_FLAG_IS_SPECIAL) != 0u;

    /* 1. Dormant inside `<|open|>think...<|close|>think<|sep|>`:
     *    Unrestricted chain-of-thought reasoning; only premature EOS is forbidden! */
    if (phase_ == Phase::kDormantInThink) {
        if (is_special) {
            if (token_id == specials_.eos || token_id == specials_.legacy_eos) {
                return false; /* Cannot terminate before emitting JSON response */
            }
            if (token_id == specials_.xtml_close) {
                hdr_state_ = TagHdrState::kInClose;
                hdr_buf_.clear();
                return true;
            }
            if (token_id == specials_.xtml_open) {
                /* Recover if `<|close|>think` omitted `<|sep|>` */
                if (hdr_state_ == TagHdrState::kInClose && hdr_buf_ == "think") {
                    phase_     = Phase::kAwaitingResponseOpen;
                    hdr_state_ = TagHdrState::kInOpen;
                    hdr_buf_.clear();
                    return true;
                }
                hdr_state_ = TagHdrState::kNone;
                hdr_buf_.clear();
                return true;
            }
            if (token_id == specials_.xtml_sep) {
                if (hdr_state_ == TagHdrState::kInClose && hdr_buf_ == "think") {
                    phase_     = Phase::kAwaitingResponseOpen;
                    hdr_state_ = TagHdrState::kNone;
                    hdr_buf_.clear();
                    return true;
                }
                hdr_state_ = TagHdrState::kNone;
                hdr_buf_.clear();
                return true;
            }
            return true;
        }

        if (hdr_state_ == TagHdrState::kInClose) {
            hdr_buf_.append(tokenizer_.token_bytes(token_id));
            if (hdr_buf_.size() > 16u) {
                hdr_state_ = TagHdrState::kNone;
                hdr_buf_.clear();
            }
        }
        return true;
    }

    /* 2. Post-`</think>`, awaiting `<|open|>response<|sep|>` to strictly activate grammar! */
    if (phase_ == Phase::kAwaitingResponseOpen) {
        if (is_special) {
            if (token_id == specials_.xtml_open && hdr_state_ == TagHdrState::kNone) {
                hdr_state_ = TagHdrState::kInOpen;
                hdr_buf_.clear();
                return true;
            }
            if (token_id == specials_.xtml_sep &&
                hdr_state_ == TagHdrState::kInOpen && hdr_buf_ == "response") {
                phase_     = Phase::kActiveInResponse;
                hdr_state_ = TagHdrState::kNone;
                hdr_buf_.clear();
                return true;
            }
            return false;
        }

        const std::string_view piece = tokenizer_.token_bytes(token_id);
        if (hdr_state_ == TagHdrState::kNone) {
            /* Optional inter-channel whitespace before `<|open|>` */
            for (char c : piece) {
                if (c != ' ' && c != '\t' && c != '\r' && c != '\n') return false;
            }
            return true;
        }
        if (hdr_state_ == TagHdrState::kInOpen) {
            if (piece.empty()) return false;
            const std::string cand = hdr_buf_ + std::string(piece);
            static constexpr std::string_view kTarget = "response";
            if (cand.size() > kTarget.size() || kTarget.substr(0u, cand.size()) != cand) {
                return false;
            }
            hdr_buf_ = cand;
            return true;
        }
        return false;
    }

    /* 3. Active inside `<|open|>response<|sep|>`: strict JSON Schema enforcement! */
    if (phase_ == Phase::kActiveInResponse) {
        if (hdr_state_ == TagHdrState::kInClose) {
            if (is_special) {
                if (token_id == specials_.xtml_sep && hdr_buf_ == "response") {
                    phase_     = Phase::kCompletedResponse;
                    hdr_state_ = TagHdrState::kNone;
                    hdr_buf_.clear();
                    return true;
                }
                return false;
            }
            const std::string_view piece = tokenizer_.token_bytes(token_id);
            if (piece.empty()) return false;
            const std::string cand = hdr_buf_ + std::string(piece);
            static constexpr std::string_view kTarget = "response";
            if (cand.size() > kTarget.size() || kTarget.substr(0u, cand.size()) != cand) {
                return false;
            }
            hdr_buf_ = cand;
            return true;
        }

        if (is_special) {
            /* `<|close|>response<|sep|>` is ONLY admissible once JSON Schema is complete! */
            if (token_id == specials_.xtml_close && gstate_ && grammar_.is_complete(*gstate_)) {
                hdr_state_ = TagHdrState::kInClose;
                hdr_buf_.clear();
                return true;
            }
            return false;
        }

        if (!gstate_) return false;
        const std::string_view piece = tokenizer_.token_bytes(token_id);
        return grammar_.advance_bytes(*gstate_, piece);
    }

    /* 4. Completed response: admit `<|close|>message<|sep|>` and `<|end_of_msg|>` */
    if (phase_ == Phase::kCompletedResponse) {
        if (is_special) {
            if (token_id == specials_.eos || token_id == specials_.legacy_eos) {
                return hdr_state_ == TagHdrState::kNone;
            }
            if (token_id == specials_.xtml_close && hdr_state_ == TagHdrState::kNone) {
                hdr_state_ = TagHdrState::kInClose;
                hdr_buf_.clear();
                return true;
            }
            if (token_id == specials_.xtml_sep &&
                hdr_state_ == TagHdrState::kInClose && hdr_buf_ == "message") {
                hdr_state_ = TagHdrState::kNone;
                hdr_buf_.clear();
                return true;
            }
            return false;
        }
        const std::string_view piece = tokenizer_.token_bytes(token_id);
        if (hdr_state_ == TagHdrState::kInClose) {
            const std::string cand = hdr_buf_ + std::string(piece);
            static constexpr std::string_view kTarget = "message";
            if (cand.size() > kTarget.size() || kTarget.substr(0u, cand.size()) != cand) {
                return false;
            }
            hdr_buf_ = cand;
            return true;
        }
        for (char c : piece) {
            if (c != ' ' && c != '\t' && c != '\r' && c != '\n') return false;
        }
        return true;
    }

    return false;
}

void DeferredGrammarController::compute_allowed_token_bitmask(
    std::vector<uint32_t>& out_bitmask) const
{
    const uint32_t V = tokenizer_.vocab_size();
    const size_t words = (static_cast<size_t>(V) + 31u) / 32u;

    if (phase_ == Phase::kDormantInThink) {
        /* Allow all defined base BPE tokens + XTML tag tokens; mask out premature EOS */
        out_bitmask.assign(words, 0u);
        auto set_bit = [&](int32_t tid) {
            if (tid >= 0 && static_cast<uint32_t>(tid) < V) {
                const uint32_t u = static_cast<uint32_t>(tid);
                out_bitmask[u >> 5u] |= (1u << (u & 31u));
            }
        };
        const uint32_t base_v = tokenizer_.base_bpe_vocab();
        for (uint32_t tid = 0u; tid < base_v; ++tid) {
            if (tokenizer_.is_valid_ordinary_token(static_cast<int32_t>(tid))) {
                set_bit(static_cast<int32_t>(tid));
            }
        }
        set_bit(specials_.xtml_close);
        set_bit(specials_.xtml_sep);
        set_bit(specials_.xtml_open);
        return;
    }

    if (phase_ == Phase::kActiveInResponse && hdr_state_ == TagHdrState::kNone && gstate_) {
        grammar_.compute_vocab_bitmask(*gstate_, tokenizer_, true, out_bitmask);
        return;
    }

    /* Structural transition phases (`kAwaitingResponseOpen`, closing tag headers, `kCompletedResponse`) */
    out_bitmask.assign(words, 0u);
    auto test_and_set = [&](int32_t tid, uint32_t flags) {
        if (can_accept_token(tid, flags)) {
            const uint32_t u = static_cast<uint32_t>(tid);
            out_bitmask[u >> 5u] |= (1u << (u & 31u));
        }
    };
    const uint32_t base_v = tokenizer_.base_bpe_vocab();
    for (uint32_t tid = 0u; tid < base_v; ++tid) {
        if (tokenizer_.is_valid_ordinary_token(static_cast<int32_t>(tid))) {
            test_and_set(static_cast<int32_t>(tid), 0u);
        }
    }
    test_and_set(specials_.xtml_open,  S16_TOK_FLAG_IS_SPECIAL);
    test_and_set(specials_.xtml_close, S16_TOK_FLAG_IS_SPECIAL);
    test_and_set(specials_.xtml_sep,   S16_TOK_FLAG_IS_SPECIAL);
    test_and_set(specials_.eos,        S16_TOK_FLAG_IS_SPECIAL);
}

bool extract_json_schema_from_format(
    const JsonValue& fmt_obj,
    std::string& out_format_type,
    JsonValue& out_schema,
    std::string* out_err)
{
    out_format_type = "text";
    out_schema = nullptr;
    if (fmt_obj.is_null()) return true;
    if (fmt_obj.is_string()) {
        out_format_type = fmt_obj.as_string();
        return true;
    }
    if (!fmt_obj.is_object()) {
        if (out_err) *out_err = "response_format must be an object or string";
        return false;
    }

    out_format_type = fmt_obj.get_or_null("type").as_string_or("text");
    if (out_format_type != "json_schema") {
        return true;
    }

    /* Support both OpenAI Chat `{type:"json_schema", json_schema:{schema:{...}}}`
     * and OpenAI Responses `{type:"json_schema", name:"...", schema:{...}}` */
    if (const JsonValue* s_direct = fmt_obj.find("schema"); s_direct != nullptr) {
        out_schema = *s_direct;
        return true;
    }
    const JsonValue* js_wrap = fmt_obj.find("json_schema");
    if (!js_wrap || !js_wrap->is_object()) {
        if (out_err) *out_err = "response_format.type=='json_schema' missing schema definition";
        return false;
    }
    if (const JsonValue* inner = js_wrap->find("schema"); inner != nullptr) {
        out_schema = *inner;
    } else {
        out_schema = *js_wrap;
    }
    return true;
}

} // namespace s16::front
