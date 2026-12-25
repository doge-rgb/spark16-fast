#ifndef S16_FRONT_GRAMMAR_HPP_
#define S16_FRONT_GRAMMAR_HPP_

#include <cstddef>
#include <cstdint>
#include <limits>
#include <memory>
#include <string>
#include <string_view>
#include <vector>

#include "s16_json.hpp"
#include "s16_tiktoken.hpp"

namespace s16::front {

/* ============================================================================
 * 1. Compiled JSON Schema Constrained-Decoding Automaton (`JsonSchemaGrammar`)
 *
 * Compiles RFC-8259 JSON Schema (`type`, `properties`, `required`,
 * `additionalProperties`, `minProperties`, `maxProperties`, `items`, `prefixItems`,
 * `minItems`, `maxItems`, `enum`, `const`, `minLength`, `maxLength`, `minimum`,
 * `maximum`, `exclusiveMinimum`, `exclusiveMaximum`, `multipleOf`, `$ref`/`$defs`,
 * `anyOf`/`oneOf`) into an incremental byte-by-byte pushdown state machine +
 * vocabulary bitmask generator (`ceil(vocab_size / 32)` uint32_t words).
 * ============================================================================ */

struct SchemaProperty {
    std::string name;
    int32_t     schema_idx = -1;
    bool        required   = false;
};

struct CompiledSchemaNode {
    enum class Kind : uint8_t {
        kAny     = 0,
        kObject  = 1,
        kArray   = 2,
        kString  = 3,
        kNumber  = 4,
        kInteger = 5,
        kBoolean = 6,
        kNull    = 7,
        kEnum    = 8,
        kAnyOf   = 9,
        kOneOf   = 10
    };

    Kind kind = Kind::kAny;

    std::vector<SchemaProperty> properties{};
    uint64_t                    required_mask         = 0ULL;
    bool                        allow_additional      = true;
    int32_t                     additional_schema_idx = -1;
    uint32_t                    min_properties        = 0u;
    uint32_t                    max_properties        = std::numeric_limits<uint32_t>::max();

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

class JsonSchemaGrammar {
public:
    struct State;

    JsonSchemaGrammar() = default;

    static bool compile(
        const JsonValue& schema,
        JsonSchemaGrammar& out_grammar,
        std::string* out_err = nullptr);

    static bool compile_str(
        std::string_view schema_utf8,
        JsonSchemaGrammar& out_grammar,
        std::string* out_err = nullptr);

    bool valid() const noexcept { return root_idx_ >= 0 && !nodes_.empty(); }
    const std::string& canonical_schema_json() const noexcept { return canonical_json_; }

    std::shared_ptr<State> initial_state() const;
    std::shared_ptr<State> clone_state(const State& s) const;

    /* Tests / advances state by a single byte or multi-byte token piece */
    bool can_accept_byte(const State& s, uint8_t byte) const;
    bool can_accept_bytes(const State& s, std::string_view bytes) const;
    bool advance_byte(State& inout_state, uint8_t byte) const;
    bool advance_bytes(State& inout_state, std::string_view bytes) const;

    /* True iff the top-level JSON value is syntactically & schema-complete */
    bool is_complete(const State& s) const;

    /* Validates an entire standalone JSON document against the compiled schema */
    bool validate_document(std::string_view json_doc, std::string* out_err = nullptr) const;

    /* Computes vocabulary bitmask (`bit = 1` -> allowed) over ordinary BPE + special tokens */
    void compute_vocab_bitmask(
        const State& s,
        const TiktokenTokenizer& tokenizer,
        bool allow_close_response_token,
        std::vector<uint32_t>& out_bitmask) const;

private:
    int32_t compile_node_recursive(
        const JsonValue& node_json,
        const JsonValue& root_json,
        uint32_t depth,
        std::string* out_err);

    std::vector<CompiledSchemaNode> nodes_{};
    int32_t                         root_idx_ = -1;
    std::string                     canonical_json_{};
};

/* ============================================================================
 * 2. `</think>`-Deferred XTML Constrained-Decoding Controller
 *
 * Lifecycle Invariant (Kimi K3.1 Pro XTML):
 *   - When `thinking_enabled == true` (prompt ends with `<|open|>think<|sep|>`):
 *     Starts in `Phase::kDormantInThink`. All chain-of-thought reasoning tokens
 *     inside `<|open|>think...<|close|>think<|sep|>` pass freely without JSON
 *     syntax restrictions (only premature `<|end_of_msg|>` is blocked!).
 *   - Upon genuine `<|close|>think<|sep|>` (`S16_TOK_FLAG_IS_SPECIAL`):
 *     Transitions to `Phase::kAwaitingResponseOpen` (admitting `<|open|>response<|sep|>`).
 *   - Strictly upon `<|open|>response<|sep|>`:
 *     Transitions to `Phase::kActiveInResponse` and arms `JsonSchemaGrammar`!
 *   - When `thinking_enabled == false` (prompt ends with `<|open|>response<|sep|>`):
 *     Starts directly in `Phase::kActiveInResponse`!
 * ============================================================================ */

class DeferredGrammarController {
public:
    enum class Phase : uint8_t {
        kDormantInThink       = 0, /* Inside <|open|>think...<|close|>think<|sep|> */
        kAwaitingResponseOpen = 1, /* Between <|close|>think<|sep|> and <|open|>response<|sep|> */
        kActiveInResponse     = 2, /* Strictly inside <|open|>response<|sep|>... */
        kCompletedResponse    = 3  /* Valid JSON complete & <|close|>response<|sep|> seen */
    };

    DeferredGrammarController(
        const TiktokenTokenizer& tokenizer,
        JsonSchemaGrammar grammar,
        bool thinking_enabled);

    Phase phase() const noexcept { return phase_; }
    bool is_grammar_active() const noexcept { return phase_ == Phase::kActiveInResponse; }
    bool is_json_complete() const noexcept;

    /* Checks whether (token_id, token_flags) is admissible in the current XTML phase */
    bool can_accept_token(int32_t token_id, uint32_t token_flags) const;

    /* Advances controller state on a committed token; returns false on grammar violation */
    bool accept_token(int32_t token_id, uint32_t token_flags);

    /* Computes full `ceil(vocab_size / 32)` uint32_t bitmask for current phase */
    void compute_allowed_token_bitmask(std::vector<uint32_t>& out_bitmask) const;

private:
    enum class TagHdrState : uint8_t {
        kNone     = 0,
        kInOpen   = 1,
        kInClose  = 2
    };

    const TiktokenTokenizer&                tokenizer_;
    SpecialTokenConfig                      specials_;
    JsonSchemaGrammar                       grammar_;
    std::shared_ptr<JsonSchemaGrammar::State> gstate_;
    Phase                                   phase_;
    TagHdrState                             hdr_state_ = TagHdrState::kNone;
    std::string                             hdr_buf_{};
};

/* Helper extracting JSON Schema from OpenAI `response_format` or Responses `text.format` */
bool extract_json_schema_from_format(
    const JsonValue& fmt_obj,
    std::string& out_format_type,
    JsonValue& out_schema,
    std::string* out_err = nullptr);

} // namespace s16::front

#endif /* S16_FRONT_GRAMMAR_HPP_ */
