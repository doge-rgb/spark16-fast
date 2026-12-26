#include "s16_grammar.hpp"
#include "s16_spec_planner.hpp"

#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <memory>
#include <string>
#include <string_view>
#include <vector>

namespace {

using s16::engine::EngineDeferredGrammarState;
using s16::engine::EngineJsonSchemaGrammar;
using s16::front::JsonSchemaGrammar;

#define CHECK(condition) do { \
    if (!(condition)) { \
        std::fprintf(stderr, "Grammar check failed at line %d: %s\n", __LINE__, #condition); \
        std::exit(1); \
    } \
} while (false)

struct GrammarPair {
    JsonSchemaGrammar front;
    std::shared_ptr<const EngineJsonSchemaGrammar> engine;

    explicit GrammarPair(const std::string& schema) {
        CHECK(JsonSchemaGrammar::compile_str(schema, front));
        engine = EngineJsonSchemaGrammar::compile_utf8(schema);
        CHECK(engine);
    }

    void check(std::string_view doc, bool expected) const {
        CHECK(front.validate_document(doc) == expected);
        CHECK(engine->validate_document(doc) == expected);
    }
};

std::string arguments_schema(const std::string& keyword) {
    return R"({
        "type":"object",
        "properties":{
            "path":{"type":"string","minLength":1},
            "text":{"type":"string"},
            "count":{"type":"integer","minimum":0}
        },
        "additionalProperties":false,
        "required":["path"],
        "$defs":{"ByText":{"required":["text"]}},
        ")" + keyword + R"(":[{"$ref":"#/$defs/ByText"},{"required":["count"]}]
    })";
}

void check_object_union(const std::string& keyword) {
    const GrammarPair pair(arguments_schema(keyword));
    pair.check(R"({"path":"x","text":"中文"})", true);
    pair.check(R"({"count":0,"path":"x"})", true);
    pair.check(R"({"path":"x","count":1,"text":"a"})", keyword == "anyOf");
    pair.check(R"({"text":"missing path"})", false);
    pair.check(R"({"count":1})", false);
    pair.check(R"({"path":"x"})", false);
    pair.check(R"({"path":"","count":1})", false);
    pair.check(R"({"path":"x","count":-1})", false);
    pair.check(R"({"path":"x","count":"1"})", false);
    pair.check(R"({"path":"x","text":"a","extra":true})", false);
    pair.check(R"({"path":null,"text":1})", false);
}

void check_branch_refinements() {
    // A branch can refine an existing property without replacing its type
    // or relaxing its bounds.
    const GrammarPair pair(R"({
        "type":"object","required":["n"],
        "properties":{"n":{"type":"integer","minimum":2}},
        "anyOf":[
            {"properties":{"n":{"maximum":4}}},
            {"properties":{"n":{"minimum":8}}},
            {"type":"null"}
        ]
    })");
    pair.check(R"({"n":3})", true);
    pair.check(R"({"n":10})", true);
    pair.check(R"({"n":1})", false);
    pair.check(R"({"n":3.5})", false);
    pair.check(R"({"n":6})", false);
    pair.check("null", false);
}

void check_forced_tool_union() {
    const std::string schema = arguments_schema("oneOf");
    const std::string envelope = R"({"s16_tool_choice":"named","name":"Read","tools":[
        {"function":{"name":"Read","parameters":)" + schema + R"(}}]})";
    auto plan = EngineJsonSchemaGrammar::compile_utf8(envelope);
    CHECK(plan);
    const auto cfg = S16ModelConfig::micro_16rank();
    s16::engine::EngineVocabTable vocab;
    vocab.init_synthetic_for_model(cfg);
    auto state = EngineDeferredGrammarState::make(plan, false);
    auto text = [&](std::string_view bytes) {
        for (unsigned char byte : bytes) CHECK(state.advance_token(cfg, vocab, byte));
    };
    auto tag = [&](int32_t start, std::string_view header) {
        CHECK(state.advance_token(cfg, vocab, start));
        text(header);
        CHECK(state.advance_token(cfg, vocab, cfg.xtml_sep_token_id));
    };
    tag(cfg.xtml_close_token_id, "response");
    tag(cfg.xtml_open_token_id, "tools");
    tag(cfg.xtml_open_token_id, R"(call tool="Read" index="1")");
    tag(cfg.xtml_open_token_id, R"(json type="object")");
    text(R"({"count":2)");
    std::vector<uint8_t> allowed;
    CHECK(state.compute_allowed_mask(cfg, vocab, allowed));
    CHECK(!allowed['}'] && allowed[',']);
    text(R"(,"path":"x"})");
    tag(cfg.xtml_close_token_id, "json");
    tag(cfg.xtml_close_token_id, "call");
    tag(cfg.xtml_close_token_id, "tools");
    tag(cfg.xtml_close_token_id, "message");
    CHECK(state.advance_token(cfg, vocab, cfg.eos_token_id));
}

} // namespace

int main() {
    check_object_union("anyOf");
    check_object_union("oneOf");
    check_branch_refinements();
    check_forced_tool_union();
    std::puts("PASS object unions in engine and HTTP grammars");
}
