#ifndef S16_FRONT_JSON_HPP_
#define S16_FRONT_JSON_HPP_

#include <cstddef>
#include <cstdint>
#include <string>
#include <string_view>
#include <utility>
#include <vector>

namespace s16::front {

/* ============================================================================
 * Pure C++20 RFC-8259 JSON Value, Parser & Deterministic Sorted-Key Serializer
 * ============================================================================ */

enum class JsonType : uint8_t {
    kNull   = 0,
    kBool   = 1,
    kInt    = 2,
    kUint   = 3,
    kFloat  = 4,
    kString = 5,
    kArray  = 6,
    kObject = 7
};

struct JsonDumpOptions {
    bool sort_keys    = false; /* Recursive lexicographical key sort (XTML tool-declare) */
    bool compact      = true;  /* true: "," & ":"; false: ", " & ": " */
    bool ensure_ascii = false; /* false: preserve valid UTF-8 raw bytes */
};

class JsonValue {
public:
    using Array  = std::vector<JsonValue>;
    using Member = std::pair<std::string, JsonValue>;
    using Object = std::vector<Member>;

    JsonValue() noexcept = default;
    JsonValue(std::nullptr_t) noexcept : type_(JsonType::kNull) {}
    JsonValue(bool b) noexcept : type_(JsonType::kBool), bool_val_(b) {}
    JsonValue(int32_t v) noexcept : type_(JsonType::kInt), int_val_(v) {}
    JsonValue(int64_t v) noexcept : type_(JsonType::kInt), int_val_(v) {}
    JsonValue(uint32_t v) noexcept : type_(JsonType::kUint), uint_val_(v) {}
    JsonValue(uint64_t v) noexcept : type_(JsonType::kUint), uint_val_(v) {}
    JsonValue(double v) noexcept : type_(JsonType::kFloat), float_val_(v) {}
    JsonValue(const char* s) : type_(JsonType::kString), str_val_(s ? s : "") {}
    JsonValue(std::string s) noexcept : type_(JsonType::kString), str_val_(std::move(s)) {}
    JsonValue(std::string_view sv) : type_(JsonType::kString), str_val_(sv) {}
    JsonValue(Array arr) noexcept : type_(JsonType::kArray), arr_val_(std::move(arr)) {}
    JsonValue(Object obj) noexcept : type_(JsonType::kObject), obj_val_(std::move(obj)) {}

    static JsonValue make_array(Array arr = {}) { return JsonValue(std::move(arr)); }
    static JsonValue make_object(Object obj = {}) { return JsonValue(std::move(obj)); }

    JsonType type() const noexcept { return type_; }
    bool is_null() const noexcept   { return type_ == JsonType::kNull; }
    bool is_bool() const noexcept   { return type_ == JsonType::kBool; }
    bool is_int() const noexcept    { return type_ == JsonType::kInt || type_ == JsonType::kUint; }
    bool is_float() const noexcept  { return type_ == JsonType::kFloat; }
    bool is_number() const noexcept {
        return type_ == JsonType::kInt || type_ == JsonType::kUint || type_ == JsonType::kFloat;
    }
    bool is_string() const noexcept { return type_ == JsonType::kString; }
    bool is_array() const noexcept  { return type_ == JsonType::kArray; }
    bool is_object() const noexcept { return type_ == JsonType::kObject; }

    /* Exact XTML argument type tag: "string"|"number"|"boolean"|"array"|"object"|"null" */
    const char* xtml_type_name() const noexcept {
        switch (type_) {
            case JsonType::kString: return "string";
            case JsonType::kInt:
            case JsonType::kUint:
            case JsonType::kFloat:  return "number";
            case JsonType::kBool:   return "boolean";
            case JsonType::kArray:  return "array";
            case JsonType::kObject: return "object";
            case JsonType::kNull:
            default:                return "null";
        }
    }

    bool as_bool(bool def = false) const noexcept {
        return (type_ == JsonType::kBool) ? bool_val_ : def;
    }

    int64_t as_int64(int64_t def = 0) const noexcept {
        if (type_ == JsonType::kInt) return int_val_;
        if (type_ == JsonType::kUint) return static_cast<int64_t>(uint_val_);
        if (type_ == JsonType::kFloat) return static_cast<int64_t>(float_val_);
        return def;
    }

    uint64_t as_uint64(uint64_t def = 0) const noexcept {
        if (type_ == JsonType::kUint) return uint_val_;
        if (type_ == JsonType::kInt && int_val_ >= 0) return static_cast<uint64_t>(int_val_);
        if (type_ == JsonType::kFloat && float_val_ >= 0.0) return static_cast<uint64_t>(float_val_);
        return def;
    }

    double as_double(double def = 0.0) const noexcept {
        if (type_ == JsonType::kFloat) return float_val_;
        if (type_ == JsonType::kInt) return static_cast<double>(int_val_);
        if (type_ == JsonType::kUint) return static_cast<double>(uint_val_);
        return def;
    }

    const std::string& as_string() const noexcept {
        static const std::string kEmpty{};
        return (type_ == JsonType::kString) ? str_val_ : kEmpty;
    }

    std::string as_string_or(std::string_view def) const {
        return (type_ == JsonType::kString) ? str_val_ : std::string(def);
    }

    const std::string& raw_number_literal() const noexcept { return raw_num_; }
    void set_raw_number_literal(std::string raw) { raw_num_ = std::move(raw); }

    const Array& as_array() const noexcept {
        static const Array kEmpty{};
        return (type_ == JsonType::kArray) ? arr_val_ : kEmpty;
    }
    Array& mutable_array() {
        if (type_ != JsonType::kArray) {
            *this = JsonValue::make_array();
        }
        return arr_val_;
    }

    const Object& as_object() const noexcept {
        static const Object kEmpty{};
        return (type_ == JsonType::kObject) ? obj_val_ : kEmpty;
    }
    Object& mutable_object() {
        if (type_ != JsonType::kObject) {
            *this = JsonValue::make_object();
        }
        return obj_val_;
    }

    size_t size() const noexcept {
        if (type_ == JsonType::kArray) return arr_val_.size();
        if (type_ == JsonType::kObject) return obj_val_.size();
        return 0u;
    }

    void push_back(JsonValue v) {
        mutable_array().push_back(std::move(v));
    }

    void set(std::string_view key, JsonValue v) {
        auto& obj = mutable_object();
        for (auto& kv : obj) {
            if (kv.first == key) {
                kv.second = std::move(v);
                return;
            }
        }
        obj.emplace_back(std::string(key), std::move(v));
    }

    bool contains(std::string_view key) const noexcept {
        return find(key) != nullptr;
    }

    const JsonValue* find(std::string_view key) const noexcept {
        if (type_ != JsonType::kObject) return nullptr;
        for (const auto& kv : obj_val_) {
            if (kv.first == key) return &kv.second;
        }
        return nullptr;
    }

    JsonValue* find_mut(std::string_view key) noexcept {
        if (type_ != JsonType::kObject) return nullptr;
        for (auto& kv : obj_val_) {
            if (kv.first == key) return &kv.second;
        }
        return nullptr;
    }

    const JsonValue& get_or_null(std::string_view key) const noexcept {
        static const JsonValue kNullVal{};
        const JsonValue* p = find(key);
        return p ? *p : kNullVal;
    }

    bool erase(std::string_view key) {
        if (type_ != JsonType::kObject) return false;
        for (auto it = obj_val_.begin(); it != obj_val_.end(); ++it) {
            if (it->first == key) {
                obj_val_.erase(it);
                return true;
            }
        }
        return false;
    }

    bool operator==(const JsonValue& other) const noexcept;
    bool operator!=(const JsonValue& other) const noexcept { return !(*this == other); }

    /* Full RFC-8259 parser (supports UTF-8, \uHHHH + UTF-16 surrogate pairs, exact numbers) */
    static bool parse(std::string_view input, JsonValue& out_val, std::string* out_err = nullptr);

    /* Parses one JSON value starting at start_idx, setting out_end_idx past the value */
    static bool parse_prefix(
        std::string_view input,
        size_t start_idx,
        JsonValue& out_val,
        size_t& out_end_idx,
        std::string* out_err = nullptr);

    /* Serializers */
    std::string dump(const JsonDumpOptions& opts = {}) const;
    std::string dump_compact() const { return dump(JsonDumpOptions{false, true, false}); }
    std::string dump_sorted_compact() const { return dump(JsonDumpOptions{true, true, false}); }

    static void append_escaped_string(
        std::string_view raw,
        std::string& out,
        bool include_quotes = true,
        bool ensure_ascii = false);

private:
    JsonType    type_      = JsonType::kNull;
    bool        bool_val_  = false;
    int64_t     int_val_   = 0;
    uint64_t    uint_val_  = 0;
    double      float_val_ = 0.0;
    std::string raw_num_{};
    std::string str_val_{};
    Array       arr_val_{};
    Object      obj_val_{};
};

/* One-level-deep JSON object argument slicer matching Moonshot encoding_k3.py:
 *   - If value is a JSON string: `rendered_text` is the UNESCAPED raw string (`type="string"`).
 *   - Otherwise (`number`, `boolean`, `array`, `object`, `null`): `rendered_text` preserves
 *     the exact original JSON literal slice (e.g. `1e2`, `[1, 2]`, `true`, `null`). */
struct ParsedJsonObjectArg {
    std::string key;
    std::string xtml_type;
    std::string rendered_text;
    JsonValue   parsed_value;
};

bool parse_json_arguments_one_level(
    std::string_view json_obj_str,
    std::vector<ParsedJsonObjectArg>& out_args,
    std::string* out_err = nullptr);

} // namespace s16::front

#endif /* S16_FRONT_JSON_HPP_ */
