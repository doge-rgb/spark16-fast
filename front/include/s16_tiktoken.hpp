#ifndef S16_FRONT_TIKTOKEN_HPP_
#define S16_FRONT_TIKTOKEN_HPP_

#include <cstddef>
#include <cstdint>
#include <string>
#include <string_view>
#include <vector>

#include "s16_config.h"
#include "s16_fast.h"

namespace s16::front {

/* ============================================================================
 * Kimi K3.1 Pro Special / Control Token Configuration
 * Supports:
 *   - Full Kimi K3.1 Pro (vocab = 163,840; base BPE = 163,584; 163584..163839)
 *   - mini_golden        (vocab = 1,024;   base BPE = 992;     992..1023)
 *   - micro_16rank       (vocab = 512;     base BPE = 480;     480..511)
 * ============================================================================ */

struct SpecialTokenConfig {
    uint32_t vocab_size       = S16_K31_VOCAB_SIZE;     /* 163840 */
    uint32_t base_bpe_vocab   = S16_K31_BASE_BPE_VOCAB; /* 163584 */
    int32_t  bos              = S16_TOK_BOS;            /* 163584 [BOS] */
    int32_t  legacy_eos       = S16_TOK_LEGACY_EOS;     /* 163585 [EOS] */
    int32_t  eos              = S16_TOK_EOS;            /* 163586 <|end_of_msg|> */
    int32_t  xtml_open        = S16_TOK_XTML_OPEN;      /* 163587 <|open|> */
    int32_t  xtml_close       = S16_TOK_XTML_CLOSE;     /* 163588 <|close|> */
    int32_t  xtml_sep         = S16_TOK_XTML_SEP;       /* 163589 <|sep|> */
    int32_t  media_begin      = S16_TOK_MEDIA_BEGIN;    /* 163602 <|media_begin|> */
    int32_t  media_content    = S16_TOK_MEDIA_CONTENT;  /* 163603 <|media_content|> */
    int32_t  media_end        = S16_TOK_MEDIA_END;      /* 163604 <|media_end|> */
    int32_t  media_pad        = S16_TOK_MEDIA_PAD;      /* 163605 <|media_pad|> */
    int32_t  osagent_mode     = S16_TOK_OSAGENT_MODE;   /* 163649 <osagent_mode> */
    int32_t  unk              = S16_TOK_UNK;            /* 163838 [UNK] */
    int32_t  pad              = S16_TOK_PAD;            /* 163839 PAD/MASK */

    static constexpr SpecialTokenConfig kimi_k31_pro() noexcept {
        return SpecialTokenConfig{};
    }

    static constexpr SpecialTokenConfig from_model_vocab(uint32_t model_vocab_size) noexcept {
        if (model_vocab_size == 1024u) {
            /* Exact match to S16ModelConfig::mini_golden() in s16_config.h */
            SpecialTokenConfig c{};
            c.vocab_size     = 1024u;
            c.base_bpe_vocab = 992u;
            c.bos            = 992;
            c.legacy_eos     = 993;
            c.eos            = 994;
            c.xtml_open      = 995;
            c.xtml_close     = 996;
            c.xtml_sep       = 997;
            c.media_begin    = 1002;
            c.media_content  = 1003;
            c.media_end      = 1004;
            c.media_pad      = 1005;
            c.osagent_mode   = 1010;
            c.unk            = 1022;
            c.pad            = 1023;
            return c;
        }
        if (model_vocab_size == 512u) {
            /* Exact match to S16ModelConfig::micro_16rank() in s16_config.h */
            SpecialTokenConfig c{};
            c.vocab_size     = 512u;
            c.base_bpe_vocab = 480u;
            c.bos            = 480;
            c.legacy_eos     = 481;
            c.eos            = 482;
            c.xtml_open      = 483;
            c.xtml_close     = 484;
            c.xtml_sep       = 485;
            c.media_begin    = 490;
            c.media_content  = 491;
            c.media_end      = 492;
            c.media_pad      = 493;
            c.osagent_mode   = 498;
            c.unk            = 510;
            c.pad            = 511;
            return c;
        }
        return kimi_k31_pro();
    }

    constexpr bool is_control_or_special_id(int32_t tok_id) const noexcept {
        return tok_id >= static_cast<int32_t>(base_bpe_vocab) &&
               tok_id < static_cast<int32_t>(vocab_size);
    }
};

/* ============================================================================
 * Open-Addressed Fibonacci-Hashed FlatMergeMap & FlatPieceMap
 * ============================================================================ */

class FlatMergeMap {
public:
    struct Entry {
        uint64_t pair_key;    /* (uint64_t(left) << 32) | uint64_t(right); UINT64_MAX = empty */
        uint32_t merged_rank;
        uint32_t reserved;
    };

    FlatMergeMap() = default;

    void init_capacity(size_t expected_entries);
    void insert(uint32_t left_rank, uint32_t right_rank, uint32_t merged_rank);
    bool find(uint32_t left_rank, uint32_t right_rank, uint32_t& out_merged_rank) const noexcept;
    size_t size() const noexcept { return count_; }

private:
    static constexpr uint64_t kEmptyKey = ~uint64_t{0};

    static constexpr uint64_t pack_pair(uint32_t l, uint32_t r) noexcept {
        return (static_cast<uint64_t>(l) << 32u) | static_cast<uint64_t>(r);
    }

    size_t probe_start(uint64_t key) const noexcept {
        /* 64-bit Fibonacci multiplicative hash */
        return static_cast<size_t>((key * 0x9E3779B97F4A7C15ULL) >> shift_);
    }

    std::vector<Entry> table_{};
    size_t             mask_  = 0u;
    unsigned           shift_ = 64u;
    size_t             count_ = 0u;
};

class FlatPieceMap {
public:
    struct Slot {
        uint64_t hash;        /* FNV-1a64 (never 0; 0 = empty) */
        uint32_t arena_off;
        uint32_t byte_len;
        uint32_t rank;
        uint32_t pad;
    };

    void init_capacity(size_t expected_entries, size_t expected_arena_bytes);
    void insert(std::string_view piece, uint32_t rank);
    bool find(std::string_view piece, uint32_t& out_rank) const noexcept;
    size_t size() const noexcept { return count_; }

private:
    static uint64_t hash_bytes(std::string_view sv) noexcept {
        uint64_t h = 14695981039346656037ULL;
        for (char c : sv) {
            h ^= static_cast<uint8_t>(c);
            h *= 1099511628211ULL;
        }
        return (h == 0ULL) ? 1ULL : h;
    }

    std::vector<Slot>    slots_{};
    std::vector<uint8_t> arena_{};
    size_t               mask_  = 0u;
    size_t               count_ = 0u;
};

/* ============================================================================
 * MarkedText & EncodeSegment: Anti-Injection Token Provenance
 *
 * Security Invariant:
 *   - Untrusted user/tool/attribute text is ALWAYS placed in an EncodeSegment
 *     with `is_special = false` and encoded exclusively via `encode_ordinary`,
 *     which ONLY emits base BPE IDs in `[0, base_bpe_vocab - 1]`.
 *   - Literal strings such as "<|open|>", "<|end_of_msg|>", or "<|close|>think"
 *     inside user text NEVER produce control token IDs `163584..163839`!
 *   - Output tokens carry `S16_TOK_FLAG_IS_SPECIAL` provenance so decoded prose
 *     spelling "<|open|>tools<|sep|>" never spoofs XTML tool calls or </think>.
 * ============================================================================ */

struct EncodeSegment {
    std::string text;
    int32_t     special_token_id = -1;
    bool        is_special       = false;

    static EncodeSegment ordinary(std::string s) {
        return EncodeSegment{std::move(s), -1, false};
    }
    static EncodeSegment special(int32_t tok_id, std::string literal = {}) {
        return EncodeSegment{std::move(literal), tok_id, true};
    }
};

struct MarkedToken {
    int32_t  token_id    = 0;
    uint32_t token_flags = 0u; /* S16_TOK_FLAG_IS_SPECIAL bit 0 */

    constexpr bool is_genuine_special() const noexcept {
        return (token_flags & S16_TOK_FLAG_IS_SPECIAL) != 0u;
    }
};

struct SpecialByteMark {
    size_t  byte_offset = 0u;
    size_t  byte_length = 0u;
    int32_t token_id    = 0;
};

class MarkedText {
public:
    void clear() noexcept {
        text_.clear();
        marks_.clear();
    }

    void append_ordinary(std::string_view utf8_bytes) {
        text_.append(utf8_bytes);
    }

    void append_special(int32_t token_id, std::string_view canonical_literal) {
        const size_t off = text_.size();
        text_.append(canonical_literal);
        marks_.push_back(SpecialByteMark{off, canonical_literal.size(), token_id});
    }

    const std::string& text() const noexcept { return text_; }
    const std::vector<SpecialByteMark>& marks() const noexcept { return marks_; }

    /* Returns true iff byte_offset begins a genuine S16_TOK_FLAG_IS_SPECIAL control token */
    bool has_special_at(size_t byte_offset, int32_t expected_token_id = -1) const noexcept;

private:
    std::string                  text_{};
    std::vector<SpecialByteMark> marks_{};
};

/* ============================================================================
 * TiktokenTokenizer: Parallel FlatMergeMap BPE + UTF-8 Streaming Decoder
 * ============================================================================ */

class TiktokenTokenizer {
public:
    TiktokenTokenizer() = default;

    /* Loads standard `<base64_piece> <rank>` tiktoken.model from disk or memory */
    bool load_tiktoken_file(
        const std::string& path,
        const SpecialTokenConfig& specials = SpecialTokenConfig::kimi_k31_pro(),
        std::string* out_err = nullptr);

    bool load_tiktoken_memory(
        std::string_view content,
        const SpecialTokenConfig& specials = SpecialTokenConfig::kimi_k31_pro(),
        std::string* out_err = nullptr);

    /* Builds deterministic full-featured BPE tokenizer in RAM (all 256 byte roots +
     * XTML/code/JSON/English merges + all special tokens up to specials.vocab_size) */
    static TiktokenTokenizer build_synthetic(
        const SpecialTokenConfig& specials = SpecialTokenConfig::kimi_k31_pro(),
        uint32_t active_merges = 2048u);

    const SpecialTokenConfig& specials() const noexcept { return specials_; }
    uint32_t vocab_size() const noexcept { return specials_.vocab_size; }
    uint32_t base_bpe_vocab() const noexcept { return specials_.base_bpe_vocab; }
    size_t loaded_bpe_pieces() const noexcept { return piece_map_.size(); }
    size_t loaded_bpe_merges() const noexcept { return merge_map_.size(); }

    /* Encodes untrusted ordinary text ONLY into base BPE tokens (< base_bpe_vocab).
     * Automatically uses multi-threaded chunk tokenization for large texts (>= 8 KiB). */
    std::vector<int32_t> encode_ordinary(std::string_view text, uint32_t max_threads = 4u) const;

    /* Encodes structured provenance-tagged segments (XTML wire encoder entrypoint) */
    std::vector<int32_t> encode_segments(
        const std::vector<EncodeSegment>& segments,
        std::vector<MarkedToken>* out_marked = nullptr,
        uint32_t max_threads = 4u) const;

    /* Raw byte lookup for grammar vocabulary bitmask engine */
    std::string_view token_bytes(int32_t token_id) const noexcept;
    bool is_valid_ordinary_token(int32_t token_id) const noexcept {
        return token_id >= 0 &&
               static_cast<uint32_t>(token_id) < token_defined_.size() &&
               token_defined_[static_cast<size_t>(token_id)] != 0u &&
               !specials_.is_control_or_special_id(token_id);
    }

    /* Decodes a sequence of token IDs back to bytes/UTF-8 (optionally skipping specials) */
    std::string decode(const std::vector<int32_t>& token_ids, bool skip_special = false) const;

    /* Decodes MarkedTokens into MarkedText preserving genuine special-token byte offsets */
    MarkedText decode_marked(const std::vector<MarkedToken>& tokens) const;

private:
    void register_special_literals();
    void rebuild_merge_map_from_pieces();
    void bpe_encode_chunk(std::string_view chunk, std::vector<int32_t>& out_ids) const;
    static void pretokenize_utf8(
        std::string_view text,
        std::vector<std::pair<size_t, size_t>>& out_spans);

    SpecialTokenConfig       specials_{};
    FlatPieceMap             piece_map_{};
    FlatMergeMap             merge_map_{};
    std::vector<std::string> id_to_bytes_{};
    std::vector<uint8_t>     token_defined_{};
};

/* Incremental UTF-8 boundary buffer: holds back 1..3 trailing incomplete UTF-8 bytes
 * across token boundaries so SSE deltas NEVER emit malformed split multi-byte characters. */
class Utf8StreamBuffer {
public:
    void clear() noexcept { pending_.clear(); }

    /* Appends raw token bytes and returns the maximal valid UTF-8 prefix ready to emit */
    std::string push_bytes(std::string_view raw_bytes);

    /* Flushes any leftover incomplete trailing bytes at EOS (replacing invalid tail with U+FFFD) */
    std::string flush_final();

    bool empty() const noexcept { return pending_.empty(); }

private:
    std::string pending_{};
};

} // namespace s16::front

#endif /* S16_FRONT_TIKTOKEN_HPP_ */
