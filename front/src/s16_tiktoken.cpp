#include "s16_tiktoken.hpp"
#include "s16_sha256.hpp"

#include <algorithm>
#include <array>
#include <cstdlib>
#include <cstring>
#include <fstream>
#include <limits>
#include <sstream>
#include <thread>

namespace s16::front {

/* ============================================================================
 * FlatMergeMap & FlatPieceMap
 * ============================================================================ */

void FlatMergeMap::init_capacity(size_t expected_entries) {
    size_t cap = 64u;
    unsigned log2_cap = 6u;
    while (cap < expected_entries * 2u + 16u) {
        cap <<= 1u;
        ++log2_cap;
    }
    table_.assign(cap, Entry{kEmptyKey, 0u, 0u});
    mask_  = cap - 1u;
    shift_ = 64u - log2_cap;
    count_ = 0u;
}

void FlatMergeMap::insert(uint32_t left_rank, uint32_t right_rank, uint32_t merged_rank) {
    if (table_.empty() || (count_ + 1u) * 10u >= table_.size() * 7u) {
        std::vector<Entry> old = std::move(table_);
        init_capacity(old.empty() ? 256u : old.size());
        for (const auto& e : old) {
            if (e.pair_key != kEmptyKey) {
                const uint32_t l = static_cast<uint32_t>(e.pair_key >> 32u);
                const uint32_t r = static_cast<uint32_t>(e.pair_key & 0xFFFFFFFFu);
                insert(l, r, e.merged_rank);
            }
        }
    }

    const uint64_t key = pack_pair(left_rank, right_rank);
    size_t idx = probe_start(key) & mask_;
    while (true) {
        Entry& slot = table_[idx];
        if (slot.pair_key == kEmptyKey) {
            slot.pair_key = key;
            slot.merged_rank = merged_rank;
            ++count_;
            return;
        }
        if (slot.pair_key == key) {
            if (merged_rank < slot.merged_rank) {
                slot.merged_rank = merged_rank;
            }
            return;
        }
        idx = (idx + 1u) & mask_;
    }
}

bool FlatMergeMap::find(
    uint32_t left_rank,
    uint32_t right_rank,
    uint32_t& out_merged_rank) const noexcept
{
    if (table_.empty()) return false;
    const uint64_t key = pack_pair(left_rank, right_rank);
    size_t idx = probe_start(key) & mask_;
    while (true) {
        const Entry& slot = table_[idx];
        if (slot.pair_key == kEmptyKey) return false;
        if (slot.pair_key == key) {
            out_merged_rank = slot.merged_rank;
            return true;
        }
        idx = (idx + 1u) & mask_;
    }
}

void FlatPieceMap::init_capacity(size_t expected_entries, size_t expected_arena_bytes) {
    size_t cap = 64u;
    while (cap < expected_entries * 2u + 16u) {
        cap <<= 1u;
    }
    slots_.assign(cap, Slot{0ULL, 0u, 0u, 0u, 0u});
    arena_.clear();
    arena_.reserve(expected_arena_bytes);
    mask_  = cap - 1u;
    count_ = 0u;
}

void FlatPieceMap::insert(std::string_view piece, uint32_t rank) {
    if (slots_.empty() || (count_ + 1u) * 10u >= slots_.size() * 7u) {
        std::vector<Slot> old_slots = std::move(slots_);
        std::vector<uint8_t> old_arena = std::move(arena_);
        init_capacity(old_slots.empty() ? 512u : old_slots.size(),
                      old_arena.size() * 2u + piece.size() + 1024u);
        for (const auto& s : old_slots) {
            if (s.hash != 0ULL) {
                std::string_view sv(
                    reinterpret_cast<const char*>(old_arena.data() + s.arena_off),
                    s.byte_len);
                insert(sv, s.rank);
            }
        }
    }

    const uint64_t h = hash_bytes(piece);
    size_t idx = static_cast<size_t>(h) & mask_;
    while (true) {
        Slot& s = slots_[idx];
        if (s.hash == 0ULL) {
            const uint32_t off = static_cast<uint32_t>(arena_.size());
            arena_.insert(
                arena_.end(),
                reinterpret_cast<const uint8_t*>(piece.data()),
                reinterpret_cast<const uint8_t*>(piece.data()) + piece.size());
            s.hash      = h;
            s.arena_off = off;
            s.byte_len  = static_cast<uint32_t>(piece.size());
            s.rank      = rank;
            ++count_;
            return;
        }
        if (s.hash == h && s.byte_len == piece.size() &&
            (piece.empty() ||
             std::memcmp(arena_.data() + s.arena_off, piece.data(), piece.size()) == 0)) {
            s.rank = rank;
            return;
        }
        idx = (idx + 1u) & mask_;
    }
}

bool FlatPieceMap::find(std::string_view piece, uint32_t& out_rank) const noexcept {
    if (slots_.empty()) return false;
    const uint64_t h = hash_bytes(piece);
    size_t idx = static_cast<size_t>(h) & mask_;
    while (true) {
        const Slot& s = slots_[idx];
        if (s.hash == 0ULL) return false;
        if (s.hash == h && s.byte_len == piece.size() &&
            (piece.empty() ||
             std::memcmp(arena_.data() + s.arena_off, piece.data(), piece.size()) == 0)) {
            out_rank = s.rank;
            return true;
        }
        idx = (idx + 1u) & mask_;
    }
}

/* ============================================================================
 * MarkedText & Per-Thread ChunkCache
 * ============================================================================ */

bool MarkedText::has_special_at(size_t byte_offset, int32_t expected_token_id) const noexcept {
    auto it = std::lower_bound(
        marks_.begin(), marks_.end(), byte_offset,
        [](const SpecialByteMark& m, size_t off) { return m.byte_offset < off; });
    if (it == marks_.end() || it->byte_offset != byte_offset) {
        return false;
    }
    return (expected_token_id < 0) || (it->token_id == expected_token_id);
}

namespace {

/* Per-thread 2048-slot direct-mapped ChunkCache avoiding repeated BPE merges on common words */
struct ThreadChunkCache {
    static constexpr size_t kSlots      = 2048u;
    static constexpr size_t kMaxKeyLen  = 48u;
    static constexpr size_t kMaxIds     = 12u;

    struct Entry {
        const TiktokenTokenizer* owner = nullptr;
        uint8_t  key_len = 0u;
        uint8_t  num_ids = 0u;
        char     key[kMaxKeyLen]{};
        int32_t  ids[kMaxIds]{};
    };

    std::array<Entry, kSlots> slots{};

    static size_t slot_for(const TiktokenTokenizer* owner, std::string_view chunk) noexcept {
        uint64_t h = reinterpret_cast<uintptr_t>(owner) * 0x9E3779B97F4A7C15ULL;
        for (char c : chunk) {
            h ^= static_cast<uint8_t>(c);
            h *= 1099511628211ULL;
        }
        return static_cast<size_t>(h >> 53u) & (kSlots - 1u);
    }

    bool lookup(
        const TiktokenTokenizer* owner,
        std::string_view chunk,
        std::vector<int32_t>& out_append) const
    {
        if (chunk.empty() || chunk.size() > kMaxKeyLen) return false;
        const Entry& e = slots[slot_for(owner, chunk)];
        if (e.owner != owner || e.key_len != chunk.size()) return false;
        if (std::memcmp(e.key, chunk.data(), chunk.size()) != 0) return false;
        for (uint8_t i = 0u; i < e.num_ids; ++i) {
            out_append.push_back(e.ids[i]);
        }
        return true;
    }

    void store(
        const TiktokenTokenizer* owner,
        std::string_view chunk,
        const int32_t* ids,
        size_t num_ids) noexcept
    {
        if (chunk.empty() || chunk.size() > kMaxKeyLen || num_ids == 0u || num_ids > kMaxIds) {
            return;
        }
        Entry& e = slots[slot_for(owner, chunk)];
        e.owner   = owner;
        e.key_len = static_cast<uint8_t>(chunk.size());
        e.num_ids = static_cast<uint8_t>(num_ids);
        std::memcpy(e.key, chunk.data(), chunk.size());
        for (size_t i = 0u; i < num_ids; ++i) {
            e.ids[i] = ids[i];
        }
    }
};

thread_local ThreadChunkCache g_tl_chunk_cache;

enum class CharCat : uint8_t {
    kWhitespace = 0,
    kNewline    = 1,
    kLetter     = 2,
    kDigit      = 3,
    kPunct      = 4
};

inline CharCat classify_utf8_at(std::string_view sv, size_t pos, size_t& out_char_bytes) noexcept {
    const uint8_t b0 = static_cast<uint8_t>(sv[pos]);
    if (b0 < 0x80u) {
        out_char_bytes = 1u;
        if (b0 == '\r' || b0 == '\n') return CharCat::kNewline;
        if (b0 == ' ' || b0 == '\t' || b0 == '\v' || b0 == '\f') return CharCat::kWhitespace;
        if ((b0 >= 'A' && b0 <= 'Z') || (b0 >= 'a' && b0 <= 'z')) return CharCat::kLetter;
        if (b0 >= '0' && b0 <= '9') return CharCat::kDigit;
        return CharCat::kPunct;
    }
    if ((b0 & 0xE0u) == 0xC0u && pos + 2u <= sv.size()) {
        out_char_bytes = 2u;
    } else if ((b0 & 0xF0u) == 0xE0u && pos + 3u <= sv.size()) {
        out_char_bytes = 3u;
    } else if ((b0 & 0xF8u) == 0xF0u && pos + 4u <= sv.size()) {
        out_char_bytes = 4u;
    } else {
        out_char_bytes = 1u;
    }
    /* Non-ASCII Unicode letters/CJK/ideographs group as kLetter for clean BPE boundaries */
    return CharCat::kLetter;
}

} // namespace

/* ============================================================================
 * TiktokenTokenizer Implementation
 * ============================================================================ */

void TiktokenTokenizer::register_special_literals() {
    auto reg = [&](int32_t id, const char* lit) {
        if (id >= 0 && static_cast<uint32_t>(id) < id_to_bytes_.size()) {
            id_to_bytes_[static_cast<size_t>(id)] = lit;
            token_defined_[static_cast<size_t>(id)] = 1u;
        }
    };
    reg(specials_.bos,           "[BOS]");
    reg(specials_.legacy_eos,    "[EOS]");
    reg(specials_.eos,           "<|end_of_msg|>");
    reg(specials_.xtml_open,     "<|open|>");
    reg(specials_.xtml_close,    "<|close|>");
    reg(specials_.xtml_sep,      "<|sep|>");
    reg(specials_.media_begin,   "<|media_begin|>");
    reg(specials_.media_content, "<|media_content|>");
    reg(specials_.media_end,     "<|media_end|>");
    reg(specials_.media_pad,     "<|media_pad|>");
    reg(specials_.osagent_mode,  "<osagent_mode>");
    reg(specials_.unk,           "[UNK]");
    reg(specials_.pad,           "");
}

void TiktokenTokenizer::rebuild_merge_map_from_pieces() {
    /* For every multi-byte base BPE token `T` in ascending rank order, run BPE using
     * strictly lower-ranked merges (< rank(T)) to discover the exact pair `(L, R) -> T`
     * and populate FlatMergeMap for O(1) integer-pair merging. */
    size_t multi_count = 0u;
    for (uint32_t r = 0u; r < specials_.base_bpe_vocab && r < id_to_bytes_.size(); ++r) {
        if (token_defined_[r] != 0u && id_to_bytes_[r].size() >= 2u) {
            ++multi_count;
        }
    }
    merge_map_.init_capacity(multi_count + 64u);

    std::vector<size_t> parts;
    std::vector<uint32_t> part_ids;
    for (uint32_t r = 0u; r < specials_.base_bpe_vocab && r < id_to_bytes_.size(); ++r) {
        if (token_defined_[r] == 0u) continue;
        const std::string& bytes = id_to_bytes_[r];
        if (bytes.size() < 2u) continue;

        /* Quick 2-byte fast path */
        if (bytes.size() == 2u) {
            uint32_t l_id = 0u;
            uint32_t r_id = 0u;
            if (piece_map_.find(std::string_view(bytes.data(), 1u), l_id) &&
                piece_map_.find(std::string_view(bytes.data() + 1u, 1u), r_id) &&
                l_id < r && r_id < r) {
                merge_map_.insert(l_id, r_id, r);
            }
            continue;
        }

        /* General multi-byte decomposition using strictly `< r` ranks */
        parts.resize(bytes.size() + 1u);
        part_ids.resize(bytes.size());
        bool all_bytes_ok = true;
        for (size_t i = 0u; i < bytes.size(); ++i) {
            parts[i] = i;
            uint32_t bid = 0u;
            if (!piece_map_.find(std::string_view(bytes.data() + i, 1u), bid) || bid >= r) {
                all_bytes_ok = false;
                break;
            }
            part_ids[i] = bid;
        }
        parts[bytes.size()] = bytes.size();
        if (!all_bytes_ok) continue;

        while (part_ids.size() > 2u) {
            uint32_t best_rank = r;
            size_t best_i = std::numeric_limits<size_t>::max();
            for (size_t i = 0u; i + 1u < part_ids.size(); ++i) {
                uint32_t cand = 0u;
                if (merge_map_.find(part_ids[i], part_ids[i + 1u], cand) && cand < best_rank) {
                    best_rank = cand;
                    best_i = i;
                } else {
                    const std::string_view span(
                        bytes.data() + parts[i], parts[i + 2u] - parts[i]);
                    if (piece_map_.find(span, cand) && cand < best_rank) {
                        best_rank = cand;
                        best_i = i;
                    }
                }
            }
            if (best_i == std::numeric_limits<size_t>::max()) break;
            part_ids[best_i] = best_rank;
            part_ids.erase(part_ids.begin() + static_cast<std::ptrdiff_t>(best_i + 1u));
            parts.erase(parts.begin() + static_cast<std::ptrdiff_t>(best_i + 1u));
        }

        if (part_ids.size() == 2u) {
            merge_map_.insert(part_ids[0], part_ids[1], r);
        }
    }
}

bool TiktokenTokenizer::load_tiktoken_file(
    const std::string& path,
    const SpecialTokenConfig& specials,
    std::string* out_err)
{
    std::ifstream ifs(path, std::ios::binary);
    if (!ifs) {
        if (out_err) *out_err = "Failed to open tiktoken.model file: " + path;
        return false;
    }
    std::ostringstream oss;
    oss << ifs.rdbuf();
    return load_tiktoken_memory(oss.str(), specials, out_err);
}

bool TiktokenTokenizer::load_tiktoken_memory(
    std::string_view content,
    const SpecialTokenConfig& specials,
    std::string* out_err)
{
    specials_ = specials;
    id_to_bytes_.assign(specials_.vocab_size, std::string{});
    token_defined_.assign(specials_.vocab_size, 0u);

    /* Count lines for single-allocation FlatPieceMap sizing */
    size_t est_lines = 256u;
    for (char c : content) {
        if (c == '\n') ++est_lines;
    }
    piece_map_.init_capacity(est_lines + 32u, est_lines * 8u + 1024u);

    size_t pos = 0u;
    size_t loaded = 0u;
    std::vector<uint8_t> decoded;

    while (pos < content.size()) {
        size_t line_end = content.find('\n', pos);
        if (line_end == std::string_view::npos) line_end = content.size();
        std::string_view line = content.substr(pos, line_end - pos);
        pos = (line_end < content.size()) ? (line_end + 1u) : content.size();

        if (!line.empty() && line.back() == '\r') {
            line.remove_suffix(1u);
        }
        if (line.empty()) continue;

        const size_t sp = line.find(' ');
        if (sp == std::string_view::npos || sp == 0u || sp + 1u >= line.size()) {
            if (out_err) *out_err = "Malformed tiktoken.model line (expected '<base64> <rank>')";
            return false;
        }
        const std::string_view b64_part  = line.substr(0u, sp);
        const std::string_view rank_part = line.substr(sp + 1u);

        if (!base64_decode(b64_part, decoded)) {
            if (out_err) *out_err = "Invalid base64 token bytes in tiktoken.model";
            return false;
        }

        char* endp = nullptr;
        const std::string rank_str(rank_part);
        const unsigned long rank_ul = std::strtoul(rank_str.c_str(), &endp, 10);
        if (endp != rank_str.c_str() + rank_str.size()) {
            if (out_err) *out_err = "Invalid integer rank in tiktoken.model";
            return false;
        }
        const uint32_t rank = static_cast<uint32_t>(rank_ul);
        if (rank >= specials_.base_bpe_vocab) {
            /* Ignore or skip lines encroaching on special token IDs */
            continue;
        }

        std::string piece(reinterpret_cast<const char*>(decoded.data()), decoded.size());
        piece_map_.insert(piece, rank);
        id_to_bytes_[rank] = std::move(piece);
        token_defined_[rank] = 1u;
        ++loaded;
    }

    if (loaded == 0u) {
        if (out_err) *out_err = "tiktoken.model contained zero base BPE entries";
        return false;
    }

    register_special_literals();
    rebuild_merge_map_from_pieces();
    return true;
}

TiktokenTokenizer TiktokenTokenizer::build_synthetic(
    const SpecialTokenConfig& specials,
    uint32_t active_merges)
{
    TiktokenTokenizer tok;
    tok.specials_ = specials;
    tok.id_to_bytes_.assign(specials.vocab_size, std::string{});
    tok.token_defined_.assign(specials.vocab_size, 0u);

    const uint32_t max_bpe = specials.base_bpe_vocab;
    const uint32_t target_vocab =
        std::min<uint32_t>(max_bpe, 256u + active_merges);

    tok.piece_map_.init_capacity(target_vocab + 64u, target_vocab * 8u + 1024u);
    tok.merge_map_.init_capacity(active_merges + 64u);

    /* 1. Register all 256 single-byte roots at ranks 0..255 */
    for (uint32_t b = 0u; b < 256u && b < max_bpe; ++b) {
        char ch = static_cast<char>(b);
        std::string s(1u, ch);
        tok.piece_map_.insert(s, b);
        tok.id_to_bytes_[b] = std::move(s);
        tok.token_defined_[b] = 1u;
    }

    uint32_t next_rank = 256u;

    /* Helper: deterministically builds multi-byte word step-by-step via binary merges
     * so every intermediate prefix exists in BOTH piece_map_ and merge_map_!
     * Importantly, "think" and "response" become single tokens so the Kimi K3.1 Pro
     * generation prompt stub `<|open|>think<|sep|>` is ALWAYS exact 3 tokens. */
    auto add_word_chain = [&](std::string_view word) {
        if (word.size() < 2u || next_rank >= target_vocab) return;
        uint32_t cur_id = static_cast<uint8_t>(word[0]);
        std::string cur_bytes(1u, word[0]);
        for (size_t i = 1u; i < word.size() && next_rank < target_vocab; ++i) {
            const uint32_t rhs_id = static_cast<uint8_t>(word[i]);
            cur_bytes.push_back(word[i]);
            uint32_t existing = 0u;
            if (tok.piece_map_.find(cur_bytes, existing)) {
                cur_id = existing;
            } else {
                const uint32_t assigned = next_rank++;
                tok.piece_map_.insert(cur_bytes, assigned);
                tok.merge_map_.insert(cur_id, rhs_id, assigned);
                tok.id_to_bytes_[assigned] = cur_bytes;
                tok.token_defined_[assigned] = 1u;
                cur_id = assigned;
            }
        }
    };

    static constexpr std::string_view kPriorityWords[] = {
        /* XTML structural tag names (guarantees 3-token generation stub!) */
        "think", "response", "message", "system", "user", "assistant",
        "tools", "tool", "call", "argument", "json",
        " role", " type", " key", " index", " name",
        "=\"", "\"\n", "```", "json\n",
        /* XTML argument types & JSON literals */
        "string", "number", "boolean", "object", "array", "null",
        "true", "false", "low", "medium", "high", "max",
        "tool-declare", "thinking-effort", "tool-choice", "response-format",
        /* Common English / code / JSON subwords */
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

    /* Fill remaining requested synthetic BPE slots with deterministic printable pairs */
    for (uint32_t a = 32u; a < 127u && next_rank < target_vocab; ++a) {
        for (uint32_t b = 32u; b < 127u && next_rank < target_vocab; ++b) {
            char pair_ch[2] = {static_cast<char>(a), static_cast<char>(b)};
            std::string_view sv(pair_ch, 2u);
            uint32_t existing = 0u;
            if (!tok.piece_map_.find(sv, existing)) {
                const uint32_t assigned = next_rank++;
                tok.piece_map_.insert(sv, assigned);
                tok.merge_map_.insert(a, b, assigned);
                tok.id_to_bytes_[assigned].assign(pair_ch, 2u);
                tok.token_defined_[assigned] = 1u;
            }
        }
    }

    tok.register_special_literals();
    return tok;
}

void TiktokenTokenizer::pretokenize_utf8(
    std::string_view text,
    std::vector<std::pair<size_t, size_t>>& out_spans)
{
    out_spans.clear();
    if (text.empty()) return;
    out_spans.reserve(text.size() / 4u + 4u);

    size_t i = 0u;
    const size_t n = text.size();

    while (i < n) {
        size_t cb = 1u;
        const CharCat cat = classify_utf8_at(text, i, cb);

        /* English contractions: 's, 't, 'm, 'd, 'll, 've, 're */
        if (text[i] == '\'' && i + 1u < n) {
            const char c1 = static_cast<char>(text[i + 1u] | 0x20);
            if (c1 == 's' || c1 == 't' || c1 == 'm' || c1 == 'd') {
                out_spans.emplace_back(i, 2u);
                i += 2u;
                continue;
            }
            if (i + 2u < n) {
                const char c2 = static_cast<char>(text[i + 2u] | 0x20);
                if ((c1 == 'l' && c2 == 'l') || (c1 == 'v' && c2 == 'e') ||
                    (c1 == 'r' && c2 == 'e')) {
                    out_spans.emplace_back(i, 3u);
                    i += 3u;
                    continue;
                }
            }
        }

        /* Optional single leading space attached to a word or punctuation run */
        if (cat == CharCat::kWhitespace && text[i] == ' ' && i + 1u < n) {
            size_t cb2 = 1u;
            const CharCat cat2 = classify_utf8_at(text, i + 1u, cb2);
            if (cat2 == CharCat::kLetter) {
                const size_t start = i;
                i += 1u + cb2;
                while (i < n) {
                    size_t cbn = 1u;
                    if (classify_utf8_at(text, i, cbn) != CharCat::kLetter) break;
                    i += cbn;
                }
                out_spans.emplace_back(start, i - start);
                continue;
            }
        }

        if (cat == CharCat::kLetter) {
            const size_t start = i;
            i += cb;
            while (i < n) {
                size_t cbn = 1u;
                if (classify_utf8_at(text, i, cbn) != CharCat::kLetter) break;
                i += cbn;
            }
            out_spans.emplace_back(start, i - start);
            continue;
        }

        if (cat == CharCat::kDigit) {
            /* Group up to 3 digits per tiktoken cl100k/o200k convention */
            const size_t start = i;
            size_t digits = 0u;
            while (i < n && digits < 3u) {
                size_t cbn = 1u;
                if (classify_utf8_at(text, i, cbn) != CharCat::kDigit) break;
                i += cbn;
                ++digits;
            }
            out_spans.emplace_back(start, i - start);
            continue;
        }

        if (cat == CharCat::kNewline) {
            const size_t start = i;
            while (i < n && (text[i] == '\r' || text[i] == '\n')) {
                ++i;
            }
            out_spans.emplace_back(start, i - start);
            continue;
        }

        if (cat == CharCat::kWhitespace) {
            const size_t start = i;
            i += cb;
            while (i < n) {
                size_t cbn = 1u;
                if (classify_utf8_at(text, i, cbn) != CharCat::kWhitespace) break;
                /* Leave final single space before a letter word if run >= 2 */
                if (text[i] == ' ' && i + 1u < n) {
                    size_t cb_after = 1u;
                    if (classify_utf8_at(text, i + 1u, cb_after) == CharCat::kLetter) {
                        break;
                    }
                }
                i += cbn;
            }
            out_spans.emplace_back(start, i - start);
            continue;
        }

        /* Punctuation run (+ optional trailing newlines) */
        const size_t start = i;
        i += cb;
        while (i < n) {
            size_t cbn = 1u;
            if (classify_utf8_at(text, i, cbn) != CharCat::kPunct) break;
            i += cbn;
            if (i - start >= 16u) break;
        }
        out_spans.emplace_back(start, i - start);
    }
}

void TiktokenTokenizer::bpe_encode_chunk(
    std::string_view chunk,
    std::vector<int32_t>& out_ids) const
{
    if (chunk.empty()) return;

    /* 1. O(1) whole-piece fast path */
    uint32_t whole_rank = 0u;
    if (piece_map_.find(chunk, whole_rank)) {
        out_ids.push_back(static_cast<int32_t>(whole_rank));
        return;
    }

    /* 2. Per-thread 2048-slot ChunkCache fast path */
    if (g_tl_chunk_cache.lookup(this, chunk, out_ids)) {
        return;
    }

    const size_t out_before = out_ids.size();

    /* 3. Exact greedy lowest-rank tiktoken BPE merge via FlatMergeMap + FlatPieceMap */
    struct Node {
        uint32_t start;
        uint32_t len;
        uint32_t rank_id;
        uint32_t merge_rank_with_next;
        int32_t  prev;
        int32_t  next;
        bool     alive;
    };

    constexpr uint32_t kNoMerge = std::numeric_limits<uint32_t>::max();
    const size_t n = chunk.size();
    std::vector<Node> nodes(n);

    for (size_t i = 0u; i < n; ++i) {
        uint32_t b_rank = static_cast<uint8_t>(chunk[i]);
        piece_map_.find(chunk.substr(i, 1u), b_rank);
        nodes[i].start = static_cast<uint32_t>(i);
        nodes[i].len   = 1u;
        nodes[i].rank_id = b_rank;
        nodes[i].merge_rank_with_next = kNoMerge;
        nodes[i].prev  = (i == 0u) ? -1 : static_cast<int32_t>(i - 1u);
        nodes[i].next  = (i + 1u < n) ? static_cast<int32_t>(i + 1u) : -1;
        nodes[i].alive = true;
    }

    auto eval_pair_rank = [&](int32_t left_idx) -> uint32_t {
        if (left_idx < 0) return kNoMerge;
        const Node& L = nodes[static_cast<size_t>(left_idx)];
        if (!L.alive || L.next < 0) return kNoMerge;
        const Node& R = nodes[static_cast<size_t>(L.next)];
        uint32_t merged = 0u;
        if (merge_map_.find(L.rank_id, R.rank_id, merged)) {
            return merged;
        }
        const std::string_view combined = chunk.substr(L.start, L.len + R.len);
        if (piece_map_.find(combined, merged)) {
            return merged;
        }
        return kNoMerge;
    };

    for (size_t i = 0u; i + 1u < n; ++i) {
        nodes[i].merge_rank_with_next = eval_pair_rank(static_cast<int32_t>(i));
    }

    while (true) {
        uint32_t best_rank = kNoMerge;
        int32_t  best_idx  = -1;
        for (int32_t cur = 0; cur >= 0; cur = nodes[static_cast<size_t>(cur)].next) {
            const uint32_t mr = nodes[static_cast<size_t>(cur)].merge_rank_with_next;
            if (mr < best_rank) {
                best_rank = mr;
                best_idx  = cur;
            }
        }
        if (best_idx < 0 || best_rank == kNoMerge) {
            break;
        }

        Node& L = nodes[static_cast<size_t>(best_idx)];
        const int32_t r_idx = L.next;
        Node& R = nodes[static_cast<size_t>(r_idx)];

        L.len += R.len;
        L.rank_id = best_rank;
        L.next = R.next;
        if (R.next >= 0) {
            nodes[static_cast<size_t>(R.next)].prev = best_idx;
        }
        R.alive = false;

        L.merge_rank_with_next = eval_pair_rank(best_idx);
        if (L.prev >= 0) {
            nodes[static_cast<size_t>(L.prev)].merge_rank_with_next = eval_pair_rank(L.prev);
        }
    }

    for (int32_t cur = 0; cur >= 0; cur = nodes[static_cast<size_t>(cur)].next) {
        const uint32_t tok = nodes[static_cast<size_t>(cur)].rank_id;
        /* Hard anti-injection post-condition: ordinary BPE NEVER emits >= base_bpe_vocab */
        if (tok < specials_.base_bpe_vocab) {
            out_ids.push_back(static_cast<int32_t>(tok));
        }
    }

    const size_t emitted = out_ids.size() - out_before;
    g_tl_chunk_cache.store(this, chunk, out_ids.data() + out_before, emitted);
}

std::vector<int32_t> TiktokenTokenizer::encode_ordinary(
    std::string_view text,
    uint32_t max_threads) const
{
    std::vector<int32_t> result;
    if (text.empty()) return result;

    std::vector<std::pair<size_t, size_t>> spans;
    pretokenize_utf8(text, spans);
    if (spans.empty()) return result;

    /* Parallel multi-threaded tokenization for large texts (>= 8 KiB, >= 128 chunks) */
    if (max_threads > 1u && text.size() >= 8192u && spans.size() >= 128u) {
        const uint32_t hw = std::max(1u, std::thread::hardware_concurrency());
        const uint32_t num_workers = std::min<uint32_t>({
            max_threads, hw, 6u, static_cast<uint32_t>(spans.size() / 64u)
        });
        if (num_workers > 1u) {
            std::vector<std::vector<int32_t>> partial(num_workers);
            std::vector<std::thread> workers;
            workers.reserve(num_workers - 1u);

            const size_t per_worker = (spans.size() + num_workers - 1u) / num_workers;
            auto run_slice = [&](uint32_t w) {
                const size_t lo = static_cast<size_t>(w) * per_worker;
                const size_t hi = std::min(spans.size(), lo + per_worker);
                if (lo >= hi) return;
                auto& dst = partial[w];
                dst.reserve((hi - lo) * 2u);
                for (size_t s = lo; s < hi; ++s) {
                    bpe_encode_chunk(text.substr(spans[s].first, spans[s].second), dst);
                }
            };

            for (uint32_t w = 1u; w < num_workers; ++w) {
                workers.emplace_back(run_slice, w);
            }
            run_slice(0u);
            for (auto& th : workers) {
                th.join();
            }

            size_t total = 0u;
            for (const auto& p : partial) total += p.size();
            result.reserve(total);
            for (const auto& p : partial) {
                result.insert(result.end(), p.begin(), p.end());
            }
            return result;
        }
    }

    result.reserve(spans.size() * 2u);
    for (const auto& sp : spans) {
        bpe_encode_chunk(text.substr(sp.first, sp.second), result);
    }
    return result;
}

std::vector<int32_t> TiktokenTokenizer::encode_segments(
    const std::vector<EncodeSegment>& segments,
    std::vector<MarkedToken>* out_marked,
    uint32_t max_threads) const
{
    std::vector<int32_t> ids;
    ids.reserve(segments.size() * 4u);
    if (out_marked) {
        out_marked->clear();
        out_marked->reserve(segments.size() * 4u);
    }

    for (const auto& seg : segments) {
        if (seg.is_special) {
            ids.push_back(seg.special_token_id);
            if (out_marked) {
                out_marked->push_back(MarkedToken{seg.special_token_id, S16_TOK_FLAG_IS_SPECIAL});
            }
        } else if (!seg.text.empty()) {
            const std::vector<int32_t> sub = encode_ordinary(seg.text, max_threads);
            ids.insert(ids.end(), sub.begin(), sub.end());
            if (out_marked) {
                for (int32_t tid : sub) {
                    out_marked->push_back(MarkedToken{tid, 0u});
                }
            }
        }
    }
    return ids;
}

std::string_view TiktokenTokenizer::token_bytes(int32_t token_id) const noexcept {
    if (token_id < 0 || static_cast<uint32_t>(token_id) >= id_to_bytes_.size()) {
        return {};
    }
    if (token_defined_[static_cast<size_t>(token_id)] == 0u) {
        return {};
    }
    return id_to_bytes_[static_cast<size_t>(token_id)];
}

std::string TiktokenTokenizer::decode(
    const std::vector<int32_t>& token_ids,
    bool skip_special) const
{
    std::string out;
    out.reserve(token_ids.size() * 4u);
    for (int32_t tid : token_ids) {
        if (skip_special && specials_.is_control_or_special_id(tid)) {
            continue;
        }
        out.append(token_bytes(tid));
    }
    return out;
}

MarkedText TiktokenTokenizer::decode_marked(const std::vector<MarkedToken>& tokens) const {
    MarkedText mt;
    for (const auto& t : tokens) {
        const std::string_view bytes = token_bytes(t.token_id);
        if (t.is_genuine_special() && specials_.is_control_or_special_id(t.token_id)) {
            mt.append_special(t.token_id, bytes);
        } else {
            mt.append_ordinary(bytes);
        }
    }
    return mt;
}

/* ============================================================================
 * Utf8StreamBuffer Implementation
 * ============================================================================ */

std::string Utf8StreamBuffer::push_bytes(std::string_view raw_bytes) {
    pending_.append(raw_bytes);
    if (pending_.empty()) return {};

    size_t valid_end = 0u;
    size_t i = 0u;
    const size_t n = pending_.size();

    while (i < n) {
        const uint8_t b0 = static_cast<uint8_t>(pending_[i]);
        if (b0 < 0x80u) {
            ++i;
            valid_end = i;
            continue;
        }

        size_t need = 0u;
        if ((b0 & 0xE0u) == 0xC0u && b0 >= 0xC2u) {
            need = 2u;
        } else if ((b0 & 0xF0u) == 0xE0u) {
            need = 3u;
        } else if ((b0 & 0xF8u) == 0xF0u && b0 <= 0xF4u) {
            need = 4u;
        } else {
            /* Invalid leading byte: emit U+FFFD for this byte and advance */
            std::string out = pending_.substr(0u, valid_end);
            out.append("\xEF\xBF\xBD");
            pending_.erase(0u, i + 1u);
            if (!pending_.empty()) {
                std::string rest;
                rest.swap(pending_);
                out.append(push_bytes(rest));
            }
            return out;
        }

        if (i + need > n) {
            /* Verify partial continuation bytes seen so far are valid 10xxxxxx */
            bool prefix_ok = true;
            for (size_t k = i + 1u; k < n; ++k) {
                if ((static_cast<uint8_t>(pending_[k]) & 0xC0u) != 0x80u) {
                    prefix_ok = false;
                    break;
                }
            }
            if (prefix_ok) {
                /* Hold incomplete multi-byte sequence for next token! */
                break;
            }
            /* Corrupt continuation already visible -> replace lead byte with U+FFFD */
            std::string out = pending_.substr(0u, valid_end);
            out.append("\xEF\xBF\xBD");
            pending_.erase(0u, i + 1u);
            if (!pending_.empty()) {
                std::string rest;
                rest.swap(pending_);
                out.append(push_bytes(rest));
            }
            return out;
        }

        bool seq_ok = true;
        for (size_t k = 1u; k < need; ++k) {
            if ((static_cast<uint8_t>(pending_[i + k]) & 0xC0u) != 0x80u) {
                seq_ok = false;
                break;
            }
        }
        if (seq_ok && need == 3u) {
            const uint32_t cp =
                ((static_cast<uint32_t>(b0 & 0x0Fu) << 12u) |
                 (static_cast<uint32_t>(static_cast<uint8_t>(pending_[i + 1u]) & 0x3Fu) << 6u) |
                  static_cast<uint32_t>(static_cast<uint8_t>(pending_[i + 2u]) & 0x3Fu));
            if (cp < 0x800u || (cp >= 0xD800u && cp <= 0xDFFFu)) seq_ok = false;
        } else if (seq_ok && need == 4u) {
            const uint32_t cp =
                ((static_cast<uint32_t>(b0 & 0x07u) << 18u) |
                 (static_cast<uint32_t>(static_cast<uint8_t>(pending_[i + 1u]) & 0x3Fu) << 12u) |
                 (static_cast<uint32_t>(static_cast<uint8_t>(pending_[i + 2u]) & 0x3Fu) << 6u) |
                  static_cast<uint32_t>(static_cast<uint8_t>(pending_[i + 3u]) & 0x3Fu));
            if (cp < 0x10000u || cp > 0x10FFFFu) seq_ok = false;
        }

        if (!seq_ok) {
            std::string out = pending_.substr(0u, valid_end);
            out.append("\xEF\xBF\xBD");
            pending_.erase(0u, i + 1u);
            if (!pending_.empty()) {
                std::string rest;
                rest.swap(pending_);
                out.append(push_bytes(rest));
            }
            return out;
        }

        i += need;
        valid_end = i;
    }

    if (valid_end == 0u) return {};
    std::string ready = pending_.substr(0u, valid_end);
    pending_.erase(0u, valid_end);
    return ready;
}

std::string Utf8StreamBuffer::flush_final() {
    if (pending_.empty()) return {};
    pending_.clear();
    return "\xEF\xBF\xBD";
}

} // namespace s16::front
