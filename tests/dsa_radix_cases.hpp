#pragma once

#include <algorithm>
#include <bit>
#include <cstdint>
#include <vector>

#include "s16_kernels.cuh"

namespace s16::test {

// Independent oracle for both host emulation and silicon. The high word
// compares every score bit. The low word makes earlier logical positions win
// ties. Physical page order may be unrelated to chronological order.
struct DsaRadixCases {
    enum Pattern {
        Equal, Zeros, Adjacent, Raw, NaNTies, LowestKey, ExactFirst, CompactFirst,
        ExactSecond, CompactSecond, OverCompact
    };
    static constexpr uint32_t k = S16_K31_DSA_INDEX_TOPK;
    static constexpr uint32_t offset = 2u;
    static constexpr int32_t untouched = -123;
    uint32_t stride, page_count;
    bool paged;
    std::vector<float> scores;
    std::vector<int32_t> query_pos, expected;
    std::vector<WireRowMeta> rows;
    std::vector<uint32_t> lengths, pages, mask, covered;

    explicit DsaRadixCases(uint32_t width, bool sparse)
        : stride(width), page_count((width + kKvPageTokens - 1u) / kKvPageTokens),
          paged(sparse), rows(offset), lengths(offset), pages(2u * page_count) {
        for (uint32_t p = 0u; p < page_count; ++p) {
            pages[p] = (page_count - 1u - p) * 4u + 1u;
            pages[page_count + p] = pages[p] + 2u;
        }
        if (width == 4096u) {
            for (uint32_t n : {0u, 1u, 2047u, 2048u, 2049u, 4095u, 4096u}) add(n, Equal);
            add(2049u, Zeros);
            add(2049u, Adjacent);
            add(4096u, Raw);
        } else if (width == 65537u) {
            // Mix a 17-lane tail, a short bypass row and multi-stripe rows.
            // Signed zeros compact to 2057 positive zeros (a nine-lane tail).
            add(4113u, Zeros);
            add(2047u, Equal);
            add(2049u, Adjacent);
            for (uint32_t n : {16383u, 16384u, 16385u, 32768u, 32769u, 65535u, 65536u, 65537u})
                add(n, Raw);
            for (Pattern p : {Equal, Zeros, Adjacent, NaNTies, LowestKey, ExactFirst, CompactFirst,
                              ExactSecond, CompactSecond, OverCompact}) add(width, p);
        } else {
            // A full eight-query tile at 1M exercises 512 stripe CTAs.
            for (Pattern p : {Equal, Zeros, Adjacent, ExactFirst, CompactFirst,
                              CompactSecond, OverCompact, Raw}) add(width, p);
        }
    }

    uint32_t size() const { return static_cast<uint32_t>(query_pos.size()); }

    void add(uint32_t len, Pattern pattern) {
        const uint32_t q = size(), slot = q & 1u;
        query_pos.push_back(static_cast<int32_t>(len) - 1);
        lengths.push_back(len);
        rows.push_back({static_cast<int32_t>(slot), query_pos.back(), 0, -1});
        scores.resize(size_t(q + 1u) * stride, std::bit_cast<float>(0x7fffffffu));
        expected.resize(size_t(q + 1u) * k, untouched);
        mask.push_back(0u);
        covered.push_back(0u);
        int32_t* out = expected.data() + size_t(q) * k;
        if (len <= k) {
            if (len || !paged)
                for (uint32_t i = 0u; i < k; ++i) out[i] = i < len ? static_cast<int32_t>(i) : -1;
            return;
        }
        const bool exact = pattern == ExactFirst || pattern == ExactSecond;
        const uint32_t target = exact ? k : (pattern == OverCompact ? 4097u : 4096u);
        const bool second = pattern == ExactSecond || pattern == CompactSecond;
        if (exact || pattern == CompactFirst || pattern == CompactSecond) {
            mask.back() = UINT32_MAX << (second ? 10u : 21u);
            covered.back() = target;
        } else if (pattern == Equal || pattern == Zeros) {
            const uint32_t first = pattern == Zeros ? (len + 1u) / 2u : len;
            covered.back() = first >= k ? first : len;
            mask.back() = covered.back() <= 4096u ? UINT32_MAX << 21u : UINT32_MAX;
        }
        std::vector<uint64_t> order(len);
        for (uint32_t s = 0; s < len; ++s) {
            uint32_t bits = 0u;
            switch (pattern) {
            case Equal: bits = 0x3e800000u; break;
            case Zeros: bits = (s & 1u) << 31u; break;
            case Adjacent: bits = 0x3f800000u + (s * 17u % 3u); break;
            case NaNTies: bits = 0x7fc00000u + (s % 3u); break;
            case LowestKey: bits = UINT32_MAX; break;
            case Raw: {
                constexpr uint32_t edges[] = {
                    0xffc00001u, 0xff800000u, 0x80000000u, 0u, 0x7f800000u, 0x7fc00001u, 0x7fc00002u};
                bits = s < 7u ? edges[s] : (s * 0x9e3779b9u ^ (s >> 3u));
                break;
            }
            default: {
                // Exactly "target" scores in the upper bucket, spread over
                // the entire query. Both halves of the prefix scan contribute.
                const uint32_t rank = static_cast<uint32_t>(uint64_t(s + 1u) * target / len);
                const bool high = rank != uint64_t(s) * target / len;
                bits = 0x3f800000u + (high ? (1u << (second ? 10u : 21u)) + rank % 3u : 0u);
                break;
            }
            }
            scores[size_t(q) * stride + s] = std::bit_cast<float>(bits);
            const uint32_t key = bits ^ ((bits >> 31u) ? UINT32_MAX : 0x80000000u);
            order[s] = (uint64_t(key) << 32u) | ~s;
        }
        std::nth_element(order.begin(), order.begin() + k, order.end(),
                         [](uint64_t a, uint64_t b) { return a > b; });
        for (uint32_t i = 0u; i < k; ++i) out[i] = static_cast<int32_t>(~static_cast<uint32_t>(order[i]));
        std::sort(out, out + k);
        if (paged) {
            for (uint32_t i = 0u; i < k; ++i) {
                const uint32_t s = static_cast<uint32_t>(out[i]);
                out[i] = static_cast<int32_t>(pages[slot * page_count + s / kKvPageTokens] *
                                               kKvPageTokens + s % kKvPageTokens);
            }
        }
    }

    bool check_pivots(const uint32_t* scratch) const {
        for (uint32_t q = 0u; q < size(); ++q) {
            const uint32_t* row = scratch + q * kernels::dsa_radix11_row_words(stride);
            if (mask[q] && (row[1] != mask[q] || row[3] != covered[q])) return false;
        }
        return true;
    }
};

} // namespace s16::test
