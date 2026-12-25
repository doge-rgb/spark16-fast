#ifndef S16_FRONT_SHA256_HPP_
#define S16_FRONT_SHA256_HPP_

#include <array>
#include <cstddef>
#include <cstdint>
#include <cstring>
#include <string>
#include <string_view>
#include <utility>
#include <vector>

namespace s16::front {

/* ============================================================================
 * Pure C++20 FIPS 180-4 SHA-256 & RFC 4648 Base64 Codec (Zero Dependencies)
 * ============================================================================ */

class Sha256 {
public:
    using Digest = std::array<uint8_t, 32>;

    Sha256() noexcept { reset(); }

    void reset() noexcept {
        state_[0] = 0x6a09e667u;
        state_[1] = 0xbb67ae85u;
        state_[2] = 0x3c6ef372u;
        state_[3] = 0xa54ff53au;
        state_[4] = 0x510e527fu;
        state_[5] = 0x9b05688cu;
        state_[6] = 0x1f83d9abu;
        state_[7] = 0x5be0cd19u;
        total_bytes_ = 0ULL;
        buf_len_ = 0u;
    }

    void update(const uint8_t* data, size_t len) noexcept {
        if (!data || len == 0u) return;
        total_bytes_ += static_cast<uint64_t>(len);
        size_t offset = 0u;

        if (buf_len_ > 0u) {
            const size_t take = (64u - buf_len_ < len) ? (64u - buf_len_) : len;
            std::memcpy(buf_ + buf_len_, data, take);
            buf_len_ += take;
            offset += take;
            if (buf_len_ == 64u) {
                transform_block(buf_);
                buf_len_ = 0u;
            }
        }

        while (offset + 64u <= len) {
            transform_block(data + offset);
            offset += 64u;
        }

        if (offset < len) {
            buf_len_ = len - offset;
            std::memcpy(buf_, data + offset, buf_len_);
        }
    }

    void update(std::string_view sv) noexcept {
        update(reinterpret_cast<const uint8_t*>(sv.data()), sv.size());
    }

    void update_u8(uint8_t b) noexcept {
        update(&b, 1u);
    }

    void update_u64_le(uint64_t v) noexcept {
        uint8_t b[8];
        for (unsigned i = 0u; i < 8u; ++i) {
            b[i] = static_cast<uint8_t>((v >> (i * 8u)) & 0xFFu);
        }
        update(b, 8u);
    }

    Digest finalize() noexcept {
        const uint64_t bit_len = total_bytes_ * 8ULL;
        uint8_t pad[72]{};
        pad[0] = 0x80u;
        const size_t rem = buf_len_;
        const size_t pad_zeros = (rem < 56u) ? (55u - rem) : (119u - rem);
        const size_t total_pad = 1u + pad_zeros + 8u;
        for (unsigned i = 0u; i < 8u; ++i) {
            pad[1u + pad_zeros + i] =
                static_cast<uint8_t>((bit_len >> ((7u - i) * 8u)) & 0xFFu);
        }
        /* Feed padding without disturbing bit_len calculation */
        size_t offset = 0u;
        while (offset < total_pad) {
            const size_t take = (64u - buf_len_ < total_pad - offset)
                                    ? (64u - buf_len_)
                                    : (total_pad - offset);
            std::memcpy(buf_ + buf_len_, pad + offset, take);
            buf_len_ += take;
            offset += take;
            if (buf_len_ == 64u) {
                transform_block(buf_);
                buf_len_ = 0u;
            }
        }

        Digest out{};
        for (unsigned i = 0u; i < 8u; ++i) {
            out[i * 4u + 0u] = static_cast<uint8_t>((state_[i] >> 24u) & 0xFFu);
            out[i * 4u + 1u] = static_cast<uint8_t>((state_[i] >> 16u) & 0xFFu);
            out[i * 4u + 2u] = static_cast<uint8_t>((state_[i] >> 8u) & 0xFFu);
            out[i * 4u + 3u] = static_cast<uint8_t>(state_[i] & 0xFFu);
        }
        return out;
    }

    static Digest hash(const uint8_t* data, size_t len) noexcept {
        Sha256 ctx;
        ctx.update(data, len);
        return ctx.finalize();
    }

    static Digest hash(std::string_view sv) noexcept {
        return hash(reinterpret_cast<const uint8_t*>(sv.data()), sv.size());
    }

    static std::string to_hex(const Digest& d) {
        static constexpr char kHex[] = "0123456789abcdef";
        std::string out(64u, '\0');
        for (size_t i = 0u; i < 32u; ++i) {
            out[i * 2u + 0u] = kHex[(d[i] >> 4u) & 0x0Fu];
            out[i * 2u + 1u] = kHex[d[i] & 0x0Fu];
        }
        return out;
    }

    static std::string hash_hex(std::string_view sv) {
        return to_hex(hash(sv));
    }

    static std::pair<uint64_t, uint64_t> digest_to_u64_pair(const Digest& d) noexcept {
        uint64_t lo = 0ULL;
        uint64_t hi = 0ULL;
        for (unsigned i = 0u; i < 8u; ++i) {
            lo |= static_cast<uint64_t>(d[i]) << (i * 8u);
            hi |= static_cast<uint64_t>(d[8u + i]) << (i * 8u);
        }
        return {lo, hi};
    }

    static uint64_t hash_u64(std::string_view sv) noexcept {
        return digest_to_u64_pair(hash(sv)).first;
    }

private:
    static constexpr uint32_t rotr(uint32_t x, uint32_t n) noexcept {
        return (x >> n) | (x << (32u - n));
    }

    void transform_block(const uint8_t block[64]) noexcept {
        static constexpr uint32_t kK[64] = {
            0x428a2f98u, 0x71374491u, 0xb5c0fbcfu, 0xe9b5dba5u,
            0x3956c25bu, 0x59f111f1u, 0x923f82a4u, 0xab1c5ed5u,
            0xd807aa98u, 0x12835b01u, 0x243185beu, 0x550c7dc3u,
            0x72be5d74u, 0x80deb1feu, 0x9bdc06a7u, 0xc19bf174u,
            0xe49b69c1u, 0xefbe4786u, 0x0fc19dc6u, 0x240ca1ccu,
            0x2de92c6fu, 0x4a7484aau, 0x5cb0a9dcu, 0x76f988dau,
            0x983e5152u, 0xa831c66du, 0xb00327c8u, 0xbf597fc7u,
            0xc6e00bf3u, 0xd5a79147u, 0x06ca6351u, 0x14292967u,
            0x27b70a85u, 0x2e1b2138u, 0x4d2c6dfc,  0x53380d13u,
            0x650a7354u, 0x766a0abbu, 0x81c2c92eu, 0x92722c85u,
            0xa2bfe8a1u, 0xa81a664bu, 0xc24b8b70u, 0xc76c51a3u,
            0xd192e819u, 0xd6990624u, 0xf40e3585u, 0x106aa070u,
            0x19a4c116u, 0x1e376c08u, 0x2748774cu, 0x34b0bcb5u,
            0x391c0cb3u, 0x4ed8aa4au, 0x5b9cca4fu, 0x682e6ff3u,
            0x748f82eeu, 0x78a5636fu, 0x84c87814u, 0x8cc70208u,
            0x90befffau, 0xa4506cebu, 0xbef9a3f7u, 0xc67178f2u
        };

        uint32_t w[64];
        for (unsigned i = 0u; i < 16u; ++i) {
            w[i] = (static_cast<uint32_t>(block[i * 4u + 0u]) << 24u) |
                   (static_cast<uint32_t>(block[i * 4u + 1u]) << 16u) |
                   (static_cast<uint32_t>(block[i * 4u + 2u]) << 8u) |
                   static_cast<uint32_t>(block[i * 4u + 3u]);
        }
        for (unsigned i = 16u; i < 64u; ++i) {
            const uint32_t s0 = rotr(w[i - 15u], 7u) ^ rotr(w[i - 15u], 18u) ^ (w[i - 15u] >> 3u);
            const uint32_t s1 = rotr(w[i - 2u], 17u) ^ rotr(w[i - 2u], 19u) ^ (w[i - 2u] >> 10u);
            w[i] = w[i - 16u] + s0 + w[i - 7u] + s1;
        }

        uint32_t a = state_[0];
        uint32_t b = state_[1];
        uint32_t c = state_[2];
        uint32_t d = state_[3];
        uint32_t e = state_[4];
        uint32_t f = state_[5];
        uint32_t g = state_[6];
        uint32_t h = state_[7];

        for (unsigned i = 0u; i < 64u; ++i) {
            const uint32_t S1 = rotr(e, 6u) ^ rotr(e, 11u) ^ rotr(e, 25u);
            const uint32_t ch = (e & f) ^ ((~e) & g);
            const uint32_t temp1 = h + S1 + ch + kK[i] + w[i];
            const uint32_t S0 = rotr(a, 2u) ^ rotr(a, 13u) ^ rotr(a, 22u);
            const uint32_t maj = (a & b) ^ (a & c) ^ (b & c);
            const uint32_t temp2 = S0 + maj;

            h = g;
            g = f;
            f = e;
            e = d + temp1;
            d = c;
            c = b;
            b = a;
            a = temp1 + temp2;
        }

        state_[0] += a;
        state_[1] += b;
        state_[2] += c;
        state_[3] += d;
        state_[4] += e;
        state_[5] += f;
        state_[6] += g;
        state_[7] += h;
    }

    uint32_t state_[8]{};
    uint64_t total_bytes_ = 0ULL;
    size_t   buf_len_ = 0u;
    uint8_t  buf_[64]{};
};

/* RFC 4648 Base64 Decoder (tolerates ASCII whitespace and URL-safe '-'/'_') */
inline bool base64_decode(std::string_view input, std::vector<uint8_t>& out_bytes) {
    out_bytes.clear();
    out_bytes.reserve((input.size() * 3u) / 4u + 4u);

    auto val_of = [](unsigned char c) -> int {
        if (c >= 'A' && c <= 'Z') return static_cast<int>(c - 'A');
        if (c >= 'a' && c <= 'z') return static_cast<int>(c - 'a' + 26);
        if (c >= '0' && c <= '9') return static_cast<int>(c - '0' + 52);
        if (c == '+' || c == '-') return 62;
        if (c == '/' || c == '_') return 63;
        return -1;
    };

    uint32_t acc = 0u;
    int bits = 0;
    bool seen_pad = false;
    int pad_count = 0;

    for (char ch : input) {
        const unsigned char uc = static_cast<unsigned char>(ch);
        if (uc == ' ' || uc == '\t' || uc == '\r' || uc == '\n') {
            continue;
        }
        if (uc == '=') {
            seen_pad = true;
            ++pad_count;
            if (pad_count > 2) return false;
            continue;
        }
        if (seen_pad) return false;
        const int v = val_of(uc);
        if (v < 0) return false;
        acc = (acc << 6u) | static_cast<uint32_t>(v);
        bits += 6;
        if (bits >= 8) {
            bits -= 8;
            out_bytes.push_back(static_cast<uint8_t>((acc >> bits) & 0xFFu));
        }
    }
    if (bits >= 6) return false;
    if (bits > 0 && ((acc & ((1u << bits) - 1u)) != 0u)) {
        /* Non-zero trailing padding bits rejected in strict RFC 4648 */
        return false;
    }
    return true;
}

inline std::string base64_encode(const uint8_t* data, size_t len) {
    static constexpr char kTbl[] =
        "ABCDEFGHIJKLMNOPQRSTUVWXYZabcdefghijklmnopqrstuvwxyz0123456789+/";
    std::string out;
    out.reserve(((len + 2u) / 3u) * 4u);
    size_t i = 0u;
    while (i + 3u <= len) {
        const uint32_t n = (static_cast<uint32_t>(data[i]) << 16u) |
                           (static_cast<uint32_t>(data[i + 1u]) << 8u) |
                           static_cast<uint32_t>(data[i + 2u]);
        out.push_back(kTbl[(n >> 18u) & 63u]);
        out.push_back(kTbl[(n >> 12u) & 63u]);
        out.push_back(kTbl[(n >> 6u) & 63u]);
        out.push_back(kTbl[n & 63u]);
        i += 3u;
    }
    const size_t rem = len - i;
    if (rem == 1u) {
        const uint32_t n = static_cast<uint32_t>(data[i]) << 16u;
        out.push_back(kTbl[(n >> 18u) & 63u]);
        out.push_back(kTbl[(n >> 12u) & 63u]);
        out.push_back('=');
        out.push_back('=');
    } else if (rem == 2u) {
        const uint32_t n = (static_cast<uint32_t>(data[i]) << 16u) |
                           (static_cast<uint32_t>(data[i + 1u]) << 8u);
        out.push_back(kTbl[(n >> 18u) & 63u]);
        out.push_back(kTbl[(n >> 12u) & 63u]);
        out.push_back(kTbl[(n >> 6u) & 63u]);
        out.push_back('=');
    }
    return out;
}

inline std::string base64_encode_str(std::string_view sv) {
    return base64_encode(reinterpret_cast<const uint8_t*>(sv.data()), sv.size());
}

} // namespace s16::front

#endif /* S16_FRONT_SHA256_HPP_ */
