#include "s16_image.hpp"
#include "s16_sha256.hpp"

#include <algorithm>
#include <array>
#include <cmath>
#include <cstdlib>
#include <cstring>

namespace s16::front {

namespace {

inline uint32_t read_be32(const uint8_t* p) noexcept {
    return (static_cast<uint32_t>(p[0]) << 24u) |
           (static_cast<uint32_t>(p[1]) << 16u) |
           (static_cast<uint32_t>(p[2]) << 8u) |
            static_cast<uint32_t>(p[3]);
}

inline uint16_t read_le16(const uint8_t* p) noexcept {
    return static_cast<uint16_t>(
        static_cast<uint16_t>(p[0]) | (static_cast<uint16_t>(p[1]) << 8u));
}

inline uint32_t read_le32(const uint8_t* p) noexcept {
    return static_cast<uint32_t>(p[0]) |
           (static_cast<uint32_t>(p[1]) << 8u) |
           (static_cast<uint32_t>(p[2]) << 16u) |
           (static_cast<uint32_t>(p[3]) << 24u);
}

inline void write_be32(std::vector<uint8_t>& dst, uint32_t v) {
    dst.push_back(static_cast<uint8_t>((v >> 24u) & 0xFFu));
    dst.push_back(static_cast<uint8_t>((v >> 16u) & 0xFFu));
    dst.push_back(static_cast<uint8_t>((v >> 8u) & 0xFFu));
    dst.push_back(static_cast<uint8_t>(v & 0xFFu));
}

uint32_t compute_adler32(const uint8_t* data, size_t len) noexcept {
    constexpr uint32_t kMod = 65521u;
    uint32_t a = 1u;
    uint32_t b = 0u;
    size_t i = 0u;
    while (i < len) {
        const size_t chunk = std::min<size_t>(len - i, 5552u);
        for (size_t k = 0u; k < chunk; ++k) {
            a += data[i + k];
            b += a;
        }
        a %= kMod;
        b %= kMod;
        i += chunk;
    }
    return (b << 16u) | a;
}

uint32_t compute_crc32(const uint8_t* data, size_t len) noexcept {
    uint32_t crc = 0xFFFFFFFFu;
    for (size_t i = 0u; i < len; ++i) {
        crc ^= data[i];
        for (unsigned bit = 0u; bit < 8u; ++bit) {
            const uint32_t mask = static_cast<uint32_t>(-static_cast<int32_t>(crc & 1u));
            crc = (crc >> 1u) ^ (0xEDB88320u & mask);
        }
    }
    return ~crc;
}

/* ============================================================================
 * RFC 1951 Deflate BitReader & Canonical Huffman Decoder
 * ============================================================================ */

class DeflateBitReader {
public:
    DeflateBitReader(const uint8_t* data, size_t len) noexcept
        : data_(data), len_(len) {}

    bool read_bits(unsigned nbits, uint32_t& out) noexcept {
        while (bit_cnt_ < nbits) {
            if (pos_ >= len_) return false;
            bit_buf_ |= static_cast<uint64_t>(data_[pos_++]) << bit_cnt_;
            bit_cnt_ += 8u;
        }
        out = static_cast<uint32_t>(bit_buf_ & ((1ULL << nbits) - 1ULL));
        bit_buf_ >>= nbits;
        bit_cnt_ -= nbits;
        return true;
    }

    void align_to_byte() noexcept {
        const unsigned drop = bit_cnt_ & 7u;
        bit_buf_ >>= drop;
        bit_cnt_ -= drop;
    }

    bool read_aligned_bytes(uint8_t* dst, size_t count) noexcept {
        align_to_byte();
        size_t copied = 0u;
        while (bit_cnt_ >= 8u && copied < count) {
            dst[copied++] = static_cast<uint8_t>(bit_buf_ & 0xFFu);
            bit_buf_ >>= 8u;
            bit_cnt_ -= 8u;
        }
        const size_t rem = count - copied;
        if (pos_ + rem > len_) return false;
        if (rem > 0u) {
            std::memcpy(dst + copied, data_ + pos_, rem);
            pos_ += rem;
        }
        return true;
    }

    size_t consumed_bytes() const noexcept {
        return pos_ - (bit_cnt_ / 8u);
    }

private:
    const uint8_t* data_;
    size_t         len_;
    size_t         pos_     = 0u;
    uint64_t       bit_buf_ = 0ULL;
    unsigned       bit_cnt_ = 0u;
};

struct HuffmanTree {
    static constexpr unsigned kMaxBits = 15u;
    std::array<uint16_t, kMaxBits + 1u> counts{};
    std::vector<uint16_t>               symbols{};

    bool build(const uint8_t* code_lengths, size_t num_syms) {
        counts.fill(0u);
        size_t total = 0u;
        for (size_t i = 0u; i < num_syms; ++i) {
            const uint8_t len = code_lengths[i];
            if (len > kMaxBits) return false;
            if (len > 0u) {
                ++counts[len];
                ++total;
            }
        }
        /* Check canonical Kraft inequality */
        int32_t left = 1;
        for (unsigned bits = 1u; bits <= kMaxBits; ++bits) {
            left <<= 1;
            left -= static_cast<int32_t>(counts[bits]);
            if (left < 0) return false;
        }

        std::array<uint16_t, kMaxBits + 1u> offsets{};
        uint16_t acc = 0u;
        for (unsigned bits = 1u; bits <= kMaxBits; ++bits) {
            offsets[bits] = acc;
            acc = static_cast<uint16_t>(acc + counts[bits]);
        }

        symbols.assign(total, 0u);
        for (size_t sym = 0u; sym < num_syms; ++sym) {
            const uint8_t len = code_lengths[sym];
            if (len != 0u) {
                symbols[offsets[len]++] = static_cast<uint16_t>(sym);
            }
        }
        return true;
    }

    bool decode_symbol(DeflateBitReader& br, uint16_t& out_sym) const noexcept {
        int32_t code  = 0;
        int32_t first = 0;
        size_t  index = 0u;
        for (unsigned len = 1u; len <= kMaxBits; ++len) {
            uint32_t bit = 0u;
            if (!br.read_bits(1u, bit)) return false;
            code |= static_cast<int32_t>(bit);
            const int32_t cnt = static_cast<int32_t>(counts[len]);
            if (code - cnt < first) {
                const size_t idx = index + static_cast<size_t>(code - first);
                if (idx >= symbols.size()) return false;
                out_sym = symbols[idx];
                return true;
            }
            index += static_cast<size_t>(cnt);
            first += cnt;
            first <<= 1;
            code  <<= 1;
        }
        return false;
    }
};

bool decode_huffman_block(
    DeflateBitReader& br,
    const HuffmanTree& lit_len_tree,
    const HuffmanTree& dist_tree,
    std::vector<uint8_t>& out_raw)
{
    static constexpr uint16_t kLenBase[29] = {
        3, 4, 5, 6, 7, 8, 9, 10, 11, 13, 15, 17, 19, 23, 27, 31,
        35, 43, 51, 59, 67, 83, 99, 115, 131, 163, 195, 227, 258
    };
    static constexpr uint8_t kLenExtra[29] = {
        0, 0, 0, 0, 0, 0, 0, 0, 1, 1, 1, 1, 2, 2, 2, 2,
        3, 3, 3, 3, 4, 4, 4, 4, 5, 5, 5, 5, 0
    };
    static constexpr uint16_t kDistBase[30] = {
        1, 2, 3, 4, 5, 7, 9, 13, 17, 25, 33, 49, 65, 97, 129, 193,
        257, 385, 513, 769, 1025, 1537, 2049, 3073, 4097, 6145,
        8193, 12289, 16385, 24577
    };
    static constexpr uint8_t kDistExtra[30] = {
        0, 0, 0, 0, 1, 1, 2, 2, 3, 3, 4, 4, 5, 5, 6, 6,
        7, 7, 8, 8, 9, 9, 10, 10, 11, 11, 12, 12, 13, 13
    };

    while (true) {
        uint16_t sym = 0u;
        if (!lit_len_tree.decode_symbol(br, sym)) return false;
        if (sym < 256u) {
            out_raw.push_back(static_cast<uint8_t>(sym));
        } else if (sym == 256u) {
            return true; /* End of block */
        } else if (sym <= 285u) {
            const size_t l_idx = static_cast<size_t>(sym - 257u);
            uint32_t extra = 0u;
            if (kLenExtra[l_idx] > 0u && !br.read_bits(kLenExtra[l_idx], extra)) {
                return false;
            }
            const size_t match_len = static_cast<size_t>(kLenBase[l_idx]) + extra;

            uint16_t d_sym = 0u;
            if (!dist_tree.decode_symbol(br, d_sym) || d_sym >= 30u) {
                return false;
            }
            uint32_t d_extra = 0u;
            if (kDistExtra[d_sym] > 0u && !br.read_bits(kDistExtra[d_sym], d_extra)) {
                return false;
            }
            const size_t dist = static_cast<size_t>(kDistBase[d_sym]) + d_extra;
            if (dist == 0u || dist > out_raw.size()) {
                return false;
            }
            /* Byte-by-byte copy handles overlapping RLE distances (e.g. dist == 1) */
            for (size_t k = 0u; k < match_len; ++k) {
                const uint8_t b = out_raw[out_raw.size() - dist];
                out_raw.push_back(b);
            }
        } else {
            return false;
        }
    }
}

/* ============================================================================
 * PNG, BMP, and PPM Format Decoders
 * ============================================================================ */

inline uint8_t paeth_predictor(int a, int b, int c) noexcept {
    const int p  = a + b - c;
    const int pa = std::abs(p - a);
    const int pb = std::abs(p - b);
    const int pc = std::abs(p - c);
    if (pa <= pb && pa <= pc) return static_cast<uint8_t>(a);
    if (pb <= pc) return static_cast<uint8_t>(b);
    return static_cast<uint8_t>(c);
}

bool decode_png(const uint8_t* data, size_t len, DecodedImage& out_img, std::string* out_err) {
    static constexpr uint8_t kPngSig[8] = {137u, 80u, 78u, 71u, 13u, 10u, 26u, 10u};
    if (len < 33u || std::memcmp(data, kPngSig, 8u) != 0) {
        if (out_err) *out_err = "Invalid PNG file signature";
        return false;
    }

    uint32_t width       = 0u;
    uint32_t height      = 0u;
    uint8_t  bit_depth   = 0u;
    uint8_t  color_type  = 0u;
    uint8_t  interlace   = 0u;
    bool     seen_ihdr   = false;
    bool     seen_iend   = false;

    std::vector<uint8_t> palette_rgb;
    std::vector<uint8_t> idat_stream;

    size_t pos = 8u;
    while (pos + 12u <= len) {
        const uint32_t chunk_len = read_be32(data + pos);
        if (chunk_len > len - pos - 12u) {
            if (out_err) *out_err = "Truncated PNG chunk";
            return false;
        }
        const char* type = reinterpret_cast<const char*>(data + pos + 4u);
        const uint8_t* cdata = data + pos + 8u;

        if (std::memcmp(type, "IHDR", 4u) == 0) {
            if (chunk_len != 13u) {
                if (out_err) *out_err = "Invalid PNG IHDR length";
                return false;
            }
            width      = read_be32(cdata);
            height     = read_be32(cdata + 4u);
            bit_depth  = cdata[8];
            color_type = cdata[9];
            const uint8_t comp   = cdata[10];
            const uint8_t filter = cdata[11];
            interlace  = cdata[12];
            if (width == 0u || height == 0u || width > 16384u || height > 16384u) {
                if (out_err) *out_err = "PNG dimensions out of supported range";
                return false;
            }
            if (comp != 0u || filter != 0u || interlace != 0u) {
                if (out_err) *out_err = "Unsupported PNG compression/filter/interlace mode";
                return false;
            }
            if (bit_depth != 8u && bit_depth != 16u) {
                if (out_err) *out_err = "Unsupported PNG bit depth (expected 8 or 16)";
                return false;
            }
            seen_ihdr = true;
        } else if (std::memcmp(type, "PLTE", 4u) == 0) {
            if ((chunk_len % 3u) != 0u || chunk_len > 768u) {
                if (out_err) *out_err = "Invalid PNG PLTE chunk";
                return false;
            }
            palette_rgb.assign(cdata, cdata + chunk_len);
        } else if (std::memcmp(type, "IDAT", 4u) == 0) {
            idat_stream.insert(idat_stream.end(), cdata, cdata + chunk_len);
        } else if (std::memcmp(type, "IEND", 4u) == 0) {
            seen_iend = true;
            break;
        }

        pos += 12u + static_cast<size_t>(chunk_len);
    }

    if (!seen_ihdr || !seen_iend || idat_stream.empty()) {
        if (out_err) *out_err = "Incomplete PNG stream (missing IHDR/IDAT/IEND)";
        return false;
    }

    size_t channels = 0u;
    switch (color_type) {
        case 0u: channels = 1u; break; /* Grayscale */
        case 2u: channels = 3u; break; /* Truecolor RGB */
        case 3u: channels = 1u; break; /* Indexed Palette */
        case 4u: channels = 2u; break; /* Grayscale + Alpha */
        case 6u: channels = 4u; break; /* RGBA */
        default:
            if (out_err) *out_err = "Unsupported PNG color_type";
            return false;
    }
    if (color_type == 3u && (bit_depth != 8u || palette_rgb.empty())) {
        if (out_err) *out_err = "Indexed PNG missing 8-bit PLTE palette";
        return false;
    }

    const size_t bytes_per_sample = (bit_depth == 16u) ? 2u : 1u;
    const size_t bpp              = channels * bytes_per_sample;
    const size_t row_bytes        = static_cast<size_t>(width) * bpp;
    const size_t expected_raw     = static_cast<size_t>(height) * (1u + row_bytes);

    std::vector<uint8_t> inflated;
    if (!inflate_zlib(idat_stream.data(), idat_stream.size(), inflated, out_err)) {
        return false;
    }
    if (inflated.size() < expected_raw) {
        if (out_err) *out_err = "PNG inflated IDAT payload shorter than scanline buffer";
        return false;
    }

    std::vector<uint8_t> recon(static_cast<size_t>(height) * row_bytes, 0u);
    for (uint32_t y = 0u; y < height; ++y) {
        const uint8_t* src_line = inflated.data() + static_cast<size_t>(y) * (1u + row_bytes);
        const uint8_t  ftype    = src_line[0];
        const uint8_t* filt     = src_line + 1u;
        uint8_t*       cur      = recon.data() + static_cast<size_t>(y) * row_bytes;
        const uint8_t* prev     = (y > 0u) ? (cur - row_bytes) : nullptr;

        for (size_t x = 0u; x < row_bytes; ++x) {
            const int a = (x >= bpp) ? cur[x - bpp] : 0;
            const int b = prev ? prev[x] : 0;
            const int c = (prev && x >= bpp) ? prev[x - bpp] : 0;
            switch (ftype) {
                case 0u: cur[x] = filt[x]; break;
                case 1u: cur[x] = static_cast<uint8_t>(filt[x] + a); break;
                case 2u: cur[x] = static_cast<uint8_t>(filt[x] + b); break;
                case 3u: cur[x] = static_cast<uint8_t>(filt[x] + ((a + b) >> 1)); break;
                case 4u: cur[x] = static_cast<uint8_t>(filt[x] + paeth_predictor(a, b, c)); break;
                default:
                    if (out_err) *out_err = "Unknown PNG scanline filter byte";
                    return false;
            }
        }
    }

    out_img.width  = width;
    out_img.height = height;
    out_img.rgb_hwc.resize(static_cast<size_t>(width) * height * 3u);

    for (uint32_t y = 0u; y < height; ++y) {
        const uint8_t* row = recon.data() + static_cast<size_t>(y) * row_bytes;
        for (uint32_t x = 0u; x < width; ++x) {
            const uint8_t* px = row + static_cast<size_t>(x) * bpp;
            uint8_t r = 0u, g = 0u, b = 0u;
            /* For 16-bit PNG samples (big-endian), MSB is px[2*k] */
            switch (color_type) {
                case 0u: {
                    r = g = b = px[0];
                    break;
                }
                case 2u: {
                    r = px[0];
                    g = px[bytes_per_sample];
                    b = px[2u * bytes_per_sample];
                    break;
                }
                case 3u: {
                    const size_t idx = static_cast<size_t>(px[0]) * 3u;
                    if (idx + 2u >= palette_rgb.size()) {
                        if (out_err) *out_err = "PNG palette index out of bounds";
                        return false;
                    }
                    r = palette_rgb[idx];
                    g = palette_rgb[idx + 1u];
                    b = palette_rgb[idx + 2u];
                    break;
                }
                case 4u: {
                    const uint8_t gray = px[0];
                    const uint8_t alpha = px[bytes_per_sample];
                    const uint8_t v = static_cast<uint8_t>(
                        (static_cast<uint32_t>(gray) * alpha + 255u * (255u - alpha) + 127u) /
                        255u);
                    r = g = b = v;
                    break;
                }
                case 6u: {
                    const uint8_t sr = px[0];
                    const uint8_t sg = px[bytes_per_sample];
                    const uint8_t sb = px[2u * bytes_per_sample];
                    const uint8_t sa = px[3u * bytes_per_sample];
                    r = static_cast<uint8_t>(
                        (static_cast<uint32_t>(sr) * sa + 255u * (255u - sa) + 127u) / 255u);
                    g = static_cast<uint8_t>(
                        (static_cast<uint32_t>(sg) * sa + 255u * (255u - sa) + 127u) / 255u);
                    b = static_cast<uint8_t>(
                        (static_cast<uint32_t>(sb) * sa + 255u * (255u - sa) + 127u) / 255u);
                    break;
                }
            }
            const size_t dst = (static_cast<size_t>(y) * width + x) * 3u;
            out_img.rgb_hwc[dst + 0u] = r;
            out_img.rgb_hwc[dst + 1u] = g;
            out_img.rgb_hwc[dst + 2u] = b;
        }
    }
    return true;
}

bool decode_bmp(const uint8_t* data, size_t len, DecodedImage& out_img, std::string* out_err) {
    if (len < 54u || data[0] != 'B' || data[1] != 'M') {
        if (out_err) *out_err = "Invalid BMP header";
        return false;
    }
    const uint32_t pixel_off  = read_le32(data + 10u);
    const uint32_t dib_size   = read_le32(data + 14u);
    if (dib_size < 40u || pixel_off >= len) {
        if (out_err) *out_err = "Unsupported or corrupt BMP DIB header";
        return false;
    }
    const int32_t  w_signed   = static_cast<int32_t>(read_le32(data + 18u));
    const int32_t  h_signed   = static_cast<int32_t>(read_le32(data + 22u));
    const uint16_t bpp        = read_le16(data + 28u);
    const uint32_t comp       = read_le32(data + 30u);

    if (w_signed <= 0 || h_signed == 0 || w_signed > 16384 || std::abs(h_signed) > 16384) {
        if (out_err) *out_err = "BMP dimensions out of range";
        return false;
    }
    if ((bpp != 24u && bpp != 32u) || (comp != 0u && !(comp == 3u && bpp == 32u))) {
        if (out_err) *out_err = "Only uncompressed 24-bit/32-bit BMP is supported";
        return false;
    }

    const uint32_t width     = static_cast<uint32_t>(w_signed);
    const uint32_t height    = static_cast<uint32_t>(std::abs(h_signed));
    const bool     top_down  = (h_signed < 0);
    const size_t   bytes_px  = bpp / 8u;
    const size_t   row_pitch = ((static_cast<size_t>(width) * bytes_px + 3u) / 4u) * 4u;

    if (pixel_off + row_pitch * height > len) {
        if (out_err) *out_err = "BMP pixel array truncated";
        return false;
    }

    out_img.width  = width;
    out_img.height = height;
    out_img.rgb_hwc.resize(static_cast<size_t>(width) * height * 3u);

    for (uint32_t y = 0u; y < height; ++y) {
        const uint32_t src_y = top_down ? y : (height - 1u - y);
        const uint8_t* row   = data + pixel_off + static_cast<size_t>(src_y) * row_pitch;
        for (uint32_t x = 0u; x < width; ++x) {
            const uint8_t b = row[x * bytes_px + 0u];
            const uint8_t g = row[x * bytes_px + 1u];
            const uint8_t r = row[x * bytes_px + 2u];
            const size_t dst = (static_cast<size_t>(y) * width + x) * 3u;
            out_img.rgb_hwc[dst + 0u] = r;
            out_img.rgb_hwc[dst + 1u] = g;
            out_img.rgb_hwc[dst + 2u] = b;
        }
    }
    return true;
}

bool decode_ppm(const uint8_t* data, size_t len, DecodedImage& out_img, std::string* out_err) {
    if (len < 7u || data[0] != 'P' || (data[1] != '6' && data[1] != '3')) {
        if (out_err) *out_err = "Invalid PPM magic (expected P6 or P3)";
        return false;
    }
    const bool binary = (data[1] == '6');
    size_t pos = 2u;

    auto next_token = [&](std::string& tok) -> bool {
        tok.clear();
        while (pos < len) {
            const char c = static_cast<char>(data[pos]);
            if (c == '#') {
                while (pos < len && data[pos] != '\n') ++pos;
                continue;
            }
            if (c == ' ' || c == '\t' || c == '\r' || c == '\n') {
                ++pos;
                continue;
            }
            break;
        }
        if (pos >= len) return false;
        while (pos < len) {
            const char c = static_cast<char>(data[pos]);
            if (c == ' ' || c == '\t' || c == '\r' || c == '\n' || c == '#') break;
            tok.push_back(c);
            ++pos;
        }
        return !tok.empty();
    };

    std::string w_tok, h_tok, m_tok;
    if (!next_token(w_tok) || !next_token(h_tok) || !next_token(m_tok)) {
        if (out_err) *out_err = "Truncated PPM header";
        return false;
    }
    const unsigned long w_ul = std::strtoul(w_tok.c_str(), nullptr, 10);
    const unsigned long h_ul = std::strtoul(h_tok.c_str(), nullptr, 10);
    const unsigned long m_ul = std::strtoul(m_tok.c_str(), nullptr, 10);
    if (w_ul == 0ul || h_ul == 0ul || w_ul > 16384ul || h_ul > 16384ul ||
        m_ul == 0ul || m_ul > 65535ul) {
        if (out_err) *out_err = "PPM header values out of valid range";
        return false;
    }

    out_img.width  = static_cast<uint32_t>(w_ul);
    out_img.height = static_cast<uint32_t>(h_ul);
    const size_t num_samples = static_cast<size_t>(out_img.width) * out_img.height * 3u;
    out_img.rgb_hwc.resize(num_samples);

    if (binary) {
        /* Skip exactly one single whitespace byte after maxval */
        if (pos >= len) {
            if (out_err) *out_err = "Missing raster delimiter in P6 PPM";
            return false;
        }
        ++pos;
        if (m_ul <= 255ul) {
            if (pos + num_samples > len) {
                if (out_err) *out_err = "Truncated P6 8-bit PPM pixel payload";
                return false;
            }
            if (m_ul == 255ul) {
                std::memcpy(out_img.rgb_hwc.data(), data + pos, num_samples);
            } else {
                for (size_t i = 0u; i < num_samples; ++i) {
                    out_img.rgb_hwc[i] = static_cast<uint8_t>(
                        (static_cast<uint32_t>(data[pos + i]) * 255u) / m_ul);
                }
            }
        } else {
            if (pos + num_samples * 2u > len) {
                if (out_err) *out_err = "Truncated P6 16-bit PPM pixel payload";
                return false;
            }
            for (size_t i = 0u; i < num_samples; ++i) {
                const uint32_t v16 =
                    (static_cast<uint32_t>(data[pos + 2u * i]) << 8u) |
                     static_cast<uint32_t>(data[pos + 2u * i + 1u]);
                out_img.rgb_hwc[i] = static_cast<uint8_t>((v16 * 255u) / m_ul);
            }
        }
    } else {
        std::string sample_tok;
        for (size_t i = 0u; i < num_samples; ++i) {
            if (!next_token(sample_tok)) {
                if (out_err) *out_err = "Truncated P3 ASCII PPM pixel payload";
                return false;
            }
            const unsigned long sv = std::strtoul(sample_tok.c_str(), nullptr, 10);
            out_img.rgb_hwc[i] = static_cast<uint8_t>(
                std::min<unsigned long>(255ul, (sv * 255ul) / m_ul));
        }
    }
    return true;
}

inline float catmull_rom_weight(float x) noexcept {
    constexpr float a = -0.5f;
    const float ax = std::fabs(x);
    if (ax <= 1.0f) {
        return ((a + 2.0f) * ax - (a + 3.0f)) * ax * ax + 1.0f;
    }
    if (ax < 2.0f) {
        return (((a * ax - 5.0f * a) * ax + 8.0f * a) * ax) - 4.0f * a;
    }
    return 0.0f;
}

} // namespace

/* ============================================================================
 * Public Image API Implementation
 * ============================================================================ */

bool inflate_zlib(
    const uint8_t* compressed,
    size_t compressed_len,
    std::vector<uint8_t>& out_raw,
    std::string* out_err)
{
    out_raw.clear();
    if (!compressed || compressed_len < 6u) {
        if (out_err) *out_err = "Zlib stream shorter than 6-byte header+trailer";
        return false;
    }

    const uint8_t cmf = compressed[0];
    const uint8_t flg = compressed[1];
    if ((cmf & 0x0Fu) != 8u || ((cmf >> 4u) > 7u) ||
        (((static_cast<uint32_t>(cmf) << 8u) | flg) % 31u) != 0u ||
        (flg & 0x20u) != 0u) {
        if (out_err) *out_err = "Invalid RFC 1950 zlib header";
        return false;
    }

    DeflateBitReader br(compressed + 2u, compressed_len - 2u);

    uint32_t bfinal = 0u;
    do {
        uint32_t btype = 0u;
        if (!br.read_bits(1u, bfinal) || !br.read_bits(2u, btype)) {
            if (out_err) *out_err = "Truncated deflate block header";
            return false;
        }

        if (btype == 0u) {
            /* Stored uncompressed block */
            uint8_t hdr[4]{};
            if (!br.read_aligned_bytes(hdr, 4u)) {
                if (out_err) *out_err = "Truncated stored deflate block LEN/NLEN";
                return false;
            }
            const uint16_t blen  = read_le16(hdr);
            const uint16_t bnlen = read_le16(hdr + 2u);
            if (blen != static_cast<uint16_t>(~bnlen)) {
                if (out_err) *out_err = "Deflate stored block LEN/NLEN complement mismatch";
                return false;
            }
            const size_t old_sz = out_raw.size();
            out_raw.resize(old_sz + blen);
            if (blen > 0u && !br.read_aligned_bytes(out_raw.data() + old_sz, blen)) {
                if (out_err) *out_err = "Truncated deflate stored block payload";
                return false;
            }
        } else if (btype == 1u) {
            /* Fixed Huffman codes */
            std::array<uint8_t, 288> lit_lens{};
            for (size_t i = 0u;   i <= 143u; ++i) lit_lens[i] = 8u;
            for (size_t i = 144u; i <= 255u; ++i) lit_lens[i] = 9u;
            for (size_t i = 256u; i <= 279u; ++i) lit_lens[i] = 7u;
            for (size_t i = 280u; i <= 287u; ++i) lit_lens[i] = 8u;
            std::array<uint8_t, 32> dist_lens{};
            dist_lens.fill(5u);

            HuffmanTree lit_tree, dist_tree;
            if (!lit_tree.build(lit_lens.data(), lit_lens.size()) ||
                !dist_tree.build(dist_lens.data(), dist_lens.size()) ||
                !decode_huffman_block(br, lit_tree, dist_tree, out_raw)) {
                if (out_err) *out_err = "Failed decoding fixed-Huffman deflate block";
                return false;
            }
        } else if (btype == 2u) {
            /* Dynamic Huffman codes */
            uint32_t hlit_r = 0u, hdist_r = 0u, hclen_r = 0u;
            if (!br.read_bits(5u, hlit_r) || !br.read_bits(5u, hdist_r) ||
                !br.read_bits(4u, hclen_r)) {
                if (out_err) *out_err = "Truncated dynamic Huffman header";
                return false;
            }
            const size_t hlit  = static_cast<size_t>(hlit_r) + 257u;
            const size_t hdist = static_cast<size_t>(hdist_r) + 1u;
            const size_t hclen = static_cast<size_t>(hclen_r) + 4u;
            if (hlit > 286u || hdist > 30u) {
                if (out_err) *out_err = "Invalid HLIT/HDIST in dynamic Huffman block";
                return false;
            }

            static constexpr uint8_t kClOrder[19] = {
                16, 17, 18, 0, 8, 7, 9, 6, 10, 5, 11, 4, 12, 3, 13, 2, 14, 1, 15
            };
            std::array<uint8_t, 19> cl_lens{};
            for (size_t i = 0u; i < hclen; ++i) {
                uint32_t v = 0u;
                if (!br.read_bits(3u, v)) {
                    if (out_err) *out_err = "Truncated code-length alphabet";
                    return false;
                }
                cl_lens[kClOrder[i]] = static_cast<uint8_t>(v);
            }

            HuffmanTree cl_tree;
            if (!cl_tree.build(cl_lens.data(), cl_lens.size())) {
                if (out_err) *out_err = "Invalid dynamic code-length Huffman tree";
                return false;
            }

            std::vector<uint8_t> combined_lens(hlit + hdist, 0u);
            size_t idx = 0u;
            while (idx < combined_lens.size()) {
                uint16_t sym = 0u;
                if (!cl_tree.decode_symbol(br, sym)) {
                    if (out_err) *out_err = "Failed decoding dynamic code lengths";
                    return false;
                }
                if (sym < 16u) {
                    combined_lens[idx++] = static_cast<uint8_t>(sym);
                } else if (sym == 16u) {
                    if (idx == 0u) return false;
                    uint32_t rep = 0u;
                    if (!br.read_bits(2u, rep)) return false;
                    const size_t cnt = 3u + rep;
                    if (idx + cnt > combined_lens.size()) return false;
                    const uint8_t prev = combined_lens[idx - 1u];
                    for (size_t k = 0u; k < cnt; ++k) combined_lens[idx++] = prev;
                } else if (sym == 17u) {
                    uint32_t rep = 0u;
                    if (!br.read_bits(3u, rep)) return false;
                    const size_t cnt = 3u + rep;
                    if (idx + cnt > combined_lens.size()) return false;
                    for (size_t k = 0u; k < cnt; ++k) combined_lens[idx++] = 0u;
                } else if (sym == 18u) {
                    uint32_t rep = 0u;
                    if (!br.read_bits(7u, rep)) return false;
                    const size_t cnt = 11u + rep;
                    if (idx + cnt > combined_lens.size()) return false;
                    for (size_t k = 0u; k < cnt; ++k) combined_lens[idx++] = 0u;
                } else {
                    return false;
                }
            }

            HuffmanTree lit_tree, dist_tree;
            if (!lit_tree.build(combined_lens.data(), hlit) ||
                !dist_tree.build(combined_lens.data() + hlit, hdist) ||
                !decode_huffman_block(br, lit_tree, dist_tree, out_raw)) {
                if (out_err) *out_err = "Failed decoding dynamic-Huffman deflate block";
                return false;
            }
        } else {
            if (out_err) *out_err = "Invalid deflate BTYPE=3";
            return false;
        }
    } while (bfinal == 0u);

    uint8_t adler_bytes[4]{};
    if (!br.read_aligned_bytes(adler_bytes, 4u)) {
        if (out_err) *out_err = "Missing trailing 4-byte zlib Adler-32 checksum";
        return false;
    }
    const uint32_t expected_adler = read_be32(adler_bytes);
    const uint32_t actual_adler   = compute_adler32(out_raw.data(), out_raw.size());
    if (expected_adler != actual_adler) {
        if (out_err) *out_err = "Zlib Adler-32 checksum mismatch";
        return false;
    }
    return true;
}

bool parse_data_image_uri(
    std::string_view uri,
    std::vector<uint8_t>& out_bytes,
    std::string* out_mime,
    std::string* out_err)
{
    if (uri.substr(0u, 5u) != "data:") {
        if (out_err) *out_err = "Data URI must start with 'data:'";
        return false;
    }
    const size_t comma = uri.find(',');
    if (comma == std::string_view::npos) {
        if (out_err) *out_err = "Data URI missing ',' payload separator";
        return false;
    }
    const std::string_view meta = uri.substr(5u, comma - 5u);
    const size_t semi = meta.find(';');
    if (semi == std::string_view::npos || meta.substr(semi + 1u) != "base64") {
        if (out_err) *out_err = "Data URI must specify ';base64' encoding";
        return false;
    }
    const std::string_view mime = meta.substr(0u, semi);
    if (mime.substr(0u, 6u) != "image/") {
        if (out_err) *out_err = "Data URI media type must start with 'image/'";
        return false;
    }
    if (out_mime) *out_mime = std::string(mime);

    if (!base64_decode(uri.substr(comma + 1u), out_bytes) || out_bytes.empty()) {
        if (out_err) *out_err = "Invalid or empty base64 payload in data:image URI";
        return false;
    }
    return true;
}

bool decode_image_bytes(
    const uint8_t* data,
    size_t len,
    DecodedImage& out_img,
    std::string* out_err)
{
    if (!data || len < 7u) {
        if (out_err) *out_err = "Image buffer too small to identify format";
        return false;
    }
    static constexpr uint8_t kPngSig[8] = {137u, 80u, 78u, 71u, 13u, 10u, 26u, 10u};
    if (len >= 8u && std::memcmp(data, kPngSig, 8u) == 0) {
        return decode_png(data, len, out_img, out_err);
    }
    if (data[0] == 'B' && data[1] == 'M') {
        return decode_bmp(data, len, out_img, out_err);
    }
    if (data[0] == 'P' && (data[1] == '6' || data[1] == '3')) {
        return decode_ppm(data, len, out_img, out_err);
    }
    if (out_err) *out_err = "Unsupported image format (supported: PNG, BMP, PPM)";
    return false;
}

bool decode_image_uri_or_base64(
    std::string_view uri_or_b64,
    DecodedImage& out_img,
    uint64_t* out_sha_lo,
    uint64_t* out_sha_hi,
    std::string* out_err)
{
    std::vector<uint8_t> raw_bytes;
    if (uri_or_b64.substr(0u, 5u) == "data:") {
        if (!parse_data_image_uri(uri_or_b64, raw_bytes, nullptr, out_err)) {
            return false;
        }
    } else {
        if (!base64_decode(uri_or_b64, raw_bytes) || raw_bytes.empty()) {
            if (out_err) *out_err = "Failed to base64-decode image payload";
            return false;
        }
    }

    const auto digest = Sha256::hash(raw_bytes.data(), raw_bytes.size());
    const auto [lo, hi] = Sha256::digest_to_u64_pair(digest);
    if (out_sha_lo) *out_sha_lo = lo;
    if (out_sha_hi) *out_sha_hi = hi;

    return decode_image_bytes(raw_bytes.data(), raw_bytes.size(), out_img, out_err);
}

DecodedImage resize_image_bicubic(
    const DecodedImage& src,
    uint32_t dst_width,
    uint32_t dst_height)
{
    DecodedImage dst;
    dst.width  = dst_width;
    dst.height = dst_height;
    dst.rgb_hwc.resize(static_cast<size_t>(dst_width) * dst_height * 3u, 0u);
    if (src.width == 0u || src.height == 0u || dst_width == 0u || dst_height == 0u) {
        return dst;
    }
    if (src.width == dst_width && src.height == dst_height) {
        dst.rgb_hwc = src.rgb_hwc;
        return dst;
    }

    const float scale_x = static_cast<float>(src.width)  / static_cast<float>(dst_width);
    const float scale_y = static_cast<float>(src.height) / static_cast<float>(dst_height);

    auto clamp_coord = [](int v, uint32_t limit) noexcept -> uint32_t {
        if (v < 0) return 0u;
        if (static_cast<uint32_t>(v) >= limit) return limit - 1u;
        return static_cast<uint32_t>(v);
    };

    for (uint32_t dy = 0u; dy < dst_height; ++dy) {
        const float fy = (static_cast<float>(dy) + 0.5f) * scale_y - 0.5f;
        const int   iy = static_cast<int>(std::floor(fy));
        float wy[4];
        float wy_sum = 0.0f;
        for (int m = -1; m <= 2; ++m) {
            wy[m + 1] = catmull_rom_weight(fy - static_cast<float>(iy + m));
            wy_sum += wy[m + 1];
        }
        const float inv_wy = (wy_sum != 0.0f) ? (1.0f / wy_sum) : 1.0f;
        for (int k = 0; k < 4; ++k) wy[k] *= inv_wy;

        for (uint32_t dx = 0u; dx < dst_width; ++dx) {
            const float fx = (static_cast<float>(dx) + 0.5f) * scale_x - 0.5f;
            const int   ix = static_cast<int>(std::floor(fx));
            float wx[4];
            float wx_sum = 0.0f;
            for (int n = -1; n <= 2; ++n) {
                wx[n + 1] = catmull_rom_weight(fx - static_cast<float>(ix + n));
                wx_sum += wx[n + 1];
            }
            const float inv_wx = (wx_sum != 0.0f) ? (1.0f / wx_sum) : 1.0f;
            for (int k = 0; k < 4; ++k) wx[k] *= inv_wx;

            float acc[3] = {0.0f, 0.0f, 0.0f};
            for (int m = -1; m <= 2; ++m) {
                const uint32_t sy = clamp_coord(iy + m, src.height);
                const float    w_y = wy[m + 1];
                for (int n = -1; n <= 2; ++n) {
                    const uint32_t sx = clamp_coord(ix + n, src.width);
                    const float    w  = w_y * wx[n + 1];
                    const size_t   sp = (static_cast<size_t>(sy) * src.width + sx) * 3u;
                    acc[0] += w * static_cast<float>(src.rgb_hwc[sp + 0u]);
                    acc[1] += w * static_cast<float>(src.rgb_hwc[sp + 1u]);
                    acc[2] += w * static_cast<float>(src.rgb_hwc[sp + 2u]);
                }
            }

            const size_t dp = (static_cast<size_t>(dy) * dst_width + dx) * 3u;
            for (unsigned c = 0u; c < 3u; ++c) {
                const float clamped = std::clamp(acc[c], 0.0f, 255.0f);
                dst.rgb_hwc[dp + c] = static_cast<uint8_t>(std::lround(clamped));
            }
        }
    }
    return dst;
}

bool prepare_image_for_moonvit(
    const DecodedImage& decoded,
    uint64_t sha256_lo,
    uint64_t sha256_hi,
    PreparedImage& out_prepared,
    const VisionPatchConfig& cfg,
    std::string* out_err)
{
    if (decoded.width == 0u || decoded.height == 0u || decoded.rgb_hwc.empty()) {
        if (out_err) *out_err = "Cannot patchify empty DecodedImage";
        return false;
    }

    const uint32_t patch  = (cfg.patch_size > 0u) ? cfg.patch_size : 14u;
    const uint32_t merge  = (cfg.merge_kernel > 0u) ? cfg.merge_kernel : 2u;
    const uint32_t stride = patch * merge; /* 28 px on Kimi K3.1 Pro */
    const uint32_t max_w  = std::max(stride, cfg.max_pos_width  * patch);
    const uint32_t max_h  = std::max(stride, cfg.max_pos_height * patch);

    /* Aspect-ratio-preserving fit within (max_w, max_h), snapped to multiples of `stride` */
    double scale = 1.0;
    if (decoded.width > max_w || decoded.height > max_h) {
        scale = std::min(
            static_cast<double>(max_w) / static_cast<double>(decoded.width),
            static_cast<double>(max_h) / static_cast<double>(decoded.height));
    }

    auto snap_dim = [&](uint32_t raw_dim, uint32_t max_dim) -> uint32_t {
        const double scaled = static_cast<double>(raw_dim) * scale;
        uint32_t grid = static_cast<uint32_t>(std::lround(scaled / static_cast<double>(stride)));
        if (grid == 0u) grid = 1u;
        const uint32_t max_grid = std::max(1u, max_dim / stride);
        if (grid > max_grid) grid = max_grid;
        return grid * stride;
    };

    const uint32_t target_w = snap_dim(decoded.width,  max_w);
    const uint32_t target_h = snap_dim(decoded.height, max_h);

    DecodedImage resized = resize_image_bicubic(decoded, target_w, target_h);

    if (sha256_lo == 0ULL && sha256_hi == 0ULL) {
        const auto d = Sha256::hash(resized.rgb_hwc.data(), resized.rgb_hwc.size());
        const auto [lo, hi] = Sha256::digest_to_u64_pair(d);
        sha256_lo = lo;
        sha256_hi = hi;
    }

    out_prepared.orig_width           = decoded.width;
    out_prepared.orig_height          = decoded.height;
    out_prepared.aligned_width        = target_w;
    out_prepared.aligned_height       = target_h;
    out_prepared.patches_h            = target_h / patch;
    out_prepared.patches_w            = target_w / patch;
    out_prepared.num_media_pad_tokens =
        (out_prepared.patches_h / merge) * (out_prepared.patches_w / merge);
    out_prepared.sha256_lo            = sha256_lo;
    out_prepared.sha256_hi            = sha256_hi;
    out_prepared.resized_rgb_hwc      = std::move(resized.rgb_hwc);

    /* Extract [patches_h, patches_w, 3, patch, patch] normalized to [-1.0, +1.0] */
    const size_t total_f32 =
        static_cast<size_t>(out_prepared.patches_h) * out_prepared.patches_w * 3u * patch * patch;
    out_prepared.patches_f32_chw.resize(total_f32);

    size_t dst_idx = 0u;
    for (uint32_t ph = 0u; ph < out_prepared.patches_h; ++ph) {
        for (uint32_t pw = 0u; pw < out_prepared.patches_w; ++pw) {
            for (uint32_t c = 0u; c < 3u; ++c) {
                for (uint32_t py = 0u; py < patch; ++py) {
                    const uint32_t iy = ph * patch + py;
                    for (uint32_t px = 0u; px < patch; ++px) {
                        const uint32_t ix = pw * patch + px;
                        const size_t sp =
                            (static_cast<size_t>(iy) * target_w + ix) * 3u + c;
                        const float norm =
                            (static_cast<float>(out_prepared.resized_rgb_hwc[sp]) / 255.0f - 0.5f) /
                            0.5f;
                        out_prepared.patches_f32_chw[dst_idx++] = norm;
                    }
                }
            }
        }
    }
    return true;
}

bool load_and_prepare_image(
    std::string_view uri_or_b64,
    PreparedImage& out_prepared,
    const VisionPatchConfig& cfg,
    std::string* out_err)
{
    DecodedImage dec;
    uint64_t lo = 0ULL, hi = 0ULL;
    if (!decode_image_uri_or_base64(uri_or_b64, dec, &lo, &hi, out_err)) {
        return false;
    }
    return prepare_image_for_moonvit(dec, lo, hi, out_prepared, cfg, out_err);
}

void append_xtml_media_segments(
    uint32_t num_media_pad_tokens,
    const SpecialTokenConfig& specials,
    std::vector<EncodeSegment>& out_segments)
{
    out_segments.push_back(EncodeSegment::special(specials.media_begin, "<|media_begin|>"));
    out_segments.push_back(EncodeSegment::special(specials.media_content, "<|media_content|>"));
    for (uint32_t i = 0u; i < num_media_pad_tokens; ++i) {
        out_segments.push_back(EncodeSegment::special(specials.media_pad, "<|media_pad|>"));
    }
    out_segments.push_back(EncodeSegment::special(specials.media_end, "<|media_end|>"));
}

std::vector<uint8_t> encode_rgb_to_png(const DecodedImage& img) {
    static constexpr uint8_t kPngSig[8] = {137u, 80u, 78u, 71u, 13u, 10u, 26u, 10u};
    std::vector<uint8_t> out(kPngSig, kPngSig + 8u);

    auto append_chunk = [&](const char type[4], const uint8_t* payload, size_t plen) {
        write_be32(out, static_cast<uint32_t>(plen));
        const size_t crc_start = out.size();
        out.insert(out.end(), reinterpret_cast<const uint8_t*>(type),
                   reinterpret_cast<const uint8_t*>(type) + 4u);
        if (plen > 0u) {
            out.insert(out.end(), payload, payload + plen);
        }
        const uint32_t crc = compute_crc32(out.data() + crc_start, 4u + plen);
        write_be32(out, crc);
    };

    uint8_t ihdr[13]{};
    ihdr[0] = static_cast<uint8_t>((img.width >> 24u) & 0xFFu);
    ihdr[1] = static_cast<uint8_t>((img.width >> 16u) & 0xFFu);
    ihdr[2] = static_cast<uint8_t>((img.width >> 8u) & 0xFFu);
    ihdr[3] = static_cast<uint8_t>(img.width & 0xFFu);
    ihdr[4] = static_cast<uint8_t>((img.height >> 24u) & 0xFFu);
    ihdr[5] = static_cast<uint8_t>((img.height >> 16u) & 0xFFu);
    ihdr[6] = static_cast<uint8_t>((img.height >> 8u) & 0xFFu);
    ihdr[7] = static_cast<uint8_t>(img.height & 0xFFu);
    ihdr[8] = 8u; /* 8-bit */
    ihdr[9] = 2u; /* Truecolor RGB */
    append_chunk("IHDR", ihdr, sizeof(ihdr));

    /* Build Sub-filtered (filter=1) scanlines wrapped in valid RFC 1950/1951 zlib stream */
    const size_t row_bytes = static_cast<size_t>(img.width) * 3u;
    std::vector<uint8_t> raw_scanlines;
    raw_scanlines.reserve(static_cast<size_t>(img.height) * (1u + row_bytes));
    for (uint32_t y = 0u; y < img.height; ++y) {
        raw_scanlines.push_back(1u); /* Filter 1: Sub */
        const uint8_t* row = img.rgb_hwc.data() + static_cast<size_t>(y) * row_bytes;
        for (size_t x = 0u; x < row_bytes; ++x) {
            const uint8_t prev = (x >= 3u) ? row[x - 3u] : 0u;
            raw_scanlines.push_back(static_cast<uint8_t>(row[x] - prev));
        }
    }

    std::vector<uint8_t> zlib_stream;
    zlib_stream.push_back(0x78u); /* CM=8, CINFO=7 (32K window) */
    zlib_stream.push_back(0x01u); /* FLG: (0x7801 % 31) == 0 */

    size_t off = 0u;
    while (off < raw_scanlines.size() || raw_scanlines.empty()) {
        const size_t blk = std::min<size_t>(raw_scanlines.size() - off, 65535u);
        const bool is_last = (off + blk >= raw_scanlines.size());
        zlib_stream.push_back(is_last ? 0x01u : 0x00u); /* BFINAL | (BTYPE=00 << 1) */
        const uint16_t len16  = static_cast<uint16_t>(blk);
        const uint16_t nlen16 = static_cast<uint16_t>(~len16);
        zlib_stream.push_back(static_cast<uint8_t>(len16 & 0xFFu));
        zlib_stream.push_back(static_cast<uint8_t>((len16 >> 8u) & 0xFFu));
        zlib_stream.push_back(static_cast<uint8_t>(nlen16 & 0xFFu));
        zlib_stream.push_back(static_cast<uint8_t>((nlen16 >> 8u) & 0xFFu));
        if (blk > 0u) {
            zlib_stream.insert(zlib_stream.end(),
                               raw_scanlines.data() + off,
                               raw_scanlines.data() + off + blk);
        }
        off += blk;
        if (raw_scanlines.empty()) break;
    }

    const uint32_t adler = compute_adler32(raw_scanlines.data(), raw_scanlines.size());
    write_be32(zlib_stream, adler);

    append_chunk("IDAT", zlib_stream.data(), zlib_stream.size());
    append_chunk("IEND", nullptr, 0u);
    return out;
}

} // namespace s16::front
