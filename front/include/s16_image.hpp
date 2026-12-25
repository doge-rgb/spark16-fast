#ifndef S16_FRONT_IMAGE_HPP_
#define S16_FRONT_IMAGE_HPP_

#include <cstddef>
#include <cstdint>
#include <string>
#include <string_view>
#include <vector>

#include "s16_config.h"
#include "s16_fast.h"
#include "s16_tiktoken.hpp"

namespace s16::front {

/* ============================================================================
 * Pure C++20 Multimodal Image Decoder & Bicubic MoonViT3d 14x14 Patchifier
 *
 * Supported Formats (Zero External Libraries):
 *   - PNG (RFC 2083 + self-contained RFC 1950 Zlib / RFC 1951 Deflate inflate:
 *     stored, fixed Huffman, dynamic Huffman, Adler-32, 8/16-bit Gray/RGB/Palette/GA/RGBA,
 *     all 5 scanline filters: None, Sub, Up, Average, Paeth)
 *   - BMP (24-bit BGR & 32-bit BGRA, bottom-up & top-down)
 *   - PPM (Binary P6 & ASCII P3)
 *   - Base64 `data:image/<subtype>;base64,<payload>` Data URIs
 * ============================================================================ */

struct DecodedImage {
    uint32_t             width  = 0u;
    uint32_t             height = 0u;
    std::vector<uint8_t> rgb_hwc{}; /* 3 * width * height bytes in RGB8_HWC order */
};

struct VisionPatchConfig {
    uint32_t patch_size     = S16_VIT_PATCH_SIZE;     /* 14 (4 in micro_16rank) */
    uint32_t merge_kernel   = S16_MM_MERGE_KERNEL;    /* 2  -> 28x28 super-patch */
    uint32_t max_pos_height = S16_VIT_POS_HEIGHT;     /* 64 patches -> 896 px */
    uint32_t max_pos_width  = S16_VIT_POS_WIDTH;      /* 64 patches -> 896 px */

    static constexpr VisionPatchConfig from_model_vocab(uint32_t model_vocab_size) noexcept {
        VisionPatchConfig cfg{};
        if (model_vocab_size == 1024u) {
            /* mini_golden() */
            cfg.patch_size     = 14u;
            cfg.merge_kernel   = 2u;
            cfg.max_pos_height = 8u;
            cfg.max_pos_width  = 8u;
        } else if (model_vocab_size == 512u) {
            /* micro_16rank() */
            cfg.patch_size     = 4u;
            cfg.merge_kernel   = 2u;
            cfg.max_pos_height = 4u;
            cfg.max_pos_width  = 4u;
        }
        return cfg;
    }
};

struct PreparedImage {
    uint32_t             orig_width           = 0u;
    uint32_t             orig_height          = 0u;
    uint32_t             aligned_width        = 0u;
    uint32_t             aligned_height       = 0u;
    uint32_t             patches_h            = 0u; /* aligned_height / patch_size */
    uint32_t             patches_w            = 0u; /* aligned_width  / patch_size */
    uint32_t             num_media_pad_tokens = 0u; /* (patches_h / merge) * (patches_w / merge) */
    uint64_t             sha256_lo            = 0ULL;
    uint64_t             sha256_hi            = 0ULL;
    std::vector<uint8_t> resized_rgb_hwc{};         /* Backing store for s16_image_ref_t */
    /* Patchified F32 tensor: [patches_h, patches_w, 3, patch_size, patch_size] normalized in [-1, 1] */
    std::vector<float>   patches_f32_chw{};

    s16_image_ref_t to_abi_ref(uint32_t media_token_offset) const noexcept {
        s16_image_ref_t r{};
        r.pixels_or_bytes      = resized_rgb_hwc.data();
        r.byte_len             = static_cast<uint64_t>(resized_rgb_hwc.size());
        r.content_sha256_lo    = sha256_lo;
        r.content_sha256_hi    = sha256_hi;
        r.width                = aligned_width;
        r.height               = aligned_height;
        r.temporal_frames      = 1u;
        r.media_token_offset   = media_token_offset;
        r.num_media_pad_tokens = num_media_pad_tokens;
        r.pixel_format         = 0u; /* 0 = RGB8_HWC */
        r.reserved_zero        = 0ULL;
        return r;
    }
};

/* Self-contained RFC 1950 Zlib / RFC 1951 Deflate decompressor */
bool inflate_zlib(
    const uint8_t* compressed,
    size_t compressed_len,
    std::vector<uint8_t>& out_raw,
    std::string* out_err = nullptr);

/* Parses `data:image/...;base64,...` URI into raw encoded image bytes */
bool parse_data_image_uri(
    std::string_view uri,
    std::vector<uint8_t>& out_bytes,
    std::string* out_mime = nullptr,
    std::string* out_err = nullptr);

/* Auto-detecting magic-byte decoder (PNG / BMP / PPM) */
bool decode_image_bytes(
    const uint8_t* data,
    size_t len,
    DecodedImage& out_img,
    std::string* out_err = nullptr);

/* Decodes either a `data:image/...;base64,...` URI or raw base64 image string */
bool decode_image_uri_or_base64(
    std::string_view uri_or_b64,
    DecodedImage& out_img,
    uint64_t* out_sha_lo = nullptr,
    uint64_t* out_sha_hi = nullptr,
    std::string* out_err = nullptr);

/* Catmull-Rom (a = -0.5) Bicubic Resampler */
DecodedImage resize_image_bicubic(
    const DecodedImage& src,
    uint32_t dst_width,
    uint32_t dst_height);

/* Resizes to `(patch_size * merge_kernel)` grid via bicubic interpolation and extracts
 * `14x14` MoonViT3d patches + `s16_image_ref_t` metadata */
bool prepare_image_for_moonvit(
    const DecodedImage& decoded,
    uint64_t sha256_lo,
    uint64_t sha256_hi,
    PreparedImage& out_prepared,
    const VisionPatchConfig& cfg = {},
    std::string* out_err = nullptr);

bool load_and_prepare_image(
    std::string_view uri_or_b64,
    PreparedImage& out_prepared,
    const VisionPatchConfig& cfg = {},
    std::string* out_err = nullptr);

/* Appends `<|media_begin|><|media_content|><|media_pad|>...(N)...<|media_end|>` segments */
void append_xtml_media_segments(
    uint32_t num_media_pad_tokens,
    const SpecialTokenConfig& specials,
    std::vector<EncodeSegment>& out_segments);

/* Lossless PNG encoder (RFC 2083 + RFC 1950/1951 + CRC32 + Adler32) for tests & diagnostics */
std::vector<uint8_t> encode_rgb_to_png(const DecodedImage& img);

} // namespace s16::front

#endif /* S16_FRONT_IMAGE_HPP_ */
