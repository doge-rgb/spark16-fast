#include "s16_ep16_repack.hpp"
#include "s16_types.hpp"

#include <array>
#include <cstdio>
#include <cstdlib>
#include <vector>

namespace {

using s16::ep16::Plane;
using s16::ep16::Scratch;
using s16::ep16::plane_bytes;
using s16::ep16::repack;
using s16::ep16::unpack;
using s16::SfAtom32x4;
using std::size_t;

constexpr size_t E = 56, D = 3584, I = 3072;
static_assert(plane_bytes(Plane::W13) == E * 2 * I * (D / 2));
static_assert(plane_bytes(Plane::W2) == E * D * (I / 2));
static_assert(plane_bytes(Plane::W13Scale) == E * SfAtom32x4::swizzled_size_bytes(2 * I, D / 32));
static_assert(plane_bytes(Plane::W2Scale) == E * SfAtom32x4::swizzled_size_bytes(D, I / 32));

void check(bool ok, const char* what) {
    if (!ok) {
        std::fprintf(stderr, "EP16 repack failed at %s\n", what);
        std::exit(1);
    }
}

// A reproducible byte at every source address avoids allocating a second
// plane. Mix high address bits too, so experts have different fingerprints.
constexpr std::uint8_t pattern(size_t index) {
    const auto value = (index ^ (index >> 13)) * 0x9e3779b97f4a7c15ULL;
    return static_cast<std::uint8_t>((value >> 56) ^ (value >> 27));
}

void verify_packed(const std::uint8_t* data, bool w13) {
    const size_t rows = w13 ? 2 * I : D;
    const size_t cols = w13 ? D / 2 : I / 2;
    const size_t src_rows = w13 ? I : D;
    const size_t src_cols = w13 ? D / 2 : I / 4;
    for (size_t e = 0; e < E; ++e) {
        for (size_t r = 0; r < rows; ++r) {
            for (size_t tp = 0; tp < 2; ++tp) {
                // W1 and W3 are row shards. W2 is sliced within each row.
                if (w13 && (r % I) / (I / 2) != tp) continue;
                const size_t src_row = w13 ? (r / I) * (I / 2) + r % (I / 2) : r;
                const size_t src = ((tp * E + e) * src_rows + src_row) * src_cols;
                const size_t dst = (e * rows + r) * cols + (w13 ? 0 : tp * src_cols);
                for (size_t c = 0; c < src_cols; ++c)
                    check(data[dst + c] == pattern(src + c), w13 ? "W1/W3 rows" : "W2 columns");
            }
        }
    }
}

void verify_scales(const std::uint8_t* data, bool w13) {
    const size_t rows = w13 ? 2 * I : D;
    const size_t kb = w13 ? D / 32 : I / 32;
    const size_t src_kb = w13 ? kb : kb / 2;
    const size_t dst_bytes = SfAtom32x4::swizzled_size_bytes(rows, kb);
    const size_t src_bytes = SfAtom32x4::swizzled_size_bytes(w13 ? I : D, src_kb);
    for (size_t e = 0; e < E; ++e) {
        for (size_t r = 0; r < rows; ++r) {
            for (size_t b = 0; b < kb; ++b) {
                const size_t tp = w13 ? (r % I) / (I / 2) : b / src_kb;
                const size_t src_row = w13 ? (r / I) * (I / 2) + r % (I / 2) : r;
                const size_t src = (tp * E + e) * src_bytes +
                    SfAtom32x4::swizzled_offset(src_row, b % src_kb, src_kb);
                const size_t dst = e * dst_bytes + SfAtom32x4::swizzled_offset(r, b, kb);
                check(data[dst] == pattern(src), w13 ? "W1/W3 SfAtom" : "W2 SfAtom");
            }
        }
    }
}

void test_plane(Plane p, Scratch& scratch) {
    const auto bytes = plane_bytes(p);
    std::vector<std::uint8_t> storage(bytes + 2, 0xa5u);
    auto* data = storage.data() + 1;
    for (size_t i = 0; i < bytes; ++i) data[i] = pattern(i);
    check(repack(p, data, bytes, scratch), "repack");
    check(storage.front() == 0xa5u && storage.back() == 0xa5u, "forward guard bytes");
    if (p == Plane::W13 || p == Plane::W2) verify_packed(data, p == Plane::W13);
    else verify_scales(data, p == Plane::W13Scale);
    check(unpack(p, data, bytes, scratch), "unpack");
    check(storage.front() == 0xa5u && storage.back() == 0xa5u, "inverse guard bytes");
    for (size_t i = 0; i < bytes; ++i) check(data[i] == pattern(i), "inverse byte order");
}

} // namespace

int main() {
    Scratch scratch{};
    std::array<std::uint8_t, 16> sentinel{};
    sentinel.fill(0x7cu);
    const auto initial = sentinel;
    const auto unknown = static_cast<Plane>(0xffu);
    check(plane_bytes(unknown) == 0 && !repack(unknown, sentinel.data(), 0, scratch), "unknown plane");
    for (Plane p : {Plane::W13, Plane::W13Scale, Plane::W2, Plane::W2Scale}) {
        const auto bytes = plane_bytes(p);
        check(!repack(p, nullptr, bytes, scratch), "null plane");
        check(!repack(p, &scratch, bytes, scratch), "overlapping scratch");
        check(!repack(p, sentinel.data(), bytes - 1, scratch), "short plane");
        check(!unpack(p, sentinel.data(), bytes + 1, scratch), "long plane");
        check(sentinel == initial, "invalid input modified bytes");
        test_plane(p, scratch);
    }
    std::puts("[PASS] EP16 packed W13, W2 and SfAtom planes match indexed references and invert exactly");
}
