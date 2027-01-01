#pragma once

#include <cmath>
#include <limits>
#include "s16_types.hpp"

namespace s16::test {

// CPU bounds for a single output channel. Accumulate in ascending router
// slot order, rounding each weighted W2 result to BF16 before the FP32 sum.
struct MoeChannel {
    float ref = 0.f, lo = 0.f, hi = 0.f;
    unsigned alternatives = 0;

    void add(float value, float weighted_magnitude) {
        // Allow FP32 rounding in the block additions and final multiply.
        // Nominal and perturbed values normally produce the same BF16 bits.
        const float err = 2.f * std::numeric_limits<float>::epsilon() *
                          (weighted_magnitude + std::fabs(value));
        const auto a = bf16_t::from_float(value - err);
        const auto b = bf16_t::from_float(value + err);
        if (a.bits != b.bits)
            alternatives += std::abs(int(a.bits) - int(b.bits));
        ref += bf16_t::from_float(value).to_float();
        lo += a.to_float();
        hi += b.to_float();
    }

    bool contains(float x) const {
        // A single midpoint admits only the two endpoints. Multiple
        // ambiguous terms or severe cancellation need the full interval.
        return std::isfinite(x) && (x == lo || x == hi ||
                                   (alternatives > 1u && x > lo && x < hi));
    }
};

} // namespace s16::test
