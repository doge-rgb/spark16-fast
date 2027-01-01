#ifndef S16_SAMPLING_HPP_
#define S16_SAMPLING_HPP_

#include <cmath>
#include <cstdint>
#include "s16_ctrl_wire.hpp"
#include "s16_types.hpp"

namespace s16 {

// Shared by target verification and proposal ranking. The stream is keyed
// by request and absolute prefix position, independent of the tree shape.
S16_HOST_DEVICE inline uint64_t dev_splitmix64_mix(uint64_t x) {
    x += 0x9E3779B97F4A7C15ULL;
    x = (x ^ (x >> 30u)) * 0xBF58476D1CE4E5B9ULL;
    x = (x ^ (x >> 27u)) * 0x94D049BB133111EBULL;
    return x ^ (x >> 31u);
}

S16_HOST_DEVICE inline uint64_t dev_derive_philox_step_seed(
    uint64_t philox_seed,
    uint64_t philox_step)
{
    return dev_splitmix64_mix(philox_seed) ^
           dev_splitmix64_mix(philox_step ^ 0xD1B54A32D192ED03ULL);
}

S16_HOST_DEVICE inline double dev_philox4x32_uniform_f64(
    uint64_t seed,
    uint64_t pos,
    uint32_t id,
    uint32_t domain)
{
    uint32_t k0 = static_cast<uint32_t>(seed);
    uint32_t k1 = static_cast<uint32_t>(seed >> 32u);
    uint32_t c0 = id;
    uint32_t c1 = static_cast<uint32_t>(pos);
    uint32_t c2 = static_cast<uint32_t>(pos >> 32u);
    uint32_t c3 = domain;

#if defined(__CUDA_ARCH__)
    #pragma unroll
#endif
    for (int r = 0; r < 10; ++r) {
        const uint64_t p0  = static_cast<uint64_t>(0xD2511F53u) * c0;
        const uint64_t p1  = static_cast<uint64_t>(0xCD9E8D57u) * c2;
        const uint32_t hi0 = static_cast<uint32_t>(p0 >> 32u);
        const uint32_t lo0 = static_cast<uint32_t>(p0);
        const uint32_t hi1 = static_cast<uint32_t>(p1 >> 32u);
        const uint32_t lo1 = static_cast<uint32_t>(p1);
        c0 = hi1 ^ c1 ^ k0;
        c1 = lo1;
        c2 = hi0 ^ c3 ^ k1;
        c3 = lo0;
        k0 += 0x9E3779B9u;
        k1 += 0xBB67AE85u;
    }
    const uint64_t bits52 =
        ((static_cast<uint64_t>(c0) << 20u) ^ (c1 & 0xFFFFFu)) & ((1ULL << 52u) - 1ULL);
    return (static_cast<double>(bits52) + 0.5) * (1.0 / 4503599627370496.0);
}

S16_HOST_DEVICE inline float dspark_rank_logit(
    const WireDsparkDraft& d, uint64_t position, uint32_t token, float logit, float local_max) {
    if (!(d.temperature > 1e-6f)) return logit;
    if (d.top_p < 1.0f && logit < local_max - 4.5f) return -INFINITY;
    const uint64_t key = dev_derive_philox_step_seed(d.philox_seed, d.philox_step);
    const double u = dev_philox4x32_uniform_f64(key, position, token, 0x53313647u);
    return static_cast<float>(logit - static_cast<double>(d.temperature) * log(-log(u)));
}

} // namespace s16
#endif
