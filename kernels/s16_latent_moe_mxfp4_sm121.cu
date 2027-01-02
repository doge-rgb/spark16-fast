#include "s16_kernels.cuh"

#if S16_CUDA_DEVICE_COMPILATION

namespace s16::kernels {

static_assert(sizeof(MoeRouterCsr1CtaSmem)        <= 101376, "GB10 sm_121a 99 KiB SMEM limit");
static_assert(sizeof(MoeRouterScoreMultiCtaSmem)  <= 101376, "GB10 sm_121a 99 KiB SMEM limit");
static_assert(sizeof(MoeLptMxfp4TileSmem)         <= 101376, "GB10 sm_121a 99 KiB SMEM limit");
static_assert(sizeof(DenseGemmTma2StageSmem)      <= 101376, "GB10 sm_121a 99 KiB SMEM limit");
static_assert(sizeof(Bf16Tc64x64SwizzleSmem)      <= 101376, "GB10 sm_121a 99 KiB SMEM limit");

/* ============================================================================
 * 1. Canonical FP32 sigmoid + noaux_tc Top-16 Router + Unbiased Renormalization
 *    + Expert-Major CSR + descending LPT work queues
 *
 * CRITICAL KIMI K3.1 PRO INVARIANTS:
 *   - num_experts = 896, top_k = 16 (NEVER 10!).
 *   - p[e] = sigmoid(dot_f32(h_in, gate_weight[e]))
 *   - Select Top-16 on (p[e] + e_score_correction_bias[e]) with strict
 *     descending score, ascending expert_id tie-break.
 *   - Sort chosen 16 experts by ascending expert_id for 0-ULP canonical combine.
 *   - Gather UNBIASED p[e] and renormalize: w[e] = p[e] / (sum p + 1e-20) * scale.
 *   - Use one CTA per token, fusing CSR/LPT for M = 1. Keep the serial
 *     selection path for single tokens with at most a warp of experts.
 * ============================================================================ */

struct Bf16x8F32 {
    float2 x, y, z, w;
};

__device__ __forceinline__ float2 widen_bf16x2(uint32_t word) {
    return make_float2(__uint_as_float(word << 16u), __uint_as_float(word & 0xffff0000u));
}

__device__ __forceinline__ Bf16x8F32 widen_bf16x8(uint4 v) {
    return {widen_bf16x2(v.x), widen_bf16x2(v.y), widen_bf16x2(v.z), widen_bf16x2(v.w)};
}

// Round the same eight terms in order for every tile size. The addition
// into the lane's running sum remains separate from this dot product.
__device__ __forceinline__ float dev_dot_bf16x8(const Bf16x8F32& a, const Bf16x8F32& w) {
    float s = __fmaf_rn(a.x.x, w.x.x, 0.0f);
    s = __fmaf_rn(a.x.y, w.x.y, s);
    s = __fmaf_rn(a.y.x, w.y.x, s);
    s = __fmaf_rn(a.y.y, w.y.y, s);
    s = __fmaf_rn(a.z.x, w.z.x, s);
    s = __fmaf_rn(a.z.y, w.z.y, s);
    s = __fmaf_rn(a.w.x, w.w.x, s);
    return __fmaf_rn(a.w.y, w.w.y, s);
}

__device__ __forceinline__ float dev_router_warp_dot_row(
    const bf16_t* x_row,
    const bf16_t* w_row,
    uint32_t hidden_size,
    uint32_t lane)
{
    float acc = 0.0f;
    if ((hidden_size & 7u) == 0u &&
        ((reinterpret_cast<uintptr_t>(x_row) | reinterpret_cast<uintptr_t>(w_row)) & 15ULL) == 0ULL) {
        const uint32_t k_u4  = hidden_size >> 3u;
        const uint4* x_u4    = reinterpret_cast<const uint4*>(x_row);
        const uint4* w_u4    = reinterpret_cast<const uint4*>(w_row);
        for (uint32_t idx = lane; idx < k_u4; idx += 32u) {
            acc += dev_dot_bf16x8(widen_bf16x8(__ldg(x_u4 + idx)), widen_bf16x8(__ldg(w_u4 + idx)));
        }
    } else {
        for (uint32_t k = lane; k < hidden_size; k += 32u) {
            acc += x_row[k].to_float() * w_row[k].to_float();
        }
    }
    return sm121::warp_sum_f32(acc);
}

__global__ void s16_moe_router_topk16_csr_1cta_kernel(
    const bf16_t* __restrict__ h_in,
    const bf16_t* __restrict__ gate_weight,
    const float* __restrict__ e_score_corr_bias,
    uint16_t* __restrict__ out_topk_ids,
    float* __restrict__ out_topk_weights,
    int32_t* __restrict__ out_expert_offsets,
    int32_t* __restrict__ out_expert_rows,
    int32_t* __restrict__ out_expert_kslots,
    float* __restrict__ out_expert_rweights,
    uint16_t* __restrict__ out_lpt_active_exps,
    uint32_t* __restrict__ out_num_active_exps,
    uint32_t num_tokens,
    uint32_t hidden_size,
    uint32_t num_experts,
    uint32_t top_k,
    MoeExpertRange experts,
    float routed_scaling_factor,
    uint32_t* __restrict__ work_counters)
{
    __shared__ MoeRouterCsr1CtaSmem smem;
    static_assert(sizeof(MoeRouterCsr1CtaSmem) <= 101376, "GB10 sm_121a 99 KiB SMEM limit");

    const uint32_t tid       = threadIdx.x; /* 256 threads = 8 warps */
    const uint32_t warp_id   = tid >> 5u;
    const uint32_t lane      = tid & 31u;
    const uint32_t num_warps = blockDim.x >> 5u;

    if (work_counters && tid < kMoeWorkWords) work_counters[tid] = 0u;
    for (uint32_t e = tid; e < S16_K31_NUM_EXPERTS; e += blockDim.x) {
        smem.expert_counts[e]  = 0u;
        smem.expert_cursors[e] = 0u;
    }
    if (tid < 4u) {
        smem.bucket_counts[tid] = 0u;
    }
    __syncthreads();

    for (uint32_t m = 0u; m < num_tokens; ++m) {
        const bf16_t* x_row = h_in + static_cast<size_t>(m) * hidden_size;

        for (uint32_t e = warp_id; e < num_experts; e += num_warps) {
            const bf16_t* w_row = gate_weight + static_cast<size_t>(e) * hidden_size;
            const float acc = dev_router_warp_dot_row(x_row, w_row, hidden_size, lane);
            if (lane == 0u) {
                const float p = 1.0f / (1.0f + expf(-acc));
                smem.probs[e]         = p;
                smem.biased_scores[e] = p + ((e_score_corr_bias != nullptr) ? e_score_corr_bias[e] : 0.0f);
            }
        }
        __syncthreads();

        if (tid == 0u) {
            uint16_t* chosen_ids = smem.chosen_ids;
            const uint32_t eff_k = min(top_k, S16_K31_NUM_EXPERTS_PER_TOKEN);

            for (uint32_t sel = 0u; sel < eff_k; ++sel) {
                float best_s    = -INFINITY;
                uint32_t best_e = 0u;
                for (uint32_t e = 0u; e < num_experts; ++e) {
                    const float s = smem.biased_scores[e];
                    if (s > best_s) {
                        best_s = s;
                        best_e = e;
                    }
                }
                chosen_ids[sel] = static_cast<uint16_t>(best_e);
                smem.biased_scores[best_e] = -INFINITY;
            }

            for (uint32_t i = 1u; i < eff_k; ++i) {
                const uint16_t key = chosen_ids[i];
                int j = static_cast<int>(i) - 1;
                while (j >= 0 && chosen_ids[j] > key) {
                    chosen_ids[j + 1] = chosen_ids[j];
                    --j;
                }
                chosen_ids[j + 1] = key;
            }

            float unbiased_sum = S16_K31_MOE_RENORM_EPS;
            for (uint32_t k = 0u; k < eff_k; ++k) {
                unbiased_sum += smem.probs[chosen_ids[k]];
            }
            const float inv_sum = routed_scaling_factor / unbiased_sum;

            uint16_t* dst_ids = out_topk_ids + static_cast<size_t>(m) * top_k;
            float* dst_w      = out_topk_weights + static_cast<size_t>(m) * top_k;
            for (uint32_t k = 0u; k < eff_k; ++k) {
                const uint16_t gid = chosen_ids[k];
                const float rw     = smem.probs[gid] * inv_sum;
                dst_ids[k] = gid;
                dst_w[k]   = rw;
                if (const auto lid = experts.local(gid); lid < experts.size()) {
                    smem.expert_counts[lid] += 1u;
                }
            }
        }
        __syncthreads();
    }

    if (tid == 0u) {
        uint32_t prefix = 0u;
        for (uint32_t lid = 0u; lid < experts.size(); ++lid) {
            smem.expert_offsets[lid] = prefix;
            smem.expert_cursors[lid] = prefix;
            out_expert_offsets[lid]  = static_cast<int32_t>(prefix);
            const uint32_t cnt = smem.expert_counts[lid];
            prefix += cnt;

            if (cnt > 0u) {
                const uint32_t bkt = (cnt >= 9u) ? 0u : (cnt >= 5u) ? 1u : (cnt >= 2u) ? 2u : 3u;
                const uint32_t pos = smem.bucket_counts[bkt]++;
                smem.bucket_lists[bkt][pos] = static_cast<uint16_t>(lid);
            }
        }
        smem.expert_offsets[experts.size()] = prefix;
        out_expert_offsets[experts.size()]  = static_cast<int32_t>(prefix);

        uint32_t active_total = 0u;
        for (uint32_t bkt = 0u; bkt < 4u; ++bkt) {
            const uint32_t bcnt = smem.bucket_counts[bkt];
            for (uint32_t i = 0u; i < bcnt; ++i) {
                out_lpt_active_exps[active_total++] = smem.bucket_lists[bkt][i];
            }
        }
        *out_num_active_exps = active_total;

        for (uint32_t m = 0u; m < num_tokens; ++m) {
            const uint16_t* ids = out_topk_ids + static_cast<size_t>(m) * top_k;
            const float* ws     = out_topk_weights + static_cast<size_t>(m) * top_k;
            for (uint32_t k = 0u; k < top_k; ++k) {
                const uint16_t gid = ids[k];
                if (const auto lid = experts.local(gid); lid < experts.size()) {
                    const uint32_t dst = smem.expert_cursors[lid]++;
                    out_expert_rows[dst]     = static_cast<int32_t>(m);
                    out_expert_kslots[dst]   = static_cast<int32_t>(k);
                    out_expert_rweights[dst] = ws[k];
                }
            }
        }
    }
}

struct RouterCsrOutput {
    int32_t* offsets;
    int32_t* rows;
    int32_t* kslots;
    float* rweights;
    uint16_t* active_exps;
    uint32_t* num_active_exps;
    MoeExpertRange experts;
};

// Preserve every bit of the FP32 ordering, treating both zeros as equal.
// The existing nonfinite clamp leaves key 0 free for missing/removed slots.
__device__ __forceinline__ uint32_t router_score_key(float score) {
    uint32_t bits = __float_as_uint(fmaxf(-3.402823466e38f, score));
    if (bits == 0x80000000u) bits = 0u;
    return (bits & 0x80000000u) ? ~bits : (bits | 0x80000000u);
}

__device__ __forceinline__ MoeRouterScoreMultiCtaSmem::Winner router_warp_best(
    uint32_t key, uint32_t id)
{
#if defined(__CUDA_ARCH__) && (__CUDA_ARCH__ >= 800)
    const uint32_t best = __reduce_max_sync(0xffffffffu, key);
    return {best, __reduce_min_sync(0xffffffffu, key == best ? id : 0xffffffffu)};
#else
    #pragma unroll
    for (int off = 16; off > 0; off >>= 1) {
        const uint32_t other = __shfl_xor_sync(0xffffffffu, key, off);
        const uint32_t other_id = __shfl_xor_sync(0xffffffffu, id, off);
        if (other > key || (other == key && other_id < id)) {
            key = other;
            id = other_id;
        }
    }
    return {key, id};
#endif
}

/* One CTA per token. In the model runner all rows are projected together
 * by the merged down+gate GEMM. The independent launcher can supply the
 * unprojected hidden rows when no merged projection is available. */
__global__ void s16_moe_router_topk16_score_multi_cta_kernel(
    const float* __restrict__ router_logits,
    const bf16_t* __restrict__ h_in,
    const bf16_t* __restrict__ gate_weight,
    const float* __restrict__ e_score_corr_bias,
    uint16_t* __restrict__ out_topk_ids,
    float* __restrict__ out_topk_weights,
    RouterCsrOutput csr,
    uint32_t num_tokens,
    uint32_t hidden_size,
    uint32_t num_experts,
    uint32_t top_k,
    float routed_scaling_factor,
    uint32_t* __restrict__ work_counters)
{
    __shared__ MoeRouterScoreMultiCtaSmem sm;

    const uint32_t m = blockIdx.x;
    if (m >= num_tokens) return;

    const uint32_t tid = threadIdx.x;
    const uint32_t warp = tid >> 5u;
    const uint32_t lane = tid & 31u;
    const uint32_t eff_k = min(top_k, S16_K31_NUM_EXPERTS_PER_TOKEN);
    if (num_tokens == 1u && work_counters && tid < kMoeWorkWords) work_counters[tid] = 0u;
    if (!router_logits) {
        const bf16_t* x = h_in + static_cast<size_t>(m) * hidden_size;
        for (uint32_t e = warp; e < num_experts; e += 8u) {
            const bf16_t* w = gate_weight + static_cast<size_t>(e) * hidden_size;
            const float acc = dev_router_warp_dot_row(x, w, hidden_size, lane);
            if (lane == 0u) sm.probs[e] = 1.0f / (1.0f + expf(-acc));
        }
        __syncthreads();
    }

    uint32_t keys[4] = {};
    #pragma unroll
    for (uint32_t i = 0u; i < 4u; ++i) {
        const uint32_t e = tid + i * kRouterThreads;
        if (e < num_experts) {
            float p;
            if (router_logits) {
                const float logit = router_logits[static_cast<size_t>(m) * num_experts + e];
                p = 1.0f / (1.0f + expf(-logit));
                sm.probs[e] = p;
            } else {
                p = sm.probs[e];
            }
            keys[i] = router_score_key(p + (e_score_corr_bias ? e_score_corr_bias[e] : 0.0f));
        }
    }

    uint32_t chosen = 0xffffffffu;
    for (uint32_t k = 0u; k < eff_k; ++k) {
        uint32_t best = keys[0], id = tid;
        #pragma unroll
        for (uint32_t i = 1u; i < 4u; ++i) {
            if (keys[i] > best) { // increasing ID wins ties by keeping the first
                best = keys[i];
                id = tid + i * kRouterThreads;
            }
        }
        const auto local = router_warp_best(best, id);
        if (lane == 0u) sm.warp_best[k & 1u][warp] = local;
        __syncthreads();
        // Each warp reduces the same eight entries. Alternate buffers so the
        // next round can start writing before all warps finish reading.
        const auto candidate = sm.warp_best[k & 1u][lane & 7u];
        const uint32_t winner = router_warp_best(candidate.key, candidate.id).id;
        if (tid == k) chosen = winner;
        #pragma unroll
        for (uint32_t i = 0u; i < 4u; ++i)
            if (winner == tid + i * kRouterThreads) keys[i] = 0u;
    }

    if (warp == 0u) {
        uint32_t pos = 0u;
        for (uint32_t k = 0u; k < eff_k; ++k)
            pos += __shfl_sync(0xffffffffu, chosen, k) < chosen;
        if (lane < eff_k) sm.ordered[pos] = static_cast<uint16_t>(chosen);
        __syncwarp();

        const uint32_t gid = lane < eff_k ? sm.ordered[lane] : 0xffffffffu;
        const float p = lane < eff_k ? sm.probs[gid] : 0.0f;
        // Preserve the original sequential FP32 addition in ascending ID order.
        float sum = S16_K31_MOE_RENORM_EPS;
        for (uint32_t k = 0u; k < eff_k; ++k) sum += __shfl_sync(0xffffffffu, p, k);
        const float weight = p * (routed_scaling_factor / sum);
        if (lane < eff_k) {
            const size_t dst = static_cast<size_t>(m) * top_k + lane;
            out_topk_ids[dst] = static_cast<uint16_t>(gid);
            out_topk_weights[dst] = weight;
        }
        // A single token has only singleton buckets, already sorted by ID.
        if (num_tokens == 1u && csr.offsets) {
            const uint32_t lid = csr.experts.local(gid);
            const uint32_t mask = __ballot_sync(0xffffffffu, lid < csr.experts.size());
            if (lane == 0u) *csr.num_active_exps = __popc(mask);
            if (lid < csr.experts.size()) {
                const uint32_t dst = __popc(mask & ((1u << lane) - 1u));
                csr.rows[dst] = 0;
                csr.kslots[dst] = static_cast<int32_t>(lane);
                csr.rweights[dst] = weight;
                csr.active_exps[dst] = static_cast<uint16_t>(lid);
            }
        }
    }
    if (num_tokens == 1u && csr.offsets) {
        __syncthreads();
        for (uint32_t lid = tid; lid <= csr.experts.size(); lid += kRouterThreads) {
            uint32_t count = 0u;
            for (uint32_t k = 0u; k < eff_k; ++k)
                count += csr.experts.local(sm.ordered[k]) < lid;
            csr.offsets[lid] = static_cast<int32_t>(count);
        }
    }
}

// Top-k selects distinct experts per token, so each bit uniquely names
// one routed row. A popcount below that bit gives a stable scatter index.
__device__ __forceinline__ uint32_t moe_warp_prefix(uint32_t x, uint32_t lane)
{
    #pragma unroll
    for (uint32_t step = 1u; step < 32u; step <<= 1u) {
        const uint32_t prev = __shfl_up_sync(0xffffffffu, x, step);
        if (lane >= step) x += prev;
    }
    return x;
}

// Build a single stable LPT list. Its prefix contains the experts that can
// amortize a 64-row weight sweep and its suffix uses 16/32-row tiles.
__global__ void s16_moe_router_build_csr_lpt_1cta_kernel(
    const uint16_t* __restrict__ topk_ids,
    const float* __restrict__ topk_weights,
    RouterCsrOutput csr,
    uint32_t num_tokens,
    uint32_t top_k,
    uint32_t* __restrict__ work_counters, bool compact_tiny)
{
    __shared__ MoeRouterParallelCsrSmem sm;
    const uint32_t tid = threadIdx.x;
    for (uint32_t e = tid; e < csr.experts.size(); e += blockDim.x) sm.counts[e] = 0u;
    __syncthreads();

    const size_t total_pairs = static_cast<size_t>(num_tokens) * top_k;
    if (compact_tiny && num_tokens <= 16u) {
        // At most 256 pairs, one per thread. All experts fit one M tile.
        static_assert(16u * S16_K31_NUM_EXPERTS_PER_TOKEN <= kRouterThreads);
        const uint32_t size = csr.experts.size(), lane = tid & 31u;
        const uint32_t lid = tid < total_pairs ? csr.experts.local(topk_ids[tid]) : UINT32_MAX;
        const uint32_t row = tid / top_k;
        if (lid < size) atomicAdd(&sm.counts[lid], 1u << row);
        if (work_counters && tid < kMoeWorkWords) work_counters[tid] = 0u;
        __syncthreads();

        // Scan pairs and active buckets together, one 16-bit field each.
        // Each warp owns 32 buckets. The first warp joins their totals.
        __shared__ uint32_t totals[kRouterCapacity / 32u];
        const uint32_t groups = (size + 31u) / 32u;
        for (uint32_t e = tid; e < groups * 32u; e += kRouterThreads) {
            const uint32_t n = e < size ? __popc(sm.counts[e]) : 0u;
            const uint32_t mask = __ballot_sync(0xffffffffu, n != 0u);
            const uint32_t sum = moe_warp_prefix(n, lane);
            sm.cursors[e] = (sum - n) | (__popc(mask & ((1u << lane) - 1u)) << 16u);
            if (lane == 31u) totals[e >> 5u] = sum | (__popc(mask) << 16u);
        }
        __syncthreads();
        if (tid < 32u) {
            const uint32_t v = tid < groups ? totals[tid] : 0u;
            const uint32_t sum = moe_warp_prefix(v, tid);
            totals[tid] = sum - v;
            if (tid == 31u) {
                csr.offsets[size] = sum & 0xffffu;
                *csr.num_active_exps = sum >> 16u;
            }
        }
        __syncthreads();
        for (uint32_t e = tid; e < size; e += kRouterThreads) {
            const uint32_t prefix = totals[e >> 5u] + sm.cursors[e];
            csr.offsets[e] = prefix & 0xffffu;
            if (sm.counts[e]) csr.active_exps[prefix >> 16u] = static_cast<uint16_t>(e);
        }
        if (lid < size) {
            const uint32_t first = (totals[lid >> 5u] + sm.cursors[lid]) & 0xffffu;
            const uint32_t dst = first + __popc(sm.counts[lid] & ((1u << row) - 1u));
            csr.rows[dst] = row;
            csr.kslots[dst] = tid % top_k;
            csr.rweights[dst] = topk_weights[tid];
        }
        return;
    }
    for (size_t idx = tid; idx < total_pairs; idx += blockDim.x) {
        const uint32_t lid = csr.experts.local(topk_ids[idx]);
        if (lid < csr.experts.size()) atomicAdd(&sm.counts[lid], 1u);
    }
    __syncthreads();

    // The first warp scans offsets and counts both queues. Other warps
    // rank local experts concurrently (56, 112, 448 or 896 counts on the model).
    if (tid < 32u) {
        uint32_t prefix = 0u, active = 0u, wide = 0u;
        for (uint32_t base = 0u; base < csr.experts.size(); base += 32u) {
            const uint32_t lid = base + tid;
            const uint32_t n = lid < csr.experts.size() ? sm.counts[lid] : 0u;
            active += __popc(__ballot_sync(0xffffffffu, n != 0u));
            wide += __popc(__ballot_sync(0xffffffffu, n >= kMoeWideMinRowsPerExpert));
            uint32_t scan = n;
            #pragma unroll
            for (uint32_t step = 1u; step < 32u; step <<= 1u) {
                const uint32_t prev = __shfl_up_sync(0xffffffffu, scan, step);
                if (tid >= step) scan += prev;
            }
            if (lid < csr.experts.size()) {
                const uint32_t offset = prefix + scan - n;
                sm.cursors[lid] = offset;
                csr.offsets[lid] = static_cast<int32_t>(offset);
            }
            prefix += __shfl_sync(0xffffffffu, scan, 31);
        }
        if (tid == 0u) {
            csr.offsets[csr.experts.size()] = static_cast<int32_t>(prefix);
            *csr.num_active_exps = active;
            if (work_counters) {
                #pragma unroll
                for (uint32_t i = 0u; i < kMoeWideCount; ++i) work_counters[i] = 0u;
                work_counters[kMoeWideCount] = wide;
            }
        }
    } else {
        for (uint32_t e = tid - 32u; e < csr.experts.size(); e += blockDim.x - 32u) {
            const uint32_t n = sm.counts[e];
            if (!n) continue;
            uint32_t rank = 0u;
            #pragma unroll 4
            for (uint32_t i = 0u; i < csr.experts.size(); ++i) {
                const uint32_t other = sm.counts[i];
                rank += other > n || (other == n && i < e);
            }
            csr.active_exps[rank] = static_cast<uint16_t>(e);
        }
    }
    __syncthreads();

    // CSR order within each expert is free. W2 writes to the original
    // (token, top-k slot), so the FP32 combine still sums in ascending ID order.
    for (size_t idx = tid; idx < total_pairs; idx += blockDim.x) {
        const uint32_t lid = csr.experts.local(topk_ids[idx]);
        if (lid >= csr.experts.size()) continue;
        const uint32_t dst = atomicAdd(&sm.cursors[lid], 1u);
        csr.rows[dst] = static_cast<int32_t>(idx / top_k);
        csr.kslots[dst] = static_cast<int32_t>(idx % top_k);
        csr.rweights[dst] = topk_weights[idx];
    }
}

/* ============================================================================
 * 2. Grouped MXFP8 x MXFP4 W13 + SiTU(4,25) + Quant
 *
 *   - 4 or 8 warps/CTA. The two halves of a CTA own the same two 64-byte
 *     stripes of a 128-byte MXFP4 cacheline at both output tile widths.
 *   - Loads ONLY m_valid active rows (zero wasted SMEM loads when m_cnt = 1..2!),
 *     overlaps L2::evict_first DRAM weight loads with SMEM activation loads,
 *     and skips ms = 1 when m_valid <= 16!
 * ============================================================================ */

// Exchange one bit of the lane index with one bit of the register index.
// The low lane keeps x and receives its partner's x in y, and conversely.
template <uint32_t Bit>
__device__ __forceinline__ void mma_lane_exchange(uint32_t& x, uint32_t& y, uint32_t lane)
{
    const bool high = (lane & Bit) != 0u;
    const uint32_t peer = __shfl_xor_sync(0xFFFFFFFFu, high ? x : y, Bit);
    if (high) x = peer;
    else      y = peer;
}

// Transpose one 128-channel weight block across its four lanes once.
// Each lane then owns all four K steps in the MMA fragment order.
__device__ __forceinline__ uint4 moe_mxfp4_transpose_b(uint4 v, uint32_t t)
{
    uint4 x = make_uint4(
        sm121::extract_mxfp4_k32_for_tid(v.x, v.y, v.z, v.w, 0u),
        sm121::extract_mxfp4_k32_for_tid(v.x, v.y, v.z, v.w, 1u),
        sm121::extract_mxfp4_k32_for_tid(v.x, v.y, v.z, v.w, 2u),
        sm121::extract_mxfp4_k32_for_tid(v.x, v.y, v.z, v.w, 3u));
    mma_lane_exchange<2u>(x.x, x.z, t);
    mma_lane_exchange<2u>(x.y, x.w, t);
    mma_lane_exchange<1u>(x.x, x.y, t);
    mma_lane_exchange<1u>(x.z, x.w, t);
    return x;
}

__device__ __forceinline__ uint32_t moe_mxfp4_step(uint4 x, uint32_t k)
{
    return k == 0u ? x.x : (k == 1u ? x.y : (k == 2u ? x.z : x.w));
}

__device__ __forceinline__ uint32_t shuffle_extract_mxfp4_lane_blk(
    const uint4& lane_u4,
    uint32_t g,
    uint32_t t,
    uint32_t ks)
{
    const int src_lane = static_cast<int>((g << 2u) | ks);
    const uint32_t wx = __shfl_sync(0xFFFFFFFFu, lane_u4.x, src_lane);
    const uint32_t wy = __shfl_sync(0xFFFFFFFFu, lane_u4.y, src_lane);
    const uint32_t wz = __shfl_sync(0xFFFFFFFFu, lane_u4.z, src_lane);
    const uint32_t ww = __shfl_sync(0xFFFFFFFFu, lane_u4.w, src_lane);
    return sm121::extract_mxfp4_k32_for_tid(wx, wy, wz, ww, t);
}

template <bool SfAtomOnly>
__device__ __forceinline__ uint32_t load_4scales_sfatom_or_hybrid(
    const ue8m0_t* sfatom_base,
    size_t padded_k_blocks,
    const uint8_t* hybrid_blob,
    const uint32_t* hybrid_offs,
    size_t global_row,
    size_t local_row_in_mat,
    uint32_t kb0)
{
    if (SfAtomOnly || sfatom_base != nullptr) {
        const size_t off = SfAtom32x4::swizzled_offset(local_row_in_mat, kb0, padded_k_blocks);
        return *reinterpret_cast<const uint32_t*>(sfatom_base + off);
    }
    if (hybrid_blob != nullptr && hybrid_offs != nullptr) {
        return sm121::read_4scales_hybrid_u32(hybrid_blob + hybrid_offs[global_row], kb0);
    }
    return 0x7F7F7F7Fu;
}

// Inactive MMA rows borrow an initialized row with the same 16-byte
// permutation. Their results are never stored. This also handles the
// common 1..4-row experts in larger verification batches.
__device__ __forceinline__ uint4 moe_fragment_rows(uint32_t g, uint32_t count)
{
    const uint32_t r = min(g, count - 1u);
    return make_uint4(r, g + 8u < count ? g + 8u : r, g + 16u < count ? g + 16u : r,
                      g + 24u < count ? g + 24u : r);
}

// A full 256-channel step has eight aligned UE8M0 scales. Pack short
// or unaligned tails in registers, without a dynamically indexed array.
template <bool FullK>
__device__ __forceinline__ uint64_t load_moe_activation_scales(
    const ue8m0_t* src, uint32_t count)
{
    if (FullK || (count == 8u && (reinterpret_cast<uintptr_t>(src) & 7u) == 0u))
        return *reinterpret_cast<const uint64_t*>(src);
    uint64_t packed = 0u;
    #pragma unroll
    for (uint32_t i = 0u; i < 8u; ++i) {
        const uint32_t scale = i < count ? src[i].bits : 0x7fu;
        packed |= static_cast<uint64_t>(scale) << (8u * i);
    }
    return packed;
}

// The first gridDim.x tasks are implicit. Publish the next ticket through
// an existing tile barrier, keeping the ticket live until all warps read it.
template <class Smem>
__device__ __forceinline__ void reserve_moe_task(uint32_t* counter, Smem& smem)
{
    if (threadIdx.x == 0u) smem.task_idx = gridDim.x + atomicAdd(counter, 1u);
}

// Normal launches read one CSR count. Callers with prebuilt LPT lists
// and legacy two-word tickets can still find the same cut in O(log E).
__device__ __forceinline__ uint32_t moe_wide_prefix(
    const uint32_t* count, const int32_t* offsets, const uint16_t* experts, uint32_t active)
{
    if (count) return *count;
    uint32_t lo = 0u, hi = active;
    while (lo < hi) {
        const uint32_t mid = (lo + hi) >> 1u;
        const uint32_t e = experts[mid];
        if (static_cast<uint32_t>(offsets[e + 1u] - offsets[e]) >= kMoeWideMinRowsPerExpert)
            lo = mid + 1u;
        else hi = mid;
    }
    return lo;
}

// W13 N16 must still compute one MXFP8 scale over 32 consecutive FP32
// values. Adjacent CTAs stride together through corresponding half-tiles.
// Each publishes its entire strided set once, using one bit per CTA pair
// in the CSR tickets. The second arrival quantizes both halves. Neither
// CTA waits for the other to be scheduled, even on a one-CTA resident SM.
__device__ __forceinline__ void moe_quantize_paired_w13(
    MoeLptTileSmem<16u, true>& smem, uint32_t* arrivals, const float* situ,
    const int32_t* offsets, const uint16_t* experts, uint32_t total_tasks,
    const int32_t* rows, const int32_t* slots, uint32_t top_k, uint32_t pair_stride,
    uint32_t tiles, uint32_t cols, fp8_e4m3_t* fp8, ue8m0_t* scales)
{
    const uint32_t pair = blockIdx.x / 2u;
    const uint32_t bit = 1u << (pair & 31u);
    __syncthreads();
    if (threadIdx.x == 0u) {
        uint32_t prev;
#ifdef __CUDA_ARCH__
        asm volatile("atom.acq_rel.gpu.global.xor.b32 %0, [%1], %2;"
                     : "=r"(prev) : "l"(arrivals + pair / 32u), "r"(bit) : "memory");
#else
        prev = arrivals[pair / 32u];
        arrivals[pair / 32u] ^= bit;
#endif
        smem.task_idx = prev & bit;
    }
    __syncthreads();
    if (!smem.task_idx) return;
    const uint32_t lane = threadIdx.x & 31u, warp = threadIdx.x >> 5u;
    for (uint32_t task = pair * 2u; task < total_tasks; task += gridDim.x) {
        const uint32_t e = experts[task / tiles];
        const uint32_t n = (task % tiles) * 16u;
        const uint32_t end = offsets[e + 1u];
        for (uint32_t p = offsets[e] + warp; p < end; p += 4u) {
            const size_t i = static_cast<size_t>(p) * cols + n + lane;
            uint8_t q, sc;
            const size_t slot = static_cast<size_t>(rows[p]) * top_k + slots[p];
            sm121::warp_quantize_block32_mxfp8(situ[slot * pair_stride + n + lane], q, sc);
            fp8[i] = sm121::dev_fp8_from_bits(q);
            if (!lane) scales[i / 32u] = sm121::dev_ue8m0_from_bits(sc);
        }
    }
}

// A singleton has the same A words in all sixteen MMA rows. Load them
// directly from L1 and keep two independent B panels in flight. W13 walks
// alternating K128 stripes, W2 walks all three K128 stripes in order.
template <bool W13>
__device__ __forceinline__ void moe_singleton_dot2(
    const fp8_e4m3_t* act, const ue8m0_t* scales,
    const uint4* w0, const uint4* w1, const ue8m0_t* sf,
    uint32_t n0, uint32_t n1, uint32_t blocks, uint32_t start,
    uint64_t policy, float4& x, float4& y)
{
    constexpr uint32_t step = W13 ? 8u : 4u;
    const uint32_t t = threadIdx.x & 3u;
    struct Stripe { uint4 lo, hi; };
    const auto load = [&](uint32_t b) {
        return Stripe{sm121::ld_global_u4_pol(w0 + b + t, policy),
                      sm121::ld_global_u4_pol(w1 + b + t, policy)};
    };
    Stripe current = load(start);
    Stripe next{};
    if (start + step < blocks) next = load(start + step);
    const auto* a = reinterpret_cast<const uint32_t*>(act) + t;
    const auto* s0 = sf + SfAtom32x4::swizzled_offset(n0, 0u, blocks);
    const auto* s1 = sf + SfAtom32x4::swizzled_offset(n1, 0u, blocks);
    for (uint32_t b = start; b < blocks; b += step) {
        const Stripe data = current;
        current = next;
        if (b + 2u * step < blocks) next = load(b + 2u * step);
        const uint32_t sa = __ldg(reinterpret_cast<const uint32_t*>(scales + b));
        const size_t off = (b / 4u) * SfAtom32x4::kAtomBytes;
        const uint32_t sx = __ldg(reinterpret_cast<const uint32_t*>(s0 + off));
        const uint32_t sy = __ldg(reinterpret_cast<const uint32_t*>(s1 + off));
        const auto bx = moe_mxfp4_transpose_b(data.lo, t);
        const auto by = moe_mxfp4_transpose_b(data.hi, t);
        const auto mma = [&]<uint16_t J>() {
            const uint32_t lo = __ldg(a + (b + J) * 8u);
            const uint32_t hi = __ldg(a + (b + J) * 8u + 4u);
            uint32_t b0, b1;
            sm121::expand_8fp4_to_mxf8f6f4_b(moe_mxfp4_step(bx, J), b0, b1);
            sm121::mma_m16n8k32_mxf8f4<J, J>(x.x, x.y, x.z, x.w,
                lo, lo, hi, hi, b0, b1, sa, sx);
            sm121::expand_8fp4_to_mxf8f6f4_b(moe_mxfp4_step(by, J), b0, b1);
            sm121::mma_m16n8k32_mxf8f4<J, J>(y.x, y.y, y.z, y.w,
                lo, lo, hi, hi, b0, b1, sa, sy);
        };
        mma.template operator()<0u>();
        mma.template operator()<1u>();
        mma.template operator()<2u>();
        mma.template operator()<3u>();
    }
}

template <bool FullK, bool Narrow, uint32_t Cols>
__global__ void s16_moe_lpt144_w13_situ_quant_kernel(
    const fp8_e4m3_t* __restrict__ z_in_fp8,
    const ue8m0_t* __restrict__ z_in_scales_rm,
    const int32_t* __restrict__ expert_offsets,
    const int32_t* __restrict__ expert_rows,
    const uint16_t* __restrict__ lpt_active_exps,
    const uint32_t* __restrict__ num_active_exps_ptr,
    const mxfp4_e2m1x2_t* __restrict__ w13_packed,
    const ue8m0_t* __restrict__ w13_sfatom,
    const uint8_t* __restrict__ w13_hybrid_blob,
    const uint32_t* __restrict__ w13_hybrid_offs,
    fp8_e4m3_t* __restrict__ out_inter_fp8,
    ue8m0_t* __restrict__ out_inter_scales_rm,
    float* __restrict__ pair_scratch,
    const int32_t* __restrict__ expert_kslots,
    uint32_t top_k,
    uint32_t* __restrict__ work_counter_w13,
    uint32_t latent_dim,
    uint32_t moe_inter_local,
    const uint32_t* __restrict__ wide_count,
    bool mixed, bool singleton)
{
    constexpr uint32_t kRows = Narrow ? 16u : MoeLptMxfp4TileSmem::kMTile;
    __shared__ MoeLptTileSmem<kRows, true> smem;
    static_assert(sizeof(smem) <= 101376, "GB10 sm_121a 99 KiB SMEM limit");

    const uint32_t active = *num_active_exps_ptr;
    const uint32_t begin = FullK && !Narrow && mixed
        ? moe_wide_prefix(wide_count, expert_offsets, lpt_active_exps, active) : 0u;
    const uint32_t num_active = active - begin;
    static_assert(Cols == 32u || (Cols == 16u && FullK && Narrow));
    constexpr uint32_t kNWarps = Cols / 8u;
    constexpr uint32_t kLoadRows = 2u * kNWarps * 32u / 16u;
    const uint32_t n_tiles_per_exp = (moe_inter_local + Cols - 1u) / Cols;
    const uint32_t total_tasks     = num_active * n_tiles_per_exp;
    if (blockIdx.x >= total_tasks) return;

    const uint32_t tid     = threadIdx.x;
    const uint32_t warp_id = tid >> 5u;
    const uint32_t lane    = tid & 31u;
    const uint32_t g       = lane >> 2u;
    const uint32_t t       = lane & 3u;
    const uint32_t sk_id   = warp_id / kNWarps;
    const uint32_t n_warp  = warp_id % kNWarps;

    const uint32_t k_blocks        = latent_dim >> 5u;
    const size_t padded_k_blocks   = sm121::dev_padded_k_blocks_4(k_blocks);
    const size_t sfatom_exp_stride = sm121::dev_sfatom_size_bytes(2u * moe_inter_local, k_blocks);
    const uint64_t evict_first     = sm121::l2_policy_evict_first();

    uint32_t singleton_bank = 0u;
    const bool steal = !Narrow && work_counter_w13 && total_tasks > gridDim.x && k_blocks != 0u;
    for (uint32_t task = blockIdx.x; task < total_tasks; task = steal ? smem.task_idx : task + gridDim.x) {
        const uint32_t ei     = task / n_tiles_per_exp;
        const uint32_t n_tile = (task - ei * n_tiles_per_exp) * Cols;
        const uint32_t lid    = lpt_active_exps[begin + ei];

        const int32_t p0    = expert_offsets[lid];
        const int32_t p1    = expert_offsets[lid + 1u];
        const int32_t m_cnt = p1 - p0;
        if (m_cnt <= 0) {
            if (steal) {
                __syncthreads();
                reserve_moe_task(work_counter_w13, smem);
                __syncthreads();
            }
            continue;
        }

        const uint32_t g_n     = n_tile + n_warp * 8u + g;
        const bool n_valid     = FullK || g_n < moe_inter_local;
        const size_t w1_row    = static_cast<size_t>(lid) * (2u * moe_inter_local) + (n_valid ? g_n : 0u);
        const size_t w3_row    = w1_row + moe_inter_local;
        const uint4* w1_u4_ptr = reinterpret_cast<const uint4*>(
            reinterpret_cast<const uint8_t*>(w13_packed) + w1_row * (latent_dim >> 1u));
        const uint4* w3_u4_ptr = reinterpret_cast<const uint4*>(
            reinterpret_cast<const uint8_t*>(w13_packed) + w3_row * (latent_dim >> 1u));
        const ue8m0_t* exp_sf  = (FullK || w13_sfatom) ? w13_sfatom + lid * sfatom_exp_stride : nullptr;

        if constexpr (FullK && Cols == 32u) {
            // Consecutive singleton tasks alternate the split scratch. The
            // next CTA barrier fences warp zero before a bank can be reused.
            __shared__ float4 partial[2][2][16];
            static_assert(sizeof(smem) + sizeof(partial) <= 49152u);
            if (singleton && m_cnt == 1 && (Narrow || moe_inter_local == ep1::kWidth)) {
                const size_t rid = expert_rows[p0];
                float4 gate{}, up{};
                moe_singleton_dot2<true>(z_in_fp8 + rid * latent_dim, z_in_scales_rm + rid * k_blocks,
                    w1_u4_ptr, w3_u4_ptr, exp_sf, g_n, moe_inter_local + g_n,
                    k_blocks, sk_id * 4u, evict_first, gate, up);
                auto& sums = partial[singleton_bank];
                singleton_bank ^= 1u;
                if (g == 0u)
                    sums[sk_id][n_warp * 4u + t] = make_float4(gate.x, gate.y, up.x, up.y);
                __syncthreads();
                if (warp_id == 0u) {
                    const auto a = sums[0][lane >> 1u], b = sums[1][lane >> 1u];
                    const float val = (lane & 1u) ? sm121::situ_f32(a.y + b.y, a.w + b.w)
                                                  : sm121::situ_f32(a.x + b.x, a.z + b.z);
                    uint8_t q, sc;
                    sm121::warp_quantize_block32_mxfp8(val, q, sc);
                    const size_t i = static_cast<size_t>(p0) * moe_inter_local + n_tile;
                    out_inter_fp8[i + lane] = sm121::dev_fp8_from_bits(q);
                    if (!lane) out_inter_scales_rm[i / 32u] = sm121::dev_ue8m0_from_bits(sc);
                }
                if (steal) {
                    // The split barrier above retired all readers of the old ticket.
                    reserve_moe_task(work_counter_w13, smem);
                    __syncthreads();
                }
                continue;
            }
        }

        for (int32_t m_off = 0; m_off < m_cnt; m_off += static_cast<int32_t>(kRows)) {
            const uint32_t remaining = static_cast<uint32_t>(m_cnt - m_off);
            const uint32_t m_valid = min(kRows, remaining);
            const bool wide = !Narrow && m_valid > 16u;
            // Each loader visits at most two rows. Keep CSR indices in registers.
            const int32_t* rows = expert_rows + p0 + m_off;
            const uint32_t r = tid >> 4u;
            const int32_t rid0 = r < m_valid ? rows[r] : -1;
            const int32_t rid1 = r + kLoadRows < m_valid ? rows[r + kLoadRows] : -1;
            const int32_t scale_rid = tid < m_valid ? rows[tid] : -1;
            const auto frag = moe_fragment_rows(g, m_valid);

            float gate0_0 = 0.0f, gate1_0 = 0.0f, gate2_0 = 0.0f, gate3_0 = 0.0f;
            float gate0_1 = 0.0f, gate1_1 = 0.0f, gate2_1 = 0.0f, gate3_1 = 0.0f;
            float up0_0   = 0.0f, up1_0   = 0.0f, up2_0   = 0.0f, up3_0   = 0.0f;
            float up0_1   = 0.0f, up1_1   = 0.0f, up2_1   = 0.0f, up3_1   = 0.0f;

            // In the aligned path each lane owns one packed K32
            // block. Keep the next stripe in flight through this MMA.
            uint4 next1{};
            uint4 next3{};
            if (FullK && k_blocks) {
                next1 = sm121::ld_global_u4_pol(w1_u4_ptr + sk_id * 4u + t, evict_first);
                next3 = sm121::ld_global_u4_pol(w3_u4_ptr + sk_id * 4u + t, evict_first);
            }
            for (uint32_t kb0 = 0u; kb0 < k_blocks; kb0 += 8u) {
                const uint32_t bank = wide ? 0u : (kb0 & 8u) * 2u;
                auto* act = smem.sm_act_fp8 + bank;
                auto* sfa = smem.sm_act_sfa + bank;
                /* 1. Issue 128B full-cacheline L2::evict_first weight loads first. */
                const uint32_t kb_w = kb0 + sk_id * 4u;
                uint4 w1_u4 = make_uint4(0u, 0u, 0u, 0u);
                uint4 w3_u4 = make_uint4(0u, 0u, 0u, 0u);
                uint32_t s1_pk = 0x7F7F7F7Fu;
                uint32_t s3_pk = 0x7F7F7F7Fu;
                if (FullK || (n_valid && kb_w < k_blocks)) {
                    if constexpr (FullK) {
                        w1_u4 = next1;
                        w3_u4 = next3;
                        if (kb0 + 8u < k_blocks) {
                            next1 = sm121::ld_global_u4_pol(w1_u4_ptr + kb_w + 8u + t, evict_first);
                            next3 = sm121::ld_global_u4_pol(w3_u4_ptr + kb_w + 8u + t, evict_first);
                        }
                    } else if (kb_w + t < k_blocks) {
                        w1_u4 = sm121::ld_global_u4_pol(w1_u4_ptr + kb_w + t, evict_first);
                        w3_u4 = sm121::ld_global_u4_pol(w3_u4_ptr + kb_w + t, evict_first);
                    }
                    s1_pk = load_4scales_sfatom_or_hybrid<FullK>(
                        exp_sf, padded_k_blocks, w13_hybrid_blob, w13_hybrid_offs,
                        w1_row, g_n, kb_w);
                    s3_pk = load_4scales_sfatom_or_hybrid<FullK>(
                        exp_sf, padded_k_blocks, w13_hybrid_blob, w13_hybrid_offs,
                        w3_row, moe_inter_local + g_n, kb_w);
                }

                /* 2. Coalesced load of ONLY [m_valid, 256] MXFP8 activations + [m_valid, 8] scales! */
                const uint32_t rem_kb8 = FullK ? 8u : min(8u, k_blocks - kb0);
                #pragma unroll
                for (uint32_t base = 0u; base < kRows; base += kLoadRows) {
                    const uint32_t mr  = base + r;
                    if (mr >= m_valid) continue;
                    const uint32_t c16 = tid & 15u;
                    const int32_t rid  = base == 0u ? rid0 : rid1;
                    uint4 val = make_uint4(0u, 0u, 0u, 0u);
                    if (rid >= 0 && (FullK || (kb0 * 32u + c16 * 16u) < latent_dim)) {
                        const uint4* src = reinterpret_cast<const uint4*>(
                            reinterpret_cast<const uint8_t*>(z_in_fp8) +
                            static_cast<size_t>(rid) * latent_dim + kb0 * 32u);
                        val = __ldg(src + c16);
                    }
                    // Permute 16-byte chunks so the eight MMA rows hit disjoint banks.
                    reinterpret_cast<uint4*>(act[mr])[c16 ^ (mr & 7u)] = val;
                }
                if (tid < m_valid) {
                    const int32_t rid = scale_rid;
                    uint64_t sv = 0x7F7F7F7F7F7F7F7FULL;
                    if (rid >= 0) {
                        const ue8m0_t* sptr = z_in_scales_rm + static_cast<size_t>(rid) * k_blocks + kb0;
                        sv = load_moe_activation_scales<FullK>(sptr, rem_kb8);
                    }
                    *reinterpret_cast<uint64_t*>(sfa[tid]) = sv;
                }
                if constexpr (FullK) {
                    w1_u4 = moe_mxfp4_transpose_b(w1_u4, t);
                    w3_u4 = moe_mxfp4_transpose_b(w3_u4, t);
                }
                __syncthreads();

                const uint32_t rem_w = (kb_w < k_blocks) ? min(4u, k_blocks - kb_w) : 0u;
                const uint32_t b_off = sk_id * 4u;
                const uint32_t sr = (t & 1u) ? frag.y : frag.x;
                const uint32_t sr_hi = (t & 1u) ? frag.w : frag.z;
                const uint32_t sfa_0 = *reinterpret_cast<const uint32_t*>(&sfa[sr][b_off]);
                const uint32_t sfa_1 = wide ? *reinterpret_cast<const uint32_t*>(&sfa[sr_hi][b_off]) : 0u;
                #pragma unroll
                for (uint32_t ks = 0u; ks < 4u; ++ks) {
                    if (FullK || ks < rem_w) {
                        const uint32_t p1_nib = FullK ? moe_mxfp4_step(w1_u4, ks)
                            : shuffle_extract_mxfp4_lane_blk(w1_u4, g, t, ks);
                        const uint32_t p3_nib = FullK ? moe_mxfp4_step(w3_u4, ks)
                            : shuffle_extract_mxfp4_lane_blk(w3_u4, g, t, ks);
                        uint32_t w1_b0 = 0u, w1_b1 = 0u, w3_b0 = 0u, w3_b1 = 0u;
                        sm121::expand_8fp4_to_mxf8f6f4_b(p1_nib, w1_b0, w1_b1);
                        sm121::expand_8fp4_to_mxf8f6f4_b(p3_nib, w3_b0, w3_b1);

                        const uint32_t a_col  = (b_off + ks) * 32u;
                        const uint32_t a_lo = (a_col + t * 4u) ^ (frag.x << 4u);
                        const uint32_t a_hi = a_lo ^ 16u;
                        const uint32_t a0_0   = *reinterpret_cast<const uint32_t*>(&act[frag.x][a_lo]);
                        const uint32_t a1_0   = *reinterpret_cast<const uint32_t*>(&act[frag.y][a_lo]);
                        const uint32_t a2_0   = *reinterpret_cast<const uint32_t*>(&act[frag.x][a_hi]);
                        const uint32_t a3_0   = *reinterpret_cast<const uint32_t*>(&act[frag.y][a_hi]);

                        if (ks == 0u) {
                            sm121::mma_m16n8k32_mxf8f4<0u, 0u>(gate0_0, gate1_0, gate2_0, gate3_0, a0_0, a1_0, a2_0, a3_0, w1_b0, w1_b1, sfa_0, s1_pk);
                            sm121::mma_m16n8k32_mxf8f4<0u, 0u>(up0_0,   up1_0,   up2_0,   up3_0,   a0_0, a1_0, a2_0, a3_0, w3_b0, w3_b1, sfa_0, s3_pk);
                        } else if (ks == 1u) {
                            sm121::mma_m16n8k32_mxf8f4<1u, 1u>(gate0_0, gate1_0, gate2_0, gate3_0, a0_0, a1_0, a2_0, a3_0, w1_b0, w1_b1, sfa_0, s1_pk);
                            sm121::mma_m16n8k32_mxf8f4<1u, 1u>(up0_0,   up1_0,   up2_0,   up3_0,   a0_0, a1_0, a2_0, a3_0, w3_b0, w3_b1, sfa_0, s3_pk);
                        } else if (ks == 2u) {
                            sm121::mma_m16n8k32_mxf8f4<2u, 2u>(gate0_0, gate1_0, gate2_0, gate3_0, a0_0, a1_0, a2_0, a3_0, w1_b0, w1_b1, sfa_0, s1_pk);
                            sm121::mma_m16n8k32_mxf8f4<2u, 2u>(up0_0,   up1_0,   up2_0,   up3_0,   a0_0, a1_0, a2_0, a3_0, w3_b0, w3_b1, sfa_0, s3_pk);
                        } else {
                            sm121::mma_m16n8k32_mxf8f4<3u, 3u>(gate0_0, gate1_0, gate2_0, gate3_0, a0_0, a1_0, a2_0, a3_0, w1_b0, w1_b1, sfa_0, s1_pk);
                            sm121::mma_m16n8k32_mxf8f4<3u, 3u>(up0_0,   up1_0,   up2_0,   up3_0,   a0_0, a1_0, a2_0, a3_0, w3_b0, w3_b1, sfa_0, s3_pk);
                        }

                        if (wide) {
                            const uint32_t a0_1  = *reinterpret_cast<const uint32_t*>(&act[frag.z][a_lo]);
                            const uint32_t a1_1  = *reinterpret_cast<const uint32_t*>(&act[frag.w][a_lo]);
                            const uint32_t a2_1  = *reinterpret_cast<const uint32_t*>(&act[frag.z][a_hi]);
                            const uint32_t a3_1  = *reinterpret_cast<const uint32_t*>(&act[frag.w][a_hi]);

                            if (ks == 0u) {
                                sm121::mma_m16n8k32_mxf8f4<0u, 0u>(gate0_1, gate1_1, gate2_1, gate3_1, a0_1, a1_1, a2_1, a3_1, w1_b0, w1_b1, sfa_1, s1_pk);
                                sm121::mma_m16n8k32_mxf8f4<0u, 0u>(up0_1,   up1_1,   up2_1,   up3_1,   a0_1, a1_1, a2_1, a3_1, w3_b0, w3_b1, sfa_1, s3_pk);
                            } else if (ks == 1u) {
                                sm121::mma_m16n8k32_mxf8f4<1u, 1u>(gate0_1, gate1_1, gate2_1, gate3_1, a0_1, a1_1, a2_1, a3_1, w1_b0, w1_b1, sfa_1, s1_pk);
                                sm121::mma_m16n8k32_mxf8f4<1u, 1u>(up0_1,   up1_1,   up2_1,   up3_1,   a0_1, a1_1, a2_1, a3_1, w3_b0, w3_b1, sfa_1, s3_pk);
                            } else if (ks == 2u) {
                                sm121::mma_m16n8k32_mxf8f4<2u, 2u>(gate0_1, gate1_1, gate2_1, gate3_1, a0_1, a1_1, a2_1, a3_1, w1_b0, w1_b1, sfa_1, s1_pk);
                                sm121::mma_m16n8k32_mxf8f4<2u, 2u>(up0_1,   up1_1,   up2_1,   up3_1,   a0_1, a1_1, a2_1, a3_1, w3_b0, w3_b1, sfa_1, s3_pk);
                            } else {
                                sm121::mma_m16n8k32_mxf8f4<3u, 3u>(gate0_1, gate1_1, gate2_1, gate3_1, a0_1, a1_1, a2_1, a3_1, w1_b0, w1_b1, sfa_1, s1_pk);
                                sm121::mma_m16n8k32_mxf8f4<3u, 3u>(up0_1,   up1_1,   up2_1,   up3_1,   a0_1, a1_1, a2_1, a3_1, w3_b0, w3_b1, sfa_1, s3_pk);
                            }
                        }
                    }
                }
                // The next pre-MMA barrier fences reuse of the alternate
                // bank. Only a wide tile overwrites the current bank.
                if (wide && kb0 + 8u < k_blocks) __syncthreads();
            }

            /* Reduce 2-way Intra-CTA K-split (sk_id=1 -> SMEM, sk_id=0 adds & runs SiTU(4.0, 25.0)!) */
            // Swizzle 8-column groups to spread the split-K pairs across
            // banks. The quantizing warp undoes this permutation below.
            const uint32_t c0_loc = (n_warp ^ (g & 3u)) * 8u + 2u * t;
            const uint32_t c1_loc = c0_loc + 1u;
            if (steal && remaining <= kRows) reserve_moe_task(work_counter_w13, smem);
            if (sk_id == 1u && g < m_valid) {
                smem.sm_epi_situ[g][c0_loc]      = gate0_0;
                smem.sm_epi_situ[g][c1_loc]      = gate1_0;
                smem.sm_epi_up[g][c0_loc]        = up0_0;
                smem.sm_epi_up[g][c1_loc]        = up1_0;
                if (g + 8u < m_valid) {
                    smem.sm_epi_situ[g + 8u][c0_loc] = gate2_0;
                    smem.sm_epi_situ[g + 8u][c1_loc] = gate3_0;
                    smem.sm_epi_up[g + 8u][c0_loc]   = up2_0;
                    smem.sm_epi_up[g + 8u][c1_loc]   = up3_0;
                }
                if (wide) {
                    smem.sm_epi_situ[16u + g][c0_loc] = gate0_1;
                    smem.sm_epi_situ[16u + g][c1_loc] = gate1_1;
                    smem.sm_epi_situ[24u + g][c0_loc] = gate2_1;
                    smem.sm_epi_situ[24u + g][c1_loc] = gate3_1;
                    smem.sm_epi_up[16u + g][c0_loc]   = up0_1;
                    smem.sm_epi_up[16u + g][c1_loc]   = up1_1;
                    smem.sm_epi_up[24u + g][c0_loc]   = up2_1;
                    smem.sm_epi_up[24u + g][c1_loc]   = up3_1;
                }
            }
            __syncthreads();

            if constexpr (Cols == 16u) {
                if (sk_id == 0u && g < m_valid) {
                    const uint32_t col = n_tile + n_warp * 8u + 2u * t;
                    const auto store = [&](uint32_t row, float g0, float g1, float u0, float u1) {
                        const uint32_t p = p0 + m_off + row;
                        const size_t slot = static_cast<size_t>(expert_rows[p]) * top_k + expert_kslots[p];
                        const size_t i = slot * (latent_dim / 2u) + col;
                        const float x = sm121::situ_f32(g0 + smem.sm_epi_situ[row][c0_loc],
                                                        u0 + smem.sm_epi_up[row][c0_loc]);
                        const float y = sm121::situ_f32(g1 + smem.sm_epi_situ[row][c1_loc],
                                                        u1 + smem.sm_epi_up[row][c1_loc]);
                        *reinterpret_cast<float2*>(pair_scratch + i) = make_float2(x, y);
                    };
                    store(g, gate0_0, gate1_0, up0_0, up1_0);
                    if (g + 8u < m_valid) store(g + 8u, gate2_0, gate3_0, up2_0, up3_0);
                }
                continue;
            }
            if (sk_id == 0u && g < m_valid) {
                const uint32_t col = n_tile + n_warp * 8u + 2u * t;
                const bool ok0 = FullK || col < moe_inter_local;
                const bool ok1 = FullK || col + 1u < moe_inter_local;
                smem.sm_epi_situ[g][c0_loc]      = ok0 ? sm121::situ_f32(gate0_0 + smem.sm_epi_situ[g][c0_loc],      up0_0 + smem.sm_epi_up[g][c0_loc])      : 0.0f;
                smem.sm_epi_situ[g][c1_loc]      = ok1 ? sm121::situ_f32(gate1_0 + smem.sm_epi_situ[g][c1_loc],      up1_0 + smem.sm_epi_up[g][c1_loc])      : 0.0f;
                if (g + 8u < m_valid) {
                    smem.sm_epi_situ[g + 8u][c0_loc] = ok0 ? sm121::situ_f32(gate2_0 + smem.sm_epi_situ[g + 8u][c0_loc], up2_0 + smem.sm_epi_up[g + 8u][c0_loc]) : 0.0f;
                    smem.sm_epi_situ[g + 8u][c1_loc] = ok1 ? sm121::situ_f32(gate3_0 + smem.sm_epi_situ[g + 8u][c1_loc], up3_0 + smem.sm_epi_up[g + 8u][c1_loc]) : 0.0f;
                }
                if (wide) {
                    smem.sm_epi_situ[16u + g][c0_loc] = ok0 ? sm121::situ_f32(gate0_1 + smem.sm_epi_situ[16u + g][c0_loc], up0_1 + smem.sm_epi_up[16u + g][c0_loc]) : 0.0f;
                    smem.sm_epi_situ[16u + g][c1_loc] = ok1 ? sm121::situ_f32(gate1_1 + smem.sm_epi_situ[16u + g][c1_loc], up1_1 + smem.sm_epi_up[16u + g][c1_loc]) : 0.0f;
                    smem.sm_epi_situ[24u + g][c0_loc] = ok0 ? sm121::situ_f32(gate2_1 + smem.sm_epi_situ[24u + g][c0_loc], up2_1 + smem.sm_epi_up[24u + g][c0_loc]) : 0.0f;
                    smem.sm_epi_situ[24u + g][c1_loc] = ok1 ? sm121::situ_f32(gate3_1 + smem.sm_epi_situ[24u + g][c1_loc], up3_1 + smem.sm_epi_up[24u + g][c1_loc]) : 0.0f;
                }
            }
            __syncthreads();

            /* 8 warps cooperatively quantize the m_valid x 32-element SiTU block to MXFP8 */
            const uint32_t inter_k_blocks = moe_inter_local >> 5u;
            const uint32_t out_kb = n_tile >> 5u;
            for (uint32_t mr = warp_id; mr < m_valid; mr += 8u) {
                const float val = smem.sm_epi_situ[mr][lane ^ ((mr & 3u) << 3u)];
                uint8_t q_e4  = 0u;
                uint8_t sc_u8 = 0x7Fu;
                sm121::warp_quantize_block32_mxfp8(val, q_e4, sc_u8);
                const size_t csr_row = static_cast<size_t>(p0 + m_off) + mr;
                if (FullK || (n_tile + lane) < moe_inter_local) {
                    out_inter_fp8[csr_row * moe_inter_local + n_tile + lane] =
                        sm121::dev_fp8_from_bits(q_e4);
                }
                if (lane == 0u && (FullK || out_kb < inter_k_blocks)) {
                    out_inter_scales_rm[csr_row * inter_k_blocks + out_kb] =
                        sm121::dev_ue8m0_from_bits(sc_u8);
                }
            }
            // The first K barrier of the next tile precedes any epilogue reuse.
            if (k_blocks == 0u) __syncthreads();
        }
    }
    if constexpr (Cols == 16u) {
        moe_quantize_paired_w13(smem, work_counter_w13, pair_scratch, expert_offsets, lpt_active_exps,
                                total_tasks, expert_rows, expert_kslots, top_k, latent_dim / 2u,
                                n_tiles_per_exp, moe_inter_local, out_inter_fp8, out_inter_scales_rm);
    }
}

/* ============================================================================
 * 3. Grouped MXFP8 x MXFP4 W2 Kernel
 *    - Full K=384 tiles use 8 N-warps and accumulate all 12 K32 blocks in order.
 *    - Other layouts use 16 or 32 columns per CTA and two K partitions.
 *    - Supports InlineW2ScaleDesc, SfAtom32x4, and Hybrid 1b/2b/raw row scales!
 * ============================================================================ */

template <bool SfAtomOnly = false>
__device__ __forceinline__ uint32_t load_w2_4scales(
    const InlineW2ScaleDesc* inline_descs,
    const ue8m0_t* sfatom_base,
    size_t padded_k_blocks,
    const uint8_t* hybrid_blob,
    const uint32_t* hybrid_offs,
    size_t global_row,
    size_t local_row_in_mat,
    uint32_t kb0)
{
    if (!SfAtomOnly && inline_descs != nullptr) {
        const uint32_t desc_word = inline_descs[global_row].word;
        if (sm121::dev_inline_w2_is_inline(desc_word)) {
            return sm121::dev_inline_w2_unpack_4scales(desc_word, kb0);
        }
    }
    return load_4scales_sfatom_or_hybrid<SfAtomOnly>(
        sfatom_base, padded_k_blocks, hybrid_blob, hybrid_offs,
        global_row, local_row_in_mat, kb0);
}

__device__ __forceinline__ uint32_t combine_bf16_pair(float lo, float hi) {
    return bf16_t::from_float(lo).bits | (uint32_t(bf16_t::from_float(hi).bits) << 16u);
}

template <bool FullK, class Smem>
__device__ __forceinline__ void store_moe_w2_pair(
    const Smem& smem, bf16_t* out, uint32_t top_k, uint32_t latent_dim,
    uint32_t row, uint32_t col, uint32_t shared_col, float lo, float hi)
{
    const size_t slot = static_cast<size_t>(smem.sm_token_rows[row]) * top_k + smem.sm_topk_slots[row];
    bf16_t* dst = out + slot * latent_dim;
    const float weight = smem.sm_weights[row];
    lo = (lo + smem.sm_epi_situ[row][shared_col]) * weight;
    hi = (hi + smem.sm_epi_situ[row][shared_col + 1u]) * weight;
    if constexpr (FullK) {
        *reinterpret_cast<uint32_t*>(dst + col) = combine_bf16_pair(lo, hi);
    } else {
        if (col < latent_dim) dst[col] = bf16_t::from_float(lo);
        if (col + 1u < latent_dim) dst[col + 1u] = bf16_t::from_float(hi);
    }
}

template <bool FullK, bool Narrow, uint32_t Cols>
__global__ void s16_moe_lpt144_w2_mxfp4_kernel(
    const fp8_e4m3_t* __restrict__ inter_fp8,
    const ue8m0_t* __restrict__ inter_scales_rm,
    const int32_t* __restrict__ expert_offsets,
    const int32_t* __restrict__ expert_rows,
    const int32_t* __restrict__ expert_kslots,
    const float* __restrict__ expert_rweights,
    const uint16_t* __restrict__ lpt_active_exps,
    const uint32_t* __restrict__ num_active_exps_ptr,
    const mxfp4_e2m1x2_t* __restrict__ w2_packed,
    const ue8m0_t* __restrict__ w2_sfatom,
    const uint8_t* __restrict__ w2_hybrid_blob,
    const uint32_t* __restrict__ w2_hybrid_offs,
    const InlineW2ScaleDesc* __restrict__ w2_inline_descs,
    bf16_t* __restrict__ out_pair_bf16, /* [M, top_k, latent_dim] */
    uint32_t* __restrict__ work_counter_w2,
    uint32_t top_k,
    uint32_t latent_dim,
    uint32_t moe_inter_local,
    const uint32_t* __restrict__ wide_count,
    bool mixed)
{
    constexpr uint32_t kRows = Narrow ? 16u : MoeLptMxfp4TileSmem::kMTile;
    __shared__ MoeLptTileSmem<kRows, false> smem;
    static_assert(sizeof(smem) <= 101376, "GB10 sm_121a 99 KiB SMEM limit");

    const uint32_t active = *num_active_exps_ptr;
    const uint32_t begin = FullK && !Narrow && mixed
        ? moe_wide_prefix(wide_count, expert_offsets, lpt_active_exps, active) : 0u;
    const uint32_t num_active = active - begin;
    static_assert(Cols == 32u || Cols == 16u);
    constexpr uint32_t kNWarps = Cols / 8u;
    constexpr uint32_t kLoadRows = 2u * kNWarps * 32u / 16u;
    const uint32_t d_tiles_per_exp = (latent_dim + Cols - 1u) / Cols;
    const uint32_t total_tasks     = num_active * d_tiles_per_exp;
    if (total_tasks == 0u) return;

    const uint32_t tid     = threadIdx.x;
    const uint32_t warp_id = tid >> 5u;
    const uint32_t lane    = tid & 31u;
    const uint32_t g       = lane >> 2u;
    const uint32_t t       = lane & 3u;
    // Widen N only. Both variants accumulate the same two FP32 K halves.
    const uint32_t sk_id   = warp_id / kNWarps;
    const uint32_t n_warp  = warp_id % kNWarps;

    const uint32_t k_blocks        = moe_inter_local >> 5u;
    const size_t padded_k_blocks   = sm121::dev_padded_k_blocks_4(k_blocks);
    const size_t sfatom_exp_stride = sm121::dev_sfatom_size_bytes(latent_dim, k_blocks);
    const uint64_t evict_first     = sm121::l2_policy_evict_first();

    const bool steal = work_counter_w2 && total_tasks > gridDim.x && k_blocks != 0u;
    for (uint32_t task = blockIdx.x; task < total_tasks; task = steal ? smem.task_idx : task + gridDim.x) {
        const uint32_t ei     = task / d_tiles_per_exp;
        const uint32_t d_tile = (task - ei * d_tiles_per_exp) * Cols;
        const uint32_t lid    = lpt_active_exps[begin + ei];

        const int32_t p0    = expert_offsets[lid];
        const int32_t p1    = expert_offsets[lid + 1u];
        const int32_t m_cnt = p1 - p0;
        if (m_cnt <= 0) {
            if (steal) {
                __syncthreads();
                reserve_moe_task(work_counter_w2, smem);
                __syncthreads();
            }
            continue;
        }

        const uint32_t g_d     = d_tile + n_warp * 8u + g;
        const bool d_valid     = FullK || g_d < latent_dim;
        const size_t w2_row    = static_cast<size_t>(lid) * latent_dim + (d_valid ? g_d : 0u);
        const uint4* w2_u4_ptr = reinterpret_cast<const uint4*>(
            reinterpret_cast<const uint8_t*>(w2_packed) + w2_row * (moe_inter_local >> 1u));
        const ue8m0_t* exp_sf  = (FullK || w2_sfatom) ? w2_sfatom + lid * sfatom_exp_stride : nullptr;

        for (int32_t m_off = 0; m_off < m_cnt; m_off += static_cast<int32_t>(kRows)) {
            const uint32_t remaining = static_cast<uint32_t>(m_cnt - m_off);
            const uint32_t m_valid = min(kRows, remaining);
            const bool wide = !Narrow && m_valid > 16u;
            // Prefetch the next output addresses without overwriting shared
            // metadata that other warps may still be reading.
            const int32_t csr_idx = p0 + m_off + static_cast<int32_t>(tid);
            const int32_t out_row = tid < m_valid ? expert_rows[csr_idx] : 0;
            const int32_t out_slot = tid < m_valid ? expert_kslots[csr_idx] : 0;
            const float out_weight = tid < m_valid ? expert_rweights[csr_idx] : 0.0f;
            const auto frag = moe_fragment_rows(g, m_valid);

            float acc0_0 = 0.0f, acc1_0 = 0.0f, acc2_0 = 0.0f, acc3_0 = 0.0f;
            float acc0_1 = 0.0f, acc1_1 = 0.0f, acc2_1 = 0.0f, acc3_1 = 0.0f;

            // In the aligned path each lane owns one packed K32
            // block. Keep the next stripe in flight through this MMA.
            uint4 next2{};
            if (FullK && k_blocks) {
                next2 = sm121::ld_global_u4_pol(w2_u4_ptr + sk_id * 4u + t, evict_first);
            }
            for (uint32_t kb0 = 0u; kb0 < k_blocks; kb0 += 8u) {
                const uint32_t bank = wide ? 0u : (kb0 & 8u) * 2u;
                auto* act = smem.sm_act_fp8 + bank;
                auto* sfa = smem.sm_act_sfa + bank;
                /* 1. Issue 128B full-cacheline L2::evict_first weight loads FIRST! */
                const uint32_t kb_w = kb0 + sk_id * 4u;
                uint4 w2_u4 = make_uint4(0u, 0u, 0u, 0u);
                uint32_t s2_pk = 0x7F7F7F7Fu;
                if (FullK || (d_valid && kb_w < k_blocks)) {
                    if constexpr (FullK) {
                        w2_u4 = next2;
                        if (kb0 + 8u < k_blocks) {
                            next2 = sm121::ld_global_u4_pol(w2_u4_ptr + kb_w + 8u + t, evict_first);
                        }
                    } else if (kb_w + t < k_blocks) {
                        w2_u4 = sm121::ld_global_u4_pol(w2_u4_ptr + kb_w + t, evict_first);
                    }
                    s2_pk = load_w2_4scales<FullK>(
                        w2_inline_descs, exp_sf, padded_k_blocks,
                        w2_hybrid_blob, w2_hybrid_offs, w2_row, g_d, kb_w);
                }

                /* 2. Coalesced load of ONLY [m_valid, 256] intermediate MXFP8 + [m_valid, 8] scales! */
                const uint32_t rem_kb8 = FullK ? 8u : min(8u, k_blocks - kb0);
                #pragma unroll
                for (uint32_t base = 0u; base < kRows; base += kLoadRows) {
                    const uint32_t mr  = base + (tid >> 4u);
                    if (mr >= m_valid) continue;
                    const uint32_t c16 = tid & 15u;
                    uint4 val = make_uint4(0u, 0u, 0u, 0u);
                    if (FullK || (kb0 * 32u + c16 * 16u) < moe_inter_local) {
                        const size_t csr_row = static_cast<size_t>(p0 + m_off) + mr;
                        const uint4* src = reinterpret_cast<const uint4*>(
                            reinterpret_cast<const uint8_t*>(inter_fp8) +
                            csr_row * moe_inter_local + kb0 * 32u);
                        val = __ldg(src + c16);
                    }
                    // Permute 16-byte chunks so the eight MMA rows hit disjoint banks.
                    reinterpret_cast<uint4*>(act[mr])[c16 ^ (mr & 7u)] = val;
                }
                if (tid < m_valid) {
                    const size_t csr_row = static_cast<size_t>(p0 + m_off) + tid;
                    const ue8m0_t* sptr  = inter_scales_rm + csr_row * k_blocks + kb0;
                    *reinterpret_cast<uint64_t*>(sfa[tid]) = load_moe_activation_scales<FullK>(sptr, rem_kb8);
                }
                if constexpr (FullK) {
                    w2_u4 = moe_mxfp4_transpose_b(w2_u4, t);
                }
                __syncthreads();

                const uint32_t rem_w = (kb_w < k_blocks) ? min(4u, k_blocks - kb_w) : 0u;
                const uint32_t b_off = sk_id * 4u;
                const uint32_t sr = (t & 1u) ? frag.y : frag.x;
                const uint32_t sr_hi = (t & 1u) ? frag.w : frag.z;
                const uint32_t sfa_0 = *reinterpret_cast<const uint32_t*>(&sfa[sr][b_off]);
                const uint32_t sfa_1 = wide ? *reinterpret_cast<const uint32_t*>(&sfa[sr_hi][b_off]) : 0u;
                #pragma unroll
                for (uint32_t ks = 0u; ks < 4u; ++ks) {
                    if (FullK || ks < rem_w) {
                        const uint32_t p2_nib = FullK ? moe_mxfp4_step(w2_u4, ks)
                            : shuffle_extract_mxfp4_lane_blk(w2_u4, g, t, ks);
                        uint32_t w2_b0 = 0u, w2_b1 = 0u;
                        sm121::expand_8fp4_to_mxf8f6f4_b(p2_nib, w2_b0, w2_b1);

                        const uint32_t a_col = (b_off + ks) * 32u;
                        const uint32_t a_lo = (a_col + t * 4u) ^ (frag.x << 4u);
                        const uint32_t a_hi = a_lo ^ 16u;
                        const uint32_t a0_0  = *reinterpret_cast<const uint32_t*>(&act[frag.x][a_lo]);
                        const uint32_t a1_0  = *reinterpret_cast<const uint32_t*>(&act[frag.y][a_lo]);
                        const uint32_t a2_0  = *reinterpret_cast<const uint32_t*>(&act[frag.x][a_hi]);
                        const uint32_t a3_0  = *reinterpret_cast<const uint32_t*>(&act[frag.y][a_hi]);

                        if (ks == 0u)      sm121::mma_m16n8k32_mxf8f4<0u, 0u>(acc0_0, acc1_0, acc2_0, acc3_0, a0_0, a1_0, a2_0, a3_0, w2_b0, w2_b1, sfa_0, s2_pk);
                        else if (ks == 1u) sm121::mma_m16n8k32_mxf8f4<1u, 1u>(acc0_0, acc1_0, acc2_0, acc3_0, a0_0, a1_0, a2_0, a3_0, w2_b0, w2_b1, sfa_0, s2_pk);
                        else if (ks == 2u) sm121::mma_m16n8k32_mxf8f4<2u, 2u>(acc0_0, acc1_0, acc2_0, acc3_0, a0_0, a1_0, a2_0, a3_0, w2_b0, w2_b1, sfa_0, s2_pk);
                        else               sm121::mma_m16n8k32_mxf8f4<3u, 3u>(acc0_0, acc1_0, acc2_0, acc3_0, a0_0, a1_0, a2_0, a3_0, w2_b0, w2_b1, sfa_0, s2_pk);

                        if (wide) {
                            const uint32_t a0_1  = *reinterpret_cast<const uint32_t*>(&act[frag.z][a_lo]);
                            const uint32_t a1_1  = *reinterpret_cast<const uint32_t*>(&act[frag.w][a_lo]);
                            const uint32_t a2_1  = *reinterpret_cast<const uint32_t*>(&act[frag.z][a_hi]);
                            const uint32_t a3_1  = *reinterpret_cast<const uint32_t*>(&act[frag.w][a_hi]);

                            if (ks == 0u)      sm121::mma_m16n8k32_mxf8f4<0u, 0u>(acc0_1, acc1_1, acc2_1, acc3_1, a0_1, a1_1, a2_1, a3_1, w2_b0, w2_b1, sfa_1, s2_pk);
                            else if (ks == 1u) sm121::mma_m16n8k32_mxf8f4<1u, 1u>(acc0_1, acc1_1, acc2_1, acc3_1, a0_1, a1_1, a2_1, a3_1, w2_b0, w2_b1, sfa_1, s2_pk);
                            else if (ks == 2u) sm121::mma_m16n8k32_mxf8f4<2u, 2u>(acc0_1, acc1_1, acc2_1, acc3_1, a0_1, a1_1, a2_1, a3_1, w2_b0, w2_b1, sfa_1, s2_pk);
                            else               sm121::mma_m16n8k32_mxf8f4<3u, 3u>(acc0_1, acc1_1, acc2_1, acc3_1, a0_1, a1_1, a2_1, a3_1, w2_b0, w2_b1, sfa_1, s2_pk);
                        }
                    }
                }
                if (wide && kb0 + 8u < k_blocks) __syncthreads();
            }

            // Publish with the split-K reduction barrier.
            if (tid < m_valid) {
                smem.sm_token_rows[tid] = out_row;
                smem.sm_topk_slots[tid] = out_slot;
                smem.sm_weights[tid] = out_weight;
            }
            /* Reduce 2-way Intra-CTA K-split and write lock-free into (token_row, kslot)! */
            const uint32_t c0_loc = (n_warp ^ (g & 3u)) * 8u + 2u * t;
            const uint32_t c1_loc = c0_loc + 1u;
            if (steal && remaining <= kRows) reserve_moe_task(work_counter_w2, smem);
            if (sk_id == 1u && g < m_valid) {
                smem.sm_epi_situ[g][c0_loc]      = acc0_0;
                smem.sm_epi_situ[g][c1_loc]      = acc1_0;
                if (g + 8u < m_valid) {
                    smem.sm_epi_situ[g + 8u][c0_loc] = acc2_0;
                    smem.sm_epi_situ[g + 8u][c1_loc] = acc3_0;
                }
                if (wide) {
                    smem.sm_epi_situ[16u + g][c0_loc] = acc0_1;
                    smem.sm_epi_situ[16u + g][c1_loc] = acc1_1;
                    smem.sm_epi_situ[24u + g][c0_loc] = acc2_1;
                    smem.sm_epi_situ[24u + g][c1_loc] = acc3_1;
                }
            }
            __syncthreads();

            if (sk_id == 0u) {
                const uint32_t col = d_tile + n_warp * 8u + 2u * t;
                if (g < m_valid)
                    store_moe_w2_pair<FullK>(smem, out_pair_bf16, top_k, latent_dim,
                                             g, col, c0_loc, acc0_0, acc1_0);
                if (g + 8u < m_valid)
                    store_moe_w2_pair<FullK>(smem, out_pair_bf16, top_k, latent_dim,
                                             g + 8u, col, c0_loc, acc2_0, acc3_0);
                if (wide && g + 16u < m_valid)
                    store_moe_w2_pair<FullK>(smem, out_pair_bf16, top_k, latent_dim,
                                             g + 16u, col, c0_loc, acc0_1, acc1_1);
                if (wide && g + 24u < m_valid)
                    store_moe_w2_pair<FullK>(smem, out_pair_bf16, top_k, latent_dim,
                                             g + 24u, col, c0_loc, acc2_1, acc3_1);
            }
            if (k_blocks == 0u) __syncthreads();
        }
    }
}

__device__ __forceinline__ uint4 mma_ldmatrix_x4(const uint4* ptr)
{
    uint4 a;
#ifdef __CUDA_ARCH__
    const uint32_t sm = static_cast<uint32_t>(__cvta_generic_to_shared(ptr));
    asm volatile("ldmatrix.sync.aligned.m8n8.x4.shared.b16 {%0,%1,%2,%3}, [%4];"
                 : "=r"(a.x), "=r"(a.y), "=r"(a.z), "=r"(a.w) : "r"(sm) : "memory");
#else
    a = *ptr;
#endif
    return a;
}

// A six-byte row can start at either half of a word. Never read beyond
// the last pair, including the last activation of the last local expert.
__device__ __forceinline__ uint2 moe_k192_scales(const ue8m0_t* src)
{
    const auto* p = reinterpret_cast<const uint16_t*>(src);
    return make_uint2(uint32_t(__ldg(p)) | (uint32_t(__ldg(p + 1)) << 16u), __ldg(p + 2));
}

// One warp owns two N8 panels. Issue both K128 and K64 weight loads
// before the first MMA. In the second stripe only lanes 0,1 in each quad
// fetch vectors, but all four lanes participate in the fragment transpose.
template <uint32_t Rows>
__global__
#ifdef __CUDACC__
__launch_bounds__(256u, Rows == 64u ? 1u : 2u)
#endif
void s16_moe_lpt144_w2_k192_nosplit_kernel(
    const fp8_e4m3_t* __restrict__ act, const ue8m0_t* __restrict__ scales,
    const int32_t* __restrict__ offsets, const int32_t* __restrict__ rows,
    const int32_t* __restrict__ slots, const float* __restrict__ weights,
    const uint16_t* __restrict__ experts, const uint32_t* __restrict__ active,
    const mxfp4_e2m1x2_t* __restrict__ packed, const ue8m0_t* __restrict__ sf,
    bf16_t* __restrict__ pairs, uint32_t* __restrict__ counter,
    uint32_t top_k, uint32_t latent_dim, const uint32_t* __restrict__ wide_count, bool mixed, bool singleton)
{
    static_assert(Rows == 16u || Rows == 32u || Rows == 64u);
    constexpr uint32_t blocks = ep1::kBlocks;
    __shared__ MoeW2K192Smem<Rows> banks[2];
    const uint32_t cut = mixed ? moe_wide_prefix(wide_count, offsets, experts, *active) : 0u;
    const uint32_t begin = Rows == 64u ? 0u : cut;
    const uint32_t limit = Rows == 64u && mixed ? cut : *active;
    const uint32_t tiles = latent_dim / 128u, total = (limit - begin) * tiles;
    const bool steal = Rows != 16u && counter && total > gridDim.x;
    const uint32_t tid = threadIdx.x, lane = tid % 32u, g = lane / 4u, t = lane % 4u;
    const uint64_t policy = sm121::l2_policy_evict_first();
    uint32_t bank = 0u;
    for (uint32_t task = blockIdx.x; task < total;
         task = steal ? banks[bank ^ 1u].task_idx : task + gridDim.x) {
        const uint32_t e = experts[begin + task / tiles];
        const uint32_t n = (task % tiles) * 128u + (tid / 32u) * 16u;
        const size_t base = (size_t(e) * latent_dim + n + g) * blocks;
        const auto* w = reinterpret_cast<const uint4*>(packed) + base;
        const uint32_t start = offsets[e], end = offsets[e + 1u];
        for (uint32_t first = start; first < end; first += Rows) {
            const uint32_t count = min(Rows, end - first);
            const bool one = Rows <= 32u && singleton && end - start == 1u;
            const uint4 x0 = sm121::ld_global_u4_pol(w + t, policy);
            const uint4 y0 = sm121::ld_global_u4_pol(w + 8u * blocks + t, policy);
            const uint4 x1 = t < 2u ? sm121::ld_global_u4_pol(w + 4u + t, policy) : uint4{};
            const uint4 y1 = t < 2u ? sm121::ld_global_u4_pol(w + 8u * blocks + 4u + t, policy) : uint4{};
            const uint2 sx = moe_k192_scales(sf + base);
            const uint2 sy = moe_k192_scales(sf + base + 8u * blocks);
            const auto* a = reinterpret_cast<const uint4*>(act) + size_t(first) * 12u;
            const auto* sa = scales + size_t(first) * blocks;
            auto& sm = banks[bank];
            uint2 sc{};
            if (steal && first + count == end) reserve_moe_task(counter, sm);
            if (one) {
                sc = moe_k192_scales(sa);
                if (steal) {
                    bank ^= 1u;
                    __syncthreads(); // publish the persistent queue ticket
                }
            } else {
                bank ^= 1u;
                #pragma unroll
                for (uint32_t i = 0u; i < Rows * 12u; i += 256u) {
                    const uint32_t v = i + tid, r = v / 12u;
                    if (r < count) reinterpret_cast<uint4*>(sm.act[r])[(v % 12u) ^ (r & 7u)] = __ldg(a + v);
                }
                if (tid < count) {
                    const uint2 scale = moe_k192_scales(sa + tid * blocks);
                    sm.scales[0][tid] = scale.x;
                    sm.scales[1][tid] = scale.y;
                }
                __syncthreads();
            }
            float4 x[Rows / 16u]{}, y[Rows / 16u]{};
            const auto stripe = [&]<uint32_t B>(uint4 wx, uint4 wy, uint32_t bx_sc, uint32_t by_sc) {
                const uint4 bx = moe_mxfp4_transpose_b(wx, t);
                const uint4 by = moe_mxfp4_transpose_b(wy, t);
                const auto step = [&]<uint16_t J>() {
                    uint32_t xl, xh, yl, yh;
                    sm121::expand_8fp4_to_mxf8f6f4_b(moe_mxfp4_step(bx, J), xl, xh);
                    sm121::expand_8fp4_to_mxf8f6f4_b(moe_mxfp4_step(by, J), yl, yh);
                    #pragma unroll
                    for (uint32_t i = 0u; i < Rows / 16u; ++i) {
                        if (i * 16u >= count) continue;
                        uint4 frag;
                        uint32_t scale;
                        if (one) {
                            const auto* p = reinterpret_cast<const uint32_t*>(a) + (B + J) * 8u + t;
                            const uint32_t l = __ldg(p), h = __ldg(p + 4u);
                            frag = make_uint4(l, l, h, h);
                            scale = B ? sc.y : sc.x;
                        } else {
                            const uint32_t r = min(16u * i + (lane & 15u), count - 1u);
                            const uint32_t sr = min(16u * i + g + 8u * (t & 1u), count - 1u);
                            const uint32_t vec = (2u * (B + J) + lane / 16u) ^ (r & 7u);
                            frag = mma_ldmatrix_x4(reinterpret_cast<const uint4*>(sm.act[r]) + vec);
                            scale = sm.scales[B / 4u][sr];
                        }
                        sm121::mma_m16n8k32_mxf8f4<J, J>(x[i].x, x[i].y, x[i].z, x[i].w,
                            frag.x, frag.y, frag.z, frag.w, xl, xh, scale, bx_sc);
                        sm121::mma_m16n8k32_mxf8f4<J, J>(y[i].x, y[i].y, y[i].z, y[i].w,
                            frag.x, frag.y, frag.z, frag.w, yl, yh, scale, by_sc);
                    }
                };
                step.template operator()<0u>();
                step.template operator()<1u>();
                if constexpr (B == 0u) {
                    step.template operator()<2u>();
                    step.template operator()<3u>();
                }
            };
            stripe.template operator()<0u>(x0, y0, sx.x, sy.x);
            stripe.template operator()<4u>(x1, y1, sx.y, sy.y);
            #pragma unroll
            for (uint32_t i = 0u; i < Rows / 16u; ++i) {
                #pragma unroll
                for (uint32_t j = 0u; j < 2u; ++j) {
                    const uint32_t r = 16u * i + 8u * j + g;
                    if (r >= count) continue;
                    const uint32_t p = first + r;
                    const size_t slot = size_t(rows[p]) * top_k + slots[p];
                    const float rw = weights[p];
                    auto* out = pairs + slot * latent_dim + n + 2u * t;
                    *reinterpret_cast<uint32_t*>(out) = combine_bf16_pair(
                        (j ? x[i].z : x[i].x) * rw, (j ? x[i].w : x[i].y) * rw);
                    *reinterpret_cast<uint32_t*>(out + 8u) = combine_bf16_pair(
                        (j ? y[i].z : y[i].x) * rw, (j ? y[i].w : y[i].y) * rw);
                }
            }
        }
    }
}

// K=384 has exactly three SfAtoms. Each warp owns two m16n8 fragments,
// adjacent in N for 16 rows or in M for 32 rows. The activation barrier
// also publishes the next ticket. Alternating banks across all iterations
// protects slower readers without a second barrier after the last MMA.
template <bool Narrow, uint32_t Cols>
__global__
#ifdef __CUDACC__
__launch_bounds__(256u, 2u)
#endif
void s16_moe_lpt144_w2_k384_nosplit_kernel(
    const fp8_e4m3_t* __restrict__ inter_fp8, const ue8m0_t* __restrict__ inter_scales_rm,
    const int32_t* __restrict__ offsets, const int32_t* __restrict__ rows,
    const int32_t* __restrict__ slots, const float* __restrict__ weights,
    const uint16_t* __restrict__ experts, const uint32_t* __restrict__ active,
    const mxfp4_e2m1x2_t* __restrict__ packed, const ue8m0_t* __restrict__ sf,
    bf16_t* __restrict__ pairs, uint32_t* __restrict__ counter,
    uint32_t top_k, uint32_t latent_dim, const uint32_t* __restrict__ wide_count, bool mixed, bool singleton)
{
    static_assert(Cols == (Narrow ? 128u : 64u));
    constexpr uint32_t kRows = Narrow ? 16u : 32u;
    constexpr uint32_t kBlocks = ep2::kWidth / 32u;
    constexpr uint32_t kPanels = Cols / 64u;
    static_assert(kBlocks == 12u);
    __shared__ MoeW2K384Smem<kRows> banks[2];
    static_assert(sizeof(banks) <= 49152u);
    const uint32_t begin = !Narrow && mixed ? moe_wide_prefix(wide_count, offsets, experts, *active) : 0u;
    const uint32_t tiles = latent_dim / Cols;
    const uint32_t total = (*active - begin) * tiles;
    const bool steal = !Narrow && counter && total > gridDim.x;
    const uint32_t tid = threadIdx.x, warp = tid / 32u, lane = tid % 32u;
    const uint32_t g = lane / 4u, t = lane % 4u;
    const uint64_t policy = sm121::l2_policy_evict_first();
    uint32_t bank = 0u;
    for (uint32_t task = blockIdx.x; task < total;
         task = steal ? banks[bank ^ 1u].task_idx : task + gridDim.x) {
        const uint32_t e = experts[begin + task / tiles];
        const uint32_t n = (task % tiles) * Cols + warp * (Cols / 8u);
        // Both dimensions are complete SfAtoms, so each expert has the
        // same stride in packed uint4 vectors and in scale bytes.
        const size_t base = static_cast<size_t>(e) * latent_dim * kBlocks;
        const auto* w = reinterpret_cast<const uint4*>(packed) + base + (n + g) * kBlocks + t;
        struct Atom { uint4 data; uint32_t scale; };
        const auto load = [&](uint32_t panel, uint32_t kb) {
            const auto off = SfAtom32x4::swizzled_offset(n + g + 8u * panel, kb, kBlocks);
            return Atom{sm121::ld_global_u4_pol(w + panel * 8u * kBlocks + kb, policy),
                        *reinterpret_cast<const uint32_t*>(sf + base + off)};
        };
        const uint32_t begin_row = offsets[e], end = offsets[e + 1u];
        if constexpr (Narrow) {
            if (singleton && end - begin_row == 1u) {
                // No CTA scratch or barrier. Only the first quad stores the
                // two N8 results into the original (token, top-k) slot.
                const auto* panel = w - t;
                float4 x{}, y{};
                moe_singleton_dot2<false>(inter_fp8 + size_t(begin_row) * ep2::kWidth,
                    inter_scales_rm + size_t(begin_row) * kBlocks, panel, panel + 8u * kBlocks,
                    sf + base, n + g, n + g + 8u, kBlocks, 0u, policy, x, y);
                if (!g) {
                    const size_t slot = size_t(rows[begin_row]) * top_k + slots[begin_row];
                    const float rw = weights[begin_row];
                    auto* dst = pairs + slot * latent_dim + n + 2u * t;
                    *reinterpret_cast<uint32_t*>(dst) = combine_bf16_pair(x.x * rw, x.y * rw);
                    *reinterpret_cast<uint32_t*>(dst + 8u) = combine_bf16_pair(y.x * rw, y.y * rw);
                }
                continue;
            }
        }
        for (uint32_t first = begin_row; ; first += kRows) {
            auto& sm = banks[bank];
            bank ^= 1u;
            const uint32_t count = min(kRows, end - first);
            const bool last = first + count == end;
            Atom next[kPanels];
            #pragma unroll
            for (uint32_t p = 0u; p < kPanels; ++p) next[p] = load(p, 0u);
            if (steal && last) reserve_moe_task(counter, sm);

            // A row occupies 24 aligned vectors. XOR within each 128-byte
            // group so the eight ldmatrix rows use disjoint bank groups.
            #pragma unroll
            for (uint32_t start = 0u; start < kRows * 24u; start += 256u) {
                const uint32_t v = start + tid;
                if (v >= count * 24u) continue;
                const uint32_t r = v / 24u;
                const auto* src = reinterpret_cast<const uint4*>(inter_fp8) + first * 24u;
                reinterpret_cast<uint4*>(sm.act[r])[(v % 24u) ^ (r & 7u)] = __ldg(src + v);
            }
            // Three contiguous 32-bit words per row, including odd rows
            // whose 12-byte scale stride precludes an aligned 64-bit load.
            if (tid < count * 3u) {
                const auto* src = reinterpret_cast<const uint32_t*>(inter_scales_rm);
                sm.scales[tid / 3u][tid % 3u] = src[first * 3u + tid];
            }
            if (tid < count) {
                const uint32_t r = first + tid;
                sm.slot[tid] = static_cast<size_t>(rows[r]) * top_k + slots[r];
                sm.weight[tid] = weights[r];
            }
            __syncthreads();
            if (!count) break;

            // Inactive lanes borrow the last initialized row. Every active
            // lane sees its own row and issues MMAs in ascending K order.
            const bool wide = !Narrow && count > 16u;
            const uint32_t r = min(lane % 16u, count - 1u);
            const uint32_t sr = min(g + 8u * (t & 1u), count - 1u);
            const auto fragment = [&](uint32_t row, uint32_t kb) {
                const uint32_t vec = (kb * 2u + lane / 16u) ^ (row & 7u);
                return mma_ldmatrix_x4(reinterpret_cast<const uint4*>(sm.act[row]) + vec);
            };
            float4 x{}, y{};
            #pragma unroll
            for (uint32_t b = 0u; b < kBlocks; b += 4u) {
                Atom curr[kPanels];
                #pragma unroll
                for (uint32_t p = 0u; p < kPanels; ++p) {
                    curr[p] = next[p];
                    if (b + 4u < kBlocks) next[p] = load(p, b + 4u);
                    curr[p].data = moe_mxfp4_transpose_b(curr[p].data, t);
                }
                const uint32_t sa = sm.scales[sr][b / 4u];
                const uint32_t sa_hi = wide ? sm.scales[min(sr + 16u, count - 1u)][b / 4u] : 0u;
                const auto step = [&]<uint16_t J>() {
                    const uint4 a = fragment(r, b + J);
                    uint32_t b0, b1;
                    sm121::expand_8fp4_to_mxf8f6f4_b(moe_mxfp4_step(curr[0].data, J), b0, b1);
                    sm121::mma_m16n8k32_mxf8f4<J, J>(x.x, x.y, x.z, x.w,
                        a.x, a.y, a.z, a.w, b0, b1, sa, curr[0].scale);
                    if constexpr (Narrow) {
                        sm121::expand_8fp4_to_mxf8f6f4_b(moe_mxfp4_step(curr[1].data, J), b0, b1);
                        sm121::mma_m16n8k32_mxf8f4<J, J>(y.x, y.y, y.z, y.w,
                            a.x, a.y, a.z, a.w, b0, b1, sa, curr[1].scale);
                    } else if (wide) {
                        const uint4 hi = fragment(min(r + 16u, count - 1u), b + J);
                        sm121::mma_m16n8k32_mxf8f4<J, J>(y.x, y.y, y.z, y.w,
                            hi.x, hi.y, hi.z, hi.w, b0, b1, sa_hi, curr[0].scale);
                    }
                };
                step.template operator()<0u>();
                step.template operator()<1u>();
                step.template operator()<2u>();
                step.template operator()<3u>();
            }
            const auto store = [&](uint32_t row, uint32_t col, float lo, float hi) {
                if (row >= count) return;
                const float rw = sm.weight[row];
                auto* dst = pairs + sm.slot[row] * latent_dim + n + col + 2u * t;
                *reinterpret_cast<uint32_t*>(dst) = combine_bf16_pair(lo * rw, hi * rw);
            };
            store(g, 0u, x.x, x.y);
            store(g + 8u, 0u, x.z, x.w);
            store(Narrow ? g : g + 16u, Narrow ? 8u : 0u, y.x, y.y);
            store(Narrow ? g + 8u : g + 24u, Narrow ? 8u : 0u, y.z, y.w);
            if (last) break;
        }
    }
}

// W13 pairs gate with up. W2 pairs N8 panels in each warp. K=384
// assigns all eight warps to one K stripe, covering N128 without a reduction.
template <uint32_t Splits>
struct MoeWideSmem {
    union {
        uint4 act[2][64][8 * Splits];
        float epi[2 * Splits][64][32];
    };
    uint32_t scales[2][64][Splits];
};
static_assert(sizeof(MoeWideSmem<2u>) <= 49152u);
static_assert(sizeof(MoeWideSmem<2u>) == kMoeWideW13SmemBytes);

template <uint32_t Splits>
__device__ __forceinline__ uint4 moe_wide_fragment(
    MoeWideSmem<Splits>& smem, uint32_t stage, uint32_t row, uint32_t block, uint32_t lane)
{
    const uint32_t vec = (block * 2u + (lane >> 4u)) ^ (lane & 7u);
    return mma_ldmatrix_x4(&smem.act[stage][row + (lane & 15u)][vec]);
}

// Panels, K32 steps and m16 rows have statically unrolled register
// indices. W2 and the original W13 instantiate a single panel.
template <bool Gate, bool K384, bool Prefetch, uint32_t Panels>
__device__ __forceinline__ void moe_lpt_wide(
    MoeWideSmem<K384 ? 1u : 2u>& sm,
    const fp8_e4m3_t* __restrict__ input, const ue8m0_t* __restrict__ scales,
    const int32_t* __restrict__ offsets, const int32_t* __restrict__ rows,
    const int32_t* __restrict__ slots, const float* __restrict__ weights,
    const uint16_t* __restrict__ experts, const uint32_t* __restrict__ active,
    const mxfp4_e2m1x2_t* __restrict__ packed, const ue8m0_t* __restrict__ sf,
    fp8_e4m3_t* __restrict__ intermediate, ue8m0_t* __restrict__ inter_scales,
    bf16_t* __restrict__ pairs, uint32_t* __restrict__ counter,
    uint32_t top_k, uint32_t K, uint32_t N,
    const uint32_t* __restrict__ wide_count, bool mixed)
{
    static_assert(!Gate || !K384);
    constexpr uint32_t splits = K384 ? 1u : 2u;
    constexpr uint32_t stage_blocks = 4u * splits;
    constexpr uint32_t vecs = stage_blocks * 2u;
    constexpr uint32_t load_rows = 256u / vecs;
    static_assert(Panels == 1u || (Gate && Panels == 2u));
    constexpr bool lookahead = K384 || Prefetch;
    constexpr uint32_t tile_n = Gate ? Panels * 32u : (K384 ? 128u : 64u);
    const uint32_t num_wide = mixed ? moe_wide_prefix(wide_count, offsets, experts, *active) : *active;
    const uint32_t tid = threadIdx.x, warp = tid / 32u, lane = tid & 31u;
    const uint32_t g = lane >> 2u, t = lane & 3u;
    const uint32_t tiles = N / tile_n, total = num_wide * tiles;
    const uint32_t split = K384 ? 0u : warp / 4u, wn = K384 ? warp : warp % 4u;
    const uint32_t blocks = K384 ? 12u : K / 32u;
    const uint32_t cols = Gate ? 2u * N : N;
    const size_t sf_stride = sm121::dev_sfatom_size_bytes(cols, blocks);
    const uint64_t policy = sm121::l2_policy_evict_first();

    // Split-K releases both scale stages at its epilogue barrier. K384
    // consumes stages 0,1,0, releasing stage 1 at the last stage barrier.
    // Every warp reads the ticket before the next stage_a barrier.
    static_assert(!K384 || 12u == 3u * stage_blocks);
    uint32_t& next_ticket = sm.scales[1][0][0];
    for (uint32_t task = blockIdx.x; task < total; task = counter ? next_ticket : task + gridDim.x) {
        const uint32_t e = experts[task / tiles], n = (task % tiles) * tile_n;
        const uint32_t col = n + 8u * wn + g;
        const size_t first_w = (static_cast<size_t>(e) * cols + col) * blocks;
        const auto* w = reinterpret_cast<const uint4*>(packed) + first_w;
        const auto* s = sf + e * sf_stride;
        const uint32_t end = offsets[e + 1u];
        for (uint32_t first = offsets[e]; first < end; first += 64u) {
            const uint32_t count = min(64u, end - first);
            uint32_t rid[64u / load_rows];
            #pragma unroll
            for (uint32_t i = 0u; i < 64u / load_rows; ++i) {
                const uint32_t pos = first + min(count - 1u, i * load_rows + tid / vecs);
                rid[i] = Gate ? rows[pos] : pos;
            }
            const uint32_t pos = first + min(count - 1u, tid);
            const uint32_t row_sc = Gate ? rows[pos] : pos;
            float4 x[Panels * 4u]{}, y[Panels * 4u]{};
            const auto stage_a = [&](uint32_t stage, uint32_t b) {
                #pragma unroll
                for (uint32_t i = 0u; i < 64u / load_rows; ++i) {
                    // Skip unused m16 fragments and zero-fill partial ones.
                    const uint32_t r = i * load_rows + tid / vecs;
                    if ((r & ~15u) >= count) continue;
                    const uint32_t c = tid % vecs;
                    const uint4* src = reinterpret_cast<const uint4*>(input + rid[i] * K + b * 32u) + c;
                    uint4* dst = &sm.act[stage][r][c ^ (r & 7u)];
#ifdef __CUDA_ARCH__
                    const uint32_t shared = static_cast<uint32_t>(__cvta_generic_to_shared(dst));
                    asm volatile("cp.async.cg.shared.global [%0], [%1], 16, %2;"
                                 :: "r"(shared), "l"(src), "r"(r < count ? 16u : 0u) : "memory");
#else
                    *dst = r < count ? *src : uint4{};
#endif
                }
                if (tid < 64u) {
                    auto* dst = &sm.scales[stage][tid];
                    const auto* src = scales + row_sc * blocks + b;
#ifdef __CUDA_ARCH__
                    const uint32_t shared = static_cast<uint32_t>(__cvta_generic_to_shared(dst));
                    asm volatile("cp.async.ca.shared.global [%0], [%1], %2;"
                                 :: "r"(shared), "l"(src), "n"(stage_blocks) : "memory");
#else
                    for (uint32_t i = 0u; i < splits; ++i) (*dst)[i] = reinterpret_cast<const uint32_t*>(src)[i];
#endif
                }
#ifdef __CUDA_ARCH__
                asm volatile("cp.async.commit_group;" ::: "memory");
#endif
            };
            // Release the preceding iteration's last stage or split-K epilogue.
            __syncthreads();
            stage_a(0u, 0u);
            const uint32_t delta = Gate ? N : tile_n / 2u;
            // The two splits own alternating K128 stripes. Lookahead
            // advances by the full stage, retaining the split offset.
            uint4 next_x[Panels]{}, next_y[Panels]{};
            const auto fetch_b = [&](uint32_t b) {
                #pragma unroll
                for (uint32_t p = 0u; p < Panels; ++p) {
                    const auto* ptr = w + 32u * p * blocks + b + 4u * split + t;
                    next_x[p] = sm121::ld_global_u4_pol(ptr, policy);
                    next_y[p] = sm121::ld_global_u4_pol(ptr + delta * blocks, policy);
                }
            };
            if constexpr (lookahead) fetch_b(0u);
            for (uint32_t b = 0u; b < blocks; b += stage_blocks) {
                const uint32_t stage = (b / stage_blocks) & 1u;
                const uint32_t kb = b + 4u * split;
                if constexpr (!lookahead) fetch_b(b);
                uint4 bx[Panels], by[Panels];
                uint32_t sx[Panels], sy[Panels];
                #pragma unroll
                for (uint32_t p = 0u; p < Panels; ++p) {
                    const uint32_t c = col + 32u * p;
                    sx[p] = *reinterpret_cast<const uint32_t*>(
                        s + SfAtom32x4::swizzled_offset(c, kb, blocks));
                    sy[p] = *reinterpret_cast<const uint32_t*>(
                        s + SfAtom32x4::swizzled_offset(c + delta, kb, blocks));
                    bx[p] = moe_mxfp4_transpose_b(next_x[p], t);
                    by[p] = moe_mxfp4_transpose_b(next_y[p], t);
                }
#ifdef __CUDA_ARCH__
                asm volatile("cp.async.wait_group 0;" ::: "memory");
#endif
                // Publish current A, release the previous stage, then
                // copy next A while all four K32 MMAs consume current A.
                __syncthreads();
                if (b + stage_blocks < blocks) {
                    stage_a(stage ^ 1u, b + stage_blocks);
                    if constexpr (lookahead) fetch_b(b + stage_blocks);
                }
                #pragma unroll
                for (uint32_t j = 0u; j < 4u; ++j) {
                    uint4 expanded[Panels];
                    #pragma unroll
                    for (uint32_t p = 0u; p < Panels; ++p) {
                        sm121::expand_8fp4_to_mxf8f6f4_b(
                            moe_mxfp4_step(bx[p], j), expanded[p].x, expanded[p].y);
                        sm121::expand_8fp4_to_mxf8f6f4_b(
                            moe_mxfp4_step(by[p], j), expanded[p].z, expanded[p].w);
                    }
                    #pragma unroll
                    for (uint32_t i = 0u; i < 4u; ++i) {
                        if (i * 16u >= count) continue;
                        const auto a = moe_wide_fragment(sm, stage, 16u * i, 4u * split + j, lane);
                        const uint32_t sa = sm.scales[stage][16u * i + g + 8u * (t & 1u)][split] >> (j * 8u);
                        #pragma unroll
                        for (uint32_t p = 0u; p < Panels; ++p) {
                            const uint32_t r = p * 4u + i;
                            sm121::mma_m16n8k32_mxf8f4(x[r].x, x[r].y, x[r].z, x[r].w,
                                a.x, a.y, a.z, a.w, expanded[p].x, expanded[p].y, sa, sx[p] >> (j * 8u));
                            sm121::mma_m16n8k32_mxf8f4(y[r].x, y[r].y, y[r].z, y[r].w,
                                a.x, a.y, a.z, a.w, expanded[p].z, expanded[p].w, sa, sy[p] >> (j * 8u));
                        }
                    }
                }
            }
            if constexpr (K384) {
                #pragma unroll
                for (uint32_t i = 0u; i < 4u; ++i) {
                    #pragma unroll
                    for (uint32_t j = 0u; j < 2u; ++j) {
                        const uint32_t r = 16u * i + 8u * j + g;
                        if (r >= count) continue;
                        const uint32_t p = first + r;
                        const size_t dst = (static_cast<size_t>(rows[p]) * top_k + slots[p]) * N;
                        const float rw = weights[p];
                        auto* out = pairs + dst + n + wn * 8u + 2u * t;
                        *reinterpret_cast<uint32_t*>(out) = combine_bf16_pair(
                            (j ? x[i].z : x[i].x) * rw, (j ? x[i].w : x[i].y) * rw);
                        *reinterpret_cast<uint32_t*>(out + delta) = combine_bf16_pair(
                            (j ? y[i].z : y[i].x) * rw, (j ? y[i].w : y[i].y) * rw);
                    }
                }
                continue;
            }
            __syncthreads();
            const uint32_t c = (wn ^ (g & 3u)) * 8u + 2u * t;
            if (split) {
                #pragma unroll
                for (uint32_t i = 0u; i < 4u * Panels; ++i) {
                    const uint32_t row = (i & 3u) * 16u, panel = (i >> 2u) * 2u;
                    if (row >= count) continue;
                    const uint32_t r = row + g;
                    *reinterpret_cast<float2*>(&sm.epi[panel][r][c]) = make_float2(x[i].x, x[i].y);
                    *reinterpret_cast<float2*>(&sm.epi[panel][r + 8u][c]) = make_float2(x[i].z, x[i].w);
                    *reinterpret_cast<float2*>(&sm.epi[panel + 1u][r][c]) = make_float2(y[i].x, y[i].y);
                    *reinterpret_cast<float2*>(&sm.epi[panel + 1u][r + 8u][c]) = make_float2(y[i].z, y[i].w);
                }
            }
            __syncthreads();
            if (!split) {
                #pragma unroll
                for (uint32_t i = 0u; i < 4u * Panels; ++i) {
                    const uint32_t row = (i & 3u) * 16u, panel = (i >> 2u) * 2u;
                    if (row >= count) continue;
                    #pragma unroll
                    for (uint32_t j = 0u; j < 2u; ++j) {
                        const uint32_t r = row + 8u * j + g;
                        const float lo = (j ? x[i].z : x[i].x) + sm.epi[panel][r][c];
                        const float hi = (j ? x[i].w : x[i].y) + sm.epi[panel][r][c + 1u];
                        const float lo2 = (j ? y[i].z : y[i].x) + sm.epi[panel + 1u][r][c];
                        const float hi2 = (j ? y[i].w : y[i].y) + sm.epi[panel + 1u][r][c + 1u];
                        if constexpr (Gate) {
                            sm.epi[panel][r][c] = sm121::situ_f32(lo, lo2);
                            sm.epi[panel][r][c + 1u] = sm121::situ_f32(hi, hi2);
                        } else if (r < count) {
                            const uint32_t p = first + r;
                            const size_t dst = (static_cast<size_t>(rows[p]) * top_k + slots[p]) * N;
                            const float rw = weights[p];
                            auto* out = pairs + dst + n + wn * 8u + 2u * t;
                            *reinterpret_cast<uint32_t*>(out) = combine_bf16_pair(lo * rw, hi * rw);
                            *reinterpret_cast<uint32_t*>(out + 32u) = combine_bf16_pair(lo2 * rw, hi2 * rw);
                        }
                    }
                }
            }
            if constexpr (Gate) {
                __syncthreads();
                // The panels share A but each warp quantizes precisely
                // one aligned 32-column block at a time.
                for (uint32_t item = warp; item < count * Panels; item += 8u) {
                    const uint32_t r = item / Panels, p = item % Panels;
                    const float val = sm.epi[2u * p][r][lane ^ ((r & 3u) << 3u)];
                    uint8_t q, sc;
                    sm121::warp_quantize_block32_mxfp8(val, q, sc);
                    intermediate[(first + r) * N + n + 32u * p + lane] = sm121::dev_fp8_from_bits(q);
                    if (!lane) inter_scales[(first + r) * (N / 32u) + n / 32u + p] =
                        sm121::dev_ue8m0_from_bits(sc);
                }
            }
        }
        if (offsets[e] == offsets[e + 1u]) __syncthreads();
        if (!tid && counter) next_ticket = gridDim.x + atomicAdd(counter, 1u);
        __syncthreads();
    }
}

template <bool Gate, bool K384>
__global__
#ifdef __CUDACC__
__launch_bounds__(256u)
#endif
void s16_moe_lpt_wide_kernel(
    const fp8_e4m3_t* __restrict__ input, const ue8m0_t* __restrict__ scales,
    const int32_t* __restrict__ offsets, const int32_t* __restrict__ rows,
    const int32_t* __restrict__ slots, const float* __restrict__ weights,
    const uint16_t* __restrict__ experts, const uint32_t* __restrict__ active,
    const mxfp4_e2m1x2_t* __restrict__ packed, const ue8m0_t* __restrict__ sf,
    fp8_e4m3_t* __restrict__ intermediate, ue8m0_t* __restrict__ inter_scales,
    bf16_t* __restrict__ pairs, uint32_t* __restrict__ counter,
    uint32_t top_k, uint32_t K, uint32_t N,
    const uint32_t* __restrict__ wide_count, bool mixed)
{
    __shared__ MoeWideSmem<K384 ? 1u : 2u> sm;
    moe_lpt_wide<Gate, K384, false, 1u>(sm, input, scales, offsets, rows, slots, weights, experts, active,
        packed, sf, intermediate, inter_scales, pairs, counter, top_k, K, N, wide_count, mixed);
}

__global__
#ifdef __CUDACC__
__launch_bounds__(256u)
#endif
void s16_moe_lpt_wide_w13_prefetch_kernel(
    const fp8_e4m3_t* __restrict__ input, const ue8m0_t* __restrict__ scales,
    const int32_t* __restrict__ offsets, const int32_t* __restrict__ rows,
    const uint16_t* __restrict__ experts, const uint32_t* __restrict__ active,
    const mxfp4_e2m1x2_t* __restrict__ packed, const ue8m0_t* __restrict__ sf,
    fp8_e4m3_t* __restrict__ intermediate, ue8m0_t* __restrict__ inter_scales,
    uint32_t* __restrict__ counter, uint32_t K, uint32_t N,
    const uint32_t* __restrict__ wide_count, bool mixed)
{
    __shared__ MoeWideSmem<2u> sm;
    moe_lpt_wide<true, false, true, 1u>(sm, input, scales, offsets, rows, nullptr, nullptr,
        experts, active, packed, sf, intermediate, inter_scales, nullptr, counter, 0u, K, N, wide_count, mixed);
}

template <bool Prefetch>
__global__
#ifdef __CUDACC__
__launch_bounds__(256u)
#endif
void s16_moe_lpt_wide_w13_n64_kernel(
    const fp8_e4m3_t* __restrict__ input, const ue8m0_t* __restrict__ scales,
    const int32_t* __restrict__ offsets, const int32_t* __restrict__ rows,
    const uint16_t* __restrict__ experts, const uint32_t* __restrict__ active,
    const mxfp4_e2m1x2_t* __restrict__ packed, const ue8m0_t* __restrict__ sf,
    fp8_e4m3_t* __restrict__ intermediate, ue8m0_t* __restrict__ inter_scales,
    uint32_t* __restrict__ counter, uint32_t K, uint32_t N,
    const uint32_t* __restrict__ wide_count, bool mixed)
{
    __shared__ MoeWideSmem<2u> sm;
    moe_lpt_wide<true, false, Prefetch, 2u>(sm, input, scales, offsets, rows, nullptr, nullptr,
        experts, active, packed, sf, intermediate, inter_scales, nullptr, counter, 0u, K, N, wide_count, mixed);
}

/* ============================================================================
 * 4. Ascending-Expert-ID Latent Combine + discard.global.L2 + Post-Combine
 *    RMSNorm(3584) (STRICTLY AFTER Cross-GPU 3584-D Latent Reduction!)
 * ============================================================================ */

// W2 has finished consuming the FP8 intermediates. Reuse their storage for
// one bit per (token, slot), with whole mask words owned by each token.
__global__ void s16_moe_build_token_masks_kernel(
    const int32_t* __restrict__ expert_offsets,
    const int32_t* __restrict__ expert_rows,
    const int32_t* __restrict__ expert_kslots,
    const uint16_t* __restrict__ lpt_active_exps,
    const uint32_t* __restrict__ num_active_exps,
    uint32_t* __restrict__ masks,
    uint32_t num_tokens,
    uint32_t words)
{
    // For decode, one CTA can clear and populate all masks in a single launch.
    if (gridDim.x == 1u) {
        for (size_t i = threadIdx.x; i < static_cast<size_t>(num_tokens) * words; i += blockDim.x) {
            masks[i] = 0u;
        }
        __syncthreads();
    }
    const uint32_t warps = blockDim.x >> 5u;
    const uint32_t lane = threadIdx.x & 31u;
    const uint32_t active = *num_active_exps;
    for (uint32_t ei = blockIdx.x * warps + (threadIdx.x >> 5u); ei < active; ei += gridDim.x * warps) {
        const uint32_t lid = lpt_active_exps[ei];
        const uint32_t end = expert_offsets[lid + 1u];
        for (uint32_t p = expert_offsets[lid] + lane; p < end; p += 32u) {
            const uint32_t k = expert_kslots[p];
            const size_t i = static_cast<size_t>(expert_rows[p]) * words + (k >> 5u);
#if defined(__CUDA_ARCH__)
            atomicOr(masks + i, 1u << (k & 31u));
#else
            masks[i] |= 1u << (k & 31u);
#endif
        }
    }
}

__device__ __forceinline__ uint32_t first_slot(uint32_t mask) {
    return __popc((mask & -mask) - 1u);
}

template <uint32_t Width>
__global__ void s16_moe_combine_ascending_discard_kernel(
    bf16_t* __restrict__ pair_out_scratch,
    const uint32_t* __restrict__ masks,
    float* __restrict__ out_latent_partial_f32,
    bf16_t* __restrict__ out_latent_partial_bf16,
    uint32_t words,
    uint32_t top_k,
    uint32_t latent_dim,
    const uint16_t* __restrict__ topk_ids,
    MoeExpertRange experts)
{
    static_assert(Width == 1u || Width == 8u);
    const uint32_t m = blockIdx.x;
    const uint32_t begin = blockIdx.y * blockDim.x * Width;
    const uint32_t end = gridDim.y == 1u ? latent_dim : min(begin + blockDim.x * Width, latent_dim);
    // Every warp can rebuild the exact slot mask from the sorted top-k
    // IDs. In particular a rank with no local expert reads no pair scratch.
    uint32_t local_mask = 0u;
    if (topk_ids && top_k == 16u && experts.begin0 == 0u && experts.count0 == ep1::kExperts) {
        // EP1 owns every router ID. Low-bit extraction below visits k=0..15.
        local_mask = 0xffffu;
    } else if (topk_ids) {
        const uint32_t k = threadIdx.x & 31u;
        const bool owned = k < top_k &&
            experts.local(topk_ids[m * top_k + k]) < experts.size();
        local_mask = __ballot_sync(0xffffffffu, owned);
    }
    const uint32_t* row_masks = masks + static_cast<size_t>(m) * words;
    bf16_t* row = pair_out_scratch + static_cast<size_t>(m) * top_k * latent_dim;
    // Each thread owns a vector and visits its local slots in ascending order.
    for (uint32_t d = begin + threadIdx.x * Width; d < end; d += blockDim.x * Width) {
        float sum[Width] = {};
        for (uint32_t i = 0u; i < words; ++i) {
            // Extract low bits first, preserving the router's ascending order.
            for (uint32_t mask = topk_ids ? local_mask : row_masks[i]; mask; mask &= mask - 1u) {
                const uint32_t k = i * 32u + first_slot(mask);
                const bf16_t* src = row + static_cast<size_t>(k) * latent_dim + d;
                if constexpr (Width == 8u) {
                    const uint4 v = *reinterpret_cast<const uint4*>(src);
                    const uint32_t pairs[4] = {v.x, v.y, v.z, v.w};
                    #pragma unroll
                    for (uint32_t j = 0u; j < 4u; ++j) {
                        sum[2u * j]     += __uint_as_float(pairs[j] << 16u);
                        sum[2u * j + 1] += __uint_as_float(pairs[j] & 0xffff0000u);
                    }
                } else {
                    sum[0] += src->to_float();
                }
            }
        }
        // Missing entries were +0. Preserve positive zero even for empty rows.
        #pragma unroll
        for (uint32_t j = 0u; j < Width; ++j) sum[j] += 0.0f;
        const size_t dst = static_cast<size_t>(m) * latent_dim + d;
        if constexpr (Width == 8u) {
            if (out_latent_partial_f32) {
                float4* out = reinterpret_cast<float4*>(out_latent_partial_f32 + dst);
                out[0] = make_float4(sum[0], sum[1], sum[2], sum[3]);
                out[1] = make_float4(sum[4], sum[5], sum[6], sum[7]);
            }
            if (out_latent_partial_bf16) {
                *reinterpret_cast<uint4*>(out_latent_partial_bf16 + dst) = make_uint4(
                    combine_bf16_pair(sum[0], sum[1]), combine_bf16_pair(sum[2], sum[3]),
                    combine_bf16_pair(sum[4], sum[5]), combine_bf16_pair(sum[6], sum[7]));
            }
        } else {
            if (out_latent_partial_f32) out_latent_partial_f32[dst] = sum[0];
            if (out_latent_partial_bf16) out_latent_partial_bf16[dst] = bf16_t::from_float(sum[0]);
        }
    }
    // Decode and tree scratch fits in L2. Only prefill needs a fence and
    // discard of the full lines belonging to this CTA's portion of a slot.
    if (gridDim.x <= 32u) return;
    __syncthreads();
    if (threadIdx.x < (end - begin) * sizeof(bf16_t) / 128u) {
        for (uint32_t i = 0u; i < words; ++i) {
            for (uint32_t mask = topk_ids ? local_mask : row_masks[i]; mask; mask &= mask - 1u) {
                const uint32_t k = i * 32u + first_slot(mask);
                bf16_t* slot = row + static_cast<size_t>(k) * latent_dim;
                const uintptr_t base = (reinterpret_cast<uintptr_t>(slot + begin) + 127ULL) & ~127ULL;
                for (uintptr_t p = base + threadIdx.x * 128u;
                     p + 128u <= reinterpret_cast<uintptr_t>(slot + end); p += blockDim.x * 128u) {
                    sm121::discard_global_l2_128(reinterpret_cast<void*>(p));
                }
            }
        }
    }
}

__global__ void s16_moe_post_combine_rmsnorm3584_kernel(
    const float* __restrict__ reduced_latent_f32,
    const bf16_t* __restrict__ routed_norm_weight,
    bf16_t* __restrict__ out_normed_latent_bf16,
    uint32_t num_tokens,
    uint32_t latent_dim,
    float eps)
{
    __shared__ float sm_warp_sq[8];
    __shared__ float sm_inv_rms;

    const uint32_t m = blockIdx.x;
    if (m >= num_tokens) return;

    const uint32_t tid     = threadIdx.x; /* 256 threads = 8 warps */
    const uint32_t warp_id = tid >> 5u;
    const uint32_t lane    = tid & 31u;
    const float* src       = reduced_latent_f32 + static_cast<size_t>(m) * latent_dim;
    bf16_t* dst            = out_normed_latent_bf16 + static_cast<size_t>(m) * latent_dim;

    float sq = 0.0f;
    for (uint32_t d = tid; d < latent_dim; d += blockDim.x) {
        const float v = src[d];
        sq += v * v;
    }
    const float wsq = sm121::warp_sum_f32(sq);
    if (lane == 0u) sm_warp_sq[warp_id] = wsq;
    __syncthreads();

    if (warp_id == 0u) {
        float tot = (lane < 8u) ? sm_warp_sq[lane] : 0.0f;
        tot = sm121::warp_sum_f32(tot);
        if (lane == 0u) {
            sm_inv_rms = rsqrtf((tot / static_cast<float>(latent_dim)) + eps);
        }
    }
    __syncthreads();

    const float inv_rms = sm_inv_rms;
    for (uint32_t d = tid; d < latent_dim; d += blockDim.x) {
        dst[d] = bf16_t::from_float(src[d] * inv_rms * routed_norm_weight[d].to_float());
    }
}

/* ============================================================================
 * 5. Lossless BF16 (m16n8k16) & Opt-In MXFP8 2D-TMA (m16n8k32) Dense /
 *    shared_experts GEMMs with 2-Wave Wormhole HOST_NUMA Doorbell Epilogues,
 *    PLUS Narrow-M / Wave-Balanced LPDDR5x Ceiling Fast Paths!
 * ============================================================================ */

__device__ __forceinline__ void dev_write_gemm_out(float* dst, size_t idx, float val) {
    dst[idx] = val;
}

__device__ __forceinline__ void dev_write_gemm_out(bf16_t* dst, size_t idx, float val) {
    dst[idx] = bf16_t::from_float(val);
}

template <uint32_t Rows>
__device__ __forceinline__ float warp_sum_narrow_rows(float* acc, uint32_t lane) {
    static_assert(Rows > 0u && Rows <= 32u && (Rows & (Rows - 1u)) == 0u);
    if constexpr (Rows == 1u) {
        return sm121::warp_sum_f32(acc[0]);
    } else {
        #pragma unroll
        for (uint32_t half = Rows / 2u; half > 0u; half >>= 1u) {
            const uint32_t off = half * (32u / Rows);
            #pragma unroll
            for (uint32_t r = 0u; r < half; ++r) {
                const float x = acc[r];
                const float y = acc[r + half];
                const float other = __shfl_xor_sync(0xFFFFFFFFu, (lane & off) ? x : y, off);
                // Even when the high lane keeps the row, add the low
                // operand first, just as lane 0 does in the M=1 tree.
                acc[r] = (lane & off) ? other + y : x + other;
            }
        }
        float sum = acc[0];
        #pragma unroll
        for (uint32_t off = 16u / Rows; off > 0u; off >>= 1u) {
            sum += __shfl_xor_sync(0xFFFFFFFFu, sum, off);
        }
        return sum;
    }
}

template <typename OutT, uint32_t MAX_M, uint32_t CTA_WARPS, uint32_t SK_WARPS, bool SINGLE_SLICE, uint32_t kCols>
__global__ void s16_gemm_bf16_narrow_m_subtile_kernel(
    const bf16_t* __restrict__ a_bf16,
    const bf16_t* __restrict__ w_bf16,
    OutT* __restrict__ out_ptr,
    uint32_t M,
    uint32_t N,
    uint32_t K)
{
    static_assert(CTA_WARPS % SK_WARPS == 0u && (!SINGLE_SLICE || SK_WARPS == 1u));
    constexpr uint32_t kWidth = CTA_WARPS / SK_WARPS * kCols;
    constexpr bool kTranspose = SK_WARPS == 1u && MAX_M >= 8u;
    // An odd multiple of the rows read by one warp puts consecutive
    // columns on disjoint banks, including partial 8- and 12-row tiles.
    constexpr uint32_t kRowsPerWarp = 32u / kWidth;
    constexpr uint32_t kPitch = kTranspose
        ? (((MAX_M + kRowsPerWarp - 1u) / kRowsPerWarp) | 1u) * kRowsPerWarp : MAX_M;
    __shared__ Bf16NarrowMSubtileSmem<CTA_WARPS * kCols, kPitch> smem;
    static_assert(sizeof(smem) <= 101376, "GB10 sm_121a 99 KiB SMEM limit");

    const uint32_t tid        = threadIdx.x;
    const uint32_t warp_id    = tid >> 5u;
    const uint32_t lane       = tid & 31u;
    const uint32_t row_in_cta = warp_id / SK_WARPS;
    const uint32_t sk_id      = warp_id % SK_WARPS;
    const uint32_t n          = blockIdx.x * kWidth + row_in_cta * kCols;
    const uint32_t k_u4       = K >> 3u;
    const uint4* a_u4 = reinterpret_cast<const uint4*>(a_bf16);
    const uint4* w_u4 = reinterpret_cast<const uint4*>(w_bf16);
    float acc[kCols][MAX_M] = {};

    if (n < N) {
        // Keep small, repeatedly used matrices such as DSpark Markov W2 resident.
        const bool cache_w_in_l2 = static_cast<size_t>(N) * K * sizeof(bf16_t) <= sm121::kL2CacheBytes / 2u;
        const uint64_t evict_first = sm121::l2_policy_evict_first();
        constexpr bool kKeepA = MAX_M >= 4u && !SINGLE_SLICE;
        const uint64_t evict_last = kKeepA ? sm121::l2_policy_evict_last() : 0u;
        constexpr uint32_t stride = 32u * SK_WARPS;
        const uint32_t limit = SINGLE_SLICE ? min(32u, k_u4) : k_u4;
        [[maybe_unused]] constexpr uint32_t kUnroll = MAX_M == 1u && !SINGLE_SLICE ? 4u : 1u;
        #pragma unroll kUnroll
        for (uint32_t idx = sk_id * 32u + lane; idx < limit; idx += stride) {
            Bf16x8F32 w[kCols];
            #pragma unroll
            for (uint32_t j = 0u; j < kCols; ++j) {
                const size_t row = j == 0u ? n : min(n + j, N - 1u);
                const uint4* src = w_u4 + row * k_u4 + idx;
                w[j] = widen_bf16x8(cache_w_in_l2 ? __ldg(src) : sm121::ld_global_u4_pol(src, evict_first));
            }
            #pragma unroll
            for (uint32_t m = 0u; m < MAX_M; ++m) {
                // Clamp partial tiles for branch-free loads. Only valid outputs are stored.
                const uint4* src = a_u4 + static_cast<size_t>(min(m, M - 1u)) * k_u4 + idx;
                const auto a = widen_bf16x8(kKeepA ? sm121::ld_global_u4_pol(src, evict_last) : __ldg(src));
                #pragma unroll
                for (uint32_t j = 0u; j < kCols; ++j) {
                    acc[j][m] += dev_dot_bf16x8(a, w[j]);
                }
            }
        }
    }

    #pragma unroll
    for (uint32_t j = 0u; j < kCols; ++j) {
        constexpr uint32_t kGroup = MAX_M == 12u ? 4u : (MAX_M == 24u ? 8u : MAX_M);
        #pragma unroll
        for (uint32_t base = 0u; base < MAX_M; base += kGroup) {
            const float sum = warp_sum_narrow_rows<kGroup>(&acc[j][base], lane);
            const uint32_t m = base + lane / (32u / kGroup);
            if (lane % (32u / kGroup) == 0u && m < M) {
                if constexpr (SK_WARPS == 1u && !kTranspose) {
                    if (n + j < N) dev_write_gemm_out(out_ptr, static_cast<size_t>(m) * N + n + j, sum);
                } else {
                    smem.sm_red[warp_id * kCols + j][m] = sum;
                }
            }
        }
    }
    if constexpr (kTranspose) {
        __syncthreads();
        const uint32_t col = blockIdx.x * kWidth + tid % kWidth;
        #pragma unroll
        for (uint32_t m = tid / kWidth; m < MAX_M; m += 32u / kCols) {
            if (m < M && col < N) {
                dev_write_gemm_out(out_ptr, static_cast<size_t>(m) * N + col,
                                   smem.sm_red[tid % kWidth][m]);
            }
        }
    } else if constexpr (SK_WARPS > 1u) {
        __syncthreads();
        if (sk_id == 0u && lane < M) {
            #pragma unroll
            for (uint32_t j = 0u; j < kCols; ++j) {
                if (n + j < N) {
                    float sum = 0.0f;
                    #pragma unroll
                    for (uint32_t s = 0u; s < SK_WARPS; ++s) {
                        sum += smem.sm_red[(warp_id + s) * kCols + j][lane];
                    }
                    dev_write_gemm_out(out_ptr, static_cast<size_t>(lane) * N + n + j, sum);
                }
            }
        }
    }
}

/* 5D. Wave-Balanced MXFP8 x MXFP4 Fast Path (Quad-Vectorized uint4 BF16->MXFP8 + 128B Weight Cachelines) */
template <uint32_t MAX_M_ROWS, uint32_t N_WARPS, uint32_t SK_WARPS>
__global__ void s16_gemm_mxfp8_mxfp4_wavebal_f32_kernel(
    const bf16_t* __restrict__ act_bf16,
    const mxfp4_e2m1x2_t* __restrict__ wt_packed,
    const ue8m0_t* __restrict__ wt_sfatom,
    const uint8_t* __restrict__ wt_hybrid_blob,
    const uint32_t* __restrict__ wt_hybrid_offs,
    const InlineW2ScaleDesc* __restrict__ wt_inline_descs,
    float* __restrict__ out_f32,
    uint32_t M,
    uint32_t N,
    uint32_t K)
{
    static constexpr uint32_t kTotalWarps = N_WARPS * SK_WARPS;
    static constexpr uint32_t kNTile      = N_WARPS * 8u;
    static constexpr uint32_t kKbStep     = SK_WARPS * 8u;

    __shared__ Mxfp8Mxfp4WaveBalSmem<MAX_M_ROWS, N_WARPS, SK_WARPS> smem;
    static_assert(sizeof(Mxfp8Mxfp4WaveBalSmem<MAX_M_ROWS, N_WARPS, SK_WARPS>) <= 101376,
                  "GB10 sm_121a 99 KiB SMEM limit");

    const uint32_t n_tiles = gridDim.x;
    const uint32_t m_tiles = gridDim.y;
    uint32_t nt = blockIdx.x;
    uint32_t mt = blockIdx.y;
    if (m_tiles > 1u) {
        constexpr uint32_t kGroupN = 16u;
        const uint32_t linear = blockIdx.y * n_tiles + blockIdx.x;
        const uint32_t grp_sz = kGroupN * m_tiles;
        const uint32_t grp_id = linear / grp_sz;
        const uint32_t in_grp = linear % grp_sz;
        const uint32_t cur_gn = min(kGroupN, n_tiles - grp_id * kGroupN);
        nt = grp_id * kGroupN + (in_grp % cur_gn);
        mt = in_grp / cur_gn;
    }

    const uint32_t n_base = nt * kNTile;
    const uint32_t m_base = mt * MAX_M_ROWS;
    if (n_base >= N || m_base >= M) return;

    const uint32_t tid     = threadIdx.x;
    const uint32_t warp_id = tid >> 5u;
    const uint32_t lane    = tid & 31u;
    const uint32_t g       = lane >> 2u;
    const uint32_t t       = lane & 3u;

    const uint32_t n_warp  = warp_id / SK_WARPS;
    const uint32_t sk_id   = warp_id % SK_WARPS;
    const uint32_t m_valid = min(MAX_M_ROWS, M - m_base);

    const uint32_t k_blocks        = K >> 5u;
    const size_t   padded_k_blocks = sm121::dev_padded_k_blocks_4(k_blocks);
    const uint32_t g_n             = n_base + n_warp * 8u + g;
    const bool     n_valid         = (g_n < N);
    const uint4*   w_u4_ptr        = reinterpret_cast<const uint4*>(
        reinterpret_cast<const uint8_t*>(wt_packed) +
        static_cast<size_t>(n_valid ? g_n : 0u) * (K >> 1u));

    for (uint32_t idx = tid; idx < MAX_M_ROWS * (kKbStep * 32u); idx += kTotalWarps * 32u) {
        const uint32_t r = idx / (kKbStep * 32u);
        if (r >= m_valid) smem.sm_act_fp8[r][idx % (kKbStep * 32u)] = 0u;
    }
    for (uint32_t idx = tid; idx < MAX_M_ROWS * kKbStep; idx += kTotalWarps * 32u) {
        const uint32_t r = idx / kKbStep;
        if (r >= m_valid) smem.sm_act_sfa[r][idx % kKbStep] = 0x7Fu;
    }
    __syncthreads();

    float acc0_0 = 0.0f, acc1_0 = 0.0f, acc2_0 = 0.0f, acc3_0 = 0.0f;
    float acc0_1 = 0.0f, acc1_1 = 0.0f, acc2_1 = 0.0f, acc3_1 = 0.0f;

    for (uint32_t kb_cta = 0u; kb_cta < k_blocks; kb_cta += kKbStep) {
        const uint32_t kb_w = kb_cta + sk_id * 8u;
        uint4 w_lo = make_uint4(0u, 0u, 0u, 0u);
        uint4 w_hi = make_uint4(0u, 0u, 0u, 0u);
        uint32_t sfb_lo = 0x7F7F7F7Fu;
        uint32_t sfb_hi = 0x7F7F7F7Fu;
        if (n_valid && kb_w < k_blocks) {
            if ((kb_w + t) < k_blocks)      w_lo = __ldg(w_u4_ptr + kb_w + t);
            if ((kb_w + 4u + t) < k_blocks) w_hi = __ldg(w_u4_ptr + kb_w + 4u + t);
            sfb_lo = load_w2_4scales(
                wt_inline_descs, wt_sfatom, padded_k_blocks,
                wt_hybrid_blob, wt_hybrid_offs, g_n, g_n, kb_w);
            if ((kb_w + 4u) < k_blocks) {
                sfb_hi = load_w2_4scales(
                    wt_inline_descs, wt_sfatom, padded_k_blocks,
                    wt_hybrid_blob, wt_hybrid_offs, g_n, g_n, kb_w + 4u);
            }
        }

        const uint32_t total_row_chunks = m_valid * SK_WARPS;
        for (uint32_t rc = warp_id; rc < total_row_chunks; rc += kTotalWarps) {
            const uint32_t mr     = rc / SK_WARPS;
            const uint32_t chunk  = rc % SK_WARPS;
            const uint32_t kb_blk = kb_cta + chunk * 8u + g;
            const bool blk_valid  = (kb_blk < k_blocks);
            uint4 v8 = make_uint4(0u, 0u, 0u, 0u);
            if (blk_valid) {
                const uint4* row_u4 = reinterpret_cast<const uint4*>(
                    act_bf16 + static_cast<size_t>(m_base + mr) * K + kb_blk * 32u);
                v8 = __ldg(row_u4 + t);
            }
            /* Execute warp shuffle uniformly across all 32 lanes (never inside divergent if!) */
            uint2 q8 = make_uint2(0u, 0u);
            uint8_t sc = 0x7Fu;
            sm121::quad_quantize_8x_block32_bf16_to_mxfp8(v8, q8, sc);
            if (!blk_valid) {
                q8 = make_uint2(0u, 0u);
                sc = 0x7Fu;
            }
            *reinterpret_cast<uint2*>(&smem.sm_act_fp8[mr][(chunk * 8u + g) * 32u + t * 8u]) = q8;
            if (t == 0u) smem.sm_act_sfa[mr][chunk * 8u + g] = sc;
        }
        __syncthreads();

        const uint32_t rem_w = (kb_w < k_blocks) ? min(8u, k_blocks - kb_w) : 0u;
        const uint32_t sm_b_base = sk_id * 8u;

        auto mma_4blks = [&](const uint4& w_u4, uint32_t sfb_pk, uint32_t b_off) {
            #pragma unroll
            for (uint32_t ks = 0u; ks < 4u; ++ks) {
                if ((b_off + ks) < rem_w) {
                    const uint32_t p_nib = shuffle_extract_mxfp4_lane_blk(w_u4, g, t, ks);
                    uint32_t w_b0 = 0u, w_b1 = 0u;
                    sm121::expand_8fp4_to_mxf8f6f4_b(p_nib, w_b0, w_b1);

                    const uint32_t a_col = (sm_b_base + b_off + ks) * 32u;
                    const uint32_t a0_0 = *reinterpret_cast<const uint32_t*>(&smem.sm_act_fp8[g][a_col + t * 4u]);
                    const uint32_t a1_0 = *reinterpret_cast<const uint32_t*>(&smem.sm_act_fp8[g + 8u][a_col + t * 4u]);
                    const uint32_t a2_0 = *reinterpret_cast<const uint32_t*>(&smem.sm_act_fp8[g][a_col + 16u + t * 4u]);
                    const uint32_t a3_0 = *reinterpret_cast<const uint32_t*>(&smem.sm_act_fp8[g + 8u][a_col + 16u + t * 4u]);
                    const uint32_t sfa_0 = *reinterpret_cast<const uint32_t*>(&smem.sm_act_sfa[(t & 1u) ? (g + 8u) : g][sm_b_base + b_off]);

                    if (ks == 0u)      sm121::mma_m16n8k32_mxf8f4<0u, 0u>(acc0_0, acc1_0, acc2_0, acc3_0, a0_0, a1_0, a2_0, a3_0, w_b0, w_b1, sfa_0, sfb_pk);
                    else if (ks == 1u) sm121::mma_m16n8k32_mxf8f4<1u, 1u>(acc0_0, acc1_0, acc2_0, acc3_0, a0_0, a1_0, a2_0, a3_0, w_b0, w_b1, sfa_0, sfb_pk);
                    else if (ks == 2u) sm121::mma_m16n8k32_mxf8f4<2u, 2u>(acc0_0, acc1_0, acc2_0, acc3_0, a0_0, a1_0, a2_0, a3_0, w_b0, w_b1, sfa_0, sfb_pk);
                    else               sm121::mma_m16n8k32_mxf8f4<3u, 3u>(acc0_0, acc1_0, acc2_0, acc3_0, a0_0, a1_0, a2_0, a3_0, w_b0, w_b1, sfa_0, sfb_pk);

                    if constexpr (MAX_M_ROWS == 32u) {
                        if (m_valid > 16u) {
                            const uint32_t a0_1 = *reinterpret_cast<const uint32_t*>(&smem.sm_act_fp8[16u + g][a_col + t * 4u]);
                            const uint32_t a1_1 = *reinterpret_cast<const uint32_t*>(&smem.sm_act_fp8[24u + g][a_col + t * 4u]);
                            const uint32_t a2_1 = *reinterpret_cast<const uint32_t*>(&smem.sm_act_fp8[16u + g][a_col + 16u + t * 4u]);
                            const uint32_t a3_1 = *reinterpret_cast<const uint32_t*>(&smem.sm_act_fp8[24u + g][a_col + 16u + t * 4u]);
                            const uint32_t sfa_1 = *reinterpret_cast<const uint32_t*>(&smem.sm_act_sfa[(t & 1u) ? (24u + g) : (16u + g)][sm_b_base + b_off]);

                            if (ks == 0u)      sm121::mma_m16n8k32_mxf8f4<0u, 0u>(acc0_1, acc1_1, acc2_1, acc3_1, a0_1, a1_1, a2_1, a3_1, w_b0, w_b1, sfa_1, sfb_pk);
                            else if (ks == 1u) sm121::mma_m16n8k32_mxf8f4<1u, 1u>(acc0_1, acc1_1, acc2_1, acc3_1, a0_1, a1_1, a2_1, a3_1, w_b0, w_b1, sfa_1, sfb_pk);
                            else if (ks == 2u) sm121::mma_m16n8k32_mxf8f4<2u, 2u>(acc0_1, acc1_1, acc2_1, acc3_1, a0_1, a1_1, a2_1, a3_1, w_b0, w_b1, sfa_1, sfb_pk);
                            else               sm121::mma_m16n8k32_mxf8f4<3u, 3u>(acc0_1, acc1_1, acc2_1, acc3_1, a0_1, a1_1, a2_1, a3_1, w_b0, w_b1, sfa_1, sfb_pk);
                        }
                    }
                }
            }
        };

        if (rem_w > 0u) mma_4blks(w_lo, sfb_lo, 0u);
        if (rem_w > 4u) mma_4blks(w_hi, sfb_hi, 4u);
        __syncthreads();
    }

    const uint32_t c0_loc = n_warp * 8u + 2u * t;
    const uint32_t c1_loc = c0_loc + 1u;
    if constexpr (SK_WARPS == 1u) {
        const uint32_t c0 = n_base + c0_loc, c1 = n_base + c1_loc;
        const uint32_t r0_0 = m_base + g, r1_0 = r0_0 + 8u;
        if (r0_0 < M) {
            if (c0 < N) out_f32[static_cast<size_t>(r0_0) * N + c0] = acc0_0;
            if (c1 < N) out_f32[static_cast<size_t>(r0_0) * N + c1] = acc1_0;
        }
        if (r1_0 < M) {
            if (c0 < N) out_f32[static_cast<size_t>(r1_0) * N + c0] = acc2_0;
            if (c1 < N) out_f32[static_cast<size_t>(r1_0) * N + c1] = acc3_0;
        }
        if constexpr (MAX_M_ROWS == 32u) {
            if (m_valid > 16u) {
                const uint32_t r0_1 = m_base + 16u + g, r1_1 = r0_1 + 8u;
                if (r0_1 < M) {
                    if (c0 < N) out_f32[static_cast<size_t>(r0_1) * N + c0] = acc0_1;
                    if (c1 < N) out_f32[static_cast<size_t>(r0_1) * N + c1] = acc1_1;
                }
                if (r1_1 < M) {
                    if (c0 < N) out_f32[static_cast<size_t>(r1_1) * N + c0] = acc2_1;
                    if (c1 < N) out_f32[static_cast<size_t>(r1_1) * N + c1] = acc3_1;
                }
            }
        }
    } else {
        smem.sm_red[sk_id][g][c0_loc]      = acc0_0;
        smem.sm_red[sk_id][g][c1_loc]      = acc1_0;
        smem.sm_red[sk_id][g + 8u][c0_loc] = acc2_0;
        smem.sm_red[sk_id][g + 8u][c1_loc] = acc3_0;
        if constexpr (MAX_M_ROWS == 32u) {
            smem.sm_red[sk_id][16u + g][c0_loc] = acc0_1;
            smem.sm_red[sk_id][16u + g][c1_loc] = acc1_1;
            smem.sm_red[sk_id][24u + g][c0_loc] = acc2_1;
            smem.sm_red[sk_id][24u + g][c1_loc] = acc3_1;
        }
        __syncthreads();

        for (uint32_t idx = tid; idx < m_valid * kNTile; idx += kTotalWarps * 32u) {
            const uint32_t mr = idx / kNTile;
            const uint32_t nc = idx % kNTile;
            if ((n_base + nc) < N) {
                float sum = 0.0f;
                #pragma unroll
                for (uint32_t s = 0u; s < SK_WARPS; ++s) sum += smem.sm_red[s][mr][nc];
                out_f32[static_cast<size_t>(m_base + mr) * N + n_base + nc] = sum;
            }
        }
    }
}

// A and W retain row boundaries. Each shared-memory row holds one K tile (64
// elements), partitioned into 16-byte vectors. Swizzle the low vector index
// by the row so ldmatrix accesses a different bank group in every lane.
template <bool MX>
__device__ __forceinline__ uint32_t dense_vec_index(uint32_t row, uint32_t vec)
{
    constexpr uint32_t kVecs = MX ? 4u : 8u;
    return row * kVecs + (vec ^ (row & (kVecs - 1u)));
}

template <bool MX, uint32_t Rows, uint32_t Threads>
__device__ __forceinline__ void dense_stage(
    uint4* tile, const uint8_t* src, uint32_t first_row, uint32_t total_rows,
    uint32_t k, uint32_t K)
{
    constexpr uint32_t kVecs = MX ? 4u : 8u;
    constexpr uint32_t kBytes = MX ? 1u : 2u;
    #pragma unroll
    for (uint32_t i = 0; i < Rows * kVecs; i += Threads) {
        const uint32_t idx = i + threadIdx.x;
        if (idx < Rows * kVecs) {
            const uint32_t r = idx / kVecs, c = idx % kVecs;
            const uint32_t col = k + c * (16u / kBytes);
            const bool valid = first_row + r < total_rows && col < K;
            const uint8_t* addr = valid
                ? src + (static_cast<size_t>(first_row + r) * K + col) * kBytes : src;
            uint4* dst = tile + dense_vec_index<MX>(r, c);
#ifdef __CUDA_ARCH__
            const uint32_t sm = static_cast<uint32_t>(__cvta_generic_to_shared(dst));
            asm volatile("cp.async.cg.shared.global [%0], [%1], 16, %2;"
                         :: "r"(sm), "l"(addr), "r"(valid ? 16u : 0u) : "memory");
#else
            *dst = valid ? *reinterpret_cast<const uint4*>(addr) : uint4{};
#endif
        }
    }
}

// Load either an m16 A fragment or two adjacent n8 B fragments. Both
// operands use the same four 8-row panels, ordered low-K then high-K.
template <bool MX>
__device__ __forceinline__ uint4 dense_fragment(
    const uint4* tile, uint32_t row, uint32_t step, uint32_t lane)
{
    const uint32_t i = dense_vec_index<MX>(row + (lane & 15u), step * 2u + (lane >> 4u));
    return mma_ldmatrix_x4(tile + i);
}

__device__ __forceinline__ void dense_store(
    const FusedSplitOutDesc& dst, uint32_t row, uint32_t col, float x)
{
    if (dst.add_f32) {
        const uint32_t stride = dst.add_stride ? dst.add_stride : dst.total_cols;
        x += dst.add_f32[static_cast<size_t>(row) * stride + col];
    }
    if (dst.num_outs == 1u) {
        const size_t offset = static_cast<size_t>(row) * dst.total_cols + col;
        if (dst.dst_is_f32[0]) dev_write_gemm_out(static_cast<float*>(dst.dst[0]), offset, x);
        else dev_write_gemm_out(static_cast<bf16_t*>(dst.dst[0]), offset, x);
        return;
    }
    #pragma unroll 1
    for (uint32_t i = 0u; i < dst.num_outs; ++i) {
        const uint32_t local = col - dst.col_offs[i];
        if (local < dst.cols[i]) {
            const size_t offset = static_cast<size_t>(row) * dst.cols[i] + local;
            if (dst.dst_is_f32[i]) dev_write_gemm_out(static_cast<float*>(dst.dst[i]), offset, x);
            else dev_write_gemm_out(static_cast<bf16_t*>(dst.dst[i]), offset, x);
            return;
        }
    }
}

__device__ __forceinline__ void dense_mxfp8_transpose_b(uint4& lo, uint4& hi, uint32_t lane, bool prepacked)
{
    // Each octet fetched 128 B from each of two rows. Bit 2 assigns each
    // quad its own row. Bits 1:0 transpose the four words of each vector.
    mma_lane_exchange<4u>(lo.x, hi.x, lane);
    mma_lane_exchange<4u>(lo.y, hi.y, lane);
    mma_lane_exchange<4u>(lo.z, hi.z, lane);
    mma_lane_exchange<4u>(lo.w, hi.w, lane);
    if (prepacked) return; // Each K64 vector already holds one MMA lane.
    mma_lane_exchange<2u>(lo.x, lo.z, lane);
    mma_lane_exchange<2u>(lo.y, lo.w, lane);
    mma_lane_exchange<2u>(hi.x, hi.z, lane);
    mma_lane_exchange<2u>(hi.y, hi.w, lane);
    mma_lane_exchange<1u>(lo.x, lo.y, lane);
    mma_lane_exchange<1u>(lo.z, lo.w, lane);
    mma_lane_exchange<1u>(hi.x, hi.y, lane);
    mma_lane_exchange<1u>(hi.z, hi.w, lane);
    // Lane 4*g+t now holds words t and 4+t of each block of row g,
    // in order (lo.x,lo.y), (lo.z,lo.w), (hi.x,hi.y), (hi.z,hi.w).
}

// Eight lanes issue one contiguous 128 B request per row. This retains
// every row/slice base, including unaligned N tails. A lone K32 is stored
// unpermuted even in a prepacked matrix.
__device__ __forceinline__ void dense_load_octet(
    const fp8_e4m3_t* w, uint32_t pair, uint32_t N, uint32_t kb, uint32_t K,
    uint32_t lane, uint64_t policy, bool prepacked, uint4& lo, uint4& hi)
{
    lo = hi = uint4{};
    const uint32_t k = kb * 32u + (lane & 7u) * 16u;
    if (pair >= N) return;
    const auto* row = w + size_t(pair) * K;
    if (prepacked && (K & 63u) && (k & ~63u) == K - 32u) {
        const auto* p = reinterpret_cast<const uint32_t*>(row + K - 32u) + (lane & 3u);
        lo = make_uint4(__ldg(p), __ldg(p + 4u), 0u, 0u);
        if (pair + 1u < N) {
            p += K / 4u;
            hi = make_uint4(__ldg(p), __ldg(p + 4u), 0u, 0u);
        }
    } else if (k < K) {
        lo = sm121::ld_global_u4_pol(reinterpret_cast<const uint4*>(row + k), policy);
        if (pair + 1u < N)
            hi = sm121::ld_global_u4_pol(reinterpret_cast<const uint4*>(row + K + k), policy);
    }
}

// One warp consumes four consecutive K blocks of eight weight rows.
// Each split owns a different 128-byte K stripe of A. Its N warps load
// that stripe just once. A single consumer needs only warp synchronization.
template <uint32_t Rows, uint32_t NWarps, uint32_t Splits>
__global__
#ifdef __CUDACC__
__launch_bounds__(NWarps * Splits * 32u)
#endif
void s16_dense_mx_fast_decode_kernel(
    const fp8_e4m3_t* __restrict__ a, const ue8m0_t* __restrict__ a_sc,
    const fp8_e4m3_t* __restrict__ w, const ue8m0_t* __restrict__ w_sc,
    const __grid_constant__ FusedSplitOutDesc out, uint32_t M, uint32_t K)
{
    constexpr uint32_t cols = NWarps * 8u;
    constexpr uint32_t threads = NWarps * Splits * 32u;
    // With eight independent splits, ping-pong the low/high K64 halves
    // inside each warp to stay below the static 48 KiB CTA limit.
    constexpr bool half_stage = Splits == 8u;
    constexpr uint32_t vecs = half_stage ? 4u : 8u;
    constexpr uint32_t step = 4u * Splits;
    static_assert(Rows == 4u || Rows == 8u || Rows == 16u || Rows == 32u);
    constexpr uint32_t fragments = (Rows + 15u) / 16u;
    __shared__ uint4 act[2][Splits][Rows * vecs];
    const uint32_t warp = threadIdx.x >> 5u, lane = threadIdx.x & 31u;
    const uint32_t sk = warp / NWarps, nw = warp % NWarps;
    const uint32_t g = lane >> 2u, t = lane & 3u;
    const uint32_t first = blockIdx.y * Rows, valid = min(Rows, M - first);
    const uint32_t n = blockIdx.x * cols, col = n + 8u * nw + g;
    const uint32_t pair = col & ~1u;
    const uint32_t blocks = K >> 5u;
    const size_t stride = sm121::dev_padded_k_blocks_4(blocks);
    const uint64_t evict_first = sm121::l2_policy_evict_first();
    float4 acc[fragments]{};
    const auto stage_a = [&](uint32_t stage, uint32_t kb) {
        // Swizzle the 16-byte vectors of a row for ldmatrix.x4.
        // Ragged M tiles clamp fragment addresses to the last staged row.
        #pragma unroll
        for (uint32_t i = 0u; i < Rows * vecs; i += NWarps * 32u) {
            const uint32_t idx = i + nw * 32u + lane;
            const uint32_t r = idx / vecs, vec = idx % vecs;
            const uint32_t k = kb * 32u + vec * 16u;
            if (r >= valid || k >= K) continue;
            const auto* src = a + static_cast<size_t>(first + r) * K + k;
            auto* dst = act[stage][sk] + dense_vec_index<half_stage>(r, vec);
#ifdef __CUDA_ARCH__
            const uint32_t sm = static_cast<uint32_t>(__cvta_generic_to_shared(dst));
            asm volatile("cp.async.cg.shared.global [%0], [%1], 16;"
                         :: "r"(sm), "l"(src) : "memory");
#else
            *dst = *reinterpret_cast<const uint4*>(src);
#endif
        }
#ifdef __CUDA_ARCH__
        asm volatile("cp.async.commit_group;" ::: "memory");
#endif
    };
    const auto wait_a = [&]() {
#ifdef __CUDA_ARCH__
        asm volatile("cp.async.wait_group 0;" ::: "memory");
#endif
        if constexpr (NWarps == 1u) __syncwarp();
        else __syncthreads();
    };
    uint4 next_lo, next_hi;
    dense_load_octet(w, pair, out.total_cols, sk * 4u, K, lane, evict_first,
                     out.prepacked, next_lo, next_hi);
    stage_a(0u, sk * 4u);
    for (uint32_t base = 0u; base < blocks; base += step) {
        const uint32_t stage = (base / step) & 1u;
        const uint32_t kb = base + sk * 4u;
        uint4 lo = next_lo, hi = next_hi;
        // Keep two stripes in flight before the current transpose and MMA.
        if (base + step < blocks)
            dense_load_octet(w, pair, out.total_cols, kb + step, K, lane, evict_first,
                             out.prepacked, next_lo, next_hi);
        const uint32_t sb = kb < blocks && col < out.total_cols
            ? __ldg(reinterpret_cast<const uint32_t*>(w_sc + col * stride + kb)) : 0x7f7f7f7fu;
        uint32_t sa[fragments]{};
        #pragma unroll
        for (uint32_t i = 0u; i < fragments; ++i) {
            const uint32_t row = first + i * 16u + g + (t & 1u) * 8u;
            if (kb < blocks && row < M)
                sa[i] = __ldg(reinterpret_cast<const uint32_t*>(a_sc + row * stride + kb));
        }
        dense_mxfp8_transpose_b(lo, hi, lane, out.prepacked);
        // Even an incomplete final stripe participates in all CTA
        // barriers. No off-row weight or scale load crosses a K tail.
        const auto mma = [&]<uint16_t ks>(uint32_t b0, uint32_t b1) {
            if (kb + ks >= blocks) return;
            const auto* tile = act[half_stage ? ks / 2u : stage][sk];
            const uint32_t v = (2u * ks) % vecs + (lane >> 4u);
            #pragma unroll
            for (uint32_t i = 0u; i < fragments; ++i) {
                if (i * 16u >= valid) continue;
                const uint32_t r = min(i * 16u + (lane & 15u), valid - 1u);
                const auto x = mma_ldmatrix_x4(tile + dense_vec_index<half_stage>(r, v));
                auto& d = acc[i];
                sm121::mma_m16n8k32_mxf8f8<ks, ks>(
                    d.x, d.y, d.z, d.w, x.x, x.y, x.z, x.w, b0, b1, sa[i], sb);
            }
        };
        wait_a();
        if constexpr (half_stage) stage_a(1u, kb + 2u);
        else if (base + step < blocks) stage_a(stage ^ 1u, kb + step);
        mma.template operator()<0u>(lo.x, lo.y);
        mma.template operator()<1u>(lo.z, lo.w);
        if constexpr (half_stage) {
            wait_a();
            if (base + step < blocks) stage_a(0u, kb + step);
        }
        mma.template operator()<2u>(hi.x, hi.y);
        mma.template operator()<3u>(hi.z, hi.w);
    }
    const uint32_t c = nw * 8u + 2u * t;
    if constexpr (Splits == 1u) {
        #pragma unroll
        for (uint32_t i = 0u; i < fragments; ++i) {
            const auto d = acc[i];
            const uint32_t r = first + i * 16u + g;
            if (r < M && n + c < out.total_cols) dense_store(out, r, n + c, d.x);
            if (r < M && n + c + 1u < out.total_cols) dense_store(out, r, n + c + 1u, d.y);
            if (r + 8u < M && n + c < out.total_cols) dense_store(out, r + 8u, n + c, d.z);
            if (r + 8u < M && n + c + 1u < out.total_cols) dense_store(out, r + 8u, n + c + 1u, d.w);
        }
    } else {
        __shared__ float sums[Splits][Rows][cols];
        static_assert(sizeof(act) + sizeof(sums) <= 49152u);
        const uint32_t slot = c ^ (8u * (g % NWarps));
        #pragma unroll
        for (uint32_t i = 0u; i < fragments; ++i) {
            const uint32_t r = i * 16u + g;
            const auto d = acc[i];
            if (r < Rows) *reinterpret_cast<float2*>(&sums[sk][r][slot]) = make_float2(d.x, d.y);
            if constexpr (Rows > 8u)
                *reinterpret_cast<float2*>(&sums[sk][r + 8u][slot]) = make_float2(d.z, d.w);
        }
        __syncthreads();
        for (uint32_t i = threadIdx.x; i < valid * cols; i += threads) {
            const uint32_t row = i / cols, j = i % cols;
            const uint32_t src = j ^ (8u * (row % NWarps));
            float x = sums[0][row][src];
            #pragma unroll
            for (uint32_t p = 1u; p < Splits; ++p) x += sums[p][row][src];
            if (n + j < out.total_cols) dense_store(out, first + row, n + j, x);
        }
    }
}

template <bool MX, uint32_t TileM, uint32_t TileN, uint32_t WarpM>
__global__ void s16_gemm_dense_two_stage_kernel(
    const uint8_t* __restrict__ a, const ue8m0_t* __restrict__ a_sc,
    const uint8_t* __restrict__ w, const ue8m0_t* __restrict__ w_sc,
    const __grid_constant__ FusedSplitOutDesc out, uint32_t M, uint32_t K)
{
    constexpr uint32_t kThreads = (TileM / WarpM) * (TileN / 32u) * 32u;
    constexpr uint32_t kM = WarpM / 16u;
    constexpr uint32_t kVecs = MX ? 4u : 8u;
    constexpr uint32_t kSteps = MX ? 2u : 4u;
    __shared__ uint4 tile[2][(TileM + TileN) * kVecs];
    static_assert(sizeof(tile) <= 49152u);
    const uint32_t N = out.total_cols;
    const uint32_t m = blockIdx.y * TileM, n = blockIdx.x * TileN;
    const uint32_t warp = threadIdx.x >> 5u, lane = threadIdx.x & 31u;
    const uint32_t wm = warp / (TileN / 32u) * WarpM;
    const uint32_t wn = warp % (TileN / 32u) * 32u;
    const uint32_t group = lane >> 2u, pair = (lane & 3u) * 2u;
    float4 acc[kM][4]{};
    const auto load = [&](uint32_t stage, uint32_t k) {
        dense_stage<MX, TileM, kThreads>(tile[stage], a, m, M, k, K);
        dense_stage<MX, TileN, kThreads>(tile[stage] + TileM * kVecs, w, n, N, k, K);
#ifdef __CUDA_ARCH__
        asm volatile("cp.async.commit_group;" ::: "memory");
#endif
    };
    load(0u, 0u);
    for (uint32_t k = 0u; k < K; k += 64u) {
        const uint32_t stage = (k >> 6u) & 1u;
        uint32_t sa[kM]{}, sb[4]{};
        if constexpr (MX) {
            const size_t stride = sm121::dev_padded_k_blocks_4(K >> 5u);
            #pragma unroll
            for (uint32_t i = 0; i < kM; ++i) {
                const uint32_t row = min(m + wm + 16u * i + group + (lane & 1u) * 8u, M - 1u);
                sa[i] = __ldg(reinterpret_cast<const uint16_t*>(a_sc + row * stride + (k >> 5u)));
            }
            #pragma unroll
            for (uint32_t j = 0; j < 4u; ++j) {
                const uint32_t row = min(n + wn + 8u * j + group, N - 1u);
                sb[j] = __ldg(reinterpret_cast<const uint16_t*>(w_sc + row * stride + (k >> 5u)));
            }
        }
#ifdef __CUDA_ARCH__
        asm volatile("cp.async.wait_group 0;" ::: "memory");
#endif
        __syncthreads();
        // The barrier also releases the previous stage. Copy the next
        // operands while this stage's fragments are being consumed.
        if (k + 64u < K) load(stage ^ 1u, k + 64u);
        if (MX && out.prepacked && k + 64u <= K) {
            // The cp.async swizzle moves whole vectors, so each lane can
            // load both K32 B operands directly without a transpose.
            uint4 b[4];
            #pragma unroll
            for (uint32_t j = 0; j < 4u; ++j)
                b[j] = tile[stage][TileM * kVecs +
                    dense_vec_index<true>(wn + 8u * j + group, lane & 3u)];
            #pragma unroll
            for (uint32_t step = 0; step < 2u; ++step) {
                #pragma unroll
                for (uint32_t i = 0; i < kM; ++i) {
                    const uint4 x = dense_fragment<true>(tile[stage], wm + i * 16u, step, lane);
                    #pragma unroll
                    for (uint32_t j = 0; j < 4u; ++j) {
                        auto& d = acc[i][j];
                        const auto y = b[j];
                        sm121::mma_m16n8k32_mxf8f8(d.x, d.y, d.z, d.w,
                            x.x, x.y, x.z, x.w, step ? y.z : y.x, step ? y.w : y.y,
                            sa[i] >> (8u * step), sb[j] >> (8u * step));
                    }
                }
            }
            continue;
        }
        #pragma unroll
        for (uint32_t step = 0; step < kSteps; ++step) {
            uint4 b[2];
            #pragma unroll
            for (uint32_t j = 0; j < 2u; ++j)
                b[j] = dense_fragment<MX>(tile[stage] + TileM * kVecs, wn + j * 16u, step, lane);
            #pragma unroll
            for (uint32_t i = 0; i < kM; ++i) {
                const uint4 x = dense_fragment<MX>(tile[stage], wm + i * 16u, step, lane);
                #pragma unroll
                for (uint32_t j = 0; j < 4u; ++j) {
                    auto& d = acc[i][j];
                    const uint4 y = b[j >> 1u];
                    const uint32_t lo = (j & 1u) ? y.y : y.x, hi = (j & 1u) ? y.w : y.z;
                    if constexpr (MX) {
                        sm121::mma_m16n8k32_mxf8f8(d.x, d.y, d.z, d.w,
                            x.x, x.y, x.z, x.w, lo, hi, sa[i] >> (8u * step), sb[j] >> (8u * step));
                    } else {
                        sm121::mma_m16n8k16_bf16(d.x, d.y, d.z, d.w, x.x, x.y, x.z, x.w, lo, hi);
                    }
                }
            }
        }
    }
    // Resolve a column once for every output row. Each lane owns two
    // adjacent columns, which may straddle a split (e.g. a 6-head gate).
    #pragma unroll 1
    for (uint32_t segment = 0; segment < out.num_outs; ++segment) {
        const uint32_t begin = out.col_offs[segment], width = out.cols[segment];
        if (n + wn >= begin + width || n + wn + 32u <= begin) continue;
        #pragma unroll
        for (uint32_t j = 0; j < 4u; ++j) {
            const uint32_t c = n + wn + j * 8u + pair - begin;
            #pragma unroll
            for (uint32_t i = 0; i < kM; ++i) {
                const float4 d = acc[i][j];
                #pragma unroll
                for (uint32_t half = 0; half < 2u; ++half) {
                    const uint32_t r = m + wm + i * 16u + group + 8u * half;
                    if (r >= M) continue;
                    float x = half ? d.z : d.x, y = half ? d.w : d.y;
                    if (out.add_f32) {
                        const uint32_t stride = out.add_stride ? out.add_stride : N;
                        const size_t offset = static_cast<size_t>(r) * stride + (n + wn + j * 8u + pair);
                        if (c < width) x += out.add_f32[offset];
                        if (c + 1u < width) y += out.add_f32[offset + 1u];
                    }
                    const size_t base = size_t(sp_ffn_output_row(r, M, out.sp_split_rows)) * width;
                    if (out.dst_is_f32[segment]) {
                        auto* p = static_cast<float*>(out.dst[segment]);
                        if (c < width) p[base + c] = x;
                        if (c + 1u < width) p[base + (c + 1u)] = y;
                    } else {
                        auto* p = static_cast<bf16_t*>(out.dst[segment]);
                        if (c < width) p[base + c] = bf16_t::from_float(x);
                        if (c + 1u < width) p[base + (c + 1u)] = bf16_t::from_float(y);
                    }
                }
            }
        }
    }
}

/* 5E. Dense MXFP8. Optional K64 B packing leaves scales and row strides unchanged. */
__global__ void s16_quantize_bf16_weight_to_mxfp8_rowmajor_kernel(
    const bf16_t* __restrict__ src,
    fp8_e4m3_t* __restrict__ dst,
    ue8m0_t* __restrict__ scales,
    uint32_t N,
    uint32_t K, bool prepacked)
{
    const uint32_t row = blockIdx.x * 4u + (threadIdx.x >> 5u);
    if (row >= N) return;  // Warp-uniform, including the last CTA.
    const uint32_t g = (threadIdx.x & 31u) >> 2u;
    const uint32_t t = threadIdx.x & 3u;
    const uint32_t blocks = K >> 5u;
    const size_t stride = sm121::dev_padded_k_blocks_4(blocks);
    for (uint32_t base = blockIdx.y * 8u; base < blocks; base += gridDim.y * 8u) {
        const uint32_t kb = base + g;
        const size_t off = static_cast<size_t>(row) * K + kb * 32u + t * 8u;
        uint4 v{};
        if (kb < blocks) v = __ldg(reinterpret_cast<const uint4*>(src + off));
        uint2 q;
        uint8_t sc;
        sm121::quad_quantize_8x_block32_bf16_to_mxfp8(v, q, sc);
        if (prepacked && (kb | 1u) < blocks) {
            auto* words = reinterpret_cast<uint32_t*>(dst + static_cast<size_t>(row) * K);
            const uint32_t j = kb * 8u + 2u * t;
            words[mx_b_word(j)] = q.x;
            words[mx_b_word(j + 1u)] = q.y;
        } else if (kb < blocks) {
            *reinterpret_cast<uint2*>(dst + off) = q;
        }
        if (t == 0u && kb < stride) {
            scales[row * stride + kb] = ue8m0_t{kb < blocks ? sc : uint8_t{0x7Fu}};
        }
    }
}

template <uint16_t ks>
__device__ __forceinline__ void dense_mxfp8_mma(
    float4& d, const uint32_t (*a)[36], uint32_t m0, uint32_t last_row, uint32_t lane,
    uint32_t b0, uint32_t b1, uint32_t sfa, uint32_t sfb)
{
    // The four 8x16-byte matrices start at (row,byte) = (0,0), (8,0),
    // (0,16), (8,16). Unstored M tails reuse the final initialized row.
    uint4 frag;
#ifdef __CUDA_ARCH__
    const uint32_t row = min(m0 + (lane & 15u), last_row);
    const uint32_t* src = &a[row][ks * 8u + (lane >> 4u) * 4u];
    const uint32_t addr = static_cast<uint32_t>(__cvta_generic_to_shared(src));
    asm volatile("ldmatrix.sync.aligned.m8n8.x4.shared.b16 {%0,%1,%2,%3}, [%4];"
                 : "=r"(frag.x), "=r"(frag.y), "=r"(frag.z), "=r"(frag.w) : "r"(addr) : "memory");
#else
    const uint32_t r = m0 + (lane >> 2u);
    const uint32_t* top = a[min(r, last_row)] + ks * 8u + (lane & 3u);
    const uint32_t* bot = a[min(r + 8u, last_row)] + ks * 8u + (lane & 3u);
    frag = make_uint4(top[0], bot[0], top[4], bot[4]);
#endif
    sm121::mma_m16n8k32_mxf8f8<ks, ks>(
        d.x, d.y, d.z, d.w, frag.x, frag.y, frag.z, frag.w, b0, b1, sfa, sfb);
}

template <typename OutT, uint32_t MAX_M_ROWS, uint32_t N_WARPS, uint32_t SK_WARPS>
__global__ void s16_gemm_mxfp8_mxfp8_wavebal_kernel(
    const bf16_t* __restrict__ act,
    const fp8_e4m3_t* __restrict__ wt,
    const ue8m0_t* __restrict__ wt_scales_rm,
    OutT* __restrict__ out,
    uint32_t M,
    uint32_t N,
    uint32_t K,
    uint32_t n_tile, bool prepacked)
{
    constexpr uint32_t kMTiles = MAX_M_ROWS / 16u;
    constexpr uint32_t kThreads = N_WARPS * SK_WARPS * 32u;
    __shared__ Mxfp8Mxfp8WaveBalSmem<MAX_M_ROWS, N_WARPS, SK_WARPS> smem;
    static_assert(sizeof(smem) <= 101376, "GB10 sm_121a 99 KiB SMEM limit");

    // Sweep M within groups of 16 N tiles to reuse prefill weights in L2.
    uint32_t nt = blockIdx.x, mt = blockIdx.y;
    if (gridDim.y > 1u) {
        const uint32_t linear = mt * gridDim.x + nt;
        const uint32_t group = 16u * gridDim.y;
        const uint32_t first = (linear / group) * 16u;
        const uint32_t width = min(16u, gridDim.x - first);
        nt = first + (linear % group) % width;
        mt = (linear % group) / width;
    }
    const uint32_t n_base = nt * n_tile;
    const uint32_t m_base = mt * MAX_M_ROWS;
    const uint32_t n_valid = min(n_tile, N - n_base);
    const uint32_t m_valid = min(MAX_M_ROWS, M - m_base);
    const uint32_t warp = threadIdx.x >> 5u;
    const uint32_t lane = threadIdx.x & 31u;
    const uint32_t g = lane >> 2u, t = lane & 3u;
    const uint32_t sk = warp % SK_WARPS, nw = warp / SK_WARPS;
    const uint32_t col = nw * 8u + g;
    const uint32_t pair = col & ~1u;
    const uint32_t blocks = K >> 5u;
    const size_t stride = sm121::dev_padded_k_blocks_4(blocks);
    const uint64_t policy = sm121::l2_policy_evict_first();
    float4 acc[kMTiles]{};

    uint4 next_lo, next_hi;
    dense_load_octet(wt, n_base + pair, n_base + n_valid, sk * 4u, K, lane, policy,
                     prepacked, next_lo, next_hi);
    for (uint32_t base = 0u, step = 0u; base < blocks; base += 4u * SK_WARPS, ++step) {
        const uint32_t kb = base + sk * 4u;
        const uint32_t stage = N_WARPS == 1u ? 0u : (step & 1u);
        auto& a = smem.a[stage][sk];
        auto& scales = smem.sfa[stage][sk];

        uint4 lo = next_lo, hi = next_hi;
        if (base + 4u * SK_WARPS < blocks)
            dense_load_octet(wt, n_base + pair, n_base + n_valid, kb + 4u * SK_WARPS, K, lane, policy,
                             prepacked, next_lo, next_hi);
        uint32_t sfb = 0x7F7F7F7Fu;
        if (kb < blocks && col < n_valid) {
            const size_t off = (n_base + col) * stride + kb;
            sfb = __ldg(reinterpret_cast<const uint32_t*>(wt_scales_rm + off));
        }

        // Each warp stages two rows per pass. All four lanes of every quad
        // participate in quantization even on the partial M and K edges.
        for (uint32_t r = 2u * nw; r < m_valid; r += 2u * N_WARPS) {
            const uint32_t mr = r + (g >> 2u);
            const uint32_t b = g & 3u;
            uint4 v{};
            if (mr < m_valid && kb + b < blocks) {
                const size_t off = static_cast<size_t>(m_base + mr) * K + (kb + b) * 32u + t * 8u;
                v = __ldg(reinterpret_cast<const uint4*>(act + off));
            }
            uint2 q;
            uint8_t sc;
            sm121::quad_quantize_8x_block32_bf16_to_mxfp8(v, q, sc);
            *reinterpret_cast<uint2*>(&a[mr][b * 8u + t * 2u]) = q;
            if (t == 0u) scales[mr][b] = kb + b < blocks ? sc : 0x7Fu;
        }
        dense_mxfp8_transpose_b(lo, hi, lane, prepacked);
        if constexpr (N_WARPS == 1u) __syncwarp();
        else                         __syncthreads();

        // The last group is zero-filled to four blocks with unit scales.
        #pragma unroll
        for (uint32_t ms = 0u; ms < kMTiles; ++ms) {
            const uint32_t m0 = ms * 16u;
            const uint32_t sr = min(m0 + g + (t & 1u) * 8u, m_valid - 1u);
            const uint32_t sfa = *reinterpret_cast<const uint32_t*>(scales[sr]);
            dense_mxfp8_mma<0u>(acc[ms], a, m0, m_valid - 1u, lane, lo.x, lo.y, sfa, sfb);
            dense_mxfp8_mma<1u>(acc[ms], a, m0, m_valid - 1u, lane, lo.z, lo.w, sfa, sfb);
            dense_mxfp8_mma<2u>(acc[ms], a, m0, m_valid - 1u, lane, hi.x, hi.y, sfa, sfb);
            dense_mxfp8_mma<3u>(acc[ms], a, m0, m_valid - 1u, lane, hi.z, hi.w, sfa, sfb);
        }
        if constexpr (N_WARPS == 1u) __syncwarp();
    }

    const uint32_t c = nw * 8u + 2u * t;
    #pragma unroll
    for (uint32_t ms = 0u; ms < kMTiles; ++ms) {
        const float4 d = acc[ms];
        const uint32_t r = ms * 16u + g;
        if constexpr (SK_WARPS == 1u) {
            const size_t off = static_cast<size_t>(m_base + r) * N + n_base + c;
            if (r < m_valid) {
                if (c < n_valid)      dev_write_gemm_out(out, off, d.x);
                if (c + 1u < n_valid) dev_write_gemm_out(out, off + 1u, d.y);
            }
            if (r + 8u < m_valid) {
                const size_t next = off + 8ull * N;
                if (c < n_valid)      dev_write_gemm_out(out, next, d.z);
                if (c + 1u < n_valid) dev_write_gemm_out(out, next + 1u, d.w);
            }
        } else {
            *reinterpret_cast<float2*>(&smem.partial[sk][r][c])      = make_float2(d.x, d.y);
            *reinterpret_cast<float2*>(&smem.partial[sk][r + 8u][c]) = make_float2(d.z, d.w);
        }
    }
    if constexpr (SK_WARPS > 1u) {
        __syncthreads();
        constexpr uint32_t kWidth = N_WARPS * 8u;
        for (uint32_t i = threadIdx.x; i < m_valid * kWidth; i += kThreads) {
            const uint32_t r = i / kWidth, nc = i % kWidth;
            if (nc < n_valid) {
                float sum = smem.partial[0][r][nc];
                #pragma unroll
                for (uint32_t s = 1u; s < SK_WARPS; ++s) sum += smem.partial[s][r][nc];
                dev_write_gemm_out(out, static_cast<size_t>(m_base + r) * N + n_base + nc, sum);
            }
        }
    }
}

/* 5F. 2-Wave Wormhole Epilogue Signaler & Unaligned-K / Doorbell Fallback Kernels */
__device__ __forceinline__ void wormhole_2wave_epilogue_signal(
    GpuDirectRingControl* ring_ctrl,
    uint32_t* wave_cta_counters,
    uint32_t cta_n_col,
    uint32_t N,
    uint32_t wave0_expected_ctas,
    uint32_t wave1_expected_ctas,
    uint64_t wormhole_seq)
{
    if (ring_ctrl == nullptr || wave_cta_counters == nullptr || wormhole_seq == 0ULL) return;
    __syncthreads();
    if (threadIdx.x == 0u) {
        const uint32_t half_n   = (N / 2u);
        const uint32_t wave_idx = (cta_n_col < half_n) ? 0u : 1u;
        const uint32_t expected = (wave_idx == 0u) ? wave0_expected_ctas : wave1_expected_ctas;
        if (expected > 0u && sm121::is_last_cta_arriving_gpu(&wave_cta_counters[wave_idx], expected)) {
            const uint32_t slot = sm121::dev_ring_slot_for_seq(wormhole_seq);
            sm121::sys_store_release_u64(
                &ring_ctrl->slots[slot].gpu_wave_ready_seq[wave_idx].seq,
                wormhole_seq);
            if (wave_idx == 1u) {
                sm121::sys_store_release_u64(
                    &ring_ctrl->slots[slot].gpu_ready_seq.seq,
                    wormhole_seq);
            }
        }
    }
}

__global__ void s16_gemm_bf16_tc_wormhole_kernel(
    const bf16_t* __restrict__ a_bf16,
    const bf16_t* __restrict__ w_bf16,
    bf16_t* __restrict__ out_bf16,
    uint32_t M,
    uint32_t N,
    uint32_t K,
    GpuDirectRingControl* __restrict__ ring_ctrl,
    uint32_t* __restrict__ wave_cta_counters,
    uint32_t wave0_expected_ctas,
    uint32_t wave1_expected_ctas,
    uint64_t wormhole_seq)
{
    __shared__ uint16_t sm_a[32][32];
    __shared__ uint16_t sm_b[32][32];

    const uint32_t n_base = blockIdx.x * 32u;
    const uint32_t m_base = blockIdx.y * 32u;
    if (n_base >= N || m_base >= M) return;

    const uint32_t tid     = threadIdx.x;
    const uint32_t warp_id = tid >> 5u;
    const uint32_t lane    = tid & 31u;
    const uint32_t g       = lane >> 2u;
    const uint32_t t       = lane & 3u;

    float d0[2] = {0.0f, 0.0f}, d1[2] = {0.0f, 0.0f};
    float d2[2] = {0.0f, 0.0f}, d3[2] = {0.0f, 0.0f};

    for (uint32_t k0 = 0u; k0 < K; k0 += 32u) {
        for (uint32_t el = tid; el < 32u * 32u; el += 128u) {
            const uint32_t r = el >> 5u;
            const uint32_t c = el & 31u;
            sm_a[r][c] = ((m_base + r) < M && (k0 + c) < K)
                             ? a_bf16[static_cast<size_t>(m_base + r) * K + k0 + c].bits
                             : 0u;
            sm_b[r][c] = ((n_base + r) < N && (k0 + c) < K)
                             ? w_bf16[static_cast<size_t>(n_base + r) * K + k0 + c].bits
                             : 0u;
        }
        __syncthreads();

        const uint32_t bn = warp_id * 8u + g;
        #pragma unroll
        for (uint32_t ks = 0u; ks < 2u; ++ks) {
            const uint32_t k_sub = ks * 16u;
            const uint32_t b0 = *reinterpret_cast<const uint32_t*>(&sm_b[bn][k_sub + 2u * t]);
            const uint32_t b1 = *reinterpret_cast<const uint32_t*>(&sm_b[bn][k_sub + 8u + 2u * t]);

            #pragma unroll
            for (uint32_t ms = 0u; ms < 2u; ++ms) {
                const uint32_t r0 = ms * 16u + g;
                const uint32_t r1 = r0 + 8u;
                const uint32_t a0 = *reinterpret_cast<const uint32_t*>(&sm_a[r0][k_sub + 2u * t]);
                const uint32_t a1 = *reinterpret_cast<const uint32_t*>(&sm_a[r1][k_sub + 2u * t]);
                const uint32_t a2 = *reinterpret_cast<const uint32_t*>(&sm_a[r0][k_sub + 8u + 2u * t]);
                const uint32_t a3 = *reinterpret_cast<const uint32_t*>(&sm_a[r1][k_sub + 8u + 2u * t]);

                sm121::mma_m16n8k16_bf16(
                    d0[ms], d1[ms], d2[ms], d3[ms],
                    a0, a1, a2, a3, b0, b1);
            }
        }
        __syncthreads();
    }

    const uint32_t c0 = n_base + warp_id * 8u + 2u * t;
    const uint32_t c1 = c0 + 1u;
    #pragma unroll
    for (uint32_t ms = 0u; ms < 2u; ++ms) {
        const uint32_t r0 = m_base + ms * 16u + g;
        const uint32_t r1 = r0 + 8u;
        if (r0 < M) {
            if (c0 < N) out_bf16[static_cast<size_t>(r0) * N + c0] = bf16_t::from_float(d0[ms]);
            if (c1 < N) out_bf16[static_cast<size_t>(r0) * N + c1] = bf16_t::from_float(d1[ms]);
        }
        if (r1 < M) {
            if (c0 < N) out_bf16[static_cast<size_t>(r1) * N + c0] = bf16_t::from_float(d2[ms]);
            if (c1 < N) out_bf16[static_cast<size_t>(r1) * N + c1] = bf16_t::from_float(d3[ms]);
        }
    }

    wormhole_2wave_epilogue_signal(
        ring_ctrl, wave_cta_counters, n_base, N,
        wave0_expected_ctas, wave1_expected_ctas, wormhole_seq);
}

/* Opt-in --dense-mxfp8 2D-TMA + m16n8k32.e4m3.e4m3 GEMM with 2-wave Wormhole epilogue */
__global__ void s16_gemm_mxfp8_tma_wormhole_kernel(
    const __grid_constant__ CUtensorMap tmap_a,
    const __grid_constant__ CUtensorMap tmap_w,
    const fp8_e4m3_t* __restrict__ a_fp8_fallback,
    const ue8m0_t* __restrict__ a_sfatom,
    const fp8_e4m3_t* __restrict__ w_fp8_fallback,
    const ue8m0_t* __restrict__ w_sfatom,
    bf16_t* __restrict__ out_bf16,
    uint32_t M,
    uint32_t N,
    uint32_t K,
    bool use_tma_maps,
    GpuDirectRingControl* __restrict__ ring_ctrl,
    uint32_t* __restrict__ wave_cta_counters,
    uint32_t wave0_expected_ctas,
    uint32_t wave1_expected_ctas,
    uint64_t wormhole_seq)
{
    __shared__ DenseGemmTma2StageSmem smem;
    static_assert(sizeof(DenseGemmTma2StageSmem) <= 101376, "GB10 sm_121a 99 KiB SMEM limit");

    const uint32_t n_base = blockIdx.x * 32u;
    const uint32_t m_base = blockIdx.y * 32u;
    if (n_base >= N || m_base >= M) return;

    const uint32_t tid     = threadIdx.x;
    const uint32_t warp_id = tid >> 5u;
    const uint32_t lane    = tid & 31u;
    const uint32_t g       = lane >> 2u;
    const uint32_t t       = lane & 3u;

    const uint32_t k_blocks      = K >> 5u;
    const size_t padded_k_blocks = sm121::dev_padded_k_blocks_4(k_blocks);
    const uint64_t pol_last      = sm121::l2_policy_evict_last();

    if (use_tma_maps && tid == 0u) {
        sm121::tma_mbar_init(&smem.mbar_full[0], 1u);
        sm121::tma_mbar_init(&smem.mbar_full[1], 1u);
        sm121::tma_fence_proxy_async_shared();
    }
    __syncthreads();

    float d0[2] = {0.0f, 0.0f}, d1[2] = {0.0f, 0.0f};
    float d2[2] = {0.0f, 0.0f}, d3[2] = {0.0f, 0.0f};
    uint32_t parity0 = 0u;
    uint32_t parity1 = 0u;

    for (uint32_t kb0 = 0u, stage_idx = 0u; kb0 < k_blocks; kb0 += 4u, ++stage_idx) {
        const uint32_t stg    = stage_idx & 1u;
        const uint32_t k_off  = kb0 * 32u;
        const uint32_t rem_kb = min(4u, k_blocks - kb0);

        if (use_tma_maps && (m_base + 32u <= M) && (n_base + 32u <= N) && (k_off + 128u <= K)) {
            if (tid == 0u) {
                constexpr uint32_t kTxBytes = 32u * 128u * 2u;
                sm121::tma_mbar_arrive_expect_tx(&smem.mbar_full[stg], kTxBytes);
                sm121::tma_cp_async_bulk_2d(
                    smem.stage_a[stg], &tmap_a,
                    static_cast<int32_t>(k_off), static_cast<int32_t>(m_base),
                    &smem.mbar_full[stg], pol_last);
                sm121::tma_cp_async_bulk_2d(
                    smem.stage_b[stg], &tmap_w,
                    static_cast<int32_t>(k_off), static_cast<int32_t>(n_base),
                    &smem.mbar_full[stg], pol_last);
            }
            const uint32_t cur_par = (stg == 0u) ? parity0 : parity1;
            sm121::tma_mbar_wait_parity(&smem.mbar_full[stg], cur_par);
            if (stg == 0u) {
                parity0 ^= 1u;
            } else {
                parity1 ^= 1u;
            }
        } else {
            for (uint32_t el = tid; el < 32u * 128u; el += 128u) {
                const uint32_t r = el >> 7u;
                const uint32_t c = el & 127u;
                smem.stage_a[stg][el] = ((m_base + r) < M && (k_off + c) < K)
                    ? a_fp8_fallback[static_cast<size_t>(m_base + r) * K + k_off + c].bits
                    : 0u;
                smem.stage_b[stg][el] = ((n_base + r) < N && (k_off + c) < K)
                    ? w_fp8_fallback[static_cast<size_t>(n_base + r) * K + k_off + c].bits
                    : 0u;
            }
        }

        if (tid < 32u) {
            smem.stage_sfa[stg][tid] = ((m_base + tid) < M)
                ? *reinterpret_cast<const uint32_t*>(
                      a_sfatom + SfAtom32x4::swizzled_offset(m_base + tid, kb0, padded_k_blocks))
                : 0x7F7F7F7Fu;
            smem.stage_sfb[stg][tid] = ((n_base + tid) < N)
                ? *reinterpret_cast<const uint32_t*>(
                      w_sfatom + SfAtom32x4::swizzled_offset(n_base + tid, kb0, padded_k_blocks))
                : 0x7F7F7F7Fu;
        }
        __syncthreads();

        const uint32_t bn     = warp_id * 8u + g;
        const uint32_t sfb_pk = smem.stage_sfb[stg][bn];
        for (uint32_t ks = 0u; ks < rem_kb; ++ks) {
            const uint32_t sub_k = ks * 32u;
            const uint32_t b0 = *reinterpret_cast<const uint32_t*>(&smem.stage_b[stg][bn * 128u + sub_k + 4u * t]);
            const uint32_t b1 = *reinterpret_cast<const uint32_t*>(&smem.stage_b[stg][bn * 128u + sub_k + 16u + 4u * t]);
            const uint32_t sfb = (sfb_pk >> (ks * 8u)) & 0xFFu;

            #pragma unroll
            for (uint32_t ms = 0u; ms < 2u; ++ms) {
                const uint32_t r0 = ms * 16u + g;
                const uint32_t r1 = r0 + 8u;
                const uint32_t a0 = *reinterpret_cast<const uint32_t*>(&smem.stage_a[stg][r0 * 128u + sub_k + 4u * t]);
                const uint32_t a1 = *reinterpret_cast<const uint32_t*>(&smem.stage_a[stg][r1 * 128u + sub_k + 4u * t]);
                const uint32_t a2 = *reinterpret_cast<const uint32_t*>(&smem.stage_a[stg][r0 * 128u + sub_k + 16u + 4u * t]);
                const uint32_t a3 = *reinterpret_cast<const uint32_t*>(&smem.stage_a[stg][r1 * 128u + sub_k + 16u + 4u * t]);
                const uint32_t sfa_pk = smem.stage_sfa[stg][(t & 1u) ? r1 : r0];
                const uint32_t sfa = (sfa_pk >> (ks * 8u)) & 0xFFu;

                sm121::mma_m16n8k32_mxf8f8<0u, 0u>(
                    d0[ms], d1[ms], d2[ms], d3[ms],
                    a0, a1, a2, a3, b0, b1, sfa, sfb);
            }
        }
        __syncthreads();
    }

    const uint32_t c0 = n_base + warp_id * 8u + 2u * t;
    const uint32_t c1 = c0 + 1u;
    #pragma unroll
    for (uint32_t ms = 0u; ms < 2u; ++ms) {
        const uint32_t r0 = m_base + ms * 16u + g;
        const uint32_t r1 = r0 + 8u;
        if (r0 < M) {
            if (c0 < N) out_bf16[static_cast<size_t>(r0) * N + c0] = bf16_t::from_float(d0[ms]);
            if (c1 < N) out_bf16[static_cast<size_t>(r0) * N + c1] = bf16_t::from_float(d1[ms]);
        }
        if (r1 < M) {
            if (c0 < N) out_bf16[static_cast<size_t>(r1) * N + c0] = bf16_t::from_float(d2[ms]);
            if (c1 < N) out_bf16[static_cast<size_t>(r1) * N + c1] = bf16_t::from_float(d3[ms]);
        }
    }

    wormhole_2wave_epilogue_signal(
        ring_ctrl, wave_cta_counters, n_base, N,
        wave0_expected_ctas, wave1_expected_ctas, wormhole_seq);
}

/* General unaligned-K fallback MXFP8 x MXFP4 -> FP32 GEMM */
__global__ void s16_gemm_mxfp8_mxfp4_f32_kernel(
    const bf16_t* __restrict__ act_bf16,
    const mxfp4_e2m1x2_t* __restrict__ wt_packed,
    const ue8m0_t* __restrict__ wt_sfatom,
    const uint8_t* __restrict__ wt_hybrid_blob,
    const uint32_t* __restrict__ wt_hybrid_offs,
    const InlineW2ScaleDesc* __restrict__ wt_inline_descs,
    float* __restrict__ out_f32,
    uint32_t M,
    uint32_t N,
    uint32_t K)
{
    __shared__ MoeLptMxfp4TileSmem smem;
    static_assert(sizeof(MoeLptMxfp4TileSmem) <= 101376, "GB10 sm_121a 99 KiB SMEM limit");

    const uint32_t n_base = blockIdx.x * 32u;
    const uint32_t m_base = blockIdx.y * 32u;
    if (n_base >= N || m_base >= M) return;

    const uint32_t tid     = threadIdx.x;
    const uint32_t warp_id = tid >> 5u;
    const uint32_t lane    = tid & 31u;
    const uint32_t g       = lane >> 2u;
    const uint32_t t       = lane & 3u;

    const uint32_t k_blocks      = (K + 31u) >> 5u;
    const uint32_t k_packed      = (K + 1u) >> 1u;
    const size_t padded_k_blocks = sm121::dev_padded_k_blocks_4(k_blocks);

    const uint32_t g_n   = n_base + warp_id * 8u + g;
    const bool n_valid   = (g_n < N);
    const uint8_t* w_row = reinterpret_cast<const uint8_t*>(wt_packed) +
                           static_cast<size_t>(n_valid ? g_n : 0u) * k_packed;

    float acc0_0 = 0.0f, acc1_0 = 0.0f, acc2_0 = 0.0f, acc3_0 = 0.0f;
    float acc0_1 = 0.0f, acc1_1 = 0.0f, acc2_1 = 0.0f, acc3_1 = 0.0f;

    for (uint32_t kb0 = 0u; kb0 < k_blocks; kb0 += 4u) {
        const uint32_t rem_kb = min(4u, k_blocks - kb0);

        for (uint32_t idx = warp_id; idx < 32u * 4u; idx += 4u) {
            const uint32_t mr = idx >> 2u;
            const uint32_t b  = idx & 3u;
            const uint32_t gr = m_base + mr;
            const uint32_t gk = (kb0 + b) * 32u + lane;
            if (b < rem_kb && gr < M) {
                const float xv = (gk < K) ? act_bf16[static_cast<size_t>(gr) * K + gk].to_float() : 0.0f;
                uint8_t q_e4   = 0u;
                uint8_t sc_u8  = 0x7Fu;
                sm121::warp_quantize_block32_mxfp8(xv, q_e4, sc_u8);
                smem.sm_act_fp8[mr][b * 32u + lane] = q_e4;
                if (lane == 0u) smem.sm_act_sfa[mr][b] = sc_u8;
            } else {
                smem.sm_act_fp8[mr][b * 32u + lane] = 0u;
                if (lane == 0u) smem.sm_act_sfa[mr][b] = 0x7Fu;
            }
        }
        __syncthreads();

        uint4 w_u4 = make_uint4(0u, 0u, 0u, 0u);
        if (n_valid && t < rem_kb) {
            const size_t byte_off = static_cast<size_t>(kb0 + t) * 16u;
            if ((k_packed & 15u) == 0u && byte_off + 16u <= k_packed) {
                w_u4 = *reinterpret_cast<const uint4*>(w_row + byte_off);
            } else {
                auto rd_b = [&](uint32_t j) -> uint32_t {
                    return (byte_off + j < k_packed) ? static_cast<uint32_t>(w_row[byte_off + j]) : 0u;
                };
                w_u4.x = rd_b(0u)  | (rd_b(1u) << 8u)  | (rd_b(2u) << 16u)  | (rd_b(3u) << 24u);
                w_u4.y = rd_b(4u)  | (rd_b(5u) << 8u)  | (rd_b(6u) << 16u)  | (rd_b(7u) << 24u);
                w_u4.z = rd_b(8u)  | (rd_b(9u) << 8u)  | (rd_b(10u) << 16u) | (rd_b(11u) << 24u);
                w_u4.w = rd_b(12u) | (rd_b(13u) << 8u) | (rd_b(14u) << 16u) | (rd_b(15u) << 24u);
            }
        }

        const uint32_t sfb_pk = n_valid
            ? load_w2_4scales(wt_inline_descs, wt_sfatom, padded_k_blocks,
                              wt_hybrid_blob, wt_hybrid_offs, g_n, g_n, kb0)
            : 0x7F7F7F7Fu;

        #pragma unroll
        for (uint32_t ks = 0u; ks < 4u; ++ks) {
            if (ks < rem_kb) {
                const uint32_t p_nib = shuffle_extract_mxfp4_lane_blk(w_u4, g, t, ks);
                uint32_t w_b0 = 0u, w_b1 = 0u;
                sm121::expand_8fp4_to_mxf8f6f4_b(p_nib, w_b0, w_b1);
                const uint32_t a_col = ks * 32u;

                const uint32_t a0_0 = *reinterpret_cast<const uint32_t*>(&smem.sm_act_fp8[g][a_col + t * 4u]);
                const uint32_t a1_0 = *reinterpret_cast<const uint32_t*>(&smem.sm_act_fp8[g + 8u][a_col + t * 4u]);
                const uint32_t a2_0 = *reinterpret_cast<const uint32_t*>(&smem.sm_act_fp8[g][a_col + 16u + t * 4u]);
                const uint32_t a3_0 = *reinterpret_cast<const uint32_t*>(&smem.sm_act_fp8[g + 8u][a_col + 16u + t * 4u]);
                const uint32_t sfa_0 = *reinterpret_cast<const uint32_t*>(&smem.sm_act_sfa[(t & 1u) ? (g + 8u) : g][0]);

                if (ks == 0u)      sm121::mma_m16n8k32_mxf8f4<0u, 0u>(acc0_0, acc1_0, acc2_0, acc3_0, a0_0, a1_0, a2_0, a3_0, w_b0, w_b1, sfa_0, sfb_pk);
                else if (ks == 1u) sm121::mma_m16n8k32_mxf8f4<1u, 1u>(acc0_0, acc1_0, acc2_0, acc3_0, a0_0, a1_0, a2_0, a3_0, w_b0, w_b1, sfa_0, sfb_pk);
                else if (ks == 2u) sm121::mma_m16n8k32_mxf8f4<2u, 2u>(acc0_0, acc1_0, acc2_0, acc3_0, a0_0, a1_0, a2_0, a3_0, w_b0, w_b1, sfa_0, sfb_pk);
                else               sm121::mma_m16n8k32_mxf8f4<3u, 3u>(acc0_0, acc1_0, acc2_0, acc3_0, a0_0, a1_0, a2_0, a3_0, w_b0, w_b1, sfa_0, sfb_pk);

                const uint32_t a0_1 = *reinterpret_cast<const uint32_t*>(&smem.sm_act_fp8[16u + g][a_col + t * 4u]);
                const uint32_t a1_1 = *reinterpret_cast<const uint32_t*>(&smem.sm_act_fp8[24u + g][a_col + t * 4u]);
                const uint32_t a2_1 = *reinterpret_cast<const uint32_t*>(&smem.sm_act_fp8[16u + g][a_col + 16u + t * 4u]);
                const uint32_t a3_1 = *reinterpret_cast<const uint32_t*>(&smem.sm_act_fp8[24u + g][a_col + 16u + t * 4u]);
                const uint32_t sfa_1 = *reinterpret_cast<const uint32_t*>(&smem.sm_act_sfa[(t & 1u) ? (24u + g) : (16u + g)][0]);

                if (ks == 0u)      sm121::mma_m16n8k32_mxf8f4<0u, 0u>(acc0_1, acc1_1, acc2_1, acc3_1, a0_1, a1_1, a2_1, a3_1, w_b0, w_b1, sfa_1, sfb_pk);
                else if (ks == 1u) sm121::mma_m16n8k32_mxf8f4<1u, 1u>(acc0_1, acc1_1, acc2_1, acc3_1, a0_1, a1_1, a2_1, a3_1, w_b0, w_b1, sfa_1, sfb_pk);
                else if (ks == 2u) sm121::mma_m16n8k32_mxf8f4<2u, 2u>(acc0_1, acc1_1, acc2_1, acc3_1, a0_1, a1_1, a2_1, a3_1, w_b0, w_b1, sfa_1, sfb_pk);
                else               sm121::mma_m16n8k32_mxf8f4<3u, 3u>(acc0_1, acc1_1, acc2_1, acc3_1, a0_1, a1_1, a2_1, a3_1, w_b0, w_b1, sfa_1, sfb_pk);
            }
        }
        __syncthreads();
    }

    const uint32_t c0 = n_base + warp_id * 8u + 2u * t;
    const uint32_t c1 = c0 + 1u;
    const uint32_t r0_0 = m_base + g, r1_0 = r0_0 + 8u;
    if (r0_0 < M) {
        if (c0 < N) out_f32[static_cast<size_t>(r0_0) * N + c0] = acc0_0;
        if (c1 < N) out_f32[static_cast<size_t>(r0_0) * N + c1] = acc1_0;
    }
    if (r1_0 < M) {
        if (c0 < N) out_f32[static_cast<size_t>(r1_0) * N + c0] = acc2_0;
        if (c1 < N) out_f32[static_cast<size_t>(r1_0) * N + c1] = acc3_0;
    }
    const uint32_t r0_1 = m_base + 16u + g, r1_1 = r0_1 + 8u;
    if (r0_1 < M) {
        if (c0 < N) out_f32[static_cast<size_t>(r0_1) * N + c0] = acc0_1;
        if (c1 < N) out_f32[static_cast<size_t>(r0_1) * N + c1] = acc1_1;
    }
    if (r1_1 < M) {
        if (c0 < N) out_f32[static_cast<size_t>(r1_1) * N + c0] = acc2_1;
        if (c1 < N) out_f32[static_cast<size_t>(r1_1) * N + c1] = acc3_1;
    }
}

/* General unaligned-K fallback BF16 -> FP32 Tensor-Core GEMM */
__global__ void s16_gemm_bf16_tc_f32_kernel(
    const bf16_t* __restrict__ a_bf16,
    const bf16_t* __restrict__ w_bf16,
    float* __restrict__ out_f32,
    uint32_t M,
    uint32_t N,
    uint32_t K)
{
    __shared__ uint16_t sm_a[32][32];
    __shared__ uint16_t sm_b[32][32];

    const uint32_t n_base = blockIdx.x * 32u;
    const uint32_t m_base = blockIdx.y * 32u;
    if (n_base >= N || m_base >= M) return;

    const uint32_t tid     = threadIdx.x;
    const uint32_t warp_id = tid >> 5u;
    const uint32_t lane    = tid & 31u;
    const uint32_t g       = lane >> 2u;
    const uint32_t t       = lane & 3u;

    float d0[2] = {0.0f, 0.0f}, d1[2] = {0.0f, 0.0f};
    float d2[2] = {0.0f, 0.0f}, d3[2] = {0.0f, 0.0f};

    for (uint32_t k0 = 0u; k0 < K; k0 += 32u) {
        for (uint32_t el = tid; el < 32u * 32u; el += 128u) {
            const uint32_t r = el >> 5u;
            const uint32_t c = el & 31u;
            sm_a[r][c] = ((m_base + r) < M && (k0 + c) < K)
                             ? a_bf16[static_cast<size_t>(m_base + r) * K + k0 + c].bits
                             : 0u;
            sm_b[r][c] = ((n_base + r) < N && (k0 + c) < K)
                             ? w_bf16[static_cast<size_t>(n_base + r) * K + k0 + c].bits
                             : 0u;
        }
        __syncthreads();

        const uint32_t bn = warp_id * 8u + g;
        #pragma unroll
        for (uint32_t ks = 0u; ks < 2u; ++ks) {
            const uint32_t k_sub = ks * 16u;
            const uint32_t b0 = *reinterpret_cast<const uint32_t*>(&sm_b[bn][k_sub + 2u * t]);
            const uint32_t b1 = *reinterpret_cast<const uint32_t*>(&sm_b[bn][k_sub + 8u + 2u * t]);

            #pragma unroll
            for (uint32_t ms = 0u; ms < 2u; ++ms) {
                const uint32_t r0 = ms * 16u + g;
                const uint32_t r1 = r0 + 8u;
                const uint32_t a0 = *reinterpret_cast<const uint32_t*>(&sm_a[r0][k_sub + 2u * t]);
                const uint32_t a1 = *reinterpret_cast<const uint32_t*>(&sm_a[r1][k_sub + 2u * t]);
                const uint32_t a2 = *reinterpret_cast<const uint32_t*>(&sm_a[r0][k_sub + 8u + 2u * t]);
                const uint32_t a3 = *reinterpret_cast<const uint32_t*>(&sm_a[r1][k_sub + 8u + 2u * t]);

                sm121::mma_m16n8k16_bf16(
                    d0[ms], d1[ms], d2[ms], d3[ms],
                    a0, a1, a2, a3, b0, b1);
            }
        }
        __syncthreads();
    }

    const uint32_t c0 = n_base + warp_id * 8u + 2u * t;
    const uint32_t c1 = c0 + 1u;
    #pragma unroll
    for (uint32_t ms = 0u; ms < 2u; ++ms) {
        const uint32_t r0 = m_base + ms * 16u + g;
        const uint32_t r1 = r0 + 8u;
        if (r0 < M) {
            if (c0 < N) out_f32[static_cast<size_t>(r0) * N + c0] = d0[ms];
            if (c1 < N) out_f32[static_cast<size_t>(r0) * N + c1] = d1[ms];
        }
        if (r1 < M) {
            if (c0 < N) out_f32[static_cast<size_t>(r1) * N + c0] = d2[ms];
            if (c1 < N) out_f32[static_cast<size_t>(r1) * N + c1] = d3[ms];
        }
    }
}

/* ============================================================================
 * 6. Host-Callable CUDA Launch Wrappers
 * ============================================================================ */

static cudaError_t launch_parallel_router(
    const float* d_router_logits,
    const bf16_t* d_h_in,
    const bf16_t* d_gate_weight,
    const float* d_e_score_corr_bias,
    uint16_t* d_out_topk_ids,
    float* d_out_topk_weights,
    int32_t* d_out_expert_offsets,
    int32_t* d_out_expert_rows,
    int32_t* d_out_expert_kslots,
    float* d_out_expert_rweights,
    uint16_t* d_out_lpt_active_exps,
    uint32_t* d_out_num_active_exps,
    uint32_t num_tokens,
    uint32_t hidden_size,
    uint32_t num_experts,
    uint32_t top_k,
    MoeExpertRange experts,
    float routed_scaling_factor,
    cudaStream_t stream,
    uint32_t* work_counters)
{
    if (num_experts > kRouterCapacity || top_k == 0u ||
        top_k > num_experts || top_k > S16_K31_NUM_EXPERTS_PER_TOKEN ||
        !experts.valid(num_experts) ||
        (!d_router_logits && (!d_h_in || !d_gate_weight))) {
        return cudaErrorInvalidValue;
    }
    const RouterCsrOutput csr{d_out_expert_offsets, d_out_expert_rows, d_out_expert_kslots,
                              d_out_expert_rweights, d_out_lpt_active_exps, d_out_num_active_exps,
                              experts};
    S16_LAUNCH_KERNEL(
        s16_moe_router_topk16_score_multi_cta_kernel, num_tokens, kRouterThreads, 0u, stream,
        d_router_logits, d_h_in, d_gate_weight, d_e_score_corr_bias,
        d_out_topk_ids, d_out_topk_weights, csr,
        num_tokens, hidden_size, num_experts, top_k, routed_scaling_factor, work_counters);
    cudaError_t err = cudaGetLastError();
    if (err != cudaSuccess || num_tokens == 1u) return err;

    S16_LAUNCH_KERNEL(
        s16_moe_router_build_csr_lpt_1cta_kernel, 1u, kRouterThreads, 0u, stream,
        d_out_topk_ids, d_out_topk_weights, csr, num_tokens, top_k, work_counters, true);
    return cudaGetLastError();
}

cudaError_t launch_moe_router_select(
    const float* logits, const float* bias, uint16_t* ids, float* weights,
    uint32_t rows, uint32_t experts, uint32_t k, float scale, cudaStream_t stream)
{
    if (!rows) return cudaSuccess;
    if (!logits || !ids || !weights || !k || k > experts || k > S16_K31_NUM_EXPERTS_PER_TOKEN ||
        experts > kRouterCapacity) return cudaErrorInvalidValue;
    const RouterCsrOutput none{};
    S16_LAUNCH_KERNEL(s16_moe_router_topk16_score_multi_cta_kernel, rows, kRouterThreads, 0u, stream,
        logits, nullptr, nullptr, bias, ids, weights, none, rows, 0u, experts, k, scale, nullptr);
    return cudaGetLastError();
}

cudaError_t launch_moe_router_index(
    const uint16_t* ids, const float* weights, int32_t* offsets, int32_t* expert_rows,
    int32_t* kslots, float* rweights, uint16_t* active, uint32_t* count,
    uint32_t rows, uint32_t k, MoeExpertRange experts, cudaStream_t stream,
    uint32_t* work_counters, bool compact_tiny)
{
    if (!rows || !k || k > S16_K31_NUM_EXPERTS_PER_TOKEN || !experts.valid(kRouterCapacity))
        return cudaErrorInvalidValue;
    const RouterCsrOutput csr{offsets, expert_rows, kslots, rweights, active, count, experts};
    S16_LAUNCH_KERNEL(s16_moe_router_build_csr_lpt_1cta_kernel, 1u, kRouterThreads, 0u, stream,
        ids, weights, csr, rows, k, work_counters, compact_tiny);
    return cudaGetLastError();
}

cudaError_t launch_moe_router_topk16_lpt_csr(
    const bf16_t* d_h_in,
    const bf16_t* d_gate_weight,
    const float* d_e_score_corr_bias,
    uint16_t* d_out_topk_ids,
    float* d_out_topk_weights,
    int32_t* d_out_expert_offsets,
    int32_t* d_out_expert_rows,
    int32_t* d_out_expert_kslots,
    float* d_out_expert_rweights,
    uint16_t* d_out_lpt_active_exps,
    uint32_t* d_out_num_active_exps,
    uint32_t num_tokens,
    uint32_t hidden_size,
    uint32_t num_experts,
    uint32_t top_k,
    MoeExpertRange experts,
    float routed_scaling_factor,
    cudaStream_t stream,
    uint32_t* work_counters)
{
    if (num_tokens == 0u || num_experts == 0u) return cudaSuccess;
    if (!experts.valid(num_experts)) return cudaErrorInvalidValue;
    if (num_tokens == 1u && num_experts <= 32u) {
        S16_LAUNCH_KERNEL(
            s16_moe_router_topk16_csr_1cta_kernel, 1u, 256u, 0u, stream,
            d_h_in, d_gate_weight, d_e_score_corr_bias,
            d_out_topk_ids, d_out_topk_weights,
            d_out_expert_offsets, d_out_expert_rows, d_out_expert_kslots, d_out_expert_rweights,
            d_out_lpt_active_exps, d_out_num_active_exps,
            num_tokens, hidden_size, num_experts, top_k,
            experts, routed_scaling_factor, work_counters);
        return cudaGetLastError();
    }

    return launch_parallel_router(
        nullptr, d_h_in, d_gate_weight, d_e_score_corr_bias,
        d_out_topk_ids, d_out_topk_weights,
        d_out_expert_offsets, d_out_expert_rows, d_out_expert_kslots, d_out_expert_rweights,
        d_out_lpt_active_exps, d_out_num_active_exps,
        num_tokens, hidden_size, num_experts, top_k,
        experts, routed_scaling_factor, stream, work_counters);
}

cudaError_t launch_moe_router_topk16_from_logits_lpt_csr(
    const float* d_router_logits,
    const float* d_e_score_corr_bias,
    uint16_t* d_out_topk_ids,
    float* d_out_topk_weights,
    int32_t* d_out_expert_offsets,
    int32_t* d_out_expert_rows,
    int32_t* d_out_expert_kslots,
    float* d_out_expert_rweights,
    uint16_t* d_out_lpt_active_exps,
    uint32_t* d_out_num_active_exps,
    uint32_t num_tokens,
    uint32_t num_experts,
    uint32_t top_k,
    MoeExpertRange experts,
    float routed_scaling_factor,
    cudaStream_t stream,
    uint32_t* work_counters)
{
    if (num_tokens == 0u || num_experts == 0u) return cudaSuccess;
    return launch_parallel_router(
        d_router_logits, nullptr, nullptr, d_e_score_corr_bias,
        d_out_topk_ids, d_out_topk_weights,
        d_out_expert_offsets, d_out_expert_rows, d_out_expert_kslots, d_out_expert_rweights,
        d_out_lpt_active_exps, d_out_num_active_exps,
        num_tokens, 0u, num_experts, top_k,
        experts, routed_scaling_factor, stream, work_counters);
}

cudaError_t launch_moe_lpt144_mxfp8_mxfp4_grouped(
    const fp8_e4m3_t* d_z_in_fp8,
    const ue8m0_t* d_z_in_scales_rm,
    const int32_t* d_expert_offsets,
    const int32_t* d_expert_rows,
    const int32_t* d_expert_kslots,
    const float* d_expert_rweights,
    const uint16_t* d_lpt_active_exps,
    const uint32_t* d_num_active_exps,
    const mxfp4_e2m1x2_t* d_w13_packed,
    const ue8m0_t* d_w13_sfatom,
    const uint8_t* d_w13_hybrid_blob,
    const uint32_t* d_w13_hybrid_offs,
    const mxfp4_e2m1x2_t* d_w2_packed,
    const ue8m0_t* d_w2_sfatom,
    const uint8_t* d_w2_hybrid_blob,
    const uint32_t* d_w2_hybrid_offs,
    const InlineW2ScaleDesc* d_w2_inline_descs,
    fp8_e4m3_t* d_inter_fp8_scratch,
    ue8m0_t* d_inter_scales_scratch,
    bf16_t* d_pair_out_scratch,
    uint32_t* d_work_counters,
    float* d_out_latent_partial_f32,
    uint32_t num_tokens,
    uint32_t top_k,
    uint32_t latent_dim,
    uint32_t moe_inter_local,
    cudaStream_t stream,
    bf16_t* d_out_latent_partial_bf16,
    const uint16_t* d_topk_ids,
    MoeExpertRange experts,
    MoeTilePolicy tile_policy,
    bool csr_prepared,
    bool w13_prefetch,
    uint32_t w13_tile)
{
    if (num_tokens == 0u || latent_dim == 0u) return cudaSuccess;
    if (!d_out_latent_partial_f32 && !d_out_latent_partial_bf16) return cudaErrorInvalidValue;
    if (top_k == 0u) {
        const size_t count = static_cast<size_t>(num_tokens) * latent_dim;
        if (d_out_latent_partial_f32) {
            const cudaError_t err = cudaMemsetAsync(d_out_latent_partial_f32, 0, count * sizeof(float), stream);
            if (err != cudaSuccess) return err;
        }
        return d_out_latent_partial_bf16
            ? cudaMemsetAsync(d_out_latent_partial_bf16, 0, count * sizeof(bf16_t), stream)
            : cudaSuccess;
    }
    const uint32_t words = 1u + (top_k - 1u) / 32u;
    if (d_inter_fp8_scratch == nullptr ||
        static_cast<size_t>(top_k) * moe_inter_local < words * sizeof(uint32_t) ||
        (reinterpret_cast<uintptr_t>(d_inter_fp8_scratch) & (alignof(uint32_t) - 1u))) {
        return cudaErrorInvalidValue;
    }

    cudaError_t err;
    const bool prefill = num_tokens > MoeLptMxfp4TileSmem::kMTile;
    // Small decode CTAs have a single M tile and no variable-length loop.
    // Stride tasks uniformly and avoid a separate work-queue reset launch.
    const bool work_stealing = num_tokens > 16u && d_work_counters != nullptr;
    // The runner consumes the four tickets reset by this step's CSR builder.
    // Prebuilt CSR callers retain the original two-word scratch contract.
    const bool prepared = work_stealing && csr_prepared;
    const uint32_t* wide_count = prepared ? d_work_counters + kMoeWideCount : nullptr;
    if (work_stealing && !prepared) {
        err = cudaMemsetAsync(d_work_counters, 0, 2u * sizeof(uint32_t), stream);
        if (err != cudaSuccess) return err;
    }

    // Cap persistent grids at the number of possible tiles on short batches.
    const uint32_t max_experts = moe_grid_experts(num_tokens, top_k, experts.size(),
                                                    moe_inter_local == ep2::kWidth);
    const bool k192 = moe_inter_local == ep1::kWidth;
    const bool nosplit_w2 = k192 || moe_inter_local == ep2::kWidth;
    const auto launch_k192 = [&]<uint32_t Rows>(uint32_t grid, uint32_t* ticket, bool mixed) {
        S16_LAUNCH_KERNEL((s16_moe_lpt144_w2_k192_nosplit_kernel<Rows>), grid, 256u, 0u, stream,
            d_inter_fp8_scratch, d_inter_scales_scratch,
            d_expert_offsets, d_expert_rows, d_expert_kslots, d_expert_rweights,
            d_lpt_active_exps, d_num_active_exps, d_w2_packed, d_w2_sfatom, d_pair_out_scratch,
            ticket, top_k, latent_dim, wide_count, mixed, tile_policy == MoeTilePolicy::Auto);
        return cudaGetLastError();
    };
    const auto launch = [&]<bool FullK, bool Narrow, uint32_t Cols, uint32_t W13Cols = 32u>(bool mixed = false) {
        constexpr bool paired = W13Cols == 16u;
        constexpr bool nosplit = Cols == 64u || Cols == 128u;
        static_assert(!nosplit || (FullK && !paired));
        // Every CTA pair shares a bit, and both the grid and each
        // expert's tile count must be even for the N16 fast path.
        static_assert(2u * sm121::kNumSms <= kMoeWideCount * 32u);
        const uint32_t waves = paired || (Narrow && nosplit) ? 4u : (prefill || num_tokens <= 16u ? 2u : 3u);
        const uint32_t w13_ctas = std::min<size_t>(waves * sm121::kNumSms,
            static_cast<size_t>(max_experts) * std::max(1u, (moe_inter_local + W13Cols - 1u) / W13Cols));
        const uint32_t w2_waves = Narrow && (Cols == 16u || nosplit) ? 8u : (prefill ? 4u : 5u);
        const uint32_t w2_ctas = std::min<size_t>(w2_waves * sm121::kNumSms,
            static_cast<size_t>(max_experts) * ((latent_dim + Cols - 1u) / Cols));
        S16_LAUNCH_KERNEL(
            (s16_moe_lpt144_w13_situ_quant_kernel<FullK, Narrow, W13Cols>), w13_ctas, W13Cols * 8u, 0u, stream,
            d_z_in_fp8, d_z_in_scales_rm,
            d_expert_offsets, d_expert_rows, d_lpt_active_exps, d_num_active_exps,
            d_w13_packed, d_w13_sfatom, d_w13_hybrid_blob, d_w13_hybrid_offs,
            d_inter_fp8_scratch, d_inter_scales_scratch,
            paired ? reinterpret_cast<float*>(d_pair_out_scratch) : nullptr, d_expert_kslots, top_k,
            (work_stealing || paired) ? d_work_counters : nullptr, latent_dim, moe_inter_local, wide_count, mixed,
            tile_policy == MoeTilePolicy::Auto);
        const cudaError_t status = cudaGetLastError();
        if (status != cudaSuccess) return status;
        if constexpr (nosplit) {
            if (k192) return launch_k192.template operator()<Narrow ? 16u : 32u>(
                w2_ctas, work_stealing ? d_work_counters + 1u : nullptr, mixed);
            S16_LAUNCH_KERNEL(
                (s16_moe_lpt144_w2_k384_nosplit_kernel<Narrow, Cols>), w2_ctas, 256u, 0u, stream,
                d_inter_fp8_scratch, d_inter_scales_scratch,
                d_expert_offsets, d_expert_rows, d_expert_kslots, d_expert_rweights,
                d_lpt_active_exps, d_num_active_exps, d_w2_packed, d_w2_sfatom, d_pair_out_scratch,
                work_stealing ? d_work_counters + 1u : nullptr, top_k, latent_dim, wide_count, mixed,
                tile_policy == MoeTilePolicy::Auto);
        } else {
            constexpr uint32_t w2_threads = 2u * (Cols / 8u) * 32u;
            S16_LAUNCH_KERNEL(
                (s16_moe_lpt144_w2_mxfp4_kernel<FullK, Narrow, Cols>), w2_ctas, w2_threads, 0u, stream,
                d_inter_fp8_scratch, d_inter_scales_scratch,
                d_expert_offsets, d_expert_rows, d_expert_kslots, d_expert_rweights,
                d_lpt_active_exps, d_num_active_exps,
                d_w2_packed, d_w2_sfatom, d_w2_hybrid_blob, d_w2_hybrid_offs, d_w2_inline_descs,
                d_pair_out_scratch, work_stealing ? d_work_counters + 1u : nullptr,
                top_k, latent_dim, moe_inter_local, wide_count, mixed);
        }
        return cudaGetLastError();
    };
    // Both no-split widths have complete N32 W13 tiles. Compact K192
    // scales must never reach a reader that assumes a padded SfAtom.
    const uintptr_t scales = reinterpret_cast<uintptr_t>(d_z_in_scales_rm) |
                             reinterpret_cast<uintptr_t>(d_inter_scales_scratch);
    const bool full_k = (latent_dim & 255u) == 0u &&
                        ((moe_inter_local & 255u) == 0u || nosplit_w2) &&
                        (scales & 7u) == 0u &&
                        (reinterpret_cast<uintptr_t>(d_pair_out_scratch) & 3u) == 0u &&
                        d_w13_sfatom && d_w2_sfatom && !d_w2_inline_descs;
    if (k192 && (!full_k || (reinterpret_cast<uintptr_t>(d_w2_sfatom) & 1u)))
        return cudaErrorInvalidValue;
    const bool mixed = moe_mixed_tiles(tile_policy, num_tokens);
    if (full_k && (mixed || tile_policy == MoeTilePolicy::Wide)) {
        if (mixed) {
            err = nosplit_w2 ? launch.template operator()<true, false, 64u>(true)
                             : launch.template operator()<true, false, 32u>(true);
            if (err != cudaSuccess) return err;
        }
        // A prebuilt mixed queue with only two counters uses static strides
        // for the wide prefix. Both production queues steal independently.
        auto* wide_work = prepared ? d_work_counters + 2u
            : work_stealing && !mixed ? d_work_counters : nullptr;
        if (w13_tile == 64u && !(moe_inter_local & 63u)) {
            const auto wide_n64 = [&]<bool Prefetch>() {
                S16_LAUNCH_KERNEL((s16_moe_lpt_wide_w13_n64_kernel<Prefetch>),
                    2u * sm121::kNumSms, 256u, 0u, stream,
                    d_z_in_fp8, d_z_in_scales_rm, d_expert_offsets, d_expert_rows,
                    d_lpt_active_exps, d_num_active_exps, d_w13_packed, d_w13_sfatom,
                    d_inter_fp8_scratch, d_inter_scales_scratch, wide_work,
                    latent_dim, moe_inter_local, wide_count, mixed);
            };
            if (w13_prefetch) wide_n64.template operator()<true>();
            else wide_n64.template operator()<false>();
        } else if (w13_prefetch) {
            S16_LAUNCH_KERNEL(s16_moe_lpt_wide_w13_prefetch_kernel, 2u * sm121::kNumSms, 256u, 0u, stream,
                d_z_in_fp8, d_z_in_scales_rm, d_expert_offsets, d_expert_rows,
                d_lpt_active_exps, d_num_active_exps, d_w13_packed, d_w13_sfatom,
                d_inter_fp8_scratch, d_inter_scales_scratch, wide_work,
                latent_dim, moe_inter_local, wide_count, mixed);
        } else {
            S16_LAUNCH_KERNEL((s16_moe_lpt_wide_kernel<true, false>), 2u * sm121::kNumSms, 256u, 0u, stream,
                d_z_in_fp8, d_z_in_scales_rm, d_expert_offsets, d_expert_rows, d_expert_kslots,
                d_expert_rweights, d_lpt_active_exps, d_num_active_exps, d_w13_packed, d_w13_sfatom,
                d_inter_fp8_scratch, d_inter_scales_scratch, nullptr, wide_work, top_k,
                latent_dim, moe_inter_local, wide_count, mixed);
        }
        if ((err = cudaGetLastError()) != cudaSuccess) return err;
        const auto wide_w2 = [&]<bool K384>() {
            S16_LAUNCH_KERNEL((s16_moe_lpt_wide_kernel<false, K384>), 2u * sm121::kNumSms, 256u, 0u, stream,
                d_inter_fp8_scratch, d_inter_scales_scratch, d_expert_offsets, d_expert_rows,
                d_expert_kslots, d_expert_rweights, d_lpt_active_exps, d_num_active_exps,
                d_w2_packed, d_w2_sfatom, nullptr, nullptr, d_pair_out_scratch,
                wide_work ? wide_work + 1u : nullptr, top_k, moe_inter_local, latent_dim, wide_count, mixed);
        };
        if (k192) {
            err = launch_k192.template operator()<64u>(2u * sm121::kNumSms,
                wide_work ? wide_work + 1u : nullptr, mixed);
        } else {
            if (nosplit_w2) wide_w2.template operator()<true>();
            else wide_w2.template operator()<false>();
            err = cudaGetLastError();
        }
    } else if (latent_dim % 32u) err = launch.template operator()<false, false, 16u>();
    else if (!full_k) err = launch.template operator()<false, false, 32u>();
    else if (nosplit_w2) {
        // W13 owns a complete scale block even at M=1. Each W2 warp
        // computes two adjacent N panels or two m16 fragments.
        err = num_tokens <= 16u ? launch.template operator()<true, true, 128u>()
                                : launch.template operator()<true, false, 64u>();
    } else if (num_tokens <= 16u && csr_prepared && d_work_counters &&
               moe_inter_local <= latent_dim / 2u && !(reinterpret_cast<uintptr_t>(d_pair_out_scratch) & 7u)) {
        // Other aligned widths can reuse the corresponding local W2
        // slots for paired SiTU halves.
        err = num_tokens <= 8u ? launch.template operator()<true, true, 16u, 16u>()
                               : launch.template operator()<true, true, 32u, 16u>();
    } else if (num_tokens <= 8u) err = launch.template operator()<true, true, 16u>();
    else if (num_tokens <= 16u) err = launch.template operator()<true, true, 32u>();
    else err = launch.template operator()<true, false, 32u>();
    if (err != cudaSuccess) return err;

    // Stream ordering makes the FP8 buffer dead here, including on graph replay.
    auto* masks = reinterpret_cast<uint32_t*>(d_inter_fp8_scratch);
    const auto* fused_ids = words == 1u && experts.size() ? d_topk_ids : nullptr;
    if (!fused_ids) {
        const uint32_t mask_ctas = prefill ? sm121::kNumSms : 1u;
        if (mask_ctas > 1u) {
            err = cudaMemsetAsync(masks, 0, static_cast<size_t>(num_tokens) * words * sizeof(uint32_t), stream);
            if (err != cudaSuccess) return err;
        }
        S16_LAUNCH_KERNEL(
            s16_moe_build_token_masks_kernel, mask_ctas, 256u, 0u, stream,
            d_expert_offsets, d_expert_rows, d_expert_kslots, d_lpt_active_exps, d_num_active_exps,
            masks, num_tokens, words);
        err = cudaGetLastError();
        if (err != cudaSuccess) return err;
    }

    const uintptr_t ptrs = reinterpret_cast<uintptr_t>(d_pair_out_scratch) |
                           reinterpret_cast<uintptr_t>(d_out_latent_partial_f32) |
                           reinterpret_cast<uintptr_t>(d_out_latent_partial_bf16);
    if ((latent_dim & 7u) == 0u && (ptrs & 15u) == 0u) {
        // Seven independent 512-channel CTAs per 3584-D tree row.
        const uint32_t threads = prefill ? 448u : 64u;
        const dim3 combine_grid(num_tokens, prefill ? 1u : (latent_dim + 511u) / 512u);
        S16_LAUNCH_KERNEL(
            s16_moe_combine_ascending_discard_kernel<8u>, combine_grid, threads, 0u, stream,
            d_pair_out_scratch, masks, d_out_latent_partial_f32, d_out_latent_partial_bf16,
            words, top_k, latent_dim, fused_ids, experts);
    } else {
        const dim3 combine_grid(num_tokens, (latent_dim + 255u) / 256u);
        S16_LAUNCH_KERNEL(
            s16_moe_combine_ascending_discard_kernel<1u>, combine_grid, 256u, 0u, stream,
            d_pair_out_scratch, masks, d_out_latent_partial_f32, d_out_latent_partial_bf16,
            words, top_k, latent_dim, fused_ids, experts);
    }
    return cudaGetLastError();
}

cudaError_t launch_moe_post_combine_rmsnorm3584(
    const float* d_reduced_latent_f32,
    const bf16_t* d_routed_norm_weight,
    bf16_t* d_out_normed_latent_bf16,
    uint32_t num_tokens,
    uint32_t latent_dim,
    float eps,
    cudaStream_t stream)
{
    if (num_tokens == 0u || latent_dim == 0u) return cudaSuccess;
    S16_LAUNCH_KERNEL(
        s16_moe_post_combine_rmsnorm3584_kernel, num_tokens, 256u, 0u, stream,
        d_reduced_latent_f32, d_routed_norm_weight, d_out_normed_latent_bf16,
        num_tokens, latent_dim, eps);
    return cudaGetLastError();
}

template <uint32_t CTA_WARPS, uint32_t SK_WARPS, bool SINGLE_SLICE = false, typename OutT>
static inline cudaError_t launch_bf16_narrow(
    const bf16_t* a, const bf16_t* w, OutT* out,
    uint32_t M, uint32_t N, uint32_t K, cudaStream_t stream)
{
    const auto launch = [&]<uint32_t TileM, uint32_t Cols>() {
        constexpr uint32_t kWidth = CTA_WARPS / SK_WARPS * Cols;
        const uint32_t grid = (N + kWidth - 1u) / kWidth;
        S16_LAUNCH_KERNEL(
            (s16_gemm_bf16_narrow_m_subtile_kernel<OutT, TileM, CTA_WARPS, SK_WARPS, SINGLE_SLICE, Cols>),
            grid, CTA_WARPS * 32u, 0u, stream, a, w, out, M, N, K);
    };
    // Check occupancy *after* pairing columns. This also covers the 2-
    // and 4-warp split-K projections without changing the K partition.
    constexpr uint32_t paired_width = 2u * (CTA_WARPS / SK_WARPS);
    const uint32_t paired_grid = (N + paired_width - 1u) / paired_width;
    const auto tile = [&]<uint32_t TileM>() {
        if constexpr (SK_WARPS < 8u && CTA_WARPS >= 4u && (TileM >= 12u || (!SINGLE_SLICE && TileM >= 4u))) {
            if (paired_grid >= 2u * sm121::kNumSms && (TileM >= 12u || (M >= 4u && K >= 1024u)))
                return launch.template operator()<TileM, 2u>();
        }
        launch.template operator()<TileM, 1u>();
    };
    if (M == 1u) tile.template operator()<1u>();
    else if (M <= 4u) tile.template operator()<4u>();
    else if (M <= 8u) tile.template operator()<8u>();
    else if (M <= 12u) tile.template operator()<12u>();
    else if (M <= 16u) tile.template operator()<16u>();
    else if (M <= 24u) tile.template operator()<24u>();
    else tile.template operator()<32u>();
    return cudaGetLastError();
}

template <bool MX, uint32_t TileM, uint32_t TileN, uint32_t WarpM>
static cudaError_t launch_dense_two_stage(
    const void* a, const ue8m0_t* a_sc, const void* w, const ue8m0_t* w_sc,
    FusedSplitOutDesc out, uint32_t M, uint32_t K, cudaStream_t stream)
{
    constexpr uint32_t threads = (TileM / WarpM) * (TileN / 32u) * 32u;
    const dim3 grid(1u + (out.total_cols - 1u) / TileN, 1u + (M - 1u) / TileM);
    S16_LAUNCH_KERNEL((s16_gemm_dense_two_stage_kernel<MX, TileM, TileN, WarpM>),
        grid, threads, 0u, stream, static_cast<const uint8_t*>(a), a_sc,
        static_cast<const uint8_t*>(w), w_sc, out, M, K);
    return cudaGetLastError();
}

cudaError_t launch_dense_split_sm121(
    const void* a, const ue8m0_t* a_sc, const void* w, const ue8m0_t* w_sc,
    FusedSplitOutDesc out, uint32_t M, uint32_t K, cudaStream_t stream,
    bool packed_decode, uint32_t projection_cols)
{
    if (!M || !K) return cudaSuccess;
    if (!a || !w || !out.num_outs || out.num_outs > 6u || (out.prepacked && !w_sc) ||
        (out.sp_split_rows && (packed_decode || M <= 32u || out.sp_split_rows >= M || (out.sp_split_rows & 15u))) ||
        (a_sc != nullptr) != (w_sc != nullptr) ||
        (K & (a_sc ? 31u : 7u)) ||
        ((reinterpret_cast<uintptr_t>(a) | reinterpret_cast<uintptr_t>(w)) & 15u) ||
        ((reinterpret_cast<uintptr_t>(a_sc) | reinterpret_cast<uintptr_t>(w_sc)) & 3u))
        return cudaErrorInvalidValue;
    uint32_t cols = 0u;
    for (uint32_t i = 0; i < out.num_outs; ++i) {
        if (!out.dst[i] || !out.cols[i] || out.col_offs[i] != cols ||
            out.cols[i] > out.total_cols - cols) return cudaErrorInvalidValue;
        cols += out.cols[i];
    }
    if (cols != out.total_cols || (out.add_f32 && out.add_stride && out.add_stride < cols))
        return cudaErrorInvalidValue;
    if (a_sc) {
        if (packed_decode || M <= 32u) {
            // Only the row tile can depend on M. In particular an owner
            // and a peer may have different physical output widths.
            const uint32_t splits = mx_projection_splits(projection_cols ? projection_cols : cols, K);
            const auto narrow = [&]<uint32_t Rows, uint32_t Splits>() {
                constexpr uint32_t nw = mx_decode_nwarps(Rows, Splits);
                const dim3 grid(1u + (cols - 1u) / (8u * nw), 1u + (M - 1u) / Rows);
                S16_LAUNCH_KERNEL((s16_dense_mx_fast_decode_kernel<Rows, nw, Splits>),
                    grid, nw * Splits * 32u, 0u, stream, static_cast<const fp8_e4m3_t*>(a), a_sc,
                    static_cast<const fp8_e4m3_t*>(w), w_sc, out, M, K);
                return cudaGetLastError();
            };
            const auto dispatch = [&]<uint32_t Rows>() {
                if (splits == 8u) return narrow.template operator()<Rows, 8u>();
                if (splits == 4u) return narrow.template operator()<Rows, 4u>();
                if (splits == 2u) return narrow.template operator()<Rows, 2u>();
                return narrow.template operator()<Rows, 1u>();
            };
            if (M <= 4u) return dispatch.template operator()<4u>();
            if (M <= 8u) return dispatch.template operator()<8u>();
            return M <= 16u ? dispatch.template operator()<16u>() : dispatch.template operator()<32u>();
        }
        if (M >= 128u && static_cast<size_t>(M) * cols >= 128u * 128u * sm121::kNumSms)
            return launch_dense_two_stage<true, 128u, 128u, 64u>(a, a_sc, w, w_sc, out, M, K, stream);
        if (M <= 96u || cols < 256u)
            return launch_dense_two_stage<true, 64u, 64u, 32u>(a, a_sc, w, w_sc, out, M, K, stream);
        return launch_dense_two_stage<true, 64u, 128u, 32u>(a, a_sc, w, w_sc, out, M, K, stream);
    }
    if (M <= 32u)
        return launch_dense_two_stage<false, 32u, 32u, 16u>(a, a_sc, w, w_sc, out, M, K, stream);
    if (M <= 96u || cols < 256u)
        return launch_dense_two_stage<false, 64u, 64u, 32u>(a, a_sc, w, w_sc, out, M, K, stream);
    return launch_dense_two_stage<false, 64u, 128u, 32u>(a, a_sc, w, w_sc, out, M, K, stream);
}

template <typename OutT>
static inline cudaError_t dispatch_bf16_aligned_fast(
    const bf16_t* d_a_bf16,
    const bf16_t* d_w_bf16,
    OutT* d_out,
    uint32_t M,
    uint32_t N,
    uint32_t K,
    cudaStream_t stream, uint32_t projection_cols = 0u)
{
    // W=1 and W=2..32 must give bit-identical row projections. Pick the
    // K partition from N,K alone. Never split a short K into empty warps.
    if (M <= 32u) {
        const uint32_t width = projection_cols ? projection_cols : N;
        if (K <= 256u) {
            // Keep at least 192 warps even for the 224-column projection.
            if (width < 384u)
                return launch_bf16_narrow<2u, 1u, true>(d_a_bf16, d_w_bf16, d_out, M, N, K, stream);
            return launch_bf16_narrow<4u, 1u, true>(d_a_bf16, d_w_bf16, d_out, M, N, K, stream);
        }
        // A sharded router has only 56 columns. Keep a full CTA per
        // column, with the same eight K stripes at every decode width.
        if (width <= 128u && K >= 4096u)
            return launch_bf16_narrow<8u, 8u>(d_a_bf16, d_w_bf16, d_out, M, N, K, stream);
        if (width <= 512u && K >= 1024u)
            return launch_bf16_narrow<4u, 4u>(d_a_bf16, d_w_bf16, d_out, M, N, K, stream);
        if (width <= 1536u)
            return launch_bf16_narrow<4u, 2u>(d_a_bf16, d_w_bf16, d_out, M, N, K, stream);
        return launch_bf16_narrow<4u, 1u>(d_a_bf16, d_w_bf16, d_out, M, N, K, stream);
    }

    FusedSplitOutDesc out{};
    out.num_outs = 1u;
    out.dst[0] = d_out;
    out.cols[0] = out.total_cols = N;
    out.dst_is_f32[0] = sizeof(OutT) == sizeof(float);
    return launch_dense_split_sm121(d_a_bf16, nullptr, d_w_bf16, nullptr, out, M, K, stream);
}

cudaError_t launch_dense_gemm_bf16_or_mxfp8_wormhole(
    const bf16_t* d_a_bf16,
    const fp8_e4m3_t* d_a_fp8,
    const ue8m0_t* d_a_sfatom,
    const bf16_t* d_w_bf16,
    const fp8_e4m3_t* d_w_fp8,
    const ue8m0_t* d_w_sfatom,
    bf16_t* d_out_bf16,
    uint32_t M,
    uint32_t N,
    uint32_t K,
    bool use_mxfp8,
    GpuDirectRingControl* d_ring_ctrl,
    uint32_t* d_wave_cta_counters,
    uint64_t wormhole_seq,
    cudaStream_t stream, uint32_t projection_cols)
{
    if (M == 0u || N == 0u || K == 0u) return cudaSuccess;

    const bool wormhole_active =
        (d_ring_ctrl != nullptr && d_wave_cta_counters != nullptr && wormhole_seq != 0ULL);

    if (!use_mxfp8 && !wormhole_active && (K & 7u) == 0u &&
        ((reinterpret_cast<uintptr_t>(d_a_bf16) | reinterpret_cast<uintptr_t>(d_w_bf16)) & 15ULL) == 0ULL) {
        return dispatch_bf16_aligned_fast<bf16_t>(d_a_bf16, d_w_bf16, d_out_bf16, M, N, K, stream, projection_cols);
    }

    const uint32_t n_tiles = (N + 31u) / 32u;
    const uint32_t m_tiles = (M + 31u) / 32u;
    const dim3 grid(n_tiles, m_tiles, 1u);

    uint32_t w0_ctas = 0u;
    uint32_t w1_ctas = 0u;
    const uint32_t half_n = N / 2u;
    for (uint32_t nt = 0u; nt < n_tiles; ++nt) {
        if ((nt * 32u) < half_n) w0_ctas += m_tiles;
        else                     w1_ctas += m_tiles;
    }

    if (use_mxfp8 && d_a_fp8 != nullptr && d_w_fp8 != nullptr) {
        CUtensorMap tmap_a{};
        CUtensorMap tmap_w{};
        const bool ok_a = sm121::encode_tma_2d_u8_map(tmap_a, d_a_fp8, K, M, K, 128u, 32u, CU_TENSOR_MAP_SWIZZLE_NONE);
        const bool ok_w = sm121::encode_tma_2d_u8_map(tmap_w, d_w_fp8, K, N, K, 128u, 32u, CU_TENSOR_MAP_SWIZZLE_NONE);
        S16_LAUNCH_KERNEL(
            s16_gemm_mxfp8_tma_wormhole_kernel, grid, 128u, 0u, stream,
            tmap_a, tmap_w,
            d_a_fp8, d_a_sfatom, d_w_fp8, d_w_sfatom, d_out_bf16,
            M, N, K, (ok_a && ok_w),
            d_ring_ctrl, d_wave_cta_counters, w0_ctas, w1_ctas, wormhole_seq);
        return cudaGetLastError();
    }

    S16_LAUNCH_KERNEL(
        s16_gemm_bf16_tc_wormhole_kernel, grid, 128u, 0u, stream,
        d_a_bf16, d_w_bf16, d_out_bf16, M, N, K,
        d_ring_ctrl, d_wave_cta_counters, w0_ctas, w1_ctas, wormhole_seq);
    return cudaGetLastError();
}

static bool valid_dense_mxfp8_layout(
    const bf16_t* src, const fp8_e4m3_t* fp8, const ue8m0_t* scales, uint32_t K)
{
    return src && fp8 && scales && (K & 31u) == 0u &&
           ((reinterpret_cast<uintptr_t>(src) | reinterpret_cast<uintptr_t>(fp8)) & 15u) == 0u &&
           (reinterpret_cast<uintptr_t>(scales) & 3u) == 0u;
}

cudaError_t launch_quantize_bf16_weight_to_mxfp8_rowmajor(
    const bf16_t* d_src_bf16,
    fp8_e4m3_t* d_dst_fp8,
    ue8m0_t* d_dst_scales_rm,
    uint32_t N,
    uint32_t K,
    cudaStream_t stream, bool prepacked)
{
    if (N == 0u || K == 0u) return cudaSuccess;
    if (!valid_dense_mxfp8_layout(d_src_bf16, d_dst_fp8, d_dst_scales_rm, K))
        return cudaErrorInvalidValue;
    const dim3 grid(1u + (N - 1u) / 4u, std::min(65535u, 1u + (K - 1u) / 256u));
    S16_LAUNCH_KERNEL(
        s16_quantize_bf16_weight_to_mxfp8_rowmajor_kernel, grid, 128u, 0u, stream,
        d_src_bf16, d_dst_fp8, d_dst_scales_rm, N, K, prepacked);
    return cudaGetLastError();
}

template <uint32_t Rows, uint32_t NW, uint32_t SK, typename OutT>
static cudaError_t launch_dense_mxfp8_tile(
    const bf16_t* act, const fp8_e4m3_t* wt, const ue8m0_t* scales, OutT* out,
    uint32_t M, uint32_t N, uint32_t K, cudaStream_t stream, bool prepacked)
{
    // Count all split-K warps before narrowing an n8 tile. Each extra CTA
    // reloads and quantizes the activations. Keep the choice independent of M.
    uint32_t width = NW * 8u;
    if constexpr (NW == 1u) {
        constexpr uint32_t kMinWarps = 2u * sm121::kNumSms;
        if ((1u + (N - 1u) / 8u) * SK < kMinWarps)
            width = (1u + (N - 1u) / 4u) * SK < kMinWarps ? 2u : 4u;
    }
    const dim3 grid(1u + (N - 1u) / width, 1u + (M - 1u) / Rows);
    S16_LAUNCH_KERNEL(
        (s16_gemm_mxfp8_mxfp8_wavebal_kernel<OutT, Rows, NW, SK>),
        grid, NW * SK * 32u, 0u, stream, act, wt, scales, out, M, N, K, width, prepacked);
    return cudaGetLastError();
}

template <uint32_t Rows, typename OutT>
static cudaError_t launch_dense_mxfp8_narrow(
    const bf16_t* act, const fp8_e4m3_t* wt, const ue8m0_t* scales, OutT* out,
    uint32_t M, uint32_t N, uint32_t K, cudaStream_t stream, bool prepacked)
{
    // Rows changes only the number of m16 fragments. Every verification
    // width uses the same four-block rounds and ordered FP32 reduction.
    constexpr uint32_t kTwoWaves = 2u * sm121::kNumSms;
    if (N >= 32u * kTwoWaves)
        return launch_dense_mxfp8_tile<Rows, 4u, 1u>(act, wt, scales, out, M, N, K, stream, prepacked);
    if (N >= 16u * kTwoWaves) {
        if (K > 128u)
            return launch_dense_mxfp8_tile<Rows, 2u, 2u>(act, wt, scales, out, M, N, K, stream, prepacked);
        return launch_dense_mxfp8_tile<Rows, 2u, 1u>(act, wt, scales, out, M, N, K, stream, prepacked);
    }
    if (K >= 512u)
        return launch_dense_mxfp8_tile<Rows, 1u, 4u>(act, wt, scales, out, M, N, K, stream, prepacked);
    if (K > 128u)
        return launch_dense_mxfp8_tile<Rows, 1u, 2u>(act, wt, scales, out, M, N, K, stream, prepacked);
    return launch_dense_mxfp8_tile<Rows, 1u, 1u>(act, wt, scales, out, M, N, K, stream, prepacked);
}

template <typename OutT>
static cudaError_t dispatch_dense_mxfp8(
    const bf16_t* act, const fp8_e4m3_t* wt, const ue8m0_t* scales, OutT* out,
    uint32_t M, uint32_t N, uint32_t K, cudaStream_t stream, bool prepacked)
{
    if (M == 0u || N == 0u || K == 0u) return cudaSuccess;
    if (!out || !valid_dense_mxfp8_layout(act, wt, scales, K)) return cudaErrorInvalidValue;
    if (M <= 16u) return launch_dense_mxfp8_narrow<16u>(act, wt, scales, out, M, N, K, stream, prepacked);
    if (M <= 32u) return launch_dense_mxfp8_narrow<32u>(act, wt, scales, out, M, N, K, stream, prepacked);

    // Prefill reuses each B fragment across up to four m16 tiles, with
    // direct stores and no split-K reduction or auxiliary launch.
    const size_t tiles64 = static_cast<size_t>(1u + (M - 1u) / 64u) * (1u + (N - 1u) / 64u);
    if (M >= 64u && N >= 512u && tiles64 >= 2u * sm121::kNumSms)
        return launch_dense_mxfp8_tile<64u, 8u, 1u>(act, wt, scales, out, M, N, K, stream, prepacked);
    return launch_dense_mxfp8_tile<32u, 4u, 1u>(act, wt, scales, out, M, N, K, stream, prepacked);
}

cudaError_t launch_gemm_dense_mxfp8_sm121_bf16(
    const bf16_t* d_act_bf16,
    const fp8_e4m3_t* d_wt_fp8,
    const ue8m0_t* d_wt_scales_rm,
    bf16_t* d_out_bf16,
    uint32_t M,
    uint32_t N,
    uint32_t K,
    cudaStream_t stream, bool prepacked)
{
    return dispatch_dense_mxfp8(d_act_bf16, d_wt_fp8, d_wt_scales_rm, d_out_bf16, M, N, K, stream, prepacked);
}

cudaError_t launch_gemm_dense_mxfp8_sm121_f32(
    const bf16_t* d_act_bf16,
    const fp8_e4m3_t* d_wt_fp8,
    const ue8m0_t* d_wt_scales_rm,
    float* d_out_f32,
    uint32_t M,
    uint32_t N,
    uint32_t K,
    cudaStream_t stream, bool prepacked)
{
    return dispatch_dense_mxfp8(d_act_bf16, d_wt_fp8, d_wt_scales_rm, d_out_f32, M, N, K, stream, prepacked);
}

cudaError_t launch_gemm_mxfp8_mxfp4_sm121_f32(
    const bf16_t* d_act_bf16,
    const mxfp4_e2m1x2_t* d_wt_packed,
    const ue8m0_t* d_wt_sfatom,
    const uint8_t* d_wt_hybrid_blob,
    const uint32_t* d_wt_hybrid_offs,
    const InlineW2ScaleDesc* d_wt_inline_descs,
    float* d_out_f32,
    uint32_t M,
    uint32_t N,
    uint32_t K,
    cudaStream_t stream)
{
    if (M == 0u || N == 0u || K == 0u) return cudaSuccess;

    if ((K & 31u) == 0u &&
        ((reinterpret_cast<uintptr_t>(d_act_bf16) | reinterpret_cast<uintptr_t>(d_wt_packed)) & 15ULL) == 0ULL) {
        const uint32_t k_blocks = K >> 5u;
        if (M <= 16u) {
            if (((N + 31u) / 32u) < 192u && k_blocks >= 16u) {
                const dim3 grid((N + 15u) / 16u, 1u, 1u);
                S16_LAUNCH_KERNEL(
                    (s16_gemm_mxfp8_mxfp4_wavebal_f32_kernel<16u, 2u, 2u>), grid, 128u, 0u, stream,
                    d_act_bf16, d_wt_packed, d_wt_sfatom, d_wt_hybrid_blob, d_wt_hybrid_offs, d_wt_inline_descs,
                    d_out_f32, M, N, K);
            } else {
                const dim3 grid((N + 31u) / 32u, 1u, 1u);
                S16_LAUNCH_KERNEL(
                    (s16_gemm_mxfp8_mxfp4_wavebal_f32_kernel<16u, 4u, 1u>), grid, 128u, 0u, stream,
                    d_act_bf16, d_wt_packed, d_wt_sfatom, d_wt_hybrid_blob, d_wt_hybrid_offs, d_wt_inline_descs,
                    d_out_f32, M, N, K);
            }
            return cudaGetLastError();
        }
        const uint32_t m_tiles32 = (M + 31u) / 32u;
        if (((N + 31u) / 32u) * m_tiles32 < 96u && k_blocks >= 16u) {
            const dim3 grid((N + 15u) / 16u, m_tiles32, 1u);
            S16_LAUNCH_KERNEL(
                (s16_gemm_mxfp8_mxfp4_wavebal_f32_kernel<32u, 2u, 2u>), grid, 128u, 0u, stream,
                d_act_bf16, d_wt_packed, d_wt_sfatom, d_wt_hybrid_blob, d_wt_hybrid_offs, d_wt_inline_descs,
                d_out_f32, M, N, K);
        } else {
            const dim3 grid((N + 31u) / 32u, m_tiles32, 1u);
            S16_LAUNCH_KERNEL(
                (s16_gemm_mxfp8_mxfp4_wavebal_f32_kernel<32u, 4u, 1u>), grid, 128u, 0u, stream,
                d_act_bf16, d_wt_packed, d_wt_sfatom, d_wt_hybrid_blob, d_wt_hybrid_offs, d_wt_inline_descs,
                d_out_f32, M, N, K);
        }
        return cudaGetLastError();
    }

    const dim3 grid((N + 31u) / 32u, (M + 31u) / 32u, 1u);
    S16_LAUNCH_KERNEL(
        s16_gemm_mxfp8_mxfp4_f32_kernel, grid, 128u, 0u, stream,
        d_act_bf16, d_wt_packed, d_wt_sfatom,
        d_wt_hybrid_blob, d_wt_hybrid_offs, d_wt_inline_descs,
        d_out_f32, M, N, K);
    return cudaGetLastError();
}

cudaError_t launch_gemm_bf16_sm121_f32(
    const bf16_t* d_a_bf16,
    const bf16_t* d_w_bf16,
    float* d_out_f32,
    uint32_t M,
    uint32_t N,
    uint32_t K,
    cudaStream_t stream)
{
    if (M == 0u || N == 0u || K == 0u) return cudaSuccess;

    if ((K & 7u) == 0u &&
        ((reinterpret_cast<uintptr_t>(d_a_bf16) | reinterpret_cast<uintptr_t>(d_w_bf16)) & 15ULL) == 0ULL) {
        return dispatch_bf16_aligned_fast<float>(d_a_bf16, d_w_bf16, d_out_f32, M, N, K, stream);
    }

    const dim3 grid((N + 31u) / 32u, (M + 31u) / 32u, 1u);
    S16_LAUNCH_KERNEL(
        s16_gemm_bf16_tc_f32_kernel, grid, 128u, 0u, stream,
        d_a_bf16, d_w_bf16, d_out_f32, M, N, K);
    return cudaGetLastError();
}

} // namespace s16::kernels

#endif /* S16_CUDA_DEVICE_COMPILATION */
