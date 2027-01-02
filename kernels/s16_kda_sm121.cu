#include "s16_kernels.cuh"

#if S16_CUDA_DEVICE_COMPILATION

namespace s16::kernels {

static_assert(sizeof(KdaConvGateSmem)   <= 101376, "GB10 sm_121a 99 KiB SMEM limit");
static_assert(sizeof(KdaChunkWySmem)    <= 101376, "GB10 sm_121a 99 KiB SMEM limit");

/* ============================================================================
 * 1. Fused Causal Short-Conv1d(W=4) + SiLU + Per-Head L2Norm + kda_safe_gate
 *
 *   - Causal conv1d (kernel=4, FP32 weights, bias-free) supporting BOTH linear
 *     sequences (parent_idx == nullptr) AND branching W<=32 speculative trees!
 *   - SiLU(u) = u / (1 + exp(-u))
 *   - Per-head L2 normalization: x_hat = x / sqrt(||x||_2^2 + 1e-6)
 *   - Bounded sigmoid log-decay gate:
 *       g[t, h, d] = -5.0 * sigmoid(exp(A_log[h]) * (a_raw[t, h, d] + dt_bias[h, d]))
 *       beta[t, h] = sigmoid(b_raw[t, h])
 * ============================================================================ */

__device__ __forceinline__ float eval_tree_conv4_silu(
    const bf16_t* __restrict__ x_raw,     /* [num_nodes, proj_dim] */
    const int16_t* __restrict__ parent,   /* [num_nodes] or nullptr */
    const float* __restrict__ conv_w4,    /* [4] FP32 weights for this channel */
    const bf16_t* __restrict__ base_hist, /* [3, proj_dim] history steps -3, -2, -1 */
    uint32_t node_idx,
    uint32_t ch,
    uint32_t proj_dim,
    const WireRowMeta* __restrict__ rows,
    bf16_t* raw_dst)
{
    /* Gather the 4 causal ancestor inputs [x_{t-3}, x_{t-2}, x_{t-1}, x_t] */
    float x_win[4] = {0.0f, 0.0f, 0.0f, 0.0f};
    const bf16_t x = x_raw[static_cast<size_t>(node_idx) * proj_dim + ch];
    if (raw_dst) *raw_dst = x;
    x_win[3] = x.to_float();

    if (rows != nullptr || parent != nullptr) {
        int32_t cur = static_cast<int32_t>(node_idx);
        for (int step_back = 1; step_back <= 3; ++step_back) {
            const int32_t p = rows ? rows[cur].parent_row : static_cast<int32_t>(parent[cur]);
            if (p >= 0) {
                x_win[3 - step_back] = x_raw[static_cast<size_t>(p) * proj_dim + ch].to_float();
                cur = p;
            } else {
                /* Reached tree root: read remaining history from base_hist[2 - (rem - step_back)] */
                for (int rem = step_back; rem <= 3; ++rem) {
                    const int hist_slot = 2 - (rem - step_back); /* 2 = t-1, 1 = t-2, 0 = t-3 */
                    if (base_hist != nullptr && hist_slot >= 0) {
                        x_win[3 - rem] =
                            base_hist[static_cast<size_t>(hist_slot) * proj_dim + ch].to_float();
                    }
                }
                break;
            }
        }
    } else {
        for (int step_back = 1; step_back <= 3; ++step_back) {
            const int32_t prev = static_cast<int32_t>(node_idx) - step_back;
            if (prev >= 0) {
                x_win[3 - step_back] = x_raw[static_cast<size_t>(prev) * proj_dim + ch].to_float();
            } else if (base_hist != nullptr) {
                const int hist_slot = 3 + prev; /* prev=-1 -> 2, prev=-2 -> 1, prev=-3 -> 0 */
                if (hist_slot >= 0) {
                    x_win[3 - step_back] =
                        base_hist[static_cast<size_t>(hist_slot) * proj_dim + ch].to_float();
                }
            }
        }
    }

    const float u = conv_w4[0] * x_win[0] + conv_w4[1] * x_win[1] +
                    conv_w4[2] * x_win[2] + conv_w4[3] * x_win[3];
    return u / (1.0f + expf(-u));
}

// One block-32 activation per warp. Broadcast this row to all 16 MMA rows
// and keep the same four K32 steps and BF16 boundary as dense_split.
__device__ __forceinline__ bf16_t kda_project_fb(
    KdaConvGateSmem& smem, const bf16_t* fa, const fp8_e4m3_t* fb,
    const ue8m0_t* fb_sc, uint32_t node, uint32_t h, bool prepacked)
{
    static_assert(mx_projection_splits(768u, 128u) == 1u);
    const uint32_t tid = threadIdx.x;
    sm121::warp_store_bf16_mxfp8_rm(fa[node * 128u + tid], smem.fa, smem.fa_sc, 0u, tid, 128u);
    __syncthreads();

    const uint32_t lane = tid & 31u, g = lane >> 2u, t = lane & 3u;
    const auto* a = reinterpret_cast<const uint32_t*>(smem.fa) + t;
    const uint32_t sa = *reinterpret_cast<const uint32_t*>(smem.fa_sc);
    float result = 0.0f;
    #pragma unroll
    for (uint32_t tile = 0u; tile < 4u; ++tile) {
        // Interleave the first and second four columns. MMA yields columns
        // (2*t, 2*t+1), so each octet can select its own (t, t+4) in place.
        const uint32_t col = h * 128u + (tid & ~31u) + tile * 8u + g / 2u + (g & 1u) * 4u;
        const auto* b = reinterpret_cast<const uint32_t*>(fb + col * 128u);
        const uint32_t sb = __ldg(reinterpret_cast<const uint32_t*>(fb_sc + col * 4u));
        float4 d{};
        const auto step = [&]<uint16_t K>() {
            const uint32_t lo = a[K * 8u], hi = a[K * 8u + 4u];
            const uint32_t word = K * 8u + t;
            const uint32_t b0 = prepacked ? mx_b_word(word) : word;
            const uint32_t b1 = prepacked ? mx_b_word(word + 4u) : word + 4u;
            sm121::mma_m16n8k32_mxf8f8<K, K>(d.x, d.y, d.z, d.w, lo, lo, hi, hi,
                __ldg(b + b0), __ldg(b + b1), sa, sb);
        };
        step.template operator()<0u>();
        step.template operator()<1u>();
        step.template operator()<2u>();
        step.template operator()<3u>();
        if ((lane >> 3u) == tile) result = (lane & 4u) ? d.y : d.x;
    }
    return bf16_t::from_float(result);
}

__global__ void s16_kda_fused_conv_silu_l2_gate_kernel(
    const bf16_t* __restrict__ q_raw,
    const bf16_t* __restrict__ k_raw,
    const bf16_t* __restrict__ v_raw,
    const int16_t* __restrict__ parent_idx,
    const float* __restrict__ q_conv_w,
    const float* __restrict__ k_conv_w,
    const float* __restrict__ v_conv_w,
    const bf16_t* __restrict__ base_conv_hist,
    const bf16_t* __restrict__ a_raw_bf16,
    const float* __restrict__ a_log_f32,
    const float* __restrict__ dt_bias_f32,
    const bf16_t* __restrict__ b_raw_bf16,
    float* __restrict__ out_q_hat,
    float* __restrict__ out_k_hat,
    float* __restrict__ out_v_conv,
    float* __restrict__ out_g_log,
    float* __restrict__ out_beta,
    uint32_t num_nodes,
    uint32_t local_heads,
    uint32_t head_dim,
    float l2_eps,
    float gate_lower_bound,
    const WireRowMeta* __restrict__ rows,
    bf16_t* __restrict__ out_raw_qkv,
    const bf16_t* __restrict__ fa,
    const fp8_e4m3_t* __restrict__ fb,
    const ue8m0_t* __restrict__ fb_sc, bool fb_prepacked)
{
    __shared__ KdaConvGateSmem smem;
    static_assert(sizeof(KdaConvGateSmem) <= 101376, "GB10 sm_121a 99 KiB SMEM limit");

    /* Grid: (local_heads, num_nodes), Block: 128 threads (covers head_dim <= 128) */
    const uint32_t h    = blockIdx.x;
    const uint32_t node = blockIdx.y;
    if (h >= local_heads || node >= num_nodes) return;

    const uint32_t tid     = threadIdx.x;
    const uint32_t warp_id = tid >> 5u;
    const uint32_t lane    = tid & 31u;
    const uint32_t num_warps = blockDim.x >> 5u;

    const uint32_t proj_dim = local_heads * head_dim;
    const uint32_t ch = h * head_dim + tid;
    const size_t out_off = (static_cast<size_t>(node) * local_heads + h) * head_dim;
    const bf16_t projected = fa ? kda_project_fb(smem, fa, fb, fb_sc, node, h, fb_prepacked) : bf16_t{};

    if (base_conv_hist && rows) {
        base_conv_hist += static_cast<size_t>(rows[node].slot) * 9u * proj_dim;
    }
    const bf16_t* q_hist = (base_conv_hist != nullptr) ? (base_conv_hist + 0u * 3u * proj_dim) : nullptr;
    const bf16_t* k_hist = (base_conv_hist != nullptr) ? (base_conv_hist + 1u * 3u * proj_dim) : nullptr;
    const bf16_t* v_hist = (base_conv_hist != nullptr) ? (base_conv_hist + 2u * 3u * proj_dim) : nullptr;

    float q_val = 0.0f;
    float k_val = 0.0f;
    float v_val = 0.0f;
    if (tid < head_dim) {
        bf16_t* raw = out_raw_qkv ? out_raw_qkv + size_t(node) * 3u * proj_dim + ch : nullptr;
        q_val = eval_tree_conv4_silu(q_raw, parent_idx, q_conv_w + static_cast<size_t>(ch) * 4u,
                                     q_hist, node, ch, proj_dim, rows, raw);
        k_val = eval_tree_conv4_silu(k_raw, parent_idx, k_conv_w + static_cast<size_t>(ch) * 4u,
                                     k_hist, node, ch, proj_dim, rows, raw ? raw + proj_dim : nullptr);
        v_val = eval_tree_conv4_silu(v_raw, parent_idx, v_conv_w + static_cast<size_t>(ch) * 4u,
                                     v_hist, node, ch, proj_dim, rows, raw ? raw + 2u * proj_dim : nullptr);
        out_v_conv[out_off + tid] = v_val;

        /* kda_safe_gate: g = -5.0 * sigmoid(exp(A_log[h]) * (a_raw[h, d] + dt_bias[h, d])) */
        const float exp_a = expf(a_log_f32[h]);
        const float a_in  = (fa ? projected : a_raw_bf16[out_off + tid]).to_float() + dt_bias_f32[ch];
        const float sig_a = 1.0f / (1.0f + expf(-(exp_a * a_in)));
        out_g_log[out_off + tid] = gate_lower_bound * sig_a;
    }

    if (tid == 0u) {
        const float b_in = b_raw_bf16[static_cast<size_t>(node) * local_heads + h].to_float();
        out_beta[static_cast<size_t>(node) * local_heads + h] = 1.0f / (1.0f + expf(-b_in));
    }

    /* Per-head L2 norm of q_val and k_val across head_dim */
    const float w_q_sq = sm121::warp_sum_f32(q_val * q_val);
    const float w_k_sq = sm121::warp_sum_f32(k_val * k_val);
    if (lane == 0u) {
        smem.warp_l2_sq[warp_id]      = w_q_sq;
        smem.warp_l2_sq[16u + warp_id] = w_k_sq;
    }
    __syncthreads();

    if (warp_id == 0u) {
        float q_sq = (lane < num_warps) ? smem.warp_l2_sq[lane] : 0.0f;
        float k_sq = (lane < num_warps) ? smem.warp_l2_sq[16u + lane] : 0.0f;
        q_sq = sm121::warp_sum_f32(q_sq);
        k_sq = sm121::warp_sum_f32(k_sq);
        if (lane == 0u) {
            smem.head_inv_l2[0] = rsqrtf(q_sq + l2_eps);
            smem.head_inv_l2[1] = rsqrtf(k_sq + l2_eps);
        }
    }
    __syncthreads();

    if (tid < head_dim) {
        out_q_hat[out_off + tid] = q_val * smem.head_inv_l2[0];
        out_k_hat[out_off + tid] = k_val * smem.head_inv_l2[1];
    }
}

/* ============================================================================
 * 2. Tree verification. Each warp owns one contiguous value row of the
 *    recurrent matrix. Four FP32 registers per lane cover a full 128-D row.
 *    A fork reuses the exact FP32 deltas of its ancestors. A chain continues
 *    from the previous state without any reload.
 * ============================================================================ */

__device__ __forceinline__ int32_t kda_parent(
    const WireRowMeta* rows, const int16_t* parents,
    uint32_t first, uint32_t node)
{
    if (!rows) return static_cast<int32_t>(parents[first + node]);
    const int32_t global_parent = rows[first + node].parent_row;
    return global_parent < 0 ? -1 : global_parent - static_cast<int32_t>(first);
}

constexpr uint32_t kKdaTileSteps = 16u;

// Two 128-channel rows per CTA iteration. Each producer also writes its
// original FP32 replay data once, before applying the exponential to g.
template <bool Verify>
__device__ __forceinline__ void kda_stage_steps(
    KdaStep* tile, const float* q, const float* k, const float* v, const float* g,
    const float* beta, float scale, uint32_t first, uint32_t count, uint32_t heads, uint32_t dim,
    const int16_t* parents = nullptr, const WireRowMeta* rows = nullptr,
    float* log_k = nullptr, float* log_v = nullptr, float* log_g = nullptr, float* log_beta = nullptr)
{
    const uint32_t tid = threadIdx.x;
    const uint32_t h = blockIdx.y;
    const uint32_t d = tid % S16_K31_KDA_HEAD_DIM;
    if (tid < count) {
        const size_t th = static_cast<size_t>(first + tid) * heads + h;
        const float b = beta[th];
        tile[tid].beta = b;
        if constexpr (Verify) {
            tile[tid].parent = kda_parent(rows, parents, first, tid);
            if (!blockIdx.x && log_beta) log_beta[th] = b;
        }
    }
    const uint32_t t = tid / kKdaValueRows;
    const uint32_t value = blockIdx.x * kKdaValueRows + tid % kKdaValueRows;
    if (t < count && value < dim) {
        const size_t off = (static_cast<size_t>(first + t) * heads + h) * dim + value;
        const float x = v[off];
        tile[t].v[tid % kKdaValueRows] = x;
        if constexpr (Verify) {
            if (log_v) log_v[off] = x;
        }
    }
    if (d < dim) {
        #pragma unroll 4
        for (uint32_t j = tid / S16_K31_KDA_HEAD_DIM; j < count;
             j += kKdaValueRows * 32u / S16_K31_KDA_HEAD_DIM) {
            const size_t off = (static_cast<size_t>(first + j) * heads + h) * dim + d;
            const float key = k[off];
            const float gate = g[off];
            tile[j].q[d] = q[off] * scale;
            tile[j].k[d] = key;
            tile[j].decay[d] = expf(gate);
            if constexpr (Verify) {
                if (!blockIdx.x && log_k) log_k[off] = key;
                if (!blockIdx.x && log_g) log_g[off] = gate;
            }
        }
    }
}

// Use identical reduction order during verification and replay. The warp
// owns the complete state row and all lanes participate, even for dim < 128.
template <bool Staged = false>
__device__ __forceinline__ float kda_warp_step(
    float (&state)[4], const float* k, const float* g, float v, float beta,
    uint32_t dim, uint32_t lane)
{
    float key[4];
    float pred = 0.0f;
    #pragma unroll
    for (uint32_t i = 0u; i < 4u; ++i) {
        const uint32_t d = lane + i * 32u;
        key[i] = 0.0f;
        if (d < dim) {
            key[i] = k[d];
            state[i] = __fmul_rn(state[i], Staged ? g[d] : expf(g[d]));
            pred += state[i] * key[i];
        }
    }
    const float delta = beta * (v - sm121::warp_sum_f32(pred));
    #pragma unroll
    for (uint32_t i = 0u; i < 4u; ++i) state[i] = __fmaf_rn(delta, key[i], state[i]);
    return delta;
}

__device__ __forceinline__ float kda_readout_partial(
    const float (&state)[4], const KdaStep& step, uint32_t dim, uint32_t lane)
{
    float dot = 0.0f;
    #pragma unroll
    for (uint32_t i = 0; i < 4u; ++i) {
        const uint32_t d = lane + i * 32u;
        if (d < dim) dot += state[i] * step.q[d];
    }
    return dot;
}

// Fuse one XOR stage for two independent readouts. The low lanes keep
// the first sum and the high lanes keep the second, both in lane-0 order.
template <uint32_t Offset>
__device__ __forceinline__ float kda_fold_pair(float x, float y, uint32_t lane)
{
    const bool high = (lane & Offset) != 0u;
    const float peer = __shfl_xor_sync(0xffffffffu, high ? x : y, Offset);
    return high ? peer + y : x + peer;
}

__device__ __forceinline__ void kda_prefill_tile(
    KdaStep* tile, float* results, float (&state)[4], const float* q, const float* k, const float* v,
    const float* g, const float* beta, float* output, float scale, uint32_t first,
    uint32_t count, uint32_t heads, uint32_t dim)
{
    const uint32_t warp = threadIdx.x >> 5u;
    const uint32_t lane = threadIdx.x & 31u;
    const uint32_t value = blockIdx.x * kKdaValueRows + warp;
    kda_stage_steps<false>(tile, q, k, v, g, beta, scale, first, count, heads, dim);
    __syncthreads();
    if (value < dim) {
        // Only the state update feeds the next time step. Reduce four
        // independent outputs in six shuffles instead of twenty, still
        // following the 16, 8, 4, 2, 1 butterfly for every output.
        uint32_t t = 0u;
        #pragma unroll 1
        for (; t + 4u <= count; t += 4u) {
            float dot[4];
            #pragma unroll
            for (uint32_t i = 0u; i < 4u; ++i) {
                const KdaStep& step = tile[t + i];
                kda_warp_step<true>(state, step.k, step.decay, step.v[warp], step.beta, dim, lane);
                dot[i] = kda_readout_partial(state, step, dim, lane);
            }
            const float even = kda_fold_pair<16u>(dot[0], dot[2], lane);
            const float odd  = kda_fold_pair<16u>(dot[1], dot[3], lane);
            float sum = kda_fold_pair<8u>(even, odd, lane);
            #pragma unroll
            for (uint32_t off = 4u; off; off >>= 1u)
                sum += __shfl_xor_sync(0xffffffffu, sum, off);
            if ((lane & 7u) == 0u)
                results[(t + (lane >> 3u)) * kKdaValueRows + warp] = sum;
        }
        for (; t < count; ++t) {
            const KdaStep& step = tile[t];
            kda_warp_step<true>(state, step.k, step.decay, step.v[warp], step.beta, dim, lane);
            const float dot = sm121::warp_sum_f32(kda_readout_partial(state, step, dim, lane));
            if (lane == 0u) results[t * kKdaValueRows + warp] = dot;
        }
    }
    __syncthreads();
    // Drain eight adjacent values together. The next tile's staging barrier
    // protects these reads before any warp can publish another result.
    const uint32_t t = threadIdx.x / kKdaValueRows;
    const uint32_t col = blockIdx.x * kKdaValueRows + threadIdx.x % kKdaValueRows;
    if (t < count && col < dim)
        output[(static_cast<size_t>(first + t) * heads + blockIdx.y) * dim + col] = results[threadIdx.x];
}

// Keep the state in registers across tiles. Tail warps still contribute
// to the cooperative loads and participate in both barriers.
__global__ void s16_kda_linear_prefill_kernel(
    const float* __restrict__ q, const float* __restrict__ k,
    const float* __restrict__ v, const float* __restrict__ g,
    const float* __restrict__ beta, float* __restrict__ ssm,
    float* __restrict__ output, uint32_t rows, uint32_t heads, uint32_t dim,
    const PrefillSpan* __restrict__ spans, float* __restrict__ snaps, uint32_t layers,
    uint32_t first_step)
{
    __shared__ KdaStep tile[kKdaTileSteps];
    __shared__ float results[kKdaTileSteps * kKdaValueRows];
    static_assert(sizeof(tile) + sizeof(results) <= 101376u);
    const float scale = rsqrtf(static_cast<float>(dim));
    const uint32_t h = blockIdx.y;
    const uint32_t warp = threadIdx.x >> 5u;
    const uint32_t value = blockIdx.x * kKdaValueRows + warp;
    const uint32_t lane = threadIdx.x & 31u;
    const PrefillSpan* span = spans ? spans + blockIdx.z : nullptr;
    const uint32_t start = span ? span->first : 0u;
    const uint32_t count_all = span ? span->count : rows;
    if (start >= rows || count_all > rows - start) return;
    const size_t state_stride = static_cast<size_t>(heads) * dim * dim;
    const size_t local = (static_cast<size_t>(h) * dim + value) * dim;
    const size_t base = local + (span ? span->slot * state_stride : 0u);
    float state[4];
    #pragma unroll
    for (uint32_t i = 0; i < 4u; ++i) {
        const uint32_t d = lane + i * 32u;
        state[i] = value < dim && d < dim ? ssm[base + d] : 0.0f;
    }
    // Keep a live row in registers through checkpoint boundaries. A snapshot
    // cuts just the inner scan tile, leaving all projection GEMMs batched.
    uint32_t next = 0u;
    // WY has already stored any aligned interior checkpoints. Keep the
    // original span, slot and absolute row indices for the linear suffix.
    if (first_step && span && snaps)
        while (next < 3u && span->snap_rows[next] <= first_step) ++next;
    for (uint32_t done = first_step; done < count_all; ) {
        const uint32_t first = start + done;
        const uint32_t snap = span && snaps && next < 3u ? span->snap_rows[next] : 0u;
        const uint32_t end = snap > done ? min(count_all, snap) : count_all;
        const uint32_t count = min(kKdaTileSteps, end - done);
        // Specialize complete tiles, keeping rsqrtf(dim) outside this
        // branch to match the runtime rounding used by verification.
        if (dim == S16_K31_KDA_HEAD_DIM && count == kKdaTileSteps) {
            kda_prefill_tile(tile, results, state, q, k, v, g, beta, output, scale, first,
                             kKdaTileSteps, heads, S16_K31_KDA_HEAD_DIM);
        } else {
            kda_prefill_tile(tile, results, state, q, k, v, g, beta, output, scale, first, count, heads, dim);
        }
        done += count;
        if (done == snap) {
            const size_t dst = span->snap_ids[next++] * state_stride * layers + local;
            #pragma unroll
            for (uint32_t i = 0; i < 4u; ++i) {
                const uint32_t d = lane + i * 32u;
                if (value < dim && d < dim) snaps[dst + d] = state[i];
            }
        }
    }
    #pragma unroll
    for (uint32_t i = 0; i < 4u; ++i) {
        const uint32_t d = lane + i * 32u;
        if (value < dim && d < dim) ssm[base + d] = state[i];
    }
}

__global__ void s16_kda_delta_log_tree_verify_kernel(
    const float* __restrict__ q_hat,
    const float* __restrict__ k_hat,
    const float* __restrict__ v_conv,
    const float* __restrict__ g_log,
    const float* __restrict__ beta,
    const int16_t* __restrict__ parent_idx,
    const float* __restrict__ committed_ssm,
    float* __restrict__ out_attn_f32,
    float*  __restrict__ out_delta_k_f32,
    float*  __restrict__ out_delta_v_f32,
    float*  __restrict__ out_delta_g_f32,
    float* __restrict__ out_delta_beta_f32,
    uint32_t num_active_slots,
    uint32_t num_tree_nodes,
    uint32_t local_heads,
    uint32_t head_dim,
    const KdaVerifySpan* __restrict__ spans,
    const WireRowMeta* __restrict__ rows,
    bool ancestor_masks)
{
    S16_EXTERN_SHARED_BYTES(raw_steps);
    auto* tile = reinterpret_cast<KdaStep*>(raw_steps);
    const uint32_t batch = blockIdx.z;
    const uint32_t h = blockIdx.y;
    const uint32_t warp = threadIdx.x >> 5u;
    const uint32_t v = blockIdx.x * kKdaValueRows + warp;
    const uint32_t lane = threadIdx.x & 31u;
    if (batch >= num_active_slots || h >= local_heads) return;
    const KdaVerifySpan span = spans ? spans[batch] :
        KdaVerifySpan{batch, batch * num_tree_nodes, num_tree_nodes};
    if (span.count > S16_DSPARK_MAX_TREE_NODES || span.count > num_tree_nodes) return;
    const size_t sbase = ((static_cast<size_t>(span.slot) * local_heads + h) * head_dim + v) * head_dim;
    float initial[4], state[4];
    #pragma unroll
    for (uint32_t i = 0u; i < 4u; ++i) {
        const uint32_t d = lane + 32u * i;
        state[i] = initial[i] = v < head_dim && d < head_dim ? committed_ssm[sbase + d] : 0.0f;
    }

    kda_stage_steps<true>(tile, q_hat, k_hat, v_conv, g_log, beta, rsqrtf(static_cast<float>(head_dim)),
                          span.first, span.count, local_heads, head_dim, parent_idx, rows,
                          out_delta_k_f32, out_delta_v_f32, out_delta_g_f32, out_delta_beta_f32);
    if (ancestor_masks && warp == 0u) {
        // Only warp zero writes parents. Publish the completed masks to
        // all eight value rows with the existing staging barrier.
        __syncwarp();
        if (lane == 0u) kda_prepare_ancestor_masks(tile, span.count);
    }
    __syncthreads();
    if (v >= head_dim) return;
    // The XOR sum broadcasts one delta to the entire warp. Lane u keeps it
    // for node u, so forks can replay without another prediction reduction.
    static_assert(S16_DSPARK_MAX_TREE_NODES <= 32u);
    float saved_delta = 0.0f;
    for (uint32_t u = 0u; u < span.count; ++u) {
        const int32_t entry = tile[u].parent;
        const bool continues = ancestor_masks ? kda_mask_continues(uint32_t(entry), u)
                                             : entry == static_cast<int32_t>(u) - 1;
        if (!continues) {
            #pragma unroll
            for (uint32_t i = 0u; i < 4u; ++i) state[i] = initial[i];
            // Topological numbering makes the set bits a root-to-parent path.
            uint32_t path = ancestor_masks ? uint32_t(entry) : 0u;
            if (!ancestor_masks)
                for (int32_t p = entry; p >= 0; p = tile[p].parent) path |= 1u << p;
            for (; path; path &= path - 1u) {
#ifdef __CUDA_ARCH__
                const uint32_t node = __ffs(path) - 1;
#else
                const uint32_t node = std::countr_zero(path);
#endif
                const KdaStep& step = tile[node];
                const float delta = __shfl_sync(0xffffffffu, saved_delta, node);
                #pragma unroll
                for (uint32_t i = 0u; i < 4u; ++i) {
                    const uint32_t d = lane + i * 32u;
                    if (d < head_dim) {
                        const float decayed = __fmul_rn(state[i], step.decay[d]);
                        state[i] = __fmaf_rn(delta, step.k[d], decayed);
                    }
                }
            }
        }
        const KdaStep& step = tile[u];
        const float delta = kda_warp_step<true>(state, step.k, step.decay, step.v[warp], step.beta, head_dim, lane);
        if (lane == u) saved_delta = delta;
        const float result = sm121::warp_sum_f32(kda_readout_partial(state, step, head_dim, lane));
        if (lane == 0u)
            out_attn_f32[(static_cast<size_t>(span.first + u) * local_heads + h) * head_dim + v] = result;
    }
}

/* ============================================================================
 * 3. Accepted-path replay. Read and write each SSM row once per commit.
 *    The optional probe output uses the same math without mutating the slot.
 * ============================================================================ */

// The extra grid plane uses one block per KV layer and one per accepted
// tap row. A KV block processes the path in order. Every word keeps the same
// thread, so a later downward move cannot overwrite an unread source.
__device__ __forceinline__ void commit_tree_aux(
    TreeCommitBatch batch, const TreeCommit& item, uint32_t block)
{
    const uint32_t slot = item.kda.slot;
    if (!block && !threadIdx.x) batch.seq_lens[slot] = item.new_len;
    const uint32_t layers = batch.owned > batch.mla_layers ? batch.owned : batch.mla_layers;
    const uint32_t* pages = batch.pages + static_cast<size_t>(slot) * batch.page_stride;
    for (uint32_t mask = item.kda.path_mask, node = 0, accepted = 0; mask; mask >>= 1u, ++node) {
        if (!(mask & 1u)) continue;
        if (block >= layers) {
            if (!batch.pending) return;
            if (block == layers + accepted) {
                const size_t src = static_cast<size_t>(item.kda.first + node) * batch.tap_stride + batch.col_offset;
                const size_t dst = (static_cast<size_t>(slot) * kMaxWireTreeNodes +
                                    item.pending_offset + accepted) * batch.local_width;
                for (uint32_t i = threadIdx.x; i < batch.local_width; i += blockDim.x)
                    batch.pending[dst + i] = batch.taps[src + i];
                return;
            }
        } else if (node != accepted) {
            const uint32_t a = item.base_pos + node, b = item.base_pos + accepted;
            const size_t plane = static_cast<size_t>(block) * batch.max_pages * kKvPageTokens;
            const size_t src = plane + pages[a / kKvPageTokens] * kKvPageTokens + a % kKvPageTokens;
            const size_t dst = plane + pages[b / kKvPageTokens] * kKvPageTokens + b % kKvPageTokens;
            if (block < batch.owned) {
                const auto* from = reinterpret_cast<const uint32_t*>(batch.mla + src);
                auto* to = reinterpret_cast<uint32_t*>(batch.mla + dst);
                for (uint32_t w = threadIdx.x; w < sizeof(MlaFp8TokenEntry) / 4u; w += blockDim.x)
                    to[w] = from[w];
            }
            // Replica planes are densely numbered independently of owner planes.
            // Cold-to-hot moves are marked unavailable by the host.
            if (batch.replica && block + batch.owned < batch.mla_layers &&
                src - plane < batch.replica_tokens && dst - plane < batch.replica_tokens) {
                const size_t base = static_cast<size_t>(block) * batch.replica_tokens;
                const auto* from = reinterpret_cast<const uint32_t*>(batch.replica + base + (src - plane));
                auto* to = reinterpret_cast<uint32_t*>(batch.replica + base + (dst - plane));
                for (uint32_t w = threadIdx.x; w < sizeof(MlaFp8TokenEntry) / 4u; w += blockDim.x)
                    to[w] = from[w];
            }
            if (block < batch.mla_layers) {
                const auto* from = reinterpret_cast<const uint32_t*>(batch.dsa + src);
                auto* to = reinterpret_cast<uint32_t*>(batch.dsa + dst);
                for (uint32_t w = threadIdx.x; w < sizeof(DsaIndexKTokenEntry) / 4u; w += blockDim.x)
                    to[w] = from[w];
            }
        }
        ++accepted;
    }
}

__global__ void s16_kda_delta_log_commit_kernel(
    float* __restrict__ committed_ssm,
    bf16_t* __restrict__ committed_conv,
    const float* __restrict__ delta_k,
    const float* __restrict__ delta_v,
    const float* __restrict__ delta_g,
    const float* __restrict__ delta_beta,
    const bf16_t* __restrict__ raw_qkv,
    KdaCommit commit,
    uint32_t max_slots,
    uint32_t pool_rows,
    uint32_t local_heads,
    uint32_t head_dim,
    float* __restrict__ probe_state,
    TreeCommitBatch batch,
    uint32_t num_layers)
{
    const uint32_t layer = blockIdx.y;
    const uint32_t h = blockIdx.z % local_heads;
    if (batch.items) {
        const auto& item = batch.items[blockIdx.z / local_heads];
        if (layer >= num_layers) {
            commit_tree_aux(batch, item, ((layer - num_layers) * local_heads + h) * gridDim.x + blockIdx.x);
            return;
        }
        commit = item.kda;
        if (!commit.path_mask) return;
    }
    const uint32_t tid = threadIdx.x;
    const uint32_t lane = tid & 31u;
    const size_t slot = static_cast<size_t>(layer) * max_slots + commit.slot;
    const size_t src_base = (slot * local_heads + h) * head_dim * head_dim;
    const size_t dst_base = probe_state ?
        (static_cast<size_t>(layer) * local_heads + h) * head_dim * head_dim : src_base;
    float* dst = probe_state ? probe_state : committed_ssm;
    const size_t first = static_cast<size_t>(layer) * pool_rows + commit.first;
    for (uint32_t v = blockIdx.x * 4u + (tid >> 5u); v < head_dim; v += gridDim.x * 4u) {
        float state[4];
        #pragma unroll
        for (uint32_t i = 0; i < 4u; ++i) {
            const uint32_t d = lane + i * 32u;
            state[i] = d < head_dim ? committed_ssm[src_base + v * head_dim + d] : 0.0f;
        }
        for (uint32_t mask = commit.path_mask, n = 0; mask; mask >>= 1u, ++n) {
            if (!(mask & 1u)) continue;
            const size_t th = (first + n) * local_heads + h;
            const size_t off = th * head_dim;
            kda_warp_step(state, delta_k + off, delta_g + off, delta_v[off + v],
                          delta_beta[th], head_dim, lane);
        }
        #pragma unroll
        for (uint32_t i = 0; i < 4u; ++i) {
            const uint32_t d = lane + i * 32u;
            if (d < head_dim) dst[dst_base + v * head_dim + d] = state[i];
        }
    }
    if (probe_state || blockIdx.x != 0u || !committed_conv || !raw_qkv || tid >= head_dim) return;

    const uint32_t proj_dim = local_heads * head_dim;
    const uint32_t col = h * head_dim + tid;
    #pragma unroll
    for (uint32_t kind = 0u; kind < 3u; ++kind) {
        bf16_t* hist = committed_conv + (slot * 9u + kind * 3u) * proj_dim + col;
        bf16_t x0 = hist[0], x1 = hist[proj_dim], x2 = hist[2u * proj_dim];
        for (uint32_t mask = commit.path_mask, n = 0; mask; mask >>= 1u, ++n) {
            if (!(mask & 1u)) continue;
            x0 = x1;
            x1 = x2;
            x2 = raw_qkv[((first + n) * 3u + kind) * proj_dim + col];
        }
        hist[0] = x0;
        hist[proj_dim] = x1;
        hist[2u * proj_dim] = x2;
    }
}

/* ============================================================================
 * 4. Chunkwise WY Parallel Prefill Kernel (chunk_kda: B_T = 64, B_C = 16)
 *
 *   Uses non-positive base-2 log-decay differences (2^(Gamma_i - Gamma_j) in (0, 1])
 *   for 100% overflow-free numerical stability, 4x(16x16) block unit-lower-triangular
 *   WY inversion T_wy = (I + A)^(-1), and parallel inter-chunk state propagation!
 * ============================================================================ */

// Four independent 16-token WY factors per 64-token page. The prepare
// grid spans the full sequence. Only the register-resident state crossing
// each factor is recurrent. Prefix and suffix decays stay in [0,1], even
// for a long run of gates at their lower bound.
struct KdaWyFactor {
    float pk[16][128];
    float pq[16][128];
    float sk[128][16];
    float solve[16][16];
    float qk[16][16];
    float decay[128];
};

__global__ void s16_kda_wy_prepare_kernel(
    const float* __restrict__ q, const float* __restrict__ k,
    const float* __restrict__ g, const float* __restrict__ beta,
    KdaWyFactor* __restrict__ factors, uint32_t heads)
{
    __shared__ float prefix[16][128], key[16][128], query[16][128];
    __shared__ float lower[16][16], inv[16][16];
    __shared__ float b[16];
    const uint32_t tid = threadIdx.x, h = blockIdx.y;
    const uint32_t start = blockIdx.x * 16u;
    const size_t base = (static_cast<size_t>(start) * heads + h) * 128u;
    auto& dst = factors[blockIdx.x * heads + h];
    if (tid < 16u) b[tid] = beta[(start + tid) * heads + h];
    if (tid < 128u) {
        float sum = 0.0f;
        #pragma unroll
        for (uint32_t i = 0u; i < 16u; ++i) {
            sum += g[base + i * heads * 128u + tid];
            prefix[i][tid] = sum;
        }
        dst.decay[tid] = expf(sum);
    }
    __syncthreads();
    const uint32_t d = tid & 127u;
    const float scale = rsqrtf(128.f);
    #pragma unroll
    for (uint32_t i = tid / 128u; i < 16u; i += 2u) {
        const size_t off = base + i * heads * 128u + d;
        const float p = expf(prefix[i][d]);
        const float x = k[off], y = q[off] * scale;
        key[i][d] = x;
        query[i][d] = y;
        dst.pk[i][d] = x * p;
        dst.pq[i][d] = y * p;
        dst.sk[d][i] = x * expf(prefix[15u][d] - prefix[i][d]);
    }
    __syncthreads();

    const uint32_t lane = tid & 31u;
    for (uint32_t ij = tid / 32u; ij < 256u; ij += 8u) {
        const uint32_t i = ij >> 4u, j = ij & 15u;
        float kk = 0.0f, qk = 0.0f;
        if (j <= i) {
            #pragma unroll
            for (uint32_t t = lane; t < 128u; t += 32u) {
                const float dec = expf(prefix[i][t] - prefix[j][t]);
                const float y = key[j][t] * dec;
                kk += key[i][t] * y;
                qk += query[i][t] * y;
            }
            kk = sm121::warp_sum_f32(kk);
            qk = sm121::warp_sum_f32(qk);
        }
        if (!lane) {
            lower[i][j] = -b[i] * kk;
            dst.qk[i][j] = qk;
        }
    }
    __syncthreads();
    // The RHS is diag(beta). Each lane solves one column by substitution.
    if (tid < 32u) {
        const uint32_t col = tid & 15u;
        #pragma unroll
        for (uint32_t i = 0; i < 16u; ++i) {
            float x = i == col ? b[i] : 0.0f;
            #pragma unroll
            for (uint32_t j = 0; j < i; ++j) x += lower[i][j] * inv[j][col];
            if (tid < 16u) inv[i][col] = x;
            __syncwarp();
        }
    }
    __syncthreads();
    dst.solve[tid / 16u][tid % 16u] = inv[tid / 16u][tid % 16u];
}

// A TF32 high part and its rounded residual approximate an FP32 product
// with three MMA operations. State, solve and accumulators remain FP32.
__device__ __forceinline__ uint32_t kda_tf32(float x) {
#ifdef __CUDA_ARCH__
    uint32_t b;
    asm("cvt.rna.tf32.f32 %0,%1;" : "=r"(b) : "f"(x));
    return b;
#else
    return __float_as_uint(x);
#endif
}

__device__ __forceinline__ void kda_mma(float4& s, uint4 a, uint2 b) {
#ifdef __CUDA_ARCH__
    asm volatile(
        "mma.sync.aligned.m16n8k8.row.col.f32.tf32.tf32.f32 "
        "{%0,%1,%2,%3}, {%4,%5,%6,%7}, {%8,%9}, {%0,%1,%2,%3};"
        : "+f"(s.x), "+f"(s.y), "+f"(s.z), "+f"(s.w)
        : "r"(a.x), "r"(a.y), "r"(a.z), "r"(a.w), "r"(b.x), "r"(b.y));
#else
    (void)s; (void)a; (void)b;
#endif
}

__device__ __forceinline__ void kda_mma_f32(float4& s, float4 a, float2 b) {
    const uint4 ah = make_uint4(kda_tf32(a.x), kda_tf32(a.y), kda_tf32(a.z), kda_tf32(a.w));
    const uint2 bh = make_uint2(kda_tf32(b.x), kda_tf32(b.y));
    const uint4 al = make_uint4(kda_tf32(a.x - __uint_as_float(ah.x)), kda_tf32(a.y - __uint_as_float(ah.y)),
                                kda_tf32(a.z - __uint_as_float(ah.z)), kda_tf32(a.w - __uint_as_float(ah.w)));
    const uint2 bl = make_uint2(kda_tf32(b.x - __uint_as_float(bh.x)), kda_tf32(b.y - __uint_as_float(bh.y)));
    kda_mma(s, al, bh);
    kda_mma(s, ah, bl);
    kda_mma(s, ah, bh);
}

// A lane owns adjacent C columns (2t,2t+1), but A columns (t,t+4).
__device__ __forceinline__ float4 kda_as_a(float4 c, uint32_t lane) {
    const uint32_t l = (lane & ~3u) | ((lane >> 1u) & 1u);
    const auto pick = [&](float x, float y, uint32_t src) {
        const float even = __shfl_sync(0xffffffffu, x, src);
        const float odd = __shfl_sync(0xffffffffu, y, src);
        return lane & 1u ? odd : even;
    };
    return make_float4(pick(c.x, c.y, l), pick(c.z, c.w, l),
                       pick(c.x, c.y, l + 2u), pick(c.z, c.w, l + 2u));
}

__global__ void s16_kda_wy_scan_kernel(
    const KdaWyFactor* __restrict__ factors, const float* __restrict__ v,
    float* __restrict__ ssm, float* __restrict__ out, uint32_t rows, uint32_t heads,
    const PrefillSpan* __restrict__ span, float* __restrict__ snaps, uint32_t layers)
{
    __shared__ float4 partial[2][2][8][32];
    __shared__ float4 delta[2][32];
    const uint32_t warp = threadIdx.x >> 5u, lane = threadIdx.x & 31u;
    const uint32_t h = blockIdx.y, g = lane / 4u, t = lane & 3u;
    const uint32_t value = 16u * blockIdx.x + g;
    const uint32_t col = 16u * warp + 2u * t;
    const size_t stride = static_cast<size_t>(heads) * 128u * 128u;
    const size_t slot = span ? span->slot : 0u;
    const size_t row = (h * 128u + value) * 128u + col;
    float* const state = ssm + slot * stride + row;
    float4 s[2];
    #pragma unroll
    for (uint32_t j = 0; j < 2u; ++j) {
        const uint32_t c = j * 8u;
        s[j] = make_float4(state[c], state[c + 1u], state[c + 1024u], state[c + 1025u]);
    }
    const auto store_state = [&](float* p) {
        #pragma unroll
        for (uint32_t j = 0; j < 2u; ++j) {
            const uint32_t c = j * 8u;
            p[c] = s[j].x;
            p[c + 1u] = s[j].y;
            p[c + 1024u] = s[j].z;
            p[c + 1025u] = s[j].w;
        }
    };
    uint32_t next = 0u;
    for (uint32_t first = 0; first < rows; first += 16u) {
        const auto& f = factors[(first / 16u) * heads + h];
        const size_t off = (static_cast<size_t>(first) * heads + h) * 128u + value;
        const uint32_t pitch = heads * 128u;
        float4 pred[2]{}, hist[2]{};
        #pragma unroll
        for (uint32_t j = 0; j < 2u; ++j) {
            const uint32_t d = 16u * warp + j * 8u + t;
            const float4 a = kda_as_a(s[j], lane);
            #pragma unroll
            for (uint32_t i = 0; i < 2u; ++i) {
                const uint32_t u = i * 8u + g;
                kda_mma_f32(pred[i], a, make_float2(f.pk[u][d], f.pk[u][d + 4u]));
                kda_mma_f32(hist[i], a, make_float2(f.pq[u][d], f.pq[u][d + 4u]));
            }
        }
        #pragma unroll
        for (uint32_t i = 0; i < 2u; ++i) {
            partial[0][i][warp][lane] = pred[i];
            partial[1][i][warp][lane] = hist[i];
        }
        __syncthreads();
        if (warp < 2u) {
            float4 sum[2]{};
            #pragma unroll
            for (uint32_t i = 0; i < 2u; ++i) {
                #pragma unroll
                for (uint32_t j = 0; j < 8u; ++j) {
                    const auto x = partial[i][warp][j][lane];
                    sum[i].x += x.x; sum[i].y += x.y; sum[i].z += x.z; sum[i].w += x.w;
                }
            }
            const size_t pos = off + (8u * warp + 2u * t) * pitch;
            partial[0][warp][0][lane] = kda_as_a(make_float4(v[pos] - sum[0].x,
                v[pos + pitch] - sum[0].y, v[pos + 8u] - sum[0].z, v[pos + pitch + 8u] - sum[0].w), lane);
            hist[0] = sum[1];
        }
        __syncthreads();
        if (warp < 2u) {
            const uint32_t i = 8u * warp + g;
            float4 d{};
            #pragma unroll
            for (uint32_t j = 0; j < 2u; ++j) {
                const uint32_t x = 8u * j + t;
                kda_mma_f32(d, partial[0][j][0][lane], make_float2(f.solve[i][x], f.solve[i][x + 4u]));
            }
            delta[warp][lane] = kda_as_a(d, lane);
        }
        __syncthreads();
        #pragma unroll
        for (uint32_t i = 0; i < 2u; ++i) {
            const uint32_t d = col + 8u * i;
            const float e = f.decay[d], e1 = f.decay[d + 1u];
            const uint32_t r = 16u * warp + 8u * i + g;
            s[i].x *= e; s[i].y *= e1; s[i].z *= e; s[i].w *= e1;
            #pragma unroll
            for (uint32_t j = 0; j < 2u; ++j) {
                const uint32_t x = 8u * j + t;
                kda_mma_f32(s[i], delta[j][lane], make_float2(f.sk[r][x], f.sk[r][x + 4u]));
            }
        }
        if (warp < 2u) {
            const uint32_t i = 8u * warp + g;
            #pragma unroll
            for (uint32_t j = 0; j < 2u; ++j) {
                const uint32_t x = 8u * j + t;
                kda_mma_f32(hist[0], delta[j][lane], make_float2(f.qk[i][x], f.qk[i][x + 4u]));
            }
            const size_t pos = off + (8u * warp + 2u * t) * pitch;
            out[pos] = hist[0].x;
            out[pos + pitch] = hist[0].y;
            out[pos + 8u] = hist[0].z;
            out[pos + pitch + 8u] = hist[0].w;
        }
        if (span && snaps && next < 3u && first + 16u == span->snap_rows[next]) {
            store_state(snaps + span->snap_ids[next++] * stride * layers + row);
        }
    }
    store_state(state);
}

__global__ void s16_kda_chunk_wy_prefill_kernel(
    const float* __restrict__ q_hat,
    const float* __restrict__ k_hat,
    const float* __restrict__ v_conv,
    const float* __restrict__ g_log,
    const float* __restrict__ beta,
    float* __restrict__ inout_ssm_state,
    float* __restrict__ out_attn_f32,
    uint32_t num_tokens,
    uint32_t local_heads,
    uint32_t head_dim)
{
    S16_EXTERN_SHARED_BYTES(raw_wy_smem);
    static_assert(sizeof(KdaChunkWySmem) <= 101376, "GB10 sm_121a 99 KiB SMEM limit");
    KdaChunkWySmem& smem = *reinterpret_cast<KdaChunkWySmem*>(raw_wy_smem);

    const uint32_t h = blockIdx.x;
    if (h >= local_heads) return;

    const uint32_t tid   = threadIdx.x; /* 128 threads (4 warps) */
    const float inv_ln2  = 1.4426950408889634f;
    const float s_kda    = rsqrtf(static_cast<float>(head_dim));
    float* s_state       = inout_ssm_state + static_cast<size_t>(h) * head_dim * head_dim;

    for (uint32_t c_start = 0u; c_start < num_tokens; c_start += S16_K31_KDA_CHUNK_BT) {
        const uint32_t chunk_len = min(S16_K31_KDA_CHUNK_BT, num_tokens - c_start);

        /* Step 1: Prefix sum Gamma[i, d] = (1 / ln 2) * sum_{tau=0..i} g[tau, d] <= 0 */
        if (tid < head_dim) {
            float running = 0.0f;
            for (uint32_t i = 0u; i < chunk_len; ++i) {
                const size_t off = (static_cast<size_t>(c_start + i) * local_heads + h) * head_dim;
                running += g_log[off + tid] * inv_ln2;
                smem.sm_gamma[i][tid] = running;
            }
            for (uint32_t i = chunk_len; i < S16_K31_KDA_CHUNK_BT; ++i) {
                smem.sm_gamma[i][tid] = running;
            }
        }
        __syncthreads();

        /* Step 2: Construct strictly lower-triangular A [64, 64] and causal A_qk [64, 64] */
        for (uint32_t idx = tid; idx < S16_K31_KDA_CHUNK_BT * S16_K31_KDA_CHUNK_BT; idx += blockDim.x) {
            const uint32_t i = idx / S16_K31_KDA_CHUNK_BT;
            const uint32_t j = idx % S16_K31_KDA_CHUNK_BT;
            float a_ij  = 0.0f;
            float qk_ij = 0.0f;
            if (i < chunk_len && j < chunk_len && i >= j) {
                const size_t off_i = (static_cast<size_t>(c_start + i) * local_heads + h) * head_dim;
                const size_t off_j = (static_cast<size_t>(c_start + j) * local_heads + h) * head_dim;
                float sum_kk = 0.0f;
                float sum_qk = 0.0f;
                for (uint32_t d = 0u; d < head_dim; ++d) {
                    const float decay = exp2f(smem.sm_gamma[i][d] - smem.sm_gamma[j][d]);
                    const float kj_dec = k_hat[off_j + d] * decay;
                    if (i > j) {
                        sum_kk += k_hat[off_i + d] * kj_dec;
                    }
                    sum_qk += q_hat[off_i + d] * kj_dec;
                }
                if (i > j) {
                    const float beta_i = beta[static_cast<size_t>(c_start + i) * local_heads + h];
                    a_ij = beta_i * sum_kk;
                }
                qk_ij = s_kda * sum_qk;
            }
            smem.sm_A[i][j]   = a_ij;
            smem.sm_Aqk[i][j] = qk_ij;
            smem.sm_Twy[i][j] = (i == j) ? 1.0f : 0.0f;
        }
        __syncthreads();

        /* Step 3: Solve 4 x (B_C=16 x 16) unit-lower-triangular WY system T_wy = (I + A)^(-1) */
        /* 3a: Parallel diagonal 16x16 sub-block inversion across 4 sub-chunks b = 0..3 */
        const uint32_t sub_b = tid >> 5u; /* warp 0..3 owns diagonal block b = 0..3 */
        const uint32_t lane  = tid & 31u;
        if (sub_b < 4u) {
            const uint32_t base = sub_b * S16_K31_KDA_SUBCHUNK_BC;
            const uint32_t col  = base + lane;
            for (uint32_t r = 1u; r < S16_K31_KDA_SUBCHUNK_BC; ++r) {
                if (lane < r) {
                    const uint32_t row = base + r;
                    float acc = 0.0f;
                    for (uint32_t m = col; m < row; ++m) {
                        acc += smem.sm_A[row][m] * smem.sm_Twy[m][col];
                    }
                    smem.sm_Twy[row][col] = -acc;
                }
                __syncwarp();
            }
        }
        __syncthreads();

        /* 3b: Off-diagonal 16x16 block propagation: T_{b, c} = -T_{b, b} * sum_{m=c..b-1} A_{b, m} T_{m, c} */
        for (uint32_t b = 1u; b < 4u; ++b) {
            const uint32_t r_base = b * S16_K31_KDA_SUBCHUNK_BC;
            for (uint32_t c = 0u; c < b; ++c) {
                const uint32_t c_base = c * S16_K31_KDA_SUBCHUNK_BC;
                for (uint32_t el = tid; el < 256u; el += blockDim.x) {
                    const uint32_t lr = el >> 4u;
                    const uint32_t lc = el & 15u;
                    float prod = 0.0f;
                    for (uint32_t m = c; m < b; ++m) {
                        const uint32_t m_base = m * S16_K31_KDA_SUBCHUNK_BC;
                        for (uint32_t k = 0u; k < S16_K31_KDA_SUBCHUNK_BC; ++k) {
                            prod += smem.sm_A[r_base + lr][m_base + k] *
                                    smem.sm_Twy[m_base + k][c_base + lc];
                        }
                    }
                    smem.sm_tile[lr][lc] = prod;
                }
                __syncthreads();
                for (uint32_t el = tid; el < 256u; el += blockDim.x) {
                    const uint32_t lr = el >> 4u;
                    const uint32_t lc = el & 15u;
                    float val = 0.0f;
                    for (uint32_t k = 0u; k <= lr; ++k) {
                        val += smem.sm_Twy[r_base + lr][r_base + k] * smem.sm_tile[k][lc];
                    }
                    smem.sm_Twy[r_base + lr][c_base + lc] = -val;
                }
                __syncthreads();
            }
        }

        /* Step 4: Compute exact per-row-v V_new, O^(c), and S^(c+1) for all v in 0..head_dim-1.
         * Reuses smem.sm_A[64][64] across 64-channel sub-passes so 0 bytes of local stack are used! */
        for (uint32_t v_base = 0u; v_base < head_dim; v_base += S16_K31_KDA_CHUNK_BT) {
            const uint32_t v_col = v_base + tid;
            if (tid < S16_K31_KDA_CHUNK_BT && v_col < head_dim) {
                float* s_row = s_state + static_cast<size_t>(v_col) * head_dim;

                for (uint32_t i = 0u; i < chunk_len; ++i) {
                    /* u_iv = sum_{j<=i} T_wy[i, j] * beta[j] * V[j, v] */
                    float u_iv  = 0.0f;
                    float ws_iv = 0.0f;
                    for (uint32_t j = 0u; j <= i; ++j) {
                        const float tw = smem.sm_Twy[i][j];
                        const float bj = beta[static_cast<size_t>(c_start + j) * local_heads + h];
                        const size_t off_j = (static_cast<size_t>(c_start + j) * local_heads + h) * head_dim;
                        u_iv += tw * bj * v_conv[off_j + v_col];

                        float kj_s = 0.0f;
                        for (uint32_t d = 0u; d < head_dim; ++d) {
                            kj_s += (k_hat[off_j + d] * exp2f(smem.sm_gamma[j][d])) * s_row[d];
                        }
                        ws_iv += tw * bj * kj_s;
                    }
                    smem.sm_A[i][tid] = u_iv - ws_iv;
                }

                /* Emit O^(c)[i, v] = s_kda * ((Q[i] * 2^Gamma[i]) . S[v, :]) + sum_{j<=i} A_qk[i, j] * v_new[j] */
                for (uint32_t i = 0u; i < chunk_len; ++i) {
                    const size_t off_i = (static_cast<size_t>(c_start + i) * local_heads + h) * head_dim;
                    float inter_o = 0.0f;
                    for (uint32_t d = 0u; d < head_dim; ++d) {
                        inter_o += (q_hat[off_i + d] * exp2f(smem.sm_gamma[i][d])) * s_row[d];
                    }
                    float intra_o = 0.0f;
                    for (uint32_t j = 0u; j <= i; ++j) {
                        intra_o += smem.sm_Aqk[i][j] * smem.sm_A[j][tid];
                    }
                    out_attn_f32[off_i + v_col] = s_kda * inter_o + intra_o;
                }

                /* Propagate S^(c+1)[v, d] = S^(c)[v, d] * 2^(Gamma[L-1, d]) + sum_i v_new[i] * K[i, d] * 2^(Gamma[L-1, d] - Gamma[i, d]) */
                const uint32_t last_i = chunk_len - 1u;
                for (uint32_t d = 0u; d < head_dim; ++d) {
                    const float g_end = smem.sm_gamma[last_i][d];
                    float s_next = s_row[d] * exp2f(g_end);
                    for (uint32_t i = 0u; i < chunk_len; ++i) {
                        const size_t off_i = (static_cast<size_t>(c_start + i) * local_heads + h) * head_dim;
                        s_next += smem.sm_A[i][tid] * (k_hat[off_i + d] * exp2f(g_end - smem.sm_gamma[i][d]));
                    }
                    s_row[d] = s_next;
                }
            }
            __syncthreads();
        }
    }
}

/* ============================================================================
 * 5. Fused Per-Head Gated RMSNorm (o_norm * sigmoid(g_proj))
 * ============================================================================ */

__global__ void s16_kda_fused_rmsnorm_gated_kernel(
    const float* __restrict__ attn_f32,
    const bf16_t* __restrict__ g_out_bf16,
    const float* __restrict__ o_norm_weight_f32,
    bf16_t* __restrict__ out_bf16,
    uint32_t num_tokens,
    uint32_t local_heads,
    uint32_t head_dim,
    float eps,
    fp8_e4m3_t* __restrict__ out_fp8,
    ue8m0_t* __restrict__ out_sc)
{
    __shared__ float sm_warp_sq[4];
    __shared__ float sm_inv_rms;

    const uint32_t h   = blockIdx.x;
    const uint32_t row = blockIdx.y;
    if (h >= local_heads || row >= num_tokens) return;

    const uint32_t tid     = threadIdx.x; /* 128 threads = 4 warps */
    const uint32_t warp_id = tid >> 5u;
    const uint32_t lane    = tid & 31u;
    const uint32_t num_warps = blockDim.x >> 5u;

    const size_t off = (static_cast<size_t>(row) * local_heads + h) * head_dim;
    const float o_val = (tid < head_dim) ? attn_f32[off + tid] : 0.0f;

    const float wsq = sm121::warp_sum_f32(o_val * o_val);
    if (lane == 0u) {
        sm_warp_sq[warp_id] = wsq;
    }
    __syncthreads();

    if (warp_id == 0u) {
        float sq = (lane < num_warps) ? sm_warp_sq[lane] : 0.0f;
        sq = sm121::warp_sum_f32(sq);
        if (lane == 0u) {
            sm_inv_rms = rsqrtf((sq / static_cast<float>(head_dim)) + eps);
        }
    }
    __syncthreads();

    if (tid < head_dim) {
        const float g = g_out_bf16[off + tid].to_float();
        const float sig_g = 1.0f / (1.0f + expf(-g));
        const float normed = o_val * sm_inv_rms * o_norm_weight_f32[tid] * sig_g;
        const auto value = bf16_t::from_float(normed);
        if (out_bf16) out_bf16[off + tid] = value;
        if (out_fp8) sm121::warp_store_bf16_mxfp8_rm(
            value, out_fp8, out_sc, row, h * head_dim + tid, local_heads * head_dim);
    }
}

/* ============================================================================
 * 6. Host-Callable CUDA Launch Wrappers
 * ============================================================================ */

cudaError_t launch_kda_fused_conv_silu_l2_gate(
    const bf16_t* d_q_raw,
    const bf16_t* d_k_raw,
    const bf16_t* d_v_raw,
    const int16_t* d_parent_idx,
    const float* d_q_conv_w,
    const float* d_k_conv_w,
    const float* d_v_conv_w,
    const bf16_t* d_base_conv_hist,
    const bf16_t* d_a_raw_bf16,
    const float* d_a_log_f32,
    const float* d_dt_bias_f32,
    const bf16_t* d_b_raw_bf16,
    float* d_out_q_hat,
    float* d_out_k_hat,
    float* d_out_v_conv,
    float* d_out_g_log,
    float* d_out_beta,
    uint32_t num_nodes,
    uint32_t local_heads,
    uint32_t head_dim,
    float l2_eps,
    float gate_lower_bound,
    cudaStream_t stream,
    const WireRowMeta* d_rows,
    bf16_t* d_out_raw_qkv,
    const bf16_t* d_fa,
    const fp8_e4m3_t* d_fb,
    const ue8m0_t* d_fb_sc, bool fb_prepacked)
{
    if (num_nodes == 0u || local_heads == 0u || head_dim == 0u) return cudaSuccess;
    if (d_fa || d_fb || d_fb_sc) {
        if (!d_fa || !d_fb || !d_fb_sc || head_dim != 128u ||
            ((reinterpret_cast<uintptr_t>(d_fb) | reinterpret_cast<uintptr_t>(d_fb_sc)) & 3u))
            return cudaErrorInvalidValue;
    } else if (!d_a_raw_bf16) return cudaErrorInvalidValue;
    const dim3 grid(local_heads, num_nodes, 1u);
    const dim3 block(128u, 1u, 1u);
    S16_LAUNCH_KERNEL(
        s16_kda_fused_conv_silu_l2_gate_kernel, grid, block, 0u, stream,
        d_q_raw, d_k_raw, d_v_raw, d_parent_idx,
        d_q_conv_w, d_k_conv_w, d_v_conv_w, d_base_conv_hist,
        d_a_raw_bf16, d_a_log_f32, d_dt_bias_f32, d_b_raw_bf16,
        d_out_q_hat, d_out_k_hat, d_out_v_conv, d_out_g_log, d_out_beta,
        num_nodes, local_heads, head_dim, l2_eps, gate_lower_bound, d_rows, d_out_raw_qkv,
        d_fa, d_fb, d_fb_sc, fb_prepacked);
    return cudaGetLastError();
}

cudaError_t launch_kda_delta_log_tree_verify(
    const float* d_q_hat,
    const float* d_k_hat,
    const float* d_v_conv,
    const float* d_g_log,
    const float* d_beta,
    const int16_t* d_parent_idx,
    const float* d_committed_ssm,
    float* d_out_attn_f32,
    float*  d_out_delta_k_f32,
    float*  d_out_delta_v_f32,
    float*  d_out_delta_g_f32,
    float* d_out_delta_beta_f32,
    uint32_t num_active_slots,
    uint32_t num_tree_nodes,
    uint32_t local_heads,
    uint32_t head_dim,
    cudaStream_t stream,
    const KdaVerifySpan* d_spans,
    const WireRowMeta* d_rows,
    uint32_t max_slot_span,
    bool ancestor_masks)
{
#ifdef __CUDACC__
    {
        const size_t max_bytes = sizeof(KdaStep) * S16_DSPARK_MAX_TREE_NODES;
        static thread_local int s_smem_dev = -1;
        cudaStreamCaptureStatus cap = cudaStreamCaptureStatusNone;
        if (cudaStreamIsCapturing(stream, &cap) == cudaSuccess && cap == cudaStreamCaptureStatusNone) {
            int dev = 0;
            if (cudaGetDevice(&dev) == cudaSuccess && dev != s_smem_dev) {
                const cudaError_t st = cudaFuncSetAttribute(
                    s16_kda_delta_log_tree_verify_kernel,
                    cudaFuncAttributeMaxDynamicSharedMemorySize,
                    static_cast<int>(max_bytes));
                if (st != cudaSuccess) return st;
                s_smem_dev = dev;
            }
        }
    }
#endif
    if (num_active_slots == 0u || num_tree_nodes == 0u || local_heads == 0u) return cudaSuccess;
    if (head_dim == 0u || head_dim > S16_K31_KDA_HEAD_DIM ||
        (!d_spans && num_tree_nodes > S16_DSPARK_MAX_TREE_NODES) ||
        (!d_rows && !d_parent_idx)) return cudaErrorInvalidValue;
    // A packed CTA stages just one slot. Pass the same upper bound to its
    // span guard so malformed metadata can never overrun the dynamic tile.
    const uint32_t steps = d_spans ? kda_verify_steps(std::min(num_tree_nodes, max_slot_span))
                                   : num_tree_nodes;
    const size_t bytes = sizeof(KdaStep) * steps;
#ifndef __CUDACC__
    if (bytes > 48u * 1024u) {
        const cudaError_t status = cudaFuncSetAttribute(s16_kda_delta_log_tree_verify_kernel,
            cudaFuncAttributeMaxDynamicSharedMemorySize, static_cast<int>(bytes));
        if (status != cudaSuccess) return status;
    }
#endif
    const dim3 grid((head_dim + kKdaValueRows - 1u) / kKdaValueRows, local_heads, num_active_slots);
    S16_LAUNCH_KERNEL(
        s16_kda_delta_log_tree_verify_kernel, grid, kKdaValueRows * 32u, bytes, stream,
        d_q_hat, d_k_hat, d_v_conv, d_g_log, d_beta, d_parent_idx,
        d_committed_ssm, d_out_attn_f32,
        d_out_delta_k_f32, d_out_delta_v_f32, d_out_delta_g_f32, d_out_delta_beta_f32,
        num_active_slots, steps, local_heads, head_dim, d_spans, d_rows, ancestor_masks);
    return cudaGetLastError();
}

cudaError_t launch_kda_delta_log_commit(
    float* d_inout_committed_ssm,
    bf16_t* d_inout_committed_conv,
    const float* d_delta_k_f32,
    const float* d_delta_v_f32,
    const float* d_delta_g_f32,
    const float* d_delta_beta_f32,
    const bf16_t* d_raw_qkv_bf16,
    KdaCommit commit,
    uint32_t num_kda_layers,
    uint32_t max_slots,
    uint32_t pool_rows,
    uint32_t local_heads,
    uint32_t head_dim,
    cudaStream_t stream,
    float* d_probe_state,
    TreeCommitBatch batch)
{
    if (!batch.items && (!num_kda_layers || !commit.path_mask)) return cudaSuccess;
    if (!local_heads || !head_dim || head_dim > S16_K31_KDA_HEAD_DIM) return cudaErrorInvalidValue;
    const uint32_t blocks = (head_dim + 15u) / 16u;
    uint32_t planes = num_kda_layers, slots = 1u;
    if (batch.items) {
        if (d_probe_state || !batch.count || batch.count > max_slots ||
            !batch.pages || !batch.seq_lens) return cudaErrorInvalidValue;
        const uint32_t aux = std::max(batch.owned, batch.mla_layers) + kMaxWireTreeNodes;
        planes += (aux + blocks * local_heads - 1u) / (blocks * local_heads);
        slots = batch.count;
    } else {
        if (commit.slot >= max_slots || commit.first >= pool_rows) return cudaErrorInvalidValue;
        const uint32_t remaining = pool_rows - commit.first;
        if (remaining < 32u && (commit.path_mask >> remaining)) return cudaErrorInvalidValue;
    }
    const dim3 grid(blocks, planes, local_heads * slots);
    S16_LAUNCH_KERNEL(
        s16_kda_delta_log_commit_kernel, grid, 128u, 0u, stream,
        d_inout_committed_ssm, d_inout_committed_conv,
        d_delta_k_f32, d_delta_v_f32, d_delta_g_f32, d_delta_beta_f32, d_raw_qkv_bf16,
        commit, max_slots, pool_rows, local_heads, head_dim, d_probe_state, batch, num_kda_layers);
    return cudaGetLastError();
}

cudaError_t launch_kda_linear_prefill(
    const float* d_q_hat,
    const float* d_k_hat,
    const float* d_v_conv,
    const float* d_g_log,
    const float* d_beta,
    float* d_inout_ssm_state,
    float* d_out_attn_f32,
    uint32_t num_tokens,
    uint32_t local_heads,
    uint32_t head_dim,
    cudaStream_t stream,
    const PrefillSpan* d_spans,
    uint32_t num_spans,
    float* d_snap_ssm,
    uint32_t layers, uint32_t first_step)
{
    if (first_step && (first_step > num_tokens || num_spans != 1u)) return cudaErrorInvalidValue;
    if (!num_tokens || !local_heads || !num_spans) return cudaSuccess;
    if (!head_dim || head_dim > S16_K31_KDA_HEAD_DIM || (!d_spans && num_spans > 1u) ||
        (d_snap_ssm && (!d_spans || !layers))) return cudaErrorInvalidValue;
    const dim3 grid((head_dim + kKdaValueRows - 1u) / kKdaValueRows, local_heads, num_spans);
    S16_LAUNCH_KERNEL(
        s16_kda_linear_prefill_kernel, grid, kKdaValueRows * 32u, 0u, stream,
        d_q_hat, d_k_hat, d_v_conv, d_g_log, d_beta, d_inout_ssm_state,
        d_out_attn_f32, num_tokens, local_heads, head_dim, d_spans, d_snap_ssm, layers, first_step);
    return cudaGetLastError();
}

cudaError_t launch_kda_chunk64_sm121(
    const float* q, const float* k, const float* v, const float* g, const float* beta,
    float* ssm, float* output, uint32_t rows, uint32_t heads, cudaStream_t stream,
    float* scratch, size_t scratch_bytes, const PrefillSpan* span, float* snaps, uint32_t layers)
{
    const size_t bytes = static_cast<size_t>(rows / 16u) * heads * sizeof(KdaWyFactor);
    if (!rows || !heads || (rows & 63u) || !scratch || scratch_bytes < bytes ||
        (snaps && (!layers || !span))) return cudaErrorInvalidValue;
    auto* factors = reinterpret_cast<KdaWyFactor*>(scratch);
    const dim3 prep_grid(rows / 16u, heads), scan_grid(8u, heads);
    S16_LAUNCH_KERNEL(s16_kda_wy_prepare_kernel, prep_grid, 256u, 0u, stream,
                      q, k, g, beta, factors, heads);
    const auto status = cudaGetLastError();
    if (status != cudaSuccess) return status;
    S16_LAUNCH_KERNEL(s16_kda_wy_scan_kernel, scan_grid, 256u, 0u, stream,
                      factors, v, ssm, output, rows, heads, span, snaps, layers);
    return cudaGetLastError();
}

cudaError_t launch_kda_chunk_wy_prefill(
    const float* d_q_hat,
    const float* d_k_hat,
    const float* d_v_conv,
    const float* d_g_log,
    const float* d_beta,
    float* d_inout_ssm_state,
    float* d_out_attn_f32,
    uint32_t num_tokens,
    uint32_t local_heads,
    uint32_t head_dim,
    cudaStream_t stream)
{
    if (num_tokens == 0u || local_heads == 0u) return cudaSuccess;
    (void)cudaFuncSetAttribute(
        s16_kda_chunk_wy_prefill_kernel,
        cudaFuncAttributeMaxDynamicSharedMemorySize,
        static_cast<int>(sizeof(KdaChunkWySmem)));
    S16_LAUNCH_KERNEL(
        s16_kda_chunk_wy_prefill_kernel, local_heads, 128u, sizeof(KdaChunkWySmem), stream,
        d_q_hat, d_k_hat, d_v_conv, d_g_log, d_beta,
        d_inout_ssm_state, d_out_attn_f32,
        num_tokens, local_heads, head_dim);
    return cudaGetLastError();
}

cudaError_t launch_kda_fused_rmsnorm_gated(
    const float* d_attn_f32,
    const bf16_t* d_g_out_bf16,
    const float* d_o_norm_weight_f32,
    bf16_t* d_out_bf16,
    uint32_t num_tokens,
    uint32_t local_heads,
    uint32_t head_dim,
    float eps,
    cudaStream_t stream,
    fp8_e4m3_t* d_out_fp8,
    ue8m0_t* d_out_sc)
{
    if (num_tokens == 0u || local_heads == 0u) return cudaSuccess;
    if ((!d_out_bf16 && !d_out_fp8) || (d_out_fp8 == nullptr) != (d_out_sc == nullptr) ||
        (d_out_fp8 && (head_dim & 31u)) || !head_dim || head_dim > 128u) return cudaErrorInvalidValue;
    const dim3 grid(local_heads, num_tokens, 1u);
    S16_LAUNCH_KERNEL(
        s16_kda_fused_rmsnorm_gated_kernel, grid, 128u, 0u, stream,
        d_attn_f32, d_g_out_bf16, d_o_norm_weight_f32, d_out_bf16,
        num_tokens, local_heads, head_dim, eps, d_out_fp8, d_out_sc);
    return cudaGetLastError();
}

} // namespace s16::kernels

#endif /* S16_CUDA_DEVICE_COMPILATION */
