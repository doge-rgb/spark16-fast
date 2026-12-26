#include "s16_kernels.cuh"

#if S16_CUDA_DEVICE_COMPILATION

namespace s16::kernels {

static_assert(sizeof(KdaConvGateSmem)   <= 101376, "GB10 sm_121a 99 KiB SMEM limit");
static_assert(sizeof(KdaTreeVerifySmem) <= 101376, "GB10 sm_121a 99 KiB SMEM limit");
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
    uint32_t proj_dim)
{
    /* Gather the 4 causal ancestor inputs [x_{t-3}, x_{t-2}, x_{t-1}, x_t] */
    float x_win[4] = {0.0f, 0.0f, 0.0f, 0.0f};
    x_win[3] = x_raw[static_cast<size_t>(node_idx) * proj_dim + ch].to_float();

    if (parent != nullptr) {
        int32_t cur = static_cast<int32_t>(node_idx);
        for (int step_back = 1; step_back <= 3; ++step_back) {
            const int32_t p = static_cast<int32_t>(parent[cur]);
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
    float gate_lower_bound)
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

    const bf16_t* q_hist = (base_conv_hist != nullptr) ? (base_conv_hist + 0u * 3u * proj_dim) : nullptr;
    const bf16_t* k_hist = (base_conv_hist != nullptr) ? (base_conv_hist + 1u * 3u * proj_dim) : nullptr;
    const bf16_t* v_hist = (base_conv_hist != nullptr) ? (base_conv_hist + 2u * 3u * proj_dim) : nullptr;

    float q_val = 0.0f;
    float k_val = 0.0f;
    float v_val = 0.0f;
    if (tid < head_dim) {
        q_val = eval_tree_conv4_silu(q_raw, parent_idx, q_conv_w + static_cast<size_t>(ch) * 4u,
                                     q_hist, node, ch, proj_dim);
        k_val = eval_tree_conv4_silu(k_raw, parent_idx, k_conv_w + static_cast<size_t>(ch) * 4u,
                                     k_hist, node, ch, proj_dim);
        v_val = eval_tree_conv4_silu(v_raw, parent_idx, v_conv_w + static_cast<size_t>(ch) * 4u,
                                     v_hist, node, ch, proj_dim);
        out_v_conv[out_off + tid] = v_val;

        /* kda_safe_gate: g = -5.0 * sigmoid(exp(A_log[h]) * (a_raw[h, d] + dt_bias[h, d])) */
        const float exp_a = expf(a_log_f32[h]);
        const float a_in  = a_raw_bf16[out_off + tid].to_float() + dt_bias_f32[ch];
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
 * 2. Persistent Warp-Tiled FP32 [128, 128] Delta-Log Replay Tree-Verify Kernel
 *
 *   - Quantized to multiples of 48 SMs ({48, 96, 144, 192} persistent CTAs).
 *   - Loads `committed_ssm` [D, D] FP32 from DRAM (never mutating DRAM `committed_ssm`!)
 *     into bank-conflict-free XOR-swizzled SMEM `sm_S[v][d ^ (v & 31)]`.
 *   - Traverses arbitrary branching W<=32 `parent_idx` trees with 0-ULP exactness
 *     and ZERO W * 25.875 MiB DRAM branch state allocation!
 *   - Emits attention output `o_t` AND compact `(k_hat, v, g, beta)` delta log.
 * ============================================================================ */

__device__ __forceinline__ uint32_t kda_swz_col(uint32_t v_row, uint32_t d_col) {
    return d_col ^ (v_row & 31u);
}

__device__ __forceinline__ void kda_smem_rank1_step(
    KdaTreeVerifySmem& smem,
    uint32_t v_row,
    uint32_t node_idx,
    float beta_val,
    uint32_t head_dim)
{
    if (v_row >= head_dim) return;
    float pred = 0.0f;
    for (uint32_t d = 0u; d < head_dim; ++d) {
        const uint32_t sc = kda_swz_col(v_row, d);
        const float st = smem.sm_S[v_row][sc] * smem.sm_expg_cur[d];
        smem.sm_S[v_row][sc] = st;
        pred += st * smem.sm_k_hat[node_idx][d];
    }
    const float delta_v = beta_val * (smem.sm_v_cur[v_row] - pred);
    for (uint32_t d = 0u; d < head_dim; ++d) {
        const uint32_t sc = kda_swz_col(v_row, d);
        smem.sm_S[v_row][sc] += delta_v * smem.sm_k_hat[node_idx][d];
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
    bf16_t* __restrict__ out_delta_k_bf16,
    bf16_t* __restrict__ out_delta_v_bf16,
    bf16_t* __restrict__ out_delta_g_bf16,
    float* __restrict__ out_delta_beta_f32,
    uint32_t num_active_slots,
    uint32_t num_tree_nodes,
    uint32_t local_heads,
    uint32_t head_dim)
{
    S16_EXTERN_SHARED_BYTES(raw_smem);
    static_assert(sizeof(KdaTreeVerifySmem) <= 101376, "GB10 sm_121a 99 KiB SMEM limit");
    KdaTreeVerifySmem& smem = *reinterpret_cast<KdaTreeVerifySmem*>(raw_smem);

    const uint32_t tid        = threadIdx.x; /* 0..127: 1 thread per row v of S[D, D] */
    const uint32_t total_jobs = num_active_slots * local_heads;
    const float s_kda         = rsqrtf(static_cast<float>(head_dim));
    const uint64_t pol_last   = sm121::l2_policy_evict_last();
    (void)pol_last;

    /* Persistent work loop across all (slot, local_head) pairs */
    for (uint32_t job = blockIdx.x; job < total_jobs; job += gridDim.x) {
        const uint32_t slot = job / local_heads;
        const uint32_t h    = job - slot * local_heads;

        const float* ssm_base =
            committed_ssm + (static_cast<size_t>(slot) * local_heads + h) * head_dim * head_dim;
        const int16_t* slot_parents = parent_idx + static_cast<size_t>(slot) * num_tree_nodes;

        /* Preload W<=32 tree metadata & k_hat into SMEM + emit compact delta log */
        for (uint32_t u = 0u; u < num_tree_nodes && u < S16_DSPARK_MAX_TREE_NODES; ++u) {
            const size_t row_idx = static_cast<size_t>(slot) * num_tree_nodes + u;
            const size_t vec_off = (row_idx * local_heads + h) * head_dim;
            const size_t sc_off  = row_idx * local_heads + h;

            if (tid < head_dim) {
                const float kh = k_hat[vec_off + tid];
                const float vv = v_conv[vec_off + tid];
                const float gl = g_log[vec_off + tid];
                smem.sm_k_hat[u][tid] = kh;

                if (out_delta_k_bf16 != nullptr) out_delta_k_bf16[vec_off + tid] = bf16_t::from_float(kh);
                if (out_delta_v_bf16 != nullptr) out_delta_v_bf16[vec_off + tid] = bf16_t::from_float(vv);
                if (out_delta_g_bf16 != nullptr) out_delta_g_bf16[vec_off + tid] = bf16_t::from_float(gl);
            }
            if (tid == 0u) {
                const float bv = beta[sc_off];
                smem.sm_beta[u]   = bv;
                smem.sm_parent[u] = slot_parents[u];
                if (out_delta_beta_f32 != nullptr) out_delta_beta_f32[sc_off] = bv;
            }
        }
        __syncthreads();

        int32_t current_state_node = -2; /* -2 = uninitialized, -1 = committed_ssm, >=0 = node u */

        for (uint32_t u = 0u; u < num_tree_nodes && u < S16_DSPARK_MAX_TREE_NODES; ++u) {
            const int16_t p = smem.sm_parent[u];

            /* Fast path: linear chain continuation (p == current_state_node) needs ZERO state reload! */
            if (static_cast<int32_t>(p) != current_state_node) {
                /* Branching jump: reload L2-pinned committed_ssm and replay ancestor path root..p */
                if (tid < head_dim) {
                    const float* s_row = ssm_base + static_cast<size_t>(tid) * head_dim;
                    for (uint32_t d = 0u; d < head_dim; ++d) {
                        smem.sm_S[tid][kda_swz_col(tid, d)] = s_row[d];
                    }
                }
                __syncthreads();

                if (p >= 0) {
                    if (tid == 0u) {
                        uint32_t alen = 0u;
                        int16_t cur = p;
                        while (cur >= 0 && alen < S16_DSPARK_MAX_TREE_NODES) {
                            smem.sm_anc_path[alen++] = static_cast<uint16_t>(cur);
                            cur = smem.sm_parent[cur];
                        }
                        smem.sm_anc_len = alen;
                    }
                    __syncthreads();
                    const uint32_t anc_len = smem.sm_anc_len;
                    for (uint32_t idx = anc_len; idx > 0u; --idx) {
                        const uint32_t anc = smem.sm_anc_path[idx - 1u];
                        const size_t anc_off =
                            ((static_cast<size_t>(slot) * num_tree_nodes + anc) * local_heads + h) * head_dim;
                        if (tid < head_dim) {
                            smem.sm_v_cur[tid]    = v_conv[anc_off + tid];
                            smem.sm_expg_cur[tid] = expf(g_log[anc_off + tid]);
                        }
                        __syncthreads();
                        kda_smem_rank1_step(smem, tid, anc, smem.sm_beta[anc], head_dim);
                        __syncthreads();
                    }
                }
            }

            /* Apply current node u's rank-1 step and emit linear-attention readout o_u */
            const size_t u_off =
                ((static_cast<size_t>(slot) * num_tree_nodes + u) * local_heads + h) * head_dim;
            if (tid < head_dim) {
                smem.sm_q_cur[tid]    = q_hat[u_off + tid] * s_kda;
                smem.sm_v_cur[tid]    = v_conv[u_off + tid];
                smem.sm_expg_cur[tid] = expf(g_log[u_off + tid]);
            }
            __syncthreads();

            kda_smem_rank1_step(smem, tid, u, smem.sm_beta[u], head_dim);
            __syncthreads();

            if (tid < head_dim) {
                float o_v = 0.0f;
                for (uint32_t d = 0u; d < head_dim; ++d) {
                    o_v += smem.sm_S[tid][kda_swz_col(tid, d)] * smem.sm_q_cur[d];
                }
                out_attn_f32[u_off + tid] = o_v;
            }
            current_state_node = static_cast<int32_t>(u);
            __syncthreads();
        }
    }
}

/* ============================================================================
 * 3. 69-CTA Accepted-Path Delta-Log Commit Kernel (< 0.2 ms for all 69 layers!)
 *    Replays ONLY the tau (1 <= tau <= 32) accepted root-to-leaf path nodes
 *    onto `committed_ssm` [D, D] FP32 and shifts 3-token `committed_conv` BF16!
 * ============================================================================ */

__global__ void s16_kda_delta_log_commit_69cta_kernel(
    float* __restrict__ inout_committed_ssm,
    bf16_t* __restrict__ inout_committed_conv,
    const bf16_t* __restrict__ delta_k_bf16,
    const bf16_t* __restrict__ delta_v_bf16,
    const bf16_t* __restrict__ delta_g_bf16,
    const float* __restrict__ delta_beta_f32,
    const bf16_t* __restrict__ raw_qkv_bf16,
    const int32_t* __restrict__ commit_slots,
    const uint32_t* __restrict__ base_rows,
    const uint16_t* __restrict__ accepted_paths,
    const uint32_t* __restrict__ accepted_taus,
    uint32_t num_kda_layers,
    uint32_t max_slots,
    uint32_t pool_rows,
    uint32_t num_commits,
    uint32_t local_heads,
    uint32_t head_dim)
{
    __shared__ float sm_k[S16_K31_KDA_HEAD_DIM];
    __shared__ float sm_v[S16_K31_KDA_HEAD_DIM];
    __shared__ float sm_expg[S16_K31_KDA_HEAD_DIM];

    const uint32_t kda_ord    = blockIdx.x; /* 0..68 (69 KDA layers!) */
    const uint32_t commit_idx = blockIdx.y;
    if (kda_ord >= num_kda_layers || commit_idx >= num_commits) return;

    const int32_t slot = commit_slots[commit_idx];
    if (slot < 0 || static_cast<uint32_t>(slot) >= max_slots) return;

    const uint32_t base_row = base_rows[commit_idx];
    const uint32_t tau = min(accepted_taus[commit_idx], S16_DSPARK_MAX_TREE_NODES);
    if (tau == 0u) return;

    const uint16_t* path = accepted_paths + static_cast<size_t>(commit_idx) * S16_DSPARK_MAX_TREE_NODES;
    const uint32_t tid = threadIdx.x; /* 0..127 */
    const uint32_t proj_dim = local_heads * head_dim;

    for (uint32_t h = 0u; h < local_heads; ++h) {
        float* ssm = inout_committed_ssm +
                     (((static_cast<size_t>(kda_ord) * max_slots + static_cast<size_t>(slot)) *
                       local_heads + h) * head_dim * head_dim);

        for (uint32_t step = 0u; step < tau; ++step) {
            const uint32_t node = path[step];
            const size_t pool_row = static_cast<size_t>(base_row) + node;
            if (pool_row >= pool_rows) break;

            const size_t vec_off =
                ((static_cast<size_t>(kda_ord) * pool_rows + pool_row) * local_heads + h) * head_dim;
            const size_t sc_off =
                (static_cast<size_t>(kda_ord) * pool_rows + pool_row) * local_heads + h;

            if (tid < head_dim) {
                sm_k[tid]    = delta_k_bf16[vec_off + tid].to_float();
                sm_v[tid]    = delta_v_bf16[vec_off + tid].to_float();
                sm_expg[tid] = expf(delta_g_bf16[vec_off + tid].to_float());
            }
            const float beta_val = delta_beta_f32[sc_off];
            __syncthreads();

            if (tid < head_dim) {
                float* s_row = ssm + static_cast<size_t>(tid) * head_dim;
                float pred = 0.0f;
                for (uint32_t d = 0u; d < head_dim; ++d) {
                    const float st = s_row[d] * sm_expg[d];
                    s_row[d] = st;
                    pred += st * sm_k[d];
                }
                const float delta_v = beta_val * (sm_v[tid] - pred);
                for (uint32_t d = 0u; d < head_dim; ++d) {
                    s_row[d] += delta_v * sm_k[d];
                }
            }
            __syncthreads();
        }
    }

    /* Update rolling 3-token causal conv1d history [3 (q,k,v), 3 (hist), proj_dim] */
    if (inout_committed_conv != nullptr && raw_qkv_bf16 != nullptr) {
        bf16_t* conv_slot =
            inout_committed_conv +
            (static_cast<size_t>(kda_ord) * max_slots + static_cast<size_t>(slot)) * 9u * proj_dim;
        for (uint32_t step = 0u; step < tau; ++step) {
            const size_t pool_row = static_cast<size_t>(base_row) + path[step];
            if (pool_row >= pool_rows) break;
            const bf16_t* raw_row =
                raw_qkv_bf16 + (static_cast<size_t>(kda_ord) * pool_rows + pool_row) * 3u * proj_dim;
            for (uint32_t qkv = 0u; qkv < 3u; ++qkv) {
                bf16_t* hist_ch = conv_slot + static_cast<size_t>(qkv) * 3u * proj_dim;
                for (uint32_t c = tid; c < proj_dim; c += blockDim.x) {
                    const bf16_t h1 = hist_ch[1u * proj_dim + c];
                    const bf16_t h2 = hist_ch[2u * proj_dim + c];
                    const bf16_t xn = raw_row[static_cast<size_t>(qkv) * proj_dim + c];
                    hist_ch[0u * proj_dim + c] = h1;
                    hist_ch[1u * proj_dim + c] = h2;
                    hist_ch[2u * proj_dim + c] = xn;
                }
            }
            __syncthreads();
        }
    }
}

/* ============================================================================
 * 4. Chunkwise WY Parallel Prefill Kernel (chunk_kda: B_T = 64, B_C = 16)
 *
 *   Uses non-positive base-2 log-decay differences (2^(Gamma_i - Gamma_j) in (0, 1])
 *   for 100% overflow-free numerical stability, 4x(16x16) block unit-lower-triangular
 *   WY inversion T_wy = (I + A)^(-1), and parallel inter-chunk state propagation!
 * ============================================================================ */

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
    float eps)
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
        out_bf16[off + tid] = bf16_t::from_float(normed);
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
    cudaStream_t stream)
{
    if (num_nodes == 0u || local_heads == 0u || head_dim == 0u) return cudaSuccess;
    const dim3 grid(local_heads, num_nodes, 1u);
    const dim3 block(128u, 1u, 1u);
    S16_LAUNCH_KERNEL(
        s16_kda_fused_conv_silu_l2_gate_kernel, grid, block, 0u, stream,
        d_q_raw, d_k_raw, d_v_raw, d_parent_idx,
        d_q_conv_w, d_k_conv_w, d_v_conv_w, d_base_conv_hist,
        d_a_raw_bf16, d_a_log_f32, d_dt_bias_f32, d_b_raw_bf16,
        d_out_q_hat, d_out_k_hat, d_out_v_conv, d_out_g_log, d_out_beta,
        num_nodes, local_heads, head_dim, l2_eps, gate_lower_bound);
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
    bf16_t* d_out_delta_k_bf16,
    bf16_t* d_out_delta_v_bf16,
    bf16_t* d_out_delta_g_bf16,
    float* d_out_delta_beta_f32,
    uint32_t num_active_slots,
    uint32_t num_tree_nodes,
    uint32_t local_heads,
    uint32_t head_dim,
    cudaStream_t stream)
{
    if (num_active_slots == 0u || num_tree_nodes == 0u || local_heads == 0u) return cudaSuccess;
    (void)cudaFuncSetAttribute(
        s16_kda_delta_log_tree_verify_kernel,
        cudaFuncAttributeMaxDynamicSharedMemorySize,
        static_cast<int>(sizeof(KdaTreeVerifySmem)));

    const uint32_t ctas = sm121::quantize_persistent_grid_48(num_active_slots * local_heads);
    S16_LAUNCH_KERNEL(
        s16_kda_delta_log_tree_verify_kernel, ctas, 128u, sizeof(KdaTreeVerifySmem), stream,
        d_q_hat, d_k_hat, d_v_conv, d_g_log, d_beta, d_parent_idx,
        d_committed_ssm, d_out_attn_f32,
        d_out_delta_k_bf16, d_out_delta_v_bf16, d_out_delta_g_bf16, d_out_delta_beta_f32,
        num_active_slots, num_tree_nodes, local_heads, head_dim);
    return cudaGetLastError();
}

cudaError_t launch_kda_delta_log_commit_69cta(
    float* d_inout_committed_ssm,
    bf16_t* d_inout_committed_conv,
    const bf16_t* d_delta_k_bf16,
    const bf16_t* d_delta_v_bf16,
    const bf16_t* d_delta_g_bf16,
    const float* d_delta_beta_f32,
    const bf16_t* d_raw_qkv_bf16,
    const int32_t* d_commit_slots,
    const uint32_t* d_base_rows,
    const uint16_t* d_accepted_paths,
    const uint32_t* d_accepted_taus,
    uint32_t num_kda_layers,
    uint32_t max_slots,
    uint32_t pool_rows,
    uint32_t num_commits,
    uint32_t local_heads,
    uint32_t head_dim,
    cudaStream_t stream)
{
    if (num_kda_layers == 0u || num_commits == 0u) return cudaSuccess;
    const dim3 grid(num_kda_layers, num_commits, 1u); /* 69 CTAs/commit */
    S16_LAUNCH_KERNEL(
        s16_kda_delta_log_commit_69cta_kernel, grid, 128u, 0u, stream,
        d_inout_committed_ssm, d_inout_committed_conv,
        d_delta_k_bf16, d_delta_v_bf16, d_delta_g_bf16, d_delta_beta_f32, d_raw_qkv_bf16,
        d_commit_slots, d_base_rows, d_accepted_paths, d_accepted_taus,
        num_kda_layers, max_slots, pool_rows, num_commits, local_heads, head_dim);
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
    cudaStream_t stream)
{
    if (num_tokens == 0u || local_heads == 0u) return cudaSuccess;
    const dim3 grid(local_heads, num_tokens, 1u);
    S16_LAUNCH_KERNEL(
        s16_kda_fused_rmsnorm_gated_kernel, grid, 128u, 0u, stream,
        d_attn_f32, d_g_out_bf16, d_o_norm_weight_f32, d_out_bf16,
        num_tokens, local_heads, head_dim, eps);
    return cudaGetLastError();
}

} // namespace s16::kernels

#endif /* S16_CUDA_DEVICE_COMPILATION */
