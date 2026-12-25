#include "s16_kernels.cuh"

#if S16_CUDA_DEVICE_COMPILATION

namespace s16::kernels {

static_assert(sizeof(MoeRouterCsr1CtaSmem)    <= 101376, "GB10 sm_121a 99 KiB SMEM limit");
static_assert(sizeof(MoeLptMxfp4TileSmem)     <= 101376, "GB10 sm_121a 99 KiB SMEM limit");
static_assert(sizeof(DenseGemmTma2StageSmem)  <= 101376, "GB10 sm_121a 99 KiB SMEM limit");

/* ============================================================================
 * 1. Single-CTA Canonical FP32 sigmoid + noaux_tc Top-16 Router + Unbiased
 *    Renormalization + Expert-Major CSR + LPT 4-Bucket Work-Stealing Sorter
 *
 * CRITICAL KIMI K3.1 PRO INVARIANTS:
 *   - num_experts = 896, top_k = 16 (NEVER 10!).
 *   - p[e] = sigmoid(dot_f32(h_in, gate_weight[e]))
 *   - Select Top-16 on (p[e] + e_score_correction_bias[e]) with strict
 *     descending score, ascending expert_id tie-break.
 *   - Sort chosen 16 experts by ascending expert_id for 0-ULP canonical combine.
 *   - Gather UNBIASED p[e] and renormalize: w[e] = p[e] / (sum p + 1e-20) * scale.
 * ============================================================================ */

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
    uint32_t local_expert_begin,
    uint32_t num_local_experts,
    float routed_scaling_factor)
{
    __shared__ MoeRouterCsr1CtaSmem smem;
    static_assert(sizeof(MoeRouterCsr1CtaSmem) <= 101376, "GB10 sm_121a 99 KiB SMEM limit");

    const uint32_t tid       = threadIdx.x; /* 256 threads = 8 warps */
    const uint32_t warp_id   = tid >> 5u;
    const uint32_t lane      = tid & 31u;
    const uint32_t num_warps = blockDim.x >> 5u;

    for (uint32_t e = tid; e < S16_K31_NUM_EXPERTS; e += blockDim.x) {
        smem.expert_counts[e]  = 0u;
        smem.expert_cursors[e] = 0u;
    }
    if (tid < 4u) {
        smem.bucket_counts[tid] = 0u;
    }
    __syncthreads();

    /* Phase 1: Score all experts per token, select canonical Top-K, and count local expert hits */
    for (uint32_t m = 0u; m < num_tokens; ++m) {
        const bf16_t* x_row = h_in + static_cast<size_t>(m) * hidden_size;

        /* 8 warps cooperatively evaluate dot products across num_experts (896) */
        for (uint32_t e = warp_id; e < num_experts; e += num_warps) {
            const bf16_t* w_row = gate_weight + static_cast<size_t>(e) * hidden_size;
            float acc = 0.0f;
            for (uint32_t k = lane; k < hidden_size; k += 32u) {
                acc += x_row[k].to_float() * w_row[k].to_float();
            }
            acc = sm121::warp_sum_f32(acc);
            if (lane == 0u) {
                const float p = 1.0f / (1.0f + expf(-acc));
                smem.probs[e]         = p;
                smem.biased_scores[e] = p + ((e_score_corr_bias != nullptr) ? e_score_corr_bias[e] : 0.0f);
            }
        }
        __syncthreads();

        if (tid == 0u) {
            uint16_t chosen_ids[S16_K31_NUM_EXPERTS_PER_TOKEN];
            const uint32_t eff_k = min(top_k, S16_K31_NUM_EXPERTS_PER_TOKEN);

            for (uint32_t sel = 0u; sel < eff_k; ++sel) {
                float best_s    = -INFINITY;
                uint32_t best_e = 0u;
                for (uint32_t e = 0u; e < num_experts; ++e) {
                    const float s = smem.biased_scores[e];
                    /* Strict descending score, ascending expert_id tie-break */
                    if (s > best_s) {
                        best_s = s;
                        best_e = e;
                    }
                }
                chosen_ids[sel] = static_cast<uint16_t>(best_e);
                smem.biased_scores[best_e] = -INFINITY;
            }

            /* Sort selected experts in strict ascending expert_id order for 0-ULP combine */
            for (uint32_t i = 1u; i < eff_k; ++i) {
                const uint16_t key = chosen_ids[i];
                int j = static_cast<int>(i) - 1;
                while (j >= 0 && chosen_ids[j] > key) {
                    chosen_ids[j + 1] = chosen_ids[j];
                    --j;
                }
                chosen_ids[j + 1] = key;
            }

            /* Gather UNBIASED sigmoid probabilities and renormalize */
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
                if (gid >= local_expert_begin && gid < (local_expert_begin + num_local_experts)) {
                    const uint32_t lid = gid - local_expert_begin;
                    smem.expert_counts[lid] += 1u;
                }
            }
        }
        __syncthreads();
    }

    /* Phase 2: Build local Expert-Major CSR offsets & LPT 4-Bucket Work-Stealing list */
    if (tid == 0u) {
        uint32_t prefix = 0u;
        for (uint32_t lid = 0u; lid < num_local_experts; ++lid) {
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
        smem.expert_offsets[num_local_experts] = prefix;
        out_expert_offsets[num_local_experts]  = static_cast<int32_t>(prefix);

        /* Emit LPT active experts ordered heaviest-bucket first (Bucket 0 -> 1 -> 2 -> 3) */
        uint32_t active_total = 0u;
        for (uint32_t bkt = 0u; bkt < 4u; ++bkt) {
            const uint32_t bcnt = smem.bucket_counts[bkt];
            for (uint32_t i = 0u; i < bcnt; ++i) {
                out_lpt_active_exps[active_total++] = smem.bucket_lists[bkt][i];
            }
        }
        *out_num_active_exps = active_total;

        /* Scatter (token_row, kslot, weight) into CSR arrays */
        for (uint32_t m = 0u; m < num_tokens; ++m) {
            const uint16_t* ids = out_topk_ids + static_cast<size_t>(m) * top_k;
            const float* ws     = out_topk_weights + static_cast<size_t>(m) * top_k;
            for (uint32_t k = 0u; k < top_k; ++k) {
                const uint16_t gid = ids[k];
                if (gid >= local_expert_begin && gid < (local_expert_begin + num_local_experts)) {
                    const uint32_t lid = gid - local_expert_begin;
                    const uint32_t dst = smem.expert_cursors[lid]++;
                    out_expert_rows[dst]     = static_cast<int32_t>(m);
                    out_expert_kslots[dst]   = static_cast<int32_t>(k);
                    out_expert_rweights[dst] = ws[k];
                }
            }
        }
    }
}

/* ============================================================================
 * 2. 144-CTA LPT Work-Stealing Grouped MXFP8 x MXFP4 W13 + SiTU(4,25) + Quant
 *
 *   - Grid: 144 persistent CTAs (3 CTAs * 48 GB10 SMs) dynamically stealing
 *     (lpt_expert_idx, n_tile32) tasks via atomicAdd(&work_counters[0], 1u).
 *   - Streams stacked w13 [2 * I_local, D_lat / 2] with `L2::evict_first` so
 *     routed experts NEVER evict L2-pinned shared_experts or router gates!
 *   - Executes native sm_121a mma.sync.aligned.kind::mxf8f6f4...m16n8k32.e4m3.e2m1.
 *   - Fuses SiTU(4.0, 25.0) + block-32 dynamic MXFP8 epilogue quantization!
 * ============================================================================ */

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

__device__ __forceinline__ uint32_t load_4scales_sfatom_or_hybrid(
    const ue8m0_t* sfatom_base,
    size_t padded_k_blocks,
    const uint8_t* hybrid_blob,
    const uint32_t* hybrid_offs,
    size_t global_row,
    size_t local_row_in_mat,
    uint32_t kb0)
{
    if (sfatom_base != nullptr) {
        const size_t off = SfAtom32x4::swizzled_offset(local_row_in_mat, kb0, padded_k_blocks);
        return *reinterpret_cast<const uint32_t*>(sfatom_base + off);
    }
    if (hybrid_blob != nullptr && hybrid_offs != nullptr) {
        return sm121::read_4scales_hybrid_u32(hybrid_blob + hybrid_offs[global_row], kb0);
    }
    return 0x7F7F7F7Fu;
}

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
    uint32_t* __restrict__ work_counter_w13,
    uint32_t latent_dim,
    uint32_t moe_inter_local)
{
    __shared__ MoeLptMxfp4TileSmem smem;
    static_assert(sizeof(MoeLptMxfp4TileSmem) <= 101376, "GB10 sm_121a 99 KiB SMEM limit");

    const uint32_t num_active = *num_active_exps_ptr;
    const uint32_t n_tiles_per_exp = (moe_inter_local + 31u) / 32u;
    const uint32_t total_tasks = num_active * n_tiles_per_exp;
    if (total_tasks == 0u) return;

    const uint32_t tid     = threadIdx.x; /* 128 threads = 4 warps */
    const uint32_t warp_id = tid >> 5u;
    const uint32_t lane    = tid & 31u;
    const uint32_t g       = lane >> 2u;
    const uint32_t t       = lane & 3u;

    const uint32_t k_blocks        = latent_dim >> 5u;
    const size_t padded_k_blocks   = sm121::dev_padded_k_blocks_4(k_blocks);
    const size_t sfatom_exp_stride = sm121::dev_sfatom_size_bytes(2u * moe_inter_local, k_blocks);
    const uint64_t evict_first     = sm121::l2_policy_evict_first();

    for (;;) {
        if (tid == 0u) {
            smem.task_idx = atomicAdd(work_counter_w13, 1u);
        }
        __syncthreads();
        const uint32_t task = smem.task_idx;
        if (task >= total_tasks) break;

        const uint32_t ei     = task / n_tiles_per_exp;
        const uint32_t n_tile = (task - ei * n_tiles_per_exp) * 32u;
        const uint32_t lid    = lpt_active_exps[ei];

        const int32_t p0    = expert_offsets[lid];
        const int32_t p1    = expert_offsets[lid + 1u];
        const int32_t m_cnt = p1 - p0;
        if (m_cnt <= 0) continue;

        const uint32_t g_n     = n_tile + warp_id * 8u + g;
        const bool n_valid     = (g_n < moe_inter_local);
        const size_t w1_row    = static_cast<size_t>(lid) * (2u * moe_inter_local) + (n_valid ? g_n : 0u);
        const size_t w3_row    = w1_row + moe_inter_local;
        const uint4* w1_u4_ptr = reinterpret_cast<const uint4*>(
            reinterpret_cast<const uint8_t*>(w13_packed) + w1_row * (latent_dim >> 1u));
        const uint4* w3_u4_ptr = reinterpret_cast<const uint4*>(
            reinterpret_cast<const uint8_t*>(w13_packed) + w3_row * (latent_dim >> 1u));
        const ue8m0_t* exp_sf  = (w13_sfatom != nullptr) ? (w13_sfatom + lid * sfatom_exp_stride) : nullptr;

        for (int32_t m_off = 0; m_off < m_cnt; m_off += static_cast<int32_t>(MoeLptMxfp4TileSmem::kMTile)) {
            const uint32_t m_valid = static_cast<uint32_t>(
                min(static_cast<int32_t>(MoeLptMxfp4TileSmem::kMTile), m_cnt - m_off));
            if (tid < MoeLptMxfp4TileSmem::kMTile) {
                smem.sm_token_rows[tid] = (tid < m_valid) ? expert_rows[p0 + m_off + static_cast<int32_t>(tid)] : -1;
            }
            __syncthreads();

            float gate0[2] = {0.0f, 0.0f}, gate1[2] = {0.0f, 0.0f};
            float gate2[2] = {0.0f, 0.0f}, gate3[2] = {0.0f, 0.0f};
            float up0[2]   = {0.0f, 0.0f}, up1[2]   = {0.0f, 0.0f};
            float up2[2]   = {0.0f, 0.0f}, up3[2]   = {0.0f, 0.0f};

            for (uint32_t kb0 = 0u; kb0 < k_blocks; kb0 += 4u) {
                const uint32_t rem_kb = min(4u, k_blocks - kb0);

                /* Coalesced load of [32, 128] MXFP8 activations + [32, 4] UE8M0 scales */
                for (uint32_t u = tid; u < MoeLptMxfp4TileSmem::kMTile * 8u; u += 128u) {
                    const uint32_t mr  = u >> 3u;
                    const uint32_t c16 = u & 7u;
                    const int32_t rid  = smem.sm_token_rows[mr];
                    uint4 val = make_uint4(0u, 0u, 0u, 0u);
                    if (rid >= 0 && (kb0 * 32u + c16 * 16u) < latent_dim) {
                        const uint4* src = reinterpret_cast<const uint4*>(
                            reinterpret_cast<const uint8_t*>(z_in_fp8) +
                            static_cast<size_t>(rid) * latent_dim + kb0 * 32u);
                        val = src[c16];
                    }
                    reinterpret_cast<uint4*>(smem.sm_act_fp8[mr])[c16] = val;
                }
                if (tid < MoeLptMxfp4TileSmem::kMTile) {
                    const int32_t rid = smem.sm_token_rows[tid];
                    uint32_t sv = 0x7F7F7F7Fu;
                    if (rid >= 0) {
                        uint8_t sbytes[4] = {0x7Fu, 0x7Fu, 0x7Fu, 0x7Fu};
                        for (uint32_t b = 0u; b < rem_kb; ++b) {
                            sbytes[b] = z_in_scales_rm[static_cast<size_t>(rid) * k_blocks + kb0 + b].bits;
                        }
                        sv = static_cast<uint32_t>(sbytes[0])
                           | (static_cast<uint32_t>(sbytes[1]) << 8u)
                           | (static_cast<uint32_t>(sbytes[2]) << 16u)
                           | (static_cast<uint32_t>(sbytes[3]) << 24u);
                    }
                    *reinterpret_cast<uint32_t*>(smem.sm_act_sfa[tid]) = sv;
                }
                __syncthreads();

                uint4 w1_u4 = make_uint4(0u, 0u, 0u, 0u);
                uint4 w3_u4 = make_uint4(0u, 0u, 0u, 0u);
                uint32_t s1_pk = 0x7F7F7F7Fu;
                uint32_t s3_pk = 0x7F7F7F7Fu;
                if (n_valid && t < rem_kb) {
                    w1_u4 = sm121::ld_global_u4_pol(w1_u4_ptr + kb0 + t, evict_first);
                    w3_u4 = sm121::ld_global_u4_pol(w3_u4_ptr + kb0 + t, evict_first);
                }
                if (n_valid) {
                    s1_pk = load_4scales_sfatom_or_hybrid(
                        exp_sf, padded_k_blocks, w13_hybrid_blob, w13_hybrid_offs,
                        w1_row, g_n, kb0);
                    s3_pk = load_4scales_sfatom_or_hybrid(
                        exp_sf, padded_k_blocks, w13_hybrid_blob, w13_hybrid_offs,
                        w3_row, moe_inter_local + g_n, kb0);
                }

                for (uint32_t ks = 0u; ks < rem_kb; ++ks) {
                    const uint32_t p1_nib = shuffle_extract_mxfp4_lane_blk(w1_u4, g, t, ks);
                    const uint32_t p3_nib = shuffle_extract_mxfp4_lane_blk(w3_u4, g, t, ks);
                    uint32_t w1_b0 = 0u, w1_b1 = 0u, w3_b0 = 0u, w3_b1 = 0u;
                    sm121::expand_8fp4_to_mxf8f6f4_b(p1_nib, w1_b0, w1_b1);
                    sm121::expand_8fp4_to_mxf8f6f4_b(p3_nib, w3_b0, w3_b1);

                    const uint32_t sfb1 = (s1_pk >> (ks * 8u)) & 0xFFu;
                    const uint32_t sfb3 = (s3_pk >> (ks * 8u)) & 0xFFu;
                    const uint32_t a_col = ks * 32u;

                    #pragma unroll
                    for (uint32_t ms = 0u; ms < 2u; ++ms) {
                        const uint32_t r0 = ms * 16u + g;
                        const uint32_t r1 = r0 + 8u;
                        const uint32_t a0 = *reinterpret_cast<const uint32_t*>(&smem.sm_act_fp8[r0][a_col + t * 4u]);
                        const uint32_t a1 = *reinterpret_cast<const uint32_t*>(&smem.sm_act_fp8[r1][a_col + t * 4u]);
                        const uint32_t a2 = *reinterpret_cast<const uint32_t*>(&smem.sm_act_fp8[r0][a_col + 16u + t * 4u]);
                        const uint32_t a3 = *reinterpret_cast<const uint32_t*>(&smem.sm_act_fp8[r1][a_col + 16u + t * 4u]);
                        const uint32_t sfa = smem.sm_act_sfa[(t & 1u) ? r1 : r0][ks];

                        sm121::mma_m16n8k32_mxf8f4<0u, 0u>(
                            gate0[ms], gate1[ms], gate2[ms], gate3[ms],
                            a0, a1, a2, a3, w1_b0, w1_b1, sfa, sfb1);
                        sm121::mma_m16n8k32_mxf8f4<0u, 0u>(
                            up0[ms], up1[ms], up2[ms], up3[ms],
                            a0, a1, a2, a3, w3_b0, w3_b1, sfa, sfb3);
                    }
                }
                __syncthreads();
            }

            /* Epilogue: Fused SiTU(4.0, 25.0) -> SMEM 32-col tile -> Block-32 Dynamic MXFP8! */
            const uint32_t c0_loc = warp_id * 8u + 2u * t;
            const uint32_t c1_loc = c0_loc + 1u;
            #pragma unroll
            for (uint32_t ms = 0u; ms < 2u; ++ms) {
                const uint32_t mr0 = ms * 16u + g;
                const uint32_t mr1 = mr0 + 8u;
                smem.sm_epi_situ[mr0][c0_loc] = ((n_tile + c0_loc) < moe_inter_local)
                                                    ? sm121::situ_f32(gate0[ms], up0[ms])
                                                    : 0.0f;
                smem.sm_epi_situ[mr0][c1_loc] = ((n_tile + c1_loc) < moe_inter_local)
                                                    ? sm121::situ_f32(gate1[ms], up1[ms])
                                                    : 0.0f;
                smem.sm_epi_situ[mr1][c0_loc] = ((n_tile + c0_loc) < moe_inter_local)
                                                    ? sm121::situ_f32(gate2[ms], up2[ms])
                                                    : 0.0f;
                smem.sm_epi_situ[mr1][c1_loc] = ((n_tile + c1_loc) < moe_inter_local)
                                                    ? sm121::situ_f32(gate3[ms], up3[ms])
                                                    : 0.0f;
            }
            __syncthreads();

            /* 4 warps cooperatively quantize the m_valid x 32-element SiTU block to MXFP8 */
            const uint32_t inter_k_blocks = moe_inter_local >> 5u;
            const uint32_t out_kb = n_tile >> 5u;
            for (uint32_t mr = warp_id; mr < m_valid; mr += 4u) {
                const float val = smem.sm_epi_situ[mr][lane];
                uint8_t q_e4 = 0u;
                uint8_t sc_u8 = 0x7Fu;
                sm121::warp_quantize_block32_mxfp8(val, q_e4, sc_u8);
                const size_t csr_row = static_cast<size_t>(p0 + m_off) + mr;
                if ((n_tile + lane) < moe_inter_local) {
                    out_inter_fp8[csr_row * moe_inter_local + n_tile + lane] =
                        sm121::dev_fp8_from_bits(q_e4);
                }
                if (lane == 0u && out_kb < inter_k_blocks) {
                    out_inter_scales_rm[csr_row * inter_k_blocks + out_kb] =
                        sm121::dev_ue8m0_from_bits(sc_u8);
                }
            }
            __syncthreads();
        }
    }
}

/* ============================================================================
 * 3. 144-CTA LPT Work-Stealing Grouped MXFP8 x MXFP4 W2 Kernel
 *    Supports InlineW2ScaleDesc (32-bit register scale decode, 0 scale loads!),
 *    SfAtom32x4 pre-swizzled scales, and Hybrid 1b/2b/raw row scales!
 * ============================================================================ */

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
    if (inline_descs != nullptr) {
        const uint32_t desc_word = inline_descs[global_row].word;
        if (sm121::dev_inline_w2_is_inline(desc_word)) {
            return sm121::dev_inline_w2_unpack_4scales(desc_word, kb0);
        }
    }
    return load_4scales_sfatom_or_hybrid(
        sfatom_base, padded_k_blocks, hybrid_blob, hybrid_offs,
        global_row, local_row_in_mat, kb0);
}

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
    uint32_t moe_inter_local)
{
    __shared__ MoeLptMxfp4TileSmem smem;
    static_assert(sizeof(MoeLptMxfp4TileSmem) <= 101376, "GB10 sm_121a 99 KiB SMEM limit");

    const uint32_t num_active      = *num_active_exps_ptr;
    const uint32_t d_tiles_per_exp = (latent_dim + 31u) / 32u;
    const uint32_t total_tasks     = num_active * d_tiles_per_exp;
    if (total_tasks == 0u) return;

    const uint32_t tid     = threadIdx.x; /* 128 threads = 4 warps */
    const uint32_t warp_id = tid >> 5u;
    const uint32_t lane    = tid & 31u;
    const uint32_t g       = lane >> 2u;
    const uint32_t t       = lane & 3u;

    const uint32_t k_blocks        = moe_inter_local >> 5u;
    const size_t padded_k_blocks   = sm121::dev_padded_k_blocks_4(k_blocks);
    const size_t sfatom_exp_stride = sm121::dev_sfatom_size_bytes(latent_dim, k_blocks);
    const uint64_t evict_first     = sm121::l2_policy_evict_first();

    for (;;) {
        if (tid == 0u) {
            smem.task_idx = atomicAdd(work_counter_w2, 1u);
        }
        __syncthreads();
        const uint32_t task = smem.task_idx;
        if (task >= total_tasks) break;

        const uint32_t ei     = task / d_tiles_per_exp;
        const uint32_t d_tile = (task - ei * d_tiles_per_exp) * 32u;
        const uint32_t lid    = lpt_active_exps[ei];

        const int32_t p0    = expert_offsets[lid];
        const int32_t p1    = expert_offsets[lid + 1u];
        const int32_t m_cnt = p1 - p0;
        if (m_cnt <= 0) continue;

        const uint32_t g_d     = d_tile + warp_id * 8u + g;
        const bool d_valid     = (g_d < latent_dim);
        const size_t w2_row    = static_cast<size_t>(lid) * latent_dim + (d_valid ? g_d : 0u);
        const uint4* w2_u4_ptr = reinterpret_cast<const uint4*>(
            reinterpret_cast<const uint8_t*>(w2_packed) + w2_row * (moe_inter_local >> 1u));
        const ue8m0_t* exp_sf  = (w2_sfatom != nullptr) ? (w2_sfatom + lid * sfatom_exp_stride) : nullptr;

        for (int32_t m_off = 0; m_off < m_cnt; m_off += static_cast<int32_t>(MoeLptMxfp4TileSmem::kMTile)) {
            const uint32_t m_valid = static_cast<uint32_t>(
                min(static_cast<int32_t>(MoeLptMxfp4TileSmem::kMTile), m_cnt - m_off));
            if (tid < MoeLptMxfp4TileSmem::kMTile) {
                if (tid < m_valid) {
                    const int32_t csr_idx    = p0 + m_off + static_cast<int32_t>(tid);
                    smem.sm_token_rows[tid]  = expert_rows[csr_idx];
                    smem.sm_topk_slots[tid]  = expert_kslots[csr_idx];
                    smem.sm_weights[tid]     = expert_rweights[csr_idx];
                } else {
                    smem.sm_token_rows[tid]  = -1;
                    smem.sm_topk_slots[tid]  = 0;
                    smem.sm_weights[tid]     = 0.0f;
                }
            }
            __syncthreads();

            float acc0[2] = {0.0f, 0.0f}, acc1[2] = {0.0f, 0.0f};
            float acc2[2] = {0.0f, 0.0f}, acc3[2] = {0.0f, 0.0f};

            for (uint32_t kb0 = 0u; kb0 < k_blocks; kb0 += 4u) {
                const uint32_t rem_kb = min(4u, k_blocks - kb0);

                for (uint32_t u = tid; u < MoeLptMxfp4TileSmem::kMTile * 8u; u += 128u) {
                    const uint32_t mr  = u >> 3u;
                    const uint32_t c16 = u & 7u;
                    uint4 val = make_uint4(0u, 0u, 0u, 0u);
                    if (mr < m_valid && (kb0 * 32u + c16 * 16u) < moe_inter_local) {
                        const size_t csr_row = static_cast<size_t>(p0 + m_off) + mr;
                        const uint4* src = reinterpret_cast<const uint4*>(
                            reinterpret_cast<const uint8_t*>(inter_fp8) +
                            csr_row * moe_inter_local + kb0 * 32u);
                        val = src[c16];
                    }
                    reinterpret_cast<uint4*>(smem.sm_act_fp8[mr])[c16] = val;
                }
                if (tid < MoeLptMxfp4TileSmem::kMTile) {
                    uint32_t sv = 0x7F7F7F7Fu;
                    if (tid < m_valid) {
                        const size_t csr_row = static_cast<size_t>(p0 + m_off) + tid;
                        uint8_t sbytes[4] = {0x7Fu, 0x7Fu, 0x7Fu, 0x7Fu};
                        for (uint32_t b = 0u; b < rem_kb; ++b) {
                            sbytes[b] = inter_scales_rm[csr_row * k_blocks + kb0 + b].bits;
                        }
                        sv = static_cast<uint32_t>(sbytes[0])
                           | (static_cast<uint32_t>(sbytes[1]) << 8u)
                           | (static_cast<uint32_t>(sbytes[2]) << 16u)
                           | (static_cast<uint32_t>(sbytes[3]) << 24u);
                    }
                    *reinterpret_cast<uint32_t*>(smem.sm_act_sfa[tid]) = sv;
                }
                __syncthreads();

                uint4 w2_u4 = make_uint4(0u, 0u, 0u, 0u);
                if (d_valid && t < rem_kb) {
                    w2_u4 = sm121::ld_global_u4_pol(w2_u4_ptr + kb0 + t, evict_first);
                }
                const uint32_t s2_pk = d_valid
                    ? load_w2_4scales(w2_inline_descs, exp_sf, padded_k_blocks,
                                      w2_hybrid_blob, w2_hybrid_offs, w2_row, g_d, kb0)
                    : 0x7F7F7F7Fu;

                for (uint32_t ks = 0u; ks < rem_kb; ++ks) {
                    const uint32_t p2_nib = shuffle_extract_mxfp4_lane_blk(w2_u4, g, t, ks);
                    uint32_t w2_b0 = 0u, w2_b1 = 0u;
                    sm121::expand_8fp4_to_mxf8f6f4_b(p2_nib, w2_b0, w2_b1);
                    const uint32_t sfb2  = (s2_pk >> (ks * 8u)) & 0xFFu;
                    const uint32_t a_col = ks * 32u;

                    #pragma unroll
                    for (uint32_t ms = 0u; ms < 2u; ++ms) {
                        const uint32_t r0 = ms * 16u + g;
                        const uint32_t r1 = r0 + 8u;
                        const uint32_t a0 = *reinterpret_cast<const uint32_t*>(&smem.sm_act_fp8[r0][a_col + t * 4u]);
                        const uint32_t a1 = *reinterpret_cast<const uint32_t*>(&smem.sm_act_fp8[r1][a_col + t * 4u]);
                        const uint32_t a2 = *reinterpret_cast<const uint32_t*>(&smem.sm_act_fp8[r0][a_col + 16u + t * 4u]);
                        const uint32_t a3 = *reinterpret_cast<const uint32_t*>(&smem.sm_act_fp8[r1][a_col + 16u + t * 4u]);
                        const uint32_t sfa = smem.sm_act_sfa[(t & 1u) ? r1 : r0][ks];

                        sm121::mma_m16n8k32_mxf8f4<0u, 0u>(
                            acc0[ms], acc1[ms], acc2[ms], acc3[ms],
                            a0, a1, a2, a3, w2_b0, w2_b1, sfa, sfb2);
                    }
                }
                __syncthreads();
            }

            /* Lock-free write into dedicated (token_row, kslot) slot! */
            const uint32_t c0 = d_tile + warp_id * 8u + 2u * t;
            const uint32_t c1 = c0 + 1u;
            #pragma unroll
            for (uint32_t ms = 0u; ms < 2u; ++ms) {
                const uint32_t mr0 = ms * 16u + g;
                const uint32_t mr1 = mr0 + 8u;
                if (mr0 < m_valid) {
                    const size_t dst_off =
                        (static_cast<size_t>(smem.sm_token_rows[mr0]) * top_k +
                         static_cast<size_t>(smem.sm_topk_slots[mr0])) * latent_dim;
                    const float rw = smem.sm_weights[mr0];
                    if (c0 < latent_dim) out_pair_bf16[dst_off + c0] = bf16_t::from_float(acc0[ms] * rw);
                    if (c1 < latent_dim) out_pair_bf16[dst_off + c1] = bf16_t::from_float(acc1[ms] * rw);
                }
                if (mr1 < m_valid) {
                    const size_t dst_off =
                        (static_cast<size_t>(smem.sm_token_rows[mr1]) * top_k +
                         static_cast<size_t>(smem.sm_topk_slots[mr1])) * latent_dim;
                    const float rw = smem.sm_weights[mr1];
                    if (c0 < latent_dim) out_pair_bf16[dst_off + c0] = bf16_t::from_float(acc2[ms] * rw);
                    if (c1 < latent_dim) out_pair_bf16[dst_off + c1] = bf16_t::from_float(acc3[ms] * rw);
                }
            }
            __syncthreads();
        }
    }
}

/* ============================================================================
 * 4. Ascending-Expert-ID Latent Combine + discard.global.L2 + Post-Combine
 *    RMSNorm(3584) (STRICTLY AFTER Cross-GPU 3584-D Latent Reduction!)
 * ============================================================================ */

__global__ void s16_moe_combine_ascending_discard_kernel(
    bf16_t* __restrict__ pair_out_scratch,
    float* __restrict__ out_latent_partial_f32,
    uint32_t num_tokens,
    uint32_t top_k,
    uint32_t latent_dim)
{
    const uint32_t m = blockIdx.x;
    if (m >= num_tokens) return;

    /* Sum k = 0..top_k-1 in canonical ascending expert_id order */
    for (uint32_t d = threadIdx.x; d < latent_dim; d += blockDim.x) {
        float sum = 0.0f;
        for (uint32_t k = 0u; k < top_k; ++k) {
            const size_t idx = (static_cast<size_t>(m) * top_k + k) * latent_dim + d;
            sum += pair_out_scratch[idx].to_float();
        }
        out_latent_partial_f32[static_cast<size_t>(m) * latent_dim + d] = sum;
    }
    __syncthreads();

    /* Discard dirty 128-byte temporary pair_out cachelines in L2 (zero LPDDR5x writeback!) */
    uint8_t* row_base = reinterpret_cast<uint8_t*>(
        pair_out_scratch + static_cast<size_t>(m) * top_k * latent_dim);
    const size_t row_bytes = static_cast<size_t>(top_k) * latent_dim * sizeof(bf16_t);
    const uintptr_t start_aligned = (reinterpret_cast<uintptr_t>(row_base) + 127ULL) & ~127ULL;
    const uintptr_t end_addr      = reinterpret_cast<uintptr_t>(row_base) + row_bytes;
    for (uintptr_t p = start_aligned + static_cast<uintptr_t>(threadIdx.x) * 128ULL;
         p + 128ULL <= end_addr;
         p += static_cast<uintptr_t>(blockDim.x) * 128ULL) {
        sm121::discard_global_l2_128(reinterpret_cast<void*>(p));
    }
}

/* CRITICAL KIMI K3.1 PRO INVARIANT:
 * Invoked ONLY AFTER cross-GPU 3584-D latent partial sums have been reduced in FP32! */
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
 *    shared_experts GEMMs with 2-Wave Wormhole HOST_NUMA Doorbell Epilogues
 * ============================================================================ */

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
            /* Publish wave completion to pinned Grace ARM64 CPU proxy (ZERO GPU UAR MMIO!) */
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
    __shared__ uint16_t sm_a[32][32]; /* 32 rows x 32 BF16 = 2,048 B */
    __shared__ uint16_t sm_b[32][32]; /* 32 cols x 32 BF16 = 2,048 B */

    const uint32_t n_base = blockIdx.x * 32u;
    const uint32_t m_base = blockIdx.y * 32u;
    if (n_base >= N || m_base >= M) return;

    const uint32_t tid     = threadIdx.x; /* 128 threads = 4 warps */
    const uint32_t warp_id = tid >> 5u;   /* warp 0..3 owns 8 cols of N (4*8 = 32) */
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

    const uint32_t tid     = threadIdx.x; /* 128 threads = 4 warps */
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
    uint32_t parity[2] = {0u, 0u};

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
            sm121::tma_mbar_wait_parity(&smem.mbar_full[stg], parity[stg]);
            parity[stg] ^= 1u;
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

/* ============================================================================
 * 6. Host-Callable CUDA Launch Wrappers
 * ============================================================================ */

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
    uint32_t local_expert_begin,
    uint32_t num_local_experts,
    float routed_scaling_factor,
    cudaStream_t stream)
{
    if (num_tokens == 0u || num_experts == 0u) return cudaSuccess;
    S16_LAUNCH_KERNEL(
        s16_moe_router_topk16_csr_1cta_kernel, 1u, 256u, 0u, stream,
        d_h_in, d_gate_weight, d_e_score_corr_bias,
        d_out_topk_ids, d_out_topk_weights,
        d_out_expert_offsets, d_out_expert_rows, d_out_expert_kslots, d_out_expert_rweights,
        d_out_lpt_active_exps, d_out_num_active_exps,
        num_tokens, hidden_size, num_experts, top_k,
        local_expert_begin, num_local_experts, routed_scaling_factor);
    return cudaGetLastError();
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
    cudaStream_t stream)
{
    if (num_tokens == 0u) return cudaSuccess;
    cudaError_t err = cudaMemsetAsync(d_work_counters, 0, 2u * sizeof(uint32_t), stream);
    if (err != cudaSuccess) return err;

    /* Zero pair_out_scratch for non-local expert kslots under EP=16 / EP=8 */
    err = cudaMemsetAsync(
        d_pair_out_scratch, 0,
        static_cast<size_t>(num_tokens) * top_k * latent_dim * sizeof(bf16_t), stream);
    if (err != cudaSuccess) return err;

    /* 144 persistent CTAs = 3 CTAs x 48 GB10 SMs! */
    S16_LAUNCH_KERNEL(
        s16_moe_lpt144_w13_situ_quant_kernel, sm121::kLptPersistentMoeCtas, 128u, 0u, stream,
        d_z_in_fp8, d_z_in_scales_rm,
        d_expert_offsets, d_expert_rows, d_lpt_active_exps, d_num_active_exps,
        d_w13_packed, d_w13_sfatom, d_w13_hybrid_blob, d_w13_hybrid_offs,
        d_inter_fp8_scratch, d_inter_scales_scratch,
        &d_work_counters[0], latent_dim, moe_inter_local);
    err = cudaGetLastError();
    if (err != cudaSuccess) return err;

    S16_LAUNCH_KERNEL(
        s16_moe_lpt144_w2_mxfp4_kernel, sm121::kLptPersistentMoeCtas, 128u, 0u, stream,
        d_inter_fp8_scratch, d_inter_scales_scratch,
        d_expert_offsets, d_expert_rows, d_expert_kslots, d_expert_rweights,
        d_lpt_active_exps, d_num_active_exps,
        d_w2_packed, d_w2_sfatom, d_w2_hybrid_blob, d_w2_hybrid_offs, d_w2_inline_descs,
        d_pair_out_scratch, &d_work_counters[1],
        top_k, latent_dim, moe_inter_local);
    err = cudaGetLastError();
    if (err != cudaSuccess) return err;

    S16_LAUNCH_KERNEL(
        s16_moe_combine_ascending_discard_kernel, num_tokens, 256u, 0u, stream,
        d_pair_out_scratch, d_out_latent_partial_f32,
        num_tokens, top_k, latent_dim);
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
    cudaStream_t stream)
{
    if (M == 0u || N == 0u || K == 0u) return cudaSuccess;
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

} // namespace s16::kernels

#endif /* S16_CUDA_DEVICE_COMPILATION */
