#ifndef S16_PACK_LOADER_HPP_
#define S16_PACK_LOADER_HPP_

#include <array>
#include <cstddef>
#include <cstdint>
#include <cstring>
#include <string>
#include <string_view>
#include <unordered_map>
#include <vector>

#include "s16_config.h"
#include "s16_cpu_ref.hpp"
#include "s16_fast.h"
#include "s16_kv_state.hpp"
#include "s16_pack.h"
#include "s16_types.hpp"

namespace s16::pack {

/* ============================================================================
 * 1. Self-Contained FIPS 180-4 SHA-256 & Root-Disk Preflight Guard
 * ============================================================================ */

class Sha256 {
public:
    Sha256() noexcept { reset(); }

    void reset() noexcept;
    void update(const void* data, size_t len) noexcept;
    void finish(uint8_t out_digest[32]) noexcept;

    static void hash_bytes(const void* data, size_t len, uint8_t out_digest[32]) noexcept;
    static std::string to_hex(const uint8_t digest[32]);

private:
    void transform(const uint8_t block[64]) noexcept;

    uint32_t state_[8]{};
    uint64_t bitlen_ = 0ULL;
    uint8_t  buf_[64]{};
    size_t   buflen_ = 0u;
};

/* Enforces spark-00 root-disk safety margin (default S16_SPARK00_FREE_ROOT_GUARD_BYTES = 16 GiB)
 * via POSIX statvfs before staging or writing .s16p shards. */
bool check_root_disk_free_space_guard(
    const char* dir_or_file_path,
    uint64_t min_free_bytes = S16_SPARK00_FREE_ROOT_GUARD_BYTES,
    uint64_t* out_avail_bytes = nullptr,
    std::string* out_err = nullptr);

/* Deterministic 64-bit FNV-1a cross-rank pack digest folded into StartupAgreement::pack_digest */
uint64_t compute_pack_startup_digest(const S16PackHeader& hdr) noexcept;
uint64_t include_companion_digest(uint64_t main_digest, const S16PackHeader& companion) noexcept;

/* ============================================================================
 * 2. Pluggable Slab Allocator Hooks (cudaMalloc / cuMemCreate Hookable!)
 * ============================================================================ */

using SlabAllocFn = void* (*)(size_t bytes, size_t alignment, void* user_ctx);
using SlabFreeFn  = void  (*)(void* ptr, size_t bytes, void* user_ctx);
using SlabCopyFn  = bool  (*)(void* slab_dst, const void* host_src, size_t bytes, void* user_ctx);
using SlabSyncFn  = bool  (*)(void* user_ctx);

struct SlabAllocatorHooks {
    SlabAllocFn alloc_fn = nullptr; /* nullptr -> 64 KiB aligned posix_memalign */
    SlabFreeFn  free_fn  = nullptr; /* nullptr -> std::free */
    SlabCopyFn  copy_fn  = nullptr; /* nullptr -> std::memcpy (hookable to cudaMemcpyAsync) */
    SlabSyncFn  sync_fn  = nullptr; /* nullptr -> no-op (hookable to cudaStreamSynchronize) */
    void*       user_ctx = nullptr;
};

struct PackLoadOptions {
    size_t             window_bytes       = (64ULL << 20); /* 64 MiB double-buffered I/O window */
    uint32_t           sha256_threads     = 0u;            /* 0 = auto (up to 16 worker threads) */
    bool               verify_sha256      = true;
    bool               use_direct_io      = true;          /* O_DIRECT (Linux) / F_NOCACHE (macOS) */
    bool               host_readable_slab = true;          /* true when slab_ptr is CPU-addressable */
    uint32_t           section_mask       = ~0u;           /* Bitmask of (1u << s16_section_t) */
    SlabAllocatorHooks allocator{};
};

/* ============================================================================
 * 3. PackVmmLoader — Zero-Page-Cache Double-Buffered .s16p Weight Streamer
 * ============================================================================ */

class PackVmmLoader {
public:
    PackVmmLoader() = default;
    ~PackVmmLoader() { close(); }

    PackVmmLoader(const PackVmmLoader&) = delete;
    PackVmmLoader& operator=(const PackVmmLoader&) = delete;

    PackVmmLoader(PackVmmLoader&& other) noexcept;
    PackVmmLoader& operator=(PackVmmLoader&& other) noexcept;

    s16_status_t load_file(
        const char* path,
        const PackLoadOptions& opts = {},
        std::string* out_err = nullptr);

    s16_status_t init_from_buffer(
        const uint8_t* pack_bytes,
        size_t pack_len,
        const PackLoadOptions& opts = {},
        std::string* out_err = nullptr);

    void close() noexcept;

    bool is_loaded() const noexcept { return loaded_; }
    const S16PackHeader& header() const noexcept { return header_; }
    uint32_t num_tensors() const noexcept { return static_cast<uint32_t>(entries_.size()); }
    const std::vector<S16TensorEntry>& entries() const noexcept { return entries_; }
    const S16TensorEntry& entry(uint32_t idx) const noexcept { return entries_[idx]; }

    const S16TensorEntry* find_entry(std::string_view name) const noexcept;
    const void* tensor_ptr(const S16TensorEntry& e) const noexcept;
    const void* tensor_ptr(std::string_view name) const noexcept;

    // Validate the logical geometry as well as physical byte counts before
    // handing out typed views or allowing an in-place expert permutation.
    bool validate_dspark_layout(const S16ModelConfig& cfg, uint32_t rank, uint32_t world,
                                bool prefixed, bool& replicated_w1, std::string* out_err = nullptr) const;
    bool validate_gpu_experts(const S16ModelConfig& cfg, int32_t layer, bool& zero_copy,
                              std::string* out_err = nullptr) const;

    const bf16_t* tensor_bf16(std::string_view name) const noexcept {
        const auto* e = find_entry(name);
        if (!e || e->dtype != S16_DTYPE_BF16) return nullptr;
        return static_cast<const bf16_t*>(tensor_ptr(*e));
    }

    const float* tensor_f32(std::string_view name) const noexcept {
        const auto* e = find_entry(name);
        if (!e || e->dtype != S16_DTYPE_F32) return nullptr;
        return static_cast<const float*>(tensor_ptr(*e));
    }

    const mxfp4_e2m1x2_t* tensor_mxfp4(std::string_view name) const noexcept {
        const auto* e = find_entry(name);
        if (!e || e->dtype != S16_DTYPE_MXFP4_E2M1X2) return nullptr;
        return static_cast<const mxfp4_e2m1x2_t*>(tensor_ptr(*e));
    }

    /* Decodes UE8M0 block-32 scales into row-major [logical_rows, logical_k_blocks] from ANY of:
     *   - S16_DTYPE_UE8M0 (raw row-major)
     *   - S16_DTYPE_UE8M0_SFATOM (pre-swizzled SfAtom32x4)
     *   - S16_DTYPE_SCALE_HYBRID (lossless 1b/2b/raw row stream, row-major or SfAtom32x4)
     *   - S16_TENSOR_FLAG_INLINE_W2_DESC (per-row 32-bit InlineW2ScaleDesc array if stored) */
    bool decode_scales_row_major(
        const S16TensorEntry& scale_entry,
        uint64_t logical_rows,
        uint64_t logical_k_blocks,
        std::vector<ue8m0_t>& out_scales) const;

    const void* slab_base() const noexcept { return slab_ptr_; }
    size_t      slab_bytes() const noexcept { return slab_bytes_; }
    uint64_t    windows_streamed() const noexcept { return windows_streamed_; }

    /* Adopts a pre-allocated and populated payload slab (e.g., streamed directly from
     * read-only SafeTensors into cuMemCreate(DEVICE) / cudaMalloc) without temporary files. */
    void adopt_loaded_slab(
        const S16PackHeader& hdr,
        std::vector<S16TensorEntry>&& entries,
        void* slab_ptr,
        size_t slab_bytes,
        const SlabAllocatorHooks& hooks,
        uint64_t windows_streamed = 0ULL)
    {
        close();
        header_           = hdr;
        entries_          = std::move(entries);
        slab_ptr_         = slab_ptr;
        slab_bytes_       = slab_bytes;
        hooks_            = hooks;
        windows_streamed_ = windows_streamed;
        name_to_idx_.clear();
        name_to_idx_.reserve(entries_.size());
        for (size_t i = 0u; i < entries_.size(); ++i) {
            size_t nlen = 0u;
            while (nlen < sizeof(entries_[i].name) && entries_[i].name[nlen] != '\0') {
                ++nlen;
            }
            name_to_idx_.emplace(std::string(entries_[i].name, nlen), i);
        }
        loaded_ = true;
    }

private:
    bool                                     loaded_           = false;
    S16PackHeader                            header_{};
    std::vector<S16TensorEntry>              entries_;
    std::unordered_map<std::string, size_t>  name_to_idx_;
    void*                                    slab_ptr_         = nullptr;
    size_t                                   slab_bytes_       = 0u;
    SlabAllocatorHooks                       hooks_{};
    uint64_t                                 windows_streamed_ = 0ULL;
};

/* ============================================================================
 * 4. PackWriter — 64 KiB O_DIRECT & 256 B TMA-Aligned .s16p Builder
 * ============================================================================ */

class PackWriter {
public:
    void reset(
        uint32_t world_size,
        uint32_t rank,
        uint32_t ep_size,
        uint32_t ep_rank,
        uint32_t moe_tp_size,
        uint32_t moe_tp_rank,
        uint32_t num_layers,
        uint32_t hidden_size,
        uint32_t num_experts,
        uint32_t pack_flags);

    bool add_tensor(
        std::string_view name,
        s16_dtype_t dtype,
        s16_section_t section,
        int32_t layer_idx,
        int32_t expert_idx,
        uint32_t ndim,
        const uint64_t shape[4],
        const uint64_t global_shape[2],
        uint32_t tensor_flags,
        const void* data,
        size_t nbytes,
        uint64_t aux_meta = 0ULL);

    void set_checkpoint_sha256(const uint8_t sha[32]) noexcept;

    bool finalize_to_buffer(std::vector<uint8_t>& out_file_bytes, std::string* out_err = nullptr) const;

    bool write_to_file(
        const char* path,
        uint64_t min_free_disk_bytes = S16_SPARK00_FREE_ROOT_GUARD_BYTES,
        std::string* out_err = nullptr) const;

    uint32_t num_tensors() const noexcept { return static_cast<uint32_t>(pending_.size()); }

private:
    struct PendingTensor {
        S16TensorEntry       entry{};
        std::vector<uint8_t> payload;
    };

    S16PackHeader              hdr_{};
    bool                       custom_ckpt_sha_ = false;
    std::vector<PendingTensor> pending_;
};

/* ============================================================================
 * 5. Deterministic Synthetic 1-Rank & 16-Rank .s16p Shard Generator
 *    (Supports mini_golden(), micro_16rank(), EP=16 whole-expert, EP=8xTP=2,
 *     stacked w13, SfAtom32x4, Hybrid 1b/2b UE8M0 scales, DSpark & MoonViT3d!)
 * ============================================================================ */

struct SyntheticPackOptions {
    uint32_t world_size      = 1u;
    uint32_t ep_size         = 1u;  /* e.g. 16 (moe_tp=1) or 8 (moe_tp=2) when world_size=16 */
    uint32_t moe_tp_size     = 1u;
    uint64_t seed            = 42ULL;
    bool     stack_w13       = false; /* Emits experts.{E}.w13.weight_{packed,scale} [2*I_loc, ...] */
    bool     swizzle_sfatom  = false; /* Pre-swizzles UE8M0 scales in SfAtom32x4 */
    bool     hybrid_scales   = false; /* Encodes UE8M0 rows with lossless 1b/2b/raw stream */
    bool     inline_w2_desc  = false; /* Packs InlineW2ScaleDesc into w2 scale aux_meta when <=22 blks */
    bool     include_dspark  = true;
    bool     include_vision  = true;
    uint64_t min_free_disk_bytes = 0ULL; /* Set to S16_SPARK00_FREE_ROOT_GUARD_BYTES for production check */
};

/* Canonical stacked w13 tensor name helper when S16_PACK_FLAG_W13_STACKED is enabled */
inline std::string k31_stacked_w13_name(int32_t layer_idx, int32_t expert_idx, bool is_scale) {
    char buf[S16_PACK_NAME_CAP]{};
    std::snprintf(
        buf, sizeof(buf),
        "language_model.model.layers.%d.block_sparse_moe.experts.%d.w13.weight_%s",
        static_cast<int>(layer_idx),
        static_cast<int>(expert_idx),
        is_scale ? "scale" : "packed");
    return std::string(buf);
}

bool build_synthetic_rank_pack_bytes(
    const S16ModelConfig& cfg,
    uint32_t rank,
    const SyntheticPackOptions& opts,
    std::vector<uint8_t>& out_pack_bytes,
    std::string* out_err = nullptr);

bool build_synthetic_rank_pack_in_memory(
    const S16ModelConfig& cfg,
    uint32_t rank,
    const SyntheticPackOptions& opts,
    PackVmmLoader& out_loader,
    const PackLoadOptions& load_opts = {},
    std::string* out_err = nullptr);

bool write_synthetic_s16p_shards(
    const S16ModelConfig& cfg,
    const std::string& out_dir,
    const std::string& filename_prefix,
    const SyntheticPackOptions& opts,
    std::vector<std::string>* out_paths = nullptr,
    std::string* out_err = nullptr);

/* ============================================================================
 * 5B. Non-Destructive Read-Only SafeTensors (`part16` + Unsharded + `DSpark`)
 *     Multi-Threaded `O_RDONLY` + `POSIX_FADV_DONTNEED` Streamer & Local Packer
 *
 *     - Zero writes to checkpoint directories; zero mmap; zero page-cache OOM.
 *     - Slices 1/W dense TP shards, stacks routed w1+w3 -> w13, and swizzles
 *       UE8M0 scales into SfAtom32x4 directly into SlabAllocatorHooks
 *       (DeviceWeightSlabAllocator cuMemCreate(DEVICE) / cudaMalloc on GPU).
 * ============================================================================ */

inline constexpr uint64_t kMinFreeDiskForLocalPackBytes = (120ULL << 30); /* >= 120 GiB guard */

struct SafetensorsLoadOptions {
    uint32_t        worker_threads        = 0u;    /* 0 = auto (up to 16 threads) */
    bool            stack_w13             = true;  /* Stack routed w1+w3 -> w13 [2*I_loc, H_lat/2] */
    bool            swizzle_sfatom        = true;  /* Swizzle UE8M0 scales into SfAtom32x4 */
    bool            compute_tensor_sha256 = false; /* Compute per-tensor SHA-256 while streaming */
    bool            drop_page_cache       = true;  /* posix_fadvise(POSIX_FADV_DONTNEED) every 64 MiB */
    PackLoadOptions pack_opts{};                   /* Carries SlabAllocatorHooks & section_mask */
};

/* Returns true when `path` is an existing SafeTensors directory or `.safetensors` file
 * (and NOT an `.s16p` S16PACK1 binary file). */
bool is_safetensors_path(const char* path) noexcept;

/* Inspects SafeTensors headers (read-only) to validate or auto-adopt pre-sliced EP x MoE-TP
 * geometry (e.g., `part16` `exp-n*-r{rank:02d}.safetensors` with EP=8, MoE-TP=2) BEFORE
 * cluster handshake so StartupAgreement agrees across all ranks. */
bool probe_safetensors_pack_topology(
    const char* path,
    const S16ModelConfig& cfg,
    uint32_t rank,
    uint32_t world_size,
    uint32_t& inout_ep_size,
    uint32_t& inout_moe_tp_size,
    std::string* out_err = nullptr);

/* Streams a `part16` (`dense-n*.safetensors` + `exp-n*-r{rank:02d}.safetensors`) or unsharded
 * SafeTensors checkpoint directory/file (plus optional companion DSpark SafeTensors dir/file)
 * directly into `out_loader`'s configured slab allocator. */
s16_status_t load_safetensors_into_pack_loader(
    const char* main_safetensors_path,
    const char* optional_dspark_safetensors_path,
    const S16ModelConfig& cfg,
    uint32_t rank,
    uint32_t world_size,
    uint32_t ep_size,
    uint32_t moe_tp_size,
    PackVmmLoader& out_loader,
    const SafetensorsLoadOptions& opts = {},
    std::string* out_err = nullptr);

/* Streams ONLY a companion DSpark SafeTensors directory or `model.safetensors` file into
 * `out_loader` (used when main model was loaded from a standalone `.s16p` without DSpark). */
s16_status_t load_dspark_safetensors_into_pack_loader(
    const char* dspark_safetensors_path,
    const S16ModelConfig& cfg,
    uint32_t rank,
    uint32_t world_size,
    PackVmmLoader& out_loader,
    const SafetensorsLoadOptions& opts = {},
    std::string* out_err = nullptr);

/* Unified dual loader: seamlessly loads EITHER a `.s16p` file (`O_DIRECT` double-buffered)
 * OR a read-only SafeTensors directory (`part16` / unsharded + optional `DSpark`) into
 * `out_main_loader` (and `*out_optional_dspark_loader` if separate). */
s16_status_t load_pack_or_safetensors_auto(
    const char* main_path,
    const char* optional_dspark_path,
    const S16ModelConfig& cfg,
    uint32_t rank,
    uint32_t world_size,
    uint32_t ep_size,
    uint32_t moe_tp_size,
    PackVmmLoader& out_main_loader,
    PackVmmLoader* out_optional_dspark_loader,
    const SafetensorsLoadOptions& opts = {},
    std::string* out_err = nullptr);

/* Optional offline/cold-boot materializer (`s16-pack-local`): streams read-only `part16` +
 * `DSpark` SafeTensors into a 64 KiB-aligned `.s16p` shard on nodes with >= 120 GiB free disk,
 * using < 512 MiB host RAM and atomic `.tmp -> .s16p` rename. */
s16_status_t materialize_rank_s16p_from_safetensors(
    const char* main_safetensors_path,
    const char* optional_dspark_path,
    const char* out_s16p_path,
    const S16ModelConfig& cfg,
    uint32_t rank,
    uint32_t world_size,
    uint32_t ep_size,
    uint32_t moe_tp_size,
    uint64_t min_free_disk_bytes = kMinFreeDiskForLocalPackBytes,
    uint32_t worker_threads = 0u,
    std::string* out_err = nullptr);

} // namespace s16::pack

namespace s16::cpu_ref {

/* ============================================================================
 * 6. Two-Stage 4-Bit Cauchy-Schwarz Certified LM Head Reference
 *    - Stage 1: Coarse block-32 MXFP4 plane + exact residual L2 norm bound ||r1_v||
 *    - Seeds  : Exact BF16->FP32 evaluation on top Stage-1 rows for tight lower bound
 *    - Stage 2: 4-bit MXFP4 residual plane on Stage-1 survivors + tight bound ||r2_v||
 *    - Exact  : 0-ULP exact BF16->FP32 dot product ONLY on Stage-2 survivors!
 *    Guarantees 0-ULP identical argmax & top-k logits/IDs while pruning 99%+ of vocab!
 * ============================================================================ */

struct CertifiedLmHeadStats {
    uint32_t vocab_rows           = 0u;
    uint32_t stage1_survivors     = 0u;
    uint32_t stage2_survivors     = 0u;
    uint32_t exact_bf16_evals     = 0u;
    float    pruned_fraction      = 0.0f;
};

class CertifiedLmHead4Bit {
public:
    CertifiedLmHead4Bit() = default;

    void build(const bf16_t* lm_head_bf16, uint32_t vocab_rows, uint32_t hidden_size);

    /* Computes exact 0-ULP top-k (token_id, exact_f32_logit) pairs sorted descending by logit
     * (tie-break: smaller token_id). Returns pruning statistics in out_stats if non-null. */
    void query_exact_topk(
        const bf16_t* hidden_bf16,
        uint32_t top_k,
        int32_t* out_token_ids,
        float* out_logits_f32,
        CertifiedLmHeadStats* out_stats = nullptr) const;

    int32_t query_exact_argmax(
        const bf16_t* hidden_bf16,
        float* out_best_logit = nullptr,
        CertifiedLmHeadStats* out_stats = nullptr) const;

    uint32_t vocab_rows() const noexcept { return vocab_rows_; }
    uint32_t hidden_size() const noexcept { return hidden_size_; }

private:
    const bf16_t*               lm_head_bf16_   = nullptr;
    uint32_t                    vocab_rows_     = 0u;
    uint32_t                    hidden_size_    = 0u;
    uint32_t                    k_blocks_       = 0u;
    std::vector<mxfp4_e2m1x2_t> coarse_packed_;  /* [V, K/2] */
    std::vector<ue8m0_t>        coarse_scales_;  /* [V, K/32] */
    std::vector<float>          coarse_res_l2_;  /* [V] upward-guarded ||w - w1||_2 */
    std::vector<mxfp4_e2m1x2_t> resid_packed_;   /* [V, K/2] */
    std::vector<ue8m0_t>        resid_scales_;   /* [V, K/32] */
    std::vector<float>          resid_res_l2_;   /* [V] upward-guarded ||w - w1 - w2||_2 */
};

/* ============================================================================
 * 7. Strongly-Typed Module Weight Views & Complete Sublayer Reference Helpers
 * ============================================================================ */

struct VisionBlockWeightsView {
    const bf16_t* norm0 = nullptr; /* [vt_hidden] */
    const bf16_t* norm1 = nullptr; /* [vt_hidden] */
    const bf16_t* wqkv  = nullptr; /* [3 * vt_qkv_hidden, vt_hidden] */
    const bf16_t* wo    = nullptr; /* [vt_hidden, vt_qkv_hidden] */
    const bf16_t* fc0   = nullptr; /* [vt_inter, vt_hidden] */
    const bf16_t* fc1   = nullptr; /* [vt_hidden, vt_inter] */
};

/* Passed directly as `const void* vision_weights_view` to `moonvit3d_encode_image_ref` */
struct VisionWeightsView {
    const bf16_t*                       patch_proj      = nullptr; /* [vt_hidden, 3, P, P] */
    const bf16_t*                       patch_pos_emb   = nullptr; /* [pos_H, pos_W, vt_hidden] */
    std::vector<VisionBlockWeightsView> blocks;                    /* [vt_num_hidden_layers] */
    const bf16_t*                       final_layernorm = nullptr; /* [vt_hidden] */
    const bf16_t*                       mm_proj_0       = nullptr; /* [4*vt_hidden, 4*vt_hidden] */
    const bf16_t*                       mm_proj_2       = nullptr; /* [hidden_size, 4*vt_hidden] */
    const bf16_t*                       mm_post_norm    = nullptr; /* [hidden_size] */
};

bool bind_vision_weights(
    const pack::PackVmmLoader& loader,
    const S16ModelConfig& cfg,
    VisionWeightsView& out_view,
    std::string* out_err = nullptr);

struct DSparkLayerWeightsView {
    const bf16_t* input_layernorm   = nullptr; /* [H] */
    const bf16_t* q_proj            = nullptr; /* [Q_heads * head_dim, H] */
    const bf16_t* k_proj            = nullptr; /* [KV_heads * head_dim, H] */
    const bf16_t* v_proj            = nullptr; /* [KV_heads * head_dim, H] */
    const bf16_t* q_norm            = nullptr; /* [head_dim] */
    const bf16_t* k_norm            = nullptr; /* [head_dim] */
    const bf16_t* o_proj            = nullptr; /* [H, Q_heads * head_dim] */
    const bf16_t* post_attn_ln      = nullptr; /* [H] */
    const bf16_t* gate_proj         = nullptr; /* [I_dspark, H] */
    const bf16_t* up_proj           = nullptr; /* [I_dspark, H] */
    const bf16_t* down_proj         = nullptr; /* [H, I_dspark] */
};

struct DSparkWeightsView {
    const bf16_t*                       fc_weight        = nullptr; /* [H, 5 * H] */
    const bf16_t*                       hidden_norm      = nullptr; /* [H] */
    std::vector<DSparkLayerWeightsView> layers;                     /* [dspark_num_layers] */
    const bf16_t*                       final_norm       = nullptr; /* [H] */
    const bf16_t*                       markov_w1        = nullptr; /* [V, markov_rank] */
    const bf16_t*                       markov_w2        = nullptr; /* [V, markov_rank] */
    const bf16_t*                       conf_proj_weight = nullptr; /* [1, H + markov_rank] */
    const bf16_t*                       conf_proj_bias   = nullptr; /* [1] */
};

bool bind_dspark_weights(
    const pack::PackVmmLoader& loader,
    const S16ModelConfig& cfg,
    DSparkWeightsView& out_view,
    bool prefixed = true,
    std::string* out_err = nullptr);

struct DSparkDraftOutput {
    std::vector<int32_t> draft_tokens;    /* [gamma] */
    std::vector<float>   draft_probs;     /* [gamma] */
    std::vector<float>   confidences;     /* [gamma] in (0, 1) */
    std::vector<float>   step0_logits;    /* [vocab_size] */
};

/* Reference 1-rank DSpark 5-layer Qwen3-SWA-2048 GQA + BF16 VanillaMarkov + confidence_head */
void dspark_draft_block_ref(
    const S16ModelConfig& cfg,
    const DSparkWeightsView& dspark_w,
    const bf16_t* shared_embed_tokens, /* [V, H] */
    const bf16_t* shared_lm_head,      /* [V, H] */
    int32_t anchor_token_id,
    int32_t anchor_pos,
    const bf16_t* target_taps_5xH,     /* [5 * H] concatenated AttnResidual mixtures */
    uint32_t gamma_steps,
    DSparkDraftOutput& out_draft);

/* Layer 0 Dense SiTU MLP Reference */
void dense_situ_mlp_forward_ref(
    const bf16_t* h_in,       /* [T, H] */
    const bf16_t* gate_proj,  /* [I, H] */
    const bf16_t* up_proj,    /* [I, H] */
    const bf16_t* down_proj,  /* [H, I] */
    bf16_t* out_ffn_bf16,     /* [T, H] */
    uint32_t num_tokens,
    uint32_t hidden_size,
    uint32_t intermediate_size,
    float situ_beta = S16_K31_SITU_BETA,
    float situ_linear_beta = S16_K31_SITU_LINEAR_BETA) noexcept;

struct RoutedExpertWeightsView {
    const mxfp4_e2m1x2_t* w1_packed = nullptr; /* [I_moe, H_lat / 2] */
    const ue8m0_t*        w1_scales = nullptr; /* [I_moe, H_lat / 32] row-major */
    const mxfp4_e2m1x2_t* w3_packed = nullptr; /* [I_moe, H_lat / 2] */
    const ue8m0_t*        w3_scales = nullptr; /* [I_moe, H_lat / 32] row-major */
    const mxfp4_e2m1x2_t* w2_packed = nullptr; /* [H_lat, I_moe / 2] */
    const ue8m0_t*        w2_scales = nullptr; /* [H_lat, I_moe / 32] row-major */
};

/* Layers 1..92 Latent MoE Reference (7168->3584 down -> noaux_tc router -> MXFP8xMXFP4 routed
 * accumulated in canonical ascending expert-ID FP32 order -> RMSNorm(3584) -> 3584->7168 up
 * + 2 shared BF16 experts) */
void latent_moe_forward_ref(
    const bf16_t* h_in,                           /* [T, H] */
    const bf16_t* gate_weight,                    /* [E, H] */
    const float* e_score_corr_bias,               /* [E] */
    const bf16_t* routed_down_proj,               /* [H_lat, H] */
    const bf16_t* routed_norm_weight,             /* [H_lat] */
    const bf16_t* routed_up_proj,                 /* [H, H_lat] */
    const RoutedExpertWeightsView* experts,       /* [E] */
    const bf16_t* shared_gate_proj,               /* [I_sh, H] */
    const bf16_t* shared_up_proj,                 /* [I_sh, H] */
    const bf16_t* shared_down_proj,               /* [H, I_sh] */
    bf16_t* out_ffn_bf16,                         /* [T, H] */
    uint32_t num_tokens,
    const S16ModelConfig& cfg,
    RouterTopKSelection* out_selections = nullptr /* optional [T] */) noexcept;

struct KdaLayerWeightsView {
    const bf16_t* q_proj   = nullptr; /* [P, H] */
    const bf16_t* k_proj   = nullptr; /* [P, H] */
    const bf16_t* v_proj   = nullptr; /* [P, H] */
    const float*  q_conv1d = nullptr; /* [P, 4] */
    const float*  k_conv1d = nullptr; /* [P, 4] */
    const float*  v_conv1d = nullptr; /* [P, 4] */
    const bf16_t* f_a_proj = nullptr; /* [R_f, H] */
    const bf16_t* f_b_proj = nullptr; /* [P, R_f] */
    const bf16_t* b_proj   = nullptr; /* [N_h, H] */
    const float*  a_log    = nullptr; /* [N_h] */
    const float*  dt_bias  = nullptr; /* [P] */
    const bf16_t* o_norm_bf16 = nullptr; /* [D] if stored BF16 */
    const float*  o_norm_f32  = nullptr; /* [D] if stored F32 */
    const bf16_t* g_proj   = nullptr; /* [P, H] */
    const bf16_t* o_proj   = nullptr; /* [H, P] */
};

/* Full KDA Attention Layer Reference (supports both chunkwise WY prefill & tree-verify + delta replay) */
void kda_layer_forward_ref(
    const bf16_t* h_in,                /* [T, H] */
    const KdaLayerWeightsView& w,
    const int16_t* tree_parent_idx,    /* nullptr for linear prefill, else [T] parent_idx */
    bool use_chunkwise_wy,             /* true -> kda_chunkwise_wy_prefill_f32; false -> recurrent */
    bool commit_linear_state_inplace,  /* true -> updates inout_ssm & inout_conv_hist for linear steps */
    float* inout_ssm_state,            /* [N_h, D, D] FP32 */
    bf16_t* inout_conv_hist_qkv,       /* [3 (q,k,v), 3 (hist), P] BF16 */
    bf16_t* out_attn_bf16,             /* [T, H] */
    uint32_t num_tokens,
    const S16ModelConfig& cfg,
    float* out_tree_k_hat = nullptr,   /* optional [T, N_h, D] for Delta-Log Replay */
    float* out_tree_v     = nullptr,   /* optional [T, N_h, D] */
    float* out_tree_g     = nullptr,   /* optional [T, N_h, D] */
    float* out_tree_beta  = nullptr,   /* optional [T, N_h] */
    bf16_t* out_tree_raw_qkv = nullptr /* optional [T, 3, P] */);

/* ============================================================================
 * 8. Full Unsharded 1-Rank Golden Oracle Model Runner (`CpuRefModelRunner`)
 * ============================================================================ */

class CpuRefModelRunner {
public:
    CpuRefModelRunner() = default;

    bool init(
        const S16ModelConfig& cfg,
        const pack::PackVmmLoader* main_pack,
        const pack::PackVmmLoader* optional_dspark_pack = nullptr,
        const pack::PackVmmLoader* optional_vision_pack = nullptr,
        std::string* out_err = nullptr);

    void reset_state(uint32_t max_seq_cap = 4096u);

    /* Runs full N-layer forward pass on contiguous tokens (prefill or decode),
     * capturing layer probes and DSpark taps, and returning final logits [num_tokens, vocab_size]. */
    bool forward_tokens(
        const int32_t* token_ids,
        uint32_t num_tokens,
        bool use_chunkwise_wy_kda,
        std::vector<float>& out_logits_f32,
        const bf16_t* media_visual_embeds = nullptr,
        uint32_t num_media_embeds = 0u,
        std::string* out_err = nullptr);

    /* Runs speculative tree forward + verify_speculative_tree_ref + Delta-Log Replay KDA commit! */
    bool forward_and_verify_tree(
        const WireTreeCmd& tree_cmd,
        TreeVerifyOutcome& out_outcome,
        std::vector<float>* out_all_tree_logits = nullptr,
        std::string* out_err = nullptr);

    /* Queries layer/final parity probes matching s16_parity_probe_t (S16_PROBE_*) */
    s16_status_t query_parity_probe(s16_parity_probe_t& inout_probe) const;

    /* Generates DSpark speculative draft tokens from the latest token's 5 captured AttnResidual taps */
    bool draft_with_dspark(
        int32_t anchor_token_id,
        uint32_t gamma_steps,
        DSparkDraftOutput& out_draft) const;

    /* Encodes an image/video clip via MoonViT3d + PatchMergerMLPV2 */
    bool encode_vision(
        const float* rgb_norm_chw_t,
        uint32_t temporal_frames,
        uint32_t height_px,
        uint32_t width_px,
        std::vector<bf16_t>& out_visual_embeds) const;

    uint32_t seq_len() const noexcept { return seq_len_; }
    const S16ModelConfig& config() const noexcept { return cfg_; }
    const CertifiedLmHead4Bit& certified_lm_head() const noexcept { return cert_lm_head_; }
    const std::vector<bf16_t>& latest_dspark_taps() const noexcept { return latest_taps_5xH_; }

private:
    struct DecodedLayerWeights {
        const bf16_t* input_ln       = nullptr;
        const bf16_t* post_attn_ln   = nullptr;
        const bf16_t* self_res_norm  = nullptr;
        const bf16_t* self_res_proj  = nullptr;
        const bf16_t* mlp_res_norm   = nullptr;
        const bf16_t* mlp_res_proj   = nullptr;

        /* KDA or MLA */
        KdaLayerWeightsView kda{};
        std::vector<float>  kda_o_norm_f32_decoded;

        const bf16_t* mla_q_a_proj   = nullptr;
        const bf16_t* mla_q_a_ln     = nullptr;
        const bf16_t* mla_q_b_proj   = nullptr;
        const bf16_t* mla_kv_a_proj  = nullptr;
        const bf16_t* mla_kv_a_ln    = nullptr;
        const bf16_t* mla_kv_b_proj  = nullptr;
        const bf16_t* mla_g_proj     = nullptr;
        const bf16_t* mla_o_proj     = nullptr;
        const bf16_t* dsa_wq_b       = nullptr;
        const bf16_t* dsa_wk         = nullptr;
        const bf16_t* dsa_w_proj     = nullptr;
        std::vector<float> dsa_k_norm_gamma;
        std::vector<float> dsa_k_norm_beta;

        /* Dense MLP or Latent MoE */
        const bf16_t* dense_gate     = nullptr;
        const bf16_t* dense_up       = nullptr;
        const bf16_t* dense_down     = nullptr;

        const bf16_t* moe_gate_w     = nullptr;
        const float*  moe_corr_bias  = nullptr;
        const bf16_t* moe_down_proj  = nullptr;
        const bf16_t* moe_norm_w     = nullptr;
        const bf16_t* moe_up_proj    = nullptr;
        const bf16_t* moe_sh_gate    = nullptr;
        const bf16_t* moe_sh_up      = nullptr;
        const bf16_t* moe_sh_down    = nullptr;

        std::vector<RoutedExpertWeightsView>        experts;
        std::vector<std::vector<mxfp4_e2m1x2_t>>    unstacked_w1_bufs;
        std::vector<std::vector<mxfp4_e2m1x2_t>>    unstacked_w3_bufs;
        std::vector<std::vector<ue8m0_t>>           decoded_w1_scales;
        std::vector<std::vector<ue8m0_t>>           decoded_w3_scales;
        std::vector<std::vector<ue8m0_t>>           decoded_w2_scales;
    };

    bool                         initialized_     = false;
    S16ModelConfig               cfg_{};
    const bf16_t*                embed_tokens_    = nullptr;
    const bf16_t*                out_res_norm_    = nullptr;
    const bf16_t*                out_res_proj_    = nullptr;
    const bf16_t*                final_norm_      = nullptr;
    const bf16_t*                lm_head_         = nullptr;
    CertifiedLmHead4Bit          cert_lm_head_;
    std::vector<DecodedLayerWeights> layers_;

    bool                         has_dspark_view_ = false;
    DSparkWeightsView            dspark_view_{};
    bool                         has_vision_view_ = false;
    VisionWeightsView            vision_view_{};

    /* Per-sequence KV & KDA state */
    uint32_t                     seq_len_         = 0u;
    uint32_t                     max_seq_cap_     = 4096u;
    std::vector<std::vector<float>>               kda_ssm_;        /* [num_kda_layers][N_h * D * D] */
    std::vector<std::vector<bf16_t>>              kda_conv_hist_;  /* [num_kda_layers][3 * 3 * P] */
    std::vector<std::vector<MlaFp8TokenEntry>>    mla_kv_;         /* [num_mla_layers][max_seq_cap] */
    std::vector<std::vector<DsaIndexKTokenEntry>> dsa_index_k_;    /* [num_mla_layers][max_seq_cap] */

    /* Last step probes */
    uint32_t                                      last_step_tokens_ = 0u;
    std::vector<float>                            last_logits_;     /* [T * V] */
    std::vector<std::vector<bf16_t>>              probe_attn_out_;  /* [L][T * H] */
    std::vector<std::vector<bf16_t>>              probe_ffn_out_;   /* [L][T * H] */
    std::vector<std::vector<bf16_t>>              probe_attnres_m_; /* [L + 1][T * H] */
    std::vector<uint32_t>                         probe_nvb_;       /* [L + 1] */
    std::vector<std::vector<int32_t>>             probe_dsa_topk_;  /* [L][T * index_topk] */
    std::vector<bf16_t>                           latest_taps_5xH_; /* [5 * H] */
};

} // namespace s16::cpu_ref

#endif /* S16_PACK_LOADER_HPP_ */
