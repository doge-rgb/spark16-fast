#ifndef S16_GPU_ENGINE_CUH_
#define S16_GPU_ENGINE_CUH_

#include <array>
#include <cstddef>
#include <cstdint>
#include <string>
#include <vector>

#include "s16_config.h"
#include "s16_ctrl_wire.hpp"
#include "s16_fast.h"
#include "s16_kv_state.hpp"
#include "s16_pack_loader.hpp"
#include "s16_rdma.hpp"
#include "s16_spec_planner.hpp"
#include "s16_topo.hpp"
#include "s16_types.hpp"

namespace s16::gpu_engine {

/* ============================================================================
 * 1. Pure-C++20 Host/CUDA Bridge (`GpuBackendVtable`)
 *
 * Allows pure-C++20 `src/engine/` translation units to invoke the native
 * GB10 `sm_121a` CUDA execution engine (`src/cuda_runtime/s16_gpu_model_runner.cu`)
 * when linked into `libs16_fast.so`, while keeping `libs16_cpu.{dylib,so}` 100%
 * standalone with zero undefined CUDA symbols.
 * ============================================================================ */

struct GpuRunnerHandle;

/* Per-tree sampling & grammar payload broadcast alongside `WireTreeCmd` in `CMD_TREE_VERIFY`
 * when 16-way vocab-sharded GPU verification is active (`0` full-vocab AllGathers!). */
struct GpuVerifyTreeSamplingMeta {
    int32_t  top_k             = -1;
    float    presence_penalty  = 0.0f;
    float    frequency_penalty = 0.0f;
    uint32_t has_grammar       = 0u;
    uint8_t  return_logprobs   = 0u;
    /* Sparse non-zero committed generated token counts `(tok_id, count)` when penalties != 0 */
    std::vector<std::pair<int32_t, uint32_t>> sparse_gen_counts;
    /* Per-node `EngineDeferredGrammarState` flags & global bitmasks `[num_nodes * ceil(V/32)]` */
    std::vector<uint8_t>                      node_grammar_armed;
    std::vector<uint8_t>                      node_grammar_any_allowed;
    std::vector<uint32_t>                     global_grammar_bits;
};

struct GpuVerifiedTreeResult {
    uint16_t             accepted_leaf_idx  = 0u;
    uint16_t             committed_count    = 1u;
    uint32_t             accepted_path_mask = 1u;
    int32_t              bonus_token_id     = 0;
    /* Exact target log-probs `log p_raw(emit_t | prefix)` for each node `0..num_nodes-1`
     * evaluated along the accepted path + bonus token (`<= 32` floats). */
    std::array<float, kMaxWireTreeNodes> emitted_token_logprobs{};
};

struct GpuBackendVtable {
    // Private GPU ABI v4 requires checked slot resets.
    // Reject an older dynamically loaded backend before calling it.
    static constexpr uint32_t kAbiMagic = 0x53313604u;
    uint32_t abi_magic = kAbiMagic;

    /* Coherent HOST_NUMA Direct-MR slab for 4-HCA ConnectX-7 ibv_reg_mr + sm_121a zero-copy */
    void* (*alloc_coherent_direct_mr_slab)(
        const DirectSlabLayout& layout,
        uint32_t world_size,
        uint32_t my_rank,
        int device_ordinal,
        void** out_alloc_handle) = nullptr;

    void (*free_coherent_direct_mr_slab)(void* alloc_handle) noexcept = nullptr;

    /* Creates GPU runner & streams `.s16p` OR read-only `part16`+`DSpark` SafeTensors directly
     * into `cuMemCreate(DEVICE)` / `cudaMalloc` (enforcing MemAvailable UMA safety floor). */
    s16_status_t (*create_runner_and_load_weights)(
        const s16_init_cfg_t& init_cfg,
        const S16ModelConfig& model_cfg,
        uint64_t* out_pack_digest,
        uint16_t& out_startup_flags,
        GpuRunnerHandle** out_runner,
        std::string* out_err) = nullptr;

    /* Binds initialized `S16Fabric` + coherent `HOST_NUMA` slab and allocates GPU `OwnerCache`
     * paged MLA/DSA KV pools, 69-layer FP32 KDA SSM/conv state, Delta-Log, & Radix snapshots.
     * Returns the agreed prefill limit and the in-memory EP and MoE TP sizes. */
    s16_status_t (*bind_fabric_and_alloc_state)(
        GpuRunnerHandle* runner,
        const S16ClusterTopology& topo,
        S16Fabric* fabric,
        void* coherent_slab,
        const DirectSlabLayout& slab_layout,
        uint16_t startup_flags,
        s16_init_cfg_t& effective_cfg,
        std::string* out_err) = nullptr;

    void (*destroy_runner)(GpuRunnerHandle* runner) noexcept = nullptr;

    /* Slot lifecycle, page-table COW sync, 69-layer Delta-Log commit, Radix KDA snapshots, Vision */
    bool (*reset_slot)(GpuRunnerHandle* runner, uint32_t slot) = nullptr;

    bool (*sync_slot_pages_and_cow)(
        GpuRunnerHandle* runner,
        uint32_t slot,
        const uint32_t* host_page_table,
        uint32_t num_pages,
        uint32_t highest_allocated_pid,
        int32_t cow_src_pid,
        int32_t cow_dst_pid) = nullptr;

    bool (*update_slot_seq_len)(
        GpuRunnerHandle* runner,
        uint32_t slot,
        uint32_t new_seq_len) = nullptr;

    bool (*commit_tree_batch)(
        GpuRunnerHandle* runner,
        const engine::PendingTruncateBundle* items,
        uint32_t count) = nullptr;

    bool (*capture_kda_snapshot)(
        GpuRunnerHandle* runner,
        uint64_t& inout_rdma_seq,
        uint32_t slot,
        uint32_t snap_id) = nullptr;

    bool (*restore_kda_snapshot)(
        GpuRunnerHandle* runner,
        uint32_t slot,
        uint32_t snap_id) = nullptr;

    bool (*encode_vision_into_slot)(
        GpuRunnerHandle* runner,
        uint32_t slot,
        const s16_image_ref_t* imgs,
        uint32_t num_imgs) = nullptr;

    /* Full 93-layer native sm_121a forward pass (`compute_stream` + overlapped `shared_stream`) */
    bool (*execute_forward)(
        GpuRunnerHandle* runner,
        uint64_t& inout_rdma_seq,
        const WireRowMeta* rows,
        uint32_t num_rows,
        bool sp16_ep16_prefill_mode,
        bool need_full_logits,
        bool record_layer_probes,
        bool is_prefill_step,
        engine::StepForwardResult& out_result) = nullptr;

    /* 16-way vocab-sharded GPU stochastic / greedy speculative tree verification (`8 B..64 B/row`) */
    bool (*verify_trees_sharded_gpu)(
        GpuRunnerHandle* runner,
        uint64_t& inout_rdma_seq,
        const WireTreeCmd* trees,
        const GpuVerifyTreeSamplingMeta* metas,
        uint32_t num_trees,
        GpuVerifiedTreeResult* out_results) = nullptr;

    /* 16-way sharded GPU 5-layer Qwen3-SWA-2048 DSpark + VanillaMarkov(512) + confidence_head */
    bool (*run_dspark_draft_gpu)(
        GpuRunnerHandle* runner,
        uint64_t& inout_rdma_seq,
        const WireDsparkDraft* drafts,
        uint32_t num_drafts,
        std::vector<DraftCandidateBranch>* branches) = nullptr;

    /* Reads GPU KDA SSM state (`token_pos == -2` for verify leaf or committed slot state) for probes */
    bool (*read_kda_ssm_probe)(
        GpuRunnerHandle* runner,
        uint32_t slot,
        int32_t token_pos,
        int32_t leaf_idx,
        std::vector<float>& out_ssm_f32) = nullptr;

    /* Queries total GPU device + VMM bytes currently allocated by this runner */
    uint64_t (*allocated_device_bytes)(const GpuRunnerHandle* runner) noexcept = nullptr;

    /* Queries last forward step split between GPU stream compute and RDMA collectives (us) */
    void (*query_step_timing_us)(
        const GpuRunnerHandle* runner,
        float& out_gpu_compute_us,
        float& out_rdma_coll_us) noexcept = nullptr;
};

/* Thread-safe vtable registry & per-engine GPU runner attachment (defined in engine_c_api.cpp) */
void register_gpu_backend_vtable(const GpuBackendVtable* vtable) noexcept;
const GpuBackendVtable* query_gpu_backend_vtable() noexcept;

void bind_engine_gpu_runner(
    const s16_engine_s* eng,
    GpuRunnerHandle* runner,
    void* direct_mr_alloc_handle) noexcept;

GpuRunnerHandle* lookup_engine_gpu_runner(const s16_engine_s* eng) noexcept;
void* lookup_engine_direct_mr_handle(const s16_engine_s* eng) noexcept;
void unbind_engine_gpu_runner(const s16_engine_s* eng) noexcept;

inline constexpr uint16_t kStepFlagGpuShardedVerify = (1u << 6);

/* Live Linux `/proc/meminfo` MemAvailable & `/sys/class/thermal/` `acpitz` VRM + GPU sensor readers */
uint64_t query_host_mem_available_bytes_c(uint64_t* sample_ms = nullptr) noexcept;
bool poll_local_thermal_sensors_c(float& out_vrm_acpitz_c, float& out_gpu_temp_c) noexcept;

/* Lightweight host KV/KDA page-table + COW metadata helpers for native GPU execution */
void init_kv_kda_metadata_only_for_gpu(
    engine::DistributedKvKdaStore& store,
    const S16ModelConfig& cfg,
    const S16ClusterTopology& topo,
    uint32_t my_rank,
    uint32_t world_size,
    uint32_t max_slots,
    uint32_t kv_pool_tokens);

bool ensure_slot_pages_for_pos_ex(
    engine::DistributedKvKdaStore& store,
    uint32_t slot,
    uint32_t max_pos,
    int32_t& out_cow_src_pid,
    int32_t& out_cow_dst_pid);

void refresh_cluster_thermal_state(
    s16_engine_s* eng,
    bool reduce_across_fabric) noexcept;

bool cluster_bcast_tree_verify_gpu(
    s16_engine_s* eng,
    const WireTreeCmd* trees,
    const GpuVerifyTreeSamplingMeta* metas,
    uint32_t num_trees,
    bool need_full_logits,
    GpuVerifiedTreeResult* out_gpu_results,
    bool& out_used_sharded_gpu);

} // namespace s16::gpu_engine

namespace s16::engine {

// Host-only sampling metadata at the tail of CMD_TREE_VERIFY. Discard the
// complete frame if serialization exceeds the remaining control-slot budget.
bool serialize_gpu_verify_metas(
    const WireTreeCmd* trees, const gpu_engine::GpuVerifyTreeSamplingMeta* metas,
    uint32_t num_trees, uint32_t vocab_size, std::vector<uint8_t>& out, size_t budget);
bool deserialize_gpu_verify_metas(
    const uint8_t* payload, size_t cap, size_t& cursor, const WireTreeCmd* trees,
    uint32_t num_trees, uint32_t vocab_size, std::vector<gpu_engine::GpuVerifyTreeSamplingMeta>& out);

} // namespace s16::engine

extern "C" const s16::gpu_engine::GpuBackendVtable* s16_get_cuda_gpu_backend_vtable(void);

/* ============================================================================
 * 2. CUDA Runtime Wrappers & Backend Allocator / Segmented Graph Declarations
 *    Active under real `nvcc` (`__CUDACC__`) AND host `S16_HOST_CUDA_SYNTAX_CHECK`
 * ============================================================================ */

#include "s16_kernels.cuh"

#if S16_CUDA_DEVICE_COMPILATION

#include <cstring>

namespace s16::gpu_engine {

// Post-W2 stage shared by both graph shapes and the Direct parity harness.
// The projection is updated in place with the combined raw logits.
cudaError_t launch_dspark_markov_top2(
    const DsparkTransition* active, const kernels::DsparkRow* rows, const WireDsparkDraft* drafts,
    const float* base, float* logits, const bf16_t* hidden, const float* mvec,
    const bf16_t* weight, const bf16_t* bias, void* scratch, size_t scratch_bytes,
    DsparkInlineTop2Pkt* packets, uint32_t n, uint32_t vocab_local, uint32_t vocab_offset,
    uint32_t hidden_size, uint32_t markov_rank, cudaStream_t stream);

} // namespace s16::gpu_engine

namespace s16::gpu_engine::rt {

inline cudaError_t memcpy_h2d(void* dst_dev, const void* src_host, size_t nbytes) noexcept {
    if (nbytes == 0u) return cudaSuccess;
#if defined(__CUDACC__) || defined(S16_DIRECT)
    return cudaMemcpy(dst_dev, src_host, nbytes, cudaMemcpyHostToDevice);
#else
    std::memcpy(dst_dev, src_host, nbytes);
    return cudaSuccess;
#endif
}

inline cudaError_t memcpy_d2h(void* dst_host, const void* src_dev, size_t nbytes) noexcept {
    if (nbytes == 0u) return cudaSuccess;
#if defined(__CUDACC__) || defined(S16_DIRECT)
    return cudaMemcpy(dst_host, src_dev, nbytes, cudaMemcpyDeviceToHost);
#else
    std::memcpy(dst_host, src_dev, nbytes);
    return cudaSuccess;
#endif
}

inline cudaError_t memcpy_d2d(void* dst_dev, const void* src_dev, size_t nbytes) noexcept {
    if (nbytes == 0u) return cudaSuccess;
#if defined(__CUDACC__) || defined(S16_DIRECT)
    return cudaMemcpy(dst_dev, src_dev, nbytes, cudaMemcpyDeviceToDevice);
#else
    std::memcpy(dst_dev, src_dev, nbytes);
    return cudaSuccess;
#endif
}

inline cudaError_t memcpy_h2d_async(
    void* dst_dev,
    const void* src_host,
    size_t nbytes,
    cudaStream_t stream) noexcept
{
    if (nbytes == 0u) return cudaSuccess;
#if defined(__CUDACC__) || defined(S16_DIRECT)
    return cudaMemcpyAsync(dst_dev, src_host, nbytes, cudaMemcpyHostToDevice, stream);
#else
    (void)stream;
    std::memcpy(dst_dev, src_host, nbytes);
    return cudaSuccess;
#endif
}

inline cudaError_t memcpy_d2h_async(
    void* dst_host,
    const void* src_dev,
    size_t nbytes,
    cudaStream_t stream) noexcept
{
    if (nbytes == 0u) return cudaSuccess;
#if defined(__CUDACC__) || defined(S16_DIRECT)
    return cudaMemcpyAsync(dst_host, src_dev, nbytes, cudaMemcpyDeviceToHost, stream);
#else
    (void)stream;
    std::memcpy(dst_host, src_dev, nbytes);
    return cudaSuccess;
#endif
}

inline cudaError_t memcpy_d2d_async(
    void* dst_dev,
    const void* src_dev,
    size_t nbytes,
    cudaStream_t stream) noexcept
{
    if (nbytes == 0u) return cudaSuccess;
#if defined(__CUDACC__) || defined(S16_DIRECT)
    return cudaMemcpyAsync(dst_dev, src_dev, nbytes, cudaMemcpyDeviceToDevice, stream);
#else
    (void)stream;
    std::memcpy(dst_dev, src_dev, nbytes);
    return cudaSuccess;
#endif
}

inline cudaError_t stream_sync(cudaStream_t stream) noexcept {
#if defined(__CUDACC__) || defined(S16_DIRECT)
    return cudaStreamSynchronize(stream);
#else
    (void)stream;
    return cudaSuccess;
#endif
}

inline cudaError_t device_sync() noexcept {
#if defined(__CUDACC__) || defined(S16_DIRECT)
    return cudaDeviceSynchronize();
#else
    return cudaSuccess;
#endif
}

} // namespace s16::gpu_engine::rt

namespace s16::cuda_runtime {

uint64_t query_linux_mem_available_bytes() noexcept;
bool verify_uma_allocation_headroom(size_t requested_bytes, uint64_t floor_bytes) noexcept;

// Only bounded runtime graph allocations can use the lower trip-guard floor.
struct RuntimeGraphUmaFloor { uint64_t bytes; };
bool verify_uma_allocation_headroom(size_t requested_bytes, RuntimeGraphUmaFloor floor) noexcept;

class DeviceWeightSlabAllocator {
public:
    DeviceWeightSlabAllocator() = default;
    ~DeviceWeightSlabAllocator() { release(); }

    DeviceWeightSlabAllocator(const DeviceWeightSlabAllocator&) = delete;
    DeviceWeightSlabAllocator& operator=(const DeviceWeightSlabAllocator&) = delete;

    bool allocate(size_t nbytes, int device_ordinal = 0, uint64_t uma_floor = S16_GB10_UMA_SAFE_FLOOR_BYTES);
    void release() noexcept;

    void*  data() const noexcept { return ptr_; }
    size_t size() const noexcept { return size_; }

private:
    void*                        ptr_       = nullptr;
    CUdeviceptr                  vmm_dptr_  = 0ULL;
#ifndef S16_DIRECT
    CUmemGenericAllocationHandle vmm_hdl_{};
#endif
    size_t                       size_      = 0u;
    bool                         using_vmm_ = false;
};

class ElasticOwnerCacheVmmAllocator {
public:
    ElasticOwnerCacheVmmAllocator() = default;
    ~ElasticOwnerCacheVmmAllocator() { shutdown(); }

    ElasticOwnerCacheVmmAllocator(const ElasticOwnerCacheVmmAllocator&) = delete;
    ElasticOwnerCacheVmmAllocator& operator=(const ElasticOwnerCacheVmmAllocator&) = delete;

    bool reserve_constant_va(size_t max_bytes, int device_ordinal = 0);
    bool resize_mapped_bytes(size_t target_bytes, uint64_t uma_floor = S16_GB10_UMA_SAFE_FLOOR_BYTES);
    void shutdown() noexcept;

    void*  base_ptr() const noexcept { return reinterpret_cast<void*>(static_cast<uintptr_t>(base_dptr_)); }
    size_t mapped_bytes() const noexcept { return slabs_.size() * slab_bytes_; }
    size_t reserved_bytes() const noexcept { return reserved_bytes_; }

private:
    int                                       device_ordinal_ = 0;
#ifndef S16_DIRECT
    CUmemAllocationProp                       prop_{};
#endif
    CUdeviceptr                               base_dptr_      = 0ULL;
    size_t                                    slab_bytes_     = kVmmGranularityBytes;
    size_t                                    reserved_bytes_ = 0u;
    std::vector<CUmemGenericAllocationHandle> slabs_;
};

class CoherentHostNumaDirectMrAllocator {
public:
    CoherentHostNumaDirectMrAllocator() = default;
    ~CoherentHostNumaDirectMrAllocator() { release(); }

    CoherentHostNumaDirectMrAllocator(const CoherentHostNumaDirectMrAllocator&) = delete;
    CoherentHostNumaDirectMrAllocator& operator=(const CoherentHostNumaDirectMrAllocator&) = delete;

    bool allocate_and_init(
        const DirectSlabLayout& layout,
        uint32_t world_size,
        uint32_t my_rank,
        int device_ordinal = 0,
        int host_numa_id = 0);

    bool allocate_raw_coherent(size_t nbytes, int device_ordinal = 0, int host_numa_id = 0);
    void release() noexcept;

    void*  base_ptr() const noexcept { return base_ptr_; }
    size_t size() const noexcept { return size_; }

private:
    void*                        base_ptr_  = nullptr;
    CUdeviceptr                  vmm_dptr_  = 0ULL;
#ifndef S16_DIRECT
    CUmemGenericAllocationHandle vmm_hdl_{};
#endif
    size_t                       size_      = 0u;
    bool                         using_vmm_ = false;
};

class S16CudaMultiStreamRuntime {
public:
    S16CudaMultiStreamRuntime() = default;
    ~S16CudaMultiStreamRuntime() { shutdown(); }

    S16CudaMultiStreamRuntime(const S16CudaMultiStreamRuntime&) = delete;
    S16CudaMultiStreamRuntime& operator=(const S16CudaMultiStreamRuntime&) = delete;

    bool init(int device_ordinal = 0);
    bool begin_overlapped_moe_streams() noexcept;
    bool join_overlapped_moe_streams() noexcept;
    bool fork_shared_stream() noexcept;
    bool join_shared_stream() noexcept;

    bool begin_graph_capture(uint32_t active_rows) noexcept;
    bool end_graph_capture() noexcept;
    bool has_captured_bucket(uint32_t active_rows) const noexcept;
    cudaError_t launch_captured_bucket(uint32_t active_rows) noexcept;
    void invalidate_all_graphs() noexcept;

    /* Per-(bucket_idx, segment_idx) segmented CUDA Graph capture/replay between RDMA collectives */
    bool has_captured_segment(int32_t bucket_idx, uint32_t seg_idx) const noexcept;
    bool begin_segment_capture(int32_t bucket_idx, uint32_t seg_idx);
    bool end_segment_capture(int32_t bucket_idx, uint32_t seg_idx, size_t available_bytes,
                             bool complete, RuntimeGraphUmaFloor uma_floor) noexcept;
    size_t segment_bytes() const noexcept { return segment_bytes_; }
    cudaError_t launch_captured_segment(int32_t bucket_idx, uint32_t seg_idx) noexcept;

    void shutdown() noexcept;

    cudaStream_t compute_stream()  const noexcept { return compute_stream_; }
    cudaStream_t shared_stream()   const noexcept { return shared_stream_; }
    cudaStream_t wormhole_stream() const noexcept { return wormhole_stream_; }

private:
    void destroy_bucket(size_t idx) noexcept;

    struct SegmentGraphSlot {
        cudaGraph_t     graph = nullptr;
        cudaGraphExec_t exec  = nullptr;
        size_t          pinned_bytes = 0u;
        bool            valid = false;
    };

    size_t       segment_bytes_   = 0u;
    bool         initialized_     = false;
    int32_t      capturing_idx_   = -1;
    cudaStream_t compute_stream_  = nullptr;
    cudaStream_t shared_stream_   = nullptr;
    cudaStream_t wormhole_stream_ = nullptr;
#ifndef S16_DIRECT
    cudaEvent_t  ev_fork_shared_   = nullptr;
    cudaEvent_t  ev_join_shared_   = nullptr;
    cudaEvent_t  ev_fork_wormhole_ = nullptr;
    cudaEvent_t  ev_join_wormhole_ = nullptr;
#endif

    std::array<cudaGraph_t, sm121::kNumGraphBuckets>                graphs_{};
    std::array<cudaGraphExec_t, sm121::kNumGraphBuckets>            graph_execs_{};
    std::array<bool, sm121::kNumGraphBuckets>                       bucket_valid_{};
    std::array<std::vector<SegmentGraphSlot>, sm121::kNumGraphBuckets> seg_graphs_{};
};

} // namespace s16::cuda_runtime

#endif /* S16_CUDA_DEVICE_COMPILATION */

#endif /* S16_GPU_ENGINE_CUH_ */
