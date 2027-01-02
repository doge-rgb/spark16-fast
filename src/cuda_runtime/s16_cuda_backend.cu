#include "s16_gpu_engine.cuh"

#if S16_CUDA_DEVICE_COMPILATION

#include <dlfcn.h>
#include <algorithm>
#include <cstdio>
#include <cstring>
#include <fstream>
#include <string>
#include <vector>

namespace s16::cuda_runtime {

/* ============================================================================
 * 1. Dynamic CUDA Driver VMM Loader (Zero hard -lcuda link dependency!)
 * ============================================================================ */

#ifndef S16_DIRECT
struct CudaVmmApi {
    using PfnMemCreate      = CUresult (*)(CUmemGenericAllocationHandle*, size_t, const CUmemAllocationProp*, unsigned long long);
    using PfnMemRelease     = CUresult (*)(CUmemGenericAllocationHandle);
    using PfnAddrReserve    = CUresult (*)(CUdeviceptr*, size_t, size_t, CUdeviceptr, unsigned long long);
    using PfnAddrFree       = CUresult (*)(CUdeviceptr, size_t);
    using PfnMemMap         = CUresult (*)(CUdeviceptr, size_t, size_t, CUmemGenericAllocationHandle, unsigned long long);
    using PfnMemUnmap       = CUresult (*)(CUdeviceptr, size_t);
    using PfnMemSetAccess   = CUresult (*)(CUdeviceptr, size_t, const CUmemAccessDesc*, size_t);
    using PfnMemGranularity = CUresult (*)(size_t*, const CUmemAllocationProp*, CUmemAllocationGranularity_flags);

    PfnMemCreate      mem_create      = nullptr;
    PfnMemRelease     mem_release     = nullptr;
    PfnAddrReserve    addr_reserve    = nullptr;
    PfnAddrFree       addr_free       = nullptr;
    PfnMemMap         mem_map         = nullptr;
    PfnMemUnmap       mem_unmap       = nullptr;
    PfnMemSetAccess   mem_set_access  = nullptr;
    PfnMemGranularity mem_granularity = nullptr;
    bool              ready           = false;

    static const CudaVmmApi& instance() noexcept {
        static const CudaVmmApi s_api = []() noexcept {
            CudaVmmApi api{};
            auto resolve = [](const char* sym) noexcept -> void* {
                void* p = nullptr;
                cudaDriverEntryPointQueryResult qres{};
                if (cudaGetDriverEntryPointByVersion(sym, &p, 12000, cudaEnableDefault, &qres) == cudaSuccess && p) {
                    return p;
                }
                return dlsym(RTLD_DEFAULT, sym);
            };
            api.mem_create      = reinterpret_cast<PfnMemCreate>(resolve("cuMemCreate"));
            api.mem_release     = reinterpret_cast<PfnMemRelease>(resolve("cuMemRelease"));
            api.addr_reserve    = reinterpret_cast<PfnAddrReserve>(resolve("cuMemAddressReserve"));
            api.addr_free       = reinterpret_cast<PfnAddrFree>(resolve("cuMemAddressFree"));
            api.mem_map         = reinterpret_cast<PfnMemMap>(resolve("cuMemMap"));
            api.mem_unmap       = reinterpret_cast<PfnMemUnmap>(resolve("cuMemUnmap"));
            api.mem_set_access  = reinterpret_cast<PfnMemSetAccess>(resolve("cuMemSetAccess"));
            api.mem_granularity = reinterpret_cast<PfnMemGranularity>(resolve("cuMemGetAllocationGranularity"));
            api.ready = api.mem_create && api.mem_release && api.addr_reserve &&
                        api.addr_free && api.mem_map && api.mem_unmap &&
                        api.mem_set_access && api.mem_granularity;
            return api;
        }();
        return s_api;
    }
};
#endif

/* ============================================================================
 * 2. GB10 LPDDR5x UMA Safety Floor Guard (/proc/meminfo MemAvailable > 10 GiB)
 * ============================================================================ */

uint64_t query_linux_mem_available_bytes() noexcept {
    std::ifstream ifs("/proc/meminfo");
    if (!ifs.is_open()) return 0ULL;
    std::string key;
    uint64_t val_kib = 0ULL;
    std::string unit;
    while (ifs >> key >> val_kib) {
        std::getline(ifs, unit);
        if (key == "MemAvailable:") {
            return val_kib * 1024ULL;
        }
    }
    return 0ULL;
}

static bool has_uma_headroom(size_t requested_bytes, uint64_t floor_bytes) noexcept {
    const uint64_t avail = query_linux_mem_available_bytes();
    return avail > floor_bytes && requested_bytes < avail - floor_bytes;
}

bool verify_uma_allocation_headroom(size_t requested_bytes, uint64_t floor_bytes) noexcept {
    return has_uma_headroom(requested_bytes, std::max<uint64_t>(floor_bytes, S16_GB10_UMA_SAFE_FLOOR_BYTES));
}

bool verify_uma_allocation_headroom(size_t requested_bytes, RuntimeGraphUmaFloor floor) noexcept {
    return has_uma_headroom(requested_bytes, floor.bytes);
}

/* ============================================================================
 * 3. L2-Cached Device Weight Allocator: cuMemCreate(DEVICE) / cudaMalloc
 * ============================================================================ */

bool DeviceWeightSlabAllocator::allocate(
    size_t nbytes,
    int device_ordinal,
    uint64_t uma_floor)
{
    release();
    if (nbytes == 0u) return true;
    if (!verify_uma_allocation_headroom(nbytes, uma_floor)) {
        return false;
    }
    (void)cudaSetDevice(device_ordinal);

#ifndef S16_DIRECT
    const auto& vmm = CudaVmmApi::instance();
    if (vmm.ready) {
        CUmemAllocationProp prop{};
        prop.type          = CU_MEM_ALLOCATION_TYPE_PINNED;
        prop.location.type = CU_MEM_LOCATION_TYPE_DEVICE;
        prop.location.id   = device_ordinal;

        size_t gran = kVmmGranularityBytes;
        if (vmm.mem_granularity(&gran, &prop, CU_MEM_ALLOC_GRANULARITY_MINIMUM) == CUDA_SUCCESS && gran > 0u) {
            const size_t aligned = ((nbytes + gran - 1u) / gran) * gran;
            if (verify_uma_allocation_headroom(aligned, uma_floor)) {
                CUdeviceptr dptr = 0ULL;
                CUmemGenericAllocationHandle hdl{};
                if (vmm.addr_reserve(&dptr, aligned, gran, 0ULL, 0ULL) == CUDA_SUCCESS) {
                    if (vmm.mem_create(&hdl, aligned, &prop, 0ULL) == CUDA_SUCCESS) {
                        if (vmm.mem_map(dptr, aligned, 0u, hdl, 0ULL) == CUDA_SUCCESS) {
                            CUmemAccessDesc acc{};
                            acc.location = prop.location;
                            acc.flags    = CU_MEM_ACCESS_FLAGS_PROT_READWRITE;
                            if (vmm.mem_set_access(dptr, aligned, &acc, 1u) == CUDA_SUCCESS) {
                                ptr_       = reinterpret_cast<void*>(static_cast<uintptr_t>(dptr));
                                vmm_dptr_  = dptr;
                                vmm_hdl_   = hdl;
                                size_      = aligned;
                                using_vmm_ = true;
                                return true;
                            }
                            (void)vmm.mem_unmap(dptr, aligned);
                        }
                        (void)vmm.mem_release(hdl);
                    }
                    (void)vmm.addr_free(dptr, aligned);
                }
            }
        }
    }
#endif

    void* p = nullptr;
    if (cudaMalloc(&p, nbytes) != cudaSuccess || !p) {
        return false;
    }
    ptr_       = p;
    size_      = nbytes;
    using_vmm_ = false;
    return true;
}

void DeviceWeightSlabAllocator::release() noexcept {
    if (!ptr_) return;
#ifndef S16_DIRECT
    if (using_vmm_) {
        const auto& vmm = CudaVmmApi::instance();
        (void)vmm.mem_unmap(vmm_dptr_, size_);
        (void)vmm.mem_release(vmm_hdl_);
        (void)vmm.addr_free(vmm_dptr_, size_);
    } else
#endif
    {
        (void)cudaFree(ptr_);
    }
    ptr_       = nullptr;
    vmm_dptr_  = 0ULL;
    size_      = 0u;
    using_vmm_ = false;
}

/* ============================================================================
 * 4. Constant-Base-VA Elastic 2 MiB VMM OwnerCache KV Allocator
 * ============================================================================ */

bool ElasticOwnerCacheVmmAllocator::reserve_constant_va(size_t max_bytes, int device_ordinal) {
    shutdown();
    if (max_bytes == 0u) return false;
    device_ordinal_ = device_ordinal;
    (void)cudaSetDevice(device_ordinal_);

#ifdef S16_DIRECT
    if (max_bytes > SIZE_MAX - (slab_bytes_ - 1u)) return false;
    reserved_bytes_ = ((max_bytes + slab_bytes_ - 1u) / slab_bytes_) * slab_bytes_;
    if (direct::reserve_va(&base_dptr_, reserved_bytes_) != cudaSuccess) {
        reserved_bytes_ = 0u;
        return false;
    }
#else
    const auto& vmm = CudaVmmApi::instance();
    if (!vmm.ready) return false;

    prop_               = CUmemAllocationProp{};
    prop_.type          = CU_MEM_ALLOCATION_TYPE_PINNED;
    prop_.location.type = CU_MEM_LOCATION_TYPE_DEVICE;
    prop_.location.id   = device_ordinal_;

    size_t min_gran = kVmmGranularityBytes;
    if (vmm.mem_granularity(&min_gran, &prop_, CU_MEM_ALLOC_GRANULARITY_MINIMUM) != CUDA_SUCCESS || min_gran == 0u) {
        return false;
    }
    slab_bytes_ = std::max<size_t>(
        kVmmGranularityBytes,
        ((kVmmGranularityBytes + min_gran - 1u) / min_gran) * min_gran);
    reserved_bytes_ = ((max_bytes + slab_bytes_ - 1u) / slab_bytes_) * slab_bytes_;

    if (vmm.addr_reserve(&base_dptr_, reserved_bytes_, slab_bytes_, 0ULL, 0ULL) != CUDA_SUCCESS) {
        reserved_bytes_ = 0u;
        return false;
    }
#endif
    return true;
}

bool ElasticOwnerCacheVmmAllocator::resize_mapped_bytes(size_t target_bytes, uint64_t uma_floor) {
    if (reserved_bytes_ == 0u || target_bytes > reserved_bytes_) return false;
    const size_t target_slabs = (target_bytes + slab_bytes_ - 1u) / slab_bytes_;
#ifdef S16_DIRECT
    // Keep all captured addresses stable as the physical KV pool grows.
    while (slabs_.size() < target_slabs) {
        const auto va = base_dptr_ + slabs_.size() * slab_bytes_;
        if (!verify_uma_allocation_headroom(slab_bytes_, uma_floor) ||
            direct::map_slab(va, slab_bytes_) != cudaSuccess) return false;
        slabs_.push_back(va);
    }
    while (slabs_.size() > target_slabs) {
        if (direct::unmap_slab(slabs_.back(), slab_bytes_) != cudaSuccess) return false;
        slabs_.pop_back();
    }
#else
    const auto& vmm = CudaVmmApi::instance();

    while (slabs_.size() < target_slabs) {
        if (!verify_uma_allocation_headroom(slab_bytes_, uma_floor)) {
            return false;
        }
        CUmemGenericAllocationHandle hdl{};
        if (vmm.mem_create(&hdl, slab_bytes_, &prop_, 0ULL) != CUDA_SUCCESS) {
            return false;
        }
        const CUdeviceptr off_ptr = base_dptr_ + static_cast<CUdeviceptr>(slabs_.size() * slab_bytes_);
        if (vmm.mem_map(off_ptr, slab_bytes_, 0u, hdl, 0ULL) != CUDA_SUCCESS) {
            (void)vmm.mem_release(hdl);
            return false;
        }
        CUmemAccessDesc acc{};
        acc.location = prop_.location;
        acc.flags    = CU_MEM_ACCESS_FLAGS_PROT_READWRITE;
        if (vmm.mem_set_access(off_ptr, slab_bytes_, &acc, 1u) != CUDA_SUCCESS) {
            (void)vmm.mem_unmap(off_ptr, slab_bytes_);
            (void)vmm.mem_release(hdl);
            return false;
        }
        slabs_.push_back(hdl);
    }

    while (slabs_.size() > target_slabs) {
        const CUmemGenericAllocationHandle hdl = slabs_.back();
        slabs_.pop_back();
        const CUdeviceptr off_ptr = base_dptr_ + static_cast<CUdeviceptr>(slabs_.size() * slab_bytes_);
        (void)vmm.mem_unmap(off_ptr, slab_bytes_);
        (void)vmm.mem_release(hdl);
    }
#endif
    return true;
}

void ElasticOwnerCacheVmmAllocator::shutdown() noexcept {
    if (reserved_bytes_ == 0u) return;
    (void)resize_mapped_bytes(0u, 0ULL);
#ifdef S16_DIRECT
    (void)direct::free_va(base_dptr_, reserved_bytes_);
#else
    (void)CudaVmmApi::instance().addr_free(base_dptr_, reserved_bytes_);
#endif
    base_dptr_      = 0ULL;
    reserved_bytes_ = 0u;
}

/* ============================================================================
 * 5. Coherent HOST_NUMA Direct-MR Allocator (cuMemCreate(HOST_NUMA))
 * ============================================================================ */

bool CoherentHostNumaDirectMrAllocator::allocate_raw_coherent(
    size_t nbytes,
    int device_ordinal,
    int host_numa_id)
{
    release();
    if (nbytes == 0u || !verify_uma_allocation_headroom(nbytes, 0u)) return false;
    (void)cudaSetDevice(device_ordinal);

#ifdef S16_DIRECT
    (void)host_numa_id;
    // A requested cached mapping must pass the registered-plane startup
    // probe. Never silently substitute the default mapping in such a run.
    if (direct::force_cached_requested()) {
        if (direct::alloc_coherent(&base_ptr_, nbytes) != cudaSuccess || !base_ptr_) return false;
        size_ = nbytes;
    }
#else
    const auto& vmm = CudaVmmApi::instance();
    if (vmm.ready) {
        CUmemAllocationProp prop{};
        prop.type          = CU_MEM_ALLOCATION_TYPE_PINNED;
        prop.location.type = CU_MEM_LOCATION_TYPE_HOST_NUMA;
        prop.location.id   = host_numa_id;

        size_t gran = kVmmGranularityBytes;
        if (vmm.mem_granularity(&gran, &prop, CU_MEM_ALLOC_GRANULARITY_MINIMUM) == CUDA_SUCCESS && gran > 0u) {
            const size_t aligned = ((nbytes + gran - 1u) / gran) * gran;
            if (aligned < nbytes || !verify_uma_allocation_headroom(aligned, 0u)) return false;
            CUdeviceptr dptr = 0ULL;
            CUmemGenericAllocationHandle hdl{};
            if (vmm.addr_reserve(&dptr, aligned, gran, 0ULL, 0ULL) == CUDA_SUCCESS) {
                if (vmm.mem_create(&hdl, aligned, &prop, 0ULL) == CUDA_SUCCESS) {
                    if (vmm.mem_map(dptr, aligned, 0u, hdl, 0ULL) == CUDA_SUCCESS) {
                        CUmemAccessDesc acc[2]{};
                        acc[0].location.type = CU_MEM_LOCATION_TYPE_HOST_NUMA;
                        acc[0].location.id   = host_numa_id;
                        acc[0].flags         = CU_MEM_ACCESS_FLAGS_PROT_READWRITE;
                        acc[1].location.type = CU_MEM_LOCATION_TYPE_DEVICE;
                        acc[1].location.id   = device_ordinal;
                        acc[1].flags         = CU_MEM_ACCESS_FLAGS_PROT_READWRITE;
                        if (vmm.mem_set_access(dptr, aligned, acc, 2u) == CUDA_SUCCESS) {
                            base_ptr_  = reinterpret_cast<void*>(static_cast<uintptr_t>(dptr));
                            vmm_dptr_  = dptr;
                            vmm_hdl_   = hdl;
                            size_      = aligned;
                            using_vmm_ = true;
                        } else {
                            (void)vmm.mem_unmap(dptr, aligned);
                            (void)vmm.mem_release(hdl);
                            (void)vmm.addr_free(dptr, aligned);
                        }
                    } else {
                        (void)vmm.mem_release(hdl);
                        (void)vmm.addr_free(dptr, aligned);
                    }
                } else {
                    (void)vmm.addr_free(dptr, aligned);
                }
            }
        }
    }
#endif

    if (!base_ptr_) {
        void* p = nullptr;
        if (cudaHostAlloc(&p, nbytes, cudaHostAllocMapped | cudaHostAllocPortable) != cudaSuccess || !p) {
            return false;
        }
        base_ptr_  = p;
        size_      = nbytes;
        using_vmm_ = false;
    }

    std::memset(base_ptr_, 0, size_);
    return true;
}

bool CoherentHostNumaDirectMrAllocator::allocate_and_init(
    const DirectSlabLayout& layout,
    uint32_t world_size,
    uint32_t my_rank,
    int device_ordinal,
    int host_numa_id)
{
    if (!allocate_raw_coherent(layout.total_slab_bytes, device_ordinal, host_numa_id)) {
        return false;
    }
    auto* ctrl = reinterpret_cast<GpuDirectRingControl*>(
        static_cast<uint8_t*>(base_ptr_) + layout.control_offset);
    ctrl->magic              = GpuDirectRingControl::kMagic;
    ctrl->world_size         = world_size;
    ctrl->my_rank            = my_rank;
    ctrl->slot_tx_bytes      = layout.tx_per_slot_bytes;
    ctrl->slot_rx_peer_bytes = layout.rx_per_peer_bytes;
    ctrl->fault.status       = static_cast<uint32_t>(RingFaultStatus::kOk);
    ctrl->fault.timeout_ns   = kDefaultRingTimeoutNs;
    return true;
}

void CoherentHostNumaDirectMrAllocator::release() noexcept {
    if (!base_ptr_) return;
#ifndef S16_DIRECT
    if (using_vmm_) {
        const auto& vmm = CudaVmmApi::instance();
        (void)vmm.mem_unmap(vmm_dptr_, size_);
        (void)vmm.mem_release(vmm_hdl_);
        (void)vmm.addr_free(vmm_dptr_, size_);
    } else
#endif
    {
        (void)cudaFreeHost(base_ptr_);
    }
    base_ptr_  = nullptr;
    vmm_dptr_  = 0ULL;
    size_      = 0u;
    using_vmm_ = false;
}

/* ============================================================================
 * 6. 24-Bucket Canonical & Segmented CUDA Graph Manager + 3-Stream Overlap Driver
 * ============================================================================ */

bool S16CudaMultiStreamRuntime::init(int device_ordinal) {
    shutdown();
    if (cudaSetDevice(device_ordinal) != cudaSuccess) return false;

#ifdef S16_DIRECT
    // RELEASE0 starts the host collective. Shared work remains on this same
    // queue, before the acquire that protects the first dependent consumer.
    if (cudaStreamCreateWithPriority(&compute_stream_, cudaStreamNonBlocking, 0) != cudaSuccess) return false;
    shared_stream_ = wormhole_stream_ = compute_stream_;
#else
    int lo_prio = 0, hi_prio = 0;
    (void)cudaDeviceGetStreamPriorityRange(&lo_prio, &hi_prio);

    if (cudaStreamCreateWithPriority(&compute_stream_, cudaStreamNonBlocking, hi_prio) != cudaSuccess) return false;
    if (cudaStreamCreateWithPriority(&shared_stream_, cudaStreamNonBlocking, lo_prio) != cudaSuccess) return false;
    if (cudaStreamCreateWithPriority(&wormhole_stream_, cudaStreamNonBlocking, hi_prio) != cudaSuccess) return false;

    if (cudaEventCreateWithFlags(&ev_fork_shared_, cudaEventDisableTiming) != cudaSuccess) return false;
    if (cudaEventCreateWithFlags(&ev_join_shared_, cudaEventDisableTiming) != cudaSuccess) return false;
    if (cudaEventCreateWithFlags(&ev_fork_wormhole_, cudaEventDisableTiming) != cudaSuccess) return false;
    if (cudaEventCreateWithFlags(&ev_join_wormhole_, cudaEventDisableTiming) != cudaSuccess) return false;
#endif
    initialized_ = true;
    return true;
}

#ifdef S16_DIRECT
bool S16CudaMultiStreamRuntime::fork_shared_stream() noexcept { return initialized_; }
bool S16CudaMultiStreamRuntime::join_shared_stream() noexcept { return initialized_; }
bool S16CudaMultiStreamRuntime::begin_overlapped_moe_streams() noexcept { return initialized_; }
bool S16CudaMultiStreamRuntime::join_overlapped_moe_streams() noexcept { return initialized_; }
#else
bool S16CudaMultiStreamRuntime::fork_shared_stream() noexcept {
    if (!initialized_) return false;
    if (cudaEventRecord(ev_fork_shared_, compute_stream_) != cudaSuccess) return false;
    if (cudaStreamWaitEvent(shared_stream_, ev_fork_shared_, 0u) != cudaSuccess) return false;
    return true;
}

bool S16CudaMultiStreamRuntime::join_shared_stream() noexcept {
    if (!initialized_) return false;
    if (cudaEventRecord(ev_join_shared_, shared_stream_) != cudaSuccess) return false;
    if (cudaStreamWaitEvent(compute_stream_, ev_join_shared_, 0u) != cudaSuccess) return false;
    return true;
}

bool S16CudaMultiStreamRuntime::begin_overlapped_moe_streams() noexcept {
    if (!fork_shared_stream()) return false;
    if (cudaEventRecord(ev_fork_wormhole_, compute_stream_) != cudaSuccess) return false;
    if (cudaStreamWaitEvent(wormhole_stream_, ev_fork_wormhole_, 0u) != cudaSuccess) return false;
    return true;
}

bool S16CudaMultiStreamRuntime::join_overlapped_moe_streams() noexcept {
    if (!join_shared_stream()) return false;
    if (cudaEventRecord(ev_join_wormhole_, wormhole_stream_) != cudaSuccess) return false;
    if (cudaStreamWaitEvent(compute_stream_, ev_join_wormhole_, 0u) != cudaSuccess) return false;
    return true;
}
#endif

bool S16CudaMultiStreamRuntime::begin_graph_capture(uint32_t active_rows) noexcept {
    const uint32_t bkt_m = sm121::select_graph_bucket_m(active_rows);
    const int32_t idx    = sm121::graph_bucket_index(bkt_m);
    if (!initialized_ || idx < 0) return false;
    destroy_bucket(static_cast<size_t>(idx));
    capturing_idx_ = idx;
    return cudaStreamBeginCapture(compute_stream_, cudaStreamCaptureModeThreadLocal) == cudaSuccess;
}

bool S16CudaMultiStreamRuntime::end_graph_capture() noexcept {
    if (!initialized_ || capturing_idx_ < 0) return false;
    const size_t idx = static_cast<size_t>(capturing_idx_);
    capturing_idx_ = -1;
    if (cudaStreamEndCapture(compute_stream_, &graphs_[idx]) != cudaSuccess || !graphs_[idx]) {
        return false;
    }
    if (cudaGraphInstantiate(&graph_execs_[idx], graphs_[idx], 0ULL) != cudaSuccess) {
        (void)cudaGraphDestroy(graphs_[idx]);
        graphs_[idx] = nullptr;
        return false;
    }
    bucket_valid_[idx] = true;
    return true;
}

bool S16CudaMultiStreamRuntime::has_captured_bucket(uint32_t active_rows) const noexcept {
    const uint32_t bkt_m = sm121::select_graph_bucket_m(active_rows);
    const int32_t idx    = sm121::graph_bucket_index(bkt_m);
    return (idx >= 0) && bucket_valid_[static_cast<size_t>(idx)];
}

cudaError_t S16CudaMultiStreamRuntime::launch_captured_bucket(uint32_t active_rows) noexcept {
    const uint32_t bkt_m = sm121::select_graph_bucket_m(active_rows);
    const int32_t idx    = sm121::graph_bucket_index(bkt_m);
    if (idx < 0 || !bucket_valid_[static_cast<size_t>(idx)]) {
        return cudaErrorInvalidValue;
    }
    return cudaGraphLaunch(graph_execs_[static_cast<size_t>(idx)], compute_stream_);
}

bool S16CudaMultiStreamRuntime::has_captured_segment(int32_t bucket_idx, uint32_t seg_idx) const noexcept {
    if (bucket_idx < 0 || static_cast<size_t>(bucket_idx) >= sm121::kNumGraphBuckets) return false;
    const auto& vec = seg_graphs_[static_cast<size_t>(bucket_idx)];
    return (seg_idx < vec.size()) && vec[seg_idx].valid;
}

bool S16CudaMultiStreamRuntime::begin_segment_capture(int32_t bucket_idx, uint32_t seg_idx) {
    if (!initialized_ || bucket_idx < 0 ||
        static_cast<size_t>(bucket_idx) >= sm121::kNumGraphBuckets) {
        return false;
    }
    auto& vec = seg_graphs_[static_cast<size_t>(bucket_idx)];
    if (seg_idx >= vec.size()) vec.resize(static_cast<size_t>(seg_idx) + 1u);
    auto& sl = vec[seg_idx];
    segment_bytes_ -= sl.pinned_bytes;
    sl.pinned_bytes = 0u;
    if (sl.exec)  { (void)cudaGraphExecDestroy(sl.exec); sl.exec  = nullptr; }
    if (sl.graph) { (void)cudaGraphDestroy(sl.graph);    sl.graph = nullptr; }
    sl.valid = false;
    return cudaStreamBeginCapture(compute_stream_, cudaStreamCaptureModeThreadLocal) == cudaSuccess;
}

bool S16CudaMultiStreamRuntime::end_segment_capture(int32_t bucket_idx, uint32_t seg_idx,
                                                     size_t available_bytes, bool complete,
                                                     RuntimeGraphUmaFloor uma_floor) noexcept {
    if (!initialized_ || bucket_idx < 0 ||
        static_cast<size_t>(bucket_idx) >= sm121::kNumGraphBuckets) {
        return false;
    }
    auto& vec = seg_graphs_[static_cast<size_t>(bucket_idx)];
    if (seg_idx >= vec.size()) return false;
    auto& sl = vec[seg_idx];
    if (cudaStreamEndCapture(compute_stream_, &sl.graph) != cudaSuccess || !sl.graph) {
        sl.graph = nullptr;
        return false;
    }
#ifdef S16_DIRECT
    const size_t bytes = direct::graph_pinned_bytes(sl.graph);
#else
    const size_t bytes = 0u;
#endif
    if (!complete || bytes > available_bytes || (bytes && !verify_uma_allocation_headroom(bytes, uma_floor)) ||
        cudaGraphInstantiate(&sl.exec, sl.graph, 0ULL) != cudaSuccess || !sl.exec) {
        (void)cudaGraphDestroy(sl.graph);
        sl.graph = nullptr;
        return false;
    }
    sl.pinned_bytes = bytes;
    segment_bytes_ += bytes;
    sl.valid = true;
    return true;
}

cudaError_t S16CudaMultiStreamRuntime::launch_captured_segment(
    int32_t bucket_idx,
    uint32_t seg_idx) noexcept
{
    if (!has_captured_segment(bucket_idx, seg_idx)) return cudaErrorInvalidValue;
    return cudaGraphLaunch(
        seg_graphs_[static_cast<size_t>(bucket_idx)][seg_idx].exec, compute_stream_);
}

void S16CudaMultiStreamRuntime::invalidate_all_graphs() noexcept {
    for (size_t i = 0u; i < sm121::kNumGraphBuckets; ++i) {
        destroy_bucket(i);
    }
}

void S16CudaMultiStreamRuntime::destroy_bucket(size_t idx) noexcept {
    if (graph_execs_[idx]) {
        (void)cudaGraphExecDestroy(graph_execs_[idx]);
        graph_execs_[idx] = nullptr;
    }
    if (graphs_[idx]) {
        (void)cudaGraphDestroy(graphs_[idx]);
        graphs_[idx] = nullptr;
    }
    bucket_valid_[idx] = false;
    for (auto& sl : seg_graphs_[idx]) {
        segment_bytes_ -= sl.pinned_bytes;
        if (sl.exec)  { (void)cudaGraphExecDestroy(sl.exec); sl.exec  = nullptr; }
        if (sl.graph) { (void)cudaGraphDestroy(sl.graph);    sl.graph = nullptr; }
        sl.valid = false;
    }
    seg_graphs_[idx].clear();
}

void S16CudaMultiStreamRuntime::shutdown() noexcept {
    invalidate_all_graphs();
#ifdef S16_DIRECT
    shared_stream_ = wormhole_stream_ = nullptr;
#else
    if (ev_fork_shared_)   { (void)cudaEventDestroy(ev_fork_shared_);   ev_fork_shared_   = nullptr; }
    if (ev_join_shared_)   { (void)cudaEventDestroy(ev_join_shared_);   ev_join_shared_   = nullptr; }
    if (ev_fork_wormhole_) { (void)cudaEventDestroy(ev_fork_wormhole_); ev_fork_wormhole_ = nullptr; }
    if (ev_join_wormhole_) { (void)cudaEventDestroy(ev_join_wormhole_); ev_join_wormhole_ = nullptr; }
#endif
    if (compute_stream_)   { (void)cudaStreamDestroy(compute_stream_);  compute_stream_   = nullptr; }
    if (shared_stream_)    { (void)cudaStreamDestroy(shared_stream_);   shared_stream_    = nullptr; }
    if (wormhole_stream_)  { (void)cudaStreamDestroy(wormhole_stream_); wormhole_stream_  = nullptr; }
    initialized_ = false;
}

} // namespace s16::cuda_runtime

#endif /* S16_CUDA_DEVICE_COMPILATION */
