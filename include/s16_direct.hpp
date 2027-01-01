#pragma once
#if defined(S16_DIRECT) && !defined(__CUDACC__)
// The direct backend shares only the host-side call signatures. No toolkit
// types, runtime registration stubs or device code enter these translation units.
#include <cstddef>
#include <cstdint>
#include <type_traits>
namespace s16::direct {
struct Stream;
struct Graph;
struct GraphExec;
struct GraphNode;
struct Event;
using cudaStream_t = Stream*;
using cudaGraph_t = Graph*;
using cudaGraphExec_t = GraphExec*;
using cudaGraphNode_t = GraphNode*;
using cudaEvent_t = Event*;
struct dim3 {
    unsigned x,y,z;
    constexpr dim3(unsigned a=1, unsigned b=1, unsigned c=1) : x(a),y(b),z(c) {}
};
struct alignas(8) uint2 { unsigned x,y; };
struct alignas(16) uint4 { unsigned x,y,z,w; };
struct alignas(8) float2 { float x,y; };
struct alignas(16) float4 { float x,y,z,w; };
constexpr float2 make_float2(float x,float y) { return {x,y}; }
constexpr float4 make_float4(float x,float y,float z,float w) { return {x,y,z,w}; }
static_assert(sizeof(dim3)==12 && alignof(dim3)==4);
static_assert(sizeof(uint2)==8 && sizeof(uint4)==16 && sizeof(float2)==8 && sizeof(float4)==16);
enum cudaError_t {
    cudaSuccess=0, cudaErrorInvalidValue, cudaErrorMemoryAllocation,
    cudaErrorIllegalState, cudaErrorUnknown, cudaErrorLaunchFailure,
    cudaErrorNotSupported, cudaErrorLaunchTimeout, cudaErrorNotReady
};
enum cudaMemcpyKind { cudaMemcpyHostToDevice, cudaMemcpyDeviceToHost, cudaMemcpyDeviceToDevice };
enum cudaDeviceAttr { cudaDevAttrIntegrated, cudaDevAttrPageableMemoryAccess };
enum cudaStreamCaptureStatus { cudaStreamCaptureStatusNone, cudaStreamCaptureStatusActive, cudaStreamCaptureStatusInvalidated };
enum cudaStreamCaptureMode { cudaStreamCaptureModeGlobal, cudaStreamCaptureModeRelaxed, cudaStreamCaptureModeThreadLocal };
enum : unsigned {
    cudaHostAllocDefault=0, cudaHostAllocPortable=1, cudaHostAllocMapped=2,
    cudaHostAllocWriteCombined=4, cudaHostRegisterMapped=2, cudaStreamNonBlocking=1,
    cudaEventDisableTiming=2, cudaStreamSetCaptureDependencies=1, cudaStreamAddCaptureDependencies=0
};
struct cudaDeviceProp { char name[256]; int major, minor, multiProcessorCount, l2CacheSize; };
// Elastic VM reservations use a separate low-VA range. All lengths and
// offsets are multiples of 2 MiB. A slab can be remapped at its original VA.
cudaError_t reserve_va(std::uint64_t* base, size_t bytes);
cudaError_t map_slab(std::uint64_t va, size_t bytes);
cudaError_t unmap_slab(std::uint64_t va, size_t bytes);
cudaError_t free_va(std::uint64_t base, size_t bytes);
// Capture a collective boundary. A signal may precede independent work.
// Generic graphs use advance_segment() and support recoverable prefix abort.
// Whole passes opt into channel shutdown on abort. When presubmitted, the
// host acknowledges by release-storing the target into done and calls
// finish_segments() once, after consuming the final unpaired signal.
inline constexpr unsigned long long graphWholePass = 1ULL;
bool graph_presubmitted(cudaGraphExec_t) noexcept;
bool queue_poisoned() noexcept;
// Exact pinned allocation spans for an executable, before instantiation.
size_t graph_pinned_bytes(cudaGraph_t) noexcept;
cudaError_t finish_segments(std::uint64_t* done);
cudaError_t signal(cudaStream_t, std::uint64_t* ready, const std::uint64_t* base, unsigned offset);
cudaError_t acquire(cudaStream_t, std::uint64_t* done, const std::uint64_t* base, unsigned offset);
cudaError_t advance_segment(std::uint64_t* done, std::uint64_t target);
cudaError_t abort_segments(std::uint64_t* done);
cudaError_t cudaStreamQuery(cudaStream_t);
cudaError_t cudaStreamWaitEvent(cudaStream_t, cudaEvent_t, unsigned flags=0);
// Pack-only direct operations. CPU aliases are valid until finish_upload.
void* upload_mapping(void*, size_t);
cudaError_t finish_upload(void*);
cudaError_t file_mapping(void*, size_t, bool add);
cudaError_t cudaGetDevice(int*);
cudaError_t cudaSetDevice(int);
cudaError_t cudaGetDeviceProperties(cudaDeviceProp*, int);
cudaError_t cudaDeviceGetAttribute(int*, cudaDeviceAttr, int);
cudaError_t cudaDeviceGetStreamPriorityRange(int*, int*);
cudaError_t cudaDeviceSynchronize();
cudaError_t kick(std::uint64_t* ticket = nullptr);
cudaError_t wait_ticket(std::uint64_t ticket);
cudaError_t cudaGetLastError();
cudaError_t cudaPeekAtLastError();
const char* cudaGetErrorString(cudaError_t);
cudaError_t cudaMemGetInfo(size_t*, size_t*);
cudaError_t cudaMalloc(void**, size_t);
cudaError_t cudaFree(void*);
cudaError_t cudaHostAlloc(void**, size_t, unsigned);
// ForceCached is for data buffers only. Release via cudaFreeHost.
cudaError_t alloc_coherent(void**, size_t);
bool force_cached_requested() noexcept;
cudaError_t cudaFreeHost(void*);
cudaError_t cudaHostGetDevicePointer(void**, void*, unsigned);
cudaError_t cudaHostRegister(void*, size_t, unsigned);
cudaError_t cudaHostUnregister(void*);
cudaError_t cudaMemcpyAsync(void*, const void*, size_t, cudaMemcpyKind, cudaStream_t = nullptr);
cudaError_t cudaMemcpy(void*, const void*, size_t, cudaMemcpyKind);
cudaError_t cudaMemcpy2DAsync(void*, size_t, const void*, size_t, size_t, size_t, cudaMemcpyKind, cudaStream_t = nullptr);
cudaError_t cudaMemsetAsync(void*, int, size_t, cudaStream_t = nullptr);
cudaError_t cudaMemset(void*, int, size_t);
cudaError_t cudaStreamCreateWithPriority(cudaStream_t*, unsigned, int);
cudaError_t cudaStreamDestroy(cudaStream_t);
cudaError_t cudaStreamSynchronize(cudaStream_t);
cudaError_t cudaEventCreateWithFlags(cudaEvent_t*, unsigned);
cudaError_t cudaEventDestroy(cudaEvent_t);
cudaError_t cudaEventRecord(cudaEvent_t, cudaStream_t = nullptr);
cudaError_t cudaEventSynchronize(cudaEvent_t);
cudaError_t cudaEventElapsedTime(float*, cudaEvent_t, cudaEvent_t);
cudaError_t cudaStreamBeginCapture(cudaStream_t, cudaStreamCaptureMode);
cudaError_t cudaStreamEndCapture(cudaStream_t, cudaGraph_t*);
cudaError_t cudaStreamIsCapturing(cudaStream_t, cudaStreamCaptureStatus*);
cudaError_t cudaStreamGetCaptureInfo(cudaStream_t, cudaStreamCaptureStatus*, unsigned long long*, cudaGraph_t*, const cudaGraphNode_t**, const void**, size_t*);
cudaError_t cudaStreamUpdateCaptureDependencies(cudaStream_t, const cudaGraphNode_t*, const void*, size_t, unsigned);
cudaError_t cudaGraphInstantiateWithFlags(cudaGraphExec_t*, cudaGraph_t, unsigned long long);
cudaError_t cudaGraphUpload(cudaGraphExec_t, cudaStream_t);
cudaError_t cudaGraphLaunch(cudaGraphExec_t, cudaStream_t);
cudaError_t cudaGraphDestroy(cudaGraph_t);
cudaError_t cudaGraphExecDestroy(cudaGraphExec_t);
cudaError_t launch(unsigned index, dim3 grid, dim3 block, size_t smem,
                   cudaStream_t stream, bool pdl, const void* packed, size_t bytes);
inline cudaError_t cudaEventCreate(cudaEvent_t* e) { return cudaEventCreateWithFlags(e,0); }
inline cudaError_t cudaStreamCreateWithFlags(cudaStream_t* s, unsigned flags) {
    return cudaStreamCreateWithPriority(s,flags,0);
}
inline cudaError_t cudaGraphInstantiate(cudaGraphExec_t* e, cudaGraph_t g, unsigned long long flags) {
    return cudaGraphInstantiateWithFlags(e,g,flags);
}
inline cudaError_t cudaGraphInstantiate(cudaGraphExec_t* e, cudaGraph_t g, std::nullptr_t, std::nullptr_t, size_t) {
    return cudaGraphInstantiateWithFlags(e,g,0);
}
template<class T>
inline cudaError_t cudaMalloc(T** p, size_t n) {
    void* out = nullptr;
    auto rc = cudaMalloc(p ? &out : nullptr,n);
    if (p) *p = static_cast<T*>(out);
    return rc;
}
template<class T>
inline cudaError_t cudaHostAlloc(T** p, size_t n, unsigned f) {
    void* out = nullptr;
    auto rc = cudaHostAlloc(p ? &out : nullptr,n,f);
    if (p) *p = static_cast<T*>(out);
    return rc;
}
template<class T>
inline cudaError_t cudaHostGetDevicePointer(T** p, void* host, unsigned f) {
    void* out = nullptr;
    auto rc = cudaHostGetDevicePointer(p ? &out : nullptr,host,f);
    if (p) *p = static_cast<T*>(out);
    return rc;
}
} // namespace s16::direct

using CUdeviceptr = std::uint64_t;
using CUmemGenericAllocationHandle = std::uint64_t;
struct CUmemAllocationProp {};
// The optional TMA test kernel accepts opaque descriptors and falls back
// to ordinary global loads when no encoder is available.
struct alignas(64) CUtensorMap { std::uint64_t opaque[16]; };
inline constexpr int CU_TENSOR_MAP_SWIZZLE_NONE = 0;
using s16::direct::cudaStreamQuery;
using s16::direct::cudaStreamWaitEvent;
using s16::direct::cudaErrorNotReady;
using s16::direct::dim3;
using s16::direct::uint2;
using s16::direct::uint4;
using s16::direct::float2;
using s16::direct::float4;
using s16::direct::make_float2;
using s16::direct::make_float4;
using s16::direct::cudaDevAttrIntegrated;
using s16::direct::cudaDevAttrPageableMemoryAccess;
using s16::direct::cudaDeviceAttr;
using s16::direct::cudaDeviceGetAttribute;
using s16::direct::cudaDeviceGetStreamPriorityRange;
using s16::direct::cudaDeviceProp;
using s16::direct::cudaDeviceSynchronize;
using s16::direct::cudaErrorIllegalState;
using s16::direct::cudaErrorInvalidValue;
using s16::direct::cudaErrorLaunchFailure;
using s16::direct::cudaErrorLaunchTimeout;
using s16::direct::cudaErrorMemoryAllocation;
using s16::direct::cudaErrorNotSupported;
using s16::direct::cudaErrorUnknown;
using s16::direct::cudaError_t;
using s16::direct::cudaEventCreate;
using s16::direct::cudaEventCreateWithFlags;
using s16::direct::cudaEventDestroy;
using s16::direct::cudaEventDisableTiming;
using s16::direct::cudaEventElapsedTime;
using s16::direct::cudaEventRecord;
using s16::direct::cudaEventSynchronize;
using s16::direct::cudaEvent_t;
using s16::direct::cudaFree;
using s16::direct::cudaFreeHost;
using s16::direct::cudaGetDevice;
using s16::direct::cudaGetDeviceProperties;
using s16::direct::cudaGetErrorString;
using s16::direct::cudaGetLastError;
using s16::direct::cudaGraphDestroy;
using s16::direct::cudaGraphExecDestroy;
using s16::direct::cudaGraphExec_t;
using s16::direct::cudaGraphInstantiate;
using s16::direct::cudaGraphInstantiateWithFlags;
using s16::direct::cudaGraphLaunch;
using s16::direct::cudaGraphNode_t;
using s16::direct::cudaGraphUpload;
using s16::direct::cudaGraph_t;
using s16::direct::cudaHostAlloc;
using s16::direct::cudaHostAllocDefault;
using s16::direct::cudaHostAllocMapped;
using s16::direct::cudaHostAllocPortable;
using s16::direct::cudaHostAllocWriteCombined;
using s16::direct::cudaHostGetDevicePointer;
using s16::direct::cudaHostRegister;
using s16::direct::cudaHostRegisterMapped;
using s16::direct::cudaHostUnregister;
using s16::direct::cudaMalloc;
using s16::direct::cudaMemGetInfo;
using s16::direct::cudaMemcpy;
using s16::direct::cudaMemcpy2DAsync;
using s16::direct::cudaMemcpyAsync;
using s16::direct::cudaMemcpyDeviceToDevice;
using s16::direct::cudaMemcpyDeviceToHost;
using s16::direct::cudaMemcpyHostToDevice;
using s16::direct::cudaMemcpyKind;
using s16::direct::cudaMemset;
using s16::direct::cudaMemsetAsync;
using s16::direct::cudaPeekAtLastError;
using s16::direct::cudaSetDevice;
using s16::direct::cudaStreamAddCaptureDependencies;
using s16::direct::cudaStreamBeginCapture;
using s16::direct::cudaStreamCaptureMode;
using s16::direct::cudaStreamCaptureModeGlobal;
using s16::direct::cudaStreamCaptureModeRelaxed;
using s16::direct::cudaStreamCaptureModeThreadLocal;
using s16::direct::cudaStreamCaptureStatus;
using s16::direct::cudaStreamCaptureStatusActive;
using s16::direct::cudaStreamCaptureStatusInvalidated;
using s16::direct::cudaStreamCaptureStatusNone;
using s16::direct::cudaStreamCreateWithFlags;
using s16::direct::cudaStreamCreateWithPriority;
using s16::direct::cudaStreamDestroy;
using s16::direct::cudaStreamEndCapture;
using s16::direct::cudaStreamGetCaptureInfo;
using s16::direct::cudaStreamIsCapturing;
using s16::direct::cudaStreamNonBlocking;
using s16::direct::cudaStreamSetCaptureDependencies;
using s16::direct::cudaStreamSynchronize;
using s16::direct::cudaStreamUpdateCaptureDependencies;
using s16::direct::cudaStream_t;
using s16::direct::cudaSuccess;

// Dynamic shared memory is set directly for each QMD. Attribute calls
// validate the opt-in bound without storing a per-symbol runtime setting.
inline constexpr int cudaFuncAttributeMaxDynamicSharedMemorySize = 8;
template <class F>
inline cudaError_t cudaFuncSetAttribute(F, int attr, int bytes) {
    return attr == cudaFuncAttributeMaxDynamicSharedMemorySize && bytes >= 0 && bytes <= 101376
           ? cudaSuccess : cudaErrorInvalidValue;
}
inline constexpr unsigned cudaLaunchAttributeProgrammaticStreamSerialization = 9;
struct cudaLaunchAttribute {
    unsigned id;
    struct { int programmaticStreamSerializationAllowed; } val;
};
struct cudaLaunchConfig_t {
    dim3 gridDim, blockDim;
    size_t dynamicSmemBytes;
    cudaStream_t stream;
    cudaLaunchAttribute* attrs;
    unsigned numAttrs;
};
template <class F, class... Args>
inline cudaError_t cudaLaunchKernelEx(const cudaLaunchConfig_t* cfg, F kernel, Args... args) {
    if (!cfg || cfg->numAttrs != 1 || !cfg->attrs ||
        cfg->attrs->id != cudaLaunchAttributeProgrammaticStreamSerialization)
        return cudaErrorInvalidValue;
    return kernel(cfg->gridDim, cfg->blockDim, cfg->dynamicSmemBytes, cfg->stream,
                  cfg->attrs->val.programmaticStreamSerializationAllowed != 0, args...);
}
#endif
