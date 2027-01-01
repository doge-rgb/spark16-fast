#ifndef S16_CUDA_HOST_STUB_HPP_
#define S16_CUDA_HOST_STUB_HPP_

/* ============================================================================
 * Host-Only CUDA Type & Intrinsic Stub for Clang++ Full-AST Kernel Verification
 *
 * ACTIVE STRICTLY WHEN: `!defined(__CUDACC__) && defined(S16_HOST_CUDA_SYNTAX_CHECK)`
 * Never included during real `nvcc` builds or normal host library builds (`lib-cpu`).
 * Allows `clang++ -std=c++20 -Wall -Wextra -Werror -DS16_HOST_CUDA_SYNTAX_CHECK=1
 * -x c++ -fsyntax-only` to perform full LLVM C++20 type, scope, struct, and
 * call-site verification across all 30+ `__global__` kernels in `kernels/`
 * and `src/cuda_runtime/` while the GB10 cluster is powered off!
 * ============================================================================ */

#if !defined(__CUDACC__) && defined(S16_HOST_CUDA_SYNTAX_CHECK)

#include <bit>
#include <cmath>
#include <cstddef>
#include <cstdint>

#define __global__
#define __device__
#define __host__
#define __shared__       static
#define __constant__
#define __managed__
#define __forceinline__  inline
#define __grid_constant__
#define __align__(n)     alignas(n)

struct dim3 {
    uint32_t x, y, z;
    constexpr dim3(uint32_t vx = 1u, uint32_t vy = 1u, uint32_t vz = 1u) noexcept
        : x(vx), y(vy), z(vz) {}
};

struct alignas(8) uint2 {
    uint32_t x, y;
};

struct alignas(16) uint4 {
    uint32_t x, y, z, w;
};

struct alignas(8) float2 {
    float x, y;
};

struct alignas(16) float4 {
    float x, y, z, w;
};

constexpr inline uint2 make_uint2(uint32_t x, uint32_t y) noexcept {
    return uint2{x, y};
}

constexpr inline uint4 make_uint4(uint32_t x, uint32_t y, uint32_t z, uint32_t w) noexcept {
    return uint4{x, y, z, w};
}

constexpr inline float2 make_float2(float x, float y) noexcept {
    return float2{x, y};
}

constexpr inline float4 make_float4(float x, float y, float z, float w) noexcept {
    return float4{x, y, z, w};
}

inline constexpr dim3 threadIdx{0u, 0u, 0u};
inline constexpr dim3 blockIdx{0u, 0u, 0u};
inline constexpr dim3 blockDim{128u, 1u, 1u};
inline constexpr dim3 gridDim{48u, 1u, 1u};

inline void __syncthreads() noexcept {}
inline void __syncwarp(uint32_t mask = 0xFFFFFFFFu) noexcept { (void)mask; }
inline void __threadfence_system() noexcept {}
inline void __nanosleep(uint32_t ns) noexcept { (void)ns; }

template <typename T>
inline T __ldg(const T* ptr) noexcept {
    return *ptr;
}

template <typename T>
inline T __shfl_sync(uint32_t mask, T val, int src_lane, int width = 32) noexcept {
    (void)mask; (void)src_lane; (void)width;
    return val;
}

template <typename T>
inline T __shfl_xor_sync(uint32_t mask, T val, int lane_mask, int width = 32) noexcept {
    (void)mask; (void)lane_mask; (void)width;
    return val;
}

inline unsigned __ballot_sync(unsigned mask, int predicate) noexcept {
    return predicate ? mask : 0u;
}

inline int __popc(unsigned x) noexcept { return std::popcount(x); }

template <typename T>
inline T __shfl_up_sync(unsigned mask, T val, unsigned delta, int width = 32) noexcept {
    (void)mask; (void)delta; (void)width;
    return val;
}

inline int __any_sync(uint32_t mask, int predicate) noexcept {
    (void)mask;
    return predicate;
}

inline uint32_t __float_as_uint(float f) noexcept {
    return std::bit_cast<uint32_t>(f);
}

inline float __uint_as_float(uint32_t u) noexcept {
    return std::bit_cast<float>(u);
}

inline float rsqrtf(float x) noexcept {
    return 1.0f / std::sqrt(x);
}

inline float __fmul_rn(float a, float b) noexcept {
    return a * b;
}

inline float __fmaf_rn(float a, float b, float c) noexcept {
    return std::fma(a, b, c);
}

inline int __float2int_rn(float x) noexcept {
    return static_cast<int>(std::nearbyint(x));
}

inline float __int2float_rn(int x) noexcept {
    return static_cast<float>(x);
}

using std::nearbyint;

constexpr inline uint32_t __byte_perm(uint32_t a, uint32_t b, uint32_t sel) noexcept {
    const uint64_t ab = static_cast<uint64_t>(a) | (static_cast<uint64_t>(b) << 32u);
    uint32_t out = 0u;
    for (uint32_t i = 0u; i < 4u; ++i) {
        const uint32_t idx = (sel >> (4u * i)) & 7u;
        const uint32_t byte_val = static_cast<uint32_t>((ab >> (8u * idx)) & 0xFFULL);
        out |= (byte_val << (8u * i));
    }
    return out;
}

constexpr inline uint32_t min(uint32_t a, uint32_t b) noexcept { return (a < b) ? a : b; }
constexpr inline uint32_t max(uint32_t a, uint32_t b) noexcept { return (a > b) ? a : b; }
constexpr inline int32_t  min(int32_t a, int32_t b) noexcept   { return (a < b) ? a : b; }
constexpr inline int32_t  max(int32_t a, int32_t b) noexcept   { return (a > b) ? a : b; }

template <typename T>
inline T atomicAdd(T* address, T val) noexcept {
    const T old = *address;
    *address = static_cast<T>(old + val);
    return old;
}

/* CUDA Runtime API Stubs */
enum cudaError_t : int {
    cudaSuccess            = 0,
    cudaErrorInvalidValue  = 1,
    cudaErrorNotSupported  = 801
};

using cudaStream_t    = struct CUstream_st*;
using cudaEvent_t     = struct CUevent_st*;
using cudaGraph_t     = struct CUgraph_st*;
using cudaGraphExec_t = struct CUgraphExec_st*;

enum cudaFuncAttribute : int {
    cudaFuncAttributeMaxDynamicSharedMemorySize = 8
};

template <typename KernelFn>
inline cudaError_t cudaFuncSetAttribute(KernelFn fn, cudaFuncAttribute attr, int val) noexcept {
    (void)fn; (void)attr; (void)val;
    return cudaSuccess;
}

enum cudaLaunchAttributeID : int {
    cudaLaunchAttributeProgrammaticStreamSerialization = 9
};

struct cudaLaunchAttributeValue {
    int programmaticStreamSerializationAllowed;
};

struct cudaLaunchAttribute {
    cudaLaunchAttributeID    id;
    cudaLaunchAttributeValue val;
};

struct cudaLaunchConfig_t {
    dim3                 gridDim;
    dim3                 blockDim;
    size_t               dynamicSmemBytes;
    cudaStream_t         stream;
    cudaLaunchAttribute* attrs;
    unsigned int         numAttrs;
};

template <typename KernelFn, typename... Args>
inline cudaError_t cudaLaunchKernelEx(
    const cudaLaunchConfig_t* cfg,
    KernelFn kernel_fn,
    Args... args) noexcept
{
    (void)cfg;
    kernel_fn(args...);
    return cudaSuccess;
}

inline cudaError_t cudaGetLastError() noexcept { return cudaSuccess; }

inline cudaError_t cudaMemsetAsync(void* devPtr, int value, size_t count, cudaStream_t stream = nullptr) noexcept {
    (void)devPtr; (void)value; (void)count; (void)stream;
    return cudaSuccess;
}

inline cudaError_t cudaMalloc(void** devPtr, size_t size) noexcept {
    (void)devPtr; (void)size;
    return cudaSuccess;
}

inline cudaError_t cudaFree(void* devPtr) noexcept {
    (void)devPtr;
    return cudaSuccess;
}

inline constexpr unsigned int cudaHostAllocPortable = 0x01u;
inline constexpr unsigned int cudaHostAllocMapped   = 0x02u;

inline cudaError_t cudaHostAlloc(void** pHost, size_t size, unsigned int flags) noexcept {
    (void)pHost; (void)size; (void)flags;
    return cudaSuccess;
}

inline cudaError_t cudaFreeHost(void* ptr) noexcept {
    (void)ptr;
    return cudaSuccess;
}

inline cudaError_t cudaSetDevice(int device) noexcept {
    (void)device;
    return cudaSuccess;
}

inline cudaError_t cudaDeviceGetStreamPriorityRange(int* leastPriority, int* greatestPriority) noexcept {
    if (leastPriority) *leastPriority = 0;
    if (greatestPriority) *greatestPriority = -1;
    return cudaSuccess;
}

inline constexpr unsigned int cudaStreamNonBlocking = 0x01u;
inline constexpr unsigned int cudaEventDisableTiming = 0x02u;

enum cudaStreamCaptureMode : int {
    cudaStreamCaptureModeThreadLocal = 1
};

inline cudaError_t cudaStreamCreateWithPriority(cudaStream_t* pStream, unsigned int flags, int priority) noexcept {
    (void)pStream; (void)flags; (void)priority;
    return cudaSuccess;
}

inline cudaError_t cudaStreamDestroy(cudaStream_t stream) noexcept {
    (void)stream;
    return cudaSuccess;
}

inline cudaError_t cudaEventCreateWithFlags(cudaEvent_t* event, unsigned int flags) noexcept {
    (void)event; (void)flags;
    return cudaSuccess;
}

inline cudaError_t cudaEventDestroy(cudaEvent_t event) noexcept {
    (void)event;
    return cudaSuccess;
}

inline cudaError_t cudaEventRecord(cudaEvent_t event, cudaStream_t stream = nullptr) noexcept {
    (void)event; (void)stream;
    return cudaSuccess;
}

inline cudaError_t cudaStreamWaitEvent(cudaStream_t stream, cudaEvent_t event, unsigned int flags = 0u) noexcept {
    (void)stream; (void)event; (void)flags;
    return cudaSuccess;
}

inline cudaError_t cudaStreamBeginCapture(cudaStream_t stream, cudaStreamCaptureMode mode) noexcept {
    (void)stream; (void)mode;
    return cudaSuccess;
}

inline cudaError_t cudaStreamEndCapture(cudaStream_t stream, cudaGraph_t* pGraph) noexcept {
    (void)stream; (void)pGraph;
    return cudaSuccess;
}

inline cudaError_t cudaGraphInstantiate(cudaGraphExec_t* pGraphExec, cudaGraph_t graph, unsigned long long flags = 0ULL) noexcept {
    (void)pGraphExec; (void)graph; (void)flags;
    return cudaSuccess;
}

inline cudaError_t cudaGraphLaunch(cudaGraphExec_t graphExec, cudaStream_t stream = nullptr) noexcept {
    (void)graphExec; (void)stream;
    return cudaSuccess;
}

inline cudaError_t cudaGraphDestroy(cudaGraph_t graph) noexcept {
    (void)graph;
    return cudaSuccess;
}

inline cudaError_t cudaGraphExecDestroy(cudaGraphExec_t graphExec) noexcept {
    (void)graphExec;
    return cudaSuccess;
}

enum cudaDriverEntryPointQueryResult : int {
    cudaDriverEntryPointSuccess = 0
};

inline constexpr unsigned long long cudaEnableDefault = 0ULL;

inline cudaError_t cudaGetDriverEntryPointByVersion(
    const char* symbol,
    void** funcPtr,
    unsigned int cudaVersion,
    unsigned long long flags,
    cudaDriverEntryPointQueryResult* driverStatus) noexcept
{
    (void)symbol; (void)cudaVersion; (void)flags;
    if (funcPtr) *funcPtr = nullptr;
    if (driverStatus) *driverStatus = cudaDriverEntryPointSuccess;
    return cudaSuccess;
}

/* CUDA Driver TMA & VMM Types */
enum CUresult : int {
    CUDA_SUCCESS = 0
};

using CUdeviceptr                  = unsigned long long;
using cuuint64_t                   = uint64_t;
using cuuint32_t                   = uint32_t;
using CUmemGenericAllocationHandle = unsigned long long;

struct alignas(64) CUtensorMap {
    uint64_t opaque[16];
};

enum CUtensorMapDataType : int {
    CU_TENSOR_MAP_DATA_TYPE_UINT8 = 0
};

enum CUtensorMapInterleave : int {
    CU_TENSOR_MAP_INTERLEAVE_NONE = 0
};

enum CUtensorMapSwizzle : int {
    CU_TENSOR_MAP_SWIZZLE_NONE = 0,
    CU_TENSOR_MAP_SWIZZLE_128B = 3
};

enum CUtensorMapL2promotion : int {
    CU_TENSOR_MAP_L2_PROMOTION_L2_128B = 2
};

enum CUtensorMapFloatOOBfill : int {
    CU_TENSOR_MAP_FLOAT_OOB_FILL_NONE = 0
};

using PFN_cuTensorMapEncodeTiled_v12000 = CUresult (*)(
    CUtensorMap*,
    CUtensorMapDataType,
    cuuint32_t,
    void*,
    const cuuint64_t*,
    const cuuint64_t*,
    const cuuint32_t*,
    const cuuint32_t*,
    CUtensorMapInterleave,
    CUtensorMapSwizzle,
    CUtensorMapL2promotion,
    CUtensorMapFloatOOBfill);

enum CUmemAllocationType : int {
    CU_MEM_ALLOCATION_TYPE_PINNED = 1
};

enum CUmemLocationType : int {
    CU_MEM_LOCATION_TYPE_DEVICE    = 1,
    CU_MEM_LOCATION_TYPE_HOST_NUMA = 2
};

struct CUmemLocation {
    CUmemLocationType type;
    int               id;
};

struct CUmemAllocationProp {
    CUmemAllocationType type;
    int                 requestedHandleTypes;
    CUmemLocation       location;
    void*               win32SecurityAttributes;
    unsigned char       allocFlags[64];
};

enum CUmemAccess_flags : int {
    CU_MEM_ACCESS_FLAGS_PROT_READWRITE = 3
};

struct CUmemAccessDesc {
    CUmemLocation     location;
    CUmemAccess_flags flags;
};

enum CUmemAllocationGranularity_flags : int {
    CU_MEM_ALLOC_GRANULARITY_MINIMUM = 0
};

namespace s16::cuda_stub {

inline void validate_launch_dims(dim3 grid, dim3 block, size_t smem, cudaStream_t stream) noexcept {
    (void)grid; (void)block; (void)smem; (void)stream;
}

} // namespace s16::cuda_stub

#endif /* !defined(__CUDACC__) && defined(S16_HOST_CUDA_SYNTAX_CHECK) */

#endif /* S16_CUDA_HOST_STUB_HPP_ */
