#pragma once
#include "s16_direct.hpp"
#include "s16_rdma.hpp"
#include <chrono>
#include <cstdio>
#include <new>

// This test uses the same QMD release, CPU acknowledgement and registered
// AR16 planes as inference. A successful MR registration alone says nothing
// about whether a GPU can observe the next write to an already cached line.
namespace s16::direct {
inline constexpr size_t probe_plane_bytes = 1u << 20;

inline bool probe_coherency(bf16_t *tx, bf16_t *rx, S16Fabric *fabric, uint64_t &seq) {
    constexpr size_t bytes = probe_plane_bytes;
    constexpr size_t count = bytes / sizeof(bf16_t);
    constexpr unsigned rounds = 16;
    const unsigned rank = fabric ? fabric->rank() : 0u;
    if (!tx || !rx || (fabric && fabric->world_size() != 16)) return false;
    struct Control {
        alignas(128) uint64_t ready;
        alignas(128) uint64_t done;
        alignas(128) uint64_t base;
    };
    struct Resources {
        cudaStream_t stream = nullptr;
        cudaGraph_t graph = nullptr;
        cudaGraphExec_t exec = nullptr;
        void *host = nullptr, *tmp = nullptr;
        ~Resources() {
            if (exec) cudaGraphExecDestroy(exec);
            if (graph) cudaGraphDestroy(graph);
            if (stream) cudaStreamDestroy(stream);
            if (tmp) cudaFree(tmp);
            if (host) cudaFreeHost(host);
        }
    } r;
    if (cudaStreamCreateWithFlags(&r.stream, cudaStreamNonBlocking) != cudaSuccess ||
        cudaHostAlloc(&r.host, 4096 + 2 * bytes, cudaHostAllocMapped) != cudaSuccess ||
        cudaMalloc(&r.tmp, bytes) != cudaSuccess)
        return false;
    auto *db = new (r.host) Control{};
    auto *source = reinterpret_cast<bf16_t *>(static_cast<char *>(r.host) + 4096);
    auto *result = source + count;
    auto copy = [&](void *dst, const void *src) {
        return cudaMemcpyAsync(dst, src, bytes, cudaMemcpyDeviceToDevice, r.stream) == cudaSuccess;
    };
    // Prime RX before the host or NIC overwrites it. The intermediate device
    // buffer also exercises ordinary dependent chains with no PDL latch.
    if (cudaStreamBeginCapture(r.stream, cudaStreamCaptureModeThreadLocal) != cudaSuccess ||
        !copy(r.tmp, rx) || !copy(tx, source) ||
        signal(r.stream, &db->ready, &db->base, 1) != cudaSuccess ||
        acquire(r.stream, &db->done, &db->base, 1) != cudaSuccess ||
        !copy(r.tmp, rx) || !copy(result, r.tmp) ||
        cudaStreamEndCapture(r.stream, &r.graph) != cudaSuccess ||
        cudaGraphInstantiate(&r.exec, r.graph, 0) != cudaSuccess)
        return false;
    for (unsigned step = 0; step < rounds; ++step) {
        // Small integer sums remain exactly representable in BF16. Every line
        // changes on every pass, including the CPU-produced local eighth.
        auto sample = [step](size_t i) {
            return int((i ^ (i >> 5) ^ (i >> 12)) & 31u) - 16 + int(step * 3) - 23;
        };
        for (size_t i = 0; i < count; ++i)
            source[i] = bf16_t::from_float(float(sample(i) + int(rank)));
        db->base = step;
        if (cudaGraphLaunch(r.exec, r.stream) != cudaSuccess) return false;
        const auto deadline = std::chrono::steady_clock::now() + std::chrono::seconds(5);
        while (__atomic_load_n(&db->ready, __ATOMIC_ACQUIRE) != step + 1u) {
            if (std::chrono::steady_clock::now() > deadline) {
                (void)abort_segments(&db->done);
                return false;
            }
        }
        // The registered three-hop path sends seven TX slices directly from
        // the GPU output and writes seven RX slices directly from peer NICs.
        // Avoid a CPU read of those slices until the GPU has consumed RX.
        bool ok = true;
        if (fabric) {
            ok = fabric->ar16_bf16(seq++, tx, rx, count);
        } else {
            for (size_t i = 0; i < count; ++i)
                rx[i] = bf16_t::from_float(-tx[i].to_float());
        }
        if (!ok || advance_segment(&db->done, step + 1u) != cudaSuccess) {
            (void)abort_segments(&db->done);
            return false;
        }
        if (cudaStreamSynchronize(r.stream) != cudaSuccess) return false;
        for (size_t i = 0; i < count; ++i) {
            const auto want = bf16_t::from_float(fabric ? float(16 * sample(i) + 120) : -float(sample(i)));
            if (tx[i] != source[i] || rx[i] != want || result[i] != want) {
                std::fprintf(stderr, "[direct] coherence rank=%u step=%u index=%zu "
                             "tx=%04x want_tx=%04x rx=%04x gpu=%04x want_rx=%04x\n",
                             rank, step, i, tx[i].bits, source[i].bits, rx[i].bits, result[i].bits, want.bits);
                return false;
            }
        }
    }
    std::fprintf(stderr, "[direct] coherence PASS rank=%u path=GPU-%s-GPU rounds=%u bytes=%zu\n",
                 rank, fabric ? "AR16" : "CPU", rounds, bytes);
    return true;
}

inline bool probe_registered_planes(void *slab, const DirectSlabLayout &layout, S16Fabric &fabric, uint64_t &seq) {
    if (!slab || layout.reduce_plane_bytes < probe_plane_bytes) return false;
    auto *base = static_cast<unsigned char *>(slab);
    auto *tx = reinterpret_cast<bf16_t *>(base + layout.reduce_tx_offset);
    auto *rx = reinterpret_cast<bf16_t *>(base + layout.reduce_rx_offset);
    return probe_coherency(tx, rx, nullptr, seq) && probe_coherency(tx, rx, &fabric, seq);
}
} // namespace s16::direct
