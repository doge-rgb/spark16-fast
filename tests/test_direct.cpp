// Live GB10 smoke test. Use the production runtime and the production image.
#include <cinttypes>
#include "s16_direct.hpp"
#include "s16_direct_coherency.hpp"
#include "direct_image.hpp"
#include <array>
#include <chrono>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <fstream>
#include <memory>
#include <infiniband/verbs.h>
#include <string>

namespace {
namespace direct = s16::direct;
using u64 = std::uint64_t;
[[noreturn]] void fail(const char *what, int line) {
    std::fprintf(stderr, "test_direct:%d failed %s\n", line, what);
    std::exit(1);
}
#define CHECK(x) do { if (!(x)) fail(#x, __LINE__); } while (false)
#define OK(x) do { auto rc_ = (x); if (rc_ != cudaSuccess) { \
    std::fprintf(stderr, "%s\n", cudaGetErrorString(rc_)); fail(#x, __LINE__); } } while (false)

struct Doorbell {
    alignas(128) u64 ready;
    alignas(128) u64 done;
    alignas(128) u64 base;
    alignas(128) u64 source, via, result;
    alignas(128) u64 independent;
};
void audit_maps() {
    std::ifstream maps("/proc/self/maps");
    CHECK(maps.is_open());
    std::string line;
    bool verbs = false, mlx5 = false;
    while (std::getline(maps, line)) {
        for (auto *name : {"/libcuda.", "/libcudart.", "/libcublas", "/libnvrtc", "/libnvidia"})
            CHECK(line.find(name) == std::string::npos);
        verbs |= line.find("/libibverbs") != std::string::npos;
        mlx5 |= line.find("/libmlx5") != std::string::npos;
    }
    CHECK(maps.eof() && verbs && mlx5);
}
void test_mr(void *data, size_t bytes) {
    int count = 0;
    auto **devices = ibv_get_device_list(&count);
    CHECK(devices && count >= 4);
    for (int i = 0; i < count; ++i) {
        auto *ctx = ibv_open_device(devices[i]);
        CHECK(ctx);
        auto *pd = ibv_alloc_pd(ctx);
        CHECK(pd);
        auto *mr = ibv_reg_mr(pd, data, bytes, IBV_ACCESS_LOCAL_WRITE | IBV_ACCESS_REMOTE_WRITE);
        CHECK(mr && mr->addr == data && mr->length == bytes);
        audit_maps();
        CHECK(!ibv_dereg_mr(mr));
        CHECK(!ibv_dealloc_pd(pd));
        CHECK(!ibv_close_device(ctx));
    }
    ibv_free_device_list(devices);
    std::printf("RM 0x71 direct registration passed on %d HCAs\n", count);
}
void test_upload() {
    constexpr size_t size = 2u << 20;
    unsigned char *gpu = nullptr;
    OK(cudaMalloc(&gpu, size));
    auto *alias = direct::upload_mapping(gpu, size);
    CHECK(alias);
    std::memset(alias, 0xa5, size);
    OK(direct::finish_upload(gpu));
    // Use a different short-lived source for each unaligned H2D operation.
    // Exceed both the ring of staging banks and the QMD count per bank.
    for (unsigned i = 0; i < 1300; ++i) {
        std::array<unsigned char, 1025> row;
        row.fill(static_cast<unsigned char>(i));
        OK(cudaMemcpyAsync(gpu + 1 + i * row.size(), row.data(), row.size(), cudaMemcpyHostToDevice));
    }
    auto readback = std::make_unique<unsigned char[]>(size);
    OK(cudaMemcpy(readback.get(), gpu, size, cudaMemcpyDeviceToHost));
    CHECK(readback[0] == 0xa5 && readback[size - 1] == 0xa5);
    for (unsigned i = 0; i < 1300 * 1025; ++i)
        CHECK(readback[i + 1] == static_cast<unsigned char>(i / 1025));
    OK(cudaFree(gpu));
}
void test_coherent(bool cached) {
    constexpr size_t bytes = 2u * direct::probe_plane_bytes;
    void *data = nullptr;
    std::fprintf(stderr, "[direct] probing RM 0x71 gpuCachingType=%u\n", cached ? 2u : 0u);
    if (cached) OK(direct::alloc_coherent(&data, bytes));
    else OK(cudaHostAlloc(&data, bytes, cudaHostAllocMapped));
    void *device = nullptr;
    OK(cudaHostGetDevicePointer(&device, data, 0));
    CHECK(data == device);
    test_mr(data, bytes);
    auto *tx = static_cast<s16::bf16_t *>(data);
    auto *rx = tx + direct::probe_plane_bytes / sizeof(*tx);
    u64 seq = 1u;
    CHECK(direct::probe_coherency(tx, rx, nullptr, seq));
    // A cached data allocation must never be usable as a command semaphore.
    if (cached) {
        CHECK(direct::signal(nullptr, static_cast<u64 *>(data), &seq, 1u) == cudaErrorInvalidValue);
        CHECK(cudaGetLastError() == cudaErrorInvalidValue);
    }
    OK(cudaFreeHost(data));
}
void test_elastic() {
    constexpr size_t page = 2u << 20;
    u64 base = 0;
    OK(direct::reserve_va(&base, 2 * page));
    CHECK(base && base < (1ULL << 40));
    OK(direct::map_slab(base, page));
    OK(direct::map_slab(base + page, page));
    OK(cudaMemset((void *)base, 0x57, 2 * page));
    u64 readback = 0;
    OK(cudaMemcpy(&readback, (void *)(base + page - 4), sizeof(readback), cudaMemcpyDeviceToHost));
    CHECK(readback == 0x5757575757575757ULL);
    OK(direct::unmap_slab(base + page, page));
    OK(direct::map_slab(base + page, page));
    OK(cudaMemset((void *)(base + page), 0xab, page));
    OK(cudaMemcpy(&readback, (void *)(base + page - 4), sizeof(readback), cudaMemcpyDeviceToHost));
    CHECK(readback == 0xabababab57575757ULL);
    OK(direct::unmap_slab(base + page, page));
    OK(direct::unmap_slab(base, page));
    OK(direct::free_va(base, 2 * page));
}
void wait_for(Doorbell *db, u64 target, cudaStream_t stream) {
    const auto start = std::chrono::steady_clock::now();
    while (__atomic_load_n(&db->ready, __ATOMIC_ACQUIRE) < target) {
        if (std::chrono::steady_clock::now() - start > std::chrono::seconds(3)) {
            std::fprintf(stderr, "timeout ready=%" PRIu64 " done=%" PRIu64 " waiting=%" PRIu64 " stream=%s\n",
                         db->ready, db->done, target, cudaGetErrorString(cudaStreamQuery(stream)));
            (void)direct::abort_segments(&db->done);
            fail("collective release", __LINE__);
        }
    }
}
void test_graph(Doorbell *db) {
    cudaStream_t stream = nullptr;
    OK(cudaStreamCreateWithFlags(&stream, cudaStreamNonBlocking));
    OK(direct::signal(stream, &db->ready, &db->base, 1));
    wait_for(db, 1, stream);
    OK(cudaStreamSynchronize(stream));
    constexpr unsigned steps = 512;
    auto *copy = direct::lookup("s16_copy_bytes");
    CHECK(copy && copy->arg_size == 52);
    auto transfer = [&](u64 *dst, u64 *src) {
        u64 args[] = {u64(dst), u64(src), 8, 8, 8, 1, 0};
        OK(direct::launch(unsigned(copy - direct::kernels), 1, 32, 0, stream, true, args, 52));
    };
    OK(cudaStreamBeginCapture(stream, cudaStreamCaptureModeThreadLocal));
    for (unsigned i = 1; i <= steps; ++i) {
        if (i % 3) {
            transfer(&db->via, &db->source);
            transfer(&db->result, &db->via);
        }
        OK(direct::signal(stream, &db->ready, &db->base, i));
        if (i % 3 == 2) transfer(&db->independent, &db->via);
        OK(direct::acquire(stream, &db->done, &db->base, i));
    }
    OK(direct::signal(stream, &db->ready, &db->base, steps + 1));
    cudaGraph_t graph = nullptr;
    cudaGraphExec_t exec = nullptr;
    OK(cudaStreamEndCapture(stream, &graph));
    OK(cudaGraphInstantiate(&exec, graph, 0));
    OK(cudaGraphDestroy(graph));
    for (unsigned repeat = 1; repeat <= 10; ++repeat) {
        db->base = (1ULL << 32) + 1024 * repeat;
        db->source = db->base + 1;
        OK(cudaGraphLaunch(exec, stream));
        if (repeat == 1) {
            // No other submission or synchronous wait may consume this
            // graph's reserved slots while it needs host acknowledgements.
            CHECK(cudaGraphLaunch(exec, stream) == cudaErrorIllegalState);
            CHECK(cudaGetLastError() == cudaErrorIllegalState);
            CHECK(cudaStreamSynchronize(stream) == cudaErrorIllegalState);
            CHECK(cudaGetLastError() == cudaErrorIllegalState);
            CHECK(cudaStreamQuery(stream) == cudaErrorNotReady);
        }
        for (unsigned i = 1; i <= steps; ++i) {
            u64 target = db->base + i;
            wait_for(db, target, stream);
            CHECK(db->ready == target);
            if (i % 3) CHECK(db->result == target);
            else CHECK(db->independent == target - 1);
            db->source = target + 1;
            if (repeat == 1 && i == 1) {
                CHECK(direct::advance_segment(&db->done, target + 1) == cudaErrorIllegalState);
                CHECK(cudaGetLastError() == cudaErrorIllegalState);
                CHECK(direct::advance_segment(&db->source, target) == cudaErrorIllegalState);
                CHECK(cudaGetLastError() == cudaErrorIllegalState);
            }
            OK(direct::advance_segment(&db->done, target));
        }
        wait_for(db, db->base + steps + 1, stream);
        OK(cudaStreamSynchronize(stream));
    }
    // Abort without polling the last submitted entry. Cover an ordinary
    // producer, an independent tail, an empty segment and the last boundary.
    for (unsigned stop : {1u, 2u, 3u, steps}) {
        db->base += 1024;
        db->source = db->base + 1;
        OK(cudaGraphLaunch(exec, stream));
        for (unsigned i = 1; i < stop; ++i) {
            wait_for(db, db->base + i, stream);
            db->source = db->base + i + 1;
            OK(direct::advance_segment(&db->done, db->base + i));
        }
        OK(direct::abort_segments(&db->done));
        OK(cudaStreamSynchronize(stream));
        CHECK(db->ready == db->base + stop);
        CHECK(db->result == db->base + stop - (stop % 3 == 0));
        if (stop % 3 == 2) CHECK(db->independent == db->base + stop);
    }
    OK(cudaGraphExecDestroy(exec));

    // A plain single-entry graph still completes without an acknowledgement.
    OK(cudaStreamBeginCapture(stream, cudaStreamCaptureModeThreadLocal));
    transfer(&db->result, &db->source);
    OK(cudaStreamEndCapture(stream, &graph));
    OK(cudaGraphInstantiate(&exec, graph, 0));
    OK(cudaGraphDestroy(graph));
    ++db->source;
    OK(cudaGraphLaunch(exec, stream));
    OK(cudaStreamSynchronize(stream));
    CHECK(db->result == db->source);
    OK(cudaGraphExecDestroy(exec));
    OK(cudaStreamDestroy(stream));
    std::puts("512-step host GPPut, overlap, empty segments, replay, ring wrap and prefix abort passed");
}
} // namespace

int main() {
    OK(cudaSetDevice(0));
    constexpr size_t bytes = 2u << 20;
    Doorbell *db = nullptr;
    OK(cudaHostAlloc(&db, bytes, cudaHostAllocMapped));
    *db = {};
    test_mr(db, bytes);
    test_upload();
    test_elastic();
    test_graph(db);
    test_coherent(false);
    if (direct::force_cached_requested()) test_coherent(true);
    audit_maps();
    OK(cudaFreeHost(db));
    std::printf("PASS test_direct (%zu packaged entries, queue and copy smoke, "
                "zero CUDA/NVIDIA library mappings)\n", direct::kernel_count);
}
