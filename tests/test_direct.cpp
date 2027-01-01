// Live GB10 smoke test. Use the production runtime and the production image.
#include <cinttypes>
#include "s16_direct.hpp"
#include "s16_direct_coherency.hpp"
#include "direct_image.hpp"
#include "../src/direct/queue.hpp"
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
// Inspect the actual pinned records built by Queue::build. Run this in a
// fresh process for each value of S16_DISABLE_PDL, read at queue creation.
void test_graph_l1(Doorbell *db) {
    const auto *copy = direct::lookup("s16_copy_bytes");
    CHECK(copy && copy->arg_size == 52);
    constexpr unsigned latch_limit = 0x83e - 0x40 + 1;
    constexpr unsigned grids = latch_limit + 6;
    const bool disabled = direct::enabled("S16_DISABLE_PDL");
    const char *retain = std::getenv("S16_DIRECT_RETAIN_L1");
    const bool reuse = !direct::enabled("S16_DIRECT_FULL_INVALIDATE") && (!retain || std::strcmp(retain, "0"));
    u64 args[] = {u64(&db->via), u64(&db->source), 8, 8, 8, 1, 0};
    OK(cudaStreamBeginCapture(nullptr, cudaStreamCaptureModeThreadLocal));
    for (unsigned i = 0; i < grids; ++i)
        OK(direct::launch(unsigned(copy - direct::kernels), 1, 32, 0, nullptr, i != 2, args, 52));
    cudaGraph_t graph = nullptr;
    cudaGraphExec_t exec = nullptr;
    OK(cudaStreamEndCapture(nullptr, &graph));
    OK(cudaGraphInstantiate(&exec, graph, 0));
    auto address = exec->base;
    unsigned latches = 0;
    for (unsigned i = 0; i < grids; ++i) {
        const auto &q = *reinterpret_cast<const direct::Qmd *>(address);
        const auto bit = [&](unsigned offset) { return (q.words[offset / 32] >> (offset % 32)) & 1u; };
        const bool latched = !disabled && i && i != 2 && i != 3 && latches < latch_limit;
        latches += latched;
#define MW(range) (0 ? range)
        CHECK(bit(NVCEC0_QMDV05_00_WAIT_ON_LATCH_VALID) == latched);
        CHECK(bit(NVCEC0_QMDV05_00_LATCH_ACQUIRE_INVALIDATE_SHADER_DATA_CACHE) == latched);
        CHECK(bit(NVCEC0_QMDV05_00_LATCH_ACQUIRE_INVALIDATE_TEXTURE_DATA_CACHE) == latched);
        CHECK(bit(NVCEC0_QMDV05_00_INVALIDATE_SHADER_DATA_CACHE) == !(latched && reuse));
        CHECK(bit(NVCEC0_QMDV05_00_INVALIDATE_TEXTURE_DATA_CACHE) == !(latched && reuse));
#undef MW
        address += graph->nodes[i].record_bytes();
    }
    CHECK(latches == (disabled ? 0u : latch_limit));
    OK(cudaGraphExecDestroy(exec));
    OK(cudaGraphDestroy(graph));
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
    // Submit both eager producers and their independent tails before
    // consuming either signal. Exercise QMD and pushbuffer ring wrap.
    for (unsigned i = 1; i < steps; i += 2u) {
        db->source = i;
        transfer(&db->via, &db->source);
        OK(direct::signal(stream, &db->ready, &db->base, i + 1u));
        transfer(&db->result, &db->via);
        OK(direct::kick());
        transfer(&db->independent, &db->result);
        OK(direct::signal(stream, &db->ready, &db->base, i + 2u));
        wait_for(db, i + 1u, stream);
        CHECK(db->via == i);
        wait_for(db, i + 2u, stream);
        CHECK(db->independent == i);
    }
    OK(cudaStreamSynchronize(stream));
    db->ready = 0;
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
    // 342 pairs of producer QMDs, 171 independent tails and 513 PBs.
    const size_t records = 855u * 1536u;
    const size_t control = 256u + 513u * 256u;
    CHECK(direct::graph_pinned_bytes(graph) == ((records + 4095u) & ~size_t(4095u)) +
                                               ((control + 4095u) & ~size_t(4095u)));
    OK(cudaGraphInstantiate(&exec, graph, 0));
    cudaGraphExec_t pass = nullptr;
    OK(cudaGraphInstantiate(&pass, graph, direct::graphWholePass));
    OK(cudaGraphDestroy(graph));
    const char *stepped = std::getenv("S16_DIRECT_STEPPED");
    CHECK(!direct::graph_presubmitted(exec));
    CHECK(direct::graph_presubmitted(pass) == (!stepped || !*stepped || !std::strcmp(stepped, "0")));
    for (auto replay : {pass, exec}) {
        const bool presubmit = direct::graph_presubmitted(replay);
        if (presubmit) {
            // No PB may be published if a pass would straddle low-word wrap.
            db->base = UINT32_MAX - steps;
            CHECK(cudaGraphLaunch(replay, stream) == cudaErrorInvalidValue);
            CHECK(cudaGetLastError() == cudaErrorInvalidValue);
            db->done = UINT32_MAX;
        }
        db->ready = 0;
        for (unsigned repeat = 1; repeat <= 10; ++repeat) {
            db->base = (1ULL << 32) + 1024 * repeat;
            if (presubmit && repeat == 10) db->base = (2ULL << 32) - steps - 2;
            db->source = db->base + 1;
            OK(cudaGraphLaunch(replay, stream));
            if (repeat == 1) {
                // No other submission or synchronous wait may consume this
                // graph's reserved slots while it needs host acknowledgements.
                CHECK(cudaGraphLaunch(replay, stream) == cudaErrorIllegalState);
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
                if (presubmit) {
                    if (i == 1) {
                        CHECK(direct::finish_segments(&db->done) == cudaErrorIllegalState);
                        CHECK(cudaGetLastError() == cudaErrorIllegalState);
                    }
                    __atomic_store_n(&db->done, target, __ATOMIC_RELEASE);
                } else {
                    OK(direct::advance_segment(&db->done, target));
                }
            }
            wait_for(db, db->base + steps + 1, stream);
            if (presubmit) OK(direct::finish_segments(&db->done));
            OK(cudaStreamSynchronize(stream));
        }
    }
    OK(cudaGraphExecDestroy(pass));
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
    std::puts("512-step whole pass and stepped replay, overlap, empty segments, ring wrap and prefix abort passed");
}

// Run last. A pre-submitted command stream cannot withdraw an unexecuted
// suffix. This test leaves the retired prefix mapped until channel teardown.
void test_presubmit_abort() {
    CHECK(!direct::queue_poisoned());
    Doorbell *db = nullptr;
    OK(cudaHostAlloc(&db, 4096, cudaHostAllocMapped));
    *db = {};
    OK(cudaStreamBeginCapture(nullptr, cudaStreamCaptureModeThreadLocal));
    OK(direct::signal(nullptr, &db->ready, &db->base, 1));
    OK(cudaMemsetAsync(&db->independent, 0x34, sizeof(u64), nullptr));
    OK(direct::acquire(nullptr, &db->done, &db->base, 1));
    OK(cudaMemsetAsync(&db->result, 0x56, sizeof(u64), nullptr));
    OK(direct::signal(nullptr, &db->ready, &db->base, 2));
    cudaGraph_t graph = nullptr;
    cudaGraphExec_t pass = nullptr;
    OK(cudaStreamEndCapture(nullptr, &graph));
    OK(cudaGraphInstantiate(&pass, graph, direct::graphWholePass));
    OK(cudaGraphDestroy(graph));
    OK(cudaGraphLaunch(pass, nullptr));
    if (direct::graph_presubmitted(pass)) {
        CHECK(direct::abort_segments(&db->done) == cudaErrorLaunchFailure);
        CHECK(direct::queue_poisoned());
        CHECK(cudaGetLastError() == cudaErrorLaunchFailure);
        CHECK(db->ready == 1 && db->done == 0 && db->result == 0);
        CHECK(db->independent == 0x3434343434343434ULL);
        CHECK(cudaStreamSynchronize(nullptr) == cudaErrorLaunchFailure);
        CHECK(cudaGetLastError() == cudaErrorLaunchFailure);
        CHECK(cudaGraphExecDestroy(pass) == cudaErrorLaunchFailure);
        CHECK(cudaGetLastError() == cudaErrorLaunchFailure);
        std::puts("Pre-submitted collective abort drained the producer and stopped the queue");
    } else {
        OK(direct::abort_segments(&db->done));
        CHECK(!direct::queue_poisoned());
        OK(cudaStreamSynchronize(nullptr));
        CHECK(db->ready == 1 && db->done == 0 && db->result == 0);
        CHECK(db->independent == 0x3434343434343434ULL);
        OK(cudaGraphExecDestroy(pass));
        OK(cudaFreeHost(db));
    }
}
} // namespace

int main() {
    OK(cudaSetDevice(0));
    constexpr size_t bytes = 2u << 20;
    Doorbell *db = nullptr;
    OK(cudaHostAlloc(&db, bytes, cudaHostAllocMapped));
    *db = {};
    test_graph_l1(db);
    test_mr(db, bytes);
    test_upload();
    test_elastic();
    test_graph(db);
    test_coherent(false);
    if (direct::force_cached_requested()) test_coherent(true);
    audit_maps();
    OK(cudaFreeHost(db));
    test_presubmit_abort();
    std::printf("PASS test_direct (%zu packaged entries, queue and copy smoke, "
                "zero CUDA/NVIDIA library mappings)\n", direct::kernel_count);
}
