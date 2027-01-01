#include "s16_pack_loader.hpp"

#include <algorithm>
#include <atomic>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <fcntl.h>
#include <limits>
#include <string>
#include <sys/stat.h>
#include <sys/statvfs.h>
#include <thread>
#include <unistd.h>
#include <utility>
#include <vector>

namespace s16::pack {

/* ============================================================================
 * 1. Self-Contained FIPS 180-4 SHA-256 & spark-00 Root-Disk Guard
 * ============================================================================ */

namespace {

inline uint32_t rotr32(uint32_t x, uint32_t n) noexcept {
    return (x >> n) | (x << (32u - n));
}

void* default_slab_alloc(size_t bytes, size_t alignment, void*) {
    if (bytes == 0u) return nullptr;
    const size_t align = std::max<size_t>(alignment, sizeof(void*));
    void* p = nullptr;
    if (::posix_memalign(&p, align, bytes) != 0) return nullptr;
    return p;
}

void default_slab_free(void* ptr, size_t, void*) {
    std::free(ptr);
}

bool default_slab_copy(void* dst, const void* src, size_t bytes, void*) {
    if (bytes > 0u) std::memcpy(dst, src, bytes);
    return true;
}

bool default_slab_sync(void*) {
    return true;
}

struct ScopedFd {
    int fd = -1;
    explicit ScopedFd(int f = -1) noexcept : fd(f) {}
    ~ScopedFd() { reset(); }
    ScopedFd(const ScopedFd&) = delete;
    ScopedFd& operator=(const ScopedFd&) = delete;
    void reset(int f = -1) noexcept {
        if (fd >= 0) ::close(fd);
        fd = f;
    }
};

struct ScopedAlignedBuf {
    uint8_t* ptr = nullptr;
    ~ScopedAlignedBuf() { std::free(ptr); }
    bool alloc(size_t align, size_t bytes) noexcept {
        std::free(ptr);
        ptr = nullptr;
        if (bytes == 0u) return true;
        void* p = nullptr;
        if (::posix_memalign(&p, align, bytes) != 0 || !p) return false;
        ptr = static_cast<uint8_t*>(p);
        return true;
    }
};

ssize_t pread_full(int fd, void* dst, size_t nbytes, off_t offset) noexcept {
    uint8_t* out = static_cast<uint8_t*>(dst);
    size_t done  = 0u;
    while (done < nbytes) {
        const ssize_t r = ::pread(fd, out + done, nbytes - done, offset + static_cast<off_t>(done));
        if (r < 0) {
            if (errno == EINTR) continue;
            return -1;
        }
        if (r == 0) break;
        done += static_cast<size_t>(r);
    }
    return static_cast<ssize_t>(done);
}

void drop_os_page_cache_range(int fd, off_t offset, off_t len) noexcept {
#if defined(POSIX_FADV_DONTNEED) && !defined(__APPLE__)
    (void)::posix_fadvise(fd, offset, len, POSIX_FADV_DONTNEED);
#else
    (void)fd;
    (void)offset;
    (void)len;
#endif
}

uint64_t compute_layout_fnv1a64(
    const S16PackHeader& hdr,
    const std::vector<S16TensorEntry>& entries) noexcept
{
    uint64_t h = 14695981039346656037ULL;
    auto mix_bytes = [&](const void* data, size_t n) noexcept {
        const auto* b = static_cast<const uint8_t*>(data);
        for (size_t i = 0u; i < n; ++i) {
            h ^= static_cast<uint64_t>(b[i]);
            h *= 1099511628211ULL;
        }
    };
    auto mix_u32 = [&](uint32_t v) noexcept { mix_bytes(&v, sizeof(v)); };
    auto mix_u64 = [&](uint64_t v) noexcept { mix_bytes(&v, sizeof(v)); };

    mix_u32(hdr.version);
    mix_u32(hdr.world_size);
    mix_u32(hdr.ep_size);
    mix_u32(hdr.moe_tp_size);
    mix_u32(hdr.num_layers);
    mix_u32(hdr.hidden_size);
    mix_u32(hdr.num_experts);
    mix_u32(hdr.num_tensors);
    mix_u32(hdr.flags);

    /* Hash rank-invariant structural geometry of every tensor entry */
    for (const auto& e : entries) {
        mix_u32(e.dtype);
        mix_u32(e.section);
        mix_u32(static_cast<uint32_t>(e.layer_idx));
        mix_u32(e.ndim);
        mix_u32(e.flags & ~S16_TENSOR_FLAG_INLINE_W2_DESC);
        for (int i = 0; i < 4; ++i) mix_u64(e.shape[i]);
        for (int i = 0; i < 2; ++i) mix_u64(e.global_shape[i]);
        if (e.expert_idx < 0) {
            const size_t nlen = ::strnlen(e.name, sizeof(e.name));
            mix_bytes(e.name, nlen);
        }
    }
    return h;
}

} // namespace

void Sha256::reset() noexcept {
    state_[0] = 0x6a09e667u;
    state_[1] = 0xbb67ae85u;
    state_[2] = 0x3c6ef372u;
    state_[3] = 0xa54ff53au;
    state_[4] = 0x510e527fu;
    state_[5] = 0x9b05688cu;
    state_[6] = 0x1f83d9abu;
    state_[7] = 0x5be0cd19u;
    bitlen_   = 0ULL;
    buflen_   = 0u;
}

void Sha256::transform(const uint8_t block[64]) noexcept {
    static constexpr uint32_t K[64] = {
        0x428a2f98u, 0x71374491u, 0xb5c0fbcfu, 0xe9b5dba5u,
        0x3956c25bu, 0x59f111f1u, 0x923f82a4u, 0xab1c5ed5u,
        0xd807aa98u, 0x12835b01u, 0x243185beu, 0x550c7dc3u,
        0x72be5d74u, 0x80deb1feu, 0x9bdc06a7u, 0xc19bf174u,
        0xe49b69c1u, 0xefbe4786u, 0x0fc19dc6u, 0x240ca1ccu,
        0x2de92c6fu, 0x4a7484aau, 0x5cb0a9dcu, 0x76f988dau,
        0x983e5152u, 0xa831c66du, 0xb00327c8u, 0xbf597fc7u,
        0xc6e00bf3u, 0xd5a79147u, 0x06ca6351u, 0x14292967u,
        0x27b70a85u, 0x2e1b2138u, 0x4d2c6dfcu, 0x53380d13u,
        0x650a7354u, 0x766a0abbu, 0x81c2c92eu, 0x92722c85u,
        0xa2bfe8a1u, 0xa81a664bu, 0xc24b8b70u, 0xc76c51a3u,
        0xd192e819u, 0xd6990624u, 0xf40e3585u, 0x106aa070u,
        0x19a4c116u, 0x1e376c08u, 0x2748774cu, 0x34b0bcb5u,
        0x391c0cb3u, 0x4ed8aa4au, 0x5b9cca4fu, 0x682e6ff3u,
        0x748f82eeu, 0x78a5636fu, 0x84c87814u, 0x8cc70208u,
        0x90befffau, 0xa4506cebu, 0xbef9a3f7u, 0xc67178f2u
    };

    uint32_t w[64];
    for (int i = 0; i < 16; ++i) {
        w[i] = (static_cast<uint32_t>(block[4 * i]) << 24u) |
               (static_cast<uint32_t>(block[4 * i + 1]) << 16u) |
               (static_cast<uint32_t>(block[4 * i + 2]) << 8u) |
               static_cast<uint32_t>(block[4 * i + 3]);
    }
    for (int i = 16; i < 64; ++i) {
        const uint32_t s0 = rotr32(w[i - 15], 7u) ^ rotr32(w[i - 15], 18u) ^ (w[i - 15] >> 3u);
        const uint32_t s1 = rotr32(w[i - 2], 17u) ^ rotr32(w[i - 2], 19u) ^ (w[i - 2] >> 10u);
        w[i] = w[i - 16] + s0 + w[i - 7] + s1;
    }

    uint32_t a = state_[0], b = state_[1], c = state_[2], d = state_[3];
    uint32_t e = state_[4], f = state_[5], g = state_[6], h = state_[7];
    for (int i = 0; i < 64; ++i) {
        const uint32_t S1  = rotr32(e, 6u) ^ rotr32(e, 11u) ^ rotr32(e, 25u);
        const uint32_t ch  = (e & f) ^ ((~e) & g);
        const uint32_t t1  = h + S1 + ch + K[i] + w[i];
        const uint32_t S0  = rotr32(a, 2u) ^ rotr32(a, 13u) ^ rotr32(a, 22u);
        const uint32_t maj = (a & b) ^ (a & c) ^ (b & c);
        const uint32_t t2  = S0 + maj;
        h = g;
        g = f;
        f = e;
        e = d + t1;
        d = c;
        c = b;
        b = a;
        a = t1 + t2;
    }
    state_[0] += a;
    state_[1] += b;
    state_[2] += c;
    state_[3] += d;
    state_[4] += e;
    state_[5] += f;
    state_[6] += g;
    state_[7] += h;
}

void Sha256::update(const void* data, size_t len) noexcept {
    if (!data || len == 0u) return;
    const auto* bytes = static_cast<const uint8_t*>(data);
    size_t i = 0u;
    if (buflen_ > 0u) {
        while (i < len && buflen_ < 64u) {
            buf_[buflen_++] = bytes[i++];
        }
        if (buflen_ == 64u) {
            transform(buf_);
            bitlen_ += 512ULL;
            buflen_ = 0u;
        }
    }
    while (i + 64u <= len) {
        transform(bytes + i);
        bitlen_ += 512ULL;
        i += 64u;
    }
    while (i < len) {
        buf_[buflen_++] = bytes[i++];
    }
}

void Sha256::finish(uint8_t out_digest[32]) noexcept {
    bitlen_ += static_cast<uint64_t>(buflen_) * 8ULL;
    buf_[buflen_++] = 0x80u;
    if (buflen_ > 56u) {
        while (buflen_ < 64u) buf_[buflen_++] = 0u;
        transform(buf_);
        buflen_ = 0u;
    }
    while (buflen_ < 56u) buf_[buflen_++] = 0u;
    for (int i = 7; i >= 0; --i) {
        buf_[buflen_++] = static_cast<uint8_t>((bitlen_ >> (i * 8)) & 0xFFu);
    }
    transform(buf_);
    for (int i = 0; i < 8; ++i) {
        out_digest[4 * i + 0] = static_cast<uint8_t>((state_[i] >> 24u) & 0xFFu);
        out_digest[4 * i + 1] = static_cast<uint8_t>((state_[i] >> 16u) & 0xFFu);
        out_digest[4 * i + 2] = static_cast<uint8_t>((state_[i] >> 8u) & 0xFFu);
        out_digest[4 * i + 3] = static_cast<uint8_t>(state_[i] & 0xFFu);
    }
}

void Sha256::hash_bytes(const void* data, size_t len, uint8_t out_digest[32]) noexcept {
    Sha256 h;
    h.update(data, len);
    h.finish(out_digest);
}

std::string Sha256::to_hex(const uint8_t digest[32]) {
    static constexpr char kHex[] = "0123456789abcdef";
    std::string s(64u, '0');
    for (size_t i = 0u; i < 32u; ++i) {
        s[2u * i]      = kHex[(digest[i] >> 4u) & 0x0Fu];
        s[2u * i + 1u] = kHex[digest[i] & 0x0Fu];
    }
    return s;
}

bool check_root_disk_free_space_guard(
    const char* dir_or_file_path,
    uint64_t min_free_bytes,
    uint64_t* out_avail_bytes,
    std::string* out_err)
{
    if (!dir_or_file_path || dir_or_file_path[0] == '\0') {
        if (out_err) *out_err = "Disk preflight check: empty path";
        return false;
    }

    std::string probe_path(dir_or_file_path);
    struct stat st{};
    if (::stat(probe_path.c_str(), &st) != 0) {
        const size_t slash = probe_path.find_last_of('/');
        probe_path = (slash == std::string::npos) ? "." : (slash == 0u ? "/" : probe_path.substr(0u, slash));
    }

    struct statvfs vfs{};
    if (::statvfs(probe_path.c_str(), &vfs) != 0) {
        if (out_err) *out_err = "statvfs failed on path: " + probe_path;
        return false;
    }

    const uint64_t block_sz = (vfs.f_frsize > 0u) ? static_cast<uint64_t>(vfs.f_frsize)
                                                  : static_cast<uint64_t>(vfs.f_bsize);
    const uint64_t avail    = static_cast<uint64_t>(vfs.f_bavail) * block_sz;
    if (out_avail_bytes) *out_avail_bytes = avail;

    if (avail < min_free_bytes) {
        if (out_err) {
            *out_err = "Disk free-space guard tripped on '" + probe_path + "': available " +
                       std::to_string(avail) + " B < required " + std::to_string(min_free_bytes) +
                       " B (spark-00 24.4 GiB root disk guard)";
        }
        return false;
    }
    return true;
}

uint64_t compute_pack_startup_digest(const S16PackHeader& hdr) noexcept {
    uint64_t h = 14695981039346656037ULL ^ hdr.layout_digest;
    for (size_t i = 0u; i < 32u; ++i) {
        h ^= static_cast<uint64_t>(hdr.checkpoint_sha256[i]);
        h *= 1099511628211ULL;
    }
    return h;
}

uint64_t include_companion_digest(uint64_t main_digest, const S16PackHeader& companion) noexcept {
    const uint64_t digest = compute_pack_startup_digest(companion);
    for (unsigned shift = 0; shift < 64u; shift += 8u) {
        main_digest ^= (digest >> shift) & 0xffu;
        main_digest *= 1099511628211ULL;
    }
    return main_digest;
}

/* ============================================================================
 * 2. PackVmmLoader Implementation
 * ============================================================================ */

PackVmmLoader::PackVmmLoader(PackVmmLoader&& o) noexcept
    : loaded_(o.loaded_),
      header_(o.header_),
      entries_(std::move(o.entries_)),
      name_to_idx_(std::move(o.name_to_idx_)),
      slab_ptr_(o.slab_ptr_),
      slab_bytes_(o.slab_bytes_),
      hooks_(o.hooks_),
      windows_streamed_(o.windows_streamed_)
{
    o.loaded_           = false;
    o.slab_ptr_         = nullptr;
    o.slab_bytes_       = 0u;
    o.windows_streamed_ = 0ULL;
}

PackVmmLoader& PackVmmLoader::operator=(PackVmmLoader&& o) noexcept {
    if (this != &o) {
        close();
        loaded_             = o.loaded_;
        header_             = o.header_;
        entries_            = std::move(o.entries_);
        name_to_idx_        = std::move(o.name_to_idx_);
        slab_ptr_           = o.slab_ptr_;
        slab_bytes_         = o.slab_bytes_;
        hooks_              = o.hooks_;
        windows_streamed_   = o.windows_streamed_;
        o.loaded_           = false;
        o.slab_ptr_         = nullptr;
        o.slab_bytes_       = 0u;
        o.windows_streamed_ = 0ULL;
    }
    return *this;
}

void PackVmmLoader::close() noexcept {
    if (slab_ptr_) {
        if (hooks_.free_fn) {
            hooks_.free_fn(slab_ptr_, slab_bytes_, hooks_.user_ctx);
        } else {
            default_slab_free(slab_ptr_, slab_bytes_, nullptr);
        }
    }
    slab_ptr_         = nullptr;
    slab_bytes_       = 0u;
    loaded_           = false;
    header_           = S16PackHeader{};
    entries_.clear();
    name_to_idx_.clear();
    windows_streamed_ = 0ULL;
}

namespace {

s16_status_t validate_header_and_entries(
    const S16PackHeader& hdr,
    const std::vector<S16TensorEntry>& entries,
    uint64_t actual_total_bytes,
    std::unordered_map<std::string, size_t>& out_name_map,
    std::string* out_err)
{
    if (std::memcmp(hdr.magic, S16_PACK_MAGIC_STR, 8u) != 0) {
        if (out_err) *out_err = "Invalid .s16p magic (expected S16PACK1)";
        return S16_ERR_PACK_CORRUPT;
    }
    if (hdr.version != S16_PACK_VERSION) {
        if (out_err) *out_err = "Unsupported .s16p version";
        return S16_ERR_ABI_MISMATCH;
    }
    if (hdr.world_size == 0u || hdr.world_size > S16_MAX_WORLD_SIZE || hdr.rank >= hdr.world_size) {
        if (out_err) *out_err = "Invalid world_size/rank in S16PackHeader";
        return S16_ERR_PACK_CORRUPT;
    }
    if (hdr.ep_size == 0u || hdr.moe_tp_size == 0u ||
        hdr.ep_rank >= hdr.ep_size || hdr.moe_tp_rank >= hdr.moe_tp_size ||
        (hdr.ep_size * hdr.moe_tp_size) != hdr.world_size) {
        if (out_err) *out_err = "Invalid EP x MoE-TP geometry in S16PackHeader";
        return S16_ERR_PACK_CORRUPT;
    }
    if (hdr.reserved_zero != 0ULL || hdr.directory_offset != sizeof(S16PackHeader)) {
        if (out_err) *out_err = "Corrupt S16PackHeader reserved_zero or directory_offset";
        return S16_ERR_PACK_CORRUPT;
    }
    const uint64_t expected_data_off = s16_pack_compute_data_offset(hdr.num_tensors);
    if (hdr.data_offset < expected_data_off || (hdr.data_offset % S16_PACK_DATA_ALIGN) != 0ULL) {
        if (out_err) *out_err = "S16PackHeader data_offset is not 64 KiB aligned";
        return S16_ERR_PACK_CORRUPT;
    }
    if (hdr.total_file_bytes != actual_total_bytes || hdr.total_file_bytes < hdr.data_offset) {
        if (out_err) *out_err = "S16PackHeader total_file_bytes mismatch";
        return S16_ERR_PACK_CORRUPT;
    }
    if (entries.size() != hdr.num_tensors) {
        if (out_err) *out_err = "Tensor directory count mismatch";
        return S16_ERR_PACK_CORRUPT;
    }

    if (compute_layout_fnv1a64(hdr, entries) != hdr.layout_digest) {
        if (out_err) *out_err = "Tensor directory layout digest mismatch";
        return S16_ERR_PACK_CORRUPT;
    }

    std::vector<std::pair<uint64_t, uint64_t>> ranges;
    ranges.reserve(entries.size());
    out_name_map.clear();
    out_name_map.reserve(entries.size());

    for (size_t i = 0u; i < entries.size(); ++i) {
        const auto& e = entries[i];
        const size_t nlen = ::strnlen(e.name, sizeof(e.name));
        if (nlen == 0u || nlen >= sizeof(e.name)) {
            if (out_err) *out_err = "Invalid or unterminated tensor name at index " + std::to_string(i);
            return S16_ERR_PACK_CORRUPT;
        }
        if (e.dtype == S16_DTYPE_INVALID || e.section == S16_SEC_INVALID ||
            e.ndim == 0u || e.ndim > 4u) {
            if (out_err) *out_err = "Invalid dtype/section/ndim on tensor " + std::string(e.name, nlen);
            return S16_ERR_PACK_CORRUPT;
        }
        if (e.offset < hdr.data_offset || (e.offset % S16_PACK_TENSOR_ALIGN) != 0ULL) {
            if (out_err) *out_err = "Tensor offset is not 256B TMA-aligned: " + std::string(e.name, nlen);
            return S16_ERR_PACK_CORRUPT;
        }
        if (e.offset > hdr.total_file_bytes || e.nbytes > hdr.total_file_bytes - e.offset) {
            if (out_err) *out_err = "Tensor payload out of file bounds: " + std::string(e.name, nlen);
            return S16_ERR_PACK_CORRUPT;
        }
        if (e.nbytes) ranges.emplace_back(e.offset, e.offset + e.nbytes);
        const std::string key(e.name, nlen);
        if (!out_name_map.emplace(key, i).second) {
            if (out_err) *out_err = "Duplicate tensor name in .s16p: " + key;
            return S16_ERR_PACK_CORRUPT;
        }
    }
    // In-place conversion cannot safely overwrite an aliased tensor.
    std::sort(ranges.begin(), ranges.end());
    for (size_t i = 1; i < ranges.size(); ++i) {
        if (ranges[i].first < ranges[i - 1].second) {
            if (out_err) *out_err = "Overlapping tensor payloads";
            return S16_ERR_PACK_CORRUPT;
        }
    }
    return S16_OK;
}

bool verify_entries_sha256_parallel(
    const std::vector<S16TensorEntry>& entries,
    uint64_t data_offset,
    const uint8_t* slab_base,
    uint32_t requested_threads,
    uint32_t section_mask,
    std::string* out_err)
{
    if (entries.empty()) return true;

    uint32_t hw = std::thread::hardware_concurrency();
    if (hw == 0u) hw = 4u;
    uint32_t nthreads = (requested_threads > 0u) ? requested_threads : std::min<uint32_t>(hw, 16u);
    nthreads = std::min<uint32_t>(nthreads, static_cast<uint32_t>(entries.size()));
    if (nthreads == 0u) nthreads = 1u;

    std::atomic<size_t> next_idx{0u};
    std::atomic<int32_t> failed_idx{-1};

    auto worker = [&]() {
        while (failed_idx.load(std::memory_order_relaxed) < 0) {
            const size_t i = next_idx.fetch_add(1u, std::memory_order_relaxed);
            if (i >= entries.size()) break;
            const auto& e = entries[i];
            if ((section_mask & (1u << e.section)) == 0u) continue;

            const uint8_t* payload = slab_base + (e.offset - data_offset);
            uint8_t digest[32]{};
            Sha256::hash_bytes(payload, static_cast<size_t>(e.nbytes), digest);
            if (std::memcmp(digest, e.sha256, 32u) != 0) {
                int32_t expected = -1;
                failed_idx.compare_exchange_strong(
                    expected, static_cast<int32_t>(i), std::memory_order_relaxed);
                break;
            }
        }
    };

    if (nthreads == 1u) {
        worker();
    } else {
        std::vector<std::thread> pool;
        pool.reserve(nthreads);
        for (uint32_t t = 0u; t < nthreads; ++t) {
            pool.emplace_back(worker);
        }
        for (auto& th : pool) th.join();
    }

    const int32_t bad = failed_idx.load(std::memory_order_relaxed);
    if (bad >= 0) {
        if (out_err) {
            const auto& be = entries[static_cast<size_t>(bad)];
            *out_err = "SHA-256 verification mismatch on tensor '" +
                       std::string(be.name, ::strnlen(be.name, sizeof(be.name))) + "'";
        }
        return false;
    }
    return true;
}

} // namespace

s16_status_t PackVmmLoader::load_file(
    const char* path,
    const PackLoadOptions& opts,
    std::string* out_err)
{
    close();
    if (!path || path[0] == '\0') {
        if (out_err) *out_err = "PackVmmLoader::load_file: null/empty path";
        return S16_ERR_INVALID_ARG;
    }

    /* Open with O_DIRECT on Linux (with automatic fallback for tmpfs/overlayfs)
     * and F_NOCACHE on macOS Darwin to guarantee zero OS Page Cache bloat! */
    int open_flags = O_RDONLY;
#if defined(__linux__) && defined(O_DIRECT)
    if (opts.use_direct_io) {
        open_flags |= O_DIRECT;
    }
#endif
    ScopedFd fd(::open(path, open_flags));
#if defined(__linux__) && defined(O_DIRECT)
    bool using_linux_odirect = (fd.fd >= 0) && ((open_flags & O_DIRECT) != 0);
    if (fd.fd < 0 && opts.use_direct_io) {
        fd.reset(::open(path, O_RDONLY));
        using_linux_odirect = false;
    }
#else
    constexpr bool using_linux_odirect = false;
#endif
    if (fd.fd < 0) {
        if (out_err) *out_err = std::string("Failed to open .s16p file: ") + path;
        return S16_ERR_IO;
    }
#if defined(__APPLE__) && defined(F_NOCACHE)
    if (opts.use_direct_io) {
        (void)::fcntl(fd.fd, F_NOCACHE, 1);
    }
#endif

    struct stat st{};
    if (::fstat(fd.fd, &st) != 0 || st.st_size < static_cast<off_t>(sizeof(S16PackHeader))) {
        if (out_err) *out_err = "Invalid .s16p file size";
        return S16_ERR_PACK_CORRUPT;
    }
    const uint64_t file_size = static_cast<uint64_t>(st.st_size);

    /* Read header + tensor directory using a separate unbuffered descriptor if O_DIRECT requires
     * block-multiple reads for small metadata, or aligned metadata bounce buffer! */
    S16PackHeader hdr{};
    {
        ScopedAlignedBuf meta_blk;
        if (!meta_blk.alloc(S16_PACK_DATA_ALIGN, S16_PACK_DATA_ALIGN)) {
            return S16_ERR_OOM_UMA_FLOOR;
        }
        const size_t first_read = static_cast<size_t>(
            std::min<uint64_t>(S16_PACK_DATA_ALIGN, file_size));
        ScopedFd meta_fd(using_linux_odirect ? ::open(path, O_RDONLY) : -1);
        const int rfd = (meta_fd.fd >= 0) ? meta_fd.fd : fd.fd;
        if (pread_full(rfd, meta_blk.ptr, first_read, 0) != static_cast<ssize_t>(first_read)) {
            if (out_err) *out_err = "Failed reading S16PackHeader";
            return S16_ERR_IO;
        }
        std::memcpy(&hdr, meta_blk.ptr, sizeof(S16PackHeader));

        if (std::memcmp(hdr.magic, S16_PACK_MAGIC_STR, 8u) != 0) {
            if (out_err) *out_err = "Invalid .s16p magic";
            return S16_ERR_PACK_CORRUPT;
        }
        const uint64_t dir_bytes = static_cast<uint64_t>(hdr.num_tensors) * sizeof(S16TensorEntry);
        if (hdr.directory_offset != sizeof(S16PackHeader) ||
            dir_bytes > file_size - sizeof(S16PackHeader)) {
            if (out_err) *out_err = "Corrupt tensor directory bounds";
            return S16_ERR_PACK_CORRUPT;
        }

        entries_.resize(hdr.num_tensors);
        if (hdr.num_tensors > 0u) {
            if (pread_full(
                    rfd,
                    entries_.data(),
                    static_cast<size_t>(dir_bytes),
                    static_cast<off_t>(hdr.directory_offset)) != static_cast<ssize_t>(dir_bytes)) {
                if (out_err) *out_err = "Failed reading S16TensorEntry directory";
                return S16_ERR_IO;
            }
        }
        drop_os_page_cache_range(rfd, 0, static_cast<off_t>(hdr.data_offset));
    }

    const s16_status_t vst = validate_header_and_entries(hdr, entries_, file_size, name_to_idx_, out_err);
    if (vst != S16_OK) {
        close();
        return vst;
    }

    hooks_ = opts.allocator;
    const SlabAllocFn alloc_fn = hooks_.alloc_fn ? hooks_.alloc_fn : default_slab_alloc;
    const SlabCopyFn  copy_fn  = hooks_.copy_fn  ? hooks_.copy_fn  : default_slab_copy;
    const SlabSyncFn  sync_fn  = hooks_.sync_fn  ? hooks_.sync_fn  : default_slab_sync;

    const size_t payload_bytes = static_cast<size_t>(hdr.total_file_bytes - hdr.data_offset);
    slab_bytes_ = payload_bytes;
    if (payload_bytes > 0u) {
        slab_ptr_ = alloc_fn(payload_bytes, S16_PACK_DATA_ALIGN, hooks_.user_ctx);
        if (!slab_ptr_) {
            close();
            if (out_err) *out_err = "Failed allocating contiguous weight slab";
            return S16_ERR_OOM_UMA_FLOOR;
        }
    }

    /* Stream payload using 64 KiB-aligned double-buffered I/O bounce windows */
    const size_t raw_win = (opts.window_bytes >= S16_PACK_DATA_ALIGN)
                               ? opts.window_bytes
                               : S16_PACK_DATA_ALIGN;
    const size_t win_cap = static_cast<size_t>(s16_pack_align_up(raw_win, S16_PACK_DATA_ALIGN));

    ScopedAlignedBuf bounce[2];
    if (payload_bytes > 0u) {
        if (!bounce[0].alloc(S16_PACK_DATA_ALIGN, win_cap) ||
            !bounce[1].alloc(S16_PACK_DATA_ALIGN, win_cap)) {
            close();
            return S16_ERR_OOM_UMA_FLOOR;
        }
    }

    /* If slab_ptr_ is non-host-readable (e.g. device-only cudaMalloc), feed incremental
     * per-tensor SHA-256 states directly from the host bounce buffers during flight! */
    std::vector<Sha256> streaming_shas;
    if (opts.verify_sha256 && !opts.host_readable_slab) {
        streaming_shas.resize(entries_.size());
    }

    auto read_aligned_window = [&](uint8_t* buf, uint64_t rel_off, size_t want) -> bool {
        const uint64_t f_off = hdr.data_offset + rel_off;
        if (using_linux_odirect && (want % 4096u) != 0u) {
            const size_t padded = static_cast<size_t>(s16_pack_align_up(want, 4096ULL));
            const ssize_t got   = pread_full(fd.fd, buf, padded, static_cast<off_t>(f_off));
            drop_os_page_cache_range(fd.fd, static_cast<off_t>(f_off), static_cast<off_t>(want));
            return got >= static_cast<ssize_t>(want);
        }
        const ssize_t got = pread_full(fd.fd, buf, want, static_cast<off_t>(f_off));
        drop_os_page_cache_range(fd.fd, static_cast<off_t>(f_off), static_cast<off_t>(want));
        return got == static_cast<ssize_t>(want);
    };

    if (payload_bytes > 0u) {
        size_t cur_off  = 0u;
        size_t cur_len  = std::min<size_t>(win_cap, payload_bytes);
        int    cur_slot = 0;

        if (!read_aligned_window(bounce[0].ptr, 0u, cur_len)) {
            close();
            if (out_err) *out_err = "I/O error reading initial .s16p window";
            return S16_ERR_IO;
        }
        windows_streamed_ = 1ULL;

        while (cur_off < payload_bytes) {
            const size_t next_off  = cur_off + cur_len;
            const size_t next_len  = (next_off < payload_bytes)
                                         ? std::min<size_t>(win_cap, payload_bytes - next_off)
                                         : 0u;
            const int    next_slot = cur_slot ^ 1;

            bool next_ok = true;
            std::thread prefetch_thread;
            if (next_len > 0u) {
                prefetch_thread = std::thread([&]() {
                    next_ok = read_aligned_window(bounce[next_slot].ptr, next_off, next_len);
                });
            }

            /* Transfer current bounce window into destination slab */
            void* dst_slice = static_cast<uint8_t*>(slab_ptr_) + cur_off;
            const bool copy_ok = copy_fn(dst_slice, bounce[cur_slot].ptr, cur_len, hooks_.user_ctx);

            if (opts.verify_sha256 && !opts.host_readable_slab) {
                const uint64_t win_lo = hdr.data_offset + cur_off;
                const uint64_t win_hi = win_lo + cur_len;
                for (size_t ti = 0u; ti < entries_.size(); ++ti) {
                    const auto& e = entries_[ti];
                    if ((opts.section_mask & (1u << e.section)) == 0u) continue;
                    const uint64_t t_lo = e.offset;
                    const uint64_t t_hi = e.offset + e.nbytes;
                    if (t_hi <= win_lo || t_lo >= win_hi) continue;
                    const uint64_t ov_lo = std::max(t_lo, win_lo);
                    const uint64_t ov_hi = std::min(t_hi, win_hi);
                    streaming_shas[ti].update(
                        bounce[cur_slot].ptr + (ov_lo - win_lo),
                        static_cast<size_t>(ov_hi - ov_lo));
                }
            }

            if (prefetch_thread.joinable()) {
                prefetch_thread.join();
                if (next_ok) ++windows_streamed_;
            }
            if (!copy_ok || !next_ok) {
                close();
                if (out_err) *out_err = "Failed streaming .s16p double-buffered window";
                return S16_ERR_IO;
            }

            cur_off  = next_off;
            cur_len  = next_len;
            cur_slot = next_slot;
        }
    }

    if (!sync_fn(hooks_.user_ctx)) {
        close();
        if (out_err) *out_err = "Slab sync hook failed";
        return S16_ERR_IO;
    }

    /* Parallel multi-threaded per-tensor SHA-256 verification */
    if (opts.verify_sha256) {
        if (opts.host_readable_slab) {
            if (!verify_entries_sha256_parallel(
                    entries_,
                    hdr.data_offset,
                    static_cast<const uint8_t*>(slab_ptr_),
                    opts.sha256_threads,
                    opts.section_mask,
                    out_err)) {
                close();
                return S16_ERR_PACK_CORRUPT;
            }
        } else {
            for (size_t ti = 0u; ti < entries_.size(); ++ti) {
                const auto& e = entries_[ti];
                if ((opts.section_mask & (1u << e.section)) == 0u) continue;
                uint8_t digest[32]{};
                streaming_shas[ti].finish(digest);
                if (std::memcmp(digest, e.sha256, 32u) != 0) {
                    if (out_err) {
                        *out_err = "Streaming SHA-256 mismatch on tensor '" +
                                   std::string(e.name, ::strnlen(e.name, sizeof(e.name))) + "'";
                    }
                    close();
                    return S16_ERR_PACK_CORRUPT;
                }
            }
        }
    }

    header_ = hdr;
    loaded_ = true;
    return S16_OK;
}

s16_status_t PackVmmLoader::init_from_buffer(
    const uint8_t* pack_bytes,
    size_t pack_len,
    const PackLoadOptions& opts,
    std::string* out_err)
{
    close();
    if (!pack_bytes || pack_len < sizeof(S16PackHeader)) {
        if (out_err) *out_err = "PackVmmLoader::init_from_buffer: buffer too small";
        return S16_ERR_PACK_CORRUPT;
    }

    S16PackHeader hdr{};
    std::memcpy(&hdr, pack_bytes, sizeof(S16PackHeader));
    if (std::memcmp(hdr.magic, S16_PACK_MAGIC_STR, 8u) != 0) {
        if (out_err) *out_err = "Invalid .s16p magic in buffer";
        return S16_ERR_PACK_CORRUPT;
    }

    const uint64_t dir_bytes = static_cast<uint64_t>(hdr.num_tensors) * sizeof(S16TensorEntry);
    if (hdr.directory_offset != sizeof(S16PackHeader) ||
        dir_bytes > pack_len - sizeof(S16PackHeader)) {
        if (out_err) *out_err = "Directory exceeds buffer bounds";
        return S16_ERR_PACK_CORRUPT;
    }

    entries_.resize(hdr.num_tensors);
    if (hdr.num_tensors > 0u) {
        std::memcpy(entries_.data(), pack_bytes + hdr.directory_offset, static_cast<size_t>(dir_bytes));
    }

    const s16_status_t vst = validate_header_and_entries(hdr, entries_, pack_len, name_to_idx_, out_err);
    if (vst != S16_OK) {
        close();
        return vst;
    }

    hooks_ = opts.allocator;
    const SlabAllocFn alloc_fn = hooks_.alloc_fn ? hooks_.alloc_fn : default_slab_alloc;
    const SlabCopyFn  copy_fn  = hooks_.copy_fn  ? hooks_.copy_fn  : default_slab_copy;
    const SlabSyncFn  sync_fn  = hooks_.sync_fn  ? hooks_.sync_fn  : default_slab_sync;

    const size_t payload_bytes = pack_len - static_cast<size_t>(hdr.data_offset);
    slab_bytes_ = payload_bytes;
    if (payload_bytes > 0u) {
        slab_ptr_ = alloc_fn(payload_bytes, S16_PACK_DATA_ALIGN, hooks_.user_ctx);
        if (!slab_ptr_) {
            close();
            return S16_ERR_OOM_UMA_FLOOR;
        }
        if (!copy_fn(slab_ptr_, pack_bytes + hdr.data_offset, payload_bytes, hooks_.user_ctx) ||
            !sync_fn(hooks_.user_ctx)) {
            close();
            return S16_ERR_IO;
        }
        windows_streamed_ = 1ULL;
    }

    if (opts.verify_sha256) {
        const uint8_t* verify_base = opts.host_readable_slab
                                         ? static_cast<const uint8_t*>(slab_ptr_)
                                         : (pack_bytes + hdr.data_offset);
        if (!verify_entries_sha256_parallel(
                entries_,
                hdr.data_offset,
                verify_base,
                opts.sha256_threads,
                opts.section_mask,
                out_err)) {
            close();
            return S16_ERR_PACK_CORRUPT;
        }
    }

    header_ = hdr;
    loaded_ = true;
    return S16_OK;
}

const S16TensorEntry* PackVmmLoader::find_entry(std::string_view name) const noexcept {
    if (!loaded_) return nullptr;
    const auto it = name_to_idx_.find(std::string(name));
    if (it == name_to_idx_.end()) return nullptr;
    return &entries_[it->second];
}

const void* PackVmmLoader::tensor_ptr(const S16TensorEntry& e) const noexcept {
    if (!loaded_ || !slab_ptr_) return nullptr;
    if (e.offset < header_.data_offset || e.offset > header_.total_file_bytes ||
        e.nbytes > header_.total_file_bytes - e.offset) {
        return nullptr;
    }
    return static_cast<const uint8_t*>(slab_ptr_) + (e.offset - header_.data_offset);
}

const void* PackVmmLoader::tensor_ptr(std::string_view name) const noexcept {
    const auto* e = find_entry(name);
    return e ? tensor_ptr(*e) : nullptr;
}

bool PackVmmLoader::validate_dspark_layout(const S16ModelConfig& cfg, uint32_t rank, uint32_t world,
                                            bool prefixed, bool& replicated_w1, std::string* out_err) const {
    const auto& h = header_;
    // pack_dspark.py emits a standalone draft model. The streaming loader
    // uses the parent geometry for both embedded and separate draft slabs.
    const bool standalone = h.num_layers == cfg.dspark_num_layers && h.hidden_size == cfg.dspark_hidden_size &&
                            !h.num_experts && h.ep_size == world && h.moe_tp_size == 1u;
    const bool embedded = h.num_layers == cfg.num_hidden_layers && h.hidden_size == cfg.hidden_size &&
                          h.num_experts == cfg.num_experts;
    if (!loaded_ || !cfg.has_dspark || !(h.flags & S16_PACK_FLAG_HAS_DSPARK) || !world || rank >= world ||
        h.rank != rank || h.world_size != world || !h.moe_tp_size || h.ep_rank != rank / h.moe_tp_size ||
        h.moe_tp_rank != rank % h.moe_tp_size || (!standalone && !embedded)) {
        if (out_err) *out_err = "DSpark rank, topology or model geometry mismatch";
        return false;
    }
    constexpr auto repl = S16_TENSOR_FLAG_REPLICATED;
    constexpr auto row = S16_TENSOR_FLAG_TP_ROW_SHARD;
    constexpr auto col = S16_TENSOR_FLAG_TP_COL_SHARD;
    auto check = [&](s16_dspark_tensor_pattern_t pat, int32_t layer, uint32_t rows, uint32_t cols, uint32_t flags) {
        const auto name = dspark_tensor_name(pat, layer, prefixed);
        const auto* e = find_entry(name);
        const uint32_t m = flags == row ? rows / world : rows;
        const uint32_t n = flags == col ? cols / world : cols;
        if (!e || !tensor_ptr(*e) || e->section != S16_SEC_DSPARK || e->layer_idx != layer ||
            e->expert_idx != -1 || e->dtype != S16_DTYPE_BF16 ||
            (e->flags != flags && !(world == 1u && e->flags == repl)) ||
            e->ndim != (cols ? 2u : 1u) || e->shape[0] != m || e->shape[1] != n ||
            e->global_shape[0] != rows || (e->global_shape[1] != cols && (cols || e->global_shape[1] != 1u)) ||
            e->nbytes != size_t(m) * std::max(1u, n) * sizeof(bf16_t)) {
            if (out_err) *out_err = "Invalid DSpark tensor layout: " + name;
            return false;
        }
        return true;
    };
    const auto* w1 = find_entry(dspark_tensor_name(S16_DSPARK_PAT_MARKOV_W1_WEIGHT, -1, prefixed));
    const bool full = w1 && w1->flags == repl;
    const auto hidden = cfg.dspark_hidden_size;
    const auto mr = cfg.dspark_markov_rank;
    const auto hd = cfg.dspark_head_dim;
    const auto q = cfg.dspark_num_q_heads * hd;
    const auto kv = cfg.dspark_num_kv_heads * hd;
    const auto mid = cfg.dspark_intermediate_size;
    if (!check(S16_DSPARK_PAT_FC_WEIGHT, -1, hidden, cfg.dspark_fusion_in_dim(), col) ||
        !check(S16_DSPARK_PAT_HIDDEN_NORM_WEIGHT, -1, hidden, 0u, repl) ||
        !check(S16_DSPARK_PAT_FINAL_NORM_WEIGHT, -1, hidden, 0u, repl) ||
        !check(S16_DSPARK_PAT_MARKOV_W1_WEIGHT, -1, cfg.vocab_size, mr, full ? repl : row) ||
        !check(S16_DSPARK_PAT_MARKOV_W2_WEIGHT, -1, cfg.vocab_size, mr, row) ||
        !check(S16_DSPARK_PAT_CONFIDENCE_PROJ_WEIGHT, -1, 1u, cfg.dspark_conf_in_dim(), repl) ||
        !check(S16_DSPARK_PAT_CONFIDENCE_PROJ_BIAS, -1, 1u, 0u, repl)) return false;
    for (uint32_t i = 0; i < cfg.dspark_num_layers; ++i) {
        if (!check(S16_DSPARK_PAT_LAYER_INPUT_LAYERNORM, i, hidden, 0u, repl) ||
            !check(S16_DSPARK_PAT_LAYER_Q_PROJ, i, q, hidden, row) ||
            !check(S16_DSPARK_PAT_LAYER_K_PROJ, i, kv, hidden, row) ||
            !check(S16_DSPARK_PAT_LAYER_V_PROJ, i, kv, hidden, row) ||
            !check(S16_DSPARK_PAT_LAYER_Q_NORM, i, hd, 0u, repl) ||
            !check(S16_DSPARK_PAT_LAYER_K_NORM, i, hd, 0u, repl) ||
            !check(S16_DSPARK_PAT_LAYER_O_PROJ, i, hidden, q, col) ||
            !check(S16_DSPARK_PAT_LAYER_POST_ATTN_LAYERNORM, i, hidden, 0u, repl) ||
            !check(S16_DSPARK_PAT_LAYER_MLP_GATE_PROJ, i, mid, hidden, row) ||
            !check(S16_DSPARK_PAT_LAYER_MLP_UP_PROJ, i, mid, hidden, row) ||
            !check(S16_DSPARK_PAT_LAYER_MLP_DOWN_PROJ, i, hidden, mid, col)) return false;
    }
    replicated_w1 = full || world == 1u;
    return true;
}

bool PackVmmLoader::validate_gpu_experts(const S16ModelConfig& cfg, int32_t layer, bool& zero_copy,
                                         std::string* out_err) const {
    if (!loaded_ || !header_.ep_size || !header_.moe_tp_size) return false;
    const auto count = cfg.num_experts / header_.ep_size;
    const auto first = header_.ep_rank * count;
    const auto mid = cfg.moe_intermediate_size / header_.moe_tp_size;
    const auto latent = cfg.routed_expert_hidden_size;
    const S16TensorEntry* base[4]{};
    zero_copy = true;
    for (uint32_t i = 0; i < count; ++i) {
        const auto expert = static_cast<int32_t>(first + i);
        auto check = [&](const S16TensorEntry* e, uint32_t rows, uint32_t cols, bool scale, bool down = false) {
            if (!e || !tensor_ptr(*e) || e->section != S16_SEC_MOE_ROUTED_MXFP4 ||
                e->layer_idx != layer || e->expert_idx != expert || e->ndim != 2u ||
                e->global_shape[0] != rows * (down ? 1u : header_.moe_tp_size) ||
                e->global_shape[1] != cols * (down ? header_.moe_tp_size : 1u) ||
                e->shape[0] != rows || e->shape[1] != cols || (e->flags & S16_TENSOR_FLAG_INLINE_W2_DESC))
                return false;
            const bool sf = (e->flags & S16_TENSOR_FLAG_SFATOM_32X4) != 0;
            if (!scale) return !sf && e->dtype == S16_DTYPE_MXFP4_E2M1X2 && e->nbytes == size_t(rows) * cols;
            if (sf != bool(header_.flags & S16_PACK_FLAG_SFATOM_SWIZZLED)) return false;
            if (sf) return e->dtype == S16_DTYPE_UE8M0_SFATOM &&
                           e->nbytes == SfAtom32x4::swizzled_size_bytes(rows, cols);
            zero_copy = false;
            return e->dtype == S16_DTYPE_UE8M0 && e->nbytes == size_t(rows) * cols;
        };
        const S16TensorEntry* planes[]{
            find_entry(k31_stacked_w13_name(layer, expert, false)),
            find_entry(k31_stacked_w13_name(layer, expert, true)),
            find_entry(k31_tensor_name(S16_PAT_MOE_EXPERT_W2_PACKED, layer, expert)),
            find_entry(k31_tensor_name(S16_PAT_MOE_EXPERT_W2_SCALE, layer, expert))};
        const bool stacked = planes[0] || planes[1];
        bool valid = check(planes[2], latent, mid / 2u, false, true) &&
                     check(planes[3], latent, mid / 32u, true, true);
        if (stacked) {
            valid = valid && check(planes[0], 2u * mid, latent / 2u, false) &&
                    check(planes[1], 2u * mid, latent / 32u, true);
        } else {
            zero_copy = false;
            auto get = [&](s16_k31_tensor_pattern_t pat) { return find_entry(k31_tensor_name(pat, layer, expert)); };
            const auto* s1 = get(S16_PAT_MOE_EXPERT_W1_SCALE);
            const auto* s3 = get(S16_PAT_MOE_EXPERT_W3_SCALE);
            valid = valid && check(get(S16_PAT_MOE_EXPERT_W1_PACKED), mid, latent / 2u, false) &&
                    check(get(S16_PAT_MOE_EXPERT_W3_PACKED), mid, latent / 2u, false) &&
                    check(s1, mid, latent / 32u, true) && check(s3, mid, latent / 32u, true) &&
                    s1->dtype == s3->dtype;
        }
        if (!valid) {
            if (out_err) *out_err = "Invalid MXFP4 expert layout on layer " + std::to_string(layer) +
                                    " expert " + std::to_string(expert);
            return false;
        }
        if (zero_copy) for (size_t p = 0; p < 4u; ++p) {
            if (!i) base[p] = planes[p];
            if (planes[p]->offset != base[p]->offset + i * base[p]->nbytes) zero_copy = false;
        }
    }
    return count != 0u;
}

bool PackVmmLoader::decode_scales_row_major(
    const S16TensorEntry& e,
    uint64_t logical_rows,
    uint64_t logical_k_blocks,
    std::vector<ue8m0_t>& out_scales) const
{
    const void* raw = tensor_ptr(e);
    if (!raw || logical_rows == 0u || logical_k_blocks == 0u) return false;

    const size_t rows = static_cast<size_t>(logical_rows);
    const size_t cols = static_cast<size_t>(logical_k_blocks);
    out_scales.assign(rows * cols, ue8m0_t{0x7Fu});

    const bool is_sfatom =
        (e.dtype == S16_DTYPE_UE8M0_SFATOM) ||
        ((e.flags & S16_TENSOR_FLAG_SFATOM_32X4) != 0u);

    /* Case A: Per-row 32-bit InlineW2ScaleDesc array (S16_DTYPE_I32 + S16_TENSOR_FLAG_INLINE_W2_DESC) */
    if (e.dtype == S16_DTYPE_I32 && (e.flags & S16_TENSOR_FLAG_INLINE_W2_DESC) != 0u) {
        if (e.nbytes < rows * sizeof(InlineW2ScaleDesc)) return false;
        const auto* descs = static_cast<const uint32_t*>(raw);
        for (size_t r = 0u; r < rows; ++r) {
            const InlineW2ScaleDesc d{descs[r]};
            if (!d.is_inline()) return false;
            for (size_t c = 0u; c < cols; ++c) {
                out_scales[r * cols + c] = d.unpack_at(static_cast<uint32_t>(c));
            }
        }
        return true;
    }

    /* Case B: Lossless Hybrid 1b/2b/raw UE8M0 row scale stream */
    if (e.dtype == S16_DTYPE_SCALE_HYBRID) {
        const auto* bytes     = static_cast<const uint8_t*>(raw);
        const size_t max_len  = static_cast<size_t>(e.nbytes);
        const size_t dec_rows = is_sfatom ? SfAtom32x4::padded_rows(rows) : rows;
        const size_t dec_cols = is_sfatom ? SfAtom32x4::padded_k_blocks(cols) : cols;

        std::vector<ue8m0_t> tmp(dec_rows * dec_cols, ue8m0_t{0x7Fu});
        size_t off = 0u;
        for (size_t r = 0u; r < dec_rows; ++r) {
            const size_t used = decode_ue8m0_row_hybrid(
                bytes + off, max_len - off, dec_cols, tmp.data() + r * dec_cols);
            if (used == 0u) return false;
            off += used;
        }
        if (off != max_len) return false;

        if (is_sfatom) {
            SfAtom32x4::unswizzle_scales(tmp.data(), rows, cols, out_scales.data());
        } else {
            out_scales = std::move(tmp);
        }
        return true;
    }

    /* Case C: Raw or SfAtom32x4 UE8M0 slab */
    if (e.dtype == S16_DTYPE_UE8M0 || e.dtype == S16_DTYPE_UE8M0_SFATOM) {
        const auto* src = static_cast<const ue8m0_t*>(raw);
        if (is_sfatom) {
            const size_t need = SfAtom32x4::swizzled_size_bytes(rows, cols);
            if (e.nbytes < need) return false;
            SfAtom32x4::unswizzle_scales(src, rows, cols, out_scales.data());
            return true;
        }
        if (e.nbytes < rows * cols) return false;
        std::memcpy(out_scales.data(), src, rows * cols * sizeof(ue8m0_t));
        return true;
    }

    return false;
}

/* ============================================================================
 * 3. PackWriter Implementation
 * ============================================================================ */

void PackWriter::reset(
    uint32_t world_size,
    uint32_t rank,
    uint32_t ep_size,
    uint32_t ep_rank,
    uint32_t moe_tp_size,
    uint32_t moe_tp_rank,
    uint32_t num_layers,
    uint32_t hidden_size,
    uint32_t num_experts,
    uint32_t pack_flags)
{
    hdr_ = S16PackHeader{};
    std::memcpy(hdr_.magic, S16_PACK_MAGIC_STR, 8u);
    hdr_.version          = S16_PACK_VERSION;
    hdr_.world_size       = world_size;
    hdr_.rank             = rank;
    hdr_.ep_size          = ep_size;
    hdr_.ep_rank          = ep_rank;
    hdr_.moe_tp_size      = moe_tp_size;
    hdr_.moe_tp_rank      = moe_tp_rank;
    hdr_.num_layers       = num_layers;
    hdr_.hidden_size      = hidden_size;
    hdr_.num_experts      = num_experts;
    hdr_.flags            = pack_flags;
    hdr_.directory_offset = sizeof(S16PackHeader);
    hdr_.reserved_zero    = 0ULL;
    custom_ckpt_sha_      = false;
    pending_.clear();
}

bool PackWriter::add_tensor(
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
    uint64_t aux_meta)
{
    if (name.empty() || name.size() >= S16_PACK_NAME_CAP || ndim == 0u || ndim > 4u) {
        return false;
    }
    if (nbytes > 0u && !data) return false;

    PendingTensor pt{};
    std::memcpy(pt.entry.name, name.data(), name.size());
    pt.entry.name[name.size()] = '\0';
    pt.entry.dtype      = static_cast<uint32_t>(dtype);
    pt.entry.section    = static_cast<uint32_t>(section);
    pt.entry.layer_idx  = layer_idx;
    pt.entry.expert_idx = expert_idx;
    pt.entry.ndim       = ndim;
    pt.entry.flags      = tensor_flags;
    for (int i = 0; i < 4; ++i) pt.entry.shape[i] = shape ? shape[i] : 0ULL;
    for (int i = 0; i < 2; ++i) pt.entry.global_shape[i] = global_shape ? global_shape[i] : 0ULL;
    pt.entry.nbytes   = nbytes;
    pt.entry.aux_meta = aux_meta;

    Sha256::hash_bytes(data, nbytes, pt.entry.sha256);
    if (nbytes > 0u) {
        const auto* src = static_cast<const uint8_t*>(data);
        pt.payload.assign(src, src + nbytes);
    }
    pending_.push_back(std::move(pt));
    return true;
}

void PackWriter::set_checkpoint_sha256(const uint8_t sha[32]) noexcept {
    std::memcpy(hdr_.checkpoint_sha256, sha, 32u);
    custom_ckpt_sha_ = true;
}

bool PackWriter::finalize_to_buffer(std::vector<uint8_t>& out_file_bytes, std::string* out_err) const {
    S16PackHeader h   = hdr_;
    h.num_tensors     = static_cast<uint32_t>(pending_.size());
    h.data_offset     = s16_pack_compute_data_offset(h.num_tensors);

    std::vector<S16TensorEntry> entries(pending_.size());
    uint64_t cursor = h.data_offset;
    for (size_t i = 0u; i < pending_.size(); ++i) {
        cursor            = s16_pack_align_up(cursor, S16_PACK_TENSOR_ALIGN);
        entries[i]        = pending_[i].entry;
        entries[i].offset = cursor;
        cursor += entries[i].nbytes;
    }
    h.total_file_bytes = s16_pack_align_up(cursor, S16_PACK_TENSOR_ALIGN);
    h.layout_digest    = compute_layout_fnv1a64(h, entries);

    if (!custom_ckpt_sha_) {
        Sha256 ckpt_sha;
        for (const auto& e : entries) {
            ckpt_sha.update(e.name, ::strnlen(e.name, sizeof(e.name)));
            ckpt_sha.update(e.sha256, 32u);
        }
        ckpt_sha.finish(h.checkpoint_sha256);
    }

    if (h.total_file_bytes > static_cast<uint64_t>(std::numeric_limits<size_t>::max())) {
        if (out_err) *out_err = "Pack exceeds host size_t capacity";
        return false;
    }

    out_file_bytes.assign(static_cast<size_t>(h.total_file_bytes), 0u);
    std::memcpy(out_file_bytes.data(), &h, sizeof(S16PackHeader));
    if (!entries.empty()) {
        std::memcpy(
            out_file_bytes.data() + h.directory_offset,
            entries.data(),
            entries.size() * sizeof(S16TensorEntry));
    }
    for (size_t i = 0u; i < pending_.size(); ++i) {
        if (!pending_[i].payload.empty()) {
            std::memcpy(
                out_file_bytes.data() + entries[i].offset,
                pending_[i].payload.data(),
                pending_[i].payload.size());
        }
    }
    return true;
}

bool PackWriter::write_to_file(
    const char* path,
    uint64_t min_free_disk_bytes,
    std::string* out_err) const
{
    if (!path || path[0] == '\0') {
        if (out_err) *out_err = "PackWriter::write_to_file: empty path";
        return false;
    }
    if (min_free_disk_bytes > 0ULL &&
        !check_root_disk_free_space_guard(path, min_free_disk_bytes, nullptr, out_err)) {
        return false;
    }

    std::vector<uint8_t> buf;
    if (!finalize_to_buffer(buf, out_err)) return false;

    ScopedFd fd(::open(path, O_WRONLY | O_CREAT | O_TRUNC, 0644));
    if (fd.fd < 0) {
        if (out_err) *out_err = std::string("Failed creating .s16p file: ") + path;
        return false;
    }
#if defined(__APPLE__) && defined(F_NOCACHE)
    (void)::fcntl(fd.fd, F_NOCACHE, 1);
#endif

    size_t written = 0u;
    while (written < buf.size()) {
        const ssize_t w = ::write(fd.fd, buf.data() + written, buf.size() - written);
        if (w < 0) {
            if (errno == EINTR) continue;
            if (out_err) *out_err = std::string("Failed writing .s16p file: ") + path;
            return false;
        }
        written += static_cast<size_t>(w);
    }
    drop_os_page_cache_range(fd.fd, 0, static_cast<off_t>(buf.size()));
    return true;
}

} // namespace s16::pack
