#include "s16_pack_loader.hpp"

#include <algorithm>
#include <atomic>
#include <cctype>
#include <cerrno>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <dirent.h>
#include <fcntl.h>
#include <limits>
#include <mutex>
#include <string>
#include <string_view>
#include <sys/stat.h>
#include <thread>
#include <unistd.h>
#include <unordered_map>
#include <utility>
#include <vector>

namespace s16::pack {

namespace {

inline constexpr size_t kDontNeedWindowBytes = (64ULL << 20); /* 64 MiB page-cache drop cadence */
inline constexpr size_t kColChunkRowBytes    = (16ULL << 20); /* 16 MiB chunked TP_COL read buf */

void* fallback_slab_alloc(size_t bytes, size_t alignment, void*) {
    if (bytes == 0u) return nullptr;
    const size_t align = std::max<size_t>(alignment, sizeof(void*));
    void* p = nullptr;
    if (::posix_memalign(&p, align, bytes) != 0) return nullptr;
    return p;
}

void fallback_slab_free(void* ptr, size_t, void*) {
    std::free(ptr);
}

bool fallback_slab_copy(void* dst, const void* src, size_t bytes, void*) {
    if (bytes > 0u) std::memcpy(dst, src, bytes);
    return true;
}

bool fallback_slab_sync(void*) {
    return true;
}

struct ScopedReadFd {
    int fd = -1;
    explicit ScopedReadFd(int f = -1) noexcept : fd(f) {}
    ~ScopedReadFd() { close_fd(); }
    ScopedReadFd(const ScopedReadFd&) = delete;
    ScopedReadFd& operator=(const ScopedReadFd&) = delete;
    ScopedReadFd(ScopedReadFd&& o) noexcept : fd(o.fd) { o.fd = -1; }
    ScopedReadFd& operator=(ScopedReadFd&& o) noexcept {
        if (this != &o) {
            close_fd();
            fd   = o.fd;
            o.fd = -1;
        }
        return *this;
    }
    void close_fd() noexcept {
        if (fd >= 0) {
            ::close(fd);
            fd = -1;
        }
    }
};

bool pread_exact(int fd, void* dst, size_t nbytes, uint64_t offset) noexcept {
    uint8_t* out = static_cast<uint8_t*>(dst);
    size_t done  = 0u;
    while (done < nbytes) {
        const ssize_t r = ::pread(
            fd, out + done, nbytes - done, static_cast<off_t>(offset + done));
        if (r < 0) {
            if (errno == EINTR) continue;
            return false;
        }
        if (r == 0) return false;
        done += static_cast<size_t>(r);
    }
    return true;
}

bool pwrite_exact(int fd, const void* src, size_t nbytes, uint64_t offset) noexcept {
    const uint8_t* in = static_cast<const uint8_t*>(src);
    size_t done       = 0u;
    while (done < nbytes) {
        const ssize_t w = ::pwrite(
            fd, in + done, nbytes - done, static_cast<off_t>(offset + done));
        if (w < 0) {
            if (errno == EINTR) continue;
            return false;
        }
        if (w == 0) return false;
        done += static_cast<size_t>(w);
    }
    return true;
}

void drop_file_page_cache(int fd, uint64_t offset, uint64_t nbytes, bool enabled) noexcept {
    if (!enabled || fd < 0) return;
#if defined(POSIX_FADV_DONTNEED) && !defined(__APPLE__)
    const uint64_t page_mask = ~static_cast<uint64_t>(4095ULL);
    const uint64_t aligned_off = offset & page_mask;
    const uint64_t aligned_len = (nbytes == 0ULL) ? 0ULL : ((offset + nbytes) - aligned_off);
    (void)::posix_fadvise(
        fd,
        static_cast<off_t>(aligned_off),
        static_cast<off_t>(aligned_len),
        POSIX_FADV_DONTNEED);
#else
    (void)offset;
    (void)nbytes;
#endif
}

int open_readonly_nocache(const std::string& path, bool drop_cache) noexcept {
    const int fd = ::open(path.c_str(), O_RDONLY);
    if (fd < 0) return -1;
#if defined(__APPLE__) && defined(F_NOCACHE)
    if (drop_cache) {
        (void)::fcntl(fd, F_NOCACHE, 1);
    }
#elif defined(POSIX_FADV_SEQUENTIAL) && !defined(__APPLE__)
    if (drop_cache) {
        (void)::posix_fadvise(fd, 0, 0, POSIX_FADV_SEQUENTIAL);
    }
#endif
    return fd;
}

bool ends_with(std::string_view s, std::string_view suffix) noexcept {
    return (s.size() >= suffix.size()) &&
           (s.substr(s.size() - suffix.size()) == suffix);
}

bool starts_with(std::string_view s, std::string_view prefix) noexcept {
    return (s.size() >= prefix.size()) &&
           (s.substr(0u, prefix.size()) == prefix);
}

/* ============================================================================
 * 1. Minimal Zero-Dependency SafeTensors Header Parser
 * ============================================================================ */

enum class StDtype : uint8_t {
    kInvalid = 0,
    kBF16    = 1,
    kF32     = 2,
    kU8      = 3,
    kI32     = 4,
    kF8E4M3  = 5
};

size_t st_dtype_elem_bytes(StDtype dt) noexcept {
    switch (dt) {
        case StDtype::kBF16:   return 2u;
        case StDtype::kF32:    return 4u;
        case StDtype::kU8:     return 1u;
        case StDtype::kI32:    return 4u;
        case StDtype::kF8E4M3: return 1u;
        default:               return 0u;
    }
}

StDtype parse_st_dtype(std::string_view s) noexcept {
    if (s == "BF16") return StDtype::kBF16;
    if (s == "F32")  return StDtype::kF32;
    if (s == "U8" || s == "UINT8" || s == "I8") return StDtype::kU8;
    if (s == "I32" || s == "U32") return StDtype::kI32;
    if (s == "F8_E4M3") return StDtype::kF8E4M3;
    return StDtype::kInvalid;
}

struct StTensorRecord {
    uint32_t file_idx      = 0u;
    StDtype  dtype         = StDtype::kInvalid;
    uint32_t ndim          = 0u;
    uint64_t shape[4]{};
    uint64_t byte_offset   = 0ULL; /* Absolute byte offset inside `.safetensors` file */
    uint64_t byte_length   = 0ULL;
    uint64_t total_elems   = 0ULL;
};

struct JsonCursor {
    const char* p   = nullptr;
    const char* end = nullptr;

    void skip_ws() noexcept {
        while (p < end && (*p == ' ' || *p == '\t' || *p == '\r' || *p == '\n')) {
            ++p;
        }
    }

    bool consume_char(char expected) noexcept {
        skip_ws();
        if (p < end && *p == expected) {
            ++p;
            return true;
        }
        return false;
    }

    bool parse_string(std::string& out) {
        skip_ws();
        if (p >= end || *p != '"') return false;
        ++p;
        out.clear();
        while (p < end) {
            const char c = *p++;
            if (c == '"') return true;
            if (c == '\\') {
                if (p >= end) return false;
                const char esc = *p++;
                switch (esc) {
                    case '"':  out.push_back('"'); break;
                    case '\\': out.push_back('\\'); break;
                    case '/':  out.push_back('/'); break;
                    case 'b':  out.push_back('\b'); break;
                    case 'f':  out.push_back('\f'); break;
                    case 'n':  out.push_back('\n'); break;
                    case 'r':  out.push_back('\r'); break;
                    case 't':  out.push_back('\t'); break;
                    case 'u': {
                        if (end - p < 4) return false;
                        p += 4;
                        out.push_back('?');
                        break;
                    }
                    default:
                        out.push_back(esc);
                        break;
                }
            } else {
                out.push_back(c);
            }
        }
        return false;
    }

    bool parse_u64(uint64_t& out) noexcept {
        skip_ws();
        if (p >= end || *p < '0' || *p > '9') return false;
        uint64_t v = 0ULL;
        while (p < end && *p >= '0' && *p <= '9') {
            const uint64_t digit = static_cast<uint64_t>(*p - '0');
            if (v > (std::numeric_limits<uint64_t>::max() - digit) / 10ULL) return false;
            v = v * 10ULL + digit;
            ++p;
        }
        out = v;
        return true;
    }

    bool skip_value() {
        skip_ws();
        if (p >= end) return false;
        const char c = *p;
        if (c == '"') {
            std::string dummy;
            return parse_string(dummy);
        }
        if (c == '{') {
            ++p;
            skip_ws();
            if (p < end && *p == '}') {
                ++p;
                return true;
            }
            while (p < end) {
                std::string k;
                if (!parse_string(k)) return false;
                if (!consume_char(':')) return false;
                if (!skip_value()) return false;
                skip_ws();
                if (p < end && *p == ',') {
                    ++p;
                    continue;
                }
                if (p < end && *p == '}') {
                    ++p;
                    return true;
                }
                return false;
            }
            return false;
        }
        if (c == '[') {
            ++p;
            skip_ws();
            if (p < end && *p == ']') {
                ++p;
                return true;
            }
            while (p < end) {
                if (!skip_value()) return false;
                skip_ws();
                if (p < end && *p == ',') {
                    ++p;
                    continue;
                }
                if (p < end && *p == ']') {
                    ++p;
                    return true;
                }
                return false;
            }
            return false;
        }
        /* Number, true, false, null */
        while (p < end && *p != ',' && *p != '}' && *p != ']' &&
               *p != ' ' && *p != '\t' && *p != '\r' && *p != '\n') {
            ++p;
        }
        return true;
    }
};

bool parse_safetensors_file_header(
    const std::string& file_path,
    uint32_t file_idx,
    std::unordered_map<std::string, StTensorRecord>& out_records,
    std::string* out_err)
{
    ScopedReadFd fd(open_readonly_nocache(file_path, false));
    if (fd.fd < 0) {
        if (out_err) *out_err = "Failed to open SafeTensors file: " + file_path;
        return false;
    }
    struct stat st{};
    if (::fstat(fd.fd, &st) != 0 || st.st_size < 16) {
        if (out_err) *out_err = "Invalid SafeTensors file size: " + file_path;
        return false;
    }
    const uint64_t file_bytes = static_cast<uint64_t>(st.st_size);

    uint8_t len_le[8]{};
    if (!pread_exact(fd.fd, len_le, 8u, 0ULL)) {
        if (out_err) *out_err = "Failed reading 8-byte SafeTensors header size: " + file_path;
        return false;
    }
    uint64_t hdr_len = 0ULL;
    for (int i = 0; i < 8; ++i) {
        hdr_len |= (static_cast<uint64_t>(len_le[i]) << (8 * i));
    }
    if (hdr_len == 0ULL || hdr_len > (128ULL << 20) || (8ULL + hdr_len) > file_bytes) {
        if (out_err) *out_err = "Corrupt SafeTensors JSON header length in: " + file_path;
        return false;
    }

    std::string json_buf(static_cast<size_t>(hdr_len), '\0');
    if (!pread_exact(fd.fd, json_buf.data(), static_cast<size_t>(hdr_len), 8ULL)) {
        if (out_err) *out_err = "Failed reading SafeTensors JSON header payload: " + file_path;
        return false;
    }
    const uint64_t data_base = 8ULL + hdr_len;

    JsonCursor cur{json_buf.data(), json_buf.data() + json_buf.size()};
    if (!cur.consume_char('{')) {
        if (out_err) *out_err = "Malformed SafeTensors JSON root object: " + file_path;
        return false;
    }
    cur.skip_ws();
    if (cur.p < cur.end && *cur.p == '}') return true;

    std::string tensor_name;
    std::string field_key;
    std::string dt_str;

    while (cur.p < cur.end) {
        if (!cur.parse_string(tensor_name) || !cur.consume_char(':')) {
            if (out_err) *out_err = "Malformed SafeTensors tensor key in: " + file_path;
            return false;
        }
        if (tensor_name == "__metadata__") {
            if (!cur.skip_value()) {
                if (out_err) *out_err = "Malformed __metadata__ in: " + file_path;
                return false;
            }
        } else {
            if (!cur.consume_char('{')) {
                if (out_err) *out_err = "Expected object for tensor " + tensor_name;
                return false;
            }
            StTensorRecord rec{};
            rec.file_idx = file_idx;
            bool got_dt = false, got_shape = false, got_offs = false;
            uint64_t off_begin = 0ULL, off_end = 0ULL;

            cur.skip_ws();
            if (cur.p < cur.end && *cur.p != '}') {
                while (cur.p < cur.end) {
                    if (!cur.parse_string(field_key) || !cur.consume_char(':')) {
                        if (out_err) *out_err = "Malformed field in tensor " + tensor_name;
                        return false;
                    }
                    if (field_key == "dtype") {
                        if (!cur.parse_string(dt_str)) return false;
                        rec.dtype = parse_st_dtype(dt_str);
                        got_dt    = true;
                    } else if (field_key == "shape") {
                        if (!cur.consume_char('[')) return false;
                        rec.ndim        = 0u;
                        rec.total_elems = 1ULL;
                        cur.skip_ws();
                        if (cur.p < cur.end && *cur.p != ']') {
                            while (cur.p < cur.end) {
                                uint64_t dim = 0ULL;
                                if (!cur.parse_u64(dim)) return false;
                                if (rec.ndim < 4u) {
                                    rec.shape[rec.ndim] = dim;
                                } else {
                                    rec.shape[3] *= dim;
                                }
                                ++rec.ndim;
                                rec.total_elems *= dim;
                                cur.skip_ws();
                                if (cur.p < cur.end && *cur.p == ',') {
                                    ++cur.p;
                                    continue;
                                }
                                break;
                            }
                        }
                        if (!cur.consume_char(']')) return false;
                        if (rec.ndim == 0u) {
                            rec.ndim     = 1u;
                            rec.shape[0] = 1ULL;
                        }
                        got_shape = true;
                    } else if (field_key == "data_offsets") {
                        if (!cur.consume_char('[') ||
                            !cur.parse_u64(off_begin) ||
                            !cur.consume_char(',') ||
                            !cur.parse_u64(off_end) ||
                            !cur.consume_char(']')) {
                            return false;
                        }
                        got_offs = true;
                    } else {
                        if (!cur.skip_value()) return false;
                    }

                    cur.skip_ws();
                    if (cur.p < cur.end && *cur.p == ',') {
                        ++cur.p;
                        continue;
                    }
                    if (cur.p < cur.end && *cur.p == '}') {
                        ++cur.p;
                        break;
                    }
                    if (out_err) *out_err = "Unexpected token in tensor descriptor " + tensor_name;
                    return false;
                }
            } else {
                ++cur.p;
            }

            if (!got_dt || !got_shape || !got_offs || off_end < off_begin ||
                data_base + off_end > file_bytes) {
                if (out_err) *out_err = "Invalid tensor bounds for " + tensor_name + " in " + file_path;
                return false;
            }
            rec.byte_offset = data_base + off_begin;
            rec.byte_length = off_end - off_begin;
            const size_t eb = st_dtype_elem_bytes(rec.dtype);
            if (eb > 0u && rec.byte_length != rec.total_elems * eb) {
                if (out_err) *out_err = "Byte length vs shape mismatch on " + tensor_name;
                return false;
            }
            out_records[tensor_name] = rec;
        }

        cur.skip_ws();
        if (cur.p < cur.end && *cur.p == ',') {
            ++cur.p;
            cur.skip_ws();
            if (cur.p < cur.end && *cur.p == '}') {
                ++cur.p;
                break;
            }
            continue;
        }
        if (cur.p < cur.end && *cur.p == '}') {
            ++cur.p;
            break;
        }
        if (out_err) *out_err = "Malformed SafeTensors root object delimiter in: " + file_path;
        return false;
    }
    return true;
}

/* ============================================================================
 * 2. SafeTensors Directory Discovery (`part16` vs Unsharded vs Single File)
 * ============================================================================ */

struct DiscoveredStFiles {
    std::vector<std::string> dense_or_all_files;
    std::vector<std::string> rank_expert_files;
    bool                     is_part16_layout = false;
};

bool discover_main_safetensors_files(
    const char* path,
    uint32_t rank,
    DiscoveredStFiles& out_files,
    std::string* out_err)
{
    out_files = DiscoveredStFiles{};
    if (!path || path[0] == '\0') {
        if (out_err) *out_err = "Empty SafeTensors path";
        return false;
    }

    struct stat st{};
    if (::stat(path, &st) != 0) {
        if (out_err) *out_err = std::string("SafeTensors path does not exist: ") + path;
        return false;
    }
    if (S_ISREG(st.st_mode)) {
        out_files.dense_or_all_files.emplace_back(path);
        return true;
    }
    if (!S_ISDIR(st.st_mode)) {
        if (out_err) *out_err = std::string("Unsupported SafeTensors path mode: ") + path;
        return false;
    }

    DIR* dir = ::opendir(path);
    if (!dir) {
        if (out_err) *out_err = std::string("Failed opening directory: ") + path;
        return false;
    }

    std::string base_dir(path);
    while (!base_dir.empty() && base_dir.back() == '/') base_dir.pop_back();

    char rank_suffix[32]{};
    std::snprintf(rank_suffix, sizeof(rank_suffix), "-r%02u.safetensors", rank);

    std::vector<std::string> dense_part16;
    std::vector<std::string> exp_rank_part16;
    std::vector<std::string> generic_st;
    bool saw_any_exp_part16 = false;

    while (struct dirent* de = ::readdir(dir)) {
        const std::string_view nm(de->d_name);
        if (!ends_with(nm, ".safetensors")) continue;
        if (starts_with(nm, "dense-n")) {
            dense_part16.push_back(base_dir + "/" + std::string(nm));
        } else if (starts_with(nm, "exp-n")) {
            saw_any_exp_part16 = true;
            if (ends_with(nm, rank_suffix)) {
                exp_rank_part16.push_back(base_dir + "/" + std::string(nm));
            }
        } else {
            generic_st.push_back(base_dir + "/" + std::string(nm));
        }
    }
    ::closedir(dir);

    std::sort(dense_part16.begin(), dense_part16.end());
    std::sort(exp_rank_part16.begin(), exp_rank_part16.end());
    std::sort(generic_st.begin(), generic_st.end());

    if (!dense_part16.empty() || saw_any_exp_part16) {
        if (dense_part16.empty()) {
            if (out_err) *out_err = "part16 directory missing dense-n*.safetensors shards";
            return false;
        }
        if (saw_any_exp_part16 && exp_rank_part16.empty()) {
            if (out_err) {
                *out_err = "part16 directory missing rank-specific exp-n*" +
                           std::string(rank_suffix) + " shards";
            }
            return false;
        }
        out_files.is_part16_layout   = true;
        out_files.dense_or_all_files = std::move(dense_part16);
        out_files.rank_expert_files  = std::move(exp_rank_part16);
        return true;
    }

    if (generic_st.empty()) {
        if (out_err) *out_err = std::string("No .safetensors files found in directory: ") + path;
        return false;
    }
    out_files.dense_or_all_files = std::move(generic_st);
    return true;
}

bool discover_dspark_safetensors_files(
    const char* path,
    std::vector<std::string>& out_files,
    std::string* out_err)
{
    out_files.clear();
    if (!path || path[0] == '\0') return false;
    struct stat st{};
    if (::stat(path, &st) != 0) {
        if (out_err) *out_err = std::string("DSpark SafeTensors path not found: ") + path;
        return false;
    }
    if (S_ISREG(st.st_mode)) {
        out_files.emplace_back(path);
        return true;
    }
    if (!S_ISDIR(st.st_mode)) {
        if (out_err) *out_err = std::string("Invalid DSpark SafeTensors path: ") + path;
        return false;
    }
    DIR* dir = ::opendir(path);
    if (!dir) {
        if (out_err) *out_err = std::string("Failed opening DSpark directory: ") + path;
        return false;
    }
    std::string base_dir(path);
    while (!base_dir.empty() && base_dir.back() == '/') base_dir.pop_back();
    while (struct dirent* de = ::readdir(dir)) {
        const std::string_view nm(de->d_name);
        if (ends_with(nm, ".safetensors")) {
            out_files.push_back(base_dir + "/" + std::string(nm));
        }
    }
    ::closedir(dir);
    std::sort(out_files.begin(), out_files.end());
    if (out_files.empty()) {
        if (out_err) *out_err = std::string("No .safetensors files found in DSpark dir: ") + path;
        return false;
    }
    return true;
}

const StTensorRecord* lookup_main_tensor(
    const std::unordered_map<std::string, StTensorRecord>& index,
    const std::string& canonical_name)
{
    auto it = index.find(canonical_name);
    if (it != index.end()) return &it->second;
    /* Also accept unprefixed `model.*` / `lm_head.weight` if a checkpoint omits `language_model.` */
    constexpr std::string_view kLmPfx = "language_model.";
    if (starts_with(canonical_name, kLmPfx)) {
        const std::string stripped(canonical_name.substr(kLmPfx.size()));
        it = index.find(stripped);
        if (it != index.end()) return &it->second;
    } else {
        it = index.find(std::string(kLmPfx) + canonical_name);
        if (it != index.end()) return &it->second;
    }
    return nullptr;
}

const StTensorRecord* lookup_dspark_tensor(
    const std::unordered_map<std::string, StTensorRecord>& index,
    s16_dspark_tensor_pattern_t pat,
    int32_t layer_idx)
{
    const std::string raw_nm = dspark_tensor_name(pat, layer_idx, false);
    auto it = index.find(raw_nm);
    if (it != index.end()) return &it->second;
    it = index.find("dspark." + raw_nm);
    if (it != index.end()) return &it->second;
    it = index.find("model." + raw_nm);
    if (it != index.end()) return &it->second;
    return nullptr;
}

/* ============================================================================
 * 3. Planned Tensor Streaming Task & Multi-Threaded Executor
 * ============================================================================ */

enum class CopyOpKind : uint8_t {
    kContigRowsBf16 = 0, /* Read contiguous rows [row_off .. row_off + row_cnt) of BF16 */
    kStridedColBf16 = 1, /* Read [rows, global_cols] BF16 -> extract cols [col_off .. col_off+col_cnt) */
    kVectorToF32    = 2, /* Read 1D/2D/3D F32 or BF16 slice [elem_off .. elem_off + elem_cnt) -> F32 */
    kExpertW13Stack = 3, /* Stack w1 [I_loc, K/2] + w3 [I_loc, K/2] -> [2*I_loc, K/2] */
    kExpertW13Scale = 4, /* Stack w1_scale + w3_scale (+ optional SfAtom32x4 swizzle) */
    kExpertW2Packed = 5, /* Copy/slice w2.weight_packed [H_lat, I_loc/2] */
    kExpertW2Scale  = 6  /* Copy/slice w2.weight_scale [H_lat, I_loc/32] (+ optional SfAtom32x4) */
};

struct StreamTask {
    size_t         entry_idx       = 0u;
    CopyOpKind     op              = CopyOpKind::kContigRowsBf16;
    const StTensorRecord* src0     = nullptr;
    const StTensorRecord* src1     = nullptr; /* Used by w13 stack (w3) */
    uint64_t       row_offset      = 0ULL;
    uint64_t       row_count       = 0ULL;
    uint64_t       global_cols     = 0ULL;
    uint64_t       col_offset      = 0ULL;
    uint64_t       col_count       = 0ULL;
    bool           swizzle_sfatom  = false;
    uint64_t       dst_slab_offset = 0ULL; /* Offset relative to hdr.data_offset */
    uint64_t       dst_nbytes      = 0ULL;
};

uint64_t compute_safetensors_layout_digest(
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

    for (const auto& e : entries) {
        mix_u32(e.dtype);
        mix_u32(e.section);
        mix_u32(static_cast<uint32_t>(e.layer_idx));
        mix_u32(e.ndim);
        mix_u32(e.flags & ~S16_TENSOR_FLAG_INLINE_W2_DESC);
        for (int i = 0; i < 4; ++i) mix_u64(e.shape[i]);
        for (int i = 0; i < 2; ++i) mix_u64(e.global_shape[i]);
        if (e.expert_idx < 0) {
            size_t nlen = 0u;
            while (nlen < sizeof(e.name) && e.name[nlen] != '\0') ++nlen;
            mix_bytes(e.name, nlen);
        }
    }
    return h;
}

/* Computes a rank-invariant SHA-256 fingerprint across all non-routed dense tensor metadata
 * (sorted canonical name, source dtype, source shape) so all 16 ranks agree identically on
 * StartupAgreement::pack_digest without scanning 1.45 TiB of weights twice. */
void compute_rank_invariant_checkpoint_sha256(
    const std::unordered_map<std::string, StTensorRecord>& dense_index,
    const std::unordered_map<std::string, StTensorRecord>& dspark_index,
    uint8_t out_sha256[32])
{
    std::vector<std::string> keys;
    keys.reserve(dense_index.size());
    for (const auto& kv : dense_index) {
        if (kv.first.find(".experts.") != std::string::npos) continue;
        keys.push_back(kv.first);
    }
    std::sort(keys.begin(), keys.end());

    Sha256 sha;
    const char tag[] = "S16-SAFETENSORS-CKPT-V1\n";
    sha.update(tag, sizeof(tag) - 1u);
    for (const auto& k : keys) {
        const auto& r = dense_index.at(k);
        sha.update(k.data(), k.size());
        const uint8_t dt = static_cast<uint8_t>(r.dtype);
        sha.update(&dt, 1u);
        sha.update(&r.ndim, sizeof(r.ndim));
        sha.update(r.shape, sizeof(r.shape));
    }

    if (!dspark_index.empty()) {
        std::vector<std::string> dkeys;
        dkeys.reserve(dspark_index.size());
        for (const auto& kv : dspark_index) dkeys.push_back(kv.first);
        std::sort(dkeys.begin(), dkeys.end());
        const char dtag[] = "\nDSPARK:\n";
        sha.update(dtag, sizeof(dtag) - 1u);
        for (const auto& k : dkeys) {
            const auto& r = dspark_index.at(k);
            sha.update(k.data(), k.size());
            const uint8_t dt = static_cast<uint8_t>(r.dtype);
            sha.update(&dt, 1u);
            sha.update(&r.ndim, sizeof(r.ndim));
            sha.update(r.shape, sizeof(r.shape));
        }
    }
    sha.finish(out_sha256);
}

struct PlannedSafetensorsPack {
    std::vector<std::string>                        all_file_paths;
    std::unordered_map<std::string, StTensorRecord> main_index;
    std::unordered_map<std::string, StTensorRecord> dspark_index;
    S16PackHeader                                   header{};
    std::vector<S16TensorEntry>                     entries;
    std::vector<StreamTask>                         tasks;
    uint64_t                                        payload_bytes = 0ULL;
};

bool build_safetensors_pack_plan(
    const char* main_safetensors_path,
    const char* optional_dspark_path,
    const S16ModelConfig& cfg,
    uint32_t rank,
    uint32_t world_size,
    uint32_t ep_size,
    uint32_t moe_tp_size,
    bool main_enabled,
    bool stack_w13,
    bool swizzle_sfatom,
    uint32_t section_mask,
    bool replicate_markov_w1,
    PlannedSafetensorsPack& out_plan,
    std::string* out_err)
{
    out_plan = PlannedSafetensorsPack{};
    if (world_size == 0u || rank >= world_size || ep_size == 0u || moe_tp_size == 0u ||
        (ep_size * moe_tp_size) != world_size || !cfg.validate(world_size)) {
        if (out_err) *out_err = "Invalid rank/world/ep/moe_tp or S16ModelConfig";
        return false;
    }

    auto& main_index   = out_plan.main_index;
    auto& dspark_index = out_plan.dspark_index;

    if (main_enabled) {
        DiscoveredStFiles disc;
        if (!discover_main_safetensors_files(main_safetensors_path, rank, disc, out_err)) {
            return false;
        }
        for (const auto& fp : disc.dense_or_all_files) {
            const uint32_t fidx = static_cast<uint32_t>(out_plan.all_file_paths.size());
            out_plan.all_file_paths.push_back(fp);
            if (!parse_safetensors_file_header(fp, fidx, main_index, out_err)) {
                return false;
            }
        }
        for (const auto& fp : disc.rank_expert_files) {
            const uint32_t fidx = static_cast<uint32_t>(out_plan.all_file_paths.size());
            out_plan.all_file_paths.push_back(fp);
            if (!parse_safetensors_file_header(fp, fidx, main_index, out_err)) {
                return false;
            }
        }
    }

    const bool want_dspark =
        (cfg.has_dspark != 0u) &&
        ((section_mask & (1u << S16_SEC_DSPARK)) != 0u) &&
        (optional_dspark_path != nullptr && optional_dspark_path[0] != '\0');

    if (want_dspark) {
        std::vector<std::string> dsp_files;
        if (!discover_dspark_safetensors_files(optional_dspark_path, dsp_files, out_err)) {
            return false;
        }
        for (const auto& fp : dsp_files) {
            const uint32_t fidx = static_cast<uint32_t>(out_plan.all_file_paths.size());
            out_plan.all_file_paths.push_back(fp);
            if (!parse_safetensors_file_header(fp, fidx, dspark_index, out_err)) {
                return false;
            }
        }
    }

    uint64_t cur_slab_off = 0ULL;

    auto add_planned_entry = [&](const std::string& name,
                                 s16_dtype_t dtype,
                                 s16_section_t section,
                                 int32_t layer_idx,
                                 int32_t expert_idx,
                                 uint32_t ndim,
                                 uint64_t s0,
                                 uint64_t s1,
                                 uint64_t g0,
                                 uint64_t g1,
                                 uint32_t tflags,
                                 uint64_t nbytes,
                                 const StreamTask& base_task) -> bool {
        if ((section_mask & (1u << section)) == 0u) return true;
        if (name.size() >= S16_PACK_NAME_CAP) {
            if (out_err) *out_err = "Canonical tensor name exceeds 128B: " + name;
            return false;
        }
        cur_slab_off = s16_pack_align_up(cur_slab_off, S16_PACK_TENSOR_ALIGN);

        S16TensorEntry e{};
        std::memcpy(e.name, name.data(), name.size());
        e.dtype           = static_cast<uint32_t>(dtype);
        e.section         = static_cast<uint32_t>(section);
        e.layer_idx       = layer_idx;
        e.expert_idx      = expert_idx;
        e.ndim            = ndim;
        e.flags           = tflags;
        e.shape[0]        = s0;
        e.shape[1]        = s1;
        e.global_shape[0] = g0;
        e.global_shape[1] = g1;
        e.offset          = cur_slab_off; /* Shifted by hdr.data_offset once num_tensors known */
        e.nbytes          = nbytes;

        StreamTask tk     = base_task;
        tk.entry_idx       = out_plan.entries.size();
        tk.dst_slab_offset = cur_slab_off;
        tk.dst_nbytes      = nbytes;

        out_plan.entries.push_back(e);
        out_plan.tasks.push_back(tk);
        cur_slab_off += nbytes;
        return true;
    };

    const uint32_t W          = world_size;
    const uint32_t R          = rank;
    const uint32_t H          = cfg.hidden_size;
    const uint32_t V          = cfg.vocab_size;
    const uint32_t V_loc      = V / W;
    const uint32_t ep_rank    = R / moe_tp_size;
    const uint32_t moe_tp_idx = R % moe_tp_size;

    auto plan_bf16_repl = [&](const StTensorRecord* rec,
                              const std::string& nm,
                              s16_section_t sec,
                              int32_t layer,
                              uint64_t expected_elems,
                              uint32_t ndim,
                              uint64_t s0,
                              uint64_t s1) -> bool {
        if (!rec || rec->dtype != StDtype::kBF16 || rec->total_elems != expected_elems) {
            if (out_err) *out_err = "Missing or mismatched BF16 tensor: " + nm;
            return false;
        }
        StreamTask tk{};
        tk.op         = CopyOpKind::kContigRowsBf16;
        tk.src0       = rec;
        tk.row_offset = 0ULL;
        tk.row_count  = expected_elems;
        tk.global_cols= 1ULL;
        return add_planned_entry(
            nm, S16_DTYPE_BF16, sec, layer, -1, ndim, s0, s1, s0, s1,
            S16_TENSOR_FLAG_REPLICATED, expected_elems * sizeof(bf16_t), tk);
    };

    auto plan_bf16_tp_row = [&](const StTensorRecord* rec,
                                const std::string& nm,
                                s16_section_t sec,
                                int32_t layer,
                                uint64_t global_rows,
                                uint64_t cols) -> bool {
        if (!rec || rec->dtype != StDtype::kBF16 ||
            rec->total_elems != global_rows * cols || (global_rows % W) != 0ULL) {
            if (out_err) *out_err = "Missing or mismatched TP_ROW BF16 tensor: " + nm;
            return false;
        }
        const uint64_t loc_rows = global_rows / W;
        StreamTask tk{};
        tk.op          = CopyOpKind::kContigRowsBf16;
        tk.src0        = rec;
        tk.row_offset  = static_cast<uint64_t>(R) * loc_rows;
        tk.row_count   = loc_rows;
        tk.global_cols = cols;
        return add_planned_entry(
            nm, S16_DTYPE_BF16, sec, layer, -1, 2u, loc_rows, cols, global_rows, cols,
            S16_TENSOR_FLAG_TP_ROW_SHARD, loc_rows * cols * sizeof(bf16_t), tk);
    };

    auto plan_bf16_tp_col = [&](const StTensorRecord* rec,
                                const std::string& nm,
                                s16_section_t sec,
                                int32_t layer,
                                uint64_t rows,
                                uint64_t global_cols) -> bool {
        if (!rec || rec->dtype != StDtype::kBF16 ||
            rec->total_elems != rows * global_cols || (global_cols % W) != 0ULL) {
            if (out_err) *out_err = "Missing or mismatched TP_COL BF16 tensor: " + nm;
            return false;
        }
        const uint64_t loc_cols = global_cols / W;
        StreamTask tk{};
        tk.op          = CopyOpKind::kStridedColBf16;
        tk.src0        = rec;
        tk.row_offset  = 0ULL;
        tk.row_count   = rows;
        tk.global_cols = global_cols;
        tk.col_offset  = static_cast<uint64_t>(R) * loc_cols;
        tk.col_count   = loc_cols;
        return add_planned_entry(
            nm, S16_DTYPE_BF16, sec, layer, -1, 2u, rows, loc_cols, rows, global_cols,
            S16_TENSOR_FLAG_TP_COL_SHARD, rows * loc_cols * sizeof(bf16_t), tk);
    };

    auto plan_f32_slice = [&](const StTensorRecord* rec,
                              const std::string& nm,
                              s16_section_t sec,
                              int32_t layer,
                              uint64_t elem_offset,
                              uint64_t elem_count,
                              uint64_t min_source_elems,
                              uint32_t ndim,
                              uint64_t s0,
                              uint64_t s1,
                              uint64_t g0,
                              uint64_t g1,
                              uint32_t tflags) -> bool {
        if (!rec || (rec->dtype != StDtype::kF32 && rec->dtype != StDtype::kBF16) ||
            rec->total_elems < min_source_elems ||
            elem_offset + elem_count > rec->total_elems) {
            if (out_err) *out_err = "Missing or mismatched F32/BF16 vector tensor: " + nm;
            return false;
        }
        StreamTask tk{};
        tk.op         = CopyOpKind::kVectorToF32;
        tk.src0       = rec;
        tk.row_offset = elem_offset;
        tk.row_count  = elem_count;
        return add_planned_entry(
            nm, S16_DTYPE_F32, sec, layer, -1, ndim, s0, s1, g0, g1,
            tflags, elem_count * sizeof(float), tk);
    };

    uint32_t pack_flags = 0u;
    if (W == 16u) pack_flags |= S16_PACK_FLAG_OWNER_CACHE_8;

    if (main_enabled) {
        if (stack_w13)      pack_flags |= S16_PACK_FLAG_W13_STACKED;
        if (swizzle_sfatom) pack_flags |= S16_PACK_FLAG_SFATOM_SWIZZLED;

        /* 1. Global Embedding, Output AttnResidual, Final Norm & LM Head */
        {
            const std::string nm_emb  = k31_tensor_name(S16_PAT_EMBED_TOKENS);
            const std::string nm_orn  = k31_tensor_name(S16_PAT_OUTPUT_ATTN_RES_NORM);
            const std::string nm_orp  = k31_tensor_name(S16_PAT_OUTPUT_ATTN_RES_PROJ);
            const std::string nm_fn   = k31_tensor_name(S16_PAT_FINAL_NORM);
            const std::string nm_lmh  = k31_tensor_name(S16_PAT_LM_HEAD);

            if (!plan_bf16_tp_row(lookup_main_tensor(main_index, nm_emb), nm_emb, S16_SEC_EMBED, -1, V, H) ||
                !plan_bf16_repl(lookup_main_tensor(main_index, nm_orn), nm_orn, S16_SEC_NORM_ATTNRES, -1, H, 1u, H, 0u) ||
                !plan_bf16_repl(lookup_main_tensor(main_index, nm_orp), nm_orp, S16_SEC_NORM_ATTNRES, -1, H, 2u, 1u, H) ||
                !plan_bf16_repl(lookup_main_tensor(main_index, nm_fn), nm_fn, S16_SEC_NORM_ATTNRES, -1, H, 1u, H, 0u) ||
                !plan_bf16_tp_row(lookup_main_tensor(main_index, nm_lmh), nm_lmh, S16_SEC_LM_HEAD, -1, V, H)) {
                return false;
            }
        }

        /* 2. All Decoder Layers (Dense Projections First, then Contiguous Routed Experts per Layer!) */
        for (uint32_t l = 0u; l < cfg.num_hidden_layers; ++l) {
            const int32_t L = static_cast<int32_t>(l);
            const std::string nm_iln = k31_tensor_name(S16_PAT_LAYER_INPUT_LAYERNORM, L);
            const std::string nm_pln = k31_tensor_name(S16_PAT_LAYER_POST_ATTN_LAYERNORM, L);
            const std::string nm_srn = k31_tensor_name(S16_PAT_LAYER_SELF_ATTN_RES_NORM, L);
            const std::string nm_srp = k31_tensor_name(S16_PAT_LAYER_SELF_ATTN_RES_PROJ, L);
            const std::string nm_mrn = k31_tensor_name(S16_PAT_LAYER_MLP_RES_NORM, L);
            const std::string nm_mrp = k31_tensor_name(S16_PAT_LAYER_MLP_RES_PROJ, L);

            if (!plan_bf16_repl(lookup_main_tensor(main_index, nm_iln), nm_iln, S16_SEC_NORM_ATTNRES, L, H, 1u, H, 0u) ||
                !plan_bf16_repl(lookup_main_tensor(main_index, nm_pln), nm_pln, S16_SEC_NORM_ATTNRES, L, H, 1u, H, 0u) ||
                !plan_bf16_repl(lookup_main_tensor(main_index, nm_srn), nm_srn, S16_SEC_NORM_ATTNRES, L, H, 1u, H, 0u) ||
                !plan_bf16_repl(lookup_main_tensor(main_index, nm_srp), nm_srp, S16_SEC_NORM_ATTNRES, L, H, 2u, 1u, H) ||
                !plan_bf16_repl(lookup_main_tensor(main_index, nm_mrn), nm_mrn, S16_SEC_NORM_ATTNRES, L, H, 1u, H, 0u) ||
                !plan_bf16_repl(lookup_main_tensor(main_index, nm_mrp), nm_mrp, S16_SEC_NORM_ATTNRES, L, H, 2u, 1u, H)) {
                return false;
            }

            if (cfg.is_kda_layer(l)) {
                const uint32_t H_all  = cfg.kda_num_heads;
                const uint32_t H_loc  = H_all / W;
                const uint32_t D_kda  = cfg.kda_head_dim;
                const uint32_t P_all  = H_all * D_kda;
                const uint32_t P_loc  = H_loc * D_kda;
                const uint32_t Rf     = cfg.kda_forget_rank;
                const uint32_t K_conv = cfg.kda_short_conv_kernel;

                const std::string nm_gp  = k31_tensor_name(S16_PAT_ATTN_G_PROJ, L);
                const std::string nm_op  = k31_tensor_name(S16_PAT_ATTN_O_PROJ, L);
                const std::string nm_qp  = k31_tensor_name(S16_PAT_KDA_Q_PROJ, L);
                const std::string nm_kp  = k31_tensor_name(S16_PAT_KDA_K_PROJ, L);
                const std::string nm_vp  = k31_tensor_name(S16_PAT_KDA_V_PROJ, L);
                const std::string nm_qc  = k31_tensor_name(S16_PAT_KDA_Q_CONV1D, L);
                const std::string nm_kc  = k31_tensor_name(S16_PAT_KDA_K_CONV1D, L);
                const std::string nm_vc  = k31_tensor_name(S16_PAT_KDA_V_CONV1D, L);
                const std::string nm_fa  = k31_tensor_name(S16_PAT_KDA_F_A_PROJ, L);
                const std::string nm_fb  = k31_tensor_name(S16_PAT_KDA_F_B_PROJ, L);
                const std::string nm_bp  = k31_tensor_name(S16_PAT_KDA_B_PROJ, L);
                const std::string nm_al  = k31_tensor_name(S16_PAT_KDA_A_LOG, L);
                const std::string nm_dtb = k31_tensor_name(S16_PAT_KDA_DT_BIAS, L);
                const std::string nm_on  = k31_tensor_name(S16_PAT_KDA_O_NORM, L);

                /* Place [q_proj; k_proj; v_proj; attn_g_proj; b_proj; f_a_proj] back-to-back in
                 * the 256B-aligned slab so GpuModelRunner fuses all 6 KDA input projections into
                 * one GEMM. Replicating the narrow f_a eliminates one gather per KDA layer.
                 * CRITICAL: In K3.1 Pro DERISKED-v2, `self_attn.A_log` is F32 [128] with 96 real
                 * heads in [0:96] and 0.0 padding in [96:128]! Slice [R * H_loc : (R+1) * H_loc]! */
                if (!plan_bf16_tp_row(lookup_main_tensor(main_index, nm_qp), nm_qp, S16_SEC_ATTN_KDA, L, P_all, H) ||
                    !plan_bf16_tp_row(lookup_main_tensor(main_index, nm_kp), nm_kp, S16_SEC_ATTN_KDA, L, P_all, H) ||
                    !plan_bf16_tp_row(lookup_main_tensor(main_index, nm_vp), nm_vp, S16_SEC_ATTN_KDA, L, P_all, H) ||
                    !plan_bf16_tp_row(lookup_main_tensor(main_index, nm_gp), nm_gp, S16_SEC_ATTN_KDA, L, P_all, H) ||
                    !plan_bf16_tp_row(lookup_main_tensor(main_index, nm_bp), nm_bp, S16_SEC_ATTN_KDA, L, H_all, H) ||
                    !plan_bf16_repl(lookup_main_tensor(main_index, nm_fa), nm_fa, S16_SEC_ATTN_KDA, L,
                                    static_cast<uint64_t>(Rf) * H, 2u, Rf, H) ||
                    !plan_bf16_tp_row(lookup_main_tensor(main_index, nm_fb), nm_fb, S16_SEC_ATTN_KDA, L, P_all, Rf) ||
                    !plan_bf16_tp_col(lookup_main_tensor(main_index, nm_op), nm_op, S16_SEC_ATTN_KDA, L, H, P_all) ||
                    !plan_f32_slice(lookup_main_tensor(main_index, nm_qc), nm_qc, S16_SEC_ATTN_KDA, L,
                                    static_cast<uint64_t>(R) * P_loc * K_conv, static_cast<uint64_t>(P_loc) * K_conv,
                                    static_cast<uint64_t>(P_all) * K_conv, 2u, P_loc, K_conv, P_all, K_conv,
                                    S16_TENSOR_FLAG_TP_ROW_SHARD) ||
                    !plan_f32_slice(lookup_main_tensor(main_index, nm_kc), nm_kc, S16_SEC_ATTN_KDA, L,
                                    static_cast<uint64_t>(R) * P_loc * K_conv, static_cast<uint64_t>(P_loc) * K_conv,
                                    static_cast<uint64_t>(P_all) * K_conv, 2u, P_loc, K_conv, P_all, K_conv,
                                    S16_TENSOR_FLAG_TP_ROW_SHARD) ||
                    !plan_f32_slice(lookup_main_tensor(main_index, nm_vc), nm_vc, S16_SEC_ATTN_KDA, L,
                                    static_cast<uint64_t>(R) * P_loc * K_conv, static_cast<uint64_t>(P_loc) * K_conv,
                                    static_cast<uint64_t>(P_all) * K_conv, 2u, P_loc, K_conv, P_all, K_conv,
                                    S16_TENSOR_FLAG_TP_ROW_SHARD) ||
                    !plan_f32_slice(lookup_main_tensor(main_index, nm_al), nm_al, S16_SEC_ATTN_KDA, L,
                                    static_cast<uint64_t>(R) * H_loc, H_loc, H_all,
                                    1u, H_loc, 0u, H_all, 0u, S16_TENSOR_FLAG_TP_ROW_SHARD) ||
                    !plan_f32_slice(lookup_main_tensor(main_index, nm_dtb), nm_dtb, S16_SEC_ATTN_KDA, L,
                                    static_cast<uint64_t>(R) * P_loc, P_loc, P_all,
                                    1u, P_loc, 0u, P_all, 0u, S16_TENSOR_FLAG_TP_ROW_SHARD) ||
                    !plan_f32_slice(lookup_main_tensor(main_index, nm_on), nm_on, S16_SEC_ATTN_KDA, L,
                                    0ULL, D_kda, D_kda,
                                    1u, D_kda, 0u, D_kda, 0u, S16_TENSOR_FLAG_REPLICATED)) {
                    return false;
                }
            } else {
                const uint32_t O_all  = cfg.mla_o_dim();
                const uint32_t Qb_all = cfg.mla_q_b_dim();
                const uint32_t Kva    = cfg.mla_kv_a_dim();
                const uint32_t Kvb_all= cfg.mla_kv_b_dim();
                const uint32_t Rq     = cfg.q_lora_rank;
                const uint32_t Rkv    = cfg.kv_lora_rank;
                const uint32_t Hidx   = cfg.dsa_index_num_heads;
                const uint32_t Didx   = cfg.dsa_index_head_dim;

                const std::string nm_gp  = k31_tensor_name(S16_PAT_ATTN_G_PROJ, L);
                const std::string nm_op  = k31_tensor_name(S16_PAT_ATTN_O_PROJ, L);
                const std::string nm_qa  = k31_tensor_name(S16_PAT_MLA_Q_A_PROJ, L);
                const std::string nm_qln = k31_tensor_name(S16_PAT_MLA_Q_A_LAYERNORM, L);
                const std::string nm_qb  = k31_tensor_name(S16_PAT_MLA_Q_B_PROJ, L);
                const std::string nm_kva = k31_tensor_name(S16_PAT_MLA_KV_A_PROJ_WITH_MQA, L);
                const std::string nm_kln = k31_tensor_name(S16_PAT_MLA_KV_A_LAYERNORM, L);
                const std::string nm_kvb = k31_tensor_name(S16_PAT_MLA_KV_B_PROJ, L);
                const std::string nm_wqb = k31_tensor_name(S16_PAT_DSA_WQ_B, L);
                const std::string nm_wk  = k31_tensor_name(S16_PAT_DSA_WK, L);
                const std::string nm_wp  = k31_tensor_name(S16_PAT_DSA_WEIGHTS_PROJ, L);
                const std::string nm_knw = k31_tensor_name(S16_PAT_DSA_K_NORM_WEIGHT, L);
                const std::string nm_knb = k31_tensor_name(S16_PAT_DSA_K_NORM_BIAS, L);

                /* Place [q_a_proj; dsa_wk; dsa_weights_proj; attn_g_proj; kv_a_proj] and
                 * [q_b_proj; dsa_wq_b] back-to-back for zero-copy fused MLA+DSA GEMMs! */
                if (!plan_bf16_tp_row(lookup_main_tensor(main_index, nm_qa), nm_qa, S16_SEC_ATTN_MLA, L, Rq, H) ||
                    !plan_bf16_repl(lookup_main_tensor(main_index, nm_wk), nm_wk, S16_SEC_ATTN_DSA_INDEXER, L,
                                    static_cast<uint64_t>(Didx) * H, 2u, Didx, H) ||
                    !plan_bf16_repl(lookup_main_tensor(main_index, nm_wp), nm_wp, S16_SEC_ATTN_DSA_INDEXER, L,
                                    static_cast<uint64_t>(Hidx) * H, 2u, Hidx, H) ||
                    !plan_bf16_tp_row(lookup_main_tensor(main_index, nm_gp), nm_gp, S16_SEC_ATTN_MLA, L, O_all, H) ||
                    !plan_bf16_repl(lookup_main_tensor(main_index, nm_kva), nm_kva, S16_SEC_ATTN_MLA, L,
                                    static_cast<uint64_t>(Kva) * H, 2u, Kva, H) ||
                    !plan_bf16_tp_row(lookup_main_tensor(main_index, nm_qb), nm_qb, S16_SEC_ATTN_MLA, L, Qb_all, Rq) ||
                    !plan_bf16_tp_row(lookup_main_tensor(main_index, nm_wqb), nm_wqb, S16_SEC_ATTN_DSA_INDEXER, L,
                                      static_cast<uint64_t>(Hidx) * Didx, Rq) ||
                    !plan_bf16_repl(lookup_main_tensor(main_index, nm_qln), nm_qln, S16_SEC_ATTN_MLA, L, Rq, 1u, Rq, 0u) ||
                    !plan_bf16_repl(lookup_main_tensor(main_index, nm_kln), nm_kln, S16_SEC_ATTN_MLA, L, Rkv, 1u, Rkv, 0u) ||
                    !plan_bf16_tp_row(lookup_main_tensor(main_index, nm_kvb), nm_kvb, S16_SEC_ATTN_MLA, L, Kvb_all, Rkv) ||
                    !plan_bf16_tp_col(lookup_main_tensor(main_index, nm_op), nm_op, S16_SEC_ATTN_MLA, L, H, O_all) ||
                    !plan_f32_slice(lookup_main_tensor(main_index, nm_knw), nm_knw, S16_SEC_ATTN_DSA_INDEXER, L,
                                    0ULL, Didx, Didx, 1u, Didx, 0u, Didx, 0u, S16_TENSOR_FLAG_REPLICATED) ||
                    !plan_f32_slice(lookup_main_tensor(main_index, nm_knb), nm_knb, S16_SEC_ATTN_DSA_INDEXER, L,
                                    0ULL, Didx, Didx, 1u, Didx, 0u, Didx, 0u, S16_TENSOR_FLAG_REPLICATED)) {
                    return false;
                }
            }

            if (cfg.is_dense_mlp_layer(l)) {
                const uint32_t I_dense = cfg.intermediate_size;
                const std::string nm_g = k31_tensor_name(S16_PAT_DENSE_MLP_GATE_PROJ, L);
                const std::string nm_u = k31_tensor_name(S16_PAT_DENSE_MLP_UP_PROJ, L);
                const std::string nm_d = k31_tensor_name(S16_PAT_DENSE_MLP_DOWN_PROJ, L);
                if (!plan_bf16_tp_row(lookup_main_tensor(main_index, nm_g), nm_g, S16_SEC_MLP_DENSE, L, I_dense, H) ||
                    !plan_bf16_tp_row(lookup_main_tensor(main_index, nm_u), nm_u, S16_SEC_MLP_DENSE, L, I_dense, H) ||
                    !plan_bf16_tp_col(lookup_main_tensor(main_index, nm_d), nm_d, S16_SEC_MLP_DENSE, L, H, I_dense)) {
                    return false;
                }
            } else {
                const uint32_t E        = cfg.num_experts;
                const uint32_t H_lat    = cfg.routed_expert_hidden_size;
                const uint32_t I_sh     = cfg.shared_intermediate_size;
                const uint32_t I_moe    = cfg.moe_intermediate_size;
                const uint32_t E_per_ep = E / ep_size;
                const uint32_t I_exp_loc= I_moe / moe_tp_size;
                const uint32_t kb_13    = H_lat / 32u;
                const uint32_t kb_2     = I_exp_loc / 32u;

                const std::string nm_gw = k31_tensor_name(S16_PAT_MOE_GATE_WEIGHT, L);
                const std::string nm_cb = k31_tensor_name(S16_PAT_MOE_E_SCORE_CORRECTION_BIAS, L);
                const std::string nm_rd = k31_tensor_name(S16_PAT_MOE_ROUTED_DOWN_PROJ, L);
                const std::string nm_rn = k31_tensor_name(S16_PAT_MOE_ROUTED_NORM, L);
                const std::string nm_ru = k31_tensor_name(S16_PAT_MOE_ROUTED_UP_PROJ, L);
                const std::string nm_sg = k31_tensor_name(S16_PAT_MOE_SHARED_GATE_PROJ, L);
                const std::string nm_su = k31_tensor_name(S16_PAT_MOE_SHARED_UP_PROJ, L);
                const std::string nm_sd = k31_tensor_name(S16_PAT_MOE_SHARED_DOWN_PROJ, L);

                /* Place [routed_down_proj; moe_gate_weight] and [shared_gate; shared_up]
                 * back-to-back for zero-copy fused MoE front-end and shared_experts GEMMs! */
                if (!plan_bf16_tp_row(lookup_main_tensor(main_index, nm_rd), nm_rd, S16_SEC_MOE_ROUTER_LATENT, L, H_lat, H) ||
                    !plan_bf16_repl(lookup_main_tensor(main_index, nm_gw), nm_gw, S16_SEC_MOE_ROUTER_LATENT, L,
                                    static_cast<uint64_t>(E) * H, 2u, E, H) ||
                    !plan_f32_slice(lookup_main_tensor(main_index, nm_cb), nm_cb, S16_SEC_MOE_ROUTER_LATENT, L,
                                    0ULL, E, E, 1u, E, 0u, E, 0u, S16_TENSOR_FLAG_REPLICATED) ||
                    !plan_bf16_repl(lookup_main_tensor(main_index, nm_rn), nm_rn, S16_SEC_MOE_ROUTER_LATENT, L, H_lat, 1u, H_lat, 0u) ||
                    !plan_bf16_tp_col(lookup_main_tensor(main_index, nm_ru), nm_ru, S16_SEC_MOE_ROUTER_LATENT, L, H, H_lat) ||
                    !plan_bf16_tp_row(lookup_main_tensor(main_index, nm_sg), nm_sg, S16_SEC_MOE_SHARED, L, I_sh, H) ||
                    !plan_bf16_tp_row(lookup_main_tensor(main_index, nm_su), nm_su, S16_SEC_MOE_SHARED, L, I_sh, H) ||
                    !plan_bf16_tp_col(lookup_main_tensor(main_index, nm_sd), nm_sd, S16_SEC_MOE_SHARED, L, H, I_sh)) {
                    return false;
                }

                /* Group local routed experts in 4 contiguous arrays per layer:
                 *   [all le=0..E_per_ep-1 w13.weight_packed]
                 *   [all le=0..E_per_ep-1 w13.weight_scale (SfAtom32x4)]
                 *   [all le=0..E_per_ep-1 w2.weight_packed]
                 *   [all le=0..E_per_ep-1 w2.weight_scale (SfAtom32x4)]
                 * Because every expert payload is a multiple of 256 B (S16_PACK_TENSOR_ALIGN),
                 * GpuModelRunner binds `d_w13_packed`, `d_w13_sfatom`, `d_w2_packed`, `d_w2_sfatom`
                 * directly in-place with ZERO extra memory copies! */
                if ((section_mask & (1u << S16_SEC_MOE_ROUTED_MXFP4)) != 0u) {
                    const uint32_t exp_begin = ep_rank * E_per_ep;
                    struct LocalExpSrc {
                        int32_t               ge  = 0;
                        const StTensorRecord* w1p = nullptr;
                        const StTensorRecord* w1s = nullptr;
                        const StTensorRecord* w3p = nullptr;
                        const StTensorRecord* w3s = nullptr;
                        const StTensorRecord* w2p = nullptr;
                        const StTensorRecord* w2s = nullptr;
                        bool                  presharded = false;
                    };
                    std::vector<LocalExpSrc> ex_srcs(E_per_ep);

                    for (uint32_t le = 0u; le < E_per_ep; ++le) {
                        const int32_t ge = static_cast<int32_t>(exp_begin + le);
                        auto& es = ex_srcs[le];
                        es.ge  = ge;
                        es.w1p = lookup_main_tensor(main_index, k31_tensor_name(S16_PAT_MOE_EXPERT_W1_PACKED, L, ge));
                        es.w1s = lookup_main_tensor(main_index, k31_tensor_name(S16_PAT_MOE_EXPERT_W1_SCALE, L, ge));
                        es.w3p = lookup_main_tensor(main_index, k31_tensor_name(S16_PAT_MOE_EXPERT_W3_PACKED, L, ge));
                        es.w3s = lookup_main_tensor(main_index, k31_tensor_name(S16_PAT_MOE_EXPERT_W3_SCALE, L, ge));
                        es.w2p = lookup_main_tensor(main_index, k31_tensor_name(S16_PAT_MOE_EXPERT_W2_PACKED, L, ge));
                        es.w2s = lookup_main_tensor(main_index, k31_tensor_name(S16_PAT_MOE_EXPERT_W2_SCALE, L, ge));
                        if (!es.w1p || !es.w1s || !es.w3p || !es.w3s || !es.w2p || !es.w2s ||
                            es.w1p->dtype != StDtype::kU8 || es.w1s->dtype != StDtype::kU8 ||
                            es.w3p->dtype != StDtype::kU8 || es.w3s->dtype != StDtype::kU8 ||
                            es.w2p->dtype != StDtype::kU8 || es.w2s->dtype != StDtype::kU8) {
                            if (out_err) {
                                *out_err = "Missing U8 MXFP4 expert tensor on L" +
                                           std::to_string(l) + " E" + std::to_string(ge);
                            }
                            return false;
                        }
                        // Validate all six matrices before deriving read strides. An
                        // incorrectly sliced companion scale can have the same byte
                        // count and still map every 32-element block to the wrong row.
                        auto matches = [](const StTensorRecord* rec, uint32_t rows, uint32_t cols) {
                            return rec->ndim == 2u && rec->shape[0] == rows && rec->shape[1] == cols;
                        };
                        auto matches_width = [&](uint32_t width) {
                            return matches(es.w1p, width, H_lat / 2u) && matches(es.w1s, width, H_lat / 32u) &&
                                   matches(es.w3p, width, H_lat / 2u) && matches(es.w3s, width, H_lat / 32u) &&
                                   matches(es.w2p, H_lat, width / 2u) && matches(es.w2s, H_lat, width / 32u);
                        };
                        if (matches_width(I_exp_loc)) {
                            es.presharded = true;
                        } else if (matches_width(I_moe)) {
                            es.presharded = false;
                        } else {
                            if (out_err) {
                                *out_err = "Incompatible MXFP4 expert shape vs EP/MoE-TP on L" +
                                           std::to_string(l) + " E" + std::to_string(ge);
                            }
                            return false;
                        }
                    }

                    const uint32_t exp_tflags =
                        S16_TENSOR_FLAG_EP_SHARD |
                        ((moe_tp_size > 1u) ? S16_TENSOR_FLAG_TP_ROW_SHARD : 0u);
                    const uint32_t w2_tflags =
                        S16_TENSOR_FLAG_EP_SHARD |
                        ((moe_tp_size > 1u) ? S16_TENSOR_FLAG_TP_COL_SHARD : 0u);
                    const uint32_t sf_flag = swizzle_sfatom ? S16_TENSOR_FLAG_SFATOM_32X4 : 0u;
                    const s16_dtype_t sc_dt =
                        swizzle_sfatom ? S16_DTYPE_UE8M0_SFATOM : S16_DTYPE_UE8M0;

                    if (stack_w13) {
                        const uint64_t w13_pk_bytes =
                            static_cast<uint64_t>(2u * I_exp_loc) * (H_lat / 2u);
                        const uint64_t w13_sc_bytes =
                            swizzle_sfatom
                                ? SfAtom32x4::swizzled_size_bytes(2u * I_exp_loc, kb_13)
                                : (static_cast<uint64_t>(2u * I_exp_loc) * kb_13);

                        /* Array 1: w13.weight_packed across le = 0..E_per_ep-1 */
                        for (uint32_t le = 0u; le < E_per_ep; ++le) {
                            const auto& es = ex_srcs[le];
                            StreamTask tk{};
                            tk.op          = CopyOpKind::kExpertW13Stack;
                            tk.src0        = es.w1p;
                            tk.src1        = es.w3p;
                            tk.row_offset  = es.presharded ? 0ULL : (static_cast<uint64_t>(moe_tp_idx) * I_exp_loc);
                            tk.row_count   = I_exp_loc;
                            tk.global_cols = H_lat / 2u;
                            if (!add_planned_entry(
                                    k31_stacked_w13_name(L, es.ge, false),
                                    S16_DTYPE_MXFP4_E2M1X2, S16_SEC_MOE_ROUTED_MXFP4,
                                    L, es.ge, 2u, 2u * I_exp_loc, H_lat / 2u,
                                    2u * I_moe, H_lat / 2u, exp_tflags, w13_pk_bytes, tk)) {
                                return false;
                            }
                        }

                        /* Array 2: w13.weight_scale across le = 0..E_per_ep-1 */
                        for (uint32_t le = 0u; le < E_per_ep; ++le) {
                            const auto& es = ex_srcs[le];
                            StreamTask tk{};
                            tk.op             = CopyOpKind::kExpertW13Scale;
                            tk.src0           = es.w1s;
                            tk.src1           = es.w3s;
                            tk.row_offset     = es.presharded ? 0ULL : (static_cast<uint64_t>(moe_tp_idx) * I_exp_loc);
                            tk.row_count      = I_exp_loc;
                            tk.global_cols    = kb_13;
                            tk.swizzle_sfatom = swizzle_sfatom;
                            if (!add_planned_entry(
                                    k31_stacked_w13_name(L, es.ge, true),
                                    sc_dt, S16_SEC_MOE_ROUTED_MXFP4,
                                    L, es.ge, 2u, 2u * I_exp_loc, kb_13,
                                    2u * I_moe, kb_13, exp_tflags | sf_flag, w13_sc_bytes, tk)) {
                                return false;
                            }
                        }
                    } else {
                        const uint64_t w1_pk_bytes = static_cast<uint64_t>(I_exp_loc) * (H_lat / 2u);
                        const uint64_t w1_sc_bytes =
                            swizzle_sfatom
                                ? SfAtom32x4::swizzled_size_bytes(I_exp_loc, kb_13)
                                : (static_cast<uint64_t>(I_exp_loc) * kb_13);
                        for (uint32_t le = 0u; le < E_per_ep; ++le) {
                            const auto& es = ex_srcs[le];
                            const uint64_t roff =
                                es.presharded ? 0ULL : (static_cast<uint64_t>(moe_tp_idx) * I_exp_loc);
                            StreamTask tk_p{};
                            tk_p.op          = CopyOpKind::kExpertW2Packed;
                            tk_p.row_offset  = roff;
                            tk_p.row_count   = I_exp_loc;
                            tk_p.global_cols = H_lat / 2u;
                            tk_p.col_offset  = 0ULL;
                            tk_p.col_count   = H_lat / 2u;

                            StreamTask tk_s{};
                            tk_s.op             = CopyOpKind::kExpertW2Scale;
                            tk_s.row_offset     = roff;
                            tk_s.row_count      = I_exp_loc;
                            tk_s.global_cols    = kb_13;
                            tk_s.col_offset     = 0ULL;
                            tk_s.col_count      = kb_13;
                            tk_s.swizzle_sfatom = swizzle_sfatom;

                            tk_p.src0 = es.w1p;
                            tk_s.src0 = es.w1s;
                            if (!add_planned_entry(
                                    k31_tensor_name(S16_PAT_MOE_EXPERT_W1_PACKED, L, es.ge),
                                    S16_DTYPE_MXFP4_E2M1X2, S16_SEC_MOE_ROUTED_MXFP4,
                                    L, es.ge, 2u, I_exp_loc, H_lat / 2u,
                                    I_moe, H_lat / 2u, exp_tflags, w1_pk_bytes, tk_p) ||
                                !add_planned_entry(
                                    k31_tensor_name(S16_PAT_MOE_EXPERT_W1_SCALE, L, es.ge),
                                    sc_dt, S16_SEC_MOE_ROUTED_MXFP4,
                                    L, es.ge, 2u, I_exp_loc, kb_13,
                                    I_moe, kb_13, exp_tflags | sf_flag, w1_sc_bytes, tk_s)) {
                                return false;
                            }

                            tk_p.src0 = es.w3p;
                            tk_s.src0 = es.w3s;
                            if (!add_planned_entry(
                                    k31_tensor_name(S16_PAT_MOE_EXPERT_W3_PACKED, L, es.ge),
                                    S16_DTYPE_MXFP4_E2M1X2, S16_SEC_MOE_ROUTED_MXFP4,
                                    L, es.ge, 2u, I_exp_loc, H_lat / 2u,
                                    I_moe, H_lat / 2u, exp_tflags, w1_pk_bytes, tk_p) ||
                                !add_planned_entry(
                                    k31_tensor_name(S16_PAT_MOE_EXPERT_W3_SCALE, L, es.ge),
                                    sc_dt, S16_SEC_MOE_ROUTED_MXFP4,
                                    L, es.ge, 2u, I_exp_loc, kb_13,
                                    I_moe, kb_13, exp_tflags | sf_flag, w1_sc_bytes, tk_s)) {
                                return false;
                            }
                        }
                    }

                    const uint64_t w2_pk_bytes = static_cast<uint64_t>(H_lat) * (I_exp_loc / 2u);
                    const uint64_t w2_sc_bytes =
                        swizzle_sfatom
                            ? SfAtom32x4::swizzled_size_bytes(H_lat, kb_2)
                            : (static_cast<uint64_t>(H_lat) * kb_2);

                    /* Array 3: w2.weight_packed across le = 0..E_per_ep-1 */
                    for (uint32_t le = 0u; le < E_per_ep; ++le) {
                        const auto& es = ex_srcs[le];
                        StreamTask tk{};
                        tk.op          = CopyOpKind::kExpertW2Packed;
                        tk.src0        = es.w2p;
                        tk.row_offset  = 0ULL;
                        tk.row_count   = H_lat;
                        tk.global_cols = es.presharded ? (I_exp_loc / 2u) : (I_moe / 2u);
                        tk.col_offset  = es.presharded ? 0ULL : (static_cast<uint64_t>(moe_tp_idx) * (I_exp_loc / 2u));
                        tk.col_count   = I_exp_loc / 2u;
                        if (!add_planned_entry(
                                k31_tensor_name(S16_PAT_MOE_EXPERT_W2_PACKED, L, es.ge),
                                S16_DTYPE_MXFP4_E2M1X2, S16_SEC_MOE_ROUTED_MXFP4,
                                L, es.ge, 2u, H_lat, I_exp_loc / 2u,
                                H_lat, I_moe / 2u, w2_tflags, w2_pk_bytes, tk)) {
                            return false;
                        }
                    }

                    /* Array 4: w2.weight_scale across le = 0..E_per_ep-1 */
                    for (uint32_t le = 0u; le < E_per_ep; ++le) {
                        const auto& es = ex_srcs[le];
                        StreamTask tk{};
                        tk.op             = CopyOpKind::kExpertW2Scale;
                        tk.src0           = es.w2s;
                        tk.row_offset     = 0ULL;
                        tk.row_count      = H_lat;
                        tk.global_cols    = es.presharded ? kb_2 : (I_moe / 32u);
                        tk.col_offset     = es.presharded ? 0ULL : (static_cast<uint64_t>(moe_tp_idx) * kb_2);
                        tk.col_count      = kb_2;
                        tk.swizzle_sfatom = swizzle_sfatom;
                        if (!add_planned_entry(
                                k31_tensor_name(S16_PAT_MOE_EXPERT_W2_SCALE, L, es.ge),
                                sc_dt, S16_SEC_MOE_ROUTED_MXFP4,
                                L, es.ge, 2u, H_lat, kb_2,
                                H_lat, I_moe / 32u, w2_tflags | sf_flag, w2_sc_bytes, tk)) {
                            return false;
                        }
                    }
                }
            }
        }

        /* 3. Optional Multimodal MoonViT3d + PatchMergerMLPV2 (loaded cleanly if all 168 present) */
        const bool want_vision =
            (cfg.has_vision != 0u) &&
            ((section_mask & ((1u << S16_SEC_VISION_VIT) | (1u << S16_SEC_MM_PROJECTOR))) != 0u);
        if (want_vision &&
            lookup_main_tensor(main_index, k31_tensor_name(S16_PAT_VIT_PATCH_EMBED_PROJ)) != nullptr &&
            lookup_main_tensor(main_index, k31_tensor_name(S16_PAT_MM_PROJ_0_WEIGHT)) != nullptr) {
            const uint32_t vH   = cfg.vt_hidden_size;
            const uint32_t vI   = cfg.vt_intermediate_size;
            const uint32_t qH   = cfg.vt_qkv_hidden_size;
            const uint32_t pDim = cfg.vt_in_channels * cfg.vt_patch_size * cfg.vt_patch_size;
            const uint32_t pHW  = cfg.vt_pos_height * cfg.vt_pos_width;
            const uint32_t dMM  = cfg.mm_merged_in_dim();

            const size_t saved_entries = out_plan.entries.size();
            const size_t saved_tasks   = out_plan.tasks.size();
            const uint64_t saved_off   = cur_slab_off;

            bool vis_ok =
                plan_bf16_repl(lookup_main_tensor(main_index, k31_tensor_name(S16_PAT_VIT_PATCH_EMBED_PROJ)),
                               k31_tensor_name(S16_PAT_VIT_PATCH_EMBED_PROJ), S16_SEC_VISION_VIT, -1,
                               static_cast<uint64_t>(vH) * pDim, 2u, vH, pDim) &&
                plan_bf16_repl(lookup_main_tensor(main_index, k31_tensor_name(S16_PAT_VIT_PATCH_EMBED_POS_EMB)),
                               k31_tensor_name(S16_PAT_VIT_PATCH_EMBED_POS_EMB), S16_SEC_VISION_VIT, -1,
                               static_cast<uint64_t>(pHW) * vH, 2u, pHW, vH) &&
                plan_bf16_repl(lookup_main_tensor(main_index, k31_tensor_name(S16_PAT_VIT_FINAL_LAYERNORM)),
                               k31_tensor_name(S16_PAT_VIT_FINAL_LAYERNORM), S16_SEC_VISION_VIT, -1,
                               vH, 1u, vH, 0u) &&
                plan_bf16_repl(lookup_main_tensor(main_index, k31_tensor_name(S16_PAT_MM_PROJ_0_WEIGHT)),
                               k31_tensor_name(S16_PAT_MM_PROJ_0_WEIGHT), S16_SEC_MM_PROJECTOR, -1,
                               static_cast<uint64_t>(dMM) * dMM, 2u, dMM, dMM) &&
                plan_bf16_repl(lookup_main_tensor(main_index, k31_tensor_name(S16_PAT_MM_PROJ_2_WEIGHT)),
                               k31_tensor_name(S16_PAT_MM_PROJ_2_WEIGHT), S16_SEC_MM_PROJECTOR, -1,
                               static_cast<uint64_t>(H) * dMM, 2u, H, dMM) &&
                plan_bf16_repl(lookup_main_tensor(main_index, k31_tensor_name(S16_PAT_MM_POST_NORM_WEIGHT)),
                               k31_tensor_name(S16_PAT_MM_POST_NORM_WEIGHT), S16_SEC_MM_PROJECTOR, -1,
                               H, 1u, H, 0u);

            for (uint32_t b = 0u; vis_ok && b < cfg.vt_num_hidden_layers; ++b) {
                const int32_t B = static_cast<int32_t>(b);
                vis_ok =
                    plan_bf16_repl(lookup_main_tensor(main_index, k31_tensor_name(S16_PAT_VIT_BLOCK_NORM0, B)),
                                   k31_tensor_name(S16_PAT_VIT_BLOCK_NORM0, B), S16_SEC_VISION_VIT, B, vH, 1u, vH, 0u) &&
                    plan_bf16_repl(lookup_main_tensor(main_index, k31_tensor_name(S16_PAT_VIT_BLOCK_NORM1, B)),
                                   k31_tensor_name(S16_PAT_VIT_BLOCK_NORM1, B), S16_SEC_VISION_VIT, B, vH, 1u, vH, 0u) &&
                    plan_bf16_repl(lookup_main_tensor(main_index, k31_tensor_name(S16_PAT_VIT_BLOCK_WQKV, B)),
                                   k31_tensor_name(S16_PAT_VIT_BLOCK_WQKV, B), S16_SEC_VISION_VIT, B,
                                   static_cast<uint64_t>(3u * qH) * vH, 2u, 3u * qH, vH) &&
                    plan_bf16_repl(lookup_main_tensor(main_index, k31_tensor_name(S16_PAT_VIT_BLOCK_WO, B)),
                                   k31_tensor_name(S16_PAT_VIT_BLOCK_WO, B), S16_SEC_VISION_VIT, B,
                                   static_cast<uint64_t>(vH) * qH, 2u, vH, qH) &&
                    plan_bf16_repl(lookup_main_tensor(main_index, k31_tensor_name(S16_PAT_VIT_BLOCK_MLP_FC0, B)),
                                   k31_tensor_name(S16_PAT_VIT_BLOCK_MLP_FC0, B), S16_SEC_VISION_VIT, B,
                                   static_cast<uint64_t>(vI) * vH, 2u, vI, vH) &&
                    plan_bf16_repl(lookup_main_tensor(main_index, k31_tensor_name(S16_PAT_VIT_BLOCK_MLP_FC1, B)),
                                   k31_tensor_name(S16_PAT_VIT_BLOCK_MLP_FC1, B), S16_SEC_VISION_VIT, B,
                                   static_cast<uint64_t>(vH) * vI, 2u, vH, vI);
            }

            if (vis_ok) {
                pack_flags |= S16_PACK_FLAG_HAS_VISION;
            } else {
                /* Skip partial/unexpected vision tower cleanly without blocking text LLM */
                out_plan.entries.resize(saved_entries);
                out_plan.tasks.resize(saved_tasks);
                cur_slab_off = saved_off;
                if (out_err) out_err->clear();
            }
        }
    }

    /* 4. Companion DSpark Draft Model (`DSpark/model.safetensors`, 62 BF16 tensors) */
    if (!dspark_index.empty()) {
        const uint32_t H_d  = cfg.dspark_hidden_size;
        const uint32_t F_in = cfg.dspark_fusion_in_dim();
        const uint32_t Q_all= cfg.dspark_num_q_heads * cfg.dspark_head_dim;
        const uint32_t K_all= cfg.dspark_num_kv_heads * cfg.dspark_head_dim;
        const uint32_t HD   = cfg.dspark_head_dim;
        const uint32_t I_d  = cfg.dspark_intermediate_size;
        const uint32_t MR   = cfg.dspark_markov_rank;
        const uint32_t C_in = cfg.dspark_conf_in_dim();

        // GPU drafts look up any previous token locally. CPU weights and
        // materialized packs retain the original vocabulary shard layout.
        auto plan_markov_w1 = [&]() {
            const auto* rec = lookup_dspark_tensor(dspark_index, S16_DSPARK_PAT_MARKOV_W1_WEIGHT, -1);
            const auto name = dspark_tensor_name(S16_DSPARK_PAT_MARKOV_W1_WEIGHT, -1, true);
            if (replicate_markov_w1) {
                return plan_bf16_repl(rec, name, S16_SEC_DSPARK, -1,
                                      static_cast<uint64_t>(V) * MR, 2u, V, MR);
            }
            return plan_bf16_tp_row(rec, name, S16_SEC_DSPARK, -1, V, MR);
        };

        if (!plan_bf16_tp_col(lookup_dspark_tensor(dspark_index, S16_DSPARK_PAT_FC_WEIGHT, -1),
                              dspark_tensor_name(S16_DSPARK_PAT_FC_WEIGHT, -1, true),
                              S16_SEC_DSPARK, -1, H_d, F_in) ||
            !plan_bf16_repl(lookup_dspark_tensor(dspark_index, S16_DSPARK_PAT_HIDDEN_NORM_WEIGHT, -1),
                            dspark_tensor_name(S16_DSPARK_PAT_HIDDEN_NORM_WEIGHT, -1, true),
                            S16_SEC_DSPARK, -1, H_d, 1u, H_d, 0u) ||
            !plan_bf16_repl(lookup_dspark_tensor(dspark_index, S16_DSPARK_PAT_FINAL_NORM_WEIGHT, -1),
                            dspark_tensor_name(S16_DSPARK_PAT_FINAL_NORM_WEIGHT, -1, true),
                            S16_SEC_DSPARK, -1, H_d, 1u, H_d, 0u) ||
            !plan_markov_w1() ||
            !plan_bf16_tp_row(lookup_dspark_tensor(dspark_index, S16_DSPARK_PAT_MARKOV_W2_WEIGHT, -1),
                              dspark_tensor_name(S16_DSPARK_PAT_MARKOV_W2_WEIGHT, -1, true),
                              S16_SEC_DSPARK, -1, V, MR) ||
            !plan_bf16_repl(lookup_dspark_tensor(dspark_index, S16_DSPARK_PAT_CONFIDENCE_PROJ_WEIGHT, -1),
                            dspark_tensor_name(S16_DSPARK_PAT_CONFIDENCE_PROJ_WEIGHT, -1, true),
                            S16_SEC_DSPARK, -1, C_in, 2u, 1u, C_in) ||
            !plan_bf16_repl(lookup_dspark_tensor(dspark_index, S16_DSPARK_PAT_CONFIDENCE_PROJ_BIAS, -1),
                            dspark_tensor_name(S16_DSPARK_PAT_CONFIDENCE_PROJ_BIAS, -1, true),
                            S16_SEC_DSPARK, -1, 1u, 1u, 1u, 0u)) {
            return false;
        }

        for (uint32_t d = 0u; d < cfg.dspark_num_layers; ++d) {
            const int32_t D = static_cast<int32_t>(d);
            if (!plan_bf16_repl(lookup_dspark_tensor(dspark_index, S16_DSPARK_PAT_LAYER_INPUT_LAYERNORM, D),
                                dspark_tensor_name(S16_DSPARK_PAT_LAYER_INPUT_LAYERNORM, D, true),
                                S16_SEC_DSPARK, D, H_d, 1u, H_d, 0u) ||
                !plan_bf16_tp_row(lookup_dspark_tensor(dspark_index, S16_DSPARK_PAT_LAYER_Q_PROJ, D),
                                  dspark_tensor_name(S16_DSPARK_PAT_LAYER_Q_PROJ, D, true),
                                  S16_SEC_DSPARK, D, Q_all, H_d) ||
                !plan_bf16_tp_row(lookup_dspark_tensor(dspark_index, S16_DSPARK_PAT_LAYER_K_PROJ, D),
                                  dspark_tensor_name(S16_DSPARK_PAT_LAYER_K_PROJ, D, true),
                                  S16_SEC_DSPARK, D, K_all, H_d) ||
                !plan_bf16_tp_row(lookup_dspark_tensor(dspark_index, S16_DSPARK_PAT_LAYER_V_PROJ, D),
                                  dspark_tensor_name(S16_DSPARK_PAT_LAYER_V_PROJ, D, true),
                                  S16_SEC_DSPARK, D, K_all, H_d) ||
                !plan_bf16_repl(lookup_dspark_tensor(dspark_index, S16_DSPARK_PAT_LAYER_Q_NORM, D),
                                dspark_tensor_name(S16_DSPARK_PAT_LAYER_Q_NORM, D, true),
                                S16_SEC_DSPARK, D, HD, 1u, HD, 0u) ||
                !plan_bf16_repl(lookup_dspark_tensor(dspark_index, S16_DSPARK_PAT_LAYER_K_NORM, D),
                                dspark_tensor_name(S16_DSPARK_PAT_LAYER_K_NORM, D, true),
                                S16_SEC_DSPARK, D, HD, 1u, HD, 0u) ||
                !plan_bf16_tp_col(lookup_dspark_tensor(dspark_index, S16_DSPARK_PAT_LAYER_O_PROJ, D),
                                  dspark_tensor_name(S16_DSPARK_PAT_LAYER_O_PROJ, D, true),
                                  S16_SEC_DSPARK, D, H_d, Q_all) ||
                !plan_bf16_repl(lookup_dspark_tensor(dspark_index, S16_DSPARK_PAT_LAYER_POST_ATTN_LAYERNORM, D),
                                dspark_tensor_name(S16_DSPARK_PAT_LAYER_POST_ATTN_LAYERNORM, D, true),
                                S16_SEC_DSPARK, D, H_d, 1u, H_d, 0u) ||
                !plan_bf16_tp_row(lookup_dspark_tensor(dspark_index, S16_DSPARK_PAT_LAYER_MLP_GATE_PROJ, D),
                                  dspark_tensor_name(S16_DSPARK_PAT_LAYER_MLP_GATE_PROJ, D, true),
                                  S16_SEC_DSPARK, D, I_d, H_d) ||
                !plan_bf16_tp_row(lookup_dspark_tensor(dspark_index, S16_DSPARK_PAT_LAYER_MLP_UP_PROJ, D),
                                  dspark_tensor_name(S16_DSPARK_PAT_LAYER_MLP_UP_PROJ, D, true),
                                  S16_SEC_DSPARK, D, I_d, H_d) ||
                !plan_bf16_tp_col(lookup_dspark_tensor(dspark_index, S16_DSPARK_PAT_LAYER_MLP_DOWN_PROJ, D),
                                  dspark_tensor_name(S16_DSPARK_PAT_LAYER_MLP_DOWN_PROJ, D, true),
                                  S16_SEC_DSPARK, D, H_d, I_d)) {
                return false;
            }
        }
        pack_flags |= S16_PACK_FLAG_HAS_DSPARK;
    }

    (void)V_loc;
    out_plan.payload_bytes = s16_pack_align_up(cur_slab_off, S16_PACK_DATA_ALIGN);

    S16PackHeader& hdr  = out_plan.header;
    std::memcpy(hdr.magic, S16_PACK_MAGIC_STR, 8u);
    hdr.version          = S16_PACK_VERSION;
    hdr.world_size       = W;
    hdr.rank             = R;
    hdr.ep_size          = ep_size;
    hdr.ep_rank          = ep_rank;
    hdr.moe_tp_size      = moe_tp_size;
    hdr.moe_tp_rank      = moe_tp_idx;
    hdr.num_layers       = cfg.num_hidden_layers;
    hdr.hidden_size      = cfg.hidden_size;
    hdr.num_experts      = cfg.num_experts;
    hdr.num_tensors      = static_cast<uint32_t>(out_plan.entries.size());
    hdr.flags            = pack_flags;
    hdr.directory_offset = sizeof(S16PackHeader);
    hdr.data_offset      = s16_pack_compute_data_offset(hdr.num_tensors);
    hdr.total_file_bytes = hdr.data_offset + out_plan.payload_bytes;
    hdr.reserved_zero    = 0ULL;

    for (auto& e : out_plan.entries) {
        e.offset += hdr.data_offset;
    }
    compute_rank_invariant_checkpoint_sha256(main_index, dspark_index, hdr.checkpoint_sha256);
    hdr.layout_digest = compute_safetensors_layout_digest(hdr, out_plan.entries);
    return true;
}

template <typename WriteSliceFn>
bool execute_single_stream_task(
    const StreamTask& tk,
    const std::vector<ScopedReadFd>& fds,
    std::vector<uint8_t>& stage_buf,
    std::vector<uint8_t>& aux_buf,
    bool compute_sha,
    S16TensorEntry& inout_entry,
    const WriteSliceFn& write_slice)
{
    Sha256 sha;
    auto emit_payload = [&](const uint8_t* bytes, size_t len) -> bool {
        if (compute_sha) {
            sha.update(bytes, len);
            sha.finish(inout_entry.sha256);
        }
        return write_slice(tk.dst_slab_offset, bytes, len);
    };

    switch (tk.op) {
        case CopyOpKind::kContigRowsBf16: {
            const size_t nbytes = static_cast<size_t>(tk.dst_nbytes);
            const uint64_t foff =
                tk.src0->byte_offset + tk.row_offset * tk.global_cols * sizeof(bf16_t);
            const int fd = fds[tk.src0->file_idx].fd;
            /* Stream large contiguous BF16 tensors (embed_tokens / lm_head) in 32 MiB chunks */
            constexpr size_t kChunk = (32ULL << 20);
            if (nbytes <= kChunk) {
                if (stage_buf.size() < nbytes) stage_buf.resize(nbytes);
                if (!pread_exact(fd, stage_buf.data(), nbytes, foff)) return false;
                return emit_payload(stage_buf.data(), nbytes);
            }
            if (stage_buf.size() < kChunk) stage_buf.resize(kChunk);
            size_t done = 0u;
            while (done < nbytes) {
                const size_t step = std::min<size_t>(kChunk, nbytes - done);
                if (!pread_exact(fd, stage_buf.data(), step, foff + done)) return false;
                if (compute_sha) sha.update(stage_buf.data(), step);
                if (!write_slice(tk.dst_slab_offset + done, stage_buf.data(), step)) return false;
                done += step;
            }
            if (compute_sha) sha.finish(inout_entry.sha256);
            return true;
        }

        case CopyOpKind::kStridedColBf16: {
            const size_t dst_bytes     = static_cast<size_t>(tk.dst_nbytes);
            const size_t src_row_bytes = static_cast<size_t>(tk.global_cols) * sizeof(bf16_t);
            const size_t dst_row_bytes = static_cast<size_t>(tk.col_count) * sizeof(bf16_t);
            const size_t col_byte_off  = static_cast<size_t>(tk.col_offset) * sizeof(bf16_t);
            if (stage_buf.size() < dst_bytes) stage_buf.resize(dst_bytes);

            const size_t rows_per_batch =
                std::max<size_t>(1u, kColChunkRowBytes / std::max<size_t>(1u, src_row_bytes));
            const size_t batch_bytes = rows_per_batch * src_row_bytes;
            if (aux_buf.size() < batch_bytes) aux_buf.resize(batch_bytes);

            const int fd = fds[tk.src0->file_idx].fd;
            uint64_t r_done = 0ULL;
            while (r_done < tk.row_count) {
                const size_t r_step = static_cast<size_t>(
                    std::min<uint64_t>(rows_per_batch, tk.row_count - r_done));
                const size_t rd_len = r_step * src_row_bytes;
                const uint64_t foff = tk.src0->byte_offset + r_done * src_row_bytes;
                if (!pread_exact(fd, aux_buf.data(), rd_len, foff)) return false;
                for (size_t r = 0u; r < r_step; ++r) {
                    std::memcpy(
                        stage_buf.data() + (static_cast<size_t>(r_done) + r) * dst_row_bytes,
                        aux_buf.data() + r * src_row_bytes + col_byte_off,
                        dst_row_bytes);
                }
                r_done += r_step;
            }
            return emit_payload(stage_buf.data(), dst_bytes);
        }

        case CopyOpKind::kVectorToF32: {
            const size_t cnt       = static_cast<size_t>(tk.row_count);
            const size_t dst_bytes = cnt * sizeof(float);
            if (stage_buf.size() < dst_bytes) stage_buf.resize(dst_bytes);
            const int fd = fds[tk.src0->file_idx].fd;

            if (tk.src0->dtype == StDtype::kF32) {
                const uint64_t foff = tk.src0->byte_offset + tk.row_offset * sizeof(float);
                if (!pread_exact(fd, stage_buf.data(), dst_bytes, foff)) return false;
            } else {
                const size_t src_bytes = cnt * sizeof(bf16_t);
                if (aux_buf.size() < src_bytes) aux_buf.resize(src_bytes);
                const uint64_t foff = tk.src0->byte_offset + tk.row_offset * sizeof(bf16_t);
                if (!pread_exact(fd, aux_buf.data(), src_bytes, foff)) return false;
                const auto* bsrc = reinterpret_cast<const bf16_t*>(aux_buf.data());
                auto* fdst       = reinterpret_cast<float*>(stage_buf.data());
                for (size_t i = 0u; i < cnt; ++i) {
                    fdst[i] = bsrc[i].to_float();
                }
            }
            return emit_payload(stage_buf.data(), dst_bytes);
        }

        case CopyOpKind::kExpertW13Stack: {
            const size_t half_bytes = static_cast<size_t>(tk.row_count * tk.global_cols);
            const size_t dst_bytes  = 2u * half_bytes;
            if (stage_buf.size() < dst_bytes) stage_buf.resize(dst_bytes);
            const uint64_t off_in_src = tk.row_offset * tk.global_cols;
            if (!pread_exact(fds[tk.src0->file_idx].fd, stage_buf.data(), half_bytes,
                             tk.src0->byte_offset + off_in_src)) {
                return false;
            }
            if (!pread_exact(fds[tk.src1->file_idx].fd, stage_buf.data() + half_bytes, half_bytes,
                             tk.src1->byte_offset + off_in_src)) {
                return false;
            }
            return emit_payload(stage_buf.data(), dst_bytes);
        }

        case CopyOpKind::kExpertW13Scale: {
            const size_t half_bytes = static_cast<size_t>(tk.row_count * tk.global_cols);
            const size_t rm_bytes   = 2u * half_bytes;
            const uint64_t off_in_src = tk.row_offset * tk.global_cols;
            if (aux_buf.size() < rm_bytes) aux_buf.resize(rm_bytes);
            if (!pread_exact(fds[tk.src0->file_idx].fd, aux_buf.data(), half_bytes,
                             tk.src0->byte_offset + off_in_src)) {
                return false;
            }
            if (!pread_exact(fds[tk.src1->file_idx].fd, aux_buf.data() + half_bytes, half_bytes,
                             tk.src1->byte_offset + off_in_src)) {
                return false;
            }
            if (!tk.swizzle_sfatom) {
                return emit_payload(aux_buf.data(), rm_bytes);
            }
            const size_t swz_bytes = static_cast<size_t>(tk.dst_nbytes);
            if (stage_buf.size() < swz_bytes) stage_buf.resize(swz_bytes);
            SfAtom32x4::swizzle_scales(
                reinterpret_cast<const ue8m0_t*>(aux_buf.data()),
                static_cast<size_t>(2u * tk.row_count),
                static_cast<size_t>(tk.global_cols),
                reinterpret_cast<ue8m0_t*>(stage_buf.data()));
            return emit_payload(stage_buf.data(), swz_bytes);
        }

        case CopyOpKind::kExpertW2Packed: {
            const size_t dst_bytes = static_cast<size_t>(tk.dst_nbytes);
            if (stage_buf.size() < dst_bytes) stage_buf.resize(dst_bytes);
            const int fd = fds[tk.src0->file_idx].fd;
            if (tk.col_offset == 0ULL && tk.col_count == tk.global_cols) {
                const uint64_t foff = tk.src0->byte_offset + tk.row_offset * tk.global_cols;
                if (!pread_exact(fd, stage_buf.data(), dst_bytes, foff)) return false;
            } else {
                const size_t src_bytes = static_cast<size_t>(tk.row_count * tk.global_cols);
                if (aux_buf.size() < src_bytes) aux_buf.resize(src_bytes);
                const uint64_t foff = tk.src0->byte_offset + tk.row_offset * tk.global_cols;
                if (!pread_exact(fd, aux_buf.data(), src_bytes, foff)) return false;
                for (uint64_t r = 0ULL; r < tk.row_count; ++r) {
                    std::memcpy(
                        stage_buf.data() + static_cast<size_t>(r * tk.col_count),
                        aux_buf.data() + static_cast<size_t>(r * tk.global_cols + tk.col_offset),
                        static_cast<size_t>(tk.col_count));
                }
            }
            return emit_payload(stage_buf.data(), dst_bytes);
        }

        case CopyOpKind::kExpertW2Scale: {
            const size_t rm_bytes = static_cast<size_t>(tk.row_count * tk.col_count);
            if (aux_buf.size() < rm_bytes) aux_buf.resize(rm_bytes);
            const int fd = fds[tk.src0->file_idx].fd;
            if (tk.col_offset == 0ULL && tk.col_count == tk.global_cols) {
                const uint64_t foff = tk.src0->byte_offset + tk.row_offset * tk.global_cols;
                if (!pread_exact(fd, aux_buf.data(), rm_bytes, foff)) return false;
            } else {
                const size_t src_bytes = static_cast<size_t>(tk.row_count * tk.global_cols);
                if (stage_buf.size() < src_bytes) stage_buf.resize(src_bytes);
                const uint64_t foff = tk.src0->byte_offset + tk.row_offset * tk.global_cols;
                if (!pread_exact(fd, stage_buf.data(), src_bytes, foff)) return false;
                for (uint64_t r = 0ULL; r < tk.row_count; ++r) {
                    std::memcpy(
                        aux_buf.data() + static_cast<size_t>(r * tk.col_count),
                        stage_buf.data() + static_cast<size_t>(r * tk.global_cols + tk.col_offset),
                        static_cast<size_t>(tk.col_count));
                }
            }
            if (!tk.swizzle_sfatom) {
                return emit_payload(aux_buf.data(), rm_bytes);
            }
            const size_t swz_bytes = static_cast<size_t>(tk.dst_nbytes);
            if (stage_buf.size() < swz_bytes) stage_buf.resize(swz_bytes);
            SfAtom32x4::swizzle_scales(
                reinterpret_cast<const ue8m0_t*>(aux_buf.data()),
                static_cast<size_t>(tk.row_count),
                static_cast<size_t>(tk.col_count),
                reinterpret_cast<ue8m0_t*>(stage_buf.data()));
            return emit_payload(stage_buf.data(), swz_bytes);
        }
    }
    return false;
}

template <typename WriteSliceFn>
s16_status_t run_parallel_safetensors_stream(
    PlannedSafetensorsPack& plan,
    uint32_t requested_threads,
    bool compute_sha,
    bool drop_cache,
    uint64_t& out_windows_streamed,
    const WriteSliceFn& write_slice,
    std::string* out_err)
{
    std::vector<ScopedReadFd> fds;
    fds.reserve(plan.all_file_paths.size());
    for (const auto& fp : plan.all_file_paths) {
        ScopedReadFd sfd(open_readonly_nocache(fp, drop_cache));
        if (sfd.fd < 0) {
            if (out_err) *out_err = "Failed opening SafeTensors shard O_RDONLY: " + fp;
            return S16_ERR_IO;
        }
        fds.push_back(std::move(sfd));
    }

    /* Sort tasks in ascending source file + byte offset order so NVMe sequential prefetch hits
     * maximum throughput AND 64 MiB POSIX_FADV_DONTNEED drops completed file prefixes cleanly! */
    std::vector<size_t> task_order(plan.tasks.size());
    for (size_t i = 0u; i < task_order.size(); ++i) task_order[i] = i;
    std::sort(task_order.begin(), task_order.end(), [&](size_t a, size_t b) {
        const auto& ta = plan.tasks[a];
        const auto& tb = plan.tasks[b];
        if (ta.src0->file_idx != tb.src0->file_idx) return ta.src0->file_idx < tb.src0->file_idx;
        return ta.src0->byte_offset < tb.src0->byte_offset;
    });

    const uint32_t hw_threads = std::max<uint32_t>(1u, std::thread::hardware_concurrency());
    const uint32_t num_workers = std::clamp<uint32_t>(
        requested_threads > 0u ? requested_threads : std::min<uint32_t>(16u, hw_threads),
        1u,
        static_cast<uint32_t>(std::max<size_t>(1u, task_order.size())));

    std::atomic<size_t>   cursor{0u};
    std::atomic<bool>     failed{false};
    std::atomic<uint64_t> bytes_copied{0ULL};
    std::mutex            err_mu;

    /* Track cumulative read bytes per file so worker threads drop page cache every 64 MiB */
    std::vector<std::atomic<uint64_t>> file_bytes_acc(fds.size());
    for (auto& a : file_bytes_acc) a.store(0ULL, std::memory_order_relaxed);

    auto worker_fn = [&]() {
        std::vector<uint8_t> stage_buf;
        std::vector<uint8_t> aux_buf;
        stage_buf.reserve(8ULL << 20);
        aux_buf.reserve(8ULL << 20);

        while (!failed.load(std::memory_order_relaxed)) {
            const size_t ord_idx = cursor.fetch_add(1u, std::memory_order_relaxed);
            if (ord_idx >= task_order.size()) break;

            const StreamTask& tk = plan.tasks[task_order[ord_idx]];
            S16TensorEntry& ent  = plan.entries[tk.entry_idx];
            if (!execute_single_stream_task(
                    tk, fds, stage_buf, aux_buf, compute_sha, ent, write_slice)) {
                failed.store(true, std::memory_order_relaxed);
                std::lock_guard<std::mutex> lk(err_mu);
                if (out_err && out_err->empty()) {
                    *out_err = std::string("Failed streaming SafeTensors tensor: ") + ent.name;
                }
                break;
            }

            bytes_copied.fetch_add(tk.dst_nbytes, std::memory_order_relaxed);
            if (drop_cache) {
                const uint32_t f0 = tk.src0->file_idx;
                const uint64_t prev =
                    file_bytes_acc[f0].fetch_add(tk.dst_nbytes, std::memory_order_relaxed);
                if ((prev / kDontNeedWindowBytes) != ((prev + tk.dst_nbytes) / kDontNeedWindowBytes)) {
                    drop_file_page_cache(fds[f0].fd, 0ULL, tk.src0->byte_offset + tk.src0->byte_length, true);
                }
                if (tk.src1 != nullptr && tk.src1->file_idx != f0) {
                    const uint32_t f1 = tk.src1->file_idx;
                    const uint64_t p1 =
                        file_bytes_acc[f1].fetch_add(tk.dst_nbytes / 2u, std::memory_order_relaxed);
                    if ((p1 / kDontNeedWindowBytes) != ((p1 + tk.dst_nbytes / 2u) / kDontNeedWindowBytes)) {
                        drop_file_page_cache(fds[f1].fd, 0ULL, tk.src1->byte_offset + tk.src1->byte_length, true);
                    }
                }
            }
        }
    };

    std::vector<std::thread> workers;
    workers.reserve(num_workers > 1u ? (num_workers - 1u) : 0u);
    for (uint32_t w = 1u; w < num_workers; ++w) {
        workers.emplace_back(worker_fn);
    }
    worker_fn();
    for (auto& th : workers) th.join();

    /* Final full-file POSIX_FADV_DONTNEED sweep across every opened SafeTensors descriptor */
    if (drop_cache) {
        for (const auto& sfd : fds) {
            drop_file_page_cache(sfd.fd, 0ULL, 0ULL, true);
        }
    }

    if (failed.load(std::memory_order_relaxed)) {
        return S16_ERR_IO;
    }
    const uint64_t tot = bytes_copied.load(std::memory_order_relaxed);
    out_windows_streamed =
        (tot == 0ULL) ? 0ULL : ((tot + kDontNeedWindowBytes - 1ULL) / kDontNeedWindowBytes);
    return S16_OK;
}

} // namespace

/* ============================================================================
 * 4. Public Dual SafeTensors + `.s16p` Non-Destructive Loader API
 * ============================================================================ */

bool is_safetensors_path(const char* path) noexcept {
    if (!path || path[0] == '\0') return false;
    struct stat st{};
    if (::stat(path, &st) != 0) return false;
    if (S_ISDIR(st.st_mode)) return true;
    if (!S_ISREG(st.st_mode)) return false;

    const std::string_view sv(path);
    if (ends_with(sv, ".s16p")) return false;
    if (ends_with(sv, ".safetensors")) return true;

    /* Probe magic bytes to distinguish S16PACK1 from SafeTensors */
    ScopedReadFd fd(::open(path, O_RDONLY));
    if (fd.fd < 0) return false;
    char magic[8]{};
    if (!pread_exact(fd.fd, magic, 8u, 0ULL)) return false;
    return std::memcmp(magic, S16_PACK_MAGIC_STR, 8u) != 0;
}

bool probe_safetensors_pack_topology(
    const char* path,
    const S16ModelConfig& cfg,
    uint32_t rank,
    uint32_t world_size,
    uint32_t& inout_ep_size,
    uint32_t& inout_moe_tp_size,
    std::string* out_err)
{
    if (!is_safetensors_path(path)) return true;
    DiscoveredStFiles disc;
    if (!discover_main_safetensors_files(path, rank, disc, out_err)) {
        return false;
    }
    if (!disc.is_part16_layout || disc.rank_expert_files.empty()) {
        return true;
    }

    std::unordered_map<std::string, StTensorRecord> exp_hdr;
    if (!parse_safetensors_file_header(disc.rank_expert_files[0], 0u, exp_hdr, out_err)) {
        return false;
    }

    for (const auto& kv : exp_hdr) {
        if (ends_with(kv.first, ".w1.weight_packed") && kv.second.ndim == 2u &&
            kv.second.shape[0] > 0ULL &&
            (cfg.moe_intermediate_size % kv.second.shape[0]) == 0ULL) {
            const uint32_t file_moe_tp =
                static_cast<uint32_t>(cfg.moe_intermediate_size / kv.second.shape[0]);
            if (file_moe_tp == 0u || (world_size % file_moe_tp) != 0u) {
                if (out_err) *out_err = "Invalid pre-sliced w1.weight_packed shape in part16";
                return false;
            }
            const uint32_t file_ep = world_size / file_moe_tp;
            /* Auto-adopt pre-sliced part16 EP=8 x MoE-TP=2 when caller used default EP=W, TP=1 */
            if (inout_ep_size == world_size && inout_moe_tp_size == 1u) {
                inout_ep_size     = file_ep;
                inout_moe_tp_size = file_moe_tp;
                return true;
            }
            if (inout_ep_size != file_ep || inout_moe_tp_size != file_moe_tp) {
                if (out_err) {
                    *out_err = "Requested EP/MoE-TP mismatches pre-sliced part16 expert shards";
                }
                return false;
            }
            return true;
        }
    }
    return true;
}

s16_status_t load_safetensors_into_pack_loader(
    const char* main_safetensors_path,
    const char* optional_dspark_safetensors_path,
    const S16ModelConfig& cfg,
    uint32_t rank,
    uint32_t world_size,
    uint32_t ep_size,
    uint32_t moe_tp_size,
    PackVmmLoader& out_loader,
    const SafetensorsLoadOptions& opts,
    std::string* out_err)
{
    out_loader.close();
    const char* dsp_st =
        (optional_dspark_safetensors_path && is_safetensors_path(optional_dspark_safetensors_path))
            ? optional_dspark_safetensors_path
            : nullptr;

    PlannedSafetensorsPack plan;
    if (!build_safetensors_pack_plan(
            main_safetensors_path, dsp_st, cfg,
            rank, world_size, ep_size, moe_tp_size,
            /*main_enabled=*/true,
            opts.stack_w13, opts.swizzle_sfatom, opts.pack_opts.section_mask,
            !opts.pack_opts.host_readable_slab, plan, out_err)) {
        return S16_ERR_PACK_CORRUPT;
    }

    const SlabAllocatorHooks hooks = opts.pack_opts.allocator;
    const SlabAllocFn alloc_fn = hooks.alloc_fn ? hooks.alloc_fn : fallback_slab_alloc;
    const SlabFreeFn  free_fn  = hooks.free_fn  ? hooks.free_fn  : fallback_slab_free;
    const SlabCopyFn  copy_fn  = hooks.copy_fn  ? hooks.copy_fn  : fallback_slab_copy;
    const SlabSyncFn  sync_fn  = hooks.sync_fn  ? hooks.sync_fn  : fallback_slab_sync;

    void* slab_ptr = nullptr;
    if (plan.payload_bytes > 0ULL) {
        slab_ptr = alloc_fn(
            static_cast<size_t>(plan.payload_bytes), S16_PACK_DATA_ALIGN, hooks.user_ctx);
        if (!slab_ptr) {
            if (out_err) *out_err = "Weight slab allocation failed (UMA MemAvailable floor)";
            return S16_ERR_OOM_UMA_FLOOR;
        }
    }

    uint64_t windows = 0ULL;
    const s16_status_t st = run_parallel_safetensors_stream(
        plan,
        opts.worker_threads,
        opts.compute_tensor_sha256,
        opts.drop_page_cache,
        windows,
        [&](uint64_t dst_off, const uint8_t* src, size_t len) -> bool {
            uint8_t* dst = static_cast<uint8_t*>(slab_ptr) + dst_off;
            return copy_fn(dst, src, len, hooks.user_ctx);
        },
        out_err);

    if (st != S16_OK || !sync_fn(hooks.user_ctx)) {
        if (slab_ptr) free_fn(slab_ptr, static_cast<size_t>(plan.payload_bytes), hooks.user_ctx);
        return (st != S16_OK) ? st : S16_ERR_IO;
    }

    out_loader.adopt_loaded_slab(
        plan.header,
        std::move(plan.entries),
        slab_ptr,
        static_cast<size_t>(plan.payload_bytes),
        hooks,
        windows);
    return S16_OK;
}

s16_status_t load_dspark_safetensors_into_pack_loader(
    const char* dspark_safetensors_path,
    const S16ModelConfig& cfg,
    uint32_t rank,
    uint32_t world_size,
    PackVmmLoader& out_loader,
    const SafetensorsLoadOptions& opts,
    std::string* out_err)
{
    out_loader.close();
    PlannedSafetensorsPack plan;
    if (!build_safetensors_pack_plan(
            nullptr, dspark_safetensors_path, cfg,
            rank, world_size, world_size, 1u,
            /*main_enabled=*/false,
            false, false, (1u << S16_SEC_DSPARK),
            !opts.pack_opts.host_readable_slab, plan, out_err)) {
        return S16_ERR_PACK_CORRUPT;
    }

    const SlabAllocatorHooks hooks = opts.pack_opts.allocator;
    const SlabAllocFn alloc_fn = hooks.alloc_fn ? hooks.alloc_fn : fallback_slab_alloc;
    const SlabFreeFn  free_fn  = hooks.free_fn  ? hooks.free_fn  : fallback_slab_free;
    const SlabCopyFn  copy_fn  = hooks.copy_fn  ? hooks.copy_fn  : fallback_slab_copy;
    const SlabSyncFn  sync_fn  = hooks.sync_fn  ? hooks.sync_fn  : fallback_slab_sync;

    void* slab_ptr = nullptr;
    if (plan.payload_bytes > 0ULL) {
        slab_ptr = alloc_fn(
            static_cast<size_t>(plan.payload_bytes), S16_PACK_DATA_ALIGN, hooks.user_ctx);
        if (!slab_ptr) {
            if (out_err) *out_err = "DSpark slab allocation failed (UMA MemAvailable floor)";
            return S16_ERR_OOM_UMA_FLOOR;
        }
    }

    uint64_t windows = 0ULL;
    const s16_status_t st = run_parallel_safetensors_stream(
        plan,
        opts.worker_threads,
        opts.compute_tensor_sha256,
        opts.drop_page_cache,
        windows,
        [&](uint64_t dst_off, const uint8_t* src, size_t len) -> bool {
            uint8_t* dst = static_cast<uint8_t*>(slab_ptr) + dst_off;
            return copy_fn(dst, src, len, hooks.user_ctx);
        },
        out_err);

    if (st != S16_OK || !sync_fn(hooks.user_ctx)) {
        if (slab_ptr) free_fn(slab_ptr, static_cast<size_t>(plan.payload_bytes), hooks.user_ctx);
        return (st != S16_OK) ? st : S16_ERR_IO;
    }

    out_loader.adopt_loaded_slab(
        plan.header,
        std::move(plan.entries),
        slab_ptr,
        static_cast<size_t>(plan.payload_bytes),
        hooks,
        windows);
    return S16_OK;
}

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
    const SafetensorsLoadOptions& opts,
    std::string* out_err)
{
    out_main_loader.close();
    if (out_optional_dspark_loader) out_optional_dspark_loader->close();
    if (!main_path || main_path[0] == '\0') {
        if (out_err) *out_err = "Null or empty weight pack_path";
        return S16_ERR_INVALID_ARG;
    }

    const bool main_is_st = is_safetensors_path(main_path);
    const bool has_dsp    = (optional_dspark_path != nullptr && optional_dspark_path[0] != '\0');
    const bool dsp_is_st  = has_dsp && is_safetensors_path(optional_dspark_path);

    if (main_is_st) {
        /* Embed DSpark directly into the single main weight slab when DSpark is SafeTensors! */
        const s16_status_t st = load_safetensors_into_pack_loader(
            main_path, dsp_is_st ? optional_dspark_path : nullptr,
            cfg, rank, world_size, ep_size, moe_tp_size,
            out_main_loader, opts, out_err);
        if (st != S16_OK) return st;

        if (has_dsp && !dsp_is_st) {
            if (!out_optional_dspark_loader) {
                if (out_err) *out_err = "Companion DSpark .s16p requires out_optional_dspark_loader";
                return S16_ERR_INVALID_ARG;
            }
            const s16_status_t dst =
                out_optional_dspark_loader->load_file(optional_dspark_path, opts.pack_opts, out_err);
            if (dst != S16_OK) return dst;
            if (out_optional_dspark_loader->header().world_size != world_size ||
                out_optional_dspark_loader->header().rank != rank) {
                out_optional_dspark_loader->close();
                if (out_err) *out_err = "Companion DSpark .s16p rank/world_size mismatch";
                return S16_ERR_PACK_CORRUPT;
            }
        }
        return S16_OK;
    }

    /* Main path is a pre-packed `.s16p` file */
    const s16_status_t mst = out_main_loader.load_file(main_path, opts.pack_opts, out_err);
    if (mst != S16_OK) return mst;

    const S16PackHeader& hdr            = out_main_loader.header();
    const uint32_t expected_ep_rank     = rank / moe_tp_size;
    const uint32_t expected_moe_tp_rank = rank % moe_tp_size;
    if (hdr.world_size != world_size || hdr.rank != rank ||
        hdr.ep_size != ep_size || hdr.moe_tp_size != moe_tp_size ||
        hdr.ep_rank != expected_ep_rank || hdr.moe_tp_rank != expected_moe_tp_rank ||
        hdr.num_layers != cfg.num_hidden_layers ||
        hdr.hidden_size != cfg.hidden_size ||
        hdr.num_experts != cfg.num_experts) {
        out_main_loader.close();
        if (out_err) *out_err = "S16PackHeader rank/topology/geometry mismatch";
        return S16_ERR_PACK_CORRUPT;
    }

    if (has_dsp) {
        if (!out_optional_dspark_loader) {
            out_main_loader.close();
            if (out_err) *out_err = "Companion DSpark path supplied without dspark loader slot";
            return S16_ERR_INVALID_ARG;
        }
        if (dsp_is_st) {
            const s16_status_t dst = load_dspark_safetensors_into_pack_loader(
                optional_dspark_path, cfg, rank, world_size,
                *out_optional_dspark_loader, opts, out_err);
            if (dst != S16_OK) {
                out_main_loader.close();
                return dst;
            }
        } else {
            const s16_status_t dst =
                out_optional_dspark_loader->load_file(optional_dspark_path, opts.pack_opts, out_err);
            if (dst != S16_OK) {
                out_main_loader.close();
                return dst;
            }
            if (out_optional_dspark_loader->header().world_size != world_size ||
                out_optional_dspark_loader->header().rank != rank) {
                out_optional_dspark_loader->close();
                out_main_loader.close();
                if (out_err) *out_err = "Companion DSpark .s16p rank/world_size mismatch";
                return S16_ERR_PACK_CORRUPT;
            }
        }
    }
    return S16_OK;
}

/* ============================================================================
 * 5. Low-RAM Streaming `.s16p` Local Materializer (`>= 120 GiB` Free Disk Guard)
 * ============================================================================ */

s16_status_t materialize_rank_s16p_from_safetensors(
    const char* main_safetensors_path,
    const char* optional_dspark_path,
    const char* out_s16p_path,
    const S16ModelConfig& cfg,
    uint32_t rank,
    uint32_t world_size,
    uint32_t ep_size,
    uint32_t moe_tp_size,
    uint64_t min_free_disk_bytes,
    uint32_t worker_threads,
    std::string* out_err)
{
    if (!main_safetensors_path || !out_s16p_path || out_s16p_path[0] == '\0') {
        if (out_err) *out_err = "Invalid source or destination path for .s16p materialization";
        return S16_ERR_INVALID_ARG;
    }

    if (!check_root_disk_free_space_guard(out_s16p_path, min_free_disk_bytes, nullptr, out_err)) {
        return S16_ERR_IO;
    }

    PlannedSafetensorsPack plan;
    if (!build_safetensors_pack_plan(
            main_safetensors_path, optional_dspark_path, cfg,
            rank, world_size, ep_size, moe_tp_size,
            /*main_enabled=*/true,
            /*stack_w13=*/true, /*swizzle_sfatom=*/true, ~0u,
            /*replicate_markov_w1=*/false, plan, out_err)) {
        return S16_ERR_PACK_CORRUPT;
    }

    /* Re-check free disk ensuring space >= plan.header.total_file_bytes + 16 GiB headroom */
    const uint64_t needed_bytes = std::max<uint64_t>(
        min_free_disk_bytes,
        plan.header.total_file_bytes + S16_SPARK00_FREE_ROOT_GUARD_BYTES);
    if (!check_root_disk_free_space_guard(out_s16p_path, needed_bytes, nullptr, out_err)) {
        return S16_ERR_IO;
    }

    const std::string tmp_path = std::string(out_s16p_path) + ".tmp";
    const int wfd = ::open(tmp_path.c_str(), O_CREAT | O_TRUNC | O_RDWR, 0644);
    if (wfd < 0) {
        if (out_err) *out_err = "Failed creating temporary .s16p output: " + tmp_path;
        return S16_ERR_IO;
    }
    ScopedReadFd scoped_out(wfd);

    if (::ftruncate(wfd, static_cast<off_t>(plan.header.total_file_bytes)) != 0) {
        ::unlink(tmp_path.c_str());
        if (out_err) *out_err = "ftruncate failed on temporary .s16p output";
        return S16_ERR_IO;
    }

    uint64_t windows = 0ULL;
    const uint64_t data_base = plan.header.data_offset;
    const s16_status_t st = run_parallel_safetensors_stream(
        plan,
        worker_threads,
        /*compute_sha=*/true,
        /*drop_cache=*/true,
        windows,
        [&](uint64_t dst_off, const uint8_t* src, size_t len) -> bool {
            return pwrite_exact(wfd, src, len, data_base + dst_off);
        },
        out_err);

    if (st != S16_OK) {
        ::unlink(tmp_path.c_str());
        return st;
    }

    if (!pwrite_exact(wfd, &plan.header, sizeof(S16PackHeader), 0ULL) ||
        (!plan.entries.empty() &&
         !pwrite_exact(wfd, plan.entries.data(),
                       plan.entries.size() * sizeof(S16TensorEntry),
                       plan.header.directory_offset)) ||
        ::fsync(wfd) != 0) {
        ::unlink(tmp_path.c_str());
        if (out_err) *out_err = "Failed writing header/directory or fsync on .s16p output";
        return S16_ERR_IO;
    }

    scoped_out.close_fd();
    if (::rename(tmp_path.c_str(), out_s16p_path) != 0) {
        ::unlink(tmp_path.c_str());
        if (out_err) *out_err = "Atomic rename failed for .s16p output";
        return S16_ERR_IO;
    }
    return S16_OK;
}

} // namespace s16::pack

#ifdef S16_PACK_LOCAL_STANDALONE_MAIN
int main(int argc, char** argv) {
    const char* src_dir    = nullptr;
    const char* dspark_dir = nullptr;
    const char* out_path   = nullptr;
    uint32_t rank          = 0u;
    uint32_t world_size    = 16u;
    uint32_t ep_size       = 16u;
    uint32_t moe_tp_size   = 1u;
    uint32_t threads       = 16u;
    uint64_t min_free_gib  = 120ULL;

    for (int i = 1; i < argc; ++i) {
        const std::string_view arg(argv[i]);
        if (arg == "--src" && i + 1 < argc)        src_dir      = argv[++i];
        else if (arg == "--dspark" && i + 1 < argc) dspark_dir  = argv[++i];
        else if (arg == "--out" && i + 1 < argc)   out_path     = argv[++i];
        else if (arg == "--rank" && i + 1 < argc)  rank         = static_cast<uint32_t>(std::stoul(argv[++i]));
        else if (arg == "--world-size" && i + 1 < argc) world_size = static_cast<uint32_t>(std::stoul(argv[++i]));
        else if (arg == "--ep-size" && i + 1 < argc) ep_size    = static_cast<uint32_t>(std::stoul(argv[++i]));
        else if (arg == "--moe-tp-size" && i + 1 < argc) moe_tp_size = static_cast<uint32_t>(std::stoul(argv[++i]));
        else if (arg == "--threads" && i + 1 < argc) threads    = static_cast<uint32_t>(std::stoul(argv[++i]));
        else if (arg == "--min-free-gib" && i + 1 < argc) min_free_gib = std::stoull(argv[++i]);
        else {
            std::fprintf(stderr,
                         "Usage: %s --src <part16_dir> --out <rankXX.s16p> [--dspark <dspark_dir>] "
                         "[--rank R] [--world-size 16] [--ep-size 8] [--moe-tp-size 2] "
                         "[--threads 16] [--min-free-gib 120]\n",
                         argv[0]);
            return 2;
        }
    }

    if (!src_dir || !out_path) {
        std::fprintf(stderr, "Missing required --src or --out\n");
        return 2;
    }

    const S16ModelConfig cfg = S16ModelConfig::kimi_k31_pro();
    std::string err;
    if (!s16::pack::probe_safetensors_pack_topology(
            src_dir, cfg, rank, world_size, ep_size, moe_tp_size, &err)) {
        std::fprintf(stderr, "[s16-pack-local] topology probe failed: %s\n", err.c_str());
        return 1;
    }
    const s16_status_t st = s16::pack::materialize_rank_s16p_from_safetensors(
        src_dir, dspark_dir, out_path, cfg,
        rank, world_size, ep_size, moe_tp_size,
        min_free_gib << 30, threads, &err);
    if (st != S16_OK) {
        std::fprintf(stderr, "[s16-pack-local] failed (status=%d): %s\n",
                     static_cast<int>(st), err.c_str());
        return 1;
    }
    std::fprintf(stdout, "[s16-pack-local] materialized rank=%u/%u (ep=%u, moe_tp=%u) -> %s\n",
                 rank, world_size, ep_size, moe_tp_size, out_path);
    return 0;
}
#endif
