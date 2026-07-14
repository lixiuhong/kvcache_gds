// gdsbench: header-only helpers for GPUDirect-Storage (cuFile) paged KV cache I/O.
//
// Provides: PageLayout (layer-first page math), GpuBuffer (4KiB-aligned cudaMalloc),
// CuFile (RAII cuFile handle over an O_DIRECT fd), and page fill/verify + read/write
// primitives. Header-only so the two bench mains just #include this.
//
// Link: -lcudart -lcufile  (CUDA_HOME defaults to /usr/local/cuda)
#pragma once

#include <cuda_runtime.h>
#include <cufile.h>

#include <fcntl.h>
#include <unistd.h>
#include <sys/stat.h>

#ifndef O_DIRECT
#define O_DIRECT 0x40000   // Linux x86_64 value; used when the platform (e.g. macOS) lacks it
#endif

#include <algorithm>
#include <chrono>
#include <cstdint>
#include <cstring>
#include <random>
#include <stdexcept>
#include <string>
#include <vector>

namespace gdsbench {

static constexpr size_t ALIGN = 4096;
static constexpr uint64_t PAGE_TOKENS = 64;

// ---------- error helpers ----------
struct GpuError : std::runtime_error { using std::runtime_error::runtime_error; };

inline std::string hex_code(int64_t v) {
    char b[32];
    std::snprintf(b, sizeof(b), "%llx", (unsigned long long)(uint64_t)(int64_t)v);
    return std::string("0x") + b;
}

// ---------- arg parsing ----------
inline std::string arg_str(int argc, char** argv, const std::string& name,
                           const std::string& def) {
    for (int i = 1; i + 1 < argc; ++i)
        if (std::string(argv[i]) == name) return argv[i + 1];
    return def;
}
inline long arg_i(int argc, char** argv, const std::string& name, long def) {
    std::string v = arg_str(argc, argv, name, "");
    return v.empty() ? def : std::stol(v);
}
inline double arg_d(int argc, char** argv, const std::string& name, double def) {
    std::string v = arg_str(argc, argv, name, "");
    return v.empty() ? def : std::stod(v);
}
inline bool has_flag(int argc, char** argv, const std::string& name) {
    for (int i = 1; i < argc; ++i)
        if (std::string(argv[i]) == name) return true;
    return false;
}

// ---------- page layout ----------
struct PageLayout {
    int num_layers, num_kv_heads, head_dim;
    std::string dtype;
    int dtype_bytes;
    size_t layer_bytes;   // 64 * num_kv_heads * head_dim * dtype_bytes
    size_t page_bytes;    // padded to 4096

    PageLayout(int L, int H, int D, const std::string& dt) : num_layers(L), num_kv_heads(H), head_dim(D), dtype(dt) {
        if (dtype == "fp16" || dtype == "bf16") dtype_bytes = 2;
        else if (dtype == "fp32") dtype_bytes = 4;
        else if (dtype == "fp8") dtype_bytes = 1;
        else throw GpuError("unsupported dtype " + dtype);
        layer_bytes = PAGE_TOKENS * (size_t)num_kv_heads * head_dim * dtype_bytes;
        size_t raw = (size_t)num_layers * 2 * layer_bytes;
        page_bytes = ((raw + ALIGN - 1) / ALIGN) * ALIGN;
    }
};

// ---------- GPU buffer (4KiB aligned) ----------
struct GpuBuffer {
    void* base = nullptr;   // original cudaMalloc ptr (for free)
    void* ptr = nullptr;    // 4KiB-aligned within base
    size_t size = 0;
    explicit GpuBuffer(size_t nbytes) : size(nbytes) {
        cudaError_t e = cudaMalloc(&base, nbytes + ALIGN);
        if (e != cudaSuccess)
            throw GpuError(std::string("cudaMalloc: ") + cudaGetErrorString(e));
        uintptr_t a = (uintptr_t)base;
        uintptr_t off = (ALIGN - (a % ALIGN)) % ALIGN;
        ptr = (char*)base + off;
    }
    ~GpuBuffer() { if (base) cudaFree(base); }
    GpuBuffer(const GpuBuffer&) = delete;
    GpuBuffer& operator=(const GpuBuffer&) = delete;
    // move: so we can hold them in std::vector for per-thread buffers
    GpuBuffer(GpuBuffer&& o) noexcept : base(o.base), ptr(o.ptr), size(o.size) {
        o.base = nullptr; o.ptr = nullptr; o.size = 0;
    }
    GpuBuffer& operator=(GpuBuffer&& o) noexcept {
        if (this != &o) {
            if (base) cudaFree(base);
            base = o.base; ptr = o.ptr; size = o.size;
            o.base = nullptr; o.ptr = nullptr; o.size = 0;
        }
        return *this;
    }
};

// ---------- cuFile error helpers ----------
// CUfileError_t is a struct { CUfileOpError err; CUresult cu_err; } in this
// header version; success == CU_FILE_SUCCESS.
inline bool cufile_ok(const CUfileError_t& e) { return e.err == CU_FILE_SUCCESS; }
inline int cufile_code(const CUfileError_t& e) { return (int)e.err; }

// ---------- cuFile handle RAII ----------
struct CuFile {
    CUfileHandle_t fh = nullptr;
    int fd = -1;
    CuFile(const std::string& path, bool create) {
        int flags = O_RDWR | (create ? O_CREAT : 0) | O_DIRECT;
        fd = ::open(path.c_str(), flags, 0666);
        if (fd < 0) throw GpuError("open " + path + ": " + std::strerror(errno));
        CUfileDescr_t desc;
        std::memset(&desc, 0, sizeof(desc));
        desc.type = CU_FILE_HANDLE_TYPE_OPAQUE_FD;
        desc.handle.fd = fd;
        CUfileError_t e = cuFileHandleRegister(&fh, &desc);
        if (!cufile_ok(e)) {
            ::close(fd); fd = -1;
            throw GpuError("cuFileHandleRegister failed: status=" + hex_code((int64_t)cufile_code(e)) +
                          " (path=" + path + ")");
        }
    }
    ~CuFile() {
        if (fd >= 0) { cuFileHandleDeregister(fh); ::close(fd); }
    }
    CuFile(const CuFile&) = delete;
    CuFile& operator=(const CuFile&) = delete;
};

inline void cufile_init_once() {
    // cuFileDriverOpen initializes the GDS driver (this header has no cufileInit).
    CUfileError_t e = cuFileDriverOpen();
    if (!cufile_ok(e) && e.err != CU_FILE_DRIVER_ALREADY_OPEN)
        throw GpuError("cuFileDriverOpen failed: status=" + hex_code((int64_t)cufile_code(e)));
}

inline void register_buf(void* ptr, size_t size) {
    CUfileError_t e = cuFileBufRegister(ptr, size, 0);
    if (!cufile_ok(e)) throw GpuError("cuFileBufRegister failed: status=" +
                                      hex_code((int64_t)cufile_code(e)) +
                                      " (ptr=" + hex_code((int64_t)(uintptr_t)ptr) + ")");
}
inline void deregister_buf(void* ptr) { cuFileBufDeregister(ptr); }

// ---------- page I/O ----------
inline void write_page(CUfileHandle_t fh, uint64_t page_id, void* ptr, size_t page_bytes) {
    ssize_t n = cuFileWrite(fh, ptr, page_bytes, (off_t)(page_id * page_bytes), 0);
    if (n < 0)
        throw GpuError("cuFileWrite failed: status=" + hex_code((int64_t)n) +
                       " (off=" + std::to_string(page_id * page_bytes) + ")");
    if ((size_t)n != page_bytes)
        throw GpuError("cuFileWrite short write: wrote " + std::to_string(n));
}
inline void read_page(CUfileHandle_t fh, uint64_t page_id, void* ptr, size_t page_bytes) {
    ssize_t n = cuFileRead(fh, ptr, page_bytes, (off_t)(page_id * page_bytes), 0);
    if (n < 0)
        throw GpuError("cuFileRead failed: status=" + hex_code((int64_t)n) +
                       " (off=" + std::to_string(page_id * page_bytes) + ")");
    if ((size_t)n != page_bytes)
        throw GpuError("cuFileRead short read: got " + std::to_string(n));
}

// ---------- deterministic fill + verify (page_id signature) ----------
inline void fill_page_host(std::vector<uint8_t>& host, uint64_t page_id, size_t page_bytes) {
    host.assign(page_bytes, (uint8_t)((page_id * 17 + 5) & 0xFF));
    uint64_t sig = page_id;
    std::memcpy(host.data(), &sig, 8);
}
inline void stage_to_gpu(void* gpu_ptr, const std::vector<uint8_t>& host) {
    cudaError_t e = cudaMemcpy(gpu_ptr, host.data(), host.size(), cudaMemcpyHostToDevice);
    if (e != cudaSuccess)
        throw GpuError(std::string("cudaMemcpy H2D: ") + cudaGetErrorString(e));
}
inline bool verify_page(void* gpu_ptr, uint64_t page_id) {
    uint8_t sig[8];
    cudaError_t e = cudaMemcpy(sig, gpu_ptr, 8, cudaMemcpyDeviceToHost);
    if (e != cudaSuccess)
        throw GpuError(std::string("cudaMemcpy D2H: ") + cudaGetErrorString(e));
    uint64_t got;
    std::memcpy(&got, sig, 8);
    return got == page_id;
}

// ---------- latency stats ----------
struct LatStats {
    double min_us, med_us, p99_us, max_us;
};
inline LatStats latency_stats(std::vector<double>& times_us) {
    std::sort(times_us.begin(), times_us.end());
    size_t n = times_us.size();
    if (n == 0) return LatStats{0, 0, 0, 0};
    size_t p99 = std::min<size_t>((size_t)(n * 0.99), n - 1);
    return LatStats{ times_us.front(), times_us[n / 2], times_us[p99], times_us.back() };
}

}  // namespace gdsbench
