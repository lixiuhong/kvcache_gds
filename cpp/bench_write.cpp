// bench_write: write ~N GiB of paged KV cache to a local NVMe pool via cuFile
// (GPU memory -> NVMe, no host bounce). Each page carries a page_id signature so
// bench_read can verify correctness. --threads issues concurrent cuFileWrites to
// raise NVMe queue depth.
//
// Build:  make bench_write   (g++ + -lcudart -lcufile, no nvcc needed)
// Run example:
//   ./bench_write --pool /nvme1n1/kv/pool.bin --size-gib 200
//       --layers 32 --kv-heads 8 --head-dim 128 --dtype fp16 --threads 16
//   # tiny sanity check:
//   ./bench_write --size-gib 1 --layers 2 --kv-heads 4 --head-dim 128

#include "cufile_bench.h"

#include <atomic>
#include <cstdio>
#include <thread>
#include <vector>

using namespace gdsbench;

int main(int argc, char** argv) {
    std::string pool = arg_str(argc, argv, "--pool", "pool.bin");
    double size_gib = arg_d(argc, argv, "--size-gib", 200.0);
    int layers = (int)arg_i(argc, argv, "--layers", 32);
    int kv_heads = (int)arg_i(argc, argv, "--kv-heads", 8);
    int head_dim = (int)arg_i(argc, argv, "--head-dim", 128);
    std::string dtype = arg_str(argc, argv, "--dtype", "fp16");
    int nthreads = std::max(1, (int)arg_i(argc, argv, "--threads", 8));

    PageLayout layout(layers, kv_heads, head_dim, dtype);
    size_t page_bytes = layout.page_bytes;
    uint64_t total = (uint64_t)(size_gib * (1ULL << 30));
    uint64_t num_pages = std::max<uint64_t>(1, total / page_bytes);
    uint64_t actual = num_pages * page_bytes;

    std::printf("pool=%s  size_gib=%.2f -> num_pages=%llu actual=%.2f GiB  threads=%d\n",
                pool.c_str(), size_gib, (unsigned long long)num_pages,
                (double)actual / (1 << 30), nthreads);
    std::printf("layout: layers=%d kv_heads=%d head_dim=%d dtype=%s page_bytes=%zu\n",
                layers, kv_heads, head_dim, dtype.c_str(), page_bytes);

    cufile_init_once();
    // one GPU buffer per thread (cudaMalloc also establishes the CUDA context)
    std::vector<GpuBuffer> bufs;
    for (int t = 0; t < nthreads; ++t) bufs.emplace_back(page_bytes);
    for (auto& b : bufs) register_buf(b.ptr, page_bytes);

    CuFile cf(pool, /*create=*/true);
    if (ftruncate(cf.fd, (off_t)(num_pages * page_bytes)) != 0)
        throw GpuError(std::string("ftruncate: ") + std::strerror(errno));

    auto wall0 = std::chrono::steady_clock::now();
    std::vector<double> write_only(nthreads, 0.0);
    std::atomic<int> fail_flag{0};
    std::vector<std::string> errs(nthreads);
    std::vector<std::thread> ths;
    ths.reserve(nthreads);
    for (int t = 0; t < nthreads; ++t) {
        ths.emplace_back([&, t]() {
            try {
                std::vector<uint8_t> host(page_bytes);
                void* dst = bufs[t].ptr;
                uint64_t written = 0;
                for (uint64_t pid = (uint64_t)t; pid < num_pages; pid += nthreads) {
                    fill_page_host(host, pid, page_bytes);
                    stage_to_gpu(dst, host);          // H2D fill
                    auto w0 = std::chrono::steady_clock::now();
                    write_page(cf.fh, pid, dst, page_bytes);   // GPU -> NVMe
                    auto w1 = std::chrono::steady_clock::now();
                    write_only[t] += std::chrono::duration<double>(w1 - w0).count();
                    if (++written % 1000 == 0)
                        std::fprintf(stderr, "  [t%d] %llu pages\r", t,
                                     (unsigned long long)written);
                }
            } catch (const std::exception& e) {
                errs[t] = std::string("thread error: ") + e.what();
                fail_flag.store(1);
            }
        });
    }
    for (auto& th : ths) th.join();
    auto wall1 = std::chrono::steady_clock::now();

    if (fail_flag.load()) {
        for (auto& e : errs) if (!e.empty()) std::fprintf(stderr, "%s\n", e.c_str());
        return 1;
    }

    double wall_sec = std::chrono::duration<double>(wall1 - wall0).count();
    double write_only_sec = 0;
    for (double v : write_only) write_only_sec += v;
    double giB = (double)actual / (1 << 30);
    std::printf("------------------------------------------------------------\n");
    std::printf("WROTE %.2f GiB (%llu pages)  threads=%d\n", giB,
                (unsigned long long)num_pages, nthreads);
    std::printf("wall        : %.2fs -> %.2f GiB/s (incl host fill + H2D)\n",
                wall_sec, giB / (wall_sec > 0 ? wall_sec : 1e-9));
    // write_only_sec is the SUM of per-thread cuFileWrite times; it equals the
    // wall's write phase only at threads=1. At threads>1 ops overlap, so use the
    // wall number as the headline concurrent BW.
    if (nthreads == 1)
        std::printf("cuFileWrite : %.2fs -> %.2f GiB/s (GPU->NVMe only)\n",
                    write_only_sec, giB / (write_only_sec > 0 ? write_only_sec : 1e-9));
    else
        std::printf("(cuFileWrite sum across threads: %.2fs; concurrent -> see wall BW above)\n",
                    write_only_sec);
    return 0;
}
