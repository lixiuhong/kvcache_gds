// bench_write: write ~N GiB of paged KV cache to a local NVMe pool via cuFile
// (GPU memory -> NVMe, no host bounce). Each page carries a page_id signature so
// bench_read can verify correctness.
//
// Build:  make bench_write   (g++ + -lcudart -lcufile, no nvcc needed)
// Run example:
//   ./bench_write --pool /nvme1n1/kv/pool.bin --size-gib 200 \
//       --layers 32 --kv-heads 8 --head-dim 128 --dtype fp16
//   # tiny sanity check:
//   ./bench_write --size-gib 1 --layers 2 --kv-heads 4 --head-dim 128

#include "cufile_bench.h"

#include <cstdio>
#include <vector>

using namespace gdsbench;

int main(int argc, char** argv) {
    std::string pool = arg_str(argc, argv, "--pool", "pool.bin");
    double size_gib = arg_d(argc, argv, "--size-gib", 200.0);
    int layers = (int)arg_i(argc, argv, "--layers", 32);
    int kv_heads = (int)arg_i(argc, argv, "--kv-heads", 8);
    int head_dim = (int)arg_i(argc, argv, "--head-dim", 128);
    std::string dtype = arg_str(argc, argv, "--dtype", "fp16");

    PageLayout layout(layers, kv_heads, head_dim, dtype);
    size_t page_bytes = layout.page_bytes;
    uint64_t total = (uint64_t)(size_gib * (1ULL << 30));
    uint64_t num_pages = std::max<uint64_t>(1, total / page_bytes);
    uint64_t actual = num_pages * page_bytes;

    std::printf("pool=%s  size_gib=%.2f -> num_pages=%llu actual=%.2f GiB\n",
                pool.c_str(), size_gib, (unsigned long long)num_pages,
                (double)actual / (1 << 30));
    std::printf("layout: layers=%d kv_heads=%d head_dim=%d dtype=%s page_bytes=%zu\n",
                layers, kv_heads, head_dim, dtype.c_str(), page_bytes);

    cufile_init_once();
    // cudaMalloc establishes the primary CUDA context cuFile needs.
    GpuBuffer buf(page_bytes);
    register_buf(buf.ptr, page_bytes);

    CuFile cf(pool, /*create=*/true);
    if (ftruncate(cf.fd, (off_t)(num_pages * page_bytes)) != 0)
        throw GpuError(std::string("ftruncate: ") + std::strerror(errno));

    std::vector<uint8_t> host(page_bytes);

    auto wall0 = std::chrono::steady_clock::now();
    double write_only_sec = 0.0;
    for (uint64_t pid = 0; pid < num_pages; ++pid) {
        fill_page_host(host, pid, page_bytes);
        stage_to_gpu(buf.ptr, host);   // H2D fill (not counted in write_only)
        auto w0 = std::chrono::steady_clock::now();
        write_page(cf.fh, pid, buf.ptr, page_bytes);
        auto w1 = std::chrono::steady_clock::now();
        write_only_sec += std::chrono::duration<double>(w1 - w0).count();
        if ((pid + 1) % 1000 == 0)
            std::fprintf(stderr, "  wrote %llu/%llu pages\r",
                         (unsigned long long)(pid + 1), (unsigned long long)num_pages);
    }
    auto wall1 = std::chrono::steady_clock::now();
    double wall_sec = std::chrono::duration<double>(wall1 - wall0).count();

    double giB = (double)actual / (1 << 30);
    std::printf("------------------------------------------------------------\n");
    std::printf("WROTE %.2f GiB (%llu pages)\n", giB, (unsigned long long)num_pages);
    std::printf("wall        : %.2fs -> %.2f GiB/s (incl host fill + H2D)\n",
                wall_sec, giB / (wall_sec > 0 ? wall_sec : 1e-9));
    std::printf("cuFileWrite : %.2fs -> %.2f GiB/s (GPU->NVMe only)\n",
                write_only_sec, giB / (write_only_sec > 0 ? write_only_sec : 1e-9));
    return 0;
}
