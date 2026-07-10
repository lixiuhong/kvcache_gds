// bench_read: batch-read a pool written by bench_write, measure cuFile read
// bandwidth (NVMe -> GPU) and per-page latency. Supports --shuffle, --max-gib,
// --warmup-pages, --repeat, --verify.
//
// Build:  make bench_read
// Run example:
//   ./bench_read --pool /nvme1n1/kv/pool.bin --size-gib 200 \
//       --layers 32 --kv-heads 8 --head-dim 128 --dtype fp16 --verify --repeat 3
//   # random-read sample 10 GiB:
//   ./bench_read --pool ... --shuffle --max-gib 10 --repeat 3

#include "cufile_bench.h"

#include <algorithm>
#include <cstdio>
#include <random>
#include <vector>

using namespace gdsbench;

int main(int argc, char** argv) {
    std::string pool = arg_str(argc, argv, "--pool", "pool.bin");
    double size_gib = arg_d(argc, argv, "--size-gib", 0.0);   // 0 = read whole file
    double max_gib = arg_d(argc, argv, "--max-gib", 0.0);
    int layers = (int)arg_i(argc, argv, "--layers", 32);
    int kv_heads = (int)arg_i(argc, argv, "--kv-heads", 8);
    int head_dim = (int)arg_i(argc, argv, "--head-dim", 128);
    std::string dtype = arg_str(argc, argv, "--dtype", "fp16");
    bool shuffle = has_flag(argc, argv, "--shuffle");
    long seed = arg_i(argc, argv, "--seed", 0);
    int warmup = (int)arg_i(argc, argv, "--warmup-pages", 8);
    int repeat = (int)arg_i(argc, argv, "--repeat", 1);
    bool verify = has_flag(argc, argv, "--verify");

    PageLayout layout(layers, kv_heads, head_dim, dtype);
    size_t page_bytes = layout.page_bytes;

    // Determine page count from file size (no manifest needed).
    struct stat st;
    if (::stat(pool.c_str(), &st) != 0)
        throw GpuError("stat " + pool + ": " + std::strerror(errno));
    if (size_gib > 0)
        st.st_size = std::min<off_t>(st.st_size, (off_t)(size_gib * (1ULL << 30)));
    uint64_t num_pages = (uint64_t)st.st_size / page_bytes;
    if (num_pages == 0) throw GpuError("file too small: " + std::to_string(st.st_size) + " bytes");

    uint64_t read_pages = num_pages;
    if (max_gib > 0) read_pages = std::min<uint64_t>(num_pages, (uint64_t)(max_gib * (1ULL << 30) / page_bytes));
    uint64_t total_bytes = read_pages * page_bytes;

    std::printf("pool=%s  pages_in_file=%llu pages_to_read=%llu (%.2f GiB)  order=%s\n",
                pool.c_str(), (unsigned long long)num_pages, (unsigned long long)read_pages,
                (double)total_bytes / (1 << 30), shuffle ? "shuffle" : "sequential");
    std::printf("verify=%d repeat=%d warmup=%d  page_bytes=%zu\n",
                (int)verify, repeat, warmup, page_bytes);

    cufile_init_once();
    GpuBuffer buf(page_bytes);
    register_buf(buf.ptr, page_bytes);
    CuFile cf(pool, /*create=*/false);

    std::vector<uint64_t> order(read_pages);
    for (uint64_t i = 0; i < read_pages; ++i) order[i] = i;
    if (shuffle) std::shuffle(order.begin(), order.end(), std::mt19937((unsigned)seed));

    // warm-up (untimed)
    for (uint64_t i = 0; i < (uint64_t)warmup && i < read_pages; ++i)
        read_page(cf.fh, order[i], buf.ptr, page_bytes);

    double giB = (double)total_bytes / (1 << 30);
    std::vector<double> bw_per_repeat;
    std::vector<double> all_lat;
    for (int r = 0; r < repeat; ++r) {
        auto t0 = std::chrono::steady_clock::now();
        std::vector<double> lat;
        lat.reserve(read_pages);
        for (uint64_t i = 0; i < read_pages; ++i) {
            uint64_t pid = order[i];
            auto s0 = std::chrono::steady_clock::now();
            read_page(cf.fh, pid, buf.ptr, page_bytes);
            double us = std::chrono::duration<double, std::micro>(
                std::chrono::steady_clock::now() - s0).count();
            lat.push_back(us);
            if (verify && !verify_page(buf.ptr, pid)) {
                std::fprintf(stderr, "\nVERIFY FAILED at page %llu (repeat %d)\n",
                             (unsigned long long)pid, r);
                return 1;
            }
        }
        auto t1 = std::chrono::steady_clock::now();
        double dt = std::chrono::duration<double>(t1 - t0).count();
        double bw = giB / (dt > 0 ? dt : 1e-9);
        bw_per_repeat.push_back(bw);
        all_lat.insert(all_lat.end(), lat.begin(), lat.end());
        LatStats ls = latency_stats(lat);
        std::printf("[repeat %d/%d] %.2f GiB in %.2fs -> %.2f GiB/s  "
                    "latency(us): min=%.1f med=%.1f p99=%.1f max=%.1f\n",
                    r + 1, repeat, giB, dt, bw, ls.min_us, ls.med_us, ls.p99_us, ls.max_us);
    }
    std::printf("------------------------------------------------------------\n");
    if (bw_per_repeat.size() > 1) {
        double mn = *std::min_element(bw_per_repeat.begin(), bw_per_repeat.end());
        double mx = *std::max_element(bw_per_repeat.begin(), bw_per_repeat.end());
        double mean = 0; for (double b : bw_per_repeat) mean += b; mean /= bw_per_repeat.size();
        std::printf("read BW over %d repeats: mean=%.2f min=%.2f max=%.2f GiB/s\n",
                    repeat, mean, mn, mx);
    } else {
        std::printf("read BW = %.2f GiB/s\n", bw_per_repeat[0]);
    }
    LatStats ls = latency_stats(all_lat);
    std::printf("all-page latency(us): min=%.1f med=%.1f p99=%.1f max=%.1f\n",
                ls.min_us, ls.med_us, ls.p99_us, ls.max_us);
    if (verify) std::printf("VERIFY: OK\n");
    return 0;
}
