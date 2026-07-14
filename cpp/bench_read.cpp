// bench_read: batch-read a pool written by bench_write, measure cuFile read
// bandwidth (NVMe -> GPU) and per-page latency. Supports --shuffle, --max-gib,
// --warmup-pages, --repeat, --verify, and --threads (concurrent reads to raise
// NVMe queue depth).
//
// Build:  make bench_read
// Run example:
//   ./bench_read --pool /nvme1n1/kv/pool.bin --size-gib 200
//       --layers 32 --kv-heads 8 --head-dim 128 --dtype fp16 --verify --repeat 3 --threads 16
//   # random-read sample 10 GiB:
//   ./bench_read --pool ... --shuffle --max-gib 10 --repeat 3 --threads 16

#include "cufile_bench.h"

#include <algorithm>
#include <atomic>
#include <cstdio>
#include <random>
#include <thread>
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
    int nthreads = std::max(1, (int)arg_i(argc, argv, "--threads", 8));

    PageLayout layout(layers, kv_heads, head_dim, dtype);
    size_t page_bytes = layout.page_bytes;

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
    std::printf("verify=%d repeat=%d warmup=%d threads=%d  page_bytes=%zu\n",
                (int)verify, repeat, warmup, nthreads, page_bytes);

    cufile_init_once();
    std::vector<GpuBuffer> bufs;
    for (int t = 0; t < nthreads; ++t) bufs.emplace_back(page_bytes);
    for (auto& b : bufs) register_buf(b.ptr, page_bytes);
    CuFile cf(pool, /*create=*/false);

    std::vector<uint64_t> order(read_pages);
    for (uint64_t i = 0; i < read_pages; ++i) order[i] = i;
    if (shuffle) std::shuffle(order.begin(), order.end(), std::mt19937((unsigned)seed));

    // warm-up (untimed): single thread, a few pages.
    for (uint64_t i = 0; i < (uint64_t)warmup && i < read_pages; ++i)
        read_page(cf.fh, order[i], bufs[0].ptr, page_bytes);

    double giB = (double)total_bytes / (1 << 30);
    std::vector<double> bw_per_repeat;
    std::vector<double> all_lat;
    for (int r = 0; r < repeat; ++r) {
        std::vector<std::vector<double>> lats(nthreads);
        std::atomic<int> fail_flag{0};
        std::vector<std::string> errs(nthreads);

        auto t0 = std::chrono::steady_clock::now();
        std::vector<std::thread> ths;
        ths.reserve(nthreads);
        for (int t = 0; t < nthreads; ++t) {
            ths.emplace_back([&, t]() {
                try {
                    void* dst = bufs[t].ptr;
                    for (uint64_t i = t; i < read_pages; i += nthreads) {
                        uint64_t pid = order[i];
                        auto s0 = std::chrono::steady_clock::now();
                        read_page(cf.fh, pid, dst, page_bytes);
                        double us = std::chrono::duration<double, std::micro>(
                            std::chrono::steady_clock::now() - s0).count();
                        lats[t].push_back(us);
                        if (verify && !verify_page(dst, pid)) {
                            errs[t] = "verify failed at page " + std::to_string(pid);
                            fail_flag.store(1);
                        }
                    }
                } catch (const std::exception& e) {
                    errs[t] = std::string("thread error: ") + e.what();
                    fail_flag.store(1);
                }
            });
        }
        for (auto& th : ths) th.join();
        auto t1 = std::chrono::steady_clock::now();

        if (fail_flag.load()) {
            for (auto& e : errs)
                if (!e.empty()) std::fprintf(stderr, "%s\n", e.c_str());
            return 1;
        }

        double dt = std::chrono::duration<double>(t1 - t0).count();
        double bw = giB / (dt > 0 ? dt : 1e-9);
        bw_per_repeat.push_back(bw);
        std::vector<double> merged;
        for (auto& v : lats) merged.insert(merged.end(), v.begin(), v.end());
        all_lat.insert(all_lat.end(), merged.begin(), merged.end());
        LatStats ls = latency_stats(merged);
        std::printf("[repeat %d/%d] %.2f GiB in %.2fs -> %.2f GiB/s (threads=%d)  "
                    "latency(us): min=%.1f med=%.1f p99=%.1f max=%.1f\n",
                    r + 1, repeat, giB, dt, bw, nthreads,
                    ls.min_us, ls.med_us, ls.p99_us, ls.max_us);
    }
    std::printf("------------------------------------------------------------\n");
    if (bw_per_repeat.size() > 1) {
        double mn = *std::min_element(bw_per_repeat.begin(), bw_per_repeat.end());
        double mx = *std::max_element(bw_per_repeat.begin(), bw_per_repeat.end());
        double mean = 0; for (double b : bw_per_repeat) mean += b; mean /= bw_per_repeat.size();
        std::printf("read BW over %d repeats (threads=%d): mean=%.2f min=%.2f max=%.2f GiB/s\n",
                    repeat, nthreads, mean, mn, mx);
    } else {
        std::printf("read BW (threads=%d) = %.2f GiB/s\n", nthreads, bw_per_repeat[0]);
    }
    LatStats ls = latency_stats(all_lat);
    std::printf("all-page latency(us): min=%.1f med=%.1f p99=%.1f max=%.1f\n",
                ls.min_us, ls.med_us, ls.p99_us, ls.max_us);
    if (verify) std::printf("VERIFY: OK\n");
    return 0;
}
