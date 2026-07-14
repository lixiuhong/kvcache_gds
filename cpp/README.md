# gdsbench (C++) — cuFile paged KV cache bench

C++ port of the bench (the Python version under `../bench/` is for macOS host dev;
this one runs where there's no Python). Writes ~N GiB of paged KV cache to local
NVMe via GPUDirect Storage (GPU→NVMe), then batch-reads it back (NVMe→GPU) and
reports read bandwidth + per-page latency.

No nvcc, no Python, no JSON. `g++` + `-lcudart -lcufile`.

## Files

| File | Purpose |
|------|---------|
| `cufile_bench.h` | Header-only: `PageLayout` (layer-first math), `GpuBuffer` (4KiB-aligned `cudaMalloc`), `CuFile` (RAII handle over O_DIRECT fd), page fill/verify + read/write primitives. |
| `bench_write.cpp` | Write ~N GiB of pages (each tagged with a page_id signature). |
| `bench_read.cpp` | Batch-read all pages; report read BW + latency (min/med/p99/max). Supports `--shuffle --max-gib --warmup-pages --repeat --verify`. |
| `Makefile` | `make bench_write bench_read`. |

## Build

```bash
cd cpp
make           # builds bench_write and bench_read
# if CUDA is elsewhere:
make CUDA_HOME=/path/to/cuda
```

Requires: the CUDA toolkit (`cuda_runtime.h`, `libcudart`) and GDS (`cufile.h`,
`libcufile.so`). Set `CUDA_HOME` (default `/usr/local/cuda`).

## Prereqs (one-time, on the server)

1. **GPUDirect Storage driver loaded:**
   ```bash
   lsmod | grep nvidia_fs          # must list nvidia_fs
   ```
2. **`/dev/nvidia-fs0` exists** — if missing (nvidia_fs loaded but no device node),
   create it:
   ```bash
   grep -i nvidia /proc/devices    # find the nvidia_fs major number, e.g. 511
   sudo mknod /dev/nvidia-fs0 c <MAJOR> 0
   sudo chmod 666 /dev/nvidia-fs0
   ```
   Persistent: a udev rule + helper script (see ../README.md "GDS device node").
3. **Pool on a GDS-compatible filesystem** (ext4/xfs, block size 4096):
   ```bash
   stat -f /nvme1n1/kv     # Block size must be 4096
   ```

## Step-by-step run

### Step 1 — tiny sanity (1 GiB, write + read + verify)

```bash
POOL=/nvme1n1/kv/pool.bin

./bench_write --pool $POOL --size-gib 1 \
    --layers 32 --kv-heads 8 --head-dim 128 --dtype fp16

./bench_read --pool $POOL \
    --layers 32 --kv-heads 8 --head-dim 128 --dtype fp16 --verify
# expected: "VERIFY: OK" + a read BW number
```

If `cuFileHandleRegister failed: status=0x...`, decode via the header:
```bash
grep -n "$(printf '%x' 0xXXXX)" $(find $(CUDA_HOME) -name cufile_api.h | head -1)
```
and check the two prereqs above.

### Step 2 — write ~200 GiB

```bash
./bench_write --pool $POOL --size-gib 200 \
    --layers 32 --kv-heads 8 --head-dim 128 --dtype fp16
# prints: "WROTE 200.00 GiB (... pages)" + wall & cuFileWrite-only BW
```

Default config: 32 layers / 8 KV heads / head_dim 128 / fp16 → page = 8 MiB,
~25600 pages.

### Step 3 — batch read + bandwidth

```bash
./bench_read --pool $POOL --size-gib 200 \
    --layers 32 --kv-heads 8 --head-dim 128 --dtype fp16 --verify --repeat 3 --threads 16
```

### Concurrency: sweep `--threads`

Single-threaded sync cuFile (QD=1) tops out around the device's single-stream
limit (~3 GiB/s here). Both bench_write and bench_read take `--threads N` (default
8): each thread has its own registered GPU buffer and issues concurrent sync
`cuFileRead`/`cuFileWrite` calls, raising NVMe queue depth. Sweep to find the
sweet spot:

```bash
for T in 1 2 4 8 16 32; do
  echo "=== threads=$T ==="
  ./bench_read --pool $POOL --size-gib 8 --layers 32 --kv-heads 8 --head-dim 128 --threads $T
done
```

Read is the clean concurrent number (no host fill in the hot path). Write wall BW
includes the per-page host→GPU fill, so it scales less than read; the read number
is the headline GDS-direct figure.

### Step 4 — random-read sample (optional)

```bash
./bench_read --pool $POOL \
    --layers 32 --kv-heads 8 --head-dim 128 --dtype fp16 \
    --shuffle --max-gib 10 --repeat 3
```

## cuFile API notes (this header version)

Verified against `cufile.h` shipping with CUDA 12.9 (cuFile GDS). The registration
and error handling use these exact types:

```c
// init: no cufileInit() in this version; use cuFileDriverOpen()
CUfileError_t cuFileDriverOpen(void);

// handle registration
CUfileDescr_t desc; memset(&desc, 0, sizeof(desc));
desc.type = CU_FILE_HANDLE_TYPE_OPAQUE_FD;   // = 1, Linux fd
desc.handle.fd = fd;                          // union { int fd; void *handle; }
cuFileHandleRegister(&fh, &desc);

// error checking: CUfileError_t is a struct, not an int
//   struct CUfileError { CUfileOpError err; CUresult cu_err; };
// success: e.err == CU_FILE_SUCCESS
```

`cuFileRead`/`cuFileWrite` return `ssize_t` (>=0 bytes, negative on error). These
are in the header verbatim, so C++ compiles against the real types — no ABI
guessing. If your CUDA/GDS version differs, the compiler points at the exact
line to fix (most likely the `type` macro or `handle` union member).

## Decoding a cuFile error code

cuFile errors are `CUFILEOP_BASE_ERR + N` (base = 5000 = 0x1388 on this version).
`decode_err` prints each `CU_FILE_*` enum's numeric value so a status code
matches its name:

```bash
make CUDA_HOME=... decode_err && ./decode_err
# find the line whose value equals your status; e.g. 0x1390 (5008) = base+8
# = CU_FILE_IO_NOT_SUPPORTED
```

## Troubleshooting: `cuFileHandleRegister failed: status=0x1390`

`0x1390` = `CU_FILE_IO_NOT_SUPPORTED` ("GPUDirect Storage not supported on
current file"). Everything else checks out (`nvidia_fs` loaded, `/dev/nvidia-fs0`
present, GPU buffer registered) — the rejection is about the **backing NVMe
device's LBA format**. GDS direct requires the device **logical block size = 4096**;
a 512-byte LBA namespace is rejected.

Check:
```bash
cat /sys/block/nvmeXnY/queue/logical_block_size    # must be 4096 for GDS direct
```
If it's 512, reformat the namespace to 4K LBA (**destructive — wipes the disk**):
```bash
sudo nvme id-ns /dev/nvmeXnY | grep -iE 'lbaf|in use'   # find the 4096 lbaf index
sudo nvme format /dev/nvmeXnY --lbaf=<that index>        # wipes data
sudo partprobe /dev/nvmeXnY
cat /sys/block/nvmeXnY/queue/logical_block_size          # should now be 4096
sudo mkfs.ext4 /dev/nvmeXnY && sudo mount /dev/nvmeXnY /mnt/...
```
Fallback if the disk can't be reformatted: `/etc/cufile.json` with
`"allow_compat_mode": true` routes I/O through host pinned memory (works, but
the measured bandwidth is the host-bounce path, **not true GDS direct**).

## v1 limits

- Whole-page I/O (one cuFileRead/Write per page); async batch
  (`cuFileReadAsync`) is a future task.
- No manifest — the reader derives page count from the file size and reads all
  pages (sequential or shuffled). Fine for a bandwidth test; per-request reads
  would need the manifest the Python `KVStore` uses.
- Page must be a multiple of 4 KiB (true for all reasonable configs).
