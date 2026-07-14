# GDS KV Cache 直读 — 技术笔记

> 本文档整理 GDS (GPUDirect Storage) KV cache 直读项目从设计到落地的核心内容：存储布局、C++ bench 工具、踩坑记录、基准测试结果，以及背后的 NVMe/cuFile 性能原理。

---

## 1. 项目目标

不依赖 Mooncake 等框架，**从零**实现：把 LLM 推理的 KV cache 写到本地 NVMe 盘，再通过 **GDS (cuFile) 直接 DMA 读回 GPU 显存**（NVMe → GPU，绕过 host 内存中转），用来测"从 SSD 读 KV cache 的速度"。

- 单机、单 NVMe 盘，无 RDMA / 网络。
- page = 64 tokens，页内 layer-first 布局。
- 服务器无 Python 环境 → bench 用 C++ 实现（`g++` + `-lcudart -lcufile`，无需 nvcc）。

---

## 2. 存储布局

### 2.1 Page = 64 tokens，页内 layer-first

- **Page** = pool 文件里的物理单元，也是分配/释放粒度。
- 64 tokens / page（`PAGE_TOKENS = 64`）。
- **页内字节顺序 layer-first**：`L0_K, L0_V, L1_K, L1_V, …, L_{n-1}_K, L_{n-1}_V`。
- 每个 `Lx_K` / `Lx_V` 是 `[64, num_kv_heads, head_dim]` 的 C-contiguous 张量。

### 2.2 Page 大小公式

```
page_bytes = PAGE_TOKENS × num_layers × 2(K,V) × num_kv_heads × head_dim × dtype_bytes
```

典型配置（32 层 / 8 KV head / head_dim 128 / fp16）：

```
64 × 32 × 2 × 8 × 128 × 2 = 8,388,608 = 8 MiB
```

- pad 到 4096 对齐（cuFile 硬要求）；典型配置下天然 4K 对齐。
- **8 MiB 由模型几何决定，不是为 SSD 调的**，但恰好落在"带宽区"（见 §7.4）。

### 2.3 Pool 文件 + Manifest

- 单文件 `pool.bin` = page 序列；`page_id == page index`，偏移 = `page_id × page_bytes`，无需持久化页表。
- **追加写**：新页加到文件尾；释放页入 free-list；碎片超阈值时 compaction 重排。
- **manifest.json**：`request_id → [page_id, …]` + meta（形状/dtype/token 数）。原子写（`.tmp` + `fsync` + `os.replace`），崩溃不损坏。
- **崩溃恢复**：`空闲页 = [0, 总页数) − manifest 引用页`，靠 manifest + 文件大小重建，无额外日志。

---

## 3. C++ Bench 工具

### 3.1 文件结构

| 文件 | 职责 |
|------|------|
| `cpp/cufile_bench.h` | header-only：`PageLayout`、`GpuBuffer`（4K 对齐 cudaMalloc）、`CuFile`（RAII handle）、page fill/verify + 读写原语 |
| `cpp/bench_write.cpp` | 写 ~N GiB page 到 NVMe（`--threads` 并发） |
| `cpp/bench_read.cpp` | 批量读 + 带宽/延迟（`--shuffle --max-gib --warmup --repeat --verify --threads`） |
| `cpp/decode_err.cpp` | 打印 cuFile 错误枚举值，用于解码 status code |
| `cpp/Makefile` | `make`，`-Wl,-rpath` 烤入 CUDA 库路径 |

### 3.2 GpuBuffer —— 4K 对齐显存

```cpp
struct GpuBuffer {
    void* base;   // cudaMalloc 原始指针（free 用）
    void* ptr;    // base 内部上对齐到 4K 的指针（cuFile 用）
    GpuBuffer(size_t n) {
        cudaMalloc(&base, n + 4096);           // 多分 4K 保证对齐后空间够
        uintptr_t off = (4096 - (base % 4096)) % 4096;
        ptr = (char*)base + off;
    }
    ~GpuBuffer() { cudaFree(base); }
};
```

cuFile 三硬要求：**指针 4K 对齐、size 4K 对齐、offset 4K 对齐**。`cudaMalloc` 只保证 256B 对齐，所以手动多分 + 上对齐。

### 3.3 CuFile handle 注册

```c
CUfileDescr_t desc; memset(&desc, 0, sizeof(desc));
desc.type = CU_FILE_HANDLE_TYPE_OPAQUE_FD;   // = 1, Linux fd
desc.handle.fd = fd;
cuFileHandleRegister(&fh, &desc);
```

### 3.4 错误解码

cuFile 错误 = `CUFILEOP_BASE_ERR + N`（本机 base = 5000 = 0x1388）。`decode_err` 打印各 `CU_FILE_*` 数值，status 对上去就是名字。

```
0x1390 (5008) = base + 8 = CU_FILE_IO_NOT_SUPPORTED
```

---

## 4. 落地踩坑记录（按时间顺序）

| # | 现象 | 根因 | 修法 |
|---|------|------|------|
| 1 | `cuda_runtime.h: No such file` | `CUDA_HOME` 不是 `/usr/local/cuda` | `make CUDA_HOME=/真实路径/cuda-12.9` |
| 2 | 运行时 `libcudart.so.12: cannot open` | `-L` 只管链接期，运行期找不到 | `LD_LIBRARY_PATH` 或 Makefile 加 `-Wl,-rpath,$(CUDA_HOME)/lib64` |
| 3 | `cufileGetErrorString` undefined symbol | 某些 libcufile 版本头里 inline、.so 没导出 | 防御性绑定（`__attribute__((weak))` / try），缺失则回退 hex |
| 4 | `CU_FILE_TYPE_FS` / `desc.handle.fs.fd` 编译错 | cufile.h 版本不同，枚举/联合体成员名变 | 用头真实类型：`CU_FILE_HANDLE_TYPE_OPAQUE_FD` + `desc.handle.fd` |
| 5 | `cufileInit was not declared` | 这版没有 cufileInit | 改用 `cuFileDriverOpen()` |
| 6 | `CUfileError != 0` / 不能 cast | `CUfileError_t` 是 struct `{CUfileOpError err; CUresult cu_err;}` | `e.err == CU_FILE_SUCCESS` 判成功 |
| 7 | `cuFileHandleRegister failed: 0x1390` + `/dev/nvidia-fs0` 不存在 | nvidia_fs 加载但 udev 没建设备节点 | `mknod /dev/nvidia-fs0 c <major> 0; chmod 666` |
| 8 | `0x1390` = `CU_FILE_IO_NOT_SUPPORTED`，节点已建 | **NVMe logical block size = 512**，GDS direct 要求 4096 | `nvme format --lbaf=<4K index>`（破坏性，清盘） |

### 关键：第 8 条 —— NVMe 必须 4K LBA

```
cat /sys/block/nvmeXnY/queue/logical_block_size   # 必须 4096
```

若是 512，GDS 拒绝 direct。重格式化（**清盘**）：
```bash
sudo nvme id-ns /dev/nvmeXnY | grep -iE 'lbaf|in use'   # 找 4096 的 lbaf index
sudo nvme format /dev/nvmeXnY --lbaf=<index>            # 清盘
sudo partprobe /dev/nvmeXnY
cat /sys/block/nvmeXnY/queue/logical_block_size          # 应为 4096
sudo mkfs.ext4 /dev/nvmeXnY && sudo mount /dev/nvmeXnY /mnt/...
```

兜底（不能清盘）：`/etc/cufile.json` 设 `allow_compat_mode: true`，走 host 中转，但那不是真 GDS direct。

---

## 5. 基准测试结果

### 5.1 环境实测

- 盘：Samsung MZQL23T8HCLS-00A07（PCIe4 x4，3.5T），ext4，4K LBA（已格式化）。
- GPU buffer：4K 对齐 + cuFileBufRegister。
- page = 8 MiB，read_pages = 1024（8 GiB），顺序读，`--verify` 全过。

### 5.2 读带宽 vs 线程数

| threads | BW (GiB/s) | 每页 med 延迟 (μs) |
|---------|-----------|-------------------|
| 1 | 3.28 | 2,370 |
| 2 | 5.60 | 2,754 |
| 4 | **6.23** | 4,966 |
| 8 | 6.29 | 9,870 |
| 16 | 6.29 | 19,791 |
| 32 | 6.28 | 39,668 |

### 5.3 结论

1. **GDS direct 已打通**：3.28 → 6.29（近翻倍），单流 3.25 是 QD=1 伪天花板。
2. **sweet spot = 4 线程**（6.23 ≈ 8 线程 6.29 的 99%）。8 之后带宽不涨，只是延迟线性涨（设备饱和，排队）。
3. **6.29 GiB/s 是这块盘的 GDS 直读天花板**（PCIe4 x4 理论 ~8 GB/s，扣开销 6+ 是实际满速）。
4. **反直觉**：线程越多单命令延迟越长（2.37→4.97→9.87→39.7ms），但重叠后总吞吐更高 → 牺牲 latency 换 throughput。
5. `VERIFY: OK` 全程通过，页签名正确，无串页。

---

## 6. NVMe/cuFile 性能原理

### 6.1 一次 `read()` 的完整路径（O_DIRECT，cache miss）

```
应用 read(fd,buf,4K)
  → VFS：fd→inode，offset→文件逻辑块
  → 文件系统：Extent 树，文件块→LBA
  → 块层：构 BIO，合并，入 NVMe 提交队列(SQ)
  → NVMe 驱动：BIO→NVMe 命令（opcode+LBA+长度+DMA地址）
  → 写 Doorbell（PCIe 写事务，"摇铃"）
  → SSD 控制器：DMA 取命令，FTL 查 L2P，LBA→PBA(Channel/Die/Plane/Block/Page)
  → NAND：字线激活→感应放大→页缓存（tR 延迟）
  → DMA 回传数据到主机内存
  → 完成 MSI-X 中断→CQ→唤醒进程→read() 返回
```

### 6.2 两个正交的并行维度（核心）

| 维度 | 层级 | 是什么 | 决定 |
|------|------|--------|------|
| **大文件 / 顺序 LBA** | SSD 内部 | FTL 把一条命令的数据条带化到多 Die/Channel，内部并行读 | 天花板多高 |
| **多线程 / QD** | 主机端 | 同时几条命令在 NVMe SQ 里飞 | 离天花板多近 |

- **大文件**：一条 8MiB 命令内部就跨 Die 并行 → 所以单流 QD=1 已能 3.25（不是更糟）。
- **多线程**：多条命令重叠，填满命令间空转间隙 → 3.25 推到 6.29。
- 两者**正交互补**，要 6.29 两者都要。

### 6.3 为什么单线程大文件只有 3.25（不是 6.29）

QD=1 时命令串行，命令间有 round-trip 间隙，SSD 在间隙空转：

```
QD=1:  [读8MiB][等完成][发下一条][读8MiB][等完成]...
                         ↑ 间隙：SSD 空转
QD=4:  [读][读][读][读]...   ← 4 条重叠，间隙填满
```

单命令 8MiB 的 round-trip ~2.37ms，其中 NAND 实读 + DMA ~1.3ms，~1ms 是间隙。并发把间隙重叠掉。

### 6.4 IOPS

**IOPS = 每秒完成的 I/O 操作数（一条 NVMe 命令 = 一次操作）。** 关键关系：

```
带宽 = IOPS × 块大小
```

**IOPS 必须带块大小才有意义**：
- 4K 随机读 ~500K IOPS → 带宽 2 GB/s
- 8MiB 顺序读 ~800 IOPS → 带宽 6.4 GB/s

QD 对 IOPS（同带宽曲线的饱和模型）：
- QD1 IOPS ≈ 1/单命令延迟（延迟受限）
- 高 QD IOPS ≈ 能重叠多少命令（吞吐受限）
- 饱和后 IOPS 不涨，延迟排队涨

**测试**用 fio（4K randread，libaio + iodepth）：
```bash
sudo fio --name=randread --filename=/nvme.../fiotest --size=8G \
    --bs=4K --rw=randread --direct=1 --ioengine=libaio \
    --iodepth=32 --numjobs=4 --runtime=20 --time_based --group_reporting
```
企业 PCIe4 NVMe 4K 随机读 spec 一般 500K~1M IOPS。

### 6.5 大块 vs 小块 —— 1 条 8MiB vs 2048 条 4K

```
8 MiB / 4 KiB = 2048（2^11）
```

同样 8MiB 数据，两种发法：

| 发法 | 命令数 | round-trip | 路径 | 8MiB 耗时 |
|------|--------|-----------|------|----------|
| 1 条 8MiB | 1 | 1 次 | 带宽路：SSD 内部 2048 块跨 Die 并行读 | ~1.3ms（6.29 GiB/s）|
| 2048 条 4K | 2048 | 2048 次 | IOPS 路：每条单独排队+DMA+中断 | 慢得多 |

"大块"本质：把 8MiB 打包成**一条命令**，让 SSD 一次 round-trip 内部并行读完，而不是拆 2048 次小往返。

### 6.6 为什么 8MiB 落在带宽区

经验阈值：单命令 **≥ 几百 KB → 带宽受限；< → 延迟/IOPS 受限**。
- 8MiB 命令：round-trip 固定开销 ~几十 μs，搬 8MiB ~1.3ms，开销占比 <5% → 带宽受限。
- 4K 命令：round-trip ~100μs，搬 4K ~几 μs，开销占比 >95% → 延迟受限。

page=8MiB 由模型几何决定，**恰好天然落在带宽区**，无需人为调。若模型小到 page=64KB，单命令偏 IOPS 区，要靠 QD 拼 IOPS。

---

## 7. 关键命令速查

### 7.1 编译运行

```bash
cd cpp
export CUDA_HOME=/home/opt/pfs/.../cuda-12.9
make clean && make

# 小规模自检
POOL=/nvme1n1/kv/pool.bin
./bench_write --pool $POOL --size-gib 1 --layers 32 --kv-heads 8 --head-dim 128 --dtype fp16
./bench_read  --pool $POOL --layers 32 --kv-heads 8 --head-dim 128 --dtype fp16 --verify

# 200GiB + 并发读
./bench_write --pool $POOL --size-gib 200 --layers 32 --kv-heads 8 --head-dim 128 --dtype fp16 --threads 8
./bench_read  --pool $POOL --layers 32 --kv-heads 8 --head-dim 128 --dtype fp16 --verify --repeat 3 --threads 8

# 随机读采样
./bench_read --pool $POOL --layers 32 --kv-heads 8 --head-dim 128 --dtype fp16 --shuffle --max-gib 10 --repeat 3 --threads 8

# 扫描线程数找 sweet spot
for T in 1 2 4 8 16 32; do ./bench_read --pool $POOL --layers 32 --kv-heads 8 --head-dim 128 --dtype fp16 --threads $T --verify; done
```

### 7.2 环境诊断

```bash
# nvidia-fs 驱动 + 设备节点
lsmod | grep nvidia_fs
ls -l /dev/nvidia-fs0
grep -i nvidia /proc/devices      # 取 nvidia-fs 的 major

# 若 /dev/nvidia-fs0 缺失：
sudo mknod /dev/nvidia-fs0 c <major> 0 && sudo chmod 666 /dev/nvidia-fs0

# NVMe LBA（必须 4096）
cat /sys/block/nvme3n1/queue/logical_block_size

# 解码 cuFile 错误码
./decode_err    # 找值 = status 的那行

# cuFile compat 兜底（非真 direct）
sudo tee /etc/cufile.json >/dev/null <<'EOF'
{"allow_compat_mode": true, "use_compat_mode": false}
EOF

# IOPS 基线（fio 4K 随机读）
sudo fio --name=randread --filename=/nvme.../fiotest --size=8G \
    --bs=4K --rw=randread --direct=1 --ioengine=libaio \
    --iodepth=32 --numjobs=4 --runtime=20 --time_based --group_reporting
```

---

## 8. 一句话总结

> **大文件决定天花板多高**（FTL 条带化让单条命令内部跨 Die 并行，8MiB 命令 QD1 已有 3.25）；**多线程/QD 决定离天花板多近**（多条命令重叠，填满命令间空转间隙，从 3.25 推到 6.29）。8MiB = `64×32×2×8×128×2`，是 KV cache 几何决定的，恰好落在带宽区。GDS direct 的硬前提：NVMe logical block size 必须 4096（512 会报 `CU_FILE_IO_NOT_SUPPORTED`）。
