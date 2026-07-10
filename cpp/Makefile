# gdsbench — cuFile paged KV cache bench (C++)
#
# g++ + -lcudart -lcufile (no nvcc needed; cudaMalloc/Memcpy are in libcudart).
CUDA_HOME ?= /usr/local/cuda
CXX      ?= g++
CXXFLAGS ?= -O2 -std=c++17 -Wall -I$(CUDA_HOME)/include -I.
LDLIBS    = -L$(CUDA_HOME)/lib64 -lcudart -lcufile

BINS = bench_write bench_read

all: $(BINS)

bench_write: bench_write.cpp cufile_bench.h
	$(CXX) $(CXXFLAGS) -o $@ bench_write.cpp $(LDLIBS)

bench_read: bench_read.cpp cufile_bench.h
	$(CXX) $(CXXFLAGS) -o $@ bench_read.cpp $(LDLIBS)

clean:
	rm -f $(BINS)

.PHONY: all clean
