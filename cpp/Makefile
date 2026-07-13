# gdsbench — cuFile paged KV cache bench (C++)
#
# g++ + -lcudart -lcufile (no nvcc needed; cudaMalloc/Memcpy are in libcudart).
CUDA_HOME ?= /usr/local/cuda
CXX      ?= g++
CXXFLAGS ?= -O2 -std=c++17 -Wall -I$(CUDA_HOME)/include -I.
# -Wl,-rpath bakes the CUDA lib dir into the binary so LD_LIBRARY_PATH isn't
# needed at run time; -Wl,-rpath,'$ORIGIN' lets you ship the .so next to the bin.
LDFLAGS   = -L$(CUDA_HOME)/lib64 -Wl,-rpath,$(CUDA_HOME)/lib64 -Wl,-rpath,'$$ORIGIN'
LDLIBS    = $(LDFLAGS) -lcudart -lcufile

BINS = bench_write bench_read decode_err

all: $(BINS)

bench_write: bench_write.cpp cufile_bench.h
	$(CXX) $(CXXFLAGS) -o $@ bench_write.cpp $(LDLIBS)

bench_read: bench_read.cpp cufile_bench.h
	$(CXX) $(CXXFLAGS) -o $@ bench_read.cpp $(LDLIBS)

decode_err: decode_err.cpp
	$(CXX) $(CXXFLAGS) -o $@ decode_err.cpp $(LDLIBS)

clean:
	rm -f $(BINS)

.PHONY: all clean
