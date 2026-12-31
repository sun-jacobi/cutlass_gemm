NVCC := nvcc
VARCH := compute_90a
ARCH := sm_90a
CUTLASS_INC := third_party/cutlass/include

NVCC_FLAGS := -O3 -std=c++17 -gencode=arch=$(VARCH),code=$(ARCH) \
	--expt-relaxed-constexpr --expt-extended-lambda -lineinfo \
	-Iinclude -I$(CUTLASS_INC)

bench: test/test_gemm.cu include/harness.cuh include/gemm.cuh
	$(NVCC) $(NVCC_FLAGS) test/test_gemm.cu -lcublas -lcupti -o bench

run: bench
	./bench

clean:
	rm -f bench
