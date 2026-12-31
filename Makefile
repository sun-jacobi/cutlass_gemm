NVCC := nvcc
VARCH := compute_90a
ARCH := sm_90a
CUTLASS_INC := third_party/cutlass/include
M ?= 4096
N ?= 4096
K ?= 4096

NVCC_FLAGS := -O3 -std=c++17 -gencode=arch=$(VARCH),code=$(ARCH) \
	--expt-relaxed-constexpr --expt-extended-lambda -lineinfo \
	-Iinclude -I$(CUTLASS_INC)

bench: test/test_gemm.cu include/harness.cuh include/gemm.cuh
	$(NVCC) $(NVCC_FLAGS) test/test_gemm.cu -lcublas -lcupti -o bench

run: bench
	./bench $(M) $(N) $(K)

profile: bench
	ncu --set full --profile-from-start off -f -o profile ./bench --profile $(M) $(N) $(K)

nsys: bench
	nsys profile --capture-range=cudaProfilerApi --force-overwrite=true -o profile ./bench --profile $(M) $(N) $(K)

clean:
	rm -f bench profile.ncu-rep profile.nsys-rep profile.sqlite
