#pragma once

#include <cute/tensor.hpp>
#include "harness.cuh"
#include <cuda_runtime.h>
#include <iostream>

#include "cutlass/cluster_launch.hpp"
#include "cutlass/arch/barrier.h"
#include "cutlass/arch/reg_reconfig.h"
#include "cute/arch/cluster_sm90.hpp"

using namespace cute;

#define PRINT(a) do { \
    print(#a " = ");      \
    print(a);             \
    print("\n");            \
} while (0)


template<class TA, class TB, class TC, 
         class SmemLayoutA, class SmemLayoutB, class SmemLayoutC>
struct SharedStorage {
    static constexpr int kNumStages = size<2>(SmemLayoutA{});

    alignas(128) ArrayEngine<TA, cosize_v<SmemLayoutA>> A;
    alignas(128) ArrayEngine<TB, cosize_v<SmemLayoutB>> B;
    alignas(128) ArrayEngine<TC, cosize_v<SmemLayoutC>> C;
    using TransactionBarrier = cutlass::arch::ClusterTransactionBarrier;
    using Barrier = cutlass::arch::ClusterBarrier;
    alignas(8) TransactionBarrier full_barriers[kNumStages]; 
    alignas(8) Barrier empty_barriers[kNumStages];
};


template<class ProblemShape,
         class TiledMMA, 
         class TmaA, class TmaB, class TmaC,
         class SmemLayoutA, class SmemLayoutB, class SmemLayoutC,
         int kNumMathThreads, int kNumTmaThreads>
__global__ __launch_bounds__(kNumMathThreads + kNumTmaThreads, 1) void gemm_impl(
    ProblemShape prob_shape,
    TiledMMA tiled_mma,
    CUTE_GRID_CONSTANT TmaA const tma_a,
    CUTE_GRID_CONSTANT TmaB const tma_b,
    CUTE_GRID_CONSTANT TmaC const tma_c) {
    extern __shared__ __align__(1024) char smem_buf[];

    using SharedStorage_t = SharedStorage<half_t, half_t, half_t, SmemLayoutA, SmemLayoutB, SmemLayoutC>;
    auto* smem = reinterpret_cast<SharedStorage_t *>(smem_buf);
    auto& full_barriers = smem->full_barriers;
    auto& empty_barriers = smem->empty_barriers;

    constexpr int kStages = SharedStorage_t::kNumStages;

    auto [M, N, K] = prob_shape;
    const uint32_t tid = threadIdx.x;
    const uint32_t warp_idx = __shfl_sync(0xffffffff, tid / 32, 0);

    if (warp_idx == 0 and cute::elect_one_sync()) {
        cute::prefetch_tma_descriptor(tma_a.get_tma_descriptor());
        cute::prefetch_tma_descriptor(tma_b.get_tma_descriptor());
        cute::prefetch_tma_descriptor(tma_c.get_tma_descriptor());
    }
    __syncwarp();

    if (warp_idx == 1 and cute::elect_one_sync()) {
        #pragma unroll
        for (int k = 0; k < kStages; ++k) {
            full_barriers->init(1);
            empty_barriers->init(128);
        }
        cutlass::arch::fence_barrier_init();
    }
    

    if (tid < kNumTmaThreads) {
        cutlass::arch::warpgroup_reg_dealloc<40>();
        if (warp_idx == 0 and cute::elect_one_sync()) {
            
        }
        
    } else {
        cutlass::arch::warpgroup_reg_alloc<232>();
        const int slide_id = tid - kNumTmaThreads;
        auto thr_mma = tiled_mma.get_slice(slide_id);
        
    }
}

// A: (M, K)
// B: (N, K)
// C: (M, N)

// TN (i.e. A and B are K-major)
void gemm(const half_t * A, const half_t* B, half_t* C,
                    int M, int N, int K) {       
    
    constexpr auto kNumStages = Int<3>{};
    constexpr auto kTileM = Int<64>{};
    constexpr auto kTileN = Int<128>{};
    constexpr auto kTileK = Int<64>{};
    constexpr int kNumTmaThreads = 128;
    constexpr int kNumMathThreads = 128;

    auto prob_shape = make_shape(M, N, K);
    auto sA = tile_to_shape(GMMA::Layout_K_SW128_Atom<half_t>{}, make_shape(kTileM, kTileK, kNumStages));
    auto sB = tile_to_shape(GMMA::Layout_K_SW128_Atom<half_t>{}, make_shape(kTileN, kTileK, kNumStages));
    auto sC = tile_to_shape(GMMA::Layout_K_SW128_Atom<half_t>{}, make_shape(kTileM, kTileN));
    
    TiledMMA tiled_mma = make_tiled_mma(SM90_64x128x16_F16F16F16_SS<GMMA::Major::K, GMMA::Major::K>{});

    auto mA = make_tensor(A, make_shape(M, K), make_stride(K, Int<1>{}));
    auto mB = make_tensor(B, make_shape(N, K), make_stride(K, Int<1>{}));
    auto mC = make_tensor(C, make_shape(M, N), make_stride(N, Int<1>{}));

    auto tmaA = make_tma_copy(SM90_TMA_LOAD{}, mA, sA(_, _, 0));
    auto tmaB = make_tma_copy(SM90_TMA_LOAD{}, mB, sB(_, _, 0));
    auto tmaC = make_tma_copy(SM90_TMA_STORE{}, mC, sC);

    int num_sm;
    cudaDeviceGetAttribute(&num_sm, cudaDevAttrMultiProcessorCount, 0);

    constexpr int num_thread = kNumMathThreads + kNumTmaThreads;
    dim3 blockDim(num_thread);
    dim3 gridDim(num_sm);
    dim3 clusterDim(1, 1, 1);

    auto* kernel = 
        &gemm_impl<decltype(prob_shape),
                   decltype(tiled_mma),
                   decltype(tmaA), decltype(tmaB), decltype(tmaC), 
                   decltype(sA), decltype(sB), decltype(sC),
                   kNumMathThreads, kNumTmaThreads>;

    int smem_bytes = sizeof(SharedStorage<half_t, half_t, half_t, decltype(sA), decltype(sB), decltype(sC)>);
    cudaFuncSetAttribute(kernel, cudaFuncAttributeMaxDynamicSharedMemorySize, smem_bytes);
    cutlass::ClusterLaunchParams params {gridDim, blockDim, clusterDim, smem_bytes};
    cutlass::launch_kernel_on_cluster(params, reinterpret_cast<void *>(kernel), prob_shape, tiled_mma, tmaA, tmaB, tmaC);
    CUTE_CHECK_LAST();
}
