#pragma once

#include <cute/tensor.hpp>
#include "harness.cuh"
#include <cuda_runtime.h>
#include <iostream>

#include "cutlass/cluster_launch.hpp"
#include "cutlass/arch/barrier.h"
#include "cutlass/arch/reg_reconfig.h"
#include "cute/arch/cluster_sm90.hpp"
#include "cutlass/fast_math.h"

using namespace cute;

#define PRINT(a)                                                               \
  do {                                                                         \
    print(#a " = ");                                                           \
    print(a);                                                                  \
    print("\n");                                                               \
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

template <class ProblemShape, class TiledMMA, class TmaA, class TmaB,
          class TmaC, class SmemLayoutA, class SmemLayoutB, class SmemLayoutC,
          class ClusterShape, int kNumMathThreads, int kNumTmaThreads>
__global__
__launch_bounds__(kNumMathThreads + kNumTmaThreads,
                  1) void gemm_impl(ProblemShape prob_shape, TiledMMA tiled_mma,
                                    CUTE_GRID_CONSTANT TmaA const tma_a,
                                    CUTE_GRID_CONSTANT TmaB const tma_b,
                                    CUTE_GRID_CONSTANT TmaC const tma_c) {
  extern __shared__ __align__(1024) char smem_buf[];

  const uint32_t tid = threadIdx.x;
  const uint32_t warp_idx = __shfl_sync(0xffffffff, tid / 32, 0);

  if (warp_idx == 0 and cute::elect_one_sync()) {
    cute::prefetch_tma_descriptor(tma_a.get_tma_descriptor());
    cute::prefetch_tma_descriptor(tma_b.get_tma_descriptor());
    cute::prefetch_tma_descriptor(tma_c.get_tma_descriptor());
  }
  __syncwarp();

  using SharedStorage_t = SharedStorage<half_t, half_t, half_t, SmemLayoutA,
                                        SmemLayoutB, SmemLayoutC>;
  auto *smem = reinterpret_cast<SharedStorage_t *>(smem_buf);
  auto &full_barriers = smem->full_barriers;
  auto &empty_barriers = smem->empty_barriers;

  // (kTileM, kTileK, kNumStages)
  Tensor sA = make_tensor(make_smem_ptr(smem->A.begin()), SmemLayoutA{});
  Tensor sB = make_tensor(make_smem_ptr(smem->B.begin()), SmemLayoutB{});
  Tensor sC = make_tensor(make_smem_ptr(smem->C.begin()), SmemLayoutC{});

  constexpr int kNumStages = SharedStorage_t::kNumStages;
  constexpr auto kTileM = size<0>(SmemLayoutC{});
  constexpr auto kTileN = size<1>(SmemLayoutC{});
  constexpr auto kTileK = size<1>(SmemLayoutA{});

  constexpr int kTMATransactionBytes =
      sizeof(half_t) * (kTileM + kTileN) * kTileK;

  constexpr int kNumTMAMultiCast = size(ClusterShape{});
  constexpr uint16_t kMCastMaskA = (1 << size<0>(ClusterShape{})) - 1;

  auto [M, N, K] = prob_shape;
  const uint32_t num_tiles_m = cutlass::ceil_div(M, kTileM);
  const uint32_t num_tiles_n = cutlass::ceil_div(N, kTileN);
  const uint32_t num_tiles_k = cutlass::ceil_div(K, kTileK);
  const uint32_t num_tiles = num_tiles_m * num_tiles_n;

  Tensor mA = tma_a.get_tma_tensor(make_shape(M, K));
  Tensor mB = tma_b.get_tma_tensor(make_shape(N, K));
  Tensor mC = tma_c.get_tma_tensor(make_shape(M, N));

  auto cta_in_cluster = cute::block_id_in_cluster();

  if (warp_idx == 1 and cute::elect_one_sync()) {
#pragma unroll
    for (int stage = 0; stage < kNumStages; ++stage) {
      full_barriers[stage].init(1);
      empty_barriers[stage].init(kNumTMAMultiCast * kNumMathThreads / 32);
    }
    cutlass::arch::fence_barrier_init();
  }
  cute::cluster_sync();

  const auto get_coord = [&](int tile_id) {
    return make_tuple(tile_id / num_tiles_n, tile_id % num_tiles_n);
  };

  if (tid < kNumTmaThreads) {
    cutlass::arch::warpgroup_reg_dealloc<40>();

    if (warp_idx == 0 and cute::elect_one_sync()) {
      int stage = 0;
      int phase = 1;

      for (int tile_id = blockIdx.x; tile_id < num_tiles;
           tile_id += gridDim.x) {
        auto [m, n] = get_coord(tile_id);

        // (kTileM, kTileK, ceil_div(K, kTileK))
        Tensor gA =
            local_tile(mA, make_shape(kTileM, kTileK), make_coord(m, _));
        Tensor gB =
            local_tile(mB, make_shape(kTileN, kTileK), make_coord(n, _));

        auto [tAgA, tAsA] = tma_partition(
            tma_a, cta_in_cluster.x, make_layout(size<0>(ClusterShape{})),
            group_modes<0, 2>(sA), group_modes<0, 2>(gA));
        auto [tBgB, tBsB] =
            tma_partition(tma_b, group_modes<0, 2>(sB), group_modes<0, 2>(gB));

        for (int k = 0; k < num_tiles_k; ++k) {
          empty_barriers[stage].wait(phase);

          full_barriers[stage].arrive_and_expect_tx(kTMATransactionBytes);
          copy(tma_a.with(reinterpret_cast<uint64_t &>(full_barriers[stage]),
                          kMCastMaskA),
               tAgA(_, k), tAsA(_, stage));
          copy(tma_b.with(reinterpret_cast<uint64_t &>(full_barriers[stage])),
               tBgB(_, k), tBsB(_, stage));

          stage += 1;
          if (stage == kNumStages) {
            stage = 0;
            phase ^= 1;
          }
        }
      }
    }

  } else {
    cutlass::arch::warpgroup_reg_alloc<232>();
    auto thr_mma = tiled_mma.get_slice(tid - kNumTmaThreads);
    Tensor tCsA = thr_mma.partition_A(sA);
    Tensor tCsB = thr_mma.partition_B(sB);
    Tensor tCsC = thr_mma.partition_C(sC);
    Tensor tCrA = thr_mma.make_fragment_A(tCsA);
    Tensor tCrB = thr_mma.make_fragment_B(tCsB);
    Tensor tCrC = thr_mma.make_fragment_C(tCsC);

    int stage = 0;
    int phase = 0;

    for (int tile_id = blockIdx.x; tile_id < num_tiles; tile_id += gridDim.x) {
      auto [m, n] = get_coord(tile_id);

      clear(tCrC);
      for (int k = 0; k < num_tiles_k; ++k) {
        full_barriers[stage].wait(phase);
        warpgroup_fence_operand(tCrC);
        cute::gemm(tiled_mma, tCrA(_, _, _, stage), tCrB(_, _, _, stage), tCrC);
        warpgroup_commit_batch();
        warpgroup_wait<0>();
        warpgroup_fence_operand(tCrC);

        if (cute::elect_one_sync()) {
#pragma unroll
          for (int peer = 0; peer < kNumTMAMultiCast; peer++) {
            empty_barriers[stage].arrive(peer);
          }
        }

        stage += 1;
        if (stage == kNumStages) {
          stage = 0;
          phase ^= 1;
        }
      }

      Tensor gC = local_tile(mC, make_shape(kTileM, kTileN), make_coord(m, n));
      auto tCrC_f16 = make_tensor_like<half_t>(tCrC);
      // f32 -> f16
      copy(tCrC, tCrC_f16);

      if (tid == kNumTmaThreads) {
        tma_store_wait<0>();
      }
      cutlass::arch::NamedBarrier::sync(kNumMathThreads, 0);

      // Register -> Shared Memory
      copy(tCrC_f16, tCsC);
      tma_store_fence();
      cutlass::arch::NamedBarrier::sync(kNumMathThreads, 0);

      // Shared Memory -> Global Memory
      if (tid == kNumTmaThreads) {
        auto [tCgC_tma, tCsC_tma] =
            tma_partition(tma_c, group_modes<0, 2>(sC), group_modes<0, 2>(gC));
        copy(tma_c, tCsC_tma, tCgC_tma);
        tma_store_arrive();
      }
    }

    if (tid == kNumTmaThreads) {
      tma_store_wait<0>();
    }
  }
}

// A: (M, K), K-major
// B: (N, K), K-major
// C: (M, N), N-major
void gemm(const half_t * A, const half_t* B, half_t* C,
                    int M, int N, int K) {       
    
    constexpr auto kNumStages = Int<3>{};
    constexpr auto kTileM = Int<128>{};
    constexpr auto kTileN = Int<256>{};
    constexpr auto kTileK = Int<64>{};
    constexpr int kNumTmaThreads = 128;
    constexpr int kNumMathThreads = 128 * 2;

    auto prob_shape = make_shape(M, N, K);
    auto sA = tile_to_shape(GMMA::Layout_K_SW128_Atom<half_t>{}, make_shape(kTileM, kTileK, kNumStages));
    auto sB = tile_to_shape(GMMA::Layout_K_SW128_Atom<half_t>{}, make_shape(kTileN, kTileK, kNumStages));
    auto sC = tile_to_shape(GMMA::Layout_K_SW128_Atom<half_t>{}, make_shape(kTileM, kTileN));

    TiledMMA tiled_mma = make_tiled_mma(
        SM90_64x256x16_F32F16F16_SS<GMMA::Major::K, GMMA::Major::K>{},
        Layout<Shape<_2, _1, _1>>{});

    auto mA = make_tensor(A, make_shape(M, K), make_stride(K, Int<1>{}));
    auto mB = make_tensor(B, make_shape(N, K), make_stride(K, Int<1>{}));
    auto mC = make_tensor(C, make_shape(M, N), make_stride(N, Int<1>{}));

    using ClusterShape = Shape<_2, _1, _1>;
    auto tmaA =
        make_tma_copy(SM90_TMA_LOAD_MULTICAST{}, mA, sA(_, _, 0),
                      make_shape(kTileM, kTileK), size<0>(ClusterShape{}));
    auto tmaB = make_tma_copy(SM90_TMA_LOAD{}, mB, sB(_, _, 0));
    auto tmaC = make_tma_copy(SM90_TMA_STORE{}, mC, sC);

    int num_sm;
    cudaDeviceGetAttribute(&num_sm, cudaDevAttrMultiProcessorCount, 0);

    constexpr int num_thread = kNumMathThreads + kNumTmaThreads;

    dim3 clusterDim(get<0>(ClusterShape{}), get<1>(ClusterShape{}),
                    get<2>(ClusterShape{}));
    dim3 gridDim(num_sm);
    dim3 blockDim(num_thread);

    auto *kernel =
        &gemm_impl<decltype(prob_shape), decltype(tiled_mma), decltype(tmaA),
                   decltype(tmaB), decltype(tmaC), decltype(sA), decltype(sB),
                   decltype(sC), ClusterShape, kNumMathThreads, kNumTmaThreads>;
    int smem_bytes = sizeof(SharedStorage<half_t, half_t, half_t, decltype(sA), decltype(sB), decltype(sC)>);
    cudaFuncSetAttribute(kernel, cudaFuncAttributeMaxDynamicSharedMemorySize, smem_bytes);
    cutlass::ClusterLaunchParams params {gridDim, blockDim, clusterDim, smem_bytes};
    cutlass::launch_kernel_on_cluster(params, reinterpret_cast<void *>(kernel), prob_shape, tiled_mma, tmaA, tmaB, tmaC);
    CUTE_CHECK_LAST();
}
