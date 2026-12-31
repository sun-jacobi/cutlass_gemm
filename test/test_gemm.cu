#include <cstring>
#include <cuda_profiler_api.h>

#include "harness.cuh"
#include "gemm.cuh"

int main(int argc, char** argv) {
  bool profile_mode = false;
  int dims[3] = {4096, 4096, 4096};
  int dim_idx = 0;
  for (int i = 1; i < argc; ++i) {
    if (std::strcmp(argv[i], "--profile") == 0 ||
        std::strcmp(argv[i], "-p") == 0) {
      profile_mode = true;
    } else if (dim_idx < 3) {
      dims[dim_idx++] = std::atoi(argv[i]);
    }
  }
  int M = dims[0], N = dims[1], K = dims[2];

  printf("GEMM: M=%d, N=%d, K=%d (TN, FP16->FP16, FP32 accum)%s\n", M, N, K,
         profile_mode ? " [profile]" : "");

  std::vector<half_t> hA(size_t(M) * K), hB(size_t(N) * K);
  std::vector<half_t> hC(size_t(M) * N), hRef(size_t(M) * N);
  init_random(hA, 42);
  init_random(hB, 43);

  half_t *dA, *dB, *dC;
  CUDA_CHECK(cudaMalloc(&dA, hA.size() * sizeof(half_t)));
  CUDA_CHECK(cudaMalloc(&dB, hB.size() * sizeof(half_t)));
  CUDA_CHECK(cudaMalloc(&dC, hC.size() * sizeof(half_t)));
  CUDA_CHECK(cudaMemcpy(dA, hA.data(), hA.size() * sizeof(half_t), cudaMemcpyHostToDevice));
  CUDA_CHECK(cudaMemcpy(dB, hB.data(), hB.size() * sizeof(half_t), cudaMemcpyHostToDevice));

  if (profile_mode) {
    // Avoid initializing CUPTI/cuBLAS so ncu/nsys can attach cleanly.
    gemm(dA, dB, dC, M, N, K); // warmup
    CUDA_CHECK(cudaDeviceSynchronize());

    CUDA_CHECK(cudaProfilerStart());
    gemm(dA, dB, dC, M, N, K);
    CUDA_CHECK(cudaDeviceSynchronize());
    CUDA_CHECK(cudaProfilerStop());

    CUDA_CHECK(cudaFree(dA));
    CUDA_CHECK(cudaFree(dB));
    CUDA_CHECK(cudaFree(dC));
    return 0;
  }

  cublasHandle_t handle;
  CUBLAS_CHECK(cublasCreate(&handle));

  // 1. cuBLAS reference & baseline
  CUDA_CHECK(cudaMemset(dC, 0, hC.size() * sizeof(half_t)));
  cublas_gemm(handle, dA, dB, dC, M, N, K);
  CUDA_CHECK(cudaMemcpy(hRef.data(), dC, hRef.size() * sizeof(half_t), cudaMemcpyDeviceToHost));
  float ref_ms = benchmark_ms([&] { cublas_gemm(handle, dA, dB, dC, M, N, K); });

  // 2. Your kernel
  CUDA_CHECK(cudaMemset(dC, 0, hC.size() * sizeof(half_t)));
  gemm(dA, dB, dC, M, N, K);
  CUDA_CHECK(cudaGetLastError());
  CUDA_CHECK(cudaMemcpy(hC.data(), dC, hC.size() * sizeof(half_t), cudaMemcpyDeviceToHost));
  verify(hC, hRef, M, N);
  float my_ms = benchmark_ms([&] { gemm(dA, dB, dC, M, N, K); });

  double flops = 2.0 * double(M) * N * K;
  double ref_tflops = flops / (ref_ms * 1e-3) / 1e12;
  double my_tflops = flops / (my_ms * 1e-3) / 1e12;

  printf("  cuBLAS : %7.3f ms | %7.2f TFLOPS\n", ref_ms, ref_tflops);
  printf("  gemm   : %7.3f ms | %7.2f TFLOPS (%.1f%% of cuBLAS)\n", my_ms,
         my_tflops, 100.0 * my_tflops / ref_tflops);

  CUBLAS_CHECK(cublasDestroy(handle));
  CUDA_CHECK(cudaFree(dA));
  CUDA_CHECK(cudaFree(dB));
  CUDA_CHECK(cudaFree(dC));
  return 0;
}
