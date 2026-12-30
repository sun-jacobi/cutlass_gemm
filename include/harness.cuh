#pragma once

#include <cublas_v2.h>
#include <cuda_fp16.h>
#include <cuda_runtime.h>
#include <cutlass/half.h>

#include <cmath>
#include <cstdio>
#include <cstdlib>
#include <random>
#include <vector>

#define CUDA_CHECK(x)                                                         \
  do {                                                                        \
    cudaError_t e = (x);                                                      \
    if (e != cudaSuccess) {                                                   \
      fprintf(stderr, "CUDA error %s:%d: %s\n", __FILE__, __LINE__,           \
              cudaGetErrorString(e));                                         \
      std::exit(1);                                                           \
    }                                                                         \
  } while (0)

#define CUBLAS_CHECK(x)                                                       \
  do {                                                                        \
    cublasStatus_t s = (x);                                                   \
    if (s != CUBLAS_STATUS_SUCCESS) {                                         \
      fprintf(stderr, "cuBLAS error %s:%d: %d\n", __FILE__, __LINE__, int(s));\
      std::exit(1);                                                           \
    }                                                                         \
  } while (0)

using half_t = cutlass::half_t;

inline void init_random(std::vector<half_t>& v, int seed) {
  std::mt19937 rng(seed);
  std::uniform_real_distribution<float> dist(-0.5f, 0.5f);
  for (auto& x : v) x = half_t(dist(rng));
}

// Reference: C[M, N] = A[M, K] * B[N, K]^T (all row-major, FP16 in/out, FP32 accum)
inline void cublas_gemm(cublasHandle_t handle, const half_t* A, const half_t* B,
                        half_t* C, int M, int N, int K) {
  float alpha = 1.0f, beta = 0.0f;
  CUBLAS_CHECK(cublasGemmEx(handle, CUBLAS_OP_T, CUBLAS_OP_N,
                            N, M, K, &alpha,
                            B, CUDA_R_16F, K,
                            A, CUDA_R_16F, K,
                            &beta,
                            C, CUDA_R_16F, N,
                            CUBLAS_COMPUTE_32F, CUBLAS_GEMM_DEFAULT_TENSOR_OP));
}

inline bool verify(const std::vector<half_t>& out, const std::vector<half_t>& ref,
                   int M, int N, float tol = 1e-2f) {
  float max_err = 0.0f;
  int bad = 0;
  for (size_t i = 0; i < out.size(); ++i) {
    float a = float(out[i]), b = float(ref[i]);
    float err = std::fabs(a - b);
    if (!std::isfinite(a) || err > max_err) max_err = err;
    if (!std::isfinite(a) || err > tol + tol * std::fabs(b)) {
      if (bad < 5) {
        fprintf(stderr, "  mismatch (%zu,%zu): got=%.4f ref=%.4f\n",
                i / N, i % N, a, b);
      }
      ++bad;
    }
  }
  printf("  Verify: %s (max_err=%.2e, mismatches=%d/%zu)\n",
         bad == 0 ? "PASS" : "FAIL", max_err, bad, out.size());
  return bad == 0;
}

template <typename Fn>
inline float benchmark_ms(Fn&& fn, int warmup = 5, int iters = 20) {
  // Flush L2 (128 MB) between timed runs
  void* l2_buf = nullptr;
  constexpr size_t l2_bytes = 128 * 1024 * 1024;
  CUDA_CHECK(cudaMalloc(&l2_buf, l2_bytes));

  for (int i = 0; i < warmup; ++i) fn();
  CUDA_CHECK(cudaDeviceSynchronize());

  cudaEvent_t start, stop;
  CUDA_CHECK(cudaEventCreate(&start));
  CUDA_CHECK(cudaEventCreate(&stop));

  float total_ms = 0.0f;
  for (int i = 0; i < iters; ++i) {
    CUDA_CHECK(cudaMemset(l2_buf, 0, l2_bytes));
    CUDA_CHECK(cudaEventRecord(start));
    fn();
    CUDA_CHECK(cudaEventRecord(stop));
    CUDA_CHECK(cudaEventSynchronize(stop));
    float ms = 0.0f;
    CUDA_CHECK(cudaEventElapsedTime(&ms, start, stop));
    total_ms += ms;
  }

  CUDA_CHECK(cudaEventDestroy(start));
  CUDA_CHECK(cudaEventDestroy(stop));
  CUDA_CHECK(cudaFree(l2_buf));
  return total_ms / iters;
}
