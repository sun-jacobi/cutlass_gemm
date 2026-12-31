#pragma once

#include <cublas_v2.h>
#include <cuda_fp16.h>
#include <cuda_runtime.h>
#include <cupti.h>
#include <cutlass/half.h>

#include <algorithm>
#include <cmath>
#include <cstdio>
#include <cstdlib>
#include <numeric>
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

#define CUPTI_CHECK(x)                                                         \
  do {                                                                         \
    CUptiResult r = (x);                                                       \
    if (r != CUPTI_SUCCESS) {                                                  \
      const char *errstr = nullptr;                                            \
      cuptiGetResultString(r, &errstr);                                        \
      fprintf(stderr, "CUPTI error %s:%d: %s (%d)\n", __FILE__, __LINE__,      \
              errstr ? errstr : "unknown", int(r));                            \
      std::exit(1);                                                            \
    }                                                                          \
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

namespace detail {

class CuptiKernelTimer {
public:
  static CuptiKernelTimer &instance() {
    static CuptiKernelTimer timer;
    return timer;
  }

  void begin() {
    CUPTI_CHECK(cuptiActivityFlushAll(1));
    durations_ns_.clear();
    recording_ = true;
  }

  std::vector<uint64_t> end() {
    CUDA_CHECK(cudaDeviceSynchronize());
    CUPTI_CHECK(cuptiActivityFlushAll(1));
    recording_ = false;
    return durations_ns_;
  }

private:
  CuptiKernelTimer() {
    CUPTI_CHECK(
        cuptiActivityRegisterCallbacks(buffer_requested, buffer_completed));
    CUPTI_CHECK(cuptiActivityEnable(CUPTI_ACTIVITY_KIND_CONCURRENT_KERNEL));
  }

  ~CuptiKernelTimer() {
    cuptiActivityFlushAll(1);
    cuptiActivityDisable(CUPTI_ACTIVITY_KIND_CONCURRENT_KERNEL);
  }

  static void CUPTIAPI buffer_requested(uint8_t **buffer, size_t *size,
                                        size_t *max_num_records) {
    constexpr size_t kBufSize = 1024 * 1024; // 1 MB
    void *ptr = nullptr;
    if (posix_memalign(&ptr, 8, kBufSize) != 0 || !ptr) {
      fprintf(stderr, "CUPTI buffer allocation failed\n");
      std::exit(1);
    }
    *buffer = static_cast<uint8_t *>(ptr);
    *size = kBufSize;
    *max_num_records = 0;
  }

  static void CUPTIAPI buffer_completed(CUcontext, uint32_t, uint8_t *buffer,
                                        size_t, size_t valid_size) {
    auto &self = instance();
    if (valid_size > 0 && self.recording_) {
      CUpti_Activity *record = nullptr;
      CUptiResult status;
      while ((status = cuptiActivityGetNextRecord(buffer, valid_size,
                                                  &record)) == CUPTI_SUCCESS) {
        if (record->kind == CUPTI_ACTIVITY_KIND_CONCURRENT_KERNEL ||
            record->kind == CUPTI_ACTIVITY_KIND_KERNEL) {
          auto *k = reinterpret_cast<const CUpti_ActivityKernel13 *>(record);
          if (k->end >= k->start) {
            self.durations_ns_.push_back(k->end - k->start);
          }
        }
      }
      if (status != CUPTI_ERROR_MAX_LIMIT_REACHED) {
        CUPTI_CHECK(status);
      }
    }
    std::free(buffer);
  }

  bool recording_ = false;
  std::vector<uint64_t> durations_ns_;
};

class L2Flusher {
public:
  static L2Flusher &instance() {
    static L2Flusher flusher;
    return flusher;
  }

  void flush(cudaStream_t stream = nullptr) const {
    CUDA_CHECK(cudaMemsetAsync(buf_, 0, bytes_, stream));
  }

private:
  L2Flusher() {
    int dev = 0;
    CUDA_CHECK(cudaGetDevice(&dev));
    cudaDeviceProp prop{};
    CUDA_CHECK(cudaGetDeviceProperties(&prop, dev));
    // Allocate >= 2x L2 cache size (min 128 MB) to guarantee cold L2
    bytes_ = std::max(size_t(prop.l2CacheSize) * 2, size_t(128) * 1024 * 1024);
    CUDA_CHECK(cudaMalloc(&buf_, bytes_));
  }

  ~L2Flusher() {
    if (buf_)
      cudaFree(buf_);
  }

  void *buf_ = nullptr;
  size_t bytes_ = 0;
};

} // namespace detail

// Accurate GPU kernel timing via CUPTI Activity API (hardware start/end ns)
// with full L2 cache flush before each timed iteration.
template <typename Fn>
inline float benchmark_ms(Fn&& fn, int warmup = 5, int iters = 20) {
  auto &timer = detail::CuptiKernelTimer::instance();
  auto &flusher = detail::L2Flusher::instance();

  for (int i = 0; i < warmup; ++i) fn();
  CUDA_CHECK(cudaDeviceSynchronize());

  timer.begin();
  for (int i = 0; i < iters; ++i) {
    flusher.flush();
    fn();
  }
  auto durations_ns = timer.end();

  if (durations_ns.empty())
    return 0.0f;

  // Single-kernel-per-iter: return median GPU kernel time (robust to outliers)
  if (static_cast<int>(durations_ns.size()) == iters) {
    std::sort(durations_ns.begin(), durations_ns.end());
    size_t mid = durations_ns.size() / 2;
    double med_ns =
        (durations_ns.size() % 2 == 1)
            ? double(durations_ns[mid])
            : 0.5 * (double(durations_ns[mid - 1]) + double(durations_ns[mid]));
    return static_cast<float>(med_ns * 1e-6);
  }

  // Multi-kernel-per-iter (e.g. split-K): return mean total GPU kernel time per
  // call
  uint64_t total_ns =
      std::accumulate(durations_ns.begin(), durations_ns.end(), uint64_t(0));
  return static_cast<float>(double(total_ns) / double(iters) * 1e-6);
}
