// probe_common.h — shared helpers for the offline GPU probe tools.
// Header-only, hipcc-only, never part of `cargo build` or the test suite.
#pragma once

#include <hip/hip_runtime.h>
#include <hip/hip_bfloat16.h>

#include <cmath>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <vector>

#define HIP_CHECK(call)                                                        \
    do {                                                                       \
        hipError_t err__ = (call);                                             \
        if (err__ != hipSuccess) {                                             \
            std::fprintf(stderr, "hip failure %s:%d: %s\n", __FILE__,          \
                         __LINE__, hipGetErrorString(err__));                  \
            std::fflush(stderr);                                               \
            std::exit(1);                                                      \
        }                                                                      \
    } while (0)

// Prints device + library banner. Returns CU count.
inline int probe_banner(const char* title) {
    hipDeviceProp_t prop;
    HIP_CHECK(hipSetDevice(0));
    HIP_CHECK(hipGetDeviceProperties(&prop, 0));
    std::printf("# %s\n\ndevice: %s (%d CUs, %.2f GHz, %.1f GiB), arch %s\n",
                title, prop.name, prop.multiProcessorCount,
                (double)prop.clockRate / 1e6,
                (double)prop.totalGlobalMem / (1024.0 * 1024.0 * 1024.0),
                prop.gcnArchName);
    std::fflush(stdout);
    return prop.multiProcessorCount;
}

// Deterministic, non-degenerate bf16 fill.
inline void fill_bf16(hip_bfloat16* buf, size_t n, int seed) {
    for (size_t i = 0; i < n; ++i) {
        float v = std::sin((float)(i + 1) * 0.011f + (float)seed * 3.7f);
        buf[i] = hip_bfloat16(v * 0.25f);
    }
}

// Cosine similarity between a device bf16 buffer and an fp32 reference.
inline double cosine_bf16_vs_f32(const hip_bfloat16* dev, const float* ref,
                                 size_t n) {
    std::vector<hip_bfloat16> host(n);
    HIP_CHECK(hipMemcpy(host.data(), dev, n * sizeof(hip_bfloat16),
                        hipMemcpyDeviceToHost));
    double dot = 0.0, nd = 0.0, nr = 0.0;
    for (size_t i = 0; i < n; ++i) {
        const double d = (double)float(host[i]);
        dot += d * ref[i];
        nd += d * d;
        nr += ref[i] * ref[i];
    }
    return (nd > 0.0 && nr > 0.0) ? dot / std::sqrt(nd * nr) : 0.0;
}

// CPU fp32 reference for row-major C[M][N] = A[M][K] x B[K][N].
inline void cpu_gemm_bf16(const hip_bfloat16* A, const hip_bfloat16* B,
                          float* C, int M, int N, int K) {
    for (int m = 0; m < M; ++m) {
        for (int n = 0; n < N; ++n) {
            double s = 0.0;
            for (int k = 0; k < K; ++k)
                s += (double)float(A[(size_t)m * K + k]) *
                     (double)float(B[(size_t)k * N + n]);
            C[(size_t)m * N + n] = (float)s;
        }
    }
}

// Median-of-reps launch timing (ms). `launch` is any callable.
template <typename Fn>
double time_launch_ms(Fn&& launch, int warmup, int iters, hipStream_t stream) {
    for (int i = 0; i < warmup; ++i) launch();
    HIP_CHECK(hipStreamSynchronize(stream));
    hipEvent_t e0, e1;
    HIP_CHECK(hipEventCreate(&e0));
    HIP_CHECK(hipEventCreate(&e1));
    HIP_CHECK(hipEventRecord(e0, stream));
    for (int i = 0; i < iters; ++i) launch();
    HIP_CHECK(hipEventRecord(e1, stream));
    HIP_CHECK(hipEventSynchronize(e1));
    float ms = 0.0f;
    HIP_CHECK(hipEventElapsedTime(&ms, e0, e1));
    HIP_CHECK(hipEventDestroy(e0));
    HIP_CHECK(hipEventDestroy(e1));
    return (double)ms / iters;
}
