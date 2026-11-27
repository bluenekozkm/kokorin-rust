// rocblas_probe.cpp — rocBLAS bf16 GEMM ceiling on RDNA4 (gfx1201).
//
// Question: what do the *fallback* Tensile bf16 kernels (gfx1201, ROCm 7.1
// ships no tuned kernels for this arch) deliver at kokorin's banded shapes?
//
// Offline tool, never part of `cargo build` or the test suite.
//
// Build (repo root):
//   hipcc -O3 --offload-arch=gfx1201 -o /tmp/rocblas_probe \
//       tools/rocblas_probe.cpp -lrocblas -lamdhip64
// Run:
//   /tmp/rocblas_probe

#include <rocblas/rocblas.h>

#include "probe_common.h"

// Row-major C[M][N] = A[M][K] x B[K][N] as the column-major
// C_cm(N x M) = B_cm(N x K) x A_cm(K x M) rocBLAS expects.
static void rocblas_gemm(rocblas_handle h, const hip_bfloat16* A,
                         const hip_bfloat16* B, hip_bfloat16* C, int M, int N,
                         int K, hipStream_t s) {
    rocblas_set_stream(h, s);
    const float alpha = 1.0f, beta = 0.0f;
    const rocblas_status st = rocblas_gemm_ex(
        h, rocblas_operation_none, rocblas_operation_none, N, M, K, &alpha, B,
        rocblas_datatype_bf16_r, N, A, rocblas_datatype_bf16_r, K, &beta, C,
        rocblas_datatype_bf16_r, N, C, rocblas_datatype_bf16_r, N,
        rocblas_datatype_f32_r, rocblas_gemm_algo_standard, 0, 0);
    if (st != rocblas_status_success) {
        std::fprintf(stderr, "rocblas_gemm_ex failed: %d\n", (int)st);
        std::exit(1);
    }
}

int main() {
    probe_banner("rocBLAS bf16 GEMM (gfx1201 fallback Tensile kernels)");
    std::printf("rocBLAS: %d.%d.%d\n\n", ROCBLAS_VERSION_MAJOR,
                ROCBLAS_VERSION_MINOR, ROCBLAS_VERSION_PATCH);
    hipStream_t s;
    HIP_CHECK(hipStreamCreate(&s));
    rocblas_handle h;
    rocblas_create_handle(&h);

    struct Shape {
        const char* label;
        int m, n, k;
    } shapes[] = {
        {"qkv / proj (4096x4096)", 127, 4096, 4096},
        {"mlp gate/up (12288x4096)", 127, 12288, 4096},
        {"mlp down (4096x12288)", 127, 4096, 12288},
        {"qkv full-frame", 4016, 4096, 4096},
        {"mlp gate/up full-frame", 4016, 12288, 4096},
    };

    std::printf("| shape | M | N | K | ms | TF/s |\n|---|---|---|---|---|---|\n");
    for (const auto& sh : shapes) {
        std::vector<hip_bfloat16> hA((size_t)sh.m * sh.k),
            hB((size_t)sh.k * sh.n);
        fill_bf16(hA.data(), hA.size(), 1);
        fill_bf16(hB.data(), hB.size(), 2);
        hip_bfloat16 *dA, *dB, *dC;
        HIP_CHECK(hipMalloc(&dA, hA.size() * 2));
        HIP_CHECK(hipMalloc(&dB, hB.size() * 2));
        HIP_CHECK(hipMalloc(&dC, (size_t)sh.m * sh.n * 2));
        HIP_CHECK(hipMemcpy(dA, hA.data(), hA.size() * 2, hipMemcpyHostToDevice));
        HIP_CHECK(hipMemcpy(dB, hB.data(), hB.size() * 2, hipMemcpyHostToDevice));
        const double flops = 2.0 * sh.m * sh.n * sh.k;
        const double ms = time_launch_ms(
            [&] { rocblas_gemm(h, dA, dB, dC, sh.m, sh.n, sh.k, s); }, 2, 10, s);
        std::printf("| %s | %d | %d | %d | %.3f | %.2f |\n", sh.label, sh.m,
                    sh.n, sh.k, ms, flops / ms / 1e9);
        HIP_CHECK(hipFree(dA));
        HIP_CHECK(hipFree(dB));
        HIP_CHECK(hipFree(dC));
    }

    // Correctness of the fallback kernels at the banded shape.
    {
        const int M = 127, N = 512, K = 512;
        std::vector<hip_bfloat16> hA((size_t)M * K), hB((size_t)K * N);
        std::vector<float> ref((size_t)M * N);
        fill_bf16(hA.data(), hA.size(), 1);
        fill_bf16(hB.data(), hB.size(), 2);
        cpu_gemm_bf16(hA.data(), hB.data(), ref.data(), M, N, K);
        hip_bfloat16 *dA, *dB, *dC;
        HIP_CHECK(hipMalloc(&dA, hA.size() * 2));
        HIP_CHECK(hipMalloc(&dB, hB.size() * 2));
        HIP_CHECK(hipMalloc(&dC, (size_t)M * N * 2));
        HIP_CHECK(hipMemcpy(dA, hA.data(), hA.size() * 2, hipMemcpyHostToDevice));
        HIP_CHECK(hipMemcpy(dB, hB.data(), hB.size() * 2, hipMemcpyHostToDevice));
        rocblas_gemm(h, dA, dB, dC, M, N, K, s);
        HIP_CHECK(hipStreamSynchronize(s));
        std::printf("\ncorrectness 127x512x512: cosine = %.6f\n",
                    cosine_bf16_vs_f32(dC, ref.data(), (size_t)M * N));
        HIP_CHECK(hipFree(dA));
        HIP_CHECK(hipFree(dB));
        HIP_CHECK(hipFree(dC));
    }

    rocblas_destroy_handle(h);
    HIP_CHECK(hipStreamDestroy(s));
    return 0;
}
