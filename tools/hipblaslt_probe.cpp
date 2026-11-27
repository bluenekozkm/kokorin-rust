// hipblaslt_probe.cpp — hipBLASLt bf16 GEMM ceiling on RDNA4 (gfx1201).
//
// Measures what hipBLASLt delivers for kokorin's useful shapes on this
// card (RX 9070 XT, gfx1201), at band-127 and full-frame M, versus the
// hand-rolled SIMT kernel (7.2–7.8 TF/s for the 32x64/4x4 reference,
// 13.8–17.6 TF/s for the 128x128/8x8 variants).
//
// Probe-hardening notes (both issues produced wrong numbers, not crashes):
//   1. `HIDDEN` must be 4096 to match the model; 3840 gives
//      plausible-looking but wrong shapes.
//   2. the operand mapping declaring `la` as K x N with `TRANSA=T` is the
//      wrong buffer interpretation (a row-major [K][N] operand *is* the
//      column-major N x K matrix) — it returned cosine 0.03, and the
//      full-frame shapes also read past under-sized weight buffers. Both
//      operands are passed opN.
//
// Offline tool: never part of `cargo build` or the test suite.
//
// Build (repo root):
//   hipcc -O3 --offload-arch=gfx1201 -o /tmp/hipblaslt_probe \
//       tools/hipblaslt_probe.cpp -lhipblaslt -lamdhip64
// Run:
//   /tmp/hipblaslt_probe

#include <hipblaslt/hipblaslt.h>

#include "probe_common.h"

#define LT_CHECK(call)                                                         \
    do {                                                                       \
        hipblasStatus_t st__ = (call);                                         \
        if (st__ != HIPBLAS_STATUS_SUCCESS) {                                  \
            std::fprintf(stderr, "hipblaslt failure %s:%d: status=%d\n",       \
                         __FILE__, __LINE__, (int)st__);                       \
            std::exit(1);                                                      \
        }                                                                      \
    } while (0)

struct Shape {
    const char* label;
    int m, n, k;
    bool band;
};

// Row-major C[M][N] = A[M][K] x B[K][N] in hipBLASLt's column-major language:
// C_cm(N x M) = B_cm(N x K) x A_cm(K x M), both operands opN.
static double bench_matmul(hipblasLtHandle_t handle, const Shape& s,
                           const hip_bfloat16* A, const hip_bfloat16* B,
                           hip_bfloat16* C, void* workspace, size_t ws_size,
                           int iters, int& algos_returned, size_t& ws_used) {
    hipblasLtMatmulDesc_t desc;
    LT_CHECK(hipblasLtMatmulDescCreate(&desc, HIPBLAS_COMPUTE_32F, HIP_R_32F));
    hipblasOperation_t opN = HIPBLAS_OP_N;
    LT_CHECK(hipblasLtMatmulDescSetAttribute(desc, HIPBLASLT_MATMUL_DESC_TRANSA,
                                             &opN, sizeof(opN)));
    LT_CHECK(hipblasLtMatmulDescSetAttribute(desc, HIPBLASLT_MATMUL_DESC_TRANSB,
                                             &opN, sizeof(opN)));

    hipblasLtMatrixLayout_t la, lb, lc;
    LT_CHECK(hipblasLtMatrixLayoutCreate(&la, HIP_R_16BF, s.n, s.k, s.n));
    LT_CHECK(hipblasLtMatrixLayoutCreate(&lb, HIP_R_16BF, s.k, s.m, s.k));
    LT_CHECK(hipblasLtMatrixLayoutCreate(&lc, HIP_R_16BF, s.n, s.m, s.n));

    hipblasLtMatmulPreference_t pref;
    LT_CHECK(hipblasLtMatmulPreferenceCreate(&pref));
    LT_CHECK(hipblasLtMatmulPreferenceSetAttribute(
        pref, HIPBLASLT_MATMUL_PREF_MAX_WORKSPACE_BYTES, &ws_size,
        sizeof(ws_size)));

    const int kRequested = 8;
    std::vector<hipblasLtMatmulHeuristicResult_t> heur(kRequested);
    int returned = 0;
    const hipblasStatus_t st = hipblasLtMatmulAlgoGetHeuristic(
        handle, desc, la, lb, lc, lc, pref, kRequested, heur.data(), &returned);
    algos_returned = returned;
    ws_used = returned > 0 ? heur[0].workspaceSize : 0;
    if (st != HIPBLAS_STATUS_SUCCESS || returned == 0) {
        (void)hipblasLtMatmulPreferenceDestroy(pref);
        (void)hipblasLtMatrixLayoutDestroy(la);
        (void)hipblasLtMatrixLayoutDestroy(lb);
        (void)hipblasLtMatrixLayoutDestroy(lc);
        (void)hipblasLtMatmulDescDestroy(desc);
        return -1.0;
    }

    float alpha = 1.0f, beta = 0.0f;
    hipStream_t stream;
    HIP_CHECK(hipStreamCreate(&stream));
    LT_CHECK(hipblasLtMatmul(handle, desc, &alpha, B, la, A, lb, &beta, C, lc, C,
                             lc, &heur[0].algo, workspace,
                             heur[0].workspaceSize, stream));
    HIP_CHECK(hipStreamSynchronize(stream));

    hipEvent_t e0, e1;
    HIP_CHECK(hipEventCreate(&e0));
    HIP_CHECK(hipEventCreate(&e1));
    HIP_CHECK(hipEventRecord(e0, stream));
    for (int i = 0; i < iters; ++i) {
        LT_CHECK(hipblasLtMatmul(handle, desc, &alpha, B, la, A, lb, &beta, C,
                                 lc, C, lc, &heur[0].algo, workspace,
                                 heur[0].workspaceSize, stream));
    }
    HIP_CHECK(hipEventRecord(e1, stream));
    HIP_CHECK(hipEventSynchronize(e1));
    float ms = 0.0f;
    HIP_CHECK(hipEventElapsedTime(&ms, e0, e1));
    ms /= iters;

    (void)hipStreamDestroy(stream);
    (void)hipblasLtMatmulPreferenceDestroy(pref);
    (void)hipblasLtMatrixLayoutDestroy(la);
    (void)hipblasLtMatrixLayoutDestroy(lb);
    (void)hipblasLtMatrixLayoutDestroy(lc);
    (void)hipblasLtMatmulDescDestroy(desc);
    return ms;
}

int main() {
    probe_banner("hipBLASLt bf16 GEMM (gfx1201)");
    std::printf("hipBLASLt: %d.%d.%d\n\n", HIPBLASLT_VERSION_MAJOR,
                HIPBLASLT_VERSION_MINOR, HIPBLASLT_VERSION_PATCH);

    hipblasLtHandle_t handle;
    LT_CHECK(hipblasLtCreate(&handle));
    const size_t ws_size = 64u << 20;
    void* workspace = nullptr;
    HIP_CHECK(hipMalloc(&workspace, ws_size));

    const int HIDDEN = 4096;
    const int INTER = 12288;
    const int T = 4016;
    const int BAND = 127;

    // Weight matrices sized for their real shapes (the old probe reused
    // token-sized buffers as weights and read past them).
    std::vector<hip_bfloat16> wh((size_t)HIDDEN * HIDDEN),
        wih((size_t)INTER * HIDDEN), whi((size_t)HIDDEN * INTER),
        act((size_t)T * INTER);
    fill_bf16(wh.data(), wh.size(), 1);
    fill_bf16(wih.data(), wih.size(), 2);
    fill_bf16(whi.data(), whi.size(), 3);
    fill_bf16(act.data(), act.size(), 4);
    hip_bfloat16 *dW_h, *dW_ih, *dW_hi, *dA_h, *dA_i, *dC_h, *dC_i;
    HIP_CHECK(hipMalloc(&dW_h, wh.size() * 2));
    HIP_CHECK(hipMalloc(&dW_ih, wih.size() * 2));
    HIP_CHECK(hipMalloc(&dW_hi, whi.size() * 2));
    HIP_CHECK(hipMalloc(&dA_h, (size_t)T * HIDDEN * 2));
    HIP_CHECK(hipMalloc(&dA_i, (size_t)T * INTER * 2));
    HIP_CHECK(hipMalloc(&dC_h, (size_t)T * HIDDEN * 2));
    HIP_CHECK(hipMalloc(&dC_i, (size_t)T * INTER * 2));
    HIP_CHECK(hipMemcpy(dW_h, wh.data(), wh.size() * 2, hipMemcpyHostToDevice));
    HIP_CHECK(hipMemcpy(dW_ih, wih.data(), wih.size() * 2,
                        hipMemcpyHostToDevice));
    HIP_CHECK(hipMemcpy(dW_hi, whi.data(), whi.size() * 2,
                        hipMemcpyHostToDevice));
    HIP_CHECK(hipMemcpy(dA_h, act.data(), (size_t)T * HIDDEN * 2,
                        hipMemcpyHostToDevice));
    HIP_CHECK(hipMemcpy(dA_i, act.data(), (size_t)T * INTER * 2,
                        hipMemcpyHostToDevice));

    std::printf("## Useful GEMM shapes (heuristic[0], bf16 in, fp32 accumulate)\n\n");
    std::printf("| shape | M | N | K | ms | TF/s | algos | ws |\n");
    std::printf("|---|---|---|---|---|---|---|---|\n");

    Shape shapes[] = {
        {"qkv / proj", BAND, HIDDEN, HIDDEN, true},
        {"qkv / proj", T, HIDDEN, HIDDEN, false},
        {"mlp gate/up", BAND, INTER, HIDDEN, true},
        {"mlp gate/up", T, INTER, HIDDEN, false},
        {"mlp down", BAND, HIDDEN, INTER, true},
        {"mlp down", T, HIDDEN, INTER, false},
    };
    for (const auto& s : shapes) {
        const bool big_n = s.n == INTER;
        // A is M x K: pick the activation buffer by K (the mlp-down GEMM has
        // N = 4096 but K = 12288, so keying on N reads past dA_h).
        const hip_bfloat16* A = (s.k == INTER) ? dA_i : dA_h;
        const hip_bfloat16* B = big_n ? dW_ih : (s.k == INTER ? dW_hi : dW_h);
        hip_bfloat16* C = big_n ? dC_i : dC_h;
        int algos = 0;
        size_t ws_used = 0;
        const double ms = bench_matmul(handle, s, A, B, C, workspace, ws_size, 5,
                                       algos, ws_used);
        const double gf = 2.0 * (double)s.m * s.n * s.k / 1e9;
        if (ms < 0) {
            std::printf("| %s | %d | %d | %d | UNSUPPORTED | | | |\n", s.label,
                        s.m, s.n, s.k);
        } else {
            std::printf("| %s | %d | %d | %d | %.3f | %.2f | %d | %zu |\n",
                        s.label, s.m, s.n, s.k, ms, gf / ms, algos, ws_used);
        }
    }

    // Determinism: same shape + algo, three runs, byte-compare the output.
    std::printf("\n## Determinism (heuristic[0], 3 identical runs)\n\n");
    {
        Shape det{"mlp gate/up band", BAND, INTER, HIDDEN, true};
        std::vector<hip_bfloat16> ref((size_t)BAND * INTER),
            again((size_t)BAND * INTER);
        bool stable = true;
        for (int r = 0; r < 3; ++r) {
            int algos = 0;
            size_t ws_used = 0;
            bench_matmul(handle, det, dA_h, dW_ih, dC_i, workspace, ws_size, 1,
                         algos, ws_used);
            HIP_CHECK(hipMemcpy(r == 0 ? ref.data() : again.data(), dC_i,
                                (size_t)BAND * INTER * 2,
                                hipMemcpyDeviceToHost));
            if (r > 0 && std::memcmp(ref.data(), again.data(),
                                     (size_t)BAND * INTER * 2) != 0)
                stable = false;
        }
        std::printf("mlp gate/up band-127 byte-identical across 3 runs: %s\n",
                    stable ? "YES" : "NO (split-K atomics — must pin algo)");
    }

    (void)hipFree(workspace);
    (void)hipFree(dW_h);
    (void)hipFree(dW_ih);
    (void)hipFree(dW_hi);
    (void)hipFree(dA_h);
    (void)hipFree(dA_i);
    (void)hipFree(dC_h);
    (void)hipFree(dC_i);
    (void)hipblasLtDestroy(handle);
    return 0;
}
