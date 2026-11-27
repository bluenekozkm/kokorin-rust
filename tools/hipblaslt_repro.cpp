// hipblaslt_repro.cpp — minimal hipBLASLt repro with a flushed status line
// per API step.
//
// Checks that hipBLASLt works at all on gfx1201 / ROCm 7.1 for kokorin's
// banded bf16 GEMM shape, or whether the `Memory access fault by GPU node-1`
// is intrinsic to the library. `tools/hipblaslt_probe.cpp` aborts before it
// can print a single table because stdout is block-buffered; this tool prints
// (and flushes) a status line after every API step, so the faulting call is
// pinned exactly.
//
// Offline tool: never part of `cargo build` or the test suite.
//
// Build (repo root):
//   hipcc -O3 --offload-arch=gfx1201 -o /tmp/hipblaslt_repro \
//       tools/hipblaslt_repro.cpp -lhipblaslt -lamdhip64
//
// Run:
//   /tmp/hipblaslt_repro                 # 127 x 4096 x 4096 (banded fc1 shape)
//   /tmp/hipblaslt_repro 64 64 64        # small shape sanity check
//   /tmp/hipblaslt_repro 127 4096 4096 0 # force heuristic[0] only
//
// Exit codes: 0 = library works, 1 = setup failure, 2 = matmul fault.

#include <hip/hip_runtime.h>
#include <hip/hip_bfloat16.h>

#include <hipblaslt/hipblaslt.h>

#include <cmath>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <vector>

static void step(const char* what) {
    std::printf("[step] %s\n", what);
    std::fflush(stdout);
}

static const char* lt_status_name(hipblasStatus_t st) {
    switch (st) {
        case HIPBLAS_STATUS_SUCCESS: return "SUCCESS";
        case HIPBLAS_STATUS_NOT_INITIALIZED: return "NOT_INITIALIZED";
        case HIPBLAS_STATUS_ALLOC_FAILED: return "ALLOC_FAILED";
        case HIPBLAS_STATUS_INVALID_VALUE: return "INVALID_VALUE";
        case HIPBLAS_STATUS_ARCH_MISMATCH: return "ARCH_MISMATCH";
        case HIPBLAS_STATUS_MAPPING_ERROR: return "MAPPING_ERROR";
        case HIPBLAS_STATUS_EXECUTION_FAILED: return "EXECUTION_FAILED";
        case HIPBLAS_STATUS_INTERNAL_ERROR: return "INTERNAL_ERROR";
        case HIPBLAS_STATUS_NOT_SUPPORTED: return "NOT_SUPPORTED";
        default: return "OTHER";
    }
}

#define LT_TRY(call)                                                           \
    do {                                                                       \
        hipblasStatus_t st__ = (call);                                         \
        std::printf("       %-48s -> %s (%d)\n", #call,                        \
                    lt_status_name(st__), (int)st__);                          \
        std::fflush(stdout);                                                   \
        if (st__ != HIPBLAS_STATUS_SUCCESS) return 1;                          \
    } while (0)

#define HIP_TRY(call)                                                          \
    do {                                                                       \
        hipError_t e__ = (call);                                               \
        std::printf("       %-48s -> %s\n", #call, hipGetErrorString(e__));    \
        std::fflush(stdout);                                                   \
        if (e__ != hipSuccess) return 1;                                       \
    } while (0)

static void fill_bf16(hip_bfloat16* buf, size_t n, int seed) {
    for (size_t i = 0; i < n; ++i) {
        float v = std::sin((float)(i + 1) * 0.011f + (float)seed * 3.7f);
        buf[i] = hip_bfloat16(v * 0.25f);
    }
}

int main(int argc, char** argv) {
    std::setvbuf(stdout, nullptr, _IOLBF, 0);   // survive an abort

    const int M = argc > 1 ? std::atoi(argv[1]) : 127;
    const int N = argc > 2 ? std::atoi(argv[2]) : 4096;
    const int K = argc > 3 ? std::atoi(argv[3]) : 4096;
    const int forced_algo = argc > 4 ? std::atoi(argv[4]) : -1;

    step("device properties");
    HIP_TRY(hipSetDevice(0));
    hipDeviceProp_t prop;
    HIP_TRY(hipGetDeviceProperties(&prop, 0));
    std::printf("device: %s, %d CUs, gfx %d.%d.%d\n", prop.name,
                prop.multiProcessorCount, prop.gcnArchName[0] ? 0 : 0, 0, 0);
    std::printf("arch string: %s\n", prop.gcnArchName);
    std::printf("shape: M=%d N=%d K=%d  (A[M][K] row-major, B[K][N] row-major, "
                "C[M][N] row-major)\n", M, N, K);
    std::printf("hipBLASLt: %d.%d.%d\n\n", HIPBLASLT_VERSION_MAJOR,
                HIPBLASLT_VERSION_MINOR, HIPBLASLT_VERSION_PATCH);
    std::fflush(stdout);

    step("hipblasLtCreate");
    hipblasLtHandle_t handle = nullptr;
    LT_TRY(hipblasLtCreate(&handle));

    // C_cm(N x M) = B_cm(N x K) x A_cm(K x M): the column-major view of
    // row-major C = A x B. Both operands are passed opN — the row-major
    // [K][N] and [M][K] buffers *are* those column-major matrices. The
    // transpose mapping (la = K x N with TRANSA=T) is mathematically
    // equivalent but returns garbage on this stack, so the probe pins opN.
    step("matmul descriptor (compute 32F)");
    hipblasLtMatmulDesc_t desc = nullptr;
    LT_TRY(hipblasLtMatmulDescCreate(&desc, HIPBLAS_COMPUTE_32F, HIP_R_32F));
    const bool use_transpose = std::getenv("USE_TRANSPOSE") != nullptr;
    hipblasOperation_t opA = use_transpose ? HIPBLAS_OP_T : HIPBLAS_OP_N;
    hipblasOperation_t opN = HIPBLAS_OP_N;
    LT_TRY(hipblasLtMatmulDescSetAttribute(desc, HIPBLASLT_MATMUL_DESC_TRANSA,
                                           &opA, sizeof(opA)));
    LT_TRY(hipblasLtMatmulDescSetAttribute(desc, HIPBLASLT_MATMUL_DESC_TRANSB,
                                           &opN, sizeof(opN)));
    std::printf("       operand mapping: %s\n",
                use_transpose ? "TRANSA=T (la = K x N)" : "opN (la = N x K)");
    std::fflush(stdout);

    step("matrix layouts");
    hipblasLtMatrixLayout_t la = nullptr, lb = nullptr, lc = nullptr;
    if (use_transpose) {
        LT_TRY(hipblasLtMatrixLayoutCreate(&la, HIP_R_16BF, K, N, N));
    } else {
        LT_TRY(hipblasLtMatrixLayoutCreate(&la, HIP_R_16BF, N, K, N));
    }
    LT_TRY(hipblasLtMatrixLayoutCreate(&lb, HIP_R_16BF, K, M, K));
    LT_TRY(hipblasLtMatrixLayoutCreate(&lc, HIP_R_16BF, N, M, N));

    step("preference (32 MiB workspace cap)");
    hipblasLtMatmulPreference_t pref = nullptr;
    LT_TRY(hipblasLtMatmulPreferenceCreate(&pref));
    const size_t ws_cap = 32u << 20;
    LT_TRY(hipblasLtMatmulPreferenceSetAttribute(
        pref, HIPBLASLT_MATMUL_PREF_MAX_WORKSPACE_BYTES, &ws_cap, sizeof(ws_cap)));

    step("algo heuristic");
    const int kRequested = 8;
    std::vector<hipblasLtMatmulHeuristicResult_t> heur(kRequested);
    int returned = 0;
    LT_TRY(hipblasLtMatmulAlgoGetHeuristic(handle, desc, la, lb, lc, lc, pref,
                                           kRequested, heur.data(), &returned));
    std::printf("       returned %d algo(s)\n", returned);
    for (int i = 0; i < returned; ++i) {
        std::printf("       [%d] waves=%.2f ws=%zu state=%d\n", i,
                    heur[i].wavesCount, heur[i].workspaceSize,
                    (int)heur[i].state);
    }
    std::fflush(stdout);
    if (returned == 0) {
        std::printf("RESULT: heuristic returned no algo -> library cannot serve "
                    "this shape (not a crash)\n");
        return 0;
    }

    step("allocate operands + workspace");
    const size_t ws_size = 32u << 20;
    void* workspace = nullptr;
    HIP_TRY(hipMalloc(&workspace, ws_size));
    std::vector<hip_bfloat16> hA((size_t)M * K), hB((size_t)K * N),
        hC((size_t)M * N);
    fill_bf16(hA.data(), hA.size(), 1);
    fill_bf16(hB.data(), hB.size(), 2);
    hip_bfloat16 *dA = nullptr, *dB = nullptr, *dC = nullptr;
    HIP_TRY(hipMalloc(&dA, hA.size() * sizeof(hip_bfloat16)));
    HIP_TRY(hipMalloc(&dB, hB.size() * sizeof(hip_bfloat16)));
    HIP_TRY(hipMalloc(&dC, hC.size() * sizeof(hip_bfloat16)));
    HIP_TRY(hipMemcpy(dA, hA.data(), hA.size() * sizeof(hip_bfloat16),
                      hipMemcpyHostToDevice));
    HIP_TRY(hipMemcpy(dB, hB.data(), hB.size() * sizeof(hip_bfloat16),
                      hipMemcpyHostToDevice));
    HIP_TRY(hipMemset(dC, 0, hC.size() * sizeof(hip_bfloat16)));

    step("create stream + sync");
    hipStream_t stream = nullptr;
    HIP_TRY(hipStreamCreate(&stream));
    HIP_TRY(hipStreamSynchronize(stream));

    const int first = forced_algo >= 0 ? forced_algo : 0;
    const int last = forced_algo >= 0 ? forced_algo + 1 : returned;
    float alpha = 1.0f, beta = 0.0f;

    for (int a = first; a < last; ++a) {
        char label[96];
        std::snprintf(label, sizeof(label),
                      "warm-up hipblasLtMatmul algo[%d] (sync after)", a);
        step(label);
        hipblasStatus_t st = hipblasLtMatmul(
            handle, desc, &alpha, dB, la, dA, lb, &beta, dC, lc, dC, lc,
            &heur[a].algo, workspace, heur[a].workspaceSize, stream);
        std::printf("       hipblasLtMatmul -> %s\n", lt_status_name(st));
        std::fflush(stdout);
        hipError_t e = hipStreamSynchronize(stream);
        std::printf("       sync -> %s\n", hipGetErrorString(e));
        std::fflush(stdout);
        if (st != HIPBLAS_STATUS_SUCCESS || e != hipSuccess) {
            std::printf("RESULT: algo[%d] fails\n", a);
            return 2;
        }
        // A second dispatch on the same algo (kernel-cache path).
        step("second hipblasLtMatmul dispatch");
        st = hipblasLtMatmul(handle, desc, &alpha, dB, la, dA, lb, &beta, dC, lc,
                             dC, lc, &heur[a].algo, workspace,
                             heur[a].workspaceSize, stream);
        e = hipStreamSynchronize(stream);
        std::printf("       status=%s sync=%s\n", lt_status_name(st),
                    hipGetErrorString(e));
        std::fflush(stdout);
        if (st != HIPBLAS_STATUS_SUCCESS || e != hipSuccess) {
            std::printf("RESULT: algo[%d] fails on the second dispatch\n", a);
            return 2;
        }
    }

    step("readback + CPU cosine check");
    HIP_TRY(hipMemcpy(hC.data(), dC, hC.size() * sizeof(hip_bfloat16),
                      hipMemcpyDeviceToHost));
    const int rows = M < 8 ? M : 8, cols = N < 64 ? N : 64;
    double dot = 0.0, nc = 0.0, nr = 0.0;
    for (int r = 0; r < rows; ++r) {
        for (int c = 0; c < cols; ++c) {
            double ref = 0.0;
            for (int k = 0; k < K; ++k)
                ref += (double)float(hA[(size_t)r * K + k]) *
                       (double)float(hB[(size_t)k * N + c]);
            const double got = (double)float(hC[(size_t)r * N + c]);
            dot += ref * got;
            nc += got * got;
            nr += ref * ref;
        }
    }
    const double cos = (nr > 0 && nc > 0) ? dot / std::sqrt(nr * nc) : 0.0;
    std::printf("       sampled %dx%d corner, cosine vs CPU fp64 = %.6f\n", rows,
                cols, cos);
    std::printf("RESULT: hipBLASLt WORKS for %dx%dx%d (cosine %.6f)\n", M, N, K,
                cos);

    (void)hipStreamDestroy(stream);
    (void)hipFree(workspace);
    (void)hipFree(dA);
    (void)hipFree(dB);
    (void)hipFree(dC);
    (void)hipblasLtMatmulPreferenceDestroy(pref);
    (void)hipblasLtMatrixLayoutDestroy(la);
    (void)hipblasLtMatrixLayoutDestroy(lb);
    (void)hipblasLtMatrixLayoutDestroy(lc);
    (void)hipblasLtMatmulDescDestroy(desc);
    (void)hipblasLtDestroy(handle);
    return 0;
}
