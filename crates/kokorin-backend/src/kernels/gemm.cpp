#include "common.hpp"

#define GEMM_BM 32
#define GEMM_BN 64
#define GEMM_BK 32
#define GEMM_TM 4
#define GEMM_TN 4

__global__ void gemm_bf16_tiled_kernel(
    const hip_bfloat16* __restrict__ A,
    const hip_bfloat16* __restrict__ B,
    hip_bfloat16* __restrict__ C,
    int M, int N, int K)
{
    __shared__ hip_bfloat16 sA[GEMM_BM][GEMM_BK];
    __shared__ hip_bfloat16 sB[GEMM_BK][GEMM_BN];

    int tid = threadIdx.y * 16 + threadIdx.x; // 0..127
    int thread_row_base = threadIdx.y * GEMM_TM; // 0, 4, ..., 28
    int thread_col_base = threadIdx.x * GEMM_TN; // 0, 4, ..., 60

    float acc[GEMM_TM][GEMM_TN];
    #pragma unroll
    for (int i = 0; i < GEMM_TM; ++i) {
        #pragma unroll
        for (int j = 0; j < GEMM_TN; ++j) {
            acc[i][j] = 0.0f;
        }
    }

    int num_tiles = (K + GEMM_BK - 1) / GEMM_BK;
    for (int t = 0; t < num_tiles; ++t) {
        // Load sA (32x32 = 1024 elements across 128 threads: 8 elements per thread)
        #pragma unroll
        for (int e = 0; e < 8; ++e) {
            int elem_idx = tid * 8 + e;
            int a_r = elem_idx / 32;
            int a_c = elem_idx % 32;
            int glob_a_r = blockIdx.y * GEMM_BM + a_r;
            int glob_a_c = t * GEMM_BK + a_c;
            sA[a_r][a_c] = (glob_a_r < M && glob_a_c < K) ? A[glob_a_r * K + glob_a_c] : hip_bfloat16(0.0f);
        }

        // Load sB (32x64 = 2048 elements across 128 threads: 16 elements per thread)
        #pragma unroll
        for (int e = 0; e < 16; ++e) {
            int elem_idx = tid * 16 + e;
            int b_r = elem_idx / 64;
            int b_c = elem_idx % 64;
            int glob_b_r = t * GEMM_BK + b_r;
            int glob_b_c = blockIdx.x * GEMM_BN + b_c;
            sB[b_r][b_c] = (glob_b_r < K && glob_b_c < N) ? B[glob_b_r * N + glob_b_c] : hip_bfloat16(0.0f);
        }

        __syncthreads();

        // Register-tiled accumulation
        #pragma unroll
        for (int k = 0; k < GEMM_BK; ++k) {
            float reg_a[GEMM_TM];
            #pragma unroll
            for (int i = 0; i < GEMM_TM; ++i) {
                reg_a[i] = float(sA[thread_row_base + i][k]);
            }

            float reg_b[GEMM_TN];
            #pragma unroll
            for (int j = 0; j < GEMM_TN; ++j) {
                reg_b[j] = float(sB[k][thread_col_base + j]);
            }

            #pragma unroll
            for (int i = 0; i < GEMM_TM; ++i) {
                #pragma unroll
                for (int j = 0; j < GEMM_TN; ++j) {
                    acc[i][j] += reg_a[i] * reg_b[j];
                }
            }
        }

        __syncthreads();
    }

    // Store back to C
    #pragma unroll
    for (int i = 0; i < GEMM_TM; ++i) {
        int out_r = blockIdx.y * GEMM_BM + thread_row_base + i;
        #pragma unroll
        for (int j = 0; j < GEMM_TN; ++j) {
            int out_c = blockIdx.x * GEMM_BN + thread_col_base + j;
            if (out_r < M && out_c < N) {
                C[out_r * N + out_c] = hip_bfloat16(acc[i][j]);
            }
        }
    }
}

extern "C" {

int kokorin_hip_gemm_bf16_simt(
    const void* a,
    const void* b,
    void* c,
    int m,
    int n,
    int k,
    void* stream)
{
    if (m <= 0 || n <= 0 || k <= 0) return KOKORIN_HIP_SUCCESS;
    if (!a || !b || !c) return KOKORIN_HIP_ERROR_INVALID_VALUE;

    const hip_bfloat16* dA = reinterpret_cast<const hip_bfloat16*>(a);
    const hip_bfloat16* dB = reinterpret_cast<const hip_bfloat16*>(b);
    hip_bfloat16* dC = reinterpret_cast<hip_bfloat16*>(c);

    dim3 block(16, 8); // 128 threads
    dim3 grid((n + GEMM_BN - 1) / GEMM_BN, (m + GEMM_BM - 1) / GEMM_BM);

    hipStream_t s = reinterpret_cast<hipStream_t>(stream);
    gemm_bf16_tiled_kernel<<<grid, block, 0, s>>>(dA, dB, dC, m, n, k);

    hipError_t err = hipGetLastError();
    if (err != hipSuccess) {
        set_hip_error(err, "gemm_bf16 launch");
        return KOKORIN_HIP_ERROR_LAUNCH_FAILED;
    }
    return KOKORIN_HIP_SUCCESS;
}

} // extern "C"

#ifdef KOKORIN_HAVE_HIPBLASLT
namespace {

struct LtPlan {
    int m = 0;
    int n = 0;
    int k = 0;
    bool tried = false;     // heuristic already attempted for this shape
    bool usable = false;    // algo found and dispatch verified
    hipblasLtMatmulDesc_t desc = nullptr;
    hipblasLtMatrixLayout_t la = nullptr;
    hipblasLtMatrixLayout_t lb = nullptr;
    hipblasLtMatrixLayout_t lc = nullptr;
    hipblasLtMatmulAlgo_t algo{};
    size_t ws = 0;
    unsigned last_used = 0;
};

constexpr int LT_CACHE_SLOTS = 16;

struct LtState {
    std::mutex mu;
    hipblasLtHandle_t handle = nullptr;
    void* workspace = nullptr;
    size_t workspace_bytes = 0;
    int state = 0;  // 0 = uninitialised, 1 = ready, -1 = unavailable
    unsigned tick = 0;
    LtPlan slots[LT_CACHE_SLOTS];
};

static LtState g_lt;

void lt_destroy_plan(LtPlan& p) {
    if (p.la) hipblasLtMatrixLayoutDestroy(p.la);
    if (p.lb) hipblasLtMatrixLayoutDestroy(p.lb);
    if (p.lc) hipblasLtMatrixLayoutDestroy(p.lc);
    if (p.desc) hipblasLtMatmulDescDestroy(p.desc);
    p = LtPlan{};
}

bool lt_ready_locked() {
    if (g_lt.state == 1) return true;
    if (g_lt.state == -1) return false;
    const char* force = std::getenv("KOKORIN_GEMM");
    if (force && std::strcmp(force, "simt") == 0) {
        std::fprintf(stderr, "[kokorin] KOKORIN_GEMM=simt: SIMT GEMM forced\n");
        g_lt.state = -1;
        return false;
    }
    if (hipblasLtCreate(&g_lt.handle) != HIPBLAS_STATUS_SUCCESS) {
        std::fprintf(stderr,
                     "[kokorin] hipBLASLt unavailable at runtime; GEMM falls "
                     "back to the SIMT kernel\n");
        g_lt.state = -1;
        return false;
    }
    g_lt.state = 1;
    return true;
}

bool lt_reserve_workspace_locked(size_t bytes) {
    if (bytes <= g_lt.workspace_bytes) return true;
    if (g_lt.workspace) {
        hipFree(g_lt.workspace);
        g_lt.workspace = nullptr;
        g_lt.workspace_bytes = 0;
    }
    if (bytes == 0) return true;
    if (hipMalloc(&g_lt.workspace, bytes) != hipSuccess) {
        g_lt.workspace = nullptr;
        std::fprintf(stderr,
                     "[kokorin] hipBLASLt workspace allocation (%zu bytes) "
                     "failed; SIMT kernel for this shape\n",
                     bytes);
        return false;
    }
    g_lt.workspace_bytes = bytes;
    return true;
}

LtPlan* lt_plan_locked(int m, int n, int k) {
    for (int i = 0; i < LT_CACHE_SLOTS; ++i) {
        LtPlan& p = g_lt.slots[i];
        if (p.tried && p.m == m && p.n == n && p.k == k) {
            p.last_used = ++g_lt.tick;
            return p.usable ? &p : nullptr;
        }
    }

    int victim = 0;
    for (int i = 0; i < LT_CACHE_SLOTS; ++i) {
        if (!g_lt.slots[i].tried) { victim = i; break; }
        if (g_lt.slots[i].last_used < g_lt.slots[victim].last_used) victim = i;
    }
    LtPlan& p = g_lt.slots[victim];
    lt_destroy_plan(p);
    p.m = m;
    p.n = n;
    p.k = k;
    p.tried = true;
    p.last_used = ++g_lt.tick;

    hipblasOperation_t op_n = HIPBLAS_OP_N;
    const size_t ws_cap = 64u << 20;
    hipblasLtMatmulPreference_t pref = nullptr;
    bool ok = hipblasLtMatmulDescCreate(&p.desc, HIPBLAS_COMPUTE_32F,
                                        HIP_R_32F) == HIPBLAS_STATUS_SUCCESS &&
              hipblasLtMatmulDescSetAttribute(p.desc,
                                              HIPBLASLT_MATMUL_DESC_TRANSA,
                                              &op_n, sizeof(op_n)) ==
                  HIPBLAS_STATUS_SUCCESS &&
              hipblasLtMatmulDescSetAttribute(p.desc,
                                              HIPBLASLT_MATMUL_DESC_TRANSB,
                                              &op_n, sizeof(op_n)) ==
                  HIPBLAS_STATUS_SUCCESS &&
              hipblasLtMatrixLayoutCreate(&p.la, HIP_R_16BF, n, k, n) ==
                  HIPBLAS_STATUS_SUCCESS &&
              hipblasLtMatrixLayoutCreate(&p.lb, HIP_R_16BF, k, m, k) ==
                  HIPBLAS_STATUS_SUCCESS &&
              hipblasLtMatrixLayoutCreate(&p.lc, HIP_R_16BF, n, m, n) ==
                  HIPBLAS_STATUS_SUCCESS &&
              hipblasLtMatmulPreferenceCreate(&pref) == HIPBLAS_STATUS_SUCCESS &&
              hipblasLtMatmulPreferenceSetAttribute(
                  pref, HIPBLASLT_MATMUL_PREF_MAX_WORKSPACE_BYTES, &ws_cap,
                  sizeof(ws_cap)) == HIPBLAS_STATUS_SUCCESS;
    if (ok) {
        constexpr int kRequested = 8;
        hipblasLtMatmulHeuristicResult_t heur[kRequested];
        int returned = 0;
        ok = hipblasLtMatmulAlgoGetHeuristic(g_lt.handle, p.desc, p.la, p.lb,
                                             p.lc, p.lc, pref, kRequested, heur,
                                             &returned) ==
                 HIPBLAS_STATUS_SUCCESS &&
             returned > 0;
        if (ok) {
            p.algo = heur[0].algo;
            p.ws = heur[0].workspaceSize;
            ok = p.ws <= ws_cap && lt_reserve_workspace_locked(p.ws);
        }
    }
    if (pref) hipblasLtMatmulPreferenceDestroy(pref);

    if (!ok) {
        std::fprintf(stderr,
                     "[kokorin] hipBLASLt has no usable algo for "
                     "m=%d n=%d k=%d; SIMT kernel for this shape\n",
                     m, n, k);
        lt_destroy_plan(p);
        p.m = m;
        p.n = n;
        p.k = k;
        p.tried = true;
        p.usable = false;
        p.last_used = ++g_lt.tick;
        return nullptr;
    }
    p.usable = true;
    return &p;
}

int lt_gemm(const void* a, const void* b, void* c, int m, int n, int k,
            void* stream) {
    std::lock_guard<std::mutex> lock(g_lt.mu);
    if (!lt_ready_locked()) return 2;
    LtPlan* plan = lt_plan_locked(m, n, k);
    if (!plan) return 2;

    const float alpha = 1.0f;
    const float beta = 0.0f;
    const hipblasStatus_t st = hipblasLtMatmul(
        g_lt.handle, plan->desc, &alpha, b, plan->la, a, plan->lb, &beta, c,
        plan->lc, c, plan->lc, &plan->algo, g_lt.workspace, plan->ws,
        reinterpret_cast<hipStream_t>(stream));
    if (st != HIPBLAS_STATUS_SUCCESS) {
        std::fprintf(stderr,
                     "[kokorin] hipBLASLt dispatch failed (status %d) for "
                     "m=%d n=%d k=%d; SIMT kernel for this shape\n",
                     (int)st, m, n, k);
        plan->usable = false;
        return 2;
    }
    return 0;
}

struct LtBatchPlan {
    bool tried = false;
    bool usable = false;
    int m = 0, n = 0, k = 0, batch = 0;
    bool trans_a = false;
    bool trans_b = false;
    int64_t a_ld = 0, a_stride = 0;
    int64_t b_ld = 0, b_stride = 0;
    int64_t c_ld = 0, c_stride = 0;
    hipblasLtMatmulDesc_t desc = nullptr;
    hipblasLtMatrixLayout_t la = nullptr;
    hipblasLtMatrixLayout_t lb = nullptr;
    hipblasLtMatrixLayout_t lc = nullptr;
    hipblasLtMatmulAlgo_t algo{};
    size_t ws = 0;
    unsigned last_used = 0;
};

constexpr int LT_BATCH_SLOTS = 32;
static LtBatchPlan g_lt_batch[LT_BATCH_SLOTS];

void lt_destroy_batch_plan(LtBatchPlan& p) {
    if (p.la) hipblasLtMatrixLayoutDestroy(p.la);
    if (p.lb) hipblasLtMatrixLayoutDestroy(p.lb);
    if (p.lc) hipblasLtMatrixLayoutDestroy(p.lc);
    if (p.desc) hipblasLtMatmulDescDestroy(p.desc);
    p = LtBatchPlan{};
}

// transA/transB layout contract (both OP_N by default):
//   opA=N -> la = (n, k); opA=T -> la = (k, n)
//   opB=N -> lb = (k, m); opB=T -> lb = (m, k)
//   lc = (n, m) always. Row-major mapping of the col-major product
//   D = op(A)*op(B): C_rm[m, n] = left_rm * right_rm with
//   opA=T/N and opB=T/N transposing the respective operand. Both layout
//   branches are consistent with the op flags.
LtBatchPlan* lt_batch_plan_locked(int m, int n, int k, int batch, bool trans_a,
                                  bool trans_b, int64_t a_ld, int64_t a_stride,
                                  int64_t b_ld, int64_t b_stride, int64_t c_ld,
                                  int64_t c_stride) {
    for (int i = 0; i < LT_BATCH_SLOTS; ++i) {
        LtBatchPlan& p = g_lt_batch[i];
        if (p.tried && p.m == m && p.n == n && p.k == k && p.batch == batch &&
            p.trans_a == trans_a && p.trans_b == trans_b &&
            p.a_ld == a_ld && p.a_stride == a_stride &&
            p.b_ld == b_ld && p.b_stride == b_stride && p.c_ld == c_ld &&
            p.c_stride == c_stride) {
            p.last_used = ++g_lt.tick;
            return p.usable ? &p : nullptr;
        }
    }
    int victim = 0;
    for (int i = 0; i < LT_BATCH_SLOTS; ++i) {
        if (!g_lt_batch[i].tried) { victim = i; break; }
        if (g_lt_batch[i].last_used < g_lt_batch[victim].last_used) victim = i;
    }
    LtBatchPlan& p = g_lt_batch[victim];
    lt_destroy_batch_plan(p);
    p.m = m; p.n = n; p.k = k; p.batch = batch;
    p.trans_a = trans_a; p.trans_b = trans_b;
    p.a_ld = a_ld; p.a_stride = a_stride;
    p.b_ld = b_ld; p.b_stride = b_stride;
    p.c_ld = c_ld; p.c_stride = c_stride;
    p.tried = true;
    p.last_used = ++g_lt.tick;

    const hipblasOperation_t op_a = trans_a ? HIPBLAS_OP_T : HIPBLAS_OP_N;
    const hipblasOperation_t op_b = trans_b ? HIPBLAS_OP_T : HIPBLAS_OP_N;
    const int la_rows = trans_a ? k : n;
    const int la_cols = trans_a ? n : k;
    const int lb_rows = trans_b ? m : k;
    const int lb_cols = trans_b ? k : m;
    const int32_t batch32 = batch;
    const size_t ws_cap = 64u << 20;
    hipblasLtMatmulPreference_t pref = nullptr;
    bool ok = hipblasLtMatmulDescCreate(&p.desc, HIPBLAS_COMPUTE_32F,
                                        HIP_R_32F) ==
                  HIPBLAS_STATUS_SUCCESS &&
              hipblasLtMatmulDescSetAttribute(p.desc,
                                              HIPBLASLT_MATMUL_DESC_TRANSA,
                                              &op_a, sizeof(op_a)) ==
                  HIPBLAS_STATUS_SUCCESS &&
              hipblasLtMatmulDescSetAttribute(p.desc,
                                              HIPBLASLT_MATMUL_DESC_TRANSB,
                                              &op_b, sizeof(op_b)) ==
                  HIPBLAS_STATUS_SUCCESS &&
              hipblasLtMatrixLayoutCreate(&p.la, HIP_R_16BF, la_rows, la_cols,
                                          a_ld) ==
                  HIPBLAS_STATUS_SUCCESS &&
              hipblasLtMatrixLayoutCreate(&p.lb, HIP_R_16BF, lb_rows, lb_cols,
                                          b_ld) ==
                  HIPBLAS_STATUS_SUCCESS &&
              hipblasLtMatrixLayoutCreate(&p.lc, HIP_R_16BF, n, m, c_ld) ==
                  HIPBLAS_STATUS_SUCCESS &&
              hipblasLtMatrixLayoutSetAttribute(
                  p.la, HIPBLASLT_MATRIX_LAYOUT_BATCH_COUNT, &batch32,
                  sizeof(batch32)) == HIPBLAS_STATUS_SUCCESS &&
              hipblasLtMatrixLayoutSetAttribute(
                  p.lb, HIPBLASLT_MATRIX_LAYOUT_BATCH_COUNT, &batch32,
                  sizeof(batch32)) == HIPBLAS_STATUS_SUCCESS &&
              hipblasLtMatrixLayoutSetAttribute(
                  p.lc, HIPBLASLT_MATRIX_LAYOUT_BATCH_COUNT, &batch32,
                  sizeof(batch32)) == HIPBLAS_STATUS_SUCCESS &&
              hipblasLtMatrixLayoutSetAttribute(
                  p.la, HIPBLASLT_MATRIX_LAYOUT_STRIDED_BATCH_OFFSET,
                  &a_stride, sizeof(a_stride)) == HIPBLAS_STATUS_SUCCESS &&
              hipblasLtMatrixLayoutSetAttribute(
                  p.lb, HIPBLASLT_MATRIX_LAYOUT_STRIDED_BATCH_OFFSET,
                  &b_stride, sizeof(b_stride)) == HIPBLAS_STATUS_SUCCESS &&
              hipblasLtMatrixLayoutSetAttribute(
                  p.lc, HIPBLASLT_MATRIX_LAYOUT_STRIDED_BATCH_OFFSET,
                  &c_stride, sizeof(c_stride)) == HIPBLAS_STATUS_SUCCESS &&
              hipblasLtMatmulPreferenceCreate(&pref) ==
                  HIPBLAS_STATUS_SUCCESS &&
              hipblasLtMatmulPreferenceSetAttribute(
                  pref, HIPBLASLT_MATMUL_PREF_MAX_WORKSPACE_BYTES, &ws_cap,
                  sizeof(ws_cap)) == HIPBLAS_STATUS_SUCCESS;
    if (ok) {
        constexpr int kRequested = 8;
        hipblasLtMatmulHeuristicResult_t heur[kRequested];
        int returned = 0;
        ok = hipblasLtMatmulAlgoGetHeuristic(g_lt.handle, p.desc, p.la, p.lb,
                                             p.lc, p.lc, pref, kRequested,
                                             heur, &returned) ==
                     HIPBLAS_STATUS_SUCCESS &&
             returned > 0;
        if (ok) {
            p.algo = heur[0].algo;
            p.ws = heur[0].workspaceSize;
            ok = p.ws <= ws_cap && lt_reserve_workspace_locked(p.ws);
        }
    }
    if (pref) hipblasLtMatmulPreferenceDestroy(pref);
    if (!ok) {
        std::fprintf(stderr,
                     "[kokorin] hipBLASLt has no usable batched algo for "
                     "m=%d n=%d k=%d batch=%d; materialised attention falls "
                     "back to the flash kernel\n",
                     m, n, k, batch);
        lt_destroy_batch_plan(p);
        p.m = m; p.n = n; p.k = k; p.batch = batch; p.trans_a = trans_a;
        p.a_ld = a_ld; p.a_stride = a_stride;
        p.b_ld = b_ld; p.b_stride = b_stride;
        p.c_ld = c_ld; p.c_stride = c_stride;
        p.tried = true;
        p.usable = false;
        p.last_used = ++g_lt.tick;
        return nullptr;
    }
    p.usable = true;
    return &p;
}

}  // namespace

int lt_batch_gemm(const void* a, const void* b, void* c, int m, int n, int k,
                  int batch, bool trans_a, bool trans_b, int64_t a_ld,
                  int64_t a_stride, int64_t b_ld, int64_t b_stride, int64_t c_ld,
                  int64_t c_stride, void* stream) {
    std::lock_guard<std::mutex> lock(g_lt.mu);
    if (!lt_ready_locked()) return 2;
    LtBatchPlan* plan = lt_batch_plan_locked(m, n, k, batch, trans_a, trans_b,
                                             a_ld, a_stride, b_ld, b_stride,
                                             c_ld, c_stride);
    if (!plan) return 2;
    const float alpha = 1.0f;
    const float beta = 0.0f;
    const hipblasStatus_t st = hipblasLtMatmul(
        g_lt.handle, plan->desc, &alpha, a, plan->la, b, plan->lb, &beta, c,
        plan->lc, c, plan->lc, &plan->algo, g_lt.workspace, plan->ws,
        reinterpret_cast<hipStream_t>(stream));
    if (st != HIPBLAS_STATUS_SUCCESS) {
        std::fprintf(stderr,
                     "[kokorin] hipBLASLt batched dispatch failed (status %d) "
                     "for m=%d n=%d k=%d batch=%d; materialised attention "
                     "falls back to the flash kernel\n",
                     (int)st, m, n, k, batch);
        plan->usable = false;
        return 2;
    }
    return 0;
}
#endif  // KOKORIN_HAVE_HIPBLASLT

extern "C" {

int kokorin_hip_gemm_bf16(
    const void* a,
    const void* b,
    void* c,
    int m,
    int n,
    int k,
    void* stream)
{
    if (m <= 0 || n <= 0 || k <= 0) return KOKORIN_HIP_SUCCESS;
    if (!a || !b || !c) return KOKORIN_HIP_ERROR_INVALID_VALUE;
#ifdef KOKORIN_HAVE_HIPBLASLT
    if (lt_gemm(a, b, c, m, n, k, stream) == 0) return KOKORIN_HIP_SUCCESS;
#endif
    return kokorin_hip_gemm_bf16_simt(a, b, c, m, n, k, stream);
}

// One strided-batched launch covering `n_bands` consecutive row bands of a
// banded GEMM: C_band[i] = A_band[i] x B, where band i reads
// `a + i * band_rows * k` ([band_rows, k] row-major) and writes
// `c + i * band_rows * n` ([band_rows, n] row-major); the weight `b`
// ([k, n] row-major) is shared across bands (batch stride 0).
//
// This is the O(1)-host-call form of the per-band gemm_bf16 loop: the guard
// still validates the per-band TileSpec, but ONE host call carries the whole
// band grid (one bounded dispatch per logical op, never one launch per band).
// Returns KOKORIN_HIP_FALLBACK when the library cannot serve the shape; the
// caller then falls back to the per-band loop.
int kokorin_hip_gemm_bf16_band_batched(
    const void* a,
    const void* b,
    void* c,
    int full_m,
    int n,
    int k,
    int band_rows,
    int n_bands,
    void* stream)
{
    if (full_m <= 0 || n <= 0 || k <= 0 || band_rows <= 0 || n_bands <= 0)
        return KOKORIN_HIP_SUCCESS;
    if (!a || !b || !c) return KOKORIN_HIP_ERROR_INVALID_VALUE;
    if (n_bands > full_m / band_rows) return KOKORIN_HIP_ERROR_INVALID_VALUE;
#ifdef KOKORIN_HAVE_HIPBLASLT
    {
        std::lock_guard<std::mutex> lock(g_lt.mu);
        if (lt_ready_locked()) {
            LtBatchPlan* plan = lt_batch_plan_locked(
                /*m=*/band_rows, n, k, /*batch=*/n_bands, /*trans_a=*/false,
                /*trans_b=*/false,
                /*a_ld=*/n, /*a_stride=*/0,
                /*b_ld=*/k, /*b_stride=*/(int64_t)band_rows * k,
                /*c_ld=*/n, /*c_stride=*/(int64_t)band_rows * n);
            if (plan) {
                const float alpha = 1.0f;
                const float beta = 0.0f;
                const hipblasStatus_t st = hipblasLtMatmul(
                    g_lt.handle, plan->desc, &alpha, b, plan->la, a, plan->lb,
                    &beta, c, plan->lc, c, plan->lc, &plan->algo,
                    g_lt.workspace, plan->ws,
                    reinterpret_cast<hipStream_t>(stream));
                if (st == HIPBLAS_STATUS_SUCCESS) return KOKORIN_HIP_SUCCESS;
                std::fprintf(stderr,
                             "[kokorin] hipBLASLt banded-batch dispatch failed "
                             "(status %d) for band=%d n=%d k=%d bands=%d; "
                             "falling back to the per-band loop\n",
                             (int)st, band_rows, n, k, n_bands);
                plan->usable = false;
            }
        }
    }
#endif
    return KOKORIN_HIP_FALLBACK;
}

__global__ void gemm_f32_kernel(
    const float* __restrict__ A,
    const float* __restrict__ B,
    float* __restrict__ C,
    int M, int N, int K,
    float alpha, float beta)
{
    int row = blockIdx.y * blockDim.y + threadIdx.y;
    int col = blockIdx.x * blockDim.x + threadIdx.x;
    if (row < M && col < N) {
        float sum = 0.0f;
        for (int k = 0; k < K; ++k) {
            sum += A[row * K + k] * B[k * N + col];
        }
        float orig = (beta != 0.0f) ? C[row * N + col] : 0.0f;
        C[row * N + col] = beta * orig + alpha * sum;
    }
}

int kokorin_hip_gemm_f32(
    const float* a,
    const float* b,
    float* c,
    int m,
    int n,
    int k,
    float alpha,
    float beta,
    void* stream)
{
    if (m <= 0 || n <= 0 || k <= 0) return KOKORIN_HIP_SUCCESS;
    if (!a || !b || !c) return KOKORIN_HIP_ERROR_INVALID_VALUE;

    dim3 block(16, 16);
    dim3 grid((n + 15) / 16, (m + 15) / 16);
    hipStream_t s = reinterpret_cast<hipStream_t>(stream);
    gemm_f32_kernel<<<grid, block, 0, s>>>(a, b, c, m, n, k, alpha, beta);

    hipError_t err = hipGetLastError();
    if (err != hipSuccess) {
        set_hip_error(err, "gemm_f32 launch");
        return KOKORIN_HIP_ERROR_LAUNCH_FAILED;
    }
    return KOKORIN_HIP_SUCCESS;
}

} // extern "C"
