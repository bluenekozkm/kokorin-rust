// gemm_probe.cpp — SIMT bf16 GEMM variants (RDNA4, gfx1201).
//
// Question: what does a 2D register-blocked SIMT kernel reach at kokorin's
// real banded shapes (M = 127 rows, full weight matrices), versus the
// incumbent 32x64/4x4 kernel measured at 7.2–7.8 TF/s?
//
// Variants (all bf16 in, fp32 accumulate, bf16 out, row-major C = A x B):
//   ref  — the incumbent `gemm_bf16_tiled_kernel` (32x64 tile, 4x4, BK 32)
//   A    — 128x128 tile, 8x8 per thread, BK 32, k-major LDS, double buffered
//   B    — 128x64  tile, 8x4 per thread, BK 32, k-major LDS, double buffered
//   C    — variant A's tile with `v_dot2_f32_bf16` (A natural, B transposed in
//          LDS so both operands feed the dot product as packed k-pairs)
//
// Offline tool: never part of `cargo build` or the test suite. Every
// launch is one band (M = 127), so no monolithic full-frame dispatch happens.
//
// Build (repo root):
//   hipcc -O3 --offload-arch=gfx1201 -o /tmp/gemm_probe tools/gemm_probe.cpp
// Run:
//   /tmp/gemm_probe

#include "probe_common.h"

typedef short __attribute__((ext_vector_type(2))) v2s;

__device__ __forceinline__ float dot2_bf16(v2s a, v2s b, float c) {
    return __builtin_amdgcn_fdot2_f32_bf16(a, b, c, 0);
}

__device__ __forceinline__ void unpack8(const uint4& v, float* out) {
    const unsigned* w = reinterpret_cast<const unsigned*>(&v);
#pragma unroll
    for (int i = 0; i < 4; ++i) {
        out[2 * i] = __uint_as_float((w[i] & 0xffffu) << 16);
        out[2 * i + 1] = __uint_as_float(w[i] & 0xffff0000u);
    }
}

__device__ __forceinline__ void store8(hip_bfloat16* dst, const float* v) {
    hip_bfloat16 tmp[8];
#pragma unroll
    for (int i = 0; i < 8; ++i) tmp[i] = hip_bfloat16(v[i]);
    *reinterpret_cast<uint4*>(dst) = *reinterpret_cast<const uint4*>(tmp);
}

// ---------------------------------------------------------------------------
// ref — incumbent kernel (verbatim tile shape from kokorin_hip.cpp)
// ---------------------------------------------------------------------------
#define R_BM 32
#define R_BN 64
#define R_BK 32
#define R_TM 4
#define R_TN 4

__global__ void gemm_ref_kernel(const hip_bfloat16* __restrict__ A,
                                const hip_bfloat16* __restrict__ B,
                                hip_bfloat16* __restrict__ C, int M, int N,
                                int K) {
    __shared__ hip_bfloat16 sA[R_BM][R_BK];
    __shared__ hip_bfloat16 sB[R_BK][R_BN];
    int tid = threadIdx.y * 16 + threadIdx.x;
    int trb = threadIdx.y * R_TM, tcb = threadIdx.x * R_TN;
    float acc[R_TM][R_TN];
#pragma unroll
    for (int i = 0; i < R_TM; ++i)
#pragma unroll
        for (int j = 0; j < R_TN; ++j) acc[i][j] = 0.0f;
    int ntiles = (K + R_BK - 1) / R_BK;
    for (int t = 0; t < ntiles; ++t) {
#pragma unroll
        for (int e = 0; e < 8; ++e) {
            int idx = tid * 8 + e, r = idx / 32, c = idx % 32;
            int gr = blockIdx.y * R_BM + r, gc = t * R_BK + c;
            sA[r][c] = (gr < M && gc < K) ? A[(size_t)gr * K + gc]
                                          : hip_bfloat16(0.0f);
        }
#pragma unroll
        for (int e = 0; e < 16; ++e) {
            int idx = tid * 16 + e, r = idx / 64, c = idx % 64;
            int gr = t * R_BK + r, gc = blockIdx.x * R_BN + c;
            sB[r][c] = (gr < K && gc < N) ? B[(size_t)gr * N + gc]
                                          : hip_bfloat16(0.0f);
        }
        __syncthreads();
#pragma unroll
        for (int k = 0; k < R_BK; ++k) {
            float ra[R_TM], rb[R_TN];
#pragma unroll
            for (int i = 0; i < R_TM; ++i) ra[i] = float(sA[trb + i][k]);
#pragma unroll
            for (int j = 0; j < R_TN; ++j) rb[j] = float(sB[k][tcb + j]);
#pragma unroll
            for (int i = 0; i < R_TM; ++i)
#pragma unroll
                for (int j = 0; j < R_TN; ++j) acc[i][j] += ra[i] * rb[j];
        }
        __syncthreads();
    }
#pragma unroll
    for (int i = 0; i < R_TM; ++i) {
        int r = blockIdx.y * R_BM + trb + i;
#pragma unroll
        for (int j = 0; j < R_TN; ++j) {
            int c = blockIdx.x * R_BN + tcb + j;
            if (r < M && c < N) C[(size_t)r * N + c] = hip_bfloat16(acc[i][j]);
        }
    }
}

// ---------------------------------------------------------------------------
// A — 128x128 tile, 8x8 per thread, k-major double-buffered LDS
// ---------------------------------------------------------------------------
#define A_BM 128
#define A_BN 128
#define A_BK 32
#define A_TM 8
#define A_TN 8
#define A_THREADS 256
#define A_PAD 8

__global__ __launch_bounds__(A_THREADS) void gemm_a_kernel(
    const hip_bfloat16* __restrict__ A, const hip_bfloat16* __restrict__ B,
    hip_bfloat16* __restrict__ C, int M, int N, int K, int vec_ok) {
    __shared__ hip_bfloat16 sA[2][A_BK][A_BM + A_PAD];   // [k][m]
    __shared__ hip_bfloat16 sB[2][A_BK][A_BN + A_PAD];   // [k][n]

    const int tid = threadIdx.x;
    const int tx = tid % 16, ty = tid / 16;
    const int r0 = ty * A_TM;
    const int c0 = tx * A_TN;
    const int m0 = blockIdx.y * A_BM;
    const int n0 = blockIdx.x * A_BN;

    float acc[A_TM][A_TN];
#pragma unroll
    for (int i = 0; i < A_TM; ++i)
#pragma unroll
        for (int j = 0; j < A_TN; ++j) acc[i][j] = 0.0f;

    const int ntiles = (K + A_BK - 1) / A_BK;

    auto load = [&](int t, int buf) {
        // A: [M][K] -> [k][m]
        {
            const int m = tid & (A_BM - 1);
            const int kc = (tid >> 7) * 16;
            const int gm = m0 + m, gk = t * A_BK + kc;
            float tmp[16];
            if (gm < M && gk + 16 <= K && vec_ok) {
                const uint4* src =
                    reinterpret_cast<const uint4*>(A + (size_t)gm * K + gk);
                unpack8(src[0], tmp);
                unpack8(src[1], tmp + 8);
            } else {
#pragma unroll
                for (int i = 0; i < 16; ++i)
                    tmp[i] = (gm < M && gk + i < K)
                                 ? float(A[(size_t)gm * K + gk + i])
                                 : 0.0f;
            }
#pragma unroll
            for (int i = 0; i < 16; ++i)
                sA[buf][kc + i][m] = hip_bfloat16(tmp[i]);
        }
        // B: [K][N] -> [k][n]
        {
            const int idx = tid * 16;
            const int k = idx / A_BN, n = idx % A_BN;
            const int gk = t * A_BK + k, gn = n0 + n;
            float tmp[16];
            if (gk < K && gn + 16 <= N && vec_ok) {
                const uint4* src =
                    reinterpret_cast<const uint4*>(B + (size_t)gk * N + gn);
                unpack8(src[0], tmp);
                unpack8(src[1], tmp + 8);
            } else {
#pragma unroll
                for (int i = 0; i < 16; ++i)
                    tmp[i] = (gk < K && gn + i < N)
                                 ? float(B[(size_t)gk * N + gn + i])
                                 : 0.0f;
            }
#pragma unroll
            for (int i = 0; i < 16; ++i)
                sB[buf][k][n + i] = hip_bfloat16(tmp[i]);
        }
    };

    load(0, 0);
    __syncthreads();

    for (int t = 0; t < ntiles; ++t) {
        const int buf = t & 1;
        if (t + 1 < ntiles) load(t + 1, buf ^ 1);
#pragma unroll
        for (int k = 0; k < A_BK; ++k) {
            float av[A_TM], bv[A_TN];
            unpack8(*reinterpret_cast<const uint4*>(&sA[buf][k][r0]), av);
            unpack8(*reinterpret_cast<const uint4*>(&sB[buf][k][c0]), bv);
#pragma unroll
            for (int i = 0; i < A_TM; ++i)
#pragma unroll
                for (int j = 0; j < A_TN; ++j) acc[i][j] += av[i] * bv[j];
        }
        __syncthreads();
    }

#pragma unroll
    for (int i = 0; i < A_TM; ++i) {
        const int gm = m0 + r0 + i;
        const int gn = n0 + c0;
        if (gm < M) {
            if (gn + 8 <= N && vec_ok)
                store8(C + (size_t)gm * N + gn, &acc[i][0]);
            else
#pragma unroll
                for (int j = 0; j < A_TN; ++j)
                    if (gn + j < N)
                        C[(size_t)gm * N + gn + j] = hip_bfloat16(acc[i][j]);
        }
    }
}

// ---------------------------------------------------------------------------
// B — 128x64 tile, 8x4 per thread, k-major double-buffered LDS
// ---------------------------------------------------------------------------
#define B_BM 128
#define B_BN 64
#define B_BK 32
#define B_TM 8
#define B_TN 4
#define B_THREADS 256
#define B_PAD 8

__global__ __launch_bounds__(B_THREADS) void gemm_b_kernel(
    const hip_bfloat16* __restrict__ A, const hip_bfloat16* __restrict__ B,
    hip_bfloat16* __restrict__ C, int M, int N, int K, int vec_ok) {
    __shared__ hip_bfloat16 sA[2][B_BK][B_BM + B_PAD];
    __shared__ hip_bfloat16 sB[2][B_BK][B_BN + B_PAD];

    const int tid = threadIdx.x;
    const int tx = tid % 16, ty = tid / 16;
    const int r0 = ty * B_TM;
    const int c0 = tx * B_TN;
    const int m0 = blockIdx.y * B_BM;
    const int n0 = blockIdx.x * B_BN;

    float acc[B_TM][B_TN];
#pragma unroll
    for (int i = 0; i < B_TM; ++i)
#pragma unroll
        for (int j = 0; j < B_TN; ++j) acc[i][j] = 0.0f;

    const int ntiles = (K + B_BK - 1) / B_BK;

    auto load = [&](int t, int buf) {
        {
            const int m = tid & (B_BM - 1);
            const int kc = (tid >> 7) * 16;
            const int gm = m0 + m, gk = t * B_BK + kc;
            float tmp[16];
            if (gm < M && gk + 16 <= K && vec_ok) {
                const uint4* src =
                    reinterpret_cast<const uint4*>(A + (size_t)gm * K + gk);
                unpack8(src[0], tmp);
                unpack8(src[1], tmp + 8);
            } else {
#pragma unroll
                for (int i = 0; i < 16; ++i)
                    tmp[i] = (gm < M && gk + i < K)
                                 ? float(A[(size_t)gm * K + gk + i])
                                 : 0.0f;
            }
#pragma unroll
            for (int i = 0; i < 16; ++i)
                sA[buf][kc + i][m] = hip_bfloat16(tmp[i]);
        }
        {
            const int idx = tid * 8;
            const int k = idx / B_BN, n = idx % B_BN;
            const int gk = t * B_BK + k, gn = n0 + n;
            float tmp[8];
            if (gk < K && gn + 8 <= N && vec_ok) {
                const uint4* src =
                    reinterpret_cast<const uint4*>(B + (size_t)gk * N + gn);
                unpack8(*src, tmp);
            } else {
#pragma unroll
                for (int i = 0; i < 8; ++i)
                    tmp[i] = (gk < K && gn + i < N)
                                 ? float(B[(size_t)gk * N + gn + i])
                                 : 0.0f;
            }
#pragma unroll
            for (int i = 0; i < 8; ++i)
                sB[buf][k][n + i] = hip_bfloat16(tmp[i]);
        }
    };

    load(0, 0);
    __syncthreads();

    for (int t = 0; t < ntiles; ++t) {
        const int buf = t & 1;
        if (t + 1 < ntiles) load(t + 1, buf ^ 1);
#pragma unroll
        for (int k = 0; k < B_BK; ++k) {
            float av[B_TM], bv8[8];
            unpack8(*reinterpret_cast<const uint4*>(&sA[buf][k][r0]), av);
            uint2 pb = *reinterpret_cast<const uint2*>(&sB[buf][k][c0]);
            unpack8(make_uint4(pb.x, pb.y, 0, 0), bv8);
#pragma unroll
            for (int i = 0; i < B_TM; ++i)
#pragma unroll
                for (int j = 0; j < B_TN; ++j) acc[i][j] += av[i] * bv8[j];
        }
        __syncthreads();
    }

#pragma unroll
    for (int i = 0; i < B_TM; ++i) {
        const int gm = m0 + r0 + i;
        const int gn = n0 + c0;
        if (gm < M) {
            if (gn + 4 <= N && vec_ok) {
                hip_bfloat16 tmp[4] = {hip_bfloat16(acc[i][0]),
                                       hip_bfloat16(acc[i][1]),
                                       hip_bfloat16(acc[i][2]),
                                       hip_bfloat16(acc[i][3])};
                *reinterpret_cast<uint2*>(C + (size_t)gm * N + gn) =
                    *reinterpret_cast<const uint2*>(tmp);
            } else {
#pragma unroll
                for (int j = 0; j < B_TN; ++j)
                    if (gn + j < N)
                        C[(size_t)gm * N + gn + j] = hip_bfloat16(acc[i][j]);
            }
        }
    }
}

// ---------------------------------------------------------------------------
// C — 128x128 tile, 8x8, v_dot2_f32_bf16 (A natural, B transposed in LDS)
// ---------------------------------------------------------------------------
#define C_BM 128
#define C_BN 128
#define C_BK 32
#define C_TM 8
#define C_TN 8
#define C_THREADS 256
#define C_PAD 2

__global__ __launch_bounds__(C_THREADS) void gemm_c_kernel(
    const hip_bfloat16* __restrict__ A, const hip_bfloat16* __restrict__ B,
    hip_bfloat16* __restrict__ C, int M, int N, int K, int vec_ok) {
    __shared__ hip_bfloat16 sA[2][C_BM][C_BK + C_PAD];   // [m][k]
    __shared__ hip_bfloat16 sB[2][C_BN][C_BK + C_PAD];   // [n][k]

    const int tid = threadIdx.x;
    const int tx = tid % 16, ty = tid / 16;
    const int r0 = ty * C_TM;
    const int c0 = tx * C_TN;
    const int m0 = blockIdx.y * C_BM;
    const int n0 = blockIdx.x * C_BN;

    float acc[C_TM][C_TN];
#pragma unroll
    for (int i = 0; i < C_TM; ++i)
#pragma unroll
        for (int j = 0; j < C_TN; ++j) acc[i][j] = 0.0f;

    const int ntiles = (K + C_BK - 1) / C_BK;

    auto load = [&](int t, int buf) {
        // A: [M][K] -> [m][k] (natural, coalesced)
        {
            const int m = tid & (C_BM - 1);
            const int kc = (tid >> 7) * 16;
            const int gm = m0 + m, gk = t * C_BK + kc;
            float tmp[16];
            if (gm < M && gk + 16 <= K && vec_ok) {
                const uint4* src =
                    reinterpret_cast<const uint4*>(A + (size_t)gm * K + gk);
                unpack8(src[0], tmp);
                unpack8(src[1], tmp + 8);
            } else {
#pragma unroll
                for (int i = 0; i < 16; ++i)
                    tmp[i] = (gm < M && gk + i < K)
                                 ? float(A[(size_t)gm * K + gk + i])
                                 : 0.0f;
            }
#pragma unroll
            for (int i = 0; i < 16; ++i)
                sA[buf][m][kc + i] = hip_bfloat16(tmp[i]);
        }
        // B: [K][N] -> [n][k] (transposed)
        {
            const int idx = tid * 16;
            const int k = idx / C_BN, n = idx % C_BN;
            const int gk = t * C_BK + k, gn = n0 + n;
            float tmp[16];
            if (gk < K && gn + 16 <= N && vec_ok) {
                const uint4* src =
                    reinterpret_cast<const uint4*>(B + (size_t)gk * N + gn);
                unpack8(src[0], tmp);
                unpack8(src[1], tmp + 8);
            } else {
#pragma unroll
                for (int i = 0; i < 16; ++i)
                    tmp[i] = (gk < K && gn + i < N)
                                 ? float(B[(size_t)gk * N + gn + i])
                                 : 0.0f;
            }
#pragma unroll
            for (int i = 0; i < 16; ++i)
                sB[buf][n + i][k] = hip_bfloat16(tmp[i]);
        }
    };

    load(0, 0);
    __syncthreads();

    for (int t = 0; t < ntiles; ++t) {
        const int buf = t & 1;
        if (t + 1 < ntiles) load(t + 1, buf ^ 1);
#pragma unroll
        for (int k = 0; k < C_BK; k += 2) {
            v2s av[C_TM], bv[C_TN];
#pragma unroll
            for (int i = 0; i < C_TM; ++i)
                av[i] = *reinterpret_cast<const v2s*>(&sA[buf][r0 + i][k]);
#pragma unroll
            for (int j = 0; j < C_TN; ++j)
                bv[j] = *reinterpret_cast<const v2s*>(&sB[buf][c0 + j][k]);
#pragma unroll
            for (int i = 0; i < C_TM; ++i)
#pragma unroll
                for (int j = 0; j < C_TN; ++j)
                    acc[i][j] = dot2_bf16(av[i], bv[j], acc[i][j]);
        }
        __syncthreads();
    }

#pragma unroll
    for (int i = 0; i < C_TM; ++i) {
        const int gm = m0 + r0 + i;
        const int gn = n0 + c0;
        if (gm < M) {
            if (gn + 8 <= N && vec_ok)
                store8(C + (size_t)gm * N + gn, &acc[i][0]);
            else
#pragma unroll
                for (int j = 0; j < C_TN; ++j)
                    if (gn + j < N)
                        C[(size_t)gm * N + gn + j] = hip_bfloat16(acc[i][j]);
        }
    }
}

// ---------------------------------------------------------------------------
// D — variant C + split-K: each block owns K/splits and writes fp32 partials,
// then a bounded reduce kernel sums them (deterministic order).
// ---------------------------------------------------------------------------
__global__ __launch_bounds__(C_THREADS) void gemm_d_kernel(
    const hip_bfloat16* __restrict__ A, const hip_bfloat16* __restrict__ B,
    float* __restrict__ C, int M, int N, int K, int vec_ok, int splits) {
    __shared__ hip_bfloat16 sA[2][C_BM][C_BK + C_PAD];
    __shared__ hip_bfloat16 sB[2][C_BN][C_BK + C_PAD];

    const int tid = threadIdx.x;
    const int tx = tid % 16, ty = tid / 16;
    const int r0 = ty * C_TM;
    const int c0 = tx * C_TN;
    const int m0 = blockIdx.y * C_BM;
    const int n0 = blockIdx.x * C_BN;
    const int split = blockIdx.z;

    // Balanced K range for this split, aligned down to C_BK.
    // Chunk rounded up to a C_BK multiple so every split starts 32-aligned
    // (uint4 loads) and the last split still covers the K tail.
    const int chunk = ((K + splits - 1) / splits + C_BK - 1) / C_BK * C_BK;
    const int k_lo = split * chunk;
    const int k_hi = min(K, k_lo + chunk);
    if (k_lo >= k_hi) return;

    float acc[C_TM][C_TN];
#pragma unroll
    for (int i = 0; i < C_TM; ++i)
#pragma unroll
        for (int j = 0; j < C_TN; ++j) acc[i][j] = 0.0f;

    const int ntiles = (k_hi - k_lo + C_BK - 1) / C_BK;

    auto load = [&](int t, int buf) {
        const int kbase = k_lo + t * C_BK;
        {
            const int m = tid & (C_BM - 1);
            const int kc = (tid >> 7) * 16;
            const int gm = m0 + m, gk = kbase + kc;
            float tmp[16];
            if (gm < M && gk + 16 <= k_hi && vec_ok) {
                const uint4* src =
                    reinterpret_cast<const uint4*>(A + (size_t)gm * K + gk);
                unpack8(src[0], tmp);
                unpack8(src[1], tmp + 8);
            } else {
#pragma unroll
                for (int i = 0; i < 16; ++i)
                    tmp[i] = (gm < M && gk + i < k_hi)
                                 ? float(A[(size_t)gm * K + gk + i])
                                 : 0.0f;
            }
#pragma unroll
            for (int i = 0; i < 16; ++i)
                sA[buf][m][kc + i] = hip_bfloat16(tmp[i]);
        }
        {
            const int idx = tid * 16;
            const int k = idx / C_BN, n = idx % C_BN;
            const int gk = kbase + k, gn = n0 + n;
            float tmp[16];
            if (gk < k_hi && gn + 16 <= N && vec_ok) {
                const uint4* src =
                    reinterpret_cast<const uint4*>(B + (size_t)gk * N + gn);
                unpack8(src[0], tmp);
                unpack8(src[1], tmp + 8);
            } else {
#pragma unroll
                for (int i = 0; i < 16; ++i)
                    tmp[i] = (gk < k_hi && gn + i < N)
                                 ? float(B[(size_t)gk * N + gn + i])
                                 : 0.0f;
            }
#pragma unroll
            for (int i = 0; i < 16; ++i)
                sB[buf][n + i][k] = hip_bfloat16(tmp[i]);
        }
    };

    load(0, 0);
    __syncthreads();

    for (int t = 0; t < ntiles; ++t) {
        const int buf = t & 1;
        if (t + 1 < ntiles) load(t + 1, buf ^ 1);
#pragma unroll
        for (int k = 0; k < C_BK; k += 2) {
            v2s av[C_TM], bv[C_TN];
#pragma unroll
            for (int i = 0; i < C_TM; ++i)
                av[i] = *reinterpret_cast<const v2s*>(&sA[buf][r0 + i][k]);
#pragma unroll
            for (int j = 0; j < C_TN; ++j)
                bv[j] = *reinterpret_cast<const v2s*>(&sB[buf][c0 + j][k]);
#pragma unroll
            for (int i = 0; i < C_TM; ++i)
#pragma unroll
                for (int j = 0; j < C_TN; ++j)
                    acc[i][j] = dot2_bf16(av[i], bv[j], acc[i][j]);
        }
        __syncthreads();
    }

    float* dst = C + ((size_t)split * M + (size_t)m0) * N + n0;
#pragma unroll
    for (int i = 0; i < C_TM; ++i) {
        const int gm = m0 + r0 + i;
        if (gm >= M) continue;
        float* row = dst + (size_t)(r0 + i) * N + c0;
#pragma unroll
        for (int j = 0; j < C_TN; ++j)
            if (n0 + c0 + j < N) row[j] = acc[i][j];
    }
}

__global__ void split_reduce_kernel(const float* __restrict__ parts,
                                    hip_bfloat16* __restrict__ out, int M, int N,
                                    int splits) {
    const size_t idx = (size_t)blockIdx.x * blockDim.x + threadIdx.x;
    if (idx >= (size_t)M * N) return;
    float s = 0.0f;
    for (int p = 0; p < splits; ++p) s += parts[(size_t)p * M * N + idx];
    out[idx] = hip_bfloat16(s);
}



enum Variant { V_REF, V_A, V_B, V_C, V_D2, V_D4 };

static int variant_splits(Variant v) {
    return v == V_D2 ? 2 : v == V_D4 ? 4 : 0;
}

static void launch(Variant v, const hip_bfloat16* A, const hip_bfloat16* B,
                   hip_bfloat16* C, int M, int N, int K, int vec_ok,
                   hipStream_t s, float* parts = nullptr) {
    switch (v) {
        case V_REF: {
            dim3 block(16, 8);
            dim3 grid((N + R_BN - 1) / R_BN, (M + R_BM - 1) / R_BM);
            gemm_ref_kernel<<<grid, block, 0, s>>>(A, B, C, M, N, K);
            break;
        }
        case V_A: {
            dim3 grid((N + A_BN - 1) / A_BN, (M + A_BM - 1) / A_BM);
            gemm_a_kernel<<<grid, A_THREADS, 0, s>>>(A, B, C, M, N, K, vec_ok);
            break;
        }
        case V_B: {
            dim3 grid((N + B_BN - 1) / B_BN, (M + B_BM - 1) / B_BM);
            gemm_b_kernel<<<grid, B_THREADS, 0, s>>>(A, B, C, M, N, K, vec_ok);
            break;
        }
        case V_C: {
            dim3 grid((N + C_BN - 1) / C_BN, (M + C_BM - 1) / C_BM);
            gemm_c_kernel<<<grid, C_THREADS, 0, s>>>(A, B, C, M, N, K, vec_ok);
            break;
        }
        case V_D2:
        case V_D4: {
            const int splits = variant_splits(v);
            dim3 grid((N + C_BN - 1) / C_BN, (M + C_BM - 1) / C_BM, splits);
            gemm_d_kernel<<<grid, C_THREADS, 0, s>>>(A, B, parts, M, N, K,
                                                     vec_ok, splits);
            const int total = M * N;
            split_reduce_kernel<<<(total + 255) / 256, 256, 0, s>>>(parts, C, M,
                                                                   N, splits);
            break;
        }
    }
    HIP_CHECK(hipGetLastError());
}

static const char* variant_name(Variant v) {
    switch (v) {
        case V_REF: return "ref 32x64 4x4";
        case V_A: return "A 128x128 8x8";
        case V_B: return "B 128x64 8x4";
        case V_C: return "C 128x128 8x8 dot2";
        case V_D2: return "D 128x128 dot2 splitK2";
        case V_D4: return "D 128x128 dot2 splitK4";
    }
    return "?";
}

int main() {
    probe_banner("SIMT bf16 GEMM variants (M = 127 bands)");

    hipStream_t s;
    HIP_CHECK(hipStreamCreate(&s));

    const Variant all[] = {V_REF, V_A, V_B, V_C, V_D2, V_D4};
    float* parts = nullptr;
    HIP_CHECK(hipMalloc(&parts, (size_t)4 * 508 * 12288 * sizeof(float)));

    std::printf("## Correctness (cosine vs CPU fp32 reference, m=127 n=200 k=100)\n\n");
    std::printf("| variant | cosine |\n|---|---|\n");
    {
        const int M = 127, N = 200, K = 100;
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
        for (Variant v : all) {
            HIP_CHECK(hipMemset(dC, 0, (size_t)M * N * 2));
            launch(v, dA, dB, dC, M, N, K, /*vec_ok=*/0, s, parts);
            HIP_CHECK(hipStreamSynchronize(s));
            const double cos = cosine_bf16_vs_f32(dC, ref.data(), (size_t)M * N);
            std::printf("| %s | %.6f |\n", variant_name(v), cos);
        }
        HIP_CHECK(hipFree(dA));
        HIP_CHECK(hipFree(dB));
        HIP_CHECK(hipFree(dC));
    }
    std::printf("\n");

    // Production banded shapes (M = GEMM_BAND_ROWS = 127, full weights).
    struct Shape {
        const char* label;
        int m, n, k;
    } shapes[] = {
        {"qkv / proj (4096x4096)", 127, 4096, 4096},
        {"mlp gate/up (12288x4096)", 127, 12288, 4096},
        {"mlp down (4096x12288)", 127, 4096, 12288},
    };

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
        std::printf("## %s - M=%d N=%d K=%d\n\n", sh.label, sh.m, sh.n, sh.k);
        std::printf("| variant | ms/band | TF/s |\n|---|---|---|\n");
        for (Variant v : all) {
            const double ms = time_launch_ms(
                [&] { launch(v, dA, dB, dC, sh.m, sh.n, sh.k, 1, s, parts); }, 2,
                10, s);
            std::printf("| %s | %.3f | %.2f |\n", variant_name(v), ms,
                        flops / ms / 1e9);
        }
        std::printf("\n");
        HIP_CHECK(hipFree(dA));
        HIP_CHECK(hipFree(dB));
        HIP_CHECK(hipFree(dC));
    }

    // Parallelism diagnostic: same kernel, more rows.
    std::printf("## Parallelism diagnostic - N=4096 K=4096, M = 127 / 254 / 508\n\n");
    std::printf("| variant | M=127 | M=254 | M=508 |\n|---|---|---|---|\n");
    {
        const int N = 4096, K = 4096;
        std::vector<hip_bfloat16> hB((size_t)K * N);
        fill_bf16(hB.data(), hB.size(), 2);
        hip_bfloat16 *dB, *dC;
        HIP_CHECK(hipMalloc(&dB, hB.size() * 2));
        HIP_CHECK(hipMemcpy(dB, hB.data(), hB.size() * 2,
                            hipMemcpyHostToDevice));
        HIP_CHECK(hipMalloc(&dC, (size_t)508 * N * 2));
        for (Variant v : all) {
            std::printf("| %s |", variant_name(v));
            for (int M : {127, 254, 508}) {
                std::vector<hip_bfloat16> hA((size_t)M * K);
                fill_bf16(hA.data(), hA.size(), 1);
                hip_bfloat16* dA;
                HIP_CHECK(hipMalloc(&dA, hA.size() * 2));
                HIP_CHECK(hipMemcpy(dA, hA.data(), hA.size() * 2,
                                    hipMemcpyHostToDevice));
                const double flops = 2.0 * M * N * K;
                const double ms = time_launch_ms(
                    [&] { launch(v, dA, dB, dC, M, N, K, 1, s, parts); }, 2, 10,
                    s);
                std::printf(" %.2f TF/s (%.2f ms) |", flops / ms / 1e9, ms);
                HIP_CHECK(hipFree(dA));
            }
            std::printf("\n");
        }
        HIP_CHECK(hipFree(dB));
        HIP_CHECK(hipFree(dC));
    }
    std::printf("\n");

    std::printf("## Per-step GEMM projection (32 blocks x 32 bands)\n\n");
    std::printf("| variant | attn 4 GEMMs | mlp 3 GEMMs | total | vs today (7.30 s) |\n");
    std::printf("|---|---|---|---|---|\n");
    {
        const int M = 127;
        std::vector<hip_bfloat16> hA((size_t)M * 12288), hB((size_t)4096 * 4096),
            hB2((size_t)4096 * 12288);
        fill_bf16(hA.data(), hA.size(), 1);
        fill_bf16(hB.data(), hB.size(), 2);
        fill_bf16(hB2.data(), hB2.size(), 3);
        hip_bfloat16 *dA, *dB, *dB2, *dC;
        HIP_CHECK(hipMalloc(&dA, hA.size() * 2));
        HIP_CHECK(hipMalloc(&dB, hB.size() * 2));
        HIP_CHECK(hipMalloc(&dB2, hB2.size() * 2));
        HIP_CHECK(hipMalloc(&dC, (size_t)M * 12288 * 2));
        HIP_CHECK(hipMemcpy(dA, hA.data(), hA.size() * 2, hipMemcpyHostToDevice));
        HIP_CHECK(hipMemcpy(dB, hB.data(), hB.size() * 2, hipMemcpyHostToDevice));
        HIP_CHECK(hipMemcpy(dB2, hB2.data(), hB2.size() * 2,
                            hipMemcpyHostToDevice));
        for (Variant v : all) {
            const double t_qkv = time_launch_ms(
                [&] { launch(v, dA, dB, dC, M, 4096, 4096, 1, s, parts); }, 2, 10,
                s);
            const double t_up = time_launch_ms(
                [&] { launch(v, dA, dB2, dC, M, 12288, 4096, 1, s, parts); }, 2,
                10, s);
            const double t_down = time_launch_ms(
                [&] { launch(v, dA, dB2, dC, M, 4096, 12288, 1, s, parts); }, 2,
                10, s);
            const double attn_s = 4 * t_qkv * 32 * 32 / 1000.0;
            const double mlp_s = (2 * t_up + t_down) * 32 * 32 / 1000.0;
            std::printf("| %s | %.2f s | %.2f s | %.2f s | %.2fx |\n",
                        variant_name(v), attn_s, mlp_s, attn_s + mlp_s,
                        (attn_s + mlp_s) / 7.30);
        }
        HIP_CHECK(hipFree(dA));
        HIP_CHECK(hipFree(dB));
        HIP_CHECK(hipFree(dB2));
        HIP_CHECK(hipFree(dC));
    }

    HIP_CHECK(hipFree(parts));
    HIP_CHECK(hipStreamDestroy(s));
    return 0;
}
