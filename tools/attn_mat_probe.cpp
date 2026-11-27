// attn_mat_probe.cpp — materialised-attention probe (RDNA4, gfx1201).
//
// Question: can one attention band run as
//   [strided-batched QK GEMM] -> [in-place softmax S->P] -> [strided-batched
//   PV GEMM] at hipBLASLt's GEMM rate, instead of the flash kernel's two-pass
//   WMMA (1.5x useful FLOPs at ~11 TF/s MMA)?
//
// The library shapes are new for this stack: batched over 32 heads with
// head-interleaved operands (Q/K/V live in (T, heads*128) row-major):
//   QK: (rows x 128) . (128 x W)^T-ish per head, rows <= 127, W <= 4016
//   PV: (rows x W) . (W x 128) per head
// Two QK mappings are probed: (A) TRANSA=T reading K directly, and (B) both
// operands opN against a per-block pre-transposed K^T buffer, plus the
// in-place softmax kernel and the K-transpose kernel that variant B needs.
//
// Offline tool: never part of `cargo build` or the test suite.
// Every launch covers one band (<= 127 query rows).
//
// Build (repo root):
//   hipcc -O3 --offload-arch=gfx1201 -o /tmp/attn_mat_probe \
//       tools/attn_mat_probe.cpp -lhipblaslt -lamdhip64
// Run:
//   /tmp/attn_mat_probe

#include <hipblaslt/hipblaslt.h>

#include "probe_common.h"

#include <cmath>
#include <cstdio>
#include <cstdint>
#include <vector>

#define LT_CHECK(call)                                                         \
    do {                                                                       \
        hipblasStatus_t st__ = (call);                                         \
        if (st__ != HIPBLAS_STATUS_SUCCESS) {                                  \
            std::fprintf(stderr, "hipblaslt failure %s:%d: status=%d\n",       \
                         __FILE__, __LINE__, (int)st__);                       \
            std::exit(1);                                                      \
        }                                                                      \
    } while (0)

// ---------------------------------------------------------------------------
// Geometry
// ---------------------------------------------------------------------------
static const int HEADS = 32;
static const int HDIM = 128;
static const int HID = HEADS * HDIM;  // 4096
static const int T_SMALL = 256;
static const int T_PROD = 4016;
static const int BAND = 127;
static const int BQ = 64;  // query tile rows (attn.rs ATTN_BQ)
static const float SCALE_LOG2E =
    0.08838834764831845f * 1.4426950408889634f;  // rsqrt(128) * log2(e)

// ---------------------------------------------------------------------------
// Tile plan (compact port of kokorin-backend::attn::build_attn_tiles)
// ---------------------------------------------------------------------------
struct TileRange {
    int u_hi;
    int q_start;
    int q_rows;
    int mode;  // 0 image (dense [0,u_hi)), 1 text (prefix [0,row+1)), 2 full
};

struct BandPlan {
    int start_row;
    int rows;
    std::vector<TileRange> tiles;
    int width;  // max key bound over the band's tiles (the S/P column count)
};

static bool ids_contiguous(const std::vector<int>& ids) {
    std::vector<int> seen;
    int prev = -1;
    bool have_prev = false;
    for (int id : ids) {
        if (id < 0) continue;
        if (!have_prev || id != prev) {
            if (std::find(seen.begin(), seen.end(), id) != seen.end())
                return false;
            seen.push_back(id);
            prev = id;
            have_prev = true;
        }
    }
    return true;
}

static std::vector<BandPlan> build_plan(const std::vector<int>& ids) {
    const int n = (int)ids.size();
    const bool fallback = !ids_contiguous(ids);
    std::vector<BandPlan> bands;
    int band_start = 0;
    while (band_start < n) {
        const int band_len = std::min(BAND, n - band_start);
        BandPlan bp;
        bp.start_row = band_start;
        bp.rows = band_len;
        int o = 0;
        while (o < band_len) {
            const int qs = band_start + o;
            const int id = ids[qs];
            int rows = std::min(BQ, band_len - o);
            if (!fallback && rows > 1) {
                while (rows > 1) {
                    const int last = ids[qs + rows - 1];
                    const bool ok = id < 0 ? last < 0 : last == id;
                    if (ok) break;
                    --rows;
                }
            }
            TileRange t;
            if (fallback) {
                t.mode = 2;
                t.u_hi = qs;
            } else if (id < 0) {
                t.mode = 1;
                t.u_hi = qs;
            } else {
                t.mode = 0;
                int e = qs + 1;
                while (e < n && ids[e] == id) ++e;
                t.u_hi = e;
            }
            t.q_start = qs;
            t.q_rows = rows;
            bp.tiles.push_back(t);
            o += rows;
        }
        bp.width = 0;
        for (const TileRange& t : bp.tiles) {
            int hi = t.mode == 1 ? t.q_start + t.q_rows
                    : t.mode == 0 ? t.u_hi
                                  : n;
            bp.width = std::max(bp.width, hi);
        }
        bands.push_back(bp);
        band_start += band_len;
    }
    return bands;
}

// ---------------------------------------------------------------------------
// Device kernels (ship candidates for the kokorin_hip.cpp shim)
// ---------------------------------------------------------------------------

// In-place band softmax: S[h][i][j] (bf16, row length `width`) -> P, using the
// band's AttnTileRange slice for the allowed-key bound of each query row.
// One warp per (head, query row); 8 warps per workgroup.
__global__ void attn_softmax_inplace_kernel(
    hip_bfloat16* __restrict__ s,
    const int* __restrict__ image_ids,
    const unsigned char* __restrict__ key_valid,
    const TileRange* __restrict__ tiles,
    int num_tiles,
    int rows,
    int width,
    int q0,
    float scale_log2e)
{
    const int h = blockIdx.x;
    const int r = blockIdx.y * blockDim.y + threadIdx.y;
    if (r >= rows) return;
    const int lane = threadIdx.x;
    const int row_abs = q0 + r;

    const TileRange* tr = nullptr;
    for (int t = 0; t < num_tiles; ++t) {
        if (row_abs >= tiles[t].q_start &&
            row_abs < tiles[t].q_start + tiles[t].q_rows) {
            tr = &tiles[t];
            break;
        }
    }
    if (!tr) return;  // host guarantees coverage; stay inert otherwise

    // Dense fast path: mode 0/1 with no key-valid holes => allowed = j < hi.
    int hi;
    bool dense;
    if (tr->mode == 0) {
        hi = tr->u_hi;
        dense = key_valid == nullptr;
    } else if (tr->mode == 1) {
        hi = row_abs + 1;  // dense [0, q_start) + causal triangle
        dense = key_valid == nullptr;
    } else {
        hi = width;
        dense = false;
    }

    auto allowed = [&](int j) -> bool {
        if (key_valid && key_valid[j] == 0) return false;
        if (tr->mode == 1) return j <= row_abs;
        if (tr->mode == 2) {
            const int qid = image_ids ? image_ids[row_abs] : -1;
            return j <= row_abs ||
                   (qid >= 0 && image_ids && image_ids[j] == qid);
        }
        return true;
    };

    hip_bfloat16* row = s + ((size_t)h * rows + r) * width;

    // Stats pass: per-lane online (m, l), one warp combine at the end.
    float m = -INFINITY, l = 0.0f;
    if (dense) {
        for (int j = lane; j < hi; j += 32) {
            const float x = float(row[j]) * scale_log2e;
            const float mn = fmaxf(m, x);
            l = l * exp2f(m - mn) + exp2f(x - mn);
            m = mn;
        }
    } else {
        for (int j = lane; j < hi; j += 32) {
            if (!allowed(j)) continue;
            const float x = float(row[j]) * scale_log2e;
            const float mn = fmaxf(m, x);
            l = l * exp2f(m - mn) + exp2f(x - mn);
            m = mn;
        }
    }
    // AMD __shfl_*_sync takes a 64-bit mask (wave32 uses the low half).
    const unsigned long long mask = 0xffffffffffffffffull;
    #pragma unroll
    for (int off = 1; off < 32; off <<= 1) {
        const float mo = __shfl_xor_sync(mask, m, off);
        const float lo = __shfl_xor_sync(mask, l, off);
        const float mm = fmaxf(m, mo);
        l = (m == -INFINITY ? 0.0f : l * exp2f(m - mm)) +
            (mo == -INFINITY ? 0.0f : lo * exp2f(mo - mm));
        m = mm;
    }

    // Write pass: P = exp2(S*scale - m) / l, zero outside the allowed range.
    const float il = (l > 0.0f) ? 1.0f / l : 0.0f;
    if (dense) {
        for (int j = lane; j < width; j += 32) {
            float p = 0.0f;
            if (j < hi && l > 0.0f) p = exp2f(float(row[j]) * scale_log2e - m) * il;
            row[j] = hip_bfloat16(p);
        }
    } else {
        for (int j = lane; j < width; j += 32) {
            float p = 0.0f;
            if (j < hi && allowed(j) && l > 0.0f)
                p = exp2f(float(row[j]) * scale_log2e - m) * il;
            row[j] = hip_bfloat16(p);
        }
    }
}

// K^T staging for QK variant B: (T, heads, 128) -> (heads, 128, T), tiled
// through LDS so both the coalesced read (along d) and the coalesced write
// (along t) stay vector-friendly. One 32-row tile per workgroup.
__global__ void transpose_kt_kernel(
    const hip_bfloat16* __restrict__ k,
    hip_bfloat16* __restrict__ kt,
    int T)
{
    __shared__ hip_bfloat16 tile[32][132];
    const int h = blockIdx.x;
    const int t0 = blockIdx.y * 32;
    const int tid = threadIdx.x;  // 256
    const int t = tid >> 3;
    const int d0 = (tid & 7) * 16;
    {
        const int row = t0 + t;
        if (row < T) {
            const uint4* src = reinterpret_cast<const uint4*>(
                k + (size_t)row * HID + h * HDIM + d0);
            *reinterpret_cast<uint4*>(&tile[t][d0]) = src[0];
            *reinterpret_cast<uint4*>(&tile[t][d0 + 8]) = src[1];
        } else {
            const uint4 z = make_uint4(0, 0, 0, 0);
            *reinterpret_cast<uint4*>(&tile[t][d0]) = z;
            *reinterpret_cast<uint4*>(&tile[t][d0 + 8]) = z;
        }
    }
    __syncthreads();
    const int tt = tid & 31;
    const int d_base = tid >> 5;  // 8 groups x 16 passes cover all 128 d
    hip_bfloat16* dst_base = kt + (size_t)h * HDIM * T + d_base * T + t0;
    #pragma unroll
    for (int c = 0; c < 16; ++c) {
        const int d = d_base + c * 8;
        if (t0 + tt < T) dst_base[(size_t)c * 8 * T + tt] = tile[tt][d];
    }
}

// ---------------------------------------------------------------------------
// hipBLASLt strided-batched helper (column-major view; the row-major trick of
// hipblaslt_probe.cpp generalised with per-operand ld / batch stride).
// ---------------------------------------------------------------------------
struct CmLayout {
    int rows, cols;
    int64_t ld, stride;
};

struct BatchedGemm {
    bool trans_a = false, trans_b = false;
    CmLayout a{}, b{}, c{};
    int batch = 1;
    hipblasLtMatmulDesc_t desc = nullptr;
    hipblasLtMatrixLayout_t la = nullptr, lb = nullptr, lc = nullptr;
    hipblasLtMatmulAlgo_t algo{};
    size_t ws = 0;
    int algos = 0;
    bool ok = false;
};

static void bg_destroy(BatchedGemm& g) {
    if (g.la) (void)hipblasLtMatrixLayoutDestroy(g.la);
    if (g.lb) (void)hipblasLtMatrixLayoutDestroy(g.lb);
    if (g.lc) (void)hipblasLtMatrixLayoutDestroy(g.lc);
    if (g.desc) (void)hipblasLtMatmulDescDestroy(g.desc);
    g.la = g.lb = g.lc = nullptr;
    g.desc = nullptr;
}

static bool bg_prepare(hipblasLtHandle_t handle, BatchedGemm& g, size_t ws_cap) {
    hipblasOperation_t opa = g.trans_a ? HIPBLAS_OP_T : HIPBLAS_OP_N;
    hipblasOperation_t opb = g.trans_b ? HIPBLAS_OP_T : HIPBLAS_OP_N;
    int32_t batch32 = g.batch;
    bool ok =
        hipblasLtMatmulDescCreate(&g.desc, HIPBLAS_COMPUTE_32F, HIP_R_32F) ==
            HIPBLAS_STATUS_SUCCESS &&
        hipblasLtMatmulDescSetAttribute(g.desc, HIPBLASLT_MATMUL_DESC_TRANSA,
                                        &opa, sizeof(opa)) ==
            HIPBLAS_STATUS_SUCCESS &&
        hipblasLtMatmulDescSetAttribute(g.desc, HIPBLASLT_MATMUL_DESC_TRANSB,
                                        &opb, sizeof(opb)) ==
            HIPBLAS_STATUS_SUCCESS &&
        hipblasLtMatrixLayoutCreate(&g.la, HIP_R_16BF, g.a.rows, g.a.cols,
                                    g.a.ld) == HIPBLAS_STATUS_SUCCESS &&
        hipblasLtMatrixLayoutCreate(&g.lb, HIP_R_16BF, g.b.rows, g.b.cols,
                                    g.b.ld) == HIPBLAS_STATUS_SUCCESS &&
        hipblasLtMatrixLayoutCreate(&g.lc, HIP_R_16BF, g.c.rows, g.c.cols,
                                    g.c.ld) == HIPBLAS_STATUS_SUCCESS &&
        hipblasLtMatrixLayoutSetAttribute(g.la,
                                          HIPBLASLT_MATRIX_LAYOUT_BATCH_COUNT,
                                          &batch32, sizeof(batch32)) ==
            HIPBLAS_STATUS_SUCCESS &&
        hipblasLtMatrixLayoutSetAttribute(g.lb,
                                          HIPBLASLT_MATRIX_LAYOUT_BATCH_COUNT,
                                          &batch32, sizeof(batch32)) ==
            HIPBLAS_STATUS_SUCCESS &&
        hipblasLtMatrixLayoutSetAttribute(g.lc,
                                          HIPBLASLT_MATRIX_LAYOUT_BATCH_COUNT,
                                          &batch32, sizeof(batch32)) ==
            HIPBLAS_STATUS_SUCCESS &&
        hipblasLtMatrixLayoutSetAttribute(
            g.la, HIPBLASLT_MATRIX_LAYOUT_STRIDED_BATCH_OFFSET, &g.a.stride,
            sizeof(g.a.stride)) == HIPBLAS_STATUS_SUCCESS &&
        hipblasLtMatrixLayoutSetAttribute(
            g.lb, HIPBLASLT_MATRIX_LAYOUT_STRIDED_BATCH_OFFSET, &g.b.stride,
            sizeof(g.b.stride)) == HIPBLAS_STATUS_SUCCESS &&
        hipblasLtMatrixLayoutSetAttribute(
            g.lc, HIPBLASLT_MATRIX_LAYOUT_STRIDED_BATCH_OFFSET, &g.c.stride,
            sizeof(g.c.stride)) == HIPBLAS_STATUS_SUCCESS;
    if (ok) {
        hipblasLtMatmulPreference_t pref = nullptr;
        ok = hipblasLtMatmulPreferenceCreate(&pref) ==
                 HIPBLAS_STATUS_SUCCESS &&
             hipblasLtMatmulPreferenceSetAttribute(
                 pref, HIPBLASLT_MATMUL_PREF_MAX_WORKSPACE_BYTES, &ws_cap,
                 sizeof(ws_cap)) == HIPBLAS_STATUS_SUCCESS;
        if (ok) {
            constexpr int kReq = 8;
            hipblasLtMatmulHeuristicResult_t heur[kReq];
            int returned = 0;
            const hipblasStatus_t st = hipblasLtMatmulAlgoGetHeuristic(
                handle, g.desc, g.la, g.lb, g.lc, g.lc, pref, kReq, heur,
                &returned);
            g.algos = returned;
            ok = st == HIPBLAS_STATUS_SUCCESS && returned > 0;
            if (ok) {
                g.algo = heur[0].algo;
                g.ws = heur[0].workspaceSize;
            }
        }
        if (pref) (void)hipblasLtMatmulPreferenceDestroy(pref);
    }
    g.ok = ok;
    return ok;
}

static bool bg_run(hipblasLtHandle_t handle, const BatchedGemm& g,
                   const void* A, const void* B, void* C, void* ws,
                   hipStream_t stream) {
    const float alpha = 1.0f, beta = 0.0f;
    return hipblasLtMatmul(handle, g.desc, &alpha, A, g.la, B, g.lb, &beta, C,
                           g.lc, C, g.lc, &g.algo, ws, g.ws,
                           stream) == HIPBLAS_STATUS_SUCCESS;
}

// The three attention mappings, all C_cm = op(A1) x B1 (opB always N):
//   QK-A: A1 = K   cm(128 x W, ld=HID, stride 128), opA=T   -> (W x 128)
//   QK-B: A1 = Kt  cm(W x 128, ld=W,  stride 128W), opA=N
//         B1 = Q   cm(128 x rows, ld=HID, stride 128)
//         C  = S   cm(W x rows, ld=W, stride rows*W)
//   PV:   A1 = V   cm(128 x W, ld=HID, stride 128), opA=N
//         B1 = S/P cm(W x rows, ld=W, stride rows*W), opA=N on B
//         C  = O   cm(128 x rows, ld=HID, stride 128)
static BatchedGemm make_qk_a(int rows, int W) {
    BatchedGemm g;
    g.trans_a = true;
    g.a = {HDIM, W, HID, HDIM};
    g.b = {HDIM, rows, HID, HDIM};
    g.c = {W, rows, W, (int64_t)rows * W};
    g.batch = HEADS;
    return g;
}
static BatchedGemm make_qk_b(int rows, int W, int T_full) {
    BatchedGemm g;
    // Kt lives as (heads, 128, T_full) regardless of the band's W: the
    // col-major view is a (W x 128) submatrix with the buffer's own ld/stride.
    g.a = {W, HDIM, T_full, (int64_t)HDIM * T_full};
    g.b = {HDIM, rows, HID, HDIM};
    g.c = {W, rows, W, (int64_t)rows * W};
    g.batch = HEADS;
    return g;
}
static BatchedGemm make_pv(int rows, int W) {
    BatchedGemm g;
    g.a = {HDIM, W, HID, HDIM};
    g.b = {W, rows, W, (int64_t)rows * W};
    g.c = {HDIM, rows, HID, HDIM};
    g.batch = HEADS;
    return g;
}

// ---------------------------------------------------------------------------
// CPU references
// ---------------------------------------------------------------------------
static bool cpu_allowed(const std::vector<int>& ids,
                        const std::vector<unsigned char>* kv, int i, int j) {
    if (kv && (*kv)[j] == 0) return false;
    if (i >= j) return true;
    return ids[i] >= 0 && ids[j] == ids[i];
}

// Full block-causal attention reference (the SIMT oracle's semantics), fp32
// accumulation over bf16-rounded inputs.
static void cpu_attention(const std::vector<hip_bfloat16>& q,
                          const std::vector<hip_bfloat16>& k,
                          const std::vector<hip_bfloat16>& v,
                          const std::vector<int>& ids,
                          const std::vector<unsigned char>* kv, int T,
                          std::vector<float>& out) {
    out.assign((size_t)T * HID, 0.0f);
    for (int i = 0; i < T; ++i) {
        for (int h = 0; h < HEADS; ++h) {
            double m = -1e300, l = 0.0;
            std::vector<double> p(T, 0.0);
            for (int j = 0; j < T; ++j) {
                if (!cpu_allowed(ids, kv, i, j)) continue;
                double dot = 0.0;
                for (int d = 0; d < HDIM; ++d)
                    dot += (double)float(q[(size_t)i * HID + h * HDIM + d]) *
                           (double)float(k[(size_t)j * HID + h * HDIM + d]);
                const double x = dot * 0.08838834764831845;
                if (x > m) {
                    const double c = (m == -1e300) ? 0.0 : std::exp(m - x);
                    for (double& e : p) e *= c;
                    l *= c;
                    m = x;
                }
                p[j] = std::exp(x - m);
                l += p[j];
            }
            if (l > 0.0) {
                for (int d = 0; d < HDIM; ++d) {
                    double acc = 0.0;
                    for (int j = 0; j < T; ++j)
                        if (p[j] != 0.0)
                            acc += p[j] *
                                   (double)float(v[(size_t)j * HID + h * HDIM + d]);
                    out[(size_t)i * HID + h * HDIM + d] =
                        (float)(acc / l);
                }
            }
        }
    }
}

struct Cmp {
    double max_abs = 0.0;
    double rel_l2 = 0.0;
    double cosine = 1.0;
};

static Cmp compare(const std::vector<hip_bfloat16>& got,
                   const std::vector<float>& want) {
    Cmp c;
    double dot = 0, ng = 0, nw = 0, sd = 0;
    size_t at = 0;
    for (size_t i = 0; i < got.size(); ++i) {
        const double g = (double)float(got[i]);
        const double w = want[i];
        const double d = g - w;
        if (std::fabs(d) > c.max_abs) { c.max_abs = std::fabs(d); at = i; }
        dot += g * w; ng += g * g; nw += w * w; sd += d * d;
    }
    c.rel_l2 = std::sqrt(sd / nw);
    c.cosine = dot / std::sqrt(ng * nw);
    std::printf("    max|d|=%.3e (row %zu) relL2=%.3e cosine=%.7f\n",
                c.max_abs, at / HID, c.rel_l2, c.cosine);
    return c;
}

// ---------------------------------------------------------------------------
// Probe driver
// ---------------------------------------------------------------------------
int main() {
    probe_banner("materialised attention probe (gfx1201)");
    hipblasLtHandle_t handle;
    LT_CHECK(hipblasLtCreate(&handle));
    const size_t ws_cap = 64u << 20;
    void* workspace = nullptr;
    HIP_CHECK(hipMalloc(&workspace, ws_cap));
    hipStream_t stream;
    HIP_CHECK(hipStreamCreate(&stream));

    // ------------------------------------------------------------------
    // Part 1 — parity at T=256 (all kernel branches), vs the CPU oracle.
    // ------------------------------------------------------------------
    std::printf("\n## Parity vs CPU block-causal reference (T=%d)\n\n",
                T_SMALL);
    {
        std::vector<hip_bfloat16> q((size_t)T_SMALL * HID),
            k((size_t)T_SMALL * HID), v((size_t)T_SMALL * HID);
        fill_bf16(q.data(), q.size(), 11);
        fill_bf16(k.data(), k.size(), 23);
        fill_bf16(v.data(), v.size(), 37);
        hip_bfloat16 *dq, *dk, *dv, *dout, *dout2, *dkt, *ds;
        HIP_CHECK(hipMalloc(&dq, q.size() * 2));
        HIP_CHECK(hipMalloc(&dk, k.size() * 2));
        HIP_CHECK(hipMalloc(&dv, v.size() * 2));
        HIP_CHECK(hipMalloc(&dout, q.size() * 2));
        HIP_CHECK(hipMalloc(&dout2, q.size() * 2));
        HIP_CHECK(hipMalloc(&dkt, q.size() * 2));
        HIP_CHECK(hipMalloc(&ds, (size_t)HEADS * BAND * T_SMALL * 2));
        HIP_CHECK(hipMemcpy(dq, q.data(), q.size() * 2, hipMemcpyHostToDevice));
        HIP_CHECK(hipMemcpy(dk, k.data(), k.size() * 2, hipMemcpyHostToDevice));
        HIP_CHECK(hipMemcpy(dv, v.data(), v.size() * 2, hipMemcpyHostToDevice));

        std::vector<int> prod_ids, causal_ids, noncontig_ids;
        for (int i = 0; i < 64; ++i) prod_ids.push_back(-1);
        for (int i = 64; i < T_SMALL; ++i) prod_ids.push_back(1);
        causal_ids.assign(T_SMALL, -1);
        for (int i = 0; i < 16; ++i) noncontig_ids.push_back(-1);
        for (int i = 0; i < 40; ++i) noncontig_ids.push_back(1);
        for (int i = 0; i < 40; ++i) noncontig_ids.push_back(2);
        for (int i = 96; i < T_SMALL; ++i) noncontig_ids.push_back(1);
        std::vector<unsigned char> key_valid(T_SMALL);
        for (int j = 0; j < T_SMALL; ++j) key_valid[j] = (j % 7 != 0) ? 1 : 0;

        struct Case { const char* name; std::vector<int> ids; bool holes; };
        Case cases[] = {
            {"prod", prod_ids, false},
            {"causal", causal_ids, false},
            {"noncontig+holes", noncontig_ids, true},
        };
        for (const Case& cs : cases) {
            std::printf("  case %s:\n", cs.name);
            std::vector<float> ref;
            cpu_attention(q, k, v, cs.ids,
                          cs.holes ? &key_valid : nullptr, T_SMALL, ref);

            auto bands = build_plan(cs.ids);
            int* d_ids = nullptr;
            unsigned char* d_kv = nullptr;
            HIP_CHECK(hipMalloc(&d_ids, cs.ids.size() * 4));
            HIP_CHECK(hipMemcpy(d_ids, cs.ids.data(), cs.ids.size() * 4,
                                hipMemcpyHostToDevice));
            if (cs.holes) {
                HIP_CHECK(hipMalloc(&d_kv, key_valid.size()));
                HIP_CHECK(hipMemcpy(d_kv, key_valid.data(), key_valid.size(),
                                    hipMemcpyHostToDevice));
            }

            // Variant A pipeline (TRANSA=T, K used directly).
            for (int variant = 0; variant < 2; ++variant) {
                if (variant == 1) {
                    // Variant B: stage Kt once, opN/opN QK.
                    dim3 kt_grid(HEADS, (T_SMALL + 31) / 32);
                    transpose_kt_kernel<<<kt_grid, 256, 0, stream>>>(dk, dkt,
                                                                     T_SMALL);
                }
                HIP_CHECK(hipMemsetAsync(dout, 0, q.size() * 2, stream));
                for (const BandPlan& bp : bands) {
                    TileRange* d_tiles;
                    HIP_CHECK(hipMalloc(&d_tiles,
                                        bp.tiles.size() * sizeof(TileRange)));
                    HIP_CHECK(hipMemcpy(d_tiles, bp.tiles.data(),
                                        bp.tiles.size() * sizeof(TileRange),
                                        hipMemcpyHostToDevice));
                    BatchedGemm qk = variant == 0
                                         ? make_qk_a(bp.rows, bp.width)
                                         : make_qk_b(bp.rows, bp.width, T_SMALL);
                    if (!bg_prepare(handle, qk, ws_cap)) {
                        std::printf("    QK variant %c: UNSUPPORTED\n",
                                    'A' + variant);
                        bg_destroy(qk);
                        hipFree(d_tiles);
                        continue;
                    }
                    const hip_bfloat16* qk_a =
                        variant == 0
                            ? dk
                            : dkt;
                    if (!bg_run(handle, qk, qk_a,
                                dq + (size_t)bp.start_row * HID, ds, workspace,
                                stream)) {
                        std::printf("    QK variant %c RUN FAILED\n",
                                    'A' + variant);
                    }
                    dim3 sm_grid(HEADS, (bp.rows + 7) / 8);
                    dim3 sm_block(32, 8);
                    attn_softmax_inplace_kernel<<<sm_grid, sm_block, 0,
                                                  stream>>>(
                        ds, d_ids, d_kv, d_tiles, (int)bp.tiles.size(),
                        bp.rows, bp.width, bp.start_row, SCALE_LOG2E);
                    BatchedGemm pv = make_pv(bp.rows, bp.width);
                    if (!bg_prepare(handle, pv, ws_cap) ||
                        !bg_run(handle, pv, dv, ds,
                                dout + (size_t)bp.start_row * HID, workspace,
                                stream)) {
                        std::printf("    PV variant %c FAILED\n", 'A' + variant);
                    }
                    bg_destroy(qk);
                    bg_destroy(pv);
                    hipFree(d_tiles);
                }
                HIP_CHECK(hipStreamSynchronize(stream));
                hipError_t err = hipGetLastError();
                if (err != hipSuccess) {
                    std::printf("    variant %c kernel error: %s\n",
                                'A' + variant, hipGetErrorString(err));
                    continue;
                }
                std::vector<hip_bfloat16> got(q.size());
                HIP_CHECK(hipMemcpy(got.data(), dout, q.size() * 2,
                                    hipMemcpyDeviceToHost));
                std::printf("  variant %c:\n", 'A' + variant);
                compare(got, ref);
            }
            hipFree(d_ids);
            if (d_kv) hipFree(d_kv);
        }

        hipFree(dq); hipFree(dk); hipFree(dv); hipFree(dout); hipFree(dout2);
        hipFree(dkt); hipFree(ds);
    }

    // ------------------------------------------------------------------
    // Part 2 — production timing (T=4016, 127-row bands, production mask).
    // ------------------------------------------------------------------
    std::printf("\n## Production timing (T=%d, heads %d, band %d)\n\n",
                T_PROD, HEADS, BAND);
    {
        std::vector<hip_bfloat16> q((size_t)T_PROD * HID),
            k((size_t)T_PROD * HID), v((size_t)T_PROD * HID);
        // Keep host fill cost low: fill one row, tile it (values only feed
        // timing kernels; parity was part 1).
        fill_bf16(q.data(), HID, 5);
        fill_bf16(k.data(), HID, 6);
        fill_bf16(v.data(), HID, 7);
        for (size_t i = HID; i < q.size(); i += HID) {
            std::memcpy(&q[i], q.data(), HID * 2);
            std::memcpy(&k[i], k.data(), HID * 2);
            std::memcpy(&v[i], v.data(), HID * 2);
        }
        hip_bfloat16 *dq, *dk, *dv, *dout, *dkt, *ds;
        HIP_CHECK(hipMalloc(&dq, q.size() * 2));
        HIP_CHECK(hipMalloc(&dk, k.size() * 2));
        HIP_CHECK(hipMalloc(&dv, v.size() * 2));
        HIP_CHECK(hipMalloc(&dout, q.size() * 2));
        HIP_CHECK(hipMalloc(&dkt, k.size() * 2));
        HIP_CHECK(hipMalloc(&ds, (size_t)HEADS * BAND * T_PROD * 2));
        HIP_CHECK(hipMemcpy(dq, q.data(), q.size() * 2, hipMemcpyHostToDevice));
        HIP_CHECK(hipMemcpy(dk, k.data(), k.size() * 2, hipMemcpyHostToDevice));
        HIP_CHECK(hipMemcpy(dv, v.data(), v.size() * 2, hipMemcpyHostToDevice));

        std::vector<int> ids;
        for (int i = 0; i < 64; ++i) ids.push_back(-1);
        for (int i = 64; i < T_PROD; ++i) ids.push_back(1);
        auto bands = build_plan(ids);
        std::vector<std::vector<TileRange>> band_tiles;
        std::vector<TileRange*> d_band_tiles;
        std::vector<BatchedGemm> qk_a, qk_b, pv;
        for (const BandPlan& bp : bands) {
            band_tiles.push_back(bp.tiles);
            TileRange* dt = nullptr;
            HIP_CHECK(hipMalloc(&dt, bp.tiles.size() * sizeof(TileRange)));
            HIP_CHECK(hipMemcpy(dt, bp.tiles.data(),
                                bp.tiles.size() * sizeof(TileRange),
                                hipMemcpyHostToDevice));
            d_band_tiles.push_back(dt);
            qk_a.push_back(make_qk_a(bp.rows, bp.width));
            qk_b.push_back(make_qk_b(bp.rows, bp.width, T_SMALL));
            pv.push_back(make_pv(bp.rows, bp.width));
        }
        int unsupported = 0;
        for (size_t i = 0; i < bands.size(); ++i) {
            if (!bg_prepare(handle, qk_a[i], ws_cap)) ++unsupported;
            if (!bg_prepare(handle, qk_b[i], ws_cap)) ++unsupported;
            if (!bg_prepare(handle, pv[i], ws_cap)) ++unsupported;
        }
        if (unsupported > 0)
            std::printf("note: %d of %zu band gemms have no library algo\n",
                        unsupported, bands.size() * 3);

        const int reps = 20;
        double useful_flop = 0.0;
        for (const BandPlan& bp : bands)
            useful_flop += 4.0 * bp.rows * bp.width * HDIM * HEADS;

        dim3 kt_grid(HEADS, (T_PROD + 31) / 32);
        double kt_ms = time_launch_ms(
            [&] { transpose_kt_kernel<<<kt_grid, 256, 0, stream>>>(dk, dkt, T_PROD); },
            3, 10, stream);
        std::printf("Kt transpose (per block): %.3f ms (%.1f GB/s)\n", kt_ms,
                    2.0 * (double)T_PROD * HID * 2 / (kt_ms * 1e6));

        auto run_band = [&](size_t bi, int variant) {
            const BandPlan& bp = bands[bi];
            const BatchedGemm& g = variant == 0 ? qk_a[bi] : qk_b[bi];
            const hip_bfloat16* a = variant == 0 ? dk : dkt;
            (void)bg_run(handle, g, a, dq + (size_t)bp.start_row * HID, ds,
                         workspace, stream);
            dim3 sm_grid(HEADS, (bp.rows + 7) / 8);
            attn_softmax_inplace_kernel<<<sm_grid, dim3(32, 8), 0, stream>>>(
                ds, nullptr, nullptr, d_band_tiles[bi],
                (int)bp.tiles.size(), bp.rows, bp.width, bp.start_row,
                SCALE_LOG2E);
            (void)bg_run(handle, pv[bi], dv, ds,
                         dout + (size_t)bp.start_row * HID, workspace, stream);
        };
        auto run_block = [&](int variant) {
            for (size_t bi = 0; bi < bands.size(); ++bi) run_band(bi, variant);
        };

        // Stage-wise: one representative full band (row 64..190, W = 4016).
        {
            const size_t bi = 1;
            const BandPlan& bp = bands[bi];
            double qk_a_ms = time_launch_ms(
                [&] {
                    (void)bg_run(handle, qk_a[bi], dk,
                                 dq + (size_t)bp.start_row * HID, ds, workspace,
                                 stream);
                },
                3, reps, stream);
            double qk_b_ms = time_launch_ms(
                [&] {
                    (void)bg_run(handle, qk_b[bi], dkt,
                                 dq + (size_t)bp.start_row * HID, ds, workspace,
                                 stream);
                },
                3, reps, stream);
            double sm_ms = time_launch_ms(
                [&] {
                    attn_softmax_inplace_kernel<<<dim3(HEADS, (bp.rows + 7) / 8),
                                                  dim3(32, 8), 0, stream>>>(
                        ds, nullptr, nullptr, d_band_tiles[bi],
                        (int)bp.tiles.size(), bp.rows, bp.width, bp.start_row,
                        SCALE_LOG2E);
                },
                3, reps, stream);
            double pv_ms = time_launch_ms(
                [&] {
                    (void)bg_run(handle, pv[bi], dv, ds,
                                 dout + (size_t)bp.start_row * HID, workspace,
                                 stream);
                },
                3, reps, stream);
            const double band_flop = 4.0 * bp.rows * bp.width * HDIM * HEADS;
            std::printf(
                "band %zu (rows %d, W %d): QK-A %.3f ms (%.1f TF/s) | QK-B "
                "%.3f ms (%.1f TF/s) | softmax %.3f ms | PV %.3f ms (%.1f "
                "TF/s)\n",
                bi, bp.rows, bp.width, qk_a_ms,
                band_flop / 2.0 / (qk_a_ms * 1e-3) / 1e12, qk_b_ms,
                band_flop / 2.0 / (qk_b_ms * 1e-3) / 1e12, sm_ms, pv_ms,
                band_flop / 2.0 / (pv_ms * 1e-3) / 1e12);
        }

        double blk_a = time_launch_ms([&] { run_block(0); }, 2, 6, stream);
        double blk_b = time_launch_ms([&] { run_block(1); }, 2, 6, stream);
        std::printf(
            "\nmaterialised block (A, K direct): %.3f ms/block | %.2f TF/s "
            "useful\n",
            blk_a, useful_flop / (blk_a * 1e-3) / 1e12);
        std::printf(
            "materialised block (B, Kt + transpose): %.3f ms/block incl %.3f "
            "ms Kt | %.2f TF/s useful\n",
            blk_b + kt_ms, kt_ms, useful_flop / ((blk_b + kt_ms) * 1e-3) / 1e12);
        std::printf(
            "per step (32 blocks): A %.1f ms | B %.1f ms   [flash kernel: "
            "1144 ms/step, 35.5 ms/block]\n",
            blk_a * 32.0, (blk_b + kt_ms) * 32.0);

        // Determinism: two identical pipelines must be byte-identical.
        run_block(0);
        HIP_CHECK(hipStreamSynchronize(stream));
        std::vector<hip_bfloat16> o1(q.size());
        HIP_CHECK(hipMemcpy(o1.data(), dout, q.size() * 2, hipMemcpyDeviceToHost));
        run_block(0);
        HIP_CHECK(hipStreamSynchronize(stream));
        std::vector<hip_bfloat16> o2(q.size());
        HIP_CHECK(hipMemcpy(o2.data(), dout, q.size() * 2, hipMemcpyDeviceToHost));
        const bool same =
            std::memcmp(o1.data(), o2.data(), q.size() * 2) == 0;
        std::printf("pipeline byte-identical across two runs: %s\n",
                    same ? "YES" : "NO");

        for (size_t i = 0; i < bands.size(); ++i) {
            bg_destroy(qk_a[i]);
            bg_destroy(qk_b[i]);
            bg_destroy(pv[i]);
            hipFree(d_band_tiles[i]);
        }
        hipFree(dq); hipFree(dk); hipFree(dv); hipFree(dout); hipFree(dkt);
        hipFree(ds);
    }

    (void)hipFree(workspace);
    (void)hipStreamDestroy(stream);
    (void)hipblasLtDestroy(handle);
    return 0;
}
