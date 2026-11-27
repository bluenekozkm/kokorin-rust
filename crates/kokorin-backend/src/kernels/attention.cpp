#include "common.hpp"

// ---------------------------------------------------------------------------
// Rotary Position Embedding (RoPE)
// ---------------------------------------------------------------------------

__global__ void rope_3d_bf16_kernel(
    hip_bfloat16* __restrict__ q,
    hip_bfloat16* __restrict__ k,
    const float* __restrict__ cos_table,
    const float* __restrict__ sin_table,
    int num_tokens,
    int prefix_len,
    int num_heads,
    int head_dim)
{
    int head_dim_half = head_dim / 2;
    int num_image_tokens = num_tokens - prefix_len;
    if (num_image_tokens <= 0) return;

    int t_img = blockIdx.y;
    int h = blockIdx.x;
    int d = threadIdx.x;

    if (t_img < num_image_tokens && h < num_heads && d < head_dim_half) {
        int t_seq = prefix_len + t_img;
        int hidden_dim = num_heads * head_dim;
        int rope_offset = t_img * head_dim_half + d;
        float cos_val = cos_table[rope_offset];
        float sin_val = sin_table[rope_offset];

        int q_base = t_seq * hidden_dim + h * head_dim;
        float q0 = float(q[q_base + d]);
        float q1 = float(q[q_base + head_dim_half + d]);

        q[q_base + d] = hip_bfloat16(q0 * cos_val - q1 * sin_val);
        q[q_base + head_dim_half + d] = hip_bfloat16(q0 * sin_val + q1 * cos_val);

        if (k) {
            int k_base = t_seq * hidden_dim + h * head_dim;
            float k0 = float(k[k_base + d]);
            float k1 = float(k[k_base + head_dim_half + d]);

            k[k_base + d] = hip_bfloat16(k0 * cos_val - k1 * sin_val);
            k[k_base + head_dim_half + d] = hip_bfloat16(k0 * sin_val + k1 * cos_val);
        }
    }
}

__global__ void rope_tokens_bf16_kernel(
    hip_bfloat16* __restrict__ q,
    hip_bfloat16* __restrict__ k,
    const float* __restrict__ cos,
    const float* __restrict__ sin,
    int num_tokens,
    int num_heads,
    int head_dim)
{
    int tok = blockIdx.x;
    if (tok >= num_tokens) return;

    int half = head_dim / 2;
    int hidden_dim = num_heads * head_dim;
    int pairs_per_token = num_heads * half;
    const size_t tok_base = (size_t)tok * hidden_dim;

    for (int p = threadIdx.x; p < pairs_per_token; p += blockDim.x) {
        int head = p / half;
        int kk = p % half;
        const size_t base = tok_base + (size_t)head * head_dim + 2 * (size_t)kk;
        float c = cos[(size_t)tok * half + kk];
        float s = sin[(size_t)tok * half + kk];

        float q0 = float(q[base]);
        float q1 = float(q[base + 1]);
        q[base] = hip_bfloat16(q0 * c - q1 * s);
        q[base + 1] = hip_bfloat16(q0 * s + q1 * c);

        if (k) {
            float k0 = float(k[base]);
            float k1 = float(k[base + 1]);
            k[base] = hip_bfloat16(k0 * c - k1 * s);
            k[base + 1] = hip_bfloat16(k0 * s + k1 * c);
        }
    }
}

// ---------------------------------------------------------------------------
// Standard Self-Attention
// ---------------------------------------------------------------------------

__global__ void attention_bf16_kernel(
    const hip_bfloat16* __restrict__ q,
    const hip_bfloat16* __restrict__ k,
    const hip_bfloat16* __restrict__ v,
    hip_bfloat16* __restrict__ out,
    int num_tokens,
    int prefix_len,
    int num_heads,
    int head_dim,
    int is_causal)
{
    int i = blockIdx.y;
    int h = blockIdx.x;
    if (i >= num_tokens || h >= num_heads) return;

    int d = threadIdx.x;
    int hidden_dim = num_heads * head_dim;
    float scale = rsqrtf(float(head_dim));

    float q_val = (d < head_dim) ? float(q[i * hidden_dim + h * head_dim + d]) : 0.0f;

    extern __shared__ float s_reduce[];

    float max_score = -1e20f;
    float sum_exp = 0.0f;
    float acc_val = 0.0f;

    for (int j = 0; j < num_tokens; ++j) {
        if (is_causal && i < prefix_len && j >= prefix_len) {
            continue;
        }

        float k_val = (d < head_dim) ? float(k[j * hidden_dim + h * head_dim + d]) : 0.0f;
        float prod = q_val * k_val;
        float score = block_reduce_sum(prod, s_reduce) * scale;

        float old_max = max_score;
        if (score > max_score) {
            max_score = score;
            float rescale = expf(old_max - max_score);
            sum_exp = sum_exp * rescale + 1.0f;
            acc_val = acc_val * rescale;
        } else {
            sum_exp += expf(score - max_score);
        }

        float alpha = expf(score - max_score);
        float v_val = (d < head_dim) ? float(v[j * hidden_dim + h * head_dim + d]) : 0.0f;
        acc_val += alpha * v_val;
    }

    if (d < head_dim) {
        float inv = (sum_exp > 0.0f) ? (1.0f / sum_exp) : 0.0f;
        out[i * hidden_dim + h * head_dim + d] = hip_bfloat16(acc_val * inv);
    }
}

__global__ void attention_block_causal_bf16_kernel(
    const hip_bfloat16* __restrict__ q,
    const hip_bfloat16* __restrict__ k,
    const hip_bfloat16* __restrict__ v,
    hip_bfloat16* __restrict__ out,
    const int* __restrict__ image_ids,
    const unsigned char* __restrict__ key_valid,
    int num_tokens,
    int num_heads,
    int head_dim)
{
    int i = blockIdx.y;
    int h = blockIdx.x;
    if (i >= num_tokens || h >= num_heads) return;

    int d = threadIdx.x;
    int hidden_dim = num_heads * head_dim;
    float scale = rsqrtf(float(head_dim));

    int q_image_id = image_ids ? image_ids[i] : -1;
    float q_val = (d < head_dim) ? float(q[i * hidden_dim + h * head_dim + d]) : 0.0f;

    extern __shared__ float s_reduce_causal[];

    float max_score = -1e20f;
    float sum_exp = 0.0f;
    float acc_val = 0.0f;

    for (int j = 0; j < num_tokens; ++j) {
        if (key_valid && key_valid[j] == 0) {
            continue;
        }

        int k_image_id = image_ids ? image_ids[j] : -1;
        bool allow = false;
        if (j <= i) {
            allow = true;
        } else if (q_image_id >= 0 && q_image_id == k_image_id) {
            allow = true;
        }
        if (!allow) continue;

        float k_val = (d < head_dim) ? float(k[j * hidden_dim + h * head_dim + d]) : 0.0f;
        float prod = q_val * k_val;
        float score = block_reduce_sum(prod, s_reduce_causal) * scale;

        float old_max = max_score;
        if (score > max_score) {
            max_score = score;
            float rescale = expf(old_max - max_score);
            sum_exp = sum_exp * rescale + 1.0f;
            acc_val = acc_val * rescale;
        } else {
            sum_exp += expf(score - max_score);
        }

        float alpha = expf(score - max_score);
        float v_val = (d < head_dim) ? float(v[j * hidden_dim + h * head_dim + d]) : 0.0f;
        acc_val += alpha * v_val;
    }

    if (d < head_dim) {
        float inv = (sum_exp > 0.0f) ? (1.0f / sum_exp) : 0.0f;
        out[i * hidden_dim + h * head_dim + d] = hip_bfloat16(acc_val * inv);
    }
}

// ---------------------------------------------------------------------------
// Flash Attention Banding & WMMA
// ---------------------------------------------------------------------------

struct AttnTileRange {
    int u_hi;
    int q_start;
    int q_rows;
    int mode;
};

#define KFLASH_DIM 128
#define KFLASH_BQ 64
#define KFLASH_BK 32
#define KFLASH_WARP 32
#define KFLASH_WAVES 4
#define KFLASH_THREADS (KFLASH_WAVES * KFLASH_WARP)
#define KFLASH_RPW (KFLASH_BQ / KFLASH_WAVES)
static_assert(KFLASH_DIM % 16 == 0 && KFLASH_BK % 16 == 0, "wmma tile multiples");
static_assert(KFLASH_BQ == KFLASH_WAVES * KFLASH_RPW, "one wave per 16 rows");

__device__ __forceinline__ void attn_stage_rows(
    hip_bfloat16 dst[KFLASH_BK][KFLASH_DIM],
    const hip_bfloat16* __restrict__ src,
    int row0, int jn, int hid, int h, int tid)
{
    const int j0 = tid / 8;
    const int d0 = (tid % 8) * 16;
    for (int j = j0; j < KFLASH_BK; j += KFLASH_THREADS / 8) {
        if (j < jn) {
            const uint4* s = reinterpret_cast<const uint4*>(
                src + (size_t)(row0 + j) * hid + h * KFLASH_DIM + d0);
            const uint4 a = s[0];
            const uint4 b = s[1];
            *reinterpret_cast<uint4*>(&dst[j][d0]) = a;
            *reinterpret_cast<uint4*>(&dst[j][d0 + 8]) = b;
        } else {
            const uint4 z = make_uint4(0, 0, 0, 0);
            *reinterpret_cast<uint4*>(&dst[j][d0]) = z;
            *reinterpret_cast<uint4*>(&dst[j][d0 + 8]) = z;
        }
    }
}

__device__ __forceinline__ void attn_qk_tile_to_sS(
    const hip_bfloat16 sQ[KFLASH_BQ][KFLASH_DIM],
    const hip_bfloat16 sK[KFLASH_BK][KFLASH_DIM],
    float sS[KFLASH_WAVES][KFLASH_RPW][KFLASH_BK],
    int wave, int r0)
{
    rocwmma::fragment<rocwmma::accumulator, 16, 16, 16, float> s[KFLASH_BK / 16];
    #pragma unroll
    for (int nt = 0; nt < KFLASH_BK / 16; ++nt) rocwmma::fill_fragment(s[nt], 0.0f);
    #pragma unroll
    for (int kk = 0; kk < KFLASH_DIM / 16; ++kk) {
        rocwmma::fragment<rocwmma::matrix_a, 16, 16, 16, rocwmma::bfloat16_t, rocwmma::row_major> a;
        rocwmma::load_matrix_sync(a, &sQ[r0][kk * 16], KFLASH_DIM);
        #pragma unroll
        for (int nt = 0; nt < KFLASH_BK / 16; ++nt) {
            rocwmma::fragment<rocwmma::matrix_b, 16, 16, 16, rocwmma::bfloat16_t, rocwmma::col_major> b;
            rocwmma::load_matrix_sync(b, &sK[nt * 16][kk * 16], KFLASH_DIM);
            rocwmma::mma_sync(s[nt], a, b, s[nt]);
        }
    }
    #pragma unroll
    for (int nt = 0; nt < KFLASH_BK / 16; ++nt)
        rocwmma::store_matrix_sync(&sS[wave][0][nt * 16], s[nt], KFLASH_BK, rocwmma::mem_row_major);
}

__global__ __launch_bounds__(KFLASH_THREADS)
void attn_flash_band_kernel(
    const hip_bfloat16* __restrict__ q,
    const hip_bfloat16* __restrict__ k,
    const hip_bfloat16* __restrict__ v,
    hip_bfloat16* __restrict__ out,
    const int* __restrict__ image_ids,
    const unsigned char* __restrict__ key_valid,
    const AttnTileRange* __restrict__ tiles,
    int num_tokens, int num_heads)
{
    const int h = blockIdx.x;
    const int tid = threadIdx.x;
    const int wave = tid / KFLASH_WARP;
    const int lane = tid % KFLASH_WARP;
    const int hid = num_heads * KFLASH_DIM;

    const AttnTileRange tr = tiles[blockIdx.y];
    const int qs = tr.q_start;
    const int qrows = tr.q_rows;
    const bool dense = (tr.mode == 0) && (key_valid == nullptr);

    __shared__ hip_bfloat16 sQ[KFLASH_BQ][KFLASH_DIM];
    __shared__ hip_bfloat16 sK[KFLASH_BK][KFLASH_DIM];
    __shared__ hip_bfloat16 sV[KFLASH_BK][KFLASH_DIM];
    __shared__ float sS[KFLASH_WAVES][KFLASH_RPW][KFLASH_BK];
    __shared__ hip_bfloat16 sP[KFLASH_WAVES][KFLASH_RPW][KFLASH_BK];
    __shared__ float sAcc[KFLASH_WAVES][KFLASH_RPW][2 * 16];

    const float scale_log2e = rsqrtf((float)KFLASH_DIM) * 1.4426950408889634f;
    const int k_end = (tr.mode == 1) ? (qs + qrows)
                    : (tr.mode == 2) ? num_tokens : tr.u_hi;

    auto masked = [&](int row_abs, int j) -> bool {
        if (key_valid && key_valid[j] == 0) return true;
        if (tr.mode == 1) return j > row_abs;
        if (tr.mode == 2) {
            const int qid = image_ids ? image_ids[row_abs] : -1;
            return j > row_abs && (qid < 0 || !image_ids || image_ids[j] != qid);
        }
        return false;
    };

    for (int r = tid / 8; r < KFLASH_BQ; r += KFLASH_THREADS / 8) {
        const int d0 = (tid % 8) * 16;
        if (r < qrows) {
            const uint4* s = reinterpret_cast<const uint4*>(
                q + (size_t)(qs + r) * hid + h * KFLASH_DIM + d0);
            const uint4 a = s[0];
            const uint4 b = s[1];
            *reinterpret_cast<uint4*>(&sQ[r][d0]) = a;
            *reinterpret_cast<uint4*>(&sQ[r][d0 + 8]) = b;
        } else {
            const uint4 z = make_uint4(0, 0, 0, 0);
            *reinterpret_cast<uint4*>(&sQ[r][d0]) = z;
            *reinterpret_cast<uint4*>(&sQ[r][d0 + 8]) = z;
        }
    }
    __syncthreads();

    const int r0 = wave * KFLASH_RPW;
    const int srow = lane >> 1;
    const int half = (lane & 1) * (KFLASH_BK / 2);
    const int row_abs = qs + r0 + srow;
    float m = -INFINITY, l = 0.0f;

    for (int k0 = 0; k0 < k_end; k0 += KFLASH_BK) {
        const int jn = min(KFLASH_BK, k_end - k0);
        __syncthreads();
        attn_stage_rows(sK, k, k0, jn, hid, h, tid);
        __syncthreads();
        attn_qk_tile_to_sS(sQ, sK, sS, wave, r0);
        __syncthreads();
        if (srow < qrows) {
            float mn = m;
            if (dense) {
                #pragma unroll
                for (int j = 0; j < KFLASH_BK / 2; ++j) {
                    const int jj = half + j;
                    if (jj < jn) mn = fmaxf(mn, sS[wave][srow][jj] * scale_log2e);
                }
                const float corr = (m == -INFINITY) ? 1.0f : exp2f(m - mn);
                float se = 0.0f;
                #pragma unroll
                for (int j = 0; j < KFLASH_BK / 2; ++j) {
                    const int jj = half + j;
                    if (jj < jn) se += exp2f(sS[wave][srow][jj] * scale_log2e - mn);
                }
                l = l * corr + se;
                m = mn;
            } else {
                #pragma unroll
                for (int j = 0; j < KFLASH_BK / 2; ++j) {
                    const int jj = half + j;
                    if (jj < jn && !masked(row_abs, k0 + jj))
                        mn = fmaxf(mn, sS[wave][srow][jj] * scale_log2e);
                }
                const float corr = (m == -INFINITY) ? 1.0f : exp2f(m - mn);
                float se = 0.0f;
                #pragma unroll
                for (int j = 0; j < KFLASH_BK / 2; ++j) {
                    const int jj = half + j;
                    if (jj < jn && !masked(row_abs, k0 + jj))
                        se += exp2f(sS[wave][srow][jj] * scale_log2e - mn);
                }
                l = l * corr + se;
                m = mn;
            }
        }
    }

    {
        const float mo = __shfl_xor_sync(0xffffffffffffffffull, m, 1);
        const float lo = __shfl_xor_sync(0xffffffffffffffffull, l, 1);
        const float mm = fmaxf(m, mo);
        const float l0 = (m == -INFINITY) ? 0.0f : l * exp2f(m - mm);
        const float l1 = (mo == -INFINITY) ? 0.0f : lo * exp2f(mo - mm);
        m = mm;
        l = l0 + l1;
        if (srow >= qrows) { m = 0.0f; l = 1.0f; }
    }

    rocwmma::fragment<rocwmma::accumulator, 16, 16, 16, float> oacc[KFLASH_DIM / 16];
    #pragma unroll
    for (int nt = 0; nt < KFLASH_DIM / 16; ++nt) rocwmma::fill_fragment(oacc[nt], 0.0f);

    const float il = (l > 0.0f) ? 1.0f / l : 0.0f;
    for (int k0 = 0; k0 < k_end; k0 += KFLASH_BK) {
        const int jn = min(KFLASH_BK, k_end - k0);
        __syncthreads();
        attn_stage_rows(sK, k, k0, jn, hid, h, tid);
        attn_stage_rows(sV, v, k0, jn, hid, h, tid);
        __syncthreads();
        attn_qk_tile_to_sS(sQ, sK, sS, wave, r0);
        __syncthreads();
        {
            #pragma unroll
            for (int c = 0; c < KFLASH_BK / 2; ++c) {
                const int j = half + c;
                float p = 0.0f;
                if (j < jn && srow < qrows &&
                    (dense || !masked(row_abs, k0 + j)))
                    p = exp2f(sS[wave][srow][j] * scale_log2e - m) * il;
                sP[wave][srow][j] = hip_bfloat16(p);
            }
        }
        __syncthreads();
        #pragma unroll
        for (int kk = 0; kk < KFLASH_BK / 16; ++kk) {
            rocwmma::fragment<rocwmma::matrix_a, 16, 16, 16, rocwmma::bfloat16_t, rocwmma::row_major> a;
            rocwmma::load_matrix_sync(a, &sP[wave][0][kk * 16], KFLASH_BK);
            #pragma unroll
            for (int nt = 0; nt < KFLASH_DIM / 16; ++nt) {
                rocwmma::fragment<rocwmma::matrix_b, 16, 16, 16, rocwmma::bfloat16_t, rocwmma::row_major> b;
                rocwmma::load_matrix_sync(b, &sV[kk * 16][nt * 16], KFLASH_DIM);
                rocwmma::mma_sync(oacc[nt], a, b, oacc[nt]);
            }
        }
    }

    #pragma unroll
    for (int nt = 0; nt < KFLASH_DIM / 16; nt += 2) {
        __syncthreads();
        rocwmma::store_matrix_sync(&sAcc[wave][0][0], oacc[nt], 32, rocwmma::mem_row_major);
        rocwmma::store_matrix_sync(&sAcc[wave][0][16], oacc[nt + 1], 32, rocwmma::mem_row_major);
        __syncthreads();
        const int r = lane >> 1;
        const int c0 = (lane & 1) * 16;
        if (r0 + r < qrows) {
            hip_bfloat16* dst = out + (size_t)(qs + r0 + r) * hid + h * KFLASH_DIM + nt * 16 + c0;
            #pragma unroll
            for (int c = 0; c < 16; ++c) dst[c] = hip_bfloat16(sAcc[wave][r][c0 + c]);
        }
    }
}

// ---------------------------------------------------------------------------
// Materialised Attention Softmax & GEMM
// ---------------------------------------------------------------------------

#define ATTN_MAT_DIM 128

__global__ void attn_softmax_inplace_kernel(
    hip_bfloat16* __restrict__ s,
    const int* __restrict__ image_ids,
    const unsigned char* __restrict__ key_valid,
    const AttnTileRange* __restrict__ tiles,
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

    const AttnTileRange* tr = nullptr;
    for (int t = 0; t < num_tiles; ++t) {
        if (row_abs >= tiles[t].q_start &&
            row_abs < tiles[t].q_start + tiles[t].q_rows) {
            tr = &tiles[t];
            break;
        }
    }
    if (!tr) return;

    int hi;
    bool dense;
    if (tr->mode == 0) {
        hi = tr->u_hi;
        dense = key_valid == nullptr;
    } else if (tr->mode == 1) {
        hi = row_abs + 1;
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

    const float il = (l > 0.0f) ? 1.0f / l : 0.0f;
    if (dense) {
        for (int j = lane; j < width; j += 32) {
            float p = 0.0f;
            if (j < hi && l > 0.0f)
                p = exp2f(float(row[j]) * scale_log2e - m) * il;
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

__global__ void attn_transpose_kt_band_kernel(
    const hip_bfloat16* __restrict__ k,
    hip_bfloat16* __restrict__ kt,
    int t_base,
    int rows,
    int num_tokens,
    int hid)
{
    __shared__ hip_bfloat16 tile[32][ATTN_MAT_DIM + 4];
    const int h = blockIdx.x;
    const int t0 = t_base + (int)blockIdx.y * 32;
    const int tend = t_base + rows;
    const int tid = threadIdx.x;
    const int t = tid >> 3;
    const int d0 = (tid & 7) * 16;
    {
        const int row = t0 + t;
        if (row < tend) {
            const uint4* src = reinterpret_cast<const uint4*>(
                k + (size_t)row * hid + h * ATTN_MAT_DIM + d0);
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
    const int d_base = tid >> 5;
    hip_bfloat16* dst_base = kt + (size_t)h * ATTN_MAT_DIM * num_tokens +
                             d_base * num_tokens + t0;
    #pragma unroll
    for (int c = 0; c < 16; ++c) {
        const int d = d_base + c * 8;
        if (t0 + tt < tend)
            dst_base[(size_t)c * 8 * num_tokens + tt] = tile[tt][d];
    }
}

extern "C" {

int kokorin_hip_rope_3d_bf16(
    void* q,
    void* k,
    const float* cos_table,
    const float* sin_table,
    int num_tokens,
    int prefix_len,
    int num_heads,
    int head_dim,
    void* stream)
{
    int num_image_tokens = num_tokens - prefix_len;
    if (num_image_tokens <= 0 || num_heads <= 0 || head_dim <= 0) return KOKORIN_HIP_SUCCESS;
    if (!q || !cos_table || !sin_table) return KOKORIN_HIP_ERROR_INVALID_VALUE;

    int head_dim_half = head_dim / 2;
    dim3 block(head_dim_half);
    dim3 grid(num_heads, num_image_tokens);
    hipStream_t s = reinterpret_cast<hipStream_t>(stream);

    rope_3d_bf16_kernel<<<grid, block, 0, s>>>(
        reinterpret_cast<hip_bfloat16*>(q),
        reinterpret_cast<hip_bfloat16*>(k),
        cos_table,
        sin_table,
        num_tokens,
        prefix_len,
        num_heads,
        head_dim
    );

    hipError_t err = hipGetLastError();
    if (err != hipSuccess) {
        set_hip_error(err, "rope_3d_bf16 launch");
        return KOKORIN_HIP_ERROR_LAUNCH_FAILED;
    }
    return KOKORIN_HIP_SUCCESS;
}

int kokorin_hip_rope_tokens_bf16(
    void* q,
    void* k,
    const float* cos_table,
    const float* sin_table,
    int num_tokens,
    int num_heads,
    int head_dim,
    void* stream)
{
    if (num_tokens <= 0 || num_heads <= 0 || head_dim <= 0) return KOKORIN_HIP_SUCCESS;
    if (!q || !cos_table || !sin_table) return KOKORIN_HIP_ERROR_INVALID_VALUE;

    dim3 block(256);
    dim3 grid(num_tokens);
    hipStream_t s = reinterpret_cast<hipStream_t>(stream);

    rope_tokens_bf16_kernel<<<grid, block, 0, s>>>(
        reinterpret_cast<hip_bfloat16*>(q),
        reinterpret_cast<hip_bfloat16*>(k),
        cos_table,
        sin_table,
        num_tokens,
        num_heads,
        head_dim
    );

    hipError_t err = hipGetLastError();
    if (err != hipSuccess) {
        set_hip_error(err, "rope_tokens_bf16 launch");
        return KOKORIN_HIP_ERROR_LAUNCH_FAILED;
    }
    return KOKORIN_HIP_SUCCESS;
}

int kokorin_hip_attention_bf16(
    const void* q,
    const void* k,
    const void* v,
    void* out,
    int num_tokens,
    int prefix_len,
    int num_heads,
    int head_dim,
    int is_causal,
    void* stream)
{
    if (num_tokens <= 0 || num_heads <= 0 || head_dim <= 0) return KOKORIN_HIP_SUCCESS;
    if (!q || !k || !v || !out) return KOKORIN_HIP_ERROR_INVALID_VALUE;

    int block_size = 32;
    while (block_size < head_dim && block_size < 512) {
        block_size *= 2;
    }

    dim3 block(block_size);
    dim3 grid(num_heads, num_tokens);
    size_t shared_mem_bytes = block_size * sizeof(float);
    hipStream_t s = reinterpret_cast<hipStream_t>(stream);

    attention_bf16_kernel<<<grid, block, shared_mem_bytes, s>>>(
        reinterpret_cast<const hip_bfloat16*>(q),
        reinterpret_cast<const hip_bfloat16*>(k),
        reinterpret_cast<const hip_bfloat16*>(v),
        reinterpret_cast<hip_bfloat16*>(out),
        num_tokens,
        prefix_len,
        num_heads,
        head_dim,
        is_causal
    );

    hipError_t err = hipGetLastError();
    if (err != hipSuccess) {
        set_hip_error(err, "attention_bf16 launch");
        return KOKORIN_HIP_ERROR_LAUNCH_FAILED;
    }
    return KOKORIN_HIP_SUCCESS;
}

int kokorin_hip_attention_block_causal_bf16(
    const void* q,
    const void* k,
    const void* v,
    void* out,
    const int* image_ids,
    const unsigned char* key_valid,
    int num_tokens,
    int num_heads,
    int head_dim,
    void* stream)
{
    if (num_tokens <= 0 || num_heads <= 0 || head_dim <= 0) return KOKORIN_HIP_SUCCESS;
    if (!q || !k || !v || !out) return KOKORIN_HIP_ERROR_INVALID_VALUE;

    int block_size = 32;
    while (block_size < head_dim && block_size < 512) {
        block_size *= 2;
    }

    dim3 block(block_size);
    dim3 grid(num_heads, num_tokens);
    size_t shared_mem_bytes = (size_t)block_size * sizeof(float);
    hipStream_t s = reinterpret_cast<hipStream_t>(stream);

    attention_block_causal_bf16_kernel<<<grid, block, shared_mem_bytes, s>>>(
        reinterpret_cast<const hip_bfloat16*>(q),
        reinterpret_cast<const hip_bfloat16*>(k),
        reinterpret_cast<const hip_bfloat16*>(v),
        reinterpret_cast<hip_bfloat16*>(out),
        image_ids,
        key_valid,
        num_tokens,
        num_heads,
        head_dim
    );

    hipError_t err = hipGetLastError();
    if (err != hipSuccess) {
        set_hip_error(err, "attention_block_causal_bf16 launch");
        return KOKORIN_HIP_ERROR_LAUNCH_FAILED;
    }
    return KOKORIN_HIP_SUCCESS;
}

int kokorin_hip_attention_flash_band(
    const void* q,
    const void* k,
    const void* v,
    void* out,
    const int* image_ids,
    const unsigned char* key_valid,
    const void* tiles,
    int num_tiles,
    int num_tokens,
    int num_heads,
    int head_dim,
    void* stream)
{
    if (num_tokens <= 0 || num_heads <= 0 || num_tiles <= 0) return KOKORIN_HIP_SUCCESS;
    if (!q || !k || !v || !out || !tiles) return KOKORIN_HIP_ERROR_INVALID_VALUE;
    if (head_dim != KFLASH_DIM) return KOKORIN_HIP_ERROR_INVALID_VALUE;

    dim3 grid(num_heads, num_tiles);
    dim3 block(KFLASH_THREADS);
    hipStream_t s = reinterpret_cast<hipStream_t>(stream);

    attn_flash_band_kernel<<<grid, block, 0, s>>>(
        reinterpret_cast<const hip_bfloat16*>(q),
        reinterpret_cast<const hip_bfloat16*>(k),
        reinterpret_cast<const hip_bfloat16*>(v),
        reinterpret_cast<hip_bfloat16*>(out),
        image_ids,
        key_valid,
        reinterpret_cast<const AttnTileRange*>(tiles),
        num_tokens,
        num_heads
    );

    hipError_t err = hipGetLastError();
    if (err != hipSuccess) {
        set_hip_error(err, "attention_flash_band launch");
        return KOKORIN_HIP_ERROR_LAUNCH_FAILED;
    }
    return KOKORIN_HIP_SUCCESS;
}

int kokorin_hip_attn_softmax_inplace(
    void* s,
    const int* image_ids,
    const unsigned char* key_valid,
    const void* tiles,
    int num_tiles,
    int rows,
    int width,
    int q_start,
    int num_heads,
    int head_dim,
    void* stream)
{
    if (rows <= 0 || width <= 0 || num_heads <= 0 || num_tiles <= 0)
        return KOKORIN_HIP_SUCCESS;
    if (!s || !tiles) return KOKORIN_HIP_ERROR_INVALID_VALUE;
    if (head_dim != ATTN_MAT_DIM) return KOKORIN_HIP_ERROR_INVALID_VALUE;

    dim3 grid(num_heads, (rows + 7) / 8);
    dim3 block(32, 8);
    const float scale_log2e =
        rsqrtf((float)ATTN_MAT_DIM) * 1.4426950408889634f;
    hipStream_t st = reinterpret_cast<hipStream_t>(stream);
    attn_softmax_inplace_kernel<<<grid, block, 0, st>>>(
        reinterpret_cast<hip_bfloat16*>(s),
        image_ids,
        key_valid,
        reinterpret_cast<const AttnTileRange*>(tiles),
        num_tiles,
        rows,
        width,
        q_start,
        scale_log2e);

    hipError_t err = hipGetLastError();
    if (err != hipSuccess) {
        set_hip_error(err, "attn_softmax_inplace launch");
        return KOKORIN_HIP_ERROR_LAUNCH_FAILED;
    }
    return KOKORIN_HIP_SUCCESS;
}

int kokorin_hip_attn_transpose_kt_band(
    const void* k,
    void* kt,
    int t_base,
    int rows,
    int num_tokens,
    int num_heads,
    int head_dim,
    void* stream)
{
    if (rows <= 0 || num_tokens <= 0 || num_heads <= 0)
        return KOKORIN_HIP_SUCCESS;
    if (!k || !kt) return KOKORIN_HIP_ERROR_INVALID_VALUE;
    if (head_dim != ATTN_MAT_DIM) return KOKORIN_HIP_ERROR_INVALID_VALUE;

    dim3 grid(num_heads, (rows + 31) / 32);
    dim3 block(256);
    hipStream_t st = reinterpret_cast<hipStream_t>(stream);
    attn_transpose_kt_band_kernel<<<grid, block, 0, st>>>(
        reinterpret_cast<const hip_bfloat16*>(k),
        reinterpret_cast<hip_bfloat16*>(kt),
        t_base,
        rows,
        num_tokens,
        num_heads * head_dim);

    hipError_t err = hipGetLastError();
    if (err != hipSuccess) {
        set_hip_error(err, "attn_transpose_kt_band launch");
        return KOKORIN_HIP_ERROR_LAUNCH_FAILED;
    }
    return KOKORIN_HIP_SUCCESS;
}

int kokorin_hip_attn_matmul_qk_band(
    const void* q,
    const void* kt,
    void* s,
    int rows,
    int width,
    int q_start,
    int num_tokens,
    int num_heads,
    int head_dim,
    void* stream)
{
    if (rows <= 0 || width <= 0) return KOKORIN_HIP_SUCCESS;
    if (!q || !kt || !s) return KOKORIN_HIP_ERROR_INVALID_VALUE;
    if (head_dim != ATTN_MAT_DIM) return KOKORIN_HIP_ERROR_INVALID_VALUE;
#ifdef KOKORIN_HAVE_HIPBLASLT
    const int hid = num_heads * head_dim;
    const hip_bfloat16* q_band =
        reinterpret_cast<const hip_bfloat16*>(q) + (size_t)q_start * hid;
    const int rc = lt_batch_gemm(
        kt, q_band, s,
        rows, width, head_dim,
        num_heads,
        false, false,
        (int64_t)num_tokens,
        (int64_t)head_dim * num_tokens,
        (int64_t)hid,
        (int64_t)head_dim,
        (int64_t)width,
        (int64_t)rows * width,
        stream);
    return rc == 0 ? KOKORIN_HIP_SUCCESS : KOKORIN_HIP_FALLBACK;
#else
    return KOKORIN_HIP_FALLBACK;
#endif
}

int kokorin_hip_attn_matmul_pv_band(
    const void* p,
    const void* v,
    void* out,
    int rows,
    int width,
    int q_start,
    int num_tokens,
    int num_heads,
    int head_dim,
    void* stream)
{
    if (rows <= 0 || width <= 0) return KOKORIN_HIP_SUCCESS;
    if (!p || !v || !out) return KOKORIN_HIP_ERROR_INVALID_VALUE;
    if (head_dim != ATTN_MAT_DIM) return KOKORIN_HIP_ERROR_INVALID_VALUE;
#ifdef KOKORIN_HAVE_HIPBLASLT
    const int hid = num_heads * head_dim;
    hip_bfloat16* out_band =
        reinterpret_cast<hip_bfloat16*>(out) + (size_t)q_start * hid;
    const int rc = lt_batch_gemm(
        v, p, out_band,
        rows, head_dim, width,
        num_heads,
        false, false,
        (int64_t)hid,
        (int64_t)head_dim,
        (int64_t)width,
        (int64_t)rows * width,
        (int64_t)hid,
        (int64_t)head_dim,
        stream);
    return rc == 0 ? KOKORIN_HIP_SUCCESS : KOKORIN_HIP_FALLBACK;
#else
    return KOKORIN_HIP_FALLBACK;
#endif
}

int kokorin_hip_attn_matmul_qk_band_gqa(
    const void* q,
    const void* kt,
    void* s,
    int rows,
    int width,
    int q_start,
    int num_tokens,
    int num_q_heads,
    int num_kv_heads,
    int head_dim,
    void* stream)
{
    if (rows <= 0 || width <= 0) return KOKORIN_HIP_SUCCESS;
    if (!q || !kt || !s) return KOKORIN_HIP_ERROR_INVALID_VALUE;
    if (head_dim != ATTN_MAT_DIM) return KOKORIN_HIP_ERROR_INVALID_VALUE;
    if (num_q_heads <= 0 || num_kv_heads <= 0 ||
        num_q_heads % num_kv_heads != 0) return KOKORIN_HIP_ERROR_INVALID_VALUE;
#ifdef KOKORIN_HAVE_HIPBLASLT
    const int hid_q = num_q_heads * head_dim;
    const int group = num_q_heads / num_kv_heads;
    const hip_bfloat16* q_band =
        reinterpret_cast<const hip_bfloat16*>(q) + (size_t)q_start * hid_q;
    int rc = 0;
    for (int g = 0; g < num_kv_heads; ++g) {
        const int r = lt_batch_gemm(
            reinterpret_cast<const hip_bfloat16*>(kt) +
                (size_t)g * head_dim * num_tokens,
            q_band + (size_t)g * group * head_dim,
            reinterpret_cast<hip_bfloat16*>(s) +
                (size_t)g * group * rows * width,
            rows, width, head_dim,
            group,
            false, false,
            (int64_t)num_tokens,
            0,
            (int64_t)hid_q,
            (int64_t)head_dim,
            (int64_t)width,
            (int64_t)rows * width,
            stream);
        if (r != 0) rc = r;
    }
    return rc == 0 ? KOKORIN_HIP_SUCCESS : KOKORIN_HIP_FALLBACK;
#else
    (void)num_tokens; (void)num_q_heads; (void)num_kv_heads;
    return KOKORIN_HIP_FALLBACK;
#endif
}

int kokorin_hip_attn_matmul_pv_band_gqa(
    const void* p,
    const void* v,
    void* out,
    int rows,
    int width,
    int q_start,
    int num_tokens,
    int num_q_heads,
    int num_kv_heads,
    int head_dim,
    void* stream)
{
    if (rows <= 0 || width <= 0) return KOKORIN_HIP_SUCCESS;
    if (!p || !v || !out) return KOKORIN_HIP_ERROR_INVALID_VALUE;
    if (head_dim != ATTN_MAT_DIM) return KOKORIN_HIP_ERROR_INVALID_VALUE;
    if (num_q_heads <= 0 || num_kv_heads <= 0 ||
        num_q_heads % num_kv_heads != 0) return KOKORIN_HIP_ERROR_INVALID_VALUE;
#ifdef KOKORIN_HAVE_HIPBLASLT
    const int hid_q = num_q_heads * head_dim;
    const int hid_kv = num_kv_heads * head_dim;
    const int group = num_q_heads / num_kv_heads;
    hip_bfloat16* out_band =
        reinterpret_cast<hip_bfloat16*>(out) + (size_t)q_start * hid_q;
    int rc = 0;
    for (int g = 0; g < num_kv_heads; ++g) {
        const int r = lt_batch_gemm(
            reinterpret_cast<const hip_bfloat16*>(v) + (size_t)g * head_dim,
            reinterpret_cast<const hip_bfloat16*>(p) +
                (size_t)g * group * rows * width,
            out_band + (size_t)g * group * head_dim,
            rows, head_dim, width,
            group,
            false, false,
            (int64_t)hid_kv,
            0,
            (int64_t)width,
            (int64_t)rows * width,
            (int64_t)hid_q,
            (int64_t)head_dim,
            stream);
        if (r != 0) rc = r;
    }
    return rc == 0 ? KOKORIN_HIP_SUCCESS : KOKORIN_HIP_FALLBACK;
#else
    (void)num_tokens; (void)num_q_heads; (void)num_kv_heads;
    return KOKORIN_HIP_FALLBACK;
#endif
}

} // extern "C"
