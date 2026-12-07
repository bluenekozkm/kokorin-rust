#include "common.hpp"

// ---------------------------------------------------------------------------
// GPU Dequantization & Transposition Kernels
// ---------------------------------------------------------------------------

__global__ void dequant_q8_0_kernel(const uint8_t* __restrict__ raw, hip_bfloat16* __restrict__ out, size_t num_blocks) {
    size_t b_idx = blockIdx.x * blockDim.x + threadIdx.x;
    if (b_idx < num_blocks) {
        const uint8_t* p = raw + b_idx * 34;
        uint16_t d_bits = *reinterpret_cast<const uint16_t*>(p);
        __half h;
        memcpy(&h, &d_bits, 2);
        float d = __half2float(h);
        const int8_t* qs = reinterpret_cast<const int8_t*>(p + 2);
        size_t out_base = b_idx * 32;
        #pragma unroll
        for (int i = 0; i < 32; ++i) {
            out[out_base + i] = hip_bfloat16(d * float(qs[i]));
        }
    }
}

// f32-output variant: identical math, no bf16 rounding of the store —
// bit-identical to the host `dequant_blocks` oracle (`d * float(q)` in f32).
__global__ void dequant_q8_0_f32_kernel(const uint8_t* __restrict__ raw, float* __restrict__ out, size_t num_blocks) {
    size_t b_idx = blockIdx.x * blockDim.x + threadIdx.x;
    if (b_idx < num_blocks) {
        const uint8_t* p = raw + b_idx * 34;
        uint16_t d_bits = *reinterpret_cast<const uint16_t*>(p);
        __half h;
        memcpy(&h, &d_bits, 2);
        float d = __half2float(h);
        const int8_t* qs = reinterpret_cast<const int8_t*>(p + 2);
        size_t out_base = b_idx * 32;
        #pragma unroll
        for (int i = 0; i < 32; ++i) {
            out[out_base + i] = d * float(qs[i]);
        }
    }
}

#define TRANS_TILE 32
#define TRANS_BLOCK_ROWS 8

__global__ void transpose_bf16_kernel(
    const hip_bfloat16* __restrict__ idata,
    hip_bfloat16* __restrict__ odata,
    int width, int height)
{
    __shared__ hip_bfloat16 tile[TRANS_TILE][TRANS_TILE + 1];

    int x = blockIdx.x * TRANS_TILE + threadIdx.x;
    int y = blockIdx.y * TRANS_TILE + threadIdx.y;

    for (int j = 0; j < TRANS_TILE; j += TRANS_BLOCK_ROWS) {
        if (x < width && (y + j) < height) {
            tile[threadIdx.y + j][threadIdx.x] = idata[(y + j) * width + x];
        }
    }
    __syncthreads();

    x = blockIdx.y * TRANS_TILE + threadIdx.x;
    y = blockIdx.x * TRANS_TILE + threadIdx.y;

    for (int j = 0; j < TRANS_TILE; j += TRANS_BLOCK_ROWS) {
        if (x < height && (y + j) < width) {
            odata[(y + j) * height + x] = tile[threadIdx.x][threadIdx.y + j];
        }
    }
}

// Fused Q8_0 dequant + transpose. The two-pass path writes a full linear bf16
// staging matrix and then transposes it (read Q8 + write lin + read lin +
// write t ≈ 7 bytes per element of traffic); this kernel reads each Q8_0
// superblock once, dequantizes it into a shared-memory tile and writes the
// transposed matrix directly (~3 bytes per element, one launch instead of
// two). Tile geometry: one workgroup owns a [FUSED_TX cols x FUSED_TY rows]
// tile of W — with FUSED_TX = 32 that is exactly one Q8_0 block per W row,
// so the load phase maps one thread per block — and writes the transposed
// tile coalesced along the T column axis. Bit-identical to the two-pass
// path: same `d * float(q)` math, same bf16 store rounding.
#define FUSED_TX 32  // W columns per tile (= T rows)
#define FUSED_TY 128 // W rows per tile (= T columns)

__global__ void dequant_q8_0_transpose_bf16_kernel(
    const uint8_t* __restrict__ raw,
    hip_bfloat16* __restrict__ out,
    int in_features, int out_features)
{
    // W-layout tile with +2 padding: the store-phase reads stride 34 elements
    // (17 words), coprime with the 32-bank count — conflict-free both ways.
    __shared__ hip_bfloat16 tile[FUSED_TY][FUSED_TX + 2];

    const int i0 = blockIdx.y * FUSED_TX; // first W column of the tile
    const int j0 = blockIdx.x * FUSED_TY; // first W row of the tile
    const int tid = threadIdx.x + threadIdx.y * FUSED_TX;

    // Load phase: thread `tid` owns W row j0 + tid, whose tile column range
    // [i0, i0 + 32) is exactly one Q8_0 superblock (in_features % 32 == 0 is
    // guaranteed by the caller).
    const int row = j0 + tid;
    if (row < out_features && i0 < in_features) {
        const size_t blocks_per_row = (size_t)in_features / 32;
        const uint8_t* p = raw + (row * blocks_per_row + (size_t)i0 / 32) * 34;
        uint16_t d_bits = *reinterpret_cast<const uint16_t*>(p);
        __half h;
        memcpy(&h, &d_bits, 2);
        float d = __half2float(h);
        const int8_t* qs = reinterpret_cast<const int8_t*>(p + 2);
        #pragma unroll
        for (int k = 0; k < 32; ++k) {
            tile[tid][k] = hip_bfloat16(d * float(qs[k]));
        }
    }
    __syncthreads();

    // Store phase: T[i0 + it][j0 + tid] = tile[tid][it], coalesced along
    // tid (consecutive T columns). Unloaded rows/tiles are bounds-guarded,
    // so uninitialized tile entries are never read.
    for (int it = 0; it < FUSED_TX; ++it) {
        const int i = i0 + it;
        if (i >= in_features) break;
        const int j = j0 + tid;
        if (j < out_features) {
            out[(size_t)i * out_features + j] = tile[tid][it];
        }
    }
}

extern "C" {

int kokorin_hip_dequant_q8_0(const void* raw_q8, void* out_bf16, size_t num_elements, void* stream) {
    if (num_elements == 0) return KOKORIN_HIP_SUCCESS;
    if (!raw_q8 || !out_bf16) return KOKORIN_HIP_ERROR_INVALID_VALUE;
    if (num_elements % 32 != 0) return KOKORIN_HIP_ERROR_INVALID_VALUE;

    size_t num_blocks = num_elements / 32;
    dim3 block(256);
    dim3 grid((num_blocks + 255) / 256);
    hipStream_t s = reinterpret_cast<hipStream_t>(stream);

    dequant_q8_0_kernel<<<grid, block, 0, s>>>(
        reinterpret_cast<const uint8_t*>(raw_q8),
        reinterpret_cast<hip_bfloat16*>(out_bf16),
        num_blocks
    );

    hipError_t err = hipGetLastError();
    if (err != hipSuccess) {
        set_hip_error(err, "dequant_q8_0 launch");
        return KOKORIN_HIP_ERROR_LAUNCH_FAILED;
    }
    return KOKORIN_HIP_SUCCESS;
}

int kokorin_hip_dequant_q8_0_f32(const void* raw_q8, float* out_f32, size_t num_elements, void* stream) {
    if (num_elements == 0) return KOKORIN_HIP_SUCCESS;
    if (!raw_q8 || !out_f32) return KOKORIN_HIP_ERROR_INVALID_VALUE;
    if (num_elements % 32 != 0) return KOKORIN_HIP_ERROR_INVALID_VALUE;

    size_t num_blocks = num_elements / 32;
    dim3 block(256);
    dim3 grid((num_blocks + 255) / 256);
    hipStream_t s = reinterpret_cast<hipStream_t>(stream);

    dequant_q8_0_f32_kernel<<<grid, block, 0, s>>>(
        reinterpret_cast<const uint8_t*>(raw_q8),
        out_f32,
        num_blocks
    );

    hipError_t err = hipGetLastError();
    if (err != hipSuccess) {
        set_hip_error(err, "dequant_q8_0_f32 launch");
        return KOKORIN_HIP_ERROR_LAUNCH_FAILED;
    }
    return KOKORIN_HIP_SUCCESS;
}

int kokorin_hip_transpose_bf16(const void* in, void* out, int width, int height, void* stream) {
    if (width <= 0 || height <= 0) return KOKORIN_HIP_SUCCESS;
    if (!in || !out) return KOKORIN_HIP_ERROR_INVALID_VALUE;

    dim3 block(TRANS_TILE, TRANS_BLOCK_ROWS);
    dim3 grid((width + TRANS_TILE - 1) / TRANS_TILE, (height + TRANS_TILE - 1) / TRANS_TILE);
    hipStream_t s = reinterpret_cast<hipStream_t>(stream);

    transpose_bf16_kernel<<<grid, block, 0, s>>>(
        reinterpret_cast<const hip_bfloat16*>(in),
        reinterpret_cast<hip_bfloat16*>(out),
        width, height
    );

    hipError_t err = hipGetLastError();
    if (err != hipSuccess) {
        set_hip_error(err, "transpose_bf16 launch");
        return KOKORIN_HIP_ERROR_LAUNCH_FAILED;
    }
    return KOKORIN_HIP_SUCCESS;
}

// Fused Q8_0 dequant + transpose: reads the raw Q8_0 superblocks of a
// row-major [out_features, in_features] weight and writes the transposed
// [in_features, out_features] bf16 matrix in one pass (no linear staging).
int kokorin_hip_dequant_q8_0_transpose_bf16(
    const void* raw_q8, void* out_bf16, int in_features, int out_features, void* stream) {
    if (in_features <= 0 || out_features <= 0) return KOKORIN_HIP_SUCCESS;
    if (!raw_q8 || !out_bf16) return KOKORIN_HIP_ERROR_INVALID_VALUE;
    // Q8_0 blocks run along rows: every row must hold whole superblocks.
    if (in_features % 32 != 0) return KOKORIN_HIP_ERROR_INVALID_VALUE;

    dim3 block(FUSED_TX, FUSED_TY / FUSED_TX);
    dim3 grid(
        (out_features + FUSED_TY - 1) / FUSED_TY,
        (in_features + FUSED_TX - 1) / FUSED_TX
    );
    hipStream_t s = reinterpret_cast<hipStream_t>(stream);

    dequant_q8_0_transpose_bf16_kernel<<<grid, block, 0, s>>>(
        reinterpret_cast<const uint8_t*>(raw_q8),
        reinterpret_cast<hip_bfloat16*>(out_bf16),
        in_features, out_features
    );

    hipError_t err = hipGetLastError();
    if (err != hipSuccess) {
        set_hip_error(err, "dequant_q8_0_transpose_bf16 launch");
        return KOKORIN_HIP_ERROR_LAUNCH_FAILED;
    }
    return KOKORIN_HIP_SUCCESS;
}

} // extern "C"
