#include "common.hpp"

// ---------------------------------------------------------------------------
// Elementwise bf16 kernels
// ---------------------------------------------------------------------------

__global__ void add_bf16_kernel(const hip_bfloat16* a, const hip_bfloat16* b, hip_bfloat16* c, size_t n) {
    size_t idx = blockIdx.x * blockDim.x + threadIdx.x;
    if (idx < n) {
        c[idx] = hip_bfloat16(float(a[idx]) + float(b[idx]));
    }
}

__global__ void scale_bf16_kernel(const hip_bfloat16* a, hip_bfloat16* c, float scale, size_t n) {
    size_t idx = blockIdx.x * blockDim.x + threadIdx.x;
    if (idx < n) {
        c[idx] = hip_bfloat16(float(a[idx]) * scale);
    }
}

__global__ void axpy_bf16_kernel(hip_bfloat16* __restrict__ y, const hip_bfloat16* __restrict__ x, float alpha, size_t n) {
    size_t idx = blockIdx.x * (size_t)blockDim.x + threadIdx.x;
    if (idx < n) {
        y[idx] = hip_bfloat16(float(y[idx]) + alpha * float(x[idx]));
    }
}

__global__ void add_bias_cols_bf16_kernel(
    hip_bfloat16* __restrict__ inout,
    const hip_bfloat16* __restrict__ bias,
    size_t rows,
    size_t cols)
{
    size_t idx = blockIdx.x * (size_t)blockDim.x + threadIdx.x;
    size_t total = rows * cols;
    if (idx < total) {
        size_t c = idx % cols;
        inout[idx] = hip_bfloat16(float(inout[idx]) + float(bias[c]));
    }
}

__global__ void gelu_tanh_bf16_kernel(
    const hip_bfloat16* __restrict__ a,
    hip_bfloat16* __restrict__ c,
    size_t n)
{
    size_t idx = blockIdx.x * blockDim.x + threadIdx.x;
    if (idx < n) {
        float x = float(a[idx]);
        float inner = 0.7978845608028654f * (x + 0.044715f * x * x * x);
        c[idx] = hip_bfloat16(0.5f * x * (1.0f + tanhf(inner)));
    }
}

// ---------------------------------------------------------------------------
// Elementwise f32 kernels
// ---------------------------------------------------------------------------

__global__ void add_f32_kernel(const float* a, const float* b, float* c, size_t n) {
    size_t idx = blockIdx.x * blockDim.x + threadIdx.x;
    if (idx < n) {
        c[idx] = a[idx] + b[idx];
    }
}


// ---------------------------------------------------------------------------
// GGUF Q8_0 requantization (LoRA weight baking)
// ---------------------------------------------------------------------------

// Q8_0 superblock geometry, identical to the CPU decoder in kokorin-gguf
// (`dequant_blocks`, `GgmlDType::Q8_0`) and the GPU `dequant_q8_0_kernel`:
// 34 bytes on wire = f16 scale (LE) + 32 signed i8 codes; dequant is
// `out[i] = d * float(qs[i])`.
#define Q8_0_BLOCK_ELEMS 32
#define Q8_0_BLOCK_BYTES 34

// One thread per Q8_0 superblock. Quantizes one 32-element group of an f32
// staging band (row-major [band_rows, cols]) into the destination block
// stream, which the caller slices to the band's block range of a
// [rows_total, cols] weight matrix (blocks per 32 elements along cols,
// never straddling rows). Scale convention matches the repo's quantizers:
// d = amax / 127 (1.0 when the block is all-zero), stored as f16
// (round-to-nearest-even); codes are round(x / d) clamped to [-127, 127].
// The dequant(requant(w)) round-trip therefore lands within half a
// quantization step plus the f16 storage rounding of the scale.
__global__ void requant_q8_0_band_kernel(
    const float* __restrict__ staging,
    uint8_t* __restrict__ dst_q8,
    size_t band_rows,
    size_t cols)
{
    size_t blocks_per_row = cols / Q8_0_BLOCK_ELEMS;
    size_t num_blocks = band_rows * blocks_per_row;
    size_t b_idx = blockIdx.x * (size_t)blockDim.x + threadIdx.x;
    if (b_idx >= num_blocks) {
        return;
    }
    size_t row = b_idx / blocks_per_row;
    size_t blk = b_idx % blocks_per_row;
    const float* src = staging + row * cols + blk * Q8_0_BLOCK_ELEMS;

    float amax = 0.0f;
    #pragma unroll
    for (int i = 0; i < Q8_0_BLOCK_ELEMS; ++i) {
        amax = fmaxf(amax, fabsf(src[i]));
    }
    float d = (amax == 0.0f) ? 1.0f : amax / 127.0f;

    __half h = __float2half(d);
    uint16_t d_bits;
    memcpy(&d_bits, &h, sizeof(d_bits));

    uint8_t* out = dst_q8 + b_idx * Q8_0_BLOCK_BYTES;
    *reinterpret_cast<uint16_t*>(out) = d_bits;
    #pragma unroll
    for (int i = 0; i < Q8_0_BLOCK_ELEMS; ++i) {
        float q = roundf(src[i] / d);
        q = fminf(fmaxf(q, -127.0f), 127.0f);
        out[2 + i] = static_cast<uint8_t>(static_cast<int8_t>(q));
    }
}

extern "C" {

int kokorin_hip_add_bf16(const void* a, const void* b, void* c, size_t n, void* stream) {
    if (n == 0) return KOKORIN_HIP_SUCCESS;
    if (!a || !b || !c) return KOKORIN_HIP_ERROR_INVALID_VALUE;
    dim3 block(256);
    dim3 grid((n + 255) / 256);
    hipStream_t s = reinterpret_cast<hipStream_t>(stream);
    add_bf16_kernel<<<grid, block, 0, s>>>(
        reinterpret_cast<const hip_bfloat16*>(a),
        reinterpret_cast<const hip_bfloat16*>(b),
        reinterpret_cast<hip_bfloat16*>(c),
        n
    );
    hipError_t err = hipGetLastError();
    if (err != hipSuccess) {
        set_hip_error(err, "add_bf16 launch");
        return KOKORIN_HIP_ERROR_LAUNCH_FAILED;
    }
    return KOKORIN_HIP_SUCCESS;
}

int kokorin_hip_scale_bf16(const void* a, void* c, float scale, size_t n, void* stream) {
    if (n == 0) return KOKORIN_HIP_SUCCESS;
    if (!a || !c) return KOKORIN_HIP_ERROR_INVALID_VALUE;
    dim3 block(256);
    dim3 grid((n + 255) / 256);
    hipStream_t s = reinterpret_cast<hipStream_t>(stream);
    scale_bf16_kernel<<<grid, block, 0, s>>>(
        reinterpret_cast<const hip_bfloat16*>(a),
        reinterpret_cast<hip_bfloat16*>(c),
        scale,
        n
    );
    hipError_t err = hipGetLastError();
    if (err != hipSuccess) {
        set_hip_error(err, "scale_bf16 launch");
        return KOKORIN_HIP_ERROR_LAUNCH_FAILED;
    }
    return KOKORIN_HIP_SUCCESS;
}

int kokorin_hip_axpy_bf16(void* y, const void* x, float alpha, size_t n, void* stream) {
    if (n == 0) return KOKORIN_HIP_SUCCESS;
    if (!y || !x) return KOKORIN_HIP_ERROR_INVALID_VALUE;
    dim3 block(256);
    dim3 grid((n + 255) / 256);
    hipStream_t s = reinterpret_cast<hipStream_t>(stream);
    axpy_bf16_kernel<<<grid, block, 0, s>>>(
        reinterpret_cast<hip_bfloat16*>(y),
        reinterpret_cast<const hip_bfloat16*>(x),
        alpha,
        n
    );
    hipError_t err = hipGetLastError();
    if (err != hipSuccess) {
        set_hip_error(err, "axpy_bf16 launch");
        return KOKORIN_HIP_ERROR_LAUNCH_FAILED;
    }
    return KOKORIN_HIP_SUCCESS;
}

int kokorin_hip_add_bias_cols_bf16(
    void* inout,
    const void* bias,
    size_t rows,
    size_t cols,
    void* stream)
{
    if (rows == 0 || cols == 0) return KOKORIN_HIP_SUCCESS;
    if (!inout || !bias) return KOKORIN_HIP_ERROR_INVALID_VALUE;

    size_t total = rows * cols;
    dim3 block(256);
    dim3 grid((total + 255) / 256);
    hipStream_t s = reinterpret_cast<hipStream_t>(stream);

    add_bias_cols_bf16_kernel<<<grid, block, 0, s>>>(
        reinterpret_cast<hip_bfloat16*>(inout),
        reinterpret_cast<const hip_bfloat16*>(bias),
        rows,
        cols
    );

    hipError_t err = hipGetLastError();
    if (err != hipSuccess) {
        set_hip_error(err, "add_bias_cols_bf16 launch");
        return KOKORIN_HIP_ERROR_LAUNCH_FAILED;
    }
    return KOKORIN_HIP_SUCCESS;
}

int kokorin_hip_gelu_tanh_bf16(const void* a, void* c, size_t n, void* stream) {
    if (n == 0) return KOKORIN_HIP_SUCCESS;
    if (!a || !c) return KOKORIN_HIP_ERROR_INVALID_VALUE;

    dim3 block(256);
    dim3 grid((n + 255) / 256);
    hipStream_t s = reinterpret_cast<hipStream_t>(stream);

    gelu_tanh_bf16_kernel<<<grid, block, 0, s>>>(
        reinterpret_cast<const hip_bfloat16*>(a),
        reinterpret_cast<hip_bfloat16*>(c),
        n
    );

    hipError_t err = hipGetLastError();
    if (err != hipSuccess) {
        set_hip_error(err, "gelu_tanh_bf16 launch");
        return KOKORIN_HIP_ERROR_LAUNCH_FAILED;
    }
    return KOKORIN_HIP_SUCCESS;
}

int kokorin_hip_add_f32(const float* a, const float* b, float* c, size_t n, void* stream) {
    if (n == 0) return KOKORIN_HIP_SUCCESS;
    if (!a || !b || !c) return KOKORIN_HIP_ERROR_INVALID_VALUE;
    dim3 block(256);
    dim3 grid((n + 255) / 256);
    hipStream_t s = reinterpret_cast<hipStream_t>(stream);
    add_f32_kernel<<<grid, block, 0, s>>>(a, b, c, n);
    hipError_t err = hipGetLastError();
    if (err != hipSuccess) {
        set_hip_error(err, "add_f32 launch");
        return KOKORIN_HIP_ERROR_LAUNCH_FAILED;
    }
    return KOKORIN_HIP_SUCCESS;
}

int kokorin_hip_requant_q8_band(
    const void* staging_f32,
    void* dst_q8,
    size_t band_rows,
    size_t cols,
    void* stream)
{
    if (band_rows == 0 || cols == 0) return KOKORIN_HIP_SUCCESS;
    if (!staging_f32 || !dst_q8) return KOKORIN_HIP_ERROR_INVALID_VALUE;
    if (cols % Q8_0_BLOCK_ELEMS != 0) return KOKORIN_HIP_ERROR_INVALID_VALUE;

    size_t blocks_per_row = cols / Q8_0_BLOCK_ELEMS;
    size_t num_blocks = band_rows * blocks_per_row;
    dim3 block(256);
    dim3 grid((num_blocks + 255) / 256);
    hipStream_t s = reinterpret_cast<hipStream_t>(stream);

    requant_q8_0_band_kernel<<<grid, block, 0, s>>>(
        reinterpret_cast<const float*>(staging_f32),
        reinterpret_cast<uint8_t*>(dst_q8),
        band_rows,
        cols
    );

    hipError_t err = hipGetLastError();
    if (err != hipSuccess) {
        set_hip_error(err, "requant_q8_band launch");
        return KOKORIN_HIP_ERROR_LAUNCH_FAILED;
    }
    return KOKORIN_HIP_SUCCESS;
}

} // extern "C"
