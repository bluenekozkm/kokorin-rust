#include "common.hpp"

// ---------------------------------------------------------------------------
// Fused Transformer Block Normalization & Modulation Kernels
// ---------------------------------------------------------------------------

__global__ void rmsnorm_bf16_kernel(
    const hip_bfloat16* __restrict__ x,
    const hip_bfloat16* __restrict__ weight,
    hip_bfloat16* __restrict__ out,
    int num_tokens,
    int hidden_dim,
    float eps)
{
    int tok = blockIdx.x;
    if (tok >= num_tokens) return;

    const hip_bfloat16* x_tok = x + tok * hidden_dim;
    hip_bfloat16* out_tok = out + tok * hidden_dim;

    float sum_sq = 0.0f;
    for (int d = threadIdx.x; d < hidden_dim; d += blockDim.x) {
        float val = float(x_tok[d]);
        sum_sq += val * val;
    }

    __shared__ float s_sum[256];
    s_sum[threadIdx.x] = sum_sq;
    __syncthreads();

    for (int stride = blockDim.x / 2; stride > 0; stride /= 2) {
        if (threadIdx.x < stride) {
            s_sum[threadIdx.x] += s_sum[threadIdx.x + stride];
        }
        __syncthreads();
    }

    float inv_std = rsqrtf(s_sum[0] / float(hidden_dim) + eps);

    for (int d = threadIdx.x; d < hidden_dim; d += blockDim.x) {
        float val = float(x_tok[d]);
        float w = weight ? float(weight[d]) : 1.0f;
        out_tok[d] = hip_bfloat16(val * inv_std * w);
    }
}

__global__ void modulation_rows_bf16_kernel(
    const hip_bfloat16* __restrict__ x,
    const hip_bfloat16* __restrict__ scale2,
    hip_bfloat16* __restrict__ out,
    int num_tokens,
    int hidden_dim,
    int split)
{
    size_t idx = blockIdx.x * blockDim.x + threadIdx.x;
    size_t total = (size_t)num_tokens * hidden_dim;
    if (idx < total) {
        int tok = int(idx / (size_t)hidden_dim);
        int d = int(idx % (size_t)hidden_dim);
        int row_off = (tok < split) ? hidden_dim : 0;
        float s = scale2 ? float(scale2[row_off + d]) : 0.0f;
        out[idx] = hip_bfloat16(float(x[idx]) * (1.0f + s));
    }
}

__global__ void swiglu_bf16_kernel(
    const hip_bfloat16* __restrict__ gate,
    const hip_bfloat16* __restrict__ up,
    hip_bfloat16* __restrict__ out,
    size_t n)
{
    size_t idx = blockIdx.x * blockDim.x + threadIdx.x;
    if (idx < n) {
        float g = float(gate[idx]);
        float u = float(up[idx]);
        float silu_g = g / (1.0f + expf(-g));
        out[idx] = hip_bfloat16(silu_g * u);
    }
}

__global__ void gate_residual_rows_bf16_kernel(
    hip_bfloat16* __restrict__ x,
    const hip_bfloat16* __restrict__ gate2,
    const hip_bfloat16* __restrict__ residual,
    int num_tokens,
    int hidden_dim,
    int split)
{
    size_t idx = blockIdx.x * blockDim.x + threadIdx.x;
    size_t total = (size_t)num_tokens * hidden_dim;
    if (idx < total) {
        int tok = int(idx / (size_t)hidden_dim);
        int d = int(idx % (size_t)hidden_dim);
        int row_off = (tok < split) ? hidden_dim : 0;
        float g = gate2 ? float(gate2[row_off + d]) : 1.0f;
        x[idx] = hip_bfloat16(float(x[idx]) + g * float(residual[idx]));
    }
}

__global__ void layernorm_bf16_kernel(
    const hip_bfloat16* __restrict__ x,
    hip_bfloat16* __restrict__ out,
    int num_tokens,
    int hidden_dim,
    float eps)
{
    int tok = blockIdx.x;
    if (tok >= num_tokens) return;

    const hip_bfloat16* x_tok = x + tok * hidden_dim;
    hip_bfloat16* out_tok = out + tok * hidden_dim;

    float sum = 0.0f;
    for (int d = threadIdx.x; d < hidden_dim; d += blockDim.x) {
        sum += float(x_tok[d]);
    }

    __shared__ float s_sum[256];
    s_sum[threadIdx.x] = sum;
    __syncthreads();
    for (int stride = blockDim.x / 2; stride > 0; stride /= 2) {
        if (threadIdx.x < stride) s_sum[threadIdx.x] += s_sum[threadIdx.x + stride];
        __syncthreads();
    }
    float mean = s_sum[0] / float(hidden_dim);
    __syncthreads();

    float var_sum = 0.0f;
    for (int d = threadIdx.x; d < hidden_dim; d += blockDim.x) {
        float diff = float(x_tok[d]) - mean;
        var_sum += diff * diff;
    }
    s_sum[threadIdx.x] = var_sum;
    __syncthreads();
    for (int stride = blockDim.x / 2; stride > 0; stride /= 2) {
        if (threadIdx.x < stride) s_sum[threadIdx.x] += s_sum[threadIdx.x + stride];
        __syncthreads();
    }
    float inv_std = rsqrtf(s_sum[0] / float(hidden_dim) + eps);

    for (int d = threadIdx.x; d < hidden_dim; d += blockDim.x) {
        out_tok[d] = hip_bfloat16((float(x_tok[d]) - mean) * inv_std);
    }
}

extern "C" {

int kokorin_hip_rmsnorm_bf16(
    const void* x,
    const void* weight,
    void* out,
    int num_tokens,
    int hidden_dim,
    float eps,
    void* stream)
{
    if (num_tokens <= 0 || hidden_dim <= 0) return KOKORIN_HIP_SUCCESS;
    if (!x || !out) return KOKORIN_HIP_ERROR_INVALID_VALUE;

    dim3 block(256);
    dim3 grid(num_tokens);
    hipStream_t s = reinterpret_cast<hipStream_t>(stream);

    rmsnorm_bf16_kernel<<<grid, block, 0, s>>>(
        reinterpret_cast<const hip_bfloat16*>(x),
        reinterpret_cast<const hip_bfloat16*>(weight),
        reinterpret_cast<hip_bfloat16*>(out),
        num_tokens,
        hidden_dim,
        eps
    );

    hipError_t err = hipGetLastError();
    if (err != hipSuccess) {
        set_hip_error(err, "rmsnorm_bf16 launch");
        return KOKORIN_HIP_ERROR_LAUNCH_FAILED;
    }
    return KOKORIN_HIP_SUCCESS;
}

int kokorin_hip_swiglu_bf16(
    const void* gate,
    const void* up,
    void* out,
    size_t n,
    void* stream)
{
    if (n == 0) return KOKORIN_HIP_SUCCESS;
    if (!gate || !up || !out) return KOKORIN_HIP_ERROR_INVALID_VALUE;

    dim3 block(256);
    dim3 grid((n + 255) / 256);
    hipStream_t s = reinterpret_cast<hipStream_t>(stream);

    swiglu_bf16_kernel<<<grid, block, 0, s>>>(
        reinterpret_cast<const hip_bfloat16*>(gate),
        reinterpret_cast<const hip_bfloat16*>(up),
        reinterpret_cast<hip_bfloat16*>(out),
        n
    );

    hipError_t err = hipGetLastError();
    if (err != hipSuccess) {
        set_hip_error(err, "swiglu_bf16 launch");
        return KOKORIN_HIP_ERROR_LAUNCH_FAILED;
    }
    return KOKORIN_HIP_SUCCESS;
}

int kokorin_hip_layernorm_bf16(
    const void* x,
    void* out,
    int num_tokens,
    int hidden_dim,
    float eps,
    void* stream)
{
    if (num_tokens <= 0 || hidden_dim <= 0) return KOKORIN_HIP_SUCCESS;
    if (!x || !out) return KOKORIN_HIP_ERROR_INVALID_VALUE;

    dim3 block(256);
    dim3 grid(num_tokens);
    hipStream_t s = reinterpret_cast<hipStream_t>(stream);

    layernorm_bf16_kernel<<<grid, block, 0, s>>>(
        reinterpret_cast<const hip_bfloat16*>(x),
        reinterpret_cast<hip_bfloat16*>(out),
        num_tokens,
        hidden_dim,
        eps
    );

    hipError_t err = hipGetLastError();
    if (err != hipSuccess) {
        set_hip_error(err, "layernorm_bf16 launch");
        return KOKORIN_HIP_ERROR_LAUNCH_FAILED;
    }
    return KOKORIN_HIP_SUCCESS;
}

int kokorin_hip_modulation_rows_bf16(
    const void* x,
    const void* scale2,
    void* out,
    int num_tokens,
    int hidden_dim,
    int split,
    void* stream)
{
    if (num_tokens <= 0 || hidden_dim <= 0) return KOKORIN_HIP_SUCCESS;
    if (!x || !out || !scale2) return KOKORIN_HIP_ERROR_INVALID_VALUE;

    size_t total = (size_t)num_tokens * hidden_dim;
    dim3 block(256);
    dim3 grid((total + 255) / 256);
    hipStream_t s = reinterpret_cast<hipStream_t>(stream);

    modulation_rows_bf16_kernel<<<grid, block, 0, s>>>(
        reinterpret_cast<const hip_bfloat16*>(x),
        reinterpret_cast<const hip_bfloat16*>(scale2),
        reinterpret_cast<hip_bfloat16*>(out),
        num_tokens,
        hidden_dim,
        split
    );

    hipError_t err = hipGetLastError();
    if (err != hipSuccess) {
        set_hip_error(err, "modulation_rows_bf16 launch");
        return KOKORIN_HIP_ERROR_LAUNCH_FAILED;
    }
    return KOKORIN_HIP_SUCCESS;
}

int kokorin_hip_gate_residual_rows_bf16(
    void* x,
    const void* gate2,
    const void* residual,
    int num_tokens,
    int hidden_dim,
    int split,
    void* stream)
{
    if (num_tokens <= 0 || hidden_dim <= 0) return KOKORIN_HIP_SUCCESS;
    if (!x || !residual || !gate2) return KOKORIN_HIP_ERROR_INVALID_VALUE;

    size_t total = (size_t)num_tokens * hidden_dim;
    dim3 block(256);
    dim3 grid((total + 255) / 256);
    hipStream_t s = reinterpret_cast<hipStream_t>(stream);

    gate_residual_rows_bf16_kernel<<<grid, block, 0, s>>>(
        reinterpret_cast<hip_bfloat16*>(x),
        reinterpret_cast<const hip_bfloat16*>(gate2),
        reinterpret_cast<const hip_bfloat16*>(residual),
        num_tokens,
        hidden_dim,
        split
    );

    hipError_t err = hipGetLastError();
    if (err != hipSuccess) {
        set_hip_error(err, "gate_residual_rows_bf16 launch");
        return KOKORIN_HIP_ERROR_LAUNCH_FAILED;
    }
    return KOKORIN_HIP_SUCCESS;
}

} // extern "C"

// ---------------------------------------------------------------------------
// Backward Normalization & Modulation Kernels
// ---------------------------------------------------------------------------

struct StreamWorkspace {
    void* ptr = nullptr;
    size_t bytes = 0;
};

static std::mutex g_inv_rms_mutex;
static std::unordered_map<hipStream_t, StreamWorkspace> g_inv_rms_workspaces;

static float* get_inv_rms_workspace(int num_tokens, hipStream_t stream) {
    std::lock_guard<std::mutex> lock(g_inv_rms_mutex);
    auto& ws = g_inv_rms_workspaces[stream];
    size_t needed = (size_t)num_tokens * sizeof(float);
    if (ws.bytes < needed) {
        if (ws.ptr) {
            hipFree(ws.ptr);
            track_free(ws.ptr);
            ws.ptr = nullptr;
            ws.bytes = 0;
        }
        size_t alloc_size = (needed + 65535) & ~65535;
        if (alloc_size < 1024 * 1024) alloc_size = 1024 * 1024;
        hipError_t err = hipMalloc(&ws.ptr, alloc_size);
        if (err != hipSuccess) {
            set_hip_error(err, "alloc inv_rms workspace");
            return nullptr;
        }
        track_alloc(ws.ptr, alloc_size);
        ws.bytes = alloc_size;
    }
    return reinterpret_cast<float*>(ws.ptr);
}

