#include "common.hpp"

// ----------------------------------------------------------------------------
// VAE fp32 kernels
// ----------------------------------------------------------------------------

__global__ void conv2d_3x3_pad1_f32_kernel(
    const float* __restrict__ input,
    const float* __restrict__ weight,
    const float* __restrict__ bias,
    float* __restrict__ output,
    int c_in, int c_out, int height, int width
) {
    int idx = blockIdx.x * blockDim.x + threadIdx.x;
    int total = c_out * height * width;
    if (idx >= total) return;

    int x = idx % width;
    int temp = idx / width;
    int y = temp % height;
    int oc = temp / height;

    float sum = (bias != nullptr) ? bias[oc] : 0.0f;
    int in_hw = height * width;
    const float* w_oc = weight + oc * c_in * 9;

    for (int ic = 0; ic < c_in; ++ic) {
        const float* in_ch = input + ic * in_hw;
        const float* w = w_oc + ic * 9;

        #pragma unroll
        for (int ky = 0; ky < 3; ++ky) {
            int iy = y + ky - 1;
            if (iy >= 0 && iy < height) {
                const float* in_row = in_ch + iy * width;
                #pragma unroll
                for (int kx = 0; kx < 3; ++kx) {
                    int ix = x + kx - 1;
                    if (ix >= 0 && ix < width) {
                        sum += in_row[ix] * w[ky * 3 + kx];
                    }
                }
            }
        }
    }
    output[idx] = sum;
}

__global__ void conv2d_1x1_f32_kernel(
    const float* __restrict__ input,
    const float* __restrict__ weight,
    const float* __restrict__ bias,
    float* __restrict__ output,
    int c_in, int c_out, int hw
) {
#pragma clang fp contract(off)
    int idx = blockIdx.x * blockDim.x + threadIdx.x;
    int total = c_out * hw;
    if (idx >= total) return;

    int p = idx % hw;
    int oc = idx / hw;

    float sum = (bias != nullptr) ? bias[oc] : 0.0f;
    const float* w_oc = weight + oc * c_in;

    for (int ic = 0; ic < c_in; ++ic) {
        sum += input[ic * hw + p] * w_oc[ic];
    }
    output[idx] = sum;
}

__global__ void rmsnorm_f32_kernel(
    const float* __restrict__ input,
    const float* __restrict__ gamma,
    const float* __restrict__ bias,
    float* __restrict__ output,
    int channels, int hw, float eps, int apply_silu
) {
#pragma clang fp contract(off)
    int p = blockIdx.x * blockDim.x + threadIdx.x;
    if (p >= hw) return;

    float sum_sq = 0.0f;
    for (int c = 0; c < channels; ++c) {
        float v = input[c * hw + p];
        sum_sq += v * v;
    }

    float inv_c = 1.0f / float(channels);
    float mean_sq = sum_sq * inv_c;
    float x = mean_sq + eps;
    float s0 = __fsqrt_rn(x);
    float s = 0.5f * (s0 + __fdiv_rn(x, s0));
    float inv_rms = __fdiv_rn(1.0f, s);

    for (int c = 0; c < channels; ++c) {
        float g = gamma[c];
        float b = (bias != nullptr) ? bias[c] : 0.0f;
        float val = input[c * hw + p] * inv_rms * g + b;
        if (apply_silu) {
            val = val / (1.0f + expf(-val));
        }
        output[c * hw + p] = val;
    }
}

__global__ void upsample2x_f32_kernel(
    const float* __restrict__ input,
    float* __restrict__ output,
    int channels, int in_h, int in_w
) {
    int out_h = in_h * 2;
    int out_w = in_w * 2;
    int out_hw = out_h * out_w;
    int total = channels * out_hw;

    int idx = blockIdx.x * blockDim.x + threadIdx.x;
    if (idx >= total) return;

    int p = idx % out_hw;
    int c = idx / out_hw;

    int ox = p % out_w;
    int oy = p / out_w;

    int ix = ox / 2;
    int iy = oy / 2;

    output[idx] = input[c * (in_h * in_w) + iy * in_w + ix];
}

__global__ void dupup3d_f32_kernel(
    const float* __restrict__ input,
    float* __restrict__ output,
    int in_channels, int out_channels, int in_h, int in_w,
    int factor_s, int factor_t, int repeats
) {
    int out_h = in_h * factor_s;
    int out_w = in_w * factor_s;
    int out_hw = out_h * out_w;
    int total = out_channels * out_hw;

    int idx = blockIdx.x * blockDim.x + threadIdx.x;
    if (idx >= total) return;

    int p = idx % out_hw;
    int oc = idx / out_hw;

    int c_out = p % out_w;
    int r_out = p / out_w;

    int r_in = r_out / factor_s;
    int fs_r = r_out % factor_s;

    int c_in = c_out / factor_s;
    int fs_c = c_out % factor_s;

    int ft_idx = factor_t - 1;
    int rep_idx = ((oc * factor_t + ft_idx) * factor_s + fs_r) * factor_s + fs_c;
    int ic = rep_idx / repeats;

    output[idx] = input[ic * (in_h * in_w) + r_in * in_w + c_in];
}

__global__ void conv2d_3x3_stride2_f32_kernel(
    const float* __restrict__ input,
    const float* __restrict__ weight,
    const float* __restrict__ bias,
    float* __restrict__ output,
    int c_in, int c_out, int in_rows, int in_width
) {
#pragma clang fp contract(off)
    int out_w = in_width / 2;
    int out_rows = in_rows / 2;
    int total = c_out * out_rows * out_w;

    int idx = blockIdx.x * blockDim.x + threadIdx.x;
    if (idx >= total) return;

    int x = idx % out_w;
    int temp = idx / out_w;
    int y = temp % out_rows;
    int oc = temp / out_rows;

    float acc = (bias != nullptr) ? bias[oc] : 0.0f;
    int in_hw = in_rows * in_width;
    const float* w_oc = weight + oc * c_in * 9;

    for (int ic = 0; ic < c_in; ++ic) {
        const float* in_ch = input + ic * in_hw;
        const float* w = w_oc + ic * 9;
        float part = 0.0f;
        #pragma unroll
        for (int ky = 0; ky < 3; ++ky) {
            int iy = 2 * y + ky;
            if (iy < in_rows) {
                const float* in_row = in_ch + iy * in_width;
                #pragma unroll
                for (int kx = 0; kx < 3; ++kx) {
                    int ix = 2 * x + kx;
                    if (ix < in_width) {
                        part += in_row[ix] * w[ky * 3 + kx];
                    }
                }
            }
        }
        acc += part;
    }
    output[idx] = acc;
}

__global__ void avgdown3d_f32_kernel(
    const float* __restrict__ input,
    float* __restrict__ output,
    int out_channels, int group_size, int factor_t,
    int in_rows, int in_width
) {
    int out_w = in_width / 2;
    int out_rows = in_rows / 2;
    int out_hw = out_rows * out_w;
    int total = out_channels * out_hw;

    int idx = blockIdx.x * blockDim.x + threadIdx.x;
    if (idx >= total) return;

    int x = idx % out_w;
    int temp = idx / out_w;
    int y = temp % out_rows;
    int oc = temp / out_rows;

    int in_hw = in_rows * in_width;
    float inv_group_size = 1.0f / float(group_size);
    float sum = 0.0f;
    for (int g = 0; g < group_size; ++g) {
        int k = oc * group_size + g;
        int ic;
        int fs_r;
        int fs_c;
        if (factor_t == 1) {
            ic = k / 4;
            int rem = k % 4;
            fs_r = rem / 2;
            fs_c = rem % 2;
        } else {
            ic = k / 8;
            int rem = k % 8;
            if (rem / 4 != 1) continue;
            int rem_s = rem % 4;
            fs_r = rem_s / 2;
            fs_c = rem_s % 2;
        }
        sum += input[ic * in_hw + (2 * y + fs_r) * in_width + (2 * x + fs_c)];
    }
    output[idx] = sum * inv_group_size;
}

__global__ void vae_attn_qk_band_f32_kernel(
    const float* __restrict__ q,
    const float* __restrict__ k,
    float* __restrict__ s,
    int dim, int n, int rows, float scale
) {
#pragma clang fp contract(off)
    int total = rows * n;
    int idx = blockIdx.x * blockDim.x + threadIdx.x;
    if (idx >= total) return;

    int j = idx % n;
    int i = idx / n;

    const float* q_col = q + i;
    const float* k_col = k + j;
    float dot = 0.0f;
    for (int c = 0; c < dim; ++c) {
        dot += q_col[(size_t)c * n] * k_col[(size_t)c * n];
    }
    s[idx] = dot * scale;
}

__global__ void vae_attn_softmax_inplace_f32_kernel(
    float* __restrict__ s,
    int rows,
    int n
) {
    int i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i >= rows) return;

    float* row = s + (size_t)i * n;

    float max_score = -INFINITY;
    for (int j = 0; j < n; ++j) {
        float v = row[j];
        if (v > max_score) {
            max_score = v;
        }
    }

    float sum_exp = 0.0f;
    for (int j = 0; j < n; ++j) {
        float e = expf(row[j] - max_score);
        row[j] = e;
        sum_exp += e;
    }

    float inv_sum = 1.0f / fmaxf(sum_exp, 1e-12f);
    for (int j = 0; j < n; ++j) {
        row[j] *= inv_sum;
    }
}

__global__ void vae_attn_pv_band_f32_kernel(
    const float* __restrict__ p,
    const float* __restrict__ v,
    float* __restrict__ out,
    int dim, int n, int rows
) {
#pragma clang fp contract(off)
    int total = dim * rows;
    int idx = blockIdx.x * blockDim.x + threadIdx.x;
    if (idx >= total) return;

    int i = idx % rows;
    int c = idx / rows;

    const float* p_row = p + (size_t)i * n;
    const float* v_ch = v + (size_t)c * n;
    float acc = 0.0f;
    for (int j = 0; j < n; ++j) {
        float w = p_row[j];
        if (w == 0.0f) continue;
        acc += w * v_ch[j];
    }
    out[idx] = acc;
}

__global__ void band_extract_f32_kernel(
    const float* __restrict__ full,
    float* __restrict__ band,
    int r0, int rows, int channels, int full_rows, int width
) {
    int band_hw = rows * width;
    size_t total = (size_t)channels * (size_t)band_hw;

    size_t idx = (size_t)blockIdx.x * blockDim.x + threadIdx.x;
    if (idx >= total) return;

    int x = (int)(idx % (size_t)width);
    int i = (int)((idx / (size_t)width) % (size_t)rows);
    int c = (int)(idx / (size_t)band_hw);

    band[idx] = full[((size_t)c * (size_t)full_rows + (size_t)(r0 + i)) * (size_t)width + x];
}

__global__ void band_scatter_f32_kernel(
    const float* __restrict__ band,
    float* __restrict__ full,
    int band_row_offset, int rows, int band_row_stride,
    int r0, int channels, int full_rows, int width
) {
    int band_hw = band_row_stride * width;
    size_t total = (size_t)channels * (size_t)rows * (size_t)width;

    size_t idx = (size_t)blockIdx.x * blockDim.x + threadIdx.x;
    if (idx >= total) return;

    int x = (int)(idx % (size_t)width);
    int i = (int)((idx / (size_t)width) % (size_t)rows);
    int c = (int)(idx / ((size_t)rows * (size_t)width));

    full[((size_t)c * (size_t)full_rows + (size_t)(r0 + i)) * (size_t)width + x] =
        band[(size_t)c * band_hw + (size_t)(band_row_offset + i) * width + x];
}

extern "C" {

int kokorin_hip_conv2d_3x3_pad1_f32(
    const float* input,
    const float* weight,
    const float* bias,
    float* output,
    int c_in,
    int c_out,
    int height,
    int width,
    void* stream)
{
    if (c_in <= 0 || c_out <= 0 || height <= 0 || width <= 0) return KOKORIN_HIP_SUCCESS;
    if (!input || !weight || !output) return KOKORIN_HIP_ERROR_INVALID_VALUE;

    int total = c_out * height * width;
    dim3 block(256);
    dim3 grid((total + 255) / 256);
    hipStream_t s = reinterpret_cast<hipStream_t>(stream);

    conv2d_3x3_pad1_f32_kernel<<<grid, block, 0, s>>>(
        input, weight, bias, output, c_in, c_out, height, width
    );

    hipError_t err = hipGetLastError();
    if (err != hipSuccess) {
        set_hip_error(err, "conv2d_3x3_pad1_f32 launch");
        return KOKORIN_HIP_ERROR_LAUNCH_FAILED;
    }
    return KOKORIN_HIP_SUCCESS;
}

int kokorin_hip_conv2d_1x1_f32(
    const float* input,
    const float* weight,
    const float* bias,
    float* output,
    int c_in,
    int c_out,
    int hw,
    void* stream)
{
    if (c_in <= 0 || c_out <= 0 || hw <= 0) return KOKORIN_HIP_SUCCESS;
    if (!input || !weight || !output) return KOKORIN_HIP_ERROR_INVALID_VALUE;

    int total = c_out * hw;
    dim3 block(256);
    dim3 grid((total + 255) / 256);
    hipStream_t s = reinterpret_cast<hipStream_t>(stream);

    conv2d_1x1_f32_kernel<<<grid, block, 0, s>>>(
        input, weight, bias, output, c_in, c_out, hw
    );

    hipError_t err = hipGetLastError();
    if (err != hipSuccess) {
        set_hip_error(err, "conv2d_1x1_f32 launch");
        return KOKORIN_HIP_ERROR_LAUNCH_FAILED;
    }
    return KOKORIN_HIP_SUCCESS;
}

int kokorin_hip_rmsnorm_f32(
    const float* input,
    const float* gamma,
    const float* bias,
    float* output,
    int channels,
    int hw,
    float eps,
    int apply_silu,
    void* stream)
{
    if (channels <= 0 || hw <= 0) return KOKORIN_HIP_SUCCESS;
    if (!input || !gamma || !output) return KOKORIN_HIP_ERROR_INVALID_VALUE;

    dim3 block(256);
    dim3 grid((hw + 255) / 256);
    hipStream_t s = reinterpret_cast<hipStream_t>(stream);

    rmsnorm_f32_kernel<<<grid, block, 0, s>>>(
        input, gamma, bias, output, channels, hw, eps, apply_silu
    );

    hipError_t err = hipGetLastError();
    if (err != hipSuccess) {
        set_hip_error(err, "rmsnorm_f32 launch");
        return KOKORIN_HIP_ERROR_LAUNCH_FAILED;
    }
    return KOKORIN_HIP_SUCCESS;
}

int kokorin_hip_upsample2x_f32(
    const float* input,
    float* output,
    int channels,
    int in_h,
    int in_w,
    void* stream)
{
    if (channels <= 0 || in_h <= 0 || in_w <= 0) return KOKORIN_HIP_SUCCESS;
    if (!input || !output) return KOKORIN_HIP_ERROR_INVALID_VALUE;

    int total = channels * (in_h * 2) * (in_w * 2);
    dim3 block(256);
    dim3 grid((total + 255) / 256);
    hipStream_t s = reinterpret_cast<hipStream_t>(stream);

    upsample2x_f32_kernel<<<grid, block, 0, s>>>(
        input, output, channels, in_h, in_w
    );

    hipError_t err = hipGetLastError();
    if (err != hipSuccess) {
        set_hip_error(err, "upsample2x_f32 launch");
        return KOKORIN_HIP_ERROR_LAUNCH_FAILED;
    }
    return KOKORIN_HIP_SUCCESS;
}

int kokorin_hip_dupup3d_f32(
    const float* input,
    float* output,
    int in_channels,
    int out_channels,
    int in_h,
    int in_w,
    int factor_s,
    int factor_t,
    int repeats,
    void* stream)
{
    if (in_channels <= 0 || out_channels <= 0 || in_h <= 0 || in_w <= 0 || repeats <= 0) {
        return KOKORIN_HIP_SUCCESS;
    }
    if (!input || !output) return KOKORIN_HIP_ERROR_INVALID_VALUE;

    int total = out_channels * (in_h * factor_s) * (in_w * factor_s);
    dim3 block(256);
    dim3 grid((total + 255) / 256);
    hipStream_t s = reinterpret_cast<hipStream_t>(stream);

    dupup3d_f32_kernel<<<grid, block, 0, s>>>(
        input, output, in_channels, out_channels, in_h, in_w, factor_s, factor_t, repeats
    );

    hipError_t err = hipGetLastError();
    if (err != hipSuccess) {
        set_hip_error(err, "dupup3d_f32 launch");
        return KOKORIN_HIP_ERROR_LAUNCH_FAILED;
    }
    return KOKORIN_HIP_SUCCESS;
}

int kokorin_hip_conv2d_3x3_stride2_f32(
    const float* input,
    const float* weight,
    const float* bias,
    float* output,
    int c_in,
    int c_out,
    int in_rows,
    int in_width,
    void* stream)
{
    if (c_in <= 0 || c_out <= 0 || in_rows < 2 || in_width < 2) return KOKORIN_HIP_SUCCESS;
    if (!input || !weight || !output) return KOKORIN_HIP_ERROR_INVALID_VALUE;

    int total = c_out * (in_rows / 2) * (in_width / 2);
    dim3 block(256);
    dim3 grid((total + 255) / 256);
    hipStream_t s = reinterpret_cast<hipStream_t>(stream);

    conv2d_3x3_stride2_f32_kernel<<<grid, block, 0, s>>>(
        input, weight, bias, output, c_in, c_out, in_rows, in_width
    );

    hipError_t err = hipGetLastError();
    if (err != hipSuccess) {
        set_hip_error(err, "conv2d_3x3_stride2_f32 launch");
        return KOKORIN_HIP_ERROR_LAUNCH_FAILED;
    }
    return KOKORIN_HIP_SUCCESS;
}

int kokorin_hip_avgdown3d_f32(
    const float* input,
    float* output,
    int in_channels,
    int out_channels,
    int group_size,
    int factor_t,
    int in_rows,
    int in_width,
    void* stream)
{
    if (in_channels <= 0 || out_channels <= 0 || group_size <= 0 || in_rows < 2 || in_width < 2) {
        return KOKORIN_HIP_SUCCESS;
    }
    if (!input || !output) return KOKORIN_HIP_ERROR_INVALID_VALUE;

    int out_rows = in_rows / 2;
    int out_w = in_width / 2;
    int total = out_channels * out_rows * out_w;
    dim3 block(256);
    dim3 grid((total + 255) / 256);
    hipStream_t s = reinterpret_cast<hipStream_t>(stream);

    avgdown3d_f32_kernel<<<grid, block, 0, s>>>(
        input, output, out_channels, group_size, factor_t, in_rows, in_width
    );

    hipError_t err = hipGetLastError();
    if (err != hipSuccess) {
        set_hip_error(err, "avgdown3d_f32 launch");
        return KOKORIN_HIP_ERROR_LAUNCH_FAILED;
    }
    return KOKORIN_HIP_SUCCESS;
}

int kokorin_hip_vae_attn_qk_band_f32(
    const float* q,
    const float* k,
    float* s,
    int dim,
    int n,
    int rows,
    float scale,
    void* stream)
{
    if (dim <= 0 || n <= 0 || rows <= 0) return KOKORIN_HIP_SUCCESS;
    if (!q || !k || !s) return KOKORIN_HIP_ERROR_INVALID_VALUE;

    int total = rows * n;
    dim3 block(256);
    dim3 grid((total + 255) / 256);
    hipStream_t st = reinterpret_cast<hipStream_t>(stream);

    vae_attn_qk_band_f32_kernel<<<grid, block, 0, st>>>(
        q, k, s, dim, n, rows, scale
    );

    hipError_t err = hipGetLastError();
    if (err != hipSuccess) {
        set_hip_error(err, "vae_attn_qk_band_f32 launch");
        return KOKORIN_HIP_ERROR_LAUNCH_FAILED;
    }
    return KOKORIN_HIP_SUCCESS;
}

int kokorin_hip_vae_attn_softmax_inplace_f32(
    float* s,
    int rows,
    int n,
    void* stream)
{
    if (rows <= 0 || n <= 0) return KOKORIN_HIP_SUCCESS;
    if (!s) return KOKORIN_HIP_ERROR_INVALID_VALUE;

    dim3 block(256);
    dim3 grid((rows + 255) / 256);
    hipStream_t st = reinterpret_cast<hipStream_t>(stream);

    vae_attn_softmax_inplace_f32_kernel<<<grid, block, 0, st>>>(s, rows, n);

    hipError_t err = hipGetLastError();
    if (err != hipSuccess) {
        set_hip_error(err, "vae_attn_softmax_inplace_f32 launch");
        return KOKORIN_HIP_ERROR_LAUNCH_FAILED;
    }
    return KOKORIN_HIP_SUCCESS;
}

int kokorin_hip_vae_attn_pv_band_f32(
    const float* p,
    const float* v,
    float* out,
    int dim,
    int n,
    int rows,
    void* stream)
{
    if (dim <= 0 || n <= 0 || rows <= 0) return KOKORIN_HIP_SUCCESS;
    if (!p || !v || !out) return KOKORIN_HIP_ERROR_INVALID_VALUE;

    int total = dim * rows;
    dim3 block(256);
    dim3 grid((total + 255) / 256);
    hipStream_t st = reinterpret_cast<hipStream_t>(stream);

    vae_attn_pv_band_f32_kernel<<<grid, block, 0, st>>>(p, v, out, dim, n, rows);

    hipError_t err = hipGetLastError();
    if (err != hipSuccess) {
        set_hip_error(err, "vae_attn_pv_band_f32 launch");
        return KOKORIN_HIP_ERROR_LAUNCH_FAILED;
    }
    return KOKORIN_HIP_SUCCESS;
}

int kokorin_hip_band_extract_f32(
    const float* full,
    float* band,
    int r0,
    int rows,
    int channels,
    int full_rows,
    int width,
    void* stream)
{
    if (rows <= 0 || channels <= 0 || width <= 0 || full_rows <= 0) return KOKORIN_HIP_SUCCESS;
    if (r0 < 0 || r0 + rows > full_rows) return KOKORIN_HIP_ERROR_INVALID_VALUE;
    if (!full || !band) return KOKORIN_HIP_ERROR_INVALID_VALUE;

    size_t total = (size_t)channels * rows * width;
    dim3 block(256);
    dim3 grid((unsigned)((total + 255) / 256));
    hipStream_t st = reinterpret_cast<hipStream_t>(stream);

    band_extract_f32_kernel<<<grid, block, 0, st>>>(
        full, band, r0, rows, channels, full_rows, width
    );

    hipError_t err = hipGetLastError();
    if (err != hipSuccess) {
        set_hip_error(err, "band_extract_f32 launch");
        return KOKORIN_HIP_ERROR_LAUNCH_FAILED;
    }
    return KOKORIN_HIP_SUCCESS;
}

int kokorin_hip_band_scatter_f32(
    const float* band,
    float* full,
    int band_row_offset,
    int rows,
    int band_row_stride,
    int r0,
    int channels,
    int full_rows,
    int width,
    void* stream)
{
    if (rows <= 0 || channels <= 0 || width <= 0 || full_rows <= 0) return KOKORIN_HIP_SUCCESS;
    if (r0 < 0 || r0 + rows > full_rows) return KOKORIN_HIP_ERROR_INVALID_VALUE;
    if (band_row_offset < 0 || band_row_offset + rows > band_row_stride) {
        return KOKORIN_HIP_ERROR_INVALID_VALUE;
    }
    if (!full || !band) return KOKORIN_HIP_ERROR_INVALID_VALUE;

    size_t total = (size_t)channels * rows * width;
    dim3 block(256);
    dim3 grid((unsigned)((total + 255) / 256));
    hipStream_t st = reinterpret_cast<hipStream_t>(stream);

    band_scatter_f32_kernel<<<grid, block, 0, st>>>(
        band, full, band_row_offset, rows, band_row_stride, r0, channels, full_rows, width
    );

    hipError_t err = hipGetLastError();
    if (err != hipSuccess) {
        set_hip_error(err, "band_scatter_f32 launch");
        return KOKORIN_HIP_ERROR_LAUNCH_FAILED;
    }
    return KOKORIN_HIP_SUCCESS;
}

} // extern "C"
