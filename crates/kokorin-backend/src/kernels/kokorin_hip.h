#pragma once
#include <stddef.h>
#include <stdint.h>

#ifdef __cplusplus
extern "C" {
#endif

// Status and error codes
#define KOKORIN_HIP_SUCCESS 0
#define KOKORIN_HIP_ERROR_NO_DEVICE 1
#define KOKORIN_HIP_ERROR_INVALID_DEVICE 2
#define KOKORIN_HIP_ERROR_INVALID_VALUE 3
#define KOKORIN_HIP_ERROR_MEMORY_ALLOCATION 4
#define KOKORIN_HIP_ERROR_LAUNCH_FAILED 5
#define KOKORIN_HIP_FALLBACK 64
#define KOKORIN_HIP_ERROR_UNKNOWN 99

// Device discovery & management
int kokorin_hip_get_device_count(int* count);
int kokorin_hip_get_device_info(
    int device_id,
    char* name,
    int name_len,
    char* gcn_arch,
    int gcn_len,
    size_t* total_mem,
    size_t* free_mem,
    int* warp_size,
    int* mp_count);
int kokorin_hip_set_device(int device_id);
int kokorin_hip_device_synchronize(void);
const char* kokorin_hip_get_last_error_string(void);

// Stream management
int kokorin_hip_stream_create(void** stream);
int kokorin_hip_stream_create_non_blocking(void** stream);
int kokorin_hip_stream_destroy(void* stream);
int kokorin_hip_stream_synchronize(void* stream);

// Memory management
int kokorin_hip_malloc(void** ptr, size_t size_bytes);
int kokorin_hip_free(void* ptr);
int kokorin_hip_host_malloc(void** ptr, size_t size_bytes);
int kokorin_hip_host_free(void* ptr);
int kokorin_hip_get_device_memory(size_t* free_mem, size_t* total_mem);
size_t kokorin_hip_tracked_device_bytes(void);
int kokorin_hip_memcpy_h2d(void* dst, const void* src, size_t size_bytes, void* stream);
int kokorin_hip_memcpy_d2h(void* dst, const void* src, size_t size_bytes, void* stream);
int kokorin_hip_memcpy_d2d(void* dst, const void* src, size_t size_bytes, void* stream);

// Matrix multiplication
int kokorin_hip_gemm_bf16(const void* a, const void* b, void* c, int m, int n, int k, void* stream);
int kokorin_hip_gemm_bf16_simt(const void* a, const void* b, void* c, int m, int n, int k, void* stream);
// One strided-batched launch over `n_bands` consecutive row bands: band i computes
// c + i*band_rows*n <- (a + i*band_rows*k) x b. KOKORIN_HIP_FALLBACK when the
// library cannot serve the shape; the caller falls back to the per-band loop.
int kokorin_hip_gemm_bf16_band_batched(const void* a, const void* b, void* c, int full_m, int n, int k, int band_rows, int n_bands, void* stream);
int kokorin_hip_gemm_f32(const float* a, const float* b, float* c, int m, int n, int k, float alpha, float beta, void* stream);
// Transposed-A GEMM, bf16 twins: bf16 in/out, and bf16 in with f32
// out/accumulate (optimizer-facing gradients stay f32).
// Elementwise operations (bf16)
int kokorin_hip_add_bf16(const void* a, const void* b, void* c, size_t n, void* stream);
int kokorin_hip_axpy_bf16(void* y, const void* x, float alpha, size_t n, void* stream);
int kokorin_hip_scale_bf16(const void* a, void* c, float scale, size_t n, void* stream);
int kokorin_hip_add_bias_cols_bf16(void* inout, const void* bias, size_t rows, size_t cols, void* stream);
int kokorin_hip_gelu_tanh_bf16(const void* a, void* c, size_t n, void* stream);

// Elementwise operations (f32)
int kokorin_hip_add_f32(const float* a, const float* b, float* c, size_t n, void* stream);
// GPU Muon optimizer riders (family: hip_elementwise_bf16_f32)
// Quantization & transformation
int kokorin_hip_dequant_q8_0(const void* raw_q8, void* out_bf16, size_t num_elements, void* stream);
int kokorin_hip_dequant_q8_0_f32(const void* raw_q8, float* out_f32, size_t num_elements, void* stream);
int kokorin_hip_requant_q8_band(const void* staging_f32, void* dst_q8, size_t band_rows, size_t cols, void* stream);
int kokorin_hip_transpose_bf16(const void* in, void* out, int width, int height, void* stream);
// Fused Q8_0 dequant + transpose: raw Q8_0 bytes -> transposed bf16 matrix
// [in_features, out_features], one pass (no linear staging buffer).
int kokorin_hip_dequant_q8_0_transpose_bf16(const void* raw_q8, void* out_bf16, int in_features, int out_features, void* stream);

// Normalization & modulation
int kokorin_hip_rmsnorm_bf16(const void* x, const void* weight, void* out, int num_tokens, int hidden_dim, float eps, void* stream);
int kokorin_hip_modulation_rows_bf16(const void* x, const void* scale2, void* out, int num_tokens, int hidden_dim, int split, void* stream);
int kokorin_hip_swiglu_bf16(const void* gate, const void* up, void* out, size_t n, void* stream);
int kokorin_hip_gate_residual_rows_bf16(void* x, const void* gate2, const void* residual, int num_tokens, int hidden_dim, int split, void* stream);
int kokorin_hip_layernorm_bf16(const void* x, void* out, int num_tokens, int hidden_dim, float eps, void* stream);

// Attention & RoPE
int kokorin_hip_rope_3d_bf16(void* q, void* k, const float* cos_table, const float* sin_table, int num_tokens, int prefix_len, int num_heads, int head_dim, void* stream);
int kokorin_hip_rope_tokens_bf16(void* q, void* k, const float* cos_table, const float* sin_table, int num_tokens, int num_heads, int head_dim, void* stream);
int kokorin_hip_attention_bf16(const void* q, const void* k, const void* v, void* out, int num_tokens, int prefix_len, int num_heads, int head_dim, int is_causal, void* stream);
int kokorin_hip_attention_block_causal_bf16(const void* q, const void* k, const void* v, void* out, const int* image_ids, const unsigned char* key_valid, int num_tokens, int num_heads, int head_dim, void* stream);
int kokorin_hip_attention_flash_band(const void* q, const void* k, const void* v, void* out, const int* image_ids, const unsigned char* key_valid, const void* tiles, int num_tiles, int num_tokens, int num_heads, int head_dim, void* stream);
int kokorin_hip_attn_softmax_inplace(void* s, const int* image_ids, const unsigned char* key_valid, const void* tiles, int num_tiles, int rows, int width, int q_start, int num_heads, int head_dim, void* stream);
int kokorin_hip_attn_transpose_kt_band(const void* k, void* kt, int t_base, int rows, int num_tokens, int num_heads, int head_dim, void* stream);
int kokorin_hip_attn_matmul_qk_band(const void* q, const void* kt, void* s, int rows, int width, int q_start, int num_tokens, int num_heads, int head_dim, void* stream);
int kokorin_hip_attn_matmul_pv_band(const void* p, const void* v, void* out, int rows, int width, int q_start, int num_tokens, int num_heads, int head_dim, void* stream);
// TransA variant of the PV band op: [m, m] operand transposed, band over
// the key axis. Serves dv = P^T*dout and dk = dS^T*q (training attention
// backward). Same fallback contract as the qk/pv band wrappers.
int kokorin_hip_attn_matmul_qk_band_gqa(const void* q, const void* kt, void* s, int rows, int width, int q_start, int num_tokens, int num_q_heads, int num_kv_heads, int head_dim, void* stream);
int kokorin_hip_attn_matmul_pv_band_gqa(const void* p, const void* v, void* out, int rows, int width, int q_start, int num_tokens, int num_q_heads, int num_kv_heads, int head_dim, void* stream);

// VAE fp32 kernels
int kokorin_hip_conv2d_3x3_pad1_f32(const float* input, const float* weight, const float* bias, float* output, int c_in, int c_out, int height, int width, void* stream);
int kokorin_hip_conv2d_1x1_f32(const float* input, const float* weight, const float* bias, float* output, int c_in, int c_out, int hw, void* stream);
int kokorin_hip_rmsnorm_f32(const float* input, const float* gamma, const float* bias, float* output, int channels, int hw, float eps, int apply_silu, void* stream);
int kokorin_hip_upsample2x_f32(const float* input, float* output, int channels, int in_h, int in_w, void* stream);
int kokorin_hip_dupup3d_f32(const float* input, float* output, int in_channels, int out_channels, int in_h, int in_w, int factor_s, int factor_t, int repeats, void* stream);
int kokorin_hip_conv2d_3x3_stride2_f32(const float* input, const float* weight, const float* bias, float* output, int c_in, int c_out, int in_rows, int in_width, void* stream);
int kokorin_hip_avgdown3d_f32(const float* input, float* output, int in_channels, int out_channels, int group_size, int factor_t, int in_rows, int in_width, void* stream);
int kokorin_hip_vae_attn_qk_band_f32(const float* q, const float* k, float* s, int dim, int n, int rows, float scale, void* stream);
int kokorin_hip_vae_attn_softmax_inplace_f32(float* s, int rows, int n, void* stream);
int kokorin_hip_vae_attn_pv_band_f32(const float* p, const float* v, float* out, int dim, int n, int rows, void* stream);
int kokorin_hip_band_extract_f32(const float* full, float* band, int r0, int rows, int channels, int full_rows, int width, void* stream);
int kokorin_hip_band_scatter_f32(const float* band, float* full, int band_row_offset, int rows, int band_row_stride, int r0, int channels, int full_rows, int width, void* stream);

#ifdef __cplusplus
}
#endif
