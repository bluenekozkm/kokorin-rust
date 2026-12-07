use crate::error::BackendError;

pub mod activation;
pub mod attention;
pub mod elementwise;
pub mod gemm;
pub mod lora;
pub mod norm;
pub mod requant;
pub mod rope;

pub use activation::{gate_residual_rows_bf16, gelu_tanh_bf16, swiglu_bf16, swiglu_bf16_offset};
pub use attention::{
    attention_bf16_qkv_sections, attention_block_causal_bf16, attention_flash_band,
    attention_matmul_pv_band, attention_matmul_pv_band_gqa, attention_matmul_qk_band,
    attention_matmul_qk_band_gqa, attention_softmax_inplace, attention_transpose_kt_band,
    attention_transpose_kt_full, block_causal_mask_f32_cpu, vae_attn_pv_band_f32,
    vae_attn_qk_band_f32, vae_attn_softmax_inplace_f32,
};
pub use elementwise::{
    add_bf16_band, add_bias_cols_bf16_offset, add_f32, avgdown3d_f32, axpy_bf16_band,
    band_extract_f32, band_scatter_f32, conv2d_1x1_f32, conv2d_3x3_pad1_f32,
    conv2d_3x3_stride2_f32, dequant_q8_0, dequant_q8_0_f32, dequant_q8_0_transpose_bf16,
    dupup3d_f32, scale_bf16, transpose_bf16, upsample2x_f32,
};
pub use gemm::{
    gemm_bf16, gemm_bf16_band, gemm_bf16_band_batched, gemm_bf16_band_offset, gemm_f32_band_offset,
};
pub use lora::requant_q8_f32_cpu;
pub use norm::{
    layernorm_bf16, modulation_rows_bf16, rmsnorm_bf16, rmsnorm_bf16_offset, rmsnorm_f32,
};
pub use requant::{requant_q8_band_offset, Q8_0_BLOCK_BYTES, Q8_0_BLOCK_ELEMS};
pub use rope::{
    rope_3d_bf16, rope_3d_bf16_qkv_sections_band, rope_tokens_bf16, rope_tokens_bf16_offset,
};

/// Shared row-bound check for banded VAE operations: rows must be strictly positive
/// and bounded by the ring-safety tile minimum resolution limit.
pub(crate) fn check_band_rows(rows: usize) -> Result<(), BackendError> {
    if rows == 0 || rows >= crate::tile::BAND_MIN_RESOLUTION as usize {
        return Err(BackendError::InvalidDimensions(format!(
            "banded VAE op requires 1 <= rows < {}, got {rows}",
            crate::tile::BAND_MIN_RESOLUTION
        )));
    }
    Ok(())
}
