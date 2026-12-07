//! GPU backend wrapper and ring-safety harness for gfx1201 (AMD Radeon RX 9070 XT, ROCm 7.1).
//!
//! Enforces strict GPU ring-safety boundaries via [`DispatchGuard`] + [`TileSpec`],
//! cooperative time-slicing via [`YieldScheduler`], device discovery/streams ([`HipDevice`], [`HipStream`]),
//! safe device memory allocations ([`GpuBuffer`]), and bounded bf16/fp32 kernel dispatches.

pub mod attn;
pub mod device;
pub mod error;
pub mod ffi;
pub mod guard;
pub mod memory;
pub mod ops;
pub mod stream;
pub mod tile;
pub mod transfer;
pub mod yield_sched;

pub use attn::{
    build_attn_tiles, tile_plan_bytes, AttnBand, AttnTilePlan, AttnTileRange, ATTN_BQ,
    ATTN_HEAD_DIM, ATTN_MODE_FULL, ATTN_MODE_IMAGE, ATTN_MODE_TEXT, ATTN_TILE_BYTES,
};
pub use device::HipDevice;
pub use error::{BackendError, RingSafetyError};
pub use ffi::HostAllocKind;
pub use guard::DispatchGuard;
pub use memory::{
    get_device_memory, query_device_memory, DeviceMemoryInfo, GpuBuffer, PinnedHostBuffer,
};
pub use ops::requant::{Q8_0_BLOCK_BYTES, Q8_0_BLOCK_ELEMS};
pub use ops::{
    add_bf16_band, add_bias_cols_bf16_offset, add_f32, attention_bf16_qkv_sections,
    attention_block_causal_bf16, attention_flash_band, attention_matmul_pv_band,
    attention_matmul_pv_band_gqa, attention_matmul_qk_band, attention_matmul_qk_band_gqa,
    attention_softmax_inplace, attention_transpose_kt_band, attention_transpose_kt_full,
    avgdown3d_f32, axpy_bf16_band, band_extract_f32, band_scatter_f32, block_causal_mask_f32_cpu,
    conv2d_1x1_f32, conv2d_3x3_pad1_f32, conv2d_3x3_stride2_f32, dequant_q8_0, dequant_q8_0_f32,
    dequant_q8_0_transpose_bf16, dupup3d_f32, gate_residual_rows_bf16, gelu_tanh_bf16, gemm_bf16,
    gemm_bf16_band, gemm_bf16_band_batched, gemm_bf16_band_offset, gemm_f32_band_offset,
    layernorm_bf16, modulation_rows_bf16, requant_q8_band_offset, requant_q8_f32_cpu, rmsnorm_bf16,
    rmsnorm_bf16_offset, rmsnorm_f32, rope_3d_bf16, rope_3d_bf16_qkv_sections_band,
    rope_tokens_bf16, rope_tokens_bf16_offset, scale_bf16, swiglu_bf16, swiglu_bf16_offset,
    transpose_bf16, upsample2x_f32, vae_attn_pv_band_f32, vae_attn_qk_band_f32,
    vae_attn_softmax_inplace_f32,
};
pub use stream::HipStream;
pub use tile::{TileSpec, BAND_MIN_RESOLUTION, MAX_ELEMS_PER_DISPATCH};
pub use transfer::{upload_file_range, DEFAULT_CHUNK_BYTES};
pub use yield_sched::{YieldScheduler, DEFAULT_YIELD_EVERY};
