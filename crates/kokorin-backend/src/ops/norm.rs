use crate::error::BackendError;
use crate::ffi::{
    check_hip_status, kokorin_hip_layernorm_bf16, kokorin_hip_modulation_rows_bf16,
    kokorin_hip_rmsnorm_bf16, kokorin_hip_rmsnorm_f32,
};
use crate::memory::GpuBuffer;
use crate::stream::HipStream;
use half::bf16;
use std::ffi::{c_float, c_int, c_void};

/// Evaluates RMSNorm on GPU for `x: [num_tokens, hidden_dim]`.
pub fn rmsnorm_bf16(
    x: &GpuBuffer<bf16>,
    weight: Option<&GpuBuffer<bf16>>,
    out: &mut GpuBuffer<bf16>,
    num_tokens: usize,
    hidden_dim: usize,
    eps: f32,
    stream: Option<&HipStream>,
) -> Result<(), BackendError> {
    let total = num_tokens * hidden_dim;
    if x.len() < total || out.len() < total {
        return Err(BackendError::BufferSizeMismatch {
            expected: total,
            actual: x.len().min(out.len()),
        });
    }
    if let Some(w) = weight {
        if w.len() < hidden_dim {
            return Err(BackendError::BufferSizeMismatch {
                expected: hidden_dim,
                actual: w.len(),
            });
        }
    }
    let w_ptr = weight.map_or(std::ptr::null(), |w| w.as_raw_ptr());
    let stream_raw = stream.map_or(std::ptr::null_mut(), |s| s.as_raw());
    let status = unsafe {
        kokorin_hip_rmsnorm_bf16(
            x.as_raw_ptr(),
            w_ptr,
            out.as_raw_mut_ptr(),
            num_tokens as c_int,
            hidden_dim as c_int,
            eps as c_float,
            stream_raw,
        )
    };
    check_hip_status(status, "rmsnorm_bf16")
}

/// Element-offset twin of [`rmsnorm_bf16`]: normalizes `num_tokens` rows of
/// `x_full` starting at element `x_offset` into `out_full` at `out_offset`.
///
/// Same kernel, pointer math only — the decode path of the prefix KV cache
/// writes target-row Q into the compacted buffer and target-row K straight
/// into the tail `[prefix, seq)` of the full-sequence staging buffer, where
/// the per-step Kᵀ staging reads it alongside the cached prefix head.
#[allow(clippy::too_many_arguments)]
pub fn rmsnorm_bf16_offset(
    x_full: &GpuBuffer<bf16>,
    x_offset: usize,
    weight: Option<&GpuBuffer<bf16>>,
    out_full: &mut GpuBuffer<bf16>,
    out_offset: usize,
    num_tokens: usize,
    hidden_dim: usize,
    eps: f32,
    stream: Option<&HipStream>,
) -> Result<(), BackendError> {
    let total = num_tokens * hidden_dim;
    let x_ptr = x_full.slice_offset(x_offset, total)? as *const c_void;
    let out_ptr = out_full.slice_mut_offset(out_offset, total)? as *mut c_void;
    let w_ptr = weight.map_or(std::ptr::null(), |w| w.as_raw_ptr());
    let stream_raw = stream.map_or(std::ptr::null_mut(), |s| s.as_raw());
    let status = unsafe {
        kokorin_hip_rmsnorm_bf16(
            x_ptr,
            w_ptr,
            out_ptr,
            num_tokens as c_int,
            hidden_dim as c_int,
            eps as c_float,
            stream_raw,
        )
    };
    check_hip_status(status, "rmsnorm_bf16_offset")
}

/// Evaluates RMS normalization in fp32 on GPU (with optional SiLU fusion).
#[allow(clippy::too_many_arguments)]
pub fn rmsnorm_f32(
    input: &GpuBuffer<f32>,
    gamma: &GpuBuffer<f32>,
    bias: Option<&GpuBuffer<f32>>,
    output: &mut GpuBuffer<f32>,
    channels: usize,
    hw: usize,
    eps: f32,
    apply_silu: bool,
    stream: Option<&HipStream>,
) -> Result<(), BackendError> {
    let b_ptr = bias.map_or(std::ptr::null(), |b| b.as_ptr());
    let stream_raw = stream.map_or(std::ptr::null_mut(), |s| s.as_raw());
    let status = unsafe {
        kokorin_hip_rmsnorm_f32(
            input.as_ptr(),
            gamma.as_ptr(),
            b_ptr,
            output.as_mut_ptr(),
            channels as c_int,
            hw as c_int,
            eps as c_float,
            if apply_silu { 1 } else { 0 },
            stream_raw,
        )
    };
    check_hip_status(status, "rmsnorm_f32")
}

/// Evaluates affine-free LayerNorm on bf16 GPU buffers (fp32 accumulation).
pub fn layernorm_bf16(
    x: &GpuBuffer<bf16>,
    out: &mut GpuBuffer<bf16>,
    num_tokens: usize,
    hidden_dim: usize,
    eps: f32,
    stream: Option<&HipStream>,
) -> Result<(), BackendError> {
    let total = num_tokens * hidden_dim;
    if x.len() < total || out.len() < total {
        return Err(BackendError::BufferSizeMismatch {
            expected: total,
            actual: x.len().min(out.len()),
        });
    }
    let stream_raw = stream.map_or(std::ptr::null_mut(), |s| s.as_raw());
    let status = unsafe {
        kokorin_hip_layernorm_bf16(
            x.as_raw_ptr(),
            out.as_raw_mut_ptr(),
            num_tokens as c_int,
            hidden_dim as c_int,
            eps as c_float,
            stream_raw,
        )
    };
    check_hip_status(status, "layernorm_bf16")
}

/// Applies row-selected modulation `x * (1 + scale_row)` on GPU.
///
/// `scale2` holds two rows of `hidden_dim`: `[row0, row1]`. Tokens with index
/// `< split` use `row1` (the prefix-row slot — joint layout uses row0 = temb(t)
/// for target-image tokens and row1 = temb(0) for text/condition rows; build
/// via kokorin_dit::modulation::compute_modulation_params), tokens with index
/// `>= split` use `row0` (the sampled-timestep row).
pub fn modulation_rows_bf16(
    x: &GpuBuffer<bf16>,
    scale2: &GpuBuffer<bf16>,
    out: &mut GpuBuffer<bf16>,
    num_tokens: usize,
    hidden_dim: usize,
    split: usize,
    stream: Option<&HipStream>,
) -> Result<(), BackendError> {
    let total = num_tokens * hidden_dim;
    if x.len() < total || out.len() < total || scale2.len() < 2 * hidden_dim {
        return Err(BackendError::BufferSizeMismatch {
            expected: total.max(2 * hidden_dim),
            actual: x.len().min(out.len()).min(scale2.len()),
        });
    }
    let stream_raw = stream.map_or(std::ptr::null_mut(), |s| s.as_raw());
    let status = unsafe {
        kokorin_hip_modulation_rows_bf16(
            x.as_raw_ptr(),
            scale2.as_raw_ptr(),
            out.as_raw_mut_ptr(),
            num_tokens as c_int,
            hidden_dim as c_int,
            split as c_int,
            stream_raw,
        )
    };
    check_hip_status(status, "modulation_rows_bf16")
}
