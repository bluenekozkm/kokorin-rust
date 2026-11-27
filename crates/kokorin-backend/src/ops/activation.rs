use crate::error::BackendError;
use crate::ffi::{
    check_hip_status, kokorin_hip_gate_residual_rows_bf16, kokorin_hip_gelu_tanh_bf16,
    kokorin_hip_swiglu_bf16,
};
use crate::memory::GpuBuffer;
use crate::stream::HipStream;
use half::bf16;
use std::ffi::{c_int, c_void};

/// Evaluates GELU (tanh approximation) elementwise on GPU.
pub fn gelu_tanh_bf16(
    a: &GpuBuffer<bf16>,
    c: &mut GpuBuffer<bf16>,
    n: usize,
    stream: Option<&HipStream>,
) -> Result<(), BackendError> {
    if a.len() < n || c.len() < n {
        return Err(BackendError::BufferSizeMismatch {
            expected: n,
            actual: a.len().min(c.len()),
        });
    }
    let stream_raw = stream.map_or(std::ptr::null_mut(), |s| s.as_raw());
    let status =
        unsafe { kokorin_hip_gelu_tanh_bf16(a.as_raw_ptr(), c.as_raw_mut_ptr(), n, stream_raw) };
    check_hip_status(status, "gelu_tanh_bf16")
}

/// Evaluates SwiGLU `(silu(gate) * up)` on GPU.
pub fn swiglu_bf16(
    gate: &GpuBuffer<bf16>,
    up: &GpuBuffer<bf16>,
    out: &mut GpuBuffer<bf16>,
    stream: Option<&HipStream>,
) -> Result<(), BackendError> {
    let n = gate.len().min(up.len()).min(out.len());
    let stream_raw = stream.map_or(std::ptr::null_mut(), |s| s.as_raw());
    let status = unsafe {
        kokorin_hip_swiglu_bf16(
            gate.as_raw_ptr(),
            up.as_raw_ptr(),
            out.as_raw_mut_ptr(),
            n,
            stream_raw,
        )
    };
    check_hip_status(status, "swiglu_bf16")
}

/// Element-offset SwiGLU over an explicit element count: computes
/// `silu(gate[gate_offset + i]) * up[up_offset + i]` for `i < n` into
/// `out[out_offset + i]`.
///
/// The decode path of the prefix KV cache runs the MLP over the compacted
/// target rows only, while the scratch MLP buffers stay sized for the full
/// sequence — the whole-buffer length that [`swiglu_bf16`] derives its `n`
/// from would re-process stale rows every block. Same kernel, pointer math
/// only.
#[allow(clippy::too_many_arguments)]
pub fn swiglu_bf16_offset(
    gate_full: &GpuBuffer<bf16>,
    gate_offset: usize,
    up_full: &GpuBuffer<bf16>,
    up_offset: usize,
    out_full: &mut GpuBuffer<bf16>,
    out_offset: usize,
    n: usize,
    stream: Option<&HipStream>,
) -> Result<(), BackendError> {
    let gate_ptr = gate_full.slice_offset(gate_offset, n)?;
    let up_ptr = up_full.slice_offset(up_offset, n)?;
    let out_ptr = out_full.slice_mut_offset(out_offset, n)?;
    let stream_raw = stream.map_or(std::ptr::null_mut(), |s| s.as_raw());
    let status = unsafe {
        kokorin_hip_swiglu_bf16(
            gate_ptr as *const c_void,
            up_ptr as *const c_void,
            out_ptr as *mut c_void,
            n,
            stream_raw,
        )
    };
    check_hip_status(status, "swiglu_bf16_offset")
}

/// Applies row-selected gated residual `x += tanh(gate_row) * residual` on GPU.
///
/// `gate2` holds two pre-tanh'd rows `[row0, row1]`; the row split follows
/// modulation rows.
pub fn gate_residual_rows_bf16(
    x: &mut GpuBuffer<bf16>,
    gate2: &GpuBuffer<bf16>,
    residual: &GpuBuffer<bf16>,
    num_tokens: usize,
    hidden_dim: usize,
    split: usize,
    stream: Option<&HipStream>,
) -> Result<(), BackendError> {
    let total = num_tokens * hidden_dim;
    if x.len() < total || residual.len() < total || gate2.len() < 2 * hidden_dim {
        return Err(BackendError::BufferSizeMismatch {
            expected: total.max(2 * hidden_dim),
            actual: x.len().min(residual.len()).min(gate2.len()),
        });
    }
    let stream_raw = stream.map_or(std::ptr::null_mut(), |s| s.as_raw());
    let status = unsafe {
        kokorin_hip_gate_residual_rows_bf16(
            x.as_raw_mut_ptr(),
            gate2.as_raw_ptr(),
            residual.as_raw_ptr(),
            num_tokens as c_int,
            hidden_dim as c_int,
            split as c_int,
            stream_raw,
        )
    };
    check_hip_status(status, "gate_residual_rows_bf16")
}
