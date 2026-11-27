use crate::error::BackendError;
use crate::ffi::{check_hip_status, kokorin_hip_rope_3d_bf16, kokorin_hip_rope_tokens_bf16};
use crate::guard::DispatchGuard;
use crate::memory::GpuBuffer;
use crate::stream::HipStream;
use crate::tile::TileSpec;
use half::bf16;
use std::ffi::{c_int, c_void};

/// Applies 3D RoPE to spatial image tokens on GPU.
#[allow(clippy::too_many_arguments)]
pub fn rope_3d_bf16(
    q: &mut GpuBuffer<bf16>,
    k: Option<&mut GpuBuffer<bf16>>,
    cos_table: &GpuBuffer<f32>,
    sin_table: &GpuBuffer<f32>,
    num_tokens: usize,
    prefix_len: usize,
    num_heads: usize,
    head_dim: usize,
    stream: Option<&HipStream>,
) -> Result<(), BackendError> {
    let k_ptr = k.map_or(std::ptr::null_mut(), |b| b.as_raw_mut_ptr());
    let stream_raw = stream.map_or(std::ptr::null_mut(), |s| s.as_raw());
    let status = unsafe {
        kokorin_hip_rope_3d_bf16(
            q.as_raw_mut_ptr(),
            k_ptr,
            cos_table.as_ptr(),
            sin_table.as_ptr(),
            num_tokens as c_int,
            prefix_len as c_int,
            num_heads as c_int,
            head_dim as c_int,
            stream_raw,
        )
    };
    check_hip_status(status, "rope_3d_bf16")
}

/// Applies per-token RoPE (adjacent-pair rotation) to every joint token on GPU.
///
/// `cos`/`sin` tables are fp32 with shape `[num_tokens, head_dim / 2]`.
/// `k` may be `None` to rotate only `q`.
#[allow(clippy::too_many_arguments)]
pub fn rope_tokens_bf16(
    q: &mut GpuBuffer<bf16>,
    k: Option<&mut GpuBuffer<bf16>>,
    cos: &GpuBuffer<f32>,
    sin: &GpuBuffer<f32>,
    num_tokens: usize,
    num_heads: usize,
    head_dim: usize,
    stream: Option<&HipStream>,
) -> Result<(), BackendError> {
    let total = num_tokens * num_heads * head_dim;
    if q.len() < total || k.as_ref().is_some_and(|k| k.len() < total) {
        return Err(BackendError::BufferSizeMismatch {
            expected: total,
            actual: q.len().min(k.map_or(q.len(), |k| k.len())),
        });
    }
    let table = num_tokens * (head_dim / 2);
    if cos.len() < table || sin.len() < table {
        return Err(BackendError::BufferSizeMismatch {
            expected: table,
            actual: cos.len().min(sin.len()),
        });
    }
    let k_ptr = k.map_or(std::ptr::null_mut(), |b| b.as_raw_mut_ptr());
    let stream_raw = stream.map_or(std::ptr::null_mut(), |s| s.as_raw());
    let status = unsafe {
        kokorin_hip_rope_tokens_bf16(
            q.as_raw_mut_ptr(),
            k_ptr,
            cos.as_ptr(),
            sin.as_ptr(),
            num_tokens as c_int,
            num_heads as c_int,
            head_dim as c_int,
            stream_raw,
        )
    };
    check_hip_status(status, "rope_tokens_bf16")
}

/// Element-offset twin of [`rope_tokens_bf16`]: rotates `num_tokens` rows of
/// `q_full`/`k_full` starting at their element offsets, indexing the fp32
/// cos/sin tables from row `table_row_offset` — the decode path rotates the
/// compacted target rows (local row `i`) with the tables of their GLOBAL
/// positions (`prefix + i`), so positional encodings stay bit-identical to
/// the uncached path. Same kernel, pointer math only.
#[allow(clippy::too_many_arguments)]
pub fn rope_tokens_bf16_offset(
    q_full: &mut GpuBuffer<bf16>,
    q_offset: usize,
    mut k_full: Option<(&mut GpuBuffer<bf16>, usize)>,
    cos_full: &GpuBuffer<f32>,
    cos_row_offset: usize,
    sin_full: &GpuBuffer<f32>,
    sin_row_offset: usize,
    num_tokens: usize,
    num_heads: usize,
    head_dim: usize,
    stream: Option<&HipStream>,
) -> Result<(), BackendError> {
    let total = num_tokens * num_heads * head_dim;
    let q_ptr = q_full.slice_mut_offset(q_offset, total)? as *mut c_void;
    let k_ptr = match k_full.as_mut() {
        Some((k, k_offset)) => k.slice_mut_offset(*k_offset, total)? as *mut c_void,
        None => std::ptr::null_mut(),
    };
    let half = head_dim / 2;
    let table = num_tokens * half;
    let cos_ptr = cos_full.slice_offset(cos_row_offset * half, table)?;
    let sin_ptr = sin_full.slice_offset(sin_row_offset * half, table)?;
    let stream_raw = stream.map_or(std::ptr::null_mut(), |s| s.as_raw());
    let status = unsafe {
        kokorin_hip_rope_tokens_bf16(
            q_ptr,
            k_ptr,
            cos_ptr,
            sin_ptr,
            num_tokens as c_int,
            num_heads as c_int,
            head_dim as c_int,
            stream_raw,
        )
    };
    check_hip_status(status, "rope_tokens_bf16_offset")
}

/// Banded 3D RoPE over one row band of the sectioned vision QKV activation.
///
/// Reuses the `kokorin_hip_rope_3d_bf16` kernel — rotate_half pairing (dims
/// `d` and `d + head_dim/2` rotate as one plane with the shared cos/sin
/// value), exactly HF `apply_rotary_pos_emb_vision` — with pointer offsets so
/// q and k stay in their sections of one `[3T, hidden]` activation buffer and
/// the fp32 cos/sin tables are indexed relative to the band start (no repack,
/// no separate kernel). Band rows < 128 via the caller's spec. `q_offset` /
/// `k_offset` are element offsets into `qkv_full` for this band's q / k rows;
/// `cos_row_offset` / `sin_row_offset` are table row offsets (rows of
/// `head_dim / 2` fp32 values).
#[allow(clippy::too_many_arguments)]
pub fn rope_3d_bf16_qkv_sections_band(
    guard: &mut DispatchGuard,
    spec: &TileSpec,
    qkv_full: &mut GpuBuffer<bf16>,
    q_offset: usize,
    k_offset: usize,
    cos_full: &GpuBuffer<f32>,
    cos_row_offset: usize,
    sin_full: &GpuBuffer<f32>,
    sin_row_offset: usize,
    band_rows: usize,
    num_heads: usize,
    head_dim: usize,
    stream: Option<&HipStream>,
) -> Result<(), BackendError> {
    let hidden = num_heads * head_dim;
    let rows_elems = band_rows * hidden;
    let half = head_dim / 2;
    let table_elems = band_rows * half;
    let q_ptr = qkv_full.slice_mut_offset(q_offset, rows_elems)?;
    let k_ptr = qkv_full.slice_mut_offset(k_offset, rows_elems)?;
    let cos_ptr = cos_full.slice_offset(cos_row_offset * half, table_elems)?;
    let sin_ptr = sin_full.slice_offset(sin_row_offset * half, table_elems)?;
    let stream_raw = stream.map_or(std::ptr::null_mut(), |s| s.as_raw());
    guard.launch_fallible(spec, || {
        let status = unsafe {
            kokorin_hip_rope_3d_bf16(
                q_ptr as *mut c_void,
                k_ptr as *mut c_void,
                cos_ptr,
                sin_ptr,
                band_rows as c_int,
                0,
                num_heads as c_int,
                head_dim as c_int,
                stream_raw,
            )
        };
        check_hip_status(status, "rope_3d_bf16_qkv_sections_band")
    })
}

// ---------------------------------------------------------------------------
// CPU Reference Implementations
// ---------------------------------------------------------------------------

// ---------------------------------------------------------------------------
// GPU Backward Ops
// ---------------------------------------------------------------------------
