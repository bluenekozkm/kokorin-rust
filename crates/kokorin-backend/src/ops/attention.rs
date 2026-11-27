use crate::error::BackendError;
use crate::ffi::{
    check_hip_status, kokorin_hip_attention_bf16, kokorin_hip_attention_block_causal_bf16,
    kokorin_hip_attention_flash_band, kokorin_hip_attn_matmul_pv_band,
    kokorin_hip_attn_matmul_pv_band_gqa, kokorin_hip_attn_matmul_qk_band,
    kokorin_hip_attn_matmul_qk_band_gqa, kokorin_hip_attn_softmax_inplace,
    kokorin_hip_attn_transpose_kt_band,
};
use crate::guard::DispatchGuard;
use crate::memory::GpuBuffer;
use crate::ops::check_band_rows;
use crate::stream::HipStream;
use crate::tile::TileSpec;
use half::bf16;
use std::ffi::{c_float, c_int, c_void};

/// Non-causal SDPA over three contiguous `[num_tokens, hidden_dim]` sections
/// (q, then k, then v) of ONE packed device buffer, e.g. the vision tower's
/// `[3T, 1152]` QKV activation. Pointer math via [`GpuBuffer::slice_offset`]
/// only — q/k/v are never repacked.
///
/// Same kernel and semantics as [`attention_bf16`] (dynamic
/// `rsqrtf(head_dim)` scale, online softmax, token-major `[T, H*D]` layout);
/// `prefix_len` equals `num_tokens` so the causal guard is fully open.
#[allow(clippy::too_many_arguments)]
pub fn attention_bf16_qkv_sections(
    qkv: &GpuBuffer<bf16>,
    out: &mut GpuBuffer<bf16>,
    num_tokens: usize,
    hidden_dim: usize,
    num_heads: usize,
    head_dim: usize,
    stream: Option<&HipStream>,
) -> Result<(), BackendError> {
    if num_heads * head_dim != hidden_dim {
        return Err(BackendError::InvalidDimensions(format!(
            "attention_bf16_qkv_sections: heads ({num_heads}) * head_dim ({head_dim}) != hidden_dim ({hidden_dim})"
        )));
    }
    let section = num_tokens * hidden_dim;
    let q_ptr = qkv.slice_offset(0, section)?;
    let k_ptr = qkv.slice_offset(section, section)?;
    let v_ptr = qkv.slice_offset(2 * section, section)?;
    if out.len() < section {
        return Err(BackendError::BufferSizeMismatch {
            expected: section,
            actual: out.len(),
        });
    }
    let stream_raw = stream.map_or(std::ptr::null_mut(), |s| s.as_raw());
    let status = unsafe {
        kokorin_hip_attention_bf16(
            q_ptr as *const c_void,
            k_ptr as *const c_void,
            v_ptr as *const c_void,
            out.as_raw_mut_ptr(),
            num_tokens as c_int,
            num_tokens as c_int,
            num_heads as c_int,
            head_dim as c_int,
            0,
            stream_raw,
        )
    };
    check_hip_status(status, "attention_bf16_qkv_sections")
}

/// Block-causal attention on the joint sequence: token `i` attends to key `j`
/// when `i >= j`, or when both share the same positive `image_ids` entry, and
/// always only when `key_valid[j]` is set (when supplied).
#[allow(clippy::too_many_arguments)]
pub fn attention_block_causal_bf16(
    q: &GpuBuffer<bf16>,
    k: &GpuBuffer<bf16>,
    v: &GpuBuffer<bf16>,
    out: &mut GpuBuffer<bf16>,
    image_ids: Option<&GpuBuffer<i32>>,
    key_valid: Option<&GpuBuffer<u8>>,
    num_tokens: usize,
    num_heads: usize,
    head_dim: usize,
    stream: Option<&HipStream>,
) -> Result<(), BackendError> {
    let total = num_tokens * num_heads * head_dim;
    if q.len() < total || k.len() < total || v.len() < total || out.len() < total {
        return Err(BackendError::BufferSizeMismatch {
            expected: total,
            actual: q.len().min(k.len()).min(v.len()).min(out.len()),
        });
    }
    if image_ids.is_some_and(|b| b.len() < num_tokens)
        || key_valid.is_some_and(|b| b.len() < num_tokens)
    {
        return Err(BackendError::BufferSizeMismatch {
            expected: num_tokens,
            actual: image_ids
                .map_or(usize::MAX, |b| b.len())
                .min(key_valid.map_or(usize::MAX, |b| b.len())),
        });
    }
    let ids_ptr = image_ids.map_or(std::ptr::null(), |b| b.as_raw_ptr() as *const c_int);
    let valid_ptr = key_valid.map_or(std::ptr::null(), |b| b.as_raw_ptr() as *const u8);
    let stream_raw = stream.map_or(std::ptr::null_mut(), |s| s.as_raw());
    let status = unsafe {
        kokorin_hip_attention_block_causal_bf16(
            q.as_raw_ptr(),
            k.as_raw_ptr(),
            v.as_raw_ptr(),
            out.as_raw_mut_ptr(),
            ids_ptr,
            valid_ptr,
            num_tokens as c_int,
            num_heads as c_int,
            head_dim as c_int,
            stream_raw,
        )
    };
    check_hip_status(status, "attention_block_causal_bf16")
}

/// WMMA flash attention over one query band, guarded per launch.
/// Reads post-RoPE `q`/`k`/`v` ([tokens, heads*head_dim] row-major bf16),
/// writes `out` rows `[spec.start_row .. start_row+rows)`.
///
/// * `tiles` — the flat device-resident `AttnTileRange` table
///   (see `crate::attn`, 16 bytes per tile), `tile_offset` slices this band's portion.
/// * `image_ids` may be null (only mode-2 fallback needs it); `key_valid` may
///   be null in production (all keys valid ⇒ zero predicate work).
/// * `head_dim` must be 128 — the WMMA kernel is compiled for that geometry;
///   anything else fails loud instead of silently falling back.
#[allow(clippy::too_many_arguments)]
pub fn attention_flash_band(
    guard: &mut DispatchGuard,
    spec: &TileSpec,
    q: &GpuBuffer<bf16>,
    k: &GpuBuffer<bf16>,
    v: &GpuBuffer<bf16>,
    out: &mut GpuBuffer<bf16>,
    image_ids: Option<&GpuBuffer<i32>>,
    key_valid: Option<&GpuBuffer<u8>>,
    tiles: &GpuBuffer<u8>,
    tile_offset: usize,
    tile_count: usize,
    num_tokens: usize,
    num_heads: usize,
    head_dim: usize,
    stream: Option<&HipStream>,
) -> Result<(), BackendError> {
    let total = num_tokens * num_heads * head_dim;
    if q.len() < total || k.len() < total || v.len() < total || out.len() < total {
        return Err(BackendError::BufferSizeMismatch {
            expected: total,
            actual: q.len().min(k.len()).min(v.len()).min(out.len()),
        });
    }
    if image_ids.is_some_and(|b| b.len() < num_tokens)
        || key_valid.is_some_and(|b| b.len() < num_tokens)
    {
        return Err(BackendError::BufferSizeMismatch {
            expected: num_tokens,
            actual: image_ids
                .map_or(usize::MAX, |b| b.len())
                .min(key_valid.map_or(usize::MAX, |b| b.len())),
        });
    }
    if head_dim != crate::attn::ATTN_HEAD_DIM {
        return Err(BackendError::InvalidDimensions(format!(
            "flash attention requires head_dim {}, got {head_dim}",
            crate::attn::ATTN_HEAD_DIM
        )));
    }
    let need_bytes = (tile_offset + tile_count) * crate::attn::ATTN_TILE_BYTES;
    if tiles.len() < need_bytes {
        return Err(BackendError::BufferSizeMismatch {
            expected: need_bytes,
            actual: tiles.len(),
        });
    }

    let ids_ptr = image_ids.map_or(std::ptr::null(), |b| b.as_raw_ptr() as *const c_int);
    let valid_ptr = key_valid.map_or(std::ptr::null(), |b| b.as_raw_ptr() as *const u8);
    let tiles_ptr = tiles.slice_offset(
        tile_offset * crate::attn::ATTN_TILE_BYTES,
        tile_count * crate::attn::ATTN_TILE_BYTES,
    )? as *const c_void;
    let stream_raw = stream.map_or(std::ptr::null_mut(), |s| s.as_raw());

    guard.launch_fallible(spec, || {
        let status = unsafe {
            kokorin_hip_attention_flash_band(
                q.as_raw_ptr(),
                k.as_raw_ptr(),
                v.as_raw_ptr(),
                out.as_raw_mut_ptr(),
                ids_ptr,
                valid_ptr,
                tiles_ptr,
                tile_count as c_int,
                num_tokens as c_int,
                num_heads as c_int,
                head_dim as c_int,
                stream_raw,
            )
        };
        check_hip_status(status, "attention_flash_band")
    })
}

/// Stages `K^T` for the materialised attention path:
/// `(tokens, heads*head_dim)` → `(heads, head_dim, tokens)`, one guarded
/// banded launch per `< BAND_MIN_RESOLUTION` token rows.
#[allow(clippy::too_many_arguments)]
pub fn attention_transpose_kt_band(
    guard: &mut DispatchGuard,
    spec: &TileSpec,
    k: &GpuBuffer<bf16>,
    kt: &mut GpuBuffer<bf16>,
    t_base: usize,
    rows: usize,
    num_tokens: usize,
    num_heads: usize,
    head_dim: usize,
    stream: Option<&HipStream>,
) -> Result<(), BackendError> {
    let total = num_tokens * num_heads * head_dim;
    if k.len() < total || kt.len() < total {
        return Err(BackendError::BufferSizeMismatch {
            expected: total,
            actual: k.len().min(kt.len()),
        });
    }
    if head_dim != crate::attn::ATTN_HEAD_DIM {
        return Err(BackendError::InvalidDimensions(format!(
            "materialised attention requires head_dim {}, got {head_dim}",
            crate::attn::ATTN_HEAD_DIM
        )));
    }
    let stream_raw = stream.map_or(std::ptr::null_mut(), |s| s.as_raw());
    guard.launch_fallible(spec, || {
        let status = unsafe {
            kokorin_hip_attn_transpose_kt_band(
                k.as_raw_ptr(),
                kt.as_raw_mut_ptr(),
                t_base as c_int,
                rows as c_int,
                num_tokens as c_int,
                num_heads as c_int,
                head_dim as c_int,
                stream_raw,
            )
        };
        check_hip_status(status, "attention_transpose_kt_band")
    })
}

/// Stages the whole-sequence `K^T` for the materialised attention path in
/// O(1) launches: `(tokens, heads*head_dim)` → `(heads, head_dim, tokens)`,
/// same kernel and layout as [`attention_transpose_kt_band`], but with
/// `t_base = 0` and `rows = num_tokens` slices instead of one launch per
/// `< 128`-row band.
///
/// Per-dispatch work is bounded explicitly instead of through the band rule:
/// each launch moves at most [`MAX_ELEMS_PER_DISPATCH`] elements (one slice),
/// mirroring the bounded-op treatment of `transpose_bf16` / `dequant_q8_0`
/// (a full Kᵀ slice is a fixed ~64 MiB memory-bound transpose, measured at
/// 0.05 ms per 127-row band-equivalent on the reference machine). The slice
/// loop only engages beyond that cap (≥ 16384 tokens at the reference hidden
/// dim — 10+ reference images).
#[allow(clippy::too_many_arguments)]
pub fn attention_transpose_kt_full(
    k: &GpuBuffer<bf16>,
    kt: &mut GpuBuffer<bf16>,
    num_tokens: usize,
    num_heads: usize,
    head_dim: usize,
    stream: Option<&HipStream>,
) -> Result<(), BackendError> {
    let total = num_tokens * num_heads * head_dim;
    if k.len() < total || kt.len() < total {
        return Err(BackendError::BufferSizeMismatch {
            expected: total,
            actual: k.len().min(kt.len()),
        });
    }
    if head_dim != crate::attn::ATTN_HEAD_DIM {
        return Err(BackendError::InvalidDimensions(format!(
            "materialised attention requires head_dim {}, got {head_dim}",
            crate::attn::ATTN_HEAD_DIM
        )));
    }
    let hidden = num_heads * head_dim;
    let rows_per_launch =
        (crate::tile::MAX_ELEMS_PER_DISPATCH / hidden.max(1)).clamp(1, num_tokens.max(1));
    let stream_raw = stream.map_or(std::ptr::null_mut(), |s| s.as_raw());
    let mut t_base = 0usize;
    while t_base < num_tokens {
        let rows = rows_per_launch.min(num_tokens - t_base);
        let status = unsafe {
            kokorin_hip_attn_transpose_kt_band(
                k.as_raw_ptr(),
                kt.as_raw_mut_ptr(),
                t_base as c_int,
                rows as c_int,
                num_tokens as c_int,
                num_heads as c_int,
                head_dim as c_int,
                stream_raw,
            )
        };
        check_hip_status(status, "attention_transpose_kt_full")?;
        t_base += rows;
    }
    Ok(())
}

/// In-place softmax `S → P` over one query band of the materialised
/// attention path, applying the band-causal bounds from the resident
/// `AttnTileRange` table (`tile_offset` slices this band's portion).
#[allow(clippy::too_many_arguments)]
pub fn attention_softmax_inplace(
    guard: &mut DispatchGuard,
    spec: &TileSpec,
    s: &mut GpuBuffer<bf16>,
    image_ids: Option<&GpuBuffer<i32>>,
    key_valid: Option<&GpuBuffer<u8>>,
    tiles: &GpuBuffer<u8>,
    tile_offset: usize,
    tile_count: usize,
    rows: usize,
    width: usize,
    q_start: usize,
    num_heads: usize,
    head_dim: usize,
    stream: Option<&HipStream>,
) -> Result<(), BackendError> {
    if s.len() < num_heads * rows * width {
        return Err(BackendError::BufferSizeMismatch {
            expected: num_heads * rows * width,
            actual: s.len(),
        });
    }
    let need_bytes = (tile_offset + tile_count) * crate::attn::ATTN_TILE_BYTES;
    if tiles.len() < need_bytes {
        return Err(BackendError::BufferSizeMismatch {
            expected: need_bytes,
            actual: tiles.len(),
        });
    }
    if image_ids.is_some_and(|b| b.len() < q_start + rows)
        || key_valid.is_some_and(|b| b.len() < width)
    {
        return Err(BackendError::BufferSizeMismatch {
            expected: (q_start + rows).max(width),
            actual: image_ids
                .map_or(usize::MAX, |b| b.len())
                .min(key_valid.map_or(usize::MAX, |b| b.len())),
        });
    }
    if head_dim != crate::attn::ATTN_HEAD_DIM {
        return Err(BackendError::InvalidDimensions(format!(
            "materialised attention requires head_dim {}, got {head_dim}",
            crate::attn::ATTN_HEAD_DIM
        )));
    }
    let ids_ptr = image_ids.map_or(std::ptr::null(), |b| b.as_raw_ptr() as *const c_int);
    let valid_ptr = key_valid.map_or(std::ptr::null(), |b| b.as_raw_ptr() as *const u8);
    let tiles_ptr = tiles.slice_offset(
        tile_offset * crate::attn::ATTN_TILE_BYTES,
        tile_count * crate::attn::ATTN_TILE_BYTES,
    )? as *const c_void;
    let stream_raw = stream.map_or(std::ptr::null_mut(), |s| s.as_raw());
    guard.launch_fallible(spec, || {
        let status = unsafe {
            kokorin_hip_attn_softmax_inplace(
                s.as_raw_mut_ptr(),
                ids_ptr,
                valid_ptr,
                tiles_ptr,
                tile_count as c_int,
                rows as c_int,
                width as c_int,
                q_start as c_int,
                num_heads as c_int,
                head_dim as c_int,
                stream_raw,
            )
        };
        check_hip_status(status, "attention_softmax_inplace")
    })
}

/// Strided-batched `S[h] = Q_band[h] · Kt[h]ᵀ` through hipBLASLt.
///
/// Returns `Ok(true)` when the library served the launch and `Ok(false)`
/// when it cannot (no `libhipblaslt`, no algo for this shape, dispatch
/// failure) — the caller must run the flash kernel for this band instead.
#[allow(clippy::too_many_arguments)]
pub fn attention_matmul_qk_band(
    guard: &mut DispatchGuard,
    spec: &TileSpec,
    q: &GpuBuffer<bf16>,
    kt: &GpuBuffer<bf16>,
    s: &mut GpuBuffer<bf16>,
    rows: usize,
    width: usize,
    q_start: usize,
    num_tokens: usize,
    num_heads: usize,
    head_dim: usize,
    stream: Option<&HipStream>,
) -> Result<bool, BackendError> {
    let total = num_tokens * num_heads * head_dim;
    if q.len() < total || kt.len() < total || s.len() < num_heads * rows * width {
        return Err(BackendError::BufferSizeMismatch {
            expected: total.max(num_heads * rows * width),
            actual: q.len().min(kt.len()).min(s.len()),
        });
    }
    let stream_raw = stream.map_or(std::ptr::null_mut(), |s| s.as_raw());
    guard.launch_fallible(spec, || {
        let status = unsafe {
            kokorin_hip_attn_matmul_qk_band(
                q.as_raw_ptr(),
                kt.as_raw_ptr(),
                s.as_raw_mut_ptr(),
                rows as c_int,
                width as c_int,
                q_start as c_int,
                num_tokens as c_int,
                num_heads as c_int,
                head_dim as c_int,
                stream_raw,
            )
        };
        match status {
            crate::ffi::KOKORIN_HIP_SUCCESS => Ok(true),
            crate::ffi::KOKORIN_HIP_FALLBACK => Ok(false),
            _ => {
                check_hip_status(status, "attention_matmul_qk_band")?;
                Ok(true)
            }
        }
    })
}

/// Strided-batched `O_band[h] = P[h] · V[h]` through hipBLASLt, writing the
/// joint output rows directly. Same `Ok(false)` fallback contract as
/// [`attention_matmul_qk_band`].
#[allow(clippy::too_many_arguments)]
pub fn attention_matmul_pv_band(
    guard: &mut DispatchGuard,
    spec: &TileSpec,
    p: &GpuBuffer<bf16>,
    v: &GpuBuffer<bf16>,
    out: &mut GpuBuffer<bf16>,
    rows: usize,
    width: usize,
    q_start: usize,
    num_tokens: usize,
    num_heads: usize,
    head_dim: usize,
    stream: Option<&HipStream>,
) -> Result<bool, BackendError> {
    let total = num_tokens * num_heads * head_dim;
    if p.len() < num_heads * rows * width || v.len() < total || out.len() < total {
        return Err(BackendError::BufferSizeMismatch {
            expected: total.max(num_heads * rows * width),
            actual: p.len().min(v.len()).min(out.len()),
        });
    }
    let stream_raw = stream.map_or(std::ptr::null_mut(), |s| s.as_raw());
    guard.launch_fallible(spec, || {
        let status = unsafe {
            kokorin_hip_attn_matmul_pv_band(
                p.as_raw_ptr(),
                v.as_raw_ptr(),
                out.as_raw_mut_ptr(),
                rows as c_int,
                width as c_int,
                q_start as c_int,
                num_tokens as c_int,
                num_heads as c_int,
                head_dim as c_int,
                stream_raw,
            )
        };
        match status {
            crate::ffi::KOKORIN_HIP_SUCCESS => Ok(true),
            crate::ffi::KOKORIN_HIP_FALLBACK => Ok(false),
            _ => {
                check_hip_status(status, "attention_matmul_pv_band")?;
                Ok(true)
            }
        }
    })
}

/// GQA strided-batched `S[h] = Q_band[h] · Kt[h/group]ᵀ` through hipBLASLt.
///
/// GQA variant of [`attention_matmul_qk_band`]: `num_q_heads` query heads
/// share `num_kv_heads` Kᵀ sections (`kv_head = q_head / group_size`, group
/// size = `num_q_heads / num_kv_heads`); one batched GEMM per KV group with
/// that group's Kᵀ section broadcast across its query heads (batch stride 0).
/// `S` is laid out `[num_q_heads][rows][width]` exactly like the MHA path, so
/// [`attention_softmax_inplace`] consumes it unchanged. Same `Ok(false)`
/// fallback contract as the MHA entries.
#[allow(clippy::too_many_arguments)]
pub fn attention_matmul_qk_band_gqa(
    guard: &mut DispatchGuard,
    spec: &TileSpec,
    q: &GpuBuffer<bf16>,
    kt: &GpuBuffer<bf16>,
    s: &mut GpuBuffer<bf16>,
    rows: usize,
    width: usize,
    q_start: usize,
    num_tokens: usize,
    num_q_heads: usize,
    num_kv_heads: usize,
    head_dim: usize,
    stream: Option<&HipStream>,
) -> Result<bool, BackendError> {
    if num_q_heads == 0 || num_kv_heads == 0 || !num_q_heads.is_multiple_of(num_kv_heads) {
        return Err(BackendError::InvalidDimensions(format!(
            "GQA requires num_q_heads ({num_q_heads}) divisible by num_kv_heads ({num_kv_heads})"
        )));
    }
    if head_dim != crate::attn::ATTN_HEAD_DIM {
        return Err(BackendError::InvalidDimensions(format!(
            "materialised attention requires head_dim {}, got {head_dim}",
            crate::attn::ATTN_HEAD_DIM
        )));
    }
    let q_total = num_tokens * num_q_heads * head_dim;
    let kt_total = num_tokens * num_kv_heads * head_dim;
    let s_need = num_q_heads * rows * width;
    if q.len() < q_total || kt.len() < kt_total || s.len() < s_need {
        return Err(BackendError::BufferSizeMismatch {
            expected: q_total.max(kt_total).max(s_need),
            actual: q.len().min(kt.len()).min(s.len()),
        });
    }
    let stream_raw = stream.map_or(std::ptr::null_mut(), |s| s.as_raw());
    guard.launch_fallible(spec, || {
        let status = unsafe {
            kokorin_hip_attn_matmul_qk_band_gqa(
                q.as_raw_ptr(),
                kt.as_raw_ptr(),
                s.as_raw_mut_ptr(),
                rows as c_int,
                width as c_int,
                q_start as c_int,
                num_tokens as c_int,
                num_q_heads as c_int,
                num_kv_heads as c_int,
                head_dim as c_int,
                stream_raw,
            )
        };
        match status {
            crate::ffi::KOKORIN_HIP_SUCCESS => Ok(true),
            crate::ffi::KOKORIN_HIP_FALLBACK => Ok(false),
            _ => {
                check_hip_status(status, "attention_matmul_qk_band_gqa")?;
                Ok(true)
            }
        }
    })
}

/// GQA strided-batched `O_band[h] = P[h] · V[h/group]` through hipBLASLt,
/// writing the joint output rows directly. Each KV group's V column slice
/// (`ld = num_kv_heads * head_dim`) is broadcast across the group's query
/// heads (batch stride 0). Same `Ok(false)` fallback contract as
/// [`attention_matmul_qk_band_gqa`].
#[allow(clippy::too_many_arguments)]
pub fn attention_matmul_pv_band_gqa(
    guard: &mut DispatchGuard,
    spec: &TileSpec,
    p: &GpuBuffer<bf16>,
    v: &GpuBuffer<bf16>,
    out: &mut GpuBuffer<bf16>,
    rows: usize,
    width: usize,
    q_start: usize,
    num_tokens: usize,
    num_q_heads: usize,
    num_kv_heads: usize,
    head_dim: usize,
    stream: Option<&HipStream>,
) -> Result<bool, BackendError> {
    if num_q_heads == 0 || num_kv_heads == 0 || !num_q_heads.is_multiple_of(num_kv_heads) {
        return Err(BackendError::InvalidDimensions(format!(
            "GQA requires num_q_heads ({num_q_heads}) divisible by num_kv_heads ({num_kv_heads})"
        )));
    }
    if head_dim != crate::attn::ATTN_HEAD_DIM {
        return Err(BackendError::InvalidDimensions(format!(
            "materialised attention requires head_dim {}, got {head_dim}",
            crate::attn::ATTN_HEAD_DIM
        )));
    }
    let q_total = num_tokens * num_q_heads * head_dim;
    let v_total = num_tokens * num_kv_heads * head_dim;
    let p_need = num_q_heads * rows * width;
    if p.len() < p_need || v.len() < v_total || out.len() < q_total {
        return Err(BackendError::BufferSizeMismatch {
            expected: q_total.max(v_total).max(p_need),
            actual: p.len().min(v.len()).min(out.len()),
        });
    }
    let stream_raw = stream.map_or(std::ptr::null_mut(), |s| s.as_raw());
    guard.launch_fallible(spec, || {
        let status = unsafe {
            kokorin_hip_attn_matmul_pv_band_gqa(
                p.as_raw_ptr(),
                v.as_raw_ptr(),
                out.as_raw_mut_ptr(),
                rows as c_int,
                width as c_int,
                q_start as c_int,
                num_tokens as c_int,
                num_q_heads as c_int,
                num_kv_heads as c_int,
                head_dim as c_int,
                stream_raw,
            )
        };
        match status {
            crate::ffi::KOKORIN_HIP_SUCCESS => Ok(true),
            crate::ffi::KOKORIN_HIP_FALLBACK => Ok(false),
            _ => {
                check_hip_status(status, "attention_matmul_pv_band_gqa")?;
                Ok(true)
            }
        }
    })
}

/// One band of planar SDPA query-key dot products: `s[i, j] = scale * sum_c Q[c, q0 + i] * K[c, j]`.
/// `qkv` holds the planar `[dim, n]` Q, K, V slices at element
/// offset `q_offset` and K at `k_offset` (= `dim * n` for the standard q/k/v packing)
/// — pointer math only, no repack, mirroring [`attention_bf16_qkv_sections`].
#[allow(clippy::too_many_arguments)]
pub fn vae_attn_qk_band_f32(
    qkv: &GpuBuffer<f32>,
    q_offset: usize,
    k_offset: usize,
    s: &mut GpuBuffer<f32>,
    dim: usize,
    n: usize,
    rows: usize,
    scale: f32,
    stream: Option<&HipStream>,
) -> Result<(), BackendError> {
    check_band_rows(rows)?;
    if q_offset + rows > n {
        return Err(BackendError::InvalidDimensions(format!(
            "vae_attn_qk_band_f32: q_offset + rows ({q_offset} + {rows}) exceeds n ({n})"
        )));
    }
    let plane = dim.checked_mul(n).ok_or_else(|| {
        BackendError::InvalidDimensions(format!(
            "vae_attn_qk_band_f32: dim*n overflows ({dim}x{n})"
        ))
    })?;
    let expected_s = rows * n;
    if qkv.len() < k_offset + plane || s.len() < expected_s {
        return Err(BackendError::BufferSizeMismatch {
            expected: (k_offset + plane).max(expected_s),
            actual: qkv.len().min(s.len()),
        });
    }
    let q_ptr = qkv.slice_offset(q_offset, plane.saturating_sub(q_offset))?;
    let k_ptr = qkv.slice_offset(k_offset, plane)?;
    let stream_raw = stream.map_or(std::ptr::null_mut(), |s| s.as_raw());
    let status = unsafe {
        crate::ffi::kokorin_hip_vae_attn_qk_band_f32(
            q_ptr,
            k_ptr,
            s.as_mut_ptr(),
            dim as c_int,
            n as c_int,
            rows as c_int,
            scale as c_float,
            stream_raw,
        )
    };
    check_hip_status(status, "vae_attn_qk_band_f32")
}

/// In-place row softmax over one score band `[rows, n]` (rows < 128), with
/// the exact CPU op order: max, exp(s - max), sequential sum, 1e-12 floor,
/// multiply by 1/sum.
pub fn vae_attn_softmax_inplace_f32(
    s: &mut GpuBuffer<f32>,
    rows: usize,
    n: usize,
    stream: Option<&HipStream>,
) -> Result<(), BackendError> {
    check_band_rows(rows)?;
    let expected = rows * n;
    if s.len() < expected {
        return Err(BackendError::BufferSizeMismatch {
            expected,
            actual: s.len(),
        });
    }
    let stream_raw = stream.map_or(std::ptr::null_mut(), |s| s.as_raw());
    let status = unsafe {
        crate::ffi::kokorin_hip_vae_attn_softmax_inplace_f32(
            s.as_mut_ptr(),
            rows as c_int,
            n as c_int,
            stream_raw,
        )
    };
    check_hip_status(status, "vae_attn_softmax_inplace_f32")
}

/// One band of planar SDPA value weighting: `out[c, i] = sum_j P[i, j] * V[c, j]`.
/// `p` is the softmaxed band `[rows, n]`; `v_buf` holds the planar `[dim, n]` V slice at
/// element offset `v_offset` (the qkv buffer's third section); `out` receives
/// the planar `[dim, rows]` band of the attention output.
#[allow(clippy::too_many_arguments)]
pub fn vae_attn_pv_band_f32(
    p: &GpuBuffer<f32>,
    v_buf: &GpuBuffer<f32>,
    v_offset: usize,
    out: &mut GpuBuffer<f32>,
    dim: usize,
    n: usize,
    rows: usize,
    stream: Option<&HipStream>,
) -> Result<(), BackendError> {
    check_band_rows(rows)?;
    let plane = dim.checked_mul(n).ok_or_else(|| {
        BackendError::InvalidDimensions(format!(
            "vae_attn_pv_band_f32: dim*n overflows ({dim}x{n})"
        ))
    })?;
    let expected_p = rows * n;
    let expected_out = dim * rows;
    if p.len() < expected_p || v_buf.len() < v_offset + plane || out.len() < expected_out {
        return Err(BackendError::BufferSizeMismatch {
            expected: expected_p.max(v_offset + plane).max(expected_out),
            actual: p.len().min(v_buf.len()).min(out.len()),
        });
    }
    let v_ptr = v_buf.slice_offset(v_offset, plane)?;
    let stream_raw = stream.map_or(std::ptr::null_mut(), |s| s.as_raw());
    let status = unsafe {
        crate::ffi::kokorin_hip_vae_attn_pv_band_f32(
            p.as_ptr(),
            v_ptr,
            out.as_mut_ptr(),
            dim as c_int,
            n as c_int,
            rows as c_int,
            stream_raw,
        )
    };
    check_hip_status(status, "vae_attn_pv_band_f32")
}

// ---------------------------------------------------------------------------
// CPU Reference Implementations
// ---------------------------------------------------------------------------

// ---------------------------------------------------------------------------
// GPU Attention Operators
// ---------------------------------------------------------------------------

/// Host CPU oracle of [`block_causal_mask_f32`]: applies the exact three
/// mask rules of the joint-sequence kernel in place on a `[heads, seq, seq]`
/// score tensor.
///
/// - rule 1 (block-causal): `i < prefix_len && j >= prefix_len -> -1e20`
///   (text queries cannot attend image keys).
/// - rule 2 (pad masking): `text_len <= j < prefix_len -> -1e20` for ALL
///   queries (zero-padded text keys are invisible to everyone).
/// - rule 3 (text causal): `i < prefix_len && j > i -> -1e20`
///   (text queries cannot attend future text keys).
///
/// Image rows stay bidirectional over the single image block (the joint
/// layout has exactly one target block, so no cross-block term exists
/// today). With the default `text_len == prefix_len` (no padding) rule 2 is
/// vacuous and the oracle reduces to block-causal + text-causal masking.
///
/// Rejection contract (mirrors [`block_causal_mask_f32`]): `prefix_len == 0`
/// is the documented vacuous no-op; `prefix_len >= seq_len` and
/// `text_len == 0 || text_len > prefix_len` with a prefix fail loud
/// (`text_len == 0` would mask EVERY prefix key and produce uniform
/// all-(-1e20) query rows).
pub fn block_causal_mask_f32_cpu(
    scores: &mut [f32],
    num_heads: usize,
    seq_len: usize,
    prefix_len: usize,
    text_len: usize,
) {
    assert!(num_heads > 0, "num_heads must be > 0");
    assert!(seq_len > 0, "seq_len must be > 0");
    assert!(
        prefix_len <= seq_len,
        "prefix_len ({prefix_len}) must not exceed seq_len ({seq_len})"
    );
    assert!(
        text_len <= prefix_len,
        "text_len ({text_len}) must not exceed prefix_len ({prefix_len})"
    );
    assert!(
        !(prefix_len > 0 && text_len == 0),
        "text_len == 0 with prefix_len > 0 would mask every prefix key"
    );
    if prefix_len == 0 {
        return; // all rules vacuous
    }
    let total = num_heads * seq_len * seq_len;
    assert_eq!(scores.len(), total, "scores must hold [heads, seq, seq]");
    for (idx, score) in scores.iter_mut().enumerate().take(total) {
        let j = idx % seq_len;
        let i = (idx / seq_len) % seq_len;
        if (i < prefix_len && j >= prefix_len)
            || (j >= text_len && j < prefix_len)
            || (i < prefix_len && j > i)
        {
            *score = -1e20f32;
        }
    }
}

#[cfg(test)]
mod block_causal_mask_oracle_tests {
    use super::block_causal_mask_f32_cpu;

    /// All three mask rules applied together: text queries never attend
    /// image keys nor FUTURE text keys; zero-padded text keys
    /// `[text_len, prefix)` are invisible to EVERY query; everything else
    /// keeps its score.
    #[test]
    fn pad_mask_oracle_applies_all_three_rules() {
        let heads = 1usize;
        let seq = 8usize;
        let prefix = 4usize;
        let text_len = 2usize; // keys 2..4 are pads
        let mut scores: Vec<f32> = (0..seq * seq).map(|i| i as f32).collect();

        block_causal_mask_f32_cpu(&mut scores, heads, seq, prefix, text_len);

        for i in 0..seq {
            for j in 0..seq {
                let v = scores[i * seq + j];
                let masked = (i < prefix && j >= prefix)
                    || (j >= text_len && j < prefix)
                    || (i < prefix && j > i);
                if masked {
                    assert_eq!(v, -1e20, "cell (i={i}, j={j}) must be masked to -1e20");
                } else {
                    assert!(
                        v > -1e19,
                        "cell (i={i}, j={j}) must keep its score, got {v}"
                    );
                }
            }
        }

        // Specific expectations: an image query keeps its REAL text keys but
        // loses the pad keys.
        for j in 0..seq {
            let v = scores[6 * seq + j];
            if j >= text_len && j < prefix {
                assert_eq!(v, -1e20, "pad key j={j} invisible to image query 6");
            } else {
                assert!(v > -1e19, "key j={j} visible to image query 6");
            }
        }

        // Rule 3: a text query loses FUTURE text keys but keeps past ones.
        assert_eq!(scores[seq + 2], -1e20, "text query 1 vs future key 2");
        assert_eq!(scores[seq + 3], -1e20, "text query 1 vs future key 3");
        assert!(scores[seq] > -1e19, "text query 1 keeps past key 0");
    }

    /// Predicate parity against the upstream reference `mask_mod`:
    /// `allowed = (q_idx >= kv_idx |
    /// same_image_block) & key_valid[kv_idx]`. The joint layout is
    /// `[text; image]` with ONE target image block, so
    /// `same_image_block == (i >= prefix && j >= prefix)` and
    /// `key_valid[j] == (j < text_len || j >= prefix)` (pads drop).
    #[test]
    fn oracle_matches_reference_mask_mod_predicate() {
        let heads = 1usize;
        let prefix = 256usize;
        let img = 1024usize;
        let seq = prefix + img;
        let text_len = 200usize; // pads at [200, 256) — shorter than the prefix
        let mut scores: Vec<f32> = (0..seq * seq).map(|i| (i as f32) * 0.5 - 1e5).collect();

        block_causal_mask_f32_cpu(&mut scores, heads, seq, prefix, text_len);

        for i in 0..seq {
            for j in 0..seq {
                let same_image_block = i >= prefix && j >= prefix;
                let key_valid = j >= prefix || j < text_len;
                let want = (i >= j || same_image_block) && key_valid;
                let got = scores[i * seq + j] > -1e19;
                assert_eq!(got, want, "cell (i={i}, j={j})");
            }
        }
    }

    /// Default (no padding): `text_len == prefix_len` makes rule 2 vacuous
    /// and the oracle reduces to block-causal (rule 1) + text-causal
    /// (rule 3) masking.
    #[test]
    fn pad_mask_oracle_without_pads_is_block_and_text_causal_only() {
        let heads = 2usize;
        let seq = 6usize;
        let prefix = 3usize;
        let mut scores: Vec<f32> = (0..heads * seq * seq).map(|i| -(i as f32)).collect();
        let plain = scores.clone();

        block_causal_mask_f32_cpu(&mut scores, 2, seq, prefix, prefix);

        for i in 0..seq {
            for j in 0..seq {
                let want = if (i < prefix && j >= prefix) || (i < prefix && j > i) {
                    -1e20
                } else {
                    plain[i * seq + j]
                };
                assert_eq!(scores[i * seq + j], want, "cell (i={i}, j={j})");
            }
        }
    }

    /// Zero-prefix (joint sequence off): nothing is masked, and a
    /// text_len exceeding the prefix fails loud.
    #[test]
    #[should_panic(expected = "text_len")]
    fn pad_mask_oracle_rejects_text_len_above_prefix() {
        let mut scores = vec![0.0f32; 8 * 8];
        block_causal_mask_f32_cpu(&mut scores, 1, 8, 4, 5);
    }
}
