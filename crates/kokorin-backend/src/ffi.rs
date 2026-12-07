use std::ffi::{c_char, c_float, c_int, c_void};

pub const KOKORIN_HIP_SUCCESS: c_int = 0;
pub const KOKORIN_HIP_ERROR_NO_DEVICE: c_int = 1;
pub const KOKORIN_HIP_ERROR_INVALID_DEVICE: c_int = 2;
pub const KOKORIN_HIP_ERROR_INVALID_VALUE: c_int = 3;
pub const KOKORIN_HIP_ERROR_MEMORY_ALLOCATION: c_int = 4;
pub const KOKORIN_HIP_ERROR_LAUNCH_FAILED: c_int = 5;
/// Not an error: the optional library path cannot serve this shape and the
/// caller must use its kernel fallback (shim logs the reason once per shape).
pub const KOKORIN_HIP_FALLBACK: c_int = 64;
pub const KOKORIN_HIP_ERROR_UNKNOWN: c_int = 99;

#[link(name = "kokorin_hip", kind = "static")]
extern "C" {
    pub fn kokorin_hip_get_device_count(count: *mut c_int) -> c_int;
    pub fn kokorin_hip_get_device_info(
        device_id: c_int,
        name: *mut c_char,
        name_len: c_int,
        gcn_arch: *mut c_char,
        gcn_len: c_int,
        total_mem: *mut usize,
        free_mem: *mut usize,
        warp_size: *mut c_int,
        mp_count: *mut c_int,
    ) -> c_int;
    pub fn kokorin_hip_set_device(device_id: c_int) -> c_int;
    pub fn kokorin_hip_device_synchronize() -> c_int;
    pub fn kokorin_hip_get_last_error_string() -> *const c_char;

    pub fn kokorin_hip_stream_create(stream: *mut *mut c_void) -> c_int;
    pub fn kokorin_hip_stream_create_non_blocking(stream: *mut *mut c_void) -> c_int;
    pub fn kokorin_hip_stream_destroy(stream: *mut c_void) -> c_int;
    pub fn kokorin_hip_stream_synchronize(stream: *mut c_void) -> c_int;

    pub fn kokorin_hip_malloc(ptr: *mut *mut c_void, size_bytes: usize) -> c_int;
    pub fn kokorin_hip_free(ptr: *mut c_void) -> c_int;
    pub fn kokorin_hip_host_malloc(ptr: *mut *mut c_void, size_bytes: usize) -> c_int;
    pub fn kokorin_hip_host_free(ptr: *mut c_void) -> c_int;
    pub fn kokorin_hip_get_device_memory(free_mem: *mut usize, total_mem: *mut usize) -> c_int;
    pub fn kokorin_hip_memcpy_h2d(
        dst: *mut c_void,
        src: *const c_void,
        size_bytes: usize,
        stream: *mut c_void,
    ) -> c_int;
    pub fn kokorin_hip_memcpy_d2h(
        dst: *mut c_void,
        src: *const c_void,
        size_bytes: usize,
        stream: *mut c_void,
    ) -> c_int;
    pub fn kokorin_hip_memcpy_d2d(
        dst: *mut c_void,
        src: *const c_void,
        size_bytes: usize,
        stream: *mut c_void,
    ) -> c_int;

    pub fn kokorin_hip_gemm_bf16(
        a: *const c_void,
        b: *const c_void,
        c: *mut c_void,
        m: c_int,
        n: c_int,
        k: c_int,
        stream: *mut c_void,
    ) -> c_int;

    /// One strided-batched launch covering `n_bands` consecutive row bands of
    /// a banded GEMM: band `i` computes
    /// `c[i·band_rows·n ..] = a[i·band_rows·k ..] @ b` in bf16 row-major.
    /// Returns [`KOKORIN_HIP_FALLBACK`] when the library cannot serve the
    /// shape (no hipBLASLt / no algo / dispatch failure); the caller then
    /// falls back to the per-band loop.
    pub fn kokorin_hip_gemm_bf16_band_batched(
        a: *const c_void,
        b: *const c_void,
        c: *mut c_void,
        full_m: c_int,
        n: c_int,
        k: c_int,
        band_rows: c_int,
        n_bands: c_int,
        stream: *mut c_void,
    ) -> c_int;

    pub fn kokorin_hip_gemm_f32(
        a: *const c_float,
        b: *const c_float,
        c: *mut c_float,
        m: c_int,
        n: c_int,
        k: c_int,
        alpha: c_float,
        beta: c_float,
        stream: *mut c_void,
    ) -> c_int;

    pub fn kokorin_hip_tracked_device_bytes() -> usize;

    pub fn kokorin_hip_add_bf16(
        a: *const c_void,
        b: *const c_void,
        c: *mut c_void,
        n: usize,
        stream: *mut c_void,
    ) -> c_int;

    pub fn kokorin_hip_axpy_bf16(
        y: *mut c_void,
        x: *const c_void,
        alpha: c_float,
        n: usize,
        stream: *mut c_void,
    ) -> c_int;

    pub fn kokorin_hip_scale_bf16(
        a: *const c_void,
        c: *mut c_void,
        scale: c_float,
        n: usize,
        stream: *mut c_void,
    ) -> c_int;

    pub fn kokorin_hip_add_bias_cols_bf16(
        inout: *mut c_void,
        bias: *const c_void,
        rows: usize,
        cols: usize,
        stream: *mut c_void,
    ) -> c_int;

    pub fn kokorin_hip_add_f32(
        a: *const c_float,
        b: *const c_float,
        c: *mut c_float,
        n: usize,
        stream: *mut c_void,
    ) -> c_int;

    pub fn kokorin_hip_dequant_q8_0(
        raw_q8: *const c_void,
        out_bf16: *mut c_void,
        num_elements: usize,
        stream: *mut c_void,
    ) -> c_int;

    pub fn kokorin_hip_dequant_q8_0_f32(
        raw_q8: *const c_void,
        out_f32: *mut c_float,
        num_elements: usize,
        stream: *mut c_void,
    ) -> c_int;

    pub fn kokorin_hip_requant_q8_band(
        staging_f32: *const c_void,
        dst_q8: *mut c_void,
        band_rows: usize,
        cols: usize,
        stream: *mut c_void,
    ) -> c_int;

    pub fn kokorin_hip_transpose_bf16(
        in_ptr: *const c_void,
        out_ptr: *mut c_void,
        width: c_int,
        height: c_int,
        stream: *mut c_void,
    ) -> c_int;

    /// Fused Q8_0 dequant + transpose: raw Q8_0 bytes straight into the
    /// transposed `[in_features, out_features]` bf16 matrix, one pass.
    pub fn kokorin_hip_dequant_q8_0_transpose_bf16(
        raw_q8: *const c_void,
        out_bf16: *mut c_void,
        in_features: c_int,
        out_features: c_int,
        stream: *mut c_void,
    ) -> c_int;

    pub fn kokorin_hip_rmsnorm_bf16(
        x: *const c_void,
        weight: *const c_void,
        out: *mut c_void,
        num_tokens: c_int,
        hidden_dim: c_int,
        eps: c_float,
        stream: *mut c_void,
    ) -> c_int;

    pub fn kokorin_hip_rope_3d_bf16(
        q: *mut c_void,
        k: *mut c_void,
        cos_table: *const c_float,
        sin_table: *const c_float,
        num_tokens: c_int,
        prefix_len: c_int,
        num_heads: c_int,
        head_dim: c_int,
        stream: *mut c_void,
    ) -> c_int;

    pub fn kokorin_hip_attention_bf16(
        q: *const c_void,
        k: *const c_void,
        v: *const c_void,
        out: *mut c_void,
        num_tokens: c_int,
        prefix_len: c_int,
        num_heads: c_int,
        head_dim: c_int,
        is_causal: c_int,
        stream: *mut c_void,
    ) -> c_int;

    pub fn kokorin_hip_swiglu_bf16(
        gate: *const c_void,
        up: *const c_void,
        out: *mut c_void,
        n: usize,
        stream: *mut c_void,
    ) -> c_int;

    pub fn kokorin_hip_conv2d_3x3_pad1_f32(
        input: *const c_float,
        weight: *const c_float,
        bias: *const c_float,
        output: *mut c_float,
        c_in: c_int,
        c_out: c_int,
        height: c_int,
        width: c_int,
        stream: *mut c_void,
    ) -> c_int;

    pub fn kokorin_hip_conv2d_1x1_f32(
        input: *const c_float,
        weight: *const c_float,
        bias: *const c_float,
        output: *mut c_float,
        c_in: c_int,
        c_out: c_int,
        hw: c_int,
        stream: *mut c_void,
    ) -> c_int;

    pub fn kokorin_hip_rmsnorm_f32(
        input: *const c_float,
        gamma: *const c_float,
        bias: *const c_float,
        output: *mut c_float,
        channels: c_int,
        hw: c_int,
        eps: c_float,
        apply_silu: c_int,
        stream: *mut c_void,
    ) -> c_int;

    pub fn kokorin_hip_upsample2x_f32(
        input: *const c_float,
        output: *mut c_float,
        channels: c_int,
        in_h: c_int,
        in_w: c_int,
        stream: *mut c_void,
    ) -> c_int;

    pub fn kokorin_hip_dupup3d_f32(
        input: *const c_float,
        output: *mut c_float,
        in_channels: c_int,
        out_channels: c_int,
        in_h: c_int,
        in_w: c_int,
        factor_s: c_int,
        factor_t: c_int,
        repeats: c_int,
        stream: *mut c_void,
    ) -> c_int;

    pub fn kokorin_hip_conv2d_3x3_stride2_f32(
        input: *const c_float,
        weight: *const c_float,
        bias: *const c_float,
        output: *mut c_float,
        c_in: c_int,
        c_out: c_int,
        in_rows: c_int,
        in_width: c_int,
        stream: *mut c_void,
    ) -> c_int;

    pub fn kokorin_hip_avgdown3d_f32(
        input: *const c_float,
        output: *mut c_float,
        in_channels: c_int,
        out_channels: c_int,
        group_size: c_int,
        factor_t: c_int,
        in_rows: c_int,
        in_width: c_int,
        stream: *mut c_void,
    ) -> c_int;

    pub fn kokorin_hip_vae_attn_qk_band_f32(
        q: *const c_float,
        k: *const c_float,
        s: *mut c_float,
        dim: c_int,
        n: c_int,
        rows: c_int,
        scale: c_float,
        stream: *mut c_void,
    ) -> c_int;

    pub fn kokorin_hip_vae_attn_softmax_inplace_f32(
        s: *mut c_float,
        rows: c_int,
        n: c_int,
        stream: *mut c_void,
    ) -> c_int;

    pub fn kokorin_hip_vae_attn_pv_band_f32(
        p: *const c_float,
        v: *const c_float,
        out: *mut c_float,
        dim: c_int,
        n: c_int,
        rows: c_int,
        stream: *mut c_void,
    ) -> c_int;

    pub fn kokorin_hip_band_extract_f32(
        full: *const c_float,
        band: *mut c_float,
        r0: c_int,
        rows: c_int,
        channels: c_int,
        full_rows: c_int,
        width: c_int,
        stream: *mut c_void,
    ) -> c_int;

    pub fn kokorin_hip_band_scatter_f32(
        band: *const c_float,
        full: *mut c_float,
        band_row_offset: c_int,
        rows: c_int,
        band_row_stride: c_int,
        r0: c_int,
        channels: c_int,
        full_rows: c_int,
        width: c_int,
        stream: *mut c_void,
    ) -> c_int;

    pub fn kokorin_hip_gelu_tanh_bf16(
        a: *const c_void,
        c: *mut c_void,
        n: usize,
        stream: *mut c_void,
    ) -> c_int;

    pub fn kokorin_hip_layernorm_bf16(
        x: *const c_void,
        out: *mut c_void,
        num_tokens: c_int,
        hidden_dim: c_int,
        eps: c_float,
        stream: *mut c_void,
    ) -> c_int;

    pub fn kokorin_hip_modulation_rows_bf16(
        x: *const c_void,
        scale2: *const c_void,
        out: *mut c_void,
        num_tokens: c_int,
        hidden_dim: c_int,
        split: c_int,
        stream: *mut c_void,
    ) -> c_int;

    pub fn kokorin_hip_gate_residual_rows_bf16(
        x: *mut c_void,
        gate2: *const c_void,
        residual: *const c_void,
        num_tokens: c_int,
        hidden_dim: c_int,
        split: c_int,
        stream: *mut c_void,
    ) -> c_int;

    pub fn kokorin_hip_rope_tokens_bf16(
        q: *mut c_void,
        k: *mut c_void,
        cos: *const c_float,
        sin: *const c_float,
        num_tokens: c_int,
        num_heads: c_int,
        head_dim: c_int,
        stream: *mut c_void,
    ) -> c_int;

    pub fn kokorin_hip_attention_block_causal_bf16(
        q: *const c_void,
        k: *const c_void,
        v: *const c_void,
        out: *mut c_void,
        image_ids: *const c_int,
        key_valid: *const u8,
        num_tokens: c_int,
        num_heads: c_int,
        head_dim: c_int,
        stream: *mut c_void,
    ) -> c_int;

    pub fn kokorin_hip_attention_flash_band(
        q: *const c_void,
        k: *const c_void,
        v: *const c_void,
        out: *mut c_void,
        image_ids: *const c_int,
        key_valid: *const u8,
        tiles: *const c_void,
        num_tiles: c_int,
        num_tokens: c_int,
        num_heads: c_int,
        head_dim: c_int,
        stream: *mut c_void,
    ) -> c_int;

    pub fn kokorin_hip_attn_softmax_inplace(
        s: *mut c_void,
        image_ids: *const c_int,
        key_valid: *const u8,
        tiles: *const c_void,
        num_tiles: c_int,
        rows: c_int,
        width: c_int,
        q_start: c_int,
        num_heads: c_int,
        head_dim: c_int,
        stream: *mut c_void,
    ) -> c_int;

    pub fn kokorin_hip_attn_transpose_kt_band(
        k: *const c_void,
        kt: *mut c_void,
        t_base: c_int,
        rows: c_int,
        num_tokens: c_int,
        num_heads: c_int,
        head_dim: c_int,
        stream: *mut c_void,
    ) -> c_int;

    pub fn kokorin_hip_attn_matmul_qk_band(
        q: *const c_void,
        kt: *const c_void,
        s: *mut c_void,
        rows: c_int,
        width: c_int,
        q_start: c_int,
        num_tokens: c_int,
        num_heads: c_int,
        head_dim: c_int,
        stream: *mut c_void,
    ) -> c_int;

    pub fn kokorin_hip_attn_matmul_pv_band(
        p: *const c_void,
        v: *const c_void,
        out: *mut c_void,
        rows: c_int,
        width: c_int,
        q_start: c_int,
        num_tokens: c_int,
        num_heads: c_int,
        head_dim: c_int,
        stream: *mut c_void,
    ) -> c_int;

    pub fn kokorin_hip_attn_matmul_qk_band_gqa(
        q: *const c_void,
        kt: *const c_void,
        s: *mut c_void,
        rows: c_int,
        width: c_int,
        q_start: c_int,
        num_tokens: c_int,
        num_q_heads: c_int,
        num_kv_heads: c_int,
        head_dim: c_int,
        stream: *mut c_void,
    ) -> c_int;

    pub fn kokorin_hip_attn_matmul_pv_band_gqa(
        p: *const c_void,
        v: *const c_void,
        out: *mut c_void,
        rows: c_int,
        width: c_int,
        q_start: c_int,
        num_tokens: c_int,
        num_q_heads: c_int,
        num_kv_heads: c_int,
        head_dim: c_int,
        stream: *mut c_void,
    ) -> c_int;

}

pub fn get_last_error_string() -> String {
    unsafe {
        let ptr = kokorin_hip_get_last_error_string();
        if ptr.is_null() {
            "Unknown HIP error".to_string()
        } else {
            std::ffi::CStr::from_ptr(ptr).to_string_lossy().into_owned()
        }
    }
}

pub fn check_hip_status(
    status: c_int,
    default_ctx: &str,
) -> Result<(), crate::error::BackendError> {
    if status == KOKORIN_HIP_SUCCESS {
        Ok(())
    } else {
        let mut msg = get_last_error_string();
        if msg.is_empty() {
            msg = format!("{default_ctx} failed (code {status})");
        }
        Err(crate::error::BackendError::HipError {
            code: status,
            message: msg,
        })
    }
}

/// Memory allocation kind for host buffers.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum HostAllocKind {
    /// Pinned host memory allocated via `hipHostMalloc` (page-locked, fastest H2D).
    HipPinned,
    /// Page-aligned host memory allocated via POSIX `posix_memalign` (CPU fallback).
    PosixMemalign,
}

/// Allocates pinned or page-aligned host memory.
///
/// If `prefer_hip` is true, attempts `kokorin_hip_host_malloc`. If HIP allocation
/// fails (e.g. no GPU device active or CPU test environment), it gracefully falls back
/// to 4096-byte page-aligned `posix_memalign`.
/// If `prefer_hip` is false, directly allocates with `posix_memalign`.
///
/// # Safety
///
/// The caller must ensure that the returned pointer is eventually freed using
/// `host_free_pinned_or_fallback` with the corresponding `HostAllocKind`.
pub unsafe fn host_malloc_pinned_or_fallback(
    bytes: usize,
    prefer_hip: bool,
) -> Result<(*mut c_void, HostAllocKind), crate::error::BackendError> {
    if bytes == 0 {
        return Ok((std::ptr::null_mut(), HostAllocKind::PosixMemalign));
    }

    if prefer_hip {
        let mut ptr: *mut c_void = std::ptr::null_mut();
        let status = kokorin_hip_host_malloc(&mut ptr, bytes);
        if status == KOKORIN_HIP_SUCCESS && !ptr.is_null() {
            return Ok((ptr, HostAllocKind::HipPinned));
        }
    }

    // 4096-byte alignment suitable for DMA / O_DIRECT / page-level transfers
    let mut ptr: *mut libc::c_void = std::ptr::null_mut();
    let alignment = 4096.max(std::mem::size_of::<*mut ()>());
    let res = libc::posix_memalign(&mut ptr, alignment, bytes);
    if res == 0 && !ptr.is_null() {
        Ok((ptr, HostAllocKind::PosixMemalign))
    } else {
        Err(crate::error::BackendError::AllocationFailed {
            bytes,
            reason: format!("posix_memalign failed with code {res}"),
        })
    }
}

/// Frees host memory allocated by `host_malloc_pinned_or_fallback`.
///
/// # Safety
///
/// `ptr` must have been allocated by `host_malloc_pinned_or_fallback` with the same `kind`,
/// or be null.
pub unsafe fn host_free_pinned_or_fallback(ptr: *mut c_void, kind: HostAllocKind) {
    if ptr.is_null() {
        return;
    }
    match kind {
        HostAllocKind::HipPinned => {
            let _ = kokorin_hip_host_free(ptr);
        }
        HostAllocKind::PosixMemalign => {
            libc::free(ptr);
        }
    }
}
