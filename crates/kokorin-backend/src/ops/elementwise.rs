use crate::error::BackendError;
use crate::ffi::{
    check_hip_status, kokorin_hip_add_bf16, kokorin_hip_add_bias_cols_bf16, kokorin_hip_add_f32,
    kokorin_hip_axpy_bf16, kokorin_hip_dequant_q8_0, kokorin_hip_dequant_q8_0_f32,
    kokorin_hip_dequant_q8_0_transpose_bf16, kokorin_hip_scale_bf16, kokorin_hip_transpose_bf16,
};
use crate::guard::DispatchGuard;
use crate::memory::GpuBuffer;
use crate::ops::check_band_rows;
use crate::stream::HipStream;
use crate::tile::TileSpec;
use half::bf16;
use std::ffi::{c_int, c_void};

/// Banded in-place scaled addition in bf16: $Y_{\text{band}} \mathrel{+}= \alpha \times X_{\text{band}}$.
#[allow(clippy::too_many_arguments)]
pub fn axpy_bf16_band(
    guard: &mut DispatchGuard,
    spec: &TileSpec,
    y_full: &mut GpuBuffer<bf16>,
    x_full: &GpuBuffer<bf16>,
    alpha: f32,
    band_start_row: usize,
    band_rows: usize,
    cols: usize,
    stream: Option<&HipStream>,
) -> Result<(), BackendError> {
    let offset = band_start_row * cols;
    let count = band_rows * cols;
    let y_ptr = y_full.slice_mut_offset(offset, count)?;
    let x_ptr = x_full.slice_offset(offset, count)?;
    let stream_raw = stream.map_or(std::ptr::null_mut(), |s| s.as_raw());
    guard.launch_fallible(spec, || {
        let status = unsafe {
            kokorin_hip_axpy_bf16(
                y_ptr as *mut c_void,
                x_ptr as *const c_void,
                alpha,
                count,
                stream_raw,
            )
        };
        check_hip_status(status, "axpy_bf16_band")
    })
}

/// Elementwise vector scaling in bf16: $C = A \times \text{scale}$.
pub fn scale_bf16(
    guard: &mut DispatchGuard,
    spec: &TileSpec,
    a: &GpuBuffer<bf16>,
    c: &mut GpuBuffer<bf16>,
    scale: f32,
    stream: Option<&HipStream>,
) -> Result<(), BackendError> {
    let n = spec.num_elements();
    if a.len() < n || c.len() < n {
        return Err(BackendError::BufferSizeMismatch {
            expected: n,
            actual: a.len().min(c.len()),
        });
    }

    let stream_raw = stream.map_or(std::ptr::null_mut(), |s| s.as_raw());
    guard.launch_fallible(spec, || {
        let status = unsafe {
            kokorin_hip_scale_bf16(a.as_raw_ptr(), c.as_raw_mut_ptr(), scale, n, stream_raw)
        };
        check_hip_status(status, "scale_bf16")
    })
}

/// Banded elementwise bf16 add over row bands of row-major `[rows, cols]`
/// buffers: `C_band = A_band + B_band`, where each band is
/// `[band_start_row .. band_start_row + band_rows)` offset by
/// `band_start_row * cols` elements in all three buffers.
#[allow(clippy::too_many_arguments)]
pub fn add_bf16_band(
    guard: &mut DispatchGuard,
    spec: &TileSpec,
    a_full: &GpuBuffer<bf16>,
    b_full: &GpuBuffer<bf16>,
    c_full: &mut GpuBuffer<bf16>,
    band_start_row: usize,
    band_rows: usize,
    cols: usize,
    stream: Option<&HipStream>,
) -> Result<(), BackendError> {
    let offset = band_start_row * cols;
    let count = band_rows * cols;
    let a_ptr = a_full.slice_offset(offset, count)?;
    let b_ptr = b_full.slice_offset(offset, count)?;
    let c_ptr = c_full.slice_mut_offset(offset, count)?;
    let stream_raw = stream.map_or(std::ptr::null_mut(), |s| s.as_raw());
    guard.launch_fallible(spec, || {
        let status = unsafe {
            kokorin_hip_add_bf16(
                a_ptr as *const c_void,
                b_ptr as *const c_void,
                c_ptr as *mut c_void,
                count,
                stream_raw,
            )
        };
        check_hip_status(status, "add_bf16_band")
    })
}

/// Per-column bias add over one row band of a row-major `[rows, cols]`
/// buffer, with explicit element offsets into the (possibly larger)
/// activation and bias buffers: `inout[inout_offset + r*cols + c] += float(bias[bias_offset + c])`.
pub fn add_bias_cols_bf16_offset(
    inout_full: &mut GpuBuffer<bf16>,
    inout_offset: usize,
    bias_full: &GpuBuffer<bf16>,
    bias_offset: usize,
    rows: usize,
    cols: usize,
    stream: Option<&HipStream>,
) -> Result<(), BackendError> {
    let total = rows * cols;
    let in_ptr = inout_full.slice_mut_offset(inout_offset, total)?;
    let bias_ptr = bias_full.slice_offset(bias_offset, cols)?;
    let stream_raw = stream.map_or(std::ptr::null_mut(), |s| s.as_raw());
    let status = unsafe {
        kokorin_hip_add_bias_cols_bf16(
            in_ptr as *mut c_void,
            bias_ptr as *const c_void,
            rows,
            cols,
            stream_raw,
        )
    };
    check_hip_status(status, "add_bias_cols_bf16_offset")
}

/// Elementwise vector addition in fp32: $C = A + B$.
pub fn add_f32(
    guard: &mut DispatchGuard,
    spec: &TileSpec,
    a: &GpuBuffer<f32>,
    b: &GpuBuffer<f32>,
    c: &mut GpuBuffer<f32>,
    stream: Option<&HipStream>,
) -> Result<(), BackendError> {
    let n = spec.num_elements();
    if a.len() < n || b.len() < n || c.len() < n {
        return Err(BackendError::BufferSizeMismatch {
            expected: n,
            actual: a.len().min(b.len()).min(c.len()),
        });
    }

    let stream_raw = stream.map_or(std::ptr::null_mut(), |s| s.as_raw());
    guard.launch_fallible(spec, || {
        let status =
            unsafe { kokorin_hip_add_f32(a.as_ptr(), b.as_ptr(), c.as_mut_ptr(), n, stream_raw) };
        check_hip_status(status, "add_f32")
    })
}

/// Dequantizes raw Q8_0 bytes on GPU to bf16 elements.
pub fn dequant_q8_0(
    raw_q8: &GpuBuffer<u8>,
    out: &mut GpuBuffer<bf16>,
    num_elements: usize,
    stream: Option<&HipStream>,
) -> Result<(), BackendError> {
    let expected_bytes = (num_elements / 32) * 34;
    if raw_q8.len() < expected_bytes || out.len() < num_elements {
        return Err(BackendError::BufferSizeMismatch {
            expected: expected_bytes,
            actual: raw_q8.len(),
        });
    }
    let stream_raw = stream.map_or(std::ptr::null_mut(), |s| s.as_raw());
    let status = unsafe {
        kokorin_hip_dequant_q8_0(
            raw_q8.as_raw_ptr(),
            out.as_raw_mut_ptr(),
            num_elements,
            stream_raw,
        )
    };
    check_hip_status(status, "dequant_q8_0")
}

/// Dequantizes raw Q8_0 bytes on GPU into an f32 buffer under the
/// ring-safety guard. Bit-identical to the host `dequant_blocks` oracle:
/// `out = d * float(q)` in f32, no bf16 rounding of the store. One guarded
/// dispatch per matrix.
pub fn dequant_q8_0_f32(
    guard: &mut DispatchGuard,
    spec: &TileSpec,
    raw_q8: &GpuBuffer<u8>,
    out: &mut GpuBuffer<f32>,
    num_elements: usize,
    stream: Option<&HipStream>,
) -> Result<(), BackendError> {
    let expected_bytes = (num_elements / 32) * 34;
    if raw_q8.len() < expected_bytes || out.len() < num_elements {
        return Err(BackendError::BufferSizeMismatch {
            expected: expected_bytes,
            actual: raw_q8.len(),
        });
    }
    let stream_raw = stream.map_or(std::ptr::null_mut(), |s| s.as_raw());
    guard.launch_fallible(spec, || {
        let status = unsafe {
            kokorin_hip_dequant_q8_0_f32(
                raw_q8.as_raw_ptr(),
                out.as_mut_ptr(),
                num_elements,
                stream_raw,
            )
        };
        check_hip_status(status, "dequant_q8_0_f32")
    })
}

/// Transposes a 2D matrix of shape `[height, width]` on GPU into `[width, height]`.
pub fn transpose_bf16(
    in_buf: &GpuBuffer<bf16>,
    out_buf: &mut GpuBuffer<bf16>,
    width: usize,
    height: usize,
    stream: Option<&HipStream>,
) -> Result<(), BackendError> {
    let total = width * height;
    if in_buf.len() < total || out_buf.len() < total {
        return Err(BackendError::BufferSizeMismatch {
            expected: total,
            actual: in_buf.len().min(out_buf.len()),
        });
    }
    let stream_raw = stream.map_or(std::ptr::null_mut(), |s| s.as_raw());
    let status = unsafe {
        kokorin_hip_transpose_bf16(
            in_buf.as_raw_ptr(),
            out_buf.as_raw_mut_ptr(),
            width as c_int,
            height as c_int,
            stream_raw,
        )
    };
    check_hip_status(status, "transpose_bf16")
}

/// Fused Q8_0 dequant + transpose: reads raw Q8_0 bytes and writes the
/// transposed bf16 matrix `[in_features, out_features]` in one pass — the
/// linear staging matrix never exists, so the payload is touched once
/// instead of three times. Bit-identical to `dequant_q8_0` + `transpose_bf16`
/// (same `d * float(q)` math and bf16 store rounding), one launch instead
/// of two.
///
/// `in_features` must be a positive multiple of 32 (Q8_0 superblocks run
/// along rows); `out_features` may be any positive size — boundary tiles are
/// bounds-guarded.
pub fn dequant_q8_0_transpose_bf16(
    raw_q8: &GpuBuffer<u8>,
    out: &mut GpuBuffer<bf16>,
    in_features: usize,
    out_features: usize,
    stream: Option<&HipStream>,
) -> Result<(), BackendError> {
    let num_elements = in_features * out_features;
    let expected_bytes = (num_elements / 32) * 34;
    if in_features == 0 || out_features == 0 || !in_features.is_multiple_of(32) {
        return Err(BackendError::BufferSizeMismatch {
            expected: num_elements,
            actual: raw_q8.len().min(out.len()),
        });
    }
    if raw_q8.len() < expected_bytes || out.len() < num_elements {
        return Err(BackendError::BufferSizeMismatch {
            expected: expected_bytes.max(num_elements),
            actual: raw_q8.len().min(out.len()),
        });
    }
    let stream_raw = stream.map_or(std::ptr::null_mut(), |s| s.as_raw());
    let status = unsafe {
        kokorin_hip_dequant_q8_0_transpose_bf16(
            raw_q8.as_raw_ptr(),
            out.as_raw_mut_ptr(),
            in_features as c_int,
            out_features as c_int,
            stream_raw,
        )
    };
    check_hip_status(status, "dequant_q8_0_transpose_bf16")
}

/// Evaluates 3x3 convolution with padding 1 on GPU in fp32.
#[allow(clippy::too_many_arguments)]
pub fn conv2d_3x3_pad1_f32(
    input: &GpuBuffer<f32>,
    weight: &GpuBuffer<f32>,
    bias: Option<&GpuBuffer<f32>>,
    output: &mut GpuBuffer<f32>,
    c_in: usize,
    c_out: usize,
    height: usize,
    width: usize,
    stream: Option<&HipStream>,
) -> Result<(), BackendError> {
    let b_ptr = bias.map_or(std::ptr::null(), |b| b.as_ptr());
    let stream_raw = stream.map_or(std::ptr::null_mut(), |s| s.as_raw());
    let status = unsafe {
        crate::ffi::kokorin_hip_conv2d_3x3_pad1_f32(
            input.as_ptr(),
            weight.as_ptr(),
            b_ptr,
            output.as_mut_ptr(),
            c_in as c_int,
            c_out as c_int,
            height as c_int,
            width as c_int,
            stream_raw,
        )
    };
    check_hip_status(status, "conv2d_3x3_pad1_f32")
}

/// Evaluates 1x1 convolution on GPU in fp32.
#[allow(clippy::too_many_arguments)]
pub fn conv2d_1x1_f32(
    input: &GpuBuffer<f32>,
    weight: &GpuBuffer<f32>,
    bias: Option<&GpuBuffer<f32>>,
    output: &mut GpuBuffer<f32>,
    c_in: usize,
    c_out: usize,
    hw: usize,
    stream: Option<&HipStream>,
) -> Result<(), BackendError> {
    let b_ptr = bias.map_or(std::ptr::null(), |b| b.as_ptr());
    let stream_raw = stream.map_or(std::ptr::null_mut(), |s| s.as_raw());
    let status = unsafe {
        crate::ffi::kokorin_hip_conv2d_1x1_f32(
            input.as_ptr(),
            weight.as_ptr(),
            b_ptr,
            output.as_mut_ptr(),
            c_in as c_int,
            c_out as c_int,
            hw as c_int,
            stream_raw,
        )
    };
    check_hip_status(status, "conv2d_1x1_f32")
}

/// Evaluates nearest 2x upsample in fp32 on GPU.
pub fn upsample2x_f32(
    input: &GpuBuffer<f32>,
    output: &mut GpuBuffer<f32>,
    channels: usize,
    in_h: usize,
    in_w: usize,
    stream: Option<&HipStream>,
) -> Result<(), BackendError> {
    let stream_raw = stream.map_or(std::ptr::null_mut(), |s| s.as_raw());
    let status = unsafe {
        crate::ffi::kokorin_hip_upsample2x_f32(
            input.as_ptr(),
            output.as_mut_ptr(),
            channels as c_int,
            in_h as c_int,
            in_w as c_int,
            stream_raw,
        )
    };
    check_hip_status(status, "upsample2x_f32")
}

/// Evaluates DupUp3D in fp32 on GPU.
#[allow(clippy::too_many_arguments)]
pub fn dupup3d_f32(
    input: &GpuBuffer<f32>,
    output: &mut GpuBuffer<f32>,
    in_channels: usize,
    out_channels: usize,
    in_h: usize,
    in_w: usize,
    factor_s: usize,
    factor_t: usize,
    repeats: usize,
    stream: Option<&HipStream>,
) -> Result<(), BackendError> {
    let stream_raw = stream.map_or(std::ptr::null_mut(), |s| s.as_raw());
    let status = unsafe {
        crate::ffi::kokorin_hip_dupup3d_f32(
            input.as_ptr(),
            output.as_mut_ptr(),
            in_channels as c_int,
            out_channels as c_int,
            in_h as c_int,
            in_w as c_int,
            factor_s as c_int,
            factor_t as c_int,
            repeats as c_int,
            stream_raw,
        )
    };
    check_hip_status(status, "dupup3d_f32")
}

/// Evaluates the stride-2 3x3 downsampler convolution in fp32 on GPU.
///
/// `input` is a band `[c_in, in_rows, in_width]` holding the frame's
/// contiguous rows `[2*s, 2*s + 2*b + 1)` (odd `in_rows` = interior band,
/// even = frame-bottom band); output is `[c_out, in_rows/2, in_width/2]`.
#[allow(clippy::too_many_arguments)]
pub fn conv2d_3x3_stride2_f32(
    input: &GpuBuffer<f32>,
    weight: &GpuBuffer<f32>,
    bias: Option<&GpuBuffer<f32>>,
    output: &mut GpuBuffer<f32>,
    c_in: usize,
    c_out: usize,
    in_rows: usize,
    in_width: usize,
    stream: Option<&HipStream>,
) -> Result<(), BackendError> {
    check_band_rows(in_rows)?;
    if in_width < 2 || !in_width.is_multiple_of(2) || in_rows < 2 {
        return Err(BackendError::InvalidDimensions(format!(
            "conv2d_3x3_stride2_f32 requires even in_width >= 2 and in_rows >= 2, got {in_rows}x{in_width}"
        )));
    }
    let expected_in = c_in * in_rows * in_width;
    let expected_out = c_out * (in_rows / 2) * (in_width / 2);
    let expected_w = c_out * c_in * 9;
    if input.len() < expected_in || output.len() < expected_out || weight.len() < expected_w {
        return Err(BackendError::BufferSizeMismatch {
            expected: expected_in.max(expected_out).max(expected_w),
            actual: input.len().min(output.len()).min(weight.len()),
        });
    }
    if let Some(b) = bias {
        if b.len() < c_out {
            return Err(BackendError::BufferSizeMismatch {
                expected: c_out,
                actual: b.len(),
            });
        }
    }
    let b_ptr = bias.map_or(std::ptr::null(), |b| b.as_ptr());
    let stream_raw = stream.map_or(std::ptr::null_mut(), |s| s.as_raw());
    let status = unsafe {
        crate::ffi::kokorin_hip_conv2d_3x3_stride2_f32(
            input.as_ptr(),
            weight.as_ptr(),
            b_ptr,
            output.as_mut_ptr(),
            c_in as c_int,
            c_out as c_int,
            in_rows as c_int,
            in_width as c_int,
            stream_raw,
        )
    };
    check_hip_status(status, "conv2d_3x3_stride2_f32")
}

/// Evaluates the `AvgDown3D` spatial 2x2 average shortcut in fp32 on GPU.
///
/// `input` is a band `[in_channels, in_rows, width]` holding the frame's
/// even-count rows `[2*s, 2*s + 2*b)`; output is
/// `[out_channels, in_rows/2, width/2]` with
/// `out_channels = in_channels * factor_t * 4 / group_size`.
#[allow(clippy::too_many_arguments)]
pub fn avgdown3d_f32(
    input: &GpuBuffer<f32>,
    output: &mut GpuBuffer<f32>,
    in_channels: usize,
    out_channels: usize,
    group_size: usize,
    factor_t: usize,
    in_rows: usize,
    width: usize,
    stream: Option<&HipStream>,
) -> Result<(), BackendError> {
    check_band_rows(in_rows)?;
    if in_channels == 0 || out_channels == 0 || group_size == 0 {
        return Err(BackendError::InvalidDimensions(format!(
            "avgdown3d_f32 requires non-zero channels/group_size, got in={in_channels}, out={out_channels}, gs={group_size}"
        )));
    }
    if factor_t != 1 && factor_t != 2 {
        return Err(BackendError::InvalidDimensions(format!(
            "avgdown3d_f32 supports factor_t 1 or 2, got {factor_t}"
        )));
    }
    if in_rows < 2 || !in_rows.is_multiple_of(2) || width < 2 || !width.is_multiple_of(2) {
        return Err(BackendError::InvalidDimensions(format!(
            "avgdown3d_f32 requires even in_rows >= 2 and even width >= 2, got {in_rows}x{width}"
        )));
    }
    let expected_in = in_channels * in_rows * width;
    let expected_out = out_channels * (in_rows / 2) * (width / 2);
    if input.len() < expected_in || output.len() < expected_out {
        return Err(BackendError::BufferSizeMismatch {
            expected: expected_in.max(expected_out),
            actual: input.len().min(output.len()),
        });
    }
    let stream_raw = stream.map_or(std::ptr::null_mut(), |s| s.as_raw());
    let status = unsafe {
        crate::ffi::kokorin_hip_avgdown3d_f32(
            input.as_ptr(),
            output.as_mut_ptr(),
            in_channels as c_int,
            out_channels as c_int,
            group_size as c_int,
            factor_t as c_int,
            in_rows as c_int,
            width as c_int,
            stream_raw,
        )
    };
    check_hip_status(status, "avgdown3d_f32")
}

/// Device-residency band copy: `band[c, i, x] = full[c, r0 + i, x]` — copies
/// the row range `[r0, r0 + rows)` (rows < 128) of every channel from the
/// full planar tensor `[channels, full_rows, width]` into the packed band
/// `[channels, rows, width]`.
#[allow(clippy::too_many_arguments)]
pub fn band_extract_f32(
    full: &GpuBuffer<f32>,
    band: &mut GpuBuffer<f32>,
    r0: usize,
    rows: usize,
    channels: usize,
    full_rows: usize,
    width: usize,
    stream: Option<&HipStream>,
) -> Result<(), BackendError> {
    check_band_rows(rows)?;
    check_band_copy_sizes(full, band, r0, rows, channels, full_rows, width)?;
    let stream_raw = stream.map_or(std::ptr::null_mut(), |s| s.as_raw());
    let status = unsafe {
        crate::ffi::kokorin_hip_band_extract_f32(
            full.as_ptr(),
            band.as_mut_ptr(),
            r0 as c_int,
            rows as c_int,
            channels as c_int,
            full_rows as c_int,
            width as c_int,
            stream_raw,
        )
    };
    check_hip_status(status, "band_extract_f32")
}

/// Device-residency band copy: `full[c, r0 + i, x] = band[c, band_row_offset + i, x]`
/// — writes `rows` (< 128) rows of the band `[channels, band_row_stride, width]`
/// (channel stride `band_row_stride * width`, valid rows starting at
/// `band_row_offset`, e.g. the halo top of a stage band) into the row range
/// `[r0, r0 + rows)` of the full planar tensor `[channels, full_rows, width]`.
#[allow(clippy::too_many_arguments)]
pub fn band_scatter_f32(
    band: &GpuBuffer<f32>,
    band_row_offset: usize,
    band_row_stride: usize,
    full: &mut GpuBuffer<f32>,
    r0: usize,
    rows: usize,
    channels: usize,
    full_rows: usize,
    width: usize,
    stream: Option<&HipStream>,
) -> Result<(), BackendError> {
    check_band_rows(rows)?;
    if band_row_offset + rows > band_row_stride || band_row_stride == 0 {
        return Err(BackendError::InvalidDimensions(format!(
            "band scatter band rows [{band_row_offset}, {}) exceed the band stride {band_row_stride}",
            band_row_offset + rows
        )));
    }
    let expected_full = channels * full_rows * width;
    let expected_band = channels * band_row_stride * width;
    if full.len() < expected_full || band.len() < expected_band {
        return Err(BackendError::BufferSizeMismatch {
            expected: expected_full.max(expected_band),
            actual: full.len().min(band.len()),
        });
    }
    if r0 + rows > full_rows || channels == 0 || width == 0 {
        let end = r0 + rows;
        return Err(BackendError::InvalidDimensions(format!(
            "band scatter out of range: rows [{r0}, {end}) of {full_rows} (channels={channels}, width={width})"
        )));
    }
    let stream_raw = stream.map_or(std::ptr::null_mut(), |s| s.as_raw());
    let status = unsafe {
        crate::ffi::kokorin_hip_band_scatter_f32(
            band.as_ptr(),
            full.as_mut_ptr(),
            band_row_offset as c_int,
            rows as c_int,
            band_row_stride as c_int,
            r0 as c_int,
            channels as c_int,
            full_rows as c_int,
            width as c_int,
            stream_raw,
        )
    };
    check_hip_status(status, "band_scatter_f32")
}

/// Shared size checks for [`band_extract_f32`] / [`band_scatter_f32`].
#[allow(clippy::too_many_arguments)]
fn check_band_copy_sizes(
    full: &GpuBuffer<f32>,
    band: &GpuBuffer<f32>,
    r0: usize,
    rows: usize,
    channels: usize,
    full_rows: usize,
    width: usize,
) -> Result<(), BackendError> {
    if r0 + rows > full_rows || channels == 0 || width == 0 {
        let end = r0 + rows;
        return Err(BackendError::InvalidDimensions(format!(
            "band copy out of range: rows [{r0}, {end}) of {full_rows} (channels={channels}, width={width})"
        )));
    }
    let expected_full = channels * full_rows * width;
    let expected_band = channels * rows * width;
    if full.len() < expected_full || band.len() < expected_band {
        return Err(BackendError::BufferSizeMismatch {
            expected: expected_full.max(expected_band),
            actual: full.len().min(band.len()),
        });
    }
    Ok(())
}
