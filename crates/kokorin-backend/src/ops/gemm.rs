use crate::error::BackendError;
use crate::ffi::{check_hip_status, kokorin_hip_gemm_bf16, kokorin_hip_gemm_f32};
use crate::guard::DispatchGuard;
use crate::memory::GpuBuffer;
use crate::stream::HipStream;
use crate::tile::TileSpec;
use half::bf16;
use std::ffi::{c_float, c_int, c_void};

/// Executes a single bf16 matrix multiplication ($C = A \times B$) under the ring-safety guard.
///
/// - `A` has shape $[M, K]$
/// - `B` has shape $[K, N]$
/// - `C` has shape $[M, N]$
///
/// Must be passed a validated `TileSpec` (or one that will be validated by `guard`).
/// If $M \ge 128$ and `spec.is_band_or_tiled == false`, the launch is strictly rejected.
#[allow(clippy::too_many_arguments)]
pub fn gemm_bf16(
    guard: &mut DispatchGuard,
    spec: &TileSpec,
    a: &GpuBuffer<bf16>,
    b: &GpuBuffer<bf16>,
    c: &mut GpuBuffer<bf16>,
    m: u32,
    n: u32,
    k: u32,
    stream: Option<&HipStream>,
) -> Result<(), BackendError> {
    let expected_a = (m as usize) * (k as usize);
    let expected_b = (k as usize) * (n as usize);
    let expected_c = (m as usize) * (n as usize);

    if a.len() < expected_a {
        return Err(BackendError::BufferSizeMismatch {
            expected: expected_a,
            actual: a.len(),
        });
    }
    if b.len() < expected_b {
        return Err(BackendError::BufferSizeMismatch {
            expected: expected_b,
            actual: b.len(),
        });
    }
    if c.len() < expected_c {
        return Err(BackendError::BufferSizeMismatch {
            expected: expected_c,
            actual: c.len(),
        });
    }

    let stream_raw = stream.map_or(std::ptr::null_mut(), |s| s.as_raw());

    guard.launch_fallible(spec, || {
        let status = unsafe {
            kokorin_hip_gemm_bf16(
                a.as_raw_ptr(),
                b.as_raw_ptr(),
                c.as_raw_mut_ptr(),
                m as c_int,
                n as c_int,
                k as c_int,
                stream_raw,
            )
        };
        check_hip_status(status, "gemm_bf16")
    })
}

/// Executes a banded slice of bf16 matrix multiplication ($C_{\text{band}} = A_{\text{band}} \times B$).
///
/// - `A_full`: full $[M_{\text{full}}, K]$ buffer.
/// - `B`: $[K, N]$ buffer.
/// - `C_full`: full $[M_{\text{full}}, N]$ buffer.
/// - Computes rows in range $[band\_start\_row .. band\_start\_row + band\_rows)$.
#[allow(clippy::too_many_arguments)]
pub fn gemm_bf16_band(
    guard: &mut DispatchGuard,
    spec: &TileSpec,
    a_full: &GpuBuffer<bf16>,
    b: &GpuBuffer<bf16>,
    c_full: &mut GpuBuffer<bf16>,
    full_m: u32,
    n: u32,
    k: u32,
    band_start_row: u32,
    band_rows: u32,
    stream: Option<&HipStream>,
) -> Result<(), BackendError> {
    if band_start_row + band_rows > full_m {
        return Err(BackendError::InvalidDimensions(format!(
            "Band row bounds [{band_start_row} .. {}) exceed full_m {full_m}",
            band_start_row + band_rows
        )));
    }

    let a_offset = (band_start_row as usize) * (k as usize);
    let c_offset = (band_start_row as usize) * (n as usize);
    let band_a_count = (band_rows as usize) * (k as usize);
    let band_c_count = (band_rows as usize) * (n as usize);

    let a_ptr = a_full.slice_offset(a_offset, band_a_count)?;
    let c_ptr = c_full.slice_mut_offset(c_offset, band_c_count)?;
    let stream_raw = stream.map_or(std::ptr::null_mut(), |s| s.as_raw());

    guard.launch_fallible(spec, || {
        let status = unsafe {
            kokorin_hip_gemm_bf16(
                a_ptr as *const c_void,
                b.as_raw_ptr(),
                c_ptr as *mut c_void,
                band_rows as c_int,
                n as c_int,
                k as c_int,
                stream_raw,
            )
        };
        check_hip_status(status, "gemm_bf16_band")
    })
}

/// One strided-batched launch covering `n_bands` consecutive full bands of a
/// banded GEMM: band `i` computes
/// `C[i·band_rows .. (i+1)·band_rows] = A[i·band_rows ..] × B` on the FULL
/// `a_full` / `c_full` buffers (`b` is the shared `[k, n]` weight).
///
/// This is the O(1)-host-call form of the per-band [`gemm_bf16_band`] loop —
/// the guard validates the per-band `spec` and counts ONE dispatch, while the
/// launch carries the whole band grid (one bounded dispatch per logical op:
/// host-call granularity stays O(logical ops), never O(bands)).
///
/// Returns `Ok(true)` when the library served the launch and `Ok(false)` when
/// it cannot (no `libhipblaslt`, no algo, dispatch failure) — the caller must
/// then run the per-band loop instead.
#[allow(clippy::too_many_arguments)]
pub fn gemm_bf16_band_batched(
    guard: &mut DispatchGuard,
    spec: &TileSpec,
    a_full: &GpuBuffer<bf16>,
    b: &GpuBuffer<bf16>,
    c_full: &mut GpuBuffer<bf16>,
    full_m: u32,
    n: u32,
    k: u32,
    band_rows: u32,
    n_bands: u32,
    stream: Option<&HipStream>,
) -> Result<bool, BackendError> {
    if n_bands == 0 {
        return Ok(true);
    }
    if band_rows >= crate::tile::BAND_MIN_RESOLUTION {
        return Err(BackendError::InvalidDimensions(format!(
            "banded-batch GEMM band_rows {band_rows} must be < {}",
            crate::tile::BAND_MIN_RESOLUTION
        )));
    }
    if n_bands > full_m / band_rows {
        return Err(BackendError::InvalidDimensions(format!(
            "{n_bands} bands of {band_rows} rows exceed full_m {full_m}"
        )));
    }
    let expected_a = (full_m as usize) * (k as usize);
    let expected_b = (k as usize) * (n as usize);
    let expected_c = (full_m as usize) * (n as usize);
    if a_full.len() < expected_a || b.len() < expected_b || c_full.len() < expected_c {
        return Err(BackendError::BufferSizeMismatch {
            expected: expected_a.max(expected_b).max(expected_c),
            actual: a_full.len().min(b.len()).min(c_full.len()),
        });
    }
    let stream_raw = stream.map_or(std::ptr::null_mut(), |s| s.as_raw());
    guard.launch_fallible(spec, || {
        let status = unsafe {
            crate::ffi::kokorin_hip_gemm_bf16_band_batched(
                a_full.as_raw_ptr(),
                b.as_raw_ptr(),
                c_full.as_raw_mut_ptr(),
                full_m as c_int,
                n as c_int,
                k as c_int,
                band_rows as c_int,
                n_bands as c_int,
                stream_raw,
            )
        };
        match status {
            crate::ffi::KOKORIN_HIP_SUCCESS => Ok(true),
            crate::ffi::KOKORIN_HIP_FALLBACK => Ok(false),
            _ => {
                check_hip_status(status, "gemm_bf16_band_batched")?;
                Ok(true)
            }
        }
    })
}

/// Arbitrary-offset banded bf16 GEMM: computes $C_{\text{band}} = A_{\text{band}} \times B$.
///
/// Dispatches `band_rows` rows of $[M, K] \times [K, N] \to [M, N]$
/// with caller-chosen element byte offsets in each of `a_full`, `b_full`,
/// and `c_full`. Used to chain the DiT QKV projection inside one shared
/// buffer and to read weight sections out of one stacked `[3456, 1152]`
/// QKV buffer — pointer math only, no repack. Ring-safety identical to
/// [`gemm_bf16_band`]: guarded launch, band rows < 128 via the caller's spec.
#[allow(clippy::too_many_arguments)]
pub fn gemm_bf16_band_offset(
    guard: &mut DispatchGuard,
    spec: &TileSpec,
    a_full: &GpuBuffer<bf16>,
    a_offset: usize,
    b_full: &GpuBuffer<bf16>,
    b_offset: usize,
    c_full: &mut GpuBuffer<bf16>,
    c_offset: usize,
    band_rows: u32,
    n: u32,
    k: u32,
    stream: Option<&HipStream>,
) -> Result<(), BackendError> {
    let a_count = (band_rows as usize) * (k as usize);
    let b_count = (k as usize) * (n as usize);
    let c_count = (band_rows as usize) * (n as usize);
    let a_ptr = a_full.slice_offset(a_offset, a_count)?;
    let b_ptr = b_full.slice_offset(b_offset, b_count)?;
    let c_ptr = c_full.slice_mut_offset(c_offset, c_count)?;
    let stream_raw = stream.map_or(std::ptr::null_mut(), |s| s.as_raw());
    guard.launch_fallible(spec, || {
        let status = unsafe {
            kokorin_hip_gemm_bf16(
                a_ptr as *const c_void,
                b_ptr as *const c_void,
                c_ptr as *mut c_void,
                band_rows as c_int,
                n as c_int,
                k as c_int,
                stream_raw,
            )
        };
        check_hip_status(status, "gemm_bf16_band_offset")
    })
}

/// Arbitrary-offset banded f32 GEMM:
/// $C_{\text{band}} = \alpha \cdot (A_{\text{band}} \times B) + \beta \cdot C_{\text{band}}$.
///
/// The f32 twin of [`gemm_bf16_band_offset`] — pointer math only, no repack,
/// guarded launch with the band bounded by the caller's spec. `beta = 1.0`
/// accumulates the band in place, so a low-rank delta folds into an
/// already-resident matrix without a separate axpy pass.
#[allow(clippy::too_many_arguments)]
pub fn gemm_f32_band_offset(
    guard: &mut DispatchGuard,
    spec: &TileSpec,
    a_full: &GpuBuffer<f32>,
    a_offset: usize,
    b_full: &GpuBuffer<f32>,
    b_offset: usize,
    c_full: &mut GpuBuffer<f32>,
    c_offset: usize,
    band_rows: u32,
    n: u32,
    k: u32,
    alpha: f32,
    beta: f32,
    stream: Option<&HipStream>,
) -> Result<(), BackendError> {
    let a_count = (band_rows as usize) * (k as usize);
    let b_count = (k as usize) * (n as usize);
    let c_count = (band_rows as usize) * (n as usize);
    let a_ptr = a_full.slice_offset(a_offset, a_count)?;
    let b_ptr = b_full.slice_offset(b_offset, b_count)?;
    let c_ptr = c_full.slice_mut_offset(c_offset, c_count)?;
    let stream_raw = stream.map_or(std::ptr::null_mut(), |s| s.as_raw());
    guard.launch_fallible(spec, || {
        let status = unsafe {
            kokorin_hip_gemm_f32(
                a_ptr,
                b_ptr,
                c_ptr,
                band_rows as c_int,
                n as c_int,
                k as c_int,
                alpha as c_float,
                beta as c_float,
                stream_raw,
            )
        };
        check_hip_status(status, "gemm_f32_band_offset")
    })
}
