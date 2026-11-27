use crate::error::BackendError;
use crate::ffi::{check_hip_status, kokorin_hip_requant_q8_band};
use crate::guard::DispatchGuard;
use crate::memory::GpuBuffer;
use crate::ops::check_band_rows;
use crate::stream::HipStream;
use crate::tile::TileSpec;
use std::ffi::c_void;

/// GGUF Q8_0 superblock payload: 32 elements per block.
///
/// Matches the CPU decoder in `kokorin-gguf` (`dequant_blocks`,
/// `GgmlDType::Q8_0`) and the GPU `dequant_q8_0_kernel` bit-for-bit.
pub const Q8_0_BLOCK_ELEMS: usize = 32;

/// GGUF Q8_0 superblock wire size in bytes: f16 scale (LE) + 32 signed i8
/// codes; dequant is `out[i] = d * float(qs[i])`.
pub const Q8_0_BLOCK_BYTES: usize = 34;

/// [`requant_q8_band`] with a staging row offset: the band is
/// `staging[staging_row .. staging_row + band_rows]` and lands at row
/// `dst_row` of the packed superblock stream. Pointer math only — the same
/// kernel, no repack. Serves a requant that reads one band out of a
/// larger device-resident merged matrix instead of a band-local staging
/// buffer.
#[allow(clippy::too_many_arguments)]
pub fn requant_q8_band_offset(
    guard: &mut DispatchGuard,
    spec: &TileSpec,
    staging: &GpuBuffer<f32>,
    staging_row: usize,
    dst_q8: &mut GpuBuffer<u8>,
    dst_row: usize,
    band_rows: usize,
    cols: usize,
    stream: Option<&HipStream>,
) -> Result<(), BackendError> {
    check_band_rows(band_rows)?;
    if cols == 0 || !cols.is_multiple_of(Q8_0_BLOCK_ELEMS) {
        return Err(BackendError::InvalidDimensions(format!(
            "requant_q8_band requires non-zero cols that are a multiple of the Q8_0 block size {Q8_0_BLOCK_ELEMS}, got {cols}"
        )));
    }
    let blocks_per_row = cols / Q8_0_BLOCK_ELEMS;
    let staging_elems = band_rows * cols;
    let staging_offset = staging_row * cols;
    let band_bytes = band_rows * blocks_per_row * Q8_0_BLOCK_BYTES;
    let offset_bytes = dst_row * blocks_per_row * Q8_0_BLOCK_BYTES;
    if staging.len() < staging_offset + staging_elems || dst_q8.len() < offset_bytes + band_bytes {
        return Err(BackendError::BufferSizeMismatch {
            expected: (staging_offset + staging_elems).max(offset_bytes + band_bytes),
            actual: staging.len().min(dst_q8.len()),
        });
    }
    let staging_ptr = staging.slice_offset(staging_offset, staging_elems)?;
    let dst_ptr = dst_q8.slice_mut_offset(offset_bytes, band_bytes)?;
    let stream_raw = stream.map_or(std::ptr::null_mut(), |s| s.as_raw());
    guard.launch_fallible(spec, || {
        let status = unsafe {
            kokorin_hip_requant_q8_band(
                staging_ptr as *const c_void,
                dst_ptr as *mut c_void,
                band_rows,
                cols,
                stream_raw,
            )
        };
        check_hip_status(status, "requant_q8_band")
    })
}
