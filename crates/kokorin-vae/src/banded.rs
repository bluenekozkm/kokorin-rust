use crate::error::VaeError;

/// Slicing metadata for one horizontal band in banded VAE decode.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct BandSlice {
    /// Start row in the input tensor (including top halo).
    pub in_start_row: usize,
    /// End row in the input tensor (including bottom halo).
    pub in_end_row: usize,
    /// Start row in the target output tensor (excluding top halo).
    pub out_start_row: usize,
    /// End row in the target output tensor (excluding bottom halo).
    pub out_end_row: usize,
    /// Number of halo rows at the top of the input slice.
    pub halo_top: usize,
    /// Number of halo rows at the bottom of the input slice.
    pub halo_bottom: usize,
}

impl BandSlice {
    /// Total number of input rows (including halos).
    pub fn input_rows(&self) -> usize {
        self.in_end_row - self.in_start_row
    }

    /// Number of valid output rows to be copied to destination.
    pub fn output_rows(&self) -> usize {
        self.out_end_row - self.out_start_row
    }
}

/// Computes horizontal band slices with per-op halo for ring-safe execution.
///
/// Each band extracts `[out_start_row - halo, out_end_row + halo)` clamped to `[0, total_rows)`.
/// Halos at borders (top of first band, bottom of last band) are 0 because boundary padding
/// is handled by the conv layers.
pub fn compute_band_slices(total_rows: usize, band_rows: usize, halo: usize) -> Vec<BandSlice> {
    if total_rows == 0 || band_rows == 0 {
        return Vec::new();
    }

    let mut slices = Vec::new();
    let mut r = 0;
    while r < total_rows {
        let out_start_row = r;
        let out_end_row = (r + band_rows).min(total_rows);

        let in_start_row = out_start_row.saturating_sub(halo);
        let in_end_row = (out_end_row + halo).min(total_rows);

        let halo_top = out_start_row - in_start_row;
        let halo_bottom = in_end_row - out_end_row;

        slices.push(BandSlice {
            in_start_row,
            in_end_row,
            out_start_row,
            out_end_row,
            halo_top,
            halo_bottom,
        });

        r += band_rows;
    }

    slices
}

/// Extracts the input slice (including halos) from a contiguous tensor buffer.
///
/// Supports multi-channel planar tensors `[channels, total_rows, cols]`.
/// Slicing extracts rows `[in_start_row, in_end_row)` for each channel `c in 0..channels`.
pub fn extract_band_input(
    src: &[f32],
    slice: &BandSlice,
    cols: usize,
    channels: usize,
) -> Result<Vec<f32>, VaeError> {
    if channels == 0 || cols == 0 {
        return Err(VaeError::BandedDecodeError(
            "channels and cols must be non-zero".to_string(),
        ));
    }
    if !src.len().is_multiple_of(channels * cols) {
        return Err(VaeError::BandedDecodeError(format!(
            "source length {} is not a multiple of channels ({channels}) * cols ({cols})",
            src.len()
        )));
    }
    let total_rows = src.len() / (channels * cols);
    if slice.in_end_row > total_rows {
        return Err(VaeError::BandedDecodeError(format!(
            "slice end row {} exceeds total rows {total_rows}",
            slice.in_end_row
        )));
    }

    let in_rows = slice.input_rows();
    let band_channel_stride = in_rows * cols;
    let channel_stride = total_rows * cols;
    let mut out = vec![0.0f32; channels * band_channel_stride];

    for c in 0..channels {
        let src_ch_offset = c * channel_stride;
        let dst_ch_offset = c * band_channel_stride;
        for r in 0..in_rows {
            let src_row = slice.in_start_row + r;
            let src_start = src_ch_offset + src_row * cols;
            let dst_start = dst_ch_offset + r * cols;
            out[dst_start..dst_start + cols].copy_from_slice(&src[src_start..src_start + cols]);
        }
    }

    Ok(out)
}

/// Stitches band decode outputs into the destination buffer via direct copy (no blending).
///
/// Supports multi-channel planar tensors `[channels, total_rows, cols]`.
/// For each band, the core rows `[halo_top, halo_top + output_rows)` are copied directly
/// into `dst` at `[out_start_row, out_end_row)` for each channel `c in 0..channels`.
pub fn stitch_bands<T: AsRef<[f32]>>(
    dst: &mut [f32],
    bands: &[BandSlice],
    band_outputs: &[T],
    cols: usize,
    channels: usize,
) -> Result<(), VaeError> {
    if bands.len() != band_outputs.len() {
        return Err(VaeError::BandedDecodeError(format!(
            "slice count ({}) != output count ({})",
            bands.len(),
            band_outputs.len()
        )));
    }

    if bands.is_empty() {
        return Ok(());
    }

    if channels == 0 || cols == 0 {
        return Err(VaeError::BandedDecodeError(
            "channels and cols must be non-zero".to_string(),
        ));
    }

    if !dst.len().is_multiple_of(channels * cols) {
        return Err(VaeError::BandedDecodeError(format!(
            "destination length {} is not a multiple of channels ({channels}) * cols ({cols})",
            dst.len()
        )));
    }

    let total_rows = dst.len() / (channels * cols);
    let min_rows_needed = bands.last().map(|s| s.out_end_row).unwrap_or(0);
    if total_rows < min_rows_needed {
        return Err(VaeError::BandedDecodeError(format!(
            "destination total rows {total_rows} is smaller than required {min_rows_needed}",
        )));
    }

    let dst_channel_stride = total_rows * cols;

    for (slice, output) in bands.iter().zip(band_outputs.iter()) {
        let out_data = output.as_ref();
        let in_rows = slice.input_rows();
        let expected_band_len = channels * in_rows * cols;

        if out_data.len() != expected_band_len {
            return Err(VaeError::BandedDecodeError(format!(
                "band [{}, {}) expected {expected_band_len} elements (channels={channels}, in_rows={in_rows}, cols={cols}), got {}",
                slice.in_start_row,
                slice.in_end_row,
                out_data.len()
            )));
        }

        let out_rows = slice.output_rows();
        let band_channel_stride = in_rows * cols;

        for c in 0..channels {
            let src_ch_offset = c * band_channel_stride;
            let dst_ch_offset = c * dst_channel_stride;

            for r in 0..out_rows {
                let src_row = slice.halo_top + r;
                let dst_row = slice.out_start_row + r;

                let src_start = src_ch_offset + src_row * cols;
                let dst_start = dst_ch_offset + dst_row * cols;

                dst[dst_start..dst_start + cols]
                    .copy_from_slice(&out_data[src_start..src_start + cols]);
            }
        }
    }

    Ok(())
}
