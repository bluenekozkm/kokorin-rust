use crate::error::BackendError;
use serde::{Deserialize, Serialize};

/// Minimum resolution (height in pixels or latent rows) at which full-frame
/// execution is strictly rejected and band/tile decomposition is required.
pub const BAND_MIN_RESOLUTION: u32 = 128;

/// Hard upper bound on element count for any single dispatch.
pub const MAX_ELEMS_PER_DISPATCH: usize = 64 * 1024 * 1024; // 64M elements

/// Tile specification carrying dispatch bounds and tiling geometry.
///
/// Every GPU operation must carry a `TileSpec`. Any full-frame op with
/// output height >= `BAND_MIN_RESOLUTION` (128) that is not decomposed into
/// bands or tiles is rejected with `BackendError::UnboundedFullFrame`.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Serialize, Deserialize)]
pub struct TileSpec {
    /// Number of rows for this dispatch tile.
    pub rows: u32,
    /// Number of columns for this dispatch tile.
    pub cols: u32,
    /// Number of channels.
    pub channels: u32,
    /// Height dimension of the tile (or full frame if un-tiled).
    pub height: u32,
    /// Width dimension of the tile (or full frame if un-tiled).
    pub width: u32,
    /// Whether this dispatch represents a band or spatial tile.
    pub is_band_or_tiled: bool,
    /// Starting row offset in the full frame (0 for full-frame).
    pub start_row: u32,
    /// Starting column offset in the full frame (0 for full-frame/full-width band).
    pub start_col: u32,
}

impl TileSpec {
    /// Constructs a full-frame tile specification.
    ///
    /// Fails loud with `BackendError::UnboundedFullFrame` if `height >= BAND_MIN_RESOLUTION` (128).
    pub fn full_frame(height: u32, width: u32, channels: u32) -> Result<Self, BackendError> {
        if height == 0 || width == 0 || channels == 0 {
            return Err(BackendError::InvalidTileBounds {
                reason: format!(
                    "Dimensions must be non-zero: height={height}, width={width}, channels={channels}"
                ),
            });
        }

        if height >= BAND_MIN_RESOLUTION {
            return Err(BackendError::UnboundedFullFrame { height, width });
        }

        let spec = Self {
            rows: height,
            cols: width,
            channels,
            height,
            width,
            is_band_or_tiled: false,
            start_row: 0,
            start_col: 0,
        };
        spec.validate()?;
        Ok(spec)
    }

    /// Constructs a banded tile specification covering a slice of rows.
    ///
    /// Bands must satisfy `num_rows < BAND_MIN_RESOLUTION` (128).
    pub fn banded(
        start_row: u32,
        num_rows: u32,
        width: u32,
        channels: u32,
    ) -> Result<Self, BackendError> {
        if num_rows == 0 || width == 0 || channels == 0 {
            return Err(BackendError::InvalidTileBounds {
                reason: format!(
                    "Dimensions must be non-zero: num_rows={num_rows}, width={width}, channels={channels}"
                ),
            });
        }

        if num_rows >= BAND_MIN_RESOLUTION {
            return Err(BackendError::UnboundedFullFrame {
                height: num_rows,
                width,
            });
        }

        let spec = Self {
            rows: num_rows,
            cols: width,
            channels,
            height: num_rows,
            width,
            is_band_or_tiled: true,
            start_row,
            start_col: 0,
        };
        spec.validate()?;
        Ok(spec)
    }

    /// Total number of elements in this tile (`rows * cols * channels`).
    pub fn num_elements(&self) -> usize {
        (self.rows as usize) * (self.cols as usize) * (self.channels as usize)
    }

    /// Validates this tile specification against GPU ring-safety rules.
    pub fn validate(&self) -> Result<(), BackendError> {
        if self.rows == 0
            || self.cols == 0
            || self.channels == 0
            || self.height == 0
            || self.width == 0
        {
            return Err(BackendError::InvalidTileBounds {
                reason: format!(
                    "Tile dimensions must be positive, got rows={}, cols={}, channels={}, height={}, width={}",
                    self.rows, self.cols, self.channels, self.height, self.width
                ),
            });
        }

        // Full-frame operations with height >= 128 are forbidden.
        if !self.is_band_or_tiled && self.height >= BAND_MIN_RESOLUTION {
            return Err(BackendError::UnboundedFullFrame {
                height: self.height,
                width: self.width,
            });
        }

        // Even if marked banded/tiled, each individual dispatch's row count must remain bounded.
        if self.rows >= BAND_MIN_RESOLUTION {
            return Err(BackendError::UnboundedFullFrame {
                height: self.rows,
                width: self.cols,
            });
        }

        // Element count hard cap per dispatch unit.
        let elems = self.num_elements();
        if elems > MAX_ELEMS_PER_DISPATCH {
            return Err(BackendError::DispatchRejected(format!(
                "Tile elements ({elems}) exceed MAX_ELEMS_PER_DISPATCH ({MAX_ELEMS_PER_DISPATCH})"
            )));
        }

        Ok(())
    }
}
