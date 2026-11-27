use crate::error::EncoderError;

/// Side length of the square learned position-embed table: the exact integer
/// square root of its row count.
///
/// Fails loud when the row count is not a perfect square.
pub fn vision_num_grid_per_side(pos_rows: usize) -> Result<usize, EncoderError> {
    let side = (pos_rows as f64).sqrt() as usize;
    if side == 0 || side * side != pos_rows {
        return Err(EncoderError::ContractViolation(format!(
            "vision pos-embed table holds {pos_rows} rows, not a perfect square \
             (num_position_embeddings must be side^2)"
        )));
    }
    Ok(side)
}

/// Per-axis bilinear taps and weights with `align_corners=True`.
///
/// The source coordinate is `index * (side - 1) / max(size - 1, 1)` (endpoints map
/// to endpoints; the `max(.., 1)` avoids a divide-by-zero when the target
/// axis has a single cell), the taps are `floor` and `floor + 1` clamped to
/// the table border, and the weights are the linear hat `(1 - distance)`
/// clamped at zero. Tap order is `[floor, floor + 1]`.
pub fn bilinear_axis_taps(
    index: usize,
    target_size: usize,
    source_side: usize,
) -> ([usize; 2], [f32; 2]) {
    let src = index as f32 * source_side.saturating_sub(1) as f32
        / target_size.saturating_sub(1).max(1) as f32;
    let floor = src.floor();
    let frac = src - floor;
    let t0 = (floor as usize).min(source_side - 1);
    let t1 = (floor as usize + 1).min(source_side - 1);
    ([t0, t1], [(1.0 - frac).max(0.0), frac.max(0.0)])
}

/// Interpolates the square learned position-embed table to a patch grid.
///
/// `pos_embed` is the row-major `[side * side, hidden]` table (row-major =
/// h then w). Returns `[grid_h * grid_w, hidden]` rows in raster patch order, in f32.
pub fn bilinear_pos_embed_rows(
    pos_embed: &[f32],
    grid_h: usize,
    grid_w: usize,
    hidden: usize,
) -> Result<Vec<f32>, EncoderError> {
    if hidden == 0 || !pos_embed.len().is_multiple_of(hidden) {
        return Err(EncoderError::ContractViolation(format!(
            "bilinear_pos_embed_rows: pos_embed len {} must be a non-zero multiple of hidden ({hidden})",
            pos_embed.len()
        )));
    }
    let pos_rows = pos_embed.len() / hidden;
    let side = vision_num_grid_per_side(pos_rows)?;
    if grid_h == 0 || grid_w == 0 {
        return Err(EncoderError::ContractViolation(
            "bilinear_pos_embed_rows: grid dimensions must be non-zero".to_string(),
        ));
    }

    let n_patches = grid_h * grid_w;
    let mut out = vec![0.0f32; n_patches * hidden];
    for patch in 0..n_patches {
        let row = patch / grid_w;
        let col = patch % grid_w;
        let (h_taps, h_w) = bilinear_axis_taps(row, grid_h, side);
        let (w_taps, w_w) = bilinear_axis_taps(col, grid_w, side);
        let taps = [
            h_taps[0] * side + w_taps[0],
            h_taps[0] * side + w_taps[1],
            h_taps[1] * side + w_taps[0],
            h_taps[1] * side + w_taps[1],
        ];
        let weights = [
            h_w[0] * w_w[0],
            h_w[0] * w_w[1],
            h_w[1] * w_w[0],
            h_w[1] * w_w[1],
        ];
        let dst = &mut out[patch * hidden..(patch + 1) * hidden];
        for (tap, weight) in taps.iter().zip(weights.iter()) {
            let src = &pos_embed[tap * hidden..(tap + 1) * hidden];
            for d in 0..hidden {
                dst[d] += weight * src[d];
            }
        }
    }
    Ok(out)
}

/// Extracts the patch pixel matrix shared by the CPU conv and the GPU patch GEMM.
///
/// For every patch `(py, px)` of the `[in_channels, h, w]` image this lays
/// out one row of `patch_size * patch_size * in_channels` values ordered
/// `[c][kh][kw]`, where element `(c, kh, kw)` is
/// `image[c * h * w + (py * patch_size + kh) * w + px * patch_size + kw]` —
/// exactly the pixel order `PatchEmbed::forward` consumes.
///
/// Returns `(matrix [grid_h * grid_w, ps * ps * in_channels], grid_h, grid_w)`.
pub fn extract_patch_matrix(
    image: &[f32],
    h: usize,
    w: usize,
    patch_size: usize,
    in_channels: usize,
) -> Result<(Vec<f32>, usize, usize), EncoderError> {
    if h == 0 || w == 0 || !h.is_multiple_of(patch_size) || !w.is_multiple_of(patch_size) {
        return Err(EncoderError::InvalidTokenSequence(format!(
            "image dimensions ({h}x{w}) must be positive multiples of patch_size ({patch_size})"
        )));
    }
    let expected_image_len = in_channels * h * w;
    if image.len() != expected_image_len {
        return Err(EncoderError::InvalidTokenSequence(format!(
            "image len {} != in_channels ({in_channels}) * h ({h}) * w ({w}) = {expected_image_len}",
            image.len()
        )));
    }

    let ps = patch_size;
    let grid_h = h / patch_size;
    let grid_w = w / patch_size;
    let row_len = ps * ps * in_channels;
    let mut out = vec![0.0f32; grid_h * grid_w * row_len];

    for py in 0..grid_h {
        for px in 0..grid_w {
            let row = (py * grid_w + px) * row_len;
            for c in 0..in_channels {
                for kh in 0..ps {
                    for kw in 0..ps {
                        out[row + (c * ps + kh) * ps + kw] =
                            image[c * h * w + (py * ps + kh) * w + px * ps + kw];
                    }
                }
            }
        }
    }

    Ok((out, grid_h, grid_w))
}

/// Patch embedding module (2D / 3D convolution).
#[derive(Clone, Debug, PartialEq)]
pub struct PatchEmbed {
    pub weight: Vec<f32>,
    pub bias: Vec<f32>,
    pub shape_row_major: Vec<usize>,
    pub patch_size: usize,
    pub temporal_patch_size: usize,
    pub in_channels: usize,
    pub hidden_dim: usize,
}

impl PatchEmbed {
    /// Applies patch embedding to an image of shape `[in_channels, h, w]`.
    ///
    /// For 2D images, temporal frames are treated as identical copies over `temporal_patch_size = 2`.
    /// Returns `(patch_features, grid_h, grid_w)`.
    pub fn forward(
        &self,
        image: &[f32],
        h: usize,
        w: usize,
    ) -> Result<(Vec<f32>, usize, usize), EncoderError> {
        let (patch_mat, grid_h, grid_w) =
            extract_patch_matrix(image, h, w, self.patch_size, self.in_channels)?;

        let n_patches = grid_h * grid_w;
        let mut out = vec![0.0f32; n_patches * self.hidden_dim];

        let ps = self.patch_size;
        let row_len = ps * ps * self.in_channels;
        let is_5d = self.shape_row_major.len() == 5; // [hidden_dim, in_channels, temporal_patch_size, ps, ps]

        for patch_idx in 0..n_patches {
            let patch_row = &patch_mat[patch_idx * row_len..(patch_idx + 1) * row_len];
            let out_offset = patch_idx * self.hidden_dim;

            for out_c in 0..self.hidden_dim {
                let mut sum = self.bias[out_c];

                if is_5d {
                    for c in 0..self.in_channels {
                        for kh in 0..ps {
                            for kw in 0..ps {
                                let pixel = patch_row[(c * ps + kh) * ps + kw];

                                // Sum over temporal frames (temporal_patch_size = 2)
                                for t in 0..self.temporal_patch_size {
                                    let w_idx = (((out_c * self.in_channels + c)
                                        * self.temporal_patch_size
                                        + t)
                                        * ps
                                        + kh)
                                        * ps
                                        + kw;
                                    sum += self.weight[w_idx] * pixel;
                                }
                            }
                        }
                    }
                } else {
                    // 4D: [hidden_dim, in_channels, ps, ps]
                    for c in 0..self.in_channels {
                        for kh in 0..ps {
                            for kw in 0..ps {
                                let pixel = patch_row[(c * ps + kh) * ps + kw];
                                let w_idx = ((out_c * self.in_channels + c) * ps + kh) * ps + kw;
                                sum += self.weight[w_idx] * pixel;
                            }
                        }
                    }
                }

                out[out_offset + out_c] = sum;
            }
        }

        Ok((out, grid_h, grid_w))
    }
}
