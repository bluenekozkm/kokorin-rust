use super::block::{gelu, layer_norm, linear_with_bias};
use crate::error::EncoderError;

/// 2x2 spatial unshuffle: groups 2x2 neighboring patches and concatenates their features.
///
/// Input features shape: `[grid_h, grid_w, hidden_dim]`.
/// Output features shape: `[grid_h / 2, grid_w / 2, 4 * hidden_dim]`.
pub fn spatial_unshuffle_2x2(
    features: &[f32],
    grid_h: usize,
    grid_w: usize,
    hidden_dim: usize,
) -> Result<Vec<f32>, EncoderError> {
    if !grid_h.is_multiple_of(2) || !grid_w.is_multiple_of(2) {
        return Err(EncoderError::InvalidTokenSequence(format!(
            "spatial unshuffle requires even grid dimensions, got {grid_h}x{grid_w}"
        )));
    }
    let expected_len = grid_h * grid_w * hidden_dim;
    if features.len() != expected_len {
        return Err(EncoderError::InvalidTokenSequence(format!(
            "features length {} != grid_h ({grid_h}) * grid_w ({grid_w}) * hidden_dim ({hidden_dim}) = {expected_len}",
            features.len()
        )));
    }

    let merged_h = grid_h / 2;
    let merged_w = grid_w / 2;
    let out_dim = 4 * hidden_dim;
    let mut out = vec![0.0f32; merged_h * merged_w * out_dim];

    for my in 0..merged_h {
        for mx in 0..merged_w {
            let out_idx = (my * merged_w + mx) * out_dim;
            let mut offset = 0;
            for dy in 0..2 {
                for dx in 0..2 {
                    let py = 2 * my + dy;
                    let px = 2 * mx + dx;
                    let in_idx = (py * grid_w + px) * hidden_dim;
                    out[out_idx + offset..out_idx + offset + hidden_dim]
                        .copy_from_slice(&features[in_idx..in_idx + hidden_dim]);
                    offset += hidden_dim;
                }
            }
        }
    }

    Ok(out)
}

/// Expands `image_pad_mask` by 4x for the 2x2 latent token contract.
pub fn expand_image_pad_mask_x4(mask: &[bool]) -> Vec<bool> {
    let mut expanded = Vec::with_capacity(mask.len() * 4);
    for &m in mask {
        expanded.push(m);
        expanded.push(m);
        expanded.push(m);
        expanded.push(m);
    }
    expanded
}

/// Patch Merger: 2x2 spatial unshuffle followed by MLP projection.
#[derive(Clone, Debug, PartialEq)]
pub struct PatchMerger {
    pub norm_weight: Vec<f32>,
    pub norm_bias: Vec<f32>,
    pub linear_fc1_weight: Vec<f32>,
    pub linear_fc1_bias: Vec<f32>,
    pub linear_fc2_weight: Vec<f32>,
    pub linear_fc2_bias: Vec<f32>,
    pub in_dim: usize,
    pub fc1_out_dim: usize,
    pub out_dim: usize,
    pub eps: f32,
}

impl PatchMerger {
    /// Merges 2x2 patch features into language model embedding space `[n_merged, out_dim]`.
    pub fn forward(
        &self,
        features: &[f32],
        grid_h: usize,
        grid_w: usize,
        hidden_dim: usize,
    ) -> Result<Vec<f32>, EncoderError> {
        let (merged_input, in_dim) = if self.norm_weight.len() == hidden_dim {
            // Norm applied before spatial unshuffle
            let normed = layer_norm(features, &self.norm_weight, &self.norm_bias, self.eps)?;
            let unshared = spatial_unshuffle_2x2(&normed, grid_h, grid_w, hidden_dim)?;
            (unshared, 4 * hidden_dim)
        } else {
            // Spatial unshuffle then norm on 4608
            let unshared = spatial_unshuffle_2x2(features, grid_h, grid_w, hidden_dim)?;
            let normed = layer_norm(&unshared, &self.norm_weight, &self.norm_bias, self.eps)?;
            (normed, unshared.len() / ((grid_h / 2) * (grid_w / 2)))
        };

        // Linear FC1 -> GELU -> Linear FC2
        let fc1_out = linear_with_bias(
            &merged_input,
            &self.linear_fc1_weight,
            Some(&self.linear_fc1_bias),
            in_dim,
            self.fc1_out_dim,
        )?;

        let act = gelu(&fc1_out);

        let out = linear_with_bias(
            &act,
            &self.linear_fc2_weight,
            Some(&self.linear_fc2_bias),
            self.fc1_out_dim,
            self.out_dim,
        )?;

        Ok(out)
    }
}

/// Deepstack projection module for intermediate vision features.
#[derive(Clone, Debug, PartialEq)]
pub struct DeepstackProjection {
    pub layer_idx: usize,
    pub merger: PatchMerger,
}

impl DeepstackProjection {
    pub fn forward(
        &self,
        features: &[f32],
        grid_h: usize,
        grid_w: usize,
        hidden_dim: usize,
    ) -> Result<Vec<f32>, EncoderError> {
        self.merger.forward(features, grid_h, grid_w, hidden_dim)
    }
}
