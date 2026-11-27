//! Per-token 3-axis RoPE tables for Qwen-Image-2.1.
//!
//! Literal port of `QwenImage21Rope` in the upstream diffusers
//! implementation (`transformer_qwenimage21.py`):
//!
//! - Three axes `[frame, height, width]` with dims `[16, 56, 56]`.
//! - Text tokens advance one shared position on all three axes.
//! - Every image block freezes the frame axis at the position reached by the
//!   preceding text and lays its tokens on a height/width grid centred on zero.
//! - Rotation is applied to adjacent pairs (complex multiplication), not
//!   half-splits.

use crate::error::DitError;

/// Per-token cosine/sine tables, `[seq_len, head_dim / 2]` each.
#[derive(Clone, Debug, PartialEq)]
pub struct RopeTables {
    pub cos: Vec<f32>,
    pub sin: Vec<f32>,
    pub half_dim: usize,
}

impl RopeTables {
    pub fn cos_row(&self, token: usize) -> &[f32] {
        &self.cos[token * self.half_dim..(token + 1) * self.half_dim]
    }

    pub fn sin_row(&self, token: usize) -> &[f32] {
        &self.sin[token * self.half_dim..(token + 1) * self.half_dim]
    }
}

/// Builds the RoPE tables for the joint sequence.
///
/// `image_pad_mask` is the **expanded** mask (`true` at every image token) and
/// `img_shapes` lists condition images first and the target image last.
pub fn build_rope_tables(
    img_shapes: &[(usize, usize, usize)],
    image_pad_mask: &[bool],
    axes_dims: [usize; 3],
    theta: f32,
) -> Result<RopeTables, DitError> {
    let total_len = image_pad_mask.len();
    if total_len == 0 {
        return Err(DitError::InvalidRopeShape(
            "joint sequence must not be empty".to_string(),
        ));
    }
    if !theta.is_finite() || theta <= 0.0 {
        return Err(DitError::InvalidRopeShape(format!(
            "theta must be finite and positive (got {theta})"
        )));
    }

    let mut freqs: Vec<Vec<f32>> = Vec::with_capacity(3);
    for &ax_dim in &axes_dims {
        if ax_dim == 0 || !ax_dim.is_multiple_of(2) {
            return Err(DitError::InvalidRopeShape(format!(
                "axis dim {ax_dim} must be even and non-zero"
            )));
        }
        let half = ax_dim / 2;
        let mut axis_freq = Vec::with_capacity(half);
        for k in 0..half {
            let exponent = (2 * k) as f32 / ax_dim as f32;
            axis_freq.push(1.0f32 / theta.powf(exponent));
        }
        freqs.push(axis_freq);
    }
    let half_dim: usize = axes_dims.iter().map(|&d| d / 2).sum();

    let mut frame_index: Vec<i64> = Vec::with_capacity(total_len);
    let mut image_height_index: Vec<i64> = Vec::new();
    let mut image_width_index: Vec<i64> = Vec::new();

    let mut cursor = 0usize;
    let mut position: i64 = 0;

    for &(_, height, width) in img_shapes {
        let block_start = image_pad_mask[cursor..]
            .iter()
            .position(|&is_image| is_image)
            .map(|offset| cursor + offset)
            .ok_or_else(|| {
                DitError::InvalidRopeShape(format!(
                    "img_shapes expects an image block at or after token {cursor}, \
                     but image_pad_mask has no image token left"
                ))
            })?;

        let text_len = block_start - cursor;
        frame_index.extend((0..text_len).map(|i| position + i as i64));
        position += text_len as i64;

        let block_tokens = height * width;
        cursor = block_start + block_tokens;
        if cursor > total_len {
            return Err(DitError::InvalidRopeShape(format!(
                "image block ({height}x{width}) runs past the end of the joint sequence"
            )));
        }
        frame_index.extend(std::iter::repeat_n(position, block_tokens));
        position += height.max(width) as i64;

        let height_start = -((height - height / 2) as i64);
        for h in height_start..(height / 2) as i64 {
            image_height_index.extend(std::iter::repeat_n(h, width));
        }
        let width_start = -((width - width / 2) as i64);
        for _ in 0..height {
            for w in width_start..(width / 2) as i64 {
                image_width_index.push(w);
            }
        }
    }

    if cursor < total_len {
        frame_index.extend((0..(total_len - cursor)).map(|i| position + i as i64));
    }
    if frame_index.len() != total_len {
        return Err(DitError::InvalidRopeShape(format!(
            "img_shapes describe {} tokens but the joint sequence has {total_len}",
            frame_index.len()
        )));
    }

    let image_count = image_pad_mask.iter().filter(|&&is_image| is_image).count();
    if image_height_index.len() != image_count || image_width_index.len() != image_count {
        return Err(DitError::InvalidRopeShape(format!(
            "img_shapes describe {} image tokens but the mask marks {image_count}",
            image_height_index.len()
        )));
    }

    let mut height_index = frame_index.clone();
    let mut width_index = frame_index.clone();
    let mut image_cursor = 0usize;
    for (pos, &is_image) in image_pad_mask.iter().enumerate() {
        if is_image {
            height_index[pos] = image_height_index[image_cursor];
            width_index[pos] = image_width_index[image_cursor];
            image_cursor += 1;
        }
    }

    let mut cos = Vec::with_capacity(total_len * half_dim);
    let mut sin = Vec::with_capacity(total_len * half_dim);
    for token in 0..total_len {
        let indices = [frame_index[token], height_index[token], width_index[token]];
        for axis in 0..3 {
            let index = indices[axis] as f32;
            for &freq in &freqs[axis] {
                let angle = index * freq;
                cos.push(angle.cos());
                sin.push(angle.sin());
            }
        }
    }

    Ok(RopeTables { cos, sin, half_dim })
}

/// Applies adjacent-pair rotation to one head: `(x0, x1) -> (x0 c - x1 s, x0 s + x1 c)`.
pub fn apply_rope_pairs(head: &mut [f32], cos: &[f32], sin: &[f32]) {
    debug_assert_eq!(head.len(), cos.len() * 2);
    debug_assert_eq!(cos.len(), sin.len());
    for k in 0..cos.len() {
        let (c, s) = (cos[k], sin[k]);
        let x0 = head[2 * k];
        let x1 = head[2 * k + 1];
        head[2 * k] = x0 * c - x1 * s;
        head[2 * k + 1] = x0 * s + x1 * c;
    }
}
