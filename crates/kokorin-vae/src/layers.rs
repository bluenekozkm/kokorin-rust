use crate::error::VaeError;
use crate::ops::{silu_inplace, Conv2d, RmsNorm};
use crate::weights::VaeWeights;
use rayon::prelude::*;

/// Spatial nearest 2x upsampler: expands each pixel `(r, c)` to a 2x2 block.
///
/// Output resolution is `(2 * height, 2 * width)`.
pub fn nearest_2x_upsample(
    input: &[f32],
    channels: usize,
    height: usize,
    width: usize,
) -> Vec<f32> {
    let in_hw = height * width;
    let out_h = height * 2;
    let out_w = width * 2;
    let out_hw = out_h * out_w;
    let mut out = vec![0.0f32; channels * out_hw];

    out.par_chunks_exact_mut(out_hw)
        .enumerate()
        .for_each(|(c, out_ch)| {
            let in_ch = &input[c * in_hw..(c + 1) * in_hw];
            for r in 0..height {
                let in_row = &in_ch[r * width..(r + 1) * width];
                let (out_row0, out_row1) =
                    out_ch[(2 * r) * out_w..(2 * r + 2) * out_w].split_at_mut(out_w);

                for col in 0..width {
                    let val = in_row[col];
                    out_row0[2 * col] = val;
                    out_row0[2 * col + 1] = val;
                    out_row1[2 * col] = val;
                    out_row1[2 * col + 1] = val;
                }
            }
        });

    out
}

/// Residual block for Qwen-Image-2.1 VAE (`QwenImage21ResidualBlock`).
///
/// Architecture:
/// `norm1 -> silu -> conv1 (3x3 pad 1) -> norm2 -> silu -> conv2 (3x3 pad 1)`
/// Shortcut:
/// `conv_shortcut` (1x1 pad 0) if `in_channels != out_channels`, else identity.
/// `out = main + shortcut`.
#[derive(Clone, Debug, PartialEq)]
pub struct ResidualBlock {
    pub in_channels: usize,
    pub out_channels: usize,
    pub norm1: RmsNorm,
    pub conv1: Conv2d,
    pub norm2: RmsNorm,
    pub conv2: Conv2d,
    pub conv_shortcut: Option<Conv2d>,
}

impl ResidualBlock {
    /// Creates a `ResidualBlock` directly from its submodules.
    pub fn new(
        in_channels: usize,
        out_channels: usize,
        norm1: RmsNorm,
        conv1: Conv2d,
        norm2: RmsNorm,
        conv2: Conv2d,
        conv_shortcut: Option<Conv2d>,
    ) -> Self {
        Self {
            in_channels,
            out_channels,
            norm1,
            conv1,
            norm2,
            conv2,
            conv_shortcut,
        }
    }

    /// Automatically infers input and output channel dimensions from weight shapes.
    pub fn from_weights_auto(weights: &VaeWeights, prefix: &str) -> Result<Self, VaeError> {
        let conv1_w = weights.get(&format!("{prefix}.conv1.weight"))?;
        let in_channels = conv1_w
            .shape
            .get(1)
            .copied()
            .unwrap_or(conv1_w.data.len() / 9);
        let out_channels = conv1_w.shape.first().copied().unwrap_or(in_channels);
        Self::from_weights(weights, prefix, in_channels, out_channels)
    }

    /// Loads a `ResidualBlock` from a `VaeWeights` repository using the given prefix.
    ///
    /// For example `prefix = "decoder.mid_block.resnets.0"`.
    pub fn from_weights(
        weights: &VaeWeights,
        prefix: &str,
        in_channels: usize,
        out_channels: usize,
    ) -> Result<Self, VaeError> {
        let norm1_t = weights.get(&format!("{prefix}.norm1.gamma"))?;
        let norm1 = RmsNorm::new(norm1_t.data.clone());

        let conv1_w = weights.get(&format!("{prefix}.conv1.weight"))?;
        let conv1_b = weights.get(&format!("{prefix}.conv1.bias"))?;
        let conv1 = Conv2d::new(
            in_channels,
            out_channels,
            (3, 3),
            (1, 1),
            (1, 1),
            conv1_w.data.clone(),
            Some(conv1_b.data.clone()),
        )?;

        let norm2_t = weights.get(&format!("{prefix}.norm2.gamma"))?;
        let norm2 = RmsNorm::new(norm2_t.data.clone());

        let conv2_w = weights.get(&format!("{prefix}.conv2.weight"))?;
        let conv2_b = weights.get(&format!("{prefix}.conv2.bias"))?;
        let conv2 = Conv2d::new(
            out_channels,
            out_channels,
            (3, 3),
            (1, 1),
            (1, 1),
            conv2_w.data.clone(),
            Some(conv2_b.data.clone()),
        )?;

        let conv_shortcut = if in_channels != out_channels {
            let sc_w = weights.get(&format!("{prefix}.conv_shortcut.weight"))?;
            let sc_b = weights.get(&format!("{prefix}.conv_shortcut.bias"))?;
            Some(Conv2d::new(
                in_channels,
                out_channels,
                (1, 1),
                (1, 1),
                (0, 0),
                sc_w.data.clone(),
                Some(sc_b.data.clone()),
            )?)
        } else {
            None
        };

        Ok(Self {
            in_channels,
            out_channels,
            norm1,
            conv1,
            norm2,
            conv2,
            conv_shortcut,
        })
    }

    /// Forward pass through the residual block.
    pub fn forward(
        &self,
        input: &[f32],
        height: usize,
        width: usize,
    ) -> Result<Vec<f32>, VaeError> {
        // Shortcut
        let shortcut = if let Some(sc) = &self.conv_shortcut {
            sc.forward(input, height, width)?
        } else {
            input.to_vec()
        };

        // Main path: norm1 -> silu -> conv1
        let mut x = self.norm1.forward(input, height, width)?;
        silu_inplace(&mut x);
        x = self.conv1.forward(&x, height, width)?;

        // norm2 -> silu -> conv2
        self.norm2.forward_inplace(&mut x, height, width)?;
        silu_inplace(&mut x);
        x = self.conv2.forward(&x, height, width)?;

        // Residual addition: out = x + shortcut
        if x.len() != shortcut.len() {
            return Err(VaeError::InvalidShape {
                key: "residual_shortcut_mismatch".to_string(),
                expected: format!("{} elements", x.len()),
                actual: format!("{} elements", shortcut.len()),
            });
        }

        x.par_chunks_mut(1024)
            .zip(shortcut.par_chunks(1024))
            .for_each(|(x_chunk, sc_chunk)| {
                for (a, b) in x_chunk.iter_mut().zip(sc_chunk.iter()) {
                    *a += *b;
                }
            });

        Ok(x)
    }
}

/// Single-head spatial self-attention block (`QwenImage21AttentionBlock`).
///
/// Architecture:
/// `norm -> to_qkv (1x1 conv) -> spatial self-attention -> proj (1x1 conv)`
/// `out = x + proj`.
#[derive(Clone, Debug, PartialEq)]
pub struct AttentionBlock {
    pub dim: usize,
    pub norm: RmsNorm,
    pub to_qkv: Conv2d,
    pub proj: Conv2d,
}

impl AttentionBlock {
    /// Creates an `AttentionBlock` directly from its submodules.
    pub fn new(dim: usize, norm: RmsNorm, to_qkv: Conv2d, proj: Conv2d) -> Self {
        Self {
            dim,
            norm,
            to_qkv,
            proj,
        }
    }

    /// Automatically infers hidden dim from the norm gamma shape.
    pub fn from_weights_auto(weights: &VaeWeights, prefix: &str) -> Result<Self, VaeError> {
        let norm_t = weights.get(&format!("{prefix}.norm.gamma"))?;
        let dim = norm_t.shape.first().copied().unwrap_or(norm_t.data.len());
        Self::from_weights(weights, prefix, dim)
    }

    /// Loads an `AttentionBlock` from a `VaeWeights` repository using the given prefix.
    ///
    /// For example `prefix = "decoder.mid_block.attentions.0"`.
    pub fn from_weights(weights: &VaeWeights, prefix: &str, dim: usize) -> Result<Self, VaeError> {
        let norm_t = weights.get(&format!("{prefix}.norm.gamma"))?;
        let norm = RmsNorm::new(norm_t.data.clone());

        let to_qkv_w = weights.get(&format!("{prefix}.to_qkv.weight"))?;
        let to_qkv_b = weights.get(&format!("{prefix}.to_qkv.bias"))?;
        let to_qkv = Conv2d::new(
            dim,
            dim * 3,
            (1, 1),
            (1, 1),
            (0, 0),
            to_qkv_w.data.clone(),
            Some(to_qkv_b.data.clone()),
        )?;

        let proj_w = weights.get(&format!("{prefix}.proj.weight"))?;
        let proj_b = weights.get(&format!("{prefix}.proj.bias"))?;
        let proj = Conv2d::new(
            dim,
            dim,
            (1, 1),
            (1, 1),
            (0, 0),
            proj_w.data.clone(),
            Some(proj_b.data.clone()),
        )?;

        Ok(Self {
            dim,
            norm,
            to_qkv,
            proj,
        })
    }

    /// Forward pass through the attention block.
    pub fn forward(
        &self,
        input: &[f32],
        height: usize,
        width: usize,
    ) -> Result<Vec<f32>, VaeError> {
        let n = height * width;
        let dim = self.dim;

        // 1. RMSNorm
        let normed = self.norm.forward(input, height, width)?;

        // 2. to_qkv (1x1 Conv: dim -> 3 * dim)
        let qkv = self.to_qkv.forward(&normed, height, width)?;

        // 3. Scaled dot-product self-attention over N tokens
        // qkv has shape [3 * dim, N] in planar layout.
        // Channel offsets:
        // q: 0..dim
        // k: dim..2*dim
        // v: 2*dim..3*dim
        let scale = 1.0f32 / (dim as f32).sqrt();
        let mut attn_out = vec![0.0f32; dim * n];

        // Process each token i in parallel without allocating the full N x N matrix.
        // Each token only needs a temporary row of N scores.
        let q_offset = 0;
        let k_offset = dim * n;
        let v_offset = 2 * dim * n;

        // Allocate per-token computation in parallel chunks
        let token_indices: Vec<usize> = (0..n).collect();
        let computed_rows: Vec<Vec<f32>> = token_indices
            .par_iter()
            .map(|&i| {
                let mut scores = vec![0.0f32; n];
                let mut max_score = f32::NEG_INFINITY;

                for j in 0..n {
                    let mut dot = 0.0f32;
                    for c in 0..dim {
                        let q_val = qkv[q_offset + c * n + i];
                        let k_val = qkv[k_offset + c * n + j];
                        dot += q_val * k_val;
                    }
                    let s = dot * scale;
                    scores[j] = s;
                    if s > max_score {
                        max_score = s;
                    }
                }

                // Softmax
                let mut sum_exp = 0.0f32;
                for s in scores.iter_mut() {
                    let exp_val = (*s - max_score).exp();
                    *s = exp_val;
                    sum_exp += exp_val;
                }
                let inv_sum = 1.0f32 / sum_exp.max(1e-12);
                for s in scores.iter_mut() {
                    *s *= inv_sum;
                }

                // Weighted sum of V
                let mut token_out = vec![0.0f32; dim];
                for (j, &weight) in scores.iter().enumerate() {
                    if weight == 0.0f32 {
                        continue;
                    }
                    for c in 0..dim {
                        token_out[c] += weight * qkv[v_offset + c * n + j];
                    }
                }

                token_out
            })
            .collect();

        // Scatter computed token rows into planar attn_out [dim, n]
        for (i, token_out) in computed_rows.into_iter().enumerate() {
            for c in 0..dim {
                attn_out[c * n + i] = token_out[c];
            }
        }

        // 4. Output projection (1x1 Conv: dim -> dim)
        let mut projected = self.proj.forward(&attn_out, height, width)?;

        // 5. Residual connection: out = x + proj
        projected
            .par_chunks_mut(1024)
            .zip(input.par_chunks(1024))
            .for_each(|(p_chunk, in_chunk)| {
                for (a, b) in p_chunk.iter_mut().zip(in_chunk.iter()) {
                    *a += *b;
                }
            });

        Ok(projected)
    }
}

/// Upsampling resampling layer (`QwenImage21Resample` in `upsample2d`/`upsample3d` mode).
///
/// Applies spatial nearest 2x upsampling followed by a 3x3 convolution with padding 1.
#[derive(Clone, Debug, PartialEq)]
pub struct Resample {
    pub in_channels: usize,
    pub out_channels: usize,
    pub conv: Conv2d,
}

impl Resample {
    /// Creates a `Resample` layer directly with the given 3x3 convolution.
    pub fn new(in_channels: usize, out_channels: usize, conv: Conv2d) -> Self {
        Self {
            in_channels,
            out_channels,
            conv,
        }
    }

    /// Automatically infers input and output channel dimensions from weight shapes.
    pub fn from_weights_auto(weights: &VaeWeights, prefix: &str) -> Result<Self, VaeError> {
        let conv_w = weights.get(&format!("{prefix}.resample.1.weight"))?;
        let in_channels = conv_w
            .shape
            .get(1)
            .copied()
            .unwrap_or(conv_w.data.len() / 9);
        let out_channels = conv_w.shape.first().copied().unwrap_or(in_channels);
        Self::from_weights(weights, prefix, in_channels, out_channels)
    }

    /// Loads a `Resample` layer from a `VaeWeights` repository using the given prefix.
    ///
    /// For example `prefix = "decoder.up_blocks.0.upsampler"`.
    pub fn from_weights(
        weights: &VaeWeights,
        prefix: &str,
        in_channels: usize,
        out_channels: usize,
    ) -> Result<Self, VaeError> {
        let conv_w = weights.get(&format!("{prefix}.resample.1.weight"))?;
        let conv_b = weights.get(&format!("{prefix}.resample.1.bias"))?;
        let conv = Conv2d::new(
            in_channels,
            out_channels,
            (3, 3),
            (1, 1),
            (1, 1),
            conv_w.data.clone(),
            Some(conv_b.data.clone()),
        )?;
        Ok(Self {
            in_channels,
            out_channels,
            conv,
        })
    }

    /// Forward pass: spatial nearest 2x upsample -> 3x3 conv.
    pub fn forward(
        &self,
        input: &[f32],
        height: usize,
        width: usize,
    ) -> Result<Vec<f32>, VaeError> {
        let expected_len = self.in_channels * height * width;
        if input.len() != expected_len {
            return Err(VaeError::InvalidShape {
                key: "resample_input".to_string(),
                expected: format!("{} elements", expected_len),
                actual: format!("{} elements", input.len()),
            });
        }
        let up = nearest_2x_upsample(input, self.in_channels, height, width);
        self.conv.forward(&up, height * 2, width * 2)
    }
}

/// Duplicate-and-gather 3D upsampler (`QwenImage21DupUp3D` / `avg_shortcut`).
///
/// Pure spatial nearest 2x duplicate with channel reorganization for single frame inference
/// (`factor_s = 2`, `factor_t = 1` or `2` with `first_chunk = true`).
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct DupUp3D {
    pub in_channels: usize,
    pub out_channels: usize,
    pub factor_t: usize,
    pub factor_s: usize,
    pub repeats: usize,
}

impl DupUp3D {
    /// Creates a new `DupUp3D` shortcut operator.
    pub fn new(
        in_channels: usize,
        out_channels: usize,
        factor_t: usize,
        factor_s: usize,
    ) -> Result<Self, VaeError> {
        if in_channels == 0 || out_channels == 0 || factor_t == 0 || factor_s == 0 {
            return Err(VaeError::BandedDecodeError(
                "DupUp3D dimensions and factors must be non-zero".to_string(),
            ));
        }
        let factor = factor_t * factor_s * factor_s;
        if !(out_channels * factor).is_multiple_of(in_channels) {
            return Err(VaeError::BandedDecodeError(format!(
                "DupUp3D: out_channels ({out_channels}) * factor ({factor}) must be divisible by in_channels ({in_channels})"
            )));
        }
        let repeats = (out_channels * factor) / in_channels;
        Ok(Self {
            in_channels,
            out_channels,
            factor_t,
            factor_s,
            repeats,
        })
    }

    /// Forward pass for single frame inference (`T=1, first_chunk=true`).
    ///
    /// Bitwise parity with Diffusers `QwenImage21DupUp3D.forward(x, first_chunk=True)`.
    pub fn forward(
        &self,
        input: &[f32],
        height: usize,
        width: usize,
    ) -> Result<Vec<f32>, VaeError> {
        let in_hw = height * width;
        let expected_len = self.in_channels * in_hw;
        if input.len() != expected_len {
            return Err(VaeError::InvalidShape {
                key: "dup_up_3d_input".to_string(),
                expected: format!("{} elements", expected_len),
                actual: format!("{} elements", input.len()),
            });
        }

        let fs = self.factor_s;
        let ft = self.factor_t;
        let repeats = self.repeats;
        let ft_idx = ft.saturating_sub(1); // first_chunk=true takes the last temporal slice

        let out_h = height * fs;
        let out_w = width * fs;
        let out_hw = out_h * out_w;
        let mut output = vec![0.0f32; self.out_channels * out_hw];

        output
            .par_chunks_exact_mut(out_hw)
            .enumerate()
            .for_each(|(oc, out_ch)| {
                for r_out in 0..out_h {
                    let r_in = r_out / fs;
                    let fs_r = r_out % fs;
                    let in_row_offset = r_in * width;
                    let out_row_offset = r_out * out_w;

                    for c_out in 0..out_w {
                        let c_in = c_out / fs;
                        let fs_c = c_out % fs;

                        let rep_idx = ((oc * ft + ft_idx) * fs + fs_r) * fs + fs_c;
                        let ic = rep_idx / repeats;

                        out_ch[out_row_offset + c_out] = input[ic * in_hw + in_row_offset + c_in];
                    }
                }
            });

        Ok(output)
    }
}

/// Downsampling resampling layer (`QwenImage21Resample` in `downsample2d`/`downsample3d` mode).
///
/// Applies zero-padding `(right=1, bottom=1)` followed by a 3x3 convolution with stride 2 and padding 0.
#[derive(Clone, Debug, PartialEq)]
pub struct DownsampleResample {
    pub channels: usize,
    pub conv: Conv2d,
}

impl DownsampleResample {
    /// Creates a `DownsampleResample` layer directly with the given convolution.
    pub fn new(channels: usize, conv: Conv2d) -> Self {
        Self { channels, conv }
    }

    /// Automatically infers channels and loads from weights.
    pub fn from_weights_auto(weights: &VaeWeights, prefix: &str) -> Result<Self, VaeError> {
        let conv_w = weights.get(&format!("{prefix}.resample.1.weight"))?;
        let conv_b = weights.get(&format!("{prefix}.resample.1.bias"))?;
        let channels = conv_w
            .shape
            .first()
            .copied()
            .unwrap_or(conv_w.data.len() / 9);
        let conv = Conv2d::new(
            channels,
            channels,
            (3, 3),
            (2, 2),
            (0, 0),
            conv_w.data.clone(),
            Some(conv_b.data.clone()),
        )?;
        Ok(Self { channels, conv })
    }

    /// Forward pass: ZeroPad2d(0, 1, 0, 1) -> Conv2d(stride 2, pad 0).
    pub fn forward(
        &self,
        input: &[f32],
        height: usize,
        width: usize,
    ) -> Result<Vec<f32>, VaeError> {
        let expected_len = self.channels * height * width;
        if input.len() != expected_len {
            return Err(VaeError::InvalidShape {
                key: "downsample_resample_input".to_string(),
                expected: format!("{} elements", expected_len),
                actual: format!("{} elements", input.len()),
            });
        }

        let pad_h = height + 1;
        let pad_w = width + 1;
        let mut padded = vec![0.0f32; self.channels * pad_h * pad_w];

        padded
            .par_chunks_exact_mut(pad_h * pad_w)
            .enumerate()
            .for_each(|(c, pad_ch)| {
                let in_ch = &input[c * height * width..(c + 1) * height * width];
                for r in 0..height {
                    let in_row = &in_ch[r * width..(r + 1) * width];
                    let pad_row = &mut pad_ch[r * pad_w..r * pad_w + width];
                    pad_row.copy_from_slice(in_row);
                }
            });

        self.conv.forward(&padded, pad_h, pad_w)
    }
}

/// Spatial average 2x downsampler with channel reorganization for single frame inference
/// (`factor_s = 2`, `factor_t = 1` or `2`).
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct AvgDown3D {
    pub in_channels: usize,
    pub out_channels: usize,
    pub factor_t: usize,
    pub factor_s: usize,
    pub group_size: usize,
}

impl AvgDown3D {
    /// Creates a new `AvgDown3D` shortcut operator.
    pub fn new(
        in_channels: usize,
        out_channels: usize,
        factor_t: usize,
        factor_s: usize,
    ) -> Result<Self, VaeError> {
        if in_channels == 0 || out_channels == 0 || factor_t == 0 || factor_s == 0 {
            return Err(VaeError::BandedDecodeError(
                "AvgDown3D dimensions and factors must be non-zero".to_string(),
            ));
        }
        let factor = factor_t * factor_s * factor_s;
        if !(in_channels * factor).is_multiple_of(out_channels) {
            return Err(VaeError::BandedDecodeError(format!(
                "AvgDown3D: in_channels ({in_channels}) * factor ({factor}) must be divisible by out_channels ({out_channels})"
            )));
        }
        let group_size = (in_channels * factor) / out_channels;
        Ok(Self {
            in_channels,
            out_channels,
            factor_t,
            factor_s,
            group_size,
        })
    }

    /// Forward pass for single frame inference (`T=1`).
    ///
    /// Bitwise parity with Diffusers `QwenImage21AvgDown3D.forward(x)`.
    pub fn forward(
        &self,
        input: &[f32],
        height: usize,
        width: usize,
    ) -> Result<Vec<f32>, VaeError> {
        let in_hw = height * width;
        let expected_len = self.in_channels * in_hw;
        if input.len() != expected_len {
            return Err(VaeError::InvalidShape {
                key: "avg_down_3d_input".to_string(),
                expected: format!("{} elements", expected_len),
                actual: format!("{} elements", input.len()),
            });
        }
        if !height.is_multiple_of(self.factor_s) || !width.is_multiple_of(self.factor_s) {
            return Err(VaeError::InvalidLatentDimensions {
                height: height as u32,
                width: width as u32,
            });
        }

        // Identity shortcut (factor_t = factor_s = 1, one channel per group):
        // the oracle view/mean collapses to an exact channel-wise copy. This
        // is the variant used by the final `ResidualDownBlock`, which has no
        // downsampler.
        if self.factor_t == 1 && self.factor_s == 1 && self.group_size == 1 {
            return Ok(input.to_vec());
        }
        if self.factor_s != 2 {
            return Err(VaeError::BandedDecodeError(format!(
                "AvgDown3D::forward supports factor_s = 2 or the identity (factor_s = 1, group_size = 1); got factor_t = {}, factor_s = {}",
                self.factor_t, self.factor_s
            )));
        }

        let fs = self.factor_s;
        let ft = self.factor_t;
        let group_size = self.group_size;
        let inv_group_size = 1.0f32 / group_size as f32;

        let out_h = height / fs;
        let out_w = width / fs;
        let out_hw = out_h * out_w;
        let mut output = vec![0.0f32; self.out_channels * out_hw];

        output
            .par_chunks_exact_mut(out_hw)
            .enumerate()
            .for_each(|(oc, out_ch)| {
                for r_out in 0..out_h {
                    let out_row_offset = r_out * out_w;
                    for c_out in 0..out_w {
                        let mut sum = 0.0f32;
                        for g in 0..group_size {
                            let k = oc * group_size + g;
                            if ft == 1 {
                                let ic = k / 4;
                                let rem = k % 4;
                                let fs_r = rem / 2;
                                let fs_c = rem % 2;
                                let r_in = r_out * 2 + fs_r;
                                let c_in = c_out * 2 + fs_c;
                                sum += input[ic * in_hw + r_in * width + c_in];
                            } else {
                                // ft == 2: pad_front=1, so t_idx=0 is 0.0, t_idx=1 is actual frame
                                let ic = k / 8;
                                let rem = k % 8;
                                let t_idx = rem / 4;
                                if t_idx == 1 {
                                    let rem_s = rem % 4;
                                    let fs_r = rem_s / 2;
                                    let fs_c = rem_s % 2;
                                    let r_in = r_out * 2 + fs_r;
                                    let c_in = c_out * 2 + fs_c;
                                    sum += input[ic * in_hw + r_in * width + c_in];
                                }
                            }
                        }
                        out_ch[out_row_offset + c_out] = sum * inv_group_size;
                    }
                }
            });

        Ok(output)
    }
}
