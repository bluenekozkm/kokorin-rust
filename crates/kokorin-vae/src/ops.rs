use crate::error::VaeError;
use rayon::prelude::*;

/// SiLU activation function: `x / (1.0 + exp(-x))`.
#[inline]
pub fn silu(x: f32) -> f32 {
    x / (1.0 + (-x).exp())
}

/// Applies SiLU activation in-place to all elements in `data`.
pub fn silu_inplace(data: &mut [f32]) {
    data.par_chunks_mut(1024).for_each(|chunk| {
        for v in chunk.iter_mut() {
            *v = silu(*v);
        }
    });
}

/// Channel-wise RMS normalization (`QwenImage21RMS_norm`).
///
/// Formula: `x * gamma / sqrt(mean(x^2) + eps) + bias` across channels for each spatial position.
#[derive(Clone, Debug, PartialEq)]
pub struct RmsNorm {
    pub channels: usize,
    pub gamma: Vec<f32>,
    pub bias: Option<Vec<f32>>,
    pub eps: f32,
}

impl RmsNorm {
    /// Creates a new `RmsNorm` layer with `eps = 1e-6` and no bias.
    pub fn new(gamma: Vec<f32>) -> Self {
        let channels = gamma.len();
        Self {
            channels,
            gamma,
            bias: None,
            eps: 1e-6,
        }
    }

    /// Creates a new `RmsNorm` with a custom epsilon.
    pub fn new_with_eps(gamma: Vec<f32>, eps: f32) -> Self {
        let channels = gamma.len();
        Self {
            channels,
            gamma,
            bias: None,
            eps,
        }
    }

    /// Sets an optional additive bias vector.
    pub fn with_bias(mut self, bias: Vec<f32>) -> Self {
        assert_eq!(
            bias.len(),
            self.channels,
            "bias length must match channel count"
        );
        self.bias = Some(bias);
        self
    }

    /// Applies RMS normalization in-place on planar multi-channel tensor `[channels, height, width]`.
    pub fn forward_inplace(
        &self,
        data: &mut [f32],
        height: usize,
        width: usize,
    ) -> Result<(), VaeError> {
        let hw = height * width;
        let expected_len = self.channels * hw;
        if data.len() != expected_len {
            return Err(VaeError::InvalidShape {
                key: "rms_norm_input".to_string(),
                expected: format!("{} elements", expected_len),
                actual: format!("{} elements", data.len()),
            });
        }
        if hw == 0 || self.channels == 0 {
            return Ok(());
        }

        let channels = self.channels;
        let eps = self.eps;
        let gamma = &self.gamma;
        let bias = self.bias.as_deref();
        let inv_c = 1.0f32 / (channels as f32);

        // Precompute RMS scaling factor for each spatial pixel p in parallel
        let mut inv_rms = vec![0.0f32; hw];
        inv_rms
            .par_chunks_mut(1024)
            .enumerate()
            .for_each(|(chunk_idx, chunk)| {
                let offset = chunk_idx * 1024;
                for (i, inv_r) in chunk.iter_mut().enumerate() {
                    let p = offset + i;
                    let mut sum_sq = 0.0f32;
                    for c in 0..channels {
                        let v = data[c * hw + p];
                        sum_sq += v * v;
                    }
                    let mean_sq = sum_sq * inv_c;
                    *inv_r = 1.0f32 / (mean_sq + eps).sqrt();
                }
            });

        // Parallelize output channels: update data directly in place
        data.par_chunks_exact_mut(hw)
            .enumerate()
            .for_each(|(c, ch_slice)| {
                let g = gamma[c];
                let b = bias.map(|b_vec| b_vec[c]).unwrap_or(0.0f32);
                for p in 0..hw {
                    ch_slice[p] = ch_slice[p] * inv_rms[p] * g + b;
                }
            });

        Ok(())
    }

    /// Evaluates RMS norm from `src` into `dst`.
    pub fn forward_into(
        &self,
        src: &[f32],
        dst: &mut [f32],
        height: usize,
        width: usize,
    ) -> Result<(), VaeError> {
        let hw = height * width;
        let expected_len = self.channels * hw;
        if src.len() != expected_len || dst.len() != expected_len {
            return Err(VaeError::InvalidShape {
                key: "rms_norm_io".to_string(),
                expected: format!("{} elements", expected_len),
                actual: format!("src: {}, dst: {}", src.len(), dst.len()),
            });
        }
        if hw == 0 || self.channels == 0 {
            return Ok(());
        }

        let channels = self.channels;
        let eps = self.eps;
        let gamma = &self.gamma;
        let bias = self.bias.as_deref();
        let inv_c = 1.0f32 / (channels as f32);

        // Precompute RMS scaling factor for each spatial pixel p in parallel
        let mut inv_rms = vec![0.0f32; hw];
        inv_rms
            .par_chunks_mut(1024)
            .enumerate()
            .for_each(|(chunk_idx, chunk)| {
                let offset = chunk_idx * 1024;
                for (i, inv_r) in chunk.iter_mut().enumerate() {
                    let p = offset + i;
                    let mut sum_sq = 0.0f32;
                    for c in 0..channels {
                        let v = src[c * hw + p];
                        sum_sq += v * v;
                    }
                    let mean_sq = sum_sq * inv_c;
                    *inv_r = 1.0f32 / (mean_sq + eps).sqrt();
                }
            });

        // Parallelize output channels: each channel oc writes to dst[oc * hw .. (oc + 1) * hw]
        dst.par_chunks_exact_mut(hw)
            .enumerate()
            .for_each(|(c, out_ch)| {
                let g = gamma[c];
                let b = bias.map(|b_vec| b_vec[c]).unwrap_or(0.0f32);
                let src_ch = &src[c * hw..(c + 1) * hw];
                for p in 0..hw {
                    out_ch[p] = src_ch[p] * inv_rms[p] * g + b;
                }
            });

        Ok(())
    }

    /// Evaluates RMS norm and returns a new `Vec<f32>`.
    pub fn forward(
        &self,
        input: &[f32],
        height: usize,
        width: usize,
    ) -> Result<Vec<f32>, VaeError> {
        let mut out = vec![0.0f32; self.channels * height * width];
        self.forward_into(input, &mut out, height, width)?;
        Ok(out)
    }
}

/// 2D Convolution layer (`Conv2d`).
///
/// Supports standard NCHW planar layout `[channels, height, width]` with:
/// - Fast path for 1x1 conv (stride 1, padding 0) with Rayon multithreading.
/// - Fast path for 3x3 conv (stride 1, padding 1) with Rayon multithreading.
/// - General fallback for arbitrary kernel sizes, strides, and paddings.
#[derive(Clone, Debug, PartialEq)]
pub struct Conv2d {
    pub in_channels: usize,
    pub out_channels: usize,
    pub kernel_size: (usize, usize),
    pub stride: (usize, usize),
    pub padding: (usize, usize),
    pub weight: Vec<f32>,
    pub bias: Option<Vec<f32>>,
}

impl Conv2d {
    /// Creates a new `Conv2d` layer.
    pub fn new(
        in_channels: usize,
        out_channels: usize,
        kernel_size: (usize, usize),
        stride: (usize, usize),
        padding: (usize, usize),
        weight: Vec<f32>,
        bias: Option<Vec<f32>>,
    ) -> Result<Self, VaeError> {
        let expected_weight_len = in_channels * out_channels * kernel_size.0 * kernel_size.1;
        if weight.len() != expected_weight_len {
            return Err(VaeError::InvalidShape {
                key: "conv2d_weight".to_string(),
                expected: format!("{} elements", expected_weight_len),
                actual: format!("{} elements", weight.len()),
            });
        }
        if let Some(b) = &bias {
            if b.len() != out_channels {
                return Err(VaeError::InvalidShape {
                    key: "conv2d_bias".to_string(),
                    expected: format!("{} elements", out_channels),
                    actual: format!("{} elements", b.len()),
                });
            }
        }
        Ok(Self {
            in_channels,
            out_channels,
            kernel_size,
            stride,
            padding,
            weight,
            bias,
        })
    }

    /// Output height given an input height.
    pub fn output_height(&self, in_height: usize) -> usize {
        if in_height == 0 || in_height + 2 * self.padding.0 < self.kernel_size.0 {
            return 0;
        }
        (in_height + 2 * self.padding.0 - self.kernel_size.0) / self.stride.0 + 1
    }

    /// Output width given an input width.
    pub fn output_width(&self, in_width: usize) -> usize {
        if in_width == 0 || in_width + 2 * self.padding.1 < self.kernel_size.1 {
            return 0;
        }
        (in_width + 2 * self.padding.1 - self.kernel_size.1) / self.stride.1 + 1
    }

    /// Evaluates 2D convolution over planar multi-channel tensor `[in_channels, in_height, in_width]`.
    pub fn forward(
        &self,
        input: &[f32],
        in_height: usize,
        in_width: usize,
    ) -> Result<Vec<f32>, VaeError> {
        if in_height == 0 || in_width == 0 || self.out_channels == 0 {
            return Err(VaeError::InvalidShape {
                key: "conv2d_input".to_string(),
                expected: "non-zero dimensions".to_string(),
                actual: format!(
                    "in_height: {in_height}, in_width: {in_width}, out_channels: {}",
                    self.out_channels
                ),
            });
        }

        let in_hw = in_height * in_width;
        let expected_input_len = self.in_channels * in_hw;
        if input.len() != expected_input_len {
            return Err(VaeError::InvalidShape {
                key: "conv2d_input".to_string(),
                expected: format!("{} elements", expected_input_len),
                actual: format!("{} elements", input.len()),
            });
        }

        let out_h = self.output_height(in_height);
        let out_w = self.output_width(in_width);
        let out_hw = out_h * out_w;
        let out_len = self.out_channels * out_hw;
        let mut output = vec![0.0f32; out_len];

        // 1x1 Conv fast path: stride = 1, pad = 0, kh = 1, kw = 1
        if self.kernel_size == (1, 1) && self.stride == (1, 1) && self.padding == (0, 0) {
            self.forward_1x1(input, &mut output, in_hw);
            return Ok(output);
        }

        // 3x3 Conv fast path: stride = 1, pad = 1, kh = 3, kw = 3
        if self.kernel_size == (3, 3) && self.stride == (1, 1) && self.padding == (1, 1) {
            self.forward_3x3_pad1(input, &mut output, in_height, in_width);
            return Ok(output);
        }

        // General convolution fallback
        self.forward_general(input, &mut output, in_height, in_width, out_h, out_w);
        Ok(output)
    }

    /// Fast path for 1x1 convolution with stride 1 and padding 0.
    fn forward_1x1(&self, input: &[f32], output: &mut [f32], hw: usize) {
        let in_channels = self.in_channels;
        let bias = self.bias.as_deref();
        let weight = &self.weight;

        output
            .par_chunks_exact_mut(hw)
            .enumerate()
            .for_each(|(oc, out_ch)| {
                let b = bias.map(|b_vec| b_vec[oc]).unwrap_or(0.0f32);
                out_ch.fill(b);

                let w_row = &weight[oc * in_channels..(oc + 1) * in_channels];
                for (ic, &w) in w_row.iter().enumerate() {
                    if w == 0.0f32 {
                        continue;
                    }
                    let in_ch = &input[ic * hw..(ic + 1) * hw];
                    for i in 0..hw {
                        out_ch[i] += w * in_ch[i];
                    }
                }
            });
    }

    /// Fast path for 3x3 convolution with stride 1 and padding 1.
    fn forward_3x3_pad1(&self, input: &[f32], output: &mut [f32], height: usize, width: usize) {
        let in_channels = self.in_channels;
        let bias = self.bias.as_deref();
        let weight = &self.weight;

        // Parallelize over rows: each row is contiguous in output of length `width`
        output
            .par_chunks_exact_mut(width)
            .enumerate()
            .for_each(|(task_idx, row_slice)| {
                let oc = task_idx / height;
                let oy = task_idx % height;
                let b = bias.map(|b_vec| b_vec[oc]).unwrap_or(0.0f32);
                row_slice.fill(b);

                for ic in 0..in_channels {
                    let w_base = (oc * in_channels + ic) * 9;
                    let in_ch = &input[ic * height * width..(ic + 1) * height * width];

                    for ky in 0..3 {
                        let iy = (oy as isize) - 1 + (ky as isize);
                        if iy < 0 || iy >= height as isize {
                            continue;
                        }
                        let in_row = &in_ch[(iy as usize) * width..(iy as usize + 1) * width];
                        let w0 = weight[w_base + ky * 3];
                        let w1 = weight[w_base + ky * 3 + 1];
                        let w2 = weight[w_base + ky * 3 + 2];

                        // Left boundary
                        if width > 0 {
                            let mut val = w1 * in_row[0];
                            if width > 1 {
                                val += w2 * in_row[1];
                            }
                            row_slice[0] += val;
                        }

                        // Interior elements (SIMD friendly)
                        if width > 2 {
                            for ox in 1..(width - 1) {
                                row_slice[ox] +=
                                    w0 * in_row[ox - 1] + w1 * in_row[ox] + w2 * in_row[ox + 1];
                            }
                        }

                        // Right boundary
                        if width > 1 {
                            let ox = width - 1;
                            row_slice[ox] += w0 * in_row[ox - 1] + w1 * in_row[ox];
                        }
                    }
                }
            });
    }

    /// General 2D convolution for any kernel size, padding, and stride.
    fn forward_general(
        &self,
        input: &[f32],
        output: &mut [f32],
        in_h: usize,
        in_w: usize,
        out_h: usize,
        out_w: usize,
    ) {
        let (kh, kw) = self.kernel_size;
        let (sh, sw) = self.stride;
        let (ph, pw) = self.padding;
        let in_channels = self.in_channels;
        let out_hw = out_h * out_w;
        let in_hw = in_h * in_w;
        let bias = self.bias.as_deref();
        let weight = &self.weight;

        output
            .par_chunks_exact_mut(out_hw)
            .enumerate()
            .for_each(|(oc, out_ch)| {
                let b = bias.map(|b_vec| b_vec[oc]).unwrap_or(0.0f32);
                out_ch.fill(b);

                for ic in 0..in_channels {
                    let w_base = (oc * in_channels + ic) * (kh * kw);
                    let in_ch = &input[ic * in_hw..(ic + 1) * in_hw];

                    for oy in 0..out_h {
                        for ox in 0..out_w {
                            let mut sum = 0.0f32;
                            for ky in 0..kh {
                                let iy = (oy * sh + ky) as isize - (ph as isize);
                                if iy < 0 || iy >= in_h as isize {
                                    continue;
                                }
                                for kx in 0..kw {
                                    let ix = (ox * sw + kx) as isize - (pw as isize);
                                    if ix < 0 || ix >= in_w as isize {
                                        continue;
                                    }
                                    let in_val = in_ch[(iy as usize) * in_w + (ix as usize)];
                                    let w_val = weight[w_base + ky * kw + kx];
                                    sum += in_val * w_val;
                                }
                            }
                            out_ch[oy * out_w + ox] += sum;
                        }
                    }
                }
            });
    }
}
