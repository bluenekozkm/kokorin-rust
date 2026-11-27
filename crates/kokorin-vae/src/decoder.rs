use crate::banded::{compute_band_slices, extract_band_input};
use crate::clamp_pixels;
use crate::error::VaeError;
use crate::latents::{
    denorm_latents, unpack_latents, QWEN_IMAGE_21_LATENTS_MEAN, QWEN_IMAGE_21_LATENTS_STD,
};
use crate::layers::{AttentionBlock, DupUp3D, Resample, ResidualBlock};
use crate::ops::{silu_inplace, Conv2d, RmsNorm};
use crate::weights::VaeWeights;

/// Up-sampling block in Qwen-Image-2.1 VAE decoder.
#[derive(Clone, Debug, PartialEq)]
pub struct UpBlock {
    pub resnets: Vec<ResidualBlock>,
    pub upsampler: Option<Resample>,
    pub avg_shortcut: Option<DupUp3D>,
}

impl UpBlock {
    /// Creates a new `UpBlock`.
    pub fn new(
        resnets: Vec<ResidualBlock>,
        upsampler: Option<Resample>,
        avg_shortcut: Option<DupUp3D>,
    ) -> Self {
        Self {
            resnets,
            upsampler,
            avg_shortcut,
        }
    }
}

/// AutoencoderKLQwenImage21 VAE Decoder graph.
///
/// Features:
/// - Full-frame decode for validation and small frames.
/// - Exact ring-safe banded decode engine: every dispatch is banded/bounded,
///   one bounded dispatch per logical op.
/// - Direct latent unpack -> per-channel denorm -> post-quant -> decode -> [-1.0, 1.0] clamping.
#[derive(Clone, Debug, PartialEq)]
pub struct AutoencoderKLQwenImage21Decoder {
    pub post_quant_conv: Conv2d,
    pub conv_in: Conv2d,
    pub mid_resnets: (ResidualBlock, ResidualBlock),
    pub mid_attention: AttentionBlock,
    pub up_blocks: Vec<UpBlock>,
    pub norm_out: RmsNorm,
    pub conv_out: Conv2d,
    pub latents_mean: Vec<f32>,
    pub latents_std: Vec<f32>,
}

impl AutoencoderKLQwenImage21Decoder {
    /// Builds the full VAE Decoder from loaded `VaeWeights`.
    pub fn from_weights(weights: &VaeWeights) -> Result<Self, VaeError> {
        let post_quant_w = weights.get("post_quant_conv.weight")?;
        let post_quant_b = weights.get("post_quant_conv.bias")?;
        let pq_in = post_quant_w.shape.get(1).copied().unwrap_or(64);
        let pq_out = post_quant_w.shape.first().copied().unwrap_or(64);
        let post_quant_conv = Conv2d::new(
            pq_in,
            pq_out,
            (1, 1),
            (1, 1),
            (0, 0),
            post_quant_w.data.clone(),
            Some(post_quant_b.data.clone()),
        )?;

        let conv_in_w = weights.get("decoder.conv_in.weight")?;
        let conv_in_b = weights.get("decoder.conv_in.bias")?;
        let in_channels = conv_in_w.shape.get(1).copied().unwrap_or(64);
        let base_channels = conv_in_w.shape.first().copied().unwrap_or(1152);
        let conv_in = Conv2d::new(
            in_channels,
            base_channels,
            (3, 3),
            (1, 1),
            (1, 1),
            conv_in_w.data.clone(),
            Some(conv_in_b.data.clone()),
        )?;

        // Mid block
        let mid_resnet0 = ResidualBlock::from_weights_auto(weights, "decoder.mid_block.resnets.0")?;
        let mid_attn =
            AttentionBlock::from_weights_auto(weights, "decoder.mid_block.attentions.0")?;
        let mid_resnet1 = ResidualBlock::from_weights_auto(weights, "decoder.mid_block.resnets.1")?;

        let mut up_blocks = Vec::new();
        let mut b = 0;
        while weights
            .get(&format!("decoder.up_blocks.{b}.resnets.0.conv1.weight"))
            .is_ok()
        {
            let mut resnets = Vec::new();
            let mut r = 0;
            while weights
                .get(&format!("decoder.up_blocks.{b}.resnets.{r}.conv1.weight"))
                .is_ok()
            {
                resnets.push(ResidualBlock::from_weights_auto(
                    weights,
                    &format!("decoder.up_blocks.{b}.resnets.{r}"),
                )?);
                r += 1;
            }

            let upsampler = if weights
                .get(&format!(
                    "decoder.up_blocks.{b}.upsampler.resample.1.weight"
                ))
                .is_ok()
            {
                Some(Resample::from_weights_auto(
                    weights,
                    &format!("decoder.up_blocks.{b}.upsampler"),
                )?)
            } else {
                None
            };

            let avg_shortcut = if upsampler.is_some() {
                let in_c = resnets[0].in_channels;
                let out_c = resnets.last().unwrap().out_channels;
                let ft = if b < 3 { 2 } else { 1 };
                Some(DupUp3D::new(in_c, out_c, ft, 2)?)
            } else {
                None
            };

            up_blocks.push(UpBlock::new(resnets, upsampler, avg_shortcut));
            b += 1;
        }

        let norm_out_t = weights.get("decoder.norm_out.gamma")?;
        let norm_out = RmsNorm::new(norm_out_t.data.clone());

        let conv_out_w = weights.get("decoder.conv_out.weight")?;
        let conv_out_b = weights.get("decoder.conv_out.bias")?;
        let conv_out_in = conv_out_w
            .shape
            .get(1)
            .copied()
            .unwrap_or(norm_out.channels);
        let conv_out_ch = conv_out_w.shape.first().copied().unwrap_or(3);
        let conv_out = Conv2d::new(
            conv_out_in,
            conv_out_ch,
            (3, 3),
            (1, 1),
            (1, 1),
            conv_out_w.data.clone(),
            Some(conv_out_b.data.clone()),
        )?;

        Ok(Self {
            post_quant_conv,
            conv_in,
            mid_resnets: (mid_resnet0, mid_resnet1),
            mid_attention: mid_attn,
            up_blocks,
            norm_out,
            conv_out,
            latents_mean: QWEN_IMAGE_21_LATENTS_MEAN.to_vec(),
            latents_std: QWEN_IMAGE_21_LATENTS_STD.to_vec(),
        })
    }

    /// Full-frame forward decode starting from `z` (after `post_quant_conv`).
    pub fn decode_full_frame(
        &self,
        z: &[f32],
        height: usize,
        width: usize,
    ) -> Result<Vec<f32>, VaeError> {
        let mut x = self.conv_in.forward(z, height, width)?;
        x = self.mid_resnets.0.forward(&x, height, width)?;
        x = self.mid_attention.forward(&x, height, width)?;
        x = self.mid_resnets.1.forward(&x, height, width)?;

        let mut cur_h = height;
        let mut cur_w = width;

        for up_block in &self.up_blocks {
            let x_copy = if up_block.avg_shortcut.is_some() {
                Some(x.clone())
            } else {
                None
            };

            for resnet in &up_block.resnets {
                x = resnet.forward(&x, cur_h, cur_w)?;
            }

            if let Some(ups) = &up_block.upsampler {
                x = ups.forward(&x, cur_h, cur_w)?;
                cur_h *= 2;
                cur_w *= 2;
            }

            if let Some(sc) = &up_block.avg_shortcut {
                let sc_out = sc.forward(x_copy.as_ref().unwrap(), cur_h / 2, cur_w / 2)?;
                for (a, b) in x.iter_mut().zip(sc_out.iter()) {
                    *a += *b;
                }
            }
        }

        let mut out = self.norm_out.forward(&x, cur_h, cur_w)?;
        silu_inplace(&mut out);
        self.conv_out.forward(&out, cur_h, cur_w)
    }

    /// Banded decode with exact halos for layers whose output height is `>= band_min_resolution`.
    ///
    /// Contracts:
    /// - `band_rows`: number of rows per band (default 32).
    /// - `band_min_resolution`: threshold height where horizontal banding activates (default 128).
    /// - Halos: ResNet in = 2, Upsample in = 1, DupUp3D = 0, Head = 1.
    /// - Stitching: direct copy into preallocated buffer (no blending, no feathering).
    pub fn decode_banded(
        &self,
        z: &[f32],
        height: usize,
        width: usize,
        band_rows: usize,
        band_min_resolution: usize,
    ) -> Result<Vec<f32>, VaeError> {
        if band_rows == 0 {
            return Err(VaeError::BandedDecodeError(
                "band_rows must be non-zero".to_string(),
            ));
        }

        // conv_in + mid_block: always run full-frame (at latent resolution, cheap)
        let mut x = self.conv_in.forward(z, height, width)?;
        x = self.mid_resnets.0.forward(&x, height, width)?;
        x = self.mid_attention.forward(&x, height, width)?;
        x = self.mid_resnets.1.forward(&x, height, width)?;

        let mut cur_h = height;
        let mut cur_w = width;

        for up_block in &self.up_blocks {
            let x_copy = if up_block.avg_shortcut.is_some() {
                Some(x.clone())
            } else {
                None
            };
            let h = cur_h;
            let w = cur_w;

            for resnet in &up_block.resnets {
                if h >= band_min_resolution {
                    let out_channels = resnet.out_channels;
                    let mut out = vec![0.0f32; out_channels * h * w];
                    let slices = compute_band_slices(h, band_rows, 2);

                    for slice in &slices {
                        let xb = extract_band_input(&x, slice, w, resnet.in_channels)?;
                        let band_out = resnet.forward(&xb, slice.input_rows(), w)?;

                        let in_band_hw = slice.input_rows() * w;
                        let out_full_hw = h * w;
                        let valid_len = slice.output_rows() * w;

                        for c in 0..out_channels {
                            let src_offset = c * in_band_hw + slice.halo_top * w;
                            let dst_offset = c * out_full_hw + slice.out_start_row * w;
                            out[dst_offset..dst_offset + valid_len]
                                .copy_from_slice(&band_out[src_offset..src_offset + valid_len]);
                        }
                    }
                    x = out;
                } else {
                    x = resnet.forward(&x, h, w)?;
                }
            }

            if let Some(ups) = &up_block.upsampler {
                let h_out = h * 2;
                let w_out = w * 2;

                if h_out >= band_min_resolution {
                    let out_channels = ups.out_channels;
                    let mut out = vec![0.0f32; out_channels * h_out * w_out];
                    let slices = compute_band_slices(h, band_rows, 1);

                    for slice in &slices {
                        let xb = extract_band_input(&x, slice, w, ups.in_channels)?;
                        let band_out = ups.forward(&xb, slice.input_rows(), w)?;

                        let band_out_h = 2 * slice.input_rows();
                        let band_out_w = w_out;
                        let band_out_hw = band_out_h * band_out_w;
                        let full_out_hw = h_out * w_out;

                        let valid_start_row = 2 * slice.halo_top;
                        let valid_rows = 2 * slice.output_rows();
                        let valid_len = valid_rows * band_out_w;
                        let dst_start_row = 2 * slice.out_start_row;

                        for c in 0..out_channels {
                            let src_offset = c * band_out_hw + valid_start_row * band_out_w;
                            let dst_offset = c * full_out_hw + dst_start_row * band_out_w;
                            out[dst_offset..dst_offset + valid_len]
                                .copy_from_slice(&band_out[src_offset..src_offset + valid_len]);
                        }
                    }
                    x = out;
                } else {
                    x = ups.forward(&x, h, w)?;
                }
                cur_h = h_out;
                cur_w = w_out;
            }

            if let Some(shortcut) = &up_block.avg_shortcut {
                let h_out = cur_h;
                let w_out = cur_w;
                let in_x = x_copy.as_ref().unwrap();

                if h_out >= band_min_resolution {
                    let slices = compute_band_slices(h, band_rows, 0);
                    let full_out_hw = h_out * w_out;

                    for slice in &slices {
                        let xb = extract_band_input(in_x, slice, w, shortcut.in_channels)?;
                        let sc_band = shortcut.forward(&xb, slice.input_rows(), w)?;

                        let band_h = 2 * slice.input_rows();
                        let band_w = w_out;
                        let band_hw = band_h * band_w;
                        let dst_start_row = 2 * slice.out_start_row;

                        for c in 0..shortcut.out_channels {
                            let src_offset = c * band_hw;
                            let dst_offset = c * full_out_hw + dst_start_row * band_w;
                            let valid_len = band_hw;
                            for i in 0..valid_len {
                                x[dst_offset + i] += sc_band[src_offset + i];
                            }
                        }
                    }
                } else {
                    let sc = shortcut.forward(in_x, h, w)?;
                    for (a, b) in x.iter_mut().zip(sc.iter()) {
                        *a += *b;
                    }
                }
            }
        }

        // Head: norm_out + silu + conv_out
        let h = cur_h;
        let w = cur_w;

        if h >= band_min_resolution {
            let out_channels = self.conv_out.out_channels;
            let mut out = vec![0.0f32; out_channels * h * w];
            let slices = compute_band_slices(h, band_rows, 1);

            for slice in &slices {
                let xb = extract_band_input(&x, slice, w, self.norm_out.channels)?;
                let mut y = self.norm_out.forward(&xb, slice.input_rows(), w)?;
                silu_inplace(&mut y);
                let band_out = self.conv_out.forward(&y, slice.input_rows(), w)?;

                let in_band_hw = slice.input_rows() * w;
                let out_full_hw = h * w;
                let valid_len = slice.output_rows() * w;

                for c in 0..out_channels {
                    let src_offset = c * in_band_hw + slice.halo_top * w;
                    let dst_offset = c * out_full_hw + slice.out_start_row * w;
                    out[dst_offset..dst_offset + valid_len]
                        .copy_from_slice(&band_out[src_offset..src_offset + valid_len]);
                }
            }
            Ok(out)
        } else {
            let mut y = self.norm_out.forward(&x, h, w)?;
            silu_inplace(&mut y);
            self.conv_out.forward(&y, h, w)
        }
    }

    /// End-to-end VAE decode from packed latents:
    /// `unpack_latents -> denorm_latents -> post_quant_conv -> decode_banded -> clamp_pixels [-1.0, 1.0]`.
    pub fn decode(
        &self,
        packed_latents: &[f32],
        height: u32,
        width: u32,
        band_rows: usize,
    ) -> Result<Vec<f32>, VaeError> {
        self.decode_with_config(packed_latents, height, width, band_rows, 128)
    }

    /// End-to-end VAE decode with configurable `band_min_resolution`.
    pub fn decode_with_config(
        &self,
        packed_latents: &[f32],
        height: u32,
        width: u32,
        band_rows: usize,
        band_min_resolution: usize,
    ) -> Result<Vec<f32>, VaeError> {
        if height == 0 || width == 0 || !height.is_multiple_of(32) || !width.is_multiple_of(32) {
            return Err(VaeError::InvalidLatentDimensions { height, width });
        }

        let hh = 2 * (height as usize / 32);
        let ww = 2 * (width as usize / 32);
        let channels = self.post_quant_conv.in_channels;

        let mut z = unpack_latents(packed_latents, 1, channels, height, width)?;
        denorm_latents(
            &mut z,
            &self.latents_mean,
            &self.latents_std,
            channels,
            hh * ww,
        )?;

        let z_post = self.post_quant_conv.forward(&z, hh, ww)?;
        let mut img = self.decode_banded(&z_post, hh, ww, band_rows, band_min_resolution)?;
        clamp_pixels(&mut img, -1.0, 1.0);
        Ok(img)
    }

    /// Converts a decoded image `[channels, height, width]` with pixels in `[-1.0, 1.0]`
    /// into standard interleaved RGB `[R, G, B, R, G, B, ...]` bytes `[0..=255]`.
    ///
    /// When `channels >= 4` and transparent pixels are present, alpha compositing over white
    /// is applied so transparent regions do not show raw color artifacts.
    pub fn to_rgb_interleaved(
        img: &[f32],
        channels: usize,
        height: usize,
        width: usize,
    ) -> Result<Vec<u8>, VaeError> {
        if channels < 3 {
            return Err(VaeError::InvalidShape {
                key: "to_rgb_channels".to_string(),
                expected: "channels >= 3".to_string(),
                actual: format!("{channels}"),
            });
        }
        let hw = height * width;
        if img.len() < channels * hw {
            return Err(VaeError::InvalidShape {
                key: "to_rgb_input".to_string(),
                expected: format!("at least {} elements", channels * hw),
                actual: format!("{}", img.len()),
            });
        }

        let r_ch = &img[0..hw];
        let g_ch = &img[hw..2 * hw];
        let b_ch = &img[2 * hw..3 * hw];

        let mut out = vec![0u8; hw * 3];
        if channels >= 4 {
            let a_ch = &img[3 * hw..4 * hw];
            let has_transparency = a_ch
                .iter()
                .any(|&a| ((a + 1.0) * 127.5).clamp(0.0, 255.0) < 245.0);
            if has_transparency {
                for i in 0..hw {
                    let r = ((r_ch[i] + 1.0) * 127.5).clamp(0.0, 255.0).round() as u32;
                    let g = ((g_ch[i] + 1.0) * 127.5).clamp(0.0, 255.0).round() as u32;
                    let b = ((b_ch[i] + 1.0) * 127.5).clamp(0.0, 255.0).round() as u32;
                    let mut a = ((a_ch[i] + 1.0) * 127.5).clamp(0.0, 255.0).round() as u32;
                    if a <= 5 {
                        a = 0;
                    } else if a >= 250 {
                        a = 255;
                    }
                    let white = 255 - a;
                    out[i * 3] = (white + (r * a + 127) / 255).min(255) as u8;
                    out[i * 3 + 1] = (white + (g * a + 127) / 255).min(255) as u8;
                    out[i * 3 + 2] = (white + (b * a + 127) / 255).min(255) as u8;
                }
                return Ok(out);
            }
        }

        for i in 0..hw {
            let r = ((r_ch[i] + 1.0) * 127.5).clamp(0.0, 255.0) as u8;
            let g = ((g_ch[i] + 1.0) * 127.5).clamp(0.0, 255.0) as u8;
            let b = ((b_ch[i] + 1.0) * 127.5).clamp(0.0, 255.0) as u8;
            out[i * 3] = r;
            out[i * 3 + 1] = g;
            out[i * 3 + 2] = b;
        }
        Ok(out)
    }

    /// Converts a decoded image `[channels, height, width]` with pixels in `[-1.0, 1.0]`
    /// into standard interleaved RGBA `[R, G, B, A, R, G, B, A, ...]` bytes `[0..=255]`.
    pub fn to_rgba_interleaved(
        img: &[f32],
        height: usize,
        width: usize,
    ) -> Result<Vec<u8>, VaeError> {
        let hw = height * width;
        if img.len() < 4 * hw {
            return Err(VaeError::InvalidShape {
                key: "to_rgba_input".to_string(),
                expected: format!("at least {} elements (4 channels)", 4 * hw),
                actual: format!("{}", img.len()),
            });
        }

        let r_ch = &img[0..hw];
        let g_ch = &img[hw..2 * hw];
        let b_ch = &img[2 * hw..3 * hw];
        let a_ch = &img[3 * hw..4 * hw];

        let mut out = vec![0u8; hw * 4];
        for i in 0..hw {
            let mut a = ((a_ch[i] + 1.0) * 127.5).clamp(0.0, 255.0).round() as u8;
            if a <= 5 {
                a = 0;
            } else if a >= 250 {
                a = 255;
            }
            let r = ((r_ch[i] + 1.0) * 127.5).clamp(0.0, 255.0).round() as u8;
            let g = ((g_ch[i] + 1.0) * 127.5).clamp(0.0, 255.0).round() as u8;
            let b = ((b_ch[i] + 1.0) * 127.5).clamp(0.0, 255.0).round() as u8;

            out[i * 4] = r;
            out[i * 4 + 1] = g;
            out[i * 4 + 2] = b;
            out[i * 4 + 3] = a;
        }
        Ok(out)
    }

    /// Converts a decoded planar image `[channels, height, width]` with pixels in `[-1.0, 1.0]`
    /// into interleaved pixel bytes `[0..=255]`.
    ///
    /// When `channels >= 4` and transparent pixels are detected (`alpha < 245`), returns
    /// an interleaved RGBA buffer (4 bytes per pixel). If the image is fully opaque or
    /// has 3 channels, returns an interleaved RGB buffer (3 bytes per pixel).
    pub fn to_interleaved(
        img: &[f32],
        channels: usize,
        height: usize,
        width: usize,
    ) -> Result<Vec<u8>, VaeError> {
        let hw = height * width;
        if channels >= 4 && img.len() >= 4 * hw {
            let a_ch = &img[3 * hw..4 * hw];
            let has_transparency = a_ch
                .iter()
                .any(|&a| ((a + 1.0) * 127.5).clamp(0.0, 255.0) < 245.0);
            if has_transparency {
                return Self::to_rgba_interleaved(img, height, width);
            }
        }
        Self::to_rgb_interleaved(img, channels, height, width)
    }
}
