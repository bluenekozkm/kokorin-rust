//! AutoencoderKLQwenImage21 VAE Encoder module for Kokorin.
//!
//! Features:
//! - Full encoder forward graph:
//!   `conv_in (4 -> 128, RGBA; alpha=1 appended for opaque RGB input) -> down_blocks (0..4) -> mid_block -> norm_out -> SiLU -> conv_out (768 -> 128) -> quant_conv (128 -> 128)`
//!   (3-channel `conv_in` weights — synthetic fixtures — pass RGB through unchanged.)
//!   The head mirrors the oracle `Encoder3d.forward`: keymap `head.0` = norm_out,
//!   parameterless SiLU at `head.1`, `head.2` = conv_out.
//! - Mode `sample_mode = "argmax"`: takes mean (first 64 channels: `z_dim = 64`), drops logvar.
//! - Latent normalization: `(latent - latents_mean) / latents_std` with 64-channel constants.
//! - Packed latent formatting `[seq_len, 64]` ready for `kokorin-dit`.

use crate::error::VaeError;
use crate::latents::{pack_latents, QWEN_IMAGE_21_LATENTS_MEAN, QWEN_IMAGE_21_LATENTS_STD};
use crate::layers::{AttentionBlock, AvgDown3D, DownsampleResample, ResidualBlock};
use crate::ops::{silu_inplace, Conv2d, RmsNorm};
use crate::weights::VaeWeights;

/// Down-sampling block in Qwen-Image-2.1 VAE encoder.
///
/// Mirrors the oracle `QwenImage21ResidualDownBlock`: `avg_shortcut` exists for
/// EVERY block (it owns no weights, so the keymap cannot reveal it) and is
/// always added to the block output. For the final block, which has no
/// downsampler, the shortcut is the exact identity (`factor_t = factor_s = 1`).
#[derive(Clone, Debug, PartialEq)]
pub struct DownBlock {
    pub resnets: Vec<ResidualBlock>,
    pub downsampler: Option<DownsampleResample>,
    pub avg_shortcut: AvgDown3D,
}

impl DownBlock {
    /// Creates a new `DownBlock`.
    pub fn new(
        resnets: Vec<ResidualBlock>,
        downsampler: Option<DownsampleResample>,
        avg_shortcut: AvgDown3D,
    ) -> Self {
        Self {
            resnets,
            downsampler,
            avg_shortcut,
        }
    }

    /// Forward pass through the down block.
    ///
    /// Oracle semantics (`ResidualDownBlock.forward`): the block output is
    /// `resnets(x)` — routed through the downsampler when present — plus
    /// `avg_shortcut` applied to the block input, unconditionally.
    ///
    /// Returns `(output_tensor, out_h, out_w)`.
    pub fn forward(
        &self,
        input: &[f32],
        height: usize,
        width: usize,
    ) -> Result<(Vec<f32>, usize, usize), VaeError> {
        let mut h = input.to_vec();
        for resnet in &self.resnets {
            h = resnet.forward(&h, height, width)?;
        }

        let (mut out, out_h, out_w) = if let Some(ref downsampler) = self.downsampler {
            let out = downsampler.forward(&h, height, width)?;
            (out, height / 2, width / 2)
        } else {
            (h, height, width)
        };

        let sc = self.avg_shortcut.forward(input, height, width)?;
        if out.len() != sc.len() {
            return Err(VaeError::BandedDecodeError(format!(
                "DownBlock shortcut len {} != resnet output len {}",
                sc.len(),
                out.len()
            )));
        }
        for (a, b) in out.iter_mut().zip(sc.iter()) {
            *a += *b;
        }
        Ok((out, out_h, out_w))
    }
}

/// AutoencoderKLQwenImage21 VAE Encoder graph.
#[derive(Clone, Debug, PartialEq)]
pub struct AutoencoderKLQwenImage21Encoder {
    pub conv_in: Conv2d,
    pub down_blocks: Vec<DownBlock>,
    pub mid_resnets: (ResidualBlock, ResidualBlock),
    pub mid_attention: AttentionBlock,
    pub norm_out: RmsNorm,
    pub conv_out: Conv2d,
    pub quant_conv: Option<Conv2d>,
    pub latents_mean: Vec<f32>,
    pub latents_std: Vec<f32>,
}

impl AutoencoderKLQwenImage21Encoder {
    /// Builds the full VAE Encoder from loaded `VaeWeights`.
    pub fn from_weights(weights: &VaeWeights) -> Result<Self, VaeError> {
        let conv_in_w = weights.get("encoder.conv_in.weight")?;
        let conv_in_b = weights.get("encoder.conv_in.bias")?;
        let in_channels = conv_in_w.shape.get(1).copied().unwrap_or(3);
        let base_channels = conv_in_w.shape.first().copied().unwrap_or(128);
        let conv_in = Conv2d::new(
            in_channels,
            base_channels,
            (3, 3),
            (1, 1),
            (1, 1),
            conv_in_w.data.clone(),
            Some(conv_in_b.data.clone()),
        )?;

        let mut down_blocks = Vec::new();
        let mut b = 0;
        while weights
            .get(&format!("encoder.down_blocks.{b}.resnets.0.conv1.weight"))
            .is_ok()
        {
            let mut resnets = Vec::new();
            let mut r = 0;
            while weights
                .get(&format!("encoder.down_blocks.{b}.resnets.{r}.conv1.weight"))
                .is_ok()
            {
                resnets.push(ResidualBlock::from_weights_auto(
                    weights,
                    &format!("encoder.down_blocks.{b}.resnets.{r}"),
                )?);
                r += 1;
            }

            let downsampler = if weights
                .get(&format!(
                    "encoder.down_blocks.{b}.downsampler.resample.1.weight"
                ))
                .is_ok()
            {
                Some(DownsampleResample::from_weights_auto(
                    weights,
                    &format!("encoder.down_blocks.{b}.downsampler"),
                )?)
            } else {
                None
            };

            // The oracle builds `avg_shortcut` for EVERY down block
            // (autoencoder_kl_qwenimage21.py constructs it unconditionally);
            // `AvgDown3D` owns no weights, so the keymap cannot hint at it.
            // Factors: factor_t = 2 only for temporally downsampled blocks
            // (1..=3), factor_s = 2 only when a spatial downsampler exists —
            // the final block gets the identity (1, 1).
            let (factor_t, factor_s) = if downsampler.is_some() {
                (if b == 0 { 1 } else { 2 }, 2)
            } else {
                (1, 1)
            };
            let in_c = resnets[0].in_channels;
            let out_c = resnets.last().unwrap().out_channels;
            let avg_shortcut = AvgDown3D::new(in_c, out_c, factor_t, factor_s)?;

            down_blocks.push(DownBlock::new(resnets, downsampler, avg_shortcut));
            b += 1;
        }

        // Mid block
        let mid_resnet0 = ResidualBlock::from_weights_auto(weights, "encoder.mid_block.resnets.0")?;
        let mid_attn =
            AttentionBlock::from_weights_auto(weights, "encoder.mid_block.attentions.0")?;
        let mid_resnet1 = ResidualBlock::from_weights_auto(weights, "encoder.mid_block.resnets.1")?;

        let norm_out_t = weights.get("encoder.norm_out.gamma")?;
        let norm_out = RmsNorm::new(norm_out_t.data.clone());

        let conv_out_w = weights.get("encoder.conv_out.weight")?;
        let conv_out_b = weights.get("encoder.conv_out.bias")?;
        let conv_out_in = conv_out_w
            .shape
            .get(1)
            .copied()
            .unwrap_or(norm_out.channels);
        let conv_out_ch = conv_out_w.shape.first().copied().unwrap_or(128);
        let conv_out = Conv2d::new(
            conv_out_in,
            conv_out_ch,
            (3, 3),
            (1, 1),
            (1, 1),
            conv_out_w.data.clone(),
            Some(conv_out_b.data.clone()),
        )?;

        let quant_conv = if let (Ok(qw), Ok(qb)) = (
            weights.get("quant_conv.weight"),
            weights.get("quant_conv.bias"),
        ) {
            let qc_in = qw.shape.get(1).copied().unwrap_or(128);
            let qc_out = qw.shape.first().copied().unwrap_or(128);
            Some(Conv2d::new(
                qc_in,
                qc_out,
                (1, 1),
                (1, 1),
                (0, 0),
                qw.data.clone(),
                Some(qb.data.clone()),
            )?)
        } else {
            None
        };

        Ok(Self {
            conv_in,
            down_blocks,
            mid_resnets: (mid_resnet0, mid_resnet1),
            mid_attention: mid_attn,
            norm_out,
            conv_out,
            quant_conv,
            latents_mean: QWEN_IMAGE_21_LATENTS_MEAN.to_vec(),
            latents_std: QWEN_IMAGE_21_LATENTS_STD.to_vec(),
        })
    }

    /// Encodes a planar RGB image `[-1.0, 1.0]` into unpacked normalized latents `[1, 64, 1, hh, ww]`.
    ///
    /// Spatial dimensions `height` and `width` must be exact multiples of 32.
    pub fn encode_unpacked(
        &self,
        image_planar: &[f32],
        height: u32,
        width: u32,
    ) -> Result<Vec<f32>, VaeError> {
        if height == 0 || width == 0 || !height.is_multiple_of(32) || !width.is_multiple_of(32) {
            return Err(VaeError::InvalidLatentDimensions { height, width });
        }

        let expected_len = 3 * (height as usize) * (width as usize);
        if image_planar.len() != expected_len {
            return Err(VaeError::InvalidShape {
                key: "image_planar".to_string(),
                expected: format!("3 x {height} x {width} ({expected_len} elements)"),
                actual: format!("{} elements", image_planar.len()),
            });
        }

        let mut cur_h = height as usize;
        let mut cur_w = width as usize;

        // The shipped weights consume RGBA (encoder.conv1.weight is
        // [96, 4, 1, 3, 3]; the decoder head outputs 4 channels and
        // `to_rgb_interleaved` reads R,G,B,A). Callers hand over opaque RGB,
        // so an alpha=1 plane is appended when the loaded conv_in expects the
        // fourth channel.
        let rgba_planar;
        let conv_input: &[f32] = match self.conv_in.in_channels {
            3 => image_planar,
            4 => {
                let hw = height as usize * width as usize;
                let mut planar = vec![0.0f32; 4 * hw];
                planar[..3 * hw].copy_from_slice(image_planar);
                for alpha in &mut planar[3 * hw..] {
                    *alpha = 1.0;
                }
                rgba_planar = planar;
                &rgba_planar
            }
            other => {
                return Err(VaeError::InvalidShape {
                    key: "conv2d_input".to_string(),
                    expected: format!("3- or 4-channel conv_in over {height}x{width} image"),
                    actual: format!("conv_in declares {other} input channels"),
                })
            }
        };

        // 1. conv_in
        let mut h = self.conv_in.forward(conv_input, cur_h, cur_w)?;

        // 2. down_blocks
        for block in &self.down_blocks {
            let (next_h_data, next_h, next_w) = block.forward(&h, cur_h, cur_w)?;
            h = next_h_data;
            cur_h = next_h;
            cur_w = next_w;
        }

        // 3. mid_block
        h = self.mid_resnets.0.forward(&h, cur_h, cur_w)?;
        h = self.mid_attention.forward(&h, cur_h, cur_w)?;
        h = self.mid_resnets.1.forward(&h, cur_h, cur_w)?;

        // 4. norm_out -> SiLU -> conv_out. The oracle head is a Sequential
        //    with a parameterless activation between norm_out and conv_out
        //    (keymap `head.0`/`head.2`); mirroring the decoder head.
        h = self.norm_out.forward(&h, cur_h, cur_w)?;
        silu_inplace(&mut h);
        h = self.conv_out.forward(&h, cur_h, cur_w)?;

        // 5. quant_conv (if present)
        if let Some(ref qc) = self.quant_conv {
            h = qc.forward(&h, cur_h, cur_w)?;
        }

        // 6. sample_mode = "argmax": take mean (first 64 channels), discard logvar
        let z_dim = 64;
        let cur_hw = cur_h * cur_w;
        let mut latents = vec![0.0f32; z_dim * cur_hw];

        // 7. Latent normalization: (latent - mean) / std
        for c in 0..z_dim {
            let m = self.latents_mean.get(c).copied().unwrap_or(0.0f32);
            let s = self.latents_std.get(c).copied().unwrap_or(1.0f32);
            let inv_s = 1.0f32 / s;

            let src_slice = &h[c * cur_hw..(c + 1) * cur_hw];
            let dst_slice = &mut latents[c * cur_hw..(c + 1) * cur_hw];

            for p in 0..cur_hw {
                dst_slice[p] = (src_slice[p] - m) * inv_s;
            }
        }

        Ok(latents)
    }

    /// Encodes a planar RGB image in `[-1.0, 1.0]` into packed latents `[seq_len, 64]`.
    ///
    /// Spatial dimensions `height` and `width` must be exact multiples of 32.
    pub fn encode(
        &self,
        image_planar: &[f32],
        height: u32,
        width: u32,
    ) -> Result<Vec<f32>, VaeError> {
        let unpacked = self.encode_unpacked(image_planar, height, width)?;
        pack_latents(&unpacked, 1, 64, height, width)
    }

    /// Encodes interleaved RGB u8 image `[0, 255]` into packed latents `[seq_len, 64]`.
    pub fn encode_rgb_interleaved_u8(
        &self,
        rgb: &[u8],
        height: u32,
        width: u32,
    ) -> Result<Vec<f32>, VaeError> {
        let expected_len = 3 * (height as usize) * (width as usize);
        if rgb.len() != expected_len {
            return Err(VaeError::InvalidShape {
                key: "rgb_interleaved".to_string(),
                expected: format!("{expected_len} bytes"),
                actual: format!("{} bytes", rgb.len()),
            });
        }

        let hw = (height as usize) * (width as usize);
        let mut planar = vec![0.0f32; 3 * hw];

        for p in 0..hw {
            let r = rgb[p * 3] as f32 / 127.5 - 1.0;
            let g = rgb[p * 3 + 1] as f32 / 127.5 - 1.0;
            let b = rgb[p * 3 + 2] as f32 / 127.5 - 1.0;
            planar[p] = r;
            planar[hw + p] = g;
            planar[2 * hw + p] = b;
        }

        self.encode(&planar, height, width)
    }
}
