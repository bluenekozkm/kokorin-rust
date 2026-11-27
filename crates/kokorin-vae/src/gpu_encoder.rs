//! GPU-accelerated banded VAE encoder for Qwen-Image-2.1.
//!
//! Provides the GPU counterpart of [`crate::encoder::AutoencoderKLQwenImage21Encoder`]
//! with full device residency across stages:
//! - Activations remain device-resident with banded extraction and scattering.
//! - Downsampling and mid-block attention run directly on the GPU.
//! - Dispatches are bounded by tile limits and yield synchronization.
//!
//! Band height constraint: [`validate_encode_band_rows`] ensures band_rows <= 63.
//!
//! VRAM budget: resident activations cost a double buffer of the widest
//! level (~1.1 GB at 832x1280 with ~0.7 GB weights — far under the 8 GiB
//! ceiling). A level whose full tensor would exceed [`RESIDENT_LEVEL_BYTES`]
//! (768 MB; reachable only above ~1600x1600) falls back to per-band host
//! round-trips — the kernels still run on the GPU — with a tracing warn.
//!
//! Oracles: the CPU mirrors (`AttentionBlock::forward`,
//! `DownsampleResample::forward`, `AvgDown3D::forward`,
//! [`combine_down_block_host`], the CPU encoder) stay in the tree and carry
//! the step-4 parity gates.

use std::cell::Cell;

use crate::banded::{compute_band_slices, extract_band_input, BandSlice};
use crate::encoder::AutoencoderKLQwenImage21Encoder;
use crate::error::VaeError;
use crate::gpu::{
    GpuAvgDown3D, GpuConv2d, GpuDownsamplerConv, GpuMidAttention, GpuResidualBlock, GpuRmsNorm,
};
use crate::latents::pack_latents;
use crate::layers::{AvgDown3D, DownsampleResample};
use kokorin_backend::{DispatchGuard, GpuBuffer, TileSpec, YieldScheduler, BAND_MIN_RESOLUTION};

/// Input-row halo for stages holding a single 3x3 pad-1 convolution
/// (`conv_in`, the head's `norm_out -> SiLU -> conv_out`).
pub const CONV_HALO: usize = 1;

/// Input-row halo for [`crate::layers::ResidualBlock`] stages: the block
/// chains two 3x3 pad-1 convolutions, so its second conv's exact rows sit
/// two rows inside the band slice. Identical to the decoder's halo-2
/// `GpuResidualBlock` bands.
pub const RESNET_HALO: usize = 2;

/// Largest input-row halo any encoder GPU stage needs (a resnet stage).
pub const ENCODE_MAX_HALO: usize = RESNET_HALO;

/// Mean channels kept by `sample_mode = "argmax"` (the logvar half is dropped).
const Z_DIM: usize = 64;

/// Peak residency budget for ONE full level tensor. Above it, the level
/// falls back to per-band host round-trips (the kernels still run on the
/// GPU) so the 8 GiB ceiling holds even at 2048x2048 — see the
/// `hip_vae_encoder_decode_attn_ops_f32` op-mix measurements.
const RESIDENT_LEVEL_BYTES: usize = 768 * 1024 * 1024;

/// Geometry of one bounded execution unit: either a full frame below
/// `BAND_MIN_RESOLUTION` rows, or one input band (valid rows plus halo).
#[derive(Clone, Copy, Debug)]
struct BoundedUnit {
    /// Input rows visible to this unit (including halo rows when banded).
    rows: usize,
    /// First row of the unit inside the full tensor (0 for full-frame).
    in_start_row: usize,
    /// Width of the frame.
    width: usize,
    /// True when this unit is one band of a larger frame.
    banded: bool,
}

impl BoundedUnit {
    fn full_frame(rows: usize, width: usize) -> Self {
        Self {
            rows,
            in_start_row: 0,
            width,
            banded: false,
        }
    }

    fn band(slice: &BandSlice, width: usize) -> Self {
        Self {
            rows: slice.input_rows(),
            in_start_row: slice.in_start_row,
            width,
            banded: true,
        }
    }

    /// The dispatch `TileSpec` for one kernel of this unit operating on
    /// `channels` channels. Banded units must stay strictly below
    /// `BAND_MIN_RESOLUTION` rows — guaranteed by
    /// [`validate_encode_band_rows`] plus the stage halo.
    fn spec(&self, channels: usize) -> Result<TileSpec, VaeError> {
        let spec = if self.banded {
            TileSpec::banded(
                self.in_start_row as u32,
                self.rows as u32,
                self.width as u32,
                channels as u32,
            )
        } else {
            TileSpec::full_frame(self.rows as u32, self.width as u32, channels as u32)
        };
        spec.map_err(|e| {
            VaeError::BandedDecodeError(format!("encoder dispatch rejected by TileSpec: {e}"))
        })
    }
}

/// Validates the band height for the encode direction (fail loud before any
/// dispatch). The binding constraint is the down-block tail: a band of
/// `band_rows` OUTPUT rows reads a stride-2 input window of
/// `2 * band_rows + 1` rows, which must stay strictly below the backend's
/// ring-safety bound — so `band_rows <= 63` (config band_rows = 32 OK). The
/// resnet bands (`band_rows + 2 * ENCODE_MAX_HALO` rows) are bounded by the
/// same rule.
pub fn validate_encode_band_rows(band_rows: usize) -> Result<(), VaeError> {
    if band_rows == 0 || 2 * band_rows + 1 >= BAND_MIN_RESOLUTION as usize {
        return Err(VaeError::BandedDecodeError(format!(
            "encoder band_rows must be >= 1 and < ({BAND_MIN_RESOLUTION} - 1) / 2 = 63 (got {band_rows})"
        )));
    }
    Ok(())
}

/// Appends an opaque alpha plane for the shipped RGBA encoder weights.
///
/// Mirrors the CPU encoder: 3-channel `conv_in` passes the planar RGB input
/// through unchanged; 4-channel `conv_in` receives the RGB planes plus an
/// alpha = 1 plane. Any other channel count is rejected loud.
pub fn prepare_encoder_input(
    image_planar: &[f32],
    height: usize,
    width: usize,
    conv_in_channels: usize,
) -> Result<Vec<f32>, VaeError> {
    let hw = height * width;
    let expected_len = 3 * hw;
    if image_planar.len() != expected_len {
        return Err(VaeError::InvalidShape {
            key: "image_planar".to_string(),
            expected: format!("3 x {height} x {width} ({expected_len} elements)"),
            actual: format!("{} elements", image_planar.len()),
        });
    }

    match conv_in_channels {
        3 => Ok(image_planar.to_vec()),
        4 => {
            let mut planar = vec![0.0f32; 4 * hw];
            planar[..expected_len].copy_from_slice(image_planar);
            for alpha in &mut planar[expected_len..] {
                *alpha = 1.0;
            }
            Ok(planar)
        }
        other => Err(VaeError::InvalidShape {
            key: "conv2d_input".to_string(),
            expected: format!("3- or 4-channel conv_in over {height}x{width} image"),
            actual: format!("conv_in declares {other} input channels"),
        }),
    }
}

/// Host reference of the non-resnet stages of `DownBlock::forward`.
///
/// Used for CPU parity testing.
///
/// Returns `(block_output, out_h, out_w)` where `out_*` is halved when a
/// downsampler is present.
pub fn combine_down_block_host(
    block_input: &[f32],
    resnet_output: &[f32],
    downsampler: Option<&DownsampleResample>,
    avg_shortcut: &AvgDown3D,
    height: usize,
    width: usize,
) -> Result<(Vec<f32>, usize, usize), VaeError> {
    let (mut out, out_h, out_w) = if let Some(downsampler) = downsampler {
        let out = downsampler.forward(resnet_output, height, width)?;
        (out, height / 2, width / 2)
    } else {
        (resnet_output.to_vec(), height, width)
    };

    let sc = avg_shortcut.forward(block_input, height, width)?;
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

/// Takes the mean half (first [`Z_DIM`] channels) of the encoder head output
/// and applies the per-channel latent normalization `(z - mean) / std`.
///
/// Mirrors the CPU encoder (`encode_unpacked` steps 6-7): unknown mean/std
/// entries fall back to 0.0 / 1.0 exactly as the CPU path does.
pub fn normalize_sampled_latents(
    head_output: &[f32],
    latents_mean: &[f32],
    latents_std: &[f32],
    spatial: usize,
) -> Result<Vec<f32>, VaeError> {
    let expected_len = Z_DIM.checked_mul(spatial).ok_or_else(|| {
        VaeError::BandedDecodeError(format!("latent size overflow: {Z_DIM} x {spatial}"))
    })?;
    if head_output.len() < expected_len {
        return Err(VaeError::InvalidShape {
            key: "encoder_head_output".to_string(),
            expected: format!("at least {Z_DIM} x {spatial} ({expected_len} elements)"),
            actual: format!("{} elements", head_output.len()),
        });
    }

    let mut latents = vec![0.0f32; expected_len];
    for c in 0..Z_DIM {
        let m = latents_mean.get(c).copied().unwrap_or(0.0f32);
        let s = latents_std.get(c).copied().unwrap_or(1.0f32);
        let inv_s = 1.0f32 / s;

        let src_slice = &head_output[c * spatial..(c + 1) * spatial];
        let dst_slice = &mut latents[c * spatial..(c + 1) * spatial];
        for p in 0..spatial {
            dst_slice[p] = (src_slice[p] - m) * inv_s;
        }
    }
    Ok(latents)
}

/// One encoder level tensor: device-resident (the common path) or a host
/// mirror for levels above [`RESIDENT_LEVEL_BYTES`] (per-band round-trip;
/// the kernels still run on the GPU).
enum LevelTensor {
    Device(GpuBuffer<f32>),
    Host(Vec<f32>),
}

impl LevelTensor {
    fn to_host(&self) -> Result<Vec<f32>, VaeError> {
        match self {
            Self::Host(v) => Ok(v.clone()),
            Self::Device(b) => b
                .to_vec()
                .map_err(|e| VaeError::BandedDecodeError(e.to_string())),
        }
    }
}

/// Allocates a zeroed level tensor in the requested residency.
fn alloc_level(
    channels: usize,
    height: usize,
    width: usize,
    resident: bool,
) -> Result<LevelTensor, VaeError> {
    let elems = channels
        .checked_mul(height)
        .and_then(|e| e.checked_mul(width))
        .ok_or_else(|| VaeError::BandedDecodeError("level tensor size overflows".to_string()))?;
    if resident {
        Ok(LevelTensor::Device(
            GpuBuffer::<f32>::alloc(elems)
                .map_err(|e| VaeError::BandedDecodeError(e.to_string()))?,
        ))
    } else {
        Ok(LevelTensor::Host(vec![0.0f32; elems]))
    }
}

/// Copies the row range `[r0, r0 + rows)` of every channel of a level
/// tensor into a packed device band. Device-resident sources go through the
/// guarded `band_extract_f32` kernel; host sources gather rows on the CPU
/// (pure memcpy, no dispatch) and upload the band.
#[allow(clippy::too_many_arguments)]
fn get_band(
    src: &LevelTensor,
    r0: usize,
    rows: usize,
    channels: usize,
    full_rows: usize,
    width: usize,
    guard: &mut DispatchGuard,
) -> Result<GpuBuffer<f32>, VaeError> {
    let mut band = GpuBuffer::<f32>::alloc(channels * rows * width)
        .map_err(|e| VaeError::BandedDecodeError(e.to_string()))?;
    match src {
        LevelTensor::Device(dev) => {
            let spec = TileSpec::banded(r0 as u32, rows as u32, width as u32, channels as u32)
                .map_err(|e| VaeError::BandedDecodeError(format!("band extract TileSpec: {e}")))?;
            guard
                .launch(&spec, || {
                    kokorin_backend::band_extract_f32(
                        dev, &mut band, r0, rows, channels, full_rows, width, None,
                    )
                })
                .map_err(|e| {
                    VaeError::BandedDecodeError(format!("GPU band extract failed: {e}"))
                })??;
        }
        LevelTensor::Host(v) => {
            let slice = BandSlice {
                in_start_row: r0,
                in_end_row: r0 + rows,
                out_start_row: r0,
                out_end_row: r0 + rows,
                halo_top: 0,
                halo_bottom: 0,
            };
            let host_band = extract_band_input(v, &slice, width, channels)?;
            band.copy_from_host(&host_band)
                .map_err(|e| VaeError::BandedDecodeError(e.to_string()))?;
        }
    }
    Ok(band)
}

/// Writes the VALID rows of a stage band into a level tensor.
///
/// The band buffer carries the stage's halo: it holds `band_row_stride` rows
/// per channel (input rows of the unit), and the rows to publish start at
/// `band_row_offset` (the slice's `halo_top`) inside it — the halo rows
/// themselves saw zero-padded band edges in the deepest op and must NOT be
/// published (the same contract as the CPU host stitch,
/// `src_offset = c * in_band_hw + slice.halo_top * width`). Device
/// destinations go through the guarded `band_scatter_f32` kernel (with the
/// band's internal geometry); host destinations download the band and stitch
/// (pure memcpy, no dispatch).
#[allow(clippy::too_many_arguments)]
fn put_band(
    band: &GpuBuffer<f32>,
    dst: &mut LevelTensor,
    band_row_offset: usize,
    band_row_stride: usize,
    dst_r0: usize,
    valid_rows: usize,
    channels: usize,
    full_rows: usize,
    width: usize,
    guard: &mut DispatchGuard,
) -> Result<(), VaeError> {
    match dst {
        LevelTensor::Device(dev) => {
            let spec = TileSpec::banded(
                dst_r0 as u32,
                valid_rows as u32,
                width as u32,
                channels as u32,
            )
            .map_err(|e| VaeError::BandedDecodeError(format!("band scatter TileSpec: {e}")))?;
            guard
                .launch(&spec, || {
                    kokorin_backend::band_scatter_f32(
                        band,
                        band_row_offset,
                        band_row_stride,
                        dev,
                        dst_r0,
                        valid_rows,
                        channels,
                        full_rows,
                        width,
                        None,
                    )
                })
                .map_err(|e| {
                    VaeError::BandedDecodeError(format!("GPU band scatter failed: {e}"))
                })??;
        }
        LevelTensor::Host(v) => {
            let band_vec = band
                .to_vec()
                .map_err(|e| VaeError::BandedDecodeError(e.to_string()))?;
            let band_stride_hw = band_row_stride * width;
            let full_hw = full_rows * width;
            for c in 0..channels {
                let dst_offset = c * full_hw + dst_r0 * width;
                let src_offset = c * band_stride_hw + band_row_offset * width;
                v[dst_offset..dst_offset + valid_rows * width]
                    .copy_from_slice(&band_vec[src_offset..src_offset + valid_rows * width]);
            }
        }
    }
    Ok(())
}

/// GPU buffers for one encoder down block.
///
/// The resnets run banded on the GPU; the down-block tail (downsampler
/// convolution + `AvgDown3D` shortcut) runs on the GPU as well since task
/// 007 ([`GpuDownsamplerConv`] / [`GpuAvgDown3D`]).
pub struct GpuDownBlock {
    pub resnets: Vec<GpuResidualBlock>,
    pub downsampler: Option<GpuDownsamplerConv>,
    pub avg_shortcut: GpuAvgDown3D,
}

/// Complete GPU VAE encoder context (weights resident on the device).
pub struct GpuVaeEncoder {
    pub conv_in: GpuConv2d,
    pub down_blocks: Vec<GpuDownBlock>,
    pub mid_resnets: (GpuResidualBlock, GpuResidualBlock),
    /// Mid-block self-attention on the device ([`GpuMidAttention`], shared with the decoder).
    pub mid_attention: GpuMidAttention,
    pub norm_out: GpuRmsNorm,
    pub conv_out: GpuConv2d,
    pub quant_conv: Option<GpuConv2d>,
    pub latents_mean: Vec<f32>,
    pub latents_std: Vec<f32>,
    /// Kernel dispatches the `DispatchGuard` counted during the last
    /// `encode_*_gpu` call.
    pub dispatch_count: Cell<u64>,
}

impl GpuVaeEncoder {
    /// Uploads every encoder weight tensor to the GPU (`from_host_slice` per
    /// tensor, mirroring `GpuVaeDecoder::from_cpu`).
    pub fn from_cpu(encoder: &AutoencoderKLQwenImage21Encoder) -> Result<Self, VaeError> {
        let conv_in = GpuConv2d::from_cpu(&encoder.conv_in)?;

        let mut down_blocks = Vec::with_capacity(encoder.down_blocks.len());
        for block in &encoder.down_blocks {
            let mut resnets = Vec::with_capacity(block.resnets.len());
            for resnet in &block.resnets {
                resnets.push(GpuResidualBlock::from_cpu(resnet)?);
            }
            let downsampler = match &block.downsampler {
                Some(ds) => Some(GpuDownsamplerConv::from_cpu(ds)?),
                None => None,
            };
            down_blocks.push(GpuDownBlock {
                resnets,
                downsampler,
                avg_shortcut: GpuAvgDown3D::from_cpu(&block.avg_shortcut),
            });
        }

        let mid_resnets = (
            GpuResidualBlock::from_cpu(&encoder.mid_resnets.0)?,
            GpuResidualBlock::from_cpu(&encoder.mid_resnets.1)?,
        );
        let mid_attention = GpuMidAttention::from_cpu(&encoder.mid_attention)?;

        let norm_out = GpuRmsNorm::from_cpu(&encoder.norm_out)?;
        let conv_out = GpuConv2d::from_cpu(&encoder.conv_out)?;
        let quant_conv = match &encoder.quant_conv {
            Some(qc) => Some(GpuConv2d::from_cpu(qc)?),
            None => None,
        };

        Ok(Self {
            conv_in,
            down_blocks,
            mid_resnets,
            mid_attention,
            norm_out,
            conv_out,
            quant_conv,
            latents_mean: encoder.latents_mean.clone(),
            latents_std: encoder.latents_std.clone(),
            dispatch_count: Cell::new(0),
        })
    }

    /// Encodes a planar RGB image `[-1.0, 1.0]` into packed latents
    /// `[seq_len, 64]` on the GPU — the banded counterpart of the CPU
    /// `AutoencoderKLQwenImage21Encoder::encode`.
    ///
    /// `height` / `width` must be exact multiples of 32; `band_rows` bounds
    /// every dispatch (see [`validate_encode_band_rows`]); `scheduler`
    /// carries the decoder's yield cadence.
    pub fn encode_gpu(
        &self,
        image_planar: &[f32],
        height: u32,
        width: u32,
        band_rows: usize,
        scheduler: &mut YieldScheduler,
    ) -> Result<Vec<f32>, VaeError> {
        let unpacked =
            self.encode_unpacked_gpu(image_planar, height, width, band_rows, scheduler)?;
        pack_latents(&unpacked, 1, Z_DIM, height, width)
    }

    /// Encodes a planar RGB image `[-1.0, 1.0]` into unpacked normalized
    /// latents `[64, height/16, width/16]` — the device-resident banded GPU
    /// counterpart of the CPU `encode_unpacked`.
    #[allow(clippy::too_many_lines)]
    pub fn encode_unpacked_gpu(
        &self,
        image_planar: &[f32],
        height: u32,
        width: u32,
        band_rows: usize,
        scheduler: &mut YieldScheduler,
    ) -> Result<Vec<f32>, VaeError> {
        if height == 0 || width == 0 || !height.is_multiple_of(32) || !width.is_multiple_of(32) {
            return Err(VaeError::InvalidLatentDimensions { height, width });
        }
        validate_encode_band_rows(band_rows)?;

        let mut guard = DispatchGuard::new();
        let mut cur_h = height as usize;
        let mut cur_w = width as usize;

        // Opaque RGB in; an alpha = 1 plane is appended when the loaded
        // conv_in expects the fourth channel (mirrors the CPU encoder).
        // Uploaded once — every later band move happens on the device.
        let conv_input =
            prepare_encoder_input(image_planar, cur_h, cur_w, self.conv_in.in_channels)?;
        let mut x = LevelTensor::Host(conv_input);

        // 1. conv_in at full image resolution (banded on the input rows;
        //    single 3x3 conv -> one halo row per side).
        x = run_stage(
            &x,
            self.conv_in.in_channels,
            self.conv_in.out_channels,
            cur_h,
            cur_w,
            band_rows,
            CONV_HALO,
            scheduler,
            &mut guard,
            true,
            &mut |input, output, unit, guard| {
                conv_forward_guarded(&self.conv_in, input, output, unit, guard)
            },
        )?;

        // 2. down_blocks: resnets banded on the GPU; the down-block tail
        //    (stride-2 downsampler conv + AvgDown3D shortcut) runs on the GPU.
        for block in &self.down_blocks {
            let mut res_out: Option<LevelTensor> = None;
            for resnet in &block.resnets {
                let input: &LevelTensor = res_out.as_ref().unwrap_or(&x);
                res_out = Some(run_stage(
                    input,
                    resnet.in_channels,
                    resnet.out_channels,
                    cur_h,
                    cur_w,
                    band_rows,
                    RESNET_HALO,
                    scheduler,
                    &mut guard,
                    true,
                    &mut |input, output, unit, guard| {
                        resnet_forward_guarded(resnet, input, output, unit, guard)
                    },
                )?);
            }
            let resnet_out = res_out.expect("every down block has resnets");
            let (next, out_h, out_w) = combine_down_block(
                &x,
                &resnet_out,
                block.downsampler.as_ref(),
                &block.avg_shortcut,
                cur_h,
                cur_w,
                band_rows,
                scheduler,
                &mut guard,
                true,
            )?;
            x = next;
            cur_h = out_h;
            cur_w = out_w;
        }

        // 3. mid_block: resnet -> device-resident self-attention -> resnet
        //    (both resnets halo 2). The mid level always fits the residency
        //    budget (512 ch at H/8 x W/8), so the attention runs directly on
        //    the resident buffers; a host mirror (if it ever existed) is
        //    uploaded once here.
        x = run_stage(
            &x,
            self.mid_resnets.0.in_channels,
            self.mid_resnets.0.out_channels,
            cur_h,
            cur_w,
            band_rows,
            RESNET_HALO,
            scheduler,
            &mut guard,
            true,
            &mut |input, output, unit, guard| {
                resnet_forward_guarded(&self.mid_resnets.0, input, output, unit, guard)
            },
        )?;
        {
            let up_mid;
            let d_mid_in: &GpuBuffer<f32> = match &x {
                LevelTensor::Device(b) => b,
                LevelTensor::Host(v) => {
                    up_mid = GpuBuffer::from_host_slice(v)
                        .map_err(|e| VaeError::BandedDecodeError(e.to_string()))?;
                    &up_mid
                }
            };
            let mut d_mid_attn = GpuBuffer::<f32>::alloc(d_mid_in.len())
                .map_err(|e| VaeError::BandedDecodeError(e.to_string()))?;
            self.mid_attention.forward(
                &mut guard,
                scheduler,
                d_mid_in,
                &mut d_mid_attn,
                cur_h,
                cur_w,
            )?;
            x = LevelTensor::Device(d_mid_attn);
        }
        x = run_stage(
            &x,
            self.mid_resnets.1.in_channels,
            self.mid_resnets.1.out_channels,
            cur_h,
            cur_w,
            band_rows,
            RESNET_HALO,
            scheduler,
            &mut guard,
            true,
            &mut |input, output, unit, guard| {
                resnet_forward_guarded(&self.mid_resnets.1, input, output, unit, guard)
            },
        )?;

        // 4. head: norm_out -> SiLU -> conv_out (one stage, mirroring the
        //    decoder head; single 3x3 conv -> one halo row per side), then
        //    the optional 1x1 quant_conv (halo 0). Both stay resident — the
        //    single D2H happens once, below.
        x = run_stage(
            &x,
            self.norm_out.channels,
            self.conv_out.out_channels,
            cur_h,
            cur_w,
            band_rows,
            CONV_HALO,
            scheduler,
            &mut guard,
            true,
            &mut |input, output, unit, guard| {
                let hw = unit.rows * unit.width;
                let mut d_norm = GpuBuffer::<f32>::alloc(self.norm_out.channels * hw)
                    .map_err(|e| VaeError::BandedDecodeError(e.to_string()))?;
                let spec = unit.spec(self.norm_out.channels)?;
                guard
                    .launch(&spec, || {
                        self.norm_out.forward(input, &mut d_norm, hw, true)
                    })
                    .map_err(|e| {
                        VaeError::BandedDecodeError(format!("GPU rmsnorm failed: {e}"))
                    })??;
                conv_forward_guarded(&self.conv_out, &d_norm, output, unit, guard)
            },
        )?;

        if let Some(ref quant) = self.quant_conv {
            x = run_stage(
                &x,
                quant.in_channels,
                quant.out_channels,
                cur_h,
                cur_w,
                band_rows,
                0,
                scheduler,
                &mut guard,
                true,
                &mut |input, output, unit, guard| {
                    conv_forward_guarded(quant, input, output, unit, guard)
                },
            )?;
        }

        // 5. single D2H of the head output; sample_mode = "argmax" + latent
        //    normalization stay on the host (CPU-exact math, < 2 ms).
        let head = x.to_host()?;
        let latents =
            normalize_sampled_latents(&head, &self.latents_mean, &self.latents_std, cur_h * cur_w)?;

        self.dispatch_count.set(guard.dispatch_count());
        Ok(latents)
    }
}

/// One bounded stage of a [`run_stage`] pass: the uploaded band input, the
/// output band to fill, the unit geometry, and the dispatch guard.
type StageFn<'a> = &'a mut dyn FnMut(
    &GpuBuffer<f32>,
    &mut GpuBuffer<f32>,
    &BoundedUnit,
    &mut DispatchGuard,
) -> Result<(), VaeError>;

/// Runs one encoder stage over bounded execution units, keeping the level
/// tensors where they are.
///
/// Frames below `BAND_MIN_RESOLUTION` rows execute as a single full-frame
/// unit (mirroring the decoder's sub-128 path); taller frames are split by
/// [`compute_band_slices`] into input bands carrying `halo` rows per side.
/// Band moves use [`get_band`] / [`put_band`]: device-resident sources and
/// destinations never touch the host, host-mirror levels round-trip per
/// band (the kernels still run on the GPU). The yield scheduler fires once
/// per band — the decoder's cadence. Every kernel goes through `guard` with
/// a `TileSpec` for its unit.
#[allow(clippy::too_many_arguments)]
fn run_stage(
    src: &LevelTensor,
    in_channels: usize,
    out_channels: usize,
    height: usize,
    width: usize,
    band_rows: usize,
    halo: usize,
    scheduler: &mut YieldScheduler,
    guard: &mut DispatchGuard,
    out_resident: bool,
    stage: StageFn<'_>,
) -> Result<LevelTensor, VaeError> {
    let elems = out_channels
        .checked_mul(height)
        .and_then(|e| e.checked_mul(width))
        .ok_or_else(|| VaeError::BandedDecodeError("level tensor size overflows".to_string()))?;
    let resident = out_resident && elems * 4 <= RESIDENT_LEVEL_BYTES;
    if out_resident && !resident {
        tracing::warn!(
            out_channels,
            height,
            width,
            bytes = elems * 4,
            budget = RESIDENT_LEVEL_BYTES,
            "encoder level tensor exceeds the residency budget; falling back to per-band host round-trips (kernels still on the GPU)"
        );
    }

    let mut dst = alloc_level(out_channels, height, width, resident)?;

    if height < BAND_MIN_RESOLUTION as usize {
        // Full-frame unit: still below the backend's ring-safety bound and
        // guarded like every other dispatch (decoder's sub-128-row path).
        // Host mirrors are uploaded/downloaded once — no per-band traffic.
        let unit = BoundedUnit::full_frame(height, width);

        let up_full;
        let d_in: &GpuBuffer<f32> = match src {
            LevelTensor::Device(b) => b,
            LevelTensor::Host(v) => {
                up_full = GpuBuffer::from_host_slice(v)
                    .map_err(|e| VaeError::BandedDecodeError(e.to_string()))?;
                &up_full
            }
        };

        let mut temp_host_out = if matches!(dst, LevelTensor::Host(_)) {
            Some(
                GpuBuffer::<f32>::alloc(elems)
                    .map_err(|e| VaeError::BandedDecodeError(e.to_string()))?,
            )
        } else {
            None
        };
        let d_out: &mut GpuBuffer<f32> = match (&mut dst, temp_host_out.as_mut()) {
            (LevelTensor::Device(b), _) => b,
            (_, Some(t)) => t,
            _ => unreachable!("host destination always carries a temp device buffer"),
        };

        stage(d_in, d_out, &unit, guard)?;

        // The full-frame unit is one bounded band unit — the same yield
        // cadence as the banded loop below (a resident frame queues one
        // stage's dispatches right after the previous stage's).
        scheduler
            .step_and_yield_hip(None)
            .map_err(|e| VaeError::BandedDecodeError(e.to_string()))?;

        if let (LevelTensor::Host(v), Some(t)) = (&mut dst, &temp_host_out) {
            *v = t
                .to_vec()
                .map_err(|e| VaeError::BandedDecodeError(e.to_string()))?;
        }
        return Ok(dst);
    }

    let slices = compute_band_slices(height, band_rows, halo);
    for slice in &slices {
        let in_rows = slice.input_rows();
        let unit = BoundedUnit::band(slice, width);

        let band_in = get_band(
            src,
            slice.in_start_row,
            in_rows,
            in_channels,
            height,
            width,
            guard,
        )?;
        let mut band_out = GpuBuffer::<f32>::alloc(out_channels * in_rows * width)
            .map_err(|e| VaeError::BandedDecodeError(e.to_string()))?;

        stage(&band_in, &mut band_out, &unit, guard)?;

        put_band(
            &band_out,
            &mut dst,
            slice.halo_top,
            in_rows,
            slice.out_start_row,
            slice.output_rows(),
            out_channels,
            height,
            width,
            guard,
        )?;

        scheduler
            .step_and_yield_hip(None)
            .map_err(|e| VaeError::BandedDecodeError(e.to_string()))?;
    }

    Ok(dst)
}

/// Down-block tail on the device: `out = downsampler(resnets(x)) + avg_shortcut(x)`.
///
/// With a downsampler, a band of `b` output rows reads the stride-2 input
/// window `[2*s, 2*s + 2*b + 1)` for the convolution and `[2*s, 2*s + 2*b)`
/// for the shortcut — both bands run through their GPU kernels and the two
/// halves are added with a guarded `add_f32`. Without one (the final block)
/// the shortcut is the identity and the band output is `resnets(x) + x` via
/// the same guarded add. Residency follows [`alloc_level`].
#[allow(clippy::too_many_arguments)]
fn combine_down_block(
    block_input: &LevelTensor,
    resnet_out: &LevelTensor,
    downsampler: Option<&GpuDownsamplerConv>,
    avg: &GpuAvgDown3D,
    height: usize,
    width: usize,
    band_rows: usize,
    scheduler: &mut YieldScheduler,
    guard: &mut DispatchGuard,
    out_resident: bool,
) -> Result<(LevelTensor, usize, usize), VaeError> {
    let out_channels = avg.out_channels;
    let (out_h, out_w) = if downsampler.is_some() {
        (height / 2, width / 2)
    } else {
        (height, width)
    };
    let elems = out_channels
        .checked_mul(out_h)
        .and_then(|e| e.checked_mul(out_w))
        .ok_or_else(|| VaeError::BandedDecodeError("level tensor size overflows".to_string()))?;
    let resident = out_resident && elems * 4 <= RESIDENT_LEVEL_BYTES;
    if out_resident && !resident {
        tracing::warn!(
            out_channels,
            out_h,
            out_w,
            bytes = elems * 4,
            budget = RESIDENT_LEVEL_BYTES,
            "encoder down-block output exceeds the residency budget; falling back to per-band host round-trips (kernels still on the GPU)"
        );
    }

    let mut dst = alloc_level(out_channels, out_h, out_w, resident)?;

    let mut s = 0;
    while s < out_h {
        let b = band_rows.min(out_h - s);

        let band_out: GpuBuffer<f32> = if let Some(ds) = downsampler {
            // Stride-2 conv band: input rows [2s, 2s + 2b + 1) (odd count
            // interior, even at the frame bottom).
            let in_r0 = 2 * s;
            let in_rows = (2 * b + 1).min(height - in_r0);
            let conv_band = get_band(
                resnet_out,
                in_r0,
                in_rows,
                ds.channels,
                height,
                width,
                guard,
            )?;
            let mut d_ds = GpuBuffer::<f32>::alloc(out_channels * b * out_w)
                .map_err(|e| VaeError::BandedDecodeError(e.to_string()))?;
            let spec = TileSpec::banded(
                in_r0 as u32,
                in_rows as u32,
                width as u32,
                ds.channels as u32,
            )
            .map_err(|e| VaeError::BandedDecodeError(format!("downsampler TileSpec: {e}")))?;
            guard
                .launch(&spec, || {
                    ds.forward_band(&conv_band, &mut d_ds, in_rows, width)
                })
                .map_err(|e| {
                    VaeError::BandedDecodeError(format!("GPU stride-2 conv failed: {e}"))
                })??;

            // Shortcut band: input rows [2s, 2s + 2b).
            let sc_rows = (2 * b).min(height - in_r0);
            let sc_band = get_band(
                block_input,
                in_r0,
                sc_rows,
                avg.in_channels,
                height,
                width,
                guard,
            )?;
            let mut d_sc = GpuBuffer::<f32>::alloc(out_channels * b * out_w)
                .map_err(|e| VaeError::BandedDecodeError(e.to_string()))?;
            let spec_sc = TileSpec::banded(
                in_r0 as u32,
                sc_rows as u32,
                width as u32,
                avg.in_channels as u32,
            )
            .map_err(|e| VaeError::BandedDecodeError(format!("shortcut TileSpec: {e}")))?;
            guard
                .launch(&spec_sc, || {
                    avg.forward_band(&sc_band, &mut d_sc, sc_rows, width)
                })
                .map_err(|e| VaeError::BandedDecodeError(format!("GPU avgdown3d failed: {e}")))??;

            let mut d_add = GpuBuffer::<f32>::alloc(out_channels * b * out_w)
                .map_err(|e| VaeError::BandedDecodeError(e.to_string()))?;
            let spec_add = TileSpec::banded(s as u32, b as u32, out_w as u32, out_channels as u32)
                .map_err(|e| VaeError::BandedDecodeError(format!("tail add TileSpec: {e}")))?;
            kokorin_backend::add_f32(guard, &spec_add, &d_ds, &d_sc, &mut d_add, None)
                .map_err(|e| VaeError::BandedDecodeError(format!("GPU add failed: {e}")))?;
            d_add
        } else {
            // Final block: identity shortcut -> output = resnets(x) + x.
            let r_band = get_band(resnet_out, s, b, avg.out_channels, height, width, guard)?;
            let x_band = get_band(block_input, s, b, avg.in_channels, height, width, guard)?;
            let mut d_add = GpuBuffer::<f32>::alloc(out_channels * b * out_w)
                .map_err(|e| VaeError::BandedDecodeError(e.to_string()))?;
            let spec_add = TileSpec::banded(s as u32, b as u32, out_w as u32, out_channels as u32)
                .map_err(|e| VaeError::BandedDecodeError(format!("tail add TileSpec: {e}")))?;
            kokorin_backend::add_f32(guard, &spec_add, &r_band, &x_band, &mut d_add, None)
                .map_err(|e| VaeError::BandedDecodeError(format!("GPU add failed: {e}")))?;
            d_add
        };

        // The tail band is halo-free: packed [out_channels, b, out_w] with
        // valid rows at offset 0.
        put_band(
            &band_out,
            &mut dst,
            0,
            b,
            s,
            b,
            out_channels,
            out_h,
            out_w,
            guard,
        )?;

        scheduler
            .step_and_yield_hip(None)
            .map_err(|e| VaeError::BandedDecodeError(e.to_string()))?;
        s += b;
    }

    Ok((dst, out_h, out_w))
}

/// One guarded residual-block forward, mirroring `GpuResidualBlock::forward`
/// op-for-op (norm1+SiLU, conv1, norm2+SiLU, conv2, shortcut, add) with a
/// `TileSpec` per dispatch.
fn resnet_forward_guarded(
    resnet: &GpuResidualBlock,
    input: &GpuBuffer<f32>,
    output: &mut GpuBuffer<f32>,
    unit: &BoundedUnit,
    guard: &mut DispatchGuard,
) -> Result<(), VaeError> {
    let hw = unit.rows * unit.width;

    let mut d_norm1 = GpuBuffer::<f32>::alloc(resnet.in_channels * hw)
        .map_err(|e| VaeError::BandedDecodeError(e.to_string()))?;
    let spec = unit.spec(resnet.in_channels)?;
    guard
        .launch(&spec, || {
            resnet.norm1.forward(input, &mut d_norm1, hw, true)
        })
        .map_err(|e| VaeError::BandedDecodeError(format!("GPU rmsnorm failed: {e}")))??;

    let mut d_conv1 = GpuBuffer::<f32>::alloc(resnet.out_channels * hw)
        .map_err(|e| VaeError::BandedDecodeError(e.to_string()))?;
    let spec = unit.spec(resnet.out_channels)?;
    guard
        .launch(&spec, || {
            resnet
                .conv1
                .forward(&d_norm1, &mut d_conv1, unit.rows, unit.width)
        })
        .map_err(|e| VaeError::BandedDecodeError(format!("GPU conv failed: {e}")))??;

    let mut d_norm2 = GpuBuffer::<f32>::alloc(resnet.out_channels * hw)
        .map_err(|e| VaeError::BandedDecodeError(e.to_string()))?;
    let spec = unit.spec(resnet.out_channels)?;
    guard
        .launch(&spec, || {
            resnet.norm2.forward(&d_conv1, &mut d_norm2, hw, true)
        })
        .map_err(|e| VaeError::BandedDecodeError(format!("GPU rmsnorm failed: {e}")))??;

    guard
        .launch(&spec, || {
            resnet
                .conv2
                .forward(&d_norm2, output, unit.rows, unit.width)
        })
        .map_err(|e| VaeError::BandedDecodeError(format!("GPU conv failed: {e}")))??;

    // Residual add, in place (C = C + B): the decoder uses the same raw FFI
    // aliasing call; guarded like every other dispatch.
    if let Some(ref sc) = resnet.conv_shortcut {
        let mut d_sc = GpuBuffer::<f32>::alloc(resnet.out_channels * hw)
            .map_err(|e| VaeError::BandedDecodeError(e.to_string()))?;
        conv_forward_guarded(sc, input, &mut d_sc, unit, guard)?;
        add_inplace_guarded(output, &d_sc, &spec, guard)?;
    } else {
        add_inplace_guarded(output, input, &spec, guard)?;
    }

    Ok(())
}

/// Guarded in-place fp32 add `output += src` (the decoder's aliasing FFI call).
fn add_inplace_guarded(
    output: &mut GpuBuffer<f32>,
    src: &GpuBuffer<f32>,
    spec: &TileSpec,
    guard: &mut DispatchGuard,
) -> Result<(), VaeError> {
    guard
        .launch(spec, || {
            let status = unsafe {
                kokorin_backend::ffi::kokorin_hip_add_f32(
                    output.as_ptr(),
                    src.as_ptr(),
                    output.as_mut_ptr(),
                    spec.num_elements(),
                    std::ptr::null_mut(),
                )
            };
            kokorin_backend::ffi::check_hip_status(status, "kokorin_hip_add_f32")
        })
        .map_err(|e| VaeError::BandedDecodeError(format!("GPU add failed: {e}")))??;
    Ok(())
}

/// One guarded convolution forward through the shared [`GpuConv2d`].
fn conv_forward_guarded(
    conv: &GpuConv2d,
    input: &GpuBuffer<f32>,
    output: &mut GpuBuffer<f32>,
    unit: &BoundedUnit,
    guard: &mut DispatchGuard,
) -> Result<(), VaeError> {
    let spec = unit.spec(conv.out_channels)?;
    guard
        .launch(&spec, || conv.forward(input, output, unit.rows, unit.width))
        .map_err(|e| VaeError::BandedDecodeError(format!("GPU conv failed: {e}")))?
}
