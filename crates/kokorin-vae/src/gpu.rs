//! GPU-accelerated banded VAE decoder for Qwen-Image-2.1.
//!
//! Executes banded VAE decode directly on the GPU under bounded tile sizes
//! with periodic yield synchronization.
//!
//! Shared GPU wrappers used by decoder and encoder: [`GpuConv2d`],
//! [`GpuRmsNorm`], [`GpuResidualBlock`], [`GpuDownsamplerConv`],
//! [`GpuAvgDown3D`], and [`GpuMidAttention`].

use crate::banded::{compute_band_slices, extract_band_input};
use crate::clamp_pixels;
use crate::decoder::AutoencoderKLQwenImage21Decoder;
use crate::error::VaeError;
use crate::latents::{denorm_latents, unpack_latents};
use crate::layers::{AttentionBlock, AvgDown3D, DownsampleResample, DupUp3D, ResidualBlock};
use crate::ops::{Conv2d, RmsNorm};
use kokorin_backend::{DispatchGuard, GpuBuffer, TileSpec, YieldScheduler, BAND_MIN_RESOLUTION};

/// GPU buffers holding uploaded weights for a single Conv2d layer.
pub struct GpuConv2d {
    pub in_channels: usize,
    pub out_channels: usize,
    pub kernel_size: (usize, usize),
    pub stride: (usize, usize),
    pub padding: (usize, usize),
    pub weight: GpuBuffer<f32>,
    pub bias: Option<GpuBuffer<f32>>,
}

impl GpuConv2d {
    pub fn from_cpu(conv: &Conv2d) -> Result<Self, VaeError> {
        let weight = GpuBuffer::from_host_slice(&conv.weight).map_err(|e| {
            VaeError::BandedDecodeError(format!("GPU conv weight upload failed: {e}"))
        })?;
        let bias = match &conv.bias {
            Some(b) => Some(GpuBuffer::from_host_slice(b).map_err(|e| {
                VaeError::BandedDecodeError(format!("GPU conv bias upload failed: {e}"))
            })?),
            None => None,
        };
        Ok(Self {
            in_channels: conv.in_channels,
            out_channels: conv.out_channels,
            kernel_size: conv.kernel_size,
            stride: conv.stride,
            padding: conv.padding,
            weight,
            bias,
        })
    }

    pub fn forward(
        &self,
        input: &GpuBuffer<f32>,
        output: &mut GpuBuffer<f32>,
        height: usize,
        width: usize,
    ) -> Result<(), VaeError> {
        if self.kernel_size == (3, 3) && self.stride == (1, 1) && self.padding == (1, 1) {
            kokorin_backend::conv2d_3x3_pad1_f32(
                input,
                &self.weight,
                self.bias.as_ref(),
                output,
                self.in_channels,
                self.out_channels,
                height,
                width,
                None,
            )
            .map_err(|e| VaeError::BandedDecodeError(format!("GPU conv2d_3x3 failed: {e}")))?;
            Ok(())
        } else if self.kernel_size == (1, 1) && self.stride == (1, 1) && self.padding == (0, 0) {
            kokorin_backend::conv2d_1x1_f32(
                input,
                &self.weight,
                self.bias.as_ref(),
                output,
                self.in_channels,
                self.out_channels,
                height * width,
                None,
            )
            .map_err(|e| VaeError::BandedDecodeError(format!("GPU conv2d_1x1 failed: {e}")))?;
            Ok(())
        } else {
            Err(VaeError::BandedDecodeError(format!(
                "Unsupported GPU conv dimensions: kernel={:?}, stride={:?}, padding={:?}",
                self.kernel_size, self.stride, self.padding
            )))
        }
    }
}

/// GPU buffers holding uploaded weights for an RmsNorm layer.
pub struct GpuRmsNorm {
    pub channels: usize,
    pub gamma: GpuBuffer<f32>,
    pub bias: Option<GpuBuffer<f32>>,
    pub eps: f32,
}

impl GpuRmsNorm {
    pub fn from_cpu(norm: &RmsNorm) -> Result<Self, VaeError> {
        let gamma = GpuBuffer::from_host_slice(&norm.gamma).map_err(|e| {
            VaeError::BandedDecodeError(format!("GPU rmsnorm gamma upload failed: {e}"))
        })?;
        let bias = match &norm.bias {
            Some(b) => Some(GpuBuffer::from_host_slice(b).map_err(|e| {
                VaeError::BandedDecodeError(format!("GPU rmsnorm bias upload failed: {e}"))
            })?),
            None => None,
        };
        Ok(Self {
            channels: norm.channels,
            gamma,
            bias,
            eps: norm.eps,
        })
    }

    pub fn forward(
        &self,
        input: &GpuBuffer<f32>,
        output: &mut GpuBuffer<f32>,
        hw: usize,
        apply_silu: bool,
    ) -> Result<(), VaeError> {
        kokorin_backend::rmsnorm_f32(
            input,
            &self.gamma,
            self.bias.as_ref(),
            output,
            self.channels,
            hw,
            self.eps,
            apply_silu,
            None,
        )
        .map_err(|e| VaeError::BandedDecodeError(format!("GPU rmsnorm failed: {e}")))
    }
}

/// GPU representation of a ResidualBlock.
pub struct GpuResidualBlock {
    pub in_channels: usize,
    pub out_channels: usize,
    pub norm1: GpuRmsNorm,
    pub conv1: GpuConv2d,
    pub norm2: GpuRmsNorm,
    pub conv2: GpuConv2d,
    pub conv_shortcut: Option<GpuConv2d>,
}

impl GpuResidualBlock {
    pub fn from_cpu(res: &ResidualBlock) -> Result<Self, VaeError> {
        let norm1 = GpuRmsNorm::from_cpu(&res.norm1)?;
        let conv1 = GpuConv2d::from_cpu(&res.conv1)?;
        let norm2 = GpuRmsNorm::from_cpu(&res.norm2)?;
        let conv2 = GpuConv2d::from_cpu(&res.conv2)?;
        let conv_shortcut = match &res.conv_shortcut {
            Some(sc) => Some(GpuConv2d::from_cpu(sc)?),
            None => None,
        };
        Ok(Self {
            in_channels: res.in_channels,
            out_channels: res.out_channels,
            norm1,
            conv1,
            norm2,
            conv2,
            conv_shortcut,
        })
    }

    pub fn forward(
        &self,
        input: &GpuBuffer<f32>,
        output: &mut GpuBuffer<f32>,
        height: usize,
        width: usize,
    ) -> Result<(), VaeError> {
        let hw = height * width;

        // Allocate scratch buffers
        let mut d_norm1 = GpuBuffer::<f32>::alloc(self.in_channels * hw)
            .map_err(|e| VaeError::BandedDecodeError(e.to_string()))?;
        let mut d_conv1 = GpuBuffer::<f32>::alloc(self.out_channels * hw)
            .map_err(|e| VaeError::BandedDecodeError(e.to_string()))?;
        let mut d_norm2 = GpuBuffer::<f32>::alloc(self.out_channels * hw)
            .map_err(|e| VaeError::BandedDecodeError(e.to_string()))?;

        // 1. norm1 + silu
        self.norm1.forward(input, &mut d_norm1, hw, true)?;

        // 2. conv1
        self.conv1.forward(&d_norm1, &mut d_conv1, height, width)?;

        // 3. norm2 + silu
        self.norm2.forward(&d_conv1, &mut d_norm2, hw, true)?;

        // 4. conv2 into output
        self.conv2.forward(&d_norm2, output, height, width)?;

        // 5. Add shortcut
        if let Some(ref sc) = self.conv_shortcut {
            let mut d_sc = GpuBuffer::<f32>::alloc(self.out_channels * hw)
                .map_err(|e| VaeError::BandedDecodeError(e.to_string()))?;
            sc.forward(input, &mut d_sc, height, width)?;
            unsafe {
                kokorin_backend::ffi::kokorin_hip_add_f32(
                    output.as_ptr(),
                    d_sc.as_ptr(),
                    output.as_mut_ptr(),
                    self.out_channels * hw,
                    std::ptr::null_mut(),
                );
            }
        } else {
            unsafe {
                kokorin_backend::ffi::kokorin_hip_add_f32(
                    output.as_ptr(),
                    input.as_ptr(),
                    output.as_mut_ptr(),
                    self.out_channels * hw,
                    std::ptr::null_mut(),
                );
            }
        }

        Ok(())
    }
}

/// GPU buffers for the encoder's stride-2 downsampler convolution
/// (`DownsampleResample`: ZeroPad2d(0, 1, 0, 1) + conv 3x3 stride 2 pad 0).
///
/// Device-resident path: the convolution itself runs on the device via
/// `kokorin_backend::conv2d_3x3_stride2_f32`, avoiding the
/// `combine_down_block_host` host round trip.
pub struct GpuDownsamplerConv {
    pub channels: usize,
    pub weight: GpuBuffer<f32>,
    pub bias: Option<GpuBuffer<f32>>,
}

impl GpuDownsamplerConv {
    pub fn from_cpu(ds: &DownsampleResample) -> Result<Self, VaeError> {
        let weight = GpuBuffer::from_host_slice(&ds.conv.weight).map_err(|e| {
            VaeError::BandedDecodeError(format!("GPU downsampler weight upload failed: {e}"))
        })?;
        let bias = match &ds.conv.bias {
            Some(b) => Some(GpuBuffer::from_host_slice(b).map_err(|e| {
                VaeError::BandedDecodeError(format!("GPU downsampler bias upload failed: {e}"))
            })?),
            None => None,
        };
        Ok(Self {
            channels: ds.channels,
            weight,
            bias,
        })
    }

    /// One band forward: `input` holds the frame's contiguous rows
    /// `[2*s, 2*s + 2*b + 1)` (odd `in_rows` interior band, even = frame
    /// bottom); `output` receives `[channels, in_rows/2, width/2]`.
    /// Plain launch — the caller carries the `DispatchGuard` + banded
    /// `TileSpec` (same contract as [`GpuConv2d::forward`]).
    pub fn forward_band(
        &self,
        input: &GpuBuffer<f32>,
        output: &mut GpuBuffer<f32>,
        in_rows: usize,
        width: usize,
    ) -> Result<(), VaeError> {
        kokorin_backend::conv2d_3x3_stride2_f32(
            input,
            &self.weight,
            self.bias.as_ref(),
            output,
            self.channels,
            self.channels,
            in_rows,
            width,
            None,
        )
        .map_err(|e| VaeError::BandedDecodeError(format!("GPU stride-2 conv failed: {e}")))
    }
}

/// Geometry-only GPU mirror of [`AvgDown3D`] (the shortcut owns no weights).
#[derive(Clone, Copy, Debug)]
pub struct GpuAvgDown3D {
    pub in_channels: usize,
    pub out_channels: usize,
    pub factor_t: usize,
    pub factor_s: usize,
    pub group_size: usize,
}

impl GpuAvgDown3D {
    pub fn from_cpu(avg: &AvgDown3D) -> Self {
        Self {
            in_channels: avg.in_channels,
            out_channels: avg.out_channels,
            factor_t: avg.factor_t,
            factor_s: avg.factor_s,
            group_size: avg.group_size,
        }
    }

    /// One band forward: `input` holds the frame's even-count rows
    /// `[2*s, 2*s + 2*b)`; `output` receives
    /// `[out_channels, in_rows/2, width/2]`. The identity shortcut
    /// (final block, `factor_t = factor_s = 1`) is NOT handled here — it is
    /// an exact channel-wise copy and the block tail implements it with the
    /// guarded `add_f32` residual instead (no kernel of its own).
    pub fn forward_band(
        &self,
        input: &GpuBuffer<f32>,
        output: &mut GpuBuffer<f32>,
        in_rows: usize,
        width: usize,
    ) -> Result<(), VaeError> {
        if self.factor_t == 1 && self.factor_s == 1 && self.group_size == 1 {
            return Err(VaeError::BandedDecodeError(
                "GpuAvgDown3D::forward_band called on the identity shortcut; \
                 use the guarded add_f32 residual"
                    .to_string(),
            ));
        }
        kokorin_backend::avgdown3d_f32(
            input,
            output,
            self.in_channels,
            self.out_channels,
            self.group_size,
            self.factor_t,
            in_rows,
            width,
            None,
        )
        .map_err(|e| VaeError::BandedDecodeError(format!("GPU avgdown3d failed: {e}")))
    }
}

/// Largest query-token band of the planar SDPA: the S scratch stays
/// `<= 127 * N` fp32 (33 MB at N = 16640, far under the 64M-element dispatch
/// cap) and every launch keeps `rows < BAND_MIN_RESOLUTION`.
pub const VAE_SDPA_QBAND: usize = 127;

/// Frame-row band used for the per-pixel passes (norm / 1x1 convs / residual
/// add) of [`GpuMidAttention`] when the frame is at or above the ring-safety
/// bound; below it the whole frame is one unit.
const ATTN_FRAME_BAND_ROWS: usize = 64;

/// GPU representation of an `AttentionBlock`
/// (`norm -> to_qkv 1x1 -> planar SDPA -> proj 1x1 -> residual add`).
///
/// Runs entirely on device-resident activations — no host round trip.
/// Every dispatch is guarded: the per-pixel passes run full-frame below the
/// ring-safety bound or on frame-row bands; the SDPA runs in query-token
/// bands of `VAE_SDPA_QBAND` tokens with a `TileSpec::banded` per launch.
pub struct GpuMidAttention {
    pub dim: usize,
    pub norm: GpuRmsNorm,
    pub to_qkv: GpuConv2d,
    pub proj: GpuConv2d,
}

impl GpuMidAttention {
    pub fn from_cpu(attn: &AttentionBlock) -> Result<Self, VaeError> {
        Ok(Self {
            dim: attn.dim,
            norm: GpuRmsNorm::from_cpu(&attn.norm)?,
            to_qkv: GpuConv2d::from_cpu(&attn.to_qkv)?,
            proj: GpuConv2d::from_cpu(&attn.proj)?,
        })
    }

    /// Full-tensor forward on device-resident activations. `input` and
    /// `output` are planar `[dim, height * width]`; `input` is read for the
    /// norm AND the residual add, so the buffers must be distinct. The
    /// scheduler steps (and yields) once per band unit.
    #[allow(clippy::too_many_lines)]
    pub fn forward(
        &self,
        guard: &mut DispatchGuard,
        scheduler: &mut YieldScheduler,
        input: &GpuBuffer<f32>,
        output: &mut GpuBuffer<f32>,
        height: usize,
        width: usize,
    ) -> Result<(), VaeError> {
        let n = height.checked_mul(width).ok_or_else(|| {
            VaeError::BandedDecodeError("mid attention: height * width overflows".to_string())
        })?;
        let dim = self.dim;
        let plane = dim.checked_mul(n).ok_or_else(|| {
            VaeError::BandedDecodeError("mid attention: dim * n overflows".to_string())
        })?;
        if input.len() < plane || output.len() < plane {
            return Err(VaeError::InvalidShape {
                key: "mid_attention_input".to_string(),
                expected: format!("{plane} elements (dim {dim} x n {n})"),
                actual: format!("{} / {} elements", input.len(), output.len()),
            });
        }

        let scale = 1.0f32 / (dim as f32).sqrt();
        let qband = VAE_SDPA_QBAND.min(n);
        let banded_frame = height >= BAND_MIN_RESOLUTION as usize;
        let fb = if banded_frame {
            ATTN_FRAME_BAND_ROWS.min(height)
        } else {
            height
        };

        // Frame-row units (halo 0). Below the ring-safety bound the whole
        // frame is one unit and the per-pixel passes run directly on the
        // resident buffers (no band copies).
        let mut units = Vec::new();
        {
            let mut r = 0;
            while r < height {
                let rows = fb.min(height - r);
                units.push((r, rows));
                r += rows;
            }
        }
        let unit_spec = |r0: usize, rows: usize, channels: usize| -> Result<TileSpec, VaeError> {
            let spec = if banded_frame {
                TileSpec::banded(r0 as u32, rows as u32, width as u32, channels as u32)
            } else {
                TileSpec::full_frame(height as u32, width as u32, channels as u32)
            };
            spec.map_err(|e| VaeError::BandedDecodeError(format!("mid attention TileSpec: {e}")))
        };

        // Scratch sized for the largest frame band (token-plane scratch is
        // sized for the largest SDPA band below).
        let mut d_norm = GpuBuffer::<f32>::alloc(dim * fb * width)
            .map_err(|e| VaeError::BandedDecodeError(e.to_string()))?;
        let mut d_in_band = if banded_frame {
            Some(
                GpuBuffer::<f32>::alloc(dim * fb * width)
                    .map_err(|e| VaeError::BandedDecodeError(e.to_string()))?,
            )
        } else {
            None
        };
        let mut d_qkv_band = if banded_frame {
            Some(
                GpuBuffer::<f32>::alloc(3 * dim * fb * width)
                    .map_err(|e| VaeError::BandedDecodeError(e.to_string()))?,
            )
        } else {
            None
        };
        let mut d_attn_band = if banded_frame {
            Some(
                GpuBuffer::<f32>::alloc(dim * fb * width)
                    .map_err(|e| VaeError::BandedDecodeError(e.to_string()))?,
            )
        } else {
            None
        };

        let mut d_qkv = GpuBuffer::<f32>::alloc(3 * dim * n)
            .map_err(|e| VaeError::BandedDecodeError(e.to_string()))?;
        let mut d_attn = GpuBuffer::<f32>::alloc(dim * n)
            .map_err(|e| VaeError::BandedDecodeError(e.to_string()))?;
        let mut d_s = GpuBuffer::<f32>::alloc(qband * n)
            .map_err(|e| VaeError::BandedDecodeError(e.to_string()))?;
        let mut d_attn_tok = GpuBuffer::<f32>::alloc(dim * qband)
            .map_err(|e| VaeError::BandedDecodeError(e.to_string()))?;

        // Pass 1: per-pixel RMSNorm + to_qkv (1x1) over the frame units,
        // scattered into the full d_qkv plane [3*dim, n].
        for &(r0, rows) in &units {
            let unit_hw = rows * width;
            let spec = unit_spec(r0, rows, dim)?;
            if banded_frame {
                let d_in = d_in_band.as_mut().expect("frame band input scratch");
                let d_qkv_b = d_qkv_band.as_mut().expect("frame band qkv scratch");
                guard
                    .launch(&spec, || {
                        kokorin_backend::band_extract_f32(
                            input, d_in, r0, rows, dim, height, width, None,
                        )
                    })
                    .map_err(|e| {
                        VaeError::BandedDecodeError(format!("band extract failed: {e}"))
                    })??;
                guard
                    .launch(&spec, || {
                        self.norm.forward(d_in, &mut d_norm, unit_hw, false)
                    })
                    .map_err(|e| {
                        VaeError::BandedDecodeError(format!("GPU rmsnorm failed: {e}"))
                    })??;
                guard
                    .launch(&spec, || self.to_qkv.forward(&d_norm, d_qkv_b, rows, width))
                    .map_err(|e| VaeError::BandedDecodeError(format!("GPU conv failed: {e}")))??;
                let spec_sc = unit_spec(r0, rows, 3 * dim)?;
                guard
                    .launch(&spec_sc, || {
                        kokorin_backend::band_scatter_f32(
                            d_qkv_b,
                            0,
                            rows,
                            &mut d_qkv,
                            r0,
                            rows,
                            3 * dim,
                            height,
                            width,
                            None,
                        )
                    })
                    .map_err(|e| {
                        VaeError::BandedDecodeError(format!("band scatter failed: {e}"))
                    })??;
            } else {
                guard
                    .launch(&spec, || {
                        self.norm.forward(input, &mut d_norm, unit_hw, false)
                    })
                    .map_err(|e| {
                        VaeError::BandedDecodeError(format!("GPU rmsnorm failed: {e}"))
                    })??;
                guard
                    .launch(&spec, || {
                        self.to_qkv.forward(&d_norm, &mut d_qkv, rows, width)
                    })
                    .map_err(|e| VaeError::BandedDecodeError(format!("GPU conv failed: {e}")))??;
            }
            scheduler
                .step_and_yield_hip(None)
                .map_err(|e| VaeError::BandedDecodeError(e.to_string()))?;
        }

        // Pass 2: planar SDPA in query-token bands of <= 127 tokens. K and V
        // read their sections of d_qkv by pointer offset; S is one reusable
        // [qband, n] scratch.
        let k_offset = dim * n;
        let v_offset = 2 * dim * n;
        let mut q0 = 0;
        while q0 < n {
            let rows = qband.min(n - q0);
            let spec = TileSpec::banded(q0 as u32, rows as u32, n as u32, 1)
                .map_err(|e| VaeError::BandedDecodeError(format!("SDPA band TileSpec: {e}")))?;
            let spec_pv = TileSpec::banded(q0 as u32, rows as u32, dim as u32, 1)
                .map_err(|e| VaeError::BandedDecodeError(format!("SDPA band TileSpec: {e}")))?;
            // The PV band output is the token-plane band [dim, rows] of
            // d_attn [dim, n]: a scatter with plane width 1.
            let spec_sc = TileSpec::banded(q0 as u32, rows as u32, 1, dim as u32)
                .map_err(|e| VaeError::BandedDecodeError(format!("SDPA band TileSpec: {e}")))?;
            guard
                .launch(&spec, || {
                    kokorin_backend::vae_attn_qk_band_f32(
                        &d_qkv, q0, k_offset, &mut d_s, dim, n, rows, scale, None,
                    )
                })
                .map_err(|e| VaeError::BandedDecodeError(format!("SDPA qk failed: {e}")))??;
            guard
                .launch(&spec, || {
                    kokorin_backend::vae_attn_softmax_inplace_f32(&mut d_s, rows, n, None)
                })
                .map_err(|e| VaeError::BandedDecodeError(format!("SDPA softmax failed: {e}")))??;
            guard
                .launch(&spec_pv, || {
                    kokorin_backend::vae_attn_pv_band_f32(
                        &d_s,
                        &d_qkv,
                        v_offset,
                        &mut d_attn_tok,
                        dim,
                        n,
                        rows,
                        None,
                    )
                })
                .map_err(|e| VaeError::BandedDecodeError(format!("SDPA pv failed: {e}")))??;
            guard
                .launch(&spec_sc, || {
                    kokorin_backend::band_scatter_f32(
                        &d_attn_tok,
                        0,
                        rows,
                        &mut d_attn,
                        q0,
                        rows,
                        dim,
                        n,
                        1,
                        None,
                    )
                })
                .map_err(|e| VaeError::BandedDecodeError(format!("band scatter failed: {e}")))??;
            scheduler
                .step_and_yield_hip(None)
                .map_err(|e| VaeError::BandedDecodeError(e.to_string()))?;
            q0 += rows;
        }

        // Pass 3: proj (1x1) + residual add over the frame units, scattered
        // into `output`. d_norm is dead scratch by now and is reused as the
        // single-unit proj buffer.
        let mut d_out_band = if banded_frame {
            Some(
                GpuBuffer::<f32>::alloc(dim * fb * width)
                    .map_err(|e| VaeError::BandedDecodeError(e.to_string()))?,
            )
        } else {
            None
        };
        for &(r0, rows) in &units {
            let spec = unit_spec(r0, rows, dim)?;
            if banded_frame {
                let d_in = d_in_band.as_mut().expect("frame band input scratch");
                let d_attn_b = d_attn_band.as_mut().expect("frame band attention scratch");
                guard
                    .launch(&spec, || {
                        kokorin_backend::band_extract_f32(
                            &d_attn, d_attn_b, r0, rows, dim, height, width, None,
                        )
                    })
                    .map_err(|e| {
                        VaeError::BandedDecodeError(format!("band extract failed: {e}"))
                    })??;
                guard
                    .launch(&spec, || {
                        self.proj.forward(d_attn_b, &mut d_norm, rows, width)
                    })
                    .map_err(|e| VaeError::BandedDecodeError(format!("GPU conv failed: {e}")))??;
                guard
                    .launch(&spec, || {
                        kokorin_backend::band_extract_f32(
                            input, d_in, r0, rows, dim, height, width, None,
                        )
                    })
                    .map_err(|e| {
                        VaeError::BandedDecodeError(format!("band extract failed: {e}"))
                    })??;
                let d_out_b = d_out_band.as_mut().expect("frame band output scratch");
                kokorin_backend::add_f32(guard, &spec, d_in, &d_norm, d_out_b, None)
                    .map_err(|e| VaeError::BandedDecodeError(format!("GPU add failed: {e}")))?;
                let out_buf = &mut *output;
                let spec_sc = unit_spec(r0, rows, dim)?;
                guard
                    .launch(&spec_sc, || {
                        kokorin_backend::band_scatter_f32(
                            d_out_b, 0, rows, out_buf, r0, rows, dim, height, width, None,
                        )
                    })
                    .map_err(|e| {
                        VaeError::BandedDecodeError(format!("band scatter failed: {e}"))
                    })??;
            } else {
                guard
                    .launch(&spec, || {
                        self.proj.forward(&d_attn, &mut d_norm, rows, width)
                    })
                    .map_err(|e| VaeError::BandedDecodeError(format!("GPU conv failed: {e}")))??;
                let out_buf = &mut *output;
                kokorin_backend::add_f32(guard, &spec, input, &d_norm, out_buf, None)
                    .map_err(|e| VaeError::BandedDecodeError(format!("GPU add failed: {e}")))?;
            }
            scheduler
                .step_and_yield_hip(None)
                .map_err(|e| VaeError::BandedDecodeError(e.to_string()))?;
        }

        Ok(())
    }
}

/// GPU representation of an UpBlock.
pub struct GpuUpBlock {
    pub resnets: Vec<GpuResidualBlock>,
    pub upsampler_conv: Option<GpuConv2d>,
    pub avg_shortcut: Option<DupUp3D>,
}

/// Complete GPU VAE decoder context (weights resident on the device).
///
/// Built once at load time (by `VaeDecoderLoadJob`) and reused: `decode_gpu`
/// consumes `&GpuVaeDecoder` instead of building a fresh `from_cpu` copy per
/// call. The latent normalization
/// statistics ride alongside the device buffers, mirroring `GpuVaeEncoder`.
pub struct GpuVaeDecoder {
    pub post_quant_conv: GpuConv2d,
    pub conv_in: GpuConv2d,
    pub mid_resnets: (GpuResidualBlock, GpuResidualBlock),
    pub up_blocks: Vec<GpuUpBlock>,
    pub norm_out: GpuRmsNorm,
    pub conv_out: GpuConv2d,
    /// Mid-block self-attention on the device ([`GpuMidAttention`]).
    pub mid_attention: GpuMidAttention,
    pub latents_mean: Vec<f32>,
    pub latents_std: Vec<f32>,
    /// Kernel dispatches the mid-attention `DispatchGuard` counted during
    /// the last `decode_gpu` call. (The remaining decode stages dispatch
    /// unguarded; this field keeps the attention's count visible instead of
    /// silently dropping it.)
    pub dispatch_count: std::cell::Cell<u64>,
}

impl GpuVaeDecoder {
    pub fn from_cpu(decoder: &AutoencoderKLQwenImage21Decoder) -> Result<Self, VaeError> {
        let post_quant_conv = GpuConv2d::from_cpu(&decoder.post_quant_conv)?;
        let conv_in = GpuConv2d::from_cpu(&decoder.conv_in)?;
        let mid_resnet0 = GpuResidualBlock::from_cpu(&decoder.mid_resnets.0)?;
        let mid_resnet1 = GpuResidualBlock::from_cpu(&decoder.mid_resnets.1)?;

        let mut up_blocks = Vec::new();
        for ub in &decoder.up_blocks {
            let mut resnets = Vec::new();
            for r in &ub.resnets {
                resnets.push(GpuResidualBlock::from_cpu(r)?);
            }
            let upsampler_conv = match &ub.upsampler {
                Some(ups) => Some(GpuConv2d::from_cpu(&ups.conv)?),
                None => None,
            };
            up_blocks.push(GpuUpBlock {
                resnets,
                upsampler_conv,
                avg_shortcut: ub.avg_shortcut.clone(),
            });
        }

        let norm_out = GpuRmsNorm::from_cpu(&decoder.norm_out)?;
        let conv_out = GpuConv2d::from_cpu(&decoder.conv_out)?;
        let mid_attention = GpuMidAttention::from_cpu(&decoder.mid_attention)?;

        Ok(Self {
            post_quant_conv,
            conv_in,
            mid_resnets: (mid_resnet0, mid_resnet1),
            up_blocks,
            norm_out,
            conv_out,
            mid_attention,
            latents_mean: decoder.latents_mean.clone(),
            latents_std: decoder.latents_std.clone(),
            dispatch_count: std::cell::Cell::new(0),
        })
    }

    /// Executes full end-to-end VAE decode on GPU with ring-safety compliant
    /// banded dispatches, using the ALREADY-RESIDENT weights of `self`.
    pub fn decode_gpu(
        &self,
        packed_latents: &[f32],
        height: u32,
        width: u32,
        band_rows: usize,
    ) -> Result<Vec<f32>, VaeError> {
        if height == 0 || width == 0 || !height.is_multiple_of(32) || !width.is_multiple_of(32) {
            return Err(VaeError::InvalidLatentDimensions { height, width });
        }

        let hh = 2 * (height as usize / 32);
        let ww = 2 * (width as usize / 32);
        let channels = self.post_quant_conv.in_channels;

        // 1. Unpack & denormalize on CPU (takes < 1ms)
        let mut z = unpack_latents(packed_latents, 1, channels, height, width)?;
        denorm_latents(
            &mut z,
            &self.latents_mean,
            &self.latents_std,
            channels,
            hh * ww,
        )?;

        // 2. The weights are already resident (`self`); no per-call upload.
        let gpu = self;

        let mut yield_sched = YieldScheduler::default();

        // 3. post_quant_conv on GPU
        let d_z = GpuBuffer::from_host_slice(&z)
            .map_err(|e| VaeError::BandedDecodeError(e.to_string()))?;
        let mut d_z_post = GpuBuffer::<f32>::alloc(gpu.post_quant_conv.out_channels * hh * ww)
            .map_err(|e| VaeError::BandedDecodeError(e.to_string()))?;
        gpu.post_quant_conv.forward(&d_z, &mut d_z_post, hh, ww)?;
        drop(d_z);

        // 4. conv_in + mid_block: run at latent resolution (hh=52, ww=76, height 52 < 128 is ring-safe)
        let mut d_x = GpuBuffer::<f32>::alloc(gpu.conv_in.out_channels * hh * ww)
            .map_err(|e| VaeError::BandedDecodeError(e.to_string()))?;
        gpu.conv_in.forward(&d_z_post, &mut d_x, hh, ww)?;
        drop(d_z_post);

        // mid_resnet0
        let mut d_mid0 = GpuBuffer::<f32>::alloc(gpu.mid_resnets.0.out_channels * hh * ww)
            .map_err(|e| VaeError::BandedDecodeError(e.to_string()))?;
        gpu.mid_resnets.0.forward(&d_x, &mut d_mid0, hh, ww)?;

        // mid_attention: device-resident planar SDPA on d_mid0 (3952 tokens
        // at the reference class -> ~32 banded launches; no host round trip).
        let mut d_mid_attn = GpuBuffer::<f32>::alloc(gpu.mid_resnets.0.out_channels * hh * ww)
            .map_err(|e| VaeError::BandedDecodeError(e.to_string()))?;
        let mut attn_guard = DispatchGuard::new();
        gpu.mid_attention.forward(
            &mut attn_guard,
            &mut yield_sched,
            &d_mid0,
            &mut d_mid_attn,
            hh,
            ww,
        )?;
        gpu.dispatch_count.set(attn_guard.dispatch_count());
        drop(d_mid0);

        // mid_resnet1
        gpu.mid_resnets.1.forward(&d_mid_attn, &mut d_x, hh, ww)?;
        drop(d_mid_attn);

        // Current host tensor representing state after mid block
        let mut host_x = d_x
            .to_vec()
            .map_err(|e| VaeError::BandedDecodeError(e.to_string()))?;
        drop(d_x);

        let mut cur_h = hh;
        let mut cur_w = ww;
        let band_min_resolution = 128;

        // 5. UpBlocks loop
        for ub in &gpu.up_blocks {
            let host_x_copy = if ub.avg_shortcut.is_some() {
                Some(host_x.clone())
            } else {
                None
            };
            let h = cur_h;
            let w = cur_w;

            for resnet in &ub.resnets {
                if h >= band_min_resolution {
                    let out_channels = resnet.out_channels;
                    let mut out = vec![0.0f32; out_channels * h * w];
                    let slices = compute_band_slices(h, band_rows, 2);

                    for slice in &slices {
                        let xb = extract_band_input(&host_x, slice, w, resnet.in_channels)?;
                        let in_rows = slice.input_rows();

                        let d_xb = GpuBuffer::from_host_slice(&xb)
                            .map_err(|e| VaeError::BandedDecodeError(e.to_string()))?;
                        let mut d_band_out = GpuBuffer::<f32>::alloc(out_channels * in_rows * w)
                            .map_err(|e| VaeError::BandedDecodeError(e.to_string()))?;

                        resnet.forward(&d_xb, &mut d_band_out, in_rows, w)?;
                        let band_out = d_band_out
                            .to_vec()
                            .map_err(|e| VaeError::BandedDecodeError(e.to_string()))?;

                        let in_band_hw = in_rows * w;
                        let out_full_hw = h * w;
                        let valid_len = slice.output_rows() * w;

                        for c in 0..out_channels {
                            let src_offset = c * in_band_hw + slice.halo_top * w;
                            let dst_offset = c * out_full_hw + slice.out_start_row * w;
                            out[dst_offset..dst_offset + valid_len]
                                .copy_from_slice(&band_out[src_offset..src_offset + valid_len]);
                        }

                        yield_sched
                            .step_and_yield_hip(None)
                            .map_err(|e| VaeError::BandedDecodeError(e.to_string()))?;
                    }
                    host_x = out;
                } else {
                    let in_len = resnet.in_channels * h * w;
                    let out_len = resnet.out_channels * h * w;
                    let d_in = GpuBuffer::from_host_slice(&host_x[..in_len])
                        .map_err(|e| VaeError::BandedDecodeError(e.to_string()))?;
                    let mut d_out = GpuBuffer::<f32>::alloc(out_len)
                        .map_err(|e| VaeError::BandedDecodeError(e.to_string()))?;
                    resnet.forward(&d_in, &mut d_out, h, w)?;
                    host_x = d_out
                        .to_vec()
                        .map_err(|e| VaeError::BandedDecodeError(e.to_string()))?;
                }
            }

            if let Some(ref ups_conv) = ub.upsampler_conv {
                let h_out = h * 2;
                let w_out = w * 2;

                if h_out >= band_min_resolution {
                    let out_channels = ups_conv.out_channels;
                    let mut out = vec![0.0f32; out_channels * h_out * w_out];
                    let slices = compute_band_slices(h, band_rows, 1);

                    for slice in &slices {
                        let xb = extract_band_input(&host_x, slice, w, ups_conv.in_channels)?;
                        let in_rows = slice.input_rows();

                        let d_xb = GpuBuffer::from_host_slice(&xb)
                            .map_err(|e| VaeError::BandedDecodeError(e.to_string()))?;
                        let mut d_up2x =
                            GpuBuffer::<f32>::alloc(ups_conv.in_channels * (in_rows * 2) * w_out)
                                .map_err(|e| VaeError::BandedDecodeError(e.to_string()))?;
                        kokorin_backend::upsample2x_f32(
                            &d_xb,
                            &mut d_up2x,
                            ups_conv.in_channels,
                            in_rows,
                            w,
                            None,
                        )
                        .map_err(|e| VaeError::BandedDecodeError(e.to_string()))?;

                        let mut d_band_out =
                            GpuBuffer::<f32>::alloc(out_channels * (in_rows * 2) * w_out)
                                .map_err(|e| VaeError::BandedDecodeError(e.to_string()))?;
                        ups_conv.forward(&d_up2x, &mut d_band_out, in_rows * 2, w_out)?;

                        let band_out = d_band_out
                            .to_vec()
                            .map_err(|e| VaeError::BandedDecodeError(e.to_string()))?;

                        let band_out_h = 2 * in_rows;
                        let band_out_hw = band_out_h * w_out;
                        let full_out_hw = h_out * w_out;

                        let valid_start_row = 2 * slice.halo_top;
                        let valid_rows = 2 * slice.output_rows();
                        let valid_len = valid_rows * w_out;
                        let dst_start_row = 2 * slice.out_start_row;

                        for c in 0..out_channels {
                            let src_offset = c * band_out_hw + valid_start_row * w_out;
                            let dst_offset = c * full_out_hw + dst_start_row * w_out;
                            out[dst_offset..dst_offset + valid_len]
                                .copy_from_slice(&band_out[src_offset..src_offset + valid_len]);
                        }

                        yield_sched
                            .step_and_yield_hip(None)
                            .map_err(|e| VaeError::BandedDecodeError(e.to_string()))?;
                    }
                    host_x = out;
                } else {
                    let d_in = GpuBuffer::from_host_slice(&host_x)
                        .map_err(|e| VaeError::BandedDecodeError(e.to_string()))?;
                    let mut d_up = GpuBuffer::<f32>::alloc(ups_conv.in_channels * h_out * w_out)
                        .map_err(|e| VaeError::BandedDecodeError(e.to_string()))?;
                    kokorin_backend::upsample2x_f32(
                        &d_in,
                        &mut d_up,
                        ups_conv.in_channels,
                        h,
                        w,
                        None,
                    )
                    .map_err(|e| VaeError::BandedDecodeError(e.to_string()))?;
                    let mut d_out = GpuBuffer::<f32>::alloc(ups_conv.out_channels * h_out * w_out)
                        .map_err(|e| VaeError::BandedDecodeError(e.to_string()))?;
                    ups_conv.forward(&d_up, &mut d_out, h_out, w_out)?;
                    host_x = d_out
                        .to_vec()
                        .map_err(|e| VaeError::BandedDecodeError(e.to_string()))?;
                }
                cur_h = h_out;
                cur_w = w_out;
            }

            if let Some(ref shortcut) = ub.avg_shortcut {
                let h_out = cur_h;
                let w_out = cur_w;
                let in_x = host_x_copy.as_ref().unwrap();

                if h_out >= band_min_resolution {
                    let slices = compute_band_slices(h, band_rows, 0);
                    let full_out_hw = h_out * w_out;

                    for slice in &slices {
                        let xb = extract_band_input(in_x, slice, w, shortcut.in_channels)?;
                        let in_rows = slice.input_rows();

                        let d_xb = GpuBuffer::from_host_slice(&xb)
                            .map_err(|e| VaeError::BandedDecodeError(e.to_string()))?;
                        let mut d_sc =
                            GpuBuffer::<f32>::alloc(shortcut.out_channels * (in_rows * 2) * w_out)
                                .map_err(|e| VaeError::BandedDecodeError(e.to_string()))?;

                        kokorin_backend::dupup3d_f32(
                            &d_xb,
                            &mut d_sc,
                            shortcut.in_channels,
                            shortcut.out_channels,
                            in_rows,
                            w,
                            shortcut.factor_s,
                            shortcut.factor_t,
                            shortcut.repeats,
                            None,
                        )
                        .map_err(|e| VaeError::BandedDecodeError(e.to_string()))?;

                        let sc_band = d_sc
                            .to_vec()
                            .map_err(|e| VaeError::BandedDecodeError(e.to_string()))?;

                        let band_h = 2 * in_rows;
                        let band_hw = band_h * w_out;
                        let dst_start_row = 2 * slice.out_start_row;

                        for c in 0..shortcut.out_channels {
                            let src_offset = c * band_hw;
                            let dst_offset = c * full_out_hw + dst_start_row * w_out;
                            for i in 0..band_hw {
                                host_x[dst_offset + i] += sc_band[src_offset + i];
                            }
                        }
                    }
                } else {
                    let sc = shortcut.forward(in_x, h, w)?;
                    for (a, b) in host_x.iter_mut().zip(sc.iter()) {
                        *a += *b;
                    }
                }
            }
        }

        // 6. Head: norm_out + silu + conv_out
        let h = cur_h;
        let w = cur_w;

        let out = if h >= band_min_resolution {
            let out_channels = gpu.conv_out.out_channels;
            let mut out = vec![0.0f32; out_channels * h * w];
            let slices = compute_band_slices(h, band_rows, 1);

            for slice in &slices {
                let xb = extract_band_input(&host_x, slice, w, gpu.norm_out.channels)?;
                let in_rows = slice.input_rows();
                let in_hw = in_rows * w;

                let d_xb = GpuBuffer::from_host_slice(&xb)
                    .map_err(|e| VaeError::BandedDecodeError(e.to_string()))?;
                let mut d_norm = GpuBuffer::<f32>::alloc(gpu.norm_out.channels * in_hw)
                    .map_err(|e| VaeError::BandedDecodeError(e.to_string()))?;
                gpu.norm_out.forward(&d_xb, &mut d_norm, in_hw, true)?;

                let mut d_conv_out = GpuBuffer::<f32>::alloc(out_channels * in_hw)
                    .map_err(|e| VaeError::BandedDecodeError(e.to_string()))?;
                gpu.conv_out.forward(&d_norm, &mut d_conv_out, in_rows, w)?;

                let band_out = d_conv_out
                    .to_vec()
                    .map_err(|e| VaeError::BandedDecodeError(e.to_string()))?;

                let in_band_hw = in_rows * w;
                let out_full_hw = h * w;
                let valid_len = slice.output_rows() * w;

                for c in 0..out_channels {
                    let src_offset = c * in_band_hw + slice.halo_top * w;
                    let dst_offset = c * out_full_hw + slice.out_start_row * w;
                    out[dst_offset..dst_offset + valid_len]
                        .copy_from_slice(&band_out[src_offset..src_offset + valid_len]);
                }

                yield_sched
                    .step_and_yield_hip(None)
                    .map_err(|e| VaeError::BandedDecodeError(e.to_string()))?;
            }
            out
        } else {
            let in_hw = h * w;
            let d_in = GpuBuffer::from_host_slice(&host_x)
                .map_err(|e| VaeError::BandedDecodeError(e.to_string()))?;
            let mut d_norm = GpuBuffer::<f32>::alloc(gpu.norm_out.channels * in_hw)
                .map_err(|e| VaeError::BandedDecodeError(e.to_string()))?;
            gpu.norm_out.forward(&d_in, &mut d_norm, in_hw, true)?;
            let mut d_out = GpuBuffer::<f32>::alloc(gpu.conv_out.out_channels * in_hw)
                .map_err(|e| VaeError::BandedDecodeError(e.to_string()))?;
            gpu.conv_out.forward(&d_norm, &mut d_out, h, w)?;
            d_out
                .to_vec()
                .map_err(|e| VaeError::BandedDecodeError(e.to_string()))?
        };

        let mut img = out;
        clamp_pixels(&mut img, -1.0, 1.0);
        Ok(img)
    }
}
