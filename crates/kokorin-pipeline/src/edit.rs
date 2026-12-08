//! Multi-Ref (1..10) Edit Mode Pipeline for Qwen-Image-2.1.
//!
//! Orchestrates:
//! - Multi-reference image ingestion (1..10 images with strict bounds validation).
//! - Reference preprocessing parity with diffusers `QwenImage21Pipeline`: per-reference
//!   exact-size LANCZOS resize to `calculate_dimensions(output_resolution², w/h)`
//!   dimensions (multiples of 32), on top of the white-composite + 1024-thumbnail
//!   flatten done once at decode time (`kokorin-jobs::media::flatten_rgba`).
//! - Order-sensitive SHA-256 digest computation (`combined_ref_sha`).
//! - Multimodal embedding caching (`EmbedCache` + `compute_cache_key` + `Qwen3VlLmModel::forward_multimodal`).
//! - Per-reference VAE encoding into packed latents `[ref_seq_len, 64]`.
//! - Reference latents concatenation `[ref_1, ref_2, ...] -> all_ref_latents`.
//! - Deterministic target noise latent initialization from seed.
//! - Iterative flow-matching denoise loop with DiT prefix-KV sequence conditioning.
//! - Step-cadence bounded previews (center crop + border trim — the same
//!   mechanism as the t2i route, so previews never stall the denoise loop).
//! - Target latent slicing (condition ref latents discarded).
//! - Banded CPU fp32 VAE decoding to clamped `[-1.0, 1.0]` pixels and RGB u8.

use std::sync::Arc;

use kokorin_encoder::{EncoderOutput, Qwen3VlLmModel, VisionTower};
use kokorin_vae::{
    AutoencoderKLQwenImage21Decoder, AutoencoderKLQwenImage21Encoder, GpuVaeDecoder, GpuVaeEncoder,
};
use serde::{Deserialize, Serialize};

use crate::cache::{combined_ref_sha, compute_cache_key, EmbedCache};
use crate::cancel::CancelToken;
use crate::denoise::{DenoiseConfig, DenoiseLoop};
use crate::error::PipelineError;
use crate::scheduler::FlowMatchEulerDiscreteScheduler;
use crate::t2i::{decode_preview_latents, generate_normal_latents, T2IPreview};

/// Maximum allowed reference images per request.
pub const MAX_REFS: usize = 10;

/// Calculates target dimensions for a given pixel area and aspect ratio,
/// rounded to multiples of 32.
///
/// Parity with diffusers' `calculate_dimensions(target_area, ratio)`:
/// `width = sqrt(area * ratio)`,
/// `height = width / ratio`, each rounded to the nearest multiple of 32 with
/// Python's banker's rounding (`round()` = ties-to-even, hence
/// `round_ties_even`), computed in f64 like Python floats. No clamping — the
/// Python function returns extreme-ratio dims (e.g. ratio 100 at 1024² →
/// 10240×96) unclamped; the vision tower and banded VAE both handle them.
pub fn calculate_dimensions(target_area: u32, aspect_ratio: f64) -> (u32, u32) {
    let ratio = if aspect_ratio <= 0.0 || !aspect_ratio.is_finite() {
        1.0f64
    } else {
        aspect_ratio
    };
    let width = (f64::from(target_area) * ratio).sqrt();
    let height = width / ratio;

    let w = ((width / 32.0).round_ties_even() as i64).max(0) as u32 * 32;
    let h = ((height / 32.0).round_ties_even() as i64).max(0) as u32 * 32;

    (w, h)
}

/// LANCZOS resize for planar RGB images `[3, in_h, in_w]` with values in
/// `[-1.0, 1.0]` (parity with the Python path's PIL `.resize(..., LANCZOS)`).
///
/// The resampling itself runs through the `image` crate (`imageops::resize`
/// with `FilterType::Lanczos3` — the library filter, not a hand-rolled kernel),
/// in the u8 domain like PIL: the planar values are mapped back to 0..=255
/// (`(v + 1) * 127.5`, exact inverse of the `/127.5 - 1` normalization for
/// u8-born values), resized, then re-normalized. Resizing the f32 values
/// directly is NOT possible: `imageops::resize` clamps float pixels to
/// `[0.0, 1.0]` (`image::Primitive::DEFAULT_MIN/MAX_VALUE`), which would
/// destroy every negative (below-mid-gray) pixel.
///
/// PIL's LANCZOS and Lanczos3 are near-identical but not bit-identical
/// (fixed-point vs f32 arithmetic, slightly different window normalization);
/// this is the accepted parity tolerance.
///
/// Fails loud when any input or output dimension is 0: an extreme aspect
/// ratio can round a target side to 0 at /32 (e.g. a 1024x1 ref at
/// `output_resolution = 512` gives height 16/32 = 0.5 → ties-to-even 0), and
/// the Python path fails there too (PIL raises on a zero-size resize) —
/// never synthesize a silent empty buffer.
pub fn resize_lanczos_rgb(
    pixels: &[f32],
    in_w: usize,
    in_h: usize,
    out_w: usize,
    out_h: usize,
) -> Result<Vec<f32>, PipelineError> {
    if in_w == 0 || in_h == 0 || out_w == 0 || out_h == 0 {
        return Err(PipelineError::InvalidRefImages(format!(
            "reference resize needs nonzero dimensions, got {in_w}x{in_h} -> {out_w}x{out_h} \
             (an extreme aspect ratio rounded a target side to 0; PIL fails the same resize)"
        )));
    }
    if in_h == out_h && in_w == out_w {
        return Ok(pixels.to_vec());
    }

    let in_hw = in_h * in_w;
    let out_hw = out_h * out_w;

    // Planar [-1, 1] f32 → interleaved 0..=255 u8 (PIL's native domain).
    let mut src = vec![0u8; 3 * in_hw];
    for p in 0..in_hw {
        for (c, slot) in src[p * 3..p * 3 + 3].iter_mut().enumerate() {
            let v = pixels[c * in_hw + p];
            *slot = (((v + 1.0) * 127.5).round().clamp(0.0, 255.0)) as u8;
        }
    }

    let src_img = image::RgbImage::from_raw(in_w as u32, in_h as u32, src)
        .expect("src buffer length is 3 * in_w * in_h");
    let resized = image::imageops::resize(
        &src_img,
        out_w as u32,
        out_h as u32,
        image::imageops::FilterType::Lanczos3,
    );

    // Interleaved u8 → planar [-1, 1] f32.
    let raw = resized.into_raw();
    let mut out = vec![0.0f32; 3 * out_hw];
    for p in 0..out_hw {
        out[p] = f32::from(raw[p * 3]) / 127.5 - 1.0;
        out[out_hw + p] = f32::from(raw[p * 3 + 1]) / 127.5 - 1.0;
        out[2 * out_hw + p] = f32::from(raw[p * 3 + 2]) / 127.5 - 1.0;
    }

    Ok(out)
}

/// A reference image for image editing conditioning.
#[derive(Clone, Debug, PartialEq)]
pub struct ReferenceImage {
    /// SHA-256 hex digest of the reference image.
    pub sha256: String,
    /// Width in pixels.
    pub width: u32,
    /// Height in pixels.
    pub height: u32,
    /// Planar RGB float values in `[-1.0, 1.0]`, length `3 * height * width`.
    pub pixels: Vec<f32>,
}

impl ReferenceImage {
    /// Creates a new `ReferenceImage` from planar float pixels `[-1.0, 1.0]`.
    pub fn from_planar_f32(
        sha256: impl Into<String>,
        pixels: Vec<f32>,
        width: u32,
        height: u32,
    ) -> Result<Self, PipelineError> {
        let expected_len = 3 * (height as usize) * (width as usize);
        if pixels.len() != expected_len {
            return Err(PipelineError::VaeError(
                kokorin_vae::VaeError::InvalidShape {
                    key: "reference_image_pixels".to_string(),
                    expected: format!("{expected_len} elements"),
                    actual: format!("{} elements", pixels.len()),
                },
            ));
        }
        Ok(Self {
            sha256: sha256.into(),
            width,
            height,
            pixels,
        })
    }

    /// Creates a new `ReferenceImage` from interleaved RGB u8 bytes `[0, 255]`.
    pub fn from_rgb_interleaved_u8(
        sha256: impl Into<String>,
        rgb: &[u8],
        width: u32,
        height: u32,
    ) -> Result<Self, PipelineError> {
        let hw = (height as usize) * (width as usize);
        let expected_len = 3 * hw;
        if rgb.len() != expected_len {
            return Err(PipelineError::VaeError(
                kokorin_vae::VaeError::InvalidShape {
                    key: "reference_image_rgb_u8".to_string(),
                    expected: format!("{expected_len} bytes"),
                    actual: format!("{} bytes", rgb.len()),
                },
            ));
        }

        let mut planar = vec![0.0f32; 3 * hw];
        for p in 0..hw {
            planar[p] = rgb[p * 3] as f32 / 127.5 - 1.0;
            planar[hw + p] = rgb[p * 3 + 1] as f32 / 127.5 - 1.0;
            planar[2 * hw + p] = rgb[p * 3 + 2] as f32 / 127.5 - 1.0;
        }

        Ok(Self {
            sha256: sha256.into(),
            width,
            height,
            pixels: planar,
        })
    }
}

/// Configuration for multi-ref image editing generation.
#[derive(Clone, Debug, PartialEq, Serialize, Deserialize)]
pub struct EditConfig {
    /// Output image height in pixels (multiple of 32, 256..=2048, default 832).
    pub height: u32,
    /// Output image width in pixels (multiple of 32, 256..=2048, default 1216).
    pub width: u32,
    /// Reference-resize target resolution: every reference is resized
    /// (exact-size LANCZOS) to `calculate_dimensions(output_resolution², w/h)`
    /// computed from ITS OWN aspect ratio, mirroring diffusers
    /// `QwenImage21Pipeline.__call__` step 1. This drives BOTH the
    /// vision-tower input geometry and the VAE ref-latent geometry, and is
    /// independent of the generation `height`/`width` (callers pass those
    /// explicitly, so the pipeline's last-ref-aspect default never
    /// fires). Values come from the config-parse whitelist
    /// `OUTPUT_RESOLUTIONS` (512..=1536); default 1024.
    pub output_resolution: u32,
    /// Number of denoising inference steps (>= 1, default 40).
    pub steps: usize,
    /// Random seed for deterministic generation (default 42).
    pub seed: u64,
    /// Classifier-free guidance scale (default 1.0; > 1.0 requires negative prompt).
    pub true_cfg_scale: f32,
    /// Cadence for preview generation (0 = off, 1 = every step, default 0).
    pub preview_every: usize,
    /// Number of rows per slice for banded VAE decode (default 32).
    pub band_rows: usize,
}

impl Default for EditConfig {
    fn default() -> Self {
        Self {
            height: 832,
            width: 1216,
            output_resolution: 1024,
            steps: 40,
            seed: 42,
            true_cfg_scale: 1.0,
            preview_every: 0,
            band_rows: 32,
        }
    }
}

impl EditConfig {
    /// Validates resolution, steps, and CFG invariants.
    pub fn validate(&self) -> Result<(), PipelineError> {
        if !self.height.is_multiple_of(32)
            || !self.width.is_multiple_of(32)
            || !(256..=2048).contains(&self.height)
            || !(256..=2048).contains(&self.width)
        {
            return Err(PipelineError::InvalidResolution {
                width: self.width,
                height: self.height,
            });
        }
        // Defense-in-depth: the real path is whitelisted at config parse
        // (kokorin-config OUTPUT_RESOLUTIONS), but `EditConfig` is a plain
        // struct any constructor can fill — a zero here would square to a
        // zero ref-resize area. The knob IS the reference-preprocessing
        // geometry, hence the ref-images error.
        if self.output_resolution == 0 {
            return Err(PipelineError::InvalidRefImages(format!(
                "EditConfig.output_resolution must be > 0 (the ref-resize target area is \
                 output_resolution²), got {}",
                self.output_resolution
            )));
        }
        if self.steps < 1 {
            return Err(PipelineError::InvalidSteps(self.steps));
        }
        Ok(())
    }
}

/// Output produced by the Edit Pipeline.
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct EditOutput {
    /// Output image width.
    pub width: u32,
    /// Output image height.
    pub height: u32,
    /// Interleaved RGB bytes `[R, G, B, ...]` in `[0, 255]`.
    pub rgb: Vec<u8>,
    /// Intermediate previews generated during denoising.
    pub previews: Vec<T2IPreview>,
}

/// Per-step progress callback contract for [`EditPipeline`].
///
/// Invoked once at the start of every denoise step's velocity evaluation with
/// `None` as the frame, and once more with the decoded preview frame whenever
/// the preview cadence produced one for that step. `step_index` is 0-based,
/// `total_steps` is the configured step count, and the frame is interleaved
/// RGB u8 at the bounded preview resolution (center crop + border trim — the
/// t2i route's mechanism, so previews stay fast regardless of the output
/// resolution). Designed so a server can stream live progress (and occasional
/// previews) while a job runs.
pub type EditProgressCallback = dyn Fn(usize, usize, Option<&[u8]>) + Send + Sync;

/// Multi-Ref (1..10) Image Editing pipeline runtime.
pub struct EditPipeline {
    config: EditConfig,
    denoise_loop: DenoiseLoop,
    scheduler: FlowMatchEulerDiscreteScheduler,
    /// CPU VAE encoder: the `cpu-fp32` reference ref-encode path (and the
    /// CPU-only `generate_edit` composition). The GPU ref-encode runs on the
    /// phase's resident `GpuVaeEncoder` instead.
    vae_encoder: AutoencoderKLQwenImage21Encoder,
    /// CPU VAE decoder: bounded-crop previews during denoise stay CPU, and
    /// `runtime.decode = cpu-fp32` decodes the target on CPU. The
    /// gpu-banded final decode runs on the phase's resident `GpuVaeDecoder`.
    vae_decoder: AutoencoderKLQwenImage21Decoder,
    embed_cache: EmbedCache,
    progress_cb: Option<Arc<EditProgressCallback>>,
}

impl std::fmt::Debug for EditPipeline {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        f.debug_struct("EditPipeline")
            .field("config", &self.config)
            .field("denoise_loop", &self.denoise_loop)
            .field("scheduler", &self.scheduler)
            .field("vae_encoder", &self.vae_encoder)
            .field("vae_decoder", &self.vae_decoder)
            .field("embed_cache", &self.embed_cache)
            .field("progress_cb", &self.progress_cb.is_some())
            .finish()
    }
}

impl EditPipeline {
    /// Creates a new `EditPipeline`.
    pub fn new(
        config: EditConfig,
        vae_encoder: AutoencoderKLQwenImage21Encoder,
        vae_decoder: AutoencoderKLQwenImage21Decoder,
    ) -> Self {
        let denoise_loop = DenoiseLoop::new(DenoiseConfig {
            preview_every: config.preview_every,
            ..Default::default()
        });
        let scheduler = FlowMatchEulerDiscreteScheduler::default();
        let embed_cache = EmbedCache::default();
        Self {
            config,
            denoise_loop,
            scheduler,
            vae_encoder,
            vae_decoder,
            embed_cache,
            progress_cb: None,
        }
    }

    /// Registers a per-step progress/preview callback (builder-style).
    ///
    /// See [`EditProgressCallback`] for the invocation contract.
    pub fn with_progress_cb(mut self, cb: Arc<EditProgressCallback>) -> Self {
        self.progress_cb = Some(cb);
        self
    }

    /// Returns the registered progress callback, if any.
    pub fn progress_cb(&self) -> Option<&Arc<EditProgressCallback>> {
        self.progress_cb.as_ref()
    }

    pub fn with_embed_cache(mut self, embed_cache: EmbedCache) -> Self {
        self.embed_cache = embed_cache;
        self
    }

    pub fn config(&self) -> &EditConfig {
        &self.config
    }

    pub fn config_mut(&mut self) -> &mut EditConfig {
        &mut self.config
    }

    pub fn vae_encoder(&self) -> &AutoencoderKLQwenImage21Encoder {
        &self.vae_encoder
    }

    pub fn vae_decoder(&self) -> &AutoencoderKLQwenImage21Decoder {
        &self.vae_decoder
    }

    pub fn embed_cache(&self) -> &EmbedCache {
        &self.embed_cache
    }

    pub fn embed_cache_mut(&mut self) -> &mut EmbedCache {
        &mut self.embed_cache
    }

    /// Prepares reference image latents by resizing each reference
    /// (exact-size LANCZOS) to its own `calculate_dimensions(
    /// output_resolution², w/h)` dimensions, VAE-encoding, and concatenating
    /// all reference latents into one buffer. The geometry here must stay
    /// identical to the vision-tower input geometry
    /// (`compute_multimodal_embed`): one VLM slot covers one 2x2 latent group.
    ///
    /// CPU (`cpu-fp32` reference path). For the gpu-banded phase, see
    /// [`EditPipeline::prepare_ref_latents_with`].
    pub fn prepare_ref_latents(
        &self,
        ref_images: &[ReferenceImage],
    ) -> Result<Vec<f32>, PipelineError> {
        self.prepare_ref_latents_with(ref_images, None, 0)
    }

    /// [`EditPipeline::prepare_ref_latents`] with an optional RESIDENT GPU
    /// encoder: when `gpu_encoder` is set, every reference encodes
    /// through `GpuVaeEncoder::encode_gpu` — the same banded math with the
    /// dispatches ring-bounded — otherwise the CPU encoder runs. Per-ref
    /// start/finish pairs keep a wedged encode nameable in the log.
    pub fn prepare_ref_latents_with(
        &self,
        ref_images: &[ReferenceImage],
        gpu_encoder: Option<&GpuVaeEncoder>,
        yield_every: u32,
    ) -> Result<Vec<f32>, PipelineError> {
        let target_area = self.config.output_resolution * self.config.output_resolution;
        let mut all_ref_latents = Vec::new();
        let mut scheduler = kokorin_backend::YieldScheduler::new(yield_every);

        for (idx, ref_img) in ref_images.iter().enumerate() {
            let aspect_ratio = f64::from(ref_img.width) / f64::from(ref_img.height);
            let (ref_w, ref_h) = calculate_dimensions(target_area, aspect_ratio);

            let resized = resize_lanczos_rgb(
                &ref_img.pixels,
                ref_img.width as usize,
                ref_img.height as usize,
                ref_w as usize,
                ref_h as usize,
            )?;

            // Start/finish pair per ref: a run wedged inside the banded
            // encode ends on the started line with no matching finished one.
            tracing::info!(
                ref_index = idx + 1,
                refs = ref_images.len(),
                ref_w,
                ref_h,
                device = if gpu_encoder.is_some() { "gpu" } else { "cpu" },
                "reference VAE encode started"
            );
            let t_ref = std::time::Instant::now();
            let ref_latents = match gpu_encoder {
                Some(gpu) => gpu
                    .encode_gpu(
                        &resized,
                        ref_h,
                        ref_w,
                        self.config.band_rows,
                        &mut scheduler,
                    )
                    .map_err(|e| {
                        PipelineError::VaeError(kokorin_vae::VaeError::BandedDecodeError(format!(
                            "failed to encode ref_image {idx}: {e}"
                        )))
                    })?,
                None => self
                    .vae_encoder
                    .encode(&resized, ref_h, ref_w)
                    .map_err(|e| {
                        PipelineError::VaeError(kokorin_vae::VaeError::BandedDecodeError(format!(
                            "failed to encode ref_image {idx}: {e}"
                        )))
                    })?,
            };
            tracing::info!(
                ref_index = idx + 1,
                refs = ref_images.len(),
                elapsed_s = t_ref.elapsed().as_secs_f32(),
                device = if gpu_encoder.is_some() { "gpu" } else { "cpu" },
                "reference VAE encode finished"
            );

            all_ref_latents.extend_from_slice(&ref_latents);
        }

        Ok(all_ref_latents)
    }

    /// Sets the scheduler up for a target-latent sequence of `seq_len` slots
    /// and returns the oracle-scaled timesteps (`sigma * 1000`; the DiT step
    /// divides by 1000). Split out of [`EditPipeline::generate_edit`] so the
    /// phase orchestrator prepares the denoise phase itself.
    pub fn prepare_denoise(&mut self, seq_len: usize) -> Result<Vec<f32>, PipelineError> {
        self.scheduler.set_timesteps(self.config.steps, seq_len)?;
        Ok(self.scheduler.timesteps().to_vec())
    }

    /// Runs the denoise loop over `target_latents` (mutated in place) with
    /// the pipeline's scheduler, preview cadence (bounded crop decode — the
    /// t2i route's mechanism, so previews never stall the loop) and the
    /// registered progress callback. `inputs` carries the conditioning the
    /// step closure receives; `step_fn` evaluates one velocity prediction.
    /// Split out of `generate_edit` so a phase orchestrator can drive the
    /// denoise phase directly.
    pub fn run_denoise_steps<F>(
        &mut self,
        target_latents: &mut [f32],
        cancel_token: &CancelToken,
        mut step_fn: F,
    ) -> Result<Vec<T2IPreview>, PipelineError>
    where
        F: FnMut(usize, &[f32]) -> Result<Vec<f32>, PipelineError>,
    {
        let mut previews = Vec::new();
        let mut denoise_loop = DenoiseLoop::new(DenoiseConfig {
            preview_every: self.config.preview_every,
            ..self.denoise_loop.config().clone()
        });

        let decoder = &self.vae_decoder;
        let band_rows = self.config.band_rows;
        let height = self.config.height;
        let width = self.config.width;
        let total_steps = self.config.steps;
        let progress = self.progress_cb.clone();

        let loop_res = denoise_loop.run(
            &self.scheduler,
            target_latents,
            cancel_token,
            |step_idx, cur_target_latents| {
                if let Some(cb) = progress.as_ref() {
                    cb(step_idx, total_steps, None);
                }
                step_fn(step_idx, cur_target_latents)
            },
            |step_idx, cur_target_latents| {
                // Bounded preview (the t2i mechanism): center crop + border
                // trim caps each decode at a small fixed crop, so a preview
                // never stalls the denoise loop the way a full-resolution CPU
                // VAE decode would. Preview quality is secondary to speed,
                // and the cost stays visible in the log instead of hiding
                // inside the step time.
                let t_preview = std::time::Instant::now();
                let preview = decode_preview_latents(
                    decoder,
                    cur_target_latents,
                    height,
                    width,
                    step_idx,
                    band_rows,
                )?;
                tracing::debug!(
                    step = step_idx,
                    preview_w = preview.width,
                    preview_h = preview.height,
                    elapsed_s = t_preview.elapsed().as_secs_f32(),
                    "bounded preview decode finished"
                );
                if let Some(cb) = progress.as_ref() {
                    cb(step_idx, total_steps, Some(&preview.rgb));
                }
                previews.push(preview);
                Ok(())
            },
        );
        self.denoise_loop = denoise_loop;
        loop_res?;
        Ok(previews)
    }

    /// Decodes the final target latents and converts to interleaved RGB:
    /// `gpu_decoder` (the phase's resident `GpuVaeDecoder`, gpu-banded) when
    /// given, else the pipeline's CPU decoder (`cpu-fp32` reference).
    /// Split out of `generate_edit` so a phase orchestrator can drive the
    /// decode phase directly.
    pub fn decode_target(
        &self,
        target_latents: &[f32],
        gpu_decoder: Option<&GpuVaeDecoder>,
    ) -> Result<(u32, u32, Vec<u8>), PipelineError> {
        let height = self.config.height;
        let width = self.config.width;
        tracing::info!(
            height,
            width,
            band_rows = self.config.band_rows,
            "final banded VAE decode started"
        );
        let t_final_decode = std::time::Instant::now();
        let decoded = match gpu_decoder {
            Some(gpu) => gpu.decode_gpu(target_latents, height, width, self.config.band_rows)?,
            None => {
                self.vae_decoder
                    .decode(target_latents, height, width, self.config.band_rows)?
            }
        };
        tracing::info!(
            height,
            width,
            elapsed_s = t_final_decode.elapsed().as_secs_f32(),
            "final banded VAE decode finished"
        );
        let channels = if decoded.len() >= 4 * (height as usize * width as usize) {
            4
        } else {
            3
        };
        let rgb = AutoencoderKLQwenImage21Decoder::to_interleaved(
            &decoded,
            channels,
            height as usize,
            width as usize,
        )?;
        Ok((width, height, rgb))
    }

    /// Generates edited image with full multi-reference conditioning.
    ///
    /// Validates bounds `1..=MAX_REFS` (1..=10), retrieves or computes prompt embeddings with `embed_fn`,
    /// encodes reference images, runs iterative diffusion denoising, slices out only target latents,
    /// and decodes final target latents with banded VAE decoder to RGB.
    ///
    /// This composition is the CPU reference
    /// (CPU ref-encode, CPU previews, CPU final decode); the phase/VRAM
    /// ledger lives in `kokorin-jobs`' `PhaseRig` (route `edit.rs`), which
    /// drives [`EditPipeline::prepare_ref_latents_with`],
    /// [`EditPipeline::run_denoise_steps`] and [`EditPipeline::decode_target`]
    /// phase by phase with the resident GPU models.
    pub fn generate_edit<F, E>(
        &mut self,
        prompt: &str,
        negative_prompt: Option<&str>,
        ref_images: &[ReferenceImage],
        cancel_token: &CancelToken,
        mut embed_fn: E,
        mut dit_step_fn: F,
    ) -> Result<EditOutput, PipelineError>
    where
        E: FnMut(&str, &[ReferenceImage], bool) -> Result<EncoderOutput, PipelineError>,
        F: FnMut(
            usize,
            &[f32],
            Option<&[f32]>,
            &EncoderOutput,
            Option<&EncoderOutput>,
        ) -> Result<Vec<f32>, PipelineError>,
    {
        // 1. Invariants validation
        if ref_images.is_empty() || ref_images.len() > MAX_REFS {
            return Err(PipelineError::InvalidRefImages(format!(
                "count {} outside allowed range 1..={MAX_REFS}",
                ref_images.len()
            )));
        }
        self.config.validate()?;

        if self.config.true_cfg_scale > 1.0 && negative_prompt.is_none() {
            return Err(PipelineError::InvalidCfg);
        }

        // 2. Early cancellation check
        cancel_token.check()?;

        // 3. Compute combined ref SHA and lookup/generate prompt embeddings.
        // The embed geometry (and therefore the cache key resolution slot) is
        // `output_resolution` — the same key convention as the embed stage,
        // because the vision-tower input depends on the ref pixels, the
        // output_resolution-derived per-ref dims and the prompt, but never on
        // the generation height/width.
        let ref_shas: Vec<&str> = ref_images.iter().map(|r| r.sha256.as_str()).collect();
        let _combined_sha = combined_ref_sha(&ref_shas);
        let pos_key = compute_cache_key(prompt, self.config.output_resolution, &ref_shas, false);
        let neg_key = if self.config.true_cfg_scale > 1.0 {
            negative_prompt.map(|neg_p| {
                compute_cache_key(neg_p, self.config.output_resolution, &ref_shas, true)
            })
        } else {
            None
        };

        let need_pos = !self.embed_cache.contains_key(&pos_key);
        let need_neg = match &neg_key {
            Some(k) => !self.embed_cache.contains_key(k),
            None => false,
        };

        let (pos_embeds, neg_embeds) = if need_pos || need_neg {
            let pos = if need_pos {
                let computed = embed_fn(prompt, ref_images, false)?;
                self.embed_cache.insert(pos_key, computed.clone());
                computed
            } else {
                self.embed_cache.get(&pos_key).cloned().unwrap()
            };

            let neg = if let Some(k) = neg_key {
                if need_neg {
                    let neg_p = negative_prompt.unwrap();
                    let computed = embed_fn(neg_p, ref_images, true)?;
                    self.embed_cache.insert(k, computed.clone());
                    Some(computed)
                } else {
                    self.embed_cache.get(&k).cloned()
                }
            } else {
                None
            };
            (pos, neg)
        } else {
            let pos = self.embed_cache.get(&pos_key).cloned().unwrap();
            let neg = neg_key
                .as_ref()
                .and_then(|k| self.embed_cache.get(k).cloned());
            (pos, neg)
        };

        // 4. Reference latents on CPU (the gpu-banded route encodes through
        // the phase's resident GpuVaeEncoder in the orchestrator instead).
        let all_ref_latents = self.prepare_ref_latents(ref_images)?;

        // 5. Initialize deterministic random normal target noise latents
        let hh = 2 * (self.config.height as usize / 32);
        let ww = 2 * (self.config.width as usize / 32);
        let target_seq_len = hh * ww;
        let channels = 64;
        let total_target_latents = target_seq_len * channels;

        self.prepare_denoise(target_seq_len)?;
        let mut target_latents = generate_normal_latents(total_target_latents, self.config.seed);

        // 6. Denoise loop with previews (CPU decode), then the CPU decode.
        let ref_latents = all_ref_latents;
        let previews = self.run_denoise_steps(
            &mut target_latents,
            cancel_token,
            |step_idx, cur_target_latents| {
                dit_step_fn(
                    step_idx,
                    cur_target_latents,
                    Some(&ref_latents),
                    &pos_embeds,
                    neg_embeds.as_ref(),
                )
            },
        )?;

        // 7. Cancellation check before final banded decode
        cancel_token.check()?;

        let (width, height, rgb) = self.decode_target(&target_latents, None)?;

        Ok(EditOutput {
            width,
            height,
            rgb,
            previews,
        })
    }

    /// Multimodal edit execution helper using a real or synthetic `Qwen3VlLmModel` and `VisionTower`.
    #[allow(clippy::too_many_arguments)]
    pub fn generate_multimodal_edit<F>(
        &mut self,
        prompt: &str,
        prompt_token_ids: &[u32],
        negative_prompt: Option<&str>,
        negative_prompt_token_ids: Option<&[u32]>,
        ref_images: &[ReferenceImage],
        lm_model: &Qwen3VlLmModel<'_>,
        vision_tower: Option<&VisionTower<'_>>,
        cancel_token: &CancelToken,
        dit_step_fn: F,
    ) -> Result<EditOutput, PipelineError>
    where
        F: FnMut(
            usize,
            &[f32],
            Option<&[f32]>,
            &EncoderOutput,
            Option<&EncoderOutput>,
        ) -> Result<Vec<f32>, PipelineError>,
    {
        let embed_fn = |_p: &str,
                        refs: &[ReferenceImage],
                        is_neg: bool|
         -> Result<EncoderOutput, PipelineError> {
            let token_ids = if is_neg {
                negative_prompt_token_ids.unwrap_or(prompt_token_ids)
            } else {
                prompt_token_ids
            };

            let vision_out = if let (Some(vt), Some(first_ref)) = (vision_tower, refs.first()) {
                Some(vt.forward_image(
                    &first_ref.pixels,
                    first_ref.height as usize,
                    first_ref.width as usize,
                )?)
            } else {
                None
            };

            let out =
                lm_model.forward_multimodal(token_ids, vision_out.as_ref(), None, None, true)?;
            Ok(out)
        };

        self.generate_edit(
            prompt,
            negative_prompt,
            ref_images,
            cancel_token,
            embed_fn,
            dit_step_fn,
        )
    }
}
