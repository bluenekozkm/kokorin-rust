//! Text-to-Image (T2I) pipeline integration for Qwen-Image-2.1.
//!
//! Orchestrates:
//! - Deterministic latent initialization with explicit seed (SplitMix64 + Box-Muller).
//! - Flow-matching iterative denoising loop (`DenoiseLoop` + `FlowMatchEulerDiscreteScheduler`).
//! - Ring-safe cooperative cancellation via `CancelToken`.
//! - Step-cadence bounded preview generation (center crop + 2-latent-px trim; downscaling forbidden).
//! - CPU fp32 banded VAE decode to clamped `[-1.0, 1.0]` pixels and interleaved RGB u8 output.

use kokorin_encoder::EncoderOutput;
use kokorin_vae::{
    clamp_pixels, denorm_latents, preview_crop_trim, unpack_latents,
    AutoencoderKLQwenImage21Decoder,
};
use serde::{Deserialize, Serialize};

use crate::cache::{compute_cache_key, EmbedCache};
use crate::cancel::CancelToken;
use crate::denoise::{DenoiseConfig, DenoiseLoop};
use crate::error::PipelineError;
use crate::scheduler::FlowMatchEulerDiscreteScheduler;

fn default_cfg() -> f32 {
    1.0
}

/// Configuration for Text-to-Image generation.
#[derive(Clone, Debug, PartialEq, Serialize, Deserialize)]
pub struct T2IConfig {
    /// Output image height in pixels (multiple of 32, 256..=2048, default 832).
    pub height: u32,
    /// Output image width in pixels (multiple of 32, 256..=2048, default 1216).
    pub width: u32,
    /// Number of denoising inference steps (>= 1, default 40).
    pub steps: usize,
    /// Random seed for deterministic generation (default 42).
    pub seed: u64,
    /// Classifier-free guidance scale (default 1.0; > 1.0 requires negative prompt).
    #[serde(default = "default_cfg")]
    pub true_cfg_scale: f32,
    /// Cadence for preview generation (0 = off, 1 = every step, default 0).
    pub preview_every: usize,
    /// Number of rows per slice for banded VAE decode (default 32).
    pub band_rows: usize,
}

impl Default for T2IConfig {
    fn default() -> Self {
        Self {
            height: 832,
            width: 1216,
            steps: 40,
            seed: 42,
            true_cfg_scale: 1.0,
            preview_every: 0,
            band_rows: 32,
        }
    }
}

impl T2IConfig {
    /// Validates resolution, step, and CFG invariants.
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
        if self.steps < 1 {
            return Err(PipelineError::InvalidSteps(self.steps));
        }
        if self.true_cfg_scale < 1.0 || self.true_cfg_scale > 8.0 {
            return Err(PipelineError::InvalidCfg);
        }
        Ok(())
    }
}

/// A decoded preview frame produced during denoising.
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct T2IPreview {
    /// Step index (0-based) at which this preview was captured.
    pub step: usize,
    /// Width of the preview image in pixels.
    pub width: u32,
    /// Height of the preview image in pixels.
    pub height: u32,
    /// Interleaved RGB bytes `[R, G, B, R, G, B, ...]`.
    pub rgb: Vec<u8>,
}

/// Final output of the T2I pipeline generation.
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct T2IOutput {
    /// Width of the final image in pixels.
    pub width: u32,
    /// Height of the final image in pixels.
    pub height: u32,
    /// Interleaved RGB bytes `[R, G, B, R, G, B, ...]` in `[0, 255]`.
    pub rgb: Vec<u8>,
    /// Intermediate previews generated during the denoising process.
    pub previews: Vec<T2IPreview>,
}

/// Deterministic PRNG for standard normal distributed latents N(0, 1).
///
/// Uses SplitMix64 generator and Box-Muller transformation.
#[derive(Clone, Debug)]
pub struct LatentRng {
    state: u64,
}

impl LatentRng {
    pub fn new(seed: u64) -> Self {
        // If seed == 0, use a non-zero state to prevent fixed sequence lock.
        let state = if seed == 0 {
            0x517c_c1b7_2722_0a95
        } else {
            seed
        };
        Self { state }
    }

    #[inline]
    pub fn next_u64(&mut self) -> u64 {
        self.state = self.state.wrapping_add(0x9e37_79b9_7f4a_7c15);
        let mut z = self.state;
        z = (z ^ (z >> 30)).wrapping_mul(0xbf58_476d_1ce4_e5b9);
        z = (z ^ (z >> 27)).wrapping_mul(0x94d0_49bb_1331_11eb);
        z ^ (z >> 31)
    }

    #[inline]
    pub fn next_f32_uniform(&mut self) -> f32 {
        let val = (self.next_u64() >> 40) as u32;
        ((val as f32) + 1.0) / (16_777_216.0 + 1.0)
    }

    #[inline]
    pub fn next_f32_normal(&mut self) -> (f32, f32) {
        let u1 = self.next_f32_uniform();
        let u2 = self.next_f32_uniform();
        let r = (-2.0 * u1.ln()).sqrt();
        let theta = 2.0 * std::f32::consts::PI * u2;
        (r * theta.cos(), r * theta.sin())
    }
}

/// Generates a vector of `n` standard normal values using a deterministic seed.
pub fn generate_normal_latents(n: usize, seed: u64) -> Vec<f32> {
    let mut rng = LatentRng::new(seed);
    let mut latents = Vec::with_capacity(n);
    while latents.len() < n {
        let (z0, z1) = rng.next_f32_normal();
        latents.push(z0);
        if latents.len() < n {
            latents.push(z1);
        }
    }
    latents
}

/// Text-to-Image pipeline runtime for Qwen-Image-2.1.
///
/// Library-only composition: no production route constructs
/// it — the staged jobs re-implement this flow with real models — but it
/// stays as the CPU reference harness for the denoise/decode composition
/// (cancellation, preview cadence, non-square resolutions) and for embed
/// cache reuse. VRAM phase discipline lives in `kokorin-mem`'s `PhaseChain`
/// driven by `kokorin-jobs`.
#[derive(Debug)]
pub struct TextToImagePipeline {
    config: T2IConfig,
    denoise_loop: DenoiseLoop,
    scheduler: FlowMatchEulerDiscreteScheduler,
    decoder: AutoencoderKLQwenImage21Decoder,
    embed_cache: EmbedCache,
}

/// Alias for `TextToImagePipeline`.
pub type T2IPipeline = TextToImagePipeline;

impl TextToImagePipeline {
    /// Creates a new `TextToImagePipeline` instance.
    pub fn new(config: T2IConfig, decoder: AutoencoderKLQwenImage21Decoder) -> Self {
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
            decoder,
            embed_cache,
        }
    }

    pub fn with_embed_cache(mut self, embed_cache: EmbedCache) -> Self {
        self.embed_cache = embed_cache;
        self
    }

    pub fn embed_cache(&self) -> &EmbedCache {
        &self.embed_cache
    }

    pub fn embed_cache_mut(&mut self) -> &mut EmbedCache {
        &mut self.embed_cache
    }

    pub fn config(&self) -> &T2IConfig {
        &self.config
    }

    pub fn config_mut(&mut self) -> &mut T2IConfig {
        &mut self.config
    }

    pub fn decoder(&self) -> &AutoencoderKLQwenImage21Decoder {
        &self.decoder
    }

    pub fn scheduler(&self) -> &FlowMatchEulerDiscreteScheduler {
        &self.scheduler
    }

    pub fn denoise_loop(&self) -> &DenoiseLoop {
        &self.denoise_loop
    }

    /// Generates an image using the default pipeline configuration.
    pub fn generate<F>(
        &mut self,
        cancel_token: &CancelToken,
        step_fn: F,
    ) -> Result<T2IOutput, PipelineError>
    where
        F: FnMut(usize, &[f32]) -> Result<Vec<f32>, PipelineError>,
    {
        let config = self.config.clone();
        self.generate_with_config(&config, cancel_token, step_fn)
    }

    /// Generates an image using the provided `T2IConfig`.
    pub fn generate_with_config<F>(
        &mut self,
        config: &T2IConfig,
        cancel_token: &CancelToken,
        mut step_fn: F,
    ) -> Result<T2IOutput, PipelineError>
    where
        F: FnMut(usize, &[f32]) -> Result<Vec<f32>, PipelineError>,
    {
        // 1. Invariants validation
        config.validate()?;

        // 2. Early cancellation check
        cancel_token.check()?;

        // 3. Compute latent spatial grid and configure scheduler
        let hh = 2 * (config.height as usize / 32);
        let ww = 2 * (config.width as usize / 32);
        let seq_len = hh * ww;
        let channels = self.decoder.post_quant_conv.in_channels;
        let total_latents = seq_len * channels;

        self.scheduler.set_timesteps(config.steps, seq_len)?;

        // 4. Initialize random normal latents deterministically from seed
        let mut latents = generate_normal_latents(total_latents, config.seed);

        // 5. Execute iterative denoise loop with preview cadence
        let mut previews = Vec::new();
        let mut denoise_loop = DenoiseLoop::new(DenoiseConfig {
            preview_every: config.preview_every,
            ..self.denoise_loop.config().clone()
        });

        let decoder = &self.decoder;
        let loop_res = denoise_loop.run(
            &self.scheduler,
            &mut latents,
            cancel_token,
            &mut step_fn,
            |step_idx, cur_latents| {
                let preview = decode_preview_latents(
                    decoder,
                    cur_latents,
                    config.height,
                    config.width,
                    step_idx,
                    config.band_rows,
                )?;
                previews.push(preview);
                Ok(())
            },
        );

        // Sync denoise loop state back
        self.denoise_loop = denoise_loop;
        loop_res?;

        // 6. Cooperative cancellation check before expensive final decode
        cancel_token.check()?;

        // 7. Final decode: VAE remains 100% on CPU (AutoencoderKL banded
        //    decode in fp32) — the phase orchestrator substitutes the
        //    resident `GpuVaeDecoder` for the gpu-banded production route.
        let decoded_img =
            self.decoder
                .decode(&latents, config.height, config.width, config.band_rows)?;

        // 8. Convert [-1.0, 1.0] pixels to standard interleaved bytes
        let channels = if decoded_img.len() >= 4 * (config.height as usize * config.width as usize)
        {
            4
        } else {
            3
        };
        let rgb = AutoencoderKLQwenImage21Decoder::to_interleaved(
            &decoded_img,
            channels,
            config.height as usize,
            config.width as usize,
        )?;

        Ok(T2IOutput {
            width: config.width,
            height: config.height,
            rgb,
            previews,
        })
    }

    /// Full end-to-end T2I pipeline orchestration (CPU reference): embed
    /// lookup/compute through `embed_fn` into `EmbedCache`, then the denoise
    /// + decode composition of [`TextToImagePipeline::generate_with_config`].
    ///
    /// VRAM phase discipline lives in `kokorin-mem`'s `PhaseChain`.
    pub fn generate_t2i<E, F>(
        &mut self,
        prompt: &str,
        cancel_token: &CancelToken,
        embed_fn: E,
        step_fn: F,
    ) -> Result<T2IOutput, PipelineError>
    where
        E: FnMut(&str) -> Result<EncoderOutput, PipelineError>,
        F: FnMut(usize, &[f32], &EncoderOutput) -> Result<Vec<f32>, PipelineError>,
    {
        let config = self.config.clone();
        self.generate_t2i_with_config(&config, prompt, cancel_token, embed_fn, step_fn)
    }

    /// Full end-to-end 3-phase T2I pipeline orchestration with explicit configuration.
    pub fn generate_t2i_with_config<E, F>(
        &mut self,
        config: &T2IConfig,
        prompt: &str,
        cancel_token: &CancelToken,
        mut embed_fn: E,
        mut step_fn: F,
    ) -> Result<T2IOutput, PipelineError>
    where
        E: FnMut(&str) -> Result<EncoderOutput, PipelineError>,
        F: FnMut(usize, &[f32], &EncoderOutput) -> Result<Vec<f32>, PipelineError>,
    {
        if config.true_cfg_scale > 1.0 {
            return Err(PipelineError::InvalidCfg);
        }
        config.validate()?;
        cancel_token.check()?;

        let cache_key = compute_cache_key(prompt, config.height, &["none"], false);

        let embeds = if let Some(cached) = self.embed_cache.get(&cache_key) {
            cached.clone()
        } else {
            let computed = embed_fn(prompt)?;
            self.embed_cache.insert(cache_key, computed.clone());
            computed
        };

        // Phases 2 and 3 executed through generate_with_config
        self.generate_with_config(config, cancel_token, |step, latents| {
            step_fn(step, latents, &embeds)
        })
    }

    /// Full end-to-end guided T2I pipeline orchestration with negative prompt.
    pub fn generate_t2i_guided<E, F>(
        &mut self,
        prompt: &str,
        negative_prompt: Option<&str>,
        cancel_token: &CancelToken,
        embed_fn: E,
        step_fn: F,
    ) -> Result<T2IOutput, PipelineError>
    where
        E: FnMut(&str, bool) -> Result<EncoderOutput, PipelineError>,
        F: FnMut(
            usize,
            &[f32],
            &EncoderOutput,
            Option<&EncoderOutput>,
        ) -> Result<Vec<f32>, PipelineError>,
    {
        let config = self.config.clone();
        self.generate_t2i_guided_with_config(
            &config,
            prompt,
            negative_prompt,
            cancel_token,
            embed_fn,
            step_fn,
        )
    }

    /// Full end-to-end guided T2I pipeline orchestration with explicit configuration and negative prompt.
    pub fn generate_t2i_guided_with_config<E, F>(
        &mut self,
        config: &T2IConfig,
        prompt: &str,
        negative_prompt: Option<&str>,
        cancel_token: &CancelToken,
        mut embed_fn: E,
        mut step_fn: F,
    ) -> Result<T2IOutput, PipelineError>
    where
        E: FnMut(&str, bool) -> Result<EncoderOutput, PipelineError>,
        F: FnMut(
            usize,
            &[f32],
            &EncoderOutput,
            Option<&EncoderOutput>,
        ) -> Result<Vec<f32>, PipelineError>,
    {
        config.validate()?;
        if config.true_cfg_scale > 1.0 && negative_prompt.is_none() {
            return Err(PipelineError::InvalidCfg);
        }
        cancel_token.check()?;

        let pos_key = compute_cache_key(prompt, config.height, &["none"], false);
        let pos_embeds = if let Some(cached) = self.embed_cache.get(&pos_key) {
            cached.clone()
        } else {
            let computed = embed_fn(prompt, false)?;
            self.embed_cache.insert(pos_key, computed.clone());
            computed
        };

        let neg_embeds = if config.true_cfg_scale > 1.0 {
            if let Some(neg_p) = negative_prompt {
                let neg_key = compute_cache_key(neg_p, config.height, &["none"], true);
                let computed = if let Some(cached) = self.embed_cache.get(&neg_key) {
                    cached.clone()
                } else {
                    let out = embed_fn(neg_p, true)?;
                    self.embed_cache.insert(neg_key, out.clone());
                    out
                };
                Some(computed)
            } else {
                None
            }
        } else {
            None
        };

        let _true_cfg_scale = config.true_cfg_scale;
        self.generate_with_config(config, cancel_token, |step, latents| {
            if let Some(ref neg) = neg_embeds {
                let v_pos = step_fn(step, latents, &pos_embeds, Some(neg))?;
                Ok(v_pos)
            } else {
                step_fn(step, latents, &pos_embeds, None)
            }
        })
    }
}

/// Decodes a bounded preview frame using center-crop and border trim.
///
/// The preview is a center crop of the latent grid (capped at 32x32 latent px
/// after the 2-latent-px border trim), so a preview decode stays small and
/// fast regardless of the output resolution — the mechanism the edit route's
/// previews reuse so they never stall the denoise loop like a full-resolution
/// decode would.
pub fn decode_preview_latents(
    decoder: &AutoencoderKLQwenImage21Decoder,
    cur_latents: &[f32],
    height: u32,
    width: u32,
    step: usize,
    band_rows: usize,
) -> Result<T2IPreview, PipelineError> {
    let hh = 2 * (height as usize / 32);
    let ww = 2 * (width as usize / 32);
    let channels = decoder.post_quant_conv.in_channels;

    let mut unpacked = unpack_latents(cur_latents, 1, channels, height, width)?;
    denorm_latents(
        &mut unpacked,
        &decoder.latents_mean,
        &decoder.latents_std,
        channels,
        hh * ww,
    )?;

    // Bounded preview: crop to at most 32x32 latents (512x512 px) + 2 latent px trim
    let trim = if hh > 4 && ww > 4 { 2 } else { 0 };
    let max_crop = 32 + 2 * trim;
    let crop_hh = hh.min(max_crop);
    let crop_ww = ww.min(max_crop);

    let trimmed = preview_crop_trim(&unpacked, hh, ww, channels, crop_hh, crop_ww, trim)?;
    let final_hh = crop_hh - 2 * trim;
    let final_ww = crop_ww - 2 * trim;

    let z_post = decoder
        .post_quant_conv
        .forward(&trimmed, final_hh, final_ww)?;
    let mut preview_img = decoder.decode_banded(&z_post, final_hh, final_ww, band_rows, 128)?;
    clamp_pixels(&mut preview_img, -1.0, 1.0);

    let preview_h = (final_hh * 16) as u32;
    let preview_w = (final_ww * 16) as u32;
    let channels = if preview_img.len() >= 4 * (preview_h as usize * preview_w as usize) {
        4
    } else {
        3
    };
    let rgb = AutoencoderKLQwenImage21Decoder::to_interleaved(
        &preview_img,
        channels,
        preview_h as usize,
        preview_w as usize,
    )?;

    Ok(T2IPreview {
        step,
        width: preview_w,
        height: preview_h,
        rgb,
    })
}
