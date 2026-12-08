//! Text-to-Image (T2I) pipeline integration for Qwen-Image-2.1.
//!
//! Orchestrates:
//! - Deterministic latent initialization with explicit seed (SplitMix64 + Box-Muller).
//! - Flow-matching iterative denoising loop (`DenoiseLoop` + `FlowMatchEulerDiscreteScheduler`).
//! - Ring-safe cooperative cancellation via `CancelToken`.
//! - Step-cadence bounded preview generation (center crop + 2-latent-px trim; downscaling forbidden).
//! - CPU fp32 banded VAE decode to clamped `[-1.0, 1.0]` pixels and interleaved RGB u8 output.

use kokorin_encoder::EncoderOutput;
use kokorin_vae::{AutoencoderKLQwenImage21Decoder, GpuVaeDecoder};
use serde::{Deserialize, Serialize};

use crate::cache::{compute_cache_key, EmbedCache};
use crate::cancel::CancelToken;
use crate::denoise::{DenoiseConfig, DenoiseLoop};
use crate::error::PipelineError;
use crate::preview::{preview_frame, PreviewFrame};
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
    pub previews: Vec<PreviewFrame>,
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
/// The staged t2i job (`kokorin-jobs`) drives the phase-split API
/// ([`TextToImagePipeline::prepare_denoise`],
/// [`TextToImagePipeline::run_denoise_steps`],
/// [`TextToImagePipeline::decode_target`]) — the same composition shape the
/// edit route runs through `EditPipeline`. The `generate*` methods stay as
/// the CPU reference harness (cancellation, preview cadence, non-square
/// resolutions) and for embed cache reuse. VRAM phase discipline lives in
/// `kokorin-mem`'s `PhaseChain` driven by `kokorin-jobs`.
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

    /// Sets the scheduler up for a target-latent sequence of `seq_len` slots
    /// and returns the oracle-scaled timesteps (`sigma * 1000`; the DiT step
    /// divides by 1000). Mirrors `EditPipeline::prepare_denoise`: split out
    /// of the generation compositions so a phase orchestrator prepares the
    /// denoise phase itself.
    pub fn prepare_denoise(&mut self, seq_len: usize) -> Result<Vec<f32>, PipelineError> {
        self.scheduler.set_timesteps(self.config.steps, seq_len)?;
        Ok(self.scheduler.timesteps().to_vec())
    }

    /// Runs the denoise loop over `latents` (mutated in place) with the
    /// pipeline's scheduler and preview cadence: `step_fn` evaluates one
    /// velocity prediction per step, `preview_fn` receives every
    /// [`PreviewFrame`] the cadence produced.
    ///
    /// Mirrors `EditPipeline::run_denoise_steps` so a phase orchestrator can
    /// drive the denoise phase directly. Previews are the one fast
    /// projection mechanism (see the [`preview`] module) — never a VAE
    /// decode; storing a frame is the consumer's policy (the jobs layer
    /// stores previews non-fatally).
    pub fn run_denoise_steps<F, P>(
        &mut self,
        latents: &mut [f32],
        cancel_token: &CancelToken,
        step_fn: F,
        mut preview_fn: P,
    ) -> Result<(), PipelineError>
    where
        F: FnMut(usize, &[f32]) -> Result<Vec<f32>, PipelineError>,
        P: FnMut(PreviewFrame),
    {
        let mut denoise_loop = DenoiseLoop::new(DenoiseConfig {
            preview_every: self.config.preview_every,
            ..self.denoise_loop.config().clone()
        });

        let height = self.config.height;
        let width = self.config.width;
        let channels = self.decoder.post_quant_conv.in_channels;

        let loop_res = denoise_loop.run(
            &self.scheduler,
            latents,
            cancel_token,
            step_fn,
            |step_idx, cur_latents| {
                let frame = preview_frame(cur_latents, height, width, channels, step_idx)?;
                preview_fn(frame);
                Ok(())
            },
        );

        // Sync denoise loop state back
        self.denoise_loop = denoise_loop;
        loop_res
    }

    /// Decodes the final target latents and converts to interleaved RGB:
    /// `gpu_decoder` (the phase's resident `GpuVaeDecoder`, gpu-banded) when
    /// given, else the pipeline's CPU decoder (`cpu-fp32` reference).
    /// Mirrors `EditPipeline::decode_target`.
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
            None => self
                .decoder
                .decode(target_latents, height, width, self.config.band_rows)?,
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
    ///
    /// The provided config becomes the pipeline's config for this run, so
    /// the phase-split methods above drive the whole composition.
    pub fn generate_with_config<F>(
        &mut self,
        config: &T2IConfig,
        cancel_token: &CancelToken,
        mut step_fn: F,
    ) -> Result<T2IOutput, PipelineError>
    where
        F: FnMut(usize, &[f32]) -> Result<Vec<f32>, PipelineError>,
    {
        // 1. Invariants validation; the run config is the pipeline config.
        config.validate()?;
        self.config = config.clone();

        // 2. Early cancellation check
        cancel_token.check()?;

        // 3. Compute latent spatial grid, configure the scheduler, and
        //    initialize random normal latents deterministically from the seed
        let hh = 2 * (config.height as usize / 32);
        let ww = 2 * (config.width as usize / 32);
        let seq_len = hh * ww;
        let channels = self.decoder.post_quant_conv.in_channels;
        let total_latents = seq_len * channels;
        self.prepare_denoise(seq_len)?;
        let mut latents = generate_normal_latents(total_latents, config.seed);

        // 4. Iterative denoise loop; previews collected into the output
        let mut previews = Vec::new();
        self.run_denoise_steps(&mut latents, cancel_token, &mut step_fn, |frame| {
            previews.push(frame);
        })?;

        // 5. Cooperative cancellation check before expensive final decode
        cancel_token.check()?;

        // 6. Final decode: the CPU banded VAE (the gpu-banded production
        //    route substitutes the resident `GpuVaeDecoder` via
        //    `decode_target`).
        let (width, height, rgb) = self.decode_target(&latents, None)?;

        Ok(T2IOutput {
            width,
            height,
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
