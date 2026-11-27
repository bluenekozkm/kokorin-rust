//! Denoising loop runner with cooperative cancellation, preview cadence,
//! and ring-safe GPU yield scheduling.

use crate::cancel::CancelToken;
use crate::error::PipelineError;
use crate::scheduler::FlowMatchEulerDiscreteScheduler;
use kokorin_backend::YieldScheduler;

/// Configuration for the denoise loop.
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct DenoiseConfig {
    /// Step cadence for preview generation (0 = off, 1 = every step).
    pub preview_every: usize,
    /// Ring-safety dispatch yield interval (default 4): one device
    /// synchronize + sleep every N dispatch units.
    pub yield_every: u32,
    /// Whether to actually sleep on yield (false for pure CPU unit tests).
    pub sleep_on_yield: bool,
    /// Duration to sleep in milliseconds when yielding (default 10 ms).
    pub yield_sleep_ms: u64,
}

impl Default for DenoiseConfig {
    fn default() -> Self {
        Self {
            preview_every: 1,
            yield_every: 4,
            sleep_on_yield: false,
            yield_sleep_ms: 10,
        }
    }
}

/// Decides whether a given step index should trigger a preview save.
///
/// - `preview_every <= 0` disables previews completely.
/// - Otherwise, previews trigger when `(step_index + 1) % preview_every == 0`
///   OR on the final step `step_index + 1 == total_steps`.
pub fn should_preview(step_index: usize, total_steps: usize, preview_every: usize) -> bool {
    if preview_every == 0 || total_steps == 0 {
        return false;
    }
    (step_index + 1).is_multiple_of(preview_every) || (step_index + 1 == total_steps)
}

/// Manages iterative execution of the diffusion denoising process.
#[derive(Debug)]
pub struct DenoiseLoop {
    config: DenoiseConfig,
    yield_scheduler: YieldScheduler,
}

impl Default for DenoiseLoop {
    fn default() -> Self {
        Self::new(DenoiseConfig::default())
    }
}

impl DenoiseLoop {
    pub fn new(config: DenoiseConfig) -> Self {
        let yield_sched = YieldScheduler::new(config.yield_every);
        Self {
            config,
            yield_scheduler: yield_sched,
        }
    }

    pub fn config(&self) -> &DenoiseConfig {
        &self.config
    }

    pub fn yield_count(&self) -> u64 {
        self.yield_scheduler.yield_count
    }

    /// Executes the iterative denoising loop.
    ///
    /// Per step:
    /// 1. Verifies `cancel_token.check()?` at step start (cooperative cancel).
    /// 2. Invokes `step_fn(step_idx, latents)` to obtain velocity prediction `v`.
    /// 3. Advances latents using `scheduler.step(&v, latents, step_idx)?`.
    /// 4. Advances `yield_scheduler.step()` (and sleeps if `sleep_on_yield` is true).
    /// 5. Invokes `preview_cb(step_idx, latents)` if `should_preview` is true.
    pub fn run<F, P>(
        &mut self,
        scheduler: &FlowMatchEulerDiscreteScheduler,
        latents: &mut [f32],
        cancel_token: &CancelToken,
        mut step_fn: F,
        mut preview_cb: P,
    ) -> Result<(), PipelineError>
    where
        F: FnMut(usize, &[f32]) -> Result<Vec<f32>, PipelineError>,
        P: FnMut(usize, &[f32]) -> Result<(), PipelineError>,
    {
        let total_steps = scheduler.num_inference_steps();
        if total_steps == 0 {
            return Err(PipelineError::InvalidSteps(0));
        }

        for step_idx in 0..total_steps {
            // 1. Cooperative cancellation check
            cancel_token.check()?;

            // 2. Velocity computation
            let v = step_fn(step_idx, latents)?;

            // 3. Scheduler integration step
            scheduler.step(&v, latents, step_idx)?;

            // 4. Yield scheduler
            if self.yield_scheduler.step() && self.config.sleep_on_yield {
                std::thread::sleep(std::time::Duration::from_millis(self.config.yield_sleep_ms));
            }

            // 5. Preview callback cadence
            if should_preview(step_idx, total_steps, self.config.preview_every) {
                // Wall-clock bracket around the preview (banded CPU decode):
                // logged only when a preview actually ran; host Instant only.
                let t_preview = std::time::Instant::now();
                preview_cb(step_idx, latents)?;
                tracing::info!(
                    step = step_idx,
                    preview_ms = t_preview.elapsed().as_secs_f64() * 1000.0,
                    "[Denoise][perf] preview"
                );
            }
        }

        Ok(())
    }

    /// Executes the iterative denoising loop with a DiT model.
    ///
    /// For each step `step_idx`:
    /// - Checks cooperative cancellation (`cancel_token.check()?`).
    /// - Evaluates DiT velocity prediction `v` at `scheduler.timesteps()[step_idx]`.
    /// - Updates latents via `scheduler.step(&v, latents, step_idx)?`.
    /// - Advances ring-safe `yield_scheduler` and sleeps if configured.
    /// - Triggers preview callback at configured cadence.
    #[allow(clippy::too_many_arguments)]
    pub fn run_dit<P>(
        &mut self,
        scheduler: &FlowMatchEulerDiscreteScheduler,
        latents: &mut [f32],
        model: &kokorin_dit::DitModel,
        streamer_opt: Option<&kokorin_dit::BlockStreamer>,
        mut runner_opt: Option<&mut kokorin_dit::GpuDiTRunner>,
        txt_embeddings: &[f32],
        image_pad_mask: &[bool],
        img_shapes: &[(usize, usize, usize)],
        cancel_token: &CancelToken,
        mut preview_cb: P,
    ) -> Result<(), PipelineError>
    where
        P: FnMut(usize, &[f32]) -> Result<(), PipelineError>,
    {
        let timesteps = scheduler.timesteps().to_vec();
        self.run(
            scheduler,
            latents,
            cancel_token,
            |step_idx, cur_latents| {
                // Oracle contract (mirroring diffusers): the transformer
                // receives `t / 1000` and re-applies `time_factor` internally.
                let t = timesteps.get(step_idx).copied().unwrap_or(0.0) / 1000.0;
                let cond = kokorin_dit::DitConditioning {
                    txt_embeddings,
                    txt_attention_mask: None,
                    image_pad_mask,
                    img_shapes,
                    latents: cur_latents,
                };
                let v = match (&streamer_opt, &mut runner_opt) {
                    (Some(streamer), Some(runner)) => model
                        .forward_streaming_gpu(streamer, runner, &cond, t)
                        .map_err(|e| PipelineError::SchedulerError(e.to_string()))?,
                    (Some(streamer), None) => model
                        .forward_streaming(streamer, &cond, t)
                        .map_err(|e| PipelineError::SchedulerError(e.to_string()))?,
                    (None, _) => model
                        .forward(&cond, t)
                        .map_err(|e| PipelineError::SchedulerError(e.to_string()))?,
                };
                Ok(v)
            },
            &mut preview_cb,
        )
    }
}
