//! Shared per-step velocity evaluation for the denoise routes.
//!
//! One implementation serves both the text-to-image route (`denoise.rs`)
//! and the edit route (`edit.rs`): everything a denoise step does that is
//! not the route's own latents layout. The route assembles its per-step
//! inputs (the edit route concatenates reference + target latents; t2i
//! feeds the target through) and hands them to [`StepRunner::step`], which
//! drives the full step protocol:
//!
//! 1. the progress banner (step event + oracle-scaled timestep line),
//! 2. the positive DiT forward with the CPU-streaming fallback,
//! 3. the CFG negative pass and guided combine (when the route runs CFG),
//! 4. the completed-step line,
//! 5. the per-stage timing delta (KOKORIN_TIMING),
//! 6. the tail-trace diagnostic and the route's first-step VRAM watermark,
//! 7. the `[Denoise][perf]` line,
//! 8. the per-step GPU gap window (KOKORIN_GAP_TRACK).
//!
//! The job-invariant conditioning (embeddings, masks, shapes) lives in the
//! runner; only the per-step latents, timestep and wall anchors travel
//! with the call. [`StepRunner::finish_gap`] emits the loop-wide gap
//! summary once after the denoise loop.

use std::time::Instant;

use kokorin_dit::gpu::DiTStageTiming;
use kokorin_dit::{BlockStreamer, DitConditioning, DitModel, StepPerf};
use kokorin_pipeline::PipelineError;

use crate::diag::{emit_vram_watermark, env_flag};
use crate::events::{JobEvent, JobHooks};
use crate::gap::{self, GpuGapTracker};
use crate::perf::{self, StepPerfCtx};

/// Guided CFG combine over target-only velocities: `vn + scale * (vp - vn)`.
pub fn guided_velocity(v_pos: &[f32], v_neg: &[f32], scale: f32) -> Vec<f32> {
    v_pos
        .iter()
        .zip(v_neg)
        .map(|(&vp, &vn)| vn + scale * (vp - vn))
        .collect()
}

/// Route-measured wall anchors for one denoise step.
///
/// The edit route measures `t_step` at the closure entry (so the
/// `[Denoise][perf]` `wall` bucket includes the latents concat) and
/// `t_entry` after the concat; the t2i route has no concat phase and
/// captures both anchors at the step start (`concat_ms = 0.0`).
#[derive(Clone, Copy)]
pub struct StepTiming {
    /// Step wall start (the perf line's `wall` anchor and the completed
    /// step line's).
    pub t_step: Instant,
    /// Start of the entry transit (everything between the concat and the
    /// top of `forward_streaming_gpu` is named by the entry delta).
    pub t_entry: Instant,
    /// Wall of the latents concat transit in ms (0 on routes without one).
    pub concat_ms: f64,
}

/// Per-step inputs of [`StepRunner::step`].
#[derive(Clone, Copy)]
pub struct StepInputs<'a> {
    /// Oracle-scaled scheduler value (`sigma * 1000`) for this step; the
    /// DiT receives `value / 1000` (upstream diffusers semantics).
    pub timestep: f32,
    /// The latents the DiT sees: target-only (t2i) or reference++target
    /// (the edit route).
    pub latents: &'a [f32],
    /// Route-measured wall anchors.
    pub timing: StepTiming,
}

/// Job-invariant positive conditioning (built once per job by the route).
#[derive(Clone, Copy)]
pub struct PositiveConditioning<'a> {
    /// Joint text+vision embeddings, row-major `[vlm_len, context_dim]`.
    pub txt_embeddings: &'a [f32],
    /// VLM slot mask plus one appended slot per 2x2 group of target latents.
    pub image_pad_mask: &'a [bool],
    /// Per-image `(frame, height, width)` in latent tokens: condition
    /// images first, target image last.
    pub img_shapes: &'a [(usize, usize, usize)],
}

/// Job-invariant negative conditioning (CFG); present exactly when the
/// route runs the negative pass. Shapes are shared with the positive
/// conditioning.
#[derive(Clone, Copy)]
pub struct NegativeConditioning<'a> {
    /// Negative-prompt embeddings (encoded multimodally with the same
    /// references on the edit route).
    pub txt_embeddings: &'a [f32],
    /// Negative joint mask (VLM slots + appended target slots).
    pub image_pad_mask: &'a [bool],
}

/// Per-job configuration of a [`StepRunner`].
pub struct StepRunnerCfg<'a> {
    /// Total denoise steps (banners and perf lines).
    pub total_steps: usize,
    /// HIP backend: GPU forwards with the CPU-streaming fallback.
    pub hip: bool,
    /// Positive conditioning (job-invariant).
    pub positive: PositiveConditioning<'a>,
    /// Negative pass, when the route runs CFG.
    pub negative: Option<NegativeConditioning<'a>>,
    /// CFG guidance scale (used only when `negative` is `Some`).
    pub cfg_scale: f32,
    /// t2i route only: emit the VRAM watermark after step 1 (per-step
    /// scratch is resident by then).
    pub watermark_after_first_step: bool,
}

/// Shared per-step driver of the denoise routes.
///
/// Owns the job-invariant conditioning and every per-step diagnostic
/// (gap tracker, stage-timing state, tail-trace and watermark flags).
/// Constructed once per job where the route used to set its trackers up,
/// and dropped after [`StepRunner::finish_gap`].
pub struct StepRunner<'a> {
    hooks: &'a JobHooks,
    total_steps: usize,
    hip: bool,
    positive: PositiveConditioning<'a>,
    cfg_scale: f32,
    negative: Option<NegativeConditioning<'a>>,
    watermark_after_first_step: bool,
    tail_trace: bool,
    stage_timing: bool,
    timing_prev: DiTStageTiming,
    gap: GpuGapTracker,
    gap_windows: Vec<(Instant, Instant)>,
    gap_prev_end: Option<Instant>,
}

impl<'a> StepRunner<'a> {
    /// Builds the runner and resolves the diagnostic knobs from the
    /// environment (all off by default): `KOKORIN_GAP_TRACK` (GPU gap
    /// tracking), `KOKORIN_TAIL_TRACE` (tail tracing) and
    /// `KOKORIN_TIMING` (per-stage GPU timing). The stage-timing knob
    /// enables timing on the model before the initial report is captured.
    pub fn new(hooks: &'a JobHooks, model: &mut DitModel, cfg: StepRunnerCfg<'a>) -> Self {
        // GPU gap tracking (KOKORIN_GAP_TRACK): duty-cycle sampler plus
        // per-phase marks for the denoise loop; inert when the knob is off.
        let gap = GpuGapTracker::from_env();
        if gap.enabled() {
            hooks.emit(JobEvent::Log(
                "[Denoise] GPU gap tracking enabled (KOKORIN_GAP_TRACK)".to_string(),
            ));
        }

        // Tail-trace diagnostic (KOKORIN_TAIL_TRACE): splits the step's
        // `tail` interval — the wall between the DiT forward's `done_at`
        // checkpoint and the perf line — into the forward return path
        // (buffer drops, runner restore) and the job-layer emits, so a
        // blocking tail names its owner instead of hiding in one bucket.
        let tail_trace = env_flag("KOKORIN_TAIL_TRACE");
        if tail_trace {
            hooks.emit(JobEvent::Log(
                "[Denoise] tail tracing enabled (KOKORIN_TAIL_TRACE)".to_string(),
            ));
        }

        // Per-stage GPU timing diagnostic (KOKORIN_TIMING): charges each
        // bucket with a stream sync, so buckets hold GPU time rather than
        // queue time.
        let stage_timing = env_flag("KOKORIN_TIMING");
        if stage_timing {
            model.set_stage_timing(true);
            hooks.emit(JobEvent::Log(
                "[Denoise] Per-stage GPU timing enabled (KOKORIN_TIMING); syncs at every bucket boundary"
                    .to_string(),
            ));
        }
        let timing_prev = model.stage_timing_report().unwrap_or_default();

        Self {
            hooks,
            total_steps: cfg.total_steps,
            hip: cfg.hip,
            positive: cfg.positive,
            cfg_scale: cfg.cfg_scale,
            negative: cfg.negative,
            watermark_after_first_step: cfg.watermark_after_first_step,
            tail_trace,
            stage_timing,
            timing_prev,
            gap,
            gap_windows: Vec::new(),
            gap_prev_end: None,
        }
    }

    /// Runs one denoise step end-to-end and returns the guided velocity.
    ///
    /// The route supplies the per-step latents and wall anchors; everything
    /// else — banner, forwards, fallback, CFG combine, diagnostics — lives
    /// here, so both routes emit the identical step protocol.
    pub fn step(
        &mut self,
        model: &mut DitModel,
        streamer: &BlockStreamer,
        step_idx: usize,
        inputs: StepInputs<'_>,
    ) -> Result<Vec<f32>, PipelineError> {
        let StepInputs {
            timestep,
            latents,
            timing,
        } = inputs;
        let StepTiming {
            t_step,
            t_entry,
            concat_ms,
        } = timing;

        self.hooks.emit(JobEvent::Step {
            step: step_idx,
            total: self.total_steps,
        });
        // Oracle-scaled timestep: the scheduler stores `sigma * 1000`, the
        // transformer receives `t / 1000` (upstream diffusers semantics).
        let t = timestep / 1000.0;
        self.hooks.emit(JobEvent::Log(format!(
            "[Denoise] Step {}/{} (timestep: {:.4})...",
            step_idx + 1,
            self.total_steps,
            timestep
        )));

        let cond = DitConditioning {
            txt_embeddings: self.positive.txt_embeddings,
            txt_attention_mask: None,
            image_pad_mask: self.positive.image_pad_mask,
            img_shapes: self.positive.img_shapes,
            latents,
        };

        let mut gpu_perf: Option<StepPerf> = None;
        let mut t_fwd_ret: Option<Instant> = None;
        let v_pos = if self.hip {
            match model.forward_gpu(streamer, &cond, t) {
                Ok(v) => {
                    // Tail-trace anchor #1: the instant `forward_gpu`
                    // returned — everything between `done_at` and here is
                    // the forward's own return path (buffer drops, runner
                    // restore), everything after is job-layer glue.
                    t_fwd_ret = Some(Instant::now());
                    gpu_perf = Some(model.last_step_perf());
                    v
                }
                Err(e) => {
                    self.hooks.emit(JobEvent::Log(format!(
                        "[Denoise] Warning: GPU forward failed at step {}/{}: {e:?}; \
                         falling back to CPU streaming (slower)",
                        step_idx + 1,
                        self.total_steps
                    )));
                    model.forward_streaming(streamer, &cond, t)?
                }
            }
        } else {
            model.forward_streaming(streamer, &cond, t)?
        };

        // CFG: one extra logical forward per step on the negative embedding
        // (its own uncond runner on GPU). Both forwards return target-only
        // velocity rows, so the guided combine zips the two target vectors
        // directly — no ref-region arithmetic.
        let v = if let Some(neg) = self.negative {
            let cond_neg = DitConditioning {
                txt_embeddings: neg.txt_embeddings,
                txt_attention_mask: None,
                image_pad_mask: neg.image_pad_mask,
                img_shapes: self.positive.img_shapes,
                latents,
            };
            let v_neg = if self.hip {
                match model.forward_gpu_uncond(streamer, &cond_neg, t) {
                    Ok(v) => v,
                    Err(e) => {
                        self.hooks.emit(JobEvent::Log(format!(
                            "[Denoise] Warning: GPU uncond forward failed at step {}/{}: {e:?}; \
                             falling back to CPU streaming (slower)",
                            step_idx + 1,
                            self.total_steps
                        )));
                        model.forward_streaming(streamer, &cond_neg, t)?
                    }
                }
            } else {
                model.forward_streaming(streamer, &cond_neg, t)?
            };
            guided_velocity(&v_pos, &v_neg, self.cfg_scale)
        } else {
            v_pos
        };

        self.hooks.emit(JobEvent::Log(format!(
            "[Denoise] Step {}/{} completed in {:.2}s",
            step_idx + 1,
            self.total_steps,
            t_step.elapsed().as_secs_f32()
        )));
        // Tail-trace anchor #2: the instant the "Step completed" emit
        // returned (state mutex + tracing sink included).
        let t_completed_emit = Instant::now();

        // Per-stage GPU timing (KOKORIN_TIMING): sync-charged buckets,
        // reported as the delta since the previous step's report.
        if self.stage_timing {
            let now = model.stage_timing_report().unwrap_or_default();
            let d = now.since(&self.timing_prev);
            self.timing_prev = now;
            self.hooks.emit(JobEvent::Log(format!(
                "[Timing] step {}: transfers {:.0} ms | norms {:.0} ms | qkv {:.0} ms | \
                 qk+rope {:.0} ms | attn {:.0} ms | mlp {:.0} ms | final {:.0} ms | \
                 measured {:.0} ms | blocks {} | launches {}",
                step_idx + 1,
                d.transfers_ms,
                d.norms_ms,
                d.qkv_ms,
                d.qk_rope_ms,
                d.attention_ms,
                d.mlp_ms,
                d.final_ms,
                d.total_ms(),
                d.blocks,
                d.launches
            )));
        }

        // Tail-trace diagnostic: name the tail's owner before the perf line
        // consumes it. `fwd_ret` is the forward's own return path (done_at →
        // forward_gpu return: buffer drops, runner restore); `emit` is the
        // job-layer emit path (the "Step completed" log: state mutex +
        // tracing sink).
        if self.tail_trace {
            if let (Some(t_done), Some(t_ret)) =
                (gpu_perf.as_ref().and_then(|p| p.done_at), t_fwd_ret)
            {
                let fwd_ret_ms = t_ret.saturating_duration_since(t_done).as_secs_f64() * 1000.0;
                let emit_ms = t_completed_emit
                    .saturating_duration_since(t_ret)
                    .as_secs_f64()
                    * 1000.0;
                self.hooks.emit(JobEvent::Log(format!(
                    "[Denoise][tail] step {}/{} fwd_ret={:.1}ms emit={:.1}ms",
                    step_idx + 1,
                    self.total_steps,
                    fwd_ret_ms,
                    emit_ms
                )));
            }
        }

        if self.watermark_after_first_step && step_idx == 0 {
            emit_vram_watermark(self.hooks, "after step 1 (per-step scratch resident)");
        }

        // Sync-free per-step breakdown collected inside kokorin-dit
        // (`StepPerf`; host Instant wraps only). The lazy buckets (txt
        // chain, scratch alloc/re-upload) are reported on step 1 only —
        // they are nonzero only there.
        if let Some(p) = gpu_perf.as_ref() {
            perf::emit_step_perf(
                self.hooks,
                p,
                StepPerfCtx {
                    step_idx,
                    total_steps: self.total_steps,
                    t_step,
                    t_entry,
                    concat_ms,
                },
            );
        }

        // GPU gap tracking: close the step window with the internal-phase
        // marks reconstructed from `StepPerf`, then report where the GPU
        // idled inside this step.
        if self.gap.enabled() {
            let t_end = Instant::now();
            if let Some(prev_end) = self.gap_prev_end.take() {
                self.gap_windows.push((prev_end, t_step));
            }
            self.gap.mark_at(t_step, &format!("s{}", step_idx + 1));
            if let Some(p) = gpu_perf.as_ref() {
                self.gap.mark_step_phases(p);
            }
            self.gap.mark_at(t_end, "end");
            self.gap_windows.push((t_step, t_end));
            self.hooks.emit(JobEvent::Log(gap::format_step_report(
                step_idx + 1,
                self.total_steps,
                &self.gap.report_range(t_step, t_end),
            )));
            self.gap_prev_end = Some(t_end);
        }

        Ok(v)
    }

    /// Emits the loop-wide `[Denoise][gap]` summary once — which phase
    /// leaves the GPU idle. Call after the denoise loop; the tracker stops
    /// itself on drop either way.
    pub fn finish_gap(&mut self) {
        if self.gap.enabled() {
            self.hooks.emit(JobEvent::Log(gap::format_gap_summary(
                &self.gap.aggregate(&self.gap_windows),
            )));
            self.gap.stop();
        }
    }
}
