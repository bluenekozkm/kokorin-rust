//! Full-pipeline benchmark: fresh prompts, per-stage wall-clock,
//! and VRAM watermarks in one Markdown + JSON report.
//!
//! Every prompt is fresh by construction — the bench never touches the embed
//! cache — so each run pays the complete load path (encoder GGUF, DiT GGUF,
//! VAE safetensors) exactly like a first-of-its-kind request. Stages mirror
//! the staged text-to-image route (`run_generation_job` → `run_embed_job` +
//! `run_denoise_job`), split finer so load time is visible separately from
//! compute time:
//!
//! - `embed.load_and_encode` — encoder GGUF open + LM forward (per-block
//!   streaming loads happen here)
//! - `dit.open_parse` — GGUF map + header parse + non-block weights (CPU
//!   dequant)
//! - `dit.upload_blocks` — the block weights disk → VRAM
//! - `denoise` — the full denoise loop (`step_secs` carries per-step times)
//! - `vae.load` / `vae.decode` / `save`
//!
//! A background sampler polls `hipMemGetInfo` at 50 ms and keeps a per-stage
//! peak, so the report shows both the VRAM at each stage boundary and the
//! high-water mark inside it.

use std::collections::HashMap;
use std::path::Path;
use std::sync::atomic::{AtomicBool, Ordering};
use std::sync::{Arc, Mutex};
use std::time::{Duration, Instant};

use kokorin_config::Config;
use kokorin_dit::{BlockStreamer, DitModel};
use kokorin_encoder::{GgufTokenizerInfo, Qwen3VlLmModel};
use kokorin_gguf::GgufFile;
use kokorin_pipeline::denoise::{DenoiseConfig, DenoiseLoop};
use kokorin_pipeline::scheduler::FlowMatchEulerDiscreteScheduler;
use kokorin_pipeline::t2i::generate_normal_latents;
use kokorin_vae::{AutoencoderKLQwenImage21Decoder, GpuVaeDecoder, VaeWeights};
use serde::Serialize;

use crate::dit_setup::derive_dit_config;
use crate::error::JobError;
use crate::events::{JobEvent, JobHooks, JobPhase};
use crate::media::{save_rgb_image, tokenize_prompt};

/// Everything the bench needs: the prompt list (must be fresh — never encoded
/// before), the generation geometry, and where the report and images go.
pub struct BenchParams {
    pub prompts: Vec<String>,
    pub steps: u32,
    pub height: u32,
    pub width: u32,
    pub seed: u64,
    pub output_dir: std::path::PathBuf,
}

/// One timed stage: wall-clock, VRAM at the boundary, peak while it ran, and
/// the payload bytes it moved (when known) for throughput.
#[derive(Clone, Debug, Serialize)]
pub struct StageRecord {
    pub stage: String,
    pub secs: f64,
    /// Device-wide VRAM at stage end (GiB, `hipMemGetInfo`).
    pub vram_used_gib: f64,
    /// Peak device-wide VRAM observed while the stage ran (GiB).
    pub vram_peak_gib: f64,
    /// Bytes read/uploaded by the stage, when known.
    pub bytes: Option<u64>,
}

impl StageRecord {
    /// `bytes / secs` in GiB/s, when both are known and the stage moved data.
    pub fn throughput_gib_s(&self) -> Option<f64> {
        self.bytes
            .map(|bytes| bytes as f64 / (1024.0 * 1024.0 * 1024.0) / self.secs.max(1e-9))
    }
}

/// One prompt's full pipeline run.
#[derive(Clone, Debug, Serialize)]
pub struct RunRecord {
    pub prompt: String,
    pub seed: u64,
    pub total_secs: f64,
    pub stages: Vec<StageRecord>,
    /// Per-denoise-step wall-clock, step 1..n.
    pub step_secs: Vec<f64>,
    pub output: String,
}

impl RunRecord {
    /// The slowest named stage of this run (steps aggregate as `denoise`).
    pub fn slowest_stage(&self) -> Option<&StageRecord> {
        self.stages.iter().max_by(|a, b| a.secs.total_cmp(&b.secs))
    }
}

/// Machine-readable report, also rendered as Markdown next to the JSON.
#[derive(Clone, Debug, Serialize)]
pub struct BenchReport {
    pub steps: u32,
    pub height: u32,
    pub width: u32,
    pub vram_total_gib: f64,
    pub runs: Vec<RunRecord>,
}

impl BenchReport {
    /// Notebook-style Markdown: one table per run, then the aggregate.
    pub fn to_markdown(&self) -> String {
        let mut out = String::new();
        out.push_str(&format!(
            "# Kokorin pipeline bench — {} prompt(s), {} steps, {}x{}\n\n",
            self.runs.len(),
            self.steps,
            self.width,
            self.height
        ));
        out.push_str(&format!(
            "VRAM total: {:.2} GiB · each prompt is fresh (embed cache bypassed)\n\n",
            self.vram_total_gib
        ));

        for (idx, run) in self.runs.iter().enumerate() {
            out.push_str(&format!(
                "## Run {} — seed {}\n\n`{}`\n\n",
                idx, run.seed, run.prompt
            ));
            out.push_str(
                "| stage | time (s) | VRAM end (GiB) | VRAM peak (GiB) | moved | throughput |\n",
            );
            out.push_str("|---|---|---|---|---|---|\n");
            for stage in &run.stages {
                let moved = stage
                    .bytes
                    .map(|b| format!("{:.2} GiB", b as f64 / (1024.0 * 1024.0 * 1024.0)))
                    .unwrap_or_else(|| "—".to_string());
                let throughput = stage
                    .throughput_gib_s()
                    .map(|t| format!("{t:.2} GiB/s"))
                    .unwrap_or_else(|| "—".to_string());
                out.push_str(&format!(
                    "| {} | {:.3} | {:.2} | {:.2} | {} | {} |\n",
                    stage.stage,
                    stage.secs,
                    stage.vram_used_gib,
                    stage.vram_peak_gib,
                    moved,
                    throughput
                ));
            }
            if !run.step_secs.is_empty() {
                let avg = run.step_secs.iter().sum::<f64>() / run.step_secs.len() as f64;
                out.push_str(&format!(
                    "\nDenoise: {} steps, avg {avg:.3} s, min {:.3} s, max {:.3} s\n",
                    run.step_secs.len(),
                    run.step_secs
                        .iter()
                        .cloned()
                        .min_by(|a, b| a.total_cmp(b))
                        .unwrap_or(0.0),
                    run.step_secs
                        .iter()
                        .cloned()
                        .max_by(|a, b| a.total_cmp(b))
                        .unwrap_or(0.0),
                ));
            }
            if let Some(slowest) = run.slowest_stage() {
                out.push_str(&format!(
                    "\n**Slowest stage: `{}` at {:.3} s** (of {:.3} s total)\n\n",
                    slowest.stage, slowest.secs, run.total_secs
                ));
            }
        }

        out.push_str("## Aggregate across runs\n\n");
        let mut totals: Vec<(String, f64)> = Vec::new();
        let stage_names: Vec<String> = self
            .runs
            .first()
            .map(|r| r.stages.iter().map(|s| s.stage.clone()).collect())
            .unwrap_or_default();
        for name in stage_names {
            let sum: f64 = self
                .runs
                .iter()
                .flat_map(|r| r.stages.iter())
                .filter(|s| s.stage == name)
                .map(|s| s.secs)
                .sum();
            totals.push((name, sum));
        }
        totals.sort_by(|a, b| b.1.total_cmp(&a.1));
        out.push_str("| stage | total (s) | share |\n|---|---|---|\n");
        let grand: f64 = totals.iter().map(|(_, s)| *s).sum();
        for (name, secs) in &totals {
            out.push_str(&format!(
                "| {name} | {secs:.3} | {:.1}% |\n",
                100.0 * secs / grand.max(1e-9)
            ));
        }
        out
    }
}

/// Background VRAM sampler: polls `hipMemGetInfo` and keeps a per-stage peak.
struct VramSampler {
    stop: Arc<AtomicBool>,
    state: Arc<Mutex<SamplerState>>,
    handle: Option<std::thread::JoinHandle<()>>,
}

#[derive(Default)]
struct SamplerState {
    stage: String,
    peaks: HashMap<String, f64>,
    last_gib: f64,
}

impl VramSampler {
    fn start() -> Self {
        let stop = Arc::new(AtomicBool::new(false));
        let state = Arc::new(Mutex::new(SamplerState::default()));
        let handle = {
            let stop = Arc::clone(&stop);
            let state = Arc::clone(&state);
            std::thread::Builder::new()
                .name("kokorin-bench-vram".to_string())
                .spawn(move || {
                    while !stop.load(Ordering::SeqCst) {
                        if let Ok(info) = kokorin_backend::query_device_memory() {
                            let mut guard = state.lock().expect("sampler lock");
                            let used = info.used_gib();
                            guard.last_gib = used;
                            let stage = guard.stage.clone();
                            let peak = guard.peaks.entry(stage).or_insert(used);
                            if used > *peak {
                                *peak = used;
                            }
                        }
                        std::thread::sleep(Duration::from_millis(50));
                    }
                })
                .ok()
        };
        Self {
            stop,
            state,
            handle,
        }
    }

    fn set_stage(&self, name: &str) {
        let mut guard = self.state.lock().expect("sampler lock");
        guard.stage = name.to_string();
    }

    fn last_gib(&self) -> f64 {
        self.state.lock().expect("sampler lock").last_gib
    }

    fn peak_gib(&self, stage: &str) -> f64 {
        self.state
            .lock()
            .expect("sampler lock")
            .peaks
            .get(stage)
            .copied()
            .unwrap_or(0.0)
    }
}

impl Drop for VramSampler {
    fn drop(&mut self) {
        self.stop.store(true, Ordering::SeqCst);
        if let Some(handle) = self.handle.take() {
            let _ = handle.join();
        }
    }
}

/// Samples the boundary VRAM and logs one finished stage line.
fn complete_stage(
    sampler: &VramSampler,
    name: &str,
    secs: f64,
    bytes: Option<u64>,
    hooks: &JobHooks,
) -> StageRecord {
    let vram_used_gib = kokorin_backend::query_device_memory()
        .map(|info| info.used_gib())
        .unwrap_or(0.0);
    let record = StageRecord {
        stage: name.to_string(),
        secs,
        vram_used_gib,
        vram_peak_gib: sampler.peak_gib(name).max(vram_used_gib),
        bytes,
    };
    hooks.emit(JobEvent::Log(format!(
        "[Bench] {name}: {:.3} s (VRAM end {:.2} GiB, peak {:.2} GiB{})",
        secs,
        record.vram_used_gib,
        record.vram_peak_gib,
        record
            .throughput_gib_s()
            .map(|t| format!(", {t:.2} GiB/s"))
            .unwrap_or_default()
    )));
    record
}

/// Runs one closure as a named stage: labels the sampler, times the closure,
/// samples the boundary VRAM, and logs the line for the live feed.
fn run_stage<T>(
    sampler: &VramSampler,
    name: &str,
    bytes: Option<u64>,
    hooks: &JobHooks,
    f: impl FnOnce() -> Result<T, JobError>,
) -> Result<(T, StageRecord), JobError> {
    sampler.set_stage(name);
    let start = Instant::now();
    let out = f()?;
    let secs = start.elapsed().as_secs_f64();
    let record = complete_stage(sampler, name, secs, bytes, hooks);
    Ok((out, record))
}

/// Runs the benchmark end to end. Mirrors the staged text-to-image route but
/// never touches the embed cache, and returns the structured report which is
/// also written to `<output_dir>/bench-report.md` and `.json`.
pub fn run_bench(
    params: &BenchParams,
    config: &Config,
    hooks: &JobHooks,
) -> Result<BenchReport, JobError> {
    if params.prompts.is_empty() {
        return Err(JobError::InvalidArgument(
            "bench needs at least one prompt".into(),
        ));
    }
    let height = params.height;
    let width = params.width;
    if !height.is_multiple_of(32) || !width.is_multiple_of(32) {
        return Err(JobError::InvalidArgument(
            "bench resolution must be a multiple of 32".into(),
        ));
    }

    std::fs::create_dir_all(&params.output_dir)?;
    let dit_path = Path::new(&config.models.dit.path);
    let vae_path = Path::new(&config.models.vae.path);
    let lm_path = Path::new(&config.models.text_encoder.lm);
    for (component, path) in [
        ("dit", dit_path),
        ("vae", vae_path),
        ("text_encoder.lm", lm_path),
    ] {
        if !path.exists() {
            return Err(JobError::ModelNotFound {
                component,
                path: path.to_path_buf(),
            });
        }
    }
    let vae_bytes = std::fs::metadata(vae_path)?.len();
    let lm_bytes = std::fs::metadata(lm_path)?.len();
    let hip = config.runtime.backend == kokorin_config::Backend::Hip;

    let sampler = VramSampler::start();
    let vram_total_gib = kokorin_backend::query_device_memory()
        .map(|info| info.total_gib())
        .unwrap_or(0.0);
    let yield_every = config.runtime.yield_every.max(0) as u32;
    let dit_residency = config.memory.dit_weight_residency;
    let mut runs = Vec::new();

    for (idx, prompt) in params.prompts.iter().enumerate() {
        // Deterministic, distinct seed per prompt.
        let seed = params.seed.wrapping_add((idx as u64).wrapping_mul(7919));
        let output_path = params.output_dir.join(format!("output_{idx:02}.png"));
        let mut stages: Vec<StageRecord> = Vec::new();
        hooks.emit(JobEvent::Log(format!(
            "[Bench] Run {idx}: prompt {prompt:?}, seed {seed}"
        )));
        let t_run = Instant::now();

        // First HIP touch (context + library init) lands here, not in a
        // model-load stage.
        if hip {
            stages.push(
                run_stage(&sampler, "gpu.init", None, hooks, || {
                    unsafe {
                        let _ = kokorin_backend::ffi::kokorin_hip_device_synchronize();
                    }
                    Ok(())
                })?
                .1,
            );
        }

        // Stage 1: encoder — fresh prompt, full load every time.
        let (embeds, embed_record) = run_stage(
            &sampler,
            "embed.load_and_encode",
            Some(lm_bytes),
            hooks,
            || {
                hooks.emit(JobEvent::Phase(JobPhase::Embed));
                let lm_file = GgufFile::open(lm_path)?;
                let mut lm_model = Qwen3VlLmModel::from_gguf(&lm_file)?;
                // The resident set is loaded EXPLICITLY (no lazy
                // first-forward load).
                if hip {
                    lm_model
                        .ensure_resident(None)
                        .map_err(|e| JobError::Other(e.to_string()))?;
                }
                let tokenizer_info = GgufTokenizerInfo::from_gguf_meta(lm_file.meta()).ok();
                let vocab_size = lm_file
                    .tensor("token_embd.weight")
                    .map(|t| t.info.n_rows() as usize)
                    .unwrap_or(32000);
                let token_ids = tokenize_prompt(tokenizer_info.as_ref(), prompt, 0, vocab_size)?;
                let mut out = if hip {
                    lm_model.forward_gpu(&token_ids, None, None, None, true)?
                } else {
                    lm_model.forward(&token_ids, None)?
                };
                if tokenizer_info
                    .as_ref()
                    .is_some_and(|info| info.vocab.len() >= 1000)
                    && out.seq_len > kokorin_encoder::SYSTEM_PROMPT_DROP_TOKENS
                {
                    out.drop_tokens(kokorin_encoder::SYSTEM_PROMPT_DROP_TOKENS)
                        .map_err(|e| JobError::Other(e.to_string()))?;
                }
                drop(lm_model);
                drop(lm_file);
                Ok(out)
            },
        )?;
        stages.push(embed_record);

        // Stage 2a: DiT map + header + non-block weights (CPU dequant). The
        // streamer borrows the file, so these stages time manually instead of
        // through `run_stage`'s owned closure result. No `bytes`: the mapping
        // only faults the header + non-block pages here; the block payload is
        // accounted in `dit.upload_blocks`.
        let hh = 2 * (height as usize / 32);
        let ww = 2 * (width as usize / 32);
        let seq_len = hh * ww;
        sampler.set_stage("dit.open_parse");
        let t_open = Instant::now();
        let dit_file = GgufFile::open(dit_path)?;
        let streamer = BlockStreamer::new(&dit_file)?;
        let weights = streamer.load_weights()?;
        let dit_config = derive_dit_config(&dit_file, &streamer, &weights)?;
        let mut dit_model = DitModel::from_weights(weights, Vec::new(), dit_config)?;
        dit_model.set_yield_every(yield_every);
        stages.push(complete_stage(
            &sampler,
            "dit.open_parse",
            t_open.elapsed().as_secs_f64(),
            None,
            hooks,
        ));

        // Stage 2b: block weights disk → VRAM.
        if hip {
            sampler.set_stage("dit.upload_blocks");
            let t_upload = Instant::now();
            dit_model.load_blocks_gpu(&streamer, dit_residency)?;
            stages.push(complete_stage(
                &sampler,
                "dit.upload_blocks",
                t_upload.elapsed().as_secs_f64(),
                dit_model.gpu_blocks_vram_bytes().map(|b| b as u64),
                hooks,
            ));
        }

        // Stage 3: denoise loop (per-step wall-clock in `step_secs`).
        let context_dim = dit_model.config.context_dim;
        if embeds.embeds.is_empty() || !embeds.embeds.len().is_multiple_of(context_dim) {
            return Err(JobError::InvalidArgument(format!(
                "encoder output has {} values, not a multiple of context_dim {context_dim}",
                embeds.embeds.len()
            )));
        }
        let vlm_len = embeds.embeds.len() / context_dim;
        let mut image_pad_mask = vec![false; vlm_len];
        image_pad_mask.extend(std::iter::repeat_n(true, seq_len / 4));

        let mut scheduler = FlowMatchEulerDiscreteScheduler::default();
        scheduler.set_timesteps(params.steps as usize, seq_len)?;
        let latents_len = seq_len * dit_model.config.in_channels;
        let mut latents = generate_normal_latents(latents_len, seed);
        let timesteps = scheduler.timesteps().to_vec();

        sampler.set_stage("denoise");
        let t_denoise = Instant::now();
        let step_secs: std::sync::Mutex<Vec<f64>> =
            std::sync::Mutex::new(Vec::with_capacity(params.steps as usize));
        let mut denoise_loop = DenoiseLoop::new(DenoiseConfig {
            preview_every: 0,
            yield_every,
            sleep_on_yield: false,
            yield_sleep_ms: 10,
        });
        denoise_loop
            .run(
                &scheduler,
                &mut latents,
                &hooks.cancel,
                |step_idx, cur_latents| {
                    hooks.emit(JobEvent::Step {
                        step: step_idx,
                        total: params.steps as usize,
                    });
                    let t = timesteps[step_idx] / 1000.0;
                    let cond = kokorin_dit::DitConditioning {
                        txt_embeddings: &embeds.embeds,
                        txt_attention_mask: None,
                        image_pad_mask: &image_pad_mask,
                        img_shapes: &[(1usize, hh, ww)],
                        latents: cur_latents,
                    };
                    let t_step = Instant::now();
                    let result = if hip {
                        dit_model
                            .forward_gpu(&streamer, &cond, t)
                            .map_err(kokorin_pipeline::PipelineError::DitError)
                    } else {
                        dit_model
                            .forward_streaming(&streamer, &cond, t)
                            .map_err(kokorin_pipeline::PipelineError::DitError)
                    };
                    let elapsed = t_step.elapsed().as_secs_f64();
                    let v = result?;
                    step_secs.lock().expect("step times lock").push(elapsed);
                    if step_idx == 0 {
                        hooks.emit(JobEvent::Log(format!("[Bench] step 1: {elapsed:.3} s")));
                    }
                    Ok(v)
                },
                |_, _| Ok(()),
            )
            .map_err(|e| JobError::Other(format!("denoise loop failed at bench: {e}")))?;
        let denoise_secs = t_denoise.elapsed().as_secs_f64();
        let step_secs = std::mem::take(&mut *step_secs.lock().expect("step times lock"));
        stages.push(StageRecord {
            stage: "denoise".to_string(),
            secs: denoise_secs,
            vram_used_gib: sampler.last_gib(),
            vram_peak_gib: sampler.peak_gib("denoise"),
            bytes: None,
        });

        // Free DiT before the decode phase (phase exclusivity).
        drop(dit_model);
        drop(dit_file); // drops the streamer borrow with it
        if hip {
            unsafe {
                let _ = kokorin_backend::ffi::kokorin_hip_device_synchronize();
            }
        }

        // Stage 4: VAE load + decode + save.
        let (decoded, vae_record) =
            run_stage(&sampler, "vae.load", Some(vae_bytes), hooks, || {
                let vae_weights = VaeWeights::from_file(vae_path)?;
                let decoder = AutoencoderKLQwenImage21Decoder::from_weights(&vae_weights)?;
                drop(vae_weights);
                Ok(decoder)
            })?;
        stages.push(vae_record);
        let (decoded, decode_record) = run_stage(&sampler, "vae.decode", None, hooks, || {
            if hip {
                // decode_gpu consumes a RESIDENT decoder — the bench
                // uploads once per run and drops it after the decode.
                let gpu = GpuVaeDecoder::from_cpu(&decoded)?;
                let rgb =
                    gpu.decode_gpu(&latents, height, width, config.runtime.band_rows as usize)?;
                drop(gpu);
                Ok(rgb)
            } else {
                let rgb =
                    decoded.decode(&latents, height, width, config.runtime.band_rows as usize)?;
                Ok(rgb)
            }
        })?;
        stages.push(decode_record);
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
        drop(decoded);
        stages.push(
            run_stage(&sampler, "save", None, hooks, || {
                save_rgb_image(&output_path, &rgb, width, height)
            })?
            .1,
        );

        runs.push(RunRecord {
            prompt: prompt.clone(),
            seed,
            total_secs: t_run.elapsed().as_secs_f64(),
            stages,
            step_secs,
            output: output_path.display().to_string(),
        });
    }

    let report = BenchReport {
        steps: params.steps,
        height,
        width,
        vram_total_gib,
        runs,
    };
    let markdown_path = params.output_dir.join("bench-report.md");
    std::fs::write(&markdown_path, report.to_markdown())?;
    let json_path = params.output_dir.join("bench-report.json");
    std::fs::write(&json_path, serde_json::to_string_pretty(&report)?)?;
    hooks.emit(JobEvent::Log(format!(
        "[Bench] report written to {}",
        markdown_path.display()
    )));
    Ok(report)
}
