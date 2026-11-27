//! Typed handoff slots and the concrete [`UploadJob`]s of the phase chain.
//! Each engine-run job streams ONE component's weights to VRAM on the
//! prefetch worker and parks the finished model in a shared slot; the
//! orchestrator drains the slot after `PrefetchEngine::wait()` (or re-runs
//! the job inline at the boundary — degrade-to-sync).
//!
//! Host-RAM rule (engine contract): every job here
//! streams through the constant pinned ring
//! (`kokorin_backend::transfer::upload_file_range`) or the chunked pipeline
//! behind it — never a whole-model host buffer. The one documented exception
//! is the bf16 DiT fallback residency, whose mapped whole-tensor memcpy
//! (`DitModel::load_blocks_gpu`) stays and runs synchronously at the phase
//! boundary instead of on the engine.
//!
//! The embed load is deliberately NOT an engine job: it is the FIRST phase —
//! there is no compute to overlap — and its models borrow their GGUF
//! mappings, so they cannot cross a thread. [`EmbedLoadJob::run`] executes
//! inline on the orchestrator thread and still loads tower + LM
//! CONCURRENTLY (two scoped threads inside `run`, both joined).

use std::path::PathBuf;
use std::sync::atomic::{AtomicBool, Ordering};
use std::sync::{Arc, Mutex};

use kokorin_backend::{HipStream, YieldScheduler};
use kokorin_config::{Backend, DitWeightResidency, VisionBackend};
use kokorin_dit::{BlockStreamer, DitModel};
use kokorin_encoder::{GpuVisionTower, Qwen3VlLmModel, VisionTower};
use kokorin_gguf::GgufFile;
use kokorin_mem::{MemError, UploadJob};
use kokorin_vae::{
    AutoencoderKLQwenImage21Decoder, AutoencoderKLQwenImage21Encoder, GpuVaeDecoder, GpuVaeEncoder,
    VaeWeights,
};

/// Shared handoff slot: the engine-run job parks its model here, the
/// orchestrator drains it after `wait()`.
pub type Slot<T> = Arc<Mutex<Option<T>>>;

/// Creates an empty slot.
pub fn slot<T>() -> Slot<T> {
    Arc::new(Mutex::new(None))
}

/// Takes the model out of a slot, if any.
pub fn drain<T>(slot: &Slot<T>) -> Option<T> {
    slot.lock().expect("slot lock poisoned").take()
}

/// True when a model sits in the slot WITHOUT taking it out (the phase that
/// owns the slot drains it).
pub fn peek<T>(slot: &Slot<T>) -> bool {
    slot.lock().expect("slot lock poisoned").is_some()
}

// ---------------------------------------------------------------------------
// Embed load (inline; tower + LM concurrently)
// ---------------------------------------------------------------------------

/// The loaded vision tower of the embed phase: GPU (bf16-resident) or CPU
/// (f32), exactly one side filled — decided by `runtime.vision_backend` +
/// `runtime.backend` at load time.
pub struct LoadedTower<'a> {
    pub gpu: Option<GpuVisionTower>,
    pub cpu: Option<VisionTower<'a>>,
}

impl<'a> LoadedTower<'a> {
    /// True when no tower is loaded (text-only job).
    pub fn is_none(&self) -> bool {
        self.gpu.is_none() && self.cpu.is_none()
    }
}

/// The models of the embed phase, resident TOGETHER (one shared
/// lifecycle): the LM (large models: full-VRAM Q8_0 resident set already
/// uploaded via `ensure_resident`) plus the vision tower when the job has
/// reference images. Both release at the ONE embed boundary.
pub struct LoadedEmbed<'a> {
    pub lm: Qwen3VlLmModel<'a>,
    pub tower: LoadedTower<'a>,
}

/// Parameter bag of the embed phase load. See the module docs for why this
/// job runs inline instead of on the prefetch engine.
#[derive(Clone, Copy, Debug)]
pub struct EmbedLoadJob {
    pub backend: Backend,
    pub vision_backend: VisionBackend,
    pub yield_every: u32,
}

impl EmbedLoadJob {
    /// Loads the LM and (when `mmproj_file` is given) the vision tower
    /// CONCURRENTLY — two scoped threads inside `run`, both joined. The LM
    /// thread builds the model and, on the HIP backend, uploads the
    /// full-VRAM Q8_0 resident set (`ensure_resident`);
    /// the tower thread builds the GPU (bf16-resident) or CPU (f32) tower.
    /// The files stay owned by the caller; the returned models borrow them.
    pub fn run<'a>(
        &self,
        hooks: &crate::events::JobHooks,
        lm_file: &'a GgufFile,
        mmproj_file: Option<&'a GgufFile>,
    ) -> Result<LoadedEmbed<'a>, MemError> {
        let hip = self.backend == Backend::Hip;
        // Same device probe the forward pass uses (`forward_gpu_with_retention`):
        // a HIP-configured run on a machine without a GPU takes the CPU probe
        // branches, so the resident upload must not be attempted either.
        let has_gpu = kokorin_backend::HipDevice::count()
            .map(|c| c > 0)
            .unwrap_or(false);
        let use_gpu_tower = self.vision_backend == VisionBackend::Gpu && hip && has_gpu;
        let yield_every = self.yield_every;

        let loaded_in_scope = std::thread::scope(|scope| {
            let lm_thread = scope.spawn(move || -> Result<Qwen3VlLmModel<'a>, MemError> {
                let mut lm = Qwen3VlLmModel::from_gguf(lm_file)
                    .map_err(|e| MemError::PrefetchFailed(format!("LM load failed: {e}")))?;
                lm.set_yield_every(yield_every);
                if hip && has_gpu {
                    // Explicit resident-Q8 upload: per-block progress keeps
                    // the "[TextEncoder] resident load block l/n" lines.
                    let mut progress = |l: usize, n: usize| {
                        hooks.emit(crate::events::JobEvent::Log(format!(
                            "[TextEncoder] resident load block {}/{} → VRAM...",
                            l + 1,
                            n
                        )));
                    };
                    lm.ensure_resident(Some(&mut progress))
                        .map_err(|e| MemError::PrefetchFailed(format!("LM load failed: {e}")))?;
                }
                Ok(lm)
            });

            let tower_thread = mmproj_file.map(|file| {
                scope.spawn(move || -> Result<LoadedTower<'a>, MemError> {
                    if use_gpu_tower {
                        let gpu = GpuVisionTower::from_gguf(file, yield_every).map_err(|e| {
                            MemError::PrefetchFailed(format!("tower load failed: {e}"))
                        })?;
                        Ok(LoadedTower {
                            gpu: Some(gpu),
                            cpu: None,
                        })
                    } else {
                        let cpu = VisionTower::from_gguf(file).map_err(|e| {
                            MemError::PrefetchFailed(format!("tower load failed: {e}"))
                        })?;
                        Ok(LoadedTower {
                            gpu: None,
                            cpu: Some(cpu),
                        })
                    }
                })
            });

            let lm = lm_thread.join().map_err(|panic| {
                MemError::PrefetchFailed(format!("LM load thread panicked: {panic:?}"))
            })??;
            let tower = match tower_thread {
                Some(handle) => handle.join().map_err(|panic| {
                    MemError::PrefetchFailed(format!("tower load thread panicked: {panic:?}"))
                })??,
                None => LoadedTower {
                    gpu: None,
                    cpu: None,
                },
            };
            Ok::<LoadedEmbed<'a>, MemError>(LoadedEmbed { lm, tower })
        })?;

        // Cancellation between the two loads fails loud instead of returning
        // a half-loaded phase.
        if hooks.cancel.is_cancelled() {
            return Err(MemError::Cancelled);
        }
        Ok(loaded_in_scope)
    }
}

// ---------------------------------------------------------------------------
// DiT load (engine or inline; Q8 streamed / bf16 mapped at the boundary)
// ---------------------------------------------------------------------------

/// Streams the DiT transformer blocks to VRAM through the CHUNKED pipeline
/// (Q8-resident path): per-tensor file ranges via `upload_file_range` into
/// `GpuBlockTensorsQ8` (`DitModel::load_blocks_gpu_streamed`), yield cadence
/// driven by a job-local `YieldScheduler`, cancel observed between tensors.
/// The finished model lands in `model`. `hooks` (optional) carries the
/// `[Handoff]` per-stage load lines — the same log idiom as the orchestrator,
/// emitted from the thread that runs the job.
pub struct DitLoadJob {
    pub dit_path: PathBuf,
    pub dit_weight_residency: DitWeightResidency,
    pub yield_every: u32,
    pub prefetch_gib: f64,
    pub lora: Vec<kokorin_config::LoraConfig>,
    pub model: Slot<DitModel>,
    pub hooks: Option<crate::events::JobHooks>,
}

impl DitLoadJob {
    /// Builds the job after resolving the file's residency: `None` when the
    /// file does not resolve to the Q8-resident path — the bf16 fallback
    /// stays a synchronous boundary load (`DitModel::load_blocks_gpu`),
    /// never a background job.
    pub fn for_file(
        dit_path: PathBuf,
        dit_weight_residency: DitWeightResidency,
        yield_every: u32,
        prefetch_gib: f64,
        lora: Vec<kokorin_config::LoraConfig>,
        model: Slot<DitModel>,
        hooks: Option<crate::events::JobHooks>,
    ) -> Result<Option<Arc<dyn UploadJob>>, MemError> {
        let file = GgufFile::open(&dit_path)
            .map_err(|e| MemError::PrefetchFailed(format!("DiT GGUF open failed: {e}")))?;
        let streamer = BlockStreamer::new(&file)
            .map_err(|e| MemError::PrefetchFailed(format!("DiT streamer failed: {e}")))?;
        if streamer.resolve_residency(dit_weight_residency) != DitWeightResidency::Q8 {
            return Ok(None);
        }
        Ok(Some(Arc::new(DitLoadJob {
            dit_path,
            dit_weight_residency,
            yield_every,
            prefetch_gib,
            lora,
            model,
            hooks,
        })))
    }
}

impl UploadJob for DitLoadJob {
    fn name(&self) -> &str {
        "dit-weights"
    }

    fn gib(&self) -> f64 {
        self.prefetch_gib
    }

    fn run(&self, stream: &HipStream, cancel: &AtomicBool) -> Result<(), MemError> {
        // [Handoff] per-stage brackets: host `Instant` wraps around the
        // existing calls, nothing else. The job carries no handoff origin —
        // a prefetched load runs on the engine worker WHILE the reference
        // encode is still going — so each stage reports its own wall plus
        // the elapsed time since this run started (`load_ms`) instead of a
        // `total_since_encode_ms`.
        let emit = |line: String| {
            if let Some(hooks) = self.hooks.as_ref() {
                hooks.emit(crate::events::JobEvent::Log(line));
            }
        };
        let t_run = std::time::Instant::now();
        let stage_line = |stage: &str, t: std::time::Instant| -> String {
            format!(
                "[Handoff] stage={stage} ms={:.1} load_ms={:.1}",
                t.elapsed().as_secs_f64() * 1000.0,
                t_run.elapsed().as_secs_f64() * 1000.0,
            )
        };

        let t_stage = std::time::Instant::now();
        let file = GgufFile::open(&self.dit_path)
            .map_err(|e| MemError::PrefetchFailed(format!("DiT GGUF open failed: {e}")))?;
        let streamer = BlockStreamer::new(&file)
            .map_err(|e| MemError::PrefetchFailed(format!("DiT streamer failed: {e}")))?;
        emit(stage_line("gguf_open", t_stage));

        let t_stage = std::time::Instant::now();
        let weights = streamer
            .load_weights()
            .map_err(|e| MemError::PrefetchFailed(format!("DiT weights failed: {e}")))?;
        emit(stage_line("host_dequant_weights", t_stage));

        let dit_config = crate::dit_setup::derive_dit_config(&file, &streamer, &weights)
            .map_err(|e| MemError::PrefetchFailed(format!("DiT config derivation failed: {e}")))?;
        let mut model = DitModel::from_weights(weights, Vec::new(), dit_config)
            .map_err(|e| MemError::PrefetchFailed(format!("DiT model build failed: {e}")))?;
        model.set_yield_every(self.yield_every);

        if !self.lora.is_empty() {
            let t_stage = std::time::Instant::now();
            let combined =
                crate::phase::load_merged_lora(&self.lora).map_err(MemError::PrefetchFailed)?;
            model
                .set_lora(combined)
                .map_err(|e| MemError::PrefetchFailed(format!("LoRA attachment failed: {e}")))?;
            emit(stage_line("lora_adapter_load", t_stage));
        }

        let mut scheduler = YieldScheduler::new(self.yield_every);
        let t_stage = std::time::Instant::now();
        model
            .load_blocks_gpu_streamed(
                &streamer,
                self.dit_weight_residency,
                &mut scheduler,
                cancel,
                Some(stream),
            )
            .map_err(|e| MemError::PrefetchFailed(format!("streamed DiT load failed: {e}")))?;
        emit(stage_line("gpu_block_upload", t_stage));
        if let Some(stats) = model.gpu_block_load_stats {
            emit(format!(
                "[Handoff] gpu_blocks={} upload_ms={:.1} bake_ms={:.1} bake_syncs={}",
                stats.blocks, stats.upload_ms, stats.bake_ms, stats.bake_syncs
            ));
        }
        if !model.weights_are_q8_resident() {
            return Err(MemError::PrefetchFailed(
                "streamed DiT load produced a non-Q8-resident model".to_string(),
            ));
        }

        *self.model.lock().expect("dit slot lock poisoned") = Some(model);
        Ok(())
    }
}

// ---------------------------------------------------------------------------
// VAE encoder / decoder loads (engine or inline; small)
// ---------------------------------------------------------------------------

/// Uploads the VAE ENCODER weights to VRAM: safetensors → CPU encoder struct
/// → `GpuVaeEncoder::from_cpu` on the worker thread.
pub struct VaeEncoderLoadJob {
    pub vae_path: PathBuf,
    pub vram_gib: f64,
    pub encoder: Slot<GpuVaeEncoder>,
}

impl UploadJob for VaeEncoderLoadJob {
    fn name(&self) -> &str {
        "vae-encoder"
    }

    fn gib(&self) -> f64 {
        self.vram_gib
    }

    fn run(&self, _stream: &HipStream, cancel: &AtomicBool) -> Result<(), MemError> {
        if cancel.load(Ordering::SeqCst) {
            return Err(MemError::Cancelled);
        }
        let weights = VaeWeights::from_file(&self.vae_path)
            .map_err(|e| MemError::PrefetchFailed(format!("VAE weights failed: {e}")))?;
        if cancel.load(Ordering::SeqCst) {
            return Err(MemError::Cancelled);
        }
        let cpu = AutoencoderKLQwenImage21Encoder::from_weights(&weights)
            .map_err(|e| MemError::PrefetchFailed(format!("VAE encoder build failed: {e}")))?;
        drop(weights);
        let gpu = GpuVaeEncoder::from_cpu(&cpu)
            .map_err(|e| MemError::PrefetchFailed(format!("VAE encoder upload failed: {e}")))?;
        *self.encoder.lock().expect("encoder slot lock poisoned") = Some(gpu);
        Ok(())
    }
}

/// Uploads the VAE DECODER weights to VRAM: safetensors → CPU decoder struct
/// → `GpuVaeDecoder::from_cpu` on the worker thread.
pub struct VaeDecoderLoadJob {
    pub vae_path: PathBuf,
    pub vram_gib: f64,
    pub decoder: Slot<GpuVaeDecoder>,
}

impl UploadJob for VaeDecoderLoadJob {
    fn name(&self) -> &str {
        "vae-decoder"
    }

    fn gib(&self) -> f64 {
        self.vram_gib
    }

    fn run(&self, _stream: &HipStream, cancel: &AtomicBool) -> Result<(), MemError> {
        if cancel.load(Ordering::SeqCst) {
            return Err(MemError::Cancelled);
        }
        let weights = VaeWeights::from_file(&self.vae_path)
            .map_err(|e| MemError::PrefetchFailed(format!("VAE weights failed: {e}")))?;
        if cancel.load(Ordering::SeqCst) {
            return Err(MemError::Cancelled);
        }
        let cpu = AutoencoderKLQwenImage21Decoder::from_weights(&weights)
            .map_err(|e| MemError::PrefetchFailed(format!("VAE decoder build failed: {e}")))?;
        drop(weights);
        let gpu = GpuVaeDecoder::from_cpu(&cpu)
            .map_err(|e| MemError::PrefetchFailed(format!("VAE decoder upload failed: {e}")))?;
        *self.decoder.lock().expect("decoder slot lock poisoned") = Some(gpu);
        Ok(())
    }
}
