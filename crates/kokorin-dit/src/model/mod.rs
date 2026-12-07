//! Full DiT model graph for `QwenImage21Transformer2DModel`.
//!
//! 1. `img_in` / `txt_in` projections (txt chain: zero-centered RMSNorm →
//!    `in_layer` → GELU(tanh) → `out_layer`).
//! 2. Joint assembly: `cat(txt, zeros(T/4)).repeat_interleave(repeats)` with
//!    the image positions overwritten by the projected latents in order.
//! 3. Per-token 3-axis RoPE tables ([16, 56, 56], theta 10000).
//! 4. `num_layers` single-stream blocks with the shared row-selected
//!    modulation (`causal_condition`: text/condition tokens modulate from
//!    `t = 0`, target-image tokens from the sampled timestep).
//! 5. Final scale-only AdaLN + `proj_out`, keeping only the target rows.

pub mod config;
pub mod forward;
pub mod joint;

pub use config::DitConfig;
pub use joint::assemble_joint;

use crate::error::DitError;
use crate::gpu::{GpuBlockWeights, GpuDiTRunner};
use crate::streaming::BlockStreamer;
use crate::weights::DitWeights;
use forward::check_block_shapes;
use kokorin_backend::{HipStream, YieldScheduler};
use kokorin_config::{DitWeightResidency, KvCacheStorage};
use std::time::Instant;

/// Full DiT Transformer model graph.
pub struct DitModel {
    pub config: DitConfig,
    pub weights: DitWeights,
    /// Job-invariant head rows (temb(0) + its modulation row), computed once
    /// at construction. Valid for the model's whole life: the head weights
    /// never change afterwards (LoRA only touches blocks), so every denoise
    /// step — and every cfg forward — reuses them instead of recomputing.
    pub head_consts: crate::modulation::HeadConsts,
    /// Optional owned blocks (for in-memory CPU reference execution).
    pub blocks: Vec<crate::streaming::DitBlockTensors>,
    pub runner: Option<GpuDiTRunner>,
    /// Secondary GPU execution runner for unconditional (CFG) forward passes.
    pub uncond_runner: Option<GpuDiTRunner>,
    /// Fully resident GPU blocks (optional; loaded via `load_blocks_gpu`).
    pub gpu_blocks: Vec<GpuBlockWeights>,
    /// Residency the resident blocks were loaded with.
    pub weight_residency: Option<DitWeightResidency>,
    pub yield_every: u32,
    /// Per-stage GPU timing request for the denoise loop.
    pub stage_timing: bool,
    /// Optional LoRA model adapting the DiT layers.
    pub lora: Option<crate::lora::DitLoraModel>,
    /// Prefix KV-cache request for the GPU denoise loop
    /// (`runtime.use_kv_cache`). `false` — the struct default — runs the
    /// uncached full-sequence path; the job layer copies the config knob
    /// here at model setup.
    pub use_kv_cache: bool,
    /// Where the prefix KV cache lives (`runtime.kv_cache_storage`). Only
    /// meaningful while `use_kv_cache` is set; the job layer copies the
    /// config knob here at model setup.
    pub kv_cache_storage: KvCacheStorage,
    /// Merged raw weight bytes for the storage-streamed GPU path, built
    /// lazily per adapted tensor at first step (`crate::lora::StreamMergeCache`).
    /// Empty without an adapter; rebuilt exactly once per adapter generation
    /// at `set_lora`, which fails loud on a second attach.
    stream_merge_cache: crate::lora::StreamMergeCache,
    /// Plain-data wall-clock stats of the last resident block load (upload +
    /// LoRA bake), filled by `load_blocks_gpu_streamed` for the job layer's
    /// `[Handoff] gpu_blocks=...` line. `None` before the first streamed load.
    pub gpu_block_load_stats: Option<crate::gpu::GpuBlockLoadStats>,
}

impl DitModel {
    /// Builds a model from pre-loaded weights and in-memory blocks.
    pub fn from_weights(
        weights: DitWeights,
        blocks: Vec<crate::streaming::DitBlockTensors>,
        config: DitConfig,
    ) -> Result<Self, DitError> {
        weights.validate(
            config.hidden_dim,
            config.in_channels,
            config.out_channels,
            config.context_dim,
        )?;
        config.effective_head_dim()?;
        for block in &blocks {
            check_block_shapes(block, &config)?;
        }
        let head_consts = crate::modulation::HeadConsts::new(&weights, &config);
        Ok(Self {
            config,
            weights,
            head_consts,
            blocks,
            runner: None,
            uncond_runner: None,
            gpu_blocks: Vec::new(),
            weight_residency: None,
            yield_every: 0,
            stage_timing: false,
            lora: None,
            use_kv_cache: false,
            kv_cache_storage: KvCacheStorage::Device,
            stream_merge_cache: crate::lora::StreamMergeCache::empty(),
            gpu_block_load_stats: None,
        })
    }

    /// Loads the full model including all blocks into memory from `BlockStreamer`.
    pub fn from_streamer(streamer: &BlockStreamer, config: DitConfig) -> Result<Self, DitError> {
        let weights = streamer.load_weights()?;
        let head_dim = config.effective_head_dim()?;
        weights.validate(
            config.hidden_dim,
            config.in_channels,
            config.out_channels,
            config.context_dim,
        )?;

        let mut blocks = Vec::with_capacity(config.num_blocks);
        for i in 0..config.num_blocks {
            let block = streamer.load_block(i, head_dim)?;
            check_block_shapes(&block, &config)?;
            blocks.push(block);
        }

        let head_consts = crate::modulation::HeadConsts::new(&weights, &config);
        Ok(Self {
            config,
            weights,
            head_consts,
            blocks,
            runner: None,
            uncond_runner: None,
            gpu_blocks: Vec::new(),
            weight_residency: None,
            yield_every: 0,
            stage_timing: false,
            lora: None,
            use_kv_cache: false,
            kv_cache_storage: KvCacheStorage::Device,
            stream_merge_cache: crate::lora::StreamMergeCache::empty(),
            gpu_block_load_stats: None,
        })
    }

    /// Builds a streaming model: global weights are materialized, transformer
    /// blocks stay on storage (`self.blocks` is left empty).
    pub fn from_streamer_streaming(
        streamer: &BlockStreamer,
        config: DitConfig,
    ) -> Result<Self, DitError> {
        let weights = streamer.load_weights()?;
        config.effective_head_dim()?;
        weights.validate(
            config.hidden_dim,
            config.in_channels,
            config.out_channels,
            config.context_dim,
        )?;
        let head_consts = crate::modulation::HeadConsts::new(&weights, &config);
        Ok(Self {
            config,
            weights,
            head_consts,
            blocks: Vec::new(),
            runner: None,
            uncond_runner: None,
            gpu_blocks: Vec::new(),
            weight_residency: None,
            yield_every: 0,
            stage_timing: false,
            lora: None,
            use_kv_cache: false,
            kv_cache_storage: KvCacheStorage::Device,
            stream_merge_cache: crate::lora::StreamMergeCache::empty(),
            gpu_block_load_stats: None,
        })
    }

    /// Attaches or merges a LoRA adapter into the DiT model.
    /// If CPU blocks are resident, the LoRA weights are merged directly into
    /// them; if GPU blocks are resident, the merged delta is baked into the
    /// resident buffers in place once ([`DitModel::bake_lora_gpu_blocks`]).
    /// When blocks are loaded later — the production order — the
    /// `load_blocks_gpu` / `load_blocks_gpu_streamed` hooks run that bake on
    /// the freshly uploaded blocks instead, and the storage-streamed forward
    /// path memoizes merged raw bytes per adapted tensor
    /// ([`crate::lora::StreamMergeCache`]). The denoise loop itself never
    /// applies LoRA: the forwards consume baked/merged weights.
    ///
    /// Fails loud if an adapter is already attached: CPU blocks are baked
    /// cumulatively (and GPU blocks in place), so a second attach would
    /// corrupt the weights while `self.lora` kept only the last adapter.
    /// Rebuild the model to change adapters.
    pub fn set_lora(&mut self, lora: crate::lora::DitLoraModel) -> Result<(), DitError> {
        if self.lora.is_some() {
            return Err(DitError::LoraError(
                "a LoRA adapter is already attached to this model; rebuilding it with the new \
                 adapter is required before attaching another"
                    .to_string(),
            ));
        }
        if !self.blocks.is_empty() {
            lora.merge_into_cpu_blocks(&mut self.blocks, self.config.hidden_dim)?;
        }
        self.lora = Some(lora);
        // Fresh cache for this adapter generation (the double-attach guard
        // above keeps it one-shot); the streamed GPU path fills slots lazily
        // at first step.
        self.stream_merge_cache = crate::lora::StreamMergeCache::new(self.config.num_blocks);
        self.invalidate_kv_capture();
        if !self.gpu_blocks.is_empty() {
            self.bake_lora_gpu_blocks(None, None)?;
        }
        Ok(())
    }

    /// Invalidates the prefix KV-capture marker on the bound runner, if any:
    /// any weights-mutating entry point (LoRA attach/bake, block reload)
    /// must force the next step of this model to PREFILL again — decoding
    /// against a cache captured from pre-mutation weights would silently
    /// reuse stale prefix K/V when a following job fingerprints identically
    /// (same embeds/shapes, different weights).
    fn invalidate_kv_capture(&mut self) {
        if let Some(r) = self.runner.as_mut() {
            r.kv_capture_fingerprint = 0;
        }
        if let Some(r) = self.uncond_runner.as_mut() {
            r.kv_capture_fingerprint = 0;
        }
    }

    /// One-time weight-space LoRA bake into the resident GPU blocks
    /// (`gpu::bake_lora_into_gpu_blocks`). No-op without resident blocks or an
    /// attached adapter. `stream` overrides the dispatch stream (the streamed
    /// load hook passes the stream the blocks were uploaded on); without it
    /// the runner's own stream is used. `stats` optionally collects the bake
    /// wall-clock numbers for the job layer (the streamed load path passes a
    /// accumulator through so upload and bake land in one
    /// [`crate::gpu::GpuBlockLoadStats`]).
    fn bake_lora_gpu_blocks(
        &mut self,
        stream: Option<&HipStream>,
        stats: Option<&mut crate::gpu::GpuBlockLoadStats>,
    ) -> Result<(), DitError> {
        if self.gpu_blocks.is_empty() {
            return Ok(());
        }
        let Some(lora) = self.lora.as_ref() else {
            return Ok(());
        };
        if lora.is_empty() {
            return Ok(());
        }
        // The bake dispatches through a guard; a runner is created on the fly
        // when none is bound yet (attach/load happen before the first step).
        let mut created;
        let runner = match self.runner.as_mut() {
            Some(r) => r,
            None => {
                created = GpuDiTRunner::new(None);
                &mut created
            }
        };
        let stream = stream.or(runner.stream.as_ref());
        crate::gpu::bake_lora_into_gpu_blocks(
            &mut runner.guard,
            &mut runner.scheduler,
            &mut self.gpu_blocks,
            lora,
            self.config.hidden_dim,
            stream,
            stats,
        )
    }

    /// Pre-loads all DiT transformer blocks directly into GPU VRAM.
    pub fn load_blocks_gpu(
        &mut self,
        streamer: &BlockStreamer,
        residency: DitWeightResidency,
    ) -> Result<(), DitError> {
        let head_dim = self.config.effective_head_dim()?;
        let n_blocks = streamer.block_count().min(self.config.num_blocks);
        self.gpu_blocks.clear();
        self.gpu_blocks.reserve(n_blocks);
        let resolved = streamer.resolve_residency(residency);
        let stream = self.runner.as_ref().and_then(|r| r.stream.as_ref());
        for i in 0..n_blocks {
            let block =
                streamer.load_block_gpu(i, self.config.hidden_dim, head_dim, resolved, stream)?;
            self.gpu_blocks.push(block);
        }
        self.weight_residency = Some(resolved);
        // Production attach order (`set_lora` before the boundary load, as in
        // the DiT upload job and the bf16 sync fallback): bake into the fresh
        // blocks so the denoise loop consumes merged weights. Passing no
        // stream keeps the bake on the runner's own stream — the same one the
        // mapped uploads above used.
        self.bake_lora_gpu_blocks(None, None)?;
        self.invalidate_kv_capture();
        Ok(())
    }

    /// Pre-loads all DiT transformer blocks into GPU VRAM through the chunked upload pipeline.
    pub fn load_blocks_gpu_streamed(
        &mut self,
        streamer: &BlockStreamer,
        residency: DitWeightResidency,
        scheduler: &mut YieldScheduler,
        cancel: &std::sync::atomic::AtomicBool,
        stream: Option<&HipStream>,
    ) -> Result<(), DitError> {
        let resolved = streamer.resolve_residency(residency);
        if resolved != DitWeightResidency::Q8 {
            return Err(DitError::InvalidShape(
                "the streamed DiT load is Q8-resident only: the file does not resolve to Q8_0 \
                 block matrices — load the bf16 fallback synchronously via load_blocks_gpu"
                    .to_string(),
            ));
        }
        let head_dim = self.config.effective_head_dim()?;
        let n_blocks = streamer.block_count().min(self.config.num_blocks);
        self.gpu_blocks.clear();
        self.gpu_blocks.reserve(n_blocks);
        let mut load_stats = crate::gpu::GpuBlockLoadStats::default();
        for i in 0..n_blocks {
            let t_upload = Instant::now();
            let block = streamer.load_block_gpu_q8_streamed(
                i,
                self.config.hidden_dim,
                head_dim,
                stream,
                scheduler,
                cancel,
            )?;
            load_stats.upload_ms += t_upload.elapsed().as_secs_f64() * 1000.0;
            load_stats.blocks += 1;
            self.gpu_blocks.push(block);
        }
        self.weight_residency = Some(resolved);
        // Same attach-order contract as `load_blocks_gpu`; the bake runs on
        // the stream the raw Q8_0 bytes were just streamed up on.
        self.bake_lora_gpu_blocks(stream, Some(&mut load_stats))?;
        self.gpu_block_load_stats = Some(load_stats);
        self.invalidate_kv_capture();
        Ok(())
    }

    /// Total resident VRAM of the uploaded blocks.
    pub fn gpu_blocks_vram_bytes(&self) -> Option<usize> {
        if self.gpu_blocks.is_empty() {
            None
        } else {
            Some(
                self.gpu_blocks
                    .iter()
                    .map(GpuBlockWeights::vram_bytes)
                    .sum(),
            )
        }
    }

    /// True when the resident blocks keep their raw Q8_0 bytes in VRAM.
    pub fn weights_are_q8_resident(&self) -> bool {
        matches!(self.gpu_blocks.first(), Some(GpuBlockWeights::Q8(_)))
    }

    /// Plain-data stats of the last resident block load (streamed upload +
    /// LoRA bake wall time), from `load_blocks_gpu_streamed`. `None` before
    /// the first streamed load.
    pub fn gpu_block_load_stats(&self) -> Option<crate::gpu::GpuBlockLoadStats> {
        self.gpu_block_load_stats
    }

    /// Sync-free per-step wall-clock breakdown of the LAST GPU forward
    /// (`forward_gpu` / `forward_streaming_gpu`; reset at the top of every
    /// GPU step). Cheap plain-data clone for the job layer's
    /// `[Denoise][perf]` line — all zeros before the first GPU step and on
    /// the CPU paths.
    pub fn last_step_perf(&self) -> crate::gpu::StepPerf {
        self.runner
            .as_ref()
            .map(|r| r.step_perf)
            .unwrap_or_default()
    }

    /// Requests per-stage GPU timing for subsequent forwards.
    pub fn set_stage_timing(&mut self, enabled: bool) {
        self.stage_timing = enabled;
        if let Some(r) = &mut self.runner {
            if r.timing_enabled != enabled {
                r.set_timing_enabled(enabled);
            }
        }
        if let Some(r) = &mut self.uncond_runner {
            if r.timing_enabled != enabled {
                r.set_timing_enabled(enabled);
            }
        }
    }

    /// Cumulative stage timings collected so far.
    pub fn stage_timing_report(&self) -> Option<crate::gpu::DiTStageTiming> {
        if !self.stage_timing {
            return None;
        }
        self.runner.as_ref().map(|r| r.timing())
    }

    /// Requests the prefix KV-cache decode for subsequent GPU denoise loops
    /// (`runtime.use_kv_cache`). Applied to the internal runner at the next
    /// `forward_gpu`; the decode fails loud when the geometry cannot serve it.
    pub fn set_use_kv_cache(&mut self, enabled: bool) {
        self.use_kv_cache = enabled;
        if let Some(r) = &mut self.runner {
            r.kv_cache_enabled = enabled;
            if !enabled {
                r.kv_capture_fingerprint = 0;
            }
        }
        if let Some(r) = &mut self.uncond_runner {
            r.kv_cache_enabled = enabled;
            if !enabled {
                r.kv_capture_fingerprint = 0;
            }
        }
    }

    /// Whether the prefix KV-cache decode is requested for this model.
    pub fn use_kv_cache(&self) -> bool {
        self.use_kv_cache
    }

    /// Sets where the prefix KV cache lives (`runtime.kv_cache_storage`).
    /// Only meaningful while the cache is enabled; takes effect at the next
    /// step's scratch build, which drops and re-reserves a mismatched cache.
    pub fn set_kv_cache_storage(&mut self, storage: KvCacheStorage) {
        self.kv_cache_storage = storage;
    }

    /// Sets the GPU-yield cadence divisor (0 = unlimited / no yield).
    pub fn set_yield_every(&mut self, yield_every: u32) {
        self.yield_every = yield_every;
        if let Some(r) = &mut self.runner {
            r.set_yield_every(yield_every);
        }
        if let Some(r) = &mut self.uncond_runner {
            r.set_yield_every(yield_every);
        }
    }

    /// Frees all device buffers and synchronizes the GPU device.
    pub fn drop_device(&mut self) -> Result<(), DitError> {
        self.gpu_blocks.clear();
        if let Some(runner) = self.runner.as_mut() {
            runner.drop_device()?;
        }
        self.runner = None;
        if let Some(runner) = self.uncond_runner.as_mut() {
            runner.drop_device()?;
        }
        self.uncond_runner = None;
        unsafe {
            let _ = kokorin_backend::ffi::kokorin_hip_device_synchronize();
        }
        Ok(())
    }

    /// Parks the DiT model, releasing GPU memory and synchronizing the device.
    pub fn park(&mut self) -> Result<(), DitError> {
        self.drop_device()
    }

    /// Re-binds or re-initializes GPU runner resources ready for another inference / denoise step.
    pub fn rebind(&mut self) -> Result<(), DitError> {
        if self.runner.is_none() {
            self.runner = Some(GpuDiTRunner::default());
        }
        Ok(())
    }
}
