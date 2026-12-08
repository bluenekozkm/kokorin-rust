//! Phase-chain orchestration for the job routes: the (route, knobs) →
//! [`PhaseSpec`] plan builder, the [`PhaseRig`] that owns the
//! [`PhaseChain`] + [`PrefetchEngine`] + handoff slots, and the shared
//! boundary driver.
//!
//! The phase chains:
//!
//! - Edit + gpu-banded ref-encode: `embed` → `ref-encode` → `denoise` →
//!   `decode`.
//! - Edit + cpu-fp32 ref-encode, and t2i: `embed` → `denoise` → `decode`
//!   (a full embed-cache hit starts the chain one phase later).
//!
//! While a phase computes, the NEXT phase's component uploads in the
//! background ([`PrefetchEngine`], one job in flight, constant pinned
//! ring). Where the next phase's weights cannot fit the current phase's
//! free VRAM (t2i embed→denoise: ~10.7 + ~8.24 > 16 GiB; edit
//! embed→denoise on the cpu-fp32 knob; and `memory.prefetch = off` always),
//! the same upload job runs synchronously at the boundary: the engine
//! preflight refuses the submit and the orchestrator runs the job inline
//! after the free.
//!
//! Boundary protocol order (never relaxed): device sync FIRST, then drop +
//! verify of the old phase's models, then `verify_release`, then `advance` +
//! obtain the next phase (engine wait or inline job run), then `preflight` +
//! `verify_loaded` + the `[VRAM]` watermark. The next phase is never
//! allocated before the old phase's teardown sync.

use std::path::{Path, PathBuf};
use std::sync::atomic::AtomicBool;
use std::sync::Arc;

use kokorin_config::{Config, DitWeightResidency, KvCacheStorage, Prefetch, RefEncodeBackend};
use kokorin_dit::{BlockStreamer, DitModel};
use kokorin_encoder::{lm_dims_from_meta, resident_need_bytes};
use kokorin_gguf::GgufFile;
use kokorin_mem::{MemError, MemoryGate, PhaseChain, PhaseSpec, PrefetchEngine, UploadJob};
use kokorin_vae::{GpuVaeDecoder, GpuVaeEncoder};

use crate::diag::{emit_vram_watermark, sync_device_logged};
use crate::error::JobError;
use crate::events::{JobEvent, JobHooks};
use crate::slots::{drain, peek, slot, DitLoadJob, VaeDecoderLoadJob, VaeEncoderLoadJob};

const BYTES_PER_GIB: f64 = 1024.0 * 1024.0 * 1024.0;

/// Emits one `[Handoff]` sub-bucket line for a boundary-protocol step. Host
/// `Instant` arithmetic only; the originating timer stays untouched. The
/// boundary `label` disambiguates the lines when several boundaries run in
/// one job (the sub-buckets fire at every crossing), and
/// `total_since_encode_ms` is `-` when no handoff origin was set.
fn emit_handoff_stage(
    hooks: &JobHooks,
    handoff_t0: Option<std::time::Instant>,
    stage: &str,
    label: &str,
    ms: f64,
) {
    let total_since_encode = match handoff_t0 {
        Some(t0) => format!("{:.1}", t0.elapsed().as_secs_f64() * 1000.0),
        None => "-".to_string(),
    };
    hooks.emit(JobEvent::Log(format!(
        "[Handoff] stage={stage} ms={ms:.1} total_since_encode_ms={total_since_encode} boundary=\"{label}\""
    )));
}

/// Step-scratch margin on top of the DiT weight footprint: the ~0.9 GiB
/// step scratch (dequant workspace ~0.38 GiB + step activations, attention
/// and RoPE ~0.53 GiB) PLUS the ~0.17 GiB hipBLASLt library state that the
/// 8.24 GiB measured watermark counts.
const DIT_STEP_MARGIN_GIB: f64 = 1.1;

/// Activation margin of the embed phase on top of the manifest footprints
/// (resident Q8 set incl. its own 0.5 GiB preflight margin + tower weights):
/// tower activations, the joint sequence and the LM forward's staging.
/// Measured envelope: 1.0 GiB.
const EMBED_ACTIVATIONS_MARGIN_GIB: f64 = 1.0;

/// Per-band scratch margin of a banded VAE encode on top of the fp32 weight
/// copies (band input + output rows; small but not zero).
const VAE_BAND_MARGIN_GIB: f64 = 0.1;

/// Band-activation term of the banded DECODE direction: the measured decode
/// watermark is ~1.57 GiB against ~0.3 GiB of fp32 weights, i.e. ~1.3 GiB
/// of live band buffers near full resolution. The encode direction walks
/// /1-resolution inputs with much smaller bands and stays inside
/// `VAE_BAND_MARGIN_GIB`. Planned conservatively at 1.0 GiB.
const DECODE_BAND_ACTIVATION_GIB: f64 = 1.0;

// ---------------------------------------------------------------------------
// Manifest-derived footprints (never hardcoded model sizes)
// ---------------------------------------------------------------------------

/// Embed-phase footprint: LM full-VRAM Q8_0 resident need (payloads, norms,
/// one scratch, and the load path's own 0.5 GiB margin, from the GGUF
/// metadata exactly like `resident.rs`'s preflight), plus the vision
/// tower's file size (its bf16-resident payload ≈ its manifest), plus the
/// activation margin. Only called for plans that HAVE an embed phase — a
/// full cache hit never opens the LM GGUF.
pub(crate) fn embed_needs_gib(config: &Config, has_refs: bool) -> Result<f64, JobError> {
    let lm_path = Path::new(&config.models.text_encoder.lm);
    let lm_file = GgufFile::open(lm_path)?;

    // Preferred estimate: the exact resident-load need (payloads + norms +
    // scratch + the load path's own 0.5 GiB margin) from the GGUF metadata.
    // A file that cannot support the Q8-resident load (synthetic fixtures,
    // non-Q8 exports) cannot fail the PLAN — the load itself fails loud in
    // the phase — so the estimate degrades to the whole file size there.
    fn resident_need_from_meta(file: &GgufFile) -> Result<u64, kokorin_encoder::EncoderError> {
        let (layers, hidden, heads, kv_heads, head_dim) = lm_dims_from_meta(file);
        resident_need_bytes(file, layers, hidden, heads, kv_heads, head_dim)
    }
    let lm_bytes = match resident_need_from_meta(&lm_file) {
        Ok(bytes) => bytes,
        Err(_) => std::fs::metadata(lm_path)?.len(),
    };

    let tower_bytes = if has_refs {
        std::fs::metadata(Path::new(&config.models.text_encoder.mmproj))?.len()
    } else {
        0
    };

    Ok(lm_bytes as f64 / BYTES_PER_GIB
        + tower_bytes as f64 / BYTES_PER_GIB
        + EMBED_ACTIVATIONS_MARGIN_GIB)
}

/// DiT footprints from the GGUF manifest: `(prefetch_gib, needs_gib)`.
/// `prefetch_gib` is what the background job uploads (raw Q8_0 block bytes
/// and the per-GEMM dequant workspace); `needs_gib` adds the measured step
/// margin for the phase preflight.
pub(crate) fn dit_gib(config: &Config) -> Result<(f64, f64), JobError> {
    let file = GgufFile::open(Path::new(&config.models.dit.path))?;
    let streamer = BlockStreamer::new(&file)?;
    let weights_bytes = streamer.block_weight_bytes() as f64;
    let workspace_bytes = streamer.dequant_workspace_bytes() as f64;
    let prefetch = (weights_bytes + workspace_bytes) / BYTES_PER_GIB;
    Ok((prefetch, prefetch + DIT_STEP_MARGIN_GIB))
}

/// Prefix KV-cache footprint (`runtime.use_kv_cache = true`) for a job with
/// `prefix_rows` joint-sequence prefix rows (text + reference rows, expanded):
/// `kokorin_dit::kv_cache_bytes(num_blocks, prefix_rows, hidden)` from the
/// DiT GGUF manifest — no hardcoded model sizes, same rule as `dit_gib`.
pub(crate) fn kv_cache_gib(config: &Config, prefix_rows: usize) -> Result<f64, JobError> {
    let file = GgufFile::open(Path::new(&config.models.dit.path))?;
    let blocks = BlockStreamer::new(&file)?.block_count();
    if blocks == 0 {
        return Err(JobError::Other(format!(
            "DiT GGUF {} declares no block_count — cannot size the prefix KV cache",
            config.models.dit.path
        )));
    }
    let info = file.meta().find("txt_in.in_layer.weight").ok_or_else(|| {
        JobError::Other(format!(
            "DiT GGUF {} has no txt_in.in_layer.weight tensor — cannot size the prefix KV cache",
            config.models.dit.path
        ))
    })?;
    // Row-major torch shape [out = hidden, in = context].
    let hidden = *info.shape_row_major().first().ok_or_else(|| {
        JobError::Other(
            "txt_in.in_layer.weight has no dims — cannot size the prefix KV cache".to_string(),
        )
    })? as usize;
    Ok(kokorin_dit::kv_cache_bytes(blocks, prefix_rows, hidden) as f64 / BYTES_PER_GIB)
}

/// True prefix rows of the joint sequence for the prefix KV-cache ledger:
/// one row per text slot (`false`) and [`kokorin_dit::IMG_TOKENS_PER_SLOT`]
/// rows per image slot (`true`) over the ENCODER's VLM slot mask — the mask
/// BEFORE the appended target slots, which is exactly the region
/// `JointLayout::build` recovers as `vlm_len = mask_len - target_slots` and
/// expands into the sequence prefix the KV cache captures. Feeding it the
/// joint mask (target slots included) would over-declare the cache; both
/// call sites pass the encoder output's mask for that reason.
pub(crate) fn kv_prefix_rows(image_pad_mask: &[bool]) -> usize {
    image_pad_mask
        .iter()
        .map(|&is_image| {
            if is_image {
                kokorin_dit::IMG_TOKENS_PER_SLOT
            } else {
                1
            }
        })
        .sum()
}

/// P3 shared-prefix rows for the KV-cache ledger: rows up to and including
/// the last image slot of the encoder's VLM slot mask (the same mask
/// [`kv_prefix_rows`] counts over). The neg cache declares only the rows
/// past this bound (its unique trailing text); the shared rows live in the
/// pos cache. `None` when the mask carries no image slot — the shared-prefix
/// design is inactive and the neg cache keeps the whole prefix.
pub(crate) fn shared_prefix_slot_rows(image_pad_mask: &[bool]) -> Option<usize> {
    kokorin_dit::shared_prefix_slot_rows(image_pad_mask)
}

/// VAE weight footprint: the GPU copies are fp32 (`from_host_slice` of the
/// CPU structs), i.e. 2 bytes/elem in the bf16 safetensors become 4 — 2 ×
/// the file size — plus the small encode-band scratch margin. One shared VAE
/// file feeds both directions, so both carry the whole-file bound (the safe
/// side for every guard). Decode-phase needs add
/// [`DECODE_BAND_ACTIVATION_GIB`] on top.
pub(crate) fn vae_gib(config: &Config) -> Result<f64, JobError> {
    let bytes = std::fs::metadata(Path::new(&config.models.vae.path))?.len() as f64;
    Ok(2.0 * bytes / BYTES_PER_GIB + VAE_BAND_MARGIN_GIB)
}

// ---------------------------------------------------------------------------
// Plan builder
// ---------------------------------------------------------------------------

/// Footprints of one route, derived once at job start.
#[derive(Clone, Copy, Debug)]
pub(crate) struct Footprints {
    /// Embed-phase need; `0.0` when the plan has no embed phase (full cache
    /// hit) so no LM/mmproj file is even opened.
    pub embed: f64,
    pub dit_prefetch: f64,
    pub dit_needs: f64,
    /// VAE weights + encode-band margin (ref-encode phase need and both VAE
    /// prefetch allowances).
    pub vae_enc: f64,
    /// VAE weights (decode prefetch allowance).
    pub vae_dec: f64,
    /// Decode-phase need: weights + the measured band-activation term.
    pub vae_dec_needs: f64,
}

impl Footprints {
    /// Derives every footprint once per job. `include_embed` is false for
    /// plans without an embed phase (full cache hit) — the LM/mmproj files
    /// are then never opened.
    pub(crate) fn derive(config: &Config, include_embed: bool) -> Result<Self, JobError> {
        let (dit_prefetch, dit_needs) = dit_gib(config)?;
        let vae_enc = vae_gib(config)?;
        Ok(Self {
            embed: if include_embed {
                embed_needs_gib(config, true)?
            } else {
                0.0
            },
            dit_prefetch,
            dit_needs,
            vae_enc,
            vae_dec: vae_enc,
            vae_dec_needs: vae_enc + DECODE_BAND_ACTIVATION_GIB,
        })
    }
}

fn spec(name: &'static str, needs: f64, next: f64) -> PhaseSpec {
    PhaseSpec {
        name,
        needs_gib: needs,
        next_prefetch_gib: next,
    }
}

/// t2i chain: `embed` → `denoise` → `decode`. The embed→denoise hop never
/// fits a 16 GiB card (~10.7 + ~8.24), so the embed phase prefetches
/// nothing — the DiT loads at the boundary. With a full cache hit the chain
/// starts at `denoise`.
pub(crate) fn t2i_plan(f: &Footprints, embed_cached: bool) -> Vec<PhaseSpec> {
    let denoise = spec("denoise", f.dit_needs, f.vae_dec);
    let decode = spec("decode", f.vae_dec_needs, 0.0);
    if embed_cached {
        vec![denoise, decode]
    } else {
        vec![spec("embed", f.embed, 0.0), denoise, decode]
    }
}

/// Edit chain per the `runtime.ref_encode_backend` knob and the embed-cache
/// state. gpu-banded: `embed(prefetch vae-enc)` → `ref-encode(prefetch
/// dit)` → `denoise(prefetch vae-dec)` → `decode`. cpu-fp32 has no encoder
/// phase (the refs encode on CPU inside the denoise-phase prep); a full
/// cache hit starts the chain at the first real phase.
pub(crate) fn edit_plan(
    f: &Footprints,
    embed_cached: bool,
    gpu_ref_encode: bool,
) -> Vec<PhaseSpec> {
    let denoise = spec("denoise", f.dit_needs, f.vae_dec);
    let decode = spec("decode", f.vae_dec, 0.0);
    match (gpu_ref_encode, embed_cached) {
        (true, false) => vec![
            spec("embed", f.embed, f.vae_enc),
            spec("ref-encode", f.vae_enc, f.dit_prefetch),
            denoise,
            decode,
        ],
        (true, true) => vec![
            spec("ref-encode", f.vae_enc, f.dit_prefetch),
            denoise,
            decode,
        ],
        (false, false) => vec![spec("embed", f.embed, 0.0), denoise, decode],
        (false, true) => vec![denoise, decode],
    }
}

// ---------------------------------------------------------------------------
// PhaseRig — chain + engine + slots
// ---------------------------------------------------------------------------

/// Injectable device-synchronize hook (production: `sync_device_logged`);
/// tests record the boundary order with a no-op.
pub(crate) type SyncFn = Box<dyn Fn(&JobHooks, &str) + Send + Sync>;

/// Injectable `[VRAM]` watermark hook (production: `emit_vram_watermark`).
pub(crate) type WatermarkFn = Box<dyn Fn(&JobHooks, &str) + Send + Sync>;

/// One route's phase machinery: the ledger, the optional background engine,
/// and the typed handoff slots. Owned by the top-level job
/// (`run_generation_job` / `run_edit_job`) and passed `&mut` through the
/// phase functions.
pub(crate) struct PhaseRig {
    pub chain: PhaseChain,
    /// `None` when `memory.prefetch = off`: every next phase's weights load
    /// synchronously at the boundary.
    pub engine: Option<PrefetchEngine>,
    pub dit: crate::slots::Slot<DitModel>,
    pub vae_encoder: crate::slots::Slot<GpuVaeEncoder>,
    pub vae_decoder: crate::slots::Slot<GpuVaeDecoder>,
    sync: SyncFn,
    watermark: WatermarkFn,
    /// Name of the job currently in flight (submitted for the NEXT phase),
    /// or `None` when the boundary must load inline.
    in_flight: Option<String>,
    /// Origin of the `[Handoff]` instrumentation (the moment the reference
    /// VAE encode returned), set by the edit-route orchestrator. The
    /// boundary protocol then reports each sub-bucket's
    /// `total_since_encode_ms`; `None` (every other route/boundary) prints
    /// `-` there. Pure logging state — never read for behavior.
    pub(crate) handoff_t0: Option<std::time::Instant>,
    /// Wall ms of the last boundary `obtain` step (the DiT wait-drain or
    /// inline load), for the job layer's `[Handoff]` summary line.
    pub(crate) last_obtain_ms: f64,
}

impl PhaseRig {
    /// Production wiring: VRAM queries read the backend, the engine gets a
    /// dedicated non-blocking stream, `memory.prefetch = off` disables the
    /// engine entirely.
    pub(crate) fn new(plan: Vec<PhaseSpec>, config: &Config) -> Self {
        let engine = match config.memory.prefetch {
            Prefetch::Off => None,
            Prefetch::Auto | Prefetch::On => {
                let gate = MemoryGate::from_config(&config.memory);
                Some(PrefetchEngine::spawn_non_blocking(
                    Box::new(|| {
                        let (free_bytes, _total) = kokorin_backend::memory::get_device_memory()?;
                        Ok(free_bytes as f64 / BYTES_PER_GIB)
                    }),
                    gate,
                ))
            }
        };
        Self::with_parts(
            plan,
            engine,
            Box::new(sync_device_logged),
            Box::new(emit_vram_watermark),
        )
    }

    /// Wires the rig with injected parts (CPU-only tests).
    pub(crate) fn with_parts(
        plan: Vec<PhaseSpec>,
        engine: Option<PrefetchEngine>,
        sync: SyncFn,
        watermark: WatermarkFn,
    ) -> Self {
        Self::with_queries(
            plan,
            engine,
            sync,
            watermark,
            Box::new(|| Ok(100.0)),
            Box::new(|| Ok(0.0)),
        )
    }

    /// Full test wiring: injected parts AND injected chain queries
    /// (production wiring reads the backend; CPU-only tests drive every
    /// guard without touching HIP).
    pub(crate) fn with_queries(
        plan: Vec<PhaseSpec>,
        engine: Option<PrefetchEngine>,
        sync: SyncFn,
        watermark: WatermarkFn,
        free_vram_gib: kokorin_mem::FreeVramGibFn,
        tracked_device_gib: kokorin_mem::TrackedDeviceGibFn,
    ) -> Self {
        Self {
            chain: PhaseChain::with_queries(plan, free_vram_gib, tracked_device_gib),
            engine,
            dit: slot(),
            vae_encoder: slot(),
            vae_decoder: slot(),
            sync,
            watermark,
            in_flight: None,
            handoff_t0: None,
            last_obtain_ms: 0.0,
        }
    }

    /// The name of the phase the route is in.
    pub(crate) fn phase_name(&self) -> &'static str {
        self.chain.current().name
    }

    /// False when the current phase is the plan's last (the orchestrator
    /// finishes instead of crossing another boundary).
    pub(crate) fn has_next(&self) -> bool {
        self.chain.remaining() > 1
    }

    /// Whether the boundary should drain the engine instead of loading
    /// inline (test observation; the boundary consults `in_flight`
    /// internally).
    #[cfg(test)]
    pub(crate) fn has_in_flight(&self) -> bool {
        self.in_flight.is_some()
    }

    /// AFTER this phase's load landed: the ledger's `verify_loaded` guard,
    /// then the `[VRAM]` watermark.
    pub(crate) fn phase_loaded(&self, hooks: &JobHooks) -> Result<(), JobError> {
        self.chain.verify_loaded()?;
        let label = format!("after {} load", self.phase_name());
        (self.watermark)(hooks, &label);
        Ok(())
    }

    /// Offers the NEXT phase's upload to the engine (submit right after the
    /// current phase's load verified, so it overlaps this phase's compute).
    ///
    /// Returns `true` when the job is in flight. `false` means the boundary
    /// must load inline — the engine is disabled (`memory.prefetch = off`),
    /// the job is larger than the plan's prefetch allowance for this hop
    /// (a bigger card may admit the upload but `verify_release` would then
    /// trip on it — the plan decides, the submit gate enforces), or the VRAM
    /// preflight refused (the documented park fallback). Every logged
    /// refusal is loud; every other failure (busy, gate, cancel) is loud.
    pub(crate) fn submit_next(
        &mut self,
        job: Arc<dyn UploadJob>,
        hooks: &JobHooks,
    ) -> Result<bool, JobError> {
        let Some(engine) = self.engine.as_mut() else {
            return Ok(false);
        };
        if hooks.cancel.is_cancelled() {
            // A cancelled job submits nothing; the next explicit cancel check
            // (denoise loop / boundary) aborts loud.
            return Ok(false);
        }
        let allowance = self.chain.current().next_prefetch_gib;
        if job.gib() > allowance {
            hooks.emit(JobEvent::Log(format!(
                "[Prefetch] {}: refused by the phase plan (job {:.2} GiB > next-phase allowance {allowance:.2} GiB); loading at the phase boundary",
                job.name(),
                job.gib()
            )));
            return Ok(false);
        }
        match engine.submit(Arc::clone(&job)) {
            Ok(()) => {
                hooks.emit(JobEvent::Log(format!(
                    "[Prefetch] {}: submitted ({:.2} GiB)",
                    job.name(),
                    job.gib()
                )));
                self.in_flight = Some(job.name().to_owned());
                Ok(true)
            }
            Err(MemError::PreflightFailed {
                name,
                need_gib,
                free_gib,
            }) => {
                hooks.emit(JobEvent::Log(format!(
                    "[Prefetch] {name}: preflight refused (need {need_gib:.2} GiB + 0.50 GiB margin > free {free_gib:.2} GiB); loading at the phase boundary"
                )));
                Ok(false)
            }
            Err(error) => Err(error.into()),
        }
    }

    /// Drains a finished in-flight job's slot, or runs `inline` when nothing
    /// was submitted (prefetch off / preflight refused) — the shared
    /// "obtain the next phase's models" step of the boundary. A worker
    /// failure degrades to the inline path (re-run, loud about the retry).
    pub(crate) fn obtain(
        &mut self,
        hooks: &JobHooks,
        inline: &mut dyn FnMut(&JobHooks) -> Result<(), JobError>,
    ) -> Result<(), JobError> {
        let Some(name) = self.in_flight.take() else {
            return inline(hooks);
        };
        let started = std::time::Instant::now();
        let Some(engine) = self.engine.as_mut() else {
            return inline(hooks);
        };
        if let Err(error) = engine.wait() {
            hooks.emit(JobEvent::Log(format!(
                "[Prefetch] {name}: worker failed ({error}); retrying synchronously at the boundary"
            )));
            return inline(hooks);
        }
        hooks.emit(JobEvent::Log(format!(
            "[Prefetch] {name}: completed in {:.2}s",
            started.elapsed().as_secs_f32()
        )));
        Ok(())
    }

    /// Crosses one phase boundary, IN THIS ORDER:
    ///
    /// 1. device sync (`label` names the release — device idle before
    ///    teardown);
    /// 2. `drop` — the old phase's `drop_device` per component (the closure
    ///    owns the models);
    /// 3. `chain.verify_release()` — the old phase must be gone (the delta
    ///    guard allows the prefetched next phase);
    /// 4. `chain.advance()` + `chain.preflight()`;
    /// 5. `obtain` — drain the engine's slot or run the job inline;
    /// 6. `chain.verify_loaded()` + the `[VRAM]` watermark.
    pub(crate) fn boundary(
        &mut self,
        hooks: &JobHooks,
        label: &str,
        drop: &mut dyn FnMut(&JobHooks) -> Result<(), JobError>,
        inline: &mut dyn FnMut(&JobHooks) -> Result<(), JobError>,
    ) -> Result<(), JobError> {
        if hooks.cancel.is_cancelled() {
            if let Some(engine) = self.engine.as_ref() {
                engine.cancel();
            }
            return Err(MemError::Cancelled.into());
        }
        // 1. Device idle before teardown.
        let t = std::time::Instant::now();
        (self.sync)(hooks, label);
        emit_handoff_stage(
            hooks,
            self.handoff_t0,
            "boundary_device_sync",
            label,
            t.elapsed().as_secs_f64() * 1000.0,
        );
        // 2. Release this phase's models (drop + verify per component). The
        //    drop closure is timed by its caller (`drop_encoder` etc.).
        drop(hooks)?;
        // 3. Old phase gone; next phase may legitimately be resident.
        let t = std::time::Instant::now();
        self.chain.verify_release()?;
        emit_handoff_stage(
            hooks,
            self.handoff_t0,
            "verify_release",
            label,
            t.elapsed().as_secs_f64() * 1000.0,
        );
        // 4. Advance the ledger; free VRAM must hold the next phase's need
        //    before anything else is allocated — crediting the bytes the
        //    PREVIOUS phase's allowance licensed to be resident already (the
        //    prefetched weights reduce `free` by exactly themselves).
        let t = std::time::Instant::now();
        self.chain.advance();
        self.chain.preflight_credited()?;
        emit_handoff_stage(
            hooks,
            self.handoff_t0,
            "advance_preflight",
            label,
            t.elapsed().as_secs_f64() * 1000.0,
        );
        // 5. Obtain the next phase's models: wait-drain the engine when a
        //    job was submitted, else/degraded run the job inline. The
        //    closure works on the slots only — the rig is not borrowed.
        let t = std::time::Instant::now();
        self.obtain(hooks, inline)?;
        self.last_obtain_ms = t.elapsed().as_secs_f64() * 1000.0;
        emit_handoff_stage(
            hooks,
            self.handoff_t0,
            "dit_obtain",
            label,
            self.last_obtain_ms,
        );
        // 6. Everything resident belongs to the next phase now.
        self.chain.verify_loaded()?;
        let watermark = format!("after {} load", self.phase_name());
        (self.watermark)(hooks, &watermark);
        Ok(())
    }

    /// Final teardown after the last phase: sync, drop, release guard.
    /// No `advance` — the chain ends here.
    pub(crate) fn finish(
        &mut self,
        hooks: &JobHooks,
        label: &str,
        drop: &mut dyn FnMut(&JobHooks) -> Result<(), JobError>,
    ) -> Result<(), JobError> {
        (self.sync)(hooks, label);
        drop(hooks)?;
        self.chain.verify_release()?;
        Ok(())
    }
}

/// Runs an [`UploadJob`] synchronously on the calling thread (inline
/// boundary path / degrade-to-sync): dedicated stream, run, unconditional
/// stream synchronize — the same shape as the engine's worker body.
pub(crate) fn run_job_inline(job: &dyn UploadJob, cancel: &AtomicBool) -> Result<(), MemError> {
    let stream = kokorin_backend::HipStream::create_non_blocking()?;
    let result = job.run(&stream, cancel);
    let synced = stream.synchronize();
    drop(stream);
    result.and(synced.map_err(MemError::from))
}

// ---------------------------------------------------------------------------
// Concrete "submit / obtain next phase" helpers
// ---------------------------------------------------------------------------

/// Knobs the DiT phase needs to (re)build a load on demand.
#[derive(Clone)]
pub(crate) struct DitPhaseSpec {
    pub dit_path: PathBuf,
    pub dit_weight_residency: DitWeightResidency,
    pub yield_every: u32,
    pub prefetch_gib: f64,
    pub lora: Vec<kokorin_config::LoraConfig>,
    /// `runtime.use_kv_cache`: the prefix KV-cache decode request handed to
    /// the model after load (the decode itself fails loud when the geometry
    /// cannot serve it).
    pub use_kv_cache: bool,
    /// `runtime.kv_cache_storage`: where the captured rows live. On
    /// `host_pinned` the denoise phase's VRAM need excludes the cache and
    /// the jobs routes gate the pinned bytes against MemAvailable instead.
    pub kv_cache_storage: KvCacheStorage,
}

impl DitPhaseSpec {
    pub(crate) fn from_config(config: &Config, yield_every: u32, f: &Footprints) -> Self {
        Self {
            dit_path: PathBuf::from(&config.models.dit.path),
            dit_weight_residency: config.memory.dit_weight_residency,
            yield_every,
            prefetch_gib: f.dit_prefetch,
            lora: config.lora.clone(),
            use_kv_cache: config.runtime.use_kv_cache,
            kv_cache_storage: config.runtime.kv_cache_storage,
        }
    }

    fn streamed_job(
        &self,
        hooks: &JobHooks,
        slot: crate::slots::Slot<DitModel>,
    ) -> Result<Option<Arc<dyn UploadJob>>, MemError> {
        // The engine-ready `Arc<dyn UploadJob>` serves both paths: the
        // engine's `submit` and the inline runner (`&dyn UploadJob`). The
        // hooks clone carries the `[Handoff]` per-stage load lines.
        DitLoadJob::for_file(
            self.dit_path.clone(),
            self.dit_weight_residency,
            self.yield_every,
            self.prefetch_gib,
            self.lora.clone(),
            slot,
            Some(hooks.clone()),
        )
    }
}

/// Loads every configured LoRA adapter from disk and merges them into one
/// `DitLoraModel`, in config order.
///
/// The one shared implementation for the boundary path
/// ([`apply_lora_to_model`]) and the streamed load job
/// (`crate::slots::DitLoadJob::run`); the two call sites map the error string
/// into `JobError` / `MemError` respectively. Callers pass a non-empty
/// `configs` slice (both already guard that).
pub(crate) fn load_merged_lora(
    configs: &[kokorin_config::LoraConfig],
) -> Result<kokorin_dit::DitLoraModel, String> {
    debug_assert!(
        !configs.is_empty(),
        "load_merged_lora needs at least one adapter config"
    );
    let mut combined: Option<kokorin_dit::DitLoraModel> = None;
    for cfg in configs {
        let lora = kokorin_dit::DitLoraModel::from_safetensors(
            Path::new(&cfg.path),
            cfg.strength,
            cfg.targets.patterns(),
        )
        .map_err(|e| format!("Failed to load LoRA from {}: {e}", cfg.path))?;
        if let Some(comb) = combined.as_mut() {
            comb.merge(lora);
        } else {
            combined = Some(lora);
        }
    }
    combined.ok_or_else(|| "no LoRA configs supplied".to_string())
}

pub(crate) fn apply_lora_to_model(
    model: &mut DitModel,
    lora_configs: &[kokorin_config::LoraConfig],
    hooks: Option<&JobHooks>,
) -> Result<(), JobError> {
    if lora_configs.is_empty() {
        return Ok(());
    }
    for cfg in lora_configs {
        if let Some(h) = hooks {
            h.emit(JobEvent::Log(format!(
                "[LoRA] Loading adapter from {} (strength: {:.2})...",
                cfg.path, cfg.strength
            )));
        }
    }
    let t_start = std::time::Instant::now();
    let combined = load_merged_lora(lora_configs).map_err(JobError::Other)?;
    if let Some(h) = hooks {
        h.emit(JobEvent::Log(format!(
            "[LoRA] Loaded {} blocks from {} adapter(s) in {:.2}s",
            combined.block_count(),
            lora_configs.len(),
            t_start.elapsed().as_secs_f32()
        )));
    }

    model
        .set_lora(combined)
        .map_err(|e| JobError::Other(format!("Failed to attach LoRA to DiT: {e}")))?;

    Ok(())
}

/// Submits the DiT upload to the engine when possible (Q8 files only — the
/// bf16 fallback stays a synchronous boundary load). Call right after the
/// current phase's load verified. Returns whether the job is in flight.
pub(crate) fn submit_dit(
    rig: &mut PhaseRig,
    hooks: &JobHooks,
    spec: &DitPhaseSpec,
) -> Result<bool, JobError> {
    let Some(job) = spec
        .streamed_job(hooks, Arc::clone(&rig.dit))
        .map_err(JobError::from)?
    else {
        return Ok(false);
    };
    rig.submit_next(job, hooks)
}

/// The inline step of the DiT boundary: streamed Q8 via [`DitLoadJob`], or
/// the documented mapped-memcpy bf16 fallback
/// (`DitModel::load_blocks_gpu`) synchronously. Called by
/// [`PhaseRig::obtain`] both for "nothing was submitted" and for the
/// degrade-to-sync retry. The model lands in `dit_slot` for the denoise
/// phase.
pub(crate) fn inline_dit(
    dit_slot: &crate::slots::Slot<DitModel>,
    hooks: &JobHooks,
    spec: &DitPhaseSpec,
) -> Result<(), JobError> {
    if peek(dit_slot) {
        return Ok(());
    }
    // The LIVE flag (not a snapshot): a cancel issued mid-load must be
    // observed between tensors.
    let cancel = hooks.cancel.flag();
    if let Some(job) = spec
        .streamed_job(hooks, Arc::clone(dit_slot))
        .map_err(JobError::from)?
    {
        let started = std::time::Instant::now();
        hooks.emit(JobEvent::Log(format!(
            "[Prefetch] {}: synchronous boundary load...",
            job.name()
        )));
        run_job_inline(job.as_ref(), &cancel).map_err(JobError::from)?;
        hooks.emit(JobEvent::Log(format!(
            "[Prefetch] {}: boundary load finished in {:.2}s",
            job.name(),
            started.elapsed().as_secs_f32()
        )));
    } else {
        load_dit_bf16_sync(dit_slot, hooks, spec)?;
    }
    // Fail loud when nothing landed.
    let mut model = drain(dit_slot).ok_or_else(|| {
        JobError::Other("dit-weights slot empty after the boundary load".to_string())
    })?;
    model.set_use_kv_cache(spec.use_kv_cache);
    model.set_kv_cache_storage(spec.kv_cache_storage);
    *dit_slot.lock().expect("dit slot lock poisoned") = Some(model);
    Ok(())
}

/// bf16 fallback residency: the mapped whole-tensor memcpy load path,
/// synchronous at the boundary (documented exception to the streamed ring —
/// bf16 is the fallback residency, and the mapped copy is its measured
/// fastest route).
fn load_dit_bf16_sync(
    dit_slot: &crate::slots::Slot<DitModel>,
    hooks: &JobHooks,
    spec: &DitPhaseSpec,
) -> Result<(), JobError> {
    hooks.emit(JobEvent::Log(format!(
        "[Stage 2] Loading DiT model from {} (mapped bf16 residency, synchronous at the boundary)...",
        spec.dit_path.display()
    )));
    let started = std::time::Instant::now();
    let file = GgufFile::open(&spec.dit_path)?;
    let streamer = BlockStreamer::new(&file)?;
    let weights = streamer.load_weights()?;
    let dit_config = crate::dit_setup::derive_dit_config(&file, &streamer, &weights)?;
    let mut model = DitModel::from_weights(weights, Vec::new(), dit_config)?;
    model.set_yield_every(spec.yield_every);
    model.set_use_kv_cache(spec.use_kv_cache);
    model.set_kv_cache_storage(spec.kv_cache_storage);
    apply_lora_to_model(&mut model, &spec.lora, Some(hooks))?;
    model.load_blocks_gpu(&streamer, spec.dit_weight_residency)?;
    hooks.emit(JobEvent::Log(format!(
        "[Stage 2] DiT weights: bf16-resident ({} blocks, {:.2}s)",
        model.gpu_blocks.len(),
        started.elapsed().as_secs_f32()
    )));
    *dit_slot.lock().expect("dit slot lock poisoned") = Some(model);
    Ok(())
}

/// Submits the VAE-encoder upload (edit + gpu-banded: prefetched during the
/// embed compute). Returns whether the job is in flight.
pub(crate) fn submit_vae_encoder(
    rig: &mut PhaseRig,
    hooks: &JobHooks,
    vae_path: &Path,
    vram_gib: f64,
) -> Result<bool, JobError> {
    let job = Arc::new(VaeEncoderLoadJob {
        vae_path: vae_path.to_path_buf(),
        vram_gib,
        encoder: Arc::clone(&rig.vae_encoder),
    });
    rig.submit_next(job, hooks)
}

/// The inline step of the embed→ref-encode boundary (engine drained or
/// nothing submitted): load the encoder synchronously when its slot is
/// empty. The model lands in `enc_slot` for the ref-encode phase.
pub(crate) fn inline_vae_encoder(
    enc_slot: &crate::slots::Slot<GpuVaeEncoder>,
    hooks: &JobHooks,
    vae_path: &Path,
    vram_gib: f64,
) -> Result<(), JobError> {
    if peek(enc_slot) {
        return Ok(());
    }
    let job = VaeEncoderLoadJob {
        vae_path: vae_path.to_path_buf(),
        vram_gib,
        encoder: Arc::clone(enc_slot),
    };
    let started = std::time::Instant::now();
    hooks.emit(JobEvent::Log(
        "[Prefetch] vae-encoder: synchronous boundary load...".to_string(),
    ));
    let cancel = hooks.cancel.flag();
    run_job_inline(&job, &cancel).map_err(JobError::from)?;
    hooks.emit(JobEvent::Log(format!(
        "[Prefetch] vae-encoder: boundary load finished in {:.2}s",
        started.elapsed().as_secs_f32()
    )));
    // Fail loud when nothing landed.
    let encoder = drain(enc_slot).ok_or_else(|| {
        JobError::Other("vae-encoder slot empty after the boundary load".to_string())
    })?;
    *enc_slot.lock().expect("encoder slot lock poisoned") = Some(encoder);
    Ok(())
}

/// Submits the VAE-decoder upload (prefetched during the denoise compute).
/// Returns whether the job is in flight.
pub(crate) fn submit_vae_decoder(
    rig: &mut PhaseRig,
    hooks: &JobHooks,
    vae_path: &Path,
    vram_gib: f64,
) -> Result<bool, JobError> {
    let job = Arc::new(VaeDecoderLoadJob {
        vae_path: vae_path.to_path_buf(),
        vram_gib,
        decoder: Arc::clone(&rig.vae_decoder),
    });
    rig.submit_next(job, hooks)
}

/// The inline step of the denoise→decode boundary (engine drained or
/// nothing submitted): load the decoder synchronously when its slot is
/// empty. The model lands in `dec_slot` for the decode phase.
pub(crate) fn inline_vae_decoder(
    dec_slot: &crate::slots::Slot<GpuVaeDecoder>,
    hooks: &JobHooks,
    vae_path: &Path,
    vram_gib: f64,
) -> Result<(), JobError> {
    if peek(dec_slot) {
        return Ok(());
    }
    let job = VaeDecoderLoadJob {
        vae_path: vae_path.to_path_buf(),
        vram_gib,
        decoder: Arc::clone(dec_slot),
    };
    let started = std::time::Instant::now();
    hooks.emit(JobEvent::Log(
        "[Prefetch] vae-decoder: synchronous boundary load...".to_string(),
    ));
    let cancel = hooks.cancel.flag();
    run_job_inline(&job, &cancel).map_err(JobError::from)?;
    hooks.emit(JobEvent::Log(format!(
        "[Prefetch] vae-decoder: boundary load finished in {:.2}s",
        started.elapsed().as_secs_f32()
    )));
    // Fail loud when nothing landed.
    let decoder = drain(dec_slot).ok_or_else(|| {
        JobError::Other("vae-decoder slot empty after the boundary load".to_string())
    })?;
    *dec_slot.lock().expect("decoder slot lock poisoned") = Some(decoder);
    Ok(())
}

/// Knob view used by both routes to decide the ref-encode phase.
pub(crate) fn gpu_ref_encode(config: &Config) -> bool {
    config.runtime.ref_encode_backend == RefEncodeBackend::GpuBanded
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::slots::Slot;
    use std::ffi::c_void;
    use std::sync::atomic::{AtomicBool, AtomicUsize, Ordering};
    use std::sync::Mutex;

    const F: Footprints = Footprints {
        embed: 10.7,
        dit_prefetch: 7.3,
        dit_needs: 8.3,
        vae_enc: 0.7,
        vae_dec: 1.6,
        vae_dec_needs: 2.6,
    };

    #[test]
    fn kv_prefix_rows_counts_the_vlm_prefix_not_the_target_slots() {
        // t2i: the encoder mask is 64 text slots (all false) → 64 prefix rows
        // (NOT the 64 + T/4-slot joint mask, which would declare 4016).
        let t2i_mask = vec![false; 64];
        assert_eq!(kv_prefix_rows(&t2i_mask), 64);

        // 2-ref edit geometry: 64 text + 2 x 988 vision slots = 2040 VLM
        // slots → 64 + 1976 x 4 = 7968 prefix rows (NOT 11920 — that is the
        // joint mask incl. the 988 appended target slots).
        let mut edit_mask = vec![false; 64];
        edit_mask.extend(std::iter::repeat_n(true, 2 * 988));
        assert_eq!(kv_prefix_rows(&edit_mask), 64 + 1976 * 4);

        // The expansion uses the shared constant, not a hardcoded literal.
        let one_vision_slot = [true];
        assert_eq!(
            kv_prefix_rows(&one_vision_slot),
            kokorin_dit::IMG_TOKENS_PER_SLOT
        );

        // The known KV-accounting pitfall, made explicit: appending the
        // target slots to the mask over-declares by exactly the target rows.
        let target_slots = 988usize;
        let mut joint = edit_mask.clone();
        joint.extend(std::iter::repeat_n(true, target_slots));
        assert_eq!(
            kv_prefix_rows(&joint),
            kv_prefix_rows(&edit_mask) + target_slots * kokorin_dit::IMG_TOKENS_PER_SLOT
        );
    }

    #[test]
    fn t2i_plan_prefetches_nothing_on_the_embed_hop() {
        let plan = t2i_plan(&F, false);
        assert_eq!(
            plan.iter().map(|p| p.name).collect::<Vec<_>>(),
            ["embed", "denoise", "decode"]
        );
        // ~10.7 + ~8.24 > 16 GiB: the embed→denoise hop prefetches nothing —
        // the DiT loads at the boundary.
        assert_eq!(plan[0].next_prefetch_gib, 0.0);
        assert_eq!(plan[0].needs_gib, 10.7);
        // denoise→decode prefetches the resident decoder.
        assert_eq!(plan[1].next_prefetch_gib, 1.6);
        assert_eq!(plan[2].next_prefetch_gib, 0.0);
    }

    #[test]
    fn t2i_plan_with_a_full_cache_hit_starts_at_denoise() {
        let plan = t2i_plan(&F, true);
        assert_eq!(
            plan.iter().map(|p| p.name).collect::<Vec<_>>(),
            ["denoise", "decode"]
        );
    }

    #[test]
    fn edit_plan_gpu_banded_prefetches_encoder_then_dit() {
        let plan = edit_plan(&F, false, true);
        assert_eq!(
            plan.iter().map(|p| p.name).collect::<Vec<_>>(),
            ["embed", "ref-encode", "denoise", "decode"]
        );
        assert_eq!(plan[0].next_prefetch_gib, 0.7, "embed prefetches vae-enc");
        assert_eq!(plan[1].next_prefetch_gib, 7.3, "ref-encode prefetches dit");
        assert_eq!(plan[2].next_prefetch_gib, 1.6);
    }

    #[test]
    fn edit_plan_cpu_encode_removes_the_encoder_phase() {
        let plan = edit_plan(&F, false, false);
        assert_eq!(
            plan.iter().map(|p| p.name).collect::<Vec<_>>(),
            ["embed", "denoise", "decode"]
        );
        // cpu-fp32 encode: the embed→denoise hop cannot fit — prefetch none.
        assert_eq!(plan[0].next_prefetch_gib, 0.0);
    }

    #[test]
    fn edit_plan_cache_hit_starts_at_the_first_real_phase() {
        let gpu = edit_plan(&F, true, true);
        assert_eq!(
            gpu.iter().map(|p| p.name).collect::<Vec<_>>(),
            ["ref-encode", "denoise", "decode"]
        );
        let cpu = edit_plan(&F, true, false);
        assert_eq!(
            cpu.iter().map(|p| p.name).collect::<Vec<_>>(),
            ["denoise", "decode"]
        );
    }

    /// A `HipStream` whose raw pointer is null — the backend's "no stream"
    /// sentinel; the fake jobs never dereference it and the fake provider
    /// owns synchronize, so no HIP call happens (layout-checked transmute).
    fn inert_stream() -> kokorin_backend::HipStream {
        unsafe {
            std::mem::transmute::<*mut c_void, kokorin_backend::HipStream>(std::ptr::null_mut::<
                c_void,
            >())
        }
    }

    struct FakeStreams;

    impl kokorin_mem::UploadStreamProvider for FakeStreams {
        fn create(&self) -> Result<kokorin_backend::HipStream, MemError> {
            Ok(inert_stream())
        }
        fn synchronize(&self, _stream: &kokorin_backend::HipStream) -> Result<(), MemError> {
            Ok(())
        }
    }

    /// Fake upload job: parks a marker model in a slot on run.
    struct FakeJob {
        slot: Slot<u32>,
        gib: f64,
    }

    impl kokorin_mem::UploadJob for FakeJob {
        fn name(&self) -> &str {
            "fake-next"
        }
        fn gib(&self) -> f64 {
            self.gib
        }
        fn run(
            &self,
            _stream: &kokorin_backend::HipStream,
            _cancel: &AtomicBool,
        ) -> Result<(), MemError> {
            *self.slot.lock().unwrap() = Some(1);
            Ok(())
        }
    }

    fn open_gate() -> kokorin_mem::MemoryGate {
        let config = kokorin_config::MemoryConfig {
            max_ram_gib: 100.0,
            ram_cache_gib: 100.0,
            headroom_gib: 0.0,
            gate_margin_gib: 0.0,
            ..Default::default()
        };
        kokorin_mem::MemoryGate::new(&config, Box::new(|| Ok(100.0)))
    }

    fn silent_hooks() -> JobHooks {
        JobHooks::silent()
    }

    #[test]
    fn submit_preflight_refusal_marks_the_boundary_path() {
        // Free VRAM 4 GiB < 7.3 + 0.5: the engine refuses; the rig must not
        // report an in-flight job (the boundary loads inline).
        let free = Arc::new(Mutex::new(4.0));
        let engine = PrefetchEngine::spawn(
            Box::new(move || Ok(*free.lock().unwrap())),
            open_gate(),
            Arc::new(FakeStreams),
        );
        let events: Arc<Mutex<Vec<String>>> = Arc::new(Mutex::new(Vec::new()));
        let sink = Arc::clone(&events);
        let hooks = JobHooks::new(Arc::new(move |event| {
            if let JobEvent::Log(line) = event {
                sink.lock().unwrap().push(line.clone());
            }
        }));
        let mut rig = PhaseRig::with_parts(
            vec![spec("embed", 10.7, 7.3)],
            Some(engine),
            Box::new(|_, _| {}),
            Box::new(|_, _| {}),
        );

        let job_slot: Slot<u32> = slot();
        let submitted = rig
            .submit_next(
                Arc::new(FakeJob {
                    slot: Arc::clone(&job_slot),
                    gib: 7.3,
                }),
                &hooks,
            )
            .unwrap();
        assert!(!submitted, "refused submit must mark the boundary path");
        assert!(!rig.has_in_flight());
        let log = events.lock().unwrap().join("\n");
        assert!(
            log.contains("[Prefetch] fake-next: preflight refused"),
            "{log}"
        );
        assert!(log.contains("loading at the phase boundary"), "{log}");
    }

    #[test]
    fn submit_ok_reports_in_flight_and_prefetch_off_never_submits() {
        let events: Arc<Mutex<Vec<String>>> = Arc::new(Mutex::new(Vec::new()));
        let sink = Arc::clone(&events);
        let hooks = JobHooks::new(Arc::new(move |event| {
            if let JobEvent::Log(line) = event {
                sink.lock().unwrap().push(line.clone());
            }
        }));

        // Engine present + free VRAM: the job is admitted.
        let free = Arc::new(Mutex::new(100.0));
        let engine = PrefetchEngine::spawn(
            Box::new(move || Ok(*free.lock().unwrap())),
            open_gate(),
            Arc::new(FakeStreams),
        );
        let mut rig = PhaseRig::with_parts(
            vec![spec("embed", 1.0, 1.6)],
            Some(engine),
            Box::new(|_, _| {}),
            Box::new(|_, _| {}),
        );
        let job_slot: Slot<u32> = slot();
        let submitted = rig
            .submit_next(
                Arc::new(FakeJob {
                    slot: Arc::clone(&job_slot),
                    gib: 1.6,
                }),
                &hooks,
            )
            .unwrap();
        assert!(submitted);
        assert!(rig.has_in_flight());
        rig.obtain(&hooks, &mut |_| Ok(())).unwrap();
        assert!(!rig.has_in_flight(), "obtain cleared the in-flight marker");
        let log = events.lock().unwrap().join("\n");
        assert!(log.contains("[Prefetch] fake-next: submitted"), "{log}");
        assert!(log.contains("[Prefetch] fake-next: completed in"), "{log}");

        // `memory.prefetch = off`: no engine, submit is a no-op false.
        let mut rig = PhaseRig::with_parts(
            vec![spec("embed", 1.0, 1.6)],
            None,
            Box::new(|_, _| {}),
            Box::new(|_, _| {}),
        );
        let job_slot: Slot<u32> = slot();
        let submitted = rig
            .submit_next(
                Arc::new(FakeJob {
                    slot: Arc::clone(&job_slot),
                    gib: 1.6,
                }),
                &hooks,
            )
            .unwrap();
        assert!(!submitted);
        assert!(!rig.has_in_flight());
    }

    /// The boundary helper runs the boundary protocol IN ORDER:
    /// sync → drop → verify_release → advance+preflight → obtain →
    /// verify_loaded → watermark. Every step is recorded by injected hooks
    /// and by the order the fake query functions observe.
    #[test]
    fn boundary_runs_the_protocol_in_order() {
        let order: Arc<Mutex<Vec<String>>> = Arc::new(Mutex::new(Vec::new()));

        let order_sync = Arc::clone(&order);
        let sync: SyncFn = Box::new(move |_hooks, label| {
            order_sync.lock().unwrap().push(format!("sync:{label}"));
        });
        let order_wm = Arc::clone(&order);
        let watermark: WatermarkFn = Box::new(move |_hooks, label| {
            order_wm.lock().unwrap().push(format!("watermark:{label}"));
        });

        // Free VRAM always generous; tracked bytes recorded per query so the
        // guard calls land in the order between the recorded steps.
        let order_tracked = Arc::clone(&order);
        let tracked_calls = Arc::new(AtomicUsize::new(0));
        let tracked_calls_q = Arc::clone(&tracked_calls);
        let tracked: kokorin_mem::TrackedDeviceGibFn = Box::new(move || {
            order_tracked.lock().unwrap().push(format!(
                "tracked#{}",
                tracked_calls_q.fetch_add(1, Ordering::SeqCst)
            ));
            Ok(0.0)
        });
        let order_free = Arc::clone(&order);
        let free: kokorin_mem::FreeVramGibFn = Box::new(move || {
            order_free.lock().unwrap().push("free".to_string());
            Ok(100.0)
        });

        let mut rig = PhaseRig::with_queries(
            vec![spec("embed", 10.7, 1.6), spec("ref-encode", 0.7, 7.3)],
            None,
            sync,
            watermark,
            free,
            tracked,
        );

        let hooks = silent_hooks();
        let mut drop = |_hooks: &JobHooks| -> Result<(), JobError> {
            order.lock().unwrap().push("drop".to_string());
            Ok(())
        };
        let mut obtain = |_hooks: &JobHooks| -> Result<(), JobError> {
            order.lock().unwrap().push("obtain".to_string());
            Ok(())
        };
        rig.boundary(&hooks, "embed release", &mut drop, &mut obtain)
            .unwrap();

        let sequence = order.lock().unwrap().clone();
        assert_eq!(
            sequence,
            vec![
                "sync:embed release",
                "drop",
                "tracked#0", // verify_release
                "free",      // preflight (credited: free + tracked queries)
                "tracked#1",
                "obtain",
                "tracked#2", // verify_loaded
                "watermark:after ref-encode load",
            ],
            "boundary protocol order: {sequence:?}"
        );
        assert_eq!(rig.phase_name(), "ref-encode");
        assert!(!rig.has_next(), "one phase left");
    }

    #[test]
    fn boundary_on_a_cancelled_token_cancels_the_engine_and_fails_loud() {
        let mut rig = PhaseRig::with_parts(
            vec![spec("embed", 1.0, 0.0), spec("denoise", 1.0, 0.0)],
            None,
            Box::new(|_, _| {}),
            Box::new(|_, _| {}),
        );
        let hooks = silent_hooks();
        hooks.cancel.cancel();
        let mut drop = |_hooks: &JobHooks| -> Result<(), JobError> { Ok(()) };
        let mut obtain = |_hooks: &JobHooks| -> Result<(), JobError> { Ok(()) };
        let err = rig
            .boundary(&hooks, "embed release", &mut drop, &mut obtain)
            .unwrap_err();
        assert!(matches!(err, JobError::Mem(MemError::Cancelled)), "{err:?}");
    }

    /// Every boundary-protocol step emits a `[Handoff]` sub-bucket
    /// line, in protocol order, with a numeric `total_since_encode_ms` when
    /// the handoff origin is set, and the obtain wall lands on the rig for
    /// the job's summary line. Logging only — the protocol steps themselves
    /// are covered by `boundary_runs_the_protocol_in_order`.
    #[test]
    fn boundary_emits_handoff_sub_bucket_lines_in_protocol_order() {
        let events: Arc<Mutex<Vec<String>>> = Arc::new(Mutex::new(Vec::new()));
        let sink = Arc::clone(&events);
        let hooks = JobHooks::new(Arc::new(move |event| {
            if let JobEvent::Log(line) = event {
                sink.lock().unwrap().push(line.clone());
            }
        }));
        let mut rig = PhaseRig::with_queries(
            vec![spec("ref-encode", 0.7, 7.3), spec("denoise", 8.3, 1.6)],
            None,
            Box::new(|_, _| {}),
            Box::new(|_, _| {}),
            Box::new(|| Ok(100.0)),
            Box::new(|| Ok(0.0)),
        );
        // The edit route sets the origin right after the reference encode.
        rig.handoff_t0 = Some(std::time::Instant::now());

        let mut drop = |_hooks: &JobHooks| -> Result<(), JobError> { Ok(()) };
        let mut obtain = |_hooks: &JobHooks| -> Result<(), JobError> { Ok(()) };
        rig.boundary(&hooks, "ref-encode release", &mut drop, &mut obtain)
            .unwrap();

        let log = events.lock().unwrap().join("\n");
        for stage in [
            "boundary_device_sync",
            "verify_release",
            "advance_preflight",
            "dit_obtain",
        ] {
            let line = log
                .lines()
                .find(|l| l.contains(&format!("[Handoff] stage={stage} ")))
                .unwrap_or_else(|| panic!("missing [Handoff] stage={stage} line in:\n{log}"));
            assert!(line.contains("boundary=\"ref-encode release\""), "{line}");
            assert!(
                !line.contains("total_since_encode_ms=-"),
                "origin was set, so the total must be numeric: {line}"
            );
        }
        let idx = |needle: &str| log.find(needle).expect(needle);
        assert!(idx("stage=boundary_device_sync") < idx("stage=verify_release"));
        assert!(idx("stage=verify_release") < idx("stage=advance_preflight"));
        assert!(idx("stage=advance_preflight") < idx("stage=dit_obtain"));
        assert!(
            rig.last_obtain_ms >= 0.0,
            "obtain wall recorded for the summary line"
        );
    }

    /// Without a handoff origin (every other route/boundary) the sub-bucket
    /// lines keep their shape but print `total_since_encode_ms=-`.
    #[test]
    fn boundary_handoff_lines_report_a_dash_without_an_origin() {
        let events: Arc<Mutex<Vec<String>>> = Arc::new(Mutex::new(Vec::new()));
        let sink = Arc::clone(&events);
        let hooks = JobHooks::new(Arc::new(move |event| {
            if let JobEvent::Log(line) = event {
                sink.lock().unwrap().push(line.clone());
            }
        }));
        let mut rig = PhaseRig::with_parts(
            vec![spec("denoise", 1.0, 0.0), spec("decode", 1.0, 0.0)],
            None,
            Box::new(|_, _| {}),
            Box::new(|_, _| {}),
        );
        let mut drop = |_hooks: &JobHooks| -> Result<(), JobError> { Ok(()) };
        let mut obtain = |_hooks: &JobHooks| -> Result<(), JobError> { Ok(()) };
        rig.boundary(&hooks, "denoise release", &mut drop, &mut obtain)
            .unwrap();
        let log = events.lock().unwrap().join("\n");
        let line = log
            .lines()
            .find(|l| l.contains("[Handoff] stage=dit_obtain "))
            .expect("obtain sub-bucket line");
        assert!(line.contains("total_since_encode_ms=-"), "{line}");
    }

    #[test]
    fn submit_refuses_jobs_larger_than_the_phase_plan_allows() {
        // The t2i embed hop licenses nothing (allowance 0): on a big card the
        // engine WOULD admit the DiT upload, and the release guard would then
        // trip on it — the plan decides, the submit gate enforces.
        let events: Arc<Mutex<Vec<String>>> = Arc::new(Mutex::new(Vec::new()));
        let sink = Arc::clone(&events);
        let hooks = JobHooks::new(Arc::new(move |event| {
            if let JobEvent::Log(line) = event {
                sink.lock().unwrap().push(line.clone());
            }
        }));
        let free = Arc::new(Mutex::new(100.0));
        let engine = PrefetchEngine::spawn(
            Box::new(move || Ok(*free.lock().unwrap())),
            open_gate(),
            Arc::new(FakeStreams),
        );
        let mut rig = PhaseRig::with_parts(
            vec![spec("embed", 10.7, 0.0)],
            Some(engine),
            Box::new(|_, _| {}),
            Box::new(|_, _| {}),
        );
        let job_slot: Slot<u32> = slot();
        let submitted = rig
            .submit_next(
                Arc::new(FakeJob {
                    slot: Arc::clone(&job_slot),
                    gib: 7.3,
                }),
                &hooks,
            )
            .unwrap();
        assert!(!submitted, "over-allowance jobs must stay at the boundary");
        assert!(!rig.has_in_flight());
        let log = events.lock().unwrap().join("\n");
        assert!(
            log.contains("[Prefetch] fake-next: refused by the phase plan"),
            "{log}"
        );
        assert!(log.contains("allowance 0.00 GiB"), "{log}");
    }

    #[test]
    fn submit_admits_jobs_exactly_at_the_allowance() {
        // The edit+gpu embed hop licenses the encoder (0.7) and the job is
        // exactly that size: the submit goes through to the engine.
        let free = Arc::new(Mutex::new(100.0));
        let engine = PrefetchEngine::spawn(
            Box::new(move || Ok(*free.lock().unwrap())),
            open_gate(),
            Arc::new(FakeStreams),
        );
        let hooks = silent_hooks();
        let mut rig = PhaseRig::with_parts(
            vec![spec("embed", 10.7, 0.7)],
            Some(engine),
            Box::new(|_, _| {}),
            Box::new(|_, _| {}),
        );
        let job_slot: Slot<u32> = slot();
        let submitted = rig
            .submit_next(
                Arc::new(FakeJob {
                    slot: Arc::clone(&job_slot),
                    gib: 0.7,
                }),
                &hooks,
            )
            .unwrap();
        assert!(submitted, "at-allowance jobs prefetch");
        assert!(rig.has_in_flight());
        rig.obtain(&hooks, &mut |_| Ok(())).unwrap();
    }

    #[test]
    fn finish_verifies_the_release_without_advancing() {
        let order: Arc<Mutex<Vec<String>>> = Arc::new(Mutex::new(Vec::new()));
        let order_sync = Arc::clone(&order);
        let sync: SyncFn = Box::new(move |_hooks, label| {
            order_sync.lock().unwrap().push(format!("sync:{label}"));
        });
        let mut rig = PhaseRig::with_parts(
            vec![spec("decode", 1.6, 0.0)],
            None,
            sync,
            Box::new(|_, _| {}),
        );
        let hooks = silent_hooks();
        let mut drop = |_hooks: &JobHooks| -> Result<(), JobError> {
            order.lock().unwrap().push("drop".to_string());
            Ok(())
        };
        rig.finish(&hooks, "decode teardown", &mut drop).unwrap();
        assert_eq!(
            *order.lock().unwrap(),
            vec!["sync:decode teardown", "drop"],
            "sync FIRST, then drop"
        );
    }

    // -----------------------------------------------------------------------
    // load_merged_lora (shared by the boundary path and DitLoadJob)
    // -----------------------------------------------------------------------

    /// Writes a tiny F32 safetensors LoRA: one `transformer_blocks.0.attn.to_q`
    /// A/B pair (rank 2, dim 64) plus an explicit alpha scalar.
    fn write_tiny_lora(path: &std::path::Path, alpha: f32) {
        let rank = 2usize;
        let dim = 64usize;
        let mut header = serde_json::Map::new();
        let mut payload = Vec::new();
        let mut add = |header: &mut serde_json::Map<String, serde_json::Value>,
                       name: String,
                       shape: [usize; 2],
                       values: &[f32]| {
            let start = payload.len();
            for v in values {
                payload.extend_from_slice(&v.to_le_bytes());
            }
            header.insert(
                name,
                serde_json::json!({"dtype": "F32", "shape": shape, "data_offsets": [start, payload.len()]}),
            );
        };
        let a: Vec<f32> = (0..rank * dim)
            .map(|i| if i % 3 == 0 { 0.25 } else { 0.0 })
            .collect();
        let b: Vec<f32> = (0..dim * rank)
            .map(|i| if i % 5 == 0 { 0.5 } else { 0.0 })
            .collect();
        add(
            &mut header,
            "transformer_blocks.0.attn.to_q.lora_A.default.weight".to_string(),
            [rank, dim],
            &a,
        );
        add(
            &mut header,
            "transformer_blocks.0.attn.to_q.lora_B.default.weight".to_string(),
            [dim, rank],
            &b,
        );
        let start = payload.len();
        payload.extend_from_slice(&alpha.to_le_bytes());
        header.insert(
            "transformer_blocks.0.attn.to_q.alpha".to_string(),
            serde_json::json!({"dtype": "F32", "shape": [1usize], "data_offsets": [start, payload.len()]}),
        );

        let header_bytes = serde_json::to_string(&header)
            .expect("serialize header")
            .into_bytes();
        let mut out = (header_bytes.len() as u64).to_le_bytes().to_vec();
        out.extend_from_slice(&header_bytes);
        out.extend_from_slice(&payload);
        std::fs::write(path, out).expect("write synthetic lora");
    }

    fn lora_config(path: &std::path::Path) -> kokorin_config::LoraConfig {
        kokorin_config::LoraConfig {
            path: path.display().to_string(),
            strength: 1.0,
            targets: kokorin_config::LoraTargets::Default("default".to_string()),
        }
    }

    #[test]
    fn load_merged_lora_merges_configs_in_order() {
        let dir = tempfile::tempdir().expect("tempdir");
        let path_a = dir.path().join("a.safetensors");
        let path_b = dir.path().join("b.safetensors");
        // Distinct alphas: scale = alpha / rank = 4.0 vs 1.0 marks the order.
        write_tiny_lora(&path_a, 8.0);
        write_tiny_lora(&path_b, 2.0);

        let merged = load_merged_lora(&[lora_config(&path_a), lora_config(&path_b)])
            .expect("load and merge both adapters");
        let block = merged.block(0).expect("block 0 present");
        assert_eq!(
            block.attn_q.len(),
            2,
            "both adapters' to_q layers must land in the merged model"
        );
        let scales: Vec<f32> = block.attn_q.iter().map(|l| l.scale()).collect();
        assert!(
            (scales[0] - 4.0).abs() < 1e-6 && (scales[1] - 1.0).abs() < 1e-6,
            "merge must keep config order (a then b), got {scales:?}"
        );
    }

    #[test]
    fn load_merged_lora_missing_file_fails_loud_with_path() {
        let missing = std::path::Path::new("/nonexistent/kokorin-nope.safetensors");
        let err = load_merged_lora(&[lora_config(missing)])
            .expect_err("a missing adapter file must fail loud");
        assert!(
            err.contains("Failed to load LoRA") && err.contains("kokorin-nope.safetensors"),
            "error must carry the load failure and the path, got: {err}"
        );
    }
}
