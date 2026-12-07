//! Stage 2 job: denoise a cached embedding, banded VAE decode, save output
//! PNG — the `denoise` + `decode` phases of the phase chain.
//!
//! Ownership inversion: the DiT arrives PRELOADED in the rig's slot
//! (uploaded by the embed boundary's prefetch or inline boundary load); the
//! VAE decoder is prefetched during the denoise compute and drained at the
//! denoise→decode boundary; the final decode consumes the RESIDENT
//! `GpuVaeDecoder`.

use std::path::Path;
use std::sync::Arc;

use fastrand;
use kokorin_config::Config;
use kokorin_dit::{BlockStreamer, DitModel};
use kokorin_encoder::EncoderOutput;
use kokorin_gguf::GgufFile;
use kokorin_pipeline::cache::compute_cache_key;
use kokorin_pipeline::denoise::{should_preview, DenoiseConfig, DenoiseLoop};
use kokorin_pipeline::scheduler::FlowMatchEulerDiscreteScheduler;
use kokorin_pipeline::t2i::generate_normal_latents;
use kokorin_store::Store;
use kokorin_vae::{AutoencoderKLQwenImage21Decoder, GpuVaeDecoder, VaeWeights};

use crate::diag::{emit_vram_watermark, sync_device_logged};
use crate::dit_setup::derive_dit_config;
use crate::error::JobError;
use crate::events::{JobEvent, JobHooks, JobPhase};
use crate::media::{encode_rgb_png, fast_preview_png};
use crate::params::DenoiseJobParams;
use crate::phase::{inline_dit, submit_vae_decoder, t2i_plan, DitPhaseSpec, Footprints, PhaseRig};
use crate::slots::drain;

/// Resolves which cached embedding stage 2 must denoise.
///
/// Selection is exact and never arbitrary: an explicit `--cache-key` wins, then
/// the key derived from `--prompt`, then - only for a single-entry cache - the
/// sole entry. Anything else is an error. Falling back to "some entry with the
/// same resolution" (the previous behaviour) silently renders a *different*
/// prompt, which reads as poor prompt adherence even though the whole pipeline
/// ran correctly.
pub fn select_embed_key(
    store: &Store,
    explicit_key: Option<&str>,
    prompt: Option<&str>,
    output_resolution: u32,
) -> Result<String, JobError> {
    let count = store.embed_count()?;
    if count == 0 {
        return Err(JobError::InvalidArgument(
            "embed cache is empty; run the embed stage first".to_string(),
        ));
    }

    if let Some(key) = explicit_key {
        if store.embed_contains(key)? {
            return Ok(key.to_string());
        }
        return Err(JobError::InvalidArgument(format!(
            "cache key {key:?} is not present in the embed cache ({count} entries); re-run the embed stage for this prompt",
        )));
    }

    if let Some(prompt) = prompt {
        // Text-only key: reference-conditioned caches must pass `--cache-key`,
        // because recomputing their key needs the reference file hashes.
        let key = compute_cache_key(prompt, output_resolution, &["none"], false);
        if store.embed_contains(&key)? {
            return Ok(key);
        }
        return Err(JobError::InvalidArgument(format!(
            "no cached embedding for prompt {prompt:?} (looked for {key}); re-run the embed stage, or pass --cache-key for reference-conditioned caches"
        )));
    }

    let keys = store.embed_keys()?;
    if keys.len() == 1 {
        return Ok(keys.into_iter().next().expect("one key"));
    }

    Err(JobError::InvalidArgument(format!(
        "embed cache holds {} entries and neither --prompt nor --cache-key was given; refusing to guess which prompt to denoise",
        keys.len()
    )))
}

/// Reads one embed entry (JSON payload of an `EncoderOutput`) from the store.
pub(crate) fn load_embed_entry(store: &Store, key: &str) -> Result<EncoderOutput, JobError> {
    let blob = store
        .embed_get(key)?
        .ok_or_else(|| JobError::CacheNotFound(key.to_string()))?;
    serde_json::from_slice(&blob)
        .map_err(|e| JobError::Other(format!("embed entry {key:?} is unreadable: {e}")))
}

/// Stage 2 job (standalone `denoise` subcommand): the chain is
/// `denoise → decode` (the embedding comes from the cache; no embed phase),
/// so the DiT loads inline at the phase start.
pub fn run_denoise_job(
    params: &DenoiseJobParams,
    config: &Config,
    hooks: &JobHooks,
) -> Result<(), JobError> {
    // Parameter checks run BEFORE any plan/rig construction, so an invalid
    // resolution fails with ITS error — never a footprint-derivation side
    // effect. The standalone chain starts at denoise (cache-served embed) —
    // no embed phase, no LM/mmproj opened.
    validate_params(params)?;
    // Footprints derived ONCE, and only on HIP (the CPU path has no VRAM
    // ledger and never consults them).
    let footprints = if config.runtime.backend == kokorin_config::Backend::Hip {
        Some(Footprints::derive(config, false)?)
    } else {
        None
    };
    let mut rig = footprints
        .as_ref()
        .map(|f| PhaseRig::new(t2i_plan(f, true), config));
    run_denoise_job_with(params, config, hooks, &mut rig, false, footprints.as_ref()).map(|_| ())
}

/// Validates resolution/steps. Called by both the standalone and the route
/// entry.
fn validate_params(params: &DenoiseJobParams) -> Result<(), JobError> {
    if !params.height.is_multiple_of(32)
        || !params.width.is_multiple_of(32)
        || !(256..=2048).contains(&params.height)
        || !(256..=2048).contains(&params.width)
    {
        return Err(JobError::InvalidArgument(format!(
            "Resolution {}x{} must be a multiple of 32 in [256, 2048]",
            params.width, params.height
        )));
    }
    if params.steps < 1 {
        return Err(JobError::InvalidArgument("steps must be >= 1".into()));
    }
    Ok(())
}

/// Stage 2 with the route's rig: `Some` on HIP — the chain is already at
/// `denoise` with the DiT preloaded in the slot (and its load verified at
/// the embed boundary); `None` on CPU backends. `preload_verified` is true
/// when the boundary already ran the ledger's load guard for this phase.
pub(crate) fn run_denoise_job_with(
    params: &DenoiseJobParams,
    config: &Config,
    hooks: &JobHooks,
    rig: &mut Option<PhaseRig>,
    preload_verified: bool,
    // The job's derived footprints — `Some` exactly when `rig` is `Some`
    // (the CPU path has no ledger and consults nothing).
    footprints: Option<&Footprints>,
) -> Result<String, JobError> {
    if !params.height.is_multiple_of(32)
        || !params.width.is_multiple_of(32)
        || !(256..=2048).contains(&params.height)
        || !(256..=2048).contains(&params.width)
    {
        return Err(JobError::InvalidArgument(format!(
            "Resolution {}x{} must be a multiple of 32 in [256, 2048]",
            params.width, params.height
        )));
    }
    if params.steps < 1 {
        return Err(JobError::InvalidArgument("steps must be >= 1".into()));
    }

    let store = &params.store;
    if store.embed_count()? == 0 {
        return Err(JobError::InvalidArgument(format!(
            "Embed cache in {} is empty",
            store.db_path().display()
        )));
    }

    let selected_key = select_embed_key(
        store,
        params.cache_key.as_deref(),
        params.prompt.as_deref(),
        config.runtime.output_resolution as u32,
    )?;
    hooks.emit(JobEvent::Log(format!(
        "[Stage 2] Denoising cached embedding: {selected_key}"
    )));

    let embed = load_embed_entry(store, &selected_key)?;

    let true_cfg_scale = params
        .true_cfg_scale
        .unwrap_or(config.runtime.true_cfg_scale as f32);

    let negative_embed = if true_cfg_scale > 1.0 {
        let neg_key = if let Some(ref k) = params.negative_cache_key {
            Some(k.clone())
        } else if let Some(ref np) = params.negative_prompt {
            Some(compute_cache_key(
                np,
                config.runtime.output_resolution as u32,
                &["none"],
                true,
            ))
        } else if !config.runtime.negative_prompt.trim().is_empty() {
            Some(compute_cache_key(
                &config.runtime.negative_prompt,
                config.runtime.output_resolution as u32,
                &["none"],
                true,
            ))
        } else {
            None
        };
        let neg_key = neg_key.ok_or_else(|| {
            JobError::InvalidArgument(
                "true_cfg_scale > 1.0 requires a non-empty negative_prompt".to_string(),
            )
        })?;
        let neg = load_embed_entry(store, &neg_key).map_err(|_| {
            JobError::InvalidArgument(format!(
                "negative embedding {neg_key:?} not present in cache; re-run the embed stage"
            ))
        })?;
        hooks.emit(JobEvent::Log(format!(
            "[Stage 2] CFG enabled (scale = {true_cfg_scale:.1}): using negative embedding {neg_key}"
        )));
        Some(neg)
    } else {
        None
    };
    let do_true_cfg = true_cfg_scale > 1.0 && negative_embed.is_some();

    let dit_path = Path::new(&config.models.dit.path);
    if !dit_path.exists() {
        return Err(JobError::ModelNotFound {
            component: "dit",
            path: dit_path.to_path_buf(),
        });
    }

    let vae_path = Path::new(&config.models.vae.path);
    if !vae_path.exists() {
        return Err(JobError::ModelNotFound {
            component: "vae",
            path: vae_path.to_path_buf(),
        });
    }

    let yield_every = params
        .yield_every
        .unwrap_or_else(|| config.runtime.yield_every.max(0) as u32);
    let hip = config.runtime.backend == kokorin_config::Backend::Hip;
    let gpu_decode = hip && config.runtime.decode == kokorin_config::DecodeMode::GpuBanded;

    // Denoise-phase ledger: declare the prefix KV-cache bytes
    // (`runtime.use_kv_cache`) — the t2i prefix is the text rows of the
    // cached embedding (no reference images). The decode re-gates on free
    // VRAM at the reservation and fails loud naming the knob. On the
    // `host_pinned` storage the cache never enters the VRAM ledger; the
    // pinned bytes gate on live MemAvailable here instead — that is the
    // only trustworthy host-memory signal.
    if hip && config.runtime.use_kv_cache {
        // `embed.image_pad_mask` is the encoder's VLM slot mask — pre-target
        // (`vlm_len` slots), so this counts the true prefix rows.
        let prefix_rows = crate::phase::kv_prefix_rows(&embed.image_pad_mask);
        let mut total_cache_gib = crate::phase::kv_cache_gib(config, prefix_rows)?;
        let mut neg_prefix_info = String::new();
        if let Some(ref neg) = negative_embed {
            let neg_prefix_rows = crate::phase::kv_prefix_rows(&neg.image_pad_mask);
            let neg_cache_gib = crate::phase::kv_cache_gib(config, neg_prefix_rows)?;
            total_cache_gib += neg_cache_gib;
            neg_prefix_info = format!(" + neg {neg_prefix_rows}");
        }
        match config.runtime.kv_cache_storage {
            kokorin_config::KvCacheStorage::Device => {
                if let Some(r) = rig.as_mut() {
                    r.chain.add_to_phase_needs("denoise", total_cache_gib);
                    hooks.emit(JobEvent::Log(format!(
                        "[Ledger] denoise need +{total_cache_gib:.2} GiB for prefix KV cache(s) \
                         (prefix rows {prefix_rows}{neg_prefix_info}, runtime.use_kv_cache = true)"
                    )));
                }
            }
            kokorin_config::KvCacheStorage::HostPinned => {
                let need_gib = total_cache_gib + kokorin_mem::HOST_RING_RESERVE_GIB;
                let gate = kokorin_mem::MemoryGate::from_config(&config.memory);
                let avail_gib = gate.mem_available_gib().unwrap_or(0.0);
                gate.check(0.0, need_gib).map_err(|_| {
                    JobError::Other(kokorin_dit::kv_cache_host_gate_error(need_gib, avail_gib))
                })?;
                hooks.emit(JobEvent::Log(format!(
                    "[Ledger] prefix KV cache(s) on pinned host RAM: {total_cache_gib:.2} GiB \
                     (+{:.2} GiB ring reserve), MemAvailable {avail_gib:.2} GiB \
                     (prefix rows {prefix_rows}{neg_prefix_info}, \
                     runtime.kv_cache_storage = \"host_pinned\")",
                    kokorin_mem::HOST_RING_RESERVE_GIB
                )));
            }
        }
    }

    hooks.emit(JobEvent::Phase(JobPhase::Denoise));

    let dit_spec = DitPhaseSpec::from_config(
        config,
        yield_every,
        footprints.expect("footprints accompany the HIP rig"),
    );

    // Obtain the DiT: on the route it arrives from the embed boundary's
    // slot; standalone it loads inline here (then the load verifies).
    let dit_model: Option<DitModel>;
    if let Some(r) = rig.as_mut() {
        let dit_slot = Arc::clone(&r.dit);
        inline_dit(&dit_slot, hooks, &dit_spec)?;
        if !preload_verified {
            r.phase_loaded(hooks)?;
        }
        let model = drain(&r.dit).ok_or_else(|| {
            JobError::Other("DiT model missing from the phase handoff slot".to_string())
        })?;
        if model.weights_are_q8_resident() {
            let weights_gib =
                model.gpu_blocks_vram_bytes().unwrap_or(0) as f64 / (1024.0 * 1024.0 * 1024.0);
            let blocks = model.gpu_blocks.len();
            let workspace_mb = 2
                * model
                    .gpu_blocks
                    .first()
                    .map(kokorin_dit::gpu::GpuBlockWeights::max_weight_elements)
                    .unwrap_or(0)
                * 2 // bf16 bytes
                / (1024 * 1024);
            hooks.emit(JobEvent::Log(format!(
                "[Stage 2] DiT weights: Q8-resident {weights_gib:.2} GiB + dequant workspace \
                 {workspace_mb} MB ({blocks} blocks; per-GEMM dequant + transpose at step time)"
            )));
        } else {
            hooks.emit(JobEvent::Log(format!(
                "[Stage 2] DiT weights: bf16-resident ({} blocks; GPU Q8_0 dequant + transpose at load)",
                model.gpu_blocks.len()
            )));
        }
        dit_model = Some(model);
    } else {
        // CPU backend: host metadata + weights, no GPU residency.
        hooks.emit(JobEvent::Log(format!(
            "[Stage 2] Loading DiT model from {}...",
            dit_path.display()
        )));
        let t_dit_load = std::time::Instant::now();
        let cpu_file = GgufFile::open(dit_path)?;
        let cpu_streamer = BlockStreamer::new(&cpu_file)?;
        let weights = cpu_streamer.load_weights()?;
        let dit_config = derive_dit_config(&cpu_file, &cpu_streamer, &weights)?;
        let mut model = DitModel::from_weights(weights, Vec::new(), dit_config)?;
        model.set_yield_every(yield_every);
        model.set_use_kv_cache(false); // CPU path has no GPU decode
        crate::phase::apply_lora_to_model(&mut model, &config.lora, Some(hooks))?;
        hooks.emit(JobEvent::Log(format!(
            "[Stage 2] Model initialization (DiT streamer) took {:.2}s",
            t_dit_load.elapsed().as_secs_f32()
        )));
        dit_model = Some(model);
    }
    let mut dit_model = dit_model.expect("DiT model built above");

    // The streamer and its file live in this frame — the model itself is
    // self-owned (weights resident in VRAM or host blocks).
    let dit_file = GgufFile::open(dit_path)?;
    let streamer = BlockStreamer::new(&dit_file)?;

    // Prefetch the NEXT phase (decode) so its upload overlaps the denoise
    // compute. With `runtime.decode = cpu-fp32` there is no GPU decode work —
    // nothing is submitted and the boundary obtains nothing.
    if let (Some(r), true) = (rig.as_mut(), gpu_decode) {
        submit_vae_decoder(
            r,
            hooks,
            vae_path,
            footprints
                .expect("footprints accompany the HIP rig")
                .vae_dec,
        )?;
    }

    // Latents initialization
    let hh = 2 * (params.height as usize / 32);
    let ww = 2 * (params.width as usize / 32);
    let seq_len = hh * ww;
    let channels = dit_model.config.in_channels;
    let total_latents = seq_len * channels;

    let mut scheduler = FlowMatchEulerDiscreteScheduler::default();
    scheduler.set_timesteps(params.steps as usize, seq_len)?;

    let seed = params
        .seed
        .or_else(|| config.runtime.seed.map(|s| s as u64))
        .unwrap_or_else(|| {
            let r = fastrand::u64(0..=kokorin_config::MAX_SEED as u64);
            hooks.emit(JobEvent::Log(format!(
                "[Seed] No seed specified in args or config; generated random seed: {r}"
            )));
            r
        });
    hooks.emit(JobEvent::Seed { seed });

    let mut latents = generate_normal_latents(total_latents, seed);

    // t2i conditioning (oracle contract): every VLM slot is
    // text (`image_pad_mask` false), plus `T / 4` appended target slots, and
    // a single target image shape `(1, hh, ww)`.
    let context_dim = dit_model.config.context_dim;
    if embed.embeds.is_empty() || !embed.embeds.len().is_multiple_of(context_dim) {
        return Err(JobError::InvalidArgument(format!(
            "embed cache entry has {} values, not a multiple of context_dim {context_dim}",
            embed.embeds.len()
        )));
    }
    let vlm_len = embed.embeds.len() / context_dim;
    if embed.image_pad_mask.len() != vlm_len || embed.attention_mask.len() != vlm_len {
        return Err(JobError::InvalidArgument(format!(
            "cached embedding has {} image-mask and {} attention-mask slots but its {vlm_len} embedding rows require {vlm_len} of each",
            embed.image_pad_mask.len(),
            embed.attention_mask.len()
        )));
    }
    let vision_slots = embed
        .image_pad_mask
        .iter()
        .filter(|&&is_image| is_image)
        .count();
    if vision_slots > 0 {
        // The DiT joint layout expects one latent block per image slot, but
        // the standalone denoise stage only loads the target latents, so a
        // reference-conditioned cache is denoised with its vision slots
        // standing in as text tokens. Say so instead of pretending this is
        // full reference conditioning.
        hooks.emit(JobEvent::Log(format!(
            "[Stage 2] Warning: cached embedding holds {vision_slots} reference vision slots; the standalone denoise stage has no condition-image latents, so they are treated as text tokens (use `all --ref` for full reference conditioning)"
        )));
    }
    let mut image_pad_mask = vec![false; vlm_len];
    image_pad_mask.extend(std::iter::repeat_n(true, seq_len / 4));

    let neg_image_pad_mask = if let Some(ref neg) = negative_embed {
        let neg_vlm_len = neg.embeds.len() / context_dim;
        let mut mask = vec![false; neg_vlm_len];
        mask.extend(std::iter::repeat_n(true, seq_len / 4));
        Some(mask)
    } else {
        None
    };

    let preview_every = params
        .preview_every
        .unwrap_or(config.runtime.preview_every as u32) as usize;
    let mut denoise_loop = DenoiseLoop::new(DenoiseConfig {
        preview_every,
        yield_every,
        sleep_on_yield: false,
        yield_sleep_ms: 10,
    });
    let timesteps = scheduler.timesteps().to_vec();

    // GPU gap tracking (KOKORIN_GAP_TRACK): duty-cycle sampler plus per-phase
    // marks for the denoise loop; inert when the env knob is off.
    let mut gap = crate::gap::GpuGapTracker::from_env();
    let mut gap_windows: Vec<(std::time::Instant, std::time::Instant)> = Vec::new();
    let mut gap_prev_end: Option<std::time::Instant> = None;
    if gap.enabled() {
        hooks.emit(JobEvent::Log(
            "[Denoise] GPU gap tracking enabled (KOKORIN_GAP_TRACK)".to_string(),
        ));
    }

    // Diagnostic stage breakdown: `KOKORIN_TIMING=1` charges each bucket with a
    // stream sync, so the numbers are GPU time rather than queue time.
    let stage_timing = std::env::var("KOKORIN_TIMING")
        .is_ok_and(|v| v == "1" || v == "true" || v == "yes" || v == "on");
    if stage_timing {
        dit_model.set_stage_timing(true);
        hooks.emit(JobEvent::Log(
            "[Denoise] Per-stage GPU timing enabled (KOKORIN_TIMING); syncs at every bucket boundary"
                .to_string(),
        ));
    }
    let mut timing_prev = dit_model.stage_timing_report().unwrap_or_default();

    denoise_loop.run(
        &scheduler,
        &mut latents,
        &hooks.cancel,
        |step_idx, cur_latents| {
            hooks.emit(JobEvent::Step {
                step: step_idx,
                total: params.steps as usize,
            });
            // Oracle-scaled timestep: the scheduler stores `sigma * 1000`,
            // the transformer receives `t / 1000` (upstream diffusers semantics).
            let t = timesteps[step_idx] / 1000.0;
            hooks.emit(JobEvent::Log(format!(
                "[Denoise] Step {}/{} (timestep: {:.4})...",
                step_idx + 1,
                params.steps,
                timesteps[step_idx]
            )));
            let cond = kokorin_dit::DitConditioning {
                txt_embeddings: &embed.embeds,
                txt_attention_mask: None,
                image_pad_mask: &image_pad_mask,
                img_shapes: &[(1usize, hh, ww)],
                latents: cur_latents,
            };
            let t_step = std::time::Instant::now();
            let t_entry = std::time::Instant::now();
            let mut gpu_perf: Option<kokorin_dit::StepPerf> = None;
            let v_pos = if hip {
                match dit_model.forward_gpu(&streamer, &cond, t) {
                    Ok(v) => {
                        gpu_perf = Some(dit_model.last_step_perf());
                        Ok::<Vec<f32>, kokorin_pipeline::PipelineError>(v)
                    }
                    Err(e) => {
                        hooks.emit(JobEvent::Log(format!(
                            "[Denoise] Warning: GPU forward failed at step {}/{}: {e:?}; \
                             falling back to CPU streaming (slower)",
                            step_idx + 1,
                            params.steps
                        )));
                        dit_model
                            .forward_streaming(&streamer, &cond, t)
                            .map_err(kokorin_pipeline::PipelineError::DitError)
                    }
                }?
            } else {
                dit_model.forward_streaming(&streamer, &cond, t)?
            };

            let v = if do_true_cfg {
                let neg = negative_embed.as_ref().unwrap();
                let neg_mask = neg_image_pad_mask.as_ref().unwrap();
                let cond_neg = kokorin_dit::DitConditioning {
                    txt_embeddings: &neg.embeds,
                    txt_attention_mask: None,
                    image_pad_mask: neg_mask,
                    img_shapes: &[(1usize, hh, ww)],
                    latents: cur_latents,
                };
                let v_neg = if hip {
                    match dit_model.forward_gpu_uncond(&streamer, &cond_neg, t) {
                        Ok(v) => Ok::<Vec<f32>, kokorin_pipeline::PipelineError>(v),
                        Err(e) => {
                            hooks.emit(JobEvent::Log(format!(
                                "[Denoise] Warning: GPU uncond forward failed at step {}/{}: {e:?}; \
                                 falling back to CPU streaming (slower)",
                                step_idx + 1,
                                params.steps
                            )));
                            dit_model
                                .forward_streaming(&streamer, &cond_neg, t)
                                .map_err(kokorin_pipeline::PipelineError::DitError)
                        }
                    }?
                } else {
                    dit_model.forward_streaming(&streamer, &cond_neg, t)?
                };
                crate::edit::guided_velocity(&v_pos, &v_neg, true_cfg_scale)
            } else {
                v_pos
            };
            hooks.emit(JobEvent::Log(format!(
                "[Denoise] Step {}/{} completed in {:.2}s",
                step_idx + 1,
                params.steps,
                t_step.elapsed().as_secs_f32()
            )));
            if stage_timing {
                let now = dit_model.stage_timing_report().unwrap_or_default();
                let d = now.since(&timing_prev);
                timing_prev = now;
                hooks.emit(JobEvent::Log(format!(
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
            if step_idx == 0 {
                emit_vram_watermark(hooks, "after step 1 (per-step scratch resident)");
            }
            // Sync-free per-step breakdown (shared helper, same line the edit
            // route prints): the t2i route used to stay silent here.
            if let Some(p) = gpu_perf.as_ref() {
                crate::perf::emit_step_perf(
                    hooks,
                    p,
                    crate::perf::StepPerfCtx {
                        step_idx,
                        total_steps: params.steps as usize,
                        t_step,
                        t_entry,
                        concat_ms: 0.0,
                    },
                );
            }
            // GPU gap tracking: close the step window with the internal-phase
            // marks reconstructed from `StepPerf`, then report where the GPU
            // idled inside this step.
            if gap.enabled() {
                let t_end = std::time::Instant::now();
                if let Some(prev_end) = gap_prev_end.take() {
                    gap_windows.push((prev_end, t_step));
                }
                gap.mark_at(t_step, &format!("s{}", step_idx + 1));
                if let Some(p) = gpu_perf.as_ref() {
                    gap.mark_step_phases(p);
                }
                gap.mark_at(t_end, "end");
                gap_windows.push((t_step, t_end));
                hooks.emit(JobEvent::Log(crate::gap::format_step_report(
                    step_idx + 1,
                    params.steps as usize,
                    &gap.report_range(t_step, t_end),
                )));
                gap_prev_end = Some(t_end);
            }
            Ok(v)
        },
        |step_idx, cur_latents| {
            if preview_every > 0 && should_preview(step_idx, params.steps as usize, preview_every) {
                // A failed preview must not fail the job (the final output is
                // unaffected), but it is never silent: the warning surfaces in
                // the CLI stdout and the server log alike.
                let stored = fast_preview_png(cur_latents, params.height, params.width)
                    .and_then(|png| params.store.put_file(&png, "png").map_err(JobError::from));
                match stored {
                    Ok(sha) => {
                        hooks.emit(JobEvent::Preview {
                            step: step_idx,
                            sha: sha.clone(),
                        });
                        hooks.emit(JobEvent::Log(format!(
                            "[Preview] Saved fast preview (<2ms): store entry {sha}"
                        )));
                    }
                    Err(e) => hooks.emit(JobEvent::Log(format!(
                        "[Preview] Warning: fast preview failed at step {}/{} (non-fatal): {e}",
                        step_idx + 1,
                        params.steps
                    ))),
                }
            }
            Ok(())
        },
    )?;

    // GPU gap tracking: loop-wide summary — which phase leaves the GPU idle.
    if gap.enabled() {
        hooks.emit(JobEvent::Log(crate::gap::format_gap_summary(
            &gap.aggregate(&gap_windows),
        )));
        gap.stop();
    }

    // Denoise→decode boundary: sync FIRST, release the DiT (drop_device),
    // verify_release, advance, then obtain the prefetched/resident decoder.
    let mut drop_dit = |hooks: &JobHooks| -> Result<(), JobError> {
        if hip {
            dit_model
                .drop_device()
                .map_err(|e| JobError::Other(e.to_string()))?;
        }
        hooks.emit(JobEvent::Log(
            "[Stage 2] DiT released; syncing device...".to_string(),
        ));
        if hip {
            sync_device_logged(hooks, "freeing DiT blocks and scratch");
        }
        emit_vram_watermark(hooks, "after freeing DiT blocks and scratch");
        Ok(())
    };

    hooks.emit(JobEvent::Phase(JobPhase::Decode));

    // The resident decoder for the gpu-banded decode; `None` keeps the CPU
    // decode (`runtime.decode = cpu-fp32` reference path).
    let mut resident_decoder: Option<GpuVaeDecoder> = None;
    match rig.as_mut() {
        Some(r) if gpu_decode => {
            let dec_slot = Arc::clone(&r.vae_decoder);
            let vae_gib = crate::phase::vae_gib(config)?;
            let mut inline = |hooks: &JobHooks| {
                crate::phase::inline_vae_decoder(&dec_slot, hooks, vae_path, vae_gib)
            };
            r.boundary(hooks, "denoise release", &mut drop_dit, &mut inline)?;
            resident_decoder = drain(&r.vae_decoder);
        }
        Some(r) => {
            // No GPU decode phase work: the boundary still releases the DiT
            // and advances the ledger; the CPU decode needs nothing obtained.
            let mut no_obtain = |_hooks: &JobHooks| Ok(());
            r.boundary(hooks, "denoise release", &mut drop_dit, &mut no_obtain)?;
        }
        None => {
            (drop_dit)(hooks)?;
        }
    }

    // Final decode: the RESIDENT GpuVaeDecoder (gpu-banded) or the CPU
    // decoder (`runtime.decode = cpu-fp32` / non-HIP).
    emit_vram_watermark(hooks, "before VAE decode");
    let t_vae = std::time::Instant::now();
    let band_rows = config.runtime.band_rows as usize;
    let decoded = match resident_decoder.as_ref() {
        Some(gpu) => {
            hooks.emit(JobEvent::Log(
                "[Stage 2] Running GPU-accelerated banded VAE decode (resident decoder)..."
                    .to_string(),
            ));
            gpu.decode_gpu(&latents, params.height, params.width, band_rows)?
        }
        None => {
            hooks.emit(JobEvent::Log(
                "[Stage 2] Running CPU banded fp32 VAE decode...".to_string(),
            ));
            let vae_weights = VaeWeights::from_file(vae_path)?;
            let vae_decoder = AutoencoderKLQwenImage21Decoder::from_weights(&vae_weights)?;
            drop(vae_weights);
            vae_decoder.decode(&latents, params.height, params.width, band_rows)?
        }
    };
    hooks.emit(JobEvent::Log(format!(
        "[Stage 2] VAE decode completed in {:.2}s",
        t_vae.elapsed().as_secs_f32()
    )));
    let channels = if decoded.len() >= 4 * (params.height as usize * params.width as usize) {
        4
    } else {
        3
    };
    let rgb = AutoencoderKLQwenImage21Decoder::to_interleaved(
        &decoded,
        channels,
        params.height as usize,
        params.width as usize,
    )?;

    // Final teardown: release the resident decoder, sync, release guard.
    if let Some(r) = rig.as_mut() {
        if resident_decoder.is_some() {
            let mut drop_decoder = move |_hooks: &JobHooks| -> Result<(), JobError> {
                resident_decoder.take();
                Ok(())
            };
            r.finish(hooks, "freeing VAE decoder", &mut drop_decoder)?;
        }
    } else if hip {
        sync_device_logged(hooks, "freeing VAE decoder");
    }

    hooks.emit(JobEvent::Phase(JobPhase::Save));
    let png = encode_rgb_png(&rgb, params.width, params.height)?;
    let sha = params.store.put_file(&png, "png")?;
    match params.output.as_ref() {
        Some(path) => {
            if let Some(parent) = path.parent() {
                if !parent.as_os_str().is_empty() {
                    std::fs::create_dir_all(parent)?;
                }
            }
            std::fs::write(path, &png)?;
            hooks.emit(JobEvent::Log(format!(
                "Denoise output saved to {}",
                path.display()
            )));
        }
        None => hooks.emit(JobEvent::Log(format!(
            "Denoise output saved to store entry {sha}"
        ))),
    }
    hooks.emit(JobEvent::Output { sha: sha.clone() });

    hooks.emit(JobEvent::Phase(JobPhase::Done));
    Ok(sha)
}
