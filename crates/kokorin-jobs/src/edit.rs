//! Multi-reference (1..=10) end-to-end job through the edit chain:
//! `embed → ref-encode(gpu-banded knob) → denoise → decode`.
//!
//! `run_edit_job` OWNS the route's [`PhaseRig`] (chain + engine + slots),
//! the same pattern as the t2i dispatcher: the embed phase loads tower + LM
//! concurrently and releases BOTH at one boundary (prefetching the VAE
//! encoder on the gpu-banded knob), the ref-encode phase runs the banded
//! GPU encoder while the DiT uploads in the background, the denoise phase
//! takes the preloaded DiT from the slot while the VAE decoder prefetches,
//! and the final decode consumes the resident `GpuVaeDecoder`.
//! `runtime.ref_encode_backend = cpu-fp32` removes the encoder phase (the
//! refs encode on CPU inside the denoise-phase prep); `runtime.decode =
//! cpu-fp32` keeps the CPU final decode. Previews during denoise stay CPU.

use std::path::Path;
use std::sync::Arc;

use fastrand;
use kokorin_config::Config;
use kokorin_dit::{BlockStreamer, DitModel};
use kokorin_gguf::GgufFile;
use kokorin_pipeline::edit::{calculate_dimensions, EditConfig, EditPipeline};
use kokorin_vae::{AutoencoderKLQwenImage21Decoder, AutoencoderKLQwenImage21Encoder, VaeWeights};

use crate::denoise::load_embed_entry;
use crate::diag::sync_device_logged;
use crate::dit_setup::derive_dit_config;
use crate::embed::{cache_key_for, run_embed_phase, EmbedBoundary};
use crate::error::JobError;
use crate::events::{JobEvent, JobHooks, JobPhase};
use crate::media::{encode_rgb_png, load_reference_images};
use crate::params::EditJobParams;
use crate::phase::{
    edit_plan, gpu_ref_encode, inline_dit, inline_vae_encoder, submit_dit, submit_vae_decoder,
    DitPhaseSpec, Footprints, PhaseRig,
};
use crate::slots::drain;

/// Emits one `[Handoff]` stage bucket line: the stage's own wall since `t`
/// and the running total since `t0` (the moment the reference VAE encode
/// returned). Host `Instant` arithmetic only — pure logging.
fn emit_handoff_bucket(
    hooks: &JobHooks,
    stage: &str,
    t: std::time::Instant,
    t0: std::time::Instant,
) {
    hooks.emit(JobEvent::Log(format!(
        "[Handoff] stage={stage} ms={:.1} total_since_encode_ms={:.1}",
        t.elapsed().as_secs_f64() * 1000.0,
        t0.elapsed().as_secs_f64() * 1000.0,
    )));
}

/// Guided CFG combine over target-only velocities: `vn + scale * (vp - vn)`.
pub fn guided_velocity(v_pos: &[f32], v_neg: &[f32], scale: f32) -> Vec<f32> {
    v_pos
        .iter()
        .zip(v_neg)
        .map(|(&vp, &vn)| vn + scale * (vp - vn))
        .collect()
}

/// Multi-reference (1..=10) end-to-end job.
///
/// Memory staging is the phase chain itself: encoder, VAE encoder, DiT and
/// VAE decoder never coexist
/// across phase boundaries — the [`PhaseChain`] guards verify one boundary
/// per transition (sync → drop → verify_release → advance → obtain →
/// verify_loaded → watermark).
pub fn run_edit_job(
    params: &EditJobParams,
    config: &Config,
    hooks: &JobHooks,
) -> Result<String, JobError> {
    hooks.emit(JobEvent::Phase(JobPhase::Embed));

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
    // CFG derivation mirrors the t2i dispatcher: params win over the config
    // runtime, a blank negative resolves to none, and a scale > 1.0 without a
    // negative prompt fails loud.
    let true_cfg_scale = params
        .true_cfg_scale
        .unwrap_or(config.runtime.true_cfg_scale as f32);
    let negative_prompt = params
        .negative_prompt
        .as_deref()
        .or(Some(config.runtime.negative_prompt.as_str()))
        .filter(|s| !s.trim().is_empty());
    let do_true_cfg = true_cfg_scale > 1.0 && negative_prompt.is_some();
    if true_cfg_scale > 1.0 && negative_prompt.is_none() {
        return Err(JobError::InvalidArgument(
            "true_cfg_scale > 1.0 requires a non-empty negative_prompt".to_string(),
        ));
    }

    let t_all = std::time::Instant::now();
    let ref_images = load_reference_images(&params.refs)?;
    if ref_images.is_empty() {
        return Err(JobError::InvalidArgument(
            "the edit route requires 1..=10 reference images".to_string(),
        ));
    }
    hooks.emit(JobEvent::Log(format!(
        "[Edit] Full reference conditioning with {} reference image(s)",
        ref_images.len()
    )));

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

    let store = &params.store;
    let max_entries = config.server.embed_cache_max_entries as usize;

    let hip = config.runtime.backend == kokorin_config::Backend::Hip;
    let gpu_encode = hip && gpu_ref_encode(config);

    let yield_every = params
        .yield_every
        .unwrap_or_else(|| config.runtime.yield_every.max(0) as u32);

    // Stage 1 (embed): serve from disk cache when possible so repeated runs
    // never load the encoder — and never WALK the embed phase (the chain
    // plan below starts one phase later).
    let pos_key = cache_key_for(&params.prompt, config, &ref_images)?;
    hooks.emit(JobEvent::CacheKey {
        key: pos_key.clone(),
    });
    let neg_key = if do_true_cfg {
        Some(crate::embed::neg_cache_key_for(
            negative_prompt.unwrap(),
            config,
            &ref_images,
        )?)
    } else {
        None
    };
    // The embed phase is dropped from the chain plan only when BOTH entries
    // are present; a cached positive with a missing/pruned negative re-walks
    // the phase (the embed phase skips whichever key already exists).
    let pos_cached = store.embed_contains(&pos_key)?;
    let neg_cached = match &neg_key {
        Some(k) => store.embed_contains(k)?,
        None => true,
    };
    let embed_cached = pos_cached && neg_cached;

    // Footprints derived ONCE per job — and only open the LM/mmproj files
    // when the plan actually has an embed phase (never on a full cache hit).
    let footprints = Footprints::derive(config, !embed_cached)?;
    let mut rig = if hip {
        Some(PhaseRig::new(
            edit_plan(&footprints, embed_cached, gpu_encode),
            config,
        ))
    } else {
        None
    };
    let dit_spec = DitPhaseSpec::from_config(config, yield_every, &footprints);
    let vae_enc_gib = footprints.vae_enc;
    let vae_dec_gib = footprints.vae_dec;

    let pos_embeds = if embed_cached {
        hooks.emit(JobEvent::Log(format!(
            "[Stage 1/2] Embedding served from cache: {pos_key}"
        )));
        load_embed_entry(store, &pos_key).map_err(|_| {
            JobError::Other(format!(
                "cache entry {pos_key} vanished between check and read"
            ))
        })?
    } else {
        let lm_path = Path::new(&config.models.text_encoder.lm);
        if !lm_path.exists() {
            return Err(JobError::ModelNotFound {
                component: "text_encoder.lm",
                path: lm_path.to_path_buf(),
            });
        }
        let mmproj_path = Path::new(&config.models.text_encoder.mmproj);
        if !mmproj_path.exists() {
            return Err(JobError::ModelNotFound {
                component: "text_encoder.mmproj",
                path: mmproj_path.to_path_buf(),
            });
        }
        hooks.emit(JobEvent::Log(format!(
            "[Stage 1/2] Encoding prompt and {} reference images...",
            ref_images.len()
        )));
        let t_stage1 = std::time::Instant::now();
        // The vision-tower ref geometry must match the latents geometry
        // below: one VLM slot covers one 2x2 latent group, so both sides
        // resize the references to the same per-ref dimensions —
        // `calculate_dimensions(output_resolution², w/h)` per reference,
        // mirroring the upstream diffusers step 1.
        let output_resolution = config.runtime.output_resolution as u32;
        let target_area = (output_resolution * output_resolution).max(1);

        if hip {
            let r = rig.as_mut().expect("HIP edit rig built above");
            let enc_slot = Arc::clone(&r.vae_encoder);
            let dit_slot = Arc::clone(&r.dit);
            let boundary = if gpu_encode {
                // embed prefetches the VAE ENCODER (it fits alongside the
                // embed set); the boundary obtains it.
                EmbedBoundary {
                    label: "embed release",
                    log_model_swap: false,
                    submit_next: Box::new(move |rig, hooks| {
                        crate::phase::submit_vae_encoder(rig, hooks, vae_path, vae_enc_gib)?;
                        Ok(())
                    }),
                    inline_next: Box::new(move |hooks| {
                        inline_vae_encoder(&enc_slot, hooks, vae_path, vae_enc_gib)
                    }),
                }
            } else {
                // cpu-fp32 encode: no encoder phase; the DiT cannot fit next
                // to the embed set — the boundary loads it inline.
                let dit_spec_submit = dit_spec.clone();
                let dit_spec_inline = dit_spec.clone();
                EmbedBoundary {
                    label: "embed release",
                    log_model_swap: false,
                    submit_next: Box::new(move |rig, hooks| {
                        submit_dit(rig, hooks, &dit_spec_submit)?;
                        Ok(())
                    }),
                    inline_next: Box::new(move |hooks| {
                        inline_dit(&dit_slot, hooks, &dit_spec_inline)
                    }),
                }
            };
            run_embed_phase(
                &params.prompt,
                negative_prompt.filter(|_| do_true_cfg),
                &ref_images,
                target_area,
                config,
                yield_every,
                hooks,
                store,
                max_entries,
                r,
                boundary,
            )?;
            hooks.emit(JobEvent::Log(format!(
                "[Stage 1/2] Text encoder execution completed in {:.2}s",
                t_stage1.elapsed().as_secs_f32()
            )));
        } else {
            crate::embed::run_embed_phase_cpu(
                &params.prompt,
                negative_prompt.filter(|_| do_true_cfg),
                &ref_images,
                target_area,
                config,
                hooks,
                store,
                max_entries,
            )?;
            hooks.emit(JobEvent::Log(format!(
                "[Stage 1/2] Text encoder execution completed in {:.2}s",
                t_stage1.elapsed().as_secs_f32()
            )));
        }
        load_embed_entry(store, &pos_key).map_err(|_| {
            JobError::Other(format!(
                "embed phase completed but cache entry {pos_key} is missing"
            ))
        })?
    };

    // The negative embedding carries the same reference vision tokens as the
    // positive one (encoded multimodally with the same refs).
    let neg_embeds = if do_true_cfg {
        let neg_key = neg_key.as_deref().expect("CFG derives the neg key above");
        let neg = load_embed_entry(store, neg_key).map_err(|_| {
            JobError::InvalidArgument(format!(
                "negative embedding {neg_key:?} not present in cache; re-run the embed stage"
            ))
        })?;
        hooks.emit(JobEvent::Log(format!(
            "[Stage 1/2] CFG enabled (scale = {true_cfg_scale:.1}): using negative embedding {neg_key}"
        )));
        Some(neg)
    } else {
        None
    };

    let vision_slots = pos_embeds.vision_tokens(0);
    // Per-reference latent-token budget from the SAME geometry the encoder
    // and `prepare_ref_latents` use: `calculate_dimensions(output_resolution²,
    // own ratio)` per ref, /16 latent grid. Common-dims degeneration with
    // equal-ratio refs is naturally covered; the sum stays general.
    let output_resolution = config.runtime.output_resolution as u32;
    let ref_latent_tokens: usize = ref_images
        .iter()
        .map(|r| {
            let aspect = f64::from(r.width) / f64::from(r.height);
            let (ref_w, ref_h) =
                calculate_dimensions(output_resolution * output_resolution, aspect);
            (ref_h as usize / 16) * (ref_w as usize / 16)
        })
        .sum();
    if 4 * vision_slots != ref_latent_tokens {
        return Err(JobError::InvalidArgument(format!(
            "cached embedding holds {vision_slots} vision slots but the reference latents account for {} tokens (4x the slots); delete the stale embed cache entry {pos_key:?} and re-run",
            ref_latent_tokens / 4
        )));
    }

    // Joint DiT conditioning layout: the encoder's slot mask (true at every
    // reference vision slot) plus one appended slot per 2x2 group of target
    // latents; one img_shapes block per reference, target last. Identical
    // geometry to `EditPipeline::prepare_ref_latents` (output_resolution²
    // area, own ratio per ref, /16 grid).
    let hh = 2 * (params.height as usize / 32);
    let ww = 2 * (params.width as usize / 32);
    let seq_len = hh * ww;
    let mut joint_image_pad_mask = pos_embeds.image_pad_mask.clone();
    joint_image_pad_mask.extend(std::iter::repeat_n(true, seq_len / 4));
    let mut img_shapes: Vec<(usize, usize, usize)> = ref_images
        .iter()
        .map(|r| {
            let aspect = f64::from(r.width) / f64::from(r.height);
            let (ref_w, ref_h) =
                calculate_dimensions(output_resolution * output_resolution, aspect);
            (1usize, ref_h as usize / 16, ref_w as usize / 16)
        })
        .collect();
    img_shapes.push((1, hh, ww));
    // The negative embed's mask already carries the reference vision slots
    // (it was encoded multimodally with the same refs); the joint neg layout
    // appends the same target slots.
    let neg_image_pad_mask = neg_embeds.as_ref().map(|neg| {
        let mut mask = neg.image_pad_mask.clone();
        mask.extend(std::iter::repeat_n(true, seq_len / 4));
        mask
    });

    // Denoise-phase ledger: declare the prefix KV-cache bytes
    // (`runtime.use_kv_cache`) once the joint geometry is known — the fit
    // depends on the actual text + reference token count. The decode itself
    // re-gates on free VRAM at the reservation and fails loud naming the
    // knob if residency cannot cover it. On the `host_pinned` storage the
    // cache never enters the VRAM ledger; the pinned bytes gate on live
    // MemAvailable here instead — the only trustworthy signal.
    if hip && config.runtime.use_kv_cache {
        // `pos_embeds.image_pad_mask` is the encoder's VLM slot mask —
        // pre-target (the joint mask below appends the target slots), so
        // this counts the true prefix rows. CFG adds the negative embed's
        // own prefix (the same reference slots) to the ledger.
        let prefix_rows = crate::phase::kv_prefix_rows(&pos_embeds.image_pad_mask);
        let mut total_cache_gib = crate::phase::kv_cache_gib(config, prefix_rows)?;
        let mut neg_prefix_info = String::new();
        if let Some(ref neg) = neg_embeds {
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

    // Stage 2 setup: the pipeline's CPU VAE pair (host-resident) — previews
    // during denoise stay CPU, and the cpu-fp32 knobs keep their CPU paths.
    hooks.emit(JobEvent::Log(format!(
        "[Stage 2] Loading VAE weights from {}...",
        vae_path.display()
    )));
    let t_vae_load = std::time::Instant::now();
    let vae_weights = VaeWeights::from_file(vae_path)?;
    hooks.emit(JobEvent::Log(format!(
        "[Stage 2] VAE weights read in {:.2}s; building encoder...",
        t_vae_load.elapsed().as_secs_f32()
    )));
    let vae_encoder = AutoencoderKLQwenImage21Encoder::from_weights(&vae_weights)?;
    hooks.emit(JobEvent::Log(format!(
        "[Stage 2] VAE encoder built in {:.2}s; building decoder...",
        t_vae_load.elapsed().as_secs_f32()
    )));
    let vae_decoder = AutoencoderKLQwenImage21Decoder::from_weights(&vae_weights)?;
    drop(vae_weights);
    hooks.emit(JobEvent::Log(format!(
        "[Stage 2] VAE encoder+decoder loaded in {:.2}s",
        t_vae_load.elapsed().as_secs_f32()
    )));

    let preview_every = params
        .preview_every
        .unwrap_or(config.runtime.preview_every as u32) as usize;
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

    let edit_config = EditConfig {
        height: params.height,
        width: params.width,
        // Ref-preprocessing geometry knob (whitelist-validated at config
        // parse); also the embed-cache key resolution for this route.
        output_resolution,
        steps: params.steps as usize,
        seed,
        true_cfg_scale,
        preview_every,
        band_rows: config.runtime.band_rows as usize,
    };
    let mut pipeline = EditPipeline::new(edit_config, vae_encoder, vae_decoder);

    hooks.emit(JobEvent::Phase(JobPhase::Denoise));
    hooks.emit(JobEvent::Log(
        "[Stage 2/2] Running denoise and VAE decode (edit route)...".to_string(),
    ));
    let t_stage2 = std::time::Instant::now();

    // --- Ref-encode phase (gpu-banded knob only) ---------------------------
    // [Handoff] VAE→DIT brackets: host `Instant` wraps around the existing
    // calls only — no new syncs, no new dispatches, no ordering changes.
    // `t0` starts the moment the ref-encode returns; every bucket logs its
    // own wall plus the running total since the encode.
    let mut boundary_ms = 0.0f64;
    let mut obtain_ms = 0.0f64;
    let (ref_latents, t0) = if gpu_encode {
        let r = rig.as_mut().expect("gpu-banded edit rig");
        if embed_cached {
            // The chain STARTS here: the encoder was never loaded — inline
            // load at the phase start, then the load verifies.
            let enc_slot = Arc::clone(&r.vae_encoder);
            let inline =
                |hooks: &JobHooks| inline_vae_encoder(&enc_slot, hooks, vae_path, vae_enc_gib);
            // A boundary-equivalent start: sync (device idle at job start),
            // "drop" nothing, obtain inline, verify.
            crate::diag::sync_device_logged(hooks, "job start (ref-encode)");
            inline(hooks)?;
            r.phase_loaded(hooks)?;
        }
        let gpu_encoder: Option<_> = drain(&r.vae_encoder);
        let gpu_encoder = gpu_encoder.ok_or_else(|| {
            JobError::Other("vae-encoder missing from the phase handoff slot".to_string())
        })?;

        // The DiT prefetch is submitted NOW so its upload overlaps the
        // ref-encode compute (phase load verified above).
        {
            let r = rig.as_mut().expect("gpu-banded edit rig");
            submit_dit(r, hooks, &dit_spec)?;
        }

        hooks.emit(JobEvent::Log(
            "[Stage 2] Encoding reference latents on the GPU (banded encoder)...".to_string(),
        ));
        let latents =
            pipeline.prepare_ref_latents_with(&ref_images, Some(&gpu_encoder), yield_every)?;

        let t0 = std::time::Instant::now();
        rig.as_mut().expect("gpu-banded edit rig").handoff_t0 = Some(t0);

        // ref-encode boundary: sync FIRST, drop the encoder, verify the
        // release (the DiT may legitimately be resident), advance, obtain
        // the DiT. The boundary's own protocol steps (device sync,
        // verify_release, advance+preflight, obtain) log their sub-buckets
        // from inside `PhaseRig::boundary`.
        let dit_slot = {
            let r = rig.as_mut().expect("gpu-banded edit rig");
            Arc::clone(&r.dit)
        };
        let mut gpu_encoder_slot = Some(gpu_encoder);
        let mut drop_encoder = |hooks: &JobHooks| -> Result<(), JobError> {
            let t_drop = std::time::Instant::now();
            gpu_encoder_slot.take();
            sync_device_logged(hooks, "ref-encode release");
            emit_handoff_bucket(hooks, "drop_encoder", t_drop, t0);
            Ok(())
        };
        let dit_spec_inline = dit_spec.clone();
        let mut inline = |hooks: &JobHooks| inline_dit(&dit_slot, hooks, &dit_spec_inline);
        let r = rig.as_mut().expect("gpu-banded edit rig");
        let t_boundary = std::time::Instant::now();
        r.boundary(hooks, "ref-encode release", &mut drop_encoder, &mut inline)?;
        boundary_ms = t_boundary.elapsed().as_secs_f64() * 1000.0;
        obtain_ms = r.last_obtain_ms;
        emit_handoff_bucket(hooks, "boundary", t_boundary, t0);
        (latents, t0)
    } else {
        // cpu-fp32 knob: the refs encode on CPU inside the denoise-phase
        // prep (host work; no VRAM ledger phase).
        let latents = pipeline.prepare_ref_latents(&ref_images)?;
        let t0 = std::time::Instant::now();
        if let Some(r) = rig.as_mut() {
            r.handoff_t0 = Some(t0);
        }
        (latents, t0)
    };

    // --- Denoise phase ------------------------------------------------------
    let t_prep = std::time::Instant::now();
    let timesteps = pipeline.prepare_denoise(seq_len)?;
    let channels = 64usize;
    let total_target_latents = seq_len * channels;
    let mut target_latents =
        kokorin_pipeline::t2i::generate_normal_latents(total_target_latents, seed);
    emit_handoff_bucket(hooks, "prep", t_prep, t0);
    let prep_ms = t_prep.elapsed().as_secs_f64() * 1000.0;

    let total_steps = params.steps as usize;
    let dit_path_buf = dit_path.to_path_buf();

    // Obtain the preloaded DiT (the embed/ref-encode boundary delivered it;
    // on the cpu-fp32 route with a cache hit the chain STARTS at denoise —
    // load inline here, then the load verifies).
    if let Some(r) = rig.as_mut() {
        let dit_slot = Arc::clone(&r.dit);
        let started_at_chain_head = embed_cached && !gpu_encode;
        if started_at_chain_head {
            let t_obtain = std::time::Instant::now();
            crate::diag::sync_device_logged(hooks, "job start (denoise)");
            inline_dit(&dit_slot, hooks, &dit_spec)?;
            r.phase_loaded(hooks)?;
            obtain_ms = t_obtain.elapsed().as_secs_f64() * 1000.0;
            emit_handoff_bucket(hooks, "dit_obtain", t_obtain, t0);
        }
    }
    let mut dit_model: DitModel = if hip {
        let t_drain = std::time::Instant::now();
        let r = rig.as_ref().expect("HIP edit rig");
        let mut model = drain(&r.dit).ok_or_else(|| {
            JobError::Other("DiT model missing from the phase handoff slot".to_string())
        })?;
        model.set_use_kv_cache(config.runtime.use_kv_cache);
        model.set_kv_cache_storage(config.runtime.kv_cache_storage);
        emit_handoff_bucket(hooks, "slot_drain", t_drain, t0);
        model
    } else {
        // CPU backend: host metadata + weights, forward_streaming steps.
        hooks.emit(JobEvent::Log(format!(
            "[Stage 2] Loading DiT model from {}...",
            dit_path_buf.display()
        )));
        let file = GgufFile::open(&dit_path_buf)?;
        let streamer = BlockStreamer::new(&file)?;
        let weights = streamer.load_weights()?;
        let dit_config = derive_dit_config(&file, &streamer, &weights)?;
        let mut model = DitModel::from_weights(weights, Vec::new(), dit_config)?;
        model.set_yield_every(yield_every);
        model.set_use_kv_cache(false); // CPU path has no GPU decode
        crate::phase::apply_lora_to_model(&mut model, &config.lora, Some(hooks))?;
        model
    };
    let t_reopen = std::time::Instant::now();
    let dit_file = GgufFile::open(&dit_path_buf)?;
    let streamer = BlockStreamer::new(&dit_file)?;
    emit_handoff_bucket(hooks, "gguf_reopen", t_reopen, t0);
    let reopen_ms = t_reopen.elapsed().as_secs_f64() * 1000.0;

    // Prefetch the decoder so its upload overlaps the denoise compute
    // (gpu-banded decode knob only).
    let gpu_decode = hip && config.runtime.decode == kokorin_config::DecodeMode::GpuBanded;
    if let (Some(r), true) = (rig.as_mut(), gpu_decode) {
        let t_submit = std::time::Instant::now();
        submit_vae_decoder(r, hooks, vae_path, vae_dec_gib)?;
        emit_handoff_bucket(hooks, "decoder_submit", t_submit, t0);
    }

    // [Handoff] final summary, right before the first denoise step. `other`
    // is the unbucketed remainder (slot drain, decoder submit, chain
    // verifies, watermarks, host glue).
    let total_ms = t0.elapsed().as_secs_f64() * 1000.0;
    let other_ms = (total_ms - boundary_ms - obtain_ms - prep_ms - reopen_ms).max(0.0);
    hooks.emit(JobEvent::Log(format!(
        "[Handoff] vae→dit total={:.2}s boundary={boundary_ms:.1}ms obtain={obtain_ms:.1}ms prep={prep_ms:.1}ms reopen={reopen_ms:.1}ms other={other_ms:.1}ms",
        total_ms / 1000.0,
    )));

    let previews = pipeline.run_denoise_steps(
        &mut target_latents,
        &hooks.cancel,
        |step_idx, cur_target_latents| {
            // Checkpoint timeline: the wall starts at closure entry
            // so every millisecond of the step belongs to exactly one named
            // interval (concat → entry → dit-internal buckets → tail).
            let t_step = std::time::Instant::now();
            // Joint packed latents: condition references first, target last.
            let mut latents = Vec::with_capacity(ref_latents.len() + cur_target_latents.len());
            latents.extend_from_slice(&ref_latents);
            latents.extend_from_slice(cur_target_latents);
            let concat_ms = t_step.elapsed().as_secs_f64() * 1000.0;

            // `entry` transit start: everything from here to the top of
            // `forward_streaming_gpu` (conditioning struct, event emits,
            // forward_gpu wrapper) is named by the entry delta — nothing
            // between the concat and the GPU call stays unaccounted.
            let t_entry = std::time::Instant::now();

            let cond = kokorin_dit::DitConditioning {
                txt_embeddings: &pos_embeds.embeds,
                txt_attention_mask: None,
                image_pad_mask: &joint_image_pad_mask,
                img_shapes: &img_shapes,
                latents: &latents,
            };

            hooks.emit(JobEvent::Step {
                step: step_idx,
                total: total_steps,
            });
            // Oracle-scaled timestep: the scheduler stores `sigma * 1000`, the
            // transformer receives `t / 1000` (upstream diffusers semantics).
            let t = timesteps[step_idx] / 1000.0;
            hooks.emit(JobEvent::Log(format!(
                "[Denoise] Step {}/{} (timestep: {:.4})...",
                step_idx + 1,
                total_steps,
                timesteps[step_idx]
            )));

            let mut gpu_perf: Option<kokorin_dit::StepPerf> = None;
            let v_pos = if hip {
                match dit_model.forward_gpu(&streamer, &cond, t) {
                    Ok(v) => {
                        gpu_perf = Some(dit_model.last_step_perf());
                        v
                    }
                    Err(e) => {
                        hooks.emit(JobEvent::Log(format!(
                            "[Denoise] Warning: GPU forward failed at step {}/{}: {e:?}; \
                             falling back to CPU streaming (slower)",
                            step_idx + 1,
                            total_steps
                        )));
                        dit_model.forward_streaming(&streamer, &cond, t)?
                    }
                }
            } else {
                dit_model.forward_streaming(&streamer, &cond, t)?
            };

            // CFG: one extra logical forward per step on the negative
            // embedding (its own uncond runner on GPU). Both forwards return
            // target-only velocity rows, so the guided combine zips the two
            // target vectors directly — no ref-region arithmetic.
            let v = if do_true_cfg {
                let neg = neg_embeds.as_ref().expect("CFG loads the neg embed above");
                let neg_mask = neg_image_pad_mask
                    .as_ref()
                    .expect("CFG builds the neg joint mask above");
                let cond_neg = kokorin_dit::DitConditioning {
                    txt_embeddings: &neg.embeds,
                    txt_attention_mask: None,
                    image_pad_mask: neg_mask,
                    img_shapes: &img_shapes,
                    latents: &latents,
                };
                let v_neg = if hip {
                    match dit_model.forward_gpu_uncond(&streamer, &cond_neg, t) {
                        Ok(v) => v,
                        Err(e) => {
                            hooks.emit(JobEvent::Log(format!(
                                "[Denoise] Warning: GPU uncond forward failed at step {}/{}: {e:?}; \
                                 falling back to CPU streaming (slower)",
                                step_idx + 1,
                                total_steps
                            )));
                            dit_model.forward_streaming(&streamer, &cond_neg, t)?
                        }
                    }
                } else {
                    dit_model.forward_streaming(&streamer, &cond_neg, t)?
                };
                guided_velocity(&v_pos, &v_neg, true_cfg_scale)
            } else {
                v_pos
            };
            hooks.emit(JobEvent::Log(format!(
                "[Denoise] Step {}/{} completed in {:.2}s",
                step_idx + 1,
                total_steps,
                t_step.elapsed().as_secs_f32()
            )));
            // Sync-free per-step breakdown collected inside kokorin-dit
            // (`StepPerf`; host Instant wraps only). The lazy buckets (txt
            // chain, scratch alloc/re-upload) are reported on step 1 only —
            // they are nonzero only there.
            if let Some(p) = gpu_perf {
                // The wall is measured at the perf line so `tail`
                // (last_step_perf + the completed-log emit above) is a named
                // interval too, and wall − sum prints ≈ 0 every step — except
                // CFG steps, where wall spans the uncond forward the buckets
                // exclude, so unacc absorbs it by design.
                let t_line = std::time::Instant::now();
                let wall_ms = t_line.saturating_duration_since(t_step).as_secs_f64() * 1000.0;
                let entry_ms = p
                    .entry_from
                    .map(|t| t.saturating_duration_since(t_entry).as_secs_f64() * 1000.0)
                    .unwrap_or(0.0);
                let tail_ms = p
                    .done_at
                    .map(|t| t_line.saturating_duration_since(t).as_secs_f64() * 1000.0)
                    .unwrap_or(0.0);
                let pre_ms = p.head_ms
                    + p.prelude_upload_ms
                    + p.img_in_ms
                    + p.assemble_ms
                    + p.rope_ms
                    + p.scratch_ms;
                let txt_step1 = if step_idx == 0 { p.txt_ms } else { 0.0 };
                let sum_ms =
                    concat_ms + entry_ms + pre_ms + txt_step1 + p.blocks_ms + p.final_stage_ms + tail_ms;
                let unacc_ms = (wall_ms - sum_ms).max(0.0);
                let txt_tag = if step_idx == 0 {
                    format!("(+txt{:.1})", p.txt_ms)
                } else {
                    String::new()
                };
                let mut line = format!(
                    "[Denoise][perf] step {}/{} wall={:.1}ms concat={:.1} entry={:.1} pre=head{{lay{:.1}+emb{:.1}+mod{:.1}+fp{:.1}+glue{:.1}}}+up{:.1}+imgin{:.1}+asm{:.1}+rope{:.1}+scr{:.1}{txt_tag} blocks={:.1}ms(n={})=attn{:.1}+mat{:.1}+gemm{:.1}+other{:.1} dq_mat={}x{:.0}MiB=dq{:.1}+tr{:.1} final={:.1}=proj{:.1}+rb{:.1} tail={:.1}ms sum={:.1} unacc={:.1} fallback=gemm_bands{}+flash{} yield=sync{:.1}+sleep{:.1}ms(k={})",
                    step_idx + 1,
                    total_steps,
                    wall_ms,
                    concat_ms,
                    entry_ms,
                    p.head_lay_ms,
                    p.head_emb_ms,
                    p.head_mod_ms,
                    p.head_fp_ms,
                    p.head_glue_ms,
                    p.prelude_upload_ms,
                    p.img_in_ms,
                    p.assemble_ms,
                    p.rope_ms,
                    p.scratch_ms,
                    p.blocks_ms,
                    p.blocks,
                    p.attn_ms,
                    p.materialize_ms,
                    p.gemm_ms,
                    p.block_other_ms,
                    p.dq_mat_calls,
                    p.dq_mat_mib,
                    p.dq_dequant_ms,
                    p.dq_transpose_ms,
                    p.final_stage_ms,
                    p.proj_ms,
                    p.readback_ms,
                    tail_ms,
                    sum_ms,
                    unacc_ms,
                    p.gemm_fallback_bands,
                    p.flash_fallback_bands,
                    p.yield_sync_ms,
                    p.yield_sleep_ms,
                    p.yields,
                );
                if step_idx == 0 {
                    line.push_str(&format!(
                        " lazy{{txt={:.1}ms scratch={:.1}ms}} profile={}",
                        p.txt_ms,
                        p.scratch_ms,
                        env!("PROFILE"),
                    ));
                }
                // Prefix KV-cache activity (runtime.use_kv_cache): the
                // prefill step captures the prefix rows, decode steps refill
                // the staging heads. Host wall of the copy submits only.
                if p.kv_copies > 0 {
                    line.push_str(&format!(
                        " kv={}copies{}={:.1}ms",
                        if p.kv_decode_step { "decode " } else { "capture " },
                        p.kv_copies,
                        p.kv_ms
                    ));
                }
                hooks.emit(JobEvent::Log(line));
            }
            Ok(v)
        },
    )?;

    // Denoise→decode boundary: sync FIRST, release the DiT (drop_device),
    // verify_release, advance, then obtain the prefetched/resident decoder.
    let mut drop_dit = |hooks: &JobHooks| -> Result<(), JobError> {
        if hip {
            dit_model
                .drop_device()
                .map_err(|e| JobError::Other(e.to_string()))?;
        }
        sync_device_logged(hooks, "freeing DiT blocks and scratch");
        Ok(())
    };
    let mut resident_decoder = None;
    match rig.as_mut() {
        Some(r) if gpu_decode => {
            let dec_slot = Arc::clone(&r.vae_decoder);
            let mut inline = |hooks: &JobHooks| {
                crate::phase::inline_vae_decoder(&dec_slot, hooks, vae_path, vae_dec_gib)
            };
            r.boundary(hooks, "denoise release", &mut drop_dit, &mut inline)?;
            resident_decoder = drain(&r.vae_decoder);
        }
        Some(r) => {
            let mut no_obtain = |_hooks: &JobHooks| Ok(());
            r.boundary(hooks, "denoise release", &mut drop_dit, &mut no_obtain)?;
        }
        None => {
            (drop_dit)(hooks)?;
        }
    }

    // --- Decode phase -------------------------------------------------------
    hooks.emit(JobEvent::Phase(JobPhase::Decode));
    let (out_w, out_h, rgb) = match resident_decoder.as_ref() {
        Some(gpu) => {
            hooks.emit(JobEvent::Log(
                "[Stage 2] Running GPU-accelerated banded VAE decode (resident decoder)..."
                    .to_string(),
            ));
            pipeline.decode_target(&target_latents, Some(gpu))?
        }
        None => pipeline.decode_target(&target_latents, None)?,
    };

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
    drop(dit_file);

    hooks.emit(JobEvent::Phase(JobPhase::Save));
    let png = encode_rgb_png(&rgb, out_w, out_h)?;
    let output_sha = params.store.put_file(&png, "png")?;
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
            "Denoise output saved to store entry {output_sha}"
        ))),
    }
    hooks.emit(JobEvent::Output {
        sha: output_sha.clone(),
    });

    for preview in &previews {
        let bytes = encode_rgb_png(&preview.rgb, preview.width, preview.height)?;
        let sha = params.store.put_file(&bytes, "png")?;
        hooks.emit(JobEvent::Preview {
            step: preview.step,
            sha,
        });
    }
    if !previews.is_empty() {
        hooks.emit(JobEvent::Log(format!(
            "[Preview] Stored {} full decode preview(s) in {}",
            previews.len(),
            params.store.files_dir().display()
        )));
    }

    hooks.emit(JobEvent::Log(format!(
        "[Stage 2/2] Denoise execution completed in {:.2}s",
        t_stage2.elapsed().as_secs_f32()
    )));

    if !params.store.file_exists(&output_sha) {
        return Err(JobError::Other(format!(
            "Stage 2 completed but output image is missing from the store ({output_sha})"
        )));
    }

    let shown = params
        .output
        .as_ref()
        .map(|path| path.display().to_string())
        .unwrap_or_else(|| format!("store entry {output_sha}"));
    hooks.emit(JobEvent::Log(format!(
        "[All] Full end-to-end generation completed in {:.2}s: {shown}",
        t_all.elapsed().as_secs_f32()
    )));

    hooks.emit(JobEvent::Phase(JobPhase::Done));
    Ok(output_sha)
}

#[cfg(test)]
mod tests {
    use super::*;

    /// The `[Handoff]` bucket line carries the stage name, its own
    /// wall (`ms=`) and the running total since the encode
    /// (`total_since_encode_ms=`), and the bucket never exceeds the total.
    #[test]
    fn handoff_bucket_line_format() {
        let events: std::sync::Arc<std::sync::Mutex<Vec<String>>> =
            std::sync::Arc::new(std::sync::Mutex::new(Vec::new()));
        let sink = std::sync::Arc::clone(&events);
        let hooks = JobHooks::new(Arc::new(move |event| {
            if let JobEvent::Log(line) = event {
                sink.lock().expect("event sink").push(line.clone());
            }
        }));

        let t0 = std::time::Instant::now();
        std::thread::sleep(std::time::Duration::from_millis(5));
        let t_bucket = std::time::Instant::now();
        emit_handoff_bucket(&hooks, "prep", t_bucket, t0);

        let lines = events.lock().expect("event sink").clone();
        assert_eq!(lines.len(), 1, "exactly one log line");
        let line = &lines[0];
        assert!(
            line.starts_with("[Handoff] stage=prep ms="),
            "line shape: {line}"
        );
        let ms: f64 = line
            .split("ms=")
            .nth(1)
            .and_then(|rest| rest.split(' ').next())
            .and_then(|v| v.parse().ok())
            .expect("bucket ms value");
        let total: f64 = line
            .split("total_since_encode_ms=")
            .nth(1)
            .and_then(|v| v.parse().ok())
            .expect("total ms value");
        assert!(
            (0.0..=total + 1e-3).contains(&ms),
            "bucket wall {ms} must not exceed the total {total}"
        );
    }
}
