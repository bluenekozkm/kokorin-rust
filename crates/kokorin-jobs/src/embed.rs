//! Stage 1 job: encode prompt + optional reference images into the embed
//! cache — the embed PHASE of the phase chain (`[embed: tower+LM resident
//! TOGETHER]`).

use std::path::Path;

use kokorin_config::Config;
use kokorin_encoder::{GgufTokenizerInfo, Qwen3VlLmModel};
use kokorin_gguf::GgufFile;
use kokorin_pipeline::cache::compute_cache_key;
use kokorin_store::Store;

use crate::error::JobError;
use crate::events::{JobEvent, JobHooks, JobPhase};
use crate::media::{compute_multimodal_embed, load_reference_images, tokenize_prompt};
use crate::params::EmbedJobParams;
use crate::phase::PhaseRig;
use crate::slots::EmbedLoadJob;

/// Submit hook of the embed boundary: offered the rig right after the
/// phase's load verified.
pub(crate) type SubmitNextFn<'a> =
    Box<dyn FnOnce(&mut PhaseRig, &JobHooks) -> Result<(), JobError> + 'a>;
/// Inline load hook of the embed boundary: obtains the NEXT phase's models
/// (slots only; the rig is not borrowed).
pub(crate) type InlineNextFn<'a> = Box<dyn FnMut(&JobHooks) -> Result<(), JobError> + 'a>;

/// The boundary hand-off of the embed phase: what to submit once the phase's
/// load verified (overlapping this phase's compute), what to load inline at
/// the boundary when nothing was submitted, and how the boundary is logged.
pub(crate) struct EmbedBoundary<'a> {
    /// `sync_device_logged` label of the release.
    pub label: &'a str,
    /// Emit the `[Model Swap]` line (with the boundary wall
    /// clock) after the transition — the t2i stage-1→stage-2 swap.
    pub log_model_swap: bool,
    /// Submit the NEXT phase's upload right after the load verified.
    pub submit_next: SubmitNextFn<'a>,
    /// Inline load of the NEXT phase's models (slots only).
    pub inline_next: InlineNextFn<'a>,
}

/// Runs the embed phase end to end: cache check happened in the caller (it
/// decides the chain plan), so this function assumes a MISS and
/// `rig`'s current phase is `embed`.
///
/// Flow: concurrent tower+LM load ([`EmbedLoadJob`], both joined) →
/// `verify_loaded` + watermark → submit the next phase's job (overlaps this
/// phase's compute) → tower forwards + LM forward → cache insert/save →
/// ONE boundary releasing BOTH models together, then obtaining the next
/// phase (engine drain or inline) — or, when the plan ends here (standalone
/// embed), the final teardown.
#[allow(clippy::too_many_arguments)]
pub(crate) fn run_embed_phase(
    prompt: &str,
    negative_prompt: Option<&str>,
    ref_images: &[kokorin_pipeline::edit::ReferenceImage],
    target_area: u32,
    config: &Config,
    yield_every: u32,
    hooks: &JobHooks,
    store: &Store,
    max_entries: usize,
    rig: &mut PhaseRig,
    boundary: EmbedBoundary<'_>,
) -> Result<String, JobError> {
    debug_assert_eq!(rig.phase_name(), "embed", "embed phase out of order");

    let hip = config.runtime.backend == kokorin_config::Backend::Hip;
    let lm_path = Path::new(&config.models.text_encoder.lm);
    let has_refs = !ref_images.is_empty();
    let mmproj_path = Path::new(&config.models.text_encoder.mmproj);

    hooks.emit(JobEvent::Log(format!(
        "[Stage 1] Loading text encoder LM from {}...",
        lm_path.display()
    )));
    let t_load = std::time::Instant::now();
    let lm_file = GgufFile::open(lm_path)?;
    let mmproj_file = if has_refs {
        Some(GgufFile::open(mmproj_path)?)
    } else {
        None
    };

    // CONCURRENT load: the LM's resident-Q8
    // upload and the tower's host fold + upload run on two threads inside
    // the job; both are joined before the compute starts.
    let job = EmbedLoadJob {
        backend: config.runtime.backend,
        vision_backend: config.runtime.vision_backend,
        yield_every,
    };
    let mut loaded = job.run(hooks, &lm_file, mmproj_file.as_ref())?;
    let lm_blocks = loaded.lm.blocks.len();
    hooks.emit(JobEvent::Log(format!(
        "[Stage 1] Text encoder LM loaded in {:.2}s ({} blocks)",
        t_load.elapsed().as_secs_f32(),
        lm_blocks
    )));
    if let Some(ref tower) = loaded.tower.gpu {
        hooks.emit(JobEvent::Log(format!(
            "[Stage 1] Vision tower (gpu) loaded in {:.2}s ({:.2} GiB VRAM)",
            t_load.elapsed().as_secs_f32(),
            tower.vram_bytes() as f64 / (1024.0 * 1024.0 * 1024.0)
        )));
    } else if loaded.tower.cpu.is_some() {
        hooks.emit(JobEvent::Log(format!(
            "[Stage 1] Vision tower (cpu) loaded in {:.2}s",
            t_load.elapsed().as_secs_f32()
        )));
    }

    // The embed phase's load landed: ledger guard + watermark, THEN the next
    // phase's upload is offered to the engine so it overlaps this compute.
    rig.phase_loaded(hooks)?;
    (boundary.submit_next)(rig, hooks)?;

    // Compute (models stay resident TOGETHER through the whole phase).
    let cache_key = cache_key_for(prompt, config, ref_images)?;
    if !store.embed_contains(&cache_key)? {
        let encoder_output = if has_refs {
            compute_multimodal_embed(
                &mut loaded.lm,
                &mut loaded.tower,
                prompt,
                ref_images,
                target_area,
                config.runtime.backend,
                hooks,
            )?
        } else {
            run_text_only_embed(&mut loaded.lm, prompt, config.runtime.backend, hooks)?
        };
        store.embed_put(&cache_key, &serde_json::to_vec(&encoder_output)?)?;
    }

    if let Some(neg_p) = negative_prompt.filter(|s| !s.trim().is_empty()) {
        let neg_key = neg_cache_key_for(neg_p, config, ref_images)?;
        if !store.embed_contains(&neg_key)? {
            let neg_encoder_output = if has_refs {
                compute_multimodal_embed(
                    &mut loaded.lm,
                    &mut loaded.tower,
                    neg_p,
                    ref_images,
                    target_area,
                    config.runtime.backend,
                    hooks,
                )?
            } else {
                run_text_only_embed(&mut loaded.lm, neg_p, config.runtime.backend, hooks)?
            };
            store.embed_put(&neg_key, &serde_json::to_vec(&neg_encoder_output)?)?;
            hooks.emit(JobEvent::Log(format!(
                "Embed cache negative key: {neg_key}"
            )));
        }
    }

    store.embed_prune(max_entries)?;
    hooks.emit(JobEvent::Log(format!(
        "Embed cache stored in {} ({} entries)",
        store.db_path().display(),
        store.embed_count()?
    )));
    hooks.emit(JobEvent::Log(format!("Embed cache key: {cache_key}")));

    // ONE embed boundary: sync FIRST, then the per-component
    // drop_device release, verify_release, advance + obtain the next phase.
    let mut drop_embed = |hooks: &JobHooks| -> Result<(), JobError> {
        if let Some(mut tower) = loaded.tower.gpu.take() {
            let tower_gib = tower.vram_bytes() as f64 / (1024.0 * 1024.0 * 1024.0);
            tower.drop_device()?;
            hooks.emit(JobEvent::Log(format!(
                "[Stage 1] Vision tower VRAM released ({tower_gib:.2} GiB)"
            )));
        }
        drop(loaded.tower.cpu.take());
        if hip {
            loaded
                .lm
                .drop_device()
                .map_err(|e| JobError::Other(e.to_string()))?;
        }
        Ok(())
    };

    let started = std::time::Instant::now();
    if rig.has_next() {
        let mut inline_next = boundary.inline_next;
        rig.boundary(hooks, boundary.label, &mut drop_embed, &mut inline_next)?;
        if boundary.log_model_swap {
            hooks.emit(JobEvent::Log(format!(
                "[Model Swap] Model transition and GPU device synchronization took {:.4}s",
                started.elapsed().as_secs_f32()
            )));
        }
    } else {
        // Standalone embed: the plan ends here — final teardown, no advance.
        rig.finish(hooks, boundary.label, &mut drop_embed)?;
    }
    Ok(cache_key)
}

/// Cache-key convention: the key mixes in `runtime.output_resolution` — the
/// reference-resize geometry this stage encodes. The embedding depends on
/// the prompt, the reference pixels and that resize resolution — never on
/// the output height/width, so one cached prompt stays valid at every output
/// size.
pub(crate) fn cache_key_for(
    prompt: &str,
    config: &Config,
    ref_images: &[kokorin_pipeline::edit::ReferenceImage],
) -> Result<String, JobError> {
    let output_resolution = config.runtime.output_resolution as u32;
    let ref_shas: Vec<&str> = ref_images.iter().map(|r| r.sha256.as_str()).collect();
    Ok(if ref_shas.is_empty() {
        compute_cache_key(prompt, output_resolution, &["none"], false)
    } else {
        compute_cache_key(prompt, output_resolution, &ref_shas, false)
    })
}

pub(crate) fn neg_cache_key_for(
    negative_prompt: &str,
    config: &Config,
    ref_images: &[kokorin_pipeline::edit::ReferenceImage],
) -> Result<String, JobError> {
    let output_resolution = config.runtime.output_resolution as u32;
    let ref_shas: Vec<&str> = ref_images.iter().map(|r| r.sha256.as_str()).collect();
    Ok(if ref_shas.is_empty() {
        compute_cache_key(negative_prompt, output_resolution, &["none"], true)
    } else {
        compute_cache_key(negative_prompt, output_resolution, &ref_shas, true)
    })
}

/// Text-only embed compute: tokenize + LM forward (GPU retains device state;
/// the phase boundary releases it).
fn run_text_only_embed(
    lm: &mut Qwen3VlLmModel<'_>,
    prompt: &str,
    backend: kokorin_config::Backend,
    hooks: &JobHooks,
) -> Result<kokorin_encoder::EncoderOutput, JobError> {
    let lm_file = lm.file.ok_or_else(|| {
        JobError::Other("text-only embed: the LM model has no bound GGUF file".to_string())
    })?;
    let tokenizer_info = match GgufTokenizerInfo::from_gguf_meta(lm_file.meta()) {
        Ok(info) => Some(info),
        Err(e) => {
            hooks.emit(JobEvent::Log(format!(
                "[Stage 1] Warning: tokenizer metadata unreadable in the LM GGUF: {e}; \
                 the prompt tokenizes to a single dummy token, so the image \
                 would not follow the prompt"
            )));
            None
        }
    };
    let vocab_size = lm_file
        .tensor("token_embd.weight")
        .map(|t| t.info.n_rows() as usize)
        .unwrap_or(32000);

    let token_ids = tokenize_prompt(tokenizer_info.as_ref(), prompt, 0, vocab_size)?;
    let t_forward = std::time::Instant::now();
    hooks.emit(JobEvent::Log(format!(
        "[TextEncoder] Text-only LM forward started ({} tokens)...",
        token_ids.len()
    )));
    let mut out = if backend == kokorin_config::Backend::Hip {
        // retain_device: the embed boundary releases the resident set.
        lm.forward_gpu_with_retention(&token_ids, None, None, None, true, true, None)?
    } else {
        lm.forward(&token_ids, None)?
    };
    hooks.emit(JobEvent::Log(format!(
        "[Stage 1] Text-only LM forward finished in {:.2}s ({} tokens)",
        t_forward.elapsed().as_secs_f32(),
        token_ids.len()
    )));

    if tokenizer_info
        .as_ref()
        .is_some_and(|info| info.vocab.len() >= 1000)
        && out.seq_len > kokorin_encoder::SYSTEM_PROMPT_DROP_TOKENS
    {
        out.drop_tokens(kokorin_encoder::SYSTEM_PROMPT_DROP_TOKENS)
            .map_err(|e| JobError::Other(e.to_string()))?;
    }
    Ok(out)
}

/// Stage 1 job (standalone `embed` subcommand): encodes the text prompt and
/// optional reference images into the store-backed embed cache.
///
/// Returns the cache key of the entry it produced (or found), so stage 2 can
/// denoise exactly that embedding instead of guessing.
///
/// On the HIP backend this runs through a single-phase [`PhaseRig`] (the
/// chain's load/verify/teardown discipline without a next phase); the
/// end-to-end route passes its own rig in via
/// [`crate::dispatch::run_generation_job`] and continues the chain at
/// `denoise`.
pub fn run_embed_job(
    params: &EmbedJobParams,
    config: &Config,
    hooks: &JobHooks,
) -> Result<String, JobError> {
    hooks.emit(JobEvent::Phase(JobPhase::Embed));

    let lm_path = Path::new(&config.models.text_encoder.lm);
    if !lm_path.exists() {
        return Err(JobError::ModelNotFound {
            component: "text_encoder.lm",
            path: lm_path.to_path_buf(),
        });
    }

    let has_refs = !params.refs.is_empty();
    if has_refs {
        let mmproj_path = Path::new(&config.models.text_encoder.mmproj);
        if !mmproj_path.exists() {
            return Err(JobError::ModelNotFound {
                component: "text_encoder.mmproj",
                path: mmproj_path.to_path_buf(),
            });
        }
    }

    let ref_images = load_reference_images(&params.refs)?;
    if ref_images.len() > 1 {
        hooks.emit(JobEvent::Log(format!(
            "[Stage 1] Encoding prompt with {} reference images...",
            ref_images.len()
        )));
    }
    let max_entries = config.server.embed_cache_max_entries as usize;

    let cache_key = cache_key_for(&params.prompt, config, &ref_images)?;
    if params.store.embed_contains(&cache_key)? {
        hooks.emit(JobEvent::Log(format!(
            "Embedding is already cached at key: {cache_key}"
        )));
        hooks.emit(JobEvent::Phase(JobPhase::Done));
        return Ok(cache_key);
    }

    let target_area = {
        let output_resolution = config.runtime.output_resolution as u32;
        (output_resolution * output_resolution).max(1)
    };

    // Single-phase rig on HIP: embed only (nothing to prefetch, nothing to
    // obtain); the phase ends with the standard teardown. Non-HIP backends
    // have no VRAM ledger.
    let mut rig = if config.runtime.backend == kokorin_config::Backend::Hip {
        let plan = vec![kokorin_mem::PhaseSpec {
            name: "embed",
            needs_gib: crate::phase::embed_needs_gib(config, has_refs)?,
            next_prefetch_gib: 0.0,
        }];
        Some(PhaseRig::new(plan, config))
    } else {
        None
    };

    let boundary = EmbedBoundary {
        label: "encoder teardown",
        log_model_swap: false,
        submit_next: Box::new(|_rig, _hooks| Ok(())),
        inline_next: Box::new(|_hooks| Ok(())),
    };

    let key = match rig.as_mut() {
        Some(rig) => run_embed_phase(
            &params.prompt,
            params.negative_prompt.as_deref(),
            &ref_images,
            target_area,
            config,
            config.runtime.yield_every.max(0) as u32,
            hooks,
            &params.store,
            max_entries,
            rig,
            boundary,
        ),
        None => {
            // CPU backend: no chain, plain load → compute → host drop.
            run_embed_phase_cpu(
                &params.prompt,
                params.negative_prompt.as_deref(),
                &ref_images,
                target_area,
                config,
                hooks,
                &params.store,
                max_entries,
            )
        }
    }?;

    hooks.emit(JobEvent::Phase(JobPhase::Done));
    Ok(key)
}

/// CPU-backend embed phase: same cache + compute contract without the VRAM
/// ledger (the models live on the host; the device has nothing to release).
#[allow(clippy::too_many_arguments)]
pub(crate) fn run_embed_phase_cpu(
    prompt: &str,
    negative_prompt: Option<&str>,
    ref_images: &[kokorin_pipeline::edit::ReferenceImage],
    target_area: u32,
    config: &Config,
    hooks: &JobHooks,
    store: &Store,
    max_entries: usize,
) -> Result<String, JobError> {
    let lm_path = Path::new(&config.models.text_encoder.lm);
    let has_refs = !ref_images.is_empty();
    let mmproj_path = Path::new(&config.models.text_encoder.mmproj);

    hooks.emit(JobEvent::Log(format!(
        "[Stage 1] Loading text encoder LM from {}...",
        lm_path.display()
    )));
    let t_load = std::time::Instant::now();
    let lm_file = GgufFile::open(lm_path)?;
    let mmproj_file = if has_refs {
        Some(GgufFile::open(mmproj_path)?)
    } else {
        None
    };
    let job = EmbedLoadJob {
        backend: config.runtime.backend,
        vision_backend: config.runtime.vision_backend,
        yield_every: config.runtime.yield_every.max(0) as u32,
    };
    let mut loaded = job.run(hooks, &lm_file, mmproj_file.as_ref())?;
    hooks.emit(JobEvent::Log(format!(
        "[Stage 1] Text encoder LM loaded in {:.2}s ({} blocks)",
        t_load.elapsed().as_secs_f32(),
        loaded.lm.blocks.len()
    )));

    let cache_key = cache_key_for(prompt, config, ref_images)?;
    if !store.embed_contains(&cache_key)? {
        let encoder_output = if has_refs {
            compute_multimodal_embed(
                &mut loaded.lm,
                &mut loaded.tower,
                prompt,
                ref_images,
                target_area,
                config.runtime.backend,
                hooks,
            )?
        } else {
            run_text_only_embed(&mut loaded.lm, prompt, config.runtime.backend, hooks)?
        };
        store.embed_put(&cache_key, &serde_json::to_vec(&encoder_output)?)?;
    }

    if let Some(neg_p) = negative_prompt.filter(|s| !s.trim().is_empty()) {
        let neg_key = neg_cache_key_for(neg_p, config, ref_images)?;
        if !store.embed_contains(&neg_key)? {
            let neg_encoder_output = if has_refs {
                compute_multimodal_embed(
                    &mut loaded.lm,
                    &mut loaded.tower,
                    neg_p,
                    ref_images,
                    target_area,
                    config.runtime.backend,
                    hooks,
                )?
            } else {
                run_text_only_embed(&mut loaded.lm, neg_p, config.runtime.backend, hooks)?
            };
            store.embed_put(&neg_key, &serde_json::to_vec(&neg_encoder_output)?)?;
            hooks.emit(JobEvent::Log(format!(
                "Embed cache negative key: {neg_key}"
            )));
        }
    }

    store.embed_prune(max_entries)?;
    hooks.emit(JobEvent::Log(format!(
        "Embed cache stored in {} ({} entries)",
        store.db_path().display(),
        store.embed_count()?
    )));
    hooks.emit(JobEvent::Log(format!("Embed cache key: {cache_key}")));

    // Host-side teardown (no device state on the CPU backend); the sync is
    // kept so the teardown wall clock stays visible in the log.
    drop(loaded);
    drop(mmproj_file);
    drop(lm_file);
    crate::diag::sync_device_logged(hooks, "encoder teardown");
    Ok(cache_key)
}
