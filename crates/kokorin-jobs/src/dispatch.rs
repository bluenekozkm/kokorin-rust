//! End-to-end job dispatcher: routes empty-refs jobs through the staged
//! text-to-image path and 1..=10-ref jobs through the edit route.
//!
//! The dispatcher OWNS the route's [`PhaseRig`] (the [`PhaseChain`] +
//! [`PrefetchEngine`] + handoff slots) and passes it through the embed phase
//! into stage 2 — the jobs stop loading their own models; the phases hand
//! them over through the rig's slots. Nothing stays resident between jobs:
//! every job walks its own chain.

use std::sync::Arc;

use kokorin_config::Config;

use crate::denoise::run_denoise_job_with;
use crate::edit::run_edit_job;
use crate::embed::{cache_key_for, run_embed_phase, EmbedBoundary};
use crate::error::JobError;
use crate::events::{JobEvent, JobHooks, JobPhase};
use crate::media::load_reference_images;
use crate::params::GenerationJobParams;
use crate::phase::inline_dit;
use crate::phase::{t2i_plan, DitPhaseSpec, Footprints, PhaseRig};

/// Default location of the runtime data directory (embed cache,
/// job history). The CLI's `--output-dir` default mirrors this value.
pub const DEFAULT_DATA_DIR: &str = "kokorin/data";

/// Full two-stage pipeline executed sequentially: Stage 1 (embed) then Stage 2
/// (denoise), wired as the t2i chain `embed → denoise → decode`.
///
/// With 1..=10 references present, the job is routed through [`run_edit_job`],
/// which walks the edit chain (embed → ref-encode on the gpu-banded knob →
/// denoise → decode) with VAE-encoded reference latents prepended to the
/// target latents. Without references the staged
/// text-to-image path runs the phases above.
///
/// The embed→denoise hop never fits a 16 GiB card (~10.7 + ~8.24 GiB), so
/// the DiT upload job runs synchronously at that boundary: the engine
/// preflight refuses the submit and the boundary helper runs it inline after
/// the free — the "[Model Swap]" transition.
pub fn run_generation_job(
    params: &GenerationJobParams,
    config: &Config,
    hooks: &JobHooks,
) -> Result<(), JobError> {
    if !params.refs.is_empty() {
        run_edit_job(&params.to_edit_params(), config, hooks)?;
        return Ok(());
    }

    let t_all = std::time::Instant::now();
    let store = &params.store;
    let max_entries = config.server.embed_cache_max_entries as usize;

    let embed_params = params.to_embed_params();

    // The plan is built from the cache state BEFORE any model moves: a full
    // embed-cache hit drops the embed phase entirely (the chain starts at
    // denoise) and never loads the encoder.
    let ref_images = load_reference_images(&params.refs)?;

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

    let derived_key = cache_key_for(&params.prompt, config, &ref_images)?;
    let neg_key = if do_true_cfg {
        Some(crate::embed::neg_cache_key_for(
            negative_prompt.unwrap(),
            config,
            &ref_images,
        )?)
    } else {
        None
    };
    let pos_cached = store.embed_contains(&derived_key)?;
    let neg_cached = match &neg_key {
        Some(k) => store.embed_contains(k)?,
        None => true,
    };
    let embed_cached = pos_cached && neg_cached;

    let yield_every = params
        .yield_every
        .unwrap_or_else(|| config.runtime.yield_every.max(0) as u32);
    let hip = config.runtime.backend == kokorin_config::Backend::Hip;

    // The rig exists on HIP for BOTH cache states: a cache hit starts the
    // chain at `denoise` (the DiT loads inline at the phase start), a miss
    // at `embed`. The footprints are derived ONCE per job — and only open
    // the LM/mmproj files when the plan actually has an embed phase.
    let footprints = if hip {
        Some(Footprints::derive(config, !embed_cached)?)
    } else {
        None
    };
    let mut rig: Option<PhaseRig> = match (&footprints, hip) {
        (Some(f), true) => Some(PhaseRig::new(t2i_plan(f, embed_cached), config)),
        _ => None,
    };

    hooks.emit(JobEvent::Phase(JobPhase::Embed));
    hooks.emit(JobEvent::Log(
        "[Stage 1/2] Encoding prompt and reference images...".to_string(),
    ));
    let t_stage1 = std::time::Instant::now();

    let cache_key = if embed_cached {
        hooks.emit(JobEvent::Log(format!(
            "[Stage 1/2] Embedding served from cache: {derived_key}"
        )));
        derived_key
    } else if hip {
        let footprints = footprints.as_ref().expect("HIP footprints derived above");
        let r = rig.as_mut().expect("HIP rig built above");
        let dit_slot = Arc::clone(&r.dit);
        let dit_spec = DitPhaseSpec::from_config(config, yield_every, footprints);
        let dit_spec_inline = dit_spec.clone();
        let boundary = EmbedBoundary {
            label: "stage 1 → stage 2 model swap",
            log_model_swap: true,
            submit_next: Box::new(move |rig, hooks| {
                // The embed→denoise hop cannot fit: the submit's preflight
                // refuses and logs; the boundary then loads the DiT inline.
                crate::phase::submit_dit(rig, hooks, &dit_spec)?;
                Ok(())
            }),
            inline_next: Box::new(move |hooks| inline_dit(&dit_slot, hooks, &dit_spec_inline)),
        };
        let target_area = {
            let res = config.runtime.output_resolution as u32;
            (res * res).max(1)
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
        )?
    } else {
        // CPU backend: no VRAM ledger; the CPU embed path also fills the
        // cache (stage 2 consumes it below).
        crate::embed::run_embed_job(&embed_params, config, hooks)?
    };

    hooks.emit(JobEvent::Log(format!(
        "[Stage 1/2] Text encoder execution completed in {:.2}s",
        t_stage1.elapsed().as_secs_f32()
    )));
    hooks.emit(JobEvent::Phase(JobPhase::Done));

    // The embedding identity travels with the job; stage 2 never has to guess
    // which cached prompt this image belongs to.
    hooks.emit(JobEvent::CacheKey {
        key: cache_key.clone(),
    });
    let denoise_params = params.to_denoise_params(cache_key, neg_key);

    hooks.emit(JobEvent::Log(
        "[Stage 2/2] Running denoise and VAE decode...".to_string(),
    ));
    let t_stage2 = std::time::Instant::now();
    let output_sha = run_denoise_job_with(
        &denoise_params,
        config,
        hooks,
        &mut rig,
        !embed_cached,
        footprints.as_ref(),
    )?;
    hooks.emit(JobEvent::Log(format!(
        "[Stage 2/2] Denoise execution completed in {:.2}s",
        t_stage2.elapsed().as_secs_f32()
    )));

    if !store.file_exists(&output_sha) {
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
    Ok(())
}
