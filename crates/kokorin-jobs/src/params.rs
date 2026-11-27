//! Plain-parameter job descriptions.
//!
//! These structs are the whole input surface of the job core: no clap types
//! cross this boundary, the front-ends (CLI, HTTP server) map
//! their own argument types onto them. Jobs also take an already-loaded
//! `&Config` — the config *path* is a front-end concern, not a job param.
//!
//! Every job carries a shared [`Store`]: one runtime data root holding the
//! SQLite metadata (embed cache entries, job history, job↔file references)
//! and the content-addressed blob directory. All binary data a job produces
//! (output PNG, previews) goes into the store; `output` is the optional
//! front-end-visible copy path, not the canonical artifact location.

use std::path::PathBuf;
use std::sync::Arc;

use kokorin_store::Store;

/// Stage 1 inputs: encode `prompt` plus optional reference images into the
/// store-backed embed cache.
#[derive(Clone, Debug)]
pub struct EmbedJobParams {
    pub prompt: String,
    pub negative_prompt: Option<String>,
    /// Reference image paths; empty means text-to-image.
    pub refs: Vec<PathBuf>,
    pub store: Arc<Store>,
}

/// Stage 2 inputs: denoise one cached embedding into an output PNG.
#[derive(Clone, Debug)]
pub struct DenoiseJobParams {
    pub store: Arc<Store>,
    /// Exact key printed by the embed stage; wins over `prompt`.
    pub cache_key: Option<String>,
    /// Exact key of the negative prompt embedding in the cache.
    pub negative_cache_key: Option<String>,
    /// Prompt that was encoded in the embed stage (text-to-image caches).
    pub prompt: Option<String>,
    /// Negative prompt for CFG.
    pub negative_prompt: Option<String>,
    /// Guidance scale (> 1.0 enables CFG).
    pub true_cfg_scale: Option<f32>,
    pub steps: u32,
    /// `None` falls back to `runtime.seed`, then to a generated random seed.
    pub seed: Option<u64>,
    pub height: u32,
    pub width: u32,
    /// Optional copy path for the output PNG (CLI `--output`). The canonical
    /// artifact is the content-addressed store entry.
    pub output: Option<PathBuf>,
    /// `None` falls back to `runtime.preview_every`.
    pub preview_every: Option<u32>,
    /// `None` falls back to `runtime.yield_every`.
    pub yield_every: Option<u32>,
}

/// Multi-reference (1..=10) end-to-end inputs through
/// `EditPipeline::generate_edit` with full reference conditioning.
#[derive(Clone, Debug)]
pub struct EditJobParams {
    pub prompt: String,
    /// Negative prompt for CFG. The edit route encodes it alongside the
    /// references (same ref images, ref-SHA-keyed cache entry) and runs the
    /// uncond pass per step when `true_cfg_scale > 1.0`. `None` falls back to
    /// `runtime.negative_prompt`; a blank value resolves to none and takes no
    /// fallback, so CFG > 1.0 without a negative prompt fails loud.
    pub negative_prompt: Option<String>,
    /// Guidance scale (> 1.0 enables CFG on this route too; requires a
    /// non-empty negative prompt).
    pub true_cfg_scale: Option<f32>,
    /// Reference image paths, order-sensitive, 1..=10.
    pub refs: Vec<PathBuf>,
    pub steps: u32,
    /// `None` falls back to `runtime.seed`, then to a generated random seed.
    pub seed: Option<u64>,
    pub height: u32,
    pub width: u32,
    /// Optional copy path for the output PNG.
    pub output: Option<PathBuf>,
    /// `None` falls back to `runtime.preview_every`.
    pub preview_every: Option<u32>,
    /// `None` falls back to `runtime.yield_every`.
    pub yield_every: Option<u32>,
    pub store: Arc<Store>,
}

/// Unified end-to-end inputs for [`crate::run_generation_job`]. Empty `refs`
/// routes to the staged text-to-image path, 1..=10 refs to the edit route.
#[derive(Clone, Debug)]
pub struct GenerationJobParams {
    pub prompt: String,
    pub negative_prompt: Option<String>,
    pub true_cfg_scale: Option<f32>,
    /// Reference image paths; empty means staged text-to-image.
    pub refs: Vec<PathBuf>,
    pub steps: u32,
    /// `None` falls back to `runtime.seed`, then to a generated random seed.
    pub seed: Option<u64>,
    pub height: u32,
    pub width: u32,
    /// Optional copy path for the output PNG.
    pub output: Option<PathBuf>,
    /// `None` falls back to `runtime.preview_every`.
    pub preview_every: Option<u32>,
    /// `None` falls back to `runtime.yield_every`.
    pub yield_every: Option<u32>,
    pub store: Arc<Store>,
}

impl GenerationJobParams {
    /// Stage-1 view of this job: same prompt, refs and store.
    pub fn to_embed_params(&self) -> EmbedJobParams {
        EmbedJobParams {
            prompt: self.prompt.clone(),
            negative_prompt: self.negative_prompt.clone(),
            refs: self.refs.clone(),
            store: Arc::clone(&self.store),
        }
    }

    /// Stage-2 view of this job: denoise exactly the embedding stage 1
    /// produced (the cache key travels with the job; stage 2 never guesses).
    pub fn to_denoise_params(
        &self,
        cache_key: String,
        negative_cache_key: Option<String>,
    ) -> DenoiseJobParams {
        DenoiseJobParams {
            store: Arc::clone(&self.store),
            cache_key: Some(cache_key),
            negative_cache_key,
            prompt: None,
            negative_prompt: self.negative_prompt.clone(),
            true_cfg_scale: self.true_cfg_scale,
            steps: self.steps,
            seed: self.seed,
            height: self.height,
            width: self.width,
            output: self.output.clone(),
            preview_every: self.preview_every,
            yield_every: self.yield_every,
        }
    }

    /// Edit-route view of this job (same generation settings).
    pub fn to_edit_params(&self) -> EditJobParams {
        EditJobParams {
            prompt: self.prompt.clone(),
            negative_prompt: self.negative_prompt.clone(),
            true_cfg_scale: self.true_cfg_scale,
            refs: self.refs.clone(),
            steps: self.steps,
            seed: self.seed,
            height: self.height,
            width: self.width,
            output: self.output.clone(),
            preview_every: self.preview_every,
            yield_every: self.yield_every,
            store: Arc::clone(&self.store),
        }
    }
}
