//! Shared job execution core for Kokorin.
//!
//! One execution path for the `embed`, `denoise` and end-to-end `all` stages,
//! consumed by the CLI and the HTTP server. The jobs are
//! library functions that take plain parameter structs plus [`JobHooks`] — an
//! event sink plus a cooperative [`CancelToken`] — so no clap type crosses this
//! boundary and every front-end observes the same progress stream.
//!
//! Execution model: every route walks a `kokorin-mem` `PhaseChain` —
//! `embed → ref-encode? → denoise → decode` — through [`phase::PhaseRig`]
//! (chain + background prefetch engine + typed handoff slots, see
//! [`slots`] and [`phase`]):
//! - [`run_embed_job`]: Stage 1 — encodes text prompt + optional reference
//!   images into `EmbedCache` on disk and returns the cache key.
//! - [`run_denoise_job`]: Stage 2 — loads a cached embedding, runs the
//!   iterative flow-matching denoise loop, performs banded fp32 VAE decode and
//!   saves the output PNG.
//! - [`run_edit_job`]: the multi-ref (1..=10) end-to-end route walking the
//!   phase chain (embed → ref-encode on the gpu-banded knob → denoise →
//!   decode), the models handed over phase by phase through the rig's slots.
//! - [`run_generation_job`]: dispatcher over [`GenerationJobParams`] — empty
//!   refs takes the staged text-to-image route, 1..=10 refs the edit route.
//!
//! Events: every human-readable line travels as [`JobEvent::Log`]; the
//! structural variants ([`JobEvent::Phase`], [`JobEvent::Step`],
//! [`JobEvent::Preview`], [`JobEvent::Seed`], [`JobEvent::CacheKey`]) carry
//! machine-readable progress alongside. [`JobHooks::stdout`] prints each
//! [`JobEvent::Log`] line to stdout exactly as the CLI emits it.

pub mod bench;
pub mod denoise;
pub mod diag;
pub mod dispatch;
pub mod dit_setup;
pub mod edit;
pub mod embed;
pub mod error;
pub mod events;
pub mod gap;
pub mod media;
pub mod params;
pub mod perf;
pub mod phase;
pub mod slots;
pub mod step;
pub mod t2i;

pub use bench::{run_bench, BenchParams, BenchReport, RunRecord, StageRecord};
pub use denoise::{run_denoise_job, select_embed_key};
pub use dispatch::{run_generation_job, DEFAULT_DATA_DIR};
pub use edit::run_edit_job;
pub use embed::run_embed_job;
pub use error::JobError;
pub use events::{JobEvent, JobHooks, JobPhase};
pub use media::{
    compute_multimodal_embed, encode_rgb_png, flatten_rgba, load_reference_images,
    resolve_cache_path, save_image, save_rgb_image, store_preview_frame,
    tokenize_multimodal_prompt, tokenize_prompt, MAX_REF_SIDE,
};
pub use params::{DenoiseJobParams, EditJobParams, EmbedJobParams, GenerationJobParams};
