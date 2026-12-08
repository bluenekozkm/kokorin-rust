//! End-to-end pipeline runtime for Qwen-Image-2.1.
//!
//! Features:
//! - `FlowMatchEulerDiscreteScheduler` with dynamic-shift exponential schedule.
//! - `EmbedCache` with SHA-256 multi-ref digest hashing and LRU eviction.
//! - Cooperative `CancelToken`.
//! - `DenoiseLoop` runner with ring-safe yield scheduling and preview cadence.

pub mod cache;
pub mod cancel;
pub mod denoise;
pub mod edit;
pub mod error;
pub mod preview;
pub mod scheduler;
pub mod t2i;

pub use cache::{
    combined_ref_sha, compute_cache_key, embed_key_neg, embed_key_pos, EmbedCache, CACHE_VERSION,
    DEFAULT_MAX_ENTRIES,
};
pub use cancel::CancelToken;
pub use denoise::{should_preview, DenoiseConfig, DenoiseLoop};
pub use edit::{
    calculate_dimensions, resize_lanczos_rgb, EditConfig, EditOutput, EditPipeline,
    EditProgressCallback, ReferenceImage, MAX_REFS,
};
pub use error::PipelineError;
pub use preview::{preview_frame, PreviewFrame};
pub use scheduler::{FlowMatchEulerDiscreteScheduler, SchedulerConfig};
pub use t2i::{
    generate_normal_latents, LatentRng, T2IConfig, T2IOutput, T2IPipeline, TextToImagePipeline,
};
