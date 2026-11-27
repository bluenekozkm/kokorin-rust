//! Errors raised by the shared job execution core.

use std::path::PathBuf;
use thiserror::Error;

/// Errors encountered during job execution.
#[derive(Debug, Error)]
pub enum JobError {
    #[error("configuration error: {0}")]
    Config(#[from] kokorin_config::ConfigError),

    #[error("pipeline error: {0}")]
    Pipeline(#[from] kokorin_pipeline::PipelineError),

    #[error("encoder error: {0}")]
    Encoder(#[from] kokorin_encoder::EncoderError),

    #[error("dit error: {0}")]
    Dit(#[from] kokorin_dit::DitError),

    #[error("mem error: {0}")]
    Mem(#[from] kokorin_mem::MemError),

    #[error("vae error: {0}")]
    Vae(#[from] kokorin_vae::VaeError),

    #[error("gguf error: {0}")]
    Gguf(#[from] kokorin_gguf::Error),

    #[error("io error: {0}")]
    Io(#[from] std::io::Error),

    #[error("serialization error: {0}")]
    Serde(#[from] serde_json::Error),

    #[error("image error: {0}")]
    Image(#[from] image::ImageError),

    #[error("invalid argument: {0}")]
    InvalidArgument(String),

    #[error("model file not found for {component} at {path}")]
    ModelNotFound {
        component: &'static str,
        path: PathBuf,
    },

    #[error("embed cache entry not found: {0}")]
    CacheNotFound(String),

    #[error("store error: {0}")]
    Store(#[from] kokorin_store::StoreError),

    #[error("other error: {0}")]
    Other(String),
}
