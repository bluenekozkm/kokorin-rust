use thiserror::Error;

#[derive(Debug, Error)]
pub enum PipelineError {
    #[error("pipeline cancelled by token")]
    Cancelled,

    #[error("invalid step count: {0} (must be >= 1)")]
    InvalidSteps(usize),

    #[error("invalid step index {step_idx} for total steps {num_steps}")]
    InvalidStepIndex { step_idx: usize, num_steps: usize },

    #[error(
        "invalid resolution: {width}x{height} (must be multiple of 32 and between 256 and 2048)"
    )]
    InvalidResolution { width: u32, height: u32 },

    #[error("invalid reference images: {0} (must be between 1 and 10)")]
    InvalidRefImages(String),

    #[error("true_cfg_scale > 1.0 requires a negative prompt")]
    InvalidCfg,

    #[error("scheduler error: {0}")]
    SchedulerError(String),

    #[error("cache error: {0}")]
    CacheError(String),

    #[error("backend error: {0}")]
    BackendError(#[from] kokorin_backend::BackendError),

    #[error("vae error: {0}")]
    VaeError(#[from] kokorin_vae::VaeError),

    #[error("dit error: {0}")]
    DitError(#[from] kokorin_dit::DitError),

    #[error("encoder error: {0}")]
    EncoderError(#[from] kokorin_encoder::EncoderError),

    #[error("mem error: {0}")]
    MemError(#[from] kokorin_mem::MemError),

    #[error("gguf error: {0}")]
    GgufError(#[from] kokorin_gguf::Error),

    #[error("io error: {0}")]
    Io(#[from] std::io::Error),
}
