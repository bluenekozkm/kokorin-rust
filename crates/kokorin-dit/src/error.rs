use thiserror::Error;

/// Error type for DiT operations.
#[derive(Debug, Error)]
pub enum DitError {
    #[error("missing tensor in DiT GGUF: {0}")]
    MissingTensor(String),

    #[error("invalid RoPE shape or axes: {0}")]
    InvalidRopeShape(String),

    #[error("LoRA rank mismatch: expected {expected}, got {actual}")]
    LoraRankMismatch { expected: usize, actual: usize },

    #[error("LoRA error: {0}")]
    LoraError(String),

    #[error("invalid input shape: {0}")]
    InvalidShape(String),

    #[error(transparent)]
    GgufError(#[from] kokorin_gguf::Error),

    #[error(transparent)]
    BackendError(#[from] kokorin_backend::BackendError),

    #[error(transparent)]
    MemError(#[from] kokorin_mem::MemError),
}
