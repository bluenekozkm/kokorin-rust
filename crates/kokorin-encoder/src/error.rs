use thiserror::Error;

/// Error type for Encoder operations.
#[derive(Debug, Error)]
pub enum EncoderError {
    #[error("missing metadata in encoder GGUF: {0}")]
    MissingMetadata(String),

    #[error("missing tensor in encoder GGUF: {0}")]
    MissingTensor(String),

    #[error("invalid token sequence or shape: {0}")]
    InvalidTokenSequence(String),

    #[error("contract violation: {0}")]
    ContractViolation(String),

    #[error(transparent)]
    GgufError(#[from] kokorin_gguf::Error),

    #[error(transparent)]
    BackendError(#[from] kokorin_backend::BackendError),

    #[error(transparent)]
    MemError(#[from] kokorin_mem::MemError),
}
