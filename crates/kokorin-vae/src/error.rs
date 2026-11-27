use thiserror::Error;

/// Error type for kokorin-vae operations.
#[derive(Debug, Error)]
pub enum VaeError {
    #[error("missing key in VAE safetensors: {0}")]
    MissingKey(String),

    #[error(
        "unsupported dtype '{found}' for '{key}' in VAE safetensors: the VAE weights file is BF16-only"
    )]
    UnsupportedDtype { key: String, found: String },

    #[error("invalid shape for '{key}': expected {expected}, got {actual}")]
    InvalidShape {
        key: String,
        expected: String,
        actual: String,
    },

    #[error(
        "invalid latent dimensions: height ({height}) and width ({width}) must be non-zero multiples of 32"
    )]
    InvalidLatentDimensions { height: u32, width: u32 },

    #[error("banded decode error: {0}")]
    BandedDecodeError(String),

    #[error(transparent)]
    GgufError(#[from] kokorin_gguf::error::Error),

    #[error(transparent)]
    BackendError(#[from] kokorin_backend::BackendError),
}
