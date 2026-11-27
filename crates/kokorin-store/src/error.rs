//! Errors raised by the runtime data store.

use thiserror::Error;

/// Errors encountered while reading or writing the runtime data store.
#[derive(Debug, Error)]
pub enum StoreError {
    #[error("io error: {0}")]
    Io(#[from] std::io::Error),

    #[error("sqlite error: {0}")]
    Sqlite(#[from] rusqlite::Error),

    #[error("file {0} not present in the store")]
    FileNotFound(String),

    #[error("invalid content hash: {0}")]
    InvalidSha(String),
}
