use std::path::PathBuf;
use thiserror::Error;

/// Configuration errors for parsing, validation, and file operations.
#[derive(Debug, Error)]
pub enum ConfigError {
    /// Invalid TOML syntax, unknown field, or wrong value type.
    #[error("config parse error: {0}")]
    Parse(#[from] toml::de::Error),

    /// One or more configuration validation rules failed.
    #[error("invalid config: {0}")]
    Validation(String),

    /// The configuration file could not be read from disk.
    #[error("failed to read config file {}: {source}", path.display())]
    Io {
        path: PathBuf,
        #[source]
        source: std::io::Error,
    },
}
