use crate::dtype::GgmlDType;

/// Errors of the GGUF v3 reader, the CPU dequantizer, and the VAE-only
/// safetensors reader. Every failure is loud by design — kokorin never
/// silently falls back to another file or dtype.
#[derive(Debug, thiserror::Error)]
pub enum Error {
    #[error("not a GGUF file (bad magic)")]
    BadMagic,

    #[error("unsupported GGUF version {0} (expected 3)")]
    UnsupportedVersion(u32),

    #[error("unsupported GGUF metadata value type {0}")]
    UnsupportedMetadataType(u32),

    #[error("GGUF metadata arrays cannot nest arrays (element type {0})")]
    NestedArrayType(u32),

    #[error("unexpected end of data while parsing the GGUF header")]
    TruncatedHeader,

    #[error("invalid UTF-8 in a GGUF string")]
    InvalidUtf8,

    #[error(
        "implausible GGUF header counts (tensors={n_tensors}, kv={n_kv}, file bytes={file_len})"
    )]
    ImplausibleCounts {
        n_tensors: u64,
        n_kv: u64,
        file_len: usize,
    },

    #[error("tensor {tensor:?} declares {n_dims} dims, which is implausible")]
    ImplausibleDims { tensor: String, n_dims: u32 },

    #[error("duplicate tensor name {0:?}")]
    DuplicateTensor(String),

    #[error("tensor {tensor:?} of dtype {dtype:?} needs {needed} bytes at data offset {offset}, but only {available} remain")]
    TensorOutOfRange {
        tensor: String,
        dtype: GgmlDType,
        offset: u64,
        needed: u64,
        available: u64,
    },

    #[error("unknown GGML tensor dtype id {0}")]
    UnknownDtype(u32),

    #[error("tensor {tensor:?}: {n_elements} elements do not fill whole {dtype:?} blocks of {block_size} elements")]
    PartialBlock {
        tensor: String,
        n_elements: u64,
        dtype: GgmlDType,
        block_size: u64,
    },

    #[error("dequantization of {dtype:?} is not implemented (tensor {tensor:?})")]
    DequantUnsupported { dtype: GgmlDType, tensor: String },

    #[error("tensor {tensor:?} has dtype {found:?}, but BF16 was required (fail loud — never silently re-quantize)")]
    WrongDtype { tensor: String, found: GgmlDType },

    #[error("tensor {0:?} not found")]
    TensorNotFound(String),

    #[error("tensor {tensor:?}: row length {row_len} is not divisible by the {dtype:?} block size {block_size}")]
    RowNotBlockAligned {
        tensor: String,
        row_len: u64,
        dtype: GgmlDType,
        block_size: u64,
    },

    #[error("row range [{first_row}, {first_row}+{n_rows}) is out of bounds for tensor {tensor:?} with {n_rows_total} rows")]
    RowRangeOutOfBounds {
        tensor: String,
        first_row: u64,
        n_rows: u64,
        n_rows_total: u64,
    },

    #[error("safetensors: file too short for an 8-byte header length")]
    StTooShort,

    #[error("safetensors: header length {header_len} + 8 exceeds file length {file_len}")]
    StHeaderTooLarge { header_len: u64, file_len: u64 },

    #[error("safetensors: header JSON is invalid: {message}")]
    StBadHeader { message: String },

    #[error("safetensors: entry {key:?} is missing the field {field:?}")]
    StMissingField { key: String, field: &'static str },

    #[error("safetensors: entry {key:?} has unsupported dtype {found:?}")]
    StUnsupportedDtype { key: String, found: String },

    #[error("safetensors: entry {key:?} data offsets [{start}, {end}) exceed the data region of {data_len} bytes")]
    StOffsetsOutOfBounds {
        key: String,
        start: u64,
        end: u64,
        data_len: u64,
    },

    #[error("safetensors: entries {a:?} and {b:?} have overlapping data ranges")]
    StOverlap { a: String, b: String },

    #[error("safetensors: tensor {0:?} not found")]
    StTensorNotFound(String),

    #[error(transparent)]
    Io(#[from] std::io::Error),
}
