//! # kokorin-gguf
//!
//! GGUF v3 reader (mmap) with pure-CPU dequantization dispatched per-tensor
//! from the dtype stored in GGUF metadata, plus the minimal safetensors
//! reader used for the VAE weights file only.
//!
//! - Weights are user-supplied; paths come from `config.toml` and a bad
//!   file fails loud at parse time — there is no fallback file, dtype, or
//!   silent skip.
//! - Dequant semantics: f32 IEEE arithmetic with exact f16 scale conversion
//!   (llama.cpp CPU semantics).
//! - K-quant block layouts are ported from ComfyUI-GGUF `dequant.py`
//!   (Apache-2.0, © City96), the designated reference implementation.

mod cursor;
pub mod dequant;
pub mod dtype;
pub mod error;
pub mod metadata;
pub mod reader;
pub mod safetensors;
#[cfg(any(test, feature = "testutil"))]
pub mod testutil;

pub use dequant::{
    dequant_q4_0_block, dequant_q4_k_block, dequant_q6_k_block, get_custom_dequant_geometry,
    get_custom_dequant_handler, has_dequant_handler, register_dequant_handler,
    unregister_dequant_handler, DequantHandler, DequantRegistry,
};
pub use dtype::GgmlDType;
pub use error::Error;
pub use metadata::GgufValue;
pub use reader::{GgufFile, GgufMeta, GgufTensor, TensorInfo};
pub use safetensors::{SafeTensorsDtype, SafeTensorsFile, SafeTensorsMeta, SafeTensorsTensor};
