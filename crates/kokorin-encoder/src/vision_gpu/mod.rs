//! GPU (bf16-resident) vision tower for Qwen3-VL.
//!
//! Loads the vision tower weights straight into GPU memory as raw bf16, folds
//! the affine LayerNorms and 5D patch embedding at load time, and executes
//! all transformer blocks directly on device.

pub mod block;
pub mod folding;
pub mod tower;

pub use folding::{
    fold_ln_affine_into_gemm, fold_patch_embed_temporal, permute_ln_affine_for_unshuffle,
    VISION_MAX_POS_ROWS,
};
pub use tower::GpuVisionTower;
