//! Vision Tower, Patch Merger, and Deepstack Projections for Qwen3-VL.
//!
//! Features:
//! - 2D/3D patch embedding (`v.patch_embed.weight`, `v.patch_embed.bias`).
//! - Position embeddings (`v.pos_embed.weight`, 48x48 learned rows) resampled
//!   to each image's patch grid by bilinear interpolation with `align_corners=True`.
//! - 2D axial vision RoPE applied to q/k in every block.
//! - 27 Vision Transformer blocks (`v.blk.{0..26}.*`).
//! - 2x2 spatial unshuffle patch merger (`v.merger.*`).
//! - Deepstack intermediate feature projections at layers [8, 16, 24] (`v.deepstack.{0,1,2}.*`).
//! - Output contract matching Qwen3-VL / Qwen-Image-2.1 multimodal specification.

pub mod block;
pub mod config;
pub mod merger;
pub mod pos_embed;
pub mod rope;
pub mod tower;

pub use block::{gelu, gelu_tanh, layer_norm, linear_with_bias, VisionBlock};
pub use config::VisionConfig;
pub use merger::{
    expand_image_pad_mask_x4, spatial_unshuffle_2x2, DeepstackProjection, PatchMerger,
};
pub use pos_embed::{
    bilinear_axis_taps, bilinear_pos_embed_rows, extract_patch_matrix, vision_num_grid_per_side,
    PatchEmbed,
};
pub use rope::{
    apply_vision_rope_qkv, vision_rope_inv_freq, vision_rope_tables, VisionRopeTables,
    VISION_ROPE_THETA,
};
pub use tower::{VisionOutput, VisionTower};
