//! Qwen3-VL text+vision encoder from GGUF (LM + mmproj files), interleaved
//! M-RoPE, 3-tensor contract, per-row embedding gather, and tokenizer metadata.

pub mod attention;
pub mod block;
pub mod contract;
pub mod error;
pub mod ffn;
pub mod gather;
pub mod gpu;
pub mod model;
pub mod mrope;
pub mod resident;
pub mod rmsnorm;
pub mod rope;
pub mod tokenizer;
pub mod vision;
pub mod vision_gpu;

pub use attention::{attention_gqa, linear, QwenAttention};
pub use block::Qwen3VlLmBlock;
pub use contract::EncoderOutput;
pub use error::EncoderError;
pub use ffn::{swiglu_ffn, SwiGluFfn};
pub use gather::dequant_and_gather_rows;
pub use gpu::{GpuLmBlock, GpuLmRunner};
pub use model::{lm_dims_from_meta, EmbeddingSource, Qwen3VlLmModel, IMAGE_PAD_TOKEN_ID};
pub use mrope::{build_multimodal_items, get_rope_index, MropePositionIds, MultimodalItem};
pub use resident::{resident_need_bytes, ResidentLmQ8, ResidentScratch};
pub use rmsnorm::{qk_norm, rms_norm, rms_norm_in_place, RmsNorm};
pub use rope::{
    apply_rope, apply_rope_to_head, compute_1d_rope, compute_inv_freq, compute_mrope,
    compute_mrope_from_ids, RopeConfig,
};
pub use tokenizer::{
    GgufTokenizerInfo, ASSISTANT_SUFFIX_TOKENS, DEFAULT_SYSTEM_PROMPT, SYSTEM_PROMPT_DROP_TOKENS,
    SYSTEM_PROMPT_TOKENS, USER_PREFIX_TOKENS, VISION_END_TOKEN_ID, VISION_START_TOKEN_ID,
};
pub use vision::{
    apply_vision_rope_qkv, bilinear_axis_taps, bilinear_pos_embed_rows, expand_image_pad_mask_x4,
    extract_patch_matrix, gelu, gelu_tanh, layer_norm, linear_with_bias, spatial_unshuffle_2x2,
    vision_num_grid_per_side, vision_rope_inv_freq, vision_rope_tables, DeepstackProjection,
    PatchEmbed, PatchMerger, VisionBlock, VisionConfig, VisionOutput, VisionRopeTables,
    VisionTower, VISION_ROPE_THETA,
};
pub use vision_gpu::{
    fold_ln_affine_into_gemm, fold_patch_embed_temporal, permute_ln_affine_for_unshuffle,
    GpuVisionTower, VISION_MAX_POS_ROWS,
};
