//! `QwenImage21Transformer2DModel` — the DiT graph for Qwen-Image-2.1.
//!
//! Features:
//! - Joint text/image conditioning layout (`conditioning`), matching the
//!   oracle's slot expansion and block-causal token metadata.
//! - Per-token 3-axis RoPE ([16, 56, 56]) with adjacent-pair rotation.
//! - Shared timestep embedding and causal-condition modulation (t = 0 row for
//!   text/condition tokens, sampled-timestep row for target tokens).
//! - Single-stream transformer blocks: affine-free LayerNorm, row-selected
//!   modulation/gates, per-head QK RMSNorm + RoPE, block-causal attention,
//!   SwiGLU MLP.
//! - Low-Rank Adaptation (LoRA) injection: `y = base + B(A(x)) * (alpha / rank)`.
//! - Streaming block loader from memory-mapped GGUF weights.
//! - Full model forward graph (in-memory CPU reference, streaming, and GPU).

pub mod attention;
pub mod block;
pub mod conditioning;
pub mod error;
pub mod gpu;
pub mod kv_cache;
pub mod lora;
pub mod model;
pub mod modulation;
pub mod rope;
pub mod streaming;
pub mod weights;

pub use attention::{block_causal_attention, mask_allowed, prefix_segments};
pub use block::{
    apply_rope_heads, gelu_tanh, layer_norm, linear, rms_norm_rows, rms_norm_zero_centered,
    swiglu_mlp, DitBlock,
};
pub use conditioning::{
    DitConditioning, JointLayout, shared_prefix_rows, shared_prefix_slot_rows,
    IMG_TOKENS_PER_SLOT,
};
pub use error::DitError;
pub use gpu::{
    bake_lora_into_gpu_blocks, cast_slice_bf16, cast_slice_f32, transpose_and_cast_bf16,
    GpuBlockLoadStats, GpuBlockTensors, GpuBlockWeights, GpuDiTRunner, GpuLoraLayer, StepPerf,
};
pub use kv_cache::{
    build_decode_plan, build_partial_prefill_plan, decode_plan_bytes, decode_plan_tile_count,
    kv_cache_bytes, kv_cache_host_gate_error, kv_cache_vram_error, KvDecodePlan,
};
pub use lora::{
    apply_lora, BlockLora, DitLoraModel, LoraLayer, LoraTarget, StreamMergeCache,
    STREAM_MERGE_TARGETS,
};
pub use model::{DitConfig, DitModel};
pub use modulation::{
    apply_gate_residual_rows, apply_modulation_rows, compute_modulation_params,
    compute_modulation_row, compute_timestep_embedding, silu, sinusoidal_timestep_embedding,
    HeadConsts, ModRow, ModulationParams,
};
pub use rope::{apply_rope_pairs, build_rope_tables, RopeTables};
pub use streaming::{BlockStreamer, DitBlockTensors};
pub use weights::{
    DitWeights, TimestepConditioning, DIT_EPS, TIME_EMBED_DIM, TIME_FACTOR, TIME_MAX_PERIOD,
};
