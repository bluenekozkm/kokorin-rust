//! DiT weight-shape derivation shared by the denoise and edit jobs.

use kokorin_dit::{BlockStreamer, DitConfig};
use kokorin_gguf::GgufFile;
use kokorin_pipeline::error::PipelineError;

/// Derives the DiT architecture from the GGUF weights themselves.
///
/// The weight file is the single source of truth for a streaming runtime: the
/// reference `DitConfig::qwen21_image()` supplies the model constants that are
/// not recoverable from tensor shapes (RoPE axes/theta, timestep embedding), and
/// everything dimensional is read back from the tensors. `DitModel` validates
/// the result (heads × head_dim, RoPE axes vs head_dim), so an inconsistent
/// file still fails loud.
pub(crate) fn derive_dit_config(
    file: &GgufFile,
    streamer: &BlockStreamer<'_>,
    weights: &kokorin_dit::DitWeights,
) -> Result<DitConfig, PipelineError> {
    let mut dit_config = DitConfig::qwen21_image();
    if streamer.block_count() > 0 {
        dit_config.num_blocks = streamer.block_count();
    }

    let context_dim = weights.txt_norm.len();
    if context_dim == 0 || !weights.txt_in_in.len().is_multiple_of(context_dim) {
        return Err(shape_error(format!(
            "txt_in.in_layer has {} values, not a multiple of context_dim {context_dim}",
            weights.txt_in_in.len()
        )));
    }
    let hidden_dim = weights.txt_in_in.len() / context_dim;

    // Per-head QK norm length is the head dim (`transformer_blocks.N.*` in
    // converted files, `blk.N.*` in llama.cpp-style exports).
    let head_dim = [
        "transformer_blocks.0.attn.norm_q.weight",
        "blk.0.q_norm.weight",
    ]
    .iter()
    .find_map(|name| file.tensor(name).ok().map(|t| t.n_elements() as usize))
    .filter(|dim| *dim > 0)
    .ok_or_else(|| {
        shape_error("DiT GGUF has no per-head QK norm tensor to derive head_dim from".into())
    })?;
    if !hidden_dim.is_multiple_of(head_dim) {
        return Err(shape_error(format!(
            "hidden_dim {hidden_dim} is not a multiple of head_dim {head_dim}"
        )));
    }

    dit_config.hidden_dim = hidden_dim;
    dit_config.head_dim = head_dim;
    dit_config.num_heads = hidden_dim / head_dim;
    dit_config.context_dim = context_dim;
    if hidden_dim > 0 && weights.img_in.len().is_multiple_of(hidden_dim) {
        dit_config.in_channels = weights.img_in.len() / hidden_dim;
    }
    if hidden_dim > 0 && weights.proj_out.len().is_multiple_of(hidden_dim) {
        dit_config.out_channels = weights.proj_out.len() / hidden_dim;
    }
    Ok(dit_config)
}

/// Wraps a DiT weight-shape derivation failure as a pipeline error.
pub(crate) fn shape_error(msg: String) -> PipelineError {
    PipelineError::DitError(kokorin_dit::DitError::InvalidShape(msg))
}
