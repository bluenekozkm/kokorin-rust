use crate::error::DitError;
use crate::weights::{TIME_EMBED_DIM, TIME_FACTOR, TIME_MAX_PERIOD};

/// Configuration parameters for QwenImage21Transformer2DModel.
#[derive(Clone, Debug, PartialEq)]
pub struct DitConfig {
    pub hidden_dim: usize,
    pub num_blocks: usize,
    pub num_heads: usize,
    pub head_dim: usize,
    pub in_channels: usize,
    pub out_channels: usize,
    pub context_dim: usize,
    pub axes_dims: [usize; 3],
    pub theta: f32,
    pub time_embed_dim: usize,
    pub time_max_period: f32,
    pub time_factor: f32,
}

impl DitConfig {
    /// Reference configuration for Qwen-Image-2.1 (32 blocks, 4096 hidden dim,
    /// 32 heads x 128, 3D RoPE [16, 56, 56]).
    pub fn qwen21_image() -> Self {
        Self {
            hidden_dim: 4096,
            num_blocks: 32,
            num_heads: 32,
            head_dim: 128,
            in_channels: 64,
            out_channels: 64,
            context_dim: 4096,
            axes_dims: [16, 56, 56],
            theta: 10000.0,
            time_embed_dim: TIME_EMBED_DIM,
            time_max_period: TIME_MAX_PERIOD,
            time_factor: TIME_FACTOR,
        }
    }

    /// `hidden_dim / num_heads`, validated against the configured head dim.
    pub fn effective_head_dim(&self) -> Result<usize, DitError> {
        if self.num_heads == 0 || !self.hidden_dim.is_multiple_of(self.num_heads) {
            return Err(DitError::InvalidShape(format!(
                "hidden_dim {} must be a non-zero multiple of num_heads {}",
                self.hidden_dim, self.num_heads
            )));
        }
        let head_dim = self.hidden_dim / self.num_heads;
        if head_dim != self.head_dim {
            return Err(DitError::InvalidShape(format!(
                "head_dim {head_dim} (hidden_dim / num_heads) does not match configured {}",
                self.head_dim
            )));
        }
        let axes_sum: usize = self.axes_dims.iter().sum();
        if axes_sum != head_dim {
            return Err(DitError::InvalidShape(format!(
                "axes_dims sum {axes_sum} must equal head_dim {head_dim}"
            )));
        }
        Ok(head_dim)
    }
}
