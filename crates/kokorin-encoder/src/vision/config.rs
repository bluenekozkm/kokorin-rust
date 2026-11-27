/// Configuration for the Vision Tower, Merger, and Deepstack.
#[derive(Clone, Debug, PartialEq)]
pub struct VisionConfig {
    pub hidden_dim: usize,
    pub intermediate_dim: usize,
    pub num_heads: usize,
    pub head_dim: usize,
    pub num_layers: usize,
    pub patch_size: usize,
    pub temporal_patch_size: usize,
    pub in_channels: usize,
    pub out_dim: usize,
    pub merger_dim: usize,
    pub deepstack_layers: [usize; 3],
    pub eps: f32,
}

impl Default for VisionConfig {
    fn default() -> Self {
        Self {
            hidden_dim: 1152,
            intermediate_dim: 4304,
            num_heads: 16,
            head_dim: 72, // 1152 / 16 = 72
            num_layers: 27,
            patch_size: 16,
            temporal_patch_size: 2,
            in_channels: 3,
            out_dim: 4096,
            merger_dim: 4608, // 1152 * 4
            deepstack_layers: [8, 16, 24],
            eps: 1e-6,
        }
    }
}
