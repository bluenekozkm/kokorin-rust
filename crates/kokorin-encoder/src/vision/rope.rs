use crate::error::EncoderError;

/// RoPE base for the vision tower's axial 2D rotary embeddings.
pub const VISION_ROPE_THETA: f32 = 10000.0;

/// Inverse frequencies of the vision tower's axial 2D RoPE.
pub fn vision_rope_inv_freq(head_dim: usize, theta: f32) -> Vec<f32> {
    let spatial_dim = head_dim / 2;
    let n_freqs = spatial_dim / 2;
    (0..n_freqs)
        .map(|i| 1.0 / theta.powf((2 * i) as f32 / spatial_dim as f32))
        .collect()
}

/// Per-token vision RoPE cos/sin tables (`[num_tokens, head_dim]` each).
#[derive(Clone, Debug, PartialEq)]
pub struct VisionRopeTables {
    pub cos: Vec<f32>,
    pub sin: Vec<f32>,
    pub head_dim: usize,
}

impl VisionRopeTables {
    /// Number of tokens covered (one cos/sin row pair per token).
    pub fn num_tokens(&self) -> usize {
        self.cos.len() / self.head_dim.max(1)
    }
}

/// Per-token cos/sin tables for the vision 2D RoPE, shape
/// `[grid_h * grid_w, head_dim]` in raster patch order.
pub fn vision_rope_tables(
    grid_h: usize,
    grid_w: usize,
    head_dim: usize,
    theta: f32,
) -> VisionRopeTables {
    let inv_freq = vision_rope_inv_freq(head_dim, theta);
    let n_freqs = inv_freq.len();
    let half = head_dim / 2;
    let n_tokens = grid_h * grid_w;
    let mut cos = vec![0.0f32; n_tokens * head_dim];
    let mut sin = vec![0.0f32; n_tokens * head_dim];
    for token in 0..n_tokens {
        let row = token / grid_w;
        let col = token % grid_w;
        let cos_row = &mut cos[token * head_dim..(token + 1) * head_dim];
        let sin_row = &mut sin[token * head_dim..(token + 1) * head_dim];
        for (i, &f) in inv_freq.iter().enumerate() {
            let h_angle = row as f32 * f;
            let w_angle = col as f32 * f;
            cos_row[i] = h_angle.cos();
            sin_row[i] = h_angle.sin();
            cos_row[n_freqs + i] = w_angle.cos();
            sin_row[n_freqs + i] = w_angle.sin();
            cos_row[half + i] = cos_row[i];
            sin_row[half + i] = sin_row[i];
            cos_row[half + n_freqs + i] = cos_row[n_freqs + i];
            sin_row[half + n_freqs + i] = sin_row[n_freqs + i];
        }
    }
    VisionRopeTables { cos, sin, head_dim }
}

/// Applies the vision 2D RoPE to the q and k sections of a packed QKV buffer.
///
/// `qkv` is `[n_tokens, 3 * hidden]` with per-row sections `[q | k | v]`.
pub fn apply_vision_rope_qkv(
    qkv: &mut [f32],
    n_tokens: usize,
    hidden: usize,
    tables: &VisionRopeTables,
) -> Result<(), EncoderError> {
    let head_dim = tables.head_dim;
    if head_dim == 0 || hidden == 0 || !hidden.is_multiple_of(head_dim) {
        return Err(EncoderError::ContractViolation(format!(
            "apply_vision_rope_qkv: hidden ({hidden}) must be a non-zero multiple of the tables' head_dim ({head_dim})"
        )));
    }
    if tables.cos.len() != n_tokens * head_dim || tables.sin.len() != n_tokens * head_dim {
        return Err(EncoderError::ContractViolation(format!(
            "apply_vision_rope_qkv: tables cover {} cos / {} sin rows, expected {n_tokens} x head_dim {head_dim}",
            tables.cos.len() / head_dim.max(1),
            tables.sin.len() / head_dim.max(1),
        )));
    }
    let half = head_dim / 2;
    let row_len = 3 * hidden;
    for token in 0..n_tokens {
        let cos_row = &tables.cos[token * head_dim..(token + 1) * head_dim];
        let sin_row = &tables.sin[token * head_dim..(token + 1) * head_dim];
        let qkv_row = &mut qkv[token * row_len..(token + 1) * row_len];
        for section_offset in [0usize, hidden] {
            for head in 0..hidden / head_dim {
                let base = section_offset + head * head_dim;
                for d in 0..half {
                    let (x0, x1) = (qkv_row[base + d], qkv_row[base + half + d]);
                    qkv_row[base + d] = x0 * cos_row[d] - x1 * sin_row[d];
                    qkv_row[base + half + d] = x1 * cos_row[d] + x0 * sin_row[d];
                }
            }
        }
    }
    Ok(())
}
