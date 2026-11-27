use super::rope::{apply_vision_rope_qkv, VisionRopeTables};
use crate::error::EncoderError;

/// Standard LayerNorm with affine transformation: `y = ((x - mean) / sqrt(var + eps)) * weight + bias`.
pub fn layer_norm(
    x: &[f32],
    weight: &[f32],
    bias: &[f32],
    eps: f32,
) -> Result<Vec<f32>, EncoderError> {
    let d = weight.len();
    if bias.len() != d {
        return Err(EncoderError::ContractViolation(format!(
            "layer_norm: weight len ({}) != bias len ({})",
            weight.len(),
            bias.len()
        )));
    }
    if x.is_empty() || !x.len().is_multiple_of(d) {
        return Err(EncoderError::ContractViolation(format!(
            "layer_norm: x len ({}) is not a non-zero multiple of d ({})",
            x.len(),
            d
        )));
    }
    let mut out = vec![0.0f32; x.len()];
    for (src_chunk, dst_chunk) in x.chunks_exact(d).zip(out.chunks_exact_mut(d)) {
        let mean = src_chunk.iter().sum::<f32>() / d as f32;
        let var = src_chunk
            .iter()
            .map(|&v| {
                let diff = v - mean;
                diff * diff
            })
            .sum::<f32>()
            / d as f32;
        let inv_std = 1.0f32 / (var + eps).sqrt();
        for i in 0..d {
            dst_chunk[i] = (src_chunk[i] - mean) * inv_std * weight[i] + bias[i];
        }
    }
    Ok(out)
}

/// GELU activation using tanh approximation: `0.5 * x * (1.0 + tanh(sqrt(2/pi) * (x + 0.044715 * x^3)))`.
#[inline]
pub fn gelu_tanh(x: f32) -> f32 {
    let c = (2.0f32 / std::f32::consts::PI).sqrt();
    0.5 * x * (1.0 + (c * (x + 0.044715 * x * x * x)).tanh())
}

/// Applies GELU activation element-wise.
pub fn gelu(x: &[f32]) -> Vec<f32> {
    x.iter().map(|&v| gelu_tanh(v)).collect()
}

/// Linear projection: `out = x @ weight^T + bias`.
///
/// `x` shape: `[n_tokens, in_dim]`.
/// `weight` row-major shape: `[out_dim, in_dim]`.
/// `bias` shape: `[out_dim]`.
pub fn linear_with_bias(
    x: &[f32],
    weight: &[f32],
    bias: Option<&[f32]>,
    in_dim: usize,
    out_dim: usize,
) -> Result<Vec<f32>, EncoderError> {
    if in_dim == 0 || out_dim == 0 {
        return Err(EncoderError::ContractViolation(
            "in_dim and out_dim must be non-zero".to_string(),
        ));
    }
    if weight.len() != out_dim * in_dim {
        return Err(EncoderError::ContractViolation(format!(
            "linear_with_bias weight len {} != out_dim ({out_dim}) * in_dim ({in_dim}) = {}",
            weight.len(),
            out_dim * in_dim
        )));
    }
    if let Some(b) = bias {
        if b.len() != out_dim {
            return Err(EncoderError::ContractViolation(format!(
                "linear_with_bias bias len {} != out_dim ({out_dim})",
                b.len()
            )));
        }
    }
    if !x.len().is_multiple_of(in_dim) {
        return Err(EncoderError::ContractViolation(format!(
            "linear_with_bias x len {} not a multiple of in_dim ({in_dim})",
            x.len()
        )));
    }

    let n_tokens = x.len() / in_dim;
    let mut out = vec![0.0f32; n_tokens * out_dim];

    for t in 0..n_tokens {
        let x_tok = &x[t * in_dim..(t + 1) * in_dim];
        let out_tok = &mut out[t * out_dim..(t + 1) * out_dim];
        for o in 0..out_dim {
            let w_row = &weight[o * in_dim..(o + 1) * in_dim];
            let mut dot = 0.0f32;
            for i in 0..in_dim {
                dot += x_tok[i] * w_row[i];
            }
            if let Some(b) = bias {
                dot += b[o];
            }
            out_tok[o] = dot;
        }
    }

    Ok(out)
}

/// A single Vision Transformer block `v.blk.{n}`.
#[derive(Clone, Debug, PartialEq)]
pub struct VisionBlock {
    pub block_idx: usize,
    pub attn_norm_weight: Vec<f32>,
    pub attn_norm_bias: Vec<f32>,
    pub attn_qkv_weight: Vec<f32>,
    pub attn_qkv_bias: Vec<f32>,
    pub attn_out_weight: Vec<f32>,
    pub attn_out_bias: Vec<f32>,
    pub ffn_norm_weight: Vec<f32>,
    pub ffn_norm_bias: Vec<f32>,
    pub ffn_gate_weight: Vec<f32>,
    pub ffn_gate_bias: Vec<f32>,
    pub ffn_down_weight: Vec<f32>,
    pub ffn_down_bias: Vec<f32>,
    pub hidden_dim: usize,
    pub intermediate_dim: usize,
    pub num_heads: usize,
    pub head_dim: usize,
    pub eps: f32,
}

impl VisionBlock {
    /// Evaluates the block forward pass on input patches `[n_tokens, hidden_dim]`.
    ///
    /// `rope` carries the per-token vision 2D rotary tables; `None` skips the rotation.
    pub fn forward(
        &self,
        x: &[f32],
        n_tokens: usize,
        rope: Option<&VisionRopeTables>,
    ) -> Result<Vec<f32>, EncoderError> {
        if n_tokens == 0 {
            return Err(EncoderError::InvalidTokenSequence(
                "n_tokens must be non-zero".to_string(),
            ));
        }
        if x.len() != n_tokens * self.hidden_dim {
            return Err(EncoderError::ContractViolation(format!(
                "x length {} != n_tokens ({n_tokens}) * hidden_dim ({})",
                x.len(),
                self.hidden_dim
            )));
        }

        // 1. Attention pre-LayerNorm
        let normed_attn = layer_norm(x, &self.attn_norm_weight, &self.attn_norm_bias, self.eps)?;

        // 2. QKV linear projection
        let mut qkv = linear_with_bias(
            &normed_attn,
            &self.attn_qkv_weight,
            Some(&self.attn_qkv_bias),
            self.hidden_dim,
            3 * self.hidden_dim,
        )?;

        // 2b. Vision 2D RoPE on q and k
        if let Some(tables) = rope {
            apply_vision_rope_qkv(&mut qkv, n_tokens, self.hidden_dim, tables)?;
        }

        // 3. Multi-head self-attention (bidirectional, full-frame)
        let num_heads = self.num_heads;
        let head_dim = self.head_dim;
        let scale = 1.0f32 / (head_dim as f32).sqrt();

        let mut attn_out_pre = vec![0.0f32; n_tokens * self.hidden_dim];
        let mut scores = vec![0.0f32; n_tokens];

        for h in 0..num_heads {
            let h_offset = h * head_dim;

            // For each query token i
            for i in 0..n_tokens {
                let qkv_i = &qkv[i * 3 * self.hidden_dim..(i + 1) * 3 * self.hidden_dim];
                let q_vec = &qkv_i[h_offset..h_offset + head_dim];

                // Compute scores vs all key tokens j
                let mut max_score = f32::NEG_INFINITY;

                for j in 0..n_tokens {
                    let qkv_j = &qkv[j * 3 * self.hidden_dim..(j + 1) * 3 * self.hidden_dim];
                    let k_vec =
                        &qkv_j[self.hidden_dim + h_offset..self.hidden_dim + h_offset + head_dim];

                    let mut dot = 0.0f32;
                    for d in 0..head_dim {
                        dot += q_vec[d] * k_vec[d];
                    }
                    let score = dot * scale;
                    if score > max_score {
                        max_score = score;
                    }
                    scores[j] = score;
                }

                // Softmax
                let mut sum_exp = 0.0f32;
                for s in &mut scores {
                    let exp = (*s - max_score).exp();
                    *s = exp;
                    sum_exp += exp;
                }
                let inv_sum = 1.0f32 / sum_exp.max(1e-12);
                for s in &mut scores {
                    *s *= inv_sum;
                }

                // Weighted sum over values
                let out_tok = &mut attn_out_pre
                    [i * self.hidden_dim + h_offset..i * self.hidden_dim + h_offset + head_dim];
                for j in 0..n_tokens {
                    let weight = scores[j];
                    let qkv_j = &qkv[j * 3 * self.hidden_dim..(j + 1) * 3 * self.hidden_dim];
                    let v_vec = &qkv_j
                        [2 * self.hidden_dim + h_offset..2 * self.hidden_dim + h_offset + head_dim];

                    for d in 0..head_dim {
                        out_tok[d] += weight * v_vec[d];
                    }
                }
            }
        }

        // 4. Attention output projection
        let attn_proj = linear_with_bias(
            &attn_out_pre,
            &self.attn_out_weight,
            Some(&self.attn_out_bias),
            self.hidden_dim,
            self.hidden_dim,
        )?;

        // Residual connection 1
        let mut h = vec![0.0f32; x.len()];
        for i in 0..x.len() {
            h[i] = x[i] + attn_proj[i];
        }

        // 5. FFN pre-LayerNorm
        let normed_ffn = layer_norm(&h, &self.ffn_norm_weight, &self.ffn_norm_bias, self.eps)?;

        // 6. FFN gate projection -> GELU -> down projection
        let ffn_gate = linear_with_bias(
            &normed_ffn,
            &self.ffn_gate_weight,
            Some(&self.ffn_gate_bias),
            self.hidden_dim,
            self.intermediate_dim,
        )?;

        let activated = gelu(&ffn_gate);

        let ffn_down = linear_with_bias(
            &activated,
            &self.ffn_down_weight,
            Some(&self.ffn_down_bias),
            self.intermediate_dim,
            self.hidden_dim,
        )?;

        // Residual connection 2
        for i in 0..h.len() {
            h[i] += ffn_down[i];
        }

        Ok(h)
    }
}
