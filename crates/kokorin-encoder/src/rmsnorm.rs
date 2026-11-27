//! Root Mean Square Layer Normalization (RMSNorm).
//!
//! Features:
//! - Arbitrary feature dimensions: hidden_dim (e.g. 4096) for attn_norm / ffn_norm,
//!   and head_dim (128) for QK-Norm (`attn_q_norm`, `attn_k_norm`).
//! - Standard Qwen default `eps = 1e-6`.
//! - In-place and allocated forward paths.
//! - Specialized `qk_norm` supporting both shared (`[head_dim]`) and per-head
//!   (`[num_heads * head_dim]`) learned scales.

use crate::error::EncoderError;

/// Computes RMSNorm: `y = (x / rms(x)) * weight`.
///
/// Features are normalized across the innermost dimension matching `weight.len()`.
/// Formula:
/// `rms = sqrt(mean(x^2) + eps)`
/// `y[i] = (x[i] / rms) * weight[i]`
pub fn rms_norm(x: &[f32], weight: &[f32], eps: f32) -> Vec<f32> {
    let mut out = x.to_vec();
    rms_norm_in_place(&mut out, weight, eps);
    out
}

/// Computes RMSNorm in-place on `x`.
pub fn rms_norm_in_place(x: &mut [f32], weight: &[f32], eps: f32) {
    let d = weight.len();
    assert_ne!(d, 0, "weight length must be non-zero");
    assert_eq!(
        x.len() % d,
        0,
        "x len ({}) must be a multiple of weight len ({})",
        x.len(),
        d
    );

    let d_f32 = d as f32;
    for chunk in x.chunks_exact_mut(d) {
        let sum_sq: f32 = chunk.iter().map(|&v| v * v).sum();
        let inv_rms = 1.0f32 / ((sum_sq / d_f32) + eps).sqrt();
        for (xi, &wi) in chunk.iter_mut().zip(weight.iter()) {
            *xi = *xi * inv_rms * wi;
        }
    }
}

/// Applies QK-Norm to multi-head query or key representations in-place.
///
/// `heads` has shape `[num_tokens * num_heads * head_dim]`.
/// `weight` can have length `head_dim` (shared across heads) or `num_heads * head_dim` (per-head weights).
pub fn qk_norm(
    heads: &mut [f32],
    weight: &[f32],
    num_heads: usize,
    head_dim: usize,
    eps: f32,
) -> Result<(), EncoderError> {
    if num_heads == 0 || head_dim == 0 {
        return Err(EncoderError::InvalidTokenSequence(
            "num_heads and head_dim must be non-zero".to_string(),
        ));
    }
    let total_head_dim = num_heads * head_dim;
    if !heads.len().is_multiple_of(total_head_dim) {
        return Err(EncoderError::InvalidTokenSequence(format!(
            "heads buffer len {} is not a multiple of num_heads ({num_heads}) * head_dim ({head_dim}) = {total_head_dim}",
            heads.len()
        )));
    }

    let is_shared = weight.len() == head_dim;
    let is_per_head = weight.len() == total_head_dim;
    if !is_shared && !is_per_head {
        return Err(EncoderError::ContractViolation(format!(
            "QK-norm weight length {} must equal head_dim ({head_dim}) or num_heads * head_dim ({total_head_dim})",
            weight.len()
        )));
    }

    let head_dim_f32 = head_dim as f32;

    for token_slice in heads.chunks_exact_mut(total_head_dim) {
        for h in 0..num_heads {
            let head_slice = &mut token_slice[h * head_dim..(h + 1) * head_dim];
            let w_slice = if is_shared {
                weight
            } else {
                &weight[h * head_dim..(h + 1) * head_dim]
            };

            let sum_sq: f32 = head_slice.iter().map(|&v| v * v).sum();
            let inv_rms = 1.0f32 / ((sum_sq / head_dim_f32) + eps).sqrt();
            for (v, &w) in head_slice.iter_mut().zip(w_slice.iter()) {
                *v = *v * inv_rms * w;
            }
        }
    }

    Ok(())
}

/// RMSNorm module holding learned weights and epsilon.
#[derive(Clone, Debug, PartialEq)]
pub struct RmsNorm {
    pub weight: Vec<f32>,
    pub eps: f32,
}

impl RmsNorm {
    pub fn new(weight: Vec<f32>, eps: f32) -> Self {
        Self { weight, eps }
    }

    pub fn forward(&self, x: &[f32]) -> Vec<f32> {
        rms_norm(x, &self.weight, self.eps)
    }

    pub fn forward_in_place(&self, x: &mut [f32]) {
        rms_norm_in_place(x, &self.weight, self.eps);
    }
}
