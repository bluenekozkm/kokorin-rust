//! DiT Transformer Block matching `QwenImage21TransformerBlock`.
//!
//! The block is single-stream and holds **no** norms of
//! its own beyond the affine-free LayerNorms:
//!
//! - `img_norm1` / `img_norm2`: `LayerNorm(dim, eps=1e-6, elementwise_affine=False)`.
//! - Modulation is shared across blocks (`ModulationParams`), row-selected per
//!   token: `normed * (1 + scale_row)`, residual `x + tanh(gate_row) * delta`.
//! - Attention: bias-free `to_q/to_k/to_v`, per-head `RMSNorm(128, eps=1e-6)`
//!   with a plain (non-zero-centered) weight, then adjacent-pair RoPE, then
//!   block-causal attention, then `to_out = [Linear, Dropout(0)]`.
//! - `img_mlp`: SwiGLU `out(silu(gate_layer(x)) * proj(x))`.

use crate::attention::block_causal_attention;
use crate::conditioning::JointLayout;
use crate::error::DitError;
use crate::modulation::{apply_gate_residual_rows, apply_modulation_rows, silu, ModulationParams};
use crate::rope::RopeTables;
use crate::streaming::DitBlockTensors;
use crate::weights::DIT_EPS;

/// Standard matrix multiplication for linear layers: `Y = X @ W^T`.
///
/// `x` has shape `[N, in_features]`.
/// `weight` has shape `[out_features, in_features]`.
/// Returns `y` of shape `[N, out_features]`.
pub fn linear(x: &[f32], weight: &[f32], in_features: usize, out_features: usize) -> Vec<f32> {
    assert_eq!(
        weight.len(),
        out_features * in_features,
        "weight len must equal out_features * in_features"
    );
    assert_eq!(
        x.len() % in_features,
        0,
        "x len must be a multiple of in_features"
    );
    let n = x.len() / in_features;
    let mut out = vec![0.0f32; n * out_features];

    for seq in 0..n {
        let x_offset = seq * in_features;
        let out_offset = seq * out_features;
        let x_slice = &x[x_offset..x_offset + in_features];

        for i in 0..out_features {
            let w_offset = i * in_features;
            out[out_offset + i] = dot(x_slice, &weight[w_offset..w_offset + in_features]);
        }
    }
    out
}

/// Dot product of two equal-length slices.
///
/// Eight independent partial accumulators break the serial reduction chain
/// so the loop vectorizes (and at worst interleaves scalar FMAs); the final
/// fold is a fixed-order horizontal sum plus the scalar tail. Reassociation
/// changes the low-order bits relative to a plain left-to-right sum — every
/// consumer compares with tolerances.
fn dot(x: &[f32], w: &[f32]) -> f32 {
    assert_eq!(x.len(), w.len());
    let mut acc = [0.0f32; 8];
    let n8 = x.len() / 8;
    for c in 0..n8 {
        let b = c * 8;
        acc[0] += x[b] * w[b];
        acc[1] += x[b + 1] * w[b + 1];
        acc[2] += x[b + 2] * w[b + 2];
        acc[3] += x[b + 3] * w[b + 3];
        acc[4] += x[b + 4] * w[b + 4];
        acc[5] += x[b + 5] * w[b + 5];
        acc[6] += x[b + 6] * w[b + 6];
        acc[7] += x[b + 7] * w[b + 7];
    }
    let mut total =
        acc[0] + acc[1] + acc[2] + acc[3] + acc[4] + acc[5] + acc[6] + acc[7];
    let tail = n8 * 8;
    for j in tail..x.len() {
        total += x[j] * w[j];
    }
    total
}

/// Affine-free LayerNorm over rows of `hidden_dim`: `(x - mean) / std`.
pub fn layer_norm(x: &[f32], hidden_dim: usize, eps: f32) -> Vec<f32> {
    assert_eq!(
        x.len() % hidden_dim,
        0,
        "x len must be a multiple of hidden_dim"
    );
    let n = x.len() / hidden_dim;
    let mut out = vec![0.0f32; x.len()];

    for row in 0..n {
        let x_slice = &x[row * hidden_dim..(row + 1) * hidden_dim];
        let out_slice = &mut out[row * hidden_dim..(row + 1) * hidden_dim];

        let mean: f32 = x_slice.iter().sum::<f32>() / (hidden_dim as f32);
        let var: f32 = x_slice
            .iter()
            .map(|&v| (v - mean) * (v - mean))
            .sum::<f32>()
            / (hidden_dim as f32);
        let inv_std = 1.0f32 / (var + eps).sqrt();

        for d in 0..hidden_dim {
            out_slice[d] = (x_slice[d] - mean) * inv_std;
        }
    }
    out
}

/// RMSNorm `y = x * rrms * weight` applied in-place to every row of length
/// `weight.len()`. This is the plain (non-zero-centered) `RMSNorm` the oracle
/// uses for the QK heads.
pub fn rms_norm_rows(x: &mut [f32], weight: &[f32], eps: f32) {
    let d = weight.len();
    assert_eq!(x.len() % d, 0, "x len must be a multiple of weight len");
    for row in 0..(x.len() / d) {
        let slice = &mut x[row * d..(row + 1) * d];
        let sum_sq: f32 = slice.iter().map(|&v| v * v).sum();
        let inv_rms = 1.0f32 / ((sum_sq / (d as f32)) + eps).sqrt();
        for (xi, &wi) in slice.iter_mut().zip(weight.iter()) {
            *xi *= inv_rms * wi;
        }
    }
}

/// Zero-centered RMSNorm `y = x * rrms * (weight + 1)` computed in fp32
/// (`QwenImage21ZeroCenterRMSNorm`, used by `txt_in.text_norm`).
pub fn rms_norm_zero_centered(x: &[f32], weight: &[f32], eps: f32) -> Vec<f32> {
    let d = weight.len();
    assert_eq!(x.len() % d, 0, "x len must be a multiple of weight len");
    let mut out = vec![0.0f32; x.len()];

    for row in 0..(x.len() / d) {
        let x_slice = &x[row * d..(row + 1) * d];
        let out_slice = &mut out[row * d..(row + 1) * d];
        let sum_sq: f32 = x_slice.iter().map(|&v| v * v).sum();
        let inv_rms = 1.0f32 / ((sum_sq / (d as f32)) + eps).sqrt();
        for (i, &xi) in x_slice.iter().enumerate() {
            out_slice[i] = xi * inv_rms * (weight[i] + 1.0f32);
        }
    }
    out
}

/// GELU with the tanh approximation (`nn.GELU(approximate="tanh")`).
pub fn gelu_tanh(x: f32) -> f32 {
    0.5 * x * (1.0 + tanh_approx(x))
}

fn tanh_approx(x: f32) -> f32 {
    let inner = 0.797_884_6 * (x + 0.044715f32 * x * x * x);
    inner.tanh()
}

/// Applies adjacent-pair RoPE to every token/head of a `[tokens, hidden]`
/// tensor in place (matches `apply_rotary_emb_qwen(..., use_real=False)`).
pub fn apply_rope_heads(x: &mut [f32], tables: &RopeTables, num_tokens: usize, num_heads: usize) {
    let head_dim = x.len() / num_tokens / num_heads;
    debug_assert_eq!(tables.half_dim * 2, head_dim);
    for tok in 0..num_tokens {
        let cos = tables.cos_row(tok);
        let sin = tables.sin_row(tok);
        for head in 0..num_heads {
            let off = tok * num_heads * head_dim + head * head_dim;
            crate::rope::apply_rope_pairs(&mut x[off..off + head_dim], cos, sin);
        }
    }
}

/// SwiGLU MLP: `out(silu(gate_layer(x)) * proj(x))`.
pub fn swiglu_mlp(
    x: &[f32],
    gate_weight: &[f32],
    proj_weight: &[f32],
    out_weight: &[f32],
    hidden_dim: usize,
    intermediate_dim: usize,
) -> Vec<f32> {
    let gate = linear(x, gate_weight, hidden_dim, intermediate_dim);
    let up = linear(x, proj_weight, hidden_dim, intermediate_dim);

    assert_eq!(gate.len(), up.len());
    let hidden: Vec<f32> = gate
        .iter()
        .zip(up.iter())
        .map(|(&g, &u)| silu(g) * u)
        .collect();

    linear(&hidden, out_weight, intermediate_dim, hidden_dim)
}

/// One transformer block of the DiT graph.
pub struct DitBlock<'a> {
    pub tensors: &'a DitBlockTensors,
    pub hidden_dim: usize,
    pub num_heads: usize,
    pub head_dim: usize,
    pub intermediate_dim: usize,
}

impl<'a> DitBlock<'a> {
    pub fn new(
        tensors: &'a DitBlockTensors,
        hidden_dim: usize,
        num_heads: usize,
    ) -> Result<Self, DitError> {
        if num_heads == 0 || !hidden_dim.is_multiple_of(num_heads) {
            return Err(DitError::InvalidShape(format!(
                "hidden_dim {hidden_dim} must be a non-zero multiple of num_heads {num_heads}"
            )));
        }
        let head_dim = hidden_dim / num_heads;
        if tensors.q_norm.len() != head_dim || tensors.k_norm.len() != head_dim {
            return Err(DitError::InvalidShape(format!(
                "block {} q_norm/k_norm lengths {} / {} must equal head_dim {head_dim}",
                tensors.block_idx,
                tensors.q_norm.len(),
                tensors.k_norm.len()
            )));
        }
        let intermediate_dim = tensors.mlp_gate.len() / hidden_dim;
        if intermediate_dim == 0 || tensors.mlp_gate.len() != intermediate_dim * hidden_dim {
            return Err(DitError::InvalidShape(format!(
                "block {} mlp_gate length {} is incompatible with hidden_dim {hidden_dim}",
                tensors.block_idx,
                tensors.mlp_gate.len()
            )));
        }

        Ok(Self {
            tensors,
            hidden_dim,
            num_heads,
            head_dim,
            intermediate_dim,
        })
    }

    /// Forward pass through the block in-place on joint-sequence tokens
    /// `x` (`[num_tokens * hidden_dim]`).
    pub fn forward(
        &self,
        x: &mut [f32],
        mod_params: &ModulationParams,
        rope: &RopeTables,
        layout: &JointLayout,
    ) -> Result<(), DitError> {
        let num_tokens = x.len() / self.hidden_dim;
        if !x.len().is_multiple_of(self.hidden_dim) {
            return Err(DitError::InvalidShape(format!(
                "x length {} is not a multiple of hidden_dim {}",
                x.len(),
                self.hidden_dim
            )));
        }
        if rope.half_dim * 2 != self.head_dim {
            return Err(DitError::InvalidShape(format!(
                "rope half_dim {} must equal head_dim / 2 {}",
                rope.half_dim,
                self.head_dim / 2
            )));
        }
        if layout.seq_len != num_tokens {
            return Err(DitError::InvalidShape(format!(
                "layout seq_len {} does not match x token count {num_tokens}",
                layout.seq_len
            )));
        }

        let split = layout.prefix_len;

        // 1. img_norm1 (affine-free LayerNorm) + row-selected modulation.
        let normed_attn = layer_norm(x, self.hidden_dim, DIT_EPS);
        let mod_attn_in =
            apply_modulation_rows(&normed_attn, &mod_params.scale_attn, split, self.hidden_dim);

        // 2. QKV projections (bias-free).
        let mut q = linear(
            &mod_attn_in,
            &self.tensors.attn_q,
            self.hidden_dim,
            self.hidden_dim,
        );
        let mut k = linear(
            &mod_attn_in,
            &self.tensors.attn_k,
            self.hidden_dim,
            self.hidden_dim,
        );
        let v = linear(
            &mod_attn_in,
            &self.tensors.attn_v,
            self.hidden_dim,
            self.hidden_dim,
        );

        // 3. Per-head QK RMSNorm (plain weight) then adjacent-pair RoPE.
        rms_norm_rows(&mut q, &self.tensors.q_norm, DIT_EPS);
        rms_norm_rows(&mut k, &self.tensors.k_norm, DIT_EPS);
        apply_rope_heads(&mut q, rope, num_tokens, self.num_heads);
        apply_rope_heads(&mut k, rope, num_tokens, self.num_heads);

        // 4. Block-causal attention, then to_out projection.
        let context = block_causal_attention(
            &q,
            &k,
            &v,
            num_tokens,
            self.hidden_dim,
            self.num_heads,
            &layout.image_ids,
            layout.key_valid.as_deref(),
        )?;
        let attn_out = linear(
            &context,
            &self.tensors.attn_out,
            self.hidden_dim,
            self.hidden_dim,
        );

        // 5. Gated attention residual (gate pre-tanh'd).
        apply_gate_residual_rows(x, &mod_params.gate_attn, split, &attn_out, self.hidden_dim);

        // 6. img_norm2 + modulation + SwiGLU MLP + gated residual.
        let normed_ffn = layer_norm(x, self.hidden_dim, DIT_EPS);
        let mod_ffn_in =
            apply_modulation_rows(&normed_ffn, &mod_params.scale_mlp, split, self.hidden_dim);
        let ffn_out = swiglu_mlp(
            &mod_ffn_in,
            &self.tensors.mlp_gate,
            &self.tensors.mlp_proj,
            &self.tensors.mlp_out,
            self.hidden_dim,
            self.intermediate_dim,
        );
        apply_gate_residual_rows(x, &mod_params.gate_mlp, split, &ffn_out, self.hidden_dim);

        Ok(())
    }
}
