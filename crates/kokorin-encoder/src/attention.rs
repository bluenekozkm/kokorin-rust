//! Grouped Query Attention (GQA) with QK-Norm and RoPE for Qwen3-VL.
//!
//! Features:
//! - GQA 4:1 (32 Q heads, 8 KV heads, head_dim = 128).
//! - QK-Norm: RMSNorm on query and key representations using `attn_q_norm` and `attn_k_norm`.
//! - RoPE rotary embedding application before attention score computation.
//! - Causal and padding attention mask support.
//! - Numerically stable softmax with scale factor `1.0 / sqrt(head_dim)`.
//! - Out linear projection `attn_out`.

use crate::error::EncoderError;
use crate::rmsnorm::qk_norm;
use crate::rope::apply_rope;

/// Standard matrix multiplication for linear layers: `Y = X @ W^T`.
///
/// `x` has shape `[N, in_features]`.
/// `weight` has shape `[out_features, in_features]` (row-major).
/// Returns `y` of shape `[N, out_features]`.
pub fn linear(x: &[f32], weight: &[f32], in_features: usize, out_features: usize) -> Vec<f32> {
    assert_eq!(
        weight.len(),
        out_features * in_features,
        "weight len ({}) must equal out_features ({out_features}) * in_features ({in_features})",
        weight.len()
    );
    assert_eq!(
        x.len() % in_features,
        0,
        "x len ({}) must be a multiple of in_features ({in_features})",
        x.len()
    );
    let n = x.len() / in_features;
    let mut out = vec![0.0f32; n * out_features];

    for seq in 0..n {
        let x_slice = &x[seq * in_features..(seq + 1) * in_features];
        let out_slice = &mut out[seq * out_features..(seq + 1) * out_features];

        for (out_val, w_row) in out_slice.iter_mut().zip(weight.chunks_exact(in_features)) {
            let mut sum = 0.0f32;
            for j in 0..in_features {
                sum += x_slice[j] * w_row[j];
            }
            *out_val = sum;
        }
    }
    out
}

/// Computes Grouped Query Attention (GQA) with QK-Norm and RoPE.
#[allow(clippy::too_many_arguments)]
pub fn attention_gqa(
    x: &[f32],
    w_q: &[f32],
    w_k: &[f32],
    w_v: &[f32],
    w_out: &[f32],
    w_q_norm: Option<&[f32]>,
    w_k_norm: Option<&[f32]>,
    cos_table: &[f32],
    sin_table: &[f32],
    seq_len: usize,
    hidden_dim: usize,
    num_q_heads: usize,
    num_kv_heads: usize,
    head_dim: usize,
    eps: f32,
    attention_mask: Option<&[bool]>,
    is_causal: bool,
) -> Result<Vec<f32>, EncoderError> {
    if seq_len == 0 || num_q_heads == 0 || num_kv_heads == 0 || head_dim == 0 {
        return Err(EncoderError::InvalidTokenSequence(
            "seq_len, num_q_heads, num_kv_heads, and head_dim must be non-zero".to_string(),
        ));
    }
    if !num_q_heads.is_multiple_of(num_kv_heads) {
        return Err(EncoderError::ContractViolation(format!(
            "num_q_heads ({num_q_heads}) must be a multiple of num_kv_heads ({num_kv_heads}) for GQA"
        )));
    }

    let q_dim = num_q_heads * head_dim;
    let kv_dim = num_kv_heads * head_dim;

    // 1. Project Q, K, V
    let q = linear(x, w_q, hidden_dim, q_dim);
    let k = linear(x, w_k, hidden_dim, kv_dim);
    let v = linear(x, w_v, hidden_dim, kv_dim);

    let context = attention_gqa_context_from_qkv(
        q,
        k,
        &v,
        w_q_norm,
        w_k_norm,
        cos_table,
        sin_table,
        seq_len,
        num_q_heads,
        num_kv_heads,
        head_dim,
        eps,
        attention_mask,
        is_causal,
    )?;

    // Output projection
    Ok(linear(&context, w_out, q_dim, hidden_dim))
}

/// Scaled Dot-Product Attention context computation with GQA, QK-Norm, and RoPE from pre-projected Q, K, V.
#[allow(clippy::too_many_arguments)]
pub fn attention_gqa_context_from_qkv(
    mut q: Vec<f32>,
    mut k: Vec<f32>,
    v: &[f32],
    w_q_norm: Option<&[f32]>,
    w_k_norm: Option<&[f32]>,
    cos_table: &[f32],
    sin_table: &[f32],
    seq_len: usize,
    num_q_heads: usize,
    num_kv_heads: usize,
    head_dim: usize,
    eps: f32,
    attention_mask: Option<&[bool]>,
    is_causal: bool,
) -> Result<Vec<f32>, EncoderError> {
    if !num_q_heads.is_multiple_of(num_kv_heads) {
        return Err(EncoderError::ContractViolation(format!(
            "num_q_heads ({num_q_heads}) must be a multiple of num_kv_heads ({num_kv_heads}) for GQA"
        )));
    }

    let q_dim = num_q_heads * head_dim;
    let kv_dim = num_kv_heads * head_dim;
    let gqa_ratio = num_q_heads / num_kv_heads;

    // 1. QK-Norm (RMSNorm per head before RoPE)
    if let Some(q_norm_w) = w_q_norm {
        qk_norm(&mut q, q_norm_w, num_q_heads, head_dim, eps)?;
    }
    if let Some(k_norm_w) = w_k_norm {
        qk_norm(&mut k, k_norm_w, num_kv_heads, head_dim, eps)?;
    }

    // 2. Apply RoPE
    apply_rope(
        &mut q,
        &mut k,
        num_q_heads,
        num_kv_heads,
        head_dim,
        cos_table,
        sin_table,
    );

    // 3. Scaled Dot-Product Attention with GQA
    let scale = 1.0f32 / (head_dim as f32).sqrt();
    let mut context = vec![0.0f32; seq_len * q_dim];

    for qh in 0..num_q_heads {
        let kvh = qh / gqa_ratio;

        for i in 0..seq_len {
            let q_offset = i * q_dim + qh * head_dim;
            let q_slice = &q[q_offset..q_offset + head_dim];

            // Compute attention logits for token i
            let mut scores = Vec::with_capacity(seq_len);
            let mut max_score = f32::NEG_INFINITY;

            for j in 0..seq_len {
                // Causal masking
                if is_causal && j > i {
                    scores.push(f32::NEG_INFINITY);
                    continue;
                }

                // Attention mask: 1D (per key token) or 2D (query, key pair)
                if let Some(mask) = attention_mask {
                    let is_active = if mask.len() == seq_len {
                        mask[j]
                    } else if mask.len() == seq_len * seq_len {
                        mask[i * seq_len + j]
                    } else {
                        true
                    };

                    if !is_active {
                        scores.push(f32::NEG_INFINITY);
                        continue;
                    }
                }

                let k_offset = j * kv_dim + kvh * head_dim;
                let k_slice = &k[k_offset..k_offset + head_dim];

                let mut dot = 0.0f32;
                for d in 0..head_dim {
                    dot += q_slice[d] * k_slice[d];
                }
                let score = dot * scale;
                if score > max_score {
                    max_score = score;
                }
                scores.push(score);
            }

            // Numerically stable softmax
            let mut sum_exp = 0.0f32;
            let mut probs = Vec::with_capacity(seq_len);
            for &s in &scores {
                if s == f32::NEG_INFINITY {
                    probs.push(0.0f32);
                } else {
                    let exp_val = (s - max_score).exp();
                    probs.push(exp_val);
                    sum_exp += exp_val;
                }
            }

            let inv_sum = if sum_exp > 0.0 {
                1.0f32 / sum_exp
            } else {
                0.0f32
            };
            for p in &mut probs {
                *p *= inv_sum;
            }

            // Accumulate weighted V
            let ctx_offset = i * q_dim + qh * head_dim;
            let ctx_slice = &mut context[ctx_offset..ctx_offset + head_dim];

            for (j, &prob) in probs.iter().enumerate() {
                if prob == 0.0 {
                    continue;
                }
                let v_offset = j * kv_dim + kvh * head_dim;
                let v_slice = &v[v_offset..v_offset + head_dim];
                for d in 0..head_dim {
                    ctx_slice[d] += prob * v_slice[d];
                }
            }
        }
    }

    Ok(context)
}

/// Self-contained QwenAttention module.
#[derive(Clone, Debug)]
pub struct QwenAttention {
    pub w_q: Vec<f32>,
    pub w_k: Vec<f32>,
    pub w_v: Vec<f32>,
    pub w_out: Vec<f32>,
    pub w_q_norm: Option<Vec<f32>>,
    pub w_k_norm: Option<Vec<f32>>,
    pub hidden_dim: usize,
    pub num_q_heads: usize,
    pub num_kv_heads: usize,
    pub head_dim: usize,
    pub eps: f32,
}

impl QwenAttention {
    pub fn forward(
        &self,
        x: &[f32],
        cos_table: &[f32],
        sin_table: &[f32],
        seq_len: usize,
        attention_mask: Option<&[bool]>,
        is_causal: bool,
    ) -> Result<Vec<f32>, EncoderError> {
        attention_gqa(
            x,
            &self.w_q,
            &self.w_k,
            &self.w_v,
            &self.w_out,
            self.w_q_norm.as_deref(),
            self.w_k_norm.as_deref(),
            cos_table,
            sin_table,
            seq_len,
            self.hidden_dim,
            self.num_q_heads,
            self.num_kv_heads,
            self.head_dim,
            self.eps,
            attention_mask,
            is_causal,
        )
    }
}
