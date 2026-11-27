//! Qwen3-VL Transformer Block (`Qwen3VlLmBlock`).
//!
//! Evaluates:
//! 1. `h = attn_norm(x)`
//! 2. `attn = Attention(h)`
//! 3. `x = x + attn` (residual)
//! 4. `h = ffn_norm(x)`
//! 5. `ffn = SwiGLU_FFN(h)`
//! 6. `x = x + ffn` (residual)

use crate::attention::attention_gqa;
use crate::error::EncoderError;
use crate::ffn::swiglu_ffn;
use crate::rmsnorm::rms_norm;

/// Single Transformer block of Qwen3-VL Text Encoder LM.
#[derive(Clone, Debug)]
pub struct Qwen3VlLmBlock {
    pub block_idx: usize,
    pub attn_norm_weight: Vec<f32>,
    pub attn_q_weight: Vec<f32>,
    pub attn_k_weight: Vec<f32>,
    pub attn_v_weight: Vec<f32>,
    pub attn_out_weight: Vec<f32>,
    pub attn_q_norm_weight: Option<Vec<f32>>,
    pub attn_k_norm_weight: Option<Vec<f32>>,
    pub ffn_norm_weight: Vec<f32>,
    pub ffn_gate_weight: Vec<f32>,
    pub ffn_up_weight: Vec<f32>,
    pub ffn_down_weight: Vec<f32>,
    pub hidden_dim: usize,
    pub num_heads: usize,
    pub num_kv_heads: usize,
    pub head_dim: usize,
    pub intermediate_dim: usize,
    pub eps: f32,
}

impl Qwen3VlLmBlock {
    pub fn forward(
        &self,
        x: &[f32],
        seq_len: usize,
        cos_table: &[f32],
        sin_table: &[f32],
        attention_mask: Option<&[bool]>,
        is_causal: bool,
    ) -> Result<Vec<f32>, EncoderError> {
        let expected_len = seq_len * self.hidden_dim;
        if x.len() != expected_len {
            return Err(EncoderError::InvalidTokenSequence(format!(
                "input x length {} != seq_len ({seq_len}) * hidden_dim ({}) = {expected_len}",
                x.len(),
                self.hidden_dim
            )));
        }

        // 1. Attention RMSNorm
        let h_norm = rms_norm(x, &self.attn_norm_weight, self.eps);

        // 2. Multi-Head Attention (with QK-norm & RoPE)
        let attn_out = attention_gqa(
            &h_norm,
            &self.attn_q_weight,
            &self.attn_k_weight,
            &self.attn_v_weight,
            &self.attn_out_weight,
            self.attn_q_norm_weight.as_deref(),
            self.attn_k_norm_weight.as_deref(),
            cos_table,
            sin_table,
            seq_len,
            self.hidden_dim,
            self.num_heads,
            self.num_kv_heads,
            self.head_dim,
            self.eps,
            attention_mask,
            is_causal,
        )?;

        // 3. First Residual: x_res = x + attn_out
        let mut x_res = Vec::with_capacity(expected_len);
        for i in 0..expected_len {
            x_res.push(x[i] + attn_out[i]);
        }

        // 4. FFN RMSNorm
        let ffn_norm = rms_norm(&x_res, &self.ffn_norm_weight, self.eps);

        // 5. SwiGLU FFN
        let ffn_out = swiglu_ffn(
            &ffn_norm,
            &self.ffn_gate_weight,
            &self.ffn_up_weight,
            &self.ffn_down_weight,
            self.hidden_dim,
            self.intermediate_dim,
        );

        // 6. Second Residual: out = x_res + ffn_out
        let mut out = Vec::with_capacity(expected_len);
        for i in 0..expected_len {
            out.push(x_res[i] + ffn_out[i]);
        }

        Ok(out)
    }
}
