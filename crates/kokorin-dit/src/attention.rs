//! Block-causal attention over the joint text/image sequence.
//!
//! Port of the mask semantics in the upstream diffusers
//! implementation (`transformer_qwenimage21.py`):
//!
//! - `build_qwenimage21_block_causal_mask`: the allowed
//!   predicate is `(q_idx >= kv_idx) or same_image_block`, ANDed with
//!   `key_valid[kv_idx]` when an encoder attention mask is supplied.
//! - `QwenImage21AttnProcessor` decomposes that predicate into
//!   per-segment SDPA calls; this reference evaluates the dense predicate
//!   directly, accumulating scores and softmax in f64.
//!
//! The output projection (`to_out`) is NOT applied here — the block applies it
//! as a separate linear, matching `attn.to_out[0]` / `attn.to_out[1]`.

use crate::error::DitError;

/// Block-causal predicate for one (query, key) pair.
///
/// - `image_ids[i]` is `-1` at text positions and a unique non-negative id per
///   image block (see `JointLayout`).
/// - `key_valid[j]`, when supplied, drops padded text keys.
pub fn mask_allowed(q: usize, kv: usize, image_ids: &[i32], key_valid: Option<&[bool]>) -> bool {
    let mut allowed = q >= kv;
    if !allowed {
        let q_id = image_ids[q];
        allowed = q_id >= 0 && image_ids[kv] == q_id;
    }
    if allowed {
        if let Some(valid) = key_valid {
            allowed = valid[kv];
        }
    }
    allowed
}

/// Prefix segments `(start, end, is_text)` of equal `image_ids` runs — the
/// decomposition `_qwenimage21_prefix_segments` feeds to the SDPA processor.
/// Used by the CPU reference only to document the mask structure.
pub fn prefix_segments(image_ids: &[i32], prefix_len: usize) -> Vec<(usize, usize, bool)> {
    let mut segments = Vec::new();
    let mut start = 0usize;
    for index in 1..=prefix_len {
        if index == prefix_len || image_ids[index] != image_ids[start] {
            segments.push((start, index, image_ids[start] < 0));
            start = index;
        }
    }
    segments
}

/// Dense block-causal scaled dot-product attention over the joint sequence.
///
/// `q`, `k`, `v` are row-major `[num_tokens, hidden_dim]` head-concatenated
/// vectors (post-RMSNorm, post-RoPE). Accumulation runs in f64 so the CPU
/// reference stays below bf16 rounding noise. Returns the attention context
/// `[num_tokens, hidden_dim]` without the output projection.
#[allow(clippy::too_many_arguments)]
pub fn block_causal_attention(
    q: &[f32],
    k: &[f32],
    v: &[f32],
    num_tokens: usize,
    hidden_dim: usize,
    num_heads: usize,
    image_ids: &[i32],
    key_valid: Option<&[bool]>,
) -> Result<Vec<f32>, DitError> {
    if !hidden_dim.is_multiple_of(num_heads) {
        return Err(DitError::InvalidShape(format!(
            "hidden_dim {hidden_dim} is not a multiple of num_heads {num_heads}"
        )));
    }
    if image_ids.len() != num_tokens {
        return Err(DitError::InvalidShape(format!(
            "image_ids length {} != num_tokens {num_tokens}",
            image_ids.len()
        )));
    }
    if let Some(valid) = key_valid {
        if valid.len() != num_tokens {
            return Err(DitError::InvalidShape(format!(
                "key_valid length {} != num_tokens {num_tokens}",
                valid.len()
            )));
        }
    }
    let total = num_tokens * hidden_dim;
    if q.len() != total || k.len() != total || v.len() != total {
        return Err(DitError::InvalidShape(format!(
            "q/k/v lengths {} / {} / {} do not match {num_tokens} x {hidden_dim}",
            q.len(),
            k.len(),
            v.len()
        )));
    }

    let head_dim = hidden_dim / num_heads;
    let scale = 1.0f64 / (head_dim as f64).sqrt();
    let mut context = vec![0.0f32; total];

    for head in 0..num_heads {
        let h_off = head * head_dim;
        for i in 0..num_tokens {
            let q_off = i * hidden_dim + h_off;
            let q_slice = &q[q_off..q_off + head_dim];

            // Pass 1: scores over allowed keys (f64 dot products).
            let mut allowed_js: Vec<usize> = Vec::with_capacity(num_tokens);
            let mut scores: Vec<f64> = Vec::with_capacity(num_tokens);
            let mut max_score = f64::NEG_INFINITY;
            for j in 0..num_tokens {
                if !mask_allowed(i, j, image_ids, key_valid) {
                    continue;
                }
                let k_slice = &k[j * hidden_dim + h_off..j * hidden_dim + h_off + head_dim];
                let mut dot = 0.0f64;
                for d in 0..head_dim {
                    dot += q_slice[d] as f64 * k_slice[d] as f64;
                }
                let score = dot * scale;
                if score > max_score {
                    max_score = score;
                }
                allowed_js.push(j);
                scores.push(score);
            }

            // Pass 2: softmax and weighted value sum (f64 accumulation).
            if scores.is_empty() {
                // Fully masked query row: the oracle keeps the row (padding is
                // never fully masked in practice); emit zeros.
                continue;
            }
            let mut sum_exp = 0.0f64;
            let mut probs: Vec<f64> = Vec::with_capacity(scores.len());
            for &s in &scores {
                let p = (s - max_score).exp();
                probs.push(p);
                sum_exp += p;
            }
            let inv_sum = if sum_exp > 0.0 { 1.0 / sum_exp } else { 0.0 };

            let ctx_slice = &mut context[q_off..q_off + head_dim];
            for (d, out) in ctx_slice.iter_mut().enumerate() {
                let mut acc = 0.0f64;
                for (&p, &j) in probs.iter().zip(allowed_js.iter()) {
                    acc += p * v[j * hidden_dim + h_off + d] as f64;
                }
                *out = (acc * inv_sum) as f32;
            }
        }
    }

    Ok(context)
}
