use crate::error::EncoderError;

/// Maximum number of learned position rows supported by the vision tower.
pub const VISION_MAX_POS_ROWS: usize = 128 * 128;

/// Folds an affine LayerNorm into the following biased GEMM at load time.
///
/// For `y = x_hat ⊙ ln_w + ln_b` and `z = y @ W^T + bias` this returns
/// `W'[n, k] = W[n, k] * ln_w[k]` and `bias'[n] = Σ_k W[n, k] * ln_b[k] + bias[n]`,
/// so `x_hat @ W'^T + bias'` equals `z` exactly (up to f32 rounding). All math
/// in f32; the caller rounds to bf16 once at upload. `weight_row_major` is the
/// GGUF row-major `[out_dim, in_dim]` matrix; `in_dim = ln_weight.len()`.
pub fn fold_ln_affine_into_gemm(
    weight_row_major: &[f32],
    gemm_bias: Option<&[f32]>,
    ln_weight: &[f32],
    ln_bias: &[f32],
) -> Result<(Vec<f32>, Vec<f32>), EncoderError> {
    let in_dim = ln_weight.len();
    if in_dim == 0 || ln_bias.len() != in_dim {
        return Err(EncoderError::ContractViolation(format!(
            "fold_ln_affine_into_gemm: ln_weight len ({in_dim}) must be non-zero and equal ln_bias len ({})",
            ln_bias.len()
        )));
    }
    if !weight_row_major.len().is_multiple_of(in_dim) {
        return Err(EncoderError::ContractViolation(format!(
            "fold_ln_affine_into_gemm: weight len {} is not a multiple of in_dim ({in_dim})",
            weight_row_major.len()
        )));
    }
    let out_dim = weight_row_major.len() / in_dim;
    if let Some(b) = gemm_bias {
        if b.len() != out_dim {
            return Err(EncoderError::ContractViolation(format!(
                "fold_ln_affine_into_gemm: bias len {} != out_dim ({out_dim})",
                b.len()
            )));
        }
    }

    let mut folded_w = vec![0.0f32; weight_row_major.len()];
    for (idx, &value) in weight_row_major.iter().enumerate() {
        folded_w[idx] = value * ln_weight[idx % in_dim];
    }
    let mut folded_bias = vec![0.0f32; out_dim];
    for r in 0..out_dim {
        let row = &weight_row_major[r * in_dim..(r + 1) * in_dim];
        let mut acc = 0.0f32;
        for k in 0..in_dim {
            acc += row[k] * ln_bias[k];
        }
        folded_bias[r] = acc + gemm_bias.map_or(0.0, |b| b[r]);
    }
    Ok((folded_w, folded_bias))
}

/// Applies the 2x2 spatial unshuffle channel permutation to a per-token LN
/// affine (merger branch 1: the norm runs over `hidden` channels BEFORE the
/// unshuffle, so its affine must be reordered into the unshuffled
/// `[4 * hidden]` column order before the column fold).
///
/// Unshuffle column `u' = s * hidden + c` carries channel `c` of source token
/// `s`, where `s` walks `(dy, dx)` in `(0,0), (0,1), (1,0), (1,1)` order —
/// exactly the order [`crate::vision::spatial_unshuffle_2x2`] concatenates
/// source tokens. All four source tokens were normalized with the same
/// per-token affine, so the permuted entries repeat the per-token vectors.
pub fn permute_ln_affine_for_unshuffle(ln_weight: &[f32], ln_bias: &[f32]) -> (Vec<f32>, Vec<f32>) {
    let hidden = ln_weight.len();
    let mut w = Vec::with_capacity(hidden * 4);
    let mut b = Vec::with_capacity(hidden * 4);
    for _dy in 0..2 {
        for _dx in 0..2 {
            w.extend_from_slice(ln_weight);
            b.extend_from_slice(ln_bias);
        }
    }
    (w, b)
}

/// Folds the temporal axis of a 5D patch-embed weight
/// `[hidden, in_channels, temporal_patch_size, ps, ps]` (row-major) into a
/// `[hidden, ps * ps * in_channels]` GEMM matrix with column order
/// `(c * ps + kh) * ps + kw` — the exact order [`crate::vision::extract_patch_matrix`]
/// produces, so one banded GEMM replaces the 5D conv.
pub fn fold_patch_embed_temporal(
    weight_row_major: &[f32],
    hidden_dim: usize,
    in_channels: usize,
    temporal_patch_size: usize,
    patch_size: usize,
) -> Result<Vec<f32>, EncoderError> {
    let expected = hidden_dim * in_channels * temporal_patch_size * patch_size * patch_size;
    if weight_row_major.len() != expected {
        return Err(EncoderError::ContractViolation(format!(
            "fold_patch_embed_temporal: weight len {} != hidden ({hidden_dim}) * in_channels ({in_channels}) * tps ({temporal_patch_size}) * ps ({patch_size})^2 = {expected}",
            weight_row_major.len()
        )));
    }
    let ps = patch_size;
    let row_len = ps * ps * in_channels;
    let mut out = vec![0.0f32; hidden_dim * row_len];
    for out_c in 0..hidden_dim {
        for c in 0..in_channels {
            for kh in 0..ps {
                for kw in 0..ps {
                    let mut acc = 0.0f32;
                    for t in 0..temporal_patch_size {
                        let w_idx =
                            (((out_c * in_channels + c) * temporal_patch_size + t) * ps + kh) * ps
                                + kw;
                        acc += weight_row_major[w_idx];
                    }
                    out[out_c * row_len + (c * ps + kh) * ps + kw] = acc;
                }
            }
        }
    }
    Ok(out)
}
