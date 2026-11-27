//! Rotary Position Embedding (RoPE) and Multimodal RoPE (M-RoPE).
//!
//! Features:
//! - 1D text rotary embeddings (`compute_1d_rope`).
//! - 3D M-RoPE (`compute_mrope`) with interleaved temporal, height, width axes
//!   over `mrope_section` `[24, 20, 20]` summing to `head_dim / 2 = 64`.
//! - Qwen3-VL base frequency `freq_base = 5000000.0` and `head_dim = 128`.
//! - Rotary invariance: dot product of query and key depends solely on relative distance.

use crate::error::EncoderError;
use crate::mrope::MropePositionIds;

/// Configuration for Rotary Position Embedding (RoPE).
#[derive(Clone, Debug, PartialEq)]
pub struct RopeConfig {
    pub head_dim: usize,
    pub freq_base: f32,
    pub mrope_section: [usize; 3],
}

impl Default for RopeConfig {
    fn default() -> Self {
        Self {
            head_dim: 128,
            freq_base: 5000000.0,
            mrope_section: [24, 20, 20],
        }
    }
}

impl RopeConfig {
    pub fn new(head_dim: usize, freq_base: f32, mrope_section: [usize; 3]) -> Self {
        Self {
            head_dim,
            freq_base,
            mrope_section,
        }
    }

    pub fn for_head_dim(head_dim: usize, freq_base: f32) -> Self {
        let half = head_dim / 2;
        let mrope_section = if half == 64 {
            [24, 20, 20]
        } else {
            let s0 = (half * 24) / 64;
            let s1 = (half * 20) / 64;
            let s2 = half.saturating_sub(s0 + s1);
            [s0, s1, s2]
        };
        Self {
            head_dim,
            freq_base,
            mrope_section,
        }
    }

    pub fn head_dim_half(&self) -> usize {
        self.head_dim / 2
    }
}

/// Precomputes base inverse frequencies for RoPE: `1.0 / (freq_base ^ (2k / head_dim))`.
pub fn compute_inv_freq(head_dim: usize, freq_base: f32) -> Vec<f32> {
    let half_d = head_dim / 2;
    let mut inv_freq = Vec::with_capacity(half_d);
    for k in 0..half_d {
        let exponent = (2 * k) as f32 / head_dim as f32;
        inv_freq.push(1.0f32 / freq_base.powf(exponent));
    }
    inv_freq
}

/// Computes RoPE cos and sin tables for 1D text positions.
///
/// Output shape: `[seq_len, head_dim / 2]`.
pub fn compute_1d_rope(positions: &[usize], config: &RopeConfig) -> (Vec<f32>, Vec<f32>) {
    let inv_freq = compute_inv_freq(config.head_dim, config.freq_base);
    let half_d = config.head_dim / 2;
    let n = positions.len();

    let mut cos_table = Vec::with_capacity(n * half_d);
    let mut sin_table = Vec::with_capacity(n * half_d);

    for &p in positions {
        let p_f32 = p as f32;
        for &freq in &inv_freq {
            let angle = p_f32 * freq;
            cos_table.push(angle.cos());
            sin_table.push(angle.sin());
        }
    }

    (cos_table, sin_table)
}

/// Computes 3D M-RoPE cos and sin tables for interleaved multimodal token positions.
///
/// Section layout:
/// - Temporal axis (first `mrope_section[0]` frequencies)
/// - Height axis (next `mrope_section[1]` frequencies)
/// - Width axis (final `mrope_section[2]` frequencies)
///
/// When temporal == height == width (as for text tokens), this strictly produces identical
/// tables to `compute_1d_rope`.
pub fn compute_mrope(
    temporal: &[usize],
    height: &[usize],
    width: &[usize],
    config: &RopeConfig,
) -> Result<(Vec<f32>, Vec<f32>), EncoderError> {
    let n = temporal.len();
    if height.len() != n || width.len() != n {
        return Err(EncoderError::InvalidTokenSequence(format!(
            "M-RoPE coordinates length mismatch: temporal {}, height {}, width {}",
            temporal.len(),
            height.len(),
            width.len()
        )));
    }

    let half_d = config.head_dim / 2;
    let section_sum: usize = config.mrope_section.iter().sum();
    if section_sum != half_d {
        return Err(EncoderError::ContractViolation(format!(
            "mrope_section sum ({section_sum}) != head_dim / 2 ({half_d})"
        )));
    }

    let inv_freq = compute_inv_freq(config.head_dim, config.freq_base);

    let mut cos_table = Vec::with_capacity(n * half_d);
    let mut sin_table = Vec::with_capacity(n * half_d);

    let sec0 = config.mrope_section[0];
    let sec1 = config.mrope_section[1];
    let sec2 = config.mrope_section[2];

    for i in 0..n {
        let t_val = temporal[i] as f32;
        let h_val = height[i] as f32;
        let w_val = width[i] as f32;

        // Axis 0: temporal
        for &freq in &inv_freq[0..sec0] {
            let angle = t_val * freq;
            cos_table.push(angle.cos());
            sin_table.push(angle.sin());
        }

        // Axis 1: height
        for &freq in &inv_freq[sec0..sec0 + sec1] {
            let angle = h_val * freq;
            cos_table.push(angle.cos());
            sin_table.push(angle.sin());
        }

        // Axis 2: width
        for &freq in &inv_freq[sec0 + sec1..sec0 + sec1 + sec2] {
            let angle = w_val * freq;
            cos_table.push(angle.cos());
            sin_table.push(angle.sin());
        }
    }

    Ok((cos_table, sin_table))
}

/// Helper for `MropePositionIds`.
pub fn compute_mrope_from_ids(
    ids: &MropePositionIds,
    config: &RopeConfig,
) -> Result<(Vec<f32>, Vec<f32>), EncoderError> {
    compute_mrope(&ids.temporal, &ids.height, &ids.width, config)
}

/// Applies RoPE rotation in-place to a single head vector of length `head_dim`.
///
/// `cos_slice` and `sin_slice` have length `head_dim / 2`.
/// Rotation formula:
/// `head[k] = head[k] * cos[k] - head[k + half] * sin[k]`
/// `head[k + half] = head[k] * sin[k] + head[k + half] * cos[k]`
pub fn apply_rope_to_head(head: &mut [f32], cos_slice: &[f32], sin_slice: &[f32]) {
    let half_d = cos_slice.len();
    assert_eq!(head.len(), half_d * 2);
    for k in 0..half_d {
        let c = cos_slice[k];
        let s = sin_slice[k];
        let v0 = head[k];
        let v1 = head[k + half_d];
        head[k] = v0 * c - v1 * s;
        head[k + half_d] = v0 * s + v1 * c;
    }
}

/// Applies RoPE to all Q and K heads for all tokens in a sequence.
pub fn apply_rope(
    q: &mut [f32],
    k: &mut [f32],
    num_heads_q: usize,
    num_heads_k: usize,
    head_dim: usize,
    cos_table: &[f32],
    sin_table: &[f32],
) {
    let half_d = head_dim / 2;
    let q_dim = num_heads_q * head_dim;
    let k_dim = num_heads_k * head_dim;

    let seq_len = q.len() / q_dim;
    assert_eq!(k.len(), seq_len * k_dim);

    for t in 0..seq_len {
        let rope_offset = t * half_d;
        let cos_slice = &cos_table[rope_offset..rope_offset + half_d];
        let sin_slice = &sin_table[rope_offset..rope_offset + half_d];

        // Rotate Q heads
        let q_token_offset = t * q_dim;
        for h in 0..num_heads_q {
            let offset = q_token_offset + h * head_dim;
            apply_rope_to_head(&mut q[offset..offset + head_dim], cos_slice, sin_slice);
        }

        // Rotate K heads
        let k_token_offset = t * k_dim;
        for h in 0..num_heads_k {
            let offset = k_token_offset + h * head_dim;
            apply_rope_to_head(&mut k[offset..offset + head_dim], cos_slice, sin_slice);
        }
    }
}
