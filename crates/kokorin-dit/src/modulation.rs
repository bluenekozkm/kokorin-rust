//! Timestep embedding and shared block modulation (Qwen-Image-2.1).
//!
//! Port of `QwenImage21TimestepProjEmbeddings` + the shared `modulation` MLP
//! in `transformer_qwenimage21.py`:
//!
//! - Sinusoid over `time_factor * timestep` (dim 256, max_period 10000),
//!   layout `cat(cos, sin)` with frequencies `max_period^(-k/half)`.
//! - temb = `linear_2(silu(linear_1(emb)))`, no biases.
//! - With `causal_condition` (always on here) the timestep vector gains a
//!   trailing `t = 0` row; the modulation MLP runs on both rows and
//!   `_select_modulation_rows` sends target-image tokens to the sampled row
//!   and everything else to the trailing `t = 0` row.
//! - `modulation = Linear(4*hidden, hidden)(silu(temb))` chunked
//!   `[scale_attn, gate_attn, scale_mlp, gate_mlp]`; gates are tanh'd in the
//!   block (`gate.tanh() * delta`).

use crate::block::linear;

/// Shared modulation parameters for all blocks, both timestep rows.
///
/// Every field is `[2 * hidden_dim]`, laid out `[row0, row1]`:
/// `row0` is the sampled-timestep row (target-image tokens) and `row1` the
/// `t = 0` row (text + condition-image tokens). `scale_*` are used as
/// `x * (1 + scale)`; `gate_*` are pre-`tanh`'d.
#[derive(Clone, Debug, PartialEq)]
pub struct ModulationParams {
    pub scale_attn: Vec<f32>,
    pub gate_attn: Vec<f32>,
    pub scale_mlp: Vec<f32>,
    pub gate_mlp: Vec<f32>,
}

impl ModulationParams {
    /// Neutral modulation: scale = 0, gate = 1 (post-tanh), both rows.
    pub fn identity(hidden_dim: usize) -> Self {
        Self {
            scale_attn: vec![0.0f32; 2 * hidden_dim],
            gate_attn: vec![1.0f32; 2 * hidden_dim],
            scale_mlp: vec![0.0f32; 2 * hidden_dim],
            gate_mlp: vec![1.0f32; 2 * hidden_dim],
        }
    }

    /// The sampled-timestep (`row0`) slice of a `2 * hidden_dim` row vector.
    pub fn row0(scale_or_gate: &[f32], hidden_dim: usize) -> &[f32] {
        &scale_or_gate[..hidden_dim]
    }
}

/// Applies row-selected modulation `y = x * (1 + scale_row)` on the CPU.
///
/// `scale2` is `[2 * hidden_dim]` laid out `[row0, row1]`. Tokens with index
/// `< split` read `row1` (the `t = 0` row); tokens `>= split` read `row0`.
/// This mirrors `_select_modulation_rows(params, target_token_mask)` where the
/// target tokens are contiguous at the sequence end (`split = prefix_len`).
pub fn apply_modulation_rows(
    x: &[f32],
    scale2: &[f32],
    split: usize,
    hidden_dim: usize,
) -> Vec<f32> {
    assert_eq!(scale2.len(), 2 * hidden_dim, "scale2 must hold two rows");
    assert_eq!(
        x.len() % hidden_dim,
        0,
        "x len must be a multiple of hidden_dim"
    );

    let mut out = vec![0.0f32; x.len()];
    for (i, &xi) in x.iter().enumerate() {
        let tok = i / hidden_dim;
        let d = i % hidden_dim;
        let row = if tok < split { hidden_dim } else { 0 };
        out[i] = xi * (1.0f32 + scale2[row + d]);
    }
    out
}

/// Applies row-selected gated residual `x += gate_row * delta` (gate pre-tanh'd).
pub fn apply_gate_residual_rows(
    x: &mut [f32],
    gate2: &[f32],
    split: usize,
    delta: &[f32],
    hidden_dim: usize,
) {
    assert_eq!(gate2.len(), 2 * hidden_dim, "gate2 must hold two rows");
    assert_eq!(x.len(), delta.len());
    assert_eq!(x.len() % hidden_dim, 0);

    for (i, &d) in delta.iter().enumerate() {
        let tok = i / hidden_dim;
        let row = if tok < split { hidden_dim } else { 0 };
        x[i] += gate2[row + (i % hidden_dim)] * d;
    }
}

/// Sinusoidal timestep embedding matching `QwenImage21TemporalTimesteps`.
///
/// Input timesteps are already scaled by `time_factor` by the caller. Output
/// has shape `[timesteps.len() * dim]` with layout `cat(cos, sin)`.
pub fn sinusoidal_timestep_embedding(timesteps: &[f32], dim: usize, max_period: f32) -> Vec<f32> {
    assert!(dim.is_multiple_of(2), "dim must be even");
    let half_dim = dim / 2;
    let mut freqs = Vec::with_capacity(half_dim);
    for i in 0..half_dim {
        freqs.push(max_period.powf(-(i as f32) / (half_dim as f32)));
    }

    let mut embeddings = Vec::with_capacity(timesteps.len() * dim);
    for &t in timesteps {
        for &freq in &freqs {
            embeddings.push((t * freq).cos());
        }
        for &freq in &freqs {
            embeddings.push((t * freq).sin());
        }
    }
    embeddings
}

/// temb = `linear_2(silu(linear_1(sinusoid(t * time_factor))))`, no biases.
#[allow(clippy::too_many_arguments)]
pub fn compute_timestep_embedding(
    timestep: f32,
    time_linear_1: &[f32],
    time_linear_2: &[f32],
    hidden_dim: usize,
    time_embed_dim: usize,
    max_period: f32,
    time_factor: f32,
) -> Vec<f32> {
    let emb = sinusoidal_timestep_embedding(&[timestep * time_factor], time_embed_dim, max_period);
    let hidden = linear(&emb, time_linear_1, time_embed_dim, hidden_dim);
    let act: Vec<f32> = hidden.iter().map(|&v| silu(v)).collect();
    linear(&act, time_linear_2, hidden_dim, hidden_dim)
}

/// SiLU `x * sigmoid(x)`.
pub fn silu(x: f32) -> f32 {
    x / (1.0f32 + (-x).exp())
}

/// Runs the shared modulation MLP on one timestep row and returns
/// `[scale_attn, tanh(gate_attn), scale_mlp, tanh(gate_mlp)]`.
///
/// Single-row building block of [`compute_modulation_params`].
pub fn compute_modulation_row(
    temb: &[f32],
    modulation_weight: &[f32],
    hidden_dim: usize,
) -> (Vec<f32>, Vec<f32>, Vec<f32>, Vec<f32>) {
    assert_eq!(temb.len(), hidden_dim);
    assert_eq!(modulation_weight.len(), 4 * hidden_dim * hidden_dim);

    let act: Vec<f32> = temb.iter().map(|&v| silu(v)).collect();
    let row = linear(&act, modulation_weight, hidden_dim, 4 * hidden_dim);

    let scale_attn = row[0..hidden_dim].to_vec();
    let gate_attn = row[hidden_dim..2 * hidden_dim]
        .iter()
        .map(|&g| g.tanh())
        .collect();
    let scale_mlp = row[2 * hidden_dim..3 * hidden_dim].to_vec();
    let gate_mlp = row[3 * hidden_dim..4 * hidden_dim]
        .iter()
        .map(|&g| g.tanh())
        .collect();
    (scale_attn, gate_attn, scale_mlp, gate_mlp)
}

/// One modulation row: the four chunks `[scale_attn, gate_attn, scale_mlp,
/// gate_mlp]`, each `hidden_dim` values long, gates post-tanh — one row of
/// what [`compute_modulation_params`] produces per timestep row.
#[derive(Clone, Debug, PartialEq)]
pub struct ModRow {
    pub scale_attn: Vec<f32>,
    pub gate_attn: Vec<f32>,
    pub scale_mlp: Vec<f32>,
    pub gate_mlp: Vec<f32>,
}

/// Job-invariant head constants: the temb(0) row and its modulation row.
///
/// Both depend only on the head weights (`time_linear_1/2`, `modulation`),
/// which never change after model construction — LoRA only touches blocks.
/// Computing them once per model removes the t=0 work (sinusoid + the two
/// temb GEMVs + half of the shared modulation MLP) from every denoise step
/// and every cfg forward; the head runs while the GPU is idle, so the host
/// saving lands directly on wall time.
#[derive(Clone, Debug)]
pub struct HeadConsts {
    /// temb(0) row (`hidden_dim` values).
    pub temb_zero: Vec<f32>,
    /// Modulation row of temb(0) — the `t = 0` half of `ModulationParams`.
    pub mod_zero: ModRow,
}

impl HeadConsts {
    /// Computes the constant head rows from the head weights. Mirrors the
    /// per-step head computation exactly, with `t = 0` fixed.
    pub fn new(weights: &crate::weights::DitWeights, config: &crate::model::DitConfig) -> Self {
        let temb_zero = compute_timestep_embedding(
            0.0,
            &weights.time_linear_1,
            &weights.time_linear_2,
            config.hidden_dim,
            config.time_embed_dim,
            config.time_max_period,
            config.time_factor,
        );
        let (scale_attn, gate_attn, scale_mlp, gate_mlp) =
            compute_modulation_row(&temb_zero, &weights.modulation, config.hidden_dim);
        Self {
            temb_zero,
            mod_zero: ModRow {
                scale_attn,
                gate_attn,
                scale_mlp,
                gate_mlp,
            },
        }
    }

    /// Full [`ModulationParams`] for a sampled-timestep temb row: row0 from
    /// `temb_t`, row1 the cached `t = 0` row — identical to
    /// `compute_modulation_params(temb_t, &self.temb_zero, ...)`.
    pub fn modulation_params(
        &self,
        temb_t: &[f32],
        modulation_weight: &[f32],
        hidden_dim: usize,
    ) -> ModulationParams {
        let (scale_attn0, gate_attn0, scale_mlp0, gate_mlp0) =
            compute_modulation_row(temb_t, modulation_weight, hidden_dim);
        let mut out = ModulationParams {
            scale_attn: Vec::with_capacity(2 * hidden_dim),
            gate_attn: Vec::with_capacity(2 * hidden_dim),
            scale_mlp: Vec::with_capacity(2 * hidden_dim),
            gate_mlp: Vec::with_capacity(2 * hidden_dim),
        };
        out.scale_attn.extend_from_slice(&scale_attn0);
        out.scale_attn.extend_from_slice(&self.mod_zero.scale_attn);
        out.gate_attn.extend_from_slice(&gate_attn0);
        out.gate_attn.extend_from_slice(&self.mod_zero.gate_attn);
        out.scale_mlp.extend_from_slice(&scale_mlp0);
        out.scale_mlp.extend_from_slice(&self.mod_zero.scale_mlp);
        out.gate_mlp.extend_from_slice(&gate_mlp0);
        out.gate_mlp.extend_from_slice(&self.mod_zero.gate_mlp);
        out
    }
}

/// Runs the shared modulation MLP on both timestep rows and lays out the
/// per-block parameters.
///
/// `temb_rows = [temb(t), temb(0)]`. For each row: `silu` → `modulation`
/// linear → chunks `[scale_attn, gate_attn, scale_mlp, gate_mlp]`. Gates are
/// tanh'd up front so the GPU row kernels can consume them directly.
pub fn compute_modulation_params(
    temb_t: &[f32],
    temb_zero: &[f32],
    modulation_weight: &[f32],
    hidden_dim: usize,
) -> ModulationParams {
    assert_eq!(temb_t.len(), hidden_dim);
    assert_eq!(temb_zero.len(), hidden_dim);
    assert_eq!(modulation_weight.len(), 4 * hidden_dim * hidden_dim);

    let rows =
        [temb_t, temb_zero].map(|temb| compute_modulation_row(temb, modulation_weight, hidden_dim));

    let mut scale_attn = Vec::with_capacity(2 * hidden_dim);
    let mut gate_attn = Vec::with_capacity(2 * hidden_dim);
    let mut scale_mlp = Vec::with_capacity(2 * hidden_dim);
    let mut gate_mlp = Vec::with_capacity(2 * hidden_dim);
    for (s_a, g_a, s_m, g_m) in rows {
        scale_attn.extend_from_slice(&s_a);
        gate_attn.extend_from_slice(&g_a);
        scale_mlp.extend_from_slice(&s_m);
        gate_mlp.extend_from_slice(&g_m);
    }

    ModulationParams {
        scale_attn,
        gate_attn,
        scale_mlp,
        gate_mlp,
    }
}
