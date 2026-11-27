//! SwiGLU Feed-Forward Network (FFN) for Qwen3-VL.
//!
//! Mathematical formulation:
//! - `gate = X @ ffn_gate^T`
//! - `up = X @ ffn_up^T`
//! - `act = silu(gate) * up = (gate / (1.0 + exp(-gate))) * up`
//! - `out = act @ ffn_down^T`

use crate::attention::linear;

/// Computes SwiGLU FFN: `down(silu(gate) * up)`.
pub fn swiglu_ffn(
    x: &[f32],
    ffn_gate: &[f32],
    ffn_up: &[f32],
    ffn_down: &[f32],
    hidden_dim: usize,
    intermediate_dim: usize,
) -> Vec<f32> {
    let gate = linear(x, ffn_gate, hidden_dim, intermediate_dim);
    let up = linear(x, ffn_up, hidden_dim, intermediate_dim);

    assert_eq!(gate.len(), up.len());
    let mut act = vec![0.0f32; gate.len()];
    for i in 0..gate.len() {
        let g = gate[i];
        let silu_g = g / (1.0f32 + (-g).exp());
        act[i] = silu_g * up[i];
    }

    linear(&act, ffn_down, intermediate_dim, hidden_dim)
}

/// SwiGLU FFN module.
#[derive(Clone, Debug, PartialEq)]
pub struct SwiGluFfn {
    pub gate_weight: Vec<f32>,
    pub up_weight: Vec<f32>,
    pub down_weight: Vec<f32>,
    pub hidden_dim: usize,
    pub intermediate_dim: usize,
}

impl SwiGluFfn {
    pub fn new(
        gate_weight: Vec<f32>,
        up_weight: Vec<f32>,
        down_weight: Vec<f32>,
        hidden_dim: usize,
        intermediate_dim: usize,
    ) -> Self {
        Self {
            gate_weight,
            up_weight,
            down_weight,
            hidden_dim,
            intermediate_dim,
        }
    }

    pub fn forward(&self, x: &[f32]) -> Vec<f32> {
        swiglu_ffn(
            x,
            &self.gate_weight,
            &self.up_weight,
            &self.down_weight,
            self.hidden_dim,
            self.intermediate_dim,
        )
    }
}
