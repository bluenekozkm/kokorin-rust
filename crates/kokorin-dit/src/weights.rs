//! Non-block DiT weights (`DitWeights`) for `QwenImage21Transformer2DModel`.
//!
//! Mirrors the module inventory of the upstream diffusers
//! implementation (`transformer_qwenimage21.py`):
//!
//! - `img_in`: `Linear(in_channels * patch_size², hidden)`, patch_size = 1,
//!   bias-free → `transformer_blocks`-free name `img_in.weight`.
//! - `txt_in`: [`QwenImage21TextProjection`] — zero-centered RMS norm
//!   (`txt_in.text_norm.weight`, effective scale `weight + 1`, fp32),
//!   `in_layer` → GELU(tanh) → `out_layer`.
//! - `time_text_embed`: sinusoid over `t * time_factor` (dim 256,
//!   max_period 10000) → `linear_1` → SiLU → `linear_2`.
//! - `modulation`: shared across all blocks — `SiLU → Linear(hidden, 4*hidden)`
//!   (`modulation.1.weight`), chunked `[mod1.scale, mod1.gate, mod2.scale,
//!   mod2.gate]`.
//! - `norm_out`: scale-only AdaLN (`norm_out.linear.weight`) + affine-free
//!   LayerNorm (eps 1e-6).
//! - `proj_out`: `Linear(hidden, out_channels)`.
//!
//! All matrices are row-major `[out_features, in_features]` as returned by
//! `GgufTensor::dequant_f32()`.

use crate::error::DitError;

/// Time-sinusoid input dimension (`QwenImage21TimestepProjEmbeddings`).
pub const TIME_EMBED_DIM: usize = 256;
/// Sinusoid max period (`QwenImage21TemporalTimesteps` default).
pub const TIME_MAX_PERIOD: f32 = 10000.0;
/// Internal timestep scale: the oracle multiplies the incoming (scheduler-scaled)
/// timestep by this before the sinusoid.
pub const TIME_FACTOR: f32 = 1000.0;
/// Norm epsilon shared by block norms, QK norms, `txt_in`, and `norm_out`.
pub const DIT_EPS: f32 = 1e-6;

/// Model-global timestep conditioning: the `temb` chain and the shared
/// modulation MLP, dequantized to f32.
///
/// The 2.1 checkpoint has **no text projection** in `time_text_embed`; text
/// enters the model as tokens through `txt_in`. `temb` is therefore
/// `linear_2(silu(linear_1(sinusoid(t * TIME_FACTOR))))`.
#[derive(Clone, Debug, PartialEq)]
pub struct TimestepConditioning {
    /// `time_text_embed.timestep_embedder.linear_1.weight`: `[hidden, 256]`.
    pub time_linear_1: Vec<f32>,
    /// `time_text_embed.timestep_embedder.linear_2.weight`: `[hidden, hidden]`.
    pub time_linear_2: Vec<f32>,
    /// `modulation.1.weight`: `[4 * hidden, hidden]`, shared by all blocks.
    pub modulation: Vec<f32>,
}

impl TimestepConditioning {
    /// Strict shape check — fail loud on any mismatch, never a silent
    /// fallback.
    pub fn validate(&self, hidden_dim: usize) -> Result<(), DitError> {
        let check = |name: &str, len: usize, expected: usize| -> Result<(), DitError> {
            if len != expected {
                return Err(DitError::InvalidShape(format!(
                    "{name} has {len} values, expected {expected}"
                )));
            }
            Ok(())
        };
        check(
            "time linear_1",
            self.time_linear_1.len(),
            hidden_dim * TIME_EMBED_DIM,
        )?;
        check(
            "time linear_2",
            self.time_linear_2.len(),
            hidden_dim * hidden_dim,
        )?;
        check(
            "modulation",
            self.modulation.len(),
            4 * hidden_dim * hidden_dim,
        )
    }
}

/// Everything outside `transformer_blocks.N.*`, dequantized to f32.
#[derive(Clone, Debug)]
pub struct DitWeights {
    /// `img_in.weight`: `[hidden_dim, in_channels]`.
    pub img_in: Vec<f32>,
    /// `txt_in.text_norm.weight`: `[context_dim]`, zero-centered.
    pub txt_norm: Vec<f32>,
    /// `txt_in.in_layer.weight`: `[hidden_dim, context_dim]`.
    pub txt_in_in: Vec<f32>,
    /// `txt_in.out_layer.weight`: `[hidden_dim, hidden_dim]`.
    pub txt_in_out: Vec<f32>,
    /// `time_text_embed.timestep_embedder.linear_1.weight`: `[hidden_dim, 256]`.
    pub time_linear_1: Vec<f32>,
    /// `time_text_embed.timestep_embedder.linear_2.weight`: `[hidden_dim, hidden_dim]`.
    pub time_linear_2: Vec<f32>,
    /// `modulation.1.weight`: `[4 * hidden_dim, hidden_dim]`.
    pub modulation: Vec<f32>,
    /// `norm_out.linear.weight`: `[hidden_dim, hidden_dim]`.
    pub norm_out_linear: Vec<f32>,
    /// `proj_out.weight`: `[out_channels, hidden_dim]`.
    pub proj_out: Vec<f32>,
}

impl DitWeights {
    /// Strict shape check against the model configuration. Fails loud — a
    /// mismatched weight file must never silently fall back.
    pub fn validate(
        &self,
        hidden_dim: usize,
        in_channels: usize,
        out_channels: usize,
        context_dim: usize,
    ) -> Result<(), DitError> {
        let check = |name: &str, len: usize, expected: usize| -> Result<(), DitError> {
            if len != expected {
                return Err(DitError::InvalidShape(format!(
                    "{name} has {len} values, expected {expected}"
                )));
            }
            Ok(())
        };
        check("img_in", self.img_in.len(), hidden_dim * in_channels)?;
        check("txt_in.text_norm", self.txt_norm.len(), context_dim)?;
        check(
            "txt_in.in_layer",
            self.txt_in_in.len(),
            hidden_dim * context_dim,
        )?;
        check(
            "txt_in.out_layer",
            self.txt_in_out.len(),
            hidden_dim * hidden_dim,
        )?;
        check(
            "time linear_1",
            self.time_linear_1.len(),
            hidden_dim * TIME_EMBED_DIM,
        )?;
        check(
            "time linear_2",
            self.time_linear_2.len(),
            hidden_dim * hidden_dim,
        )?;
        check(
            "modulation",
            self.modulation.len(),
            4 * hidden_dim * hidden_dim,
        )?;
        check(
            "norm_out.linear",
            self.norm_out_linear.len(),
            hidden_dim * hidden_dim,
        )?;
        check("proj_out", self.proj_out.len(), out_channels * hidden_dim)?;
        Ok(())
    }
}
