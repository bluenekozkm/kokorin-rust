use crate::error::EncoderError;
use serde::{Deserialize, Serialize};

/// 3-tensor output contract of the Qwen-Image-2.1 Text & Vision Encoder.
///
/// Encapsulates:
/// 1. `embeds`: joint text+vision hidden states of the last block BEFORE final RMSNorm, shape `[batch, seq_len, hidden_dim]`.
/// 2. `attention_mask`: boolean mask indicating valid tokens (true for active, false for padded), shape `[batch, seq_len]`.
/// 3. `image_pad_mask`: boolean mask where true indicates vision / image tokens, shape `[batch, seq_len]`.
#[derive(Clone, Debug, PartialEq, Serialize, Deserialize)]
pub struct EncoderOutput {
    pub embeds: Vec<f32>,
    pub attention_mask: Vec<bool>,
    pub image_pad_mask: Vec<bool>,
    pub batch: usize,
    pub seq_len: usize,
    pub hidden_dim: usize,
}

impl EncoderOutput {
    pub fn new(
        embeds: Vec<f32>,
        attention_mask: Vec<bool>,
        image_pad_mask: Vec<bool>,
        batch: usize,
        seq_len: usize,
        hidden_dim: usize,
    ) -> Result<Self, EncoderError> {
        if batch == 0 || seq_len == 0 || hidden_dim == 0 {
            return Err(EncoderError::ContractViolation(
                "batch, seq_len, and hidden_dim must be non-zero".to_string(),
            ));
        }

        let expected_embeds = batch * seq_len * hidden_dim;
        if embeds.len() != expected_embeds {
            return Err(EncoderError::ContractViolation(format!(
                "embeds length {} != batch ({batch}) * seq_len ({seq_len}) * hidden_dim ({hidden_dim}) = {expected_embeds}",
                embeds.len()
            )));
        }

        let expected_mask = batch * seq_len;
        if attention_mask.len() != expected_mask {
            return Err(EncoderError::ContractViolation(format!(
                "attention_mask length {} != batch * seq_len = {expected_mask}",
                attention_mask.len()
            )));
        }

        if image_pad_mask.len() != expected_mask {
            return Err(EncoderError::ContractViolation(format!(
                "image_pad_mask length {} != batch * seq_len = {expected_mask}",
                image_pad_mask.len()
            )));
        }

        Ok(Self {
            embeds,
            attention_mask,
            image_pad_mask,
            batch,
            seq_len,
            hidden_dim,
        })
    }

    /// Number of valid active tokens for a given batch element.
    pub fn active_tokens(&self, batch_idx: usize) -> usize {
        let start = batch_idx * self.seq_len;
        let end = start + self.seq_len;
        self.attention_mask[start..end]
            .iter()
            .filter(|&&m| m)
            .count()
    }

    /// Number of vision tokens for a given batch element.
    pub fn vision_tokens(&self, batch_idx: usize) -> usize {
        let start = batch_idx * self.seq_len;
        let end = start + self.seq_len;
        self.image_pad_mask[start..end]
            .iter()
            .filter(|&&m| m)
            .count()
    }

    /// Expands `image_pad_mask` by a given factor (e.g. 4 for the 2x2 latent token contract).
    pub fn expanded_image_pad_mask(&self, factor: usize) -> Vec<bool> {
        let mut expanded = Vec::with_capacity(self.image_pad_mask.len() * factor);
        for &m in &self.image_pad_mask {
            for _ in 0..factor {
                expanded.push(m);
            }
        }
        expanded
    }

    /// Expands `image_pad_mask` by 4x for the 2x2 latent token contract.
    pub fn expanded_image_pad_mask_x4(&self) -> Vec<bool> {
        self.expanded_image_pad_mask(4)
    }

    /// Drops the first `drop_count` tokens from the output contract (e.g. system prompt tokens).
    pub fn drop_tokens(&mut self, drop_count: usize) -> Result<(), EncoderError> {
        if drop_count > self.seq_len {
            return Err(EncoderError::ContractViolation(format!(
                "Cannot drop {drop_count} tokens from sequence of length {}",
                self.seq_len
            )));
        }
        if self.batch != 1 {
            return Err(EncoderError::ContractViolation(
                "drop_tokens currently only supported for batch size 1".to_string(),
            ));
        }
        self.seq_len -= drop_count;
        self.embeds.drain(..drop_count * self.hidden_dim);
        self.attention_mask.drain(..drop_count);
        self.image_pad_mask.drain(..drop_count);
        Ok(())
    }
}
