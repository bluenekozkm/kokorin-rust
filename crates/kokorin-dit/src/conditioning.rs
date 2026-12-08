//! Joint text/image conditioning for `QwenImage21Transformer2DModel`.
//!
//! This is the Rust counterpart of the sequence construction in the
//! upstream diffusers implementation (`transformer_qwenimage21.py`,
//! `forward` and `build_token_metadata`).
//!
//! The vision-language encoder reserves one slot per 2x2 group of latent
//! tokens; the transformer expands every slot four-fold before dropping the
//! packed latents into it. The target image's slots are appended by the
//! pipeline, so `image_pad_mask` covers `L_vlm + T/4` slots and the expanded
//! joint sequence has `text + 4 * (vision slots) + T` tokens.

use crate::error::DitError;

/// Number of latent tokens represented by one vision-language image slot.
pub const IMG_TOKENS_PER_SLOT: usize = 4;

/// Inputs of one DiT forward pass, in the exact layout diffusers expects.
#[derive(Clone, Copy, Debug)]
pub struct DitConditioning<'a> {
    /// Joint text+vision embeddings from the encoder, row-major
    /// `[vlm_len, context_dim]` (last hidden state *before* the final
    /// RMSNorm).
    pub txt_embeddings: &'a [f32],
    /// Optional encoder attention mask over the VLM sequence, `[vlm_len]`.
    /// `None` means every text token is a valid key.
    pub txt_attention_mask: Option<&'a [bool]>,
    /// `True` at vision slots over the VLM sequence, plus one appended slot
    /// per 2x2 group of target latents. Length `vlm_len + target_tokens / 4`.
    pub image_pad_mask: &'a [bool],
    /// Per-image `(frame, height, width)` in latent tokens: condition images
    /// first, target image last.
    pub img_shapes: &'a [(usize, usize, usize)],
    /// Packed latents `[sum(frame*height*width), in_channels]`, condition
    /// images first, target image last (spatial row-major, channel last).
    pub latents: &'a [f32],
}

/// Number of prefix rows SHARED between the positive and negative (CFG)
/// conditioning of one denoise job (P3): the text rows before the first
/// reference image plus every reference-image row plus the separator text
/// slots between reference images — all prompt-independent by the encoder
/// template, so the pos and neg forwards compute bit-identical rows here.
/// The trailing text after the last reference image is the only part that
/// differs between pos and neg. `None` when the conditioning carries no
/// reference image (nothing to share).
pub fn shared_prefix_rows(cond: &DitConditioning<'_>) -> Option<usize> {
    let block_lengths: Vec<usize> = cond
        .img_shapes
        .iter()
        .map(|&(frame, height, width)| {
            frame
                .saturating_mul(height)
                .saturating_mul(width)
        })
        .collect();
    // The target image is the LAST block; its slots are appended after the
    // VLM sequence, so the VLM part is the mask minus the target slots.
    let target_tokens = *block_lengths.last()?;
    let target_slots = target_tokens / IMG_TOKENS_PER_SLOT;
    let vlm_len = cond.image_pad_mask.len().checked_sub(target_slots)?;
    if vlm_len == 0 {
        return None;
    }
    shared_prefix_slot_rows(&cond.image_pad_mask[..vlm_len])
}

/// Slot-mask level of [`shared_prefix_rows`]: rows up to and including the
/// last image slot of an encoder VLM slot mask (the mask BEFORE the appended
/// target slots — the same region the denoise-phase ledger counts prefix
/// rows over). `None` when the mask carries no image slot.
pub fn shared_prefix_slot_rows(image_pad_mask: &[bool]) -> Option<usize> {
    // Last image slot — everything up to and including it is prompt-
    // independent (template preamble + reference images + separators).
    let last_image_slot = image_pad_mask.iter().rposition(|&is_img| is_img)?;
    let mut rows = 0usize;
    for &is_img in &image_pad_mask[..=last_image_slot] {
        rows += if is_img { IMG_TOKENS_PER_SLOT } else { 1 };
    }
    Some(rows)
}

/// Derived sequence metadata for one forward pass.
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct JointLayout {
    /// Number of tokens in the encoder sequence.
    pub vlm_len: usize,
    /// Number of latent tokens of the target image.
    pub target_tokens: usize,
    /// Number of tokens of the joint sequence fed to the transformer.
    pub seq_len: usize,
    /// Tokens `[0, prefix_len)` are text + condition images and modulate from
    /// `t = 0`; tokens `[prefix_len, seq_len)` are the target image.
    pub prefix_len: usize,
    /// Expanded image mask, `true` at every image token.
    pub image_pad_mask: Vec<bool>,
    /// `-1` at text positions, a unique non-negative block id per image block.
    pub image_ids: Vec<i32>,
    /// `true` at the target image's tokens (the last image block).
    pub target_token_mask: Vec<bool>,
    /// Per-slot repeat count over `L_vlm + T/4` slots.
    pub repeats: Vec<usize>,
    /// Optional key-validity mask over the joint sequence.
    pub key_valid: Option<Vec<bool>>,
}

impl JointLayout {
    /// Builds and validates the layout.
    ///
    /// `in_channels` is only used to validate the packed latent length.
    pub fn build(cond: &DitConditioning<'_>, in_channels: usize) -> Result<Self, DitError> {
        if cond.img_shapes.is_empty() {
            return Err(DitError::InvalidShape(
                "img_shapes must contain at least the target image".to_string(),
            ));
        }
        if cond.image_pad_mask.is_empty() {
            return Err(DitError::InvalidShape(
                "image_pad_mask must cover the VLM sequence plus target slots".to_string(),
            ));
        }

        let block_lengths: Vec<usize> = cond
            .img_shapes
            .iter()
            .map(|&(frame, height, width)| {
                if frame == 0 || height == 0 || width == 0 {
                    Err(DitError::InvalidShape(format!(
                        "img_shapes entry ({frame}, {height}, {width}) must be non-zero"
                    )))
                } else {
                    Ok(frame * height * width)
                }
            })
            .collect::<Result<_, _>>()?;

        let image_tokens: usize = block_lengths.iter().sum();
        if image_tokens * in_channels != cond.latents.len() {
            return Err(DitError::InvalidShape(format!(
                "packed latents have {} values but img_shapes account for {} tokens x {} channels",
                cond.latents.len(),
                image_tokens,
                in_channels
            )));
        }

        let target_tokens = *block_lengths.last().expect("non-empty");
        if !target_tokens.is_multiple_of(IMG_TOKENS_PER_SLOT) {
            return Err(DitError::InvalidShape(format!(
                "target image has {target_tokens} latent tokens, not a multiple of {IMG_TOKENS_PER_SLOT}"
            )));
        }
        let target_slots = target_tokens / IMG_TOKENS_PER_SLOT;

        // `image_pad_mask` covers the VLM sequence plus the appended target
        // slots. Split the two so the VLM part can be validated on its own.
        let mask_len = cond.image_pad_mask.len();
        if mask_len < target_slots {
            return Err(DitError::InvalidShape(format!(
                "image_pad_mask has {mask_len} slots, fewer than the {target_slots} target slots"
            )));
        }
        let vlm_len = mask_len - target_slots;
        if vlm_len == 0 {
            return Err(DitError::InvalidShape(
                "image_pad_mask leaves no room for the VLM sequence".to_string(),
            ));
        }
        if cond.txt_embeddings.is_empty() || !cond.txt_embeddings.len().is_multiple_of(vlm_len) {
            return Err(DitError::InvalidShape(format!(
                "txt_embeddings length {} is not a multiple of vlm_len {vlm_len}",
                cond.txt_embeddings.len()
            )));
        }
        if let Some(mask) = cond.txt_attention_mask {
            if mask.len() != vlm_len {
                return Err(DitError::InvalidShape(format!(
                    "txt_attention_mask length {} != vlm_len {vlm_len}",
                    mask.len()
                )));
            }
        }

        let repeats: Vec<usize> = cond
            .image_pad_mask
            .iter()
            .map(|&is_image| if is_image { IMG_TOKENS_PER_SLOT } else { 1 })
            .collect();
        let seq_len: usize = repeats.iter().sum();
        if seq_len <= target_tokens {
            return Err(DitError::InvalidShape(format!(
                "joint sequence ({seq_len}) must be longer than the target image ({target_tokens})"
            )));
        }
        let prefix_len = seq_len - target_tokens;

        // Expanded mask, exactly `repeat_interleave(img_mask, repeats)`.
        let mut expanded = Vec::with_capacity(seq_len);
        for (&is_image, &count) in cond.image_pad_mask.iter().zip(repeats.iter()) {
            expanded.extend(std::iter::repeat_n(is_image, count));
        }
        debug_assert_eq!(expanded.len(), seq_len);

        let image_positions: Vec<usize> = expanded
            .iter()
            .enumerate()
            .filter_map(|(i, &is_image)| is_image.then_some(i))
            .collect();
        if image_positions.len() != image_tokens {
            return Err(DitError::InvalidShape(format!(
                "img_shapes account for {image_tokens} image tokens but the expanded mask marks {}",
                image_positions.len()
            )));
        }

        // Unique id per image block, assigned from the block lengths (not from
        // runs of `true` bits: adjacent condition images stay separate blocks).
        let mut image_ids = vec![-1i32; seq_len];
        let mut cursor = 0usize;
        for (block_id, &len) in block_lengths.iter().enumerate() {
            for &pos in &image_positions[cursor..cursor + len] {
                image_ids[pos] = block_id as i32;
            }
            cursor += len;
        }

        let mut target_token_mask = vec![false; seq_len];
        for &pos in &image_positions[image_tokens - target_tokens..] {
            target_token_mask[pos] = true;
        }

        // Text positions of the joint sequence line up, in order, with the
        // non-image positions of the VLM sequence (the two are interleaved).
        let key_valid = cond.txt_attention_mask.map(|vlm_mask| {
            let mut joint = vec![true; seq_len];
            let mut vlm_text = vlm_mask
                .iter()
                .enumerate()
                .filter(|(i, _)| !cond.image_pad_mask[*i])
                .map(|(_, &valid)| valid);
            for (pos, &is_image) in expanded.iter().enumerate() {
                if !is_image {
                    if let Some(valid) = vlm_text.next() {
                        joint[pos] = valid;
                    }
                }
            }
            joint
        });

        Ok(Self {
            vlm_len,
            target_tokens,
            seq_len,
            prefix_len,
            image_pad_mask: expanded,
            image_ids,
            target_token_mask,
            repeats,
            key_valid,
        })
    }

    /// Number of encoder slots that are vision slots.
    pub fn vision_slots(&self) -> usize {
        self.image_pad_mask[..self.prefix_len]
            .iter()
            .filter(|&&is_image| is_image)
            .count()
            / IMG_TOKENS_PER_SLOT
    }
}
