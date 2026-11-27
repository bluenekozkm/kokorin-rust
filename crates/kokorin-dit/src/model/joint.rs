use crate::conditioning::{DitConditioning, JointLayout, IMG_TOKENS_PER_SLOT};
use crate::error::DitError;
use crate::gpu::cast_slice_bf16;
use kokorin_backend::{GpuBuffer, HipStream};

/// Host-side joint assembly: the projected VLM stream holds one row per slot,
/// vision slots included, so a text position takes the row of its own slot (`txt_proj[slot]`);
/// every image slot expands to `IMG_TOKENS_PER_SLOT` rows drawn from the projected latents in order.
pub fn assemble_joint(
    txt_proj: &[f32],
    img_proj: &[f32],
    _cond: &DitConditioning<'_>,
    layout: &JointLayout,
    _context_dim: usize,
    hidden_dim: usize,
) -> Result<Vec<f32>, DitError> {
    let txt_rows = txt_proj.len() / hidden_dim;
    if txt_rows < layout.vlm_len {
        return Err(DitError::InvalidShape(format!(
            "joint assembly needs {need} text rows (one per VLM slot, vision slots included), \
             got {txt_rows}",
            need = layout.vlm_len
        )));
    }
    let img_rows = img_proj.len() / hidden_dim;
    let image_slots = layout
        .repeats
        .iter()
        .filter(|&&r| r == IMG_TOKENS_PER_SLOT)
        .count();
    if img_rows != image_slots * IMG_TOKENS_PER_SLOT {
        return Err(DitError::InvalidShape(format!(
            "joint assembly needs {need} image rows ({image_slots} slots x {IMG_TOKENS_PER_SLOT}), \
             got {img_rows}",
            need = image_slots * IMG_TOKENS_PER_SLOT
        )));
    }

    let mut seq = vec![0.0f32; layout.seq_len * hidden_dim];
    let mut image_cursor = 0usize;
    let mut pos = 0usize;
    for (slot, &repeat) in layout.repeats.iter().enumerate() {
        if repeat == IMG_TOKENS_PER_SLOT {
            for _ in 0..IMG_TOKENS_PER_SLOT {
                let src = image_cursor * hidden_dim..(image_cursor + 1) * hidden_dim;
                let dst = pos * hidden_dim..(pos + 1) * hidden_dim;
                seq[dst].copy_from_slice(&img_proj[src]);
                image_cursor += 1;
                pos += 1;
            }
        } else {
            let src = slot * hidden_dim..(slot + 1) * hidden_dim;
            let dst = pos * hidden_dim..(pos + 1) * hidden_dim;
            seq[dst].copy_from_slice(&txt_proj[src]);
            pos += 1;
        }
    }
    debug_assert_eq!(pos, layout.seq_len);
    debug_assert_eq!(image_cursor, img_rows);
    Ok(seq)
}

/// Joint-sequence assembly in bf16 — the same slot routing as `assemble_joint`,
/// but the text rows arrive already projected and the image rows arrive as bf16,
/// avoiding an fp32 round trip.
pub(crate) fn assemble_joint_bf16(
    txt_bf16: &[half::bf16],
    img_bf16: &[half::bf16],
    layout: &JointLayout,
    hidden_dim: usize,
) -> Result<Vec<half::bf16>, DitError> {
    let txt_rows = txt_bf16.len() / hidden_dim;
    if txt_bf16.len() != txt_rows * hidden_dim {
        return Err(DitError::InvalidShape(
            "txt_bf16 must be [rows, hidden_dim]".to_string(),
        ));
    }
    let img_rows = img_bf16.len() / hidden_dim;
    if img_bf16.len() != img_rows * hidden_dim {
        return Err(DitError::InvalidShape(
            "img_bf16 must be [rows, hidden_dim]".to_string(),
        ));
    }
    let image_slots = layout
        .repeats
        .iter()
        .filter(|&&r| r == IMG_TOKENS_PER_SLOT)
        .count();
    let image_rows_needed = image_slots * IMG_TOKENS_PER_SLOT;
    if txt_rows < layout.vlm_len || img_rows != image_rows_needed {
        return Err(DitError::InvalidShape(format!(
            "joint assembly needs {need_txt} text rows (one per VLM slot, vision slots \
             included) and {image_rows_needed} image rows, got {txt_rows} and {img_rows}",
            need_txt = layout.vlm_len
        )));
    }

    let mut seq = vec![half::bf16::ZERO; layout.seq_len * hidden_dim];
    let mut image_cursor = 0usize;
    let mut pos = 0usize;
    for (slot, &repeat) in layout.repeats.iter().enumerate() {
        if repeat == IMG_TOKENS_PER_SLOT {
            for _ in 0..IMG_TOKENS_PER_SLOT {
                let src = image_cursor * hidden_dim..(image_cursor + 1) * hidden_dim;
                let dst = pos * hidden_dim..(pos + 1) * hidden_dim;
                seq[dst].copy_from_slice(&img_bf16[src]);
                image_cursor += 1;
                pos += 1;
            }
        } else {
            let src = slot * hidden_dim..(slot + 1) * hidden_dim;
            let dst = pos * hidden_dim..(pos + 1) * hidden_dim;
            seq[dst].copy_from_slice(&txt_bf16[src]);
            pos += 1;
        }
    }
    debug_assert_eq!(pos, layout.seq_len);
    debug_assert_eq!(image_cursor, img_rows);
    Ok(seq)
}

pub(crate) fn upload_bf16(
    values: &[f32],
    stream: Option<&HipStream>,
) -> Result<GpuBuffer<half::bf16>, DitError> {
    let bf16_vals = cast_slice_bf16(values);
    match stream {
        Some(s) => Ok(GpuBuffer::from_host_slice_async(&bf16_vals, s)?),
        None => Ok(GpuBuffer::from_host_slice(&bf16_vals)?),
    }
}

pub(crate) fn upload_raw_bf16(
    values: &[half::bf16],
    stream: Option<&HipStream>,
) -> Result<GpuBuffer<half::bf16>, DitError> {
    match stream {
        Some(s) => Ok(GpuBuffer::from_host_slice_async(values, s)?),
        None => Ok(GpuBuffer::from_host_slice(values)?),
    }
}

#[cfg(test)]
mod assembly_tests {
    use super::*;

    /// Two text tokens followed by four target-image tokens.
    fn layout_text2_image4() -> JointLayout {
        let mut image_pad_mask = vec![false; 2];
        image_pad_mask.extend(std::iter::repeat_n(true, 4));
        JointLayout {
            vlm_len: 2,
            target_tokens: 4,
            seq_len: 6,
            prefix_len: 2,
            image_pad_mask: image_pad_mask.clone(),
            image_ids: vec![-1, -1, 0, 0, 0, 0],
            target_token_mask: vec![false, false, true, true, true, true],
            repeats: vec![0, 0, 4],
            key_valid: None,
        }
    }

    #[test]
    fn bf16_assembly_matches_f32_assembly_routing() {
        let hidden = 4;
        let layout = layout_text2_image4();
        let txt: Vec<f32> = (0..2 * hidden).map(|i| i as f32 * 0.5 - 1.0).collect();
        let img: Vec<f32> = (0..4 * hidden).map(|i| 10.0 + i as f32).collect();
        let cond = DitConditioning {
            txt_embeddings: &txt,
            txt_attention_mask: None,
            image_pad_mask: &layout.image_pad_mask,
            img_shapes: &[(1, 2, 2)],
            latents: &img,
        };

        let reference = assemble_joint(&txt, &img, &cond, &layout, hidden, hidden)
            .expect("f32 assembly")
            .iter()
            .map(|&v| half::bf16::from_f32(v))
            .collect::<Vec<_>>();
        let got = assemble_joint_bf16(
            &cast_slice_bf16(&txt),
            &cast_slice_bf16(&img),
            &layout,
            hidden,
        )
        .expect("bf16 assembly");

        assert_eq!(got, reference);
    }

    #[test]
    fn interleaved_text_after_vision_takes_its_own_slot_row() {
        let hidden = 4;
        let repeats = vec![1, IMG_TOKENS_PER_SLOT, 1, IMG_TOKENS_PER_SLOT];
        let seq_len: usize = repeats.iter().sum();
        let mut expanded = Vec::new();
        for &r in &repeats {
            expanded.extend(std::iter::repeat_n(r == IMG_TOKENS_PER_SLOT, r));
        }
        let layout = JointLayout {
            vlm_len: 3,
            target_tokens: 4,
            seq_len,
            prefix_len: seq_len - 4,
            image_pad_mask: expanded.clone(),
            image_ids: vec![-1, 0, 0, 0, 0, -1, 1, 1, 1, 1],
            target_token_mask: [vec![false; seq_len - 4], vec![true; 4]].concat(),
            repeats,
            key_valid: None,
        };

        let txt: Vec<f32> = (0..3 * hidden)
            .map(|i| {
                let row = i / hidden;
                f32::from(i as u8) + 100.0 * row as f32
            })
            .collect();
        let img: Vec<f32> = (0..8 * hidden)
            .map(|i| {
                let row = i / hidden;
                f32::from(i as u8) + 10.0 * row as f32
            })
            .collect();
        let unexpanded = [false, true, false, true];
        let cond = DitConditioning {
            txt_embeddings: &txt,
            txt_attention_mask: None,
            image_pad_mask: &unexpanded,
            img_shapes: &[(1, 2, 2), (1, 2, 2)],
            latents: &img,
        };

        let seq = assemble_joint(&txt, &img, &cond, &layout, hidden, hidden).expect("f32 assembly");
        let row = |pos: usize| &seq[pos * hidden..(pos + 1) * hidden];
        assert_eq!(row(0), &txt[0..hidden], "slot 0 is text → txt row 0");
        assert_eq!(
            row(5),
            &txt[2 * hidden..3 * hidden],
            "slot 2 is text → its own row, txt row 2"
        );
        assert_eq!(row(1), &img[0..hidden]);
        assert_eq!(row(4), &img[3 * hidden..4 * hidden]);
        assert_eq!(row(6), &img[4 * hidden..5 * hidden]);
        assert_eq!(row(9), &img[7 * hidden..8 * hidden]);

        let seq_bf16 = assemble_joint_bf16(
            &cast_slice_bf16(&txt),
            &cast_slice_bf16(&img),
            &layout,
            hidden,
        )
        .expect("bf16 assembly");
        let expected: Vec<half::bf16> = seq.iter().map(|&v| half::bf16::from_f32(v)).collect();
        assert_eq!(seq_bf16, expected);
    }

    #[test]
    fn bf16_assembly_rejects_shape_mismatch() {
        let hidden = 4;
        let layout = layout_text2_image4();

        let txt = vec![half::bf16::ZERO; hidden];
        let img = vec![half::bf16::ZERO; 4 * hidden];
        let err = assemble_joint_bf16(&txt, &img, &layout, hidden)
            .expect_err("txt rows must cover every VLM slot");
        assert!(matches!(err, DitError::InvalidShape(_)));

        let txt = vec![half::bf16::ZERO; 2 * hidden];
        let img = vec![half::bf16::ZERO; 5 * hidden];
        let err = assemble_joint_bf16(&txt, &img, &layout, hidden)
            .expect_err("image rows must be 4 per image slot");
        assert!(matches!(err, DitError::InvalidShape(_)));
    }
}
