//! Unit + integration tests for the QwenImage21 DiT parity graph.
//!
//! The CPU reference (`DitModel::forward`) is the oracle implementation; the
//! deterministic non-zero dummy GGUF (`kokorin_gguf::testutil`) guards against
//! numerically vacuous parity tests.

use kokorin_dit::{
    apply_gate_residual_rows, apply_lora, apply_modulation_rows, block_causal_attention,
    build_rope_tables, compute_modulation_params, compute_timestep_embedding, gelu_tanh,
    layer_norm, mask_allowed, rms_norm_zero_centered, silu, sinusoidal_timestep_embedding,
    swiglu_mlp, BlockStreamer, DitBlock, DitBlockTensors, DitConditioning, DitConfig, DitError,
    DitModel, DitWeights, HeadConsts, JointLayout, LoraLayer, ModulationParams, RopeTables,
    TIME_EMBED_DIM, TIME_FACTOR, TIME_MAX_PERIOD,
};
use kokorin_gguf::testutil::{create_dummy_dit_gguf, create_dummy_dit_gguf_q8_blocks};
use kokorin_gguf::GgufFile;
use std::io::Write;

fn write_temp_gguf(bytes: &[u8]) -> tempfile::NamedTempFile {
    let mut tmp = tempfile::NamedTempFile::new().expect("create tempfile");
    tmp.write_all(bytes).expect("write bytes");
    tmp
}

/// Tiny test config over the parity graph: hidden 64, 2 heads (head_dim 32),
/// axes [4, 14, 14] summing to 32, 2 blocks, intermediate 128.
fn tiny_config() -> DitConfig {
    DitConfig {
        hidden_dim: 64,
        num_blocks: 2,
        num_heads: 2,
        head_dim: 32,
        in_channels: 64,
        out_channels: 64,
        context_dim: 64,
        axes_dims: [4, 14, 14],
        theta: 10000.0,
        time_embed_dim: TIME_EMBED_DIM,
        time_max_period: TIME_MAX_PERIOD,
        time_factor: TIME_FACTOR,
    }
}

fn open_dummy_dit(
    num_blocks: usize,
    hidden_dim: usize,
    num_heads: usize,
) -> tempfile::NamedTempFile {
    write_temp_gguf(&create_dummy_dit_gguf(
        num_blocks,
        hidden_dim,
        num_heads,
        hidden_dim * 2,
        64,
    ))
}

// ---------------------------------------------------------------------------
// layout_t2i
// ---------------------------------------------------------------------------

#[test]
fn layout_t2i() {
    let vlm_len = 3usize;
    let (hh, ww) = (2usize, 2usize);
    let target_tokens = hh * ww;
    let context_dim = 8usize;

    let txt = vec![0.1f32; vlm_len * context_dim];
    let mut mask = vec![false; vlm_len];
    mask.extend(std::iter::repeat_n(true, target_tokens / 4));
    let latents = vec![0.0f32; target_tokens * 64];

    let cond = DitConditioning {
        txt_embeddings: &txt,
        txt_attention_mask: None,
        image_pad_mask: &mask,
        img_shapes: &[(1, hh, ww)],
        latents: &latents,
    };
    let layout = JointLayout::build(&cond, 64).expect("t2i layout");

    // Expansion: every text slot stays one token, every target slot ×4.
    assert_eq!(layout.repeats, vec![1, 1, 1, 4]);
    assert_eq!(layout.seq_len, vlm_len + target_tokens);
    assert_eq!(layout.image_pad_mask.len(), layout.seq_len);
    assert_eq!(
        layout.image_pad_mask.iter().filter(|&&b| b).count(),
        target_tokens
    );
    // prefix_len == L_vlm.
    assert_eq!(layout.prefix_len, vlm_len);
    assert_eq!(layout.vlm_len, vlm_len);
    // Image ids: text is -1, the single target block gets id 0.
    assert!(layout.image_ids[..vlm_len].iter().all(|&id| id == -1));
    assert!(layout.image_ids[vlm_len..].iter().all(|&id| id == 0));
    // Target mask covers exactly the T trailing tokens (all image here).
    assert_eq!(
        layout.target_token_mask.iter().filter(|&&b| b).count(),
        target_tokens
    );
    assert!(layout.target_token_mask.iter().skip(vlm_len).all(|&b| b));
    assert_eq!(layout.target_tokens, target_tokens);
    assert!(layout.key_valid.is_none());
}

// ---------------------------------------------------------------------------
// layout_edit_two_refs
// ---------------------------------------------------------------------------

#[test]
fn layout_edit_two_refs() {
    // Two adjacent condition images (no text between them) must stay separate
    // blocks: ids come from img_shapes, not from runs of `true` bits.
    let ref_tokens = 4usize; // (1, 2, 2) each → one vision slot each
    let target_tokens = 4usize;
    let context_dim = 8usize;

    // VLM sequence: text, ref1 slot, ref2 slot (contiguous image slots).
    let mut vlm_mask = vec![false];
    vlm_mask.extend(std::iter::repeat_n(true, ref_tokens / 4));
    vlm_mask.extend(std::iter::repeat_n(true, ref_tokens / 4));
    // Appended target slots.
    let mut mask = vlm_mask.clone();
    mask.extend(std::iter::repeat_n(true, target_tokens / 4));
    let vlm_len = vlm_mask.len();

    let txt = vec![0.0f32; vlm_len * context_dim];
    let latents = vec![0.0f32; (ref_tokens * 2 + target_tokens) * 64];
    let cond = DitConditioning {
        txt_embeddings: &txt,
        txt_attention_mask: None,
        image_pad_mask: &mask,
        img_shapes: &[(1, 2, 2), (1, 2, 2), (1, 2, 2)],
        latents: &latents,
    };
    let layout = JointLayout::build(&cond, 64).expect("edit layout");

    // Expanded mask: text=1, ref1 slot=4, ref2 slot=4, target slot=4.
    assert_eq!(layout.repeats, vec![1, 4, 4, 4]);
    assert_eq!(layout.seq_len, 1 + 4 + 4 + 4);
    assert_eq!(layout.prefix_len, layout.seq_len - target_tokens);
    assert_eq!(layout.vlm_len, vlm_len);

    // Block ids: ref1 = 0, ref2 = 1 even though their `true` runs are
    // adjacent; target block = 2 only on the last block.
    let ids: Vec<i32> = layout.image_ids.clone();
    assert_eq!(ids[0], -1);
    assert!(ids[1..1 + 4].iter().all(|&id| id == 0));
    assert!(ids[1 + 4..1 + 8].iter().all(|&id| id == 1));
    assert!(ids[layout.seq_len - target_tokens..]
        .iter()
        .all(|&id| id == 2));
    assert_eq!(
        layout.target_token_mask.iter().filter(|&&b| b).count(),
        target_tokens
    );
    // Only the last block is the target.
    assert!(layout
        .target_token_mask
        .iter()
        .enumerate()
        .all(|(pos, &t)| t == (layout.image_ids[pos] == 2)));
    assert_eq!(layout.vision_slots(), 2);
}

#[test]
fn layout_edit_three_refs_heterogeneous_grids() {
    // References resized to different aspects yield different slot counts per
    // block; ids and the target mask must still line up (the CLI edit route's
    // joint layout: one img_shapes block per reference, target last).
    let context_dim = 8usize;
    let img_shapes = [(1usize, 2, 4), (1, 4, 2), (1, 2, 2), (1, 8, 8)];
    let ref_tokens: usize = img_shapes[..3].iter().map(|&(f, h, w)| f * h * w).sum();
    let target_tokens: usize = img_shapes[3].0 * img_shapes[3].1 * img_shapes[3].2;

    // VLM slots: one text slot, then per-ref slots (tokens / 4) = 2, 2, 1.
    let mut mask = vec![false];
    for &(f, h, w) in &img_shapes[..3] {
        mask.extend(std::iter::repeat_n(true, (f * h * w) / 4));
    }
    let vlm_len = mask.len();
    mask.extend(std::iter::repeat_n(true, target_tokens / 4));

    let txt = vec![0.0f32; vlm_len * context_dim];
    let latents = vec![0.0f32; (ref_tokens + target_tokens) * 64];
    let cond = DitConditioning {
        txt_embeddings: &txt,
        txt_attention_mask: None,
        image_pad_mask: &mask,
        img_shapes: &img_shapes,
        latents: &latents,
    };
    let layout = JointLayout::build(&cond, 64).expect("heterogeneous layout");

    // seq = 1 text token + (2+2+2+1... slots x4) + 64 target tokens.
    let expanded_image_tokens: usize = img_shapes.iter().map(|&(f, h, w)| f * h * w).sum();
    assert_eq!(layout.seq_len, 1 + expanded_image_tokens);
    assert_eq!(layout.prefix_len, layout.seq_len - target_tokens);
    assert_eq!(layout.vlm_len, vlm_len);
    assert_eq!(layout.vision_slots(), 5);

    let image_positions: Vec<usize> = layout
        .image_pad_mask
        .iter()
        .enumerate()
        .filter_map(|(pos, &is_image)| is_image.then_some(pos))
        .collect();
    assert_eq!(image_positions.len(), expanded_image_tokens);

    // Block ids follow img_shapes order, not the adjacent true-bit runs.
    let mut cursor = 0usize;
    for (block_id, &(f, h, w)) in img_shapes.iter().enumerate() {
        let len = f * h * w;
        assert!(
            image_positions[cursor..cursor + len]
                .iter()
                .all(|&p| layout.image_ids[p] == block_id as i32),
            "block {block_id} ids"
        );
        cursor += len;
    }
    assert!(layout.image_ids[0] == -1);
    assert!(layout
        .image_ids
        .iter()
        .enumerate()
        .all(|(pos, &id)| id == -1 || layout.image_pad_mask[pos]));
    // Only the last block is the target.
    assert!(layout
        .target_token_mask
        .iter()
        .enumerate()
        .all(|(pos, &t)| t == (layout.image_ids[pos] == 3)));
}

#[test]
fn layout_rejects_inconsistent_shapes() {
    let txt = vec![0.0f32; 3 * 8];
    let mask = vec![false, false, false, true];
    // img_shapes accounts for 4 tokens but latents hold 8.
    let latents = vec![0.0f32; 8 * 64];
    let cond = DitConditioning {
        txt_embeddings: &txt,
        txt_attention_mask: None,
        image_pad_mask: &mask,
        img_shapes: &[(1, 2, 2)],
        latents: &latents,
    };
    assert!(matches!(
        JointLayout::build(&cond, 64),
        Err(DitError::InvalidShape(_))
    ));

    // Expanded mask marks 4 image tokens but img_shapes claims 9.
    let latents = vec![0.0f32; 9 * 64];
    let cond = DitConditioning {
        latents: &latents,
        img_shapes: &[(1, 3, 3)],
        ..cond
    };
    assert!(matches!(
        JointLayout::build(&cond, 64),
        Err(DitError::InvalidShape(_))
    ));
}

#[test]
fn layout_key_valid_maps_text_slots() {
    // VLM sequence: image slot (ref1), padded text token. Then one appended
    // target slot. The padded text token must be excluded as a key.
    let vlm_mask = vec![true, false]; // padded text at VLM slot 1
    let mask = vec![true, false, true]; // last slot is the target slot
    let txt = vec![0.0f32; 2 * 8];
    let latents = vec![0.0f32; (4 + 4) * 64]; // ref1 + target blocks
    let cond = DitConditioning {
        txt_embeddings: &txt,
        txt_attention_mask: Some(&vlm_mask),
        image_pad_mask: &mask,
        img_shapes: &[(1, 2, 2), (1, 2, 2)],
        latents: &latents,
    };
    let layout = JointLayout::build(&cond, 64).expect("layout");
    let valid = layout.key_valid.expect("key_valid present");
    assert_eq!(valid.len(), layout.seq_len);
    // Joint text position (index 4) inherits the VLM mask bit for slot 1.
    assert!(!valid[4]);
    // Image keys are always valid.
    assert!(valid[..4].iter().all(|&v| v));
    assert!(valid[5..].iter().all(|&v| v));
}

// ---------------------------------------------------------------------------
// rope_positions
// ---------------------------------------------------------------------------

#[test]
fn rope_positions() {
    // 2 text tokens followed by a (1, 2, 3) image block.
    // Frame: text 0..2, block frozen at 2. Position advances by max(2,3)=3.
    // Centred grid: h in -1..1, w in -1..2.
    let mask: Vec<bool> = vec![false, false, true, true, true, true, true, true];
    let tables = build_rope_tables(&[(1, 2, 3)], &mask, [16, 56, 56], 10000.0).expect("rope");
    assert_eq!(tables.half_dim, 8 + 28 + 28);
    assert_eq!(tables.cos.len(), 8 * tables.half_dim);

    // The first frequency of every axis is theta^0 = 1, so cos(row[0]) reveals
    // the integer index of that axis.
    let axis0_start = 0usize;
    let axis1_start = 8usize;
    let axis2_start = 8usize + 28usize;

    let idx_of = |row: usize, start: usize| -> i64 {
        let angle = tables.cos_row(row)[start].acos();
        (angle.round() as i64).max(0)
    };

    assert_eq!(idx_of(0, axis0_start), 0); // text token 0
    assert_eq!(idx_of(1, axis0_start), 1); // text token 1
    for row in 2..8 {
        assert_eq!(idx_of(row, axis0_start), 2); // frame frozen at position 2
    }
    // Row-major grid over (h, w), centred on zero with the extra row/column
    // going negative: h = [-1, -1, -1, 0, 0, 0], w = [-2, -1, 0, -2, -1, 0].
    let expected_h = [-1i64, -1, -1, 0, 0, 0];
    let expected_w = [-2i64, -1, 0, -2, -1, 0];
    for (k, (h, w)) in expected_h.iter().zip(expected_w.iter()).enumerate() {
        let row = 2 + k;
        // Negative indices wrap past the positive table: cos(-p) = cos(p), so
        // recover |index| and confirm the sign through sin (sin(-p) = -sin(p)).
        let mag = |start: usize| {
            let c = tables.cos_row(row)[start];
            let s = tables.sin_row(row)[start];
            let a = c.acos();
            let p = a.round();
            if s < 0.0 {
                -(p as i64)
            } else {
                p as i64
            }
        };
        assert_eq!(mag(axis1_start), *h, "height index at row {row}");
        assert_eq!(mag(axis2_start), *w, "width index at row {row}");
    }
}

#[test]
fn rope_rejects_shape_mask_mismatch() {
    let mask = vec![false, true, true]; // only 2 image tokens
    assert!(matches!(
        build_rope_tables(&[(1, 2, 2)], &mask, [16, 56, 56], 10000.0),
        Err(DitError::InvalidRopeShape(_))
    ));
}

// ---------------------------------------------------------------------------
// rope_rotation_is_adjacent_pairs
// ---------------------------------------------------------------------------

#[test]
fn rope_rotation_is_adjacent_pairs() {
    use kokorin_dit::apply_rope_pairs;

    // Rotating (1, 0) by 90° yields (0, 1).
    let mut head = vec![1.0f32, 0.0f32];
    apply_rope_pairs(&mut head, &[0.0f32], &[1.0f32]);
    assert!(head[0].abs() < 1e-6);
    assert!((head[1] - 1.0f32).abs() < 1e-6);

    // Two independent pairs rotate independently (not half-splits): the pair
    // layout is (x0, x1) at even indices. Pair 1 rotates (1,0) by +90°; pair 2
    // rotates (0,1) by -90°.
    let mut head = vec![1.0f32, 0.0f32, 0.0f32, 1.0f32];
    apply_rope_pairs(&mut head, &[0.0f32, 0.0f32], &[1.0f32, -1.0f32]);
    assert_eq!(
        head.iter().map(|v| v.round()).collect::<Vec<_>>(),
        vec![0.0, 1.0, 1.0, 0.0]
    );
}

// ---------------------------------------------------------------------------
// block_causal_mask
// ---------------------------------------------------------------------------

#[test]
fn block_causal_mask() {
    // Dense predicate equals the reference `(q >= kv) || same_block` matrix.
    let ids: Vec<i32> = vec![-1, -1, 0, 0, 1, 1, 1, 2];
    let n = ids.len();
    for q in 0..n {
        for kv in 0..n {
            let reference = q >= kv || (ids[q] >= 0 && ids[q] == ids[kv]);
            assert_eq!(
                mask_allowed(q, kv, &ids, None),
                reference,
                "mask mismatch at ({q}, {kv})"
            );
        }
    }

    // Target rows are fully visible to the prefix (prefix ids <= target index,
    // so q >= kv holds for every prefix key).
    let target_rows = 7..8;
    for q in target_rows {
        for kv in 0..n {
            assert!(mask_allowed(q, kv, &ids, None));
        }
    }

    // key_valid drops padded keys — including a padded query's own diagonal
    // key, exactly as the oracle mask_mod does (rows are kept, keys are not).
    let key_valid = vec![true, false, true, true, true, true, true, true];
    assert!(!mask_allowed(7, 1, &ids, Some(&key_valid)));
    assert!(!mask_allowed(1, 1, &ids, Some(&key_valid))); // padded self-key
    assert!(mask_allowed(1, 0, &ids, Some(&key_valid))); // valid earlier key
    assert!(mask_allowed(2, 2, &ids, Some(&key_valid))); // image diagonal

    // Attention runs and returns finite values.
    let num_heads = 2usize;
    let hidden = 8usize;
    let q = vec![0.5f32; n * hidden];
    let k = vec![-0.25f32; n * hidden];
    let v = vec![0.75f32; n * hidden];
    let ctx =
        block_causal_attention(&q, &k, &v, n, hidden, num_heads, &ids, None).expect("attention");
    assert_eq!(ctx.len(), n * hidden);
    assert!(ctx.iter().all(|&x| x.is_finite()));
}

// ---------------------------------------------------------------------------
// text_norm_zero_centered
// ---------------------------------------------------------------------------

#[test]
fn text_norm_zero_centered() {
    let eps = 1e-6f32;
    // weight 0 → identity scale: output is x * rrms.
    let x = vec![3.0f32, 4.0f32];
    let out = rms_norm_zero_centered(&x, &[0.0f32, 0.0f32], eps);
    let rrms = 1.0f32 / ((9.0f32 + 16.0f32) / 2.0f32 + eps).sqrt();
    assert!((out[0] - 3.0f32 * rrms).abs() < 1e-5);
    assert!((out[1] - 4.0f32 * rrms).abs() < 1e-5);

    // weight w → scale w + 1.
    let out = rms_norm_zero_centered(&x, &[0.5f32, -0.25f32], eps);
    assert!((out[0] - 3.0f32 * rrms * 1.5f32).abs() < 1e-5);
    assert!((out[1] - 4.0f32 * rrms * 0.75f32).abs() < 1e-5);
}

// ---------------------------------------------------------------------------
// modulation_rows (row selection + tanh'd gates)
// ---------------------------------------------------------------------------

#[test]
fn modulation_rows() {
    let dim = 4usize;
    // row0 = sampled timestep, row1 = t = 0; split at 2: tokens 0,1 use row1.
    let scale2 = vec![1.0f32, 1.0, 1.0, 1.0, -0.5f32, -0.5, -0.5, -0.5];
    let x = vec![2.0f32; 4 * dim];
    let y = apply_modulation_rows(&x, &scale2, 2, dim);
    for (i, &v) in y.iter().enumerate() {
        let expected = if i < 2 * dim {
            2.0f32 * 0.5
        } else {
            2.0f32 * 2.0
        };
        assert!((v - expected).abs() < 1e-6, "index {i}: {v} != {expected}");
    }

    // Gate residuals use the pre-tanh'd rows.
    let mut x = vec![1.0f32; 4 * dim];
    let gate2 = vec![0.25f32; 2 * dim];
    apply_gate_residual_rows(&mut x, &gate2, 2, &vec![2.0f32; 4 * dim], dim);
    for &v in x.iter() {
        assert!((v - (1.0f32 + 0.25f32 * 2.0f32)).abs() < 1e-6);
    }

    // compute_modulation_params tanh's the gates and lays out both rows.
    let hidden = 2usize;
    let temb_t = vec![1.0f32; hidden];
    let temb_zero = vec![0.0f32; hidden];
    let weight = vec![1.0f32; 4 * hidden * hidden];
    let params = compute_modulation_params(&temb_t, &temb_zero, &weight, hidden);
    let s1 = silu(1.0f32) * hidden as f32; // each modulation output row entry
    let s0 = silu(0.0f32) * hidden as f32;
    assert_eq!(params.scale_attn.len(), 2 * hidden);
    assert!((params.scale_attn[0] - s1).abs() < 1e-5); // row0 = sampled t
    assert!((params.scale_attn[hidden] - s0).abs() < 1e-5); // row1 = t = 0
    assert!((params.gate_attn[0] - s1.tanh()).abs() < 1e-5);
    assert!((params.gate_attn[hidden] - s0.tanh()).abs() < 1e-5);
    assert!((params.scale_mlp[0] - s1).abs() < 1e-5);
    assert!((params.gate_mlp[hidden] - s0.tanh()).abs() < 1e-5);

    // Timestep embedding: sinusoid over t * time_factor, cat(cos, sin).
    let temb = compute_timestep_embedding(
        0.25,
        &vec![0.01f32; hidden * TIME_EMBED_DIM],
        &vec![0.01f32; hidden * hidden],
        hidden,
        TIME_EMBED_DIM,
        TIME_MAX_PERIOD,
        TIME_FACTOR,
    );
    assert_eq!(temb.len(), hidden);
    assert!(temb.iter().all(|&v| v.is_finite()));
    let emb = sinusoidal_timestep_embedding(&[0.0], TIME_EMBED_DIM, TIME_MAX_PERIOD);
    for i in 0..TIME_EMBED_DIM / 2 {
        assert!((emb[i] - 1.0f32).abs() < 1e-6);
        assert!(emb[TIME_EMBED_DIM / 2 + i].abs() < 1e-6);
    }
}

// ---------------------------------------------------------------------------
// head-consts cache (job-invariant t = 0 head rows)
// ---------------------------------------------------------------------------

#[test]
fn head_consts_cache_matches_per_step_computation() {
    let hidden = 64usize;
    let weights = DitWeights {
        img_in: vec![0.01; hidden * 64],
        txt_norm: vec![0.0; 64],
        txt_in_in: vec![0.01; hidden * 64],
        txt_in_out: vec![0.01; hidden * hidden],
        time_linear_1: vec![0.01; hidden * TIME_EMBED_DIM],
        time_linear_2: vec![0.01; hidden * hidden],
        modulation: vec![0.01; 4 * hidden * hidden],
        norm_out_linear: vec![0.01; hidden * hidden],
        proj_out: vec![0.01; 64 * hidden],
    };
    let config = DitConfig {
        hidden_dim: hidden,
        num_blocks: 2,
        num_heads: 2,
        head_dim: 32,
        in_channels: 64,
        out_channels: 64,
        context_dim: 64,
        axes_dims: [4, 14, 14],
        theta: 10000.0,
        time_embed_dim: TIME_EMBED_DIM,
        time_max_period: TIME_MAX_PERIOD,
        time_factor: TIME_FACTOR,
    };
    let consts = HeadConsts::new(&weights, &config);

    // temb(0) equals the direct per-step computation.
    let temb_zero_direct = compute_timestep_embedding(
        0.0,
        &weights.time_linear_1,
        &weights.time_linear_2,
        hidden,
        TIME_EMBED_DIM,
        TIME_MAX_PERIOD,
        TIME_FACTOR,
    );
    assert_eq!(consts.temb_zero, temb_zero_direct);

    // The cached-row modulation params equal the full two-row computation —
    // the cache must not change any number the blocks see.
    let temb_t = compute_timestep_embedding(
        0.37,
        &weights.time_linear_1,
        &weights.time_linear_2,
        hidden,
        TIME_EMBED_DIM,
        TIME_MAX_PERIOD,
        TIME_FACTOR,
    );
    let via_cache = consts.modulation_params(&temb_t, &weights.modulation, hidden);
    let direct = compute_modulation_params(&temb_t, &temb_zero_direct, &weights.modulation, hidden);
    assert_eq!(via_cache, direct);

    // The model wires the cache at construction (same numbers).
    let model = DitModel::from_weights(weights, Vec::new(), config).expect("model");
    assert_eq!(model.head_consts.temb_zero, temb_zero_direct);
    let via_model = model
        .head_consts
        .modulation_params(&temb_t, &model.weights.modulation, hidden);
    assert_eq!(via_model, direct);
}

// ---------------------------------------------------------------------------
// layer_norm / swiglu numerical checks
// ---------------------------------------------------------------------------

#[test]
fn layer_norm_hand_computed() {
    let x = vec![1.0f32, 2.0, 3.0, 4.0];
    let y = layer_norm(&x, 4, 1e-6);
    // mean 2.5, var 1.25 → std ≈ 1.1180339887
    let inv = 1.0f32 / 1.25f32.sqrt();
    let expected: Vec<f32> = x.iter().map(|&v| (v - 2.5) * inv).collect();
    for (a, b) in y.iter().zip(expected.iter()) {
        assert!((a - b).abs() < 1e-5);
    }
    // Constant rows normalise to ~0 (eps keeps it finite).
    let flat = layer_norm(&[7.0f32; 4], 4, 1e-6);
    assert!(flat.iter().all(|&v| v.abs() < 1e-3));
}

#[test]
fn swiglu_hand_computed() {
    let hidden = 2usize;
    let inter = 2usize;
    let x = vec![1.0f32, 0.0f32];
    let gate_w = vec![1.0f32, 0.0f32, 0.0f32, 1.0f32]; // identity
    let proj_w = vec![2.0f32, 0.0f32, 0.0f32, 2.0f32]; // ×2
    let out_w = vec![1.0f32, 0.0f32, 0.0f32, 1.0f32]; // identity
    let y = swiglu_mlp(&x, &gate_w, &proj_w, &out_w, hidden, inter);
    // silu(gate) * proj = [silu(1)*2, silu(0)*0] = [1.4646, 0]
    assert!((y[0] - silu(1.0f32) * 2.0f32).abs() < 1e-5);
    assert!(y[1].abs() < 1e-6);

    // GELU tanh sanity: gelu(0) = 0, gelu large ≈ x.
    assert!(gelu_tanh(0.0f32).abs() < 1e-6);
    assert!((gelu_tanh(10.0f32) - 10.0f32).abs() < 1e-3);
}

// ---------------------------------------------------------------------------
// deterministic non-zero dummy GGUF: in-memory vs streaming parity
// ---------------------------------------------------------------------------

#[test]
fn test_full_graph_streaming_parity_non_zero() {
    let tmp = open_dummy_dit(2, 64, 2);
    let file = GgufFile::open(tmp.path()).expect("open GGUF");
    let streamer = BlockStreamer::new(&file).expect("create BlockStreamer");

    let model = DitModel::from_streamer(&streamer, tiny_config()).expect("build model");

    let (hh, ww) = (2usize, 2usize);
    let target_tokens = hh * ww;
    let vlm_len = 3usize;
    let txt = vec![0.2f32; vlm_len * 64];
    let mut mask = vec![false; vlm_len];
    mask.extend(std::iter::repeat_n(true, target_tokens / 4));
    let latents: Vec<f32> = (0..target_tokens * 64)
        .map(|i| ((i % 13) as f32 - 6.0f32) * 0.05)
        .collect();
    let cond = DitConditioning {
        txt_embeddings: &txt,
        txt_attention_mask: None,
        image_pad_mask: &mask,
        img_shapes: &[(1, hh, ww)],
        latents: &latents,
    };

    let in_memory = model.forward(&cond, 0.25).expect("in-memory forward");
    let streaming = model
        .forward_streaming(&streamer, &cond, 0.25)
        .expect("streaming forward");

    assert_eq!(in_memory.len(), target_tokens * 64);
    assert_eq!(in_memory.len(), streaming.len());
    for (a, b) in in_memory.iter().zip(streaming.iter()) {
        assert!((a - b).abs() < 1e-6, "streaming must match in-memory");
    }

    // Guard against numerically vacuous tests: deterministic non-zero weights
    // must produce a non-zero, finite prediction.
    assert!(in_memory.iter().all(|&v| v.is_finite()));
    assert!(
        in_memory.iter().any(|&v| v.abs() > 1e-6),
        "output must not be all zeros with non-zero weights"
    );
}

#[test]
fn test_output_shape_two_refs() {
    let tmp = open_dummy_dit(2, 64, 2);
    let file = GgufFile::open(tmp.path()).expect("open GGUF");
    let streamer = BlockStreamer::new(&file).expect("create BlockStreamer");
    let model = DitModel::from_streamer(&streamer, tiny_config()).expect("build model");

    // VLM sequence: 1 text slot + 2 adjacent ref slots; appended target slot.
    // Expanded: 1 text token + 3 image blocks of 4 tokens.
    let context_dim = 64usize;
    let mut mask = vec![false];
    mask.extend(std::iter::repeat_n(true, 2)); // ref1 + ref2 slots
    mask.extend(std::iter::repeat_n(true, 1)); // appended target slot
    let vlm_len = mask.len() - 1;
    let txt = vec![0.1f32; vlm_len * context_dim];
    let latents = vec![0.05f32; (4 + 4 + 4) * 64];

    let cond = DitConditioning {
        txt_embeddings: &txt,
        txt_attention_mask: None,
        image_pad_mask: &mask,
        img_shapes: &[(1, 2, 2), (1, 2, 2), (1, 2, 2)],
        latents: &latents,
    };
    let out = model.forward(&cond, 0.4).expect("two-ref forward");
    assert_eq!(out.len(), 4 * 64); // only the target image rows
    assert!(out.iter().all(|&v| v.is_finite()));
    assert!(out.iter().any(|&v| v.abs() > 1e-6));
}

// ---------------------------------------------------------------------------
// Weight loading — fail loud (A4)
// ---------------------------------------------------------------------------

#[test]
fn test_load_weights_all_tensors_and_fail_loud() {
    let tmp = open_dummy_dit(2, 64, 2);
    let file = GgufFile::open(tmp.path()).expect("open GGUF");
    let streamer = BlockStreamer::new(&file).expect("create BlockStreamer");
    let w = streamer.load_weights().expect("load weights");
    assert_eq!(w.img_in.len(), 64 * 64);
    assert_eq!(w.txt_norm.len(), 64);
    assert_eq!(w.txt_in_in.len(), 64 * 64);
    assert_eq!(w.txt_in_out.len(), 64 * 64);
    assert_eq!(w.time_linear_1.len(), 64 * TIME_EMBED_DIM);
    assert_eq!(w.time_linear_2.len(), 64 * 64);
    assert_eq!(w.modulation.len(), 4 * 64 * 64);
    assert_eq!(w.norm_out_linear.len(), 64 * 64);
    assert_eq!(w.proj_out.len(), 64 * 64);

    // A missing tensor fails loud — no silent fallback.
    let missing = write_temp_gguf(
        &kokorin_gguf::testutil::GgufBuilder::new()
            .kv_str("general.architecture", "qwen21_image")
            .kv_u32("qwen21_image.block_count", 0)
            .tensor("img_in.weight", &[64, 64], 30, vec![0u8; 64 * 64 * 2])
            .build(),
    );
    let file2 = GgufFile::open(missing.path()).expect("open");
    let streamer2 = BlockStreamer::new(&file2).expect("streamer");
    assert!(matches!(
        streamer2.load_weights(),
        Err(DitError::MissingTensor(name)) if name == "txt_in.text_norm.weight"
    ));

    // Norm length mismatch fails loud — there is no "substitute ones" fallback.
    let bad_norm = write_temp_gguf(&create_dummy_dit_gguf_with_wrong_qnorm());
    let file3 = GgufFile::open(bad_norm.path()).expect("open");
    let streamer3 = BlockStreamer::new(&file3).expect("streamer");
    assert!(matches!(
        streamer3.load_block(0, 32),
        Err(DitError::InvalidShape(_))
    ));
}

/// Dummy DiT GGUF with a wrong-length `attn.norm_q` to prove fail-loud loading.
fn create_dummy_dit_gguf_with_wrong_qnorm() -> Vec<u8> {
    let h = 64u64;
    let mut builder = kokorin_gguf::testutil::GgufBuilder::new()
        .kv_str("general.architecture", "qwen21_image")
        .kv_u32("qwen21_image.block_count", 1);
    let payload = vec![0u8; (h * h * 2) as usize];
    builder = builder
        .tensor("img_in.weight", &[64, h], 30, payload.clone())
        .tensor(
            "txt_in.text_norm.weight",
            &[h],
            30,
            payload[..(h as usize * 2)].to_vec(),
        )
        .tensor("txt_in.in_layer.weight", &[h, h], 30, payload.clone())
        .tensor("txt_in.out_layer.weight", &[h, h], 30, payload.clone())
        .tensor(
            "time_text_embed.timestep_embedder.linear_1.weight",
            &[256, h],
            30,
            vec![0u8; h as usize * 256 * 2],
        )
        .tensor(
            "time_text_embed.timestep_embedder.linear_2.weight",
            &[h, h],
            30,
            payload.clone(),
        )
        .tensor(
            "modulation.1.weight",
            &[h, 4 * h],
            30,
            vec![0u8; h as usize * 4 * h as usize * 2],
        )
        .tensor("norm_out.linear.weight", &[h, h], 30, payload.clone())
        .tensor("proj_out.weight", &[h, 64], 30, payload.clone())
        .tensor(
            "transformer_blocks.0.attn.norm_q.weight",
            &[17],
            30,
            vec![0u8; 17 * 2],
        ) // wrong
        .tensor(
            "transformer_blocks.0.attn.norm_k.weight",
            &[32],
            30,
            vec![0u8; 32 * 2],
        )
        .tensor(
            "transformer_blocks.0.attn.to_q.weight",
            &[h, h],
            30,
            payload.clone(),
        )
        .tensor(
            "transformer_blocks.0.attn.to_k.weight",
            &[h, h],
            30,
            payload.clone(),
        )
        .tensor(
            "transformer_blocks.0.attn.to_v.weight",
            &[h, h],
            30,
            payload.clone(),
        )
        .tensor(
            "transformer_blocks.0.attn.to_out.0.weight",
            &[h, h],
            30,
            payload.clone(),
        )
        .tensor(
            "transformer_blocks.0.img_mlp.gate_layer.weight",
            &[h, 128],
            30,
            vec![0u8; h as usize * 128 * 2],
        )
        .tensor(
            "transformer_blocks.0.img_mlp.proj.weight",
            &[h, 128],
            30,
            vec![0u8; h as usize * 128 * 2],
        )
        .tensor(
            "transformer_blocks.0.img_mlp.out.weight",
            &[128, h],
            30,
            vec![0u8; h as usize * 128 * 2],
        );
    builder.build()
}

// ---------------------------------------------------------------------------
// Block-level CPU tests
// ---------------------------------------------------------------------------

#[test]
fn test_transformer_block_forward() {
    let hidden_dim = 32;
    let num_heads = 2;
    let intermediate_dim = 64;

    let tensors = DitBlockTensors {
        block_idx: 0,
        attn_q: vec![0.02f32; hidden_dim * hidden_dim],
        attn_k: vec![0.02f32; hidden_dim * hidden_dim],
        attn_v: vec![0.02f32; hidden_dim * hidden_dim],
        attn_out: vec![0.02f32; hidden_dim * hidden_dim],
        q_norm: vec![1.0f32; 16],
        k_norm: vec![1.0f32; 16],
        mlp_gate: vec![0.02f32; intermediate_dim * hidden_dim],
        mlp_proj: vec![0.02f32; intermediate_dim * hidden_dim],
        mlp_out: vec![0.02f32; hidden_dim * intermediate_dim],
    };

    let block = DitBlock::new(&tensors, hidden_dim, num_heads).expect("block");
    let mod_params = ModulationParams::identity(hidden_dim);

    // VLM sequence: 2 text slots + 1 appended target slot. Expanded joint
    // sequence: 2 text tokens + a 2×2 image block (4 tokens).
    let mask: Vec<bool> = vec![false, false, true];
    let txt = vec![0.1f32; 2 * hidden_dim];
    let latents = vec![0.3f32; 4 * 64];
    let cond = DitConditioning {
        txt_embeddings: &txt,
        txt_attention_mask: None,
        image_pad_mask: &mask,
        img_shapes: &[(1, 2, 2)],
        latents: &latents,
    };
    let layout = JointLayout::build(&cond, 64).expect("layout");
    let rope =
        build_rope_tables(&[(1, 2, 2)], &layout.image_pad_mask, [4, 6, 6], 10000.0).expect("rope");

    let mut x = vec![0.1f32; layout.seq_len * hidden_dim];
    block
        .forward(&mut x, &mod_params, &rope, &layout)
        .expect("block forward pass");

    assert_eq!(x.len(), layout.seq_len * hidden_dim);
    assert!(x.iter().all(|&v| v.is_finite()));
    assert!(x.iter().any(|&v| v.abs() > 1e-6));
}

#[test]
fn test_dit_lora_injection_math() {
    let in_features = 4;
    let out_features = 3;
    let rank = 2;
    let alpha = 8.0f32;

    let lora_a = vec![1.0, 0.0, 2.0, 0.0, 0.0, 1.0, 0.0, -1.0];
    let lora_b = vec![1.0, 2.0, 0.5, 0.0, 0.0, -1.0];

    let lora = LoraLayer::new(lora_a, lora_b, in_features, out_features, rank, alpha)
        .expect("create LoraLayer");

    let x = vec![2.0f32, 3.0, 1.0, 4.0];
    let mut base_output = vec![10.0f32, 20.0, 30.0];

    apply_lora(&mut base_output, &x, &lora);
    assert_eq!(base_output, vec![18.0, 28.0, 34.0]);

    let res = LoraLayer::new(vec![], vec![], in_features, out_features, 0, alpha);
    assert!(matches!(res, Err(DitError::LoraRankMismatch { .. })));
}

#[test]
fn test_dit_block_streaming_lifecycle() {
    let tmp = open_dummy_dit(3, 32, 2);
    let file = GgufFile::open(tmp.path()).expect("open GGUF");
    let streamer = BlockStreamer::new(&file).expect("create BlockStreamer");
    assert_eq!(streamer.block_count(), 3);

    let b0 = streamer.load_block(0, 16).expect("load block 0");
    assert_eq!(b0.block_idx, 0);
    assert_eq!(b0.attn_q.len(), 32 * 32);
    assert_eq!(b0.q_norm.len(), 16);
    assert!(b0.q_norm.iter().any(|&v| v != 0.0));
    assert!(b0.attn_q.iter().any(|&v| v != 0.0));

    assert!(streamer.load_block(99, 16).is_err());
    assert!(streamer.load_block(0, 17).is_err()); // q_norm length must equal head_dim
}

// ---------------------------------------------------------------------------
// Ring-safety CPU probe (host half)
// ---------------------------------------------------------------------------

#[test]
fn test_gpu_runner_cpu_probe_ring_safety() {
    use kokorin_dit::gpu::GpuDiTRunner;

    let hidden_dim = 32;
    let intermediate_dim = 64;
    let num_heads = 2;

    let block = DitBlockTensors {
        block_idx: 0,
        attn_q: vec![0.02f32; hidden_dim * hidden_dim],
        attn_k: vec![0.02f32; hidden_dim * hidden_dim],
        attn_v: vec![0.02f32; hidden_dim * hidden_dim],
        attn_out: vec![0.02f32; hidden_dim * hidden_dim],
        q_norm: vec![1.0f32; 16],
        k_norm: vec![1.0f32; 16],
        mlp_gate: vec![0.02f32; intermediate_dim * hidden_dim],
        mlp_proj: vec![0.02f32; intermediate_dim * hidden_dim],
        mlp_out: vec![0.02f32; hidden_dim * intermediate_dim],
    };

    // Layout with 256 joint tokens: 128 text + one 128-token image block
    // (M >= BAND_MIN_RESOLUTION forces banded dispatches).
    let seq_len = 256usize;
    let prefix_len = 128usize;
    let layout = JointLayout {
        vlm_len: prefix_len,
        target_tokens: 128,
        seq_len,
        prefix_len,
        image_pad_mask: {
            let mut m = vec![false; prefix_len];
            m.extend(std::iter::repeat_n(true, 128));
            m
        },
        image_ids: {
            let mut ids = vec![-1i32; prefix_len];
            ids.extend(std::iter::repeat_n(0i32, 128));
            ids
        },
        target_token_mask: {
            let mut t = vec![false; prefix_len];
            t.extend(std::iter::repeat_n(true, 128));
            t
        },
        repeats: vec![1; seq_len],
        key_valid: None,
    };
    let mask: Vec<bool> = layout.image_pad_mask.clone();
    let rope = build_rope_tables(&[(1, 16, 8)], &mask, [4, 6, 6], 10000.0).expect("rope");
    assert_eq!(rope.half_dim, 8);

    let mut x = vec![0.1f32; seq_len * hidden_dim];
    let mod_params = ModulationParams::identity(hidden_dim);

    let mut runner = GpuDiTRunner::new_with_yield_every(4, None);
    assert_eq!(runner.guard.dispatch_count(), 0);
    assert_eq!(runner.scheduler.yield_count, 0);

    runner
        .forward_block_cpu_probe(
            &block,
            &mut x,
            &mod_params,
            &rope,
            &layout,
            hidden_dim,
            num_heads,
        )
        .expect("forward_block_cpu_probe should succeed");

    // 7 projections × ceil(256 / GEMM_BAND_ROWS = 3 bands) = 21 guarded
    // launches, each with a TileSpec; yields fire every 4 dispatches plus the
    // block boundary.
    let bands = 256usize.div_ceil(kokorin_dit::gpu::GEMM_BAND_ROWS as usize);
    assert_eq!(runner.guard.dispatch_count(), 7 * bands as u64);
    assert!(
        runner.scheduler.yield_count >= bands as u64,
        "Expected at least 7 cooperative yields, got {}",
        runner.scheduler.yield_count
    );
    assert!(x.iter().all(|&v| v.is_finite()));
}

#[test]
fn test_gpu_block_tensors_vram_bounds() {
    let hidden_dim = 4096;
    let intermediate_dim = 12288;

    let attn_weights_elements = 4 * (hidden_dim * hidden_dim); // Q, K, V, Out
    let ffn_weights_elements =
        2 * (hidden_dim * intermediate_dim) + (intermediate_dim * hidden_dim); // Gate, Up, Out
    let norm_elements = 2 * 128; // per-head QK norms
    let total_elements = attn_weights_elements + ffn_weights_elements + norm_elements;
    let total_bytes = total_elements * std::mem::size_of::<half::bf16>();

    let vram_mb = total_bytes / (1024 * 1024);
    assert!(
        vram_mb < 500,
        "Single block VRAM footprint should be ~436 MB, got {vram_mb} MB"
    );

    let max_budget = 8 * 1024 * 1024 * 1024; // 8 GiB
    assert!(
        total_bytes < max_budget,
        "Single block must be well within 8 GiB VRAM limit"
    );
}

// ---------------------------------------------------------------------------
// GPU parity tests (opt-in)
// ---------------------------------------------------------------------------

#[cfg(feature = "gpu-tests")]
#[test]
#[ignore = "requires physical AMD GPU with ROCm / HIP runtime"]
fn test_gpu_block_forward_parity_vs_cpu() {
    use kokorin_dit::gpu::{GpuBlockTensors, GpuDiTRunner};

    let hidden_dim = 64;
    let num_heads = 2;
    let head_dim = 32;

    let tmp = open_dummy_dit(1, hidden_dim, num_heads);
    let file = GgufFile::open(tmp.path()).expect("open GGUF");
    let streamer = BlockStreamer::new(&file).expect("streamer");

    let block_cpu = streamer.load_block(0, head_dim).expect("load block 0");
    let block_gpu =
        GpuBlockTensors::from_cpu(&block_cpu, hidden_dim, None).expect("upload block to GPU");

    // VLM sequence: 2 text slots + appended 2×2 target slot.
    let mask = vec![false, false, true];
    let txt = vec![0.1f32; 2 * hidden_dim];
    let latents = vec![0.3f32; 4 * 64];
    let cond = DitConditioning {
        txt_embeddings: &txt,
        txt_attention_mask: None,
        image_pad_mask: &mask,
        img_shapes: &[(1, 2, 2)],
        latents: &latents,
    };
    let layout = JointLayout::build(&cond, 64).expect("layout");
    let rope = build_rope_tables(&[(1, 2, 2)], &layout.image_pad_mask, [4, 14, 14], 10000.0)
        .expect("rope");
    let mod_params = ModulationParams::identity(hidden_dim);

    // 1. CPU reference block.
    let mut x_cpu = vec![0.1f32; layout.seq_len * hidden_dim];
    let cpu_block = DitBlock::new(&block_cpu, hidden_dim, num_heads).expect("cpu block");
    cpu_block
        .forward(&mut x_cpu, &mod_params, &rope, &layout)
        .expect("cpu block forward");

    // 2. GPU block (host round-trip).
    let mut x_gpu = x_cpu.clone();
    let mut runner = GpuDiTRunner::new(None);
    let block_gpu = kokorin_dit::gpu::GpuBlockWeights::Bf16(block_gpu);
    runner
        .forward_block(
            &block_gpu,
            &mut x_gpu,
            &mod_params,
            &rope,
            &layout,
            hidden_dim,
            num_heads,
        )
        .expect("gpu forward block");
    drop(block_gpu);

    let mut dot = 0.0f32;
    let mut norm_cpu = 0.0f32;
    let mut norm_gpu = 0.0f32;
    for (&c, &g) in x_cpu.iter().zip(x_gpu.iter()) {
        dot += c * g;
        norm_cpu += c * c;
        norm_gpu += g * g;
    }
    let sim = dot / (norm_cpu.sqrt() * norm_gpu.sqrt());
    assert!(
        sim >= 0.999,
        "GPU block output must have cosine similarity >= 0.999 with CPU reference, got {sim}"
    );
}

#[cfg(feature = "gpu-tests")]
#[test]
#[ignore = "requires physical AMD GPU with ROCm / HIP runtime"]
fn test_gpu_full_graph_parity_tiny() {
    use kokorin_dit::gpu::GpuDiTRunner;

    let tmp = open_dummy_dit(2, 64, 2);
    let file = GgufFile::open(tmp.path()).expect("open GGUF");
    let streamer = BlockStreamer::new(&file).expect("streamer");
    let model = DitModel::from_streamer(&streamer, tiny_config()).expect("build model");

    let (hh, ww) = (2usize, 2usize);
    let vlm_len = 3usize;
    let txt = vec![0.2f32; vlm_len * 64];
    let mut mask = vec![false; vlm_len];
    mask.extend(std::iter::repeat_n(true, (hh * ww) / 4));
    let latents: Vec<f32> = (0..hh * ww * 64)
        .map(|i| ((i % 11) as f32 - 5.0f32) * 0.05)
        .collect();
    let cond = DitConditioning {
        txt_embeddings: &txt,
        txt_attention_mask: None,
        image_pad_mask: &mask,
        img_shapes: &[(1, hh, ww)],
        latents: &latents,
    };

    let cpu = model.forward(&cond, 0.3).expect("cpu forward");
    let mut runner = GpuDiTRunner::new(None);
    let gpu = model
        .forward_streaming_gpu(&streamer, &mut runner, &cond, 0.3)
        .expect("gpu forward");
    drop(runner);

    assert_eq!(cpu.len(), gpu.len());
    let mut dot = 0.0f32;
    let mut norm_a = 0.0f32;
    let mut norm_b = 0.0f32;
    for (&a, &b) in cpu.iter().zip(gpu.iter()) {
        dot += a * b;
        norm_a += a * a;
        norm_b += b * b;
    }
    let sim = dot / (norm_a.sqrt() * norm_b.sqrt());
    assert!(
        sim >= 0.999,
        "GPU full-graph output must have cosine similarity >= 0.999 with CPU reference, got {sim}"
    );
}

// ---------------------------------------------------------------------------
// Q8-resident weights (`memory.dit_weight_residency`)
// ---------------------------------------------------------------------------

#[test]
fn q8_fixture_block_geometry_matches_superblock_format() {
    let hidden = 64;
    let tmp = write_temp_gguf(&create_dummy_dit_gguf_q8_blocks(1, hidden, 2, 128, 64));
    let file = GgufFile::open(tmp.path()).expect("open Q8 fixture");
    let streamer = BlockStreamer::new(&file).expect("streamer");

    // Auto resolves from the file itself: Q8_0 block matrices → Q8 residency.
    assert_eq!(
        streamer.resolve_residency(kokorin_config::DitWeightResidency::Auto),
        kokorin_config::DitWeightResidency::Q8
    );
    // The all-bf16 fixture resolves to bf16 residency.
    let bf16_tmp = write_temp_gguf(&create_dummy_dit_gguf(1, hidden, 2, 128, 64));
    let bf16_file = GgufFile::open(bf16_tmp.path()).expect("open bf16 fixture");
    let bf16_streamer = BlockStreamer::new(&bf16_file).expect("streamer");
    assert_eq!(
        bf16_streamer.resolve_residency(kokorin_config::DitWeightResidency::Auto),
        kokorin_config::DitWeightResidency::Bf16
    );

    // The raw byte length follows the Q8_0 superblock format read from the
    // GGUF meta: (n_elements / 32) * 34 bytes (f16 scale + 32 i8 per block).
    let t_q = file
        .tensor("transformer_blocks.0.attn.to_q.weight")
        .expect("to_q tensor");
    assert_eq!(t_q.dtype(), kokorin_gguf::GgmlDType::Q8_0);
    let n = t_q.n_elements() as usize;
    assert_eq!(n, hidden * hidden);
    assert_eq!(t_q.raw_bytes().len(), (n / 32) * 34);
}

#[test]
fn dequant_workspace_size_covers_the_largest_block_operand() {
    // Reference class: the [12288, 4096] MLP operands dominate the four
    // [4096, 4096] attention operands.
    assert_eq!(
        kokorin_dit::gpu::dequant_workspace_size(4096, 12288),
        4096 * 12288
    );
    // A fixture whose intermediate is smaller than hidden still sizes for
    // the attention matrices.
    assert_eq!(kokorin_dit::gpu::dequant_workspace_size(64, 32), 64 * 64);
}

#[cfg(feature = "gpu-tests")]
#[test]
#[ignore = "requires physical AMD GPU with ROCm / HIP runtime"]
fn test_gpu_q8_resident_forward_bitexact_vs_bf16_resident() {
    use kokorin_config::DitWeightResidency;

    // head_dim 32 keeps the attention backend identical between the two
    // residencies — the residency mechanism is the thing under test. Both
    // loads use the same GPU dequant + transpose kernels on the same bytes,
    // so the GEMM operands are bit-identical and the outputs must be too.
    let tmp = write_temp_gguf(&create_dummy_dit_gguf_q8_blocks(2, 64, 2, 128, 64));
    let file = GgufFile::open(tmp.path()).expect("open Q8 fixture");
    let streamer = BlockStreamer::new(&file).expect("streamer");

    let (hh, ww) = (2usize, 2usize);
    let vlm_len = 3usize;
    let txt = vec![0.2f32; vlm_len * 64];
    let mut mask = vec![false; vlm_len];
    mask.extend(std::iter::repeat_n(true, (hh * ww) / 4));
    let latents: Vec<f32> = (0..hh * ww * 64)
        .map(|i| ((i % 11) as f32 - 5.0f32) * 0.05)
        .collect();
    let cond = DitConditioning {
        txt_embeddings: &txt,
        txt_attention_mask: None,
        image_pad_mask: &mask,
        img_shapes: &[(1, hh, ww)],
        latents: &latents,
    };

    // A: bf16-resident — dequant + transpose at load (the reference layout).
    let mut model_a = DitModel::from_streamer(&streamer, tiny_config()).expect("model a");
    model_a
        .load_blocks_gpu(&streamer, DitWeightResidency::Bf16)
        .expect("load bf16-resident");
    // B: Q8-resident — raw bytes resident, per-GEMM dequant into the scratch
    // workspace.
    let mut model_b = DitModel::from_streamer(&streamer, tiny_config()).expect("model b");
    model_b
        .load_blocks_gpu(&streamer, DitWeightResidency::Q8)
        .expect("load q8-resident");
    assert!(model_b.weights_are_q8_resident());

    let out_a = model_a
        .forward_gpu(&streamer, &cond, 0.3)
        .expect("bf16-resident forward");
    let out_b = model_b
        .forward_gpu(&streamer, &cond, 0.3)
        .expect("q8-resident forward");
    // A second step on the same runner exercises workspace overwrite in
    // stream order.
    let out_b2 = model_b
        .forward_gpu(&streamer, &cond, 0.3)
        .expect("q8-resident step 2");

    assert_eq!(out_a.len(), out_b.len());
    for (i, (&a, &b)) in out_a.iter().zip(out_b.iter()).enumerate() {
        assert_eq!(
            a.to_bits(),
            b.to_bits(),
            "q8-resident output diverges from bf16-resident at {i}: {a} vs {b}"
        );
    }
    for (i, (&a, &b)) in out_a.iter().zip(out_b2.iter()).enumerate() {
        assert_eq!(
            a.to_bits(),
            b.to_bits(),
            "q8-resident step 2 (workspace reuse) diverges at {i}: {a} vs {b}"
        );
    }
}

// ---------------------------------------------------------------------------
// Golden fixtures (user-run export): skipped when absent.
// ---------------------------------------------------------------------------

/// Integration tests run from the crate directory; the golden fixture lives
/// at the repository root. Resolve it from either base.
fn golden_fixture_path(rel: &str) -> Option<std::path::PathBuf> {
    ["" as &str, "../.."]
        .iter()
        .map(|base| std::path::Path::new(base).join(rel))
        .find(|p| p.exists())
}

struct GoldenFixture {
    config: DitConfig,
    intermediate_dim: usize,
    timestep: f32,
    txt: Vec<f32>,
    latents: Vec<f32>,
    mask: Vec<bool>,
    txt_mask: Option<Vec<bool>>,
    shapes: Vec<(usize, usize, usize)>,
    expected: Vec<f32>,
}

fn parse_golden(value: &serde_json::Value) -> GoldenFixture {
    let as_f32 = |arr: &serde_json::Value| -> Vec<f32> {
        arr.as_array()
            .unwrap()
            .iter()
            .map(|v| v.as_f64().unwrap() as f32)
            .collect()
    };
    // Fixtures may encode masks as JSON bools or as 0/1 numbers (int or
    // float), depending on the exporter and the target dtype. Never evaluate
    // both conversions: `unwrap_or` is eager, `unwrap_or_else` is not.
    let as_flag = |v: &serde_json::Value| -> bool {
        match v {
            serde_json::Value::Bool(b) => *b,
            serde_json::Value::Number(n) => n.as_f64().unwrap_or(0.0) != 0.0,
            other => panic!("mask entry must be bool or number, got {other}"),
        }
    };
    let num_blocks = value["num_blocks"].as_u64().unwrap() as usize;
    let hidden_dim = value["hidden_dim"].as_u64().unwrap() as usize;
    let num_heads = value["num_heads"].as_u64().unwrap() as usize;
    let intermediate_dim = value["intermediate_dim"].as_u64().unwrap() as usize;
    let in_channels = value["in_channels"].as_u64().unwrap() as usize;
    let out_channels = value["out_channels"].as_u64().unwrap() as usize;
    let context_dim = value["context_dim"].as_u64().unwrap() as usize;
    let timestep = value["timestep"].as_f64().unwrap() as f32;
    let axes: Vec<usize> = value["axes_dims"]
        .as_array()
        .unwrap()
        .iter()
        .map(|v| v.as_u64().unwrap() as usize)
        .collect();

    let mut config = DitConfig::qwen21_image();
    config.hidden_dim = hidden_dim;
    config.num_blocks = num_blocks;
    config.num_heads = num_heads;
    config.head_dim = hidden_dim / num_heads;
    config.in_channels = in_channels;
    config.out_channels = out_channels;
    config.context_dim = context_dim;
    config.axes_dims = [axes[0], axes[1], axes[2]];

    let txt_mask = value["txt_attention_mask"]
        .as_array()
        .map(|arr| arr.iter().map(as_flag).collect::<Vec<bool>>());

    GoldenFixture {
        config,
        intermediate_dim,
        timestep,
        txt: as_f32(&value["txt_embeddings"]),
        latents: as_f32(&value["latents"]),
        mask: value["image_pad_mask"]
            .as_array()
            .unwrap()
            .iter()
            .map(as_flag)
            .collect(),
        txt_mask,
        shapes: value["img_shapes"]
            .as_array()
            .unwrap()
            .iter()
            .map(|s| {
                let a = s.as_array().unwrap();
                (
                    a[0].as_u64().unwrap() as usize,
                    a[1].as_u64().unwrap() as usize,
                    a[2].as_u64().unwrap() as usize,
                )
            })
            .collect(),
        expected: as_f32(&value["expected_target_output"]),
    }
}

/// Masks in exported fixtures come as JSON bools (`true`) or as 0/1 numbers
/// (`1`, `1.0`). The parser must accept both without panicking on the other
/// representation — a regression that broke `test_golden_real_step1_latent`.
#[test]
fn test_parse_golden_accepts_bool_and_numeric_masks() {
    let base = serde_json::json!({
        "num_blocks": 1,
        "hidden_dim": 8,
        "num_heads": 2,
        "intermediate_dim": 16,
        "in_channels": 4,
        "out_channels": 4,
        "context_dim": 8,
        "timestep": 1.0,
        "axes_dims": [2, 2, 4],
        "txt_embeddings": [0.0, 0.0],
        "latents": [0.0, 0.0, 0.0],
        "img_shapes": [[1, 1, 3]],
        "expected_target_output": [0.0, 0.0, 0.0],
    });

    let mut as_bool = base.clone();
    as_bool["image_pad_mask"] = serde_json::json!([false, true]);
    as_bool["txt_attention_mask"] = serde_json::json!([true, false]);
    let g = parse_golden(&as_bool);
    assert_eq!(g.mask, vec![false, true]);
    assert_eq!(g.txt_mask.as_deref(), Some(&[true, false][..]));

    let mut as_number = base;
    as_number["image_pad_mask"] = serde_json::json!([0, 1]);
    as_number["txt_attention_mask"] = serde_json::json!([1, 0.0]);
    let g = parse_golden(&as_number);
    assert_eq!(g.mask, vec![false, true]);
    assert_eq!(g.txt_mask.as_deref(), Some(&[true, false][..]));
}

fn rel_l2(out: &[f32], expected: &[f32]) -> f64 {
    let mut diff_sq = 0.0f64;
    let mut ref_sq = 0.0f64;
    for (a, b) in out.iter().zip(expected.iter()) {
        let d = *a as f64 - *b as f64;
        diff_sq += d * d;
        ref_sq += (*b as f64) * (*b as f64);
    }
    diff_sq.sqrt() / ref_sq.sqrt().max(1e-12)
}

#[test]
#[ignore = "requires fixtures/golden/dit_tiny.json from tools/dit_golden_export.py"]
fn test_golden_step1_latent() {
    let Some(fixture) = golden_fixture_path("fixtures/golden/dit_tiny.json") else {
        // Golden fixtures are local-only model output: skip when not exported.
        eprintln!(
            "SKIP test_golden_step1_latent: fixtures/golden/dit_tiny.json is absent — \
             export it with tools/dit_golden_export.py (user-run) to exercise this gate"
        );
        return;
    };
    let raw = std::fs::read_to_string(fixture).expect("read golden fixture");
    let value: serde_json::Value = serde_json::from_str(&raw).expect("parse golden fixture");
    let golden = parse_golden(&value);

    let bytes = create_dummy_dit_gguf(
        golden.config.num_blocks,
        golden.config.hidden_dim,
        golden.config.num_heads,
        golden.intermediate_dim,
        golden.config.in_channels,
    );
    let tmp = write_temp_gguf(&bytes);
    let file = GgufFile::open(tmp.path()).expect("open GGUF");
    let streamer = BlockStreamer::new(&file).expect("streamer");
    let model = DitModel::from_streamer(&streamer, golden.config).expect("build model");

    let cond = DitConditioning {
        txt_embeddings: &golden.txt,
        txt_attention_mask: golden.txt_mask.as_deref(),
        image_pad_mask: &golden.mask,
        img_shapes: &golden.shapes,
        latents: &golden.latents,
    };
    let out = model
        .forward(&cond, golden.timestep)
        .expect("golden forward");

    assert_eq!(out.len(), golden.expected.len());
    let l2 = rel_l2(&out, &golden.expected);
    eprintln!("tiny golden relative L2 = {l2:.3e}");
    assert!(l2 <= 1e-3, "tiny golden relative L2 {l2} exceeds 1e-3");
}

#[test]
#[ignore = "requires fixtures/golden/dit_real_step1.json (tools/dit_golden_export.py --checkpoint ... --dit-gguf ...) + the real BF16 GGUF"]
fn test_golden_real_step1_latent() {
    let Some(fixture) = golden_fixture_path("fixtures/golden/dit_real_step1.json") else {
        eprintln!(
            "SKIP test_golden_real_step1_latent: fixtures/golden/dit_real_step1.json is absent — \
             export it with tools/dit_golden_export.py --checkpoint <dir> --dit-gguf <bf16.gguf> \
             (user-run) before signing off Gate A"
        );
        return;
    };
    let raw = std::fs::read_to_string(fixture).expect("read golden fixture");
    let value: serde_json::Value = serde_json::from_str(&raw).expect("parse golden fixture");
    let golden = parse_golden(&value);

    let candidates = [
        std::path::PathBuf::from("data/models/qwen-image-2.1-UC-BF16.gguf"),
        std::path::PathBuf::from("../../data/models/qwen-image-2.1-UC-BF16.gguf"),
        std::path::Path::new(env!("CARGO_MANIFEST_DIR"))
            .parent()
            .unwrap()
            .parent()
            .unwrap()
            .join("data/models/qwen-image-2.1-UC-BF16.gguf"),
    ];
    let path = candidates
        .iter()
        .find(|p| p.exists())
        .expect("real GGUF model file must exist");
    let file = GgufFile::open(path).expect("open real GGUF file");
    let streamer = BlockStreamer::new(&file).expect("streamer");
    let model = DitModel::from_streamer(&streamer, golden.config).expect("build model");

    let cond = DitConditioning {
        txt_embeddings: &golden.txt,
        txt_attention_mask: golden.txt_mask.as_deref(),
        image_pad_mask: &golden.mask,
        img_shapes: &golden.shapes,
        latents: &golden.latents,
    };
    let out = model
        .forward(&cond, golden.timestep)
        .expect("real golden forward");

    assert_eq!(out.len(), golden.expected.len());
    let l2 = rel_l2(&out, &golden.expected);
    eprintln!("real golden relative L2 = {l2:.3e}");
    assert!(l2 <= 1e-3, "real golden relative L2 {l2} exceeds 1e-3");
}

// ---------------------------------------------------------------------------
// Real checkpoint inventory (kept from the pre-parity suite)
// ---------------------------------------------------------------------------

#[test]
#[ignore = "verifies real GGUF weights file in data/models/"]
fn test_verify_real_qwen21_dit_gguf() {
    let candidates = [
        std::path::PathBuf::from("data/models/qwen-image-2.1-UC-BF16.gguf"),
        std::path::PathBuf::from("../../data/models/qwen-image-2.1-UC-BF16.gguf"),
        std::path::Path::new(env!("CARGO_MANIFEST_DIR"))
            .parent()
            .unwrap()
            .parent()
            .unwrap()
            .join("data/models/qwen-image-2.1-UC-BF16.gguf"),
    ];
    let path = candidates
        .iter()
        .find(|p| p.exists())
        .expect("model file must exist");
    let file = GgufFile::open(path).expect("open real GGUF file");
    let streamer = BlockStreamer::new(&file).expect("create BlockStreamer");
    assert!(streamer.block_count() > 0, "must detect blocks");

    let weights = streamer.load_weights().expect("load all parity weights");
    assert_eq!(weights.img_in.len(), 4096 * 64);
    assert_eq!(weights.modulation.len(), 4 * 4096 * 4096);
    assert_eq!(weights.proj_out.len(), 64 * 4096);

    let b0 = streamer
        .load_block(0, 128)
        .expect("load block 0 from real GGUF");
    assert_eq!(b0.attn_q.len(), 4096 * 4096);
    assert_eq!(b0.q_norm.len(), 128);
    assert_eq!(b0.k_norm.len(), 128);
    assert_eq!(b0.mlp_gate.len(), 12288 * 4096);
}

// Keep RopeTables referenced when the golden test is compiled out.
const _: Option<RopeTables> = None;

#[test]
fn test_step_fingerprint_stable_and_invalidated() {
    // 1 ref (2x2 latents = 4 tokens) + target (2x2): prefix tokens 4, target
    // tokens 4, in_channels 16 → prefix elems 64.
    let shapes = [(1usize, 2usize, 2usize), (1usize, 2usize, 2usize)];
    let mask = vec![false, true, true];
    let embeddings: Vec<f32> = (0..48).map(|i| i as f32 * 0.25).collect();
    let latents: Vec<f32> = (0..128).map(|i| i as f32 * 0.125).collect();

    let base = kokorin_dit::gpu::step_fingerprint(&embeddings, &mask, &latents, &shapes, 8, 4, 16);
    assert_ne!(base, 0);
    assert_eq!(
        base,
        kokorin_dit::gpu::step_fingerprint(&embeddings, &mask, &latents, &shapes, 8, 4, 16),
        "the same invariant inputs must fingerprint the same"
    );

    // One embedding value changed: the cache must be invalidated.
    let mut moved = embeddings.clone();
    moved[37] += 1.0;
    assert_ne!(
        base,
        kokorin_dit::gpu::step_fingerprint(&moved, &mask, &latents, &shapes, 8, 4, 16),
        "changed embedding content must invalidate the cache"
    );

    // A PREFIX-latent value changed (reference rows): must invalidate — the
    // cached prefix K/V depends on those rows.
    let mut moved_lat = latents.clone();
    moved_lat[3] += 1.0;
    assert_ne!(
        base,
        kokorin_dit::gpu::step_fingerprint(&embeddings, &mask, &moved_lat, &shapes, 8, 4, 16),
        "changed prefix-latent content must invalidate the cache"
    );

    // A TARGET-latent value changed (the row block the sampler evolves every
    // step): must NOT invalidate — per-step identity would otherwise break
    // and silently disable the txt cache and the KV-cache decode.
    let mut moved_target = latents.clone();
    moved_target[64] += 1.0;
    assert_eq!(
        base,
        kokorin_dit::gpu::step_fingerprint(&embeddings, &mask, &moved_target, &shapes, 8, 4, 16),
        "changed target latents must keep the job fingerprint stable"
    );

    // A different latents length invalidates.
    let shorter = latents[..96].to_vec();
    assert_ne!(
        base,
        kokorin_dit::gpu::step_fingerprint(&embeddings, &mask, &shorter, &shapes, 8, 4, 16)
    );

    // Different shape / geometry also invalidates.
    assert_ne!(
        base,
        kokorin_dit::gpu::step_fingerprint(&embeddings, &mask, &latents, &[(1, 2, 2)], 8, 4, 16)
    );
    assert_ne!(
        base,
        kokorin_dit::gpu::step_fingerprint(&embeddings, &mask, &latents, &shapes, 16, 4, 16)
    );
}

#[test]
fn test_failed_block_step_invalidates_the_kv_capture() {
    use kokorin_dit::DitError;
    let mut runner = kokorin_dit::gpu::GpuDiTRunner::new(None);
    runner.kv_cache_enabled = true;
    runner.kv_capture_fingerprint = 42; // capture complete for job 42

    // A failed step (the scratch — cache included — is already dropped by
    // the failing block) must not leave the capture valid: the next step
    // would rebuild a ZEROED cache and silently decode garbage prefix K/V.
    let err = runner
        .finish_kv_capture_step(
            false,
            42,
            Err(DitError::InvalidShape("decode failed".to_string())),
        )
        .expect_err("the error must propagate");
    assert_eq!(
        runner.kv_capture_fingerprint, 0,
        "a failed step must force a fresh prefill"
    );
    assert!(err.to_string().contains("decode failed"));

    // A completed capture marks the job decode-ready again.
    runner
        .finish_kv_capture_step(true, 42, Ok(()))
        .expect("success propagates");
    assert_eq!(runner.kv_capture_fingerprint, 42);

    // An uncached step leaves the marker alone.
    runner
        .finish_kv_capture_step(false, 43, Ok(()))
        .expect("success propagates");
    assert_eq!(runner.kv_capture_fingerprint, 42);
}

#[test]
fn test_stage_timing_is_off_by_default() {
    let mut runner = kokorin_dit::gpu::GpuDiTRunner::new_with_yield_every(4, None);
    assert_eq!(runner.timing().total_ms(), 0.0);
    // Disabled marks are no-ops and cannot fail on a device-less host.
    runner.mark(kokorin_dit::gpu::DiTStage::Attention).unwrap();
    assert_eq!(runner.timing().total_ms(), 0.0);
    assert_eq!(runner.timing().blocks, 0);

    runner.set_timing_enabled(true);
    assert_eq!(runner.timing().total_ms(), 0.0);
    runner.set_timing_enabled(false);
    assert_eq!(runner.timing().total_ms(), 0.0);
}
