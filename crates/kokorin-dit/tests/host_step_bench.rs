//! Host-side (CPU) cost of the per-step DiT prelude at reference dimensions.
//!
//! The denoise loop runs the timestep embedding, the shared modulation MLP and
//! the final AdaLN scale row on the host before the GPU block loop starts, and
//! it casts/copy the joint sequence back from the device afterwards. This bench
//! measures that fixed per-step cost so the host share of a step is measured
//! rather than assumed: `cargo test --release -- --ignored --nocapture`.

use kokorin_dit::{
    build_rope_tables, cast_slice_bf16, compute_modulation_params, compute_timestep_embedding,
    linear, rms_norm_zero_centered, silu, DitConditioning, DitConfig, JointLayout, TIME_EMBED_DIM,
    TIME_FACTOR, TIME_MAX_PERIOD,
};
use std::time::Instant;

/// Reference dimensions: hidden 4096, 1024 text rows, 832x1216 target image
/// (52 x 76 = 3952 latent tokens) → joint sequence 4976 tokens.
const HIDDEN: usize = 4096;
const TXT_ROWS: usize = 1024;
const TARGET_TOKENS: usize = 52 * 76;
const SEQ: usize = TXT_ROWS + TARGET_TOKENS;

fn weight_rows(n: usize) -> Vec<f32> {
    // Deterministic small non-zero weights: keeps the measured loops from
    // collapsing into denormal arithmetic without changing their shape.
    vec![0.001f32; n]
}

/// Runs `iters` iterations of `f`, timing them, and sinks a value-derived sum so
/// the optimizer cannot delete the arithmetic it is measuring.
fn measure(label: &str, iters: usize, f: impl Fn(usize) -> f64) -> f64 {
    let mut sink: f64 = 0.0;
    let start = Instant::now();
    for i in 0..iters {
        sink += f(i);
    }
    let total = start.elapsed().as_secs_f64() * 1000.0;
    let per = total / iters as f64;
    println!("{label}: {per:.3} ms (sink {sink:.6})");
    per
}

/// The slot mask for a text-only prompt over one target image: `TXT_ROWS` text
/// slots followed by `TARGET_TOKENS / 4` vision slots.
fn joint_mask() -> Vec<bool> {
    let mut mask = vec![false; TXT_ROWS + TARGET_TOKENS / 4];
    mask[TXT_ROWS..].iter_mut().for_each(|slot| *slot = true);
    mask
}

fn layout_for(mask: &[bool], txt_embeddings: &[f32], latents: &[f32]) -> JointLayout {
    JointLayout::build(
        &DitConditioning {
            txt_embeddings,
            txt_attention_mask: None,
            image_pad_mask: mask,
            img_shapes: &[(1, 52, 76)],
            latents,
        },
        64,
    )
    .expect("joint layout")
}

#[test]
#[ignore]
fn bench_host_step_prelude_reference_dims() {
    let config = DitConfig::qwen21_image();

    let time_l1 = weight_rows(HIDDEN * TIME_EMBED_DIM);
    let time_l2 = weight_rows(HIDDEN * HIDDEN);
    let modulation = weight_rows(4 * HIDDEN * HIDDEN);
    let norm_out = weight_rows(HIDDEN * HIDDEN);
    let txt_norm = weight_rows(HIDDEN);
    let txt_embeddings: Vec<f32> = vec![0.01f32; TXT_ROWS * config.context_dim];
    let latents: Vec<f32> = vec![0.0f32; TARGET_TOKENS * 64];

    // Timestep embedding for both rows (t and t = 0).
    let temb_ms = measure("compute_timestep_embedding x2", 5, |i| {
        let t = 0.5 + 0.001 * i as f32;
        let a = compute_timestep_embedding(
            t,
            &time_l1,
            &time_l2,
            HIDDEN,
            TIME_EMBED_DIM,
            TIME_MAX_PERIOD,
            TIME_FACTOR,
        );
        let b = compute_timestep_embedding(
            0.0,
            &time_l1,
            &time_l2,
            HIDDEN,
            TIME_EMBED_DIM,
            TIME_MAX_PERIOD,
            TIME_FACTOR,
        );
        a[0] as f64 + b[HIDDEN - 1] as f64
    });

    // Shared modulation MLP over both rows: 2 x (4096 -> 16384).
    let mod_ms = measure("compute_modulation_params (2 rows)", 5, |i| {
        let temb = vec![0.1f32 + 0.001 * i as f32; HIDDEN];
        let params = compute_modulation_params(&temb, &temb, &modulation, HIDDEN);
        params.scale_attn[0] as f64 + params.gate_mlp[2 * HIDDEN - 1] as f64
    });

    // Final AdaLN scale row: linear(silu(temb_t), norm_out.linear).
    let scale_ms = measure("final_scale_row", 5, |i| {
        let silu_c: Vec<f32> = vec![0.1f32 + 0.001 * i as f32; HIDDEN]
            .iter()
            .map(|&v| silu(v))
            .collect();
        let row = linear(&silu_c, &norm_out, HIDDEN, HIDDEN);
        row[0] as f64 + row[HIDDEN - 1] as f64
    });

    // Zero-centered text RMSNorm (recomputed every step today).
    let norm_ms = measure("rms_norm_zero_centered (txt rows)", 5, |i| {
        let normed = rms_norm_zero_centered(&txt_embeddings, &txt_norm, 1e-6);
        normed[i] as f64 + normed[normed.len() - 1] as f64
    });

    // RoPE tables for the joint sequence (invariant across steps).
    let mask = joint_mask();
    let layout = layout_for(&mask, &txt_embeddings, &latents);
    let rope_ms = measure("build_rope_tables (joint seq)", 5, |i| {
        let tables = build_rope_tables(
            &[(1, 52, 76)],
            &layout.image_pad_mask,
            config.axes_dims,
            config.theta,
        )
        .expect("rope tables");
        tables.cos[i] as f64 + tables.sin[tables.sin.len() - 1] as f64
    });

    // bf16 cast of the joint sequence (upload path), sink-checked.
    let seq_f32: Vec<f32> = (0..SEQ * HIDDEN).map(|i| (i % 97) as f32 * 0.01).collect();
    let cast_ms = measure("cast_slice_bf16 (joint seq)", 5, |i| {
        let bf = cast_slice_bf16(&seq_f32);
        bf[i].to_f32() as f64 + bf[bf.len() - 1].to_f32() as f64
    });

    let total = temb_ms + mod_ms + scale_ms + norm_ms + rope_ms + cast_ms;
    println!("TOTAL host prelude per step: {total:.3} ms");
    assert!(total > 0.0);
}
