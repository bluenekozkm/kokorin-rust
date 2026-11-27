//! Tests for `DitModel::from_streamer_streaming`: the streaming model keeps
//! only global weights resident and forwards block-by-block through
//! `forward_streaming`, with a fail-loud `forward` guard.

use kokorin_dit::conditioning::DitConditioning;
use kokorin_dit::model::{DitConfig, DitModel};
use kokorin_dit::streaming::BlockStreamer;
use kokorin_dit::{DitError, TIME_EMBED_DIM, TIME_FACTOR, TIME_MAX_PERIOD};
use kokorin_gguf::testutil::create_dummy_dit_gguf;
use kokorin_gguf::GgufFile;
use std::io::Write;

/// Tiny config over the parity graph: hidden 64, 2 heads (head_dim 32), axes
/// [4, 14, 14], `num_blocks` blocks.
fn tiny_config(num_blocks: usize) -> DitConfig {
    DitConfig {
        hidden_dim: 64,
        num_blocks,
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

struct TwoBlockFixture {
    _tmp: tempfile::NamedTempFile,
    file: GgufFile,
}

fn two_block_fixture() -> TwoBlockFixture {
    let mut tmp = tempfile::NamedTempFile::new().expect("tempfile");
    tmp.write_all(&create_dummy_dit_gguf(2, 64, 2, 128, 64))
        .expect("write dummy gguf");
    let file = GgufFile::open(tmp.path()).expect("open GGUF");
    TwoBlockFixture { _tmp: tmp, file }
}

fn test_inputs() -> (Vec<f32>, Vec<bool>, Vec<f32>) {
    let (hh, ww) = (2usize, 2usize);
    let target_tokens = hh * ww;
    let vlm_len = 3usize;
    let txt = vec![0.2f32; vlm_len * 64];
    let mut mask = vec![false; vlm_len];
    mask.extend(std::iter::repeat_n(true, target_tokens / 4));
    let latents: Vec<f32> = (0..target_tokens * 64)
        .map(|i| ((i % 13) as f32 - 6.0f32) * 0.05)
        .collect();
    (txt, mask, latents)
}

fn cond_for<'a>(txt: &'a [f32], mask: &'a [bool], latents: &'a [f32]) -> DitConditioning<'a> {
    DitConditioning {
        txt_embeddings: txt,
        txt_attention_mask: None,
        image_pad_mask: mask,
        img_shapes: &[(1, 2, 2)],
        latents,
    }
}

#[test]
fn streaming_constructor_skips_block_materialization() {
    let fx = two_block_fixture();
    let streamer = BlockStreamer::new(&fx.file).expect("streamer");
    let model = DitModel::from_streamer_streaming(&streamer, tiny_config(2)).expect("model");
    assert!(model.blocks.is_empty(), "blocks must stay on storage");
    // Globals are loaded and validated.
    assert_eq!(model.weights.img_in.len(), 64 * 64);
}

#[test]
fn streaming_forward_matches_in_memory_forward() {
    let fx = two_block_fixture();
    let streamer = BlockStreamer::new(&fx.file).expect("streamer");
    let (txt, mask, latents) = test_inputs();
    let cond = cond_for(&txt, &mask, &latents);

    let resident = DitModel::from_streamer(&streamer, tiny_config(2)).expect("resident model");
    let streaming =
        DitModel::from_streamer_streaming(&streamer, tiny_config(2)).expect("streaming model");

    let expected = resident.forward(&cond, 0.25).expect("in-memory forward");
    let got = streaming
        .forward_streaming(&streamer, &cond, 0.25)
        .expect("streaming forward");

    assert_eq!(got.len(), expected.len());
    for (a, b) in expected.iter().zip(got.iter()) {
        assert!((a - b).abs() < 1e-6, "streaming must match in-memory");
    }
    // Non-vacuous: deterministic non-zero weights produce non-zero output.
    assert!(got.iter().any(|&v| v.abs() > 1e-6));
}

#[test]
fn forward_on_streaming_model_fails_loud() {
    let fx = two_block_fixture();
    let streamer = BlockStreamer::new(&fx.file).expect("streamer");
    let (txt, mask, latents) = test_inputs();
    let cond = cond_for(&txt, &mask, &latents);
    let model = DitModel::from_streamer_streaming(&streamer, tiny_config(2)).expect("model");
    let err = model
        .forward(&cond, 0.25)
        .expect_err("forward without resident blocks must fail loud");
    assert!(matches!(err, DitError::InvalidShape(_)));
}

#[test]
fn streaming_forward_honors_depth_prefix() {
    let fx = two_block_fixture();
    let streamer = BlockStreamer::new(&fx.file).expect("streamer");
    let (txt, mask, latents) = test_inputs();
    let cond = cond_for(&txt, &mask, &latents);

    // Depth-1 prefix: resident model with num_blocks=1 vs streaming model
    // capped at num_blocks=1 must agree.
    let resident = DitModel::from_streamer(&streamer, tiny_config(1)).expect("resident depth 1");
    let streaming =
        DitModel::from_streamer_streaming(&streamer, tiny_config(1)).expect("streaming depth 1");

    let expected = resident.forward(&cond, 0.25).expect("in-memory forward");
    let got = streaming
        .forward_streaming(&streamer, &cond, 0.25)
        .expect("streaming forward");
    for (a, b) in expected.iter().zip(got.iter()) {
        assert!((a - b).abs() < 1e-6, "depth prefix must be identical");
    }

    // The full-depth result must differ from the depth-1 result (the second
    // block actually contributes).
    let full = DitModel::from_streamer(&streamer, tiny_config(2))
        .expect("resident full")
        .forward(&cond, 0.25)
        .expect("in-memory forward");
    assert!(
        full.iter()
            .zip(got.iter())
            .any(|(a, b)| (a - b).abs() > 1e-9),
        "depth-1 prefix must differ from full depth"
    );
}
