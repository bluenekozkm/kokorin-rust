//! Tests for `DitModel::set_lora` attach semantics: a model accepts exactly
//! one adapter (double-attach fails loud because the weight-space bake — CPU
//! blocks merged at attach, resident GPU blocks baked in place — is
//! cumulative and must stay one-shot), dimension mismatches fail loud through
//! `merge_into_cpu_blocks`, and a failed attach leaves the model untouched.
//! The GPU-side bake semantics live in `dit_lora_epoch_tests.rs`.

use kokorin_dit::model::{DitConfig, DitModel};
use kokorin_dit::streaming::BlockStreamer;
use kokorin_dit::{DitError, TIME_EMBED_DIM, TIME_FACTOR, TIME_MAX_PERIOD};
use kokorin_gguf::testutil::create_dummy_dit_gguf;
use kokorin_gguf::GgufFile;
use serde_json::json;
use std::io::Write;
use std::path::Path;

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

struct Fixture {
    _tmp: tempfile::NamedTempFile,
    file: GgufFile,
}

fn fixture() -> Fixture {
    let mut tmp = tempfile::NamedTempFile::new().expect("tempfile");
    tmp.write_all(&create_dummy_dit_gguf(2, 64, 2, 128, 64))
        .expect("write dummy gguf");
    let file = GgufFile::open(tmp.path()).expect("open GGUF");
    Fixture { _tmp: tmp, file }
}

fn resident_model(fx: &Fixture) -> DitModel {
    let streamer = BlockStreamer::new(&fx.file).expect("streamer");
    DitModel::from_streamer(&streamer, tiny_config(2)).expect("resident model")
}

/// Writes a tiny safetensors LoRA: one `transformer_blocks.0.attn.to_q` A/B
/// pair (rank 4) with an explicit in_features/out_features and alpha.
fn write_lora(in_features: usize, out_features: usize, alpha: f32) -> Vec<u8> {
    let rank = 4usize;
    let a_name = "transformer_blocks.0.attn.to_q.lora_A.default.weight";
    let b_name = "transformer_blocks.0.attn.to_q.lora_B.default.weight";
    let alpha_name = "transformer_blocks.0.attn.to_q.alpha";

    let mut header = serde_json::Map::new();
    let mut payload = Vec::new();
    let mut add = |header: &mut serde_json::Map<String, serde_json::Value>,
                   name: &str,
                   shape: [usize; 2],
                   values: Vec<f32>| {
        let start = payload.len();
        for v in values {
            payload.extend_from_slice(&half::bf16::from_f32(v).to_le_bytes());
        }
        header.insert(
            name.to_owned(),
            json!({"dtype": "BF16", "shape": shape, "data_offsets": [start, payload.len()]}),
        );
    };
    let a_values: Vec<f32> = (0..rank * in_features)
        .map(|i| if i % 3 == 0 { 0.5 } else { 0.0 })
        .collect();
    let b_values: Vec<f32> = (0..out_features * rank)
        .map(|i| if i % 5 == 0 { 0.5 } else { 0.0 })
        .collect();
    add(&mut header, a_name, [rank, in_features], a_values);
    add(&mut header, b_name, [out_features, rank], b_values);
    // alpha scalar as F32.
    let start = payload.len();
    payload.extend_from_slice(&alpha.to_le_bytes());
    header.insert(
        alpha_name.to_owned(),
        json!({"dtype": "F32", "shape": [1], "data_offsets": [start, payload.len()]}),
    );

    let header_bytes = serde_json::to_string(&header)
        .expect("serialize header")
        .into_bytes();
    let mut out = (header_bytes.len() as u64).to_le_bytes().to_vec();
    out.extend_from_slice(&header_bytes);
    out.extend_from_slice(&payload);
    out
}

fn load_lora(
    dir: &Path,
    in_features: usize,
    out_features: usize,
    alpha: f32,
) -> kokorin_dit::lora::DitLoraModel {
    let bytes = write_lora(in_features, out_features, alpha);
    let path = dir.join("attach_lora.safetensors");
    std::fs::write(&path, &bytes).expect("write lora file");
    kokorin_dit::lora::DitLoraModel::from_safetensors(&path, 1.0, None)
        .expect("load synthetic lora")
}

#[test]
fn set_lora_twice_fails_loud() {
    let fx = fixture();
    let dir = tempfile::tempdir().expect("tempdir");
    let mut model = resident_model(&fx);

    let before = model.blocks[0].attn_q.clone();
    let lora = load_lora(dir.path(), 64, 64, 8.0);
    model.set_lora(lora).expect("first attach must succeed");
    assert!(model.lora.is_some(), "adapter must be recorded");

    let second = load_lora(dir.path(), 64, 64, 4.0);
    let err = model
        .set_lora(second)
        .expect_err("double attach must fail loud");
    match &err {
        DitError::LoraError(msg) => {
            assert!(
                msg.contains("already attached"),
                "error must explain the double attach, got: {msg}"
            );
        }
        other => panic!("expected DitError::LoraError, got {other:?}"),
    }
    // The first attach baked real deltas into block 0 (alpha 8 / rank 4
    // times the sparse A/B patterns is non-zero), and the failed second
    // attach must not have changed anything further.
    assert_ne!(
        model.blocks[0].attn_q, before,
        "first attach must bake deltas into resident blocks"
    );
}

#[test]
fn set_lora_dimension_mismatch_fails_loud_and_leaves_model_unattached() {
    let fx = fixture();
    let dir = tempfile::tempdir().expect("tempdir");
    let mut model = resident_model(&fx);

    let before = model.blocks[0].attn_q.clone();
    // in_features 32 does not match the hidden-64 attn_q tensor.
    let lora = load_lora(dir.path(), 32, 64, 8.0);
    let err = model
        .set_lora(lora)
        .expect_err("dimension mismatch must fail loud");
    match &err {
        DitError::LoraError(msg) => {
            assert!(
                msg.contains("attn.to_q") && msg.contains("block 0"),
                "error must name target and block, got: {msg}"
            );
        }
        other => panic!("expected DitError::LoraError, got {other:?}"),
    }
    assert!(model.lora.is_none(), "failed attach must not be recorded");
    assert_eq!(
        model.blocks[0].attn_q, before,
        "failed attach must leave resident blocks untouched"
    );
}
