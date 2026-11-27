//! CPU-only fail-loud contract tests for the full-VRAM Q8_0-resident LM
//! loader (crates/kokorin-encoder/src/resident.rs). Every case here trips in
//! the header-only validation walk of `ResidentLmQ8::from_gguf`, which runs
//! BEFORE the VRAM preflight and before any device allocation — so plain
//! `cargo test` exercises them without a GPU.

use kokorin_encoder::ResidentLmQ8;
use kokorin_gguf::{testutil::GgufBuilder, GgmlDType, GgufFile};

const HIDDEN: usize = 16;
const Q_DIM: usize = 16;
const KV_DIM: usize = 8;
const INTER: usize = 32;
const HEAD_DIM: usize = 8;

/// Raw Q8_0 payload with a f16 scale of 1.0 and equal i8 deltas.
fn q8_0_bytes(n_elements: usize) -> Vec<u8> {
    assert_eq!(n_elements % 32, 0);
    let scale = half::f16::from_f32(1.0).to_le_bytes();
    let mut out = Vec::with_capacity(n_elements / 32 * 34);
    for _ in 0..n_elements / 32 {
        out.extend_from_slice(&scale);
        out.extend_from_slice(&[3u8; 32]);
    }
    out
}

fn f32_bytes(values: &[f32]) -> Vec<u8> {
    values.iter().flat_map(|v| v.to_le_bytes()).collect()
}

/// Tensor accumulator with replace-by-name semantics: a contract break is
/// expressed by re-adding a tensor the synthetic block already added — the
/// GGUF format forbids duplicates, so the set must swap in place.
#[derive(Default)]
struct TensorSet {
    tensors: Vec<(String, Vec<u64>, u32, Vec<u8>)>,
}

impl TensorSet {
    fn add(mut self, name: &str, dims: &[u64], dtype: GgmlDType, data: Vec<u8>) -> Self {
        let entry = (name.to_string(), dims.to_vec(), dtype.id(), data);
        match self.tensors.iter_mut().find(|(n, ..)| *n == name) {
            Some(slot) => *slot = entry,
            None => self.tensors.push(entry),
        }
        self
    }

    fn linear(self, l: usize, suffix: &str, out: usize, input: usize) -> Self {
        let n = out * input;
        self.add(
            &format!("blk.{l}.{suffix}.weight"),
            &[input as u64, out as u64], // GGUF dims: innermost-first
            GgmlDType::Q8_0,
            q8_0_bytes(n),
        )
    }

    fn norm(self, l: usize, suffix: &str, n_elements: usize) -> Self {
        self.add(
            &format!("blk.{l}.{suffix}.weight"),
            &[n_elements as u64],
            GgmlDType::F32,
            f32_bytes(&vec![1.0; n_elements]),
        )
    }

    /// Adds one block: 7 Q8_0 linears + required F32 norms; q/k norms only
    /// when `with_qk_norms`.
    fn block(self, l: usize, with_qk_norms: bool, gate_out_features: usize) -> Self {
        let s = self
            .norm(l, "attn_norm", HIDDEN)
            .norm(l, "ffn_norm", HIDDEN);
        let s = if with_qk_norms {
            s.norm(l, "attn_q_norm", HEAD_DIM)
                .norm(l, "attn_k_norm", HEAD_DIM)
        } else {
            s
        };
        let s = s.linear(l, "attn_q", Q_DIM, HIDDEN);
        let s = s.linear(l, "attn_k", KV_DIM, HIDDEN);
        let s = s.linear(l, "attn_v", KV_DIM, HIDDEN);
        let s = s.linear(l, "attn_out", HIDDEN, Q_DIM);
        let s = s.linear(l, "ffn_gate", gate_out_features, HIDDEN);
        let s = s.linear(l, "ffn_up", gate_out_features, HIDDEN);
        s.linear(l, "ffn_down", HIDDEN, gate_out_features)
    }

    fn open(self) -> GgufFile {
        let mut b = GgufBuilder::new().kv_str("general.architecture", "qwen21");
        for (name, dims, dtype_id, data) in self.tensors {
            b = b.tensor(&name, &dims, dtype_id, data);
        }
        let bytes = b.build();
        // Leak the tempdir so the mapping outlives the returned file handle
        // in the test body; these tests are short-lived and bounded.
        let dir = Box::leak(Box::new(tempfile::tempdir().expect("tempdir")));
        let path = dir.path().join("resident-lm-contract.gguf");
        std::fs::write(&path, &bytes).expect("write gguf");
        GgufFile::open(&path).expect("open gguf")
    }
}

fn load(file: &GgufFile, num_layers: usize) -> Result<ResidentLmQ8, kokorin_encoder::EncoderError> {
    ResidentLmQ8::from_gguf(file, num_layers, HIDDEN, 2, 1, HEAD_DIM, None)
}

#[test]
fn non_q8_0_linear_fails_loud_naming_tensor_and_dtype() {
    let file = TensorSet::default()
        .block(0, true, INTER)
        .block(1, false, INTER)
        // Break exactly one dtype: attn_q stored as F32.
        .add(
            "blk.0.attn_q.weight",
            &[HIDDEN as u64, Q_DIM as u64],
            GgmlDType::F32,
            f32_bytes(&vec![0.01; Q_DIM * HIDDEN]),
        )
        .open();
    let err = load(&file, 2).expect_err("f32 linear must be rejected");
    let message = err.to_string();
    assert!(message.contains("requires Q8_0 tensor"), "{message}");
    assert!(message.contains("blk.0.attn_q.weight"), "{message}");
    assert!(message.contains("found f32"), "{message}");
}

#[test]
fn linear_shape_mismatch_from_caller_dims_fails_loud() {
    let file = TensorSet::default()
        .block(0, true, INTER)
        .block(1, false, INTER)
        // attn_k with in_features 8 instead of hidden 16.
        .add(
            "blk.0.attn_k.weight",
            &[8u64, KV_DIM as u64],
            GgmlDType::Q8_0,
            q8_0_bytes(8 * KV_DIM),
        )
        .open();
    let err = load(&file, 2).expect_err("shape mismatch must be rejected");
    let message = err.to_string();
    assert!(message.contains("blk.0.attn_k.weight"), "{message}");
    assert!(message.contains("in_features 8, expected 16"), "{message}");
}

#[test]
fn non_uniform_blocks_fail_loud() {
    let file = TensorSet::default()
        .block(0, true, INTER)
        // Block 1's MLP intermediate is 24, block 0's is 32.
        .block(1, false, 24)
        .open();
    let err = load(&file, 2).expect_err("non-uniform blocks must be rejected");
    let message = err.to_string();
    assert!(message.contains("blk.1.ffn_gate.weight"), "{message}");
    assert!(
        message.contains("out_features 24, expected 32"),
        "{message}"
    );
    assert!(message.contains("blocks must be uniform"), "{message}");
}

#[test]
fn zero_layer_load_fails_loud() {
    let file = TensorSet::default().block(0, true, INTER).open();
    let err = load(&file, 0).expect_err("num_layers 0 must be rejected");
    assert!(err.to_string().contains("num_layers >= 1"), "{err}");
}

#[test]
fn wrong_norm_size_fails_loud() {
    let file = TensorSet::default()
        .block(0, true, INTER)
        .block(1, false, INTER)
        // attn_norm with 12 elements instead of hidden 16.
        .add(
            "blk.0.attn_norm.weight",
            &[12u64],
            GgmlDType::F32,
            f32_bytes(&[1.0; 12]),
        )
        .open();
    let err = load(&file, 2).expect_err("wrong norm size must be rejected");
    let message = err.to_string();
    assert!(message.contains("blk.0.attn_norm.weight"), "{message}");
    assert!(message.contains("12 elements, expected 16"), "{message}");
}

#[test]
fn q8_0_tensor_with_partial_tail_block_fails_loud() {
    // blk.0.attn_q.weight with 17 × 16 = 272 elements. byte_len rounds the
    // payload up to ceil(272/32) = 9 whole blocks (306 bytes), so the file
    // is structurally readable — exactly the silent-garbage case: the dequant
    // kernel consumes whole 32-element blocks and the 16-element tail would
    // never be written into the scratch. The loader must reject it loud.
    let file = TensorSet::default()
        .block(0, true, INTER)
        .block(1, false, INTER)
        .add(
            "blk.0.attn_q.weight",
            &[16u64, 17u64], // GGUF dims: n = 272, 272 % 32 = 16
            GgmlDType::Q8_0,
            vec![0u8; 9 * 34],
        )
        .open();
    let err = load(&file, 2).expect_err("partial-tail Q8_0 must be rejected");
    let message = err.to_string();
    assert!(message.contains("blk.0.attn_q.weight"), "{message}");
    assert!(
        message.contains("not a multiple of the 32-element Q8_0 block size"),
        "{message}"
    );
}

#[test]
fn missing_required_norm_fails_loud() {
    // Block 0 gets attn_norm but no ffn_norm at all.
    let file = TensorSet::default()
        .norm(0, "attn_norm", HIDDEN)
        .linear(0, "attn_q", Q_DIM, HIDDEN)
        .linear(0, "attn_k", KV_DIM, HIDDEN)
        .linear(0, "attn_v", KV_DIM, HIDDEN)
        .linear(0, "attn_out", HIDDEN, Q_DIM)
        .linear(0, "ffn_gate", INTER, HIDDEN)
        .linear(0, "ffn_up", INTER, HIDDEN)
        .linear(0, "ffn_down", HIDDEN, INTER)
        .block(1, false, INTER)
        .open();
    let err = load(&file, 2).expect_err("missing ffn_norm must be rejected");
    assert!(
        err.to_string()
            .contains("missing tensor in encoder GGUF: blk.0.ffn_norm.weight"),
        "{err}"
    );
}
