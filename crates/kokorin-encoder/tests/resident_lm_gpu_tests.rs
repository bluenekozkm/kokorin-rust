//! End-to-end tests for the full-VRAM Q8_0-resident LM loader
//! (crates/kokorin-encoder/src/resident.rs). Opt-in: plain `cargo test`
//! stays CPU-only; every dispatch here is a bounded backend
//! dequant/transpose on a tiny synthetic model.
//!
//! Run on the target card:
//!
//! ```text
//! cargo test -p kokorin-encoder --features gpu-tests -- --ignored --nocapture resident_lm
//! ```

#![cfg(feature = "gpu-tests")]

use half::{bf16, f16};
use kokorin_backend::HipDevice;
use kokorin_encoder::ResidentLmQ8;
use kokorin_gguf::{testutil::GgufBuilder, GgmlDType, GgufFile};
use std::sync::Mutex;

static GPU_TEST_MUTEX: Mutex<()> = Mutex::new(());

/// Locks the device-test mutex; tolerates a poisoned lock from an earlier
/// panicking test so the remaining tests still report their own result.
fn gpu_lock() -> std::sync::MutexGuard<'static, ()> {
    GPU_TEST_MUTEX
        .lock()
        .unwrap_or_else(|poisoned| poisoned.into_inner())
}

const HIDDEN: usize = 16;
const Q_DIM: usize = 16;
const KV_DIM: usize = 8;
const INTER: usize = 32;
const HEAD_DIM: usize = 8;
const NUM_LAYERS: usize = 2;
const DELTA: i8 = 3;

/// Raw Q8_0 payload: `n / 32` blocks of 34 bytes — f16 scale 1.0 plus 32
/// equal i8 deltas, so every dequantized element is exactly `delta`.
fn q8_0_bytes(n_elements: usize) -> Vec<u8> {
    assert_eq!(
        n_elements % 32,
        0,
        "test geometry must fill whole Q8_0 blocks"
    );
    let scale = f16::from_f32(1.0).to_le_bytes();
    let mut out = Vec::with_capacity(n_elements / 32 * 34);
    for _ in 0..n_elements / 32 {
        out.extend_from_slice(&scale);
        out.extend_from_slice(&[DELTA as u8; 32]);
    }
    out
}

fn f32_bytes(values: &[f32]) -> Vec<u8> {
    values.iter().flat_map(|v| v.to_le_bytes()).collect()
}

/// Adds one block's 7 Q8_0 linears + required norms; q/k norms only on
/// block 0 (exercises the optional-norm and lazy-scratch paths).
fn add_block(
    b: GgufBuilder,
    l: usize,
    with_qk_norms: bool,
    gate_out_features: usize,
) -> GgufBuilder {
    let linear = |b: GgufBuilder, suffix: &str, out: usize, input: usize| {
        let n = out * input;
        b.tensor(
            &format!("blk.{l}.{suffix}.weight"),
            &[input as u64, out as u64], // GGUF dims: innermost-first
            GgmlDType::Q8_0.id(),
            q8_0_bytes(n),
        )
    };
    let b = b
        .tensor(
            &format!("blk.{l}.attn_norm.weight"),
            &[HIDDEN as u64],
            GgmlDType::F32.id(),
            f32_bytes(&[1.0; HIDDEN]),
        )
        .tensor(
            &format!("blk.{l}.ffn_norm.weight"),
            &[HIDDEN as u64],
            GgmlDType::F32.id(),
            f32_bytes(&[1.0; HIDDEN]),
        );
    let b = if with_qk_norms {
        b.tensor(
            &format!("blk.{l}.attn_q_norm.weight"),
            &[HEAD_DIM as u64],
            GgmlDType::F32.id(),
            f32_bytes(&[1.0; HEAD_DIM]),
        )
        .tensor(
            &format!("blk.{l}.attn_k_norm.weight"),
            &[HEAD_DIM as u64],
            GgmlDType::F32.id(),
            f32_bytes(&[1.0; HEAD_DIM]),
        )
    } else {
        b
    };
    let b = linear(b, "attn_q", Q_DIM, HIDDEN);
    let b = linear(b, "attn_k", KV_DIM, HIDDEN);
    let b = linear(b, "attn_v", KV_DIM, HIDDEN);
    let b = linear(b, "attn_out", HIDDEN, Q_DIM);
    let b = linear(b, "ffn_gate", gate_out_features, HIDDEN);
    let b = linear(b, "ffn_up", gate_out_features, HIDDEN);
    linear(b, "ffn_down", HIDDEN, gate_out_features)
}

/// Tiny synthetic 2-block LM GGUF: hidden 16, q 2×8, kv 1×8, MLP 32.
fn write_synthetic_lm(dir: &std::path::Path) -> std::path::PathBuf {
    let b = GgufBuilder::new().kv_str("general.architecture", "qwen21");
    let b = add_block(b, 0, true, INTER);
    let b = add_block(b, 1, false, INTER);
    let path = dir.join("resident-lm-synthetic.gguf");
    std::fs::write(&path, b.build()).expect("write synthetic LM gguf");
    path
}

/// Q8 bytes per block: (256 + 128 + 128 + 256 + 512 + 512 + 512) / 32 × 34.
const Q8_BYTES_PER_BLOCK: usize = 2304 / 32 * 34;
/// Norm bf16 bytes per block: (16 + 16) × 2; block 0 adds (8 + 8) × 2.
const NORM_BYTES_BLOCK0: usize = (HIDDEN + HIDDEN + HEAD_DIM + HEAD_DIM) * 2;
const NORM_BYTES_PLAIN: usize = (HIDDEN + HIDDEN) * 2;

#[test]
#[ignore]
fn resident_lm_load_scratch_refill_roundtrip() {
    let _lock = gpu_lock();
    let dev = HipDevice::first().expect("HipDevice::first should succeed");
    dev.set_current().expect("set_current should succeed");

    let dir = tempfile::tempdir().expect("tempdir");
    let path = write_synthetic_lm(dir.path());
    let file = GgufFile::open(&path).expect("open synthetic LM gguf");

    let mut progress_seen: Vec<(usize, usize)> = Vec::new();
    let resident = ResidentLmQ8::from_gguf(
        &file,
        NUM_LAYERS,
        HIDDEN,
        2, // num_heads
        1, // num_kv_heads
        HEAD_DIM,
        Some(&mut |l, n| progress_seen.push((l, n))),
    )
    .expect("resident load");

    assert_eq!(
        progress_seen,
        vec![(0, 2), (1, 2)],
        "progress fires per block"
    );
    assert_eq!(resident.num_layers(), 2);
    assert_eq!(resident.intermediate_dim(), INTER);
    assert_eq!(
        resident.vram_bytes(),
        2 * Q8_BYTES_PER_BLOCK + NORM_BYTES_BLOCK0 + NORM_BYTES_PLAIN,
        "vram_bytes = q8 payloads + resident norm bytes"
    );

    let mut scratch = resident.alloc_scratch(None).expect("alloc scratch");
    assert_eq!(scratch.block.block_idx, 0);

    // Block 0: full transposed matrices + norms including q/k.
    resident
        .refill_block(0, &mut scratch, None)
        .expect("refill block 0");
    assert_eq!(scratch.block.block_idx, 0);
    let attn_q = scratch.block.attn_q.to_vec().expect("read attn_q");
    assert_eq!(attn_q.len(), Q_DIM * HIDDEN);
    assert!(
        attn_q.iter().all(|&v| v == bf16::from_f32(DELTA as f32)),
        "dequant+transpose must preserve scale×delta"
    );
    assert_eq!(scratch.block.ffn_down.len(), HIDDEN * INTER);
    let attn_norm = scratch.block.attn_norm.to_vec().expect("read attn_norm");
    assert_eq!(attn_norm.len(), HIDDEN);
    assert!(attn_norm.iter().all(|&v| v == bf16::from_f32(1.0)));
    let q_norm = scratch
        .block
        .attn_q_norm
        .as_ref()
        .expect("block 0 has attn_q_norm");
    assert_eq!(q_norm.len(), HEAD_DIM);
    assert_eq!(
        scratch.block.vram_bytes,
        (Q_DIM * HIDDEN
            + KV_DIM * HIDDEN
            + KV_DIM * HIDDEN
            + HIDDEN * Q_DIM
            + INTER * HIDDEN
            + INTER * HIDDEN
            + HIDDEN * INTER)
            * 2
            + NORM_BYTES_BLOCK0,
        "scratch vram_bytes = bf16 matrices + norm bytes"
    );

    // Block 1 lacks q/k norms: slots must clear.
    resident
        .refill_block(1, &mut scratch, None)
        .expect("refill block 1");
    assert_eq!(scratch.block.block_idx, 1);
    assert!(scratch.block.attn_q_norm.is_none());
    assert!(scratch.block.attn_k_norm.is_none());
    assert_eq!(
        scratch.block.vram_bytes,
        (Q_DIM * HIDDEN
            + KV_DIM * HIDDEN
            + KV_DIM * HIDDEN
            + HIDDEN * Q_DIM
            + INTER * HIDDEN
            + INTER * HIDDEN
            + HIDDEN * INTER)
            * 2
            + NORM_BYTES_PLAIN
    );

    // Back to block 0: lazy re-allocation brings the optional norms back.
    resident
        .refill_block(0, &mut scratch, None)
        .expect("refill block 0 again");
    assert!(
        scratch.block.attn_q_norm.is_some() && scratch.block.attn_k_norm.is_some(),
        "optional norms re-materialize lazily"
    );

    // Out-of-range refill fails loud.
    let err = resident
        .refill_block(7, &mut scratch, None)
        .expect_err("out-of-range refill must fail");
    assert!(err.to_string().contains("out of range"), "{err}");

    // The preflight reject branch (need > free) is unit-tested CPU-only in
    // src/resident.rs — a deterministic oversubscription would require an
    // absurd layer count whose header-only span Vec exceeds host RAM first.
}
