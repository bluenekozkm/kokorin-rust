//! GPU-vs-CPU parity for the encoder GQA attention (materialised path,
//! banded over the sequence dimension). Opt-in: plain `cargo test` stays
//! CPU-only; this test runs one tiny geometry (T=130 → two bands of 127+3
//! rows, 32Q/8KV heads, head_dim 128) so every dispatch stays bounded.
//!
//! Run on the target card:
//!
//! ```text
//! cargo test -p kokorin-encoder --features gpu-tests -- --ignored --nocapture attention_gpu_parity
//! ```

#![cfg(feature = "gpu-tests")]

use half::bf16;
use kokorin_backend::GpuBuffer;
use kokorin_encoder::attention::attention_gqa_context_from_qkv;
use kokorin_encoder::gpu::{cast_slice_f32, GpuLmBlock, GpuLmRunner};
use kokorin_encoder::rope::compute_inv_freq;

/// xorshift64* — deterministic, no external rng dependency.
struct Rng(u64);

impl Rng {
    fn next_f32(&mut self) -> f32 {
        let x = self.0.wrapping_mul(0x2545F4914F6CDD1D);
        self.0 ^= self.0 >> 33;
        self.0 ^= self.0 << 21;
        self.0 ^= self.0 >> 29;
        let bits = ((x >> 40) & 0xFFFF_FFFF) as u32;
        ((bits as f32 / u32::MAX as f32) * 2.0 - 1.0) * 0.05
    }
}

#[test]
#[ignore = "GPU parity: needs AMD GPU + ROCm (cargo test --features gpu-tests -- --ignored)"]
fn attention_gpu_parity_vs_cpu_reference() {
    let (t, qh, kvh, d) = (130usize, 32usize, 8usize, 128usize);
    let half_d = d / 2;
    let eps = 1e-6_f32;

    // Identical bf16-rounded inputs feed both sides — the only difference
    // under test is the execution path (device materialised vs host f32).
    let mut rng = Rng(0x9E3779B97F4A7C15);
    let q_bf16: Vec<bf16> = (0..t * qh * d)
        .map(|_| bf16::from_f32(rng.next_f32()))
        .collect();
    let k_bf16: Vec<bf16> = (0..t * kvh * d)
        .map(|_| bf16::from_f32(rng.next_f32()))
        .collect();
    let v_bf16: Vec<bf16> = (0..t * kvh * d)
        .map(|_| bf16::from_f32(rng.next_f32()))
        .collect();
    let qn_bf16: Vec<bf16> = (0..d)
        .map(|_| bf16::from_f32(rng.next_f32() * 2.0))
        .collect();
    let kn_bf16: Vec<bf16> = (0..d)
        .map(|_| bf16::from_f32(rng.next_f32() * 2.0))
        .collect();

    // M-RoPE tables for positions (i, i, i) — the text-token rows of the
    // real forward. Host-built with the same f32 libm the CPU path uses.
    let inv_freq = compute_inv_freq(d, 5_000_000.0);
    assert_eq!(inv_freq.len(), half_d);
    let mut cos = vec![0f32; t * half_d];
    let mut sin = vec![0f32; t * half_d];
    for i in 0..t {
        for (kk, &inv) in inv_freq.iter().enumerate() {
            let angle = i as f32 * inv;
            cos[i * half_d + kk] = angle.cos();
            sin[i * half_d + kk] = angle.sin();
        }
    }

    // Device side: one runner, one attention call.
    let mut runner = GpuLmRunner::new(None);
    let d_q = GpuBuffer::from_host_slice(&q_bf16).expect("upload q");
    let d_k = GpuBuffer::from_host_slice(&k_bf16).expect("upload k");
    let d_v = GpuBuffer::from_host_slice(&v_bf16).expect("upload v");
    let block = GpuLmBlock {
        block_idx: 0,
        attn_q: GpuBuffer::<bf16>::alloc(qh * d).expect("alloc"),
        attn_k: GpuBuffer::<bf16>::alloc(kvh * d).expect("alloc"),
        attn_v: GpuBuffer::<bf16>::alloc(kvh * d).expect("alloc"),
        attn_out: GpuBuffer::<bf16>::alloc(qh * d).expect("alloc"),
        ffn_gate: GpuBuffer::<bf16>::alloc(1).expect("alloc"),
        ffn_up: GpuBuffer::<bf16>::alloc(1).expect("alloc"),
        ffn_down: GpuBuffer::<bf16>::alloc(1).expect("alloc"),
        attn_norm: GpuBuffer::<bf16>::alloc(1).expect("alloc"),
        ffn_norm: GpuBuffer::<bf16>::alloc(1).expect("alloc"),
        attn_q_norm: Some(GpuBuffer::from_host_slice(&qn_bf16).expect("upload qn")),
        attn_k_norm: Some(GpuBuffer::from_host_slice(&kn_bf16).expect("upload kn")),
        vram_bytes: 0,
    };
    let d_ctx = runner
        .attention_gqa_on_gpu(&d_q, &d_k, &d_v, &block, t, &cos, &sin, qh, kvh, d, eps)
        .expect("GPU GQA attention runs");
    let mut got_bf16 = vec![bf16::ZERO; t * qh * d];
    d_ctx.copy_to_host(&mut got_bf16).expect("readback ctx");
    let got = cast_slice_f32(&got_bf16);

    // Host reference: the same bf16-rounded values through the CPU SDPA.
    let qn_f32 = cast_slice_f32(&qn_bf16);
    let kn_f32 = cast_slice_f32(&kn_bf16);
    let want = attention_gqa_context_from_qkv(
        cast_slice_f32(&q_bf16),
        cast_slice_f32(&k_bf16),
        cast_slice_f32(&v_bf16).as_slice(),
        Some(&qn_f32),
        Some(&kn_f32),
        &cos,
        &sin,
        t,
        qh,
        kvh,
        d,
        eps,
        None,
        true,
    )
    .expect("CPU reference attention runs");

    // Gates: same class as the backend materialised-vs-oracle tests
    // (rel-L2 < 5e-3, max|d| < 6e-3) — bf16 S/P storage vs the f32 host
    // softmax sits comfortably inside both.
    let mut max_d = 0f32;
    let mut sum_sq = 0f64;
    let mut sum_d_sq = 0f64;
    for (a, b) in got.iter().zip(&want) {
        let diff = a - b;
        max_d = max_d.max(diff.abs());
        sum_sq += (*b as f64) * (*b as f64);
        sum_d_sq += (diff as f64) * (diff as f64);
    }
    let rel_l2 = (sum_d_sq.sqrt() / sum_sq.sqrt().max(1e-30)) as f32;
    println!(
        "attention gpu-vs-cpu: rel_l2={rel_l2:.3e} max|d|={max_d:.3e} dispatches={}",
        runner.guard.dispatch_count()
    );
    assert!(
        rel_l2 < 5e-3,
        "rel L2 {rel_l2:.3e} >= 5e-3 — GPU path diverged"
    );
    assert!(
        max_d < 6e-3,
        "max|d| {max_d:.3e} >= 6e-3 — GPU path diverged"
    );
}
