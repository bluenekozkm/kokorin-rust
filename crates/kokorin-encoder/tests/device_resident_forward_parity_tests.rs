//! GPU-vs-CPU parity for the device-resident LM block forward
//! (`GpuLmRunner::forward_block_device`): `h` stays in VRAM across blocks,
//! norms/SwiGLU/residuals run on the device, and the only difference against
//! the host f32 reference should be bf16 residual rounding. Opt-in: plain
//! `cargo test` stays CPU-only; the geometry below keeps every dispatch
//! banded (T=200 → 64-row bands, one bounded dispatch per logical op).
//!
//! Run on the target card:
//!
//! ```text
//! cargo test -p kokorin-encoder --features gpu-tests -- --ignored --nocapture device_resident
//! ```

#![cfg(feature = "gpu-tests")]

use kokorin_encoder::block::Qwen3VlLmBlock;
use kokorin_encoder::gpu::{GpuLmBlock, GpuLmRunner};
use kokorin_encoder::rope::{compute_1d_rope, RopeConfig};
use kokorin_encoder::EncoderError;

/// Serializes GPU test binaries on the single card (same convention as
/// `resident_lm_gpu_tests`).
fn gpu_lock() -> std::sync::MutexGuard<'static, ()> {
    static LOCK: std::sync::Mutex<()> = std::sync::Mutex::new(());
    LOCK.lock().unwrap_or_else(|poisoned| poisoned.into_inner())
}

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
    fn vec(&mut self, n: usize) -> Vec<f32> {
        (0..n).map(|_| self.next_f32()).collect()
    }
}

#[allow(clippy::too_many_arguments)]
fn synthetic_block(
    idx: usize,
    rng: &mut Rng,
    hidden: usize,
    qh: usize,
    kvh: usize,
    d: usize,
    inter: usize,
) -> Qwen3VlLmBlock {
    Qwen3VlLmBlock {
        block_idx: idx,
        attn_norm_weight: rng.vec(hidden),
        attn_q_weight: rng.vec(qh * d * hidden),
        attn_k_weight: rng.vec(kvh * d * hidden),
        attn_v_weight: rng.vec(kvh * d * hidden),
        attn_out_weight: rng.vec(hidden * qh * d),
        attn_q_norm_weight: Some(rng.vec(d)),
        attn_k_norm_weight: Some(rng.vec(d)),
        ffn_norm_weight: rng.vec(hidden),
        ffn_gate_weight: rng.vec(inter * hidden),
        ffn_up_weight: rng.vec(inter * hidden),
        ffn_down_weight: rng.vec(hidden * inter),
        hidden_dim: hidden,
        num_heads: qh,
        num_kv_heads: kvh,
        head_dim: d,
        intermediate_dim: inter,
        eps: 1e-6,
    }
}

#[test]
#[ignore = "GPU parity: needs AMD GPU + ROCm (cargo test --features gpu-tests -- --ignored)"]
fn device_resident_forward_two_block_parity_vs_cpu() -> Result<(), EncoderError> {
    let _gpu = gpu_lock();
    // head_dim must be 128 (materialised attention path); T=200 exercises
    // the 64-row band grid on GEMMs and the attention band loop.
    let (t, hidden, qh, kvh, d, inter) = (200usize, 256usize, 4usize, 2usize, 128usize, 512usize);
    let eps = 1e-6_f32;

    let mut rng = Rng(0xDEADBEEFCAFEBABE);
    let block0 = synthetic_block(0, &mut rng, hidden, qh, kvh, d, inter);
    let block1 = synthetic_block(1, &mut rng, hidden, qh, kvh, d, inter);

    // Identical starting hidden state feeds all three runs.
    let h0: Vec<f32> = (0..t * hidden).map(|_| rng.next_f32() * 2.0).collect();

    let positions: Vec<usize> = (0..t).collect();
    let rope_config = RopeConfig::for_head_dim(d, 5_000_000.0);
    let (cos_table, sin_table) = compute_1d_rope(&positions, &rope_config);

    // Baseline 1 — the streaming GPU path (bf16 GEMMs, host f32 residual
    // chain): the real regression baseline, since both paths share
    // bf16-rounded weights.
    let mut streaming_runner = GpuLmRunner::new_with_yield_every(0, None);
    let d_block0 = GpuLmBlock::from_cpu(&block0, None)?;
    let d_block1 = GpuLmBlock::from_cpu(&block1, None)?;
    let mut h_streaming = h0.clone();
    streaming_runner.forward_block(
        &d_block0,
        &mut h_streaming,
        t,
        &cos_table,
        &sin_table,
        hidden,
        qh,
        kvh,
        d,
        inter,
        eps,
        None,
        true,
    )?;
    streaming_runner.forward_block(
        &d_block1,
        &mut h_streaming,
        t,
        &cos_table,
        &sin_table,
        hidden,
        qh,
        kvh,
        d,
        inter,
        eps,
        None,
        true,
    )?;

    // Baseline 2 — pure host f32 reference (f32 weights, f32 residual):
    // bounds the total bf16 execution drift, expected ~1e-2 for 2 blocks.
    let h_cpu = block0.forward(&h0, t, &cos_table, &sin_table, None, true)?;
    let h_cpu = block1.forward(&h_cpu, t, &cos_table, &sin_table, None, true)?;

    // Device under test: same two blocks through the device-resident path.
    let mut runner = GpuLmRunner::new_with_yield_every(0, None);
    runner.begin_device_forward(&h0, t, hidden, qh, kvh, d, inter, &cos_table, &sin_table)?;
    runner.forward_block_device(&d_block0, qh, kvh, eps)?;
    runner.forward_block_device(&d_block1, qh, kvh, eps)?;
    let h_gpu = runner.finish_device_forward()?;

    let rel = |a: &[f32], b: &[f32]| -> (f32, f32) {
        let mut sum_sq = 0.0f64;
        let mut sum_d_sq = 0.0f64;
        let mut max_d = 0.0f32;
        for (x, y) in a.iter().zip(b.iter()) {
            sum_sq += (*x as f64) * (*x as f64);
            let diff = x - y;
            sum_d_sq += (diff as f64) * (diff as f64);
            max_d = max_d.max(diff.abs());
        }
        ((sum_d_sq.sqrt() / sum_sq.sqrt().max(1e-30)) as f32, max_d)
    };
    let (rel_vs_streaming, max_vs_streaming) = rel(&h_gpu, &h_streaming);
    let (rel_vs_cpu, max_vs_cpu) = rel(&h_gpu, &h_cpu);
    println!(
        "device-resident forward, 2 blocks (T={t}, {qh}Q/{kvh}KV/D{d}, hidden {hidden}): \
         vs streaming gpu path rel_l2={rel_vs_streaming:.3e} max|d|={max_vs_streaming:.3e}; \
         vs host f32 rel_l2={rel_vs_cpu:.3e} max|d|={max_vs_cpu:.3e}"
    );
    // Device vs streaming: only the residual storage differs (bf16 device
    // vs f32 host chain). One bf16 store is ~1 ulp ≈ 2e-3 relative, so a
    // two-block chain sits at ~2 ulp; anything a decade above that is a
    // real divergence, not rounding.
    assert!(
        rel_vs_streaming < 8e-3,
        "device vs streaming rel L2 {rel_vs_streaming:.3e} >= 8e-3 — real divergence"
    );
    assert!(
        max_vs_streaming < 8e-2,
        "device vs streaming max|d| {max_vs_streaming:.3e} >= 8e-2 — real divergence"
    );
    // Device vs pure-f32 host: bf16 weights + bf16 residual chain; the
    // production weights are Q8_0 anyway, this only bounds the drift.
    assert!(
        rel_vs_cpu < 1e-2,
        "device vs host-f32 rel L2 {rel_vs_cpu:.3e} >= 1e-2 — drift beyond bf16 rounding"
    );
    Ok(())
}
