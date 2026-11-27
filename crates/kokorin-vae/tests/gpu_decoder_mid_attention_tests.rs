//! Decoder mid-block attention GPU parity (opt-in: plain `cargo test` stays
//! CPU-only, GPU tests run with the `gpu-tests` feature): `GpuMidAttention`
//! — the component that runs resident on the GPU decoder instead of the host
//! round trip — must reproduce the CPU `AttentionBlock::forward` oracle.
//!
//! Run on the target card:
//!
//! ```text
//! cargo test -p kokorin-vae --features gpu-tests \
//!     --test gpu_decoder_mid_attention_tests -- --ignored --nocapture
//! ```

#![cfg(feature = "gpu-tests")]

use kokorin_backend::{DispatchGuard, GpuBuffer, YieldScheduler};
use kokorin_vae::gpu::GpuMidAttention;
use kokorin_vae::layers::AttentionBlock;
use kokorin_vae::ops::{Conv2d, RmsNorm};

/// xorshift64* — deterministic, no external rng dependency; values in [-1, 1].
struct Rng(u64);

impl Rng {
    fn next_f32(&mut self) -> f32 {
        let x = self.0.wrapping_mul(0x2545F4914F6CDD1D);
        self.0 ^= self.0 >> 33;
        self.0 ^= self.0 << 21;
        self.0 ^= self.0 >> 29;
        let bits = ((x >> 40) & 0xFFFF_FFFF) as u32;
        (bits as f32 / u32::MAX as f32) * 2.0 - 1.0
    }

    fn vec(&mut self, n: usize) -> Vec<f32> {
        (0..n).map(|_| self.next_f32()).collect()
    }
}

fn max_diff(got: &[f32], want: &[f32]) -> f32 {
    got.iter()
        .zip(want)
        .map(|(a, b)| (a - b).abs())
        .fold(0.0f32, f32::max)
}

#[test]
#[ignore = "GPU parity: needs AMD GPU + ROCm (cargo test --features gpu-tests -- --ignored)"]
fn gpu_decoder_mid_attention_parity_vs_cpu() {
    // Shape = the decoder mid block at 832x1280 latent resolution:
    // 52x76 = 3952 tokens; dim 8 here (the op, not the weight size, is under
    // test). Weights are drawn at the production scale (|w| <= 0.05 — the
    // real to_qkv/proj tensors are ~0.05 std), so output magnitudes match
    // VAE mid activations (O(1)).
    //
    // Tolerance class: the GPU sqrt/div/exp primitives differ from the CPU
    // libm by ~1 ulp per op (glibc sqrtss/expf vs v_sqrt/expf); that seed is
    // carried 1:1 in relative terms through norm -> qkv -> SDPA scores ->
    // softmax -> PV (stage-by-stage measured in
    // `gpu_encoder_ops_tests::mid_attention_stage_probe`: ~6e-6 relative at
    // this token count, same class as the banded decoder's measured ~2e-5
    // end-to-end). Gate: max|diff| <= 1e-4 at production
    // magnitudes, with the relative drift printed for the record.
    let (dim, hh, ww) = (8usize, 52usize, 76usize);
    let n = hh * ww;
    let mut rng = Rng(0xDEADBEEF_0004);
    let input = rng.vec(dim * n);
    let norm = RmsNorm::new(rng.vec(dim));
    let to_qkv = Conv2d::new(
        dim,
        dim * 3,
        (1, 1),
        (1, 1),
        (0, 0),
        rng.vec(dim * dim * 3)
            .into_iter()
            .map(|w| w * 0.1)
            .collect(),
        Some(rng.vec(dim * 3).into_iter().map(|w| w * 0.1).collect()),
    )
    .unwrap();
    let proj = Conv2d::new(
        dim,
        dim,
        (1, 1),
        (1, 1),
        (0, 0),
        rng.vec(dim * dim).into_iter().map(|w| w * 0.1).collect(),
        Some(rng.vec(dim).into_iter().map(|w| w * 0.1).collect()),
    )
    .unwrap();
    let block = AttentionBlock::new(dim, norm, to_qkv, proj);

    let want = block.forward(&input, hh, ww).unwrap();

    let gpu = GpuMidAttention::from_cpu(&block).unwrap();
    let d_input = GpuBuffer::from_host_slice(&input).unwrap();
    let mut d_output = GpuBuffer::<f32>::alloc(dim * n).unwrap();
    let mut guard = DispatchGuard::new();
    let mut scheduler = YieldScheduler::default();
    gpu.forward(&mut guard, &mut scheduler, &d_input, &mut d_output, hh, ww)
        .unwrap();
    let got = d_output.to_vec().unwrap();

    let d = max_diff(&got, &want);
    let want_max = want.iter().fold(0f32, |a, b| a.max(b.abs()));
    println!(
        "GpuMidAttention vs AttentionBlock::forward (n={n}): max|d|={d:.3e} max|want|={want_max:.3e} rel={:.3e} dispatches={} yields={}",
        d / want_max,
        guard.dispatch_count(),
        scheduler.yield_count
    );
    assert!(d < 1e-4, "GpuMidAttention diverged: {d:.3e}");
}
