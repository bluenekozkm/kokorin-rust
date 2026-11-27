//! GPU-vs-CPU parity for the banded VAE encoder. Opt-in: plain `cargo test`
//! stays CPU-only; GPU tests run with the `gpu-tests` feature. This test
//! encodes one synthetic 256x256 image through the full 5-block mini
//! encoder (8 channels, mid attention dim 8) on both paths, so the largest
//! dispatch is a 36-row resnet band (32 rows + 2 halo rows per side for the
//! two chained 3x3 convs) — every dispatch stays bounded, one bounded
//! dispatch per logical op.
//!
//! Run on the target card:
//!
//! ```text
//! cargo test -p kokorin-vae --features gpu-tests -- --ignored --nocapture gpu_encoder_parity
//! ```

#![cfg(feature = "gpu-tests")]

use std::path::PathBuf;
use std::time::Instant;

use kokorin_backend::YieldScheduler;
use kokorin_vae::encoder::{AutoencoderKLQwenImage21Encoder, DownBlock};
use kokorin_vae::gpu_encoder::GpuVaeEncoder;
use kokorin_vae::layers::{AttentionBlock, AvgDown3D, DownsampleResample, ResidualBlock};
use kokorin_vae::ops::{Conv2d, RmsNorm};
use kokorin_vae::weights::VaeWeights;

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
}

/// Per-element random weights at production scale (|w| <= ~0.1, per-channel
/// gammas): every output channel differs, so channel-stride mixing and any
/// row-shift corruption are VISIBLE in the comparison. A uniform-fill
/// fixture is degenerate here (all channels bit-identical,
/// scale-invariant norms erasing row shifts), so fills must not be used.
struct FixtureRng(u64);

impl FixtureRng {
    fn next_f32(&mut self) -> f32 {
        let x = self.0.wrapping_mul(0x2545F4914F6CDD1D);
        self.0 ^= self.0 >> 33;
        self.0 ^= self.0 << 21;
        self.0 ^= self.0 >> 29;
        let bits = ((x >> 40) & 0xFFFF_FFFF) as u32;
        (bits as f32 / u32::MAX as f32) * 2.0 - 1.0
    }

    fn weights(&mut self, n: usize, scale: f32) -> Vec<f32> {
        (0..n).map(|_| self.next_f32() * scale).collect()
    }

    fn gamma(&mut self, n: usize) -> Vec<f32> {
        (0..n).map(|_| 1.0 + self.next_f32() * 0.5).collect()
    }

    fn conv_3x3(&mut self, in_ch: usize, out_ch: usize, bias: bool) -> Conv2d {
        Conv2d::new(
            in_ch,
            out_ch,
            (3, 3),
            (1, 1),
            (1, 1),
            self.weights(in_ch * out_ch * 9, 0.1),
            if bias {
                Some(self.weights(out_ch, 0.01))
            } else {
                None
            },
        )
        .unwrap()
    }

    fn conv_1x1(&mut self, in_ch: usize, out_ch: usize) -> Conv2d {
        Conv2d::new(
            in_ch,
            out_ch,
            (1, 1),
            (1, 1),
            (0, 0),
            self.weights(in_ch * out_ch, 0.1),
            Some(self.weights(out_ch, 0.01)),
        )
        .unwrap()
    }

    fn res_block_8(&mut self) -> ResidualBlock {
        ResidualBlock::new(
            8,
            8,
            RmsNorm::new(self.gamma(8)),
            self.conv_3x3(8, 8, false),
            RmsNorm::new(self.gamma(8)),
            self.conv_3x3(8, 8, false),
            None,
        )
    }

    fn downsample_8(&mut self) -> DownsampleResample {
        DownsampleResample::new(
            8,
            Conv2d::new(
                8,
                8,
                (3, 3),
                (2, 2),
                (0, 0),
                self.weights(8 * 8 * 9, 0.1),
                Some(self.weights(8, 0.01)),
            )
            .unwrap(),
        )
    }
}

/// Miniature fully-functional encoder mirroring the CPU test fixture in
/// `encoder_tests.rs`: five down blocks (the first four downsample, the
/// last one carries the identity shortcut), mid block with dim-8 attention,
/// head to 128 channels + 1x1 quant_conv. Weights are per-element random at
/// production scale — non-degenerate by construction (see [`FixtureRng`]).
fn create_test_encoder() -> AutoencoderKLQwenImage21Encoder {
    let mut rng = FixtureRng(0xABCD_1234_5E67_89AB);

    let conv_in = rng.conv_3x3(3, 8, true);

    let mut down_blocks = Vec::new();
    // Blocks 0..=3 downsample (b0 temporally neutral ft=1, b1..b3 ft=2).
    for b in 0..4usize {
        let factor_t = if b == 0 { 1 } else { 2 };
        down_blocks.push(DownBlock::new(
            vec![rng.res_block_8(), rng.res_block_8()],
            Some(rng.downsample_8()),
            AvgDown3D::new(8, 8, factor_t, 2).unwrap(),
        ));
    }
    // Final block: no downsampler, identity shortcut.
    down_blocks.push(DownBlock::new(
        vec![rng.res_block_8(), rng.res_block_8()],
        None,
        AvgDown3D::new(8, 8, 1, 1).unwrap(),
    ));

    let mid_attn = AttentionBlock::new(
        8,
        RmsNorm::new(rng.gamma(8)),
        rng.conv_1x1(8, 24),
        rng.conv_1x1(8, 8),
    );

    let conv_out = Conv2d::new(
        8,
        128,
        (3, 3),
        (1, 1),
        (1, 1),
        rng.weights(8 * 128 * 9, 0.1),
        Some(rng.weights(128, 0.01)),
    )
    .unwrap();
    let quant_conv = Conv2d::new(
        128,
        128,
        (1, 1),
        (1, 1),
        (0, 0),
        rng.weights(128 * 128, 0.1),
        Some(rng.weights(128, 0.01)),
    )
    .unwrap();

    AutoencoderKLQwenImage21Encoder {
        conv_in,
        down_blocks,
        mid_resnets: (rng.res_block_8(), rng.res_block_8()),
        mid_attention: mid_attn,
        norm_out: RmsNorm::new(rng.gamma(8)),
        conv_out,
        quant_conv: Some(quant_conv),
        latents_mean: vec![0.5f32; 64],
        latents_std: vec![3.0f32; 64],
    }
}

#[test]
#[ignore = "GPU parity: needs AMD GPU + ROCm (cargo test --features gpu-tests -- --ignored)"]
fn gpu_encoder_parity_vs_cpu() {
    let (height, width) = (256u32, 256u32);
    let band_rows = 32usize; // default cadence; resnet bands hold 36 rows incl. halo

    // Deterministic planar RGB image in the encoder's expected [-1, 1] range.
    let mut rng = Rng(0x9E3779B97F4A7C15);
    let image: Vec<f32> = (0..3 * height as usize * width as usize)
        .map(|_| rng.next_f32())
        .collect();

    let encoder = create_test_encoder();

    // CPU reference (the production path the latents must match).
    let want = encoder.encode(&image, height, width).expect("CPU encode");

    // GPU banded path.
    let gpu = GpuVaeEncoder::from_cpu(&encoder).expect("weight upload");
    let mut scheduler = YieldScheduler::default();
    let got = gpu
        .encode_gpu(&image, height, width, band_rows, &mut scheduler)
        .expect("GPU banded encode");

    assert_eq!(got.len(), want.len(), "packed latent lengths must match");
    assert!(
        got.iter().all(|v| v.is_finite()),
        "GPU latents must be finite"
    );
    assert!(
        gpu.dispatch_count.get() > 0,
        "every dispatch must pass through the DispatchGuard"
    );

    // Same gate class as the banded decoder (fp32 vs fp32
    // max|diff| <= 1e-4); the latents are normalized (std ~ 3), so a small
    // multiple of the decode gate covers conv reduction-order noise.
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
        "encoder gpu-vs-cpu: rel_l2={rel_l2:.3e} max|d|={max_d:.3e} dispatches={}",
        gpu.dispatch_count.get()
    );
    // Gate: fp32 vs CPU fp32, max|diff| <= 1e-4 at both parity sizes.
    assert!(
        rel_l2 <= 1e-4,
        "rel L2 {rel_l2:.3e} > 1e-4 — GPU encoder diverged"
    );
    assert!(
        max_d <= 1e-4,
        "max|d| {max_d:.3e} > 1e-4 — GPU encoder diverged"
    );
}

/// Full-encoder GPU-vs-CPU parity at the reference edit resolution
/// 832x1280: the miniature encoder keeps the CPU reference
/// tractable while exercising every stage of the real graph at the real
/// mid-block token count class (N = 4160 here: five down blocks -> /16).
/// Gate: max|diff| <= 1e-4 vs CPU `encode`.
#[test]
#[ignore = "GPU parity: needs AMD GPU + ROCm (cargo test --features gpu-tests -- --ignored)"]
fn gpu_encoder_parity_832x1280() {
    let (height, width) = (832u32, 1280u32);
    let band_rows = 32usize;

    let mut rng = Rng(0x9E3779B97F4A7C15);
    let image: Vec<f32> = (0..3 * height as usize * width as usize)
        .map(|_| rng.next_f32())
        .collect();

    let encoder = create_test_encoder();

    // CPU reference.
    let t_cpu = std::time::Instant::now();
    let want = encoder.encode(&image, height, width).expect("CPU encode");
    println!("cpu encode: {} ms", t_cpu.elapsed().as_millis());

    // GPU device-resident banded path.
    let gpu = GpuVaeEncoder::from_cpu(&encoder).expect("weight upload");
    let mut scheduler = YieldScheduler::default();
    let t_gpu = std::time::Instant::now();
    let got = gpu
        .encode_gpu(&image, height, width, band_rows, &mut scheduler)
        .expect("GPU banded encode");
    println!(
        "gpu encode 832x1280: {} ms, dispatches={}",
        t_gpu.elapsed().as_millis(),
        gpu.dispatch_count.get()
    );

    assert_eq!(got.len(), want.len(), "packed latent lengths must match");
    assert!(
        got.iter().all(|v| v.is_finite()),
        "GPU latents must be finite"
    );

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
    println!("encoder gpu-vs-cpu 832x1280: rel_l2={rel_l2:.3e} max|d|={max_d:.3e}");
    // Gate (fp32 vs CPU fp32): max|diff| <= 1e-4.
    assert!(
        max_d <= 1e-4,
        "max|d| {max_d:.3e} > 1e-4 — GPU encoder diverged at 832x1280"
    );
    assert!(
        rel_l2 <= 1e-4,
        "rel L2 {rel_l2:.3e} > 1e-4 — GPU encoder diverged at 832x1280"
    );
}

/// Stitch proof: the banded stages must produce
/// IDENTICAL latents regardless of where the band boundaries fall. Encodes
/// one non-degenerate image at band_rows 7, 32 and 63 — band input windows
/// of 11, 36 and 127 rows, i.e. three different halo offsets — and gates
/// each against the CPU encode at max|diff| <= 1e-4. A single mis-stitched
/// row (e.g. scatter from band row 0 with the wrong
/// channel stride) shifts the frame by halo rows and blows this gate by
/// orders of magnitude.
#[test]
#[ignore = "GPU parity: needs AMD GPU + ROCm (cargo test --features gpu-tests -- --ignored)"]
fn gpu_encoder_stitch_probe_band_rows() {
    let (height, width) = (256u32, 256u32);

    let mut rng = Rng(0x517C_C1A5_5EED_0001);
    let image: Vec<f32> = (0..3 * height as usize * width as usize)
        .map(|_| rng.next_f32())
        .collect();

    let encoder = create_test_encoder();
    let want = encoder.encode(&image, height, width).expect("CPU encode");

    for band_rows in [7usize, 32, 63] {
        let gpu = GpuVaeEncoder::from_cpu(&encoder).expect("weight upload");
        let mut scheduler = YieldScheduler::default();
        let got = gpu
            .encode_gpu(&image, height, width, band_rows, &mut scheduler)
            .unwrap_or_else(|e| panic!("GPU encode band_rows={band_rows}: {e}"));

        let mut max_d = 0f32;
        for (a, b) in got.iter().zip(&want) {
            max_d = max_d.max((a - b).abs());
        }
        println!(
            "stitch probe band_rows={band_rows}: max|d|={max_d:.3e} dispatches={}",
            gpu.dispatch_count.get()
        );
        assert!(
            max_d <= 1e-4,
            "band_rows={band_rows}: max|d| {max_d:.3e} > 1e-4 — band stitch corrupted"
        );
    }
}

/// Wall-clock timing of `GpuVaeEncoder::encode_gpu` on the REAL shipped
/// encoder weights at the reference edit resolution 832x1280 (band_rows 32;
/// every dispatch is banded/bounded — one bounded dispatch per logical op).
/// The measured ms + dispatch count are the numbers that document the
/// strided-batched attention op mix (`hip_vae_encoder_decode_attn_ops_f32`).
///
/// The image content is deterministic synthetic noise (no golden fixture is
/// produced or consumed — this test measures TIME, not parity).
#[test]
#[ignore = "GPU timing: needs AMD GPU + ROCm + data/models/qwen_image_2.1_vae_bf16.safetensors"]
fn gpu_encoder_timing_832x1280() {
    let manifest_dir = PathBuf::from(env!("CARGO_MANIFEST_DIR"));
    let workspace_root = manifest_dir.parent().unwrap().parent().unwrap();
    let vae_path = workspace_root.join("data/models/qwen_image_2.1_vae_bf16.safetensors");
    if !vae_path.exists() {
        println!(
            "VAE weights not found at {:?}; skipping timing (measure only with the real weights present)",
            vae_path
        );
        return;
    }

    let (height, width) = (832u32, 1280u32);
    let band_rows = 32usize;

    let t_load = Instant::now();
    let weights = VaeWeights::from_file(&vae_path).expect("load VAE weights");
    let encoder = AutoencoderKLQwenImage21Encoder::from_weights(&weights)
        .expect("build AutoencoderKLQwenImage21Encoder");
    let gpu = GpuVaeEncoder::from_cpu(&encoder).expect("weight upload");
    println!(
        "load+upload: {} ms (weights file {} MiB)",
        t_load.elapsed().as_millis(),
        std::fs::metadata(&vae_path)
            .map(|m| m.len() / (1024 * 1024))
            .unwrap_or(0)
    );

    // Deterministic planar RGB image in [-1, 1].
    let mut rng = Rng(0x9E3779B97F4A7C15);
    let image: Vec<f32> = (0..3 * height as usize * width as usize)
        .map(|_| rng.next_f32())
        .collect();

    let mut scheduler = YieldScheduler::default();

    // Warmup (allocator + kernel warm paths), untimed.
    let warm = gpu
        .encode_gpu(&image, height, width, band_rows, &mut scheduler)
        .expect("warmup encode");
    println!("warmup done: {} latent floats", warm.len());

    let t = Instant::now();
    let latents = gpu
        .encode_gpu(&image, height, width, band_rows, &mut scheduler)
        .expect("timed encode");
    let ms = t.elapsed().as_millis();
    println!(
        "encode_gpu 832x1280: {ms} ms, dispatches={} (band_rows={band_rows})",
        gpu.dispatch_count.get()
    );
    assert_eq!(
        latents.len(),
        64 * (height as usize / 16) * (width as usize / 16)
    );
}

/// Exercises the 768 MB residency guard: the real 128-channel
/// encoder at 2048x2048 has a level-0 tensor of 2.1 GB, so the level falls
/// back to per-band host round-trips (compute still on the GPU) — this smoke
/// run proves the fallback path completes, stays bounded, and produces
/// finite latents of the right shape. No oracle: an oracle encode at this
/// size is out of scope; the numeric gate lives at 256/832.
#[test]
#[ignore = "GPU smoke: needs AMD GPU + ROCm + data/models/qwen_image_2.1_vae_bf16.safetensors"]
fn gpu_encoder_smoke_2048x2048_residency_fallback() {
    let manifest_dir = PathBuf::from(env!("CARGO_MANIFEST_DIR"));
    let workspace_root = manifest_dir.parent().unwrap().parent().unwrap();
    let vae_path = workspace_root.join("data/models/qwen_image_2.1_vae_bf16.safetensors");
    if !vae_path.exists() {
        println!("VAE weights not found at {vae_path:?}; skipping residency smoke");
        return;
    }

    let (height, width) = (2048u32, 2048u32);
    let band_rows = 32usize;

    let weights = VaeWeights::from_file(&vae_path).expect("load VAE weights");
    let encoder = AutoencoderKLQwenImage21Encoder::from_weights(&weights)
        .expect("build AutoencoderKLQwenImage21Encoder");
    let gpu = GpuVaeEncoder::from_cpu(&encoder).expect("weight upload");

    let mut rng = Rng(0x9E3779B97F4A7C15);
    let image: Vec<f32> = (0..3 * height as usize * width as usize)
        .map(|_| rng.next_f32())
        .collect();

    let mut scheduler = YieldScheduler::default();
    let t = Instant::now();
    let latents = gpu
        .encode_gpu(&image, height, width, band_rows, &mut scheduler)
        .expect("residency-fallback encode");
    println!(
        "encode_gpu 2048x2048 (residency fallback): {} ms, dispatches={} (band_rows={band_rows})",
        t.elapsed().as_millis(),
        gpu.dispatch_count.get()
    );
    assert_eq!(
        latents.len(),
        64 * (height as usize / 16) * (width as usize / 16)
    );
    assert!(
        latents.iter().all(|v| v.is_finite()),
        "fallback latents must be finite"
    );
}
