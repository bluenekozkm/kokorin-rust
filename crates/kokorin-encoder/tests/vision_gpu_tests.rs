//! GPU parity + lifecycle tests for the bf16-resident vision tower. All
//! tests are `#[ignore]` + `gpu-tests` (plain `cargo test` stays CPU-only);
//! every tower dispatch is banded and guarded inside the `vision_gpu`
//! module.
//!
//! Run on the target card:
//!
//! ```text
//! cargo test -p kokorin-encoder --features gpu-tests -- --ignored --nocapture vision_gpu
//! ```

#![cfg(feature = "gpu-tests")]

use half::bf16;
use kokorin_backend::{memory::tracked_device_bytes, HipDevice};
use kokorin_encoder::{GpuVisionTower, VisionOutput, VisionTower};
use kokorin_gguf::{testutil::GgufBuilder, GgufFile};
use std::path::PathBuf;
use std::sync::Mutex;

static GPU_TEST_MUTEX: Mutex<()> = Mutex::new(());

/// Locks the device-test mutex; tolerates a poisoned lock from an earlier
/// panicking test so the remaining tests still report their own result.
fn gpu_lock() -> std::sync::MutexGuard<'static, ()> {
    GPU_TEST_MUTEX
        .lock()
        .unwrap_or_else(|poisoned| poisoned.into_inner())
}

/// Deterministic xorshift64* PRNG — no rand dependency, identical sequence on
/// every run and every machine.
struct Xorshift(u64);

impl Xorshift {
    fn new(seed: u64) -> Self {
        Self(seed | 1)
    }

    /// Uniform f32 in [-scale, scale).
    fn next_scaled(&mut self, scale: f32) -> f32 {
        let mut x = self.0;
        x ^= x >> 12;
        x ^= x << 25;
        x ^= x >> 27;
        self.0 = x;
        let bits = x.wrapping_mul(0x2545_F491_4F6C_DD1D);
        (((bits >> 40) as f32 / (1u32 << 24) as f32) * 2.0 - 1.0) * scale
    }
}

/// bf16 little-endian bytes of an f32 row-major tensor (single rounding).
fn bf16_bytes(values: &[f32]) -> Vec<u8> {
    values
        .iter()
        .flat_map(|&v| bf16::from_f32(v).to_le_bytes())
        .collect()
}

/// Builds a tiny synthetic mmproj GGUF (all tensors BF16, the only dtype the
/// GPU tower accepts): hidden 16, 2 heads x head_dim 8, 3 blocks, MLP 32,
/// patch 4, merger branch 1 (LN(16) BEFORE unshuffle), deepstack branch 2
/// (unshuffle FIRST, LN(64)), pos embed as a 2x2 table (4 rows, the smallest
/// square side) so the bilinear resample is exercised, deepstack taps
/// [8, 16, 24] never firing so the untapped-slots fallback runs.
///
/// `dims` are GGUF-order (innermost-first) exactly as `GgufBuilder` expects;
/// payloads are row-major over the torch shape.
fn build_synthetic_mmproj_bytes() -> Vec<u8> {
    let mut rng = Xorshift::new(0x00C0_FFEE_0042);
    let hidden = 16usize;
    let heads = 2usize;
    let layers = 3usize;
    let inter = 32usize;
    let ps = 4usize;
    let in_ch = 3usize;
    let tps = 2usize;
    let pos_rows = 4usize; // 2x2 learned grid (side 2, a perfect square)
    let fc1_out = 32usize;
    let out_dim = 12usize;
    let qkv_out = 3 * hidden;

    let mut b = GgufBuilder::new()
        .kv_str("general.architecture", "clip")
        .kv_u32("clip.vision.block_count", layers as u32)
        .kv_u32("clip.vision.embedding_length", hidden as u32)
        .kv_u32("clip.vision.patch_size", ps as u32)
        .kv_u32("clip.vision.attention.head_count", heads as u32);

    // Patch embed: 5-D row-major [hidden, in_ch, tps, ps, ps].
    let pe: Vec<f32> = (0..hidden * in_ch * tps * ps * ps)
        .map(|_| rng.next_scaled(0.05))
        .collect();
    b = b
        .tensor(
            "v.patch_embed.weight",
            &[
                ps as u64,
                ps as u64,
                tps as u64,
                in_ch as u64,
                hidden as u64,
            ],
            30,
            bf16_bytes(&pe),
        )
        .tensor(
            "v.patch_embed.bias",
            &[hidden as u64],
            30,
            bf16_bytes(&vec![0.1f32; hidden]),
        )
        .tensor(
            "v.pos_embed.weight",
            &[hidden as u64, pos_rows as u64],
            30,
            bf16_bytes(&vec![0.05f32; pos_rows * hidden]),
        );

    for i in 0..layers {
        let pfx = format!("v.blk.{i}");
        b = b
            .tensor(
                &format!("{pfx}.attn_norm.weight"),
                &[hidden as u64],
                30,
                bf16_bytes(&vec![1.0f32; hidden]),
            )
            .tensor(
                &format!("{pfx}.attn_norm.bias"),
                &[hidden as u64],
                30,
                bf16_bytes(&vec![0.01f32; hidden]),
            )
            .tensor(
                &format!("{pfx}.attn_qkv.weight"),
                &[hidden as u64, qkv_out as u64],
                30,
                bf16_bytes(&vec![0.02f32; qkv_out * hidden]),
            )
            .tensor(
                &format!("{pfx}.attn_qkv.bias"),
                &[qkv_out as u64],
                30,
                bf16_bytes(&vec![0.0f32; qkv_out]),
            )
            .tensor(
                &format!("{pfx}.attn_out.weight"),
                &[hidden as u64, hidden as u64],
                30,
                bf16_bytes(&vec![0.02f32; hidden * hidden]),
            )
            .tensor(
                &format!("{pfx}.attn_out.bias"),
                &[hidden as u64],
                30,
                bf16_bytes(&vec![0.0f32; hidden]),
            )
            .tensor(
                &format!("{pfx}.ffn_norm.weight"),
                &[hidden as u64],
                30,
                bf16_bytes(&vec![1.0f32; hidden]),
            )
            .tensor(
                &format!("{pfx}.ffn_norm.bias"),
                &[hidden as u64],
                30,
                bf16_bytes(&vec![0.01f32; hidden]),
            )
            .tensor(
                &format!("{pfx}.ffn_gate.weight"),
                &[hidden as u64, inter as u64],
                30,
                bf16_bytes(&vec![0.02f32; inter * hidden]),
            )
            .tensor(
                &format!("{pfx}.ffn_gate.bias"),
                &[inter as u64],
                30,
                bf16_bytes(&vec![0.0f32; inter]),
            )
            .tensor(
                &format!("{pfx}.ffn_down.weight"),
                &[inter as u64, hidden as u64],
                30,
                bf16_bytes(&vec![0.02f32; inter * hidden]),
            )
            .tensor(
                &format!("{pfx}.ffn_down.bias"),
                &[hidden as u64],
                30,
                bf16_bytes(&vec![0.0f32; hidden]),
            );
    }

    // Merger: branch 1 — norm over `hidden` (LN BEFORE unshuffle).
    b = b
        .tensor(
            "v.merger.norm.weight",
            &[hidden as u64],
            30,
            bf16_bytes(&vec![1.0f32; hidden]),
        )
        .tensor(
            "v.merger.norm.bias",
            &[hidden as u64],
            30,
            bf16_bytes(&vec![0.02f32; hidden]),
        );
    // Deepstack: branch 2 — norm over 4*hidden (unshuffle FIRST).
    for i in 0..3usize {
        let pfx = format!("v.deepstack.{i}");
        b = b
            .tensor(
                &format!("{pfx}.norm.weight"),
                &[(4 * hidden) as u64],
                30,
                bf16_bytes(&vec![1.0f32; 4 * hidden]),
            )
            .tensor(
                &format!("{pfx}.norm.bias"),
                &[(4 * hidden) as u64],
                30,
                bf16_bytes(&vec![0.02f32; 4 * hidden]),
            );
    }
    // fc1/fc2 weights + biases for the merger and every deepstack head.
    let mut heads: Vec<String> = vec!["v.merger".to_string()];
    for i in 0..3usize {
        heads.push(format!("v.deepstack.{i}"));
    }
    for pfx in &heads {
        b = b
            .tensor(
                &format!("{pfx}.linear_fc1.weight"),
                &[(4 * hidden) as u64, fc1_out as u64],
                30,
                bf16_bytes(&vec![0.02f32; fc1_out * 4 * hidden]),
            )
            .tensor(
                &format!("{pfx}.linear_fc1.bias"),
                &[fc1_out as u64],
                30,
                bf16_bytes(&vec![0.0f32; fc1_out]),
            )
            .tensor(
                &format!("{pfx}.linear_fc2.weight"),
                &[fc1_out as u64, out_dim as u64],
                30,
                bf16_bytes(&vec![0.02f32; out_dim * fc1_out]),
            )
            .tensor(
                &format!("{pfx}.linear_fc2.bias"),
                &[out_dim as u64],
                30,
                bf16_bytes(&vec![0.0f32; out_dim]),
            );
    }

    b.build()
}

/// Writes the synthetic mmproj to a temp dir and opens it.
fn open_synthetic_mmproj(dir: &std::path::Path) -> GgufFile {
    let path = dir.join("synthetic-mmproj.gguf");
    std::fs::write(&path, build_synthetic_mmproj_bytes()).expect("write synthetic mmproj");
    GgufFile::open(&path).expect("open synthetic mmproj")
}

fn cosine(a: &[f32], b: &[f32]) -> f64 {
    assert_eq!(a.len(), b.len(), "cosine inputs must have equal length");
    let (mut dot, mut na, mut nb) = (0.0f64, 0.0f64, 0.0f64);
    for (&x, &y) in a.iter().zip(b.iter()) {
        dot += x as f64 * y as f64;
        na += x as f64 * x as f64;
        nb += y as f64 * y as f64;
    }
    if na == 0.0 || nb == 0.0 {
        return 1.0;
    }
    dot / (na.sqrt() * nb.sqrt())
}

fn assert_outputs_close(cpu: &VisionOutput, gpu: &VisionOutput, label: &str, gate: f64) {
    assert_eq!(cpu.num_tokens, gpu.num_tokens, "{label}: num_tokens");
    assert_eq!(cpu.patch_grid, gpu.patch_grid, "{label}: patch_grid");
    assert_eq!(cpu.merged_grid, gpu.merged_grid, "{label}: merged_grid");
    assert_eq!(cpu.hidden_dim, gpu.hidden_dim, "{label}: hidden_dim");

    let merger_cos = cosine(&cpu.merger_embeds, &gpu.merger_embeds);
    println!("{label}: merger cosine {merger_cos:.6}");
    let mut deepstack_cos = [0.0f64; 3];
    for (layer, (c, g)) in cpu
        .deepstack_embeds
        .iter()
        .zip(gpu.deepstack_embeds.iter())
        .enumerate()
    {
        assert_eq!(c.len(), g.len(), "{label}: deepstack {layer} length");
        deepstack_cos[layer] = cosine(c, g);
        println!(
            "{label}: deepstack[{layer}] cosine {}",
            deepstack_cos[layer]
        );
    }
    // Assert only after every number is printed, so a failure still reports
    // the full picture.
    assert!(
        merger_cos >= gate,
        "{label}: merger cosine {merger_cos:.6} < {gate}"
    );
    for (layer, &ds_cos) in deepstack_cos.iter().enumerate() {
        assert!(
            ds_cos >= gate,
            "{label}: deepstack[{layer}] cosine {ds_cos:.6} < {gate}"
        );
    }
}

/// Tiny synthetic tower: `forward_patches_gpu` / `forward_image_gpu` vs the
/// CPU `forward_patches` / `forward_image`, cosine >= 0.999 everywhere.
#[test]
#[ignore]
fn synthetic_tower_gpu_matches_cpu_forward() {
    let _lock = gpu_lock();
    let dev = HipDevice::first().expect("HipDevice::first should succeed");
    dev.set_current().expect("set_current should succeed");

    let dir = tempfile::tempdir().expect("tempdir");
    let file = open_synthetic_mmproj(dir.path());
    let cpu_tower = VisionTower::from_gguf(&file).expect("CPU tower load");
    let mut gpu_tower = GpuVisionTower::from_gguf(&file, 0).expect("GPU tower load");

    let (h, w) = (8usize, 8usize); // ps = 4 -> 2x2 grid, 4 patches
    let image: Vec<f32> = (0..3 * h * w)
        .map(|i| ((i % 17) as f32 / 17.0) - 0.5)
        .collect();

    // Patch-feature path (forward_patches vs forward_patches_gpu).
    let (patches, grid_h, grid_w) = cpu_tower
        .patch_embed
        .forward(&image, h, w)
        .expect("CPU patch embed");
    let cpu_out = cpu_tower
        .forward_patches(&patches, grid_h, grid_w)
        .expect("CPU forward_patches");
    let gpu_out = gpu_tower
        .forward_patches_gpu(&patches, grid_h, grid_w)
        .expect("GPU forward_patches_gpu");
    assert_outputs_close(&cpu_out, &gpu_out, "forward_patches", 0.999);

    // Image path (shared patch extraction + folded patch GEMM on GPU).
    let cpu_img = cpu_tower.forward_image(&image, h, w).expect("CPU image");
    let gpu_img = gpu_tower
        .forward_image_gpu(&image, h, w)
        .expect("GPU image");
    assert_outputs_close(&cpu_img, &gpu_img, "forward_image", 0.999);

    gpu_tower.drop_device().expect("drop_device");
}

/// Real-model opt-in parity: real 8B mmproj, 32x32 patch grid (512x512 image,
/// 1024 patches, 256 merged tokens).
///
/// Gate: cosine >= 0.995 — the same gate a deeply chained all-bf16 pipeline
/// meets against its full-precision reference, because bf16 activation
/// roundings compound over depth. Measured on this card: 0.997-0.998 across
/// 27 blocks at 1024 patches, 0.9999+ on the tiny synthetic tower — the
/// pipeline mechanics are exact; the gap is bf16 activation quantization,
/// not implementation error. The tolerance is measured, then frozen.
#[test]
#[ignore = "loads the real mmproj model and runs the CPU tower, opt-in with -- --ignored"]
fn real_mmproj_gpu_forward_matches_cpu() {
    let _lock = gpu_lock();
    let manifest_dir = PathBuf::from(env!("CARGO_MANIFEST_DIR"));
    let path = manifest_dir.join("../../data/models/mmproj-qwen3vl_8b_q8.gguf");
    if !path.exists() {
        println!(
            "Real mmproj file not found at {:?}, skipping real forward.",
            path
        );
        return;
    }
    let dev = HipDevice::first().expect("HipDevice::first should succeed");
    dev.set_current().expect("set_current should succeed");

    let file = GgufFile::open(&path).expect("open mmproj");
    let cpu_tower = VisionTower::from_gguf(&file).expect("CPU tower load");
    let mut gpu_tower = GpuVisionTower::from_gguf(&file, 0).expect("GPU tower load");
    println!(
        "GPU tower resident weights: {:.2} MiB",
        gpu_tower.vram_bytes() as f64 / (1024.0 * 1024.0)
    );

    // 32x32 patch grid.
    let (h, w) = (512usize, 512usize);
    // Deterministic pseudo-random image: a constant image makes every patch
    // identical, which parks the attention softmax in a degenerate uniform
    // state and amplifies bf16 rounding into chaotic attention-weight flips —
    // a random image is the fair parity input.
    let mut rng = Xorshift::new(0x5EED_5EED_5EED);
    let image: Vec<f32> = (0..3 * h * w).map(|_| rng.next_scaled(1.0)).collect();

    // Diagnostic warm-up on a 2x2 grid: depth-27 parity with only 4 tokens
    // isolates bf16 accumulation from long-softmax amplification.
    let small_image = image[..3 * 32 * 32].to_vec();
    let cpu_small = cpu_tower
        .forward_image(&small_image, 32, 32)
        .expect("CPU small");
    let gpu_small = gpu_tower
        .forward_image_gpu(&small_image, 32, 32)
        .expect("GPU small");
    assert_outputs_close(&cpu_small, &gpu_small, "real 2x2 grid", 0.999);

    let cpu_out = cpu_tower.forward_image(&image, h, w).expect("CPU forward");
    let gpu_out = gpu_tower
        .forward_image_gpu(&image, h, w)
        .expect("GPU forward");
    assert_eq!(cpu_out.patch_grid, (32, 32));
    assert_eq!(cpu_out.merged_grid, (16, 16));
    assert_outputs_close(&cpu_out, &gpu_out, "real 32x32 grid", 0.995);

    gpu_tower.drop_device().expect("drop_device");
}

/// Lifecycle: while alive the tower holds a bounded (< 2 GiB) device
/// footprint; after drop_device (and after dropping the shell)
/// the tracked allocation is fully released.
#[test]
#[ignore]
fn gpu_tower_lifecycle_bounded_and_released() {
    let _lock = gpu_lock();
    let dev = HipDevice::first().expect("HipDevice::first should succeed");
    dev.set_current().expect("set_current should succeed");

    let dir = tempfile::tempdir().expect("tempdir");
    let file = open_synthetic_mmproj(dir.path());
    let mut tower = GpuVisionTower::from_gguf(&file, 0).expect("GPU tower load");

    let vram = tower.vram_bytes();
    println!("synthetic tower vram_bytes: {vram}");
    assert!(vram > 0, "tower must hold device buffers");
    assert!(
        vram < 2 * 1024 * 1024 * 1024,
        "tower resident weights must stay under 2 GiB, got {vram}"
    );

    let tracked = tracked_device_bytes();
    assert!(
        tracked < 2 * 1024 * 1024 * 1024,
        "tracked device bytes {tracked} B must stay under 2 GiB while the tower is alive"
    );

    tower.drop_device().expect("drop_device");
    drop(tower);
    let after = tracked_device_bytes();
    assert_eq!(
        after, 0,
        "tracked device bytes must be fully released after drop, got {after} B"
    );
}
