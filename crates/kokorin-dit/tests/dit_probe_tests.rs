//! Diagnostic probe (`probe_full_depth_velocity`):
//! depth-prefix DiT forward with the REAL GGUF on a 16x16-token canvas
//! (256x256), fed (a) an all-zero latent and (b) a smooth spatial gradient,
//! at a fixed t=0.5. For each prefix depth in [8, 16, 24, 32] the model is
//! rebuilt with the streaming constructor (globals only, blocks stay on
//! storage) and both modes are run. Reports per-token velocity statistics and
//! folds mean |v| at token-x/y mod 2 and mod 4. A stationary per-token
//! modulation (RoPE/mask/modulation bug) shows as coherent fold amplitude that
//! grows with depth; a clean DiT shows smooth velocity with fold amplitude
//! within noise of the field.
//!
//! The streaming constructor keeps peak RAM at globals + ~1 block (~1.5 GiB),
//! so the sweep fits a 31 GiB machine — pre-collecting all blocks would not.
//!
//! `probe_gpu_cpu_forward_parity` runs the same full-depth CPU
//! streaming forward against `forward_streaming_gpu` with a real
//! `GpuDiTRunner` (Q8 residency like production) and folds the CPU-vs-GPU
//! DIFFERENCE field at token x/y mod 2 and mod 4: a device-path bug shows as
//! coherent fold structure in the difference field, not just elevated L2.
//!
//! Run: cargo test --release -p kokorin-dit --test dit_probe_tests -- \
//!        --ignored --nocapture probe_full_depth_velocity
//! (GPU probe additionally needs `--features gpu-tests` + an AMD GPU)

use kokorin_dit::conditioning::DitConditioning;
use kokorin_dit::model::{DitConfig, DitModel};
use kokorin_dit::streaming::BlockStreamer;
use kokorin_gguf::GgufFile;
use std::path::PathBuf;

fn golden_fixture_path(rel: &str) -> Option<PathBuf> {
    ["", "../.."]
        .iter()
        .map(|base| std::path::Path::new(base).join(rel))
        .find(|p| p.exists())
}

struct Fixture {
    txt: Vec<f32>,
    mask: Vec<bool>,
    shapes: Vec<(usize, usize, usize)>,
    target_tokens: usize,
    in_channels: usize,
    hidden_dim: usize,
    num_heads: usize,
    context_dim: usize,
}

fn parse_fixture(path: &PathBuf) -> Fixture {
    let raw = std::fs::read_to_string(path).expect("read fixture");
    let v: serde_json::Value = serde_json::from_str(&raw).expect("parse fixture");
    let as_f32 = |arr: &serde_json::Value| -> Vec<f32> {
        arr.as_array()
            .unwrap()
            .iter()
            .map(|x| x.as_f64().unwrap() as f32)
            .collect()
    };
    let shapes: Vec<(usize, usize, usize)> = v["img_shapes"]
        .as_array()
        .unwrap()
        .iter()
        .map(|s| {
            let a = s.as_array().unwrap();
            (
                a[0].as_u64().unwrap() as usize,
                a[1].as_u64().unwrap() as usize,
                a[2].as_u64().unwrap() as usize,
            )
        })
        .collect();
    let target_tokens: usize = shapes.last().unwrap().1 * shapes.last().unwrap().2;
    Fixture {
        txt: as_f32(&v["txt_embeddings"]),
        mask: v["image_pad_mask"]
            .as_array()
            .unwrap()
            .iter()
            .map(|f| match f {
                serde_json::Value::Bool(b) => *b,
                serde_json::Value::Number(n) => n.as_f64().unwrap() != 0.0,
                o => panic!("bad mask {o}"),
            })
            .collect(),
        shapes,
        target_tokens,
        in_channels: v["in_channels"].as_u64().unwrap() as usize,
        hidden_dim: v["hidden_dim"].as_u64().unwrap() as usize,
        num_heads: v["num_heads"].as_u64().unwrap() as usize,
        context_dim: v["context_dim"].as_u64().unwrap() as usize,
    }
}

fn grid_latent(tokens_per_side: usize, ch: usize, mode: &str) -> Vec<f32> {
    let n = tokens_per_side * tokens_per_side;
    let mut lat = vec![0.0f32; n * ch];
    for y in 0..tokens_per_side {
        for x in 0..tokens_per_side {
            let f = match mode {
                "zeros" => 0.0,
                "grad" => {
                    (2.0 * std::f32::consts::PI * x as f32 / tokens_per_side as f32).sin()
                        * (2.0 * std::f32::consts::PI * y as f32 / tokens_per_side as f32).cos()
                        * 0.5
                }
                other => panic!("mode {other}"),
            };
            for c in 0..ch {
                lat[(y * tokens_per_side + x) * ch + c] = f;
            }
        }
    }
    lat
}

fn analyze(tag: &str, v: &[f32], tokens_per_side: usize, ch: usize) {
    let n = tokens_per_side * tokens_per_side;
    // per-token mean |v|
    let mut mabs = vec![0.0f64; n];
    let mut vrms = 0.0f64;
    for t in 0..n {
        let mut s = 0.0f64;
        for c in 0..ch {
            let a = (v[t * ch + c] as f64).abs();
            s += a;
            vrms += (v[t * ch + c] as f64) * (v[t * ch + c] as f64);
        }
        mabs[t] = s / ch as f64;
    }
    vrms = (vrms / (n * ch) as f64).sqrt();
    // folds at mod 2 and mod 4 on both axes
    for m in [2usize, 4] {
        for axis in ["x", "y"] {
            let mut sum = vec![0.0f64; m];
            let mut cnt = vec![0u64; m];
            for y in 0..tokens_per_side {
                for x in 0..tokens_per_side {
                    let idx = match axis {
                        "x" => x % m,
                        _ => y % m,
                    };
                    sum[idx] += mabs[y * tokens_per_side + x];
                    cnt[idx] += 1;
                }
            }
            let vals: Vec<f64> = (0..m).map(|i| sum[i] / cnt[i] as f64).collect();
            let lo = vals.iter().cloned().fold(f64::INFINITY, f64::min);
            let hi = vals.iter().cloned().fold(f64::NEG_INFINITY, f64::max);
            let grand = sum.iter().sum::<f64>() / cnt.iter().sum::<u64>() as f64;
            println!(
                "{tag}: mean|v| fold @{axis}%{m}: {:?} p2p={:.5} ({:.2}% of grand {:.5})",
                vals.iter().map(|v| format!("{v:.5}")).collect::<Vec<_>>(),
                hi - lo,
                100.0 * (hi - lo) / grand,
                grand
            );
        }
    }
    // smoothness: rms of the discrete Laplacian of mean|v| relative to its own rms
    let mut lap2 = 0.0f64;
    let mut cnt2 = 0u64;
    for y in 1..tokens_per_side - 1 {
        for x in 1..tokens_per_side - 1 {
            let t = y * tokens_per_side + x;
            let l =
                mabs[t - 1] + mabs[t + 1] + mabs[t - tokens_per_side] + mabs[t + tokens_per_side]
                    - 4.0 * mabs[t];
            lap2 += l * l;
            cnt2 += 1;
        }
    }
    let mlap = (lap2 / cnt2 as f64).sqrt();
    let mabs_rms = (mabs.iter().map(|a| a * a).sum::<f64>() / n as f64).sqrt();
    println!(
        "{tag}: velocity rms={vrms:.5} mean|v| rms={mabs_rms:.5} laplacian-rs(mean|v|)={mlap:.6} ratio={:.3}",
        mlap / mabs_rms
    );
}

/// CPU-vs-GPU difference-field analysis. Reports relative L2 and max |diff|
/// over the velocity block, then — the decisive metric — the per-token
/// difference magnitude folded at token x/y mod 2 and mod 4 (peak-to-peak as
/// % of the grand mean) plus the laplacian ratio of the difference-magnitude
/// field. A device-path bug shows as COHERENT structure in the difference
/// field (high fold p2p), not just elevated L2.
#[cfg(feature = "gpu-tests")]
fn analyze_diff(tag: &str, cpu: &[f32], gpu: &[f32], tokens_per_side: usize, ch: usize) {
    let n = tokens_per_side * tokens_per_side;
    assert_eq!(cpu.len(), gpu.len(), "cpu/gpu velocity blocks must align");
    let mut l2 = 0.0f64;
    let mut ref_l2 = 0.0f64;
    let mut max_diff = 0.0f32;
    let mut mabs = vec![0.0f64; n];
    for t in 0..n {
        let mut s = 0.0f64;
        for c in 0..ch {
            let d = gpu[t * ch + c] - cpu[t * ch + c];
            l2 += (d as f64) * (d as f64);
            ref_l2 += (cpu[t * ch + c] as f64) * (cpu[t * ch + c] as f64);
            max_diff = max_diff.max(d.abs());
            s += (d as f64).abs();
        }
        mabs[t] = s / ch as f64;
    }
    let rel_l2 = if ref_l2 > 0.0 {
        l2.sqrt() / ref_l2.sqrt()
    } else {
        0.0
    };
    let grand = mabs.iter().sum::<f64>() / n as f64;
    println!(
        "{tag}: rel L2(cpu,gpu)={rel_l2:.3e} max|diff|={max_diff:.3e} mean|diff|/token={grand:.3e}"
    );
    if grand <= 0.0 {
        println!("{tag}: difference field all-zero — CPU and GPU outputs bit-identical");
        return;
    }
    // folds at mod 2 and mod 4 on both axes
    for m in [2usize, 4] {
        for axis in ["x", "y"] {
            let mut sum = vec![0.0f64; m];
            let mut cnt = vec![0u64; m];
            for y in 0..tokens_per_side {
                for x in 0..tokens_per_side {
                    let idx = match axis {
                        "x" => x % m,
                        _ => y % m,
                    };
                    sum[idx] += mabs[y * tokens_per_side + x];
                    cnt[idx] += 1;
                }
            }
            let vals: Vec<f64> = (0..m).map(|i| sum[i] / cnt[i] as f64).collect();
            let lo = vals.iter().cloned().fold(f64::INFINITY, f64::min);
            let hi = vals.iter().cloned().fold(f64::NEG_INFINITY, f64::max);
            println!(
                "{tag}: mean|diff| fold @{axis}%{m}: {:?} p2p={:.3e} ({:.2}% of grand {:.3e})",
                vals.iter().map(|v| format!("{v:.3e}")).collect::<Vec<_>>(),
                hi - lo,
                100.0 * (hi - lo) / grand,
                grand
            );
        }
    }
    // smoothness: rms of the discrete Laplacian of mean|diff| relative to its own rms
    let mut lap2 = 0.0f64;
    let mut cnt2 = 0u64;
    for y in 1..tokens_per_side - 1 {
        for x in 1..tokens_per_side - 1 {
            let t = y * tokens_per_side + x;
            let l =
                mabs[t - 1] + mabs[t + 1] + mabs[t - tokens_per_side] + mabs[t + tokens_per_side]
                    - 4.0 * mabs[t];
            lap2 += l * l;
            cnt2 += 1;
        }
    }
    let mlap = (lap2 / cnt2 as f64).sqrt();
    let mabs_rms = (mabs.iter().map(|a| a * a).sum::<f64>() / n as f64).sqrt();
    println!(
        "{tag}: diff-field rms={mabs_rms:.3e} laplacian-rs(diff-field)={mlap:.3e} ratio={:.3}",
        mlap / mabs_rms
    );
    println!(
        "{tag}: GUIDE: rel L2 <= ~1e-2 with diff-fold p2p <= ~2% and lap-ratio << 0.1 => GPU path \
         clean; coherent diff-fold p2p (>> 2%) => the 16px grid's birthplace is the GPU path"
    );
}

/// `MemAvailable` in KiB from /proc/meminfo; panics when unreadable (fail
/// loud, never guess).
fn mem_available_kib() -> u64 {
    let raw = std::fs::read_to_string("/proc/meminfo").expect("read /proc/meminfo");
    for line in raw.lines() {
        if let Some(rest) = line.strip_prefix("MemAvailable:") {
            let kib = rest.trim().trim_end_matches("kB").trim();
            return kib.parse::<u64>().expect("parse MemAvailable value");
        }
    }
    panic!("MemAvailable not found in /proc/meminfo");
}

/// Qwen-2.1 config fields overridden from the real fixture + this sweep's
/// prefix depth (first `num_blocks` blocks run).
fn fixture_config(fx: &Fixture, num_blocks: usize) -> DitConfig {
    let mut config = DitConfig::qwen21_image();
    config.hidden_dim = fx.hidden_dim;
    config.num_heads = fx.num_heads;
    config.head_dim = fx.hidden_dim / fx.num_heads;
    config.num_blocks = num_blocks;
    config.in_channels = fx.in_channels;
    config.out_channels = fx.in_channels;
    config.context_dim = fx.context_dim;
    config
}

/// CPU streaming forward of both probe latents at a depth prefix; returns
/// `[(mode, velocity block)]` in ["zeros", "grad"] order.
fn run_model(
    streamer: &BlockStreamer,
    fx: &Fixture,
    depth: usize,
) -> Vec<(&'static str, Vec<f32>)> {
    let config = fixture_config(fx, depth);
    let model = DitModel::from_streamer_streaming(streamer, config).expect("model");
    ["zeros", "grad"]
        .iter()
        .map(|&mode| {
            let lat = grid_latent(16, fx.in_channels, mode);
            let cond = DitConditioning {
                txt_embeddings: &fx.txt,
                txt_attention_mask: None,
                image_pad_mask: &fx.mask,
                img_shapes: &fx.shapes,
                latents: &lat[..fx.target_tokens * fx.in_channels],
            };
            let v = model
                .forward_streaming(streamer, &cond, 0.5)
                .expect("forward");
            assert_eq!(v.len(), fx.target_tokens * fx.in_channels);
            (mode, v)
        })
        .collect()
}

#[test]
#[ignore = "diagnostic probe: needs fixtures/golden/dit_real_step1.json + real GGUFs"]
fn probe_full_depth_velocity() {
    const MIN_AVAILABLE_KIB: u64 = 6 * 1024 * 1024; // 6 GiB
    let available_kib = mem_available_kib();
    assert!(
        available_kib >= MIN_AVAILABLE_KIB,
        "MemAvailable {available_kib} KiB < 6 GiB floor: probe would OOM — free RAM and retry"
    );

    let Some(fixture) = golden_fixture_path("fixtures/golden/dit_real_step1.json") else {
        panic!("golden fixture fixtures/golden/dit_real_step1.json absent — export it first");
    };
    let fx = parse_fixture(&fixture);
    eprintln!(
        "fixture: target {} tokens, txt len {} rows, mask {} slots, shapes {:?}",
        fx.target_tokens,
        fx.txt.len() / fx.context_dim,
        fx.mask.len(),
        fx.shapes
    );

    let candidates = [
        "data/models/qwen-image-2.1-UC-Q8_0.gguf".to_string(),
        "../../data/models/qwen-image-2.1-UC-Q8_0.gguf".to_string(),
    ];
    let q8_path = candidates
        .iter()
        .find(|p| PathBuf::from(p).exists())
        .expect("Q8 gguf present");

    let file = GgufFile::open(std::path::Path::new(q8_path)).expect("open gguf");
    let streamer = BlockStreamer::new(&file).expect("streamer");
    let block_count = streamer.block_count();

    // Depth prefix sweep: rebuild the model per depth (streaming constructor
    // loads globals only, so this is cheap) and run both latents at t=0.5.
    for requested in [8usize, 16, 24, 32] {
        let depth = requested.min(block_count);
        eprintln!("=== depth {depth} (of {block_count}) blocks ===");
        for (mode, v) in run_model(&streamer, &fx, depth) {
            analyze(&format!("Q8 d={depth} {mode}"), &v, 16, fx.in_channels);
        }
    }
}

/// Full-depth (32 blocks) CPU streaming forward vs
/// `forward_streaming_gpu` on the same 16x16-token canvas with a real
/// `GpuDiTRunner` and Q8-resident blocks like production. Per mode it reports
/// relative L2(cpu, gpu), max |diff| and the CPU-vs-GPU difference field
/// folded at token x/y mod 2 / mod 4 (p2p as % of grand mean) plus its
/// laplacian ratio; a coherent fold means the visible 16px grid is born in
/// the GPU path.
///
/// Ring-safety: the standard banded runner path (`GpuDiTRunner::new`,
/// YieldScheduler defaults yield_every=4); the 256-token canvas trivially
/// decomposes into <128-row bands.
#[cfg(feature = "gpu-tests")]
#[test]
#[ignore = "diagnostic probe: needs fixtures/golden/dit_real_step1.json + real GGUF + AMD GPU"]
fn probe_gpu_cpu_forward_parity() {
    use kokorin_config::DitWeightResidency;

    const MIN_AVAILABLE_KIB: u64 = 6 * 1024 * 1024; // 6 GiB
    let available_kib = mem_available_kib();
    assert!(
        available_kib >= MIN_AVAILABLE_KIB,
        "MemAvailable {available_kib} KiB < 6 GiB floor: probe would OOM — free RAM and retry"
    );

    let Some(fixture) = golden_fixture_path("fixtures/golden/dit_real_step1.json") else {
        panic!("golden fixture fixtures/golden/dit_real_step1.json absent — export it first");
    };
    let fx = parse_fixture(&fixture);
    eprintln!(
        "fixture: target {} tokens, txt len {} rows, mask {} slots, shapes {:?}",
        fx.target_tokens,
        fx.txt.len() / fx.context_dim,
        fx.mask.len(),
        fx.shapes
    );

    let candidates = [
        "data/models/qwen-image-2.1-UC-Q8_0.gguf".to_string(),
        "../../data/models/qwen-image-2.1-UC-Q8_0.gguf".to_string(),
    ];
    let q8_path = candidates
        .iter()
        .find(|p| PathBuf::from(p).exists())
        .expect("Q8 gguf present");

    let file = GgufFile::open(std::path::Path::new(q8_path)).expect("open gguf");
    let streamer = BlockStreamer::new(&file).expect("streamer");
    let block_count = streamer.block_count();
    assert_eq!(
        block_count, 32,
        "parity probe expects the full 32-block model"
    );
    eprintln!("=== full depth {block_count} blocks: CPU streaming vs GPU streaming ===");

    // 1. CPU reference: the same streaming path `probe_full_depth_velocity`
    //    uses (globals + 1 block resident; peak RAM ~2 GiB).
    let cpu = run_model(&streamer, &fx, block_count);

    // 2. GPU: real GpuDiTRunner with YieldScheduler defaults, Q8-resident
    //    blocks exactly like production (Auto resolves the Q8_0 file to Q8).
    let mut model = DitModel::from_streamer_streaming(&streamer, fixture_config(&fx, block_count))
        .expect("model");
    model
        .load_blocks_gpu(&streamer, DitWeightResidency::Auto)
        .expect("load gpu blocks");
    assert!(
        model.weights_are_q8_resident(),
        "Auto must resolve the Q8_0 file to Q8 residency (production parity)"
    );
    let mut runner = kokorin_dit::gpu::GpuDiTRunner::new(None);
    for (mode, cpu_v) in &cpu {
        let lat = grid_latent(16, fx.in_channels, mode);
        let cond = DitConditioning {
            txt_embeddings: &fx.txt,
            txt_attention_mask: None,
            image_pad_mask: &fx.mask,
            img_shapes: &fx.shapes,
            latents: &lat[..fx.target_tokens * fx.in_channels],
        };
        let gpu_v = model
            .forward_streaming_gpu(&streamer, &mut runner, &cond, 0.5)
            .expect("gpu forward");
        assert_eq!(gpu_v.len(), fx.target_tokens * fx.in_channels);
        analyze_diff(
            &format!("Q8 d={block_count} cpu-vs-gpu {mode}"),
            cpu_v,
            &gpu_v,
            16,
            fx.in_channels,
        );
    }
    eprintln!(
        "ring-safety: dispatches={} yields={} (banded runner path, YieldScheduler defaults)",
        runner.guard.dispatch_count(),
        runner.scheduler.yield_count
    );
    runner.drop_device().expect("release runner scratch");
    model.drop_device().expect("release gpu blocks");
}
