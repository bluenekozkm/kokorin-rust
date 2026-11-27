//! Prefix KV-cache parity and measurement tests.
//!
//! GPU tests are opt-in:
//! `cargo test -p kokorin-dit --features gpu-tests -- --ignored --nocapture`.
//! Each one keeps dispatches bounded (one bounded dispatch per logical op):
//! the fixture
//! geometry is tiny (single-digit band counts, one band of <= 4 rows) and
//! the measured copy bench submits ONE bounded `hipMemcpyDtoD` per dispatch.
#![cfg(feature = "gpu-tests")]

use kokorin_backend::GpuBuffer;
use kokorin_dit::{DitConditioning, DitConfig, DitModel, GpuDiTRunner};
use kokorin_gguf::testutil::{create_dummy_dit_gguf, create_dummy_dit_gguf_q8_blocks};
use kokorin_gguf::GgufFile;
use std::io::Write;

fn write_temp_gguf(bytes: &[u8]) -> tempfile::NamedTempFile {
    let mut tmp = tempfile::NamedTempFile::new().expect("create tempfile");
    tmp.write_all(bytes).expect("write bytes");
    tmp
}

/// head_dim 128 fixture geometry so the materialized attention path (the
/// only path the KV-cache decode serves) engages: hidden 128 = 1 head x 128.
fn mat_config() -> DitConfig {
    // The fixture generator ties context_dim to hidden_dim (text_norm holds
    // hidden_dim values), so the context is 128 too.
    DitConfig {
        hidden_dim: 128,
        num_blocks: 2,
        num_heads: 1,
        head_dim: 128,
        in_channels: 64,
        out_channels: 64,
        context_dim: 128,
        axes_dims: [16, 56, 56],
        theta: 10000.0,
        time_embed_dim: kokorin_dit::TIME_EMBED_DIM,
        time_max_period: kokorin_dit::TIME_MAX_PERIOD,
        time_factor: kokorin_dit::TIME_FACTOR,
    }
}

/// Joint layout: 4 VLM slots (3 text + 1 reference vision slot) + one
/// 4-row target block → T = 3 + 4 + 4 = 11, prefix = 7 (64% of the
/// sequence cached).
struct Fixture {
    txt: Vec<f32>,
    mask: Vec<bool>,
    shapes: Vec<(usize, usize, usize)>,
    latents: Vec<f32>,
}

fn fixture() -> Fixture {
    // 4 VLM slots (3 text + 1 reference vision slot): the txt chain emits
    // one row per VLM slot, vision slots included.
    let txt: Vec<f32> = (0..4 * 128).map(|i| 0.2 + (i % 7) as f32 * 0.05).collect();
    let mut mask = vec![false; 3];
    mask.extend(std::iter::repeat_n(true, 1)); // one ref slot (4 rows)
    mask.extend(std::iter::repeat_n(true, 1)); // one target slot (4 rows)
    let shapes = vec![(1usize, 2usize, 2usize), (1usize, 2usize, 2usize)];
    let latents: Vec<f32> = (0..8 * 64)
        .map(|i| ((i % 11) as f32 - 5.0) * 0.05)
        .collect();
    Fixture {
        txt,
        mask,
        shapes,
        latents,
    }
}

fn cond<'a>(f: &'a Fixture, latents: &'a [f32]) -> DitConditioning<'a> {
    DitConditioning {
        txt_embeddings: &f.txt,
        txt_attention_mask: None,
        image_pad_mask: &f.mask,
        img_shapes: &f.shapes,
        latents,
    }
}

/// Runs `steps` denoise steps on ONE runner (the KV cache must persist
/// across steps), feeding each step's velocity back into the latents so
/// steps differ. Returns every step's velocity output.
fn run_steps(
    model: &mut DitModel,
    streamer: &kokorin_dit::BlockStreamer<'_>,
    f: &Fixture,
    latents: &mut [f32],
    steps: usize,
    kv_cache: bool,
) -> Vec<Vec<f32>> {
    let mut runner = GpuDiTRunner::new(None);
    runner.kv_cache_enabled = kv_cache;
    let mut out = Vec::new();
    let timesteps = [0.6f32, 0.45, 0.3, 0.15, 0.05];
    for step in 0..steps {
        let c = cond(f, latents);
        let t = timesteps[step % timesteps.len()];
        let v = model
            .forward_streaming_gpu(streamer, &mut runner, &c, t)
            .expect("gpu forward step");
        // The decode must actually engage: step 0 prefills (capture), steps
        // 1..N decode over the target rows only. Without this a vacuous
        // cache (the decode gate never firing) would make the parity check
        // below pass for the wrong reason — both runs merely uncached.
        if kv_cache {
            assert_eq!(
                runner.step_perf.kv_decode_step,
                step > 0,
                "step {step}: kv decode gate must fire exactly after the prefill"
            );
        }
        // Euler-ish update over the TARGET latents only: the velocity covers
        // the target rows (the last block), and the prefix (text + refs)
        // must stay constant for the whole job — that is exactly the
        // step-invariance the KV cache relies on.
        let channels = 64usize;
        let target_elems = 4 * channels; // one (1,2,2) target block
        let (prefix_l, target_l) = latents.split_at_mut(latents.len() - target_elems);
        let _ = prefix_l;
        for (l, &v) in target_l.iter_mut().zip(v.iter()) {
            *l -= 0.01 * v;
        }
        out.push(v);
    }
    out
}

fn assert_bitexact(a: &[Vec<f32>], b: &[Vec<f32>], label: &str) {
    assert_eq!(a.len(), b.len());
    for (step, (x, y)) in a.iter().zip(b.iter()).enumerate() {
        assert_eq!(x.len(), y.len());
        for (i, (&u, &v)) in x.iter().zip(y.iter()).enumerate() {
            assert_eq!(
                u.to_bits(),
                v.to_bits(),
                "{label} step {step}: kv-cached output diverges from the uncached path at \
                 {i}: {u} vs {v} (step 0 is identical by construction; steps 1+ exercise \
                 the decode path)"
            );
        }
    }
}

#[cfg(feature = "gpu-tests")]
#[test]
#[ignore = "requires physical AMD GPU with ROCm / HIP runtime"]
fn test_gpu_kv_cache_decode_bitexact_vs_uncached() {
    let tmp = write_temp_gguf(&create_dummy_dit_gguf(2, 128, 1, 256, 64));
    let file = GgufFile::open(tmp.path()).expect("open GGUF");
    let streamer = kokorin_dit::BlockStreamer::new(&file).expect("streamer");
    let f = fixture();

    // A: uncached — every step runs the full sequence.
    let mut latents_a = f.latents.clone();
    let mut model_a = DitModel::from_streamer(&streamer, mat_config()).expect("model a");
    let out_a = run_steps(&mut model_a, &streamer, &f, &mut latents_a, 3, false);
    drop(model_a);

    // B: KV cache on — step 1 prefills (capture), steps 2..N decode.
    let mut latents_b = f.latents.clone();
    let mut model_b = DitModel::from_streamer(&streamer, mat_config()).expect("model b");
    model_b.set_use_kv_cache(true);
    let out_b = run_steps(&mut model_b, &streamer, &f, &mut latents_b, 3, true);

    assert_bitexact(&out_a, &out_b, "bf16-resident");
}

/// Same parity with the cache on the `host_pinned` storage
/// (`runtime.kv_cache_storage = "host_pinned"`): the prefill captures each
/// block's prefix K/V into pinned host RAM (sync D2H) and every decode step
/// streams the layer's rows back over PCIe (async H2D). Same bytes, same
/// kernels — the output must stay bit-identical.
#[cfg(feature = "gpu-tests")]
#[test]
#[ignore = "requires physical AMD GPU with ROCm / HIP runtime"]
fn test_gpu_kv_cache_host_storage_decode_bitexact_vs_uncached() {
    use kokorin_config::KvCacheStorage;

    let tmp = write_temp_gguf(&create_dummy_dit_gguf(2, 128, 1, 256, 64));
    let file = GgufFile::open(tmp.path()).expect("open GGUF");
    let streamer = kokorin_dit::BlockStreamer::new(&file).expect("streamer");
    let f = fixture();

    let mut latents_a = f.latents.clone();
    let mut model_a = DitModel::from_streamer(&streamer, mat_config()).expect("model a");
    let out_a = run_steps(&mut model_a, &streamer, &f, &mut latents_a, 3, false);
    drop(model_a);

    let mut latents_b = f.latents.clone();
    let mut model_b = DitModel::from_streamer(&streamer, mat_config()).expect("model b");
    model_b.set_use_kv_cache(true);
    model_b.set_kv_cache_storage(KvCacheStorage::HostPinned);
    let out_b = run_steps(&mut model_b, &streamer, &f, &mut latents_b, 3, true);

    assert_bitexact(&out_a, &out_b, "host-pinned storage");
}

#[cfg(feature = "gpu-tests")]
#[test]
#[ignore = "requires physical AMD GPU with ROCm / HIP runtime"]
fn test_gpu_kv_cache_decode_bitexact_q8_resident() {
    // Same parity on the Q8 residency (the production config): per-GEMM
    // materialize runs inside the decode block forward too.
    use kokorin_config::DitWeightResidency;

    let tmp = write_temp_gguf(&create_dummy_dit_gguf_q8_blocks(2, 128, 1, 256, 64));
    let file = GgufFile::open(tmp.path()).expect("open Q8 GGUF");
    let streamer = kokorin_dit::BlockStreamer::new(&file).expect("streamer");
    let f = fixture();

    let mut latents_a = f.latents.clone();
    let mut model_a = DitModel::from_streamer(&streamer, mat_config()).expect("model a");
    model_a
        .load_blocks_gpu(&streamer, DitWeightResidency::Q8)
        .expect("load q8");
    let out_a = run_steps(&mut model_a, &streamer, &f, &mut latents_a, 3, false);
    drop(model_a);

    let mut latents_b = f.latents.clone();
    let mut model_b = DitModel::from_streamer(&streamer, mat_config()).expect("model b");
    model_b
        .load_blocks_gpu(&streamer, DitWeightResidency::Q8)
        .expect("load q8 b");
    model_b.set_use_kv_cache(true);
    let out_b = run_steps(&mut model_b, &streamer, &f, &mut latents_b, 3, true);

    assert_bitexact(&out_a, &out_b, "q8-resident");
}

#[cfg(feature = "gpu-tests")]
#[test]
#[ignore = "requires physical AMD GPU with ROCm / HIP runtime"]
fn bench_kv_cache_d2d_copy_dispatch() {
    // Bounded-dispatch check: measured per-dispatch duration of the copy op.
    // One bounded hipMemcpyDtoD per dispatch (the reference prefix rows are
    // 8256 x 4096 = 33.8M bf16 elements < MAX_ELEMS_PER_DISPATCH = 64M, so
    // the whole refill is ONE dispatch).
    let prefix_rows = 8256usize;
    let hidden = 4096usize;
    let count = prefix_rows * hidden;
    let src = GpuBuffer::<half::bf16>::alloc(count).expect("alloc src");
    let mut dst = GpuBuffer::<half::bf16>::alloc(count).expect("alloc dst");
    let runner = GpuDiTRunner::new(None);

    // Warm-up: the first HIP submit in a process pays module/context init
    // (measured 90 ms once) — discard it before measuring steady state.
    for _ in 0..3 {
        dst.copy_range_from_device_async(&src, 0, 0, count, runner.stream.as_ref())
            .expect("warm-up copy");
    }
    if let Some(s) = runner.stream.as_ref() {
        s.synchronize().expect("sync");
    }
    let mut worst = 0.0f64;
    let mut total = 0.0f64;
    let mut worst_drain = 0.0f64;
    let mut total_drain = 0.0f64;
    for _ in 0..10 {
        let t = std::time::Instant::now();
        dst.copy_range_from_device_async(&src, 0, 0, count, runner.stream.as_ref())
            .expect("copy");
        let ms = t.elapsed().as_secs_f64() * 1000.0;
        worst = worst.max(ms);
        total += ms;
        // Sync-inclusive wall: submit + device execution (one copy in
        // flight, so this bounds the device duration of ONE dispatch).
        let t2 = std::time::Instant::now();
        if let Some(s) = runner.stream.as_ref() {
            s.synchronize().expect("sync");
        } else {
            unsafe {
                kokorin_backend::ffi::kokorin_hip_device_synchronize();
            }
        }
        let ms2 = t2.elapsed().as_secs_f64() * 1000.0;
        worst_drain = worst_drain.max(ms2);
        total_drain += ms2;
    }
    println!(
        "kv-cache D2D copy {} MiB: submit wall worst {:.4} ms mean {:.4} ms; \
         device (submit+sync) worst {:.3} ms mean {:.3} ms over 10 runs",
        count as f64 * 2.0 / (1024.0 * 1024.0),
        worst,
        total / 10.0,
        worst_drain,
        total_drain / 10.0
    );
    assert!(
        worst < 20.0,
        "a 65 MiB D2D copy submit must stay far below 20 ms, got {worst} ms"
    );
}

/// Bounded-dispatch check: measured per-dispatch duration of the host-pinned
/// refill path (`runtime.kv_cache_storage = "host_pinned"`). One bounded
/// `hipMemcpyHtoD` per dispatch from pinned host RAM — the shape the decode
/// steps submit once per transformer block (64 MiB at one ref, 128 MiB at
/// two, ...).
#[cfg(feature = "gpu-tests")]
#[test]
#[ignore = "requires physical AMD GPU with ROCm / HIP runtime"]
fn bench_kv_cache_h2d_copy_dispatch() {
    use kokorin_backend::PinnedHostBuffer;

    let prefix_rows = 8256usize; // 2-ref reference class
    let hidden = 4096usize;
    let count = prefix_rows * hidden;
    let mut src = PinnedHostBuffer::<half::bf16>::alloc(count).expect("alloc pinned src");
    for (i, v) in src.as_mut_slice().iter_mut().enumerate() {
        *v = half::bf16::from_f32(((i % 31) as f32 - 15.0) * 0.03);
    }
    let mut dst = GpuBuffer::<half::bf16>::alloc(count).expect("alloc dst");
    let runner = GpuDiTRunner::new(None);

    // Warm-up as in the D2D bench: discard the first-submit context init.
    for _ in 0..3 {
        dst.copy_range_from_host_async(src.as_slice(), 0, count, runner.stream.as_ref())
            .expect("warm-up copy");
    }
    if let Some(s) = runner.stream.as_ref() {
        s.synchronize().expect("sync");
    }
    let mut worst = 0.0f64;
    let mut total = 0.0f64;
    let mut worst_drain = 0.0f64;
    let mut total_drain = 0.0f64;
    for _ in 0..10 {
        let t = std::time::Instant::now();
        dst.copy_range_from_host_async(src.as_slice(), 0, count, runner.stream.as_ref())
            .expect("copy");
        let ms = t.elapsed().as_secs_f64() * 1000.0;
        worst = worst.max(ms);
        total += ms;
        let t2 = std::time::Instant::now();
        if let Some(s) = runner.stream.as_ref() {
            s.synchronize().expect("sync");
        } else {
            unsafe {
                kokorin_backend::ffi::kokorin_hip_device_synchronize();
            }
        }
        let ms2 = t2.elapsed().as_secs_f64() * 1000.0;
        worst_drain = worst_drain.max(ms2);
        total_drain += ms2;
    }
    println!(
        "kv-cache H2D copy {} MiB (pinned -> device): submit wall worst {:.4} ms mean {:.4} ms; \
         transfer (submit+sync) worst {:.3} ms mean {:.3} ms over 10 runs",
        count as f64 * 2.0 / (1024.0 * 1024.0),
        worst,
        total / 10.0,
        worst_drain,
        total_drain / 10.0
    );
    assert!(
        worst < 20.0,
        "a 65 MiB H2D copy submit must stay far below 20 ms, got {worst} ms"
    );
}

/// CFG double capture: the job's positive forward runs on the model's
/// primary runner and the uncond (negative) forward on `uncond_runner`.
/// Each runner must capture its OWN prefix KV once (step 0,
/// `kv_decode_step == false`) and decode afterwards (`kv_decode_step ==
/// true`) — verified as runner state (`kv_capture_fingerprint`,
/// `step_perf.kv_decode_step`), not log lines. Two logical forwards per
/// step (host launches stay O(logical ops)); the fixture
/// geometry keeps every dispatch bounded and the runner's yield cadence
/// runs inside each forward.
#[test]
#[ignore = "requires physical AMD GPU with ROCm / HIP runtime"]
fn test_gpu_cfg_uncond_runner_captures_independently() {
    let tmp = write_temp_gguf(&create_dummy_dit_gguf(2, 128, 1, 256, 64));
    let file = GgufFile::open(tmp.path()).expect("open GGUF");
    let streamer = kokorin_dit::BlockStreamer::new(&file).expect("streamer");
    let f = fixture();

    // Same joint geometry (mask / shapes / latents), different text rows —
    // the step fingerprints differ, so each runner captures its own prefix.
    let neg_txt: Vec<f32> = (0..4 * 128).map(|i| 0.75 - (i % 5) as f32 * 0.06).collect();
    let cond_neg = DitConditioning {
        txt_embeddings: &neg_txt,
        txt_attention_mask: None,
        image_pad_mask: &f.mask,
        img_shapes: &f.shapes,
        latents: &f.latents,
    };

    let mut model = DitModel::from_streamer(&streamer, mat_config()).expect("model");
    model.set_use_kv_cache(true);
    let mut latents = f.latents.clone();
    let timesteps = [0.6f32, 0.45, 0.3];
    let target_elems = 4 * 64; // one (1,2,2) target block, 64 channels

    for (step, &t) in timesteps.iter().enumerate() {
        let c = cond(&f, &latents);
        let v_pos = model
            .forward_gpu(&streamer, &c, t)
            .expect("cond gpu forward step");
        let v_neg = model
            .forward_gpu_uncond(&streamer, &cond_neg, t)
            .expect("uncond gpu forward step");

        assert_eq!(v_pos.len(), target_elems, "cond velocity is target-only");
        assert_eq!(v_neg.len(), target_elems, "uncond velocity is target-only");
        assert!(
            v_pos.iter().zip(v_neg.iter()).any(|(a, b)| a != b),
            "step {step}: the uncond velocity must differ from the cond velocity"
        );

        let runner = model
            .runner
            .as_ref()
            .expect("cond runner after forward_gpu");
        let uncond = model
            .uncond_runner
            .as_ref()
            .expect("uncond runner after forward_gpu_uncond");
        assert_ne!(
            runner.kv_capture_fingerprint, 0,
            "step {step}: cond runner must hold a prefix capture"
        );
        assert_ne!(
            uncond.kv_capture_fingerprint, 0,
            "step {step}: uncond runner must hold its own prefix capture"
        );
        assert_eq!(
            runner.step_perf.kv_decode_step,
            step > 0,
            "step {step}: cond decode gate must fire only after the prefill"
        );
        assert_eq!(
            uncond.step_perf.kv_decode_step,
            step > 0,
            "step {step}: uncond decode gate must fire only after the prefill"
        );

        // Euler-ish update over the TARGET latents only, as in `run_steps`.
        let split_at = latents.len() - target_elems;
        let (_, target_l) = latents.split_at_mut(split_at);
        for (l, &v) in target_l.iter_mut().zip(v_pos.iter()) {
            *l -= 0.01 * v;
        }
    }
    model.drop_device().ok();
}

// ---------------------------------------------------------------------------
// Real-weights verification: 2-ref geometry at the 832x1216
// reference class on the production Q8 GGUF, cache on vs off must be
// bit-identical over the steps.
// ---------------------------------------------------------------------------

/// `MemAvailable` in KiB from /proc/meminfo — the OOM guard below reads it
/// before touching the real model (same probe as the diagnostic tests).
#[cfg(feature = "gpu-tests")]
fn mem_available_kib() -> u64 {
    let content = std::fs::read_to_string("/proc/meminfo").expect("read /proc/meminfo on Linux");
    for line in content.lines() {
        if let Some(rest) = line.strip_prefix("MemAvailable:") {
            return rest
                .split_whitespace()
                .next()
                .and_then(|v| v.parse::<u64>().ok())
                .expect("MemAvailable carries a kB value");
        }
    }
    panic!("MemAvailable not found in /proc/meminfo");
}

#[cfg(feature = "gpu-tests")]
#[test]
#[ignore = "requires physical AMD GPU + data/models/qwen-image-2.1-UC-Q8_0.gguf"]
fn test_gpu_kv_cache_real_weights_bitexact_2refs() {
    use kokorin_config::DitWeightResidency;

    // Host-RAM guard: a non-streaming build of the full model (all 32 blocks
    // dequantized to host RAM) balloons host RSS to ~17 GiB anon-rss until
    // the kernel OOM killer fires — see the model build below. The
    // streaming path peaks around 2 GiB (global tensors dequantized to f32 +
    // one Q8 block staging + fixtures). Fail fast with a clear message
    // instead of triggering the global OOM killer when less than 6 GiB is
    // actually available.
    const MIN_AVAILABLE_KIB: u64 = 6 * 1024 * 1024; // 6 GiB
    let available_kib = mem_available_kib();
    assert!(
        available_kib >= MIN_AVAILABLE_KIB,
        "MemAvailable {available_kib} KiB < 6 GiB floor: this test would OOM — free RAM and retry"
    );

    // CWD (crate dir) and repo-root variants, including deeper nestings
    // (up 4 from crates/<crate>).
    let candidates = [
        std::path::PathBuf::from("data/models/qwen-image-2.1-UC-Q8_0.gguf"),
        std::path::PathBuf::from("../../data/models/qwen-image-2.1-UC-Q8_0.gguf"),
        std::path::PathBuf::from("../../../data/models/qwen-image-2.1-UC-Q8_0.gguf"),
        std::path::PathBuf::from("../../../../data/models/qwen-image-2.1-UC-Q8_0.gguf"),
        // Sibling-of-repo checkout layout: <workspace>/kokorin/crates/<crate>
        // with the weights in <workspace>/models/ (user-supplied, config.toml
        // points there for real jobs).
        std::path::PathBuf::from("../../../models/qwen-image-2.1-UC-Q8_0.gguf"),
        std::path::Path::new(env!("CARGO_MANIFEST_DIR"))
            .parent()
            .unwrap()
            .parent()
            .unwrap()
            .join("data/models/qwen-image-2.1-UC-Q8_0.gguf"),
    ];
    let Some(path) = candidates.iter().find(|p| p.exists()) else {
        panic!("real Q8 GGUF not found in data/models/ — run this test on the reference machine");
    };
    let file = GgufFile::open(path).expect("open real GGUF");
    let streamer = kokorin_dit::BlockStreamer::new(&file).expect("streamer");
    // Header-only geometry probe: the GGUF stays mmap'd, so reading two
    // tensor infos costs bytes, NOT the ~1 GiB f32 materialization that
    // `streamer.load_weights()` would pay just to size the fixtures.
    let context_dim = file
        .meta()
        .find("txt_in.text_norm.weight")
        .expect("txt_in.text_norm.weight in the GGUF")
        .n_elements() as usize;
    let in_channels = *file
        .meta()
        .find("img_in.weight")
        .expect("img_in.weight in the GGUF")
        .shape_row_major()
        .last()
        .expect("img_in.weight is a matrix") as usize;

    // 832x1216 reference class: 52 x 76 latent tokens per image.
    let (hh, ww) = (52usize, 76usize);
    let block_rows = hh * ww; // 3952
    let text_slots = 64usize;
    let ref_slots = block_rows / 4; // one vision slot per 2x2 latent group
                                    // 2 references + 1 target: mask covers vlm slots (text + 2 ref slots
                                    // per ref) plus the appended target slots.
    let mut mask = vec![false; text_slots];
    mask.extend(std::iter::repeat_n(true, 2 * ref_slots));
    mask.extend(std::iter::repeat_n(true, ref_slots));
    let shapes = vec![(1usize, hh, ww); 3];
    let txt: Vec<f32> = (0..(text_slots + 2 * ref_slots) * context_dim)
        .map(|i| ((i % 13) as f32 - 6.0) * 0.01)
        .collect();
    let image_rows = 3 * block_rows;
    let latents: Vec<f32> = (0..image_rows * in_channels)
        .map(|i| ((i % 17) as f32 - 8.0) * 0.02)
        .collect();

    let config = {
        let mut c = kokorin_dit::DitConfig::qwen21_image();
        c.num_blocks = streamer.block_count();
        c
    };

    let run = |kv_cache: bool,
               storage: kokorin_config::KvCacheStorage|
     -> Result<Vec<Vec<f32>>, kokorin_dit::DitError> {
        // STREAMING model build (the production pattern, `dit_probe_tests`):
        // global tensors materialize on host, the transformer blocks stay on
        // storage and go straight to VRAM via `load_blocks_gpu(Q8)`. The
        // non-streaming `from_streamer` alternative dequantizes ALL 32 blocks
        // into host RAM (~13 GiB bf16) that the GPU-resident path never
        // reads — host RSS balloons ~17 GiB until the kernel OOM killer
        // fires.
        let mut model =
            DitModel::from_streamer_streaming(&streamer, config.clone()).expect("model");
        model
            .load_blocks_gpu(&streamer, DitWeightResidency::Q8)
            .expect("load q8 blocks");
        model.set_use_kv_cache(kv_cache);
        model.set_kv_cache_storage(storage);
        let mut latents = latents.clone();
        let mut runner = GpuDiTRunner::new(None);
        runner.kv_cache_enabled = kv_cache;
        let mut out = Vec::new();
        for step in 0..3 {
            let cond = DitConditioning {
                txt_embeddings: &txt,
                txt_attention_mask: None,
                image_pad_mask: &mask,
                img_shapes: &shapes,
                latents: &latents,
            };
            let t = [1.0f32, 0.75, 0.5][step];
            let t0 = std::time::Instant::now();
            let v = model.forward_streaming_gpu(&streamer, &mut runner, &cond, t)?;
            // Mechanical decode-gate assertion, same as the dummy tests: in
            // the cached run step 0 must prefill and steps 1..N must DECODE
            // (a vacuous cache would make the bit-exact comparison below
            // pass for the wrong reason — two uncached runs); in the
            // uncached run the gate must never fire.
            assert_eq!(
                runner.step_perf.kv_decode_step,
                kv_cache && step > 0,
                "[kv-real] step {step} kv={kv_cache}: unexpected decode gate state"
            );
            eprintln!(
                "[kv-real] step {step} kv={kv_cache} wall={:.2}s decode_step={}",
                t0.elapsed().as_secs_f64(),
                runner.step_perf.kv_decode_step
            );
            let target_elems = block_rows * in_channels;
            let split_at = latents.len() - target_elems;
            let (_, target_l) = latents.split_at_mut(split_at);
            for (l, &v) in target_l.iter_mut().zip(v.iter()) {
                *l -= 0.01 * v;
            }
            out.push(v);
        }
        model.drop_device().ok();
        Ok(out)
    };

    eprintln!("[kv-real] uncached run...");
    let out_a = run(false, kokorin_config::KvCacheStorage::Device).expect("[kv-real] uncached run");
    // The device-storage cached leg can be refused by the reservation's
    // free-VRAM gate on a desktop that already holds most of the card — that
    // refusal is the exact scenario `host_pinned` exists for, so it SKIPS
    // (loud) instead of failing the gate: parity then rests on the
    // host_pinned leg, and the device leg stays mandatory whenever VRAM
    // actually fits the cache.
    eprintln!("[kv-real] cached run...");
    let out_b = match run(true, kokorin_config::KvCacheStorage::Device) {
        Ok(out) => Some(out),
        Err(e) if e.to_string().contains("of VRAM for the prefix KV cache") => {
            eprintln!("[kv-real] device-storage leg SKIPPED — the VRAM gate refused: {e}");
            None
        }
        Err(e) => panic!("[kv-real] device-storage cached run failed: {e}"),
    };
    eprintln!("[kv-real] host-pinned cached run...");
    let out_c =
        run(true, kokorin_config::KvCacheStorage::HostPinned).expect("[kv-real] host-pinned run");

    let compare = |a: &[Vec<f32>], b: &[Vec<f32>], label: &str| {
        assert_eq!(a.len(), b.len());
        for (step, (x, y)) in a.iter().zip(b.iter()).enumerate() {
            assert_eq!(x.len(), y.len());
            for (i, (&u, &v)) in x.iter().zip(y.iter()).enumerate() {
                assert_eq!(
                    u.to_bits(),
                    v.to_bits(),
                    "real weights step {step} ({label}): kv-cached output diverges at {i}: \
                     {u} vs {v}"
                );
            }
            eprintln!(
                "[kv-real] step {step} ({label}): bit-identical over {} values",
                x.len()
            );
        }
    };
    compare(&out_a, &out_c, "host_pinned storage");
    match out_b {
        Some(out_b) => compare(&out_a, &out_b, "device storage"),
        None => eprintln!(
            "[kv-real] device-storage parity NOT verified this run (VRAM gate refused — \
             free VRAM and re-run to cover both legs)"
        ),
    }
}
