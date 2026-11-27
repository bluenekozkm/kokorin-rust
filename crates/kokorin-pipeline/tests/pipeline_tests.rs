use kokorin_encoder::EncoderOutput;
use kokorin_pipeline::{
    combined_ref_sha, compute_cache_key, embed_key_neg, embed_key_pos, should_preview, CancelToken,
    DenoiseConfig, DenoiseLoop, EmbedCache, FlowMatchEulerDiscreteScheduler, PipelineError,
    CACHE_VERSION,
};

#[test]
fn test_flow_match_scheduler_exact_sigmas() {
    let mut scheduler = FlowMatchEulerDiscreteScheduler::default();
    assert_eq!(scheduler.config().num_train_timesteps, 1000);
    assert_eq!(scheduler.config().base_shift, 0.5);
    assert_eq!(scheduler.config().max_shift, 1.15);
    assert_eq!(scheduler.config().base_image_seq_len, 256);
    assert_eq!(scheduler.config().max_image_seq_len, 4096);
    assert_eq!(scheduler.config().shift_terminal, 0.0);

    // 4-step schedule @ image_seq_len=1024
    let timesteps = scheduler
        .set_timesteps(4, 1024)
        .expect("set_timesteps should succeed");
    assert_eq!(timesteps.len(), 4);
    assert_eq!(scheduler.sigmas().len(), 5);

    let sigmas = scheduler.sigmas();
    // Reference values from Python diffusers FlowMatchEulerDiscreteScheduler
    // with the Qwen-Image-2.1 scheduler config (base 0.5/256, max 1.15/4096,
    // shift_terminal unset): mu = 0.63 for seq_len 1024.
    // [1.0, 0.84923483, 0.65248946, 0.38494475, 0.0]
    assert!((sigmas[0] - 1.0).abs() < 1e-5);
    assert!((sigmas[1] - 0.8492348).abs() < 1e-5);
    assert!((sigmas[2] - 0.6524895).abs() < 1e-5);
    assert!((sigmas[3] - 0.3849447).abs() < 1e-5);
    assert_eq!(sigmas[4], 0.0);

    // Strictly monotonic decreasing
    for i in 0..4 {
        assert!(sigmas[i] > sigmas[i + 1]);
    }

    // 40-step standard inference schedule
    let timesteps40 = scheduler.set_timesteps(40, 1024).unwrap();
    assert_eq!(timesteps40.len(), 40);
    assert_eq!(scheduler.sigmas().len(), 41);
    let sigmas40 = scheduler.sigmas();
    assert!((sigmas40[0] - 1.0).abs() < 1e-5);
    assert!((sigmas40[1] - 0.9865278).abs() < 1e-4);
    assert!((sigmas40[39] - 0.0459325).abs() < 1e-5);
    assert_eq!(sigmas40[40], 0.0);

    // Error on 0 steps
    assert!(matches!(
        scheduler.set_timesteps(0, 1024),
        Err(PipelineError::InvalidSteps(0))
    ));
}

#[test]
fn test_scheduler_step_integration() {
    let mut scheduler = FlowMatchEulerDiscreteScheduler::default();
    scheduler.set_timesteps(4, 1024).unwrap();

    let sigmas = scheduler.sigmas().to_vec();
    let dt0 = sigmas[1] - sigmas[0]; // negative

    let mut latents = vec![2.0f32, -3.0f32];
    let velocity = vec![0.5f32, 1.5f32];

    scheduler.step(&velocity, &mut latents, 0).unwrap();

    let expected_0 = 2.0 + dt0 * 0.5;
    let expected_1 = -3.0 + dt0 * 1.5;
    assert!((latents[0] - expected_0).abs() < 1e-6);
    assert!((latents[1] - expected_1).abs() < 1e-6);

    // Out of bounds step index error
    assert!(matches!(
        scheduler.step(&velocity, &mut latents, 4),
        Err(PipelineError::InvalidStepIndex {
            step_idx: 4,
            num_steps: 4
        })
    ));

    // Mismatched dimension error
    let bad_velocity = vec![0.5f32];
    assert!(matches!(
        scheduler.step(&bad_velocity, &mut latents, 1),
        Err(PipelineError::SchedulerError(_))
    ));
}

#[test]
fn test_embed_cache_v5_key_and_lru() {
    let ref1 = "e3b0c44298fc1c149afbf4c8996fb92427ae41e4649b934ca495991b7852b855";
    let ref2 = "ba7816bf8f01cfea414140de5dae2223b00361a396177a9cb410ff61f20015ad";

    let combined_12 = combined_ref_sha(&[ref1, ref2]);
    let combined_21 = combined_ref_sha(&[ref2, ref1]);
    // Order matters
    assert_ne!(combined_12, combined_21);

    let key_pos = embed_key_pos(&combined_12, 1024, "anime girl with red hair");
    let key_neg = embed_key_neg(&combined_12, 1024, "low quality, blurry");

    // The embed-cache version covers the current reference preprocessing
    // (white-composite alpha over white, 1024-side LANCZOS thumbnail cap,
    // LANCZOS resize at output_resolution² geometry), so stale v3/v4 entries
    // must be unreachable under the current keys.
    assert_eq!(CACHE_VERSION, "v5");
    assert!(
        key_pos.starts_with("v5::pos::"),
        "positive key must be pinned to the v5 format, got {key_pos}"
    );
    assert!(
        key_neg.starts_with("v5::neg::"),
        "negative key must be pinned to the v5 format, got {key_neg}"
    );
    assert!(key_pos.starts_with(&format!("{CACHE_VERSION}::pos::{}", &combined_12[..16])));
    assert!(key_neg.starts_with(&format!("{CACHE_VERSION}::neg::{}", &combined_12[..16])));
    assert!(
        !key_pos.starts_with("v4::"),
        "v4 keys must never be produced under the current cache version"
    );

    let auto_pos = compute_cache_key("anime girl", 1024, &[ref1], false);
    assert!(auto_pos.contains("::pos::"));
    let auto_neg = compute_cache_key("blurry", 1024, &[ref1], true);
    assert!(auto_neg.contains("::neg::"));

    // Test LRU cache with capacity 3
    let mut cache = EmbedCache::new(3);
    assert_eq!(cache.max_entries(), 3);
    assert_eq!(cache.len(), 0);

    let dummy_output =
        |val: f32| EncoderOutput::new(vec![val], vec![true], vec![false], 1, 1, 1).unwrap();

    cache.insert("key1".to_string(), dummy_output(1.0));
    cache.insert("key2".to_string(), dummy_output(2.0));
    cache.insert("key3".to_string(), dummy_output(3.0));
    assert_eq!(cache.len(), 3);

    // Access "key1", promoting it to most recently used (order now: key2, key3, key1)
    assert_eq!(cache.get("key1").unwrap().embeds[0], 1.0);

    // Insert "key4": capacity 3 reached -> oldest "key2" must be evicted
    cache.insert("key4".to_string(), dummy_output(4.0));
    assert_eq!(cache.len(), 3);
    assert!(!cache.contains_key("key2"));
    assert!(cache.contains_key("key1"));
    assert!(cache.contains_key("key3"));
    assert!(cache.contains_key("key4"));

    // Save and load round-trip
    let tmp = tempfile::NamedTempFile::new().unwrap();
    cache.save_to_file(tmp.path()).unwrap();

    let loaded = EmbedCache::load_from_file(tmp.path()).unwrap();
    assert_eq!(loaded.len(), 3);
    assert!(loaded.contains_key("key1"));
    assert!(loaded.contains_key("key4"));
}

#[test]
fn test_denoise_loop_cooperative_cancel() {
    let mut scheduler = FlowMatchEulerDiscreteScheduler::default();
    scheduler.set_timesteps(10, 1024).unwrap();

    let mut latents = vec![0.0f32; 16];
    let cancel_token = CancelToken::new();

    let mut denoise_loop = DenoiseLoop::default();

    // 1. Pre-cancelled
    cancel_token.cancel();
    assert!(cancel_token.is_cancelled());

    let mut steps_executed = 0;
    let res = denoise_loop.run(
        &scheduler,
        &mut latents,
        &cancel_token,
        |_step, _lat| {
            steps_executed += 1;
            Ok(vec![0.1f32; 16])
        },
        |_step, _lat| Ok(()),
    );
    assert!(matches!(res, Err(PipelineError::Cancelled)));
    assert_eq!(steps_executed, 0);

    // 2. Cancelled mid-loop at step 3
    let cancel_token2 = CancelToken::new();
    let token_clone = cancel_token2.clone();
    let mut steps_executed2 = 0;

    let res2 = denoise_loop.run(
        &scheduler,
        &mut latents,
        &cancel_token2,
        |step, _lat| {
            steps_executed2 += 1;
            if step == 2 {
                token_clone.cancel();
            }
            Ok(vec![0.1f32; 16])
        },
        |_step, _lat| Ok(()),
    );
    assert!(matches!(res2, Err(PipelineError::Cancelled)));
    // Steps 0, 1, 2 executed; at step 3 start, check() aborts!
    assert_eq!(steps_executed2, 3);
}

#[test]
fn test_denoise_loop_preview_cadence() {
    let mut scheduler = FlowMatchEulerDiscreteScheduler::default();
    let total_steps = 10;
    scheduler.set_timesteps(total_steps, 1024).unwrap();

    // Test helper function `should_preview`
    assert!(!should_preview(0, 10, 0));
    assert!(!should_preview(9, 10, 0)); // 0 = off

    // preview_every = 3: steps 2 (idx 2 + 1 = 3), 5 (idx 5 + 1 = 6), 8 (idx 8 + 1 = 9), 9 (final step 10)
    assert!(!should_preview(0, 10, 3));
    assert!(!should_preview(1, 10, 3));
    assert!(should_preview(2, 10, 3));
    assert!(should_preview(5, 10, 3));
    assert!(should_preview(8, 10, 3));
    assert!(should_preview(9, 10, 3));

    // Run denoise loop with preview_every = 3, yield_every = 2
    let config = DenoiseConfig {
        preview_every: 3,
        yield_every: 2,
        sleep_on_yield: false,
        yield_sleep_ms: 0,
    };
    let mut denoise_loop = DenoiseLoop::new(config);
    let cancel_token = CancelToken::new();

    let mut latents = vec![1.0f32; 8];
    let mut preview_steps = Vec::new();

    denoise_loop
        .run(
            &scheduler,
            &mut latents,
            &cancel_token,
            |_step, _lat| Ok(vec![0.5f32; 8]),
            |step, _lat| {
                preview_steps.push(step);
                Ok(())
            },
        )
        .unwrap();

    assert_eq!(preview_steps, vec![2, 5, 8, 9]);
    // 10 steps with yield_every = 2 -> 5 yields triggered
    assert_eq!(denoise_loop.yield_count(), 5);
}

/// Tiny parity-graph DiT test config: hidden 64, 2 heads (head_dim 32),
/// axes [4, 14, 14] summing to 32, 2 blocks, intermediate 128, context 64.
fn tiny_dit_config() -> kokorin_dit::DitConfig {
    kokorin_dit::DitConfig {
        hidden_dim: 64,
        num_blocks: 2,
        num_heads: 2,
        head_dim: 32,
        in_channels: 64,
        out_channels: 64,
        context_dim: 64,
        axes_dims: [4, 14, 14],
        theta: 10000.0,
        time_embed_dim: kokorin_dit::TIME_EMBED_DIM,
        time_max_period: kokorin_dit::TIME_MAX_PERIOD,
        time_factor: kokorin_dit::TIME_FACTOR,
    }
}

fn open_dummy_dit_gguf(
    num_blocks: usize,
    hidden_dim: usize,
    num_heads: usize,
) -> tempfile::NamedTempFile {
    use kokorin_gguf::testutil::create_dummy_dit_gguf;
    use std::io::Write;

    let bytes = create_dummy_dit_gguf(num_blocks, hidden_dim, num_heads, hidden_dim * 2, 64);
    let mut tmp = tempfile::NamedTempFile::new().expect("create tempfile");
    tmp.write_all(&bytes).expect("write bytes");
    tmp
}

/// t2i conditioning inputs for `vlm_len` text tokens over a `hh × ww` target.
fn t2i_conditioning_inputs(
    vlm_len: usize,
    hh: usize,
    ww: usize,
    context_dim: usize,
) -> (Vec<f32>, Vec<bool>) {
    let txt = vec![0.2f32; vlm_len * context_dim];
    let mut mask = vec![false; vlm_len];
    mask.extend(std::iter::repeat_n(true, (hh * ww) / 4));
    (txt, mask)
}

#[test]
fn test_denoise_loop_with_dit_synthetic() {
    use kokorin_dit::{BlockStreamer, DitModel};
    use kokorin_gguf::GgufFile;

    let tmp = open_dummy_dit_gguf(2, 64, 2);
    let file = GgufFile::open(tmp.path()).expect("open GGUF");
    let streamer = BlockStreamer::new(&file).expect("create streamer");
    let model = DitModel::from_streamer(&streamer, tiny_dit_config()).expect("create DitModel");

    let mut scheduler = FlowMatchEulerDiscreteScheduler::default();
    let num_steps = 5;
    scheduler.set_timesteps(num_steps, 1024).unwrap();

    let height_tokens = 2;
    let width_tokens = 2;
    let num_image_tokens = height_tokens * width_tokens; // 4 tokens
    let initial_latents = vec![0.5f32; num_image_tokens * 64];
    let (txt_embeddings, image_pad_mask) =
        t2i_conditioning_inputs(2, height_tokens, width_tokens, 64);
    let img_shapes = [(1usize, height_tokens, width_tokens)];
    let cancel_token = CancelToken::new();

    // 1. Run in-memory DiT denoise loop
    let mut latents_in_memory = initial_latents.clone();
    let mut previews_in_memory = Vec::new();
    let mut loop_in_memory = DenoiseLoop::new(DenoiseConfig {
        preview_every: 2,
        yield_every: 2,
        sleep_on_yield: false,
        yield_sleep_ms: 0,
    });

    loop_in_memory
        .run_dit(
            &scheduler,
            &mut latents_in_memory,
            &model,
            None,
            None,
            &txt_embeddings,
            &image_pad_mask,
            &img_shapes,
            &cancel_token,
            |step, _lat| {
                previews_in_memory.push(step);
                Ok(())
            },
        )
        .expect("run_dit in-memory");

    assert_eq!(previews_in_memory, vec![1, 3, 4]); // 5 steps, preview_every=2 -> step 1 (2nd), 3 (4th), 4 (final)

    // 2. Run streaming DiT denoise loop
    let mut latents_streaming = initial_latents.clone();
    let mut loop_streaming = DenoiseLoop::new(DenoiseConfig {
        preview_every: 2,
        yield_every: 2,
        sleep_on_yield: false,
        yield_sleep_ms: 0,
    });

    loop_streaming
        .run_dit(
            &scheduler,
            &mut latents_streaming,
            &model,
            Some(&streamer),
            None,
            &txt_embeddings,
            &image_pad_mask,
            &img_shapes,
            &cancel_token,
            |_step, _lat| Ok(()),
        )
        .expect("run_dit streaming");

    // Streaming and in-memory paths must produce numerically identical latents
    assert_eq!(latents_in_memory.len(), latents_streaming.len());
    for (a, b) in latents_in_memory.iter().zip(latents_streaming.iter()) {
        assert!(
            (a - b).abs() < 1e-5,
            "streaming must match in-memory latents: {a} vs {b}"
        );
    }

    // Initial latents must have evolved
    let max_diff: f32 = initial_latents
        .iter()
        .zip(latents_in_memory.iter())
        .map(|(a, b)| (a - b).abs())
        .fold(0.0, f32::max);
    assert!(max_diff > 1e-4, "latents must advance across denoise steps");
}

#[test]
fn test_denoise_loop_dit_cooperative_cancel() {
    use kokorin_dit::{BlockStreamer, DitModel};
    use kokorin_gguf::GgufFile;

    let tmp = open_dummy_dit_gguf(1, 32, 2);
    let file = GgufFile::open(tmp.path()).expect("open GGUF");
    let streamer = BlockStreamer::new(&file).expect("create streamer");

    let mut config = tiny_dit_config();
    config.hidden_dim = 32;
    config.num_blocks = 1;
    config.head_dim = 16;
    config.axes_dims = [4, 6, 6];
    config.context_dim = 32;

    let model = DitModel::from_streamer(&streamer, config).expect("create DitModel");

    let mut scheduler = FlowMatchEulerDiscreteScheduler::default();
    scheduler.set_timesteps(10, 1024).expect("set timesteps");

    let mut latents = vec![0.5f32; 4 * 64];
    let (txt, image_pad_mask) = t2i_conditioning_inputs(3, 2, 2, 32);
    let img_shapes = [(1usize, 2usize, 2usize)];
    let cancel_token = CancelToken::new();
    let token_clone = cancel_token.clone();

    let mut denoise_loop = DenoiseLoop::default();
    let mut step_count = 0;

    let res = denoise_loop.run_dit(
        &scheduler,
        &mut latents,
        &model,
        Some(&streamer),
        None,
        &txt,
        &image_pad_mask,
        &img_shapes,
        &cancel_token,
        |step, _lat| {
            step_count += 1;
            if step == 2 {
                token_clone.cancel();
            }
            Ok(())
        },
    );

    assert!(matches!(res, Err(PipelineError::Cancelled)));
    assert_eq!(step_count, 3); // Steps 0, 1, 2 executed, cancelled before step 3
}

#[test]
fn test_dit_denoise_40_steps_convergence_and_parity() {
    use kokorin_dit::{BlockStreamer, DitModel};
    use kokorin_gguf::GgufFile;

    let tmp = open_dummy_dit_gguf(2, 64, 2);
    let file = GgufFile::open(tmp.path()).expect("open GGUF");
    let streamer = BlockStreamer::new(&file).expect("create streamer");
    let model = DitModel::from_streamer(&streamer, tiny_dit_config()).expect("create DitModel");

    let mut scheduler = FlowMatchEulerDiscreteScheduler::default();
    let total_steps = 40;
    scheduler.set_timesteps(total_steps, 1024).unwrap();

    let height_tokens = 2;
    let width_tokens = 2;
    let num_tokens = height_tokens * width_tokens;
    let initial_latents = vec![1.0f32; num_tokens * 64];
    let (txt, image_pad_mask) = t2i_conditioning_inputs(2, height_tokens, width_tokens, 64);
    let img_shapes = [(1usize, height_tokens, width_tokens)];
    let cancel_token = CancelToken::new();

    let mut step1_latents_ref = Vec::new();
    let mut step40_latents_ref = Vec::new();
    let mut latents_ref = initial_latents.clone();

    // Run reference trajectory
    let mut loop_ref = DenoiseLoop::new(DenoiseConfig {
        preview_every: 1,
        yield_every: 4,
        sleep_on_yield: false,
        yield_sleep_ms: 0,
    });

    loop_ref
        .run_dit(
            &scheduler,
            &mut latents_ref,
            &model,
            None,
            None,
            &txt,
            &image_pad_mask,
            &img_shapes,
            &cancel_token,
            |step, lat| {
                if step == 0 {
                    step1_latents_ref = lat.to_vec();
                } else if step == total_steps - 1 {
                    step40_latents_ref = lat.to_vec();
                }
                Ok(())
            },
        )
        .unwrap();

    // Run streaming trajectory
    let mut step1_latents_stream = Vec::new();
    let mut step40_latents_stream = Vec::new();
    let mut latents_stream = initial_latents.clone();

    let mut loop_stream = DenoiseLoop::new(DenoiseConfig {
        preview_every: 1,
        yield_every: 4,
        sleep_on_yield: false,
        yield_sleep_ms: 0,
    });

    loop_stream
        .run_dit(
            &scheduler,
            &mut latents_stream,
            &model,
            Some(&streamer),
            None,
            &txt,
            &image_pad_mask,
            &img_shapes,
            &cancel_token,
            |step, lat| {
                if step == 0 {
                    step1_latents_stream = lat.to_vec();
                } else if step == total_steps - 1 {
                    step40_latents_stream = lat.to_vec();
                }
                Ok(())
            },
        )
        .unwrap();

    // Helper for cosine similarity
    let cosine_sim = |a: &[f32], b: &[f32]| -> f32 {
        let mut dot = 0.0f32;
        let mut norm_a = 0.0f32;
        let mut norm_b = 0.0f32;
        for (&x, &y) in a.iter().zip(b.iter()) {
            dot += x * y;
            norm_a += x * x;
            norm_b += y * y;
        }
        dot / (norm_a.sqrt() * norm_b.sqrt())
    };

    // Assert step 1 and step 40 parity: cosine similarity >= 0.995
    // (the all-bf16 chained-pipeline gate).
    let sim_step1 = cosine_sim(&step1_latents_ref, &step1_latents_stream);
    let sim_step40 = cosine_sim(&step40_latents_ref, &step40_latents_stream);

    println!("Step 1 cosine similarity: {sim_step1:.6}");
    println!("Step 40 cosine similarity: {sim_step40:.6}");

    assert!(
        sim_step1 >= 0.995,
        "Step 1 latent cosine must be >= 0.995, got {sim_step1}"
    );
    assert!(
        sim_step40 >= 0.995,
        "Step 40 latent cosine must be >= 0.995, got {sim_step40}"
    );

    // Trajectory must not be vacuous: latents must move and stay finite.
    let moved: f32 = initial_latents
        .iter()
        .zip(step1_latents_ref.iter())
        .map(|(a, b)| (a - b).abs())
        .fold(0.0f32, f32::max);
    assert!(moved > 1e-4, "latents must advance on step 1");
    for val in latents_stream {
        assert!(val.is_finite());
    }
}
#[test]
fn test_dit_per_tensor_cosine_similarity() {
    use kokorin_dit::gpu::{cast_slice_bf16, cast_slice_f32};

    // Test across synthetic tensor with varying magnitudes
    let n = 4096;
    let original: Vec<f32> = (0..n).map(|i| ((i as f32) * 0.01).sin()).collect();

    // Host f32 -> bf16 -> f32 roundtrip
    let bf16_data = cast_slice_bf16(&original);
    let restored = cast_slice_f32(&bf16_data);

    let mut dot = 0.0f32;
    let mut norm_orig = 0.0f32;
    let mut norm_rest = 0.0f32;
    for (&a, &b) in original.iter().zip(restored.iter()) {
        dot += a * b;
        norm_orig += a * a;
        norm_rest += b * b;
    }
    let sim = dot / (norm_orig.sqrt() * norm_rest.sqrt());

    println!("Per-tensor BF16 roundtrip cosine similarity: {sim:.7}");
    // Gate: per-tensor cosine >= 0.999
    assert!(
        sim >= 0.999,
        "Per-tensor cosine similarity must be >= 0.999, got {sim}"
    );
}

#[test]
fn test_ring_safety_stress_bench_10_iterations() {
    use kokorin_dit::gpu::GpuDiTRunner;
    use kokorin_dit::{build_rope_tables, DitBlockTensors, JointLayout, ModulationParams};

    let hidden_dim = 32;
    let intermediate_dim = 64;
    let num_heads = 2;
    let axes_dims = [4, 6, 6];

    let block = DitBlockTensors {
        block_idx: 0,
        attn_q: vec![0.03f32; hidden_dim * hidden_dim],
        attn_k: vec![0.03f32; hidden_dim * hidden_dim],
        attn_v: vec![0.03f32; hidden_dim * hidden_dim],
        attn_out: vec![0.03f32; hidden_dim * hidden_dim],
        q_norm: vec![1.0f32; 16],
        k_norm: vec![1.0f32; 16],
        mlp_gate: vec![0.03f32; intermediate_dim * hidden_dim],
        mlp_proj: vec![0.03f32; intermediate_dim * hidden_dim],
        mlp_out: vec![0.03f32; hidden_dim * intermediate_dim],
    };

    // 256 joint tokens (>= BAND_MIN_RESOLUTION) → 64-row bands under the guard.
    let seq_len = 256usize;
    let prefix_len = 128usize;
    let mut image_pad_mask = vec![false; prefix_len];
    image_pad_mask.extend(std::iter::repeat_n(true, seq_len - prefix_len));
    let mut image_ids = vec![-1i32; prefix_len];
    image_ids.extend(std::iter::repeat_n(0i32, seq_len - prefix_len));
    let mut target_token_mask = vec![false; prefix_len];
    target_token_mask.extend(std::iter::repeat_n(true, seq_len - prefix_len));
    let layout = JointLayout {
        vlm_len: prefix_len,
        target_tokens: seq_len - prefix_len,
        seq_len,
        prefix_len,
        image_pad_mask: image_pad_mask.clone(),
        image_ids,
        target_token_mask,
        repeats: vec![1; seq_len],
        key_valid: None,
    };
    let rope = build_rope_tables(&[(1, 16, 8)], &image_pad_mask, axes_dims, 10000.0).expect("rope");

    let mod_params = ModulationParams::identity(hidden_dim);

    let mut runner = GpuDiTRunner::new_with_yield_every(4, None);

    // Per iteration: ceil(256 / GEMM_BAND_ROWS) bands × 7 projections.
    let bands = 256usize.div_ceil(kokorin_dit::gpu::GEMM_BAND_ROWS as usize);

    // Run 10 consecutive stress iterations
    let iterations = 10;
    for iter in 0..iterations {
        let mut x = vec![0.1f32 * ((iter + 1) as f32); seq_len * hidden_dim];
        let dispatches_before = runner.guard.dispatch_count();
        let yields_before = runner.scheduler.yield_count;

        runner
            .forward_block_cpu_probe(
                &block,
                &mut x,
                &mod_params,
                &rope,
                &layout,
                hidden_dim,
                num_heads,
            )
            .expect("probe forward");

        let dispatches_after = runner.guard.dispatch_count();
        let yields_after = runner.scheduler.yield_count;

        // Per iteration: ceil(256 / GEMM_BAND_ROWS) bands × 7 projections.
        let bands = 256usize.div_ceil(kokorin_dit::gpu::GEMM_BAND_ROWS as usize);
        assert_eq!(dispatches_after - dispatches_before, 7 * bands as u64);
        assert!(yields_after >= yields_before + bands as u64);

        // Verify output is clean and finite
        for val in x {
            assert!(val.is_finite());
        }
    }

    assert_eq!(
        runner.guard.dispatch_count(),
        7 * bands as u64 * iterations as u64
    );
    assert!(runner.scheduler.yield_count >= bands as u64 * iterations as u64);
}
