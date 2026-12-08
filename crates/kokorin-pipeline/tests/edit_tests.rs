use kokorin_encoder::{EmbeddingSource, EncoderOutput, Qwen3VlLmBlock, Qwen3VlLmModel, RopeConfig};
use kokorin_pipeline::{
    calculate_dimensions, combined_ref_sha, compute_cache_key, resize_lanczos_rgb, CancelToken,
    EditConfig, EditPipeline, EmbedCache, PipelineError, ReferenceImage,
};
use kokorin_vae::decoder::AutoencoderKLQwenImage21Decoder;
use kokorin_vae::encoder::AutoencoderKLQwenImage21Encoder;
use kokorin_vae::weights::VaeWeights;
use serde_json::json;
use std::collections::HashSet;
use std::sync::{Arc, Mutex};

/// Creates a pair of fully connected, functional dummy VAE Encoder and Decoder from synthetic weights.
#[allow(clippy::vec_init_then_push)]
fn create_dummy_vae() -> (
    AutoencoderKLQwenImage21Encoder,
    AutoencoderKLQwenImage21Decoder,
) {
    let mut header = serde_json::Map::new();
    header.insert("__metadata__".to_owned(), json!({"format": "pt"}));

    let mut entries: Vec<(&str, Vec<usize>)> = Vec::new();

    // 1. Decoder tensors
    entries.push(("post_quant_conv.weight", vec![64, 64, 1, 1]));
    entries.push(("post_quant_conv.bias", vec![64]));
    entries.push(("decoder.conv_in.weight", vec![8, 64, 3, 3]));
    entries.push(("decoder.conv_in.bias", vec![8]));

    for r in 0..2 {
        let pr = format!("decoder.mid_block.resnets.{r}");
        entries.push((
            Box::leak(format!("{pr}.norm1.gamma").into_boxed_str()),
            vec![8],
        ));
        entries.push((
            Box::leak(format!("{pr}.conv1.weight").into_boxed_str()),
            vec![8, 8, 3, 3],
        ));
        entries.push((
            Box::leak(format!("{pr}.conv1.bias").into_boxed_str()),
            vec![8],
        ));
        entries.push((
            Box::leak(format!("{pr}.norm2.gamma").into_boxed_str()),
            vec![8],
        ));
        entries.push((
            Box::leak(format!("{pr}.conv2.weight").into_boxed_str()),
            vec![8, 8, 3, 3],
        ));
        entries.push((
            Box::leak(format!("{pr}.conv2.bias").into_boxed_str()),
            vec![8],
        ));
    }
    entries.push(("decoder.mid_block.attentions.0.norm.gamma", vec![8]));
    entries.push((
        "decoder.mid_block.attentions.0.to_qkv.weight",
        vec![24, 8, 1, 1],
    ));
    entries.push(("decoder.mid_block.attentions.0.to_qkv.bias", vec![24]));
    entries.push((
        "decoder.mid_block.attentions.0.proj.weight",
        vec![8, 8, 1, 1],
    ));
    entries.push(("decoder.mid_block.attentions.0.proj.bias", vec![8]));

    for b in 0..5 {
        let (in_c, out_c) = (8, 8);
        for r in 0..=2 {
            let pr = format!("decoder.up_blocks.{b}.resnets.{r}");
            entries.push((
                Box::leak(format!("{pr}.norm1.gamma").into_boxed_str()),
                vec![in_c],
            ));
            entries.push((
                Box::leak(format!("{pr}.conv1.weight").into_boxed_str()),
                vec![out_c, in_c, 3, 3],
            ));
            entries.push((
                Box::leak(format!("{pr}.conv1.bias").into_boxed_str()),
                vec![out_c],
            ));
            entries.push((
                Box::leak(format!("{pr}.norm2.gamma").into_boxed_str()),
                vec![out_c],
            ));
            entries.push((
                Box::leak(format!("{pr}.conv2.weight").into_boxed_str()),
                vec![out_c, out_c, 3, 3],
            ));
            entries.push((
                Box::leak(format!("{pr}.conv2.bias").into_boxed_str()),
                vec![out_c],
            ));
        }

        if b < 4 {
            let pu = format!("decoder.up_blocks.{b}.upsampler");
            entries.push((
                Box::leak(format!("{pu}.resample.1.weight").into_boxed_str()),
                vec![out_c, out_c, 3, 3],
            ));
            entries.push((
                Box::leak(format!("{pu}.resample.1.bias").into_boxed_str()),
                vec![out_c],
            ));
            entries.push((
                Box::leak(format!("{pu}.time_conv.weight").into_boxed_str()),
                vec![out_c * 2, out_c, 1, 1],
            ));
            entries.push((
                Box::leak(format!("{pu}.time_conv.bias").into_boxed_str()),
                vec![out_c * 2],
            ));
        }
    }
    entries.push(("decoder.norm_out.gamma", vec![8]));
    entries.push(("decoder.conv_out.weight", vec![3, 8, 3, 3]));
    entries.push(("decoder.conv_out.bias", vec![3]));

    // 2. Encoder tensors
    entries.push(("quant_conv.weight", vec![128, 128, 1, 1]));
    entries.push(("quant_conv.bias", vec![128]));
    entries.push(("encoder.conv_in.weight", vec![8, 3, 3, 3]));
    entries.push(("encoder.conv_in.bias", vec![8]));

    for r in 0..2 {
        let pr = format!("encoder.mid_block.resnets.{r}");
        entries.push((
            Box::leak(format!("{pr}.norm1.gamma").into_boxed_str()),
            vec![8],
        ));
        entries.push((
            Box::leak(format!("{pr}.conv1.weight").into_boxed_str()),
            vec![8, 8, 3, 3],
        ));
        entries.push((
            Box::leak(format!("{pr}.conv1.bias").into_boxed_str()),
            vec![8],
        ));
        entries.push((
            Box::leak(format!("{pr}.norm2.gamma").into_boxed_str()),
            vec![8],
        ));
        entries.push((
            Box::leak(format!("{pr}.conv2.weight").into_boxed_str()),
            vec![8, 8, 3, 3],
        ));
        entries.push((
            Box::leak(format!("{pr}.conv2.bias").into_boxed_str()),
            vec![8],
        ));
    }
    entries.push(("encoder.mid_block.attentions.0.norm.gamma", vec![8]));
    entries.push((
        "encoder.mid_block.attentions.0.to_qkv.weight",
        vec![24, 8, 1, 1],
    ));
    entries.push(("encoder.mid_block.attentions.0.to_qkv.bias", vec![24]));
    entries.push((
        "encoder.mid_block.attentions.0.proj.weight",
        vec![8, 8, 1, 1],
    ));
    entries.push(("encoder.mid_block.attentions.0.proj.bias", vec![8]));

    for b in 0..5 {
        let (in_c, out_c) = (8, 8);
        for r in 0..2 {
            let pr = format!("encoder.down_blocks.{b}.resnets.{r}");
            entries.push((
                Box::leak(format!("{pr}.norm1.gamma").into_boxed_str()),
                vec![in_c],
            ));
            entries.push((
                Box::leak(format!("{pr}.conv1.weight").into_boxed_str()),
                vec![out_c, in_c, 3, 3],
            ));
            entries.push((
                Box::leak(format!("{pr}.conv1.bias").into_boxed_str()),
                vec![out_c],
            ));
            entries.push((
                Box::leak(format!("{pr}.norm2.gamma").into_boxed_str()),
                vec![out_c],
            ));
            entries.push((
                Box::leak(format!("{pr}.conv2.weight").into_boxed_str()),
                vec![out_c, out_c, 3, 3],
            ));
            entries.push((
                Box::leak(format!("{pr}.conv2.bias").into_boxed_str()),
                vec![out_c],
            ));
        }

        if b < 4 {
            let pu = format!("encoder.down_blocks.{b}.downsampler");
            entries.push((
                Box::leak(format!("{pu}.resample.1.weight").into_boxed_str()),
                vec![out_c, out_c, 3, 3],
            ));
            entries.push((
                Box::leak(format!("{pu}.resample.1.bias").into_boxed_str()),
                vec![out_c],
            ));
            entries.push((
                Box::leak(format!("{pu}.time_conv.weight").into_boxed_str()),
                vec![out_c, out_c, 1, 1],
            ));
            entries.push((
                Box::leak(format!("{pu}.time_conv.bias").into_boxed_str()),
                vec![out_c],
            ));
        }
    }
    entries.push(("encoder.norm_out.gamma", vec![8]));
    entries.push(("encoder.conv_out.weight", vec![128, 8, 3, 3]));
    entries.push(("encoder.conv_out.bias", vec![128]));

    // Fill remaining keys
    let name_set: HashSet<&str> = entries.iter().map(|(n, _)| *n).collect();
    for &key in kokorin_vae::VAE_KEYS_238 {
        if !name_set.contains(key) {
            entries.push((key, vec![2]));
        }
    }

    let mut payload = Vec::new();
    for (name, shape) in entries {
        let n: usize = shape.iter().product();
        let start = payload.len();
        for _ in 0..n {
            payload.extend_from_slice(&0x3C23u16.to_le_bytes());
        }
        let end = payload.len();
        header.insert(
            name.to_string(),
            json!({
                "dtype": "BF16",
                "shape": shape,
                "data_offsets": [start, end]
            }),
        );
    }

    let header_bytes = serde_json::to_string(&header).unwrap().into_bytes();
    let mut safetensors_bytes = Vec::with_capacity(8 + header_bytes.len() + payload.len());
    safetensors_bytes.extend_from_slice(&(header_bytes.len() as u64).to_le_bytes());
    safetensors_bytes.extend_from_slice(&header_bytes);
    safetensors_bytes.extend_from_slice(&payload);

    let weights = VaeWeights::from_bytes(&safetensors_bytes).unwrap();
    let encoder = AutoencoderKLQwenImage21Encoder::from_weights(&weights).unwrap();
    let decoder = AutoencoderKLQwenImage21Decoder::from_weights(&weights).unwrap();

    (encoder, decoder)
}

#[test]
fn test_calculate_dimensions_aspect_ratio_and_multiples_of_32() {
    let (w1, h1) = calculate_dimensions(1024 * 1024, 1.0);
    assert_eq!(w1, 1024);
    assert_eq!(h1, 1024);
    assert_eq!(w1 % 32, 0);
    assert_eq!(h1 % 32, 0);

    let (w2, h2) = calculate_dimensions(832 * 1216, f64::from(1216) / f64::from(832));
    assert_eq!(w2, 1216);
    assert_eq!(h2, 832);
    assert_eq!(w2 % 32, 0);
    assert_eq!(h2 % 32, 0);

    // Extreme aspect ratio: Python `calculate_dimensions` clamps NOTHING —
    // ratio 100 at area 1024² gives width sqrt(1048576*100) = 10240 exactly
    // (→ 320*32) and height 102.4 → round(3.2) = 3 → 96, unclamped.
    let (w3, h3) = calculate_dimensions(1024 * 1024, 100.0);
    assert_eq!(w3, 10240);
    assert_eq!(h3, 96);
    assert_eq!(w3 % 32, 0);
    assert_eq!(h3 % 32, 0);

    // Ties-to-even rounding (Python `round()` parity): ratio 2809/4096 =
    // (53/64)² puts width at exactly 848.0, so width/32 = 26.5 and
    // round-half-to-even picks 26 → 832 (half-away-from-zero would give
    // 27 → 864). Height follows: 848/(53/64)² = 1236.5 → 39 → 1248.
    let (w4, h4) = calculate_dimensions(1024 * 1024, 2809.0 / 4096.0);
    assert_eq!(w4, 832);
    assert_eq!(h4, 1248);
}

#[test]
fn test_resize_lanczos_rgb_constant_and_identity() {
    // A constant image stays constant through the resize (LANCZOS preserves
    // constants), at an upscale (2x) with exact-length output. The constant
    // is chosen u8-exact (k/127.5 - 1) because the resize runs in the u8
    // domain like PIL: 0.25 itself is not representable and would quantize.
    let constant = 191.0f32 / 127.5 - 1.0;
    let input = vec![constant; 3 * 4 * 4];
    let resized = resize_lanczos_rgb(&input, 4, 4, 8, 8).expect("valid dims must resize");
    assert_eq!(resized.len(), 3 * 8 * 8);
    for &v in &resized {
        assert!(
            (v - constant).abs() < 1e-2,
            "constant must survive, got {v}"
        );
    }

    // Same-size resize is the exact identity (early return, no quantization).
    let values: Vec<f32> = (0..3 * 16 * 16)
        .map(|i| (i % 255) as f32 / 127.5 - 1.0)
        .collect();
    let same = resize_lanczos_rgb(&values, 16, 16, 16, 16).expect("valid dims must resize");
    assert_eq!(same, values);
}

#[test]
fn test_edit_config_rejects_zero_output_resolution() {
    // Defense-in-depth pin: config-parse whitelists runtime.output_resolution,
    // but EditConfig is hand-fillable — 0 would square to a zero ref-resize
    // area and must fail loud at validate(), not synthesize empty geometry.
    let config = EditConfig {
        output_resolution: 0,
        ..Default::default()
    };
    match config.validate() {
        Err(PipelineError::InvalidRefImages(msg)) => {
            assert!(msg.contains("output_resolution must be > 0"), "{msg}");
        }
        other => panic!("expected InvalidRefImages, got {other:?}"),
    }
}

#[test]
fn test_reference_image_bounds_validation_1_to_10() {
    let (encoder, decoder) = create_dummy_vae();
    let config = EditConfig {
        height: 256,
        width: 256,
        // Ref geometry pinned to the output area so the synthetic per-ref
        // VAE encodes below stay 256x256 (the default 1024 would 16x them).
        output_resolution: 256,
        steps: 1,
        seed: 42,
        ..Default::default()
    };
    let mut pipeline = EditPipeline::new(config, encoder, decoder);
    let cancel = CancelToken::new();

    // 0 images -> rejected
    let res0 = pipeline.generate_edit(
        "test",
        None,
        &[],
        &cancel,
        |_p, _r, _n| unreachable!(),
        |_s, _l, _r, _e, _ne| unreachable!(),
    );
    match res0 {
        Err(PipelineError::InvalidRefImages(msg)) => {
            assert!(msg.contains("0 outside allowed range 1..=10"));
        }
        other => panic!("expected InvalidRefImages, got {other:?}"),
    }

    // 11 images -> rejected
    let mut refs11 = Vec::new();
    for i in 0..11 {
        refs11.push(ReferenceImage {
            sha256: format!("sha_{i}"),
            width: 32,
            height: 32,
            pixels: vec![0.5f32; 3 * 32 * 32],
        });
    }
    let res11 = pipeline.generate_edit(
        "test",
        None,
        &refs11,
        &cancel,
        |_p, _r, _n| unreachable!(),
        |_s, _l, _r, _e, _ne| unreachable!(),
    );
    match res11 {
        Err(PipelineError::InvalidRefImages(msg)) => {
            assert!(msg.contains("11 outside allowed range 1..=10"));
        }
        other => panic!("expected InvalidRefImages, got {other:?}"),
    }
}

#[test]
fn test_multi_ref_deterministic_sha_and_cache_ordering() {
    let sha_a = "aaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaa";
    let sha_b = "bbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbb";

    let combined_ab = combined_ref_sha(&[sha_a, sha_b]);
    let combined_ba = combined_ref_sha(&[sha_b, sha_a]);
    let combined_ab_again = combined_ref_sha(&[sha_a, sha_b]);

    assert_eq!(combined_ab, combined_ab_again);
    assert_ne!(combined_ab, combined_ba);

    let key_ab = compute_cache_key("a girl with cat", 832, &[sha_a, sha_b], false);
    let key_ba = compute_cache_key("a girl with cat", 832, &[sha_b, sha_a], false);
    assert_ne!(key_ab, key_ba);

    let mut cache = EmbedCache::new(4);
    let dummy_embed = EncoderOutput::new(
        vec![0.1f32; 10 * 32],
        vec![true; 10],
        vec![false; 10],
        1,
        10,
        32,
    )
    .unwrap();
    cache.insert(key_ab.clone(), dummy_embed);

    assert!(cache.contains_key(&key_ab));
    assert!(!cache.contains_key(&key_ba));
}

#[test]
fn test_cfg_validation() {
    let (encoder, decoder) = create_dummy_vae();
    let config = EditConfig {
        height: 256,
        width: 256,
        // Ref geometry pinned to the output area so the synthetic per-ref
        // VAE encodes below stay 256x256 (the default 1024 would 16x them).
        output_resolution: 256,
        steps: 1,
        seed: 42,
        true_cfg_scale: 2.0, // > 1.0 requires negative prompt
        ..Default::default()
    };
    let mut pipeline = EditPipeline::new(config, encoder, decoder);
    let cancel = CancelToken::new();

    let dummy_ref = ReferenceImage {
        sha256: "ref1".to_string(),
        width: 32,
        height: 32,
        pixels: vec![0.5f32; 3 * 32 * 32],
    };

    let res = pipeline.generate_edit(
        "test",
        None, // missing negative prompt!
        &[dummy_ref],
        &cancel,
        |_p, _r, _n| unreachable!(),
        |_s, _l, _r, _e, _ne| unreachable!(),
    );
    match res {
        Err(PipelineError::InvalidCfg) => {}
        other => panic!("expected InvalidCfg, got {other:?}"),
    }
}

#[test]
fn test_generate_edit_threads_negative_embeds_when_cfg() {
    let (encoder, decoder) = create_dummy_vae();
    let config = EditConfig {
        height: 256,
        width: 256,
        // Ref geometry pinned to the output area so the synthetic per-ref
        // VAE encodes below stay 256x256 (the default 1024 would 16x them).
        output_resolution: 256,
        steps: 1,
        seed: 42,
        true_cfg_scale: 2.0,
        ..Default::default()
    };
    let mut pipeline = EditPipeline::new(config, encoder, decoder);
    let cancel = CancelToken::new();

    let ref_img = ReferenceImage {
        sha256: "ref_cfg".to_string(),
        width: 32,
        height: 32,
        pixels: vec![0.5f32; 3 * 32 * 32],
    };

    let mut neg_embed_seen = false;
    let mut neg_embed_fn_calls = 0;
    let output = pipeline
        .generate_edit(
            "portrait",
            Some("blurry, low quality"),
            &[ref_img],
            &cancel,
            |_prompt, _refs, is_negative| {
                if is_negative {
                    neg_embed_fn_calls += 1;
                }
                EncoderOutput::new(
                    vec![0.1f32; 16 * 64],
                    vec![true; 16],
                    vec![false; 16],
                    1,
                    16,
                    64,
                )
                .map_err(PipelineError::EncoderError)
            },
            |_step, target_latents, _refs, _pos, neg_embeds| {
                if neg_embeds.is_some() {
                    neg_embed_seen = true;
                }
                Ok(vec![0.0f32; target_latents.len()])
            },
        )
        .unwrap();

    assert_eq!(
        neg_embed_fn_calls, 1,
        "the negative prompt must be embedded"
    );
    assert!(neg_embed_seen, "dit_step_fn must receive Some(neg_embeds)");
    assert_eq!(output.rgb.len(), 3 * 256 * 256);
}

#[test]
fn test_edit_pipeline_end_to_end_synthetic() {
    let (encoder, decoder) = create_dummy_vae();
    let config = EditConfig {
        height: 256,
        width: 256,
        // Ref geometry pinned to the output area so the synthetic per-ref
        // VAE encodes below stay 256x256 (the default 1024 would 16x them).
        output_resolution: 256,
        steps: 2,
        seed: 12345,
        preview_every: 1,
        ..Default::default()
    };
    let mut pipeline = EditPipeline::new(config, encoder, decoder);
    let cancel = CancelToken::new();

    let ref1 =
        ReferenceImage::from_rgb_interleaved_u8("sha_ref_1", &vec![128u8; 3 * 32 * 32], 32, 32)
            .unwrap();
    let ref2 =
        ReferenceImage::from_rgb_interleaved_u8("sha_ref_2", &vec![200u8; 3 * 32 * 32], 32, 32)
            .unwrap();

    let mut dit_steps_called = 0;
    let mut ref_latents_received = false;

    let output = pipeline
        .generate_edit(
            "portrait with reference styling",
            None,
            &[ref1, ref2],
            &cancel,
            |_prompt, refs, _is_neg| {
                assert_eq!(refs.len(), 2);
                // Return dummy prompt embeddings
                EncoderOutput::new(
                    vec![0.1f32; 16 * 64],
                    vec![true; 16],
                    vec![false; 16],
                    1,
                    16,
                    64,
                )
                .map_err(PipelineError::EncoderError)
            },
            |_step, target_latents, ref_latents, _pos_embeds, _neg_embeds| {
                dit_steps_called += 1;
                if let Some(refs) = ref_latents {
                    ref_latents_received = true;
                    // Both images are scaled according to target area (256x256), yielding 16x16 = 256 latents each.
                    // Total ref latents: 2 * 256 * 64 = 32768 elements.
                    assert_eq!(refs.len(), 2 * 16 * 16 * 64);
                }
                // Return zero velocity prediction matching target latents shape
                Ok(vec![0.0f32; target_latents.len()])
            },
        )
        .unwrap();

    assert_eq!(dit_steps_called, 2);
    assert!(ref_latents_received);
    assert_eq!(output.width, 256);
    assert_eq!(output.height, 256);
    assert_eq!(output.rgb.len(), 3 * 256 * 256);
    assert!(!output.previews.is_empty());
}

#[test]
fn test_edit_pipeline_cooperative_cancellation() {
    let (encoder, decoder) = create_dummy_vae();
    let config = EditConfig {
        height: 256,
        width: 256,
        // Ref geometry pinned to the output area so the synthetic per-ref
        // VAE encodes below stay 256x256 (the default 1024 would 16x them).
        output_resolution: 256,
        steps: 10,
        seed: 42,
        ..Default::default()
    };
    let mut pipeline = EditPipeline::new(config, encoder, decoder);
    let cancel = CancelToken::new();

    let ref_img = ReferenceImage {
        sha256: "ref_sha".to_string(),
        width: 32,
        height: 32,
        pixels: vec![0.5f32; 3 * 32 * 32],
    };

    let mut step_count = 0;
    let res = pipeline.generate_edit(
        "test cancellation",
        None,
        &[ref_img],
        &cancel,
        |_p, _r, _n| {
            EncoderOutput::new(
                vec![0.1f32; 8 * 64],
                vec![true; 8],
                vec![false; 8],
                1,
                8,
                64,
            )
            .map_err(PipelineError::EncoderError)
        },
        |_step, latents, _refs, _pos, _neg| {
            step_count += 1;
            if step_count == 2 {
                cancel.cancel();
            }
            Ok(vec![0.0f32; latents.len()])
        },
    );

    match res {
        Err(PipelineError::Cancelled) => {}
        other => panic!("expected PipelineError::Cancelled, got {other:?}"),
    }
    assert_eq!(step_count, 2);
}

#[test]
fn test_edit_pipeline_progress_callback_events() {
    type ProgressLog = Vec<(usize, usize, Option<usize>)>;
    let (encoder, decoder) = create_dummy_vae();
    let config = EditConfig {
        height: 256,
        width: 256,
        // Ref geometry pinned to the output area so the synthetic per-ref
        // VAE encodes below stay 256x256 (the default 1024 would 16x them).
        output_resolution: 256,
        steps: 2,
        seed: 9,
        preview_every: 1,
        ..Default::default()
    };
    let events: Arc<Mutex<ProgressLog>> = Arc::default();
    let sink = Arc::clone(&events);
    let mut pipeline = EditPipeline::new(config, encoder, decoder).with_progress_cb(Arc::new(
        move |step, total, frame| {
            sink.lock()
                .expect("progress sink")
                .push((step, total, frame.map(<[u8]>::len)));
        },
    ));
    let cancel = CancelToken::new();

    let ref_img = ReferenceImage {
        sha256: "progress_cb".to_string(),
        width: 32,
        height: 32,
        pixels: vec![0.4f32; 3 * 32 * 32],
    };

    let output = pipeline
        .generate_edit(
            "progress callbacks",
            None,
            &[ref_img],
            &cancel,
            |_p, _r, _n| {
                EncoderOutput::new(
                    vec![0.1f32; 8 * 64],
                    vec![true; 8],
                    vec![false; 8],
                    1,
                    8,
                    64,
                )
                .map_err(PipelineError::EncoderError)
            },
            |_step, target_latents, _refs, _pos, _neg| Ok(vec![0.0f32; target_latents.len()]),
        )
        .unwrap();

    // One (step, total, None) call per step at velocity-evaluation start, plus
    // one (step, total, Some(len)) call per preview frame. Preview frames are
    // the fast PCA projection at 1/4 resolution (never a VAE decode): at
    // 256x256 output each preview is a 16x16-latent (64x64 px) projection.
    let expected_rgb_len = 3 * 64 * 64;
    let got = events.lock().expect("progress sink").clone();
    assert_eq!(
        got,
        vec![
            (0, 2, None),
            (0, 2, Some(expected_rgb_len)),
            (1, 2, None),
            (1, 2, Some(expected_rgb_len)),
        ]
    );
    assert_eq!(output.previews.len(), 2);
    assert!(pipeline.progress_cb().is_some());
}

#[test]
fn test_multimodal_edit_with_lm_model() {
    let (encoder, decoder) = create_dummy_vae();
    let config = EditConfig {
        height: 256,
        width: 256,
        // Ref geometry pinned to the output area so the synthetic per-ref
        // VAE encodes below stay 256x256 (the default 1024 would 16x them).
        output_resolution: 256,
        steps: 1,
        seed: 777,
        ..Default::default()
    };
    let mut pipeline = EditPipeline::new(config, encoder, decoder);
    let cancel = CancelToken::new();

    let hidden_dim = 32;
    let vocab_size = 200000;
    let num_layers = 2;
    let num_heads = 4;
    let num_kv_heads = 2;
    let head_dim = 8;
    let eps = 1e-6;

    let table = vec![0.1f32; vocab_size * hidden_dim];
    let embedding = EmbeddingSource::InMemory {
        table,
        vocab_size,
        hidden_dim,
    };

    let mut blocks = Vec::with_capacity(num_layers);
    for i in 0..num_layers {
        blocks.push(Qwen3VlLmBlock {
            block_idx: i,
            attn_norm_weight: vec![1.0; hidden_dim],
            attn_q_weight: vec![0.01; hidden_dim * hidden_dim],
            attn_k_weight: vec![0.01; (num_kv_heads * head_dim) * hidden_dim],
            attn_v_weight: vec![0.01; (num_kv_heads * head_dim) * hidden_dim],
            attn_out_weight: vec![0.01; hidden_dim * hidden_dim],
            attn_q_norm_weight: None,
            attn_k_norm_weight: None,
            ffn_norm_weight: vec![1.0; hidden_dim],
            ffn_gate_weight: vec![0.01; (hidden_dim * 2) * hidden_dim],
            ffn_up_weight: vec![0.01; (hidden_dim * 2) * hidden_dim],
            ffn_down_weight: vec![0.01; hidden_dim * (hidden_dim * 2)],
            hidden_dim,
            num_heads,
            num_kv_heads,
            head_dim,
            intermediate_dim: hidden_dim * 2,
            eps,
        });
    }

    let lm_model = Qwen3VlLmModel::new_in_memory(
        embedding,
        blocks,
        hidden_dim,
        num_heads,
        num_kv_heads,
        head_dim,
        eps,
        RopeConfig::for_head_dim(head_dim, 5000000.0),
    );

    let ref_img = ReferenceImage {
        sha256: "ref_multimodal".to_string(),
        width: 32,
        height: 32,
        pixels: vec![0.2f32; 3 * 32 * 32],
    };

    let tokens = vec![101, 102, 103];
    let output = pipeline
        .generate_multimodal_edit(
            "portrait",
            &tokens,
            None,
            None,
            &[ref_img],
            &lm_model,
            None, // text-only multimodal fallback
            &cancel,
            |_step, target_latents, _refs, _pos, _neg| Ok(vec![0.0f32; target_latents.len()]),
        )
        .unwrap();

    assert_eq!(output.width, 256);
    assert_eq!(output.height, 256);
    assert_eq!(output.rgb.len(), 3 * 256 * 256);
}
