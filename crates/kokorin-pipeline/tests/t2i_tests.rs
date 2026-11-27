use kokorin_pipeline::{
    generate_normal_latents, CancelToken, PipelineError, T2IConfig, T2IPipeline,
    TextToImagePipeline,
};
use kokorin_vae::decoder::AutoencoderKLQwenImage21Decoder;
use kokorin_vae::weights::VaeWeights;
use serde_json::json;
use std::collections::HashSet;

/// Creates a fully connected, functional dummy VAE decoder with 16x upsampling and 64 in channels.
#[allow(clippy::vec_init_then_push)]
fn create_dummy_decoder() -> AutoencoderKLQwenImage21Decoder {
    let mut header = serde_json::Map::new();
    header.insert("__metadata__".to_owned(), json!({"format": "pt"}));

    let mut entries: Vec<(&str, Vec<usize>)> = Vec::new();

    // post_quant_conv: 64 -> 64
    entries.push(("post_quant_conv.weight", vec![64, 64, 1, 1]));
    entries.push(("post_quant_conv.bias", vec![64]));

    // conv_in: 64 -> 8
    entries.push(("decoder.conv_in.weight", vec![8, 64, 3, 3]));
    entries.push(("decoder.conv_in.bias", vec![8]));

    // mid_block
    entries.push(("decoder.mid_block.resnets.0.norm1.gamma", vec![8]));
    entries.push(("decoder.mid_block.resnets.0.conv1.weight", vec![8, 8, 3, 3]));
    entries.push(("decoder.mid_block.resnets.0.conv1.bias", vec![8]));
    entries.push(("decoder.mid_block.resnets.0.norm2.gamma", vec![8]));
    entries.push(("decoder.mid_block.resnets.0.conv2.weight", vec![8, 8, 3, 3]));
    entries.push(("decoder.mid_block.resnets.0.conv2.bias", vec![8]));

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

    entries.push(("decoder.mid_block.resnets.1.norm1.gamma", vec![8]));
    entries.push(("decoder.mid_block.resnets.1.conv1.weight", vec![8, 8, 3, 3]));
    entries.push(("decoder.mid_block.resnets.1.conv1.bias", vec![8]));
    entries.push(("decoder.mid_block.resnets.1.norm2.gamma", vec![8]));
    entries.push(("decoder.mid_block.resnets.1.conv2.weight", vec![8, 8, 3, 3]));
    entries.push(("decoder.mid_block.resnets.1.conv2.bias", vec![8]));

    // 5 up_blocks: blocks 0..4 have 2x upsamplers (total 16x spatial upsampling)
    for b in 0..5 {
        let (in_c, out_c) = match b {
            0 => (8, 8),
            1 => (8, 8),
            2 => (8, 4),
            3 => (4, 4),
            _ => (4, 4),
        };

        let p0 = format!("decoder.up_blocks.{b}.resnets.0");
        entries.push((
            Box::leak(format!("{p0}.norm1.gamma").into_boxed_str()),
            vec![in_c],
        ));
        entries.push((
            Box::leak(format!("{p0}.conv1.weight").into_boxed_str()),
            vec![out_c, in_c, 3, 3],
        ));
        entries.push((
            Box::leak(format!("{p0}.conv1.bias").into_boxed_str()),
            vec![out_c],
        ));
        entries.push((
            Box::leak(format!("{p0}.norm2.gamma").into_boxed_str()),
            vec![out_c],
        ));
        entries.push((
            Box::leak(format!("{p0}.conv2.weight").into_boxed_str()),
            vec![out_c, out_c, 3, 3],
        ));
        entries.push((
            Box::leak(format!("{p0}.conv2.bias").into_boxed_str()),
            vec![out_c],
        ));
        if in_c != out_c || b >= 2 {
            entries.push((
                Box::leak(format!("{p0}.conv_shortcut.weight").into_boxed_str()),
                vec![out_c, in_c, 1, 1],
            ));
            entries.push((
                Box::leak(format!("{p0}.conv_shortcut.bias").into_boxed_str()),
                vec![out_c],
            ));
        }

        for r in 1..=2 {
            let pr = format!("decoder.up_blocks.{b}.resnets.{r}");
            entries.push((
                Box::leak(format!("{pr}.norm1.gamma").into_boxed_str()),
                vec![out_c],
            ));
            entries.push((
                Box::leak(format!("{pr}.conv1.weight").into_boxed_str()),
                vec![out_c, out_c, 3, 3],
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

        // upsampler for blocks 0..4 (16x spatial expansion)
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

    entries.push(("decoder.norm_out.gamma", vec![4]));
    entries.push(("decoder.conv_out.weight", vec![3, 4, 3, 3]));
    entries.push(("decoder.conv_out.bias", vec![3]));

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
    AutoencoderKLQwenImage21Decoder::from_weights(&weights).unwrap()
}

#[test]
fn test_latent_rng_deterministic() {
    let latents1 = generate_normal_latents(1000, 42);
    let latents2 = generate_normal_latents(1000, 42);
    let latents3 = generate_normal_latents(1000, 999);

    // Exact parity for identical seeds
    assert_eq!(latents1, latents2);
    // Discrepancy for different seeds
    assert_ne!(latents1, latents3);

    // Statistical moments check
    let mean: f32 = latents1.iter().sum::<f32>() / latents1.len() as f32;
    let var: f32 = latents1.iter().map(|x| (x - mean).powi(2)).sum::<f32>() / latents1.len() as f32;

    assert!(mean.abs() < 0.15, "mean should be near 0, got {mean}");
    assert!((var - 1.0).abs() < 0.2, "var should be near 1, got {var}");
}

#[test]
fn test_t2i_config_validation() {
    let mut cfg = T2IConfig::default();
    assert!(cfg.validate().is_ok());

    // Non-multiple of 32
    cfg.width = 850;
    assert!(matches!(
        cfg.validate(),
        Err(PipelineError::InvalidResolution { .. })
    ));

    // Under minimum side 256
    cfg.width = 128;
    cfg.height = 256;
    assert!(matches!(
        cfg.validate(),
        Err(PipelineError::InvalidResolution { .. })
    ));

    // Over maximum side 2048
    cfg.width = 256;
    cfg.height = 2080;
    assert!(matches!(
        cfg.validate(),
        Err(PipelineError::InvalidResolution { .. })
    ));

    // 0 steps
    cfg.width = 512;
    cfg.height = 512;
    cfg.steps = 0;
    assert!(matches!(
        cfg.validate(),
        Err(PipelineError::InvalidSteps(0))
    ));
}

#[test]
fn test_full_t2i_generation() {
    let decoder = create_dummy_decoder();
    let config = T2IConfig {
        height: 256,
        width: 256,
        steps: 4,
        seed: 1234,
        preview_every: 0,
        band_rows: 32,
        true_cfg_scale: 1.0,
    };

    let mut pipeline = TextToImagePipeline::new(config, decoder);
    let cancel_token = CancelToken::new();

    let mut step_count = 0;
    let output = pipeline
        .generate(&cancel_token, |_step, latents| {
            step_count += 1;
            // Constant small velocity prediction
            Ok(vec![0.005f32; latents.len()])
        })
        .expect("pipeline generation should succeed");

    assert_eq!(step_count, 4);
    assert_eq!(output.width, 256);
    assert_eq!(output.height, 256);
    assert_eq!(output.rgb.len(), 256 * 256 * 3);
    assert!(output.previews.is_empty());

    // Output buffer contains valid interleaved RGB u8 data
    assert!(!output.rgb.is_empty());
    assert!(output.rgb.iter().any(|&p| p > 0));
}

#[test]
fn test_t2i_cooperative_cancellation_mid_loop() {
    let decoder = create_dummy_decoder();
    let config = T2IConfig {
        height: 256,
        width: 256,
        steps: 10,
        seed: 42,
        preview_every: 0,
        band_rows: 32,
        true_cfg_scale: 1.0,
    };

    let mut pipeline = TextToImagePipeline::new(config, decoder);
    let cancel_token = CancelToken::new();
    let token_clone = cancel_token.clone();

    let mut step_count = 0;
    let res = pipeline.generate(&cancel_token, |step, latents| {
        step_count += 1;
        if step == 2 {
            token_clone.cancel();
        }
        Ok(vec![0.001f32; latents.len()])
    });

    assert!(matches!(res, Err(PipelineError::Cancelled)));
    // Steps 0, 1, 2 executed; at step 3 start cooperative cancel interrupts
    assert_eq!(step_count, 3);
}

#[test]
fn test_t2i_pre_cancelled_token() {
    let decoder = create_dummy_decoder();
    let config = T2IConfig {
        height: 256,
        width: 256,
        steps: 5,
        seed: 42,
        preview_every: 0,
        band_rows: 32,
        true_cfg_scale: 1.0,
    };

    let mut pipeline = T2IPipeline::new(config, decoder);
    let cancel_token = CancelToken::new();
    cancel_token.cancel();

    let mut step_count = 0;
    let res = pipeline.generate(&cancel_token, |_step, latents| {
        step_count += 1;
        Ok(vec![0.001f32; latents.len()])
    });

    assert!(matches!(res, Err(PipelineError::Cancelled)));
    assert_eq!(step_count, 0);
}

#[test]
fn test_t2i_preview_generation_cadence() {
    let decoder = create_dummy_decoder();
    let config = T2IConfig {
        height: 256,
        width: 256,
        steps: 5,
        seed: 777,
        preview_every: 2, // Steps 1 (2nd), 3 (4th), 4 (final)
        band_rows: 32,
        true_cfg_scale: 1.0,
    };

    let mut pipeline = TextToImagePipeline::new(config, decoder);
    let cancel_token = CancelToken::new();

    let output = pipeline
        .generate(&cancel_token, |_step, latents| {
            Ok(vec![0.002f32; latents.len()])
        })
        .expect("pipeline generation with previews should succeed");

    assert_eq!(output.width, 256);
    assert_eq!(output.height, 256);
    assert_eq!(output.rgb.len(), 256 * 256 * 3);

    // Previews captured at cadence
    assert_eq!(output.previews.len(), 3);
    assert_eq!(output.previews[0].step, 1);
    assert_eq!(output.previews[1].step, 3);
    assert_eq!(output.previews[2].step, 4);

    for (i, preview) in output.previews.iter().enumerate() {
        assert!(preview.width > 0, "preview {i} width must be positive");
        assert!(preview.height > 0, "preview {i} height must be positive");
        let expected_bytes = (preview.width * preview.height * 3) as usize;
        assert_eq!(
            preview.rgb.len(),
            expected_bytes,
            "preview {i} rgb length mismatch"
        );
    }
}

#[test]
fn test_t2i_non_square_resolution() {
    let decoder = create_dummy_decoder();
    let config = T2IConfig {
        height: 256,
        width: 320,
        steps: 2,
        seed: 555,
        preview_every: 0,
        band_rows: 32,
        true_cfg_scale: 1.0,
    };

    let mut pipeline = TextToImagePipeline::new(config, decoder);
    let cancel_token = CancelToken::new();

    let output = pipeline
        .generate(&cancel_token, |_step, latents| {
            Ok(vec![0.001f32; latents.len()])
        })
        .expect("non-square generation should succeed");

    assert_eq!(output.width, 320);
    assert_eq!(output.height, 256);
    assert_eq!(output.rgb.len(), 320 * 256 * 3);
}

#[test]
fn test_t2i_cfg_requires_negative_prompt() {
    let decoder = create_dummy_decoder();
    let config = T2IConfig {
        height: 256,
        width: 256,
        steps: 2,
        seed: 42,
        preview_every: 0,
        band_rows: 32,
        true_cfg_scale: 2.0,
    };
    let mut pipeline = TextToImagePipeline::new(config, decoder);
    let cancel = CancelToken::new();

    let dummy_embed = kokorin_encoder::EncoderOutput::new(
        vec![0.1f32; 4 * 64],
        vec![true; 4],
        vec![false; 4],
        1,
        4,
        64,
    )
    .unwrap();

    // Missing negative prompt with CFG > 1.0 must fail loud
    let res = pipeline.generate_t2i(
        "positive",
        &cancel,
        |_p| Ok(dummy_embed.clone()),
        |_s, _l, _e| unreachable!(),
    );
    assert!(matches!(res, Err(PipelineError::InvalidCfg)));

    let res_guided = pipeline.generate_t2i_guided(
        "positive",
        None,
        &cancel,
        |_p, _n| Ok(dummy_embed.clone()),
        |_s, _l, _e, _ne| unreachable!(),
    );
    assert!(matches!(res_guided, Err(PipelineError::InvalidCfg)));

    // With negative prompt, guided generation succeeds
    let res_ok = pipeline.generate_t2i_guided(
        "positive",
        Some("negative"),
        &cancel,
        |_p, _n| Ok(dummy_embed.clone()),
        |_s, latents, _pos, neg| {
            assert!(neg.is_some());
            Ok(vec![0.001f32; latents.len()])
        },
    );
    assert!(res_ok.is_ok());
}
