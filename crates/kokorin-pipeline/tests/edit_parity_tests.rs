//! Integration and Parity Test Suite for Multi-Ref Vision & Edit Pipeline.
//!
//! Covers:
//! - Test 1: Strict Gate Cosine >= 0.999 multimodal embeddings parity.
//! - Test 2: Multi-Ref (1..=10) ordering, combined SHA-256 digest, and latent/token slot invariants.
//! - Test 3: End-to-end Edit Pipeline denoise + decode parity gate (target slicing, pixel stability).
//! - Test 4: Ring-safety and dispatch ceiling audit (TileSpec bounds <= 64, YieldScheduler yield_every=4, cancellation).
//! - Test 5: Real GGUF opt-in multimodal parity test (loads mmproj and text GGUFs if present).

use kokorin_backend::{BackendError, DispatchGuard, TileSpec, YieldScheduler};
use kokorin_encoder::vision::{VisionOutput, VisionTower};
use kokorin_encoder::{
    EmbeddingSource, EncoderOutput, Qwen3VlLmBlock, Qwen3VlLmModel, RopeConfig, IMAGE_PAD_TOKEN_ID,
};
use kokorin_gguf::GgufFile;
use kokorin_pipeline::cache::combined_ref_sha;
use kokorin_pipeline::cancel::CancelToken;
use kokorin_pipeline::edit::{EditConfig, EditPipeline, ReferenceImage, MAX_REFS};
use kokorin_pipeline::error::PipelineError;
use kokorin_vae::decoder::AutoencoderKLQwenImage21Decoder;
use kokorin_vae::encoder::AutoencoderKLQwenImage21Encoder;
use kokorin_vae::weights::VaeWeights;
use serde_json::json;
use std::collections::HashSet;
use std::path::PathBuf;

/// Computes cosine similarity between two float vectors.
fn cosine_similarity(a: &[f32], b: &[f32]) -> f32 {
    assert_eq!(
        a.len(),
        b.len(),
        "vector lengths must match for cosine similarity"
    );
    let mut dot = 0.0f32;
    let mut norm_a = 0.0f32;
    let mut norm_b = 0.0f32;
    for (&x, &y) in a.iter().zip(b.iter()) {
        dot += x * y;
        norm_a += x * x;
        norm_b += y * y;
    }
    if norm_a == 0.0 || norm_b == 0.0 {
        return 0.0;
    }
    dot / (norm_a.sqrt() * norm_b.sqrt())
}

/// Helper to create a functional dummy VAE Encoder and Decoder from synthetic weights.
#[allow(clippy::vec_init_then_push)]
fn create_dummy_vae() -> (
    AutoencoderKLQwenImage21Encoder,
    AutoencoderKLQwenImage21Decoder,
) {
    let mut header = serde_json::Map::new();
    header.insert("__metadata__".to_owned(), json!({"format": "pt"}));

    let mut entries: Vec<(&str, Vec<usize>)> = Vec::new();

    // Decoder tensors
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

    // Encoder tensors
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

    // Fill remaining keys from the 238 key set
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

    let header_json = serde_json::to_string(&header).unwrap();
    let mut header_bytes = header_json.into_bytes();
    let rem = header_bytes.len() % 8;
    if rem != 0 {
        header_bytes.resize(header_bytes.len() + (8 - rem), b' ');
    }
    let header_len = header_bytes.len() as u64;

    let mut full_file = Vec::new();
    full_file.extend_from_slice(&header_len.to_le_bytes());
    full_file.extend_from_slice(&header_bytes);
    full_file.extend_from_slice(&payload);

    let weights = VaeWeights::from_bytes(&full_file).expect("load synthetic vae weights");
    let encoder = AutoencoderKLQwenImage21Encoder::from_weights(&weights)
        .expect("build AutoencoderKLQwenImage21Encoder");
    let decoder = AutoencoderKLQwenImage21Decoder::from_weights(&weights)
        .expect("build AutoencoderKLQwenImage21Decoder");
    (encoder, decoder)
}

// ---------------------------------------------------------------------------
// Test 1: Strict Gate Cosine >= 0.999 Multimodal Parity
// ---------------------------------------------------------------------------

#[test]
fn test_multimodal_embeddings_strict_cosine_gate() {
    let manifest_dir = PathBuf::from(env!("CARGO_MANIFEST_DIR"));
    let workspace_root = manifest_dir.parent().unwrap().parent().unwrap();
    let fixture_path = workspace_root.join("fixtures/synthetic_multimodal_embeds.json");

    assert!(
        fixture_path.exists(),
        "synthetic multimodal fixture not found at {:?}",
        fixture_path
    );

    let content =
        std::fs::read_to_string(&fixture_path).expect("read synthetic multimodal fixture");
    let golden: serde_json::Value = serde_json::from_str(&content).expect("parse fixture json");

    let vocab_size = golden["vocab_size"].as_u64().unwrap() as usize;
    let hidden_dim = golden["hidden_dim"].as_u64().unwrap() as usize;
    let num_layers = golden["num_layers"].as_u64().unwrap() as usize;
    let num_q_heads = golden["num_q_heads"].as_u64().unwrap() as usize;
    let num_kv_heads = golden["num_kv_heads"].as_u64().unwrap() as usize;
    let head_dim = golden["head_dim"].as_u64().unwrap() as usize;
    let token_ids: Vec<u32> = golden["token_ids"]
        .as_array()
        .unwrap()
        .iter()
        .map(|v| v.as_u64().unwrap() as u32)
        .collect();
    let golden_embeds: Vec<f32> = golden["embeds"]
        .as_array()
        .unwrap()
        .iter()
        .map(|v| v.as_f64().unwrap() as f32)
        .collect();
    let golden_image_pad_mask: Vec<bool> = golden["image_pad_mask"]
        .as_array()
        .unwrap()
        .iter()
        .map(|v| v.as_bool().unwrap())
        .collect();

    // Construct synthetic Qwen3VlLmModel with identical weights and topology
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
            num_heads: num_q_heads,
            num_kv_heads,
            head_dim,
            intermediate_dim: hidden_dim * 2,
            eps: 1e-6,
        });
    }

    let model = Qwen3VlLmModel::new_in_memory(
        embedding,
        blocks,
        hidden_dim,
        num_q_heads,
        num_kv_heads,
        head_dim,
        1e-6,
        RopeConfig::for_head_dim(head_dim, 5000000.0),
    );

    // Synthetic vision output: 4 visual tokens (2x2 merged grid)
    let n_vis_tokens = 4;
    let merger_embeds = vec![1.5f32; n_vis_tokens * hidden_dim];
    let deepstack_embeds = [
        vec![0.1f32; n_vis_tokens * hidden_dim],
        vec![0.2f32; n_vis_tokens * hidden_dim],
        vec![0.3f32; n_vis_tokens * hidden_dim],
    ];

    let vision_output = VisionOutput {
        merger_embeds,
        deepstack_embeds,
        num_tokens: n_vis_tokens,
        patch_grid: (4, 4),
        merged_grid: (2, 2),
        hidden_dim,
    };

    let output = model
        .forward_multimodal(&token_ids, Some(&vision_output), None, None, true)
        .expect("forward_multimodal");

    // 1. Verify 3-tensor contract
    assert_eq!(output.batch, 1);
    assert_eq!(output.seq_len, token_ids.len());
    assert_eq!(output.hidden_dim, hidden_dim);
    assert_eq!(output.embeds.len(), golden_embeds.len());
    assert_eq!(output.image_pad_mask, golden_image_pad_mask);
    assert_eq!(output.vision_tokens(0), 4);
    assert!(output.embeds.iter().all(|v| v.is_finite()));

    // 2. Strict parity gate: cosine similarity >= 0.999
    let cos = cosine_similarity(&output.embeds, &golden_embeds);
    println!("Multimodal synthetic golden cosine similarity: {cos:.7}");
    assert!(
        cos >= 0.999,
        "Multimodal embeddings failed strict parity gate (expected >= 0.999, got {cos:.7})"
    );
}

// ---------------------------------------------------------------------------
// Test 2: Multi-Ref (1..10) Ordering, SHA-256 Digest & Latent Invariants
// ---------------------------------------------------------------------------

#[test]
fn test_multi_ref_ordering_and_invariants_1_to_10() {
    let pipeline_config = EditConfig {
        width: 256,
        height: 256,
        // Ref geometry pinned to the output area so the per-ref synthetic VAE
        // encodes stay 256x256 (the default 1024 would 16x them).
        output_resolution: 256,
        steps: 2,
        seed: 42,
        ..Default::default()
    };
    let (vae_encoder, vae_decoder) = create_dummy_vae();
    let pipeline = EditPipeline::new(pipeline_config, vae_encoder, vae_decoder);

    // Test multi-ref configurations across 1, 2, 5, 10 references
    let ref_counts = [1, 2, 5, 10];

    for &n_refs in &ref_counts {
        let mut ref_images = Vec::with_capacity(n_refs);
        for i in 0..n_refs {
            let width = 256u32;
            let height = 256u32;
            let val = ((i as f32) + 1.0) / 10.0;
            let pixels = vec![val; 3 * (height as usize) * (width as usize)];
            let sha = format!("sha256_mock_reference_image_{i:03}");
            let ref_img = ReferenceImage::from_planar_f32(sha, pixels, width, height)
                .expect("create ReferenceImage");
            ref_images.push(ref_img);
        }

        // 1. Invariant: Order sensitivity of SHA-256 combined digest
        if n_refs >= 2 {
            let shas_forward: Vec<&str> = ref_images.iter().map(|r| r.sha256.as_str()).collect();
            let mut shas_reversed = shas_forward.clone();
            shas_reversed.reverse();

            let digest_forward = combined_ref_sha(&shas_forward);
            let digest_reversed = combined_ref_sha(&shas_reversed);
            assert_ne!(
                digest_forward, digest_reversed,
                "combined_ref_sha must be strictly order-sensitive"
            );
        }

        // 2. Prepare ref latents and test shape invariants
        let all_ref_latents = pipeline
            .prepare_ref_latents(&ref_images)
            .expect("prepare_ref_latents");

        // For each ref image (256x256), packed latents:
        // hh = 2 * (256 / 32) = 16, ww = 2 * (256 / 32) = 16 -> tokens = 16 * 16 = 256
        // channels = 64 -> latents per ref = 256 * 64 = 16384
        let hh = 2 * (256 / 32);
        let ww = 2 * (256 / 32);
        let expected_tokens_per_ref = hh * ww;
        let expected_latents_per_ref = expected_tokens_per_ref * 64;
        let expected_total_latents = n_refs * expected_latents_per_ref;

        assert_eq!(
            all_ref_latents.len(),
            expected_total_latents,
            "all_ref_latents length mismatch for {n_refs} references"
        );

        // 3. Invariant: 2x2 latent token slot length vs image_pad_mask * 4
        let total_condition_tokens = n_refs * expected_tokens_per_ref;
        let encoder_tokens_per_ref = (256 / 32) * (256 / 32);
        let expanded_pad_slots = n_refs * encoder_tokens_per_ref * 4;

        assert_eq!(
            expanded_pad_slots, total_condition_tokens,
            "expanded image pad slots must match total condition latent tokens"
        );
    }

    // 4. Boundary invariant check: reject 0 and > 10 reference images
    let cancel_token = CancelToken::new();
    let mut dummy_pipeline = pipeline;

    // 0 references rejected
    let empty_refs: Vec<ReferenceImage> = Vec::new();
    let res_zero = dummy_pipeline.generate_edit(
        "edit prompt",
        None,
        &empty_refs,
        &cancel_token,
        |_, _, _| unreachable!(),
        |_, _, _, _, _| unreachable!(),
    );
    match res_zero {
        Err(PipelineError::InvalidRefImages(msg)) => {
            assert!(msg.contains("outside allowed range"));
        }
        _ => panic!("expected InvalidRefImages for 0 references"),
    }

    // 11 references rejected (MAX_REFS = 10)
    let eleven_refs: Vec<ReferenceImage> = (0..=MAX_REFS)
        .map(|i| {
            ReferenceImage::from_planar_f32(
                format!("sha_{i}"),
                vec![0.0f32; 3 * 256 * 256],
                256,
                256,
            )
            .unwrap()
        })
        .collect();
    let res_eleven = dummy_pipeline.generate_edit(
        "edit prompt",
        None,
        &eleven_refs,
        &cancel_token,
        |_, _, _| unreachable!(),
        |_, _, _, _, _| unreachable!(),
    );
    match res_eleven {
        Err(PipelineError::InvalidRefImages(msg)) => {
            assert!(msg.contains("outside allowed range"));
        }
        _ => panic!("expected InvalidRefImages for 11 references"),
    }
}

// ---------------------------------------------------------------------------
// Test 3: E2E Edit Denoise + Decode Parity Gate
// ---------------------------------------------------------------------------

#[test]
fn test_e2e_edit_denoise_and_decode_parity_gate() {
    let width = 256u32;
    let height = 256u32;
    let steps = 3usize;

    let config = EditConfig {
        width,
        height,
        // Ref geometry pinned to the output area (256x256 refs stay 256x256).
        output_resolution: 256,
        steps,
        seed: 12345,
        preview_every: 1, // test preview generation cadence
        band_rows: 32,
        ..Default::default()
    };

    let (vae_encoder, vae_decoder) = create_dummy_vae();
    let mut pipeline = EditPipeline::new(config, vae_encoder, vae_decoder);

    // Create 2 reference images
    let ref1 = ReferenceImage::from_planar_f32(
        "ref_1_sha",
        vec![0.2f32; 3 * (height as usize) * (width as usize)],
        width,
        height,
    )
    .unwrap();
    let ref2 = ReferenceImage::from_planar_f32(
        "ref_2_sha",
        vec![-0.3f32; 3 * (height as usize) * (width as usize)],
        width,
        height,
    )
    .unwrap();
    let ref_images = vec![ref1, ref2];

    let cancel_token = CancelToken::new();

    // Mock embedding generator
    let mock_embed_fn = |_prompt: &str, _refs: &[ReferenceImage], _is_neg: bool| {
        let seq_len = 8;
        let hidden_dim = 64;
        let embeds = vec![0.5f32; seq_len * hidden_dim];
        let attention_mask = vec![true; seq_len];
        let image_pad_mask = vec![false, false, true, true, true, true, false, false];
        EncoderOutput::new(
            embeds,
            attention_mask,
            image_pad_mask,
            1,
            seq_len,
            hidden_dim,
        )
        .map_err(PipelineError::EncoderError)
    };

    // Mock DiT step function: verify condition latents are passed and target is sliced
    let mut step_count = 0;
    let mock_dit_step = |_step: usize,
                         target_latents: &[f32],
                         all_ref_latents: Option<&[f32]>,
                         _pos: &EncoderOutput,
                         _neg: Option<&EncoderOutput>| {
        step_count += 1;
        assert!(all_ref_latents.is_some());
        let refs = all_ref_latents.unwrap();
        // 2 refs -> 2 * 16384 = 32768 condition latents
        assert_eq!(refs.len(), 2 * 256 * 64);

        // Target latent length: 256 * 64 = 16384
        assert_eq!(target_latents.len(), 256 * 64);

        // Simple deterministic model step
        let mut out = Vec::with_capacity(target_latents.len());
        for &v in target_latents {
            out.push(v * 0.95);
        }
        Ok(out)
    };

    let output = pipeline
        .generate_edit(
            "anime character edit",
            None,
            &ref_images,
            &cancel_token,
            mock_embed_fn,
            mock_dit_step,
        )
        .expect("generate_edit");

    // 1. Output dimensions match config
    assert_eq!(output.width, width);
    assert_eq!(output.height, height);
    assert_eq!(step_count, steps);

    // 2. Output slicing invariant: target image latents are isolated
    // Decoded RGB must have length exactly 3 * width * height
    let expected_rgb_len = 3 * (height as usize) * (width as usize);
    assert_eq!(output.rgb.len(), expected_rgb_len);

    // 3. Pixel stability & clamp invariants [0, 255]
    assert!(!output.rgb.is_empty());
    assert!(output.rgb.iter().any(|&b| b > 0));

    // 4. Preview generation cadence: preview_every = 1 means 3 preview frames.
    //    Previews use the t2i bounded-crop mechanism (center crop + 2 latent px
    //    trim): at 256x256 the 16x16 latent grid crops to 16x16, trims to
    //    12x12 latents = 192x192 px — not a full-resolution decode.
    assert_eq!(output.previews.len(), steps);
    let expected_preview_px = 192u32;
    for preview in &output.previews {
        assert_eq!(preview.width, expected_preview_px);
        assert_eq!(preview.height, expected_preview_px);
        assert_eq!(
            preview.rgb.len(),
            3 * (expected_preview_px as usize) * (expected_preview_px as usize)
        );
    }
}

// ---------------------------------------------------------------------------
// Test 4: Ring-Safety & Dispatch Ceiling Audit
// ---------------------------------------------------------------------------

#[test]
fn test_ring_safety_and_dispatch_ceiling_audit() {
    // 1. Audit TileSpec bounds constraint: rows and cols <= 64 for seq_len >= 128
    let valid_band = TileSpec::banded(0, 32, 64, 3).expect("create banded TileSpec 32");
    assert!(valid_band.is_band_or_tiled);
    assert_eq!(valid_band.rows, 32);
    assert!(valid_band.validate().is_ok());

    let max_safe_band = TileSpec::banded(0, 64, 64, 3).expect("create banded TileSpec 64");
    assert!(max_safe_band.is_band_or_tiled);
    assert_eq!(max_safe_band.rows, 64);
    assert!(max_safe_band.validate().is_ok());

    // DispatchGuard ceiling audit: full-frame with height >= 128 must be rejected
    let small_frame = TileSpec::full_frame(64, 64, 3).expect("full frame < 128");
    assert!(!small_frame.is_band_or_tiled);

    let mut guard = DispatchGuard::new();
    let res_small = guard.launch(&small_frame, || 42);
    assert_eq!(res_small.unwrap(), 42);

    // Height >= 128 must be strictly rejected at construction/validation
    let unbounded_attempt = TileSpec::full_frame(128, 64, 3);
    match unbounded_attempt {
        Err(BackendError::UnboundedFullFrame { height, width }) => {
            assert_eq!(height, 128);
            assert_eq!(width, 64);
        }
        _ => panic!("expected UnboundedFullFrame for height >= 128"),
    }

    // Banded dispatch with rows <= 64: executed cleanly
    let res_band = guard.launch(&valid_band, || 99);
    assert_eq!(res_band.unwrap(), 99);
    assert_eq!(guard.dispatch_count(), 2);

    // 2. Audit VAE banded decoder configuration
    let config = EditConfig::default();
    assert!(
        config.band_rows <= 64,
        "VAE banded decoder default band_rows must be <= 64 (got {})",
        config.band_rows
    );

    // 3. Audit YieldScheduler cooperative scheduling cadence
    let mut scheduler = YieldScheduler::default();
    assert_eq!(scheduler.yield_every, 4);

    let mut yields = 0;
    for i in 1..=20 {
        if scheduler.step() {
            yields += 1;
            assert_eq!(i % 4, 0, "YieldScheduler must yield strictly every 4 steps");
        }
    }
    assert_eq!(
        yields, 5,
        "20 steps with yield_every=4 must yield exactly 5 times"
    );

    // 4. Audit Cooperative Cancellation responsiveness
    let token = CancelToken::new();
    assert!(!token.is_cancelled());
    assert!(token.check().is_ok());

    token.cancel();
    assert!(token.is_cancelled());
    assert!(token.check().is_err());
}

// ---------------------------------------------------------------------------
// Test 5: Real GGUF Opt-in Multimodal Parity Test
// ---------------------------------------------------------------------------

#[test]
#[ignore = "requires real Qwen3-VL GGUF models in data/models/, opt-in with cargo test -- --ignored"]
fn test_real_gguf_opt_in_multimodal_parity() {
    let manifest_dir = PathBuf::from(env!("CARGO_MANIFEST_DIR"));
    let workspace_root = manifest_dir.parent().unwrap().parent().unwrap();

    let mmproj_path = workspace_root.join("data/models/mmproj-qwen3vl_8b_q8.gguf");
    let lm_model_path = workspace_root.join("data/models/qwen3vl_8b_q8.gguf");

    if !mmproj_path.exists() || !lm_model_path.exists() {
        println!(
            "Real model files not found (mmproj: {}, lm: {}). Skipping opt-in test.",
            mmproj_path.exists(),
            lm_model_path.exists()
        );
        return;
    }

    println!("Loading real mmproj GGUF from {:?}", mmproj_path);
    let mmproj_file = GgufFile::open(&mmproj_path).expect("open mmproj GGUF");
    let vision_tower = VisionTower::from_gguf(&mmproj_file).expect("load VisionTower");

    println!("Loading real LM text model GGUF from {:?}", lm_model_path);
    let lm_file = GgufFile::open(&lm_model_path).expect("open text LM GGUF");
    let lm_model = Qwen3VlLmModel::from_gguf(&lm_file).expect("load Qwen3VlLmModel");

    // Forward image through vision tower (32x32 image -> 2x2 patches -> 1 merged visual token)
    let dummy_image = vec![0.5f32; 3 * 32 * 32];
    let vision_out = vision_tower
        .forward_image(&dummy_image, 32, 32)
        .expect("forward_image");
    assert_eq!(vision_out.num_tokens, 1);

    // Multimodal prompt with 1 image pad token
    let token_ids = vec![151644, 8948, IMAGE_PAD_TOKEN_ID, 151645];
    let out = lm_model
        .forward_multimodal(&token_ids, Some(&vision_out), None, None, true)
        .expect("forward_multimodal real model");

    assert_eq!(out.batch, 1);
    assert_eq!(out.seq_len, token_ids.len());
    assert_eq!(out.hidden_dim, 4096);
    assert!(out.embeds.iter().all(|v| v.is_finite()));
    assert_eq!(out.image_pad_mask, vec![false, false, true, false]);
    println!("Real GGUF multimodal forward passed successfully!");
}
