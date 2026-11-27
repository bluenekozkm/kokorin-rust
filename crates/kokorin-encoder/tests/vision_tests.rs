use kokorin_encoder::vision::{
    expand_image_pad_mask_x4, gelu, gelu_tanh, layer_norm, linear_with_bias, spatial_unshuffle_2x2,
    PatchEmbed, PatchMerger, VisionBlock, VisionOutput, VisionTower,
};
use kokorin_encoder::{
    build_multimodal_items, get_rope_index, EmbeddingSource, EncoderOutput, MultimodalItem,
    Qwen3VlLmBlock, Qwen3VlLmModel, RopeConfig, IMAGE_PAD_TOKEN_ID,
};
use kokorin_gguf::GgufFile;
use std::path::PathBuf;

/// Synthetic single-image vision output with a tiny hidden dim.
fn synthetic_vision_output(merged_h: usize, merged_w: usize, fill: f32) -> VisionOutput {
    let tokens = merged_h * merged_w;
    VisionOutput {
        merger_embeds: vec![fill; tokens * 8],
        deepstack_embeds: [
            vec![fill + 1.0; tokens * 8],
            vec![fill + 2.0; tokens * 8],
            vec![fill + 3.0; tokens * 8],
        ],
        num_tokens: tokens,
        patch_grid: (merged_h * 2, merged_w * 2),
        merged_grid: (merged_h, merged_w),
        hidden_dim: 8,
    }
}

#[test]
fn test_combine_vision_outputs_multi_ref() {
    // Two references with different merged grids (8 + 4 tokens).
    let combined = VisionOutput::combine(&[
        synthetic_vision_output(4, 2, 0.0),
        synthetic_vision_output(2, 2, 1.0),
    ])
    .expect("combine two references");

    assert_eq!(combined.num_tokens, 12);
    assert_eq!(combined.merger_embeds.len(), 12 * 8);
    for layer in 0..3 {
        assert_eq!(combined.deepstack_embeds[layer].len(), 12 * 8);
    }
    assert_eq!(combined.hidden_dim, 8);
    // Grids keep the FIRST reference's values; per-image M-RoPE must come from
    // the caller's item list (one grid per reference).
    assert_eq!(combined.patch_grid, (8, 4));
    assert_eq!(combined.merged_grid, (4, 2));
    // Reference order is preserved in the concatenated rows.
    assert_eq!(combined.merger_embeds[0], 0.0);
    assert_eq!(combined.merger_embeds[8 * 8], 1.0);

    assert!(VisionOutput::combine(&[]).is_err());

    let mut mismatched = synthetic_vision_output(2, 2, 0.0);
    mismatched.hidden_dim = 16;
    assert!(VisionOutput::combine(&[synthetic_vision_output(2, 2, 0.0), mismatched]).is_err());
}

#[test]
fn test_build_multimodal_items_splits_pad_run_per_reference() {
    // Real prompts hold one contiguous pad run; the grids split it in order.
    let mut tokens = vec![101u32, 102];
    tokens.extend(std::iter::repeat_n(IMAGE_PAD_TOKEN_ID, 12));
    tokens.push(103);
    let items =
        build_multimodal_items(&tokens, IMAGE_PAD_TOKEN_ID, &[(4, 2), (2, 2)]).expect("items");
    assert_eq!(
        items,
        vec![
            MultimodalItem::Text { len: 2 },
            MultimodalItem::Image {
                grid_h: 4,
                grid_w: 2
            },
            MultimodalItem::Image {
                grid_h: 2,
                grid_w: 2
            },
            MultimodalItem::Text { len: 1 },
        ]
    );

    // Interleaved runs distribute the grids in order across the sequence.
    let mut interleaved = std::iter::repeat_n(IMAGE_PAD_TOKEN_ID, 4).collect::<Vec<_>>();
    interleaved.push(200);
    interleaved.extend(std::iter::repeat_n(IMAGE_PAD_TOKEN_ID, 8));
    let items2 =
        build_multimodal_items(&interleaved, IMAGE_PAD_TOKEN_ID, &[(2, 2), (4, 2)]).expect("items");
    assert_eq!(
        items2,
        vec![
            MultimodalItem::Image {
                grid_h: 2,
                grid_w: 2
            },
            MultimodalItem::Text { len: 1 },
            MultimodalItem::Image {
                grid_h: 4,
                grid_w: 2
            },
        ]
    );

    // Fail loud when the grids do not account for exactly every pad token.
    assert!(build_multimodal_items(&tokens, IMAGE_PAD_TOKEN_ID, &[(2, 2)]).is_err());
    // A grid larger than the remaining run fails loud even when totals match.
    assert!(build_multimodal_items(&interleaved, IMAGE_PAD_TOKEN_ID, &[(3, 4)]).is_err());

    // The items must cover the whole sequence for `get_rope_index`.
    let (temporal, height, width) = get_rope_index(&items);
    assert_eq!(temporal.len(), tokens.len());
    assert_eq!(height.len(), tokens.len());
    assert_eq!(width.len(), tokens.len());
}

#[test]
fn test_layer_norm_math() {
    let d = 4;
    let x = vec![1.0, 2.0, 3.0, 4.0];
    let weight = vec![1.0, 1.0, 1.0, 1.0];
    let bias = vec![0.0, 0.0, 0.0, 0.0];
    let eps = 1e-6;

    // mean = 2.5
    // var = (( -1.5)^2 + (-0.5)^2 + 0.5^2 + 1.5^2 ) / 4 = (2.25 + 0.25 + 0.25 + 2.25) / 4 = 1.25
    // std = sqrt(1.25 + 1e-6) ≈ 1.1180339887
    let norm = layer_norm(&x, &weight, &bias, eps).unwrap();
    assert_eq!(norm.len(), 4);

    let mean = 2.5f32;
    let std = (1.25f32 + eps).sqrt();
    for i in 0..d {
        let expected = (x[i] - mean) / std;
        assert!((norm[i] - expected).abs() < 1e-5);
    }

    // Affine test with non-trivial weight and bias
    let weight2 = vec![2.0, 0.5, -1.0, 3.0];
    let bias2 = vec![1.0, -2.0, 0.5, 0.0];
    let norm2 = layer_norm(&x, &weight2, &bias2, eps).unwrap();
    for i in 0..d {
        let expected = ((x[i] - mean) / std) * weight2[i] + bias2[i];
        assert!((norm2[i] - expected).abs() < 1e-5);
    }
}

#[test]
fn test_gelu_math() {
    // GELU(0) = 0
    assert_eq!(gelu_tanh(0.0), 0.0);

    // Analytical GELU approximation checks
    let vals = vec![-2.0, -1.0, 0.0, 1.0, 2.0];
    let activated = gelu(&vals);
    assert_eq!(activated.len(), 5);

    // Known values for GELU:
    // GELU(1.0) ≈ 0.8413
    // GELU(-1.0) ≈ -0.1587
    // GELU(2.0) ≈ 1.9545
    assert!((activated[3] - 0.8413).abs() < 1e-3);
    assert!((activated[1] - (-0.1587)).abs() < 1e-3);
    assert!((activated[4] - 1.9545).abs() < 1e-3);
}

#[test]
fn test_linear_with_bias() {
    // x: 2 tokens of dim 2
    let x = vec![1.0, 2.0, 3.0, 4.0];
    // weight: out_dim 3, in_dim 2 (shape [3, 2])
    let weight = vec![
        1.0, 0.0, // out 0: 1*x0 + 0*x1
        0.0, 1.0, // out 1: 0*x0 + 1*x1
        1.0, 1.0, // out 2: 1*x0 + 1*x1
    ];
    let bias = vec![0.5, -0.5, 2.0];

    let out = linear_with_bias(&x, &weight, Some(&bias), 2, 3).unwrap();
    assert_eq!(out.len(), 6); // 2 tokens * 3 out_dim

    // Token 0: x = [1, 2]
    // out[0] = 1*1 + 0*2 + 0.5 = 1.5
    // out[1] = 0*1 + 1*2 - 0.5 = 1.5
    // out[2] = 1*1 + 1*2 + 2.0 = 5.0
    assert!((out[0] - 1.5).abs() < 1e-6);
    assert!((out[1] - 1.5).abs() < 1e-6);
    assert!((out[2] - 5.0).abs() < 1e-6);

    // Token 1: x = [3, 4]
    // out[3] = 1*3 + 0*4 + 0.5 = 3.5
    // out[4] = 0*3 + 1*4 - 0.5 = 3.5
    // out[5] = 1*3 + 1*4 + 2.0 = 9.0
    assert!((out[3] - 3.5).abs() < 1e-6);
    assert!((out[4] - 3.5).abs() < 1e-6);
    assert!((out[5] - 9.0).abs() < 1e-6);
}

#[test]
fn test_spatial_unshuffle_2x2() {
    // 2x2 grid of patches with hidden_dim 2
    // grid_h = 2, grid_w = 2, hidden_dim = 2
    // Patches:
    // (0,0): [1.0, 2.0]  (0,1): [3.0, 4.0]
    // (1,0): [5.0, 6.0]  (1,1): [7.0, 8.0]
    let features = vec![
        1.0, 2.0, // (0,0)
        3.0, 4.0, // (0,1)
        5.0, 6.0, // (1,0)
        7.0, 8.0, // (1,1)
    ];

    let unshared = spatial_unshuffle_2x2(&features, 2, 2, 2).unwrap();
    // merged_h = 1, merged_w = 1, out_dim = 4 * 2 = 8
    assert_eq!(unshared.len(), 8);
    let expected = vec![1.0, 2.0, 3.0, 4.0, 5.0, 6.0, 7.0, 8.0];
    assert_eq!(unshared, expected);

    // Odd grid dimensions must fail
    assert!(spatial_unshuffle_2x2(&features, 3, 2, 2).is_err());
    assert!(spatial_unshuffle_2x2(&features, 2, 3, 2).is_err());
}

#[test]
fn test_expand_image_pad_mask_x4() {
    let mask = vec![false, true, false];
    let expanded = expand_image_pad_mask_x4(&mask);
    assert_eq!(expanded.len(), 12);
    assert_eq!(
        expanded,
        vec![false, false, false, false, true, true, true, true, false, false, false, false]
    );

    // Also verify via EncoderOutput
    let dummy_embeds = vec![0.0f32; 3 * 4];
    let dummy_attn = vec![true; 3];
    let out = EncoderOutput::new(dummy_embeds, dummy_attn, mask, 1, 3, 4).unwrap();
    assert_eq!(out.expanded_image_pad_mask_x4(), expanded);
}

#[test]
fn test_mrope_section_24_20_20() {
    let default_config = RopeConfig::default();
    assert_eq!(default_config.mrope_section, [24, 20, 20]);
    assert_eq!(default_config.mrope_section.iter().sum::<usize>(), 64);

    let head_dim_config = RopeConfig::for_head_dim(128, 5000000.0);
    assert_eq!(head_dim_config.mrope_section, [24, 20, 20]);
    assert_eq!(head_dim_config.mrope_section.iter().sum::<usize>(), 64);

    // For proportional scaling
    let scaled_config = RopeConfig::for_head_dim(64, 5000000.0);
    assert_eq!(scaled_config.mrope_section.iter().sum::<usize>(), 32);
}

#[test]
fn test_patch_embed_forward() {
    let hidden_dim = 8;
    let patch_size = 16;
    let temporal_patch_size = 2;
    let in_channels = 3;

    // 5D weight: [hidden_dim, in_channels, temporal_patch_size, patch_size, patch_size]
    let total_weights = hidden_dim * in_channels * temporal_patch_size * patch_size * patch_size;
    let weight = vec![0.01f32; total_weights];
    let bias = vec![0.1f32; hidden_dim];

    let pe = PatchEmbed {
        weight,
        bias,
        shape_row_major: vec![
            hidden_dim,
            in_channels,
            temporal_patch_size,
            patch_size,
            patch_size,
        ],
        patch_size,
        temporal_patch_size,
        in_channels,
        hidden_dim,
    };

    // 32x32 image with 3 channels -> 2x2 = 4 patches
    let image = vec![1.0f32; in_channels * 32 * 32];
    let (features, grid_h, grid_w) = pe.forward(&image, 32, 32).unwrap();

    assert_eq!(grid_h, 2);
    assert_eq!(grid_w, 2);
    assert_eq!(features.len(), 4 * hidden_dim);
    assert!(features.iter().all(|v| v.is_finite()));

    // Image size not a multiple of patch size must fail
    assert!(pe.forward(&image, 30, 32).is_err());
}

#[test]
fn test_vision_transformer_block_and_merger() {
    let hidden_dim = 16;
    let intermediate_dim = 32;
    let num_heads = 2;
    let head_dim = 8;
    let n_tokens = 4; // 2x2 grid

    let block = VisionBlock {
        block_idx: 0,
        attn_norm_weight: vec![1.0; hidden_dim],
        attn_norm_bias: vec![0.0; hidden_dim],
        attn_qkv_weight: vec![0.01; 3 * hidden_dim * hidden_dim],
        attn_qkv_bias: vec![0.0; 3 * hidden_dim],
        attn_out_weight: vec![0.01; hidden_dim * hidden_dim],
        attn_out_bias: vec![0.0; hidden_dim],
        ffn_norm_weight: vec![1.0; hidden_dim],
        ffn_norm_bias: vec![0.0; hidden_dim],
        ffn_gate_weight: vec![0.01; intermediate_dim * hidden_dim],
        ffn_gate_bias: vec![0.0; intermediate_dim],
        ffn_down_weight: vec![0.01; hidden_dim * intermediate_dim],
        ffn_down_bias: vec![0.0; hidden_dim],
        hidden_dim,
        intermediate_dim,
        num_heads,
        head_dim,
        eps: 1e-6,
    };

    let x = vec![0.5f32; n_tokens * hidden_dim];
    // No rope tables: this test probes the block + merger mechanics only; the
    // rotary itself is pinned by tests/vision_rope_tests.rs.
    let out = block.forward(&x, n_tokens, None).unwrap();
    assert_eq!(out.len(), n_tokens * hidden_dim);
    assert!(out.iter().all(|v| v.is_finite()));

    // Merger: 2x2 spatial unshuffle -> in_dim = 4 * 16 = 64
    let merger_dim = 4 * hidden_dim;
    let lm_dim = 32;
    let merger = PatchMerger {
        norm_weight: vec![1.0; merger_dim],
        norm_bias: vec![0.0; merger_dim],
        linear_fc1_weight: vec![0.01; merger_dim * merger_dim],
        linear_fc1_bias: vec![0.0; merger_dim],
        linear_fc2_weight: vec![0.01; lm_dim * merger_dim],
        linear_fc2_bias: vec![0.0; lm_dim],
        in_dim: merger_dim,
        fc1_out_dim: merger_dim,
        out_dim: lm_dim,
        eps: 1e-6,
    };

    let merged = merger.forward(&out, 2, 2, hidden_dim).unwrap();
    // 2x2 patches merged to 1 token of dimension lm_dim (32)
    assert_eq!(merged.len(), lm_dim);
    assert!(merged.iter().all(|v| v.is_finite()));
}

#[test]
fn test_multimodal_forward_integration() {
    let hidden_dim = 32;
    let vocab_size = 200000;
    let num_layers = 4;
    let num_heads = 4;
    let num_kv_heads = 2;
    let head_dim = 8;
    let eps = 1e-6;

    // Build synthetic LM model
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

    let model = Qwen3VlLmModel::new_in_memory(
        embedding,
        blocks,
        hidden_dim,
        num_heads,
        num_kv_heads,
        head_dim,
        eps,
        RopeConfig::for_head_dim(head_dim, 5000000.0),
    );

    // Prompt: 2 text tokens + 4 image tokens (<|image_pad|>) + 2 text tokens = 8 tokens
    let token_ids = vec![
        10,
        20,
        IMAGE_PAD_TOKEN_ID,
        IMAGE_PAD_TOKEN_ID,
        IMAGE_PAD_TOKEN_ID,
        IMAGE_PAD_TOKEN_ID,
        30,
        40,
    ];

    // Synthetic vision output: 4 tokens (e.g. 2x2 merged grid)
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

    let out = model
        .forward_multimodal(&token_ids, Some(&vision_output), None, None, true)
        .unwrap();

    // Verify 3-tensor contract
    assert_eq!(out.batch, 1);
    assert_eq!(out.seq_len, 8);
    assert_eq!(out.hidden_dim, hidden_dim);
    assert_eq!(out.embeds.len(), 8 * hidden_dim);
    assert!(out.embeds.iter().all(|v| v.is_finite()));

    // Verify image_pad_mask
    assert_eq!(
        out.image_pad_mask,
        vec![false, false, true, true, true, true, false, false]
    );

    // Verify x4 expansion
    let x4 = out.expanded_image_pad_mask_x4();
    assert_eq!(x4.len(), 8 * 4);
    assert_eq!(out.vision_tokens(0), 4);
}

#[test]
#[ignore = "loads 2.9GB real mmproj model, opt-in with -- --ignored"]
fn test_real_mmproj_load_and_forward() {
    let manifest_dir = PathBuf::from(env!("CARGO_MANIFEST_DIR"));
    let path = manifest_dir.join("../../data/models/mmproj-qwen3vl_8b_q8.gguf");
    if !path.exists() {
        println!(
            "Real mmproj file not found at {:?}, skipping real forward.",
            path
        );
        return;
    }

    let file = GgufFile::open(&path).expect("open mmproj");
    let tower = VisionTower::from_gguf(&file).expect("load VisionTower from GGUF");

    assert_eq!(tower.config.num_layers, 27);
    assert_eq!(tower.config.hidden_dim, 1152);
    assert_eq!(tower.config.patch_size, 16);
    assert_eq!(tower.config.out_dim, 4096);
    assert_eq!(tower.config.deepstack_layers, [8, 16, 24]);

    // Forward pass with synthetic 32x32 image (2x2 patches -> 1 merged token)
    let dummy_image = vec![0.5f32; 3 * 32 * 32];
    let output = tower
        .forward_image(&dummy_image, 32, 32)
        .expect("forward_image");

    assert_eq!(output.num_tokens, 1);
    assert_eq!(output.patch_grid, (2, 2));
    assert_eq!(output.merged_grid, (1, 1));
    assert_eq!(output.merger_embeds.len(), 4096);
    assert_eq!(output.deepstack_embeds[0].len(), 4096);
    assert_eq!(output.deepstack_embeds[1].len(), 4096);
    assert_eq!(output.deepstack_embeds[2].len(), 4096);
    assert!(output.merger_embeds.iter().all(|v| v.is_finite()));
    assert!(output.deepstack_embeds[0].iter().all(|v| v.is_finite()));
    assert!(output.deepstack_embeds[1].iter().all(|v| v.is_finite()));
    assert!(output.deepstack_embeds[2].iter().all(|v| v.is_finite()));
    println!("Real mmproj 32x32 image forward passed successfully!");
}
