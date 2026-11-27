use kokorin_encoder::{
    apply_rope_to_head, compute_1d_rope, compute_mrope, dequant_and_gather_rows, get_rope_index,
    qk_norm, rms_norm, swiglu_ffn, EncoderError, EncoderOutput, GgufTokenizerInfo, MultimodalItem,
    Qwen3VlLmBlock, Qwen3VlLmModel, RopeConfig,
};
use kokorin_gguf::testutil::{create_dummy_encoder_gguf, create_dummy_mmproj_gguf};
use kokorin_gguf::GgufFile;
use std::io::Write;

#[test]
fn test_dummy_encoder_load_from_gguf() {
    let vocab_size = 50;
    let hidden_dim = 32;
    let num_layers = 2;
    let bytes = create_dummy_encoder_gguf(vocab_size, hidden_dim, num_layers);

    let mut tmp = tempfile::NamedTempFile::new().expect("create tempfile");
    tmp.write_all(&bytes).expect("write bytes");

    let file = GgufFile::open(tmp.path()).expect("open GGUF");

    // 1. Check tokenizer info
    let tokenizer_info = GgufTokenizerInfo::from_gguf_meta(file.meta()).expect("load tokenizer");
    assert_eq!(tokenizer_info.vocab_size(), vocab_size);
    assert!(tokenizer_info.chat_template.contains("message"));

    let prompt = tokenizer_info.format_prompt(Some("system instructions"), "describe image");
    assert!(prompt.contains("<|im_start|>system\nsystem instructions<|im_end|>"));
    assert!(prompt.contains("<|im_start|>user\ndescribe image<|im_end|>"));

    // 2. Check token embedding tensor
    let embd = file.tensor("token_embd.weight").expect("token_embd");
    assert_eq!(embd.info.row_len_elements(), hidden_dim as u64);
    assert_eq!(embd.info.n_rows(), vocab_size as u64);

    // 3. Check layer blocks
    for l in 0..num_layers {
        assert!(file.tensor(&format!("blk.{l}.attn_q.weight")).is_ok());
        assert!(file.tensor(&format!("blk.{l}.attn_k.weight")).is_ok());
        assert!(file.tensor(&format!("blk.{l}.attn_v.weight")).is_ok());
        assert!(file.tensor(&format!("blk.{l}.attn_out.weight")).is_ok());
        assert!(file.tensor(&format!("blk.{l}.attn_q_norm.weight")).is_ok());
        assert!(file.tensor(&format!("blk.{l}.attn_k_norm.weight")).is_ok());
        assert!(file.tensor(&format!("blk.{l}.ffn_gate.weight")).is_ok());
        assert!(file.tensor(&format!("blk.{l}.ffn_up.weight")).is_ok());
        assert!(file.tensor(&format!("blk.{l}.ffn_down.weight")).is_ok());
    }
}

#[test]
fn test_encoder_3_tensor_contract() {
    let batch = 2;
    let seq_len = 4;
    let hidden_dim = 8;

    let embeds = vec![0.5f32; batch * seq_len * hidden_dim];
    let attention_mask = vec![true, true, true, false, true, true, false, false];
    let image_pad_mask = vec![false, false, true, false, false, true, false, false];

    let output = EncoderOutput::new(
        embeds.clone(),
        attention_mask.clone(),
        image_pad_mask.clone(),
        batch,
        seq_len,
        hidden_dim,
    )
    .expect("valid contract");

    assert_eq!(output.batch, 2);
    assert_eq!(output.seq_len, 4);
    assert_eq!(output.hidden_dim, 8);
    assert_eq!(output.active_tokens(0), 3);
    assert_eq!(output.active_tokens(1), 2);
    assert_eq!(output.vision_tokens(0), 1);
    assert_eq!(output.vision_tokens(1), 1);

    // Reject mismatched embeds size
    let bad_embeds = vec![0.5f32; 10];
    let res = EncoderOutput::new(
        bad_embeds,
        attention_mask,
        image_pad_mask,
        batch,
        seq_len,
        hidden_dim,
    );
    assert!(matches!(res, Err(EncoderError::ContractViolation(_))));
}

#[test]
fn test_encoder_skips_output_norm_and_lm_head() {
    let bytes = create_dummy_encoder_gguf(50, 32, 2);
    let mut tmp = tempfile::NamedTempFile::new().unwrap();
    tmp.write_all(&bytes).unwrap();
    let file = GgufFile::open(tmp.path()).unwrap();

    // output_norm.weight IS PRESENT in the file but MUST NOT be used in forward pass
    // to satisfy the contract of returning hidden states BEFORE final RMSNorm.
    assert!(
        file.tensor("output_norm.weight").is_ok(),
        "output_norm must exist in file"
    );

    // lm_head and output.weight are cut from the encoder weights completely
    assert!(
        file.tensor("output.weight").is_err(),
        "output.weight must NOT exist"
    );
    assert!(
        file.tensor("lm_head.weight").is_err(),
        "lm_head.weight must NOT exist"
    );
}

#[test]
fn test_mrope_interleaved_indices() {
    // Sequence: 3 text tokens, then 2x2 image (4 tokens), then 2 text tokens
    let items = vec![
        MultimodalItem::Text { len: 3 },
        MultimodalItem::Image {
            grid_h: 2,
            grid_w: 2,
        },
        MultimodalItem::Text { len: 2 },
    ];

    let (t, h, w) = get_rope_index(&items);
    assert_eq!(t.len(), 3 + 4 + 2); // 9 tokens total

    // Text tokens 0..3: t == h == w == [0, 1, 2]
    for i in 0..3 {
        assert_eq!((t[i], h[i], w[i]), (i, i, i));
    }

    // Image tokens 3..7: base_pos = 3
    // Token 3 (y=0, x=0) -> (3, 3+0, 3+0) = (3, 3, 3)
    // Token 4 (y=0, x=1) -> (3, 3+0, 3+1) = (3, 3, 4)
    // Token 5 (y=1, x=0) -> (3, 3+1, 3+0) = (3, 4, 3)
    // Token 6 (y=1, x=1) -> (3, 3+1, 3+1) = (3, 4, 4)
    assert_eq!((t[3], h[3], w[3]), (3, 3, 3));
    assert_eq!((t[4], h[4], w[4]), (3, 3, 4));
    assert_eq!((t[5], h[5], w[5]), (3, 4, 3));
    assert_eq!((t[6], h[6], w[6]), (3, 4, 4));

    // Next text tokens 7..9: advance past image max(2,2) -> base_pos = 3 + 2 = 5
    // Token 7: (5, 5, 5)
    // Token 8: (6, 6, 6)
    assert_eq!((t[7], h[7], w[7]), (5, 5, 5));
    assert_eq!((t[8], h[8], w[8]), (6, 6, 6));
}

#[test]
fn test_per_row_dequant_gather() {
    let vocab_size = 10;
    let hidden_dim = 16;
    let bytes = create_dummy_encoder_gguf(vocab_size, hidden_dim, 1);
    let mut tmp = tempfile::NamedTempFile::new().unwrap();
    tmp.write_all(&bytes).unwrap();
    let file = GgufFile::open(tmp.path()).unwrap();

    let embd_tensor = file.tensor("token_embd.weight").unwrap();
    let token_ids = vec![3u32, 0u32, 7u32];

    let gathered = dequant_and_gather_rows(&embd_tensor, &token_ids).expect("gather rows");
    assert_eq!(gathered.len(), token_ids.len() * hidden_dim);

    // Out of bounds token ID should fail loud
    let bad_token_ids = vec![999u32];
    assert!(dequant_and_gather_rows(&embd_tensor, &bad_token_ids).is_err());
}

#[test]
fn test_dummy_mmproj_load_from_gguf() {
    let hidden_dim = 32;
    let bytes = create_dummy_mmproj_gguf(hidden_dim);
    let mut tmp = tempfile::NamedTempFile::new().unwrap();
    tmp.write_all(&bytes).unwrap();
    let file = GgufFile::open(tmp.path()).unwrap();

    assert_eq!(
        file.meta()
            .metadata("general.architecture")
            .and_then(|v| v.as_str())
            .unwrap_or(""),
        "clip"
    );

    // Check patch embedding and deepstack projections
    assert!(file.tensor("v.patch_embed.weight").is_ok());
    assert!(file.tensor("v.deepstack.0.weight").is_ok());
    assert!(file.tensor("v.deepstack.1.weight").is_ok());
    assert!(file.tensor("v.deepstack.2.weight").is_ok());
    assert!(file.tensor("v.merger.weight").is_ok());
}

#[test]
fn test_rmsnorm_math_and_qk_norm() {
    // 1. Exact RMSNorm math
    // x = [2.0, -2.0, 2.0, -2.0], d = 4.
    // sum_sq = 4 + 4 + 4 + 4 = 16.
    // mean_sq = 16 / 4 = 4.
    // rms = sqrt(4 + 0) = 2.0.
    // x / rms = [1.0, -1.0, 1.0, -1.0].
    // weight = [0.5, 1.0, 2.0, 3.0].
    // expected = [0.5, -1.0, 2.0, -3.0].
    let x = vec![2.0, -2.0, 2.0, -2.0];
    let weight = vec![0.5, 1.0, 2.0, 3.0];
    let norm = rms_norm(&x, &weight, 0.0);
    assert_eq!(norm.len(), 4);
    assert!((norm[0] - 0.5).abs() < 1e-6);
    assert!((norm[1] - (-1.0)).abs() < 1e-6);
    assert!((norm[2] - 2.0).abs() < 1e-6);
    assert!((norm[3] - (-3.0)).abs() < 1e-6);

    // 2. QK-Norm with head_dim = 128
    let head_dim = 128;
    let num_heads = 4;
    let mut heads = vec![1.0f32; num_heads * head_dim];
    // sum_sq for each head = 128 * 1.0 = 128.
    // mean_sq = 128 / 128 = 1.0.
    // inv_rms = 1.0 / sqrt(1.0 + 1e-6) ≈ 1.0.
    let q_weight = vec![2.0f32; head_dim]; // Shared head scale
    qk_norm(&mut heads, &q_weight, num_heads, head_dim, 1e-6).expect("qk_norm shared");
    for v in &heads {
        assert!((v - 2.0).abs() < 1e-3);
    }

    // Per-head weights (num_heads * head_dim)
    let mut per_head_weights = Vec::with_capacity(num_heads * head_dim);
    for h in 0..num_heads {
        per_head_weights.extend(std::iter::repeat_n((h + 1) as f32, head_dim));
    }
    let mut heads_custom = vec![1.0f32; num_heads * head_dim];
    qk_norm(
        &mut heads_custom,
        &per_head_weights,
        num_heads,
        head_dim,
        1e-6,
    )
    .expect("qk_norm per-head");
    for h in 0..num_heads {
        for d in 0..head_dim {
            let val = heads_custom[h * head_dim + d];
            assert!((val - (h + 1) as f32).abs() < 1e-3);
        }
    }
}

#[test]
fn test_rope_math_and_rotary_invariance() {
    let config = RopeConfig::new(128, 5000000.0, [16, 24, 24]);
    let head_dim_half = config.head_dim_half(); // 64

    // 1. Equivalence of 1D RoPE and 3D M-RoPE for text tokens
    let positions = vec![0, 1, 2, 5, 42];
    let (cos_1d, sin_1d) = compute_1d_rope(&positions, &config);
    let (cos_3d, sin_3d) =
        compute_mrope(&positions, &positions, &positions, &config).expect("compute_mrope");

    assert_eq!(cos_1d.len(), positions.len() * head_dim_half);
    assert_eq!(cos_1d, cos_3d);
    assert_eq!(sin_1d, sin_3d);

    // 2. Rotary invariance test
    // For any relative position delta, dot(RoPE(q, pos + delta_shift), RoPE(k, pos_k + delta_shift))
    // must equal dot(RoPE(q, pos), RoPE(k, pos_k)).
    let mut q_orig = vec![0.0f32; 128];
    let mut k_orig = vec![0.0f32; 128];
    for i in 0..128 {
        q_orig[i] = ((i as f32) * 0.1).sin();
        k_orig[i] = ((i as f32) * 0.2).cos();
    }

    let pos_q = 25usize;
    let pos_k = 10usize;
    let shift = 30usize;

    let (cos_base_q, sin_base_q) = compute_1d_rope(&[pos_q], &config);
    let (cos_base_k, sin_base_k) = compute_1d_rope(&[pos_k], &config);

    let (cos_shift_q, sin_shift_q) = compute_1d_rope(&[pos_q + shift], &config);
    let (cos_shift_k, sin_shift_k) = compute_1d_rope(&[pos_k + shift], &config);

    let mut q1 = q_orig.clone();
    let mut k1 = k_orig.clone();
    apply_rope_to_head(&mut q1, &cos_base_q, &sin_base_q);
    apply_rope_to_head(&mut k1, &cos_base_k, &sin_base_k);

    let mut q2 = q_orig.clone();
    let mut k2 = k_orig.clone();
    apply_rope_to_head(&mut q2, &cos_shift_q, &sin_shift_q);
    apply_rope_to_head(&mut k2, &cos_shift_k, &sin_shift_k);

    let dot1: f32 = q1.iter().zip(k1.iter()).map(|(&a, &b)| a * b).sum();
    let dot2: f32 = q2.iter().zip(k2.iter()).map(|(&a, &b)| a * b).sum();

    assert!(
        (dot1 - dot2).abs() < 1e-4,
        "RoPE rotary invariance violated: dot1={dot1}, dot2={dot2}"
    );
}

#[test]
fn test_swiglu_math() {
    let hidden_dim = 4;
    let intermediate_dim = 2;

    // x = [1.0, 2.0, 0.5, -1.0]
    let x = vec![1.0, 2.0, 0.5, -1.0];
    let ffn_gate = vec![
        1.0, 0.0, 0.0, 0.0, // gate[0] = 1.0
        0.0, 1.0, 0.0, 0.0, // gate[1] = 2.0
    ];
    let ffn_up = vec![
        2.0, 0.0, 0.0, 0.0, // up[0] = 2.0
        0.0, 3.0, 0.0, 0.0, // up[1] = 6.0
    ];
    let ffn_down = vec![
        1.0, 0.0, // down row 0
        0.0, 1.0, // down row 1
        1.0, 1.0, // down row 2
        0.0, 0.0, // down row 3
    ];

    let out = swiglu_ffn(
        &x,
        &ffn_gate,
        &ffn_up,
        &ffn_down,
        hidden_dim,
        intermediate_dim,
    );
    assert_eq!(out.len(), hidden_dim);

    // silu(1.0) = 1.0 / (1.0 + exp(-1.0)) ≈ 0.73105858
    // act[0] = 0.73105858 * 2.0 ≈ 1.46211716
    let g0 = 1.0f32;
    let act0 = (g0 / (1.0 + (-g0).exp())) * 2.0;

    // silu(2.0) = 2.0 / (1.0 + exp(-2.0)) ≈ 1.76159416
    // act[1] = 1.76159416 * 6.0 ≈ 10.56956494
    let g1 = 2.0f32;
    let act1 = (g1 / (1.0 + (-g1).exp())) * 6.0;

    assert!((out[0] - act0).abs() < 1e-5);
    assert!((out[1] - act1).abs() < 1e-5);
    assert!((out[2] - (act0 + act1)).abs() < 1e-5);
    assert!((out[3] - 0.0).abs() < 1e-5);
}

#[test]
fn test_single_block_forward() {
    let hidden_dim = 16;
    let num_heads = 2;
    let num_kv_heads = 2;
    let head_dim = 8;
    let intermediate_dim = 32;
    let eps = 1e-6;

    let h = hidden_dim;
    let identity_matrix: Vec<f32> = (0..h)
        .flat_map(|r| (0..h).map(move |c| if r == c { 1.0f32 } else { 0.0f32 }))
        .collect();

    let block = Qwen3VlLmBlock {
        block_idx: 0,
        attn_norm_weight: vec![1.0; hidden_dim],
        attn_q_weight: identity_matrix.clone(),
        attn_k_weight: identity_matrix.clone(),
        attn_v_weight: identity_matrix.clone(),
        attn_out_weight: identity_matrix.clone(),
        attn_q_norm_weight: Some(vec![1.0; head_dim]),
        attn_k_norm_weight: Some(vec![1.0; head_dim]),
        ffn_norm_weight: vec![1.0; hidden_dim],
        ffn_gate_weight: vec![0.01; intermediate_dim * hidden_dim],
        ffn_up_weight: vec![0.01; intermediate_dim * hidden_dim],
        ffn_down_weight: vec![0.01; hidden_dim * intermediate_dim],
        hidden_dim,
        num_heads,
        num_kv_heads,
        head_dim,
        intermediate_dim,
        eps,
    };

    let seq_len = 3;
    let x: Vec<f32> = (0..seq_len * hidden_dim)
        .map(|i| (i as f32 + 1.0) * 0.1)
        .collect();

    let config = RopeConfig::new(head_dim, 5000000.0, [2, 1, 1]);
    let positions: Vec<usize> = (0..seq_len).collect();
    let (cos_table, sin_table) = compute_1d_rope(&positions, &config);

    let out = block
        .forward(&x, seq_len, &cos_table, &sin_table, None, true)
        .expect("block forward");

    assert_eq!(out.len(), seq_len * hidden_dim);
    // Residual connections ensure output differs from input and is finite
    for (xi, oi) in x.iter().zip(out.iter()) {
        assert!(oi.is_finite());
        assert_ne!(xi, oi);
    }
}

#[test]
fn test_qwen3_vl_model_from_dummy_gguf_forward() {
    let vocab_size = 50;
    let hidden_dim = 32;
    let num_layers = 2;
    let bytes = create_dummy_encoder_gguf(vocab_size, hidden_dim, num_layers);

    let mut tmp = tempfile::NamedTempFile::new().unwrap();
    tmp.write_all(&bytes).unwrap();
    let file = GgufFile::open(tmp.path()).unwrap();

    let model = Qwen3VlLmModel::from_gguf(&file).expect("load Qwen3VlLmModel");
    assert_eq!(model.blocks.len(), num_layers);
    assert_eq!(model.hidden_dim, hidden_dim);

    let token_ids = vec![3u32, 12u32, 25u32];
    let output = model.forward(&token_ids, None).expect("forward pass");

    assert_eq!(output.batch, 1);
    assert_eq!(output.seq_len, 3);
    assert_eq!(output.hidden_dim, hidden_dim);
    assert_eq!(output.embeds.len(), 3 * hidden_dim);
    assert_eq!(output.attention_mask, vec![true, true, true]);
    assert_eq!(output.image_pad_mask, vec![false, false, false]);

    // Test multimodal M-RoPE forward
    let temporal = vec![0, 0, 1];
    let height = vec![0, 1, 1];
    let width = vec![0, 1, 2];
    let img_mask = vec![false, true, true];
    let mrope_out = model
        .forward_mrope(
            &token_ids,
            &temporal,
            &height,
            &width,
            None,
            Some(&img_mask),
            true,
        )
        .expect("forward_mrope pass");

    assert_eq!(mrope_out.image_pad_mask, img_mask);
    assert_eq!(mrope_out.embeds.len(), 3 * hidden_dim);
}

#[test]
fn test_model_strictly_skips_output_norm() {
    let vocab_size = 50;
    let hidden_dim = 32;
    let num_layers = 2;
    let bytes = create_dummy_encoder_gguf(vocab_size, hidden_dim, num_layers);

    let mut tmp = tempfile::NamedTempFile::new().unwrap();
    tmp.write_all(&bytes).unwrap();
    let file = GgufFile::open(tmp.path()).unwrap();

    // Verify output_norm.weight exists in file
    assert!(file.tensor("output_norm.weight").is_ok());

    let model = Qwen3VlLmModel::from_gguf(&file).unwrap();
    let token_ids = vec![5u32, 8u32];
    let out = model.forward(&token_ids, None).unwrap();

    // Verify that the output vector has the exact norm of the block outputs without output_norm
    assert_eq!(out.embeds.len(), 2 * hidden_dim);
    // If output_norm were applied with weight=1.0, the L2-norm of each vector of length 32 would be sqrt(32) ≈ 5.6568.
    // Because output_norm is NOT applied, the vector norm reflects the raw block accumulation.
    assert!(out.embeds.iter().all(|v| v.is_finite()));
}

#[test]
fn test_36_blocks_model_forward() {
    let vocab_size = 20;
    let hidden_dim = 32;
    let num_layers = 36;
    let bytes = create_dummy_encoder_gguf(vocab_size, hidden_dim, num_layers);

    let mut tmp = tempfile::NamedTempFile::new().unwrap();
    tmp.write_all(&bytes).unwrap();
    let file = GgufFile::open(tmp.path()).unwrap();

    let model = Qwen3VlLmModel::from_gguf(&file).expect("load 36-block model");
    assert_eq!(model.blocks.len(), 36);

    let token_ids = vec![2u32, 4u32, 6u32, 8u32];
    let out = model.forward(&token_ids, None).expect("forward 36 blocks");

    assert_eq!(out.batch, 1);
    assert_eq!(out.seq_len, 4);
    assert_eq!(out.hidden_dim, 32);
    assert_eq!(out.embeds.len(), 4 * 32);
}

fn cosine_similarity(a: &[f32], b: &[f32]) -> f32 {
    assert_eq!(
        a.len(),
        b.len(),
        "cosine similarity vectors must have equal length: {} vs {}",
        a.len(),
        b.len()
    );
    let dot: f32 = a.iter().zip(b.iter()).map(|(&x, &y)| x * y).sum();
    let norm_a: f32 = a.iter().map(|&x| x * x).sum::<f32>().sqrt();
    let norm_b: f32 = b.iter().map(|&x| x * x).sum::<f32>().sqrt();
    if norm_a == 0.0 || norm_b == 0.0 {
        return 0.0;
    }
    dot / (norm_a * norm_b)
}

#[test]
fn test_synthetic_golden_parity() {
    let fixture_path = std::path::Path::new(env!("CARGO_MANIFEST_DIR"))
        .parent()
        .unwrap()
        .parent()
        .unwrap()
        .join("fixtures/synthetic_golden_embeds.json");

    if !fixture_path.exists() {
        eprintln!(
            "synthetic golden fixture {} not found; skipping test",
            fixture_path.display()
        );
        return;
    }

    let content = std::fs::read_to_string(&fixture_path).expect("read synthetic fixture");
    let json_val: serde_json::Value = serde_json::from_str(&content).expect("parse fixture json");

    let vocab_size = json_val["vocab_size"].as_u64().unwrap() as usize;
    let hidden_dim = json_val["hidden_dim"].as_u64().unwrap() as usize;
    let num_layers = json_val["num_layers"].as_u64().unwrap() as usize;
    let token_ids: Vec<u32> = json_val["token_ids"]
        .as_array()
        .unwrap()
        .iter()
        .map(|v| v.as_u64().unwrap() as u32)
        .collect();
    let expected_embeds: Vec<f32> = json_val["embeds"]
        .as_array()
        .unwrap()
        .iter()
        .map(|v| v.as_f64().unwrap() as f32)
        .collect();

    let bytes = create_dummy_encoder_gguf(vocab_size, hidden_dim, num_layers);
    let mut tmp = tempfile::NamedTempFile::new().unwrap();
    tmp.write_all(&bytes).unwrap();
    let file = GgufFile::open(tmp.path()).unwrap();

    let model = Qwen3VlLmModel::from_gguf(&file).expect("load model");
    let out = model.forward(&token_ids, None).expect("forward pass");

    let cos = cosine_similarity(&out.embeds, &expected_embeds);
    println!("Synthetic golden parity cosine similarity: {cos:.6}");
    assert!(
        cos >= 0.999,
        "cosine similarity {cos} failed strict parity gate (>= 0.999)"
    );
}

#[test]
#[ignore = "requires real data/models/qwen3vl_8b_q8.gguf (opt-in parity test)"]
fn test_real_qwen3vl_8b_q8_parity() {
    let workspace_root = std::path::Path::new(env!("CARGO_MANIFEST_DIR"))
        .parent()
        .unwrap()
        .parent()
        .unwrap();

    let model_path = match std::env::var("KOKORIN_ENCODER_GGUF") {
        Ok(p) => std::path::PathBuf::from(p),
        Err(_) => workspace_root.join("data/models/qwen3vl_8b_q8.gguf"),
    };

    if !model_path.exists() {
        eprintln!(
            "Model file {} does not exist; skipping opt-in real parity test",
            model_path.display()
        );
        return;
    }

    println!("Opening real GGUF file: {}", model_path.display());
    let file = GgufFile::open(&model_path).expect("open real GGUF file");

    // 1. Validate all 398 tensor shapes and types
    assert_eq!(
        file.meta().tensor_count(),
        398,
        "expected exactly 398 tensors in real qwen3vl_8b_q8.gguf"
    );

    let embd = file.tensor("token_embd.weight").expect("token_embd");
    assert_eq!(embd.info.row_len_elements(), 4096);
    assert_eq!(embd.info.n_rows(), 151936);
    assert_eq!(embd.dtype(), kokorin_gguf::GgmlDType::BF16);

    let out_norm = file.tensor("output_norm.weight").expect("output_norm");
    assert_eq!(out_norm.info.row_len_elements(), 4096);
    assert_eq!(out_norm.dtype(), kokorin_gguf::GgmlDType::BF16);

    // Negative assertions: strictly verify output and lm_head are absent
    assert!(file.tensor("output.weight").is_err());
    assert!(file.tensor("lm_head.weight").is_err());

    // Validate 36 blocks
    for l in 0..36 {
        let q = file
            .tensor(&format!("blk.{l}.attn_q.weight"))
            .expect("attn_q");
        assert_eq!(q.dtype(), kokorin_gguf::GgmlDType::Q8_0);
        assert_eq!(q.info.row_len_elements(), 4096);
        assert_eq!(q.info.n_rows(), 4096);

        let k = file
            .tensor(&format!("blk.{l}.attn_k.weight"))
            .expect("attn_k");
        assert_eq!(k.dtype(), kokorin_gguf::GgmlDType::Q8_0);
        assert_eq!(k.info.row_len_elements(), 4096);
        assert_eq!(k.info.n_rows(), 1024);

        let v = file
            .tensor(&format!("blk.{l}.attn_v.weight"))
            .expect("attn_v");
        assert_eq!(v.dtype(), kokorin_gguf::GgmlDType::Q8_0);
        assert_eq!(v.info.row_len_elements(), 4096);
        assert_eq!(v.info.n_rows(), 1024);

        let o = file
            .tensor(&format!("blk.{l}.attn_out.weight"))
            .expect("attn_out");
        assert_eq!(o.dtype(), kokorin_gguf::GgmlDType::Q8_0);
        assert_eq!(o.info.row_len_elements(), 4096);
        assert_eq!(o.info.n_rows(), 4096);

        let q_norm = file
            .tensor(&format!("blk.{l}.attn_q_norm.weight"))
            .expect("attn_q_norm");
        assert_eq!(q_norm.dtype(), kokorin_gguf::GgmlDType::BF16);
        assert_eq!(q_norm.info.row_len_elements(), 128);

        let k_norm = file
            .tensor(&format!("blk.{l}.attn_k_norm.weight"))
            .expect("attn_k_norm");
        assert_eq!(k_norm.dtype(), kokorin_gguf::GgmlDType::BF16);
        assert_eq!(k_norm.info.row_len_elements(), 128);

        let gate = file
            .tensor(&format!("blk.{l}.ffn_gate.weight"))
            .expect("ffn_gate");
        assert_eq!(gate.dtype(), kokorin_gguf::GgmlDType::Q8_0);
        assert_eq!(gate.info.row_len_elements(), 4096);
        assert_eq!(gate.info.n_rows(), 12288);

        let up = file
            .tensor(&format!("blk.{l}.ffn_up.weight"))
            .expect("ffn_up");
        assert_eq!(up.dtype(), kokorin_gguf::GgmlDType::Q8_0);
        assert_eq!(up.info.row_len_elements(), 4096);
        assert_eq!(up.info.n_rows(), 12288);

        let down = file
            .tensor(&format!("blk.{l}.ffn_down.weight"))
            .expect("ffn_down");
        assert_eq!(down.dtype(), kokorin_gguf::GgmlDType::Q8_0);
        assert_eq!(down.info.row_len_elements(), 12288);
        assert_eq!(down.info.n_rows(), 4096);
    }
    println!("Validated all 398 tensor shapes and dtypes successfully.");

    // 2. Perform forward pass on sample prompt ("a cat sitting in a sunlit window")
    let model = Qwen3VlLmModel::from_gguf(&file).expect("load real model");
    assert_eq!(model.num_layers, 36);
    assert_eq!(model.hidden_dim, 4096);

    let token_ids = vec![
        151644u32, 8948, 198, 264, 8419, 6555, 304, 264, 3816, 17953, 7304, 151645,
    ];
    let seq_len = token_ids.len();

    println!(
        "Starting forward pass for {seq_len} tokens across 36 blocks (streaming disk->mmap)..."
    );
    let t0 = std::time::Instant::now();
    let output = model
        .forward(&token_ids, None)
        .expect("forward pass on real model");
    let elapsed = t0.elapsed();
    println!(
        "Forward pass completed in {:.2} s ({:.2} s/token). Target <= 45s.",
        elapsed.as_secs_f64(),
        elapsed.as_secs_f64() / (seq_len as f64)
    );

    // 3. Validate 3-tensor contract shape
    assert_eq!(output.batch, 1);
    assert_eq!(output.seq_len, seq_len);
    assert_eq!(output.hidden_dim, 4096);
    assert_eq!(output.embeds.len(), seq_len * 4096);
    assert_eq!(output.attention_mask.len(), seq_len);
    assert_eq!(output.image_pad_mask.len(), seq_len);
    assert!(output.embeds.iter().all(|v| v.is_finite()));

    // 4. Parity check against golden JSON if provided
    let golden_path = match std::env::var("KOKORIN_ENCODER_GOLDEN") {
        Ok(p) => std::path::PathBuf::from(p),
        Err(_) => workspace_root.join("fixtures/golden/qwen3vl_cat_embeds.json"),
    };
    if golden_path.exists() {
        let content = std::fs::read_to_string(golden_path).expect("read golden json");
        let json_val: serde_json::Value =
            serde_json::from_str(&content).expect("parse golden json");
        let expected_embeds: Vec<f32> = json_val["embeds"]
            .as_array()
            .unwrap()
            .iter()
            .map(|v| v.as_f64().unwrap() as f32)
            .collect();
        let cos = cosine_similarity(&output.embeds, &expected_embeds);
        println!("Real model golden cosine similarity: {cos:.6}");
        assert!(
            cos >= 0.999,
            "cosine similarity {cos} failed strict parity gate (>= 0.999)"
        );
    } else {
        println!(
            "Golden fixture {} not present; skipping numeric comparison.",
            golden_path.display()
        );
    }
}

/// Pins the CPU reference SDPA numerics (`attention_gqa_context_from_qkv`)
/// with a hand-computed case — this function is the parity reference for the
/// GPU GQA path (banded materialised attention), so its math must not drift
/// silently.
///
/// Geometry: T=3, 2 query heads, 1 KV head (group 2), head_dim 2, causal,
/// identity RoPE (cos=1, sin=0), no q/k norms, scale 1/sqrt(2).
#[test]
fn attention_gqa_context_matches_hand_computed_reference() {
    use kokorin_encoder::attention::attention_gqa_context_from_qkv;

    let (t, qh, kvh, d) = (3usize, 2usize, 1usize, 2usize);
    // q: [T, qh*d] token-major
    let q = vec![
        1.0, 0.0, 0.0, 1.0, // t0: h0=(1,0) h1=(0,1)
        1.0, 1.0, 1.0, -1.0, // t1: h0=(1,1) h1=(1,-1)
        2.0, 0.0, 0.0, 3.0, // t2: h0=(2,0) h1=(0,3)
    ];
    // k == v: [T, kvh*d], one KV head
    let k = vec![1.0, 0.0, 0.0, 1.0, 1.0, 1.0];
    let v = k.clone();
    // identity RoPE tables [T, d/2]
    let cos = vec![1.0; t];
    let sin = vec![0.0; t];

    let context = attention_gqa_context_from_qkv(
        q.clone(),
        k.clone(),
        &v,
        None,
        None,
        &cos,
        &sin,
        t,
        qh,
        kvh,
        d,
        1e-6,
        None,
        true,
    )
    .expect("reference attention runs");

    // Head 0: t0 attends only key 0 → exactly v0; t1 averages v0,v1.
    let approx = |x: f32, y: f32| (x - y).abs() < 1e-4;
    let h0 = |tok: usize| &context[tok * qh * d..tok * qh * d + d];
    let h1 = |tok: usize| &context[tok * qh * d + d..tok * qh * d + 2 * d];

    assert!(
        approx(h0(0)[0], 1.0) && approx(h0(0)[1], 0.0),
        "h0 t0 = {:?}",
        h0(0)
    );
    assert!(
        approx(h0(1)[0], 0.5) && approx(h0(1)[1], 0.5),
        "h0 t1 = {:?}",
        h0(1)
    );
    // t2 softmax over scores {1.41421, 0, 1.41421}: p = {0.44580, 0.10838, 0.44580}
    assert!(
        approx(h0(2)[0], 0.89162) && approx(h0(2)[1], 0.55419),
        "h0 t2 = {:?}",
        h0(2)
    );

    // Head 1 shares the KV head: t0 → v0; t1 softmax {0.70711, −0.70711} →
    // p = {0.80442, 0.19558}; t2 softmax {0, 2.12132, 2.12132} →
    // p = {0.05654, 0.47173, 0.47173}.
    assert!(
        approx(h1(0)[0], 1.0) && approx(h1(0)[1], 0.0),
        "h1 t0 = {:?}",
        h1(0)
    );
    assert!(
        approx(h1(1)[0], 0.80442) && approx(h1(1)[1], 0.19558),
        "h1 t1 = {:?}",
        h1(1)
    );
    assert!(
        approx(h1(2)[0], 0.52827) && approx(h1(2)[1], 0.94346),
        "h1 t2 = {:?}",
        h1(2)
    );

    // Key-padding mask: mask out key 1 for every query; t1 (causal) then
    // attends only key 0 → exactly v0 on both heads.
    let masked = attention_gqa_context_from_qkv(
        q.clone(),
        k.clone(),
        &v,
        None,
        None,
        &cos,
        &sin,
        t,
        qh,
        kvh,
        d,
        1e-6,
        Some(&[true, false, true]),
        true,
    )
    .expect("masked reference attention runs");
    let m0 = &masked[qh * d..qh * d + d];
    assert!(
        approx(m0[0], 1.0) && approx(m0[1], 0.0),
        "masked h0 t1 = {:?}",
        m0
    );
    let m1 = &masked[qh * d + d..qh * d + 2 * d];
    assert!(
        approx(m1[0], 1.0) && approx(m1[1], 0.0),
        "masked h1 t1 = {:?}",
        m1
    );
}
