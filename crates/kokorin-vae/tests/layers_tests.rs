use kokorin_vae::layers::{nearest_2x_upsample, AttentionBlock, DupUp3D, Resample, ResidualBlock};
use kokorin_vae::ops::{silu, silu_inplace, Conv2d, RmsNorm};

#[test]
fn test_silu_math() {
    assert_eq!(silu(0.0), 0.0);
    let s1 = silu(1.0);
    let expected1 = 1.0 / (1.0 + (-1.0f32).exp());
    assert!((s1 - expected1).abs() < 1e-6);

    let sm1 = silu(-1.0);
    let expected_m1 = -1.0 / (1.0 + (1.0f32).exp());
    assert!((sm1 - expected_m1).abs() < 1e-6);

    let mut buf = vec![-2.0, -1.0, 0.0, 1.0, 2.0];
    silu_inplace(&mut buf);
    assert!((buf[0] - silu(-2.0)).abs() < 1e-6);
    assert!((buf[1] - silu(-1.0)).abs() < 1e-6);
    assert_eq!(buf[2], 0.0);
    assert!((buf[3] - silu(1.0)).abs() < 1e-6);
    assert!((buf[4] - silu(2.0)).abs() < 1e-6);
}

#[test]
fn test_rmsnorm_formula() {
    // 4 channels, 1x1 image
    let gamma = vec![1.0, 2.0, 0.5, 1.5];
    let norm = RmsNorm::new(gamma.clone());
    let x = vec![1.0f32, 2.0, 3.0, 4.0];

    let sum_sq: f32 = 1.0 + 4.0 + 9.0 + 16.0; // 30.0
    let mean_sq = sum_sq / 4.0; // 7.5
    let rms = (mean_sq + 1e-6).sqrt();

    let out = norm.forward(&x, 1, 1).unwrap();
    assert_eq!(out.len(), 4);
    for c in 0..4 {
        let expected = x[c] * gamma[c] / rms;
        assert!(
            (out[c] - expected).abs() < 1e-5,
            "channel {c}: got {}, expected {}",
            out[c],
            expected
        );
    }

    // In-place forward match
    let mut x_mut = x.clone();
    norm.forward_inplace(&mut x_mut, 1, 1).unwrap();
    assert_eq!(out, x_mut);
}

#[test]
fn test_conv2d_1x1_matrix_math() {
    // 2 in_channels -> 3 out_channels, 2x2 image
    let in_c = 2;
    let out_c = 3;
    let h = 2;
    let w = 2;
    // Planar layout [in_c, h, w]
    // ch0: [1, 2, 3, 4]
    // ch1: [5, 6, 7, 8]
    let input = vec![1.0, 2.0, 3.0, 4.0, 5.0, 6.0, 7.0, 8.0];

    // weights: [out_c, in_c, 1, 1]
    // oc0: [1.0, 2.0]
    // oc1: [0.5, -0.5]
    // oc2: [0.0, 1.0]
    let weight = vec![1.0, 2.0, 0.5, -0.5, 0.0, 1.0];
    let bias = vec![0.1, -0.2, 0.3];

    let conv = Conv2d::new(in_c, out_c, (1, 1), (1, 1), (0, 0), weight, Some(bias)).unwrap();
    let out = conv.forward(&input, h, w).unwrap();
    assert_eq!(out.len(), out_c * h * w);

    for p in 0..4 {
        let in0 = input[p];
        let in1 = input[4 + p];

        let exp0 = 0.1 + (1.0 * in0 + 2.0 * in1);
        let exp1 = -0.2 + (0.5 * in0 - 0.5 * in1);
        let exp2 = 0.3 + (0.0 * in0 + 1.0 * in1);

        assert!((out[p] - exp0).abs() < 1e-5);
        assert!((out[4 + p] - exp1).abs() < 1e-5);
        assert!((out[8 + p] - exp2).abs() < 1e-5);
    }
}

#[test]
fn test_conv2d_3x3_pad1_math() {
    // 1 in_channel -> 1 out_channel, 3x3 image
    // Image:
    // 1 2 3
    // 4 5 6
    // 7 8 9
    let input: Vec<f32> = (1..=9).map(|v| v as f32).collect();
    // Kernel all 1.0s, bias 0.5
    let weight = vec![1.0f32; 9];
    let bias = vec![0.5f32];

    let conv = Conv2d::new(1, 1, (3, 3), (1, 1), (1, 1), weight, Some(bias)).unwrap();
    let out = conv.forward(&input, 3, 3).unwrap();
    assert_eq!(out.len(), 9);

    // Center pixel (1, 1): sum of all 9 elements + bias = 45 + 0.5 = 45.5
    assert!((out[4] - 45.5).abs() < 1e-5);

    // Corner pixel (0, 0): [1, 2, 4, 5] + bias = 12 + 0.5 = 12.5
    assert!((out[0] - 12.5).abs() < 1e-5);

    // Top edge pixel (0, 1): [1, 2, 3, 4, 5, 6] + bias = 21 + 0.5 = 21.5
    assert!((out[1] - 21.5).abs() < 1e-5);

    // Bottom right corner (2, 2): [5, 6, 8, 9] + bias = 28 + 0.5 = 28.5
    assert!((out[8] - 28.5).abs() < 1e-5);
}

#[test]
fn test_nearest_2x_upsample() {
    let input = vec![1.0, 2.0, 3.0, 4.0]; // 1 channel, 2x2
    let up = nearest_2x_upsample(&input, 1, 2, 2);
    assert_eq!(up.len(), 16); // 1 channel, 4x4

    #[rustfmt::skip]
    let expected = vec![
        1.0, 1.0, 2.0, 2.0,
        1.0, 1.0, 2.0, 2.0,
        3.0, 3.0, 4.0, 4.0,
        3.0, 3.0, 4.0, 4.0,
    ];
    assert_eq!(up, expected);
}

#[test]
fn test_dup_up_3d() {
    // Test spatial 2x duplicate with factor_s = 2, factor_t = 1
    let in_c = 4;
    let out_c = 4;
    let dup = DupUp3D::new(in_c, out_c, 1, 2).unwrap();
    assert_eq!(dup.repeats, 4);

    let h = 2;
    let w = 2;
    let input: Vec<f32> = (0..16).map(|v| v as f32).collect();
    let out = dup.forward(&input, h, w).unwrap();
    assert_eq!(out.len(), out_c * (h * 2) * (w * 2)); // 4 * 4 * 4 = 64

    // For channel 0, pixel (0, 0) should be repeated in 2x2 block
    let ch0_val = input[0];
    assert_eq!(out[0], ch0_val);
    assert_eq!(out[1], ch0_val);
    assert_eq!(out[4], ch0_val);
    assert_eq!(out[5], ch0_val);

    // Test factor_t = 2, factor_s = 2 (the video/temporal case used in Qwen-Image-2.1)
    let dup2 = DupUp3D::new(4, 2, 2, 2).unwrap();
    let out2 = dup2.forward(&input, h, w).unwrap();
    assert_eq!(out2.len(), 2 * 4 * 4); // 32
    assert!(out2.iter().all(|v| v.is_finite()));
}

#[test]
fn test_residual_block_forward() {
    // In-channels = 4, out-channels = 4 (identity shortcut)
    let norm1 = RmsNorm::new(vec![1.0; 4]);
    let conv1 = Conv2d::new(4, 4, (3, 3), (1, 1), (1, 1), vec![0.1; 4 * 4 * 9], None).unwrap();
    let norm2 = RmsNorm::new(vec![1.0; 4]);
    let conv2 = Conv2d::new(4, 4, (3, 3), (1, 1), (1, 1), vec![0.1; 4 * 4 * 9], None).unwrap();

    let resblock = ResidualBlock::new(4, 4, norm1, conv1, norm2, conv2, None);

    let input = vec![1.0f32; 4 * 8 * 8];
    let out = resblock.forward(&input, 8, 8).unwrap();
    assert_eq!(out.len(), 4 * 8 * 8);
    assert!(out.iter().all(|v| v.is_finite()));

    // Test with in_channels != out_channels (conv shortcut)
    let norm1_diff = RmsNorm::new(vec![1.0; 4]);
    let conv1_diff = Conv2d::new(4, 8, (3, 3), (1, 1), (1, 1), vec![0.1; 4 * 8 * 9], None).unwrap();
    let norm2_diff = RmsNorm::new(vec![1.0; 8]);
    let conv2_diff = Conv2d::new(8, 8, (3, 3), (1, 1), (1, 1), vec![0.1; 8 * 8 * 9], None).unwrap();
    let conv_sc = Conv2d::new(4, 8, (1, 1), (1, 1), (0, 0), vec![0.2; 4 * 8], None).unwrap();

    let resblock_diff = ResidualBlock::new(
        4,
        8,
        norm1_diff,
        conv1_diff,
        norm2_diff,
        conv2_diff,
        Some(conv_sc),
    );
    let out_diff = resblock_diff.forward(&input, 8, 8).unwrap();
    assert_eq!(out_diff.len(), 8 * 8 * 8);
    assert!(out_diff.iter().all(|v| v.is_finite()));
}

#[test]
fn test_attention_block_forward() {
    let dim = 8;
    let h = 4;
    let w = 4;
    let norm = RmsNorm::new(vec![1.0; dim]);
    let to_qkv = Conv2d::new(
        dim,
        dim * 3,
        (1, 1),
        (1, 1),
        (0, 0),
        vec![0.05; dim * dim * 3],
        None,
    )
    .unwrap();
    let proj = Conv2d::new(
        dim,
        dim,
        (1, 1),
        (1, 1),
        (0, 0),
        vec![0.05; dim * dim],
        None,
    )
    .unwrap();

    let attn = AttentionBlock::new(dim, norm, to_qkv, proj);

    let input: Vec<f32> = (0..dim * h * w).map(|i| (i as f32) * 0.01).collect();
    let out = attn.forward(&input, h, w).unwrap();
    assert_eq!(out.len(), dim * h * w);
    assert!(out.iter().all(|v| v.is_finite()));
}

#[test]
fn test_resample_forward() {
    let in_c = 4;
    let out_c = 8;
    let h = 4;
    let w = 4;

    let conv = Conv2d::new(
        in_c,
        out_c,
        (3, 3),
        (1, 1),
        (1, 1),
        vec![0.1; in_c * out_c * 9],
        Some(vec![0.0; out_c]),
    )
    .unwrap();
    let resample = Resample::new(in_c, out_c, conv);

    let input = vec![1.0f32; in_c * h * w];
    let out = resample.forward(&input, h, w).unwrap();

    // After 2x upsample, spatial dimension is 8x8
    assert_eq!(out.len(), out_c * (h * 2) * (w * 2));
    assert!(out.iter().all(|v| v.is_finite()));
}

#[test]
fn test_attention_block_diffusers_parity() {
    let dim = 4;
    let h = 2;
    let w = 2;
    let norm = RmsNorm::new(vec![1.0; dim]);
    let to_qkv = Conv2d::new(
        dim,
        dim * 3,
        (1, 1),
        (1, 1),
        (0, 0),
        vec![0.01; dim * dim * 3],
        Some(vec![0.0; dim * 3]),
    )
    .unwrap();
    let proj = Conv2d::new(
        dim,
        dim,
        (1, 1),
        (1, 1),
        (0, 0),
        vec![0.02; dim * dim],
        Some(vec![0.0; dim]),
    )
    .unwrap();

    let attn = AttentionBlock::new(dim, norm, to_qkv, proj);

    let input: Vec<f32> = (0..dim * h * w).map(|i| (i as f32) * 0.1).collect();
    let out = attn.forward(&input, h, w).unwrap();
    assert_eq!(out.len(), dim * h * w);

    // In PyTorch reference, each value is input[i] + 0.00266...
    for i in 0..out.len() {
        let expected = input[i] + 0.002668;
        assert!(
            (out[i] - expected).abs() < 1e-4,
            "idx {i}: got {}, expected {}",
            out[i],
            expected
        );
    }
}

#[test]
fn test_conv2d_zero_dimension_validation() {
    let conv = Conv2d::new(2, 4, (3, 3), (1, 1), (0, 0), vec![0.1; 2 * 4 * 9], None).unwrap();
    // in_dim + 2*padding < kernel_size -> output dims return 0
    assert_eq!(conv.output_height(0), 0);
    assert_eq!(conv.output_width(0), 0);
    assert_eq!(conv.output_height(2), 0); // 2 + 0 < 3 -> 0
    assert_eq!(conv.output_width(2), 0);
    assert_eq!(conv.output_height(3), 1); // 3 - 3 + 1 = 1

    // forward with zero height/width fails loud
    let res = conv.forward(&[], 0, 0);
    assert!(res.is_err());
}

#[test]
fn test_resample_invalid_shape_fails_loud() {
    let conv = Conv2d::new(2, 4, (3, 3), (1, 1), (1, 1), vec![0.1; 2 * 4 * 9], None).unwrap();
    let resample = Resample::new(2, 4, conv);
    let bad_input = vec![1.0; 5]; // Expected 2 * 2 * 2 = 8
    let res = resample.forward(&bad_input, 2, 2);
    assert!(res.is_err());
}

#[test]
fn test_dup_up_3d_zero_dimensions_fails_loud() {
    assert!(DupUp3D::new(0, 4, 1, 2).is_err());
    assert!(DupUp3D::new(4, 0, 1, 2).is_err());
    assert!(DupUp3D::new(4, 4, 0, 2).is_err());
    assert!(DupUp3D::new(4, 4, 1, 0).is_err());
}

#[test]
fn test_residual_block_shortcut_mismatch_fails_loud() {
    let norm1 = RmsNorm::new(vec![1.0; 4]);
    let conv1 = Conv2d::new(4, 4, (3, 3), (1, 1), (1, 1), vec![0.1; 4 * 4 * 9], None).unwrap();
    let norm2 = RmsNorm::new(vec![1.0; 4]);
    let conv2 = Conv2d::new(4, 4, (3, 3), (1, 1), (1, 1), vec![0.1; 4 * 4 * 9], None).unwrap();

    // Wrong shortcut channel count: outputs 8 channels instead of 4
    let bad_sc = Conv2d::new(4, 8, (1, 1), (1, 1), (0, 0), vec![0.1; 4 * 8], None).unwrap();
    let block = ResidualBlock::new(4, 4, norm1, conv1, norm2, conv2, Some(bad_sc));

    let input = vec![1.0; 4 * 4 * 4];
    let res = block.forward(&input, 4, 4);
    assert!(res.is_err());
}

#[test]
fn test_avg_down_3d_zero_dimensions_fails_loud() {
    assert!(kokorin_vae::layers::AvgDown3D::new(0, 4, 1, 2).is_err());
    assert!(kokorin_vae::layers::AvgDown3D::new(4, 0, 1, 2).is_err());
    assert!(kokorin_vae::layers::AvgDown3D::new(4, 4, 0, 2).is_err());
    assert!(kokorin_vae::layers::AvgDown3D::new(4, 4, 1, 0).is_err());
}

#[test]
fn test_avg_down_3d_identity_for_factor_one() {
    // factor_t = factor_s = 1 with one channel per group is the exact
    // channel-wise identity — the shortcut variant of the final encoder
    // down block, which has no downsampler (oracle ResidualDownBlock builds
    // avg_shortcut unconditionally).
    let avg = kokorin_vae::layers::AvgDown3D::new(8, 8, 1, 1).unwrap();
    assert_eq!(avg.group_size, 1);

    // Deliberately not multiples of 2: factor_s = 1 imposes no spatial
    // evenness requirement.
    let h = 6;
    let w = 4;
    let input: Vec<f32> = (0..8 * h * w)
        .map(|i| (i % 13) as f32 * 0.5 - 2.0)
        .collect();
    let out = avg.forward(&input, h, w).unwrap();
    assert_eq!(
        out, input,
        "factor (1, 1) shortcut must be an exact identity"
    );

    // Any other factor_s = 1 configuration (channel-mixing groups) is
    // unsupported and must fail loud rather than mis-index like factor_s = 2.
    let mixed = kokorin_vae::layers::AvgDown3D::new(4, 2, 1, 1).unwrap();
    assert!(mixed.forward(&input[..4 * h * w], h, w).is_err());
}

#[test]
fn test_downsample_resample_invalid_shape_fails_loud() {
    let conv = Conv2d::new(2, 2, (3, 3), (2, 2), (0, 0), vec![0.1; 2 * 2 * 9], None).unwrap();
    let downsampler = kokorin_vae::layers::DownsampleResample::new(2, conv);
    let bad_input = vec![1.0; 5]; // Expected 2 * 2 * 2 = 8
    let res = downsampler.forward(&bad_input, 2, 2);
    assert!(res.is_err());
}
