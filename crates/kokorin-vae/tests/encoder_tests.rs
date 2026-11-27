use kokorin_vae::encoder::{AutoencoderKLQwenImage21Encoder, DownBlock};
use kokorin_vae::layers::{AttentionBlock, AvgDown3D, DownsampleResample, ResidualBlock};
use kokorin_vae::ops::{silu, Conv2d, RmsNorm};
use kokorin_vae::weights::VaeWeights;
use serde_json::json;
use std::collections::HashSet;

#[test]
fn test_avg_down_3d_math_ft1() {
    // in_channels = 2, out_channels = 2, factor_t = 1, factor_s = 2
    // factor = 4, group_size = 2 * 4 / 2 = 4
    let avg = AvgDown3D::new(2, 2, 1, 2).unwrap();
    assert_eq!(avg.group_size, 4);

    let h = 4;
    let w = 4;
    // Input: 2 channels of 4x4
    let input = vec![1.0f32; 2 * h * w];
    let out = avg.forward(&input, h, w).unwrap();
    assert_eq!(out.len(), 2 * (h / 2) * (w / 2));
    for &v in &out {
        assert!((v - 1.0).abs() < 1e-6);
    }
}

#[test]
fn test_avg_down_3d_math_ft2() {
    // in_channels = 2, out_channels = 4, factor_t = 2, factor_s = 2
    // factor = 8, group_size = 2 * 8 / 4 = 4
    let avg = AvgDown3D::new(2, 4, 2, 2).unwrap();
    assert_eq!(avg.group_size, 4);

    let h = 4;
    let w = 4;
    let input = vec![2.0f32; 2 * h * w];
    let out = avg.forward(&input, h, w).unwrap();
    assert_eq!(out.len(), 4 * (h / 2) * (w / 2));
    // Channels 0 and 2 come from t_idx=0 (0.0 padding)
    // Channels 1 and 3 come from t_idx=1 (2.0 input frame)
    // Parity with diffusers QwenImage21AvgDown3D: out channels are [0.0, 2.0, 0.0, 2.0]
    let hw_out = (h / 2) * (w / 2);
    for p in 0..hw_out {
        assert_eq!(out[p], 0.0);
        assert_eq!(out[hw_out + p], 2.0);
        assert_eq!(out[2 * hw_out + p], 0.0);
        assert_eq!(out[3 * hw_out + p], 2.0);
    }
}

#[test]
fn test_downsample_resample_forward() {
    let conv = Conv2d::new(
        2,
        2,
        (3, 3),
        (2, 2),
        (0, 0),
        vec![0.1f32; 2 * 2 * 3 * 3],
        Some(vec![0.0f32; 2]),
    )
    .unwrap();
    let downsampler = DownsampleResample::new(2, conv);

    let h = 4;
    let w = 4;
    let input = vec![1.0f32; 2 * h * w];
    let out = downsampler.forward(&input, h, w).unwrap();
    assert_eq!(out.len(), 2 * (h / 2) * (w / 2));
    assert!(out.iter().all(|v| v.is_finite()));
}

/// Creates a miniature fully-functional `AutoencoderKLQwenImage21Encoder` for parity and pipeline tests.
fn create_test_encoder() -> AutoencoderKLQwenImage21Encoder {
    let conv_in = Conv2d::new(
        3,
        8,
        (3, 3),
        (1, 1),
        (1, 1),
        vec![0.02f32; 3 * 8 * 9],
        Some(vec![0.01f32; 8]),
    )
    .unwrap();

    // Down block 0: 8 -> 8, downsample 8 -> 8 (ft=1, fs=2)
    let b0_res0 = ResidualBlock::new(
        8,
        8,
        RmsNorm::new(vec![1.0; 8]),
        Conv2d::new(8, 8, (3, 3), (1, 1), (1, 1), vec![0.02; 8 * 8 * 9], None).unwrap(),
        RmsNorm::new(vec![1.0; 8]),
        Conv2d::new(8, 8, (3, 3), (1, 1), (1, 1), vec![0.02; 8 * 8 * 9], None).unwrap(),
        None,
    );
    let b0_res1 = ResidualBlock::new(
        8,
        8,
        RmsNorm::new(vec![1.0; 8]),
        Conv2d::new(8, 8, (3, 3), (1, 1), (1, 1), vec![0.02; 8 * 8 * 9], None).unwrap(),
        RmsNorm::new(vec![1.0; 8]),
        Conv2d::new(8, 8, (3, 3), (1, 1), (1, 1), vec![0.02; 8 * 8 * 9], None).unwrap(),
        None,
    );
    let b0_downs = DownsampleResample::new(
        8,
        Conv2d::new(8, 8, (3, 3), (2, 2), (0, 0), vec![0.03; 8 * 8 * 9], None).unwrap(),
    );
    let b0_sc = AvgDown3D::new(8, 8, 1, 2).unwrap();
    let down0 = DownBlock::new(vec![b0_res0, b0_res1], Some(b0_downs), b0_sc);

    // Down block 1: 8 -> 8, downsample 8 -> 8 (ft=2, fs=2)
    let b1_res0 = ResidualBlock::new(
        8,
        8,
        RmsNorm::new(vec![1.0; 8]),
        Conv2d::new(8, 8, (3, 3), (1, 1), (1, 1), vec![0.02; 8 * 8 * 9], None).unwrap(),
        RmsNorm::new(vec![1.0; 8]),
        Conv2d::new(8, 8, (3, 3), (1, 1), (1, 1), vec![0.02; 8 * 8 * 9], None).unwrap(),
        None,
    );
    let b1_res1 = ResidualBlock::new(
        8,
        8,
        RmsNorm::new(vec![1.0; 8]),
        Conv2d::new(8, 8, (3, 3), (1, 1), (1, 1), vec![0.02; 8 * 8 * 9], None).unwrap(),
        RmsNorm::new(vec![1.0; 8]),
        Conv2d::new(8, 8, (3, 3), (1, 1), (1, 1), vec![0.02; 8 * 8 * 9], None).unwrap(),
        None,
    );
    let b1_downs = DownsampleResample::new(
        8,
        Conv2d::new(8, 8, (3, 3), (2, 2), (0, 0), vec![0.03; 8 * 8 * 9], None).unwrap(),
    );
    let b1_sc = AvgDown3D::new(8, 8, 2, 2).unwrap();
    let down1 = DownBlock::new(vec![b1_res0, b1_res1], Some(b1_downs), b1_sc);

    // Down block 2: 8 -> 8, downsample 8 -> 8 (ft=2, fs=2)
    let b2_res0 = ResidualBlock::new(
        8,
        8,
        RmsNorm::new(vec![1.0; 8]),
        Conv2d::new(8, 8, (3, 3), (1, 1), (1, 1), vec![0.02; 8 * 8 * 9], None).unwrap(),
        RmsNorm::new(vec![1.0; 8]),
        Conv2d::new(8, 8, (3, 3), (1, 1), (1, 1), vec![0.02; 8 * 8 * 9], None).unwrap(),
        None,
    );
    let b2_res1 = ResidualBlock::new(
        8,
        8,
        RmsNorm::new(vec![1.0; 8]),
        Conv2d::new(8, 8, (3, 3), (1, 1), (1, 1), vec![0.02; 8 * 8 * 9], None).unwrap(),
        RmsNorm::new(vec![1.0; 8]),
        Conv2d::new(8, 8, (3, 3), (1, 1), (1, 1), vec![0.02; 8 * 8 * 9], None).unwrap(),
        None,
    );
    let b2_downs = DownsampleResample::new(
        8,
        Conv2d::new(8, 8, (3, 3), (2, 2), (0, 0), vec![0.03; 8 * 8 * 9], None).unwrap(),
    );
    let b2_sc = AvgDown3D::new(8, 8, 2, 2).unwrap();
    let down2 = DownBlock::new(vec![b2_res0, b2_res1], Some(b2_downs), b2_sc);

    // Down block 3: 8 -> 8, downsample 8 -> 8 (ft=2, fs=2)
    let b3_res0 = ResidualBlock::new(
        8,
        8,
        RmsNorm::new(vec![1.0; 8]),
        Conv2d::new(8, 8, (3, 3), (1, 1), (1, 1), vec![0.02; 8 * 8 * 9], None).unwrap(),
        RmsNorm::new(vec![1.0; 8]),
        Conv2d::new(8, 8, (3, 3), (1, 1), (1, 1), vec![0.02; 8 * 8 * 9], None).unwrap(),
        None,
    );
    let b3_res1 = ResidualBlock::new(
        8,
        8,
        RmsNorm::new(vec![1.0; 8]),
        Conv2d::new(8, 8, (3, 3), (1, 1), (1, 1), vec![0.02; 8 * 8 * 9], None).unwrap(),
        RmsNorm::new(vec![1.0; 8]),
        Conv2d::new(8, 8, (3, 3), (1, 1), (1, 1), vec![0.02; 8 * 8 * 9], None).unwrap(),
        None,
    );
    let b3_downs = DownsampleResample::new(
        8,
        Conv2d::new(8, 8, (3, 3), (2, 2), (0, 0), vec![0.03; 8 * 8 * 9], None).unwrap(),
    );
    let b3_sc = AvgDown3D::new(8, 8, 2, 2).unwrap();
    let down3 = DownBlock::new(vec![b3_res0, b3_res1], Some(b3_downs), b3_sc);

    // Down block 4: 8 -> 8, no downsampler; the shortcut is the identity
    // (factor_t = factor_s = 1), matching the oracle's unconditional
    // `avg_shortcut` on every ResidualDownBlock.
    let b4_res0 = ResidualBlock::new(
        8,
        8,
        RmsNorm::new(vec![1.0; 8]),
        Conv2d::new(8, 8, (3, 3), (1, 1), (1, 1), vec![0.02; 8 * 8 * 9], None).unwrap(),
        RmsNorm::new(vec![1.0; 8]),
        Conv2d::new(8, 8, (3, 3), (1, 1), (1, 1), vec![0.02; 8 * 8 * 9], None).unwrap(),
        None,
    );
    let b4_res1 = ResidualBlock::new(
        8,
        8,
        RmsNorm::new(vec![1.0; 8]),
        Conv2d::new(8, 8, (3, 3), (1, 1), (1, 1), vec![0.02; 8 * 8 * 9], None).unwrap(),
        RmsNorm::new(vec![1.0; 8]),
        Conv2d::new(8, 8, (3, 3), (1, 1), (1, 1), vec![0.02; 8 * 8 * 9], None).unwrap(),
        None,
    );
    let b4_sc = AvgDown3D::new(8, 8, 1, 1).unwrap();
    let down4 = DownBlock::new(vec![b4_res0, b4_res1], None, b4_sc);

    // Mid block
    let mid_res0 = ResidualBlock::new(
        8,
        8,
        RmsNorm::new(vec![1.0; 8]),
        Conv2d::new(8, 8, (3, 3), (1, 1), (1, 1), vec![0.02; 8 * 8 * 9], None).unwrap(),
        RmsNorm::new(vec![1.0; 8]),
        Conv2d::new(8, 8, (3, 3), (1, 1), (1, 1), vec![0.02; 8 * 8 * 9], None).unwrap(),
        None,
    );
    let mid_attn = AttentionBlock::new(
        8,
        RmsNorm::new(vec![1.0; 8]),
        Conv2d::new(8, 24, (1, 1), (1, 1), (0, 0), vec![0.01; 8 * 24], None).unwrap(),
        Conv2d::new(8, 8, (1, 1), (1, 1), (0, 0), vec![0.01; 8 * 8], None).unwrap(),
    );
    let mid_res1 = ResidualBlock::new(
        8,
        8,
        RmsNorm::new(vec![1.0; 8]),
        Conv2d::new(8, 8, (3, 3), (1, 1), (1, 1), vec![0.02; 8 * 8 * 9], None).unwrap(),
        RmsNorm::new(vec![1.0; 8]),
        Conv2d::new(8, 8, (3, 3), (1, 1), (1, 1), vec![0.02; 8 * 8 * 9], None).unwrap(),
        None,
    );

    let norm_out = RmsNorm::new(vec![1.0; 8]);
    let conv_out = Conv2d::new(
        8,
        128,
        (3, 3),
        (1, 1),
        (1, 1),
        vec![0.01f32; 8 * 128 * 9],
        Some(vec![0.0f32; 128]),
    )
    .unwrap();
    let quant_conv = Conv2d::new(
        128,
        128,
        (1, 1),
        (1, 1),
        (0, 0),
        vec![0.01f32; 128 * 128],
        Some(vec![0.0f32; 128]),
    )
    .unwrap();

    AutoencoderKLQwenImage21Encoder {
        conv_in,
        down_blocks: vec![down0, down1, down2, down3, down4],
        mid_resnets: (mid_res0, mid_res1),
        mid_attention: mid_attn,
        norm_out,
        conv_out,
        quant_conv: Some(quant_conv),
        latents_mean: vec![0.5f32; 64],
        latents_std: vec![3.0f32; 64],
    }
}

#[test]
fn test_encoder_end_to_end_encode_and_shape() {
    let encoder = create_test_encoder();

    // 32x32 input: 16x downsampling -> 2x2 latent grid
    // seq_len = 2 * 2 = 4
    let dummy_image = vec![0.5f32; 3 * 32 * 32];
    let packed = encoder.encode(&dummy_image, 32, 32).unwrap();

    assert_eq!(packed.len(), 4 * 64);
    assert!(packed.iter().all(|v| v.is_finite()));

    // Test encode_rgb_interleaved_u8
    let dummy_u8 = vec![128u8; 3 * 32 * 32];
    let packed_u8 = encoder
        .encode_rgb_interleaved_u8(&dummy_u8, 32, 32)
        .unwrap();
    assert_eq!(packed_u8.len(), 4 * 64);
    assert!(packed_u8.iter().all(|v| v.is_finite()));
}

#[test]
fn test_encoder_rejects_non_multiple_of_32() {
    let encoder = create_test_encoder();
    let dummy_image = vec![0.5f32; 3 * 30 * 30];
    assert!(encoder.encode(&dummy_image, 30, 30).is_err());
    assert!(encoder.encode(&dummy_image, 0, 32).is_err());
}

#[test]
#[allow(clippy::vec_init_then_push)]
fn test_from_weights_full_architecture() {
    let mut header = serde_json::Map::new();
    header.insert("__metadata__".to_owned(), json!({"format": "pt"}));

    let mut entries: Vec<(&str, Vec<usize>)> = Vec::new();
    entries.push(("encoder.conv_in.weight", vec![8, 3, 3, 3]));
    entries.push(("encoder.conv_in.bias", vec![8]));
    entries.push(("quant_conv.weight", vec![128, 128, 1, 1]));
    entries.push(("quant_conv.bias", vec![128]));

    // Mid block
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

    // Down blocks 0..5
    for b in 0..5 {
        let out_c = 8;
        for r in 0..2 {
            let pr = format!("encoder.down_blocks.{b}.resnets.{r}");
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

        // downsampler for blocks 0..4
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
        }
    }

    entries.push(("encoder.norm_out.gamma", vec![8]));
    entries.push(("encoder.conv_out.weight", vec![128, 8, 3, 3]));
    entries.push(("encoder.conv_out.bias", vec![128]));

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

    assert_eq!(encoder.conv_in.out_channels, 8);
    assert_eq!(encoder.conv_out.out_channels, 128);
    assert_eq!(encoder.down_blocks.len(), 5);
}

#[test]
fn rgba_conv_in_accepts_rgb_planar_with_alpha_appended() {
    // The shipped weights declare a 4-channel (RGBA) conv_in
    // (encoder.conv1.weight = [96, 4, 1, 3, 3]); callers hand over opaque
    // RGB. The encoder must append an alpha=1 plane itself and still encode.
    //
    // The signal must survive f32 rounding through the deep graph (with
    // degenerate all-equal weights the channels converge to near-identical
    // values and RMSNorm is scale-invariant, so a small conv_in perturbation
    // can round away at the head). conv_in is therefore reduced to an
    // alpha-only probe: all weights zero except out channel 0 reading the
    // alpha plane with weight 1.
    let mut encoder = create_test_encoder();
    let mut w = vec![0.0f32; 4 * 8 * 9];
    for k in 0..9 {
        w[3 * 9 + k] = 1.0; // out ch0 <- alpha plane (in ch3), all taps
    }
    encoder.conv_in = Conv2d::new(4, 8, (3, 3), (1, 1), (1, 1), w, Some(vec![0.0f32; 8])).unwrap();

    let rgb = vec![0.5f32; 3 * 32 * 32];
    let packed = encoder.encode(&rgb, 32, 32).unwrap();
    assert_eq!(packed.len(), 4 * 64);
    assert!(packed.iter().all(|v| v.is_finite()));

    // The alpha plane must genuinely reach the conv as 1.0: an encoder whose
    // conv_in cannot see the alpha plane at all produces materially different
    // latents. (Skipping the append outright fails the conv shape check, and
    // appending a zero plane reproduces the blind encoder bit-for-bit.)
    let mut blind_encoder = encoder.clone();
    for c in 0..8 {
        for k in 0..9 {
            blind_encoder.conv_in.weight[c * 4 * 9 + 3 * 9 + k] = 0.0;
        }
    }
    let blind_latents = blind_encoder.encode(&rgb, 32, 32).unwrap();
    let max_delta = blind_latents
        .iter()
        .zip(packed.iter())
        .map(|(a, b)| (a - b).abs())
        .fold(0.0f32, f32::max);
    assert!(
        max_delta > 1e-3,
        "alpha plane appended as 1.0 must influence the output (max delta {max_delta})"
    );
}

#[test]
fn unsupported_conv_in_channel_count_fails_loud() {
    let mut encoder = create_test_encoder();
    encoder.conv_in = Conv2d::new(
        5,
        8,
        (3, 3),
        (1, 1),
        (1, 1),
        vec![0.02f32; 5 * 8 * 9],
        Some(vec![0.01f32; 8]),
    )
    .unwrap();

    let rgb = vec![0.5f32; 3 * 32 * 32];
    let err = encoder.encode(&rgb, 32, 32).unwrap_err();
    assert!(err.to_string().contains("5 input channels"), "{err}");
}

#[test]
fn encoder_head_applies_silu_between_norm_out_and_conv_out() {
    // Oracle `Encoder3d.forward` (autoencoder_kl_qwenimage21.py): the head is
    // `norm_out -> SiLU -> conv_out` — keymap `head.0` = norm_out,
    // parameterless SiLU at `head.1`, `head.2` = conv_out. The SiLU has no
    // weights, so only the output can prove it ran. With a selector conv_out (center
    // tap of output channel c copies input channel c % 8) and no quant_conv,
    // the head output is directly observable through `encode_unpacked`
    // (zero latent mean, unit std): it must equal SiLU(norm_out(mid(x))),
    // not norm_out(mid(x)).
    let mut encoder = create_test_encoder();
    let mut selector = vec![0.0f32; 64 * 8 * 9];
    for c in 0..64 {
        for i in 0..8 {
            if c % 8 == i {
                selector[c * 8 * 9 + i * 9 + 4] = 1.0;
            }
        }
    }
    encoder.conv_out = Conv2d::new(
        8,
        64,
        (3, 3),
        (1, 1),
        (1, 1),
        selector,
        Some(vec![0.0f32; 64]),
    )
    .unwrap();
    encoder.quant_conv = None;
    encoder.latents_mean = vec![0.0f32; 64];
    encoder.latents_std = vec![1.0f32; 64];

    let input = vec![0.5f32; 3 * 32 * 32];
    let z = encoder.encode_unpacked(&input, 32, 32).unwrap();

    // Replay the shared graph (conv_in -> down blocks -> mid block) via the
    // public components to obtain the head input.
    let mut h = encoder.conv_in.forward(&input, 32, 32).unwrap();
    let (mut cur_h, mut cur_w) = (32usize, 32usize);
    for block in &encoder.down_blocks {
        let (next, nh, nw) = block.forward(&h, cur_h, cur_w).unwrap();
        h = next;
        cur_h = nh;
        cur_w = nw;
    }
    h = encoder.mid_resnets.0.forward(&h, cur_h, cur_w).unwrap();
    h = encoder.mid_attention.forward(&h, cur_h, cur_w).unwrap();
    h = encoder.mid_resnets.1.forward(&h, cur_h, cur_w).unwrap();

    let linear = encoder.norm_out.forward(&h, cur_h, cur_w).unwrap();
    let hw = cur_h * cur_w;
    let select = |act: &[f32]| -> Vec<f32> {
        (0..64)
            .flat_map(|c| act[(c % 8) * hw..(c % 8 + 1) * hw].iter().copied())
            .collect()
    };
    let expected_silu: Vec<f32> = select(&linear.iter().map(|&v| silu(v)).collect::<Vec<f32>>());
    let expected_linear = select(&linear);

    // The fixture must genuinely exercise the nonlinearity ...
    assert!(
        expected_silu
            .iter()
            .zip(expected_linear.iter())
            .any(|(a, b)| (a - b).abs() > 1e-3),
        "fixture input does not distinguish SiLU from the linear head"
    );
    // ... then the encoder output must be the SiLU head, not the linear one.
    for (got, want) in z.iter().zip(expected_silu.iter()) {
        assert!(
            (got - want).abs() < 1e-5,
            "head output {got} does not match SiLU head {want}"
        );
    }
    assert_ne!(
        z, expected_linear,
        "encoder head ran norm_out -> conv_out without the SiLU"
    );
}

#[test]
fn final_down_block_adds_identity_shortcut() {
    // Oracle `ResidualDownBlock` with `down_flag = false`: `avg_shortcut` is
    // the parameterless identity (factor_t = factor_s = 1), so the block
    // output is `resnets(x) + x` — the shortcut is added even without a
    // downsampler.
    let mk_res = || {
        ResidualBlock::new(
            8,
            8,
            RmsNorm::new(vec![1.0; 8]),
            Conv2d::new(8, 8, (3, 3), (1, 1), (1, 1), vec![0.02; 8 * 8 * 9], None).unwrap(),
            RmsNorm::new(vec![1.0; 8]),
            Conv2d::new(8, 8, (3, 3), (1, 1), (1, 1), vec![0.02; 8 * 8 * 9], None).unwrap(),
            None,
        )
    };
    let block = DownBlock::new(
        vec![mk_res(), mk_res()],
        None,
        AvgDown3D::new(8, 8, 1, 1).unwrap(),
    );

    let input: Vec<f32> = (0..8 * 32 * 32).map(|i| (i as f32 * 0.037).sin()).collect();
    let (out, out_h, out_w) = block.forward(&input, 32, 32).unwrap();
    assert_eq!((out_h, out_w), (32, 32));

    let h0 = block.resnets[0].forward(&input, 32, 32).unwrap();
    let resnets_only = block.resnets[1].forward(&h0, 32, 32).unwrap();

    for (p, (got, res)) in out.iter().zip(resnets_only.iter()).enumerate() {
        let expected = res + input[p];
        assert!(
            (got - expected).abs() < 1e-4,
            "out[{p}] = {got} != resnets(x) + x = {expected}"
        );
    }
    assert!(
        out.iter()
            .zip(resnets_only.iter())
            .any(|(a, b)| (a - b).abs() > 1e-3),
        "final down block returned resnets(x) without the identity residual"
    );
}
