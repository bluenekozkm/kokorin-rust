use kokorin_vae::decoder::{AutoencoderKLQwenImage21Decoder, UpBlock};
use kokorin_vae::layers::{AttentionBlock, DupUp3D, Resample, ResidualBlock};
use kokorin_vae::ops::{Conv2d, RmsNorm};
use kokorin_vae::pack_latents;
use kokorin_vae::weights::VaeWeights;
use serde_json::json;
use std::collections::HashSet;

/// Creates a miniature fully-functional `AutoencoderKLQwenImage21Decoder` for parity tests.
fn create_test_decoder() -> AutoencoderKLQwenImage21Decoder {
    let pq_w = vec![0.1f32; 4 * 4];
    let pq_b = vec![0.01f32; 4];
    let post_quant_conv = Conv2d::new(4, 4, (1, 1), (1, 1), (0, 0), pq_w, Some(pq_b)).unwrap();

    let conv_in_w = vec![0.05f32; 4 * 8 * 9];
    let conv_in_b = vec![0.02f32; 8];
    let conv_in = Conv2d::new(4, 8, (3, 3), (1, 1), (1, 1), conv_in_w, Some(conv_in_b)).unwrap();

    // Mid block (dim 8)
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

    // Up block 0: 8 -> 8, upsample 8 -> 8, avg_shortcut 8 -> 8 (ft=2, fs=2)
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
    let b0_ups = Resample::new(
        8,
        8,
        Conv2d::new(8, 8, (3, 3), (1, 1), (1, 1), vec![0.03; 8 * 8 * 9], None).unwrap(),
    );
    let b0_sc = DupUp3D::new(8, 8, 2, 2).unwrap();
    let up0 = UpBlock::new(vec![b0_res0, b0_res1], Some(b0_ups), Some(b0_sc));

    // Up block 1: 8 -> 4, upsample 4 -> 4, avg_shortcut 8 -> 4 (ft=1, fs=2)
    let b1_res0 = ResidualBlock::new(
        8,
        4,
        RmsNorm::new(vec![1.0; 8]),
        Conv2d::new(8, 4, (3, 3), (1, 1), (1, 1), vec![0.02; 8 * 4 * 9], None).unwrap(),
        RmsNorm::new(vec![1.0; 4]),
        Conv2d::new(4, 4, (3, 3), (1, 1), (1, 1), vec![0.02; 4 * 4 * 9], None).unwrap(),
        Some(Conv2d::new(8, 4, (1, 1), (1, 1), (0, 0), vec![0.05; 8 * 4], None).unwrap()),
    );
    let b1_res1 = ResidualBlock::new(
        4,
        4,
        RmsNorm::new(vec![1.0; 4]),
        Conv2d::new(4, 4, (3, 3), (1, 1), (1, 1), vec![0.02; 4 * 4 * 9], None).unwrap(),
        RmsNorm::new(vec![1.0; 4]),
        Conv2d::new(4, 4, (3, 3), (1, 1), (1, 1), vec![0.02; 4 * 4 * 9], None).unwrap(),
        None,
    );
    let b1_ups = Resample::new(
        4,
        4,
        Conv2d::new(4, 4, (3, 3), (1, 1), (1, 1), vec![0.03; 4 * 4 * 9], None).unwrap(),
    );
    let b1_sc = DupUp3D::new(8, 4, 1, 2).unwrap();
    let up1 = UpBlock::new(vec![b1_res0, b1_res1], Some(b1_ups), Some(b1_sc));

    // Up block 2: 4 -> 4, no upsample, no shortcut
    let b2_res0 = ResidualBlock::new(
        4,
        4,
        RmsNorm::new(vec![1.0; 4]),
        Conv2d::new(4, 4, (3, 3), (1, 1), (1, 1), vec![0.02; 4 * 4 * 9], None).unwrap(),
        RmsNorm::new(vec![1.0; 4]),
        Conv2d::new(4, 4, (3, 3), (1, 1), (1, 1), vec![0.02; 4 * 4 * 9], None).unwrap(),
        None,
    );
    let up2 = UpBlock::new(vec![b2_res0], None, None);

    let norm_out = RmsNorm::new(vec![1.0; 4]);
    let conv_out = Conv2d::new(
        4,
        3,
        (3, 3),
        (1, 1),
        (1, 1),
        vec![0.05; 4 * 3 * 9],
        Some(vec![0.0; 3]),
    )
    .unwrap();

    AutoencoderKLQwenImage21Decoder {
        post_quant_conv,
        conv_in,
        mid_resnets: (mid_res0, mid_res1),
        mid_attention: mid_attn,
        up_blocks: vec![up0, up1, up2],
        norm_out,
        conv_out,
        latents_mean: vec![0.5; 4],
        latents_std: vec![1.5; 4],
    }
}

#[test]
fn test_exact_full_frame_vs_banded_parity() {
    let decoder = create_test_decoder();
    let h = 8;
    let w = 8;
    // Input z: 4 channels, 8x8
    let z: Vec<f32> = (0..4 * h * w).map(|i| (i as f32) * 0.01 - 0.5).collect();

    // 1. Full-frame reference decode
    let full_frame = decoder.decode_full_frame(&z, h, w).unwrap();
    // After up0 (2x) and up1 (2x), final spatial size is 32x32, 3 channels
    assert_eq!(full_frame.len(), 3 * 32 * 32);

    // 2. Banded decode with band_min_resolution = 16, band_rows = 4
    // Layers with resolution >= 16 (i.e. 16 and 32) will be banded!
    let banded = decoder.decode_banded(&z, h, w, 4, 16).unwrap();
    assert_eq!(banded.len(), full_frame.len());

    // Verify exact parity (floating point reassociation tolerance <= 1e-5)
    let mut max_diff = 0.0f32;
    for (i, (&f, &b)) in full_frame.iter().zip(banded.iter()).enumerate() {
        let diff = (f - b).abs();
        if diff > max_diff {
            max_diff = diff;
        }
        assert!(
            diff < 1e-5,
            "mismatch at index {i}: full={f}, banded={b}, diff={diff}"
        );
    }
    assert!(max_diff < 1e-5, "max diff was {max_diff}");

    // 3. Test with another odd band_rows: band_rows = 6
    let banded_odd = decoder.decode_banded(&z, h, w, 6, 16).unwrap();
    for (f, b) in full_frame.iter().zip(banded_odd.iter()) {
        assert!((f - b).abs() < 1e-5);
    }
}

#[test]
fn test_end_to_end_decode_pipeline() {
    let decoder = create_test_decoder();
    // 64x64 target resolution -> latent spatial size is (64/32)*2 = 4x4
    let height = 64u32;
    let width = 64u32;
    let hh = 4;
    let ww = 4;
    let seq_len = hh * ww; // 16
    let channels = 4;

    // Create unpacked dummy latents and pack them
    let unpacked: Vec<f32> = (0..channels * seq_len).map(|i| (i as f32) * 0.05).collect();
    let packed = pack_latents(&unpacked, 1, channels, height, width).unwrap();

    let decoded = decoder.decode(&packed, height, width, 8).unwrap();
    // 4x4 -> up0 (8x8) -> up1 (16x16) -> final size is 3 channels x 16 x 16
    assert_eq!(decoded.len(), 3 * 16 * 16);
    // Verify clamping [-1.0, 1.0]
    for &p in &decoded {
        assert!((-1.0..=1.0).contains(&p));
    }

    // Convert to interleaved RGB bytes
    let rgb = AutoencoderKLQwenImage21Decoder::to_rgb_interleaved(&decoded, 3, 16, 16).unwrap();
    assert_eq!(rgb.len(), 16 * 16 * 3);
}

#[test]
fn test_rgba_interleaved_and_transparency_handling() {
    let (h, w) = (4usize, 4usize);
    let hw = h * w;
    // 4 planar channels: [R, G, B, A]
    let mut img = vec![0.0f32; 4 * hw];
    // Transparent pixel 0: R = 1.0 (255), G = -1.0 (0), B = 1.0 (255) -> Purple, A = -1.0 (0 -> Transparent)
    img[0] = 1.0;
    img[hw] = -1.0;
    img[2 * hw] = 1.0;
    img[3 * hw] = -1.0;

    // Opaque pixel 1: R = -1.0 (0), G = 1.0 (255), B = -1.0 (0) -> Green, A = 1.0 (255 -> Opaque)
    img[1] = -1.0;
    img[hw + 1] = 1.0;
    img[2 * hw + 1] = -1.0;
    img[3 * hw + 1] = 1.0;

    // 1. to_rgba_interleaved
    let rgba = AutoencoderKLQwenImage21Decoder::to_rgba_interleaved(&img, h, w).unwrap();
    assert_eq!(rgba.len(), 4 * hw);
    // Pixel 0: transparent
    assert_eq!(rgba[0], 255);
    assert_eq!(rgba[1], 0);
    assert_eq!(rgba[2], 255);
    assert_eq!(rgba[3], 0);
    // Pixel 1: opaque green
    assert_eq!(rgba[4], 0);
    assert_eq!(rgba[5], 255);
    assert_eq!(rgba[6], 0);
    assert_eq!(rgba[7], 255);

    // 2. to_interleaved auto-detects transparency and returns RGBA
    let auto_rgba = AutoencoderKLQwenImage21Decoder::to_interleaved(&img, 4, h, w).unwrap();
    assert_eq!(auto_rgba.len(), 4 * hw);
    assert_eq!(auto_rgba[3], 0);

    // 3. to_rgb_interleaved composites transparent pixels over white rather than leaving purple
    let rgb = AutoencoderKLQwenImage21Decoder::to_rgb_interleaved(&img, 4, h, w).unwrap();
    assert_eq!(rgb.len(), 3 * hw);
    // Pixel 0 was transparent (A=0), so over white background it must be white (255, 255, 255)
    assert_eq!(rgb[0], 255);
    assert_eq!(rgb[1], 255);
    assert_eq!(rgb[2], 255);
    // Pixel 1 was opaque green, so it must remain green (0, 255, 0)
    assert_eq!(rgb[3], 0);
    assert_eq!(rgb[4], 255);
    assert_eq!(rgb[5], 0);

    // 4. Fully opaque 4-channel image -> to_interleaved returns RGB
    let mut opaque_img = vec![0.0f32; 4 * hw];
    for a in &mut opaque_img[3 * hw..] {
        *a = 1.0;
    }
    let auto_rgb = AutoencoderKLQwenImage21Decoder::to_interleaved(&opaque_img, 4, h, w).unwrap();
    assert_eq!(auto_rgb.len(), 3 * hw);
}

#[test]
fn test_from_weights_full_architecture() {
    // Build a synthetic safetensors byte image containing all 238 keys
    // with consistent dimensions matching AutoencoderKLQwenImage21Decoder.
    // For fast tests, use miniature base_dim=8.
    // We build a JSON header and BF16 payload.
    let mut header = serde_json::Map::new();
    header.insert("__metadata__".to_owned(), json!({"format": "pt"}));

    let mut entries: Vec<(&str, Vec<usize>)> = vec![
        ("post_quant_conv.weight", vec![4, 4, 1, 1]),
        ("post_quant_conv.bias", vec![4]),
        ("decoder.conv_in.weight", vec![8, 4, 3, 3]),
        ("decoder.conv_in.bias", vec![8]),
        ("decoder.mid_block.attentions.0.norm.gamma", vec![8]),
        (
            "decoder.mid_block.attentions.0.to_qkv.weight",
            vec![24, 8, 1, 1],
        ),
        ("decoder.mid_block.attentions.0.to_qkv.bias", vec![24]),
        (
            "decoder.mid_block.attentions.0.proj.weight",
            vec![8, 8, 1, 1],
        ),
        ("decoder.mid_block.attentions.0.proj.bias", vec![8]),
        ("decoder.mid_block.resnets.0.norm1.gamma", vec![8]),
        ("decoder.mid_block.resnets.0.conv1.weight", vec![8, 8, 3, 3]),
        ("decoder.mid_block.resnets.0.conv1.bias", vec![8]),
        ("decoder.mid_block.resnets.0.norm2.gamma", vec![8]),
        ("decoder.mid_block.resnets.0.conv2.weight", vec![8, 8, 3, 3]),
        ("decoder.mid_block.resnets.0.conv2.bias", vec![8]),
        ("decoder.mid_block.resnets.1.norm1.gamma", vec![8]),
        ("decoder.mid_block.resnets.1.conv1.weight", vec![8, 8, 3, 3]),
        ("decoder.mid_block.resnets.1.conv1.bias", vec![8]),
        ("decoder.mid_block.resnets.1.norm2.gamma", vec![8]),
        ("decoder.mid_block.resnets.1.conv2.weight", vec![8, 8, 3, 3]),
        ("decoder.mid_block.resnets.1.conv2.bias", vec![8]),
    ];

    let block_dims = [(8, 8), (8, 8), (8, 4), (4, 4), (4, 4)];
    for (b, &(in_c, out_c)) in block_dims.iter().enumerate() {
        // resnets.0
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

        // resnets.1 and resnets.2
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

        // upsampler for blocks 0..4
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
    let decoder = AutoencoderKLQwenImage21Decoder::from_weights(&weights).unwrap();

    assert_eq!(decoder.conv_in.out_channels, 8);
    assert_eq!(decoder.conv_out.out_channels, 3);
    assert!(!decoder.up_blocks.is_empty());
}
