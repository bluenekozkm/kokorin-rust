use kokorin_vae::{
    center_crop_latents, clamp_pixels, compute_band_slices, denorm_latents, extract_band_input,
    pack_latents, preview_crop_trim, remap_vae_key, stitch_bands, trim_preview_image,
    unpack_latents, VaeError, VaeWeights, VAE_KEYS_238,
};
use std::io::Write;

#[test]
fn test_latent_unpack_and_pack_roundtrip() {
    let height = 832u32;
    let width = 1216u32;
    let hh = 2 * (height as usize / 32); // 52
    let ww = 2 * (width as usize / 32); // 76
    assert_eq!(hh, 52);
    assert_eq!(ww, 76);

    let batch = 1usize;
    let channels = 4usize;
    let seq_len = hh * ww; // 3952
    let total_elements = batch * seq_len * channels; // 15808

    let packed: Vec<f32> = (0..total_elements)
        .map(|i| (i as f32) * 0.0125 - 5.0)
        .collect();

    let unpacked = unpack_latents(&packed, batch, channels, height, width)
        .expect("unpack_latents should succeed");
    assert_eq!(unpacked.len(), batch * channels * seq_len);

    let repacked = pack_latents(&unpacked, batch, channels, height, width)
        .expect("pack_latents should succeed");
    assert_eq!(repacked.len(), packed.len());
    assert_eq!(repacked, packed);
}

#[test]
fn test_unpack_rejects_non_multiple_of_32_and_zero() {
    let dummy = vec![0.0f32; 100];
    let res1 = unpack_latents(&dummy, 1, 4, 830, 1216);
    assert!(
        matches!(res1, Err(VaeError::InvalidLatentDimensions { height, width }) if height == 830 && width == 1216),
        "height 830 must be rejected"
    );

    let res2 = unpack_latents(&dummy, 1, 4, 832, 1215);
    assert!(
        matches!(res2, Err(VaeError::InvalidLatentDimensions { height, width }) if height == 832 && width == 1215),
        "width 1215 must be rejected"
    );

    let res3 = pack_latents(&dummy, 1, 4, 830, 1216);
    assert!(
        matches!(res3, Err(VaeError::InvalidLatentDimensions { height, width }) if height == 830 && width == 1216),
        "pack with height 830 must be rejected"
    );

    // Explicitly test zero dimensions
    let res_z1 = unpack_latents(&dummy, 1, 4, 0, 1216);
    assert!(
        matches!(res_z1, Err(VaeError::InvalidLatentDimensions { height, width }) if height == 0 && width == 1216),
        "height 0 must be rejected"
    );

    let res_z2 = unpack_latents(&dummy, 1, 4, 832, 0);
    assert!(
        matches!(res_z2, Err(VaeError::InvalidLatentDimensions { height, width }) if height == 832 && width == 0),
        "width 0 must be rejected"
    );

    let res_z3 = pack_latents(&dummy, 1, 4, 0, 1216);
    assert!(
        matches!(res_z3, Err(VaeError::InvalidLatentDimensions { height, width }) if height == 0 && width == 1216),
        "pack with height 0 must be rejected"
    );

    let res_z4 = pack_latents(&dummy, 1, 4, 832, 0);
    assert!(
        matches!(res_z4, Err(VaeError::InvalidLatentDimensions { height, width }) if height == 832 && width == 0),
        "pack with width 0 must be rejected"
    );
}

#[test]
fn test_denorm_latents_math() {
    let channels = 2usize;
    let spatial_dim = 4usize;
    let mean = [0.5f32, -1.0f32];
    let std = [2.0f32, 0.5f32];

    // 2 channels x 4 spatial elements = 8 elements
    // ch0: [1.0, 2.0, 3.0, 4.0]
    // ch1: [10.0, 20.0, 30.0, 40.0]
    let mut latents = vec![1.0f32, 2.0, 3.0, 4.0, 10.0, 20.0, 30.0, 40.0];
    denorm_latents(&mut latents, &mean, &std, channels, spatial_dim).expect("denorm latents");

    // Expected:
    // ch0: z * 2.0 + 0.5 -> [2.5, 4.5, 6.5, 8.5]
    // ch1: z * 0.5 + (-1.0) -> [4.0, 9.0, 14.0, 19.0]
    let expected = [2.5f32, 4.5, 6.5, 8.5, 4.0, 9.0, 14.0, 19.0];
    for (i, (actual, exp)) in latents.iter().zip(expected.iter()).enumerate() {
        assert!(
            (actual - exp).abs() < 1e-6,
            "mismatch at index {i}: got {actual}, expected {exp}"
        );
    }
}

#[test]
fn test_preview_crop_and_trim() {
    let hh = 12usize;
    let ww = 12usize;
    let channels = 1usize;
    let latents: Vec<f32> = (0..hh * ww).map(|i| i as f32).collect();

    let crop_hh = 8usize;
    let crop_ww = 8usize;
    let trim = 2usize;

    // 1. Test separate center_crop_latents
    let cropped_latents = center_crop_latents(&latents, 1, channels, hh, ww, crop_hh, crop_ww)
        .expect("center_crop_latents");
    assert_eq!(cropped_latents.len(), crop_hh * crop_ww);

    // 2. Test separate trim_preview_image
    let trimmed = trim_preview_image(&cropped_latents, channels, crop_hh, crop_ww, trim)
        .expect("trim_preview_image");
    assert_eq!(trimmed.len(), (crop_hh - 2 * trim) * (crop_ww - 2 * trim));

    // 3. Test combined preview_crop_trim
    let combined = preview_crop_trim(&latents, hh, ww, channels, crop_hh, crop_ww, trim)
        .expect("preview_crop_trim");
    assert_eq!(combined, trimmed);

    let mut expected = Vec::new();
    for r in 4..8 {
        for c in 4..8 {
            expected.push((r * ww + c) as f32);
        }
    }
    assert_eq!(trimmed, expected);

    // Assert invalid trim fails
    assert!(trim_preview_image(&cropped_latents, channels, 4, 4, 2).is_err());
    // Assert crop exceeding dimensions fails
    assert!(center_crop_latents(&latents, 1, channels, hh, ww, 14, 14).is_err());
}

#[test]
fn test_banded_slices_and_stitching_exact_parity() {
    let total_rows = 100usize;
    let cols = 32usize;
    let band_rows = 24usize;
    let halo = 3usize;

    let src: Vec<f32> = (0..total_rows * cols)
        .map(|i| ((i * 17 + 5) % 1000) as f32 * 0.1)
        .collect();

    let slices = compute_band_slices(total_rows, band_rows, halo);
    assert_eq!(slices.len(), 5);

    // Verify first and last slice halo boundaries
    assert_eq!(slices[0].halo_top, 0);
    assert_eq!(slices[0].halo_bottom, 3);
    assert_eq!(slices[0].out_start_row, 0);
    assert_eq!(slices[0].out_end_row, 24);

    assert_eq!(slices[4].halo_top, 3);
    assert_eq!(slices[4].halo_bottom, 0);
    assert_eq!(slices[4].out_start_row, 96);
    assert_eq!(slices[4].out_end_row, 100);

    // Extract band inputs and simulate identity forward
    let mut band_outputs = Vec::new();
    for slice in &slices {
        let band_in = extract_band_input(&src, slice, cols, 1).expect("extract_band_input");
        assert_eq!(band_in.len(), slice.input_rows() * cols);
        // Identity operation: band_out = band_in
        band_outputs.push(band_in);
    }

    let mut dst = vec![0.0f32; total_rows * cols];
    stitch_bands(&mut dst, &slices, &band_outputs, cols, 1).expect("stitch_bands");

    // Must be 100% bitwise exact identical without gaps or seams
    assert_eq!(dst, src);
}

#[test]
fn test_load_dummy_vae_safetensors_all_238_keys() {
    let bytes = kokorin_gguf::testutil::create_dummy_vae_safetensors();
    let weights = VaeWeights::from_bytes(&bytes).expect("load dummy VAE safetensors");

    assert_eq!(weights.len(), 238);
    for key in VAE_KEYS_238 {
        let tensor = weights
            .get(key)
            .unwrap_or_else(|_| panic!("key not found: {key}"));
        assert_eq!(tensor.name(), *key);
        assert_eq!(tensor.data().len(), 2);
        assert_eq!(tensor.data()[0], 1.0f32);
        assert_eq!(tensor.data()[1], 2.0f32);
    }

    // Verify disk file loading
    let mut tmp = tempfile::NamedTempFile::new().expect("create tempfile");
    tmp.write_all(&bytes).expect("write bytes to tempfile");
    let file_weights = VaeWeights::from_file(tmp.path()).expect("load from file");
    assert_eq!(file_weights.len(), 238);
    assert!(file_weights.contains_key("decoder.conv_in.weight"));
}

#[test]
fn test_missing_key_fails_loud() {
    let missing_key = VAE_KEYS_238[0]; // "decoder.conv_in.bias"
    let mut header = serde_json::Map::new();
    header.insert(
        "__metadata__".to_owned(),
        serde_json::json!({"format": "pt"}),
    );

    let mut payload = Vec::new();
    for &name in &VAE_KEYS_238[1..] {
        let start = payload.len();
        payload.extend_from_slice(&0x3F80u16.to_le_bytes());
        payload.extend_from_slice(&0x4000u16.to_le_bytes());
        let end = payload.len();

        header.insert(
            name.to_owned(),
            serde_json::json!({
                "dtype": "BF16",
                "shape": [2],
                "data_offsets": [start, end]
            }),
        );
    }

    let header_bytes = serde_json::to_string(&header)
        .expect("serialize safetensors header")
        .into_bytes();
    let mut out = Vec::with_capacity(8 + header_bytes.len() + payload.len());
    out.extend_from_slice(&(header_bytes.len() as u64).to_le_bytes());
    out.extend_from_slice(&header_bytes);
    out.extend_from_slice(&payload);

    let res = VaeWeights::from_bytes(&out);
    match res {
        Err(VaeError::MissingKey(key)) => {
            assert_eq!(key, missing_key);
        }
        other => panic!("expected Err(VaeError::MissingKey), got {other:?}"),
    }
}

#[test]
fn test_clamping_bounds() {
    let mut img = vec![-3.0f32, -1.5, -1.0, -0.5, 0.0, 0.5, 1.0, 1.5, 3.0];
    clamp_pixels(&mut img, -1.0, 1.0);
    let expected = vec![-1.0f32, -1.0, -1.0, -0.5, 0.0, 0.5, 1.0, 1.0, 1.0];
    assert_eq!(img, expected);
}

#[test]
fn test_temporal_squeeze_5d_to_4d() {
    let mut header = serde_json::Map::new();
    header.insert(
        "__metadata__".to_owned(),
        serde_json::json!({"format": "pt"}),
    );

    let mut payload = Vec::new();
    // 2x2x1x3x3 = 36 elements for 5D tensor
    let n_5d = 2 * 2 * 3 * 3;
    for &name in VAE_KEYS_238 {
        let start = payload.len();
        if name == "decoder.conv_in.weight" {
            for _ in 0..n_5d {
                payload.extend_from_slice(&0x3F80u16.to_le_bytes());
            }
            let end = payload.len();
            header.insert(
                name.to_owned(),
                serde_json::json!({
                    "dtype": "BF16",
                    "shape": [2, 2, 1, 3, 3],
                    "data_offsets": [start, end]
                }),
            );
        } else {
            payload.extend_from_slice(&0x3F80u16.to_le_bytes());
            payload.extend_from_slice(&0x4000u16.to_le_bytes());
            let end = payload.len();
            header.insert(
                name.to_owned(),
                serde_json::json!({
                    "dtype": "BF16",
                    "shape": [2],
                    "data_offsets": [start, end]
                }),
            );
        }
    }

    let header_bytes = serde_json::to_string(&header).unwrap().into_bytes();
    let mut out = Vec::new();
    out.extend_from_slice(&(header_bytes.len() as u64).to_le_bytes());
    out.extend_from_slice(&header_bytes);
    out.extend_from_slice(&payload);

    let weights = VaeWeights::from_bytes(&out).expect("load weights with 5D conv");
    let conv_in = weights.get("decoder.conv_in.weight").unwrap();
    // Shape must be squeezed from [2, 2, 1, 3, 3] to [2, 2, 3, 3]
    assert_eq!(conv_in.shape(), &[2, 2, 3, 3]);
    assert_eq!(conv_in.n_elements(), 36);
}

#[test]
fn test_banded_multi_channel_exact_parity() {
    let channels = 16usize;
    let total_rows = 64usize;
    let cols = 32usize;
    let band_rows = 16usize;
    let halo = 2usize;

    let total_elems = channels * total_rows * cols;
    let src: Vec<f32> = (0..total_elems)
        .map(|i| ((i * 31 + 7) % 500) as f32 * 0.05)
        .collect();

    let slices = compute_band_slices(total_rows, band_rows, halo);
    assert_eq!(slices.len(), 4);

    let mut band_outputs = Vec::new();
    for slice in &slices {
        let band_in = extract_band_input(&src, slice, cols, channels)
            .expect("extract_band_input multi-channel");
        assert_eq!(band_in.len(), channels * slice.input_rows() * cols);
        band_outputs.push(band_in);
    }

    let mut dst = vec![0.0f32; total_elems];
    stitch_bands(&mut dst, &slices, &band_outputs, cols, channels)
        .expect("stitch_bands multi-channel");

    assert_eq!(
        dst, src,
        "multi-channel C=16 banded decode must match 100% bitwise"
    );

    // Also test with C=64 latents
    let c64 = 64usize;
    let src64: Vec<f32> = (0..c64 * total_rows * cols)
        .map(|i| (i % 256) as f32)
        .collect();
    let mut outputs64 = Vec::new();
    for slice in &slices {
        let b = extract_band_input(&src64, slice, cols, c64).unwrap();
        outputs64.push(b);
    }
    let mut dst64 = vec![0.0f32; src64.len()];
    stitch_bands(&mut dst64, &slices, &outputs64, cols, c64).unwrap();
    assert_eq!(
        dst64, src64,
        "multi-channel C=64 banded decode must match 100% bitwise"
    );
}

#[test]
fn test_load_dummy_raw_upstream_vae_safetensors_all_238_keys() {
    // Test the remap lookup function
    assert_eq!(remap_vae_key("conv1.bias"), "quant_conv.bias");
    assert_eq!(remap_vae_key("conv1.weight"), "quant_conv.weight");
    assert_eq!(
        remap_vae_key("decoder.head.2.weight"),
        "decoder.conv_out.weight"
    );
    assert_eq!(remap_vae_key("quant_conv.bias"), "quant_conv.bias"); // already canonical

    let bytes = kokorin_gguf::testutil::create_dummy_raw_upstream_vae_safetensors();
    let weights = VaeWeights::from_bytes(&bytes)
        .expect("load raw upstream VAE safetensors with automatic remap");

    assert_eq!(weights.len(), 238);
    for key in VAE_KEYS_238 {
        let tensor = weights
            .get(key)
            .unwrap_or_else(|_| panic!("remapped key not found: {key}"));
        assert_eq!(tensor.name(), *key);
        assert_eq!(tensor.data().len(), 2);
    }

    assert!(weights.contains_key("quant_conv.bias"));
    assert!(weights.contains_key("decoder.conv_out.weight"));
}
