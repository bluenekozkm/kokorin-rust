//! CPU-only unit tests for the GPU encoder's pure helpers.
//!
//! Covers the encode-direction band-height bound (the down-block tail's
//! `2 * band_rows + 1` stride-2 input window), the stride-2 band geometry
//! and `AvgDown3D` tap-index math against the CPU layers, the band-copy
//! gather/scatter index math, the SDPA S-scratch bound, the host combine
//! oracle, the argmax/normalization tail, and the RGBA input preparation.
//! Plain `cargo test` — no GPU, no feature flags.

use kokorin_backend::{BAND_MIN_RESOLUTION, MAX_ELEMS_PER_DISPATCH};
use kokorin_vae::banded::BandSlice;
use kokorin_vae::encoder::DownBlock;
use kokorin_vae::gpu::VAE_SDPA_QBAND;
use kokorin_vae::gpu_encoder::{
    combine_down_block_host, normalize_sampled_latents, prepare_encoder_input,
    validate_encode_band_rows, CONV_HALO, ENCODE_MAX_HALO, RESNET_HALO,
};
use kokorin_vae::layers::{AvgDown3D, DownsampleResample, ResidualBlock};
use kokorin_vae::ops::{Conv2d, RmsNorm};

fn conv_3x3(in_ch: usize, out_ch: usize, fill: f32) -> Conv2d {
    Conv2d::new(
        in_ch,
        out_ch,
        (3, 3),
        (1, 1),
        (1, 1),
        vec![fill; in_ch * out_ch * 9],
        Some(vec![0.01; out_ch]),
    )
    .unwrap()
}

fn res_block(in_ch: usize, out_ch: usize) -> ResidualBlock {
    ResidualBlock::new(
        in_ch,
        out_ch,
        RmsNorm::new(vec![1.0; in_ch]),
        conv_3x3(in_ch, out_ch, 0.02),
        RmsNorm::new(vec![1.0; out_ch]),
        conv_3x3(out_ch, out_ch, 0.02),
        None,
    )
}

#[test]
fn band_rows_bound_rejects_unbounded_bands() {
    // Binding constraint: the down-block tail bands OUTPUT rows,
    // so its stride-2 downsampler input window is 2*band_rows + 1 rows and
    // must stay strictly below the backend's 128-row dispatch bound
    // (one bounded dispatch per logical op) -> band_rows <= 63. Resnet
    // bands (band_rows + 2*halo) are bounded by the same rule.
    assert_eq!(ENCODE_MAX_HALO, 2);
    assert_eq!(RESNET_HALO, 2);
    assert_eq!(CONV_HALO, 1);

    assert!(validate_encode_band_rows(0).is_err());
    assert!(validate_encode_band_rows(32).is_ok()); // production default
    assert!(validate_encode_band_rows(63).is_ok()); // 2*63 + 1 = 127 < 128
    assert!(validate_encode_band_rows(64).is_err()); // 2*64 + 1 = 128
    assert!(validate_encode_band_rows(123).is_err());
    assert!(validate_encode_band_rows(4096).is_err());
    assert_eq!(BAND_MIN_RESOLUTION, 128);
}

/// Rust mirror of the `conv2d_3x3_stride2_f32` kernel band contract: the
/// band holds input rows `[2*s, 2*s + 2*b + 1)` (clamped at the frame
/// bottom), and output row y reads band rows `2*y .. 2*y + 2` with zero fill
/// past `in_rows` and past `width` (the implicit right/bottom zero pad).
/// Accumulation matches the CPU `Conv2d::forward_general` association.
fn stride2_band_forward(
    band: &[f32],
    channels: usize,
    in_rows: usize,
    width: usize,
    weight: &[f32],
    bias: &[f32],
) -> Vec<f32> {
    let out_w = width / 2;
    let out_rows = in_rows / 2;
    let mut out = vec![0.0f32; channels * out_rows * out_w];
    for oc in 0..channels {
        for y in 0..out_rows {
            for x in 0..out_w {
                let mut acc = bias[oc];
                for ic in 0..channels {
                    let mut part = 0.0f32;
                    for ky in 0..3usize {
                        let iy = 2 * y + ky;
                        if iy < in_rows {
                            for kx in 0..3usize {
                                let ix = 2 * x + kx;
                                if ix < width {
                                    part += band[ic * in_rows * width + iy * width + ix]
                                        * weight[(oc * channels + ic) * 9 + ky * 3 + kx];
                                }
                            }
                        }
                    }
                    acc += part;
                }
                out[oc * out_rows * out_w + y * out_w + x] = acc;
            }
        }
    }
    out
}

#[test]
fn stride2_band_window_matches_cpu_downsampler() {
    // Band geometry gate: the [2s, 2s+2b+1) input window plus the band-local
    // kernel math must reproduce the CPU `DownsampleResample::forward` rows
    // [s, s+b) exactly, including the clamped frame-bottom band.
    let (channels, h, w) = (8usize, 32usize, 40usize);
    let downsampler = DownsampleResample::new(
        channels,
        Conv2d::new(
            channels,
            channels,
            (3, 3),
            (2, 2),
            (0, 0),
            (0..channels * channels * 9)
                .map(|i| (i % 13) as f32 * 0.03 - 0.15)
                .collect(),
            Some((0..channels).map(|c| c as f32 * 0.01).collect()),
        )
        .unwrap(),
    );

    let input: Vec<f32> = (0..channels * h * w)
        .map(|i| (i % 23) as f32 * 0.11 - 1.2)
        .collect();
    let want = downsampler.forward(&input, h, w).unwrap();
    let out_h = h / 2;
    let out_w = w / 2;
    let weight = downsampler.conv.weight.clone();
    let bias = downsampler.conv.bias.clone().unwrap();

    // Interior band: s = 7, b = 5 -> window rows [14, 25).
    let (s, b) = (7usize, 5usize);
    let (r0, r1) = (2 * s, (2 * s + 2 * b + 1).min(h));
    assert_eq!((r0, r1), (14, 25));
    let in_rows = r1 - r0;
    let mut band = Vec::with_capacity(channels * in_rows * w);
    for c in 0..channels {
        for r in r0..r1 {
            band.extend_from_slice(&input[c * h * w + r * w..c * h * w + (r + 1) * w]);
        }
    }
    let got = stride2_band_forward(&band, channels, in_rows, w, &weight, &bias);
    assert_eq!(got.len(), channels * b * out_w);
    for c in 0..channels {
        for y in 0..b {
            for x in 0..out_w {
                let got_v = got[c * b * out_w + y * out_w + x];
                let want_v = want[c * out_h * out_w + (s + y) * out_w + x];
                assert_eq!(got_v, want_v, "interior band c{c} y{} x{x}", s + y);
            }
        }
    }

    // Frame-bottom band: s = out_h - 1, b = 1 -> window rows [30, 32).
    let (s, b) = (out_h - 1, 1usize);
    let (r0, r1) = (2 * s, (2 * s + 2 * b + 1).min(h));
    assert_eq!((r0, r1), (30, 32)); // even window: bottom zero pad kicks in
    let in_rows = r1 - r0;
    let mut band = Vec::with_capacity(channels * in_rows * w);
    for c in 0..channels {
        for r in r0..r1 {
            band.extend_from_slice(&input[c * h * w + r * w..c * h * w + (r + 1) * w]);
        }
    }
    let got = stride2_band_forward(&band, channels, in_rows, w, &weight, &bias);
    for c in 0..channels {
        for x in 0..out_w {
            let got_v = got[c * b * out_w + x];
            let want_v = want[c * out_h * out_w + s * out_w + x];
            assert_eq!(got_v, want_v, "bottom band c{c} x{x}");
        }
    }
}

/// Rust mirror of the `avgdown3d_f32` kernel tap-index math over one output
/// band: g ascending, ft = 1 taps (k/4, k%4 -> (rem/2, rem%2)), ft = 2 taps
/// (k/8, only t_idx == 1), one multiply by 1/group_size at the end.
fn avgdown_band_forward(
    band: &[f32],
    in_channels: usize,
    group_size: usize,
    factor_t: usize,
    in_rows: usize,
    width: usize,
) -> Vec<f32> {
    let out_w = width / 2;
    let out_rows = in_rows / 2;
    let out_channels = in_channels * factor_t * 4 / group_size;
    let in_hw = in_rows * width;
    let mut out = vec![0.0f32; out_channels * out_rows * out_w];
    for oc in 0..out_channels {
        for y in 0..out_rows {
            for x in 0..out_w {
                let mut sum = 0.0f32;
                for g in 0..group_size {
                    let k = oc * group_size + g;
                    let (ic, fs_r, fs_c) = if factor_t == 1 {
                        ((k / 4), (k % 4) / 2, (k % 4) % 2)
                    } else {
                        let ic = k / 8;
                        let rem = k % 8;
                        if rem / 4 != 1 {
                            continue;
                        }
                        let rem_s = rem % 4;
                        (ic, rem_s / 2, rem_s % 2)
                    };
                    sum += band[ic * in_hw + (2 * y + fs_r) * width + (2 * x + fs_c)];
                }
                out[oc * out_rows * out_w + y * out_w + x] = sum * (1.0f32 / group_size as f32);
            }
        }
    }
    out
}

#[test]
fn avgdown_tap_index_math_matches_cpu_layer() {
    // ft = 1 (temporally neutral block 0) and ft = 2 (blocks 1..=3) both must
    // reproduce `AvgDown3D::forward` band rows tap-for-tap.
    let (in_channels, out_channels, h, w) = (8usize, 4usize, 8usize, 8usize);
    for factor_t in [1usize, 2usize] {
        let avg = AvgDown3D::new(in_channels, out_channels, factor_t, 2).unwrap();
        let input: Vec<f32> = (0..in_channels * h * w)
            .map(|i| (i % 19) as f32 * 0.17 - 1.4)
            .collect();
        let want = avg.forward(&input, h, w).unwrap();

        // Band over OUTPUT rows s = 1, b = 2 -> input rows [2, 6).
        let (s, b) = (1usize, 2usize);
        let (r0, r1) = (2 * s, 2 * (s + b));
        assert_eq!((r0, r1), (2, 6));
        let mut band = Vec::with_capacity(in_channels * (r1 - r0) * w);
        for c in 0..in_channels {
            for r in r0..r1 {
                band.extend_from_slice(&input[c * h * w + r * w..c * h * w + (r + 1) * w]);
            }
        }
        let got = avgdown_band_forward(&band, in_channels, avg.group_size, factor_t, r1 - r0, w);
        assert_eq!(got.len(), out_channels * b * (w / 2));
        for (a, b_) in got.iter().zip(&want[s * (w / 2)..(s + b) * (w / 2)]) {
            assert_eq!(a, b_, "ft={factor_t}");
        }
    }
}

#[test]
fn band_copy_gather_scatter_index_math() {
    // CPU mirror of the band_extract/band_scatter kernels: row range
    // [r0, r1) of every channel between a full planar tensor
    // [C, H, W] (channel stride H*W) and a packed band
    // [C, r1-r0, W] (channel stride (r1-r0)*W).
    let (channels, h, w) = (3usize, 6usize, 4usize);
    let full: Vec<f32> = (0..channels * h * w)
        .map(|i| i as f32 * 0.5 - 4.0)
        .collect();

    let (r0, r1) = (2usize, 5usize);
    let rows = r1 - r0;
    let mut band = vec![0.0f32; channels * rows * w];
    for c in 0..channels {
        for i in 0..rows {
            for x in 0..w {
                band[c * rows * w + i * w + x] = full[c * h * w + (r0 + i) * w + x];
            }
        }
    }
    // Gathered values must match the source rows.
    for c in 0..channels {
        for i in 0..rows {
            for x in 0..w {
                assert_eq!(
                    band[c * rows * w + i * w + x],
                    full[c * h * w + (r0 + i) * w + x]
                );
            }
        }
    }

    // Scatter into a zeroed full tensor must restore exactly those rows.
    let mut restored = vec![f32::NAN; channels * h * w];
    for c in 0..channels {
        for i in 0..rows {
            for x in 0..w {
                restored[c * h * w + (r0 + i) * w + x] = band[c * rows * w + i * w + x];
            }
        }
    }
    for c in 0..channels {
        for r in 0..h {
            for x in 0..w {
                if (r0..r1).contains(&r) {
                    assert_eq!(restored[c * h * w + r * w + x], full[c * h * w + r * w + x]);
                } else {
                    assert!(restored[c * h * w + r * w + x].is_nan());
                }
            }
        }
    }

    // And the existing host band helper agrees with the same layout.
    let slice = BandSlice {
        in_start_row: r0,
        in_end_row: r1,
        out_start_row: r0,
        out_end_row: r1,
        halo_top: 0,
        halo_bottom: 0,
    };
    let via_helper = kokorin_vae::banded::extract_band_input(&full, &slice, w, channels).unwrap();
    assert_eq!(via_helper, band);
}

#[test]
fn sdpa_s_scratch_stays_under_dispatch_cap() {
    // One query-token band <= 127 rows; the S scratch is [qband, N] fp32.
    // At the reference class 832x1280 the mid block holds N = 16640 tokens
    // (~33 MB scratch); even the 2048x2048 ceiling (N = 65536) stays far
    // under the backend's 64M-element dispatch cap.
    // The band size is the production constant (127 query tokens), not a
    // config: pin it so a change here has to justify the S-scratch budget.
    assert_eq!(VAE_SDPA_QBAND, 127);
    assert!(VAE_SDPA_QBAND < BAND_MIN_RESOLUTION as usize);

    let n_reference = (832 / 8) * (1280 / 8);
    let scratch_reference = VAE_SDPA_QBAND * n_reference;
    assert_eq!(n_reference, 16640);
    assert!(scratch_reference <= MAX_ELEMS_PER_DISPATCH);

    let n_ceiling = (2048 / 8) * (2048 / 8);
    assert!(VAE_SDPA_QBAND * n_ceiling <= MAX_ELEMS_PER_DISPATCH);
}

#[test]
fn combine_down_block_host_matches_cpu_down_block() {
    // The host combine (downsampler conv + AvgDown3D shortcut) must reproduce
    // `DownBlock::forward`'s non-resnet stages exactly — it reuses the same
    // CPU ops, but this pins the wiring for the GPU round-trip.
    let resnets = vec![res_block(8, 8), res_block(8, 8)];
    let downsampler = DownsampleResample::new(
        8,
        Conv2d::new(8, 8, (3, 3), (2, 2), (0, 0), vec![0.03; 8 * 8 * 9], None).unwrap(),
    );
    let shortcut = AvgDown3D::new(8, 8, 2, 2).unwrap();
    let block = DownBlock::new(resnets.clone(), Some(downsampler.clone()), shortcut.clone());

    let (h, w) = (32usize, 40usize);
    let input: Vec<f32> = (0..8 * h * w)
        .map(|i| (i % 17) as f32 * 0.1 - 0.8)
        .collect();

    let (want, want_h, want_w) = block.forward(&input, h, w).unwrap();

    // GPU split: resnets on one side, the host combine on the other.
    let mut res_out = input.clone();
    for resnet in &resnets {
        res_out = resnet.forward(&res_out, h, w).unwrap();
    }
    let (got, got_h, got_w) =
        combine_down_block_host(&input, &res_out, Some(&downsampler), &shortcut, h, w).unwrap();

    assert_eq!((got_h, got_w), (want_h, want_w));
    assert_eq!(got.len(), want.len());
    assert!(got.iter().zip(&want).all(|(a, b)| (a - b).abs() < 1e-6));
}

#[test]
fn combine_down_block_host_identity_shortcut_without_downsampler() {
    // Final down block: no downsampler, identity shortcut — output is
    // resnets(x) + x at unchanged resolution.
    let resnets = vec![res_block(8, 8)];
    let shortcut = AvgDown3D::new(8, 8, 1, 1).unwrap();
    let block = DownBlock::new(resnets.clone(), None, shortcut.clone());

    let (h, w) = (16usize, 16usize);
    let input = vec![0.5f32; 8 * h * w];
    let (want, want_h, want_w) = block.forward(&input, h, w).unwrap();

    let res_out = resnets[0].forward(&input, h, w).unwrap();
    let (got, got_h, got_w) =
        combine_down_block_host(&input, &res_out, None, &shortcut, h, w).unwrap();

    assert_eq!((got_h, got_w), (want_h, want_w));
    assert_eq!(got, want);
}

#[test]
fn normalize_sampled_latents_matches_cpu_math() {
    // (z - mean) * (1 / std) over the first 64 channels, planar layout.
    let spatial = 9usize;
    let head: Vec<f32> = (0..128 * spatial)
        .map(|i| (i % 23) as f32 * 0.3 - 3.0)
        .collect();
    let mean: Vec<f32> = (0..64).map(|c| c as f32 * 0.05).collect();
    let std: Vec<f32> = (0..64).map(|c| 1.0 + c as f32 * 0.01).collect();

    let got = normalize_sampled_latents(&head, &mean, &std, spatial).unwrap();
    assert_eq!(got.len(), 64 * spatial);
    for c in 0..64 {
        for p in 0..spatial {
            let want = (head[c * spatial + p] - mean[c]) * (1.0 / std[c]);
            assert_eq!(got[c * spatial + p], want, "channel {c} pixel {p}");
        }
    }
}

#[test]
fn normalize_sampled_latents_rejects_short_head_output() {
    let err = normalize_sampled_latents(&[0.0; 10], &[0.0; 64], &[1.0; 64], 9).unwrap_err();
    assert!(err.to_string().contains("encoder_head_output"), "{err}");
}

#[test]
fn prepare_encoder_input_appends_opaque_alpha() {
    let image = vec![0.25f32; 3 * 4 * 8];

    // 3-channel conv_in: passthrough (by value, same content).
    let rgb = prepare_encoder_input(&image, 4, 8, 3).unwrap();
    assert_eq!(rgb, image);

    // 4-channel conv_in: RGB planes + alpha = 1 plane.
    let rgba = prepare_encoder_input(&image, 4, 8, 4).unwrap();
    assert_eq!(rgba.len(), 4 * 4 * 8);
    assert_eq!(&rgba[..image.len()], &image[..]);
    assert!(rgba[image.len()..].iter().all(|&a| a == 1.0));

    // Anything else fails loud.
    let err = prepare_encoder_input(&image, 4, 8, 5).unwrap_err();
    assert!(err.to_string().contains("5 input channels"), "{err}");

    // Wrong image length fails loud.
    assert!(prepare_encoder_input(&image[..31], 4, 8, 3).is_err());
}
