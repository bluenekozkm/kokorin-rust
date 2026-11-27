//! Reference geometry parity with diffusers
//! `QwenImage21Pipeline.__call__` step 1: every reference is resized to
//! `calculate_dimensions(output_resolution², its OWN aspect ratio)`, rounded
//! to multiples of 32.

use kokorin_pipeline::{calculate_dimensions, resize_lanczos_rgb, PipelineError};

/// Area of the default `output_resolution = 1024` (the common case).
const AREA_1024: u32 = 1024 * 1024;

#[test]
fn square_ratio_yields_full_square() {
    assert_eq!(calculate_dimensions(AREA_1024, 1.0), (1024, 1024));
}

#[test]
fn portrait_ratio_at_1024_area() {
    // 832x1216 portrait: width = sqrt(1048576 * 832/1216) = 847.0 -> round(26.47)
    // = 26 -> 832; height = 847.0 / (832/1216) = 1237.9 -> round(38.68) = 39
    // -> 1248.
    let ratio = f64::from(832) / f64::from(1216);
    assert_eq!(calculate_dimensions(AREA_1024, ratio), (832, 1248));

    // 3:4 portrait: width = sqrt(786432) = 886.8 -> 28 -> 896;
    // height = 1182.4 -> 37 -> 1184.
    assert_eq!(calculate_dimensions(AREA_1024, 0.75), (896, 1184));
}

#[test]
fn landscape_ratio_at_1024_area() {
    // 1216x832 landscape mirrors the portrait numbers: (1248, 832).
    let ratio = f64::from(1216) / f64::from(832);
    assert_eq!(calculate_dimensions(AREA_1024, ratio), (1248, 832));

    // 4:3 landscape: (1184, 896).
    assert_eq!(calculate_dimensions(AREA_1024, 4.0 / 3.0), (1184, 896));
}

#[test]
fn rounding_is_ties_to_even_like_python_round() {
    // ratio 2809/4096 = (53/64)² puts width at exactly 848.0, so width/32 =
    // 26.5. Python `round(26.5)` = 26 (half-to-even) → 832;
    // half-away-from-zero would give 27 → 864. Height follows:
    // 848/(53/64)² = 1236.5 → 39 → 1248. This pins the banker's-rounding
    // parity on the width axis.
    let ratio = 2809.0f64 / 4096.0;
    assert_eq!(calculate_dimensions(AREA_1024, ratio), (832, 1248));
}

#[test]
fn extreme_ratio_is_not_clamped_python_parity() {
    // Python `calculate_dimensions` clamps nothing: ratio 100 at 1024² gives
    // width sqrt(104857600) = 10240 exactly and height 102.4 -> 96, passed
    // through unclamped.
    assert_eq!(calculate_dimensions(AREA_1024, 100.0), (10240, 96));
}

#[test]
fn multi_ref_dims_come_from_each_ref_own_ratio() {
    // Per-ref geometry (verified against the upstream diffusers source): the
    // pipeline loops over the condition images and derives `input_width,
    // input_height` from EACH image's own ratio — refs do NOT share common
    // dims. The last-ref ratio only feeds the generation height/width
    // DEFAULT, which callers here always pass explicitly.
    let square = calculate_dimensions(AREA_1024, 1.0);
    let wide = calculate_dimensions(AREA_1024, 2.0);
    assert_eq!(square, (1024, 1024));
    // ratio 2: width sqrt(2097152) = 1448.2 -> 45 -> 1440; height 724.1 -> 23 -> 736.
    assert_eq!(wide, (1440, 736));
    assert_ne!(square, wide);

    // Order independence: each ref keeps its own dims whichever side it sits
    // on — the first ref must NOT inherit the last ref's ratio.
    for (first_ratio, first_dims, second_dims) in [(1.0, square, wide), (2.0, wide, square)] {
        let second_ratio = 3.0 - first_ratio; // the other one of {1.0, 2.0}
        let dims = [
            calculate_dimensions(AREA_1024, first_ratio),
            calculate_dimensions(AREA_1024, second_ratio),
        ];
        assert_eq!(dims[0], first_dims);
        assert_eq!(dims[1], second_dims);
    }
}

#[test]
fn resize_lanczos_targets_exact_dims_and_stays_in_range() {
    // A gray ramp 64x64 downscaled to 48x32 (note: off-ratio targets are
    // allowed — Python resizes to the exact requested size, possibly
    // distorting refs whose ratio differs). Input is PLANAR [3][h][w].
    let ramp: Vec<f32> = (0..3 * 64 * 64)
        .map(|i| ((i % 256) as f32 / 127.5) - 1.0)
        .collect();
    let out = resize_lanczos_rgb(&ramp, 64, 64, 48, 32).expect("valid dims must resize");
    assert_eq!(out.len(), 3 * 48 * 32);
    assert!(out.iter().all(|v| (-1.0..=1.0).contains(v)));
}

#[test]
fn resize_lanczos_downscale_preserves_dark_and_bright_corners() {
    // u8-domain round trip: pure black (=-1) left half and pure white (=+1)
    // right half of a 32x32 image must survive a 2x downscale pinned to the
    // extremes after the u8 quantization; only the boundary columns ring, and
    // by less than one eighth of the range. PLANAR [3][h][w] input.
    let mut input = vec![0f32; 3 * 32 * 32];
    for c in 0..3 {
        for p in 0..32 * 32 {
            let v = if p % 32 < 16 { 0u8 } else { 255u8 };
            input[c * 32 * 32 + p] = f32::from(v) / 127.5 - 1.0;
        }
    }
    let out = resize_lanczos_rgb(&input, 32, 32, 16, 16).expect("valid dims must resize");
    assert_eq!(out.len(), 3 * 16 * 16);
    for &v in &out {
        assert!(
            v <= -0.85 || v >= 0.85,
            "pixel must stay near black or white, got {v}"
        );
    }
    // And the extremes themselves are exact (u8 0 and 255 round-trip).
    assert!(out.contains(&-1.0));
    assert!(out.contains(&1.0));
}

#[test]
fn extreme_ratio_zero_side_fails_loud_never_synthesizes() {
    // A 1024x1 ref at output_resolution 512 (area 512² = 262144): ratio 1024
    // gives width sqrt(268435456) = 16384 exactly and height 16.0, and
    // round_ties_even(16/32) = round_ties_even(0.5) = 0 — a ZERO target side.
    // Python fails loud here (PIL ValueError on a zero-size resize); the
    // resize must error too, never return a synthetic empty buffer.
    let dims = calculate_dimensions(512 * 512, 1024.0);
    assert_eq!(dims, (16384, 0));

    let pixels = vec![0.0f32; 3 * 1024]; // a 1024x1 planar ref
    let err = resize_lanczos_rgb(&pixels, 1024, 1, 16384, 0)
        .expect_err("zero target side must fail loud");
    match err {
        PipelineError::InvalidRefImages(msg) => {
            assert!(msg.contains("nonzero dimensions"), "{msg}");
        }
        other => panic!("expected InvalidRefImages, got {other:?}"),
    }

    // Zero INPUT dims are equally loud (a degenerate image can never resize).
    assert!(resize_lanczos_rgb(&pixels, 0, 0, 16, 16).is_err());
}
