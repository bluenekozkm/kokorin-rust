//! Reference flatten parity tests: white-composite alpha over
//! opaque white and the 1024-side LANCZOS thumbnail cap, mirroring the
//! reference upload stage's `flatten_rgba` (`MAX_REF_SIDE = 1024`).

use kokorin_jobs::{flatten_rgba, MAX_REF_SIDE};

/// Encodes an RGBA8 buffer as an in-memory PNG.
fn rgba_png(width: u32, height: u32, pixels: &[u8]) -> Vec<u8> {
    let img =
        image::RgbaImage::from_raw(width, height, pixels.to_vec()).expect("rgba buffer length");
    let mut out = std::io::Cursor::new(Vec::new());
    img.write_to(&mut out, image::ImageFormat::Png)
        .expect("encode png");
    out.into_inner()
}

/// Encodes an RGB8 buffer as an in-memory PNG.
fn rgb_png(width: u32, height: u32, pixels: &[u8]) -> Vec<u8> {
    let img = image::RgbImage::from_raw(width, height, pixels.to_vec()).expect("rgb buffer length");
    let mut out = std::io::Cursor::new(Vec::new());
    img.write_to(&mut out, image::ImageFormat::Png)
        .expect("encode png");
    out.into_inner()
}

#[test]
fn fully_transparent_composites_to_opaque_white() {
    // Every pixel fully transparent with junk color channels: the composite
    // must land on opaque white, not black (the old `.to_rgb8()` decode
    // silently produced black-background RGB here).
    let mut px = Vec::new();
    for i in 0..4 * 4 {
        px.extend_from_slice(&[(i * 37) as u8, (i * 11) as u8, (i * 5) as u8, 0]);
    }
    let (rgb, w, h) = flatten_rgba(&rgba_png(4, 4, &px), MAX_REF_SIDE).expect("flatten");
    assert_eq!((w, h), (4, 4));
    assert_eq!(rgb, vec![255u8; 3 * 4 * 4]);
}

#[test]
fn semi_transparent_blend_matches_pil_rounding() {
    // PIL `alpha_composite` over white uses per-term integer rounding
    // (MULDIV255): out = muldiv255(255, 255-a) + muldiv255(c, a).
    // Hand-derived expectations:
    //   c=0,   a=128 -> muldiv255(255,127) + 0           = 127
    //   c=200, a=64  -> muldiv255(255,191) + muldiv255(200,64) = 191 + 50 = 241
    //   c=255, a=255 -> 255 (opaque stays opaque)
    let px = vec![0u8, 0, 0, 128, 200, 200, 200, 64, 255, 255, 255, 255];
    let (rgb, w, h) = flatten_rgba(&rgba_png(1, 3, &px), MAX_REF_SIDE).expect("flatten");
    assert_eq!((w, h), (1, 3));
    assert_eq!(
        rgb,
        vec![
            127, 127, 127, // a=128, c=0
            241, 241, 241, // a=64,  c=200
            255, 255, 255, // a=255, c=255
        ]
    );
}

#[test]
fn opaque_image_passes_through_identical_to_rgb_decode() {
    // Gradient RGB PNG: flatten must return the exact decode bytes (the alpha
    // path must not perturb already-opaque pixels).
    let mut px = Vec::new();
    for y in 0..8u32 {
        for x in 0..16u32 {
            px.extend_from_slice(&[(x * 15) as u8, (y * 31) as u8, 100]);
        }
    }
    let bytes = rgb_png(16, 8, &px);
    let (rgb, w, h) = flatten_rgba(&bytes, MAX_REF_SIDE).expect("flatten");
    assert_eq!((w, h), (16, 8));
    assert_eq!(rgb, px);

    // Same pixels as explicit opaque RGBA must flatten to the same RGB.
    let mut rgba = Vec::with_capacity(4 * 16 * 8);
    for chunk in px.as_chunks::<3>().0 {
        rgba.extend_from_slice(&[chunk[0], chunk[1], chunk[2], 255]);
    }
    let (rgb_rgba, _, _) = flatten_rgba(&rgba_png(16, 8, &rgba), MAX_REF_SIDE).expect("flatten");
    assert_eq!(rgb_rgba, px);
}

#[test]
fn thumbnail_cap_box_fits_and_never_upscales() {
    // > 1024 wide: box fit to max side, aspect preserved (2048x1024 -> 1024x512).
    let wide = vec![77u8; 3 * 2048 * 1024];
    let (rgb, w, h) = flatten_rgba(&rgb_png(2048, 1024, &wide), MAX_REF_SIDE).expect("flatten");
    assert_eq!((w, h), (1024, 512));
    // A constant image stays constant through the LANCZOS cap.
    assert_eq!(rgb, vec![77u8; 3 * 1024 * 512]);

    // Extreme panorama: 3000x100 (aspect 30) -> 1024x34 (floor/ceil aspect
    // -closest box fit: 1024/30 = 34.13 -> 34).
    let panorama = vec![10u8; 3 * 3000 * 100];
    let (_, w, h) = flatten_rgba(&rgb_png(3000, 100, &panorama), MAX_REF_SIDE).expect("flatten");
    assert_eq!((w, h), (1024, 34));

    // Tall: 100x2000 (aspect 0.05) -> 51x1024 (1024*0.05 = 51.2 -> 51).
    let tall = vec![10u8; 3 * 100 * 2000];
    let (_, w, h) = flatten_rgba(&rgb_png(100, 2000, &tall), MAX_REF_SIDE).expect("flatten");
    assert_eq!((w, h), (51, 1024));

    // Exactly at the cap: unchanged (downscale-only).
    let at_cap = vec![3u8; 3 * 1024 * 800];
    let (rgb, w, h) = flatten_rgba(&rgb_png(1024, 800, &at_cap), MAX_REF_SIDE).expect("flatten");
    assert_eq!((w, h), (1024, 800));
    assert_eq!(rgb, at_cap);

    // Below the cap: never upscaled.
    let small = vec![9u8; 3 * 512 * 512];
    let (rgb, w, h) = flatten_rgba(&rgb_png(512, 512, &small), MAX_REF_SIDE).expect("flatten");
    assert_eq!((w, h), (512, 512));
    assert_eq!(rgb, small);
}

#[test]
fn max_ref_side_constant_is_pinned_to_python() {
    // The reference upload stage pins `MAX_REF_SIDE = 1024`.
    assert_eq!(MAX_REF_SIDE, 1024);
}

#[test]
fn save_image_rgba_and_rgb_parity() {
    let tmp = tempfile::tempdir().unwrap();

    // 1. RGBA image with transparent pixels
    let rgba_path = tmp.path().join("transparent.png");
    let rgba_pixels = vec![255, 0, 255, 0, 0, 255, 0, 255]; // 2x1 pixels: transparent purple, opaque green
    kokorin_jobs::save_image(&rgba_path, &rgba_pixels, 2, 1).expect("save rgba");

    let loaded_rgba = image::open(&rgba_path).expect("open rgba png").to_rgba8();
    assert_eq!(loaded_rgba.width(), 2);
    assert_eq!(loaded_rgba.height(), 1);
    assert_eq!(loaded_rgba.into_raw(), rgba_pixels);

    // 2. RGB image
    let rgb_path = tmp.path().join("opaque.png");
    let rgb_pixels = vec![120, 130, 140, 200, 210, 220]; // 2x1 pixels
    kokorin_jobs::save_image(&rgb_path, &rgb_pixels, 2, 1).expect("save rgb");

    let loaded_rgb = image::open(&rgb_path).expect("open rgb png").to_rgb8();
    assert_eq!(loaded_rgb.width(), 2);
    assert_eq!(loaded_rgb.height(), 1);
    assert_eq!(loaded_rgb.into_raw(), rgb_pixels);
}
