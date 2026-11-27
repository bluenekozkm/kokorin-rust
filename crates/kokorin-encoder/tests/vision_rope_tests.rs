//! CPU-only unit tests for the vision tower's axial 2D RoPE. All angles are
//! derived BY HAND from the HF reference
//! (`Qwen3VLVisionRotaryEmbedding.compute_axial_rope_parameters` +
//! `recomposition_frequencies`, applied via `apply_rotary_pos_emb_vision`):
//! `inv_freq[i] = theta ** (-2i / (head_dim/2))`, `head_dim/4` frequencies,
//! per-token angles laid out `[h·f | w·f | h·f | w·f]` over the head dim, and
//! rotate_half pairing (dims `d` and `d + head_dim/2` rotate as one plane).

use kokorin_encoder::vision::{
    apply_vision_rope_qkv, vision_rope_inv_freq, vision_rope_tables, VisionRopeTables,
};

#[test]
fn test_inv_freq_hand_derived() {
    // head_dim 72 (the real tower): spatial_dim 36 -> 18 frequencies,
    // inv_freq[i] = 10000 ** (-2i/36).
    let freqs = vision_rope_inv_freq(72, 10000.0);
    assert_eq!(freqs.len(), 18);
    assert_eq!(freqs[0], 1.0);
    for (i, &f) in freqs.iter().enumerate() {
        let expected = 1.0 / 10000f32.powf((2 * i) as f32 / 36.0);
        assert!((f - expected).abs() < 1e-7, "freq {i}: {f} vs {expected}");
    }
    // i=1: 10000 ** (-1/18) = 10 ** (-2/9) ≈ 0.5994842
    assert!(
        (freqs[1] - 0.599_484_25).abs() < 1e-6,
        "freq 1 = {}",
        freqs[1]
    );

    // Odd-frequency case: head_dim 8 -> spatial_dim 4 -> 2 frequencies
    // [1, 10000 ** -0.5] = [1, 0.01].
    let freqs8 = vision_rope_inv_freq(8, 10000.0);
    assert_eq!(freqs8.len(), 2);
    assert_eq!(freqs8[0], 1.0);
    assert!((freqs8[1] - 0.01).abs() < 1e-9);
}

#[test]
fn test_rope_tables_hand_derived_layout() {
    // head_dim 8, theta 10000, grid 2x3 (2 rows, 3 cols). Frequencies
    // [1, 0.01]; per token the head-dim angles are
    // [h·1, h·0.01, w·1, w·0.01, h·1, h·0.01, w·1, w·0.01]
    // (recomposed `[h | w | h | w]`, second half duplicating the first).
    let tables = vision_rope_tables(2, 3, 8, 10000.0);
    assert_eq!(tables.head_dim, 8);
    assert_eq!(tables.num_tokens(), 6);
    assert_eq!(tables.cos.len(), 48);

    // Token (r=1, c=2) -> raster index 1*3+2 = 5.
    let idx = 5usize;
    let (h, w) = (1.0f32, 2.0f32);
    let angles = [h, h * 0.01, w, w * 0.01, h, h * 0.01, w, w * 0.01];
    for (d, &a) in angles.iter().enumerate() {
        let cos_expected = a.cos();
        let sin_expected = a.sin();
        assert!(
            (tables.cos[idx * 8 + d] - cos_expected).abs() < 1e-6,
            "cos dim {d}: {} vs {cos_expected}",
            tables.cos[idx * 8 + d]
        );
        assert!(
            (tables.sin[idx * 8 + d] - sin_expected).abs() < 1e-6,
            "sin dim {d}: {} vs {sin_expected}",
            tables.sin[idx * 8 + d]
        );
    }

    // Token (r=0, c=0) is the identity rotation: cos 1, sin 0 everywhere.
    for d in 0..8 {
        assert_eq!(tables.cos[d], 1.0, "origin cos dim {d}");
        assert_eq!(tables.sin[d], 0.0, "origin sin dim {d}");
    }

    // The rotate_half pairing invariant: cos[d] == cos[d + head_dim/2].
    for token in 0..6 {
        for d in 0..4 {
            assert_eq!(
                tables.cos[token * 8 + d],
                tables.cos[token * 8 + d + 4],
                "pairing cos token {token} dim {d}"
            );
            assert_eq!(
                tables.sin[token * 8 + d],
                tables.sin[token * 8 + d + 4],
                "pairing sin token {token} dim {d}"
            );
        }
    }
}

#[test]
fn test_apply_rope_qkv_spot_check() {
    // One token, hidden 8, head_dim 8 (single head), qkv row = [q | k | v].
    // Token (1, 0) of a 2x1 grid: angles [1, 0.01, 0, 0, 1, 0.01, 0, 0] rad
    // (h=1, w=0; dim pairs (d, d+4) share the angle).
    let full = vision_rope_tables(2, 1, 8, 10000.0);
    let tables = VisionRopeTables {
        cos: full.cos[8..16].to_vec(),
        sin: full.sin[8..16].to_vec(),
        head_dim: 8,
    };
    let q0 = 0.5f32;
    let q4 = -1.25f32;
    let k0 = 2.0f32;
    let k4 = 0.25f32;
    let mut qkv = vec![
        // q
        q0, 0.0, 0.0, 0.0, q4, 0.0, 0.0, 0.0, // k
        k0, 0.0, 0.0, 0.0, k4, 0.0, 0.0, 0.0, // v (must stay untouched)
        9.0, 9.0, 9.0, 9.0, 9.0, 9.0, 9.0, 9.0,
    ];

    apply_vision_rope_qkv(&mut qkv, 1, 8, &tables).unwrap();

    // HF apply_rotary_pos_emb_vision (rotate_half):
    //   out[d]      = x[d]·cos − x[d+4]·sin
    //   out[d+4]    = x[d+4]·cos + x[d]·sin
    // Dim pair (0, 4) rotates by exactly 1 rad (h=1, inv_freq 1).
    let (c, s) = (1.0f32.cos(), 1.0f32.sin());
    assert!((qkv[0] - (q0 * c - q4 * s)).abs() < 1e-6, "q0 = {}", qkv[0]);
    assert!((qkv[4] - (q4 * c + q0 * s)).abs() < 1e-6, "q4 = {}", qkv[4]);
    assert!((qkv[8] - (k0 * c - k4 * s)).abs() < 1e-6, "k0 = {}", qkv[8]);
    assert!(
        (qkv[12] - (k4 * c + k0 * s)).abs() < 1e-6,
        "k4 = {}",
        qkv[12]
    );
    // v is untouched.
    assert!(
        qkv[16..24].iter().all(|&v| v == 9.0),
        "v dims must be untouched"
    );
    // Dims with zero angle (w=0) are identity: x[d]·1 - x[d+half]·0.
    assert_eq!(qkv[1], 0.0);
    assert_eq!(qkv[2], 0.0);
}

#[test]
fn test_apply_rope_qkv_every_head_and_fail_loud() {
    // Two heads over hidden 16: the same per-token rotation must hit both
    // heads (HF broadcasts the tables across heads).
    let full = vision_rope_tables(1, 2, 8, 10000.0); // token 1 = (0,1): angles [0,0,1,0.01,0,0,1,0.01]
    let tables = VisionRopeTables {
        cos: full.cos[8..16].to_vec(),
        sin: full.sin[8..16].to_vec(),
        head_dim: 8,
    };
    let mut qkv = vec![0.0f32; 3 * 16];
    for head in 0..2usize {
        qkv[head * 8] = 1.0; // q head h dim 0
        qkv[8 + head * 8 + 2] = 1.0; // k head h dim 2 (angle w·1 = 1 rad)
    }
    apply_vision_rope_qkv(&mut qkv, 1, 16, &tables).unwrap();
    let (c, s) = (1.0f32.cos(), 1.0f32.sin());
    for head in 0..2usize {
        // dim 0 has angle 0 -> identity.
        assert_eq!(qkv[head * 8], 1.0);
        // k dim pair (2, 6) rotated by 1 rad: out[2] = 1·c - 0·s = c.
        assert!((qkv[8 + head * 8 + 2] - c).abs() < 1e-6);
        assert!((qkv[8 + head * 8 + 6] - s).abs() < 1e-6);
    }

    // Fail loud on a head_dim that does not divide hidden, and on tables
    // that do not cover the sequence.
    let mut bad = vec![0.0f32; 3 * 12];
    assert!(apply_vision_rope_qkv(&mut bad, 1, 12, &tables).is_err());
    assert!(apply_vision_rope_qkv(&mut [0.0; 3 * 16], 2, 16, &tables).is_err());
}
