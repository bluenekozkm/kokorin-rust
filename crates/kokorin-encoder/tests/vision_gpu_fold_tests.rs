//! CPU-only unit tests for the GPU vision tower's load-time fold helpers.
//! These run in plain `cargo test` — no GPU, no gpu-tests feature. The
//! GPU-vs-CPU parity of the whole tower is covered by the opt-in tests in
//! `vision_gpu_tests.rs`.

use kokorin_encoder::vision::{
    extract_patch_matrix, layer_norm, linear_with_bias, spatial_unshuffle_2x2, PatchEmbed,
};
use kokorin_encoder::{
    fold_ln_affine_into_gemm, fold_patch_embed_temporal, permute_ln_affine_for_unshuffle,
};

/// Deterministic xorshift64* PRNG — no rand dependency, identical sequence on
/// every run and every machine.
struct Xorshift(u64);

impl Xorshift {
    fn new(seed: u64) -> Self {
        Self(seed | 1)
    }

    /// Uniform f32 in [-1, 1).
    fn next_f32(&mut self) -> f32 {
        let mut x = self.0;
        x ^= x >> 12;
        x ^= x << 25;
        x ^= x >> 27;
        self.0 = x;
        let bits = x.wrapping_mul(0x2545_F491_4F6C_DD1D);
        ((bits >> 40) as f32 / (1u32 << 24) as f32) * 2.0 - 1.0
    }

    /// Uniform f32 in [-scale, scale).
    fn next_scaled(&mut self, scale: f32) -> f32 {
        self.next_f32() * scale
    }
}

/// Plain row-major f32 GEMM: `out[t, o] = bias[o] + Σ_k x[t, k] * w[o, k]`.
fn gemm(x: &[f32], w: &[f32], bias: &[f32], in_dim: usize, out_dim: usize) -> Vec<f32> {
    linear_with_bias(x, w, Some(bias), in_dim, out_dim).expect("gemm")
}

/// Naive LN→GEMM vs folded GEMM on random f32 data: `layer_norm(x, w, b)`
/// followed by the plain GEMM must match the affine-free LN followed by the
/// GEMM with column-folded weights, within 1e-4.
#[test]
fn folded_ln_affine_gemm_matches_naive() {
    let mut rng = Xorshift::new(0xF01D_BEEF_0001);
    let (in_dim, out_dim, tokens) = (32usize, 24usize, 7usize);

    let x: Vec<f32> = (0..tokens * in_dim).map(|_| rng.next_f32()).collect();
    let ln_w: Vec<f32> = (0..in_dim).map(|_| 0.5 + 0.5 * rng.next_f32()).collect();
    let ln_b: Vec<f32> = (0..in_dim).map(|_| rng.next_scaled(0.3)).collect();
    let w: Vec<f32> = (0..out_dim * in_dim)
        .map(|_| rng.next_scaled(0.1))
        .collect();
    let bias: Vec<f32> = (0..out_dim).map(|_| rng.next_scaled(0.2)).collect();

    // Naive: full affine LN, then the plain GEMM.
    let normed = layer_norm(&x, &ln_w, &ln_b, 1e-6).expect("layer_norm");
    let naive = gemm(&normed, &w, &bias, in_dim, out_dim);

    // Folded: affine-free LN, then the GEMM with folded weight/bias.
    let (folded_w, folded_bias) =
        fold_ln_affine_into_gemm(&w, Some(&bias), &ln_w, &ln_b).expect("fold");
    let center = layer_norm(&x, &vec![1.0f32; in_dim], &vec![0.0f32; in_dim], 1e-6)
        .expect("affine-free layer_norm");
    let folded = gemm(&center, &folded_w, &folded_bias, in_dim, out_dim);

    assert_eq!(naive.len(), folded.len());
    let mut max_err = 0.0f32;
    for (a, b) in naive.iter().zip(folded.iter()) {
        max_err = max_err.max((a - b).abs());
    }
    assert!(
        max_err < 1e-4,
        "folded LN->GEMM diverges from naive LN->GEMM: max abs err {max_err:.3e}"
    );

    // Bias-less GEMMs fold the same way (bias' = W·ln_b only).
    let (folded_w0, folded_bias0) =
        fold_ln_affine_into_gemm(&w, None, &ln_w, &ln_b).expect("fold without bias");
    let naive0 = gemm(&normed, &w, &vec![0.0f32; out_dim], in_dim, out_dim);
    let folded0 = gemm(&center, &folded_w0, &folded_bias0, in_dim, out_dim);
    let max_err0 = naive0
        .iter()
        .zip(folded0.iter())
        .map(|(a, b)| (a - b).abs())
        .fold(0.0f32, f32::max);
    assert!(max_err0 < 1e-4, "bias-less fold err {max_err0:.3e}");
}

/// Merger branch-1 permutation fold: LN(hidden) BEFORE the 2x2 unshuffle —
/// naive (affine LN -> unshuffle -> plain GEMM) must match the folded path
/// (affine-free LN -> unshuffle -> GEMM with the unshuffle-permuted affine
/// folded into fc1), within 1e-4.
#[test]
fn merger_permutation_fold_matches_naive() {
    let mut rng = Xorshift::new(0x5EED_5EED_0002);
    let hidden = 8usize;
    let (grid_h, grid_w) = (4usize, 2usize); // 8 patch tokens -> 2 merged
    let tokens = grid_h * grid_w;
    let merged_tokens = (grid_h / 2) * (grid_w / 2);
    let in_dim = 4 * hidden;
    let fc1_out = 12usize;

    let features: Vec<f32> = (0..tokens * hidden).map(|_| rng.next_f32()).collect();
    let ln_w: Vec<f32> = (0..hidden).map(|_| 0.5 + 0.5 * rng.next_f32()).collect();
    let ln_b: Vec<f32> = (0..hidden).map(|_| rng.next_scaled(0.3)).collect();
    let fc1_w: Vec<f32> = (0..fc1_out * in_dim)
        .map(|_| rng.next_scaled(0.1))
        .collect();
    let fc1_b: Vec<f32> = (0..fc1_out).map(|_| rng.next_scaled(0.2)).collect();

    // Naive: affine LN over hidden, unshuffle, plain fc1 GEMM.
    let normed = layer_norm(&features, &ln_w, &ln_b, 1e-6).expect("layer_norm");
    let unshuffled = spatial_unshuffle_2x2(&normed, grid_h, grid_w, hidden).expect("unshuffle");
    let naive = gemm(&unshuffled, &fc1_w, &fc1_b, in_dim, fc1_out);

    // Folded: affine-free LN, unshuffle, GEMM with permuted-fold fc1.
    let (pw, pb) = permute_ln_affine_for_unshuffle(&ln_w, &ln_b);
    assert_eq!(pw.len(), in_dim);
    assert_eq!(pb.len(), in_dim);
    // The permutation must repeat the per-token affine once per source token
    // in (dy, dx) order: block s of the permuted vector is the token affine.
    for s in 0..4 {
        assert_eq!(
            &pw[s * hidden..(s + 1) * hidden],
            &ln_w[..],
            "perm block {s}"
        );
        assert_eq!(
            &pb[s * hidden..(s + 1) * hidden],
            &ln_b[..],
            "perm block {s}"
        );
    }
    let (folded_w, folded_bias) =
        fold_ln_affine_into_gemm(&fc1_w, Some(&fc1_b), &pw, &pb).expect("fold");

    let center = layer_norm(
        &features,
        &vec![1.0f32; hidden],
        &vec![0.0f32; hidden],
        1e-6,
    )
    .expect("affine-free layer_norm");
    let unshuffled_center =
        spatial_unshuffle_2x2(&center, grid_h, grid_w, hidden).expect("unshuffle");
    let folded = gemm(&unshuffled_center, &folded_w, &folded_bias, in_dim, fc1_out);

    assert_eq!(naive.len(), merged_tokens * fc1_out);
    let max_err = naive
        .iter()
        .zip(folded.iter())
        .map(|(a, b)| (a - b).abs())
        .fold(0.0f32, f32::max);
    assert!(
        max_err < 1e-4,
        "merger permutation fold diverges from naive: max abs err {max_err:.3e}"
    );
}

/// Temporal patch-embed fold: the folded `[hidden, ps*ps*3]` GEMM must match
/// the naive 5D conv (`PatchEmbed::forward`) on a random small image, within
/// 1e-3 (f32 summation order differs: the fold pre-sums the temporal pairs).
#[test]
fn temporal_patch_fold_matches_naive_conv() {
    let mut rng = Xorshift::new(0x00A1_1C0E_0003);
    let (hidden, in_ch, tps, ps) = (8usize, 3usize, 2usize, 8usize);
    let (h, w) = (32usize, 32usize); // 4x4 grid = 16 patches
    let n_patches = (h / ps) * (w / ps);

    let image: Vec<f32> = (0..in_ch * h * w).map(|_| rng.next_f32()).collect();
    let weight: Vec<f32> = (0..hidden * in_ch * tps * ps * ps)
        .map(|_| rng.next_scaled(0.02))
        .collect();
    let bias: Vec<f32> = (0..hidden).map(|_| rng.next_scaled(0.2)).collect();

    let pe = PatchEmbed {
        weight: weight.clone(),
        bias: bias.clone(),
        shape_row_major: vec![hidden, in_ch, tps, ps, ps],
        patch_size: ps,
        temporal_patch_size: tps,
        in_channels: in_ch,
        hidden_dim: hidden,
    };
    let (naive, grid_h, grid_w) = pe.forward(&image, h, w).expect("conv forward");

    // Folded path: shared patch extraction -> folded GEMM.
    let (patch_mat, eg_h, eg_w) =
        extract_patch_matrix(&image, h, w, ps, in_ch).expect("patch matrix");
    assert_eq!((eg_h, eg_w), (grid_h, grid_w));
    let folded_weight =
        fold_patch_embed_temporal(&weight, hidden, in_ch, tps, ps).expect("temporal fold");
    let folded = gemm(&patch_mat, &folded_weight, &bias, ps * ps * in_ch, hidden);

    assert_eq!(naive.len(), n_patches * hidden);
    let max_err = naive
        .iter()
        .zip(folded.iter())
        .map(|(a, b)| (a - b).abs())
        .fold(0.0f32, f32::max);
    assert!(
        max_err < 1e-3,
        "temporal fold diverges from naive conv: max abs err {max_err:.3e}"
    );
}

// Position-embed semantics: the tower bilinearly resamples the square
// position-embed table per image (pinned by
// tests/vision_pos_embed_interp_tests.rs alongside the CPU tower, which
// shares `bilinear_pos_embed_rows`).
