//! CPU-only unit tests for the vision tower's bilinear position-embed
//! interpolation. All expected taps, weights, and rows are
//! derived BY HAND from the HF formula
//! (`_interpolation_axis_taps_weights`, bilinear, `align_corners=True`):
//! `src = index * (side - 1) / max(size - 1, 1)`, taps `floor`, `floor + 1`
//! (border-clamped), weights the linear hat `(1 - |src - floor - offset|)`
//! clamped at zero.

use kokorin_encoder::vision::{
    bilinear_axis_taps, bilinear_pos_embed_rows, vision_num_grid_per_side,
};

#[test]
fn test_perfect_square_side_validation() {
    assert_eq!(vision_num_grid_per_side(2304).unwrap(), 48);
    assert_eq!(vision_num_grid_per_side(4).unwrap(), 2);
    assert_eq!(vision_num_grid_per_side(1).unwrap(), 1);
    // Non-squares fail loud — interpolation has no HF meaning there.
    assert!(vision_num_grid_per_side(3).is_err());
    assert!(vision_num_grid_per_side(0).is_err());
    assert!(vision_num_grid_per_side(5).is_err());
}

#[test]
fn test_axis_taps_identity_grid() {
    // Grid size == table side: src = index exactly -> weight 1 on the
    // diagonal tap, 0 on the neighbor.
    for i in 0usize..4 {
        let (taps, weights) = bilinear_axis_taps(i, 4, 4);
        assert_eq!(taps, [i, (i + 1).min(3)], "identity taps at {i}");
        assert_eq!(weights[0], 1.0, "identity weight at {i}");
        assert_eq!(weights[1], 0.0, "identity tail weight at {i}");
    }
}

#[test]
fn test_axis_taps_upsample_hand_derived() {
    // 4 target cells from a side-2 table: src = i * (2-1) / (4-1) = i/3.
    //   i=0: src 0     -> taps [0,1], w [1, 0]
    //   i=1: src 1/3   -> taps [0,1], w [2/3, 1/3]
    //   i=2: src 2/3   -> taps [0,1], w [1/3, 2/3]
    //   i=3: src 1     -> taps [1,1], w [1, 0]   (floor+1 border-clamped)
    let expected = [
        ([0usize, 1usize], [1.0f32, 0.0f32]),
        ([0, 1], [2.0 / 3.0, 1.0 / 3.0]),
        ([0, 1], [1.0 / 3.0, 2.0 / 3.0]),
        ([1, 1], [1.0, 0.0]),
    ];
    for (i, (taps, weights)) in expected.iter().enumerate() {
        let (got_taps, got_weights) = bilinear_axis_taps(i, 4, 2);
        assert_eq!(&got_taps, taps, "taps at {i}");
        for (g, e) in got_weights.iter().zip(weights.iter()) {
            assert!((g - e).abs() < 1e-6, "weight at {i}: {g} vs {e}");
        }
    }

    // Asymmetric larger-than-table axis: 5 cells from a side-3 table,
    // src = j * 2 / 4 = j/2:
    //   j=0: [0,1] w[1,0]; j=1: [0,1] w[.5,.5]; j=2: [1,2] w[1,0];
    //   j=3: [1,2] w[.5,.5]; j=4: [2,2] w[1,0].
    let expected = [
        ([0usize, 1usize], [1.0f32, 0.0f32]),
        ([0, 1], [0.5, 0.5]),
        ([1, 2], [1.0, 0.0]),
        ([1, 2], [0.5, 0.5]),
        ([2, 2], [1.0, 0.0]),
    ];
    for (j, (taps, weights)) in expected.iter().enumerate() {
        let (got_taps, got_weights) = bilinear_axis_taps(j, 5, 3);
        assert_eq!(&got_taps, taps, "taps at {j}");
        for (g, e) in got_weights.iter().zip(weights.iter()) {
            assert!((g - e).abs() < 1e-6, "weight at {j}: {g} vs {e}");
        }
    }

    // Single-cell target axis: src = i * (side-1) / max(1-1, 1) = 0 for i=0.
    let (taps, weights) = bilinear_axis_taps(0, 1, 3);
    assert_eq!(taps, [0, 1]);
    assert_eq!(weights, [1.0, 0.0]);
}

#[test]
fn test_bilinear_rows_identity_on_matching_grid() {
    // 2x2 table (rows 0..3, hidden 4, row k constant k): a 2x2 grid maps
    // corner-to-corner (align_corners), so patch (r,c) must get row 2r+c
    // unchanged.
    let hidden = 4usize;
    let table: Vec<f32> = (0..4usize)
        .flat_map(|k| vec![k as f32 * 10.0; hidden])
        .collect();
    let rows = bilinear_pos_embed_rows(&table, 2, 2, hidden).unwrap();
    assert_eq!(rows.len(), 4 * hidden);
    for k in 0..4usize {
        assert_eq!(
            &rows[k * hidden..(k + 1) * hidden],
            &table[k * hidden..(k + 1) * hidden],
            "identity grid must reproduce table row {k}"
        );
    }
}

#[test]
fn test_bilinear_rows_upsample_hand_derived() {
    // 2x2 table, hidden 4, row k constant value k (k = 2h + w, row-major
    // h-then-w — verified against HF's `h_tap * side + w_tap` index math).
    // Patch (r,c) value = Σ wh[a]·ww[b]·T(2·htap[a] + wtap[b]).
    let hidden = 4usize;
    let table: Vec<f32> = (0..4usize).flat_map(|k| vec![k as f32; hidden]).collect();

    // 4x4 grid: src(i) = i/3 per axis (taps as in the axis test above).
    // Hand-derived value for patch (r=1, c=2):
    //   h: taps [0,1] w [2/3, 1/3]; w: taps [0,1] w [1/3, 2/3]
    //   value = (2/3)(1/3)·T(0) + (2/3)(2/3)·T(1) + (1/3)(1/3)·T(2) + (1/3)(2/3)·T(3)
    //         = 0 + 4/9 + 2/9 + 6/9 = 4/3
    let rows = bilinear_pos_embed_rows(&table, 4, 4, hidden).unwrap();
    assert_eq!(rows.len(), 16 * hidden);
    let expected_12 = 4.0f32 / 3.0;
    for d in 0..hidden {
        let got = rows[6 * hidden + d]; // patch 6 = (row 1, col 2) raster
        assert!(
            (got - expected_12).abs() < 1e-6,
            "patch (1,2) dim {d}: {got} vs {expected_12}"
        );
    }
    // Corners are exact table rows (align_corners maps corner to corner).
    for (patch, k) in [(0usize, 0usize), (3, 1), (12, 2), (15, 3)] {
        for d in 0..hidden {
            assert_eq!(rows[patch * hidden + d], k as f32, "corner patch {patch}");
        }
    }

    // Asymmetric larger-than-table case: side-3 table (9 rows, T(k) = k,
    // k = 3h + w row-major) resampled to a 2x5 grid:
    //   h axis: src = i·2/1 = 2i -> i=0 taps [0,1] w[1,0]; i=1 taps [2,2] w[1,0]
    //   w axis: src = j·2/4 = j/2 (taps as in the axis test above)
    //   patch (1, 3): w taps [1,2] w [.5,.5] -> value = 0.5·T(3·2+1) + 0.5·T(3·2+2)
    //                 = (7 + 8)/2 = 7.5
    let table3: Vec<f32> = (0..9usize).flat_map(|k| vec![k as f32; hidden]).collect();
    let rows25 = bilinear_pos_embed_rows(&table3, 2, 5, hidden).unwrap();
    assert_eq!(rows25.len(), 10 * hidden);
    for d in 0..hidden {
        let got = rows25[(5 + 3) * hidden + d];
        assert!(
            (got - 7.5).abs() < 1e-6,
            "patch (1,3) of 2x5 grid dim {d}: {got} vs 7.5"
        );
    }
    // Grid corners still map corner-to-corner: (0,0) -> T(0), (0,4) ->
    // T(0·3+2) = T(2) (h axis is identity at i=0, w endpoint j=4 is exactly
    // table column 2).
    for d in 0..hidden {
        assert_eq!(rows25[d], 0.0, "corner (0,0)");
        assert_eq!(rows25[4 * hidden + d], 2.0, "corner (0,4) -> T(2)");
    }
}

#[test]
fn test_bilinear_rows_fail_loud() {
    let hidden = 2usize;
    // Ragged (non-square) table must fail loud.
    assert!(bilinear_pos_embed_rows(&vec![0.0; 3 * hidden], 2, 2, hidden).is_err());
    // Row length not a multiple of hidden must fail loud.
    assert!(bilinear_pos_embed_rows(&[0.0; 4], 2, 2, 3).is_err());
    // Empty grids fail loud.
    assert!(bilinear_pos_embed_rows(&vec![0.0; 4 * hidden], 0, 2, hidden).is_err());
    assert!(bilinear_pos_embed_rows(&vec![0.0; 4 * hidden], 2, 0, hidden).is_err());
}
