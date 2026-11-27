//! Prefix KV-cache decode planning.
//!
//! The joint sequence `[text, ref-1, …, target]` is block-causal and the
//! prefix rows (text + condition images) modulate from the fixed `t = 0`
//! row, so every layer's post-qk-norm + post-RoPE K/V for the prefix rows is
//! step-invariant. Step 1 (PREFILL) runs the full sequence exactly like the
//! uncached path and copies each block's prefix K/V rows into a persistent
//! per-layer cache; steps 2..N (DECODE) compute the target rows only and
//! run the existing materialized attention over the full key set with the
//! prefix head of the Kᵀ/V staging filled from the cache.
//!
//! This module holds the pure, CPU-testable pieces: the rebased decode tile
//! plan, the cache byte accounting, and the fail-loud gating message
//! (never a silent fallback).

use crate::error::DitError;
use kokorin_backend::{build_attn_tiles, AttnBand, AttnTileRange, ATTN_BQ, ATTN_TILE_BYTES};

/// bf16 bytes of the per-layer prefix K/V cache: one K and one V buffer of
/// `prefix_rows × hidden_dim` bf16 values per transformer block.
///
/// Reference class, 2 refs (`prefix_rows = 8256`, `hidden_dim = 4096`,
/// 32 blocks): 32 × 8256 × 4096 × 2 × 2 = 4.03 GiB.
pub fn kv_cache_bytes(num_layers: usize, prefix_rows: usize, hidden_dim: usize) -> usize {
    num_layers * prefix_rows * hidden_dim * 2 * std::mem::size_of::<half::bf16>()
}

/// The loud, actionable gate error for a cache that does not fit residency.
/// Names the knob that turns the cache off — a bf16
/// residency plus the cache does not fit the 16 GiB class, and the only
/// supported alternative is running without it.
pub fn kv_cache_vram_error(need_bytes: usize, free_bytes: usize) -> String {
    let gib = |b: usize| b as f64 / (1024.0 * 1024.0 * 1024.0);
    format!(
        "runtime.use_kv_cache = true needs {:.2} GiB of VRAM for the prefix KV cache \
         (on top of weights and step scratch) but only {:.2} GiB is free. \
         Set `runtime.use_kv_cache = false` in config.toml to run without the cache.",
        gib(need_bytes),
        gib(free_bytes),
    )
}

/// The loud, actionable gate error for a `host_pinned` cache that does not
/// fit host RAM: same convention as [`kv_cache_vram_error`] — names the knob
/// that falls back and the side that was short.
pub fn kv_cache_host_gate_error(need_gib: f64, avail_gib: f64) -> String {
    format!(
        "runtime.kv_cache_storage = \"host_pinned\" needs {need_gib:.2} GiB of pinned host RAM \
         for the prefix KV cache but only {avail_gib:.2} GiB of MemAvailable is free. \
         Set `runtime.kv_cache_storage = \"device\"` in config.toml to keep the cache in VRAM \
         (gated by the denoise phase's free VRAM instead), or shrink the reference footprint \
         via runtime.output_resolution."
    )
}

/// Rebased tile table + band index for the DECODE steps: tiles covering the
/// target rows only, with `q_start` rebased to compacted-row coordinates
/// (local row `i` ⇔ global row `prefix_len + i`) and every other field —
/// mode, `q_rows`, and the GLOBAL key bound `u_hi` — unchanged, so the
/// softmax and flash kernels see exactly the bounds the uncached path sees.
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct KvDecodePlan {
    pub tiles: Vec<AttnTileRange>,
    pub bands: Vec<AttnBand>,
    /// Global first row of the decode (== `prefix_len` when the plan is
    /// non-empty); carried so the caller can sanity-check the geometry.
    pub prefix_len: usize,
    /// Global sequence length the plan was built for.
    pub seq_len: usize,
}

/// Builds the decode tile plan for the target rows.
///
/// The target image is the LAST contiguous block of the joint sequence
/// (local row `i` ⇔ global row `prefix_len + i`), so the plan is the tile
/// table of a standalone `target_rows`-row image block — the same
/// `build_attn_tiles` banding the uncached path uses (bands of `band_rows`
/// query rows, tiles of at most `ATTN_BQ`) — with every tile's GLOBAL key
/// bound lifted to `seq_len`: target rows attend to all keys, prefix keys
/// included. `q_start` stays in compacted-row coordinates; mode and `q_rows`
/// are untouched.
pub fn build_decode_plan(
    prefix_len: usize,
    target_rows: usize,
    band_rows: usize,
    seq_len: usize,
) -> Result<KvDecodePlan, DitError> {
    if target_rows == 0 || prefix_len + target_rows != seq_len {
        return Err(DitError::InvalidShape(format!(
            "decode tile plan: prefix {prefix_len} + target {target_rows} must equal the \
             sequence length {seq_len} with a non-empty target block"
        )));
    }
    // One contiguous image block: contiguous ids, image-mode tiles, tiles
    // never split across blocks. `u_hi` comes out LOCAL (the block end) and
    // is lifted to the global sequence length below — the softmax and flash
    // kernels index KEYS globally.
    let ids = vec![0i32; target_rows];
    let mut plan = build_attn_tiles(&ids, band_rows, ATTN_BQ);
    for tile in plan.tiles.iter_mut() {
        debug_assert_eq!(tile.mode, kokorin_backend::ATTN_MODE_IMAGE);
        tile.u_hi = seq_len as i32;
    }
    for band in plan.bands.iter_mut() {
        band.width = seq_len as u32;
    }
    Ok(KvDecodePlan {
        tiles: plan.tiles,
        bands: plan.bands,
        prefix_len,
        seq_len,
    })
}

/// Serializes the decode tile table for the device upload (same 16-byte
/// record form as the full-sequence table).
pub fn decode_plan_bytes(plan: &KvDecodePlan) -> Vec<u8> {
    plan.tiles.iter().flat_map(|t| t.to_le_bytes()).collect()
}

/// Element length of a serialized decode tile table (device upload sizing).
pub fn decode_plan_tile_count(plan: &KvDecodePlan) -> usize {
    plan.tiles.len() * ATTN_TILE_BYTES
}

#[cfg(test)]
mod tests {
    use super::*;
    use kokorin_backend::ATTN_MODE_IMAGE;

    #[test]
    fn decode_plan_rebases_target_tiles_and_lifts_the_key_bound() {
        // Reference decode geometry: prefix 7 (3 text + 4 ref rows), target
        // 4 rows, T = 11.
        let plan = build_decode_plan(7, 4, 127, 11).expect("decode plan");
        assert_eq!(plan.tiles.len(), 1, "4 target rows fit one BQ=64 tile");
        let tile = plan.tiles[0];
        assert_eq!(tile.q_start, 0, "local coordinates start at the prefix");
        assert_eq!(tile.q_rows, 4);
        assert_eq!(tile.mode, ATTN_MODE_IMAGE);
        assert_eq!(tile.u_hi, 11, "the key bound is GLOBAL (full sequence)");
        assert_eq!(plan.bands.len(), 1);
        assert_eq!(plan.bands[0].start_row, 0);
        assert_eq!(plan.bands[0].rows, 4);
        assert_eq!(plan.bands[0].width, 11);
        assert_eq!(plan.bands[0].tile_offset, 0);
        assert_eq!(plan.bands[0].tile_count, 1);
    }

    #[test]
    fn decode_plan_bands_match_the_uncached_banding() {
        // 300-row target block: the same 127-row band grid the uncached path
        // builds, with 64-row query tiles inside each band.
        let plan = build_decode_plan(2, 300, 127, 302).expect("decode plan");
        let covered: u32 = plan.bands.iter().map(|b| b.rows).sum();
        assert_eq!(covered, 300);
        assert_eq!(plan.bands.len(), 3); // ceil(300 / 127)
        for band in &plan.bands {
            assert!(band.rows <= 127);
            assert_eq!(band.width, 302, "every target band sees the full sequence");
            let tile_rows: i32 = plan.tiles[band.tile_offset..band.tile_offset + band.tile_count]
                .iter()
                .map(|t| t.q_rows)
                .sum();
            assert_eq!(tile_rows as u32, band.rows, "tiles tile the band exactly");
            let first = &plan.tiles[band.tile_offset];
            assert_eq!(first.q_start, band.start_row as i32);
            assert!(
                plan.tiles[band.tile_offset..band.tile_offset + band.tile_count]
                    .iter()
                    .all(|t| t.u_hi == 302)
            );
        }
        assert_eq!(plan.bands[0].start_row, 0);
        assert_eq!(plan.bands[1].start_row, 127);
        assert_eq!(plan.bands[2].start_row, 254);
        assert_eq!(plan.bands[2].rows, 46);
    }

    #[test]
    fn decode_plan_bands_match_the_full_plan_shapes_at_the_reference_class() {
        // 2-ref geometry: 64 text + 2 x 4096 ref rows + 3952 target rows,
        // T = 12208. The decode band grid (127-row chunks over the target
        // rows) mostly reuses the band SHAPES the uncached path launches
        // over the target region — full-width 127-row bands — but the
        // ragged tails do NOT match (decode tail 3952 % 127 = 15 rows vs the
        // uncached run's 16-row joint tail and its 45-row img_in tail), so
        // those (rows, width, k) GEMM plans are new and hipBLASLt plan
        // identity is NOT structural. Bit-exactness is an empirical,
        // test-enforced property: the m-invariance / no-split-k behavior
        // observed on gfx1201 makes the cached decode
        // bit-identical, verified by
        // test_gpu_kv_cache_decode_bitexact_vs_uncached / _q8_resident and
        // gated at release by
        // test_gpu_kv_cache_real_weights_bitexact_2refs.
        let mut ids = vec![-1i32; 64];
        ids.extend(std::iter::repeat_n(0, 4096));
        ids.extend(std::iter::repeat_n(1, 4096));
        ids.extend(std::iter::repeat_n(2, 3952));
        let full = kokorin_backend::build_attn_tiles(&ids, 127, ATTN_BQ);
        assert_eq!(full.bands.len(), 97); // ceil(12208 / 127)
                                          // Target-region bands of the uncached plan: full width, 127 rows
                                          // each except the ragged tail (12208 % 127 == 16).
        let target_bands: Vec<&kokorin_backend::AttnBand> = full
            .bands
            .iter()
            .skip(65) // bands 0..65 cover text + refs (band 65 straddles)
            .collect();
        assert!(target_bands[1..].iter().all(|b| b.width == 12208));

        let plan = build_decode_plan(8256, 3952, 127, 12208).expect("decode plan");
        assert_eq!(plan.bands.len(), 32); // ceil(3952 / 127)
        assert!(plan.bands.iter().all(|b| b.width == 12208));
        assert!(plan.bands[..31].iter().all(|b| b.rows == 127));
        assert_eq!(plan.bands[31].rows, 3952 - 31 * 127);
        // The straddling band of the uncached grid runs 127 rows (one prefix
        // row inside); the decode grid's bands are all 127-row shapes too,
        // so every QK/PV plan shape already exists in the uncached run.
        assert_eq!(full.bands[65].rows, 127);
    }

    #[test]
    fn decode_plan_rejects_impossible_geometries() {
        let err = build_decode_plan(7, 0, 127, 11).expect_err("empty target rejected");
        assert!(
            err.to_string().contains("must equal the sequence length"),
            "{err}"
        );
        let err = build_decode_plan(7, 5, 127, 11).expect_err("mismatched sums rejected");
        assert!(
            err.to_string().contains("must equal the sequence length"),
            "{err}"
        );
    }

    #[test]
    fn decode_plan_bytes_round_trip_len() {
        let plan = build_decode_plan(7, 4, 127, 11).expect("decode plan");
        let bytes = decode_plan_bytes(&plan);
        assert_eq!(bytes.len(), decode_plan_tile_count(&plan));
        assert_eq!(bytes.len(), plan.tiles.len() * ATTN_TILE_BYTES);
    }

    #[test]
    fn kv_cache_bytes_matches_the_reference_class() {
        // 32 layers x 8256 prefix rows x 4096 hidden x (K + V) x 2 bytes.
        let expected = 32usize * 8256 * 4096 * 2 * 2;
        assert_eq!(kv_cache_bytes(32, 8256, 4096), expected);
        assert_eq!(
            (kv_cache_bytes(32, 8256, 4096) as f64 / (1024.0 * 1024.0 * 1024.0) * 100.0).round()
                / 100.0,
            4.03
        );
        assert_eq!(kv_cache_bytes(2, 7, 128), 2 * 7 * 128 * 2 * 2);
    }

    #[test]
    fn vram_error_names_the_knob_and_both_sides() {
        let msg = kv_cache_vram_error(4_325_253_120, 1_500_000_000);
        assert!(msg.contains("runtime.use_kv_cache = true"), "{msg}");
        assert!(msg.contains("runtime.use_kv_cache = false"), "{msg}");
        assert!(msg.contains("4.03 GiB"), "{msg}");
        assert!(msg.contains("1.40 GiB"), "{msg}");
    }

    #[test]
    fn host_gate_error_names_the_storage_knob_and_both_sides() {
        let msg = kv_cache_host_gate_error(8.13, 3.5);
        assert!(
            msg.contains("runtime.kv_cache_storage = \"host_pinned\""),
            "{msg}"
        );
        assert!(
            msg.contains("runtime.kv_cache_storage = \"device\""),
            "{msg}"
        );
        assert!(msg.contains("8.13 GiB"), "{msg}");
        assert!(msg.contains("3.50 GiB"), "{msg}");
    }
}
