//! Host-side flash-attention tile precompute.
//!
//! The joint sequence layout is constant per job: `[text rows (id -1)]`
//! `[condition image blocks]` `[target block]`, contiguous, target ending at
//! `seq_len`. With the confirmed block-causal predicate
//! `(q >= k) || same_image_block`, a query tile's allowed key set is always a
//! dense prefix `[0, u_hi)` plus (for text tiles) a causal triangle — there is
//! no rectangle mask anywhere, so production runs the kernel inner loop with
//! zero predicate work (`key_valid == null`, image tiles `mode == 0`).
//!
//! The table is built once per job from `image_ids` and stays device-resident
//! for all 32 blocks x 40 sampling steps.

use crate::tile::BAND_MIN_RESOLUTION;

/// Head dimension the WMMA flash kernel is compiled for (gfx1201, bf16).
pub const ATTN_HEAD_DIM: usize = 128;
/// Query rows per workgroup tile (`KFLASH_BQ` in the shim kernel).
///
/// 64 rows per tile: four waves of 16 rows share one Q tile (16 KB LDS)
/// instead of two waves of 16 rows on a 32-row tile, which halves the Q restage
/// traffic and the number of tile launches per band. `KFLASH_BQ` in the shim
/// must match this value.
pub const ATTN_BQ: usize = 64;
/// Size of one `AttnTileRange` record in bytes (must match the shim struct).
pub const ATTN_TILE_BYTES: usize = 16;

/// Image tile: dense key prefix `[0, u_hi)`, no per-element predicate.
pub const ATTN_MODE_IMAGE: i32 = 0;
/// Text tile: dense prefix `[0, q_start)` plus the causal triangle.
pub const ATTN_MODE_TEXT: i32 = 1;
/// Full-predicate fallback for non-contiguous image ids (never emitted by
/// `build_attn_tiles` for the confirmed contiguous layout; kernel implements
/// the original `(q >= k) || same_image` predicate over `[0, num_tokens)`).
pub const ATTN_MODE_FULL: i32 = 2;

/// One query tile; `repr(C)` layout pinned to `AttnTileRange` in
/// `src/kernels/kokorin_hip.cpp` (4 x `i32`, 16 bytes).
#[repr(C)]
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct AttnTileRange {
    /// Dense key upper bound, exclusive (modes 0/1); unused in mode 2.
    pub u_hi: i32,
    /// Absolute index of the tile's first query row.
    pub q_start: i32,
    /// Query rows in this tile (<= `ATTN_BQ`).
    pub q_rows: i32,
    /// One of [`ATTN_MODE_IMAGE`], [`ATTN_MODE_TEXT`], [`ATTN_MODE_FULL`].
    pub mode: i32,
}

impl AttnTileRange {
    /// Little-endian byte form for the device upload.
    pub fn to_le_bytes(&self) -> [u8; ATTN_TILE_BYTES] {
        let mut out = [0u8; ATTN_TILE_BYTES];
        out[0..4].copy_from_slice(&self.u_hi.to_le_bytes());
        out[4..8].copy_from_slice(&self.q_start.to_le_bytes());
        out[8..12].copy_from_slice(&self.q_rows.to_le_bytes());
        out[12..16].copy_from_slice(&self.mode.to_le_bytes());
        out
    }
}

/// One query band: the flash kernel launch unit (rows < `BAND_MIN_RESOLUTION`).
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct AttnBand {
    /// First joint-sequence row of the band.
    pub start_row: u32,
    /// Rows covered by the band (<= `band_rows` < 128).
    pub rows: u32,
    /// Index of this band's first tile in the flat tile vec.
    pub tile_offset: usize,
    /// Number of tiles belonging to this band.
    pub tile_count: usize,
    /// Max allowed-key bound over the band's tiles (mode 0: `u_hi`, mode 1:
    /// `q_start + q_rows`, mode 2: `image_ids.len()`). The materialised
    /// attention path sizes its S/P scratch columns per band with this; the
    /// flash kernel ignores it.
    pub width: u32,
}

/// Flat tile table plus the band index that slices it, built once per job.
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct AttnTilePlan {
    pub tiles: Vec<AttnTileRange>,
    pub bands: Vec<AttnBand>,
}

/// Returns `true` when every `image_ids` entry `>= 0` occupies exactly one
/// contiguous interval — the layout contract the dense-prefix modes rely on.
fn ids_contiguous(image_ids: &[i32]) -> bool {
    let mut seen: Vec<i32> = Vec::new();
    let mut prev: Option<i32> = None;
    for &id in image_ids {
        if id < 0 {
            continue;
        }
        if prev != Some(id) {
            if seen.contains(&id) {
                return false;
            }
            seen.push(id);
            prev = Some(id);
        }
    }
    true
}

/// Builds the flash tile table from the joint `image_ids`.
///
/// * `band_rows` — rows per kernel launch (the DiT `GEMM_BAND_ROWS`, 127).
///   Must be `< BAND_MIN_RESOLUTION`; the launcher rejects larger bands.
/// * `bq` — rows per query tile (`ATTN_BQ`).
///
/// Tiles never straddle a text/image or image-block boundary in modes 0/1;
/// a non-contiguous `image_ids` (future layout change) degrades the whole
/// plan to mode 2, which the kernel evaluates with the original predicate.
pub fn build_attn_tiles(image_ids: &[i32], band_rows: usize, bq: usize) -> AttnTilePlan {
    assert!(band_rows > 0, "band_rows must be positive");
    assert!(
        band_rows < BAND_MIN_RESOLUTION as usize,
        "band rows must stay < BAND_MIN_RESOLUTION"
    );
    assert!(bq > 0 && bq <= band_rows, "bq must be in 1..=band_rows");

    let n = image_ids.len();
    let fallback = !ids_contiguous(image_ids);
    let mut tiles: Vec<AttnTileRange> = Vec::new();
    let mut bands: Vec<AttnBand> = Vec::new();

    let mut band_start = 0usize;
    while band_start < n {
        let band_len = band_rows.min(n - band_start);
        let tile_offset = tiles.len();
        let mut o = 0usize;
        while o < band_len {
            let qs = band_start + o;
            let id = image_ids[qs];
            let mut rows = bq.min(band_len - o);
            if !fallback && rows > 1 {
                // Never straddle a text/image boundary inside a tile.
                while rows > 1 {
                    let last = image_ids[qs + rows - 1];
                    let last_ok = if id < 0 { last < 0 } else { last == id };
                    if last_ok {
                        break;
                    }
                    rows -= 1;
                }
            }
            let (mode, u_hi) = if fallback {
                (ATTN_MODE_FULL, qs as i32)
            } else if id < 0 {
                // Text tile: dense [0, qs) + causal triangle within the tile.
                (ATTN_MODE_TEXT, qs as i32)
            } else {
                // Image tile: dense [0, block_end) (same-image forward rows
                // and all causally-earlier rows; later blocks are masked).
                let mut e = qs + 1;
                while e < n && image_ids[e] == id {
                    e += 1;
                }
                (ATTN_MODE_IMAGE, e as i32)
            };
            tiles.push(AttnTileRange {
                u_hi,
                q_start: qs as i32,
                q_rows: rows as i32,
                mode,
            });
            o += rows;
        }
        bands.push(AttnBand {
            start_row: band_start as u32,
            rows: band_len as u32,
            tile_offset,
            tile_count: tiles.len() - tile_offset,
            width: tiles[tile_offset..]
                .iter()
                .map(|t| {
                    if t.mode == ATTN_MODE_TEXT {
                        // Dense [0, q_start) + causal triangle inside the tile.
                        (t.q_start + t.q_rows) as u32
                    } else if t.mode == ATTN_MODE_IMAGE {
                        t.u_hi as u32
                    } else {
                        n as u32
                    }
                })
                .max()
                .unwrap_or(0),
        });
        band_start += band_len;
    }
    AttnTilePlan { tiles, bands }
}

/// Serializes the tile table for the device upload (16 bytes per tile).
pub fn tile_plan_bytes(plan: &AttnTilePlan) -> Vec<u8> {
    plan.tiles.iter().flat_map(|t| t.to_le_bytes()).collect()
}

#[cfg(test)]
mod tests {
    use super::*;

    fn ids(text: usize, blocks: &[usize]) -> Vec<i32> {
        let mut v = vec![-1i32; text];
        for (i, len) in blocks.iter().enumerate() {
            v.extend(std::iter::repeat_n(i as i32 + 1, *len));
        }
        v
    }

    #[test]
    fn reference_layout_modes_and_prefixes() {
        // 64 text rows + one 3952-row target block, T = 4016 (reference class).
        let plan = build_attn_tiles(&ids(64, &[3952]), 127, ATTN_BQ);
        assert_eq!(plan.bands.len(), 32); // ceil(4016 / 127)
        let covered: u32 = plan.bands.iter().map(|b| b.rows).sum();
        assert_eq!(covered, 4016);
        for b in &plan.bands {
            assert!(b.rows < BAND_MIN_RESOLUTION);
            let sum: i32 = plan.tiles[b.tile_offset..b.tile_offset + b.tile_count]
                .iter()
                .map(|t| t.q_rows)
                .sum();
            assert_eq!(sum as u32, b.rows);
        }
        // Text tiles: mode 1, u_hi = q_start. Image tiles: mode 0, u_hi = T.
        for t in &plan.tiles {
            if t.q_start < 64 {
                assert_eq!(t.mode, ATTN_MODE_TEXT);
                assert_eq!(t.u_hi, t.q_start);
            } else {
                assert_eq!(t.mode, ATTN_MODE_IMAGE);
                assert_eq!(t.u_hi, 4016);
            }
        }
    }

    #[test]
    fn tiles_never_straddle_boundaries() {
        // Text block ends mid-band; cond blocks straddle band boundaries.
        let all = ids(64, &[37, 400, 3500]);
        let plan = build_attn_tiles(&all, 127, ATTN_BQ);
        for t in &plan.tiles {
            assert!(t.q_rows >= 1 && t.q_rows <= ATTN_BQ as i32);
            let qs = t.q_start as usize;
            let rows = t.q_rows as usize;
            if t.mode == ATTN_MODE_TEXT {
                assert!(all[qs..qs + rows].iter().all(|&v| v < 0));
                assert_eq!(t.u_hi, t.q_start);
            } else {
                let id = all[qs];
                assert!(id >= 0);
                assert!(all[qs..qs + rows].iter().all(|&v| v == id));
                let block_end = qs + all[qs..].iter().take_while(|&&v| v == id).count();
                assert_eq!(t.u_hi as usize, block_end);
            }
        }
    }

    #[test]
    fn image_block_spanning_bands_keeps_block_end() {
        // One image block from row 50 to 300: tiles in different bands share
        // the same dense upper bound u_hi = 300 (forward same-image rows).
        let mut v = vec![-1i32; 50];
        v.extend(std::iter::repeat_n(1, 250));
        let plan = build_attn_tiles(&v, 127, ATTN_BQ);
        for t in plan.tiles.iter().filter(|t| t.mode == ATTN_MODE_IMAGE) {
            assert_eq!(t.u_hi, 300);
        }
    }

    #[test]
    fn band_tail_is_bounded() {
        let plan = build_attn_tiles(&ids(0, &[256]), 127, ATTN_BQ);
        assert_eq!(plan.bands.len(), 3);
        assert_eq!(plan.bands[0].rows, 127);
        assert_eq!(plan.bands[2].start_row, 254);
        assert_eq!(plan.bands[2].rows, 2);
    }

    #[test]
    fn non_contiguous_ids_degrade_to_full_predicate() {
        let plan = build_attn_tiles(&[1, 1, 2, 1], 127, ATTN_BQ);
        assert!(plan.tiles.iter().all(|t| t.mode == ATTN_MODE_FULL));
        let covered: u32 = plan.bands.iter().map(|b| b.rows).sum();
        assert_eq!(covered, 4);
    }

    #[test]
    fn band_width_covers_the_band_s_key_bounds() {
        // Production layout: every band contains target-image rows, so the
        // materialised S/P width is the full sequence for all 32 bands.
        let plan = build_attn_tiles(&ids(64, &[3952]), 127, ATTN_BQ);
        assert_eq!(plan.bands.len(), 32);
        assert!(plan.bands.iter().all(|b| b.width == 4016));

        // Pure-causal (all text): a band's width is its last allowed key + 1.
        let plan = build_attn_tiles(&ids(256, &[]), 127, ATTN_BQ);
        for b in &plan.bands {
            assert_eq!(b.width, b.start_row + b.rows);
        }

        // Two condition blocks: bands inside block 1 stop at its end; the
        // straddling band takes the max of both blocks' bounds.
        let all = ids(16, &[100, 140]);
        let plan = build_attn_tiles(&all, 127, ATTN_BQ);
        // Band 0 (rows 0..126): text (16) + block 1 (rows 16..116) + block 2
        // (rows 116..126) -> max(116, 256).
        assert_eq!(plan.bands[0].width, 256);
        // Band 1 (rows 127..253): entirely block 2 -> 256.
        assert_eq!(plan.bands[1].width, 256);
        // A band fully inside block 1 alone does not exist here (block 1 is
        // shorter than a band), so cover that with a longer block.
        let all = ids(4, &[300, 100]);
        let plan = build_attn_tiles(&all, 127, ATTN_BQ);
        assert_eq!(plan.bands[0].width, 304); // text 4 + block 1 rows 4..304
        assert_eq!(plan.bands[1].width, 304); // still inside block 1
    }

    #[test]
    fn tile_bytes_match_c_abi() {
        let t = AttnTileRange {
            u_hi: 4016,
            q_start: 127,
            q_rows: 32,
            mode: 0,
        };
        let b = t.to_le_bytes();
        assert_eq!(b.len(), ATTN_TILE_BYTES);
        assert_eq!(&b[0..4], &4016i32.to_le_bytes());
        assert_eq!(&b[12..16], &0i32.to_le_bytes());
    }
}
