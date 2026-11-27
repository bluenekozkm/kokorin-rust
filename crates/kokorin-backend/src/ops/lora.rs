use crate::ops::requant::{Q8_0_BLOCK_BYTES, Q8_0_BLOCK_ELEMS};
use half::f16;

/// CPU reference Q8_0 requantization of an f32 staging band, the scalar
/// oracle for [`requant_q8_band`](crate::ops::requant_q8_band).
///
/// `values` is a row-major band `[band_rows, cols]`; output is the packed
/// GGUF Q8_0 superblock stream for those rows, `values.len() / 32` blocks of
/// [`Q8_0_BLOCK_BYTES`] bytes each (blocks group [`Q8_0_BLOCK_ELEMS`]
/// elements along `cols`, never straddling rows since `cols` is a multiple
/// of 32). Per block: `d = amax / 127` (`1.0` when all-zero) stored as f16
/// little-endian, codes `round(x / d)` clamped to `[-127, 127]` — the exact
/// convention of the repo's Q8_0 decoders (`dequant_blocks` in kokorin-gguf,
/// `dequant_q8_0_kernel` on GPU), so a `dequant(requant(w))` round-trip
/// lands within half a quantization step plus the f16 storage rounding of
/// the scale.
///
/// # Panics
///
/// Fails loud when `cols` is not a positive multiple of the Q8_0 block size
/// or `values` is not a whole number of `cols` rows.
pub fn requant_q8_f32_cpu(values: &[f32], cols: usize) -> Vec<u8> {
    assert!(
        cols > 0 && cols.is_multiple_of(Q8_0_BLOCK_ELEMS),
        "requant_q8_f32_cpu requires cols to be a positive multiple of the Q8_0 block size {Q8_0_BLOCK_ELEMS}, got {cols}"
    );
    assert_eq!(
        values.len() % cols,
        0,
        "requant_q8_f32_cpu staging must be whole rows of {cols}, got {} elements",
        values.len()
    );

    let mut out = Vec::with_capacity(values.len() / Q8_0_BLOCK_ELEMS * Q8_0_BLOCK_BYTES);
    for block in values.as_chunks::<Q8_0_BLOCK_ELEMS>().0 {
        let max_abs = block.iter().fold(0.0f32, |m, v| m.max(v.abs()));
        let scale = if max_abs == 0.0 { 1.0 } else { max_abs / 127.0 };
        out.extend_from_slice(&f16::from_f32(scale).to_le_bytes());
        for &v in block.iter() {
            let q = (v / scale).round().clamp(-127.0, 127.0);
            out.push(q as i8 as u8);
        }
    }
    out
}
