//! Pure-CPU dequantization, dispatched per-tensor on the GGML dtype read
//! from GGUF metadata.
//!
//! Semantics: every path produces f32 with
//! IEEE arithmetic — f16 scales convert to f32 exactly, and all products
//! and sums are computed in f32. This is llama.cpp CPU semantics and the
//! reference the parity hashes are computed against; it intentionally
//! differs from ComfyUI-GGUF's default torch dtype promotion (f16), which
//! rounds intermediate products.
//!
//! K-quant block layouts (QK_K = 256, K_SCALE_SIZE = 12, 6-bit scale
//! packing) are ported from ComfyUI-GGUF `dequant.py` (Apache-2.0,
//! © City96), the designated reference implementation.

use crate::dtype::GgmlDType;
use crate::error::Error;
use crate::reader::GgufTensor;
use half::f16;
use std::collections::HashMap;
use std::sync::{Arc, RwLock};

/// Handler for dequantizing packed blocks of a quantized tensor format to f32.
pub trait DequantHandler: Send + Sync {
    /// Element count per block and byte count per block: `(elements_per_block, bytes_per_block)`.
    fn block_geometry(&self) -> (u64, u64);

    /// Dequantize whole blocks from `bytes` into `out`.
    ///
    /// Preconditions:
    /// - `bytes.len()` is a non-zero multiple of `bytes_per_block`.
    /// - `out.len() == (bytes.len() / bytes_per_block) * elements_per_block`.
    fn dequant_blocks(&self, bytes: &[u8], out: &mut [f32]);
}

/// A registry for custom dequantization handlers.
#[derive(Default, Clone)]
pub struct DequantRegistry {
    handlers: HashMap<GgmlDType, Arc<dyn DequantHandler>>,
}

impl DequantRegistry {
    pub fn new() -> Self {
        Self::default()
    }

    pub fn register<H: DequantHandler + 'static>(&mut self, dtype: GgmlDType, handler: H) {
        self.handlers.insert(dtype, Arc::new(handler));
    }

    pub fn unregister(&mut self, dtype: GgmlDType) -> bool {
        self.handlers.remove(&dtype).is_some()
    }

    pub fn contains(&self, dtype: GgmlDType) -> bool {
        self.handlers.contains_key(&dtype)
    }

    pub fn get(&self, dtype: GgmlDType) -> Option<Arc<dyn DequantHandler>> {
        self.handlers.get(&dtype).cloned()
    }
}

static GLOBAL_REGISTRY: RwLock<Option<DequantRegistry>> = RwLock::new(None);

/// Register a custom dequantization handler in the global registry.
pub fn register_dequant_handler<H: DequantHandler + 'static>(dtype: GgmlDType, handler: H) {
    let mut guard = GLOBAL_REGISTRY
        .write()
        .expect("dequant registry lock poisoned");
    let reg = guard.get_or_insert_with(DequantRegistry::new);
    reg.register(dtype, handler);
}

/// Unregister a custom dequantization handler from the global registry.
pub fn unregister_dequant_handler(dtype: GgmlDType) -> bool {
    let mut guard = GLOBAL_REGISTRY
        .write()
        .expect("dequant registry lock poisoned");
    guard.as_mut().is_some_and(|reg| reg.unregister(dtype))
}

/// Check if a custom dequantization handler is registered in the global registry.
pub fn has_dequant_handler(dtype: GgmlDType) -> bool {
    let guard = GLOBAL_REGISTRY
        .read()
        .expect("dequant registry lock poisoned");
    guard.as_ref().is_some_and(|reg| reg.contains(dtype))
}

/// Retrieve a custom dequantization handler from the global registry if present.
pub fn get_custom_dequant_handler(dtype: GgmlDType) -> Option<Arc<dyn DequantHandler>> {
    let guard = GLOBAL_REGISTRY
        .read()
        .expect("dequant registry lock poisoned");
    guard.as_ref().and_then(|reg| reg.get(dtype))
}

/// Return block geometry `(elements_per_block, bytes_per_block)` from custom handler if registered.
pub fn get_custom_dequant_geometry(dtype: GgmlDType) -> Option<(u64, u64)> {
    get_custom_dequant_handler(dtype).map(|h| h.block_geometry())
}

impl GgufTensor<'_> {
    /// Dequantize the whole tensor to f32.
    ///
    /// Materializes `4 × n_elements` bytes: fine for norm vectors and
    /// tests, forbidden for large encoder tables — use
    /// [`GgufTensor::dequant_rows_f32`] in bounded chunks there
    /// (never materialize the whole embedding table).
    ///
    /// Large tensors fan the per-block work out over worker threads on
    /// block-aligned ranges, so the arithmetic per block — and therefore the
    /// output bits — is identical to the single-threaded path.
    pub fn dequant_f32(&self) -> Result<Vec<f32>, Error> {
        let n = self.n_elements();
        let (block_size, _) = self.block_geometry()?;
        if !n.is_multiple_of(block_size) {
            return Err(Error::PartialBlock {
                tensor: self.name().to_owned(),
                n_elements: n,
                dtype: self.dtype(),
                block_size,
            });
        }
        self.dequant_elements(0, n)
    }

    /// Dequantize whole rows `first_row .. first_row + n_rows` to f32
    /// (row = innermost GGUF dim; for a linear weight `[in, out]` a row is
    /// one output row, for an embedding table one vocab entry).
    ///
    /// This is the per-row dequant-before-gather path the encoder needs:
    /// only the requested rows are ever materialized.
    /// The row length must be divisible by the dtype's block size.
    pub fn dequant_rows_f32(&self, first_row: u64, n_rows: u64) -> Result<Vec<f32>, Error> {
        let (block_size, _) = self.block_geometry()?;
        let row_len = self.info.row_len_elements();
        if !row_len.is_multiple_of(block_size) {
            return Err(Error::RowNotBlockAligned {
                tensor: self.name().to_owned(),
                row_len,
                dtype: self.dtype(),
                block_size,
            });
        }
        let n_rows_total = self.info.n_rows();
        if first_row.saturating_add(n_rows) > n_rows_total {
            return Err(Error::RowRangeOutOfBounds {
                tensor: self.name().to_owned(),
                first_row,
                n_rows,
                n_rows_total,
            });
        }
        self.dequant_elements(first_row * row_len, n_rows * row_len)
    }

    fn block_geometry(&self) -> Result<(u64, u64), Error> {
        let dtype = self.dtype();
        if let Some(geom) = get_custom_dequant_geometry(dtype) {
            return Ok(geom);
        }
        if !dtype.supports_dequant() {
            if dtype.block_geometry().is_none() {
                return Err(Error::UnknownDtype(self.info.dtype_id));
            }
            return Err(Error::DequantUnsupported {
                dtype,
                tensor: self.name().to_owned(),
            });
        }
        dtype
            .block_geometry()
            .ok_or(Error::UnknownDtype(self.info.dtype_id))
    }

    /// Dequantize `n_elements` elements starting at `first_element`.
    /// Both must be block-aligned whole blocks.
    fn dequant_elements(&self, first_element: u64, n_elements: u64) -> Result<Vec<f32>, Error> {
        let dtype = self.dtype();
        let (block_size, block_bytes) = self.block_geometry()?;
        debug_assert!(
            first_element.is_multiple_of(block_size) && n_elements.is_multiple_of(block_size)
        );

        let first_block = first_element / block_size;
        let n_blocks = n_elements / block_size;
        let start = first_block * block_bytes;
        let end = start + n_blocks * block_bytes;
        if end > self.data.len() as u64 {
            return Err(Error::TensorOutOfRange {
                tensor: self.name().to_owned(),
                dtype,
                offset: self.info.offset + start,
                needed: n_blocks * block_bytes,
                available: self.data.len() as u64 - start.min(self.data.len() as u64),
            });
        }

        let mut out = vec![0.0f32; n_elements as usize];
        dequant_blocks_parallel(dtype, &self.data[start as usize..end as usize], &mut out);
        Ok(out)
    }
}

/// Below this block count the fan-out costs more than it saves.
const PARALLEL_DEQUANT_MIN_BLOCKS: u64 = 2048;

/// Dequantizes whole blocks into `out`, fanning out over worker threads on
/// block-aligned ranges when the tensor is large. Each block's arithmetic is
/// unchanged, so the output is bit-identical to the sequential path.
fn dequant_blocks_parallel(dtype: GgmlDType, bytes: &[u8], out: &mut [f32]) {
    let Some((block_elems, block_bytes)) = dtype.block_geometry() else {
        // Custom-handler dtypes have no static geometry; run sequentially.
        dequant_blocks(dtype, bytes, out);
        return;
    };
    let n_blocks = (bytes.len() as u64) / block_bytes;
    debug_assert_eq!(out.len() as u64, n_blocks * block_elems);
    let threads = std::thread::available_parallelism()
        .map(|n| n.get())
        .unwrap_or(1);
    if n_blocks < PARALLEL_DEQUANT_MIN_BLOCKS || threads <= 1 {
        dequant_blocks(dtype, bytes, out);
        return;
    }

    let workers = (threads as u64).min(n_blocks);
    let blocks_per_worker = n_blocks.div_ceil(workers);
    // Pre-split into disjoint worker slices: a scoped thread borrows for the
    // whole scope, so per-iteration reborrows of `out` would alias.
    let mut jobs: Vec<(&[u8], &mut [f32])> = Vec::with_capacity(workers as usize);
    {
        let mut rest_bytes = bytes;
        let mut rest_out = out;
        let mut first_block = 0u64;
        while first_block < n_blocks {
            let count = blocks_per_worker.min(n_blocks - first_block);
            let (b, b_rest) = rest_bytes.split_at((count * block_bytes) as usize);
            let (o, o_rest) = rest_out.split_at_mut((count * block_elems) as usize);
            jobs.push((b, o));
            rest_bytes = b_rest;
            rest_out = o_rest;
            first_block += count;
        }
    }
    std::thread::scope(|scope| {
        for (b, o) in jobs {
            scope.spawn(move || dequant_blocks(dtype, b, o));
        }
    });
}

fn dequant_blocks(dtype: GgmlDType, bytes: &[u8], out: &mut [f32]) {
    if let Some(handler) = get_custom_dequant_handler(dtype) {
        handler.dequant_blocks(bytes, out);
        return;
    }
    match dtype {
        GgmlDType::F32 => {
            for (chunk, slot) in bytes.as_chunks::<4>().0.iter().zip(out.iter_mut()) {
                *slot = f32::from_le_bytes(*chunk);
            }
        }
        GgmlDType::F16 => {
            for (chunk, slot) in bytes.as_chunks::<2>().0.iter().zip(out.iter_mut()) {
                *slot = f16::from_le_bytes(*chunk).to_f32();
            }
        }
        GgmlDType::BF16 => {
            for (chunk, slot) in bytes.as_chunks::<2>().0.iter().zip(out.iter_mut()) {
                let bits = u16::from_le_bytes(*chunk);
                *slot = f32::from_bits(u32::from(bits) << 16);
            }
        }
        GgmlDType::Q8_0 => {
            for (block, slots) in bytes
                .as_chunks::<34>()
                .0
                .iter()
                .zip(out.as_chunks_mut::<32>().0.iter_mut())
            {
                let d = f16::from_le_bytes([block[0], block[1]]).to_f32();
                for (q, slot) in block[2..].iter().zip(slots.iter_mut()) {
                    *slot = d * f32::from(*q as i8);
                }
            }
        }
        GgmlDType::Q4_0 => {
            for (block, slots) in bytes
                .as_chunks::<18>()
                .0
                .iter()
                .zip(out.as_chunks_mut::<32>().0.iter_mut())
            {
                dequant_q4_0_block(block, slots);
            }
        }
        GgmlDType::Q4_K => {
            for (block, slots) in bytes
                .as_chunks::<144>()
                .0
                .iter()
                .zip(out.as_chunks_mut::<256>().0.iter_mut())
            {
                dequant_q4_k_block(block, slots);
            }
        }
        GgmlDType::Q6_K => {
            for (block, slots) in bytes
                .as_chunks::<210>()
                .0
                .iter()
                .zip(out.as_chunks_mut::<256>().0.iter_mut())
            {
                dequant_q6_k_block(block, slots);
            }
        }
        // `GgufTensor::block_geometry` rejects everything else first.
        other => unreachable!("dequant_blocks on unsupported dtype {other:?}"),
    }
}

/// Q4_0 block (18 bytes, 32 elements):
/// f16 `d`, 16 packed nibble bytes `qs`.
///
/// Per element `j` (0..16):
/// `out[j] = d * ((qs[j] & 0x0F) - 8)`
/// `out[j + 16] = d * ((qs[j] >> 4) - 8)`
pub fn dequant_q4_0_block(block: &[u8; 18], out: &mut [f32; 32]) {
    let d = f16::from_le_bytes([block[0], block[1]]).to_f32();
    let qs = &block[2..18];
    for j in 0..16 {
        let byte = qs[j];
        let x0 = (byte & 0x0F) as i8 - 8;
        let x1 = (byte >> 4) as i8 - 8;
        out[j] = d * f32::from(x0);
        out[j + 16] = d * f32::from(x1);
    }
}

/// Q4_K superblock (144 bytes, 256 elements):
/// f16 `d`, f16 `dmin`, 12 packed 6-bit scales, 128 nibble bytes.
///
/// Per element `e` (0..256), sub-block `k = e / 32` (8 sub-blocks):
/// `out = (d · sc[k]) · nibble − dmin · m[k]`, where the nibble lives in
/// byte `qs[(e / 64) · 32 + e % 32]`, shifted by 4 when `e % 64 >= 32`.
pub fn dequant_q4_k_block(block: &[u8; 144], out: &mut [f32; 256]) {
    let d = f16::from_le_bytes([block[0], block[1]]).to_f32();
    let dmin = f16::from_le_bytes([block[2], block[3]]).to_f32();
    let scales = &block[4..16];
    let qs = &block[16..144];

    let mut sc = [0u8; 8];
    let mut m = [0u8; 8];
    for j in 0..4 {
        let d_j = scales[j];
        let m_j = scales[4 + j];
        let m_d_j = scales[8 + j];
        sc[j] = d_j & 0x3F;
        sc[4 + j] = (m_d_j & 0x0F) | ((d_j >> 2) & 0x30);
        m[j] = m_j & 0x3F;
        m[4 + j] = (m_d_j >> 4) | ((m_j >> 2) & 0x30);
    }

    for (e, slot) in out.iter_mut().enumerate() {
        let byte = qs[(e / 64) * 32 + (e % 32)];
        let nibble = (byte >> (((e % 64) / 32) * 4)) & 0x0F;
        let k = e / 32;
        *slot = (d * f32::from(sc[k])) * f32::from(nibble) - dmin * f32::from(m[k]);
    }
}

/// Q6_K superblock (210 bytes, 256 elements):
/// 128 low-nibble bytes `ql`, 64 two-bit bytes `qh`, 16 signed scale
/// bytes, f16 `d`.
///
/// Per element `e` (0..256), sub-block `e / 16` (16 sub-blocks):
/// `q = (ql_nibble | qh_bits << 4) − 32` with
/// `ql` nibble from `ql[(e / 128) · 64 + e % 64]`, shifted by 4 when
/// `e % 128 >= 64`; `qh` bits from `qh[(e / 128) · 32 + e % 32]`, shifted
/// by `((e % 128) / 32) · 2`.
pub fn dequant_q6_k_block(block: &[u8; 210], out: &mut [f32; 256]) {
    let ql = &block[0..128];
    let qh = &block[128..192];
    let scales = &block[192..208];
    let d = f16::from_le_bytes([block[208], block[209]]).to_f32();

    for (e, slot) in out.iter_mut().enumerate() {
        let ql_byte = ql[(e / 128) * 64 + (e % 64)];
        let ql_nibble = (ql_byte >> (((e % 128) / 64) * 4)) & 0x0F;
        let qh_byte = qh[(e / 128) * 32 + (e % 32)];
        let qh_bits = (qh_byte >> (((e % 128) / 32) * 2)) & 0x03;
        let q = i32::from(ql_nibble | (qh_bits << 4)) - 32;
        let scale = f32::from(scales[e / 16] as i8);
        *slot = (d * scale) * q as f32;
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::reader::GgufMeta;
    use crate::testutil::{f16_bits, q4_0_bytes, q8_0_bytes, GgufBuilder};

    /// Independent Q4_K reference written as nested (g, s, i) loops over
    /// the same reshape algebra as ComfyUI's tensor ops — a flattening bug
    /// in the scalar form above shows up as a mismatch here.
    fn q4_k_reference(block: &[u8; 144]) -> [f32; 256] {
        let d = f16::from_le_bytes([block[0], block[1]]).to_f32();
        let dmin = f16::from_le_bytes([block[2], block[3]]).to_f32();
        let scales = &block[4..16];
        let qs = &block[16..144];

        let mut sc = [0u8; 8];
        let mut m = [0u8; 8];
        for j in 0..4 {
            sc[j] = scales[j] & 0x3F;
            sc[4 + j] = (scales[8 + j] & 0x0F) | ((scales[j] >> 2) & 0x30);
            m[j] = scales[4 + j] & 0x3F;
            m[4 + j] = (scales[8 + j] >> 4) | ((scales[4 + j] >> 2) & 0x30);
        }

        let mut out = [0.0f32; 256];
        // torch reshape chain: qs(n,4,1,32) >> [0,4] → (n,4,2,32) → (n,8,32)
        for g in 0..4usize {
            for s in 0..2usize {
                for i in 0..32usize {
                    let flat = (g * 2 + s) * 32 + i; // position in (8, 32)
                    let nibble = (qs[g * 32 + i] >> (s * 4)) & 0x0F;
                    let k = flat / 32;
                    out[flat] = (d * f32::from(sc[k])) * f32::from(nibble) - dmin * f32::from(m[k]);
                }
            }
        }
        out
    }

    /// Independent Q6_K reference over the reshape algebra:
    /// ql(n,2,1,64) >> [0,4] → (n,2,2,64) → (n,8,32);
    /// qh(n,2,1,32) >> [0,2,4,6] → (n,2,4,32) → (n,8,32).
    fn q6_k_reference(block: &[u8; 210]) -> [f32; 256] {
        let ql = &block[0..128];
        let qh = &block[128..192];
        let scales = &block[192..208];
        let d = f16::from_le_bytes([block[208], block[209]]).to_f32();

        let mut q = [0i32; 256];
        for g in 0..2usize {
            for s in 0..2usize {
                for i in 0..64usize {
                    let flat = (g * 2 + s) * 64 + i; // position in (2,2,64) flattened
                    let row = flat / 32; // row in (8, 32)
                    let col = flat % 32;
                    let nibble = (ql[g * 64 + i] >> (s * 4)) & 0x0F;
                    q[row * 32 + col] |= i32::from(nibble);
                }
            }
            for k in 0..4usize {
                for c in 0..32usize {
                    let row = g * 4 + k;
                    let bits = (qh[g * 32 + c] >> (k * 2)) & 0x03;
                    q[row * 32 + c] |= i32::from(bits) << 4;
                }
            }
        }

        let mut out = [0.0f32; 256];
        for e in 0..256usize {
            let q_e = q[e] - 32;
            let scale = f32::from(scales[e / 16] as i8);
            out[e] = (d * scale) * q_e as f32;
        }
        out
    }

    #[test]
    fn q8_0_parallel_dequant_matches_reference_formula() {
        // 8192 blocks clears PARALLEL_DEQUANT_MIN_BLOCKS, so this exercises the
        // multi-threaded fan-out on any multi-core host.
        let n_blocks = 8192usize;
        let mut bytes = Vec::with_capacity(n_blocks * 34);
        let mut expected = Vec::with_capacity(n_blocks * 32);
        for b in 0..n_blocks {
            let d = (b % 7) as f32 - 3.0; // f16-exact integers
            let mut block = vec![0u8; 34];
            block[0..2].copy_from_slice(&f16_bits(d));
            for (i, slot) in block[2..].iter_mut().enumerate() {
                let q = ((b * 31 + i * 7) % 255) as i16 - 128;
                *slot = q as i8 as u8;
                expected.push(d * f32::from(q as i8));
            }
            bytes.extend_from_slice(&block);
        }
        let file = GgufBuilder::new()
            .tensor("big", &[32, n_blocks as u64], 8, bytes)
            .build();
        let meta = GgufMeta::parse(&file).unwrap();
        let out = meta.tensor(&file, "big").unwrap().dequant_f32().unwrap();
        assert_eq!(out.len(), expected.len());
        assert_eq!(out, expected);
    }

    #[test]
    fn q8_0_dequant_is_exact() {
        // d = 0.5 (f16-exact), values chosen so every product is f32-exact.
        let xs: Vec<i8> = vec![
            0, 1, -1, 127, -128, 33, -33, 64, -64, 16, -16, 2, -2, 5, -5, 100, -100, 7, -7, 9, -9,
            11, -11, 13, -13, 15, -15, 17, -17, 19, -21, 23,
        ];
        let xs2: Vec<i8> = xs.iter().map(|x| x.wrapping_neg()).collect();
        let mut bytes = q8_0_bytes(0.5, &xs);
        bytes.extend(q8_0_bytes(-2.0, &xs2));

        let file = GgufBuilder::new().tensor("q", &[64], 8, bytes).build();
        let meta = GgufMeta::parse(&file).unwrap();
        let out = meta.tensor(&file, "q").unwrap().dequant_f32().unwrap();
        assert_eq!(out.len(), 64);
        for (i, x) in xs.iter().enumerate() {
            assert_eq!(out[i], 0.5f32 * f32::from(*x));
        }
        for (i, x) in xs2.iter().enumerate() {
            assert_eq!(out[32 + i], -2.0f32 * f32::from(*x));
        }
    }

    #[test]
    fn q8_0_partial_block_fails_loud() {
        // 33 elements pack into ceil(33/32) = 2 blocks = 68 bytes, but the
        // element count does not fill whole blocks — dequant must refuse.
        let mut bytes = q8_0_bytes(1.0, &[0; 32]);
        bytes.extend(q8_0_bytes(1.0, &[0; 32]));
        let file = GgufBuilder::new().tensor("q", &[33], 8, bytes).build();
        let meta = GgufMeta::parse(&file).unwrap();
        assert!(matches!(
            meta.tensor(&file, "q").unwrap().dequant_f32(),
            Err(Error::PartialBlock { .. })
        ));
    }

    #[test]
    fn q4_k_matches_reference() {
        // Valid f16 d/dmin (1.0 / -1.0), arbitrary scale and nibble bytes.
        let mut block = [0u8; 144];
        for (j, byte) in block.iter_mut().enumerate() {
            *byte = (j * 37 + 11) as u8;
        }
        block[0..2].copy_from_slice(&[0x00, 0x3C]); // f16 1.0
        block[2..4].copy_from_slice(&[0x00, 0xBC]); // f16 -1.0
        let expected = q4_k_reference(&block);
        let mut actual = [0.0f32; 256];
        dequant_q4_k_block(&block, &mut actual);
        assert_eq!(expected.iter().sum::<f32>(), actual.iter().sum::<f32>());
        assert!(expected
            .iter()
            .zip(actual.iter())
            .all(|(a, b)| a == b || (a.is_nan() && b.is_nan())));

        // Uniform block: nibbles 0xF everywhere with d = 2.0, dmin = -1.0.
        let mut uniform = [0u8; 144];
        for byte in uniform.iter_mut() {
            *byte = 0xFF;
        }
        uniform[0..2].copy_from_slice(&[0x00, 0x40]); // f16 2.0
        uniform[2..4].copy_from_slice(&[0x00, 0xBC]); // f16 -1.0
        let mut out = [0.0f32; 256];
        dequant_q4_k_block(&uniform, &mut out);
        let expected_uniform = q4_k_reference(&uniform);
        assert!(out
            .iter()
            .zip(expected_uniform.iter())
            .all(|(a, b)| a == b || (a.is_nan() && b.is_nan())));
        // Closed form for element 0: nibble 15, sc[0] = 0x3F = 63,
        // m[0] = 0x3F = 63 → 2.0 · 63 · 15 − (−1.0) · 63.
        assert_eq!(out[0], 2.0f32 * 63.0 * 15.0 + 63.0);
    }

    #[test]
    fn q6_k_matches_reference() {
        let mut block = [0u8; 210];
        for (j, byte) in block.iter_mut().enumerate() {
            *byte = (j * 89 + 3) as u8;
        }
        let expected = q6_k_reference(&block);
        let mut actual = [0.0f32; 256];
        dequant_q6_k_block(&block, &mut actual);
        assert_eq!(expected, actual);

        let mut uniform = [0u8; 210];
        for byte in uniform.iter_mut() {
            *byte = 0xAA;
        }
        let mut out = [0.0f32; 256];
        dequant_q6_k_block(&uniform, &mut out);
        assert_eq!(out, q6_k_reference(&uniform));
    }

    #[test]
    fn f16_f32_dequant_round_trip() {
        let f32s: Vec<u8> = [1.0f32, -0.5, 3.25, -1024.5]
            .iter()
            .flat_map(|v| v.to_le_bytes())
            .collect();
        let f16s: Vec<u8> = [
            f16::from_f32(1.0f32),
            f16::from_f32(-0.5),
            f16::from_f32(3.25),
            f16::from_f32(-2.0),
        ]
        .iter()
        .flat_map(|v| v.to_le_bytes())
        .collect();
        let file = GgufBuilder::new()
            .tensor("a", &[4], 0, f32s)
            .tensor("b", &[4], 1, f16s)
            .build();
        let meta = GgufMeta::parse(&file).unwrap();
        assert_eq!(
            meta.tensor(&file, "a").unwrap().dequant_f32().unwrap(),
            vec![1.0, -0.5, 3.25, -1024.5]
        );
        assert_eq!(
            meta.tensor(&file, "b").unwrap().dequant_f32().unwrap(),
            vec![1.0, -0.5, 3.25, -2.0]
        );
    }

    #[test]
    fn dequant_rows_slices_rows_exactly() {
        // 4 rows × 64 cols Q8_0 (two superblocks per row); request rows 1..3.
        let mut bytes = Vec::new();
        let mut expected = Vec::new();
        for row in 0..4i32 {
            let d = row as f32 - 2.0; // -2, -1, 0, 1 — all f16-exact
            let xs: Vec<i8> = (0..64)
                .map(|i| ((row * 64 + i) % 251 - 125) as i8)
                .collect();
            bytes.extend(q8_0_bytes(d, &xs[0..32]));
            bytes.extend(q8_0_bytes(d, &xs[32..64]));
            expected.extend(xs.iter().map(|x| d * f32::from(*x)));
        }
        let file = GgufBuilder::new().tensor("m", &[64, 4], 8, bytes).build();
        let meta = GgufMeta::parse(&file).unwrap();
        let tensor = meta.tensor(&file, "m").unwrap();
        assert_eq!(tensor.info.n_rows(), 4);
        let rows = tensor.dequant_rows_f32(1, 2).unwrap();
        assert_eq!(rows.len(), 128);
        assert_eq!(rows, expected[64..192]);
        assert_eq!(tensor.dequant_rows_f32(0, 4).unwrap(), expected);
        assert!(matches!(
            tensor.dequant_rows_f32(3, 2),
            Err(Error::RowRangeOutOfBounds { .. })
        ));
    }

    #[test]
    fn dequant_rows_rejects_misaligned_rows() {
        // row length 33 is not divisible by the Q8_0 block size 32; the
        // 66 elements pack into 3 blocks (102 bytes) so parsing succeeds.
        let mut bytes = q8_0_bytes(1.0, &[0; 32]);
        bytes.extend(q8_0_bytes(1.0, &[0; 32]));
        bytes.extend(q8_0_bytes(1.0, &[0; 32]));
        bytes.extend(q8_0_bytes(1.0, &[0; 32]));
        let file = GgufBuilder::new().tensor("m", &[33, 2], 8, bytes).build();
        let meta = GgufMeta::parse(&file).unwrap();
        assert!(matches!(
            meta.tensor(&file, "m").unwrap().dequant_rows_f32(0, 1),
            Err(Error::RowNotBlockAligned { .. })
        ));
    }

    #[test]
    fn unsupported_dtype_dequant_fails_loud() {
        let bytes = vec![0u8; 176]; // Q5_K geometry for 256 elements
        let file = GgufBuilder::new().tensor("k", &[256], 13, bytes).build();
        let meta = GgufMeta::parse(&file).unwrap();
        let tensor = meta.tensor(&file, "k").unwrap();
        assert_eq!(tensor.info.byte_len().unwrap(), 176);
        assert!(matches!(
            tensor.dequant_f32(),
            Err(Error::DequantUnsupported { .. })
        ));
    }

    #[test]
    fn unknown_dtype_fails_loud() {
        let file = GgufBuilder::new()
            .tensor("u", &[4], 99, vec![0, 0, 0, 0])
            .build();
        let meta = GgufMeta::parse(&file).unwrap();
        let info = meta.find("u").unwrap();
        assert!(matches!(info.byte_len(), Err(Error::UnknownDtype(99))));
        assert!(matches!(
            meta.tensor(&file, "u"),
            Err(Error::UnknownDtype(99))
        ));
    }

    #[test]
    fn helper_f16_bits_matches_half() {
        assert_eq!(f16_bits(1.0f32), f16::from_f32(1.0f32).to_le_bytes());
        assert_eq!(f16_bits(-2.0f32), f16::from_f32(-2.0f32).to_le_bytes());
    }

    #[test]
    fn q4_0_dequant_is_exact() {
        // d = 0.5 (f16 exact), values -8..=7
        let xs: Vec<i8> = vec![
            -8, -7, -6, -5, -4, -3, -2, -1, 0, 1, 2, 3, 4, 5, 6, 7, -1, 0, 1, -2, 2, -3, 3, -4, 4,
            -5, 5, -6, 6, -7, 7, -8,
        ];
        let xs2: Vec<i8> = xs.iter().map(|&x| if x == -8 { 7 } else { -x }).collect();
        let mut bytes = q4_0_bytes(0.5, &xs);
        bytes.extend(q4_0_bytes(-2.0, &xs2));

        let file = GgufBuilder::new().tensor("q4", &[64], 2, bytes).build();
        let meta = GgufMeta::parse(&file).unwrap();
        let tensor = meta.tensor(&file, "q4").unwrap();
        let out = tensor.dequant_f32().unwrap();
        assert_eq!(out.len(), 64);
        for (i, &x) in xs.iter().enumerate() {
            assert_eq!(out[i], 0.5f32 * f32::from(x));
        }
        for (i, &x) in xs2.iter().enumerate() {
            assert_eq!(out[32 + i], -2.0f32 * f32::from(x));
        }

        // Test dequant_rows_f32
        let file_2d = GgufBuilder::new()
            .tensor("q4_2d", &[32, 2], 2, {
                let mut b = q4_0_bytes(0.5, &xs);
                b.extend(q4_0_bytes(-2.0, &xs2));
                b
            })
            .build();
        let meta_2d = GgufMeta::parse(&file_2d).unwrap();
        let tensor_2d = meta_2d.tensor(&file_2d, "q4_2d").unwrap();
        assert_eq!(tensor_2d.info.n_rows(), 2);
        let row1 = tensor_2d.dequant_rows_f32(1, 1).unwrap();
        assert_eq!(row1.len(), 32);
        for (i, &x) in xs2.iter().enumerate() {
            assert_eq!(row1[i], -2.0f32 * f32::from(x));
        }
    }

    #[test]
    fn q4_0_partial_block_fails_loud() {
        let mut bytes = q4_0_bytes(1.0, &[0; 32]);
        bytes.extend(q4_0_bytes(1.0, &[0; 32]));
        let file = GgufBuilder::new().tensor("q4", &[33], 2, bytes).build();
        let meta = GgufMeta::parse(&file).unwrap();
        assert!(matches!(
            meta.tensor(&file, "q4").unwrap().dequant_f32(),
            Err(Error::PartialBlock { .. })
        ));
    }

    #[test]
    fn q4_k_tensor_dequant_synthetic() {
        // Build 2 blocks of Q4_K (512 elements, 288 bytes)
        let mut block1 = [0u8; 144];
        for (j, byte) in block1.iter_mut().enumerate() {
            *byte = (j * 17 + 5) as u8;
        }
        block1[0..2].copy_from_slice(&[0x00, 0x3C]); // f16 1.0
        block1[2..4].copy_from_slice(&[0x00, 0xBC]); // f16 -1.0
        let expected1 = q4_k_reference(&block1);

        let mut block2 = [0u8; 144];
        for (j, byte) in block2.iter_mut().enumerate() {
            *byte = (j * 31 + 7) as u8;
        }
        block2[0..2].copy_from_slice(&[0x00, 0x40]); // f16 2.0
        block2[2..4].copy_from_slice(&[0x00, 0x00]); // f16 0.0
        let expected2 = q4_k_reference(&block2);

        let mut data = Vec::with_capacity(288);
        data.extend_from_slice(&block1);
        data.extend_from_slice(&block2);

        let file = GgufBuilder::new().tensor("q4k", &[512], 12, data).build();
        let meta = GgufMeta::parse(&file).unwrap();
        let tensor = meta.tensor(&file, "q4k").unwrap();
        let out = tensor.dequant_f32().unwrap();
        assert_eq!(out.len(), 512);
        assert_eq!(&out[0..256], &expected1[..]);
        assert_eq!(&out[256..512], &expected2[..]);
    }

    struct CustomDoubleHandler;
    impl DequantHandler for CustomDoubleHandler {
        fn block_geometry(&self) -> (u64, u64) {
            (4, 4)
        }
        fn dequant_blocks(&self, bytes: &[u8], out: &mut [f32]) {
            for (b, slot) in bytes.iter().zip(out.iter_mut()) {
                *slot = f32::from(*b) * 2.0;
            }
        }
    }

    #[test]
    fn custom_dequant_registry_lifecycle() {
        let custom_dtype = GgmlDType::Unknown(99);
        assert!(!custom_dtype.supports_dequant());
        assert!(!has_dequant_handler(custom_dtype));

        register_dequant_handler(custom_dtype, CustomDoubleHandler);
        assert!(custom_dtype.supports_dequant());
        assert!(has_dequant_handler(custom_dtype));
        assert_eq!(get_custom_dequant_geometry(custom_dtype), Some((4, 4)));

        let dummy_data = vec![1u8, 2, 3, 4, 10, 20, 30, 40];
        let file = GgufBuilder::new()
            .tensor("custom", &[8], 99, dummy_data)
            .build();
        let meta = GgufMeta::parse(&file).unwrap();
        let tensor = meta.tensor(&file, "custom").unwrap();
        let out = tensor.dequant_f32().unwrap();
        assert_eq!(out, vec![2.0, 4.0, 6.0, 8.0, 20.0, 40.0, 60.0, 80.0]);

        assert!(unregister_dequant_handler(custom_dtype));
        assert!(!custom_dtype.supports_dequant());
        assert!(!has_dequant_handler(custom_dtype));
    }
}
