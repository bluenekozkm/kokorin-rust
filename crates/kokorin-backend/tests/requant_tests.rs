use half::f16;
use kokorin_backend::{requant_q8_f32_cpu, Q8_0_BLOCK_BYTES, Q8_0_BLOCK_ELEMS};

#[test]
fn test_requant_q8_f32_cpu_known_band_exact_bytes() {
    // Band [2 rows x 64 cols]: each 32-element block holds ±(127 - i), so
    // amax = 127 per block -> scale = 127.0 / 127.0 = 1.0 exactly.
    let band: Vec<f32> = (0..128)
        .map(|i| {
            let sign = if (i / Q8_0_BLOCK_ELEMS).is_multiple_of(2) {
                1.0
            } else {
                -1.0
            };
            sign * (127 - (i % Q8_0_BLOCK_ELEMS)) as f32
        })
        .collect();
    let bytes = requant_q8_f32_cpu(&band, 64);
    assert_eq!(bytes.len(), 4 * Q8_0_BLOCK_BYTES);

    let one = f16::from_f32(1.0).to_le_bytes();
    for b in 0..4 {
        let block = &bytes[b * Q8_0_BLOCK_BYTES..(b + 1) * Q8_0_BLOCK_BYTES];
        assert_eq!(&block[..2], &one[..], "block {b} scale must be f16 1.0");
        for (i, &raw) in block[2..].iter().enumerate() {
            let v = band[b * Q8_0_BLOCK_ELEMS + i];
            assert_eq!(
                raw, v as i8 as u8,
                "block {b} code {i}: expected exact integer code {v}"
            );
        }
    }

    // All-zero block: scale must be 1.0 (never 0 — zero-divide guard) and
    // every code 0.
    let zeros = vec![0.0f32; Q8_0_BLOCK_ELEMS];
    let bytes = requant_q8_f32_cpu(&zeros, Q8_0_BLOCK_ELEMS);
    assert_eq!(bytes.len(), Q8_0_BLOCK_BYTES);
    assert_eq!(&bytes[..2], &one[..]);
    assert!(bytes[2..].iter().all(|&b| b == 0));
}

/// Round-trip property on a deterministic pseudo-random band: quantize with
/// the CPU reference, dequantize with the repo's Q8_0 decoder formula
/// (`out[i] = d * float(qs[i])`, `d` = the stored f16 scale), and require the
/// max abs error per block to stay within half a quantization step plus the
/// f16 scale-storage slack (`127 * |d - d_f32|`, ulp-level by construction).
#[test]
fn test_requant_q8_f32_cpu_roundtrip_within_half_step() {
    let band_rows = 7;
    let cols = 96; // 3 Q8_0 blocks per row
    let band: Vec<f32> = (0..band_rows * cols)
        .map(|i| (i as f32 * 0.37).sin() * 40.0 + (i as f32 * 0.11).cos() * 5.0)
        .collect();

    let bytes = requant_q8_f32_cpu(&band, cols);
    assert_eq!(
        bytes.len(),
        band.len() / Q8_0_BLOCK_ELEMS * Q8_0_BLOCK_BYTES
    );

    let mut max_err = 0.0f64;
    let mut max_slack = 0.0f64;
    for (b, (block, raw)) in band
        .as_chunks::<Q8_0_BLOCK_ELEMS>()
        .0
        .iter()
        .zip(bytes.as_chunks::<Q8_0_BLOCK_BYTES>().0.iter())
        .enumerate()
    {
        let d = f16::from_le_bytes([raw[0], raw[1]]).to_f32();
        // The f32 scale the codes were computed against.
        let amax = block.iter().fold(0.0f32, |m, v| m.max(v.abs()));
        let d_f32 = if amax == 0.0 { 1.0 } else { amax / 127.0 };

        // Half a quantization step plus the f16 storage slack.
        let bound = 0.5 * f64::from(d_f32) + 127.0 * f64::from((d - d_f32).abs());
        max_slack = max_slack.max(f64::from((d - d_f32).abs()));
        for (i, &v) in block.iter().enumerate() {
            let q = f32::from(raw[2 + i] as i8);
            let dequant = f64::from(d * q);
            let err = (dequant - f64::from(v)).abs();
            max_err = max_err.max(err);
            assert!(
                err <= bound,
                "block {b} elem {i}: round-trip error {err:.3e} exceeds bound {bound:.3e} (d={d}, d_f32={d_f32})"
            );
        }
    }
    println!(
        "[TEST] requant_q8_f32_cpu round-trip: max abs error {max_err:.4e}, max f16 scale slack {max_slack:.3e}"
    );
}
