//! Parity probes for the vision-tower GPU foundation ops.
//!
//! The test is `#[ignore]` + `gpu-tests` (plain `cargo test` stays
//! CPU-only). The launch is one bounded dispatch per logical op:
//! `add_bias_cols_bf16` is elementwise (one thread per element, size-checked
//! in the wrapper).
//!
//! Run on the target card:
//!
//! ```text
//! cargo test -p kokorin-backend --features gpu-tests -- --ignored --nocapture vision_tower
//! ```

#![cfg(feature = "gpu-tests")]

use half::bf16;
use kokorin_backend::{add_bias_cols_bf16_offset, GpuBuffer, HipDevice};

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
}

/// The per-column bias kernel (`add_bias_cols_bf16`) must reproduce the host
/// loop
/// `bf16(f32(inout[r, c]) + f32(bias[c]))` bit-exactly: both sides perform the
/// same single f32 add of bf16-promoted operands followed by one bf16
/// rounding, so the comparison is exact f32 == f32 equality.
#[test]
#[ignore]
fn add_bias_cols_parity_vs_host() {
    let dev = HipDevice::first().expect("HipDevice::first should succeed");
    dev.set_current().expect("set_current should succeed");

    // Real tower shapes plus a tail case that crosses the 256-thread grid
    // boundary and a tiny smoke case: ([4096, 1152] hidden, [257, 4304] MLP,
    // [33, 72] attention head slice).
    for (rows, cols) in [(4096usize, 1152usize), (257, 4304), (33, 72)] {
        let mut rng = Xorshift::new(0x9E37_79B9_7F4A_7C15 ^ ((rows as u64) << 32) ^ cols as u64);
        let host_in: Vec<bf16> = (0..rows * cols)
            .map(|_| bf16::from_f32(rng.next_f32()))
            .collect();
        let host_bias: Vec<bf16> = (0..cols)
            .map(|_| bf16::from_f32(rng.next_f32() * 0.5))
            .collect();

        // Host reference loop (same op order as the kernel).
        let expected: Vec<bf16> = (0..rows * cols)
            .map(|i| {
                let c = i % cols;
                bf16::from_f32(host_in[i].to_f32() + host_bias[c].to_f32())
            })
            .collect();

        let mut gpu = GpuBuffer::from_host_slice(&host_in).expect("upload inout");
        let bias = GpuBuffer::from_host_slice(&host_bias).expect("upload bias");

        add_bias_cols_bf16_offset(&mut gpu, 0, &bias, 0, rows, cols, None)
            .expect("add_bias_cols_bf16_offset should succeed");

        let got = gpu.to_vec().expect("download inout");
        for i in 0..rows * cols {
            assert_eq!(
                got[i].to_f32(),
                expected[i].to_f32(),
                "bias mismatch at [{rows} x {cols}] index {i} (row {}, col {}): \
                 expected {}, got {}",
                i / cols,
                i % cols,
                expected[i],
                got[i]
            );
        }
        println!("add_bias_cols_bf16_offset [{rows} x {cols}]: bit-exact vs host loop");
    }
}
