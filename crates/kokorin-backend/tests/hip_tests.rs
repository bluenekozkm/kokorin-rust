#![cfg(feature = "gpu-tests")]

use half::bf16;
use kokorin_backend::{
    attention_transpose_kt_band, attention_transpose_kt_full, dequant_q8_0_f32, gemm_bf16,
    gemm_bf16_band, gemm_f32_band_offset, requant_q8_band_offset, requant_q8_f32_cpu, BackendError,
    DispatchGuard, GpuBuffer, HipDevice, HipStream, TileSpec, YieldScheduler, Q8_0_BLOCK_BYTES,
    Q8_0_BLOCK_ELEMS,
};
use std::sync::Mutex;
use std::time::Instant;

/// Serializes the GPU tests of this binary. `tracked_device_bytes()` (and the
/// phase guard built on it) is a PROCESS-WIDE counter: sibling tests holding
/// their own `GpuBuffer`s while one test measures its alloc/delta/free would
/// move the counter under it and race every absolute or delta assertion.
/// Every test takes this lock for its whole body; the counter is then quiet
/// for the holder, and single-threaded runs behave exactly as before.
static GPU_TEST_MUTEX: Mutex<()> = Mutex::new(());

/// Lock helper that survives a panicked sibling (a poisoned mutex would
/// otherwise cascade unrelated failures).
fn gpu_test_lock() -> std::sync::MutexGuard<'static, ()> {
    GPU_TEST_MUTEX
        .lock()
        .unwrap_or_else(|poisoned| poisoned.into_inner())
}

fn cosine_similarity_bf16(a: &[bf16], b: &[bf16]) -> f64 {
    assert_eq!(a.len(), b.len());
    let mut dot = 0.0f64;
    let mut norm_a = 0.0f64;
    let mut norm_b = 0.0f64;

    for (x, y) in a.iter().zip(b.iter()) {
        let fx = x.to_f32() as f64;
        let fy = y.to_f32() as f64;
        dot += fx * fy;
        norm_a += fx * fx;
        norm_b += fy * fy;
    }

    if norm_a == 0.0 || norm_b == 0.0 {
        return 0.0;
    }
    dot / (norm_a.sqrt() * norm_b.sqrt())
}

#[test]
#[ignore]
fn test_hip_device_discovery() {
    let _lock = gpu_test_lock();
    let count = HipDevice::count().expect("HipDevice::count should succeed");
    println!("Discovered {count} HIP device(s)");
    assert!(count >= 1, "At least 1 HIP device must be present");

    let dev = HipDevice::first().expect("HipDevice::first should query device 0");
    println!(
        "Device 0: name='{}', gcn_arch='{}', total_vram={:.2} GiB, free_vram={:.2} GiB, warp_size={}, compute_units={}",
        dev.name,
        dev.gcn_arch,
        dev.total_memory_bytes as f64 / (1024.0 * 1024.0 * 1024.0),
        dev.free_memory_bytes as f64 / (1024.0 * 1024.0 * 1024.0),
        dev.warp_size,
        dev.multiprocessor_count
    );

    assert!(
        dev.gcn_arch.contains("gfx1201"),
        "Expected gfx1201 (RDNA4), got: {}",
        dev.gcn_arch
    );
    assert_eq!(dev.warp_size, 32);
    assert!(dev.total_memory_bytes > 8 * 1024 * 1024 * 1024);

    dev.set_current().expect("set_current should succeed");
    dev.synchronize().expect("synchronize should succeed");
}

#[test]
#[ignore]
fn test_hip_streams() {
    let _lock = gpu_test_lock();
    let dev = HipDevice::first().expect("HipDevice::first should succeed");
    dev.set_current().expect("set_current should succeed");

    let s1 = HipStream::create().expect("HipStream::create should succeed");
    let s2 =
        HipStream::create_non_blocking().expect("HipStream::create_non_blocking should succeed");

    s1.synchronize().expect("s1.synchronize should succeed");
    s2.synchronize().expect("s2.synchronize should succeed");
}

#[test]
#[ignore]
fn test_hip_memory_transfers_bf16_f32() {
    let _lock = gpu_test_lock();
    let dev = HipDevice::first().expect("HipDevice::first should succeed");
    dev.set_current().expect("set_current should succeed");

    // 1. bf16 transfers
    let n = 1024;
    let host_bf16: Vec<bf16> = (0..n).map(|i| bf16::from_f32(i as f32 * 0.5)).collect();

    let dev_bf16 =
        GpuBuffer::from_host_slice(&host_bf16).expect("from_host_slice bf16 should succeed");
    assert_eq!(dev_bf16.len(), n);
    assert_eq!(dev_bf16.byte_size(), n * 2);

    let roundtrip_bf16 = dev_bf16.to_vec().expect("to_vec bf16 should succeed");
    assert_eq!(
        host_bf16, roundtrip_bf16,
        "bf16 roundtrip must match bit-exact"
    );

    // 2. fp32 transfers
    let host_f32: Vec<f32> = (0..n).map(|i| i as f32 * 0.125).collect();
    let dev_f32 =
        GpuBuffer::from_host_slice(&host_f32).expect("from_host_slice f32 should succeed");
    assert_eq!(dev_f32.len(), n);
    assert_eq!(dev_f32.byte_size(), n * 4);

    let roundtrip_f32 = dev_f32.to_vec().expect("to_vec f32 should succeed");
    assert_eq!(
        host_f32, roundtrip_f32,
        "f32 roundtrip must match bit-exact"
    );

    // 3. D2D copy
    let mut dev_f32_copy = GpuBuffer::alloc(n).expect("alloc f32 should succeed");
    dev_f32_copy
        .copy_from_device(&dev_f32)
        .expect("copy_from_device should succeed");
    assert_eq!(
        host_f32,
        dev_f32_copy.to_vec().expect("to_vec"),
        "D2D copy must match bit-exact"
    );
}

#[test]
#[ignore]
fn test_hip_gemm_bf16_correctness() {
    let _lock = gpu_test_lock();
    let dev = HipDevice::first().expect("HipDevice::first should succeed");
    dev.set_current().expect("set_current should succeed");

    let mut guard = DispatchGuard::new();

    // Bounded M < 128 (e.g. M=32, N=64, K=128)
    let m = 32u32;
    let n = 64u32;
    let k = 128u32;

    // Create reproducible test matrices
    let a_host: Vec<bf16> = (0..(m * k))
        .map(|idx| bf16::from_f32(((idx % 17) as f32 - 8.0) * 0.1))
        .collect();
    let b_host: Vec<bf16> = (0..(k * n))
        .map(|idx| bf16::from_f32(((idx % 23) as f32 - 11.0) * 0.1))
        .collect();

    // CPU reference with float accumulation
    let mut c_cpu = vec![bf16::from_f32(0.0); (m * n) as usize];
    for row in 0..m as usize {
        for col in 0..n as usize {
            let mut sum = 0.0f32;
            for p in 0..k as usize {
                sum += a_host[row * (k as usize) + p].to_f32()
                    * b_host[p * (n as usize) + col].to_f32();
            }
            c_cpu[row * (n as usize) + col] = bf16::from_f32(sum);
        }
    }

    let a_gpu = GpuBuffer::from_host_slice(&a_host).expect("a_gpu");
    let b_gpu = GpuBuffer::from_host_slice(&b_host).expect("b_gpu");
    let mut c_gpu = GpuBuffer::alloc((m * n) as usize).expect("c_gpu");

    // Full frame with M=32 < 128 is valid
    let spec = TileSpec::full_frame(m, n, 1).expect("spec full_frame for M=32");
    gemm_bf16(&mut guard, &spec, &a_gpu, &b_gpu, &mut c_gpu, m, n, k, None)
        .expect("gemm_bf16 should succeed");

    let c_res = c_gpu.to_vec().expect("to_vec");
    let cos = cosine_similarity_bf16(&c_cpu, &c_res);
    println!("GEMM bf16 [{m}x{k}] * [{k}x{n}] -> Cosine similarity vs CPU: {cos:.6}");
    assert!(
        cos >= 0.999,
        "Cosine similarity must be >= 0.999, got {cos:.6}"
    );
}

/// The phase-exclusivity guard (0.25 GiB inter-phase VRAM budget)
/// must measure the buffers *this process* owns, not device-wide usage:
/// `hipblasLtCreate` alone pins ~172 MiB for the life of the process
/// (measured with hipMemGetInfo: 74 MiB before, 246 MiB after, 250 MiB after
/// destroy), and the desktop/other processes add more. A phase that forgets to
/// release a buffer must still be caught.
#[test]
#[ignore]
fn test_phase_guard_measures_tracked_buffers_only() {
    let _lock = gpu_test_lock();
    use kokorin_backend::memory::tracked_device_bytes;

    let dev = HipDevice::first().expect("HipDevice::first");
    dev.set_current().expect("set_current");
    let mut guard = DispatchGuard::new();

    let (m, n, k) = (32u32, 64u32, 128u32);
    let a_host: Vec<bf16> = (0..(m * k))
        .map(|i| bf16::from_f32(((i % 17) as f32 - 8.0) * 0.1))
        .collect();
    let b_host: Vec<bf16> = (0..(k * n))
        .map(|i| bf16::from_f32(((i % 23) as f32 - 11.0) * 0.1))
        .collect();

    // Every assertion below is a DELTA against this snapshot: the tracked
    // counter is process-global, so the test measures only what IT added
    // (siblings' buffers would otherwise leak into the measurement — the
    // `gpu_test_lock()` above is what keeps the window quiet in the first
    // place, making the deltas exact rather than best-effort).
    let before = tracked_device_bytes();
    let a_gpu = GpuBuffer::from_host_slice(&a_host).expect("a_gpu");
    let b_gpu = GpuBuffer::from_host_slice(&b_host).expect("b_gpu");
    let mut c_gpu = GpuBuffer::alloc((m * n) as usize).expect("c_gpu");
    let expect_live = (m * k + k * n + m * n) as usize * 2;

    let live = tracked_device_bytes() - before;
    println!(
        "tracked: {:.1} KiB live (expected {:.1} KiB)",
        live as f64 / 1024.0,
        expect_live as f64 / 1024.0
    );
    assert!(
        live >= expect_live,
        "three live buffers must be tracked: {live} < {expect_live}"
    );

    // Run a GEMM: the hipBLASLt path may pin library state, which must not
    // appear in the guard's measurement.
    let spec = TileSpec::full_frame(m, n, 1).expect("spec");
    gemm_bf16(&mut guard, &spec, &a_gpu, &b_gpu, &mut c_gpu, m, n, k, None).expect("gemm_bf16");
    let live_after_gemm = tracked_device_bytes() - before;
    assert_eq!(
        live_after_gemm, live,
        "a GEMM must not change the tracked footprint"
    );

    // Releasing them must return the tracked delta to zero, which is what
    // the inter-phase check requires.
    drop(c_gpu);
    drop(b_gpu);
    drop(a_gpu);
    let delta_after_free = tracked_device_bytes() - before;
    assert_eq!(
        delta_after_free, 0,
        "freeing every buffer must return the test's tracked delta to zero"
    );
}

#[test]
#[ignore]
fn test_ring_safety_audit_strictly_rejects_unbounded_gpu_ops() {
    let _lock = gpu_test_lock();
    let dev = HipDevice::first().expect("HipDevice::first should succeed");
    dev.set_current().expect("set_current should succeed");

    let mut guard = DispatchGuard::new();

    // Full frame with M=832 >= 128
    let unbounded_spec = TileSpec {
        rows: 832,
        cols: 1216,
        channels: 1,
        height: 832,
        width: 1216,
        is_band_or_tiled: false,
        start_row: 0,
        start_col: 0,
    };

    let a = GpuBuffer::<bf16>::alloc(832 * 64).expect("a");
    let b = GpuBuffer::<bf16>::alloc(64 * 1216).expect("b");
    let mut c = GpuBuffer::<bf16>::alloc(832 * 1216).expect("c");

    // Guard MUST reject before launching kernel
    let res = gemm_bf16(
        &mut guard,
        &unbounded_spec,
        &a,
        &b,
        &mut c,
        832,
        1216,
        64,
        None,
    );
    assert!(
        res.is_err(),
        "Unbounded full-frame GPU op must be rejected!"
    );
    assert_eq!(guard.dispatch_count(), 0);

    match res.unwrap_err() {
        BackendError::UnboundedFullFrame { height, width } => {
            assert_eq!(height, 832);
            assert_eq!(width, 1216);
        }
        other => panic!("Expected UnboundedFullFrame, got: {other:?}"),
    }

    // Now decompose into 32-row bands and run bounded dispatches
    let bands: Vec<TileSpec> = (0..832)
        .step_by(32)
        .map(|start| TileSpec::banded(start, 32, 1216, 1).expect("banded spec"))
        .collect();
    assert_eq!(bands.len(), 26);

    for band in &bands {
        let res = gemm_bf16_band(
            &mut guard,
            band,
            &a,
            &b,
            &mut c,
            832,
            1216,
            64,
            band.start_row,
            band.rows,
            None,
        );
        assert!(res.is_ok(), "Banded launch must succeed");
    }

    assert_eq!(
        guard.dispatch_count(),
        26,
        "All 26 band dispatches must have passed through guard"
    );
}

#[test]
#[ignore]
fn test_10x_stress_benchmark_832x1216_without_gpu_reset() {
    let _lock = gpu_test_lock();
    let dev = HipDevice::first().expect("HipDevice::first should succeed");
    dev.set_current().expect("set_current should succeed");

    let stream = HipStream::create().expect("HipStream::create should succeed");
    let mut guard = DispatchGuard::new();
    let mut sched = YieldScheduler::new(4); // Rule 2: yield every 4 dispatches

    let height = 832u32;
    let width = 1216u32;
    let k = 4096u32; // Representative DiT linear projection dimension
    let band_rows = 32u32;

    println!("\n=== Starting 10x Stress Benchmark @832x1216 (k={k}, bands=26) ===");
    println!("GPU: {} ({})", dev.name, dev.gcn_arch);

    // Allocate GPU buffers
    let a_full = GpuBuffer::<bf16>::alloc((height * k) as usize).expect("alloc a_full");
    let b = GpuBuffer::<bf16>::alloc((k * width) as usize).expect("alloc b");
    let mut c_full = GpuBuffer::<bf16>::alloc((height * width) as usize).expect("alloc c_full");

    let bands: Vec<TileSpec> = (0..height)
        .step_by(band_rows as usize)
        .map(|start| TileSpec::banded(start, band_rows, width, 1).expect("banded spec"))
        .collect();
    assert_eq!(bands.len(), 26);

    let num_iterations = 10;
    let total_dispatches = num_iterations * bands.len();

    let start_time = Instant::now();
    let mut total_yields = 0;

    for iter in 0..num_iterations {
        let iter_start = Instant::now();

        for band in &bands {
            gemm_bf16_band(
                &mut guard,
                band,
                &a_full,
                &b,
                &mut c_full,
                height,
                width,
                k,
                band.start_row,
                band.rows,
                Some(&stream),
            )
            .expect("gemm_bf16_band");

            if sched
                .step_and_yield_hip(Some(&stream))
                .expect("step_and_yield_hip")
            {
                total_yields += 1;
            }
        }

        stream.synchronize().expect("stream synchronize");
        let iter_dt = iter_start.elapsed();
        println!(
            "Iteration {:02}/10 finished in {:.2} ms (dispatches: {})",
            iter + 1,
            iter_dt.as_secs_f64() * 1000.0,
            guard.dispatch_count()
        );
    }

    let elapsed = start_time.elapsed();
    let total_secs = elapsed.as_secs_f64();

    // 2 * M * N * K * iterations
    let total_flops = 2.0 * (height as f64) * (width as f64) * (k as f64) * (num_iterations as f64);
    let tflops = total_flops / (total_secs * 1e12);

    println!("\n=== Benchmark Results ===");
    println!("Completed 10/10 iterations with ZERO GPU watchdog reset!");
    println!("Total dispatches: {}", guard.dispatch_count());
    assert_eq!(guard.dispatch_count() as usize, total_dispatches);
    println!("Total yields (10ms cooperative sleeps): {total_yields}");
    println!("Total time: {:.3} s", total_secs);
    println!(
        "Effective throughput: {:.2} TFLOPS (including cooperative yield sleeps)",
        tflops
    );
}

#[test]
#[ignore]
fn test_hip_dequant_q8_0_and_transpose_correctness() {
    let _lock = gpu_test_lock();
    let dev = HipDevice::first().expect("HipDevice::first");
    dev.set_current().expect("set_current");

    // 1. Dequantize Q8_0 test: create 2 blocks (64 elements)
    // Block format: 2 bytes half float + 32 bytes int8 = 34 bytes
    let mut raw_bytes = Vec::new();
    // Block 0: scale = 0.5 (half float 0x3800), qs = -16..15
    raw_bytes.extend_from_slice(&0x3800u16.to_le_bytes());
    for i in 0..32i8 {
        raw_bytes.push((i - 16) as u8);
    }
    // Block 1: scale = 2.0 (half float 0x4000), qs = 0..31
    raw_bytes.extend_from_slice(&0x4000u16.to_le_bytes());
    for i in 0..32i8 {
        raw_bytes.push(i as u8);
    }

    let dev_raw = GpuBuffer::from_host_slice(&raw_bytes).expect("upload raw q8");
    let mut dev_out = GpuBuffer::<bf16>::alloc(64).expect("alloc dev_out");
    kokorin_backend::dequant_q8_0(&dev_raw, &mut dev_out, 64, None).expect("dequant_q8_0");

    let out_host = dev_out.to_vec().expect("download out");
    for (i, out) in out_host.iter().enumerate().take(32) {
        let expected = ((i as f32) - 16.0) * 0.5;
        let actual = out.to_f32();
        assert!(
            (actual - expected).abs() < 1e-3,
            "Mismatch at {i}: {actual} vs {expected}"
        );
    }
    for (i, out) in out_host.iter().enumerate().skip(32) {
        let expected = ((i - 32) as f32) * 2.0;
        let actual = out.to_f32();
        assert!(
            (actual - expected).abs() < 1e-3,
            "Mismatch at {i}: {actual} vs {expected}"
        );
    }

    // 2. Transpose test: 64x128 matrix
    let rows = 64;
    let cols = 128;
    let mut host_mat = vec![bf16::ZERO; rows * cols];
    for r in 0..rows {
        for c in 0..cols {
            host_mat[r * cols + c] = bf16::from_f32((r * 100 + c) as f32);
        }
    }
    let dev_mat = GpuBuffer::from_host_slice(&host_mat).expect("upload mat");
    let mut dev_trans = GpuBuffer::<bf16>::alloc(rows * cols).expect("alloc trans");
    kokorin_backend::transpose_bf16(&dev_mat, &mut dev_trans, cols, rows, None)
        .expect("transpose_bf16");
    let host_trans = dev_trans.to_vec().expect("download trans");

    for r in 0..rows {
        for c in 0..cols {
            let orig = host_mat[r * cols + c];
            let transposed = host_trans[c * rows + r];
            assert_eq!(orig, transposed, "Mismatch at r={r}, c={c}");
        }
    }
}

#[test]
#[ignore]
fn test_hip_dequant_q8_0_transpose_fused_parity() {
    let _lock = gpu_test_lock();
    let dev = HipDevice::first().expect("HipDevice::first");
    dev.set_current().expect("set_current");

    // Tile-boundary coverage: out_features is not a multiple of the 128-row
    // tile, in_features is a multiple of 32 (Q8 superblocks) but not of the
    // other tile edges; the third case is a clean multiple of both.
    for &(in_features, out_features) in &[
        (96usize, 300usize),
        (256, 350),
        (1024, 512),
    ] {
        let elements = in_features * out_features;
        let blocks = elements / 32;

        // Deterministic pseudo-random Q8_0 payload: scales cycle through a
        // few half values (including zero), quantized bytes from an LCG.
        let scales = [0x3800u16, 0x4000, 0x3C00, 0x0000]; // 0.5, 2.0, 1.0, 0.0
        let mut raw = Vec::with_capacity(blocks * 34);
        let mut state = 12345u32;
        for b in 0..blocks {
            let bits = scales[b % scales.len()];
            raw.extend_from_slice(&bits.to_le_bytes());
            for _ in 0..32 {
                state = state.wrapping_mul(1664525).wrapping_add(1013904223);
                raw.push(((state >> 24) & 0xFF) as u8);
            }
        }

        let dev_raw = GpuBuffer::from_host_slice(&raw).expect("upload raw q8");

        // Reference: the two-kernel path — dequant to the linear matrix
        // `[out_features, in_features]`, then transpose to `[in_features,
        // out_features]`.
        let mut lin = GpuBuffer::<bf16>::alloc(elements).expect("alloc lin");
        kokorin_backend::dequant_q8_0(&dev_raw, &mut lin, elements, None).expect("dequant_q8_0");
        let mut t_ref = GpuBuffer::<bf16>::alloc(elements).expect("alloc t_ref");
        kokorin_backend::transpose_bf16(&lin, &mut t_ref, in_features, out_features, None)
            .expect("transpose_bf16");

        // Fused: one pass straight into the transposed matrix.
        let mut t_fused = GpuBuffer::<bf16>::alloc(elements).expect("alloc t_fused");
        kokorin_backend::dequant_q8_0_transpose_bf16(
            &dev_raw,
            &mut t_fused,
            in_features,
            out_features,
            None,
        )
        .expect("dequant_q8_0_transpose_bf16");

        let ref_host = t_ref.to_vec().expect("download t_ref");
        let fused_host = t_fused.to_vec().expect("download t_fused");
        assert_eq!(
            ref_host.len(),
            fused_host.len(),
            "shape mismatch for {in_features}x{out_features}"
        );
        let mismatches = ref_host
            .iter()
            .zip(fused_host.iter())
            .filter(|&(a, b)| a != b)
            .count();
        assert_eq!(
            mismatches, 0,
            "fused kernel differs from the two-kernel path at {mismatches} elements \
             for {in_features}x{out_features}"
        );
        println!(
            "[TEST] fused dequant+transpose {in_features}x{out_features}: bit-identical \
             to dequant_q8_0 + transpose_bf16"
        );
    }
}

#[test]
#[ignore]
fn test_hip_vae_conv2d_parity() {
    let _lock = gpu_test_lock();
    let dev = HipDevice::first().expect("HipDevice::first should succeed");
    dev.set_current().expect("set_current should succeed");

    let c_in = 4;
    let c_out = 8;
    let h = 8;
    let w = 8;

    let input_len = c_in * h * w;
    let weight_len = c_out * c_in * 3 * 3;
    let out_len = c_out * h * w;

    let host_in: Vec<f32> = (0..input_len).map(|i| (i as f32) * 0.05).collect();
    let host_w: Vec<f32> = (0..weight_len).map(|i| ((i as f32) * 0.02) - 0.5).collect();
    let host_b: Vec<f32> = (0..c_out).map(|i| (i as f32) * 0.1).collect();

    // CPU 3x3 conv with pad 1 reference
    let mut cpu_out = vec![0.0f32; out_len];
    for oc in 0..c_out {
        let b = host_b[oc];
        for oy in 0..h {
            for ox in 0..w {
                let mut sum = b;
                for ic in 0..c_in {
                    let w_base = (oc * c_in + ic) * 9;
                    let in_ch = &host_in[ic * h * w..(ic + 1) * h * w];
                    for ky in 0..3 {
                        let iy = (oy as isize) - 1 + (ky as isize);
                        if iy < 0 || iy >= h as isize {
                            continue;
                        }
                        for kx in 0..3 {
                            let ix = (ox as isize) - 1 + (kx as isize);
                            if ix < 0 || ix >= w as isize {
                                continue;
                            }
                            let val = in_ch[(iy as usize) * w + (ix as usize)];
                            let weight = host_w[w_base + ky * 3 + kx];
                            sum += val * weight;
                        }
                    }
                }
                cpu_out[oc * h * w + oy * w + ox] = sum;
            }
        }
    }

    // GPU conv2d_3x3_pad1_f32
    let dev_in = GpuBuffer::from_host_slice(&host_in).expect("upload in");
    let dev_w = GpuBuffer::from_host_slice(&host_w).expect("upload w");
    let dev_b = GpuBuffer::from_host_slice(&host_b).expect("upload b");
    let mut dev_out = GpuBuffer::<f32>::alloc(out_len).expect("alloc out");

    kokorin_backend::conv2d_3x3_pad1_f32(
        &dev_in,
        &dev_w,
        Some(&dev_b),
        &mut dev_out,
        c_in,
        c_out,
        h,
        w,
        None,
    )
    .expect("conv2d_3x3_pad1_f32");

    let gpu_out = dev_out.to_vec().expect("download gpu_out");

    let mut max_diff = 0.0f32;
    for i in 0..out_len {
        let diff = (gpu_out[i] - cpu_out[i]).abs();
        if diff > max_diff {
            max_diff = diff;
        }
    }

    println!("[TEST] conv2d_3x3_pad1_f32 max_diff = {:.6e}", max_diff);
    assert!(max_diff < 5e-4, "Max diff exceeds 5e-4: {max_diff}");
}

/// The two riders the Q8-resident LoRA bake runs: a low-rank delta folded into
/// one band of a device-resident f32 matrix (`gemm_f32_band_offset`, `beta=1`,
/// so the fold needs no separate axpy), then a requant that reads that SAME
/// matrix at the band's row offset (`requant_q8_band_offset`). Rows outside the
/// band must stay untouched by both, the fold must match the host reference,
/// and the packed bytes must match `requant_q8_f32_cpu` — which is what
/// `lora::merge_tensor_raw` packs, i.e. the bake's own oracle.
#[test]
#[ignore]
fn test_hip_q8_bake_riders_fold_band_and_requant_from_row_offset() {
    let _lock = gpu_test_lock();
    let dev = HipDevice::first().expect("HipDevice::first should succeed");
    dev.set_current().expect("set_current should succeed");

    let mut guard = DispatchGuard::new();

    let rows_total = 10usize;
    let band_start_row = 3usize;
    let band_rows = 7usize; // < 128 (rule 2)
    let cols = 96usize; // 3 Q8_0 blocks per row
    let rank = 8usize;
    let scale = 0.75f32;
    assert!(cols.is_multiple_of(Q8_0_BLOCK_ELEMS));
    let row_bytes = (cols / Q8_0_BLOCK_ELEMS) * Q8_0_BLOCK_BYTES;

    // Deterministic pseudo-random base matrix (the dequant stand-in) and
    // adapter operands in the bake's orientations: b [rows, rank], a [rank, cols].
    let base: Vec<f32> = (0..rows_total * cols)
        .map(|i| (i as f32 * 0.013).sin() * 1.5)
        .collect();
    let lora_b: Vec<f32> = (0..rows_total * rank)
        .map(|i| (i as f32 * 0.71).cos())
        .collect();
    let lora_a: Vec<f32> = (0..rank * cols).map(|i| (i as f32 * 0.29).sin()).collect();

    let mut product = vec![0.0f32; band_rows * cols];
    for r in 0..band_rows {
        for c in 0..cols {
            let mut acc = 0.0f32;
            for kk in 0..rank {
                acc += lora_b[(band_start_row + r) * rank + kk] * lora_a[kk * cols + c];
            }
            product[r * cols + c] = acc;
        }
    }
    let merged_band: Vec<f32> = (0..band_rows * cols)
        .map(|i| base[band_start_row * cols + i] + scale * product[i])
        .collect();
    let ref_bytes = requant_q8_f32_cpu(&merged_band, cols);

    let sentinel = 0xA5u8;
    let mut merged_gpu = GpuBuffer::from_host_slice(&base).expect("merged_gpu");
    let d_b = GpuBuffer::from_host_slice(&lora_b).expect("d_b");
    let d_a = GpuBuffer::from_host_slice(&lora_a).expect("d_a");
    let mut dst_gpu =
        GpuBuffer::from_host_slice(&vec![sentinel; rows_total * row_bytes]).expect("dst_gpu");

    let spec = TileSpec::banded(band_start_row as u32, band_rows as u32, cols as u32, 1)
        .expect("banded spec");
    gemm_f32_band_offset(
        &mut guard,
        &spec,
        &d_b,
        band_start_row * rank,
        &d_a,
        0,
        &mut merged_gpu,
        band_start_row * cols,
        band_rows as u32,
        cols as u32,
        rank as u32,
        scale,
        1.0,
        None,
    )
    .expect("gemm_f32_band_offset");
    requant_q8_band_offset(
        &mut guard,
        &spec,
        &merged_gpu,
        band_start_row,
        &mut dst_gpu,
        band_start_row,
        band_rows,
        cols,
        None,
    )
    .expect("requant_q8_band_offset");

    assert_eq!(
        guard.dispatch_count(),
        2,
        "one banded fold plus one banded requant, never per-row launches"
    );

    let merged = merged_gpu.to_vec().expect("read back merged");
    for r in 0..rows_total {
        let row = &merged[r * cols..(r + 1) * cols];
        if r < band_start_row || r >= band_start_row + band_rows {
            assert_eq!(
                row,
                &base[r * cols..(r + 1) * cols],
                "row {r} outside the band was folded"
            );
        } else {
            let want = &merged_band[(r - band_start_row) * cols..(r - band_start_row + 1) * cols];
            for (c, (&got, &want)) in row.iter().zip(want.iter()).enumerate() {
                let tol = 1e-5 * want.abs().max(1.0);
                assert!(
                    (got - want).abs() <= tol,
                    "merged [{r},{c}] = {got}, host reference {want}"
                );
            }
        }
    }

    let got = dst_gpu.to_vec().expect("read back q8");
    for (r, chunk) in got.chunks_exact(row_bytes).enumerate() {
        if r >= band_start_row && r < band_start_row + band_rows {
            continue;
        }
        assert!(
            chunk.iter().all(|&b| b == sentinel),
            "row {r} outside the band was requantized"
        );
    }
    let band_bytes = &got[band_start_row * row_bytes..(band_start_row + band_rows) * row_bytes];
    assert_eq!(
        band_bytes,
        &ref_bytes[..],
        "requant from a staging row offset must match the CPU oracle byte-exactly"
    );
    println!(
        "[TEST] q8 bake riders: {band_rows}x{cols} band folded with beta=1 and requantized from staging row {band_start_row}, {} blocks byte-exact",
        ref_bytes.len() / Q8_0_BLOCK_BYTES
    );
}

/// The strided-batched banded GEMM (ONE host launch carrying all complete
/// bands) must land in the same numeric band as the per-band loop: both
/// against the CPU f32-accumulate reference, and against each
/// other. 500 rows = 3 complete 127-row bands + a 119-row tail, so the tail
/// path is exercised too.
#[test]
#[ignore]
fn test_hip_gemm_bf16_band_batched_parity_vs_per_band() {
    let _lock = gpu_test_lock();
    let dev = HipDevice::first().expect("HipDevice::first should succeed");
    dev.set_current().expect("set_current should succeed");

    let full_m = 500u32;
    let n = 192u32;
    let k = 160u32;
    let band = 127u32;

    let a_host: Vec<bf16> = (0..(full_m * k) as usize)
        .map(|i| bf16::from_f32(((i % 29) as f32 - 14.0) * 0.07))
        .collect();
    let b_host: Vec<bf16> = (0..(k * n) as usize)
        .map(|i| bf16::from_f32(((i % 31) as f32 - 15.0) * 0.05))
        .collect();

    let mut c_cpu = vec![bf16::from_f32(0.0); (full_m * n) as usize];
    for row in 0..full_m as usize {
        for col in 0..n as usize {
            let mut sum = 0.0f32;
            for p in 0..k as usize {
                sum +=
                    a_host[row * k as usize + p].to_f32() * b_host[p * n as usize + col].to_f32();
            }
            c_cpu[row * n as usize + col] = bf16::from_f32(sum);
        }
    }

    let a_gpu = GpuBuffer::from_host_slice(&a_host).expect("a_gpu");
    let b_gpu = GpuBuffer::from_host_slice(&b_host).expect("b_gpu");

    // Batched: complete bands in ONE guarded launch, tail band per-band.
    let mut guard_batched = DispatchGuard::new();
    let mut c_batched = GpuBuffer::<bf16>::alloc((full_m * n) as usize).expect("c_batched");
    let full_bands = full_m / band;
    let batched_served = {
        let spec = TileSpec::banded(0, band, n, 1).expect("batched spec");
        kokorin_backend::gemm_bf16_band_batched(
            &mut guard_batched,
            &spec,
            &a_gpu,
            &b_gpu,
            &mut c_batched,
            full_m,
            n,
            k,
            band,
            full_bands,
            None,
        )
        .expect("gemm_bf16_band_batched should dispatch")
    };
    assert!(batched_served, "hipBLASLt must serve the batched band GEMM");
    let tail_start = full_bands * band;
    {
        let mut guard = DispatchGuard::new();
        let spec = TileSpec::banded(tail_start, full_m - tail_start, n, 1).expect("tail spec");
        gemm_bf16_band(
            &mut guard,
            &spec,
            &a_gpu,
            &b_gpu,
            &mut c_batched,
            full_m,
            n,
            k,
            tail_start,
            full_m - tail_start,
            None,
        )
        .expect("tail band should dispatch");
    }

    // Per-band loop (the reference form).
    let mut guard_loop = DispatchGuard::new();
    let mut c_loop = GpuBuffer::<bf16>::alloc((full_m * n) as usize).expect("c_loop");
    let mut start_row = 0u32;
    while start_row < full_m {
        let rows = band.min(full_m - start_row);
        let spec = TileSpec::banded(start_row, rows, n, 1).expect("loop spec");
        gemm_bf16_band(
            &mut guard_loop,
            &spec,
            &a_gpu,
            &b_gpu,
            &mut c_loop,
            full_m,
            n,
            k,
            start_row,
            rows,
            None,
        )
        .expect("per-band gemm should dispatch");
        start_row += rows;
    }

    let batched_host = c_batched.to_vec().expect("read c_batched");
    let loop_host = c_loop.to_vec().expect("read c_loop");
    let cos_cpu_batched = cosine_similarity_bf16(&c_cpu, &batched_host);
    let cos_cpu_loop = cosine_similarity_bf16(&c_cpu, &loop_host);
    let cos_cross = cosine_similarity_bf16(&batched_host, &loop_host);
    println!(
        "banded-batch GEMM [{full_m}x{k}]x[{k}x{n}] bands={full_bands}+tail: cos(cpu)={cos_cpu_batched:.6}, \
         per-band cos(cpu)={cos_cpu_loop:.6}, cos(batched,loop)={cos_cross:.6}"
    );
    assert!(
        cos_cpu_batched >= 0.999,
        "batched vs CPU: {cos_cpu_batched:.6}"
    );
    assert!(cos_cpu_loop >= 0.999, "per-band vs CPU: {cos_cpu_loop:.6}");
    assert!(cos_cross >= 0.999, "batched vs per-band: {cos_cross:.6}");
}

/// Whole-sequence Kᵀ staging (one launch, `t_base = 0`, `rows = num_tokens`)
/// must be byte-identical to the per-band loop over the same kernel: same
/// kernel, disjoint output writes, deterministic grid.
#[test]
#[ignore]
fn test_hip_attention_transpose_kt_full_parity_vs_per_band() {
    let _lock = gpu_test_lock();
    let dev = HipDevice::first().expect("HipDevice::first should succeed");
    dev.set_current().expect("set_current should succeed");

    let num_tokens = 300usize;
    let num_heads = 2usize;
    let head_dim = 128usize;
    let hidden = num_heads * head_dim;

    let k_host: Vec<bf16> = (0..num_tokens * hidden)
        .map(|i| bf16::from_f32(((i % 37) as f32 - 18.0) * 0.03))
        .collect();
    let k_gpu = GpuBuffer::from_host_slice(&k_host).expect("k_gpu");
    let mut kt_full = GpuBuffer::<bf16>::alloc(num_tokens * hidden).expect("kt_full");
    let mut kt_bands = GpuBuffer::<bf16>::alloc(num_tokens * hidden).expect("kt_bands");

    attention_transpose_kt_full(&k_gpu, &mut kt_full, num_tokens, num_heads, head_dim, None)
        .expect("kt full staging should dispatch");

    let mut guard = DispatchGuard::new();
    let mut start = 0usize;
    while start < num_tokens {
        let rows = 127.min(num_tokens - start);
        let spec =
            TileSpec::banded(start as u32, rows as u32, hidden as u32, 1).expect("kt band spec");
        attention_transpose_kt_band(
            &mut guard,
            &spec,
            &k_gpu,
            &mut kt_bands,
            start,
            rows,
            num_tokens,
            num_heads,
            head_dim,
            None,
        )
        .expect("kt band staging should dispatch");
        start += rows;
    }

    let full_host = kt_full.to_vec().expect("read kt_full");
    let bands_host = kt_bands.to_vec().expect("read kt_bands");
    let differing = full_host
        .iter()
        .zip(bands_host.iter())
        .filter(|(a, b)| a.to_bits() != b.to_bits())
        .count();
    assert_eq!(
        differing, 0,
        "full K^T staging must be bit-identical to the per-band loop"
    );
    // Layout spot check: kt[h][d][t] == k[t][h*head_dim + d].
    for &(t, h, d) in &[(0usize, 0usize, 0usize), (299, 1, 127), (150, 0, 64)] {
        let kt_idx = h * head_dim * num_tokens + d * num_tokens + t;
        let k_idx = t * hidden + h * head_dim + d;
        assert_eq!(
            full_host[kt_idx].to_f32(),
            k_host[k_idx].to_f32(),
            "kt layout mismatch at t={t} h={h} d={d}"
        );
    }
    println!(
        "[TEST] attention_transpose_kt_full: {num_tokens} tokens x {hidden} dims bit-identical to per-band loop"
    );
}

// ---------------------------------------------------------------------------
// Training kernels: rope_3d_forward_f32, rmsnorm_heads f32, modulation/gate
// residual f32 forward, dequant_q8_0_f32.
// ---------------------------------------------------------------------------

fn flat_spec(rows: u32, cols: u32) -> TileSpec {
    TileSpec::full_frame(rows, cols, 1).expect("flat spec")
}

/// f32 Q8_0 dequant must be BIT-IDENTICAL to the host block oracle
/// (`d * float(q)`, f16 scale) — the block-parity gate depends on it.
#[test]
#[ignore]
fn test_hip_dequant_q8_0_f32_parity_vs_host() {
    let _lock = gpu_test_lock();
    let dev = HipDevice::first().expect("HipDevice::first should succeed");
    dev.set_current().expect("set_current should succeed");

    let mut guard = DispatchGuard::new();

    // 4 superblocks of 32 elements = 128 elements, cols multiple of 32.
    let cols = 32usize;
    let rows = 4usize;
    let values: Vec<f32> = (0..rows * cols)
        .map(|i| ((i % 17) as f32 - 8.0) * 3.5)
        .collect();
    let raw = requant_q8_f32_cpu(&values, cols);
    assert_eq!(raw.len(), rows * cols / 32 * Q8_0_BLOCK_BYTES);

    // Host oracle: parse the same 34-byte blocks.
    let mut host_ref = vec![0.0f32; rows * cols];
    for (block, slots) in raw
        .as_chunks::<Q8_0_BLOCK_BYTES>()
        .0
        .iter()
        .zip(host_ref.as_chunks_mut::<32>().0.iter_mut())
    {
        let d = half::f16::from_le_bytes([block[0], block[1]]).to_f32();
        for (q, slot) in block[2..].iter().zip(slots.iter_mut()) {
            *slot = d * f32::from(*q as i8);
        }
    }

    let raw_gpu = GpuBuffer::from_host_slice(&raw).expect("raw_gpu");
    let mut out_gpu = GpuBuffer::<f32>::alloc(rows * cols).expect("out_gpu");

    let spec = flat_spec(rows as u32, cols as u32);
    dequant_q8_0_f32(&mut guard, &spec, &raw_gpu, &mut out_gpu, rows * cols, None)
        .expect("dequant_q8_0_f32");

    let got = out_gpu.to_vec().expect("out to_vec");
    let mut max_diff = 0.0f32;
    let mut bit_exact = true;
    for (g, w) in got.iter().zip(&host_ref) {
        max_diff = max_diff.max((g - w).abs());
        if g.to_bits() != w.to_bits() {
            bit_exact = false;
        }
    }
    println!("[TEST] dequant_q8_0_f32 vs host: bit_exact = {bit_exact}, max_diff = {max_diff:.3e}");
    assert!(
        bit_exact,
        "dequant_q8_0_f32 must be bit-identical to the host oracle"
    );
    assert_eq!(guard.dispatch_count(), 1);
}

// ---------------------------------------------------------------------------
// Joint sequence: row-selected modulation/gate-residual f32 kernels +
// the block-causal pad mask (parity vs the in-file CPU oracles).
// ---------------------------------------------------------------------------

// ---------------------------------------------------------------------------
// bf16 twins: per-head RMSNorm, row-selected modulation/gate backward,
// SwiGLU backward, block-causal mask, transposed-A GEMM (delta + f32acc).
// CPU twins are inline f32 loops over bf16-rounded inputs (the repo pattern);
// gates follow the bf16 precedents (norm_backward_tests 5e-2, silu 0.02).
// ---------------------------------------------------------------------------
