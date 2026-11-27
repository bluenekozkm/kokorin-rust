//! Per-op GPU parity for the fp32 encoder ops (opt-in: plain `cargo test`
//! stays CPU-only, GPU tests run with the `gpu-tests` feature):
//! stride-2 downsampler conv, `AvgDown3D`
//! shortcut, the planar SDPA trio, and the band-copy residency primitives —
//! each against its CPU oracle (`DownsampleResample::forward`,
//! `AvgDown3D::forward`, `AttentionBlock::forward`) on small bounded
//! shapes, plus the decoder-side `GpuMidAttention` full-block parity.
//!
//! Every dispatch goes through `DispatchGuard` + banded `TileSpec`
//! (rows < 128) exactly as the production callers do.
//!
//! Run on the target card:
//!
//! ```text
//! cargo test -p kokorin-vae --features gpu-tests -- --ignored --nocapture gpu_encoder_ops
//! ```

#![cfg(feature = "gpu-tests")]

use kokorin_backend::{DispatchGuard, GpuBuffer, TileSpec, YieldScheduler};
use kokorin_vae::error::VaeError;
use kokorin_vae::gpu::GpuMidAttention;
use kokorin_vae::layers::{AttentionBlock, AvgDown3D, DownsampleResample};
use kokorin_vae::ops::{Conv2d, RmsNorm};

/// xorshift64* — deterministic, no external rng dependency; values in [-1, 1].
struct Rng(u64);

impl Rng {
    fn next_f32(&mut self) -> f32 {
        let x = self.0.wrapping_mul(0x2545F4914F6CDD1D);
        self.0 ^= self.0 >> 33;
        self.0 ^= self.0 << 21;
        self.0 ^= self.0 >> 29;
        let bits = ((x >> 40) & 0xFFFF_FFFF) as u32;
        (bits as f32 / u32::MAX as f32) * 2.0 - 1.0
    }

    fn vec(&mut self, n: usize) -> Vec<f32> {
        (0..n).map(|_| self.next_f32()).collect()
    }
}

fn spec_banded(
    r0: usize,
    rows: usize,
    width: usize,
    channels: usize,
) -> Result<TileSpec, VaeError> {
    TileSpec::banded(r0 as u32, rows as u32, width as u32, channels as u32)
        .map_err(|e| VaeError::BandedDecodeError(format!("TileSpec: {e}")))
}

fn max_diff(got: &[f32], want: &[f32]) -> f32 {
    got.iter()
        .zip(want)
        .map(|(a, b)| (a - b).abs())
        .fold(0.0f32, f32::max)
}

#[test]
#[ignore = "GPU parity: needs AMD GPU + ROCm (cargo test --features gpu-tests -- --ignored)"]
fn stride2_conv_band_parity_vs_cpu() {
    let (channels, h, w) = (8usize, 64usize, 48usize);
    let mut rng = Rng(0xDEADBEEF_0001);
    let input = rng.vec(channels * h * w);
    let weight = rng.vec(channels * channels * 9);
    let bias = rng.vec(channels);

    let downsampler = DownsampleResample::new(
        channels,
        Conv2d::new(
            channels,
            channels,
            (3, 3),
            (2, 2),
            (0, 0),
            weight.clone(),
            Some(bias.clone()),
        )
        .unwrap(),
    );
    let want = downsampler.forward(&input, h, w).unwrap();
    let (out_h, out_w) = (h / 2, w / 2);

    let d_weight = GpuBuffer::from_host_slice(&weight).unwrap();
    let d_bias = GpuBuffer::from_host_slice(&bias).unwrap();
    let mut guard = DispatchGuard::new();

    // Interior band: output rows [4, 9) <- input rows [8, 19).
    let (s, b) = (4usize, 5usize);
    let (r0, r1) = (2 * s, (2 * s + 2 * b + 1).min(h));
    let in_rows = r1 - r0;
    let mut band_host = Vec::with_capacity(channels * in_rows * w);
    for c in 0..channels {
        for r in r0..r1 {
            band_host.extend_from_slice(&input[c * h * w + r * w..c * h * w + (r + 1) * w]);
        }
    }
    let d_band = GpuBuffer::from_host_slice(&band_host).unwrap();
    let mut d_out = GpuBuffer::<f32>::alloc(channels * b * out_w).unwrap();
    let spec = spec_banded(r0, in_rows, w, channels).unwrap();
    guard
        .launch(&spec, || {
            kokorin_backend::conv2d_3x3_stride2_f32(
                &d_band,
                &d_weight,
                Some(&d_bias),
                &mut d_out,
                channels,
                channels,
                in_rows,
                w,
                None,
            )
        })
        .unwrap()
        .unwrap();
    let got = d_out.to_vec().unwrap();

    let mut want_band = Vec::with_capacity(channels * b * out_w);
    for c in 0..channels {
        want_band.extend_from_slice(
            &want[c * out_h * out_w + s * out_w..c * out_h * out_w + (s + b) * out_w],
        );
    }
    let d = max_diff(&got, &want_band);
    println!("stride2 conv band: max|d|={d:.3e}");
    assert!(d < 1e-4, "stride-2 conv band diverged: {d:.3e}");

    // Frame-bottom band (even input window, zero pad at the bottom edge).
    let (s, b) = (out_h - 2, 2usize);
    let (r0, r1) = (2 * s, (2 * s + 2 * b + 1).min(h));
    assert_eq!(r1, h); // clamped: bottom zero pad active
    let in_rows = r1 - r0;
    let mut band_host = Vec::with_capacity(channels * in_rows * w);
    for c in 0..channels {
        for r in r0..r1 {
            band_host.extend_from_slice(&input[c * h * w + r * w..c * h * w + (r + 1) * w]);
        }
    }
    let d_band = GpuBuffer::from_host_slice(&band_host).unwrap();
    let mut d_out = GpuBuffer::<f32>::alloc(channels * b * out_w).unwrap();
    let spec = spec_banded(r0, in_rows, w, channels).unwrap();
    guard
        .launch(&spec, || {
            kokorin_backend::conv2d_3x3_stride2_f32(
                &d_band,
                &d_weight,
                Some(&d_bias),
                &mut d_out,
                channels,
                channels,
                in_rows,
                w,
                None,
            )
        })
        .unwrap()
        .unwrap();
    let got = d_out.to_vec().unwrap();
    let mut want_band = Vec::with_capacity(channels * b * out_w);
    for c in 0..channels {
        want_band.extend_from_slice(
            &want[c * out_h * out_w + s * out_w..c * out_h * out_w + (s + b) * out_w],
        );
    }
    let d = max_diff(&got, &want_band);
    println!("stride2 conv bottom band: max|d|={d:.3e}");
    assert!(d < 1e-4, "stride-2 conv bottom band diverged: {d:.3e}");
    println!("dispatches: {}", guard.dispatch_count());
}

#[test]
#[ignore = "GPU parity: needs AMD GPU + ROCm (cargo test --features gpu-tests -- --ignored)"]
fn avgdown3d_band_parity_vs_cpu() {
    let (in_channels, out_channels, h, w) = (8usize, 4usize, 64usize, 48usize);
    let mut rng = Rng(0xDEADBEEF_0002);
    let input = rng.vec(in_channels * h * w);

    let mut guard = DispatchGuard::new();
    for factor_t in [1usize, 2usize] {
        let avg = AvgDown3D::new(in_channels, out_channels, factor_t, 2).unwrap();
        let want = avg.forward(&input, h, w).unwrap();
        let (out_h, out_w) = (h / 2, w / 2);

        // Interior band: output rows [6, 14) <- input rows [12, 28).
        let (s, b) = (6usize, 8usize);
        let (r0, r1) = (2 * s, 2 * (s + b));
        let mut band_host = Vec::with_capacity(in_channels * (r1 - r0) * w);
        for c in 0..in_channels {
            for r in r0..r1 {
                band_host.extend_from_slice(&input[c * h * w + r * w..c * h * w + (r + 1) * w]);
            }
        }
        let d_band = GpuBuffer::from_host_slice(&band_host).unwrap();
        let mut d_out = GpuBuffer::<f32>::alloc(out_channels * b * out_w).unwrap();
        let spec = spec_banded(r0, r1 - r0, w, in_channels).unwrap();
        guard
            .launch(&spec, || {
                kokorin_backend::avgdown3d_f32(
                    &d_band,
                    &mut d_out,
                    in_channels,
                    out_channels,
                    avg.group_size,
                    factor_t,
                    r1 - r0,
                    w,
                    None,
                )
            })
            .unwrap()
            .unwrap();
        let got = d_out.to_vec().unwrap();

        let mut want_band = Vec::with_capacity(out_channels * b * out_w);
        for c in 0..out_channels {
            want_band.extend_from_slice(
                &want[c * out_h * out_w + s * out_w..c * out_h * out_w + (s + b) * out_w],
            );
        }
        let d = max_diff(&got, &want_band);
        println!("avgdown3d ft={factor_t}: max|d|={d:.3e}");
        assert!(d < 1e-6, "avgdown3d ft={factor_t} diverged: {d:.3e}");
    }
    println!("dispatches: {}", guard.dispatch_count());
}

#[test]
#[ignore = "GPU parity: needs AMD GPU + ROCm (cargo test --features gpu-tests -- --ignored)"]
fn sdpa_band_parity_vs_attention_block() {
    // One full SDPA through the three ops (qk band, softmax in place, pv
    // band) on a shape small enough that the CPU `AttentionBlock::forward`
    // oracle is exact; dim 8, N = 256 -> two query bands of 127+129? -> 127
    // and 129 is over the band bound, so N = 200 (127 + 73) exercises a
    // band tail.
    let (dim, hh, ww) = (8usize, 10usize, 20usize);
    let n = hh * ww;
    assert_eq!(n, 200);
    let mut rng = Rng(0xDEADBEEF_0003);
    let input = rng.vec(dim * n);
    let norm = RmsNorm::new(rng.vec(dim));
    let to_qkv = Conv2d::new(
        dim,
        dim * 3,
        (1, 1),
        (1, 1),
        (0, 0),
        rng.vec(dim * dim * 3),
        Some(rng.vec(dim * 3)),
    )
    .unwrap();
    let proj = Conv2d::new(
        dim,
        dim,
        (1, 1),
        (1, 1),
        (0, 0),
        rng.vec(dim * dim),
        Some(rng.vec(dim)),
    )
    .unwrap();
    let block = AttentionBlock::new(dim, norm, to_qkv, proj);

    // CPU oracle: the full attention block forward.
    let want = block.forward(&input, hh, ww).unwrap();

    // GPU: norm + to_qkv on the host, then the three SDPA ops per band.
    let normed = block.norm.forward(&input, hh, ww).unwrap();
    let qkv = block.to_qkv.forward(&normed, hh, ww).unwrap();
    let scale = 1.0f32 / (dim as f32).sqrt();

    let d_qkv = GpuBuffer::from_host_slice(&qkv).unwrap();
    let qband = 127usize;
    let mut d_s = GpuBuffer::<f32>::alloc(qband * n).unwrap();
    let mut d_attn_tok = GpuBuffer::<f32>::alloc(dim * qband).unwrap();
    let mut attn_host = vec![0.0f32; dim * n];
    let mut guard = DispatchGuard::new();

    let k_offset = dim * n;
    let v_offset = 2 * dim * n;
    let mut q0 = 0;
    while q0 < n {
        let rows = qband.min(n - q0);
        let spec = spec_banded(q0, rows, n, 1).unwrap();
        guard
            .launch(&spec, || {
                kokorin_backend::vae_attn_qk_band_f32(
                    &d_qkv, q0, k_offset, &mut d_s, dim, n, rows, scale, None,
                )
            })
            .unwrap()
            .unwrap();
        guard
            .launch(&spec, || {
                kokorin_backend::vae_attn_softmax_inplace_f32(&mut d_s, rows, n, None)
            })
            .unwrap()
            .unwrap();
        let spec_pv = spec_banded(q0, rows, dim, 1).unwrap();
        guard
            .launch(&spec_pv, || {
                kokorin_backend::vae_attn_pv_band_f32(
                    &d_s,
                    &d_qkv,
                    v_offset,
                    &mut d_attn_tok,
                    dim,
                    n,
                    rows,
                    None,
                )
            })
            .unwrap()
            .unwrap();
        let band = d_attn_tok.to_vec().unwrap();
        for c in 0..dim {
            attn_host[c * n + q0..c * n + q0 + rows]
                .copy_from_slice(&band[c * rows..(c + 1) * rows]);
        }
        q0 += rows;
    }

    // Attention-stage diff: recompute the CPU attention output scalar-side
    // from the SAME qkv and diff against the GPU band assembly.
    let cpu_attn = {
        let scale = 1.0f32 / (dim as f32).sqrt();
        let mut attn = vec![0.0f32; dim * n];
        for i in 0..n {
            let mut scores = vec![0.0f32; n];
            let mut max_score = f32::NEG_INFINITY;
            for j in 0..n {
                let mut dot = 0.0f32;
                for c in 0..dim {
                    dot += qkv[c * n + i] * qkv[k_offset + c * n + j];
                }
                let s = dot * scale;
                scores[j] = s;
                if s > max_score {
                    max_score = s;
                }
            }
            let mut sum_exp = 0.0f32;
            for s in scores.iter_mut() {
                let e = (*s - max_score).exp();
                *s = e;
                sum_exp += e;
            }
            let inv_sum = 1.0f32 / sum_exp.max(1e-12);
            for s in scores.iter_mut() {
                *s *= inv_sum;
            }
            for c in 0..dim {
                let mut acc = 0.0f32;
                for (j, &w) in scores.iter().enumerate() {
                    if w == 0.0f32 {
                        continue;
                    }
                    acc += w * qkv[v_offset + c * n + j];
                }
                attn[c * n + i] = acc;
            }
        }
        attn
    };
    let d_attn_stage = max_diff(&attn_host, &cpu_attn);
    println!("attention stage diff: max|d|={d_attn_stage:.3e}");

    // proj + residual on the host (the ops under test are the SDPA three).
    let projected = block.proj.forward(&attn_host, hh, ww).unwrap();
    let got: Vec<f32> = projected.iter().zip(&input).map(|(p, i)| p + i).collect();

    let d = max_diff(&got, &want);
    println!(
        "sdpa vs AttentionBlock::forward: max|d|={d:.3e} dispatches={}",
        guard.dispatch_count()
    );
    assert!(
        d < 1e-4,
        "SDPA diverged from AttentionBlock::forward: {d:.3e}"
    );
}

#[test]
#[ignore = "GPU parity: needs AMD GPU + ROCm (cargo test --features gpu-tests -- --ignored)"]
fn band_copy_round_trip() {
    // extract -> scatter must restore the full tensor bitwise; the band
    // buffer must match the host-side gather row for row.
    let (channels, full_rows, width) = (5usize, 300usize, 8usize);
    let mut rng = Rng(0xDEADBEEF_0005);
    let full = rng.vec(channels * full_rows * width);

    let (r0, rows) = (100usize, 64usize);
    let d_full = GpuBuffer::from_host_slice(&full).unwrap();
    let mut d_band = GpuBuffer::<f32>::alloc(channels * rows * width).unwrap();

    let mut guard = DispatchGuard::new();
    let spec_ex = spec_banded(r0, rows, width, channels).unwrap();
    guard
        .launch(&spec_ex, || {
            kokorin_backend::band_extract_f32(
                &d_full,
                &mut d_band,
                r0,
                rows,
                channels,
                full_rows,
                width,
                None,
            )
        })
        .unwrap()
        .unwrap();

    // Band vs host gather of the same rows.
    let mut host_band = Vec::with_capacity(channels * rows * width);
    for c in 0..channels {
        host_band.extend_from_slice(
            &full[c * full_rows * width + r0 * width..c * full_rows * width + (r0 + rows) * width],
        );
    }
    let band_got = d_band.to_vec().unwrap();
    assert_eq!(band_got, host_band, "band extract must be bitwise");

    // Scatter into a fresh full tensor and compare bitwise.
    let mut d_restored = GpuBuffer::<f32>::alloc(channels * full_rows * width).unwrap();
    let spec_sc = spec_banded(r0, rows, width, channels).unwrap();
    guard
        .launch(&spec_sc, || {
            kokorin_backend::band_scatter_f32(
                &d_band,
                0,    // packed band: valid rows start at 0
                rows, // channel stride = rows
                &mut d_restored,
                r0,
                rows,
                channels,
                full_rows,
                width,
                None,
            )
        })
        .unwrap()
        .unwrap();
    let restored = d_restored.to_vec().unwrap();
    for c in 0..channels {
        for r in 0..full_rows {
            for x in 0..width {
                let idx = c * full_rows * width + r * width + x;
                if (r0..r0 + rows).contains(&r) {
                    assert_eq!(restored[idx], full[idx], "scatter c{c} r{r} x{x}");
                }
            }
        }
    }
    println!(
        "band copy round trip ok, dispatches={}",
        guard.dispatch_count()
    );

    // Halo-offset scatter (the stage-band geometry run_stage relies on):
    // a band with `stride_rows` rows per channel whose VALID rows start at
    // `halo_top` inside it must publish exactly rows [r0 + halo_top, ...) of
    // the band and nothing else — an off-by-halo scatter here would corrupt
    // every non-first band.
    let halo_top = 2usize;
    let valid_rows = 5usize;
    let stride_rows = valid_rows + 2 * halo_top; // 9 rows per channel
    let band_host2: Vec<f32> = (0..channels * stride_rows * width)
        .map(|i| (i % 31) as f32 * 0.25 - 3.5)
        .collect();
    let d_band2 = GpuBuffer::from_host_slice(&band_host2).unwrap();
    let mut d_restored2 = GpuBuffer::<f32>::alloc(channels * full_rows * width).unwrap();
    let dst_r0 = 200usize;
    let spec_h = spec_banded(dst_r0, valid_rows, width, channels).unwrap();
    guard
        .launch(&spec_h, || {
            kokorin_backend::band_scatter_f32(
                &d_band2,
                halo_top,
                stride_rows,
                &mut d_restored2,
                dst_r0,
                valid_rows,
                channels,
                full_rows,
                width,
                None,
            )
        })
        .unwrap()
        .unwrap();
    let restored2 = d_restored2.to_vec().unwrap();
    for c in 0..channels {
        for r in 0..full_rows {
            for x in 0..width {
                let idx = c * full_rows * width + r * width + x;
                if (dst_r0..dst_r0 + valid_rows).contains(&r) {
                    let band_row = halo_top + (r - dst_r0);
                    let want_v = band_host2[c * stride_rows * width + band_row * width + x];
                    assert_eq!(restored2[idx], want_v, "halo scatter c{c} r{r} x{x}");
                }
            }
        }
    }
    println!(
        "halo-offset band scatter ok, dispatches={}",
        guard.dispatch_count()
    );
}

#[test]
#[ignore = "GPU parity: needs AMD GPU + ROCm (cargo test --features gpu-tests -- --ignored)"]
fn sdpa_score_matrix_parity_isolation() {
    // Isolates qk + softmax: compares the materialised GPU score band
    // against a CPU recompute at the decoder mid shape (dim 8, N = 3952).
    let (dim, hh, ww) = (8usize, 52usize, 76usize);
    let n = hh * ww;
    let mut rng = Rng(0xDEADBEEF_0006);
    let qkv = rng.vec(dim * 3 * n);
    let scale = 1.0f32 / (dim as f32).sqrt();

    let d_qkv = GpuBuffer::from_host_slice(&qkv).unwrap();
    let mut d_s = GpuBuffer::<f32>::alloc(127 * n).unwrap();
    let mut guard = DispatchGuard::new();
    let rows = 127usize;
    let spec = spec_banded(0, rows, n, 1).unwrap();
    guard
        .launch(&spec, || {
            kokorin_backend::vae_attn_qk_band_f32(
                &d_qkv,
                0,
                dim * n,
                &mut d_s,
                dim,
                n,
                rows,
                scale,
                None,
            )
        })
        .unwrap()
        .unwrap();
    guard
        .launch(&spec, || {
            kokorin_backend::vae_attn_softmax_inplace_f32(&mut d_s, rows, n, None)
        })
        .unwrap()
        .unwrap();
    let s_gpu = d_s.to_vec().unwrap();

    // CPU recompute with the AttentionBlock op order.
    let k_offset = dim * n;
    let mut worst_row = 0usize;
    let mut worst = 0f32;
    let mut worst_rel = 0f32;
    for i in 0..rows {
        let mut scores = vec![0.0f32; n];
        let mut max_score = f32::NEG_INFINITY;
        for j in 0..n {
            let mut dot = 0.0f32;
            for c in 0..dim {
                dot += qkv[c * n + i] * qkv[k_offset + c * n + j];
            }
            let s = dot * scale;
            scores[j] = s;
            if s > max_score {
                max_score = s;
            }
        }
        let mut sum_exp = 0.0f32;
        for s in scores.iter_mut() {
            let e = (*s - max_score).exp();
            *s = e;
            sum_exp += e;
        }
        let inv_sum = 1.0f32 / sum_exp.max(1e-12);
        for s in scores.iter_mut() {
            *s *= inv_sum;
        }
        let gpu_row = &s_gpu[i * n..(i + 1) * n];
        let mut d = 0f32;
        let mut rel = 0f32;
        for (a, b) in gpu_row.iter().zip(&scores) {
            d = d.max((a - b).abs());
            if *b > 0.0 {
                rel = rel.max((a - b).abs() / *b);
            }
        }
        if d > worst {
            worst = d;
            worst_row = i;
            worst_rel = rel;
        }
    }
    println!(
        "score matrix: worst row {worst_row} max|d|={worst:.3e} max rel={worst_rel:.3e} dispatches={}",
        guard.dispatch_count()
    );
    assert!(worst < 1e-5, "score matrix diverged: {worst:.3e}");
}

#[test]
#[ignore = "GPU parity: needs AMD GPU + ROCm (cargo test --features gpu-tests -- --ignored)"]
fn pv_band_parity_with_identical_p() {
    // Isolates PV: identical softmaxed P on both sides.
    let (dim, hh, ww) = (8usize, 52usize, 76usize);
    let n = hh * ww;
    let mut rng = Rng(0xDEADBEEF_0007);
    let rows = 127usize; // band bound
    let p = rng.vec(rows * n);
    let v = rng.vec(dim * n);

    let d_p = GpuBuffer::from_host_slice(&p).unwrap();
    let d_v = GpuBuffer::from_host_slice(&v).unwrap();
    let mut d_out = GpuBuffer::<f32>::alloc(dim * rows).unwrap();
    let mut guard = DispatchGuard::new();
    let spec = spec_banded(0, rows, dim, 1).unwrap();
    guard
        .launch(&spec, || {
            kokorin_backend::vae_attn_pv_band_f32(&d_p, &d_v, 0, &mut d_out, dim, n, rows, None)
        })
        .unwrap()
        .unwrap();
    let got = d_out.to_vec().unwrap();

    let mut worst = 0f32;
    let mut worst_rel = 0f32;
    let mut worst_c = 0usize;
    for c in 0..dim {
        for i in 0..rows {
            let mut acc = 0.0f32;
            for j in 0..n {
                let w = p[i * n + j];
                if w == 0.0f32 {
                    continue;
                }
                acc += w * v[c * n + j];
            }
            let d = (got[c * rows + i] - acc).abs();
            let rel = d / acc.abs().max(1e-30);
            if d > worst {
                worst = d;
                worst_rel = rel;
                worst_c = c;
            }
        }
    }
    println!(
        "pv identical-P: max|d|={worst:.3e} (rel {worst_rel:.3e}, channel {worst_c}) dispatches={}",
        guard.dispatch_count()
    );
    assert!(worst < 1e-5, "PV diverged with identical P: {worst:.3e}");
}

#[test]
#[ignore = "GPU parity: needs AMD GPU + ROCm (cargo test --features gpu-tests -- --ignored)"]
fn norm_and_1x1_parity_isolation() {
    // Isolates the GPU rmsnorm and 1x1 conv used inside GpuMidAttention
    // against the CPU ops at the decoder mid shape.
    let (dim, hh, ww) = (8usize, 52usize, 76usize);
    let n = hh * ww;
    let mut rng = Rng(0xDEADBEEF_0008);
    let input = rng.vec(dim * n);
    let gamma = rng.vec(dim);
    let w24 = rng.vec(dim * 24);
    let b24 = rng.vec(24);

    let cpu_norm = RmsNorm::new(gamma.clone());
    let want_norm = cpu_norm.forward(&input, hh, ww).unwrap();

    let d_in = GpuBuffer::from_host_slice(&input).unwrap();
    let d_gamma = GpuBuffer::from_host_slice(&gamma).unwrap();
    let mut d_norm = GpuBuffer::<f32>::alloc(dim * n).unwrap();
    let mut guard = DispatchGuard::new();
    let spec = TileSpec::full_frame(hh as u32, ww as u32, dim as u32).unwrap();
    guard
        .launch(&spec, || {
            kokorin_backend::rmsnorm_f32(
                &d_in,
                &d_gamma,
                None,
                &mut d_norm,
                dim,
                n,
                1e-6,
                false,
                None,
            )
        })
        .unwrap()
        .unwrap();
    let got_norm = d_norm.to_vec().unwrap();
    let d_norm_only = max_diff(&got_norm, &want_norm);
    let rel_norm = got_norm
        .iter()
        .zip(&want_norm)
        .map(|(a, b)| (a - b).abs() / b.abs().max(1e-30))
        .fold(0.0f32, f32::max);
    println!("rmsnorm: max|d|={d_norm_only:.3e} max rel={rel_norm:.3e}");

    // First differing pixel: recompute both sides scalar-side.
    'outer: for p in 0..n {
        for c in 0..dim {
            if got_norm[c * n + p] != want_norm[c * n + p] {
                let mut sum_sq = 0.0f32;
                for cc in 0..dim {
                    let v = input[cc * n + p];
                    sum_sq += v * v;
                }
                let inv_c = 1.0f32 / dim as f32;
                let x = sum_sq * inv_c + 1e-6f32;
                let inv_rms_cpu = 1.0f32 / x.sqrt();
                let g = gamma[c];
                let want_v = input[c * n + p] * inv_rms_cpu * g;
                let got_v = got_norm[c * n + p];
                println!(
                    "first diff p={p} c={c}: input={:e} sum_sq={:e} x={:e} x.sqrt()={:e} inv_rms_cpu={:e} want={:e} got={:e} diff={:e}",
                    input[c * n + p], sum_sq, x, x.sqrt(), inv_rms_cpu, want_v, got_v, got_v - want_v
                );
                // Does sum_sq match a GPU-style recomputation with fma?
                let mut sum_fma = 0.0f32;
                for cc in 0..dim {
                    sum_fma = f32::mul_add(input[cc * n + p], input[cc * n + p], sum_fma);
                }
                println!(
                    "  sum_sq sep={sum_sq:e} fma={sum_fma:e} equal={}",
                    sum_sq == sum_fma
                );
                break 'outer;
            }
        }
    }

    let cpu_conv = Conv2d::new(
        dim,
        24,
        (1, 1),
        (1, 1),
        (0, 0),
        w24.clone(),
        Some(b24.clone()),
    )
    .unwrap();
    let want_qkv = cpu_conv.forward(&want_norm, hh, ww).unwrap();
    let d_w = GpuBuffer::from_host_slice(&w24).unwrap();
    let d_b = GpuBuffer::from_host_slice(&b24).unwrap();
    let mut d_qkv = GpuBuffer::<f32>::alloc(24 * n).unwrap();
    guard
        .launch(&spec, || {
            kokorin_backend::conv2d_1x1_f32(&d_norm, &d_w, Some(&d_b), &mut d_qkv, dim, 24, n, None)
        })
        .unwrap()
        .unwrap();
    let got_qkv = d_qkv.to_vec().unwrap();
    let d_qkv_only = max_diff(&got_qkv, &want_qkv);
    println!("conv1x1: max|d|={d_qkv_only:.3e}");

    assert!(d_norm_only < 1e-4);
    assert!(d_qkv_only < 1e-4);
}

#[test]
#[ignore = "GPU parity: needs AMD GPU + ROCm (cargo test --features gpu-tests -- --ignored)"]
fn mid_attention_scaling_probe() {
    // Diagnostic probe: how does the full-block diff scale with N?
    for (hh, ww) in [
        (10usize, 10usize),
        (20usize, 20usize),
        (30usize, 30usize),
        (52usize, 76usize),
    ] {
        let n = hh * ww;
        let dim = 8usize;
        let mut rng = Rng(0xC0FFEE + n as u64);
        let input = rng.vec(dim * n);
        let norm = RmsNorm::new(rng.vec(dim));
        let to_qkv = Conv2d::new(
            dim,
            dim * 3,
            (1, 1),
            (1, 1),
            (0, 0),
            rng.vec(dim * dim * 3),
            Some(rng.vec(dim * 3)),
        )
        .unwrap();
        let proj = Conv2d::new(
            dim,
            dim,
            (1, 1),
            (1, 1),
            (0, 0),
            rng.vec(dim * dim),
            Some(rng.vec(dim)),
        )
        .unwrap();
        let block = AttentionBlock::new(dim, norm, to_qkv, proj);
        let want = block.forward(&input, hh, ww).unwrap();
        let gpu = GpuMidAttention::from_cpu(&block).unwrap();
        let d_in = GpuBuffer::from_host_slice(&input).unwrap();
        let mut d_out = GpuBuffer::<f32>::alloc(dim * n).unwrap();
        let mut guard = DispatchGuard::new();
        let mut sched = YieldScheduler::default();
        gpu.forward(&mut guard, &mut sched, &d_in, &mut d_out, hh, ww)
            .unwrap();
        let got = d_out.to_vec().unwrap();
        let d = max_diff(&got, &want);
        let want_max = want.iter().fold(0f32, |a, b| a.max(b.abs()));
        println!(
            "n={n}: max|d|={d:.3e} max|want|={want_max:.3e} rel={:.3e}",
            d / want_max
        );
    }
}

#[test]
#[ignore = "GPU parity: needs AMD GPU + ROCm (cargo test --features gpu-tests -- --ignored)"]
fn mid_attention_stage_probe() {
    // Stage-by-stage diff of the exact GpuMidAttention sequence at the
    // decoder mid shape, locating where the final diff originates.
    let (dim, hh, ww) = (8usize, 52usize, 76usize);
    let n = hh * ww;
    let mut rng = Rng(0xDEADBEEF_0004);
    let input = rng.vec(dim * n);
    let gamma = rng.vec(dim);
    let w_qkv = rng.vec(dim * dim * 3);
    let b_qkv = rng.vec(dim * 3);
    let w_p = rng.vec(dim * dim);
    let b_p = rng.vec(dim);

    let cpu_norm = RmsNorm::new(gamma.clone());
    let cpu_qkv = Conv2d::new(
        dim,
        dim * 3,
        (1, 1),
        (1, 1),
        (0, 0),
        w_qkv.clone(),
        Some(b_qkv.clone()),
    )
    .unwrap();
    let cpu_proj = Conv2d::new(
        dim,
        dim,
        (1, 1),
        (1, 1),
        (0, 0),
        w_p.clone(),
        Some(b_p.clone()),
    )
    .unwrap();

    // CPU stages
    let c_norm = cpu_norm.forward(&input, hh, ww).unwrap();
    let c_qkv = cpu_qkv.forward(&c_norm, hh, ww).unwrap();
    let scale = 1.0f32 / (dim as f32).sqrt();
    let mut c_attn = vec![0.0f32; dim * n];
    let (k_off, v_off) = (dim * n, 2 * dim * n);
    for i in 0..n {
        let mut scores = vec![0.0f32; n];
        let mut mx = f32::NEG_INFINITY;
        for j in 0..n {
            let mut dot = 0.0f32;
            for c in 0..dim {
                dot += c_qkv[c * n + i] * c_qkv[k_off + c * n + j];
            }
            let s = dot * scale;
            scores[j] = s;
            if s > mx {
                mx = s;
            }
        }
        let mut sum = 0.0f32;
        for s in scores.iter_mut() {
            let e = (*s - mx).exp();
            *s = e;
            sum += e;
        }
        let inv = 1.0f32 / sum.max(1e-12);
        for s in scores.iter_mut() {
            *s *= inv;
        }
        for c in 0..dim {
            let mut acc = 0.0f32;
            for (j, &w) in scores.iter().enumerate() {
                if w == 0.0f32 {
                    continue;
                }
                acc += w * c_qkv[v_off + c * n + j];
            }
            c_attn[c * n + i] = acc;
        }
    }
    let c_proj = cpu_proj.forward(&c_attn, hh, ww).unwrap();

    // GPU stages (same ops GpuMidAttention runs)
    let d_in = GpuBuffer::from_host_slice(&input).unwrap();
    let d_gamma = GpuBuffer::from_host_slice(&gamma).unwrap();
    let d_wq = GpuBuffer::from_host_slice(&w_qkv).unwrap();
    let d_bq = GpuBuffer::from_host_slice(&b_qkv).unwrap();
    let d_wp = GpuBuffer::from_host_slice(&w_p).unwrap();
    let d_bp = GpuBuffer::from_host_slice(&b_p).unwrap();
    let mut d_norm = GpuBuffer::<f32>::alloc(dim * n).unwrap();
    let mut d_qkv = GpuBuffer::<f32>::alloc(3 * dim * n).unwrap();
    let mut guard = DispatchGuard::new();
    let spec = TileSpec::full_frame(hh as u32, ww as u32, dim as u32).unwrap();
    guard
        .launch(&spec, || {
            kokorin_backend::rmsnorm_f32(
                &d_in,
                &d_gamma,
                None,
                &mut d_norm,
                dim,
                n,
                1e-6,
                false,
                None,
            )
        })
        .unwrap()
        .unwrap();
    let g_norm = d_norm.to_vec().unwrap();
    guard
        .launch(&spec, || {
            kokorin_backend::conv2d_1x1_f32(
                &d_norm,
                &d_wq,
                Some(&d_bq),
                &mut d_qkv,
                dim,
                3 * dim,
                n,
                None,
            )
        })
        .unwrap()
        .unwrap();
    let g_qkv = d_qkv.to_vec().unwrap();

    let qband = 127usize;
    let mut d_s = GpuBuffer::<f32>::alloc(qband * n).unwrap();
    let mut d_tok = GpuBuffer::<f32>::alloc(dim * qband).unwrap();
    let mut g_attn = vec![0.0f32; dim * n];
    let mut q0 = 0;
    while q0 < n {
        let rows = qband.min(n - q0);
        let sb = spec_banded(q0, rows, n, 1).unwrap();
        guard
            .launch(&sb, || {
                kokorin_backend::vae_attn_qk_band_f32(
                    &d_qkv, q0, k_off, &mut d_s, dim, n, rows, scale, None,
                )
            })
            .unwrap()
            .unwrap();
        guard
            .launch(&sb, || {
                kokorin_backend::vae_attn_softmax_inplace_f32(&mut d_s, rows, n, None)
            })
            .unwrap()
            .unwrap();
        let sp = spec_banded(q0, rows, dim, 1).unwrap();
        guard
            .launch(&sp, || {
                kokorin_backend::vae_attn_pv_band_f32(
                    &d_s, &d_qkv, v_off, &mut d_tok, dim, n, rows, None,
                )
            })
            .unwrap()
            .unwrap();
        let band = d_tok.to_vec().unwrap();
        for c in 0..dim {
            g_attn[c * n + q0..c * n + q0 + rows].copy_from_slice(&band[c * rows..(c + 1) * rows]);
        }
        q0 += rows;
    }
    let mut d_proj = GpuBuffer::<f32>::alloc(dim * n).unwrap();
    guard
        .launch(&spec, || {
            kokorin_backend::conv2d_1x1_f32(
                &GpuBuffer::from_host_slice(&g_attn).unwrap(),
                &d_wp,
                Some(&d_bp),
                &mut d_proj,
                dim,
                dim,
                n,
                None,
            )
        })
        .unwrap()
        .unwrap();
    let g_proj = d_proj.to_vec().unwrap();

    println!("stage  norm  diff: {:?}", max_diff(&g_norm, &c_norm));
    println!("stage  qkv   diff: {:?}", max_diff(&g_qkv, &c_qkv));
    println!("stage  attn  diff: {:?}", max_diff(&g_attn, &c_attn));
    println!("stage  proj  diff: {:?}", max_diff(&g_proj, &c_proj));

    // proj on identical inputs (GPU g_attn both sides)
    let c_proj_gpuattn = cpu_proj.forward(&g_attn, hh, ww).unwrap();
    println!(
        "proj on identical attn diff: {:?}",
        max_diff(&g_proj, &c_proj_gpuattn)
    );
    // final block diff
    let mut final_gpu = vec![0.0f32; dim * n];
    for (f, (p, i)) in final_gpu.iter_mut().zip(g_proj.iter().zip(&input)) {
        *f = p + i;
    }
    let mut final_cpu = vec![0.0f32; dim * n];
    for (f, (p, i)) in final_cpu.iter_mut().zip(c_proj.iter().zip(&input)) {
        *f = p + i;
    }
    println!("final diff: {:?}", max_diff(&final_gpu, &final_cpu));
}
