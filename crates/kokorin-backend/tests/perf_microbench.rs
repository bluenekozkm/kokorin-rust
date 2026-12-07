//! Bounded GPU micro-benchmarks for the denoise hot path.
//!
//! Every dispatch here stays inside the ring-safety bounds (bands < 128 rows,
//! no full-frame kernel), so the measurements cost a couple of seconds of GPU
//! time and cannot stall the desktop. Run on the target card:
//!
//! ```text
//! cargo test --features gpu-tests -- -p kokorin-backend --ignored --nocapture bench
//! ```
//!
//! Purpose: separate the GEMM share of a denoise step (7 GEMMs x 32 blocks over
//! the joint sequence) from the attention share and the host round-trip share,
//! so optimization effort lands on the measured bottleneck.

#![cfg(feature = "gpu-tests")]

use half::bf16;
use kokorin_backend::{
    attention_block_causal_bf16, attention_flash_band, attention_matmul_pv_band,
    attention_matmul_qk_band, attention_softmax_inplace, attention_transpose_kt_band,
    build_attn_tiles, gemm_bf16_band, layernorm_bf16, tile_plan_bytes, AttnBand, BackendError,
    DispatchGuard, GpuBuffer, HipDevice, HipStream, TileSpec, ATTN_BQ,
};
use std::time::Instant;

/// Reference DiT geometry: hidden 4096, MLP inner 12288, 32 heads x 128.
/// The production joint sequence at 832x1216 is 4016 tokens (64 text rows +
/// 52x76 = 3952 target tokens). `SEQ` pins to the production 4016 tokens,
/// not the 4976-token diagnostic ceiling.
const HIDDEN: usize = 4096;
const MLP_INNER: usize = 12_288;
const HEADS: usize = 32;
const HEAD_DIM: usize = 128;
const SEQ: usize = PROD_T;
/// Measured production joint sequence at the 832x1216 reference class.
const PROD_T: usize = 4_016;
/// Text rows in the production layout (embed cache emits 64 valid rows).
const PROD_TXT: usize = 64;
/// Largest legal band height under `BAND_MIN_RESOLUTION` (rows must be < 128).
const BAND_MAX: u32 = 127;
const BAND_SMALL: u32 = 64;

fn sync(stream: &HipStream) {
    stream.synchronize().expect("stream synchronize");
}

fn bench_ms(
    label: &str,
    reps: usize,
    stream: &HipStream,
    mut launch: impl FnMut() -> Result<(), BackendError>,
) -> f64 {
    launch().expect("warmup launch");
    sync(stream);
    let start = Instant::now();
    for _ in 0..reps {
        launch().expect("bench launch");
    }
    sync(stream);
    let per = start.elapsed().as_secs_f64() * 1000.0 / reps as f64;
    println!("{label}: {per:.3} ms per rep");
    per
}

/// One banded GEMM (rows `m`) as `m / band_height` guarded launches.
fn banded_gemm(
    guard: &mut DispatchGuard,
    a: &GpuBuffer<bf16>,
    b: &GpuBuffer<bf16>,
    c: &mut GpuBuffer<bf16>,
    m: u32,
    n: u32,
    k: u32,
    band: u32,
    stream: &HipStream,
) -> Result<(), BackendError> {
    let mut row = 0u32;
    while row < m {
        let rows = band.min(m - row);
        let spec = TileSpec::banded(row, rows, n, 1)?;
        gemm_bf16_band(guard, &spec, a, b, c, m, n, k, row, rows, Some(stream))?;
        row += rows;
    }
    Ok(())
}

#[test]
#[ignore]
fn bench_gemm_bf16_throughput_reference_shapes() {
    let dev = HipDevice::first().expect("HipDevice::first");
    dev.set_current().expect("set_current");
    println!(
        "device '{}' arch {gcn_arch} CUs {cus}",
        dev.name,
        gcn_arch = dev.gcn_arch,
        cus = dev.multiprocessor_count
    );
    let stream = HipStream::create().expect("HipStream::create");
    let mut guard = DispatchGuard::new();

    // Attention projections: [m, 4096] x [4096, 4096].
    let a_host: Vec<bf16> = (0..SEQ * HIDDEN)
        .map(|i| bf16::from_f32(((i % 23) as f32 - 11.0) * 0.01))
        .collect();
    let b_attn_host: Vec<bf16> = (0..HIDDEN * HIDDEN)
        .map(|i| bf16::from_f32(((i % 19) as f32 - 9.0) * 0.01))
        .collect();
    let b_mlp_host: Vec<bf16> = (0..HIDDEN * MLP_INNER)
        .map(|i| bf16::from_f32(((i % 29) as f32 - 14.0) * 0.01))
        .collect();

    let a = GpuBuffer::from_host_slice(&a_host).expect("alloc a");
    let b_attn = GpuBuffer::from_host_slice(&b_attn_host).expect("alloc b_attn");
    let b_mlp = GpuBuffer::from_host_slice(&b_mlp_host).expect("alloc b_mlp");
    let mut c_attn = GpuBuffer::<bf16>::alloc(SEQ * HIDDEN).expect("alloc c_attn");
    let mut c_mlp = GpuBuffer::<bf16>::alloc(SEQ * MLP_INNER).expect("alloc c_mlp");

    // Single-launch throughput at the two candidate band heights (attention shape).
    for band in [BAND_SMALL, BAND_MAX] {
        let reps = 10;
        bench_ms(
            &format!("gemm attn band {band} (1 launch)"),
            reps,
            &stream,
            || {
                let spec = TileSpec::banded(0, band, HIDDEN as u32, 1)?;
                gemm_bf16_band(
                    &mut guard,
                    &spec,
                    &a,
                    &b_attn,
                    &mut c_attn,
                    band,
                    HIDDEN as u32,
                    HIDDEN as u32,
                    0,
                    band,
                    Some(&stream),
                )
            },
        );
    }

    // Full-sequence GEMM, attention shape (to_q / to_k / to_v / to_out), and
    // MLP shape (gate / proj / down). One denoise step runs 7 of these x 32 blocks.
    for (label, b, c, n) in [
        ("attn 4096x4096", &b_attn, &mut c_attn, HIDDEN as u32),
        ("mlp 4096x12288", &b_mlp, &mut c_mlp, MLP_INNER as u32),
    ] {
        for band in [BAND_SMALL, BAND_MAX] {
            bench_ms(
                &format!("gemm {} seq {} band {}", label, SEQ, band),
                3,
                &stream,
                || {
                    banded_gemm(
                        &mut guard,
                        &a,
                        b,
                        c,
                        SEQ as u32,
                        n,
                        HIDDEN as u32,
                        band,
                        &stream,
                    )
                },
            );
        }
    }

    // Derived numbers for one denoise step.
    let attn_flops = 2.0 * SEQ as f64 * (HIDDEN * HIDDEN) as f64;
    let mlp_flops = 2.0 * SEQ as f64 * (HIDDEN * MLP_INNER) as f64;
    println!(
        "per-step GEMM budget: 4 x attn {attn_flops:.3e} + 3 x mlp {mlp_flops:.3e} = {} FLOP x 32 blocks",
        4.0 * attn_flops + 3.0 * mlp_flops
    );
}

/// Sustained GEMM loop: a single denoise step runs the equivalent of ~300 of
/// these launches, so a per-rep slowdown here is clock/power throttling rather
/// than a kernel defect. Prints the first, middle and last third averages.
#[test]
#[ignore]
fn bench_gemm_sustained_clock_check() {
    let dev = HipDevice::first().expect("HipDevice::first");
    dev.set_current().expect("set_current");
    let stream = HipStream::create().expect("HipStream::create");
    let mut guard = DispatchGuard::new();

    let a_host: Vec<bf16> = (0..SEQ * HIDDEN)
        .map(|i| bf16::from_f32(((i % 23) as f32 - 11.0) * 0.01))
        .collect();
    let b_host: Vec<bf16> = (0..HIDDEN * MLP_INNER)
        .map(|i| bf16::from_f32(((i % 29) as f32 - 14.0) * 0.01))
        .collect();
    let a = GpuBuffer::from_host_slice(&a_host).expect("alloc a");
    let b = GpuBuffer::from_host_slice(&b_host).expect("alloc b");
    let mut c = GpuBuffer::<bf16>::alloc(SEQ * MLP_INNER).expect("alloc c");

    let reps = 45;
    let mut times = Vec::with_capacity(reps);
    for _ in 0..reps {
        let start = Instant::now();
        banded_gemm(
            &mut guard,
            &a,
            &b,
            &mut c,
            SEQ as u32,
            MLP_INNER as u32,
            HIDDEN as u32,
            BAND_MAX,
            &stream,
        )
        .expect("banded gemm");
        sync(&stream);
        times.push(start.elapsed().as_secs_f64() * 1000.0);
    }
    let third = reps / 3;
    let avg = |slice: &[f64]| slice.iter().copied().sum::<f64>() / slice.len() as f64;
    println!(
        "mlp GEMM sustained {reps} reps: first {first:.2} ms, middle {mid:.2} ms, last {last:.2} ms",
        first = avg(&times[..third]),
        mid = avg(&times[third..2 * third]),
        last = avg(&times[2 * third..]),
    );
}

#[test]
#[ignore]
fn bench_attention_block_causal_share() {
    let dev = HipDevice::first().expect("HipDevice::first");
    dev.set_current().expect("set_current");
    let stream = HipStream::create().expect("HipStream::create");

    // Bounded sequence sizes: one launch stays inside the ring-timeout window.
    // Cost scales ~quadratically with the token count, so the 4976-token cost is
    // extrapolated; a super-quadratic growth curve means cache/occupancy loss.
    let hidden = HEADS * HEAD_DIM;
    for tokens in [512usize, 1024, 2048] {
        let qkv_host: Vec<bf16> = (0..tokens * hidden)
            .map(|i| bf16::from_f32(((i % 31) as f32 - 15.0) * 0.02))
            .collect();

        let q = GpuBuffer::from_host_slice(&qkv_host).expect("alloc q");
        let k = GpuBuffer::from_host_slice(&qkv_host).expect("alloc k");
        let v = GpuBuffer::from_host_slice(&qkv_host).expect("alloc v");
        let mut out = GpuBuffer::<bf16>::alloc(tokens * hidden).expect("alloc out");

        // Text-only mask (image ids -1): pure causal, half the key set.
        let ids_text: Vec<i32> = vec![-1; tokens];
        let ids_text_gpu = GpuBuffer::from_host_slice(&ids_text).expect("alloc ids text");

        // Single image block: every query attends to every key (the target-image case).
        let ids_image: Vec<i32> = vec![0; tokens];
        let ids_image_gpu = GpuBuffer::from_host_slice(&ids_image).expect("alloc ids image");

        let reps = if tokens <= 1024 { 3 } else { 2 };
        bench_ms(
            &format!("attention causal-only ({tokens} tokens)"),
            reps,
            &stream,
            || {
                attention_block_causal_bf16(
                    &q,
                    &k,
                    &v,
                    &mut out,
                    Some(&ids_text_gpu),
                    None,
                    tokens,
                    HEADS,
                    HEAD_DIM,
                    Some(&stream),
                )
            },
        );

        bench_ms(
            &format!("attention full-key ({tokens} tokens)"),
            reps,
            &stream,
            || {
                attention_block_causal_bf16(
                    &q,
                    &k,
                    &v,
                    &mut out,
                    Some(&ids_image_gpu),
                    None,
                    tokens,
                    HEADS,
                    HEAD_DIM,
                    Some(&stream),
                )
            },
        );
    }

    println!(
        "quadratic extrapolation factor 512 -> {SEQ}: {:.1}x",
        (SEQ as f64 / 512.0).powi(2)
    );
}

#[test]
#[ignore]
fn bench_elementwise_and_roundtrip_share() {
    let dev = HipDevice::first().expect("HipDevice::first");
    dev.set_current().expect("set_current");
    let stream = HipStream::create().expect("HipStream::create");

    // LayerNorm over the joint sequence: one of the ~10 elementwise passes per block.
    let x_host: Vec<bf16> = (0..SEQ * HIDDEN)
        .map(|i| bf16::from_f32(((i % 41) as f32 - 20.0) * 0.01))
        .collect();
    let x = GpuBuffer::from_host_slice(&x_host).expect("alloc x");
    let mut y = GpuBuffer::<bf16>::alloc(SEQ * HIDDEN).expect("alloc y");

    bench_ms("layernorm_bf16 over joint seq", 10, &stream, || {
        layernorm_bf16(&x, &mut y, SEQ, HIDDEN, 1e-6, Some(&stream))
    });

    // Device -> host readback of the joint sequence (per-step round trip).
    let mut host = vec![bf16::ZERO; SEQ * HIDDEN];
    bench_ms("D2H readback of joint seq (40.7 MB)", 5, &stream, || {
        x.copy_to_host(&mut host)
    });

    let mib = (SEQ * HIDDEN * 2) as f64 / (1024.0 * 1024.0);
    println!("readback payload {mib:.1} MiB; PCIe GiB/s reported by the ms above");
}

// ---------------------------------------------------------------------------
// WMMA flash attention: band-loop throughput and parity
// against the SIMT block-causal kernel.

fn qkv_pattern(tokens: usize) -> Vec<bf16> {
    (0..tokens * HIDDEN)
        .map(|i| bf16::from_f32(((i % 53) as f32 - 26.0) * 0.02))
        .collect()
}

fn allowed_fraction(mask: &str, tokens: usize) -> f64 {
    let t = tokens as f64;
    match mask {
        "full" => 1.0,
        "causal" => (t + 1.0) / (2.0 * t),
        "prod" => {
            let pairs = (PROD_TXT * (PROD_TXT + 1) / 2) as f64 + (tokens - PROD_TXT) as f64 * t;
            pairs / (t * t)
        }
        other => panic!("unknown mask {other}"),
    }
}

/// One full attention "block": every query band as a guarded flash launch.
fn flash_block(
    guard: &mut DispatchGuard,
    q: &GpuBuffer<bf16>,
    k: &GpuBuffer<bf16>,
    v: &GpuBuffer<bf16>,
    out: &mut GpuBuffer<bf16>,
    ids: &GpuBuffer<i32>,
    key_valid: Option<&GpuBuffer<u8>>,
    tiles: &GpuBuffer<u8>,
    bands: &[AttnBand],
    tokens: usize,
    stream: &HipStream,
) -> Result<(), BackendError> {
    for band in bands {
        let spec = TileSpec::banded(band.start_row, band.rows, HIDDEN as u32, 1)?;
        attention_flash_band(
            guard,
            &spec,
            q,
            k,
            v,
            out,
            Some(ids),
            key_valid,
            tiles,
            band.tile_offset,
            band.tile_count,
            tokens,
            HEADS,
            HEAD_DIM,
            Some(stream),
        )?;
    }
    Ok(())
}

#[test]
#[ignore]
fn bench_attention_flash_share() {
    let dev = HipDevice::first().expect("HipDevice::first");
    dev.set_current().expect("set_current");
    let stream = HipStream::create().expect("HipStream::create");
    let mut guard = DispatchGuard::new();

    for tokens in [2048usize, PROD_T] {
        let qkv = qkv_pattern(tokens);
        let q = GpuBuffer::from_host_slice(&qkv).expect("alloc q");
        let k = GpuBuffer::from_host_slice(&qkv).expect("alloc k");
        let v = GpuBuffer::from_host_slice(&qkv).expect("alloc v");
        let mut out = GpuBuffer::<bf16>::alloc(tokens * HIDDEN).expect("alloc out");

        // Same three mask shapes as the SIMT bench: full-key, pure causal,
        // and the production layout (PROD_TXT text rows + one image block).
        let masks: [(&str, Vec<i32>); 3] = [
            ("full", vec![0i32; tokens]),
            ("causal", vec![-1i32; tokens]),
            ("prod", {
                let mut ids = vec![-1i32; PROD_TXT];
                ids.extend(std::iter::repeat_n(1, tokens - PROD_TXT));
                ids
            }),
        ];
        for (name, ids_host) in masks {
            let ids = GpuBuffer::from_host_slice(&ids_host).expect("alloc ids");
            let plan = build_attn_tiles(&ids_host, BAND_MAX as usize, ATTN_BQ);
            let tiles = GpuBuffer::from_host_slice(&tile_plan_bytes(&plan)).expect("alloc tiles");
            let reps = 3;
            let ms = {
                flash_block(
                    &mut guard,
                    &q,
                    &k,
                    &v,
                    &mut out,
                    &ids,
                    None,
                    &tiles,
                    &plan.bands,
                    tokens,
                    &stream,
                )
                .expect("flash warmup");
                stream.synchronize().expect("sync");
                let start = Instant::now();
                for _ in 0..reps {
                    flash_block(
                        &mut guard,
                        &q,
                        &k,
                        &v,
                        &mut out,
                        &ids,
                        None,
                        &tiles,
                        &plan.bands,
                        tokens,
                        &stream,
                    )
                    .expect("flash bench");
                }
                stream.synchronize().expect("sync");
                start.elapsed().as_secs_f64() * 1000.0 / reps as f64
            };
            let f = allowed_fraction(name, tokens);
            let flop = 4.0 * (tokens as f64).powi(2) * (HEAD_DIM * HEADS) as f64 * f;
            println!(
                "flash attention {name} ({tokens} tokens, {} bands): {:.3} ms per block | {:.2} TFLOP/s useful (two-pass QK x1.5 inside)",
                plan.bands.len(),
                ms,
                flop / (ms * 1.0e-3) / 1.0e12
            );
        }
    }
}

/// Mask-cost A/B: one SIMT kernel launch at the
/// production geometry, full-key vs production mask — φ_eff directly.
#[test]
#[ignore]
fn bench_attention_mask_pair_reference_class() {
    let dev = HipDevice::first().expect("HipDevice::first");
    dev.set_current().expect("set_current");
    let stream = HipStream::create().expect("HipStream::create");
    let tokens = PROD_T;
    let qkv = qkv_pattern(tokens);
    let q = GpuBuffer::from_host_slice(&qkv).expect("alloc q");
    let k = GpuBuffer::from_host_slice(&qkv).expect("alloc k");
    let v = GpuBuffer::from_host_slice(&qkv).expect("alloc v");
    let mut out = GpuBuffer::<bf16>::alloc(tokens * HIDDEN).expect("alloc out");

    let ids_full = vec![0i32; tokens];
    let ids_full_gpu = GpuBuffer::from_host_slice(&ids_full).expect("alloc ids full");
    let ids_prod: Vec<i32> = {
        let mut ids = vec![-1i32; PROD_TXT];
        ids.extend(std::iter::repeat_n(1, tokens - PROD_TXT));
        ids
    };
    let ids_prod_gpu = GpuBuffer::from_host_slice(&ids_prod).expect("alloc ids prod");

    bench_ms(
        &format!("SIMT attention full-key ({tokens})"),
        2,
        &stream,
        || {
            attention_block_causal_bf16(
                &q,
                &k,
                &v,
                &mut out,
                Some(&ids_full_gpu),
                None,
                tokens,
                HEADS,
                HEAD_DIM,
                Some(&stream),
            )
        },
    );
    bench_ms(
        &format!("SIMT attention production mask ({tokens})"),
        2,
        &stream,
        || {
            attention_block_causal_bf16(
                &q,
                &k,
                &v,
                &mut out,
                Some(&ids_prod_gpu),
                None,
                tokens,
                HEADS,
                HEAD_DIM,
                Some(&stream),
            )
        },
    );
    let f_all = allowed_fraction("prod", tokens);
    println!("structural allowed-pair fraction at {tokens}: {f_all:.4} (phi_eff = masked ms / full ms from the lines above)");
}

/// Tolerance-based parity contract: bf16 P dominates the
/// deviation — measured 2.0e-3 relL2 against the SIMT reference, which itself
/// rounds P to bf16. The bounds below are the measured values with ~3x headroom.
///
/// Layouts are chosen to cover every kernel branch: the dense image path
/// (mode 0), a text block spanning several query tiles (mode 1), a band edge
/// with a partial tail tile, key-valid holes, and the non-contiguous
/// full-predicate fallback (mode 2).
#[test]
#[ignore]
fn test_attention_flash_parity_vs_block_causal() {
    let dev = HipDevice::first().expect("HipDevice::first");
    dev.set_current().expect("set_current");
    let stream = HipStream::create().expect("HipStream::create");
    let mut guard = DispatchGuard::new();

    let tokens = 256usize;
    let qkv = qkv_pattern(tokens);
    let q = GpuBuffer::from_host_slice(&qkv).expect("alloc q");
    let k = GpuBuffer::from_host_slice(&qkv).expect("alloc k");
    let v = GpuBuffer::from_host_slice(&qkv).expect("alloc v");
    let mut out_old = GpuBuffer::<bf16>::alloc(tokens * HIDDEN).expect("alloc out old");
    let mut out_new = GpuBuffer::<bf16>::alloc(tokens * HIDDEN).expect("alloc out new");

    let prod_ids: Vec<i32> = {
        let mut ids = vec![-1i32; 64];
        ids.extend(std::iter::repeat_n(1, tokens - 64));
        ids
    };
    // key_valid with holes: production passes null, but the padded-text path
    // must stay semantically identical.
    let key_valid: Vec<u8> = (0..tokens).map(|j| u8::from(j % 7 != 0)).collect();
    let kv_gpu = GpuBuffer::from_host_slice(&key_valid).expect("alloc kv");

    // 96 text rows split into a full 64-row tile plus a 32-row tile, then one
    // 160-row image block whose band tail is 33 rows (129 = 127 + 2 covers the
    // smallest possible tail); the text tail is also a non-BQ multiple.
    let long_text_ids: Vec<i32> = {
        let mut ids = vec![-1i32; 96];
        ids.extend(std::iter::repeat_n(1, tokens - 96));
        ids
    };
    // Non-contiguous image ids: block 1 appears after block 2 -> mode 2.
    let noncontig_ids: Vec<i32> = {
        let mut ids = vec![-1i32; 16];
        ids.extend(std::iter::repeat_n(1, 40));
        ids.extend(std::iter::repeat_n(2, 40));
        ids.extend(std::iter::repeat_n(1, tokens - 96));
        ids
    };

    let cases: [(&str, Vec<i32>, Option<&GpuBuffer<u8>>); 5] = [
        ("full-key", vec![0i32; tokens], None),
        ("causal", vec![-1i32; tokens], None),
        ("prod+holes", prod_ids.clone(), Some(&kv_gpu)),
        ("text96+img160", long_text_ids, None),
        ("noncontig", noncontig_ids, None),
    ];
    for (name, ids_host, kv) in cases {
        let ids = GpuBuffer::from_host_slice(&ids_host).expect("alloc ids");
        attention_block_causal_bf16(
            &q,
            &k,
            &v,
            &mut out_old,
            Some(&ids),
            kv,
            tokens,
            HEADS,
            HEAD_DIM,
            Some(&stream),
        )
        .expect("old kernel");
        let plan = build_attn_tiles(&ids_host, BAND_MAX as usize, ATTN_BQ);
        let tiles = GpuBuffer::from_host_slice(&tile_plan_bytes(&plan)).expect("alloc tiles");
        flash_block(
            &mut guard,
            &q,
            &k,
            &v,
            &mut out_new,
            &ids,
            kv,
            &tiles,
            &plan.bands,
            tokens,
            &stream,
        )
        .expect("flash bands");
        stream.synchronize().expect("sync");

        let mut old = vec![bf16::ZERO; tokens * HIDDEN];
        let mut new = vec![bf16::ZERO; tokens * HIDDEN];
        out_old.copy_to_host(&mut old).expect("readback old");
        out_new.copy_to_host(&mut new).expect("readback new");

        let mut max_abs = 0.0f64;
        let mut max_at = 0usize;
        let mut sum_d2 = 0.0f64;
        let mut sum_o2 = 0.0f64;
        for (i, (a, b)) in old.iter().zip(new.iter()).enumerate() {
            let (a, b) = (a.to_f32() as f64, b.to_f32() as f64);
            let d = (a - b).abs();
            if d > max_abs {
                max_abs = d;
                max_at = i;
            }
            sum_d2 += d * d;
            sum_o2 += a * a;
        }
        let rel = (sum_d2 / sum_o2.max(1e-12)).sqrt();
        let modes: Vec<i32> = {
            let mut m: Vec<i32> = plan.tiles.iter().map(|t| t.mode).collect();
            m.sort_unstable();
            m.dedup();
            m
        };
        println!(
            "flash parity {name} (T={tokens}, {} tiles, modes {modes:?}): max|d| = {max_abs:.2e} at row {} head {} col {}, relL2 = {rel:.2e}",
            plan.tiles.len(),
            max_at / HIDDEN,
            (max_at % HIDDEN) / HEAD_DIM,
            max_at % HEAD_DIM
        );
        assert!(max_abs < 6e-3, "{name}: max|d| {max_abs:.2e} exceeds 6e-3");
        assert!(rel < 5e-3, "{name}: relL2 {rel:.2e} exceeds 5e-3");
    }
}

/// The flash band kernel must be bit-repeatable: a race in the shared-memory
/// staging or the softmax lane combine shows up here as a non-zero diff
/// between two identical launches, long before it shows up as a parity drift.
#[test]
#[ignore]
fn test_attention_flash_bit_repeatable() {
    let dev = HipDevice::first().expect("HipDevice::first");
    dev.set_current().expect("set_current");
    let stream = HipStream::create().expect("HipStream::create");
    let mut guard = DispatchGuard::new();

    let tokens = 256usize;
    let qkv = qkv_pattern(tokens);
    let q = GpuBuffer::from_host_slice(&qkv).expect("alloc q");
    let k = GpuBuffer::from_host_slice(&qkv).expect("alloc k");
    let v = GpuBuffer::from_host_slice(&qkv).expect("alloc v");
    let mut a = GpuBuffer::<bf16>::alloc(tokens * HIDDEN).expect("alloc a");
    let mut b = GpuBuffer::<bf16>::alloc(tokens * HIDDEN).expect("alloc b");

    for (name, ids_host) in [
        ("causal", vec![-1i32; tokens]),
        ("prod", {
            let mut ids = vec![-1i32; 64];
            ids.extend(std::iter::repeat_n(1, tokens - 64));
            ids
        }),
    ] {
        let ids = GpuBuffer::from_host_slice(&ids_host).expect("alloc ids");
        let plan = build_attn_tiles(&ids_host, BAND_MAX as usize, ATTN_BQ);
        let tiles = GpuBuffer::from_host_slice(&tile_plan_bytes(&plan)).expect("alloc tiles");
        for out in [&mut a, &mut b] {
            flash_block(
                &mut guard,
                &q,
                &k,
                &v,
                out,
                &ids,
                None,
                &tiles,
                &plan.bands,
                tokens,
                &stream,
            )
            .expect("flash bands");
        }
        stream.synchronize().expect("sync");
        let mut ha = vec![bf16::ZERO; tokens * HIDDEN];
        let mut hb = vec![bf16::ZERO; tokens * HIDDEN];
        a.copy_to_host(&mut ha).expect("read a");
        b.copy_to_host(&mut hb).expect("read b");
        let diff = ha.iter().zip(hb.iter()).filter(|(x, y)| x != y).count();
        let worst = ha
            .iter()
            .zip(hb.iter())
            .map(|(x, y)| (x.to_f32() - y.to_f32()).abs())
            .fold(0.0f32, f32::max);
        println!("flash repeat {name}: {diff} differing elements, max|d| = {worst:.2e}");
        assert_eq!(diff, 0, "{name}: flash output is not bit-repeatable");
    }
}

/// The SIMT attention kernel is the parity oracle for the flash path, so it
/// has to be deterministic: a fixed seed is only meaningful if two identical
/// launches agree bit for bit. A `block_reduce_sum` without a trailing
/// barrier would let the next key's partial sums overwrite the reduction
/// result while trailing warps were still reading it — exactly the race
/// this loop detects.
#[test]
#[ignore]
fn test_attention_simt_bit_repeatable() {
    let dev = HipDevice::first().expect("HipDevice::first");
    dev.set_current().expect("set_current");
    let stream = HipStream::create().expect("HipStream::create");

    let tokens = 256usize;
    let qkv = qkv_pattern(tokens);
    let q = GpuBuffer::from_host_slice(&qkv).expect("alloc q");
    let k = GpuBuffer::from_host_slice(&qkv).expect("alloc k");
    let v = GpuBuffer::from_host_slice(&qkv).expect("alloc v");
    let mut a = GpuBuffer::<bf16>::alloc(tokens * HIDDEN).expect("alloc a");
    let mut b = GpuBuffer::<bf16>::alloc(tokens * HIDDEN).expect("alloc b");

    for (name, ids_host) in [
        ("causal", vec![-1i32; tokens]),
        ("prod", {
            let mut ids = vec![-1i32; 64];
            ids.extend(std::iter::repeat_n(1, tokens - 64));
            ids
        }),
    ] {
        let ids = GpuBuffer::from_host_slice(&ids_host).expect("alloc ids");
        for out in [&mut a, &mut b] {
            attention_block_causal_bf16(
                &q,
                &k,
                &v,
                out,
                Some(&ids),
                None,
                tokens,
                HEADS,
                HEAD_DIM,
                Some(&stream),
            )
            .expect("simt attention");
        }
        stream.synchronize().expect("sync");
        let mut ha = vec![bf16::ZERO; tokens * HIDDEN];
        let mut hb = vec![bf16::ZERO; tokens * HIDDEN];
        a.copy_to_host(&mut ha).expect("read a");
        b.copy_to_host(&mut hb).expect("read b");
        let diff = ha.iter().zip(hb.iter()).filter(|(x, y)| x != y).count();
        println!("simt repeat {name}: {diff} differing elements");
        assert_eq!(diff, 0, "{name}: SIMT attention is not bit-repeatable");
    }
}

// ---------------------------------------------------------------------------
// Materialised attention: strided-batched QK/PV GEMMs through hipBLASLt
// with an in-place softmax between them. Parity + repeatability + share bench,
// mirroring the flash-kernel suite above.

/// One full materialised attention "block": Kt staging bands, then per query
/// band QK -> softmax -> PV. Every launch is guarded and < 128 rows.
#[allow(clippy::too_many_arguments)]
fn mat_block(
    guard: &mut DispatchGuard,
    q: &GpuBuffer<bf16>,
    k: &GpuBuffer<bf16>,
    v: &GpuBuffer<bf16>,
    out: &mut GpuBuffer<bf16>,
    ids: &GpuBuffer<i32>,
    key_valid: Option<&GpuBuffer<u8>>,
    tiles: &GpuBuffer<u8>,
    bands: &[AttnBand],
    s: &mut GpuBuffer<bf16>,
    kt: &mut GpuBuffer<bf16>,
    tokens: usize,
    stream: &HipStream,
) -> Result<(), BackendError> {
    for band in bands {
        let spec = TileSpec::banded(band.start_row, band.rows, HIDDEN as u32, 1)?;
        attention_transpose_kt_band(
            guard,
            &spec,
            k,
            kt,
            band.start_row as usize,
            band.rows as usize,
            tokens,
            HEADS,
            HEAD_DIM,
            Some(stream),
        )?;
    }
    for band in bands {
        let spec = TileSpec::banded(band.start_row, band.rows, HIDDEN as u32, 1)?;
        let ok = attention_matmul_qk_band(
            guard,
            &spec,
            q,
            kt,
            s,
            band.rows as usize,
            band.width as usize,
            band.start_row as usize,
            tokens,
            HEADS,
            HEAD_DIM,
            Some(stream),
        )?;
        assert!(
            ok,
            "hipBLASLt unavailable for QK (rows {}, width {}): parity test cannot run",
            band.rows, band.width
        );
        attention_softmax_inplace(
            guard,
            &spec,
            s,
            Some(ids),
            key_valid,
            tiles,
            band.tile_offset,
            band.tile_count,
            band.rows as usize,
            band.width as usize,
            band.start_row as usize,
            HEADS,
            HEAD_DIM,
            Some(stream),
        )?;
        let ok = attention_matmul_pv_band(
            guard,
            &spec,
            s,
            v,
            out,
            band.rows as usize,
            band.width as usize,
            band.start_row as usize,
            tokens,
            HEADS,
            HEAD_DIM,
            Some(stream),
        )?;
        assert!(
            ok,
            "hipBLASLt unavailable for PV (rows {}, width {})",
            band.rows, band.width
        );
    }
    Ok(())
}

/// Materialised-path parity contract: the accumulation order differs from
/// both the SIMT oracle and the flash kernel (library split-K over the key
/// axis), so the gate is tolerance-based — the same five layouts as the
/// flash parity test, covering the dense image path, a multi-tile text
/// block, band-edge tails, key-valid holes and the mode-2 fallback.
#[test]
#[ignore]
fn test_attention_materialized_parity_vs_block_causal() {
    let dev = HipDevice::first().expect("HipDevice::first");
    dev.set_current().expect("set_current");
    let stream = HipStream::create().expect("HipStream::create");
    let mut guard = DispatchGuard::new();

    let tokens = 256usize;
    let qkv = qkv_pattern(tokens);
    let q = GpuBuffer::from_host_slice(&qkv).expect("alloc q");
    let k = GpuBuffer::from_host_slice(&qkv).expect("alloc k");
    let v = GpuBuffer::from_host_slice(&qkv).expect("alloc v");
    let mut out_old = GpuBuffer::<bf16>::alloc(tokens * HIDDEN).expect("alloc out old");
    let mut out_new = GpuBuffer::<bf16>::alloc(tokens * HIDDEN).expect("alloc out new");
    let mut s =
        GpuBuffer::<bf16>::alloc(HEADS * BAND_MAX as usize * tokens).expect("alloc s scratch");
    let mut kt = GpuBuffer::<bf16>::alloc(tokens * HIDDEN).expect("alloc kt scratch");

    let prod_ids: Vec<i32> = {
        let mut ids = vec![-1i32; 64];
        ids.extend(std::iter::repeat_n(1, tokens - 64));
        ids
    };
    let key_valid: Vec<u8> = (0..tokens).map(|j| u8::from(j % 7 != 0)).collect();
    let kv_gpu = GpuBuffer::from_host_slice(&key_valid).expect("alloc kv");
    let long_text_ids: Vec<i32> = {
        let mut ids = vec![-1i32; 96];
        ids.extend(std::iter::repeat_n(1, tokens - 96));
        ids
    };
    let noncontig_ids: Vec<i32> = {
        let mut ids = vec![-1i32; 16];
        ids.extend(std::iter::repeat_n(1, 40));
        ids.extend(std::iter::repeat_n(2, 40));
        ids.extend(std::iter::repeat_n(1, tokens - 96));
        ids
    };

    let cases: [(&str, Vec<i32>, Option<&GpuBuffer<u8>>); 5] = [
        ("full-key", vec![0i32; tokens], None),
        ("causal", vec![-1i32; tokens], None),
        ("prod+holes", prod_ids.clone(), Some(&kv_gpu)),
        ("text96+img160", long_text_ids, None),
        ("noncontig", noncontig_ids, None),
    ];
    for (name, ids_host, kv) in cases {
        let ids = GpuBuffer::from_host_slice(&ids_host).expect("alloc ids");
        attention_block_causal_bf16(
            &q,
            &k,
            &v,
            &mut out_old,
            Some(&ids),
            kv,
            tokens,
            HEADS,
            HEAD_DIM,
            Some(&stream),
        )
        .expect("old kernel");
        let plan = build_attn_tiles(&ids_host, BAND_MAX as usize, ATTN_BQ);
        let tiles = GpuBuffer::from_host_slice(&tile_plan_bytes(&plan)).expect("alloc tiles");
        mat_block(
            &mut guard,
            &q,
            &k,
            &v,
            &mut out_new,
            &ids,
            kv,
            &tiles,
            &plan.bands,
            &mut s,
            &mut kt,
            tokens,
            &stream,
        )
        .expect("materialised bands");
        stream.synchronize().expect("sync");

        let mut old = vec![bf16::ZERO; tokens * HIDDEN];
        let mut new = vec![bf16::ZERO; tokens * HIDDEN];
        out_old.copy_to_host(&mut old).expect("readback old");
        out_new.copy_to_host(&mut new).expect("readback new");

        let mut max_abs = 0.0f64;
        let mut max_at = 0usize;
        let mut sum_d2 = 0.0f64;
        let mut sum_o2 = 0.0f64;
        let mut dot = 0.0f64;
        let mut sum_n2 = 0.0f64;
        for (i, (a, b)) in old.iter().zip(new.iter()).enumerate() {
            let (a, b) = (a.to_f32() as f64, b.to_f32() as f64);
            let d = (a - b).abs();
            if d > max_abs {
                max_abs = d;
                max_at = i;
            }
            sum_d2 += d * d;
            sum_o2 += a * a;
            dot += a * b;
            sum_n2 += b * b;
        }
        let rel = (sum_d2 / sum_o2.max(1e-12)).sqrt();
        let cosine = dot / (sum_o2.max(1e-12).sqrt() * sum_n2.max(1e-12).sqrt());
        println!(
            "materialised parity {name} (T={tokens}, widths {:?}): max|d| = {max_abs:.2e} at row {} head {} col {}, relL2 = {rel:.2e}, cosine = {cosine:.7}",
            plan.bands.iter().map(|b| b.width).collect::<Vec<_>>(),
            max_at / HIDDEN,
            (max_at % HIDDEN) / HEAD_DIM,
            max_at % HEAD_DIM
        );
        assert!(
            cosine >= 0.999,
            "{name}: cosine {cosine:.7} below the 0.999 gate"
        );
        assert!(max_abs < 6e-3, "{name}: max|d| {max_abs:.2e} exceeds 6e-3");
        assert!(rel < 5e-3, "{name}: relL2 {rel:.2e} exceeds 5e-3");
    }
}

/// The materialised path must be bit-repeatable across identical launches
/// (library heuristic[0] pinned per shape + deterministic softmax kernel);
/// the denoise seed contract depends on it, exactly as for the flash kernel.
#[test]
#[ignore]
fn test_attention_materialized_bit_repeatable() {
    let dev = HipDevice::first().expect("HipDevice::first");
    dev.set_current().expect("set_current");
    let stream = HipStream::create().expect("HipStream::create");
    let mut guard = DispatchGuard::new();

    let tokens = 256usize;
    let qkv = qkv_pattern(tokens);
    let q = GpuBuffer::from_host_slice(&qkv).expect("alloc q");
    let k = GpuBuffer::from_host_slice(&qkv).expect("alloc k");
    let v = GpuBuffer::from_host_slice(&qkv).expect("alloc v");
    let mut a = GpuBuffer::<bf16>::alloc(tokens * HIDDEN).expect("alloc a");
    let mut b = GpuBuffer::<bf16>::alloc(tokens * HIDDEN).expect("alloc b");
    let mut s =
        GpuBuffer::<bf16>::alloc(HEADS * BAND_MAX as usize * tokens).expect("alloc s scratch");
    let mut kt = GpuBuffer::<bf16>::alloc(tokens * HIDDEN).expect("alloc kt scratch");

    for (name, ids_host) in [
        ("causal", vec![-1i32; tokens]),
        ("prod", {
            let mut ids = vec![-1i32; 64];
            ids.extend(std::iter::repeat_n(1, tokens - 64));
            ids
        }),
    ] {
        let ids = GpuBuffer::from_host_slice(&ids_host).expect("alloc ids");
        let plan = build_attn_tiles(&ids_host, BAND_MAX as usize, ATTN_BQ);
        let tiles = GpuBuffer::from_host_slice(&tile_plan_bytes(&plan)).expect("alloc tiles");
        for out in [&mut a, &mut b] {
            mat_block(
                &mut guard,
                &q,
                &k,
                &v,
                out,
                &ids,
                None,
                &tiles,
                &plan.bands,
                &mut s,
                &mut kt,
                tokens,
                &stream,
            )
            .expect("materialised bands");
        }
        stream.synchronize().expect("sync");
        let mut ha = vec![bf16::ZERO; tokens * HIDDEN];
        let mut hb = vec![bf16::ZERO; tokens * HIDDEN];
        a.copy_to_host(&mut ha).expect("read a");
        b.copy_to_host(&mut hb).expect("read b");
        let diff = ha.iter().zip(hb.iter()).filter(|(x, y)| x != y).count();
        println!("materialised repeat {name}: {diff} differing elements");
        assert_eq!(diff, 0, "{name}: materialised path is not bit-repeatable");
    }
}

/// Materialised-path share bench, mirroring `bench_attention_flash_share`:
/// per-block wall time over the same three mask shapes. Useful FLOPs are the
/// QK+PV products (1.0x, no two-pass recompute).
#[test]
#[ignore]
fn bench_attention_materialized_share() {
    let dev = HipDevice::first().expect("HipDevice::first");
    dev.set_current().expect("set_current");
    let stream = HipStream::create().expect("HipStream::create");
    let mut guard = DispatchGuard::new();

    for tokens in [2048usize, PROD_T] {
        let qkv = qkv_pattern(tokens);
        let q = GpuBuffer::from_host_slice(&qkv).expect("alloc q");
        let k = GpuBuffer::from_host_slice(&qkv).expect("alloc k");
        let v = GpuBuffer::from_host_slice(&qkv).expect("alloc v");
        let mut out = GpuBuffer::<bf16>::alloc(tokens * HIDDEN).expect("alloc out");
        let mut s =
            GpuBuffer::<bf16>::alloc(HEADS * BAND_MAX as usize * tokens).expect("alloc s scratch");
        let mut kt = GpuBuffer::<bf16>::alloc(tokens * HIDDEN).expect("alloc kt scratch");

        let masks: [(&str, Vec<i32>); 3] = [
            ("full", vec![0i32; tokens]),
            ("causal", vec![-1i32; tokens]),
            ("prod", {
                let mut ids = vec![-1i32; PROD_TXT];
                ids.extend(std::iter::repeat_n(1, tokens - PROD_TXT));
                ids
            }),
        ];
        for (name, ids_host) in masks {
            let ids = GpuBuffer::from_host_slice(&ids_host).expect("alloc ids");
            let plan = build_attn_tiles(&ids_host, BAND_MAX as usize, ATTN_BQ);
            let tiles = GpuBuffer::from_host_slice(&tile_plan_bytes(&plan)).expect("alloc tiles");
            let reps = 3;
            let ms = {
                mat_block(
                    &mut guard,
                    &q,
                    &k,
                    &v,
                    &mut out,
                    &ids,
                    None,
                    &tiles,
                    &plan.bands,
                    &mut s,
                    &mut kt,
                    tokens,
                    &stream,
                )
                .expect("materialised warmup");
                stream.synchronize().expect("sync");
                let start = Instant::now();
                for _ in 0..reps {
                    mat_block(
                        &mut guard,
                        &q,
                        &k,
                        &v,
                        &mut out,
                        &ids,
                        None,
                        &tiles,
                        &plan.bands,
                        &mut s,
                        &mut kt,
                        tokens,
                        &stream,
                    )
                    .expect("materialised bench");
                }
                stream.synchronize().expect("sync");
                start.elapsed().as_secs_f64() * 1000.0 / reps as f64
            };
            // Useful FLOPs at 1.0x: sum over bands of 2 * 2 * rows * width * 128 * heads.
            let flop: f64 = plan
                .bands
                .iter()
                .map(|b| 4.0 * b.rows as f64 * b.width as f64 * (HEAD_DIM * HEADS) as f64)
                .sum();
            println!(
                "materialised attention {name} ({tokens} tokens, {} bands, Kt included): {:.3} ms per block | {:.2} TFLOP/s useful",
                plan.bands.len(),
                ms,
                flop / (ms * 1.0e-3) / 1.0e12
            );
        }
    }
}

/// Per-GEMM tax of the Q8-resident weight residency (`memory
/// .dit_weight_residency = "q8"`): the fused `dequant_q8_0_transpose_bf16`
/// kernel against the old `dequant_q8_0` + `transpose_bf16` pair over one
/// weight matrix into the fixed workspace, at the two reference operand
/// shapes. These are the exact unguarded load-path kernels the residency
/// re-runs per GEMM; elementwise over ~100 MB max, so dispatch cost stays
/// bounded.
#[test]
#[ignore]
fn bench_q8_dequant_transpose_on_demand() {
    let dev = HipDevice::first().expect("HipDevice::first");
    dev.set_current().expect("set_current");
    let stream = HipStream::create().expect("HipStream::create");

    for (name, out_features, in_features) in [
        ("attn 4096x4096", HIDDEN, HIDDEN),
        ("mlp 12288x4096", MLP_INNER, HIDDEN),
    ] {
        let elements = out_features * in_features;
        let raw_host: Vec<u8> = (0..(elements / 32) * 34).map(|i| (i % 255) as u8).collect();
        let raw = GpuBuffer::from_host_slice(&raw_host).expect("alloc raw q8 bytes");
        let mut lin = GpuBuffer::<bf16>::alloc(elements).expect("alloc workspace lin");
        let mut t = GpuBuffer::<bf16>::alloc(elements).expect("alloc workspace t");
        let old_ms = bench_ms(
            &format!("dequant+transpose {name} (two-kernel path)"),
            50,
            &stream,
            || {
                kokorin_backend::dequant_q8_0(&raw, &mut lin, elements, Some(&stream))?;
                kokorin_backend::transpose_bf16(
                    &lin,
                    &mut t,
                    in_features,
                    out_features,
                    Some(&stream),
                )
            },
        );
        let fused_ms = bench_ms(
            &format!("dequant+transpose {name} (fused kernel)"),
            50,
            &stream,
            || {
                kokorin_backend::dequant_q8_0_transpose_bf16(
                    &raw,
                    &mut t,
                    in_features,
                    out_features,
                    Some(&stream),
                )
            },
        );
        println!(
            "fused vs two-kernel {name}: {:.3} ms -> {:.3} ms ({:.2}x, -{:.1}%)",
            old_ms,
            fused_ms,
            old_ms / fused_ms,
            (1.0 - fused_ms / old_ms) * 100.0
        );
    }
}
