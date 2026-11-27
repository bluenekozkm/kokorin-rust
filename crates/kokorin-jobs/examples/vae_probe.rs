//! Probe tool (temporary, diagnostic): decode CRAFTED latents through the real
//! VAE decoder (CPU fp32) and measure per-cell (16px) structure.
//!
//! Usage:
//!   cargo run -p kokorin-jobs --example vae_probe -- <mode> [out.png]
//!
//! Modes:
//!   const           latent = latents_mean per channel (spatially constant)
//!   const_low       latent = latents_mean - 0.5*latents_std
//!   const_high      latent = latents_mean + 0.5*latents_std
//!   zeros           latent = 0
//!   grad            smooth sinusoid around latents_mean (amplitude 0.5 std)
//!   const_noshort   const with all DupUp3D avg_shortcuts removed
//!   grad_noshort    grad with all DupUp3D avg_shortcuts removed
//!   const_noattn    const with mid attention proj zeroed (identity attention)
//!   roundtrip <in.png>  encode(in) -> decode -> drift + fold numbers
//!
//! For every mode the tool writes a PNG (default outputs/probes/vae_<mode>.png),
//! prints interior channel means, the high-pass residual RMS, and the phase
//! fold at pitch 16 (peak-to-peak, /255). A translation-invariant graph fed a
//! CONSTANT latent must decode to a flat interior: any nonzero fold at pitch 16
//! is injected per-cell structure.

use kokorin_vae::decoder::AutoencoderKLQwenImage21Decoder;
use kokorin_vae::latents::{QWEN_IMAGE_21_LATENTS_MEAN, QWEN_IMAGE_21_LATENTS_STD};
use kokorin_vae::weights::VaeWeights;

const HEIGHT: u32 = 768;
const WIDTH: u32 = 512;

fn main() {
    let args: Vec<String> = std::env::args().collect();
    let mode = args.get(1).cloned().unwrap_or_else(|| "const".into());
    let vae_path = std::env::var("KOKORIN_VAE")
        .unwrap_or_else(|_| "../../data/models/qwen_image_2.1_vae_bf16.safetensors".into());

    let t0 = std::time::Instant::now();
    let weights = VaeWeights::from_file(&vae_path).expect("load vae weights");
    eprintln!("weights loaded in {:.1}s", t0.elapsed().as_secs_f32());
    let mut decoder = AutoencoderKLQwenImage21Decoder::from_weights(&weights).expect("decoder");

    // packed [seq, ch]
    let hh = 2 * (HEIGHT as usize / 32);
    let ww = 2 * (WIDTH as usize / 32);
    let seq = hh * ww;
    let ch = 64usize;
    let mut packed = vec![0.0f32; seq * ch];

    let no_shortcut = mode.ends_with("_noshort");
    let no_attn = mode.ends_with("_noattn");
    let base = mode
        .trim_end_matches("_noshort")
        .trim_end_matches("_noattn")
        .to_string();

    match base.as_str() {
        "const" | "const_low" | "const_high" => {
            let k: f32 = match base.as_str() {
                "const_low" => -0.5,
                "const_high" => 0.5,
                _ => 0.0,
            };
            for s in 0..seq {
                for c in 0..ch {
                    packed[s * ch + c] =
                        QWEN_IMAGE_21_LATENTS_MEAN[c] + k * QWEN_IMAGE_21_LATENTS_STD[c];
                }
            }
        }
        "zeros" => {}
        "grad" => {
            for y in 0..hh {
                for x in 0..ww {
                    let f = 0.5
                        * (2.0 * std::f32::consts::PI * y as f32 / hh as f32).sin()
                        * (2.0 * std::f32::consts::PI * x as f32 / ww as f32).cos();
                    for c in 0..ch {
                        packed[(y * ww + x) * ch + c] =
                            QWEN_IMAGE_21_LATENTS_MEAN[c] + f * QWEN_IMAGE_21_LATENTS_STD[c];
                    }
                }
            }
        }
        "roundtrip" => {
            run_roundtrip(&decoder, args.get(2).map(String::as_str), &mode, &vae_path);
            return;
        }
        other => {
            eprintln!("unknown mode {other}");
            std::process::exit(1);
        }
    }

    if no_shortcut {
        for b in decoder.up_blocks.iter_mut() {
            b.avg_shortcut = None;
        }
        eprintln!("avg_shortcut removed from all up blocks");
    }
    if no_attn {
        for w in decoder.mid_attention.proj.weight.iter_mut() {
            *w = 0.0;
        }
        eprintln!("mid attention proj zeroed (identity attention)");
    }

    eprintln!("decoding {}x{} (latent {}x{})...", WIDTH, HEIGHT, hh, ww);
    let t1 = std::time::Instant::now();
    // band_min_resolution huge -> single band -> effectively full-frame fp32
    let img = decoder
        .decode_with_config(&packed, HEIGHT, WIDTH, 32, 1 << 30)
        .expect("decode");
    eprintln!("decoded in {:.1}s", t1.elapsed().as_secs_f32());

    let out_path = args
        .get(2)
        .cloned()
        .unwrap_or_else(|| format!("outputs/probes/vae_{mode}.png"));
    write_png(&img, WIDTH as usize, HEIGHT as usize, &out_path);
    analyze(&img, WIDTH as usize, HEIGHT as usize, &mode);
}

fn run_roundtrip(
    decoder: &AutoencoderKLQwenImage21Decoder,
    input: Option<&str>,
    mode: &str,
    vae_path: &str,
) {
    let in_path = input.map(String::from).unwrap_or_else(|| {
        "data/test_input_image/d57ca833eb70be8ae700cbdb16e0349c (Edited).png".into()
    });
    let img = image::open(&in_path).expect("open input png").to_rgb8();
    let (w0, h0) = (img.width(), img.height());
    eprintln!("input {in_path} {w0}x{h0}");
    // resize so both sides are multiples of 32 (keep aspect)
    let scale = (WIDTH as f32 / w0 as f32).min(HEIGHT as f32 / h0 as f32);
    let nw = ((w0 as f32 * scale) as u32 / 32) * 32;
    let nh = ((h0 as f32 * scale) as u32 / 32) * 32;
    let resized = image::imageops::resize(&img, nw, nh, image::imageops::FilterType::Triangle);
    eprintln!("encode target {nw}x{nh}");

    let weights = VaeWeights::from_file(vae_path).expect("vae weights");
    let encoder = kokorin_vae::encoder::AutoencoderKLQwenImage21Encoder::from_weights(&weights)
        .expect("encoder");

    // planar [-1,1]
    let hw = (nw * nh) as usize;
    let mut planar = vec![0.0f32; 3 * hw];
    for p in 0..hw {
        let px = resized.get_pixel(p as u32 % nw, p as u32 / nw);
        planar[p] = px[0] as f32 / 127.5 - 1.0;
        planar[hw + p] = px[1] as f32 / 127.5 - 1.0;
        planar[2 * hw + p] = px[2] as f32 / 127.5 - 1.0;
    }
    let t1 = std::time::Instant::now();
    let packed_lat = encoder.encode(&planar, nh, nw).expect("encode");
    eprintln!("encoded in {:.1}s", t1.elapsed().as_secs_f32());
    let t2 = std::time::Instant::now();
    let out = decoder.decode(&packed_lat, nh, nw, 32).expect("decode");
    eprintln!("decoded in {:.1}s", t2.elapsed().as_secs_f32());

    let out_path = format!("outputs/probes/vae_{mode}.png");
    write_png(&out, nw as usize, nh as usize, &out_path);

    // channel drift (interior trim 32)
    let w = nw as usize;
    let h = nh as usize;
    let trim = 32;
    let mut in_mean = [0.0f64; 3];
    let mut out_mean = [0.0f64; 3];
    let mut n = 0u64;
    for y in trim..h - trim {
        for x in trim..w - trim {
            for c in 0..3 {
                in_mean[c] += planar[c * hw + y * w + x] as f64;
                out_mean[c] += out[c * h * w + y * w + x] as f64;
            }
            n += 1;
        }
    }
    for c in 0..3 {
        let im = in_mean[c] / n as f64;
        let om = out_mean[c] / n as f64;
        println!(
            "ch={} in_mean={:+.5} out_mean={:+.5} drift_8bit={:+.2}",
            ["R", "G", "B"][c],
            im,
            om,
            (om - im) * 127.5
        );
    }
    analyze(&out, w, h, mode);
}

fn analyze(img: &[f32], w: usize, h: usize, tag: &str) {
    let pitch = 16usize;
    let trim = 48usize;
    let hw = w * h;
    for (ci, name) in ["R", "G", "B"].iter().enumerate() {
        let src = &img[ci * hw..(ci + 1) * hw];
        // clamp to [-1,1] & scale to /255 for reporting parity with PNG analysis
        let px: Vec<f32> = src
            .iter()
            .map(|&v| ((v.clamp(-1.0, 1.0)) * 0.5 + 0.5) * 255.0)
            .collect();
        let blur = box_blur(&px, w, h, pitch);
        let mut sum = [[0.0f64; 64]; 64];
        let mut cnt = [[0u64; 64]; 64];
        let mut sq = 0.0f64;
        let mut n = 0u64;
        let mut fmin = f64::INFINITY;
        let mut fmax = f64::NEG_INFINITY;
        for y in trim..h - trim {
            for x in trim..w - trim {
                let r = (px[y * w + x] - blur[y * w + x]) as f64;
                sum[y % pitch][x % pitch] += r;
                cnt[y % pitch][x % pitch] += 1;
                sq += r * r;
                n += 1;
            }
        }
        for py in 0..pitch {
            for pxs in 0..pitch {
                let v = sum[py][pxs] / cnt[py][pxs] as f64;
                fmin = fmin.min(v);
                fmax = fmax.max(v);
            }
        }
        println!(
            "{tag} ch={name} interior_mean={:+.3}/255 residual_rms={:.3}/255 fold16_p2p={:.4}/255",
            {
                let mut m = 0.0f64;
                for y in trim..h - trim {
                    for x in trim..w - trim {
                        m += px[y * w + x] as f64;
                    }
                }
                m / n as f64
            },
            (sq / n as f64).sqrt(),
            fmax - fmin
        );
    }
    // print the R-channel 16x16 folded phase map (x1000)
    let src = &img[0..hw];
    let px: Vec<f32> = src
        .iter()
        .map(|&v| ((v.clamp(-1.0, 1.0)) * 0.5 + 0.5) * 255.0)
        .collect();
    let blur = box_blur(&px, w, h, pitch);
    let mut sum = [[0.0f64; 64]; 64];
    let mut cnt = [[0u64; 64]; 64];
    for y in trim..h - trim {
        for x in trim..w - trim {
            sum[y % pitch][x % pitch] += (px[y * w + x] - blur[y * w + x]) as f64;
            cnt[y % pitch][x % pitch] += 1;
        }
    }
    println!("{tag} R folded 16x16 phase map (x1000/255), rows=y%16 cols=x%16:");
    for py in 0..pitch {
        let row: Vec<String> = (0..pitch)
            .map(|pxs| format!("{:+05.1}", sum[py][pxs] / cnt[py][pxs] as f64 * 1000.0))
            .collect();
        println!("{py:02} {}", row.join(" "));
    }
}

fn write_png(img: &[f32], w: usize, h: usize, path: &str) {
    if let Some(parent) = std::path::Path::new(path).parent() {
        std::fs::create_dir_all(parent).ok();
    }
    let hw = w * h;
    let mut buf = image::RgbImage::new(w as u32, h as u32);
    for p in 0..hw {
        let r = ((img[p].clamp(-1.0, 1.0)) * 0.5 + 0.5) * 255.0;
        let g = ((img[hw + p].clamp(-1.0, 1.0)) * 0.5 + 0.5) * 255.0;
        let b = ((img[2 * hw + p].clamp(-1.0, 1.0)) * 0.5 + 0.5) * 255.0;
        buf.put_pixel(
            p as u32 % w as u32,
            (p / w) as u32,
            image::Rgb([r as u8, g as u8, b as u8]),
        );
    }
    buf.save(path).expect("save png");
    eprintln!("wrote {path}");
}

fn box_blur(src: &[f32], w: usize, h: usize, k: usize) -> Vec<f32> {
    let mut sat = vec![0.0f64; (w + 1) * (h + 1)];
    for y in 0..h {
        let mut row_acc = 0.0f64;
        for x in 0..w {
            row_acc += src[y * w + x] as f64;
            sat[(y + 1) * (w + 1) + x + 1] = sat[y * (w + 1) + x + 1] + row_acc;
        }
    }
    let half = (k / 2) as i64;
    let mut out = vec![0.0f32; w * h];
    for y in 0..h {
        for x in 0..w {
            let y0 = ((y as i64 - half).max(0)) as usize;
            let y1 = ((y as i64 + half).min(h as i64 - 1)) as usize;
            let x0 = ((x as i64 - half).max(0)) as usize;
            let x1 = ((x as i64 + half).min(w as i64 - 1)) as usize;
            let s = sat[(y1 + 1) * (w + 1) + x1 + 1]
                - sat[y0 * (w + 1) + x1 + 1]
                - sat[(y1 + 1) * (w + 1) + x0]
                + sat[y0 * (w + 1) + x0];
            let area = ((y1 - y0 + 1) * (x1 - x0 + 1)) as f64;
            out[y * w + x] = (s / area) as f32;
        }
    }
    out
}
