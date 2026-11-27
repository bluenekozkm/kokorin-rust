//! Probe tool (temporary, diagnostic): phase-fold a PNG at a given pitch to
//! expose per-cell grid artifacts.
//!
//! Usage: cargo run -p kokorin-jobs --example grid_fold -- <png> [pitch=16] [trim=48]
//!
//! Computes, per channel, the high-pass residual (pixel minus 16x16 box blur,
//! computed on the interior) and folds it by (x mod P, y mod P). A per-cell
//! artifact shows up as coherent structure in the folded map; the peak-to-peak
//! amplitude (in /255) quantifies it.

use std::collections::HashMap;

fn main() {
    let args: Vec<String> = std::env::args().collect();
    if args.len() < 2 {
        eprintln!("usage: grid_fold <png> [pitch=16] [trim=48]");
        std::process::exit(1);
    }
    let path = &args[1];
    let pitch: usize = args.get(2).map(|s| s.parse().unwrap()).unwrap_or(16);
    let trim: usize = args.get(3).map(|s| s.parse().unwrap()).unwrap_or(48);

    let img = image::open(path).expect("open png").to_rgb8();
    let (w, h) = (img.width() as usize, img.height() as usize);
    let planar = to_planar(&img);
    println!("file={path} {w}x{h} pitch={pitch} trim={trim}");

    for (ci, ch) in ["R", "G", "B"].iter().enumerate() {
        let src = &planar[ci];
        // 16x16 box blur via summed-area table
        let blur = box_blur(src, w, h, pitch);
        // residual on interior
        let mut sum = [[0.0f64; 64]; 64]; // phase map (pitch<=64)
        let mut cnt = [[0u64; 64]; 64];
        let mut sq = 0.0f64;
        let mut n = 0u64;
        let mut res_vals: Vec<f64> = Vec::new();
        for y in trim..h - trim {
            for x in trim..w - trim {
                let r = (src[y * w + x] - blur[y * w + x]) as f64;
                sum[y % pitch][x % pitch] += r;
                cnt[y % pitch][x % pitch] += 1;
                sq += r * r;
                n += 1;
                res_vals.push(r);
            }
        }
        let rms = (sq / n as f64).sqrt();
        res_vals.sort_by(|a, b| a.partial_cmp(b).unwrap());
        let p1 = res_vals[n as usize / 100];
        let p99 = res_vals[n as usize * 99 / 100];
        // folded map stats
        let mut fmin = f64::INFINITY;
        let mut fmax = f64::NEG_INFINITY;
        let mut amax = 0.0f64;
        for py in 0..pitch {
            for px in 0..pitch {
                let v = sum[py][px] / cnt[py][px] as f64;
                fmin = fmin.min(v);
                fmax = fmax.max(v);
                amax = amax.max(v.abs());
            }
        }
        // estimated noise floor of the folded map if residual were iid:
        let sigma = rms / (cnt[0][0] as f64).sqrt();
        let p2p = fmax - fmin;
        println!(
            "ch={ch} residual_rms={rms:.3}/255 p1={p1:.3} p99={p99:.3} | fold_peak_to_peak={p2p:.4}/255 max|phase|={amax:.4} ({:.1}x iid-noise-floor {sigma:.5})",
            p2p / sigma
        );
    }

    // luminance phase map for the fold, printed compactly (x1000)
    let lum: Vec<f32> = (0..w * h)
        .map(|p| 0.299 * planar[0][p] + 0.587 * planar[1][p] + 0.114 * planar[2][p])
        .collect();
    let blur = box_blur(&lum, w, h, pitch);
    let mut sum = [[0.0f64; 64]; 64];
    let mut cnt = [[0u64; 64]; 64];
    for y in trim..h - trim {
        for x in trim..w - trim {
            sum[y % pitch][x % pitch] += (lum[y * w + x] - blur[y * w + x]) as f64;
            cnt[y % pitch][x % pitch] += 1;
        }
    }
    println!(
        "luminance folded map (x1000 /255), rows=y phase 0..{}, cols=x phase:",
        pitch
    );
    for py in 0..pitch {
        let row: Vec<String> = (0..pitch)
            .map(|px| format!("{:+05.1}", sum[py][px] / cnt[py][px] as f64 * 1000.0))
            .collect();
        println!("{py:02} {}", row.join(" "));
    }

    // compare pitches 8/16/32 peak-to-peak for the luminance channel
    let mut by_pitch = HashMap::new();
    for p in [4usize, 8, 16, 32, 64] {
        if p > 64 || w < p * 4 || h < p * 4 {
            continue;
        }
        let blur = box_blur(&lum, w, h, p);
        let mut sum = [[0.0f64; 64]; 64];
        let mut cnt = [[0u64; 64]; 64];
        for y in trim..h - trim {
            for x in trim..w - trim {
                sum[y % p][x % p] += (lum[y * w + x] - blur[y * w + x]) as f64;
                cnt[y % p][x % p] += 1;
            }
        }
        let mut fmin = f64::INFINITY;
        let mut fmax = f64::NEG_INFINITY;
        for py in 0..p {
            for px in 0..p {
                let v = sum[py][px] / cnt[py][px] as f64;
                fmin = fmin.min(v);
                fmax = fmax.max(v);
            }
        }
        by_pitch.insert(p, fmax - fmin);
    }
    let mut keys: Vec<_> = by_pitch.keys().copied().collect();
    keys.sort();
    for k in keys {
        println!("lum fold p2p @pitch {k}: {:.4}/255", by_pitch[&k]);
    }
}

fn to_planar(img: &image::RgbImage) -> [Vec<f32>; 3] {
    let (w, h) = (img.width() as usize, img.height() as usize);
    let mut out = [
        vec![0.0f32; w * h],
        vec![0.0f32; w * h],
        vec![0.0f32; w * h],
    ];
    let [ch_r, ch_g, ch_b] = &mut out;
    for (p, v_r) in ch_r.iter_mut().enumerate() {
        let px = img.get_pixel((p % w) as u32, (p / w) as u32);
        *v_r = px[0] as f32;
        ch_g[p] = px[1] as f32;
        ch_b[p] = px[2] as f32;
    }
    out
}

fn box_blur(src: &[f32], w: usize, h: usize, k: usize) -> Vec<f32> {
    // integral image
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
