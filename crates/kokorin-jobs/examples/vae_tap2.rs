//! micro-probe: roundtrip with an explicitly replayed encoder graph (head SiLU
//! + per-block avg_shortcut, i.e. the parity fixes the shipped encoder
//! carries, replicated manually).
//!
//! The shipped `encode_unpacked` itself applies both; this probe
//! cross-checks the manual replay against it.
use kokorin_vae::encoder::AutoencoderKLQwenImage21Encoder;
use kokorin_vae::latents::pack_latents;
use kokorin_vae::ops::silu_inplace;
use kokorin_vae::weights::VaeWeights;

fn encode_fixed(
    enc: &AutoencoderKLQwenImage21Encoder,
    image_planar: &[f32],
    height: u32,
    width: u32,
) -> Vec<f32> {
    let h = height as usize;
    let w = width as usize;
    let hw = h * w;
    let mut rgba = vec![0.0f32; 4 * hw];
    rgba[..3 * hw].copy_from_slice(image_planar);
    for a in &mut rgba[3 * hw..] {
        *a = 1.0;
    }
    let mut x = enc.conv_in.forward(&rgba, h, w).unwrap();
    let mut cur_h = h;
    let mut cur_w = w;
    for block in enc.down_blocks.iter() {
        let pre = x.clone();
        for resnet in block.resnets.iter() {
            x = resnet.forward(&x, cur_h, cur_w).unwrap();
        }
        // avg_shortcut of the block input, added unconditionally (identity
        // for the final block, which has no downsampler).
        let sc = block.avg_shortcut.forward(&pre, cur_h, cur_w).unwrap();
        if let Some(ds) = &block.downsampler {
            x = ds.forward(&x, cur_h, cur_w).unwrap();
            cur_h /= 2;
            cur_w /= 2;
        }
        for (a, b) in x.iter_mut().zip(sc.iter()) {
            *a += *b;
        }
    }
    let (h, w) = (cur_h, cur_w);
    let _ = hw;
    x = enc.mid_resnets.0.forward(&x, h, w).unwrap();
    x = enc.mid_attention.forward(&x, h, w).unwrap();
    x = enc.mid_resnets.1.forward(&x, h, w).unwrap();
    x = enc.norm_out.forward(&x, h, w).unwrap();
    silu_inplace(&mut x); // <-- THE FIX
    x = enc.conv_out.forward(&x, h, w).unwrap();
    if let Some(qc) = &enc.quant_conv {
        x = qc.forward(&x, h, w).unwrap();
    }
    // take mean (first 64), normalize
    let n = h * w;
    let mut lat = vec![0.0f32; 64 * n];
    for c in 0..64 {
        let m = enc.latents_mean[c];
        let s = enc.latents_std[c];
        for p in 0..n {
            lat[c * n + p] = (x[c * n + p] - m) / s;
        }
    }
    pack_latents(&lat, 1, 64, height, width).unwrap()
}

fn main() {
    let args: Vec<String> = std::env::args().collect();
    let vae_path = std::env::var("KOKORIN_VAE")
        .unwrap_or_else(|_| "../../data/models/qwen_image_2.1_vae_bf16.safetensors".into());
    let weights = VaeWeights::from_file(&vae_path).expect("load vae weights");
    let enc = AutoencoderKLQwenImage21Encoder::from_weights(&weights).expect("encoder");
    let dec = kokorin_vae::decoder::AutoencoderKLQwenImage21Decoder::from_weights(&weights)
        .expect("decoder");

    let input_path = args.get(1).cloned().unwrap_or_else(|| {
        "data/test_input_image/d57ca833eb70be8ae700cbdb16e0349c (Edited).png".to_string()
    });
    let img = image::open(&input_path).expect("open input").to_rgb8();
    let (w0, h0) = (img.width(), img.height());
    let scale = (512.0 / w0 as f32).min(768.0 / h0 as f32);
    let nw = ((w0 as f32 * scale) as u32 / 32) * 32;
    let nh = ((h0 as f32 * scale) as u32 / 32) * 32;
    let resized = image::imageops::resize(&img, nw, nh, image::imageops::FilterType::Triangle);
    let (w, h) = (nw as usize, nh as usize);
    let hw = w * h;
    let mut planar = vec![0.0f32; 3 * hw];
    for p in 0..hw {
        let px = resized.get_pixel(p as u32 % nw, p as u32 / nw);
        planar[p] = px[0] as f32 / 127.5 - 1.0;
        planar[hw + p] = px[1] as f32 / 127.5 - 1.0;
        planar[2 * hw + p] = px[2] as f32 / 127.5 - 1.0;
    }

    eprintln!("encode FIXED (silu) {nh}x{nw}...");
    let packed = encode_fixed(&enc, &planar, nh, nw);
    let out = dec.decode(&packed, nh, nw, 32).expect("decode");

    let trim = 32usize;
    let (mut in_mean, mut out_mean) = ([0.0f64; 3], [0.0f64; 3]);
    let mut n = 0u64;
    for y in trim..h - trim {
        for x in trim..w - trim {
            for c in 0..3 {
                in_mean[c] += planar[c * hw + y * w + x] as f64;
                out_mean[c] += out[c * hw + y * w + x] as f64;
            }
            n += 1;
        }
    }
    for c in 0..3 {
        println!(
            "ch={} in_mean={:+.5} out_mean={:+.5} drift_8bit={:+.2}",
            ["R", "G", "B"][c],
            in_mean[c] / n as f64,
            out_mean[c] / n as f64,
            (out_mean[c] - in_mean[c]) / n as f64 * 127.5
        );
    }
}
