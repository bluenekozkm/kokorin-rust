//! Probe tool (temporary, diagnostic): taps every decoder stage for a CONSTANT
//! latent and reports the first stage whose output varies spatially in the
//! interior. A translation-invariant graph must keep every interior position
//! bitwise identical; the first tap with nonzero spread is the culprit stage.
//!
//! Usage: cargo run --release -p kokorin-jobs --example vae_tap_probe

use kokorin_vae::decoder::AutoencoderKLQwenImage21Decoder;
use kokorin_vae::latents::{
    denorm_latents, unpack_latents, QWEN_IMAGE_21_LATENTS_MEAN, QWEN_IMAGE_21_LATENTS_STD,
};
use kokorin_vae::ops::silu_inplace;
use kokorin_vae::weights::VaeWeights;

fn spread(tag: &str, data: &[f32], ch: usize, h: usize, w: usize) {
    // interior positions only (border 2): max deviation from the FIRST interior
    // position, per channel. A translation-invariant graph keeps every interior
    // position bitwise identical for a constant latent -> dev must be exactly 0.
    let hw = h * w;
    let border = 2usize;
    let mut max_dev = 0.0f64;
    let mut dev_at = (0usize, 0usize, 0usize);
    for c in 0..ch {
        let ref_val = data[c * hw + border * w + border] as f64;
        for y in border..h - border {
            for xx in border..w - border {
                let d = (data[c * hw + y * w + xx] as f64 - ref_val).abs();
                if d > max_dev {
                    max_dev = d;
                    dev_at = (c, y, xx);
                }
            }
        }
    }
    println!(
        "{tag}: interior max|dev from first interior pos| = {max_dev:.3e} (first at c/y/x {:?})",
        dev_at
    );
}

fn main() {
    let vae_path = std::env::var("KOKORIN_VAE")
        .unwrap_or_else(|_| "../../data/models/qwen_image_2.1_vae_bf16.safetensors".into());
    let weights = VaeWeights::from_file(&vae_path).expect("load vae weights");
    let decoder = AutoencoderKLQwenImage21Decoder::from_weights(&weights).expect("decoder");

    let height: u32 = 512;
    let width: u32 = 512;
    let hh = 2 * (height as usize / 32);
    let ww = 2 * (width as usize / 32);
    let ch = 64usize;

    // constant latent = latents_mean (packed [seq, ch])
    let mut packed = vec![0.0f32; hh * ww * ch];
    for s in 0..hh * ww {
        for c in 0..ch {
            packed[s * ch + c] = QWEN_IMAGE_21_LATENTS_MEAN[c];
        }
    }

    // replicate decode_with_config's prologue
    let mut z = unpack_latents(&packed, 1, ch, height, width).unwrap();
    denorm_latents(
        &mut z,
        QWEN_IMAGE_21_LATENTS_MEAN,
        QWEN_IMAGE_21_LATENTS_STD,
        ch,
        hh * ww,
    )
    .unwrap();
    spread("z (denormed)", &z, ch, hh, ww);

    let z_post = decoder.post_quant_conv.forward(&z, hh, ww).unwrap();
    spread("post_quant_conv", &z_post, ch, hh, ww);

    let mut x = decoder.conv_in.forward(&z_post, hh, ww).unwrap();
    let mut cur_h = hh;
    let mut cur_w = ww;
    let dim0 = decoder.conv_in.out_channels;
    spread("conv_in", &x, dim0, cur_h, cur_w);

    x = decoder.mid_resnets.0.forward(&x, cur_h, cur_w).unwrap();
    spread("mid_resnet0", &x, dim0, cur_h, cur_w);

    x = decoder.mid_attention.forward(&x, cur_h, cur_w).unwrap();
    spread("mid_attention", &x, dim0, cur_h, cur_w);

    x = decoder.mid_resnets.1.forward(&x, cur_h, cur_w).unwrap();
    spread("mid_resnet1", &x, dim0, cur_h, cur_w);

    for (bi, block) in decoder.up_blocks.iter().enumerate() {
        let x_copy = block.avg_shortcut.as_ref().map(|_| x.clone());
        for (ri, resnet) in block.resnets.iter().enumerate() {
            x = resnet.forward(&x, cur_h, cur_w).unwrap();
            spread(
                &format!("up{bi}.resnet{ri} @{}x{}", cur_h, cur_w),
                &x,
                resnet.out_channels,
                cur_h,
                cur_w,
            );
        }
        if let Some(ups) = &block.upsampler {
            x = ups.forward(&x, cur_h, cur_w).unwrap();
            cur_h *= 2;
            cur_w *= 2;
            spread(
                &format!("up{bi}.upsample @{}x{}", cur_h, cur_w),
                &x,
                ups.out_channels,
                cur_h,
                cur_w,
            );
        }
        if let Some(sc) = &block.avg_shortcut {
            let sc_out = sc
                .forward(x_copy.as_ref().unwrap(), cur_h / 2, cur_w / 2)
                .unwrap();
            spread(
                &format!("up{bi}.dupup @{}x{}", cur_h, cur_w),
                &sc_out,
                sc.out_channels,
                cur_h,
                cur_w,
            );
            for (a, b) in x.iter_mut().zip(sc_out.iter()) {
                *a += *b;
            }
            spread(
                &format!("up{bi}.after_shortcut @{}x{}", cur_h, cur_w),
                &x,
                sc.out_channels,
                cur_h,
                cur_w,
            );
        }
    }

    let mut out = decoder.norm_out.forward(&x, cur_h, cur_w).unwrap();
    silu_inplace(&mut out);
    let out = decoder.conv_out.forward(&out, cur_h, cur_w).unwrap();
    spread("head conv_out", &out, 3, cur_h, cur_w);
}
