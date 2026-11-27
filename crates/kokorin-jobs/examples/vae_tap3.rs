//! micro-probe: constants + per-position z values + first-tap recheck
use kokorin_vae::latents::{
    denorm_latents, unpack_latents, QWEN_IMAGE_21_LATENTS_MEAN as M, QWEN_IMAGE_21_LATENTS_STD as S,
};

fn main() {
    println!("len M={} len S={}", M.len(), S.len());
    for c in [0usize, 15, 16, 51, 52, 53, 54, 55, 56, 57, 63] {
        println!("M[{c}]={:+.4} S[{c}]={:.4}", M[c], S[c]);
    }
    let height: u32 = 512;
    let width: u32 = 512;
    let hh = 2 * (height as usize / 32);
    let ww = 2 * (width as usize / 32);
    let ch = 64usize;
    let mut packed = vec![0.0f32; hh * ww * ch];
    for s in 0..hh * ww {
        for c in 0..ch {
            packed[s * ch + c] = M[c];
        }
    }
    let mut z = unpack_latents(&packed, 1, ch, height, width).unwrap();
    denorm_latents(&mut z, M, S, ch, hh * ww).unwrap();
    let seq = hh * ww;
    // exhaustive constancy check against per-channel mean
    let mut maxdev = 0.0f64;
    for c in 0..ch {
        let v0 = z[c * seq] as f64;
        for s in 0..seq {
            let d = (z[c * seq + s] as f64 - v0).abs();
            if d > maxdev {
                maxdev = d;
            }
        }
    }
    println!("z max dev across positions (all channels): {maxdev:.3e}");
    println!(
        "z[52*seq+66]={:+.5} expect M[52]*(S[52]+1)={:+.5}",
        z[52 * seq + 66],
        M[52] * (S[52] + 1.0)
    );
}
