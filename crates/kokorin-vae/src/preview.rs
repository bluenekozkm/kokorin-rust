//! Fast latent-to-RGB preview projection for Qwen-Image-2.1.
//!
//! Provides an ultra-fast (<2ms) preview of intermediate latents to RGB images
//! without requiring VAE weights or GPU model swapping during the denoise loop.

use crate::error::VaeError;

/// Projects intermediate diffusion latents directly to an RGB byte image using
/// Principal Component Analysis (PCA) and YUV-inspired color mapping.
///
/// Output dimensions are `(out_width, out_height)` = `(ww * upscale, hh * upscale)`.
pub fn fast_latent_to_rgb(
    cur_latents: &[f32],
    height: u32,
    width: u32,
    channels: usize,
    upscale: usize,
) -> Result<(Vec<u8>, u32, u32), VaeError> {
    if height == 0 || width == 0 || !height.is_multiple_of(32) || !width.is_multiple_of(32) {
        return Err(VaeError::InvalidLatentDimensions { height, width });
    }

    let hh = 2 * (height as usize / 32);
    let ww = 2 * (width as usize / 32);
    let num_pixels = hh * ww;
    let expected_len = num_pixels * channels;

    if cur_latents.len() != expected_len {
        return Err(VaeError::InvalidShape {
            key: "cur_latents".to_string(),
            expected: format!("{} elements", expected_len),
            actual: format!("{} elements", cur_latents.len()),
        });
    }

    if num_pixels == 0 || channels < 3 {
        return Ok((Vec::new(), 0, 0));
    }

    let inv_n = 1.0f32 / (num_pixels as f32);

    // 1. Compute per-channel means
    let mut means = vec![0.0f32; channels];
    for s in 0..num_pixels {
        let base = s * channels;
        for c in 0..channels {
            means[c] += cur_latents[base + c];
        }
    }
    for m in means.iter_mut() {
        *m *= inv_n;
    }

    // 2. Compute channel covariance matrix C [channels x channels]
    let mut cov = vec![0.0f32; channels * channels];
    let mut centered = vec![0.0f32; channels];

    for s in 0..num_pixels {
        let base = s * channels;
        for c in 0..channels {
            centered[c] = cur_latents[base + c] - means[c];
        }
        for i in 0..channels {
            let yi = centered[i];
            let cov_row = &mut cov[i * channels..(i + 1) * channels];
            for j in 0..channels {
                cov_row[j] += yi * centered[j];
            }
        }
    }
    for val in cov.iter_mut() {
        *val *= inv_n;
    }

    // 3. Extract top 3 eigenvectors using power iteration with Gram-Schmidt deflation
    let mut eig_vecs = vec![vec![0.0f32; channels]; 3];

    for k in 0..3 {
        let mut v = vec![0.0f32; channels];
        // Seed vector based on coordinate pattern
        for (c, item) in v.iter_mut().enumerate() {
            *item = (((c * 7 + k * 13 + 3) % 29) as f32) / 29.0 - 0.5;
        }

        for _ in 0..12 {
            // Deflate against previous eigenvectors
            for prev in &eig_vecs[..k] {
                let dot: f32 = v.iter().zip(prev.iter()).map(|(a, b)| a * b).sum();
                for c in 0..channels {
                    v[c] -= dot * prev[c];
                }
            }

            // Multiply by covariance matrix: v_next = C * v
            let mut v_next = vec![0.0f32; channels];
            for i in 0..channels {
                let mut sum = 0.0f32;
                let cov_row = &cov[i * channels..(i + 1) * channels];
                for j in 0..channels {
                    sum += cov_row[j] * v[j];
                }
                v_next[i] = sum;
            }

            // Deflate again
            for prev in &eig_vecs[..k] {
                let dot: f32 = v_next.iter().zip(prev.iter()).map(|(a, b)| a * b).sum();
                for c in 0..channels {
                    v_next[c] -= dot * prev[c];
                }
            }

            // Normalize
            let norm: f32 = v_next.iter().map(|x| x * x).sum::<f32>().sqrt();
            if norm > 1e-8 {
                for c in 0..channels {
                    v[c] = v_next[c] / norm;
                }
            } else {
                break;
            }
        }
        eig_vecs[k] = v;
    }

    // 4. Project latents onto top 3 principal components
    let mut p0 = vec![0.0f32; num_pixels];
    let mut p1 = vec![0.0f32; num_pixels];
    let mut p2 = vec![0.0f32; num_pixels];

    let e0 = &eig_vecs[0];
    let e1 = &eig_vecs[1];
    let e2 = &eig_vecs[2];

    for s in 0..num_pixels {
        let base = s * channels;
        let mut sum0 = 0.0f32;
        let mut sum1 = 0.0f32;
        let mut sum2 = 0.0f32;
        for c in 0..channels {
            let val = cur_latents[base + c] - means[c];
            sum0 += e0[c] * val;
            sum1 += e1[c] * val;
            sum2 += e2[c] * val;
        }
        p0[s] = sum0;
        p1[s] = sum1;
        p2[s] = sum2;
    }

    // 5. Compute standard deviations for normalization
    let std0 = (p0.iter().map(|x| x * x).sum::<f32>() * inv_n)
        .sqrt()
        .max(1e-4);
    let std1 = (p1.iter().map(|x| x * x).sum::<f32>() * inv_n)
        .sqrt()
        .max(1e-4);
    let std2 = (p2.iter().map(|x| x * x).sum::<f32>() * inv_n)
        .sqrt()
        .max(1e-4);

    let scale0 = 50.0 / std0;
    let scale1 = 35.0 / std1;
    let scale2 = 35.0 / std2;

    // 6. Map to low-res RGB [hh, ww]
    let mut lowres_rgb = vec![0u8; num_pixels * 3];
    for s in 0..num_pixels {
        let v0 = p0[s] * scale0;
        let v1 = p1[s] * scale1;
        let v2 = p2[s] * scale2;

        let r = (128.0 + v0 + v1).clamp(0.0, 255.0) as u8;
        let g = (128.0 + v0 - 0.5 * v1 + 0.5 * v2).clamp(0.0, 255.0) as u8;
        let b = (128.0 + v0 - v2).clamp(0.0, 255.0) as u8;

        lowres_rgb[s * 3] = r;
        lowres_rgb[s * 3 + 1] = g;
        lowres_rgb[s * 3 + 2] = b;
    }

    if upscale <= 1 {
        return Ok((lowres_rgb, ww as u32, hh as u32));
    }

    // 7. Fast bilinear upscale to (ww * upscale, hh * upscale)
    let out_w = ww * upscale;
    let out_h = hh * upscale;
    let mut out_rgb = vec![0u8; out_h * out_w * 3];

    let x_ratio = if out_w > 1 {
        (ww - 1) as f32 / (out_w - 1) as f32
    } else {
        0.0
    };
    let y_ratio = if out_h > 1 {
        (hh - 1) as f32 / (out_h - 1) as f32
    } else {
        0.0
    };

    for oy in 0..out_h {
        let src_y = oy as f32 * y_ratio;
        let y0 = src_y.floor() as usize;
        let y1 = (y0 + 1).min(hh - 1);
        let dy = src_y - y0 as f32;

        let out_row_offset = oy * out_w * 3;

        for ox in 0..out_w {
            let src_x = ox as f32 * x_ratio;
            let x0 = src_x.floor() as usize;
            let x1 = (x0 + 1).min(ww - 1);
            let dx = src_x - x0 as f32;

            let idx00 = (y0 * ww + x0) * 3;
            let idx01 = (y0 * ww + x1) * 3;
            let idx10 = (y1 * ww + x0) * 3;
            let idx11 = (y1 * ww + x1) * 3;

            let dst_idx = out_row_offset + ox * 3;

            for ch in 0..3 {
                let p00 = lowres_rgb[idx00 + ch] as f32;
                let p01 = lowres_rgb[idx01 + ch] as f32;
                let p10 = lowres_rgb[idx10 + ch] as f32;
                let p11 = lowres_rgb[idx11 + ch] as f32;

                let top = p00 * (1.0 - dx) + p01 * dx;
                let bottom = p10 * (1.0 - dx) + p11 * dx;
                let val = (top * (1.0 - dy) + bottom * dy).round().clamp(0.0, 255.0) as u8;

                out_rgb[dst_idx + ch] = val;
            }
        }
    }

    Ok((out_rgb, out_w as u32, out_h as u32))
}
