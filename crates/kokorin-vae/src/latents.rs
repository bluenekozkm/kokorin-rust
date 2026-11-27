use crate::error::VaeError;

/// Unpacks packed latents from `[batch, seq_len, channels]` to `[batch, channels, 1, hh, ww]`.
///
/// In Qwen-Image-2.1:
/// `hh = 2 * (height as usize / 32)`
/// `ww = 2 * (width as usize / 32)`
/// `seq_len = hh * ww`
/// Both `height` and `width` must be exact multiples of 32.
pub fn unpack_latents(
    packed: &[f32],
    batch: usize,
    channels: usize,
    height: u32,
    width: u32,
) -> Result<Vec<f32>, VaeError> {
    if height == 0 || width == 0 || !height.is_multiple_of(32) || !width.is_multiple_of(32) {
        return Err(VaeError::InvalidLatentDimensions { height, width });
    }

    let hh = 2 * (height as usize / 32);
    let ww = 2 * (width as usize / 32);
    let seq_len = hh * ww;
    let expected_len = batch * seq_len * channels;

    if packed.len() != expected_len {
        return Err(VaeError::InvalidShape {
            key: "packed_latents".to_string(),
            expected: format!("[{batch}, {seq_len}, {channels}] (len {expected_len})"),
            actual: format!("len {}", packed.len()),
        });
    }

    let mut unpacked = vec![0.0f32; batch * channels * seq_len];

    for b in 0..batch {
        for c in 0..channels {
            let dst_channel_offset = (b * channels + c) * seq_len;
            for s in 0..seq_len {
                let src_idx = (b * seq_len + s) * channels + c;
                unpacked[dst_channel_offset + s] = packed[src_idx];
            }
        }
    }

    Ok(unpacked)
}

/// Inverts unpacking: transforms from `[batch, channels, 1, hh, ww]` back to `[batch, seq_len, channels]`.
pub fn pack_latents(
    unpacked: &[f32],
    batch: usize,
    channels: usize,
    height: u32,
    width: u32,
) -> Result<Vec<f32>, VaeError> {
    if height == 0 || width == 0 || !height.is_multiple_of(32) || !width.is_multiple_of(32) {
        return Err(VaeError::InvalidLatentDimensions { height, width });
    }

    let hh = 2 * (height as usize / 32);
    let ww = 2 * (width as usize / 32);
    let seq_len = hh * ww;
    let expected_len = batch * channels * seq_len;

    if unpacked.len() != expected_len {
        return Err(VaeError::InvalidShape {
            key: "unpacked_latents".to_string(),
            expected: format!("[{batch}, {channels}, 1, {hh}, {ww}] (len {expected_len})"),
            actual: format!("len {}", unpacked.len()),
        });
    }

    let mut packed = vec![0.0f32; batch * seq_len * channels];

    for b in 0..batch {
        for c in 0..channels {
            let src_channel_offset = (b * channels + c) * seq_len;
            for s in 0..seq_len {
                let dst_idx = (b * seq_len + s) * channels + c;
                packed[dst_idx] = unpacked[src_channel_offset + s];
            }
        }
    }

    Ok(packed)
}

/// Pre-configured 64-channel latents mean for Qwen-Image-2.1 AutoencoderKL.
#[allow(clippy::approx_constant)]
pub const QWEN_IMAGE_21_LATENTS_MEAN: &[f32; 64] = &[
    0.5126, 0.7721, -0.0631, 1.3506, -0.7855, -2.1025, -0.3458, 1.3722, 1.8873, -1.7177, -0.651,
    0.2732, 0.7562, -0.6163, -1.0277, 3.8363, 2.021, 0.0472, 0.932, 2.0087, 2.4954, -0.1391,
    -1.4249, 1.8464, -0.5236, 1.2826, 3.7046, -1.3035, 2.7286, -1.4518, -1.9036, -1.9955, -0.0342,
    -1.0265, -0.7636, 3.0555, 0.0746, -3.0751, -0.1076, 1.7376, -1.0914, -1.9435, -0.2784, -1.368,
    0.4809, -0.4433, 0.3764, 0.5729, -2.0595, 1.096, -1.326, -2.0211, -5.0179, 0.5275, 4.0162,
    1.8505, 0.3026, 1.9373, 1.4937, 0.2632, 0.5547, -1.7121, -0.1562, 0.0304,
];

/// Pre-configured 64-channel latents standard deviation for Qwen-Image-2.1 AutoencoderKL.
pub const QWEN_IMAGE_21_LATENTS_STD: &[f32; 64] = &[
    3.2001, 3.2936, 3.4321, 3.0091, 3.1061, 4.0379, 4.0705, 3.791, 3.0785, 3.65, 3.9308, 3.0904,
    2.8778, 3.7675, 3.732, 5.0756, 3.2864, 4.0397, 3.1317, 4.0443, 2.9249, 3.9454, 3.0988, 4.2489,
    3.4896, 3.8513, 3.9323, 3.4719, 3.7498, 4.283, 3.5694, 4.2467, 3.9037, 3.2947, 5.077, 3.5075,
    3.27, 3.4767, 2.8063, 5.1125, 3.5327, 4.7833, 3.1286, 4.1819, 3.8527, 3.8312, 3.5605, 4.3875,
    3.9624, 4.0168, 3.5643, 4.055, 5.5614, 4.2963, 4.408, 3.4959, 3.8747, 3.7608, 3.5735, 3.149,
    3.7662, 3.6746, 3.4563, 3.8161,
];

/// In-place per-channel latent denormalization: `z = z * std + mean`.
pub fn denorm_latents(
    unpacked: &mut [f32],
    mean: &[f32],
    std: &[f32],
    channels: usize,
    spatial_dim: usize,
) -> Result<(), VaeError> {
    if mean.len() != channels {
        return Err(VaeError::InvalidShape {
            key: "latents_mean".to_string(),
            expected: format!("channels = {channels}"),
            actual: format!("len {}", mean.len()),
        });
    }
    if std.len() != channels {
        return Err(VaeError::InvalidShape {
            key: "latents_std".to_string(),
            expected: format!("channels = {channels}"),
            actual: format!("len {}", std.len()),
        });
    }
    if channels == 0 || spatial_dim == 0 {
        return Err(VaeError::InvalidShape {
            key: "spatial_dim".to_string(),
            expected: "non-zero dimensions".to_string(),
            actual: format!("channels={channels}, spatial_dim={spatial_dim}"),
        });
    }

    let block_size = channels * spatial_dim;
    if !unpacked.len().is_multiple_of(block_size) {
        return Err(VaeError::InvalidShape {
            key: "unpacked".to_string(),
            expected: format!("multiple of channels*spatial_dim ({block_size})"),
            actual: format!("len {}", unpacked.len()),
        });
    }

    let batch = unpacked.len() / block_size;
    for b in 0..batch {
        for c in 0..channels {
            let m = mean[c];
            let s = std[c];
            let offset = (b * channels + c) * spatial_dim;
            for i in 0..spatial_dim {
                unpacked[offset + i] = unpacked[offset + i] * s + m;
            }
        }
    }

    Ok(())
}

/// Center-crops latents spatially from `[hh, ww]` to `[crop_hh, crop_ww]` before VAE decoding.
///
/// Input layout: planar `[batch, channels, hh, ww]`.
/// Output layout: planar `[batch, channels, crop_hh, crop_ww]`.
pub fn center_crop_latents(
    latents: &[f32],
    batch: usize,
    channels: usize,
    hh: usize,
    ww: usize,
    crop_hh: usize,
    crop_ww: usize,
) -> Result<Vec<f32>, VaeError> {
    if crop_hh > hh || crop_ww > ww {
        return Err(VaeError::InvalidShape {
            key: "center_crop_latents".to_string(),
            expected: format!("crop_hh <= {hh}, crop_ww <= {ww}"),
            actual: format!("crop_hh={crop_hh}, crop_ww={crop_ww}"),
        });
    }
    if crop_hh == 0 || crop_ww == 0 || channels == 0 || batch == 0 {
        return Err(VaeError::InvalidShape {
            key: "center_crop_latents".to_string(),
            expected: "non-zero dimensions".to_string(),
            actual: format!(
                "batch={batch}, channels={channels}, crop_hh={crop_hh}, crop_ww={crop_ww}"
            ),
        });
    }

    let spatial_in = hh * ww;
    let expected_len = batch * channels * spatial_in;
    if latents.len() != expected_len {
        return Err(VaeError::InvalidShape {
            key: "latents".to_string(),
            expected: format!("batch*channels*hh*ww = {expected_len}"),
            actual: format!("len {}", latents.len()),
        });
    }

    let spatial_out = crop_hh * crop_ww;
    let r0 = (hh - crop_hh) / 2;
    let c0 = (ww - crop_ww) / 2;

    let mut out = vec![0.0f32; batch * channels * spatial_out];

    for b in 0..batch {
        for c in 0..channels {
            let src_ch_offset = (b * channels + c) * spatial_in;
            let dst_ch_offset = (b * channels + c) * spatial_out;

            for r in 0..crop_hh {
                let src_r = r0 + r;
                let src_start = src_ch_offset + src_r * ww + c0;
                let dst_start = dst_ch_offset + r * crop_ww;
                out[dst_start..dst_start + crop_ww]
                    .copy_from_slice(&latents[src_start..src_start + crop_ww]);
            }
        }
    }

    Ok(out)
}

/// Trims border pixels (`trim_px`, e.g. `_PREVIEW_TRIM * 16`) from all four borders
/// of a decoded preview image `[channels, height, width]`.
///
/// Output dimensions are `[channels, height - 2*trim_px, width - 2*trim_px]`.
pub fn trim_preview_image(
    img: &[f32],
    channels: usize,
    height: usize,
    width: usize,
    trim_px: usize,
) -> Result<Vec<f32>, VaeError> {
    if height <= 2 * trim_px || width <= 2 * trim_px {
        return Err(VaeError::InvalidShape {
            key: "trim_preview_image".to_string(),
            expected: format!(
                "height > 2*trim_px ({}) and width > 2*trim_px ({})",
                2 * trim_px,
                2 * trim_px
            ),
            actual: format!("height={height}, width={width}, trim_px={trim_px}"),
        });
    }
    if channels == 0 {
        return Err(VaeError::InvalidShape {
            key: "trim_preview_image".to_string(),
            expected: "channels > 0".to_string(),
            actual: "channels = 0".to_string(),
        });
    }

    let spatial_in = height * width;
    let block_size = channels * spatial_in;
    if img.is_empty() || !img.len().is_multiple_of(block_size) {
        return Err(VaeError::InvalidShape {
            key: "img".to_string(),
            expected: format!("multiple of channels*height*width ({block_size})"),
            actual: format!("len {}", img.len()),
        });
    }

    let batch = img.len() / block_size;
    let final_h = height - 2 * trim_px;
    let final_w = width - 2 * trim_px;
    let spatial_out = final_h * final_w;

    let mut out = vec![0.0f32; batch * channels * spatial_out];

    for b in 0..batch {
        for c in 0..channels {
            let src_ch_offset = (b * channels + c) * spatial_in;
            let dst_ch_offset = (b * channels + c) * spatial_out;

            for r in 0..final_h {
                let src_r = trim_px + r;
                let src_start = src_ch_offset + src_r * width + trim_px;
                let dst_start = dst_ch_offset + r * final_w;
                out[dst_start..dst_start + final_w]
                    .copy_from_slice(&img[src_start..src_start + final_w]);
            }
        }
    }

    Ok(out)
}

/// Center-crop at native latent scale and trim boundary pixels (combined legacy helper).
pub fn preview_crop_trim(
    latents: &[f32],
    hh: usize,
    ww: usize,
    channels: usize,
    crop_hh: usize,
    crop_ww: usize,
    trim: usize,
) -> Result<Vec<f32>, VaeError> {
    let cropped = center_crop_latents(latents, 1, channels, hh, ww, crop_hh, crop_ww)?;
    trim_preview_image(&cropped, channels, crop_hh, crop_ww, trim)
}
