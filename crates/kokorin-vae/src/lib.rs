//! AutoencoderKLQwenImage21 VAE decode module for Kokorin.
//!
//! Features:
//! - Latents unpack, pack, per-channel denorm (`z = z * std + mean`), and preview crop & trim.
//! - Ring-safe banded decode slicing and direct-copy band stitching — every dispatch is
//!   banded/bounded, one bounded dispatch per logical op.
//! - 238-key BF16 VAE weights loader with temporal squeeze `(out, in, 1, kh, kw) -> (out, in, kh, kw)`.
//! - Pixel clamping helper `[-1.0, 1.0]`.

pub mod banded;
pub mod decoder;
pub mod encoder;
pub mod error;
pub mod gpu;
pub mod gpu_encoder;
pub mod latents;
pub mod layers;
pub mod ops;
pub mod preview;
pub mod weights;

pub use banded::{compute_band_slices, extract_band_input, stitch_bands, BandSlice};
pub use decoder::{AutoencoderKLQwenImage21Decoder, UpBlock};
pub use encoder::{AutoencoderKLQwenImage21Encoder, DownBlock};
pub use error::VaeError;
pub use gpu::GpuVaeDecoder;
pub use gpu_encoder::{
    combine_down_block_host, normalize_sampled_latents, prepare_encoder_input,
    validate_encode_band_rows, GpuDownBlock, GpuVaeEncoder, CONV_HALO, ENCODE_MAX_HALO,
    RESNET_HALO,
};
pub use latents::{
    center_crop_latents, denorm_latents, pack_latents, preview_crop_trim, trim_preview_image,
    unpack_latents, QWEN_IMAGE_21_LATENTS_MEAN, QWEN_IMAGE_21_LATENTS_STD,
};
pub use layers::{
    nearest_2x_upsample, AttentionBlock, AvgDown3D, DownsampleResample, DupUp3D, Resample,
    ResidualBlock,
};
pub use ops::{silu, silu_inplace, Conv2d, RmsNorm};
pub use preview::fast_latent_to_rgb;
pub use weights::{remap_vae_key, VaeTensor, VaeWeights, VAE_KEYS_238, VAE_REMAP_PAIRS};

/// Clamps all pixel values in `img` in-place to `[min, max]`.
///
/// Parity with Python VAE decode which clamps output to `[-1.0, 1.0]`.
pub fn clamp_pixels(img: &mut [f32], min: f32, max: f32) {
    for p in img.iter_mut() {
        *p = p.clamp(min, max);
    }
}
