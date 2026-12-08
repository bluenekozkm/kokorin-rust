//! Denoise preview frames — the one in-loop preview mechanism, shared by
//! both routes (text-to-image and edit).
//!
//! A preview watches progress, it does not judge quality: the frame is a
//! fast PCA projection of the latent grid (`kokorin_vae::fast_latent_to_rgb`,
//! <2ms, no VAE weights), never a VAE decode. That keeps a preview from ever
//! stalling the denoise loop at any output resolution. The final decode is
//! the only place the VAE renders pixels.

use crate::error::PipelineError;
use kokorin_vae::fast_latent_to_rgb;

/// Preview upscale factor: a preview renders at 1/4 of the output
/// resolution (the latent grid is output/16, so the frame is output/4).
const PREVIEW_UPSCALE: usize = 4;

/// One preview frame captured during denoising.
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct PreviewFrame {
    /// Step index (0-based) at which this preview was captured.
    pub step: usize,
    /// Width of the preview image in pixels.
    pub width: u32,
    /// Height of the preview image in pixels.
    pub height: u32,
    /// Interleaved RGB bytes `[R, G, B, R, G, B, ...]`.
    pub rgb: Vec<u8>,
}

/// Builds one preview frame from intermediate denoise latents.
///
/// The single preview mechanism both routes share: the fast latent-grid
/// projection at [`PREVIEW_UPSCALE`] (1/4 of the output resolution). Fails
/// loud when the buffer does not hold exactly `channels` values per latent
/// pixel — a shape mismatch is a real invariant violation, not a preview
/// hiccup. Consumers decide their own error policy for the frame itself
/// (the jobs store previews non-fatally).
pub fn preview_frame(
    latents: &[f32],
    height: u32,
    width: u32,
    channels: usize,
    step: usize,
) -> Result<PreviewFrame, PipelineError> {
    let (rgb, w, h) = fast_latent_to_rgb(latents, height, width, channels, PREVIEW_UPSCALE)
        .map_err(PipelineError::VaeError)?;
    Ok(PreviewFrame {
        step,
        width: w,
        height: h,
        rgb,
    })
}
