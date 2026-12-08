//! Filesystem, tokenization and multimodal-encoding helpers shared by the job
//! stages.

use std::path::{Path, PathBuf};

use kokorin_encoder::{
    build_multimodal_items, EncoderOutput, GgufTokenizerInfo, MultimodalItem, Qwen3VlLmModel,
    IMAGE_PAD_TOKEN_ID,
};
use kokorin_pipeline::edit::{calculate_dimensions, resize_lanczos_rgb, ReferenceImage, MAX_REFS};
use kokorin_pipeline::error::PipelineError;
use kokorin_pipeline::preview::PreviewFrame;
use kokorin_store::Store;
use sha2::{Digest, Sha256};

use crate::error::JobError;
use crate::events::{JobEvent, JobHooks};

/// Upper bound for either side of a flattened reference image. Parity with
/// the reference upload stage's `MAX_REF_SIDE = 1024` cap: the capped
/// RGB image feeds BOTH the vision tower and the VAE.
pub const MAX_REF_SIDE: u32 = 1024;

/// Resolves cache file path from output directory / file path.
pub fn resolve_cache_path(path_or_dir: &Path, default_name: &str) -> PathBuf {
    if let Some(ext) = path_or_dir.extension() {
        if ext == "bin" || ext == "json" {
            return path_or_dir.to_path_buf();
        }
    }
    path_or_dir.join(default_name)
}

/// PIL `MULDIV255` (`AlphaComposite.c`): `(a*b + 128)` accumulated so that
/// `((tmp >> 8) + tmp) >> 8` rounds `a*b/255` to nearest with PIL's exact
/// integer arithmetic. Only used for the white composite below.
fn muldiv255(a: u32, b: u32) -> u32 {
    let tmp = a * b + 128;
    ((tmp >> 8) + tmp) >> 8
}

/// Thumbnail box-fit dimensions, replicating PIL `Image.thumbnail`'s
/// aspect-preserving, downscale-only fit (`Pillow 12.3 Image.thumbnail`,
/// `preserve_aspect_ratio` + `round_aspect`): never upscales, and rounds the
/// derived side to whichever of floor/ceil keeps the aspect ratio closest
/// (ties → floor), minimum 1.
fn thumbnail_size(w: u32, h: u32, max_side: u32) -> (u32, u32) {
    let (x, y) = (f64::from(max_side), f64::from(max_side));
    if f64::from(w) <= x && f64::from(h) <= y {
        return (w, h);
    }
    let aspect = f64::from(w) / f64::from(h);
    let round_aspect = |number: f64, key: &dyn Fn(f64) -> f64| -> u32 {
        let fl = number.floor();
        let ce = number.ceil();
        let n = if key(fl) <= key(ce) { fl } else { ce };
        n.max(1.0) as u32
    };
    if x / y >= aspect {
        let nx = round_aspect(y * aspect, &|n: f64| (aspect - n / y).abs());
        (nx, max_side)
    } else {
        let ny = round_aspect(x / aspect, &|n: f64| {
            if n == 0.0 {
                0.0
            } else {
                (aspect - x / n).abs()
            }
        });
        (max_side, ny)
    }
}

/// Decodes image bytes and flattens them exactly like the reference upload
/// stage's `flatten_rgba`: alpha-composite over opaque white →
/// RGB, then a downscale-only LANCZOS thumbnail cap at `max_side` per side.
///
/// This single flattened RGB is what BOTH the vision tower and the VAE
/// consume downstream (one decode per reference, shared by the embed and
/// ref-latent paths — reference pipeline step 1 feeds both from the same
/// pixels). No EXIF-orientation handling anywhere on this path: PIL does not
/// apply it either, and adding it here would be a divergence.
///
/// The composite uses PIL's exact integer rounding (`MULDIV255`), so opaque
/// images pass through pixel-identical to a plain RGB decode and
/// semi-transparent blends match the reference bytes. The thumbnail resample is
/// the `image` crate's Lanczos3 (no hand-rolled kernel, library-ladder rule):
/// near-identical to PIL's LANCZOS but not bit-identical (PIL additionally
/// runs an internal integer `reduce` pre-pass at `reducing_gap = 2.0`).
/// Returns the interleaved RGB8 buffer and its dimensions.
pub fn flatten_rgba(bytes: &[u8], max_side: u32) -> Result<(Vec<u8>, u32, u32), JobError> {
    let dyn_img = image::load_from_memory(bytes)?;
    let rgba = dyn_img.to_rgba8();
    let (w, h) = (rgba.width(), rgba.height());

    let mut rgb = Vec::with_capacity(3 * (w as usize) * (h as usize));
    for px in rgba.into_raw().as_chunks::<4>().0 {
        let (r, g, b, a) = (
            u32::from(px[0]),
            u32::from(px[1]),
            u32::from(px[2]),
            u32::from(px[3]),
        );
        // Porter-Duff "over" an opaque white backdrop, PIL rounding:
        // out = round(255*(255-a)/255) + round(c*a/255). For a == 255 this is
        // exactly c (opaque pass-through); for a == 0 exactly 255.
        let white = muldiv255(255, 255 - a);
        rgb.push((white + muldiv255(r, a)) as u8);
        rgb.push((white + muldiv255(g, a)) as u8);
        rgb.push((white + muldiv255(b, a)) as u8);
    }

    let (tw, th) = thumbnail_size(w, h, max_side);
    if (tw, th) != (w, h) {
        let src = image::RgbImage::from_raw(w, h, rgb).ok_or_else(|| {
            JobError::Other(format!(
                "flatten_rgba: decoded buffer length mismatch for {w}x{h}"
            ))
        })?;
        let resized = image::imageops::resize(&src, tw, th, image::imageops::FilterType::Lanczos3);
        return Ok((resized.into_raw(), tw, th));
    }
    Ok((rgb, w, h))
}

/// Loads and validates reference images from filesystem paths.
///
/// Every image is white-composited and thumbnail-capped once
/// ([`flatten_rgba`], `MAX_REF_SIDE`); the resulting capped RGB is stored
/// planar-normalized on the [`ReferenceImage`], whose `width`/`height` are
/// the CAPPED dimensions (the ratio the pipeline's per-ref resize then uses,
/// matching Python where `img.size` is read after `flatten_rgba`). The
/// SHA-256 stays over the raw file bytes.
pub fn load_reference_images(refs: &[PathBuf]) -> Result<Vec<ReferenceImage>, JobError> {
    if refs.len() > kokorin_config::MAX_REFS {
        return Err(JobError::InvalidArgument(format!(
            "Too many reference images ({}); maximum allowed is {}",
            refs.len(),
            kokorin_config::MAX_REFS
        )));
    }

    let mut out = Vec::with_capacity(refs.len());
    for path in refs {
        if !path.exists() {
            return Err(JobError::InvalidArgument(format!(
                "Reference image not found: {}",
                path.display()
            )));
        }
        let bytes = std::fs::read(path)?;
        let mut hasher = Sha256::new();
        hasher.update(&bytes);
        let sha256 = format!("{:x}", hasher.finalize());

        let (rgb, width, height) = flatten_rgba(&bytes, MAX_REF_SIDE)?;
        let ref_img = ReferenceImage::from_rgb_interleaved_u8(sha256, &rgb, width, height)?;
        out.push(ref_img);
    }
    Ok(out)
}

/// Tokenizes a text-only prompt with vocabulary lookup.
///
/// Fails loud when `num_image_tokens > 0`: the edit template
/// wraps every reference's pad run in `<|vision_start|>`/`<|vision_end|>`
/// with per-reference `<imageN>` markers, which requires the per-reference
/// pad counts — use [`tokenize_multimodal_prompt`].
pub fn tokenize_prompt(
    tokenizer: Option<&GgufTokenizerInfo>,
    prompt: &str,
    num_image_tokens: usize,
    vocab_size: usize,
) -> Result<Vec<u32>, PipelineError> {
    if num_image_tokens > 0 {
        return Err(PipelineError::InvalidRefImages(format!(
            "tokenize_prompt is text-only; {num_image_tokens} image pads need the \
             per-reference vision_start/vision_end template (tokenize_multimodal_prompt)"
        )));
    }
    if let Some(info) = tokenizer {
        if !info.vocab.is_empty() {
            if info.vocab.len() >= 1000 {
                return Ok(info.tokenize_prompt_with_system(prompt, vocab_size));
            }

            // Fallback for small synthetic/dummy test vocabs
            let formatted = info.format_prompt(None, prompt);
            let mut tokens = greedy_vocab_tokenize(&formatted, info, vocab_size);
            if tokens.is_empty() {
                tokens.push(0);
            }
            return Ok(tokens);
        }
    }

    Ok(vec![0])
}

/// Greedy longest-prefix vocab match over the byte-encoded form of `text`
/// (the shared small-synthetic-vocab matcher).
fn greedy_vocab_tokenize(text: &str, info: &GgufTokenizerInfo, vocab_size: usize) -> Vec<u32> {
    let mut tokens = Vec::new();
    let mut remaining = text;
    while !remaining.is_empty() {
        let mut matched = false;
        let max_len = remaining.len().min(64);
        for len in (1..=max_len).rev() {
            if let Some(prefix) = remaining.get(..len) {
                if let Some(&id) = info.vocab_map.get(prefix) {
                    if (id as usize) < vocab_size {
                        tokens.push(id);
                        remaining = &remaining[len..];
                        matched = true;
                        break;
                    }
                }
            }
        }
        if !matched {
            let next_char_len = remaining.chars().next().map_or(1, |c| c.len_utf8());
            remaining = &remaining[next_char_len..];
        }
    }
    tokens
}

/// Tokenizes the edit prompt with one `<|vision_start|><|image_pad|>×N<|vision_end|>`
/// vision unit per reference and derives the matching M-RoPE items,
/// replicating the HF processor expansion of diffusers' ti2i template.
///
/// The user segment holds, per reference in order: the literal `<imageN>`
/// marker (ordinary text pieces — HF keeps `<imageN>` out of the special-token
/// set), `<|vision_start|>`, `N = grid_h * grid_w` pad tokens, `<|vision_end|>`;
/// consecutive reference units start with one text segment `" <imageN>"`
/// (diffusers: `"<image1>…" + " <image2>…" + …`; the Qwen pretokenizer glues
/// the leading space onto the punctuation run, giving `Ġ<`+`image`+`N`+`>`
/// in the real vocab). The pads stay the ONLY vision slots;
/// `vision_start`/`vision_end` are ordinary text slots that advance the shared
/// M-RoPE text position. Small synthetic test vocabs (no vision tokens in the
/// vocab) keep the simple convention of prepending one contiguous pad run.
/// [`build_multimodal_items`] consumes the per-reference merged grids in order
/// and fails loud when they do not account for every pad token.
pub fn tokenize_multimodal_prompt(
    tokenizer: Option<&GgufTokenizerInfo>,
    prompt: &str,
    vision_grids: &[(usize, usize)],
    vocab_size: usize,
) -> Result<(Vec<u32>, Vec<MultimodalItem>), PipelineError> {
    let per_ref_pads: Vec<usize> = vision_grids.iter().map(|(gh, gw)| gh * gw).collect();
    let total_pads: usize = per_ref_pads.iter().sum();

    let real_vocab = tokenizer.is_some_and(|info| info.vocab.len() >= 1000);
    let token_ids = if real_vocab {
        let info = tokenizer.expect("real_vocab guard");
        info.tokenize_prompt_multiref(
            prompt,
            &per_ref_pads,
            IMAGE_PAD_TOKEN_ID,
            kokorin_encoder::VISION_START_TOKEN_ID,
            kokorin_encoder::VISION_END_TOKEN_ID,
            vocab_size,
        )
    } else {
        // Small synthetic/dummy test vocab: the vocab has no vision tokens, so
        // keep the prepend convention (one contiguous pad run).
        let mut tokens = match tokenizer {
            Some(info) if !info.vocab.is_empty() => {
                let formatted = info.format_prompt(None, prompt);
                let matched_tokens = greedy_vocab_tokenize(&formatted, info, vocab_size);
                if matched_tokens.is_empty() {
                    vec![0]
                } else {
                    matched_tokens
                }
            }
            _ => vec![0],
        };
        let mut full_tokens = Vec::with_capacity(tokens.len() + total_pads);
        full_tokens.extend(std::iter::repeat_n(IMAGE_PAD_TOKEN_ID, total_pads));
        full_tokens.append(&mut tokens);
        full_tokens
    };

    let items = build_multimodal_items(&token_ids, IMAGE_PAD_TOKEN_ID, vision_grids)?;
    Ok((token_ids, items))
}

/// Computes the multimodal embedding for a prompt plus 1..=10 reference
/// images using the ALREADY-RESIDENT embed models: the tower/LM load
/// happened in the embed phase ([`crate::slots::EmbedLoadJob`]) and the
/// release happens at the ONE embed boundary after this function returns —
/// `drop_device` per component, one sync, `chain.verify_release` (both
/// models are resident TOGETHER through the phase, one shared lifecycle).
///
/// Each reference is resized with exact-size LANCZOS to
/// `calculate_dimensions(target_area, w/h)` — dimensions derived from the
/// reference's OWN aspect ratio at `target_area = output_resolution²`
/// (multiples of 32, same geometry the cache key records), mirroring diffusers
/// `QwenImage21Pipeline` step 1; the encoded vision tower and all
/// vision embeddings are combined into ONE joint sequence with the prompt text
/// tokens; `image_pad_mask` covers every reference's vision slots. System
/// prompt tokens are dropped from the result when a real vocabulary is
/// present, matching the text-only contract.
///
/// The tower runs on GPU (bf16-resident `GpuVisionTower`) when it was loaded
/// for `vision_backend == Gpu`; anything else keeps the CPU f32 tower. GPU
/// errors fail loud — there is no silent CPU fallback. On the HIP backend the
/// LM forward RETAINS its device state (the resident set was loaded by the
/// phase and outlives this call until the boundary).
///
/// Progress surfaces through `hooks`: per-reference vision encodes and the
/// LM forward (a run wedged mid-stage ends on a "started" line with no
/// matching "finished"), plus a loud warning when the GGUF tokenizer metadata
/// is unreadable (the fallback tokenizes to a single dummy token — the caller
/// must see why a run would ignore its prompt).
#[allow(clippy::too_many_arguments)]
pub fn compute_multimodal_embed(
    lm: &mut Qwen3VlLmModel<'_>,
    tower: &mut crate::slots::LoadedTower<'_>,
    prompt: &str,
    ref_images: &[ReferenceImage],
    target_area: u32,
    backend: kokorin_config::Backend,
    hooks: &JobHooks,
) -> Result<EncoderOutput, PipelineError> {
    if ref_images.is_empty() || ref_images.len() > MAX_REFS {
        return Err(PipelineError::InvalidRefImages(format!(
            "count {} outside allowed range 1..={MAX_REFS}",
            ref_images.len()
        )));
    }
    let lm_file = lm.file.ok_or_else(|| {
        PipelineError::EncoderError(kokorin_encoder::EncoderError::ContractViolation(
            "compute_multimodal_embed: the LM model has no bound GGUF file (the embed phase \
             must load it from_gguf)"
                .to_string(),
        ))
    })?;

    // A missing/unreadable tokenizer is not fatal here (synthetic test GGUFs
    // ship without one and tokenize to the single dummy token), but a real
    // run on such a cache would silently ignore the prompt — warn loudly.
    let tokenizer_info = match GgufTokenizerInfo::from_gguf_meta(lm_file.meta()) {
        Ok(info) => Some(info),
        Err(e) => {
            hooks.emit(JobEvent::Log(format!(
                "[Stage 1] Warning: tokenizer metadata unreadable in the LM GGUF: {e}; \
                 the prompt tokenizes to a single dummy token, so the image \
                 would not follow the prompt"
            )));
            None
        }
    };
    let vocab_size = lm_file
        .tensor("token_embd.weight")
        .map(|t| t.info.n_rows() as usize)
        .unwrap_or(32000);

    let use_gpu_tower = tower.gpu.is_some();
    let mut vision_parts = Vec::with_capacity(ref_images.len());
    let mut vision_grids = Vec::with_capacity(ref_images.len());
    for (idx, ref_img) in ref_images.iter().enumerate() {
        let aspect_ratio = f64::from(ref_img.width) / f64::from(ref_img.height);
        let (ref_w, ref_h) = calculate_dimensions(target_area, aspect_ratio);
        let resized = resize_lanczos_rgb(
            &ref_img.pixels,
            ref_img.width as usize,
            ref_img.height as usize,
            ref_w as usize,
            ref_h as usize,
        )?;
        let t_vision = std::time::Instant::now();
        hooks.emit(JobEvent::Log(format!(
            "[Vision] Reference {}/{} vision encode started ({}x{} → {}x{}, tower: {})...",
            idx + 1,
            ref_images.len(),
            ref_img.width,
            ref_img.height,
            ref_w,
            ref_h,
            if use_gpu_tower { "gpu" } else { "cpu" }
        )));
        let vision_out = if let Some(tower) = tower.gpu.as_mut() {
            tower.forward_image_gpu(&resized, ref_h as usize, ref_w as usize)?
        } else if let Some(tower) = tower.cpu.as_mut() {
            tower.forward_image(&resized, ref_h as usize, ref_w as usize)?
        } else {
            return Err(PipelineError::EncoderError(
                kokorin_encoder::EncoderError::ContractViolation(
                    "compute_multimodal_embed: no vision tower loaded — the embed phase \
                     must run EmbedLoadJob with the mmproj file"
                        .to_string(),
                ),
            ));
        };
        hooks.emit(JobEvent::Log(format!(
            "[Stage 1] Reference {}/{} vision encode finished in {:.2}s ({}x{} → {}x{}, tower: {})",
            idx + 1,
            ref_images.len(),
            t_vision.elapsed().as_secs_f32(),
            ref_img.width,
            ref_img.height,
            ref_w,
            ref_h,
            if use_gpu_tower { "gpu" } else { "cpu" }
        )));
        vision_grids.push(vision_out.merged_grid);
        vision_parts.push(vision_out);
    }
    let vision_out = kokorin_encoder::VisionOutput::combine(&vision_parts)?;

    let (token_ids, multimodal_items) =
        tokenize_multimodal_prompt(tokenizer_info.as_ref(), prompt, &vision_grids, vocab_size)?;

    let t_lm = std::time::Instant::now();
    hooks.emit(JobEvent::Log(format!(
        "[TextEncoder] LM forward started ({} tokens, {} vision slots)...",
        token_ids.len(),
        vision_grids.iter().map(|(gh, gw)| gh * gw).sum::<usize>(),
    )));
    // The resident set was uploaded by the phase load
    // (`ensure_resident` inside `EmbedLoadJob::run`); the forward retains
    // the device state — the embed boundary releases it.
    let mut encoder_output = if backend == kokorin_config::Backend::Hip {
        lm.forward_gpu_with_retention(
            &token_ids,
            Some(&vision_out),
            Some(&multimodal_items),
            None,
            true,
            true,
            None,
        )?
    } else {
        lm.forward_multimodal(
            &token_ids,
            Some(&vision_out),
            Some(&multimodal_items),
            None,
            true,
        )?
    };
    hooks.emit(JobEvent::Log(format!(
        "[Stage 1] LM forward finished in {:.2}s ({} tokens, {} vision slots)",
        t_lm.elapsed().as_secs_f32(),
        token_ids.len(),
        vision_grids.iter().map(|(gh, gw)| gh * gw).sum::<usize>(),
    )));

    if tokenizer_info
        .as_ref()
        .is_some_and(|info| info.vocab.len() >= 1000)
        && encoder_output.seq_len > kokorin_encoder::SYSTEM_PROMPT_DROP_TOKENS
    {
        encoder_output.drop_tokens(kokorin_encoder::SYSTEM_PROMPT_DROP_TOKENS)?;
    }

    Ok(encoder_output)
}

/// Encodes an interleaved RGB or RGBA buffer as PNG bytes.
pub fn encode_rgb_png(pixels: &[u8], width: u32, height: u32) -> Result<Vec<u8>, JobError> {
    let hw = (width * height) as usize;
    let mut out = std::io::Cursor::new(Vec::new());
    if pixels.len() == hw * 4 {
        let img_buf: image::RgbaImage =
            image::ImageBuffer::from_raw(width, height, pixels.to_vec()).ok_or_else(|| {
                JobError::Other(format!(
                    "Failed to construct RGBA image buffer of size {width}x{height}"
                ))
            })?;
        img_buf.write_to(&mut out, image::ImageFormat::Png)?;
    } else if pixels.len() == hw * 3 {
        let img_buf: image::RgbImage = image::ImageBuffer::from_raw(width, height, pixels.to_vec())
            .ok_or_else(|| {
                JobError::Other(format!(
                    "Failed to construct RGB image buffer of size {width}x{height}"
                ))
            })?;
        img_buf.write_to(&mut out, image::ImageFormat::Png)?;
    } else {
        return Err(JobError::Other(format!(
            "Buffer length {} does not match 3x{hw} or 4x{hw} for {width}x{height}",
            pixels.len()
        )));
    }
    Ok(out.into_inner())
}

/// Saves an interleaved RGB or RGBA buffer as a PNG image file.
pub fn save_image(path: &Path, pixels: &[u8], width: u32, height: u32) -> Result<(), JobError> {
    if let Some(parent) = path.parent() {
        if !parent.as_os_str().is_empty() {
            std::fs::create_dir_all(parent)?;
        }
    }
    std::fs::write(path, encode_rgb_png(pixels, width, height)?)?;
    Ok(())
}

/// Saves an interleaved RGB or RGBA buffer as a PNG image file.
pub fn save_rgb_image(path: &Path, pixels: &[u8], width: u32, height: u32) -> Result<(), JobError> {
    save_image(path, pixels, width, height)
}

/// Stores one preview frame inline during denoise — non-fatal: a failed
/// preview never fails the job (the final output is unaffected), but it is
/// never silent either. Emits the structured `Preview` event on success;
/// both routes share this policy (the t2i route's original mechanism).
pub fn store_preview_frame(
    frame: &PreviewFrame,
    store: &Store,
    hooks: &JobHooks,
    total_steps: usize,
) {
    let stored = encode_rgb_png(&frame.rgb, frame.width, frame.height)
        .and_then(|png| store.put_file(&png, "png").map_err(JobError::from));
    match stored {
        Ok(sha) => {
            hooks.emit(JobEvent::Preview {
                step: frame.step,
                sha: sha.clone(),
            });
            hooks.emit(JobEvent::Log(format!(
                "[Preview] Saved fast preview (<2ms): store entry {sha}"
            )));
        }
        Err(e) => hooks.emit(JobEvent::Log(format!(
            "[Preview] Warning: fast preview failed at step {}/{} (non-fatal): {e}",
            frame.step + 1,
            total_steps
        ))),
    }
}
