//! Diagnostic probe: measure 16px periodicity where it
//! lives — in the FINAL LATENTS of the real pipelines, before any decode.
//!
//! Context: an exact-oracle comparison exonerated the VAE decoder (bit-exact
//! match, no period-16px op) and earlier probing showed the CPU DiT velocity
//! field is smooth at every depth. Yet real outputs show a visible 16px grid,
//! and image-space fold metrics are polluted by content. This tool runs the
//! REAL routes the way `bench.rs::run_bench` (t2i) and `run_edit_job` (edit)
//! do, dumps the final packed target latents BEFORE decode, and measures
//! per-cell (1-latent-px = 16 image-px) structure in latent space per channel:
//!
//!   - high-pass cell residual r(y,x) = z(y,x) − avg of the 4 spatial
//!     neighbors (neighbor indices clamped at the grid border),
//!   - per channel: mean(z), std(z), rms(r), max|r|, fraction of cells with
//!     |r| > 3·rms(r), and mean r at the (x+y)%2 checkerboard phases,
//!   - aggregate: mean over channels and the worst 8 channels by rms(r)
//!     in units of that channel's measured spatial std (latent σ units).
//!
//! The same latents are then decoded ONCE on the CPU (fp32, banded exactly
//! like production) and the vae_probe image fold (pitch 16, trim 48) is
//! printed so the latent metric and the image metric land in one report.
//!
//! Arms (both 768 high × 512 wide, 8 steps, seed 7):
//!   t2i  — staged text-to-image route, no refs (bench.rs-style fresh embed)
//!   edit — 1-reference edit route (reference-conditioned joint denoise)
//!
//! Artifacts: outputs/probes/<tag>_latents.bin (header magic "KLG1" + u32
//! seq LE + u32 ch LE, then seq*ch little-endian f32, packed [seq, ch]) and
//! outputs/probes/latent_grid_<tag>.png. No assertions about cleanliness —
//! this is a measurement tool.
//!
//! Usage: cargo run -p kokorin-jobs --example latent_grid -- [config.toml]

use std::path::{Path, PathBuf};

use kokorin_config::Config;
use kokorin_dit::{BlockStreamer, DitConditioning, DitConfig, DitModel, DitWeights};
use kokorin_encoder::{GgufTokenizerInfo, Qwen3VlLmModel, SYSTEM_PROMPT_DROP_TOKENS};
use kokorin_gguf::GgufFile;
use kokorin_jobs::media::{
    compute_multimodal_embed, load_reference_images, save_rgb_image, tokenize_prompt,
};
use kokorin_jobs::{JobEvent, JobHooks};
use kokorin_pipeline::cache::{compute_cache_key, EmbedCache};
use kokorin_pipeline::cancel::CancelToken;
use kokorin_pipeline::denoise::{DenoiseConfig, DenoiseLoop};
use kokorin_pipeline::edit::{calculate_dimensions, resize_lanczos_rgb};
use kokorin_pipeline::scheduler::FlowMatchEulerDiscreteScheduler;
use kokorin_pipeline::t2i::generate_normal_latents;
use kokorin_vae::latents::{unpack_latents, QWEN_IMAGE_21_LATENTS_STD};
use kokorin_vae::{AutoencoderKLQwenImage21Decoder, AutoencoderKLQwenImage21Encoder, VaeWeights};

const HEIGHT: u32 = 768;
const WIDTH: u32 = 512;
const STEPS: usize = 8;
const SEED: u64 = 7;
const CH: usize = 64;

const T2I_PROMPT: &str =
    "a serene anime girl with silver hair under cherry blossoms, soft morning light";
const EDIT_PROMPT: &str = "replace the background with a sunset beach scene";
const REF_PATH: &str = "data/test_input_image/d57ca833eb70be8ae700cbdb16e0349c (Edited).png";
const PROBES_DIR: &str = "outputs/probes";

fn main() {
    let args: Vec<String> = std::env::args().collect();
    let config_path = args.get(1).map(String::as_str).unwrap_or("config.toml");
    let config = Config::load(Path::new(config_path)).expect("load config.toml");
    let hooks = JobHooks::stdout();
    let cancel = CancelToken::new();
    std::fs::create_dir_all(PROBES_DIR).expect("create probes dir");

    vram_line(&hooks, "probe start");

    println!("############ ARM t2i (no refs, {WIDTH}x{HEIGHT}, {STEPS} steps, seed {SEED})");
    run_t2i_arm(&config, &hooks, &cancel);

    hooks.emit(JobEvent::Log(
        "[Probe] arm t2i done; freeing device before the edit arm".to_string(),
    ));
    sync_device();
    vram_line(&hooks, "between arms");

    println!("############ ARM edit (1 ref, {WIDTH}x{HEIGHT}, {STEPS} steps, seed {SEED})");
    run_edit_arm(&config, &hooks, &cancel);
    sync_device();
    vram_line(&hooks, "probe end");
}

/// Best-effort device synchronize between phases (diag.rs pattern).
fn sync_device() {
    // Safety: `kokorin_hip_device_synchronize` takes no pointers and only
    // blocks on the active HIP device's work queue.
    unsafe {
        let _ = kokorin_backend::ffi::kokorin_hip_device_synchronize();
    }
}

fn vram_line(hooks: &JobHooks, label: &str) {
    if let Ok(info) = kokorin_backend::query_device_memory() {
        hooks.emit(JobEvent::Log(format!(
            "[VRAM] {label}: used {:.2} GiB / total {:.2} GiB (free {:.2} GiB)",
            info.used_gib(),
            info.total_gib(),
            info.free_gib()
        )));
    }
}

/// Arm t2i: the staged text-to-image route, mirroring `bench.rs::run_bench`
/// (fresh text-only embed, never cached) up to and including the denoise
/// loop, then dump + measure the final target latents.
fn run_t2i_arm(config: &Config, hooks: &JobHooks, cancel: &CancelToken) {
    let hip = config.runtime.backend == kokorin_config::Backend::Hip;
    let yield_every = config.runtime.yield_every.max(0) as u32;

    // Stage 1: fresh text-only embedding (full encoder load, bench style).
    let lm_path = PathBuf::from(&config.models.text_encoder.lm);
    let t_embed = std::time::Instant::now();
    let lm_file = GgufFile::open(&lm_path).expect("open lm gguf");
    let mut lm_model = Qwen3VlLmModel::from_gguf(&lm_file).expect("lm model");
    // The resident set is loaded EXPLICITLY (no lazy first-forward load).
    if hip {
        lm_model.ensure_resident(None).expect("lm resident load");
    }
    let tokenizer_info = GgufTokenizerInfo::from_gguf_meta(lm_file.meta()).ok();
    let vocab_size = lm_file
        .tensor("token_embd.weight")
        .map(|t| t.info.n_rows() as usize)
        .unwrap_or(32000);
    let token_ids = tokenize_prompt(tokenizer_info.as_ref(), T2I_PROMPT, 0, vocab_size)
        .expect("tokenize prompt");
    let mut embeds = if hip {
        lm_model
            .forward_gpu(&token_ids, None, None, None, true)
            .expect("lm forward gpu")
    } else {
        lm_model.forward(&token_ids, None).expect("lm forward")
    };
    if tokenizer_info
        .as_ref()
        .is_some_and(|info| info.vocab.len() >= 1000)
        && embeds.seq_len > SYSTEM_PROMPT_DROP_TOKENS
    {
        embeds
            .drop_tokens(SYSTEM_PROMPT_DROP_TOKENS)
            .expect("drop system tokens");
    }
    drop(lm_model);
    drop(lm_file);
    hooks.emit(JobEvent::Log(format!(
        "[Probe] t2i embed ready in {:.2}s ({} rows)",
        t_embed.elapsed().as_secs_f32(),
        embeds.embeds.len() / embeds.hidden_dim,
    )));

    // Stage 2: DiT + denoise loop (bench order).
    let dit_path = PathBuf::from(&config.models.dit.path);
    let hh = 2 * (HEIGHT as usize / 32);
    let ww = 2 * (WIDTH as usize / 32);
    let seq_len = hh * ww;
    let dit_file = GgufFile::open(&dit_path).expect("open dit gguf");
    let streamer = BlockStreamer::new(&dit_file).expect("dit streamer");
    let weights = streamer.load_weights().expect("dit weights");
    let dit_config = derive_dit_config(&dit_file, &streamer, &weights);
    let mut dit_model = DitModel::from_weights(weights, Vec::new(), dit_config).expect("dit model");
    dit_model.set_yield_every(yield_every);
    if hip {
        dit_model
            .load_blocks_gpu(&streamer, config.memory.dit_weight_residency)
            .expect("dit gpu block upload");
        vram_line(hooks, "after DiT block upload");
    }

    let context_dim = dit_model.config.context_dim;
    assert!(
        !embeds.embeds.is_empty() && embeds.embeds.len().is_multiple_of(context_dim),
        "encoder output has {} values, not a multiple of context_dim {context_dim}",
        embeds.embeds.len()
    );
    let vlm_len = embeds.embeds.len() / context_dim;
    let mut image_pad_mask = vec![false; vlm_len];
    image_pad_mask.extend(std::iter::repeat_n(true, seq_len / 4));

    let mut scheduler = FlowMatchEulerDiscreteScheduler::default();
    scheduler
        .set_timesteps(STEPS, seq_len)
        .expect("set timesteps");
    let channels = dit_model.config.in_channels;
    let mut latents = generate_normal_latents(seq_len * channels, SEED);
    let timesteps = scheduler.timesteps().to_vec();

    let mut denoise_loop = DenoiseLoop::new(DenoiseConfig {
        preview_every: 0,
        yield_every,
        sleep_on_yield: false,
        yield_sleep_ms: 10,
    });
    let t_denoise = std::time::Instant::now();
    denoise_loop
        .run(
            &scheduler,
            &mut latents,
            cancel,
            |step_idx, cur_latents| {
                hooks.emit(JobEvent::Step {
                    step: step_idx,
                    total: STEPS,
                });
                // Oracle-scaled timestep: the scheduler stores `sigma * 1000`,
                // the transformer receives `t / 1000`.
                let t = timesteps[step_idx] / 1000.0;
                let cond = DitConditioning {
                    txt_embeddings: &embeds.embeds,
                    txt_attention_mask: None,
                    image_pad_mask: &image_pad_mask,
                    img_shapes: &[(1usize, hh, ww)],
                    latents: cur_latents,
                };
                let v = if hip {
                    dit_model
                        .forward_gpu(&streamer, &cond, t)
                        .expect("dit forward gpu")
                } else {
                    dit_model
                        .forward_streaming(&streamer, &cond, t)
                        .expect("dit forward")
                };
                Ok(v)
            },
            |_, _| Ok(()),
        )
        .expect("t2i denoise loop");
    hooks.emit(JobEvent::Log(format!(
        "[Probe] t2i denoise done in {:.2}s",
        t_denoise.elapsed().as_secs_f32()
    )));

    // Free DiT before decode (phase exclusivity, bench pattern).
    drop(dit_model);
    drop(dit_file);
    sync_device();
    vram_line(hooks, "after freeing DiT");

    finish_arm("t2i", &latents, config, hooks);
}

/// Arm edit: the 1-reference edit route, mirroring `run_edit_job` +
/// `EditPipeline::generate_edit` (reference VAE latents prepended to the
/// target latents, one img_shapes block per image, lazy DiT load on the
/// first step) — the minimal call sequence needed to reach the final target
/// latents before the pipeline's internal decode.
fn run_edit_arm(config: &Config, hooks: &JobHooks, cancel: &CancelToken) {
    let hip = config.runtime.backend == kokorin_config::Backend::Hip;
    let yield_every = config.runtime.yield_every.max(0) as u32;
    let output_resolution = config.runtime.output_resolution as u32;

    // Reference image (media.rs white-composite + 1024 cap, sha over raw bytes).
    let ref_images = load_reference_images(&[PathBuf::from(REF_PATH)]).expect("load ref image");
    hooks.emit(JobEvent::Log(format!(
        "[Probe] 1 reference: {} ({}x{})",
        REF_PATH, ref_images[0].width, ref_images[0].height
    )));

    let dit_path = PathBuf::from(&config.models.dit.path);
    let vae_path = PathBuf::from(&config.models.vae.path);

    // Stage 1 (embed): the pipeline's own cache location for this output dir,
    // served/rebuilt exactly like `run_edit_job` does.
    let cache_path = Path::new(PROBES_DIR).join("embed_cache.bin");
    let mut disk_cache = if cache_path.exists() {
        match EmbedCache::load_from_file(&cache_path) {
            Ok(cache) => cache,
            Err(e) => {
                hooks.emit(JobEvent::Log(format!(
                    "[Probe] Warning: failed to load embed cache from {}: {e}; recomputing",
                    cache_path.display()
                )));
                EmbedCache::default()
            }
        }
    } else {
        EmbedCache::default()
    };
    disk_cache.set_max_entries(config.server.embed_cache_max_entries as usize);

    let ref_shas: Vec<&str> = ref_images.iter().map(|r| r.sha256.as_str()).collect();
    let pos_key = compute_cache_key(EDIT_PROMPT, output_resolution, &ref_shas, false);
    let pos_embeds = match disk_cache.get(&pos_key) {
        Some(hit) => {
            hooks.emit(JobEvent::Log(format!(
                "[Probe] Embedding served from cache: {pos_key}"
            )));
            hit.clone()
        }
        None => {
            hooks.emit(JobEvent::Log(format!(
                "[Probe] Encoding prompt and 1 reference image (key {pos_key})..."
            )));
            let t_stage1 = std::time::Instant::now();
            // Load tower + LM CONCURRENTLY first, then compute with the
            // resident models.
            let lm_file =
                GgufFile::open(Path::new(&config.models.text_encoder.lm)).expect("open lm gguf");
            let mmproj_file =
                GgufFile::open(Path::new(&config.models.text_encoder.mmproj)).expect("open mmproj");
            let job = kokorin_jobs::slots::EmbedLoadJob {
                backend: config.runtime.backend,
                vision_backend: config.runtime.vision_backend,
                yield_every,
            };
            let mut loaded = job
                .run(hooks, &lm_file, Some(&mmproj_file))
                .expect("embed load");
            let embeds = compute_multimodal_embed(
                &mut loaded.lm,
                &mut loaded.tower,
                EDIT_PROMPT,
                &ref_images,
                output_resolution * output_resolution,
                config.runtime.backend,
                hooks,
            )
            .expect("multimodal embed");
            let mut tower = loaded.tower.gpu.take();
            if let Some(t) = tower.as_mut() {
                t.drop_device().expect("drop tower");
            }
            loaded.lm.drop_device().expect("drop lm");
            hooks.emit(JobEvent::Log(format!(
                "[Probe] Text encoder execution completed in {:.2}s",
                t_stage1.elapsed().as_secs_f32()
            )));
            disk_cache.insert(pos_key.clone(), embeds.clone());
            disk_cache
                .save_to_file(&cache_path)
                .expect("save embed cache");
            embeds
        }
    };

    // Per-reference latent-token budget check (fail loud like the route).
    let vision_slots = pos_embeds.vision_tokens(0);
    let ref_latent_tokens: usize = ref_images
        .iter()
        .map(|r| {
            let aspect = f64::from(r.width) / f64::from(r.height);
            let (ref_w, ref_h) =
                calculate_dimensions(output_resolution * output_resolution, aspect);
            (ref_h as usize / 16) * (ref_w as usize / 16)
        })
        .sum();
    assert!(
        4 * vision_slots == ref_latent_tokens,
        "cached embedding holds {vision_slots} vision slots but the reference latents account \
         for {} tokens (4x the slots); delete the stale embed cache entry and re-run",
        ref_latent_tokens / 4
    );

    // Joint conditioning layout (route copy).
    let hh = 2 * (HEIGHT as usize / 32);
    let ww = 2 * (WIDTH as usize / 32);
    let seq_len = hh * ww;
    let mut joint_image_pad_mask = pos_embeds.image_pad_mask.clone();
    joint_image_pad_mask.extend(std::iter::repeat_n(true, seq_len / 4));
    let mut img_shapes: Vec<(usize, usize, usize)> = ref_images
        .iter()
        .map(|r| {
            let aspect = f64::from(r.width) / f64::from(r.height);
            let (ref_w, ref_h) =
                calculate_dimensions(output_resolution * output_resolution, aspect);
            (1usize, ref_h as usize / 16, ref_w as usize / 16)
        })
        .collect();
    img_shapes.push((1, hh, ww));

    // VAE pair: encode refs + decode target (both CPU fp32 like the pipeline).
    let vae_weights = VaeWeights::from_file(&vae_path).expect("vae weights");
    let vae_encoder = AutoencoderKLQwenImage21Encoder::from_weights(&vae_weights).expect("encoder");
    drop(vae_weights);

    // Reference latents (`prepare_ref_latents` copy): exact-size LANCZOS per
    // ref, VAE-encode, concatenate.
    let t_ref_encode = std::time::Instant::now();
    let target_area = output_resolution * output_resolution;
    let mut ref_latents = Vec::new();
    for (idx, ref_img) in ref_images.iter().enumerate() {
        let aspect_ratio = f64::from(ref_img.width) / f64::from(ref_img.height);
        let (ref_w, ref_h) = calculate_dimensions(target_area, aspect_ratio);
        let resized = resize_lanczos_rgb(
            &ref_img.pixels,
            ref_img.width as usize,
            ref_img.height as usize,
            ref_w as usize,
            ref_h as usize,
        )
        .expect("ref resize");
        let latents = vae_encoder
            .encode(&resized, ref_h, ref_w)
            .unwrap_or_else(|e| panic!("failed to encode ref_image {idx}: {e:?}"));
        ref_latents.extend_from_slice(&latents);
    }
    drop(vae_encoder);
    hooks.emit(JobEvent::Log(format!(
        "[Probe] reference VAE encode finished in {:.2}s ({} latent tokens)",
        t_ref_encode.elapsed().as_secs_f32(),
        ref_latents.len() / CH
    )));

    // Deterministic target noise + scheduler (target seq only, route copy).
    let mut scheduler = FlowMatchEulerDiscreteScheduler::default();
    scheduler
        .set_timesteps(STEPS, seq_len)
        .expect("set timesteps");
    let mut target_latents = generate_normal_latents(seq_len * CH, SEED);
    let timesteps = scheduler.timesteps().to_vec();

    // Lazy DiT load on the first step, released on the final step (route copy).
    let dit_weight_residency = config.memory.dit_weight_residency;
    let mut dit_file_slot: Option<GgufFile> = None;
    let mut dit_model_slot: Option<DitModel> = None;

    let mut denoise_loop = DenoiseLoop::new(DenoiseConfig {
        preview_every: 0,
        yield_every,
        sleep_on_yield: false,
        yield_sleep_ms: 10,
    });
    let t_denoise = std::time::Instant::now();
    denoise_loop
        .run(
            &scheduler,
            &mut target_latents,
            cancel,
            |step_idx, cur_target_latents| {
                // Joint packed latents: condition references first, target last.
                let mut latents = Vec::with_capacity(ref_latents.len() + cur_target_latents.len());
                latents.extend_from_slice(&ref_latents);
                latents.extend_from_slice(cur_target_latents);

                let cond = DitConditioning {
                    txt_embeddings: &pos_embeds.embeds,
                    txt_attention_mask: None,
                    image_pad_mask: &joint_image_pad_mask,
                    img_shapes: &img_shapes,
                    latents: &latents,
                };

                hooks.emit(JobEvent::Step {
                    step: step_idx,
                    total: STEPS,
                });
                let t = timesteps[step_idx] / 1000.0;

                if dit_model_slot.is_none() {
                    let t_load = std::time::Instant::now();
                    let dit_file = GgufFile::open(&dit_path).expect("open dit gguf");
                    let streamer = BlockStreamer::new(&dit_file).expect("dit streamer");
                    let weights = streamer.load_weights().expect("dit weights");
                    let dit_config = derive_dit_config(&dit_file, &streamer, &weights);
                    let mut dit_model =
                        DitModel::from_weights(weights, Vec::new(), dit_config).expect("dit model");
                    dit_model.set_yield_every(yield_every);
                    if hip {
                        dit_model
                            .load_blocks_gpu(&streamer, dit_weight_residency)
                            .expect("dit gpu block upload");
                        vram_line(hooks, "after DiT block upload");
                    }
                    hooks.emit(JobEvent::Log(format!(
                        "[Probe] DiT loaded in {:.2}s",
                        t_load.elapsed().as_secs_f32()
                    )));
                    dit_file_slot = Some(dit_file);
                    dit_model_slot = Some(dit_model);
                }

                let dit_file = dit_file_slot.as_ref().expect("dit file slot empty");
                let streamer = BlockStreamer::new(dit_file).expect("dit streamer");
                let dit_model = dit_model_slot.as_mut().expect("dit model slot empty");

                let v = if hip {
                    match dit_model.forward_gpu(&streamer, &cond, t) {
                        Ok(v) => v,
                        Err(e) => {
                            hooks.emit(JobEvent::Log(format!(
                                "[Probe] Warning: GPU forward failed at step {}/{}: {e:?}; \
                                 falling back to CPU streaming (slower)",
                                step_idx + 1,
                                STEPS
                            )));
                            dit_model.forward_streaming(&streamer, &cond, t)?
                        }
                    }
                } else {
                    dit_model.forward_streaming(&streamer, &cond, t)?
                };

                if step_idx + 1 == STEPS {
                    // Swap 2 contract: release the device footprint.
                    dit_model.drop_device().expect("drop dit device");
                }
                Ok(v)
            },
            |_, _| Ok(()),
        )
        .expect("edit denoise loop");
    hooks.emit(JobEvent::Log(format!(
        "[Probe] edit denoise done in {:.2}s",
        t_denoise.elapsed().as_secs_f32()
    )));

    drop(dit_model_slot);
    drop(dit_file_slot);
    sync_device();
    vram_line(hooks, "after freeing DiT + VAE");

    finish_arm("edit", &target_latents, config, hooks);
}

/// Dump the final packed target latents, measure the latent field per cell,
/// then decode ONCE on the CPU (fp32, banded like production) and print the
/// image-space fold.
fn finish_arm(tag: &str, packed: &[f32], config: &Config, hooks: &JobHooks) {
    let hh = 2 * (HEIGHT as usize / 32);
    let ww = 2 * (WIDTH as usize / 32);
    let seq = hh * ww;
    assert_eq!(packed.len(), seq * CH, "final latents shape [seq, {CH}]");

    let bin_path = format!("{PROBES_DIR}/{tag}_latents.bin");
    write_latents_bin(&bin_path, packed, seq, CH);

    analyze_latent_field(tag, packed, HEIGHT, WIDTH);

    // One CPU fp32 decode (banded exactly like production `decoder.decode`).
    let t_decode = std::time::Instant::now();
    let vae_path = Path::new(&config.models.vae.path);
    let weights = VaeWeights::from_file(vae_path).expect("vae weights");
    let decoder = AutoencoderKLQwenImage21Decoder::from_weights(&weights).expect("vae decoder");
    drop(weights);
    let band_rows = config.runtime.band_rows as usize;
    let decoded = decoder
        .decode(packed, HEIGHT, WIDTH, band_rows)
        .expect("cpu fp32 decode");
    drop(decoder);
    sync_device();
    hooks.emit(JobEvent::Log(format!(
        "[Probe] CPU fp32 decode ({band_rows}-row bands) finished in {:.2}s",
        t_decode.elapsed().as_secs_f32()
    )));

    let rgb = AutoencoderKLQwenImage21Decoder::to_rgb_interleaved(
        &decoded,
        3,
        HEIGHT as usize,
        WIDTH as usize,
    )
    .expect("to rgb interleaved");
    let png_path = format!("{PROBES_DIR}/latent_grid_{tag}.png");
    save_rgb_image(Path::new(&png_path), &rgb, WIDTH, HEIGHT).expect("save png");
    hooks.emit(JobEvent::Log(format!("[Probe] wrote {png_path}")));

    analyze_image_fold(tag, &decoded, WIDTH as usize, HEIGHT as usize);
}

fn write_latents_bin(path: &str, packed: &[f32], seq: usize, ch: usize) {
    let mut buf = Vec::with_capacity(8 + packed.len() * 4);
    buf.extend_from_slice(b"KLG1");
    buf.extend_from_slice(&(seq as u32).to_le_bytes());
    buf.extend_from_slice(&(ch as u32).to_le_bytes());
    for v in packed {
        buf.extend_from_slice(&v.to_le_bytes());
    }
    std::fs::write(path, buf).expect("write latents bin");
    eprintln!("wrote {path} (KLG1, seq={seq}, ch={ch})");
}

/// Per-channel per-cell (pitch 1 latent px = 16 image px) statistics of the
/// final latent field: high-pass cell residual against the 4 clamped spatial
/// neighbors, rms/max/fat-tail, and checkerboard-phase means.
fn analyze_latent_field(tag: &str, packed: &[f32], height: u32, width: u32) {
    let unpacked = unpack_latents(packed, 1, CH, height, width).expect("unpack latents");
    let hh = 2 * (height as usize / 32);
    let ww = 2 * (width as usize / 32);
    let seq = hh * ww;

    println!(
        "{tag} latent field {hh}x{ww} x {CH} ch (1 cell = 16 image px); residual r = z - avg(4 clamped neighbors)"
    );
    println!(
        "{tag} columns: c, mean(z), std(z), rms(r), max|r|, rms(r)/std(z) [sigma units], \
         rms(r)/latents_std[c], frac|r|>3sig, mean r (x+y)%2=0, mean r (x+y)%2=1"
    );

    let mut rms_over_std = vec![0.0f64; CH];
    let mut rms_raw = vec![0.0f64; CH];
    let mut rms_over_prior = vec![0.0f64; CH];
    let mut max_r_all = 0.0f64;
    let mut frac_sum = 0.0f64;
    let mut even_sum = 0.0f64;
    let mut odd_sum = 0.0f64;

    for c in 0..CH {
        let plane = &unpacked[c * seq..(c + 1) * seq];
        let n = seq as f64;
        let mean: f64 = plane.iter().map(|&v| f64::from(v)).sum::<f64>() / n;
        let var: f64 = plane
            .iter()
            .map(|&v| (f64::from(v) - mean) * (f64::from(v) - mean))
            .sum::<f64>()
            / n;
        let std = var.sqrt();

        let at = |y: usize, x: usize| f64::from(plane[y * ww + x]);
        let mut residuals = Vec::with_capacity(seq);
        for y in 0..hh {
            for x in 0..ww {
                let ym = y.saturating_sub(1);
                let yp = (y + 1).min(hh - 1);
                let xm = x.saturating_sub(1);
                let xp = (x + 1).min(ww - 1);
                let neigh = 0.25 * (at(ym, x) + at(yp, x) + at(y, xm) + at(y, xp));
                residuals.push(at(y, x) - neigh);
            }
        }
        let sq: f64 = residuals.iter().map(|r| r * r).sum();
        let rms = (sq / n).sqrt();
        let max_r = residuals.iter().fold(0.0f64, |m, r| m.max(r.abs()));
        let frac = if rms > 0.0 {
            residuals.iter().filter(|r| r.abs() > 3.0 * rms).count() as f64 / n
        } else {
            0.0
        };
        let mut even = 0.0f64;
        let mut odd = 0.0f64;
        let mut n_even = 0u64;
        let mut n_odd = 0u64;
        for y in 0..hh {
            for x in 0..ww {
                let r = residuals[y * ww + x];
                if (x + y) % 2 == 0 {
                    even += r;
                    n_even += 1;
                } else {
                    odd += r;
                    n_odd += 1;
                }
            }
        }
        let mean_even = even / n_even as f64;
        let mean_odd = odd / n_odd as f64;

        rms_over_std[c] = if std > 0.0 { rms / std } else { 0.0 };
        rms_raw[c] = rms;
        rms_over_prior[c] = rms / f64::from(QWEN_IMAGE_21_LATENTS_STD[c]);
        max_r_all = max_r_all.max(max_r);
        frac_sum += frac;
        even_sum += mean_even;
        odd_sum += mean_odd;

        println!(
            "{tag} c={c:02} mean={mean:+.4} std={std:.4} rms_r={rms:.5} max_r={max_r:.5} \
             rms/std={:.5} rms/prior={:.5} frac3s={frac:.4} r_even={mean_even:+.5} r_odd={mean_odd:+.5}",
            rms_over_std[c], rms_over_prior[c],
        );
    }

    let mean_sigma = rms_over_std.iter().sum::<f64>() / CH as f64;
    let mean_raw = rms_raw.iter().sum::<f64>() / CH as f64;
    let mean_prior = rms_over_prior.iter().sum::<f64>() / CH as f64;
    println!(
        "{tag} AGGREGATE over {CH} ch: mean rms(r) = {mean_raw:.5} latent units = \
         {mean_sigma:.5} sigma (per-channel measured std) = {mean_prior:.5} prior-sigma; \
         mean frac|r|>3sig = {:.4}; max|r| any channel = {max_r_all:.5}",
        frac_sum / CH as f64,
    );
    println!(
        "{tag} checkerboard phase means: r_even = {:+.5}, r_odd = {:+.5}, contrast (even-odd) = {:+.5} \
         (per-cell structure shows as coherent opposite signs)",
        even_sum / CH as f64,
        odd_sum / CH as f64,
        (even_sum - odd_sum) / CH as f64,
    );

    let mut order: Vec<usize> = (0..CH).collect();
    order.sort_by(|&a, &b| rms_over_std[b].total_cmp(&rms_over_std[a]));
    let worst: Vec<String> = order
        .iter()
        .take(8)
        .map(|&c| {
            format!(
                "c={c:02} rms/std={:.5} (rms {:.5})",
                rms_over_std[c], rms_raw[c]
            )
        })
        .collect();
    println!(
        "{tag} worst 8 channels by rms(r)/std(z): {}",
        worst.join(" | ")
    );
}

/// vae_probe's image fold: high-pass residual vs a 16x16 box blur on the
/// interior (trim 48 px = 3 latent cells, phase-aligned), folded at pitch 16.
fn analyze_image_fold(tag: &str, img: &[f32], w: usize, h: usize) {
    let pitch = 16usize;
    let trim = 48usize;
    let hw = w * h;
    for (ci, name) in ["R", "G", "B"].iter().enumerate() {
        let src = &img[ci * hw..(ci + 1) * hw];
        // clamp to [-1,1] & scale to /255 for reporting parity with PNG analysis
        let px: Vec<f32> = src
            .iter()
            .map(|&v| (v.clamp(-1.0, 1.0) * 0.5 + 0.5) * 255.0)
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
                let r = f64::from(px[y * w + x] - blur[y * w + x]);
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
        let mut interior_mean = 0.0f64;
        for y in trim..h - trim {
            for x in trim..w - trim {
                interior_mean += f64::from(px[y * w + x]);
            }
        }
        interior_mean /= n as f64;
        println!(
            "{tag} img ch={name} interior_mean={interior_mean:+.3}/255 residual_rms={:.3}/255 \
             fold16_p2p={:.4}/255",
            (sq / n as f64).sqrt(),
            fmax - fmin
        );
    }
    // print the R-channel 16x16 folded phase map (x1000)
    let src = &img[0..hw];
    let px: Vec<f32> = src
        .iter()
        .map(|&v| (v.clamp(-1.0, 1.0) * 0.5 + 0.5) * 255.0)
        .collect();
    let blur = box_blur(&px, w, h, pitch);
    let mut sum = [[0.0f64; 64]; 64];
    let mut cnt = [[0u64; 64]; 64];
    for y in trim..h - trim {
        for x in trim..w - trim {
            sum[y % pitch][x % pitch] += f64::from(px[y * w + x] - blur[y * w + x]);
            cnt[y % pitch][x % pitch] += 1;
        }
    }
    println!("{tag} img R folded 16x16 phase map (x1000/255), rows=y%16 cols=x%16:");
    for py in 0..pitch {
        let row: Vec<String> = (0..pitch)
            .map(|pxs| format!("{:+05.1}", sum[py][pxs] / cnt[py][pxs] as f64 * 1000.0))
            .collect();
        println!("{py:02} {}", row.join(" "));
    }
}

/// Copy of `dit_setup::derive_dit_config` (it is `pub(crate)`, unreachable
/// from an example): derive the DiT architecture from the GGUF weights.
fn derive_dit_config(
    file: &GgufFile,
    streamer: &BlockStreamer<'_>,
    weights: &DitWeights,
) -> DitConfig {
    let mut dit_config = DitConfig::qwen21_image();
    if streamer.block_count() > 0 {
        dit_config.num_blocks = streamer.block_count();
    }

    let context_dim = weights.txt_norm.len();
    assert!(
        context_dim > 0 && weights.txt_in_in.len().is_multiple_of(context_dim),
        "txt_in.in_layer has {} values, not a multiple of context_dim {context_dim}",
        weights.txt_in_in.len()
    );
    let hidden_dim = weights.txt_in_in.len() / context_dim;

    let head_dim = [
        "transformer_blocks.0.attn.norm_q.weight",
        "blk.0.q_norm.weight",
    ]
    .iter()
    .find_map(|name| file.tensor(name).ok().map(|t| t.n_elements() as usize))
    .filter(|dim| *dim > 0)
    .expect("DiT GGUF has no per-head QK norm tensor to derive head_dim from");
    assert!(
        hidden_dim.is_multiple_of(head_dim),
        "hidden_dim {hidden_dim} is not a multiple of head_dim {head_dim}"
    );

    dit_config.hidden_dim = hidden_dim;
    dit_config.head_dim = head_dim;
    dit_config.num_heads = hidden_dim / head_dim;
    dit_config.context_dim = context_dim;
    if hidden_dim > 0 && weights.img_in.len().is_multiple_of(hidden_dim) {
        dit_config.in_channels = weights.img_in.len() / hidden_dim;
    }
    if hidden_dim > 0 && weights.proj_out.len().is_multiple_of(hidden_dim) {
        dit_config.out_channels = weights.proj_out.len() / hidden_dim;
    }
    dit_config
}

fn box_blur(src: &[f32], w: usize, h: usize, k: usize) -> Vec<f32> {
    let mut sat = vec![0.0f64; (w + 1) * (h + 1)];
    for y in 0..h {
        let mut row_acc = 0.0f64;
        for x in 0..w {
            row_acc += f64::from(src[y * w + x]);
            sat[(y + 1) * (w + 1) + x + 1] = sat[y * (w + 1) + x + 1] + row_acc;
        }
    }
    let half = (k / 2) as i64;
    let mut out = vec![0.0f32; w * h];
    for y in 0..h {
        for x in 0..w {
            let y0 = (y as i64 - half).max(0) as usize;
            let y1 = ((y as i64 + half).min(h as i64 - 1)) as usize;
            let x0 = (x as i64 - half).max(0) as usize;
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
