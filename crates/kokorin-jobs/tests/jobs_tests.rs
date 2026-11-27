//! Execution-core tests for the shared job library (the CLI keeps only
//! arg-mapping tests).

use std::collections::HashSet;
use std::fs;
use std::path::{Path, PathBuf};
use std::sync::{Arc, Mutex};

use kokorin_config::Config;
use kokorin_encoder::EncoderOutput;
use kokorin_gguf::testutil::{create_dummy_dit_gguf, create_dummy_encoder_gguf};
use kokorin_jobs::{
    load_reference_images, run_denoise_job, run_edit_job, run_embed_job, run_generation_job,
    save_rgb_image, select_embed_key, tokenize_prompt, DenoiseJobParams, EditJobParams,
    EmbedJobParams, GenerationJobParams, JobError, JobEvent, JobHooks, JobPhase,
};
use kokorin_pipeline::cache::compute_cache_key;
use kokorin_store::Store;
use serde_json::json;
use tempfile::tempdir;

/// Opens a fresh store under `<dir>/data` for one test.
fn test_store(dir: &Path) -> Arc<Store> {
    Arc::new(Store::open(dir.join("data")).expect("open test store"))
}

/// Builds a fully connected dummy VAE safetensors binary for testing.
#[allow(clippy::vec_init_then_push)]
fn create_dummy_vae_safetensors() -> Vec<u8> {
    let mut header = serde_json::Map::new();
    header.insert("__metadata__".to_owned(), json!({"format": "pt"}));

    let mut entries: Vec<(&str, Vec<usize>)> = Vec::new();

    // post_quant_conv: 64 -> 64
    entries.push(("post_quant_conv.weight", vec![64, 64, 1, 1]));
    entries.push(("post_quant_conv.bias", vec![64]));

    // conv_in: 64 -> 8
    entries.push(("decoder.conv_in.weight", vec![8, 64, 3, 3]));
    entries.push(("decoder.conv_in.bias", vec![8]));

    // mid_block
    entries.push(("decoder.mid_block.resnets.0.norm1.gamma", vec![8]));
    entries.push(("decoder.mid_block.resnets.0.conv1.weight", vec![8, 8, 3, 3]));
    entries.push(("decoder.mid_block.resnets.0.conv1.bias", vec![8]));
    entries.push(("decoder.mid_block.resnets.0.norm2.gamma", vec![8]));
    entries.push(("decoder.mid_block.resnets.0.conv2.weight", vec![8, 8, 3, 3]));
    entries.push(("decoder.mid_block.resnets.0.conv2.bias", vec![8]));

    entries.push(("decoder.mid_block.attentions.0.norm.gamma", vec![8]));
    entries.push((
        "decoder.mid_block.attentions.0.to_qkv.weight",
        vec![24, 8, 1, 1],
    ));
    entries.push(("decoder.mid_block.attentions.0.to_qkv.bias", vec![24]));
    entries.push((
        "decoder.mid_block.attentions.0.proj.weight",
        vec![8, 8, 1, 1],
    ));
    entries.push(("decoder.mid_block.attentions.0.proj.bias", vec![8]));

    entries.push(("decoder.mid_block.resnets.1.norm1.gamma", vec![8]));
    entries.push(("decoder.mid_block.resnets.1.conv1.weight", vec![8, 8, 3, 3]));
    entries.push(("decoder.mid_block.resnets.1.conv1.bias", vec![8]));
    entries.push(("decoder.mid_block.resnets.1.norm2.gamma", vec![8]));
    entries.push(("decoder.mid_block.resnets.1.conv2.weight", vec![8, 8, 3, 3]));
    entries.push(("decoder.mid_block.resnets.1.conv2.bias", vec![8]));

    // 5 up_blocks: 16x spatial expansion
    for b in 0..5 {
        let (in_c, out_c) = match b {
            0 => (8, 8),
            1 => (8, 8),
            2 => (8, 4),
            3 => (4, 4),
            _ => (4, 4),
        };

        let p0 = format!("decoder.up_blocks.{b}.resnets.0");
        entries.push((
            Box::leak(format!("{p0}.norm1.gamma").into_boxed_str()),
            vec![in_c],
        ));
        entries.push((
            Box::leak(format!("{p0}.conv1.weight").into_boxed_str()),
            vec![out_c, in_c, 3, 3],
        ));
        entries.push((
            Box::leak(format!("{p0}.conv1.bias").into_boxed_str()),
            vec![out_c],
        ));
        entries.push((
            Box::leak(format!("{p0}.norm2.gamma").into_boxed_str()),
            vec![out_c],
        ));
        entries.push((
            Box::leak(format!("{p0}.conv2.weight").into_boxed_str()),
            vec![out_c, out_c, 3, 3],
        ));
        entries.push((
            Box::leak(format!("{p0}.conv2.bias").into_boxed_str()),
            vec![out_c],
        ));
        if in_c != out_c || b >= 2 {
            entries.push((
                Box::leak(format!("{p0}.conv_shortcut.weight").into_boxed_str()),
                vec![out_c, in_c, 1, 1],
            ));
            entries.push((
                Box::leak(format!("{p0}.conv_shortcut.bias").into_boxed_str()),
                vec![out_c],
            ));
        }

        for r in 1..=2 {
            let pr = format!("decoder.up_blocks.{b}.resnets.{r}");
            entries.push((
                Box::leak(format!("{pr}.norm1.gamma").into_boxed_str()),
                vec![out_c],
            ));
            entries.push((
                Box::leak(format!("{pr}.conv1.weight").into_boxed_str()),
                vec![out_c, out_c, 3, 3],
            ));
            entries.push((
                Box::leak(format!("{pr}.conv1.bias").into_boxed_str()),
                vec![out_c],
            ));
            entries.push((
                Box::leak(format!("{pr}.norm2.gamma").into_boxed_str()),
                vec![out_c],
            ));
            entries.push((
                Box::leak(format!("{pr}.conv2.weight").into_boxed_str()),
                vec![out_c, out_c, 3, 3],
            ));
            entries.push((
                Box::leak(format!("{pr}.conv2.bias").into_boxed_str()),
                vec![out_c],
            ));
        }

        if b < 4 {
            let pu = format!("decoder.up_blocks.{b}.upsampler");
            entries.push((
                Box::leak(format!("{pu}.resample.1.weight").into_boxed_str()),
                vec![out_c, out_c, 3, 3],
            ));
            entries.push((
                Box::leak(format!("{pu}.resample.1.bias").into_boxed_str()),
                vec![out_c],
            ));
            entries.push((
                Box::leak(format!("{pu}.time_conv.weight").into_boxed_str()),
                vec![out_c * 2, out_c, 1, 1],
            ));
            entries.push((
                Box::leak(format!("{pu}.time_conv.bias").into_boxed_str()),
                vec![out_c * 2],
            ));
        }
    }

    entries.push(("decoder.norm_out.gamma", vec![4]));
    entries.push(("decoder.conv_out.weight", vec![3, 4, 3, 3]));
    entries.push(("decoder.conv_out.bias", vec![3]));

    // 3. Encoder tensors (the edit route VAE-encodes the reference images)
    entries.push(("quant_conv.weight", vec![128, 128, 1, 1]));
    entries.push(("quant_conv.bias", vec![128]));
    entries.push(("encoder.conv_in.weight", vec![8, 3, 3, 3]));
    entries.push(("encoder.conv_in.bias", vec![8]));

    for r in 0..2 {
        let pr = format!("encoder.mid_block.resnets.{r}");
        entries.push((
            Box::leak(format!("{pr}.norm1.gamma").into_boxed_str()),
            vec![8],
        ));
        entries.push((
            Box::leak(format!("{pr}.conv1.weight").into_boxed_str()),
            vec![8, 8, 3, 3],
        ));
        entries.push((
            Box::leak(format!("{pr}.conv1.bias").into_boxed_str()),
            vec![8],
        ));
        entries.push((
            Box::leak(format!("{pr}.norm2.gamma").into_boxed_str()),
            vec![8],
        ));
        entries.push((
            Box::leak(format!("{pr}.conv2.weight").into_boxed_str()),
            vec![8, 8, 3, 3],
        ));
        entries.push((
            Box::leak(format!("{pr}.conv2.bias").into_boxed_str()),
            vec![8],
        ));
    }
    entries.push(("encoder.mid_block.attentions.0.norm.gamma", vec![8]));
    entries.push((
        "encoder.mid_block.attentions.0.to_qkv.weight",
        vec![24, 8, 1, 1],
    ));
    entries.push(("encoder.mid_block.attentions.0.to_qkv.bias", vec![24]));
    entries.push((
        "encoder.mid_block.attentions.0.proj.weight",
        vec![8, 8, 1, 1],
    ));
    entries.push(("encoder.mid_block.attentions.0.proj.bias", vec![8]));

    for b in 0..5 {
        let (in_c, out_c) = (8, 8);
        for r in 0..2 {
            let pr = format!("encoder.down_blocks.{b}.resnets.{r}");
            entries.push((
                Box::leak(format!("{pr}.norm1.gamma").into_boxed_str()),
                vec![in_c],
            ));
            entries.push((
                Box::leak(format!("{pr}.conv1.weight").into_boxed_str()),
                vec![out_c, in_c, 3, 3],
            ));
            entries.push((
                Box::leak(format!("{pr}.conv1.bias").into_boxed_str()),
                vec![out_c],
            ));
            entries.push((
                Box::leak(format!("{pr}.norm2.gamma").into_boxed_str()),
                vec![in_c],
            ));
            entries.push((
                Box::leak(format!("{pr}.conv2.weight").into_boxed_str()),
                vec![out_c, out_c, 3, 3],
            ));
            entries.push((
                Box::leak(format!("{pr}.conv2.bias").into_boxed_str()),
                vec![out_c],
            ));
        }

        if b < 4 {
            let pd = format!("encoder.down_blocks.{b}.downsampler");
            entries.push((
                Box::leak(format!("{pd}.resample.1.weight").into_boxed_str()),
                vec![out_c, out_c, 3, 3],
            ));
            entries.push((
                Box::leak(format!("{pd}.resample.1.bias").into_boxed_str()),
                vec![out_c],
            ));
            entries.push((
                Box::leak(format!("{pd}.time_conv.weight").into_boxed_str()),
                vec![out_c, out_c, 1, 1],
            ));
            entries.push((
                Box::leak(format!("{pd}.time_conv.bias").into_boxed_str()),
                vec![out_c],
            ));
        }
    }
    entries.push(("encoder.norm_out.gamma", vec![8]));
    entries.push(("encoder.conv_out.weight", vec![128, 8, 3, 3]));
    entries.push(("encoder.conv_out.bias", vec![128]));

    let name_set: HashSet<&str> = entries.iter().map(|(n, _)| *n).collect();
    for &key in kokorin_vae::VAE_KEYS_238 {
        if !name_set.contains(key) {
            entries.push((key, vec![2]));
        }
    }

    let mut payload = Vec::new();
    for (name, shape) in entries {
        let n: usize = shape.iter().product();
        let start = payload.len();
        for _ in 0..n {
            payload.extend_from_slice(&0x3C23u16.to_le_bytes());
        }
        let end = payload.len();
        header.insert(
            name.to_string(),
            json!({
                "dtype": "BF16",
                "shape": shape,
                "data_offsets": [start, end]
            }),
        );
    }

    let header_bytes = serde_json::to_string(&header)
        .expect("serialize safetensors header")
        .into_bytes();
    let mut out = Vec::with_capacity(8 + header_bytes.len() + payload.len());
    out.extend_from_slice(&(header_bytes.len() as u64).to_le_bytes());
    out.extend_from_slice(&header_bytes);
    out.extend_from_slice(&payload);
    out
}

fn create_dummy_mmproj_file(hidden_dim: usize) -> Vec<u8> {
    let h = hidden_dim as u64;
    let mut builder = kokorin_gguf::testutil::GgufBuilder::new()
        .kv_str("general.architecture", "clip")
        .kv_u32("clip.vision.block_count", 0)
        .kv_u32("clip.vision.embedding_length", hidden_dim as u32)
        .kv_u32("clip.vision.patch_size", 16);

    let pe_len = (h * 3 * 16 * 16 * 2) as usize;
    let pe_bias_len = (h * 2) as usize;
    builder = builder
        .tensor(
            "v.patch_embed.weight",
            &[16, 16, 3, h],
            30,
            vec![0u8; pe_len],
        )
        .tensor("v.patch_embed.bias", &[h], 30, vec![0u8; pe_bias_len]);

    let m_norm_len = (4 * h * 2) as usize;
    let m_fc1_len = (4 * h * h * 2) as usize;
    let m_fc1_bias_len = (h * 2) as usize;
    let m_fc2_len = (h * h * 2) as usize;
    let m_fc2_bias_len = (h * 2) as usize;

    builder = builder
        .tensor("v.merger.norm.weight", &[4 * h], 30, vec![0u8; m_norm_len])
        .tensor("v.merger.norm.bias", &[4 * h], 30, vec![0u8; m_norm_len])
        .tensor(
            "v.merger.linear_fc1.weight",
            &[4 * h, h],
            30,
            vec![0u8; m_fc1_len],
        )
        .tensor(
            "v.merger.linear_fc1.bias",
            &[h],
            30,
            vec![0u8; m_fc1_bias_len],
        )
        .tensor(
            "v.merger.linear_fc2.weight",
            &[h, h],
            30,
            vec![0u8; m_fc2_len],
        )
        .tensor(
            "v.merger.linear_fc2.bias",
            &[h],
            30,
            vec![0u8; m_fc2_bias_len],
        );

    for idx in 0..3 {
        builder = builder
            .tensor(
                &format!("v.deepstack.{idx}.norm.weight"),
                &[4 * h],
                30,
                vec![0u8; m_norm_len],
            )
            .tensor(
                &format!("v.deepstack.{idx}.norm.bias"),
                &[4 * h],
                30,
                vec![0u8; m_norm_len],
            )
            .tensor(
                &format!("v.deepstack.{idx}.linear_fc1.weight"),
                &[4 * h, h],
                30,
                vec![0u8; m_fc1_len],
            )
            .tensor(
                &format!("v.deepstack.{idx}.linear_fc1.bias"),
                &[h],
                30,
                vec![0u8; m_fc1_bias_len],
            )
            .tensor(
                &format!("v.deepstack.{idx}.linear_fc2.weight"),
                &[h, h],
                30,
                vec![0u8; m_fc2_len],
            )
            .tensor(
                &format!("v.deepstack.{idx}.linear_fc2.bias"),
                &[h],
                30,
                vec![0u8; m_fc2_bias_len],
            );
    }

    builder.build()
}

/// Helper to create synthetic model files and configuration for CPU job tests.
fn setup_synthetic_test_env(dir: &Path) -> (Config, PathBuf, PathBuf) {
    setup_synthetic_test_env_with_resolution(dir, 1024)
}

/// Same environment with an explicit `runtime.output_resolution` (the
/// ref-resize knob); lower resolutions keep multi-ref vision-tower passes fast.
fn setup_synthetic_test_env_with_resolution(
    dir: &Path,
    output_resolution: u32,
) -> (Config, PathBuf, PathBuf) {
    let dit_path = dir.join("dit.gguf");
    // Reference-architecture dummy: `DitConfig::qwen21_image()` fixes the RoPE
    // axes at `[16, 56, 56]`, so the head dim must stay 128 (hidden 128, 1 head).
    let dit_bytes = create_dummy_dit_gguf(1, 128, 1, 256, 64);
    fs::write(&dit_path, dit_bytes).expect("write dummy dit");

    let vae_path = dir.join("vae.safetensors");
    let vae_bytes = create_dummy_vae_safetensors();
    fs::write(&vae_path, vae_bytes).expect("write dummy vae");

    let lm_path = dir.join("lm.gguf");
    let lm_bytes =
        create_dummy_encoder_gguf(kokorin_encoder::IMAGE_PAD_TOKEN_ID as usize + 1, 128, 1);
    fs::write(&lm_path, lm_bytes).expect("write dummy lm");

    let mmproj_path = dir.join("mmproj.gguf");
    let mmproj_bytes = create_dummy_mmproj_file(128);
    fs::write(&mmproj_path, mmproj_bytes).expect("write dummy mmproj");

    let ref_path = dir.join("ref.png");
    let dummy_rgb = vec![128u8; 32 * 32 * 3];
    save_rgb_image(&ref_path, &dummy_rgb, 32, 32).expect("save dummy ref image");

    let config_toml = format!(
        r#"
[models.dit]
path = "{}"

[models.text_encoder]
lm = "{}"
mmproj = "{}"

[models.vae]
path = "{}"

[runtime]
height = 256
width = 256
steps = 2
seed = 42
preview_every = 1
output_resolution = {}
"#,
        dit_path.display(),
        lm_path.display(),
        mmproj_path.display(),
        vae_path.display(),
        output_resolution
    );

    let config_path = dir.join("config.toml");
    fs::write(&config_path, &config_toml).expect("write config.toml");
    let config = Config::load(&config_path).expect("parse and validate config");

    (config, config_path, ref_path)
}

/// Hook pair that records every `JobEvent` for assertions.
fn capture_hooks() -> (JobHooks, Arc<Mutex<Vec<JobEvent>>>) {
    let events: Arc<Mutex<Vec<JobEvent>>> = Arc::new(Mutex::new(Vec::new()));
    let sink = events.clone();
    let hooks = JobHooks::new(Arc::new(move |event| {
        sink.lock().expect("event sink lock").push(event.clone());
    }));
    (hooks, events)
}

fn logged_lines(events: &[JobEvent]) -> Vec<String> {
    events
        .iter()
        .filter_map(|event| match event {
            JobEvent::Log(line) => Some(line.clone()),
            _ => None,
        })
        .collect()
}

#[test]
fn test_image_and_cache_io() {
    let dir = tempdir().expect("tempdir");

    // 1. Test image save and load
    let img_path = dir.path().join("test_img.png");
    let width = 64;
    let height = 32;
    let mut raw_pixels = Vec::with_capacity((width * height * 3) as usize);
    for y in 0..height {
        for x in 0..width {
            raw_pixels.push((x % 256) as u8);
            raw_pixels.push((y % 256) as u8);
            raw_pixels.push(100u8);
        }
    }

    save_rgb_image(&img_path, &raw_pixels, width, height).expect("save rgb image");
    assert!(img_path.exists());

    let refs =
        load_reference_images(std::slice::from_ref(&img_path)).expect("load reference images");
    assert_eq!(refs.len(), 1);
    assert_eq!(refs[0].width, width);
    assert_eq!(refs[0].height, height);
    assert!(!refs[0].sha256.is_empty());

    // 2. Test store-backed embed cache round trip
    let store = test_store(dir.path());
    let output = EncoderOutput::new(vec![0.5f32; 64], vec![true], vec![false], 1, 1, 64)
        .expect("create EncoderOutput");

    let payload = serde_json::to_vec(&output).expect("serialize embed entry");
    store
        .embed_put("test_key", &payload)
        .expect("store embed entry");
    assert!(store.embed_contains("test_key").expect("contains"));
    let loaded = store.embed_get("test_key").expect("get").expect("present");
    let peeked: EncoderOutput = serde_json::from_slice(&loaded).expect("deserialize entry");
    assert_eq!(peeked.embeds, output.embeds);
}

#[test]
fn test_embed_and_denoise_jobs_end_to_end() {
    let dir = tempdir().expect("tempdir");
    let (config, _config_path, ref_path) = setup_synthetic_test_env(dir.path());
    let (hooks, events) = capture_hooks();
    let store = test_store(dir.path());

    let output_img = dir.path().join("output.png");

    // Stage 1: Embed
    let embed_params = EmbedJobParams {
        prompt: "A beautiful anime character".to_string(),
        negative_prompt: None,
        refs: vec![ref_path],
        store: Arc::clone(&store),
    };

    let key = run_embed_job(&embed_params, &config, &hooks).expect("run_embed_job should succeed");

    assert!(
        store.embed_contains(&key).expect("contains"),
        "Embed must store the key it returned"
    );

    // Stage 2: Denoise
    let denoise_params = DenoiseJobParams {
        store: Arc::clone(&store),
        cache_key: Some(key),
        negative_cache_key: None,
        negative_prompt: None,
        true_cfg_scale: None,
        prompt: None,
        steps: 2,
        seed: Some(42),
        height: 256,
        width: 256,
        output: Some(output_img.clone()),
        preview_every: None,
        yield_every: None,
    };

    run_denoise_job(&denoise_params, &config, &hooks).expect("run_denoise_job should succeed");
    assert!(output_img.exists(), "Output image must exist after denoise");

    let opened = image::open(&output_img).expect("open generated output image");
    assert_eq!(opened.width(), 256);
    assert_eq!(opened.height(), 256);

    // Preview bytes landed in the content-addressed store.
    let previews: Vec<String> = events
        .lock()
        .expect("event sink lock")
        .iter()
        .filter_map(|event| match event {
            JobEvent::Preview { sha, .. } => Some(sha.clone()),
            _ => None,
        })
        .collect();
    assert!(!previews.is_empty(), "expected at least one preview event");
    for sha in &previews {
        assert!(store.file_exists(sha), "preview {sha} must be in the store");
    }
}

#[test]
fn test_generation_job_text_to_image_end_to_end() {
    let dir = tempdir().expect("tempdir");
    let (config, _config_path, _ref_path) = setup_synthetic_test_env(dir.path());
    let hooks = JobHooks::silent();

    let output_img = dir.path().join("all_output.png");

    let params = GenerationJobParams {
        prompt: "Scenic sunset over mountains".to_string(),
        negative_prompt: None,
        true_cfg_scale: None,
        refs: vec![],
        steps: 1,
        seed: Some(777),
        height: 256,
        width: 256,
        output: Some(output_img.clone()),
        preview_every: None,
        yield_every: None,
        store: test_store(dir.path()),
    };

    run_generation_job(&params, &config, &hooks).expect("run_generation_job should succeed");
    assert!(output_img.exists(), "Final output must exist after the job");

    let opened = image::open(&output_img).expect("open generated output image");
    assert_eq!(opened.width(), 256);
    assert_eq!(opened.height(), 256);
}

#[test]
fn test_generation_job_emits_structured_events() {
    let dir = tempdir().expect("tempdir");
    let (config, _config_path, _ref_path) = setup_synthetic_test_env(dir.path());
    let (hooks, events) = capture_hooks();
    let store = test_store(dir.path());

    let params = GenerationJobParams {
        prompt: "Scenic sunset over mountains".to_string(),
        negative_prompt: None,
        true_cfg_scale: None,
        refs: vec![],
        steps: 2,
        seed: Some(777),
        height: 256,
        width: 256,
        output: Some(dir.path().join("events_output.png")),
        preview_every: Some(1),
        yield_every: None,
        store: Arc::clone(&store),
    };

    run_generation_job(&params, &config, &hooks).expect("job must succeed");

    let events = events.lock().expect("event sink lock");

    // Phases appear in execution order: the staged route runs the embed job
    // (Embed .. Done) then the denoise job (Denoise, Decode, Save .. Done).
    let phases: Vec<JobPhase> = events
        .iter()
        .filter_map(|event| match event {
            JobEvent::Phase(phase) => Some(*phase),
            _ => None,
        })
        .collect();
    let expected = vec![
        JobPhase::Embed,
        JobPhase::Done,
        JobPhase::Denoise,
        JobPhase::Decode,
        JobPhase::Save,
        JobPhase::Done,
    ];
    assert_eq!(phases, expected, "phases: {phases:?}");

    // One Step event per denoise step, 0-based, with the full total.
    let steps: Vec<(usize, usize)> = events
        .iter()
        .filter_map(|event| match event {
            JobEvent::Step { step, total } => Some((*step, *total)),
            _ => None,
        })
        .collect();
    assert_eq!(steps, vec![(0, 2), (1, 2)]);

    // The fast preview produces a structured Preview event whose bytes live
    // in the content-addressed store...
    let previews: Vec<(usize, String)> = events
        .iter()
        .filter_map(|event| match event {
            JobEvent::Preview { step, sha } => Some((*step, sha.clone())),
            _ => None,
        })
        .collect();
    assert!(!previews.is_empty(), "expected at least one preview event");
    for (step, sha) in &previews {
        assert!(*step < 2, "preview step {step} out of range");
        assert!(store.file_exists(sha), "preview {sha} must be in the store");
    }

    // ...and the finished image travels as a structured Output event.
    let outputs: Vec<String> = events
        .iter()
        .filter_map(|event| match event {
            JobEvent::Output { sha } => Some(sha.clone()),
            _ => None,
        })
        .collect();
    assert_eq!(outputs.len(), 1, "exactly one output event");
    assert!(
        store.file_exists(&outputs[0]),
        "output must be in the store"
    );

    // ...and the human-readable lines still travel as Log events.
    let lines = logged_lines(&events);
    assert!(
        lines
            .iter()
            .any(|line| line.starts_with("[Denoise] Step 1/2 (timestep: ")),
        "step lines: {lines:?}"
    );
    assert!(
        lines
            .iter()
            .any(|line| line.starts_with("[Preview] Saved fast preview (<2ms): ")),
        "preview lines: {lines:?}"
    );
    assert!(
        lines
            .iter()
            .any(|line| line.starts_with("Embed cache key: ")),
        "embed-cache lines: {lines:?}"
    );
}

#[test]
fn test_corrupt_embed_entry_fails_loud() {
    let dir = tempdir().expect("tempdir");
    let (config, _config_path, _ref_path) = setup_synthetic_test_env(dir.path());
    let hooks = JobHooks::silent();
    let store = test_store(dir.path());

    // Garbage where an embed entry payload should be: stage 2 must fail loud
    // naming the unreadable entry, never silently denoise noise.
    let key = compute_cache_key("corrupt entry", 1024, &["none"], false);
    store
        .embed_put(&key, b"definitely not an embed entry")
        .expect("store garbage entry");

    let params = DenoiseJobParams {
        store: Arc::clone(&store),
        cache_key: Some(key.clone()),
        negative_cache_key: None,
        negative_prompt: None,
        true_cfg_scale: None,
        prompt: None,
        steps: 2,
        seed: Some(42),
        height: 256,
        width: 256,
        output: Some(dir.path().join("out.png")),
        preview_every: None,
        yield_every: None,
    };
    let err = run_denoise_job(&params, &config, &hooks).expect_err("corrupt entry must fail loud");
    assert!(err.to_string().contains("unreadable"), "{err}");
    assert!(!dir.path().join("out.png").exists());
}

#[test]
fn test_cancel_token_aborts_denoise_job() {
    let dir = tempdir().expect("tempdir");
    let (config, _config_path, _ref_path) = setup_synthetic_test_env(dir.path());

    let store = test_store(dir.path());
    let embed_params = EmbedJobParams {
        prompt: "cancel me".to_string(),
        negative_prompt: None,
        refs: vec![],
        store: Arc::clone(&store),
    };
    let key = run_embed_job(&embed_params, &config, &JobHooks::silent())
        .expect("run_embed_job should succeed");

    let hooks = JobHooks::silent();
    hooks.cancel.cancel();

    let denoise_params = DenoiseJobParams {
        store: Arc::clone(&store),
        cache_key: Some(key),
        negative_cache_key: None,
        negative_prompt: None,
        true_cfg_scale: None,
        prompt: None,
        steps: 2,
        seed: Some(42),
        height: 256,
        width: 256,
        output: Some(dir.path().join("cancelled.png")),
        preview_every: None,
        yield_every: None,
    };
    let err = run_denoise_job(&denoise_params, &config, &hooks)
        .expect_err("cancelled job must fail loud");
    assert!(
        matches!(
            err,
            JobError::Pipeline(kokorin_pipeline::PipelineError::Cancelled)
        ),
        "{err}"
    );
    assert!(!dir.path().join("cancelled.png").exists());
}

#[test]
fn test_job_error_handling() {
    let dir = tempdir().expect("tempdir");
    let (mut config, _config_path, _ref_path) = setup_synthetic_test_env(dir.path());
    let hooks = JobHooks::silent();

    // 1. Missing model file
    config.models.text_encoder.lm = "/non/existent/lm.gguf".to_string();
    let embed_params = EmbedJobParams {
        prompt: "Test prompt".to_string(),
        negative_prompt: None,
        refs: vec![],
        store: test_store(dir.path()),
    };

    let err =
        run_embed_job(&embed_params, &config, &hooks).expect_err("should fail with missing model");
    assert!(matches!(err, JobError::ModelNotFound { .. }));

    // 2. Empty store cache
    let empty_store = test_store(dir.path());
    let denoise_params = DenoiseJobParams {
        store: Arc::clone(&empty_store),
        cache_key: None,
        negative_cache_key: None,
        negative_prompt: None,
        true_cfg_scale: None,
        prompt: None,
        steps: 2,
        seed: Some(42),
        height: 256,
        width: 256,
        output: Some(dir.path().join("out.png")),
        preview_every: None,
        yield_every: None,
    };

    let err = run_denoise_job(&denoise_params, &config, &hooks)
        .expect_err("should fail with an empty embed cache");
    assert!(matches!(err, JobError::InvalidArgument(_)));

    // 3. Invalid resolution
    let invalid_res_params = DenoiseJobParams {
        store: Arc::clone(&empty_store),
        cache_key: None,
        negative_cache_key: None,
        negative_prompt: None,
        true_cfg_scale: None,
        prompt: None,
        steps: 2,
        seed: Some(42),
        height: 250, // not multiple of 32
        width: 256,
        output: Some(dir.path().join("out.png")),
        preview_every: None,
        yield_every: None,
    };

    let err = run_denoise_job(&invalid_res_params, &config, &hooks)
        .expect_err("should fail with invalid resolution");
    assert!(matches!(err, JobError::InvalidArgument(_)));

    // 4. Invalid steps
    let invalid_steps_params = DenoiseJobParams {
        store: Arc::clone(&empty_store),
        cache_key: None,
        negative_cache_key: None,
        negative_prompt: None,
        true_cfg_scale: None,
        prompt: None,
        steps: 0,
        seed: Some(42),
        height: 256,
        width: 256,
        output: Some(dir.path().join("out.png")),
        preview_every: None,
        yield_every: None,
    };

    let err = run_denoise_job(&invalid_steps_params, &config, &hooks)
        .expect_err("should fail with 0 steps");
    assert!(matches!(err, JobError::InvalidArgument(_)));

    // 5. A negative prompt at CFG 1.0 is accepted on the edit route and stays
    //    inert: the job succeeds and no negative embedding is cached. Fresh
    //    env (the shared config above has a broken LM path from case 1) at a
    //    low output_resolution to keep the vision-tower pass fast.
    let (edit_config, _edit_config_path, edit_ref) =
        setup_synthetic_test_env_with_resolution(dir.path(), 512);
    let edit_store = test_store(dir.path());
    let edit_params = EditJobParams {
        prompt: "no cfg".to_string(),
        negative_prompt: Some("blurry".to_string()),
        true_cfg_scale: None,
        refs: vec![edit_ref],
        steps: 1,
        seed: Some(42),
        height: 256,
        width: 256,
        output: Some(dir.path().join("out.png")),
        preview_every: None,
        yield_every: None,
        store: Arc::clone(&edit_store),
    };
    run_edit_job(&edit_params, &edit_config, &hooks)
        .expect("negative prompt at CFG 1.0 must succeed (inert)");
    assert!(dir.path().join("out.png").exists());
    assert_eq!(
        edit_store.embed_count().expect("embed count"),
        1,
        "CFG 1.0 must not cache a negative embedding"
    );
}

/// Minimal encoder output whose masks line up with its embedding rows.
fn encoder_output(seq_len: usize, hidden_dim: usize, vision_slots: usize) -> EncoderOutput {
    let embeds = vec![0.25f32; seq_len * hidden_dim];
    let mut image_pad_mask = vec![false; seq_len];
    image_pad_mask[..vision_slots.min(seq_len)].fill(true);
    EncoderOutput::new(
        embeds,
        vec![true; seq_len],
        image_pad_mask,
        1,
        seq_len,
        hidden_dim,
    )
    .expect("valid encoder output")
}

/// Store cache pre-filled with one text-only entry per prompt.
fn seeded_store(prompts: &[&str], output_resolution: u32) -> Arc<Store> {
    let dir = tempdir().expect("tempdir");
    let store = test_store(dir.path());
    // Leak the tempdir: the store keeps sqlite handles open for the test's
    // lifetime and every path below is exercised before the process exits.
    std::mem::forget(dir);
    for prompt in prompts {
        let key = compute_cache_key(prompt, output_resolution, &["none"], false);
        let output = encoder_output(4, 8, 0);
        store
            .embed_put(&key, &serde_json::to_vec(&output).expect("serialize entry"))
            .expect("seed embed entry");
    }
    store
}

#[test]
fn test_select_embed_key_picks_the_requested_prompt() {
    let store = seeded_store(&["prompt alpha", "prompt beta"], 1024);
    assert_eq!(store.embed_count().expect("count"), 2);

    let alpha =
        select_embed_key(&store, None, Some("prompt alpha"), 1024).expect("alpha must resolve");
    let beta =
        select_embed_key(&store, None, Some("prompt beta"), 1024).expect("beta must resolve");

    assert!(alpha.ends_with("prompt alpha"), "{alpha}");
    assert!(beta.ends_with("prompt beta"), "{beta}");
    assert_ne!(alpha, beta);

    // Repeated lookups must not drift with HashMap iteration order.
    for _ in 0..8 {
        assert_eq!(
            select_embed_key(&store, None, Some("prompt beta"), 1024).unwrap(),
            beta
        );
    }
}

#[test]
fn test_select_embed_key_refuses_to_guess() {
    let store = seeded_store(&["prompt alpha", "prompt beta"], 1024);
    let err = select_embed_key(&store, None, None, 1024).expect_err("must not pick arbitrarily");
    assert!(matches!(err, JobError::InvalidArgument(_)));
    assert!(err.to_string().contains("refusing to guess"), "{err}");
}

#[test]
fn test_select_embed_key_rejects_missing_prompt_entry() {
    let store = seeded_store(&["prompt alpha"], 1024);

    let err = select_embed_key(&store, None, Some("prompt beta"), 1024)
        .expect_err("absent prompt must not fall back");
    assert!(err.to_string().contains("no cached embedding"), "{err}");

    // The ref-resize resolution is part of the key, so a different one misses.
    let err = select_embed_key(&store, None, Some("prompt alpha"), 512)
        .expect_err("different output_resolution is a different key");
    assert!(matches!(err, JobError::InvalidArgument(_)));
}

#[test]
fn test_select_embed_key_honours_explicit_cache_key() {
    let store = seeded_store(&["prompt alpha", "prompt beta"], 1024);
    let beta_key = compute_cache_key("prompt beta", 1024, &["none"], false);

    assert_eq!(
        select_embed_key(&store, Some(&beta_key), Some("prompt alpha"), 1024).unwrap(),
        beta_key
    );

    let err = select_embed_key(
        &store,
        Some("v4::pos::deadbeefdeadbeef::1024::ghost"),
        None,
        1024,
    )
    .expect_err("unknown explicit key must fail");
    assert!(err.to_string().contains("not present"), "{err}");
}

#[test]
fn test_select_embed_key_single_entry_needs_no_prompt() {
    let store = seeded_store(&["only prompt"], 1024);
    let key = select_embed_key(&store, None, None, 1024).expect("sole entry is unambiguous");
    assert!(key.ends_with("only prompt"), "{key}");
}

#[test]
fn test_run_denoise_rejects_prompt_absent_from_cache() {
    let dir = tempdir().expect("tempdir");
    let (config, _config_path, _ref_path) = setup_synthetic_test_env(dir.path());
    let store = test_store(dir.path());
    let hooks = JobHooks::silent();

    let embed_params = EmbedJobParams {
        prompt: "prompt alpha".to_string(),
        negative_prompt: None,
        refs: vec![],
        store: Arc::clone(&store),
    };
    let key = run_embed_job(&embed_params, &config, &hooks).expect("run_embed_job should succeed");
    assert!(key.ends_with("prompt alpha"), "{key}");

    let matching = DenoiseJobParams {
        store: Arc::clone(&store),
        cache_key: None,
        negative_cache_key: None,
        negative_prompt: None,
        true_cfg_scale: None,
        prompt: Some("prompt alpha".to_string()),
        steps: 1,
        seed: Some(7),
        height: 256,
        width: 256,
        output: Some(dir.path().join("matching.png")),
        preview_every: None,
        yield_every: None,
    };
    run_denoise_job(&matching, &config, &hooks).expect("matching prompt must denoise");
    assert!(dir.path().join("matching.png").exists());

    let mismatched = DenoiseJobParams {
        store: Arc::clone(&store),
        cache_key: None,
        negative_cache_key: None,
        negative_prompt: None,
        true_cfg_scale: None,
        prompt: Some("prompt beta".to_string()),
        steps: 1,
        seed: Some(7),
        height: 256,
        width: 256,
        output: Some(dir.path().join("mismatched.png")),
        preview_every: None,
        yield_every: None,
    };
    let err =
        run_denoise_job(&mismatched, &config, &hooks).expect_err("absent prompt must fail loud");
    assert!(err.to_string().contains("no cached embedding"), "{err}");
    assert!(!dir.path().join("mismatched.png").exists());
}

#[test]
fn test_run_embed_accepts_multiple_references() {
    let dir = tempdir().expect("tempdir");
    // 512 keeps the per-ref vision-tower pass fast while still exercising the
    // aspect-correct resize (32x32 -> 512x512) and a 16x16 merged grid.
    let (config, _config_path, ref_path) =
        setup_synthetic_test_env_with_resolution(dir.path(), 512);
    let hooks = JobHooks::silent();

    // A second reference with distinct pixels so the SHAs (and the joint key)
    // differ per ordering.
    let ref_path_b = dir.path().join("ref_b.png");
    save_rgb_image(&ref_path_b, &vec![200u8; 32 * 32 * 3], 32, 32).expect("save second ref");

    let refs = load_reference_images(&[ref_path.clone(), ref_path_b.clone()])
        .expect("load two reference images");
    assert_eq!(refs.len(), 2);
    let sha_a = refs[0].sha256.clone();
    let sha_b = refs[1].sha256.clone();
    assert_ne!(sha_a, sha_b);

    let store = test_store(dir.path());
    let embed_params = EmbedJobParams {
        prompt: "two refs".to_string(),
        negative_prompt: None,
        refs: vec![ref_path.clone(), ref_path_b.clone()],
        store: Arc::clone(&store),
    };
    let key_ab = run_embed_job(&embed_params, &config, &hooks).expect("two refs must embed");
    assert_eq!(
        key_ab,
        compute_cache_key("two refs", 512, &[sha_a.as_str(), sha_b.as_str()], false)
    );

    let entry: EncoderOutput = {
        let blob = store
            .embed_get(&key_ab)
            .expect("read embed entry")
            .expect("multi-ref entry present");
        serde_json::from_slice(&blob).expect("deserialize embed entry")
    };

    // Both references reached the vision tower: 512x512 resize -> 32x32 patch
    // grid -> 16x16 merged grid -> 256 vision slots per reference.
    assert_eq!(entry.vision_tokens(0), 2 * 256);
    assert_eq!(entry.seq_len, entry.image_pad_mask.len());
    assert_eq!(entry.seq_len, entry.attention_mask.len());
    assert_eq!(entry.embeds.len(), entry.seq_len * 128);
    // The vision slots sit inside the sequence, not at the target positions.
    assert!(entry.image_pad_mask.iter().filter(|&&m| m).count() == 2 * 256);

    // Reversing the reference order must land under a different key.
    let embed_params_ba = EmbedJobParams {
        prompt: "two refs".to_string(),
        negative_prompt: None,
        refs: vec![ref_path_b, ref_path],
        store: Arc::clone(&store),
    };
    let key_ba =
        run_embed_job(&embed_params_ba, &config, &hooks).expect("reversed refs must embed");
    assert_eq!(
        key_ba,
        compute_cache_key("two refs", 512, &[sha_b.as_str(), sha_a.as_str()], false)
    );
    assert_ne!(key_ab, key_ba);
}

#[test]
fn test_run_embed_rejects_more_than_max_refs() {
    let dir = tempdir().expect("tempdir");
    let (config, _config_path, ref_path) = setup_synthetic_test_env(dir.path());
    let hooks = JobHooks::silent();

    let refs: Vec<PathBuf> = std::iter::repeat_n(ref_path, kokorin_config::MAX_REFS + 1).collect();
    let embed_params = EmbedJobParams {
        prompt: "too many".to_string(),
        negative_prompt: None,
        refs,
        store: test_store(dir.path()),
    };
    let err = run_embed_job(&embed_params, &config, &hooks).expect_err("11 refs must be rejected");
    assert!(matches!(err, JobError::InvalidArgument(_)));
    assert!(err.to_string().contains("maximum allowed is 10"), "{err}");
}

#[test]
fn test_run_denoise_reference_cache_needs_explicit_key() {
    let dir = tempdir().expect("tempdir");
    let (config, _config_path, ref_path) = setup_synthetic_test_env(dir.path());
    let store = test_store(dir.path());
    let hooks = JobHooks::silent();

    let embed_params = EmbedJobParams {
        prompt: "reference conditioned".to_string(),
        negative_prompt: None,
        refs: vec![ref_path],
        store: Arc::clone(&store),
    };
    let key = run_embed_job(&embed_params, &config, &hooks).expect("run_embed_job should succeed");

    // `--prompt` alone cannot recompute a reference-conditioned key.
    let prompt_only = DenoiseJobParams {
        store: Arc::clone(&store),
        cache_key: None,
        negative_cache_key: None,
        negative_prompt: None,
        true_cfg_scale: None,
        prompt: Some("reference conditioned".to_string()),
        steps: 1,
        seed: Some(11),
        height: 256,
        width: 256,
        output: Some(dir.path().join("prompt_only.png")),
        preview_every: None,
        yield_every: None,
    };
    let err =
        run_denoise_job(&prompt_only, &config, &hooks).expect_err("prompt alone must not guess");
    assert!(err.to_string().contains("--cache-key"), "{err}");

    // The exact key from stage 1 resolves it.
    let with_key = DenoiseJobParams {
        store: Arc::clone(&store),
        cache_key: Some(key),
        negative_cache_key: None,
        negative_prompt: None,
        true_cfg_scale: None,
        prompt: None,
        steps: 1,
        seed: Some(11),
        height: 256,
        width: 256,
        output: Some(dir.path().join("with_key.png")),
        preview_every: None,
        yield_every: None,
    };
    run_denoise_job(&with_key, &config, &hooks).expect("explicit key must denoise");
    assert!(dir.path().join("with_key.png").exists());
}

#[test]
fn test_generation_job_edit_route_end_to_end() {
    let dir = tempdir().expect("tempdir");
    let (config, _config_path, ref_path) =
        setup_synthetic_test_env_with_resolution(dir.path(), 512);
    let hooks = JobHooks::silent();

    let ref_path_b = dir.path().join("ref_b.png");
    save_rgb_image(&ref_path_b, &vec![200u8; 32 * 32 * 3], 32, 32).expect("save second ref");

    let output_img = dir.path().join("edit_output.png");
    let store = test_store(dir.path());
    let params = GenerationJobParams {
        prompt: "girl holding a cat, reference styled".to_string(),
        negative_prompt: None,
        true_cfg_scale: None,
        refs: vec![ref_path.clone(), ref_path_b.clone()],
        steps: 1,
        seed: Some(42),
        height: 256,
        width: 256,
        output: Some(output_img.clone()),
        preview_every: Some(1),
        yield_every: None,
        store: Arc::clone(&store),
    };

    run_generation_job(&params, &config, &hooks)
        .expect("multi-ref generation must succeed via the edit route");
    assert!(output_img.exists(), "edit route must save the output image");
    let opened = image::open(&output_img).expect("open generated output image");
    assert_eq!(opened.width(), 256);
    assert_eq!(opened.height(), 256);

    // The embedding lives under the output_resolution-keyed cache entry (the
    // unified convention: the env config runs output_resolution = 512, so the
    // per-ref resize area is 512²) and both references conditioned it.
    let refs = load_reference_images(&[ref_path, ref_path_b]).expect("reload refs");
    let shas: Vec<&str> = refs.iter().map(|r| r.sha256.as_str()).collect();
    let pos_key = compute_cache_key(params.prompt.as_str(), 512, &shas, false);
    assert!(
        store.embed_contains(&pos_key).expect("contains"),
        "output_resolution-keyed entry present"
    );

    // A second identical job must serve the embedding from cache (no Stage 1
    // encoder load) and still produce the image.
    let rerun_output = dir.path().join("edit_output_rerun.png");
    let rerun = GenerationJobParams {
        output: Some(rerun_output.clone()),
        ..params.clone()
    };
    run_generation_job(&rerun, &config, &hooks).expect("cached rerun must succeed");
    assert!(rerun_output.exists());
}

#[test]
fn test_generation_job_edit_route_rejects_stale_cached_slots() {
    let dir = tempdir().expect("tempdir");
    let (config, _config_path, ref_path) =
        setup_synthetic_test_env_with_resolution(dir.path(), 512);
    let hooks = JobHooks::silent();

    let ref_path_b = dir.path().join("ref_b.png");
    save_rgb_image(&ref_path_b, &vec![60u8; 32 * 32 * 3], 32, 32).expect("save second ref");

    // Hand-craft a reference-conditioned cache entry whose vision slots do not
    // match the latents geometry (a text-only mask here).
    let store = test_store(dir.path());
    let refs = load_reference_images(&[ref_path, ref_path_b]).expect("load refs");
    let shas: Vec<&str> = refs.iter().map(|r| r.sha256.as_str()).collect();
    let pos_key = compute_cache_key("stale slots", 512, &shas, false);
    let stale = EncoderOutput::new(vec![0.25f32; 4 * 8], vec![true; 4], vec![false; 4], 1, 4, 8)
        .expect("valid encoder output");
    store
        .embed_put(
            &pos_key,
            &serde_json::to_vec(&stale).expect("serialize stale entry"),
        )
        .expect("seed stale cache");

    let params = GenerationJobParams {
        prompt: "stale slots".to_string(),
        negative_prompt: None,
        true_cfg_scale: None,
        refs: vec![dir.path().join("ref.png"), dir.path().join("ref_b.png")],
        steps: 1,
        seed: Some(42),
        height: 256,
        width: 256,
        output: Some(dir.path().join("stale.png")),
        preview_every: None,
        yield_every: None,
        store: Arc::clone(&store),
    };
    let err =
        run_generation_job(&params, &config, &hooks).expect_err("slot mismatch must fail loud");
    assert!(matches!(err, JobError::InvalidArgument(_)));
    assert!(err.to_string().contains("vision slots"), "{err}");
}

#[test]
fn test_tokenizer_qwen_parity() {
    let candidates = [
        std::path::PathBuf::from("data/models/qwen3vl_8b_q8.gguf"),
        std::path::PathBuf::from("../../data/models/qwen3vl_8b_q8.gguf"),
        std::path::Path::new(env!("CARGO_MANIFEST_DIR"))
            .parent()
            .unwrap()
            .parent()
            .unwrap()
            .join("data/models/qwen3vl_8b_q8.gguf"),
    ];
    let lm_path = candidates.into_iter().find(|p| p.exists());
    let Some(lm_path) = lm_path else {
        eprintln!("Real model not found; skipping real tokenizer test.");
        return;
    };

    let file = kokorin_gguf::GgufFile::open(&lm_path).expect("open real encoder gguf");
    let tokenizer_info = kokorin_encoder::GgufTokenizerInfo::from_gguf_meta(file.meta())
        .expect("extract tokenizer info");

    let prompt = "1girl, anime style";
    let token_ids = tokenize_prompt(
        Some(&tokenizer_info),
        prompt,
        0,
        tokenizer_info.vocab_size(),
    )
    .expect("text-only tokenization");

    // Expect 14 system tokens + 13 prompt/suffix tokens = 27 tokens total
    assert_eq!(
        token_ids.len(),
        27,
        "Full sequence length must be 27 tokens"
    );
    assert_eq!(&token_ids[..14], &kokorin_encoder::SYSTEM_PROMPT_TOKENS);

    // Kept 13 tokens after dropping the first 14 tokens
    let kept_tokens = &token_ids[14..];
    let expected_kept: Vec<u32> = vec![
        151644, 872, 198, // <|im_start|>user\n
        16, 28552, 11, 22809, 1707, // 1girl, anime style
        151645, 198, 151644, 77091, 198, // <|im_end|>\n<|im_start|>assistant\n
    ];
    assert_eq!(kept_tokens, expected_kept.as_slice());
}

#[test]
fn test_generation_job_text_to_image_cfg_end_to_end() {
    let dir = tempdir().expect("tempdir");
    let (config, _config_path, _ref_path) = setup_synthetic_test_env(dir.path());
    let hooks = JobHooks::silent();

    let output_img = dir.path().join("cfg_output.png");

    let params = GenerationJobParams {
        prompt: "Scenic sunset over mountains".to_string(),
        negative_prompt: Some("blurry, low quality".to_string()),
        true_cfg_scale: Some(4.0),
        refs: vec![],
        steps: 1,
        seed: Some(777),
        height: 256,
        width: 256,
        output: Some(output_img.clone()),
        preview_every: None,
        yield_every: None,
        store: test_store(dir.path()),
    };

    run_generation_job(&params, &config, &hooks)
        .expect("run_generation_job with CFG should succeed");
    assert!(output_img.exists(), "Final output must exist after CFG job");

    let opened = image::open(&output_img).expect("open generated output image");
    assert_eq!(opened.width(), 256);
    assert_eq!(opened.height(), 256);
}

#[test]
fn test_generation_job_t2i_cfg_requires_negative_prompt() {
    let dir = tempdir().expect("tempdir");
    let (config, _config_path, _ref_path) = setup_synthetic_test_env(dir.path());
    let hooks = JobHooks::silent();

    let output_img = dir.path().join("cfg_no_neg.png");

    let params = GenerationJobParams {
        prompt: "Scenic sunset over mountains".to_string(),
        negative_prompt: None,
        true_cfg_scale: Some(4.0),
        refs: vec![],
        steps: 1,
        seed: Some(777),
        height: 256,
        width: 256,
        output: Some(output_img.clone()),
        preview_every: None,
        yield_every: None,
        store: test_store(dir.path()),
    };

    let err = run_generation_job(&params, &config, &hooks)
        .expect_err("CFG without negative prompt must fail loud");
    assert!(
        err.to_string().contains("negative_prompt"),
        "error must mention negative_prompt: {err}"
    );
}

#[test]
fn test_generation_job_edit_route_cfg_end_to_end() {
    let dir = tempdir().expect("tempdir");
    // 512 keeps the multi-ref vision-tower passes fast, and the neg cache key
    // is derived from `runtime.output_resolution` — the assertion below pins it.
    let (config, _config_path, ref_path) =
        setup_synthetic_test_env_with_resolution(dir.path(), 512);
    let hooks = JobHooks::silent();

    let output_img = dir.path().join("edit_cfg.png");
    let store = test_store(dir.path());

    let params = GenerationJobParams {
        prompt: "photo with reference".to_string(),
        negative_prompt: Some("blurry, low quality".to_string()),
        true_cfg_scale: Some(4.0),
        refs: vec![ref_path.clone()],
        steps: 1,
        seed: Some(42),
        height: 256,
        width: 256,
        output: Some(output_img.clone()),
        preview_every: None,
        yield_every: None,
        store: Arc::clone(&store),
    };

    run_generation_job(&params, &config, &hooks)
        .expect("image2image with CFG must succeed via the edit route");
    assert!(output_img.exists(), "CFG edit job must save the output");
    let opened = image::open(&output_img).expect("open CFG edit output");
    assert_eq!(opened.width(), 256);
    assert_eq!(opened.height(), 256);

    // The negative embedding is cached under the ref-SHA neg key at the
    // config's output_resolution (the same convention as text-to-image).
    let refs = load_reference_images(&[ref_path]).expect("reload refs");
    let shas: Vec<&str> = refs.iter().map(|r| r.sha256.as_str()).collect();
    let neg_key = compute_cache_key("blurry, low quality", 512, &shas, true);
    assert!(
        store.embed_contains(&neg_key).expect("contains"),
        "negative embedding must be cached under the ref-SHA neg key"
    );

    // A rerun of the same job serves BOTH embeddings from cache (no embed
    // phase) and still produces the image.
    let rerun_output = dir.path().join("edit_cfg_rerun.png");
    let rerun = GenerationJobParams {
        output: Some(rerun_output.clone()),
        ..params.clone()
    };
    run_generation_job(&rerun, &config, &hooks).expect("cached CFG rerun must succeed");
    assert!(rerun_output.exists());
    assert_eq!(store.embed_count().expect("embed count"), 2);
}

#[test]
fn test_generation_job_edit_route_cfg_requires_negative() {
    let dir = tempdir().expect("tempdir");
    let (config, _config_path, ref_path) = setup_synthetic_test_env(dir.path());
    let hooks = JobHooks::silent();

    let params = GenerationJobParams {
        prompt: "photo with reference".to_string(),
        negative_prompt: None,
        true_cfg_scale: Some(4.0),
        refs: vec![ref_path],
        steps: 1,
        seed: Some(42),
        height: 256,
        width: 256,
        output: Some(dir.path().join("edit_cfg_no_neg.png")),
        preview_every: None,
        yield_every: None,
        store: test_store(dir.path()),
    };

    let err = run_generation_job(&params, &config, &hooks)
        .expect_err("CFG without negative prompt must fail loud on the edit route");
    assert!(matches!(err, JobError::InvalidArgument(_)), "{err}");
    assert!(
        err.to_string().contains("negative_prompt"),
        "error must mention negative_prompt: {err}"
    );
}
