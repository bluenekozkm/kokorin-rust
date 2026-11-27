//! CLI adapter: maps the clap argument structs onto the
//! shared `kokorin-jobs` parameter types and runs each job with the stdout
//! hook, so the binary's output stays identical to the job core's Log lines.
//! All execution logic lives in `kokorin-jobs`; only the argument
//! mapping and the stdout/stderr wiring remain here — `all --json` swaps the
//! stdout hook for a collector that emits the single JSON summary object
//! ([`json_summary`]) on stdout.

use std::path::Path;
use std::sync::{Arc, Mutex};
use std::time::Instant;

use kokorin_config::Config;
use kokorin_jobs::{
    run_denoise_job, run_embed_job, run_generation_job, BenchParams, BenchReport, DenoiseJobParams,
    EmbedJobParams, GenerationJobParams, JobError, JobEvent, JobHooks, JobPhase,
};
use kokorin_store::Store;

use crate::args::{AllArgs, BenchArgs, DenoiseArgs, EmbedArgs};

/// Opens the runtime store rooted at `data_dir`.
fn open_store(data_dir: &Path) -> Result<Arc<Store>, JobError> {
    Ok(Arc::new(Store::open(data_dir.to_path_buf())?))
}

/// Stdout hook: every `JobEvent::Log` line printed verbatim, plus
/// the `Output` sha captured so the front-end can name the store entry when
/// no `--output` copy path was given.
fn stdout_hook(sha: Arc<Mutex<String>>) -> JobHooks {
    JobHooks::new(Arc::new(move |event| match event {
        JobEvent::Log(line) => println!("{line}"),
        JobEvent::Output { sha: out } => {
            *sha.lock().expect("output sha sink") = out.clone();
        }
        _ => {}
    }))
}

/// Collected facts of a `--json` run; timings anchor on job start and the
/// first `Phase(Denoise)` / `Output` events.
#[derive(Default)]
struct Collected {
    denoise_at: Option<Instant>,
    output_at: Option<Instant>,
    sha: Option<String>,
    seed: Option<u64>,
    cache_key: Option<String>,
}

/// Maps `embed` arguments onto [`EmbedJobParams`].
pub fn embed_params(args: &EmbedArgs, store: Arc<Store>) -> EmbedJobParams {
    EmbedJobParams {
        prompt: args.prompt.clone(),
        negative_prompt: args.negative_prompt.clone(),
        refs: args.refs.clone(),
        store,
    }
}

/// Maps `denoise` arguments onto [`DenoiseJobParams`].
pub fn denoise_params(args: &DenoiseArgs, store: Arc<Store>) -> DenoiseJobParams {
    DenoiseJobParams {
        store,
        cache_key: args.cache_key.clone(),
        negative_cache_key: args.negative_cache_key.clone(),
        negative_prompt: args.negative_prompt.clone(),
        true_cfg_scale: args.true_cfg_scale,
        prompt: args.prompt.clone(),
        steps: args.steps,
        seed: args.seed,
        height: args.height,
        width: args.width,
        output: args.output.clone(),
        preview_every: args.preview_every,
        yield_every: args.yield_every,
    }
}

/// Maps `all` arguments onto [`GenerationJobParams`] (empty refs → staged
/// text-to-image, 1..=10 refs → edit route, decided by the job core).
pub fn generation_params(args: &AllArgs, store: Arc<Store>) -> GenerationJobParams {
    GenerationJobParams {
        prompt: args.prompt.clone(),
        negative_prompt: args.negative_prompt.clone(),
        true_cfg_scale: args.true_cfg_scale,
        refs: args.refs.clone(),
        steps: args.steps,
        seed: args.seed,
        height: args.height,
        width: args.width,
        output: args.output.clone(),
        preview_every: args.preview_every,
        yield_every: args.yield_every,
        store,
    }
}

/// Stage 1: encode prompt + optional reference images into the embed cache,
/// run with the stdout hook.
pub fn run_embed(args: &EmbedArgs, config: &Config) -> Result<String, JobError> {
    let store = open_store(&args.data_dir)?;
    run_embed_job(&embed_params(args, store), config, &JobHooks::stdout())
}

/// Parses one `--lora` CLI entry in `PATH[:STRENGTH]` form: split at the
/// LAST colon and treat the tail as strength only when it parses as a
/// number, so paths containing ':' stay whole. Missing strength means 1.0.
fn parse_lora_arg(entry: &str) -> (String, f64) {
    match entry.rsplit_once(':') {
        Some((p, s)) => match s.parse::<f64>() {
            Ok(st) => (p.to_string(), st),
            Err(_) => (entry.to_string(), 1.0),
        },
        None => (entry.to_string(), 1.0),
    }
}

fn apply_cli_lora(config: &Config, lora_args: &[String]) -> Result<Config, JobError> {
    if lora_args.is_empty() {
        return Ok(config.clone());
    }
    let mut cfg = config.clone();
    for entry in lora_args {
        let (path, strength) = parse_lora_arg(entry);
        cfg.lora.push(kokorin_config::LoraConfig {
            path: path.to_string(),
            strength,
            targets: kokorin_config::LoraTargets::Default("default".to_string()),
        });
    }
    Ok(cfg)
}

/// Stage 2: denoise a cached embedding, banded VAE decode, save the output
/// PNG, run with the stdout hook. Returns the output store sha.
pub fn run_denoise(args: &DenoiseArgs, config: &Config) -> Result<String, JobError> {
    let effective_config = apply_cli_lora(config, &args.lora)?;
    let store = open_store(&args.data_dir)?;
    let sha = Arc::new(Mutex::new(String::new()));
    run_denoise_job(
        &denoise_params(args, store),
        &effective_config,
        &stdout_hook(Arc::clone(&sha)),
    )?;
    let taken = std::mem::take(&mut *sha.lock().expect("output sha sink"));
    Ok(taken)
}

/// End-to-end job (staged text-to-image or edit route), run with the
/// stdout hook. Returns the output store sha.
pub fn run_all(args: &AllArgs, config: &Config) -> Result<String, JobError> {
    let effective_config = apply_cli_lora(config, &args.lora)?;
    let store = open_store(&args.data_dir)?;
    let sha = Arc::new(Mutex::new(String::new()));
    run_generation_job(
        &generation_params(args, store),
        &effective_config,
        &stdout_hook(Arc::clone(&sha)),
    )?;
    let taken = std::mem::take(&mut *sha.lock().expect("output sha sink"));
    Ok(taken)
}

/// End-to-end job in `--json` mode: `JobEvent::Log` lines go to stderr
/// verbatim, `Output`/`Seed`/`CacheKey` are captured, and the job's timings
/// are measured from job start to the first `Phase(Denoise)` and `Output`
/// events. Returns the single summary object to print on stdout.
pub fn run_all_json(args: &AllArgs, config: &Config) -> Result<serde_json::Value, JobError> {
    let effective_config = apply_cli_lora(config, &args.lora)?;
    let store = open_store(&args.data_dir)?;
    let start = Instant::now();
    let collected = Arc::new(Mutex::new(Collected::default()));
    let sink = Arc::clone(&collected);
    let hooks = JobHooks::new(Arc::new(move |event| match event {
        JobEvent::Log(line) => eprintln!("{line}"),
        JobEvent::Phase(JobPhase::Denoise) => {
            let mut c = sink.lock().expect("json collector");
            if c.denoise_at.is_none() {
                c.denoise_at = Some(Instant::now());
            }
        }
        JobEvent::Output { sha } => {
            let mut c = sink.lock().expect("json collector");
            if c.output_at.is_none() {
                c.output_at = Some(Instant::now());
            }
            c.sha = Some(sha.clone());
        }
        JobEvent::Seed { seed } => {
            sink.lock().expect("json collector").seed = Some(*seed);
        }
        JobEvent::CacheKey { key } => {
            sink.lock().expect("json collector").cache_key = Some(key.clone());
        }
        _ => {}
    }));
    run_generation_job(&generation_params(args, store), &effective_config, &hooks)?;
    let total_s = start.elapsed().as_secs_f64();
    let c = collected.lock().expect("json collector");
    let stage1_s = c
        .denoise_at
        .map(|t| t.duration_since(start).as_secs_f64())
        .unwrap_or(0.0);
    let stage2_s = match (c.denoise_at, c.output_at) {
        (Some(d), Some(o)) => o.duration_since(d).as_secs_f64(),
        _ => 0.0,
    };
    Ok(json_summary(&Summary {
        output_sha: c.sha.clone().unwrap_or_default(),
        seed: c.seed.unwrap_or(0),
        steps: args.steps,
        width: args.width,
        height: args.height,
        cache_key: c.cache_key.clone().unwrap_or_default(),
        refs: args.refs.len(),
        stage1_s,
        stage2_s,
        total_s,
    }))
}

/// Everything the `--json` summary needs: captured event facts plus the
/// request geometry and measured timings.
pub struct Summary {
    pub output_sha: String,
    pub seed: u64,
    pub steps: u32,
    pub width: u32,
    pub height: u32,
    pub cache_key: String,
    pub refs: usize,
    pub stage1_s: f64,
    pub stage2_s: f64,
    pub total_s: f64,
}

/// The `--json` result object: exactly these keys, timings rounded to two
/// decimals.
pub fn json_summary(s: &Summary) -> serde_json::Value {
    serde_json::json!({
        "output_sha": s.output_sha,
        "seed": s.seed,
        "steps": s.steps,
        "width": s.width,
        "height": s.height,
        "cache_key": s.cache_key,
        "refs": s.refs,
        "timings": {
            "stage1_s": round_secs(s.stage1_s),
            "stage2_s": round_secs(s.stage2_s),
            "total_s": round_secs(s.total_s),
        },
    })
}

fn round_secs(secs: f64) -> f64 {
    (secs * 100.0).round() / 100.0
}

/// Prompt bases for the generated bench prompts: varied scene wording so the
/// token mix differs across a long benchmark. A unique per-run suffix
/// guarantees no cached embedding can ever serve them.
const BENCH_PROMPT_BASES: [&str; 6] = [
    "a serene anime girl with silver hair under cherry blossoms, soft morning light",
    "a lone samurai on a rain-soaked neon street, cinematic reflections",
    "a floating island city at sunset with airships, painterly clouds",
    "a witch's library interior lit by candlelight, dust motes in the air",
    "a mecha pilot in a cockpit, holographic instruments glowing",
    "a quiet seaside town at dawn, fishing boats on calm water",
];

/// Maps `bench` arguments onto [`BenchParams`]: N unique fresh prompts (a
/// timestamp suffix makes them uncacheable), the shared generation geometry,
/// and the report output directory.
pub fn bench_params(args: &BenchArgs) -> BenchParams {
    let stamp = std::time::SystemTime::now()
        .duration_since(std::time::UNIX_EPOCH)
        .map(|d| d.as_secs())
        .unwrap_or_default();
    let prompts = (0..args.prompts)
        .map(|i| {
            let base = args
                .prompt_prefix
                .clone()
                .unwrap_or_else(|| BENCH_PROMPT_BASES[i % BENCH_PROMPT_BASES.len()].to_string());
            format!("{base}, bench run {stamp} variant {i}")
        })
        .collect();
    BenchParams {
        prompts,
        steps: args.steps,
        height: args.height,
        width: args.width,
        seed: args.seed,
        output_dir: args.output_dir.clone(),
    }
}

/// Full-pipeline benchmark (fresh prompts, per-stage timing + VRAM report),
/// run with the stdout hook.
pub fn run_bench(args: &BenchArgs, config: &Config) -> Result<BenchReport, JobError> {
    kokorin_jobs::run_bench(&bench_params(args), config, &JobHooks::stdout())
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn parse_lora_arg_splits_strength_from_last_colon() {
        let (path, strength) = parse_lora_arg("data/models/soft.safetensors:0.75");
        assert_eq!(path, "data/models/soft.safetensors");
        assert!((strength - 0.75).abs() < 1e-12);
    }

    #[test]
    fn parse_lora_arg_keeps_paths_containing_colons_whole() {
        let (path, strength) = parse_lora_arg("data/models/kit:legacy.safetensors");
        assert_eq!(path, "data/models/kit:legacy.safetensors");
        assert!((strength - 1.0).abs() < 1e-12);

        let (path, strength) = parse_lora_arg("data/models/a:b.safetensors:1.5");
        assert_eq!(path, "data/models/a:b.safetensors");
        assert!((strength - 1.5).abs() < 1e-12);
    }

    #[test]
    fn parse_lora_arg_defaults_strength_to_one() {
        let (path, strength) = parse_lora_arg("data/models/plain.safetensors");
        assert_eq!(path, "data/models/plain.safetensors");
        assert!((strength - 1.0).abs() < 1e-12);
    }

    #[test]
    fn json_summary_exact_shape() {
        let value = json_summary(&Summary {
            output_sha: "ab".repeat(32),
            seed: 123,
            steps: 40,
            width: 1216,
            height: 832,
            cache_key: "v4::pos::abc::1024::p".to_string(),
            refs: 0,
            stage1_s: 18.149,
            stage2_s: 62.0,
            total_s: 80.3,
        });
        assert_eq!(
            value,
            serde_json::json!({
                "output_sha": "ab".repeat(32),
                "seed": 123,
                "steps": 40,
                "width": 1216,
                "height": 832,
                "cache_key": "v4::pos::abc::1024::p",
                "refs": 0,
                "timings": {
                    "stage1_s": 18.15,
                    "stage2_s": 62.0,
                    "total_s": 80.3,
                },
            })
        );
        let top = value.as_object().expect("top-level object");
        let mut keys: Vec<&str> = top.keys().map(|k| k.as_str()).collect();
        keys.sort_unstable();
        assert_eq!(
            keys,
            [
                "cache_key",
                "height",
                "output_sha",
                "refs",
                "seed",
                "steps",
                "timings",
                "width"
            ]
        );
        assert!(top["output_sha"].is_string());
        assert!(top["cache_key"].is_string());
        assert!(top["seed"].is_number());
        assert!(top["steps"].is_number());
        assert!(top["width"].is_number());
        assert!(top["height"].is_number());
        assert!(top["refs"].is_number());
        let timings = top["timings"].as_object().expect("timings object");
        let timing_keys: Vec<&str> = timings.keys().map(|k| k.as_str()).collect();
        assert_eq!(timing_keys, ["stage1_s", "stage2_s", "total_s"]);
        assert!(timings["stage1_s"].is_number());
        assert!(timings["stage2_s"].is_number());
        assert!(timings["total_s"].is_number());
    }

    #[test]
    fn json_summary_zero_fallbacks_serialize_as_numbers() {
        let value = json_summary(&Summary {
            output_sha: String::new(),
            seed: 0,
            steps: 1,
            width: 256,
            height: 256,
            cache_key: String::new(),
            refs: 2,
            stage1_s: 0.0,
            stage2_s: 0.0,
            total_s: 0.0,
        });
        assert_eq!(value["seed"], serde_json::json!(0));
        assert_eq!(value["refs"], serde_json::json!(2));
        assert_eq!(value["timings"]["stage1_s"], serde_json::json!(0.0));
        assert_eq!(value["timings"]["total_s"], serde_json::json!(0.0));
    }
}
