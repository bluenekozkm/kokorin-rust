//! Command-line argument definitions using clap.

use clap::{Args, Parser, Subcommand};
use std::path::PathBuf;

pub const DEFAULT_STEPS: u32 = 40;
pub const DEFAULT_SEED: u64 = 123;
pub const DEFAULT_HEIGHT: u32 = 832;
pub const DEFAULT_WIDTH: u32 = 1216;
/// Default listen address; mirrors the `[server].listen` default in
/// kokorin-config (`ServerConfig::default`). `serve` uses the config value
/// unless `--listen` is passed explicitly.
pub const DEFAULT_LISTEN: &str = "127.0.0.1:7860";
/// Single source of truth is the job core (its embed-cache fallback probes
/// this directory); the clap default aliases it.
pub const DEFAULT_DATA_DIR: &str = kokorin_jobs::DEFAULT_DATA_DIR;

#[derive(Parser, Debug, PartialEq)]
#[command(
    name = "kokorin",
    version,
    about = "Kokorin: Inference runtime for Qwen-Image-2.1"
)]
pub struct Cli {
    #[command(subcommand)]
    pub command: Commands,
}

#[derive(Subcommand, Debug, PartialEq)]
pub enum Commands {
    /// Stage 1: Encode text prompt and reference images into the embed cache
    Embed(EmbedArgs),

    /// Stage 2: Load VAE + DiT and denoise latents from cached embeds
    Denoise(DenoiseArgs),

    /// Run full two-stage pipeline (embed + denoise) sequentially
    All(AllArgs),

    /// Full-pipeline benchmark: fresh prompts back-to-back, per-stage timing
    /// + VRAM report (kokorin/outputs/bench/bench-report.md)
    Bench(BenchArgs),

    /// Start the local HTTP playground server
    Serve(ServeArgs),

    /// Import legacy per-job data (embed cache, history, uploads, outputs,
    /// previews) into the unified store, then archive the originals
    Migrate(MigrateArgs),
}

#[derive(Args, Debug, PartialEq)]
pub struct EmbedArgs {
    #[arg(long)]
    pub prompt: String,

    /// Optional negative prompt to encode into cache alongside positive prompt.
    #[arg(long)]
    pub negative_prompt: Option<String>,

    /// Reference images (1..=10, order-sensitive); empty means text-to-image.
    #[arg(long = "ref", alias = "refs", num_args = 0.., value_name = "REF")]
    pub refs: Vec<PathBuf>,

    /// Runtime data dir holding the store (SQLite + content-addressed files).
    #[arg(long, default_value = DEFAULT_DATA_DIR)]
    pub data_dir: PathBuf,

    #[arg(long)]
    pub config: Option<PathBuf>,
}

#[derive(Args, Debug, PartialEq)]
pub struct DenoiseArgs {
    /// Runtime data dir holding the store (SQLite + content-addressed files).
    #[arg(long, default_value = DEFAULT_DATA_DIR)]
    pub data_dir: PathBuf,

    /// Exact key printed by the `embed` stage. Selects that cached embedding
    /// verbatim; required for reference-conditioned caches.
    #[arg(long)]
    pub cache_key: Option<String>,

    /// Exact key of the negative prompt embedding in the cache (for CFG).
    #[arg(long)]
    pub negative_cache_key: Option<String>,

    /// Negative prompt corresponding to cached embedding (for CFG).
    #[arg(long)]
    pub negative_prompt: Option<String>,

    /// Classifier-Free Guidance scale (1.0 = unguided, > 1.0 = guided).
    #[arg(long)]
    pub true_cfg_scale: Option<f32>,

    /// Prompt that was encoded in the `embed` stage (text-to-image caches).
    /// Selects the matching cached embedding instead of guessing one.
    #[arg(long)]
    pub prompt: Option<String>,

    #[arg(long, default_value_t = DEFAULT_STEPS)]
    pub steps: u32,

    #[arg(long)]
    pub seed: Option<u64>,

    #[arg(long, default_value_t = DEFAULT_HEIGHT)]
    pub height: u32,

    #[arg(long, default_value_t = DEFAULT_WIDTH)]
    pub width: u32,

    /// Optional copy path for the output PNG; without it the job writes only
    /// the content-addressed store entry.
    #[arg(long)]
    pub output: Option<PathBuf>,

    #[arg(long)]
    pub config: Option<PathBuf>,

    #[arg(long)]
    pub preview_every: Option<u32>,

    #[arg(long)]
    pub yield_every: Option<u32>,

    /// Optional LoRA adapter(s) in `path[:strength]` format.
    #[arg(long = "lora", num_args = 0.., value_name = "PATH[:STRENGTH]")]
    pub lora: Vec<String>,
}

#[derive(Args, Clone, Debug, PartialEq)]
pub struct AllArgs {
    #[arg(long)]
    pub prompt: String,

    /// Negative prompt for Classifier-Free Guidance (required when CFG > 1.0).
    #[arg(long)]
    pub negative_prompt: Option<String>,

    /// Classifier-Free Guidance scale (1.0 = unguided, > 1.0 = guided; requires a negative prompt).
    #[arg(long)]
    pub true_cfg_scale: Option<f32>,

    /// Reference images (1..=10, order-sensitive); non-empty routes the job
    /// through the edit pipeline with full reference conditioning.
    #[arg(long = "ref", alias = "refs", num_args = 0.., value_name = "REF")]
    pub refs: Vec<PathBuf>,

    #[arg(long, default_value_t = DEFAULT_STEPS)]
    pub steps: u32,

    #[arg(long)]
    pub seed: Option<u64>,

    #[arg(long, default_value_t = DEFAULT_HEIGHT)]
    pub height: u32,

    #[arg(long, default_value_t = DEFAULT_WIDTH)]
    pub width: u32,

    /// Optional copy path for the output PNG; without it the job writes only
    /// the content-addressed store entry.
    #[arg(long)]
    pub output: Option<PathBuf>,

    /// Runtime data dir holding the store (SQLite + content-addressed files).
    #[arg(long, default_value = DEFAULT_DATA_DIR)]
    pub data_dir: PathBuf,

    #[arg(long)]
    pub config: Option<PathBuf>,

    #[arg(long)]
    pub preview_every: Option<u32>,

    #[arg(long)]
    pub yield_every: Option<u32>,

    /// Machine-readable run: every job log line goes to stderr and stdout
    /// carries exactly one JSON summary object at job end.
    #[arg(long)]
    pub json: bool,

    /// Optional LoRA adapter(s) in `path[:strength]` format.
    #[arg(long = "lora", num_args = 0.., value_name = "PATH[:STRENGTH]")]
    pub lora: Vec<String>,
}

/// Arguments for the full-pipeline benchmark.
#[derive(Args, Clone, Debug, PartialEq)]
pub struct BenchArgs {
    /// How many fresh prompts to run back-to-back. Every run pays the full
    /// load path (the bench bypasses the embed cache entirely).
    #[arg(long, default_value_t = 2)]
    pub prompts: usize,

    /// Prompt prefix for the generated prompts; a unique per-run suffix is
    /// appended so no encoder cache anywhere could serve them.
    #[arg(long)]
    pub prompt_prefix: Option<String>,

    #[arg(long, default_value_t = DEFAULT_STEPS)]
    pub steps: u32,

    #[arg(long, default_value_t = DEFAULT_HEIGHT)]
    pub height: u32,

    #[arg(long, default_value_t = DEFAULT_WIDTH)]
    pub width: u32,

    #[arg(long, default_value_t = DEFAULT_SEED)]
    pub seed: u64,

    /// Directory for the output images and bench-report.{md,json}.
    #[arg(long, default_value = "kokorin/outputs/bench")]
    pub output_dir: PathBuf,

    /// Runtime data dir holding the store (SQLite + content-addressed files).
    #[arg(long, default_value = DEFAULT_DATA_DIR)]
    pub data_dir: PathBuf,

    #[arg(long)]
    pub config: Option<PathBuf>,
}

#[derive(Args, Debug, PartialEq)]
pub struct ServeArgs {
    /// Listen address; when omitted, the `server.listen` value from
    /// config.toml is used.
    #[arg(long)]
    pub listen: Option<String>,

    #[arg(long)]
    pub config: Option<PathBuf>,

    /// Directory holding the built web SPA (`index.html`); served at `/` and
    /// `/static/*`. Defaults to `web/dist`; a missing directory starts the
    /// server API-only with a warning.
    #[arg(long)]
    pub static_dir: Option<PathBuf>,

    /// Log each HTTP request (method/path/status/duration) at info. Off by
    /// default: engine logs (job phases, model loads, denoise steps) are the
    /// visible signal, per-request lines stay at debug.
    #[arg(long)]
    pub log_requests: bool,

    /// Runtime data dir holding the store (SQLite + content-addressed files).
    #[arg(long, default_value = DEFAULT_DATA_DIR)]
    pub data_dir: PathBuf,
}

/// Arguments for the one-time legacy data import (`migrate` subcommand).
#[derive(Args, Debug, PartialEq)]
pub struct MigrateArgs {
    /// Runtime data dir that receives the unified store.
    #[arg(long, default_value = DEFAULT_DATA_DIR)]
    pub data_dir: PathBuf,

    /// Legacy per-job outputs root to import and archive.
    #[arg(long, default_value = "kokorin/outputs")]
    pub outputs_dir: PathBuf,

    /// Keep the original files in place instead of archiving them under
    /// `<data_dir>/legacy/`.
    #[arg(long)]
    pub keep_originals: bool,
}
