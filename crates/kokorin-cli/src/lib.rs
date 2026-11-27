//! Command-line interface for Kokorin: clap definitions plus
//! the args → params adapter onto the shared `kokorin-jobs` execution core.

pub mod args;
pub mod migrate;
pub mod runner;

pub use args::{
    AllArgs, BenchArgs, Cli, Commands, DenoiseArgs, EmbedArgs, MigrateArgs, ServeArgs,
    DEFAULT_DATA_DIR, DEFAULT_HEIGHT, DEFAULT_LISTEN, DEFAULT_SEED, DEFAULT_STEPS, DEFAULT_WIDTH,
};
pub use migrate::run_migrate;
pub use runner::{
    bench_params, denoise_params, embed_params, generation_params, json_summary, run_all,
    run_all_json, run_bench, run_denoise, run_embed, Summary,
};

/// One-line stderr warning for debug builds, printed once at CLI
/// startup: an unoptimized build spends ~1.2 s/step in scalar host work with
/// an empty GPU queue (~40-45 % GPU idle while the denoise waits on host
/// work), which is the root cause of the "GPU on/off during denoise"
/// observation. `PROFILE` is a compile-time constant forwarded by the crate's
/// `build.rs`, so this folds to `None` in release builds.
pub fn debug_build_warning() -> Option<&'static str> {
    match env!("PROFILE") {
        "debug" => Some(
            "[perf] debug build: scalar host work adds ~1.2 s/step and starves the GPU during denoise (measured head 1238 ms debug vs 111 ms release); build with --release for GPU runs",
        ),
        _ => None,
    }
}
