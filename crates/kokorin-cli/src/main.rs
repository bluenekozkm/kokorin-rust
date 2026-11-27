//! Binary entrypoint for Kokorin CLI.

use clap::Parser;
use kokorin_cli::{run_all, run_all_json, run_bench, run_denoise, run_embed, Cli, Commands};
use kokorin_config::Config;
use std::path::{Path, PathBuf};
use std::time::Instant;

/// Non-`--json` "Output saved to" target: the copy path when given, else the
/// content-addressed store entry (same naming the job log uses).
fn output_shown(output: Option<&PathBuf>, sha: &str) -> String {
    match output {
        Some(path) => path.display().to_string(),
        None => format!("store entry {sha}"),
    }
}

fn main() {
    if let Err(err) = run() {
        eprintln!("Error: {err}");
        std::process::exit(1);
    }
}

fn run() -> Result<(), Box<dyn std::error::Error>> {
    let cli = Cli::parse();

    // Fail loud on debug builds: exactly one stderr line at
    // startup, before any config load or GPU work, for every subcommand.
    if let Some(warning) = kokorin_cli::debug_build_warning() {
        eprintln!("{warning}");
    }

    match &cli.command {
        Commands::Serve(args) => {
            let config_path = args.config.as_deref().unwrap_or(Path::new("config.toml"));
            println!("Loading configuration from {}", config_path.display());
            let config = Config::load(config_path)?;
            // An explicit --listen wins; otherwise the config's [server].listen.
            let listen = args
                .listen
                .clone()
                .unwrap_or_else(|| config.server.listen.clone());
            let static_dir = args
                .static_dir
                .clone()
                .unwrap_or_else(|| PathBuf::from("web/dist"));
            // Runtime data (store: SQLite + content-addressed files) follows
            // the kokorin-jobs convention: "kokorin/data".
            let data_dir = args.data_dir.clone();
            kokorin_server::serve_blocking(
                config,
                listen,
                static_dir,
                data_dir,
                args.log_requests,
            )?;
            Ok(())
        }
        Commands::Migrate(args) => kokorin_cli::run_migrate(args),
        Commands::Embed(args) => {
            let config_path = args.config.as_deref().unwrap_or(Path::new("config.toml"));
            println!("Loading configuration from {}", config_path.display());
            let config = Config::load(config_path)?;
            let start = Instant::now();
            let cache_key = run_embed(args, &config)?;
            println!(
                "Embed stage completed in {:.2?}. Cache key: {cache_key}",
                start.elapsed()
            );
            Ok(())
        }
        Commands::Denoise(args) => {
            let config_path = args.config.as_deref().unwrap_or(Path::new("config.toml"));
            println!("Loading configuration from {}", config_path.display());
            let config = Config::load(config_path)?;
            let start = Instant::now();
            let sha = run_denoise(args, &config)?;
            println!(
                "Denoise stage completed in {:.2?}. Output saved to {}",
                start.elapsed(),
                output_shown(args.output.as_ref(), &sha)
            );
            Ok(())
        }
        Commands::All(args) => {
            let config_path = args.config.as_deref().unwrap_or(Path::new("config.toml"));
            if args.json {
                // Machine-readable contract: stdout carries exactly one JSON
                // object; everything else goes to stderr.
                eprintln!("Loading configuration from {}", config_path.display());
                let config = Config::load(config_path)?;
                let summary = run_all_json(args, &config)?;
                println!("{}", serde_json::to_string(&summary)?);
                return Ok(());
            }
            println!("Loading configuration from {}", config_path.display());
            let config = Config::load(config_path)?;
            let start = Instant::now();
            let sha = run_all(args, &config)?;
            println!(
                "Full pipeline completed in {:.2?}. Output saved to {}",
                start.elapsed(),
                output_shown(args.output.as_ref(), &sha)
            );
            Ok(())
        }
        Commands::Bench(args) => {
            let config_path = args.config.as_deref().unwrap_or(Path::new("config.toml"));
            println!("Loading configuration from {}", config_path.display());
            let config = Config::load(config_path)?;
            let start = Instant::now();
            let report = run_bench(args, &config)?;
            let slowest: Vec<String> = report
                .runs
                .iter()
                .filter_map(|run| {
                    run.slowest_stage()
                        .map(|s| format!("{} ({:.2}s)", s.stage, s.secs))
                })
                .collect();
            println!(
                "Benchmark completed {} run(s) in {:.2?}. Slowest stage per run: {}. Report: {}/bench-report.md",
                report.runs.len(),
                start.elapsed(),
                slowest.join(", "),
                args.output_dir.display()
            );
            Ok(())
        }
    }
}
