use clap::Parser;
use kokorin_cli::{
    Cli, Commands, DenoiseArgs, EmbedArgs, ServeArgs, DEFAULT_DATA_DIR, DEFAULT_HEIGHT,
    DEFAULT_STEPS, DEFAULT_WIDTH,
};
use std::path::PathBuf;

#[test]
fn test_cli_subcommands_parse() {
    // 1. embed
    let cli = Cli::try_parse_from([
        "kokorin",
        "embed",
        "--prompt",
        "anime girl with red hair",
        "--ref",
        "ref1.png",
        "--ref",
        "ref2.png",
        "--data-dir",
        "custom/data",
    ])
    .expect("embed should parse");

    assert_eq!(
        cli.command,
        Commands::Embed(EmbedArgs {
            prompt: "anime girl with red hair".to_string(),
            negative_prompt: None,
            refs: vec![PathBuf::from("ref1.png"), PathBuf::from("ref2.png")],
            data_dir: PathBuf::from("custom/data"),
            config: None,
        })
    );

    // 2. denoise
    let cli = Cli::try_parse_from([
        "kokorin",
        "denoise",
        "--steps",
        "30",
        "--seed",
        "42",
        "--height",
        "768",
        "--width",
        "768",
        "--output",
        "out.png",
        "--prompt",
        "white hair, red eyes",
    ])
    .expect("denoise should parse");

    assert_eq!(
        cli.command,
        Commands::Denoise(DenoiseArgs {
            data_dir: PathBuf::from(DEFAULT_DATA_DIR),
            cache_key: None,
            negative_cache_key: None,
            negative_prompt: None,
            true_cfg_scale: None,
            prompt: Some("white hair, red eyes".to_string()),
            steps: 30,
            seed: Some(42),
            height: 768,
            width: 768,
            output: Some(PathBuf::from("out.png")),
            config: None,
            preview_every: None,
            yield_every: None,
            lora: Vec::new(),
        })
    );

    // 3. all
    let cli = Cli::try_parse_from([
        "kokorin",
        "all",
        "--prompt",
        "scenic landscape",
        "--steps",
        "50",
    ])
    .expect("all should parse");

    if let Commands::All(args) = cli.command {
        assert_eq!(args.prompt, "scenic landscape");
        assert_eq!(args.steps, 50);
        assert_eq!(args.seed, None);
        assert_eq!(args.height, DEFAULT_HEIGHT);
        assert_eq!(args.width, DEFAULT_WIDTH);
        assert_eq!(args.output, None);
        assert!(!args.json);
    } else {
        panic!("expected Commands::All");
    }

    // 3b. --json flag
    let cli = Cli::try_parse_from(["kokorin", "all", "--prompt", "p", "--json"])
        .expect("all with --json should parse");
    if let Commands::All(args) = cli.command {
        assert!(args.json);
    } else {
        panic!("expected Commands::All");
    }

    // 4. serve
    let cli = Cli::try_parse_from([
        "kokorin",
        "serve",
        "--listen",
        "0.0.0.0:8080",
        "--config",
        "custom_config.toml",
    ])
    .expect("serve should parse");

    assert_eq!(
        cli.command,
        Commands::Serve(ServeArgs {
            listen: Some("0.0.0.0:8080".to_string()),
            config: Some(PathBuf::from("custom_config.toml")),
            static_dir: None,
            log_requests: false,
            data_dir: PathBuf::from(DEFAULT_DATA_DIR),
        })
    );

    // 5. lora flag on all / denoise
    let cli = Cli::try_parse_from([
        "kokorin",
        "all",
        "--prompt",
        "anime character",
        "--lora",
        "data/models/test.safetensors:0.8",
    ])
    .expect("all with --lora should parse");

    if let Commands::All(args) = cli.command {
        assert_eq!(args.lora, vec!["data/models/test.safetensors:0.8"]);
    } else {
        panic!("expected Commands::All");
    }
}

#[test]
fn test_cli_default_values() {
    // Denoise defaults
    let cli = Cli::try_parse_from(["kokorin", "denoise"]).expect("denoise with defaults");
    if let Commands::Denoise(args) = cli.command {
        assert_eq!(args.steps, DEFAULT_STEPS);
        assert_eq!(args.steps, 40);
        assert_eq!(args.seed, None);
        assert_eq!(args.preview_every, None);
        assert_eq!(args.yield_every, None);
        assert_eq!(args.height, DEFAULT_HEIGHT);
        assert_eq!(args.height, 832);
        assert_eq!(args.width, DEFAULT_WIDTH);
        assert_eq!(args.width, 1216);
        assert_eq!(args.output, None);
        assert_eq!(args.data_dir, PathBuf::from(DEFAULT_DATA_DIR));
        assert_eq!(args.config, None);
    } else {
        panic!("expected Commands::Denoise");
    }

    // Serve defaults: --listen/--static-dir absent → None → config/static
    // defaults apply at serve time (config [server].listen, "web/dist").
    // Request logging defaults to silent (--log-requests absent).
    let cli = Cli::try_parse_from(["kokorin", "serve"]).expect("serve with defaults");
    if let Commands::Serve(args) = cli.command {
        assert_eq!(args.listen, None);
        assert_eq!(args.static_dir, None);
        assert_eq!(args.config, None);
        assert!(!args.log_requests);
    } else {
        panic!("expected Commands::Serve");
    }

    // Embed defaults
    let cli = Cli::try_parse_from(["kokorin", "embed", "--prompt", "test prompt"])
        .expect("embed with prompt");
    if let Commands::Embed(args) = cli.command {
        assert_eq!(args.prompt, "test prompt");
        assert_eq!(args.data_dir, PathBuf::from(DEFAULT_DATA_DIR));
        assert!(args.refs.is_empty());
        assert_eq!(args.config, None);
    } else {
        panic!("expected Commands::Embed");
    }

    // Migrate defaults.
    let cli = Cli::try_parse_from(["kokorin", "migrate"]).expect("migrate with defaults");
    if let Commands::Migrate(args) = cli.command {
        assert_eq!(args.data_dir, PathBuf::from(DEFAULT_DATA_DIR));
        assert_eq!(args.outputs_dir, PathBuf::from("kokorin/outputs"));
        assert!(!args.keep_originals);
    } else {
        panic!("expected Commands::Migrate");
    }
}

#[test]
fn test_cli_config_flag_across_all_commands() {
    // Custom --config must parse across every subcommand.
    let cli = Cli::try_parse_from([
        "kokorin",
        "embed",
        "--prompt",
        "prompt text",
        "--config",
        "/custom/config.toml",
    ])
    .expect("parse embed with config");

    if let Commands::Embed(args) = cli.command {
        assert_eq!(args.config, Some(PathBuf::from("/custom/config.toml")));
    } else {
        panic!("expected Commands::Embed");
    }

    let cli = Cli::try_parse_from(["kokorin", "denoise", "--config", "/custom/config.toml"])
        .expect("parse denoise with config");

    if let Commands::Denoise(args) = cli.command {
        assert_eq!(args.config, Some(PathBuf::from("/custom/config.toml")));
    } else {
        panic!("expected Commands::Denoise");
    }

    let cli = Cli::try_parse_from([
        "kokorin",
        "all",
        "--prompt",
        "prompt text",
        "--config",
        "/custom/config.toml",
    ])
    .expect("parse all with config");

    if let Commands::All(args) = cli.command {
        assert_eq!(args.config, Some(PathBuf::from("/custom/config.toml")));
    } else {
        panic!("expected Commands::All");
    }
}
