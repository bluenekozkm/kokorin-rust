//! Argument-mapping tests: the CLI's only remaining logic is converting clap
//! argument structs onto `kokorin_jobs` parameter types; the execution itself
//! is tested in the `kokorin-jobs` crate.

use std::path::PathBuf;
use std::sync::Arc;

use kokorin_cli::{
    denoise_params, embed_params, generation_params, AllArgs, DenoiseArgs, EmbedArgs,
    DEFAULT_DATA_DIR,
};
use kokorin_store::Store;

fn test_store() -> Arc<Store> {
    let dir = tempfile::tempdir().expect("tempdir");
    // Leak the tempdir so the store keeps its sqlite handle for the test.
    let store = Arc::new(Store::open(dir.path().to_path_buf()).expect("store"));
    std::mem::forget(dir);
    store
}

#[test]
fn test_embed_args_map_onto_embed_job_params() {
    let args = EmbedArgs {
        prompt: "prompt text".to_string(),
        negative_prompt: Some("blurry".to_string()),
        refs: vec![PathBuf::from("a.png"), PathBuf::from("b.png")],
        data_dir: PathBuf::from("custom/data"),
        config: None,
    };

    let params = embed_params(&args, test_store());
    assert_eq!(params.prompt, "prompt text");
    assert_eq!(params.negative_prompt.as_deref(), Some("blurry"));
    assert_eq!(
        params.refs,
        vec![PathBuf::from("a.png"), PathBuf::from("b.png")]
    );
}

#[test]
fn test_denoise_args_map_onto_denoise_job_params() {
    let args = DenoiseArgs {
        data_dir: PathBuf::from("custom/data"),
        cache_key: Some("v4::pos::abc::1024::p".to_string()),
        negative_cache_key: Some("v4::neg::xyz::1024::n".to_string()),
        negative_prompt: Some("blurry".to_string()),
        true_cfg_scale: Some(4.0),
        prompt: Some("prompt text".to_string()),
        steps: 30,
        seed: Some(42),
        height: 768,
        width: 640,
        output: Some(PathBuf::from("out.png")),
        config: None,
        preview_every: Some(5),
        yield_every: Some(2),
        lora: Vec::new(),
    };

    let params = denoise_params(&args, test_store());
    assert_eq!(params.cache_key.as_deref(), Some("v4::pos::abc::1024::p"));
    assert_eq!(
        params.negative_cache_key.as_deref(),
        Some("v4::neg::xyz::1024::n")
    );
    assert_eq!(params.negative_prompt.as_deref(), Some("blurry"));
    assert_eq!(params.true_cfg_scale, Some(4.0));
    assert_eq!(params.prompt.as_deref(), Some("prompt text"));
    assert_eq!(params.steps, 30);
    assert_eq!(params.seed, Some(42));
    assert_eq!(params.height, 768);
    assert_eq!(params.width, 640);
    assert_eq!(params.output, Some(PathBuf::from("out.png")));
    assert_eq!(params.preview_every, Some(5));
    assert_eq!(params.yield_every, Some(2));

    let defaults = denoise_params(
        &DenoiseArgs {
            data_dir: PathBuf::from(DEFAULT_DATA_DIR),
            cache_key: None,
            negative_cache_key: None,
            negative_prompt: None,
            true_cfg_scale: None,
            prompt: None,
            steps: 40,
            seed: None,
            height: 832,
            width: 1216,
            output: None,
            config: None,
            preview_every: None,
            yield_every: None,
            lora: Vec::new(),
        },
        test_store(),
    );
    assert_eq!(defaults.output, None);
    assert_eq!(defaults.preview_every, None);
    assert_eq!(defaults.yield_every, None);
}

#[test]
fn test_all_args_map_onto_generation_job_params() {
    let args = AllArgs {
        prompt: "scenic landscape".to_string(),
        negative_prompt: Some("blurry".to_string()),
        true_cfg_scale: Some(4.0),
        refs: vec![PathBuf::from("ref.png")],
        steps: 50,
        seed: Some(7),
        height: 512,
        width: 512,
        output: Some(PathBuf::from("out.png")),
        data_dir: PathBuf::from("custom/data"),
        config: None,
        preview_every: Some(1),
        yield_every: None,
        json: false,
        lora: Vec::new(),
    };

    let params = generation_params(&args, test_store());
    assert_eq!(params.prompt, "scenic landscape");
    assert_eq!(params.negative_prompt.as_deref(), Some("blurry"));
    assert_eq!(params.true_cfg_scale, Some(4.0));
    assert_eq!(params.refs, vec![PathBuf::from("ref.png")]);
    assert_eq!(params.steps, 50);
    assert_eq!(params.seed, Some(7));
    assert_eq!(params.height, 512);
    assert_eq!(params.width, 512);
    assert_eq!(params.output, Some(PathBuf::from("out.png")));
    assert_eq!(params.preview_every, Some(1));
    assert_eq!(params.yield_every, None);

    // Empty refs is the staged text-to-image routing signal.
    let mut text_only = args.clone();
    text_only.refs = vec![];
    assert!(generation_params(&text_only, test_store()).refs.is_empty());

    // The CLI's data-dir default is aliased from the job core.
    assert_eq!(DEFAULT_DATA_DIR, "kokorin/data");
}
