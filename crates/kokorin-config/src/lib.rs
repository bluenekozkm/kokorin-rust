//! Configuration schema, loading, and validation for Kokorin.

pub mod error;
pub mod schema;
pub mod validate;

use std::path::Path;
use std::str::FromStr;

pub use error::ConfigError;
pub use schema::*;

/// Parse and validate a TOML string (`Config::from_str`).
impl FromStr for Config {
    type Err = ConfigError;

    fn from_str(s: &str) -> Result<Self, ConfigError> {
        let config: Self = toml::from_str(s)?;
        config.validate()?;
        Ok(config)
    }
}

impl Config {
    /// Read, parse and validate the configuration file at `path`.
    pub fn load(path: &Path) -> Result<Self, ConfigError> {
        let contents = std::fs::read_to_string(path).map_err(|source| ConfigError::Io {
            path: path.to_path_buf(),
            source,
        })?;
        Self::from_str(&contents)
    }
}

// ---------------------------------------------------------------------------
// Tests
// ---------------------------------------------------------------------------

#[cfg(test)]
mod tests {
    use super::*;

    /// Minimal valid config: only the required weight paths; everything else
    /// comes from defaults. `runtime_extra` appends [runtime] keys in tests.
    fn minimal_toml(runtime_extra: &str) -> String {
        format!(
            "[models.dit]\n\
             path = \"/models/dit.gguf\"\n\
             \n\
             [models.text_encoder]\n\
             lm = \"/models/lm.gguf\"\n\
             mmproj = \"/models/mmproj.gguf\"\n\
             \n\
             [models.vae]\n\
             path = \"/models/vae.safetensors\"\n\
             \n\
             [runtime]\n\
             {runtime_extra}\n"
        )
    }

    /// Assert the config is rejected and the message names `needle`.
    fn rejects(toml: &str, needle: &str) {
        let err = Config::from_str(toml).expect_err("config must be rejected");
        let msg = err.to_string();
        assert!(
            msg.contains(needle),
            "error message {msg:?} does not mention {needle:?}"
        );
    }

    #[test]
    fn test_constants_match_expected() {
        assert_eq!(RESOLUTION_MULTIPLE, 32);
        assert_eq!(MIN_SIDE, 256);
        assert_eq!(MAX_SIDE, 2048);
        assert_eq!(MIN_STEPS, 1);
        assert_eq!(MAX_STEPS, 150);
        assert_eq!(MIN_CFG, 1.0);
        assert_eq!(MAX_CFG, 8.0);
        assert_eq!(MIN_PREVIEW_EVERY, 0);
        assert_eq!(MAX_PREVIEW_EVERY, 100);
        assert_eq!(MAX_SEED, 4_294_967_295);
        assert_eq!(MAX_REFS, 10);
        assert_eq!(DEFAULT_EMBED_CACHE_MAX_ENTRIES, 24);
        assert_eq!(OUTPUT_RESOLUTIONS, [512, 768, 1024, 1280, 1536]);
    }

    #[test]
    fn minimal_config_parses_with_defaults() {
        let cfg = Config::from_str(&minimal_toml("")).expect("minimal config must parse");

        assert_eq!(cfg.models.dit.path, "/models/dit.gguf");
        assert_eq!(cfg.models.dit.quant, Quant::Auto);
        assert_eq!(cfg.models.text_encoder.lm, "/models/lm.gguf");
        assert_eq!(cfg.models.text_encoder.mmproj, "/models/mmproj.gguf");
        assert_eq!(cfg.models.text_encoder.quant, Quant::Auto);
        assert_eq!(cfg.models.vae.path, "/models/vae.safetensors");

        assert!(cfg.lora.is_empty());

        // [memory] defaults
        assert_eq!(cfg.memory.max_ram_gib, 26.0);
        assert_eq!(cfg.memory.ram_cache_gib, 10.0);
        assert_eq!(cfg.memory.headroom_gib, 4.0);
        assert_eq!(cfg.memory.gate_margin_gib, 1.0);
        assert_eq!(cfg.memory.fill_chunk_rows, 16384);
        assert_eq!(cfg.memory.prefetch, Prefetch::Auto);
        assert_eq!(cfg.memory.dit_weight_residency, DitWeightResidency::Auto);

        // [server] defaults
        assert_eq!(cfg.server.listen, "127.0.0.1:7860");
        assert_eq!(cfg.server.embed_cache_max_entries, 24);

        // [runtime] defaults
        assert_eq!(cfg.runtime.backend, Backend::Hip);
        assert_eq!(cfg.runtime.steps, 40);
        assert_eq!(cfg.runtime.seed, None);
        assert_eq!(cfg.runtime.height, 832);
        assert_eq!(cfg.runtime.width, 1216);
        assert_eq!(cfg.runtime.true_cfg_scale, 1.0);
        assert_eq!(cfg.runtime.negative_prompt, "");
        assert!(cfg.runtime.use_kv_cache);
        assert_eq!(cfg.runtime.kv_cache_storage, KvCacheStorage::Device);
        assert_eq!(cfg.runtime.output_resolution, 1024);
        assert_eq!(cfg.runtime.preview_every, 0);
        assert_eq!(cfg.runtime.decode, DecodeMode::GpuBanded);
        assert_eq!(cfg.runtime.ref_encode_backend, RefEncodeBackend::GpuBanded);
        assert_eq!(cfg.runtime.vision_backend, VisionBackend::Gpu);
        assert_eq!(cfg.runtime.band_rows, 32);
        assert_eq!(cfg.runtime.tile_cols, 0);
        assert_eq!(cfg.runtime.yield_every, 4);
    }

    #[test]
    fn full_config_with_every_key_parses() {
        let cfg = Config::from_str(
            r#"
            [models.dit]
            path = "/models/dit-q8.gguf"
            quant = "q8_0"

            [models.text_encoder]
            lm = "/models/lm.gguf"
            mmproj = "/models/mmproj.gguf"
            quant = "bf16"

            [models.vae]
            path = "/models/vae.safetensors"

            [[lora]]
            path = "/lora/pose.gguf"
            strength = 0.8
            targets = "default"

            [[lora]]
            path = "/lora/style.gguf"
            strength = 1.2

            [memory]
            max_ram_gib = 24.0
            ram_cache_gib = 8.0
            headroom_gib = 3.5
            gate_margin_gib = 1.5
            fill_chunk_rows = 8192
            prefetch = "on"
            dit_weight_residency = "q8"

            [server]
            listen = "0.0.0.0:8000"
            embed_cache_max_entries = 48

            [runtime]
            backend = "vulkan"
            steps = 60
            seed = 42
            height = 1024
            width = 768
            true_cfg_scale = 1.0
            negative_prompt = "lowres, bad anatomy"
            use_kv_cache = false
            output_resolution = 768
            preview_every = 5
            decode = "cpu-fp32"
            ref_encode_backend = "cpu-fp32"
            vision_backend = "cpu"
            band_rows = 16
            tile_cols = 128
            yield_every = 2
            "#,
        )
        .expect("full config must parse");

        assert_eq!(cfg.models.dit.quant, Quant::Q8_0);
        assert_eq!(cfg.models.text_encoder.quant, Quant::Bf16);
        assert_eq!(cfg.lora.len(), 2);
        assert!(cfg.lora[0].targets.is_default());
        assert_eq!(cfg.lora[1].strength, 1.2);
        assert_eq!(cfg.lora[1].targets, LoraTargets::Default("default".into()));
        assert!(cfg.lora[1].targets.is_default());
        assert_eq!(cfg.lora[1].targets.patterns(), None);
        assert_eq!(cfg.memory.prefetch, Prefetch::On);
        assert_eq!(cfg.memory.dit_weight_residency, DitWeightResidency::Q8);
        assert_eq!(cfg.server.listen, "0.0.0.0:8000");
        assert_eq!(cfg.server.embed_cache_max_entries, 48);
        assert_eq!(cfg.runtime.backend, Backend::Vulkan);
        assert_eq!(cfg.runtime.seed, Some(42));
        assert_eq!(cfg.runtime.decode, DecodeMode::CpuFp32);
        assert_eq!(cfg.runtime.ref_encode_backend, RefEncodeBackend::CpuFp32);
        assert_eq!(cfg.runtime.vision_backend, VisionBackend::Cpu);
        assert_eq!(cfg.runtime.tile_cols, 128);
    }

    #[test]
    fn resolution_range_and_multiple_are_enforced() {
        rejects(&minimal_toml("height = 224"), "runtime.height");
        rejects(&minimal_toml("height = 2080"), "runtime.height");
        rejects(&minimal_toml("width = 1217"), "runtime.width");
        rejects(&minimal_toml("width = 4096"), "runtime.width");
        // 833 is in range but not a multiple of 32.
        rejects(&minimal_toml("height = 833"), "runtime.height");
        // The boundary values themselves are valid.
        assert!(Config::from_str(&minimal_toml("height = 256")).is_ok());
        assert!(Config::from_str(&minimal_toml("height = 2048")).is_ok());
        assert!(Config::from_str(&minimal_toml("width = 2048")).is_ok());
    }

    #[test]
    fn steps_bounds_are_enforced() {
        rejects(&minimal_toml("steps = 0"), "runtime.steps");
        rejects(&minimal_toml("steps = 151"), "runtime.steps");
        assert!(Config::from_str(&minimal_toml("steps = 1")).is_ok());
        assert!(Config::from_str(&minimal_toml("steps = 150")).is_ok());
    }

    #[test]
    fn seed_range_is_enforced() {
        rejects(&minimal_toml("seed = -1"), "runtime.seed");
        rejects(&minimal_toml("seed = 4294967296"), "runtime.seed");
        assert!(Config::from_str(&minimal_toml("seed = 4294967295")).is_ok());
    }

    #[test]
    fn cfg_range_is_enforced() {
        rejects(
            &minimal_toml("true_cfg_scale = 0.5"),
            "runtime.true_cfg_scale",
        );
        rejects(
            &minimal_toml("true_cfg_scale = 9.0"),
            "runtime.true_cfg_scale",
        );
    }

    #[test]
    fn cfg_above_one_requires_negative_prompt() {
        rejects(
            &minimal_toml("true_cfg_scale = 4.0"),
            "requires a non-empty runtime.negative_prompt",
        );
        assert!(Config::from_str(&minimal_toml(
            "true_cfg_scale = 4.0\nnegative_prompt = \"lowres\""
        ))
        .is_ok());
        // At exactly 1.0 (no CFG) the config parses, with or without a negative prompt.
        assert!(Config::from_str(&minimal_toml("true_cfg_scale = 1.0")).is_ok());
        assert!(Config::from_str(&minimal_toml(
            "true_cfg_scale = 1.0\nnegative_prompt = \"lowres\""
        ))
        .is_ok());
    }

    #[test]
    fn preview_every_bounds_are_enforced() {
        rejects(&minimal_toml("preview_every = -1"), "runtime.preview_every");
        rejects(
            &minimal_toml("preview_every = 101"),
            "runtime.preview_every",
        );
        assert!(Config::from_str(&minimal_toml("preview_every = 0")).is_ok());
        assert!(Config::from_str(&minimal_toml("preview_every = 100")).is_ok());
    }

    #[test]
    fn output_resolution_whitelist_is_enforced() {
        rejects(
            &minimal_toml("output_resolution = 640"),
            "runtime.output_resolution",
        );
        for res in OUTPUT_RESOLUTIONS {
            assert!(Config::from_str(&minimal_toml(&format!("output_resolution = {res}"))).is_ok());
        }
    }

    #[test]
    fn weight_paths_must_be_absolute_and_non_empty() {
        rejects(
            &minimal_toml("").replacen("/models/dit.gguf", "relative/dit.gguf", 1),
            "models.dit.path",
        );
        rejects(
            &minimal_toml("").replacen("/models/lm.gguf", "", 1),
            "models.text_encoder.lm",
        );
        rejects(
            &minimal_toml("").replacen("/models/mmproj.gguf", "./mmproj.gguf", 1),
            "models.text_encoder.mmproj",
        );
        rejects(
            &minimal_toml("").replacen("/models/vae.safetensors", "", 1),
            "models.vae.path",
        );
    }

    #[test]
    fn lora_path_and_strength_are_validated() {
        let with_lora = |lora_body: &str| format!("{}\n[[lora]]\n{lora_body}\n", minimal_toml(""));
        rejects(
            &with_lora("path = \"relative/lora.gguf\"\nstrength = 0.8"),
            "lora[0].path",
        );
        rejects(
            &with_lora("path = \"/lora/pose.gguf\"\nstrength = 2.5"),
            "lora[0].strength",
        );
        rejects(
            &with_lora("path = \"/lora/pose.gguf\"\nstrength = -0.1"),
            "lora[0].strength",
        );
        // 0.0 and 2.0 are the inclusive bounds; targets defaults to "default".
        let cfg = Config::from_str(&with_lora("path = \"/lora/pose.gguf\"\nstrength = 2.0"))
            .expect("strength 2.0 must be accepted");
        assert!(cfg.lora[0].targets.is_default());
        assert_eq!(cfg.lora[0].targets.patterns(), None);
        // A second entry is indexed correctly in the message.
        rejects(
            &format!(
                "{}\n[[lora]]\npath = \"/lora/a.gguf\"\nstrength = 0.5\n\n[[lora]]\npath = \"/lora/b.gguf\"\nstrength = 9.9\n",
                minimal_toml("")
            ),
            "lora[1].strength",
        );
    }

    #[test]
    fn lora_targets_accept_string_and_array_forms() {
        let with_lora = |lora_body: &str| format!("{}\n[[lora]]\n{lora_body}\n", minimal_toml(""));

        // Array form: explicit target pattern list.
        let array_form = with_lora(
            "path = \"/lora/pose.gguf\"\n\
             strength = 0.8\n\
             targets = [\"transformer_blocks.*.attn.to_q\", \"transformer_blocks.*.attn.to_k\"]",
        );
        let cfg = Config::from_str(&array_form).expect("array targets must parse");
        assert!(!cfg.lora[0].targets.is_default());
        let expected = [
            "transformer_blocks.*.attn.to_q".to_string(),
            "transformer_blocks.*.attn.to_k".to_string(),
        ];
        assert_eq!(cfg.lora[0].targets.patterns(), Some(expected.as_slice()));

        // Round trip: serialization writes the array back verbatim and the
        // re-parsed config is identical.
        let serialized = toml::to_string(&cfg).expect("config must serialize");
        assert!(
            serialized.contains("transformer_blocks.*.attn.to_q"),
            "serialized config lost the target list: {serialized}"
        );
        let reparsed = Config::from_str(&serialized).expect("serialized config must re-parse");
        assert_eq!(reparsed.lora[0].targets, cfg.lora[0].targets);

        // String form: the special "default" set.
        let string_form =
            with_lora("path = \"/lora/pose.gguf\"\nstrength = 0.5\ntargets = \"default\"");
        let cfg = Config::from_str(&string_form).expect("string targets must parse");
        assert!(cfg.lora[0].targets.is_default());
        assert_eq!(cfg.lora[0].targets.patterns(), None);
    }

    #[test]
    fn memory_bounds_are_enforced() {
        rejects(
            &minimal_toml("").replace("[runtime]", "[memory]\nmax_ram_gib = 0.0\n\n[runtime]"),
            "memory.max_ram_gib",
        );
        rejects(
            &minimal_toml("").replace("[runtime]", "[memory]\nfill_chunk_rows = 0\n\n[runtime]"),
            "memory.fill_chunk_rows",
        );
        rejects(
            &minimal_toml("").replace("[runtime]", "[memory]\ngate_margin_gib = -1.0\n\n[runtime]"),
            "memory.gate_margin_gib",
        );
    }

    #[test]
    fn dit_weight_residency_accepts_only_the_three_variants() {
        let set = |v: &str| {
            minimal_toml("").replace(
                "[runtime]",
                &format!("[memory]\ndit_weight_residency = \"{v}\"\n\n[runtime]"),
            )
        };
        assert!(matches!(
            Config::from_str(&set("q6")).expect_err("unknown variant must fail parse"),
            ConfigError::Parse(_)
        ));
        for v in ["auto", "q8", "bf16"] {
            let cfg = Config::from_str(&set(v)).expect("valid variant must parse");
            match v {
                "auto" => assert_eq!(cfg.memory.dit_weight_residency, DitWeightResidency::Auto),
                "q8" => assert_eq!(cfg.memory.dit_weight_residency, DitWeightResidency::Q8),
                _ => assert_eq!(cfg.memory.dit_weight_residency, DitWeightResidency::Bf16),
            }
        }
    }

    #[test]
    fn kv_cache_storage_accepts_only_the_two_variants() {
        let cfg = Config::from_str(&minimal_toml("kv_cache_storage = \"host_pinned\""))
            .expect("host_pinned must parse");
        assert_eq!(cfg.runtime.kv_cache_storage, KvCacheStorage::HostPinned);

        let cfg = Config::from_str(&minimal_toml("kv_cache_storage = \"device\""))
            .expect("device must parse");
        assert_eq!(cfg.runtime.kv_cache_storage, KvCacheStorage::Device);

        assert!(matches!(
            Config::from_str(&minimal_toml("kv_cache_storage = \"mmap\""))
                .expect_err("unknown variant must fail parse"),
            ConfigError::Parse(_)
        ));
    }

    #[test]
    fn non_finite_memory_budgets_are_rejected() {
        let set_memory = |body: &str| {
            minimal_toml("").replace("[runtime]", &format!("[memory]\n{body}\n\n[runtime]"))
        };
        rejects(&set_memory("max_ram_gib = inf"), "memory.max_ram_gib");
        rejects(&set_memory("max_ram_gib = -inf"), "memory.max_ram_gib");
        rejects(&set_memory("max_ram_gib = nan"), "memory.max_ram_gib");
        rejects(&set_memory("ram_cache_gib = inf"), "memory.ram_cache_gib");
        rejects(&set_memory("headroom_gib = nan"), "memory.headroom_gib");
        rejects(
            &set_memory("gate_margin_gib = -inf"),
            "memory.gate_margin_gib",
        );
    }

    #[test]
    fn decode_knob_bounds_are_enforced() {
        rejects(&minimal_toml("band_rows = 0"), "runtime.band_rows");
        rejects(&minimal_toml("tile_cols = -1"), "runtime.tile_cols");
        rejects(&minimal_toml("yield_every = -1"), "runtime.yield_every");
        assert!(Config::from_str(&minimal_toml("yield_every = 0")).is_ok());
    }

    #[test]
    fn vision_backend_is_kebab_and_gpu_requires_hip() {
        let cfg = Config::from_str(&minimal_toml("")).expect("default must parse");
        assert_eq!(cfg.runtime.vision_backend, VisionBackend::Gpu);

        let set = |v: &str| minimal_toml(&format!("vision_backend = \"{v}\""));
        assert_eq!(
            Config::from_str(&set("cpu"))
                .expect("cpu must parse")
                .runtime
                .vision_backend,
            VisionBackend::Cpu
        );
        let gpu_hip = Config::from_str(&set("gpu")).expect("gpu + hip must parse");
        let serialized = toml::to_string(&gpu_hip).expect("config must serialize");
        assert!(
            serialized.contains("vision_backend = \"gpu\""),
            "{serialized}"
        );
        assert_eq!(Config::from_str(&serialized).expect("re-parse"), gpu_hip);

        let vulkan = minimal_toml("backend = \"vulkan\"\nvision_backend = \"gpu\"");
        rejects(&vulkan, "runtime.vision_backend");
        rejects(&vulkan, "runtime.backend");
        assert!(Config::from_str(&minimal_toml(
            "backend = \"vulkan\"\nvision_backend = \"cpu\""
        ))
        .is_ok());

        assert!(matches!(
            Config::from_str(&set("cuda")).expect_err("unknown variant must fail parse"),
            ConfigError::Parse(_)
        ));
    }

    #[test]
    fn embed_cache_max_entries_rejects_negatives() {
        let toml = minimal_toml("").replace(
            "[runtime]",
            "[server]\nembed_cache_max_entries = -1\n\n[runtime]",
        );
        rejects(&toml, "server.embed_cache_max_entries");
    }

    #[test]
    fn enum_string_round_trips() {
        let cfg = Config::from_str(
            r#"
            [models.dit]
            path = "/m/d.gguf"
            quant = "q4_k_m"

            [models.text_encoder]
            lm = "/m/l.gguf"
            mmproj = "/m/m.gguf"
            quant = "q5_k_m"

            [models.vae]
            path = "/m/v.safetensors"

            [memory]
            prefetch = "off"
            dit_weight_residency = "bf16"

            [runtime]
            backend = "vulkan"
            decode = "gpu-banded"
            ref_encode_backend = "cpu-fp32"
            vision_backend = "cpu"
            "#,
        )
        .expect("enum strings must parse");
        assert_eq!(cfg.models.dit.quant, Quant::Q4_K_M);
        assert_eq!(cfg.models.text_encoder.quant, Quant::Q5_K_M);
        assert_eq!(cfg.memory.prefetch, Prefetch::Off);
        assert_eq!(cfg.memory.dit_weight_residency, DitWeightResidency::Bf16);
        assert_eq!(cfg.runtime.backend, Backend::Vulkan);
        assert_eq!(cfg.runtime.decode, DecodeMode::GpuBanded);
        assert_eq!(cfg.runtime.ref_encode_backend, RefEncodeBackend::CpuFp32);
        assert_eq!(cfg.runtime.vision_backend, VisionBackend::Cpu);

        let serialized = toml::to_string(&cfg).expect("config must serialize");
        assert!(serialized.contains("q4_k_m"), "{serialized}");
        assert!(serialized.contains("q5_k_m"), "{serialized}");
        assert!(serialized.contains("off"), "{serialized}");
        assert!(serialized.contains("vulkan"), "{serialized}");
        assert!(serialized.contains("gpu-banded"), "{serialized}");
        assert!(serialized.contains("cpu-fp32"), "{serialized}");
        assert!(serialized.contains("cpu"), "{serialized}");

        assert_eq!(Config::from_str(&serialized).expect("re-parse"), cfg);
    }

    #[test]
    fn invalid_toml_is_a_parse_error_not_a_panic() {
        for broken in [
            "this is [not toml",
            "[models.dit\npath = \"/x\"",
            "[runtime]\nsteps = \"many\"",
            "models = 3",
        ] {
            let err = Config::from_str(broken).expect_err("broken TOML must be rejected");
            assert!(
                matches!(err, ConfigError::Parse(_)),
                "expected a parse error for {broken:?}, got {err:?}"
            );
            assert!(err.to_string().contains("config parse error"));
        }
    }

    #[test]
    fn missing_required_field_is_reported() {
        let err = Config::from_str("[models.dit]\npath = \"/m/d.gguf\"\n")
            .expect_err("missing text_encoder/vae must be rejected");
        assert!(err.to_string().contains("text_encoder"), "{err}");
    }

    #[test]
    fn load_reports_missing_file_as_io_error() {
        let path = Path::new("/nonexistent/kokorin/config-does-not-exist.toml");
        let err = Config::load(path).expect_err("missing file must be an error");
        assert!(matches!(err, ConfigError::Io { .. }), "{err:?}");
        assert!(err.to_string().contains("config-does-not-exist.toml"));
    }

    #[test]
    fn committed_config_example_parses_and_validates() {
        let path = Path::new(env!("CARGO_MANIFEST_DIR")).join("../../config.example.toml");
        let cfg = Config::load(&path).expect("config.example.toml must stay valid");
        assert_eq!(cfg.runtime.height, 832);
        assert_eq!(cfg.runtime.width, 1216);
        assert_eq!(cfg.runtime.steps, 40);
        assert_eq!(cfg.runtime.decode, DecodeMode::GpuBanded);
        assert_eq!(cfg.memory.max_ram_gib, 26.0);
        assert_eq!(cfg.server.embed_cache_max_entries, 24);
        assert_eq!(cfg.lora.len(), 1);
        assert_eq!(cfg.lora[0].strength, 0.8);
    }
}
