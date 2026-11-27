use std::path::Path;

use crate::error::ConfigError;
use crate::schema::*;

impl Config {
    /// Re-check every validation rule against this (already parsed) config.
    ///
    /// All violations are collected into a single message joined with "; "
    /// so the user sees everything at once.
    pub fn validate(&self) -> Result<(), ConfigError> {
        let mut errors: Vec<String> = Vec::new();
        self.validate_weight_paths(&mut errors);
        self.validate_runtime(&mut errors);
        self.validate_lora(&mut errors);
        self.validate_memory(&mut errors);
        self.validate_server(&mut errors);
        if errors.is_empty() {
            Ok(())
        } else {
            Err(ConfigError::Validation(errors.join("; ")))
        }
    }

    /// All weight paths must be non-empty and absolute. Existence is checked
    /// later at model load time; this layer validates syntax and path format.
    fn validate_weight_paths(&self, errors: &mut Vec<String>) {
        check_path("models.dit.path", &self.models.dit.path, errors);
        check_path(
            "models.text_encoder.lm",
            &self.models.text_encoder.lm,
            errors,
        );
        check_path(
            "models.text_encoder.mmproj",
            &self.models.text_encoder.mmproj,
            errors,
        );
        check_path("models.vae.path", &self.models.vae.path, errors);
        for (i, lora) in self.lora.iter().enumerate() {
            check_path(&format!("lora[{i}].path"), &lora.path, errors);
        }
    }

    /// Validates runtime parameters including resolution, steps, seed, and dispatch knobs.
    fn validate_runtime(&self, errors: &mut Vec<String>) {
        let rt = &self.runtime;

        for (field, side) in [("runtime.height", rt.height), ("runtime.width", rt.width)] {
            if !(MIN_SIDE..=MAX_SIDE).contains(&side) {
                errors.push(format!(
                    "{field} must be in [{MIN_SIDE}, {MAX_SIDE}] (got {side})"
                ));
            } else if side % RESOLUTION_MULTIPLE != 0 {
                errors.push(format!(
                    "{field} must be a multiple of {RESOLUTION_MULTIPLE} (VAE /16 x patch 2) (got {side})"
                ));
            }
        }

        if !(MIN_STEPS..=MAX_STEPS).contains(&rt.steps) {
            errors.push(format!(
                "runtime.steps must be in [{MIN_STEPS}, {MAX_STEPS}] (got {})",
                rt.steps
            ));
        }

        if let Some(seed) = rt.seed {
            if !(0..=MAX_SEED).contains(&seed) {
                errors.push(format!(
                    "runtime.seed must be in [0, {MAX_SEED}] (got {seed})"
                ));
            }
        }

        if !(MIN_CFG..=MAX_CFG).contains(&rt.true_cfg_scale) {
            errors.push(format!(
                "runtime.true_cfg_scale must be in [{MIN_CFG}, {MAX_CFG}] (got {})",
                rt.true_cfg_scale
            ));
        } else if rt.true_cfg_scale > MIN_CFG && rt.negative_prompt.trim().is_empty() {
            errors.push(format!(
                "runtime.true_cfg_scale > {MIN_CFG} requires a non-empty runtime.negative_prompt"
            ));
        }

        if !(MIN_PREVIEW_EVERY..=MAX_PREVIEW_EVERY).contains(&rt.preview_every) {
            errors.push(format!(
                "runtime.preview_every must be in [{MIN_PREVIEW_EVERY}, {MAX_PREVIEW_EVERY}] \
                 (0 = off, the final step is always saved) (got {})",
                rt.preview_every
            ));
        }

        if !OUTPUT_RESOLUTIONS.contains(&rt.output_resolution) {
            errors.push(format!(
                "runtime.output_resolution must be one of {OUTPUT_RESOLUTIONS:?} (got {})",
                rt.output_resolution
            ));
        }

        // The GPU vision tower requires the HIP backend.
        if rt.vision_backend == VisionBackend::Gpu && rt.backend != Backend::Hip {
            errors.push(format!(
                "runtime.vision_backend = \"gpu\" requires runtime.backend = \"hip\" (got {:?})",
                rt.backend
            ));
        }

        // Tiling and execution bounds. Reject values that would break dispatch.
        if rt.band_rows < 1 {
            errors.push(format!(
                "runtime.band_rows must be >= 1 (got {})",
                rt.band_rows
            ));
        }
        if rt.tile_cols < 0 {
            errors.push(format!(
                "runtime.tile_cols must be >= 0 (0 = full-width band) (got {})",
                rt.tile_cols
            ));
        }
        if rt.yield_every < 0 {
            errors.push(format!(
                "runtime.yield_every must be >= 0 (0 = disabled / unlimited) (got {})",
                rt.yield_every
            ));
        }
    }

    fn validate_lora(&self, errors: &mut Vec<String>) {
        for (i, lora) in self.lora.iter().enumerate() {
            if !(0.0..=2.0).contains(&lora.strength) {
                errors.push(format!(
                    "lora[{i}].strength must be in [0.0, 2.0] (got {})",
                    lora.strength
                ));
            }
        }
    }

    /// Memory bounds validation. Rejects physically invalid values
    /// (negative budgets, zero chunk rows, NaN, or non-finite values).
    fn validate_memory(&self, errors: &mut Vec<String>) {
        let mem = &self.memory;
        // Reject NaN and infinity for all f64 budgets.
        if !mem.max_ram_gib.is_finite() || mem.max_ram_gib <= 0.0 {
            errors.push(format!(
                "memory.max_ram_gib must be > 0 and finite (hard host-RAM cap) (got {})",
                mem.max_ram_gib
            ));
        }
        for (field, value) in [
            ("memory.ram_cache_gib", mem.ram_cache_gib),
            ("memory.headroom_gib", mem.headroom_gib),
            ("memory.gate_margin_gib", mem.gate_margin_gib),
        ] {
            if !value.is_finite() || value < 0.0 {
                errors.push(format!("{field} must be >= 0 and finite (got {value})"));
            }
        }
        if mem.fill_chunk_rows < 1 {
            errors.push(format!(
                "memory.fill_chunk_rows must be >= 1 (got {})",
                mem.fill_chunk_rows
            ));
        }
    }

    fn validate_server(&self, errors: &mut Vec<String>) {
        if self.server.embed_cache_max_entries < 0 {
            errors.push(format!(
                "server.embed_cache_max_entries must be >= 0 (got {})",
                self.server.embed_cache_max_entries
            ));
        }
    }
}

/// Names the field and value in every path rejection.
pub(crate) fn check_path(field: &str, path: &str, errors: &mut Vec<String>) {
    if path.trim().is_empty() {
        errors.push(format!("{field} must be a non-empty path (got {path:?})"));
    } else if !Path::new(path).is_absolute() {
        errors.push(format!("{field} must be an absolute path (got {path:?})"));
    }
}
