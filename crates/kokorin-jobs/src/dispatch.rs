//! End-to-end job dispatcher: routes empty-refs jobs through the staged
//! text-to-image path and 1..=10-ref jobs through the edit route.
//!
//! A pure router: each route owns its plan, its rig, and its stage-2 wiring.

use kokorin_config::Config;

use crate::edit::run_edit_job;
use crate::error::JobError;
use crate::events::JobHooks;
use crate::params::GenerationJobParams;
use crate::t2i::run_t2i_job;

/// Default location of the runtime data directory (embed cache,
/// job history). The CLI's `--output-dir` default mirrors this value.
pub const DEFAULT_DATA_DIR: &str = "kokorin/data";

/// Full two-stage pipeline executed sequentially: Stage 1 (embed) then Stage
/// 2 (denoise), decided by the job's references.
///
/// Empty refs → [`run_t2i_job`] (the staged t2i chain `embed → denoise →
/// decode`). 1..=10 refs → [`run_edit_job`] (the edit chain: embed →
/// ref-encode on the gpu-banded knob → denoise → decode, with VAE-encoded
/// reference latents prepended to the target latents).
pub fn run_generation_job(
    params: &GenerationJobParams,
    config: &Config,
    hooks: &JobHooks,
) -> Result<(), JobError> {
    if params.refs.is_empty() {
        run_t2i_job(params, config, hooks)
    } else {
        run_edit_job(&params.to_edit_params(), config, hooks)?;
        Ok(())
    }
}
