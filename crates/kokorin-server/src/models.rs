//! Data models and parameter validation for HTTP requests.

use crate::error::ServerError;
use axum::extract::{FromRequest, Multipart, Request};
use axum::http::header::CONTENT_TYPE;
use axum::Json;
use serde::{Deserialize, Serialize};
use serde_json::Value;
use std::io::Cursor;

pub const RESOLUTION_MULTIPLE: u32 = 32;
pub const MIN_SIDE: u32 = 256;
pub const MAX_SIDE: u32 = 2048;
pub const MAX_REFS: usize = 10;
pub const MIN_STEPS: u32 = 1;
pub const MAX_STEPS: u32 = 150;
pub const MIN_CFG: f32 = 1.0;
pub const MAX_CFG: f32 = 8.0;
/// Preview cadence lower bound (0 = off; the final step is always saved).
pub const MIN_PREVIEW_EVERY: u32 = 0;
/// Preview cadence upper bound (mirrors `kokorin_config::MAX_PREVIEW_EVERY`).
pub const MAX_PREVIEW_EVERY: u32 = 100;
/// Prompt cap in UTF-8 bytes (the check measures `str::len()`, i.e. bytes).
pub const MAX_PROMPT_CHARS: usize = 4000;

/// Hard cap on the `POST /api/generate` request body (JSON part plus up to 10
/// reference uploads). References are validated in memory before any bytes hit
/// the disk, so the cap bounds server memory per request.
pub const MAX_UPLOAD_BODY_BYTES: usize = 64 * 1024 * 1024;

pub const DEFAULT_HEIGHT: u32 = 832;
pub const DEFAULT_WIDTH: u32 = 1216;
pub const DEFAULT_STEPS: u32 = 40;
pub const DEFAULT_SEED: u64 = 123;
pub const DEFAULT_CFG: f32 = 1.0;

fn default_height() -> u32 {
    DEFAULT_HEIGHT
}
fn default_width() -> u32 {
    DEFAULT_WIDTH
}
fn default_steps() -> u32 {
    DEFAULT_STEPS
}
fn default_cfg() -> f32 {
    DEFAULT_CFG
}

/// Request payload for `POST /api/generate`.
#[derive(Clone, Debug, PartialEq, Serialize, Deserialize)]
pub struct GenerateRequest {
    pub prompt: String,
    #[serde(default)]
    pub negative_prompt: Option<String>,
    #[serde(default = "default_height")]
    pub height: u32,
    #[serde(default = "default_width")]
    pub width: u32,
    #[serde(default = "default_steps")]
    pub steps: u32,
    #[serde(default)]
    pub seed: Option<u64>,
    #[serde(default = "default_cfg")]
    pub true_cfg_scale: f32,
    /// Preview cadence for this job (0 = off); `None` falls back to
    /// `runtime.preview_every` from the server config.
    #[serde(default)]
    pub preview_every: Option<u32>,
    /// Client-supplied reference paths. Only kept for wire compatibility with
    /// the JSON request schema: it must stay EMPTY — actual reference
    /// images travel as multipart `ref` file parts (see [`GeneratePayload`]).
    #[serde(default)]
    pub refs: Vec<String>,
}

impl Default for GenerateRequest {
    fn default() -> Self {
        Self {
            prompt: String::new(),
            negative_prompt: None,
            height: DEFAULT_HEIGHT,
            width: DEFAULT_WIDTH,
            steps: DEFAULT_STEPS,
            seed: None,
            true_cfg_scale: DEFAULT_CFG,
            preview_every: None,
            refs: Vec::new(),
        }
    }
}

/// Parsed body of `POST /api/generate`: either a plain JSON request
/// (`application/json`, no reference uploads) or a `multipart/form-data` body
/// holding one `request` JSON part plus 0..=10 repeatable `ref` file parts.
#[derive(Debug)]
pub enum GeneratePayload {
    Json(GenerateRequest),
    Multipart {
        request: GenerateRequest,
        /// Raw reference-image bytes, in the order the parts appeared.
        refs: Vec<Vec<u8>>,
    },
}

impl GeneratePayload {
    /// The request parameters carried by either body form.
    pub fn request(&self) -> &GenerateRequest {
        match self {
            GeneratePayload::Json(req) => req,
            GeneratePayload::Multipart { request, .. } => request,
        }
    }

    /// Reference-image byte buffers (empty for the JSON body form).
    pub fn refs(&self) -> &[Vec<u8>] {
        match self {
            GeneratePayload::Json(_) => &[],
            GeneratePayload::Multipart { refs, .. } => refs,
        }
    }
}

impl<S> FromRequest<S> for GeneratePayload
where
    S: Send + Sync,
{
    type Rejection = ServerError;

    async fn from_request(req: Request, state: &S) -> Result<Self, Self::Rejection> {
        let content_type = req
            .headers()
            .get(CONTENT_TYPE)
            .and_then(|value| value.to_str().ok())
            .unwrap_or("")
            .to_ascii_lowercase();

        if content_type.starts_with("multipart/form-data") {
            Self::from_multipart(req, state).await
        } else if content_type.starts_with("application/json") {
            let Json(req): Json<GenerateRequest> =
                Json::from_request(req, state).await.map_err(|rejection| {
                    ServerError::ParamError(format!("invalid JSON body: {rejection}"))
                })?;
            Ok(GeneratePayload::Json(req))
        } else {
            Err(ServerError::ParamError(format!(
                "unsupported Content-Type '{content_type}': use application/json or \
                 multipart/form-data"
            )))
        }
    }
}

impl GeneratePayload {
    async fn from_multipart<S>(req: Request, state: &S) -> Result<Self, ServerError>
    where
        S: Send + Sync,
    {
        let mut multipart = Multipart::from_request(req, state)
            .await
            .map_err(|e| ServerError::ParamError(format!("invalid multipart body: {e}")))?;

        let mut request: Option<GenerateRequest> = None;
        let mut refs: Vec<Vec<u8>> = Vec::new();

        while let Some(field) = multipart
            .next_field()
            .await
            .map_err(|e| ServerError::ParamError(format!("invalid multipart body: {e}")))?
        {
            match field.name() {
                Some("request") => {
                    if request.is_some() {
                        return Err(ServerError::ParamError(
                            "duplicate 'request' part in multipart body".to_string(),
                        ));
                    }
                    let bytes = field.bytes().await.map_err(|e| {
                        ServerError::ParamError(format!("cannot read 'request' part: {e}"))
                    })?;
                    let value: Value = serde_json::from_slice(&bytes).map_err(|e| {
                        ServerError::ParamError(format!(
                            "'request' part must hold a JSON GenerateRequest: {e}"
                        ))
                    })?;
                    request = Some(serde_json::from_value(value).map_err(|e| {
                        ServerError::ParamError(format!(
                            "'request' part is not a valid GenerateRequest: {e}"
                        ))
                    })?);
                }
                Some("ref") => {
                    if refs.len() >= MAX_REFS {
                        return Err(ServerError::ParamError(format!(
                            "max {MAX_REFS} reference images allowed"
                        )));
                    }
                    let bytes = field.bytes().await.map_err(|e| {
                        ServerError::ParamError(format!("cannot read 'ref' part: {e}"))
                    })?;
                    refs.push(bytes.to_vec());
                }
                // Unknown parts are ignored for forward compatibility.
                _ => {}
            }
        }

        let request = request.ok_or_else(|| {
            ServerError::ParamError(
                "multipart body requires a 'request' part holding the JSON GenerateRequest"
                    .to_string(),
            )
        })?;

        Ok(GeneratePayload::Multipart { request, refs })
    }
}

/// Validates that `bytes` is a decodable png, jpeg, or webp image by checking
/// the format the `image` crate detects from the magic bytes. The bytes are
/// never re-encoded: what is uploaded is written verbatim.
pub fn validate_ref_image_format(bytes: &[u8]) -> Result<(), ServerError> {
    let detected = image::ImageReader::new(Cursor::new(bytes))
        .with_guessed_format()
        .map_err(|e| ServerError::ParamError(format!("reference image is unreadable: {e}")))?
        .format();
    match detected {
        Some(image::ImageFormat::Png)
        | Some(image::ImageFormat::Jpeg)
        | Some(image::ImageFormat::WebP) => Ok(()),
        other => Err(ServerError::ParamError(format!(
            "reference image must be png, jpeg, or webp (detected {})",
            other
                .map(|format| format!("{format:?}").to_lowercase())
                .unwrap_or_else(|| "nothing".to_string())
        ))),
    }
}

/// Progress state of an active or finished job.
///
/// `status` uses the server job vocabulary: `queued | encoding | running |
/// decoding | saving | done | cancelled | failed` (plus `idle` from
/// `GET /api/job` when no job has been submitted yet). The trailing fields are
/// additive extensions over the core job-status vocabulary.
#[derive(Clone, Debug, PartialEq, Eq, Serialize, Deserialize)]
pub struct JobProgress {
    pub job_id: String,
    pub status: String,
    pub step: u32,
    pub total_steps: u32,
    pub preview_url: Option<String>,
    /// Coarse pipeline phase: `embed | denoise | decode | save`.
    #[serde(default)]
    pub phase: Option<String>,
    /// Failure message when `status` is `failed` (or `cancelled`).
    #[serde(default)]
    pub error: Option<String>,
    /// Actual seed the job runs with — including randomly resolved seeds.
    #[serde(default)]
    pub seed: Option<u64>,
}

/// Hardware telemetry metrics returned by `GET /api/metrics`.
#[derive(Clone, Debug, PartialEq, Serialize, Deserialize, Default)]
pub struct MetricsResponse {
    pub gpu_busy_percent: Option<u32>,
    pub vram_used_bytes: Option<u64>,
    pub ram_used_bytes: Option<u64>,
    pub temperature_c: Option<f32>,
    pub power_w: Option<f32>,
}

/// Validates parameters for generation according to `params.py` rules.
pub fn validate_generate_request(req: &GenerateRequest) -> Result<(), ServerError> {
    // 1. Prompt bounds (measured in UTF-8 bytes, matching `params.py`'s
    // byte-oriented check on the wire format).
    if req.prompt.len() > MAX_PROMPT_CHARS {
        return Err(ServerError::ParamError(format!(
            "prompt exceeds max length of {MAX_PROMPT_CHARS} bytes"
        )));
    }

    // 2. Height validation
    if req.height < MIN_SIDE || req.height > MAX_SIDE {
        return Err(ServerError::ParamError(format!(
            "height ({}) must be between {MIN_SIDE} and {MAX_SIDE}",
            req.height
        )));
    }
    if !req.height.is_multiple_of(RESOLUTION_MULTIPLE) {
        return Err(ServerError::ParamError(format!(
            "height ({}) must be a multiple of {RESOLUTION_MULTIPLE}",
            req.height
        )));
    }

    // 3. Width validation
    if req.width < MIN_SIDE || req.width > MAX_SIDE {
        return Err(ServerError::ParamError(format!(
            "width ({}) must be between {MIN_SIDE} and {MAX_SIDE}",
            req.width
        )));
    }
    if !req.width.is_multiple_of(RESOLUTION_MULTIPLE) {
        return Err(ServerError::ParamError(format!(
            "width ({}) must be a multiple of {RESOLUTION_MULTIPLE}",
            req.width
        )));
    }

    // 4. Steps validation
    if req.steps < MIN_STEPS || req.steps > MAX_STEPS {
        return Err(ServerError::ParamError(format!(
            "steps ({}) must be between {MIN_STEPS} and {MAX_STEPS}",
            req.steps
        )));
    }

    // 5. Reference images validation
    if req.refs.len() > MAX_REFS {
        return Err(ServerError::ParamError(format!(
            "max {MAX_REFS} reference images allowed, got {}",
            req.refs.len()
        )));
    }

    // 6. Seed validation (if specified)
    if let Some(seed) = req.seed {
        if seed > kokorin_config::MAX_SEED as u64 {
            return Err(ServerError::ParamError(format!(
                "seed ({seed}) must be between 0 and {}",
                kokorin_config::MAX_SEED
            )));
        }
    }

    // 7. Preview cadence validation (when present; None = config default).
    // Lower bound is 0 and u32 is unsigned, so only the upper bound applies.
    if let Some(preview_every) = req.preview_every {
        if preview_every > MAX_PREVIEW_EVERY {
            return Err(ServerError::ParamError(format!(
                "preview_every ({preview_every}) must be between {MIN_PREVIEW_EVERY} and \
                 {MAX_PREVIEW_EVERY} (0 = off)"
            )));
        }
    }

    // 8. CFG and negative prompt validation
    if req.true_cfg_scale < MIN_CFG || req.true_cfg_scale > MAX_CFG {
        return Err(ServerError::ParamError(format!(
            "true_cfg_scale ({}) must be between {MIN_CFG} and {MAX_CFG}",
            req.true_cfg_scale
        )));
    }
    if req.true_cfg_scale > 1.0 {
        let has_neg = req
            .negative_prompt
            .as_deref()
            .map(|s| !s.trim().is_empty())
            .unwrap_or(false);
        if !has_neg {
            return Err(ServerError::ParamError(
                "true_cfg_scale > 1.0 requires a non-empty negative_prompt".to_string(),
            ));
        }
    }

    Ok(())
}
