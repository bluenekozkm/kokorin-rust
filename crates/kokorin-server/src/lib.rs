//! HTTP server and API endpoints for the Kokorin playground.

pub mod error;
pub mod logging;
pub mod metrics;
pub mod models;
pub mod path_guard;
pub mod router;
pub mod serve;
pub mod worker;

pub use error::ServerError;
pub use metrics::{read_system_metrics, read_system_metrics_default};
pub use models::{
    validate_generate_request, validate_ref_image_format, GeneratePayload, GenerateRequest,
    JobProgress, MetricsResponse, DEFAULT_CFG, DEFAULT_HEIGHT, DEFAULT_SEED, DEFAULT_STEPS,
    DEFAULT_WIDTH, MAX_CFG, MAX_PREVIEW_EVERY, MAX_PROMPT_CHARS, MAX_REFS, MAX_SIDE, MAX_STEPS,
    MAX_UPLOAD_BODY_BYTES, MIN_CFG, MIN_PREVIEW_EVERY, MIN_SIDE, MIN_STEPS, RESOLUTION_MULTIPLE,
};
pub use path_guard::sanitize_and_resolve_path;
pub use router::{build_router, AppState, AppStateInner, ENDPOINT_LIST};
pub use serve::{serve, serve_blocking, serve_on_listener};
pub use worker::{JobExecutor, JobStatus, PipelineExecutor, SpawnedJob};
