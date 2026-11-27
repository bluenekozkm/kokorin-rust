//! API routes, handlers, and AppState for the Kokorin playground server.

use crate::error::ServerError;
use crate::metrics;
use crate::models::{
    validate_generate_request, validate_ref_image_format, GeneratePayload, MAX_REFS,
    MAX_UPLOAD_BODY_BYTES,
};
use crate::worker::{job_progress, spawn_job, JobStatus, PipelineExecutor, SpawnedJob};
use axum::body::Body;
use axum::extract::{DefaultBodyLimit, Path, State};
use axum::http::{header, HeaderValue, StatusCode};
use axum::response::{IntoResponse, Response};
use axum::routing::{get, post};
use axum::{Json, Router};
use kokorin_config::Config;
use kokorin_config::{Backend, DecodeMode, Quant, VisionBackend};
use kokorin_jobs::GenerationJobParams;
use kokorin_pipeline::CancelToken;
use kokorin_store::{JobRow, Store, StoreError};
use serde_json::json;
use std::io::Write;
use std::path::PathBuf;
use std::sync::{Arc, Mutex};
use std::time::{Instant, SystemTime, UNIX_EPOCH};
use tokio_util::io::ReaderStream;

/// Complete list of the server's endpoints.
pub const ENDPOINT_LIST: [(&str, &str); 11] = [
    ("GET", "/api/config"),
    ("GET", "/api/metrics"),
    ("GET", "/api/job"),
    ("GET", "/api/history"),
    ("GET", "/api/library"),
    ("GET", "/api/library/zip"),
    ("GET", "/api/previews/{job_id}"),
    ("GET", "/api/refs/{job_id}"),
    ("GET", "/image/{job_id}/{*file}"),
    ("POST", "/api/generate"),
    ("POST", "/api/cancel"),
];

/// Shared mutable server state: the current/last job's progress plus the
/// runtime data store (all runtime data — embed
/// cache, uploads, outputs, previews, job history — lives in the store rooted
/// at `data_dir`).
#[derive(Debug)]
pub struct AppStateInner {
    pub is_busy: bool,
    pub current_job_id: Option<String>,
    pub current_step: u32,
    pub total_steps: u32,
    pub cancel_token: CancelToken,
    /// Runtime data store: SQLite metadata + content-addressed file blobs.
    pub store: Arc<Store>,
    /// Runtime data root; the zip archive's temp file lives here.
    pub data_dir: PathBuf,
    /// Status of the current/last job (rendered as "idle" while no job ran).
    pub status: JobStatus,
    /// Coarse pipeline phase: `embed | denoise | decode | save`.
    pub phase: Option<String>,
    /// Failure message of the last job (failed/cancelled).
    pub error: Option<String>,
    /// Actual seed the current/last job runs with.
    pub seed: Option<u64>,
    /// Relative URL of the most recent preview PNG.
    pub preview_url: Option<String>,
    /// Content hash of the current job's output PNG (set by the `Output`
    /// job event).
    pub output_sha: Option<String>,
    /// Submit time of the current job (duration measurement).
    pub started_at: Option<Instant>,
    /// Wall-clock duration of the last job in milliseconds.
    pub duration_ms: Option<u128>,
    /// Start of the currently open pipeline phase (phase-duration ledger).
    /// `None` before the first phase event and after the terminal `Done`
    /// marker.
    pub phase_started_at: Option<Instant>,
    /// Closed pipeline phases in order as `(phase, duration_ms)` — logged as
    /// a one-line summary when the job settles, so the slowest stage is
    /// visible without re-reading the whole log.
    pub phase_durations_ms: Vec<(String, u128)>,
}

impl AppStateInner {
    pub fn new(store: Arc<Store>, data_dir: PathBuf) -> Self {
        Self {
            is_busy: false,
            current_job_id: None,
            current_step: 0,
            total_steps: 0,
            cancel_token: CancelToken::new(),
            store,
            data_dir,
            // Meaningless while `current_job_id` is None: /api/job renders
            // "idle" for a server that has not run a job yet.
            status: JobStatus::Queued,
            phase: None,
            error: None,
            seed: None,
            preview_url: None,
            output_sha: None,
            started_at: None,
            duration_ms: None,
            phase_started_at: None,
            phase_durations_ms: Vec::new(),
        }
    }

    /// Triggers cooperative cancellation of the running job.
    pub fn cancel_current_job(&self) {
        self.cancel_token.cancel();
    }
}

#[derive(Clone)]
pub struct AppState {
    pub inner: Arc<Mutex<AppStateInner>>,
    /// Loaded server config; every job receives a clone as its snapshot.
    pub config: Arc<Config>,
    /// Job execution strategy — the real pipeline in production, stubs in
    /// tests (see `worker::JobExecutor`).
    pub executor: Arc<dyn crate::worker::JobExecutor>,
}

impl std::fmt::Debug for AppState {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        f.debug_struct("AppState")
            .field("inner", &self.inner)
            .field("config", &self.config)
            .field("executor", &"<dyn JobExecutor>")
            .finish()
    }
}

impl AppState {
    /// Production state: runs the shared kokorin-jobs pipeline over the
    /// runtime store rooted at `data_dir`.
    pub fn new(data_dir: PathBuf, config: Config) -> Result<Self, ServerError> {
        Self::with_executor(data_dir, config, Arc::new(PipelineExecutor))
    }

    /// Test/injection state with a custom [`crate::worker::JobExecutor`].
    pub fn with_executor(
        data_dir: PathBuf,
        config: Config,
        executor: Arc<dyn crate::worker::JobExecutor>,
    ) -> Result<Self, ServerError> {
        let store = Arc::new(
            Store::open(data_dir.clone())
                .map_err(|e| ServerError::Internal(format!("cannot open data store: {e}")))?,
        );
        Ok(Self {
            inner: Arc::new(Mutex::new(AppStateInner::new(store, data_dir))),
            config: Arc::new(config),
            executor,
        })
    }
}

// ---------------------------------------------------------------------------
// Handlers
// ---------------------------------------------------------------------------

/// Basename of a weight path for API responses. Never falls back to the full
/// path: the API must not leak absolute filesystem locations (kokorin
/// weights policy), so a degenerate path (e.g. "/") renders as an empty name.
fn base_name(path: &str) -> String {
    std::path::Path::new(path)
        .file_name()
        .map(|name| name.to_string_lossy().to_string())
        .unwrap_or_default()
}

/// Wire name of a backend (`hip` | `vulkan`); shared with the serve startup
/// log line.
pub(crate) fn backend_str(backend: Backend) -> &'static str {
    match backend {
        Backend::Hip => "hip",
        Backend::Vulkan => "vulkan",
    }
}

fn decode_str(decode: DecodeMode) -> &'static str {
    match decode {
        DecodeMode::GpuBanded => "gpu-banded",
        DecodeMode::CpuFp32 => "cpu-fp32",
    }
}

/// Wire name of a vision backend (`gpu` | `cpu`); matches the kebab config
/// spellings.
fn vision_backend_str(vision_backend: VisionBackend) -> &'static str {
    match vision_backend {
        VisionBackend::Gpu => "gpu",
        VisionBackend::Cpu => "cpu",
    }
}

fn quant_str(quant: Quant) -> &'static str {
    match quant {
        Quant::Auto => "auto",
        Quant::Bf16 => "bf16",
        Quant::Q8_0 => "q8_0",
        Quant::Q6_K => "q6_k",
        Quant::Q5_K_M => "q5_k_m",
        Quant::Q4_K_M => "q4_k_m",
    }
}

/// Echoes the loaded server config for the SPA. Weight paths appear as
/// basenames only — never absolute filesystem locations.
async fn handle_config(State(state): State<AppState>) -> impl IntoResponse {
    let config = &state.config;
    Json(json!({
        "status": "ok",
        "backend": backend_str(config.runtime.backend),
        "default_steps": config.runtime.steps,
        "default_resolution": [config.runtime.height, config.runtime.width],
        "output_resolution": config.runtime.output_resolution,
        "preview_every": config.runtime.preview_every,
        "decode": decode_str(config.runtime.decode),
        "vision_backend": vision_backend_str(config.runtime.vision_backend),
        "yield_every": config.runtime.yield_every,
        "use_kv_cache": config.runtime.use_kv_cache,
        "models": {
            "dit": {
                "name": base_name(&config.models.dit.path),
                "quant": quant_str(config.models.dit.quant),
            },
            "text_encoder": {
                "lm": base_name(&config.models.text_encoder.lm),
                "mmproj": base_name(&config.models.text_encoder.mmproj),
                "quant": quant_str(config.models.text_encoder.quant),
            },
            "vae": base_name(&config.models.vae.path),
        },
        "lora_count": config.lora.len(),
    }))
}

/// Best-effort GPU/RAM telemetry read straight from Linux sysfs/procfs.
async fn handle_metrics() -> impl IntoResponse {
    Json(metrics::read_system_metrics_default())
}

async fn handle_job(State(state): State<AppState>) -> impl IntoResponse {
    let inner = state.inner.lock().unwrap();
    Json(job_progress(&inner))
}

/// Newest `MAX_HISTORY_ROWS` settled jobs, newest first, read from the
/// store's `job` table on demand.
const MAX_HISTORY_ROWS: usize = 100;

/// Reads job rows, degrading to an empty list on a store error (history is
/// telemetry, never a fail-loud config/weights read).
fn list_jobs_or_empty(store: &Store, limit: usize) -> Vec<JobRow> {
    store.list_jobs(limit).unwrap_or_else(|err| {
        tracing::warn!(error = %err, "failed to read job history");
        Vec::new()
    })
}

/// JSON view of one stored job row — the same field names as the retired
/// `history.json` records. `output_url` is derived from the stored output
/// digest and only points at a still-present file.
fn record_json(store: &Store, job: &JobRow) -> serde_json::Value {
    let output_url = job
        .output_sha
        .as_deref()
        .filter(|sha| store.file_exists(sha))
        .map(|_| format!("/image/{}/output.png", job.job_id));
    json!({
        "job_id": job.job_id,
        "prompt": job.prompt,
        "negative_prompt": job.negative_prompt,
        "seed": job.seed,
        "steps": job.steps,
        "height": job.height,
        "width": job.width,
        "refs": job.refs,
        "status": job.status,
        "error": job.error,
        "created_at": job.created_at,
        "duration_ms": job.duration_ms,
        "output_url": output_url,
    })
}

async fn handle_history(State(state): State<AppState>) -> impl IntoResponse {
    let store = state.inner.lock().unwrap().store.clone();
    let jobs = list_jobs_or_empty(&store, 30);
    let history: Vec<serde_json::Value> = jobs.iter().map(|job| record_json(&store, job)).collect();
    Json(json!({
        "history": history,
    }))
}

/// Library entries derived from the stored jobs whose output PNG is still in
/// the store, newest first.
async fn handle_library(State(state): State<AppState>) -> impl IntoResponse {
    let store = state.inner.lock().unwrap().store.clone();
    let library: Vec<serde_json::Value> = list_jobs_or_empty(&store, MAX_HISTORY_ROWS)
        .iter()
        .filter(|record| record.status == "done")
        .filter(|record| {
            record
                .output_sha
                .as_deref()
                .is_some_and(|sha| store.file_exists(sha)) // deleted outputs drop out of the library
        })
        .map(|record| {
            json!({
                "job_id": record.job_id,
                "url": format!("/image/{}/output.png", record.job_id),
                "width": record.width,
                "height": record.height,
                "seed": record.seed,
                "created_at": record.created_at,
                "prompt": record.prompt,
            })
        })
        .collect();
    Json(json!({
        "library": library,
    }))
}

/// Total input-bytes cap for the library zip: entries are skipped once the
/// running total would exceed 2 GiB (PNGs are stored deflate-compressed, so
/// input size ≈ output size; this bounds both the zip file and its latency).
const MAX_ZIP_INPUT_BYTES: u64 = 2 * 1024 * 1024 * 1024;

/// Streams a zip of every completed-and-existing output PNG as
/// `<job_id>.png`.
///
/// The archive is built into a temp file under `data_dir` on the blocking
/// thread pool (simpler and bounded-memory versus streaming into the response
/// body), then served from an open `tokio::fs::File` whose directory entry is
/// unlinked immediately: POSIX keeps the inode alive while the handle is open,
/// so the bytes stream completely while no temp file is ever observable in
/// `data_dir` — even if the client disconnects mid-download.
/// Unique-enough suffix for server-internal temp file names: unix
/// milliseconds (fresh per request in practice) plus a process-wide
/// monotonically increasing counter, so two archives built within the same
/// millisecond — or after a clock rollback — can never collide. The random
/// tail guards against residue from a crashed prior process with identical
/// timestamp+counter.
static ZIP_TMP_COUNTER: std::sync::atomic::AtomicU64 = std::sync::atomic::AtomicU64::new(0);

fn new_library_zip_tmp_name() -> String {
    let millis = SystemTime::now()
        .duration_since(UNIX_EPOCH)
        .map(|d| d.as_millis())
        .unwrap_or(0);
    let seq = ZIP_TMP_COUNTER.fetch_add(1, std::sync::atomic::Ordering::Relaxed);
    format!(
        "library-{millis:016x}-{seq:04x}-{:08x}.zip.tmp",
        fastrand::u32(..)
    )
}

async fn handle_library_zip(State(state): State<AppState>) -> Result<Response, ServerError> {
    let data_dir = { state.inner.lock().unwrap().data_dir.clone() };
    let store = state.inner.lock().unwrap().store.clone();

    let mut entries: Vec<(String, PathBuf)> = Vec::new();
    let mut total_bytes = 0u64;
    for record in list_jobs_or_empty(&store, MAX_HISTORY_ROWS) {
        if record.status != "done" {
            continue;
        }
        let Some(sha) = record.output_sha.as_deref() else {
            continue;
        };
        let Ok(path) = store.path_of(sha) else {
            continue; // deleted output
        };
        let Ok(meta) = std::fs::metadata(&path) else {
            continue; // deleted output
        };
        if !meta.is_file() || total_bytes + meta.len() > MAX_ZIP_INPUT_BYTES {
            continue;
        }
        total_bytes += meta.len();
        entries.push((format!("{}.png", record.job_id), path));
    }

    std::fs::create_dir_all(&data_dir)
        .map_err(|e| ServerError::Internal(format!("cannot create data dir: {e}")))?;
    let tmp_path = data_dir.join(new_library_zip_tmp_name());
    // The archive build copies up to MAX_ZIP_INPUT_BYTES (2 GiB) of PNG data
    // through blocking std I/O — far too much work for a tokio worker thread,
    // so it runs on the blocking pool.
    let write_result = tokio::task::spawn_blocking({
        let tmp_path = tmp_path.clone();
        move || build_library_zip(&entries, &tmp_path)
    })
    .await
    .map_err(|e| ServerError::Internal(format!("library zip task panicked: {e}")))?;
    if let Err(err) = write_result {
        if let Err(io_err) = std::fs::remove_file(&tmp_path) {
            if io_err.kind() != std::io::ErrorKind::NotFound {
                tracing::warn!(
                    path = %tmp_path.display(),
                    error = %io_err,
                    "cannot remove failed library zip temp file"
                );
            }
        }
        return Err(ServerError::Internal(format!(
            "cannot build library zip: {err}"
        )));
    }

    let zip_file = tokio::fs::File::open(&tmp_path)
        .await
        .map_err(|e| ServerError::Internal(format!("cannot open library zip: {e}")))?;
    let zip_len = match zip_file.metadata().await {
        Ok(meta) => meta.len(),
        Err(err) => {
            tracing::warn!(
                error = %err,
                "cannot stat library zip; serving without a content-length"
            );
            0
        }
    };
    // Unlink now: the open handle streams the contents, the name is gone.
    if let Err(io_err) = std::fs::remove_file(&tmp_path) {
        tracing::warn!(
            path = %tmp_path.display(),
            error = %io_err,
            "cannot unlink library zip temp file"
        );
    }

    let stream = ReaderStream::with_capacity(zip_file, 64 * 1024);
    let mut response = Response::new(Body::from_stream(stream));
    *response.status_mut() = StatusCode::OK;
    let headers = response.headers_mut();
    headers.insert(
        header::CONTENT_TYPE,
        HeaderValue::from_static("application/zip"),
    );
    headers.insert(
        header::CONTENT_DISPOSITION,
        HeaderValue::from_static("attachment; filename=\"kokorin-library.zip\""),
    );
    headers.insert(
        header::CONTENT_LENGTH,
        HeaderValue::from(zip_len), // u64 → HeaderValue (decimal string)
    );
    Ok(response)
}

/// Writes `<entries>` as a deflate zip archive to `path` (blocking I/O).
fn build_library_zip(entries: &[(String, PathBuf)], path: &PathBuf) -> std::io::Result<()> {
    let file = std::fs::File::create(path)?;
    let mut zip = zip::ZipWriter::new(std::io::BufWriter::new(file));
    let options = zip::write::SimpleFileOptions::default()
        .compression_method(zip::CompressionMethod::Deflated);
    for (name, source) in entries {
        let mut png = std::fs::File::open(source)?;
        zip.start_file(name, options)
            .map_err(|e| std::io::Error::other(format!("zip entry {name}: {e}")))?;
        std::io::copy(&mut png, &mut zip)?;
    }
    let writer = zip
        .finish()
        .map_err(|e| std::io::Error::other(format!("zip finish: {e}")))?;
    writer.into_inner()?.flush()?;
    Ok(())
}

/// Lists the stored preview digests of `job_id` as URLs through the `/image`
/// route (`/image/<job_id>/previews/step_NNN.png`, step names 1-based as
/// before). A job may legitimately have no previews yet (or preview_every=0).
async fn handle_previews(
    Path(job_id): Path<String>,
    State(state): State<AppState>,
) -> Result<impl IntoResponse, ServerError> {
    let store = state.inner.lock().unwrap().store.clone();
    let previews = list_job_preview_urls(&store, &job_id)?;
    Ok(Json(json!({
        "job_id": job_id,
        "previews": previews,
    })))
}

fn list_job_preview_urls(store: &Store, job_id: &str) -> Result<Vec<String>, ServerError> {
    if !valid_job_id(job_id) {
        return Err(ServerError::NotFound(format!("unknown job: {job_id}")));
    }
    let rows = store
        .list_job_previews(job_id)
        .map_err(|e| ServerError::Internal(e.to_string()))?;
    Ok(rows
        .into_iter()
        .map(|(step, _sha)| format!("/image/{job_id}/previews/step_{:03}.png", step + 1))
        .collect())
}

/// Lists the stored reference digests of `job_id` (in upload-index order) as
/// `/image/<job_id>/ref.png`-style URLs. A job without references has none.
///
/// References are ORDER-SENSITIVE (ref.png is the first reference,
/// `ref-NN.png` the NNth), so they are listed in upload index order, not
/// plain lexicographic order (`ref-02.png` sorts before `ref.png`
/// alphabetically).
async fn handle_refs(
    Path(job_id): Path<String>,
    State(state): State<AppState>,
) -> Result<impl IntoResponse, ServerError> {
    let store = state.inner.lock().unwrap().store.clone();
    if !valid_job_id(&job_id) {
        return Err(ServerError::NotFound(format!("unknown job: {job_id}")));
    }
    let rows = store
        .list_job_refs(&job_id)
        .map_err(|e| ServerError::Internal(e.to_string()))?;
    let refs: Vec<String> = rows
        .into_iter()
        .map(|(index, _sha)| format!("/image/{job_id}/{}", ref_file_name(index)))
        .collect();
    Ok(Json(json!({
        "job_id": job_id,
        "refs": refs,
    })))
}

/// Upload index of a reference file name: `ref.png` → 0 (first reference),
/// `ref-NN.png` → NN-1; unknown shapes sort last.
fn ref_index(name: &str) -> usize {
    let stem = name.strip_suffix(".png").unwrap_or(name);
    if stem == "ref" {
        return 0;
    }
    stem.strip_prefix("ref-")
        .and_then(|rest| rest.parse::<usize>().ok())
        .and_then(|n| n.checked_sub(1))
        .unwrap_or(usize::MAX)
}

/// Server-generated job ids are the only trusted key into the store; reject
/// anything that is not one instead of probing the database with it.
fn valid_job_id(job_id: &str) -> bool {
    !job_id.is_empty() && !job_id.contains('/') && !job_id.contains('\\') && !job_id.contains("..")
}

/// Serves one stored file under the requested job, resolving the URL shape
/// back to a content hash through the store: `output.png` → the job's output
/// digest, `previews/step_NNN.png` → the preview digest for step NNN-1,
/// `ref.png`/`ref-NN.png` → the reference digest at that upload index. The
/// job id is the only client-controlled input and never touches a filesystem
/// path; digests come from the database and are hex-validated before the
/// bucket path is built.
async fn handle_image(
    Path((job_id, file)): Path<(String, String)>,
    State(state): State<AppState>,
) -> Result<impl IntoResponse, ServerError> {
    let store = state.inner.lock().unwrap().store.clone();
    if !valid_job_id(&job_id) {
        return Err(ServerError::NotFound(format!(
            "file not found: {job_id}/{file}"
        )));
    }
    let sha = resolve_image_sha(&store, &job_id, &file)?;
    let bytes = store.read_file(&sha).map_err(|err| match err {
        StoreError::FileNotFound(_) => {
            ServerError::NotFound(format!("file not found: {job_id}/{file}"))
        }
        other => ServerError::Internal(other.to_string()),
    })?;
    Ok((StatusCode::OK, bytes))
}

/// Resolves `/image/<job_id>/<file>` to the stored content hash.
fn resolve_image_sha(store: &Store, job_id: &str, file: &str) -> Result<String, ServerError> {
    let internal = |e: StoreError| ServerError::Internal(e.to_string());
    let not_found = || ServerError::NotFound(format!("file not found: {job_id}/{file}"));

    if file == "output.png" {
        return store
            .job_output_sha(job_id)
            .map_err(internal)?
            .ok_or_else(not_found);
    }

    if let Some(rest) = file.strip_prefix("previews/") {
        let stem = rest.strip_suffix(".png").unwrap_or(rest);
        let Some(nn) = stem
            .strip_prefix("step_")
            .and_then(|n| n.parse::<usize>().ok())
        else {
            return Err(not_found());
        };
        let Some(step) = nn.checked_sub(1) else {
            return Err(not_found());
        };
        return store
            .list_job_previews(job_id)
            .map_err(internal)?
            .into_iter()
            .find(|(s, _sha)| *s == step)
            .map(|(_s, sha)| sha)
            .ok_or_else(not_found);
    }

    let index = ref_index(file);
    store
        .list_job_refs(job_id)
        .map_err(internal)?
        .into_iter()
        .find(|(i, _sha)| *i == index)
        .map(|(_i, sha)| sha)
        .ok_or_else(not_found)
}

/// Server-generated unique job id (`job_<unix_millis>_<random_hex>`); never
/// client-controlled, and every path derived from it still goes through the
/// traversal guard.
fn new_job_id() -> String {
    let millis = SystemTime::now()
        .duration_since(UNIX_EPOCH)
        .map(|d| d.as_millis())
        .unwrap_or(0);
    format!("job_{millis}_{:08x}", fastrand::u32(..))
}

/// Upload filename for the reference at `index` (0-based): `ref.png`,
/// `ref-02.png`, ..., `ref-NN.png`.
fn ref_file_name(index: usize) -> String {
    if index == 0 {
        "ref.png".to_string()
    } else {
        format!("ref-{:02}.png", index + 1)
    }
}

async fn handle_generate(
    State(state): State<AppState>,
    payload: GeneratePayload,
) -> Result<impl IntoResponse, ServerError> {
    let req = payload.request().clone();
    let ref_blobs = payload.refs();
    // Engine-level received line: the first log of a submission, visible even
    // with per-request HTTP logging silent (--log-requests off). A submission
    // that never reaches "job accepted" (validation / busy-slot rejection)
    // still shows here.
    tracing::info!(
        prompt_chars = req.prompt.chars().count(),
        steps = req.steps,
        height = req.height,
        width = req.width,
        refs = ref_blobs.len(),
        seed = ?req.seed,
        "generate request received"
    );

    // Request-shape rule first: actual reference images travel as multipart
    // `ref` file parts; client-supplied server paths are not accepted.
    if !req.refs.is_empty() {
        return Err(ServerError::ParamError(
            "reference images must be uploaded via multipart/form-data file parts named 'ref'; \
             a non-empty 'refs' list in the request JSON is not accepted"
                .to_string(),
        ));
    }
    validate_generate_request(&req)?;
    if ref_blobs.len() > MAX_REFS {
        return Err(ServerError::ParamError(format!(
            "max {MAX_REFS} reference images allowed, got {}",
            ref_blobs.len()
        )));
    }

    // Seed resolution: an explicit request seed wins; otherwise a random seed
    // is drawn HERE (not inside the job core) so the actual seed can be
    // reported in this response and observed via /api/job.
    let seed = req
        .seed
        .unwrap_or_else(|| fastrand::u64(0..=kokorin_config::MAX_SEED as u64));
    // Preview cadence: request value wins, else the config default.
    let preview_every = Some(
        req.preview_every
            .unwrap_or(state.config.runtime.preview_every as u32),
    );

    // Reserve the single job slot.
    let job_id;
    let store = {
        let mut inner = state.inner.lock().unwrap();
        if inner.is_busy {
            tracing::info!(
                in_flight_job_id = ?inner.current_job_id,
                "generate rejected: a job is already running"
            );
            return Err(ServerError::JobBusy);
        }
        job_id = new_job_id();
        inner.is_busy = true;
        inner.current_job_id = Some(job_id.clone());
        inner.current_step = 0;
        inner.total_steps = req.steps;
        inner.status = JobStatus::Queued;
        inner.phase = None;
        inner.error = None;
        inner.preview_url = None;
        inner.output_sha = None;
        inner.seed = Some(seed);
        inner.started_at = Some(Instant::now());
        inner.duration_ms = None;
        inner.phase_started_at = None;
        inner.phase_durations_ms = Vec::new();
        inner.cancel_token = CancelToken::new();
        inner.store.clone()
    };

    // Everything below can still fail (upload writes, store writes); on error
    // the reserved slot is released and the job's stored rows are removed
    // (the content-addressed files stay — other jobs may share them).
    let submit = || -> Result<(StatusCode, Json<serde_json::Value>), ServerError> {
        // Validate every reference format BEFORE storing any byte.
        let mut ref_paths = Vec::with_capacity(ref_blobs.len());
        for (index, bytes) in ref_blobs.iter().enumerate() {
            validate_ref_image_format(bytes)?;
            let sha = store.put_file(bytes, "png").map_err(|e| {
                ServerError::Internal(format!("cannot store reference upload: {e}"))
            })?;
            store.add_job_ref(&job_id, index, &sha).map_err(|e| {
                ServerError::Internal(format!("cannot record reference upload: {e}"))
            })?;
            ref_paths.push(store.path_of(&sha).map_err(|e| {
                ServerError::Internal(format!("cannot locate reference upload: {e}"))
            })?);
        }

        // Config snapshot for this job.
        let mut job_config = (*state.config).clone();
        job_config.runtime.true_cfg_scale = req.true_cfg_scale as f64;
        if let Some(ref neg) = req.negative_prompt {
            job_config.runtime.negative_prompt = neg.clone();
        }

        let params = GenerationJobParams {
            prompt: req.prompt.clone(),
            negative_prompt: req.negative_prompt.clone(),
            true_cfg_scale: Some(req.true_cfg_scale),
            refs: ref_paths,
            steps: req.steps,
            seed: Some(seed),
            height: req.height,
            width: req.width,
            output: None,
            preview_every,
            yield_every: None, // falls back to config.runtime.yield_every in the job core
            store: Arc::clone(&store),
        };

        spawn_job(
            &state,
            SpawnedJob {
                job_id: job_id.clone(),
                negative_prompt: req.negative_prompt.clone(),
                params,
                seed,
                config: job_config,
            },
        );

        Ok((
            StatusCode::ACCEPTED,
            Json(json!({
                "status": "accepted",
                "job_id": job_id,
                "seed": seed,
            })),
        ))
    };

    match submit() {
        Ok(response) => Ok(response),
        Err(err) => {
            // Roll back the partially prepared job: drop the job's stored rows
            // (best-effort, never silent) and release the busy slot.
            if let Err(store_err) = store.delete_job(&job_id) {
                tracing::warn!(
                    job_id = %job_id,
                    error = %store_err,
                    "job rollback: cannot remove stored job rows"
                );
            }
            let mut inner = state.inner.lock().unwrap();
            inner.is_busy = false;
            inner.current_job_id = None;
            Err(err)
        }
    }
}

async fn handle_cancel(State(state): State<AppState>) -> impl IntoResponse {
    let inner = state.inner.lock().unwrap();
    let job_id = inner.current_job_id.clone();
    inner.cancel_current_job();
    tracing::info!(job_id = ?job_id, "cancel requested");
    Json(json!({
        "status": "cancelling"
    }))
}

/// Builds the Axum router with all 12 API endpoints. The default 2 MiB axum
/// body limit is raised for reference uploads (≤10 images per request).
pub fn build_router(state: AppState) -> Router {
    Router::new()
        .route("/api/config", get(handle_config))
        .route("/api/metrics", get(handle_metrics))
        .route("/api/job", get(handle_job))
        .route("/api/history", get(handle_history))
        .route("/api/library", get(handle_library))
        .route("/api/library/zip", get(handle_library_zip))
        .route("/api/previews/{job_id}", get(handle_previews))
        .route("/api/refs/{job_id}", get(handle_refs))
        .route("/image/{job_id}/{*file}", get(handle_image))
        .route("/api/generate", post(handle_generate))
        .route("/api/cancel", post(handle_cancel))
        .layer(DefaultBodyLimit::max(MAX_UPLOAD_BODY_BYTES))
        .with_state(state)
}
