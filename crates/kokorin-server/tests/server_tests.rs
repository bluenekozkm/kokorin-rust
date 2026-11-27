//! CPU-only tests for the kokorin-server crate (no GPU, no weights): the job
//! worker runs against injected stub executors, so the full
//! submit → progress → preview → cancel machinery is exercised end-to-end.

use kokorin_config::{Config, MAX_SEED};
use kokorin_jobs::{JobError, JobEvent, JobHooks, JobPhase};
use kokorin_server::{
    build_router, sanitize_and_resolve_path, validate_generate_request, validate_ref_image_format,
    AppState, GenerateRequest, JobExecutor, ServerError, SpawnedJob, ENDPOINT_LIST,
};
use kokorin_store::Store;
use std::io::Cursor;
use std::path::PathBuf;
use std::str::FromStr;
use std::sync::atomic::{AtomicBool, Ordering};
use std::sync::{Arc, Mutex};
use std::time::Duration;

// ---------------------------------------------------------------------------
// Fixtures and helpers
// ---------------------------------------------------------------------------

/// Minimal valid config (absolute weight paths, config-default values) with a
/// non-zero `runtime.preview_every` so the fallback path is observable.
fn test_config() -> Config {
    Config::from_str(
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
         preview_every = 5\n",
    )
    .expect("test config must parse")
}

/// What a stub executor received, in an easily assertable shape.
#[derive(Clone, Debug)]
struct CapturedJob {
    job_id: String,
    prompt: String,
    seed: u64,
    negative_prompt: Option<String>,
    refs: Vec<PathBuf>,
    output: Option<PathBuf>,
    preview_every: Option<u32>,
    steps: u32,
}

/// Stub [`JobExecutor`]: records the spawned job, then delegates to the
/// injected behavior closure.
#[derive(Clone)]
struct StubExecutor {
    behavior: Arc<dyn Fn(SpawnedJob, JobHooks) -> Result<(), JobError> + Send + Sync>,
    captured: Arc<Mutex<Vec<CapturedJob>>>,
}

impl StubExecutor {
    fn new(
        behavior: impl Fn(SpawnedJob, JobHooks) -> Result<(), JobError> + Send + Sync + 'static,
    ) -> Self {
        Self {
            behavior: Arc::new(behavior),
            captured: Arc::new(Mutex::new(Vec::new())),
        }
    }

    fn captured(&self) -> Vec<CapturedJob> {
        self.captured.lock().unwrap().clone()
    }
}

impl JobExecutor for StubExecutor {
    fn execute(&self, job: SpawnedJob, hooks: JobHooks) -> Result<(), JobError> {
        self.captured.lock().unwrap().push(CapturedJob {
            job_id: job.job_id.clone(),
            prompt: job.params.prompt.clone(),
            seed: job.seed,
            negative_prompt: job.negative_prompt.clone(),
            refs: job.params.refs.clone(),
            output: job.params.output.clone(),
            preview_every: job.params.preview_every,
            steps: job.params.steps,
        });
        (self.behavior)(job, hooks)
    }
}

/// Stub behavior for the happy path: emits the full event ladder and stores a
/// real preview PNG so `/image` can serve it through the store.
fn succeed_with_events() -> impl Fn(SpawnedJob, JobHooks) -> Result<(), JobError> {
    |job: SpawnedJob, hooks: JobHooks| {
        hooks.emit(JobEvent::Phase(JobPhase::Embed));
        hooks.emit(JobEvent::Phase(JobPhase::Denoise));
        hooks.emit(JobEvent::Step { step: 0, total: 2 });
        hooks.emit(JobEvent::Step { step: 1, total: 2 });
        let sha = job
            .params
            .store
            .put_file(b"preview-png-bytes", "png")
            .unwrap();
        hooks.emit(JobEvent::Preview { step: 0, sha });
        hooks.emit(JobEvent::Phase(JobPhase::Done));
        Ok(())
    }
}

/// Stub behavior for history/library/zip tests: stores the output PNG and
/// emits the `Output` event so the job record carries the artifact digest.
fn succeed_and_write_output(
    content: &'static [u8],
) -> impl Fn(SpawnedJob, JobHooks) -> Result<(), JobError> {
    move |job: SpawnedJob, hooks: JobHooks| {
        let sha = job.params.store.put_file(content, "png").unwrap();
        hooks.emit(JobEvent::Output { sha });
        hooks.emit(JobEvent::Phase(JobPhase::Done));
        Ok(())
    }
}

/// Stub behavior that blocks until `release` flips (busy/cancel tests).
fn block_until(release: Arc<AtomicBool>) -> impl Fn(SpawnedJob, JobHooks) -> Result<(), JobError> {
    move |_job: SpawnedJob, hooks: JobHooks| {
        hooks.emit(JobEvent::Phase(JobPhase::Denoise));
        hooks.emit(JobEvent::Step { step: 0, total: 40 });
        while !release.load(Ordering::SeqCst) {
            if hooks.cancel.is_cancelled() {
                return Err(JobError::Other("job cancelled".to_string()));
            }
            std::thread::sleep(Duration::from_millis(5));
        }
        hooks.emit(JobEvent::Step {
            step: 39,
            total: 40,
        });
        Ok(())
    }
}

/// Builds the app over one temp data dir; the TempDir must stay alive for
/// the duration of the test (returned to the caller).
fn test_app(executor: StubExecutor) -> (AppState, tempfile::TempDir) {
    let data = tempfile::tempdir().unwrap();
    let app = AppState::with_executor(data.path().to_path_buf(), test_config(), Arc::new(executor))
        .expect("test app state");
    (app, data)
}

/// The app's runtime store (shared with every job and handler).
fn app_store(app: &AppState) -> Arc<Store> {
    app.inner.lock().unwrap().store.clone()
}

/// Sends a request through the real router.
async fn request(
    app: &AppState,
    method: &str,
    uri: &str,
    content_type: Option<&str>,
    body: Option<Vec<u8>>,
) -> axum::http::Response<axum::body::Body> {
    use tower::ServiceExt;
    let router = build_router(app.clone());
    let mut builder = axum::http::Request::builder().method(method).uri(uri);
    if let Some(ct) = content_type {
        builder = builder.header("content-type", ct);
    }
    let req = builder
        .body(axum::body::Body::from(body.unwrap_or_default()))
        .unwrap();
    router.oneshot(req).await.unwrap()
}

/// Sends a JSON body with `application/json`.
async fn post_json(
    app: &AppState,
    uri: &str,
    json: &str,
) -> axum::http::Response<axum::body::Body> {
    request(
        app,
        "POST",
        uri,
        Some("application/json"),
        Some(json.as_bytes().to_vec()),
    )
    .await
}

async fn read_body(resp: axum::http::Response<axum::body::Body>) -> Vec<u8> {
    use http_body_util::BodyExt;
    let bytes = resp.into_body().collect().await.unwrap().to_bytes();
    bytes.to_vec()
}

/// Polls `GET /api/job` until `status` is reached (or times out).
async fn wait_for_status(app: &AppState, status: &str) -> serde_json::Value {
    let deadline = std::time::Instant::now() + Duration::from_secs(5);
    loop {
        let resp = request(app, "GET", "/api/job", None, None).await;
        assert_eq!(resp.status(), 200);
        let progress: serde_json::Value = serde_json::from_slice(&read_body(resp).await).unwrap();
        if progress["status"] == status {
            return progress;
        }
        assert!(
            std::time::Instant::now() < deadline,
            "timed out waiting for status {status:?}, last: {progress}"
        );
        tokio::time::sleep(Duration::from_millis(10)).await;
    }
}

/// The worker settles status + `is_busy` BEFORE it appends the history
/// record (worker.rs), and `/api/history` + `/api/library*` derive from that
/// file — a test that polls only the settled status can win the race and see
/// a 0-entry archive. Polls the history endpoint inside the same 5 s
/// deadline until `expected` records exist (test-only hardening; the
/// production settle/append order is untouched).
async fn wait_for_history_len(app: &AppState, expected: usize) -> serde_json::Value {
    let deadline = std::time::Instant::now() + Duration::from_secs(5);
    loop {
        let resp = request(app, "GET", "/api/history", None, None).await;
        assert_eq!(resp.status(), 200);
        let history: serde_json::Value = serde_json::from_slice(&read_body(resp).await).unwrap();
        let jobs = history["history"].as_array().expect("history array");
        if jobs.len() >= expected {
            return history;
        }
        assert!(
            std::time::Instant::now() < deadline,
            "timed out waiting for {expected} history records, last: {history}"
        );
        tokio::time::sleep(Duration::from_millis(10)).await;
    }
}

/// [`wait_for_history_len`] for the library view: polls until the job's
/// output entry appears (the history record it derives from was appended).
async fn wait_for_library_job(app: &AppState, job_id: &str) {
    let deadline = std::time::Instant::now() + Duration::from_secs(5);
    loop {
        let resp = request(app, "GET", "/api/library", None, None).await;
        assert_eq!(resp.status(), 200);
        let library: serde_json::Value = serde_json::from_slice(&read_body(resp).await).unwrap();
        let entries = library["library"]
            .as_array()
            .expect("library array")
            .clone();
        if entries.iter().any(|e| e["job_id"] == job_id) {
            return;
        }
        assert!(
            std::time::Instant::now() < deadline,
            "timed out waiting for job {job_id} in the library, last: {library}"
        );
        tokio::time::sleep(Duration::from_millis(10)).await;
    }
}

/// Builds a multipart/form-data body: one `request` JSON part plus `refs`
/// file parts named `ref`.
fn multipart_body(request_json: &str, refs: &[Vec<u8>]) -> (String, Vec<u8>) {
    let boundary = "kokorin-test-boundary-7f3a";
    let mut body = Vec::new();
    body.extend_from_slice(
        format!(
            "--{boundary}\r\n\
             Content-Disposition: form-data; name=\"request\"\r\n\
             Content-Type: application/json\r\n\
             \r\n\
             {request_json}\r\n"
        )
        .as_bytes(),
    );
    for (i, bytes) in refs.iter().enumerate() {
        body.extend_from_slice(
            format!(
                "--{boundary}\r\n\
                 Content-Disposition: form-data; name=\"ref\"; filename=\"ref{i}.png\"\r\n\
                 Content-Type: image/png\r\n\
                 \r\n"
            )
            .as_bytes(),
        );
        body.extend_from_slice(bytes);
        body.extend_from_slice(b"\r\n");
    }
    body.extend_from_slice(format!("--{boundary}--\r\n").as_bytes());
    (boundary.to_string(), body)
}

/// A valid 1x1 PNG, generated by the image crate (no committed binary fixture).
fn tiny_png() -> Vec<u8> {
    let img = image::RgbImage::new(1, 1);
    let mut buf = Cursor::new(Vec::new());
    image::DynamicImage::ImageRgb8(img)
        .write_to(&mut buf, image::ImageFormat::Png)
        .unwrap();
    buf.into_inner()
}

fn generate_json(seed: Option<u64>, preview_every: Option<u32>) -> String {
    let mut req = serde_json::json!({
        "prompt": "anime character, cherry blossoms",
        "height": 832,
        "width": 1216,
        "steps": 2,
    });
    if let Some(seed) = seed {
        req["seed"] = seed.into();
    }
    if let Some(pe) = preview_every {
        req["preview_every"] = pe.into();
    }
    req.to_string()
}

// ---------------------------------------------------------------------------
// Validation unit tests (pre-existing, adapted)
// ---------------------------------------------------------------------------

#[test]
fn test_param_validation_rejects_non_multiple_of_32() {
    let mut req = GenerateRequest {
        prompt: "anime character".to_string(),
        height: 830, // not multiple of 32
        width: 1216,
        ..Default::default()
    };
    assert!(matches!(
        validate_generate_request(&req),
        Err(ServerError::ParamError(_))
    ));

    req.height = 832;
    req.width = 1215; // not multiple of 32
    assert!(matches!(
        validate_generate_request(&req),
        Err(ServerError::ParamError(_))
    ));

    // Bounds checks (256..=2048)
    req.width = 1216;
    req.height = 224; // < 256
    assert!(matches!(
        validate_generate_request(&req),
        Err(ServerError::ParamError(_))
    ));

    req.height = 2080; // > 2048
    assert!(matches!(
        validate_generate_request(&req),
        Err(ServerError::ParamError(_))
    ));

    // Valid 832x1216
    req.height = 832;
    assert!(validate_generate_request(&req).is_ok());
}

#[test]
fn test_param_validation_rejects_more_than_10_refs() {
    let mut req = GenerateRequest {
        prompt: "masterpiece".to_string(),
        refs: (1..=10).map(|i| format!("ref_{i}.png")).collect(),
        ..Default::default()
    };
    assert!(validate_generate_request(&req).is_ok());

    req.refs.push("ref_11.png".to_string());
    assert!(matches!(
        validate_generate_request(&req),
        Err(ServerError::ParamError(msg)) if msg.contains("max 10")
    ));
}

#[test]
fn test_cfg_above_one_requires_negative_prompt() {
    let mut req = GenerateRequest {
        prompt: "cat with hat".to_string(),
        true_cfg_scale: 1.0,
        negative_prompt: None,
        ..Default::default()
    };
    assert!(validate_generate_request(&req).is_ok());

    req.true_cfg_scale = 1.5;
    assert!(matches!(
        validate_generate_request(&req),
        Err(ServerError::ParamError(_))
    ));

    req.negative_prompt = Some("   ".to_string());
    assert!(matches!(
        validate_generate_request(&req),
        Err(ServerError::ParamError(_))
    ));

    req.negative_prompt = Some("blurry, low quality".to_string());
    assert!(validate_generate_request(&req).is_ok());
}

#[test]
fn test_preview_every_validation_bounds() {
    let mut req = GenerateRequest {
        prompt: "cat".to_string(),
        preview_every: Some(0),
        ..Default::default()
    };
    assert!(validate_generate_request(&req).is_ok());

    req.preview_every = Some(100);
    assert!(validate_generate_request(&req).is_ok());

    req.preview_every = Some(101);
    assert!(matches!(
        validate_generate_request(&req),
        Err(ServerError::ParamError(msg)) if msg.contains("preview_every")
    ));

    // None (absent) means "use the config default" and is always valid.
    req.preview_every = None;
    assert!(validate_generate_request(&req).is_ok());
}

#[test]
fn test_ref_image_format_validation() {
    assert!(validate_ref_image_format(&tiny_png()).is_ok());

    let not_an_image = b"definitely not an image, just text bytes".to_vec();
    assert!(matches!(
        validate_ref_image_format(&not_an_image),
        Err(ServerError::ParamError(msg)) if msg.contains("png, jpeg, or webp")
    ));

    // Empty buffer detects nothing.
    assert!(matches!(
        validate_ref_image_format(&[]),
        Err(ServerError::ParamError(msg)) if msg.contains("detected nothing")
    ));
}

#[test]
fn test_path_escape_guard_blocks_traversal() {
    let tmp = tempfile::tempdir().unwrap();
    let base_dir = tmp.path();

    // Valid path
    let valid = sanitize_and_resolve_path(base_dir, "job123", "output.png").unwrap();
    assert_eq!(valid, base_dir.join("job123").join("output.png"));

    // Traversal attempts
    let res1 = sanitize_and_resolve_path(base_dir, "job123", "../../etc/passwd");
    assert!(matches!(res1, Err(ServerError::PathEscapeAttempt(_))));

    let res2 = sanitize_and_resolve_path(base_dir, "job1/../secret", "output.png");
    assert!(matches!(res2, Err(ServerError::PathEscapeAttempt(_))));

    let res3 = sanitize_and_resolve_path(base_dir, "job123", "file\0.png");
    assert!(matches!(res3, Err(ServerError::PathEscapeAttempt(_))));

    let res4 = sanitize_and_resolve_path(base_dir, "/absolute", "output.png");
    assert!(matches!(res4, Err(ServerError::PathEscapeAttempt(_))));
}

#[test]
fn test_route_list_contract_parity() {
    assert_eq!(ENDPOINT_LIST.len(), 11);

    let expected = [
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

    for (method, path) in expected {
        assert!(
            ENDPOINT_LIST.contains(&(method, path)),
            "Missing expected endpoint ({method} {path}) in ENDPOINT_LIST"
        );
    }
}

// ---------------------------------------------------------------------------
// Worker + endpoint integration tests (stub executor, CPU only)
// ---------------------------------------------------------------------------

#[tokio::test]
async fn test_job_endpoint_is_idle_before_any_job() {
    let (app, _data) = test_app(StubExecutor::new(|_, _| Ok(())));
    let resp = request(&app, "GET", "/api/job", None, None).await;
    assert_eq!(resp.status(), 200);
    let progress: serde_json::Value = serde_json::from_slice(&read_body(resp).await).unwrap();
    assert_eq!(progress["status"], "idle");
    assert_eq!(progress["job_id"], "");
}

#[tokio::test]
async fn test_multipart_generate_saves_refs_and_drives_progress() {
    let png = tiny_png();
    let executor = StubExecutor::new(succeed_with_events());
    let (app, _data) = test_app(executor.clone());
    let store = app_store(&app);

    let (boundary, body) = multipart_body(
        &generate_json(Some(7), Some(5)),
        &[png.clone(), png.clone()],
    );
    let resp = request(
        &app,
        "POST",
        "/api/generate",
        Some(&format!("multipart/form-data; boundary={boundary}")),
        Some(body),
    )
    .await;
    assert_eq!(resp.status(), 202);
    let accepted: serde_json::Value = serde_json::from_slice(&read_body(resp).await).unwrap();
    assert_eq!(accepted["status"], "accepted");
    assert_eq!(accepted["seed"], 7);
    let job_id = accepted["job_id"].as_str().unwrap().to_string();

    // Uploads live in the store under the job's reference rows, in index order.
    let refs = store.list_job_refs(&job_id).unwrap();
    assert_eq!(refs.len(), 2);
    assert_eq!(store.read_file(&refs[0].1).unwrap(), png);
    assert_eq!(store.read_file(&refs[1].1).unwrap(), png);

    // The executor received the store paths, seed, preview cadence and no
    // output copy path. (The worker thread may not have picked the job up
    // yet — poll briefly.)
    let deadline = std::time::Instant::now() + Duration::from_secs(5);
    let captured = loop {
        let captured = executor.captured();
        if !captured.is_empty() {
            break captured;
        }
        assert!(
            std::time::Instant::now() < deadline,
            "executor never received the job"
        );
        tokio::time::sleep(Duration::from_millis(10)).await;
    };
    assert_eq!(captured.len(), 1);
    let job = &captured[0];
    assert_eq!(job.job_id, job_id);
    assert_eq!(job.seed, 7);
    assert_eq!(job.steps, 2);
    assert_eq!(job.preview_every, Some(5));
    assert_eq!(
        job.refs,
        vec![
            store.path_of(&refs[0].1).unwrap(),
            store.path_of(&refs[1].1).unwrap()
        ]
    );
    assert_eq!(job.output, None);

    // Progress reaches done with step/total and the preview URL.
    let progress = wait_for_status(&app, "done").await;
    assert_eq!(progress["job_id"], job_id.as_str());
    assert_eq!(progress["step"], 1);
    assert_eq!(progress["total_steps"], 2);
    assert_eq!(progress["seed"], 7);
    assert_eq!(progress["phase"], "save");
    assert_eq!(
        progress["preview_url"],
        format!("/image/{job_id}/previews/step_001.png").as_str()
    );

    // The preview URL is servable through /image (wildcard route).
    let resp = request(
        &app,
        "GET",
        &format!("/image/{job_id}/previews/step_001.png"),
        None,
        None,
    )
    .await;
    assert_eq!(resp.status(), 200);
    assert_eq!(read_body(resp).await, b"preview-png-bytes");
}

#[tokio::test]
async fn test_json_only_generate_works_and_defaults_preview_every() {
    let executor = StubExecutor::new(succeed_with_events());
    let (app, _data) = test_app(executor.clone());

    let json = r#"{
        "prompt": "a lighthouse at dusk",
        "steps": 2,
        "negative_prompt": "blurry",
        "seed": 42
    }"#;
    let resp = post_json(&app, "/api/generate", json).await;
    assert_eq!(resp.status(), 202);
    let accepted: serde_json::Value = serde_json::from_slice(&read_body(resp).await).unwrap();
    assert_eq!(accepted["status"], "accepted");
    assert_eq!(accepted["seed"], 42);

    // No uploads were performed: the fresh store holds no reference rows.
    assert!(app_store(&app).list_jobs(10).unwrap().is_empty());

    let progress = wait_for_status(&app, "done").await;
    assert_eq!(progress["seed"], 42);

    let captured = executor.captured();
    assert_eq!(captured.len(), 1);
    let job = &captured[0];
    assert_eq!(job.prompt, "a lighthouse at dusk");
    // negative_prompt passes through to the job (T2I staged route accepts it).
    assert_eq!(job.negative_prompt.as_deref(), Some("blurry"));
    assert!(job.refs.is_empty());
    // preview_every absent in the request falls back to the config default (5).
    assert_eq!(job.preview_every, Some(5));
}

#[tokio::test]
async fn test_json_with_refs_rejected_multipart_required() {
    let (app, _data) = test_app(StubExecutor::new(|_, _| Ok(())));

    let json = r#"{
        "prompt": "a lighthouse",
        "refs": ["/etc/passwd", "/models/ref.png"]
    }"#;
    let resp = post_json(&app, "/api/generate", json).await;
    assert_eq!(resp.status(), 400);
    let err: serde_json::Value = serde_json::from_slice(&read_body(resp).await).unwrap();
    assert!(
        err["error"].as_str().unwrap().contains("multipart"),
        "error must explain multipart is required: {err}"
    );
    // No job was reserved.
    assert!(app_store(&app).list_jobs(10).unwrap().is_empty());
    let progress: serde_json::Value = serde_json::from_slice(
        &read_body(request(&app, "GET", "/api/job", None, None).await).await,
    )
    .unwrap();
    assert_eq!(progress["status"], "idle");
}

#[tokio::test]
async fn test_multipart_more_than_10_refs_rejected() {
    let png = tiny_png();
    let (app, _data) = test_app(StubExecutor::new(|_, _| Ok(())));

    let refs: Vec<Vec<u8>> = (0..11).map(|_| png.clone()).collect();
    let (boundary, body) = multipart_body(&generate_json(Some(1), None), &refs);
    let resp = request(
        &app,
        "POST",
        "/api/generate",
        Some(&format!("multipart/form-data; boundary={boundary}")),
        Some(body),
    )
    .await;
    assert_eq!(resp.status(), 400);
    let err: serde_json::Value = serde_json::from_slice(&read_body(resp).await).unwrap();
    assert!(
        err["error"].as_str().unwrap().contains("max 10"),
        "error must mention the ref cap: {err}"
    );
    assert!(app_store(&app).list_jobs(10).unwrap().is_empty());
}

#[tokio::test]
async fn test_corrupt_ref_rejected_and_upload_cleaned() {
    let (app, _data) = test_app(StubExecutor::new(|_, _| Ok(())));

    let garbage = b"this is not an image at all".to_vec();
    let (boundary, body) = multipart_body(&generate_json(Some(1), None), &[tiny_png(), garbage]);
    let resp = request(
        &app,
        "POST",
        "/api/generate",
        Some(&format!("multipart/form-data; boundary={boundary}")),
        Some(body),
    )
    .await;
    assert_eq!(resp.status(), 400);
    let err: serde_json::Value = serde_json::from_slice(&read_body(resp).await).unwrap();
    assert!(
        err["error"]
            .as_str()
            .unwrap()
            .contains("png, jpeg, or webp"),
        "error must name the accepted formats: {err}"
    );
    // Format validation happens before any store write: no job rows survive.
    assert!(app_store(&app).list_jobs(10).unwrap().is_empty());
    // The slot was released: /api/job is idle again.
    let progress: serde_json::Value = serde_json::from_slice(
        &read_body(request(&app, "GET", "/api/job", None, None).await).await,
    )
    .unwrap();
    assert_eq!(progress["status"], "idle");
}

#[tokio::test]
async fn test_multipart_missing_request_part_rejected() {
    let (app, _data) = test_app(StubExecutor::new(|_, _| Ok(())));

    // Only a ref part, no `request` part.
    let mut body = Vec::new();
    body.extend_from_slice(
        b"--bnd\r\nContent-Disposition: form-data; name=\"ref\"; filename=\"x.png\"\r\n\r\nxx\r\n--bnd--\r\n",
    );
    let resp = request(
        &app,
        "POST",
        "/api/generate",
        Some("multipart/form-data; boundary=bnd"),
        Some(body),
    )
    .await;
    assert_eq!(resp.status(), 400);
}

#[tokio::test]
async fn test_failing_executor_marks_job_failed_with_error() {
    let executor =
        StubExecutor::new(|_, _| Err(JobError::Other("boom: weights file missing".to_string())));
    let (app, _data) = test_app(executor);

    let resp = post_json(&app, "/api/generate", &generate_json(Some(3), None)).await;
    assert_eq!(resp.status(), 202);

    let progress = wait_for_status(&app, "failed").await;
    assert!(
        progress["error"]
            .as_str()
            .unwrap()
            .contains("boom: weights file missing"),
        "error message must surface: {progress}"
    );
}

#[tokio::test]
async fn test_cancel_via_token_marks_job_cancelled() {
    let release = Arc::new(AtomicBool::new(false));
    let executor = StubExecutor::new(block_until(release.clone()));
    let (app, _data) = test_app(executor);

    let resp = post_json(&app, "/api/generate", &generate_json(Some(9), None)).await;
    assert_eq!(resp.status(), 202);
    let _ = wait_for_status(&app, "running").await;

    let resp = post_json(&app, "/api/cancel", "{}").await;
    assert_eq!(resp.status(), 200);
    let cancel: serde_json::Value = serde_json::from_slice(&read_body(resp).await).unwrap();
    assert_eq!(cancel["status"], "cancelling");

    let progress = wait_for_status(&app, "cancelled").await;
    assert!(
        progress["error"].is_string(),
        "cancelled carries error: {progress}"
    );

    // The slot is released and each job gets a FRESH cancel token: the next
    // submit is accepted and runs to completion once the stub is released.
    let resp = post_json(&app, "/api/generate", &generate_json(Some(10), None)).await;
    assert_eq!(resp.status(), 202);
    release.store(true, Ordering::SeqCst);
    wait_for_status(&app, "done").await;
}

#[tokio::test]
async fn test_busy_returns_409_until_job_finishes() {
    let release = Arc::new(AtomicBool::new(false));
    let executor = StubExecutor::new(block_until(release.clone()));
    let (app, _data) = test_app(executor);

    let resp = post_json(&app, "/api/generate", &generate_json(Some(1), None)).await;
    assert_eq!(resp.status(), 202);
    let _ = wait_for_status(&app, "running").await;

    let resp = post_json(&app, "/api/generate", &generate_json(Some(2), None)).await;
    assert_eq!(resp.status(), 409);

    release.store(true, Ordering::SeqCst);
    let _ = wait_for_status(&app, "done").await;

    // After the job finished the slot is free again.
    let resp = post_json(&app, "/api/generate", &generate_json(Some(2), None)).await;
    assert_eq!(resp.status(), 202);
    let _ = wait_for_status(&app, "done").await;
}

#[tokio::test]
async fn test_random_seed_is_reported_and_in_range() {
    let executor = StubExecutor::new(succeed_with_events());
    let (app, _data) = test_app(executor.clone());

    let resp = post_json(
        &app,
        "/api/generate",
        &generate_json(None, None), // no seed: server picks one
    )
    .await;
    assert_eq!(resp.status(), 202);
    let accepted: serde_json::Value = serde_json::from_slice(&read_body(resp).await).unwrap();
    let seed = accepted["seed"].as_u64().expect("seed must be reported");
    assert!(
        seed <= MAX_SEED as u64,
        "random seed {seed} within 0..=MAX_SEED"
    );

    wait_for_status(&app, "done").await;
    let captured = executor.captured();
    assert_eq!(captured.len(), 1);
    assert_eq!(captured[0].seed, seed, "job runs with the reported seed");
}

#[tokio::test]
async fn test_unsupported_content_type_rejected() {
    let (app, _data) = test_app(StubExecutor::new(|_, _| Ok(())));
    let resp = request(
        &app,
        "POST",
        "/api/generate",
        Some("text/plain"),
        Some(b"hello".to_vec()),
    )
    .await;
    assert_eq!(resp.status(), 400);
}

// ---------------------------------------------------------------------------
// Hardening: panicking executor, CFG capability guard, traversal regression
// ---------------------------------------------------------------------------

#[tokio::test]
async fn test_panicking_executor_fails_job_and_releases_slot() {
    let executor = StubExecutor::new(|_, _| panic!("kaboom"));
    let (app, _data) = test_app(executor);

    let resp = post_json(&app, "/api/generate", &generate_json(Some(3), None)).await;
    assert_eq!(resp.status(), 202);

    // The panic settles the job as failed with a descriptive error.
    let progress = wait_for_status(&app, "failed").await;
    let error = progress["error"].as_str().expect("failed carries error");
    assert!(
        error.contains("job executor panicked") && error.contains("kaboom"),
        "panic payload must surface: {progress}"
    );

    // The busy slot was released: a second job is accepted and also settles.
    let resp = post_json(&app, "/api/generate", &generate_json(Some(4), None)).await;
    assert_eq!(resp.status(), 202);
    let _ = wait_for_status(&app, "failed").await;
}

#[tokio::test]
async fn test_generate_rejects_cfg_above_one_before_accepting_job() {
    let (app, _data) = test_app(StubExecutor::new(|_, _| Ok(())));

    // CFG > 1.0 with a negative prompt in text2image is accepted.
    let json = r#"{
        "prompt": "a shrine at dawn",
        "steps": 2,
        "seed": 1,
        "true_cfg_scale": 4.0,
        "negative_prompt": "blurry"
    }"#;
    let resp = post_json(&app, "/api/generate", json).await;
    assert_eq!(resp.status(), 202);
    let _ = wait_for_status(&app, "done").await;

    // Without a negative prompt, CFG > 1.0 fails validation — 400.
    let json = r#"{ "prompt": "a shrine at dawn", "true_cfg_scale": 4.0 }"#;
    let resp = post_json(&app, "/api/generate", json).await;
    assert_eq!(resp.status(), 400);
    let err: serde_json::Value = serde_json::from_slice(&read_body(resp).await).unwrap();
    assert!(
        err["error"].as_str().unwrap().contains("negative_prompt"),
        "error must mention negative prompt requirement: {err}"
    );

    // CFG > 1.0 with a negative prompt in image2image mode (multipart with
    // refs) is accepted — the edit route runs the guided uncond forward.
    let png = tiny_png();
    let edit_json = r#"{
        "prompt": "shrine",
        "true_cfg_scale": 4.0,
        "negative_prompt": "blurry"
    }"#;
    let (boundary, body) = multipart_body(edit_json, std::slice::from_ref(&png));
    let resp = request(
        &app,
        "POST",
        "/api/generate",
        Some(&format!("multipart/form-data; boundary={boundary}")),
        Some(body),
    )
    .await;
    assert_eq!(resp.status(), 202);
    let _ = wait_for_status(&app, "done").await;

    // CFG > 1.0 WITHOUT a negative prompt is rejected in image2image mode
    // too (models.rs rule 8 applies to both modes) — 400.
    let edit_json = r#"{ "prompt": "shrine", "true_cfg_scale": 4.0 }"#;
    let (boundary, body) = multipart_body(edit_json, std::slice::from_ref(&png));
    let resp = request(
        &app,
        "POST",
        "/api/generate",
        Some(&format!("multipart/form-data; boundary={boundary}")),
        Some(body),
    )
    .await;
    assert_eq!(resp.status(), 400);
    let err: serde_json::Value = serde_json::from_slice(&read_body(resp).await).unwrap();
    assert!(
        err["error"].as_str().unwrap().contains("negative_prompt"),
        "error must mention negative_prompt requirement: {err}"
    );

    // CFG == 1.0 (the base mode) is accepted.
    let resp = post_json(&app, "/api/generate", &generate_json(Some(5), None)).await;
    assert_eq!(resp.status(), 202);
    let _ = wait_for_status(&app, "done").await;
}

/// End-to-end traversal regression through the `/image/{job_id}/{*file}`
/// wildcard route: plain and percent-encoded `..` segments must never escape
/// the data root (400/403/404 — NEVER 200 with outside content).
#[tokio::test]
async fn test_wildcard_image_route_blocks_traversal() {
    let executor = StubExecutor::new(succeed_and_write_output(b"out"));
    let (app, data) = test_app(executor);

    // A secret lives OUTSIDE the data root, next to it.
    let secret = data.path().parent().unwrap().join("kokorin-secret.txt");
    std::fs::write(&secret, b"TOPSECRET-OUTSIDE-JOBS-ROOT").unwrap();

    let attempts = [
        // Two `..` ups reach the secret's real location; three overshoot —
        // all must be rejected before any filesystem resolution happens.
        "/image/job1/../../kokorin-secret.txt",
        "/image/job1/../../../kokorin-secret.txt",
        "/image/job1/..%2f..%2fkokorin-secret.txt",
        "/image/job1/%2e%2e/%2e%2e/kokorin-secret.txt",
        "/image/%2e%2e/%2e%2e/kokorin-secret.txt",
        "/image/job1/..%2F..%2Fkokorin-secret.txt",
    ];
    for uri in attempts {
        let resp = request(&app, "GET", uri, None, None).await;
        let status = resp.status();
        let body = read_body(resp).await;
        assert_ne!(status, 200, "{uri} must not serve outside content");
        assert!(
            !body.windows(11).any(|w| w == b"TOPSECRET-O"),
            "{uri} leaked the secret file body"
        );
    }

    // Sanity: a legitimate wildcard path is NOT blocked (plain 404 for a
    // never-created job proves the route itself still routes).
    let resp = request(&app, "GET", "/image/job1/output.png", None, None).await;
    assert_eq!(resp.status(), 404, "job1 was never created");

    let _ = std::fs::remove_file(&secret);
}

// ---------------------------------------------------------------------------
// History, library, zip, listings, config echo
// ---------------------------------------------------------------------------

#[tokio::test]
async fn test_history_records_done_and_failed_jobs_newest_first() {
    let fail_now = Arc::new(AtomicBool::new(false));
    let flag = fail_now.clone();
    let executor = StubExecutor::new(move |job: SpawnedJob, hooks: JobHooks| {
        hooks.emit(JobEvent::Phase(JobPhase::Done));
        if flag.load(Ordering::SeqCst) {
            Err(JobError::Other("simulated failure".to_string()))
        } else {
            let sha = job.params.store.put_file(b"png-bytes", "png").unwrap();
            hooks.emit(JobEvent::Output { sha });
            Ok(())
        }
    });
    let (app, _data) = test_app(executor);

    let resp = post_json(&app, "/api/generate", &generate_json(Some(7), None)).await;
    assert_eq!(resp.status(), 202);
    let _ = wait_for_status(&app, "done").await;
    // The worker appends the history record AFTER it settles the status and
    // releases the busy slot: without this barrier job 2 (which fails fast)
    // can append its record BEFORE job 1's append runs, flipping the
    // newest-first order below. Wait until job 1's record is in before
    // submitting job 2 (test-only ordering; production order untouched).
    wait_for_history_len(&app, 1).await;

    fail_now.store(true, Ordering::SeqCst);
    let resp = post_json(&app, "/api/generate", &generate_json(Some(8), None)).await;
    assert_eq!(resp.status(), 202);
    let failed = wait_for_status(&app, "failed").await;

    // Wait for BOTH records (the appends trail the status settle).
    let history = wait_for_history_len(&app, 2).await;
    let jobs = history["history"].as_array().expect("history array");
    assert_eq!(jobs.len(), 2, "one done + one failed record: {history}");

    // Newest first: the failed job leads.
    assert_eq!(jobs[0]["status"], "failed");
    assert_eq!(jobs[0]["seed"], 8);
    assert_eq!(jobs[0]["error"], failed["error"].as_str().unwrap());
    assert_eq!(jobs[0]["output_url"], serde_json::Value::Null);

    assert_eq!(jobs[1]["status"], "done");
    assert_eq!(jobs[1]["seed"], 7);
    assert_eq!(jobs[1]["refs"], 0);
    assert_eq!(jobs[1]["height"], 832);
    assert_eq!(jobs[1]["width"], 1216);
    assert_eq!(jobs[1]["steps"], 2);
    assert!(jobs[1]["prompt"].as_str().unwrap().contains("cherry"));
    assert!(jobs[1]["created_at"].as_str().unwrap().ends_with('Z'));
    assert!(jobs[1]["duration_ms"].is_u64());
    assert_eq!(
        jobs[1]["output_url"],
        format!("/image/{}/output.png", jobs[1]["job_id"].as_str().unwrap()).as_str()
    );

    // The records really live in the store's job table.
    let rows = app_store(&app).list_jobs(10).unwrap();
    assert_eq!(rows.len(), 2, "{rows:?}");
    assert!(rows.iter().any(|row| row
        .error
        .as_deref()
        .is_some_and(|e| e.contains("simulated failure"))));
    assert!(rows
        .iter()
        .all(|row| row.output_sha.is_some() == (row.status == "done")));
}

#[tokio::test]
async fn test_library_lists_done_jobs_with_output_on_disk() {
    let executor = StubExecutor::new(succeed_and_write_output(b"png-bytes"));
    let (app, _data) = test_app(executor);

    let resp = post_json(&app, "/api/generate", &generate_json(Some(9), None)).await;
    assert_eq!(resp.status(), 202);
    let done = wait_for_status(&app, "done").await;
    let job_id = done["job_id"].as_str().unwrap().to_string();
    // The library derives from the history record appended after the settle.
    wait_for_library_job(&app, &job_id).await;

    let resp = request(&app, "GET", "/api/library", None, None).await;
    assert_eq!(resp.status(), 200);
    let library: serde_json::Value = serde_json::from_slice(&read_body(resp).await).unwrap();
    let entries = library["library"].as_array().unwrap();
    assert_eq!(entries.len(), 1, "{library}");
    assert_eq!(entries[0]["job_id"], job_id.as_str());
    assert_eq!(
        entries[0]["url"],
        format!("/image/{job_id}/output.png").as_str()
    );
    assert_eq!(entries[0]["width"], 1216);
    assert_eq!(entries[0]["height"], 832);
    assert_eq!(entries[0]["seed"], 9);

    // A deleted output file drops out of the library (the store row survives).
    let store = app_store(&app);
    let sha = store.job_output_sha(&job_id).unwrap().expect("output sha");
    std::fs::remove_file(store.path_of(&sha).unwrap()).unwrap();
    let resp = request(&app, "GET", "/api/library", None, None).await;
    let library: serde_json::Value = serde_json::from_slice(&read_body(resp).await).unwrap();
    assert!(library["library"].as_array().unwrap().is_empty());
}

#[tokio::test]
async fn test_library_zip_streams_done_outputs_and_leaves_no_temp() {
    let executor = StubExecutor::new(succeed_and_write_output(b"fake-png-payload"));
    let (app, data) = test_app(executor);

    let resp = post_json(&app, "/api/generate", &generate_json(Some(11), None)).await;
    assert_eq!(resp.status(), 202);
    let done = wait_for_status(&app, "done").await;
    let job_id = done["job_id"].as_str().unwrap().to_string();
    // The zip derives from the history record appended after the settle.
    wait_for_library_job(&app, &job_id).await;

    let resp = request(&app, "GET", "/api/library/zip", None, None).await;
    assert_eq!(resp.status(), 200);
    assert_eq!(
        resp.headers()["content-type"],
        "application/zip",
        "zip content type"
    );
    let disposition = resp.headers()["content-disposition"].to_str().unwrap();
    assert!(disposition.contains("kokorin-library.zip"), "{disposition}");

    let bytes = read_body(resp).await;
    let mut archive = zip::ZipArchive::new(std::io::Cursor::new(bytes)).unwrap();
    assert_eq!(archive.len(), 1);
    let mut entry = archive.by_name(&format!("{job_id}.png")).unwrap();
    let mut content = Vec::new();
    std::io::Read::read_to_end(&mut entry, &mut content).unwrap();
    assert_eq!(content, b"fake-png-payload");

    // The unlink-while-streaming approach leaves no temp file in data_dir.
    let leftovers: Vec<String> = std::fs::read_dir(data.path())
        .unwrap()
        .map(|e| e.unwrap().file_name().to_string_lossy().to_string())
        .filter(|name| name.ends_with(".tmp"))
        .collect();
    assert!(leftovers.is_empty(), "temp zip leftover: {leftovers:?}");
}

#[tokio::test]
async fn test_previews_listing_sorted_with_urls() {
    let (app, _data) = test_app(StubExecutor::new(|_, _| Ok(())));
    let store = app_store(&app);
    let sha_one = store.put_file(b"one", "png").unwrap();
    let sha_two = store.put_file(b"two", "png").unwrap();
    store.add_job_preview("job_x", 0, &sha_one).unwrap();
    store.add_job_preview("job_x", 1, &sha_two).unwrap();

    let resp = request(&app, "GET", "/api/previews/job_x", None, None).await;
    assert_eq!(resp.status(), 200);
    let body: serde_json::Value = serde_json::from_slice(&read_body(resp).await).unwrap();
    assert_eq!(body["job_id"], "job_x");
    assert_eq!(
        body["previews"],
        serde_json::json!([
            "/image/job_x/previews/step_001.png",
            "/image/job_x/previews/step_002.png",
        ])
    );

    // Traversal via the listing route is rejected by the job-id guard.
    let resp = request(&app, "GET", "/api/previews/../../../etc", None, None).await;
    assert_ne!(resp.status(), 200);
}

#[tokio::test]
async fn test_refs_listing_after_multipart_upload() {
    let png = tiny_png();
    let (app, _data) = test_app(StubExecutor::new(|_, _| Ok(())));

    let (boundary, body) = multipart_body(&generate_json(Some(2), None), &[png.clone(), png]);
    let resp = request(
        &app,
        "POST",
        "/api/generate",
        Some(&format!("multipart/form-data; boundary={boundary}")),
        Some(body),
    )
    .await;
    assert_eq!(resp.status(), 202);
    let accepted: serde_json::Value = serde_json::from_slice(&read_body(resp).await).unwrap();
    let job_id = accepted["job_id"].as_str().unwrap().to_string();
    let _ = wait_for_status(&app, "done").await;

    let resp = request(&app, "GET", &format!("/api/refs/{job_id}"), None, None).await;
    assert_eq!(resp.status(), 200);
    let body: serde_json::Value = serde_json::from_slice(&read_body(resp).await).unwrap();
    assert_eq!(body["job_id"], job_id.as_str());
    assert_eq!(
        body["refs"],
        serde_json::json!([
            format!("/image/{job_id}/ref.png"),
            format!("/image/{job_id}/ref-02.png"),
        ])
    );

    // An unknown job has no uploads: empty list, still 200.
    let resp = request(&app, "GET", "/api/refs/job_unknown", None, None).await;
    assert_eq!(resp.status(), 200);
    let body: serde_json::Value = serde_json::from_slice(&read_body(resp).await).unwrap();
    assert!(body["refs"].as_array().unwrap().is_empty());
}

#[tokio::test]
async fn test_ref_urls_are_served_through_image_route() {
    let png = tiny_png();
    let (app, _data) = test_app(StubExecutor::new(|_, _| Ok(())));

    let (boundary, body) =
        multipart_body(&generate_json(Some(2), None), std::slice::from_ref(&png));
    let resp = request(
        &app,
        "POST",
        "/api/generate",
        Some(&format!("multipart/form-data; boundary={boundary}")),
        Some(body),
    )
    .await;
    assert_eq!(resp.status(), 202);
    let accepted: serde_json::Value = serde_json::from_slice(&read_body(resp).await).unwrap();
    let job_id = accepted["job_id"].as_str().unwrap().to_string();

    // The /api/refs URL resolves through /image (jobs root first, then the
    // uploads root fallback).
    let resp = request(&app, "GET", &format!("/image/{job_id}/ref.png"), None, None).await;
    assert_eq!(resp.status(), 200);
    assert_eq!(read_body(resp).await, png);
}

#[tokio::test]
async fn test_config_echo_reflects_loaded_config_without_weight_paths() {
    let (app, _data) = test_app(StubExecutor::new(|_, _| Ok(())));
    let resp = request(&app, "GET", "/api/config", None, None).await;
    assert_eq!(resp.status(), 200);
    let body = read_body(resp).await;
    let body_str = String::from_utf8_lossy(&body).to_string();
    assert!(
        !body_str.contains("/models/"),
        "API must not leak absolute weight paths: {body_str}"
    );
    let config: serde_json::Value = serde_json::from_slice(&body).unwrap();
    assert_eq!(config["status"], "ok");
    assert_eq!(config["backend"], "hip");
    assert_eq!(config["default_steps"], 40);
    assert_eq!(config["default_resolution"], serde_json::json!([832, 1216]));
    assert_eq!(config["output_resolution"], 1024);
    assert_eq!(config["preview_every"], 5); // from test_config [runtime]
    assert_eq!(config["decode"], "gpu-banded");
    assert_eq!(config["vision_backend"], "gpu");
    assert_eq!(config["yield_every"], 4);
    assert_eq!(config["use_kv_cache"], true);
    assert_eq!(config["models"]["dit"]["name"], "dit.gguf");
    assert_eq!(config["models"]["dit"]["quant"], "auto");
    assert_eq!(config["models"]["text_encoder"]["lm"], "lm.gguf");
    assert_eq!(config["models"]["text_encoder"]["mmproj"], "mmproj.gguf");
    assert_eq!(config["models"]["vae"], "vae.safetensors");
    assert_eq!(config["lora_count"], 0);
}

#[tokio::test]
async fn test_metrics_endpoint_returns_json_with_optional_fields() {
    let (app, _data) = test_app(StubExecutor::new(|_, _| Ok(())));
    let resp = request(&app, "GET", "/api/metrics", None, None).await;
    assert_eq!(resp.status(), 200);
    let metrics: serde_json::Value = serde_json::from_slice(&read_body(resp).await).unwrap();
    // Every field is present (possibly null — telemetry, not config).
    for field in [
        "gpu_busy_percent",
        "vram_used_bytes",
        "ram_used_bytes",
        "temperature_c",
        "power_w",
    ] {
        assert!(metrics.get(field).is_some(), "missing {field}: {metrics}");
    }
}
