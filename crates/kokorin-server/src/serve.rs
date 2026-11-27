//! Server startup: binds the HTTP listener, mounts the API endpoints plus
//! the built SPA, and runs until Ctrl-C.
//!
//! Logging: the `tracing` subscriber is installed once at startup (default
//! level `info`, overridable via `RUST_LOG`, e.g.
//! `RUST_LOG=kokorin_server=debug`). Engine logs — job accept/phase
//! transitions, stage banners, model-load/step timings — are always at `info`
//! so a wedged job shows exactly where it stopped. Per-request HTTP lines are
//! silent unless the `--log-requests` flag is passed (`RequestLog` below).
//! When `static_dir` exists, `ServeDir` is
//! nested at `/static/*` and installed as the root fallback with `index.html`
//! as the SPA entry — unknown paths (client-side routes) serve `index.html`
//! instead of a 404. When `static_dir` does NOT exist, a clear warning is
//! logged once at startup: a deliberate, visible warning, not a silent
//! fallback — the server must not refuse to start merely because the web
//! frontend is not built yet.

use std::path::{Path, PathBuf};

use axum::middleware;
use axum::Router;
use kokorin_config::Config;
use tower_http::services::fs::{ServeDir, ServeFile};

use crate::error::ServerError;
use crate::models::{MAX_SIDE, MIN_SIDE, RESOLUTION_MULTIPLE};
use crate::router::{backend_str, build_router, AppState};

/// Installs the process-wide `tracing` subscriber exactly once: `info` by
/// default, overridable via `RUST_LOG` (e.g. `RUST_LOG=kokorin_server=debug`).
/// Later calls are no-ops (`try_init`), which keeps repeated in-process
/// server starts (tests) working.
pub fn init_tracing() {
    let _ = tracing_subscriber::fmt()
        .with_env_filter(
            tracing_subscriber::EnvFilter::try_from_default_env()
                .unwrap_or_else(|_| tracing_subscriber::EnvFilter::new("info")),
        )
        .try_init();
}

/// Runs the playground server on `listen` until Ctrl-C.
///
/// `data_dir` is the runtime-data root and the store root (SQLite metadata +
/// content-addressed files). `log_requests` enables the per-request HTTP lines
/// (serve `--log-requests`); engine logs are independent of it.
pub async fn serve(
    config: Config,
    listen: String,
    static_dir: PathBuf,
    data_dir: PathBuf,
    log_requests: bool,
) -> Result<(), ServerError> {
    let listener = tokio::net::TcpListener::bind(&listen)
        .await
        .map_err(|e| ServerError::Internal(format!("cannot bind {listen}: {e}")))?;
    serve_on_listener(listener, config, static_dir, data_dir, log_requests).await
}

/// Same as [`serve`] on a pre-bound listener (lets tests bind
/// `127.0.0.1:0` and discover the port).
pub async fn serve_on_listener(
    listener: tokio::net::TcpListener,
    config: Config,
    static_dir: PathBuf,
    data_dir: PathBuf,
    log_requests: bool,
) -> Result<(), ServerError> {
    init_tracing();
    let state = AppState::new(data_dir, config)?;
    // Snapshot the config highlights before `state` moves into the router.
    let backend = backend_str(state.config.runtime.backend);
    let router = build_full_router(state, &static_dir, log_requests);
    let addr = listener
        .local_addr()
        .map(|addr| addr.to_string())
        .unwrap_or_else(|_| "<unknown>".to_string());
    tracing::info!(
        listen = %addr,
        mode = static_banner(&static_dir),
        backend,
        request_log = if log_requests { "on" } else { "silent (--log-requests to enable)" },
        resolutions = %format!("{MIN_SIDE}..={MAX_SIDE} (multiple of {RESOLUTION_MULTIPLE})"),
        "kokorin playground listening"
    );
    if !static_dir.is_dir() {
        tracing::warn!(
            static_dir = %static_dir.display(),
            "static dir does not exist — serving API only (build the web frontend \
             or pass --static-dir)"
        );
    }
    axum::serve(listener, router)
        .with_graceful_shutdown(shutdown_signal())
        .await
        .map_err(|e| ServerError::Internal(format!("server error: {e}")))?;
    Ok(())
}

/// "SPA + API" or "API-only" banner fragment for the startup line.
fn static_banner(static_dir: &Path) -> &'static str {
    if static_dir.is_dir() {
        "SPA + API"
    } else {
        "API (static dir missing)"
    }
}

/// Blocking entry point for the CLI: builds its own multi-thread tokio
/// runtime and runs [`serve`] on it.
pub fn serve_blocking(
    config: Config,
    listen: String,
    static_dir: PathBuf,
    data_dir: PathBuf,
    log_requests: bool,
) -> Result<(), ServerError> {
    tokio::runtime::Builder::new_multi_thread()
        .enable_all()
        .build()
        .map_err(|e| ServerError::Internal(format!("cannot start async runtime: {e}")))?
        .block_on(serve(config, listen, static_dir, data_dir, log_requests))
}

/// API router plus static SPA mounting (see module docs), wrapped in the
/// request-log middleware so every route — including the SPA fallback — is
/// covered uniformly. `log_requests` is the serve `--log-requests` flag: off
/// (default) keeps per-request HTTP lines at debug so the engine's phase
/// logs stay the visible signal.
pub fn build_full_router(state: AppState, static_dir: &Path, log_requests: bool) -> Router {
    let api = build_router(state);
    let router = if !static_dir.is_dir() {
        api
    } else {
        let index_file = ServeFile::new(static_dir.join("index.html"));
        // Directory requests serve `index.html` (tower-http default); any other
        // unknown path falls back to the SPA entry for client-side routing.
        let files = ServeDir::new(static_dir)
            .append_index_html_on_directories(true)
            .fallback(index_file);
        api.nest_service("/static", files.clone())
            .fallback_service(files)
    };
    router.layer(middleware::from_fn(move |request, next| {
        crate::logging::log_requests(request, next, log_requests)
    }))
}

/// Resolves when Ctrl-C arrives (graceful shutdown for `axum::serve`).
async fn shutdown_signal() {
    match tokio::signal::ctrl_c().await {
        Ok(()) => tracing::info!("shutdown signal received"),
        Err(err) => tracing::warn!(
            error = %err,
            "cannot listen for Ctrl-C; the server keeps running until killed"
        ),
    }
}
