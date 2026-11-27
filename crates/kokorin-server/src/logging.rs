//! Request logging for the HTTP server: one middleware in front of every
//! route (API, static assets, SPA fallback). Per-request lines are SILENT by
//! default — they carry no engine progress signal and drown the phase logs a
//! wedged job needs — and are enabled with the `--log-requests` serve flag.
//! Even when enabled, static asset requests stay at debug (per-asset noise,
//! not signal); with the flag off every request line is demoted to debug so
//! `RUST_LOG=kokorin_server=debug` still reaches it. Request ids are a
//! process-wide counter — unique within one server run, cheap, and only used
//! for log correlation. Job-relevant requests (generate/cancel) log their own
//! engine-level lines regardless of this flag.

use std::sync::atomic::{AtomicU64, Ordering};
use std::time::Instant;

use axum::extract::Request;
use axum::middleware::Next;
use axum::response::Response;

/// Next request id (monotonic within the process).
static NEXT_REQUEST_ID: AtomicU64 = AtomicU64::new(1);

/// Wraps one request: runs the rest of the stack, then logs a single line.
/// `enabled` (the serve `--log-requests` flag) promotes the line to `info`;
/// the default is silent (debug).
pub async fn log_requests(request: Request, next: Next, enabled: bool) -> Response {
    let request_id = NEXT_REQUEST_ID.fetch_add(1, Ordering::Relaxed);
    let method = request.method().clone();
    let path = request.uri().path().to_string();
    let started = Instant::now();

    let response = next.run(request).await;

    let status = response.status().as_u16();
    let duration_ms = started.elapsed().as_secs_f64() * 1000.0;
    if path.starts_with("/static/") {
        tracing::debug!(
            request_id,
            method = %method,
            path = %path,
            status,
            duration_ms,
            "static asset request"
        );
    } else if enabled {
        tracing::info!(
            request_id,
            method = %method,
            path = %path,
            status,
            duration_ms,
            "request"
        );
    } else {
        tracing::debug!(
            request_id,
            method = %method,
            path = %path,
            status,
            duration_ms,
            "request (request logging disabled; pass --log-requests to enable)"
        );
    }
    response
}

#[cfg(test)]
mod tests {
    use super::*;
    use axum::body::Body;
    use axum::http::StatusCode;
    use axum::routing::get;
    use axum::Router;
    use tower::ServiceExt;

    async fn ok_route() -> &'static str {
        "ok"
    }

    #[tokio::test]
    async fn middleware_passes_responses_through() {
        for enabled in [false, true] {
            let router =
                Router::new()
                    .route("/api/thing", get(ok_route))
                    .layer(axum::middleware::from_fn(move |request, next| async move {
                        log_requests(request, next, enabled).await
                    }));
            let response = router
                .oneshot(
                    axum::http::Request::builder()
                        .uri("/api/thing")
                        .body(Body::empty())
                        .unwrap(),
                )
                .await
                .unwrap();
            assert_eq!(response.status(), StatusCode::OK);
        }
    }
}
