//! Server error types and Axum response conversions.

use axum::http::StatusCode;
use axum::response::{IntoResponse, Response};
use axum::Json;
use serde_json::json;
use thiserror::Error;

/// Errors returned by the web server and API endpoints.
#[derive(Debug, Error, PartialEq, Clone)]
pub enum ServerError {
    #[error("parameter error: {0}")]
    ParamError(String),

    #[error("path escape attempt: {0}")]
    PathEscapeAttempt(String),

    #[error("job runner is busy")]
    JobBusy,

    #[error("not found: {0}")]
    NotFound(String),

    #[error("internal error: {0}")]
    Internal(String),
}

impl IntoResponse for ServerError {
    fn into_response(self) -> Response {
        let (status, msg) = match &self {
            ServerError::ParamError(msg) => (StatusCode::BAD_REQUEST, msg.clone()),
            ServerError::PathEscapeAttempt(msg) => (StatusCode::FORBIDDEN, msg.clone()),
            ServerError::JobBusy => (
                StatusCode::CONFLICT,
                "A job is already running on this worker.".to_string(),
            ),
            ServerError::NotFound(msg) => (StatusCode::NOT_FOUND, msg.clone()),
            ServerError::Internal(msg) => (StatusCode::INTERNAL_SERVER_ERROR, msg.clone()),
        };

        // Nothing silent: every error response is logged exactly once here.
        // Client errors (400/403/404/409) are expected rejections — info;
        // 500 is a real failure — error. `JobBusy` is exempt: the generate
        // handler logs it with the in-flight job id, which this conversion
        // cannot see.
        match &self {
            ServerError::JobBusy => {}
            ServerError::Internal(msg) => {
                tracing::error!(status = status.as_u16(), error = %msg, "request failed");
            }
            _ => {
                tracing::info!(status = status.as_u16(), error = %msg, "request rejected");
            }
        }

        let body = Json(json!({
            "error": msg,
            "status": status.as_u16(),
        }));
        (status, body).into_response()
    }
}
