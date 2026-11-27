//! Path traversal protection for static and generated asset endpoints.

use crate::error::ServerError;
use std::path::{Component, Path, PathBuf};

/// Sanitizes `job_id` and `file` arguments and safely resolves them relative to `base_dir`.
///
/// Rejects:
/// - Strings containing null bytes (`\0`).
/// - Absolute paths (starting with `/`, `\`, or drive prefixes).
/// - Path components with `..` (parent directory traversal).
/// - Any resolved target that escapes outside `base_dir`.
pub fn sanitize_and_resolve_path(
    base_dir: &Path,
    job_id: &str,
    file: &str,
) -> Result<PathBuf, ServerError> {
    // 1. Reject null bytes
    if job_id.contains('\0') || file.contains('\0') {
        return Err(ServerError::PathEscapeAttempt(
            "null byte detected in path component".to_string(),
        ));
    }

    // 2. Reject absolute paths or drive letters
    if job_id.starts_with('/')
        || job_id.starts_with('\\')
        || file.starts_with('/')
        || file.starts_with('\\')
    {
        return Err(ServerError::PathEscapeAttempt(
            "absolute path not allowed".to_string(),
        ));
    }

    // 3. Inspect individual components for `..` or root markers
    let job_path = Path::new(job_id);
    for comp in job_path.components() {
        match comp {
            Component::ParentDir => {
                return Err(ServerError::PathEscapeAttempt(
                    "path traversal '..' not allowed in job_id".to_string(),
                ));
            }
            Component::RootDir | Component::Prefix(_) => {
                return Err(ServerError::PathEscapeAttempt(
                    "root/prefix not allowed in job_id".to_string(),
                ));
            }
            Component::Normal(_) | Component::CurDir => {}
        }
    }

    let file_path = Path::new(file);
    for comp in file_path.components() {
        match comp {
            Component::ParentDir => {
                return Err(ServerError::PathEscapeAttempt(
                    "path traversal '..' not allowed in file".to_string(),
                ));
            }
            Component::RootDir | Component::Prefix(_) => {
                return Err(ServerError::PathEscapeAttempt(
                    "root/prefix not allowed in file".to_string(),
                ));
            }
            Component::Normal(_) | Component::CurDir => {}
        }
    }

    // 4. Construct candidate target and verify no components traverse
    let mut resolved = base_dir.to_path_buf();
    for comp in job_path.components() {
        if let Component::Normal(c) = comp {
            resolved.push(c);
        }
    }
    for comp in file_path.components() {
        if let Component::Normal(c) = comp {
            resolved.push(c);
        }
    }

    // 5. Verify resolved path still begins with base_dir
    if !resolved.starts_with(base_dir) {
        return Err(ServerError::PathEscapeAttempt(
            "resolved path escapes base directory".to_string(),
        ));
    }

    Ok(resolved)
}
