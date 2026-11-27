//! Refusals of the RAM gates, the phase chain, and the prefetch engine. All
//! of them are loud by design: the loader aborts, it never silently runs
//! over budget.
//!
//! `Display` and `std::error::Error` are hand-written rather than derived
//! from thiserror on purpose: `PrefetchWorkerFailed { job, source }` holds
//! a plain `String` message field, and thiserror unconditionally treats any
//! field named `source` as the error source chain (`String:
//! std::error::Error` is unsatisfiable and there is no opt-out).

use std::fmt;

#[derive(Debug)]
pub enum MemError {
    CapExceeded {
        committed_gib: f64,
        need_gib: f64,
        max_ram_gib: f64,
    },

    CacheBudgetExceeded {
        committed_gib: f64,
        need_gib: f64,
        ram_cache_gib: f64,
    },

    HeadroomExceeded {
        available_gib: f64,
        need_gib: f64,
        headroom_gib: f64,
        gate_margin_gib: f64,
    },

    PhaseExclusivityViolated {
        used_gib: f64,
        max_allowed_gib: f64,
    },

    Backend(kokorin_backend::BackendError),

    PrefetchCancelled,

    PrefetchFailed(String),

    /// VRAM preflight of a phase or upload job (chain `preflight` and
    /// engine `submit`): free VRAM must cover the need plus the 0.5 GiB
    /// preflight margin (`PREFLIGHT_MARGIN_GIB`).
    PreflightFailed {
        name: String,
        need_gib: f64,
        free_gib: f64,
    },

    /// The engine already holds the one allowed pending upload job
    /// (only-next-phase rule: at most ONE job in flight, no N+2 lookahead).
    PrefetchBusy {
        current: String,
    },

    /// The background worker failed (job error, stream creation/sync
    /// failure, cancel, or panic); the caller may re-run the same job
    /// inline (degrade-to-sync).
    PrefetchWorkerFailed {
        job: String,
        source: String,
    },

    Cancelled,
}

impl fmt::Display for MemError {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        match self {
            MemError::CapExceeded {
                committed_gib,
                need_gib,
                max_ram_gib,
            } => write!(
                f,
                "hard RAM cap exceeded: committed {committed_gib:.2} GiB + requested {need_gib:.2} GiB > max_ram_gib {max_ram_gib:.2} GiB"
            ),
            MemError::CacheBudgetExceeded {
                committed_gib,
                need_gib,
                ram_cache_gib,
            } => write!(
                f,
                "RAM cache budget exceeded: committed {committed_gib:.2} GiB + requested {need_gib:.2} GiB > ram_cache_gib {ram_cache_gib:.2} GiB"
            ),
            MemError::HeadroomExceeded {
                available_gib,
                need_gib,
                headroom_gib,
                gate_margin_gib,
            } => write!(
                f,
                "headroom gate refused: MemAvailable {available_gib:.2} GiB − need {need_gib:.2} GiB < headroom {headroom_gib:.2} GiB + margin {gate_margin_gib:.2} GiB"
            ),
            MemError::PhaseExclusivityViolated {
                used_gib,
                max_allowed_gib,
            } => write!(
                f,
                "phase exclusivity guard violated: tracked GPU VRAM {used_gib:.3} GiB exceeds limit {max_allowed_gib:.3} GiB (the released phase's weights must be gone)"
            ),
            MemError::Backend(error) => write!(f, "backend error: {error}"),
            MemError::PrefetchCancelled => write!(f, "prefetch cancelled"),
            MemError::PrefetchFailed(message) => write!(f, "prefetch failed: {message}"),
            MemError::PreflightFailed {
                name,
                need_gib,
                free_gib,
            } => write!(
                f,
                "VRAM preflight failed for '{name}': free {free_gib:.2} GiB < need {need_gib:.2} GiB + 0.50 GiB margin"
            ),
            MemError::PrefetchBusy { current } => write!(
                f,
                "prefetch engine busy: '{current}' still in flight (only-next-phase rule: at most one pending upload job)"
            ),
            MemError::PrefetchWorkerFailed { job, source } => {
                write!(f, "prefetch worker failed for job '{job}': {source}")
            }
            MemError::Cancelled => write!(f, "operation cancelled"),
        }
    }
}

impl std::error::Error for MemError {
    fn source(&self) -> Option<&(dyn std::error::Error + 'static)> {
        match self {
            MemError::Backend(error) => Some(error),
            _ => None,
        }
    }
}

impl From<kokorin_backend::BackendError> for MemError {
    fn from(error: kokorin_backend::BackendError) -> Self {
        MemError::Backend(error)
    }
}
