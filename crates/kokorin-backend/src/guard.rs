use crate::error::BackendError;
use crate::tile::TileSpec;

/// Runtime dispatch guard enforcing GPU ring-safety boundaries on every kernel launch.
///
/// Any operation must be submitted through `launch` with a validated `TileSpec`.
/// If the tile is unbounded or violates ring-safety rules, the dispatch is rejected
/// before reaching the GPU queue.
#[derive(Debug, Default, Clone)]
pub struct DispatchGuard {
    dispatch_count: u64,
}

impl DispatchGuard {
    /// Creates a new `DispatchGuard` with zero dispatches recorded.
    pub fn new() -> Self {
        Self { dispatch_count: 0 }
    }

    /// Number of successful dispatches passed through this guard.
    pub fn dispatch_count(&self) -> u64 {
        self.dispatch_count
    }

    /// Validates the provided `TileSpec` against ring-safety rules, increments the
    /// dispatch count upon success, and executes the kernel/operation closure.
    ///
    /// Rejects the op with `BackendError` without incrementing the counter if validation fails.
    pub fn launch<F, R>(&mut self, spec: &TileSpec, op: F) -> Result<R, BackendError>
    where
        F: FnOnce() -> R,
    {
        spec.validate()?;
        self.dispatch_count += 1;
        Ok(op())
    }

    /// Like `launch`, but allows the inner closure to return a `Result<R, BackendError>`.
    pub fn launch_fallible<F, R>(&mut self, spec: &TileSpec, op: F) -> Result<R, BackendError>
    where
        F: FnOnce() -> Result<R, BackendError>,
    {
        spec.validate()?;
        self.dispatch_count += 1;
        op()
    }
}
