//! # kokorin-mem
//!
//! Memory pipeline for kokorin. The core is
//! the job-phase ledger with VRAM boundary guards ([`chain`]) and the
//! background prefetch engine ([`engine`]) that streams the NEXT phase's
//! weights to VRAM while the current phase computes. [`cap`] provides the
//! hard host-RAM cap with MemAvailable gates.
//!
//! Hard user-mandated rule, encoded in [`engine`] and every concrete job:
//! host RAM NEVER holds a whole model — uploads slide through a
//! constant-size pinned staging ring (4 × 16 MiB, ~64 MiB, via
//! `kokorin_backend::transfer::upload_file_range`) and at most ONE
//! next-phase upload job is ever in flight. Loader host footprint is
//! constant regardless of model size.
//!
//! `MemAvailable` from `/proc/meminfo` is the only host-gate signal —
//! never RSS, never pool sizes.

pub mod cap;
pub mod chain;
pub mod engine;
mod error;
pub mod metrics;

pub use cap::{MemAvailableFn, MemoryGate};
pub use chain::{
    FreeVramGibFn, PhaseChain, PhaseSpec, TrackedDeviceGibFn, GUARD_SLACK_GIB, PREFLIGHT_MARGIN_GIB,
};
pub use engine::{
    NonBlockingStreamProvider, PrefetchEngine, UploadJob, UploadStreamProvider,
    HOST_RING_RESERVE_GIB,
};
pub use error::MemError;
