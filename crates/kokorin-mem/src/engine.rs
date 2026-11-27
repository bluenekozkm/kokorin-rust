//! PrefetchEngine — ONE background worker streaming the NEXT phase's
//! weights to VRAM while the current phase computes.
//!
//! Hard user-mandated properties, encoded here and in every concrete job:
//!
//! - **Host RAM never holds a whole model.** Uploads slide through a
//!   constant-size pinned ring — parallel `pread` → ~4 × 16 MiB pinned
//!   staging → H2D → slot reuse — via
//!   `kokorin_backend::transfer::upload_file_range` or the same pattern.
//!   Loader host footprint is constant regardless of model size; the
//!   engine's gate sanity check reserves only that ring
//!   ([`HOST_RING_RESERVE_GIB`]).
//! - **Only-next-phase rule.** At most ONE pending upload job is in
//!   flight; `submit` while busy fails loud with
//!   [`MemError::PrefetchBusy`]. No N+2 lookahead, no host residency for
//!   finished phases.
//!
//! The engine is generic over [`UploadJob`], so this crate does NOT depend
//! on the component crates — encoder/dit/vae supply the concrete jobs.
//! Uploads are memcpys into a device buffer, not kernel
//! dispatches: no `TileSpec` — the bounded-dispatch rule governs kernel
//! launches only, consistent with the existing upload paths.
//!
//! The worker creates its dedicated non-blocking `HipStream` INSIDE the
//! spawned thread ([`UploadStreamProvider`]; production wiring:
//! `HipStream::create_non_blocking`), synchronizes it after the job
//! finished — on `wait()` Ok the uploaded weights are visible device-wide —
//! and reports every failure loud through [`MemError::PrefetchWorkerFailed`]
//! naming the job. On Err the caller may re-run the same job inline
//! (degrade-to-sync); a preflight refusal in `submit` means the orchestrator
//! loads synchronously at the boundary instead (the documented park
//! fallback).

use crate::cap::MemoryGate;
use crate::chain::{FreeVramGibFn, PREFLIGHT_MARGIN_GIB};
use crate::error::MemError;
use kokorin_backend::HipStream;
use std::fmt;
use std::sync::atomic::{AtomicBool, Ordering};
use std::sync::Arc;
use std::thread::JoinHandle;

/// Host-RAM reservation sanity-checked through the [`MemoryGate`] before a
/// job runs: the sliding pinned staging ring (4 × 16 MiB = 64 MiB) plus
/// slack, kept tiny on purpose. The real host-safety property is that the
/// ring is CONSTANT — not that it is small.
pub const HOST_RING_RESERVE_GIB: f64 = 0.1;

/// One chunked disk→VRAM upload of a single component's weights.
///
/// Contract for implementations:
///
/// - `run` MUST stream the weights through the passed stream with the
///   sliding chunked pipeline —
///   `kokorin_backend::transfer::upload_file_range` or the same pattern:
///   constant pinned ring, parallel `pread` → pinned slot → H2D → reuse.
///   NEVER a whole-model host buffer.
/// - `run` MUST hand produced device buffers to a recipient the job itself
///   owns (channel or shared slot) so the orchestrator can pick them up
///   after `wait()`.
/// - `run` MUST observe `cancel` between chunks and return
///   [`MemError::Cancelled`] promptly when it is set.
pub trait UploadJob: Send + Sync {
    /// Job name for error messages ("dit-weights", "lm-q8", …).
    fn name(&self) -> &str;
    /// VRAM footprint in GiB for the submit-time preflight.
    fn gib(&self) -> f64;
    /// Streams the weights to VRAM on the worker thread. Copies MUST use
    /// the passed stream; the worker synchronizes it after this returns.
    fn run(&self, stream: &HipStream, cancel: &AtomicBool) -> Result<(), MemError>;
}

/// Stream source for the prefetch worker. Injectable so CPU-only tests run
/// the engine without touching HIP; production wires
/// [`NonBlockingStreamProvider`]. Both calls run on the worker thread, so a
/// stream-creation failure surfaces through `wait()` like any other worker
/// error — nothing silent.
pub trait UploadStreamProvider: Send + Sync {
    /// Creates the dedicated upload stream (production:
    /// `HipStream::create_non_blocking`).
    fn create(&self) -> Result<HipStream, MemError>;
    /// Synchronizes the stream after the job finished (production:
    /// `HipStream::synchronize`), making the uploaded weights visible
    /// device-wide before `wait()` reports Ok.
    fn synchronize(&self, stream: &HipStream) -> Result<(), MemError>;
}

/// Production stream provider: a dedicated non-blocking HIP stream, created
/// and synchronized on the prefetch worker thread.
#[derive(Debug)]
pub struct NonBlockingStreamProvider;

impl UploadStreamProvider for NonBlockingStreamProvider {
    fn create(&self) -> Result<HipStream, MemError> {
        Ok(HipStream::create_non_blocking()?)
    }

    fn synchronize(&self, stream: &HipStream) -> Result<(), MemError> {
        Ok(stream.synchronize()?)
    }
}

/// One accepted upload: its name (for error messages) and the worker thread
/// joining it. A job stays in flight until `wait()` joins it — that is the
/// engine's only "busy" state, which is what enforces the only-next-phase
/// rule.
struct InFlight {
    job_name: String,
    handle: JoinHandle<Result<(), MemError>>,
}

/// Background prefetch engine: thread-per-job. `spawn` wires the checks and
/// the stream source but starts no thread; `submit` runs the preflights and
/// spawns the worker; `wait` joins it and clears the slot so the engine can
/// take the next job.
pub struct PrefetchEngine {
    free_vram_gib: FreeVramGibFn,
    gate: MemoryGate,
    streams: Arc<dyn UploadStreamProvider>,
    cancel: Arc<AtomicBool>,
    in_flight: Option<InFlight>,
}

impl fmt::Debug for PrefetchEngine {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        f.debug_struct("PrefetchEngine")
            .field("free_vram_gib", &"<injectable fn>")
            .field("gate", &self.gate)
            .field("streams", &"<provider>")
            .field("cancelled", &self.is_cancelled())
            .field("in_flight", &self.in_flight.as_ref().map(|j| &j.job_name))
            .finish()
    }
}

/// The worker thread body: create the stream, run the job, synchronize.
/// Every failure returns as the job's error and is wrapped with the job
/// name by `wait`.
fn run_worker(
    job: Arc<dyn UploadJob>,
    streams: Arc<dyn UploadStreamProvider>,
    cancel: Arc<AtomicBool>,
) -> Result<(), MemError> {
    if cancel.load(Ordering::SeqCst) {
        return Err(MemError::Cancelled);
    }
    // Dedicated upload stream, created on THIS thread so a creation failure
    // travels the same loud path as every other worker error.
    let stream = streams.create()?;
    let job_result = job.run(&stream, &cancel);
    // Synchronize UNCONDITIONALLY — on the job-error path too. A failing
    // job may have queued async H2D copies whose device buffers the caller
    // frees before re-running the job inline (degrade-to-sync); dropping a
    // buffer while a copy is still in flight is device-side UB, so the
    // failure path must drain the stream as well. On that path the sync
    // RESULT is deliberately not surfaced — the job's own error is what
    // gets reported — and conforming jobs (`upload_file_range`) self-sync
    // per chunk, so for them this is a cheap no-op.
    let sync_result = streams.synchronize(&stream);
    drop(stream);
    job_result.and(sync_result)
}

impl PrefetchEngine {
    /// Wires the engine with injectable free-VRAM query, host-RAM gate and
    /// stream source. No thread is started here.
    pub fn spawn(
        free_vram_gib: FreeVramGibFn,
        gate: MemoryGate,
        streams: Arc<dyn UploadStreamProvider>,
    ) -> Self {
        Self {
            free_vram_gib,
            gate,
            streams,
            cancel: Arc::new(AtomicBool::new(false)),
            in_flight: None,
        }
    }

    /// Production wiring: dedicated non-blocking stream
    /// (`HipStream::create_non_blocking`), created inside the worker thread.
    pub fn spawn_non_blocking(free_vram_gib: FreeVramGibFn, gate: MemoryGate) -> Self {
        Self::spawn(free_vram_gib, gate, Arc::new(NonBlockingStreamProvider))
    }

    /// Admits the ONE allowed pending upload job (the next phase's
    /// component). Checks, in order:
    ///
    /// 1. busy → [`MemError::PrefetchBusy`] (only-next-phase rule);
    /// 2. host-RAM sanity through the gate: a job's host cost is the
    ///    constant pinned ring ([`HOST_RING_RESERVE_GIB`]), never the model
    ///    size; a gate refusal fails loud without spawning;
    /// 3. VRAM preflight on the caller thread: free must cover
    ///    `job.gib() + 0.5 GiB`; on failure returns
    ///    [`MemError::PreflightFailed`] and does NOT spawn — the
    ///    orchestrator loads synchronously at the boundary instead.
    pub fn submit(&mut self, job: Arc<dyn UploadJob>) -> Result<(), MemError> {
        if let Some(current) = self.in_flight.as_ref() {
            return Err(MemError::PrefetchBusy {
                current: current.job_name.clone(),
            });
        }

        self.gate.check(0.0, HOST_RING_RESERVE_GIB)?;

        let free_gib = (self.free_vram_gib)()?;
        if free_gib < job.gib() + PREFLIGHT_MARGIN_GIB {
            return Err(MemError::PreflightFailed {
                name: job.name().to_owned(),
                need_gib: job.gib(),
                free_gib,
            });
        }

        let job_name = job.name().to_owned();
        let cancel = Arc::clone(&self.cancel);
        let streams = Arc::clone(&self.streams);
        let handle = std::thread::Builder::new()
            .name(format!("kokorin-prefetch-{job_name}"))
            .spawn(move || run_worker(job, streams, cancel))
            .map_err(|error| MemError::PrefetchWorkerFailed {
                job: job_name.clone(),
                source: format!("spawning prefetch worker failed: {error}"),
            })?;
        self.in_flight = Some(InFlight { job_name, handle });
        Ok(())
    }

    /// Joins the worker, if any (no-op Ok when nothing was submitted), and
    /// clears the slot so the engine can take the next job. Every worker
    /// failure — job error, cancel, stream creation/sync failure, panic —
    /// surfaces loud as [`MemError::PrefetchWorkerFailed`] naming the job;
    /// the caller may then re-run the same job inline (degrade-to-sync).
    /// Deliberately non-consuming (`&mut self`): the engine survives its
    /// wait and can be resubmitted, so one orchestrator holds one engine
    /// across phases.
    pub fn wait(&mut self) -> Result<(), MemError> {
        let Some(flight) = self.in_flight.take() else {
            return Ok(());
        };
        let InFlight { job_name, handle } = flight;
        match handle.join() {
            Ok(Ok(())) => Ok(()),
            Ok(Err(error)) => Err(MemError::PrefetchWorkerFailed {
                job: job_name,
                source: error.to_string(),
            }),
            Err(panic) => Err(MemError::PrefetchWorkerFailed {
                job: job_name,
                source: format!("prefetch worker panicked: {panic:?}"),
            }),
        }
    }

    /// Signals the in-flight job to stop between chunks. A job already
    /// finished still reports Ok from `wait`; a later submit runs a worker
    /// that observes the flag and fails loud with [`MemError::Cancelled`]
    /// — the flag is engine-latched, so a cancelled pipeline spawns a fresh
    /// engine rather than reusing this one.
    pub fn cancel(&self) {
        self.cancel.store(true, Ordering::SeqCst);
    }

    /// Whether cancellation was signalled on this engine.
    pub fn is_cancelled(&self) -> bool {
        self.cancel.load(Ordering::SeqCst)
    }

    /// True while a submitted job has not been joined yet: the engine holds
    /// one pending upload, so `submit` would refuse.
    pub fn is_busy(&self) -> bool {
        self.in_flight.is_some()
    }
}

impl Drop for PrefetchEngine {
    fn drop(&mut self) {
        // Never leak a running uploader: ask it to stop, then join it. The
        // outcome has no receiver by now, so Drop is the one place allowed
        // to be silent about the result.
        self.cancel();
        if let Some(flight) = self.in_flight.take() {
            let _ = flight.handle.join();
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use kokorin_config::MemoryConfig;
    use std::ffi::c_void;
    use std::sync::Mutex;
    use std::thread::ThreadId;
    use std::time::Duration;

    /// A `HipStream` whose raw pointer is null — the backend's own "no
    /// stream" sentinel (`transfer.rs` maps `Option<&HipStream>::None` to
    /// `null_mut()`): copies against it run synchronous and `Drop` on a
    /// null raw is a no-op. The fake jobs never dereference it and the fake
    /// provider owns synchronize, so no HIP call happens and the test stays
    /// CPU-only. `transmute` is compile-time layout-checked: a second field in
    /// `HipStream` breaks this module loudly instead of misbehaving.
    fn inert_stream() -> HipStream {
        unsafe { std::mem::transmute::<*mut c_void, HipStream>(std::ptr::null_mut::<c_void>()) }
    }

    /// Fake provider: hands out inert streams, counts synchronizations.
    struct FakeStreams {
        sync_calls: Mutex<usize>,
    }

    impl FakeStreams {
        fn new() -> Arc<Self> {
            Arc::new(Self {
                sync_calls: Mutex::new(0),
            })
        }
    }

    impl UploadStreamProvider for FakeStreams {
        fn create(&self) -> Result<HipStream, MemError> {
            Ok(inert_stream())
        }

        fn synchronize(&self, _stream: &HipStream) -> Result<(), MemError> {
            *self.sync_calls.lock().unwrap() += 1;
            Ok(())
        }
    }

    /// Fake provider whose stream creation fails: models a device without
    /// HIP so the worker's create-path failure can be observed through wait.
    struct NoStreamProvider;

    impl UploadStreamProvider for NoStreamProvider {
        fn create(&self) -> Result<HipStream, MemError> {
            Err(MemError::Backend(kokorin_backend::BackendError::HipError {
                code: 1,
                message: "no device".to_owned(),
            }))
        }

        fn synchronize(&self, _stream: &HipStream) -> Result<(), MemError> {
            Ok(())
        }
    }

    /// Behavior of a fake job: gets the inert stream and the cancel flag.
    type FakeRun = Box<dyn Fn(&HipStream, &AtomicBool) -> Result<(), MemError> + Send + Sync>;

    /// CPU-only fake upload job: records the thread it ran on, behavior
    /// injected per test.
    struct FakeJob {
        name: &'static str,
        gib: f64,
        run: FakeRun,
        ran_on: Mutex<Option<ThreadId>>,
    }

    impl UploadJob for FakeJob {
        fn name(&self) -> &str {
            self.name
        }

        fn gib(&self) -> f64 {
            self.gib
        }

        fn run(&self, stream: &HipStream, cancel: &AtomicBool) -> Result<(), MemError> {
            *self.ran_on.lock().unwrap() = Some(std::thread::current().id());
            (self.run)(stream, cancel)
        }
    }

    type Job = Arc<FakeJob>;

    fn instant_job(name: &'static str) -> Job {
        Arc::new(FakeJob {
            name,
            gib: 0.1,
            run: Box::new(|_stream, _cancel| Ok(())),
            ran_on: Mutex::new(None),
        })
    }

    fn failing_job(name: &'static str, message: &'static str) -> Job {
        Arc::new(FakeJob {
            name,
            gib: 0.1,
            run: Box::new(move |_stream, _cancel| {
                Err(MemError::PrefetchFailed(message.to_owned()))
            }),
            ran_on: Mutex::new(None),
        })
    }

    /// Blocks until `released` or `cancel` is set, polling at 1 ms — models
    /// a long upload whose chunks can be cancelled between chunks.
    fn blocking_job(name: &'static str, released: Arc<AtomicBool>) -> Job {
        Arc::new(FakeJob {
            name,
            gib: 0.1,
            run: Box::new(move |_stream, cancel| loop {
                if cancel.load(Ordering::SeqCst) {
                    return Err(MemError::Cancelled);
                }
                if released.load(Ordering::SeqCst) {
                    return Ok(());
                }
                std::thread::sleep(Duration::from_millis(1));
            }),
            ran_on: Mutex::new(None),
        })
    }

    fn open_gate() -> MemoryGate {
        let config = MemoryConfig {
            max_ram_gib: 100.0,
            ram_cache_gib: 100.0,
            headroom_gib: 0.0,
            gate_margin_gib: 0.0,
            ..Default::default()
        };
        MemoryGate::new(&config, Box::new(|| Ok(100.0)))
    }

    fn test_engine(free_gib: Arc<Mutex<f64>>) -> PrefetchEngine {
        PrefetchEngine::spawn(
            Box::new(move || Ok(*free_gib.lock().unwrap())),
            open_gate(),
            FakeStreams::new(),
        )
    }

    #[test]
    fn submit_wait_submit_again_reuses_the_engine() {
        let mut engine = test_engine(Arc::new(Mutex::new(100.0)));
        let first = instant_job("first");
        engine.submit(first).unwrap();
        engine.wait().unwrap();
        assert!(!engine.is_busy());

        let second = instant_job("second");
        engine.submit(second.clone()).unwrap();
        engine.wait().unwrap();
        assert!(!engine.is_busy());
        assert_ne!(
            second.ran_on.lock().unwrap().unwrap(),
            std::thread::current().id()
        );
    }

    #[test]
    fn successful_job_runs_on_a_worker_thread() {
        let mut engine = test_engine(Arc::new(Mutex::new(100.0)));
        let job = instant_job("thread-check");
        engine.submit(job.clone()).unwrap();
        engine.wait().unwrap();
        assert_ne!(
            job.ran_on.lock().unwrap().unwrap(),
            std::thread::current().id(),
            "the upload must run off the caller thread"
        );
    }

    #[test]
    fn worker_synchronizes_the_stream_before_returning() {
        let streams = FakeStreams::new();
        let mut engine =
            PrefetchEngine::spawn(Box::new(|| Ok(100.0)), open_gate(), streams.clone());
        let job = instant_job("sync-check");
        engine.submit(job).unwrap();
        engine.wait().unwrap();
        assert_eq!(*streams.sync_calls.lock().unwrap(), 1);
    }

    #[test]
    fn worker_synchronizes_even_when_the_job_fails() {
        let streams = FakeStreams::new();
        let mut engine =
            PrefetchEngine::spawn(Box::new(|| Ok(100.0)), open_gate(), streams.clone());
        let job = failing_job("doomed", "disk read failed");
        engine.submit(job).unwrap();
        assert!(engine.wait().is_err());
        // The failure path drains the stream too: queued async copies must
        // finish before the caller frees the failed job's buffers and
        // re-runs inline (degrade-to-sync) — else device-side UB.
        assert_eq!(*streams.sync_calls.lock().unwrap(), 1);
    }

    #[test]
    fn submit_while_busy_refuses_naming_the_current_job() {
        let released = Arc::new(AtomicBool::new(false));
        let mut engine = test_engine(Arc::new(Mutex::new(100.0)));
        let blocker = blocking_job("blocker", Arc::clone(&released));
        engine.submit(blocker).unwrap();
        assert!(engine.is_busy());

        let second = instant_job("second");
        match engine.submit(second.clone()).unwrap_err() {
            MemError::PrefetchBusy { current } => assert_eq!(current, "blocker"),
            other => panic!("expected PrefetchBusy, got {other:?}"),
        }
        assert!(second.ran_on.lock().unwrap().is_none());

        released.store(true, Ordering::SeqCst);
        engine.wait().unwrap();
        // Freed slot: the refused job is admitted after wait.
        engine.submit(second).unwrap();
        engine.wait().unwrap();
    }

    #[test]
    fn wait_surfaces_the_worker_error_naming_the_job() {
        let mut engine = test_engine(Arc::new(Mutex::new(100.0)));
        let job = failing_job("doomed", "disk read failed");
        engine.submit(job.clone()).unwrap();
        match engine.wait().unwrap_err() {
            MemError::PrefetchWorkerFailed { job, source } => {
                assert_eq!(job, "doomed");
                assert!(source.contains("disk read failed"), "{source}");
            }
            other => panic!("expected PrefetchWorkerFailed, got {other:?}"),
        }
        // The failed wait freed the slot.
        assert!(!engine.is_busy());
    }

    #[test]
    fn cancel_unblocks_a_blocked_fake_job() {
        let mut engine = test_engine(Arc::new(Mutex::new(100.0)));
        let blocker = blocking_job("blocker", Arc::new(AtomicBool::new(false)));
        engine.submit(blocker).unwrap();
        engine.cancel();
        match engine.wait().unwrap_err() {
            MemError::PrefetchWorkerFailed { job, source } => {
                assert_eq!(job, "blocker");
                assert!(source.contains("cancelled"), "{source}");
            }
            other => panic!("expected PrefetchWorkerFailed, got {other:?}"),
        }
    }

    #[test]
    fn preflight_refusal_does_not_spawn() {
        let free = Arc::new(Mutex::new(100.0));
        let mut engine = test_engine(Arc::clone(&free));
        let job = instant_job("big-job"); // gib 0.1, needs 0.6 free

        *free.lock().unwrap() = 0.2;
        match engine.submit(job.clone()).unwrap_err() {
            MemError::PreflightFailed {
                name,
                need_gib,
                free_gib,
            } => {
                assert_eq!(name, "big-job");
                assert!((need_gib - 0.1).abs() < 1e-9, "{need_gib}");
                assert!((free_gib - 0.2).abs() < 1e-9, "{free_gib}");
            }
            other => panic!("expected PreflightFailed, got {other:?}"),
        }
        assert!(!engine.is_busy());
        assert!(
            job.ran_on.lock().unwrap().is_none(),
            "preflight refusal must not spawn the worker"
        );

        // Same engine, enough free VRAM: the job is admitted.
        *free.lock().unwrap() = 100.0;
        engine.submit(job.clone()).unwrap();
        engine.wait().unwrap();
    }

    #[test]
    fn gate_refusal_does_not_spawn() {
        // max_ram_gib below the 0.1 GiB ring reserve: the cap leg refuses.
        let config = MemoryConfig {
            max_ram_gib: 0.05,
            ram_cache_gib: 100.0,
            headroom_gib: 0.0,
            gate_margin_gib: 0.0,
            ..Default::default()
        };
        let gate = MemoryGate::new(&config, Box::new(|| Ok(100.0)));
        let mut engine = PrefetchEngine::spawn(Box::new(|| Ok(100.0)), gate, FakeStreams::new());
        let job = instant_job("ring-only");
        assert!(matches!(
            engine.submit(job.clone()).unwrap_err(),
            MemError::CapExceeded { .. }
        ));
        assert!(!engine.is_busy());
        assert!(job.ran_on.lock().unwrap().is_none());
    }

    #[test]
    fn stream_creation_failure_surfaces_through_wait() {
        let mut engine = PrefetchEngine::spawn(
            Box::new(|| Ok(100.0)),
            open_gate(),
            Arc::new(NoStreamProvider),
        );
        let job = instant_job("no-stream");
        // submit succeeds — the stream is created inside the worker thread.
        engine.submit(job.clone()).unwrap();
        match engine.wait().unwrap_err() {
            MemError::PrefetchWorkerFailed { job, source } => {
                assert_eq!(job, "no-stream");
                assert!(source.contains("no device"), "{source}");
            }
            other => panic!("expected PrefetchWorkerFailed, got {other:?}"),
        }
    }

    #[test]
    fn wait_without_a_job_is_a_noop() {
        let mut engine = test_engine(Arc::new(Mutex::new(100.0)));
        assert!(engine.wait().is_ok());
        assert!(!engine.is_busy());
    }

    #[test]
    fn cancelling_before_submit_fails_the_next_job_loud() {
        let mut engine = test_engine(Arc::new(Mutex::new(100.0)));
        engine.cancel();
        assert!(engine.is_cancelled());
        let job = instant_job("post-cancel");
        engine.submit(job.clone()).unwrap();
        match engine.wait().unwrap_err() {
            MemError::PrefetchWorkerFailed { job, source } => {
                assert_eq!(job, "post-cancel");
                assert!(source.contains("cancelled"), "{source}");
            }
            other => panic!("expected PrefetchWorkerFailed, got {other:?}"),
        }
    }
}
