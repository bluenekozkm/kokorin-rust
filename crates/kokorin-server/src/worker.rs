//! Job worker for the HTTP server: moves a submitted
//! [`SpawnedJob`] onto a dedicated OS thread and translates the
//! [`kokorin_jobs::JobEvent`] stream into shared server state.
//!
//! Logging: every job event surfaces in the `tracing` log — `Log` lines are
//! forwarded verbatim (stage banners, per-stage/per-step timings, pipeline
//! warnings), phase transitions log their wall-clock durations into a
//! per-phase ledger that is summarized when the job settles, so the slowest
//! (or wedged) stage is visible from the server log alone. Errors are never
//! silent: failures, panics and history-append problems are all logged.
//!
//! Threading model: the kokorin-jobs pipeline is a
//! synchronous, std-threaded library with a cooperative [`CancelToken`], so a
//! job runs on its own `std::thread` — never on a tokio worker. Exactly one
//! job executes at a time; the router reserves the busy slot before spawning
//! and the worker releases it when the job settles (done | failed | cancelled).
//!
//! Testability: execution goes through the [`JobExecutor`] trait object held by
//! `AppState`. Production installs [`PipelineExecutor`] (which calls
//! [`kokorin_jobs::run_generation_job`]); tests inject stubs that emit fake
//! events, so the whole worker/progress/cancel machinery runs CPU-only without
//! GPU or weights.

use std::any::Any;
use std::sync::{Arc, Mutex};
use std::time::Instant;

use kokorin_config::Config;
use kokorin_jobs::{
    run_generation_job, GenerationJobParams, JobError, JobEvent, JobHooks, JobPhase,
};
use kokorin_store::{now_rfc3339, JobRow, Store};

use crate::models::JobProgress;
use crate::router::{AppState, AppStateInner};

// ---------------------------------------------------------------------------
// Job status vocabulary
// ---------------------------------------------------------------------------

/// Status of the current or last job, as reported by `GET /api/job`.
/// (No job yet is rendered as `"idle"` by the router, not as a variant.)
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum JobStatus {
    Queued,
    Encoding,
    Running,
    Decoding,
    Saving,
    Done,
    Cancelled,
    Failed,
}

impl JobStatus {
    pub fn as_str(&self) -> &'static str {
        match self {
            JobStatus::Queued => "queued",
            JobStatus::Encoding => "encoding",
            JobStatus::Running => "running",
            JobStatus::Decoding => "decoding",
            JobStatus::Saving => "saving",
            JobStatus::Done => "done",
            JobStatus::Cancelled => "cancelled",
            JobStatus::Failed => "failed",
        }
    }
}

// ---------------------------------------------------------------------------
// Executor abstraction
// ---------------------------------------------------------------------------

/// One executable job handed to a [`JobExecutor`]: the unified params, the
/// request's `negative_prompt` (which [`GenerationJobParams`] cannot carry —
/// see [`PipelineExecutor::execute`]), the resolved seed and the config
/// snapshot of the submitted request's config.
pub struct SpawnedJob {
    pub job_id: String,
    pub params: GenerationJobParams,
    pub negative_prompt: Option<String>,
    /// Actual seed this job runs with (reported to the client at submit time).
    pub seed: u64,
    pub config: Config,
}

/// Execution strategy for the worker. The real implementation runs the shared
/// `kokorin-jobs` pipeline; tests replace it with a stub that sleeps and emits
/// fake [`JobEvent`]s through the supplied [`JobHooks`].
pub trait JobExecutor: Send + Sync + 'static {
    fn execute(&self, job: SpawnedJob, hooks: JobHooks) -> Result<(), JobError>;
}

/// Production executor: runs the one shared execution path of `kokorin-jobs`.
pub struct PipelineExecutor;

impl JobExecutor for PipelineExecutor {
    fn execute(&self, job: SpawnedJob, hooks: JobHooks) -> Result<(), JobError> {
        run_generation_job(&job.params, &job.config, &hooks)
    }
}

// ---------------------------------------------------------------------------
// Worker thread + event mapping
// ---------------------------------------------------------------------------

/// Everything the history record needs, snapshotted BEFORE `SpawnedJob` is
/// moved into the executor — a panicking executor takes its arguments with
/// it, so the settle path (including the panic one) can no longer read them.
struct JobRecordContext {
    job_id: String,
    prompt: String,
    negative_prompt: Option<String>,
    seed: u64,
    steps: u32,
    height: u32,
    width: u32,
    refs: usize,
}

/// Spawns the worker thread for a job whose busy slot is already reserved in
/// `app.inner`. Job events update the shared state until the job settles;
/// completion sets the terminal status (`done` | `cancelled` | `failed`), the
/// error message and the job duration, then records the job row in the
/// store's `job` table on this worker thread.
pub fn spawn_job(app: &AppState, job: SpawnedJob) {
    tracing::info!(
        job_id = %job.job_id,
        kind = "generate",
        refs = job.params.refs.len(),
        seed = job.seed,
        "job accepted"
    );
    let record_ctx = JobRecordContext {
        job_id: job.job_id.clone(),
        prompt: job.params.prompt.clone(),
        negative_prompt: job.negative_prompt.clone(),
        seed: job.seed,
        steps: job.params.steps,
        height: job.params.height,
        width: job.params.width,
        refs: job.params.refs.len(),
    };

    let (cancel_flag, hooks, store) = {
        let inner = app.inner.lock().expect("lock server state");
        let hooks = JobHooks::new(event_sink(
            app.inner.clone(),
            job.job_id.clone(),
            Arc::clone(&inner.store),
        ))
        .with_cancel(inner.cancel_token.clone());
        (inner.cancel_token.clone(), hooks, inner.store.clone())
    };

    let executor = app.executor.clone();
    let shared = app.inner.clone();
    let started = Instant::now();
    let created_at = now_rfc3339();

    std::thread::Builder::new()
        .name(format!("kokorin-job-{}", job.job_id))
        .spawn(move || {
            tracing::info!(job_id = %record_ctx.job_id, "job started");
            // A panicking executor must NOT wedge the busy slot: catch the
            // unwind here so the job settles as failed and the slot is
            // released like any other failure.
            let result = std::panic::catch_unwind(std::panic::AssertUnwindSafe(|| {
                executor.execute(job, hooks)
            }));
            let duration_ms = u64::try_from(started.elapsed().as_millis()).unwrap_or(u64::MAX);

            let (outcome, panicked): (Result<(), JobError>, bool) = match result {
                Ok(inner) => (inner, false),
                Err(payload) => {
                    let detail = panic_payload_message(payload.as_ref());
                    tracing::error!(
                        job_id = %record_ctx.job_id,
                        panic = detail.as_deref().unwrap_or("<non-string panic payload>"),
                        "job executor panicked"
                    );
                    let message = match detail {
                        Some(detail) => format!("job executor panicked: {detail}"),
                        None => "job executor panicked".to_string(),
                    };
                    (Err(JobError::Other(message)), true)
                }
            };
            let error_message = outcome.as_ref().err().map(|err| err.to_string());

            // Close the still-open phase so the ledger covers failed runs too
            // (a job wedged in a stage reports exactly how long it sat there).
            let phase_durations = {
                let mut inner = shared.lock().expect("lock server state");
                close_open_phase(&mut inner, &record_ctx.job_id);
                std::mem::take(&mut inner.phase_durations_ms)
            };

            let (status, output_sha) = {
                let mut inner = shared.lock().expect("lock server state");
                inner.is_busy = false;
                inner.duration_ms = Some(u128::from(duration_ms));
                let status = match &outcome {
                    // The output PNG is in the store: report success even if a
                    // late cancel request raced the finish.
                    Ok(()) => JobStatus::Done,
                    Err(err) => {
                        inner.error = Some(err.to_string());
                        if !panicked && cancel_flag.is_cancelled() {
                            JobStatus::Cancelled
                        } else {
                            JobStatus::Failed
                        }
                    }
                };
                inner.status = status;
                (status, inner.output_sha.clone())
            };

            // One lifecycle line per terminal state: ok at info, cancelled at
            // info (expected client action), anything else failed at error.
            // Every line carries the per-phase duration ledger so the slowest
            // stage is readable straight from the summary.
            match status {
                JobStatus::Done => tracing::info!(
                    job_id = %record_ctx.job_id,
                    duration_ms,
                    phases = %phase_summary(&phase_durations),
                    "job finished ok"
                ),
                JobStatus::Cancelled => tracing::info!(
                    job_id = %record_ctx.job_id,
                    duration_ms,
                    phases = %phase_summary(&phase_durations),
                    "job cancelled"
                ),
                _ => tracing::error!(
                    job_id = %record_ctx.job_id,
                    duration_ms,
                    phases = %phase_summary(&phase_durations),
                    error = error_message.as_deref().unwrap_or("<no error message>"),
                    "job failed"
                ),
            }

            // History lives in the store's `job` table; the record happens on
            // this worker thread AFTER the state settle.
            let record_job_id = record_ctx.job_id.clone();
            let row = JobRow {
                job_id: record_ctx.job_id,
                prompt: record_ctx.prompt,
                negative_prompt: record_ctx.negative_prompt,
                seed: record_ctx.seed as i64,
                steps: record_ctx.steps as i64,
                height: record_ctx.height as i64,
                width: record_ctx.width as i64,
                refs: record_ctx.refs as i64,
                status: status.as_str().to_string(),
                error: error_message,
                created_at,
                duration_ms: Some(duration_ms as i64),
                output_sha,
            };
            if let Err(err) = store.record_job(&row) {
                tracing::warn!(
                    job_id = %record_job_id,
                    error = %err,
                    "failed to record job history"
                );
            }
        })
        .expect("spawn kokorin job worker thread");
}

/// Extracts a readable message from a panic payload (String or &str);
/// non-string payloads (custom Any values) yield None.
fn panic_payload_message(payload: &(dyn Any + Send)) -> Option<String> {
    if let Some(message) = payload.downcast_ref::<String>() {
        Some(message.clone())
    } else {
        payload
            .downcast_ref::<&'static str>()
            .map(|message| (*message).to_string())
    }
}

/// Closes the currently open phase into the per-phase duration ledger,
/// logging its wall-clock duration. No-op when no phase is open (before the
/// first phase event, or after the terminal `Done` marker).
fn close_open_phase(inner: &mut AppStateInner, job_id: &str) {
    let Some(started) = inner.phase_started_at.take() else {
        return;
    };
    let duration_ms = started.elapsed().as_millis();
    let name = inner.phase.clone().unwrap_or_else(|| "queued".to_string());
    inner.phase_durations_ms.push((name.clone(), duration_ms));
    let total_ms = inner.started_at.map(|submit| submit.elapsed().as_millis());
    match total_ms {
        Some(total_ms) => tracing::info!(
            job_id = %job_id,
            phase = %name,
            duration_ms,
            total_ms,
            "phase finished"
        ),
        None => tracing::info!(
            job_id = %job_id,
            phase = %name,
            duration_ms,
            "phase finished"
        ),
    }
}

/// One-line phase ledger with the slowest stage flagged:
/// `embed=1.20s denoise=30.11s decode=2.50s save=0.03s (longest: denoise)`.
fn phase_summary(durations: &[(String, u128)]) -> String {
    let Some((longest_name, longest_ms)) = durations.iter().max_by_key(|(_, ms)| *ms) else {
        return "<no phase events>".to_string();
    };
    let mut parts: Vec<String> = durations
        .iter()
        .map(|(name, ms)| format!("{name}={:.2}s", *ms as f64 / 1000.0))
        .collect();
    parts.push(format!(
        "(longest: {longest_name} {:.2}s)",
        *longest_ms as f64 / 1000.0
    ));
    parts.join(" ")
}

/// Builds the event-sink closure that maps job events onto the shared state
/// (guarded against stale events from a no-longer-current job) and records
/// preview digests into the store as they arrive.
fn event_sink(
    shared: Arc<Mutex<AppStateInner>>,
    job_id: String,
    store: Arc<Store>,
) -> Arc<dyn Fn(&JobEvent) + Send + Sync> {
    Arc::new(move |event| {
        if let JobEvent::Preview { step, sha } = event {
            if let Err(err) = store.add_job_preview(&job_id, *step, sha) {
                tracing::warn!(
                    job_id = %job_id,
                    step,
                    error = %err,
                    "cannot record preview"
                );
            }
        }
        let mut inner = shared.lock().expect("lock server state");
        apply_job_event(&mut inner, &job_id, event);
    })
}

/// Maps one [`JobEvent`] onto the shared state: phases to status/phase,
/// steps to step/total, previews to the public preview URL. Every event also
/// surfaces in the `tracing` log: `Log` lines are forwarded verbatim (stage
/// banners, per-stage/per-step timings, pipeline warnings), phase
/// transitions update the duration ledger, steps log at debug.
pub fn apply_job_event(inner: &mut AppStateInner, job_id: &str, event: &JobEvent) {
    // Stale events from a job that is no longer the current one are ignored.
    if inner.current_job_id.as_deref() != Some(job_id) {
        return;
    }
    match event {
        JobEvent::Phase(phase) => {
            let (phase_name, status) = match phase {
                JobPhase::Embed => ("embed", JobStatus::Encoding),
                JobPhase::Denoise => ("denoise", JobStatus::Running),
                JobPhase::Decode => ("decode", JobStatus::Decoding),
                JobPhase::Save => ("save", JobStatus::Saving),
                // Terminal marker: the worker thread confirms with the actual
                // result; the phase label keeps the last processing phase.
                JobPhase::Done => ("save", JobStatus::Done),
            };
            close_open_phase(inner, job_id);
            if *phase != JobPhase::Done {
                inner.phase_started_at = Some(Instant::now());
                tracing::info!(job_id = %job_id, phase = phase_name, "phase started");
            }
            inner.phase = Some(phase_name.to_string());
            inner.status = status;
        }
        JobEvent::Step { step, total } => {
            inner.current_step = (*step).min(u32::MAX as usize) as u32;
            inner.total_steps = (*total).min(u32::MAX as usize) as u32;
            if matches!(
                inner.status,
                JobStatus::Queued | JobStatus::Encoding | JobStatus::Decoding | JobStatus::Saving
            ) {
                inner.status = JobStatus::Running;
            }
            tracing::debug!(job_id = %job_id, step = *step, total = *total, "denoise step");
        }
        JobEvent::Preview { step, sha } => {
            inner.preview_url = Some(format!("/image/{job_id}/previews/step_{:03}.png", step + 1));
            tracing::info!(job_id = %job_id, preview_sha = %sha, "preview stored");
        }
        JobEvent::Output { sha } => {
            inner.output_sha = Some(sha.clone());
            tracing::info!(job_id = %job_id, output_sha = %sha, "output stored");
        }
        // Seed/cache-key resolution is job identity, not progress: debug log
        // only, the public state carries neither.
        JobEvent::Seed { seed } => {
            tracing::debug!(job_id = %job_id, seed = *seed, "seed resolved");
        }
        JobEvent::CacheKey { key } => {
            tracing::debug!(job_id = %job_id, cache_key = %key, "embed cache key resolved");
        }
        // Detailed pipeline lines (stage banners, model-load/decode/save
        // timings, fallback warnings) reach the server log verbatim — the
        // only place stage-level timing lives in serve mode.
        JobEvent::Log(line) => {
            tracing::info!(job_id = %job_id, "{line}");
        }
    }
}

/// Snapshot of the shared state as the API's [`JobProgress`] response.
/// No job yet (`current_job_id == None`) renders as status `"idle"`.
pub fn job_progress(inner: &AppStateInner) -> JobProgress {
    JobProgress {
        job_id: inner.current_job_id.clone().unwrap_or_default(),
        status: if inner.current_job_id.is_none() {
            "idle".to_string()
        } else {
            inner.status.as_str().to_string()
        },
        step: inner.current_step,
        total_steps: inner.total_steps,
        preview_url: inner.preview_url.clone(),
        phase: inner.phase.clone(),
        error: inner.error.clone(),
        seed: inner.seed,
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    fn test_state() -> AppStateInner {
        let dir = tempfile::tempdir().expect("tempdir");
        let store = Arc::new(Store::open(dir.path().to_path_buf()).expect("store"));
        let mut inner = AppStateInner::new(store, dir.path().to_path_buf());
        inner.current_job_id = Some("job_x".to_string());
        inner
    }

    #[test]
    fn status_vocabulary_is_stable() {
        assert_eq!(JobStatus::Queued.as_str(), "queued");
        assert_eq!(JobStatus::Encoding.as_str(), "encoding");
        assert_eq!(JobStatus::Running.as_str(), "running");
        assert_eq!(JobStatus::Decoding.as_str(), "decoding");
        assert_eq!(JobStatus::Saving.as_str(), "saving");
        assert_eq!(JobStatus::Done.as_str(), "done");
        assert_eq!(JobStatus::Cancelled.as_str(), "cancelled");
        assert_eq!(JobStatus::Failed.as_str(), "failed");
    }

    #[test]
    fn phases_map_to_status_and_phase_labels() {
        let cases = [
            (JobPhase::Embed, "encoding", "embed"),
            (JobPhase::Denoise, "running", "denoise"),
            (JobPhase::Decode, "decoding", "decode"),
            (JobPhase::Save, "saving", "save"),
            (JobPhase::Done, "done", "save"),
        ];
        for (phase, status, phase_name) in cases {
            let mut inner = test_state();
            inner.status = JobStatus::Queued;
            apply_job_event(&mut inner, "job_x", &JobEvent::Phase(phase));
            assert_eq!(inner.status.as_str(), status, "phase {phase:?}");
            assert_eq!(inner.phase.as_deref(), Some(phase_name), "phase {phase:?}");
        }
    }

    #[test]
    fn steps_update_progress_and_queued_becomes_running() {
        let mut inner = test_state();
        inner.status = JobStatus::Queued;
        apply_job_event(&mut inner, "job_x", &JobEvent::Step { step: 3, total: 40 });
        assert_eq!(inner.current_step, 3);
        assert_eq!(inner.total_steps, 40);
        assert_eq!(inner.status, JobStatus::Running);
    }

    #[test]
    fn preview_event_builds_relative_image_url() {
        let mut inner = test_state();
        apply_job_event(
            &mut inner,
            "job_x",
            &JobEvent::Preview {
                step: 4,
                sha: "ab".repeat(32),
            },
        );
        assert_eq!(
            inner.preview_url.as_deref(),
            Some("/image/job_x/previews/step_005.png")
        );
    }

    #[test]
    fn output_event_records_the_output_digest() {
        let mut inner = test_state();
        assert_eq!(inner.output_sha, None);
        apply_job_event(
            &mut inner,
            "job_x",
            &JobEvent::Output {
                sha: "cd".repeat(32),
            },
        );
        assert_eq!(inner.output_sha, Some("cd".repeat(32)));
    }

    #[test]
    fn stale_events_from_other_jobs_are_ignored() {
        let mut inner = test_state();
        apply_job_event(&mut inner, "job_OLD", &JobEvent::Phase(JobPhase::Denoise));
        assert_eq!(inner.status, JobStatus::Queued);
        assert_eq!(inner.phase, None);
        assert!(inner.phase_durations_ms.is_empty());
    }

    #[test]
    fn log_events_change_no_state() {
        // Log lines are forwarded to `tracing` (not asserted here) and must
        // not mutate the shared state.
        let mut inner = test_state();
        apply_job_event(&mut inner, "job_x", &JobEvent::Log("noise".to_string()));
        assert_eq!(inner.status, JobStatus::Queued);
    }

    #[test]
    fn phase_transitions_accumulate_durations_and_done_closes_the_last_phase() {
        let mut inner = test_state();
        inner.status = JobStatus::Queued;
        apply_job_event(&mut inner, "job_x", &JobEvent::Phase(JobPhase::Embed));
        assert!(inner.phase_started_at.is_some());
        apply_job_event(&mut inner, "job_x", &JobEvent::Phase(JobPhase::Denoise));
        assert_eq!(inner.phase_durations_ms.len(), 1);
        assert_eq!(inner.phase_durations_ms[0].0, "embed");
        apply_job_event(&mut inner, "job_x", &JobEvent::Phase(JobPhase::Done));
        // `Done` closes the open phase and starts no new one.
        assert_eq!(inner.phase_durations_ms.len(), 2);
        assert_eq!(inner.phase_durations_ms[1].0, "denoise");
        assert!(inner.phase_started_at.is_none());
    }

    #[test]
    fn close_open_phase_without_an_open_phase_is_a_no_op() {
        let mut inner = test_state();
        close_open_phase(&mut inner, "job_x");
        assert!(inner.phase_durations_ms.is_empty());
    }

    #[test]
    fn phase_summary_flags_the_slowest_stage() {
        let durations = vec![
            ("embed".to_string(), 1_200),
            ("denoise".to_string(), 30_150),
            ("decode".to_string(), 2_500),
        ];
        let summary = phase_summary(&durations);
        assert!(summary.contains("embed=1.20s"), "{summary}");
        assert!(summary.contains("denoise=30.15s"), "{summary}");
        assert!(summary.contains("decode=2.50s"), "{summary}");
        assert!(summary.contains("(longest: denoise"), "{summary}");
        assert_eq!(phase_summary(&[]), "<no phase events>");
    }

    #[test]
    fn job_progress_renders_idle_without_a_current_job() {
        let dir = tempfile::tempdir().expect("tempdir");
        let store = Arc::new(Store::open(dir.path().to_path_buf()).expect("store"));
        let inner = AppStateInner::new(store, dir.path().to_path_buf());
        let progress = job_progress(&inner);
        assert_eq!(progress.status, "idle");
        assert_eq!(progress.job_id, "");
        assert_eq!(progress.seed, None);
        assert_eq!(progress.error, None);
        assert_eq!(progress.phase, None);
    }

    #[test]
    fn panic_payload_messages_are_extracted() {
        let as_string: Box<dyn Any + Send> = Box::new(String::from("exploded"));
        assert_eq!(
            panic_payload_message(as_string.as_ref()),
            Some("exploded".to_string())
        );
        let as_str: Box<dyn Any + Send> = Box::new("static str panic");
        assert_eq!(
            panic_payload_message(as_str.as_ref()),
            Some("static str panic".to_string())
        );
        // Non-string payloads carry no message.
        let as_int: Box<dyn Any + Send> = Box::new(42_u32);
        assert_eq!(panic_payload_message(as_int.as_ref()), None);
    }
}
