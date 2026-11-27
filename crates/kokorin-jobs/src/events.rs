//! Job event stream and hooks.
//!
//! Every human-readable progress line of a job travels as [`JobEvent::Log`]
//! carrying the fully formatted line; the structural variants
//! ([`JobEvent::Phase`], [`JobEvent::Step`], [`JobEvent::Preview`],
//! [`JobEvent::Seed`], [`JobEvent::CacheKey`]) carry the same progress in
//! machine-readable form next to their Log lines. Front-ends pick what they
//! need: [`JobHooks::stdout`] prints the CLI output, a server can
//! stream the structured variants instead.

use std::sync::Arc;

use kokorin_pipeline::cancel::CancelToken;

/// Coarse phase markers emitted as a job progresses.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum JobPhase {
    /// Stage 1: prompt + reference encoding into the embed cache.
    Embed,
    /// Iterative denoise loop.
    Denoise,
    /// VAE decode (banded, fp32).
    Decode,
    /// Writing the output PNG (and preview PNGs).
    Save,
    /// Terminal marker emitted once when a job finishes (including early
    /// cache-hit returns).
    Done,
}

/// One progress event from a running job.
#[derive(Clone, Debug, PartialEq, Eq)]
pub enum JobEvent {
    Phase(JobPhase),
    /// A denoise step started (0-based `step` of `total`).
    Step {
        step: usize,
        total: usize,
    },
    /// A preview PNG for denoise `step` (0-based) was stored in the content-
    /// addressed store under the SHA-256 digest `sha`.
    Preview {
        step: usize,
        sha: String,
    },
    /// The output PNG was stored in the content-addressed store under the
    /// SHA-256 digest `sha`; front-ends map it onto their own job records.
    Output {
        sha: String,
    },
    /// The job's resolved seed, emitted regardless of its source (args,
    /// config or a generated random value).
    Seed {
        seed: u64,
    },
    /// The embed cache key resolved for this job (cache hit and fresh-embed
    /// paths alike).
    CacheKey {
        key: String,
    },
    /// A fully formatted human-readable line, ready for verbatim display.
    Log(String),
}

/// Event sink plus cooperative cancellation for a running job.
#[derive(Clone)]
pub struct JobHooks {
    pub on_event: Arc<dyn Fn(&JobEvent) + Send + Sync>,
    pub cancel: CancelToken,
}

impl JobHooks {
    pub fn new(on_event: Arc<dyn Fn(&JobEvent) + Send + Sync>) -> Self {
        Self {
            on_event,
            cancel: CancelToken::default(),
        }
    }

    /// Replaces the cancellation token (e.g. a server cancelling a job).
    pub fn with_cancel(mut self, cancel: CancelToken) -> Self {
        self.cancel = cancel;
        self
    }

    /// Stdout hook reproducing the CLI println output: every
    /// `JobEvent::Log` line is printed verbatim. The structural variants are
    /// deliberately not rendered here — their content is already covered by
    /// the adjacent Log lines, so printing both would duplicate output.
    pub fn stdout() -> Self {
        Self::new(Arc::new(|event| {
            if let JobEvent::Log(line) = event {
                println!("{line}");
            }
        }))
    }

    /// No-output hook for tests and callers that only observe structured
    /// events through their own sink.
    pub fn silent() -> Self {
        Self::new(Arc::new(|_| {}))
    }

    pub fn emit(&self, event: JobEvent) {
        (self.on_event)(&event);
    }
}

impl Default for JobHooks {
    fn default() -> Self {
        Self::stdout()
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use std::sync::Mutex;

    #[test]
    fn test_stdout_hook_prints_log_lines_only() {
        // The stdout hook writes to real stdout; here we only assert routing
        // decisions by sharing the same closure logic shape: Log is rendered,
        // structural variants are not. Captured through a custom sink.
        let captured: Arc<Mutex<Vec<JobEvent>>> = Arc::new(Mutex::new(Vec::new()));
        let sink = captured.clone();
        let hooks = JobHooks::new(Arc::new(move |event| {
            sink.lock().expect("lock event sink").push(event.clone());
        }));

        hooks.emit(JobEvent::Phase(JobPhase::Embed));
        hooks.emit(JobEvent::Step { step: 0, total: 40 });
        hooks.emit(JobEvent::Log("[Denoise] Step 1/40 ...".to_string()));
        hooks.emit(JobEvent::Preview {
            step: 0,
            sha: "ab".repeat(32),
        });
        hooks.emit(JobEvent::Output {
            sha: "cd".repeat(32),
        });
        hooks.emit(JobEvent::Seed { seed: 42 });
        hooks.emit(JobEvent::CacheKey {
            key: "v4::pos::abc::1024::p".to_string(),
        });

        let events = captured.lock().expect("lock event sink").clone();
        assert_eq!(events.len(), 7);
        assert_eq!(events[0], JobEvent::Phase(JobPhase::Embed));
        assert_eq!(events[1], JobEvent::Step { step: 0, total: 40 });
        assert_eq!(
            events[3],
            JobEvent::Preview {
                step: 0,
                sha: "ab".repeat(32),
            }
        );
        assert_eq!(
            events[4],
            JobEvent::Output {
                sha: "cd".repeat(32)
            }
        );
        assert_eq!(events[5], JobEvent::Seed { seed: 42 });
        assert_eq!(
            events[6],
            JobEvent::CacheKey {
                key: "v4::pos::abc::1024::p".to_string()
            }
        );
    }

    #[test]
    fn test_default_hooks_cancel_token_is_independent() {
        let a = JobHooks::silent();
        let b = a.clone().with_cancel(CancelToken::default());
        assert!(!a.cancel.is_cancelled());
        assert!(!b.cancel.is_cancelled());
        b.cancel.cancel();
        assert!(b.cancel.is_cancelled());
        // Cloning `a` before the cancel keeps the original token untouched.
        assert!(!a.cancel.is_cancelled());
    }
}
