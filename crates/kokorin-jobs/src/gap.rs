//! GPU gap tracking for the denoise loop: which phase leaves the GPU idle.
//!
//! `KOKORIN_GAP_TRACK=1` starts a background sampler thread that reads the
//! amdgpu `gpu_busy_percent` sysfs counter every `KOKORIN_GAP_MS` milliseconds
//! (default 2) and records `(timestamp, busy%)` pairs. The job layer drops
//! named marks around every region of the denoise loop — one window per step
//! plus the internal phases reconstructed from [`StepPerf`] — and
//! [`GpuGapTracker::report_range`] attributes GPU idle stretches to those
//! regions. Wall-clock buckets alone cannot see a 10 ms idle stretch inside a
//! 90 ms phase; this pairs the two so short gaps land on a named phase.
//!
//! Tunables (all optional):
//! - `KOKORIN_GAP_TRACK=1|true|yes|on` — enable tracking (default off).
//! - `KOKORIN_GAP_MS` — sampler period in ms (default 2).
//! - `KOKORIN_GAP_IDLE` — busy% below which a sample counts as idle
//!   (default 10).
//! - `KOKORIN_GAP_SYSFS` — explicit `gpu_busy_percent` path (default: first
//!   `/sys/class/drm/card<N>/device/.../gpu_busy_percent` found).
//!
//! Caveats: the sysfs counter is a driver-side activity average whose window
//! length is driver-defined; each read is treated as one activity sample
//! covering the sampling period, and idle time is estimated as
//! `idle samples × period` (a stalled sysfs read slightly inflates it). A
//! second reader of the same file (radeontop, nvtop) does not perturb our
//! samples — the counter is read-only state, not a resettable accumulator.

use std::path::PathBuf;
use std::sync::atomic::{AtomicBool, Ordering};
use std::sync::{Arc, Mutex};
use std::time::{Duration, Instant};

use kokorin_dit::StepPerf;

/// Default sampler period in milliseconds.
const DEFAULT_SAMPLE_MS: u64 = 2;
/// Default busy% below which a sample counts as idle.
const DEFAULT_IDLE_PCT: u8 = 10;
/// Sample cap (~20 minutes at the default period); duty sampling stops
/// appending past it instead of growing without bound (marks keep recording).
const DEFAULT_MAX_SAMPLES: usize = 600_000;

/// Environment-resolved tracker configuration.
#[derive(Clone, Debug)]
pub struct GapConfig {
    /// Sampler period in milliseconds.
    pub sample_ms: u64,
    /// Busy percent below which a sample counts as idle.
    pub idle_pct: u8,
    /// Explicit `gpu_busy_percent` path (overrides sysfs discovery).
    pub sysfs: Option<PathBuf>,
}

impl GapConfig {
    /// Resolves from the environment: `None` unless `KOKORIN_GAP_TRACK` is on.
    pub fn from_env() -> Option<Self> {
        let on = std::env::var("KOKORIN_GAP_TRACK")
            .is_ok_and(|v| matches!(v.as_str(), "1" | "true" | "yes" | "on"));
        if !on {
            return None;
        }
        Some(Self {
            sample_ms: std::env::var("KOKORIN_GAP_MS")
                .ok()
                .and_then(|v| v.parse().ok())
                .unwrap_or(DEFAULT_SAMPLE_MS),
            idle_pct: std::env::var("KOKORIN_GAP_IDLE")
                .ok()
                .and_then(|v| v.parse().ok())
                .unwrap_or(DEFAULT_IDLE_PCT),
            sysfs: std::env::var("KOKORIN_GAP_SYSFS").ok().map(PathBuf::from),
        })
    }
}

/// GPU activity statistics for one named phase interval.
#[derive(Clone, Debug)]
pub struct PhaseStat {
    /// Phase name (the mark that starts the interval).
    pub name: String,
    /// Wall time of the interval in ms.
    pub wall_ms: f64,
    /// Duty samples falling inside the interval.
    pub samples: usize,
    /// Mean busy percent over the samples.
    pub busy_mean: f64,
    /// Minimum busy percent over the samples.
    pub busy_min: u8,
    /// Total idle time in ms (`idle samples × sample period`).
    pub idle_ms: f64,
    /// Number of idle stretches (consecutive runs of idle samples).
    pub idle_stretches: u32,
    /// Longest single idle stretch in ms.
    pub longest_idle_ms: f64,
}

/// Shared sampler state: monotonic clock base plus append-only sample/mark
/// logs. The sampler thread and the job thread meet here; every job-thread
/// operation is a short locked push or a read-only scan.
struct State {
    base: Instant,
    /// `(µs since base, busy%)` duty samples.
    samples: Vec<(u64, u8)>,
    /// `(µs since base, phase name)` marks.
    marks: Vec<(u64, String)>,
    full: bool,
}

impl State {
    fn empty() -> Self {
        Self {
            base: Instant::now(),
            samples: Vec::new(),
            marks: Vec::new(),
            full: false,
        }
    }
}

/// Background GPU duty-cycle sampler plus named phase marks.
///
/// Disabled instances (no `KOKORIN_GAP_TRACK`) are inert: every method is a
/// no-op and no thread is spawned, so production runs pay nothing.
pub struct GpuGapTracker {
    cfg: Option<GapConfig>,
    idle_pct: u8,
    state: Arc<Mutex<State>>,
    stop: Arc<AtomicBool>,
    sampler: Option<std::thread::JoinHandle<()>>,
}

impl GpuGapTracker {
    /// Builds a tracker from the environment; starts the sampler thread when
    /// tracking is enabled and a sysfs counter was found.
    pub fn from_env() -> Self {
        let cfg = GapConfig::from_env();
        let Some(cfg) = cfg else {
            return Self {
                cfg: None,
                idle_pct: DEFAULT_IDLE_PCT,
                state: Arc::new(Mutex::new(State::empty())),
                stop: Arc::new(AtomicBool::new(false)),
                sampler: None,
            };
        };
        let sysfs = cfg.sysfs.clone().or_else(find_busy_sysfs);
        let Some(sysfs) = sysfs else {
            return Self::disabled();
        };
        let period = Duration::from_millis(cfg.sample_ms.max(1));
        let state = Arc::new(Mutex::new(State {
            base: Instant::now(),
            samples: Vec::new(),
            marks: Vec::new(),
            full: false,
        }));
        let stop = Arc::new(AtomicBool::new(false));
        let sampler = spawn_sampler(
            Arc::clone(&state),
            Arc::clone(&stop),
            sysfs.clone(),
            period,
        );
        Self {
            idle_pct: cfg.idle_pct,
            cfg: Some(cfg),
            state,
            stop,
            sampler: Some(sampler),
        }
    }

    fn disabled() -> Self {
        Self {
            cfg: None,
            idle_pct: DEFAULT_IDLE_PCT,
            state: Arc::new(Mutex::new(State::empty())),
            stop: Arc::new(AtomicBool::new(false)),
            sampler: None,
        }
    }

    /// Whether tracking is live (config resolved and sampler running).
    pub fn enabled(&self) -> bool {
        self.cfg.is_some()
    }

    /// Records a named mark at `at` (µs clock anchored at tracker creation).
    /// Marks keep being recorded even after the sample cap is hit — the
    /// timeline stays intact even when duty sampling stopped.
    pub fn mark_at(&self, at: Instant, name: &str) {
        let Some(arc) = self.locked_state() else { return };
        let mut st = arc.lock().unwrap_or_else(|e| e.into_inner());
        let us = at.saturating_duration_since(st.base).as_micros() as u64;
        st.marks.push((us, name.to_string()));
    }

    /// Records a named mark at the current instant.
    pub fn mark(&self, name: &str) {
        self.mark_at(Instant::now(), name);
    }

    /// Drops one mark per internal phase of a GPU step, reconstructed from
    /// [`StepPerf`]: the buckets are contiguous host-wall regions starting at
    /// `entry_from` (head → txt → rope → img_in → assemble → upload → scratch
    /// → blocks → final), so accumulating them walks the step's timeline.
    /// Zero-length phases (e.g. the txt chain on KV-cache decode steps) are
    /// skipped so the marks stay clean.
    pub fn mark_step_phases(&self, perf: &StepPerf) {
        let Some(entry_from) = perf.entry_from else { return };
        let mut t = entry_from;
        let push = |name: &str, ms: f64, t: &mut Instant| {
            if ms > 0.05 {
                self.mark_at(*t, name);
                *t += Duration::from_secs_f64(ms / 1000.0);
            }
        };
        push("head", perf.head_ms, &mut t);
        push("txt", perf.txt_ms, &mut t);
        push("rope", perf.rope_ms, &mut t);
        push("imgin", perf.img_in_ms, &mut t);
        push("asm", perf.assemble_ms, &mut t);
        push("up", perf.prelude_upload_ms, &mut t);
        push("scr", perf.scratch_ms, &mut t);
        push("blocks", perf.blocks_ms, &mut t);
        push("final", perf.final_stage_ms, &mut t);
    }

    /// Per-phase statistics over `[from, to]`: consecutive mark pairs become
    /// intervals; unmarked head/tail of the window become `rest` intervals.
    pub fn report_range(&self, from: Instant, to: Instant) -> Vec<PhaseStat> {
        let Some(cfg) = self.cfg.as_ref() else {
            return Vec::new();
        };
        let idle_pct = self.idle_pct_or(cfg.idle_pct);
        let period_ms = cfg.sample_ms.max(1) as f64;
        let Some(arc) = self.locked_state() else {
            return Vec::new();
        };
        let st = arc.lock().unwrap_or_else(|e| e.into_inner());
        let from_us = from.saturating_duration_since(st.base).as_micros() as u64;
        let to_us = to.saturating_duration_since(st.base).as_micros() as u64;
        let marks: Vec<(u64, String)> = st
            .marks
            .iter()
            .filter(|(t, _)| *t >= from_us && *t <= to_us)
            .cloned()
            .collect();
        if marks.is_empty() {
            return vec![Self::stat_range(
                from_us,
                to_us,
                "rest",
                idle_pct,
                period_ms,
                &st.samples,
            )];
        }
        // Interval boundaries: the window edges plus every mark inside it.
        let mut pts: Vec<(u64, String)> = Vec::with_capacity(marks.len() + 2);
        if marks[0].0 > from_us {
            pts.push((from_us, "rest".to_string()));
        }
        pts.extend(marks);
        if let Some(last) = pts.last() {
            if last.0 < to_us {
                pts.push((to_us, "rest".to_string()));
            }
        }
        let mut out = Vec::with_capacity(pts.len().saturating_sub(1));
        for w in pts.windows(2) {
            let (a, name) = &w[0];
            let (b, _) = &w[1];
            if b > a {
                out.push(Self::stat_range(
                    *a,
                    *b,
                    name,
                    idle_pct,
                    period_ms,
                    &st.samples,
                ));
            }
        }
        out
    }

    /// Merges [`report_range`] over several windows (step windows plus the
    /// between-step gaps) keyed by phase name — the loop-wide picture of
    /// which phase leaves the GPU idle.
    pub fn aggregate(&self, windows: &[(Instant, Instant)]) -> Vec<PhaseStat> {
        let mut out: Vec<PhaseStat> = Vec::new();
        for (a, b) in windows {
            for s in self.report_range(*a, *b) {
                match out.iter_mut().find(|e| e.name == s.name) {
                    Some(e) => {
                        let total_samples = e.samples + s.samples;
                        e.busy_mean = if total_samples > 0 {
                            (e.busy_mean * e.samples as f64 + s.busy_mean * s.samples as f64)
                                / total_samples as f64
                        } else {
                            e.busy_mean.max(s.busy_mean)
                        };
                        e.busy_min = e.busy_min.min(s.busy_min);
                        e.wall_ms += s.wall_ms;
                        e.samples += s.samples;
                        e.idle_ms += s.idle_ms;
                        e.idle_stretches += s.idle_stretches;
                        e.longest_idle_ms = e.longest_idle_ms.max(s.longest_idle_ms);
                    }
                    None => out.push(s),
                }
            }
        }
        out.sort_by(|a, b| {
            b.idle_ms
                .partial_cmp(&a.idle_ms)
                .unwrap_or(std::cmp::Ordering::Equal)
        });
        out
    }

    /// Stops the sampler thread (idempotent; also runs on drop).
    pub fn stop(&mut self) {
        self.stop.store(true, Ordering::Relaxed);
        if let Some(h) = self.sampler.take() {
            let _ = h.join();
        }
    }

    fn locked_state(&self) -> Option<Arc<Mutex<State>>> {
        self.cfg.as_ref()?;
        Some(Arc::clone(&self.state))
    }

    fn idle_pct_or(&self, fallback: u8) -> u8 {
        if self.idle_pct > 0 {
            self.idle_pct
        } else {
            fallback
        }
    }

    /// Statistics for one `[a, b)` µs interval over a sample slice.
    fn stat_range(
        a: u64,
        b: u64,
        name: &str,
        idle_pct: u8,
        period_ms: f64,
        samples: &[(u64, u8)],
    ) -> PhaseStat {
        let mut busy_sum = 0u64;
        let mut busy_min = u8::MAX;
        let mut count = 0usize;
        let mut idle_samples = 0usize;
        let mut stretches = 0u32;
        let mut run = 0usize;
        let mut longest_run = 0usize;
        for &(t, v) in samples {
            if t < a || t >= b {
                continue;
            }
            count += 1;
            busy_sum += v as u64;
            busy_min = busy_min.min(v);
            if v < idle_pct {
                idle_samples += 1;
                run += 1;
                if run == 1 {
                    stretches += 1;
                }
                longest_run = longest_run.max(run);
            } else {
                run = 0;
            }
        }
        let busy_mean = if count > 0 {
            busy_sum as f64 / count as f64
        } else {
            0.0
        };
        PhaseStat {
            name: name.to_string(),
            wall_ms: (b - a) as f64 / 1000.0,
            samples: count,
            busy_mean,
            busy_min: if busy_min == u8::MAX { 0 } else { busy_min },
            idle_ms: idle_samples as f64 * period_ms,
            idle_stretches: stretches,
            longest_idle_ms: longest_run as f64 * period_ms,
        }
    }
}

impl Drop for GpuGapTracker {
    fn drop(&mut self) {
        self.stop();
    }
}

/// Spawns the sampler thread: read → push → sleep, until stopped.
fn spawn_sampler(
    state: Arc<Mutex<State>>,
    stop: Arc<AtomicBool>,
    path: PathBuf,
    period: Duration,
) -> std::thread::JoinHandle<()> {
    std::thread::Builder::new()
        .name("kokorin-gpu-gap".to_string())
        .spawn(move || {
            let mut consecutive_errors = 0u32;
            while !stop.load(Ordering::Relaxed) {
                match std::fs::read_to_string(&path) {
                    Ok(txt) => {
                        consecutive_errors = 0;
                        let v: u64 = txt.trim().parse().unwrap_or(0);
                        let v = v.min(100) as u8;
                        let mut st =
                            state.lock().unwrap_or_else(|e| e.into_inner());
                        if !st.full {
                            let us = st.base.elapsed().as_micros() as u64;
                            st.samples.push((us, v));
                            if st.samples.len() >= DEFAULT_MAX_SAMPLES {
                                st.full = true;
                            }
                        }
                    }
                    Err(_) => {
                        consecutive_errors += 1;
                        // The counter disappearing mid-run means tracking is
                        // over; stop rather than spin on a missing file.
                        if consecutive_errors >= 50 {
                            break;
                        }
                    }
                }
                std::thread::sleep(period);
            }
        })
        .expect("spawn kokorin-gpu-gap sampler")
}

/// First amdgpu `gpu_busy_percent` node under `/sys/class/drm`.
///
/// Newer kernels place the node directly under the card's PCI device
/// (`card<N>/device/gpu_busy_percent`); older ones nest it one level deeper
/// (`card<N>/device/device/gpu_busy_percent`). Both layouts are probed; only
/// real `card<N>` directories (not connector nodes) are considered.
fn find_busy_sysfs() -> Option<PathBuf> {
    let drm = std::fs::read_dir("/sys/class/drm").ok()?;
    let mut cards: Vec<PathBuf> = drm
        .filter_map(|e| e.ok().map(|e| e.path()))
        .filter(|p| {
            p.file_name()
                .and_then(|n| n.to_str())
                .map(|n| {
                    n.strip_prefix("card")
                        .map(|rest| !rest.is_empty() && rest.chars().all(|c| c.is_ascii_digit()))
                        .unwrap_or(false)
                })
                .unwrap_or(false)
        })
        .collect();
    cards.sort();
    for card in cards {
        for sub in ["device/gpu_busy_percent", "device/device/gpu_busy_percent"] {
            let path = card.join(sub);
            if path.exists() {
                return Some(path);
            }
        }
    }
    None
}

/// One `[Denoise][gap]` line for a single step window: overall duty plus a
/// fragment per phase (phases below 0.3 ms wall are noise; phases with no
/// measurable idle print duty only).
pub fn format_step_report(step: usize, total: usize, stats: &[PhaseStat]) -> String {
    let wall: f64 = stats.iter().map(|s| s.wall_ms).sum();
    let samples: usize = stats.iter().map(|s| s.samples).sum();
    let idle: f64 = stats.iter().map(|s| s.idle_ms).sum();
    let stretches: u32 = stats.iter().map(|s| s.idle_stretches).sum();
    let longest = stats.iter().map(|s| s.longest_idle_ms).fold(0.0, f64::max);
    let busy = if samples > 0 {
        stats
            .iter()
            .map(|s| s.busy_mean * s.samples as f64)
            .sum::<f64>()
            / samples as f64
    } else {
        0.0
    };
    let mut line = format!(
        "[Denoise][gap] step {step}/{total} wall={wall:.1}ms busy={busy:.1}% idle={idle:.1}ms stretches={stretches} longest={longest:.1}ms |"
    );
    for s in stats {
        if s.wall_ms < 0.3 {
            continue;
        }
        if s.idle_ms >= 0.5 {
            line.push_str(&format!(
                " {}={:.1}ms/{:.0}% idle={:.1}ms(max {:.1})",
                s.name, s.wall_ms, s.busy_mean, s.idle_ms, s.longest_idle_ms
            ));
        } else {
            line.push_str(&format!(
                " {}={:.1}ms/{:.0}%",
                s.name, s.wall_ms, s.busy_mean
            ));
        }
    }
    line
}

/// The loop-wide `[Denoise][gap]` summary: one fragment per phase name,
/// idle-sorted — the direct answer to "which phase leaves the GPU idle".
pub fn format_gap_summary(stats: &[PhaseStat]) -> String {
    let mut line = String::from("[Denoise][gap] summary");
    for s in stats {
        if s.wall_ms < 1.0 {
            continue;
        }
        line.push_str(&format!(
            " | {} wall={:.0}ms busy={:.1}% idle={:.0}ms(n={} max={:.1})",
            s.name, s.wall_ms, s.busy_mean, s.idle_ms, s.idle_stretches, s.longest_idle_ms
        ));
    }
    line
}