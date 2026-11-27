/**
 * Client-side rolling ETA for the denoise loop.
 *
 * The server reports `(step, total_steps)` once per second (poll cadence);
 * this module keeps a bounded window of `(timestamp, step)` samples per job
 * and estimates seconds/step from the oldest→newest span of that window
 * (windowed averaging = the smoothing). Fewer than two samples — or a window
 * where the step never advanced (encoding phase) — yields no estimate.
 *
 * Module-level state is deliberate: samples outlive the transient ProgressCard
 * mounts/unmounts that come with tab switches and re-renders.
 */

export interface EtaSample {
  /** Wall-clock ms (Date.now() domain). */
  t: number
  /** Job step at `t`. */
  step: number
}

/**
 * Window size in samples. ~12 s of history at the 1 s poll cadence: long
 * enough to smooth a single slow step, short enough to track real drift.
 */
export const ETA_WINDOW_SAMPLES = 12

const samplesByJob = new Map<string, EtaSample[]>()

// Tiny subscription layer so React can read the ETA through
// useSyncExternalStore instead of mirroring it into component state.
const listeners = new Set<() => void>()

/** Subscribes to sample-window changes; returns the unsubscribe function. */
export function subscribeEta(listener: () => void): () => void {
  listeners.add(listener)
  return () => {
    listeners.delete(listener)
  }
}

function notify(): void {
  for (const listener of listeners) listener()
}

/** Drops every sample for `jobId` (new job submitted, or component reset). */
export function resetEta(jobId: string): void {
  if (samplesByJob.delete(jobId)) notify()
}

/**
 * Records one sample. Steps must be monotonic per job; a regression (server
 * restarted mid-poll, job id reused) clears the window first so stale
 * samples cannot poison the rate.
 */
export function recordStepSample(
  jobId: string,
  step: number,
  now: number,
): void {
  const samples = samplesByJob.get(jobId)
  if (samples === undefined) {
    samplesByJob.set(jobId, [{ t: now, step }])
    notify()
    return
  }
  const last = samples[samples.length - 1]
  if (last !== undefined && step < last.step) {
    samplesByJob.set(jobId, [{ t: now, step }])
    notify()
    return
  }
  samples.push({ t: now, step })
  if (samples.length > ETA_WINDOW_SAMPLES) {
    samples.splice(0, samples.length - ETA_WINDOW_SAMPLES)
  }
  notify()
}

/** Test/inspection helper — the current window for `jobId`. */
export function etaSamples(jobId: string): readonly EtaSample[] {
  return samplesByJob.get(jobId) ?? []
}

/**
 * Seconds remaining until `totalSteps`, or null when the window cannot
 * produce a rate yet (< 2 samples, or no step progress inside the window).
 * The result is clamped at 0 and rounded to whole seconds.
 *
 * `now` anchors the "elapsed" side: the component path omits it so the
 * estimate only moves when a sample lands (stable getSnapshot for
 * useSyncExternalStore); tests pass an explicit clock.
 */
export function estimateEtaSeconds(
  jobId: string,
  step: number,
  totalSteps: number,
  now?: number,
): number | null {
  if (totalSteps <= 0 || step >= totalSteps) return 0
  const samples = samplesByJob.get(jobId)
  if (samples === undefined || samples.length < 2) return null

  const oldest = samples[0]
  const newest = samples[samples.length - 1]
  const effectiveNewest: EtaSample =
    now !== undefined && now > newest.t ? { t: now, step } : newest

  const dt = effectiveNewest.t - oldest.t
  const dSteps = effectiveNewest.step - oldest.step
  if (dSteps <= 0 || dt <= 0) return null

  const secondsPerStep = dt / 1000 / dSteps
  return Math.max(0, Math.round((totalSteps - step) * secondsPerStep))
}
