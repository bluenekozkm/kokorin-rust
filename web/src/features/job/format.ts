/**
 * Small display formatters for the job cards. ASCII units, no locale
 * dependency — the surrounding i18n copy carries the words, these only
 * shape numbers ("58s", "1m 02s", "1h 04m").
 */

/** Milliseconds → compact `Xs` / `Xm YYs` / `Xh YYm`; null when absent/invalid. */
export function formatDuration(durationMs: number | null | undefined): string | null {
  if (
    durationMs === null ||
    durationMs === undefined ||
    !Number.isFinite(durationMs) ||
    durationMs < 0
  ) {
    return null
  }
  const totalSeconds = Math.round(durationMs / 1000)
  const hours = Math.floor(totalSeconds / 3600)
  const minutes = Math.floor((totalSeconds % 3600) / 60)
  const seconds = totalSeconds % 60

  if (hours > 0) {
    return `${hours}h ${String(minutes).padStart(2, "0")}m`
  }
  if (minutes > 0) {
    return `${minutes}m ${String(seconds).padStart(2, "0")}s`
  }
  return `${seconds}s`
}
