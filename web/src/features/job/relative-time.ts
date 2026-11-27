/**
 * RFC3339 timestamp → relative-time bucket for the history list.
 *
 * Pure computation: the util returns a bucket key plus a count and the i18n
 * layer renders it (`job:timeRelative.*`), so no locale formatting lives here.
 * Future timestamps (clock skew) clamp to zero delta — "just now", never a
 * negative count.
 */

export type RelativeTimeKey = "justNow" | "minutesAgo" | "hoursAgo" | "daysAgo"

export interface RelativeTime {
  key: RelativeTimeKey
  count: number
}

const SECOND = 1_000
const MINUTE = 60 * SECOND
const HOUR = 60 * MINUTE
const DAY = 24 * HOUR

/**
 * Buckets `created_at` relative to `now`:
 * `< 1 min` → justNow, `< 1 h` → minutesAgo, `< 24 h` → hoursAgo, else daysAgo.
 * Unparseable input yields null (callers render a plain dash).
 */
export function relativeTime(createdAt: string, now: number): RelativeTime | null {
  const then = Date.parse(createdAt)
  if (Number.isNaN(then)) return null

  const delta = Math.max(0, now - then)
  if (delta < MINUTE) return { key: "justNow", count: 0 }
  if (delta < HOUR) return { key: "minutesAgo", count: Math.floor(delta / MINUTE) }
  if (delta < DAY) return { key: "hoursAgo", count: Math.floor(delta / HOUR) }
  return { key: "daysAgo", count: Math.floor(delta / DAY) }
}
