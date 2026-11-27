import { describe, expect, it } from "vitest"

import { formatDuration } from "./format"
import { relativeTime } from "./relative-time"

describe("relativeTime", () => {
  const now = Date.parse("2026-10-29T12:00:00Z")

  it("buckets under a minute as justNow", () => {
    expect(relativeTime("2026-10-29T11:59:30Z", now)).toEqual({
      key: "justNow",
      count: 0,
    })
    expect(relativeTime("2026-10-29T12:00:00Z", now)).toEqual({
      key: "justNow",
      count: 0,
    })
  })

  it("crosses into minutes at exactly 60 s", () => {
    expect(relativeTime("2026-10-29T11:59:00Z", now)).toEqual({
      key: "minutesAgo",
      count: 1,
    })
    expect(relativeTime("2026-10-29T11:21:10Z", now)).toEqual({
      key: "minutesAgo",
      count: 38,
    })
  })

  it("crosses into hours at exactly 60 min", () => {
    expect(relativeTime("2026-10-29T11:00:00Z", now)).toEqual({
      key: "hoursAgo",
      count: 1,
    })
    expect(relativeTime("2026-10-29T02:30:00Z", now)).toEqual({
      key: "hoursAgo",
      count: 9,
    })
  })

  it("crosses into days at exactly 24 h", () => {
    expect(relativeTime("2026-10-28T12:00:00Z", now)).toEqual({
      key: "daysAgo",
      count: 1,
    })
    expect(relativeTime("2026-10-01T00:00:00Z", now)).toEqual({
      key: "daysAgo",
      count: 28,
    })
  })

  it("clamps future timestamps to justNow (clock skew)", () => {
    expect(relativeTime("2026-10-29T12:00:10Z", now)).toEqual({
      key: "justNow",
      count: 0,
    })
    expect(relativeTime("2026-10-30T00:00:00Z", now)).toEqual({
      key: "justNow",
      count: 0,
    })
  })

  it("returns null for unparseable input", () => {
    expect(relativeTime("not-a-date", now)).toBeNull()
    expect(relativeTime("", now)).toBeNull()
  })
})

describe("formatDuration", () => {
  it("renders sub-minute durations as seconds", () => {
    expect(formatDuration(0)).toBe("0s")
    expect(formatDuration(58_400)).toBe("58s")
  })

  it("renders minutes with zero-padded seconds", () => {
    expect(formatDuration(62_000)).toBe("1m 02s")
    expect(formatDuration(220_000)).toBe("3m 40s")
  })

  it("renders hours with minutes", () => {
    expect(formatDuration(3_840_000)).toBe("1h 04m")
  })

  it("passes through null/invalid as null", () => {
    expect(formatDuration(null)).toBeNull()
    expect(formatDuration(undefined)).toBeNull()
    expect(formatDuration(Number.NaN)).toBeNull()
    expect(formatDuration(-5)).toBeNull()
  })
})
