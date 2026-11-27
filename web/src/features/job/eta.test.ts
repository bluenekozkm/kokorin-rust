import { beforeEach, describe, expect, it } from "vitest"

import {
  ETA_WINDOW_SAMPLES,
  estimateEtaSeconds,
  etaSamples,
  recordStepSample,
  resetEta,
} from "./eta"

const JOB = "job_test"

beforeEach(() => {
  resetEta(JOB)
})

describe("recordStepSample", () => {
  it("accumulates samples in order", () => {
    recordStepSample(JOB, 0, 1_000)
    recordStepSample(JOB, 1, 2_400)
    recordStepSample(JOB, 2, 3_800)
    expect(etaSamples(JOB)).toEqual([
      { t: 1_000, step: 0 },
      { t: 2_400, step: 1 },
      { t: 3_800, step: 2 },
    ])
  })

  it("caps the window at ETA_WINDOW_SAMPLES, dropping the oldest", () => {
    for (let i = 0; i <= ETA_WINDOW_SAMPLES + 3; i += 1) {
      recordStepSample(JOB, i, 1_000 + i * 1_400)
    }
    const samples = etaSamples(JOB)
    expect(samples).toHaveLength(ETA_WINDOW_SAMPLES)
    expect(samples[0]?.step).toBe(4)
    expect(samples[samples.length - 1]?.step).toBe(ETA_WINDOW_SAMPLES + 3)
  })

  it("clears the window when the step regresses (new job, stale id)", () => {
    recordStepSample(JOB, 30, 1_000)
    recordStepSample(JOB, 39, 2_000)
    recordStepSample(JOB, 0, 3_000)
    expect(etaSamples(JOB)).toEqual([{ t: 3_000, step: 0 }])
  })

  it("keeps windows isolated per job id", () => {
    recordStepSample("job_a", 5, 1_000)
    recordStepSample("job_b", 9, 2_000)
    expect(etaSamples("job_a")).toHaveLength(1)
    expect(etaSamples("job_b")).toHaveLength(1)
    expect(etaSamples("job_c")).toHaveLength(0)
  })
})

describe("estimateEtaSeconds", () => {
  it("returns null with fewer than two samples", () => {
    recordStepSample(JOB, 3, 1_000)
    expect(estimateEtaSeconds(JOB, 3, 40, 1_000)).toBeNull()
    expect(estimateEtaSeconds(JOB, 3, 40, 2_000)).toBeNull()
  })

  it("returns null while the step has not advanced (encoding phase)", () => {
    recordStepSample(JOB, 0, 1_000)
    recordStepSample(JOB, 0, 4_000)
    expect(estimateEtaSeconds(JOB, 0, 40, 4_000)).toBeNull()
  })

  it("projects (total - step) * smoothed seconds-per-step", () => {
    // 10 steps in 14 s → 1.4 s/step; 30 steps remain → 42 s.
    recordStepSample(JOB, 0, 0)
    recordStepSample(JOB, 10, 14_000)
    expect(estimateEtaSeconds(JOB, 10, 40, 14_000)).toBe(42)
  })

  it("uses the whole window (smoothing) rather than the last delta", () => {
    // One slow startup step, then steady 1.4 s/step: the windowed rate
    // blends both instead of extrapolating the last interval only.
    recordStepSample(JOB, 0, 0)
    recordStepSample(JOB, 1, 6_000)
    recordStepSample(JOB, 11, 20_000)
    // rate = 20 s / 11 steps ≈ 1.818 s/step; 29 steps remain → ≈ 53 s.
    expect(estimateEtaSeconds(JOB, 11, 40, 20_000)).toBe(53)
  })

  it("anchors on the live step/time passed in, not just recorded samples", () => {
    recordStepSample(JOB, 0, 0)
    recordStepSample(JOB, 10, 14_000)
    // Rendered 1 s later at the same polled step: dt grows, estimate follows.
    expect(estimateEtaSeconds(JOB, 10, 40, 15_000)).toBe(45)
  })

  it("returns 0 when the job reached total steps", () => {
    recordStepSample(JOB, 39, 0)
    recordStepSample(JOB, 40, 1_400)
    expect(estimateEtaSeconds(JOB, 40, 40, 1_400)).toBe(0)
  })

  it("returns 0 for a degenerate total and clamps overshoot", () => {
    expect(estimateEtaSeconds(JOB, 5, 0, 1_000)).toBe(0)
    recordStepSample(JOB, 0, 0)
    recordStepSample(JOB, 10, 14_000)
    expect(estimateEtaSeconds(JOB, 41, 40, 15_000)).toBe(0)
  })

  it("recovers with a fresh estimate after a window reset", () => {
    recordStepSample(JOB, 30, 0)
    recordStepSample(JOB, 39, 9_000)
    recordStepSample(JOB, 0, 10_000) // reset
    expect(estimateEtaSeconds(JOB, 0, 40, 10_000)).toBeNull()
    recordStepSample(JOB, 10, 24_000)
    expect(estimateEtaSeconds(JOB, 10, 40, 24_000)).toBe(42)
  })
})
