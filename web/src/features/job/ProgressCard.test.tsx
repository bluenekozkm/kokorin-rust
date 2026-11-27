/**
 * ProgressCard rendering states, driven purely through props (the component
 * is react-query-free, so no provider or hook mocking is needed). The ETA
 * window is pre-seeded through the module util with a faked clock so the
 * numeric path is deterministic end to end.
 */
import { beforeEach, afterEach, describe, expect, it, vi } from "vitest"
import { cleanup, render, screen } from "@testing-library/react"
import "@testing-library/jest-dom/vitest"

import type { JobProgress, JobRecord } from "@/api/types"
import { initI18n } from "@/i18n"
import { etaSamples, recordStepSample, resetEta } from "./eta"
import { ProgressCard } from "./ProgressCard"
import { DEFAULT_FORM_VALUES, useGenerateForm } from "@/features/playground/use-generate-form"

initI18n("vi")

const JOB_ID = "job_abc"

function job(overrides: Partial<JobProgress>): JobProgress {
  return {
    job_id: JOB_ID,
    status: "idle",
    step: 0,
    total_steps: 0,
    preview_url: null,
    phase: null,
    error: null,
    seed: null,
    ...overrides,
  }
}

const record: JobRecord = {
  job_id: JOB_ID,
  prompt: "a cat on a roof",
  negative_prompt: null,
  seed: 4242,
  steps: 40,
  height: 1216,
  width: 832,
  refs: 0,
  status: "done",
  error: null,
  created_at: new Date().toISOString(),
  duration_ms: 62_000,
  output_url: `/image/${JOB_ID}/output.png`,
}

beforeEach(() => {
  localStorage.clear()
  useGenerateForm.setState({
    ...DEFAULT_FORM_VALUES,
    refs: [],
    lastSeed: null,
  })
  vi.useFakeTimers()
  vi.setSystemTime(new Date("2026-10-29T12:00:00Z"))
})

afterEach(() => {
  cleanup()
  resetEta(JOB_ID)
  vi.useRealTimers()
})

describe("ProgressCard states", () => {
  it("shows the loading note while the job snapshot has not arrived", () => {
    render(<ProgressCard job={undefined} />)
    expect(screen.getByText("Đang tải…")).toBeInTheDocument()
  })

  it("shows the idle note when the server has no job", () => {
    render(<ProgressCard job={job({ status: "idle" })} />)
    expect(
      screen.getByText("Chưa có công việc nào — máy chủ đang nhàn rỗi."),
    ).toBeInTheDocument()
  })

  it("shows an error note instead of the loading note when the job query failed", () => {
    render(<ProgressCard job={undefined} loadError="fetch failed" />)
    expect(screen.queryByText("Đang tải…")).not.toBeInTheDocument()
    expect(
      screen.getByText("Không tải được trạng thái công việc: fetch failed"),
    ).toBeInTheDocument()
  })

  it("renders a running job: badge, phase, steps, bar, waiting ETA, preview", () => {
    render(
      <ProgressCard
        job={job({
          status: "running",
          step: 12,
          total_steps: 40,
          phase: "denoise",
          preview_url: `/image/${JOB_ID}/previews/step-0012.png`,
          seed: 4242,
        })}
      />,
    )

    expect(screen.getByText("Đang chạy")).toBeInTheDocument()
    expect(screen.getByText("Giai đoạn: Khử nhiễu")).toBeInTheDocument()
    expect(screen.getByText("Bước 12 / 40")).toBeInTheDocument()
    expect(screen.getByText("Đang ước lượng…")).toBeInTheDocument()
    expect(screen.getByText("Xem trước bước 12")).toBeInTheDocument()
    expect(screen.getByAltText("Xem trước bước 12")).toHaveAttribute(
      "src",
      `/image/${JOB_ID}/previews/step-0012.png`,
    )
    expect(screen.getByText("Seed:")).toBeInTheDocument()
    expect(screen.getByText("4242")).toBeInTheDocument()

    const bar = screen.getByRole("progressbar")
    expect(bar).toHaveAttribute("aria-valuenow", "12")
    expect(bar).toHaveAttribute("aria-valuemax", "40")
  })

  it("projects a numeric ETA once the sample window has enough data", () => {
    // 10 steps in 10 s inside the window → 1 s/step → 28 steps left → 28 s.
    recordStepSample(JOB_ID, 2, Date.now() - 10_000)
    recordStepSample(JOB_ID, 9, Date.now() - 1_000)

    render(
      <ProgressCard
        job={job({
          status: "running",
          step: 12,
          total_steps: 40,
          phase: "denoise",
        })}
      />,
    )

    expect(screen.getByText("≈ 28s còn lại")).toBeInTheDocument()
  })

  it("hides the ETA line outside the denoise phase (decode at 100 %)", () => {
    // Enough samples to project an estimate — the phase gate, not missing
    // data, is what suppresses the line.
    recordStepSample(JOB_ID, 2, Date.now() - 10_000)
    recordStepSample(JOB_ID, 9, Date.now() - 1_000)

    render(
      <ProgressCard
        job={job({
          status: "decoding",
          step: 40,
          total_steps: 40,
          phase: "decode",
        })}
      />,
    )

    expect(screen.queryByText(/còn lại/)).not.toBeInTheDocument()
    expect(screen.queryByText("Đang ước lượng…")).not.toBeInTheDocument()
    // The bar stays, pinned at the final step.
    expect(screen.getByRole("progressbar")).toHaveAttribute(
      "aria-valuenow",
      "40",
    )
  })

  it("evicts the previous job's ETA samples when the job id changes", () => {
    const nextId = "job_next"
    const { rerender } = render(
      <ProgressCard
        job={job({ status: "running", step: 4, total_steps: 40, phase: "denoise" })}
      />,
    )
    expect(etaSamples(JOB_ID)).toHaveLength(1)

    rerender(
      <ProgressCard
        job={job({
          job_id: nextId,
          status: "running",
          step: 0,
          total_steps: 40,
          phase: "denoise",
        })}
      />,
    )
    expect(etaSamples(nextId)).toHaveLength(1)
    expect(etaSamples(JOB_ID)).toHaveLength(0)
    resetEta(nextId)
  })

  it("shows the preparing state with an indeterminate bar while total is 0", () => {
    render(<ProgressCard job={job({ status: "queued", step: 0, total_steps: 0 })} />)
    expect(screen.getByText("Đang chờ")).toBeInTheDocument()
    expect(screen.getByText("Đang chuẩn bị…")).toBeInTheDocument()
    expect(screen.queryByRole("progressbar")).not.toBeInTheDocument()
  })

  it("renders a failed job with the server error verbatim", () => {
    render(
      <ProgressCard
        job={job({
          status: "failed",
          error: "GGUF tensor missing: dit.blocks.7",
        })}
      />,
    )

    expect(screen.getByText("Thất bại")).toBeInTheDocument()
    expect(screen.getByText("Lỗi từ máy chủ")).toBeInTheDocument()
    expect(
      screen.getByText("GGUF tensor missing: dit.blocks.7"),
    ).toBeInTheDocument()
    expect(screen.queryByRole("progressbar")).not.toBeInTheDocument()
  })

  it("renders a cancelled job without an error box", () => {
    render(<ProgressCard job={job({ status: "cancelled", error: "user" })} />)
    expect(screen.getByText("Đã hủy")).toBeInTheDocument()
    expect(screen.queryByText("Lỗi từ máy chủ")).not.toBeInTheDocument()
  })

  it("renders a done job with the duration from the history record", () => {
    render(<ProgressCard job={job({ status: "done", seed: 4242 })} record={record} />)
    expect(screen.getByText("Hoàn tất")).toBeInTheDocument()
    expect(screen.getByText("1m 02s")).toBeInTheDocument()
    expect(screen.queryByRole("progressbar")).not.toBeInTheDocument()
  })
})
