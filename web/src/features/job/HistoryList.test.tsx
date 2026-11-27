/**
 * HistoryList rendering + reproduce behavior. useHistory is mocked at the
 * hook-module boundary; the reproduce path runs against the real form store
 * so the click-through contract is verified end to end.
 */
import { beforeEach, afterEach, describe, expect, it, vi } from "vitest"
import { cleanup, fireEvent, render, screen } from "@testing-library/react"
import "@testing-library/jest-dom/vitest"

import { useHistory } from "@/api/hooks"
import type { HistoryResponse, JobRecord } from "@/api/types"
import type { UseQueryResult } from "@tanstack/react-query"
import { initI18n } from "@/i18n"
import { HistoryList } from "./HistoryList"
import {
  DEFAULT_FORM_VALUES,
  useGenerateForm,
} from "@/features/playground/use-generate-form"

initI18n("vi")

vi.mock("@/api/hooks", () => ({
  useHistory: vi.fn(),
}))

const mockedUseHistory = vi.mocked(useHistory)

const NOW = Date.parse("2026-10-29T12:00:00Z")

function record(overrides: Partial<JobRecord>): JobRecord {
  return {
    job_id: "job_1",
    prompt: "a cat on a roof, anime style",
    negative_prompt: null,
    seed: 4242,
    steps: 40,
    height: 1216,
    width: 832,
    refs: 2,
    status: "done",
    error: null,
    created_at: new Date(NOW - 5 * 60_000).toISOString(),
    duration_ms: 58_000,
    output_url: "/image/job_1/output.png",
    ...overrides,
  }
}

function mockHistory(history: JobRecord[]) {
  const result = {
    data: { history } satisfies HistoryResponse,
    isPending: false,
    isError: false,
    isSuccess: true,
    error: null,
    refetch: vi.fn(),
  }
  // The component only reads the flags above; the rest of the
  // QueryObserverSuccessResult surface is irrelevant to the rendering.
  mockedUseHistory.mockReturnValue(
    result as unknown as UseQueryResult<HistoryResponse, Error>,
  )
}

beforeEach(() => {
  localStorage.clear()
  vi.useFakeTimers()
  vi.setSystemTime(new Date(NOW))
  useGenerateForm.setState({
    ...DEFAULT_FORM_VALUES,
    refs: [],
    lastSeed: null,
  })
})

afterEach(() => {
  cleanup()
  vi.useRealTimers()
  vi.clearAllMocks()
})

describe("HistoryList", () => {
  it("renders the empty state when no job has settled yet", () => {
    mockHistory([])
    render(<HistoryList />)

    expect(screen.getByText("Chưa có công việc nào kết thúc.")).toBeInTheDocument()
    expect(
      screen.getByText(
        /Các công việc đã kết thúc \(hoàn tất, đã hủy, thất bại\)/,
      ),
    ).toBeInTheDocument()
    expect(screen.queryByRole("button")).not.toBeInTheDocument()
  })

  it("renders rows with prompt, params, relative time, thumb and status", () => {
    mockHistory([
      record({}),
      record({
        job_id: "job_2",
        prompt: "",
        seed: 7,
        steps: 20,
        height: 832,
        width: 1216,
        status: "failed",
        created_at: new Date(NOW - 3 * 3_600_000).toISOString(),
        output_url: null,
      }),
    ])
    render(<HistoryList />)

    expect(screen.getByText("a cat on a roof, anime style")).toBeInTheDocument()
    expect(screen.getByText("seed 4242 · 40 bước · 832×1216")).toBeInTheDocument()
    expect(screen.getByText("5 phút trước")).toBeInTheDocument()
    expect(screen.getByText("Hoàn tất")).toBeInTheDocument()

    // Second row: missing output renders the placeholder, empty prompt a dash.
    expect(screen.getByText("seed 7 · 20 bước · 1216×832")).toBeInTheDocument()
    expect(screen.getByText("3 giờ trước")).toBeInTheDocument()
    expect(screen.getByText("Thất bại")).toBeInTheDocument()
    expect(screen.getByText("—")).toBeInTheDocument()
    // Exactly one real thumbnail (alt="" makes it presentational, so no
    // implicit img role — query the DOM instead).
    expect(document.querySelectorAll("img")).toHaveLength(1)
  })

  it("copies the clicked job's parameters into the form (fixed seed)", () => {
    mockHistory([record({})])
    render(<HistoryList />)

    fireEvent.click(screen.getByRole("button"))

    const state = useGenerateForm.getState()
    expect(state.prompt).toBe("a cat on a roof, anime style")
    expect(state.width).toBe(832)
    expect(state.height).toBe(1216)
    expect(state.sizePreset).toBe("tall")
    expect(state.steps).toBe(40)
    expect(state.seedRandom).toBe(false)
    expect(state.seed).toBe(4242)
  })

  it("re-derives the size preset for a landscape record", () => {
    mockHistory([record({ width: 1216, height: 832, prompt: "landscape run" })])
    render(<HistoryList />)

    fireEvent.click(screen.getByRole("button"))
    const state = useGenerateForm.getState()
    expect(state.sizePreset).toBe("wide")
    expect(state.prompt).toBe("landscape run")
  })
})
