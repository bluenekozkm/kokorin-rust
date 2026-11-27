/**
 * LibraryView rendering + paging + lightbox hand-off. useLibrary is mocked at
 * the hook-module boundary (same pattern as HistoryList.test.tsx); the
 * lightbox run-through exercises the real Dialog stack.
 */
import { afterEach, describe, expect, it, vi } from "vitest"
import { cleanup, fireEvent, render, screen, within } from "@testing-library/react"
import "@testing-library/jest-dom/vitest"

import { useLibrary } from "@/api/hooks"
import type { LibraryEntry, LibraryResponse } from "@/api/types"
import type { UseQueryResult } from "@tanstack/react-query"
import { TooltipProvider } from "@/components/ui/tooltip"
import { initI18n } from "@/i18n"
import { LibraryView } from "./LibraryView"

initI18n("vi")

vi.mock("@/api/hooks", () => ({
  useLibrary: vi.fn(),
  libraryZipUrl: vi.fn(() => "/api/library/zip"),
}))

const mockedUseLibrary = vi.mocked(useLibrary)

const NOW = Date.now()

function entry(overrides: Partial<LibraryEntry>): LibraryEntry {
  return {
    job_id: "job_1",
    url: "/image/job_1/output.png",
    width: 832,
    height: 1216,
    seed: 4242,
    created_at: new Date(NOW - 5 * 60_000).toISOString(),
    prompt: "a cat on a roof, anime style",
    ...overrides,
  }
}

function mockLibrary(
  library: LibraryEntry[],
  overrides: Partial<UseQueryResult<LibraryResponse, Error>> = {},
) {
  const result = {
    data: { library } satisfies LibraryResponse,
    isPending: false,
    isError: false,
    isSuccess: true,
    isFetching: false,
    error: null,
    refetch: vi.fn(),
    ...overrides,
  }
  // The component only reads the flags above; the rest of the
  // QueryObserverSuccessResult surface is irrelevant to the rendering.
  mockedUseLibrary.mockReturnValue(
    result as unknown as UseQueryResult<LibraryResponse, Error>,
  )
  return result
}

function renderView() {
  // App wraps every view in TooltipProvider — mirror that shell here.
  return render(
    <TooltipProvider delayDuration={200}>
      <LibraryView />
    </TooltipProvider>,
  )
}

afterEach(() => {
  cleanup()
  vi.clearAllMocks()
})

describe("LibraryView", () => {
  it("renders the empty state with the download button disabled", () => {
    mockLibrary([])
    renderView()

    expect(screen.getByText("Chưa có ảnh nào hoàn tất.")).toBeInTheDocument()
    expect(
      screen.getByText(/Các công việc đã hoàn tất mà file PNG/),
    ).toBeInTheDocument()
    expect(
      screen.getByRole("button", { name: /Tải tất cả/ }),
    ).toBeDisabled()
  })

  it("renders entries with prompt, params, relative time and the zip anchor", () => {
    mockLibrary([
      entry({}),
      entry({
        job_id: "job_2",
        url: "/image/job_2/output.png",
        seed: 7,
        prompt: "",
      }),
    ])
    renderView()

    expect(screen.getByText("a cat on a roof, anime style")).toBeInTheDocument()
    expect(
      screen.getByText("seed 4242 · 832×1216 · 5 phút trước"),
    ).toBeInTheDocument()
    expect(screen.getByText("—")).toBeInTheDocument()
    expect(screen.getByText("2 ảnh")).toBeInTheDocument()

    const zip = document.querySelector<HTMLAnchorElement>(
      'a[href="/api/library/zip"]',
    )
    expect(zip).not.toBeNull()
    expect(zip).toHaveAttribute("download")
  })

  it("reveals +24 entries per 'show more' click (client-side paging)", () => {
    const many = Array.from({ length: 30 }, (_value, index) =>
      entry({
        job_id: `job_${index}`,
        url: `/image/job_${index}/output.png`,
        prompt: `prompt ${index}`,
      }),
    )
    mockLibrary(many)
    renderView()

    expect(screen.getAllByRole("img")).toHaveLength(24)
    expect(screen.getByText("30 ảnh")).toBeInTheDocument()

    fireEvent.click(screen.getByRole("button", { name: "Xem thêm (còn 6 ảnh)" }))
    expect(screen.getAllByRole("img")).toHaveLength(30)
    // Everything revealed — the button disappears.
    expect(screen.queryByRole("button", { name: /Xem thêm/ })).not.toBeInTheDocument()
  })

  it("shows the error branch with a working retry", () => {
    const refetch = vi.fn()
    mockLibrary([], {
      data: undefined,
      isError: true,
      isSuccess: false,
      error: new Error("boom"),
      refetch,
    })
    renderView()

    expect(
      screen.getByText("Không tải được thư viện: boom"),
    ).toBeInTheDocument()

    fireEvent.click(screen.getByRole("button", { name: "Thử lại" }))
    expect(refetch).toHaveBeenCalledTimes(1)
  })

  it("falls back to a notice when a thumbnail 404s", () => {
    mockLibrary([entry({})])
    renderView()

    fireEvent.error(screen.getByRole("img"))
    expect(
      screen.getByText("Không có ảnh — file có thể đã bị dọn khỏi đĩa."),
    ).toBeInTheDocument()
  })

  it("opens the lightbox from a card click", () => {
    mockLibrary([entry({}), entry({ job_id: "job_2", seed: 7, prompt: "second" })])
    renderView()

    // Two cards carry the same title — open the first one.
    fireEvent.click(screen.getAllByTitle("Xem ảnh này")[0])
    const dialog = screen.getByRole("dialog")
    expect(dialog).toBeInTheDocument()
    // The dialog shows the same image as the grid card beneath it — scope
    // the lookup so the duplicate alt does not collide.
    expect(
      within(dialog).getByAltText("a cat on a roof, anime style"),
    ).toBeInTheDocument()
    expect(within(dialog).getByText("1 / 2")).toBeInTheDocument()
  })

  it("refreshes through the manual icon button", () => {
    const result = mockLibrary([entry({})])
    renderView()

    fireEvent.click(
      screen.getByRole("button", { name: "Làm mới thư viện" }),
    )
    expect(result.refetch).toHaveBeenCalledTimes(1)
  })
})
