/**
 * Lightbox behavior, driven through props (entries + index + callback): the
 * rendering, the wrap-around ←/→ and Home/End navigation, Esc-to-close via
 * Radix, the copy-prompt clipboard contract, and the ±1 neighbor preload.
 * No react-query involvement — @/api/hooks is not touched here.
 */
import { afterEach, beforeEach, describe, expect, it, vi } from "vitest"
import { cleanup, fireEvent, render, screen } from "@testing-library/react"
import "@testing-library/jest-dom/vitest"

import type { LibraryEntry } from "@/api/types"
import { initI18n } from "@/i18n"
import { Lightbox } from "./Lightbox"

initI18n("vi")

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

const ENTRIES: LibraryEntry[] = [
  entry({ job_id: "job_1", url: "/image/job_1/output.png", prompt: "first prompt" }),
  entry({
    job_id: "job_2",
    url: "/image/job_2/output.png",
    seed: 7,
    prompt: "second prompt",
  }),
  entry({
    job_id: "job_3",
    url: "/image/job_3/output.png",
    seed: 99,
    prompt: "third prompt",
  }),
]

function renderLightbox(index: number | null) {
  const onIndexChange = vi.fn()
  const view = render(
    <Lightbox entries={ENTRIES} index={index} onIndexChange={onIndexChange} />,
  )
  return { onIndexChange, view }
}

let writeText: ReturnType<typeof vi.fn>

beforeEach(() => {
  writeText = vi.fn().mockResolvedValue(undefined)
  // jsdom ships no clipboard; the component requires writeText.
  Object.defineProperty(window.navigator, "clipboard", {
    value: { writeText },
    configurable: true,
  })
})

afterEach(() => {
  cleanup()
  vi.unstubAllGlobals()
  vi.clearAllMocks()
})

describe("Lightbox", () => {
  it("renders the open entry with prompt, params, position and actions", () => {
    renderLightbox(1)

    expect(screen.getByRole("dialog")).toBeInTheDocument()
    expect(screen.getByAltText("second prompt")).toBeInTheDocument()
    // The params line renders twice: the visible paragraph and the sr-only
    // DialogDescription.
    expect(
      screen.getAllByText("seed 7 · 832×1216 · 5 phút trước").length,
    ).toBeGreaterThan(0)
    expect(screen.getByText("2 / 3")).toBeInTheDocument()
    expect(screen.getByText("Copy prompt")).toBeInTheDocument()
    expect(screen.getByTitle("Tải ảnh")).toBeInTheDocument()
    expect(screen.getByRole("button", { name: "Đóng" })).toBeInTheDocument()
    expect(
      screen.getByRole("button", { name: "Ảnh trước" }),
    ).toBeInTheDocument()
    expect(screen.getByRole("button", { name: "Ảnh sau" })).toBeInTheDocument()
  })

  it("renders nothing while closed", () => {
    renderLightbox(null)
    expect(screen.queryByRole("dialog")).not.toBeInTheDocument()
  })

  it("navigates with ArrowRight and wraps past the last entry", () => {
    const { onIndexChange } = renderLightbox(2)
    fireEvent.keyDown(screen.getByRole("dialog"), { key: "ArrowRight" })
    expect(onIndexChange).toHaveBeenCalledWith(0)
  })

  it("navigates with ArrowLeft and wraps before the first entry", () => {
    const { onIndexChange } = renderLightbox(0)
    fireEvent.keyDown(screen.getByRole("dialog"), { key: "ArrowLeft" })
    expect(onIndexChange).toHaveBeenCalledWith(2)
  })

  it("jumps to the first entry on Home and the last on End", () => {
    const first = renderLightbox(1)
    fireEvent.keyDown(screen.getByRole("dialog"), { key: "Home" })
    expect(first.onIndexChange).toHaveBeenCalledWith(0)

    cleanup()

    const last = renderLightbox(1)
    fireEvent.keyDown(screen.getByRole("dialog"), { key: "End" })
    expect(last.onIndexChange).toHaveBeenCalledWith(2)
  })

  it("closes on Escape through the Radix dismiss path", () => {
    const { onIndexChange } = renderLightbox(0)
    fireEvent.keyDown(document, { key: "Escape" })
    expect(onIndexChange).toHaveBeenCalledWith(null)
  })

  it("copies the prompt to the clipboard", () => {
    renderLightbox(0)
    fireEvent.click(screen.getByRole("button", { name: "Copy prompt" }))
    expect(writeText).toHaveBeenCalledTimes(1)
    expect(writeText).toHaveBeenCalledWith("first prompt")
  })

  it("preloads the wrapped index±1 neighbors", () => {
    const sources: string[] = []
    class FakeImage {
      set src(value: string) {
        sources.push(value)
      }
      get src(): string {
        return ""
      }
    }
    vi.stubGlobal("Image", FakeImage)

    renderLightbox(1)
    expect(sources).toContain("/image/job_1/output.png")
    expect(sources).toContain("/image/job_3/output.png")
    expect(sources).not.toContain("/image/job_2/output.png")
  })

  it("shows the missing-image fallback when the file 404s", () => {
    renderLightbox(0)
    fireEvent.error(screen.getByAltText("first prompt"))
    expect(
      screen.getByText("Không có ảnh — file có thể đã bị dọn khỏi đĩa."),
    ).toBeInTheDocument()
  })

  it("clamps the position label when the entries array shrinks under an open dialog", () => {
    const onIndexChange = vi.fn()
    const { rerender } = render(
      <Lightbox entries={ENTRIES} index={2} onIndexChange={onIndexChange} />,
    )
    expect(screen.getByText("3 / 3")).toBeInTheDocument()

    // Library refresh dropped two deleted outputs while the dialog is open.
    rerender(
      <Lightbox entries={[ENTRIES[0]]} index={2} onIndexChange={onIndexChange} />,
    )
    expect(screen.getByText("1 / 1")).toBeInTheDocument()
    expect(screen.getByAltText("first prompt")).toBeInTheDocument()
  })

  it("resets the slide direction on close so a reopen enters forward", () => {
    const onIndexChange = vi.fn()
    const { rerender } = render(
      <Lightbox entries={ENTRIES} index={1} onIndexChange={onIndexChange} />,
    )

    // Navigate backwards, then close through the Radix dismiss path — the
    // same path that latches shownIndex must drop the latched direction.
    fireEvent.keyDown(screen.getByRole("dialog"), { key: "ArrowLeft" })
    expect(onIndexChange).toHaveBeenCalledWith(0)
    fireEvent.keyDown(document, { key: "Escape" })
    expect(onIndexChange).toHaveBeenCalledWith(null)

    // Reopen: the freshly mounted image must slide in forward (+40 px enter
    // offset), not with the latched leftward direction (−40 px).
    rerender(<Lightbox entries={ENTRIES} index={0} onIndexChange={onIndexChange} />)
    const image = screen.getByAltText("first prompt")
    expect(image.style.transform).toContain("translateX(40px)")
  })
})
