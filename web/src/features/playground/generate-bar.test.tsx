/**
 * GenerateBar submit gating around the collapsed Advanced panel: when the
 * first blocking issue lives inside the panel, submitting must open it (the
 * inline error and the scroll anchor are mounted by CollapsibleContent only
 * when open). Hooks are mocked at the module boundary, as in the
 * HistoryList tests; the panel visibility runs against the real form store.
 */
import { beforeEach, afterEach, describe, expect, it, vi } from "vitest"
import { cleanup, fireEvent, render, screen } from "@testing-library/react"
import "@testing-library/jest-dom/vitest"

import {
  useCancelMutation,
  useConfig,
  useGenerateMutation,
  useJob,
} from "@/api/hooks"
import { initI18n } from "@/i18n"
import { AdvancedPanel } from "./advanced-panel"
import { GenerateBar } from "./generate-bar"
import {
  DEFAULT_FORM_VALUES,
  useGenerateForm,
} from "./use-generate-form"

initI18n("vi")

vi.mock("@/api/hooks", () => ({
  useConfig: vi.fn(),
  useJob: vi.fn(),
  useGenerateMutation: vi.fn(),
  useCancelMutation: vi.fn(),
}))

const mockedUseJob = vi.mocked(useJob)
const mockedUseConfig = vi.mocked(useConfig)
const mockedUseGenerateMutation = vi.mocked(useGenerateMutation)
const mockedUseCancelMutation = vi.mocked(useCancelMutation)

/** The components only read `data`/`isPending`/`mutate`; the rest of the
 * hook result surface is irrelevant to this render tree. */
function mockIdleHooks() {
  mockedUseJob.mockReturnValue({
    data: undefined,
  } as unknown as ReturnType<typeof useJob>)
  mockedUseConfig.mockReturnValue({
    data: undefined,
    isPending: true,
  } as unknown as ReturnType<typeof useConfig>)
  mockedUseGenerateMutation.mockReturnValue({
    mutate: vi.fn(),
    isPending: false,
  } as unknown as ReturnType<typeof useGenerateMutation>)
  mockedUseCancelMutation.mockReturnValue({
    mutate: vi.fn(),
    isPending: false,
  } as unknown as ReturnType<typeof useCancelMutation>)
}

beforeEach(() => {
  localStorage.clear()
  mockIdleHooks()
  useGenerateForm.setState({
    ...DEFAULT_FORM_VALUES,
    refs: [],
    lastSeed: null,
    advancedOpen: false,
  })
  // jsdom does not implement scrolling.
  Element.prototype.scrollIntoView = vi.fn()
  // Radix CollapsibleContent measures itself on mount.
  vi.stubGlobal(
    "ResizeObserver",
    class {
      observe() {}
      unobserve() {}
      disconnect() {}
    },
  )
})

afterEach(() => {
  cleanup()
  vi.unstubAllGlobals()
  // @ts-expect-error remove the jsdom stub again
  delete Element.prototype.scrollIntoView
  vi.clearAllMocks()
})

describe("GenerateBar: Advanced panel auto-open", () => {
  it("opens the collapsed panel when the first issue lives inside it", () => {
    render(
      <>
        <AdvancedPanel />
        <GenerateBar
          issues={{
            previewEvery: {
              field: "previewEvery",
              code: "range",
              params: { min: 0, max: 100 },
            },
          }}
        />
      </>,
    )

    const toggle = screen.getByRole("button", { name: /Nâng cao/ })
    expect(toggle).toHaveAttribute("aria-expanded", "false")
    expect(screen.queryByText("Xem trước khi chạy")).not.toBeInTheDocument()

    fireEvent.click(screen.getByRole("button", { name: "Tạo ảnh" }))

    // Controlled state flipped and the field anchor exists now.
    expect(useGenerateForm.getState().advancedOpen).toBe(true)
    expect(screen.getByRole("button", { name: /Nâng cao/ })).toHaveAttribute(
      "aria-expanded",
      "true",
    )
    expect(screen.getByText("Xem trước khi chạy")).toBeInTheDocument()
  })

  it("leaves the panel closed for an issue outside it", () => {
    render(
      <>
        <AdvancedPanel />
        <GenerateBar
          issues={{
            steps: { field: "steps", code: "range", params: { min: 1, max: 150 } },
          }}
        />
      </>,
    )

    fireEvent.click(screen.getByRole("button", { name: "Tạo ảnh" }))

    expect(useGenerateForm.getState().advancedOpen).toBe(false)
    expect(screen.getByRole("button", { name: /Nâng cao/ })).toHaveAttribute(
      "aria-expanded",
      "false",
    )
  })
})
