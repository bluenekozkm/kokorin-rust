import { beforeEach, describe, expect, it, vi } from "vitest"

import {
  LANG_STORAGE_KEY,
  readStoredLang,
  THEME_STORAGE_KEY,
  useUiStore,
} from "./ui-store"

beforeEach(() => {
  localStorage.clear()
  useUiStore.setState({ theme: "dark", lang: "en", activeTab: "playground" })
})

describe("ui store defaults", () => {
  it("starts dark, English, on the Playground tab", () => {
    const state = useUiStore.getState()
    expect(state.theme).toBe("dark")
    expect(state.lang).toBe("en")
    expect(state.activeTab).toBe("playground")
  })

  it("toggles the theme", () => {
    useUiStore.getState().toggleTheme()
    expect(useUiStore.getState().theme).toBe("light")
    useUiStore.getState().toggleTheme()
    expect(useUiStore.getState().theme).toBe("dark")
  })
})

describe("ui store persistence", () => {
  it("persists theme under kokorin.theme and lang under kokorin.lang", () => {
    useUiStore.getState().setTheme("light")
    useUiStore.getState().setLang("vi")
    expect(localStorage.getItem(THEME_STORAGE_KEY)).toBe("light")
    expect(localStorage.getItem(LANG_STORAGE_KEY)).toBe("vi")
  })

  it("never persists the active tab", () => {
    useUiStore.getState().setActiveTab("library")
    expect(useUiStore.getState().activeTab).toBe("library")
    expect(localStorage.getItem("kokorin.ui")).toBeNull()
    expect(localStorage.getItem(THEME_STORAGE_KEY)).toBe("dark")
    expect(localStorage.getItem(LANG_STORAGE_KEY)).toBe("en")
  })

  it("rehydrates theme and lang from the split keys in a fresh store", async () => {
    localStorage.setItem(THEME_STORAGE_KEY, "light")
    localStorage.setItem(LANG_STORAGE_KEY, "en")

    vi.resetModules()
    const fresh = await import("./ui-store")
    const state = fresh.useUiStore.getState()
    expect(state.theme).toBe("light")
    expect(state.lang).toBe("en")
    // The tab always starts on the Playground, persisted or not.
    expect(state.activeTab).toBe("playground")
  })

  it("ignores corrupt persisted values and falls back to defaults", async () => {
    localStorage.setItem(THEME_STORAGE_KEY, "solarized")
    localStorage.setItem(LANG_STORAGE_KEY, "fr")

    vi.resetModules()
    const fresh = await import("./ui-store")
    const state = fresh.useUiStore.getState()
    expect(state.theme).toBe("dark")
    expect(state.lang).toBe("en")
  })
})

describe("readStoredLang", () => {
  it("reads the persisted language synchronously", () => {
    localStorage.setItem(LANG_STORAGE_KEY, "vi")
    expect(readStoredLang()).toBe("vi")
  })

  it("falls back to English when missing or unknown", () => {
    localStorage.removeItem(LANG_STORAGE_KEY)
    expect(readStoredLang()).toBe("en")
    localStorage.setItem(LANG_STORAGE_KEY, "fr")
    expect(readStoredLang()).toBe("en")
  })
})
