/**
 * UI store: theme, language, active tab.
 *
 * Persistence contract: two dedicated localStorage keys — `kokorin.theme`
 * and `kokorin.lang` — hold plain `"dark" | "light"` / `"vi" | "en"`
 * strings. The zustand persist middleware writes through a split-key
 * StateStorage so the values stay human-readable in devtools (and the
 * pre-React boot can read them synchronously); `activeTab` deliberately
 * never persists — every session starts on the Playground.
 */

import { create } from "zustand"
import { createJSONStorage, persist, type StateStorage } from "zustand/middleware"

export type Theme = "dark" | "light"
export type Lang = "vi" | "en"
export type TabId = "playground" | "library"

export const THEME_STORAGE_KEY = "kokorin.theme"
export const LANG_STORAGE_KEY = "kokorin.lang"

interface UiState {
  /** App identity is dark; `index.html` ships with `<html class="dark">`. */
  theme: Theme
  lang: Lang
  activeTab: TabId
  setTheme: (theme: Theme) => void
  toggleTheme: () => void
  setLang: (lang: Lang) => void
  setActiveTab: (tab: TabId) => void
}

type PersistedUi = Pick<UiState, "theme" | "lang">
type PersistedEnvelope = { state: Partial<PersistedUi>; version: number }

const PERSIST_VERSION = 1

function isTheme(value: unknown): value is Theme {
  return value === "dark" || value === "light"
}

function isLang(value: unknown): value is Lang {
  return value === "vi" || value === "en"
}

const splitKeyStorage: StateStorage = {
  getItem: (_name) => {
    const theme = localStorage.getItem(THEME_STORAGE_KEY)
    const lang = localStorage.getItem(LANG_STORAGE_KEY)
    if (theme === null && lang === null) return null
    const state: Partial<PersistedUi> = {}
    if (isTheme(theme)) state.theme = theme
    if (isLang(lang)) state.lang = lang
    const envelope: PersistedEnvelope = { state, version: PERSIST_VERSION }
    return JSON.stringify(envelope)
  },
  setItem: (_name, value) => {
    const { state } = JSON.parse(value) as PersistedEnvelope
    if (isTheme(state.theme)) {
      localStorage.setItem(THEME_STORAGE_KEY, state.theme)
    }
    if (isLang(state.lang)) {
      localStorage.setItem(LANG_STORAGE_KEY, state.lang)
    }
  },
  removeItem: () => {
    localStorage.removeItem(THEME_STORAGE_KEY)
    localStorage.removeItem(LANG_STORAGE_KEY)
  },
}

export const useUiStore = create<UiState>()(
  persist(
    (set, get) => ({
      theme: "dark",
      lang: "en",
      activeTab: "playground",
      setTheme: (theme) => set({ theme }),
      toggleTheme: () => set({ theme: get().theme === "dark" ? "light" : "dark" }),
      setLang: (lang) => set({ lang }),
      setActiveTab: (activeTab) => set({ activeTab }),
    }),
    {
      // Logical store name only — the values live under kokorin.theme /
      // kokorin.lang via splitKeyStorage.
      name: "kokorin.ui",
      version: PERSIST_VERSION,
      storage: createJSONStorage(() => splitKeyStorage),
      partialize: (state) => ({ theme: state.theme, lang: state.lang }),
    },
  ),
)

/**
 * Reads the persisted language synchronously (before React renders) so i18n
 * can initialize with the right language on first paint. Unknown values fall
 * back to English — the app's default.
 */
export function readStoredLang(): Lang {
  const stored = localStorage.getItem(LANG_STORAGE_KEY)
  return isLang(stored) ? stored : "en"
}
