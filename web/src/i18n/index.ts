import i18n from "i18next"
import { initReactI18next } from "react-i18next"

import type { Lang } from "@/stores/ui-store"
import { en } from "./en"
import { vi } from "./vi"

/**
 * Namespace resources. The i18n instance is initialized before React renders
 * (main.tsx) with the language persisted in the ui store (`kokorin.lang`).
 */
const resources = {
  en: {
    common: en.common,
    playground: en.playground,
    job: en.job,
    library: en.library,
  },
  vi: {
    common: vi.common,
    playground: vi.playground,
    job: vi.job,
    library: vi.library,
  },
} as const

export function initI18n(initialLang: Lang): typeof i18n {
  if (!i18n.isInitialized) {
    void i18n.use(initReactI18next).init({
      resources,
      lng: initialLang,
      fallbackLng: "en",
      defaultNS: "common",
      ns: ["common", "playground", "job", "library"],
      // React already escapes interpolated values.
      interpolation: { escapeValue: false },
      returnNull: false,
    })
  }
  return i18n
}
