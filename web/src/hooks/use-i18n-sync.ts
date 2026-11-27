import { useEffect } from "react"
import i18n from "i18next"

import { useUiStore } from "@/stores/ui-store"

/**
 * One-way sync: the ui store owns the language (`kokorin.lang`); this hook
 * applies it to the i18next instance and the <html lang> attribute whenever
 * it changes (or on first mount).
 */
export function useI18nSync(): void {
  const lang = useUiStore((state) => state.lang)

  useEffect(() => {
    if (i18n.language !== lang) {
      void i18n.changeLanguage(lang)
    }
    document.documentElement.lang = lang
  }, [lang])
}
