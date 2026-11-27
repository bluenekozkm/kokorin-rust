import { useEffect, type ReactNode } from "react"

import { useUiStore } from "@/stores/ui-store"

/**
 * Syncs the ui-store theme onto `<html class="dark">`.
 *
 * Kokorin is dark-first by identity: index.html ships with class="dark" so
 * the first paint is already dark, and localStorage (`kokorin.theme`) stays
 * the single source of truth afterwards. No system-preference listener —
 * dark is the default, light is an explicit user choice that persists.
 */
export function ThemeProvider({ children }: { children: ReactNode }) {
  const theme = useUiStore((state) => state.theme)

  useEffect(() => {
    document.documentElement.classList.toggle("dark", theme === "dark")
  }, [theme])

  return <>{children}</>
}
