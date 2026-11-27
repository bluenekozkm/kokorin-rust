import { Moon, Sun } from "lucide-react"
import { useTranslation } from "react-i18next"

import { Badge } from "@/components/ui/badge"
import { Button } from "@/components/ui/button"
import {
  Tooltip,
  TooltipContent,
  TooltipTrigger,
} from "@/components/ui/tooltip"
import { useUiStore, type Lang } from "@/stores/ui-store"

const LANGS: readonly Lang[] = ["vi", "en"]

export function Header() {
  const { t } = useTranslation("common")
  const theme = useUiStore((state) => state.theme)
  const toggleTheme = useUiStore((state) => state.toggleTheme)
  const lang = useUiStore((state) => state.lang)
  const setLang = useUiStore((state) => state.setLang)

  return (
    <header className="flex flex-wrap items-center justify-between gap-3 border-b py-4">
      <div className="flex items-center gap-2.5">
        <img
          src="/favicon.svg"
          alt=""
          aria-hidden="true"
          className="size-8 rounded-md"
        />
        <div className="flex flex-wrap items-baseline gap-x-2.5 gap-y-0.5">
          <h1 className="text-base font-semibold tracking-tight sm:text-lg">
            {t("appName")}
          </h1>
          <Badge variant="secondary" className="font-mono text-[11px]">
            {t("subtitle")}
          </Badge>
        </div>
      </div>

      <div className="flex items-center gap-2">
        <div
          role="group"
          aria-label={t("languageToggle")}
          className="flex items-center rounded-md border p-0.5"
        >
          {LANGS.map((code) => (
            <Button
              key={code}
              variant={lang === code ? "secondary" : "ghost"}
              size="xs"
              className="font-mono"
              aria-pressed={lang === code}
              onClick={() => setLang(code)}
            >
              {code.toUpperCase()}
            </Button>
          ))}
        </div>
        <Tooltip>
          <TooltipTrigger asChild>
            <Button
              variant="ghost"
              size="icon"
              aria-label={t("themeToggle")}
              onClick={toggleTheme}
            >
              {theme === "dark" ? <Sun /> : <Moon />}
            </Button>
          </TooltipTrigger>
          <TooltipContent>{t("themeToggle")}</TooltipContent>
        </Tooltip>
      </div>
    </header>
  )
}
