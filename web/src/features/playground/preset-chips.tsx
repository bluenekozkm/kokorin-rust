import { Button } from "@/components/ui/button"
import { Label } from "@/components/ui/label"
import { cn } from "@/lib/utils"
import { useTranslation } from "react-i18next"

import { activeQuickPreset, QUICK_PRESETS } from "./presets"
import { useFormValues, useGenerateForm } from "./use-generate-form"

/**
 * One-click presets combining steps + size. The active highlight is computed
 * from the current values on every render — never stored — so editing any of
 * steps/width/height simply un-highlights the preset it came from.
 */
export function PresetChips() {
  const { t } = useTranslation("playground")
  const values = useFormValues()
  const applyQuickPreset = useGenerateForm((state) => state.applyQuickPreset)

  const active = activeQuickPreset(values)

  return (
    <div className="flex flex-col gap-1.5">
      <Label className="text-xs text-muted-foreground">{t("presetsTitle")}</Label>
      <div role="group" aria-label={t("presetsTitle")} className="flex flex-wrap gap-2">
        {QUICK_PRESETS.map((preset) => {
          const isActive = active?.id === preset.id
          return (
            <Button
              key={preset.id}
              type="button"
              variant={isActive ? "default" : "outline"}
              size="sm"
              aria-pressed={isActive}
              className={cn("font-mono text-xs", !isActive && "text-muted-foreground")}
              onClick={() => applyQuickPreset(preset)}
            >
              <span className="font-sans font-medium">{t(`quickPreset.${preset.id}`)}</span>
              {" · "}
              {preset.steps} {t("quickPresetUnit")} · {preset.width}×{preset.height}
            </Button>
          )
        })}
      </div>
    </div>
  )
}
