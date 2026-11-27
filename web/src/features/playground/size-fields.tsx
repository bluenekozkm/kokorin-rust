import { useTranslation } from "react-i18next"

import { MAX_SIDE, MIN_SIDE, RESOLUTION_MULTIPLE } from "@/api/types"
import { Label } from "@/components/ui/label"
import {
  Select,
  SelectContent,
  SelectItem,
  SelectTrigger,
  SelectValue,
} from "@/components/ui/select"
import { SIZE_PRESETS, isSizePresetId } from "./presets"
import { FieldError } from "./field-error"
import { NumberInput } from "./number-input"
import { useGenerateForm } from "./use-generate-form"
import type { FieldIssues } from "./validation"

interface SizeFieldsProps {
  /** Live width/height issues, rendered under the respective input. */
  issues: FieldIssues
}

/**
 * Size preset Select + W/H numeric inputs. Editing either axis recomputes the
 * stored preset id (`matchingSizePresetId`): exact preset dims keep the named
 * selection highlighted, everything else — including out-of-grid typos —
 * switches the Select to "custom" until validation passes or a preset is
 * picked again.
 */
export function SizeFields({ issues }: SizeFieldsProps) {
  const { t } = useTranslation("playground")
  const sizePreset = useGenerateForm((state) => state.sizePreset)
  const setSizePreset = useGenerateForm((state) => state.setSizePreset)
  const width = useGenerateForm((state) => state.width)
  const height = useGenerateForm((state) => state.height)
  const setWidth = useGenerateForm((state) => state.setWidth)
  const setHeight = useGenerateForm((state) => state.setHeight)

  return (
    <div className="flex flex-col gap-2">
      <Label htmlFor="playground-size-preset">{t("sizeTitle")}</Label>
      <Select
        value={sizePreset}
        onValueChange={(value) => {
          if (isSizePresetId(value)) setSizePreset(value)
        }}
      >
        <SelectTrigger id="playground-size-preset" className="w-full">
          <SelectValue />
        </SelectTrigger>
        <SelectContent>
          {SIZE_PRESETS.map((preset) => (
            <SelectItem key={preset.id} value={preset.id}>
              {preset.width !== null && preset.height !== null
                ? `${t(`sizePreset.${preset.id}`)} · ${preset.width}×${preset.height}`
                : t("sizePreset.custom")}
            </SelectItem>
          ))}
        </SelectContent>
      </Select>

      <div className="grid grid-cols-2 gap-3">
        <div className="flex flex-col gap-1.5" data-field="width">
          <Label
            htmlFor="playground-width"
            className="text-xs text-muted-foreground"
          >
            {t("widthLabel")}
          </Label>
          <NumberInput
            id="playground-width"
            value={width}
            onValueChange={setWidth}
            min={MIN_SIDE}
            max={MAX_SIDE}
            step={RESOLUTION_MULTIPLE}
            aria-invalid={issues.width !== undefined}
            aria-describedby={
              issues.width !== undefined ? "playground-width-error" : undefined
            }
          />
          {issues.width !== undefined && (
            <FieldError issue={issues.width} id="playground-width-error" />
          )}
        </div>
        <div className="flex flex-col gap-1.5" data-field="height">
          <Label
            htmlFor="playground-height"
            className="text-xs text-muted-foreground"
          >
            {t("heightLabel")}
          </Label>
          <NumberInput
            id="playground-height"
            value={height}
            onValueChange={setHeight}
            min={MIN_SIDE}
            max={MAX_SIDE}
            step={RESOLUTION_MULTIPLE}
            aria-invalid={issues.height !== undefined}
            aria-describedby={
              issues.height !== undefined ? "playground-height-error" : undefined
            }
          />
          {issues.height !== undefined && (
            <FieldError issue={issues.height} id="playground-height-error" />
          )}
        </div>
      </div>
    </div>
  )
}
