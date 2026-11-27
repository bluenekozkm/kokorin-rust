import { useTranslation } from "react-i18next"

import { MAX_STEPS, MIN_STEPS } from "@/api/types"
import { Label } from "@/components/ui/label"
import { Slider } from "@/components/ui/slider"
import { NumberInput } from "./number-input"
import { FieldError } from "./field-error"
import { useGenerateForm } from "./use-generate-form"
import type { FieldIssue } from "./validation"

interface StepsFieldProps {
  /** Live `steps` validation issue (integer / range), rendered inline. */
  issue?: FieldIssue
}

/**
 * Steps: slider (1..=150) and numeric input kept in sync through the store.
 * The slider clamps its *display* only — a typed out-of-range value stays in
 * the form so validation can flag it exactly like the server would.
 */
export function StepsField({ issue }: StepsFieldProps) {
  const { t } = useTranslation("playground")
  const steps = useGenerateForm((state) => state.steps)
  const setSteps = useGenerateForm((state) => state.setSteps)

  const sliderValue = Number.isFinite(steps)
    ? Math.min(MAX_STEPS, Math.max(MIN_STEPS, steps))
    : MIN_STEPS
  const errorId = "playground-steps-error"

  return (
    <div className="flex flex-col gap-2" data-field="steps">
      <Label htmlFor="playground-steps">{t("steps")}</Label>
      <div className="flex items-center gap-3">
        <Slider
          value={[sliderValue]}
          min={MIN_STEPS}
          max={MAX_STEPS}
          step={1}
          aria-label={t("steps")}
          onValueChange={(value) => {
            const next = value[0]
            if (next !== undefined) setSteps(next)
          }}
          className="flex-1"
        />
        <NumberInput
          id="playground-steps"
          value={steps}
          onValueChange={setSteps}
          min={MIN_STEPS}
          max={MAX_STEPS}
          step={1}
          aria-invalid={issue !== undefined}
          aria-describedby={issue !== undefined ? errorId : undefined}
          className="w-20 shrink-0 text-center font-mono"
        />
      </div>
      <p className="text-xs text-muted-foreground">{t("stepsHint")}</p>
      {issue !== undefined && <FieldError issue={issue} id={errorId} />}
    </div>
  )
}
