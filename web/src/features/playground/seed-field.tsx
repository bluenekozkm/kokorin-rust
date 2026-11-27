import { Dices } from "lucide-react"
import { useTranslation } from "react-i18next"

import { MAX_SEED } from "@/api/types"
import { Button } from "@/components/ui/button"
import { Label } from "@/components/ui/label"
import { Switch } from "@/components/ui/switch"
import { NumberInput } from "./number-input"
import { FieldError } from "./field-error"
import { useGenerateForm } from "./use-generate-form"
import type { FieldIssue } from "./validation"

interface SeedFieldProps {
  /** Live `seed` validation issue (integer / range), rendered inline. */
  issue?: FieldIssue
}

/** Uniformly random u32 — the same domain the server resolves random seeds in. */
function randomSeed(): number {
  return Math.floor(Math.random() * (MAX_SEED + 1))
}

/**
 * Seed control: numeric input + "random each run" switch + dice button.
 * While random is on the stored seed is kept (dice still works) but the field
 * is disabled and the request omits the seed entirely; the server then
 * reports the actual seed, which the generate bar surfaces as "seed used".
 */
export function SeedField({ issue }: SeedFieldProps) {
  const { t } = useTranslation("playground")
  const seedRandom = useGenerateForm((state) => state.seedRandom)
  const setSeedRandom = useGenerateForm((state) => state.setSeedRandom)
  const seed = useGenerateForm((state) => state.seed)
  const setSeed = useGenerateForm((state) => state.setSeed)

  const errorId = "playground-seed-error"

  return (
    <div className="flex flex-col gap-2" data-field="seed">
      <div className="flex flex-wrap items-center justify-between gap-2">
        <Label htmlFor="playground-seed">{t("seedLabel")}</Label>
        <div className="flex items-center gap-2">
          <Label
            htmlFor="playground-seed-random"
            className="text-xs text-muted-foreground"
          >
            {t("seedRandom")}
          </Label>
          <Switch
            id="playground-seed-random"
            checked={seedRandom}
            onCheckedChange={setSeedRandom}
          />
        </div>
      </div>

      <div className="flex items-center gap-2">
        <NumberInput
          id="playground-seed"
          value={seed}
          onValueChange={setSeed}
          min={0}
          max={MAX_SEED}
          step={1}
          disabled={seedRandom}
          aria-invalid={issue !== undefined}
          aria-describedby={issue !== undefined ? errorId : undefined}
          className="w-44 font-mono"
        />
        <Button
          type="button"
          variant="outline"
          size="icon"
          aria-label={t("seedDice")}
          title={t("seedDice")}
          onClick={() => setSeed(randomSeed())}
        >
          <Dices />
        </Button>
      </div>
      <p className="text-xs text-muted-foreground">
        {seedRandom ? t("seedRandomHint") : t("seedFixedHint")}
      </p>
      {issue !== undefined && <FieldError issue={issue} id={errorId} />}
    </div>
  )
}
