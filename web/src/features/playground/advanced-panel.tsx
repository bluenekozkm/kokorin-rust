import { useMemo, useState } from "react"
import { Braces, ChevronDown, Info, Settings2 } from "lucide-react"
import { useTranslation } from "react-i18next"

import { useConfig } from "@/api/hooks"
import { Button } from "@/components/ui/button"
import { Label } from "@/components/ui/label"
import {
  Collapsible,
  CollapsibleContent,
  CollapsibleTrigger,
} from "@/components/ui/collapsible"
import {
  Select,
  SelectContent,
  SelectItem,
  SelectTrigger,
  SelectValue,
} from "@/components/ui/select"
import { Slider } from "@/components/ui/slider"
import { Textarea } from "@/components/ui/textarea"
import { cn } from "@/lib/utils"
import { formatBytes } from "./format"
import { FieldError } from "./field-error"
import { NumberInput } from "./number-input"
import { buildRequest, useFormValues, useGenerateForm } from "./use-generate-form"
import type { FieldIssue } from "./validation"

interface AdvancedPanelProps {
  cfgIssue?: FieldIssue
  /** Cross-field issue on the negative prompt (CFG > 1 requires negative). */
  negativeIssue?: FieldIssue
}

/**
 * Advanced parameters, collapsed by default. CFG works in both text-to-image
 * and image-to-image modes; > 1.0 requires a non-empty negative prompt.
 *
 * The open state lives in the form store (not local state): the submit path
 * opens the panel before scrolling to a field error that lives inside it.
 */
export function AdvancedPanel({ cfgIssue, negativeIssue }: AdvancedPanelProps) {
  const { t } = useTranslation("playground")
  const open = useGenerateForm((state) => state.advancedOpen)
  const setOpen = useGenerateForm((state) => state.setAdvancedOpen)

  return (
    <Collapsible open={open} onOpenChange={setOpen}>
      <CollapsibleTrigger asChild>
        <Button
          type="button"
          variant="ghost"
          size="sm"
          className="self-start text-muted-foreground"
          aria-expanded={open}
        >
          <Settings2 />
          {t("advancedTitle")}
          <ChevronDown
            className={cn("transition-transform", open && "rotate-180")}
          />
        </Button>
      </CollapsibleTrigger>
      <CollapsibleContent>
        <div className="mt-2 flex flex-col gap-6 border-t pt-4">
          <CfgSection cfgIssue={cfgIssue} negativeIssue={negativeIssue} />
          <PreviewEverySection />
          <RequestPreview />
        </div>
      </CollapsibleContent>
    </Collapsible>
  )
}

/** CFG slider + number — unlocked in both modes; > 1.0 requires a negative prompt. */
function CfgSection({
  cfgIssue,
  negativeIssue,
}: {
  cfgIssue?: FieldIssue
  negativeIssue?: FieldIssue
}) {
  const { t } = useTranslation("playground")
  const cfg = useGenerateForm((state) => state.cfg)
  const setCfg = useGenerateForm((state) => state.setCfg)
  const negativePrompt = useGenerateForm((state) => state.negativePrompt)
  const setNegativePrompt = useGenerateForm((state) => state.setNegativePrompt)

  return (
    <div className="flex flex-col gap-4" data-field="cfg">
      <div className="flex flex-col gap-2">
        <div className="flex items-center gap-2">
          <Label htmlFor="playground-cfg">{t("cfgLabel")}</Label>
          <span className="font-mono text-xs text-muted-foreground">{cfg.toFixed(1)}</span>
        </div>
        <div className="flex items-center gap-3">
          <Slider
            value={[cfg]}
            min={1}
            max={8}
            step={0.1}
            onValueChange={([val]) => val !== undefined && setCfg(val)}
            aria-label={t("cfgLabel")}
            className="flex-1"
          />
          <NumberInput
            id="playground-cfg"
            value={cfg}
            onValueChange={setCfg}
            min={1}
            max={8}
            step={0.1}
            className="w-20 shrink-0 text-center font-mono"
          />
        </div>
        <p className="flex items-start gap-1.5 text-xs text-muted-foreground">
          <Info className="mt-0.5 size-3.5 shrink-0" aria-hidden="true" />
          {t("cfgTextHint")}
        </p>
        {cfgIssue !== undefined && (
          <FieldError issue={cfgIssue} id="playground-cfg-error" />
        )}
      </div>

      <div className="flex flex-col gap-2" data-field="negative">
        <Label htmlFor="playground-negative" className="text-muted-foreground">
          {t("negativeLabel")}
        </Label>
        <Textarea
          id="playground-negative"
          value={negativePrompt}
          onChange={(event) => setNegativePrompt(event.target.value)}
          rows={2}
          placeholder={t("negativePlaceholder")}
          aria-invalid={negativeIssue !== undefined}
          aria-describedby={
            negativeIssue !== undefined ? "playground-negative-error" : undefined
          }
        />
        <p className="flex items-start gap-1.5 text-xs text-muted-foreground">
          <Info className="mt-0.5 size-3.5 shrink-0" aria-hidden="true" />
          {t("negativeInertHint")}
        </p>
        {negativeIssue !== undefined && (
          <FieldError issue={negativeIssue} id="playground-negative-error" />
        )}
      </div>
    </div>
  )
}

/** Preview cadence: server default or an explicit every-N-steps value. */
function PreviewEverySection() {
  const { t } = useTranslation("playground")
  const previewEvery = useGenerateForm((state) => state.previewEvery)
  const setPreviewEvery = useGenerateForm((state) => state.setPreviewEvery)
  const configQuery = useConfig()
  const configPreview = configQuery.data?.preview_every

  return (
    <div className="flex flex-col gap-2" data-field="previewEvery">
      <Label htmlFor="playground-preview-every">{t("previewEveryLabel")}</Label>
      <Select
        value={previewEvery === null ? "config" : String(previewEvery)}
        onValueChange={(value) => {
          setPreviewEvery(value === "config" ? null : Number(value))
        }}
      >
        <SelectTrigger id="playground-preview-every" className="w-full">
          <SelectValue />
        </SelectTrigger>
        <SelectContent>
          <SelectItem value="config">
            {t("previewDefault", { value: configPreview ?? "—" })}
          </SelectItem>
          <SelectItem value="0">{t("previewOff")}</SelectItem>
          <SelectItem value="1">{t("previewStep1")}</SelectItem>
          <SelectItem value="5">{t("previewStep5")}</SelectItem>
          <SelectItem value="10">{t("previewStep10")}</SelectItem>
        </SelectContent>
      </Select>
    </div>
  )
}

/** Live view of exactly what will be POSTed, refs listed with byte sizes. */
function RequestPreview() {
  const { t } = useTranslation("playground")
  const values = useFormValues()
  const refs = useGenerateForm((state) => state.refs)

  const requestJson = useMemo(
    () => JSON.stringify(buildRequest(values), null, 2),
    [values],
  )
  const [open, setOpen] = useState(false)

  return (
    <Collapsible open={open} onOpenChange={setOpen}>
      <CollapsibleTrigger asChild>
        <Button
          type="button"
          variant="ghost"
          size="sm"
          className="self-start text-muted-foreground"
          aria-expanded={open}
        >
          <Braces />
          {t("requestPreviewTitle")}
          <ChevronDown
            className={cn("transition-transform", open && "rotate-180")}
          />
        </Button>
      </CollapsibleTrigger>
      <CollapsibleContent>
        <div className="mt-2 flex flex-col gap-2">
          <pre className="max-h-64 overflow-auto rounded-md border bg-muted/40 p-3 font-mono text-xs leading-relaxed">
            {requestJson}
          </pre>
          {refs.length === 0 ? (
            <p className="text-xs text-muted-foreground">{t("requestRefsNone")}</p>
          ) : (
            <ul className="flex flex-col gap-0.5 text-xs text-muted-foreground">
              {refs.map((ref, index) => (
                <li key={ref.id} className="font-mono">
                  {t("requestRefItem", {
                    index: index + 1,
                    name: ref.file.name,
                    size: formatBytes(ref.file.size),
                  })}
                </li>
              ))}
            </ul>
          )}
        </div>
      </CollapsibleContent>
    </Collapsible>
  )
}
