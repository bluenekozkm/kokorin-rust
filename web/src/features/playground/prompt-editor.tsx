import { useMemo } from "react"
import { motion } from "motion/react"
import { Sparkles } from "lucide-react"
import { useTranslation } from "react-i18next"

import { MAX_PROMPT_CHARS } from "@/api/types"
import { Badge } from "@/components/ui/badge"
import { Button } from "@/components/ui/button"
import { Label } from "@/components/ui/label"
import { Textarea } from "@/components/ui/textarea"
import { cn } from "@/lib/utils"
import { FieldError } from "./field-error"
import { promptByteLength } from "./validation"
import { useGenerateForm } from "./use-generate-form"
import type { FieldIssue } from "./validation"

interface PromptEditorProps {
  /** Live `prompt` validation issue (required / tooLong), rendered inline. */
  issue?: FieldIssue
}

const EXAMPLE_KEYS = [
  "example1",
  "example2",
  "example3",
  "example4",
  "example5",
] as const

/**
 * Prompt textarea + instruction-style example chips (click fills the field).
 * Examples are English in every language — that is what the model expects.
 */
export function PromptEditor({ issue }: PromptEditorProps) {
  const { t } = useTranslation("playground")
  const prompt = useGenerateForm((state) => state.prompt)
  const setPrompt = useGenerateForm((state) => state.setPrompt)

  const examples = useMemo(() => EXAMPLE_KEYS.map((key) => t(key)), [t])

  // The limit is UTF-8 bytes (what the server counts), not UTF-16 units.
  const promptBytes = useMemo(() => promptByteLength(prompt), [prompt])
  const overLimit = promptBytes > MAX_PROMPT_CHARS
  const errorId = "playground-prompt-error"
  const counterId = "playground-prompt-counter"

  return (
    <div className="flex flex-col gap-2" data-field="prompt">
      <div className="flex flex-wrap items-center justify-between gap-2">
        <Label htmlFor="playground-prompt">{t("promptTitle")}</Label>
        <Badge
          variant="outline"
          className={cn(
            "font-mono text-xs",
            overLimit && "border-destructive text-destructive",
          )}
          id={counterId}
        >
          {t("promptCharCount", { count: promptBytes, max: MAX_PROMPT_CHARS })}
        </Badge>
      </div>
      <Textarea
        id="playground-prompt"
        value={prompt}
        onChange={(event) => setPrompt(event.target.value)}
        placeholder={t("promptPlaceholder")}
        rows={4}
        aria-invalid={issue !== undefined}
        aria-describedby={`${counterId} ${issue !== undefined ? errorId : ""}`.trim()}
        className="min-h-24"
      />
      <p className="text-xs text-muted-foreground">{t("promptHint")}</p>
      {issue !== undefined && <FieldError issue={issue} id={errorId} />}

      <div className="flex flex-col gap-1.5">
        <p className="flex items-center gap-1.5 text-xs text-muted-foreground">
          <Sparkles className="size-3.5" aria-hidden="true" />
          {t("examplesTitle")}
        </p>
        <div className="flex flex-wrap gap-1.5">
          {examples.map((example, index) => (
            <motion.span
              key={index}
              whileHover={{ scale: 1.02 }}
              whileTap={{ scale: 0.98 }}
            >
              <Button
                type="button"
                variant="secondary"
                size="xs"
                className="h-auto max-w-full whitespace-normal text-left text-xs"
                title={example}
                onClick={() => setPrompt(example)}
              >
                {example.length > 48 ? `${example.slice(0, 48)}…` : example}
              </Button>
            </motion.span>
          ))}
        </div>
      </div>
    </div>
  )
}
