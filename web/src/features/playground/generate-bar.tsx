import { AnimatePresence, motion } from "motion/react"
import { Ban, Loader2, Play } from "lucide-react"
import { useTranslation } from "react-i18next"
import { toast } from "sonner"

import {
  useCancelMutation,
  useGenerateMutation,
  useJob,
} from "@/api/hooks"
import { isJobActive } from "@/api/types"
import { Button } from "@/components/ui/button"
import {
  ADVANCED_PANEL_FIELDS,
  firstIssueField,
  type FieldIssues,
} from "./validation"
import { buildRequest, useFormValues, useGenerateForm } from "./use-generate-form"

/**
 * Submit / cancel strip. Click validates first: any field issue blocks the
 * submit with a toast and a smooth scroll to the first offending field
 * (issues render inline next to their fields) — a field inside the collapsed
 * Advanced panel is made visible first so the anchor exists. Server 400/409
 * answers surface verbatim through a toast. The seed actually used by the
 * last accepted job — including randomly resolved ones — is displayed here.
 */
export function GenerateBar({ issues }: { issues: FieldIssues }) {
  const { t } = useTranslation(["playground", "job"])
  const values = useFormValues()
  const refs = useGenerateForm((state) => state.refs)
  const setLastSeed = useGenerateForm((state) => state.setLastSeed)
  const lastSeed = useGenerateForm((state) => state.lastSeed)
  const setAdvancedOpen = useGenerateForm((state) => state.setAdvancedOpen)

  const jobQuery = useJob()
  const jobActive = jobQuery.data !== undefined && isJobActive(jobQuery.data.status)

  const generateMutation = useGenerateMutation()
  const cancelMutation = useCancelMutation()

  const scrollToField = (field: string) => {
    document
      .querySelector(`[data-field="${field}"]`)
      ?.scrollIntoView({ behavior: "smooth", block: "center" })
  }

  const onSubmit = () => {
    const firstField = firstIssueField(issues)
    if (firstField !== null) {
      toast.warning(t("fixErrorsToast"))
      if (ADVANCED_PANEL_FIELDS.has(firstField)) {
        // The anchor is inside the collapsed panel: open it, then scroll on
        // the next frame once CollapsibleContent has mounted the field.
        setAdvancedOpen(true)
        requestAnimationFrame(() => scrollToField(firstField))
        return
      }
      scrollToField(firstField)
      return
    }
    const refFiles = refs.map((ref) => ref.file)
    generateMutation.mutate(
      { request: buildRequest(values), refs: refFiles },
      {
        onSuccess: (accepted) => {
          setLastSeed(accepted.seed)
          toast.success(t("generateAccepted", { seed: accepted.seed }))
        },
        onError: (error) => toast.error(t("generateFailed", { message: error.message })),
      },
    )
  }

  const onCancel = () => {
    cancelMutation.mutate(undefined, {
      onSuccess: () => toast(t("job:cancelSent")),
      onError: (error) => toast.error(t("job:cancelFailed", { message: error.message })),
    })
  }

  const submitting = generateMutation.isPending

  return (
    <div className="flex flex-col gap-2 border-t pt-4">
      <div className="flex flex-wrap items-center gap-3">
        <Button
          type="button"
          size="lg"
          disabled={submitting || jobActive}
          onClick={onSubmit}
          className="min-w-40"
        >
          {submitting ? (
            <Loader2 className="motion-safe:animate-spin" aria-hidden="true" />
          ) : (
            <Play aria-hidden="true" />
          )}
          {submitting ? t("generating") : t("generate")}
        </Button>

        <AnimatePresence initial={false}>
          {jobActive && (
            <motion.div
              initial={{ opacity: 0, x: -8 }}
              animate={{ opacity: 1, x: 0 }}
              exit={{ opacity: 0, x: -8 }}
              transition={{ duration: 0.18, ease: "easeOut" }}
            >
              <Button
                type="button"
                variant="destructive"
                onClick={onCancel}
                disabled={cancelMutation.isPending}
              >
                <Ban aria-hidden="true" />
                {t("job:cancel")}
              </Button>
            </motion.div>
          )}
        </AnimatePresence>

        {jobActive && (
          <span className="text-xs text-muted-foreground">{t("busyHint")}</span>
        )}
      </div>

      {lastSeed !== null && (
        <p className="font-mono text-xs text-muted-foreground">
          {t("seedUsed", { seed: lastSeed })}
        </p>
      )}
    </div>
  )
}
