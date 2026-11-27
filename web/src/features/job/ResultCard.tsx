/**
 * Result card — mounts when the current job settles as `done`.
 *
 * Contents: the output PNG (click → full size in a new tab; the lightbox is
 * a later step), the reference strip, the per-step preview gallery inside a
 * Collapsible, a meta line (seed · steps · W×H · duration) and the
 * "Reproduce" action that copies the job's parameters back into the form.
 *
 * Query gating: this component only mounts for a finished job, so
 * usePreviews/useRefImages fire after the done transition — never during the
 * run. The history record supplies what JobProgress lacks (prompt, W×H,
 * duration); the reproduce button needs it and stays disabled for the brief
 * window before the settled history fetch lands.
 */
import { useState } from "react"
import { motion } from "motion/react"
import { Check, ChevronDown, ImageIcon, Layers, Repeat2 } from "lucide-react"
import { useTranslation } from "react-i18next"
import { toast } from "sonner"

import { imageUrl } from "@/api/client"
import { useRefImages, usePreviews } from "@/api/hooks"
import type { JobProgress, JobRecord } from "@/api/types"
import { Button } from "@/components/ui/button"
import {
  Card,
  CardContent,
  CardFooter,
  CardHeader,
  CardTitle,
} from "@/components/ui/card"
import {
  Collapsible,
  CollapsibleContent,
  CollapsibleTrigger,
} from "@/components/ui/collapsible"
import { formatDuration } from "@/features/job/format"
import { applyJobParams } from "@/features/job/reproduce"

export function ResultCard({
  job,
  record,
}: {
  job: JobProgress
  record?: JobRecord | null
}) {
  const { t } = useTranslation("job")
  const [reproduced, setReproduced] = useState(false)

  if (job.status !== "done" || job.job_id === "") return null

  const outputUrl = imageUrl(job.job_id, "output.png")
  const duration = formatDuration(record?.duration_ms)

  const onReproduce = () => {
    if (record === undefined || record === null) return
    applyJobParams(record)
    setReproduced(true)
    toast.success(t("reproduced"))
  }

  return (
    <motion.div
      initial={{ opacity: 0, scale: 0.98 }}
      animate={{ opacity: 1, scale: 1 }}
      transition={{ duration: 0.25, ease: "easeOut" }}
    >
      <Card aria-label={t("resultTitle")}>
        <CardHeader>
          <CardTitle className="text-sm font-medium text-muted-foreground">
            {t("resultTitle")}
          </CardTitle>
        </CardHeader>
        <CardContent className="flex flex-col gap-3">
          <a
            href={outputUrl}
            target="_blank"
            rel="noreferrer"
            title={t("openFullSize")}
            className="block overflow-hidden rounded-lg border bg-muted"
          >
            <motion.img
              src={outputUrl}
              alt={record?.prompt ?? t("resultTitle")}
              initial={{ opacity: 0 }}
              animate={{ opacity: 1 }}
              transition={{ duration: 0.3, delay: 0.05 }}
              className="h-auto w-full object-contain"
              loading="eager"
            />
          </a>

          <RefStrip jobId={job.job_id} />

          <PreviewGallery jobId={job.job_id} />

          <p
            className="font-mono text-xs text-muted-foreground"
            data-testid="result-meta"
          >
            {[
              job.seed !== null ? `${t("seed")} ${job.seed}` : null,
              job.total_steps > 0 ? t("stepsCount", { count: job.total_steps }) : null,
              record !== undefined && record !== null
                ? `${record.width}×${record.height}`
                : null,
              duration,
            ]
              .filter((part) => part !== null)
              .join(" · ")}
          </p>
        </CardContent>
        <CardFooter>
          <Button
            size="sm"
            variant="outline"
            onClick={onReproduce}
            disabled={record === undefined || record === null}
          >
            {reproduced ? (
              <Check aria-hidden="true" />
            ) : (
              <Repeat2 aria-hidden="true" />
            )}
            {t("reproduce")}
          </Button>
        </CardFooter>
      </Card>
    </motion.div>
  )
}

/** Thumbnails of the references the job ran with, in strip order. */
function RefStrip({ jobId }: { jobId: string }) {
  const { t } = useTranslation("job")
  const query = useRefImages(jobId)
  const refs = query.data?.refs ?? []

  if (refs.length === 0) return null

  return (
    <div className="flex flex-col gap-1.5">
      <p className="flex items-center gap-1.5 text-xs text-muted-foreground">
        <ImageIcon className="size-3.5" aria-hidden="true" />
        {t("refsCaption", { count: refs.length })}
      </p>
      <div className="flex flex-wrap gap-2">
        {refs.map((url, index) => (
          <a
            key={url}
            href={url}
            target="_blank"
            rel="noreferrer"
            title={t("refPosition", { index: index + 1 })}
          >
            <img
              src={url}
              alt={t("refPosition", { index: index + 1 })}
              loading="lazy"
              className="size-14 rounded-md border object-cover"
            />
          </a>
        ))}
      </div>
    </div>
  )
}

/** Per-step previews in a collapsed-by-default horizontal strip. */
function PreviewGallery({ jobId }: { jobId: string }) {
  const { t } = useTranslation("job")
  const [open, setOpen] = useState(false)
  const query = usePreviews(jobId)
  const previews = query.data?.previews ?? []

  if (previews.length === 0) return null

  return (
    <Collapsible open={open} onOpenChange={setOpen}>
      <CollapsibleTrigger className="group flex w-full items-center justify-between gap-2 rounded-md px-1 py-1 text-xs text-muted-foreground hover:text-foreground">
        <span className="flex items-center gap-1.5">
          <Layers className="size-3.5" aria-hidden="true" />
          {t("previewGallery", { count: previews.length })}
        </span>
        <ChevronDown
          className={
            "size-3.5 transition-transform" +
            (open ? " rotate-180" : "")
          }
          aria-hidden="true"
        />
      </CollapsibleTrigger>
      <CollapsibleContent>
        <div className="flex gap-2 overflow-x-auto pb-1 pt-1">
          {previews.map((url, index) => (
            <a
              key={url}
              href={url}
              target="_blank"
              rel="noreferrer"
              title={t("previewThumb", { index: index + 1 })}
              className="shrink-0"
            >
              <img
                src={url}
                alt={t("previewThumb", { index: index + 1 })}
                loading="lazy"
                className="h-20 rounded-md border object-cover"
              />
            </a>
          ))}
        </div>
      </CollapsibleContent>
    </Collapsible>
  )
}
