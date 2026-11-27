/**
 * Progress card — the always-present top card of the playground right column.
 *
 * - idle / loading: a quiet "no job" note.
 * - active (queued..saving): status badge, phase chip, "N / M" steps, motion
 *   spring width bar, rolling ETA, live preview with crossfade, seed.
 * - terminal (done | cancelled | failed): status badge, duration (from the
 *   history record), and the verbatim server error on failure.
 *
 * Deliberately free of react-query: the job snapshot and the optional history
 * record arrive as props, which keeps rendering testable without mocking.
 */
import {
  useCallback,
  useEffect,
  useRef,
  useState,
  useSyncExternalStore,
  type ComponentProps,
} from "react"
import { AnimatePresence, motion } from "motion/react"
import {
  CircleAlert,
  ImageOff,
  Loader2,
  TriangleAlert,
  X,
} from "lucide-react"
import { useTranslation } from "react-i18next"

import type { JobProgress, JobRecord, JobStatus } from "@/api/types"
import { isJobActive } from "@/api/types"
import { Badge } from "@/components/ui/badge"
import {
  Card,
  CardContent,
  CardHeader,
  CardTitle,
} from "@/components/ui/card"
import { formatDuration } from "@/features/job/format"
import {
  estimateEtaSeconds,
  recordStepSample,
  resetEta,
  subscribeEta,
} from "@/features/job/eta"
import { useGenerateForm } from "@/features/playground/use-generate-form"

type BadgeVariant = NonNullable<ComponentProps<typeof Badge>["variant"]>

/** Badge look per status: primary while working, muted when queued,
 * destructive on failure, outline when cancelled, success-green when done. */
const STATUS_BADGE: Record<JobStatus, { variant: BadgeVariant; className?: string }> = {
  idle: { variant: "outline" },
  queued: { variant: "secondary" },
  encoding: { variant: "default" },
  running: { variant: "default" },
  decoding: { variant: "default" },
  saving: { variant: "default" },
  done: {
    variant: "secondary",
    className: "border-transparent bg-emerald-500/15 text-emerald-600 dark:text-emerald-400",
  },
  cancelled: { variant: "outline" },
  failed: { variant: "destructive" },
}

export function ProgressCard({
  job,
  record,
  loadError,
}: {
  job: JobProgress | undefined
  record?: JobRecord | null
  /** Message of the failed job-status query (server unreachable). Rendered
   * instead of the loading note — "Đang tải…" while the header shows the
   * offline badge would be misleading. */
  loadError?: string | null
}) {
  const { t } = useTranslation(["job", "common"])

  return (
    <Card aria-label={t("job:title")}>
      <CardHeader>
        <CardTitle className="text-sm font-medium text-muted-foreground">
          {t("job:title")}
        </CardTitle>
      </CardHeader>
      <CardContent className="flex flex-col gap-3">
        {loadError != null && job === undefined ? (
          <p className="flex min-w-0 items-center gap-1.5 text-sm text-destructive">
            <TriangleAlert className="size-4 shrink-0" aria-hidden="true" />
            {t("job:loadFailed", { message: loadError })}
          </p>
        ) : job === undefined || job.status === "idle" ? (
          <p className="text-sm text-muted-foreground">
            {job === undefined ? t("common:loading") : t("job:noJob")}
          </p>
        ) : (
          <JobLiveArea job={job} record={record} />
        )}
      </CardContent>
    </Card>
  )
}

function JobLiveArea({
  job,
  record,
}: {
  job: JobProgress
  record?: JobRecord | null
}) {
  const { t } = useTranslation("job")
  const active = isJobActive(job.status)
  const badge = STATUS_BADGE[job.status]
  const duration = formatDuration(record?.duration_ms)

  return (
    <>
      <div className="flex flex-wrap items-center gap-2">
        <Badge
          variant={badge.variant}
          className={
            active ? `${badge.className ?? ""} gap-1.5` : badge.className
          }
          data-status={job.status}
        >
          {active && (
            <span
              className="size-1.5 animate-pulse rounded-full bg-current"
              aria-hidden="true"
            />
          )}
          {t(`statuses.${job.status}`)}
        </Badge>

        {job.phase && (
          <Badge variant="outline" className="text-muted-foreground">
            {t("phase")}: {t(`phases.${job.phase}`)}
          </Badge>
        )}

        {duration && <span className="text-xs text-muted-foreground">{duration}</span>}
        {job.seed !== null && (
          <span className="text-xs text-muted-foreground">
            {t("seed")}: <span className="font-mono">{job.seed}</span>
          </span>
        )}
      </div>

      {active && <ActiveProgress job={job} />}

      {active && <LivePreview job={job} />}

      {job.status === "failed" && job.error && <ErrorBox message={job.error} />}
    </>
  )
}

/** Step counter + spring-width bar + rolling ETA for the active window.
 *
 * The ETA reads through useSyncExternalStore: the poll effect records a
 * (timestamp, step) sample into the module registry, the store notifies, and
 * the snapshot re-derives — no setState-in-effect cascade. */
function ActiveProgress({ job }: { job: JobProgress }) {
  const { t } = useTranslation("job")
  const lastJobRef = useRef<string | null>(null)

  useEffect(() => {
    const previousJobId = lastJobRef.current
    lastJobRef.current = job.job_id
    // A settled job never comes back; drop its sample window so the module
    // map stays bounded across consecutive jobs.
    if (previousJobId !== null && previousJobId !== job.job_id && previousJobId !== "") {
      resetEta(previousJobId)
    }
    if (job.job_id === "") return

    recordStepSample(job.job_id, job.step, Date.now())
  }, [job.job_id, job.step])

  const getEta = useCallback(() => {
    return estimateEtaSeconds(job.job_id, job.step, job.total_steps)
  }, [job.job_id, job.step, job.total_steps])
  const etaSeconds = useSyncExternalStore(subscribeEta, getEta)

  const indeterminate = job.total_steps <= 0
  const percent = indeterminate
    ? 0
    : Math.min(100, (job.step / job.total_steps) * 100)
  const eta =
    job.total_steps > 0 && etaSeconds !== null
      ? formatDuration(etaSeconds * 1000)
      : null
  // The ETA is a rate over the denoise loop only: during decode/save the bar
  // sits at 100 % and "≈ 0s remaining" would be noise — the phase badge tells
  // the story there.
  const etaVisible = job.phase === "denoise"

  return (
    <div className="flex flex-col gap-1.5">
      <div className="flex flex-wrap items-center justify-between gap-x-3 gap-y-0.5 text-xs text-muted-foreground">
        {job.total_steps > 0 ? (
          <span>{t("stepProgress", { step: job.step, total: job.total_steps })}</span>
        ) : (
          <span>{t("preparing")}</span>
        )}
        {etaVisible && (
          <span className="font-mono">
            {eta !== null
              ? t("etaRemaining", { time: eta })
              : t("etaPending")}
          </span>
        )}
      </div>

      {indeterminate ? (
        <div className="h-2 w-full overflow-hidden rounded-full bg-primary/20">
          <div className="h-full w-1/3 animate-pulse rounded-full bg-primary/60" />
        </div>
      ) : (
        <div
          role="progressbar"
          aria-valuemin={0}
          aria-valuemax={job.total_steps}
          aria-valuenow={job.step}
          aria-label={t("stepProgress", { step: job.step, total: job.total_steps })}
          className="h-2 w-full overflow-hidden rounded-full bg-primary/20"
        >
          <motion.div
            className="h-full rounded-full bg-primary"
            initial={false}
            animate={{ width: `${percent}%` }}
            transition={{ type: "spring", stiffness: 120, damping: 20 }}
          />
        </div>
      )}
    </div>
  )
}

/** Verbatim server error — never paraphrased, it is a runtime diagnostic. */
function ErrorBox({ message }: { message: string }) {
  const { t } = useTranslation("job")
  return (
    <div className="flex items-start gap-2 rounded-lg border border-destructive/40 bg-destructive/5 p-3">
      <CircleAlert className="mt-0.5 size-4 shrink-0 text-destructive" aria-hidden="true" />
      <div className="flex min-w-0 flex-col gap-0.5">
        <p className="text-xs font-medium text-destructive">{t("errorCaption")}</p>
        <p className="min-w-0 break-words text-sm text-destructive">{message}</p>
      </div>
    </div>
  )
}

/** Live preview: aspect-fixed box, crossfade on URL change, early-step hint. */
export function LivePreview({ job }: { job: JobProgress }) {
  const { t } = useTranslation("job")
  const width = useGenerateForm((state) => state.width)
  const height = useGenerateForm((state) => state.height)
  const [hintOpen, setHintOpen] = useState(true)

  return (
    <div className="flex flex-col gap-1.5">
      <div
        className="relative w-full overflow-hidden rounded-lg border bg-muted"
        style={{ aspectRatio: `${width} / ${height}` }}
      >
        <AnimatePresence initial={false}>
          {job.preview_url ? (
            <motion.img
              key={job.preview_url}
              src={job.preview_url}
              alt={t("previewStep", { step: job.step })}
              initial={{ opacity: 0 }}
              animate={{ opacity: 1 }}
              exit={{ opacity: 0 }}
              transition={{ duration: 0.3, ease: "easeOut" }}
              className="absolute inset-0 h-full w-full object-contain"
            />
          ) : (
            <motion.div
              key="placeholder"
              initial={{ opacity: 0 }}
              animate={{ opacity: 1 }}
              exit={{ opacity: 0 }}
              className="absolute inset-0 flex flex-col items-center justify-center gap-2 text-muted-foreground"
            >
              <Loader2 className="size-6 motion-safe:animate-spin" aria-hidden="true" />
              <p className="px-4 text-center text-xs">{t("previewWaiting")}</p>
            </motion.div>
          )}
        </AnimatePresence>
      </div>

      <div className="flex items-center justify-between gap-2 text-xs text-muted-foreground">
        <span className="flex items-center gap-1">
          <ImageOff className="size-3" aria-hidden="true" />
          {job.preview_url
            ? t("previewStep", { step: job.step })
            : t("previewNone")}
        </span>
        {job.preview_url && hintOpen && (
          <button
            type="button"
            onClick={() => setHintOpen(false)}
            className="flex min-w-0 items-center gap-1 text-left hover:text-foreground"
            title={t("dismissHint")}
          >
            <span className="truncate">{t("previewEarlyHint")}</span>
            <X className="size-3 shrink-0" aria-hidden="true" />
          </button>
        )}
      </div>
    </div>
  )
}
