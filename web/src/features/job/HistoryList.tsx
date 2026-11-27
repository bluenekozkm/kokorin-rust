/**
 * History list — the latest 30 settled jobs, newest first, in the bottom card
 * of the playground right column.
 *
 * Each row is a button: clicking it reproduces that job's parameters in the
 * form (same code path as the ResultCard "Reproduce" button) and confirms
 * with a toast. Rows stagger in; the settled status is color-coded like the
 * progress card badges.
 */
import type { ComponentProps } from "react"
import { motion, type Variants } from "motion/react"
import { History, ImageOff, RefreshCw, TriangleAlert } from "lucide-react"
import { useTranslation } from "react-i18next"
import { toast } from "sonner"

import { useHistory } from "@/api/hooks"
import type { JobRecord, SettledJobStatus } from "@/api/types"
import { Badge } from "@/components/ui/badge"
import { Button } from "@/components/ui/button"
import { Card, CardContent, CardHeader, CardTitle } from "@/components/ui/card"
import { applyJobParams } from "@/features/job/reproduce"
import { relativeTime } from "@/features/job/relative-time"
import { useNow } from "@/features/job/use-now"

type BadgeVariant = NonNullable<ComponentProps<typeof Badge>["variant"]>

const rows: Variants = {
  hidden: {},
  show: { transition: { staggerChildren: 0.04 } },
}

const row: Variants = {
  hidden: { opacity: 0, y: 6 },
  show: { opacity: 1, y: 0, transition: { duration: 0.2, ease: "easeOut" } },
}

const STATUS_BADGE: Record<SettledJobStatus, BadgeVariant> = {
  done: "secondary",
  cancelled: "outline",
  failed: "destructive",
}

function HistoryRow({ record }: { record: JobRecord }) {
  const { t } = useTranslation("job")
  const now = useNow()
  const relative = relativeTime(record.created_at, now)

  const onReproduce = () => {
    applyJobParams(record)
    toast.success(t("reproduced"))
  }

  return (
    <motion.li variants={row}>
      <button
        type="button"
        onClick={onReproduce}
        title={t("historyRowHint")}
        className="flex w-full items-center gap-3 rounded-lg border p-2 text-left transition-colors hover:bg-accent/50"
      >
        {record.output_url ? (
          <img
            src={record.output_url}
            alt=""
            loading="lazy"
            className="size-12 shrink-0 rounded-md border bg-muted object-cover"
          />
        ) : (
          <span className="flex size-12 shrink-0 items-center justify-center rounded-md border bg-muted text-muted-foreground">
            <ImageOff className="size-4" aria-hidden="true" />
          </span>
        )}

        <span className="flex min-w-0 flex-1 flex-col gap-0.5">
          <span className="truncate text-sm" title={record.prompt}>
            {record.prompt.length > 0 ? record.prompt : "—"}
          </span>
          <span className="truncate font-mono text-xs text-muted-foreground">
            {t("historyParams", {
              seed: record.seed,
              steps: record.steps,
              width: record.width,
              height: record.height,
            })}
          </span>
        </span>

        <span className="flex shrink-0 flex-col items-end gap-1">
          <span className="text-xs text-muted-foreground">
            {relative === null
              ? "—"
              : t(`timeRelative.${relative.key}`, { count: relative.count })}
          </span>
          <Badge
            variant={STATUS_BADGE[record.status]}
            className={
              record.status === "done"
                ? "border-transparent bg-emerald-500/15 text-emerald-600 dark:text-emerald-400"
                : undefined
            }
          >
            {t(`statuses.${record.status}`)}
          </Badge>
        </span>
      </button>
    </motion.li>
  )
}

export function HistoryList() {
  const { t } = useTranslation(["job", "common"])
  const query = useHistory()
  const records = query.data?.history ?? []

  return (
    <Card aria-label={t("job:historyTitle")}>
      <CardHeader>
        <CardTitle className="text-sm font-medium text-muted-foreground">
          {t("job:historyTitle")}
        </CardTitle>
      </CardHeader>
      <CardContent className="flex flex-col gap-3">
        {query.isPending && (
          <p className="text-sm text-muted-foreground">{t("common:loading")}</p>
        )}

        {query.isError && (
          <div className="flex flex-wrap items-center justify-between gap-2">
            <p className="flex min-w-0 items-center gap-1.5 text-sm text-destructive">
              <TriangleAlert className="size-4 shrink-0" />
              {t("job:historyLoadFailed", { message: query.error.message })}
            </p>
            <Button
              size="sm"
              variant="outline"
              onClick={() => void query.refetch()}
            >
              <RefreshCw />
              {t("common:retry")}
            </Button>
          </div>
        )}

        {query.isSuccess && records.length === 0 && (
          <div className="flex flex-col items-center gap-2 rounded-lg border border-dashed py-8 text-center">
            <History className="size-6 text-muted-foreground" aria-hidden="true" />
            <p className="text-sm font-medium">{t("job:historyEmpty")}</p>
            <p className="max-w-xs text-sm text-muted-foreground">
              {t("job:historyEmptyHint")}
            </p>
          </div>
        )}

        {records.length > 0 && (
          <motion.ul
            variants={rows}
            initial="hidden"
            animate="show"
            className="flex max-h-96 flex-col gap-2 overflow-y-auto"
          >
            {records.map((record) => (
              <HistoryRow key={record.job_id} record={record} />
            ))}
          </motion.ul>
        )}
      </CardContent>
    </Card>
  )
}
