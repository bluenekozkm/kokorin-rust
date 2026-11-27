import { AnimatePresence } from "motion/react"
import { motion, type Variants } from "motion/react"
import { RefreshCw, TriangleAlert } from "lucide-react"
import { useTranslation } from "react-i18next"

import { useConfig, useHistory, useJob } from "@/api/hooks"
import { isJobActive, type KokorinConfig } from "@/api/types"
import { Badge } from "@/components/ui/badge"
import { Button } from "@/components/ui/button"
import {
  Card,
  CardContent,
  CardHeader,
  CardTitle,
} from "@/components/ui/card"
import { HistoryList } from "@/features/job/HistoryList"
import { ProgressCard } from "@/features/job/ProgressCard"
import { ResultCard } from "@/features/job/ResultCard"
import { useSettleJob } from "@/features/job/use-settle-job"
import { PlaygroundForm } from "@/features/playground/playground-form"

/** One label/value cell of the config summary grid. */
function SummaryItem(props: {
  label: string
  value: string
  mono?: boolean
  wide?: boolean
}) {
  return (
    <div className="flex min-w-0 flex-col gap-0.5">
      <dt className="text-xs text-muted-foreground">{props.label}</dt>
      <dd
        className={
          "truncate text-sm font-medium" +
          (props.mono ? " font-mono text-xs leading-5" : "") +
          (props.wide ? " sm:col-span-2" : "")
        }
        title={props.value}
      >
        {props.value}
      </dd>
    </div>
  )
}

function ConfigSummary({ config }: { config: KokorinConfig }) {
  const { t } = useTranslation(["playground", "common"])
  const [height, width] = config.default_resolution
  const modelSummary = [
    config.models.dit.name,
    config.models.text_encoder.lm,
    config.models.vae,
  ].join(" · ")

  return (
    <dl className="grid grid-cols-2 gap-x-6 gap-y-3 sm:grid-cols-3 lg:grid-cols-4">
      <SummaryItem label={t("playground:backend")} value={config.backend} mono />
      <SummaryItem label={t("playground:decode")} value={config.decode} mono />
      <SummaryItem
        label={t("playground:resolution")}
        value={`${width}×${height}`}
        mono
      />
      <SummaryItem
        label={t("playground:steps")}
        value={String(config.default_steps)}
      />
      <SummaryItem
        label={t("playground:previewCadence")}
        value={
          config.preview_every === 0
            ? `${config.preview_every} (${t("common:off")})`
            : String(config.preview_every)
        }
      />
      <SummaryItem
        label={t("playground:kvCache")}
        value={config.use_kv_cache ? t("common:on") : t("common:off")}
      />
      <SummaryItem
        label={t("playground:loras")}
        value={String(config.lora_count)}
      />
      <SummaryItem
        label={t("playground:models")}
        value={modelSummary}
        mono
        wide
      />
    </dl>
  )
}

/** Right-column entry stagger — mirrors the left column's rhythm. */
const stack: Variants = {
  hidden: {},
  show: { transition: { staggerChildren: 0.05 } },
}

const section: Variants = {
  hidden: { opacity: 0, y: 8 },
  show: { opacity: 1, y: 0, transition: { duration: 0.25, ease: "easeOut" } },
}

/**
 * Playground: the server status strip on top, then a responsive two-column
 * layout — the generation form on the left; progress, result and history
 * cards on the right.
 */
export function PlaygroundView() {
  const { t } = useTranslation(["common", "playground"])
  const configQuery = useConfig()
  const jobQuery = useJob()
  const historyQuery = useHistory()
  useSettleJob()

  const config = configQuery.data
  const job = jobQuery.data
  const busy = job !== undefined && isJobActive(job.status)

  // The settled history record for the current job — the source for the
  // terminal duration and the ResultCard meta/reproduce data.
  const record =
    job !== undefined && job.job_id !== ""
      ? (historyQuery.data?.history.find((entry) => entry.job_id === job.job_id) ??
        null)
      : null

  return (
    <section className="flex flex-col gap-4" aria-label={t("playground:title")}>
      <Card>
        <CardHeader>
          <div className="flex flex-wrap items-center justify-between gap-2">
            <CardTitle className="text-sm font-medium text-muted-foreground">
              {t("playground:statusTitle")}
            </CardTitle>
            <div className="flex items-center gap-2">
              {busy && (
                <Badge className="gap-1.5">
                  <span
                    className="size-1.5 animate-pulse rounded-full bg-amber-400"
                    aria-hidden="true"
                  />
                  {t("common:busy")}
                </Badge>
              )}
              {configQuery.isPending ? (
                <Badge variant="outline">{t("common:connecting")}</Badge>
              ) : configQuery.isError ? (
                <Badge variant="destructive">{t("common:offline")}</Badge>
              ) : (
                <Badge variant="secondary" className="gap-1.5">
                  <span
                    className="size-1.5 rounded-full bg-emerald-500"
                    aria-hidden="true"
                  />
                  {t("common:connected")}
                </Badge>
              )}
            </div>
          </div>
        </CardHeader>
        <CardContent className="flex flex-col gap-4">
          {configQuery.isError && (
            <div className="flex flex-wrap items-center justify-between gap-2">
              <p className="flex items-center gap-1.5 text-sm text-destructive">
                <TriangleAlert className="size-4 shrink-0" />
                {configQuery.error.message}
              </p>
              <Button
                size="sm"
                variant="outline"
                onClick={() => void configQuery.refetch()}
              >
                <RefreshCw />
                {t("common:retry")}
              </Button>
            </div>
          )}
          {config && <ConfigSummary config={config} />}
        </CardContent>
      </Card>

      <div className="grid items-start gap-4 lg:grid-cols-5">
        <div className="lg:col-span-3">
          <PlaygroundForm />
        </div>
        <motion.div
          variants={stack}
          initial="hidden"
          animate="show"
          className="flex flex-col gap-4 lg:col-span-2"
        >
          <motion.section variants={section}>
            <ProgressCard
              job={job}
              record={record}
              loadError={jobQuery.isError ? jobQuery.error.message : null}
            />
          </motion.section>

          <AnimatePresence>
            {job !== undefined && job.status === "done" && (
              <motion.section variants={section}>
                <ResultCard job={job} record={record} />
              </motion.section>
            )}
          </AnimatePresence>

          <motion.section variants={section}>
            <HistoryList />
          </motion.section>
        </motion.div>
      </div>
    </section>
  )
}
