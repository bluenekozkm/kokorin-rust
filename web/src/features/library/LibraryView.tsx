/**
 * Library tab — every completed output still on disk, newest first.
 *
 * Layout: a header row (count caption, download-all zip anchor, manual
 * refresh), a responsive card grid with a staggered entry animation, then
 * client-side paging: the first PAGE_SIZE entries render and a "show more"
 * button reveals the next PAGE_SIZE from the already-fetched array (no
 * router, plain counter state). Clicking a card opens the Lightbox; ←/→
 * navigation there spans the whole fetched library, revealed or not.
 *
 * The server may 404 a listed image if its file was cleaned from disk, so
 * every thumbnail carries a broken-image fallback.
 */
import { useState, type ReactNode } from "react"
import { motion, type Variants } from "motion/react"
import {
  Download,
  ImageOff,
  Images,
  RefreshCw,
  TriangleAlert,
} from "lucide-react"
import { useTranslation } from "react-i18next"

import { libraryZipUrl, useLibrary } from "@/api/hooks"
import type { LibraryEntry } from "@/api/types"
import { Badge } from "@/components/ui/badge"
import { Button } from "@/components/ui/button"
import {
  Tooltip,
  TooltipContent,
  TooltipTrigger,
} from "@/components/ui/tooltip"
import { relativeTime } from "@/features/job/relative-time"
import { useNow } from "@/features/job/use-now"
import { Lightbox } from "./Lightbox"

/** Entries revealed per "show more" step. */
const PAGE_SIZE = 24

const grid: Variants = {
  hidden: {},
  show: { transition: { staggerChildren: 0.04 } },
}

const card: Variants = {
  hidden: { opacity: 0, y: 6 },
  show: { opacity: 1, y: 0, transition: { duration: 0.2, ease: "easeOut" } },
}

function LibraryCard({
  entry,
  onOpen,
}: {
  entry: LibraryEntry
  onOpen: () => void
}) {
  const { t } = useTranslation(["library", "job"])
  const now = useNow()
  const [broken, setBroken] = useState(false)

  const relative = relativeTime(entry.created_at, now)
  const params = [
    t("library:seedValue", { seed: entry.seed }),
    `${entry.width}×${entry.height}`,
    relative === null
      ? "—"
      : t(`job:timeRelative.${relative.key}`, { count: relative.count }),
  ].join(" · ")

  return (
    <motion.li variants={card}>
      <button
        type="button"
        onClick={onOpen}
        title={t("library:openViewer")}
        className="group flex h-full w-full flex-col overflow-hidden rounded-xl border bg-card text-left shadow-sm transition-all hover:-translate-y-0.5 hover:shadow-md focus-visible:border-ring focus-visible:ring-[3px] focus-visible:ring-ring/50 focus-visible:outline-hidden motion-reduce:transition-none motion-reduce:hover:translate-y-0"
      >
        <span className="relative block overflow-hidden bg-muted">
          {broken ? (
            <span className="flex aspect-[4/3] w-full flex-col items-center justify-center gap-1.5 text-muted-foreground">
              <ImageOff className="size-6" aria-hidden="true" />
              <span className="px-3 text-center text-xs">
                {t("library:imageMissing")}
              </span>
            </span>
          ) : (
            <>
              <img
                src={entry.url}
                alt={entry.prompt}
                width={entry.width}
                height={entry.height}
                loading="lazy"
                onError={() => setBroken(true)}
                className="h-auto w-full transition-transform duration-300 group-hover:scale-[1.03] motion-reduce:transition-none motion-reduce:group-hover:scale-100"
              />
              <span
                aria-hidden="true"
                className="pointer-events-none absolute inset-0 bg-gradient-to-t from-black/55 via-transparent to-transparent opacity-0 transition-opacity group-hover:opacity-100"
              />
            </>
          )}
        </span>
        <span className="flex flex-1 flex-col gap-1 p-3">
          <span className="line-clamp-2 text-sm" title={entry.prompt}>
            {entry.prompt.length > 0 ? entry.prompt : "—"}
          </span>
          <span className="font-mono text-xs text-muted-foreground">
            {params}
          </span>
        </span>
      </button>
    </motion.li>
  )
}

/** Placeholder grid shown while the first fetch is in flight. */
function SkeletonGrid() {
  return (
    <ul
      aria-hidden="true"
      className="grid grid-cols-2 gap-3 sm:gap-4 md:grid-cols-3 xl:grid-cols-4"
    >
      {Array.from({ length: 8 }, (_value, index) => (
        <li key={index}>
          <div className="flex flex-col overflow-hidden rounded-xl border">
            <div className="aspect-[4/3] w-full animate-pulse bg-muted" />
            <div className="flex flex-col gap-2 p-3">
              <div className="h-3.5 w-4/5 animate-pulse rounded bg-muted" />
              <div className="h-3 w-2/5 animate-pulse rounded bg-muted" />
            </div>
          </div>
        </li>
      ))}
    </ul>
  )
}

export function LibraryView() {
  const { t } = useTranslation(["library", "job", "common"])
  const query = useLibrary()
  const entries = query.data?.library ?? []

  // Client-side paging over the fetched array — no router involvement.
  const [visibleCount, setVisibleCount] = useState(PAGE_SIZE)
  const [lightboxIndex, setLightboxIndex] = useState<number | null>(null)

  const visible = entries.slice(0, visibleCount)
  const remaining = entries.length - visible.length
  const downloadLabel: ReactNode = (
    <>
      <Download />
      {t("library:downloadAll")}
    </>
  )

  return (
    <section className="flex flex-col gap-4" aria-label={t("library:title")}>
      <div className="flex flex-wrap items-center justify-between gap-2">
        <div className="flex items-center gap-2">
          <h2 className="text-lg font-semibold tracking-tight">
            {t("library:title")}
          </h2>
          {query.isSuccess && (
            <Badge variant="secondary">
              {t("library:items", { count: entries.length })}
            </Badge>
          )}
        </div>
        <div className="flex items-center gap-1.5">
          {entries.length > 0 ? (
            <Tooltip>
              <TooltipTrigger asChild>
                <Button asChild size="sm" variant="outline">
                  <a href={libraryZipUrl()} download>
                    {downloadLabel}
                  </a>
                </Button>
              </TooltipTrigger>
              <TooltipContent>{t("library:downloadAllHint")}</TooltipContent>
            </Tooltip>
          ) : (
            <Button size="sm" variant="outline" disabled>
              {downloadLabel}
            </Button>
          )}
          <Button
            variant="ghost"
            size="icon-sm"
            aria-label={t("library:refresh")}
            title={t("library:refresh")}
            disabled={query.isFetching}
            onClick={() => void query.refetch()}
          >
            <RefreshCw />
          </Button>
        </div>
      </div>

      {query.isPending && <SkeletonGrid />}

      {query.isError && (
        <div className="flex flex-wrap items-center justify-between gap-2 rounded-lg border border-destructive/40 bg-destructive/5 p-3">
          <p className="flex min-w-0 items-center gap-1.5 text-sm text-destructive">
            <TriangleAlert className="size-4 shrink-0" />
            {t("library:loadFailed", { message: query.error.message })}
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

      {query.isSuccess && entries.length === 0 && (
        <div className="flex flex-col items-center gap-2 rounded-lg border border-dashed py-16 text-center">
          <Images className="size-8 text-muted-foreground" aria-hidden="true" />
          <p className="text-sm font-medium">{t("library:empty")}</p>
          <p className="max-w-sm text-sm text-muted-foreground">
            {t("library:emptyHint")}
          </p>
        </div>
      )}

      {visible.length > 0 && (
        <motion.ul
          variants={grid}
          initial="hidden"
          animate="show"
          className="grid grid-cols-2 gap-3 sm:gap-4 md:grid-cols-3 xl:grid-cols-4"
        >
          {visible.map((entry, index) => (
            <LibraryCard
              key={entry.job_id}
              entry={entry}
              onOpen={() => setLightboxIndex(index)}
            />
          ))}
        </motion.ul>
      )}

      {remaining > 0 && (
        <div className="flex justify-center">
          <Button
            variant="outline"
            onClick={() => setVisibleCount((count) => count + PAGE_SIZE)}
          >
            {t("library:showMore", { count: remaining })}
          </Button>
        </div>
      )}

      <Lightbox
        entries={entries}
        index={lightboxIndex}
        onIndexChange={setLightboxIndex}
      />
    </section>
  )
}
