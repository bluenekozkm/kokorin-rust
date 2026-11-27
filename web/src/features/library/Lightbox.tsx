/**
 * Full-screen lightbox over the library grid, mounted on a Radix Dialog so
 * focus trap, Esc-to-close and body-scroll lock come for free.
 *
 * Keyboard: ←/→ move with wrap-around (galleries loop), Home/End jump to the
 * first/last entry, Esc closes (Radix default). Navigation calls back up to
 * the owner (`onIndexChange`) — the lightbox itself is stateless about *which*
 * entry is open; it only tracks the last move direction so the image can slide
 * the way it was navigated. Adjacent images (index ± 1, wrapped) are
 * preloaded with plain `new Image()` for snappy prev/next.
 *
 * Close animation: while Radix plays the fade-out the owner already reports
 * `index = null`, so every handler that moves or closes the lightbox also
 * latches the current position into `shownIndex` — the dialog keeps
 * rendering that entry until the portal unmounts it.
 *
 * The vendored DialogFooter/DialogContent built-in close button renders
 * hardcoded English ("Close") — all controls here are rendered locally and
 * translated instead.
 */
import { useEffect, useState, type CSSProperties, type KeyboardEvent } from "react"
import { AnimatePresence, motion } from "motion/react"
import { ChevronLeft, ChevronRight, Copy, Download, ImageOff, X } from "lucide-react"
import { useTranslation } from "react-i18next"
import { toast } from "sonner"

import type { LibraryEntry } from "@/api/types"
import { Button } from "@/components/ui/button"
import {
  Dialog,
  DialogClose,
  DialogContent,
  DialogDescription,
  DialogTitle,
} from "@/components/ui/dialog"
import { relativeTime } from "@/features/job/relative-time"
import { useNow } from "@/features/job/use-now"

/** Slide distance (px) for the direction-aware prev/next transition. */
const SLIDE_PX = 40

/** Subtle checkerboard behind the contained image (alpha visibility aid). */
const checkerStyle: CSSProperties = {
  backgroundImage:
    "repeating-conic-gradient(rgba(255,255,255,0.05) 0% 25%, transparent 0% 50%)",
  backgroundSize: "16px 16px",
}

/**
 * One image inside the lightbox, keyed by URL so navigation remounts it and
 * re-runs the enter transition. Broken files (server may 404 cleaned images)
 * fall back to an inline notice; the state dies with the key on navigation.
 */
function LightboxImage({
  entry,
  direction,
}: {
  entry: LibraryEntry
  direction: number
}) {
  const { t } = useTranslation("library")
  const [broken, setBroken] = useState(false)

  if (broken) {
    return (
      <motion.div
        initial={{ opacity: 0 }}
        animate={{ opacity: 1 }}
        transition={{ duration: 0.2 }}
        className="absolute inset-0 flex flex-col items-center justify-center gap-2 text-muted-foreground"
      >
        <ImageOff className="size-10" aria-hidden="true" />
        <p className="text-sm">{t("imageMissing")}</p>
      </motion.div>
    )
  }

  return (
    <motion.img
      src={entry.url}
      alt={entry.prompt}
      onError={() => setBroken(true)}
      className="absolute inset-0 h-full w-full object-contain"
      initial={{ opacity: 0, x: direction * SLIDE_PX }}
      animate={{ opacity: 1, x: 0 }}
      exit={{ opacity: 0, x: direction * -SLIDE_PX }}
      transition={{ duration: 0.2, ease: "easeOut" }}
    />
  )
}

export function Lightbox({
  entries,
  index,
  onIndexChange,
}: {
  entries: readonly LibraryEntry[]
  /** Open entry position in `entries`, or null when closed. */
  index: number | null
  onIndexChange: (index: number | null) => void
}) {
  const { t } = useTranslation(["library", "job"])
  const now = useNow()
  // Last navigation step: +1 next, -1 prev — drives the slide direction.
  const [direction, setDirection] = useState(1)
  // Entry kept on screen while the Radix close animation plays.
  const [shownIndex, setShownIndex] = useState(index)

  const open = index !== null && entries.length > 0

  useEffect(() => {
    if (index === null || entries.length === 0) return
    for (const delta of [-1, 1]) {
      const neighbor = entries[(index + delta + entries.length) % entries.length]
      if (neighbor !== undefined) {
        const img = new Image()
        img.src = neighbor.url
      }
    }
  }, [index, entries])

  const count = entries.length
  // While open, `index` leads; while the Radix exit animation plays (index
  // already null) `shownIndex` keeps the last entry on screen.
  const activeIndex = index ?? shownIndex
  const entry =
    activeIndex !== null && count > 0
      ? (entries[activeIndex % count] ?? null)
      : null

  const goTo = (next: number, stepDirection: 1 | -1) => {
    setDirection(stepDirection)
    setShownIndex(next)
    onIndexChange(next)
  }

  const go = (step: number) => {
    if (index === null || count === 0) return
    goTo((index + step + count) % count, step > 0 ? 1 : -1)
  }

  const onKeyDown = (event: KeyboardEvent<HTMLDivElement>) => {
    switch (event.key) {
      case "ArrowLeft":
        event.preventDefault()
        go(-1)
        break
      case "ArrowRight":
        event.preventDefault()
        go(1)
        break
      case "Home":
        event.preventDefault()
        goTo(0, -1)
        break
      case "End":
        event.preventDefault()
        goTo(count - 1, 1)
        break
    }
  }

  const onCopyPrompt = () => {
    if (entry === null) return
    navigator.clipboard
      .writeText(entry.prompt)
      .then(() => {
        toast.success(t("library:copiedPrompt"))
      })
      .catch(() => {
        toast.error(t("library:copyFailed"))
      })
  }

  const relative = entry === null ? null : relativeTime(entry.created_at, now)
  const params = [
    entry === null ? null : t("library:seedValue", { seed: entry.seed }),
    entry === null ? null : `${entry.width}×${entry.height}`,
    relative === null
      ? "—"
      : t(`job:timeRelative.${relative.key}`, { count: relative.count }),
  ]
    .filter((part) => part !== null)
    .join(" · ")

  return (
    <Dialog
      open={open}
      onOpenChange={(next) => {
        if (!next) {
          // Latch the entry for the Radix exit animation before the owner
          // drops the index, and drop the latched slide direction so a
          // reopen enters forward instead of replaying the last move (the
          // owner only ever sets a non-null index to open).
          if (index !== null) {
            setShownIndex(index)
          }
          setDirection(1)
          onIndexChange(null)
        }
      }}
    >
      <DialogContent
        showCloseButton={false}
        onKeyDown={onKeyDown}
        className="grid h-dvh w-screen max-w-none grid-rows-[minmax(0,1fr)_auto] gap-4 overflow-y-auto rounded-none border-none bg-background/95 p-4 sm:max-w-none sm:p-6"
      >
        {entry !== null && (
          <>
            <DialogTitle className="sr-only">
              {entry.prompt.length > 0 ? entry.prompt : t("library:openViewer")}
            </DialogTitle>
            <DialogDescription className="sr-only">{params}</DialogDescription>

            <DialogClose asChild>
              <Button
                variant="ghost"
                size="icon-sm"
                aria-label={t("library:close")}
                title={t("library:close")}
                className="absolute top-3 right-3 z-10"
              >
                <X />
              </Button>
            </DialogClose>

            <div
              className="relative min-h-0 w-full overflow-hidden rounded-lg bg-muted"
              style={checkerStyle}
            >
              <AnimatePresence initial={false}>
                <LightboxImage key={entry.url} entry={entry} direction={direction} />
              </AnimatePresence>

              {count > 1 && (
                <>
                  <Button
                    variant="ghost"
                    size="icon"
                    onClick={() => go(-1)}
                    aria-label={t("library:prevImage")}
                    title={t("library:prevImage")}
                    className="absolute top-1/2 left-2 z-10 -translate-y-1/2 rounded-full bg-background/60 backdrop-blur"
                  >
                    <ChevronLeft />
                  </Button>
                  <Button
                    variant="ghost"
                    size="icon"
                    onClick={() => go(1)}
                    aria-label={t("library:nextImage")}
                    title={t("library:nextImage")}
                    className="absolute top-1/2 right-2 z-10 -translate-y-1/2 rounded-full bg-background/60 backdrop-blur"
                  >
                    <ChevronRight />
                  </Button>
                </>
              )}
            </div>

            {/* Manual footer — the vendored DialogFooter close button is
                hardcoded English, so controls are rendered locally. */}
            <div className="mx-auto flex w-full max-w-3xl flex-col gap-2">
              <p className="line-clamp-3 text-sm" title={entry.prompt}>
                {entry.prompt.length > 0 ? entry.prompt : "—"}
              </p>
              <p className="font-mono text-xs text-muted-foreground">{params}</p>
              <div className="mt-1 flex flex-wrap items-center gap-2">
                <Button size="sm" variant="outline" onClick={onCopyPrompt}>
                  <Copy />
                  {t("library:copyPrompt")}
                </Button>
                <Button asChild size="sm" variant="outline">
                  <a href={entry.url} download title={t("library:downloadImage")}>
                    <Download />
                    {t("library:downloadImage")}
                  </a>
                </Button>
                <p className="ml-auto font-mono text-xs text-muted-foreground">
                  {t("library:position", {
                    // Same wrap as the shown entry (`activeIndex % count`) —
                    // the label stays in range if the array shrinks under an
                    // open dialog (library refresh dropping deleted outputs).
                    index: ((activeIndex ?? 0) % count) + 1,
                    count,
                  })}
                </p>
              </div>
            </div>
          </>
        )}
      </DialogContent>
    </Dialog>
  )
}
