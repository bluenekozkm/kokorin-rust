import { useCallback, useEffect, useMemo, useRef, useState } from "react"
import { AnimatePresence, motion } from "motion/react"
import { ChevronLeft, ChevronRight, ImagePlus, Images, X } from "lucide-react"
import { useTranslation } from "react-i18next"
import { toast } from "sonner"

import { MAX_REFS } from "@/api/types"
import { Badge } from "@/components/ui/badge"
import { Button } from "@/components/ui/button"
import { cn } from "@/lib/utils"
import { summarizeNames } from "./format"
import { useGenerateForm, type RefImage } from "./use-generate-form"
import { ACCEPTED_REF_TYPES, type FieldIssue } from "./validation"

interface RefUploaderProps {
  /** Live `refs` validation issue (tooMany), rendered inline. */
  issue?: FieldIssue
}

function isAcceptedImage(file: File): boolean {
  return ACCEPTED_REF_TYPES.has(file.type)
}

/** Collects image files from a paste event (files list + items fallback). */
function filesFromClipboard(data: DataTransfer): File[] {
  const files = Array.from(data.files)
  if (files.length > 0) return files
  return Array.from(data.items)
    .filter((item) => item.kind === "file")
    .map((item) => item.getAsFile())
    .filter((file): file is File => file !== null)
}

/**
 * Reference-image intake: drop zone + file picker + page-wide paste (this
 * component only mounts while the Playground tab is active, which scopes the
 * paste listener). Thumbs render in upload order — the order is meaningful
 * to the model — with move/remove controls and layout animations.
 */
export function RefUploader({ issue }: RefUploaderProps) {
  const { t } = useTranslation("playground")
  const refs = useGenerateForm((state) => state.refs)
  const addFiles = useGenerateForm((state) => state.addFiles)
  const removeRef = useGenerateForm((state) => state.removeRef)
  const moveRef = useGenerateForm((state) => state.moveRef)
  const clearRefs = useGenerateForm((state) => state.clearRefs)

  const [dragOver, setDragOver] = useState(false)
  const [notice, setNotice] = useState<string | null>(null)
  const pickerRef = useRef<HTMLInputElement>(null)

  const remaining = MAX_REFS - refs.length

  const intake = useCallback(
    (incoming: readonly File[]) => {
      if (incoming.length === 0) return
      const rejectedByType = incoming.filter((file) => !isAcceptedImage(file))
      const result = addFiles(incoming)

      if (rejectedByType.length > 0) {
        const message = t("refsTypeRejected", {
          names: summarizeNames(rejectedByType),
        })
        setNotice(message)
        toast.error(message)
      } else if (result.overflow > 0) {
        // The overflow files are the tail of the accepted-type list.
        const overflowNames = incoming
          .filter(isAcceptedImage)
          .slice(-result.overflow)
        const message = t("refsFull", {
          max: MAX_REFS,
          rejected: summarizeNames(overflowNames),
        })
        setNotice(message)
        toast.error(message)
      } else {
        setNotice(null)
      }
    },
    [addFiles, t],
  )

  // Page-wide paste — only meaningful while this (playground) view is mounted.
  useEffect(() => {
    const onPaste = (event: ClipboardEvent) => {
      const data = event.clipboardData
      if (data === null) return
      const files = filesFromClipboard(data)
      if (files.length > 0) {
        event.preventDefault()
        intake(files)
      }
    }
    window.addEventListener("paste", onPaste)
    return () => window.removeEventListener("paste", onPaste)
  }, [intake])

  return (
    <div className="flex flex-col gap-2" data-field="refs">
      <div className="flex flex-wrap items-center justify-between gap-2">
        <label className="flex items-center gap-2 text-sm font-medium">
          <Images className="size-4 text-muted-foreground" aria-hidden="true" />
          {t("refsTitle")}
        </label>
        <div className="flex items-center gap-2">
          <Badge variant="outline" className="font-mono text-xs">
            {t("refsCount", { count: refs.length, max: MAX_REFS })}
          </Badge>
          {refs.length > 0 && (
            <Button
              type="button"
              variant="ghost"
              size="xs"
              onClick={() => {
                clearRefs()
                setNotice(null)
              }}
            >
              <X />
              {t("refsClearAll")}
            </Button>
          )}
        </div>
      </div>

      <div
        role="button"
        tabIndex={0}
        aria-label={t("refsDropHint")}
        onClick={() => pickerRef.current?.click()}
        onKeyDown={(event) => {
          if (event.key === "Enter" || event.key === " ") {
            event.preventDefault()
            pickerRef.current?.click()
          }
        }}
        onDragOver={(event) => {
          event.preventDefault()
          setDragOver(true)
        }}
        onDragLeave={() => setDragOver(false)}
        onDrop={(event) => {
          event.preventDefault()
          setDragOver(false)
          intake(Array.from(event.dataTransfer.files))
        }}
        className={cn(
          "flex min-h-20 cursor-pointer flex-col items-center justify-center gap-1.5 rounded-lg border border-dashed p-4 text-center transition-colors outline-none focus-visible:border-ring focus-visible:ring-[3px] focus-visible:ring-ring/50",
          dragOver
            ? "border-primary bg-primary/5"
            : "border-border hover:border-primary/50 hover:bg-muted/40",
        )}
      >
        <ImagePlus className="size-5 text-muted-foreground" aria-hidden="true" />
        <p className="text-sm text-muted-foreground">{t("refsDropHint")}</p>
        {remaining === 0 && (
          <p className="text-xs text-muted-foreground">
            {t("refsCount", { count: refs.length, max: MAX_REFS })}
          </p>
        )}
      </div>
      <input
        ref={pickerRef}
        type="file"
        accept="image/png,image/jpeg,image/webp"
        multiple
        className="hidden"
        onChange={(event) => {
          intake(Array.from(event.target.files ?? []))
          event.target.value = ""
        }}
      />

      <p className="text-xs leading-relaxed text-muted-foreground">
        {t("refsHint", { max: MAX_REFS })}
      </p>

      <div aria-live="polite">
        {notice !== null ? (
          <p className="text-xs font-medium text-destructive">{notice}</p>
        ) : issue !== undefined ? (
          <p className="text-xs font-medium text-destructive" role="alert">
            {t("err.refsTooMany", issue.params ?? {})}
          </p>
        ) : null}
      </div>

      {refs.length > 0 && (
        <ul className="flex flex-wrap gap-3">
          <AnimatePresence initial={false}>
            {refs.map((ref, index) => (
              <ThumbItem
                key={ref.id}
                ref_={ref}
                index={index}
                total={refs.length}
                onRemove={() => removeRef(index)}
                onMoveLeft={() => moveRef(index, -1)}
                onMoveRight={() => moveRef(index, 1)}
              />
            ))}
          </AnimatePresence>
        </ul>
      )}
    </div>
  )
}

interface ThumbItemProps {
  ref_: RefImage
  index: number
  total: number
  onRemove: () => void
  onMoveLeft: () => void
  onMoveRight: () => void
}

function ThumbItem({
  ref_,
  index,
  total,
  onRemove,
  onMoveLeft,
  onMoveRight,
}: ThumbItemProps) {
  const { t } = useTranslation("playground")
  const positionLabel = t("refsPosition", { index: index + 1 })
  // One object URL per mounted thumb, revoked when it unmounts (removal,
  // clear all, tab switch). The stable ref id keeps the URL stable on reorder.
  const url = useMemo(() => URL.createObjectURL(ref_.file), [ref_.file])
  useEffect(() => () => URL.revokeObjectURL(url), [url])

  return (
    <motion.li
      layout
      initial={{ opacity: 0, scale: 0.85 }}
      animate={{ opacity: 1, scale: 1 }}
      exit={{ opacity: 0, scale: 0.85 }}
      transition={{ duration: 0.18, ease: "easeOut" }}
      className="relative flex flex-col items-center gap-1"
    >
      <div className="relative">
        <img
          src={url}
          alt={positionLabel}
          title={ref_.file.name}
          className="size-20 rounded-md border object-cover"
        />
        <Button
          type="button"
          variant="destructive"
          size="icon-xs"
          className="absolute -top-1.5 -right-1.5 shadow-sm"
          aria-label={t("refsRemove", { name: ref_.file.name })}
          onClick={onRemove}
        >
          <X />
        </Button>
        <span className="absolute bottom-0 left-0 rounded-tr-md rounded-bl-md bg-background/80 px-1 font-mono text-[10px] text-foreground">
          {index + 1}
        </span>
      </div>
      <div className="flex items-center gap-0.5">
        <Button
          type="button"
          variant="ghost"
          size="icon-xs"
          disabled={index === 0}
          aria-label={t("refsMoveLeft", { name: ref_.file.name })}
          onClick={onMoveLeft}
        >
          <ChevronLeft />
        </Button>
        <Button
          type="button"
          variant="ghost"
          size="icon-xs"
          disabled={index === total - 1}
          aria-label={t("refsMoveRight", { name: ref_.file.name })}
          onClick={onMoveRight}
        >
          <ChevronRight />
        </Button>
      </div>
    </motion.li>
  )
}
