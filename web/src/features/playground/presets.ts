/**
 * Size presets and one-click quick presets for the playground form.
 *
 * Everything here is pure data + pure computation: the *active* quick preset
 * is derived from the current form values on every render (never stored), so
 * hand-edited fields simply stop highlighting the preset they came from.
 */

/** Named size presets offered in the size Select ("Tuỳ chọn" = custom). */
export const SIZE_PRESETS = [
  { id: "tall", width: 832, height: 1216 },
  { id: "wide", width: 1216, height: 832 },
  { id: "square", width: 1024, height: 1024 },
  { id: "small", width: 768, height: 768 },
  { id: "custom", width: null, height: null },
] as const

export type SizePresetId = (typeof SIZE_PRESETS)[number]["id"]

export function isSizePresetId(value: unknown): value is SizePresetId {
  return SIZE_PRESETS.some((preset) => preset.id === value)
}

/** True when {width, height} exactly matches a named (non-custom) preset. */
export function matchingSizePresetId(
  width: number,
  height: number,
): SizePresetId {
  const match = SIZE_PRESETS.find(
    (preset) => preset.width === width && preset.height === height,
  )
  return match?.id ?? "custom"
}

/**
 * Quick presets combining steps + size (labels live in i18n under
 * `playground:quickPreset.<id>`; the numbers are appended by the component).
 * Timings per docs: ~1.4–1.5 s/step at 832×1216 → 40 steps ≈ 57–60 s.
 */
export interface QuickPreset {
  id: "fast" | "standard" | "landscape" | "square" | "quality"
  steps: number
  width: number
  height: number
}

export const QUICK_PRESETS: readonly QuickPreset[] = [
  { id: "fast", steps: 8, width: 768, height: 768 },
  { id: "standard", steps: 40, width: 832, height: 1216 },
  { id: "landscape", steps: 40, width: 1216, height: 832 },
  { id: "square", steps: 40, width: 1024, height: 1024 },
  { id: "quality", steps: 60, width: 832, height: 1216 },
]

/** The quick preset currently matching {steps, width, height}, or null. */
export function activeQuickPreset(
  values: { steps: number; width: number; height: number },
): QuickPreset | null {
  return (
    QUICK_PRESETS.find(
      (preset) =>
        preset.steps === values.steps &&
        preset.width === values.width &&
        preset.height === values.height,
    ) ?? null
  )
}
