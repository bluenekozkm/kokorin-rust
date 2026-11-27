/**
 * Playground form store.
 *
 * Persistence contract: the whole form lives under the single localStorage key
 * `kokorin.form` (zustand persist envelope `{state, version}`) so users keep
 * their last working setup across reloads. Reference images are File objects
 * (blob-backed) — they canNOT survive a reload and are deliberately excluded,
 * as is `lastSeed` (a per-run server answer, not a form value). A `merge`
 * sanitizer rejects corrupted persisted fields instead of trusting them.
 */

import { useMemo } from "react"
import { create } from "zustand"
import { useShallow } from "zustand/react/shallow"
import { createJSONStorage, persist } from "zustand/middleware"

import { DEFAULT_CFG, type GenerateRequest } from "@/api/types"
import {
  matchingSizePresetId,
  SIZE_PRESETS,
  type QuickPreset,
  type SizePresetId,
  isSizePresetId,
} from "./presets"
import {
  acceptRefFiles,
  validateGenerateForm,
  type FieldIssues,
  type GenerateFormValues,
  type RefIntakeResult,
} from "./validation"

export const FORM_STORAGE_KEY = "kokorin.form"
const FORM_PERSIST_VERSION = 1

/**
 * A reference image as the UI sees it: the File plus a stable per-session id
 * (React keys, object URLs). The id never leaves the browser — the server
 * only receives the file bytes in strip order.
 */
export interface RefImage {
  id: string
  file: File
}

function newRefId(): string {
  if (typeof crypto !== "undefined" && typeof crypto.randomUUID === "function") {
    return crypto.randomUUID()
  }
  return `ref-${Date.now().toString(36)}-${Math.random().toString(36).slice(2)}`
}

/** The persisted slice of the form state. */
export interface GenerateFormPersisted {
  prompt: string
  sizePreset: SizePresetId
  width: number
  height: number
  steps: number
  seedRandom: boolean
  seed: number
  /** null = follow the server config's preview_every (omit on the wire). */
  previewEvery: number | null
  cfg: number
  negativePrompt: string
}

export interface GenerateFormState extends GenerateFormPersisted {
  /** Blob-backed, memory only — never persisted. */
  refs: RefImage[]
  /** Actual seed of the last accepted job (202 body) — never persisted. */
  lastSeed: number | null
  /** Advanced panel visibility — session-only UI state, never persisted. */
  advancedOpen: boolean

  setPrompt: (prompt: string) => void
  setSizePreset: (preset: SizePresetId) => void
  setWidth: (width: number) => void
  setHeight: (height: number) => void
  setSteps: (steps: number) => void
  setSeedRandom: (random: boolean) => void
  setSeed: (seed: number) => void
  setPreviewEvery: (previewEvery: number | null) => void
  setCfg: (cfg: number) => void
  setNegativePrompt: (negativePrompt: string) => void
  /** Applies a quick preset (steps + size in one click). */
  applyQuickPreset: (preset: QuickPreset) => void

  /** Intakes files through the shared policy; returns what was rejected. */
  addFiles: (files: readonly File[]) => RefIntakeResult
  removeRef: (index: number) => void
  /** Swaps the ref at `index` with its neighbor (-1 = left, +1 = right). */
  moveRef: (index: number, direction: -1 | 1) => void
  clearRefs: () => void
  setLastSeed: (seed: number | null) => void
  setAdvancedOpen: (open: boolean) => void
}

export const DEFAULT_FORM_VALUES: GenerateFormPersisted = {
  prompt: "",
  sizePreset: "tall",
  width: 832,
  height: 1216,
  steps: 40,
  seedRandom: true,
  seed: 0,
  previewEvery: null,
  cfg: DEFAULT_CFG,
  negativePrompt: "",
}

function isFiniteNumber(value: unknown): value is number {
  return typeof value === "number" && Number.isFinite(value)
}

/**
 * Rehydrate guard: corrupted localStorage must degrade to defaults per field,
 * never poison the form (a string width would break every render otherwise).
 */
function mergePersisted(
  persisted: unknown,
  current: GenerateFormState,
): GenerateFormState {
  if (typeof persisted !== "object" || persisted === null) return current
  const p = persisted as Partial<GenerateFormPersisted>
  const d = DEFAULT_FORM_VALUES

  return {
    ...current,
    prompt: typeof p.prompt === "string" ? p.prompt : d.prompt,
    sizePreset: isSizePresetId(p.sizePreset) ? p.sizePreset : d.sizePreset,
    width: isFiniteNumber(p.width) ? p.width : d.width,
    height: isFiniteNumber(p.height) ? p.height : d.height,
    steps: isFiniteNumber(p.steps) ? p.steps : d.steps,
    seedRandom: typeof p.seedRandom === "boolean" ? p.seedRandom : d.seedRandom,
    seed: isFiniteNumber(p.seed) ? p.seed : d.seed,
    previewEvery:
      p.previewEvery === null || isFiniteNumber(p.previewEvery)
        ? p.previewEvery
        : d.previewEvery,
    // CFG is valid in [1.0, 8.0] (with 1.0 being the unguided default).
    cfg: isFiniteNumber(p.cfg) ? Math.min(Math.max(p.cfg, 1.0), 8.0) : d.cfg,
    negativePrompt:
      typeof p.negativePrompt === "string" ? p.negativePrompt : d.negativePrompt,
    // refs and lastSeed always start fresh.
    refs: [],
    lastSeed: null,
  }
}

export const useGenerateForm = create<GenerateFormState>()(
  persist(
    (set, get) => ({
      ...DEFAULT_FORM_VALUES,
      refs: [],
      lastSeed: null,
      advancedOpen: false,

      setPrompt: (prompt) => set({ prompt }),
      setSizePreset: (sizePreset) => {
        // Named presets move both axes; "custom" keeps the current ones.
        const found = SIZE_PRESETS.find((preset) => preset.id === sizePreset)
        if (found !== undefined && found.width !== null && found.height !== null) {
          set({ sizePreset, width: found.width, height: found.height })
        } else {
          set({ sizePreset })
        }
      },
      setWidth: (width) =>
        set({ width, sizePreset: matchingSizePresetId(width, get().height) }),
      setHeight: (height) =>
        set({ height, sizePreset: matchingSizePresetId(get().width, height) }),
      setSteps: (steps) => set({ steps }),
      setSeedRandom: (seedRandom) => set({ seedRandom }),
      setSeed: (seed) => set({ seed }),
      setPreviewEvery: (previewEvery) => set({ previewEvery }),
      setCfg: (cfg) => set({ cfg }),
      setNegativePrompt: (negativePrompt) => set({ negativePrompt }),
      applyQuickPreset: (preset) =>
        set({
          steps: preset.steps,
          width: preset.width,
          height: preset.height,
          sizePreset: matchingSizePresetId(preset.width, preset.height),
        }),

      addFiles: (files) => {
        const result = acceptRefFiles(
          get().refs.map((ref) => ref.file),
          files,
        )
        if (result.accepted.length > 0) {
          const added: RefImage[] = result.accepted.map((file) => ({
            id: newRefId(),
            file,
          }))
          set({ refs: [...get().refs, ...added] })
        }
        return result
      },
      removeRef: (index) => {
        const refs = get().refs.filter((_, i) => i !== index)
        set({ refs })
      },
      moveRef: (index, direction) => {
        const target = index + direction
        const refs = [...get().refs]
        if (target < 0 || target >= refs.length) return
        const [moved] = refs.splice(index, 1)
        refs.splice(target, 0, moved)
        set({ refs })
      },
      clearRefs: () => set({ refs: [] }),
      setLastSeed: (lastSeed) => set({ lastSeed }),
      setAdvancedOpen: (advancedOpen) => set({ advancedOpen }),
    }),
    {
      name: FORM_STORAGE_KEY,
      version: FORM_PERSIST_VERSION,
      storage: createJSONStorage(() => localStorage),
      partialize: (state): GenerateFormPersisted => ({
        prompt: state.prompt,
        sizePreset: state.sizePreset,
        width: state.width,
        height: state.height,
        steps: state.steps,
        seedRandom: state.seedRandom,
        seed: state.seed,
        previewEvery: state.previewEvery,
        cfg: state.cfg,
        negativePrompt: state.negativePrompt,
      }),
      merge: mergePersisted,
    },
  ),
)

/**
 * Builds the exact GenerateRequest the form will POST from the submittable
 * value subset. Rules encoded here:
 * - seed omitted entirely when random-per-run is on;
 * - negative_prompt omitted when empty (server default None), in both modes;
 *   CFG > 1.0 requires one (validated before submit);
 * - true_cfg_scale sent as configured — guided sampling works with and
 *   without references;
 * - preview_every omitted when following the config default (null);
 * - `refs` stays EMPTY on the wire — files travel as multipart parts.
 */
export function buildRequest(values: GenerateFormValues): GenerateRequest {
  const negative = values.negativePrompt.trim()

  return {
    prompt: values.prompt,
    ...(negative.length > 0 ? { negative_prompt: negative } : {}),
    height: values.height,
    width: values.width,
    steps: values.steps,
    ...(values.seedRandom ? {} : { seed: values.seed }),
    true_cfg_scale: values.cfg,
    ...(values.previewEvery === null ? {} : { preview_every: values.previewEvery }),
    refs: [],
  }
}

/**
 * The submittable values as one shallow-stable object (useShallow keeps the
 * identity fixed across renders so downstream useMemo/useEffect deps hold).
 */
export function useFormValues(): GenerateFormValues {
  return useGenerateForm(
    useShallow((state) => ({
      prompt: state.prompt,
      width: state.width,
      height: state.height,
      steps: state.steps,
      seedRandom: state.seedRandom,
      seed: state.seed,
      previewEvery: state.previewEvery,
      cfg: state.cfg,
      negativePrompt: state.negativePrompt,
    })),
  )
}

/**
 * Live validation against the server rules — one evaluation per value change,
 * shared by every field (inline messages) and the generate bar (submit gate).
 */
export function useFormIssues(): FieldIssues {
  const values = useFormValues()
  const refCount = useGenerateForm((state) => state.refs.length)
  return useMemo(
    () => validateGenerateForm(values, refCount),
    [values, refCount],
  )
}
