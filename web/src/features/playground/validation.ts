/**
 * Client-side mirror of the server's request validation
 * (crates/kokorin-server/src/models.rs `validate_generate_request`).
 *
 * The form store holds values that may be typed freely; this module is the
 * single source of truth for what is actually submittable. Field issues are
 * structured codes — the components translate them through i18n.
 */

import {
  MAX_PREVIEW_EVERY,
  MAX_PROMPT_CHARS,
  MAX_REFS,
  MAX_SEED,
  MAX_SIDE,
  MAX_STEPS,
  MIN_PREVIEW_EVERY,
  MIN_SIDE,
  MIN_STEPS,
  RESOLUTION_MULTIPLE,
} from "@/api/types"

/** The submittable subset of the form state (refs arrive as a count). */
export interface GenerateFormValues {
  prompt: string
  width: number
  height: number
  steps: number
  seedRandom: boolean
  seed: number
  previewEvery: number | null
  cfg: number
  negativePrompt: string
}

export type FieldName =
  | "prompt"
  | "refs"
  | "width"
  | "height"
  | "steps"
  | "seed"
  | "cfg"
  | "negative"
  | "previewEvery"

export type FieldIssueCode =
  | "required"
  | "tooLong"
  | "tooMany"
  | "integer"
  | "range"
  | "multiple"

export interface FieldIssue {
  field: FieldName
  code: FieldIssueCode
  /** Interpolation params for the i18n message (e.g. min/max bounds). */
  params?: Record<string, string | number>
}

export type FieldIssues = Partial<Record<FieldName, FieldIssue>>

/** Fixed lookup order for scroll-to-first-error. */
export const FIELD_ORDER: readonly FieldName[] = [
  "prompt",
  "refs",
  "width",
  "height",
  "steps",
  "seed",
  "cfg",
  "negative",
  "previewEvery",
]

export function firstIssueField(issues: FieldIssues): FieldName | null {
  return FIELD_ORDER.find((field) => issues[field] !== undefined) ?? null
}

/**
 * Fields rendered inside the collapsed-by-default Advanced panel. When the
 * first submit-blocking issue is one of these, the panel must open before the
 * scroll-to-field can find its anchor.
 */
export const ADVANCED_PANEL_FIELDS: ReadonlySet<FieldName> = new Set([
  "cfg",
  "negative",
  "previewEvery",
])

function isInt(value: number): boolean {
  return Number.isInteger(value)
}

function inRange(value: number, min: number, max: number): boolean {
  return value >= min && value <= max
}

/**
 * The server caps the prompt by UTF-8 byte length (models.rs counts
 * `req.prompt.len()`); the client must measure the same unit, not UTF-16
 * code units. Single helper shared by the validator and the char counter.
 */
export function promptByteLength(prompt: string): number {
  return new TextEncoder().encode(prompt).length
}

/**
 * Mirrors the server rule-for-rule. Order inside each field follows models.rs
 * so the first message the user sees matches what the server would have said.
 */
export function validateGenerateForm(
  values: GenerateFormValues,
  refCount: number,
): FieldIssues {
  const issues: FieldIssues = {}

  // 1. Prompt: non-empty (client-only rule) and ≤ MAX_PROMPT_CHARS UTF-8
  //    bytes (server measures req.prompt.len()).
  const promptBytes = promptByteLength(values.prompt)
  if (values.prompt.trim().length === 0) {
    issues.prompt = { field: "prompt", code: "required" }
  } else if (promptBytes > MAX_PROMPT_CHARS) {
    issues.prompt = {
      field: "prompt",
      code: "tooLong",
      params: { max: MAX_PROMPT_CHARS, count: promptBytes },
    }
  }

  // 2. Reference images: ≤ MAX_REFS (0 refs is a valid image-to-image-less run).
  if (refCount > MAX_REFS) {
    issues.refs = {
      field: "refs",
      code: "tooMany",
      params: { max: MAX_REFS, count: refCount },
    }
  }

  // 3./4. Resolution: within 256..=2048 on both axes and a multiple of 32
  // (a multiple of 32 is necessarily an integer, so floats land on `multiple`).
  for (const field of ["width", "height"] as const) {
    const value = values[field]
    if (!inRange(value, MIN_SIDE, MAX_SIDE)) {
      issues[field] = {
        field,
        code: "range",
        params: { min: MIN_SIDE, max: MAX_SIDE },
      }
    } else if (!isInt(value) || value % RESOLUTION_MULTIPLE !== 0) {
      issues[field] = {
        field,
        code: "multiple",
        params: { multiple: RESOLUTION_MULTIPLE },
      }
    }
  }

  // 5. Steps: 1..=150 (floats are rejected client-side; serde would 400 them).
  if (!isInt(values.steps)) {
    issues.steps = { field: "steps", code: "integer" }
  } else if (!inRange(values.steps, MIN_STEPS, MAX_STEPS)) {
    issues.steps = {
      field: "steps",
      code: "range",
      params: { min: MIN_STEPS, max: MAX_STEPS },
    }
  }

  // 6. Seed: only validated when the form sends one (random ⇒ omitted).
  if (!values.seedRandom) {
    if (!isInt(values.seed)) {
      issues.seed = { field: "seed", code: "integer" }
    } else if (values.seed < 0 || values.seed > MAX_SEED) {
      issues.seed = {
        field: "seed",
        code: "range",
        params: { max: MAX_SEED },
      }
    }
  }

  // 7. Preview cadence (when the form pins it instead of the config default).
  if (values.previewEvery !== null) {
    if (!isInt(values.previewEvery)) {
      issues.previewEvery = { field: "previewEvery", code: "integer" }
    } else if (
      values.previewEvery < MIN_PREVIEW_EVERY ||
      values.previewEvery > MAX_PREVIEW_EVERY
    ) {
      issues.previewEvery = {
        field: "previewEvery",
        code: "range",
        params: { min: MIN_PREVIEW_EVERY, max: MAX_PREVIEW_EVERY },
      }
    }
  }

  // 8. CFG: 1.0..=8.0 per models.rs. Guided sampling works in both modes, so
  // CFG > 1.0 requires a non-empty negative prompt regardless of refCount.
  if (!inRange(values.cfg, 1, 8)) {
    issues.cfg = { field: "cfg", code: "range", params: { min: 1, max: 8 } }
  } else if (values.cfg > 1.0 && values.negativePrompt.trim().length === 0) {
    issues.negative = { field: "negative", code: "required" }
  }

  return issues
}

// ---------------------------------------------------------------------------
// Reference-image intake (drop / picker / paste all funnel through here).
// ---------------------------------------------------------------------------

/** MIME types the pipeline accepts (models.rs validate_ref_image_format). */
export const ACCEPTED_REF_TYPES: ReadonlySet<string> = new Set([
  "image/png",
  "image/jpeg",
  "image/webp",
])

export interface RefIntakeResult {
  /** Files that passed type + count checks, in incoming order. */
  accepted: File[]
  /** Files skipped for a non-image (or unsupported image) MIME type. */
  rejectedType: number
  /** Files skipped because the MAX_REFS cap was reached. */
  overflow: number
}

/**
 * Pure intake policy: filter to supported image types, then cap at MAX_REFS.
 * Used by the store action; the component renders the rejection messaging.
 */
export function acceptRefFiles(
  current: readonly File[],
  incoming: readonly File[],
): RefIntakeResult {
  const accepted: File[] = []
  let rejectedType = 0
  let overflow = 0

  for (const file of incoming) {
    if (!ACCEPTED_REF_TYPES.has(file.type)) {
      rejectedType += 1
    } else if (current.length + accepted.length >= MAX_REFS) {
      overflow += 1
    } else {
      accepted.push(file)
    }
  }

  return { accepted, rejectedType, overflow }
}
