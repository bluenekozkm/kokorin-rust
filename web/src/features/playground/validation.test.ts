import { describe, expect, it } from "vitest"

import { MAX_REFS } from "@/api/types"

import {
  acceptRefFiles,
  firstIssueField,
  promptByteLength,
  validateGenerateForm,
  type GenerateFormValues,
} from "./validation"

function makeValues(overrides: Partial<GenerateFormValues> = {}): GenerateFormValues {
  return {
    prompt: "the same character waving, anime style",
    width: 832,
    height: 1216,
    steps: 40,
    seedRandom: true,
    seed: 0,
    previewEvery: null,
    cfg: 1.0,
    negativePrompt: "",
    ...overrides,
  }
}

/** Shorthand: run validate and return the codes per field. */
function codes(values: GenerateFormValues, refCount = 0) {
  const issues = validateGenerateForm(values, refCount)
  return Object.fromEntries(
    Object.entries(issues).map(([field, issue]) => [field, issue?.code]),
  )
}

describe("validateGenerateForm — valid matrix", () => {
  it("accepts the defaults (random seed, config-default previews, CFG 1.0)", () => {
    expect(validateGenerateForm(makeValues(), 0)).toEqual({})
  })

  it("accepts an explicit seed at both u32 bounds when random is off", () => {
    expect(codes(makeValues({ seedRandom: false, seed: 0 }))).toEqual({})
    expect(codes(makeValues({ seedRandom: false, seed: 4_294_967_295 }))).toEqual({})
  })

  it("ignores an out-of-range seed while random is on (seed is omitted)", () => {
    expect(codes(makeValues({ seedRandom: true, seed: 99_999_999_999 }))).toEqual({})
  })

  it("accepts boundary resolutions 256 and 2048 and CFG exactly 1.0", () => {
    expect(codes(makeValues({ width: 256, height: 2048 }))).toEqual({})
    expect(codes(makeValues({ width: 2048, height: 256 }))).toEqual({})
  })

  it("accepts preview cadence 0 (off) and 100 (upper bound)", () => {
    expect(codes(makeValues({ previewEvery: 0 }))).toEqual({})
    expect(codes(makeValues({ previewEvery: 100 }))).toEqual({})
  })

  it("accepts up to MAX_REFS refs and boundary steps", () => {
    expect(codes(makeValues(), MAX_REFS)).toEqual({})
    expect(codes(makeValues({ steps: 1 }))).toEqual({})
    expect(codes(makeValues({ steps: 150 }))).toEqual({})
  })

  it("accepts a whitespace-only negative prompt (inert at CFG 1.0, still valid)", () => {
    expect(codes(makeValues({ negativePrompt: "   " }))).toEqual({})
    // Even with refs attached — a blank negative is never sent on the wire.
    expect(codes(makeValues({ negativePrompt: "   " }), MAX_REFS)).toEqual({})
  })

  it("accepts a non-empty negative prompt without refs (inert at CFG 1.0)", () => {
    expect(codes(makeValues({ negativePrompt: "blurry" }))).toEqual({})
  })
})

describe("validateGenerateForm — invalid matrix", () => {
  it("requires a non-empty prompt (client-only rule) and flags > 4000 bytes", () => {
    expect(codes(makeValues({ prompt: "   " }))).toEqual({ prompt: "required" })
    expect(codes(makeValues({ prompt: "" }))).toEqual({ prompt: "required" })

    const long = makeValues({ prompt: "a".repeat(4001) })
    expect(codes(long)).toEqual({ prompt: "tooLong" })
    expect(validateGenerateForm(long, 0).prompt?.params).toEqual({
      max: 4000,
      count: 4001,
    })
    expect(codes(makeValues({ prompt: "a".repeat(4000) }))).toEqual({})
  })

  it("measures the prompt limit in UTF-8 bytes, not UTF-16 units", () => {
    // 2000 Vietnamese chars × 3 UTF-8 bytes = 6000 bytes > 4000 — rejected
    // even though 2000 is well under the limit in UTF-16 units.
    const vietnamese = "ế".repeat(2000)
    expect(vietnamese.length).toBe(2000)
    expect(promptByteLength(vietnamese)).toBe(6000)
    const long = makeValues({ prompt: vietnamese })
    expect(codes(long)).toEqual({ prompt: "tooLong" })
    expect(validateGenerateForm(long, 0).prompt?.params).toEqual({
      max: 4000,
      count: 6000,
    })

    // 1333 chars × 3 bytes = 3999 bytes — just under the limit.
    expect(codes(makeValues({ prompt: "ế".repeat(1333) }))).toEqual({})
    // 1000 emoji × 4 bytes = 4000 bytes — exactly at the limit.
    expect(codes(makeValues({ prompt: "🙂".repeat(1000) }))).toEqual({})
    // 1001 emoji = 4004 bytes — one over.
    expect(codes(makeValues({ prompt: "🙂".repeat(1001) }))).toEqual({
      prompt: "tooLong",
    })
  })

  it("flags resolution out of 256..=2048 on each axis", () => {
    expect(codes(makeValues({ width: 255 }))).toEqual({
      width: "range",
    })
    expect(codes(makeValues({ width: 2049 }))).toEqual({ width: "range" })
    expect(codes(makeValues({ height: 255 }))).toEqual({ height: "range" })
    expect(codes(makeValues({ height: 2049 }))).toEqual({ height: "range" })
  })

  it("flags resolutions not multiple of 32 (and non-integers)", () => {
    expect(codes(makeValues({ width: 833 }))).toEqual({ width: "multiple" })
    expect(codes(makeValues({ height: 1215 }))).toEqual({ height: "multiple" })
    expect(codes(makeValues({ width: 832.5 }))).toEqual({ width: "multiple" })
  })

  it("flags non-integer and out-of-range steps (1..=150)", () => {
    expect(codes(makeValues({ steps: 40.5 }))).toEqual({ steps: "integer" })
    expect(codes(makeValues({ steps: 0 }))).toEqual({ steps: "range" })
    expect(codes(makeValues({ steps: 151 }))).toEqual({ steps: "range" })
  })

  it("flags an explicit seed outside 0..=MAX_SEED only when sent", () => {
    expect(codes(makeValues({ seedRandom: false, seed: -1 }))).toEqual({
      seed: "range",
    })
    expect(codes(makeValues({ seedRandom: false, seed: 4_294_967_296 }))).toEqual({
      seed: "range",
    })
    expect(codes(makeValues({ seedRandom: false, seed: 12.5 }))).toEqual({
      seed: "integer",
    })
  })

  it("flags ref counts above MAX_REFS with count param", () => {
    const issues = validateGenerateForm(makeValues(), MAX_REFS + 1)
    expect(issues.refs).toEqual({
      field: "refs",
      code: "tooMany",
      params: { max: MAX_REFS, count: MAX_REFS + 1 },
    })
  })

  it("validates CFG bounds and the negative requirement in both modes", () => {
    expect(codes(makeValues({ cfg: 0.9 }))).toEqual({ cfg: "range" })
    expect(codes(makeValues({ cfg: 8.1 }))).toEqual({ cfg: "range" })
    // CFG > 1.0 is valid when a negative prompt is provided — in both modes.
    expect(codes(makeValues({ cfg: 4.0, negativePrompt: "blurry" }), 0)).toEqual({})
    expect(codes(makeValues({ cfg: 4.0, negativePrompt: "blurry" }), 1)).toEqual({})
    // CFG > 1.0 requires a negative prompt — in both modes.
    expect(codes(makeValues({ cfg: 4.0, negativePrompt: "" }), 0)).toEqual({
      negative: "required",
    })
    expect(codes(makeValues({ cfg: 4.0, negativePrompt: "" }), 1)).toEqual({
      negative: "required",
    })
  })

  it("does not block generation when negative prompt is kept with refs", () => {
    // With refs attached the negative prompt stays active on submit; at the
    // default CFG 1.0 it is inert, not an issue.
    expect(codes(makeValues({ negativePrompt: "blurry" }), 1)).toEqual({})
    expect(codes(makeValues({ negativePrompt: "blurry" }), MAX_REFS)).toEqual({})
    // No refs → the negative prompt is merely inert, not an issue.
    expect(codes(makeValues({ negativePrompt: "blurry" }), 0)).toEqual({})
    // Whitespace-only is treated as empty and stays clean with refs.
    expect(codes(makeValues({ negativePrompt: "  \t " }), 2)).toEqual({})
    // It never masks another field's issue.
    const issues = validateGenerateForm(
      makeValues({ negativePrompt: "blurry", width: 100 }),
      1,
    )
    expect(issues.negative).toBeUndefined()
    expect(issues.width?.code).toBe("range")
  })

  it("flags out-of-bounds explicit preview cadence (0..=100)", () => {
    expect(codes(makeValues({ previewEvery: 101 }))).toEqual({
      previewEvery: "range",
    })
    expect(codes(makeValues({ previewEvery: 1.5 }))).toEqual({
      previewEvery: "integer",
    })
  })

  it("reports several fields at once", () => {
    const issues = codes(
      makeValues({ prompt: "", width: 100, steps: 999, cfg: 0 }),
    )
    expect(Object.keys(issues).sort()).toEqual(["cfg", "prompt", "steps", "width"])
  })
})

describe("firstIssueField", () => {
  it("walks the fixed field order, not insertion order", () => {
    const issues = validateGenerateForm(
      makeValues({ prompt: "", width: 100, steps: 999 }),
      0,
    )
    expect(firstIssueField(issues)).toBe("prompt")

    const noPrompt = validateGenerateForm(
      makeValues({ width: 100, steps: 999, seedRandom: false, seed: -5 }),
      0,
    )
    expect(firstIssueField(noPrompt)).toBe("width")
  })

  it("returns null when everything is valid", () => {
    expect(firstIssueField(validateGenerateForm(makeValues(), 0))).toBeNull()
  })
})

describe("acceptRefFiles", () => {
  const png = (name: string): File =>
    new File(["bytes"], name, { type: "image/png" })
  const txt = (name: string): File =>
    new File(["bytes"], name, { type: "text/plain" })

  it("accepts supported image types in order", () => {
    const result = acceptRefFiles([], [png("a.png"), png("b.png")])
    expect(result).toEqual({
      accepted: [expect.objectContaining({ name: "a.png" }), expect.objectContaining({ name: "b.png" })],
      rejectedType: 0,
      overflow: 0,
    })
  })

  it("rejects unsupported MIME types, reporting how many", () => {
    const result = acceptRefFiles([], [txt("notes.txt"), png("ok.png"), txt("x.svg")])
    expect(result.accepted).toHaveLength(1)
    expect(result.rejectedType).toBe(2)
    expect(result.overflow).toBe(0)
  })

  it("caps intake at MAX_REFS and reports the overflow", () => {
    const current = Array.from({ length: MAX_REFS - 1 }, (_, i) => png(`c${i}.png`))
    const result = acceptRefFiles(current, [png("fits.png"), png("over.png"), png("over2.png")])
    expect(result.accepted).toHaveLength(1)
    expect(result.overflow).toBe(2)
  })

  it("counts a wrong-type file beyond the cap as type-rejected, not overflow", () => {
    const current = Array.from({ length: MAX_REFS }, (_, i) => png(`c${i}.png`))
    const result = acceptRefFiles(current, [txt("late.txt")])
    expect(result.accepted).toHaveLength(0)
    expect(result.rejectedType).toBe(1)
    expect(result.overflow).toBe(0)
  })
})
