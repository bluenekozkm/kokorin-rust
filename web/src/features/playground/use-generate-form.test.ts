import { beforeEach, describe, expect, it, vi } from "vitest"

import { MAX_SEED } from "@/api/types"

import {
  buildRequest,
  DEFAULT_FORM_VALUES,
  FORM_STORAGE_KEY,
  useGenerateForm,
} from "./use-generate-form"
import { activeQuickPreset, matchingSizePresetId, QUICK_PRESETS } from "./presets"

function pngFile(name: string): File {
  return new File(["png-bytes"], name, { type: "image/png" })
}

beforeEach(() => {
  localStorage.clear()
  useGenerateForm.setState({
    ...DEFAULT_FORM_VALUES,
    refs: [],
    lastSeed: null,
  })
})

describe("form store defaults", () => {
  it("starts on the Standard quick-preset shape with a random seed", () => {
    const state = useGenerateForm.getState()
    expect(state.prompt).toBe("")
    expect(state.sizePreset).toBe("tall")
    expect(state.width).toBe(832)
    expect(state.height).toBe(1216)
    expect(state.steps).toBe(40)
    expect(state.seedRandom).toBe(true)
    expect(state.previewEvery).toBeNull()
    expect(state.cfg).toBe(1.0)
    expect(state.negativePrompt).toBe("")
    expect(state.refs).toEqual([])
    expect(state.lastSeed).toBeNull()
  })
})

describe("form store persistence shape", () => {
  it("persists form values under kokorin.form", () => {
    useGenerateForm.getState().setPrompt("a cat")
    useGenerateForm.getState().setSteps(60)

    const raw = localStorage.getItem(FORM_STORAGE_KEY)
    expect(raw).not.toBeNull()
    const envelope = JSON.parse(raw as string) as {
      state: Record<string, unknown>
      version: number
    }
    expect(envelope.version).toBe(1)
    expect(envelope.state.prompt).toBe("a cat")
    expect(envelope.state.steps).toBe(60)
  })

  it("never persists refs or lastSeed (File objects + per-run answer)", () => {
    useGenerateForm.getState().addFiles([pngFile("a.png")])
    useGenerateForm.getState().setLastSeed(12345)
    useGenerateForm.getState().setSeedRandom(false)
    useGenerateForm.getState().setSeed(7)

    const raw = localStorage.getItem(FORM_STORAGE_KEY)
    expect(raw).not.toBeNull()
    const envelope = JSON.parse(raw as string) as { state: Record<string, unknown> }
    expect(envelope.state.refs).toBeUndefined()
    expect(envelope.state.lastSeed).toBeUndefined()
    // Everything else still landed.
    expect(envelope.state.seedRandom).toBe(false)
    expect(envelope.state.seed).toBe(7)

    // In-memory refs survive until reload, with ids attached.
    const refs = useGenerateForm.getState().refs
    expect(refs).toHaveLength(1)
    expect(refs[0].file.name).toBe("a.png")
    expect(refs[0].id).not.toBe("")
  })

  it("rehydrates persisted values and starts refs empty in a fresh store", async () => {
    localStorage.setItem(
      FORM_STORAGE_KEY,
      JSON.stringify({
        state: {
          prompt: "kept prompt",
          sizePreset: "wide",
          width: 1216,
          height: 832,
          steps: 60,
          seedRandom: false,
          seed: 42,
          previewEvery: 5,
          cfg: 1.0,
          negativePrompt: "blurry",
        },
        version: 1,
      }),
    )

    vi.resetModules()
    const fresh = await import("./use-generate-form")
    const state = fresh.useGenerateForm.getState()
    expect(state.prompt).toBe("kept prompt")
    expect(state.sizePreset).toBe("wide")
    expect(state.steps).toBe(60)
    expect(state.seed).toBe(42)
    expect(state.previewEvery).toBe(5)
    expect(state.negativePrompt).toBe("blurry")
    expect(state.refs).toEqual([])
    expect(state.lastSeed).toBeNull()
  })

  it("degrades corrupted persisted fields to defaults per field", async () => {
    localStorage.setItem(
      FORM_STORAGE_KEY,
      JSON.stringify({
        state: {
          prompt: 42, // wrong type
          sizePreset: "gigantic", // unknown id
          width: "wide", // wrong type
          steps: 60, // valid — must survive
        },
        version: 1,
      }),
    )

    vi.resetModules()
    const fresh = await import("./use-generate-form")
    const state = fresh.useGenerateForm.getState()
    expect(state.prompt).toBe(DEFAULT_FORM_VALUES.prompt)
    expect(state.sizePreset).toBe(DEFAULT_FORM_VALUES.sizePreset)
    expect(state.width).toBe(DEFAULT_FORM_VALUES.width)
    expect(state.steps).toBe(60)
  })

  it("clamps an out-of-range persisted cfg to [1.0, 8.0]", async () => {
    localStorage.setItem(
      FORM_STORAGE_KEY,
      JSON.stringify({
        state: { cfg: 12.0, prompt: "kept prompt" },
        version: 1,
      }),
    )

    vi.resetModules()
    const fresh = await import("./use-generate-form")
    const state = fresh.useGenerateForm.getState()
    expect(state.cfg).toBe(8.0)
    // Unrelated fields still rehydrate normally.
    expect(state.prompt).toBe("kept prompt")
  })
})

describe("ref list manipulation", () => {
  it("addFiles returns the intake summary and appends in order", () => {
    const result = useGenerateForm
      .getState()
      .addFiles([pngFile("a.png"), pngFile("b.png")])
    expect(result.accepted).toHaveLength(2)
    expect(useGenerateForm.getState().refs.map((ref) => ref.file.name)).toEqual([
      "a.png",
      "b.png",
    ])
  })

  it("moveRef swaps neighbors and refuses out-of-bounds moves", () => {
    const store = useGenerateForm.getState()
    store.addFiles([pngFile("a.png"), pngFile("b.png"), pngFile("c.png")])

    useGenerateForm.getState().moveRef(0, -1)
    expect(names()).toEqual(["a.png", "b.png", "c.png"])

    useGenerateForm.getState().moveRef(0, 1)
    expect(names()).toEqual(["b.png", "a.png", "c.png"])

    useGenerateForm.getState().moveRef(2, 1)
    expect(names()).toEqual(["b.png", "a.png", "c.png"])

    useGenerateForm.getState().moveRef(2, -1)
    expect(names()).toEqual(["b.png", "c.png", "a.png"])
  })

  it("removeRef and clearRefs keep the rest of the order intact", () => {
    const store = useGenerateForm.getState()
    store.addFiles([pngFile("a.png"), pngFile("b.png"), pngFile("c.png")])

    useGenerateForm.getState().removeRef(1)
    expect(names()).toEqual(["a.png", "c.png"])

    useGenerateForm.getState().clearRefs()
    expect(useGenerateForm.getState().refs).toEqual([])
  })
})

function names(): string[] {
  return useGenerateForm.getState().refs.map((ref) => ref.file.name)
}

describe("buildRequest", () => {
  const base = { ...DEFAULT_FORM_VALUES }

  it("omits the seed while random is on and includes it when pinned", () => {
    const random = buildRequest({ ...base, seedRandom: true, seed: 999 })
    expect("seed" in random).toBe(false)

    const pinned = buildRequest({ ...base, seedRandom: false, seed: 999 })
    expect(pinned.seed).toBe(999)
    expect(pinned.seed).toBeLessThanOrEqual(MAX_SEED)
  })

  it("omits empty negative_prompt and config-default preview_every", () => {
    const minimal = buildRequest({ ...base, negativePrompt: "   " })
    expect("negative_prompt" in minimal).toBe(false)
    expect("preview_every" in minimal).toBe(false)

    const full = buildRequest({
      ...base,
      negativePrompt: "blurry",
      previewEvery: 10,
    })
    expect(full.negative_prompt).toBe("blurry")
    expect(full.preview_every).toBe(10)
  })

  it("keeps refs empty on the wire (files travel as multipart parts)", () => {
    const request = buildRequest(base)
    expect(request.refs).toEqual([])
    expect(request.true_cfg_scale).toBe(1.0)
    expect(request.prompt).toBe(base.prompt)
    expect(request.width).toBe(base.width)
    expect(request.height).toBe(base.height)
    expect(request.steps).toBe(base.steps)
  })

  it("keeps true_cfg_scale and negative_prompt when reference images are attached", () => {
    // Guided CFG works in image-to-image mode too — nothing is dropped.
    const request = buildRequest({ ...base, negativePrompt: "blurry", cfg: 4.0 })
    expect(request.negative_prompt).toBe("blurry")
    expect(request.true_cfg_scale).toBe(4.0)
  })
})

describe("preset computation", () => {
  it("matches the active quick preset exactly and nothing else", () => {
    expect(activeQuickPreset({ steps: 40, width: 832, height: 1216 })?.id).toBe(
      "standard",
    )
    expect(activeQuickPreset({ steps: 60, width: 832, height: 1216 })?.id).toBe(
      "quality",
    )
    expect(activeQuickPreset({ steps: 40, width: 833, height: 1216 })).toBeNull()
    expect(activeQuickPreset({ steps: 41, width: 832, height: 1216 })).toBeNull()
  })

  it("maps dimensions to the named size preset, custom otherwise", () => {
    expect(matchingSizePresetId(832, 1216)).toBe("tall")
    expect(matchingSizePresetId(1216, 832)).toBe("wide")
    expect(matchingSizePresetId(1024, 1024)).toBe("square")
    expect(matchingSizePresetId(768, 768)).toBe("small")
    expect(matchingSizePresetId(512, 768)).toBe("custom")
  })

  it("applyQuickPreset updates steps, both axes, and the derived size preset", () => {
    const landscape = QUICK_PRESETS.find((preset) => preset.id === "landscape")
    if (landscape === undefined) throw new Error("landscape preset missing")
    useGenerateForm.getState().applyQuickPreset(landscape)
    const state = useGenerateForm.getState()
    expect(state.steps).toBe(40)
    expect(state.width).toBe(1216)
    expect(state.height).toBe(832)
    expect(state.sizePreset).toBe("wide")
    expect(activeQuickPreset(state)?.id).toBe("landscape")
  })
})
