import { afterEach, describe, expect, it, vi } from "vitest"

import {
  ApiError,
  buildGenerateForm,
  cancelJob,
  fetchConfig,
  fetchJob,
  imageUrl,
} from "./client"
import {
  ACTIVE_JOB_STATUSES,
  DEFAULT_CFG,
  DEFAULT_HEIGHT,
  DEFAULT_STEPS,
  DEFAULT_WIDTH,
  isJobActive,
  MAX_CFG,
  MAX_PREVIEW_EVERY,
  MAX_PROMPT_CHARS,
  MAX_REFS,
  MAX_SEED,
  MAX_SIDE,
  MAX_STEPS,
  MIN_CFG,
  MIN_PREVIEW_EVERY,
  MIN_SIDE,
  MIN_STEPS,
  RESOLUTION_MULTIPLE,
  type GenerateRequest,
} from "./types"

afterEach(() => {
  vi.unstubAllGlobals()
})

/** Minimal Response stand-in: the client only reads ok/status/statusText/json. */
function stubFetch(payload: unknown, status: number): ReturnType<typeof vi.fn> {
  const fetchMock = vi.fn((): Promise<unknown> =>
    Promise.resolve({
      ok: status >= 200 && status < 300,
      status,
      statusText: status === 409 ? "Conflict" : "",
      json: () => Promise.resolve(payload),
    }),
  )
  vi.stubGlobal("fetch", fetchMock)
  return fetchMock
}

describe("api type constants mirror the Rust source", () => {
  it("matches models.rs validation limits", () => {
    expect(RESOLUTION_MULTIPLE).toBe(32)
    expect(MIN_SIDE).toBe(256)
    expect(MAX_SIDE).toBe(2048)
    expect(MAX_REFS).toBe(10)
    expect(MIN_STEPS).toBe(1)
    expect(MAX_STEPS).toBe(150)
    expect(MIN_CFG).toBe(1.0)
    expect(MAX_CFG).toBe(8.0)
    expect(MIN_PREVIEW_EVERY).toBe(0)
    expect(MAX_PREVIEW_EVERY).toBe(100)
    expect(MAX_PROMPT_CHARS).toBe(4000)
    expect(DEFAULT_HEIGHT).toBe(832)
    expect(DEFAULT_WIDTH).toBe(1216)
    expect(DEFAULT_STEPS).toBe(40)
    expect(DEFAULT_CFG).toBe(1.0)
  })

  it("matches kokorin_config::MAX_SEED (u32::MAX)", () => {
    expect(MAX_SEED).toBe(4_294_967_295)
  })

  it("classifies job statuses exactly like the server vocabulary", () => {
    expect(ACTIVE_JOB_STATUSES).toEqual([
      "queued",
      "encoding",
      "running",
      "decoding",
      "saving",
    ])
    expect(isJobActive("running")).toBe(true)
    expect(isJobActive("queued")).toBe(true)
    expect(isJobActive("idle")).toBe(false)
    expect(isJobActive("done")).toBe(false)
    expect(isJobActive("cancelled")).toBe(false)
    expect(isJobActive("failed")).toBe(false)
  })
})

describe("buildGenerateForm", () => {
  it("appends one JSON request part plus ref file parts in order", () => {
    const request: GenerateRequest = {
      prompt: "a cat",
      height: 832,
      width: 1216,
      steps: 40,
      true_cfg_scale: 1.0,
      refs: [], // must stay empty — refs travel as file parts
    }
    const files = [
      new File(["first"], "a.png", { type: "image/png" }),
      new File(["second"], "b.png", { type: "image/png" }),
    ]

    const form = buildGenerateForm(request, files)

    const requests = form.getAll("request")
    expect(requests).toHaveLength(1)
    const refs = form.getAll("ref")
    expect(refs).toHaveLength(2)

    return Promise.all([
      (requests[0] as Blob).text(),
      (refs[0] as File).text(),
      (refs[1] as File).text(),
    ]).then(([requestJson, firstRef, secondRef]) => {
      expect(JSON.parse(requestJson)).toMatchObject({ prompt: "a cat", refs: [] })
      expect(firstRef).toBe("first")
      expect(secondRef).toBe("second")
      expect((refs[0] as File).name).toBe("a.png")
    })
  })
})

describe("client error contract", () => {
  it("maps the Rust {error, status} body onto ApiError verbatim", async () => {
    stubFetch(
      { error: "A job is already running on this worker.", status: 409 },
      409,
    )
    await expect(fetchJob()).rejects.toMatchObject({
      name: "ApiError",
      message: "A job is already running on this worker.",
      status: 409,
    })
    const rejection = await fetchJob().then(
      () => null,
      (cause: unknown) => cause,
    )
    expect(rejection).toBeInstanceOf(ApiError)
    const error = rejection as ApiError
    expect(error.isServerError).toBe(true)
    expect(error.body).toEqual({
      error: "A job is already running on this worker.",
      status: 409,
    })
  })

  it("marks network failures with status 0", async () => {
    vi.stubGlobal(
      "fetch",
      vi.fn((): Promise<unknown> => Promise.reject(new TypeError("Failed to fetch"))),
    )
    const rejection = await fetchConfig().then(
      () => null,
      (cause: unknown) => cause,
    )
    expect(rejection).toBeInstanceOf(ApiError)
    const error = rejection as ApiError
    expect(error.status).toBe(0)
    expect(error.isServerError).toBe(false)
  })

  it("falls back to a generic message for non-JSON error bodies", async () => {
    stubFetch("gateway timeout", 504)
    const rejection = await fetchConfig().then(
      () => null,
      (cause: unknown) => cause,
    )
    expect(rejection).toBeInstanceOf(ApiError)
    const error = rejection as ApiError
    expect(error.status).toBe(504)
    expect(error.isServerError).toBe(false)
    expect(error.message).toContain("504")
  })
})

describe("client request shapes", () => {
  it("posts cancel without a body", async () => {
    const fetchMock = stubFetch({ status: "cancelling" }, 200)
    await expect(cancelJob()).resolves.toEqual({ status: "cancelling" })
    const [path, init] = fetchMock.mock.calls[0] as [string, RequestInit]
    expect(path).toBe("/api/cancel")
    expect(init.method).toBe("POST")
    expect(init.body).toBeUndefined()
  })

  it("builds image URLs through the /image route", () => {
    expect(imageUrl("job_1", "output.png")).toBe("/image/job_1/output.png")
    expect(imageUrl("job_1", "previews/step_002.png")).toBe(
      "/image/job_1/previews/step_002.png",
    )
  })
})
