/**
 * Typed fetch wrapper for the kokorin HTTP API.
 *
 * All requests use same-origin relative URLs. The SPA is served by (or behind)
 * the kokorin server itself; under `npm run dev` Vite proxies `/api`,
 * `/image` and `/static` to http://127.0.0.1:7860 (see vite.config.ts), so
 * the base URL stays "" in both setups.
 *
 * Error contract (crates/kokorin-server/src/error.rs): every non-2xx response
 * carries `{"error": string, "status": u16}` — surfaced as {@link ApiError}.
 */

import type {
  CancelResponse,
  ErrorBody,
  GenerateAccepted,
  GenerateRequest,
  HistoryResponse,
  JobProgress,
  KokorinConfig,
  LibraryResponse,
  PreviewsResponse,
  RefsResponse,
} from "./types"

export class ApiError extends Error {
  /** HTTP status code; 0 marks a network-level failure (server unreachable). */
  readonly status: number
  /** Parsed `{error, status}` body when the server answered in its own shape. */
  readonly body: ErrorBody | null

  constructor(
    message: string,
    status: number,
    body: ErrorBody | null = null,
    options?: ErrorOptions,
  ) {
    super(message, options)
    this.name = "ApiError"
    this.status = status
    this.body = body
  }

  /** True when the server answered with its `{error, status}` body. */
  get isServerError(): boolean {
    return this.body !== null
  }
}

async function parseErrorResponse(response: Response): Promise<ApiError> {
  try {
    const body = (await response.json()) as ErrorBody
    if (typeof body.error === "string" && body.error.length > 0) {
      return new ApiError(body.error, response.status, {
        error: body.error,
        status: response.status,
      })
    }
  } catch {
    // Not JSON (or empty): fall through to the generic message.
  }
  return new ApiError(
    `HTTP ${response.status} ${response.statusText}`.trimEnd(),
    response.status,
  )
}

async function request<T>(path: string, init?: RequestInit): Promise<T> {
  let response: Response
  try {
    response = await fetch(path, init)
  } catch (cause) {
    throw new ApiError(`cannot reach the kokorin server (${path})`, 0, null, {
      cause,
    })
  }
  if (!response.ok) {
    throw await parseErrorResponse(response)
  }
  return (await response.json()) as T
}

export function getJSON<T>(path: string): Promise<T> {
  return request<T>(path)
}

/** POST with a JSON body (omitted when `body` is undefined). */
export function postJSON<T>(path: string, body?: unknown): Promise<T> {
  return request<T>(path, {
    method: "POST",
    ...(body === undefined
      ? {}
      : {
          headers: { "Content-Type": "application/json" },
          body: JSON.stringify(body),
        }),
  })
}

/**
 * Multipart POST. The Content-Type header is deliberately NOT set — the
 * browser supplies it together with the form boundary.
 */
export function postMultipart<T>(path: string, form: FormData): Promise<T> {
  return request<T>(path, { method: "POST", body: form })
}

/**
 * Builds the `POST /api/generate` multipart body (models.rs GeneratePayload):
 * one `request` part holding the JSON GenerateRequest, plus 0..=10
 * repeatable `ref` file parts in upload order.
 */
export function buildGenerateForm(
  request: GenerateRequest,
  refs: readonly File[],
): FormData {
  const form = new FormData()
  form.append(
    "request",
    new Blob([JSON.stringify(request)], { type: "application/json" }),
  )
  for (const file of refs) {
    form.append("ref", file)
  }
  return form
}

// ---------------------------------------------------------------------------
// Endpoint functions (router.rs ENDPOINT_LIST; /api/metrics deliberately
// has no client binding — the UI does not consume hardware telemetry).
// ---------------------------------------------------------------------------

export const fetchConfig = (): Promise<KokorinConfig> =>
  getJSON<KokorinConfig>("/api/config")

export const fetchJob = (): Promise<JobProgress> =>
  getJSON<JobProgress>("/api/job")

export const fetchHistory = (): Promise<HistoryResponse> =>
  getJSON<HistoryResponse>("/api/history")

export const fetchLibrary = (): Promise<LibraryResponse> =>
  getJSON<LibraryResponse>("/api/library")

export const fetchPreviews = (jobId: string): Promise<PreviewsResponse> =>
  getJSON<PreviewsResponse>(`/api/previews/${encodeURIComponent(jobId)}`)

export const fetchRefs = (jobId: string): Promise<RefsResponse> =>
  getJSON<RefsResponse>(`/api/refs/${encodeURIComponent(jobId)}`)

/** `GET /api/library/zip` — plain browser download (Content-Disposition attachment). */
export const LIBRARY_ZIP_URL = "/api/library/zip"

/** `GET /image/{job_id}/{*file}` — output/preview/ref PNG bytes. */
export const imageUrl = (jobId: string, file: string): string =>
  `/image/${encodeURIComponent(jobId)}/${file
    .split("/")
    .map(encodeURIComponent)
    .join("/")}`

export const generate = (
  request: GenerateRequest,
  refs: readonly File[],
): Promise<GenerateAccepted> =>
  postMultipart<GenerateAccepted>("/api/generate", buildGenerateForm(request, refs))

export const cancelJob = (): Promise<CancelResponse> =>
  postJSON<CancelResponse>("/api/cancel")
