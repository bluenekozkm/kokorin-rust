/**
 * TypeScript mirrors of the kokorin-server DTOs.
 *
 * Source of truth (read verbatim, snake_case field names included):
 * - crates/kokorin-server/src/models.rs    (GenerateRequest, JobProgress, limits)
 * - crates/kokorin-server/src/router.rs    (config echo, library, generate/cancel bodies)
 * - crates/kokorin-server/src/history.rs   (JobRecord)
 * - crates/kokorin-server/src/error.rs     ({error, status} error body)
 */

// ---------------------------------------------------------------------------
// Validation constants — mirrors of `models.rs` (and `kokorin_config::MAX_SEED`).
// ---------------------------------------------------------------------------

export const RESOLUTION_MULTIPLE = 32
export const MIN_SIDE = 256
export const MAX_SIDE = 2048
export const MAX_REFS = 10
export const MIN_STEPS = 1
export const MAX_STEPS = 150
export const MIN_CFG = 1.0
export const MAX_CFG = 8.0
/** Preview cadence lower bound (0 = off; the final step is always saved). */
export const MIN_PREVIEW_EVERY = 0
export const MAX_PREVIEW_EVERY = 100
export const MAX_PROMPT_CHARS = 4000
/** kokorin_config::MAX_SEED = (1 << 32) - 1: explicit seeds must fit u32. */
export const MAX_SEED = 4_294_967_295

export const DEFAULT_HEIGHT = 832
export const DEFAULT_WIDTH = 1216
export const DEFAULT_STEPS = 40
export const DEFAULT_CFG = 1.0

// ---------------------------------------------------------------------------
// Enums
// ---------------------------------------------------------------------------

/**
 * Server job vocabulary. `idle` is only ever produced by `GET /api/job` when
 * no job has been submitted yet (worker.rs `job_progress`); the rest is the
 * models.rs vocabulary `queued | encoding | running | decoding | saving |
 * done | cancelled | failed`.
 */
export type JobStatus =
  | "idle"
  | "queued"
  | "encoding"
  | "running"
  | "decoding"
  | "saving"
  | "done"
  | "cancelled"
  | "failed"

/** Statuses in which a job occupies the single worker slot. */
export const ACTIVE_JOB_STATUSES = [
  "queued",
  "encoding",
  "running",
  "decoding",
  "saving",
] as const satisfies readonly JobStatus[]

export function isJobActive(status: JobStatus): boolean {
  return (ACTIVE_JOB_STATUSES as readonly string[]).includes(status)
}

/** Coarse pipeline phase reported by JobProgress.phase. */
export type JobPhase = "embed" | "denoise" | "decode" | "save"

export type Backend = "hip" | "vulkan"
export type DecodeMode = "gpu-banded" | "cpu-fp32"
export type Quant = "auto" | "bf16" | "q8_0" | "q6_k" | "q5_k_m" | "q4_k_m"

/** History only ever stores settled jobs (history.rs JobRecord). */
export type SettledJobStatus = "done" | "cancelled" | "failed"

// ---------------------------------------------------------------------------
// Request/response DTOs
// ---------------------------------------------------------------------------

/** Body of `POST /api/generate` (models.rs GenerateRequest). */
export interface GenerateRequest {
  prompt: string
  negative_prompt?: string | null
  height: number
  width: number
  steps: number
  /** u64 on the wire; explicit seeds must be ≤ MAX_SEED (u32::MAX). */
  seed?: number | null
  /** Guided CFG sampling, in text-to-image and image-to-image; > 1.0 requires a non-empty negative prompt. */
  true_cfg_scale: number
  /** Preview cadence for this job (0 = off); omit for the config default. */
  preview_every?: number | null
  /**
   * Wire-compat with the historical Python playground schema: must stay EMPTY.
   * Real reference images travel as multipart `ref` file parts.
   */
  refs: string[]
}

/** `GET /api/job` (models.rs JobProgress). */
export interface JobProgress {
  job_id: string
  status: JobStatus
  step: number
  total_steps: number
  preview_url: string | null
  phase: JobPhase | null
  /** Failure/cancel message when status is `failed` (or `cancelled`). */
  error: string | null
  /** Actual seed the job runs with — including randomly resolved seeds. */
  seed: number | null
}

/** `GET /api/config` echo (router.rs handle_config). Weight paths are basenames only. */
export interface KokorinConfig {
  status: "ok"
  backend: Backend
  default_steps: number
  /** [height, width] from config.toml runtime. */
  default_resolution: [number, number]
  /** Whitelisted output resolution (kokorin-config OUTPUT_RESOLUTIONS). */
  output_resolution: number
  preview_every: number
  decode: DecodeMode
  yield_every: number
  use_kv_cache: boolean
  models: {
    dit: { name: string; quant: Quant }
    text_encoder: { lm: string; mmproj: string; quant: Quant }
    vae: string
  }
  lora_count: number
}

/** One settled job (history.rs JobRecord) as returned by `GET /api/history`. */
export interface JobRecord {
  job_id: string
  prompt: string
  negative_prompt: string | null
  seed: number
  steps: number
  height: number
  width: number
  /** Number of reference images the job ran with. */
  refs: number
  status: SettledJobStatus
  error: string | null
  /** Job creation (submit) time, UTC RFC3339. */
  created_at: string
  duration_ms: number | null
  output_url: string | null
}

export interface HistoryResponse {
  /** Latest 30 settled jobs, newest first. */
  history: JobRecord[]
}

/** One completed-and-existing output as returned by `GET /api/library`. */
export interface LibraryEntry {
  job_id: string
  /** Relative image URL, `/image/<job_id>/output.png`. */
  url: string
  width: number
  height: number
  seed: number
  created_at: string
  prompt: string
}

export interface LibraryResponse {
  /** Newest first. */
  library: LibraryEntry[]
}

/** `GET /api/previews/{job_id}` — ascending by step. */
export interface PreviewsResponse {
  job_id: string
  previews: string[]
}

/** `GET /api/refs/{job_id}` — upload index order (`ref.png` first). */
export interface RefsResponse {
  job_id: string
  refs: string[]
}

/** `POST /api/generate` 202 body. */
export interface GenerateAccepted {
  status: "accepted"
  job_id: string
  seed: number
}

/** `POST /api/cancel` body. */
export interface CancelResponse {
  status: "cancelling"
}

/**
 * Error JSON body every non-2xx response carries
 * (error.rs ServerError::into_response): `{"error": string, "status": u16}`.
 */
export interface ErrorBody {
  error: string
  status: number
}
