/**
 * React Query bindings for the kokorin API. Query keys live in one registry
 * (`queryKeys`) — never construct cache keys ad hoc.
 */

import { useMutation, useQuery, useQueryClient } from "@tanstack/react-query"

import * as api from "./client"
import { isJobActive, type GenerateRequest } from "./types"

export const queryKeys = {
  config: ["config"] as const,
  job: ["job"] as const,
  history: ["history"] as const,
  library: ["library"] as const,
  previews: (jobId: string) => ["previews", jobId] as const,
  refs: (jobId: string) => ["refs", jobId] as const,
}

/** Poll fast while a job occupies the worker, slowly otherwise. */
const POLL_ACTIVE_MS = 1_000
const POLL_IDLE_MS = 5_000

/** `GET /api/config` — server echo (models basenames, defaults). */
export function useConfig() {
  return useQuery({ queryKey: queryKeys.config, queryFn: api.fetchConfig })
}

/**
 * `GET /api/job` — progress of the current/last job. Refetches every second
 * while a job is active, then throttles to keep the connection indicator
 * fresh without hammering an idle server.
 */
export function useJob() {
  return useQuery({
    queryKey: queryKeys.job,
    queryFn: api.fetchJob,
    refetchInterval: (query) => {
      const status = query.state.data?.status
      return status !== undefined && isJobActive(status)
        ? POLL_ACTIVE_MS
        : POLL_IDLE_MS
    },
  })
}

/** `GET /api/history` — latest 30 settled jobs, newest first. */
export function useHistory() {
  return useQuery({ queryKey: queryKeys.history, queryFn: api.fetchHistory })
}

/** `GET /api/library` — completed outputs still on disk, newest first. */
export function useLibrary() {
  return useQuery({ queryKey: queryKeys.library, queryFn: api.fetchLibrary })
}

/** `GET /api/previews/{job_id}` — disabled until a jobId is provided. */
export function usePreviews(jobId: string | undefined) {
  return useQuery({
    queryKey: queryKeys.previews(jobId ?? ""),
    queryFn: () => api.fetchPreviews(jobId as string),
    enabled: jobId !== undefined && jobId.length > 0,
  })
}

/** `GET /api/refs/{job_id}` — disabled until a jobId is provided. */
export function useRefImages(jobId: string | undefined) {
  return useQuery({
    queryKey: queryKeys.refs(jobId ?? ""),
    queryFn: () => api.fetchRefs(jobId as string),
    enabled: jobId !== undefined && jobId.length > 0,
  })
}

/**
 * `POST /api/generate` — multipart body: one `request` JSON part plus
 * repeatable `ref` file parts (order-sensitive). On acceptance the job,
 * history and library caches are invalidated so the UI follows the new job.
 */
export function useGenerateMutation() {
  const queryClient = useQueryClient()
  return useMutation({
    mutationFn: ({
      request,
      refs,
    }: {
      request: GenerateRequest
      refs: readonly File[]
    }) => api.generate(request, refs),
    onSuccess: () => {
      void queryClient.invalidateQueries({ queryKey: queryKeys.job })
      void queryClient.invalidateQueries({ queryKey: queryKeys.history })
      void queryClient.invalidateQueries({ queryKey: queryKeys.library })
    },
  })
}

/** `POST /api/cancel` — cooperative cancellation of the running job. */
export function useCancelMutation() {
  const queryClient = useQueryClient()
  return useMutation({
    mutationFn: () => api.cancelJob(),
    onSuccess: () => {
      void queryClient.invalidateQueries({ queryKey: queryKeys.job })
    },
  })
}

/**
 * `GET /api/library/zip` — a plain browser download, not an XHR: the server
 * streams the archive with `Content-Disposition: attachment`. Bind the URL
 * to an `<a download>` / `window.location` instead of fetching manually.
 */
export const libraryZipUrl = (): string => api.LIBRARY_ZIP_URL
