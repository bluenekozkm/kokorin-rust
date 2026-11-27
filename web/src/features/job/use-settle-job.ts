/**
 * Settling fan-out: when the current job leaves the active vocabulary
 * (done | cancelled | failed), the derived queries must follow — history and
 * library only learn about the settled record after an invalidation, because
 * their poll cadence is zero (fetch on mount/invalidate only).
 *
 * One invalidation per job id (ref-guarded): the settled status keeps coming
 * back from every 5 s poll and must not re-trigger fetches each time.
 */
import { useEffect, useRef } from "react"
import { useQueryClient } from "@tanstack/react-query"

import { queryKeys, useJob } from "@/api/hooks"
import { isJobActive } from "@/api/types"

export function useSettleJob(): void {
  const queryClient = useQueryClient()
  const { data: job } = useJob()

  const status = job?.status
  const jobId = job?.job_id
  const settledRef = useRef<string | null>(null)

  useEffect(() => {
    if (status === undefined || jobId === undefined || jobId.length === 0) return
    if (isJobActive(status)) return
    if (settledRef.current === jobId) return

    settledRef.current = jobId
    void queryClient.invalidateQueries({ queryKey: queryKeys.history })
    void queryClient.invalidateQueries({ queryKey: queryKeys.library })
  }, [status, jobId, queryClient])
}
