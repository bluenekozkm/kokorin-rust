/**
 * A render-stable wall-clock: `Date.now()` cannot be called during render
 * (react-hooks/purity), so the clock is state, initialized lazily and
 * refreshed on an interval. Used for relative history timestamps.
 */
import { useEffect, useState } from "react"

export function useNow(refreshMs = 30_000): number {
  const [now, setNow] = useState(() => Date.now())

  useEffect(() => {
    const id = window.setInterval(() => setNow(Date.now()), refreshMs)
    return () => {
      window.clearInterval(id)
    }
  }, [refreshMs])

  return now
}
