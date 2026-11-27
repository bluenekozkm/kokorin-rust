/**
 * "Tái lập" — copy a settled job's parameters back into the generation form.
 *
 * Uses the form store setters directly (getState, no hook) so both the
 * ResultCard button and the HistoryList row click share one code path.
 * `previewEvery` is deliberately left untouched: the job record does not
 * carry the cadence the job ran with, so the current form choice stands.
 */
import type { JobRecord } from "@/api/types"

import { useGenerateForm } from "@/features/playground/use-generate-form"

export function applyJobParams(record: JobRecord): void {
  const store = useGenerateForm.getState()
  store.setPrompt(record.prompt)
  store.setNegativePrompt(record.negative_prompt ?? "")
  // setWidth/setHeight re-derive the named size preset as a side effect.
  store.setWidth(record.width)
  store.setHeight(record.height)
  store.setSteps(record.steps)
  // The sampler is deterministic for a fixed seed: pin it.
  store.setSeedRandom(false)
  store.setSeed(record.seed)
}
