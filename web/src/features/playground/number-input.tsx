import * as React from "react"
import { useState } from "react"

import { Input } from "@/components/ui/input"

interface NumberInputProps
  extends Omit<React.ComponentProps<"input">, "value" | "onChange"> {
  value: number
  onValueChange: (value: number) => void
}

/**
 * Numeric input that lets the user type freely while keeping the bound store
 * value numeric.
 *
 * Display model: while the user edits, the raw draft text is shown; when not
 * editing, the store value renders directly — so slider drags and preset
 * clicks show up without any synchronization effect. Keystrokes commit as
 * soon as they parse; an unusable draft (empty field, garbage) simply never
 * touched the store, so it snaps back on blur. Range/multiple-of-32 mistakes
 * stay in the store deliberately — flagging them is the validation's job.
 */
export function NumberInput({
  value,
  onValueChange,
  className,
  ...props
}: NumberInputProps) {
  const [draft, setDraft] = useState<string | null>(null)
  const shown = draft ?? String(value)

  const commit = (raw: string): void => {
    const trimmed = raw.trim()
    if (trimmed.length === 0) return
    const parsed = Number(trimmed)
    if (Number.isFinite(parsed)) onValueChange(parsed)
  }

  return (
    <Input
      type="number"
      inputMode="numeric"
      {...props}
      className={className}
      value={shown}
      onChange={(event) => {
        setDraft(event.target.value)
        commit(event.target.value)
      }}
      onBlur={() => setDraft(null)}
    />
  )
}
