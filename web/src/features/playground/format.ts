/**
 * Byte formatting for the request preview (file sizes shown next to names).
 * Deliberately plain: "1.2 MB" style, ASCII units, no locale dependency.
 */
export function formatBytes(bytes: number): string {
  if (bytes < 1024) return `${bytes} B`
  const units = ["KB", "MB", "GB"] as const
  let value = bytes
  let unit = -1
  do {
    value /= 1024
    unit += 1
  } while (value >= 1024 && unit < units.length - 1)
  return `${value >= 100 ? Math.round(value) : Math.round(value * 10) / 10} ${units[unit]}`
}

/** Joins file names for rejection messages, capping the list for readability. */
export function summarizeNames(
  files: readonly { name: string }[],
  cap = 3,
): string {
  const names = files.map((file) => file.name)
  const shown = names.slice(0, cap)
  const rest = names.length - shown.length
  return rest > 0 ? `${shown.join(", ")}… (+${rest})` : shown.join(", ")
}
