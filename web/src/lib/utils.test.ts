import { describe, expect, it } from "vitest"

import { cn } from "./utils"

describe("cn", () => {
  it("joins class names and drops falsy conditionals", () => {
    // Expression (not a literal) so the test exercises the runtime path.
    const empty: string[] = []
    expect(cn("a", empty.length > 0 && "b", null, undefined, "c")).toBe("a c")
  })

  it("resolves tailwind conflicts, keeping the last class", () => {
    expect(cn("px-2", "px-4")).toBe("px-4")
  })

  it("keeps non-conflicting classes from every input", () => {
    expect(cn("px-2 py-1", "px-4")).toBe("py-1 px-4")
  })

  it("merges conditional shadcn-style expressions", () => {
    const active = true
    expect(cn("rounded-md", active && "bg-muted", !active && "bg-primary")).toBe(
      "rounded-md bg-muted",
    )
  })

  it("returns an empty string for no inputs", () => {
    expect(cn()).toBe("")
  })
})
