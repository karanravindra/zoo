import type { TagCount } from "@/lib/api"

/** What renaming `old` to what was typed would do: nothing, a plain rename, or a merge into a tag that exists. */
export type RenameCheck =
  | { kind: "same" }
  | { kind: "rename"; name: string }
  | { kind: "merge"; name: string; into: number }

export function checkRename(
  tags: TagCount[],
  old: string,
  typed: string
): RenameCheck {
  const name = typed.trim()
  if (!name || name === old) return { kind: "same" }
  const other = tags.find((t) => t.tag === name)
  return other
    ? { kind: "merge", name, into: other.count }
    : { kind: "rename", name }
}
