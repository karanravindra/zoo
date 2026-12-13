// Turning "these categories" or "this range" of a column into item ids, and combining them with the selection. Pure
// functions over the column the page already holds (the `/column` data), so filtering needs no request.

import type { ColumnData } from "./api"

/** How the matches meet the current selection. `within` keeps only the matches that are already selected, which is how
 * one filter is chained after another (style AND genre). */
export type Combine = "replace" | "add" | "subtract" | "within"

export type Filter =
  | { kind: "category"; keep: number[] } // indices into the column's categories
  | { kind: "number"; min: number | null; max: number | null }

/** The ids (rows) of the column that pass the filter. A number filter skips the items with no value. */
export function matchIds(column: ColumnData, filter: Filter): number[] {
  const ids: number[] = []
  if (column.kind === "category" && filter.kind === "category") {
    const keep = new Set(filter.keep)
    column.codes.forEach((c, i) => {
      if (keep.has(c)) ids.push(i)
    })
  } else if (column.kind === "number" && filter.kind === "number") {
    column.values.forEach((v, i) => {
      if (v === null || Number.isNaN(v)) return
      if (filter.min !== null && v < filter.min) return
      if (filter.max !== null && v > filter.max) return
      ids.push(i)
    })
  }
  return ids
}

export function combine(
  current: number[],
  matches: number[],
  mode: Combine
): number[] {
  const inMatches = new Set(matches)
  const inCurrent = new Set(current)
  switch (mode) {
    case "replace":
      return matches
    case "add":
      return [...new Set([...current, ...matches])].sort((a, b) => a - b)
    case "subtract":
      return current.filter((i) => !inMatches.has(i))
    case "within":
      return matches.filter((i) => inCurrent.has(i))
  }
}
