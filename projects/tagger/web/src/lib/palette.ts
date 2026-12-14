// Colors for the plots. Categorical colors are Tableau's ten (readable on light and dark backgrounds), then a
// golden-angle hue walk; "missing" style categories are gray so they recede. Numbers use a viridis ramp.

import type { ColumnData } from "./api"

const CATEGORICAL = [
  "#4e79a7", "#f28e2b", "#e15759", "#76b7b2", "#59a14f",
  "#edc948", "#b07aa1", "#ff9da7", "#9c755f", "#17becf",
] // prettier-ignore
const NEUTRAL = "#9ca3af"
const NEUTRAL_LABELS = new Set([
  "untagged",
  "(missing)",
  "(other)",
  "(no model)",
])
const VIRIDIS = [
  "#440154",
  "#472d7b",
  "#3b528b",
  "#2c728e",
  "#21918c",
  "#28ae80",
  "#5ec962",
  "#addc30",
  "#fde725",
]
export const RAMP_STEPS = 64
export const MISSING = 255 // the palette index of a point with no value
export const DEFAULT_COLOR = "#4e79a7"

export interface Encoded {
  idx: Uint8Array // palette index per point (MISSING = no value)
  palette: string[]
  legend: { label: string; color: string; count: number; index: number }[] // categories only
  range: [number, number] | null // numbers only
}

function lerp(a: string, b: string, t: number): string {
  const pa = [1, 3, 5].map((i) => parseInt(a.slice(i, i + 2), 16))
  const pb = [1, 3, 5].map((i) => parseInt(b.slice(i, i + 2), 16))
  return `rgb(${pa.map((v, i) => Math.round(v + (pb[i] - v) * t)).join(",")})`
}

/** Viridis, minus the end that would melt into the page: its near-black purple is 1.3:1 against the dark background and
 * its yellow 1.3:1 against the light one, so each theme drops the end it cannot show. */
export function ramp(steps = RAMP_STEPS, dark = false): string[] {
  const [from, to] = dark ? [0.28, 1] : [0, 0.78]
  return Array.from({ length: steps }, (_, i) => {
    const pos = (from + (i / (steps - 1)) * (to - from)) * (VIRIDIS.length - 1)
    const lo = Math.min(Math.floor(pos), VIRIDIS.length - 2)
    return lerp(VIRIDIS[lo], VIRIDIS[lo + 1], pos - lo)
  })
}

function categoryColor(label: string, i: number): string {
  if (NEUTRAL_LABELS.has(label)) return NEUTRAL
  if (i < CATEGORICAL.length) return CATEGORICAL[i]
  return `hsl(${(i * 137.508) % 360} 55% 55%)`
}

/** Turn a column (or no column) into a palette index per point. */
export function encode(
  column: ColumnData | null,
  n: number,
  dark = false
): Encoded {
  if (!column)
    return {
      idx: new Uint8Array(n),
      palette: [DEFAULT_COLOR],
      legend: [],
      range: null,
    }
  if (column.kind === "category") {
    // Colors go to the categories in order, skipping the neutral ones so real classes keep the strong colors.
    let next = 0
    const palette = column.categories.map((c) =>
      categoryColor(c, NEUTRAL_LABELS.has(c) ? 0 : next++)
    )
    return {
      idx: Uint8Array.from(column.codes),
      palette,
      legend: column.categories.map((label, index) => ({
        label,
        color: palette[index],
        count: column.counts[index],
        index,
      })),
      range: null,
    }
  }
  const idx = new Uint8Array(n)
  const lo = column.min ?? 0
  const span = (column.max ?? 1) - lo || 1
  column.values.forEach((v, i) => {
    idx[i] =
      v === null || Number.isNaN(v)
        ? MISSING
        : Math.min(RAMP_STEPS - 1, Math.floor(((v - lo) / span) * RAMP_STEPS))
  })
  return {
    idx,
    palette: ramp(RAMP_STEPS, dark),
    legend: [],
    range: [lo, lo + span],
  }
}

export function colorOf(enc: Encoded, i: number): string {
  const k = enc.idx[i]
  return k === MISSING ? NEUTRAL : (enc.palette[k] ?? NEUTRAL)
}
