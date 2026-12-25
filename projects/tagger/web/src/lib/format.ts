export function fmtDuration(seconds: number): string {
  if (!Number.isFinite(seconds) || seconds < 0) return "unknown"
  if (seconds < 90) return `${Math.max(1, Math.round(seconds))} s`
  const m = seconds / 60
  if (m < 90) return `${Math.round(m)} min`
  const h = m / 60
  return h < 48 ? `${h.toFixed(1)} h` : `${(h / 24).toFixed(1)} days`
}

export function fmtNumber(v: number | null | undefined, digits = 2): string {
  return v === null || v === undefined || Number.isNaN(v)
    ? "-"
    : v.toFixed(digits)
}

export function fmtPercent(v: number | null | undefined): string {
  return v === null || v === undefined ? "-" : `${(v * 100).toFixed(1)}%`
}

/** `quality.good` -> `good`; the decision's own name is shown elsewhere. */
export function questionOf(column: string): string {
  const i = column.indexOf(".")
  return i < 0 ? column : column.slice(i + 1)
}

/** The decision columns of an item as short chips: choices with their confidence, numbers to two places. */
export function scoreChips(
  scores: Record<string, number | string>
): { key: string; text: string }[] {
  return Object.entries(scores)
    .filter(([k]) => !k.endsWith(".conf"))
    .map(([k, v]) => {
      const conf = scores[`${k}.conf`]
      const value =
        typeof v === "number"
          ? v.toFixed(2)
          : `${v}${typeof conf === "number" ? ` (${conf.toFixed(2)})` : ""}`
      return { key: k, text: `${questionOf(k)} ${value}` }
    })
}

/** What the probes say of an item as short chips: `species: lion 0.93`. */
export function predictionChips(
  predictions: Record<string, { label: string; conf: number }>
): { key: string; text: string }[] {
  return Object.entries(predictions).map(([task, p]) => ({
    key: `prediction:${task}`,
    text: `${task}: ${p.label} ${p.conf.toFixed(2)}`,
  }))
}
