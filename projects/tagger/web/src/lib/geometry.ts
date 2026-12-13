// Selection geometry for the scatter plot. Pure functions, no imports, so `npm test` can run them under plain Node.

/** Whether (x, y) is inside the polygon `poly` given as a flat [x0, y0, x1, y1, ...] list (even-odd rule). */
export function pointInPolygon(
  x: number,
  y: number,
  poly: ArrayLike<number>
): boolean {
  let inside = false
  const n = poly.length / 2
  for (let i = 0, j = n - 1; i < n; j = i++) {
    const xi = poly[2 * i]
    const yi = poly[2 * i + 1]
    const xj = poly[2 * j]
    const yj = poly[2 * j + 1]
    if (yi > y !== yj > y && x < ((xj - xi) * (y - yi)) / (yj - yi) + xi)
      inside = !inside
  }
  return inside
}

/** Indices of the points (sx[i], sy[i]) inside the polygon. */
export function selectInPolygon(
  sx: ArrayLike<number>,
  sy: ArrayLike<number>,
  poly: ArrayLike<number>
): number[] {
  if (poly.length < 6) return []
  let x0 = Infinity
  let y0 = Infinity
  let x1 = -Infinity
  let y1 = -Infinity
  for (let i = 0; i < poly.length; i += 2) {
    x0 = Math.min(x0, poly[i])
    x1 = Math.max(x1, poly[i])
    y0 = Math.min(y0, poly[i + 1])
    y1 = Math.max(y1, poly[i + 1])
  }
  const out: number[] = []
  for (let i = 0; i < sx.length; i++) {
    const x = sx[i]
    const y = sy[i]
    if (x < x0 || x > x1 || y < y0 || y > y1) continue
    if (pointInPolygon(x, y, poly)) out.push(i)
  }
  return out
}

/** The corners of the rectangle between two screen points, as a polygon. */
export function rectPolygon(
  ax: number,
  ay: number,
  bx: number,
  by: number
): number[] {
  return [ax, ay, bx, ay, bx, by, ax, by]
}

/** The index of the point nearest (x, y) within `radius`, or -1. */
export function nearest(
  sx: ArrayLike<number>,
  sy: ArrayLike<number>,
  x: number,
  y: number,
  radius: number
): number {
  let best = -1
  let bestD = radius * radius
  for (let i = 0; i < sx.length; i++) {
    const dx = sx[i] - x
    const dy = sy[i] - y
    const d = dx * dx + dy * dy
    if (d <= bestD) {
      bestD = d
      best = i
    }
  }
  return best
}

/** Combine a new pick with the current selection: replace it, add to it, or subtract from it. */
export function combine(
  current: number[],
  picked: number[],
  mode: "replace" | "add" | "subtract"
): number[] {
  if (mode === "replace") return picked
  if (mode === "add") return [...new Set([...current, ...picked])]
  const drop = new Set(picked)
  return current.filter((i) => !drop.has(i))
}
