/** Round axis ticks for a count axis: 0, then whole numbers in steps of 1, 2, 2.5 or 5 times a power of ten, up to the
 * first tick at or above `max`. `niceTicks(24)` is 0, 10, 20, 30 and `niceTicks(100)` is 0, 25, 50, 75, 100. */
export function niceTicks(max: number, target = 4): number[] {
  if (!(max > 0)) return [0, 1]
  const raw = max / target
  let step = 1
  search: for (let k = 0; k < 15; k++) {
    for (const m of [1, 2, 2.5, 5]) {
      const s = m * 10 ** k
      if (Number.isInteger(s) && s >= raw) {
        step = s
        break search
      }
    }
  }
  const ticks = [0]
  while (ticks[ticks.length - 1] < max)
    ticks.push(ticks[ticks.length - 1] + step)
  return ticks
}

/** `n` evenly spaced values from `lo` to `hi`, both included (the x axis of a histogram). */
export function evenTicks(lo: number, hi: number, n = 5): number[] {
  if (n < 2 || hi <= lo) return [lo]
  return Array.from({ length: n }, (_, i) => lo + ((hi - lo) * i) / (n - 1))
}
