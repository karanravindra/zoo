// The little tour: a turn through the planes of consecutive principal components. From one plane to the next only one
// screen axis rotates, from one component to another, so every frame in between is a true (orthonormal) projection.
// The count of components must be even for the cycle to close that way (the server sends an even count).

/** The components on the x and y axes at whole step `step` of a tour over `k`: 1x2, 3x2, 3x4, 5x4, ... 1xk. */
export function tourAxes(k: number, step: number): [number, number] {
  const i = step % k
  return i % 2 === 0 ? [i, i + 1] : [(i + 1) % k, i]
}

/** The points at position `t` (in steps, wrapping round after `pcs.length`). `pcs[c][n]` is point n on component c. */
export function tourFrame(
  pcs: Float32Array[],
  t: number
): { x: Float32Array; y: Float32Array } {
  const k = pcs.length
  const step = Math.floor(t)
  const angle = ((t - step) * Math.PI) / 2
  const from = tourAxes(k, step)
  const to = tourAxes(k, step + 1)
  const [x, y] = [0, 1].map((axis) => {
    const a = pcs[from[axis]]
    const b = pcs[to[axis]]
    if (from[axis] === to[axis]) return a.slice()
    const c = Math.cos(angle)
    const s = Math.sin(angle)
    return a.map((v, i) => c * v + s * b[i])
  })
  return { x, y }
}

/** What is on the screen axes at `t`: "PC1 × PC2", or "PC1→PC3 × PC2" while x is turning. */
export function tourLabel(k: number, t: number): string {
  const step = Math.floor(t)
  const from = tourAxes(k, step)
  const to = tourAxes(k, step + 1)
  const turning = t > step
  return [0, 1]
    .map((axis) =>
      turning && from[axis] !== to[axis]
        ? `PC${from[axis] + 1}→PC${to[axis] + 1}`
        : `PC${from[axis] + 1}`
    )
    .join(" × ")
}

/** How far from the origin a point gets on either screen axis over the whole tour: a fixed half-width for the plot, so
 * it does not rescale as it turns. A turning axis shows cos·a + sin·b, which reaches hypot(a, b). */
export function tourExtent(pcs: Float32Array[]): number {
  const k = pcs.length
  let max = 0
  for (let step = 0; step < k; step++) {
    const from = tourAxes(k, step)
    const to = tourAxes(k, step + 1)
    for (let axis = 0; axis < 2; axis++) {
      const a = pcs[from[axis]]
      const b = pcs[to[axis]]
      const turns = from[axis] !== to[axis]
      for (let n = 0; n < a.length; n++)
        max = Math.max(max, turns ? Math.hypot(a[n], b[n]) : Math.abs(a[n]))
    }
  }
  return max || 1
}
