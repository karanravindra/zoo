import assert from "node:assert/strict"
import { test } from "node:test"

import { tourAxes, tourExtent, tourFrame, tourLabel } from "../src/lib/tour.ts"

// 8 components of 8 points, each point 1 on its own component: a frame's x and y are then the axes' basis vectors.
const basis = Array.from({ length: 8 }, (_, c) =>
  Float32Array.from({ length: 8 }, (_, n) => (n === c ? 1 : 0))
)
const dot = (a: Float32Array, b: Float32Array) =>
  a.reduce((sum, v, i) => sum + v * b[i], 0)
const close = (a: number, b: number) => assert.ok(Math.abs(a - b) < 1e-6)

test("the tour visits every neighbouring pair of components and closes", () => {
  const planes = Array.from({ length: 8 }, (_, i) =>
    tourAxes(8, i)
      .toSorted((a, b) => a - b)
      .join()
  )
  assert.deepEqual(planes, [
    "0,1",
    "1,2",
    "2,3",
    "3,4",
    "4,5",
    "5,6",
    "6,7",
    "0,7",
  ])
  for (let i = 0; i < 8; i++) {
    const [a, b] = [tourAxes(8, i), tourAxes(8, i + 1)]
    assert.equal(Number(a[0] !== b[0]) + Number(a[1] !== b[1]), 1)
  }
  assert.deepEqual(tourAxes(8, 8), tourAxes(8, 0))
})

test("every frame is an orthonormal projection, with no jump between steps", () => {
  for (let t = 0; t <= 8; t += 0.125) {
    const { x, y } = tourFrame(basis, t)
    close(dot(x, x), 1)
    close(dot(y, y), 1)
    close(dot(x, y), 0)
    const later = tourFrame(basis, t + 1e-7)
    close(dot(x, later.x), 1)
    close(dot(y, later.y), 1)
  }
})

test("a frame on a whole step is the two components themselves", () => {
  const { x, y } = tourFrame(basis, 1)
  assert.deepEqual([...x], [...basis[2]])
  assert.deepEqual([...y], [...basis[1]])
  assert.notEqual(x, basis[2]) // a copy: the plot redraws when the arrays change
})

test("the label names the axes, and the one that is turning", () => {
  assert.equal(tourLabel(8, 0), "PC1 × PC2")
  assert.equal(tourLabel(8, 0.5), "PC1→PC3 × PC2")
  assert.equal(tourLabel(8, 1.5), "PC3 × PC2→PC4")
  assert.equal(tourLabel(8, 8), "PC1 × PC2")
})

test("the extent holds every frame, also mid-turn", () => {
  assert.equal(tourExtent([Float32Array.of(0, 0), Float32Array.of(0, 0)]), 1)
  // one point far out on PC1 and PC3: x turns from one to the other and passes 5, beyond either coordinate
  const pcs = [3, 0, 4, 0].map((v) => Float32Array.of(v))
  close(tourExtent(pcs), 5)
  for (let t = 0; t <= 4; t += 0.01) {
    const { x, y } = tourFrame(pcs, t)
    assert.ok(Math.max(Math.abs(x[0]), Math.abs(y[0])) <= 5 + 1e-6)
  }
})
