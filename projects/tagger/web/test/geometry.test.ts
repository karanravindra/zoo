// Run with `npm test` (Node strips the types itself, so this needs no test framework).
import assert from "node:assert/strict"
import { test } from "node:test"

import {
  combine,
  nearest,
  pointInPolygon,
  rectPolygon,
  selectInPolygon,
} from "../src/lib/geometry.ts"

const square = [0, 0, 10, 0, 10, 10, 0, 10]

test("pointInPolygon", () => {
  assert.equal(pointInPolygon(5, 5, square), true)
  assert.equal(pointInPolygon(11, 5, square), false)
  assert.equal(pointInPolygon(-1, 5, square), false)
  // a concave "L": the notch is outside
  const ell = [0, 0, 10, 0, 10, 4, 4, 4, 4, 10, 0, 10]
  assert.equal(pointInPolygon(2, 8, ell), true)
  assert.equal(pointInPolygon(8, 2, ell), true)
  assert.equal(pointInPolygon(8, 8, ell), false)
})

test("selectInPolygon returns the indices of points inside", () => {
  const sx = [1, 5, 9, 12, 5]
  const sy = [1, 5, 9, 5, 12]
  assert.deepEqual(selectInPolygon(sx, sy, square), [0, 1, 2])
  assert.deepEqual(selectInPolygon(sx, sy, [0, 0, 10, 10]), []) // fewer than three vertices selects nothing
})

test("a box is a lasso with four corners, whichever way it is dragged", () => {
  const sx = [2, 6, 9]
  const sy = [2, 6, 9]
  assert.deepEqual(selectInPolygon(sx, sy, rectPolygon(1, 1, 7, 7)), [0, 1])
  assert.deepEqual(selectInPolygon(sx, sy, rectPolygon(7, 7, 1, 1)), [0, 1])
})

test("nearest finds the closest point within the radius", () => {
  const sx = [0, 10, 20]
  const sy = [0, 0, 0]
  assert.equal(nearest(sx, sy, 11, 1, 5), 1)
  assert.equal(nearest(sx, sy, 50, 50, 5), -1)
})

test("combine replaces, adds and subtracts", () => {
  assert.deepEqual(combine([1, 2], [3], "replace"), [3])
  assert.deepEqual(combine([1, 2], [2, 3], "add").sort(), [1, 2, 3])
  assert.deepEqual(combine([1, 2, 3], [2], "subtract"), [1, 3])
})
