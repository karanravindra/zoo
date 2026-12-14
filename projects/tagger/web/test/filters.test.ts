import assert from "node:assert/strict"
import { test } from "node:test"

import type { ColumnData, ZoomData } from "../src/lib/api.ts"
import { combine, matchIds } from "../src/lib/filters.ts"
import { describeLayout, layoutTab } from "../src/lib/layouts.ts"

const style: ColumnData = {
  key: "style",
  kind: "category",
  categories: ["baroque", "cubism", "pop"],
  counts: [3, 2, 1],
  codes: [0, 1, 0, 2, 1, 0],
}
const score: ColumnData = {
  key: "q.score",
  kind: "number",
  values: [0.1, null, 0.5, Number.NaN, 0.9, 0.5],
  min: 0.1,
  max: 0.9,
}

test("a category filter keeps the items of the chosen categories", () => {
  assert.deepEqual(matchIds(style, { kind: "category", keep: [0] }), [0, 2, 5])
  assert.deepEqual(
    matchIds(style, { kind: "category", keep: [1, 2] }),
    [1, 3, 4]
  )
  assert.deepEqual(matchIds(style, { kind: "category", keep: [] }), [])
})

test("a number filter is inclusive and skips items with no value", () => {
  assert.deepEqual(
    matchIds(score, { kind: "number", min: 0.5, max: null }),
    [2, 4, 5]
  )
  assert.deepEqual(
    matchIds(score, { kind: "number", min: null, max: 0.5 }),
    [0, 2, 5]
  )
  assert.deepEqual(
    matchIds(score, { kind: "number", min: null, max: null }),
    [0, 2, 4, 5]
  )
})

test("a filter of the wrong kind for the column matches nothing", () => {
  assert.deepEqual(matchIds(style, { kind: "number", min: 0, max: 1 }), [])
  assert.deepEqual(matchIds(score, { kind: "category", keep: [0] }), [])
})

test("matches combine with the selection four ways", () => {
  const current = [1, 2, 3]
  const matches = [2, 3, 4, 5]
  assert.deepEqual(combine(current, matches, "replace"), [2, 3, 4, 5])
  assert.deepEqual(combine(current, matches, "add"), [1, 2, 3, 4, 5])
  assert.deepEqual(combine(current, matches, "subtract"), [1])
  assert.deepEqual(combine(current, matches, "within"), [2, 3])
  assert.deepEqual(combine([], matches, "within"), [])
})

test("a layout says how it was made", () => {
  const umap: ZoomData = {
    ids: [3, 4, 5],
    x: [0, 1, 2],
    y: [0, 1, 2],
    model: "siglip2-base-256-caption",
    method: "umap",
    n_neighbors: 15,
    min_dist: 0.1,
    seed: 2,
    seconds: 1.2,
  }
  assert.equal(
    describeLayout(umap),
    "3 items · UMAP, 15 neighbors, min dist 0.1, seed 2 · siglip2-base-256-caption"
  )
  assert.match(describeLayout({ ...umap, method: "pca" }), /PCA/)
  assert.equal(layoutTab({ key: "a", serial: 4, data: umap }), "4 · UMAP · 3")
})
