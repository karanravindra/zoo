import assert from "node:assert/strict"
import { test } from "node:test"

import { evenTicks, niceTicks } from "../src/lib/chart.ts"

test("count ticks are round whole numbers that reach the largest count", () => {
  assert.deepEqual(niceTicks(24), [0, 10, 20, 30])
  assert.deepEqual(niceTicks(100), [0, 25, 50, 75, 100])
  assert.deepEqual(niceTicks(7), [0, 2, 4, 6, 8])
  assert.deepEqual(niceTicks(1), [0, 1])
  assert.deepEqual(niceTicks(10_200), [0, 5000, 10_000, 15_000])
})

test("nothing to count still has an axis", () => {
  assert.deepEqual(niceTicks(0), [0, 1])
  assert.deepEqual(niceTicks(Number.NaN), [0, 1])
})

test("the top tick is never below the largest count", () => {
  for (const max of [1, 2, 3, 9, 11, 49, 51, 99, 101, 999, 12345])
    assert.ok(niceTicks(max).at(-1)! >= max, String(max))
})

test("x ticks run from the low end of the range to the high end", () => {
  assert.deepEqual(evenTicks(0, 1, 5), [0, 0.25, 0.5, 0.75, 1])
  assert.deepEqual(evenTicks(2, 2), [2])
})
