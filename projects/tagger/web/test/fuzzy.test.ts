import assert from "node:assert/strict"
import { test } from "node:test"

import { editDistance, fuzzyFilter } from "../src/lib/fuzzy.ts"

const tags = [
  "species:lion",
  "species:tiger",
  "species:snow-leopard",
  "order:canine",
  "order:feline",
  "color:orange",
  "animal",
]

test("a swap of neighbours is one edit", () => {
  assert.equal(editDistance("spceis", "species"), 2) // a missing letter and a swap
  assert.equal(editDistance("tigre", "tiger"), 1)
  assert.equal(editDistance("lion", "lion"), 0)
  assert.equal(editDistance("abcdef", "uvwxyz", 2), 3) // gave up: over the limit
})

test("an empty query keeps every name in its order", () => {
  assert.deepEqual(fuzzyFilter("", tags), tags)
  assert.deepEqual(fuzzyFilter("  ", tags), tags)
})

test("what is typed matches inside a name, the start of a name or word first", () => {
  assert.deepEqual(fuzzyFilter("spec", tags).slice(0, 3), tags.slice(0, 3))
  assert.deepEqual(fuzzyFilter("cani", tags), ["order:canine"])
  assert.equal(fuzzyFilter("leop", tags)[0], "species:snow-leopard") // a word of the name
  assert.equal(fuzzyFilter("animal", tags)[0], "animal") // the start beats a match inside
})

test("typos still find the tag", () => {
  assert.equal(fuzzyFilter("tigre", tags)[0], "species:tiger")
  assert.equal(fuzzyFilter("speceis:lion", tags)[0], "species:lion")
  assert.equal(fuzzyFilter("canien", tags)[0], "order:canine")
  assert.equal(fuzzyFilter("felin", tags)[0], "order:feline")
  assert.equal(fuzzyFilter("ornage", tags)[0], "color:orange")
  assert.equal(fuzzyFilter("snow leapord", tags)[0], "species:snow-leopard")
})

test("letters in order find a name that was abbreviated", () => {
  assert.deepEqual(fuzzyFilter("sptg", tags), ["species:tiger"])
})

test("short queries are not guessed at, and nonsense matches nothing", () => {
  assert.deepEqual(fuzzyFilter("xyz", tags), [])
  assert.deepEqual(fuzzyFilter("qqqqqq", tags), [])
  assert.deepEqual(fuzzyFilter("lin", tags), ["order:feline", "species:lion"]) // inside one name, then its letters in order
})

test("equally good names keep the order they came in", () => {
  assert.deepEqual(fuzzyFilter("species", tags).slice(0, 3), [
    "species:lion",
    "species:tiger",
    "species:snow-leopard",
  ])
})
