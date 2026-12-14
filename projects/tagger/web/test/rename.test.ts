import assert from "node:assert/strict"
import { test } from "node:test"

import { checkRename } from "../src/lib/rename.ts"

const tags = [
  { tag: "dog", count: 120 },
  { tag: "event:dog-show", count: 100 },
  { tag: "snow", count: 210 },
]

test("renaming to a new name is a plain rename, and the name is trimmed", () => {
  assert.deepEqual(checkRename(tags, "dog", "  subject:dog "), {
    kind: "rename",
    name: "subject:dog",
  })
})

test("an unchanged or empty name does nothing", () => {
  assert.deepEqual(checkRename(tags, "dog", "dog"), { kind: "same" })
  assert.deepEqual(checkRename(tags, "dog", " dog "), { kind: "same" })
  assert.deepEqual(checkRename(tags, "dog", "   "), { kind: "same" })
})

test("naming it after an existing tag is a merge, with that tag's size", () => {
  assert.deepEqual(checkRename(tags, "snow", "dog"), {
    kind: "merge",
    name: "dog",
    into: 120,
  })
})

test("names are matched exactly: case counts", () => {
  assert.deepEqual(checkRename(tags, "snow", "Dog"), {
    kind: "rename",
    name: "Dog",
  })
})
