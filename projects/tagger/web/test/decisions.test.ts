import assert from "node:assert/strict"
import { test } from "node:test"

import {
  estimateSeconds,
  newQuestion,
  starter,
  toApi,
  toDraft,
} from "../src/lib/decisions.ts"

test("the starter question converts to a valid yes/no", () => {
  const r = toApi(starter())
  assert.ok(r.ok)
  assert.equal(r.questions.educational.type, "noul")
  assert.deepEqual(r.questions.educational.criteria, {})
})

test("a choice round-trips through the draft", () => {
  const q = {
    type: "choice" as const,
    instructions: "Which?",
    criteria: { a: "the first", b: "the second" },
  }
  const r = toApi([toDraft("pick", q)])
  assert.ok(r.ok)
  assert.deepEqual(r.questions.pick, q)
})

test("a score round-trips and keeps its order", () => {
  const q = {
    type: "score" as const,
    instructions: "How good?",
    criteria: ["bad", "fine", "great"],
  }
  const r = toApi([toDraft("quality", q)])
  assert.ok(r.ok)
  assert.deepEqual(r.questions.quality.criteria, ["bad", "fine", "great"])
})

test("mistakes are reported rather than sent", () => {
  const bad = (draft: ReturnType<typeof newQuestion>) => {
    const r = toApi([draft])
    assert.equal(r.ok, false)
    return r.ok ? "" : r.error
  }
  assert.match(
    bad({ ...newQuestion("noul"), name: "1x", instructions: "q" }),
    /name must start/
  )
  assert.match(
    bad({ ...newQuestion("noul"), name: "x", instructions: " " }),
    /write the question/
  )
  assert.match(
    bad({ ...newQuestion("choice"), name: "x", instructions: "q" }),
    /at least two options/
  )
  assert.match(
    bad({ ...newQuestion("score"), name: "x", instructions: "q" }),
    /at least two levels/
  )
  const same = {
    ...newQuestion("choice"),
    name: "x",
    instructions: "q",
    options: [
      { name: "a", desc: "1" },
      { name: "a", desc: "2" },
    ],
  }
  assert.match(bad(same), /must differ/)
  assert.equal(toApi([]).ok, false)
  const dup = { ...newQuestion("noul"), name: "x", instructions: "q" }
  assert.equal(toApi([dup, dup]).ok, false)
})

test("the estimate follows what was measured with d3", () => {
  // 1,500 characters, one question: about 1 s
  assert.ok(Math.abs(estimateSeconds(1, 1, 1500) - 0.975) < 0.01)
  // 10,000 items, 3 questions at 1,500 characters: hours, which is why a run defaults to a sample
  assert.ok(estimateSeconds(10000, 3, 1500) > 6 * 3600)
})

test("the starter question fits the kind of item", () => {
  assert.match(starter("image")[0].instructions, /image/)
  assert.match(starter("text")[0].instructions, /text/)
  assert.match(starter()[0].instructions, /text/)
})
