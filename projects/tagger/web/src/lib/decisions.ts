// Drafts of a decision's questions, as the editor holds them, and their conversion to and from the API's shape.
// Pure (types only imported), so `npm test` can run it under Node.

import type { Modality, Question, QuestionType } from "./api"

export interface DraftQuestion {
  key: string // a stable React key, not sent
  name: string
  type: QuestionType
  instructions: string
  trueDesc: string // yes/no: optional descriptions of the two answers
  falseDesc: string
  options: { name: string; desc: string }[] // choice
  levels: string[] // score, lowest first
}

export const NAME = /^[A-Za-z][A-Za-z0-9_-]{0,39}$/
let counter = 0
const nextKey = () => `q${++counter}`

export function newQuestion(type: QuestionType = "noul"): DraftQuestion {
  return {
    key: nextKey(),
    name: "",
    type,
    instructions: "",
    trueDesc: "",
    falseDesc: "",
    options: [
      { name: "", desc: "" },
      { name: "", desc: "" },
    ],
    levels: ["", "", ""],
  }
}

/** A starting point worth running: is this text good teaching material? */
export function starter(modality?: Modality): DraftQuestion[] {
  const image = modality === "image"
  return [
    {
      ...newQuestion("noul"),
      name: image ? "has_person" : "educational",
      instructions: image
        ? "Is there a person in this image?"
        : "Would a teacher use this text to teach a student about a topic?",
    },
  ]
}

export function toDraft(name: string, q: Question): DraftQuestion {
  const d = {
    ...newQuestion(q.type),
    key: `saved-${name}`,
    name,
    instructions: q.instructions,
  }
  if (q.type === "noul") {
    const c = q.criteria as Record<string, string>
    d.trueDesc = c.true ?? ""
    d.falseDesc = c.false ?? ""
  } else if (q.type === "choice") {
    d.options = Object.entries(q.criteria as Record<string, string>).map(
      ([n, desc]) => ({ name: n, desc })
    )
  } else {
    d.levels = [...(q.criteria as string[])]
  }
  return d
}

export type Converted =
  | { ok: true; questions: Record<string, Question> }
  | { ok: false; error: string }

export function toApi(drafts: DraftQuestion[]): Converted {
  if (drafts.length === 0)
    return { ok: false, error: "Add at least one question." }
  const questions: Record<string, Question> = {}
  for (const d of drafts) {
    const label = d.name || "A question"
    if (!NAME.test(d.name))
      return {
        ok: false,
        error: `${label}: the name must start with a letter and use letters, digits, - or _.`,
      }
    if (d.name in questions)
      return { ok: false, error: `Two questions are called ${d.name}.` }
    if (!d.instructions.trim())
      return { ok: false, error: `${d.name}: write the question.` }
    if (d.type === "noul") {
      const criteria: Record<string, string> = {}
      if (d.trueDesc.trim()) criteria.true = d.trueDesc.trim()
      if (d.falseDesc.trim()) criteria.false = d.falseDesc.trim()
      questions[d.name] = {
        type: "noul",
        instructions: d.instructions.trim(),
        criteria,
      }
    } else if (d.type === "choice") {
      const names = d.options.map((o) => o.name.trim())
      if (
        d.options.length < 2 ||
        d.options.some((o) => !o.name.trim() || !o.desc.trim())
      )
        return {
          ok: false,
          error: `${d.name}: a choice needs at least two options, each with a name and a description.`,
        }
      if (new Set(names).size !== names.length)
        return { ok: false, error: `${d.name}: option names must differ.` }
      questions[d.name] = {
        type: "choice",
        instructions: d.instructions.trim(),
        criteria: Object.fromEntries(
          d.options.map((o) => [o.name.trim(), o.desc.trim()])
        ),
      }
    } else {
      if (d.levels.length < 2 || d.levels.some((l) => !l.trim()))
        return {
          ok: false,
          error: `${d.name}: a score needs at least two levels, each described.`,
        }
      questions[d.name] = {
        type: "score",
        instructions: d.instructions.trim(),
        criteria: d.levels.map((l) => l.trim()),
      }
    }
  }
  return { ok: true, questions }
}

/** Seconds a run will take, roughly. Each question is a full pass over the text: measured with d3 (4B) on an
 * M-series Mac at about 0.3 s plus 0.45 ms per character, per question, with parallel requests no faster. */
export function estimateSeconds(
  items: number,
  questions: number,
  maxChars: number
): number {
  return items * questions * (0.3 + 0.00045 * maxChars)
}
