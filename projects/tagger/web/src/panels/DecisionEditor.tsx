import { PlusIcon, XIcon } from "lucide-react"

import { Button } from "@/components/ui/button"
import {
  Field,
  FieldDescription,
  FieldGroup,
  FieldLabel,
} from "@/components/ui/field"
import { Input } from "@/components/ui/input"
import { Textarea } from "@/components/ui/textarea"
import { ToggleGroup, ToggleGroupItem } from "@/components/ui/toggle-group"
import { newQuestion, type DraftQuestion } from "@/lib/decisions"
import type { QuestionType } from "@/lib/api"

const TYPES: { value: QuestionType; label: string; hint: string }[] = [
  {
    value: "noul",
    label: "Yes / no",
    hint: "The answer is the probability that it is true (0 to 1).",
  },
  {
    value: "choice",
    label: "Choice",
    hint: "One of several named options; the answer is the option and its confidence.",
  },
  {
    value: "score",
    label: "Score",
    hint: "A rating on an ordered scale, lowest first; the answer is the expected level (0 is the first).",
  },
]

/** The questions of a decision, editable. `locked` shows them read-only (results exist that depend on them). */
export function DecisionEditor({
  questions,
  onChange,
  locked,
}: {
  questions: DraftQuestion[]
  onChange: (questions: DraftQuestion[]) => void
  locked: boolean
}) {
  const update = (key: string, patch: Partial<DraftQuestion>) =>
    onChange(questions.map((q) => (q.key === key ? { ...q, ...patch } : q)))

  return (
    <div className="flex flex-col gap-3">
      {questions.map((q, n) => (
        <div key={q.key} className="flex flex-col gap-3 rounded-lg border p-3">
          <div className="flex items-start gap-2">
            <Field className="flex-1">
              <FieldLabel htmlFor={`${q.key}-name`}>
                Question {n + 1} name
              </FieldLabel>
              <Input
                id={`${q.key}-name`}
                value={q.name}
                disabled={locked}
                placeholder="e.g. educational"
                onChange={(e) => update(q.key, { name: e.target.value })}
              />
            </Field>
            {!locked && questions.length > 1 && (
              <Button
                variant="ghost"
                size="icon-sm"
                className="mt-6"
                aria-label={`Remove question ${n + 1}`}
                onClick={() =>
                  onChange(questions.filter((x) => x.key !== q.key))
                }
              >
                <XIcon />
              </Button>
            )}
          </div>

          <Field>
            <FieldLabel>Answer type</FieldLabel>
            <ToggleGroup
              variant="outline"
              size="sm"
              value={[q.type]}
              disabled={locked}
              onValueChange={(v) =>
                v[0] && update(q.key, { type: v[0] as QuestionType })
              }
            >
              {TYPES.map((t) => (
                <ToggleGroupItem key={t.value} value={t.value}>
                  {t.label}
                </ToggleGroupItem>
              ))}
            </ToggleGroup>
            <FieldDescription>
              {TYPES.find((t) => t.value === q.type)?.hint}
            </FieldDescription>
          </Field>

          <Field>
            <FieldLabel htmlFor={`${q.key}-ask`}>Question</FieldLabel>
            <Textarea
              id={`${q.key}-ask`}
              rows={2}
              value={q.instructions}
              disabled={locked}
              placeholder="Ask about the text, e.g. Would a teacher use this to teach a topic?"
              onChange={(e) => update(q.key, { instructions: e.target.value })}
            />
          </Field>

          {q.type === "noul" && (
            <FieldGroup className="gap-2">
              <Field>
                <FieldLabel htmlFor={`${q.key}-true`}>
                  What "yes" means (optional)
                </FieldLabel>
                <Input
                  id={`${q.key}-true`}
                  value={q.trueDesc}
                  disabled={locked}
                  onChange={(e) => update(q.key, { trueDesc: e.target.value })}
                />
              </Field>
              <Field>
                <FieldLabel htmlFor={`${q.key}-false`}>
                  What "no" means (optional)
                </FieldLabel>
                <Input
                  id={`${q.key}-false`}
                  value={q.falseDesc}
                  disabled={locked}
                  onChange={(e) => update(q.key, { falseDesc: e.target.value })}
                />
              </Field>
            </FieldGroup>
          )}

          {q.type === "choice" && (
            <Field>
              <FieldLabel>Options</FieldLabel>
              <div className="flex flex-col gap-1.5">
                {q.options.map((o, i) => (
                  <div key={i} className="flex gap-1.5">
                    <Input
                      className="w-28 shrink-0"
                      aria-label={`Option ${i + 1} name`}
                      placeholder="name"
                      value={o.name}
                      disabled={locked}
                      onChange={(e) =>
                        update(q.key, {
                          options: q.options.map((x, j) =>
                            j === i ? { ...x, name: e.target.value } : x
                          ),
                        })
                      }
                    />
                    <Input
                      aria-label={`Option ${i + 1} description`}
                      placeholder="what it means"
                      value={o.desc}
                      disabled={locked}
                      onChange={(e) =>
                        update(q.key, {
                          options: q.options.map((x, j) =>
                            j === i ? { ...x, desc: e.target.value } : x
                          ),
                        })
                      }
                    />
                    {!locked && q.options.length > 2 && (
                      <Button
                        variant="ghost"
                        size="icon"
                        aria-label={`Remove option ${i + 1}`}
                        onClick={() =>
                          update(q.key, {
                            options: q.options.filter((_, j) => j !== i),
                          })
                        }
                      >
                        <XIcon />
                      </Button>
                    )}
                  </div>
                ))}
              </div>
              {!locked && (
                <Button
                  variant="outline"
                  size="xs"
                  className="self-start"
                  onClick={() =>
                    update(q.key, {
                      options: [...q.options, { name: "", desc: "" }],
                    })
                  }
                >
                  <PlusIcon data-icon="inline-start" />
                  Option
                </Button>
              )}
              <FieldDescription>
                Add a "none" option if no listed answer may fit.
              </FieldDescription>
            </Field>
          )}

          {q.type === "score" && (
            <Field>
              <FieldLabel>Levels, lowest first</FieldLabel>
              <div className="flex flex-col gap-1.5">
                {q.levels.map((l, i) => (
                  <div key={i} className="flex items-center gap-1.5">
                    <span className="w-5 shrink-0 text-right text-xs text-muted-foreground tabular-nums">
                      {i}
                    </span>
                    <Input
                      aria-label={`Level ${i} description`}
                      placeholder="what this level means"
                      value={l}
                      disabled={locked}
                      onChange={(e) =>
                        update(q.key, {
                          levels: q.levels.map((x, j) =>
                            j === i ? e.target.value : x
                          ),
                        })
                      }
                    />
                    {!locked && q.levels.length > 2 && (
                      <Button
                        variant="ghost"
                        size="icon"
                        aria-label={`Remove level ${i}`}
                        onClick={() =>
                          update(q.key, {
                            levels: q.levels.filter((_, j) => j !== i),
                          })
                        }
                      >
                        <XIcon />
                      </Button>
                    )}
                  </div>
                ))}
              </div>
              {!locked && (
                <Button
                  variant="outline"
                  size="xs"
                  className="self-start"
                  onClick={() => update(q.key, { levels: [...q.levels, ""] })}
                >
                  <PlusIcon data-icon="inline-start" />
                  Level
                </Button>
              )}
            </Field>
          )}
        </div>
      ))}
      {!locked && (
        <Button
          variant="outline"
          size="sm"
          className="self-start"
          onClick={() => onChange([...questions, newQuestion()])}
        >
          <PlusIcon data-icon="inline-start" />
          Add question
        </Button>
      )}
    </div>
  )
}
