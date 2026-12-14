import { PaletteIcon } from "lucide-react"
import { useEffect, useState } from "react"

import { usePersisted } from "@/hooks/usePersisted"

import { Pick } from "@/components/Pick"
import { Button } from "@/components/ui/button"
import {
  Card,
  CardContent,
  CardDescription,
  CardHeader,
  CardTitle,
} from "@/components/ui/card"
import { Field, FieldLabel } from "@/components/ui/field"
import { Input } from "@/components/ui/input"
import { Switch } from "@/components/ui/switch"
import {
  Table,
  TableBody,
  TableCell,
  TableHead,
  TableHeader,
  TableRow,
} from "@/components/ui/table"
import {
  api,
  type ColumnStats,
  type Decision,
  type Evaluation,
} from "@/lib/api"
import { evenTicks, niceTicks } from "@/lib/chart"
import { fmtNumber } from "@/lib/format"
import { useApp } from "@/store"

const SHOWN_ANSWERS = 12
const AXIS = "text-[10px] text-muted-foreground tabular-nums"

/** The answers of a choice question, most common first: a bar per answer, labelled, on a count axis. Clicking a bar
 * calls `onPick` with its answer. */
function AnswerBars({
  bars,
  onPick,
}: {
  bars: { label: string; count: number }[]
  onPick?: (label: string) => void
}) {
  const shown = bars.slice(0, SHOWN_ANSWERS)
  const ticks = niceTicks(Math.max(1, ...shown.map((b) => b.count)))
  const top = ticks[ticks.length - 1]
  return (
    <div className="flex flex-col gap-1" role="img" aria-label="answers">
      {shown.map((b) => (
        <button
          key={b.label}
          type="button"
          title={`${b.label}: ${b.count.toLocaleString()}`}
          disabled={!onPick}
          onClick={() => onPick?.(b.label)}
          className="group grid grid-cols-[6.5rem_1fr] items-center gap-2 outline-none disabled:cursor-default"
        >
          <span className="truncate text-right text-xs">{b.label}</span>
          <span className="relative h-5 border-l">
            {ticks.slice(1).map((t) => (
              <span
                key={t}
                className="absolute inset-y-0 border-l border-dashed border-border/70"
                style={{ left: `${(t / top) * 100}%` }}
              />
            ))}
            <span
              className="absolute inset-y-0.5 left-0 rounded-r-sm bg-primary/70 group-hover:bg-primary group-focus-visible:bg-primary"
              style={{
                width: `${(b.count / top) * 100}%`,
                minWidth: b.count ? 2 : 0,
              }}
            />
            <span
              className="absolute top-1/2 ml-1 -translate-y-1/2 text-[11px] text-foreground tabular-nums"
              style={{ left: `${(b.count / top) * 100}%` }}
            >
              {b.count.toLocaleString()}
            </span>
          </span>
        </button>
      ))}
      <div className="grid grid-cols-[6.5rem_1fr] gap-2">
        <span />
        <span className="relative h-3 border-t">
          {ticks.map((t, i) => (
            <span
              key={t}
              className={`absolute top-0.5 ${AXIS} ${i === 0 ? "" : i === ticks.length - 1 ? "-translate-x-full" : "-translate-x-1/2"}`}
              style={{ left: `${(t / top) * 100}%` }}
            >
              {t.toLocaleString()}
            </span>
          ))}
        </span>
      </div>
      <p className="pl-[7.25rem] text-center text-[11px] text-muted-foreground">
        items
        {bars.length > shown.length &&
          ` · ${bars.length - shown.length} more answers not shown`}
      </p>
    </div>
  )
}

/** The scores of a number question: how many items fall in each bin of its range, on a count axis, with the range
 * along the bottom. */
function Histogram({
  bars,
  range,
  xTitle,
}: {
  bars: { label: string; count: number }[]
  range?: [number, number]
  xTitle: string
}) {
  const ticks = niceTicks(Math.max(1, ...bars.map((b) => b.count)))
  const top = ticks[ticks.length - 1]
  const xs = range ? evenTicks(range[0], range[1], 5) : []
  return (
    <div className="flex flex-col gap-0.5" role="img" aria-label={xTitle}>
      <span className={`${AXIS} pl-9`}>items</span>
      <div className="flex">
        <div className="relative h-28 w-9 shrink-0">
          {ticks.map((t) => (
            <span
              key={t}
              className={`absolute right-1.5 translate-y-1/2 ${AXIS}`}
              style={{ bottom: `${(t / top) * 100}%` }}
            >
              {t.toLocaleString()}
            </span>
          ))}
        </div>
        <div className="relative h-28 flex-1 border-b border-l">
          {ticks.slice(1).map((t) => (
            <span
              key={t}
              className="absolute inset-x-0 border-t border-dashed border-border/70"
              style={{ bottom: `${(t / top) * 100}%` }}
            />
          ))}
          <div className="absolute inset-0 flex items-end gap-px">
            {bars.map((b) => (
              <span
                key={b.label}
                title={`from ${b.label}: ${b.count.toLocaleString()} items`}
                className="flex-1 rounded-t-sm bg-primary/70 hover:bg-primary"
                style={{
                  height: `${(b.count / top) * 100}%`,
                  minHeight: b.count ? 2 : 0,
                }}
              />
            ))}
          </div>
        </div>
      </div>
      <div className="relative ml-9 h-4">
        {xs.map((x, i) => (
          <span
            key={i}
            className={`absolute top-0.5 ${AXIS} ${i === 0 ? "" : i === xs.length - 1 ? "-translate-x-full" : "-translate-x-1/2"}`}
            style={{ left: `${(i / (xs.length - 1)) * 100}%` }}
          >
            {fmtNumber(x)}
          </span>
        ))}
      </div>
      <p className="pl-9 text-center text-[11px] text-muted-foreground">
        {xTitle}
      </p>
    </div>
  )
}

/** What a decision's results look like, with the controls that turn them into a selection. */
export function DecisionResults({ decision }: { decision: Decision }) {
  const { name, selection, setSelection, setColorKey, notify, tags } = useApp()
  const [stats, setStats] = useState<ColumnStats[]>([])
  const [thresholds, setThresholds] = useState<Record<string, string>>({})
  const [top, setTop] = usePersisted("results.top", "50")
  const [within, setWithin] = usePersisted("results.within", false)
  const [evalCol, setEvalCol] = useState("")
  const [pos, setPos] = useState("")
  const [neg, setNeg] = useState("")
  const [evaluation, setEvaluation] = useState<Evaluation | null>(null)

  useEffect(() => {
    let live = true
    api
      .decisionStats(name, decision.name)
      .then((s) => live && setStats(s))
      .catch(() => {})
    return () => {
      live = false
    }
  }, [name, decision.name, decision.n_scored])

  const fail = (title: string) => (e: unknown) =>
    notify("error", title, e instanceof Error ? e.message : String(e))
  const among = within && selection.length > 0 ? selection : undefined

  const pickItems = async (body: Parameters<typeof api.decisionSelect>[1]) => {
    try {
      const r = await api.decisionSelect(name, { ...body, among })
      setSelection(r.ids)
      notify(
        "info",
        `Selected ${r.ids.length.toLocaleString()} items`,
        r.total > r.ids.length
          ? `of ${r.total.toLocaleString()} that match`
          : undefined
      )
    } catch (e) {
      fail("Could not select")(e)
    }
  }

  const numeric = stats.filter((s) => s.type !== "choice")
  const col = evalCol || numeric[0]?.key || ""
  const tagOptions = tags.map((t) => ({
    value: t.tag,
    label: `${t.tag} (${t.count})`,
  }))

  const evaluate = async () => {
    try {
      setEvaluation(
        await api.evaluate(name, { column: col, positive: pos, negative: neg })
      )
    } catch (e) {
      setEvaluation(null)
      fail("Could not evaluate")(e)
    }
  }

  if (decision.n_scored === 0) return null
  return (
    <div className="flex flex-col gap-3">
      <div className="flex items-center justify-between gap-2">
        <span className="text-sm font-medium">Results</span>
        <Field orientation="horizontal" className="w-auto items-center">
          <Switch
            id="within"
            checked={within}
            onCheckedChange={setWithin}
            disabled={selection.length === 0}
          />
          <FieldLabel htmlFor="within" className="text-xs font-normal">
            Only within the selection
          </FieldLabel>
        </Field>
      </div>

      {stats.map((s) => (
        <Card key={s.key} size="sm">
          <CardHeader>
            <CardTitle className="flex items-center justify-between gap-2">
              {s.question}
              <Button
                variant="outline"
                size="xs"
                onClick={() => setColorKey(s.key)}
              >
                <PaletteIcon data-icon="inline-start" />
                Color by
              </Button>
            </CardTitle>
            <CardDescription>
              {s.type === "noul" &&
                `Probability of yes · mean ${fmtNumber(s.mean)}`}
              {s.type === "score" &&
                `Expected level · mean ${fmtNumber(s.mean)}`}
              {s.type === "choice" && "Click a bar to select those items"}
            </CardDescription>
          </CardHeader>
          <CardContent className="flex flex-col gap-3">
            {s.type === "choice" ? (
              <AnswerBars
                bars={s.bars}
                onPick={(label) => pickItems({ column: s.key, equals: label })}
              />
            ) : (
              <Histogram
                bars={s.bars}
                range={s.range}
                xTitle={
                  s.type === "noul" ? "probability of yes" : "expected level"
                }
              />
            )}
            {s.type !== "choice" && s.range && (
              <>
                <div className="flex flex-wrap items-end gap-1.5">
                  <Field className="w-20">
                    <FieldLabel htmlFor={`t-${s.key}`}>Threshold</FieldLabel>
                    <Input
                      id={`t-${s.key}`}
                      inputMode="decimal"
                      value={
                        thresholds[s.key] ??
                        String((s.range[0] + s.range[1]) / 2)
                      }
                      onChange={(e) =>
                        setThresholds((t) => ({
                          ...t,
                          [s.key]: e.target.value,
                        }))
                      }
                    />
                  </Field>
                  <Button
                    variant="outline"
                    size="sm"
                    onClick={() =>
                      pickItems({
                        column: s.key,
                        min: Number(
                          thresholds[s.key] ?? (s.range![0] + s.range![1]) / 2
                        ),
                      })
                    }
                  >
                    Select ≥
                  </Button>
                  <Button
                    variant="outline"
                    size="sm"
                    onClick={() =>
                      pickItems({
                        column: s.key,
                        max:
                          Number(
                            thresholds[s.key] ?? (s.range![0] + s.range![1]) / 2
                          ) - 1e-6,
                      })
                    }
                  >
                    Select &lt;
                  </Button>
                  <Field className="w-16">
                    <FieldLabel htmlFor={`top-${s.key}`}>Top</FieldLabel>
                    <Input
                      id={`top-${s.key}`}
                      inputMode="numeric"
                      value={top}
                      onChange={(e) => setTop(e.target.value)}
                    />
                  </Field>
                  <Button
                    variant="outline"
                    size="sm"
                    onClick={() =>
                      pickItems({ column: s.key, top: Number(top) || 50 })
                    }
                  >
                    Select top
                  </Button>
                </div>
              </>
            )}
          </CardContent>
        </Card>
      ))}

      {numeric.length > 0 && (
        <Card size="sm">
          <CardHeader>
            <CardTitle>Check against your tags</CardTitle>
            <CardDescription>
              Pick a tag for the items that should score high and one for those
              that should score low. The table shows what each threshold would
              get right on the scored items that carry them.
            </CardDescription>
          </CardHeader>
          <CardContent className="flex flex-col gap-3">
            <div className="flex flex-wrap items-end gap-2">
              <Field className="w-36">
                <FieldLabel>Column</FieldLabel>
                <Pick
                  value={col}
                  onChange={setEvalCol}
                  options={numeric.map((s) => ({
                    value: s.key,
                    label: s.question,
                  }))}
                />
              </Field>
              <Field className="w-32">
                <FieldLabel>High tag</FieldLabel>
                <Pick
                  value={pos}
                  onChange={setPos}
                  options={tagOptions}
                  placeholder="tag"
                />
              </Field>
              <Field className="w-32">
                <FieldLabel>Low tag</FieldLabel>
                <Pick
                  value={neg}
                  onChange={setNeg}
                  options={tagOptions}
                  placeholder="tag"
                />
              </Field>
              <Button
                variant="outline"
                onClick={evaluate}
                disabled={!col || !pos || !neg || pos === neg}
              >
                Check
              </Button>
            </div>
            {evaluation && (
              <>
                <p className="text-sm">
                  AUC <strong>{fmtNumber(evaluation.auc, 3)}</strong> on{" "}
                  {evaluation.positives} high and {evaluation.negatives} low
                  items (0.5 is chance, 1 is a perfect split). Click a row to
                  use its threshold.
                </p>
                <Table>
                  <TableHeader>
                    <TableRow>
                      <TableHead>Threshold</TableHead>
                      <TableHead className="text-right">Precision</TableHead>
                      <TableHead className="text-right">Recall</TableHead>
                      <TableHead className="text-right">F1</TableHead>
                    </TableRow>
                  </TableHeader>
                  <TableBody>
                    {evaluation.curve.map((r) => (
                      <TableRow
                        key={r.threshold}
                        className="cursor-pointer"
                        onClick={() =>
                          setThresholds((t) => ({
                            ...t,
                            [evaluation.column]: r.threshold.toFixed(3),
                          }))
                        }
                      >
                        <TableCell className="tabular-nums">
                          {fmtNumber(r.threshold, 3)}
                        </TableCell>
                        <TableCell className="text-right tabular-nums">
                          {fmtNumber(r.precision)}
                        </TableCell>
                        <TableCell className="text-right tabular-nums">
                          {fmtNumber(r.recall)}
                        </TableCell>
                        <TableCell className="text-right tabular-nums">
                          {fmtNumber(r.f1)}
                        </TableCell>
                      </TableRow>
                    ))}
                  </TableBody>
                </Table>
              </>
            )}
          </CardContent>
        </Card>
      )}
    </div>
  )
}
