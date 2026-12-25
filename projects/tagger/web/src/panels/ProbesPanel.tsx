import { BrainIcon, PaletteIcon, Trash2Icon } from "lucide-react"
import { useCallback, useEffect, useState } from "react"

import { usePersisted } from "@/hooks/usePersisted"

import { Pick } from "@/components/Pick"
import { Badge } from "@/components/ui/badge"
import { Button } from "@/components/ui/button"
import {
  Empty,
  EmptyDescription,
  EmptyHeader,
  EmptyTitle,
} from "@/components/ui/empty"
import {
  Field,
  FieldDescription,
  FieldGroup,
  FieldLabel,
} from "@/components/ui/field"
import { Input } from "@/components/ui/input"
import { Separator } from "@/components/ui/separator"
import { Spinner } from "@/components/ui/spinner"
import { Switch } from "@/components/ui/switch"
import {
  Table,
  TableBody,
  TableCell,
  TableHead,
  TableHeader,
  TableRow,
} from "@/components/ui/table"
import { api, type ProbesData } from "@/lib/api"
import { fmtNumber, fmtPercent } from "@/lib/format"
import { useApp } from "@/store"

const C_OPTIONS = ["0.1", "1", "10", "100", "1000"].map((v) => ({
  value: v,
  label: v,
}))

/** A probe: a task is a set of your tags used as classes; a logistic regression on the embedding learns to tell them apart. */
export function ProbesPanel() {
  const {
    name,
    model,
    tags,
    selection,
    setSelection,
    setTags,
    setColorKey,
    refreshMeta,
    refreshColor,
    colorKey,
    notify,
  } = useApp()
  const [tasks, setTasks] = useState<Record<string, string[]>>({})
  const [task, setTask] = usePersisted(`probes.task:${name}`, "")
  // The labels as they are now and the trained results, both from the server, so they are still here after a look at
  // another tab.
  const [probes, setProbes] = useState<{
    model: string
    data: ProbesData
  } | null>(null)
  const [trainedTick, setTrainedTick] = useState(0)
  const [taskName, setTaskName] = useState("")
  const [picked, setPicked] = useState<string[]>([])
  const [C, setC] = usePersisted("probes.C", "10")
  const [balanced, setBalanced] = usePersisted("probes.balanced", true)
  const [n, setN] = usePersisted("probes.n", "48")
  const [minConf, setMinConf] = usePersisted("probes.minConf", "0.9")
  const [clsPick, setClsPick] = useState("")
  const [busy, setBusy] = useState(false)

  const fail = useCallback(
    (title: string, e: unknown) =>
      notify("error", title, e instanceof Error ? e.message : String(e)),
    [notify]
  )

  useEffect(() => {
    api
      .tasks(name)
      .then((t) => {
        setTasks(t.tasks)
        setTask((cur) =>
          cur in t.tasks ? cur : (Object.keys(t.tasks)[0] ?? "")
        )
      })
      .catch((e) => fail("Could not load the tasks", e))
  }, [name, fail, setTask])

  useEffect(() => {
    if (!model) return
    let live = true
    api
      .probes(name, model)
      .then((data) => live && setProbes({ model, data }))
      .catch((e) => live && fail("Could not load the probes", e))
    return () => {
      live = false
    }
  }, [name, model, tags, tasks, trainedTick, fail])

  const current = probes?.model === model ? probes.data : null
  const result = current?.results[task]
  const labels = current?.labels[task]
  const cls =
    result && result.classes.includes(clsPick)
      ? clsPick
      : (result?.classes[0] ?? "")

  const saveTask = async () => {
    const t = taskName.trim()
    if (!t || picked.length < 2)
      return notify("info", "A task needs a name and at least two tags")
    try {
      setTasks(await api.saveTask(name, t, picked))
      setTask(t)
      setTaskName("")
      setPicked([])
    } catch (e) {
      fail("Could not save the task", e)
    }
  }

  const train = async (names: string[]) => {
    setBusy(true)
    const trained: string[] = []
    for (const t of names) {
      try {
        await api.train(name, { task: t, model, C: Number(C), balanced })
        trained.push(t)
      } catch (e) {
        fail(`Could not train ${t}`, e) // the other tasks still train
      }
    }
    setTrainedTick((v) => v + 1)
    try {
      if (trained.length) {
        await refreshMeta() // the prediction columns now exist
        if (trained.some((t) => colorKey.endsWith(`:${t}`))) refreshColor()
        if (names.length > 1)
          notify("success", `Trained ${trained.length} tasks`)
      }
    } catch (e) {
      fail("Could not refresh after training", e)
    } finally {
      setBusy(false)
    }
  }

  const selectBy = async (mode: "uncertain" | "class") => {
    try {
      const ids = await api.probeSelect(name, {
        task,
        model,
        mode,
        cls,
        n: Number(n) || 48,
        min_conf: Number(minConf) || 0.9,
      })
      setSelection(ids)
      if (!ids.length) notify("info", "No items match")
    } catch (e) {
      fail("Could not select", e)
    }
  }

  const accept = async () => {
    try {
      const r = await api.probeAccept(name, { task, model, ids: selection })
      setTags(r.tags)
      if (colorKey.startsWith("tag")) refreshColor()
      void refreshMeta()
      notify(
        r.tagged ? "success" : "info",
        r.tagged
          ? `Tagged ${r.tagged} items with the predictions`
          : "Nothing to accept",
        r.tagged
          ? "Train again to use them."
          : "Every selected item already has a tag in this task."
      )
    } catch (e) {
      fail("Could not accept the predictions", e)
    }
  }

  const taskList = Object.keys(tasks)
  return (
    <div className="flex flex-col gap-4">
      <p className="text-xs text-muted-foreground">
        A task is a set of your tags used as classes (<em>species</em> = lion,
        tiger, jaguar). Items with exactly one of them are the training set. For
        a yes/no attribute, tag both sides. Cross-validated accuracy is not an
        independent test if you tagged by lassoing clusters of this same
        embedding.
      </p>

      <FieldGroup>
        <Field>
          <FieldLabel htmlFor="task-name">New task</FieldLabel>
          <Input
            id="task-name"
            value={taskName}
            onChange={(e) => setTaskName(e.target.value)}
            placeholder="e.g. species"
          />
          {tags.length === 0 ? (
            <FieldDescription>
              Tag some items first; the tags become the classes.
            </FieldDescription>
          ) : (
            <div className="flex flex-wrap gap-1">
              {tags.map((t) => (
                <Badge
                  key={t.tag}
                  variant={picked.includes(t.tag) ? "default" : "outline"}
                  render={
                    <button
                      type="button"
                      onClick={() =>
                        setPicked((p) =>
                          p.includes(t.tag)
                            ? p.filter((x) => x !== t.tag)
                            : [...p, t.tag]
                        )
                      }
                    />
                  }
                >
                  {t.tag} · {t.count}
                </Badge>
              ))}
            </div>
          )}
          <Button
            size="sm"
            variant="outline"
            className="self-start"
            onClick={saveTask}
            disabled={!taskName.trim() || picked.length < 2}
          >
            Save task
          </Button>
        </Field>
      </FieldGroup>

      <Separator />

      {taskList.length === 0 ? (
        <Empty className="border border-dashed">
          <EmptyHeader>
            <EmptyTitle>No tasks yet</EmptyTitle>
            <EmptyDescription>
              Pick two or more tags above and save a task.
            </EmptyDescription>
          </EmptyHeader>
        </Empty>
      ) : (
        <>
          <div className="flex flex-wrap items-end gap-2">
            <Field className="w-40">
              <FieldLabel>Task</FieldLabel>
              <Pick
                value={task}
                onChange={setTask}
                options={taskList.map((t) => ({ value: t, label: t }))}
              />
            </Field>
            <Field className="w-24">
              <FieldLabel>C</FieldLabel>
              <Pick value={C} onChange={setC} options={C_OPTIONS} />
            </Field>
            <Field
              orientation="horizontal"
              className="w-auto items-center pb-1.5"
            >
              <Switch
                checked={balanced}
                onCheckedChange={setBalanced}
                id="balanced"
              />
              <FieldLabel htmlFor="balanced">Balance classes</FieldLabel>
            </Field>
          </div>
          {task && (
            <div className="flex flex-wrap items-center gap-1.5">
              {tasks[task]?.map((c) => (
                <Badge key={c} variant="secondary">
                  {c}
                  {labels ? ` · ${labels.counts[c] ?? 0}` : ""}
                </Badge>
              ))}
              <Button
                size="icon-xs"
                variant="ghost"
                aria-label="Delete task"
                onClick={async () => {
                  setTasks(await api.deleteTask(name, task))
                  setTask("")
                }}
              >
                <Trash2Icon />
              </Button>
            </div>
          )}
          {labels && (
            <p className="-mt-2 text-xs text-muted-foreground tabular-nums">
              {labels.unlabeled.toLocaleString()} unlabeled
              {labels.conflicts > 0 &&
                `; ${labels.conflicts.toLocaleString()} carry several of its tags and are left out`}
              .
            </p>
          )}
          <div className="flex flex-wrap gap-1.5">
            <Button
              onClick={() => train([task])}
              disabled={busy || !task || !model}
            >
              {busy ? (
                <Spinner data-icon="inline-start" />
              ) : (
                <BrainIcon data-icon="inline-start" />
              )}
              Train
            </Button>
            {taskList.length > 1 && (
              <Button
                variant="outline"
                onClick={() => train(taskList)}
                disabled={busy || !model}
              >
                Train all
              </Button>
            )}
            {result && (
              <Button
                variant="outline"
                onClick={() => setColorKey(`prediction:${task}`)}
              >
                <PaletteIcon data-icon="inline-start" />
                Color by prediction
              </Button>
            )}
          </div>
        </>
      )}

      {result && (
        <>
          <Separator />
          <p className="text-sm">
            Trained on{" "}
            <strong className="tabular-nums">
              {result.n.toLocaleString()}
            </strong>{" "}
            labeled items:{" "}
            {result.accuracy !== null ? (
              <strong>
                {fmtPercent(result.accuracy)} cross-validated accuracy (
                {result.folds}-fold)
              </strong>
            ) : (
              "no cross-validation (a class has a single example)"
            )}
            . Mean confidence on the {result.unlabeled.toLocaleString()}{" "}
            unlabeled: {fmtNumber(result.mean_confidence_unlabeled)}.
            {result.conflicts > 0 &&
              ` ${result.conflicts} carry several of its tags and are left out.`}
          </p>
          {result.report && (
            <Table>
              <TableHeader>
                <TableRow>
                  <TableHead>Class</TableHead>
                  <TableHead className="text-right">Precision</TableHead>
                  <TableHead className="text-right">Recall</TableHead>
                  <TableHead className="text-right">Examples</TableHead>
                </TableRow>
              </TableHeader>
              <TableBody>
                {result.report.map((r) => (
                  <TableRow key={r.value}>
                    <TableCell className="font-medium">{r.value}</TableCell>
                    <TableCell className="text-right tabular-nums">
                      {fmtNumber(r.precision)}
                    </TableCell>
                    <TableCell className="text-right tabular-nums">
                      {fmtNumber(r.recall)}
                    </TableCell>
                    <TableCell className="text-right tabular-nums">
                      {r.examples}
                    </TableCell>
                  </TableRow>
                ))}
              </TableBody>
            </Table>
          )}
          <p className="text-xs text-muted-foreground">
            Predicts for the unlabeled:{" "}
            {result.predicted_unlabeled
              .map((p) => `${p.predicted} ${p.items.toLocaleString()}`)
              .join(", ")}
          </p>

          <Separator />
          <p className="text-sm font-medium">Pick what to label next</p>
          <p className="-mt-2 text-xs text-muted-foreground">
            The result becomes the selection: tag it in the Selection tab, or
            accept the predictions.
          </p>
          <div className="flex flex-wrap items-end gap-2">
            <Field className="w-20">
              <FieldLabel htmlFor="n-show">How many</FieldLabel>
              <Input
                id="n-show"
                inputMode="numeric"
                value={n}
                onChange={(e) => setN(e.target.value)}
              />
            </Field>
            <Button variant="outline" onClick={() => selectBy("uncertain")}>
              Select the most uncertain
            </Button>
          </div>
          <div className="flex flex-wrap items-end gap-2">
            <Field className="w-32">
              <FieldLabel>Predicted as</FieldLabel>
              <Pick
                value={cls}
                onChange={setClsPick}
                options={result.classes.map((c) => ({ value: c, label: c }))}
              />
            </Field>
            <Field className="w-24">
              <FieldLabel htmlFor="min-conf">Min confidence</FieldLabel>
              <Input
                id="min-conf"
                inputMode="decimal"
                value={minConf}
                onChange={(e) => setMinConf(e.target.value)}
              />
            </Field>
            <Button variant="outline" onClick={() => selectBy("class")}>
              Select confident
            </Button>
          </div>
          <Button
            variant="secondary"
            className="self-start"
            onClick={accept}
            disabled={selection.length === 0}
          >
            Accept predictions for the {selection.length.toLocaleString()}{" "}
            selected
          </Button>
        </>
      )}
    </div>
  )
}
