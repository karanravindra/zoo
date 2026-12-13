import {
  CopyIcon,
  PlayIcon,
  PlusIcon,
  RefreshCwIcon,
  SaveIcon,
  SquareIcon,
  Trash2Icon,
} from "lucide-react"
import { useCallback, useEffect, useMemo, useRef, useState } from "react"

import { oneOf, usePersisted } from "@/hooks/usePersisted"

import { Pick } from "@/components/Pick"
import { Alert, AlertDescription, AlertTitle } from "@/components/ui/alert"
import { Button } from "@/components/ui/button"
import {
  Card,
  CardContent,
  CardDescription,
  CardHeader,
  CardTitle,
} from "@/components/ui/card"
import { Field, FieldDescription, FieldLabel } from "@/components/ui/field"
import { Input } from "@/components/ui/input"
import { Progress } from "@/components/ui/progress"
import { Slider } from "@/components/ui/slider"
import { Spinner } from "@/components/ui/spinner"
import { Switch } from "@/components/ui/switch"
import { ToggleGroup, ToggleGroupItem } from "@/components/ui/toggle-group"
import { api, type Decision, type OllamaModels } from "@/lib/api"
import {
  estimateSeconds,
  newQuestion,
  NAME,
  starter,
  toApi,
  toDraft,
  type DraftQuestion,
} from "@/lib/decisions"
import { fmtDuration } from "@/lib/format"
import { useApp } from "@/store"
import { DecisionEditor } from "./DecisionEditor"
import { DecisionResults } from "./DecisionResults"

const message = (e: unknown) => (e instanceof Error ? e.message : String(e))

/** Decision models: a local model (served by Ollama) answers typed questions about each item, and the answers become
 * columns to color, filter and tag by. */
const isNameOrNull = (v: unknown) => v === null || typeof v === "string"
const isSavedTarget = oneOf("sample", "all") // "ids" needs a selection, which a reload clears

export function DecisionsPanel() {
  const { name, meta, job, notify } = useApp()
  const image = meta?.modality === "image"
  const [ollama, setOllama] = useState<OllamaModels | null>(null)
  // The decision model (an image dataset needs one that can see, so it is kept apart) and the open decision persist.
  const [model, setModel] = usePersisted(
    `decisions.model.${image ? "image" : "text"}`,
    ""
  )
  const [decisions, setDecisions] = useState<Decision[]>([])
  // Which decision is open (null: the first saved one, or a new one if there are none), and the edits made to it. The
  // editor shows the saved questions until an edit is made, so nothing has to be reset when the choice changes.
  const [current, setCurrent] = usePersisted<string | null>(
    `decisions.open:${name}`,
    null,
    isNameOrNull
  )
  const [edit, setEdit] = useState<{
    for: string
    name: string
    questions: DraftQuestion[]
  } | null>(null)
  const [busy, setBusy] = useState(false)
  const [confirm, setConfirm] = useState<"clear" | "delete" | null>(null)

  // "" is a new decision; a saved name that no longer exists falls back to the first one.
  const exists = current === "" || decisions.some((d) => d.name === current)
  const selected = (exists ? current : null) ?? decisions[0]?.name ?? ""
  const saved = decisions.find((d) => d.name === selected)
  const locked = !!saved && saved.n_scored > 0
  const fresh = useMemo(() => starter(meta?.modality), [meta?.modality])
  const base = useMemo(
    () =>
      saved
        ? Object.entries(saved.questions).map(([n, q]) => toDraft(n, q))
        : fresh,
    [saved, fresh]
  )
  const draftName = edit?.for === selected ? edit.name : selected
  const draft = edit?.for === selected ? edit.questions : base
  const setDraft = (questions: DraftQuestion[]) =>
    setEdit({ for: selected, name: draftName, questions })
  const setDraftName = (n: string) =>
    setEdit({ for: selected, name: n, questions: draft })

  const loadOllama = useCallback(() => {
    api
      .ollama()
      .then((o) => {
        setOllama(o)
        // An image dataset needs a model that can see.
        const usable = (x: OllamaModels["models"][number]) =>
          x.decision && (!image || x.vision)
        setModel((m) =>
          o.models.some((x) => x.name === m && usable(x))
            ? m
            : (o.models.find(usable)?.name ?? "")
        )
      })
      .catch(() => {})
  }, [image, setModel])
  useEffect(loadOllama, [loadOllama])

  const loadDecisions = useCallback(async () => {
    try {
      setDecisions(await api.decisions(name))
    } catch (e) {
      notify("error", "Could not load the decisions", message(e))
    }
  }, [name, notify])
  useEffect(() => {
    let live = true
    api
      .decisions(name)
      .then((d) => live && setDecisions(d))
      .catch(
        (e) =>
          live && notify("error", "Could not load the decisions", message(e))
      )
    return () => {
      live = false
    }
  }, [name, notify])

  // Results are saved as a run goes, so refresh the counts while one is running and once more when it ends.
  const running = job?.state === "running" && job.dataset === name
  const wasRunning = useRef(false)
  useEffect(() => {
    if (running) {
      wasRunning.current = true
      const t = setInterval(() => void loadDecisions(), 4000)
      return () => clearInterval(t)
    }
    if (wasRunning.current) {
      wasRunning.current = false
      void loadDecisions()
    }
  }, [running, loadDecisions])

  const open = (which: string) => {
    setCurrent(which)
    setEdit(null)
    setConfirm(null)
  }

  const save = async () => {
    const n = draftName.trim()
    if (!NAME.test(n))
      return notify(
        "error",
        "Name the decision",
        "Start with a letter; letters, digits, - and _ only."
      )
    const c = toApi(draft)
    if (!c.ok) return notify("error", "Check the questions", c.error)
    setBusy(true)
    try {
      await api.saveDecision(name, n, c.questions)
      await loadDecisions()
      setCurrent(n)
      setEdit(null)
      notify("success", `Saved ${n}`)
    } catch (e) {
      notify("error", "Could not save", message(e))
    } finally {
      setBusy(false)
    }
  }

  const duplicate = () => {
    setCurrent("")
    setEdit({
      for: "",
      name: `${draftName}-copy`,
      questions: draft.map((q) => ({ ...q, key: newQuestion().key })),
    })
  }

  const remove = async (what: "clear" | "delete") => {
    if (confirm !== what) {
      setConfirm(what)
      setTimeout(() => setConfirm((c) => (c === what ? null : c)), 4000)
      return
    }
    setConfirm(null)
    try {
      if (what === "clear") await api.clearResults(name, selected)
      else await api.deleteDecision(name, selected)
      await loadDecisions()
      if (what === "delete") open("")
      notify(
        "success",
        what === "clear" ? "Results cleared" : "Decision deleted"
      )
    } catch (e) {
      notify("error", "Could not do that", message(e))
    }
  }

  const decisionModels =
    ollama?.models.filter((m) => m.decision && (!image || m.vision)) ?? []
  const blind = image && !!ollama?.models.some((m) => m.decision)
  return (
    <div className="flex flex-col gap-4">
      <p className="text-xs text-muted-foreground">
        A decision model reads each item and answers questions you write
        (yes/no, choose, rate) with probabilities, without writing text. Run one
        on a few hundred items, check it against your tags, then use its scores
        to select, color and tag, or train a probe on them to label the rest.
      </p>

      {ollama && !ollama.available && (
        <Alert variant="destructive">
          <AlertTitle>Cannot reach Ollama</AlertTitle>
          <AlertDescription>
            {ollama.host}: {ollama.error}. Start it with{" "}
            <code>ollama serve</code>.
            <Button
              variant="outline"
              size="xs"
              className="mt-2"
              onClick={loadOllama}
            >
              <RefreshCwIcon data-icon="inline-start" />
              Retry
            </Button>
          </AlertDescription>
        </Alert>
      )}
      {ollama?.available && decisionModels.length === 0 && (
        <Alert>
          <AlertTitle>
            {blind
              ? "No installed decision model can read images"
              : "No decision model installed"}
          </AlertTitle>
          <AlertDescription>
            {blind &&
              "Image items need a model with the vision capability (ollama show <model> lists it). "}
            Pull one, for example <code>ollama pull d3</code> (4B), then{" "}
            <Button variant="link" size="xs" onClick={loadOllama}>
              refresh
            </Button>
            . Models with the decision capability are listed at
            ollama.com/search?c=decision.
          </AlertDescription>
        </Alert>
      )}

      <div className="flex flex-wrap items-end gap-2">
        <Field className="w-44">
          <FieldLabel>Model</FieldLabel>
          <Pick
            value={model}
            onChange={setModel}
            options={decisionModels.map((m) => ({
              value: m.name,
              label: m.name,
            }))}
            placeholder="none installed"
          />
        </Field>
        <Field className="w-44">
          <FieldLabel>Decision</FieldLabel>
          <Pick
            value={selected}
            onChange={open}
            options={decisions.map((d) => ({
              value: d.name,
              label: d.n_scored
                ? `${d.name} (${d.n_scored.toLocaleString()} scored)`
                : d.name,
            }))}
            placeholder="new decision"
          />
        </Field>
        <Button variant="outline" onClick={() => open("")}>
          <PlusIcon data-icon="inline-start" />
          New
        </Button>
      </div>

      <Card size="sm">
        <CardHeader>
          <CardTitle>{selected || "New decision"}</CardTitle>
          <CardDescription>
            {locked
              ? `${saved.n_scored.toLocaleString()} items are scored with these questions, so they are read-only. Duplicate to change them, or clear the results.`
              : "Write the questions the model should answer about each item."}
          </CardDescription>
        </CardHeader>
        <CardContent className="flex flex-col gap-3">
          {!selected && (
            <Field>
              <FieldLabel htmlFor="decision-name">Decision name</FieldLabel>
              <Input
                id="decision-name"
                value={draftName}
                onChange={(e) => setDraftName(e.target.value)}
                placeholder="e.g. edu"
              />
            </Field>
          )}
          <DecisionEditor
            questions={draft}
            onChange={setDraft}
            locked={locked}
          />
          <div className="flex flex-wrap gap-1.5">
            {!locked && (
              <Button onClick={save} disabled={busy}>
                {busy ? (
                  <Spinner data-icon="inline-start" />
                ) : (
                  <SaveIcon data-icon="inline-start" />
                )}
                Save
              </Button>
            )}
            {selected && (
              <Button variant="outline" onClick={duplicate}>
                <CopyIcon data-icon="inline-start" />
                Duplicate
              </Button>
            )}
            {locked && (
              <Button variant="destructive" onClick={() => remove("clear")}>
                {confirm === "clear" ? "Click again to clear" : "Clear results"}
              </Button>
            )}
            {selected && (
              <Button variant="ghost" onClick={() => remove("delete")}>
                <Trash2Icon data-icon="inline-start" />
                {confirm === "delete" ? "Click again to delete" : "Delete"}
              </Button>
            )}
          </div>
        </CardContent>
      </Card>

      {saved && (
        <RunCard
          decision={saved}
          model={model}
          ready={!!ollama?.available && !!model}
          onStarted={loadDecisions}
        />
      )}
      {saved && <DecisionResults decision={saved} />}
    </div>
  )
}

function RunCard({
  decision,
  model,
  ready,
  onStarted,
}: {
  decision: Decision
  model: string
  ready: boolean
  onStarted: () => void
}) {
  const { name, meta, selection, job, notify } = useApp()
  const [target, setTarget] = usePersisted<"ids" | "sample" | "all">(
    "decisions.target",
    "sample",
    isSavedTarget
  )
  const [sample, setSample] = usePersisted("decisions.sample", "100")
  const [maxChars, setMaxChars] = usePersisted("decisions.maxChars", 2000)
  const [maxSide, setMaxSide] = usePersisted("decisions.maxSide", 512)
  const [skip, setSkip] = usePersisted("decisions.skip", true)
  const [starting, setStarting] = useState(false)

  if (!meta) return null
  const image = meta.modality === "image"

  const nQuestions = Object.keys(decision.questions).length
  const count =
    target === "ids"
      ? selection.length
      : target === "sample"
        ? Math.min(Number(sample) || 0, meta.n)
        : meta.n
  // Measured for text only; what an image costs depends on the model, so none is guessed.
  const seconds = image ? null : estimateSeconds(count, nQuestions, maxChars)
  const mine = job && job.dataset === name && job.decision === decision.name
  const running = job?.state === "running"

  const start = async () => {
    setStarting(true)
    try {
      await api.runDecision(name, decision.name, {
        model,
        max_chars: maxChars,
        max_side: image ? maxSide : undefined,
        target,
        ids: target === "ids" ? selection : undefined,
        n: target === "sample" ? Number(sample) || 100 : undefined,
        skip_done: skip,
      })
      onStarted()
    } catch (e) {
      notify("error", "Could not start the run", message(e))
    } finally {
      setStarting(false)
    }
  }

  return (
    <Card size="sm">
      <CardHeader>
        <CardTitle>Run on the items</CardTitle>
        <CardDescription>
          Every question is a full pass over the item, and parallel requests do
          not help, so cost grows with items × questions ×{" "}
          {image ? "image size" : "length"}.
        </CardDescription>
      </CardHeader>
      <CardContent className="flex flex-col gap-3">
        <Field>
          <FieldLabel>Which items</FieldLabel>
          <ToggleGroup
            variant="outline"
            size="sm"
            value={[target]}
            onValueChange={(v) => v[0] && setTarget(v[0] as typeof target)}
          >
            <ToggleGroupItem value="ids" disabled={selection.length === 0}>
              Selection ({selection.length.toLocaleString()})
            </ToggleGroupItem>
            <ToggleGroupItem value="sample">Random sample</ToggleGroupItem>
            <ToggleGroupItem value="all">
              All ({meta.n.toLocaleString()})
            </ToggleGroupItem>
          </ToggleGroup>
        </Field>
        {target === "sample" && (
          <Field className="w-28">
            <FieldLabel htmlFor="sample-n">Sample size</FieldLabel>
            <Input
              id="sample-n"
              inputMode="numeric"
              value={sample}
              onChange={(e) => setSample(e.target.value)}
            />
          </Field>
        )}
        {image ? (
          <Field>
            <FieldLabel>
              Shrink each image to {maxSide.toLocaleString()} px on its longer
              side
            </FieldLabel>
            <Slider
              value={[maxSide]}
              min={256}
              max={1024}
              step={64}
              onValueChange={(v) => setMaxSide(Array.isArray(v) ? v[0] : v)}
              aria-label="Longest side of the image sent"
            />
            <FieldDescription>
              Fewer pixels should be faster (not measured yet), more pixels show
              finer detail. Only the picture is sent, never the item&apos;s
              labels.
            </FieldDescription>
          </Field>
        ) : (
          <Field>
            <FieldLabel>
              Read the first {maxChars.toLocaleString()} characters of each
            </FieldLabel>
            <Slider
              value={[maxChars]}
              min={500}
              max={8000}
              step={250}
              onValueChange={(v) => setMaxChars(Array.isArray(v) ? v[0] : v)}
              aria-label="Characters read per item"
            />
            <FieldDescription>
              Time grows with length (about 1 s per question at 1,500
              characters; a 8,000-token text took 27 s in a test). Only the
              first part of a long text is sent.
            </FieldDescription>
          </Field>
        )}
        <Field orientation="horizontal" className="items-center">
          <Switch id="skip" checked={skip} onCheckedChange={setSkip} />
          <FieldLabel htmlFor="skip">
            Skip items this decision already scored
          </FieldLabel>
        </Field>

        <p className="text-sm">
          Up to <strong>{count.toLocaleString()}</strong> items × {nQuestions}{" "}
          question{nQuestions === 1 ? "" : "s"}
          {seconds === null ? (
            <span className="text-muted-foreground">
              . The time per image is not known yet: run 20 to 50 first, and the
              live estimate below takes over.
            </span>
          ) : (
            <>
              {" "}
              ≈ <strong>{fmtDuration(seconds)}</strong>
              <span className="text-muted-foreground">
                {" "}
                (a rough guess from d3 on an M-series Mac; the live estimate
                below replaces it)
              </span>
            </>
          )}
        </p>
        {seconds !== null && seconds > 30 * 60 && (
          <Alert>
            <AlertTitle>That is a long run</AlertTitle>
            <AlertDescription>
              Try a few hundred items first, check them against your tags below,
              and let a probe extend the decisions to the rest. You can cancel
              at any time and keep what was scored.
            </AlertDescription>
          </Alert>
        )}

        <div className="flex flex-wrap items-center gap-1.5">
          <Button
            onClick={start}
            disabled={!ready || starting || running || count === 0}
          >
            {starting ? (
              <Spinner data-icon="inline-start" />
            ) : (
              <PlayIcon data-icon="inline-start" />
            )}
            Run
          </Button>
          {running && job && (
            <Button
              variant="destructive"
              onClick={() =>
                api
                  .cancelJob(job.id)
                  .catch((e) => notify("error", "Could not cancel", message(e)))
              }
            >
              <SquareIcon data-icon="inline-start" />
              Cancel
            </Button>
          )}
          {running && !mine && job && (
            <span className="text-xs text-muted-foreground">
              A run of {job.decision} is going.
            </span>
          )}
        </div>

        {job && job.dataset === name && (
          <div className="flex flex-col gap-1.5">
            <Progress value={job.total ? (job.done / job.total) * 100 : 0} />
            <p className="text-xs text-muted-foreground tabular-nums">
              {job.decision} · {job.model} · {job.done.toLocaleString()} /{" "}
              {job.total.toLocaleString()}
              {job.state === "running" &&
                job.eta_seconds !== null &&
                ` · about ${fmtDuration(job.eta_seconds)} left`}
              {job.state !== "running" && ` · ${job.state}`}
              {job.failed > 0 && ` · ${job.failed} failed`}
            </p>
            {job.error && (
              <Alert variant="destructive">
                <AlertDescription>{job.error}</AlertDescription>
              </Alert>
            )}
          </div>
        )}
      </CardContent>
    </Card>
  )
}
