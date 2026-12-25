import { FilterIcon, ShapesIcon } from "lucide-react"
import { useState } from "react"

import { oneOf, usePersisted } from "@/hooks/usePersisted"

import { Pick } from "@/components/Pick"
import { Button } from "@/components/ui/button"
import {
  Card,
  CardContent,
  CardDescription,
  CardHeader,
  CardTitle,
} from "@/components/ui/card"
import { Checkbox } from "@/components/ui/checkbox"
import { Field, FieldDescription, FieldLabel } from "@/components/ui/field"
import { Input } from "@/components/ui/input"
import { Slider } from "@/components/ui/slider"
import { Spinner } from "@/components/ui/spinner"
import { ToggleGroup, ToggleGroupItem } from "@/components/ui/toggle-group"
import { api, type ColumnData } from "@/lib/api"
import { combine, matchIds, type Combine, type Filter } from "@/lib/filters"
import { fmtNumber } from "@/lib/format"
import { useApp } from "@/store"

const message = (e: unknown) => (e instanceof Error ? e.message : String(e))
const MIN_ITEMS = 15 // the server's smallest layout

interface FilterState {
  key: string
  data: ColumnData | null
  keep: number[] // category indices ticked
  min: string
  max: string
  loading: boolean
}
const NO_FILTER: FilterState = {
  key: "",
  data: null,
  keep: [],
  min: "",
  max: "",
  loading: false,
}

const number = (s: string) =>
  s.trim() === "" || Number.isNaN(Number(s)) ? null : Number(s)

/** Two ways to see the same data differently: filter it down to a selection, and fit layouts (UMAP, PCA or a tour,
 * with chosen settings) of the selection, of an earlier layout's items, or of everything. Every filter makes a selection, and every
 * layout is fit on a list of ids, so the two chain: filter, fit, select inside the layout, fit again. */
const isCombine = oneOf("replace", "add", "subtract", "within")

export function ProjectPanel() {
  const {
    name,
    meta,
    model,
    selection,
    setSelection,
    zoom,
    fitLayout,
    fitting,
    projection,
    setProjection,
    notify,
  } = useApp()
  const [f, setF] = useState<FilterState>(NO_FILTER)
  const [mode, setMode] = usePersisted<Combine>(
    "project.mode",
    "replace",
    isCombine
  )
  const [scope, setScope] = useState<"selection" | "layout" | "all">(
    "selection"
  )

  const pickColumn = (key: string) => {
    setF({ ...NO_FILTER, key, loading: !!key })
    if (!key) return
    api
      .column(name, key)
      .then((data) =>
        setF((cur) =>
          cur.key === key ? { ...cur, data, loading: false } : cur
        )
      )
      .catch((e) => {
        setF((cur) => (cur.key === key ? { ...cur, loading: false } : cur))
        notify("error", `Cannot load ${key}`, message(e))
      })
  }

  const filter: Filter | null = !f.data
    ? null
    : f.data.kind === "category"
      ? { kind: "category", keep: f.keep }
      : { kind: "number", min: number(f.min), max: number(f.max) }
  const matches = f.data && filter ? matchIds(f.data, filter) : []
  const result = combine(selection, matches, mode)
  const toggle = (i: number, on: boolean) =>
    setF({
      ...f,
      keep: on ? [...f.keep, i] : f.keep.filter((k) => k !== i),
    })

  const n = meta?.n ?? 0
  const scopeCount =
    scope === "selection"
      ? selection.length
      : scope === "layout"
        ? (zoom?.ids.length ?? 0)
        : n
  const scopeIds = () =>
    scope === "selection"
      ? selection
      : scope === "layout"
        ? (zoom?.ids ?? [])
        : Array.from({ length: n }, (_, i) => i)

  return (
    <div className="flex flex-col gap-4">
      <p className="text-xs text-muted-foreground">
        See the same data from other angles. Filter by a column to make a
        selection, then fit a layout of it: UMAP, PCA or a tour, on a chosen
        embedding, with settings you set. Layouts stay as tabs under the plot,
        so you can flip between them to compare; select inside one and fit again
        to go deeper.
      </p>

      <Card size="sm">
        <CardHeader>
          <CardTitle>Filter by a column</CardTitle>
          <CardDescription>
            The result becomes the selection. Tags, decision scores and probe
            classes also have their own Select buttons in their panels.
          </CardDescription>
        </CardHeader>
        <CardContent className="flex flex-col gap-3">
          <Field>
            <FieldLabel>Column</FieldLabel>
            <Pick
              value={f.key}
              onChange={pickColumn}
              options={(meta?.columns ?? []).map((c) => ({
                value: c.key,
                label: c.key,
                group: c.group,
              }))}
              placeholder="Choose a column"
            />
          </Field>

          {f.loading && (
            <span className="flex items-center gap-2 text-xs text-muted-foreground">
              <Spinner /> Loading {f.key}
            </span>
          )}

          {f.data?.kind === "category" && (
            <Field>
              <FieldLabel>Keep items whose value is</FieldLabel>
              <div className="flex max-h-48 flex-col gap-0.5 overflow-y-auto rounded-md border p-1.5">
                {f.data.categories.map((c, i) => (
                  <label
                    key={c}
                    className="flex cursor-pointer items-center gap-2 rounded px-1 py-0.5 text-xs hover:bg-muted"
                  >
                    <Checkbox
                      checked={f.keep.includes(i)}
                      onCheckedChange={(v) => toggle(i, !!v)}
                    />
                    <span className="min-w-0 flex-1 truncate">{c}</span>
                    <span className="text-muted-foreground tabular-nums">
                      {f.data?.kind === "category" &&
                        f.data.counts[i].toLocaleString()}
                    </span>
                  </label>
                ))}
              </div>
            </Field>
          )}

          {f.data?.kind === "number" && (
            <div className="flex gap-2">
              <Field>
                <FieldLabel htmlFor="filter-min">From</FieldLabel>
                <Input
                  id="filter-min"
                  inputMode="decimal"
                  value={f.min}
                  placeholder={fmtNumber(f.data.min, 2)}
                  onChange={(e) => setF({ ...f, min: e.target.value })}
                />
              </Field>
              <Field>
                <FieldLabel htmlFor="filter-max">To</FieldLabel>
                <Input
                  id="filter-max"
                  inputMode="decimal"
                  value={f.max}
                  placeholder={fmtNumber(f.data.max, 2)}
                  onChange={(e) => setF({ ...f, max: e.target.value })}
                />
              </Field>
            </div>
          )}

          {f.data && (
            <>
              <Field>
                <FieldLabel>Combine with the selection</FieldLabel>
                <ToggleGroup
                  variant="outline"
                  size="sm"
                  value={[mode]}
                  onValueChange={(v) => v[0] && setMode(v[0] as Combine)}
                >
                  <ToggleGroupItem value="replace">Replace</ToggleGroupItem>
                  <ToggleGroupItem value="add">Add</ToggleGroupItem>
                  <ToggleGroupItem value="subtract">Remove</ToggleGroupItem>
                  <ToggleGroupItem value="within">Within</ToggleGroupItem>
                </ToggleGroup>
                <FieldDescription>
                  Within keeps only the matches already selected, which chains
                  one filter after another (style, then genre).
                </FieldDescription>
              </Field>
              <div className="flex flex-wrap items-center gap-2">
                <Button
                  size="sm"
                  onClick={() => {
                    setSelection(result)
                    notify(
                      "info",
                      `${result.length.toLocaleString()} selected`,
                      `${matches.length.toLocaleString()} items match ${f.key}`
                    )
                  }}
                >
                  <FilterIcon data-icon="inline-start" />
                  Select
                </Button>
                <span className="text-xs text-muted-foreground tabular-nums">
                  {matches.length.toLocaleString()} match; the selection would
                  be {result.length.toLocaleString()}
                </span>
              </div>
            </>
          )}
        </CardContent>
      </Card>

      <Card size="sm">
        <CardHeader>
          <CardTitle>Fit a layout</CardTitle>
          <CardDescription>
            A new 2-D layout fit on just those items; the earlier ones stay.
          </CardDescription>
        </CardHeader>
        <CardContent className="flex flex-col gap-3">
          <Field>
            <FieldLabel>Items</FieldLabel>
            <ToggleGroup
              variant="outline"
              size="sm"
              value={[scope]}
              onValueChange={(v) => v[0] && setScope(v[0] as typeof scope)}
            >
              <ToggleGroupItem value="selection">
                Selection ({selection.length.toLocaleString()})
              </ToggleGroupItem>
              <ToggleGroupItem value="layout" disabled={!zoom}>
                Shown layout ({(zoom?.ids.length ?? 0).toLocaleString()})
              </ToggleGroupItem>
              <ToggleGroupItem value="all">
                Everything ({n.toLocaleString()})
              </ToggleGroupItem>
            </ToggleGroup>
            <FieldDescription>
              The shown layout refits the same items with new settings.
            </FieldDescription>
          </Field>

          <Field>
            <FieldLabel>Method</FieldLabel>
            <ToggleGroup
              variant="outline"
              size="sm"
              value={[projection.method]}
              onValueChange={(v) =>
                v[0] &&
                setProjection({
                  ...projection,
                  method: v[0] as typeof projection.method,
                })
              }
            >
              <ToggleGroupItem value="umap">UMAP</ToggleGroupItem>
              <ToggleGroupItem value="pca">PCA</ToggleGroupItem>
              <ToggleGroupItem value="tour">Tour</ToggleGroupItem>
            </ToggleGroup>
            <FieldDescription>
              UMAP keeps who is near whom; PCA is the straight-line view of the
              biggest differences; a tour turns through the top 8 principal
              components, two at a time.
            </FieldDescription>
          </Field>

          <Field>
            <FieldLabel>Embedding</FieldLabel>
            <Pick
              value={projection.model || model}
              onChange={(m) => setProjection({ ...projection, model: m })}
              options={(meta?.models ?? []).map((m) => ({
                value: m,
                label: m,
              }))}
              placeholder="Choose"
            />
          </Field>

          {projection.method === "umap" && (
            <>
              <Field>
                <FieldLabel>
                  Neighbors: {projection.nNeighbors} (small = fine local
                  clusters, large = the broad picture)
                </FieldLabel>
                <Slider
                  value={[projection.nNeighbors]}
                  min={5}
                  max={100}
                  step={1}
                  onValueChange={(v) =>
                    setProjection({
                      ...projection,
                      nNeighbors: Array.isArray(v) ? v[0] : v,
                    })
                  }
                  aria-label="UMAP neighbors"
                />
              </Field>
              <Field>
                <FieldLabel>
                  Minimum distance: {projection.minDist.toFixed(2)} (0 = tight
                  clumps, higher = spread out)
                </FieldLabel>
                <Slider
                  value={[projection.minDist]}
                  min={0}
                  max={0.9}
                  step={0.05}
                  onValueChange={(v) =>
                    setProjection({
                      ...projection,
                      minDist: Array.isArray(v) ? v[0] : v,
                    })
                  }
                  aria-label="UMAP minimum distance"
                />
              </Field>
              <Field>
                <FieldLabel htmlFor="seed">Seed</FieldLabel>
                <Input
                  id="seed"
                  className="w-28"
                  inputMode="numeric"
                  value={projection.seed}
                  onChange={(e) =>
                    setProjection({
                      ...projection,
                      seed: Math.max(
                        0,
                        Math.floor(Number(e.target.value)) || 0
                      ),
                    })
                  }
                />
                <FieldDescription>
                  Another seed is another arrangement of the same data.
                </FieldDescription>
              </Field>
            </>
          )}

          <div className="flex flex-wrap items-center gap-2">
            <Button
              onClick={() => fitLayout(scopeIds())}
              disabled={!!fitting || scopeCount < MIN_ITEMS}
            >
              {fitting ? (
                <Spinner data-icon="inline-start" />
              ) : (
                <ShapesIcon data-icon="inline-start" />
              )}
              Fit layout
            </Button>
            <span className="text-xs text-muted-foreground">
              {scopeCount < MIN_ITEMS
                ? `Needs at least ${MIN_ITEMS} items.`
                : projection.method === "umap"
                  ? "UMAP runs on one thread: about half a minute for 8,000 items on this Mac, less for fewer. One of everything is cached."
                  : "Instant."}
            </span>
          </div>
          <p className="text-xs text-muted-foreground">
            Layouts live in this page: a reload loses them.
          </p>
        </CardContent>
      </Card>
    </div>
  )
}
