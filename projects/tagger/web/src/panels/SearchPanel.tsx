import { LocateFixedIcon, SearchIcon } from "lucide-react"
import { useState } from "react"

import { ItemCard } from "@/components/ItemCard"
import { ItemDialog } from "@/components/ItemDialog"
import { Button } from "@/components/ui/button"
import { Field, FieldDescription, FieldLabel } from "@/components/ui/field"
import { Input } from "@/components/ui/input"
import { Slider } from "@/components/ui/slider"
import { Spinner } from "@/components/ui/spinner"
import { useItems } from "@/hooks/useItems"
import { usePersisted } from "@/hooks/usePersisted"
import { api } from "@/lib/api"
import { useApp } from "@/store"

const SHOWN = 60

interface Result {
  name: string
  model: string
  queries: string[]
  ids: number[]
  sims: number[]
}

/** Text search over the image embedding being viewed: the query goes through that model's text tower (same space as
 * the images), and the best k items become the selection. */
export function SearchPanel() {
  const { name, meta, model, tags, setSelection, notify } = useApp()
  const [text, setText] = useState("")
  const [k, setK] = usePersisted("search.k", 48)
  const [busy, setBusy] = useState(false)
  const [res, setRes] = useState<Result | null>(null)
  const [open, setOpen] = useState<number | null>(null)
  const shown = res && res.name === name ? res : null
  const { items } = useItems(name, shown?.ids ?? [], tags, SHOWN)

  const supported =
    meta?.modality === "image" && (meta.text_models ?? []).includes(model)
  const why =
    meta?.modality !== "image"
      ? "Text search ranks images: this dataset's items are text."
      : `The ${model || "current"} embedding has no text tower (DINO, or a caption blend), so it cannot embed a query. Pick a SigLIP, CLIP or BioCLIP embedding in the top bar.`

  const search = async () => {
    const queries = text
      .split(/[;\n]/)
      .map((s) => s.trim())
      .filter(Boolean)
      .slice(0, 8)
    if (!queries.length) return notify("info", "Type something to search for")
    setBusy(true)
    try {
      const r = await api.search(name, model, queries, k)
      setRes({
        name,
        model: r.model,
        queries: r.queries,
        ids: r.ids,
        sims: r.sims,
      })
      setSelection(r.ids)
      notify(
        "success",
        `Selected the ${r.ids.length.toLocaleString()} best matches`,
        r.queries.join("; ")
      )
    } catch (e) {
      notify(
        "error",
        "Search failed",
        e instanceof Error ? e.message : String(e)
      )
    } finally {
      setBusy(false)
    }
  }

  const range = shown?.sims.length
    ? `${shown.sims[shown.sims.length - 1].toFixed(3)} to ${shown.sims[0].toFixed(3)}`
    : ""

  return (
    <div className="flex flex-col gap-4">
      <Field>
        <FieldLabel htmlFor="search-input">
          Search the images by text
        </FieldLabel>
        <div className="flex gap-1.5">
          <Input
            id="search-input"
            value={text}
            placeholder="a person wearing sunglasses"
            autoComplete="off"
            disabled={!supported}
            onChange={(e) => setText(e.target.value)}
            onKeyDown={(e) => {
              if (e.key === "Enter" && !busy) void search()
            }}
          />
          <Button
            onClick={search}
            disabled={!supported || busy || !text.trim()}
          >
            {busy ? (
              <Spinner data-icon="inline-start" />
            ) : (
              <SearchIcon data-icon="inline-start" />
            )}
            Search
          </Button>
        </div>
        <FieldDescription>
          {supported
            ? `Separate phrasings of one query with ";" (up to 8, averaged). The best ${k} become the selection. The first search loads the ${model} text tower on the CPU, which takes a while.`
            : why}
        </FieldDescription>
      </Field>

      <div className="flex w-48 items-center gap-2 text-xs text-muted-foreground">
        <Slider
          value={[k]}
          min={8}
          max={500}
          step={4}
          disabled={!supported}
          onValueChange={(v) => setK(Array.isArray(v) ? v[0] : v)}
          aria-label="Results"
        />
        <span className="w-8 tabular-nums">{k}</span>
      </div>

      {busy && (
        <p className="flex items-center gap-2 text-xs text-muted-foreground">
          <Spinner /> Embedding the query (the first one loads the model)...
        </p>
      )}

      {shown && (
        <>
          <div className="flex items-center justify-between gap-2">
            <span
              className="text-sm font-medium"
              title={`cosine similarity ${range}`}
            >
              {shown.ids.length} best for &ldquo;{shown.queries.join("; ")}
              &rdquo;
            </span>
            <Button
              size="xs"
              variant="outline"
              onClick={() => setSelection(shown.ids)}
            >
              <LocateFixedIcon data-icon="inline-start" />
              Select them
            </Button>
          </div>
          <p className="-mt-2 text-xs text-muted-foreground">
            Cosine similarity {range} ({shown.model}). Scores of a text query
            against images run low (SigLIP: roughly 0.0 to 0.2): read the
            ranking, not the number. Showing {Math.min(SHOWN, shown.ids.length)}
            .
          </p>
          <div className="grid grid-cols-2 gap-2">
            {items.map((it, i) => (
              <ItemCard
                key={it.id}
                item={it}
                caption={shown.sims[i]?.toFixed(3)}
                onOpen={() => setOpen(it.id)}
              />
            ))}
          </div>
        </>
      )}
      <ItemDialog id={open} onClose={() => setOpen(null)} />
    </div>
  )
}
