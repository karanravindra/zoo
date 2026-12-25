import {
  LocateFixedIcon,
  MinusIcon,
  PlusIcon,
  Undo2Icon,
  ScanSearchIcon,
  XIcon,
  ZoomInIcon,
} from "lucide-react"
import { useMemo, useRef, useState } from "react"

import { usePersisted } from "@/hooks/usePersisted"
import { fuzzyFilter } from "@/lib/fuzzy"

import { ItemCard } from "@/components/ItemCard"
import { ItemDialog } from "@/components/ItemDialog"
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
import {
  Autocomplete,
  AutocompleteContent,
  AutocompleteEmpty,
  AutocompleteInput,
  AutocompleteItem,
  AutocompleteList,
} from "@/components/ui/autocomplete"
import { Separator } from "@/components/ui/separator"
import { Slider } from "@/components/ui/slider"
import { Spinner } from "@/components/ui/spinner"
import { useItems } from "@/hooks/useItems"
import { api } from "@/lib/api"
import { useApp } from "@/store"

const SHOWN = 120
const EMPTY = new Set<number>()

export function SelectionPanel() {
  const {
    name,
    meta,
    model,
    selection,
    setSelection,
    tags,
    setTags,
    fitLayout,
    fitting,
    colorKey,
    refreshColor,
    refreshMeta,
    undoNext,
    notify,
  } = useApp()
  const [tag, setTag] = useState("")
  const highlighted = useRef<string | undefined>(undefined) // the suggestion the arrow keys are on, if any
  const tagCounts = new Map(tags.map((t) => [t.tag, t.count]))
  const tagNames = useMemo(() => tags.map((t) => t.tag), [tags])
  const [tickState, setTickState] = useState<{
    of: number[]
    ids: Set<number>
  }>({ of: [], ids: new Set() })
  const ticked = tickState.of === selection ? tickState.ids : EMPTY // ticks belong to the selection they were made in
  const [open, setOpen] = useState<number | null>(null)
  const [busy, setBusy] = useState<"tag" | "similar" | "undo" | null>(null)
  const [k, setK] = usePersisted("similar.k", 48)
  const [thumb, setThumb] = usePersisted("selection.thumb", 192)
  const [similar, setSimilar] = useState<{
    ids: number[]
    sims: number[]
  } | null>(null)
  const { items } = useItems(name, selection, tags, SHOWN)
  const similarItems = useItems(name, similar?.ids ?? [], tags, SHOWN)

  const fail = (title: string) => (e: unknown) =>
    notify("error", title, e instanceof Error ? e.message : String(e))

  const edit = async (op: "add" | "remove") => {
    const t = tag.trim()
    if (!t) return notify("info", "Type a tag name first")
    setBusy("tag")
    try {
      setTags(await api.editTags(name, selection, t, op))
      if (colorKey.startsWith("tag")) refreshColor()
      void refreshMeta() // a new facet (`species:` ...) is a new color-by column
      notify(
        "success",
        `${op === "add" ? "Tagged" : "Removed tag from"} ${selection.length.toLocaleString()} items`,
        t
      )
    } catch (e) {
      fail("Could not edit the tag")(e)
    } finally {
      setBusy(null)
    }
  }

  const undo = async () => {
    setBusy("undo")
    try {
      const res = await api.undoTags(name)
      setTags(res.tags)
      if (colorKey.startsWith("tag")) refreshColor()
      void refreshMeta()
      notify("success", "Undone", res.undone)
    } catch (e) {
      fail("Could not undo")(e)
    } finally {
      setBusy(null)
    }
  }

  const findSimilar = async () => {
    setBusy("similar")
    try {
      setSimilar(await api.similar(name, model, selection, k))
    } catch (e) {
      fail("Could not find similar items")(e)
    } finally {
      setBusy(null)
    }
  }

  const zoomIn = () => fitLayout(selection)

  const toggle = (id: number, on: boolean) => {
    const next = new Set(ticked)
    if (on) next.add(id)
    else next.delete(id)
    setTickState({ of: selection, ids: next })
  }

  const undoButton = (
    <Button
      variant="outline"
      onClick={undo}
      disabled={busy !== null || undoNext === null}
      title={undoNext ? `Undo: ${undoNext}` : "Nothing to undo"}
      aria-label={undoNext ? `Undo: ${undoNext}` : "Nothing to undo"}
    >
      {busy === "undo" ? (
        <Spinner data-icon="inline-start" />
      ) : (
        <Undo2Icon data-icon="inline-start" />
      )}
      Undo
    </Button>
  )

  if (selection.length === 0 && !similar) {
    return (
      <Empty className="border border-dashed">
        <EmptyHeader>
          <EmptyTitle>Nothing selected</EmptyTitle>
          <EmptyDescription>
            Drag a lasso around points in the plot, click one, or click a color
            in the legend. Shift adds to the selection, Alt takes away.
          </EmptyDescription>
        </EmptyHeader>
        {undoNext !== null && undoButton}
      </Empty>
    )
  }

  return (
    <div className="flex flex-col gap-4">
      <div className="flex items-center justify-between gap-2">
        <span className="text-sm font-medium tabular-nums">
          {selection.length.toLocaleString()} selected
        </span>
        <Button
          variant="ghost"
          size="xs"
          onClick={() => setSelection([])}
          disabled={selection.length === 0}
        >
          <XIcon data-icon="inline-start" />
          Clear
        </Button>
      </div>

      <FieldGroup>
        <Field>
          <FieldLabel htmlFor="tag-input">Tag</FieldLabel>
          <div className="flex gap-1.5">
            <Autocomplete
              items={tagNames}
              filteredItems={fuzzyFilter(tag, tagNames)} // typos still find a tag
              value={tag}
              onValueChange={(v) => {
                highlighted.current = undefined // typing or picking clears the arrow-key position
                setTag(v)
              }}
              onItemHighlighted={(v) => {
                highlighted.current = v
              }}
              onOpenChange={() => {
                highlighted.current = undefined
              }}
            >
              <AutocompleteInput
                id="tag-input"
                placeholder="tag name"
                autoComplete="off"
                onKeyDown={(e) => {
                  // On a suggestion Enter picks it; otherwise it adds what is typed.
                  if (e.key === "Enter" && highlighted.current === undefined)
                    void edit("add")
                }}
              />
              <AutocompleteContent>
                <AutocompleteEmpty>
                  A new tag: Add creates it.
                </AutocompleteEmpty>
                <AutocompleteList>
                  {(name: string) => (
                    <AutocompleteItem key={name} value={name}>
                      {name}
                      <span className="ml-auto text-xs text-muted-foreground tabular-nums">
                        {tagCounts.get(name)?.toLocaleString()}
                      </span>
                    </AutocompleteItem>
                  )}
                </AutocompleteList>
              </AutocompleteContent>
            </Autocomplete>
            <Button
              onClick={() => edit("add")}
              disabled={busy !== null || selection.length === 0}
            >
              {busy === "tag" ? (
                <Spinner data-icon="inline-start" />
              ) : (
                <PlusIcon data-icon="inline-start" />
              )}
              Add
            </Button>
            <Button
              variant="outline"
              onClick={() => edit("remove")}
              disabled={busy !== null || selection.length === 0}
            >
              <MinusIcon data-icon="inline-start" />
              Remove
            </Button>
            {undoButton}
          </div>
          {tags.length > 0 && (
            <div className="flex flex-wrap gap-1">
              {tags.slice(0, 12).map((t) => (
                <Badge
                  key={t.tag}
                  variant={t.tag === tag ? "default" : "secondary"}
                  render={
                    <button type="button" onClick={() => setTag(t.tag)} />
                  }
                >
                  {t.tag}
                </Badge>
              ))}
            </div>
          )}
          <FieldDescription>
            Tags save as you go. An item can have several.
          </FieldDescription>
        </Field>
      </FieldGroup>

      <div className="flex flex-wrap items-center gap-1.5">
        <Button
          variant="outline"
          size="sm"
          onClick={zoomIn}
          disabled={busy !== null || !!fitting || selection.length < 15}
        >
          {fitting ? (
            <Spinner data-icon="inline-start" />
          ) : (
            <ZoomInIcon data-icon="inline-start" />
          )}
          Zoom in
        </Button>
        <Button
          variant="outline"
          size="sm"
          onClick={findSimilar}
          disabled={busy !== null || selection.length === 0}
        >
          {busy === "similar" ? (
            <Spinner data-icon="inline-start" />
          ) : (
            <ScanSearchIcon data-icon="inline-start" />
          )}
          Find similar
        </Button>
        <div className="flex w-32 items-center gap-2 text-xs text-muted-foreground">
          <Slider
            value={[k]}
            min={8}
            max={200}
            step={4}
            onValueChange={(v) => setK(Array.isArray(v) ? v[0] : v)}
            aria-label="Neighbors"
          />
          <span className="w-6 tabular-nums">{k}</span>
        </div>
      </div>
      <p className="-mt-2 text-xs text-muted-foreground">
        Zoom fits a new layout on the selection alone (15 or more items) with
        the settings in the Project tab, which also filters by column and fits
        layouts of other items or settings.
      </p>

      {meta?.modality === "image" && (
        <div className="flex items-center gap-2 text-xs text-muted-foreground">
          Picture size
          <div className="w-32">
            <Slider
              value={[thumb]}
              min={96}
              max={256}
              step={16}
              onValueChange={(v) => setThumb(Array.isArray(v) ? v[0] : v)}
              aria-label="Picture size"
            />
          </div>
          <span className="tabular-nums">{thumb}</span>
        </div>
      )}

      {similar && (
        <>
          <Separator />
          <div className="flex items-center justify-between gap-2">
            <span className="text-sm font-medium">
              Nearest {similar.ids.length} to the selection
            </span>
            <div className="flex gap-1">
              <Button
                size="xs"
                variant="outline"
                onClick={() => setSelection(similar.ids)}
              >
                <LocateFixedIcon data-icon="inline-start" />
                Select them
              </Button>
              <Button
                size="icon-xs"
                variant="ghost"
                onClick={() => setSimilar(null)}
                aria-label="Close similar items"
              >
                <XIcon />
              </Button>
            </div>
          </div>
          <ItemGrid thumb={thumb}>
            {similarItems.items.map((it, i) => (
              <ItemCard
                key={it.id}
                item={it}
                caption={similar.sims[i]?.toFixed(2)}
                onOpen={() => setOpen(it.id)}
              />
            ))}
          </ItemGrid>
        </>
      )}

      {selection.length > 0 && (
        <>
          <Separator />
          <div className="flex flex-wrap items-center justify-between gap-2">
            <span className="text-xs text-muted-foreground">
              Showing {Math.min(SHOWN, selection.length)} of{" "}
              {selection.length.toLocaleString()}
            </span>
            <div className="flex gap-1">
              <Button
                size="xs"
                variant="destructive"
                disabled={ticked.size === 0}
                onClick={() =>
                  setSelection(selection.filter((i) => !ticked.has(i)))
                }
              >
                Drop {ticked.size || ""} ticked
              </Button>
              <Button
                size="xs"
                variant="outline"
                disabled={ticked.size === 0}
                onClick={() => setSelection([...ticked])}
              >
                Keep only ticked
              </Button>
            </div>
          </div>
          {ticked.size === 0 && (
            <p className="-mt-1 text-xs text-muted-foreground">
              Tick the boxes on the cards below, then drop them from the
              selection or keep only them.
            </p>
          )}
          <ItemGrid thumb={thumb}>
            {items.map((it) => (
              <ItemCard
                key={it.id}
                item={it}
                checked={ticked.has(it.id)}
                onCheck={(on) => toggle(it.id, on)}
                onOpen={() => setOpen(it.id)}
              />
            ))}
          </ItemGrid>
        </>
      )}
      <ItemDialog id={open} onClose={() => setOpen(null)} />
    </div>
  )
}

/** Pictures in as many columns as fit at about `thumb` pixels each; texts one per row. */
function ItemGrid({
  thumb,
  children,
}: {
  thumb: number
  children: React.ReactNode
}) {
  const { meta } = useApp()
  const image = meta?.modality === "image"
  return (
    <div
      className={image ? "grid gap-2" : "flex flex-col gap-2"}
      style={
        image
          ? {
              gridTemplateColumns: `repeat(auto-fill, minmax(min(${thumb}px, 100%), 1fr))`,
            }
          : undefined
      }
    >
      {children}
    </div>
  )
}
