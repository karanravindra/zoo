import { CheckIcon, PencilIcon, XIcon } from "lucide-react"
import { useState } from "react"

import { Button } from "@/components/ui/button"
import {
  Empty,
  EmptyDescription,
  EmptyHeader,
  EmptyTitle,
} from "@/components/ui/empty"
import { Input } from "@/components/ui/input"
import {
  Table,
  TableBody,
  TableCell,
  TableHead,
  TableHeader,
  TableRow,
} from "@/components/ui/table"
import { api } from "@/lib/api"
import { checkRename } from "@/lib/rename"
import { useApp } from "@/store"

export function TagsPanel() {
  const {
    name,
    tags,
    meta,
    colorKey,
    setColorKey,
    refreshColor,
    refreshMeta,
    setTags,
    setSelection,
    notify,
  } = useApp()
  const [editing, setEditing] = useState<{ tag: string; text: string } | null>(
    null
  )
  const [busy, setBusy] = useState(false)

  if (tags.length === 0) {
    return (
      <Empty className="border border-dashed">
        <EmptyHeader>
          <EmptyTitle>No tags yet</EmptyTitle>
          <EmptyDescription>
            Select points in the plot and give them a tag; they appear here and
            are saved to tags.parquet.
          </EmptyDescription>
        </EmptyHeader>
      </Empty>
    )
  }

  const select = async (tag: string) => {
    try {
      setSelection(await api.taggedIds(name, tag))
    } catch (e) {
      notify(
        "error",
        "Could not load the tag's items",
        e instanceof Error ? e.message : String(e)
      )
    }
  }

  const rename = async (old: string, to: string, merge: boolean) => {
    setBusy(true)
    try {
      const r = await api.renameTag(name, old, to, merge)
      setTags(r.tags) // also refetches the cards of the selection
      // A probe of a task that used the tag is gone, and so is its color-by column.
      if (
        r.tasks.some(
          (t) =>
            colorKey === `prediction:${t}` || colorKey === `confidence:${t}`
        )
      )
        setColorKey("")
      refreshColor()
      void refreshMeta() // a facet may have appeared or gone: the color-by list
      setEditing(null)
      const notes = [
        merge && r.merged > 0 ? `${r.merged} items had both` : "",
        r.tasks.length
          ? `Retrain the probe of ${r.tasks.join(", ")}: it knew the old name`
          : "",
      ].filter(Boolean)
      notify(
        "success",
        merge ? `Merged ${old} into ${to}` : `Renamed ${old} to ${to}`,
        notes.join(". ") || undefined
      )
    } catch (e) {
      notify(
        "error",
        "Could not rename the tag",
        e instanceof Error ? e.message : String(e)
      )
    } finally {
      setBusy(false)
    }
  }

  return (
    <div className="flex flex-col gap-2">
      <p className="text-xs text-muted-foreground">
        Click a tag to select its items; the pencil renames it. Tags are saved
        in the dataset folder as you change them.
      </p>
      <Table>
        <TableHeader>
          <TableRow>
            <TableHead>Tag</TableHead>
            <TableHead className="text-right">Items</TableHead>
            <TableHead className="text-right">Share</TableHead>
          </TableRow>
        </TableHeader>
        <TableBody>
          {tags.map((t) => {
            const edit = editing?.tag === t.tag ? editing : null
            const check = edit ? checkRename(tags, t.tag, edit.text) : null
            return (
              <TableRow
                key={t.tag}
                className="group cursor-pointer"
                onClick={() => !edit && select(t.tag)}
              >
                <TableCell className="font-medium">
                  {edit && check ? (
                    <form
                      className="flex flex-col gap-1.5"
                      onClick={(e) => e.stopPropagation()}
                      onSubmit={(e) => {
                        e.preventDefault()
                        // A merge cannot be undone, so Enter does not do it: its own button does.
                        if (check.kind === "rename")
                          rename(t.tag, check.name, false)
                      }}
                    >
                      <div className="flex items-center gap-1">
                        <Input
                          autoFocus
                          aria-label={`New name for ${t.tag}`}
                          className="h-7"
                          maxLength={80}
                          value={edit.text}
                          disabled={busy}
                          onChange={(e) =>
                            setEditing({ tag: t.tag, text: e.target.value })
                          }
                          onKeyDown={(e) => {
                            if (e.key === "Escape") setEditing(null)
                          }}
                        />
                        {check.kind === "merge" ? (
                          <Button
                            type="button"
                            size="xs"
                            variant="destructive"
                            disabled={busy}
                            onClick={() => rename(t.tag, check.name, true)}
                          >
                            Merge
                          </Button>
                        ) : (
                          <Button
                            type="submit"
                            size="icon-xs"
                            variant="secondary"
                            aria-label="Save the new name"
                            disabled={busy || check.kind === "same"}
                          >
                            <CheckIcon />
                          </Button>
                        )}
                        <Button
                          type="button"
                          size="icon-xs"
                          variant="ghost"
                          aria-label="Cancel renaming"
                          disabled={busy}
                          onClick={() => setEditing(null)}
                        >
                          <XIcon />
                        </Button>
                      </div>
                      {check.kind === "merge" && (
                        <p className="text-xs font-normal whitespace-normal text-destructive">
                          {check.name} already tags{" "}
                          {check.into.toLocaleString()} items. Merging puts
                          these {t.count.toLocaleString()} under it, and the two
                          cannot be told apart again.
                        </p>
                      )}
                    </form>
                  ) : (
                    <span className="flex items-center gap-1">
                      {t.tag}
                      <Button
                        size="icon-xs"
                        variant="ghost"
                        aria-label={`Rename ${t.tag}`}
                        className="opacity-0 group-hover:opacity-100 focus-visible:opacity-100"
                        onClick={(e) => {
                          e.stopPropagation()
                          setEditing({ tag: t.tag, text: t.tag })
                        }}
                      >
                        <PencilIcon />
                      </Button>
                    </span>
                  )}
                </TableCell>
                <TableCell className="text-right tabular-nums">
                  {t.count.toLocaleString()}
                </TableCell>
                <TableCell className="text-right text-muted-foreground tabular-nums">
                  {meta ? `${((t.count / meta.n) * 100).toFixed(1)}%` : ""}
                </TableCell>
              </TableRow>
            )
          })}
        </TableBody>
      </Table>
    </div>
  )
}
