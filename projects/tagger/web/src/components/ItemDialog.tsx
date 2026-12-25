import { useEffect, useState } from "react"

import { Badge } from "@/components/ui/badge"
import {
  Dialog,
  DialogContent,
  DialogDescription,
  DialogHeader,
  DialogTitle,
} from "@/components/ui/dialog"
import { ScrollArea } from "@/components/ui/scroll-area"
import { Skeleton } from "@/components/ui/skeleton"
import { api, type ItemDetail } from "@/lib/api"
import { predictionChips, scoreChips } from "@/lib/format"
import { useApp } from "@/store"

/** The whole of one item: the full text or the picture, its columns, tags and decision scores. */
export function ItemDialog({
  id,
  onClose,
}: {
  id: number | null
  onClose: () => void
}) {
  const { name, meta } = useApp()
  const [loaded, setLoaded] = useState<ItemDetail | null>(null)
  const detail = loaded && loaded.id === id ? loaded : null

  useEffect(() => {
    if (id === null) return
    let live = true
    api
      .item(name, id)
      .then((d) => live && setLoaded(d))
      .catch(() => {})
    return () => {
      live = false
    }
  }, [name, id])

  return (
    <Dialog open={id !== null} onOpenChange={(open) => !open && onClose()}>
      <DialogContent className="flex max-h-[88vh] flex-col gap-3 sm:max-w-3xl">
        <DialogHeader>
          <DialogTitle>Item {id}</DialogTitle>
          <DialogDescription>{meta?.sources.join(", ")}</DialogDescription>
        </DialogHeader>
        {!detail ? (
          <Skeleton className="h-48 w-full" />
        ) : (
          <>
            <div className="flex flex-wrap gap-1">
              {detail.tags.map((t) => (
                <Badge key={t} variant="secondary">
                  {t}
                </Badge>
              ))}
              {[
                ...predictionChips(detail.predictions),
                ...scoreChips(detail.scores),
              ].map((c) => (
                <Badge key={c.key} variant="outline">
                  {c.text}
                </Badge>
              ))}
              {Object.entries(detail.columns).map(([k, v]) => (
                <Badge
                  key={k}
                  variant="ghost"
                  className="max-w-xs truncate font-normal text-muted-foreground"
                >
                  {k}: {String(v)}
                </Badge>
              ))}
            </div>
            <ScrollArea className="min-h-0 flex-1 rounded-md border">
              {detail.text !== null ? (
                <p className="p-4 text-sm leading-relaxed break-words whitespace-pre-wrap">
                  {detail.text}
                  {detail.truncated && (
                    <span className="text-muted-foreground">
                      {" "}
                      … (truncated)
                    </span>
                  )}
                </p>
              ) : (
                <img
                  src={api.imageUrl(name, detail.id, 1600)}
                  alt={`item ${detail.id}`}
                  className="mx-auto max-h-[60vh] p-2"
                />
              )}
            </ScrollArea>
          </>
        )}
      </DialogContent>
    </Dialog>
  )
}
