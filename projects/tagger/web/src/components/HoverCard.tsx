import { useEffect, useState } from "react"

import { Badge } from "@/components/ui/badge"
import { api, type Item } from "@/lib/api"
import { predictionChips, scoreChips } from "@/lib/format"
import { useApp } from "@/store"

/** What is under the cursor: fetched shortly after the pointer settles on a point, shown beside it. */
export function HoverCard({ id, x, y }: { id: number; x: number; y: number }) {
  const { name, meta, tags } = useApp()
  const [loaded, setLoaded] = useState<Item | null>(null)
  const item = loaded && loaded.id === id ? loaded : null

  useEffect(() => {
    let live = true
    const timer = setTimeout(() => {
      api
        .items(name, [id])
        .then((r) => live && setLoaded(r[0] ?? null))
        .catch(() => {})
    }, 90)
    return () => {
      live = false
      clearTimeout(timer)
    }
  }, [name, id, tags])

  if (!item) return null
  const width = 300
  const left = Math.min(Math.max(x + 14, 4), window.innerWidth - width - 4)
  const flip = y > window.innerHeight / 2
  const chips = [
    ...predictionChips(item.predictions),
    ...scoreChips(item.scores),
  ]
  return (
    <div
      className="pointer-events-none fixed z-50 flex flex-col gap-1.5 rounded-lg border bg-popover p-2.5 text-popover-foreground shadow-lg"
      style={{
        width,
        left,
        ...(flip ? { bottom: window.innerHeight - y + 14 } : { top: y + 14 }),
      }}
    >
      {meta?.modality === "image" ? (
        <img
          src={api.imageUrl(name, id, 448)}
          alt=""
          className="mx-auto size-56 rounded-md object-cover"
        />
      ) : (
        <p className="line-clamp-8 text-xs leading-relaxed break-words whitespace-pre-line">
          {item.text}
        </p>
      )}
      <div className="flex flex-wrap items-center gap-1 text-[11px] text-muted-foreground">
        <span className="tabular-nums">#{item.id}</span>
        {item.source && <span>{item.source}</span>}
        {item.label && <span>{item.label}</span>}
        {item.chars !== null && (
          <span>{item.chars.toLocaleString()} chars</span>
        )}
      </div>
      {(item.tags.length > 0 || chips.length > 0) && (
        <div className="flex flex-wrap gap-1">
          {item.tags.map((t) => (
            <Badge key={t} variant="secondary">
              {t}
            </Badge>
          ))}
          {chips.map((c) => (
            <Badge key={c.key} variant="outline">
              {c.text}
            </Badge>
          ))}
        </div>
      )}
    </div>
  )
}
