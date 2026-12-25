import { Badge } from "@/components/ui/badge"
import { Checkbox } from "@/components/ui/checkbox"
import { api, type Item } from "@/lib/api"
import { predictionChips, scoreChips } from "@/lib/format"
import { cn } from "@/lib/utils"
import { useApp } from "@/store"

/** One item: its picture or the start of its text, with its tags and decision scores. */
export function ItemCard({
  item,
  checked,
  onCheck,
  onOpen,
  caption,
  className,
}: {
  item: Item
  checked?: boolean
  onCheck?: (checked: boolean) => void
  onOpen?: () => void
  caption?: string
  className?: string
}) {
  const { name, meta } = useApp()
  const chips = [
    ...predictionChips(item.predictions),
    ...scoreChips(item.scores),
  ]
  const isImage = meta?.modality === "image"
  return (
    <div
      className={cn(
        "relative flex min-w-0 flex-col gap-1.5 rounded-lg border bg-card p-2 text-card-foreground",
        className
      )}
    >
      {onCheck && (
        <Checkbox
          // A white edge on a dark fill shows on any photo, in either theme.
          className="absolute top-3 left-3 z-10 size-5 border-2 border-white bg-black/50 shadow-md dark:bg-black/50 data-checked:border-white"
          checked={!!checked}
          onCheckedChange={(v) => onCheck(!!v)}
          aria-label={`Tick item ${item.id}`}
        />
      )}
      <button
        type="button"
        onClick={onOpen}
        className="min-w-0 cursor-pointer text-left outline-none focus-visible:ring-2 focus-visible:ring-ring"
      >
        {isImage ? (
          <img
            src={api.imageUrl(name, item.id, 384)}
            alt={`item ${item.id}`}
            loading="lazy"
            className="aspect-square w-full rounded-md object-cover"
          />
        ) : (
          <p className="line-clamp-5 text-xs leading-relaxed break-words whitespace-pre-line text-foreground/90">
            {onCheck ? <span className="inline-block w-5" /> : null}
            {item.text}
          </p>
        )}
      </button>
      <div className="flex flex-wrap items-center gap-1 text-[11px] text-muted-foreground">
        <span className="tabular-nums">#{item.id}</span>
        {item.chars !== null && (
          <span>{item.chars.toLocaleString()} chars</span>
        )}
        {caption && (
          <span className="font-medium text-foreground">{caption}</span>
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
