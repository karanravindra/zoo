import { fmtNumber } from "@/lib/format"
import { useIsDark } from "@/hooks/useIsDark"
import { combine } from "@/lib/geometry"
import { ramp } from "@/lib/palette"
import { cn } from "@/lib/utils"
import { useApp } from "@/store"

/** The colors of the plot. A category's entry selects its items when clicked (Shift adds them, Alt takes them away). */
export function Legend({ className }: { className?: string }) {
  const { column, encoded, colorKey, selection, setSelection } = useApp()
  const dark = useIsDark()
  if (!column || !colorKey) return null

  if (column.kind === "number") {
    const stops = ramp(12, dark).join(",")
    return (
      <div
        className={cn(
          "flex w-44 flex-col gap-1 rounded-lg border bg-popover/90 p-2 text-xs shadow-sm backdrop-blur",
          className
        )}
      >
        <span className="truncate font-medium">{colorKey}</span>
        <div
          className="h-2 rounded-full"
          style={{ background: `linear-gradient(to right, ${stops})` }}
        />
        <div className="flex justify-between text-muted-foreground tabular-nums">
          <span>{fmtNumber(encoded.range?.[0], 2)}</span>
          <span>{fmtNumber(encoded.range?.[1], 2)}</span>
        </div>
      </div>
    )
  }

  const select = (index: number, e: React.MouseEvent) => {
    const ids: number[] = []
    column.codes.forEach((c, i) => c === index && ids.push(i))
    const mode = e.shiftKey ? "add" : e.altKey ? "subtract" : "replace"
    setSelection(combine(selection, ids, mode))
  }
  const selected = new Set(
    selection.length ? selection.map((i) => column.codes[i]) : []
  )
  return (
    <div
      className={cn(
        "flex max-h-72 w-52 flex-col gap-1 overflow-y-auto rounded-lg border bg-popover/90 p-2 text-xs shadow-sm backdrop-blur",
        className
      )}
    >
      <span className="truncate font-medium">{colorKey}</span>
      {encoded.legend.map((l) => (
        <button
          key={l.index}
          type="button"
          onClick={(e) => select(l.index, e)}
          className={cn(
            "flex items-center gap-2 rounded-md px-1 py-0.5 text-left hover:bg-muted",
            selected.size > 0 && !selected.has(l.index) && "opacity-50"
          )}
        >
          <span
            className="size-2.5 shrink-0 rounded-full"
            style={{ background: l.color }}
          />
          <span className="min-w-0 flex-1 truncate">{l.label}</span>
          <span className="text-muted-foreground tabular-nums">
            {l.count.toLocaleString()}
          </span>
        </button>
      ))}
    </div>
  )
}
