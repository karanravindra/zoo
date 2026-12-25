import { PauseIcon, PlayIcon } from "lucide-react"
import { useEffect, useMemo, useState, type ComponentProps } from "react"

import { Scatter } from "@/components/Scatter"
import { Button } from "@/components/ui/button"
import { Slider } from "@/components/ui/slider"
import { tourExtent, tourFrame, tourLabel } from "@/lib/tour"

const SECONDS_PER_STEP = 3 // from one pair of components to the next

type Props = Omit<
  ComponentProps<typeof Scatter>,
  "x" | "y" | "extent" | "className"
> & {
  pcs: number[][]
  title: string
}

/** A scatter plot that turns through the top principal components. Selecting works as in any plot, and pressing on the
 * points pauses the turn, so they hold still under the lasso. */
export function TourPlot({ pcs, title, ...scatter }: Props) {
  const scores = useMemo(() => pcs.map((c) => Float32Array.from(c)), [pcs])
  const extent = useMemo(() => tourExtent(scores), [scores])
  const [t, setT] = useState(0)
  const [playing, setPlaying] = useState(
    () => !window.matchMedia("(prefers-reduced-motion: reduce)").matches
  )
  const { x, y } = useMemo(() => tourFrame(scores, t), [scores, t])
  const steps = scores.length

  useEffect(() => {
    if (!playing) return
    let frame = 0
    let last = performance.now()
    const tick = (now: number) => {
      const dt = Math.max(0, now - last) / 1000
      last = now
      setT((v) => (v + dt / SECONDS_PER_STEP) % steps)
      frame = requestAnimationFrame(tick)
    }
    frame = requestAnimationFrame(tick)
    return () => cancelAnimationFrame(frame)
  }, [playing, steps])

  return (
    <div className="flex h-full flex-col">
      <div className="min-h-0 flex-1" onPointerDown={() => setPlaying(false)}>
        <Scatter
          {...scatter}
          className="h-full w-full"
          x={x}
          y={y}
          extent={extent}
        />
      </div>
      <div className="flex items-center gap-3 border-t px-3 py-1.5 text-xs">
        <Button
          variant="outline"
          size="icon-xs"
          aria-label={playing ? "Pause the tour" : "Play the tour"}
          onClick={() => setPlaying((p) => !p)}
        >
          {playing ? <PauseIcon /> : <PlayIcon />}
        </Button>
        <div className="w-40 shrink-0">
          <Slider
            value={[t]}
            min={0}
            max={steps}
            step={0.05}
            onValueChange={(v) => {
              setPlaying(false)
              setT((Array.isArray(v) ? v[0] : v) % steps)
            }}
            aria-label="Tour position"
          />
        </div>
        <span className="w-32 shrink-0 font-medium tabular-nums">
          {tourLabel(steps, t)}
        </span>
        <span className="min-w-0 truncate text-muted-foreground" title={title}>
          {title}
        </span>
      </div>
    </div>
  )
}
