import {
  BoxSelectIcon,
  HandIcon,
  LassoSelectIcon,
  MaximizeIcon,
  XIcon,
} from "lucide-react"
import { useMemo, useState } from "react"

import { HoverCard } from "@/components/HoverCard"
import { Legend } from "@/components/Legend"
import { Scatter, type HoverInfo } from "@/components/Scatter"
import { TourPlot } from "@/components/TourPlot"
import { Badge } from "@/components/ui/badge"
import { Button } from "@/components/ui/button"
import {
  ResizableHandle,
  ResizablePanel,
  ResizablePanelGroup,
} from "@/components/ui/resizable"
import { Spinner } from "@/components/ui/spinner"
import { ToggleGroup, ToggleGroupItem } from "@/components/ui/toggle-group"
import { describeLayout, layoutTab } from "@/lib/layouts"
import type { Encoded } from "@/lib/palette"
import { useApp, type Tool } from "@/store"

/** The plot: the whole dataset, and under it the zoomed layout of a selection when there is one. */
export function MainView() {
  const {
    xy,
    pointsLoading,
    encoded,
    selMask,
    selection,
    setSelection,
    tool,
    setTool,
    layouts,
    zoom,
    activeLayout,
    setActiveLayout,
    closeLayout,
    fitting,
  } = useApp()
  const [fitTick, setFitTick] = useState(0)
  const [hover, setHover] = useState<{
    id: number
    x: number
    y: number
  } | null>(null)

  // The zoom plot shows a subset: its colors and selection are looked up by item id.
  const zoomed = useMemo(() => {
    if (!zoom) return null
    const idx = Uint8Array.from(zoom.ids, (i) => encoded.idx[i] ?? 0)
    const enc: Encoded = { ...encoded, idx }
    return {
      x: Float32Array.from(zoom.x),
      y: Float32Array.from(zoom.y),
      enc,
      mask: Uint8Array.from(zoom.ids, (i) => selMask[i] ?? 0),
      positions: zoom.ids.flatMap((id, p) => (selMask[id] ? [p] : [])),
    }
  }, [zoom, encoded, selMask])

  const onHover = (ids: ArrayLike<number> | null) => (h: HoverInfo | null) =>
    setHover(
      h
        ? { id: ids ? ids[h.index] : h.index, x: h.clientX, y: h.clientY }
        : null
    )

  const plot = !xy ? (
    <div className="grid h-full place-items-center text-sm text-muted-foreground">
      {pointsLoading ? (
        <span className="flex items-center gap-2">
          <Spinner /> Loading the layout (the first UMAP of an embedding can
          take a minute)
        </span>
      ) : null}
    </div>
  ) : (
    <Scatter
      className="h-full w-full"
      x={xy.x}
      y={xy.y}
      encoded={encoded}
      selMask={selMask}
      selection={selection}
      tool={tool}
      fitTick={fitTick}
      onSelect={setSelection}
      onHover={onHover(null)}
    />
  )

  return (
    <div className="relative h-full min-h-0">
      <ResizablePanelGroup orientation="vertical">
        <ResizablePanel
          id="main-plot"
          defaultSize={layouts.length || fitting ? "62%" : "100%"}
          minSize="25%"
        >
          <div className="relative h-full">
            {plot}
            <div className="absolute top-3 left-3 flex items-center gap-1.5 rounded-lg border bg-popover/90 p-1 shadow-sm backdrop-blur">
              <ToggleGroup
                variant="default"
                size="sm"
                value={[tool]}
                onValueChange={(v) => v[0] && setTool(v[0] as Tool)}
              >
                <ToggleGroupItem
                  value="lasso"
                  aria-label="Lasso select"
                  title="Lasso: drag around points. Shift adds, Alt subtracts."
                >
                  <LassoSelectIcon />
                </ToggleGroupItem>
                <ToggleGroupItem
                  value="box"
                  aria-label="Box select"
                  title="Box: drag a rectangle. Shift adds, Alt subtracts."
                >
                  <BoxSelectIcon />
                </ToggleGroupItem>
                <ToggleGroupItem
                  value="pan"
                  aria-label="Pan"
                  title="Pan: drag to move (right-drag works in every tool). Scroll to zoom."
                >
                  <HandIcon />
                </ToggleGroupItem>
              </ToggleGroup>
              <Button
                variant="ghost"
                size="icon-sm"
                aria-label="Reset view"
                title="Reset view (or double-click)"
                onClick={() => setFitTick((t) => t + 1)}
              >
                <MaximizeIcon />
              </Button>
            </div>
            {selection.length > 0 && (
              <Badge
                variant="secondary"
                className="absolute top-3 right-3 h-6 gap-1.5 pr-1 shadow-sm"
              >
                {selection.length.toLocaleString()} selected
                <Button
                  variant="ghost"
                  size="icon-xs"
                  className="size-4"
                  aria-label="Clear selection"
                  onClick={() => setSelection([])}
                >
                  <XIcon />
                </Button>
              </Badge>
            )}
            <Legend className="absolute bottom-3 left-3" />
          </div>
        </ResizablePanel>
        {(layouts.length > 0 || fitting) && (
          <>
            <ResizableHandle withHandle />
            <ResizablePanel id="zoom-plot" defaultSize="38%" minSize="15%">
              <div className="relative h-full">
                {zoomed && zoom?.pcs && (
                  <TourPlot
                    key={activeLayout}
                    pcs={zoom.pcs}
                    title={`${describeLayout(zoom)}. Selecting here selects the items for tagging.`}
                    encoded={zoomed.enc}
                    selMask={zoomed.mask}
                    selection={zoomed.positions}
                    tool={tool}
                    pointSize={3.2}
                    onSelect={(pos) =>
                      setSelection(pos.map((p) => zoom.ids[p]))
                    }
                    onHover={onHover(zoom.ids)}
                  />
                )}
                {zoomed && zoom && !zoom.pcs && (
                  <Scatter
                    className="h-full w-full"
                    x={zoomed.x}
                    y={zoomed.y}
                    encoded={zoomed.enc}
                    selMask={zoomed.mask}
                    selection={zoomed.positions}
                    tool={tool}
                    pointSize={3.2}
                    onSelect={(pos) =>
                      setSelection(pos.map((p) => zoom.ids[p]))
                    }
                    onHover={onHover(zoom.ids)}
                  />
                )}
                <div className="absolute top-3 left-3 flex max-w-[90%] flex-wrap items-center gap-1 rounded-lg border bg-popover/90 p-1 shadow-sm backdrop-blur">
                  {layouts.map((l) => (
                    <span key={l.key} className="flex items-center">
                      <Button
                        variant={l.key === activeLayout ? "secondary" : "ghost"}
                        size="xs"
                        title={describeLayout(l.data)}
                        onClick={() => setActiveLayout(l.key)}
                      >
                        {layoutTab(l)}
                      </Button>
                      <Button
                        variant="ghost"
                        size="icon-xs"
                        className="size-5"
                        aria-label={`Close layout ${l.serial}`}
                        onClick={() => closeLayout(l.key)}
                      >
                        <XIcon />
                      </Button>
                    </span>
                  ))}
                </div>
                {zoom && !zoom.pcs && (
                  <p className="absolute bottom-3 left-3 max-w-[90%] rounded-lg border bg-popover/90 px-2 py-1 text-xs shadow-sm backdrop-blur">
                    {describeLayout(zoom)}. Selecting here selects the items for
                    tagging.
                  </p>
                )}
                {fitting && (
                  <div className="absolute inset-0 grid place-items-center bg-background/70 text-sm backdrop-blur-[1px]">
                    <span className="flex items-center gap-2">
                      <Spinner />
                      {fitting.method === "umap"
                        ? `Fitting UMAP on ${fitting.n.toLocaleString()} items (about half a minute for 8,000)`
                        : `Fitting PCA on ${fitting.n.toLocaleString()} items`}
                    </span>
                  </div>
                )}
              </div>
            </ResizablePanel>
          </>
        )}
      </ResizablePanelGroup>
      {hover && <HoverCard id={hover.id} x={hover.x} y={hover.y} />}
    </div>
  )
}
