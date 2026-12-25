// A canvas scatter plot for thousands of points: lasso / box / pan tools, wheel zoom, hover and click to pick.
// It draws only; selection and hover are reported to the parent as indices into `x` / `y`.

import { useCallback, useEffect, useMemo, useRef, useState } from "react"

import { combine, nearest, rectPolygon, selectInPolygon } from "@/lib/geometry"
import { MISSING, type Encoded } from "@/lib/palette"
import type { Tool } from "@/store"

export interface HoverInfo {
  index: number
  clientX: number
  clientY: number
}

interface Props {
  x: Float32Array
  y: Float32Array
  encoded: Encoded
  selMask: Uint8Array
  selection: number[]
  tool: Tool
  fitTick?: number
  pointSize?: number
  /** A fixed half-width around the origin, for points that move (a tour): the plot then keeps its scale and view. */
  extent?: number
  onSelect: (indices: number[]) => void
  onHover?: (hover: HoverInfo | null) => void
  className?: string
}

const PAD = 28
const HIT = 9 // pixels within which a click or hover picks a point

export function Scatter({
  x,
  y,
  encoded,
  selMask,
  selection,
  tool,
  fitTick = 0,
  pointSize = 2.6,
  extent,
  onSelect,
  onHover,
  className,
}: Props) {
  const wrap = useRef<HTMLDivElement>(null)
  const canvas = useRef<HTMLCanvasElement>(null)
  const [size, setSize] = useState({ w: 0, h: 0 })
  const view = useRef({ k: 1, tx: 0, ty: 0 })
  const screen = useRef({ sx: new Float32Array(0), sy: new Float32Array(0) })
  const drag = useRef<{
    kind: "pan" | "lasso" | "box"
    x0: number
    y0: number
    last: number[]
    moved: boolean
    mode: "replace" | "add" | "subtract"
  } | null>(null)
  const hovered = useRef(-1)
  const frame = useRef(0)

  // Data in [0, 1] (aspect ratio kept), so the view transform does not depend on the embedding's scale.
  const norm = useMemo(() => {
    let x0 = Infinity, x1 = -Infinity, y0 = Infinity, y1 = -Infinity // prettier-ignore
    for (let i = 0; i < x.length; i++) {
      x0 = Math.min(x0, x[i])
      x1 = Math.max(x1, x[i])
      y0 = Math.min(y0, y[i])
      y1 = Math.max(y1, y[i]) // prettier-ignore
    }
    if (extent !== undefined) {
      x0 = y0 = -extent
      x1 = y1 = extent
    }
    const span = Math.max(x1 - x0, y1 - y0) || 1
    const nx = new Float32Array(x.length)
    const ny = new Float32Array(y.length)
    for (let i = 0; i < x.length; i++) {
      nx[i] = (x[i] - x0) / span
      ny[i] = (y[i] - y0) / span
    }
    return { nx, ny, w: (x1 - x0) / span || 1, h: (y1 - y0) / span || 1 }
  }, [x, y, extent])

  // Which points share a palette entry, so each color is one path.
  const buckets = useMemo(() => {
    const groups = new Map<number, number[]>()
    for (let i = 0; i < encoded.idx.length; i++) {
      const g = groups.get(encoded.idx[i])
      if (g) g.push(i)
      else groups.set(encoded.idx[i], [i])
    }
    return [...groups.entries()].sort((a, b) =>
      a[0] === MISSING ? -1 : b[0] === MISSING ? 1 : b[1].length - a[1].length
    )
  }, [encoded])

  const project = useCallback(() => {
    const { k, tx, ty } = view.current
    const n = norm.nx.length
    if (screen.current.sx.length !== n)
      screen.current = { sx: new Float32Array(n), sy: new Float32Array(n) }
    const { sx, sy } = screen.current
    for (let i = 0; i < n; i++) {
      sx[i] = norm.nx[i] * k + tx
      sy[i] = norm.ny[i] * k + ty
    }
  }, [norm])

  const fit = useCallback(() => {
    const k = Math.max(
      10,
      Math.min((size.w - 2 * PAD) / norm.w, (size.h - 2 * PAD) / norm.h)
    )
    view.current = {
      k,
      tx: (size.w - k * norm.w) / 2,
      ty: (size.h - k * norm.h) / 2,
    }
  }, [size, norm])

  const draw = useCallback(() => {
    const c = canvas.current
    const ctx = c?.getContext("2d")
    if (!c || !ctx || !size.w) return
    const dpr = window.devicePixelRatio || 1
    ctx.setTransform(dpr, 0, 0, dpr, 0, 0)
    ctx.clearRect(0, 0, size.w, size.h)
    project()
    const { sx, sy } = screen.current
    const grow =
      1 +
      0.25 *
        Math.log2(
          Math.max(
            1,
            view.current.k / Math.max(10, Math.min(size.w, size.h) - 2 * PAD)
          )
        )
    const r = pointSize * Math.min(grow, 3)
    const dim = selection.length > 0
    const fg =
      getComputedStyle(document.documentElement).getPropertyValue(
        "--foreground"
      ) || "#111"

    const paint = (members: number[], only: 0 | 1 | null, radius: number) => {
      ctx.beginPath()
      for (const i of members) {
        if (only !== null && selMask[i] !== only) continue
        const px = sx[i], py = sy[i] // prettier-ignore
        if (px < -4 || py < -4 || px > size.w + 4 || py > size.h + 4) continue
        ctx.moveTo(px + radius, py)
        ctx.arc(px, py, radius, 0, 6.2832)
      }
      ctx.fill()
    }
    for (const [index, members] of buckets) {
      ctx.fillStyle =
        index === MISSING ? "#9ca3af" : (encoded.palette[index] ?? "#9ca3af")
      ctx.globalAlpha = dim ? 0.16 : 0.72
      paint(members, dim ? 0 : null, r)
    }
    if (dim) {
      for (const [index, members] of buckets) {
        ctx.fillStyle =
          index === MISSING ? "#9ca3af" : (encoded.palette[index] ?? "#9ca3af")
        ctx.globalAlpha = 0.95
        paint(members, 1, r * 1.3)
      }
    }
    ctx.globalAlpha = 1
    const h = hovered.current
    if (h >= 0 && h < sx.length) {
      ctx.beginPath()
      ctx.arc(sx[h], sy[h], r * 2 + 2, 0, 6.2832)
      ctx.lineWidth = 2
      ctx.strokeStyle = fg
      ctx.stroke()
    }
    const d = drag.current
    if (d && d.kind !== "pan" && d.moved) {
      ctx.beginPath()
      if (d.kind === "box") {
        const p = d.last
        ctx.rect(
          Math.min(d.x0, p[0]),
          Math.min(d.y0, p[1]),
          Math.abs(p[0] - d.x0),
          Math.abs(p[1] - d.y0)
        )
      } else {
        ctx.moveTo(d.last[0], d.last[1])
        for (let i = 2; i < d.last.length; i += 2)
          ctx.lineTo(d.last[i], d.last[i + 1])
        ctx.closePath()
      }
      ctx.fillStyle = "rgba(78,121,167,0.14)"
      ctx.fill()
      ctx.setLineDash([5, 4])
      ctx.lineWidth = 1.5
      ctx.strokeStyle = fg
      ctx.stroke()
      ctx.setLineDash([])
    }
  }, [size, project, pointSize, selection.length, selMask, buckets, encoded])

  const schedule = useCallback(() => {
    cancelAnimationFrame(frame.current)
    frame.current = requestAnimationFrame(draw)
  }, [draw])

  // Size the canvas to its box.
  useEffect(() => {
    const el = wrap.current
    if (!el) return
    const ro = new ResizeObserver(([entry]) => {
      const { width, height } = entry.contentRect
      setSize({ w: Math.floor(width), h: Math.floor(height) })
    })
    ro.observe(el)
    return () => ro.disconnect()
  }, [])
  useEffect(() => {
    const c = canvas.current
    if (!c || !size.w) return
    const dpr = window.devicePixelRatio || 1
    c.width = size.w * dpr
    c.height = size.h * dpr
  }, [size])

  // Refit when the data changes, the parent asks, or the box first gets a size (not on every resize or selection, nor
  // on every frame of points that move within a fixed extent).
  const lastFit = useRef<{ data: unknown; tick: number }>({
    data: null,
    tick: -1,
  })
  useEffect(() => {
    if (!size.w) return
    const data = extent ?? norm
    if (lastFit.current.data !== data || lastFit.current.tick !== fitTick) {
      fit()
      lastFit.current = { data, tick: fitTick }
    }
    schedule()
  }, [fit, fitTick, norm, extent, size.w, schedule])
  // The theme changes --foreground, which the overlay reads.
  useEffect(() => {
    const mo = new MutationObserver(schedule)
    mo.observe(document.documentElement, {
      attributes: true,
      attributeFilter: ["class"],
    })
    return () => mo.disconnect()
  }, [schedule])

  // Zoom about the cursor (a non-passive listener, so the page does not scroll).
  useEffect(() => {
    const el = canvas.current
    if (!el) return
    const onWheel = (e: WheelEvent) => {
      e.preventDefault()
      const rect = el.getBoundingClientRect()
      const mx = e.clientX - rect.left, my = e.clientY - rect.top // prettier-ignore
      const f = Math.exp(-e.deltaY * 0.0015)
      const v = view.current
      const k = Math.min(Math.max(v.k * f, 8), 1e6)
      const g = k / v.k
      view.current = { k, tx: mx - (mx - v.tx) * g, ty: my - (my - v.ty) * g }
      schedule()
    }
    el.addEventListener("wheel", onWheel, { passive: false })
    return () => el.removeEventListener("wheel", onWheel)
  }, [schedule])

  const local = (e: React.PointerEvent) => {
    const rect = e.currentTarget.getBoundingClientRect()
    return [e.clientX - rect.left, e.clientY - rect.top] as const
  }

  const onPointerDown = (e: React.PointerEvent<HTMLCanvasElement>) => {
    const [px, py] = local(e)
    e.currentTarget.setPointerCapture(e.pointerId)
    const kind = e.button !== 0 || tool === "pan" ? "pan" : tool
    drag.current = {
      kind,
      x0: px,
      y0: py,
      last: [px, py],
      moved: false,
      mode: e.shiftKey ? "add" : e.altKey ? "subtract" : "replace",
    }
    onHover?.(null)
    hovered.current = -1
  }

  const onPointerMove = (e: React.PointerEvent<HTMLCanvasElement>) => {
    const [px, py] = local(e)
    const d = drag.current
    if (!d) {
      project()
      const { sx, sy } = screen.current
      const i = nearest(sx, sy, px, py, HIT)
      if (i !== hovered.current) {
        hovered.current = i
        schedule()
        const rect = e.currentTarget.getBoundingClientRect()
        onHover?.(
          i >= 0
            ? {
                index: i,
                clientX: rect.left + sx[i],
                clientY: rect.top + sy[i],
              }
            : null
        )
      }
      return
    }
    if (!d.moved && Math.hypot(px - d.x0, py - d.y0) < 4) return
    d.moved = true
    if (d.kind === "pan") {
      view.current.tx += px - d.x0
      view.current.ty += py - d.y0
      d.x0 = px
      d.y0 = py
    } else if (d.kind === "box") {
      d.last = [px, py]
    } else {
      const n = d.last.length
      if (Math.hypot(px - d.last[n - 2], py - d.last[n - 1]) > 3)
        d.last.push(px, py)
    }
    schedule()
  }

  const onPointerUp = (e: React.PointerEvent<HTMLCanvasElement>) => {
    const d = drag.current
    drag.current = null
    if (!d) return
    const [px, py] = local(e)
    project()
    const { sx, sy } = screen.current
    let picked: number[] | null = null
    if (!d.moved) {
      if (d.kind !== "pan") {
        const i = nearest(sx, sy, px, py, HIT)
        picked = i >= 0 ? [i] : []
      }
    } else if (d.kind === "box") {
      picked = selectInPolygon(sx, sy, rectPolygon(d.x0, d.y0, px, py))
    } else if (d.kind === "lasso") {
      picked = selectInPolygon(sx, sy, d.last)
    }
    if (picked !== null) {
      // A click on empty space clears; a shift- or alt-drag keeps what was there.
      if (!d.moved && picked.length === 0 && d.mode === "replace") onSelect([])
      else onSelect(combine(selection, picked, d.mode))
    }
    schedule()
  }

  const onPointerLeave = () => {
    if (hovered.current !== -1 && !drag.current) {
      hovered.current = -1
      schedule()
      onHover?.(null)
    }
  }

  return (
    <div
      ref={wrap}
      className={className}
      style={{ position: "relative", overflow: "hidden" }}
    >
      <canvas
        ref={canvas}
        style={{
          width: size.w,
          height: size.h,
          touchAction: "none",
          cursor: tool === "pan" ? "grab" : "crosshair",
          display: "block",
        }}
        onPointerDown={onPointerDown}
        onPointerMove={onPointerMove}
        onPointerUp={onPointerUp}
        onPointerLeave={onPointerLeave}
        onDoubleClick={() => {
          fit()
          schedule()
        }}
        onContextMenu={(e) => e.preventDefault()}
      />
    </div>
  )
}
