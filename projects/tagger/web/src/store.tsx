// The state every part of the page shares: which dataset and embedding, the plot's points and colors, the selection, the
// tags and the running decision job. The server keeps tags and results; the selection lives only here.

import {
  createContext,
  useCallback,
  useContext,
  useEffect,
  useMemo,
  useRef,
  useState,
  type ReactNode,
} from "react"

import { toast } from "@/components/ui/toast"
import {
  api,
  type ColumnData,
  type DatasetInfo,
  type DatasetMeta,
  type Job,
  type TagCount,
  type ZoomData,
} from "@/lib/api"
import { useIsDark } from "@/hooks/useIsDark"
import {
  DEFAULT_PROJECTION,
  type Layout,
  type ProjectionSettings,
} from "@/lib/layouts"
import { encode, type Encoded } from "@/lib/palette"

const MAX_LAYOUTS = 12

import { oneOf, usePersisted } from "@/hooks/usePersisted"

export type Tool = "lasso" | "box" | "pan"
export type View = "umap" | "pca"

interface Store {
  datasets: DatasetInfo[] | null
  loadError: string | null
  name: string
  setName: (name: string) => void
  meta: DatasetMeta | null
  model: string
  setModel: (model: string) => void
  view: View
  setView: (view: View) => void
  xy: { x: Float32Array; y: Float32Array } | null
  pointsLoading: boolean
  colorKey: string
  setColorKey: (key: string) => void
  column: ColumnData | null
  encoded: Encoded
  selection: number[]
  setSelection: (ids: number[]) => void
  selMask: Uint8Array
  tags: TagCount[]
  setTags: (tags: TagCount[]) => void // after any change to the tags: also refreshes what Undo would do
  undoNext: string | null // what Undo would take back ("Tagged 656 items species:lion"), null if nothing
  // Layouts: 2-D fits (or tours) of some items, kept as tabs. The page keeps them (a reload loses them).
  layouts: Layout[]
  zoom: ZoomData | null // the shown layout's data
  activeLayout: string | null
  setActiveLayout: (key: string) => void
  closeLayout: (key: string) => void
  fitLayout: (ids: number[], settings?: ProjectionSettings) => Promise<void>
  fitting: { n: number; method: string } | null
  projection: ProjectionSettings
  setProjection: (settings: ProjectionSettings) => void
  tool: Tool
  setTool: (tool: Tool) => void
  job: Job | null
  refreshMeta: () => Promise<void>
  refreshColor: () => void
  notify: (
    type: "success" | "error" | "info",
    title: string,
    description?: string
  ) => void
}

const Ctx = createContext<Store | null>(null)

export function useApp(): Store {
  const s = useContext(Ctx)
  if (!s) throw new Error("useApp must be used inside <AppProvider>")
  return s
}

const errorMessage = (e: unknown) =>
  e instanceof Error ? e.message : String(e)

const VIEWS = oneOf("umap", "pca")
const TOOLS = oneOf("lasso", "box", "pan")
const isProjection = (v: unknown) => {
  const p = v as Partial<ProjectionSettings> | null
  return (
    !!p &&
    typeof p === "object" &&
    (p.method === "umap" || p.method === "pca" || p.method === "tour") &&
    typeof p.model === "string" &&
    typeof p.nNeighbors === "number" &&
    typeof p.minDist === "number" &&
    typeof p.seed === "number"
  )
}

export function AppProvider({ children }: { children: ReactNode }) {
  const dark = useIsDark()
  const [datasets, setDatasets] = useState<DatasetInfo[] | null>(null)
  const [loadError, setLoadError] = useState<string | null>(null)
  const [name, setNameState] = useState("")
  const [meta, setMeta] = useState<DatasetMeta | null>(null)
  // What you chose survives a reload (see usePersisted): per dataset where it names the dataset's own things.
  const [model, setModel] = usePersisted(`model:${name}`, "")
  const [view, setView] = usePersisted<View>("view", "umap", VIEWS)
  const [points, setPoints] = useState<{
    key: string
    x: Float32Array
    y: Float32Array
  } | null>(null)
  const [savedColor, setColorKey] = usePersisted(`color:${name}`, "")
  // Only a column the dataset has now: a prediction is gone after a restart, a decision may have been cleared.
  const colorKey =
    meta && meta.columns.some((c) => c.key === savedColor) ? savedColor : ""
  const [colored, setColored] = useState<{
    key: string
    data: ColumnData
  } | null>(null)
  const [selection, setSelection] = useState<number[]>([])
  const [tags, setTagsRaw] = useState<TagCount[]>([])
  const [undoNext, setUndoNext] = useState<string | null>(null)
  const setTags = useCallback(
    (t: TagCount[]) => {
      setTagsRaw(t)
      if (name)
        api
          .undoInfo(name)
          .then((u) => setUndoNext(u.next))
          .catch(() => {})
    },
    [name]
  )
  const [colorTick, setColorTick] = useState(0)
  const [layouts, setLayouts] = useState<Layout[]>([])
  const [activeKey, setActiveLayout] = useState<string | null>(null)
  const [fitting, setFitting] = useState<Store["fitting"]>(null)
  const [savedProjection, setProjection] = usePersisted(
    `projection:${name}`,
    DEFAULT_PROJECTION,
    isProjection
  )
  const projection = useMemo(
    () =>
      savedProjection.model &&
      meta &&
      !meta.models.includes(savedProjection.model)
        ? { ...savedProjection, model: "" }
        : savedProjection,
    [savedProjection, meta]
  )
  const serial = useRef(0)
  const epoch = useRef(0) // bumped when the dataset changes, so a layout fit for the old one is dropped
  const [tool, setTool] = usePersisted<Tool>("tool", "lasso", TOOLS)
  const [job, setJob] = useState<Job | null>(null)

  const notify = useCallback<Store["notify"]>((type, title, description) => {
    toast.add({ title, description, type })
  }, [])

  // The datasets, once.
  useEffect(() => {
    api
      .datasets()
      .then((list) => {
        setDatasets(list)
        const saved = localStorage.getItem("tagger.dataset")
        const first = list.find((d) => d.name === saved) ?? list[0]
        if (first) setNameState(first.name)
      })
      .catch((e) => setLoadError(errorMessage(e)))
  }, [])

  // Switching dataset starts from a clean slate (done here, in the event, not in an effect).
  const setName = useCallback((next: string) => {
    localStorage.setItem("tagger.dataset", next)
    setSelection([])
    setLayouts([])
    setActiveLayout(null)
    epoch.current += 1
    setColored(null)
    setPoints(null)
    setMeta(null)
    setNameState(next)
  }, [])

  // A dataset: its description, its tags, and a clean slate.
  const loadMeta = useCallback(async (n: string) => {
    const m = await api.dataset(n)
    setMeta(m)
    return m
  }, [])
  useEffect(() => {
    if (!name) return
    let live = true
    api
      .dataset(name)
      .then((m) => {
        if (!live) return
        setMeta(m)
        setModel((cur) => (m.models.includes(cur) ? cur : (m.models[0] ?? "")))
      })
      .catch((e) => live && setLoadError(errorMessage(e)))
    api
      .tags(name)
      .then((t) => live && setTags(t))
      .catch(() => {})
    return () => {
      live = false
    }
  }, [name, setModel, setTags])

  const refreshMeta = useCallback(async () => {
    if (name) await loadMeta(name)
  }, [name, loadMeta])

  // The points of the current embedding and view.
  const pointsKey = `${name}|${model}|${view}`
  useEffect(() => {
    if (!name || !model) return
    const ctl = new AbortController()
    api
      .points(name, model, view, ctl.signal)
      .then((p) => {
        setPoints({
          key: `${name}|${model}|${view}`,
          x: Float32Array.from(p.x),
          y: Float32Array.from(p.y),
        })
      })
      .catch((e) => {
        if (!ctl.signal.aborted) setLoadError(errorMessage(e))
      })
    return () => ctl.abort()
  }, [name, model, view])
  const xy = points && points.key === pointsKey ? points : null
  const pointsLoading = !!name && !!model && xy === null

  // The color-by column.
  useEffect(() => {
    if (!name || !colorKey) return
    const ctl = new AbortController()
    api
      .column(name, colorKey, ctl.signal)
      .then((data) => setColored({ key: `${name}|${colorKey}`, data }))
      .catch((e) => {
        if (ctl.signal.aborted) return
        setColorKey("")
        notify("error", `Cannot color by ${colorKey}`, errorMessage(e))
      })
    return () => ctl.abort()
  }, [name, colorKey, colorTick, notify, setColorKey])
  const column =
    colorKey && colored?.key === `${name}|${colorKey}` ? colored.data : null
  const refreshColor = useCallback(() => setColorTick((t) => t + 1), [])

  const closeLayout = useCallback((key: string) => {
    setLayouts((ls) => ls.filter((l) => l.key !== key))
  }, [])
  const fitLayout = useCallback<Store["fitLayout"]>(
    async (ids, settings = projection) => {
      const started = epoch.current
      setFitting({ n: ids.length, method: settings.method })
      try {
        const data = await api.zoom(name, {
          model: settings.model || model,
          ids,
          method: settings.method,
          n_neighbors: settings.nNeighbors,
          min_dist: settings.minDist,
          seed: settings.seed,
        })
        if (epoch.current !== started) return // another dataset is open now
        serial.current += 1
        const layout = {
          key: `layout-${serial.current}`,
          serial: serial.current,
          data,
        }
        setLayouts((ls) => [...ls, layout].slice(-MAX_LAYOUTS))
        setActiveLayout(layout.key)
      } catch (e) {
        notify("error", "Could not fit the layout", errorMessage(e))
      } finally {
        setFitting(null)
      }
    },
    [name, model, projection, notify]
  )
  // The shown layout: the one picked, or the newest when it was closed.
  const active =
    layouts.find((l) => l.key === activeKey) ?? layouts.at(-1) ?? null

  // The decision job: poll the server, and when a run ends refresh the columns it added.
  const lastState = useRef<string>("")
  useEffect(() => {
    let live = true
    const poll = async () => {
      try {
        const j = await api.currentJob()
        if (!live) return
        setJob(j)
        const key = j ? `${j.id}:${j.state}` : ""
        if (
          j &&
          key !== lastState.current &&
          lastState.current.startsWith(`${j.id}:running`) &&
          j.state !== "running"
        ) {
          const verb = {
            done: "finished",
            cancelled: "was cancelled",
            error: "stopped on an error",
          }[j.state]
          notify(
            j.state === "done"
              ? "success"
              : j.state === "error"
                ? "error"
                : "info",
            `${j.decision} ${verb}`,
            `${j.done.toLocaleString()} of ${j.total.toLocaleString()} items${j.failed ? `, ${j.failed} failed` : ""}${j.error ? `: ${j.error}` : ""}`
          )
          if (j.dataset === name) {
            void refreshMeta()
            setColorTick((t) => t + 1)
          }
        }
        lastState.current = key
      } catch {
        /* the server may be restarting */
      }
    }
    void poll()
    const timer = setInterval(poll, 1200)
    return () => {
      live = false
      clearInterval(timer)
    }
  }, [name, notify, refreshMeta])

  const encoded = useMemo(
    () => encode(column, xy?.x.length ?? 0, dark),
    [column, xy, dark]
  )
  const selMask = useMemo(() => {
    const mask = new Uint8Array(xy?.x.length ?? 0)
    for (const i of selection) if (i < mask.length) mask[i] = 1
    return mask
  }, [selection, xy])

  const value: Store = {
    datasets, loadError, name, setName, meta, model, setModel, view, setView, xy, pointsLoading, colorKey, setColorKey,
    column, encoded, selection, setSelection, selMask, tags, setTags, undoNext, layouts, zoom: active?.data ?? null, activeLayout: active?.key ?? null, setActiveLayout,
    closeLayout, fitLayout, fitting, projection, setProjection, tool, setTool, job, refreshMeta, refreshColor, notify,
  } // prettier-ignore
  return <Ctx.Provider value={value}>{children}</Ctx.Provider>
}
