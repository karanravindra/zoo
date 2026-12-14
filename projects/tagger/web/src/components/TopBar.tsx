import { MoonIcon, SunIcon } from "lucide-react"
import { useMemo } from "react"

import { useTheme } from "@/components/theme-provider"
import { Pick, type Option } from "@/components/Pick"
import { Badge } from "@/components/ui/badge"
import { Button } from "@/components/ui/button"
import { Spinner } from "@/components/ui/spinner"
import { ToggleGroup, ToggleGroupItem } from "@/components/ui/toggle-group"
import { fmtDuration } from "@/lib/format"
import { useApp, type View } from "@/store"

const GROUPS: Record<string, string> = {
  data: "Columns",
  tags: "Tags",
  probes: "Probe predictions",
  decisions: "Decision results",
}
const NONE = "__none__"

export function TopBar() {
  const {
    datasets,
    name,
    setName,
    meta,
    model,
    setModel,
    view,
    setView,
    colorKey,
    setColorKey,
    job,
  } = useApp()
  const { theme, setTheme } = useTheme()
  const dark =
    theme === "dark" ||
    (theme === "system" &&
      window.matchMedia("(prefers-color-scheme: dark)").matches)

  const colorOptions = useMemo<Option[]>(
    () => [
      { value: NONE, label: "None" },
      ...(meta?.columns ?? []).map((c) => ({
        value: c.key,
        label: c.key,
        group: GROUPS[c.group] ?? c.group,
      })),
    ],
    [meta]
  )

  return (
    <header className="flex flex-wrap items-center gap-x-4 gap-y-2 border-b px-4 py-2">
      <h1 className="text-sm font-semibold tracking-tight">Tagger</h1>
      <div className="flex items-center gap-2">
        <Pick
          size="sm"
          className="w-40"
          value={name}
          onChange={setName}
          options={(datasets ?? []).map((d) => ({
            value: d.name,
            label: d.name,
          }))}
          placeholder="dataset"
        />
        {meta && (
          <span className="text-xs text-muted-foreground tabular-nums">
            {meta.n.toLocaleString()}{" "}
            {meta.modality === "image" ? "images" : "texts"}
          </span>
        )}
      </div>
      <div className="flex items-center gap-2">
        <span className="text-xs text-muted-foreground">Embedding</span>
        <Pick
          size="sm"
          className="w-40"
          value={model}
          onChange={setModel}
          options={(meta?.models ?? []).map((m) => ({ value: m, label: m }))}
          placeholder="embedding"
        />
        <ToggleGroup
          variant="outline"
          size="sm"
          value={[view]}
          onValueChange={(v) => v[0] && setView(v[0] as View)}
        >
          <ToggleGroupItem value="umap">UMAP</ToggleGroupItem>
          <ToggleGroupItem value="pca">PCA</ToggleGroupItem>
        </ToggleGroup>
      </div>
      <div className="flex items-center gap-2">
        <span className="text-xs text-muted-foreground">Color by</span>
        <Pick
          size="sm"
          className="w-52"
          value={colorKey || NONE}
          onChange={(v) => setColorKey(v === NONE ? "" : v)}
          options={colorOptions}
        />
      </div>
      <div className="ml-auto flex items-center gap-2">
        {job?.state === "running" && (
          <Badge variant="secondary">
            <Spinner data-icon="inline-start" />
            {job.decision}: {job.done.toLocaleString()}/
            {job.total.toLocaleString()}
            {job.eta_seconds !== null &&
              ` · ${fmtDuration(job.eta_seconds)} left`}
          </Badge>
        )}
        <Button
          variant="ghost"
          size="icon-sm"
          aria-label="Toggle dark mode"
          onClick={() => setTheme(dark ? "light" : "dark")}
        >
          {dark ? <SunIcon /> : <MoonIcon />}
        </Button>
      </div>
    </header>
  )
}
