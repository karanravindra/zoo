import { MainView } from "@/components/MainView"
import { TopBar } from "@/components/TopBar"
import { Alert, AlertDescription, AlertTitle } from "@/components/ui/alert"
import {
  Empty,
  EmptyDescription,
  EmptyHeader,
  EmptyTitle,
} from "@/components/ui/empty"
import {
  ResizableHandle,
  ResizablePanel,
  ResizablePanelGroup,
} from "@/components/ui/resizable"
import { ScrollArea } from "@/components/ui/scroll-area"
import { Skeleton } from "@/components/ui/skeleton"
import { Tabs, TabsContent, TabsList, TabsTrigger } from "@/components/ui/tabs"
import { DecisionsPanel } from "@/panels/DecisionsPanel"
import { ProjectPanel } from "@/panels/ProjectPanel"
import { ProbesPanel } from "@/panels/ProbesPanel"
import { SearchPanel } from "@/panels/SearchPanel"
import { SelectionPanel } from "@/panels/SelectionPanel"
import { TagsPanel } from "@/panels/TagsPanel"
import { oneOf, usePersisted } from "@/hooks/usePersisted"
import { useApp } from "@/store"

const TABS = oneOf(
  "selection",
  "search",
  "project",
  "decisions",
  "probes",
  "tags"
)

function SidePanel() {
  const { selection, tags, name, layouts } = useApp()
  const [tab, setTab] = usePersisted("tab", "selection", TABS)
  const tabs = [
    {
      value: "selection",
      label: selection.length
        ? `Selection (${selection.length.toLocaleString()})`
        : "Selection",
      body: <SelectionPanel />,
    },
    { value: "search", label: "Search", body: <SearchPanel key={name} /> },
    {
      value: "project",
      label: layouts.length ? `Project (${layouts.length})` : "Project",
      body: <ProjectPanel key={name} />,
    },
    {
      value: "decisions",
      label: "Decisions",
      body: <DecisionsPanel key={name} />,
    },
    { value: "probes", label: "Probes", body: <ProbesPanel key={name} /> },
    {
      value: "tags",
      label: tags.length ? `Tags (${tags.length})` : "Tags",
      body: <TagsPanel />,
    },
  ]
  return (
    <Tabs
      value={tab}
      onValueChange={(v) => setTab(String(v))}
      className="h-full min-h-0 gap-0"
    >
      <div className="border-b px-3 py-2">
        <TabsList>
          {tabs.map((t) => (
            <TabsTrigger key={t.value} value={t.value}>
              {t.label}
            </TabsTrigger>
          ))}
        </TabsList>
      </div>
      {tabs.map((t) => (
        <TabsContent key={t.value} value={t.value} className="min-h-0 flex-1">
          <ScrollArea className="h-full">
            <div className="p-4">{t.body}</div>
          </ScrollArea>
        </TabsContent>
      ))}
    </Tabs>
  )
}

export function App() {
  const { datasets, loadError, meta } = useApp()

  if (loadError && !meta) {
    return (
      <div className="mx-auto max-w-xl p-8">
        <Alert variant="destructive">
          <AlertTitle>Something went wrong</AlertTitle>
          <AlertDescription>{loadError}</AlertDescription>
        </Alert>
      </div>
    )
  }
  if (datasets === null) {
    return (
      <div className="flex h-svh flex-col gap-4 p-4">
        <Skeleton className="h-8 w-full" />
        <Skeleton className="flex-1" />
      </div>
    )
  }
  if (datasets.length === 0) {
    return (
      <Empty className="h-svh">
        <EmptyHeader>
          <EmptyTitle>No datasets yet</EmptyTitle>
          <EmptyDescription>
            Embed one first:{" "}
            <code>
              uv run projects/tagger/cli.py embed --name mydata --source
              &lt;folder | file | hf id&gt;
            </code>
          </EmptyDescription>
        </EmptyHeader>
      </Empty>
    )
  }

  return (
    <div className="flex h-svh flex-col overflow-hidden">
      <TopBar />
      <ResizablePanelGroup orientation="horizontal" className="min-h-0 flex-1">
        <ResizablePanel id="plot" defaultSize="64%" minSize="35%">
          <MainView />
        </ResizablePanel>
        <ResizableHandle withHandle />
        <ResizablePanel id="side" defaultSize="36%" minSize="24%" maxSize="60%">
          <SidePanel />
        </ResizablePanel>
      </ResizablePanelGroup>
    </div>
  )
}

export default App
