// A typed client for the FastAPI server in ../../server.py. Types mirror its JSON.

export type Kind = "category" | "number"
export type Modality = "image" | "text"

export interface ColumnInfo {
  key: string
  kind: Kind
  group: "data" | "tags" | "probes" | "decisions"
}
export interface DatasetInfo {
  name: string
  modality: Modality
  models: string[]
}
export interface DatasetMeta extends DatasetInfo {
  text_models: string[] // the embeddings whose text tower can embed a search query
  n: number
  sources: string[]
  columns: ColumnInfo[]
  item_columns: string[]
}
export interface PointsData {
  model: string
  view: string
  x: number[]
  y: number[]
}
export type ColumnData =
  | {
      key: string
      kind: "category"
      categories: string[]
      counts: number[]
      codes: number[]
    }
  | {
      key: string
      kind: "number"
      values: (number | null)[]
      min: number | null
      max: number | null
    }

/** What the latest probe of each task says of an item. */
export type Predictions = Record<string, { label: string; conf: number }>

export interface Item {
  id: number
  source: string | null
  label: string | null
  tags: string[]
  scores: Record<string, number | string>
  predictions: Predictions
  text: string | null
  chars: number | null
}
export interface ItemDetail {
  id: number
  text: string | null
  truncated: boolean
  columns: Record<string, string | number | boolean | null>
  tags: string[]
  scores: Record<string, number | string>
  predictions: Predictions
}
export interface TagCount {
  tag: string
  count: number
}
export interface RenameResult {
  tags: TagCount[]
  renamed: number // items that carried the old tag
  merged: number // of those, items that already carried the new one
  tasks: string[] // probe tasks that used the tag: their probes are gone, retrain them
}
export interface ZoomData {
  ids: number[]
  x: number[]
  y: number[]
  pcs?: number[][] | null // a tour's scores, one list per principal component
  model: string
  method: "umap" | "pca" | "tour"
  n_neighbors: number | null // what the server used (clamped to the item count)
  min_dist: number | null
  seed: number
  seconds: number
}
export interface ZoomRequest {
  model: string
  ids: number[]
  method: "umap" | "pca" | "tour"
  n_neighbors: number
  min_dist: number
  seed: number
}

export interface TasksData {
  tasks: Record<string, string[]>
  trained: string[]
}
export interface ProbeResult {
  task: string
  model: string
  classes: string[]
  counts: Record<string, number>
  n: number
  accuracy: number | null
  folds: number | null
  report:
    | { value: string; precision: number; recall: number; examples: number }[]
    | null
  conflicts: number
  unlabeled: number
  mean_confidence_unlabeled: number | null
  predicted_unlabeled: { predicted: string; items: number }[]
}

export interface ProbesData {
  labels: Record<
    string,
    {
      counts: Record<string, number>
      unlabeled: number
      conflicts: number // items carrying several of the task's tags, left out
    }
  >
  results: Record<string, ProbeResult> // of the tasks trained on this embedding since the server started
}

export type QuestionType = "noul" | "choice" | "score"
export interface Question {
  type: QuestionType
  instructions: string
  criteria: Record<string, string> | string[]
}
export interface Decision {
  name: string
  questions: Record<string, Question>
  n_scored: number
  columns: { key: string; kind: Kind }[]
  models: string[]
  updated: number | null
}
export interface OllamaModels {
  available: boolean
  host: string
  error?: string
  models: { name: string; size: number; decision: boolean; vision: boolean }[]
}
export interface Job {
  id: string
  dataset: string
  decision: string
  model: string
  total: number
  done: number
  failed: number
  state: "running" | "done" | "cancelled" | "error"
  error: string
  started: number
  finished: number | null
  eta_seconds: number | null
  max_chars: number
  modality: Modality
  max_side: number
}
export interface RunBody {
  model: string
  max_chars: number
  max_side?: number
  target: "ids" | "sample" | "all"
  ids?: number[]
  n?: number
  seed?: number
  skip_done?: boolean
}
export interface ColumnStats {
  key: string
  question: string
  type: QuestionType
  mean?: number | null
  range?: [number, number]
  bars: { label: string; count: number }[]
}
export interface FilterBody {
  column: string
  min?: number
  max?: number
  equals?: string
  among?: number[]
  top?: number
}
export interface Evaluation {
  column: string
  positives: number
  negatives: number
  auc: number
  curve: {
    threshold: number
    precision: number
    recall: number
    f1: number
    accuracy: number
  }[]
}

export class ApiError extends Error {
  status: number
  constructor(status: number, message: string) {
    super(message)
    this.status = status
  }
}

async function request<T>(
  method: string,
  path: string,
  body?: unknown,
  signal?: AbortSignal
): Promise<T> {
  const res = await fetch(`/api${path}`, {
    method,
    signal,
    headers:
      body === undefined ? undefined : { "Content-Type": "application/json" },
    body: body === undefined ? undefined : JSON.stringify(body),
  })
  if (!res.ok) {
    let message = `${res.status} ${res.statusText}`
    try {
      const data = await res.json()
      const detail = data?.detail
      if (typeof detail === "string") message = detail
      else if (Array.isArray(detail))
        message = detail
          .map((d) => `${(d.loc ?? []).slice(1).join(".")}: ${d.msg}`)
          .join("; ")
    } catch {
      /* not JSON: keep the status line */
    }
    throw new ApiError(res.status, message)
  }
  return (await res.json()) as T
}

const get = <T>(path: string, signal?: AbortSignal) =>
  request<T>("GET", path, undefined, signal)
const post = <T>(path: string, body: unknown) => request<T>("POST", path, body)
const put = <T>(path: string, body: unknown) => request<T>("PUT", path, body)
const del = <T>(path: string) => request<T>("DELETE", path)
const q = encodeURIComponent

export const api = {
  datasets: () => get<DatasetInfo[]>("/datasets"),
  dataset: (name: string) => get<DatasetMeta>(`/datasets/${q(name)}`),
  points: (name: string, model: string, view: string, signal?: AbortSignal) =>
    get<PointsData>(
      `/datasets/${q(name)}/points?model=${q(model)}&view=${view}`,
      signal
    ),
  column: (name: string, key: string, signal?: AbortSignal) =>
    get<ColumnData>(`/datasets/${q(name)}/column?key=${q(key)}`, signal),
  items: (name: string, ids: number[]) =>
    post<Item[]>(`/datasets/${q(name)}/items`, { ids }),
  item: (name: string, id: number) =>
    get<ItemDetail>(`/datasets/${q(name)}/item/${id}`),
  imageUrl: (name: string, id: number, size = 192) =>
    `/api/datasets/${q(name)}/image/${id}?size=${size}`,

  tags: (name: string) => get<TagCount[]>(`/datasets/${q(name)}/tags`),
  editTags: (name: string, ids: number[], tag: string, op: "add" | "remove") =>
    post<TagCount[]>(`/datasets/${q(name)}/tags`, { ids, tag, op }),
  undoInfo: (name: string) =>
    get<{ next: string | null; depth: number }>(
      `/datasets/${q(name)}/tags/undo`
    ),
  undoTags: (name: string) =>
    post<{ tags: TagCount[]; undone: string; depth: number }>(
      `/datasets/${q(name)}/tags/undo`,
      {}
    ),
  renameTag: (name: string, old: string, to: string, merge = false) =>
    post<RenameResult>(`/datasets/${q(name)}/tags/rename`, {
      old,
      new: to,
      merge,
    }),
  taggedIds: (name: string, tag: string) =>
    get<number[]>(`/datasets/${q(name)}/tags/${q(tag)}/ids`),

  similar: (name: string, model: string, ids: number[], k: number) =>
    post<{ ids: number[]; sims: number[] }>(`/datasets/${q(name)}/similar`, {
      model,
      ids,
      k,
    }),
  search: (name: string, model: string, queries: string[], k: number) =>
    post<{ ids: number[]; sims: number[]; model: string; queries: string[] }>(
      `/datasets/${q(name)}/search`,
      { model, queries, k }
    ),
  zoom: (name: string, body: ZoomRequest) =>
    post<ZoomData>(`/datasets/${q(name)}/zoom`, body),

  tasks: (name: string) => get<TasksData>(`/datasets/${q(name)}/tasks`),
  saveTask: (name: string, task: string, classes: string[]) =>
    put<Record<string, string[]>>(`/datasets/${q(name)}/tasks/${q(task)}`, {
      classes,
    }),
  deleteTask: (name: string, task: string) =>
    del<Record<string, string[]>>(`/datasets/${q(name)}/tasks/${q(task)}`),
  probes: (name: string, model: string) =>
    get<ProbesData>(`/datasets/${q(name)}/probes?model=${q(model)}`),
  train: (
    name: string,
    body: { task: string; model: string; C: number; balanced: boolean }
  ) => post<ProbeResult>(`/datasets/${q(name)}/probe/train`, body),
  probeSelect: (
    name: string,
    body: {
      task: string
      model: string
      mode: "uncertain" | "class"
      cls?: string
      n: number
      min_conf?: number
    }
  ) => post<number[]>(`/datasets/${q(name)}/probe/select`, body),
  probeAccept: (
    name: string,
    body: { task: string; model: string; ids: number[] }
  ) =>
    post<{ tagged: number; tags: TagCount[] }>(
      `/datasets/${q(name)}/probe/accept`,
      body
    ),

  ollama: () => get<OllamaModels>("/ollama/models"),
  decisions: (name: string) =>
    get<Decision[]>(`/datasets/${q(name)}/decisions`),
  saveDecision: (
    name: string,
    decision: string,
    questions: Record<string, Question>
  ) =>
    put<Decision>(`/datasets/${q(name)}/decisions/${q(decision)}`, {
      questions,
    }),
  deleteDecision: (name: string, decision: string) =>
    del<{ ok: boolean }>(`/datasets/${q(name)}/decisions/${q(decision)}`),
  clearResults: (name: string, decision: string) =>
    del<{ ok: boolean }>(
      `/datasets/${q(name)}/decisions/${q(decision)}/results`
    ),
  runDecision: (name: string, decision: string, body: RunBody) =>
    post<Job>(`/datasets/${q(name)}/decisions/${q(decision)}/run`, body),
  currentJob: () => get<Job | null>("/jobs/current"),
  cancelJob: (id: string) => post<Job>(`/jobs/${id}/cancel`, {}),
  decisionStats: (name: string, decision: string) =>
    get<ColumnStats[]>(`/datasets/${q(name)}/decisions/${q(decision)}/summary`),
  decisionSelect: (name: string, body: FilterBody) =>
    post<{ ids: number[]; total: number }>(
      `/datasets/${q(name)}/decisions/select`,
      body
    ),
  evaluate: (
    name: string,
    body: { column: string; positive: string; negative: string }
  ) => post<Evaluation>(`/datasets/${q(name)}/decisions/evaluate`, body),
}
