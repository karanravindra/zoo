// The layouts: 2-D fits (and tours) of some items, kept as tabs so one set of data can be seen from several angles.

import type { ZoomData } from "./api"

export interface ProjectionSettings {
  method: "umap" | "pca" | "tour"
  model: string // "" = the embedding the main plot shows
  nNeighbors: number
  minDist: number
  seed: number
}

export const DEFAULT_PROJECTION: ProjectionSettings = {
  method: "umap",
  model: "",
  nNeighbors: 30,
  minDist: 0.1,
  seed: 0,
}

export interface Layout {
  key: string
  serial: number // 1, 2, 3 ... in the order made, kept when another is closed
  data: ZoomData
}

/** What made a layout, in full: its items, method and the settings the server used. */
export function describeLayout(z: ZoomData): string {
  const how =
    z.method === "umap"
      ? `UMAP, ${z.n_neighbors} neighbors, min dist ${z.min_dist}, seed ${z.seed}`
      : z.method === "tour"
        ? `tour of the top ${z.pcs?.length} principal components`
        : "PCA (first two components)"
  return `${z.ids.length} items · ${how} · ${z.model}`
}

/** The short name on a layout's tab. */
export function layoutTab(layout: Layout): string {
  return `${layout.serial} · ${layout.data.method.toUpperCase()} · ${layout.data.ids.length}`
}
